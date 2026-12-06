from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.units import Hartree as Ha

from gpaw import FermiDirac
from gpaw.mpi import serial_comm
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.bse import BSE
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.coulomb_kernels import CoulombKernel
from gpaw.response.df import Chi0DysonEquations, DielectricFunction
from gpaw.response.frequencies import ComplexFrequencyDescriptor
from gpaw.response.g0w0 import G0W0
from gpaw.response.ifft_cache import FixedStrideIFFTCache
from gpaw.response.pw_parallelization import Blocks1D


@pytest.mark.response
def test_w8_df_scalar_head_and_diagonal_dyson_parity(
        in_tmp_dir, gpw_files, mpi, monkeypatch):
    """Verify single-RHS scalar DF/EELS/custom-DF and diagonal Dyson parity."""
    w_w = np.array([0.0, 2.0, 5.0, 10.0])
    nblocks = min(mpi.comm.size, 4)

    for gpw_key, trunc in [('si_pw', None), ('hbn_pw', '2D')]:
        gpw = gpw_files[gpw_key]
        df = DielectricFunction(
            gpw, frequencies=w_w, ecut=40, nbands=8,
            hilbert=False, eta=0.2, nblocks=nblocks,
            truncation=trunc, world=mpi.comm, txt=None)

        # Pre-compute chi0 before patching np.linalg.inv (pair_calc.__init__
        # uses np.linalg.inv(cell_cv) once during chi0 calculation)
        df.get_chi0([0, 0, 0])

        # Ensure scalar-head Dyson path never calls np.linalg.inv
        def _forbid_inv(*args, **kwargs):
            raise AssertionError('Scalar DF path must not call np.linalg.inv')

        monkeypatch.setattr(np.linalg, 'inv', _forbid_inv)
        try:
            df0_fast, df_fast = df.get_dielectric_function(filename=None)
            eels0_fast, eels_fast = df.get_eels_spectrum(filename=None)
            epsc_fast = df.get_macroscopic_dielectric_constant()
            if trunc is None:
                cdf_obj = df.get_literal_dielectric_function()
                lit = cdf_obj.macroscopic_customized_dielectric_function()
                lit0_fast, lit_fast = lit.rf0_w, lit.rf_w
                pol0_fast, pol_fast = df.get_polarizability(filename=None)
        finally:
            monkeypatch.undo()

        # Compare against full-matrix inverse_dielectric_function reference
        inv_df = df.get_inverse_dielectric_function(truncation=trunc)
        _, df0_ref, df_ref = inv_df.macroscopic_dielectric_function().arrays
        _, eels0_ref, eels_ref = inv_df.eels_spectrum().arrays
        assert np.allclose(df0_fast, df0_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(df_fast, df_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(eels0_fast, eels0_ref, rtol=1e-12, atol=1e-12)
        assert np.allclose(eels_fast, eels_ref, rtol=1e-12, atol=1e-12)

        inv_df0 = df.get_inverse_dielectric_function()
        epsc_ref = inv_df0.dielectric_constant()
        assert np.allclose(epsc_fast, epsc_ref, rtol=1e-12, atol=1e-12)

        if trunc is None:
            # Explicit full-inverse check on CustomizableDielectricFunction
            cdf = df.get_literal_dielectric_function()
            eps_ref_w = np.array(
                [1.0 / np.linalg.inv(eps_GG)[0, 0] for eps_GG in cdf.eps_wGG],
                dtype=complex)
            eps_ref_W = cdf.wblocks.all_gather(eps_ref_w)
            assert np.allclose(lit_fast, eps_ref_W, rtol=1e-12, atol=1e-12)
            assert np.allclose(lit0_fast, df0_ref, rtol=1e-12, atol=1e-12)
            assert np.allclose(pol0_fast,
                               df.gs.cd.nonperiodic_hypervolume
                               / (4 * np.pi) * (df0_ref - 1),
                               rtol=1e-12, atol=1e-12)
            assert np.allclose(pol_fast,
                               df.gs.cd.nonperiodic_hypervolume
                               / (4 * np.pi) * (df_ref - 1),
                               rtol=1e-12, atol=1e-12)

        # Also test finite q + ALDA + LR0.25 + Bootstrap with nblocks > nw
        # (nblocks=4 > nw=2 exercises wblocks.nlocal == 0 idle ranks!)
        if gpw_key == 'si_pw':
            df_idle = DielectricFunction(
                gpw, frequencies=np.array([0.0, 4.0]), ecut=35, nbands=6,
                hilbert=False, eta=0.2, nblocks=mpi.comm.size,
                world=mpi.comm, txt=None)
            for xc_kw in (
                {'xc': 'ALDA', 'rshelmax': 0},
                {'xc': 'LR0.25'},
                {'xc': 'Bootstrap'},
            ):
                got0, got = df_idle.get_dielectric_function(
                    filename=None, **xc_kw)
                ref_obj = df_idle.get_inverse_dielectric_function(**xc_kw)
                _, ref0, ref = ref_obj.macroscopic_dielectric_function().arrays
                assert np.allclose(got0, ref0, rtol=1e-12, atol=1e-12)
                assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)

                dyn0, dyn = df_idle.get_dynamic_susceptibility(
                    filename=None, **xc_kw)
                _, dref0, dref = ref_obj.dynamic_susceptibility().arrays
                assert np.allclose(dyn0, dref0, rtol=1e-12, atol=1e-12)
                assert np.allclose(dyn, dref, rtol=1e-12, atol=1e-12)

            # Diagonal vs 2D invert_dyson_like_equation & rpa_density_response
            dyson = df_idle.get_chi0_dyson_eqs(q_c=[0.5, 0.0, 0.0])
            chi0_wGG = dyson.get_chi0_wGG()
            _, K_diag = dyson._get_coulomb_scaled_kernel_diag()
            _, K_2d = dyson.get_coulomb_scaled_kernel()
            out_diag = Chi0DysonEquations.invert_dyson_like_equation(
                chi0_wGG, K_diag, reuse_buffer=False)
            out_2d = Chi0DysonEquations.invert_dyson_like_equation(
                chi0_wGG, K_2d, reuse_buffer=False)
            assert np.allclose(out_diag, out_2d, rtol=1e-13, atol=1e-13)

            _, chi_rpa, _ = dyson.rpa_density_response()
            V_2d = CoulombKernel.from_gs(df_idle.gs, truncation=None).kernel(
                dyson.chi0.qpd)
            chi_ref = Chi0DysonEquations.invert_dyson_like_equation(
                chi0_wGG, V_2d, reuse_buffer=False)
            assert np.allclose(chi_rpa, chi_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.response
def test_w8_chiks_workspace_compact_gather_and_g0w0_parity(
        in_tmp_dir, gpw_files, mpi):
    """Verify ChiKS workspace reuse, uneven Allgatherv, and G0W0 buffer reuse.
    """
    # Use a metallic system with Fermi smearing so active_loc counts vary
    # across transition blocks in MPI!
    a = 4.05
    atoms = bulk('Al', 'fcc', a=a)
    calc = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 2, 2), 'gamma': True},
        occupations=FermiDirac(0.2),
        nbands=8,
        convergence={'bands': -2},
        txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Al_w8.gpw', 'all')

    gs = ResponseGroundStateAdapter.from_gpw_file('Al_w8.gpw', lazy=True)
    zd = ComplexFrequencyDescriptor.from_array(
        np.array([0.0, 1.5, 4.0]) / Ha + 0.15j / Ha)

    # Serial reference for ZgG and GZg
    if mpi.comm.rank == 0:
        ref_zgg = ChiKSCalculator(
            gs, ResponseContext(txt=None, comm=serial_comm),
            nblocks=1, ecut=40, nbands=8).calculate(
                '00', [0.0, 0.0, 0.0], zd).array.copy()
        # Spin-flip / uneven active_loc
        ref_q = ChiKSCalculator(
            gs, ResponseContext(txt=None, comm=serial_comm),
            nblocks=1, ecut=40, nbands=8).calculate(
                '00', [0.5, 0.0, 0.0], zd).array.copy()
    else:
        ref_zgg = np.empty(0, dtype=complex)
        ref_q = np.empty(0, dtype=complex)

    # Test with nblocks = mpi.comm.size (post_process outputs 'ZgG' layout)
    nblocks = mpi.comm.size
    chi_calc = ChiKSCalculator(
        gs, ResponseContext(txt=None, comm=mpi.comm),
        nblocks=nblocks, ecut=40, nbands=8)
    res_zgg = chi_calc.calculate('00', [0.0, 0.0, 0.0], zd)
    arr_zgg = res_zgg.array
    if mpi.comm.rank == 0:
        full_ref_zgg = ref_zgg
    else:
        full_ref_zgg = np.empty(
            (len(zd), res_zgg.qpd.ngmax, res_zgg.qpd.ngmax), dtype=complex)
    mpi.comm.broadcast(full_ref_zgg, 0)
    assert np.allclose(
        arr_zgg, full_ref_zgg[:, res_zgg.blocks1d.myslice, :],
        rtol=1e-12, atol=1e-12)

    # Second call reuses _tiled_workspace on the same ChiKSCalculator!
    res_q = chi_calc.calculate('00', [0.5, 0.0, 0.0], zd)
    assert hasattr(chi_calc, '_tiled_workspace')
    arr_q = res_q.array
    if mpi.comm.rank == 0:
        full_ref_q = ref_q
    else:
        full_ref_q = np.empty(
            (len(zd), res_q.qpd.ngmax, res_q.qpd.ngmax), dtype=complex)
    mpi.comm.broadcast(full_ref_q, 0)
    assert np.allclose(
        arr_q, full_ref_q[:, res_q.blocks1d.myslice, :],
        rtol=1e-12, atol=1e-12)

    # Verify FixedStrideIFFTCache out= buffer reuse + O(1) BZ eviction order
    ut_out = gs.gd.empty(4, gs.dtype)
    cache = FixedStrideIFFTCache(
        state_id=808, gd=gs.gd, dtype=gs.dtype,
        max_bytes=int(ut_out[:1].nbytes) * 3, stride=1)
    ut_a = cache.get_band_slice(gs, 0, 0, 0, 3, out=ut_out)
    assert ut_a.shape[0] == 3
    ut_b = cache.get_band_slice(gs, 0, 0, 0, 3, out=ut_out)
    assert np.shares_memory(ut_b, ut_out)
    assert np.allclose(ut_b, ut_a, atol=1e-14)
    # Force eviction across non-identity BZ K-point
    k_non_id = next(
        (k for k in range(len(gs.ibz2bz))
         if not getattr(gs.ibz2bz[k], '_is_identity', False)),
        None)
    if k_non_id is not None:
        _ = cache.get_band_slice(gs, 0, k_non_id, 4, 5)
        _ = cache.get_band_slice(gs, 0, k_non_id, 5, 6)
        assert cache.nbytes <= cache.max_bytes
        assert any(k[3] is None for k in cache._cache)

    # G0W0 buffer reuse parity (serial vs MPI nblocks)
    gw_mpi = G0W0(
        gpw_files['bn_pw'], filename='gw_w8_mpi',
        bands=(3, 5), nblocks=mpi.comm.size, ecut=40, nbands=9,
        world=mpi.comm, integrate_gamma='sphere', ppa=True).calculate()

    if mpi.comm.rank == 0:
        gw_ref = G0W0(
            gpw_files['bn_pw'], filename='gw_w8_ref',
            bands=(3, 5), nblocks=1, ecut=40, nbands=9,
            world=serial_comm, integrate_gamma='sphere', ppa=True).calculate()
        qp_ref = gw_ref['qp'].copy()
    else:
        qp_ref = np.empty_like(gw_mpi['qp'])
    mpi.comm.broadcast(qp_ref, 0)
    assert np.allclose(gw_mpi['qp'], qp_ref, atol=1e-7)


@pytest.mark.response
def test_w8_haydock_bse_distributed_no_output_allgather(
        in_tmp_dir, mpi, monkeypatch):
    """Verify distributed Haydock BSE parity without O(N_S) output all_gather.

    Covers:
    - Spin-paired (nspins=1) BSE and RPA
    - Spin-polarized (nspins=2) BSE
    - With SOC (add_soc=True)
    - Empty k-point ranks (myKsize==0) AND empty rblocks ranks (nlocal==0)
    - Exact parity vs single-rank Haydock and vs dense BSE
    """
    a = 5.431
    atoms = bulk('Si', 'diamond', a=a)
    atoms.positions -= a / 8
    # 2x1x1 k-grid with symmetry='off' -> nK=2 (exercises myKsize==0 on MPI-4)
    calc = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 1, 1), 'gamma': True},
        symmetry='off',
        occupations=FermiDirac(0.001),
        nbands=8,
        convergence={'bands': -2},
        txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Si_w8_bse.gpw', 'all')

    # Also create a spin-polarized 2-kpt gpw with nv=1, nc=1 -> nR=2 < 4
    # so MPI-4 exercises BOTH myKsize==0 AND rblocks.nlocal==0!
    atoms_spin = bulk('Si', 'diamond', a=a)
    atoms_spin.positions -= a / 8
    atoms_spin.set_initial_magnetic_moments([0.5, -0.5])
    calc_spin = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 1, 1), 'gamma': True},
        symmetry='off',
        occupations=FermiDirac(0.001),
        nbands=6,
        convergence={'bands': -1},
        txt=None)
    atoms_spin.calc = calc_spin
    atoms_spin.get_potential_energy()
    calc_spin.write('Si_w8_spin.gpw', 'all')

    w_w = np.linspace(0.5, 9.0, 86)

    # 1. Spin-paired BSE & RPA (no SOC and with SOC)
    for add_soc in (False, True):
        val = range(4, 8) if add_soc else range(2, 4)
        con = range(8, 12) if add_soc else range(4, 6)
        nb = 6
        common = dict(
            ecut=30.0,
            valence_bands=val,
            conduction_bands=con,
            eshift=0.5,
            nbands=nb,
            add_soc=add_soc,
            txt=None)

        if mpi.comm.rank == 0:
            bse_d = BSE('Si_w8_bse.gpw', comm=serial_comm, **common)
            vchi_dense = bse_d.get_vchi(
                w_w=w_w, eta=0.25, optical=True, write_eig=None)
            bse_h1 = BSE('Si_w8_bse.gpw', solver='haydock',
                         haydock_max_iter=40, haydock_tol=1e-7,
                         comm=serial_comm, **common)
            vchi_h1 = bse_h1.get_vchi(
                w_w=w_w, eta=0.25, optical=True, write_eig=None)
        else:
            vchi_dense = np.empty(len(w_w), dtype=complex)
            vchi_h1 = np.empty(len(w_w), dtype=complex)
        mpi.comm.broadcast(vchi_dense, 0)
        mpi.comm.broadcast(vchi_h1, 0)

        bse_hm = BSE('Si_w8_bse.gpw', solver='haydock',
                     haydock_max_iter=40, haydock_tol=1e-7,
                     comm=mpi.comm, **common)

        # Verify Blocks1D.all_gather is NOT called during get_vchi_haydock
        # when mpi.comm.size > 1 (no O(N_S) output all_gather!)
        orig_all_gather = Blocks1D.all_gather

        def _check_no_large_gather(self_blk, arr):
            if self_blk.blockcomm is mpi.comm and self_blk.blockcomm.size > 1:
                raise AssertionError(
                    'Haydock matvec must not call Blocks1D.all_gather')
            return orig_all_gather(self_blk, arr)

        # _prepare_pair_densities uses Blocks1D.all_gather for deps/df/rho;
        # patch Blocks1D.all_gather ONLY inside get_vchi_haydock by wrapping
        # _prepare_pair_densities first, then checking matvec iterations.
        orig_prep = bse_hm._prepare_pair_densities

        def _prep_and_guard(*args, **kwargs):
            res = orig_prep(*args, **kwargs)
            if mpi.comm.size > 1:
                monkeypatch.setattr(
                    Blocks1D, 'all_gather', _check_no_large_gather)
            return res

        bse_hm._prepare_pair_densities = _prep_and_guard
        try:
            vchi_hm = bse_hm.get_vchi(
                w_w=w_w, eta=0.25, optical=True, write_eig=None)
        finally:
            monkeypatch.undo()

        # Distributed Haydock matches 1-rank Haydock to near machine precision
        assert np.allclose(vchi_hm, vchi_h1, rtol=1e-10, atol=1e-10)
        # And matches dense BSE spectrum
        rel_dense = (np.max(np.abs(vchi_hm - vchi_dense))
                     / np.max(np.abs(vchi_dense)))
        assert rel_dense < 2e-3

    # 2. Spin-polarized BSE with nR=2 (tests rblocks.nlocal == 0 AND
    # myKsize == 0 on MPI-4!)
    spin_common = dict(
        ecut=25.0,
        valence_bands=range(3, 4),
        conduction_bands=range(4, 5),
        nbands=6,
        mode='BSE',
        txt=None)
    if mpi.comm.rank == 0:
        bse_sp_d = BSE('Si_w8_spin.gpw', comm=serial_comm, **spin_common)
        vchi_sp_d = bse_sp_d.get_vchi(
            w_w=w_w, eta=0.25, optical=True, write_eig=None)
        bse_sp_h1 = BSE('Si_w8_spin.gpw', solver='haydock',
                        haydock_max_iter=20, haydock_tol=1e-10,
                        comm=serial_comm, **spin_common)
        vchi_sp_h1 = bse_sp_h1.get_vchi(
            w_w=w_w, eta=0.25, optical=True, write_eig=None)
    else:
        vchi_sp_d = np.empty(len(w_w), dtype=complex)
        vchi_sp_h1 = np.empty(len(w_w), dtype=complex)
    mpi.comm.broadcast(vchi_sp_d, 0)
    mpi.comm.broadcast(vchi_sp_h1, 0)

    bse_sp_hm = BSE('Si_w8_spin.gpw', solver='haydock',
                    haydock_max_iter=20, haydock_tol=1e-10,
                    comm=mpi.comm, **spin_common)
    vchi_sp_hm = bse_sp_hm.get_vchi(
        w_w=w_w, eta=0.25, optical=True, write_eig=None)
    assert np.allclose(vchi_sp_hm, vchi_sp_h1, rtol=1e-11, atol=1e-11)
    assert np.allclose(vchi_sp_hm, vchi_sp_d, rtol=1e-4, atol=1e-4)


def test_w8_df_real_and_fortran_kxc_and_singular_1pw(gpw_files, mpi):
    """Audit regression: real/Fortran Kxc_GG promotion and 1-PW LinAlgError."""
    from gpaw.response.df import (
        Chi0DysonEquations, CustomizableDielectricFunction, DielectricFunction)

    df = DielectricFunction(
        gpw_files['si_pw'], frequencies=[0.5, 2.0],
        ecut=40, nbands=6, hilbert=False, eta=0.2,
        world=mpi.comm, txt=None)
    # 1. Real LR0.25 kernel must promote cleanly to C-contiguous complex K_GG
    dyson_eqs = df.get_chi0_dyson_eqs(xc='LR0.25')
    nG = dyson_eqs.chi0.qpd.ngmax
    Kxc_real = np.eye(nG, dtype=float) * 0.25
    v_G, K_real = dyson_eqs.get_coulomb_scaled_kernel(Kxc_GG=Kxc_real)
    assert K_real.dtype == complex
    assert K_real.flags.c_contiguous
    np.testing.assert_allclose(np.diag(K_real), 1.0 + 0.25 / v_G)

    # 2. Fortran-order complex Kxc_GG must keep Hartree diagonal 1.0
    Kxc_f = np.asfortranarray(np.eye(nG, dtype=complex) * 0.1)
    _, K_fort = dyson_eqs.get_coulomb_scaled_kernel(Kxc_GG=Kxc_f)
    assert K_fort.flags.c_contiguous
    np.testing.assert_allclose(np.diag(K_fort), 1.0 + 0.1 / v_G)

    # 3. 1x1 singular matrices must still raise LinAlgError
    wb = dyson_eqs.wblocks
    cdf = CustomizableDielectricFunction(
        cd=dyson_eqs.cd,
        qpd=dyson_eqs.chi0.qpd,
        wd=dyson_eqs.chi0.wd,
        coulomb=dyson_eqs.coulomb,
        bare_coulomb=dyson_eqs.bare_coulomb,
        eps_wGG=np.zeros((wb.nlocal, 1, 1), dtype=complex),
        wblocks=wb,
    )
    with pytest.raises(np.linalg.LinAlgError):
        cdf.macroscopic_customized_dielectric_function()
    chi0_wGG = np.ones((1, 1, 1), dtype=complex)
    K_diag = np.ones(1, dtype=complex)
    with pytest.raises(np.linalg.LinAlgError):
        Chi0DysonEquations.invert_dyson_like_equation(chi0_wGG, K_diag)
