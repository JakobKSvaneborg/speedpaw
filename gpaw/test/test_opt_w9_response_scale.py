import numpy as np
import pytest
from ase.build import bulk
from ase.dft import monkhorst_pack

import gpaw.fftw as fftw
from gpaw import GPAW, PW
from gpaw.cgpaw import evaluate_mpa_poly
from gpaw.mpi import serial_comm, world
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.pw.descriptor import PWDescriptor
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.bse import BSE
from gpaw.response.coulomb_kernels import _get_integrated_kernel_cached
from gpaw.response.df import DielectricFunction
from gpaw.response.frequencies import NonLinearFrequencyDescriptor
from gpaw.response.fxc_kernels import (AdiabaticFXCCalculator, FXCKernel,
                                       calculate_dG_GGv)
from gpaw.response.integrators import Hilbert, HilbertOpticalLimit
from gpaw.response.localft import LocalPAWFTCalculator, add_LSDA_trans_fxc
from gpaw.response.mpa_interpolation import RESolver
from gpaw.response.pair import KPointPairFactory
from gpaw.response.paw import (MatrixElementPAWCorrectionData,
                               get_pair_density_paw_corrections)
from gpaw.response.pw_parallelization import Blocks1D
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.screened_interaction import (MPAHWModel, _transpose_gGp,
                                                _transpose_WgG)


@pytest.mark.response
def test_issue56_real_gamma_optical_and_intraband(in_tmp_dir):
    """Regression test for GitHub Issue #56: real Gamma-only .gpw optical &
    intraband pair densities must not crash with dtype mismatch."""
    atoms = bulk('Al', 'fcc', a=4.05)
    gpw_real = 'al_gamma_real.gpw'
    gpw_cplx = 'al_gamma_cplx.gpw'

    if world.rank == 0:
        calc_r = GPAW(mode=PW(200), kpts={'size': (1, 1, 1), 'gamma': True},
                      nbands=8,
                      occupations={'name': 'fermi-dirac', 'width': 0.1},
                      communicator=serial_comm, txt=None)
        atoms.calc = calc_r
        atoms.get_potential_energy()
        calc_r.write(gpw_real, mode='all')

        calc_c = GPAW(mode=PW(200, force_complex_dtype=True),
                      kpts={'size': (1, 1, 1), 'gamma': True},
                      nbands=8,
                      occupations={'name': 'fermi-dirac', 'width': 0.1},
                      communicator=serial_comm, txt=None)
        atoms.calc = calc_c
        atoms.get_potential_energy()
        calc_c.write(gpw_cplx, mode='all')
    world.barrier()

    gs_r = ResponseGroundStateAdapter.from_gpw_file(gpw_real)
    gs_c = ResponseGroundStateAdapter.from_gpw_file(gpw_cplx)
    assert np.issubdtype(gs_r.dtype, np.floating)
    assert np.issubdtype(gs_c.dtype, np.complexfloating)

    ctx = ResponseContext(txt=None, comm=world)
    fac_r = KPointPairFactory(gs_r, ctx)
    fac_c = KPointPairFactory(gs_c, ctx)
    pc_r = fac_r.pair_calculator()
    pc_c = fac_c.pair_calculator()

    # 1. make_derivative preserves real dtype for real GS
    d_r = pc_r.make_derivative(0, 0, 0, 4)
    assert d_r.dtype == np.float64

    # 2. Optical pair velocity (single & batched) + partial pair density
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 1.5, gs_r.gd)
    paw_r = gs_r.pair_density_paw_corrections(qpd)
    kp_r = fac_r.get_kpoint_pair(qpd, 0, 0, 0, 6, 0, 6)
    kp_c = fac_c.get_kpoint_pair(qpd, 0, 0, 0, 6, 0, 6)

    v_single = pc_r.calculate_optical_pair_velocity(0, kp_r.kpt1, kp_r.kpt2)
    assert v_single.shape == (6, 3) and v_single.dtype == np.complex128
    v_batch = pc_r._calculate_optical_pair_velocity_batch(
        np.arange(4), kp_r.kpt1, kp_r.kpt2)
    assert np.allclose(v_batch[0], v_single, atol=1e-12)

    head_r = pc_r.get_optical_pair_density_head(
        qpd, kp_r, np.arange(4), np.arange(6))
    assert head_r.shape == (4, 6, 3)

    # Partial m_m triggers calculate_pair_density path
    n_part = pc_r.get_pair_density(
        qpd, kp_r, [0, 1], [0, 2, 4], pawcorr=paw_r)
    n_full = pc_r.get_pair_density(
        qpd, kp_r, [0, 1], np.arange(6), pawcorr=paw_r)
    assert np.allclose(n_part, n_full[:, [0, 2, 4]], atol=1e-12)

    # 3. Intraband pair density
    vel_r = pc_r.intraband_pair_density(kp_r.kpt1, np.arange(6))
    vel_c = pc_c.intraband_pair_density(kp_c.kpt1, np.arange(6))
    assert np.allclose(np.abs(vel_r), np.abs(vel_c), atol=1e-4)

    # 4. End-to-end DielectricFunction with intraband=True
    df_r = DielectricFunction(
        gpw_real, frequencies=[0.0, 2.0, 5.0], eta=0.2, hilbert=False,
        ecut=30, intraband=True, rate=0.05, txt=None)
    df_c = DielectricFunction(
        gpw_cplx, frequencies=[0.0, 2.0, 5.0], eta=0.2, hilbert=False,
        ecut=30, intraband=True, rate=0.05, txt=None)
    eps0_r, eps_r = df_r.get_dielectric_function()
    eps0_c, eps_c = df_c.get_dielectric_function()
    assert np.allclose(eps0_r, eps0_c, atol=1e-4)
    assert np.allclose(eps_r, eps_c, atol=1e-4)


@pytest.mark.response
def test_lazy_pwdescriptor_and_fft_many_parity():
    gd = GridDescriptor([16, 16, 16], np.eye(3) * 8.0, comm=serial_comm)
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gd)
    assert qpd.fftwflags == fftw.MEASURE
    # Plans must be created lazily, not in __init__
    assert qpd._fftplans is None

    rng = np.random.default_rng(7)
    for dt in (float, complex):
        pd = PWDescriptor(2.0, gd, dtype=dt)
        assert pd._fftplans is None
        for n in (1, 3, 7, 15, 19):
            f_nR = rng.standard_normal((n, *gd.N_c))
            if dt is complex:
                f_nR = f_nR + 1j * rng.standard_normal((n, *gd.N_c))
            out_many = pd.fft_many(f_nR, 0)
            out_ref = np.array([pd.fft(f_nR[i], 0) for i in range(n)])
            assert np.allclose(out_many, out_ref, atol=1e-12)

            out_buf = np.empty_like(out_many)
            pd.fft_many(f_nR, 0, out=out_buf)
            assert np.allclose(out_buf, out_ref, atol=1e-12)

            c_nG = out_many.copy()
            r_many = pd.ifft_many(c_nG, 0)
            r_ref = np.array([pd.ifft(c_nG[i], 0) for i in range(n)])
            assert np.allclose(r_many, r_ref, atol=1e-12)


@pytest.mark.response
def test_fxc_integer_Q_dG_mapping_and_tiled_add(tmp_path):
    if world.rank != 0:
        return
    gd_c = GridDescriptor([12, 12, 12], np.diag([6.0, 6.5, 7.0]),
                          comm=serial_comm)
    gd_f = GridDescriptor([24, 24, 24], np.diag([6.0, 6.5, 7.0]),
                          comm=serial_comm)
    ctx = ResponseContext(txt=None, comm=serial_comm)

    class _DummyLFT:
        gs = None
        context = ctx

    calc = AdiabaticFXCCalculator(_DummyLFT())
    for q_c in ([0.0, 0.0, 0.0], [0.25, 0.125, -0.25]):
        qpd = SingleQPWDescriptor.from_q(q_c, 1.5, gd_c, gammacentered=False)
        large_qpd = qpd.copy_with(ecut=4 * qpd.ecut, gammacentered=True,
                                  gd=gd_f)
        assert large_qpd._fftplans is None

        GG_shape, dG_K, Q_dG = calc.create_unfoldable_Q_dG_mapping(
            qpd, large_qpd)
        # Reference via brute-force Cartesian differences
        dG_GGv = calculate_dG_GGv(qpd)
        dG_Kv = dG_GGv.reshape(-1, 3)
        dG_dGv_ref, dG_K_ref = np.unique(
            dG_Kv.round(decimals=6), return_inverse=True, axis=0)
        Q_dG_ref = calc.create_Q_dG_map(large_qpd, dG_dGv_ref)

        rng = np.random.default_rng(123)
        fxc_Q = (rng.standard_normal(large_qpd.ngmax)
                 + 1j * rng.standard_normal(large_qpd.ngmax))

        kern_new = FXCKernel(fxc_Q[Q_dG], dG_K, GG_shape, qpd.gd.volume)
        kern_ref = FXCKernel(
            fxc_Q[Q_dG_ref], dG_K_ref, GG_shape, qpd.gd.volume)
        assert np.allclose(kern_new.get_Kxc_GG(), kern_ref.get_Kxc_GG(),
                           atol=1e-14)

        # Tiled _add_to matches dense get_Kxc_GG
        x_GG = np.zeros(GG_shape, dtype=complex)
        kern_new.add_to(x_GG)
        assert np.allclose(x_GG, kern_ref.get_Kxc_GG(), atol=1e-14)

        # .npz save/from_file roundtrip
        p = tmp_path / 'fxc_test.npz'
        kern_new.save(p)
        kern_loaded = FXCKernel.from_file(p)
        assert np.allclose(kern_loaded.get_Kxc_GG(), kern_ref.get_Kxc_GG(),
                           atol=1e-14)


@pytest.mark.response
def test_localft_shell_dedup_and_batched_paw_parity(in_tmp_dir):
    atoms = bulk('Fe', 'bcc', a=2.87)
    atoms.set_initial_magnetic_moments([2.2])
    gpw_file = 'fe_localft.gpw'
    if world.rank == 0:
        calc = GPAW(mode=PW(250), kpts=(2, 2, 2),
                    communicator=serial_comm, txt=None)
        atoms.calc = calc
        atoms.get_potential_energy()
        calc.write(gpw_file, mode='all')
    world.barrier()

    gs = ResponseGroundStateAdapter.from_gpw_file(gpw_file)
    ctx = ResponseContext(txt=None, comm=world)
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gs.gd)

    lft = LocalPAWFTCalculator(gs, ctx, rshelmax=4)
    from functools import partial
    add_f = partial(add_LSDA_trans_fxc, fxc='ALDA')
    f_fast = lft(qpd, add_f)

    # Compare against uncached non-deduplicated _add_paw_correction fallback
    nt_sR = lft.get_pseudo_density(qpd.gd)
    R_av, micro_setups = lft.extract_atom_centered_quantities()
    engine = lft.engine
    engine._add_f = add_f
    ft_G = engine.calculate_pseudo_contribution(qpd, nt_sR)
    nG = qpd.ngmax
    G_Gv = qpd.get_reciprocal_vectors(add_q=False)
    G_myG = engine._distribute_correction(nG)
    fPAW_ref = np.zeros(nG, dtype=complex)
    for a, (R_v, ms) in enumerate(zip(R_av, micro_setups)):
        engine._add_paw_correction(
            a, R_v, ms, G_myG, G_Gv[G_myG], fPAW_ref, _expand_cache=None)
    ctx.comm.sum(fPAW_ref)
    assert np.allclose(f_fast, ft_G + fPAW_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.response
def test_hilbert_batched_accumulate_parity():
    rng = np.random.default_rng(11)
    nw = 30
    nG = 24
    wd = NonLinearFrequencyDescriptor(0.2, 2.0, 6.0)
    nw = len(wd)
    blocks1d = Blocks1D(world, nG)

    batches = []
    for _ in range(7):
        m = 35
        n_mG = (rng.standard_normal((m, nG))
                + 1j * rng.standard_normal((m, nG)))
        deps_m = rng.uniform(-5.5, 5.5, m)
        batches.append((n_mG, deps_m))

    for eshift in (0.0, 0.15):
        out_ref = np.zeros((nw, blocks1d.nlocal, nG), dtype=complex)
        out_acc = np.zeros((nw, blocks1d.nlocal, nG), dtype=complex)
        t_ref = Hilbert(world, eshift=eshift)
        t_acc = Hilbert(world, eshift=eshift)
        # Force multiple flushes inside accumulate
        t_acc._max_buf_bytes = 20 * nG * 16
        for n_mG, deps_m in batches:
            t_ref.run(wd, n_mG.copy(), deps_m.copy(), out_ref)
            t_acc.accumulate(wd, n_mG, deps_m, out_acc)
        t_acc.finish(wd, out_acc)
        assert np.allclose(out_acc, out_ref, rtol=1e-12, atol=1e-12)

        # Optical limit wings
        w_ref = np.zeros((nw, 2, 3, nG), dtype=complex)
        w_acc = np.zeros((nw, 2, 3, nG), dtype=complex)
        o_ref = HilbertOpticalLimit(eshift=eshift)
        o_acc = HilbertOpticalLimit(eshift=eshift)
        o_acc._max_buf_bytes = 20 * nG * 16
        for n_mG, deps_m in batches:
            o_ref.run(wd, n_mG.copy(), deps_m.copy(), w_ref)
            o_acc.accumulate(wd, n_mG, deps_m, w_acc)
        o_acc.finish(wd, w_acc)
        assert np.allclose(w_acc, w_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.response
def test_mpa_cpp_and_pole_last_mpi_parity():
    rng = np.random.default_rng(99)
    nG = 13
    npols = 6
    blocks1d = Blocks1D(world, nG)
    myng = blocks1d.nlocal

    # 1. Verify _transpose_gGp vs _transpose_WgG across MPI ranks
    A_pgG = (rng.standard_normal((npols, myng, nG))
             + 1j * rng.standard_normal((npols, myng, nG)))
    A_gGp = np.ascontiguousarray(np.moveaxis(A_pgG, 0, -1))
    T_ref = _transpose_WgG(world, A_pgG, nG)
    T_new = _transpose_gGp(world, A_gGp, nG)
    assert np.allclose(np.moveaxis(T_new, -1, 0), T_ref, atol=1e-14)

    # 2. Verify solve_pole_last matches solve (single & multi-pole)
    for np_test in (1, 5):
        omega_w = np.concatenate([
            np.linspace(0.05, 1.5, np_test) + 0.02j,
            np.linspace(0.05, 1.5, np_test) + 0.8j,
        ])
        true_E = (np.linspace(0.2, 1.8, np_test)[None, None, :]
                  - 0.05j * np.ones((myng, nG, np_test)))
        true_R = rng.standard_normal((myng, nG, np_test)) + 0.1j
        X_wGG = np.einsum(
            'gGp,wgGp->wgG',
            2.0 * true_E * true_R,
            1.0 / (omega_w[:, None, None, None]**2 - true_E[None]**2))
        solver = RESolver(omega_w)
        E_pGG, R_pGG = solver.solve(X_wGG)
        E_gGp, R_gGp = solver.solve_pole_last(X_wGG)
        assert np.allclose(np.moveaxis(E_gGp, -1, 0), E_pGG, atol=1e-12)
        assert np.allclose(np.moveaxis(R_gGp, -1, 0), R_pGG, atol=1e-12)

    # 3. Verify contract_mpa_hw & evaluate_mpa_poly_8_9 against Python ref
    # Include occupied, Fermi-crossing, partial, and zero-weight inactive poles
    M = 75
    ot_gGp = np.ascontiguousarray(
        rng.uniform(0.1, 2.0, (myng, nG, npols))
        - 1j * rng.uniform(0.05, 0.4, (myng, nG, npols)))
    W_gGp = np.ascontiguousarray(
        rng.standard_normal((myng, nG, npols))
        + 1j * rng.standard_normal((myng, nG, npols)))
    # Zero out some trailing poles to test inactive-pole skipping
    if myng > 0:
        W_gGp[:, :, -2:] = 0.0
    deps_m = rng.uniform(-2.0, 2.0, M)
    occ_m = np.zeros(M, dtype=float)
    occ_m[:5] = 1.0
    occ_m[5:8] = [0.25, 0.5, 0.8]
    n_mG = (rng.standard_normal((M, nG))
            + 1j * rng.standard_normal((M, nG)))
    eta = 0.05
    factor = 0.37

    model_pl = MPAHWModel(W_gGp, ot_gGp, eta, factor, pole_last=True)
    model_pf = MPAHWModel(
        np.moveaxis(W_gGp, -1, 0), np.moveaxis(ot_gGp, -1, 0),
        eta, factor, pole_last=False)
    sig_pl, dsig_pl = model_pl.contract_HW(
        deps_m, occ_m, n_mG, blocks1d.myslice)
    sig_pf, dsig_pf = model_pf.contract_HW(
        deps_m, occ_m, n_mG, blocks1d.myslice)
    assert np.allclose(sig_pl, sig_pf, atol=1e-13)
    assert np.allclose(dsig_pl, dsig_pf, atol=1e-13)

    # Direct Python reference for get_HW and contract_HW
    sig_ref = np.zeros(M, dtype=complex)
    dsig_ref = np.zeros(M, dtype=complex)
    for m in range(M):
        S_gG, dS_gG = model_pl.get_HW(deps_m[m], occ_m[m])
        myn_g = n_mG[m, blocks1d.myslice]
        nc_G = n_mG[m].conj()
        sig_ref[m] = myn_g @ S_gG @ nc_G
        dsig_ref[m] = myn_g @ dS_gG @ nc_G
    assert np.allclose(sig_pl, sig_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(dsig_pl, dsig_ref, rtol=1e-12, atol=1e-12)

    # Check both trailing=0 and trailing=1 for f in (0.0, 0.35, 1.0)
    ot_pGG = np.ascontiguousarray(np.moveaxis(ot_gGp, -1, 0))
    W_pGG = np.ascontiguousarray(np.moveaxis(W_gGp, -1, 0))
    for f_val in (0.0, 0.35, 1.0):
        x0 = np.empty((myng, nG), dtype=complex)
        dx0 = np.empty((myng, nG), dtype=complex)
        x1 = np.empty((myng, nG), dtype=complex)
        dx1 = np.empty((myng, nG), dtype=complex)
        evaluate_mpa_poly(x0, dx0, 0.42, f_val, ot_pGG, W_pGG, eta, factor, 0)
        evaluate_mpa_poly(x1, dx1, 0.42, f_val, ot_gGp, W_gGp, eta, factor, 1)
        assert np.allclose(x0, x1, rtol=1e-13, atol=1e-13)
        assert np.allclose(dx0, dx1, rtol=1e-13, atol=1e-13)


@pytest.mark.response
def test_coulomb_integrated_kernel_streaming_parity():
    from scipy.special import j0, j1, k0, k1

    cell_cv = np.array([[5.1, 0.3, 0.0], [0.2, 5.4, 0.1], [0.0, 0.0, 8.0]])
    icell_cv = np.linalg.inv(cell_cv).T
    B_cv = 2 * np.pi * icell_cv
    volume = abs(float(np.linalg.det(cell_cv)))
    N_c = np.array([3, 3, 2])
    N = 12

    cases = [
        (None, (True, True, True), False, (0.0, 0.0, 0.0)),
        (None, (True, True, True), False, (0.1, -0.05, 0.2)),
        ('2D', (True, True, False), True, (0.0, 0.0, 0.0)),
        ('2D', (True, True, False), False, (0.05, 0.1, 0.0)),
        ('1D', (False, False, True), True, (0.0, 0.0, 0.0)),
        ('0D', (False, False, False), False, (0.0, 0.0, 0.0)),
    ]
    for trunc, pbc_key, reduced, q_key in cases:
        _get_integrated_kernel_cached.cache_clear()
        v_opt, sv_opt = _get_integrated_kernel_cached(
            q_key, tuple(cell_cv.ravel()), tuple(int(x) for x in N_c),
            pbc_key, trunc, reduced, False, N)

        pbc_c = np.array(pbc_key, dtype=bool)
        Nf_c = np.array([N, N, N])
        if reduced:
            Nf_c[np.where(~pbc_c)[0]] = 1
        q_qc = monkhorst_pack(Nf_c) / N_c + np.array(q_key)
        q_qv = q_qc @ B_cv
        Nn_c = np.where(~pbc_c)[0]
        Np_c = np.where(pbc_c)[0]
        if trunc is None:
            V_q = 4 * np.pi / (q_qv**2).sum(axis=1)
        elif trunc == '2D':
            R = cell_cv[Nn_c[0], Nn_c[0]] / 2.
            qp = np.sqrt(q_qv[:, Np_c[0]]**2 + q_qv[:, Np_c[1]]**2)
            qn = q_qv[:, Nn_c[0]]
            V_q = (4 * np.pi / (q_qv**2).sum(axis=1)) * (
                1.0 + np.exp(-qp * R) * (qn / qp * np.sin(qn * R)
                                         - np.cos(qn * R)))
        elif trunc == '1D':
            R = abs(np.linalg.det(cell_cv[Nn_c, :][:, Nn_c]) / np.pi)**0.5
            qnR = np.sqrt(q_qv[:, Nn_c[0]]**2 + q_qv[:, Nn_c[1]]**2) * R
            qpR = np.abs(q_qv[:, Np_c[0]]) * R
            V_q = (4 * np.pi / (q_qv**2).sum(axis=1)) * (
                1.0 + qnR * j1(qnR) * k0(qpR) - qpR * j0(qnR) * k1(qpR))
        else:
            R = (3 * volume / (4 * np.pi))**(1. / 3.)
            q2 = (q_qv**2).sum(axis=1)
            V_q = (4 * np.pi / q2) * (1.0 - np.cos(np.sqrt(q2) * R))
        v_ref = float(np.sum(V_q) / len(V_q))
        sv_ref = float(np.sum(np.sqrt(V_q)) / len(V_q))
        assert np.isclose(v_opt, v_ref, rtol=1e-13, atol=1e-13)
        assert np.isclose(sv_opt, sv_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.response
def test_bse_haydock_k_owned_mpi_parity(in_tmp_dir):
    atoms = bulk('Si', 'diamond', a=5.43)
    gpw_file = 'si_bse_haydock_w9.gpw'
    if world.rank == 0:
        calc = GPAW(mode=PW(200), kpts={'size': (2, 2, 2), 'gamma': True},
                    nbands=10, communicator=serial_comm, txt=None)
        atoms.calc = calc
        atoms.get_potential_energy()
        calc.write(gpw_file, mode='all')
    world.barrier()

    w_w = np.linspace(0.0, 10.0, 41)
    for deps_max in (1000.0, 6.0):
        eps_dense = np.empty(len(w_w), dtype=complex)
        if world.rank == 0:
            bse_dense = BSE(gpw_file, valence_bands=range(2, 4),
                            conduction_bands=range(4, 6),
                            ecut=30, nbands=8, mode='BSE',
                            deps_max=deps_max,
                            comm=serial_comm, txt=None)
            eps_dense[:] = bse_dense.get_dielectric_function(
                w_w=w_w, eta=0.3, write_eig=None)[1]
        world.broadcast(eps_dense, 0)

        bse_hay = BSE(gpw_file, valence_bands=range(2, 4),
                      conduction_bands=range(4, 6),
                      ecut=30, nbands=8, mode='BSE',
                      deps_max=deps_max, solver='haydock',
                      haydock_max_iter=80, haydock_tol=1e-8, txt=None)
        eps_hay = bse_hay.get_dielectric_function(
            w_w=w_w, eta=0.3, write_eig=None)[1]
        assert np.allclose(eps_hay, eps_dense, rtol=1e-4, atol=1e-4)


@pytest.mark.response
def test_extreme_scale_paw_phase_tiling_parity(in_tmp_dir):
    atoms = bulk('Si', 'diamond', a=5.43).repeat((2, 2, 1))
    gpw_file = 'si_paw_tile.gpw'
    if world.rank == 0:
        calc = GPAW(mode=PW(200), kpts=(1, 1, 1),
                    communicator=serial_comm, txt=None)
        atoms.calc = calc
        atoms.get_potential_energy()
        calc.write(gpw_file, mode='all')
    world.barrier()

    gs = ResponseGroundStateAdapter.from_gpw_file(gpw_file)
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gs.gd)

    paw_res = get_pair_density_paw_corrections(
        gs.pawdatasets, qpd, gs.spos_ac, gs.atomrotations)
    paw_tile = get_pair_density_paw_corrections(
        gs.pawdatasets, qpd, gs.spos_ac, gs.atomrotations,
        max_phase_bytes=0)
    assert paw_res._x_aG is not None
    assert paw_tile._x_aG is None
    assert paw_tile._phase_terms is not None

    # Exact parity on contract, multiply, reduce_ecut, remap, almost_equal
    rng = np.random.default_rng(55)
    Bn, Bm = 3, 5
    nG = qpd.ngmax
    P1_ani = [rng.standard_normal((Bn, pd.ni))
              + 1j * rng.standard_normal((Bn, pd.ni))
              for pd in gs.pawdatasets.by_atom]
    P2_ami = [rng.standard_normal((Bm, pd.ni))
              + 1j * rng.standard_normal((Bm, pd.ni))
              for pd in gs.pawdatasets.by_atom]

    out_res = np.zeros((Bn, Bm, nG), dtype=complex)
    out_tile = np.zeros((Bn, Bm, nG), dtype=complex)
    paw_res.contract(P1_ani, P2_ami, out_res)
    paw_tile.contract(P1_ani, P2_ami, out_tile)
    assert np.allclose(out_tile, out_res, atol=1e-12)

    C_res = paw_res.multiply(P1_ani, 1)
    C_tile = paw_tile.multiply(P1_ani, 1)
    for ca, cb in zip(C_res, C_tile):
        assert np.allclose(ca, cb, atol=1e-12)

    # Remap (both matching G_Gv and arbitrary G_Gv + time reversal sign=-1)
    qG_Gv = qpd.get_reciprocal_vectors(add_q=True)
    M_vv = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for sign in (1, -1):
        r_res = paw_res.remap(M_vv, qG_Gv, 0, sign)
        r_tile = paw_tile.remap(M_vv, qG_Gv, 0, sign)
        assert r_tile._x_aG is None
        assert r_tile.almost_equal(r_res, np.arange(nG))
        # Second chained remap with perturbed G_Gv tests multi-term fallback
        G_alt = qG_Gv * 0.9
        r2_res = r_res.remap(M_vv.T, G_alt, 0, -sign)
        r2_tile = r_tile.remap(M_vv.T, G_alt, 0, -sign)
        assert r2_tile._x_aG is None
        assert r2_tile.almost_equal(r2_res, np.arange(nG))

    # reduce_ecut
    sub_G = np.arange(0, nG, 2)
    red_res = paw_res.reduce_ecut(sub_G)
    red_tile = paw_tile.reduce_ecut(sub_G)
    assert red_tile._x_aG is None
    assert red_tile.almost_equal(red_res, np.arange(len(sub_G)))

    # MatrixElementPAWCorrectionData tiled phases
    natoms = len(gs.spos_ac)
    pos_av = gs.spos_ac @ qpd.gd.cell_cv
    ni = gs.pawdatasets.by_atom[0].ni
    Fbar = [rng.standard_normal((nG, ni, ni))
            + 1j * rng.standard_normal((nG, ni, ni))]
    r_by_atom = np.zeros(natoms, dtype=int)
    me_res = MatrixElementPAWCorrectionData(
        Fbar, r_by_atom, np.exp(-1j * (pos_av @ qG_Gv.T)))
    me_tile = MatrixElementPAWCorrectionData(
        Fbar, r_by_atom, None,
        phase_terms=((pos_av, -qG_Gv),))
    assert me_tile._x_aG is None
    assert np.allclose(me_tile[0], me_res[0], atol=1e-13)
    h1 = np.array([0, 0, 1, 2])
    h2 = np.array([1, 3, 2, 4])
    t_res = np.zeros((len(h1), nG), dtype=complex)
    t_tile = np.zeros((len(h1), nG), dtype=complex)
    me_res.contract_transitions(P1_ani, P2_ami, h1, h2, t_res)
    me_tile.contract_transitions(P1_ani, P2_ami, h1, h2, t_tile)
    assert np.allclose(t_tile, t_res, atol=1e-12)


@pytest.mark.response
def test_pwacf_separable_phase_memory_cap(monkeypatch):
    import gpaw.core.pwacf as pwacf_mod
    from gpaw.core import PWDesc, UGDesc
    from gpaw.spline import Spline

    grid = UGDesc(cell=[6.0, 6.0, 6.0], size=[16, 16, 16], comm=serial_comm)
    pw = PWDesc(ecut=5.0, cell=grid.cell, comm=serial_comm)
    spl = Spline.from_data(0, 1.5, np.exp(-np.linspace(0, 3, 40)**2))
    spos_ac = np.array([[0.1, 0.2, 0.3], [0.5, 0.6, 0.7], [0.8, 0.1, 0.4]])

    lfc_cached = pwacf_mod.PWAtomCenteredFunctions(
        [[spl], [spl], [spl]], spos_ac, pw)
    a_G = pw.zeros()
    rng = np.random.default_rng(7)
    a_G.data[:] = (rng.standard_normal(a_G.data.shape)
                   + 1j * rng.standard_normal(a_G.data.shape))
    c_ref = lfc_cached.integrate(a_G)

    monkeypatch.setattr(pwacf_mod, '_SEP_PHASE_CACHE_MAX_BYTES', 0)
    monkeypatch.setattr(pwacf_mod, '_ATOM_BLOCK_NI_THRESHOLD', 1)
    monkeypatch.setattr(pwacf_mod, '_ATOM_TILE_MAX_NI', 2)
    lfc_stream = pwacf_mod.PWAtomCenteredFunctions(
        [[spl], [spl], [spl]], spos_ac, pw)
    c_stream = lfc_stream.integrate(a_G)
    assert np.allclose(c_stream.data, c_ref.data, atol=1e-13)
    assert lfc_stream._lfc._sep_phase_c is None
    for tiles in lfc_stream._lfc._tiles_cache.values():
        for tile in tiles:
            assert tile.sep_phase_c is None

    out_ref = pw.zeros()
    out_stream = pw.zeros()
    lfc_cached.add_to(out_ref, c_ref)
    lfc_stream.add_to(out_stream, c_stream)
    assert np.allclose(out_stream.data, out_ref.data, atol=1e-13)


def test_integrators_audit_fixes_and_mpa_zero_denom():
    """Checks for response integrator bounds/reuse, dict XC, & MPA."""
    from gpaw.response.integrators import GenericUpdate
    from gpaw.response.localft import _get_cached_xc

    # 1. Dict XC spec must not crash with unhashable TypeError
    xc = _get_cached_xc({'name': 'LDA'})
    assert xc is not None

    # 2. HilbertOpticalLimit with omega_w[0] > 0 (w_m == -1 must be skipped)
    class _ShiftedWD:
        def __init__(self, omega_w):
            self.omega_w = np.asarray(omega_w, dtype=float)
            self.wmax = len(self.omega_w)

        def get_floor_index(self, o_m):
            return np.searchsorted(self.omega_w, o_m, side='right') - 1

    omega_w = np.array([1.0, 2.0, 3.0, 4.0])
    wd = _ShiftedWD(omega_w)
    deps_m = np.array([0.2, 1.5, 2.5])
    rng = np.random.default_rng(7)
    n_mG = (rng.standard_normal((3, 5))
            + 1j * rng.standard_normal((3, 5)))
    task_acc = HilbertOpticalLimit()
    task_run = HilbertOpticalLimit()
    out_acc = np.zeros((len(omega_w), 2, 3, 5), dtype=complex)
    out_run = np.zeros_like(out_acc)
    task_acc.accumulate(wd, n_mG, deps_m, out_acc)
    task_acc.finish(wd, out_acc)
    task_run.run(wd, n_mG, deps_m, out_run)
    np.testing.assert_allclose(out_acc, out_run, atol=1e-14)

    # Target switch auto-flushes first output before buffering second
    out_b = np.zeros_like(out_acc)
    task_acc.accumulate(wd, n_mG, deps_m, out_acc)
    task_acc.accumulate(wd, n_mG, deps_m, out_b)
    task_acc.finish(wd, out_b)
    np.testing.assert_allclose(out_acc, 2.0 * out_run, atol=1e-14)
    np.testing.assert_allclose(out_b, out_run, atol=1e-14)

    # 3. GenericUpdate.run with F-contiguous n_mG
    wd_c = NonLinearFrequencyDescriptor(0.2, 2.0, 6.0)
    out_c = np.zeros((wd_c.wmax, 5, 5), dtype=complex)
    out_f = np.zeros_like(out_c)
    gu = GenericUpdate(0.1, serial_comm)
    gu.run(wd_c, np.ascontiguousarray(n_mG), deps_m.copy(), out_c)
    gu.run(wd_c, np.asfortranarray(n_mG), deps_m.copy(), out_f)
    np.testing.assert_allclose(out_f, out_c, atol=1e-14)

    # 4. evaluate_mpa_poly exact zero denominator fallback initializes outputs
    W = np.array([[[1.0 + 0.0j]]])
    ot = np.array([[[1.0 + 0.0j]]])
    x = np.zeros((1, 1), dtype=complex)
    dx = np.zeros((1, 1), dtype=complex)
    evaluate_mpa_poly(x, dx, 1.0, 0.0, ot, W, 0.0, 1.0, 0)
    assert np.isnan(x[0, 0].real) and np.isnan(dx[0, 0].real)
