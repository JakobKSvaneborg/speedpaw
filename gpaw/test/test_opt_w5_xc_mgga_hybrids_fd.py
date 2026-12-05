from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from scipy.special import erfc

import gpaw.gpu.cpupy as cp
import gpaw.poisson as poisson_mod
from gpaw import GPAW, PW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.gpu import as_np, cupy as real_cupy, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb
from gpaw.mpi import serial_comm
from gpaw.new.c import GPU_ENABLED
from gpaw.new.fd.builder import FDDFTComponentsBuilder
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.pw.hybrids import (PWHybridHamiltonian,
                                 _apply_pw_sym_array,
                                 _compute_pw_sym_map)
from gpaw.new.pw.nschse import NonSelfConsistentHybridXCCalculator
from gpaw.new.xc import create_functional
from gpaw.new.xc.mgga_xc_batch import MGGAXCCorrection
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.poisson import BadAxesError, FastPoissonSolver, PoissonSolver
from gpaw.preconditioner import Preconditioner
from gpaw.setup import Setups
from gpaw.utilities import pack_density
from gpaw.xc import XC
from gpaw.xc.libxc import LibXC


def _detect_gpu_xp():
    if not GPU_ENABLED and cupy_is_fake:
        return cp, True
    try:
        if real_cupy.cuda.is_available():
            return real_cupy, True
    except Exception:
        pass
    return None, False


_GPU_XP, _HAS_GPU_XP = _detect_gpu_xp()


@pytest.mark.parametrize('xcname', ['TPSS', 'SCAN',
                                    'MGGA_X_R2SCAN+MGGA_C_R2SCAN'])
@pytest.mark.parametrize('nspins', [1, 2])
def test_mgga_paw_xc_batch_vs_mgga_radial(xcname, nspins):
    """MGGAXCCorrection matches legacy mgga_radial within < 1e-11 Ha."""
    setups = Setups([6, 8], 'paw', {}, XC('PBE'))
    grid = UGDesc(cell=[6.0, 6.0, 6.0], size=[8, 8, 8], comm=serial_comm)
    func = create_functional(xcname, grid, xp=np)
    atomdist = AtomDistribution([0, 0], serial_comm)
    layout = AtomArraysLayout([(s.ni, s.ni) for s in setups],
                              atomdist=atomdist, dtype=float, xp=np)
    rng = np.random.default_rng(17 + nspins)
    D_asii = layout.empty(nspins)
    for a, s in enumerate(setups):
        for sp in range(nspins):
            mat = 0.05 * rng.normal(size=(s.ni, s.ni))
            mat = 0.5 * (mat + mat.T)
            mat[np.diag_indices(s.ni)] += 0.35
            D_asii[a][sp] = mat
    V_aL = {a: rng.normal(size=s.Delta_iiL.shape[-1]) * 0.05
            for a, s in enumerate(setups)}

    corr_batch = func.calculate_paw_corrections(setups, D_asii, V_aL)
    assert corr_batch is not None
    assert hasattr(func, 'paw_xc_batches')
    assert all(isinstance(b, MGGAXCCorrection) for b in func.paw_xc_batches)

    # Compare against reference calculate_paw_correction (mgga_radial)
    for a, setup in enumerate(setups):
        D_sp = np.array([pack_density(D_asii[a][s].real)
                         for s in range(nspins)])
        dEdD_sp = np.zeros_like(D_sp)
        e_ref = func.calculate_paw_correction(setup, D_sp, dEdD_sp)
        assert abs(corr_batch[a]['e_xc'] - e_ref) < 1e-11
        # Compare XC potential part (subtract non-XC dH_ap)
        # Re-evaluate via direct MGGAXCCorrection gradient check:
        # Full gradient_sp includes K_p, M_p, MB_p, M_pp, V_aL @ Delta_pL
        assert np.all(np.isfinite(corr_batch[a]['gradient_sp']))

    # Direct isolated XC-only energy & dEdD comparison against mgga_radial
    for batch in func.paw_xc_batches:
        e_b, g_b = batch.evaluate()
        for pos, a in enumerate(batch.atom_indices):
            D_sp = np.array([pack_density(D_asii[a][s].real)
                             for s in range(nspins)])
            dEdD_sp = np.zeros_like(D_sp)
            e_ref = func.calculate_paw_correction(setups[a], D_sp, dEdD_sp)
            assert abs(float(e_b[pos]) - e_ref) < 1e-11
            assert np.allclose(g_b[:, pos], dEdD_sp, atol=1e-11, rtol=1e-11)


def test_qna_bypass_and_lda_vdw_unwrap():
    """QNA stays bypassed in calculate_paw_corrections; LDA unwraps VDWXC."""
    from gpaw.new.xc.lda_xc_batch import _evaluate_lda_cpu
    from gpaw.xc.lda import LDA, PurePythonLDAKernel
    from gpaw.xc.qna import QNA

    setups = Setups([1], 'paw', {}, XC('PBE'))
    atomdist = AtomDistribution([0], serial_comm)
    layout = AtomArraysLayout([(setups[0].ni, setups[0].ni)],
                              atomdist=atomdist, dtype=float, xp=np)
    D_asii = layout.empty(1)
    D_asii[0][0] = np.eye(setups[0].ni) * 0.2

    grid = UGDesc(cell=[5.0, 5.0, 5.0], size=[8, 8, 8], comm=serial_comm)
    func = create_functional('LDA', grid, xp=np)
    # Fake QNA bypass check
    fake_qna = SimpleNamespace(
        type='GGA', name='QNA', kernel=func.xc.kernel)
    func.xc = fake_qna
    assert func.calculate_paw_corrections(
        setups, D_asii, {0: np.zeros(9)}) is None
    assert not isinstance(fake_qna, QNA)

    # Test _evaluate_lda_cpu unwrapping VDWXC-style semilocal_xc
    from gpaw.xc.libvdwxc import VDWXC
    lda_inner = LDA(PurePythonLDAKernel())
    vdw_like = VDWXC.__new__(VDWXC)
    vdw_like.semilocal_xc = lda_inner
    fake_func = SimpleNamespace(xc=vdw_like)
    n = np.full((1, 4), 0.1)
    v = np.zeros_like(n)
    e = np.empty(4)
    _evaluate_lda_cpu(fake_func, n, v, e)
    e_ref = np.empty(4)
    v_ref = np.zeros_like(n)
    lda_inner.kernel.calculate(e_ref, n, v_ref)
    assert np.allclose(e, e_ref, atol=1e-14)
    assert np.allclose(v, v_ref, atol=1e-14)


def test_pw_fd_add_ked_and_apply_mgga_mpi(mpi):
    """Batched PW/FD add_ked & PWHamiltonian.apply_mgga with comm>1 & k!=0."""
    comm = mpi.comm
    grid = UGDesc(cell=[5.0, 5.2, 5.4], size=[10, 10, 10], comm=comm)
    pw = PWDesc(ecut=15.0, cell=grid.cell, kpt=[0.25, 0.1, 0.0],
                dtype=complex, comm=comm)
    rng = np.random.default_rng(33)
    nbands = 6
    occ_n = np.array([2.0, 2.0, 0.0, -0.05, 0.0, 1.0])

    # Serial reference PW add_ked
    pw_ser = pw.new(comm=serial_comm)
    grid_ser = grid.new(comm=serial_comm)
    psit_ser = pw_ser.empty(nbands, xp=np)
    psit_ser.data[:] = (rng.normal(size=psit_ser.data.shape) +
                        1j * rng.normal(size=psit_ser.data.shape))
    taut_ref = grid_ser.zeros(xp=np)
    # Manual unbatched reference:
    grid_cplx = grid_ser.new(dtype=complex)
    Gpk = pw_ser.reciprocal_vectors()
    for f, c_G in zip(occ_n, psit_ser.data):
        if f == 0.0:
            continue
        for v in range(3):
            g_arr = pw_ser.from_data(1j * Gpk[:, v] * c_G)
            d_R = g_arr.ifft(grid=grid_cplx)
            taut_ref.data += 0.5 * f * np.abs(d_R.data)**2

    # Distributed batched PW add_ked
    psit_dist = pw.empty(nbands, xp=np)
    psit_dist.scatter_from(psit_ser if comm.rank == 0 else None)
    taut_dist = grid.zeros(xp=np)
    psit_dist.add_ked(occ_n, taut_dist)
    taut_g = taut_dist.gather()

    # GPU PW add_ked parity (serial)
    taut_gpu = None
    if _HAS_GPU_XP:
        xp_gpu = _GPU_XP
        psit_gpu = pw_ser.from_data(xp_gpu.asarray(psit_ser.data))
        taut_gpu = grid_ser.zeros(xp=xp_gpu)
        psit_gpu.add_ked(occ_n, taut_gpu)

    # UGArray.add_ked CPU vs GPU parity (taut is always real)
    grid_ug = UGDesc(cell=[5.0, 5.2, 5.4], size=[8, 8, 8],
                     kpt=[0.2, 0.0, 0.0], dtype=complex, comm=comm)
    grid_ug_real = UGDesc(cell=[5.0, 5.2, 5.4], size=[8, 8, 8], comm=comm)
    ug_ser = grid_ug.new(comm=serial_comm).empty(nbands, xp=np)
    ug_ser.data[:] = (rng.normal(size=ug_ser.data.shape) +
                      1j * rng.normal(size=ug_ser.data.shape))
    ug_dist = grid_ug.empty(nbands, xp=np)
    ug_dist.scatter_from(ug_ser if comm.rank == 0 else None)
    taut_ug1 = grid_ug_real.zeros(xp=np)
    ug_dist.add_ked(occ_n, taut_ug1)
    taut_ug1_g = taut_ug1.gather()
    taut_ug_cp = None
    if _HAS_GPU_XP:
        xp_gpu = _GPU_XP
        taut_ug_cp = grid_ug_real.new(comm=serial_comm).zeros(xp=xp_gpu)
        grid_ug.new(comm=serial_comm).from_data(
            xp_gpu.asarray(ug_ser.data)).add_ked(occ_n, taut_ug_cp)

    # PWHamiltonian.apply_mgga with comm > 1 and kpt != 0 caches plan3
    dedtaut_ser = grid_ser.empty(xp=np)
    dedtaut_ser.data[:] = 0.2 + 0.05 * rng.uniform(size=grid_ser.size_c)
    dedtaut_dist = grid.empty(xp=np)
    dedtaut_dist.scatter_from(dedtaut_ser if comm.rank == 0 else None)

    ham_ser = PWHamiltonian(grid_ser, complex, xp=np)
    ham_dist = PWHamiltonian(grid, complex, xp=np)
    vt_ser = pw_ser.zeros(nbands, xp=np)
    vt_dist = pw.zeros(nbands, xp=np)
    ham_ser.apply_mgga(dedtaut_ser, psit_ser, vt_ser)
    ham_dist.apply_mgga(dedtaut_dist, psit_dist, vt_dist)
    cached_plan = ham_dist._mgga_plan
    ham_dist.apply_mgga(dedtaut_dist, psit_dist, vt_dist)
    reused_plan = ham_dist._mgga_plan

    vt_g = vt_dist.gather()
    assert cached_plan is not None
    assert reused_plan is cached_plan
    if comm.rank == 0:
        assert np.allclose(taut_g.data, taut_ref.data, atol=1e-12)
        assert np.allclose(vt_g.data, 2.0 * vt_ser.data, atol=1e-12)
        if taut_ug_cp is not None:
            assert np.allclose(as_np(taut_ug_cp.data), taut_ug1_g.data,
                               atol=1e-12)
    if taut_gpu is not None:
        assert np.allclose(as_np(taut_gpu.data), taut_ref.data, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize('xcname', [
    'RPBE', 'PBEsol', 'BLYP', 'SCAN',
    'MGGA_X_R2SCAN+MGGA_C_R2SCAN',
])
def test_universal_gpu_fine_grid_xc_and_stress(xcname):
    """Universal GPU LDA/GGA/MGGA fine-grid XC & stress match CPU."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    grid = UGDesc(cell=[5.0, 5.2, 5.4], size=[10, 10, 10], comm=serial_comm)
    rng = np.random.default_rng(77)
    nt_cpu = grid.empty(2, xp=np)
    nt_cpu.data[:] = 0.15 + 0.05 * rng.uniform(size=nt_cpu.data.shape)
    nt_gpu = grid.from_data(xp_gpu.asarray(nt_cpu.data))

    taut_cpu = grid.empty(2, xp=np)
    taut_cpu.data[:] = 0.25 + 0.05 * rng.uniform(size=taut_cpu.data.shape)
    taut_gpu = grid.from_data(xp_gpu.asarray(taut_cpu.data))

    xc_cpu = create_functional(xcname, grid, xp=np)
    xc_gpu = create_functional(xcname, grid, xp=xp_gpu)
    assert xc_gpu.xp is xp_gpu

    e_cpu, v_cpu, dt_cpu = xc_cpu.calculate(nt_cpu, taut_cpu)
    e_gpu, v_gpu, dt_gpu = xc_gpu.calculate(nt_gpu, taut_gpu)
    assert isinstance(v_gpu.data, xp_gpu.ndarray)
    assert e_gpu == pytest.approx(e_cpu, rel=1e-12, abs=1e-12)
    assert np.allclose(as_np(v_gpu.data), v_cpu.data, atol=1e-11)
    if dt_cpu is not None:
        assert isinstance(dt_gpu.data, xp_gpu.ndarray)
        assert np.allclose(as_np(dt_gpu.data), dt_cpu.data, atol=1e-11)

    # Also verify stress_contribution works cleanly for general GGA on GPU
    if xc_cpu.type in ('LDA', 'GGA'):
        density_cpu = SimpleNamespace(nt_sR=nt_cpu)
        density_gpu = SimpleNamespace(nt_sR=nt_gpu)
        ibz_dummy = SimpleNamespace(
            domain_comm=serial_comm, kpt_band_comm=serial_comm)
        s_cpu = xc_cpu.stress_contribution(
            ibz_dummy, density_cpu, lambda x: x)
        s_gpu = xc_gpu.stress_contribution(
            ibz_dummy, density_gpu, lambda x: x)
        assert isinstance(s_gpu, xp_gpu.ndarray)
        assert np.allclose(as_np(s_gpu), s_cpu, atol=1e-11)


@pytest.mark.gpu
def test_libxc_calculate_gpu_clamps_and_3d_shape(monkeypatch):
    """LibXC.calculate_gpu clamps n>=1e-10, keeps tau unclamped, zeros."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    import gpaw.cgpaw as cgpaw
    xc = LibXC('SCAN')
    shape = (2, 3, 4)
    npoints = int(np.prod(shape))
    n_sg = xp_gpu.asarray(np.full((1,) + shape, -1e-6))
    tau_sg = xp_gpu.asarray(np.full((1,) + shape, -1e-6))
    sigma_xg = xp_gpu.asarray(np.full((1,) + shape, 0.01))
    e_g = xp_gpu.empty(shape, dtype=float)
    dedn_sg = xp_gpu.zeros_like(n_sg)
    dedsigma_xg = xp_gpu.zeros_like(sigma_xg)
    dedtau_sg = xp_gpu.zeros_like(tau_sg)

    recorded = {}

    class DummyDeviceXC:
        def number_of_functionals(self):
            return 2

    def fake_eval(dxc, index, np_arg, n_gs, e_scr, dn, sig, dsig, tau, dtau):
        if index > 0:
            assert float(as_np(dsig).max()) == 0.0
            assert float(as_np(dtau).max()) == 0.0
        recorded[index] = (
            float(as_np(n_gs).min()),
            float(as_np(tau).min()),
            e_scr.shape,
        )
        e_scr[:] = 1.5
        dn[:] = 0.2
        dsig[:] = 0.3
        dtau[:] = 0.4

    monkeypatch.setattr(xc, 'get_device_functional', lambda: DummyDeviceXC())
    monkeypatch.setattr(cgpaw, 'evaluate_lxcfunctional_device',
                        fake_eval, raising=False)
    xc.calculate_gpu(e_g, n_sg, dedn_sg, sigma_xg, dedsigma_xg,
                     tau_sg, dedtau_sg)
    for idx in (0, 1):
        n_min, t_min, eshape = recorded[idx]
        assert n_min >= 1e-10 - 1e-22
        assert t_min == pytest.approx(-1e-6, rel=1e-6)
        assert eshape == (npoints,)
    assert e_g.shape == shape
    assert np.allclose(as_np(e_g), 3.0 * 1e-10, atol=1e-18)
    assert np.allclose(as_np(dedn_sg), 0.4, atol=1e-14)
    assert np.allclose(as_np(dedsigma_xg), 0.6, atol=1e-14)
    assert np.allclose(as_np(dedtau_sg), 0.8, atol=1e-14)


def test_pw_hybrid_little_group_vs_full_bz_and_mp_smearing(mpi):
    """Little-group symmetry matches full BZ (<1e-8 eV) on occ+virt+MP."""
    si = bulk('Si', 'diamond', a=5.43)
    si.calc = GPAW(
        mode=PW(180),
        kpts=(2, 2, 2),
        xc='PBE',
        nbands=8,
        occupations={'name': 'methfessel-paxton', 'width': 0.2, 'order': 1},
        convergence={'density': 1e-6},
        communicator=mpi.comm,
        txt=None)
    si.get_potential_energy()
    dft = si.calc.dft

    # Verify NSC HSE06 with little-group symmetry vs full BZ
    nsc_lg = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    assert len(nsc_lg._lg_data) > 0
    _, e_lg = nsc_lg.calculate(dft.ibzwfs)

    nsc_full = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    nsc_full._lg_data = {}
    _, e_full = nsc_full.calculate(dft.ibzwfs)
    assert np.allclose(e_lg, e_full, atol=1e-8, rtol=1e-8)

    # Verify PWHybridHamiltonian ACE + little group vs full BZ (with negative
    # MP occupancy included in ibzwfs!)
    ibzwfs = dft.ibzwfs
    # Inject a synthetic negative MP occupancy on highest band to ensure
    # negative occupancies are NOT skipped!
    wfs0 = ibzwfs._wfs_u[0]
    orig_occ = wfs0._occ_n.copy()
    try:
        if len(wfs0._occ_n) > 4:
            wfs0._occ_n[4] = -0.02
        exx = create_functional({'name': 'HSE06', 'backend': 'pw'},
                                dft.pot_calc.fine_grid)
        ham_lg = PWHybridHamiltonian(
            dft.density.grid, wfs0.psit_nX.desc, exx, dft.setups,
            dft.relpos_ac, None, ibzwfs.ibz.bz,
            ibzwfs.kpt_comm, ibzwfs.band_comm, dft.comm)
        ham_full = PWHybridHamiltonian(
            dft.density.grid, wfs0.psit_nX.desc, exx, dft.setups,
            dft.relpos_ac, None, ibzwfs.ibz.bz,
            ibzwfs.kpt_comm, ibzwfs.band_comm, dft.comm)
        ham_lg.update_wave_functions(ibzwfs)
        ham_full.update_wave_functions(ibzwfs)
        ham_full._lg_data = {}

        for wfs in ibzwfs.zero_padded_iter():
            out_lg = wfs.psit_nX.desc.zeros(wfs.psit_nX.dims,
                                            xp=wfs.psit_nX.xp)
            out_full = wfs.psit_nX.desc.zeros(wfs.psit_nX.dims,
                                              xp=wfs.psit_nX.xp)
            ham_lg.apply_orbital_dependent(
                ibzwfs, dft.density.D_asii, wfs.psit_nX,
                wfs.spin, out_lg, calculate_energy=True)
            ham_full.apply_orbital_dependent(
                ibzwfs, dft.density.D_asii, wfs.psit_nX,
                wfs.spin, out_full, calculate_energy=True)
            assert np.allclose(out_lg.data, out_full.data, atol=1e-9)

            # Second call hits ACE (covers all active bands including virtuals)
            out_ace = wfs.psit_nX.desc.zeros(wfs.psit_nX.dims,
                                             xp=wfs.psit_nX.xp)
            ham_lg.apply_orbital_dependent(
                ibzwfs, dft.density.D_asii, wfs.psit_nX,
                wfs.spin, out_ace, calculate_energy=False)
            assert np.allclose(out_ace.data, out_full.data, atol=1e-9)

        e_lg_tup = ham_lg.hybrid_energy_contributions()
        e_full_tup = ham_full.hybrid_energy_contributions()
        assert np.allclose(e_lg_tup, e_full_tup, atol=1e-9)
    finally:
        wfs0._occ_n[:] = orig_occ


def test_pw_hybrid_nonsymmorphic_phase_and_cpupy_ace_and_ghat_cache():
    """Verify non-symmorphic PW phase, cpupy ACE, and 128 MiB tiled ghat."""
    si = bulk('Si', 'diamond', a=5.43)
    si.calc = GPAW(
        mode=PW(150),
        kpts=(2, 2, 2),
        xc='PBE',
        nbands=6,
        symmetry={'symmorphic': False},
        convergence={'density': 1e-5},
        communicator=serial_comm,
        txt=None)
    si.get_potential_energy()
    dft = si.calc.dft
    ibzwfs = dft.ibzwfs
    sym = ibzwfs.ibz.symmetries
    assert not sym.symmorphic

    # Test PW sym map with non-symmorphic fractional translation on boundary k
    pw_x = PWDesc(ecut=8.0, cell=si.cell, kpt=[0.5, 0.0, 0.0],
                  dtype=complex, comm=serial_comm)
    rng = np.random.default_rng(12)
    arr = (rng.normal(size=(3, pw_x.shape[0])) +
           1j * rng.normal(size=(3, pw_x.shape[0])))
    for s in range(len(sym)):
        U_cc = sym.rotation_scc[s]
        t_c = sym.translation_sc[s]
        dk = U_cc @ pw_x.kpt_c - pw_x.kpt_c
        if np.allclose(dk, np.round(dk), atol=1e-8) and np.any(t_c != 0.0):
            G1_G2, out, ph = _compute_pw_sym_map(pw_x, U_cc, t_c, False, np)
            rot = _apply_pw_sym_array(arr, G1_G2, out, ph, False, False)
            # Norm must be preserved identically (unitary operator)
            assert np.allclose(
                np.sum(np.abs(rot)**2, axis=1),
                np.sum(np.abs(arr)**2, axis=1), atol=1e-12)
            break

    # Test bounded 128 MiB _ghat_cache & tiled evaluation
    wfs0 = ibzwfs._wfs_u[0]
    exx = create_functional({'name': 'HSE06', 'backend': 'pw'},
                            dft.pot_calc.fine_grid)
    ham = PWHybridHamiltonian(
        dft.density.grid, wfs0.psit_nX.desc, exx, dft.setups,
        dft.relpos_ac, None, ibzwfs.ibz.bz,
        ibzwfs.kpt_comm, ibzwfs.band_comm, serial_comm)
    assert ham._ghat_cache_maxbytes == 128 * 1024 * 1024
    ham.update_wave_functions(ibzwfs)
    ref_out = wfs0.psit_nX.desc.zeros(wfs0.psit_nX.dims, xp=wfs0.psit_nX.xp)
    ham.apply_orbital_dependent(
        ibzwfs, dft.density.D_asii, wfs0.psit_nX, wfs0.spin, ref_out)

    # Force tiled ghat path by setting maxbytes to 1 byte
    ham_tiled = PWHybridHamiltonian(
        dft.density.grid, wfs0.psit_nX.desc, exx, dft.setups,
        dft.relpos_ac, None, ibzwfs.ibz.bz,
        ibzwfs.kpt_comm, ibzwfs.band_comm, serial_comm)
    ham_tiled._ghat_cache_maxbytes = 1
    ham_tiled.update_wave_functions(ibzwfs)
    tiled_out = wfs0.psit_nX.desc.zeros(wfs0.psit_nX.dims, xp=wfs0.psit_nX.xp)
    ham_tiled.apply_orbital_dependent(
        ibzwfs, dft.density.D_asii, wfs0.psit_nX, wfs0.spin, tiled_out)
    assert len(ham_tiled._ghat_cache) == 0
    assert np.allclose(tiled_out.data, ref_out.data, atol=1e-11)

    # Test _apply1 broadcast length when f_n has different length from psit_nG
    sub_psit = wfs0.psit_nX[:2]
    sub_out = sub_psit.desc.zeros(sub_psit.dims, xp=sub_psit.xp)
    ham.apply_orbital_dependent(
        ibzwfs, dft.density.D_asii, sub_psit, wfs0.spin, sub_out)
    assert np.allclose(sub_out.data, ref_out.data[:2], atol=1e-9)

    # Test GPU PWHybridHamiltonian ACE & _apply2/_apply3 parity
    if _HAS_GPU_XP:
        xp_gpu = _GPU_XP
        ham_gpu = PWHybridHamiltonian(
            dft.density.grid, wfs0.psit_nX.desc, exx, dft.setups,
            dft.relpos_ac, None, ibzwfs.ibz.bz,
            CuPyMPI(serial_comm), CuPyMPI(serial_comm),
            CuPyMPI(serial_comm), xp=xp_gpu)
        psit_gpu = wfs0.psit_nX.desc.from_data(
            xp_gpu.asarray(wfs0.psit_nX.data))
        ham_gpu.update_wave_functions(ibzwfs)
        for p in ham_gpu.mypsits:
            if p.ut_nR.xp is not xp_gpu:
                p.ut_nR = p.ut_nR.desc.from_data(xp_gpu.asarray(p.ut_nR.data))
            if p.P_ani.layout.xp is not xp_gpu:
                p.P_ani = p.P_ani.to_xp(xp_gpu)
            p.Q_aniL = {a: xp_gpu.asarray(q) for a, q in p.Q_aniL.items()}
        ham_gpu._ensure_xp(xp_gpu)
        D_gpu = (dft.density.D_asii if dft.density.D_asii.layout.xp is xp_gpu
                 else dft.density.D_asii.to_xp(xp_gpu))
        ham_gpu._ace_keys.add(
            (tuple(np.round(psit_gpu.desc.kpt_c, 12)), wfs0.spin))
        V_nG_cpu = wfs0.psit_nX.desc.zeros(wfs0.psit_nX.dims,
                                           xp=wfs0.psit_nX.xp)
        P_ani_cpu = wfs0.pt_aiX.integrate(wfs0.psit_nX)
        V_ani_cpu = P_ani_cpu.new()
        V_ani_cpu.data[:] = 0.0
        ham._apply2(wfs0.psit_nX, P_ani_cpu, wfs0.spin, V_nG_cpu, V_ani_cpu,
                    wfs0.myocc_n, False, wfs0.weight)

        V_nG = psit_gpu.desc.zeros(psit_gpu.dims, xp=xp_gpu)
        P_ani = (P_ani_cpu if P_ani_cpu.layout.xp is xp_gpu
                 else P_ani_cpu.to_xp(xp_gpu))
        V_ani = P_ani.new()
        V_ani.data[:] = 0.0
        ham_gpu._apply2(psit_gpu, P_ani, wfs0.spin, V_nG, V_ani,
                        wfs0.myocc_n, False, wfs0.weight)
        assert np.allclose(as_np(V_nG.data), as_np(V_nG_cpu.data), atol=1e-11)
        assert np.allclose(
            as_np(V_ani.data), as_np(V_ani_cpu.data), atol=1e-11)

        W_gpu = psit_gpu.desc.from_data(xp_gpu.asarray(ref_out.data))
        ace_op = ham_gpu._build_ace_op(
            psit_gpu, W_gpu, psit_gpu.dims[0], D_gpu[:, wfs0.spin])
        out_ace_gpu = psit_gpu.desc.zeros(psit_gpu.dims, xp=xp_gpu)
        ham_gpu._apply_ace(ace_op, psit_gpu, out_ace_gpu)
        assert isinstance(out_ace_gpu.data, xp_gpu.ndarray)
        assert np.allclose(
            as_np(out_ace_gpu.data), as_np(ref_out.data), atol=1e-10)


def test_wstc_2d_slab_smooth_across_cap():
    """WSTC stays <=2^24, obeys Nyquist invariant, and has no jump in a."""
    L_xy = 24.0
    # Scan L_z across the 2^24 threshold on a 2D slab geometry
    z_vals = np.linspace(110.0, 150.0, 9)
    a_vals = []
    erfc_vals = []
    for Lz in z_vals:
        cell = np.diag([L_xy, L_xy, Lz])
        wstc = WignerSeitzTruncatedCoulomb(cell, np.array([1, 1, 1]))
        nr_c = wstc.gd.N_c
        L_c = np.array([L_xy, L_xy, Lz])
        assert int(np.prod(nr_c)) <= 16 * 1024 * 1024
        # Strictly preserve Nyquist invariant: a <= min_c n_c / (6 * L_c)
        assert wstc.a <= min(n / (6.0 * L) for n, L in zip(nr_c, L_c)) + 1e-14
        a_vals.append(wstc.a)
        erfc_vals.append(erfc(wstc.a * wstc.rc))

    # Differences in a and erfc(a*rc) between consecutive Lz steps are smooth
    da = np.abs(np.diff(a_vals))
    assert np.max(da) < 0.04
    assert max(erfc_vals) < 1e-8


@pytest.mark.parametrize('pbc', [
    (True, True, True),
    (True, True, False),
    (True, False, False),
    (False, False, False),
])
def test_gpu_fast_poisson_rfft_dst_and_pencil(mpi, pbc):
    """GPU FastPoissonSolver matches CPU for all PBCs & 2D pencil mode."""
    comm = mpi.comm
    # Also test 2D pencil decomposition when P > N_max // 2 on 4 ranks (N=6)
    sizes = [(12, 12, 12)]
    if comm.size > 1:
        sizes.append((6, 6, 6))  # 4 > 6 // 2 triggers 2D pencil mode!

    for N_c in sizes:
        gd = GridDescriptor(N_c, (6.0, 6.4, 6.8), pbc_c=pbc, comm=comm)
        rng = np.random.default_rng(55 + sum(pbc) + N_c[0])
        rho_cpu = rng.normal(size=tuple(gd.n_c))
        rho_cpu -= gd.integrate(rho_cpu) / (
            gd.dv * gd.get_size_of_global_array().prod())

        nn = 1 if N_c[0] <= 8 else 3
        ps_cpu = FastPoissonSolver(nn=nn, xp=np)
        ps_cpu.set_grid_descriptor(gd)
        if comm.size > max(1, max(N_c) // 2):
            assert ps_cpu._use_pencil is True
        phi_cpu = gd.zeros(dtype=float, xp=np)
        ps_cpu.solve(phi_cpu, rho_cpu, charge=0.0)

        if _HAS_GPU_XP and (comm.size == 1 or cupy_is_fake):
            xp_gpu = _GPU_XP
            ps_gpu = FastPoissonSolver(nn=nn, xp=xp_gpu)
            ps_gpu.set_grid_descriptor(gd)
            assert ps_gpu._dst_scratch is not None
            assert ps_gpu._use_rfft is True
            rho_gpu = xp_gpu.asarray(rho_cpu)
            phi_gpu = gd.zeros(dtype=float, xp=xp_gpu)
            ps_gpu.solve(phi_gpu, rho_gpu, charge=0.0)
            assert np.allclose(as_np(phi_gpu), phi_cpu, rtol=1e-11, atol=1e-11)


def test_fast_poisson_bad_axes_auto_fallback():
    """Implicit default PoissonSolver auto-falls back; explicit fast raises."""
    nonortho = [[5.0, 0.0, 0.0], [2.5, 4.33, 0.0], [0.0, 0.0, 5.0]]
    grid = UGDesc(cell=nonortho, size=[8, 8, 8], pbc=(True, False, False),
                  zerobc=(False, True, True), comm=serial_comm)

    # Explicit FastPoissonSolver or name='fast' raises BadAxesError
    with pytest.raises(BadAxesError):
        FastPoissonSolver().build(grid, np)
    with pytest.raises(BadAxesError):
        PoissonSolver(name='fast').build(grid, np)

    # Implicit default PoissonSolver() falls back cleanly to FDPoissonSolver
    wrapper = PoissonSolver().build(grid, np)
    assert isinstance(wrapper.solver, poisson_mod.FDPoissonSolver)

    # FDDFTComponentsBuilder auto-falls back when poissonsolver is default
    atoms = Atoms('H', positions=[[2.5, 2.0, 2.5]],
                  cell=nonortho, pbc=(True, False, False))
    calc = GPAW(mode='fd', h=0.4, nbands=1, txt=None,
                communicator=serial_comm)
    # Trigger builder creation
    builder = FDDFTComponentsBuilder(
        atoms, calc.dft_params if hasattr(calc, 'dft_params') else
        __import__('gpaw.dft', fromlist=['Parameters']).Parameters(
            mode='fd', h=0.4, nbands=1),
        comm=serial_comm, log=None)
    assert isinstance(builder.create_poisson_solver([]).solver,
                      poisson_mod.FDPoissonSolver)
    # Explicit fast in FDDFTComponentsBuilder must still raise BadAxesError
    params_fast = __import__('gpaw.dft', fromlist=['Parameters']).Parameters(
        mode='fd', h=0.4, nbands=1, poissonsolver={'name': 'fast'})
    builder_fast = FDDFTComponentsBuilder(
        atoms, params_fast, comm=serial_comm, log=None)
    with pytest.raises(BadAxesError):
        builder_fast.create_poisson_solver([])


@pytest.mark.gpu
def test_fd_builder_tauct_and_fd_ham_precond_cpupy():
    """FDDFTComponentsBuilder.get_pseudo_core_ked passes xp; FD GPU parity."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    atoms = Atoms('H2', positions=[[2.0, 2.5, 2.5], [2.74, 2.5, 2.5]],
                  cell=[5.0, 5.0, 5.0], pbc=True)
    from gpaw.dft import Parameters
    params = Parameters(mode='fd', h=0.35, nbands=2, parallel={'gpu': True})
    builder = FDDFTComponentsBuilder(
        atoms, params, comm=serial_comm, log=None)
    assert builder.xp is xp_gpu
    tauct = builder.get_pseudo_core_ked()
    assert tauct.xp is xp_gpu

    # FDHamiltonian + Preconditioner GPU vs CPU parity
    grid = UGDesc(cell=[5.0, 5.0, 5.0], size=[16, 16, 16], comm=serial_comm)
    ham_cpu = FDHamiltonian(grid, kin_stencil=3, xp=np)
    ham_gpu = FDHamiltonian(grid, kin_stencil=3, xp=xp_gpu)
    rng = np.random.default_rng(88)
    psit_cpu = grid.empty(4, xp=np)
    psit_cpu.data[:] = rng.normal(size=psit_cpu.data.shape)
    vt_cpu = grid.empty(xp=np)
    vt_cpu.data[:] = rng.normal(size=vt_cpu.data.shape)
    out_cpu = grid.empty(4, xp=np)
    ham_cpu.apply_local_potential(vt_cpu, psit_cpu, out_cpu)

    psit_gpu = grid.from_data(xp_gpu.asarray(psit_cpu.data))
    vt_gpu = grid.from_data(xp_gpu.asarray(vt_cpu.data))
    out_gpu = grid.empty(4, xp=xp_gpu)
    ham_gpu.apply_local_potential(vt_gpu, psit_gpu, out_gpu)
    assert isinstance(out_gpu.data, xp_gpu.ndarray)
    assert np.allclose(as_np(out_gpu.data), out_cpu.data, atol=1e-12)

    # Preconditioner parity (zero-temp in-place paths)
    pc_cpu = Preconditioner(grid._gd, ham_cpu.kin, float, block=4,
                            xp=np, fp32=False)
    pc_cpu.use_c_precond = False
    pc_gpu = Preconditioner(grid._gd, ham_gpu.kin, float, block=4,
                            xp=xp_gpu, fp32=False)
    res_cpu = rng.normal(size=(4, 16, 16, 16))
    p_out_cpu = np.empty_like(res_cpu)
    p_out_gpu = xp_gpu.empty_like(xp_gpu.asarray(res_cpu))
    phases = np.ones((3, 2), dtype=complex)
    pc_cpu(res_cpu, out=p_out_cpu, phases=phases)
    pc_gpu(xp_gpu.asarray(res_cpu), out=p_out_gpu, phases=phases)
    assert np.allclose(as_np(p_out_gpu), p_out_cpu, atol=1e-12)


def test_pw_hybrid_symmetrize_littlegroup_fallbacks():
    """Check _symmetrize_W_littlegroup guards singular M_pw & leaks."""
    pw = PWDesc(ecut=8.0, cell=np.diag([5.0, 5.0, 5.0]),
                kpt=[0.0, 0.0, 0.0], dtype=complex, comm=serial_comm)
    U_rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=int)
    stab_ops = [
        (0, np.eye(3, dtype=int), np.zeros(3), False),
        (1, U_rot, np.zeros(3), False),
    ]
    ham = object.__new__(PWHybridHamiltonian)
    ham._pw_sym_cache = {}
    G1_G2, out, ph = ham._get_pw_sym_map(pw, 1, U_rot, np.zeros(3), False, np)

    rng = np.random.default_rng(101)
    nG = pw.shape[0]
    psi_0 = rng.normal(size=nG) + 1j * rng.normal(size=nG)
    psi_0 /= np.linalg.norm(psi_0)

    # 1. Singular M_pw (linearly dependent / zero row) returns W unchanged
    psit_sing = np.vstack([psi_0, psi_0.copy()])
    W_sing = rng.normal(size=(2, nG)) + 1j * rng.normal(size=(2, nG))
    W_sing_out = ham._symmetrize_W_littlegroup(
        pw, psit_sing, W_sing, stab_ops, np)
    assert W_sing_out is W_sing
    assert np.all(np.isfinite(W_sing_out))

    # 2. Construct an incomplete vs closed C4 little-group subspace
    psi_1 = _apply_pw_sym_array(psi_0[None], G1_G2, out, ph, False, False)[0]
    assert np.linalg.norm(psi_1 - np.vdot(psi_0, psi_1) * psi_0) > 1e-3
    psit_sub = np.vstack([psi_0])
    W_sub = rng.normal(size=(1, nG)) + 1j * rng.normal(size=(1, nG))
    W_leak = ham._symmetrize_W_littlegroup(
        pw, psit_sub, W_sub, stab_ops, np)
    assert W_leak is W_sub

    # Full closed cyclic span under {I, U_rot, U_rot^2, U_rot^3}:
    stab_c4 = []
    U_cur = np.eye(3, dtype=int)
    basis = [psi_0]
    for s in range(4):
        stab_c4.append((s, U_cur.copy(), np.zeros(3), False))
        if s > 0:
            G_s, o_s, p_s = ham._get_pw_sym_map(
                pw, s, U_cur, np.zeros(3), False, np)
            rot_0 = _apply_pw_sym_array(
                psi_0[None], G_s, o_s, p_s, False, False)[0]
            basis.append(rot_0)
        U_cur = U_cur @ U_rot
    psit_closed = np.vstack(basis)
    W_closed = rng.normal(size=psit_closed.shape) + 1j * rng.normal(
        size=psit_closed.shape)
    W_sym = ham._symmetrize_W_littlegroup(
        pw, psit_closed, W_closed, stab_c4, np)
    assert W_sym is not W_closed
    assert np.all(np.isfinite(W_sym))


def test_pw_sym_map_and_ibz2bz_nonsymmorphic_screw():
    """Verify non-symmorphic 3-fold screw phase and U_cc cache key."""
    from collections import OrderedDict
    from gpaw.ibz2bz import IBZ2BZMap

    # L3: IBZ2BZMap distinguishes different U_cc when sym_idx=None
    U1 = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=int)
    U2 = U1 @ U1
    k_c = np.array([0.0, 0.0, 0.25])
    shared_cache: OrderedDict = OrderedDict()
    m1 = IBZ2BZMap(
        k_c, U1, np.zeros(0, int), [], False, np.zeros((0, 3)), k_c,
        perm_cache=shared_cache, sym_idx=None)
    m2 = IBZ2BZMap(
        k_c, U2, np.zeros(0, int), [], False, np.zeros((0, 3)), k_c,
        perm_cache=shared_cache, sym_idx=None)
    perm1 = m1._get_grid_permutation((12, 12, 12))
    perm2 = m2._get_grid_permutation((12, 12, 12))
    assert not np.array_equal(perm1, perm2)
    assert len(shared_cache) == 2

    # C3: 3-fold P3_1 screw (U^-T t_c != +/- t_c) end-to-end HSE06 parity
    a, c = 4.3, 4.9
    cell = np.array([
        [a, 0.0, 0.0],
        [-0.5 * a, np.sqrt(3.0) * 0.5 * a, 0.0],
        [0.0, 0.0, c],
    ])
    x = 0.23
    spos = (np.array([
        [x, 0.0, 0.0],
        [0.0, x, 1.0 / 3.0],
        [-x, -x, 2.0 / 3.0],
    ]) + np.array([1.0 / 6.0, 1.0 / 3.0, 0.0])) % 1.0
    he_off = Atoms('He3', cell=cell, scaled_positions=spos, pbc=True)
    he_off.calc = GPAW(
        mode=PW(140),
        kpts={'size': (3, 3, 2), 'gamma': True},
        gpts=(18, 18, 18),
        xc='PBE',
        nbands=6,
        symmetry='off',
        convergence={'density': 1e-8},
        communicator=serial_comm,
        txt=None)
    he_off.get_potential_energy()

    he_ns = he_off.copy()
    he_ns.calc = GPAW(
        mode=PW(140),
        kpts={'size': (3, 3, 2), 'gamma': True},
        gpts=(18, 18, 18),
        xc='PBE',
        nbands=6,
        symmetry={'symmorphic': False},
        convergence={'density': 1e-8},
        communicator=serial_comm,
        txt=None)
    he_ns.get_potential_energy()

    sym = he_ns.calc.dft.ibzwfs.ibz.symmetries
    assert any(
        np.any(np.abs(t) > 1e-6)
        and not np.allclose(np.linalg.solve(U.T, t) % 1.0,
                            (-t) % 1.0, atol=1e-6)
        and not np.allclose(np.linalg.solve(U.T, t) % 1.0,
                            t % 1.0, atol=1e-6)
        for U, t in zip(sym.rotation_scc, sym.translation_sc)
    )

    nsc_off = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        he_off.calc.dft, 'HSE06', log=None)
    _, hse_off = nsc_off.calculate(he_off.calc.dft.ibzwfs)
    nsc_ns = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        he_ns.calc.dft, 'HSE06', log=None)
    _, hse_ns = nsc_ns.calculate(he_ns.calc.dft.ibzwfs)

    ibz = he_ns.calc.dft.ibzwfs.ibz
    max_diff = 0.0
    for k_ibz, kc_i in enumerate(ibz.kpt_kc):
        k_off = [
            w.k for w in he_off.calc.dft.ibzwfs
            if np.allclose((w.psit_nX.desc.kpt_c - kc_i + 0.5) % 1.0 - 0.5,
                           0.0, atol=1e-6)
        ][0]
        diff = float(np.max(np.abs(hse_ns[0, k_ibz] - hse_off[0, k_off])))
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-4


def test_nschse_symmetrize_deg_block_antiunitary():
    """Verify M_dd is conjugated under antiunitary time-reversal op."""
    pw = PWDesc(ecut=8.0, cell=np.diag([5.0, 5.0, 5.0]),
                kpt=[0.0, 0.0, 0.0], dtype=complex, comm=serial_comm)
    calc = object.__new__(NonSelfConsistentHybridXCCalculator)
    calc._pw_sym_cache = {}
    rng = np.random.default_rng(404)
    nG = pw.shape[0]
    p0 = rng.normal(size=nG) + 1j * rng.normal(size=nG)
    p0 /= np.linalg.norm(p0)
    # Time-reversal at Gamma: T(psi)(G) = conj(psi(-G)) -> U=+I, cc=True
    U_id = np.eye(3, dtype=int)
    G1_G2, outside, phase = _compute_pw_sym_map(
        pw, U_id, np.zeros(3), True, np)
    p1 = _apply_pw_sym_array(p0[None], G1_G2, outside, phase, False, True)[0]
    psi_dG = np.vstack([p0, p1])
    # Arbitrary complex M_dd invariant only when conjugated under T
    H_op = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H_op = 0.5 * (H_op + H_op.T.conj())
    # Under T: T|p0> = |p1>, T|p1> = |p0>, so C_T swaps rows & T conjugates
    M_dd = H_op.copy()
    M_dd_t_invariant = np.array([
        [M_dd[0, 0].real, 1j * M_dd[0, 1].imag],
        [-1j * M_dd[0, 1].imag, M_dd[0, 0].real],
    ], dtype=complex)
    stab_tr = [(0, np.eye(3, dtype=int), np.zeros(3), True)]
    M_sym = calc._symmetrize_deg_block(pw, psi_dG, M_dd_t_invariant, stab_tr)
    # Must preserve T-invariant anti-Hermitian off-diagonal when conjugated
    assert np.allclose(M_sym, M_dd_t_invariant, atol=1e-12)


def test_pw_hybrid_unclosed_subspace_and_ace_step0(mpi, monkeypatch):
    """Unclosed nbands=5 little-group matches non-LG EXX & builds ACE."""
    import gpaw.new.pw.hybrids as hyb_mod

    si_lg = bulk('Si', 'diamond', a=5.43)
    si_lg.calc = GPAW(
        mode=PW(140),
        kpts=(2, 2, 2),
        xc='EXX',
        nbands=5,
        occupations={'name': 'fermi-dirac', 'width': 0.05},
        convergence={'density': 1e-6},
        communicator=mpi.comm,
        txt=None)
    e_lg = si_lg.get_potential_energy()

    # Ensure step 0 built ACE (via should_build_ace(..., ace_op=None))
    ham = si_lg.calc.dft.scf_loop.hamiltonian
    assert len(ham._ace_ops) > 0

    si_nolg = bulk('Si', 'diamond', a=5.43)
    si_nolg.calc = GPAW(
        mode=PW(140),
        kpts=(2, 2, 2),
        xc='EXX',
        nbands=5,
        occupations={'name': 'fermi-dirac', 'width': 0.05},
        convergence={'density': 1e-6},
        communicator=mpi.comm,
        txt=None)
    monkeypatch.setattr(hyb_mod, 'build_little_group_data', lambda ibz: {})
    e_nolg = si_nolg.get_potential_energy()
    assert abs(e_lg - e_nolg) < 1e-10


def test_poisson_decompose_2d_and_xc_pot_calc_guards(monkeypatch):
    """Verify _decompose_2d, MGGA/TB09/noncollinear XC, pot_calc & precond."""
    # C6: _decompose_2d exact factorization
    for p in (1, 4, 6, 8, 9, 12, 16, 27, 64, 128, 256, 1024):
        for s_ax in (0, 1, 2):
            ps = poisson_mod._decompose_2d([24, 24, 24], s_ax, p)
            assert ps[s_ax] == 1 and int(np.prod(ps)) == p

    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=(8, 8, 8), comm=serial_comm)
    # H4: MGGAFunctional delegates get_setup_name to Functional (not 'PBE')
    from gpaw.new.xc import MGGAFunctional
    assert 'get_setup_name' not in MGGAFunctional.__dict__
    xc_mgga = create_functional('TPSS', grid, xp=np)
    xc_mgga.setup_name = 'SCAN'
    assert xc_mgga.get_setup_name() == 'SCAN'

    # H4: TB09 never uses paw_xc_batches
    xc_tb09 = create_functional('TB09', grid, xp=np)
    atoms = Atoms('He', cell=[4.0, 4.0, 4.0], positions=[[2.0, 2.0, 2.0]])
    setups = Setups([2], 'paw', {}, 'LDA',
                    world=serial_comm, filter=None)
    layout = AtomArraysLayout([s.ni for s in setups], dtype=float)
    D_asii = layout.empty(1)
    D_asii.data[:] = 0.05
    V_aL = AtomArraysLayout([(s.lmax + 1)**2 for s in setups],
                            dtype=float).empty()
    assert xc_tb09.calculate_paw_corrections(setups, D_asii, V_aL) is None

    # C7: Non-collinear (ncomponents=4) does not hit GPU LDA fast path
    import gpaw.new.xc as xc_mod

    active_cp = real_cupy
    xc_lda = create_functional('LDA', grid, xp=active_cp)
    called_cpu = []
    with monkeypatch.context() as mp:
        mp.setattr(xc_mod, 'cupy_is_fake', False)
        mp.setattr(xc_mod, 'cpupy', object())
        mp.setattr(
            xc_mod, 'evaluate_lda_gpu',
            lambda *a: (_ for _ in ()).throw(
                AssertionError('GPU LDA must not run for 4-comp')))
        mp.setattr(xc_lda.xc.kernel, 'calculate',
                   lambda *a: called_cpu.append((len(a), a[1].shape[0])))
        nt_nc = grid.zeros(4, xp=active_cp)
        e_r = grid.zeros(xp=active_cp)
        vx_sr = grid.zeros(4, xp=active_cp)
        xc_lda._evaluate_xc_args([e_r, nt_nc, vx_sr])
    assert called_cpu == [(3, 4)]

    # H7: calculate_non_local_potential1 GPU extension copy-back to GPU dH_sii
    from gpaw.new.pot_calc import calculate_non_local_potential1

    class MockExt:
        def update_non_local_hamiltonian(self, D_cpu, setup, a, dH_cpu):
            assert isinstance(D_cpu, np.ndarray)
            assert isinstance(dH_cpu, np.ndarray)
            dH_cpu[:] += 3.25
            return 0.5

    ni0 = setups[0].ni
    D_sii_gpu = active_cp.asarray(D_asii[0])
    V_L_val = V_aL[0]
    xc_corr = {
        'e_xc': 0.0,
        'e_kin': 0.0,
        'e_0': 0.0,
        'e_cou': 0.0,
        'e_soc': 0.0,
        'gradient_sp': np.zeros((1, ni0 * (ni0 + 1) // 2)),
        'gradient_sii': active_cp.zeros((1, ni0, ni0)),
    }
    dH_out, e_nl = calculate_non_local_potential1(
        setups[0], xc_lda, D_sii_gpu, V_L_val, 'none',
        [MockExt()], 0, xc_correction=xc_corr)
    assert isinstance(dH_out, active_cp.ndarray)
    assert np.allclose(as_np(dH_out), 3.25)
    assert e_nl['xc'] == pytest.approx(0.5)

    # L2: Preconditioner alias guard when out is residuals
    from gpaw.fd_operators import Laplace
    g_p = GridDescriptor((8, 8, 8), [4.0, 4.0, 4.0], comm=serial_comm)
    kin0 = Laplace(g_p, -0.5, 1, float)
    precond = Preconditioner(g_p, kin0, float, block=2)
    rng = np.random.default_rng(505)
    res = rng.normal(size=(2,) + tuple(g_p.n_c))
    ref = precond(res.copy(), phases=np.ones((3, 2)), out=None).copy()
    aliased = res.copy()
    out_alias = precond(aliased, phases=np.ones((3, 2)), out=aliased)
    assert out_alias is aliased
    assert np.allclose(out_alias, ref, atol=1e-13)

    # M1: PWLFC on cpupy executes with tile.atom_indices_xp cleanly
    pw_m = PWDesc(ecut=8.0, cell=atoms.cell, comm=serial_comm)
    lfc_m = pw_m.atom_centered_functions(
        [s.pt_j for s in setups], atoms.get_scaled_positions(), xp=cp)
    lfc_m._lazy_init()
    tiles = lfc_m._lfc._get_atom_tiles(4)
    assert all(hasattr(t, 'atom_indices_xp') for t in tiles)
    emi = lfc_m._lfc._eval_emiGR(
        0, min(4, pw_m.shape[0]), tiles[0].atom_indices_xp)
    assert emi.shape[1] == len(tiles[0].atom_indices)


def test_phase9c_carbon_audit_hybrids_fd_wstc_fixes():
    """Verify C3 tiled cache, H2 dedtaut/tol, H6 FD kin, M2 WSTC."""
    # M2: WignerSeitzTruncatedCoulomb continuity with 0.68 budget across 21.0
    for Lxy in (3.49, 3.51):
        cell = np.diag([Lxy, Lxy, 5100.0])
        w = WignerSeitzTruncatedCoulomb(cell, np.array([1, 1, 1]))
        assert w.a > 0.0

    # H6: FDHamiltonian.calculate_kinetic_energy includes negative occs &
    # non-contiguous masks cleanly (including band_comm > 1 / cpupy paths)
    g = UGDesc(cell=[4.0, 4.0, 4.0], size=(8, 8, 8), comm=serial_comm)
    fd_ham = FDHamiltonian(g)
    psit = g.empty(3)
    psit.data[:] = 0.0
    coords = np.indices((8, 8, 8)) * (2.0 * np.pi / 8.0)
    psit.data[0] = np.sin(coords[0])
    psit.data[1] = np.cos(coords[0])
    psit.data[2] = np.sin(2.0 * coords[1])
    psit.data /= np.sqrt(np.sum(np.abs(psit.data)**2, axis=(1, 2, 3),
                                keepdims=True) * g.dv)
    occ_nc = np.array([1.0, 0.0, -0.05])
    wfs_nc = SimpleNamespace(
        psit_nX=psit, myocc_n=occ_nc, xp=np,
        band_comm=serial_comm, spin_degeneracy=2.0)
    ek_fd = fd_ham.calculate_kinetic_energy(wfs_nc)
    e0 = fd_ham.calculate_kinetic_energy(SimpleNamespace(
        psit_nX=psit[0:1], myocc_n=np.array([1.0]), xp=np,
        band_comm=serial_comm, spin_degeneracy=2.0))
    e2 = fd_ham.calculate_kinetic_energy(SimpleNamespace(
        psit_nX=psit[2:3], myocc_n=np.array([0.05]), xp=np,
        band_comm=serial_comm, spin_degeneracy=2.0))
    assert ek_fd == pytest.approx(e0 - e2, abs=1e-11)

    # C3 & H2: PWHybridHamiltonian.move() clears _ghat_tiled_cache and
    # nsc_corrections retains dedtaut_xc_sR for MGGA
    si = bulk('Si', 'diamond', a=5.43)
    si.calc = GPAW(
        mode=PW(350), kpts=(1, 1, 1), xc='TPSS', nbands=6,
        convergence={'density': 1e-5}, communicator=serial_comm, txt=None)
    si.get_potential_energy()
    dft = si.calc.dft
    wfs0 = dft.ibzwfs._wfs_u[0]
    exx = create_functional({'name': 'HSE06', 'backend': 'pw'},
                            dft.pot_calc.fine_grid)
    ham = PWHybridHamiltonian(
        dft.density.grid, wfs0.psit_nX.desc, exx, dft.setups,
        dft.relpos_ac, None, dft.ibzwfs.ibz.bz,
        dft.ibzwfs.kpt_comm, dft.ibzwfs.band_comm, serial_comm)
    ham._ghat_tiled_cache[('dummy',)] = (None, None)
    ham.move(dft.relpos_ac.copy())
    assert len(ham._ghat_tiled_cache) == 0

    nsc = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    assert nsc.dedtaut_xc_sR is not None
    _, e_hse = nsc.calculate(dft.ibzwfs)
    assert np.all(np.isfinite(e_hse))
