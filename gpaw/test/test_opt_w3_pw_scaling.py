from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.cgpaw as cgpaw
import gpaw.core.pwacf as pwacf_mod
from gpaw import GPAW, fftw
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.core.matrix import Matrix
from gpaw.gpu import cupy as cp, cpupy, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm, world
from gpaw.new.builder import _choose_band_parallelization
from gpaw.new.c import GPU_AWARE_MPI
import gpaw.new.pw.hamiltonian as pw_ham_mod
import gpaw.new.pwfd.ppcg as ppcg_mod
from gpaw.new.pw.hamiltonian import PWHamiltonian, SpinorPWHamiltonian
from gpaw.new.pwfd.eigensolver import slparams
from gpaw.new.pwfd.move_wfs import move_wave_functions
from gpaw.new.pwfd.ppcg import PPCG
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.new.symmetry import (SymmetrizationPlan,
                               create_symmetries_object)
from gpaw.setup import Setups
from gpaw.spline import Spline
from gpaw.utilities import blas


def test_choose_band_parallelization_pw_and_slparams():
    # C60-like 24-core PW calculation must keep band=1 (not domain=3, band=8)
    assert _choose_band_parallelization(
        24, 200, np.array([60, 60, 60]), 'pw') == 1
    assert _choose_band_parallelization(
        32, 300, np.array([64, 64, 64]), 'pw') == 1
    # Large core & band counts (>= 400 aligned with slparams) split PW bands
    assert _choose_band_parallelization(
        64, 400, np.array([96, 96, 96]), 'pw') == 8
    assert _choose_band_parallelization(
        64, 512, np.array([96, 96, 96]), 'pw') == 8
    # Too-small PW domain subgrid triggers band split
    assert _choose_band_parallelization(
        24, 32, np.array([12, 12, 12]), 'pw') > 1

    # Square BLACS grids in slparams when nbands >= 400
    fake_comm_16 = SimpleNamespace(size=16)
    _, r16, c16, _ = slparams(400, fake_comm_16)
    assert r16 == c16 == 4

    fake_comm_64 = SimpleNamespace(size=64)
    _, r64, c64, _ = slparams(800, fake_comm_64)
    assert r64 == c64 == 8


def test_fftw_total_bytes_and_no_cross_flag_aliasing(monkeypatch):
    fftw.clear_plan_cache()
    assert fftw._plan_cache_bytes == 0
    assert len(fftw._plan_cache) == 0

    if fftw.have_fftw():
        monkeypatch.setattr(fftw.FFTWPlans, '_overwrite_flags', None)
        p_meas = fftw.create_plans((18, 18, 18), float, flags=fftw.MEASURE)
        p_est = fftw.create_plans((18, 18, 18), float, flags=fftw.ESTIMATE)
        # Distinct flag callers must not alias tmp_Q/tmp_R buffers
        assert p_meas is not p_est
        assert p_meas.tmp_Q is not p_est.tmp_Q
        monkeypatch.undo()

    # Bounded total byte budget (<= 128 MiB)
    for k in range(20):
        fftw.create_plans((18 + 2 * (k % 5), 18, 18), float,
                          flags=fftw.ESTIMATE, blocksize=k + 1)
    assert fftw._plan_cache_bytes <= fftw._MAX_TOTAL_PLAN_BYTES
    assert len(fftw._plan_cache) <= fftw._MAX_PLAN_CACHE

    fftw.clear_plan_cache()
    assert fftw._plan_cache_bytes == 0
    assert len(fftw._plan_cache) == 0


def test_pw_hamiltonian_cache_bounds_and_gpu_blocksize(monkeypatch):
    assert pw_ham_mod._PW_CACHE_MAXSIZE >= 512
    monkeypatch.setattr(pw_ham_mod, '_PW_CACHE_MAXSIZE', 16)

    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8])
    ham = PWHamiltonian(grid, complex)
    vt_R = grid.zeros()

    # Fill beyond maxsize=16 and check LRU bound + key differentiation
    for i in range(20):
        pw = PWDesc(ecut=10.0, cell=grid.cell_cv, kpt=[0.01 * i, 0.0, 0.0])
        psi = pw.empty(2)
        psi.randomize(seed=i + 1)
        out = pw.empty(2)
        ham.apply_local_potential(vt_R, psi, out)
    assert len(ham.pw_cache) == 16

    # Distinct ecut on same kpt must not collide in pw_cache
    pw2 = PWDesc(ecut=12.0, cell=grid.cell_cv, kpt=[0.0, 0.0, 0.0])
    psi2 = pw2.empty(2)
    psi2.randomize(seed=77)
    out2 = pw2.empty(2)
    ham.apply_local_potential(vt_R, psi2, out2)
    assert len(ham.pw_cache) == 16
    keys_ecut = {k[1] for k in ham.pw_cache.keys()}
    assert 12.0 in keys_ecut

    # SpinorPWHamiltonian pw_cache bound + complex64 support
    sham = SpinorPWHamiltonian(qspiral_v=np.array([0.05, -0.02, 0.01]))
    vt_xR = grid.zeros(4)
    vt_xR.data[0] = 0.4
    vt_xR.data[1] = 0.1
    vt_xR.data[2] = -0.05
    vt_xR.data[3] = 0.2

    pw64 = PWDesc(ecut=12.0, cell=grid.cell_cv, kpt=[0.1, 0.2, 0.0],
                  dtype=np.complex64)
    pw128 = PWDesc(ecut=12.0, cell=grid.cell_cv, kpt=[0.1, 0.2, 0.0],
                   dtype=np.complex128)
    psi128 = pw128.empty((3, 2))
    psi128.randomize(seed=5)
    psi64 = pw64.from_data(psi128.data.astype(np.complex64))
    out128 = pw128.empty((3, 2))
    out64 = pw64.empty((3, 2))
    sham.apply(vt_xR, None, None, None, psi128, out128, spin=0)
    sham.apply(vt_xR, None, None, None, psi64, out64, spin=0)
    assert out64.data.dtype == np.complex64
    assert np.allclose(out64.data, out128.data, rtol=1e-5, atol=1e-5)

    for i in range(20):
        pwk = PWDesc(ecut=10.0, cell=grid.cell_cv, kpt=[0.02 * i, 0.0, 0.0],
                     dtype=np.complex128)
        pk = pwk.empty((1, 2))
        pk.randomize(seed=i + 3)
        ok = pwk.empty((1, 2))
        sham.apply(vt_xR, None, None, None, pk, ok, spin=0)
    assert len(sham.pw_cache) == 16

    # GPU VRAM blocksize cap (256 MiB budget)
    big_grid = UGDesc(cell=[10.0, 10.0, 10.0], size=[200, 200, 200])
    ham_gpu = PWHamiltonian(big_grid, np.complex128, xp=cpupy)
    assert ham_gpu.blocksize == 2
    sham_gpu = SpinorPWHamiltonian(qspiral_v=None)
    sham_gpu._ensure_plan(big_grid, cpupy, dtype=np.complex128)
    assert sham_gpu.blocksize == 2


def test_pwdesc_shares_precomputed_and_pwlfc_global_cap(monkeypatch):
    pw1 = PWDesc(ecut=15.0, cell=[4.0, 4.0, 4.0], kpt=[0.1, 0.2, 0.3],
                 comm=world)
    pw2 = pw1.new(comm=serial_comm)
    assert pw2.indices_cG is pw1.indices_cG
    Q1 = pw1.indices((10, 10, 10))
    Q2 = pw2.indices((10, 10, 10))
    assert Q1 is Q2

    # PWLFC save_memory and global LRU byte cap
    s = Spline.from_data(0, 1.5, np.linspace(1.0, 0.0, 25))
    pos = np.array([[0.25, 0.25, 0.25]])

    # save_memory=True skips _f_GI_cache when exceeding save_memory cap
    monkeypatch.setattr(pwacf_mod, '_F_GI_SAVE_MEMORY_MAX_BYTES', 1)
    acf_sm = pw2.atom_centered_functions([[s]], pos, save_memory=True)
    acf_sm._lazy_init()
    a = pw2.zeros(2)
    acf_sm.integrate(a)
    assert len(acf_sm._lfc._f_GI_cache) == 0

    # GPU xp with caller save_memory=False keeps emiGR on-the-fly
    # (save_memory=True) yet still caches _f_GI under full 64 MiB inst_limit.
    acf_gpu = pw2.atom_centered_functions([[s]], pos, xp=cp, save_memory=False)
    acf_gpu._lazy_init()
    assert acf_gpu._lfc.save_memory is True
    assert acf_gpu._lfc._user_save_memory is False
    acf_gpu.integrate(pw2.zeros(2, xp=cp))
    assert len(acf_gpu._lfc._f_GI_cache) == 1

    # Global 256 MiB cap (tested with tiny 8000 B budget) across instances
    monkeypatch.undo()
    monkeypatch.setattr(pwacf_mod, '_F_GI_GLOBAL_MAX_BYTES', 8000)
    acfs = []
    for k in range(6):
        pwk = PWDesc(ecut=15.0, cell=[4.0, 4.0, 4.0],
                     kpt=[0.05 * k, 0.1, 0.0])
        acf = pwk.atom_centered_functions([[s]], pos, save_memory=False)
        acf.integrate(pwk.zeros(1))
        acfs.append(acf)
    assert pwacf_mod._f_GI_global_bytes <= 8000
    total_cached = sum(
        arr.nbytes for acf in acfs for arr in acf._lfc._f_GI_cache.values())
    assert total_cached <= 8000


def test_phit_cache_lru_and_cell_eviction():
    setups = Setups([1], 'paw', {}, 'LDA')
    pos1 = np.array([[0.25, 0.25, 0.25]])
    pos2 = np.array([[0.30, 0.25, 0.25]])
    phit_cache = {}
    for k in range(10):
        pw = PWDesc(ecut=12.0, cell=[4.0, 4.0, 4.0], kpt=[0.01 * k, 0.0, 0.0])
        psit = pw.zeros(1)
        atomdist = AtomDistribution([0], serial_comm)
        P_ani = AtomArraysLayout([s.ni for s in setups], atomdist).empty(1)
        P_ani.data[:] = 0.0
        move_wave_functions(pos1, pos2, P_ani, psit, setups,
                            phit_cache=phit_cache, phit_cache_maxsize=8)
    assert len(phit_cache) == 8

    # Changing cell_cv must evict stale cell entries
    pw_new = PWDesc(ecut=12.0, cell=[4.5, 4.0, 4.0], kpt=[0.0, 0.0, 0.0])
    psit_new = pw_new.zeros(1)
    atomdist = AtomDistribution([0], serial_comm)
    P_ani = AtomArraysLayout([s.ni for s in setups], atomdist).empty(1)
    P_ani.data[:] = 0.0
    move_wave_functions(pos1, pos2, P_ani, psit_new, setups,
                        phit_cache=phit_cache, phit_cache_maxsize=8)
    assert len(phit_cache) == 1


def test_ztrmm_complex_kpt_orthonormalize():
    pw = PWDesc(ecut=12.0, cell=[4.5, 4.5, 4.5], kpt=[0.17, -0.23, 0.11],
                dtype=complex)
    setups = Setups([1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution([0], serial_comm)
    psit = pw.empty(4)
    psit.randomize(seed=19)
    wfs = PWFDWaveFunctions(
        psit, spin=0, q=0, k=0, setups=setups,
        relpos_ac=np.array([[0.5, 0.5, 0.5]]),
        atomdist=atomdist, domain_band_comm=serial_comm)

    # Compare ztrmm in-place path against reference S.multiply path
    wfs_ref = PWFDWaveFunctions(
        psit.copy(), spin=0, q=0, k=0, setups=setups,
        relpos_ac=np.array([[0.5, 0.5, 0.5]]),
        atomdist=atomdist, domain_band_comm=serial_comm)

    dS_aii = setups.get_overlap_corrections(atomdist, np, dtype=float)
    S_ref = wfs_ref.psit_nX.matrix_elements(wfs_ref.psit_nX, cc=True)
    P2 = wfs_ref.P_ani.new()
    wfs_ref.P_ani.block_diag_multiply(dS_aii, out_ani=P2)
    wfs_ref.P_ani.matrix.multiply(P2, opb='C', symmetric=True,
                                  out=S_ref, beta=1.0)
    S_ref.invcholesky()
    psit_out = wfs_ref.psit_nX.new()
    S_ref.multiply(wfs_ref.psit_nX, out=psit_out)

    wfs.orthonormalize(psit2_nX=None)
    assert np.allclose(wfs.psit_nX.data, psit_out.data, atol=1e-12)

    # Verify orthonormality <psi_m | S | psi_n> == I
    S_check = wfs.psit_nX.matrix_elements(wfs.psit_nX, cc=True)
    wfs.P_ani.block_diag_multiply(dS_aii, out_ani=P2)
    wfs.P_ani.matrix.multiply(P2, opb='C', symmetric=True,
                              out=S_check, beta=1.0)
    S_check.tril2full()
    assert np.allclose(S_check.data, np.eye(4), atol=1e-12)


def test_matrix_add_to_diagonal_distributed():
    # Case 1: M > comm.size with global 1D array, local slice, and scalar
    M = 6
    mat = Matrix(M, M, dist=(world, world.size, 1), dtype=float)
    mat.data[:] = 0.0
    diag_vals = np.arange(1.0, M + 1.0)
    mat.add_to_diagonal(diag_vals)
    gathered = mat.gather()
    if world.rank == 0:
        assert np.allclose(gathered.data, np.diag(diag_vals))

    n1, n2 = mat.dist.my_row_range()
    mat.add_to_diagonal(2.0 * diag_vals[n1:n2])
    mat.add_to_diagonal(0.5)
    gathered2 = mat.gather()
    if world.rank == 0:
        assert np.allclose(gathered2.data, np.diag(3.0 * diag_vals + 0.5))

    # Case 2: M < comm.size (tail ranks have empty n1 == n2 slice on MPI-4)
    M_small = 2
    mat_small = Matrix(M_small, M_small, dist=(world, world.size, 1),
                       dtype=complex)
    mat_small.data[:] = 0.0
    d_small = np.array([1.0 + 0.5j, 2.0 - 0.5j])
    mat_small.add_to_diagonal(d_small)
    g_small = mat_small.gather()
    if world.rank == 0:
        assert np.allclose(g_small.data, np.diag(d_small))


def test_mmm_mixed_dtype_raises_typeerror():
    a = np.ones((2, 2), dtype=np.float64)
    b = np.ones((2, 2), dtype=np.complex128)
    c = np.zeros((2, 2), dtype=np.float64)
    with pytest.raises(TypeError):
        blas.mmm(1.0, a, 'N', b, 'N', 0.0, c)
    if not blas.no_c_blas:
        with pytest.raises(TypeError):
            cgpaw.mmm(1.0, a, 'N', b, 'N', 0.0, c)


def test_cupy_mpi_ugarray_mask_and_gpu_aware_flag():
    if cupy_is_fake:
        assert not GPU_AWARE_MPI

    # CuPyMPI.max and CuPyMPI.all_gather host staging
    c_mpi = CuPyMPI(world)
    arr = cp.array([float(world.rank + 1), float(world.rank + 10)])
    c_mpi.max(arr)
    assert np.allclose(arr.get(), [float(world.size), float(world.size + 9)])

    send_buf = cp.array([float(world.rank + 1)])
    recv_buf = cp.zeros(world.size, dtype=float)
    c_mpi.all_gather(send_buf, recv_buf)
    assert np.allclose(recv_buf.get(), np.arange(1, world.size + 1,
                                                 dtype=float))

    # UGArray.__getitem__ with numpy boolean mask on GPU array backend
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[4, 4, 4])
    ug = grid.zeros(3, xp=cp)
    ug.data[0] = 1.0
    ug.data[2] = 3.0
    mask = np.array([True, False, True])
    masked = ug[mask]
    assert masked.data.shape == (2, 4, 4, 4)
    assert np.allclose(masked.data.get()[1], 3.0)


def test_symmetry_zero_projector_atoms():
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[4.0, 4.0, 4.74], pbc=True)
    sym = create_symmetries_object(atoms)
    plan = SymmetrizationPlan(sym, [[0], [0]])
    atomdist = AtomDistribution([0, 0 if world.size == 1 else 1], world)
    layout_global = AtomArraysLayout([(0, 0), (0, 0)], serial_comm)
    layout_dist = AtomArraysLayout([(0, 0), (0, 0)], atomdist)
    D_asii = layout_global.zeros(1)
    dist_D_asii = layout_dist.zeros(1)
    plan.apply_distributed(D_asii, dist_D_asii)
    assert dist_D_asii.data.size == 0

    # Also test rank with 0 atoms (natoms == 0 slice) on MPI
    empty_dist = AtomDistribution([0, 0], world)
    dist_empty = AtomArraysLayout([(0, 0), (0, 0)], empty_dist).zeros(1)
    plan.apply_distributed(D_asii, dist_empty)


def test_ppcg_blocksize_maintain_hp_and_parity(monkeypatch):
    # Large S must not inflate CPU max_blocksize beyond 128
    pw_big_comm = PWDesc(ecut=10.0, cell=[4.0, 4.0, 4.0])
    setups = Setups([1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution([0], serial_comm)
    psit = pw_big_comm.empty(8)
    psit.randomize(seed=7)
    real_wfs = PWFDWaveFunctions(
        psit, spin=0, q=0, k=0, setups=setups,
        relpos_ac=np.array([[0.5, 0.5, 0.5]]),
        atomdist=atomdist, domain_band_comm=serial_comm)
    ham = PWHamiltonian(UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8]), float)
    ppcg = PPCG(
        nbands=8,
        wf_grid=pw_big_comm,
        band_comm=serial_comm,
        hamiltonian=ham,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2,
        max_buffer_mem=1024)
    nG = pw_big_comm.myshape[0]

    class _FakeIBZWFS:
        xp = np
        _wfs_u = [real_wfs]
        comm = serial_comm
        band_comm = serial_comm
        domain_comm = serial_comm
        nbands = 8

        def get_max_shape(self):
            return (nG,)

        def __iter__(self):
            return iter(self._wfs_u)

    fake_ibzwfs = _FakeIBZWFS()
    monkeypatch.setattr(pw_big_comm, 'comm', SimpleNamespace(size=256))
    # 3 * 8 * nG * 8 > 1024 -> maintain_hp must be False
    ppcg._initialize(fake_ibzwfs)
    assert ppcg.maintain_hp is False
    assert ppcg.max_blocksize == 32
    assert ppcg.max_blocksize <= 128

    # Hybrid (band_local=False) must still cap maintain_hp
    ham_hybrid = PWHamiltonian(UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8]),
                               float)
    ham_hybrid.band_local = False
    ppcg_hyb = PPCG(
        nbands=8,
        wf_grid=pw_big_comm,
        band_comm=serial_comm,
        hamiltonian=ham_hybrid,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2,
        max_buffer_mem=1024)
    ppcg_hyb._initialize(fake_ibzwfs)
    assert ppcg_hyb.maintain_hp is False
    monkeypatch.undo()

    # Numerical parity of PPCG vs Davidson and maintain_hp=False on Si bulk
    si = bulk('Si', 'diamond', a=5.43)
    calc_dav = GPAW(
        mode={'name': 'pw', 'ecut': 250},
        kpts=[2, 2, 2],
        eigensolver='davidson',
        convergence={'eigenstates': 1e-12, 'energy': 1e-11, 'density': 1e-11},
        txt=None)
    si.calc = calc_dav
    e_dav = si.get_potential_energy()

    monkeypatch.setattr(fftw.FFTWPlans, '_overwrite_flags', None)
    calc_ppcg = GPAW(
        mode={'name': 'pw', 'ecut': 250},
        kpts=[2, 2, 2],
        eigensolver={'name': 'ppcg', 'niter': 3},
        convergence={'eigenstates': 1e-12, 'energy': 1e-11, 'density': 1e-11},
        txt=None)
    si.calc = calc_ppcg
    e_ppcg = si.get_potential_energy()
    if (fftw.have_fftw() and
            calc_ppcg.dft.pot_calc.fine_grid.comm.rank == 0 and
            isinstance(calc_ppcg.dft.pot_calc.fftplan2, fftw.FFTWPlans)):
        assert calc_ppcg.dft.pot_calc.fftplan2._flags == fftw.ESTIMATE
    monkeypatch.undo()

    calc_ppcg2 = GPAW(
        mode={'name': 'pw', 'ecut': 250},
        kpts=[2, 2, 2],
        eigensolver={'name': 'ppcg', 'niter': 3, 'max_buffer_mem': 0},
        convergence={'eigenstates': 1e-12, 'energy': 1e-11, 'density': 1e-11},
        txt=None)
    si.calc = calc_ppcg2
    e_ppcg2 = si.get_potential_energy()
    assert abs(e_ppcg - e_dav) < 1e-9
    assert abs(e_ppcg - e_ppcg2) < 1e-10


def test_pw_precond_complex64_and_ppcg_s24_blocksize(monkeypatch):
    # 1. pw_precond must support complex64 (+ float32 or float64 G2_G)
    rng = np.random.default_rng(13)
    G2_64 = rng.uniform(0.1, 20.0, size=128)
    G2_32 = G2_64.astype(np.float32)
    r64 = (rng.normal(size=128) + 1j * rng.normal(size=128)).astype(
        np.complex128)
    r32 = r64.astype(np.complex64)
    ekin = 2.5

    o64 = np.empty_like(r64)
    cgpaw.pw_precond(G2_64, r64, ekin, o64)

    o32_from64 = np.empty_like(r32)
    cgpaw.pw_precond(G2_64, r32, ekin, o32_from64)
    assert np.allclose(o32_from64, o64, rtol=1e-6, atol=1e-6)

    o32_from32 = np.empty_like(r32)
    cgpaw.pw_precond(G2_32, r32, ekin, o32_from32)
    assert np.allclose(o32_from32, o64, rtol=1e-5, atol=1e-5)

    # 2. PPCG rounds max_blocksize up to multiple of S for S <= 64 (e.g. 24)
    pw_24 = PWDesc(ecut=10.0, cell=[4.0, 4.0, 4.0])
    setups = Setups([1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution([0], serial_comm)
    psit = pw_24.empty(8)
    psit.randomize(seed=9)
    real_wfs = PWFDWaveFunctions(
        psit, spin=0, q=0, k=0, setups=setups,
        relpos_ac=np.array([[0.5, 0.5, 0.5]]),
        atomdist=atomdist, domain_band_comm=serial_comm)
    ham = PWHamiltonian(UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8]), float)
    ppcg24 = PPCG(
        nbands=8,
        wf_grid=pw_24,
        band_comm=serial_comm,
        hamiltonian=ham,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2,
        max_buffer_mem=512 * 1024**2)
    nG = pw_24.myshape[0]

    class _FakeIBZ24:
        xp = np
        _wfs_u = [real_wfs]
        comm = serial_comm
        band_comm = serial_comm
        domain_comm = serial_comm
        nbands = 8

        def get_max_shape(self):
            return (nG,)

        def __iter__(self):
            return iter(self._wfs_u)

    fake_ibz = _FakeIBZ24()
    monkeypatch.setattr(pw_24, 'comm', SimpleNamespace(size=24))
    ppcg24._initialize(fake_ibz)
    assert ppcg24.max_blocksize == 48


def test_ppcg_gpu_vram_aware_blocksize_and_maintain_hp(monkeypatch):
    pw = PWDesc(ecut=10.0, cell=[4.0, 4.0, 4.0])
    setups = Setups([1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution([0], serial_comm)
    psit = pw.empty(8)
    psit.randomize(seed=11)
    real_wfs = PWFDWaveFunctions(
        psit, spin=0, q=0, k=0, setups=setups,
        relpos_ac=np.array([[0.5, 0.5, 0.5]]),
        atomdist=atomdist, domain_band_comm=serial_comm)
    ham = PWHamiltonian(UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8]), float)

    def _make_fake_ibz(max_elems: int):
        class _FakeGPUIBZ:
            xp = cpupy
            _wfs_u = [real_wfs]
            comm = serial_comm
            band_comm = serial_comm
            domain_comm = serial_comm
            nbands = 8

            def get_max_shape(self):
                return (max_elems,)

            def __iter__(self):
                return iter(self._wfs_u)

        return _FakeGPUIBZ()

    # 1. 40 GiB GPU + ~1 MiB per band -> blocksize=512
    #    Default max_buffer_mem (200 MiB) must NOT disable maintain_hp for
    #    band_bytes = 8 * 32 MiB = 256 MiB (> 200 MiB) on a 40 GiB GPU.
    monkeypatch.setattr(ppcg_mod, '_gpu_free_vram_bytes',
                        lambda xp: 40 * 1024**3)
    ppcg_big = PPCG(
        nbands=8,
        wf_grid=pw,
        band_comm=serial_comm,
        hamiltonian=ham,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2)
    monkeypatch.setattr(
        ppcg_big, '_allocate_work_arrays', lambda *a, **k: None)
    monkeypatch.setattr(ppcg_big, '_allocate_buffer_arrays',
                        lambda *a, **k: None)
    ppcg_big._initialize(_make_fake_ibz(64 * 1024))
    assert ppcg_big.max_blocksize == 512
    assert ppcg_big.maintain_hp is True

    ppcg_big_256 = PPCG(
        nbands=8,
        wf_grid=pw,
        band_comm=serial_comm,
        hamiltonian=ham,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2)
    monkeypatch.setattr(ppcg_big_256, '_allocate_work_arrays',
                        lambda *a, **k: None)
    monkeypatch.setattr(ppcg_big_256, '_allocate_buffer_arrays',
                        lambda *a, **k: None)
    ppcg_big_256._initialize(_make_fake_ibz(2 * 1024 * 1024))
    assert ppcg_big_256.max_blocksize >= 16
    assert ppcg_big_256.maintain_hp is True

    # Explicit max_buffer_mem=0 on 40 GiB GPU is honored
    ppcg_explicit_zero = PPCG(
        nbands=8,
        wf_grid=pw,
        band_comm=serial_comm,
        hamiltonian=ham,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2,
        max_buffer_mem=0)
    monkeypatch.setattr(ppcg_explicit_zero, '_allocate_work_arrays',
                        lambda *a, **k: None)
    monkeypatch.setattr(ppcg_explicit_zero, '_allocate_buffer_arrays',
                        lambda *a, **k: None)
    ppcg_explicit_zero._initialize(_make_fake_ibz(64 * 1024))
    assert ppcg_explicit_zero.maintain_hp is False

    # 2. 512 MiB GPU + default max_buffer_mem + ~128 MiB per band ->
    #    throttled blocksize & maintain_hp=False
    monkeypatch.setattr(ppcg_mod, '_gpu_free_vram_bytes',
                        lambda xp: 512 * 1024**2)
    ppcg_small = PPCG(
        nbands=8,
        wf_grid=pw,
        band_comm=serial_comm,
        hamiltonian=ham,
        convergence={'eigenstates': 1e-8},
        domain_band_comm=serial_comm,
        niter=2)
    monkeypatch.setattr(ppcg_small, '_allocate_work_arrays',
                        lambda *a, **k: None)
    monkeypatch.setattr(ppcg_small, '_allocate_buffer_arrays',
                        lambda *a, **k: None)
    ppcg_small._initialize(_make_fake_ibz(16 * 1024 * 1024))
    assert ppcg_small.max_blocksize < 512
    assert ppcg_small.maintain_hp is False
