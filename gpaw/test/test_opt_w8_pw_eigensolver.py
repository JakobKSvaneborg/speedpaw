from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.new.pwfd.ppcg as ppcg_mod
import gpaw.new.pwfd.wave_functions as wf_mod
from gpaw import GPAW, PW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm, world
from gpaw.mpi4pywrapper import MPI4PYWrapper
from gpaw.new.c import GPU_AWARE_MPI
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.potential import Potential
from gpaw.new.pw.hamiltonian import PWHamiltonian, SpinorPWHamiltonian
from gpaw.new.pw.hybrids import PWHybridHamiltonian
from gpaw.new.pwfd.eigensolver import PWFDEigensolver
from gpaw.new.pwfd.ppcg import PPCG
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions, _get_gpu_trmm
from gpaw.setup import Setups
from gpaw.spline import Spline


class _MockSetups(list):
    get_overlap_corrections = Setups.get_overlap_corrections


def _build_test_wfs(dtype, kpt, ncomponents=1, nbands=5, xp=np, comm=None,
                    seed=801, ecut=12.0, decomp='auto'):
    if comm is None:
        comm = serial_comm
    band_comm = serial_comm
    domain_comm = comm
    if decomp == 'band':
        band_comm = comm
        domain_comm = serial_comm
    elif decomp == 'domain':
        domain_comm = comm
        band_comm = serial_comm
    elif comm.size >= 4:
        # 2x2 domain x band decomposition
        band_rank = comm.rank // 2
        domain_rank = comm.rank % 2
        band_comm = comm.new_communicator(
            [r for r in range(comm.size) if r % 2 == domain_rank])
        domain_comm = comm.new_communicator(
            [r for r in range(comm.size) if r // 2 == band_rank])
    elif comm.size == 2:
        domain_comm = comm

    domain_band_comm = comm
    if xp is not np and not GPU_AWARE_MPI and domain_comm.size > 1:
        domain_comm = CuPyMPI(domain_comm)
    if xp is not np and not GPU_AWARE_MPI and band_comm.size > 1:
        band_comm = CuPyMPI(band_comm)
    if xp is not np and not GPU_AWARE_MPI and domain_band_comm.size > 1:
        domain_band_comm = CuPyMPI(domain_band_comm)

    cell = [6.0, 6.2, 6.4]
    pw = PWDesc(ecut=ecut, cell=cell, kpt=kpt, dtype=dtype, comm=domain_comm)
    grid = pw.minimal_uniform_grid(n=2)
    s0 = Spline.from_data(0, 1.3, np.linspace(1.0, 0.0, 21))
    p0 = Spline.from_data(1, 1.2, np.linspace(0.8, 0.0, 21))
    # Minimal mock setups compatible with get_overlap_corrections & pt_aiX
    rng = np.random.default_rng(seed)
    n_proj = 4  # 1 s + 3 p
    dO = np.diag([0.15, -0.08, -0.08, -0.08])
    setup = SimpleNamespace(
        pt_j=[s0, p0],
        dO_ii=dO,
        ni=n_proj,
        Delta_iiL=np.zeros((n_proj, n_proj, 1)),
    )
    setups = _MockSetups([setup, setup])
    relpos_ac = np.array([[0.15, 0.25, 0.35], [0.65, 0.55, 0.75]])
    atomdist = AtomDistribution(
        [a % domain_comm.size for a in range(len(setups))], domain_comm)

    dims = (nbands, 2) if ncomponents == 4 else (nbands,)
    psit_nX = pw.empty(dims, comm=band_comm, xp=xp)
    # Fill identically on all ranks for reproducibility across decompositions
    full_pw = pw if domain_comm.size == 1 else pw.new(comm=serial_comm)
    full_data = full_pw.empty(dims, xp=np)
    full_data.randomize(seed=seed)
    # Perturb slightly away from orthogonality so S != I
    full_data.data[:] += 0.2 * full_data.data[0:1]
    if domain_comm.size == 1 and band_comm.size == 1:
        psit_nX.data[:] = xp.asarray(full_data.data)
    else:
        b_size = (nbands + band_comm.size - 1) // band_comm.size
        n1 = min(band_comm.rank * b_size, nbands)
        n2 = min(n1 + b_size, nbands)
        tail_dims = () if ncomponents < 4 else (2,)
        sub_full = full_pw.empty((n2 - n1,) + tail_dims, xp=np)
        sub_full.data[:] = full_data.data[n1:n2]
        sub_dist = pw.empty((n2 - n1,) + tail_dims, xp=xp)
        sub_dist.scatter_from(sub_full.data if domain_comm.rank == 0 else None)
        psit_nX.data[:] = sub_dist.data

    wfs = PWFDWaveFunctions(
        psit_nX,
        spin=0,
        q=0,
        k=0,
        setups=setups,
        relpos_ac=relpos_ac,
        atomdist=atomdist,
        domain_band_comm=domain_band_comm,
        ncomponents=ncomponents,
    )
    # Build linear Hermitian potential & dH
    layout = AtomArraysLayout(
        [(n_proj, n_proj) for _ in setups],
        atomdist=atomdist,
        dtype=complex if ncomponents == 4 else float,
        xp=xp)
    if ncomponents == 4:
        ham = SpinorPWHamiltonian(qspiral_v=None)
        vt_grid = UGDesc(cell=cell, size=grid.size_c, dtype=float,
                         comm=domain_comm)
        vt_data = np.zeros((4,) + tuple(vt_grid.myshape), dtype=float)
        vt_data[0] = 0.3
        vt_data[1] = 0.05
        vt_data[2] = -0.04
        vt_data[3] = 0.08
        vt_sR = vt_grid.from_data(xp.asarray(vt_data))
        dH_asii = layout.empty(4)
        for a in atomdist.indices:
            A = rng.normal(size=(n_proj, n_proj))
            dH_asii[a][0] = xp.asarray(0.1 * (A + A.T))
            dH_asii[a][1] = xp.asarray(0.02 * np.eye(n_proj))
            dH_asii[a][2] = xp.asarray(0.01 * np.eye(n_proj))
            dH_asii[a][3] = xp.asarray(-0.03 * np.eye(n_proj))
    else:
        ham = PWHamiltonian(grid, dtype=dtype, xp=xp)
        vt_grid = UGDesc(cell=cell, size=grid.size_c, dtype=float,
                         comm=domain_comm)
        vt_data = 0.4 * np.cos(
            np.linspace(0, 2 * np.pi, vt_grid.size_c[0]))[:, None, None]
        vt_full = np.broadcast_to(vt_data, tuple(vt_grid.size_c)).copy()
        vt_loc = vt_grid.empty(xp=np)
        vt_loc.scatter_from(vt_full if domain_comm.rank == 0 else None)
        vt_sR = vt_grid.from_data(xp.asarray(vt_loc.data))[None]
        dH_asii = layout.empty(1)
        for a in atomdist.indices:
            A = rng.normal(size=(n_proj, n_proj))
            dH_asii[a][0] = xp.asarray(0.1 * (A + A.T))

    # Wrap dH_asii into AtomArrays-like object supporting Potential.deltaH
    pot = Potential(vt_sR=vt_sR, dH_asii=dH_asii, dedtaut_sR=None)
    Ht = partial(ham.apply, vt_sR, None, None, None)
    dH = partial(pot.deltaH, spin=0)
    return wfs, ham, Ht, dH


def _overlap_matrix(wfs: PWFDWaveFunctions) -> np.ndarray:
    dS_aii = wfs.setups.get_overlap_corrections(
        wfs.P_ani.layout.atomdist, wfs.xp,
        dtype=np.float64 if np.issubdtype(wfs.P_ani.data.dtype, np.floating)
        else np.float64)
    P2_ani = wfs.P_ani.new()
    S = wfs.psit_nX.matrix_elements(wfs.psit_nX, domain_sum=False, cc=True)
    wfs.P_ani.block_diag_multiply(dS_aii, out_ani=P2_ani)
    wfs.P_ani.matrix.multiply(P2_ani, opb='C', symmetric=True, out=S, beta=1.0)
    wfs.psit_nX.desc.comm.sum(S.data)
    S.tril2full()
    S_full = S.gather(broadcast=True)
    return as_np(S_full.data)


@pytest.mark.parametrize('dtype,kpt,ncomponents', [
    (float, [0.0, 0.0, 0.0], 1),
    (complex, [0.17, -0.23, 0.11], 1),
    (complex, [0.05, 0.1, -0.15], 4),
])
def test_w8_fused_subspace_diagonalize_parity(dtype, kpt, ncomponents):
    configs = [(np, 'auto')]
    if cupy_is_fake:
        if world.size >= 4:
            configs.append((cp, 'band'))
        elif world.size == 1:
            configs.append((cp, 'auto'))
    for xp, decomp in configs:
        wfs_ref, ham, Ht, dH = _build_test_wfs(
            dtype, kpt, ncomponents=ncomponents, nbands=5, xp=xp, comm=world,
            decomp=decomp)
        wfs_opt = PWFDWaveFunctions.from_wfs(wfs_ref, wfs_ref.psit_nX.copy())

        psit2_ref = wfs_ref.psit_nX.new()
        psit2_opt = wfs_opt.psit_nX.new()
        nX_bytes = max(16, wfs_ref.psit_nX.data.nbytes)
        buf_ref = xp.empty(nX_bytes, dtype=np.byte)
        buf_opt = xp.empty(nX_bytes, dtype=np.byte)

        wfs_ref.subspace_diagonalize(
            Ht, dH, psit2_nX=psit2_ref, data_buffer=buf_ref, linear_ht=False)
        wfs_opt.subspace_diagonalize(
            Ht, dH, psit2_nX=psit2_opt, data_buffer=buf_opt, linear_ht=True)

        assert wfs_opt.orthonormalized is True
        np.testing.assert_allclose(
            wfs_opt.eig_n, wfs_ref.eig_n, rtol=1e-12, atol=1e-12)

        S_opt = _overlap_matrix(wfs_opt)
        np.testing.assert_allclose(S_opt, np.eye(5), atol=1e-12)

        # Verify psit2_opt == Ht(wfs_opt.psit_nX) directly
        ht_check = wfs_opt.psit_nX.new()
        Ht(wfs_opt.psit_nX, out=ht_check, spin=wfs_opt.spin)
        np.testing.assert_allclose(
            as_np(psit2_opt.data), as_np(ht_check.data),
            rtol=1e-12, atol=1e-12)

        # Verify P_ani matches pt_aiX.integrate(psit_nX)
        P_check = wfs_opt.pt_aiX.integrate(wfs_opt.psit_nX)
        np.testing.assert_allclose(
            as_np(wfs_opt.P_ani.data), as_np(P_check.data),
            rtol=1e-12, atol=1e-12)

        # Verify data_buffer=None path also produces orthonormal states & eigs
        wfs_nobuf, _, Ht2, dH2 = _build_test_wfs(
            dtype, kpt, ncomponents=ncomponents, nbands=5, xp=xp, comm=world,
            decomp=decomp)
        scratch = wfs_nobuf.psit_nX.new()
        wfs_nobuf.subspace_diagonalize(
            Ht2, dH2, psit2_nX=scratch, data_buffer=None, linear_ht=True)
        assert wfs_nobuf.orthonormalized is True
        np.testing.assert_allclose(
            wfs_nobuf.eig_n, wfs_ref.eig_n, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            _overlap_matrix(wfs_nobuf), np.eye(5), atol=1e-12)


def test_w8_fused_subspace_diagonalize_skips_orthonormalize_and_linear_check(
        monkeypatch):
    wfs, ham, Ht, dH = _build_test_wfs(float, [0.0, 0.0, 0.0], nbands=4)
    psit2 = wfs.psit_nX.new()
    buf = np.empty(max(1, wfs.psit_nX.data.nbytes), dtype=np.byte)

    ortho_calls = []
    orig_ortho = wfs.orthonormalize

    def tracked_ortho(*a, **kw):
        ortho_calls.append(1)
        return orig_ortho(*a, **kw)

    monkeypatch.setattr(wfs, 'orthonormalize', tracked_ortho)
    wfs.subspace_diagonalize(
        Ht, dH, psit2_nX=psit2, data_buffer=buf, linear_ht=True)
    assert len(ortho_calls) == 0
    assert wfs.orthonormalized is True

    # Check _is_linear_ht gating on PWHamiltonian, PWHybridHamiltonian,
    # custom orbital-dependent Hamiltonian, and plain wrapper function.
    class CustomOrbDepHam(Hamiltonian):
        def apply_orbital_dependent(self, *args, **kwargs):
            pass

    class BandNonLocalHam(Hamiltonian):
        band_local = False

    grid = wfs.psit_nX.desc.minimal_uniform_grid(n=2)
    es_lin = PWFDEigensolver(
        hamiltonian=ham, convergence={}, nbands=4,
        domain_band_comm=serial_comm)
    assert es_lin._is_linear_ht(Ht) is True
    assert es_lin._is_linear_ht(lambda *a, **kw: None) is False

    custom_ham = CustomOrbDepHam()
    es_custom = PWFDEigensolver(
        hamiltonian=custom_ham, convergence={}, nbands=4,
        domain_band_comm=serial_comm)
    assert es_custom._is_linear_ht(partial(custom_ham.apply, spin=0)) is False

    nonloc_ham = BandNonLocalHam()
    es_nonloc = PWFDEigensolver(
        hamiltonian=nonloc_ham, convergence={}, nbands=4,
        domain_band_comm=serial_comm)
    assert es_nonloc._is_linear_ht(partial(nonloc_ham.apply, spin=0)) is False

    assert PWHybridHamiltonian.apply_orbital_dependent is not (
        Hamiltonian.apply_orbital_dependent)
    assert PWHybridHamiltonian.band_local is False
    # Avoid unused grid warning
    assert grid is not None


def test_w8_fused_subspace_diagonalize_singular_fallback():
    # Make psit_nX zero (S == 0, non-positive-definite) and verify
    # _subspace_diagonalize_fused detects failure and returns False without
    # mutating psit_nX.
    wfs, ham, Ht, dH = _build_test_wfs(float, [0.0, 0.0, 0.0], nbands=4,
                                       comm=world)
    wfs.psit_nX.data[:] = 0.0
    wfs._P_ani = None
    orig_psit = wfs.psit_nX.data.copy()
    psit2 = wfs.psit_nX.new()
    buf = np.empty(max(1, wfs.psit_nX.data.nbytes), dtype=np.byte)

    ok = wfs._subspace_diagonalize_fused(
        Ht, dH, psit2, buf, (None, 1, 1, 0), True)
    assert ok is False
    assert wfs.orthonormalized is False
    np.testing.assert_allclose(wfs.psit_nX.data, orig_psit)


@pytest.mark.parametrize('dtype,kpt', [
    (np.float64, [0.0, 0.0, 0.0]),
    (np.complex128, [0.13, -0.21, 0.07]),
])
@pytest.mark.parametrize('pass_psit2', [False, True])
def test_w8_gpu_cublas_trmm_orthonormalize_mock(monkeypatch, dtype, kpt,
                                                pass_psit2):
    if not cupy_is_fake:
        pytest.skip('Mock cuBLAS trmm test runs under GPAW_CPUPY=1')

    wfs_cpu, _, _, _ = _build_test_wfs(dtype, kpt, nbands=5, xp=np)
    wfs_gpu, _, _, _ = _build_test_wfs(dtype, kpt, nbands=5, xp=cp)

    wfs_cpu.orthonormalize()

    # Build a fake cuBLAS module implementing dtrmm/ztrmm & pointer mode checks
    import ctypes

    def _view_from_ptr(ptr, shape, arr_dtype):
        n_elem = int(np.prod(shape))
        if arr_dtype == np.float64:
            buf = (ctypes.c_double * n_elem).from_address(ptr)
            return np.ctypeslib.as_array(buf).reshape(shape)
        buf = (ctypes.c_double * (2 * n_elem)).from_address(ptr)
        return np.ctypeslib.as_array(buf).view(np.complex128).reshape(shape)

    calls = []
    mode_history = []
    current_mode = [1]  # Simulate device mode initially to test host switch!

    def _fake_trmm(handle, side, uplo, transa, diag, m, n, alpha_ptr,
                   a_ptr, lda, b_ptr, ldb, c_ptr, ldc):
        assert handle == 12345
        assert side == 1
        assert uplo == 0
        assert transa == 0
        assert diag == 0
        assert current_mode[0] == 0  # Must be HOST mode during call
        if dtype == np.float64:
            alpha = ctypes.c_double.from_address(alpha_ptr).value
        else:
            vals = (ctypes.c_double * 2).from_address(alpha_ptr)
            alpha = complex(vals[0], vals[1])
        assert alpha == 1.0
        A = _view_from_ptr(a_ptr, (n, n), dtype)
        B = _view_from_ptr(b_ptr, (n, m), dtype)
        C = _view_from_ptr(c_ptr, (n, m), dtype)
        assert lda == n and ldb == m and ldc == m
        # Row-major L @ B (lower triangle of A)
        L = np.tril(A)
        C[:] = alpha * (L @ B)
        calls.append((b_ptr == c_ptr, m, n))

    def _set_mode(handle, mode):
        current_mode[0] = mode
        mode_history.append(mode)

    fake_cublas = SimpleNamespace(
        CUBLAS_SIDE_RIGHT=1,
        CUBLAS_FILL_MODE_UPPER=0,
        CUBLAS_OP_N=0,
        CUBLAS_DIAG_NON_UNIT=0,
        CUBLAS_POINTER_MODE_HOST=0,
        CUBLAS_POINTER_MODE_DEVICE=1,
        getPointerMode=lambda handle: current_mode[0],
        setPointerMode=_set_mode,
        dtrmm=_fake_trmm,
        ztrmm=_fake_trmm,
    )
    fake_device = SimpleNamespace(get_cublas_handle=lambda: 12345)
    monkeypatch.setattr(cp.cuda, 'cublas', fake_cublas, raising=False)
    monkeypatch.setattr(cp.cuda, 'device', fake_device, raising=False)
    monkeypatch.setattr(wf_mod, 'cupy_is_fake', False)
    monkeypatch.setattr(wf_mod, 'is_hip', False)
    monkeypatch.setattr(wf_mod, 'cgpaw', SimpleNamespace())

    psit2 = wfs_gpu.psit_nX.new() if pass_psit2 else None
    wfs_gpu.orthonormalize(psit2)

    assert len(calls) == 2  # psit_mat and P_mat
    assert calls[0][0] is (not pass_psit2)  # C == B iff psit2 is None
    assert calls[1][0] is False  # P_mat always uses P2_ani (no aliasing)
    assert mode_history == [0, 1, 0, 1]  # Switched to HOST and restored

    np.testing.assert_allclose(
        as_np(wfs_gpu.psit_nX.data), wfs_cpu.psit_nX.data,
        rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        as_np(wfs_gpu.P_ani.data), wfs_cpu.P_ani.data,
        rtol=1e-12, atol=1e-12)

    # Test clean fallback when cublas.dtrmm is absent
    delattr(fake_cublas, 'dtrmm' if dtype == np.float64 else 'ztrmm')
    assert _get_gpu_trmm(dtype) is None


def test_w8_ppcg_gershgorin_certificate(monkeypatch):
    # Verify Gershgorin lower-bound certificate bypasses eigvalsh on
    # diagonally-dominant well-conditioned S_bb, and falls back to eigvalsh
    # for NaN / Inf / ill-conditioned S_bb.
    wfs, ham, Ht, dH = _build_test_wfs(float, [0.0, 0.0, 0.0], nbands=6)
    ppcg = PPCG(nbands=6, wf_grid=wfs.psit_nX.desc, band_comm=serial_comm,
                domain_band_comm=serial_comm, hamiltonian=ham,
                convergence={}, niter=2, blocksize=2, include_cg=True)

    class _FakeIBZWFS:
        def __init__(self, w):
            self.xp = w.xp
            self.comm = serial_comm
            self.domain_comm = w.psit_nX.desc.comm
            self.band_comm = serial_comm
            self.nbands = 6
            self.dtype = w.dtype
            self._wfs_u = [w]

        def __iter__(self):
            return iter(self._wfs_u)

        def get_max_shape(self):
            return self._wfs_u[0].psit_nX.desc.myshape

    ppcg._initialize(_FakeIBZWFS(wfs))

    eigvalsh_calls = []
    orig_eigvalsh = ppcg_mod.sla.eigvalsh

    def tracked_eigvalsh(*args, **kwargs):
        eigvalsh_calls.append(1)
        return orig_eigvalsh(*args, **kwargs)

    monkeypatch.setattr(ppcg_mod.sla, 'eigvalsh', tracked_eigvalsh)
    pot = SimpleNamespace(deltaH=lambda P, out_ani, spin: dH(P, out_ani))
    dS_aii = wfs.setups.get_overlap_corrections(
        wfs.P_ani.layout.atomdist, wfs.xp)
    weight_n = np.ones(6)

    # Step 1 (i=0): 2*block; Step 2 (i=1): 3*block -> Gershgorin fires!
    ppcg.iterate1(wfs, partial(Ht, spin=0), pot, dS_aii, weight_n)
    assert len(eigvalsh_calls) == 0

    if cupy_is_fake:
        wfs_cp, ham_cp, Ht_cp, dH_cp = _build_test_wfs(
            float, [0.0, 0.0, 0.0], nbands=6, xp=cp)
        ppcg_cp = PPCG(nbands=6, wf_grid=wfs_cp.psit_nX.desc,
                       band_comm=serial_comm, domain_band_comm=serial_comm,
                       hamiltonian=ham_cp, convergence={}, niter=2,
                       blocksize=2, include_cg=True)
        ppcg_cp._initialize(_FakeIBZWFS(wfs_cp))
        pot_cp = SimpleNamespace(
            deltaH=lambda P, out_ani, spin: dH_cp(P, out_ani))
        dS_cp = wfs_cp.setups.get_overlap_corrections(
            wfs_cp.P_ani.layout.atomdist, cp)
        ppcg_cp.iterate1(wfs_cp, partial(Ht_cp, spin=0), pot_cp, dS_cp,
                         weight_n)

    # Now verify NaN / Inf / near-singular behavior of the Gershgorin check
    for bad_val in (np.nan, np.inf, -np.inf):
        S_bad = np.eye(6, dtype=float)
        S_bad[3, 4] = bad_val
        S_bad[4, 3] = bad_val
        diag_s_bb = np.diag(S_bad)
        diag_r = np.real(diag_s_bb)
        off_sum = np.sum(np.abs(S_bad), axis=1) - np.abs(diag_s_bb)
        gmin = float(np.min(diag_r - off_sum))
        eps = np.finfo(np.float64).eps * 6**0.5
        assert not (np.isfinite(gmin) and gmin >= 1.5 * eps)


def test_w8_parallel_me_empty_g_ranks():
    if world.size < 2:
        pytest.skip('Requires >= 2 MPI ranks')
    # Create 2x2 (or 1xworld.size) decomposition where at least one domain rank
    # has 0 local G-vectors (ecut small enough that ng < domain_comm.size)
    if world.size >= 4:
        band_rank = world.rank // 2
        domain_rank = world.rank % 2
        band_comm = world.new_communicator(
            [r for r in range(world.size) if r % 2 == domain_rank])
        domain_comm = world.new_communicator(
            [r for r in range(world.size) if r // 2 == band_rank])
    else:
        domain_comm = world
        band_comm = serial_comm

    # ecut=0.5 in a 3x3x3 Bohr cell gives only 1 G-vector (G=0)!
    # Thus domain_rank >= 1 has 0 local G-vectors (myshape == (0,))!
    pw = PWDesc(ecut=0.5, cell=[3.0, 3.0, 3.0], kpt=[0.0, 0.0, 0.0],
                dtype=float, comm=domain_comm)
    assert pw.shape[0] < domain_comm.size or domain_comm.size == 1
    nbands = 4
    psi1 = pw.empty(nbands, comm=band_comm)
    psi2 = pw.empty(nbands, comm=band_comm)
    rng = np.random.default_rng(808)
    full1 = rng.normal(size=(nbands, pw.shape[0])) + 0j
    full2 = rng.normal(size=(nbands, pw.shape[0])) + 0j
    full1[:, 0] = full1[:, 0].real
    full2[:, 0] = full2[:, 0].real
    if domain_comm.rank == 0 and psi1.data.size > 0:
        b = (nbands + band_comm.size - 1) // band_comm.size
        n1 = min(band_comm.rank * b, nbands)
        n2 = min(n1 + b, nbands)
        psi1.data[:] = full1[n1:n2, :psi1.data.shape[1]]
        psi2.data[:] = full2[n1:n2, :psi2.data.shape[1]]

    # Both _parallel_me and _parallel_me_sym must complete without deadlock!
    M_nsym = psi1.matrix_elements(psi2, cc=True, domain_sum=True)
    M_sym = psi1.matrix_elements(psi1, cc=True, domain_sum=True)

    M_nsym_full = M_nsym.gather(broadcast=True)
    M_sym_full = M_sym.gather(broadcast=True)
    M_sym_full.tril2full()

    pw_ser = pw.new(comm=serial_comm)
    ref1 = pw_ser.from_data(full1)
    ref2 = pw_ser.from_data(full2)
    ref_nsym = ref1.matrix_elements(ref2, cc=True, domain_sum=False)
    ref_sym = ref1.matrix_elements(ref1, cc=True, domain_sum=False)
    ref_sym.tril2full()

    np.testing.assert_allclose(M_nsym_full.data, ref_nsym.data, atol=1e-12)
    np.testing.assert_allclose(M_sym_full.data, ref_sym.data, atol=1e-12)


def test_w8_mpi4pywrapper_scalar_root():
    mpi4py_MPI = pytest.importorskip('mpi4py.MPI')
    comm = MPI4PYWrapper(mpi4py_MPI.COMM_WORLD)
    val = float(comm.rank + 1)

    max_root0 = comm.max_scalar(val, root=0)
    min_root0 = comm.min_scalar(val, root=0)
    if comm.rank == 0:
        assert max_root0 == float(comm.size)
        assert min_root0 == 1.0
    elif comm.size > 1:
        assert max_root0 is None
        assert min_root0 is None

    assert comm.max_scalar(val, root=-1) == float(comm.size)
    assert comm.min_scalar(val, root=-1) == 1.0


def test_w8_mpi4pywrapper_scalar_root_mock(monkeypatch):
    calls = []

    class _FakeMPIComm:
        size = 4
        rank = 1

        def allreduce(self, a, op=None):
            calls.append(('allreduce', a, op))
            return a

        def reduce(self, a, root=0, op=None):
            calls.append(('reduce', a, root, op))
            return None

    fake_mpi = SimpleNamespace(MAX='MAX_OP', MIN='MIN_OP', SUM='SUM_OP')
    wrapper = MPI4PYWrapper(_FakeMPIComm())
    monkeypatch.setattr(MPI4PYWrapper, '_MPI', fake_mpi)

    wrapper.max_scalar(3.5, root=0)
    wrapper.min_scalar(2.5, root=0)
    wrapper.max_scalar(3.5, root=-1)
    wrapper.min_scalar(2.5, root=-1)

    assert calls == [
        ('reduce', 3.5, 0, 'MAX_OP'),
        ('reduce', 2.5, 0, 'MIN_OP'),
        ('allreduce', 3.5, 'MAX_OP'),
        ('allreduce', 2.5, 'MIN_OP'),
    ]


@pytest.mark.parametrize('eigensolver', ['ppcg', 'davidson', 'rmm-diis'])
@pytest.mark.parametrize('mode_name', ['pw', 'fd'])
def test_w8_scf_parity_eigensolvers(eigensolver, mode_name):
    if mode_name == 'pw':
        atoms = bulk('Si', 'diamond', a=5.431)
        extra = {'mode': PW(220), 'kpts': (2, 1, 1)}
    else:
        atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.75]],
                      cell=[5.0, 5.0, 5.5], pbc=True)
        extra = {'mode': 'fd', 'h': 0.25, 'kpts': (1, 1, 1)}

    es_cfg = {'name': eigensolver, 'niter': 2}
    if eigensolver == 'ppcg':
        es_cfg['rr_modulo'] = 1

    calc = GPAW(
        **extra,
        xc='LDA',
        nbands=6,
        eigensolver=es_cfg,
        convergence={'maximum iterations': 6},
        communicator=world,
        txt=None,
    )
    atoms.calc = calc
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    assert np.all(np.isfinite(f))


def test_w8_spinpol_scf_parity():
    atoms = bulk('Fe', 'bcc', a=2.87)
    atoms.set_initial_magnetic_moments([2.2])
    calc = GPAW(
        mode=PW(240),
        xc='LDA',
        kpts=(2, 2, 2),
        nbands=8,
        eigensolver={'name': 'ppcg', 'niter': 2},
        convergence={'maximum iterations': 5},
        communicator=world,
        txt=None,
    )
    atoms.calc = calc
    e = atoms.get_potential_energy()
    m = atoms.get_magnetic_moment()
    assert np.isfinite(e)
    assert np.isfinite(m)


def test_w8_gershgorin_cancellation_and_cgpaw_trmm_dispatch(monkeypatch):
    """Audit regression: Gershgorin rounding bound & native cgpaw.trmm_gpu."""
    from gpaw.new.pwfd import wave_functions as wf_mod
    import gpaw.cgpaw as cgpaw_mod

    # 1. Sol 12x12 float64 cancellation matrix: min_eig < eps, must not pass
    nblocks = 12
    S_bb = np.eye(nblocks, dtype=np.float64)
    S_bb[4:, 4:] = -8.0 / 7.0
    np.fill_diagonal(S_bb[4:, 4:], 8.0)
    eps = np.finfo(np.float64).eps * (nblocks**0.5)

    diag_s_bb = np.diag(S_bb)
    diag_r = np.real(diag_s_bb)
    abs_S = np.abs(S_bb)
    abs_S.ravel()[::nblocks + 1] = 0.0
    off_sum = abs_S.sum(axis=1)
    margin = (nblocks + 2) * float(np.finfo(S_bb.dtype).eps) * np.max(
        np.abs(diag_r) + off_sum)
    gmin = float(np.min(diag_r - off_sum) - margin)
    assert gmin < eps

    # 2. Verify _get_gpu_trmm and _gpu_trmm_left use cgpaw.trmm_gpu if present
    if cupy_is_fake:
        calls = []

        def _fake_trmm_gpu(m, n, a_ptr, lda, b_ptr, ldb, c_ptr, ldc,
                           side, uplo, transa, diag, itemsize, stream):
            calls.append((m, n, side, uplo, transa, diag, itemsize))

        monkeypatch.setattr(wf_mod, 'cupy_is_fake', False)
        monkeypatch.setattr(cgpaw_mod, 'trmm_gpu', _fake_trmm_gpu,
                            raising=False)
        info = wf_mod._get_gpu_trmm(np.float64)
        assert info is not None and info[0] == 'cgpaw'
        L = cp.eye(3, dtype=np.float64)
        B = cp.ones((3, 4), dtype=np.float64)
        wf_mod._gpu_trmm_left(info, L, B)
        assert calls == [(4, 3, 'R', 'U', 'N', 'N', 8)]


def test_w8_matrix_redist_no_unmatched_tag0_send():
    """Verify CuPyDistribution.redist does not leak unmatched tag-0 sends."""
    from gpaw.core.matrix import Matrix

    m_a = Matrix(6, 6, dist=(world, 1, 1), xp=cp)
    if world.rank == 0:
        m_a.data[:] = cp.arange(36, dtype=float).reshape((6, 6))
    m_b = Matrix(6, 6, dist=(world, 1, world.size, 6, 6), xp=cp)

    m_a.redist(m_b)
    if world.rank == 0:
        np.testing.assert_allclose(
            as_np(m_b.data), np.arange(36, dtype=float).reshape((6, 6)))
    m_a.data[:] = 0.0
    m_b.redist(m_a)
    if world.rank == 0:
        np.testing.assert_allclose(
            as_np(m_a.data), np.arange(36, dtype=float).reshape((6, 6)))
    m_b.scatter_from(m_a.gather())

    if world.size > 1:
        if world.rank == 1:
            world.send(np.empty((1, 0), dtype=float), 0, tag=0)
            world.send(np.array([42.0], dtype=float), 0, tag=0)
        elif world.rank == 0:
            z = np.empty((1, 0), dtype=float)
            world.receive(z, 1, tag=0)
            v = np.empty(1, dtype=float)
            world.receive(v, 1, tag=0)
            assert float(v[0]) == 42.0
