from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

import gpaw.gpu.cpupy as cpupy
from gpaw import GPAW, PW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.fd_operators import FDOperator, Laplace
from gpaw.gpu import as_np, cupy as real_cupy, cupy_is_fake
from gpaw.mpi import serial_comm
from gpaw.new.c import GPU_ENABLED
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.new.pw.hybrids import Psit, _get_species_q1_fwd_4d
from gpaw.new.pw.nschse import NonSelfConsistentHybridXCCalculator
from gpaw.new.xc.gpu_xc_kernels import (
    _SCAN_NSPINS1_CUDA_SRC,
    _scan_nspins1_reference,
    evaluate_scan_nspins1_gpu,
    is_gpu_scan_supported,
)
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.preconditioner import Preconditioner
from gpaw.xc import XC


def _detect_gpu_xp():
    if not GPU_ENABLED and cupy_is_fake:
        return cpupy, True
    try:
        if real_cupy.cuda.is_available():
            return real_cupy, True
    except Exception:
        pass
    return None, False


_GPU_XP, _HAS_GPU_XP = _detect_gpu_xp()
_ROOT = Path(__file__).resolve().parents[2]


def test_w7_gpu_fd_vt_fusion_sources_and_dtype_guards(monkeypatch):
    """Verify fused GPU FD+vt kernels/paths and destination dtype guards."""
    import gpaw.fd_operators as fd_ops_mod
    import gpaw.new.fd.hamiltonian as fd_ham_mod
    bmgs_h = (_ROOT / 'c' / 'gpu' / 'bmgs.h').read_text()
    assert 'bmgs_fd_vt_gpu(' in bmgs_h
    assert 'bmgs_fd_vt_gpuz(' in bmgs_h

    gpu_ops = (_ROOT / 'c' / 'gpu' / 'operators.cpp').read_text()
    for token in (
            'bmgs_fd_vt_gpu', 'bmgs_fd_vt_gpuz',
            'GPAW_BOUNDARY_SKIP', 'GPAW_BOUNDARY_ONLY',
            'GPAW_BOUNDARY_NORMAL', 'expected_type'):
        assert token in gpu_ops

    fd_cpp = (_ROOT / 'c' / 'gpu' / 'kernels' / 'fd.cpp').read_text()
    for token in (
            'FD_kernel_vt', 'FD_kernel_onlyb_vt',
            'fd_kernel_general_vt', 'fd_kernel_general_onlyb_vt',
            'vt_stride_x', 'vt_stride_y', 'bjb1.z / NDOUBLE'):
        assert token in fd_cpp

    # Test FDOperator Python validation & fused vs unfused apply_gpu dispatch
    gd = GridDescriptor((8, 8, 8), (4.0, 4.0, 4.0), pbc_c=(True, True, True),
                        comm=serial_comm)
    op = Laplace(gd, -0.5, 3, float, xp=np)

    calls = []

    class _SpyOperator:
        def apply_gpu(self, *args):
            calls.append(args)

    class _DummyData:
        def __init__(self, arr):
            self._arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim
            self.flags = arr.flags
            self.data = SimpleNamespace(ptr=int(arr.ctypes.data))

    class _SpyXP:
        ndarray = _DummyData

    spy_op = object.__new__(FDOperator)
    spy_op.xp = _SpyXP
    spy_op.dtype = float
    spy_op.shape = tuple(gd.n_c)
    spy_op.operator = _SpyOperator()

    arr_f64 = _DummyData(np.ones((2, 8, 8, 8), dtype=np.float64))
    out_f64 = _DummyData(np.empty((2, 8, 8, 8), dtype=np.float64))
    out_f32 = _DummyData(np.empty((2, 8, 8, 8), dtype=np.float32))
    out_c128 = _DummyData(np.empty((2, 8, 8, 8), dtype=np.complex128))
    vt_f64 = _DummyData(np.ones((8, 8, 8), dtype=np.float64))
    vt_f32 = _DummyData(np.ones((8, 8, 8), dtype=np.float32))

    # Mismatched destination dtype must fail BEFORE calling apply_gpu
    monkeypatch.setattr(fd_ops_mod, 'cupy_is_fake', False)
    with pytest.raises(TypeError):
        spy_op.apply(arr_f64, out_f32)
    with pytest.raises(TypeError):
        spy_op.apply(arr_f64, out_c128)
    with pytest.raises(TypeError):
        spy_op.apply(arr_f64, out_f64, vt_xg=vt_f32)
    assert calls == []

    # 7-arg call with vt=None / vt_f64.data.ptr and caller CUDA stream ptr
    spy_op.apply(arr_f64, out_f64)
    spy_op.apply(arr_f64, out_f64, vt_xg=vt_f64)
    assert len(calls) == 2
    assert len(calls[0]) == 7
    assert calls[0][5] is None and calls[0][6] == 0
    assert len(calls[1]) == 7
    assert calls[1][5] == vt_f64.data.ptr and calls[1][6] == 0

    # Verify non-zero caller CUDA stream pointer is forwarded across both paths
    _SpyXP.cuda = SimpleNamespace(
        get_current_stream=lambda: SimpleNamespace(ptr=0xBEEF))
    try:
        spy_op.apply(arr_f64, out_f64, vt_xg=vt_f64)
        assert len(calls) == 3 and calls[2][6] == 0xBEEF

        # Verify FDHamiltonian.apply_local_potential uses fused apply_gpu on
        # real GPU with vt and stream pointers and enforces out.dtype
        grid = UGDesc(cell=[4.0, 4.0, 4.0], size=(8, 8, 8), comm=serial_comm)
        ham = FDHamiltonian(grid, kin_stencil=3, xp=np)
        ham_calls = []

        class _HamSpyOp:
            def apply_gpu(self, *args):
                ham_calls.append(args)

        ham.kin = SimpleNamespace(
            xp=_SpyXP,
            dtype=float,
            shape=(8, 8, 8),
            operator=_HamSpyOp(),
        )
        monkeypatch.setattr(fd_ham_mod, 'cupy_is_fake', False)
        psit_u = grid.empty(2, xp=np)
        vt_u = grid.empty(xp=np)
        out_u = grid.empty(2, xp=np)
        psit_u.data = arr_f64
        vt_u.data = vt_f64
        out_u.data = out_f64
        ham.apply_local_potential(vt_u, psit_u, out_u)
        assert len(ham_calls) == 1 and len(ham_calls[0]) == 7
        assert ham_calls[0][5] == vt_f64.data.ptr
        assert ham_calls[0][6] == 0xBEEF
    finally:
        del _SpyXP.cuda

    out_bad = UGDesc(cell=[4.0, 4.0, 4.0], size=(8, 8, 8),
                     dtype=complex, comm=serial_comm).empty(2, xp=np)
    with pytest.raises(TypeError):
        ham.apply_local_potential(vt_u, psit_u, out_bad)
    assert op is not None


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [float, complex])
def test_w7_fd_precond_fp32_single_collective_and_halo_reuse(mpi, dtype):
    """Single comm0.max collective preserves 0/subnormal/inf/nan + reuse."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    gd = GridDescriptor((16, 24, 32), (6.0, 6.4, 6.8),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin_gpu = Laplace(gd, -0.5, 3, dtype, xp=xp_gpu)
    kin_cpu = Laplace(gd, -0.5, 3, dtype, xp=np)
    pc_gpu = Preconditioner(gd, kin_gpu, dtype=dtype, block=5,
                            xp=xp_gpu, fp32=True)
    pc_cpu32 = Preconditioner(gd, kin_cpu, dtype=dtype, block=5,
                              xp=np, fp32=True)
    pc_cpu64 = Preconditioner(gd, kin_cpu, dtype=dtype, block=5,
                              xp=np, fp32=False)

    rng = np.random.default_rng(77 + gd.comm.rank)
    phases = np.exp(2j * np.pi * rng.random((3, 2)))
    kpt = SimpleNamespace(phase_cd=phases)

    base = rng.normal(size=tuple(gd.n_c))
    if dtype is complex:
        # Put large imaginary part to verify complex max(|re|, |im|)
        base = 0.1 * base + 2.5j * rng.normal(size=tuple(gd.n_c))

    res = np.zeros((5,) + tuple(gd.n_c), dtype=dtype)
    res[0] = base
    res[1] = 0.0
    res[2] = base * 1e-310
    res[3] = base
    if gd.comm.rank == gd.comm.size - 1 and res[3].size > 0:
        res[3].ravel()[-1] = np.nan
    res[4] = base
    if gd.comm.rank == 0 and res[4].size > 0:
        res[4].ravel()[0] = np.inf

    # Prime state and wrap comm0.max to count collectives per call
    res_xp = xp_gpu.asarray(res)
    out1 = pc_gpu(res_xp, kpt)
    st = pc_gpu._gpu_fp32_state
    orig_comm0 = st['comm0']
    max_calls = []

    class _MaxSpyComm:
        def __init__(self, inner):
            self._inner = inner
            self.rank = inner.rank
            self.size = inner.size

        def max(self, a):
            max_calls.append((tuple(a.shape), a.dtype))
            return self._inner.max(a)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    st['comm0'] = _MaxSpyComm(orig_comm0)
    try:
        out2 = pc_gpu(res_xp, kpt)
    finally:
        st['comm0'] = orig_comm0

    if orig_comm0.size > 1:
        assert len(max_calls) == 1
        assert max_calls[0] == ((10,), np.dtype(np.float64))
    else:
        assert len(max_calls) == 0

    if orig_comm0.size > 1:
        assert len(st['halo_recv_bufs']) == 2
        assert len(st['halo_send_bufs']) == 2
        assert st['halo_recv_bufs'][0] is not st['halo_recv_bufs'][1]
        assert st['halo_send_bufs'][0] is not st['halo_send_bufs'][1]

    out_np = as_np(out2)
    assert np.allclose(as_np(out1), out_np, equal_nan=True)
    # Band 1 (exact zero) and band 2 (subnormal) stay finite & untainted
    # by band 3's NaN or band 4's inf!
    assert np.all(out_np[1] == 0.0)
    ref_b2 = pc_cpu32(res[2:3], kpt)[0]
    assert np.all(np.isfinite(out_np[2]))
    assert np.allclose(out_np[2], ref_b2, rtol=1e-12, atol=1e-320)
    assert np.isnan(out_np[3]).any()

    # Band 0 matches CPU fp64 reference to fp32 tolerance
    ref_b0 = pc_cpu64(res[:1], kpt)[0]
    rel_err = (np.linalg.norm(out_np[0] - ref_b0) /
               max(np.linalg.norm(ref_b0), 1e-12))
    assert rel_err < 1e-5


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('pbc', [(True, True, True), (True, False, True)])
def test_w7_cpu_fd_precond_k2_simd_and_edge_cases(mpi, dtype, pbc):
    """Verify CPU C++ fd_precond (fused k=2 trilinear + single Allreduce)."""
    cell = [[6.0, 0.0, 0.0], [1.2, 5.8, 0.0], [0.0, 0.0, 6.4]]
    gd = GridDescriptor((16, 24, 32), cell, pbc_c=pbc, comm=mpi.comm)
    kin = Laplace(gd, -0.5, 3, dtype, xp=np)
    pc_c32 = Preconditioner(gd, kin, dtype=dtype, block=3, xp=np, fp32=True)
    pc_c64 = Preconditioner(gd, kin, dtype=dtype, block=3, xp=np, fp32=False)
    pc_py = Preconditioner(gd, kin, dtype=dtype, block=3, xp=np, fp32=False)
    pc_py.use_c_precond = False

    rng = np.random.default_rng(314 + gd.comm.rank)
    phases = np.exp(2j * np.pi * rng.random((3, 2)))
    kpt = SimpleNamespace(phase_cd=phases)

    res = rng.normal(size=(5,) + tuple(gd.n_c))
    if dtype is complex:
        res = res + 1j * rng.normal(size=res.shape)

    out_c32 = np.empty_like(res)
    out_c64 = np.empty_like(res)
    out_py = np.empty_like(res)
    pc_c32(res, kpt, out=out_c32)
    pc_c64(res, kpt, out=out_c64)
    pc_py(res, kpt, out=out_py)
    assert np.allclose(out_c64, out_py, atol=1e-12)
    rel = np.linalg.norm(out_c32 - out_py) / max(np.linalg.norm(out_py), 1e-12)
    assert rel < 1e-5

    # Per-band NaN isolation: band 1 is exact zero, band 2 has NaN on last rank
    edge = np.zeros((3,) + tuple(gd.n_c), dtype=dtype)
    edge[0] = res[0]
    edge[2] = res[1]
    if gd.comm.rank == gd.comm.size - 1 and edge[2].size > 0:
        edge[2].ravel()[0] = np.nan
    out_edge = pc_c32(edge, kpt)
    assert np.all(out_edge[1] == 0.0)
    assert np.isnan(out_edge[2]).any()
    assert np.all(np.isfinite(out_edge[0]))


def test_w7_hybrid_q1_cache_matmul_and_nschse_vram_gate(mpi):
    """Verify Psit Q1 cache invalidation, matmul parity, and nschse VRAM."""
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=(6, 6, 6))
    ut = grid.empty(4, xp=np)
    ut.data[:] = 1.0
    atom_layout = AtomArraysLayout([3, 3],
                                   AtomDistribution.from_number_of_atoms(2),
                                   dtype=complex)
    P_ani = atom_layout.empty(4)
    rng = np.random.default_rng(9)
    Q1_aniL = {
        0: rng.normal(size=(4, 3, 5)) + 1j * rng.normal(size=(4, 3, 5)),
        1: rng.normal(size=(4, 3, 5)) + 1j * rng.normal(size=(4, 3, 5)),
    }
    psit = Psit(ut_nR=ut, P_ani=P_ani, f_n=np.ones(4),
                kpt_c=np.array([0.1, 0.2, 0.3]), Q_aniL=Q1_aniL, spin=0)

    eikR1 = np.exp(1j * rng.random(2)).conj()
    q_ref = np.empty((2, 3, 2, 5), dtype=np.complex128)
    for s_i, a in enumerate([0, 1]):
        q_ref[s_i] = np.moveaxis(Q1_aniL[a][[0, 2]], 0, 1) * eikR1[s_i]

    q_cached_1 = _get_species_q1_fwd_4d(
        psit, [0, 1], 2, 3, 5, [0, 2], np.array([0, 2]), np.array([0, 2]),
        eikR1, np, np.complex128)
    raw_1 = next(iter(psit._species_q1_cache.values()))
    q_cached_2 = _get_species_q1_fwd_4d(
        psit, [0, 1], 2, 3, 5, [0, 2], np.array([0, 2]), np.array([0, 2]),
        eikR1.copy(), np, np.complex128)
    assert np.allclose(q_cached_1, q_ref, atol=1e-14)
    assert np.allclose(q_cached_2, q_cached_1, atol=1e-14)
    assert len(psit._species_q1_cache) == 1
    assert next(iter(psit._species_q1_cache.values())) is raw_1

    # Phase change reuses unphased raw cache without host sync
    eikR2 = np.exp(1j * rng.random(2)).conj()
    q_phase = _get_species_q1_fwd_4d(
        psit, [0, 1], 2, 3, 5, [0, 2], np.array([0, 2]), np.array([0, 2]),
        eikR2, np, np.complex128)
    assert next(iter(psit._species_q1_cache.values())) is raw_1
    q_ref2 = np.empty((2, 3, 2, 5), dtype=np.complex128)
    for s_i, a in enumerate([0, 1]):
        q_ref2[s_i] = np.moveaxis(Q1_aniL[a][[0, 2]], 0, 1) * eikR2[s_i]
    assert np.allclose(q_phase, q_ref2, atol=1e-14)

    # Replacing orbital array invalidates raw cache cleanly
    Q1_aniL[0] = rng.normal(size=(4, 3, 5)) + 1j * rng.normal(size=(4, 3, 5))
    q_new_orb = _get_species_q1_fwd_4d(
        psit, [0, 1], 2, 3, 5, [0, 2], np.array([0, 2]), np.array([0, 2]),
        eikR1, np, np.complex128)
    raw_2 = list(psit._species_q1_cache.values())[-1]
    assert raw_2 is not raw_1
    assert np.allclose(
        q_new_orb[0], np.moveaxis(Q1_aniL[0][[0, 2]], 0, 1) * eikR1[0],
        atol=1e-14)

    # Replacing kpt_c invalidates raw cache cleanly
    psit.kpt_c = np.array([0.2, 0.2, 0.3])
    q_new_kpt = _get_species_q1_fwd_4d(
        psit, [0, 1], 2, 3, 5, [0, 2], np.array([0, 2]), np.array([0, 2]),
        eikR1, np, np.complex128)
    raw_3 = list(psit._species_q1_cache.values())[-1]
    assert raw_3 is not raw_2
    assert q_new_kpt.shape == q_new_orb.shape

    # Matmul algebraic parity checks matching ibz2bz, _apply3, and _exx_part
    Delta = rng.normal(size=(6, 6, 9))
    P = rng.normal(size=(5, 6)) + 1j * rng.normal(size=(5, 6))
    ref_ibz = np.einsum('ijL, nj -> niL', Delta, P.conj())
    dt = np.ascontiguousarray(Delta.transpose(1, 0, 2).reshape((6, -1)))
    new_ibz = (P.conj() @ dt).reshape((5, 6, 9))
    assert np.allclose(new_ibz, ref_ibz, atol=1e-13)

    tmp_yG = rng.normal(size=(4, 17)) + 1j * rng.normal(size=(4, 17))
    rhot_yG = rng.normal(size=(4, 17)) + 1j * rng.normal(size=(4, 17))
    v_G = rng.uniform(0.1, 2.0, size=17)
    ref_e12 = np.einsum('nG, nG -> n', tmp_yG.view(float), rhot_yG.view(float))
    new_e12 = (
        tmp_yG.view(float).reshape((4, 1, 34))
        @ rhot_yG.view(float).reshape((4, 34, 1)))[:, 0, 0]
    assert np.allclose(new_e12, ref_e12, atol=1e-13)

    ref_exx = np.einsum(
        'xGz, xGz, G -> x',
        rhot_yG.view(float).reshape((4, 17, 2)),
        rhot_yG.view(float).reshape((4, 17, 2)),
        v_G)
    new_exx = (rhot_yG.real**2 + rhot_yG.imag**2) @ v_G
    assert np.allclose(new_exx, ref_exx, atol=1e-13)

    # nschse distributed VRAM footprint shrinks with rank count
    dummy_calc = object.__new__(NonSelfConsistentHybridXCCalculator)
    dummy_calc.grid = UGDesc(cell=[10.0, 10.0, 10.0], size=(24, 24, 24),
                             dtype=complex)
    dummy_calc.nbzk = 16
    pw0 = PWDesc(ecut=300.0, cell=dummy_calc.grid.cell, dtype=complex)
    mock_ibzwfs = SimpleNamespace(
        highest_occupied_bands=lambda: np.array([20]),
        nspins=1,
        nbands=24,
        dtype=complex,
        _wfs_u=[SimpleNamespace(psit_nX=SimpleNamespace(desc=pw0))],
    )
    mock_setups = [
        SimpleNamespace(ni=8, Delta_iiL=np.zeros((8, 8, 9)))
        for _ in range(4)
    ]
    dummy_calc.comm = SimpleNamespace(rank=0, size=1)
    est_1 = dummy_calc._estimate_local_vram_bytes(mock_ibzwfs, mock_setups)
    dummy_calc.comm = SimpleNamespace(rank=0, size=4)
    est_4 = dummy_calc._estimate_local_vram_bytes(mock_ibzwfs, mock_setups)
    dummy_calc.comm = SimpleNamespace(rank=3, size=4)
    est_4_r3 = dummy_calc._estimate_local_vram_bytes(mock_ibzwfs, mock_setups)
    assert est_4 < est_1
    assert est_4 == est_4_r3


def test_w7_xc_scan_exactness_and_fallbacks():
    """Verify SCAN nspins=1 formula to <1e-11 vs LibXC and clean fallbacks."""
    assert is_gpu_scan_supported(XC('SCAN'), 1)
    assert is_gpu_scan_supported(XC('MGGA_X_SCAN+MGGA_C_SCAN'), 1)
    # Disabled for nspins=2, HSE06, other functionals, or FHC enabled
    assert not is_gpu_scan_supported(XC('SCAN'), 2)
    assert not is_gpu_scan_supported(XC('HSE06'), 1)
    assert not is_gpu_scan_supported(XC('PBE'), 1)
    assert not is_gpu_scan_supported(XC('LDA'), 1)
    assert not is_gpu_scan_supported(XC('MGGA_X_R2SCAN+MGGA_C_R2SCAN'), 1)
    xc_fhc = XC('SCAN')
    xc_fhc.kernel.disable_fhc = False
    assert not is_gpu_scan_supported(xc_fhc, 1)

    rng = np.random.default_rng(2026)
    N = 1000
    n = np.concatenate([
        [0.0, 1e-12, 1e-10, 1e-6, 1.0, 1e3],
        np.exp(rng.uniform(-18, 8, N - 6)),
    ])
    sig = np.concatenate([
        [0.0, 0.0, 1e-30, 0.0, 1e-12, 1e8],
        np.exp(rng.uniform(-24, 10, N - 6)),
    ])
    tau = np.concatenate([
        [0.0, 1e-25, 1e-21, 1e-12, 0.5, 1e6],
        np.exp(rng.uniform(-18, 8, N - 6)),
    ])
    # Exact alpha = 0 (Weizsacker) and alpha = 1 (UEG) transition points
    rho1 = 1.5
    sig1 = 2.0
    tauw1 = sig1 / (8.0 * rho1)
    tauu1 = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0) * rho1 ** (5.0 / 3.0)
    n = np.concatenate([n, [rho1, rho1]])
    sig = np.concatenate([sig, [sig1, sig1]])
    tau = np.concatenate([tau, [tauw1, tauw1 + tauu1]])

    libxc_scan = XC('SCAN').kernel
    e_lib = np.zeros_like(n)
    vr_lib = np.zeros((1, len(n)), dtype=np.float64)
    vs_lib = np.zeros((1, len(n)), dtype=np.float64)
    vt_lib = np.zeros((1, len(n)), dtype=np.float64)
    libxc_scan.calculate(
        e_lib, n[None], vr_lib, sig[None], vs_lib, tau[None], vt_lib)

    e_ref, vr_ref, vs_ref, vt_ref = _scan_nspins1_reference(n, sig, tau)

    assert np.allclose(e_ref, e_lib, rtol=1e-11, atol=1e-12)
    assert np.allclose(vr_ref, vr_lib[0], rtol=1e-11, atol=1e-12)
    assert np.allclose(vs_ref, vs_lib[0], rtol=1e-11, atol=1e-12)
    assert np.allclose(vt_ref, vt_lib[0], rtol=1e-11, atol=1e-12)

    # Check RawKernel dispatcher contract & layout guards without CUDA
    assert 'gpaw_xc_scan_nspins1_f64' in _SCAN_NSPINS1_CUDA_SRC
    launched = []

    class _FakeKernel:
        def __call__(self, grid, block, args):
            launched.append((grid, block, args))

    class _FakeXP:
        @staticmethod
        def RawKernel(src, name):
            assert name == 'gpaw_xc_scan_nspins1_f64'
            return _FakeKernel()

    ng = 16
    e_a = np.empty(ng)
    n_a = np.ones((1, ng))
    vr_a = np.zeros((1, ng))
    s_a = np.ones((1, ng))
    vs_a = np.zeros((1, ng))
    t_a = np.ones((1, ng))
    vt_a = np.zeros((1, ng))

    assert evaluate_scan_nspins1_gpu(
        e_a, n_a, vr_a, s_a, vs_a, t_a, vt_a, _FakeXP)
    assert len(launched) == 1
    assert launched[0][2][-1] == np.int64(ng)

    # Wrong shape or dtype cleanly returns False for LibXC fallback
    assert not evaluate_scan_nspins1_gpu(
        e_a, np.ones((2, ng)), vr_a, s_a, vs_a, t_a, vt_a, _FakeXP)
    assert not evaluate_scan_nspins1_gpu(
        e_a.astype(np.float32), n_a, vr_a, s_a, vs_a, t_a, vt_a, _FakeXP)

    # 4D regular-grid shape (1, nx, ny, nz) must also match & dispatch
    nx, ny, nz = 2, 3, 4
    n4 = nx * ny * nz
    e_4 = np.empty((nx, ny, nz))
    n_4 = np.ones((1, nx, ny, nz))
    vr_4 = np.zeros((1, nx, ny, nz))
    s_4 = np.ones((1, nx, ny, nz))
    vs_4 = np.zeros((1, nx, ny, nz))
    t_4 = np.ones((1, nx, ny, nz))
    vt_4 = np.zeros((1, nx, ny, nz))
    launched.clear()
    assert evaluate_scan_nspins1_gpu(
        e_4, n_4, vr_4, s_4, vs_4, t_4, vt_4, _FakeXP)
    assert len(launched) == 1
    assert launched[0][2][-1] == np.int64(n4)

    # Verify LibXC._fhc_disabled gates is_gpu_scan_supported
    scan_xc = XC('SCAN')
    if getattr(scan_xc.kernel, '_fhc_disabled', False):
        assert is_gpu_scan_supported(scan_xc, 1)
    scan_xc.kernel._fhc_disabled = False
    assert not is_gpu_scan_supported(scan_xc, 1)


def test_w7_pw_hybrid_scf_smoke_parity():
    """Verify PW HSE06 tiny SCF runs cleanly with matmul + Q1 cache."""
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[4.5, 4.5, 5.2], pbc=True)
    calc = GPAW(mode=PW(220), xc='HSE06', kpts=(1, 1, 1),
                convergence={'density': 1e-5}, txt=None)
    atoms.calc = calc
    e_h2 = atoms.get_potential_energy()
    assert np.isfinite(e_h2)


def test_w7_gpu_fd_complex_asymmetric_skip_only_and_scan_4d(mpi):
    """Real-CUDA check: asymmetric complex FD+vt (SKIP/ONLY) & 4D GPU SCAN."""
    if cupy_is_fake or not _HAS_GPU_XP:
        pytest.skip('Requires real CuPy CUDA runtime')
    xp = _GPU_XP
    # Asymmetric grid & domain decomposition triggers SKIP/ONLY halos when
    # running on MPI>1, plus single-rank verification on asymmetric bounds
    grid = UGDesc(
        cell=[5.0, 5.5, 6.0], size=(9, 11, 13),
        kpt=[0.1, -0.2, 0.3], dtype=complex, comm=mpi.comm)
    rng = np.random.default_rng(770 + mpi.comm.rank)
    psit_cpu = grid.empty(4, xp=np)
    psit_cpu.data[:] = (rng.normal(size=psit_cpu.data.shape)
                        + 1j * rng.normal(size=psit_cpu.data.shape))
    vt_cpu = UGDesc(
        cell=[5.0, 5.5, 6.0], size=(9, 11, 13),
        dtype=float, comm=mpi.comm).empty(xp=np)
    vt_cpu.data[:] = rng.normal(size=vt_cpu.data.shape)
    out_cpu = grid.empty(4, xp=np)
    ham_cpu = FDHamiltonian(grid, kin_stencil=3, xp=np)
    ham_cpu.apply_local_potential(vt_cpu, psit_cpu, out_cpu)

    psit_gpu = psit_cpu.to_xp(xp)
    vt_gpu = vt_cpu.to_xp(xp)
    out_gpu = grid.empty(4, xp=xp)
    ham_gpu = FDHamiltonian(grid, kin_stencil=3, xp=xp)
    ham_gpu.apply_local_potential(vt_gpu, psit_gpu, out_gpu)
    np.testing.assert_allclose(as_np(out_gpu.data), out_cpu.data, atol=1e-11)

    # Regular 4D grid SCAN kernel parity on real GPU
    scan_xc = XC('SCAN')
    if is_gpu_scan_supported(scan_xc, 1):
        nx, ny, nz = 3, 4, 5
        n_4 = xp.asarray(rng.uniform(0.05, 1.5, size=(1, nx, ny, nz)))
        s_4 = xp.asarray(rng.uniform(0.01, 0.8, size=(1, nx, ny, nz)))
        t_4 = xp.asarray(rng.uniform(0.1, 2.0, size=(1, nx, ny, nz)))
        e_g = xp.zeros((nx, ny, nz), dtype=np.float64)
        dn_g = xp.zeros_like(n_4)
        ds_g = xp.zeros_like(s_4)
        dt_g = xp.zeros_like(t_4)
        ok = evaluate_scan_nspins1_gpu(
            e_g, n_4, dn_g, s_4, ds_g, t_4, dt_g, xp)
        assert ok
        e_ref = np.zeros((nx, ny, nz), dtype=np.float64)
        dn_ref = np.zeros((1, nx, ny, nz), dtype=np.float64)
        ds_ref = np.zeros((1, nx, ny, nz), dtype=np.float64)
        dt_ref = np.zeros((1, nx, ny, nz), dtype=np.float64)
        scan_xc.kernel.calculate(
            e_ref, as_np(n_4), dn_ref, as_np(s_4), ds_ref, as_np(t_4), dt_ref)
        np.testing.assert_allclose(as_np(e_g), e_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(as_np(dn_g), dn_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(as_np(ds_g), ds_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(as_np(dt_g), dt_ref, rtol=1e-11, atol=1e-12)
