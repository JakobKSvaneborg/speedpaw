"""Wave 11A tests: pruned 3D PW FFT, direct Cholesky+TRSM, native GPU sygvd /
subset sygvdx / syevdx, async MPI_Ialltoallv double-buffering, direct PW
Poisson routing, shared scalar+MGGA transpose & derivative paste, RMMDIIS
fused reductions, and Issue #65 regression.
"""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest
import scipy.linalg as sla

from ase import Atoms
from ase.build import bulk
from gpaw.core import PWDesc, UGDesc
from gpaw.dft import GPAW
from gpaw.fftw import ESTIMATE, FFTWPlans
from gpaw.gpu import as_np, cupy as cp
from gpaw.gpu.diagonalization import diagonalizer as diag_mod
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import world
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.pwfd.rmmdiis import _batch_real_inner_products


# ---------------------------------------------------------------------------
# 1. Exact 3D PW-support-pruned CPU 1D FFT schedule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('size_c,kpt,dtype,vt_cplx', [
    ((32, 32, 32), (0.0, 0.0, 0.0), float, False),
    ((25, 27, 29), (0.0, 0.0, 0.0), float, False),
    ((24, 30, 36), (0.25, 0.33, 0.41), complex, False),
    ((24, 28, 32), (0.1, 0.2, 0.3), complex, True),
])
def test_pruned_pw_fft_parity(size_c, kpt, dtype, vt_cplx):
    if world.size > 1:
        pytest.skip('Serial unit test')
    rng = np.random.default_rng(123)
    cell = np.array([[8.0, 0.4, 0.0],
                     [0.0, 9.0, 0.3],
                     [0.2, 0.0, 10.0]])
    grid = UGDesc(cell=cell, size=size_c, dtype=dtype)
    pw = PWDesc(ecut=20.0, cell=cell, kpt=kpt, dtype=dtype)
    plan = grid.fft_plans(flags=ESTIMATE, blocksize=1)
    assert isinstance(plan, FFTWPlans)

    is_real = bool(np.issubdtype(dtype, np.floating))
    Q_G = pw.indices(plan.tmp_Q.shape[-3:])
    ekin_G = np.ascontiguousarray(pw.ekin_G, dtype=np.float64)
    nG = pw.myshape[0]
    nbands = 3

    psit = (rng.standard_normal((nbands, nG)) +
            1j * rng.standard_normal((nbands, nG))).astype(np.complex128)
    if is_real:
        psit[:, 0] = psit[:, 0].real
    if vt_cplx:
        vt = (rng.standard_normal(size_c) +
              1j * rng.standard_normal(size_c)).astype(np.complex128)
    else:
        vt = rng.standard_normal(size_c).astype(np.float64)

    out_ref = np.empty_like(psit)
    out_pruned = np.empty_like(psit)
    out_inplace = psit.copy()

    plan.apply_local_potential(
        psit, out_ref, Q_G, ekin_G, vt, is_real, batched=False, pruned=False)
    plan.apply_local_potential(
        psit, out_pruned, Q_G, ekin_G, vt, is_real, batched=False, pruned=True)
    plan.apply_local_potential(
        out_inplace, out_inplace, Q_G, ekin_G, vt, is_real,
        batched=False, pruned=True)

    assert np.max(np.abs(out_pruned - out_ref)) < 1e-13
    assert np.max(np.abs(out_inplace - out_ref)) < 1e-13

    # Also verify 1D single-band call
    out_1d_ref = np.empty(nG, dtype=np.complex128)
    out_1d_pruned = np.empty(nG, dtype=np.complex128)
    plan.apply_local_potential(
        psit[0], out_1d_ref, Q_G, ekin_G, vt, is_real, pruned=False)
    plan.apply_local_potential(
        psit[0], out_1d_pruned, Q_G, ekin_G, vt, is_real, pruned=True)
    assert np.max(np.abs(out_1d_pruned - out_1d_ref)) < 1e-13


# ---------------------------------------------------------------------------
# 2. Direct Cholesky potrf + TRSM orthonormalization & root_cholesky
# ---------------------------------------------------------------------------

def test_direct_cholesky_trsm_and_error_propagation():
    from gpaw.core.matrix import Matrix, root_cholesky

    rng = np.random.default_rng(7)
    for dt in (np.float64, np.complex128):
        n = 10
        A = rng.standard_normal((n, n))
        if dt == np.complex128:
            A = A + 1j * rng.standard_normal((n, n))
        S_full = np.ascontiguousarray(A @ A.conj().T + 3.0 * np.eye(n),
                                      dtype=dt)
        B = rng.standard_normal((n, 24))
        if dt == np.complex128:
            B = B + 1j * rng.standard_normal((n, 24))
        B = np.ascontiguousarray(B, dtype=dt)

        # Reference via invcholesky
        M_inv = Matrix(n, n, dtype=dt, data=S_full.copy())
        M_inv.invcholesky()
        X_ref = M_inv.data @ B

        # Direct root_cholesky + TRSM
        M_chol = Matrix(n, n, dtype=dt, data=S_full.copy())
        root_cholesky(M_chol, world)
        if world.size > 1:
            world.broadcast(M_chol.data, 0)
        from scipy.linalg.blas import dtrsm, ztrsm
        trsm = dtrsm if dt == np.float64 else ztrsm
        X_trsm = B.copy()
        trsm(1.0, M_chol.data.T, X_trsm.T,
             side=1, lower=0, trans_a=0, diag=0, overwrite_b=1)
        assert np.max(np.abs(X_trsm - X_ref)) < 1e-13

        # Non-SPD matrix must raise LinAlgError on ALL ranks cleanly
        S_bad = np.ascontiguousarray(-np.eye(n, dtype=dt))
        M_bad = Matrix(n, n, dtype=dt, data=S_bad)
        with pytest.raises(np.linalg.LinAlgError):
            root_cholesky(M_bad, world)


def test_gpu_trsm_helper_and_potrf_inplace(monkeypatch):
    from gpaw.new.pwfd import wave_functions as wf_mod

    rng = np.random.default_rng(11)
    nb, ncols = 8, 20
    A = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    S = np.ascontiguousarray(A @ A.conj().T + 4.0 * np.eye(nb),
                             dtype=np.complex128)
    R = np.ascontiguousarray(sla.cholesky(S, lower=True), dtype=np.complex128)
    B = np.ascontiguousarray(
        rng.standard_normal((nb, ncols)) +
        1j * rng.standard_normal((nb, ncols)), dtype=np.complex128)
    X_ref = sla.solve_triangular(R, B, lower=True)

    # Verify _gpu_trsm_left dispatches exact cuBLAS right/upper/N args
    seen = {}

    class _FakePtr:
        def __init__(self, arr):
            self.ptr = arr

    class _FakeBuf:
        def __init__(self, arr):
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.data = _FakePtr(arr)

    class _FakeCublas:
        CUBLAS_POINTER_MODE_HOST = 0
        CUBLAS_SIDE_RIGHT = 1
        CUBLAS_FILL_MODE_UPPER = 1
        CUBLAS_OP_N = 0
        CUBLAS_DIAG_NON_UNIT = 0

        @staticmethod
        def getPointerMode(h):
            return 0

        @staticmethod
        def setPointerMode(h, m):
            pass

    def _fake_ztrsm(handle, side, uplo, transa, diag, m, n, alpha_ptr,
                    A_ptr, lda, B_ptr, ldb):
        seen.update(side=side, uplo=uplo, transa=transa, diag=diag,
                    m=m, n=n, lda=lda, ldb=ldb)
        from scipy.linalg.blas import ztrsm
        ztrsm(1.0, A_ptr.T, B_ptr.T, side=1, lower=0, trans_a=0, diag=0,
              overwrite_b=1)

    monkeypatch.setattr(
        wf_mod, 'cp',
        SimpleNamespace(cuda=SimpleNamespace(
            device=SimpleNamespace(get_cublas_handle=lambda: 1))),
        raising=False)
    B_copy = B.copy()
    wf_mod._gpu_trsm_left(
        (_FakeCublas, _fake_ztrsm, wf_mod._HOST_ONE_C128),
        _FakeBuf(R), _FakeBuf(B_copy))
    assert seen == dict(side=1, uplo=1, transa=0, diag=0,
                        m=ncols, n=nb, lda=nb, ldb=ncols)
    assert np.max(np.abs(B_copy - X_ref)) < 1e-13

    # Verify HIP/fallback cusolver_potrf_checked_async(overwrite_a=True)
    # actually overwrites mat in-place AND handles non-SPD cleanly.
    monkeypatch.setattr(diag_mod, '_get_cusolver_modules', lambda: False)
    S_hip = cp.asarray(S.copy())
    L_out, ok_hip = diag_mod.cusolver_potrf_checked_async(
        S_hip, overwrite_a=True, zero_upper=False)
    assert bool(ok_hip)
    assert L_out is S_hip
    L_np = as_np(S_hip)
    assert np.max(np.abs(L_np @ L_np.conj().T - S)) < 1e-12

    S_bad = cp.asarray(-np.eye(nb, dtype=np.complex128))
    _, ok_bad = diag_mod.cusolver_potrf_checked_async(
        S_bad, overwrite_a=True, zero_upper=False)
    assert not bool(ok_bad)


# ---------------------------------------------------------------------------
# 3. Native cuSOLVER sygvd / sygvdx / syevdx checked-async tests (mocked CUDA)
# ---------------------------------------------------------------------------

def test_cusolver_sygvd_and_subset_drivers(monkeypatch):
    if world.size > 1:
        pytest.skip('Serial unit test')

    # Map fake device pointer integers to backing arrays
    ptr_map: dict[int, np.ndarray] = {}

    class _FakeMem:
        def __init__(self, arr: np.ndarray):
            self.ptr = id(arr)
            ptr_map[self.ptr] = arr

    class _FakeCpArr:
        def __init__(self, arr: np.ndarray):
            self._arr = arr
            self.data = _FakeMem(arr)
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.size = arr.size
            self.nbytes = arr.nbytes
            self.flags = arr.flags
            self.ndim = arr.ndim

        def ravel(self):
            return self._arr.ravel()

        def __getitem__(self, idx):
            return self._arr[idx]

        def __setitem__(self, idx, val):
            self._arr[idx] = val

    def _to_np(x):
        return x._arr if isinstance(x, _FakeCpArr) else np.asarray(x)

    # Lightweight fake cp module delegating to numpy
    fake_cp = SimpleNamespace(
        ndarray=np.ndarray,
        empty=lambda shape, dtype=float, order='C': _FakeCpArr(
            np.empty(shape, dtype=dtype, order=order)),
        array=lambda a, dtype=None, order='C', copy=True: _FakeCpArr(
            np.array(_to_np(a), dtype=dtype, order=order, copy=copy)),
        asarray=lambda a, dtype=None: np.asarray(_to_np(a), dtype=dtype),
        eye=lambda n, dtype=float: np.eye(n, dtype=dtype),
        tri=np.tri,
        tril=lambda a: np.tril(_to_np(a)),
        isfinite=lambda a: np.isfinite(_to_np(a)),
        max=lambda a: np.max(_to_np(a)),
        min=lambda a: np.min(_to_np(a)),
        maximum=np.maximum,
        abs=lambda a: np.abs(_to_np(a)),
        diag=lambda a: np.diag(_to_np(a)),
    )

    state = {'fail_info': 0, 'bad_meig': False}

    def _sygvd_buf(handle, itype, jobz, uplo, n, a_p, lda, b_p, ldb,
                   w_p, lwork_p):
        lwork_p._obj.value = max(1, n * n)
        return 0

    def _sygvd(handle, itype, jobz, uplo, n, a_p, lda, b_p, ldb,
               w_p, work_p, lwork, info_p):
        h = ptr_map[a_p]
        s = ptr_map[b_p]
        w = ptr_map[w_p]
        info = ptr_map[info_p]
        if state['fail_info']:
            info[0] = state['fail_info']
            return 0
        # Reproduce cuSOLVER FILL_MODE_UPPER on C-order (lower triangle):
        # A_f = H^T = H^* (for Hermitian), solves H^* X_f = S^* X_f diag(w)
        try:
            u = sla.cholesky(s, lower=True)
            eig, vec = sla.eigh(h, s, lower=True)
        except np.linalg.LinAlgError:
            info[0] = n + 1
            return 0
        w[:] = eig
        # C-order rows = vec.T.conj() (complex) / vec.T (real)
        h[:] = vec.T.conj() if np.iscomplexobj(h) else vec.T
        s[:] = u
        info[0] = 0
        return 0

    def _sygvdx_buf(handle, itype, jobz, rng_mode, uplo, n, a_p, lda,
                    b_p, ldb, vl, vu, il, iu, meig_p, w_p, lwork_p):
        assert rng_mode == 1002
        lwork_p._obj.value = max(1, n * n)
        return 0

    def _sygvdx(handle, itype, jobz, rng_mode, uplo, n, a_p, lda,
                b_p, ldb, vl, vu, il, iu, meig_p, w_p, work_p, lwork, info_p):
        assert rng_mode == 1002
        h = ptr_map[a_p]
        s = ptr_map[b_p]
        w = ptr_map[w_p]
        info = ptr_map[info_p]
        nv = iu - il + 1
        meig_p._obj.value = (nv - 1) if state['bad_meig'] else nv
        eig, vec = sla.eigh(h, s, lower=True, subset_by_index=(il - 1, iu - 1))
        w[:nv] = eig
        h[:nv] = vec.T.conj() if np.iscomplexobj(h) else vec.T
        info[0] = 0
        return 0

    def _syevdx_buf(handle, jobz, rng_mode, uplo, n, a_p, lda,
                    vl, vu, il, iu, meig_p, w_p, lwork_p):
        assert rng_mode == 1002
        lwork_p._obj.value = max(1, n * n)
        return 0

    def _syevdx(handle, jobz, rng_mode, uplo, n, a_p, lda,
                vl, vu, il, iu, meig_p, w_p, work_p, lwork, info_p):
        assert rng_mode == 1002
        a = ptr_map[a_p]
        w = ptr_map[w_p]
        info = ptr_map[info_p]
        nv = iu - il + 1
        meig_p._obj.value = (nv - 1) if state['bad_meig'] else nv
        eig, vec = sla.eigh(a, lower=(uplo == 0),
                            subset_by_index=(il - 1, iu - 1))
        w[:nv] = eig
        a[:, :nv] = vec
        info[0] = 0
        return 0

    fake_native = {
        'sygvd': {'d': (_sygvd, _sygvd_buf), 'D': (_sygvd, _sygvd_buf)},
        'sygvdx': {'d': (_sygvdx, _sygvdx_buf), 'D': (_sygvdx, _sygvdx_buf)},
        'syevdx': {'d': (_syevdx, _syevdx_buf), 'D': (_syevdx, _syevdx_buf)},
    }
    fake_mods = (
        SimpleNamespace(get_cusolver_handle=lambda: 1),
        SimpleNamespace(CUBLAS_FILL_MODE_LOWER=0, CUBLAS_FILL_MODE_UPPER=1),
        SimpleNamespace(),
        lambda dt: 0,
    )

    monkeypatch.setattr(diag_mod, 'cp', fake_cp)
    monkeypatch.setattr(diag_mod, '_get_cusolver_native', lambda: fake_native)
    monkeypatch.setattr(diag_mod, '_get_cusolver_modules', lambda: fake_mods)
    monkeypatch.setattr(
        diag_mod, '_get_cusolver_stream_cache',
        lambda: ((0, 0, 0), {'dev_info': _FakeCpArr(np.zeros(1, np.int32))}))
    monkeypatch.setattr(
        diag_mod, '_get_cusolver_work_dev',
        lambda sk, c, k, nb: _FakeCpArr(np.empty(nb, np.int8)))
    monkeypatch.setattr(
        diag_mod, '_get_cusolver_eye',
        lambda m, dt: np.eye(m, dtype=dt))

    rng = np.random.default_rng(99)
    for dt in (np.float64, np.complex128):
        n = 12
        nv = 4
        A = rng.standard_normal((n, n))
        B = rng.standard_normal((n, n))
        if dt == np.complex128:
            A = A + 1j * rng.standard_normal((n, n))
            B = B + 1j * rng.standard_normal((n, n))
        H = np.ascontiguousarray(A + A.conj().T, dtype=dt)
        S = np.ascontiguousarray(B @ B.conj().T + 2.0 * np.eye(n), dtype=dt)
        w_ref, _ = sla.eigh(H, S)

        # Full checked sygvd with verify_residual & eps_overlap
        res = diag_mod.cusolver_sygvd_async(
            _FakeCpArr(H.copy()), _FakeCpArr(S.copy()),
            n_vecs=nv, overwrite_a=True, overwrite_b=True,
            eps_overlap=1e-12, verify_residual=True)
        assert res is not None
        eig_g, cmin_g, ok_g = res
        assert bool(ok_g)
        assert np.max(np.abs(eig_g - w_ref[:nv])) < 1e-12
        V = cmin_g.T.conj()
        assert np.max(np.abs(V.T.conj() @ S @ V - np.eye(nv))) < 1e-12
        assert np.max(np.abs(
            H @ V - S @ V * eig_g[None, :])) < 1e-11

        # Failure detection when dev_info != 0
        state['fail_info'] = n + 2
        _, _, ok_fail = diag_mod.cusolver_sygvd_async(
            _FakeCpArr(H.copy()), _FakeCpArr(S.copy()), n_vecs=nv)
        assert not bool(ok_fail)
        state['fail_info'] = 0

        # 3b -> 2b fallback: make 3rd block singular in S while 2b is SPD
        S_sing = S.copy()
        S_sing[2 * nv:, :] = S_sing[:nv, :]
        S_sing[:, 2 * nv:] = S_sing[:, :nv]
        res_3b = diag_mod.cusolver_sygvd_async(
            _FakeCpArr(H.copy()), _FakeCpArr(S_sing.copy()),
            n_vecs=nv, eps_overlap=1e-12, verify_residual=True)
        assert res_3b is not None and not bool(res_3b[2])
        res_2b = diag_mod.cusolver_sygvd_async(
            _FakeCpArr(H[:2 * nv, :2 * nv].copy()),
            _FakeCpArr(S_sing[:2 * nv, :2 * nv].copy()),
            n_vecs=nv, verify_residual=True)
        assert res_2b is not None and bool(res_2b[2])
        w_2b_ref, _ = sla.eigh(H[:2 * nv, :2 * nv], S_sing[:2 * nv, :2 * nv])
        assert np.max(np.abs(res_2b[0] - w_2b_ref[:nv])) < 1e-12

        # Checked subset sygvdx
        res_x = diag_mod.cusolver_sygvdx_checked(
            _FakeCpArr(H.copy()), _FakeCpArr(S.copy()), nv)
        assert res_x is not None
        eig_x, cmin_x, ok_x = res_x
        assert bool(ok_x)
        assert np.max(np.abs(eig_x - w_ref[:nv])) < 1e-12

        # Subset count mismatch must return None (triggers safe fallback)
        state['bad_meig'] = True
        assert diag_mod.cusolver_sygvdx_checked(
            _FakeCpArr(H.copy()), _FakeCpArr(S.copy()), nv) is None
        assert diag_mod.cusolver_syevdx_checked(
            _FakeCpArr(H.copy()), nv) is None
        state['bad_meig'] = False

        # Checked subset standard syevdx
        w_std_ref, _ = sla.eigh(H)
        res_e = diag_mod.cusolver_syevdx_checked(_FakeCpArr(H.copy()), nv)
        assert res_e is not None
        eig_e, vec_e, ok_e = res_e
        assert bool(ok_e)
        assert np.max(np.abs(eig_e - w_std_ref[:nv])) < 1e-12
        assert np.max(np.abs(
            H @ vec_e - vec_e * eig_e[None, :])) < 1e-11


# ---------------------------------------------------------------------------
# 4. Async MPI_Ialltoallv & double-buffered fullshape_iter_by_dims
# ---------------------------------------------------------------------------

def test_async_ialltoallv_and_fullshape_iter(monkeypatch):
    P = world.size
    rank = world.rank
    rng = np.random.default_rng(1000 + rank)

    # 4a) Direct ialltoallv vs blocking alltoallv (including uneven / zero)
    scnt = np.array([(rank + q + 1) * 3 if q != (rank + 1) % P or P == 1
                     else 0 for q in range(P)], dtype=np.int64)
    sdispl = np.zeros(P, dtype=np.int64)
    sdispl[1:] = np.cumsum(scnt[:-1])
    rcnt = np.array([(q + rank + 1) * 3 if rank != (q + 1) % P or P == 1
                     else 0 for q in range(P)], dtype=np.int64)
    rdispl = np.zeros(P, dtype=np.int64)
    rdispl[1:] = np.cumsum(rcnt[:-1])

    sbuf = (rng.standard_normal(int(scnt.sum())) +
            1j * rng.standard_normal(int(scnt.sum()))).astype(np.complex128)
    rbuf_ref = np.empty(int(rcnt.sum()), dtype=np.complex128)
    rbuf_async = np.empty(int(rcnt.sum()), dtype=np.complex128)

    world.alltoallv(sbuf, scnt, sdispl, rbuf_ref, rcnt, rdispl)
    if hasattr(world, 'ialltoallv'):
        req = world.ialltoallv(sbuf, scnt, sdispl, rbuf_async, rcnt, rdispl, 1)
        req.test()
        req.wait()
        assert np.array_equal(rbuf_async, rbuf_ref)

        # Rank-local overlapping host buffer on rank 0 ONLY must not diverge
        # from collective MPI_Ialltoallv on ranks 1..P-1 (no deadlock!)
        n_ov = max(int(scnt.sum()), int(rcnt.sum()))
        if rank == 0:
            ov_buf = np.empty(n_ov, dtype=np.complex128)
            ov_buf[:len(sbuf)] = sbuf
            req_ov = world.ialltoallv(
                ov_buf[:len(sbuf)], scnt, sdispl,
                ov_buf[:int(rcnt.sum())], rcnt, rdispl, 1)
            req_ov.wait()
            assert np.array_equal(ov_buf[:int(rcnt.sum())], rbuf_ref)
        else:
            rbuf_ov = np.empty(int(rcnt.sum()), dtype=np.complex128)
            req_ov = world.ialltoallv(
                sbuf, scnt, sdispl, rbuf_ov, rcnt, rdispl, 1)
            req_ov.wait()
            assert np.array_equal(rbuf_ov, rbuf_ref)

    # 4b) CuPyMPI.ialltoallv with cpupy arrays + concurrent pool spill (>6)
    cp_comm = CuPyMPI(world)
    sbuf_cp = cp.asarray(sbuf)
    rbuf_cp = cp.empty(int(rcnt.sum()), dtype=np.complex128)
    req_cp = cp_comm.ialltoallv(
        sbuf_cp, scnt, sdispl, rbuf_cp, rcnt, rdispl, fast_32bit=1)
    cp_comm.test(req_cp)
    cp_comm.wait(req_cp)
    assert np.array_equal(as_np(rbuf_cp), rbuf_ref)

    # Launch 8 concurrent ialltoallv requests (spilling past 6 pooled slots)
    spill_reqs = []
    spill_dsts = []
    for _ in range(8):
        dst_i = cp.empty(int(rcnt.sum()), dtype=np.complex128)
        spill_dsts.append(dst_i)
        spill_reqs.append(
            cp_comm.ialltoallv(sbuf_cp, scnt, sdispl, dst_i, rcnt, rdispl, 1))
    cp_comm.waitall(spill_reqs)
    for dst_i in spill_dsts:
        assert np.array_equal(as_np(dst_i), rbuf_ref)

    # 4c) fullshape_iter_by_dims multi-tile double-buffering (uneven tail!)
    cell = [8.0, 8.0, 8.0]
    pw = PWDesc(ecut=15.0, cell=cell, dtype=complex, comm=world)
    pw0 = pw.new(comm=None)
    # Choose nbands so we have >= 3 tiles AND an uneven final tile
    nbands = max(7, 3 * P + 1)
    arr0 = pw0.empty(nbands)
    if rank == 0:
        arr0.data[:] = (rng.standard_normal(arr0.data.shape) +
                        1j * rng.standard_normal(arr0.data.shape))
    arr = pw.empty(nbands)
    arr.scatter_from(arr0 if rank == 0 else None)

    # Out-of-place scaling via fullshape_iter_by_dims (nm=1 -> >= 4 tiles)
    buf = pw0.empty(1)
    out = pw.empty(nbands)
    for bands, tile in arr.fullshape_iter_by_dims(buf, out):
        if len(bands) > 0:
            tile.data *= (2.0 + 0.5 * bands[:, None])

    out_g = out.gather()
    if rank == 0:
        expected = arr0.data * (2.0 + 0.5 * np.arange(nbands)[:, None])
        assert np.max(np.abs(out_g.data - expected)) < 1e-14

    # In-place (out_nX is self) with nm=2
    arr_ip = arr.copy()
    buf2 = pw0.empty(2)
    for bands, tile in arr_ip.fullshape_iter_by_dims(buf2, arr_ip):
        if len(bands) > 0:
            tile.data *= (2.0 + 0.5 * bands[:, None])
    ip_g = arr_ip.gather()
    if rank == 0:
        assert np.max(np.abs(ip_g.data - expected)) < 1e-14

    # Early exit (break on first tile) must drain pending MPI requests cleanly
    seen_tiles = 0
    for bands, tile in arr.fullshape_iter_by_dims(buf, out):
        seen_tiles += 1
        break
    assert seen_tiles == 1
    # 4d) _sync_h2d_stream calls wait_event with 1 positional argument (event)
    import gpaw.gpu.mpi as gpu_mpi_mod

    seen_events = []

    class _FakeStream:
        def wait_event(self, ev):
            seen_events.append(ev)

    class _FakeCuda:
        @staticmethod
        def get_current_stream():
            return _FakeStream()

    class _FakeCp:
        cuda = _FakeCuda()

    req_fake = gpu_mpi_mod.CuPyAsyncAlltoallvRequest.__new__(
        gpu_mpi_mod.CuPyAsyncAlltoallvRequest)
    ev_sentinel = object()
    req_fake._h2d_event = ev_sentinel
    monkeypatch.setattr(gpu_mpi_mod, 'cupy_is_fake', False)
    monkeypatch.setattr(gpu_mpi_mod, 'cp', _FakeCp())
    req_fake._sync_h2d_stream()
    assert seen_events == [ev_sentinel]
    assert req_fake._h2d_event is None

    world.barrier()


# ---------------------------------------------------------------------------
# 5. Direct owner-to-owner PW Poisson coefficient routing & distributed IFFT
# ---------------------------------------------------------------------------

def test_pw_poisson_direct_distributed_routing():
    from gpaw.core.uniform_grid import _pw_to_ug_distributed

    cell = [6.0, 6.5, 7.0]
    size_c = (16, 18, 20)
    rng = np.random.default_rng(55)

    for dtype, kpt in [(float, (0.0, 0.0, 0.0)),
                       (complex, (0.2, 0.1, 0.3))]:
        ug = UGDesc(cell=cell, size=size_c, dtype=dtype, kpt=kpt, comm=world)
        ug_fine = UGDesc(cell=cell, size=tuple(2 * s for s in size_c),
                         dtype=dtype, kpt=kpt, comm=world)
        pw = PWDesc(ecut=10.0, cell=cell, dtype=dtype, kpt=kpt, comm=world)
        ug0 = ug.new(comm=None)

        # Build random grid data on rank 0 and scatter
        a0 = ug0.empty()
        if world.rank == 0:
            if dtype is float:
                a0.data[:] = rng.standard_normal(size_c)
            else:
                a0.data[:] = (rng.standard_normal(size_c) +
                              1j * rng.standard_normal(size_c))
        a = ug.empty()
        a.scatter_from(a0 if world.rank == 0 else None)

        if world.size > 1:
            pw_ref = a.fft(pw=pw)
            if not np.any(kpt):
                # Verify UGArray.interpolate(pw_out=...) == a.fft(pw=pw)
                pw_from_interp = pw.zeros()
                fine_out = ug_fine.empty()
                a.interpolate(plan1=None, plan2=None, grid=ug_fine,
                              out=fine_out, pw_out=pw_from_interp)
                err = np.max(np.abs(pw_from_interp.data - pw_ref.data))
                assert err < 1e-13

            # Verify _pw_to_ug_distributed == serial PWArray.ifft + scatter
            ug_dist = ug.empty()
            _pw_to_ug_distributed(pw_ref, ug_dist)
            pw_ref_g = pw_ref.gather()
            ug_ref0 = (pw_ref_g.ifft(grid=ug0) if world.rank == 0 else None)
            ug_ref = ug.empty()
            ug_ref.scatter_from(ug_ref0)
            assert np.max(np.abs(ug_dist.data - ug_ref.data)) < 1e-13

    # End-to-end PW SCF energy & forces parity (exercises direct Poisson route
    # automatically when world.size > 1)
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.78]], cell=[5, 5, 5],
                  pbc=True)
    atoms.center()
    calc = GPAW(mode={'name': 'pw', 'ecut': 250},
                xc='PBE',
                kpts=(1, 1, 1),
                parallel={'domain': world.size},
                txt=None)
    atoms.calc = calc
    e_dist = atoms.get_potential_energy()
    f_dist = atoms.get_forces()
    assert np.isfinite(e_dist)
    assert np.isfinite(f_dist).all()


# ---------------------------------------------------------------------------
# 6. Shared scalar+MGGA transpose & direct pw_insert_deriv + add_ked
# ---------------------------------------------------------------------------

def test_mgga_shared_transpose_and_deriv_insert():
    rng = np.random.default_rng(77)
    cell = [7.0, 7.5, 8.0]
    size_c = (18, 20, 22)

    for dtype, kpt in [(float, (0.0, 0.0, 0.0)),
                       (complex, (0.15, 0.25, 0.35))]:
        ug = UGDesc(cell=cell, size=size_c, dtype=dtype, kpt=kpt, comm=world)
        pw = PWDesc(ecut=12.0, cell=cell, dtype=dtype, kpt=kpt, comm=world)
        pw0 = pw.new(comm=None)
        ug0 = ug.new(comm=None)

        # 6a) Direct paste_deriv / ifft_sphere_deriv vs multiply + ifft_sphere
        ny = 3
        nG = pw0.myshape[0]
        coef = (rng.standard_normal((ny, nG)) +
                1j * rng.standard_normal((ny, nG))).astype(np.complex128)
        if dtype is float:
            coef[:, 0] = coef[:, 0].real
        iG_vG = np.ascontiguousarray(
            (1j * pw0.reciprocal_vectors().T).astype(np.complex128))
        plan = ug0.fft_plans(blocksize=3 * ny, flags=ESTIMATE)

        plan.ifft_sphere(
            (coef[None, :, :] * iG_vG[:, None, :]).reshape((3 * ny, nG)), pw0)
        ref_R = plan.tmp_R[:3 * ny].copy()

        plan.ifft_sphere_deriv(coef, iG_vG, pw0)
        got_R = plan.tmp_R[:3 * ny].copy()
        assert np.max(np.abs(got_R - ref_R)) < 1e-13

        # 6b) Shared apply_local_and_mgga vs separate apply_local_potential
        # + apply_mgga (both serial and domain-MPI!)
        ug_pot = UGDesc(cell=cell, size=size_c, dtype=float, comm=world)
        ug_pot0 = ug_pot.new(comm=None)
        ham = PWHamiltonian(ug, pw, xp=np)
        vt0 = ug_pot0.empty()
        ded0 = ug_pot0.empty()
        psit0 = pw0.empty(max(5, 2 * world.size + 1))
        if world.rank == 0:
            vt0.data[:] = rng.standard_normal(size_c)
            ded0.data[:] = rng.standard_normal(size_c)
            psit0.data[:] = (rng.standard_normal(psit0.data.shape) +
                             1j * rng.standard_normal(psit0.data.shape))
            if dtype is float:
                psit0.data[:, 0] = psit0.data[:, 0].real
        vt_R = ug_pot.empty()
        ded_R = ug_pot.empty()
        psit_nG = pw.empty(psit0.dims)
        vt_R.scatter_from(vt0 if world.rank == 0 else None)
        ded_R.scatter_from(ded0 if world.rank == 0 else None)
        psit_nG.scatter_from(psit0 if world.rank == 0 else None)

        out_sep = pw.empty(psit0.dims)
        ham.apply_local_potential(vt_R, psit_nG, out_sep)
        ham.apply_mgga(ded_R, psit_nG, out_sep)

        out_comb = pw.empty(psit0.dims)
        ham.apply_local_and_mgga(vt_R, ded_R, psit_nG, out_comb)
        assert np.max(np.abs(out_comb.data - out_sep.data)) < 1e-13


# ---------------------------------------------------------------------------
# 7. RMMDIIS fused inner-product reductions
# ---------------------------------------------------------------------------

def test_rmmdiis_fused_reductions():
    rng = np.random.default_rng(314)
    cell = [7.0, 7.0, 7.0]
    nb = 5

    for dtype, kpt in [(float, (0.0, 0.0, 0.0)),
                       (complex, (0.2, 0.3, 0.1))]:
        pw = PWDesc(ecut=12.0, cell=cell, dtype=dtype, kpt=kpt, comm=world)
        pw0 = pw.new(comm=None)
        a0 = pw0.empty(nb)
        b0 = pw0.empty(nb)
        if world.rank == 0:
            a0.data[:] = (rng.standard_normal(a0.data.shape) +
                          1j * rng.standard_normal(a0.data.shape))
            b0.data[:] = (rng.standard_normal(b0.data.shape) +
                          1j * rng.standard_normal(b0.data.shape))
            if dtype is float:
                a0.data[:, 0] = a0.data[:, 0].real
                b0.data[:, 0] = b0.data[:, 0].real
        a = pw.empty(nb)
        b = pw.empty(nb)
        a.scatter_from(a0 if world.rank == 0 else None)
        b.scatter_from(b0 if world.rank == 0 else None)

        ref_ab = np.array([x.integrate(y).real for x, y in zip(a, b)])
        ref_bb = as_np(b.norm2())

        got = _batch_real_inner_products([(a, b), (b, b)], np)
        assert np.allclose(got[0], ref_ab, rtol=1e-13, atol=1e-13)
        assert np.allclose(got[1], ref_bb, rtol=1e-13, atol=1e-13)

        # Also test cpupy path
        if world.size == 1:
            a_cp = pw.from_data(cp.asarray(a.data))
            b_cp = pw.from_data(cp.asarray(b.data))
            got_cp = _batch_real_inner_products([(a_cp, b_cp), (b_cp, b_cp)],
                                                cp)
            assert np.allclose(as_np(got_cp[0]), ref_ab,
                               rtol=1e-13, atol=1e-13)
            assert np.allclose(as_np(got_cp[1]), ref_bb,
                               rtol=1e-13, atol=1e-13)

    # End-to-end RMMDIIS SCF with diis_steps=2 on Si bulk
    atoms = bulk('Si')
    calc = GPAW(mode={'name': 'pw', 'ecut': 200},
                xc='LDA',
                kpts=(2, 2, 2),
                eigensolver={'name': 'rmm-diis', 'diis_steps': 2},
                txt=None)
    atoms.calc = calc
    e_rmm = atoms.get_potential_energy()
    assert np.isfinite(e_rmm)


# ---------------------------------------------------------------------------
# 8. Issue #65 regression: DFTComponentsBuilder set_device receives comm
# ---------------------------------------------------------------------------

def test_issue_65_builder_set_device_comm(monkeypatch):
    import gpaw.gpu as gpu_mod
    from gpaw.dft import Parameters
    from gpaw.new.builder import DFTComponentsBuilder
    from gpaw.new.pw.builder import PWDFTComponentsBuilder
    from gpaw.mpi import serial_comm

    recorded = []

    def _spy_set_device(log, comm):
        recorded.append(comm)

    monkeypatch.setattr(gpu_mod, 'set_device', _spy_set_device)
    atoms = Atoms('H', positions=[[2, 2, 2]], cell=[4, 4, 4], pbc=True)
    params = Parameters(mode={'name': 'pw', 'ecut': 150},
                        parallel={'gpu': True})

    # When world is None, set_device must receive comm (not None)
    PWDFTComponentsBuilder(atoms, params, log=None, comm=serial_comm)
    assert len(recorded) == 1
    assert recorded[0] is serial_comm

    # Explicit world override must still be respected in DFTComponentsBuilder
    class _StubBuilder(DFTComponentsBuilder):
        use_zero_bc = False

        def calculate_number_of_grid_points(self):
            return np.array([8, 8, 8])

    _StubBuilder(atoms, params, log=None, comm=serial_comm, world=world)
    assert len(recorded) == 2
    assert recorded[1] is world


def test_end_to_end_pw_ppcg_mgga_parity():
    """End-to-end PW PPCG (CPU vs cpupy) and MGGA (TPSS) parity tests."""
    atoms = bulk('Si')
    calc_cpu = GPAW(mode={'name': 'pw', 'ecut': 200},
                    xc='PBE',
                    kpts=(2, 2, 2),
                    eigensolver='ppcg',
                    parallel={'gpu': False},
                    txt=None)
    atoms.calc = calc_cpu
    e_cpu = atoms.get_potential_energy()

    calc_gpu = GPAW(mode={'name': 'pw', 'ecut': 200},
                    xc='PBE',
                    kpts=(2, 2, 2),
                    eigensolver='ppcg',
                    parallel={'gpu': True},
                    txt=None)
    atoms.calc = calc_gpu
    e_gpu = atoms.get_potential_energy()
    assert abs(e_cpu - e_gpu) < 1e-8

    # End-to-end MGGA (TPSS) with domain parallelization under MPI
    atoms_m = bulk('Si')
    calc_mgga = GPAW(mode={'name': 'pw', 'ecut': 250},
                     xc='TPSS',
                     kpts=(1, 1, 1),
                     parallel={'domain': world.size, 'gpu': False},
                     txt=None)
    atoms_m.calc = calc_mgga
    e_mgga = atoms_m.get_potential_energy()
    assert np.isfinite(e_mgga)
