from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from copy import copy
import ctypes
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np
from scipy.linalg import eigh as scipy_eigh

from gpaw import debug
from gpaw.gpu import cupy as cp
from gpaw.gpu import cupy_is_fake, cupyx, is_hip
from gpaw.new.timer import trace
from gpaw.utilities import as_real_dtype

if TYPE_CHECKING:
    from gpaw.core.matrix import Matrix

_CUSOLVER_DEV_WORK_MAX_BYTES = 64 * 1024 * 1024
_CUSOLVER_HOST_WORK_MAX_BYTES = 16 * 1024 * 1024
_CUSOLVER_EYE_MAX_BYTES = 16 * 1024 * 1024
_CUSOLVER_TOTAL_DEV_MAX_BYTES = 256 * 1024 * 1024
_CUSOLVER_CACHE_MAX_STREAMS = 8
_CUSOLVER_EYE_MAX_ENTRIES = 8

_cusolver_cache_lock = threading.Lock()
_cusolver_dev_cache_bytes = 0
_cusolver_stream_cache: OrderedDict[
    tuple[int, int, int], dict[str, object]] = OrderedDict()
_cusolver_eye_cache: OrderedDict[
    tuple[int, int, int, int, np.dtype], object] = OrderedDict()
_cpx_linalg_mod = None
_cusolver_mods = None
_cusolver_native = None
_CUSOLVER_EIG_TYPE_1 = 1
_CUSOLVER_EIG_MODE_VECTOR = 1
# In NVIDIA cusolver_common.h: ALL=1001, I=1002 (index range), V=1003 (value)
_CUSOLVER_EIG_RANGE_I = 1002


def _buf_nbytes(buf) -> int:
    if hasattr(buf, 'nbytes'):
        return int(buf.nbytes)
    return int(buf.size) * np.dtype(buf.dtype).itemsize


def _entry_dev_bytes(entry: dict[str, object]) -> int:
    total = 0
    for k in ('potrf_work', 'syevd_work_dev', 'sygvd_work_dev',
              'syevdx_work_dev'):
        b = entry.get(k)
        if b is not None:
            total += _buf_nbytes(b)
    return total


def _evict_cusolver_dev_cache_locked(needed: int,
                                     keep_stream_key=None) -> None:
    global _cusolver_dev_cache_bytes
    while (_cusolver_dev_cache_bytes + needed > _CUSOLVER_TOTAL_DEV_MAX_BYTES
           and _cusolver_eye_cache):
        _, old_eye = _cusolver_eye_cache.popitem(last=False)
        _cusolver_dev_cache_bytes = max(
            0, _cusolver_dev_cache_bytes - _buf_nbytes(old_eye))
    if _cusolver_dev_cache_bytes + needed <= _CUSOLVER_TOTAL_DEV_MAX_BYTES:
        return
    for old_key in list(_cusolver_stream_cache.keys()):
        if old_key == keep_stream_key:
            continue
        old_entry = _cusolver_stream_cache.pop(old_key)
        _cusolver_dev_cache_bytes = max(
            0, _cusolver_dev_cache_bytes - _entry_dev_bytes(old_entry))
        if (_cusolver_dev_cache_bytes + needed <=
                _CUSOLVER_TOTAL_DEV_MAX_BYTES):
            break


def _get_gpu_device_stream_key() -> tuple[int, int, int]:
    tid = threading.get_ident()
    if cupy_is_fake or not hasattr(cp, 'cuda'):
        return (tid, -1, 0)
    try:
        dev = int(cp.cuda.runtime.getDevice())
    except Exception:
        dev = 0
    try:
        stream_ptr = int(cp.cuda.get_current_stream().ptr)
    except Exception:
        stream_ptr = 0
    return (tid, dev, stream_ptr)


def _get_cusolver_stream_cache() -> tuple[tuple[int, int, int],
                                          dict[str, object]]:
    global _cusolver_dev_cache_bytes
    key = _get_gpu_device_stream_key()
    with _cusolver_cache_lock:
        entry = _cusolver_stream_cache.get(key)
        if entry is None:
            entry = {'dev_info': cp.empty(1, dtype=np.int32)}
            _cusolver_stream_cache[key] = entry
            while len(_cusolver_stream_cache) > _CUSOLVER_CACHE_MAX_STREAMS:
                _, old_entry = _cusolver_stream_cache.popitem(last=False)
                _cusolver_dev_cache_bytes = max(
                    0, _cusolver_dev_cache_bytes - _entry_dev_bytes(old_entry))
        else:
            _cusolver_stream_cache.move_to_end(key)
    return key, entry


def _get_cusolver_work_dev(stream_key: tuple[int, int, int],
                           cache: dict[str, object], key: str,
                           nbytes: int):
    global _cusolver_dev_cache_bytes
    need = max(1, int(nbytes))
    with _cusolver_cache_lock:
        buf = cache.get(key)
        if buf is not None and buf.size >= need:
            return buf[:need]
    new_buf = cp.empty(need, dtype=np.int8)
    if need <= _CUSOLVER_DEV_WORK_MAX_BYTES:
        with _cusolver_cache_lock:
            old_buf = cache.get(key)
            old_bytes = _buf_nbytes(old_buf) if old_buf is not None else 0
            delta = need - old_bytes
            if delta > 0:
                _evict_cusolver_dev_cache_locked(
                    delta, keep_stream_key=stream_key)
            if (_cusolver_dev_cache_bytes + delta <=
                    _CUSOLVER_TOTAL_DEV_MAX_BYTES):
                cache[key] = new_buf
                _cusolver_dev_cache_bytes = max(
                    0, _cusolver_dev_cache_bytes + delta)
    return new_buf


def _get_cusolver_work_host(cache: dict[str, object], key: str,
                            nbytes: int) -> np.ndarray:
    need = max(1, int(nbytes))
    with _cusolver_cache_lock:
        buf = cache.get(key)
        if buf is not None and buf.size >= need:
            return buf[:need]
    new_buf = np.empty(need, dtype=np.int8)
    if need <= _CUSOLVER_HOST_WORK_MAX_BYTES:
        with _cusolver_cache_lock:
            cache[key] = new_buf
    return new_buf


def _get_cusolver_eye(m: int, dtype):
    global _cusolver_dev_cache_bytes
    dt = np.dtype(dtype)
    need_bytes = m * m * dt.itemsize
    if need_bytes > _CUSOLVER_EYE_MAX_BYTES:
        return cp.eye(m, dtype=dt)
    tid, dev, stream_ptr = _get_gpu_device_stream_key()
    key = (tid, dev, stream_ptr, m, dt)
    with _cusolver_cache_lock:
        eye = _cusolver_eye_cache.get(key)
        if eye is not None:
            _cusolver_eye_cache.move_to_end(key)
            return eye
    eye = cp.eye(m, dtype=dt)
    with _cusolver_cache_lock:
        _evict_cusolver_dev_cache_locked(need_bytes)
        if (_cusolver_dev_cache_bytes + need_bytes <=
                _CUSOLVER_TOTAL_DEV_MAX_BYTES):
            _cusolver_eye_cache[key] = eye
            _cusolver_dev_cache_bytes += need_bytes
            while len(_cusolver_eye_cache) > _CUSOLVER_EYE_MAX_ENTRIES:
                _, old_eye = _cusolver_eye_cache.popitem(last=False)
                _cusolver_dev_cache_bytes = max(
                    0, _cusolver_dev_cache_bytes - _buf_nbytes(old_eye))
    return eye


def _get_cusolver_modules():
    global _cusolver_mods
    if _cusolver_mods is not None:
        return _cusolver_mods
    if cupy_is_fake or is_hip:
        _cusolver_mods = False
        return False
    try:
        from cupy.cuda import device as _cp_device
        from cupy_backends.cuda.libs import cublas as _cublas
        from cupy_backends.cuda.libs import cusolver as _cusolver
        try:
            from cupy._core import _dtype as _cp_dtype
            to_cuda_dtype = _cp_dtype.to_cuda_dtype
        except Exception:
            _cuda_dtype_map = {
                'f': 0,  # CUDA_R_32F
                'd': 1,  # CUDA_R_64F
                'F': 4,  # CUDA_C_32F
                'D': 5,  # CUDA_C_64F
            }

            def to_cuda_dtype(dt):
                return _cuda_dtype_map[np.dtype(dt).char]

        _cusolver_mods = (_cp_device, _cublas, _cusolver, to_cuda_dtype)
    except Exception:
        _cusolver_mods = False
    return _cusolver_mods


def _set_cusolver_stream(cusolver_mod, handle) -> None:
    if hasattr(cusolver_mod, 'setStream') and hasattr(cp, 'cuda'):
        cusolver_mod.setStream(handle, cp.cuda.get_current_stream().ptr)


def _get_cpx_linalg():
    global _cpx_linalg_mod
    if _cpx_linalg_mod is None:
        import cupyx.scipy.linalg as _mod
        _cpx_linalg_mod = _mod
    return _cpx_linalg_mod


def cusolver_potrf_checked_async(mat, *,
                                 overwrite_a: bool = False,
                                 zero_upper: bool = True):
    """Checked asynchronous Cholesky factorization on NVIDIA CUDA.

    Returns ``(L_nn, ok_dev)`` where ``L_nn`` is lower-triangular with
    ``L_nn @ L_nn^H == mat`` and ``ok_dev`` is a 0-d device bool combining
    input finiteness, explicit cuSOLVER ``dev_info == 0``, output finiteness,
    and strictly positive diagonal pivots. Performs zero host synchronization.
    """
    n = mat.shape[0]
    dt = np.dtype(mat.dtype)
    if n == 0:
        return cp.empty((0, 0), dtype=dt), cp.asarray(True)

    mods = _get_cusolver_modules()
    if mods and dt.char in ('f', 'd', 'F', 'D'):
        cp_device, cublas, cusolver, _ = mods
        potrf_map = {
            'f': (cusolver.spotrf, cusolver.spotrf_bufferSize),
            'd': (cusolver.dpotrf, cusolver.dpotrf_bufferSize),
            'F': (cusolver.cpotrf, cusolver.cpotrf_bufferSize),
            'D': (cusolver.zpotrf, cusolver.zpotrf_bufferSize),
        }
        potrf, potrf_bufferSize = potrf_map[dt.char]
        if overwrite_a and mat.flags.c_contiguous and mat.dtype == dt:
            x = mat
        else:
            x = cp.array(mat, dtype=dt, order='C', copy=True)
        ok_dev = cp.isfinite(x).all()
        handle = cp_device.get_cusolver_handle()
        stream_key, cache = _get_cusolver_stream_cache()
        dev_info = cache['dev_info']
        # C-contiguous x viewed as Fortran-order is x^T; FILL_MODE_UPPER reads
        # and overwrites the lower triangle of C-order x with L (L @ L^H = x).
        buffersize = int(potrf_bufferSize(
            handle, cublas.CUBLAS_FILL_MODE_UPPER, n, x.data.ptr, n))
        work = _get_cusolver_work_dev(
            stream_key, cache, 'potrf_work', max(1, buffersize) * dt.itemsize)
        potrf(handle, cublas.CUBLAS_FILL_MODE_UPPER, n, x.data.ptr, n,
              work.data.ptr, buffersize, dev_info.data.ptr)
        L_nn = cp.tril(x) if zero_upper else x
        diag_L = L_nn.ravel()[::n + 1].real
        ok_dev = (ok_dev & (dev_info[0] == 0) &
                  cp.isfinite(L_nn).all() & (diag_L > 0).all())
        return L_nn, ok_dev

    # Fallback path (HIP or non-standard CuPy): keep explicit errstate check
    ok_dev = cp.isfinite(mat).all()
    try:
        if hasattr(cupyx, 'errstate'):
            with cupyx.errstate(linalg='raise'):
                L_nn = cp.linalg.cholesky(mat)
        else:
            L_nn = cp.linalg.cholesky(mat)
    except (np.linalg.LinAlgError,
            getattr(cp.linalg, 'LinAlgError', np.linalg.LinAlgError)):
        if overwrite_a:
            return mat, cp.asarray(False)
        return cp.empty((n, n), dtype=dt), cp.asarray(False)
    diag_L = L_nn.ravel()[::n + 1].real
    if cupy_is_fake:
        ok_dev = cp.asarray(bool(ok_dev) and bool(cp.isfinite(L_nn).all()) and
                            bool((diag_L > 0).all()))
    else:
        ok_dev = ok_dev & cp.isfinite(L_nn).all() & (diag_L > 0).all()
    if overwrite_a:
        mat[:] = L_nn
        return mat, ok_dev
    return L_nn, ok_dev


def cusolver_invcholesky_async(mat):
    """In-place checked asynchronous inverse Cholesky on GPU.

    Expects ``mat`` to be Hermitian with real diagonal and full matrix
    populated (``tril2full`` already applied). Substitutes an identity factor
    into the triangular solve on failure so no NaNs/Inf/div-by-zero occur,
    and returns a 0-d device bool ``ok_dev`` without host synchronization.
    """
    n = mat.shape[0]
    dt = np.dtype(mat.dtype)
    if n == 0:
        return cp.asarray(True)
    L_nn, ok_dev = cusolver_potrf_checked_async(mat)
    eye_n = _get_cusolver_eye(n, dt)
    L_safe = cp.where(ok_dev, L_nn, eye_n)
    cpx_linalg = _get_cpx_linalg()
    mat[:] = cpx_linalg.solve_triangular(
        L_safe, eye_n.copy(), lower=True, overwrite_b=True, check_finite=False)
    ok_dev = ok_dev & cp.isfinite(mat).all()
    return ok_dev


def cusolver_eigh_async(mat, uplo: str = 'L', overwrite_a: bool = False):
    """Checked asynchronous symmetric/Hermitian eigensolve on NVIDIA CUDA.

    Returns ``(eigvals, eigvecs, ok_dev)`` with ``eigvals`` 1-D real ascending,
    ``eigvecs`` Fortran-order with eigenvector columns (matching
    ``cp.linalg.eigh``), and ``ok_dev`` a 0-d device bool combining
    ``dev_info == 0`` and finiteness checks. Performs zero host sync.
    """
    uplo_u = uplo.upper()
    if uplo_u not in ('L', 'U'):
        raise ValueError(f"uplo must be 'L' or 'U', got {uplo!r}")
    m = mat.shape[0]
    dt = np.dtype(mat.dtype)
    rdt = np.dtype(as_real_dtype(dt))
    if m == 0:
        return (cp.empty(0, dtype=rdt),
                cp.empty((0, 0), dtype=dt, order='F'),
                cp.asarray(True))

    mods = _get_cusolver_modules()
    if (mods and dt.char in ('f', 'd', 'F', 'D') and
            hasattr(mods[2], 'xsyevd') and
            hasattr(mods[2], 'xsyevd_bufferSize') and
            hasattr(mods[2], 'createParams')):
        cp_device, cublas, cusolver, to_cuda_dtype = mods
        v = cp.array(mat, dtype=dt, order='F', copy=not overwrite_a)
        w = cp.empty(m, dtype=rdt)
        handle = cp_device.get_cusolver_handle()
        stream_key, cache = _get_cusolver_stream_cache()
        dev_info = cache['dev_info']
        uplo_code = (cublas.CUBLAS_FILL_MODE_LOWER if uplo_u == 'L'
                     else cublas.CUBLAS_FILL_MODE_UPPER)
        jobz = cusolver.CUSOLVER_EIG_MODE_VECTOR
        type_v = to_cuda_dtype(dt)
        type_w = to_cuda_dtype(rdt)
        params = cusolver.createParams()
        try:
            work_dev_size, work_host_size = cusolver.xsyevd_bufferSize(
                handle, params, jobz, uplo_code, m,
                type_v, v.data.ptr, m, type_w, w.data.ptr, type_v)
            work_dev = _get_cusolver_work_dev(
                stream_key, cache, 'syevd_work_dev', int(work_dev_size))
            work_host = _get_cusolver_work_host(
                cache, 'syevd_work_host', int(work_host_size))
            cusolver.xsyevd(
                handle, params, jobz, uplo_code, m,
                type_v, v.data.ptr, m, type_w, w.data.ptr, type_v,
                work_dev.data.ptr, int(work_dev_size),
                work_host.ctypes.data, int(work_host_size),
                dev_info.data.ptr)
        finally:
            cusolver.destroyParams(params)
        ok_dev = ((dev_info[0] == 0) &
                  cp.isfinite(w).all() & cp.isfinite(v).all())
        return w, v, ok_dev

    if hasattr(cupyx, 'errstate'):
        with cupyx.errstate(linalg='raise'):
            w, v = cp.linalg.eigh(mat, uplo_u)
    else:
        w, v = cp.linalg.eigh(mat, uplo_u)
    ok_dev = cp.isfinite(w).all() & cp.isfinite(v).all()
    return w, v, ok_dev


def _load_cusolver_cdll():
    for name in (None, 'libcusolver.so.11', 'libcusolver.so.12',
                 'libcusolver.so'):
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, 'cusolverDnDsygvd'):
                return lib
        except OSError:
            continue
    return None


def _get_cusolver_native():
    """Lazily load and self-test native libcusolver C drivers
    (sygvd/syevdx)."""
    global _cusolver_native
    if _cusolver_native is not None:
        return _cusolver_native
    if cupy_is_fake or is_hip:
        _cusolver_native = False
        return False
    mods = _get_cusolver_modules()
    if not mods:
        _cusolver_native = False
        return False
    lib = _load_cusolver_cdll()
    if lib is None:
        _cusolver_native = False
        return False

    cp_device, cublas, cusolver_mod, _ = mods
    eig_range_i = int(getattr(
        cusolver_mod, 'CUSOLVER_EIG_RANGE_I', _CUSOLVER_EIG_RANGE_I))
    c_vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_f = ctypes.c_float
    c_d = ctypes.c_double

    sygvd_map = {}
    sygvdx_map = {}
    syevdx_map = {}

    specs = [
        ('f', 'Ssygvd', 'Ssygvdx', 'Ssyevdx', c_f),
        ('d', 'Dsygvd', 'Dsygvdx', 'Dsyevdx', c_d),
        ('F', 'Chegvd', 'Chegvdx', 'Cheevdx', c_f),
        ('D', 'Zhegvd', 'Zhegvdx', 'Zheevdx', c_d),
    ]
    for ch, gvd_n, gvdx_n, evdx_n, rtype in specs:
        fn_b = getattr(lib, f'cusolverDn{gvd_n}_bufferSize', None)
        fn = getattr(lib, f'cusolverDn{gvd_n}', None)
        if fn_b is not None and fn is not None:
            fn_b.argtypes = [c_vp, c_i, c_i, c_i, c_i,
                             c_vp, c_i, c_vp, c_i, c_vp, c_ip]
            fn_b.restype = c_i
            fn.argtypes = [c_vp, c_i, c_i, c_i, c_i,
                           c_vp, c_i, c_vp, c_i, c_vp,
                           c_vp, c_i, c_vp]
            fn.restype = c_i
            sygvd_map[ch] = (fn, fn_b)

        fn_xb = getattr(lib, f'cusolverDn{gvdx_n}_bufferSize', None)
        fn_x = getattr(lib, f'cusolverDn{gvdx_n}', None)
        if fn_xb is not None and fn_x is not None:
            fn_xb.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i,
                              c_vp, c_i, c_vp, c_i,
                              rtype, rtype, c_i, c_i,
                              c_ip, c_vp, c_ip]
            fn_xb.restype = c_i
            fn_x.argtypes = [c_vp, c_i, c_i, c_i, c_i, c_i,
                             c_vp, c_i, c_vp, c_i,
                             rtype, rtype, c_i, c_i,
                             c_ip, c_vp, c_vp, c_i, c_vp]
            fn_x.restype = c_i
            sygvdx_map[ch] = (fn_x, fn_xb)

        fn_eb = getattr(lib, f'cusolverDn{evdx_n}_bufferSize', None)
        fn_e = getattr(lib, f'cusolverDn{evdx_n}', None)
        if fn_eb is not None and fn_e is not None:
            fn_eb.argtypes = [c_vp, c_i, c_i, c_i, c_i,
                              c_vp, c_i, rtype, rtype, c_i, c_i,
                              c_ip, c_vp, c_ip]
            fn_eb.restype = c_i
            fn_e.argtypes = [c_vp, c_i, c_i, c_i, c_i,
                             c_vp, c_i, rtype, rtype, c_i, c_i,
                             c_ip, c_vp, c_vp, c_i, c_vp]
            fn_e.restype = c_i
            syevdx_map[ch] = (fn_e, fn_eb)

    if 'd' not in sygvd_map or 'D' not in sygvd_map:
        _cusolver_native = False
        return False

    # Self-test on a tiny 3x3 Hermitian generalized eigenproblem once.
    try:
        h_np = np.array([[2.0, 0.3 - 0.2j, 0.1 + 0.05j],
                         [0.3 + 0.2j, 3.0, -0.4 + 0.1j],
                         [0.1 - 0.05j, -0.4 - 0.1j, 4.5]],
                        dtype=np.complex128)
        s_np = np.array([[1.2, 0.1 - 0.05j, 0.02],
                         [0.1 + 0.05j, 1.5, -0.08 + 0.04j],
                         [0.02, -0.08 - 0.04j, 1.1]],
                        dtype=np.complex128)
        w_ref, _ = scipy_eigh(h_np, s_np)
        h_dev = cp.asarray(h_np, order='C')
        s_dev = cp.asarray(s_np, order='C')
        w_dev = cp.empty(3, dtype=np.float64)
        info_dev = cp.empty(1, dtype=np.int32)
        handle = cp_device.get_cusolver_handle()
        _set_cusolver_stream(cusolver_mod, handle)
        fn, fn_b = sygvd_map['D']
        lwork = ctypes.c_int(0)
        st = fn_b(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
                  cublas.CUBLAS_FILL_MODE_UPPER, 3,
                  h_dev.data.ptr, 3, s_dev.data.ptr, 3,
                  w_dev.data.ptr, ctypes.byref(lwork))
        if st != 0:
            raise RuntimeError(f'sygvd_bufferSize failed: {st}')
        work = cp.empty(max(1, int(lwork.value)), dtype=np.complex128)
        st = fn(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
                cublas.CUBLAS_FILL_MODE_UPPER, 3,
                h_dev.data.ptr, 3, s_dev.data.ptr, 3,
                w_dev.data.ptr, work.data.ptr, int(lwork.value),
                info_dev.data.ptr)
        if st != 0 or int(info_dev.get()[0]) != 0:
            raise RuntimeError(f'sygvd self-test failed: {st}')
        w_got = w_dev.get()
        cmin_got = h_dev.get()
        v_got = cmin_got.T.conj()
        res_h = np.max(np.abs(h_np @ v_got - s_np @ v_got * w_got[None, :]))
        res_s = np.max(np.abs(v_got.T.conj() @ s_np @ v_got - np.eye(3)))
        if (np.max(np.abs(w_got - w_ref)) > 1e-10 or
                res_h > 1e-10 or res_s > 1e-10):
            raise RuntimeError('sygvd self-test accuracy check failed')
    except Exception:
        _cusolver_native = False
        return False

    # Self-test subset drivers (sygvdx and syevdx) on the same 3x3 system
    # with index range [1, 2] to verify enum value and ABI independently.
    if 'D' in sygvdx_map:
        try:
            h_dev = cp.asarray(h_np, order='C')
            s_dev = cp.asarray(s_np, order='C')
            w_dev = cp.empty(3, dtype=np.float64)
            info_dev = cp.empty(1, dtype=np.int32)
            fn_x, fn_xb = sygvdx_map['D']
            h_meig = ctypes.c_int(0)
            lwork = ctypes.c_int(0)
            st = fn_xb(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
                       eig_range_i, cublas.CUBLAS_FILL_MODE_UPPER, 3,
                       h_dev.data.ptr, 3, s_dev.data.ptr, 3,
                       0.0, 0.0, 1, 2,
                       ctypes.byref(h_meig), w_dev.data.ptr,
                       ctypes.byref(lwork))
            if st != 0:
                raise RuntimeError(f'sygvdx_bufferSize failed: {st}')
            work = cp.empty(max(1, int(lwork.value)), dtype=np.complex128)
            h_meig.value = 0
            st = fn_x(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
                      eig_range_i, cublas.CUBLAS_FILL_MODE_UPPER, 3,
                      h_dev.data.ptr, 3, s_dev.data.ptr, 3,
                      0.0, 0.0, 1, 2,
                      ctypes.byref(h_meig), w_dev.data.ptr,
                      work.data.ptr, int(lwork.value), info_dev.data.ptr)
            if (st != 0 or int(h_meig.value) != 2 or
                    int(info_dev.get()[0]) != 0):
                raise RuntimeError(f'sygvdx self-test failed: {st}')
            w_got = w_dev.get()[:2]
            v_got = h_dev.get()[:2].T.conj()
            res_h = np.max(np.abs(
                h_np @ v_got - s_np @ v_got * w_got[None, :]))
            res_s = np.max(np.abs(v_got.T.conj() @ s_np @ v_got - np.eye(2)))
            if (np.max(np.abs(w_got - w_ref[:2])) > 1e-10 or
                    res_h > 1e-10 or res_s > 1e-10):
                raise RuntimeError('sygvdx self-test accuracy failed')
        except Exception:
            sygvdx_map = {}

    if 'D' in syevdx_map:
        try:
            w_std_ref, _ = scipy_eigh(h_np)
            v_dev = cp.array(h_np, dtype=np.complex128, order='F', copy=True)
            w_dev = cp.empty(3, dtype=np.float64)
            info_dev = cp.empty(1, dtype=np.int32)
            fn_e, fn_eb = syevdx_map['D']
            h_meig = ctypes.c_int(0)
            lwork = ctypes.c_int(0)
            st = fn_eb(handle, _CUSOLVER_EIG_MODE_VECTOR, eig_range_i,
                       cublas.CUBLAS_FILL_MODE_LOWER, 3,
                       v_dev.data.ptr, 3, 0.0, 0.0, 1, 2,
                       ctypes.byref(h_meig), w_dev.data.ptr,
                       ctypes.byref(lwork))
            if st != 0:
                raise RuntimeError(f'syevdx_bufferSize failed: {st}')
            work = cp.empty(max(1, int(lwork.value)), dtype=np.complex128)
            h_meig.value = 0
            st = fn_e(handle, _CUSOLVER_EIG_MODE_VECTOR, eig_range_i,
                      cublas.CUBLAS_FILL_MODE_LOWER, 3,
                      v_dev.data.ptr, 3, 0.0, 0.0, 1, 2,
                      ctypes.byref(h_meig), w_dev.data.ptr,
                      work.data.ptr, int(lwork.value), info_dev.data.ptr)
            if (st != 0 or int(h_meig.value) != 2 or
                    int(info_dev.get()[0]) != 0):
                raise RuntimeError(f'syevdx self-test failed: {st}')
            w_got = w_dev.get()[:2]
            v_got = v_dev.get()[:, :2]
            res_h = np.max(np.abs(h_np @ v_got - v_got * w_got[None, :]))
            if (np.max(np.abs(w_got - w_std_ref[:2])) > 1e-10 or
                    res_h > 1e-10):
                raise RuntimeError('syevdx self-test accuracy failed')
        except Exception:
            syevdx_map = {}

    _cusolver_native = {
        'sygvd': sygvd_map,
        'sygvdx': sygvdx_map,
        'syevdx': syevdx_map,
        'eig_range_i': eig_range_i,
    }
    return _cusolver_native


def cusolver_has_native_sygvd() -> bool:
    return bool(_get_cusolver_native())


def cusolver_has_native_subset() -> bool:
    nat = _get_cusolver_native()
    return bool(nat and nat['sygvdx'] and nat['syevdx'])


def cusolver_sygvd_async(H_mat, S_mat, *,
                         n_vecs: int | None = None,
                         overwrite_a: bool = True,
                         overwrite_b: bool = True,
                         eps_overlap: float | None = None,
                         max_coeff_abs: float = 1e8,
                         verify_residual: bool = False):
    """Checked asynchronous GPU generalized eigensolve on NVIDIA CUDA.

    Accepts C-contiguous ``(n, n)`` Hermitian matrices ``H_mat`` and ``S_mat``
    with authoritative lower triangles. Solves ``H V = S V diag(w)`` using
    ``cusolverDn{S,D}sygvd`` / ``cusolverDn{C,Z}hegvd`` with zero host sync.

    Returns ``(eig_vals, cmin, ok_dev)`` where ``cmin`` has shape ``(nv, n)``
    with row-wise eigenvectors (conjugated for complex dtypes, matching PPCG
    and ``Matrix.eigh``). Returns ``None`` if the native driver is unavailable.
    """
    n = H_mat.shape[0]
    nv = n if n_vecs is None else min(int(n_vecs), n)
    dt = np.dtype(H_mat.dtype)
    rdt = np.dtype(as_real_dtype(dt))
    if n == 0 or nv <= 0:
        return (cp.empty(0, dtype=rdt),
                cp.empty((0, n), dtype=dt),
                cp.asarray(True))

    nat = _get_cusolver_native()
    mods = _get_cusolver_modules()
    if not nat or not mods or dt.char not in nat['sygvd']:
        return None

    cp_device, cublas, _, _ = mods
    fn, fn_b = nat['sygvd'][dt.char]

    if overwrite_a and H_mat.flags.c_contiguous and H_mat.dtype == dt:
        h = H_mat
    else:
        h = cp.array(H_mat, dtype=dt, order='C', copy=True)
    if overwrite_b and S_mat.flags.c_contiguous and S_mat.dtype == dt:
        s = S_mat
    else:
        s = cp.array(S_mat, dtype=dt, order='C', copy=True)

    is_complex = np.issubdtype(dt, np.complexfloating)
    if is_complex:
        dh = h.ravel()[::n + 1]
        dh[:] = dh.real
        ds = s.ravel()[::n + 1]
        ds[:] = ds.real

    if verify_residual:
        # Save full Hermitian copies for post-solve residual / orthogonality
        h_orig = cp.tril(h)
        s_orig = cp.tril(s)
        lower_m = cp.tri(n, k=-1, dtype=bool)
        if is_complex:
            h_orig.T[lower_m] = h_orig[lower_m].conj()
            s_orig.T[lower_m] = s_orig[lower_m].conj()
        else:
            h_orig.T[lower_m] = h_orig[lower_m]
            s_orig.T[lower_m] = s_orig[lower_m]
        ok_in = cp.isfinite(h_orig).all() & cp.isfinite(s_orig).all()
    else:
        ok_in = cp.isfinite(cp.tril(h)).all() & cp.isfinite(cp.tril(s)).all()

    w = cp.empty(n, dtype=rdt)
    handle = cp_device.get_cusolver_handle()
    _set_cusolver_stream(mods[2], handle)
    stream_key, cache = _get_cusolver_stream_cache()
    dev_info = cache['dev_info']

    lwork = ctypes.c_int(0)
    st = fn_b(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
              cublas.CUBLAS_FILL_MODE_UPPER, n,
              h.data.ptr, n, s.data.ptr, n,
              w.data.ptr, ctypes.byref(lwork))
    if st != 0:
        return None
    work = _get_cusolver_work_dev(
        stream_key, cache, 'sygvd_work_dev',
        max(1, int(lwork.value)) * dt.itemsize)
    st = fn(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
            cublas.CUBLAS_FILL_MODE_UPPER, n,
            h.data.ptr, n, s.data.ptr, n,
            w.data.ptr, work.data.ptr, int(lwork.value),
            dev_info.data.ptr)
    if st != 0:
        return None

    cmin = h[:nv]
    eig_out = w[:nv]
    ok_dev = (ok_in & (dev_info[0] == 0) &
              cp.isfinite(eig_out).all() &
              cp.isfinite(cmin).all() &
              (cp.max(cp.abs(cmin)) < max_coeff_abs))
    if eps_overlap is not None:
        # On exit, lower triangle of C-order s holds Cholesky factor L of S^*
        # (L @ L^H = S^*). Since lambda_min(S) <= min_i |L_ii|^2, requiring
        # min_i |L_ii|^2 >= eps_overlap catches near-zero Cholesky pivots
        # immediately without calling eigvalsh(S).
        diag_u = s.ravel()[::n + 1].real
        ok_dev = (ok_dev & cp.isfinite(diag_u).all() &
                  (cp.min(diag_u) > 0) &
                  ((cp.min(diag_u) ** 2) >= eps_overlap))
    if verify_residual:
        # Since cmin == V^H (row k is V[:, k].conj()), we have
        # cmin @ S @ cmin^H == V^H S V == I and cmin @ H @ cmin^H == diag(w).
        eye_nv = _get_cusolver_eye(nv, dt)
        ov_err = cp.max(cp.abs(cmin @ (s_orig @ cmin.T.conj()) - eye_nv))
        h_proj = cmin @ (h_orig @ cmin.T.conj())
        h_diag = cp.diag(eig_out.astype(dt))
        h_scale = cp.maximum(cp.max(cp.abs(h_orig)), 1.0)
        res_err = cp.max(cp.abs(h_proj - h_diag)) / h_scale
        tol = 1e-3 if dt.char in ('f', 'F') else 1e-6
        ok_dev = ok_dev & (ov_err < tol) & (res_err < tol)
    return eig_out, cmin, ok_dev


def cusolver_sygvdx_checked(H_mat, S_mat, n_vecs: int, *,
                            overwrite_a: bool = True,
                            overwrite_b: bool = True,
                            max_coeff_abs: float = 1e8):
    """Checked subset GPU generalized eigensolve (lowest ``n_vecs`` pairs).

    Uses ``cusolverDn{S,D}sygvdx`` / ``cusolverDn{C,Z}hegvdx`` with index
    range ``[1, n_vecs]``. Returns ``(eig_vals, cmin, ok_dev)`` on success
    or ``None`` if unavailable or if subset validation fails (caller should
    fall back to full solver).
    """
    n = H_mat.shape[0]
    nv = min(int(n_vecs), n)
    dt = np.dtype(H_mat.dtype)
    rdt = np.dtype(as_real_dtype(dt))
    if n == 0 or nv <= 0:
        return (cp.empty(0, dtype=rdt),
                cp.empty((0, n), dtype=dt),
                cp.asarray(True))

    nat = _get_cusolver_native()
    mods = _get_cusolver_modules()
    if not nat or not mods or dt.char not in nat['sygvdx']:
        return None

    cp_device, cublas, _, _ = mods
    fn, fn_b = nat['sygvdx'][dt.char]

    if overwrite_a and H_mat.flags.c_contiguous and H_mat.dtype == dt:
        h = H_mat
    else:
        h = cp.array(H_mat, dtype=dt, order='C', copy=True)
    if overwrite_b and S_mat.flags.c_contiguous and S_mat.dtype == dt:
        s = S_mat
    else:
        s = cp.array(S_mat, dtype=dt, order='C', copy=True)

    if np.issubdtype(dt, np.complexfloating):
        dh = h.ravel()[::n + 1]
        dh[:] = dh.real
        ds = s.ravel()[::n + 1]
        ds[:] = ds.real

    w = cp.empty(n, dtype=rdt)
    handle = cp_device.get_cusolver_handle()
    _set_cusolver_stream(mods[2], handle)
    stream_key, cache = _get_cusolver_stream_cache()
    dev_info = cache['dev_info']

    h_meig = ctypes.c_int(0)
    lwork = ctypes.c_int(0)
    eig_range_i = int(nat.get('eig_range_i', _CUSOLVER_EIG_RANGE_I))
    st = fn_b(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
              eig_range_i, cublas.CUBLAS_FILL_MODE_UPPER, n,
              h.data.ptr, n, s.data.ptr, n,
              0.0, 0.0, 1, nv,
              ctypes.byref(h_meig), w.data.ptr, ctypes.byref(lwork))
    if st != 0:
        return None
    work_bytes = max(1, int(lwork.value)) * dt.itemsize
    if work_bytes > _CUSOLVER_TOTAL_DEV_MAX_BYTES:
        return None
    work = _get_cusolver_work_dev(
        stream_key, cache, 'sygvd_work_dev', work_bytes)
    h_meig.value = 0
    st = fn(handle, _CUSOLVER_EIG_TYPE_1, _CUSOLVER_EIG_MODE_VECTOR,
            eig_range_i, cublas.CUBLAS_FILL_MODE_UPPER, n,
            h.data.ptr, n, s.data.ptr, n,
            0.0, 0.0, 1, nv,
            ctypes.byref(h_meig), w.data.ptr,
            work.data.ptr, int(lwork.value), dev_info.data.ptr)
    if st != 0 or int(h_meig.value) != nv:
        return None

    cmin = h[:nv]
    eig_out = w[:nv]
    ok_dev = ((dev_info[0] == 0) &
              cp.isfinite(eig_out).all() &
              cp.isfinite(cmin).all() &
              (cp.max(cp.abs(cmin)) < max_coeff_abs))
    return eig_out, cmin, ok_dev


def cusolver_syevdx_checked(mat, n_vecs: int, uplo: str = 'L',
                            overwrite_a: bool = False):
    """Checked subset standard GPU eigensolve (lowest ``n_vecs`` pairs).

    Returns ``(eigvals[:n_vecs], eigvecs[:, :n_vecs], ok_dev)`` in the same
    Fortran-order eigenvector column layout as ``cusolver_eigh_async``, or
    ``None`` if unavailable or if subset count check fails.
    """
    uplo_u = uplo.upper()
    if uplo_u not in ('L', 'U'):
        raise ValueError(f"uplo must be 'L' or 'U', got {uplo!r}")
    m = mat.shape[0]
    nv = min(int(n_vecs), m)
    dt = np.dtype(mat.dtype)
    rdt = np.dtype(as_real_dtype(dt))
    if m == 0 or nv <= 0:
        return (cp.empty(0, dtype=rdt),
                cp.empty((m, 0), dtype=dt, order='F'),
                cp.asarray(True))

    nat = _get_cusolver_native()
    mods = _get_cusolver_modules()
    if not nat or not mods or dt.char not in nat['syevdx']:
        return None

    cp_device, cublas, _, _ = mods
    fn, fn_b = nat['syevdx'][dt.char]
    v = cp.array(mat, dtype=dt, order='F', copy=not overwrite_a)
    w = cp.empty(m, dtype=rdt)
    handle = cp_device.get_cusolver_handle()
    _set_cusolver_stream(mods[2], handle)
    stream_key, cache = _get_cusolver_stream_cache()
    dev_info = cache['dev_info']
    uplo_code = (cublas.CUBLAS_FILL_MODE_LOWER if uplo_u == 'L'
                 else cublas.CUBLAS_FILL_MODE_UPPER)

    h_meig = ctypes.c_int(0)
    lwork = ctypes.c_int(0)
    eig_range_i = int(nat.get('eig_range_i', _CUSOLVER_EIG_RANGE_I))
    st = fn_b(handle, _CUSOLVER_EIG_MODE_VECTOR, eig_range_i,
              uplo_code, m, v.data.ptr, m,
              0.0, 0.0, 1, nv,
              ctypes.byref(h_meig), w.data.ptr, ctypes.byref(lwork))
    if st != 0:
        return None
    work_bytes = max(1, int(lwork.value)) * dt.itemsize
    if work_bytes > _CUSOLVER_TOTAL_DEV_MAX_BYTES:
        return None
    work = _get_cusolver_work_dev(
        stream_key, cache, 'syevdx_work_dev', work_bytes)
    h_meig.value = 0
    st = fn(handle, _CUSOLVER_EIG_MODE_VECTOR, eig_range_i,
            uplo_code, m, v.data.ptr, m,
            0.0, 0.0, 1, nv,
            ctypes.byref(h_meig), w.data.ptr,
            work.data.ptr, int(lwork.value), dev_info.data.ptr)
    if st != 0 or int(h_meig.value) != nv:
        return None

    eig_out = w[:nv]
    vecs_out = v[:, :nv]
    ok_dev = ((dev_info[0] == 0) &
              cp.isfinite(eig_out).all() &
              cp.isfinite(vecs_out).all())
    return eig_out, vecs_out, ok_dev


@dataclass
class DiagonalizerOptions:
    """Collects configuration options to use with GPUDiagonalizer objects.
    """
    uplo: str = 'L'
    inplace: bool = False
    """If inplace is True, allows the diagonalizer to modify the input matrix
    in-place and replace it with the result eigenvectors. Use if memory usage
    is a concern. NB: Not all backends guarantee memory savings.
    """
    gpus_per_process: int = 1
    """For multi-GPU."""


class GPUDiagonalizer(ABC):
    """
    """

    @abstractmethod
    def eigh(self,
             inout_matrix: Matrix,
             options: DiagonalizerOptions
             ) -> tuple[cp.ndarray, Matrix]:
        """Eigensolver that is aware of matrix internal distribution.
        """


class NonDistributedDiagonalizer(GPUDiagonalizer):
    """Base diagonalizer class for solving eigensystems of non-distributed
    matrices. Everything is done on 1 CPU but possibly with multiple GPUs."""

    @abstractmethod
    def eigh_non_distributed(self,
                             inout_matrix: cp.ndarray,
                             options: DiagonalizerOptions
                             ) -> tuple[cp.ndarray, cp.ndarray]:
        """Solve eigenvalues and eigenvectors of a GPU matrix, represented by
        CuPy array.
        """

    def check_matrix(self, mat: cp.ndarray | np.ndarray):
        """"""

        xp = cp if isinstance(mat, cp.ndarray) else np

        # Check that the diagonal is real
        diagonal = xp.diag(mat)
        atol = 1e-6 if mat.dtype is np.complex64 else 1e-12

        if not xp.allclose(diagonal.imag, xp.zeros(diagonal.shape), atol=atol):
            warn("Using eigh() on matrix that has complex diagonal")

    @trace(gpu=True)
    def eigh(self,
             inout_matrix: Matrix,
             options: DiagonalizerOptions
             ) -> tuple[cp.ndarray, Matrix]:
        """"""
        from gpaw.core.matrix import Matrix

        assert isinstance(inout_matrix.data, cp.ndarray)
        assert inout_matrix.shape[0] == inout_matrix.shape[1]

        needs_redist = inout_matrix.is_distributed()

        if needs_redist:
            # We will do eigh on a non-distributed copy

            """Problem: Can't gather/scatter if ratio N^2 / mpi_size is too
            large, because the 'count' parameter in MPI comms overflows!
            Temporary 'solution': Estimate it here and warn if a crash is to
            be expected.
            FIXME: use large-count versions of MPI comms (MPI-4)
            """
            nm = inout_matrix.dist.shape[0] * inout_matrix.dist.shape[1]

            # GPAW sends messages as MPI_BYTE
            msg_size = nm * inout_matrix.dtype.itemsize

            if msg_size > (2**31 - 1):
                warn("Matrix may be too large to gather over MPI! "
                     "If you crash here, try running with more MPI processes")

            matrix_non_distributed = inout_matrix.gather(broadcast=False)
            eigvecs = matrix_non_distributed
            # Can always do in-place for the internal eigh
            options_non_distributed = copy(options)
            options_non_distributed.inplace = True
        else:
            # Avoid unnecessary copies for eigenvector output
            matrix_non_distributed = inout_matrix
            if options.inplace:
                eigvecs = matrix_non_distributed
            else:
                eigvecs = matrix_non_distributed.new()
            options_non_distributed = options

        comm = inout_matrix.dist.comm
        if comm.rank == 0:
            assert isinstance(matrix_non_distributed,
                              Matrix), f'{matrix_non_distributed}'
            assert isinstance(eigvecs, Matrix), f'{eigvecs}'

            if debug:
                self.check_matrix(matrix_non_distributed.data)

            # NOTE: Very confusing that matrix.eigh wants to give the
            # eigenvector matrix as transposed, according to the old version.
            # So we do the same here... And ensure it remains C-contiguous

            eigvals, eigvecs.data.T[:] = (
                self.eigh_non_distributed(matrix_non_distributed.data,
                                          options_non_distributed))

        else:
            # Other ranks need to alloc recv buffers for eigenvalues (real!)
            eigvals = cp.empty(inout_matrix.shape[0],
                               dtype=as_real_dtype(inout_matrix.dtype))

        if comm.size > 1:
            comm.broadcast(eigvals, 0)

        if not needs_redist:
            assert isinstance(eigvecs, Matrix), f'{type(eigvecs)}'
            return eigvals, eigvecs

        # distribute back to the original layout
        if options.inplace:
            out_eigvecs = inout_matrix
        else:
            out_eigvecs = inout_matrix.new()

        out_eigvecs.scatter_from(eigvecs)
        return eigvals, out_eigvecs


class CPUPYDiagonalizer(NonDistributedDiagonalizer):
    """Diagonalizer that copies the matrix to CPU and calls scipy.linalg.eigh.
    """

    @trace
    def eigh_non_distributed(self,
                             inout_matrix: cp.ndarray,
                             options: DiagonalizerOptions
                             ) -> tuple[cp.ndarray, cp.ndarray]:
        """"""
        eigvals, eigvecs = scipy_eigh(
            cp.asnumpy(inout_matrix),
            lower=(options.uplo == 'L'),
            check_finite=False,
            overwrite_a=options.inplace,
            driver='evx' if inout_matrix.size == 1 else 'evd')

        eigvals, eigvecs = cp.asarray(eigvals), cp.asarray(eigvecs)

        if options.inplace:
            inout_matrix = eigvecs

        return eigvals, eigvecs


class CuPyDiagonalizer(NonDistributedDiagonalizer):
    """"""

    def __init__(self):
        """Constructor, asserts that CuPy is available (not fake).
        """
        assert not cupy_is_fake, "Can't use CuPy diagonalizer with fake CuPy"

    @trace(gpu=True)
    def eigh_non_distributed(self,
                             inout_matrix: cp.ndarray,
                             options: DiagonalizerOptions
                             ) -> tuple[cp.ndarray, cp.ndarray]:
        """CuPy does not support distributed matrices so this operates
        in serial. No memory savings with the 'inplace' option either.
        """
        if not is_hip:
            eigvals, eigvecs, ok_dev = cusolver_eigh_async(
                inout_matrix, options.uplo, overwrite_a=False)
            if not bool(ok_dev):
                raise np.linalg.LinAlgError(
                    'cuSOLVER eigensolver failed or returned non-finite data')
        else:
            eigvals, eigvecs = cp.linalg.eigh(inout_matrix, options.uplo)

        if options.inplace:
            # ensure that the input matrix and eigvecs are now the same object
            inout_matrix = eigvecs

        return eigvals, eigvecs
