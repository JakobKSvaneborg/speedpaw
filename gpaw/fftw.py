"""
Python wrapper for FFTW3 library
================================

.. autoclass:: FFTPlans

"""
from __future__ import annotations

from collections import OrderedDict
import threading
from types import ModuleType
import weakref

import gpaw.cgpaw as cgpaw
import numpy as np
from gpaw.gpu import cpupy, cupy_is_fake, is_hip
from gpaw.typing import DTypeLike, IntVector
from gpaw.utilities import as_complex_dtype, as_real_dtype, get_dtype_precision
from scipy.fft import fftn, ifftn, irfftn, rfftn

ESTIMATE = 64
MEASURE = 0
PATIENT = 32
EXHAUSTIVE = 8
WISDOM_ONLY = 2097152

_MAX_PLAN_CACHE = 16
_MAX_STRONG_PLAN_BYTES = 32 * 1024 * 1024
_MAX_TOTAL_PLAN_BYTES = 128 * 1024 * 1024
_MAX_WISDOM_BYTES = 4 * 1024 * 1024
_MAX_CUFFT_PLAN_CACHE = 64
_MAX_CUFFT_PLAN_CACHE_BYTES = 256 * 1024 * 1024
_plan_cache: OrderedDict[tuple, FFTPlans] = OrderedDict()
_plan_cache_bytes = 0
_weak_plan_cache: weakref.WeakValueDictionary[tuple, FFTPlans] = (
    weakref.WeakValueDictionary())
_cufft_plan_cache: OrderedDict[tuple, tuple[object, int]] = OrderedDict()
_cufft_plan_cache_bytes = 0
_plan_cache_lock = threading.RLock()


def _estimate_cufft_plan_bytes(plan, shape, nbatch: int, dtype) -> int:
    try:
        ws = getattr(plan, 'work_area', None)
        if ws is not None:
            size = getattr(ws, 'size', None)
            if size is not None:
                return int(size)
            mem = getattr(ws, 'mem', None)
            if mem is not None and hasattr(mem, 'size'):
                return int(mem.size)
    except Exception:
        pass
    itemsize = np.dtype(as_complex_dtype(dtype)).itemsize
    npts = int(shape[0]) * int(shape[1]) * int(shape[2])
    return int(nbatch) * npts * itemsize


def clear_plan_cache() -> None:
    """Clear cached CPU/GPU FFT plan references."""
    global _plan_cache_bytes, _cufft_plan_cache_bytes
    with _plan_cache_lock:
        _plan_cache.clear()
        _weak_plan_cache.clear()
        _cufft_plan_cache.clear()
        _plan_cache_bytes = 0
        _cufft_plan_cache_bytes = 0


def have_fftw() -> bool:
    """Did we compile with FFTW?"""
    return hasattr(cgpaw, 'FFTWPlan')


def export_wisdom() -> str:
    """Export current in-process FFTW wisdom as a string."""
    fn = getattr(cgpaw, 'FFTWExportWisdom', None)
    if fn is None:
        return ''
    with _plan_cache_lock:
        return fn()


def import_wisdom(wisdom: str, *,
                  max_bytes: int = _MAX_WISDOM_BYTES) -> bool:
    """Import FFTW wisdom string subject to a size cap."""
    fn = getattr(cgpaw, 'FFTWImportWisdom', None)
    if fn is None or not isinstance(wisdom, str) or not wisdom:
        return False
    if len(wisdom.encode('utf-8')) > max_bytes:
        return False
    with _plan_cache_lock:
        return bool(fn(wisdom))


def check_fft_size(n: int, factors=[2, 3, 5, 7]) -> bool:
    """Check if n is an efficient fft size.

    Efficient means that n can be factored into small primes (2, 3, 5, 7).

    >>> check_fft_size(17)
    False
    >>> check_fft_size(18)
    True
    """

    if n == 1:
        return True
    for x in factors:
        if n % x == 0:
            return check_fft_size(n // x, factors)
    return False


def get_efficient_fft_size(N: int, n=1, factors=[2, 3, 5, 7]) -> int:
    """Return smallest efficient fft size.

    Must be greater than or equal to N and divisible by n.

    >>> get_efficient_fft_size(17)
    18
    """
    N = -(-N // n) * n
    while not check_fft_size(N, factors):
        N += n
    return N


def empty(shape, dtype=float):
    """numpy.empty() equivalent with 64 byte alignment."""
    assert np.issubdtype(dtype, np.complexfloating)

    real_dtype = as_real_dtype(dtype)
    complex_dtype = as_complex_dtype(dtype)

    N = int(np.prod(shape))
    align = 64
    itemsize = real_dtype.itemsize
    a = np.empty(2 * N + align // itemsize - 1, real_dtype)
    offset = ((-a.ctypes.data) % align) // itemsize
    a = a[offset:2 * N + offset].view(complex_dtype)
    return a.reshape(shape)


def create_plans(size_c: IntVector,
                 dtype: DTypeLike,
                 flags: int = MEASURE,
                 xp: ModuleType = np,
                 blocksize: int | None = None) -> FFTPlans:
    """Create plan-objects for FFT and inverse FFT."""
    global _plan_cache_bytes
    norm_size = tuple(int(n) for n in size_c)
    norm_dtype = np.dtype(dtype)
    use_fftw = (xp is np and have_fftw() and
                get_dtype_precision(norm_dtype) != 'single')

    if use_fftw:
        npts = norm_size[0] * norm_size[1] * norm_size[2]
        if FFTWPlans._overwrite_flags is not None:
            effective_flags = FFTWPlans._overwrite_flags
        elif flags == MEASURE and (
                npts <= 4096 or (blocksize is None and npts <= 16384)):
            effective_flags = ESTIMATE
        else:
            effective_flags = flags
    else:
        effective_flags = flags

    tid = threading.get_ident()
    dev = (int(xp.cuda.runtime.getDevice())
           if (xp is not np and xp is not cpupy and not cupy_is_fake) else 0)
    key = (norm_size, norm_dtype, flags, effective_flags,
           xp, dev, tid, blocksize)

    def _insert_strong(k, p, nb: int) -> None:
        global _plan_cache_bytes
        while (_plan_cache and
               (len(_plan_cache) >= _MAX_PLAN_CACHE or
                _plan_cache_bytes + nb > _MAX_TOTAL_PLAN_BYTES)):
            ev_key, evicted = _plan_cache.popitem(last=False)
            _plan_cache_bytes = max(
                0, _plan_cache_bytes - int(evicted.tmp_Q.nbytes))
            _weak_plan_cache[ev_key] = evicted
        _plan_cache[k] = p
        _plan_cache_bytes += nb

    with _plan_cache_lock:
        plan = _plan_cache.get(key)
        if plan is not None:
            _plan_cache.move_to_end(key)
            return plan
        plan = _weak_plan_cache.get(key)
        if plan is not None:
            nbytes = int(plan.tmp_Q.nbytes)
            if (isinstance(plan, (FFTWPlans, CuPyFFTPlans)) and
                    nbytes <= _MAX_STRONG_PLAN_BYTES):
                _insert_strong(key, plan, nbytes)
            return plan

        # Create new plan while holding lock so FFTW planner calls are
        # serialized:
        if xp is not np:
            plan = CuPyFFTPlans(norm_size, norm_dtype, blocksize=blocksize)
        elif use_fftw:
            plan = FFTWPlans(norm_size, norm_dtype, effective_flags,
                             blocksize=blocksize)
        else:
            plan = NumpyFFTPlans(norm_size, norm_dtype, blocksize=blocksize)

        nbytes = int(plan.tmp_Q.nbytes)
        if (isinstance(plan, (FFTWPlans, CuPyFFTPlans)) and
                nbytes <= _MAX_STRONG_PLAN_BYTES):
            _insert_strong(key, plan, nbytes)
        else:
            _weak_plan_cache[key] = plan
        return plan


class FFTPlans:
    xp = np

    def __init__(self,
                 size_c: IntVector,
                 dtype: DTypeLike,
                 empty=empty,
                 blocksize: None | int = None):

        self.size_c = size_c
        self.shape: tuple[int, ...]
        self.blocksize = blocksize

        if np.issubdtype(dtype, np.floating):
            if blocksize is None:
                self.shape = (size_c[0], size_c[1],
                              size_c[2] // 2 + 1)
            else:
                self.shape = (blocksize, size_c[0], size_c[1],
                              size_c[2] // 2 + 1)
            self.tmp_Q = empty(self.shape, as_complex_dtype(dtype))
            # Real data with padding. NB: Numpy marks this as non-c-contiguous
            self.tmp_R = self.tmp_Q.view(dtype)[..., :, :, :size_c[2]]
        else:
            if blocksize is None:
                self.shape = tuple(size_c)
            else:
                self.shape = (blocksize, *tuple(size_c))
            self.tmp_Q = empty(self.shape, dtype)
            self.tmp_R = self.tmp_Q

    def fft(self, n: int | None = None) -> None:
        """Do FFT from ``tmp_R`` to ``tmp_Q``.

        >>> plans = create_plans([4, 1, 1], float)
        >>> plans.tmp_R[:, 0, 0] = [1, 0, 1, 0]
        >>> plans.fft()
        >>> plans.tmp_Q[:, 0, 0]
        array([2.+0.j, 0.+0.j, 2.+0.j, 0.+0.j])
        """
        raise NotImplementedError

    def ifft(self, n: int | None = None) -> None:
        """Do inverse FFT from ``tmp_Q`` to ``tmp_R``.

        >>> plans = create_plans([4, 1, 1], complex)
        >>> plans.tmp_Q[:, 0, 0] = [0, 1j, 0, 0]
        >>> plans.ifft()
        >>> plans.tmp_R[:, 0, 0]
        array([ 0.+1.j, -1.+0.j,  0.-1.j,  1.+0.j])
        """
        raise NotImplementedError

    def ifft_sphere(self, coef_nG, pw, out_nR=None):
        if coef_nG is None:
            out_nR.scatter_from(None)
            return
        if self.blocksize is None:
            n = None
            tmp_Q = self.tmp_Q
            pw.paste(coef_nG, tmp_Q, self.size_c)
        else:
            n = coef_nG.shape[0]
            assert self.blocksize >= n
            tmp_Q = self.tmp_Q[:n]
            pw.paste(coef_nG, tmp_Q, self.size_c)

        if np.issubdtype(pw.dtype, np.floating):
            if out_nR is not None:
                assert (
                    out_nR.desc.size_c[:2] == self.tmp_R.shape[-3:-1]).all()
            if self.xp is np or self.size_c[2] <= 2:
                t = tmp_Q[..., 0]
                nx, ny = (s // 2 - 1 for s in self.tmp_R.shape[-3:-1])
                t[..., 0, -ny:] = t[..., 0, ny:0:-1].conj()
                t[..., nx:0:-1, -ny:] = t[..., -nx:, ny:0:-1].conj()
                t[..., -nx:, -ny:] = t[..., nx:0:-1, ny:0:-1].conj()
                t[..., -nx:, 0] = t[..., nx:0:-1, 0].conj()

        self.ifft(n)
        if out_nR is not None:
            out_nR.scatter_from(self.tmp_R if n is None
                                else self.tmp_R[:n])

    def ifft_sphere_deriv(self, coef_nG, iG_vG, pw) -> None:
        """Directly paste ``i(G+k)_v * coef_nG`` for ``v=0,1,2`` and run
        batched inverse FFT into ``self.tmp_R[:3 * ny]``."""
        ny = coef_nG.shape[0]
        ny3 = 3 * ny
        assert self.blocksize is not None and self.blocksize >= ny3
        tmp_Q = self.tmp_Q[:ny3]
        amended = pw.paste_deriv(coef_nG, iG_vG, tmp_Q, self.size_c)
        if not amended and np.issubdtype(pw.dtype, np.floating):
            if self.xp is np or self.size_c[2] <= 2:
                t = tmp_Q[..., 0]
                nx, ny_f = (s // 2 - 1 for s in self.tmp_R.shape[-3:-1])
                t[..., 0, -ny_f:] = t[..., 0, ny_f:0:-1].conj()
                t[..., nx:0:-1, -ny_f:] = t[..., -nx:, ny_f:0:-1].conj()
                t[..., -nx:, -ny_f:] = t[..., nx:0:-1, ny_f:0:-1].conj()
                t[..., -nx:, 0] = t[..., nx:0:-1, 0].conj()
        self.ifft(ny3)

    def fft_sphere(self, in_nR, pw):
        self.tmp_R[:] = in_nR
        self.fft()
        coefs = pw.cut(self.tmp_Q) * (self.blocksize or 1.0) / self.tmp_R.size
        return coefs


class FFTWPlans(FFTPlans):
    # The test suite likes to override the FFTW flags since methods
    # like MEASURE are not guaranteed reproducible.
    _overwrite_flags = None

    """FFTW3 3d transforms."""
    def __init__(self, size_c, dtype, flags=MEASURE,
                 blocksize: int | None = None):
        if not have_fftw():
            raise ImportError('Not compiled with FFTW.')
        super().__init__(size_c, dtype, blocksize=blocksize)
        if self._overwrite_flags is not None:
            flags = self._overwrite_flags
        self._flags = flags
        self._fftplan: int | None = None
        self._ifftplan: int | None = None
        self._subplans_fft: dict[int, int] = {}
        self._subplans_ifft: dict[int, int] = {}
        self._pruned_pw_plans: OrderedDict[
            tuple[int, bool], tuple[np.ndarray, int]] = OrderedDict()
        self._pruned_pw_max = 32

        assert self.tmp_R.dtype != np.complex64
        assert self.tmp_R.dtype != np.float32

    def _ensure_fftplan(self, preserve_buffers: bool = True) -> int:
        plan = self._fftplan
        if plan is None:
            with _plan_cache_lock:
                plan = self._fftplan
                if plan is None:
                    # Save full tmp_Q backing buffer (covers both tmp_R and
                    # real-transform padding) when MEASURE may overwrite it.
                    saved = (self.tmp_Q.copy()
                             if (preserve_buffers
                                 and not (self._flags & ESTIMATE))
                             else None)
                    try:
                        plan = cgpaw.FFTWPlan(
                            self.tmp_R, self.tmp_Q, -1, self._flags)
                    finally:
                        if saved is not None:
                            self.tmp_Q[:] = saved
                    if not plan:
                        raise RuntimeError(
                            'FFTW failed to create forward plan.')
                    self._fftplan = plan
        return plan

    def _ensure_ifftplan(self, preserve_buffers: bool = True) -> int:
        plan = self._ifftplan
        if plan is None:
            with _plan_cache_lock:
                plan = self._ifftplan
                if plan is None:
                    saved = (self.tmp_Q.copy()
                             if (preserve_buffers
                                 and not (self._flags & ESTIMATE))
                             else None)
                    try:
                        plan = cgpaw.FFTWPlan(
                            self.tmp_Q, self.tmp_R, 1, self._flags)
                    finally:
                        if saved is not None:
                            self.tmp_Q[:] = saved
                    if not plan:
                        raise RuntimeError(
                            'FFTW failed to create inverse plan.')
                    self._ifftplan = plan
        return plan

    def _get_subplan_fft(self, n: int) -> int:
        plan = self._subplans_fft.get(n)
        if plan is None:
            assert self.blocksize is not None and 0 < n < self.blocksize
            with _plan_cache_lock:
                plan = self._subplans_fft.get(n)
                if plan is None:
                    # FFTW_ESTIMATE does not overwrite input/output arrays.
                    plan = cgpaw.FFTWPlan(
                        self.tmp_R[:n], self.tmp_Q[:n], -1, ESTIMATE)
                    if not plan:
                        raise RuntimeError(
                            'FFTW failed to create forward subplan.')
                    self._subplans_fft[n] = plan
        return plan

    def _get_subplan_ifft(self, n: int) -> int:
        plan = self._subplans_ifft.get(n)
        if plan is None:
            assert self.blocksize is not None and 0 < n < self.blocksize
            with _plan_cache_lock:
                plan = self._subplans_ifft.get(n)
                if plan is None:
                    # FFTW_ESTIMATE does not overwrite input/output arrays.
                    plan = cgpaw.FFTWPlan(
                        self.tmp_Q[:n], self.tmp_R[:n], 1, ESTIMATE)
                    if not plan:
                        raise RuntimeError(
                            'FFTW failed to create inverse subplan.')
                    self._subplans_ifft[n] = plan
        return plan

    def _get_subplan(self, n: int) -> tuple[int, int]:
        return (self._get_subplan_fft(n), self._get_subplan_ifft(n))

    def fft(self, n: int | None = None):
        if n is None or self.blocksize is None or n == self.blocksize:
            plan = self._fftplan
            if plan is None:
                plan = self._ensure_fftplan(preserve_buffers=True)
            cgpaw.FFTWExecute(plan)
        else:
            cgpaw.FFTWExecute(self._get_subplan_fft(n))

    def ifft(self, n: int | None = None):
        if n is None or self.blocksize is None or n == self.blocksize:
            plan = self._ifftplan
            if plan is None:
                plan = self._ensure_ifftplan(preserve_buffers=True)
            cgpaw.FFTWExecute(plan)
        else:
            cgpaw.FFTWExecute(self._get_subplan_ifft(n))

    def _get_pruned_pw_plan(self, Q_G: np.ndarray, is_real: bool) -> int:
        if not hasattr(cgpaw, 'FFTWPrunedPWPlan'):
            return 0
        key = (id(Q_G), bool(is_real))
        entry = self._pruned_pw_plans.get(key)
        if entry is not None and entry[0] is Q_G:
            self._pruned_pw_plans.move_to_end(key)
            return entry[1]
        N0, N1, N2 = (int(s) for s in self.size_c)
        with _plan_cache_lock:
            entry = self._pruned_pw_plans.get(key)
            if entry is not None and entry[0] is Q_G:
                self._pruned_pw_plans.move_to_end(key)
                return entry[1]
            handle = int(cgpaw.FFTWPrunedPWPlan(
                Q_G, N0, N1, N2, int(is_real), self._flags))
            old = self._pruned_pw_plans.pop(key, None)
            if old is not None and old[1]:
                cgpaw.FFTWPrunedPWDestroy(old[1])
            self._pruned_pw_plans[key] = (Q_G, handle)
            while len(self._pruned_pw_plans) > self._pruned_pw_max:
                _, (_, old_h) = self._pruned_pw_plans.popitem(last=False)
                if old_h:
                    cgpaw.FFTWPrunedPWDestroy(old_h)
            return handle

    def apply_local_potential(self, psit_bG, out_bG, Q_G, ekin_G, vt_R,
                              is_real: bool, batched: bool = False,
                              pruned: bool = True) -> None:
        if (pruned and psit_bG.ndim in (1, 2) and
                (psit_bG.ndim == 1 or psit_bG.shape[0] > 0)):
            pplan = self._get_pruned_pw_plan(Q_G, is_real)
            if pplan:
                cgpaw.FFTWPrunedPWApply(
                    pplan, psit_bG, out_bG, ekin_G, vt_R)
                return
        if not batched or psit_bG.ndim != 2:
            if self.blocksize is None or self.blocksize == 1:
                fftplan = self._ensure_fftplan(preserve_buffers=False)
                ifftplan = self._ensure_ifftplan(preserve_buffers=False)
            else:
                fftplan, ifftplan = self._get_subplan(1)
            cgpaw.FFTWExecute(ifftplan, fftplan, psit_bG, out_bG, Q_G, ekin_G,
                              vt_R, self.tmp_Q, int(is_real), 0)
            return

        ny = psit_bG.shape[0]
        if ny == 0:
            return
        if self.blocksize is None or self.blocksize == 1:
            fftplan = self._ensure_fftplan(preserve_buffers=False)
            ifftplan = self._ensure_ifftplan(preserve_buffers=False)
            cgpaw.FFTWExecute(ifftplan, fftplan,
                              psit_bG, out_bG, Q_G, ekin_G,
                              vt_R, self.tmp_Q, int(is_real), 0)
            return
        if ny > self.blocksize:
            for start in range(0, ny, self.blocksize):
                end = min(start + self.blocksize, ny)
                self.apply_local_potential(
                    psit_bG[start:end], out_bG[start:end], Q_G, ekin_G,
                    vt_R, is_real, batched=True)
            return
        if ny == self.blocksize:
            fftplan = self._ensure_fftplan(preserve_buffers=False)
            ifftplan = self._ensure_ifftplan(preserve_buffers=False)
        else:
            fftplan, ifftplan = self._get_subplan(ny)
        cgpaw.FFTWExecute(ifftplan, fftplan, psit_bG, out_bG, Q_G, ekin_G,
                          vt_R, self.tmp_Q, int(is_real), 1)

    def abs_square(self, a_bG, Q_G, weights, out_R,
                   is_real: bool, batched: bool = False) -> None:
        if not batched or a_bG.ndim != 2:
            if self.blocksize is None or self.blocksize == 1:
                ifftplan = self._ensure_ifftplan(preserve_buffers=False)
            else:
                ifftplan = self._get_subplan_ifft(1)
            cgpaw.FFTWExecute(ifftplan, a_bG, Q_G, weights, self.tmp_Q, out_R,
                              int(is_real), 0)
            return

        ny = a_bG.shape[0]
        if ny == 0:
            return
        if self.blocksize is None or self.blocksize == 1:
            ifftplan = self._ensure_ifftplan(preserve_buffers=False)
            cgpaw.FFTWExecute(ifftplan, a_bG, Q_G, weights, self.tmp_Q,
                              out_R, int(is_real), 0)
            return
        if ny > self.blocksize:
            for start in range(0, ny, self.blocksize):
                end = min(start + self.blocksize, ny)
                self.abs_square(a_bG[start:end], Q_G, weights[start:end],
                                out_R, is_real, batched=True)
            return
        if ny == self.blocksize:
            ifftplan = self._ensure_ifftplan(preserve_buffers=False)
        else:
            ifftplan = self._get_subplan_ifft(ny)
        cgpaw.FFTWExecute(ifftplan, a_bG, Q_G, weights, self.tmp_Q, out_R,
                          int(is_real), 1)

    def __del__(self):
        # Attributes will not exist if execution stops during FFTW planning
        fp = getattr(self, '_fftplan', None)
        if fp is not None:
            cgpaw.FFTWDestroy(fp)
        ip = getattr(self, '_ifftplan', None)
        if ip is not None:
            cgpaw.FFTWDestroy(ip)
        for p in getattr(self, '_subplans_fft', {}).values():
            if p is not None:
                cgpaw.FFTWDestroy(p)
        for p in getattr(self, '_subplans_ifft', {}).values():
            if p is not None:
                cgpaw.FFTWDestroy(p)
        pruned_plans = getattr(self, '_pruned_pw_plans', None)
        if pruned_plans:
            destroy = getattr(cgpaw, 'FFTWPrunedPWDestroy', None)
            if destroy is not None:
                with _plan_cache_lock:
                    for _, h in pruned_plans.values():
                        if h:
                            destroy(h)
                    pruned_plans.clear()
            else:
                pruned_plans.clear()


class NumpyFFTPlans(FFTPlans):
    """Numpy fallback."""
    def fft(self, n: int | None = None):
        if n is None or self.blocksize is None or n == self.blocksize:
            tmp_R, tmp_Q = self.tmp_R, self.tmp_Q
        else:
            tmp_R, tmp_Q = self.tmp_R[:n], self.tmp_Q[:n]
        if np.issubdtype(tmp_R.dtype, np.floating):
            tmp_Q[:] = rfftn(tmp_R, axes=(-3, -2, -1),
                             overwrite_x=True)
        else:
            tmp_Q[:] = fftn(tmp_R, axes=(-3, -2, -1),
                            overwrite_x=True)

    def ifft(self, n: int | None = None):
        if n is None or self.blocksize is None or n == self.blocksize:
            tmp_R, tmp_Q = self.tmp_R, self.tmp_Q
        else:
            tmp_R, tmp_Q = self.tmp_R[:n], self.tmp_Q[:n]
        if np.issubdtype(tmp_R.dtype, np.floating):
            tmp_R[:] = irfftn(tmp_Q, tmp_R.shape[-3:],
                              norm='forward', overwrite_x=True)
        else:
            tmp_R[:] = ifftn(tmp_Q, tmp_R.shape[-3:],
                             norm='forward', overwrite_x=True)


def rfftn_patch(tmp_R):
    from gpaw.gpu import cupyx
    return cupyx.scipy.fft.fftn(
        tmp_R, axes=(-3, -2, -1))[..., :tmp_R.shape[-1] // 2 + 1]


def irfftn_patch(B, shape):
    import cupy as xp
    from gpaw.gpu import cupyx
    A = xp.empty(shape, dtype=as_complex_dtype(B.dtype))
    A[..., :B.shape[-1]] = B
    n_neg = shape[-1] - B.shape[-1]
    if n_neg > 0:
        inv_ind1 = xp.arange(B.shape[-3])
        if B.shape[-3] > 1:
            inv_ind1[1:] = B.shape[-3] - inv_ind1[1:]
        inv_ind2 = xp.arange(B.shape[-2])
        if B.shape[-2] > 1:
            inv_ind2[1:] = B.shape[-2] - inv_ind2[1:]
        inv_ind3 = xp.arange(n_neg, 0, -1)
        A[..., B.shape[-1]:] = B[
            ..., inv_ind1[:, None, None], inv_ind2[None, :, None],
            inv_ind3[None, None, :]].conj()
    return cupyx.scipy.fft.ifftn(A, axes=(-3, -2, -1)).real


class CuPyFFTPlans(FFTPlans):
    def __init__(self,
                 size_c: IntVector,
                 dtype: DTypeLike,
                 blocksize: int | None = None):
        from gpaw.gpu import cupy as cp, cupyx
        self.dtype = np.dtype(dtype)
        super().__init__(size_c, dtype, empty=cp.empty,
                         blocksize=blocksize)
        self.xp = cp
        self._cupyx = cupyx
        self._cufft_plans: dict[tuple, object] = {}
        self._fast_fft_plans: dict[int, object] = {}
        self._fast_ifft_plans: dict[int, object] = {}
        self._use_cufft_plan = (not cupy_is_fake and not is_hip)
        self._cufft = None
        self._cufft_forward = -1
        self._cufft_inverse = 1
        if self._use_cufft_plan:
            try:
                from cupy.cuda import cufft
                self._cufft = cufft
                self._cufft_forward = cufft.CUFFT_FORWARD
                self._cufft_inverse = cufft.CUFFT_INVERSE
            except Exception:
                self._use_cufft_plan = False
        self._size_tuple = tuple(int(s) for s in self.size_c)
        self._has_positive_size = all(s > 0 for s in self._size_tuple)
        self._orig_tmp_R = self.tmp_R
        self._orig_tmp_Q = self.tmp_Q
        self._r_strides = self.tmp_R.strides
        self._q_strides = self.tmp_Q.strides
        self._r_dtype = self.tmp_R.dtype
        self._q_dtype = self.tmp_Q.dtype

    def _get_cufft_plan(self, nbatch: int, direction: str, tmp_R, tmp_Q):
        if (not self._use_cufft_plan or nbatch <= 0 or
                not self._has_positive_size):
            return None
        cufft = self._cufft
        if cufft is None:
            self._use_cufft_plan = False
            return None

        default_layout = (
            tmp_R.strides == self._r_strides and
            tmp_Q.strides == self._q_strides and
            tmp_R.dtype == self._r_dtype and
            tmp_Q.dtype == self._q_dtype)
        if default_layout:
            key: tuple = (nbatch, direction)
        else:
            key = (nbatch, direction, tmp_R.strides, tmp_Q.strides,
                   tmp_R.dtype, tmp_Q.dtype)
        plan = self._cufft_plans.get(key)
        if plan is not None:
            if default_layout:
                if direction == 'fft':
                    self._fast_fft_plans[nbatch] = plan
                else:
                    self._fast_ifft_plans[nbatch] = plan
            return plan

        global _cufft_plan_cache_bytes
        shape = self._size_tuple
        is_real = np.issubdtype(tmp_R.dtype, np.floating)
        try:
            dev = int(self.xp.cuda.runtime.getDevice())
            if not is_real:
                if not (tmp_R.flags.c_contiguous and tmp_Q.flags.c_contiguous):
                    return None
                npts = shape[0] * shape[1] * shape[2]
                fft_type = (cufft.CUFFT_Z2Z
                            if tmp_R.dtype == np.complex128
                            else cufft.CUFFT_C2C)
                global_key: tuple = (
                    dev, shape, shape, 1, npts, shape, 1, npts,
                    fft_type, nbatch, None)
                with _plan_cache_lock:
                    cached = _cufft_plan_cache.get(global_key)
                    if cached is not None:
                        _cufft_plan_cache.move_to_end(global_key)
                        plan = cached[0]
                    else:
                        plan = None
                if plan is None:
                    plan = cufft.PlanNd(
                        shape, shape, 1, npts,
                        shape, 1, npts,
                        fft_type, nbatch, 'C', -1, None)
                    est_bytes = _estimate_cufft_plan_bytes(
                        plan, shape, nbatch, tmp_R.dtype)
                    if est_bytes <= _MAX_CUFFT_PLAN_CACHE_BYTES:
                        with _plan_cache_lock:
                            prev = _cufft_plan_cache.pop(global_key, None)
                            if prev is not None:
                                _cufft_plan_cache_bytes = max(
                                    0, _cufft_plan_cache_bytes - prev[1])
                            _cufft_plan_cache[global_key] = (plan, est_bytes)
                            _cufft_plan_cache_bytes += est_bytes
                            while (_cufft_plan_cache and (
                                    len(_cufft_plan_cache)
                                    > _MAX_CUFFT_PLAN_CACHE
                                    or _cufft_plan_cache_bytes
                                    > _MAX_CUFFT_PLAN_CACHE_BYTES)):
                                _, (_, evicted_b) = _cufft_plan_cache.popitem(
                                    last=False)
                                _cufft_plan_cache_bytes = max(
                                    0, _cufft_plan_cache_bytes - evicted_b)
            else:
                itemsize = tmp_R.dtype.itemsize
                if (not tmp_Q.flags.c_contiguous or
                        tmp_R.strides[-1] != itemsize or
                        tmp_R.strides[-2] % itemsize != 0):
                    return None
                row_stride = tmp_R.strides[-2] // itemsize
                if tmp_R.strides[-3] != shape[1] * tmp_R.strides[-2]:
                    return None
                if (nbatch > 1 and
                        tmp_R.strides[0] != shape[0] * tmp_R.strides[-3]):
                    return None
                r_embed = (shape[0], shape[1], row_stride)
                r_dist = shape[0] * shape[1] * row_stride
                q_embed = (shape[0], shape[1], shape[2] // 2 + 1)
                q_dist = shape[0] * shape[1] * (shape[2] // 2 + 1)
                if direction == 'fft':
                    fft_type = (cufft.CUFFT_D2Z
                                if tmp_R.dtype == np.float64
                                else cufft.CUFFT_R2C)
                    in_embed, in_dist = r_embed, r_dist
                    out_embed, out_dist = q_embed, q_dist
                else:
                    fft_type = (cufft.CUFFT_Z2D
                                if tmp_R.dtype == np.float64
                                else cufft.CUFFT_C2R)
                    in_embed, in_dist = q_embed, q_dist
                    out_embed, out_dist = r_embed, r_dist
                global_key = (
                    dev, shape, in_embed, 1, in_dist, out_embed, 1, out_dist,
                    fft_type, nbatch, shape[2])
                with _plan_cache_lock:
                    cached = _cufft_plan_cache.get(global_key)
                    if cached is not None:
                        _cufft_plan_cache.move_to_end(global_key)
                        plan = cached[0]
                    else:
                        plan = None
                if plan is None:
                    plan = cufft.PlanNd(
                        shape, in_embed, 1, in_dist,
                        out_embed, 1, out_dist,
                        fft_type, nbatch, 'C', -1, shape[2])
                    est_bytes = _estimate_cufft_plan_bytes(
                        plan, shape, nbatch, tmp_R.dtype)
                    if est_bytes <= _MAX_CUFFT_PLAN_CACHE_BYTES:
                        with _plan_cache_lock:
                            prev = _cufft_plan_cache.pop(global_key, None)
                            if prev is not None:
                                _cufft_plan_cache_bytes = max(
                                    0, _cufft_plan_cache_bytes - prev[1])
                            _cufft_plan_cache[global_key] = (plan, est_bytes)
                            _cufft_plan_cache_bytes += est_bytes
                            while (_cufft_plan_cache and (
                                    len(_cufft_plan_cache)
                                    > _MAX_CUFFT_PLAN_CACHE
                                    or _cufft_plan_cache_bytes
                                    > _MAX_CUFFT_PLAN_CACHE_BYTES)):
                                _, (_, evicted_b) = _cufft_plan_cache.popitem(
                                    last=False)
                                _cufft_plan_cache_bytes = max(
                                    0, _cufft_plan_cache_bytes - evicted_b)
        except Exception:
            self._use_cufft_plan = False
            return None

        self._cufft_plans[key] = plan
        if default_layout:
            if direction == 'fft':
                self._fast_fft_plans[nbatch] = plan
            else:
                self._fast_ifft_plans[nbatch] = plan
        return plan

    def fft(self, n: int | None = None):
        if n is None or self.blocksize is None or n == self.blocksize:
            tmp_R, tmp_Q = self.tmp_R, self.tmp_Q
            nbatch = self.blocksize or 1
        else:
            tmp_R, tmp_Q = self.tmp_R[:n], self.tmp_Q[:n]
            nbatch = n
        if nbatch == 0:
            return
        if (self._use_cufft_plan and
                self.tmp_R is self._orig_tmp_R and
                self.tmp_Q is self._orig_tmp_Q):
            plan = self._fast_fft_plans.get(nbatch)
            if plan is not None:
                plan.fft(tmp_R, tmp_Q, self._cufft_forward)
                return
        plan = self._get_cufft_plan(nbatch, 'fft', tmp_R, tmp_Q)
        if plan is not None:
            plan.fft(tmp_R, tmp_Q, self._cufft_forward)
            return
        cupyx = self._cupyx
        if np.issubdtype(tmp_R.dtype, np.floating):
            if is_hip:
                tmp_Q[:] = rfftn_patch(tmp_R)
            else:
                tmp_Q[:] = cupyx.scipy.fft.rfftn(
                    tmp_R, axes=(-3, -2, -1), overwrite_x=True)
        else:
            tmp_Q[:] = cupyx.scipy.fft.fftn(
                tmp_R, axes=(-3, -2, -1), overwrite_x=True)

    def ifft(self, n: int | None = None):
        if n is None or self.blocksize is None or n == self.blocksize:
            tmp_R, tmp_Q = self.tmp_R, self.tmp_Q
            nbatch = self.blocksize or 1
        else:
            tmp_R, tmp_Q = self.tmp_R[:n], self.tmp_Q[:n]
            nbatch = n
        if nbatch == 0:
            return
        if (self._use_cufft_plan and
                self.tmp_R is self._orig_tmp_R and
                self.tmp_Q is self._orig_tmp_Q):
            plan = self._fast_ifft_plans.get(nbatch)
            if plan is not None:
                plan.fft(tmp_Q, tmp_R, self._cufft_inverse)
                return
        plan = self._get_cufft_plan(nbatch, 'ifft', tmp_R, tmp_Q)
        if plan is not None:
            plan.fft(tmp_Q, tmp_R, self._cufft_inverse)
            return
        cupyx = self._cupyx
        if np.issubdtype(tmp_R.dtype, np.floating):
            if is_hip:
                tmp_R[:] = irfftn_patch(
                    tmp_Q, tmp_R.shape) * (tmp_R.size // nbatch)
            else:
                tmp_R[:] = cupyx.scipy.fft.irfftn(
                    tmp_Q, tmp_R.shape[-3:],
                    norm='forward', axes=(-3, -2, -1), overwrite_x=True)
        else:
            tmp_R[:] = cupyx.scipy.fft.ifftn(
                tmp_Q, tmp_R.shape[-3:],
                norm='forward', axes=(-3, -2, -1), overwrite_x=True)
