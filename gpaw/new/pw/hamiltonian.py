from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import weakref

import numpy as np

from gpaw.fftw import FFTWPlans, MEASURE
from gpaw.core.arrays import XArray
from gpaw.core.plane_waves import PWArray, PWDesc
from gpaw.core.uniform_grid import UGArray
from gpaw.gpu import cpupy, cupy as cp, cupy_is_fake
from gpaw.new import trace, zips
from gpaw.new.c import pw_precond
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.utilities import as_complex_dtype, as_real_dtype

_PW_CACHE_MAXSIZE = 512
_GPU_PW_APPLY_VT_KERNEL = None
_GPU_PW_APPLY_VT_OUT_KERNEL = None
_GPU_PW_PRECOND_KERNEL = None
_GPU_SPINOR_POT_KERNEL = None
_GPU_SPINOR_POT_INPLACE_KERNEL = None
_GPU_PW_MGGA_ACCUM_KERNEL = None
_GPU_PW_MGGA_OVERWRITE_KERNEL = None


def _get_gpu_pw_mgga_accum_kernel():
    global _GPU_PW_MGGA_ACCUM_KERNEL
    if _GPU_PW_MGGA_ACCUM_KERNEL is None:
        _GPU_PW_MGGA_ACCUM_KERNEL = cp.ElementwiseKernel(
            'raw C tmp_q, raw int32 q_g, raw C ig_v, '
            'int64 ny, int64 ng, int64 nq, float64 coef',
            'C out',
            'const long long b = i / ng;'
            'const long long g = i - b * ng;'
            'const long long q = q_g[g];'
            'const long long base = b * nq + q;'
            'const long long stride = ny * nq;'
            'const C acc = tmp_q[base] * ig_v[g]'
            ' + tmp_q[base + stride] * ig_v[ng + g]'
            ' + tmp_q[base + 2 * stride] * ig_v[2 * ng + g];'
            'out = out + acc * static_cast<typename C::value_type>(coef);',
            'gpaw_pw_mgga_accum')
    return _GPU_PW_MGGA_ACCUM_KERNEL


def _get_gpu_pw_mgga_overwrite_kernel():
    global _GPU_PW_MGGA_OVERWRITE_KERNEL
    if _GPU_PW_MGGA_OVERWRITE_KERNEL is None:
        _GPU_PW_MGGA_OVERWRITE_KERNEL = cp.ElementwiseKernel(
            'raw C tmp_q, raw int32 q_g, raw C ig_v, '
            'int64 ny, int64 ng, int64 nq, float64 coef',
            'C out',
            'const long long b = i / ng;'
            'const long long g = i - b * ng;'
            'const long long q = q_g[g];'
            'const long long base = b * nq + q;'
            'const long long stride = ny * nq;'
            'const C acc = tmp_q[base] * ig_v[g]'
            ' + tmp_q[base + stride] * ig_v[ng + g]'
            ' + tmp_q[base + 2 * stride] * ig_v[2 * ng + g];'
            'out = acc * static_cast<typename C::value_type>(coef);',
            'gpaw_pw_mgga_overwrite')
    return _GPU_PW_MGGA_OVERWRITE_KERNEL


def _get_gpu_pw_apply_vt_kernel():
    global _GPU_PW_APPLY_VT_KERNEL
    if _GPU_PW_APPLY_VT_KERNEL is None:
        _GPU_PW_APPLY_VT_KERNEL = cp.ElementwiseKernel(
            'raw C tmp_q, raw int32 q_g, raw R e_kin, '
            'int64 ng, int64 nq, R scale',
            'C psit',
            'const long long b = i / ng;'
            'const long long g = i - b * ng;'
            'psit = psit * e_kin[g] + tmp_q[b * nq + q_g[g]] * scale;',
            'gpaw_pw_apply_vt')
    return _GPU_PW_APPLY_VT_KERNEL


def _get_gpu_pw_apply_vt_out_kernel():
    global _GPU_PW_APPLY_VT_OUT_KERNEL
    if _GPU_PW_APPLY_VT_OUT_KERNEL is None:
        _GPU_PW_APPLY_VT_OUT_KERNEL = cp.ElementwiseKernel(
            'C in_psit, raw C tmp_q, raw int32 q_g, raw R e_kin, '
            'int64 ng, int64 nq, R scale',
            'C out_psit',
            'const long long b = i / ng;'
            'const long long g = i - b * ng;'
            'out_psit = in_psit * e_kin[g] + tmp_q[b * nq + q_g[g]] * scale;',
            'gpaw_pw_apply_vt_out')
    return _GPU_PW_APPLY_VT_OUT_KERNEL


def _get_gpu_pw_precond_kernel():
    global _GPU_PW_PRECOND_KERNEL
    if _GPU_PW_PRECOND_KERNEL is None:
        _GPU_PW_PRECOND_KERNEL = cp.ElementwiseKernel(
            'raw R ekin, raw R ekin_g, C residual, int64 ng',
            'C out',
            'const long long b = i / ng;'
            'const long long g = i - b * ng;'
            'const R ek = ekin[b];'
            'const R x = (R(2) / R(3)) * ekin_g[g] / ek;'
            'const R a = R(27) + x * (R(18) + x * (R(12) + x * R(8)));'
            'const R xx = x * x;'
            'out = (R(-4) / (R(3) * ek) * a / (a + R(16) * xx * xx)) * '
            'residual;',
            'gpaw_pw_precond')
    return _GPU_PW_PRECOND_KERNEL


def _get_gpu_spinor_pot_kernel():
    global _GPU_SPINOR_POT_KERNEL
    if _GPU_SPINOR_POT_KERNEL is None:
        _GPU_SPINOR_POT_KERNEL = cp.ElementwiseKernel(
            'C a, C b, R v, R x, R y, R z',
            'C out0, C out1',
            'const C iy = C(R(0), y);'
            'out0 = a * (v + z) + b * (x - iy);'
            'out1 = a * (x + iy) + b * (v - z);',
            'gpaw_spinor_apply_vt')
    return _GPU_SPINOR_POT_KERNEL


_ORIG_GPU_SPINOR_POT_KERNEL = _get_gpu_spinor_pot_kernel


def _get_gpu_spinor_pot_inplace_kernel():
    global _GPU_SPINOR_POT_INPLACE_KERNEL
    if _GPU_SPINOR_POT_INPLACE_KERNEL is None:
        _GPU_SPINOR_POT_INPLACE_KERNEL = cp.ElementwiseKernel(
            'C a_in, C b_in, raw R v, raw R x, raw R y, raw R z, int64 nr',
            'C a_out, C b_out',
            'const long long r = i % nr;'
            'const R vr = v[r];'
            'const R xr = x[r];'
            'const R yr = y[r];'
            'const R zr = z[r];'
            'const C a = a_in;'
            'const C b = b_in;'
            'const C iy = C(R(0), yr);'
            'a_out = a * (vr + zr) + b * (xr - iy);'
            'b_out = a * (xr + iy) + b * (vr - zr);',
            'gpaw_spinor_apply_vt_inplace')
    return _GPU_SPINOR_POT_INPLACE_KERNEL


def _gpu_free_vram_bytes(xp) -> int:
    """Return available GPU VRAM in bytes (4 GiB fallback if unavailable)."""
    try:
        free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
        return max(256 * 1024**2, int(free_bytes))
    except Exception:
        return 4 * 1024**3


class PWHamiltonian(Hamiltonian):
    def __init__(self, grid, dtype, xp=np, blocksize: None | int = None):
        if blocksize is None:
            if xp is np:
                blocksize = 1
            else:
                bytes_per_grid = max(
                    1, int(np.prod(grid.size_c)) * np.dtype(dtype).itemsize)
                gpu_fft_budget = min(
                    1024 * 1024**2,
                    max(256 * 1024**2, _gpu_free_vram_bytes(xp) // 16))
                blocksize = max(1, min(16, gpu_fft_budget // bytes_per_grid))
                if grid.comm.size > 1:
                    blocksize = max(1, int(grid.comm.min_scalar(blocksize)))
        self.blocksize = blocksize
        self.grid = grid
        self.grid_local = grid.new(comm=None, dtype=dtype)
        self._xp = xp
        self._plan = None

        # It's a bit too expensive to create all the local PW-descriptors
        # for all the k-points every time we apply the Hamiltonian, so we
        # cache them:
        self.pw_cache: OrderedDict[tuple, tuple[PWDesc, object, object]] = (
            OrderedDict())
        self._pw_fast_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary())
        self._psit_xG_buf = None
        self._mgga_plan = None
        self._mgga_plan_key = None
        self._mgga_tmp_buf = None
        self._mgga_out_buf = None
        self._mgga_pw_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._mgga_pw_fast_cache: weakref.WeakKeyDictionary = (
            weakref.WeakKeyDictionary())
        self._vt_gather_cache: list[tuple[object, tuple, UGArray, object]] = []
        self._dedtaut_gather_cache: list[
            tuple[object, tuple, UGArray, object]] = []

    def _gather_ug_cached(
            self,
            ug_R: UGArray,
            cache: list[tuple[object, tuple, UGArray, object]]) -> UGArray:
        comm = ug_R.desc.comm
        if comm.size == 1:
            return ug_R
        xp = ug_R.xp
        if xp is not np and not cupy_is_fake and hasattr(xp, 'cuda'):
            device_id = int(xp.cuda.Device().id)
        else:
            device_id = 0
        ug_key = (
            id(xp),
            device_id,
            tuple(int(s) for s in ug_R.desc.size_c),
            tuple(int(s) for s in ug_R.desc.parsize_c),
            tuple(tuple(int(x) for x in d) for d in ug_R.desc.decomp_cp),
            ug_R.data.dtype)
        matched_idx = -1
        ug_data = ug_R.data
        for idx, (c_comm, c_key, _c_ug, c_local) in enumerate(cache):
            if (c_comm is comm and c_key == ug_key and
                    c_local.shape == ug_data.shape):
                if xp is np:
                    same = np.array_equal(c_local, ug_data)
                else:
                    same = bool((c_local == ug_data).all())
                if same:
                    matched_idx = idx
                    break
        state = np.array([matched_idx, -matched_idx], dtype=int)
        comm.min(state)
        if state[0] >= 0 and state[0] == -state[1]:
            hit_idx = int(state[0])
            entry = cache.pop(hit_idx)
            cache.insert(0, entry)
            return entry[2]
        ug_full = ug_R.gather(broadcast=True)
        local_view = None
        for r, block in enumerate(ug_R.desc.blocks(ug_full.data)):
            if r == comm.rank:
                local_view = block
                break
        assert local_view is not None
        if ug_full.data.nbytes <= 256 * 1024 * 1024:
            cache.insert(0, (comm, ug_key, ug_full, local_view))
            if len(cache) > 2:
                cache.pop()
        return ug_full

    def _gather_vt_cached(self, vt_R: UGArray) -> UGArray:
        return self._gather_ug_cached(vt_R, self._vt_gather_cache)

    def _get_mgga_pw_data(self, pw: PWDesc, q_shape: tuple[int, ...],
                          data_dtype, xp):
        fast = self._mgga_pw_fast_cache.get(pw)
        if fast is not None and fast[0] == (q_shape, data_dtype, xp):
            return fast[1]
        key = (tuple(float(k) for k in pw.kpt_c),
               float(pw.ecut),
               pw.dtype,
               tuple(int(s) for s in q_shape),
               data_dtype,
               xp)
        cached = self._mgga_pw_cache.get(key)
        if cached is None:
            pw_local = pw if pw.comm.size == 1 else pw.new(comm=None)
            Q_G = pw_local.indices(q_shape, gpu=(xp is not np))
            Gplusk1_Gv = pw_local.reciprocal_vectors(xp)
            iG_vG = xp.ascontiguousarray(
                xp.asarray(1j * Gplusk1_Gv.T, dtype=data_dtype))
            cached = (pw_local, Q_G, iG_vG)
            self._mgga_pw_cache[key] = cached
            if len(self._mgga_pw_cache) > _PW_CACHE_MAXSIZE:
                self._mgga_pw_cache.popitem(last=False)
        else:
            self._mgga_pw_cache.move_to_end(key)
        self._mgga_pw_fast_cache[pw] = ((q_shape, data_dtype, xp), cached)
        return cached

    @property
    def plan(self):
        if self._plan is None:
            self._plan = self.grid_local.fft_plans(xp=self._xp,
                                                   blocksize=self.blocksize,
                                                   flags=MEASURE)
        return self._plan

    @plan.setter
    def plan(self, value):
        self._plan = value

    @trace
    def apply_local_potential(self,
                              vt_R: UGArray,
                              psit_nG: XArray,
                              out: XArray) -> None:
        assert isinstance(psit_nG, PWArray)
        assert isinstance(out, PWArray)
        out_nG = out
        xp = psit_nG.xp
        pw = psit_nG.desc
        vt_R = self._gather_vt_cached(vt_R)

        plan = self.plan
        tmp_R = plan.tmp_R
        tmp_Q = plan.tmp_Q
        q_shape = tmp_Q.shape[-3:]
        fast = self._pw_fast_cache.get(pw)
        if fast is not None and fast[0] == q_shape:
            pw_local, e_kin_G, Q_G = fast[1]
        else:
            key = (tuple(float(k) for k in pw.kpt_c),
                   float(pw.ecut),
                   pw.dtype,
                   tuple(int(s) for s in q_shape))
            cached = self.pw_cache.get(key)
            if cached is None:
                pw_local = pw if pw.comm.size == 1 else pw.new(comm=None)
                e_kin_G = pw_local.ekin_G_xp(
                    xp, as_real_dtype(pw_local.dtype), scale=1.0)
                Q_G = pw_local.indices(q_shape, gpu=(xp is not np))
                cached = (pw_local, e_kin_G, Q_G)
                self.pw_cache[key] = cached
                if len(self.pw_cache) > _PW_CACHE_MAXSIZE:
                    self.pw_cache.popitem(last=False)
            else:
                self.pw_cache.move_to_end(key)
                pw_local, e_kin_G, Q_G = cached
            self._pw_fast_cache[pw] = (q_shape, cached)

        if (xp is np and isinstance(plan, FFTWPlans) and
                psit_nG.data.dtype == np.complex128 and
                out_nG.data.dtype == np.complex128 and
                vt_R.data.dtype in (np.float64, np.complex128)):
            is_real = bool(np.issubdtype(pw_local.dtype, np.floating))
            vt_arr = np.ascontiguousarray(vt_R.data)
            if (pw.comm.size == 1 and
                    psit_nG.data.ndim <= 2 and
                    psit_nG.data.flags.c_contiguous and
                    out_nG.data.flags.c_contiguous):
                if psit_nG.data.ndim == 1 or psit_nG.data.shape[0] > 0:
                    plan.apply_local_potential(
                        psit_nG.data, out_nG.data, Q_G, e_kin_G, vt_arr,
                        is_real, batched=(self.blocksize > 1 and
                                          psit_nG.data.ndim == 2))
                return

        use_gpu_fused = (xp is not np and xp is not cpupy and not cupy_is_fake
                         and Q_G.dtype == xp.int32
                         and Q_G.flags.c_contiguous
                         and e_kin_G.flags.c_contiguous)
        vt_data = vt_R.data
        if np.isrealobj(vt_data):
            tmp_rdtype = as_real_dtype(tmp_R.dtype)
            if vt_data.dtype != tmp_rdtype:
                vt_data = vt_data.astype(tmp_rdtype, copy=False)

        if (pw.comm.size == 1 and
                psit_nG.data.flags.c_contiguous and
                out_nG.data.flags.c_contiguous):
            psit_2d = psit_nG._arrays()
            out_2d = out_nG._arrays()
            nbands = psit_2d.shape[0]
            for n1 in range(0, nbands, self.blocksize):
                n2 = min(n1 + self.blocksize, nbands)
                ny = n2 - n1
                tmp_yR = tmp_R[:ny]
                tmp_yQ = tmp_Q[:ny]
                in_yG = psit_2d[n1:n2]
                out_yG = out_2d[n1:n2]
                plan.ifft_sphere(in_yG, pw_local)
                tmp_yR *= vt_data
                plan.fft(ny)
                scale = ny / tmp_yR.size
                if (use_gpu_fused and tmp_yQ.flags.c_contiguous
                        and in_yG.dtype == tmp_yQ.dtype
                        and in_yG.size > 0):
                    nG = in_yG.shape[-1]
                    nQ = tmp_yQ.size // ny
                    _get_gpu_pw_apply_vt_out_kernel()(
                        in_yG, tmp_yQ, Q_G, e_kin_G, nG, nQ, scale, out_yG)
                else:
                    vtpsit_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
                    vtpsit_yG *= scale
                    xp.multiply(in_yG, e_kin_G, out_yG)
                    out_yG += vtpsit_yG
            return

        use_cpu_fftw_fast = (
            xp is np and isinstance(plan, FFTWPlans) and
            psit_nG.data.ndim == 2 and
            psit_nG.data.dtype == np.complex128 and
            out_nG.data.dtype == np.complex128 and
            vt_R.data.dtype in (np.float64, np.complex128))
        if (use_cpu_fftw_fast and pw.comm.size >= 8 and
                psit_nG.mydims[0] >= 2 * pw.comm.size):
            bytes_per_band = max(
                1, pw_local.myshape[0] * psit_nG.data.dtype.itemsize)
            # For P >= 8 domain ranks, batch up to 4 bands per rank in
            # alltoallv under an 8 MiB L3-friendly cap to reduce collective
            # latency while keeping FFTWPlans at single-band scratch.
            mpi_batch = max(
                self.blocksize,
                min(4, max(1, (8 * 1024 * 1024) // (3 * bytes_per_band))))
        else:
            mpi_batch = self.blocksize

        needed = mpi_batch * pw_local.myshape[0]
        if (self._psit_xG_buf is None or
                self._psit_xG_buf.size < needed or
                self._psit_xG_buf.dtype != psit_nG.data.dtype):
            self._psit_xG_buf = xp.empty(needed, dtype=psit_nG.data.dtype)
        psit_xG = pw_local.from_data(
            self._psit_xG_buf[:needed].reshape(
                (mpi_batch, pw_local.myshape[0])))

        if use_cpu_fftw_fast:
            is_real = bool(np.issubdtype(pw_local.dtype, np.floating))
            vt_arr = np.ascontiguousarray(vt_R.data)
            for y, psit_yG in psit_nG.fullshape_iter_by_dims(psit_xG, out_nG):
                ny = len(y)
                if ny == 0:
                    continue
                plan.apply_local_potential(
                    psit_yG.data, psit_yG.data, Q_G, e_kin_G, vt_arr,
                    is_real, batched=(self.blocksize > 1 and ny > 1))
            return

        # Apply the potential
        for y, psit_yG in psit_nG.fullshape_iter_by_dims(psit_xG, out_nG):
            ny = len(y)
            if ny == 0:
                # This rank got no data
                continue

            tmp_yR = tmp_R[:ny]
            tmp_yQ = tmp_Q[:ny]
            plan.ifft_sphere(psit_yG.data, pw_local)

            tmp_yR *= vt_data

            plan.fft(ny)
            scale = ny / tmp_yR.size
            if (use_gpu_fused and psit_yG.data.flags.c_contiguous
                    and tmp_yQ.flags.c_contiguous
                    and psit_yG.data.dtype == tmp_yQ.dtype
                    and psit_yG.data.size > 0):
                nG = psit_yG.data.shape[-1]
                nQ = tmp_yQ.size // ny
                _get_gpu_pw_apply_vt_kernel()(
                    tmp_yQ, Q_G, e_kin_G, nG, nQ, scale, psit_yG.data)
            else:
                vtpsit_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
                vtpsit_yG *= scale
                psit_yG.data *= e_kin_G
                psit_yG.data += vtpsit_yG

    def apply_mgga(self,
                   dedtaut_R: UGArray,
                   psit_nG: XArray,
                   vt_nG: XArray) -> None:
        pw = psit_nG.desc
        xp = psit_nG.xp
        if len(psit_nG.mydims) != 1:
            psit_flat = xp.ascontiguousarray(psit_nG.data).reshape(
                (-1, pw.myshape[0]))
            psit_1d = pw.from_data(psit_flat)
            vt_1d = pw.empty(psit_1d.mydims[0], xp=xp)
            vt_1d.data[:] = 0.0
            self.apply_mgga(dedtaut_R, psit_1d, vt_1d)
            vt_nG.data += vt_1d.data.reshape(vt_nG.data.shape)
            return

        nbands = psit_nG.mydims[0]
        if nbands == 0:
            return

        dedtaut_full = self._gather_ug_cached(
            dedtaut_R, self._dedtaut_gather_cache)
        grid_local = dedtaut_full.desc.new(comm=None, dtype=pw.dtype)
        mgga_blocksize = (max(1, self.blocksize) if xp is np
                          else max(1, self.blocksize // 3))
        plan_key = (3 * mgga_blocksize, grid_local.dtype,
                    tuple(int(s) for s in grid_local.size_c), xp)
        if self._mgga_plan_key != plan_key:
            self._mgga_plan = grid_local.fft_plans(
                xp=xp, blocksize=3 * mgga_blocksize, flags=MEASURE)
            self._mgga_plan_key = plan_key
        mgga_plan = self._mgga_plan
        assert mgga_plan is not None

        dedtaut_data = dedtaut_full.data
        if np.isrealobj(dedtaut_data):
            tmp_rdtype = as_real_dtype(mgga_plan.tmp_R.dtype)
            if dedtaut_data.dtype != tmp_rdtype:
                dedtaut_data = dedtaut_data.astype(tmp_rdtype)

        pw_local, Q_G, iG_vG = self._get_mgga_pw_data(
            pw, mgga_plan.tmp_Q.shape[-3:], psit_nG.data.dtype, xp)
        nG_local = pw_local.myshape[0]
        if xp is np:
            needed_tmp = 2 * mgga_blocksize * nG_local
            if (self._mgga_tmp_buf is None
                    or self._mgga_tmp_buf.size < needed_tmp
                    or self._mgga_tmp_buf.dtype != psit_nG.data.dtype):
                self._mgga_tmp_buf = xp.empty(
                    needed_tmp, dtype=psit_nG.data.dtype)

        use_gpu_mgga_fused = (
            xp is not np and xp is not cpupy and not cupy_is_fake and
            Q_G.dtype == np.int32 and
            Q_G.flags.c_contiguous and
            iG_vG.flags.c_contiguous)

        if pw.comm.size == 1:
            for n1 in range(0, nbands, mgga_blocksize):
                n2 = min(n1 + mgga_blocksize, nbands)
                ny = n2 - n1
                ny3 = 3 * ny
                mgga_plan.ifft_sphere_deriv(
                    psit_nG.data[n1:n2], iG_vG, pw_local)
                mgga_plan.tmp_R[:ny3] *= dedtaut_data
                mgga_plan.fft(ny3)
                scale = ny3 / mgga_plan.tmp_R[:ny3].size
                coef = -0.5 * scale
                tmp_Q_slice = mgga_plan.tmp_Q[:ny3]
                out_slice = vt_nG.data[n1:n2]
                if (use_gpu_mgga_fused and
                        tmp_Q_slice.flags.c_contiguous and
                        out_slice.flags.c_contiguous and
                        tmp_Q_slice.dtype == out_slice.dtype and
                        iG_vG.dtype == out_slice.dtype and
                        out_slice.size > 0):
                    nQ = tmp_Q_slice.size // ny3
                    _get_gpu_pw_mgga_accum_kernel()(
                        tmp_Q_slice, Q_G, iG_vG, ny, nG_local, nQ,
                        coef, out_slice)
                elif xp is np:
                    tmp_2yG = self._mgga_tmp_buf[:2 * ny * nG_local].reshape(
                        (2, ny, nG_local))
                    if ny == 1:
                        tmp_3Q = tmp_Q_slice.reshape((3, -1))
                        acc_G = tmp_2yG[0, 0]
                        buf_G = tmp_2yG[1, 0]
                        np.take(tmp_3Q[0], Q_G, out=acc_G)
                        acc_G *= iG_vG[0]
                        np.take(tmp_3Q[1], Q_G, out=buf_G)
                        buf_G *= iG_vG[1]
                        acc_G += buf_G
                        np.take(tmp_3Q[2], Q_G, out=buf_G)
                        buf_G *= iG_vG[2]
                        acc_G += buf_G
                        acc_G *= coef
                        out_slice[0] += acc_G
                    else:
                        tmp_3yQ = tmp_Q_slice.reshape((3, ny, -1))
                        acc_yG = tmp_2yG[0]
                        buf_yG = tmp_2yG[1]
                        np.take(tmp_3yQ[0], Q_G, axis=1, out=acc_yG)
                        acc_yG *= iG_vG[0]
                        np.take(tmp_3yQ[1], Q_G, axis=1, out=buf_yG)
                        buf_yG *= iG_vG[1]
                        acc_yG += buf_yG
                        np.take(tmp_3yQ[2], Q_G, axis=1, out=buf_yG)
                        buf_yG *= iG_vG[2]
                        acc_yG += buf_yG
                        acc_yG *= coef
                        out_slice += acc_yG
                else:
                    vt_3yG = tmp_Q_slice.reshape((3, ny, -1))[:, :, Q_G]
                    vt_3yG *= iG_vG[:, None, :]
                    out_slice += coef * vt_3yG.sum(axis=0)
            return

        need_x = mgga_blocksize * nG_local
        if (self._psit_xG_buf is None or
                self._psit_xG_buf.size < need_x or
                self._psit_xG_buf.dtype != psit_nG.data.dtype):
            self._psit_xG_buf = xp.empty(
                need_x, dtype=psit_nG.data.dtype)
        psit_xG = pw_local.from_data(
            self._psit_xG_buf[:need_x].reshape(
                (mgga_blocksize, nG_local)))

        need_out = psit_nG.data.size
        if (self._mgga_out_buf is not None and
                self._mgga_out_buf.size >= need_out and
                self._mgga_out_buf.dtype == psit_nG.data.dtype):
            out_buf = self._mgga_out_buf
        else:
            out_buf = xp.empty(need_out, dtype=psit_nG.data.dtype)
            if out_buf.nbytes <= 256 * 1024 * 1024:
                self._mgga_out_buf = out_buf
        mgga_out_nG = psit_nG.new(data=out_buf)

        for y, psit_yG in psit_nG.fullshape_iter_by_dims(
                psit_xG, mgga_out_nG):
            ny = len(y)
            if ny == 0:
                continue
            ny3 = 3 * ny
            mgga_plan.ifft_sphere_deriv(psit_yG.data, iG_vG, pw_local)
            mgga_plan.tmp_R[:ny3] *= dedtaut_data
            mgga_plan.fft(ny3)
            scale = ny3 / mgga_plan.tmp_R[:ny3].size
            coef = -0.5 * scale
            tmp_Q_slice = mgga_plan.tmp_Q[:ny3]
            if (use_gpu_mgga_fused and
                    tmp_Q_slice.flags.c_contiguous and
                    psit_yG.data.flags.c_contiguous and
                    tmp_Q_slice.dtype == psit_yG.data.dtype and
                    iG_vG.dtype == psit_yG.data.dtype and
                    psit_yG.data.size > 0):
                nQ = tmp_Q_slice.size // ny3
                _get_gpu_pw_mgga_overwrite_kernel()(
                    tmp_Q_slice, Q_G, iG_vG, ny, nG_local, nQ,
                    coef, psit_yG.data)
            elif xp is np:
                tmp_2yG = self._mgga_tmp_buf[:2 * ny * nG_local].reshape(
                    (2, ny, nG_local))
                if ny == 1:
                    tmp_3Q = tmp_Q_slice.reshape((3, -1))
                    acc_G = tmp_2yG[0, 0]
                    buf_G = tmp_2yG[1, 0]
                    np.take(tmp_3Q[0], Q_G, out=acc_G)
                    acc_G *= iG_vG[0]
                    np.take(tmp_3Q[1], Q_G, out=buf_G)
                    buf_G *= iG_vG[1]
                    acc_G += buf_G
                    np.take(tmp_3Q[2], Q_G, out=buf_G)
                    buf_G *= iG_vG[2]
                    acc_G += buf_G
                    np.multiply(acc_G, coef, out=psit_yG.data[0])
                else:
                    tmp_3yQ = tmp_Q_slice.reshape((3, ny, -1))
                    acc_yG = tmp_2yG[0]
                    buf_yG = tmp_2yG[1]
                    np.take(tmp_3yQ[0], Q_G, axis=1, out=acc_yG)
                    acc_yG *= iG_vG[0]
                    np.take(tmp_3yQ[1], Q_G, axis=1, out=buf_yG)
                    buf_yG *= iG_vG[1]
                    acc_yG += buf_yG
                    np.take(tmp_3yQ[2], Q_G, axis=1, out=buf_yG)
                    buf_yG *= iG_vG[2]
                    acc_yG += buf_yG
                    np.multiply(acc_yG, coef, out=psit_yG.data)
            else:
                vt_3yG = tmp_Q_slice.reshape((3, ny, -1))[:, :, Q_G]
                vt_3yG *= iG_vG[:, None, :]
                vt_3yG.sum(axis=0, out=psit_yG.data)
                psit_yG.data *= coef

        vt_nG.data += mgga_out_nG.data

    @trace
    def apply_local_and_mgga(self,
                             vt_R: UGArray,
                             dedtaut_R: UGArray,
                             psit_nG: XArray,
                             out: XArray) -> None:
        """Combined scalar PW local potential + MGGA sharing one domain
        transpose pair and eliminating ``_mgga_out_buf``."""
        if (not isinstance(psit_nG, PWArray) or
                not isinstance(out, PWArray) or
                psit_nG.desc.comm.size == 1 or
                len(psit_nG.mydims) != 1 or
                psit_nG.mydims[0] == 0):
            self.apply_local_potential(vt_R, psit_nG, out)
            self.apply_mgga(dedtaut_R, psit_nG, out)
            return

        pw = psit_nG.desc
        xp = psit_nG.xp
        vt_full = self._gather_vt_cached(vt_R)
        dedtaut_full = self._gather_ug_cached(
            dedtaut_R, self._dedtaut_gather_cache)

        plan = self.plan
        tmp_R = plan.tmp_R
        tmp_Q = plan.tmp_Q
        q_shape = tmp_Q.shape[-3:]
        fast = self._pw_fast_cache.get(pw)
        if fast is not None and fast[0] == q_shape:
            pw_local, e_kin_G, Q_G_loc = fast[1]
        else:
            key = (tuple(float(k) for k in pw.kpt_c),
                   float(pw.ecut),
                   pw.dtype,
                   tuple(int(s) for s in q_shape))
            cached = self.pw_cache.get(key)
            if cached is None:
                pw_local = pw.new(comm=None)
                e_kin_G = pw_local.ekin_G_xp(
                    xp, as_real_dtype(pw_local.dtype), scale=1.0)
                Q_G_loc = pw_local.indices(q_shape, gpu=(xp is not np))
                cached = (pw_local, e_kin_G, Q_G_loc)
                self.pw_cache[key] = cached
                if len(self.pw_cache) > _PW_CACHE_MAXSIZE:
                    self.pw_cache.popitem(last=False)
            else:
                self.pw_cache.move_to_end(key)
                pw_local, e_kin_G, Q_G_loc = cached
            self._pw_fast_cache[pw] = (q_shape, cached)

        grid_local = dedtaut_full.desc.new(comm=None, dtype=pw.dtype)
        mgga_blocksize = (max(1, self.blocksize) if xp is np
                          else max(1, self.blocksize // 3))
        plan_key = (3 * mgga_blocksize, grid_local.dtype,
                    tuple(int(s) for s in grid_local.size_c), xp)
        if self._mgga_plan_key != plan_key:
            self._mgga_plan = grid_local.fft_plans(
                xp=xp, blocksize=3 * mgga_blocksize, flags=MEASURE)
            self._mgga_plan_key = plan_key
        mgga_plan = self._mgga_plan
        assert mgga_plan is not None

        _, Q_G_mgga, iG_vG = self._get_mgga_pw_data(
            pw, mgga_plan.tmp_Q.shape[-3:], psit_nG.data.dtype, xp)
        nG_local = pw_local.myshape[0]
        tile_bs = min(self.blocksize, mgga_blocksize)

        need_x = tile_bs * nG_local
        if (self._psit_xG_buf is None or
                self._psit_xG_buf.size < need_x or
                self._psit_xG_buf.dtype != psit_nG.data.dtype):
            self._psit_xG_buf = xp.empty(need_x, dtype=psit_nG.data.dtype)
        psit_xG = pw_local.from_data(
            self._psit_xG_buf[:need_x].reshape((tile_bs, nG_local)))

        need_tmp = (3 if xp is np else 1) * tile_bs * nG_local
        if (self._mgga_tmp_buf is None or
                self._mgga_tmp_buf.size < need_tmp or
                self._mgga_tmp_buf.dtype != psit_nG.data.dtype):
            self._mgga_tmp_buf = xp.empty(need_tmp, dtype=psit_nG.data.dtype)

        use_cpu_fftw_fast = (
            xp is np and isinstance(plan, FFTWPlans) and
            psit_nG.data.dtype == np.complex128 and
            out.data.dtype == np.complex128 and
            vt_full.data.dtype in (np.float64, np.complex128))
        is_real = bool(np.issubdtype(pw_local.dtype, np.floating))
        vt_arr = (np.ascontiguousarray(vt_full.data)
                  if use_cpu_fftw_fast else None)

        vt_data = vt_full.data
        if np.isrealobj(vt_data):
            tmp_rdtype = as_real_dtype(tmp_R.dtype)
            if vt_data.dtype != tmp_rdtype:
                vt_data = vt_data.astype(tmp_rdtype, copy=False)
        dedtaut_data = dedtaut_full.data
        if np.isrealobj(dedtaut_data):
            tmp_rdtype = as_real_dtype(mgga_plan.tmp_R.dtype)
            if dedtaut_data.dtype != tmp_rdtype:
                dedtaut_data = dedtaut_data.astype(tmp_rdtype)

        use_gpu_local_fused = (
            xp is not np and xp is not cpupy and not cupy_is_fake and
            Q_G_loc.dtype == xp.int32 and
            Q_G_loc.flags.c_contiguous and
            e_kin_G.flags.c_contiguous)
        use_gpu_mgga_fused = (
            xp is not np and xp is not cpupy and not cupy_is_fake and
            Q_G_mgga.dtype == np.int32 and
            Q_G_mgga.flags.c_contiguous and
            iG_vG.flags.c_contiguous)

        for y, psit_yG in psit_nG.fullshape_iter_by_dims(psit_xG, out):
            ny = len(y)
            if ny == 0:
                continue
            ny3 = 3 * ny
            tile_out = self._mgga_tmp_buf[:ny * nG_local].reshape(
                (ny, nG_local))

            # 1) Local potential + kinetic energy -> tile_out
            # (preserves psit_yG)
            if use_cpu_fftw_fast:
                plan.apply_local_potential(
                    psit_yG.data, tile_out, Q_G_loc, e_kin_G, vt_arr,
                    is_real, batched=(self.blocksize > 1 and ny > 1))
            else:
                tmp_yR = tmp_R[:ny]
                tmp_yQ = tmp_Q[:ny]
                plan.ifft_sphere(psit_yG.data, pw_local)
                tmp_yR *= vt_data
                plan.fft(ny)
                scale_loc = ny / tmp_yR.size
                if (use_gpu_local_fused and tmp_yQ.flags.c_contiguous and
                        psit_yG.data.flags.c_contiguous and
                        psit_yG.data.dtype == tmp_yQ.dtype and
                        psit_yG.data.size > 0):
                    nQ_loc = tmp_yQ.size // ny
                    _get_gpu_pw_apply_vt_out_kernel()(
                        psit_yG.data, tmp_yQ, Q_G_loc, e_kin_G,
                        nG_local, nQ_loc, scale_loc, tile_out)
                else:
                    vtpsit_yG = tmp_yQ.reshape((ny, -1))[:, Q_G_loc]
                    vtpsit_yG *= scale_loc
                    xp.multiply(psit_yG.data, e_kin_G, tile_out)
                    tile_out += vtpsit_yG

            # 2) MGGA term from intact psit_yG -> accumulate into tile_out
            mgga_plan.ifft_sphere_deriv(psit_yG.data, iG_vG, pw_local)
            mgga_plan.tmp_R[:ny3] *= dedtaut_data
            mgga_plan.fft(ny3)
            scale_mgga = ny3 / mgga_plan.tmp_R[:ny3].size
            coef = -0.5 * scale_mgga
            tmp_Q_slice = mgga_plan.tmp_Q[:ny3]
            if (use_gpu_mgga_fused and tmp_Q_slice.flags.c_contiguous and
                    tile_out.flags.c_contiguous and
                    tmp_Q_slice.dtype == tile_out.dtype and
                    iG_vG.dtype == tile_out.dtype and
                    tile_out.size > 0):
                nQ_mgga = tmp_Q_slice.size // ny3
                _get_gpu_pw_mgga_accum_kernel()(
                    tmp_Q_slice, Q_G_mgga, iG_vG, ny, nG_local, nQ_mgga,
                    coef, tile_out)
            elif xp is np:
                scratch = self._mgga_tmp_buf[
                    ny * nG_local:3 * ny * nG_local].reshape((2, ny, nG_local))
                if ny == 1:
                    tmp_3Q = tmp_Q_slice.reshape((3, -1))
                    acc_G = scratch[0, 0]
                    buf_G = scratch[1, 0]
                    np.take(tmp_3Q[0], Q_G_mgga, out=acc_G)
                    acc_G *= iG_vG[0]
                    np.take(tmp_3Q[1], Q_G_mgga, out=buf_G)
                    buf_G *= iG_vG[1]
                    acc_G += buf_G
                    np.take(tmp_3Q[2], Q_G_mgga, out=buf_G)
                    buf_G *= iG_vG[2]
                    acc_G += buf_G
                    acc_G *= coef
                    tile_out[0] += acc_G
                else:
                    tmp_3yQ = tmp_Q_slice.reshape((3, ny, -1))
                    acc_yG = scratch[0]
                    buf_yG = scratch[1]
                    np.take(tmp_3yQ[0], Q_G_mgga, axis=1, out=acc_yG)
                    acc_yG *= iG_vG[0]
                    np.take(tmp_3yQ[1], Q_G_mgga, axis=1, out=buf_yG)
                    buf_yG *= iG_vG[1]
                    acc_yG += buf_yG
                    np.take(tmp_3yQ[2], Q_G_mgga, axis=1, out=buf_yG)
                    buf_yG *= iG_vG[2]
                    acc_yG += buf_yG
                    acc_yG *= coef
                    tile_out += acc_yG
            else:
                vt_3yG = tmp_Q_slice.reshape((3, ny, -1))[:, :, Q_G_mgga]
                vt_3yG *= iG_vG[:, None, :]
                tile_out += coef * vt_3yG.sum(axis=0)

            psit_yG.data[:] = tile_out

    def create_preconditioner(self,
                              blocksize: int,
                              xp=np
                              ) -> Callable[[PWArray,
                                             PWArray,
                                             PWArray], None]:
        return precondition

    def calculate_kinetic_energy(self, wfs, skip_sum=False):
        e_kin = 0.0
        for f, psit_G in zip(wfs.myocc_n, wfs.psit_nX):
            if abs(f) > 1.0e-10:
                e_kin += f * psit_G.norm2('kinetic', skip_sum=skip_sum)
        if not skip_sum:
            e_kin = psit_G.desc.comm.sum_scalar(e_kin)
            e_kin = wfs.band_comm.sum_scalar(e_kin)
        return e_kin * wfs.spin_degeneracy


@trace
def precondition(psit_nG: PWArray,
                 residual_nG: PWArray,
                 out: PWArray,
                 ekin_n=None) -> None:
    """Preconditioner for KS equation.

    From:

      Teter, Payne and Allen, Phys. Rev. B 40, 12255 (1989)

    as modified by:

      Kresse and Furthmüller, Phys. Rev. B 54, 11169 (1996)
    """
    xp = psit_nG.xp
    if ekin_n is None:
        ekin_n = psit_nG.norm2('kinetic')

    if xp is np:
        G2_G = psit_nG.desc.ekin_G_xp(np, np.float64, scale=1.0) * 2.0
        for r_G, o_G, ekin in zips(residual_nG.data,
                                   out.data,
                                   ekin_n):
            pw_precond(G2_G, r_G, ekin, o_G)
    elif (xp is not cpupy and not cupy_is_fake and
          residual_nG.data.ndim == 2 and
          residual_nG.data.flags.c_contiguous and
          out.data.flags.c_contiguous and
          residual_nG.data.dtype in (np.complex64, np.complex128)):
        rdtype = as_real_dtype(residual_nG.data.dtype)
        ekin_G = psit_nG.desc.ekin_G_xp(xp, rdtype, scale=1.0)
        ekin_dev = ekin_n.astype(rdtype, copy=False)
        if residual_nG.data.size > 0:
            _get_gpu_pw_precond_kernel()(
                ekin_dev, ekin_G, residual_nG.data,
                residual_nG.data.shape[-1], out.data)
    else:
        rdtype = as_real_dtype(residual_nG.data.dtype)
        ekin_G = psit_nG.desc.ekin_G_xp(xp, rdtype, scale=1.0)
        out.data[:] = gpu_prec(ekin_n[:, np.newaxis],
                               ekin_G[np.newaxis],
                               residual_nG.data)
    return ekin_n


@trace(gpu=True)
@cp.fuse()
def gpu_prec(ekin, ekin_G, residual):
    x = (2.0 / 3.0) * ekin_G / ekin
    a = 27.0 + x * (18.0 + x * (12.0 + x * 8.0))
    xx = x * x
    return -4.0 / 3 / ekin * a / (a + 16.0 * xx * xx) * residual


def spinor_precondition(psit_nsG, residual_nsG, out):
    xp = psit_nsG.xp
    ekin_n = psit_nsG.norm2('kinetic').sum(1)
    if xp is np:
        G2_G = psit_nsG.desc.ekin_G_xp(np, np.float64, scale=1.0) * 2.0
        for r_sG, o_sG, ekin in zips(residual_nsG.data,
                                     out.data,
                                     ekin_n):
            for r_G, o_G in zips(r_sG, o_sG):
                pw_precond(G2_G, r_G, ekin, o_G)
        return
    rdtype = as_real_dtype(residual_nsG.data.dtype)
    ekin_G = psit_nsG.desc.ekin_G_xp(xp, rdtype, scale=1.0)
    if (xp is not cpupy and not cupy_is_fake
            and hasattr(cp, 'ElementwiseKernel')
            and residual_nsG.data.ndim == 3
            and residual_nsG.data.flags.c_contiguous
            and out.data.flags.c_contiguous
            and residual_nsG.data.dtype in (np.complex64, np.complex128)
            and residual_nsG.data.size > 0):
        nb, ns, nG = residual_nsG.data.shape
        ekin_ns = xp.repeat(ekin_n.astype(rdtype, copy=False), ns)
        _get_gpu_pw_precond_kernel()(
            ekin_ns, ekin_G,
            residual_nsG.data.reshape((nb * ns, nG)),
            nG,
            out.data.reshape((nb * ns, nG)))
        return
    out.data[:] = gpu_prec(
        ekin_n[:, np.newaxis, np.newaxis],
        ekin_G[np.newaxis, np.newaxis],
        residual_nsG.data)


class SpinorPWHamiltonian(Hamiltonian):
    def __init__(self, qspiral_v):
        super().__init__()
        self.qspiral_v = qspiral_v
        self.grid_local = None
        self.plan = None
        self.blocksize = 0
        self._plan_comm_size = 1
        self.pw_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ab_buf = None
        self._psit_buf = None

    def _ensure_plan(self, grid, xp, dtype=None, comm=None):
        target_dtype = as_complex_dtype(grid.dtype if dtype is None else dtype)
        comm_size = 1 if comm is None else comm.size
        if (self.grid_local is None or
                self.plan is None or
                self.plan.xp is not xp or
                self.grid_local.dtype != target_dtype or
                self._plan_comm_size != comm_size or
                not np.array_equal(self.grid_local.size_c, grid.size_c)):
            self.grid_local = grid.new(comm=None, dtype=target_dtype)
            self._plan_comm_size = comm_size
            if xp is np:
                self.blocksize = 2
            else:
                bytes_per_grid = max(
                    1,
                    int(np.prod(self.grid_local.size_c)) *
                    np.dtype(target_dtype).itemsize)
                gpu_fft_budget = min(
                    1024 * 1024**2,
                    max(256 * 1024**2, _gpu_free_vram_bytes(xp) // 16))
                cap = max(2, min(16, gpu_fft_budget // bytes_per_grid))
                bs = max(2, (cap // 2) * 2)
                if comm is not None and comm.size > 1:
                    bs = max(2, (int(comm.min_scalar(bs)) // 2) * 2)
                self.blocksize = bs
            self.plan = self.grid_local.fft_plans(
                xp=xp, blocksize=self.blocksize, flags=MEASURE)
            self._ab_buf = xp.empty(
                (self.blocksize, *self.grid_local.size_c), dtype=target_dtype)
            self.pw_cache.clear()

    def apply(self,
              vt_xR: UGArray,
              dedtaut_xR: UGArray | None,
              ibzwfs,
              D_asii,
              psit_nsG: XArray,
              out: XArray,
              spin: int,
              calculate_energy: bool = False) -> XArray:
        assert dedtaut_xR is None
        out_nsG = out
        pw = psit_nsG.desc
        xp = psit_nsG.xp
        vt_xR = vt_xR.gather(broadcast=True)

        self._ensure_plan(
            vt_xR.desc, xp, dtype=psit_nsG.desc.dtype, comm=pw.comm)
        plan = self.plan
        assert plan is not None
        tmp_R = plan.tmp_R
        tmp_Q = plan.tmp_Q

        key = (tuple(float(k) for k in pw.kpt_c),
               float(pw.ecut),
               pw.dtype,
               tuple(int(s) for s in tmp_Q.shape[-3:]))
        cached = self.pw_cache.get(key)
        real_dtype = as_real_dtype(pw.dtype)
        if cached is None:
            pw_local = pw if pw.comm.size == 1 else pw.new(comm=None)
            Q_G = pw_local.indices(tmp_Q.shape[-3:], gpu=(xp is not np))
            if self.qspiral_v is None:
                ekin0_G = ekin1_G = xp.asarray(
                    pw_local.ekin_G, dtype=real_dtype)
            else:
                ekin0_G = xp.asarray(
                    0.5 * ((pw_local.G_plus_k_Gv +
                            0.5 * self.qspiral_v)**2).sum(1),
                    dtype=real_dtype)
                ekin1_G = xp.asarray(
                    0.5 * ((pw_local.G_plus_k_Gv -
                            0.5 * self.qspiral_v)**2).sum(1),
                    dtype=real_dtype)
            cached = (pw_local, Q_G, ekin0_G, ekin1_G)
            self.pw_cache[key] = cached
            if len(self.pw_cache) > _PW_CACHE_MAXSIZE:
                self.pw_cache.popitem(last=False)
        else:
            self.pw_cache.move_to_end(key)
            pw_local, Q_G, ekin0_G, ekin1_G = cached

        vt_data = (vt_xR.data.astype(real_dtype, copy=False)
                   if vt_xR.data.dtype != real_dtype else vt_xR.data)
        v, x, y, z = vt_data
        use_gpu_spinor = (xp is not np and xp is not cpupy and not cupy_is_fake
                          and vt_data.flags.c_contiguous
                          and pw.comm.size == 1)
        if not use_gpu_spinor:
            iy = y * (np.complex64(1j) if real_dtype == np.float32 else 1j)
            vpz = v + z
            vmz = v - z
            xmiy = x - iy
            xpiy = x + iy

        b = psit_nsG.mydims[0]
        if b == 0:
            return out_nsG

        if pw.comm.size == 1:
            block_bands = self.blocksize // 2
            nG = pw_local.myshape[0]
            nR = int(np.prod(self.grid_local.size_c))
            for n1 in range(0, b, block_bands):
                n2 = min(n1 + block_bands, b)
                nb = n2 - n1
                nb2 = 2 * nb
                p_yG = psit_nsG.data[n1:n2].reshape((nb2, nG))
                plan.ifft_sphere(p_yG, pw_local)

                tmp_yR = tmp_R[:nb2]
                if (use_gpu_spinor and hasattr(cp, 'ElementwiseKernel')
                        and (_get_gpu_spinor_pot_kernel is
                             _ORIG_GPU_SPINOR_POT_KERNEL)
                        and tmp_yR.flags.c_contiguous):
                    _get_gpu_spinor_pot_inplace_kernel()(
                        tmp_yR[0::2], tmp_yR[1::2], v, x, y, z, nR,
                        tmp_yR[0::2], tmp_yR[1::2])
                else:
                    ab_yR = self._ab_buf[:nb2]
                    ab_yR[:] = tmp_yR
                    a_yR = ab_yR[0::2]
                    b_yR = ab_yR[1::2]
                    if use_gpu_spinor:
                        _get_gpu_spinor_pot_kernel()(
                            a_yR, b_yR, v, x, y, z,
                            tmp_yR[0::2], tmp_yR[1::2])
                    else:
                        xp.multiply(a_yR, vpz, tmp_yR[0::2])
                        tmp_yR[0::2] += b_yR * xmiy
                        xp.multiply(a_yR, xpiy, tmp_yR[1::2])
                        tmp_yR[1::2] += b_yR * vmz

                plan.fft(nb2)
                scale = nb2 / tmp_yR.size
                if (use_gpu_spinor and hasattr(cp, 'ElementwiseKernel') and
                        self.qspiral_v is None and
                        Q_G.dtype == xp.int32 and
                        tmp_Q[:nb2].flags.c_contiguous and
                        psit_nsG.data[n1:n2].flags.c_contiguous and
                        out_nsG.data[n1:n2].flags.c_contiguous and
                        p_yG.size > 0):
                    nQ = tmp_Q[:nb2].size // nb2
                    _get_gpu_pw_apply_vt_out_kernel()(
                        p_yG, tmp_Q[:nb2], Q_G, ekin0_G, nG, nQ, scale,
                        out_nsG.data[n1:n2].reshape((nb2, nG)))
                else:
                    vt_yG = tmp_Q[:nb2].reshape((nb, 2, -1))[:, :, Q_G]
                    vt_yG *= scale

                    if self.qspiral_v is None:
                        xp.multiply(ekin0_G, psit_nsG.data[n1:n2],
                                    out_nsG.data[n1:n2])
                    else:
                        xp.multiply(ekin0_G, psit_nsG.data[n1:n2, 0],
                                    out_nsG.data[n1:n2, 0])
                        xp.multiply(ekin1_G, psit_nsG.data[n1:n2, 1],
                                    out_nsG.data[n1:n2, 1])
                    out_nsG.data[n1:n2] += vt_yG
            return out_nsG

        block_bands = self.blocksize // 2
        needed = self.blocksize * pw_local.myshape[0]
        if (self._psit_buf is None or
                self._psit_buf.size < needed or
                self._psit_buf.dtype != psit_nsG.data.dtype):
            self._psit_buf = xp.empty(needed, dtype=psit_nsG.data.dtype)
        half = block_bands * pw_local.myshape[0]
        psit0_xG = pw_local.from_data(
            self._psit_buf[:half].reshape((block_bands, pw_local.myshape[0])))
        psit1_xG = pw_local.from_data(
            self._psit_buf[half:needed].reshape(
                (block_bands, pw_local.myshape[0])))

        psit0 = pw.from_data(xp.ascontiguousarray(psit_nsG.data[:, 0]))
        psit1 = pw.from_data(xp.ascontiguousarray(psit_nsG.data[:, 1]))
        out0 = pw.empty(b, xp=xp)
        out1 = pw.empty(b, xp=xp)

        for (y_idx, p0_yG), (_, p1_yG) in zips(
                psit0.fullshape_iter_by_dims(psit0_xG, out0),
                psit1.fullshape_iter_by_dims(psit1_xG, out1)):
            ny = len(y_idx)
            if ny == 0:
                continue
            tmp_yR = tmp_R[:ny]
            tmp_yQ = tmp_Q[:ny]
            scale = ny / tmp_yR.size

            plan.ifft_sphere(p0_yG.data, pw_local)
            a_yR = self._ab_buf[:ny]
            a_yR[:] = tmp_yR
            plan.ifft_sphere(p1_yG.data, pw_local)
            b_yR = self._ab_buf[ny:2 * ny]
            b_yR[:] = tmp_yR

            xp.multiply(a_yR, vpz, tmp_yR)
            tmp_yR += b_yR * xmiy
            plan.fft(ny)
            vt0_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
            vt0_yG *= scale
            p0_yG.data *= ekin0_G
            p0_yG.data += vt0_yG

            xp.multiply(a_yR, xpiy, tmp_yR)
            tmp_yR += b_yR * vmz
            plan.fft(ny)
            vt1_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
            vt1_yG *= scale
            p1_yG.data *= ekin1_G
            p1_yG.data += vt1_yG

        out_nsG.data[:, 0] = out0.data
        out_nsG.data[:, 1] = out1.data
        return out_nsG

    def create_preconditioner(self, blocksize, xp):
        return spinor_precondition
