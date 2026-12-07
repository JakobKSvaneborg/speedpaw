import numpy as np

import gpaw.cgpaw as cgpaw
from gpaw import debug
from gpaw.fd_operators import Laplace
from gpaw.gpu import as_np, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.new.c import GPU_AWARE_MPI
from gpaw.transformers import Transformer

_GPU_PRECOND_KERNELS: dict[tuple[int, bool], dict[str, object]] = {}


def _get_gpu_precond_kernels(xp, is_real: bool) -> dict[str, object]:
    key = (id(xp), is_real)
    cached = _GPU_PRECOND_KERNELS.get(key)
    if cached is not None:
        return cached

    if is_real:
        t32 = 'float'
        t64 = 'double'
        elem_defs = ''
        d2_expr = 'd2 -= s16 * (q2 - r2)'
        d1_expr = 'd1 = s4 * (q1 - r1) - d1'
        d0_expr = 'out_d0 = step * (q0 - res) - work_d0'
        s_scale_init = """
            double mx = band_max[b];
            double inv_s = (mx == 0.0 || mx < 1e-300) ? 0.0 :
                ((mx == mx && mx <= 1.7976931348623157e308) ?
                 (1.0 / mx) : 1.0);
            float v = (float)(-res[idx] * inv_s);
            pad[pidx] = (fabsf(v) < 1e-30f) ? 0.0f : v;
        """
        s_intp_scale = """
            double mx = band_max[b];
            double s = (mx == 0.0 || mx < 1e-300) ? 0.0 :
                ((mx == mx && mx <= 1.7976931348623157e308) ? mx : 1.0);
            out[idx] = (double)acc * s;
        """
        restrict_body = """
            float acc = 0.0f;
            const float w[3] = {0.25f, 0.5f, 0.25f};
            for (int dx = 0; dx < 3; ++dx) {
                float wx = w[dx];
                int px = 2 * x + dx;
                for (int dy = 0; dy < 3; ++dy) {
                    float wxy = wx * w[dy];
                    int py = 2 * y + dy;
                    long long base = (
                        (((long long)b * p0 + px) * p1 + py) * p2 + 2 * z);
                    acc += wxy * (0.25f * pad[base] + 0.5f * pad[base + 1] +
                                  0.25f * pad[base + 2]);
                }
            }
            out[idx] = (fabsf(acc) < 1e-30f) ? 0.0f : acc;
        """
        laplace_body = """
            float acc = 0.0f;
            for (int p = 0; p < npts; ++p) {
                int ox = offsets[3 * p];
                int oy = offsets[3 * p + 1];
                int oz = offsets[3 * p + 2];
                long long pidx = (((long long)b * p0 + (x + 1 + ox)) * p1 +
                                  (y + 1 + oy)) * p2 + (z + 1 + oz);
                acc += coefs[p] * pad[pidx];
            }
            out[idx] = (fabsf(acc) < 1e-30f) ? 0.0f : acc;
        """
        intp_acc_init = 'float acc = 0.0f;'
        intp_acc_term = 'acc += w * pad[pidx];'
        intp_store_f32 = 'out[idx] = (fabsf(acc) < 1e-30f) ? 0.0f : acc;'
        r1_d1_expr = 'r1 = -r1; d1 = s4 * r1'
    else:
        t32 = 'float2'
        t64 = 'double2'
        elem_defs = ''
        d2_expr = 'd2 -= s16 * (q2 - r2)'
        d1_expr = 'd1 = s4 * (q1 - r1) - d1'
        d0_expr = 'out_d0 = step * (q0 - res) - work_d0'
        s_scale_init = """
            double mx = band_max[b];
            double inv_s = (mx == 0.0 || mx < 1e-300) ? 0.0 :
                ((mx == mx && mx <= 1.7976931348623157e308) ?
                 (1.0 / mx) : 1.0);
            double2 rv = res[idx];
            float vx = (float)(-rv.x * inv_s);
            float vy = (float)(-rv.y * inv_s);
            float2 outv;
            outv.x = (fabsf(vx) < 1e-30f) ? 0.0f : vx;
            outv.y = (fabsf(vy) < 1e-30f) ? 0.0f : vy;
            pad[pidx] = outv;
        """
        s_intp_scale = """
            double mx = band_max[b];
            double s = (mx == 0.0 || mx < 1e-300) ? 0.0 :
                ((mx == mx && mx <= 1.7976931348623157e308) ? mx : 1.0);
            double2 ov;
            ov.x = (double)accx * s;
            ov.y = (double)accy * s;
            out[idx] = ov;
        """
        restrict_body = """
            float accx = 0.0f, accy = 0.0f;
            const float w[3] = {0.25f, 0.5f, 0.25f};
            for (int dx = 0; dx < 3; ++dx) {
                float wx = w[dx];
                int px = 2 * x + dx;
                for (int dy = 0; dy < 3; ++dy) {
                    float wxy = wx * w[dy];
                    int py = 2 * y + dy;
                    long long base = (
                        (((long long)b * p0 + px) * p1 + py) * p2 + 2 * z);
                    float2 v0 = pad[base];
                    float2 v1 = pad[base + 1];
                    float2 v2 = pad[base + 2];
                    accx += wxy * (0.25f * v0.x + 0.5f * v1.x + 0.25f * v2.x);
                    accy += wxy * (0.25f * v0.y + 0.5f * v1.y + 0.25f * v2.y);
                }
            }
            float2 outv;
            outv.x = (fabsf(accx) < 1e-30f) ? 0.0f : accx;
            outv.y = (fabsf(accy) < 1e-30f) ? 0.0f : accy;
            out[idx] = outv;
        """
        laplace_body = """
            float accx = 0.0f, accy = 0.0f;
            for (int p = 0; p < npts; ++p) {
                int ox = offsets[3 * p];
                int oy = offsets[3 * p + 1];
                int oz = offsets[3 * p + 2];
                long long pidx = (((long long)b * p0 + (x + 1 + ox)) * p1 +
                                  (y + 1 + oy)) * p2 + (z + 1 + oz);
                float c = coefs[p];
                float2 v = pad[pidx];
                accx += c * v.x;
                accy += c * v.y;
            }
            float2 outv;
            outv.x = (fabsf(accx) < 1e-30f) ? 0.0f : accx;
            outv.y = (fabsf(accy) < 1e-30f) ? 0.0f : accy;
            out[idx] = outv;
        """
        intp_acc_init = 'float accx = 0.0f, accy = 0.0f;'
        intp_acc_term = (
            'float2 v = pad[pidx]; accx += w * v.x; accy += w * v.y;')
        intp_store_f32 = """
            float2 outv;
            outv.x = (fabsf(accx) < 1e-30f) ? 0.0f : accx;
            outv.y = (fabsf(accy) < 1e-30f) ? 0.0f : accy;
            out[idx] = outv;
        """
        r1_d1_expr = 'r1 = -r1; d1 = s4 * r1'

    ctype32 = 'float32' if is_real else 'complex64'
    ctype64 = 'float64' if is_real else 'complex128'

    intp_core = f"""
        long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        long long mxyz = (long long)m0 * m1 * m2;
        long long total = (long long)nb * mxyz;
        if (tid >= total) return;
        int b = (int)(tid / mxyz);
        long long rem = tid - (long long)b * mxyz;
        long long m12 = (long long)m1 * m2;
        int x = (int)(rem / m12);
        long long rem2 = rem - (long long)x * m12;
        int y = (int)(rem2 / m2);
        int z = (int)(rem2 - (long long)y * m2);
        long long idx = tid;
        int gx = x + sk0;
        int gy = y + sk1;
        int gz = z + sk2;
        int ix = gx >> 1;
        int iy = gy >> 1;
        int iz = gz >> 1;
        int rx = gx & 1;
        int ry = gy & 1;
        int rz = gz & 1;
        float wx0 = rx ? 0.5f : 1.0f;
        float wy0 = ry ? 0.5f : 1.0f;
        float wz0 = rz ? 0.5f : 1.0f;
        {intp_acc_init}
        for (int dx = 0; dx <= rx; ++dx) {{
            for (int dy = 0; dy <= ry; ++dy) {{
                float wxy = wx0 * wy0;
                for (int dz = 0; dz <= rz; ++dz) {{
                    float w = wxy * wz0;
                    long long pidx = (((long long)b * p0 + (ix + dx)) * p1 +
                                      (iy + dy)) * p2 + (iz + dz);
                    {intp_acc_term}
                }}
            }}
        }}
    """

    precond_module_src = f"""
        extern "C" __global__
        void gpaw_pc_scale_neg_cast_pad(
                const {t64}* __restrict__ res,
                {t32}* __restrict__ pad,
                const double* __restrict__ band_max,
                int nb, int n0, int n1, int n2,
                int p0, int p1, int p2,
                int off0, int off1, int off2) {{
            long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long nxyz = (long long)n0 * n1 * n2;
            long long total = (long long)nb * nxyz;
            if (tid >= total) return;
            int b = (int)(tid / nxyz);
            long long rem = tid - (long long)b * nxyz;
            long long n12 = (long long)n1 * n2;
            int x = (int)(rem / n12);
            long long rem2 = rem - (long long)x * n12;
            int y = (int)(rem2 / n2);
            int z = (int)(rem2 - (long long)y * n2);
            long long idx = tid;
            long long pidx = (((long long)b * p0 + (x + off0)) * p1 +
                              (y + off1)) * p2 + (z + off2);
            {s_scale_init}
        }}

        extern "C" __global__
        void gpaw_pc_pad_copy_f32(
                const {t32}* __restrict__ src,
                {t32}* __restrict__ pad,
                int nb, int n0, int n1, int n2,
                int p0, int p1, int p2,
                int off0, int off1, int off2) {{
            long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long nxyz = (long long)n0 * n1 * n2;
            long long total = (long long)nb * nxyz;
            if (tid >= total) return;
            int b = (int)(tid / nxyz);
            long long rem = tid - (long long)b * nxyz;
            long long n12 = (long long)n1 * n2;
            int x = (int)(rem / n12);
            long long rem2 = rem - (long long)x * n12;
            int y = (int)(rem2 / n2);
            int z = (int)(rem2 - (long long)y * n2);
            long long pidx = (((long long)b * p0 + (x + off0)) * p1 +
                              (y + off1)) * p2 + (z + off2);
            pad[pidx] = src[tid];
        }}

        extern "C" __global__
        void gpaw_pc_restrict_f32(
                const {t32}* __restrict__ pad,
                {t32}* __restrict__ out,
                int nb, int m0, int m1, int m2,
                int p0, int p1, int p2) {{
            long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long mxyz = (long long)m0 * m1 * m2;
            long long total = (long long)nb * mxyz;
            if (tid >= total) return;
            int b = (int)(tid / mxyz);
            long long rem = tid - (long long)b * mxyz;
            long long m12 = (long long)m1 * m2;
            int x = (int)(rem / m12);
            long long rem2 = rem - (long long)x * m12;
            int y = (int)(rem2 / m2);
            int z = (int)(rem2 - (long long)y * m2);
            long long idx = tid;
            {restrict_body}
        }}

        extern "C" __global__
        void gpaw_pc_laplace_f32(
                const {t32}* __restrict__ pad,
                {t32}* __restrict__ out,
                const float* __restrict__ coefs,
                const int* __restrict__ offsets,
                int npts,
                int nb, int n0, int n1, int n2,
                int p0, int p1, int p2) {{
            long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long nxyz = (long long)n0 * n1 * n2;
            long long total = (long long)nb * nxyz;
            if (tid >= total) return;
            int b = (int)(tid / nxyz);
            long long rem = tid - (long long)b * nxyz;
            long long n12 = (long long)n1 * n2;
            int x = (int)(rem / n12);
            long long rem2 = rem - (long long)x * n12;
            int y = (int)(rem2 / n2);
            int z = (int)(rem2 - (long long)y * n2);
            long long idx = tid;
            {laplace_body}
        }}

        extern "C" __global__
        void gpaw_pc_interpolate_f32(
                const {t32}* __restrict__ pad,
                {t32}* __restrict__ out,
                int nb, int m0, int m1, int m2,
                int p0, int p1, int p2,
                int sk0, int sk1, int sk2) {{
            {intp_core}
            {intp_store_f32}
        }}

        extern "C" __global__
        void gpaw_pc_interpolate_f32_to_f64(
                const {t32}* __restrict__ pad,
                {t64}* __restrict__ out,
                const double* __restrict__ band_max,
                int nb, int m0, int m1, int m2,
                int p0, int p1, int p2,
                int sk0, int sk1, int sk2) {{
            {intp_core}
            {s_intp_scale}
        }}
    """

    if hasattr(xp, 'RawModule'):
        mod = xp.RawModule(code=precond_module_src)
        scale_neg_cast_pad = mod.get_function('gpaw_pc_scale_neg_cast_pad')
        pad_copy_f32 = mod.get_function('gpaw_pc_pad_copy_f32')
        restrict_f32 = mod.get_function('gpaw_pc_restrict_f32')
        laplace_f32 = mod.get_function('gpaw_pc_laplace_f32')
        interpolate_f32 = mod.get_function('gpaw_pc_interpolate_f32')
        interpolate_f32_to_f64 = mod.get_function(
            'gpaw_pc_interpolate_f32_to_f64')
    else:
        scale_neg_cast_pad = xp.RawKernel(
            precond_module_src, 'gpaw_pc_scale_neg_cast_pad')
        pad_copy_f32 = xp.RawKernel(
            precond_module_src, 'gpaw_pc_pad_copy_f32')
        restrict_f32 = xp.RawKernel(
            precond_module_src, 'gpaw_pc_restrict_f32')
        laplace_f32 = xp.RawKernel(
            precond_module_src, 'gpaw_pc_laplace_f32')
        interpolate_f32 = xp.RawKernel(
            precond_module_src, 'gpaw_pc_interpolate_f32')
        interpolate_f32_to_f64 = xp.RawKernel(
            precond_module_src, 'gpaw_pc_interpolate_f32_to_f64')

    k_r1_d1_f64 = xp.ElementwiseKernel(
        'float64 s4',
        f'{ctype64} r1, {ctype64} d1',
        f'{elem_defs}{r1_d1_expr};',
        f'gpaw_pc_r1d1_{ctype64}',
    )
    k_d2_f32 = xp.ElementwiseKernel(
        f'{ctype32} q2, {ctype32} r2, float32 s16',
        f'{ctype32} d2',
        f'{elem_defs}{d2_expr};',
        f'gpaw_pc_d2_{ctype32}',
    )
    k_d2_f64 = xp.ElementwiseKernel(
        f'{ctype64} q2, {ctype64} r2, float64 s16',
        f'{ctype64} d2',
        f'{elem_defs}{d2_expr};',
        f'gpaw_pc_d2_{ctype64}',
    )
    k_d1_f32 = xp.ElementwiseKernel(
        f'{ctype32} q1, {ctype32} r1, float32 s4',
        f'{ctype32} d1',
        f'{elem_defs}{d1_expr};',
        f'gpaw_pc_d1_{ctype32}',
    )
    k_d1_f64 = xp.ElementwiseKernel(
        f'{ctype64} q1, {ctype64} r1, float64 s4',
        f'{ctype64} d1',
        f'{elem_defs}{d1_expr};',
        f'gpaw_pc_d1_{ctype64}',
    )
    k_d0_f64 = xp.ElementwiseKernel(
        f'{ctype64} q0, {ctype64} res, {ctype64} work_d0, float64 step',
        f'{ctype64} out_d0',
        f'{elem_defs}{d0_expr};',
        f'gpaw_pc_d0_{ctype64}',
    )

    cached = {
        'scale_neg_cast_pad': scale_neg_cast_pad,
        'pad_copy_f32': pad_copy_f32,
        'restrict_f32': restrict_f32,
        'laplace_f32': laplace_f32,
        'interpolate_f32': interpolate_f32,
        'interpolate_f32_to_f64': interpolate_f32_to_f64,
        'k_r1_d1_f64': k_r1_d1_f64,
        'k_d2_f32': k_d2_f32,
        'k_d2_f64': k_d2_f64,
        'k_d1_f32': k_d1_f32,
        'k_d1_f64': k_d1_f64,
        'k_d0_f64': k_d0_f64,
    }
    _GPU_PRECOND_KERNELS[key] = cached
    return cached


def _build_halo_plan(gd, pad_cd, neighborpad_cd, cfd: bool):
    """Precompute axis-by-axis boundary condition slices matching c/bc.cpp."""
    size1 = [int(x) for x in gd.n_c]
    size2 = [size1[i] + int(pad_cd[i, 0]) + int(pad_cd[i, 1])
             for i in range(3)]
    start = [int(pad_cd[i, 0]) for i in range(3)]
    size = list(size1)
    rank = gd.comm.rank
    interior = (slice(None),) + tuple(
        slice(start[i], start[i] + size1[i]) for i in range(3))

    def _box_slice(s, sz):
        return (slice(None),) + tuple(
            slice(s[k], s[k] + sz[k]) for k in range(3))

    axes = []
    for i in range(3):
        send_s = []
        send_sz = []
        recv_s = []
        recv_sz = []
        procs = [int(gd.neighbor_cd[i, 0]), int(gd.neighbor_cd[i, 1])]
        for d in range(2):
            ds = int(neighborpad_cd[i, d])
            dr = int(pad_cd[i, d])
            ss = list(start)
            szs = list(size)
            rs = list(start)
            szr = list(size)
            if d == 0:
                ss[i] = dr
                rs[i] = 0
            else:
                ss[i] = int(pad_cd[i, 0]) + size1[i] - ds
                rs[i] = int(pad_cd[i, 0]) + size1[i]
            szs[i] = ds
            szr[i] = dr
            send_s.append(ss)
            send_sz.append(szs)
            recv_s.append(rs)
            recv_sz.append(szr)
        ops = []
        for d in range(2):
            p = procs[d]
            ds = send_sz[d][i]
            dr = recv_sz[d][i]
            ops.append((
                d, p, rank,
                _box_slice(send_s[d], send_sz[d]),
                _box_slice(recv_s[d], recv_sz[d]),
                _box_slice(recv_s[1 - d], recv_sz[1 - d]),
                ds, dr, tuple(send_sz[d]), tuple(recv_sz[d])))
        axes.append(ops)
        if not cfd:
            start[i] = 0
            size[i] = size2[i]
    return tuple(size2), interior, axes


class Preconditioner:
    def __init__(self, gd0, kin0, dtype=float, block=1, xp=np, fp32=False):
        gd1 = gd0.coarsen()
        gd2 = gd1.coarsen()
        self._gd0 = gd0
        self._gd1 = gd1
        self._gd2 = gd2
        self._dtype = dtype
        self._block = block
        self.kin0 = kin0
        self.kin1 = Laplace(gd1, -0.5, 1, dtype, xp=xp)
        self.kin2 = Laplace(gd2, -0.5, 1, dtype, xp=xp)
        self.scratch0 = gd0.empty((2, block), dtype, False, xp=xp)
        self._scratch1 = None
        self._scratch2 = None
        self.step = 0.66666666 / kin0.get_diagonal_element()

        self.restrictor_object0 = Transformer(gd0, gd1, 1, dtype, xp=xp)
        self.restrictor_object1 = Transformer(gd1, gd2, 1, dtype, xp=xp)
        self.interpolator_object2 = Transformer(gd2, gd1, 1, dtype, xp=xp)
        self.interpolator_object1 = Transformer(gd1, gd0, 1, dtype, xp=xp)
        self.restrictor0 = self.restrictor_object0.apply
        self.restrictor1 = self.restrictor_object1.apply
        self.interpolator2 = self.interpolator_object2.apply
        self.interpolator1 = self.interpolator_object1.apply
        self.xp = xp
        self.fp32 = bool(fp32)

        kin0_op = getattr(self.kin0, 'operator', None)
        kin1_op = getattr(self.kin1, 'operator', None)
        kin2_op = getattr(self.kin2, 'operator', None)
        t_objs = (self.restrictor_object0,
                  self.restrictor_object1,
                  self.interpolator_object1,
                  self.interpolator_object2)
        if (xp is np and kin0_op is not None and kin1_op is not None
                and kin2_op is not None
                and all(hasattr(t, 'transformer') for t in t_objs)):
            transformers = tuple(t.transformer for t in t_objs)
            if debug:
                transformers = tuple(
                    getattr(t, 'transformer', t) for t in transformers)
            self._c_args = transformers + (kin0_op, kin1_op, kin2_op)
            self.use_c_precond = True
        else:
            self._c_args = None
            self.use_c_precond = False

        t_raws = tuple(
            t if hasattr(t, 'pad_cd') else getattr(t, 'transformer', t)
            for t in t_objs)
        self._use_gpu_fp32 = (
            xp is not np and self.fp32
            and hasattr(self.kin1, 'coef_p') and hasattr(self.kin2, 'coef_p')
            and all(hasattr(t, 'pad_cd') for t in t_raws))

        self._fp32_scratch1 = None
        self._fp32_scratch2 = None
        self._fp32_scratch_cache = {}
        self._gpu_fp32_state = None
        if self._use_gpu_fp32:
            fp32_dtype = (np.float32 if np.issubdtype(dtype, np.floating)
                          else np.complex64)
            self._fp32_dtype = fp32_dtype
            self._fp32_scratch1 = gd1.empty((3, block), fp32_dtype, False,
                                            xp=xp)
            self._fp32_scratch2 = gd2.empty((3, block), fp32_dtype, False,
                                            xp=xp)
            self._init_gpu_fp32_state(t_raws, fp32_dtype)
        elif not (self.use_c_precond and self.fp32 and self.xp is np):
            self._scratch1 = gd1.empty((3, block), dtype, False, xp=xp)
            self._scratch2 = gd2.empty((3, block), dtype, False, xp=xp)
        self._scratch_cache = {}

    def _init_gpu_fp32_state(self, t_raws, fp32_dtype) -> None:
        xp = self.xp
        rest0, rest1, intp1, intp2 = t_raws
        gd0, gd1, gd2 = self._gd0, self._gd1, self._gd2
        pad_1 = np.ones((3, 2), dtype=int)

        def _comm_for(gd):
            if gd.comm.size > 1 and not GPU_AWARE_MPI and not isinstance(
                    gd.comm, CuPyMPI):
                return CuPyMPI(gd.comm)
            return gd.comm

        plan_r0 = _build_halo_plan(gd0, rest0.pad_cd, rest0.neighborpad_cd,
                                   False)
        plan_k1 = _build_halo_plan(gd1, pad_1, pad_1, bool(self.kin1.cfd))
        plan_r1 = _build_halo_plan(gd1, rest1.pad_cd, rest1.neighborpad_cd,
                                   False)
        plan_k2 = _build_halo_plan(gd2, pad_1, pad_1, bool(self.kin2.cfd))
        plan_i2 = _build_halo_plan(gd2, intp2.pad_cd, intp2.neighborpad_cd,
                                   False)
        plan_i1 = _build_halo_plan(gd1, intp1.pad_cd, intp1.neighborpad_cd,
                                   False)

        max_p0 = tuple(max(plan_r0[0][c], int(gd0.n_c[c])) for c in range(3))
        max_p1 = tuple(max(plan_k1[0][c], plan_r1[0][c], plan_i1[0][c])
                       for c in range(3))
        max_p2 = tuple(max(plan_k2[0][c], plan_i2[0][c]) for c in range(3))

        max_halo_recv = 0
        max_halo_send = 0
        for plan in (plan_r0, plan_k1, plan_r1, plan_k2, plan_i2, plan_i1):
            for ops in plan[2]:
                for (_d, p, _r, _ss, _rs, _cs, ds, dr, ssz, rsz) in ops:
                    if p >= 0 and p != _r:
                        if dr > 0:
                            max_halo_recv = max(max_halo_recv,
                                                int(np.prod(rsz)))
                        if ds > 0:
                            max_halo_send = max(max_halo_send,
                                                int(np.prod(ssz)))

        is_real = bool(np.issubdtype(self._dtype, np.floating))
        halo_recv_bufs = (
            tuple(xp.empty(self._block * max_halo_recv, dtype=fp32_dtype)
                  for _ in range(2))
            if max_halo_recv > 0 else ())
        halo_send_bufs = (
            tuple(xp.empty(self._block * max_halo_send, dtype=fp32_dtype)
                  for _ in range(2))
            if max_halo_send > 0 else ())
        state = {
            'is_real': is_real,
            'comm0': _comm_for(gd0),
            'comm1': _comm_for(gd1),
            'comm2': _comm_for(gd2),
            'plan_r0': plan_r0,
            'plan_k1': plan_k1,
            'plan_r1': plan_r1,
            'plan_k2': plan_k2,
            'plan_i2': plan_i2,
            'plan_i1': plan_i1,
            'pad0_buf': xp.empty((self._block,) + max_p0, dtype=fp32_dtype),
            'pad1_buf': xp.empty((self._block,) + max_p1, dtype=fp32_dtype),
            'pad2_buf': xp.empty((self._block,) + max_p2, dtype=fp32_dtype),
            'halo_recv_bufs': halo_recv_bufs,
            'halo_send_bufs': halo_send_bufs,
            'bmax_comm_buf': np.empty(2 * self._block, dtype=np.float64),
            'phase_cache': (None, None),
            'skip0_i2': tuple(int(x) for x in intp2.skip_cd[:, 0]),
            'skip0_i1': tuple(int(x) for x in intp1.skip_cd[:, 0]),
            'skip_cd_i2': intp2.skip_cd,
            'skip_cd_i1': intp1.skip_cd,
            'kin1_coefs_cpu': self.kin1.coef_p,
            'kin1_offsets_cpu': self.kin1.offset_pc,
            'kin2_coefs_cpu': self.kin2.coef_p,
            'kin2_offsets_cpu': self.kin2.offset_pc,
        }
        if not cupy_is_fake:
            state['kin1_coefs_gpu'] = xp.asarray(self.kin1.coef_p,
                                                 dtype=np.float32)
            state['kin1_offsets_gpu'] = xp.asarray(
                np.asarray(self.kin1.offset_pc, dtype=np.int32).ravel(),
                dtype=np.int32)
            state['kin2_coefs_gpu'] = xp.asarray(self.kin2.coef_p,
                                                 dtype=np.float32)
            state['kin2_offsets_gpu'] = xp.asarray(
                np.asarray(self.kin2.offset_pc, dtype=np.int32).ravel(),
                dtype=np.int32)
        self._gpu_fp32_state = state

    @property
    def scratch1(self):
        if self._scratch1 is None:
            self._scratch1 = self._gd1.empty(
                (3, self._block), self._dtype, False, xp=self.xp)
        return self._scratch1

    @scratch1.setter
    def scratch1(self, value):
        self._scratch1 = value

    @property
    def scratch2(self):
        if self._scratch2 is None:
            self._scratch2 = self._gd2.empty(
                (3, self._block), self._dtype, False, xp=self.xp)
        return self._scratch2

    @scratch2.setter
    def scratch2(self, value):
        self._scratch2 = value

    def _get_scratch_views(self, nb):
        views = self._scratch_cache.get(nb)
        if views is None:
            d0_buf = self.scratch0[0, :nb]
            q0 = self.scratch0[1, :nb]
            r1 = self.scratch1[0, :nb]
            d1 = self.scratch1[1, :nb]
            q1 = self.scratch1[2, :nb]
            r2 = self.scratch2[0, :nb]
            d2 = self.scratch2[1, :nb]
            q2 = self.scratch2[2, :nb]
            views = (d0_buf, q0, r1, d1, q1, r2, d2, q2)
            self._scratch_cache[nb] = views
        return views

    def _get_fp32_scratch_views(self, nb):
        views = self._fp32_scratch_cache.get(nb)
        if views is None:
            d0_buf = self.scratch0[0, :nb]
            q0 = self.scratch0[1, :nb]
            r1 = self._fp32_scratch1[0, :nb]
            d1 = self._fp32_scratch1[1, :nb]
            q1 = self._fp32_scratch1[2, :nb]
            r2 = self._fp32_scratch2[0, :nb]
            d2 = self._fp32_scratch2[1, :nb]
            q2 = self._fp32_scratch2[2, :nb]
            views = (d0_buf, q0, r1, d1, q1, r2, d2, q2)
            self._fp32_scratch_cache[nb] = views
        return views

    def _halo_exchange_fp32(self, pad_arr, plan, comm, phases, is_real: bool,
                            phases_f32=None):
        xp = self.xp
        st = self._gpu_fp32_state
        recv_pool = st['halo_recv_bufs']
        send_pool = st['halo_send_bufs']
        _, _, axes = plan
        rank = comm.rank
        nb = pad_arr.shape[0]
        for i, ops in enumerate(axes):
            reqs = []
            recvs = []
            sbufs = []
            for (d, p, _r, send_sl, recv_sl, copy_dst_sl,
                 ds, dr, send_sz, recv_sz) in ops:
                if p < 0:
                    if dr > 0:
                        pad_arr[recv_sl] = 0.0
                elif p >= 0 and p != rank and dr > 0:
                    nelems = nb * int(np.prod(recv_sz))
                    if recv_pool:
                        rbuf = recv_pool[d][:nelems].reshape((nb,) + recv_sz)
                    else:
                        rbuf = xp.empty((nb,) + recv_sz, dtype=pad_arr.dtype)
                    reqs.append(comm.receive(
                        rbuf, p, tag=d + 1000 * i, block=False))
                    recvs.append((recv_sl, rbuf))
            for (d, p, _r, send_sl, recv_sl, copy_dst_sl,
                 ds, dr, send_sz, recv_sz) in ops:
                if p == rank:
                    if ds > 0:
                        if is_real:
                            pad_arr[copy_dst_sl] = pad_arr[send_sl]
                        else:
                            ph = (phases_f32[i][d]
                                  if phases_f32 is not None
                                  else xp.asarray(complex(phases[i, d]),
                                                  dtype=pad_arr.dtype))
                            pad_arr[copy_dst_sl] = pad_arr[send_sl] * ph
                elif p >= 0 and ds > 0:
                    nelems = nb * int(np.prod(send_sz))
                    if send_pool:
                        sbuf = send_pool[d][:nelems].reshape((nb,) + send_sz)
                        if is_real:
                            sbuf[...] = pad_arr[send_sl]
                        else:
                            ph = (phases_f32[i][d]
                                  if phases_f32 is not None
                                  else xp.asarray(complex(phases[i, d]),
                                                  dtype=pad_arr.dtype))
                            xp.multiply(pad_arr[send_sl], ph, sbuf)
                    else:
                        if is_real:
                            sbuf = xp.ascontiguousarray(pad_arr[send_sl])
                        else:
                            ph = (phases_f32[i][d]
                                  if phases_f32 is not None
                                  else xp.asarray(complex(phases[i, d]),
                                                  dtype=pad_arr.dtype))
                            sbuf = xp.ascontiguousarray(pad_arr[send_sl] * ph)
                    sbufs.append(sbuf)
                    reqs.append(comm.send(
                        sbuf, p, tag=(1 - d) + 1000 * i, block=False))
            if reqs:
                comm.waitall(reqs)
            for recv_sl, rbuf in recvs:
                pad_arr[recv_sl] = rbuf

    def _pad_view(self, buf_name: str, nb: int, pshape: tuple[int, int, int]):
        buf = self._gpu_fp32_state[buf_name]
        p0, p1, p2 = pshape
        total = nb * p0 * p1 * p2
        return buf.ravel()[:total].reshape((nb, p0, p1, p2))

    def _fp32_restrict(self, pad_arr, out_arr):
        xp = self.xp
        if not cupy_is_fake:
            is_real = self._gpu_fp32_state['is_real']
            kern = _get_gpu_precond_kernels(xp, is_real)['restrict_f32']
            nb, m0, m1, m2 = out_arr.shape
            _, p0, p1, p2 = pad_arr.shape
            total = nb * m0 * m1 * m2
            if total > 0:
                threads = 256
                blocks = (total + threads - 1) // threads
                kern((blocks,), (threads,),
                     (pad_arr, out_arr, nb, m0, m1, m2, p0, p1, p2))
            return
        wz = (0.5 * pad_arr[:, :, :, 1:-1:2] +
              0.25 * (pad_arr[:, :, :, 0:-2:2] + pad_arr[:, :, :, 2::2]))
        wy = (0.5 * wz[:, :, 1:-1:2, :] +
              0.25 * (wz[:, :, 0:-2:2, :] + wz[:, :, 2::2, :]))
        out_arr[:] = (0.5 * wy[:, 1:-1:2, :, :] +
                      0.25 * (wy[:, 0:-2:2, :, :] + wy[:, 2::2, :, :]))

    def _fp32_laplace(self, src_arr, out_arr, plan, comm, phases, level: int,
                      phases_f32=None):
        xp = self.xp
        st = self._gpu_fp32_state
        is_real = st['is_real']
        pshape, interior, _ = plan
        nb, n0, n1, n2 = src_arr.shape
        pad_arr = self._pad_view(f'pad{level}_buf', nb, pshape)
        if not cupy_is_fake:
            kernels = _get_gpu_precond_kernels(xp, is_real)
            total = nb * n0 * n1 * n2
            if total > 0:
                threads = 256
                blocks = (total + threads - 1) // threads
                kernels['pad_copy_f32'](
                    (blocks,), (threads,),
                    (src_arr, pad_arr, nb, n0, n1, n2,
                     pshape[0], pshape[1], pshape[2], 1, 1, 1))
        else:
            pad_arr[interior] = src_arr
        self._halo_exchange_fp32(
            pad_arr, plan, comm, phases, is_real, phases_f32=phases_f32)
        if not cupy_is_fake:
            kernels = _get_gpu_precond_kernels(xp, is_real)
            coefs = st[f'kin{level}_coefs_gpu']
            offsets = st[f'kin{level}_offsets_gpu']
            npts = int(coefs.size)
            total = nb * n0 * n1 * n2
            if total > 0:
                threads = 256
                blocks = (total + threads - 1) // threads
                kernels['laplace_f32'](
                    (blocks,), (threads,),
                    (pad_arr, out_arr, coefs, offsets, npts,
                     nb, n0, n1, n2, pshape[0], pshape[1], pshape[2]))
            return
        coefs_cpu = st[f'kin{level}_coefs_cpu']
        offsets_cpu = st[f'kin{level}_offsets_cpu']
        ox0, oy0, oz0 = (int(v) for v in offsets_cpu[0])
        out_arr[:] = (
            float(coefs_cpu[0]) *
            pad_arr[:, 1 + ox0:1 + ox0 + n0,
                    1 + oy0:1 + oy0 + n1,
                    1 + oz0:1 + oz0 + n2])
        for c, (ox, oy, oz) in zip(coefs_cpu[1:], offsets_cpu[1:]):
            ox_i, oy_i, oz_i = int(ox), int(oy), int(oz)
            out_arr += (
                float(c) *
                pad_arr[:, 1 + ox_i:1 + ox_i + n0,
                        1 + oy_i:1 + oy_i + n1,
                        1 + oz_i:1 + oz_i + n2])

    def _fp32_interpolate_1d_axis(
            self, arr, n_out: int, skip0: int, axis: int):
        xp = self.xp
        shape = list(arr.shape)
        shape[axis] = n_out
        out = xp.empty(tuple(shape), dtype=arr.dtype)
        s_dst_even = [slice(None)] * 4
        s_dst_odd = [slice(None)] * 4
        s_src0 = [slice(None)] * 4
        s_src1 = [slice(None)] * 4
        s_src_even = [slice(None)] * 4
        if skip0 == 0:
            n_even = (n_out + 1) // 2
            n_odd = n_out // 2
            s_dst_even[axis] = slice(0, None, 2)
            s_dst_odd[axis] = slice(1, None, 2)
            s_src_even[axis] = slice(0, n_even)
            s_src0[axis] = slice(0, n_odd)
            s_src1[axis] = slice(1, n_odd + 1)
        else:
            n_odd = (n_out + 1) // 2
            n_even = n_out // 2
            s_dst_odd[axis] = slice(0, None, 2)
            s_dst_even[axis] = slice(1, None, 2)
            s_src_even[axis] = slice(1, 1 + n_even)
            s_src0[axis] = slice(0, n_odd)
            s_src1[axis] = slice(1, n_odd + 1)
        if n_even > 0:
            out[tuple(s_dst_even)] = arr[tuple(s_src_even)]
        if n_odd > 0:
            out[tuple(s_dst_odd)] = 0.5 * (
                arr[tuple(s_src0)] + arr[tuple(s_src1)])
        return out

    def _fp32_interpolate(self, pad_arr, out_arr, skip0_xyz,
                          band_max=None, to_f64: bool = False):
        xp = self.xp
        st = self._gpu_fp32_state
        is_real = st['is_real']
        if not cupy_is_fake:
            kernels = _get_gpu_precond_kernels(xp, is_real)
            nb, m0, m1, m2 = out_arr.shape
            _, p0, p1, p2 = pad_arr.shape
            sk0, sk1, sk2 = skip0_xyz
            total = nb * m0 * m1 * m2
            if total > 0:
                threads = 256
                blocks = (total + threads - 1) // threads
                if to_f64:
                    kernels['interpolate_f32_to_f64'](
                        (blocks,), (threads,),
                        (pad_arr, out_arr, band_max,
                         nb, m0, m1, m2, p0, p1, p2, sk0, sk1, sk2))
                else:
                    kernels['interpolate_f32'](
                        (blocks,), (threads,),
                        (pad_arr, out_arr,
                         nb, m0, m1, m2, p0, p1, p2, sk0, sk1, sk2))
            return
        nb, m0, m1, m2 = out_arr.shape
        sk0, sk1, sk2 = skip0_xyz
        w = self._fp32_interpolate_1d_axis(pad_arr, m2, sk2, 3)
        w = self._fp32_interpolate_1d_axis(w, m1, sk1, 2)
        w = self._fp32_interpolate_1d_axis(w, m0, sk0, 1)
        if to_f64:
            bmax_np = as_np(band_max)
            scale_np = np.where(
                ~np.isfinite(bmax_np), 1.0,
                np.where((bmax_np == 0.0) | (bmax_np < 1e-300), 0.0, bmax_np))
            out_arr[:] = (w.astype(out_arr.dtype) *
                          xp.asarray(scale_np, dtype=np.float64)[
                              :, None, None, None])
        else:
            out_arr[:] = w

    def _call_gpu_fp32(self, residuals, d0, phases, *, aliased: bool = False):
        xp = self.xp
        st = self._gpu_fp32_state
        is_real = st['is_real']
        nb = len(residuals)
        d0_buf, q0, r1, d1, q1, r2, d2, q2 = self._get_fp32_scratch_views(nb)
        step = self.step
        if is_real:
            phases_f32 = None
        else:
            ph_key = np.asarray(phases, dtype=np.complex128).tobytes()
            cached_key, cached_ph = st['phase_cache']
            if cached_key != ph_key:
                phases_dev = xp.asarray(phases, dtype=self._fp32_dtype)
                cached_ph = tuple(
                    (phases_dev[i, 0], phases_dev[i, 1]) for i in range(3))
                st['phase_cache'] = (ph_key, cached_ph)
            phases_f32 = cached_ph

        # Per-band max(|residuals|) with NaN & subnormal preservation
        if residuals.size == 0:
            band_max = xp.zeros(nb, dtype=np.float64)
        else:
            band_max = xp.max(
                xp.abs(residuals.view(np.float64)).reshape((nb, -1)), axis=1)
        comm0 = st['comm0']
        if comm0.size > 1:
            comm_buf = st['bmax_comm_buf'][:2 * nb]
            bmax_np = as_np(band_max)
            nan_mask = np.isnan(bmax_np)
            comm_buf[:nb] = np.where(nan_mask, 0.0, bmax_np)
            comm_buf[nb:] = nan_mask.astype(np.float64)
            comm0.max(comm_buf)
            has_nan = comm_buf[nb:] > 0.0
            if has_nan.any():
                comm_buf[:nb][has_nan] = np.nan
            band_max = xp.asarray(comm_buf[:nb], dtype=np.float64)

        # 1. Scale, negate, cast residuals -> pad0_buf & restrict -> r1 (fp32)
        plan_r0 = st['plan_r0']
        pshape0, interior0, _ = plan_r0
        pad0 = self._pad_view('pad0_buf', nb, pshape0)
        n0, n1, n2 = residuals.shape[1:]
        if not cupy_is_fake:
            kernels = _get_gpu_precond_kernels(xp, is_real)
            total0 = nb * n0 * n1 * n2
            if total0 > 0:
                threads = 256
                blocks = (total0 + threads - 1) // threads
                kernels['scale_neg_cast_pad'](
                    (blocks,), (threads,),
                    (residuals, pad0, band_max, nb, n0, n1, n2,
                     pshape0[0], pshape0[1], pshape0[2],
                     interior0[1].start, interior0[2].start,
                     interior0[3].start))
        else:
            bmax_np = as_np(band_max)
            inv_np = np.ones_like(bmax_np)
            zero_mask = np.isfinite(bmax_np) & (
                (bmax_np == 0.0) | (bmax_np < 1e-300))
            inv_np[zero_mask] = 0.0
            valid_mask = np.isfinite(bmax_np) & (~zero_mask)
            np.divide(1.0, bmax_np, out=inv_np, where=valid_mask)
            inv_xp = xp.asarray(inv_np, dtype=np.float64)[:, None, None, None]
            pad0[interior0] = (-residuals * inv_xp).astype(self._fp32_dtype)

        self._halo_exchange_fp32(
            pad0, plan_r0, comm0, phases, is_real, phases_f32=phases_f32)
        self._fp32_restrict(pad0, r1)

        # 2. Coarse level 1 -> 2 -> 1 in fp32
        s4 = np.float32(4.0 * step)
        s16 = np.float32(16.0 * step)
        if not cupy_is_fake:
            xp.multiply(r1, s4, out=d1)
        else:
            xp.multiply(r1, xp.asarray(s4, dtype=np.float32), d1)

        self._fp32_laplace(
            d1, q1, st['plan_k1'], st['comm1'], phases, 1,
            phases_f32=phases_f32)
        q1 -= r1

        plan_r1 = st['plan_r1']
        pshape1, interior1, _ = plan_r1
        pad1 = self._pad_view('pad1_buf', nb, pshape1)
        if not cupy_is_fake:
            kernels = _get_gpu_precond_kernels(xp, is_real)
            _, m1_0, m1_1, m1_2 = q1.shape
            total1 = nb * m1_0 * m1_1 * m1_2
            if total1 > 0:
                threads = 256
                blocks = (total1 + threads - 1) // threads
                kernels['pad_copy_f32'](
                    (blocks,), (threads,),
                    (q1, pad1, nb, m1_0, m1_1, m1_2,
                     pshape1[0], pshape1[1], pshape1[2],
                     interior1[1].start, interior1[2].start,
                     interior1[3].start))
        else:
            pad1[interior1] = q1
        self._halo_exchange_fp32(
            pad1, plan_r1, st['comm1'], phases, is_real,
            phases_f32=phases_f32)
        self._fp32_restrict(pad1, r2)

        if not cupy_is_fake:
            xp.multiply(r2, s16, out=d2)
        else:
            xp.multiply(r2, xp.asarray(s16, dtype=np.float32), d2)

        self._fp32_laplace(
            d2, q2, st['plan_k2'], st['comm2'], phases, 2,
            phases_f32=phases_f32)
        if not cupy_is_fake:
            kernels['k_d2_f32'](q2, r2, s16, d2)
        else:
            q2 -= r2
            q2 *= float(s16)
            d2 -= q2

        plan_i2 = st['plan_i2']
        pshape2, interior2, _ = plan_i2
        pad2 = self._pad_view('pad2_buf', nb, pshape2)
        if not cupy_is_fake:
            _, m2_0, m2_1, m2_2 = d2.shape
            total2 = nb * m2_0 * m2_1 * m2_2
            if total2 > 0:
                threads = 256
                blocks = (total2 + threads - 1) // threads
                kernels['pad_copy_f32'](
                    (blocks,), (threads,),
                    (d2, pad2, nb, m2_0, m2_1, m2_2,
                     pshape2[0], pshape2[1], pshape2[2],
                     interior2[1].start, interior2[2].start,
                     interior2[3].start))
        else:
            pad2[interior2] = d2
        self._halo_exchange_fp32(
            pad2, plan_i2, st['comm2'], phases, is_real,
            phases_f32=phases_f32)
        self._fp32_interpolate(pad2, q1, st['skip0_i2'])

        d1 -= q1
        self._fp32_laplace(
            d1, q1, st['plan_k1'], st['comm1'], phases, 1,
            phases_f32=phases_f32)
        if not cupy_is_fake:
            kernels['k_d1_f32'](q1, r1, s4, d1)
        else:
            q1 -= r1
            q1 *= float(s4)
            d1 -= q1
            d1 *= -1.0

        # 3. Interpolate d1 -> work_d0 (fp64) with band_max rescale & fine step
        plan_i1 = st['plan_i1']
        pshape1_i, interior1_i, _ = plan_i1
        pad1_i = self._pad_view('pad1_buf', nb, pshape1_i)
        if not cupy_is_fake:
            _, m1_0, m1_1, m1_2 = d1.shape
            total1 = nb * m1_0 * m1_1 * m1_2
            if total1 > 0:
                threads = 256
                blocks = (total1 + threads - 1) // threads
                kernels['pad_copy_f32'](
                    (blocks,), (threads,),
                    (d1, pad1_i, nb, m1_0, m1_1, m1_2,
                     pshape1_i[0], pshape1_i[1], pshape1_i[2],
                     interior1_i[1].start, interior1_i[2].start,
                     interior1_i[3].start))
        else:
            pad1_i[interior1_i] = d1
        self._halo_exchange_fp32(
            pad1_i, plan_i1, st['comm1'], phases, is_real,
            phases_f32=phases_f32)

        work_d0 = d0_buf if aliased else d0
        self._fp32_interpolate(
            pad1_i, work_d0, st['skip0_i1'], band_max=band_max, to_f64=True)

        self.kin0.apply(work_d0, q0, phases)
        if not cupy_is_fake:
            kernels['k_d0_f64'](q0, residuals, work_d0, float(step), d0)
        else:
            q0 -= residuals
            q0 *= float(step)
            work_d0 -= q0
            work_d0 *= -1.0
            if work_d0 is not d0:
                d0[:] = work_d0
        return d0

    def calculate_kinetic_energy(self, psit_xG, kpt):
        return None

    def __call__(self, residuals, kpt=None, ekin=None, out=None, phases=None):
        if residuals.ndim == 3:
            if out is None:
                return self.__call__(residuals[np.newaxis], kpt,
                                     phases=phases)[0]
            return self.__call__(residuals[np.newaxis], kpt,
                                 out=out[np.newaxis], phases=phases)[0]

        if phases is None:
            phases = kpt.phase_cd

        nb = len(residuals)  # number of bands
        nb0 = self.scratch0.shape[1]
        shares_fn = getattr(self.xp, 'shares_memory', None)
        if nb > nb0:
            assert out is not None
            aliased = (out is residuals) or (
                shares_fn is not None and bool(shares_fn(out, residuals)))
            src_all = residuals.copy() if aliased else residuals
            for n1 in range(0, nb, nb0):
                self(src_all[n1:n1 + nb0], kpt, out=out[n1:n1 + nb0],
                     phases=phases)
            return out

        step = self.step
        d0_buf = self.scratch0[0, :nb]
        q0 = self.scratch0[1, :nb]
        d0 = d0_buf if out is None else out
        aliased = (d0 is residuals) or (
            shares_fn is not None and bool(shares_fn(d0, residuals)))
        if (self.use_c_precond and self.xp is np and self._c_args is not None
                and residuals.flags.c_contiguous and d0.flags.c_contiguous
                and residuals.dtype == self.scratch0.dtype
                and d0.dtype == residuals.dtype
                and d0.dtype in (np.float64, np.complex128)
                and not aliased):
            if self.fp32:
                cgpaw.fd_precond(*self._c_args,
                                 d0, q0, None, None, None, None, None, None,
                                 residuals, None, step, phases, 1)
            else:
                _, _, r1, d1, q1, r2, d2, q2 = self._get_scratch_views(nb)
                cgpaw.fd_precond(*self._c_args,
                                 d0, q0, r1, d1, q1, r2, d2, q2,
                                 residuals, None, step, phases, 0)
            return d0

        if (self._use_gpu_fp32 and self.xp is not np
                and residuals.flags.c_contiguous and d0.flags.c_contiguous
                and residuals.dtype == self.scratch0.dtype
                and d0.dtype == residuals.dtype
                and d0.dtype in (np.float64, np.complex128)):
            src_r = residuals.copy() if aliased else residuals
            return self._call_gpu_fp32(src_r, d0, phases, aliased=False)

        d0_buf, q0, r1, d1, q1, r2, d2, q2 = self._get_scratch_views(nb)
        self.restrictor0(residuals, r1, phases)
        use_gpu_kernels = (self.xp is not np and not cupy_is_fake
                           and residuals.dtype in (np.float64, np.complex128)
                           and r1.dtype == residuals.dtype)
        if use_gpu_kernels:
            is_real = bool(np.issubdtype(residuals.dtype, np.floating))
            kernels = _get_gpu_precond_kernels(self.xp, is_real)
            kernels['k_r1_d1_f64'](float(4.0 * step), r1, d1)
        else:
            r1 *= -1.0
            if self.xp is np:
                np.multiply(r1, 4.0 * step, out=d1)
            else:
                d1[:] = r1
                d1 *= 4.0 * step
        self.kin1.apply(d1, q1, phases)
        q1 -= r1
        self.restrictor1(q1, r2, phases)
        if self.xp is np:
            np.multiply(r2, 16.0 * step, out=d2)
        elif not cupy_is_fake:
            self.xp.multiply(r2, 16.0 * step, out=d2)
        else:
            d2[:] = r2
            d2 *= 16.0 * step
        self.kin2.apply(d2, q2, phases)
        if use_gpu_kernels:
            kernels['k_d2_f64'](q2, r2, float(16.0 * step), d2)
        else:
            q2 -= r2
            q2 *= 16.0 * step
            d2 -= q2
        self.interpolator2(d2, q1, phases)
        d1 -= q1
        self.kin1.apply(d1, q1, phases)
        if use_gpu_kernels:
            kernels['k_d1_f64'](q1, r1, float(4.0 * step), d1)
        else:
            q1 -= r1
            q1 *= 4.0 * step
            d1 -= q1
            d1 *= -1.0
        work_d0 = d0_buf if aliased else d0
        self.interpolator1(d1, work_d0, phases)
        self.kin0.apply(work_d0, q0, phases)
        if use_gpu_kernels:
            kernels['k_d0_f64'](q0, residuals, work_d0, float(step), d0)
        else:
            q0 -= residuals
            q0 *= step
            work_d0 -= q0
            work_d0 *= -1.0
            if work_d0 is not d0:
                d0[:] = work_d0
        return d0
