/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Copyright (C) 2005-2020  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information.

 Pure C implementation of preconditioner                           */


#include "python_utils.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#include "extensions.h"
#include "gpaw_utils.h"
#include "operators.h"
#include "transformers.h"
#include "threading.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>  // for memcpy
#include <cassert>
#include <type_traits>
#include <vector>

#ifndef MPI_MAX
#define MPI_MAX 0
#endif

void bmgs_fd_f(const bmgsstencil* s, const float* GPAW_RESTRICT a,
               float* GPAW_RESTRICT b);
void bmgs_fd_fz(const bmgsstencil* s, const float_complex* GPAW_RESTRICT a,
                float_complex* GPAW_RESTRICT b);
void apply_worker_epilogue(OperatorObject *self, int chunksize, int start,
                           int end, int thread_id, int nthreads,
                           const double* in, const double* rhs, double* out,
                           double alpha, double beta,
                           bool real, const double_complex* ph);
void transapply_worker_restrict_dual(TransformerObject *self, int chunksize,
                                     int start, int end, int thread_id,
                                     int nthreads,
                                     const double* in,
                                     double* out_r, double* out_d,
                                     double scale, bool negate,
                                     bool real, const double_complex* ph);
void transapply_worker_interp_sub(TransformerObject *self, int chunksize,
                                  int start, int end, int thread_id,
                                  int nthreads,
                                  const double* in,
                                  double* out_d, double* scratch_q,
                                  bool real, const double_complex* ph);

static inline float flush_denorm_f(float v)
{
    return (std::fabs(v) < 1e-30f) ? 0.0f : v;
}

template <int K, typename T>
static void restrict1D_f(const T* a, int n, ptrdiff_t m, T* GPAW_RESTRICT b)
{
    a += K - 1;
    const int len = (n - K * 2 + 3) / 2;
    if (len <= 0 || m <= 0)
        return;
    constexpr ptrdiff_t JB = 32;
    for (ptrdiff_t jb = 0; jb < m; jb += JB) {
        const ptrdiff_t jend = (jb + JB < m) ? (jb + JB) : m;
        for (int i = 0; i < len; i++) {
            const T* aa_base = a + jb * n + 2 * i;
            T* GPAW_RESTRICT bb = b + (ptrdiff_t)i * m;
            for (ptrdiff_t j = jb; j < jend; j++) {
                const T* aa = aa_base + (j - jb) * n;
                if constexpr (K == 2)
                    bb[j] = 0.5f * (aa[0] + 0.5f * (aa[1] + aa[-1]));
                else if constexpr (K == 4)
                    bb[j] = 0.5f * (aa[0] +
                                    0.5625f * (aa[1] + aa[-1]) +
                                   -0.0625f * (aa[3] + aa[-3]));
                else if constexpr (K == 6)
                    bb[j] = 0.5f * (aa[0] +
                                    0.58593750f * (aa[1] + aa[-1]) +
                                   -0.09765625f * (aa[3] + aa[-3]) +
                                    0.01171875f * (aa[5] + aa[-5]));
                else
                    bb[j] = 0.5f * (aa[0] +
                                    0.59814453125f * (aa[1] + aa[-1]) +
                                   -0.11962890625f * (aa[3] + aa[-3]) +
                                    0.02392578125f * (aa[5] + aa[-5]) +
                                   -0.00244140625f * (aa[7] + aa[-7]));
            }
        }
    }
}

template <int ND, bool HAS_DUAL>
static void restrict_k2_3d_box_f(const float* GPAW_RESTRICT src,
                                 const int src_n[3],
                                 const int nb[3],
                                 const int shift[3],
                                 int x0, int x1, int y0, int y1,
                                 int z0, int z1,
                                 float* GPAW_RESTRICT b,
                                 float* GPAW_RESTRICT b2,
                                 float scale,
                                 float* GPAW_RESTRICT line)
{
    if (x0 >= x1 || y0 >= y1 || z0 >= z1)
        return;
    const ptrdiff_t n2f = (ptrdiff_t)src_n[2] * ND;
    const ptrdiff_t n12f = (ptrdiff_t)src_n[1] * n2f;
    const ptrdiff_t nb2f = (ptrdiff_t)nb[2] * ND;
    const ptrdiff_t k_beg = (ptrdiff_t)(2 * z0 - shift[2]) * ND;
    const ptrdiff_t k_len = (ptrdiff_t)(2 * (z1 - z0) + 1) * ND;
    const int nz = z1 - z0;

    for (int i0 = x0; i0 < x1; i0++) {
        const ptrdiff_t x = 2 * i0 + 1 - shift[0];
        const float* pxm = src + (x - 1) * n12f;
        const float* px0 = src + x * n12f;
        const float* pxp = src + (x + 1) * n12f;
        for (int i1 = y0; i1 < y1; i1++) {
            const ptrdiff_t y = 2 * i1 + 1 - shift[1];
            const ptrdiff_t ym = (y - 1) * n2f + k_beg;
            const ptrdiff_t y0o = y * n2f + k_beg;
            const ptrdiff_t yp = (y + 1) * n2f + k_beg;
            const float* GPAW_RESTRICT r00 = pxm + ym;
            const float* GPAW_RESTRICT r01 = pxm + y0o;
            const float* GPAW_RESTRICT r02 = pxm + yp;
            const float* GPAW_RESTRICT r10 = px0 + ym;
            const float* GPAW_RESTRICT r11 = px0 + y0o;
            const float* GPAW_RESTRICT r12 = px0 + yp;
            const float* GPAW_RESTRICT r20 = pxp + ym;
            const float* GPAW_RESTRICT r21 = pxp + y0o;
            const float* GPAW_RESTRICT r22 = pxp + yp;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (ptrdiff_t k = 0; k < k_len; k++) {
                const float sm = 0.5f * (r01[k] + 0.5f * (r00[k] + r02[k]));
                const float s0 = 0.5f * (r11[k] + 0.5f * (r10[k] + r12[k]));
                const float sp = 0.5f * (r21[k] + 0.5f * (r20[k] + r22[k]));
                line[k] = 0.5f * (s0 + 0.5f * (sm + sp));
            }
            const ptrdiff_t row_off =
                ((ptrdiff_t)i0 * nb[1] + i1) * nb2f + (ptrdiff_t)z0 * ND;
            float* GPAW_RESTRICT dst = b + row_off;
            float* GPAW_RESTRICT dst2 = HAS_DUAL ? (b2 + row_off) : nullptr;
            if constexpr (ND == 1) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int j = 0; j < nz; j++) {
                    const ptrdiff_t z = 2 * j + 1;
                    const float v = 0.5f * (
                        line[z] + 0.5f * (line[z - 1] + line[z + 1]));
                    dst[j] = v;
                    if constexpr (HAS_DUAL)
                        dst2[j] = flush_denorm_f(scale * v);
                }
            } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int j = 0; j < nz; j++) {
                    const ptrdiff_t z = (2 * j + 1) * 2;
                    const float vr = 0.5f * (
                        line[z] + 0.5f * (line[z - 2] + line[z + 2]));
                    const float vi = 0.5f * (
                        line[z + 1] + 0.5f * (line[z - 1] + line[z + 3]));
                    dst[2 * j] = vr;
                    dst[2 * j + 1] = vi;
                    if constexpr (HAS_DUAL) {
                        dst2[2 * j] = flush_denorm_f(scale * vr);
                        dst2[2 * j + 1] = flush_denorm_f(scale * vi);
                    }
                }
            }
        }
    }
}

template <int ND, bool HAS_DUAL>
static void restrict_k2_3d_f(const float* GPAW_RESTRICT a, const int n[3],
                             float* GPAW_RESTRICT b,
                             float* GPAW_RESTRICT b2,
                             float scale,
                             float* GPAW_RESTRICT line)
{
    const int nb[3] = {(n[0] - 1) / 2, (n[1] - 1) / 2, (n[2] - 1) / 2};
    const int shift[3] = {0, 0, 0};
    restrict_k2_3d_box_f<ND, HAS_DUAL>(
        a, n, nb, shift, 0, nb[0], 0, nb[1], 0, nb[2], b, b2, scale, line);
}

template <typename T>
static void restrict_f(int k, T* a, const int n[3], T* b, T* w)
{
    if (k == 2) {
        constexpr int ND = std::is_same<T, float>::value ? 1 : 2;
        restrict_k2_3d_f<ND, false>(reinterpret_cast<const float*>(a), n,
                                    reinterpret_cast<float*>(b), nullptr, 0.0f,
                                    reinterpret_cast<float*>(w));
        return;
    }
    void (*plg)(const T*, int, ptrdiff_t, T*);
    if (k == 4)
        plg = restrict1D_f<4, T>;
    else if (k == 6)
        plg = restrict1D_f<6, T>;
    else
        plg = restrict1D_f<8, T>;

    int e = k * 2 - 3;
    ptrdiff_t nb[3] = {(n[0] - e) / 2, (n[1] - e) / 2, (n[2] - e) / 2};
    plg(a, n[2], (ptrdiff_t)n[0] * n[1], w);
    plg(w, n[1], (ptrdiff_t)n[0] * nb[2], a);
    plg(a, n[0], nb[1] * nb[2], b);
}

template <int K, typename T>
static void interpolate1D_f(const T* a, const int n, const ptrdiff_t m,
                            T* GPAW_RESTRICT b, const int skip[2])
{
    a += K / 2 - 1;
    if (n <= 0 || m <= 0)
        return;
    const ptrdiff_t stride_a = (ptrdiff_t)(K - 1 - skip[1] + n);
    constexpr ptrdiff_t JB = 32;
    for (ptrdiff_t jb = 0; jb < m; jb += JB) {
        const ptrdiff_t jend = (jb + JB < m) ? (jb + JB) : m;
        for (int i = 0; i < n; i++) {
            const T* aa_base = a + jb * stride_a + i;
            const ptrdiff_t r0 = (ptrdiff_t)2 * i - skip[0];
            if (!(i == 0 && skip[0])) {
                T* GPAW_RESTRICT row0 = b + r0 * m;
                for (ptrdiff_t j = jb; j < jend; j++)
                    row0[j] = aa_base[(j - jb) * stride_a];
            }
            if (!(i == n - 1 && skip[1])) {
                T* GPAW_RESTRICT row1 = b + (r0 + 1) * m;
                for (ptrdiff_t j = jb; j < jend; j++) {
                    const T* aa = aa_base + (j - jb) * stride_a;
                    if constexpr (K == 2)
                        row1[j] = 0.5f * (aa[0] + aa[1]);
                    else if constexpr (K == 4)
                        row1[j] = (0.5625f * (aa[0] + aa[1]) +
                                  -0.0625f * (aa[-1] + aa[2]));
                    else if constexpr (K == 6)
                        row1[j] = (0.58593750f * (aa[0] + aa[1]) +
                                  -0.09765625f * (aa[-1] + aa[2]) +
                                   0.01171875f * (aa[-2] + aa[3]));
                    else
                        row1[j] = (0.59814453125f * (aa[0] + aa[1]) +
                                  -0.11962890625f * (aa[-1] + aa[2]) +
                                   0.02392578125f * (aa[-2] + aa[3]) +
                                  -0.00244140625f * (aa[-3] + aa[4]));
                }
            }
        }
    }
}

// Mode 0: b = v; Mode 1: b = flush_denorm_f(b - v)
template <int ND, int MODE>
static void interpolate_k2_3d_box_f(const int skip[3][2],
                                    const float* GPAW_RESTRICT src,
                                    const int src_n[3],
                                    const int out_n[3],
                                    const int shift[3],
                                    int x0, int x1, int y0, int y1,
                                    int z0, int z1,
                                    float* GPAW_RESTRICT b,
                                    float* GPAW_RESTRICT line)
{
    if (x0 >= x1 || y0 >= y1 || z0 >= z1)
        return;
    const ptrdiff_t s2f = (ptrdiff_t)src_n[2] * ND;
    const ptrdiff_t s12f = (ptrdiff_t)src_n[1] * s2f;
    const ptrdiff_t out_n2f = (ptrdiff_t)out_n[2] * ND;

    const int gz_min = z0 + skip[2][0];
    const int gz_max = (z1 - 1) + skip[2][0];
    const int iz_min = (gz_min >> 1) - shift[2];
    const int iz_max = (gz_max >> 1) + (gz_max & 1) - shift[2];
    const ptrdiff_t k_beg = (ptrdiff_t)iz_min * ND;
    const ptrdiff_t k_len = (ptrdiff_t)(iz_max - iz_min + 1) * ND;
    const int s20 = skip[2][0];
    const bool lead_odd = (gz_min & 1) != 0;
    const int oz_even0 = lead_odd ? (z0 + 1) : z0;
    const int npairs = (z1 > oz_even0) ? ((z1 - oz_even0) / 2) : 0;
    const int oz_tail = oz_even0 + 2 * npairs;

    auto store_f = [](float& dst_elem, float v) {
        if constexpr (MODE == 1)
            dst_elem = flush_denorm_f(dst_elem - v);
        else
            dst_elem = v;
    };

    for (int ox = x0; ox < x1; ox++) {
        const int gx = ox + skip[0][0];
        const int ix = (gx >> 1) - shift[0];
        const bool odd_x = (gx & 1) != 0;
        const float* px0 = src + (ptrdiff_t)ix * s12f;
        const float* px1 = odd_x ? (px0 + s12f) : px0;
        for (int oy = y0; oy < y1; oy++) {
            const int gy = oy + skip[1][0];
            const int iy = (gy >> 1) - shift[1];
            const bool odd_y = (gy & 1) != 0;
            const ptrdiff_t y0o = (ptrdiff_t)iy * s2f + k_beg;
            const ptrdiff_t y1o = odd_y ? (y0o + s2f) : y0o;
            const float* GPAW_RESTRICT r00 = px0 + y0o;
            const float* GPAW_RESTRICT r01 = px0 + y1o;
            const float* GPAW_RESTRICT r10 = px1 + y0o;
            const float* GPAW_RESTRICT r11 = px1 + y1o;

            if (!odd_x && !odd_y) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = r00[k];
            } else if (!odd_x) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = 0.5f * (r00[k] + r01[k]);
            } else if (!odd_y) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = 0.5f * (r00[k] + r10[k]);
            } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = 0.25f * ((r00[k] + r01[k]) + (r10[k] + r11[k]));
            }

            float* GPAW_RESTRICT dst =
                b + ((ptrdiff_t)ox * out_n[1] + oy) * out_n2f;
            if constexpr (ND == 1) {
                if (lead_odd)
                    store_f(dst[z0], 0.5f * (line[0] + line[1]));
                const int r0 = ((oz_even0 + s20) >> 1) - shift[2] - iz_min;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int p = 0; p < npairs; p++) {
                    const int oz = oz_even0 + 2 * p;
                    const int r = r0 + p;
                    store_f(dst[oz], line[r]);
                    store_f(dst[oz + 1], 0.5f * (line[r] + line[r + 1]));
                }
                if (oz_tail < z1) {
                    const int r = ((oz_tail + s20) >> 1) - shift[2] - iz_min;
                    store_f(dst[oz_tail], line[r]);
                }
            } else {
                if (lead_odd) {
                    store_f(dst[2 * z0], 0.5f * (line[0] + line[2]));
                    store_f(dst[2 * z0 + 1], 0.5f * (line[1] + line[3]));
                }
                const int r0 = ((oz_even0 + s20) >> 1) - shift[2] - iz_min;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int p = 0; p < npairs; p++) {
                    const int oz = (oz_even0 + 2 * p) * 2;
                    const int r = (r0 + p) * 2;
                    store_f(dst[oz], line[r]);
                    store_f(dst[oz + 1], line[r + 1]);
                    store_f(dst[oz + 2], 0.5f * (line[r] + line[r + 2]));
                    store_f(dst[oz + 3], 0.5f * (line[r + 1] + line[r + 3]));
                }
                if (oz_tail < z1) {
                    const int r =
                        (((oz_tail + s20) >> 1) - shift[2] - iz_min) * 2;
                    const int oz = oz_tail * 2;
                    store_f(dst[oz], line[r]);
                    store_f(dst[oz + 1], line[r + 1]);
                }
            }
        }
    }
}

template <int ND, int MODE>
static void interpolate_k2_3d_f(const int skip[3][2],
                                const float* GPAW_RESTRICT a, const int size[3],
                                float* GPAW_RESTRICT b,
                                float* GPAW_RESTRICT line)
{
    const int out_n[3] = {
        (size[0] - 1) * 2 - skip[0][0] + skip[0][1],
        (size[1] - 1) * 2 - skip[1][0] + skip[1][1],
        (size[2] - 1) * 2 - skip[2][0] + skip[2][1]
    };
    const int shift[3] = {0, 0, 0};
    interpolate_k2_3d_box_f<ND, MODE>(
        skip, a, size, out_n, shift,
        0, out_n[0], 0, out_n[1], 0, out_n[2], b, line);
}

template <int ND>
static void interpolate_k2_3d_box_f_to_f64(const int skip[3][2],
                                           const float* GPAW_RESTRICT src,
                                           const int src_n[3],
                                           const int out_n[3],
                                           const int shift[3],
                                           int x0, int x1, int y0, int y1,
                                           int z0, int z1,
                                           double* GPAW_RESTRICT b_d,
                                           double scale_d,
                                           float* GPAW_RESTRICT line)
{
    if (x0 >= x1 || y0 >= y1 || z0 >= z1)
        return;
    const ptrdiff_t s2f = (ptrdiff_t)src_n[2] * ND;
    const ptrdiff_t s12f = (ptrdiff_t)src_n[1] * s2f;
    const ptrdiff_t out_n2f = (ptrdiff_t)out_n[2] * ND;

    const int gz_min = z0 + skip[2][0];
    const int gz_max = (z1 - 1) + skip[2][0];
    const int iz_min = (gz_min >> 1) - shift[2];
    const int iz_max = (gz_max >> 1) + (gz_max & 1) - shift[2];
    const ptrdiff_t k_beg = (ptrdiff_t)iz_min * ND;
    const ptrdiff_t k_len = (ptrdiff_t)(iz_max - iz_min + 1) * ND;
    const int s20 = skip[2][0];
    const bool lead_odd = (gz_min & 1) != 0;
    const int oz_even0 = lead_odd ? (z0 + 1) : z0;
    const int npairs = (z1 > oz_even0) ? ((z1 - oz_even0) / 2) : 0;
    const int oz_tail = oz_even0 + 2 * npairs;

    for (int ox = x0; ox < x1; ox++) {
        const int gx = ox + skip[0][0];
        const int ix = (gx >> 1) - shift[0];
        const bool odd_x = (gx & 1) != 0;
        const float* px0 = src + (ptrdiff_t)ix * s12f;
        const float* px1 = odd_x ? (px0 + s12f) : px0;
        for (int oy = y0; oy < y1; oy++) {
            const int gy = oy + skip[1][0];
            const int iy = (gy >> 1) - shift[1];
            const bool odd_y = (gy & 1) != 0;
            const ptrdiff_t y0o = (ptrdiff_t)iy * s2f + k_beg;
            const ptrdiff_t y1o = odd_y ? (y0o + s2f) : y0o;
            const float* GPAW_RESTRICT r00 = px0 + y0o;
            const float* GPAW_RESTRICT r01 = px0 + y1o;
            const float* GPAW_RESTRICT r10 = px1 + y0o;
            const float* GPAW_RESTRICT r11 = px1 + y1o;

            if (!odd_x && !odd_y) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = r00[k];
            } else if (!odd_x) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = 0.5f * (r00[k] + r01[k]);
            } else if (!odd_y) {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = 0.5f * (r00[k] + r10[k]);
            } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                for (ptrdiff_t k = 0; k < k_len; k++)
                    line[k] = 0.25f * ((r00[k] + r01[k]) + (r10[k] + r11[k]));
            }

            double* GPAW_RESTRICT dst =
                b_d + ((ptrdiff_t)ox * out_n[1] + oy) * out_n2f;
            if constexpr (ND == 1) {
                if (lead_odd)
                    dst[z0] = (double)(0.5f * (line[0] + line[1])) * scale_d;
                const int r0 = ((oz_even0 + s20) >> 1) - shift[2] - iz_min;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int p = 0; p < npairs; p++) {
                    const int oz = oz_even0 + 2 * p;
                    const int r = r0 + p;
                    dst[oz] = (double)line[r] * scale_d;
                    dst[oz + 1] =
                        (double)(0.5f * (line[r] + line[r + 1])) * scale_d;
                }
                if (oz_tail < z1) {
                    const int r = ((oz_tail + s20) >> 1) - shift[2] - iz_min;
                    dst[oz_tail] = (double)line[r] * scale_d;
                }
            } else {
                if (lead_odd) {
                    dst[2 * z0] =
                        (double)(0.5f * (line[0] + line[2])) * scale_d;
                    dst[2 * z0 + 1] =
                        (double)(0.5f * (line[1] + line[3])) * scale_d;
                }
                const int r0 = ((oz_even0 + s20) >> 1) - shift[2] - iz_min;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int p = 0; p < npairs; p++) {
                    const int oz = (oz_even0 + 2 * p) * 2;
                    const int r = (r0 + p) * 2;
                    dst[oz] = (double)line[r] * scale_d;
                    dst[oz + 1] = (double)line[r + 1] * scale_d;
                    dst[oz + 2] =
                        (double)(0.5f * (line[r] + line[r + 2])) * scale_d;
                    dst[oz + 3] =
                        (double)(0.5f * (line[r + 1] + line[r + 3])) * scale_d;
                }
                if (oz_tail < z1) {
                    const int r =
                        (((oz_tail + s20) >> 1) - shift[2] - iz_min) * 2;
                    const int oz = oz_tail * 2;
                    dst[oz] = (double)line[r] * scale_d;
                    dst[oz + 1] = (double)line[r + 1] * scale_d;
                }
            }
        }
    }
}

template <int ND>
static void interpolate_k2_3d_f_to_f64(const int skip[3][2],
                                       const float* GPAW_RESTRICT a,
                                       const int size[3],
                                       double* GPAW_RESTRICT b_d,
                                       double scale_d,
                                       float* GPAW_RESTRICT line)
{
    const int out_n[3] = {
        (size[0] - 1) * 2 - skip[0][0] + skip[0][1],
        (size[1] - 1) * 2 - skip[1][0] + skip[1][1],
        (size[2] - 1) * 2 - skip[2][0] + skip[2][1]
    };
    const int shift[3] = {0, 0, 0};
    interpolate_k2_3d_box_f_to_f64<ND>(
        skip, a, size, out_n, shift,
        0, out_n[0], 0, out_n[1], 0, out_n[2], b_d, scale_d, line);
}

static inline int precond_first_mpi_axis(const boundary_conditions* bc)
{
    for (int i = 0; i < 3; i++) {
        if (bc->recvproc[i][0] >= 0 || bc->recvproc[i][1] >= 0 ||
            bc->sendproc[i][0] >= 0 || bc->sendproc[i][1] >= 0)
            return i;
    }
    return -1;
}

static inline bool precond_k2_interior_box(const TransformerObject* self,
                                           int out_n[3],
                                           int in_lo[3],
                                           int in_hi[3])
{
    const boundary_conditions* bc = self->bc;
    const int* size1 = bc->size1;
    const int* size2 = bc->size2;
    size_t total_vol = 1;
    size_t int_vol = 1;
    for (int d = 0; d < 3; d++) {
        const int p0 = bc->padding[d];
        const int n1 = size1[d];
        int on, lo, hi;
        if (self->interpolate) {
            const int s0 = self->skip[d][0];
            on = (size2[d] - 1) * 2 - s0 + self->skip[d][1];
            lo = 2 * p0 - s0;
            hi = (n1 > 0) ? (2 * (p0 + n1) - 1 - s0) : 0;
        } else {
            on = (size2[d] - 1) / 2;
            lo = (p0 + 1) / 2;
            hi = (n1 + p0 >= 1) ? ((n1 + p0 - 1) / 2) : 0;
        }
        if (on <= 0)
            return false;
        if (lo < 0) lo = 0;
        if (lo > on) lo = on;
        if (hi < lo) hi = lo;
        if (hi > on) hi = on;
        out_n[d] = on;
        in_lo[d] = lo;
        in_hi[d] = hi;
        total_vol *= (size_t)on;
        int_vol *= (size_t)(hi - lo);
    }
    return int_vol > 0 && int_vol * 4 >= total_vol;
}

template <typename EvalBox>
static inline void eval_precond_boundary_6slabs(const int out_n[3],
                                                const int in_lo[3],
                                                const int in_hi[3],
                                                EvalBox&& eval_box)
{
    eval_box(0, in_lo[0], 0, out_n[1], 0, out_n[2]);
    eval_box(in_hi[0], out_n[0], 0, out_n[1], 0, out_n[2]);
    eval_box(in_lo[0], in_hi[0], 0, in_lo[1], 0, out_n[2]);
    eval_box(in_lo[0], in_hi[0], in_hi[1], out_n[1], 0, out_n[2]);
    eval_box(in_lo[0], in_hi[0], in_lo[1], in_hi[1], 0, in_lo[2]);
    eval_box(in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_hi[2], out_n[2]);
}

template <typename T>
static void interpolate_f(int k, const int skip[3][2],
                          const T* a, const int size[3],
                          T* GPAW_RESTRICT b, T* GPAW_RESTRICT w)
{
    if (k == 2) {
        constexpr int ND = std::is_same<T, float>::value ? 1 : 2;
        interpolate_k2_3d_f<ND, 0>(skip, reinterpret_cast<const float*>(a), size,
                                   reinterpret_cast<float*>(b),
                                   reinterpret_cast<float*>(w));
        return;
    }
    void (*ip)(const T*, const int, const ptrdiff_t, T*, const int[2]);
    if (k == 4)
        ip = interpolate1D_f<4, T>;
    else if (k == 6)
        ip = interpolate1D_f<6, T>;
    else
        ip = interpolate1D_f<8, T>;

    int e = k - 1;
    ip(a, size[2] - e + skip[2][1], (ptrdiff_t)size[0] * size[1], b, skip[2]);
    ip(b, size[1] - e + skip[1][1],
       (ptrdiff_t)size[0] * ((size[2] - e) * 2 - skip[2][0] + skip[2][1]),
       w, skip[1]);
    ip(w, size[0] - e + skip[0][1],
       (ptrdiff_t)((size[1] - e) * 2 - skip[1][0] + skip[1][1]) *
       ((size[2] - e) * 2 - skip[2][0] + skip[2][1]),
       b, skip[0]);
}

template <bool HAS_BETA>
static void bmgs_fd_f_epilogue_impl(const bmgsstencil* s,
                                    const float* GPAW_RESTRICT buf_m,
                                    const float* GPAW_RESTRICT rhs_m,
                                    float* GPAW_RESTRICT out_m,
                                    float alpha, float beta, int nd)
{
    const long n0 = s->n[0], n1 = s->n[1], n2 = s->n[2];
    if (n0 <= 0 || n1 <= 0 || n2 <= 0)
        return;
    const float* a = buf_m + ((s->j[0] + s->j[1] + s->j[2]) / 2) * nd;
    const long row_len = n2 * nd;
    const long a_s1 = (s->j[2] + n2) * nd;
    const long a_s0 = (s->j[1] + n1 * (s->j[2] + n2)) * nd;
    const long b_s1 = row_len;
    const long b_s0 = n1 * row_len;
    constexpr long B1 = 16;
    constexpr long B2 = 64;
    constexpr int MAX_ST = 64;

    if (s->ncoefs <= MAX_ST) {
        bool used[MAX_ST] = {};
        float c0 = 0.0f;
        long pair_off[MAX_ST];
        float pair_w[MAX_ST];
        long single_off[MAX_ST];
        float single_w[MAX_ST];
        int npairs = 0, nsingles = 0;
        for (int c = 0; c < s->ncoefs; c++) {
            if (used[c])
                continue;
            long off = s->offsets[c];
            float w = (float)s->coefs[c];
            if (off == 0) {
                c0 += w;
                used[c] = true;
                continue;
            }
            int match = -1;
            for (int d = c + 1; d < s->ncoefs; d++) {
                if (!used[d] && s->offsets[d] == -off &&
                    s->coefs[d] == s->coefs[c]) {
                    match = d;
                    break;
                }
            }
            used[c] = true;
            if (match >= 0) {
                used[match] = true;
                pair_off[npairs] = ((off > 0) ? off : -off) * nd;
                pair_w[npairs] = w;
                npairs++;
            } else {
                single_off[nsingles] = off * nd;
                single_w[nsingles] = w;
                nsingles++;
            }
        }

        // Fast 7-point 1st-order orthogonal Laplacian path (standard kin1/kin2).
        if (npairs == 3 && nsingles == 0) {
            const long o0 = pair_off[0], o1 = pair_off[1], o2 = pair_off[2];
            const float w0 = pair_w[0], w1 = pair_w[1], w2 = pair_w[2];
            for (long jb1 = 0; jb1 < n1; jb1 += B1) {
                const long jb1_end = std::min(jb1 + B1, n1);
                for (long jb2 = 0; jb2 < row_len; jb2 += B2) {
                    const long jb2_end = std::min(jb2 + B2, row_len);
                    for (long i0 = 0; i0 < n0; i0++) {
                        const float* a_i0 = a + i0 * a_s0;
                        const float* r_i0 = rhs_m + i0 * b_s0;
                        float* b_i0 = out_m + i0 * b_s0;
                        for (long i1 = jb1; i1 < jb1_end; i1++) {
                            const float* ac = a_i0 + i1 * a_s1;
                            const float* rc = r_i0 + i1 * b_s1;
                            float* bc_row = b_i0 + i1 * b_s1;
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = jb2; k < jb2_end; k++) {
                                float x = c0 * ac[k]
                                    + w0 * (ac[k + o0] + ac[k - o0])
                                    + w1 * (ac[k + o1] + ac[k - o1])
                                    + w2 * (ac[k + o2] + ac[k - o2]);
                                float v;
                                if constexpr (HAS_BETA)
                                    v = alpha * (x - rc[k]) + beta * ac[k];
                                else
                                    v = alpha * (x - rc[k]);
                                bc_row[k] = flush_denorm_f(v);
                            }
                        }
                    }
                }
            }
            return;
        }

        for (long jb1 = 0; jb1 < n1; jb1 += B1) {
            const long jb1_end = std::min(jb1 + B1, n1);
            for (long jb2 = 0; jb2 < row_len; jb2 += B2) {
                const long len = std::min(B2, row_len - jb2);
                for (long i0 = 0; i0 < n0; i0++) {
                    const float* a_i0 = a + i0 * a_s0;
                    const float* r_i0 = rhs_m + i0 * b_s0;
                    float* b_i0 = out_m + i0 * b_s0;
                    for (long i1 = jb1; i1 < jb1_end; i1++) {
                        const float* ac = a_i0 + i1 * a_s1 + jb2;
                        const float* rc = r_i0 + i1 * b_s1 + jb2;
                        float* bc_row = b_i0 + i1 * b_s1 + jb2;
                        float acc[B2];
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (long k = 0; k < len; k++)
                            acc[k] = c0 * ac[k];
                        for (int p = 0; p < npairs; p++) {
                            const float wp = pair_w[p];
                            const float* ap = ac + pair_off[p];
                            const float* am = ac - pair_off[p];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] += wp * (ap[k] + am[k]);
                        }
                        for (int q = 0; q < nsingles; q++) {
                            const float wq = single_w[q];
                            const float* aq = ac + single_off[q];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] += wq * aq[k];
                        }
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (long k = 0; k < len; k++) {
                            float v;
                            if constexpr (HAS_BETA)
                                v = alpha * (acc[k] - rc[k]) + beta * ac[k];
                            else
                                v = alpha * (acc[k] - rc[k]);
                            bc_row[k] = flush_denorm_f(v);
                        }
                    }
                }
            }
        }
        return;
    }

    for (long i0 = 0; i0 < n0; i0++) {
        const float* a_i0 = a + i0 * a_s0;
        const float* r_i0 = rhs_m + i0 * b_s0;
        float* b_i0 = out_m + i0 * b_s0;
        for (long i1 = 0; i1 < n1; i1++) {
            const float* ac = a_i0 + i1 * a_s1;
            const float* rc = r_i0 + i1 * b_s1;
            float* bc_row = b_i0 + i1 * b_s1;
            for (long k = 0; k < row_len; k++) {
                float x = 0.0f;
                for (int c = 0; c < s->ncoefs; c++)
                    x += ac[k + s->offsets[c] * nd] * (float)s->coefs[c];
                float v;
                if constexpr (HAS_BETA)
                    v = alpha * (x - rc[k]) + beta * ac[k];
                else
                    v = alpha * (x - rc[k]);
                bc_row[k] = flush_denorm_f(v);
            }
        }
    }
}

static void apply_worker_f_epilogue(OperatorObject* self, int nb,
                                    const float* in, const float* rhs,
                                    float* out, float alpha, float beta,
                                    bool real, const float_complex* ph_f,
                                    int thread_id)
{
    boundary_conditions* bc = self->bc;
    const int* size1 = bc->size1;
    const int* size2 = bc->size2;
    ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];
    ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * size2[0] * size2[1] * size2[2];

    double* sendbuf_d = NULL;
    double* recvbuf_d = NULL;
    double* buf_d = NULL;
    bc_get_buffers(bc, thread_id,
                   ((size_t)bc->maxsend * nb + 1) / 2,
                   ((size_t)bc->maxrecv * nb + 1) / 2,
                   ((size_t)ng2 * nb + 1) / 2, 0,
                   &sendbuf_d, &recvbuf_d, &buf_d, NULL);
    float* sendbuf = (float*)sendbuf_d;
    float* recvbuf = (float*)recvbuf_d;
    float* buf = (float*)buf_d;

    MPI_Request recvreq[2];
    MPI_Request sendreq[2];
    for (int i = 0; i < 3; i++) {
        bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                     thread_id, nb);
        bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
    }
    const int nd = real ? 1 : 2;
    for (int m = 0; m < nb; m++) {
        if (beta != 0.0f)
            bmgs_fd_f_epilogue_impl<true>(&self->stencil,
                                          buf + (ptrdiff_t)m * ng2,
                                          rhs + (ptrdiff_t)m * ng,
                                          out + (ptrdiff_t)m * ng,
                                          alpha, beta, nd);
        else
            bmgs_fd_f_epilogue_impl<false>(&self->stencil,
                                           buf + (ptrdiff_t)m * ng2,
                                           rhs + (ptrdiff_t)m * ng,
                                           out + (ptrdiff_t)m * ng,
                                           alpha, 0.0f, nd);
    }
}

static void transapply_worker_f_restrict_dual(TransformerObject* self, int nb,
                                              const float* in,
                                              float* out_r, float* out_d,
                                              float scale,
                                              bool real,
                                              const float_complex* ph_f,
                                              int thread_id)
{
    boundary_conditions* bc = self->bc;
    const int* size2 = bc->size2;
    size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2];
    size_t out_ng = (size_t)bc->ndouble * self->size_out[0] *
                    self->size_out[1] * self->size_out[2];
    size_t buf2size = (self->k == 2)
                      ? (size_t)bc->ndouble * size2[2]
                      : ((ng2 + 1) / 2);

    double* sendbuf_d = NULL;
    double* recvbuf_d = NULL;
    double* buf_d = NULL;
    double* buf2_d = NULL;
    bc_get_buffers(bc, thread_id,
                   ((size_t)bc->maxsend * nb + 1) / 2,
                   ((size_t)bc->maxrecv * nb + 1) / 2,
                   (ng2 * nb + 1) / 2,
                   (buf2size + 1) / 2,
                   &sendbuf_d, &recvbuf_d, &buf_d, &buf2_d);
    float* sendbuf = (float*)sendbuf_d;
    float* recvbuf = (float*)recvbuf_d;
    float* buf = (float*)buf_d;
    float* buf2 = (float*)buf2_d;

    MPI_Request recvreq[2];
    MPI_Request sendreq[2];
    const int* size1 = bc->size1;
    const size_t ng = (size_t)bc->ndouble * size1[0] * size1[1] * size1[2];
    const bool no_alias =
        (out_r + (size_t)nb * out_ng <= in || in + (size_t)nb * ng <= out_r) &&
        (out_d + (size_t)nb * out_ng <= in || in + (size_t)nb * ng <= out_d);
    const int first_mpi = (self->k == 2 && no_alias) ? precond_first_mpi_axis(bc) : -1;
    int out_n[3] = {0, 0, 0}, in_lo[3] = {0, 0, 0}, in_hi[3] = {0, 0, 0};
    if (first_mpi >= 0 && precond_k2_interior_box(self, out_n, in_lo, in_hi)) {
        const int shift_zero[3] = {0, 0, 0};
        for (int i = 0; i < first_mpi; i++) {
            bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                         recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                         thread_id, nb);
            bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
        }
        bc_unpack1_f(bc, in, buf, first_mpi, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * first_mpi) : NULL,
                     thread_id, nb);
        for (int m = 0; m < nb; m++) {
            const float* im = in + (size_t)m * ng;
            float* rm = out_r + (size_t)m * out_ng;
            float* dm = out_d + (size_t)m * out_ng;
            if (real)
                restrict_k2_3d_box_f<1, true>(
                    im, size1, out_n, bc->padding,
                    in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                    rm, dm, scale, buf2);
            else
                restrict_k2_3d_box_f<2, true>(
                    im, size1, out_n, bc->padding,
                    in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                    rm, dm, scale, buf2);
        }
        bc_unpack2_f(bc, buf, first_mpi, recvreq, sendreq, recvbuf, nb);
        for (int i = first_mpi + 1; i < 3; i++) {
            bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                         recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                         thread_id, nb);
            bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
        }
        for (int m = 0; m < nb; m++) {
            const float* bm = buf + (size_t)m * ng2;
            float* rm = out_r + (size_t)m * out_ng;
            float* dm = out_d + (size_t)m * out_ng;
            eval_precond_boundary_6slabs(
                out_n, in_lo, in_hi,
                [&](int x0, int x1, int y0, int y1, int z0, int z1) {
                    if (real)
                        restrict_k2_3d_box_f<1, true>(
                            bm, size2, out_n, shift_zero,
                            x0, x1, y0, y1, z0, z1, rm, dm, scale, buf2);
                    else
                        restrict_k2_3d_box_f<2, true>(
                            bm, size2, out_n, shift_zero,
                            x0, x1, y0, y1, z0, z1, rm, dm, scale, buf2);
                });
        }
        return;
    }
    for (int i = 0; i < 3; i++) {
        bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                     thread_id, nb);
        bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
    }
    if (self->k == 2) {
        for (int m = 0; m < nb; m++) {
            const float* bm = buf + (size_t)m * ng2;
            float* rm = out_r + (size_t)m * out_ng;
            float* dm = out_d + (size_t)m * out_ng;
            if (real)
                restrict_k2_3d_f<1, true>(bm, bc->size2, rm, dm, scale, buf2);
            else
                restrict_k2_3d_f<2, true>(bm, bc->size2, rm, dm, scale, buf2);
        }
        return;
    }
    for (int m = 0; m < nb; m++) {
        if (real)
            restrict_f(self->k, buf + (size_t)m * ng2, bc->size2,
                       out_r + (size_t)m * out_ng, buf2);
        else
            restrict_f(self->k, (float_complex*)(buf + (size_t)m * ng2),
                       bc->size2,
                       (float_complex*)(out_r + (size_t)m * out_ng),
                       (float_complex*)buf2);
    }
    const size_t total = (size_t)nb * out_ng;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (size_t i = 0; i < total; i++)
        out_d[i] = flush_denorm_f(scale * out_r[i]);
}

static void transapply_worker_f_interp_sub(TransformerObject* self, int nb,
                                           const float* in,
                                           float* out_d, float* scratch_q,
                                           bool real,
                                           const float_complex* ph_f,
                                           int thread_id)
{
    boundary_conditions* bc = self->bc;
    const int* size2 = bc->size2;
    size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2];
    size_t out_ng = (size_t)bc->ndouble * self->size_out[0] *
                    self->size_out[1] * self->size_out[2];
    size_t buf2size = (self->k == 2)
                      ? (size_t)bc->ndouble * size2[2]
                      : (ng2 * 16);

    double* sendbuf_d = NULL;
    double* recvbuf_d = NULL;
    double* buf_d = NULL;
    double* buf2_d = NULL;
    bc_get_buffers(bc, thread_id,
                   ((size_t)bc->maxsend * nb + 1) / 2,
                   ((size_t)bc->maxrecv * nb + 1) / 2,
                   (ng2 * nb + 1) / 2,
                   (buf2size + 1) / 2,
                   &sendbuf_d, &recvbuf_d, &buf_d, &buf2_d);
    float* sendbuf = (float*)sendbuf_d;
    float* recvbuf = (float*)recvbuf_d;
    float* buf = (float*)buf_d;
    float* buf2 = (float*)buf2_d;

    MPI_Request recvreq[2];
    MPI_Request sendreq[2];
    const int* size1 = bc->size1;
    const size_t ng = (size_t)bc->ndouble * size1[0] * size1[1] * size1[2];
    const bool no_alias =
        (out_d + (size_t)nb * out_ng <= in || in + (size_t)nb * ng <= out_d);
    const int first_mpi = (self->k == 2 && no_alias) ? precond_first_mpi_axis(bc) : -1;
    int out_n[3] = {0, 0, 0}, in_lo[3] = {0, 0, 0}, in_hi[3] = {0, 0, 0};
    if (first_mpi >= 0 && precond_k2_interior_box(self, out_n, in_lo, in_hi)) {
        const int shift_zero[3] = {0, 0, 0};
        for (int i = 0; i < first_mpi; i++) {
            bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                         recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                         thread_id, nb);
            bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
        }
        bc_unpack1_f(bc, in, buf, first_mpi, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * first_mpi) : NULL,
                     thread_id, nb);
        for (int m = 0; m < nb; m++) {
            const float* im = in + (size_t)m * ng;
            float* dm = out_d + (size_t)m * out_ng;
            if (real)
                interpolate_k2_3d_box_f<1, 1>(
                    self->skip, im, size1, out_n, bc->padding,
                    in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                    dm, buf2);
            else
                interpolate_k2_3d_box_f<2, 1>(
                    self->skip, im, size1, out_n, bc->padding,
                    in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                    dm, buf2);
        }
        bc_unpack2_f(bc, buf, first_mpi, recvreq, sendreq, recvbuf, nb);
        for (int i = first_mpi + 1; i < 3; i++) {
            bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                         recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                         thread_id, nb);
            bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
        }
        for (int m = 0; m < nb; m++) {
            const float* bm = buf + (size_t)m * ng2;
            float* dm = out_d + (size_t)m * out_ng;
            eval_precond_boundary_6slabs(
                out_n, in_lo, in_hi,
                [&](int x0, int x1, int y0, int y1, int z0, int z1) {
                    if (real)
                        interpolate_k2_3d_box_f<1, 1>(
                            self->skip, bm, size2, out_n, shift_zero,
                            x0, x1, y0, y1, z0, z1, dm, buf2);
                    else
                        interpolate_k2_3d_box_f<2, 1>(
                            self->skip, bm, size2, out_n, shift_zero,
                            x0, x1, y0, y1, z0, z1, dm, buf2);
                });
        }
        return;
    }
    for (int i = 0; i < 3; i++) {
        bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                     thread_id, nb);
        bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
    }
    if (self->k == 2) {
        for (int m = 0; m < nb; m++) {
            const float* bm = buf + (size_t)m * ng2;
            float* dm = out_d + (size_t)m * out_ng;
            if (real)
                interpolate_k2_3d_f<1, 1>(self->skip, bm, bc->size2, dm, buf2);
            else
                interpolate_k2_3d_f<2, 1>(self->skip, bm, bc->size2, dm, buf2);
        }
        return;
    }
    for (int m = 0; m < nb; m++) {
        if (real)
            interpolate_f(self->k, self->skip, buf + (size_t)m * ng2,
                          bc->size2, scratch_q + (size_t)m * out_ng, buf2);
        else
            interpolate_f(self->k, self->skip,
                          (const float_complex*)(buf + (size_t)m * ng2),
                          bc->size2,
                          (float_complex*)(scratch_q + (size_t)m * out_ng),
                          (float_complex*)buf2);
    }
    const size_t total = (size_t)nb * out_ng;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (size_t i = 0; i < total; i++)
        out_d[i] = flush_denorm_f(out_d[i] - scratch_q[i]);
}

static void transapply_worker_f_interp_to_f64(TransformerObject* self, int nb,
                                              const float* in,
                                              double* out_d,
                                              float* scratch_f,
                                              const double* band_scale,
                                              const char* band_zero,
                                              int b0,
                                              bool real,
                                              const float_complex* ph_f,
                                              int thread_id)
{
    boundary_conditions* bc = self->bc;
    const int* size2 = bc->size2;
    size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2];
    size_t out_ng = (size_t)bc->ndouble * self->size_out[0] *
                    self->size_out[1] * self->size_out[2];
    size_t buf2size = (self->k == 2)
                      ? (size_t)bc->ndouble * size2[2]
                      : (ng2 * 16);

    double* sendbuf_d = NULL;
    double* recvbuf_d = NULL;
    double* buf_d = NULL;
    double* buf2_d = NULL;
    bc_get_buffers(bc, thread_id,
                   ((size_t)bc->maxsend * nb + 1) / 2,
                   ((size_t)bc->maxrecv * nb + 1) / 2,
                   (ng2 * nb + 1) / 2,
                   (buf2size + 1) / 2,
                   &sendbuf_d, &recvbuf_d, &buf_d, &buf2_d);
    float* sendbuf = (float*)sendbuf_d;
    float* recvbuf = (float*)recvbuf_d;
    float* buf = (float*)buf_d;
    float* buf2 = (float*)buf2_d;

    MPI_Request recvreq[2];
    MPI_Request sendreq[2];
    const int* size1 = bc->size1;
    const size_t ng = (size_t)bc->ndouble * size1[0] * size1[1] * size1[2];
    const int first_mpi = (self->k == 2) ? precond_first_mpi_axis(bc) : -1;
    int out_n[3] = {0, 0, 0}, in_lo[3] = {0, 0, 0}, in_hi[3] = {0, 0, 0};
    if (first_mpi >= 0 && precond_k2_interior_box(self, out_n, in_lo, in_hi)) {
        const int shift_zero[3] = {0, 0, 0};
        for (int i = 0; i < first_mpi; i++) {
            bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                         recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                         thread_id, nb);
            bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
        }
        bc_unpack1_f(bc, in, buf, first_mpi, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * first_mpi) : NULL,
                     thread_id, nb);
        for (int m = 0; m < nb; m++) {
            const double s = band_zero[b0 + m] ? 0.0 : band_scale[b0 + m];
            const float* im = in + (size_t)m * ng;
            double* dm = out_d + (size_t)m * out_ng;
            if (real)
                interpolate_k2_3d_box_f_to_f64<1>(
                    self->skip, im, size1, out_n, bc->padding,
                    in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                    dm, s, buf2);
            else
                interpolate_k2_3d_box_f_to_f64<2>(
                    self->skip, im, size1, out_n, bc->padding,
                    in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                    dm, s, buf2);
        }
        bc_unpack2_f(bc, buf, first_mpi, recvreq, sendreq, recvbuf, nb);
        for (int i = first_mpi + 1; i < 3; i++) {
            bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                         recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                         thread_id, nb);
            bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
        }
        for (int m = 0; m < nb; m++) {
            const double s = band_zero[b0 + m] ? 0.0 : band_scale[b0 + m];
            const float* bm = buf + (size_t)m * ng2;
            double* dm = out_d + (size_t)m * out_ng;
            eval_precond_boundary_6slabs(
                out_n, in_lo, in_hi,
                [&](int x0, int x1, int y0, int y1, int z0, int z1) {
                    if (real)
                        interpolate_k2_3d_box_f_to_f64<1>(
                            self->skip, bm, size2, out_n, shift_zero,
                            x0, x1, y0, y1, z0, z1, dm, s, buf2);
                    else
                        interpolate_k2_3d_box_f_to_f64<2>(
                            self->skip, bm, size2, out_n, shift_zero,
                            x0, x1, y0, y1, z0, z1, dm, s, buf2);
                });
        }
        return;
    }
    for (int i = 0; i < 3; i++) {
        bc_unpack1_f(bc, in, buf, i, recvreq, sendreq,
                     recvbuf, sendbuf, ph_f ? (ph_f + 2 * i) : NULL,
                     thread_id, nb);
        bc_unpack2_f(bc, buf, i, recvreq, sendreq, recvbuf, nb);
    }
    if (self->k == 2) {
        for (int m = 0; m < nb; m++) {
            const double s = band_zero[b0 + m] ? 0.0 : band_scale[b0 + m];
            const float* bm = buf + (size_t)m * ng2;
            double* dm = out_d + (size_t)m * out_ng;
            if (real)
                interpolate_k2_3d_f_to_f64<1>(self->skip, bm, bc->size2,
                                              dm, s, buf2);
            else
                interpolate_k2_3d_f_to_f64<2>(self->skip, bm, bc->size2,
                                              dm, s, buf2);
        }
        return;
    }
    for (int m = 0; m < nb; m++) {
        if (real)
            interpolate_f(self->k, self->skip, buf + (size_t)m * ng2,
                          bc->size2, scratch_f + (size_t)m * out_ng, buf2);
        else
            interpolate_f(self->k, self->skip,
                          (const float_complex*)(buf + (size_t)m * ng2),
                          bc->size2,
                          (float_complex*)(scratch_f + (size_t)m * out_ng),
                          (float_complex*)buf2);
        const double s = band_zero[b0 + m] ? 0.0 : band_scale[b0 + m];
        const float* GPAW_RESTRICT src_f = scratch_f + (size_t)m * out_ng;
        double* GPAW_RESTRICT dst_d = out_d + (size_t)m * out_ng;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (size_t i = 0; i < out_ng; i++)
            dst_d[i] = (double)src_f[i] * s;
    }
}

struct PrecondF32Workspace {
    std::vector<float> data;
    std::vector<double> band_scale;
    std::vector<double> band_inv_scale;
    std::vector<char> band_zero;
    std::vector<double> band_comm;
};
static thread_local PrecondF32Workspace g_precond_f32_ws;

#define DIMS_SAME(a, b) (PyArray_NDIM(a) == PyArray_NDIM(b) && \
                         memcmp(PyArray_DIMS(a), \
                                PyArray_DIMS(b), \
                                PyArray_NDIM(a) * sizeof(PyArray_DIMS(a)[0])) == 0)

/*
 * Implements the computational part of the preconditioner in C.
 * Component-wise operations on complex arrays are performed on the underlying
 * real/imaginary double streams of length 2 * size, enabling uniform SIMD
 * vectorization and fused passes across fine and coarse grids.
 */

PyObject *fd_precond(PyObject *self, PyObject *args)
{
    PyObject *d0_obj, *q0_obj, *r1_obj, *d1_obj, *q1_obj, *r2_obj, *d2_obj, *q2_obj;
    PyArrayObject *d0, *q0;
    PyArrayObject *r1 = NULL, *d1 = NULL, *q1 = NULL;
    PyArrayObject *r2 = NULL, *d2 = NULL, *q2 = NULL;
    PyArrayObject *residuals;
    PyObject *nresiduals_obj, *phases_obj = Py_None;
    TransformerObject *rest0, *rest1, *intp1, *intp2;
    OperatorObject *kin0, *kin1, *kin2;
    double step;
    size_t size0, size1 = 0, size2 = 0;  /* Grid sizes on different levels */
    int nin;
    int use_fp32 = 0;

    if (PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOOOd|Oi",
                &rest0, &rest1, &intp1, &intp2, &kin0, &kin1, &kin2,
                &d0_obj, &q0_obj, &r1_obj, &d1_obj, &q1_obj,
                &r2_obj, &d2_obj, &q2_obj,
                &residuals, &nresiduals_obj, &step, &phases_obj,
                &use_fp32) == 0)
        return NULL;

    if (!PyObject_TypeCheck((PyObject*)rest0, &TransformerType) ||
        !PyObject_TypeCheck((PyObject*)rest1, &TransformerType) ||
        !PyObject_TypeCheck((PyObject*)intp1, &TransformerType) ||
        !PyObject_TypeCheck((PyObject*)intp2, &TransformerType) ||
        !PyObject_TypeCheck((PyObject*)kin0, &OperatorType) ||
        !PyObject_TypeCheck((PyObject*)kin1, &OperatorType) ||
        !PyObject_TypeCheck((PyObject*)kin2, &OperatorType)) {
        PyErr_SetString(PyExc_TypeError,
                        "fd_precond expects Transformer and Operator objects.");
        return NULL;
    }

    const bool allow_none_coarse = (use_fp32 != 0);
    if (!PyArray_Check((PyObject*)residuals) ||
        !PyArray_Check(d0_obj) || !PyArray_Check(q0_obj) ||
        ((!allow_none_coarse || r1_obj != Py_None) && !PyArray_Check(r1_obj)) ||
        ((!allow_none_coarse || d1_obj != Py_None) && !PyArray_Check(d1_obj)) ||
        ((!allow_none_coarse || q1_obj != Py_None) && !PyArray_Check(q1_obj)) ||
        ((!allow_none_coarse || r2_obj != Py_None) && !PyArray_Check(r2_obj)) ||
        ((!allow_none_coarse || d2_obj != Py_None) && !PyArray_Check(d2_obj)) ||
        ((!allow_none_coarse || q2_obj != Py_None) && !PyArray_Check(q2_obj))) {
        PyErr_SetString(PyExc_TypeError, "All array arguments must be numpy arrays.");
        return NULL;
    }
    d0 = (PyArrayObject*)d0_obj;
    q0 = (PyArrayObject*)q0_obj;
    if (r1_obj != Py_None)
        r1 = (PyArrayObject*)r1_obj;
    if (d1_obj != Py_None)
        d1 = (PyArrayObject*)d1_obj;
    if (q1_obj != Py_None)
        q1 = (PyArrayObject*)q1_obj;
    if (r2_obj != Py_None)
        r2 = (PyArrayObject*)r2_obj;
    if (d2_obj != Py_None)
        d2 = (PyArrayObject*)d2_obj;
    if (q2_obj != Py_None)
        q2 = (PyArrayObject*)q2_obj;
    if (!allow_none_coarse && (!r1 || !d1 || !q1 || !r2 || !d2 || !q2)) {
        PyErr_SetString(PyExc_TypeError, "All array arguments must be numpy arrays.");
        return NULL;
    }

    const int ndouble = kin0->bc->ndouble;
    if (rest0->bc->ndouble != ndouble || rest1->bc->ndouble != ndouble ||
        intp1->bc->ndouble != ndouble || intp2->bc->ndouble != ndouble ||
        kin1->bc->ndouble != ndouble || kin2->bc->ndouble != ndouble) {
        PyErr_SetString(PyExc_ValueError,
                        "Inconsistent real/complex precision across operators.");
        return NULL;
    }
    const int expected_type = (ndouble == 1) ? NPY_DOUBLE : NPY_CDOUBLE;

    if (!PyArray_ISCARRAY_RO(residuals) ||
        !PyArray_ISCARRAY(d0) || !PyArray_ISCARRAY(q0) ||
        (r1 && !PyArray_ISCARRAY(r1)) || (d1 && !PyArray_ISCARRAY(d1)) ||
        (q1 && !PyArray_ISCARRAY(q1)) || (r2 && !PyArray_ISCARRAY(r2)) ||
        (d2 && !PyArray_ISCARRAY(d2)) || (q2 && !PyArray_ISCARRAY(q2))) {
        PyErr_SetString(PyExc_TypeError,
                        "residuals and work arrays must be C-contiguous.");
        return NULL;
    }
    if (PyArray_TYPE(residuals) != expected_type ||
        PyArray_TYPE(d0) != expected_type || PyArray_TYPE(q0) != expected_type ||
        (r1 && PyArray_TYPE(r1) != expected_type) ||
        (d1 && PyArray_TYPE(d1) != expected_type) ||
        (q1 && PyArray_TYPE(q1) != expected_type) ||
        (r2 && PyArray_TYPE(r2) != expected_type) ||
        (d2 && PyArray_TYPE(d2) != expected_type) ||
        (q2 && PyArray_TYPE(q2) != expected_type)) {
        PyErr_SetString(PyExc_TypeError,
                        "residuals and work arrays must match operator dtype.");
        return NULL;
    }
    if (PyArray_DATA(d0) == PyArray_DATA(residuals)) {
        PyErr_SetString(PyExc_ValueError,
                        "Output d0 must not alias residuals.");
        return NULL;
    }

    /* Resolve the number of input grids. Array residuals can contain
     * either a single or multiple grids. */
    nin = 1;
    if (PyArray_NDIM(residuals) == 4)
        nin = (int)PyArray_DIMS(residuals)[0];
    else if (PyArray_NDIM(residuals) != 3) {
        PyErr_SetString(PyExc_TypeError, "Bad array dimension.");
        return NULL;
    }
    assert(nin >= 0);

    if (PyArray_NDIM(d0) != 4 || PyArray_NDIM(q0) != 4 ||
        (r1 && PyArray_NDIM(r1) != 4) || (d1 && PyArray_NDIM(d1) != 4) ||
        (q1 && PyArray_NDIM(q1) != 4) || (r2 && PyArray_NDIM(r2) != 4) ||
        (d2 && PyArray_NDIM(d2) != 4) || (q2 && PyArray_NDIM(q2) != 4)) {
        PyErr_SetString(PyExc_TypeError,
                "Work arrays do not have 4 dimensions.");
        return NULL;
    }

    /* Calculate the size of a single grid on every level of coarseness. */
    if (PyArray_DIMS(d0)[1] != kin0->bc->size1[0] ||
        PyArray_DIMS(d0)[2] != kin0->bc->size1[1] ||
        PyArray_DIMS(d0)[3] != kin0->bc->size1[2]) {
        PyErr_SetString(PyExc_ValueError,
                        "d0 spatial dimensions do not match kin0 grid.");
        return NULL;
    }
    auto match3 = [](const int a[3], const int b[3]) -> bool {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    };
    if (!match3(rest0->bc->size1, kin0->bc->size1) ||
        !match3(rest0->size_out, kin1->bc->size1) ||
        !match3(rest1->bc->size1, kin1->bc->size1) ||
        !match3(rest1->size_out, kin2->bc->size1) ||
        !match3(intp2->bc->size1, kin2->bc->size1) ||
        !match3(intp2->size_out, kin1->bc->size1) ||
        !match3(intp1->bc->size1, kin1->bc->size1) ||
        !match3(intp1->size_out, kin0->bc->size1)) {
        PyErr_SetString(PyExc_ValueError,
                        "Transformer and operator grid dimensions do not match.");
        return NULL;
    }
    if ((d1 && (PyArray_DIMS(d1)[1] != kin1->bc->size1[0] ||
                PyArray_DIMS(d1)[2] != kin1->bc->size1[1] ||
                PyArray_DIMS(d1)[3] != kin1->bc->size1[2])) ||
        (r1 && (PyArray_DIMS(r1)[1] != kin1->bc->size1[0] ||
                PyArray_DIMS(r1)[2] != kin1->bc->size1[1] ||
                PyArray_DIMS(r1)[3] != kin1->bc->size1[2])) ||
        (q1 && (PyArray_DIMS(q1)[1] != kin1->bc->size1[0] ||
                PyArray_DIMS(q1)[2] != kin1->bc->size1[1] ||
                PyArray_DIMS(q1)[3] != kin1->bc->size1[2]))) {
        PyErr_SetString(PyExc_ValueError,
                        "Coarse level-1 work arrays do not match kin1 grid.");
        return NULL;
    }
    if ((d2 && (PyArray_DIMS(d2)[1] != kin2->bc->size1[0] ||
                PyArray_DIMS(d2)[2] != kin2->bc->size1[1] ||
                PyArray_DIMS(d2)[3] != kin2->bc->size1[2])) ||
        (r2 && (PyArray_DIMS(r2)[1] != kin2->bc->size1[0] ||
                PyArray_DIMS(r2)[2] != kin2->bc->size1[1] ||
                PyArray_DIMS(r2)[3] != kin2->bc->size1[2])) ||
        (q2 && (PyArray_DIMS(q2)[1] != kin2->bc->size1[0] ||
                PyArray_DIMS(q2)[2] != kin2->bc->size1[1] ||
                PyArray_DIMS(q2)[3] != kin2->bc->size1[2]))) {
        PyErr_SetString(PyExc_ValueError,
                        "Coarse level-2 work arrays do not match kin2 grid.");
        return NULL;
    }
    size0 = (size_t)PyArray_DIMS(d0)[1] * PyArray_DIMS(d0)[2] * PyArray_DIMS(d0)[3];
    if (d1)
        size1 = (size_t)PyArray_DIMS(d1)[1] * PyArray_DIMS(d1)[2] * PyArray_DIMS(d1)[3];
    else
        size1 = (size_t)kin1->bc->size1[0] * kin1->bc->size1[1] * kin1->bc->size1[2];
    if (d2)
        size2 = (size_t)PyArray_DIMS(d2)[1] * PyArray_DIMS(d2)[2] * PyArray_DIMS(d2)[3];
    else
        size2 = (size_t)kin2->bc->size1[0] * kin2->bc->size1[1] * kin2->bc->size1[2];

    PyArrayObject* nresiduals = NULL;
    if (nresiduals_obj != NULL && nresiduals_obj != Py_None) {
        if (!PyArray_Check(nresiduals_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "nresiduals must be a numpy array or None.");
            return NULL;
        }
        nresiduals = (PyArrayObject*)nresiduals_obj;
        if (!PyArray_ISCARRAY_RO(nresiduals) ||
            PyArray_TYPE(nresiduals) != expected_type) {
            PyErr_SetString(PyExc_TypeError,
                            "nresiduals must be contiguous and match operator dtype.");
            return NULL;
        }
        if (!DIMS_SAME(residuals, nresiduals)) {
            PyErr_SetString(PyExc_TypeError,
              "Arrays residuals and nresiduals do not have the same shape.");
            return NULL;
        }
    }

    if (!DIMS_SAME(d0, q0)) {
        PyErr_SetString(PyExc_TypeError,
          "Arrays d0 and q0 do not have the same shape.");
        return NULL;
    }
    if ((d1 && r1 && !DIMS_SAME(d1, r1)) || (d1 && q1 && !DIMS_SAME(d1, q1)) ||
        (r1 && q1 && !DIMS_SAME(r1, q1))) {
        PyErr_SetString(PyExc_TypeError,
          "Arrays d1, q1, r1 do not have the same shape.");
        return NULL;
    }
    if ((d2 && r2 && !DIMS_SAME(d2, r2)) || (d2 && q2 && !DIMS_SAME(d2, q2)) ||
        (r2 && q2 && !DIMS_SAME(r2, q2))) {
        PyErr_SetString(PyExc_TypeError,
          "Arrays d2, q2, r2 do not have the same shape.");
        return NULL;
    }
    bool bad_res_shape = false;
    if (PyArray_NDIM(residuals) == 3) {
        bad_res_shape = (memcmp(PyArray_DIMS(residuals), PyArray_DIMS(d0) + 1,
                                3 * sizeof(PyArray_DIMS(d0)[0])) != 0);
    } else {
        bad_res_shape = !DIMS_SAME(residuals, d0);
    }
    if (bad_res_shape) {
        PyErr_SetString(PyExc_TypeError,
          "Input grid shape does not match with arrays d0 and q0.");
        return NULL;
    }
    if (nin != PyArray_DIMS(d0)[0] ||
            (d1 && nin != PyArray_DIMS(d1)[0]) ||
            (r1 && nin != PyArray_DIMS(r1)[0]) ||
            (q1 && nin != PyArray_DIMS(q1)[0]) ||
            (d2 && nin != PyArray_DIMS(d2)[0]) ||
            (r2 && nin != PyArray_DIMS(r2)[0]) ||
            (q2 && nin != PyArray_DIMS(q2)[0])) {
        PyErr_SetString(PyExc_TypeError,
          "Number of input grids does not match with work arrays.");
        return NULL;
    }

    bool real = (ndouble == 1);

    const double_complex* ph = NULL;
    if (!real) {
        if (phases_obj == NULL || phases_obj == Py_None ||
            !PyArray_Check(phases_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "phases must be a numpy array for complex inputs.");
            return NULL;
        }
        PyArrayObject* ph_arr = (PyArrayObject*)phases_obj;
        if (PyArray_TYPE(ph_arr) != NPY_CDOUBLE ||
            !PyArray_ISCARRAY_RO(ph_arr) ||
            PyArray_SIZE(ph_arr) != 6) {
            PyErr_SetString(PyExc_ValueError,
                            "phases must be a contiguous complex128 array of size 6.");
            return NULL;
        }
        ph = COMPLEXP(ph_arr);
    }

    if (nin == 0)
        Py_RETURN_NONE;

    // Chunk size must depend only on domain-invariant inputs across MPI ranks.
    constexpr size_t MAX_BYTES_PER_THREAD = 64ULL * 1024ULL * 1024ULL;
    int chunksize = bc_compute_chunksize(kin0->bc, nin, real, 1,
                                         MAX_BYTES_PER_THREAD);

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    boundary_conditions* all_bcs[7] = {
        rest0->bc, rest1->bc, intp1->bc, intp2->bc,
        kin0->bc, kin1->bc, kin2->bc
    };
    int safe_threads = max_threads;
    for (int i = 0; i < 7; i++) {
        int st = bc_safe_threads(all_bcs[i], max_threads);
        if (all_bcs[i]->global_maxsend > 0)
            safe_threads = std::min(safe_threads, st);
    }
    if (safe_threads < 1)
        safe_threads = 1;

    const size_t nd = real ? 1 : 2;
    const size_t n0 = size0 * nd;
    const size_t n1 = size1 * nd;
    const size_t n2 = size2 * nd;

    const double* const res_base = DOUBLEP(residuals);
    const double* const nres_base = nresiduals ? DOUBLEP(nresiduals) : NULL;
    double* const d0_base = DOUBLEP(d0);
    double* const q0_base = DOUBLEP(q0);
    double* const r1_base = r1 ? DOUBLEP(r1) : NULL;
    double* const d1_base = d1 ? DOUBLEP(d1) : NULL;
    double* const q1_base = q1 ? DOUBLEP(q1) : NULL;
    double* const r2_base = r2 ? DOUBLEP(r2) : NULL;
    double* const d2_base = d2 ? DOUBLEP(d2) : NULL;
    double* const q2_base = q2 ? DOUBLEP(q2) : NULL;

    const double step4 = 4.0 * step;
    const double step16 = 16.0 * step;
    const float step4_f = (float)step4;
    const float step16_f = (float)step16;
    float_complex ph_f[6];
    if (!real) {
        for (int k = 0; k < 6; k++)
            ph_f[k] = float_complex((float)ph[k].real(), (float)ph[k].imag());
    }

    if (use_fp32 && nin > 0) {
        g_precond_f32_ws.band_scale.assign(nin, 1.0);
        g_precond_f32_ws.band_inv_scale.assign(nin, 1.0);
        g_precond_f32_ws.band_zero.assign(nin, 0);
        g_precond_f32_ws.band_comm.assign(2 * nin, 0.0);
        auto& band_scale = g_precond_f32_ws.band_scale;
        auto& band_inv_scale = g_precond_f32_ws.band_inv_scale;
        auto& band_zero = g_precond_f32_ws.band_zero;
        auto& band_comm = g_precond_f32_ws.band_comm;
        const double* src_scan = nres_base ? nres_base : res_base;
        double* band_max = band_comm.data();
        double* band_nan = band_comm.data() + nin;
        if (n0 > 0) {
            if (safe_threads <= 1) {
                for (int b = 0; b < nin; b++) {
                    const double* GPAW_RESTRICT sb = src_scan + (size_t)b * n0;
                    double bmax = 0.0;
                    double nsum = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(max:bmax) reduction(+:nsum)
#endif
                    for (size_t i = 0; i < n0; i++) {
                        double v = std::fabs(sb[i]);
                        if (v > bmax)
                            bmax = v;
                        nsum += v;
                    }
                    band_max[b] = bmax;
                    if (std::isnan(nsum))
                        band_nan[b] = 1.0;
                }
            } else {
                #pragma omp parallel num_threads(safe_threads)
                {
#ifdef _OPENMP
                    const int tid = omp_get_thread_num();
                    const int nthreads = omp_get_num_threads();
#else
                    const int tid = 0;
                    const int nthreads = 1;
#endif
                    const size_t chunk = (n0 + (size_t)nthreads - 1) / (size_t)nthreads;
                    const size_t i0 = std::min(n0, (size_t)tid * chunk);
                    const size_t i1 = std::min(n0, i0 + chunk);
                    std::vector<double> local_max(nin, 0.0);
                    std::vector<double> local_nan(nin, 0.0);
                    for (int b = 0; b < nin; b++) {
                        const double* GPAW_RESTRICT sb = src_scan + (size_t)b * n0;
                        double bmax = 0.0;
                        double nsum = 0.0;
                        #pragma omp simd reduction(max:bmax) reduction(+:nsum)
                        for (size_t i = i0; i < i1; i++) {
                            double v = std::fabs(sb[i]);
                            if (v > bmax)
                                bmax = v;
                            nsum += v;
                        }
                        local_max[b] = bmax;
                        if (std::isnan(nsum))
                            local_nan[b] = 1.0;
                    }
                    #pragma omp critical
                    {
                        for (int b = 0; b < nin; b++) {
                            if (local_nan[b] > 0.0)
                                band_nan[b] = 1.0;
                            if (local_max[b] > band_max[b])
                                band_max[b] = local_max[b];
                        }
                    }
                }
            }
        }
#ifdef PARALLEL
        if (kin0->bc->comm != MPI_COMM_NULL) {
            MPI_Allreduce(MPI_IN_PLACE, band_comm.data(), 2 * nin, MPI_DOUBLE,
                          MPI_MAX, kin0->bc->comm);
        }
#endif
        for (int b = 0; b < nin; b++) {
            if (band_nan[b] > 0.0)
                band_max[b] = NAN;
        }
        bool all_exact_zero = true;
        for (int b = 0; b < nin; b++) {
            double bmax = band_max[b];
            if (std::isnan(bmax)) {
                all_exact_zero = false;
                band_scale[b] = 1.0;
                band_inv_scale[b] = 1.0;
            } else if (bmax == 0.0) {
                band_zero[b] = 1;
            } else if (bmax < 1e-300) {
                all_exact_zero = false;
                band_zero[b] = 1;
            } else {
                all_exact_zero = false;
                if (std::isfinite(bmax)) {
                    band_scale[b] = bmax;
                    band_inv_scale[b] = 1.0 / bmax;
                }
            }
        }
        if (all_exact_zero) {
            std::memset(d0_base, 0, (size_t)nin * n0 * sizeof(double));
            Py_RETURN_NONE;
        }
    }

    constexpr size_t MAX_RETAIN_FLOATS =
        (64ULL * 1024ULL * 1024ULL) / sizeof(float);

    const auto& band_scale = g_precond_f32_ws.band_scale;
    const auto& band_inv_scale = g_precond_f32_ws.band_inv_scale;
    const auto& band_zero = g_precond_f32_ws.band_zero;

    auto disjoint_ranges = [](const double* a, size_t na,
                              const double* b, size_t nb) -> bool {
        if (!a || !b || na == 0 || nb == 0)
            return true;
        uintptr_t a_beg = reinterpret_cast<uintptr_t>(a);
        uintptr_t a_end = a_beg + na * sizeof(double);
        uintptr_t b_beg = reinterpret_cast<uintptr_t>(b);
        uintptr_t b_end = b_beg + nb * sizeof(double);
        return (a_end <= b_beg) || (b_end <= a_beg);
    };
    const size_t tot0 = (size_t)nin * n0;
    const size_t tot1 = (size_t)nin * n1;
    const size_t tot2 = (size_t)nin * n2;
    if (!disjoint_ranges(d0_base, tot0, res_base, tot0) ||
        !disjoint_ranges(d0_base, tot0, nres_base, tot0) ||
        !disjoint_ranges(q0_base, tot0, d0_base, tot0) ||
        !disjoint_ranges(q0_base, tot0, res_base, tot0) ||
        !disjoint_ranges(q0_base, tot0, nres_base, tot0)) {
        PyErr_SetString(PyExc_ValueError,
                        "Fine work arrays d0/q0 must not overlap residuals or each other.");
        return NULL;
    }
    const bool can_fuse_0_safe =
        disjoint_ranges(q0_base, tot0, d0_base, tot0) &&
        disjoint_ranges(q0_base, tot0, res_base, tot0);
    const bool can_fuse_1_safe =
        disjoint_ranges(q1_base, tot1, d1_base, tot1) &&
        disjoint_ranges(q1_base, tot1, r1_base, tot1);
    const bool can_fuse_2_safe =
        disjoint_ranges(q2_base, tot2, d2_base, tot2) &&
        disjoint_ranges(q2_base, tot2, r2_base, tot2);
    const double* rest0_src = nres_base ? nres_base : res_base;
    const bool can_fuse_rest0_safe =
        disjoint_ranges(r1_base, tot1, d1_base, tot1) &&
        disjoint_ranges(r1_base, tot1, rest0_src, tot0) &&
        disjoint_ranges(d1_base, tot1, rest0_src, tot0);
    const bool can_fuse_rest1_safe =
        disjoint_ranges(r2_base, tot2, d2_base, tot2) &&
        disjoint_ranges(r2_base, tot2, q1_base, tot1) &&
        disjoint_ranges(d2_base, tot2, q1_base, tot1);
    const double* intp2_src_check = can_fuse_2_safe ? q2_base : d2_base;
    const bool can_fuse_intp2_safe =
        disjoint_ranges(d1_base, tot1, intp2_src_check, tot2) &&
        disjoint_ranges(d1_base, tot1, q1_base, tot1) &&
        disjoint_ranges(q1_base, tot1, intp2_src_check, tot2);

    #pragma omp parallel num_threads(safe_threads)
    {
        int nthreads, thread_id;
        int start, end;

#ifdef _OPENMP
        nthreads = omp_get_num_threads();
        thread_id = omp_get_thread_num();
#else
        nthreads = 1;
        thread_id = 0;
#endif

        /* Partition the grids among threads. */
        SHARE_WORK(nin, nthreads, thread_id, &start, &end);

        for (int b0 = start; b0 < end; b0 += chunksize) {
            int b1 = (b0 + chunksize < end) ? (b0 + chunksize) : end;
            int nb = b1 - b0;
            const size_t off0 = (size_t)b0 * n0;
            const size_t off1 = (size_t)b0 * n1;
            const size_t off2 = (size_t)b0 * n2;
            const size_t len0 = (size_t)nb * n0;
            const size_t len1 = (size_t)nb * n1;
            const size_t len2 = (size_t)nb * n2;

            const double* GPAW_RESTRICT resp = res_base + off0;
            double* GPAW_RESTRICT d0p = d0_base + off0;
            double* GPAW_RESTRICT q0p = q0_base + off0;

            if (use_fp32) {
                const size_t total_f = len0 + 3 * len1 + 3 * len2;
                if (g_precond_f32_ws.data.size() < total_f) {
                    g_precond_f32_ws.data.resize(total_f);
                } else if (g_precond_f32_ws.data.capacity() > MAX_RETAIN_FLOATS &&
                           total_f * 4 < g_precond_f32_ws.data.capacity()) {
                    std::vector<float>(total_f).swap(g_precond_f32_ws.data);
                }
                float* GPAW_RESTRICT buf0_f = g_precond_f32_ws.data.data();
                float* GPAW_RESTRICT r1_f = buf0_f + len0;
                float* GPAW_RESTRICT d1_f = r1_f + len1;
                float* GPAW_RESTRICT q1_f = d1_f + len1;
                float* GPAW_RESTRICT r2_f = q1_f + len1;
                float* GPAW_RESTRICT d2_f = r2_f + len2;
                float* GPAW_RESTRICT q2_f = d2_f + len2;

                auto flush_denorm = [](float v) -> float {
                    return (std::fabs(v) < 1e-30f) ? 0.0f : v;
                };

                for (int m = 0; m < nb; m++) {
                    const size_t moff = (size_t)m * n0;
                    float* GPAW_RESTRICT dst_f = buf0_f + moff;
                    if (band_zero[b0 + m]) {
                        std::memset(dst_f, 0, n0 * sizeof(float));
                        continue;
                    }
                    const double inv_s = band_inv_scale[b0 + m];
                    if (nres_base) {
                        const double* GPAW_RESTRICT nresp = nres_base + off0 + moff;
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (size_t i = 0; i < n0; i++)
                            dst_f[i] = flush_denorm((float)(nresp[i] * inv_s));
                    } else {
                        const double* GPAW_RESTRICT r_m = resp + moff;
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (size_t i = 0; i < n0; i++)
                            dst_f[i] = flush_denorm((float)(-r_m[i] * inv_s));
                    }
                }

                const float_complex* ph_f_ptr = real ? NULL : ph_f;
                /* Fused rest0: r1_f = rest0(buf0_f), d1_f = flush_denorm(step4_f * r1_f) */
                transapply_worker_f_restrict_dual(
                    rest0, nb, buf0_f, r1_f, d1_f, step4_f,
                    real, ph_f_ptr, thread_id);

                /* Fused q1_f = kin1(d1_f) - r1_f */
                apply_worker_f_epilogue(kin1, nb, d1_f, r1_f, q1_f,
                                        1.0f, 0.0f, real, ph_f_ptr, thread_id);

                /* Fused rest1: r2_f = rest1(q1_f), d2_f = flush_denorm(step16_f * r2_f) */
                transapply_worker_f_restrict_dual(
                    rest1, nb, q1_f, r2_f, d2_f, step16_f,
                    real, ph_f_ptr, thread_id);

                /* Fused q2_f = d2_f - step16_f * (kin2(d2_f) - r2_f); d2_f is dead */
                apply_worker_f_epilogue(kin2, nb, d2_f, r2_f, q2_f,
                                        -step16_f, 1.0f, real, ph_f_ptr,
                                        thread_id);

                /* Fused intp2: d1_f = flush_denorm(d1_f - intp2(q2_f)) */
                transapply_worker_f_interp_sub(
                    intp2, nb, q2_f, d1_f, q1_f, real, ph_f_ptr, thread_id);

                /* Fused q1_f = step4_f * (kin1(d1_f) - r1_f) - d1_f; d1_f is dead */
                apply_worker_f_epilogue(kin1, nb, d1_f, r1_f, q1_f,
                                        step4_f, -1.0f, real, ph_f_ptr,
                                        thread_id);

                const bool can_fuse_0 = can_fuse_0_safe;
                double* const fine_in_base = can_fuse_0 ? q0_base : d0_base;
                double* const fine_in_p = can_fuse_0 ? q0p : d0p;
                /* Fused intp1 + scale + widen directly into FP64 fine_in_p */
                transapply_worker_f_interp_to_f64(
                    intp1, nb, q1_f, fine_in_p, buf0_f,
                    band_scale.data(), band_zero.data(), b0,
                    real, ph_f_ptr, thread_id);

                if (can_fuse_0) {
                    apply_worker_epilogue(kin0, nb, b0, b1, thread_id, nthreads,
                                          fine_in_base, res_base, d0_base,
                                          step, -1.0, real, ph);
                } else {
                    apply_worker(kin0, nb, b0, b1, thread_id, nthreads,
                                 d0_base, q0_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (size_t i = 0; i < len0; i++)
                        d0p[i] = step * (q0p[i] - resp[i]) - d0p[i];
                }

                continue;
            }

            double* GPAW_RESTRICT r1p = r1_base + off1;
            double* GPAW_RESTRICT d1p = d1_base + off1;
            double* GPAW_RESTRICT q1p = q1_base + off1;
            double* GPAW_RESTRICT r2p = r2_base + off2;
            double* GPAW_RESTRICT d2p = d2_base + off2;
            double* GPAW_RESTRICT q2p = q2_base + off2;

            const bool can_fuse_0 = can_fuse_0_safe;
            const bool can_fuse_1 = can_fuse_1_safe;
            const bool can_fuse_2 = can_fuse_2_safe;

            /* Restrict (-residuals) -> r1 and d1 = 4*step*r1 (fused when safe). */
            if (can_fuse_rest0_safe) {
                transapply_worker_restrict_dual(
                    rest0, nb, b0, b1, thread_id, nthreads,
                    nres_base ? nres_base : res_base,
                    r1_base, d1_base, step4, (nres_base == NULL), real, ph);
            } else if (nres_base) {
                transapply_worker(rest0, nb, b0, b1, thread_id, nthreads,
                                  nres_base, r1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++)
                    d1p[i] = step4 * r1p[i];
            } else {
                transapply_worker(rest0, nb, b0, b1, thread_id, nthreads,
                                  res_base, r1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++) {
                    double v = -r1p[i];
                    r1p[i] = v;
                    d1p[i] = step4 * v;
                }
            }

            /* Apply d1 --kin1--> q1 with fused q1 -= r1. */
            if (can_fuse_1) {
                apply_worker_epilogue(kin1, nb, b0, b1, thread_id, nthreads,
                                      d1_base, r1_base, q1_base,
                                      1.0, 0.0, real, ph);
            } else {
                apply_worker(kin1, nb, b0, b1, thread_id, nthreads,
                             d1_base, q1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++)
                    q1p[i] -= r1p[i];
            }

            /* Restrict q1 -> r2 and d2 = 16*step*r2 (fused when safe). */
            if (can_fuse_rest1_safe) {
                transapply_worker_restrict_dual(
                    rest1, nb, b0, b1, thread_id, nthreads,
                    q1_base, r2_base, d2_base, step16, false, real, ph);
            } else {
                transapply_worker(rest1, nb, b0, b1, thread_id, nthreads,
                                  q1_base, r2_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len2; i++)
                    d2p[i] = step16 * r2p[i];
            }

            /* Apply d2 --kin2--> q2 with fused epilogue; interpolate and subtract into d1. */
            double* intp2_src = can_fuse_2 ? q2_base : d2_base;
            if (can_fuse_2) {
                apply_worker_epilogue(kin2, nb, b0, b1, thread_id, nthreads,
                                      d2_base, r2_base, q2_base,
                                      -step16, 1.0, real, ph);
            } else {
                apply_worker(kin2, nb, b0, b1, thread_id, nthreads,
                             d2_base, q2_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len2; i++)
                    d2p[i] -= step16 * (q2p[i] - r2p[i]);
            }
            if (can_fuse_intp2_safe) {
                transapply_worker_interp_sub(
                    intp2, nb, b0, b1, thread_id, nthreads,
                    intp2_src, d1_base, q1_base, real, ph);
            } else {
                transapply_worker(intp2, nb, b0, b1, thread_id, nthreads,
                                  intp2_src, q1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++)
                    d1p[i] -= q1p[i];
            }

            /* Apply d1 --kin1--> q1 with fused epilogue; interpolate -> fine. */
            double* const intp1_dst = can_fuse_0 ? q0_base : d0_base;
            if (can_fuse_1) {
                apply_worker_epilogue(kin1, nb, b0, b1, thread_id, nthreads,
                                      d1_base, r1_base, q1_base,
                                      step4, -1.0, real, ph);
                transapply_worker(intp1, nb, b0, b1, thread_id, nthreads,
                                  q1_base, intp1_dst, real, ph);
            } else {
                apply_worker(kin1, nb, b0, b1, thread_id, nthreads,
                             d1_base, q1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++)
                    d1p[i] = step4 * (q1p[i] - r1p[i]) - d1p[i];
                transapply_worker(intp1, nb, b0, b1, thread_id, nthreads,
                                  d1_base, intp1_dst, real, ph);
            }

            /* Apply fine --kin0--> d0 with fused epilogue. */
            if (can_fuse_0) {
                apply_worker_epilogue(kin0, nb, b0, b1, thread_id, nthreads,
                                      q0_base, res_base, d0_base,
                                      step, -1.0, real, ph);
            } else {
                apply_worker(kin0, nb, b0, b1, thread_id, nthreads,
                             d0_base, q0_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len0; i++)
                    d0p[i] = step * (q0p[i] - resp[i]) - d0p[i];
            }
        }
        if (use_fp32 && g_precond_f32_ws.data.capacity() > MAX_RETAIN_FLOATS) {
            std::vector<float>().swap(g_precond_f32_ws.data);
        }
    }

    /* The return value is in d0. The calling code handles it. */

    Py_RETURN_NONE;
}