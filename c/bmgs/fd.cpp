/*  Copyright (C) 2003-2007  CAMP
    Copyright (C) 2010  CSC - IT Center for Science Ltd.

 *  Please see the accompanying LICENSE file for further information. */

#include "extensions.h"
#include "gpaw_utils.h"
#include "bmgs.h"

#ifndef BMGS_FD_IMPL_TEMPLATES_DEFINED
#define BMGS_FD_IMPL_TEMPLATES_DEFINED

template <bool HAS_VT, typename TVal, typename TCoef>
static void
bmgs_fd_typed_impl(const bmgsstencil* s,
                   const TVal* GPAW_RESTRICT a,
                   const double* GPAW_RESTRICT vt,
                   TVal* GPAW_RESTRICT b)
{
    /* Skip the leading halo area. */
    a += (s->j[0] + s->j[1] + s->j[2]) / 2;

    const long n0 = s->n[0];
    const long n1 = s->n[1];
    const long n2 = s->n[2];
    const long stride1 = s->j[2] + n2;
    const long stride0 = s->j[1] + n1 * stride1;

    if (s->ncoefs == 19 && s->j[2] == 6 && n0 > 0 && n1 > 0 && n2 > 0) {
        double c0_d = 0.0;
        double cx_p[4] = {0.0, 0.0, 0.0, 0.0};
        double cx_m[4] = {0.0, 0.0, 0.0, 0.0};
        double cy_p[4] = {0.0, 0.0, 0.0, 0.0};
        double cy_m[4] = {0.0, 0.0, 0.0, 0.0};
        double cz_p[4] = {0.0, 0.0, 0.0, 0.0};
        double cz_m[4] = {0.0, 0.0, 0.0, 0.0};
        bool is_ortho3 = true;

        for (int c = 0; c < 19; c++) {
            long off = s->offsets[c];
            double w = s->coefs[c];
            if (off == 0) {
                c0_d += w;
            } else if (off >= 1 && off <= 3) {
                cz_p[off] += w;
            } else if (off <= -1 && off >= -3) {
                cz_m[-off] += w;
            } else if (off == stride1 || off == 2 * stride1 || off == 3 * stride1) {
                cy_p[off / stride1] += w;
            } else if (off == -stride1 || off == -2 * stride1 || off == -3 * stride1) {
                cy_m[-off / stride1] += w;
            } else if (off == stride0 || off == 2 * stride0 || off == 3 * stride0) {
                cx_p[off / stride0] += w;
            } else if (off == -stride0 || off == -2 * stride0 || off == -3 * stride0) {
                cx_m[-off / stride0] += w;
            } else {
                is_ortho3 = false;
                break;
            }
        }

        if (is_ortho3 &&
            cx_p[1] == cx_m[1] && cx_p[2] == cx_m[2] && cx_p[3] == cx_m[3] &&
            cy_p[1] == cy_m[1] && cy_p[2] == cy_m[2] && cy_p[3] == cy_m[3] &&
            cz_p[1] == cz_m[1] && cz_p[2] == cz_m[2] && cz_p[3] == cz_m[3]) {
            const TCoef c0 = (TCoef)c0_d;
            const TCoef cx1 = (TCoef)cx_p[1], cx2 = (TCoef)cx_p[2], cx3 = (TCoef)cx_p[3];
            const TCoef cy1 = (TCoef)cy_p[1], cy2 = (TCoef)cy_p[2], cy3 = (TCoef)cy_p[3];
            const TCoef cz1 = (TCoef)cz_p[1], cz2 = (TCoef)cz_p[2], cz3 = (TCoef)cz_p[3];
            const long s0_1 = stride0, s0_2 = 2 * stride0, s0_3 = 3 * stride0;
            const long s1_1 = stride1, s1_2 = 2 * stride1, s1_3 = 3 * stride1;
            const long B1 = 16;
            const long B2 = 64;

            for (long jb1 = 0; jb1 < n1; jb1 += B1) {
                long jb1_end = (jb1 + B1 < n1) ? (jb1 + B1) : n1;
                for (long jb2 = 0; jb2 < n2; jb2 += B2) {
                    long jb2_end = (jb2 + B2 < n2) ? (jb2 + B2) : n2;
                    for (long i0 = 0; i0 < n0; i0++) {
                        const TVal* a_i0 = a + i0 * stride0;
                        TVal* b_i0 = b + i0 * n1 * n2;
                        const double* vt_i0 = HAS_VT ? (vt + i0 * n1 * n2) : nullptr;
                        for (long i1 = jb1; i1 < jb1_end; i1++) {
                            const TVal* ac = a_i0 + i1 * stride1;
                            TVal* bc_row = b_i0 + i1 * n2;
                            if constexpr (HAS_VT) {
                                const double* vt_row = vt_i0 + i1 * n2;
#ifdef _OPENMP
#pragma omp simd
#endif
                                for (long i2 = jb2; i2 < jb2_end; i2++) {
                                    TVal x = c0 * ac[i2]
                                        + cz1 * (ac[i2 + 1] + ac[i2 - 1])
                                        + cz2 * (ac[i2 + 2] + ac[i2 - 2])
                                        + cz3 * (ac[i2 + 3] + ac[i2 - 3])
                                        + cy1 * (ac[i2 + s1_1] + ac[i2 - s1_1])
                                        + cy2 * (ac[i2 + s1_2] + ac[i2 - s1_2])
                                        + cy3 * (ac[i2 + s1_3] + ac[i2 - s1_3])
                                        + cx1 * (ac[i2 + s0_1] + ac[i2 - s0_1])
                                        + cx2 * (ac[i2 + s0_2] + ac[i2 - s0_2])
                                        + cx3 * (ac[i2 + s0_3] + ac[i2 - s0_3]);
                                    bc_row[i2] = x + (TCoef)vt_row[i2] * ac[i2];
                                }
                            } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                for (long i2 = jb2; i2 < jb2_end; i2++) {
                                    TVal x = c0 * ac[i2]
                                        + cz1 * (ac[i2 + 1] + ac[i2 - 1])
                                        + cz2 * (ac[i2 + 2] + ac[i2 - 2])
                                        + cz3 * (ac[i2 + 3] + ac[i2 - 3])
                                        + cy1 * (ac[i2 + s1_1] + ac[i2 - s1_1])
                                        + cy2 * (ac[i2 + s1_2] + ac[i2 - s1_2])
                                        + cy3 * (ac[i2 + s1_3] + ac[i2 - s1_3])
                                        + cx1 * (ac[i2 + s0_1] + ac[i2 - s0_1])
                                        + cx2 * (ac[i2 + s0_2] + ac[i2 - s0_2])
                                        + cx3 * (ac[i2 + s0_3] + ac[i2 - s0_3]);
                                    bc_row[i2] = x;
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    if (s->ncoefs == 7 && s->j[2] == 2 && n0 > 0 && n1 > 0 && n2 > 0) {
        double c0_d = 0.0;
        double cx_p = 0.0, cx_m = 0.0;
        double cy_p = 0.0, cy_m = 0.0;
        double cz_p = 0.0, cz_m = 0.0;
        bool is_ortho1 = true;

        for (int c = 0; c < 7; c++) {
            long off = s->offsets[c];
            double w = s->coefs[c];
            if (off == 0) {
                c0_d += w;
            } else if (off == 1) {
                cz_p += w;
            } else if (off == -1) {
                cz_m += w;
            } else if (off == stride1) {
                cy_p += w;
            } else if (off == -stride1) {
                cy_m += w;
            } else if (off == stride0) {
                cx_p += w;
            } else if (off == -stride0) {
                cx_m += w;
            } else {
                is_ortho1 = false;
                break;
            }
        }

        if (is_ortho1 && cx_p == cx_m && cy_p == cy_m && cz_p == cz_m) {
            const TCoef c0 = (TCoef)c0_d;
            const TCoef cx1 = (TCoef)cx_p, cy1 = (TCoef)cy_p, cz1 = (TCoef)cz_p;
            const long s0_1 = stride0, s1_1 = stride1;
            const long B1 = 16;
            const long B2 = 64;

            for (long jb1 = 0; jb1 < n1; jb1 += B1) {
                long jb1_end = (jb1 + B1 < n1) ? (jb1 + B1) : n1;
                for (long jb2 = 0; jb2 < n2; jb2 += B2) {
                    long jb2_end = (jb2 + B2 < n2) ? (jb2 + B2) : n2;
                    for (long i0 = 0; i0 < n0; i0++) {
                        const TVal* a_i0 = a + i0 * stride0;
                        TVal* b_i0 = b + i0 * n1 * n2;
                        const double* vt_i0 = HAS_VT ? (vt + i0 * n1 * n2) : nullptr;
                        for (long i1 = jb1; i1 < jb1_end; i1++) {
                            const TVal* ac = a_i0 + i1 * stride1;
                            TVal* bc_row = b_i0 + i1 * n2;
                            if constexpr (HAS_VT) {
                                const double* vt_row = vt_i0 + i1 * n2;
#ifdef _OPENMP
#pragma omp simd
#endif
                                for (long i2 = jb2; i2 < jb2_end; i2++) {
                                    TVal x = c0 * ac[i2]
                                        + cz1 * (ac[i2 + 1] + ac[i2 - 1])
                                        + cy1 * (ac[i2 + s1_1] + ac[i2 - s1_1])
                                        + cx1 * (ac[i2 + s0_1] + ac[i2 - s0_1]);
                                    bc_row[i2] = x + (TCoef)vt_row[i2] * ac[i2];
                                }
                            } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                for (long i2 = jb2; i2 < jb2_end; i2++) {
                                    TVal x = c0 * ac[i2]
                                        + cz1 * (ac[i2 + 1] + ac[i2 - 1])
                                        + cy1 * (ac[i2 + s1_1] + ac[i2 - s1_1])
                                        + cx1 * (ac[i2 + s0_1] + ac[i2 - s0_1]);
                                    bc_row[i2] = x;
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
    }

    constexpr int MAX_STENCIL = 128;
    if (s->ncoefs <= MAX_STENCIL && n0 > 0 && n1 > 0 && n2 > 0) {
        bool used[MAX_STENCIL] = {};
        double c0_d = 0.0;
        long pair_off[MAX_STENCIL];
        TCoef pair_w[MAX_STENCIL];
        int npairs = 0;
        long single_off[MAX_STENCIL];
        TCoef single_w[MAX_STENCIL];
        int nsingles = 0;

        for (int c = 0; c < s->ncoefs; c++) {
            if (used[c])
                continue;
            long off = s->offsets[c];
            double w = s->coefs[c];
            if (off == 0) {
                c0_d += w;
                used[c] = true;
                continue;
            }
            int match = -1;
            for (int d = c + 1; d < s->ncoefs; d++) {
                if (!used[d] && s->offsets[d] == -off && s->coefs[d] == w) {
                    match = d;
                    break;
                }
            }
            used[c] = true;
            if (match >= 0) {
                used[match] = true;
                pair_off[npairs] = (off > 0) ? off : -off;
                pair_w[npairs] = (TCoef)w;
                npairs++;
            } else {
                single_off[nsingles] = off;
                single_w[nsingles] = (TCoef)w;
                nsingles++;
            }
        }
        const TCoef c0 = (TCoef)c0_d;

        constexpr long B1 = 16;
        constexpr long B2 = 64;
        for (long jb1 = 0; jb1 < n1; jb1 += B1) {
            const long jb1_end = (jb1 + B1 < n1) ? (jb1 + B1) : n1;
            for (long jb2 = 0; jb2 < n2; jb2 += B2) {
                const long len = (jb2 + B2 <= n2) ? B2 : (n2 - jb2);
                for (long i0 = 0; i0 < n0; i0++) {
                    const TVal* a_i0 = a + i0 * stride0;
                    TVal* b_i0 = b + i0 * n1 * n2;
                    const double* vt_i0 = HAS_VT ? (vt + i0 * n1 * n2) : nullptr;
                    for (long i1 = jb1; i1 < jb1_end; i1++) {
                        const TVal* ac = a_i0 + i1 * stride1 + jb2;
                        TVal* bc_row = b_i0 + i1 * n2 + jb2;
                        TVal acc[B2];
                        if constexpr (HAS_VT) {
                            const double* vtc = vt_i0 + i1 * n2 + jb2;
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] = c0 * ac[k] + (TCoef)vtc[k] * ac[k];
                        } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] = c0 * ac[k];
                        }
                        int p = 0;
                        for (; p + 3 < npairs; p += 4) {
                            const TCoef w0 = pair_w[p], w1 = pair_w[p + 1];
                            const TCoef w2 = pair_w[p + 2], w3 = pair_w[p + 3];
                            const TVal* ap0 = ac + pair_off[p];
                            const TVal* am0 = ac - pair_off[p];
                            const TVal* ap1 = ac + pair_off[p + 1];
                            const TVal* am1 = ac - pair_off[p + 1];
                            const TVal* ap2 = ac + pair_off[p + 2];
                            const TVal* am2 = ac - pair_off[p + 2];
                            const TVal* ap3 = ac + pair_off[p + 3];
                            const TVal* am3 = ac - pair_off[p + 3];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] += w0 * (ap0[k] + am0[k])
                                        + w1 * (ap1[k] + am1[k])
                                        + w2 * (ap2[k] + am2[k])
                                        + w3 * (ap3[k] + am3[k]);
                        }
                        for (; p < npairs; p++) {
                            const TCoef w0 = pair_w[p];
                            const TVal* ap0 = ac + pair_off[p];
                            const TVal* am0 = ac - pair_off[p];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] += w0 * (ap0[k] + am0[k]);
                        }
                        for (int q = 0; q < nsingles; q++) {
                            const TCoef w0 = single_w[q];
                            const TVal* aq = ac + single_off[q];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (long k = 0; k < len; k++)
                                acc[k] += w0 * aq[k];
                        }
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (long k = 0; k < len; k++)
                            bc_row[k] = acc[k];
                    }
                }
            }
        }
        return;
    }

    for (long i0 = 0; i0 < n0; i0++) {
        const TVal* a_i0 = a + i0 * stride0;
        TVal* b_i0 = b + i0 * n1 * n2;
        const double* vt_i0 = HAS_VT ? (vt + i0 * n1 * n2) : nullptr;
        for (long i1 = 0; i1 < n1; i1++) {
            const TVal* a_row = a_i0 + i1 * stride1;
            TVal* b_row = b_i0 + i1 * n2;
            const double* vt_row = HAS_VT ? (vt_i0 + i1 * n2) : nullptr;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long i2 = 0; i2 < n2; i2++) {
                TVal x = TVal{};
                for (int c = 0; c < s->ncoefs; c++)
                    x += a_row[i2 + s->offsets[c]] * (TCoef)s->coefs[c];
                if constexpr (HAS_VT)
                    x += (TCoef)vt_row[i2] * a_row[i2];
                b_row[i2] = x;
            }
        }
    }
}

#endif  // BMGS_FD_IMPL_TEMPLATES_DEFINED

void
Z(bmgs_fd)(const bmgsstencil* s, const TGPAW* GPAW_RESTRICT a, TGPAW* GPAW_RESTRICT b)
{
    bmgs_fd_typed_impl<false, TGPAW, double>(s, a, nullptr, b);
}

void
Z(bmgs_fd_vt)(const bmgsstencil* s,
              const TGPAW* GPAW_RESTRICT a,
              const double* GPAW_RESTRICT vt,
              TGPAW* GPAW_RESTRICT b)
{
    bmgs_fd_typed_impl<true, TGPAW, double>(s, a, vt, b);
}

#ifndef BMGSCOMPLEX
void
bmgs_fd_f(const bmgsstencil* s, const float* GPAW_RESTRICT a, float* GPAW_RESTRICT b)
{
    bmgs_fd_typed_impl<false, float, float>(s, a, nullptr, b);
}
#else
void
bmgs_fd_fz(const bmgsstencil* s,
           const std::complex<float>* GPAW_RESTRICT a,
           std::complex<float>* GPAW_RESTRICT b)
{
    bmgs_fd_typed_impl<false, std::complex<float>, float>(s, a, nullptr, b);
}
#endif
