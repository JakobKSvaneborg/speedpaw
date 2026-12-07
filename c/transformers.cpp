/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Copyright (C) 2005-2020  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

#include "python_utils.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "extensions.h"
#include "gpaw_utils.h"
#include "bc.h"
#include "mympi.h"
#include "bmgs/bmgs.h"
#include "threading.h"
#include "transformers.h"

#ifdef GPAW_GPU
#include "gpu/gpu.h"
#include "gpu/bmgs.h"
PyObject* Transformer_apply_gpu(TransformerObject *self, PyObject *args);
#endif

#include <cstdlib>
#include <cstddef>
#include <vector>


template <int ND, bool HAS_DUAL, bool NEGATE>
static void restrict_k2_3d_box_d(const double* GPAW_RESTRICT src,
                                 const int src_n[3],
                                 const int nb[3],
                                 const int shift[3],
                                 int x0, int x1, int y0, int y1,
                                 int z0, int z1,
                                 double* GPAW_RESTRICT b,
                                 double* GPAW_RESTRICT b2,
                                 double scale,
                                 double* GPAW_RESTRICT line)
{
  if (x0 >= x1 || y0 >= y1 || z0 >= z1)
    return;
  const ptrdiff_t n2d = (ptrdiff_t)src_n[2] * ND;
  const ptrdiff_t n12d = (ptrdiff_t)src_n[1] * n2d;
  const ptrdiff_t nb2d = (ptrdiff_t)nb[2] * ND;
  const ptrdiff_t k_beg = (ptrdiff_t)(2 * z0 - shift[2]) * ND;
  const ptrdiff_t k_len = (ptrdiff_t)(2 * (z1 - z0) + 1) * ND;
  const int nz = z1 - z0;

  for (int i0 = x0; i0 < x1; i0++) {
    const ptrdiff_t x = 2 * i0 + 1 - shift[0];
    const double* pxm = src + (x - 1) * n12d;
    const double* px0 = src + x * n12d;
    const double* pxp = src + (x + 1) * n12d;
    for (int i1 = y0; i1 < y1; i1++) {
      const ptrdiff_t y = 2 * i1 + 1 - shift[1];
      const ptrdiff_t ym = (y - 1) * n2d + k_beg;
      const ptrdiff_t y0o = y * n2d + k_beg;
      const ptrdiff_t yp = (y + 1) * n2d + k_beg;
      const double* GPAW_RESTRICT r00 = pxm + ym;
      const double* GPAW_RESTRICT r01 = pxm + y0o;
      const double* GPAW_RESTRICT r02 = pxm + yp;
      const double* GPAW_RESTRICT r10 = px0 + ym;
      const double* GPAW_RESTRICT r11 = px0 + y0o;
      const double* GPAW_RESTRICT r12 = px0 + yp;
      const double* GPAW_RESTRICT r20 = pxp + ym;
      const double* GPAW_RESTRICT r21 = pxp + y0o;
      const double* GPAW_RESTRICT r22 = pxp + yp;
#ifdef _OPENMP
#pragma omp simd
#endif
      for (ptrdiff_t k = 0; k < k_len; k++) {
        const double sm = 0.5 * (r01[k] + 0.5 * (r00[k] + r02[k]));
        const double s0 = 0.5 * (r11[k] + 0.5 * (r10[k] + r12[k]));
        const double sp = 0.5 * (r21[k] + 0.5 * (r20[k] + r22[k]));
        line[k] = 0.5 * (s0 + 0.5 * (sm + sp));
      }
      const ptrdiff_t row_off =
          ((ptrdiff_t)i0 * nb[1] + i1) * nb2d + (ptrdiff_t)z0 * ND;
      double* GPAW_RESTRICT dst = b + row_off;
      double* GPAW_RESTRICT dst2 = HAS_DUAL ? (b2 + row_off) : nullptr;
      if constexpr (ND == 1) {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int j = 0; j < nz; j++) {
          const ptrdiff_t z = 2 * j + 1;
          double v = 0.5 * (line[z] + 0.5 * (line[z - 1] + line[z + 1]));
          if constexpr (NEGATE)
            v = -v;
          dst[j] = v;
          if constexpr (HAS_DUAL)
            dst2[j] = scale * v;
        }
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int j = 0; j < nz; j++) {
          const ptrdiff_t z = (2 * j + 1) * 2;
          double vr = 0.5 * (line[z] + 0.5 * (line[z - 2] + line[z + 2]));
          double vi = 0.5 * (line[z + 1] + 0.5 * (line[z - 1] + line[z + 3]));
          if constexpr (NEGATE) {
            vr = -vr;
            vi = -vi;
          }
          dst[2 * j] = vr;
          dst[2 * j + 1] = vi;
          if constexpr (HAS_DUAL) {
            dst2[2 * j] = scale * vr;
            dst2[2 * j + 1] = scale * vi;
          }
        }
      }
    }
  }
}

template <int ND, bool HAS_DUAL, bool NEGATE>
static void restrict_k2_3d_d(const double* GPAW_RESTRICT a, const int n[3],
                             double* GPAW_RESTRICT b,
                             double* GPAW_RESTRICT b2,
                             double scale,
                             double* GPAW_RESTRICT line)
{
  const int nb[3] = {(n[0] - 1) / 2, (n[1] - 1) / 2, (n[2] - 1) / 2};
  const int shift[3] = {0, 0, 0};
  restrict_k2_3d_box_d<ND, HAS_DUAL, NEGATE>(
      a, n, nb, shift, 0, nb[0], 0, nb[1], 0, nb[2], b, b2, scale, line);
}

template <int ND, bool SUB_ACC>
static void interpolate_k2_3d_box_d(const int skip[3][2],
                                    const double* GPAW_RESTRICT src,
                                    const int src_n[3],
                                    const int out_n[3],
                                    const int shift[3],
                                    int x0, int x1, int y0, int y1,
                                    int z0, int z1,
                                    double* GPAW_RESTRICT b,
                                    double* GPAW_RESTRICT line)
{
  if (x0 >= x1 || y0 >= y1 || z0 >= z1)
    return;
  const ptrdiff_t s2d = (ptrdiff_t)src_n[2] * ND;
  const ptrdiff_t s12d = (ptrdiff_t)src_n[1] * s2d;
  const ptrdiff_t out_n2d = (ptrdiff_t)out_n[2] * ND;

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
    const double* px0 = src + (ptrdiff_t)ix * s12d;
    const double* px1 = odd_x ? (px0 + s12d) : px0;
    for (int oy = y0; oy < y1; oy++) {
      const int gy = oy + skip[1][0];
      const int iy = (gy >> 1) - shift[1];
      const bool odd_y = (gy & 1) != 0;
      const ptrdiff_t y0o = (ptrdiff_t)iy * s2d + k_beg;
      const ptrdiff_t y1o = odd_y ? (y0o + s2d) : y0o;
      const double* GPAW_RESTRICT r00 = px0 + y0o;
      const double* GPAW_RESTRICT r01 = px0 + y1o;
      const double* GPAW_RESTRICT r10 = px1 + y0o;
      const double* GPAW_RESTRICT r11 = px1 + y1o;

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
          line[k] = 0.5 * (r00[k] + r01[k]);
      } else if (!odd_y) {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (ptrdiff_t k = 0; k < k_len; k++)
          line[k] = 0.5 * (r00[k] + r10[k]);
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (ptrdiff_t k = 0; k < k_len; k++)
          line[k] = 0.25 * ((r00[k] + r01[k]) + (r10[k] + r11[k]));
      }

      double* GPAW_RESTRICT dst =
          b + ((ptrdiff_t)ox * out_n[1] + oy) * out_n2d;
      if constexpr (ND == 1) {
        if (lead_odd) {
          const double v = 0.5 * (line[0] + line[1]);
          if constexpr (SUB_ACC)
            dst[z0] -= v;
          else
            dst[z0] = v;
        }
        const int r0 = ((oz_even0 + s20) >> 1) - shift[2] - iz_min;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int p = 0; p < npairs; p++) {
          const int oz = oz_even0 + 2 * p;
          const int r = r0 + p;
          const double v0 = line[r];
          const double v1 = 0.5 * (line[r] + line[r + 1]);
          if constexpr (SUB_ACC) {
            dst[oz] -= v0;
            dst[oz + 1] -= v1;
          } else {
            dst[oz] = v0;
            dst[oz + 1] = v1;
          }
        }
        if (oz_tail < z1) {
          const int r = ((oz_tail + s20) >> 1) - shift[2] - iz_min;
          if constexpr (SUB_ACC)
            dst[oz_tail] -= line[r];
          else
            dst[oz_tail] = line[r];
        }
      } else {
        if (lead_odd) {
          const double v0 = 0.5 * (line[0] + line[2]);
          const double v1 = 0.5 * (line[1] + line[3]);
          if constexpr (SUB_ACC) {
            dst[2 * z0] -= v0;
            dst[2 * z0 + 1] -= v1;
          } else {
            dst[2 * z0] = v0;
            dst[2 * z0 + 1] = v1;
          }
        }
        const int r0 = ((oz_even0 + s20) >> 1) - shift[2] - iz_min;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int p = 0; p < npairs; p++) {
          const int oz = (oz_even0 + 2 * p) * 2;
          const int r = (r0 + p) * 2;
          const double v0 = line[r];
          const double v1 = line[r + 1];
          const double v2 = 0.5 * (line[r] + line[r + 2]);
          const double v3 = 0.5 * (line[r + 1] + line[r + 3]);
          if constexpr (SUB_ACC) {
            dst[oz] -= v0;
            dst[oz + 1] -= v1;
            dst[oz + 2] -= v2;
            dst[oz + 3] -= v3;
          } else {
            dst[oz] = v0;
            dst[oz + 1] = v1;
            dst[oz + 2] = v2;
            dst[oz + 3] = v3;
          }
        }
        if (oz_tail < z1) {
          const int r = (((oz_tail + s20) >> 1) - shift[2] - iz_min) * 2;
          const int oz = oz_tail * 2;
          if constexpr (SUB_ACC) {
            dst[oz] -= line[r];
            dst[oz + 1] -= line[r + 1];
          } else {
            dst[oz] = line[r];
            dst[oz + 1] = line[r + 1];
          }
        }
      }
    }
  }
}

template <int ND, bool SUB_ACC>
static void interpolate_k2_3d_d(const int skip[3][2],
                                const double* GPAW_RESTRICT a,
                                const int size[3],
                                double* GPAW_RESTRICT b,
                                double* GPAW_RESTRICT line)
{
  const int out_n[3] = {
    (size[0] - 1) * 2 - skip[0][0] + skip[0][1],
    (size[1] - 1) * 2 - skip[1][0] + skip[1][1],
    (size[2] - 1) * 2 - skip[2][0] + skip[2][1]
  };
  const int shift[3] = {0, 0, 0};
  interpolate_k2_3d_box_d<ND, SUB_ACC>(
      skip, a, size, out_n, shift,
      0, out_n[0], 0, out_n[1], 0, out_n[2], b, line);
}

static inline int trans_first_mpi_axis(const boundary_conditions* bc)
{
  for (int i = 0; i < 3; i++) {
    if (bc->recvproc[i][0] >= 0 || bc->recvproc[i][1] >= 0 ||
        bc->sendproc[i][0] >= 0 || bc->sendproc[i][1] >= 0)
      return i;
  }
  return -1;
}

static inline bool trans_k2_interior_box(const TransformerObject* self,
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
static inline void eval_trans_boundary_6slabs(const int out_n[3],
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


static void Transformer_dealloc(TransformerObject *self)
{
#ifdef GPAW_GPU
  if (self->use_gpu) {
    transformer_dealloc_gpu(0);
    bc_dealloc_gpu(0);
  }
#endif
  bc_free(self->bc);
  PyObject_DEL(self);
}

// The actual computation routine for interpolation and restriction
// operations. The routine is used also in C-preconditioner
void transapply_worker(TransformerObject *self, int chunksize, int start,
		       int end, int thread_id, int nthreads,
		       const double* in, double* out,
		       bool real, const double_complex* ph)
{
  (void)nthreads;
  if (start >= end)
    return;
  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  size_t ng = (size_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2];

  size_t buf2size = (self->k == 2)
                    ? (size_t)bc->ndouble * size2[2]
                    : (self->interpolate ? (ng2 * 16) : ((ng2 + 1) / 2));
  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  double* buf2 = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize,
                 (size_t)bc->maxrecv * chunksize,
                 ng2 * chunksize,
                 buf2size,
                 &sendbuf, &recvbuf, &buf, &buf2);
  MPI_Request recvreq[2];
  MPI_Request sendreq[2];

  const double* my_in;
  double* my_out;

  size_t out_ng = ((size_t)bc->ndouble * self->size_out[0] * self->size_out[1]
                   * self->size_out[2]);

  const bool no_alias =
      (out + (size_t)end * out_ng <= in + (size_t)start * ng ||
       in + (size_t)end * ng <= out + (size_t)start * out_ng);
  const int first_mpi = (self->k == 2 && no_alias) ? trans_first_mpi_axis(bc) : -1;
  int out_n[3] = {0, 0, 0};
  int in_lo[3] = {0, 0, 0};
  int in_hi[3] = {0, 0, 0};
  const bool can_overlap =
      (first_mpi >= 0) && trans_k2_interior_box(self, out_n, in_lo, in_hi);
  const int shift_zero[3] = {0, 0, 0};

  for (int n = start; n < end; n += chunksize)
    {
      if (n + chunksize >= end && chunksize > 1)
        chunksize = end - n;
      my_in = in + (size_t)n * ng;
      my_out = out + (size_t)n * out_ng;
      if (can_overlap) {
        for (int i = 0; i < first_mpi; i++) {
          bc_unpack1(bc, my_in, buf, i,
                     recvreq, sendreq,
                     recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                     thread_id, chunksize);
          bc_unpack2(bc, buf, i,
                     recvreq, sendreq, recvbuf, chunksize);
        }
        bc_unpack1(bc, my_in, buf, first_mpi,
                   recvreq, sendreq,
                   recvbuf, sendbuf, ph ? (ph + 2 * first_mpi) : NULL,
                   thread_id, chunksize);
        for (int m = 0; m < chunksize; m++) {
          const double* im = my_in + (size_t)m * ng;
          double* om = my_out + (size_t)m * out_ng;
          if (real) {
            if (self->interpolate)
              interpolate_k2_3d_box_d<1, false>(
                  self->skip, im, size1, out_n, bc->padding,
                  in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                  om, buf2);
            else
              restrict_k2_3d_box_d<1, false, false>(
                  im, size1, out_n, bc->padding,
                  in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                  om, nullptr, 0.0, buf2);
          } else {
            if (self->interpolate)
              interpolate_k2_3d_box_d<2, false>(
                  self->skip, im, size1, out_n, bc->padding,
                  in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                  om, buf2);
            else
              restrict_k2_3d_box_d<2, false, false>(
                  im, size1, out_n, bc->padding,
                  in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                  om, nullptr, 0.0, buf2);
          }
        }
        bc_unpack2(bc, buf, first_mpi,
                   recvreq, sendreq, recvbuf, chunksize);
        for (int i = first_mpi + 1; i < 3; i++) {
          bc_unpack1(bc, my_in, buf, i,
                     recvreq, sendreq,
                     recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                     thread_id, chunksize);
          bc_unpack2(bc, buf, i,
                     recvreq, sendreq, recvbuf, chunksize);
        }
        for (int m = 0; m < chunksize; m++) {
          const double* bm = buf + (size_t)m * ng2;
          double* om = my_out + (size_t)m * out_ng;
          eval_trans_boundary_6slabs(
              out_n, in_lo, in_hi,
              [&](int x0, int x1, int y0, int y1, int z0, int z1) {
                if (real) {
                  if (self->interpolate)
                    interpolate_k2_3d_box_d<1, false>(
                        self->skip, bm, size2, out_n, shift_zero,
                        x0, x1, y0, y1, z0, z1, om, buf2);
                  else
                    restrict_k2_3d_box_d<1, false, false>(
                        bm, size2, out_n, shift_zero,
                        x0, x1, y0, y1, z0, z1, om, nullptr, 0.0, buf2);
                } else {
                  if (self->interpolate)
                    interpolate_k2_3d_box_d<2, false>(
                        self->skip, bm, size2, out_n, shift_zero,
                        x0, x1, y0, y1, z0, z1, om, buf2);
                  else
                    restrict_k2_3d_box_d<2, false, false>(
                        bm, size2, out_n, shift_zero,
                        x0, x1, y0, y1, z0, z1, om, nullptr, 0.0, buf2);
                }
              });
        }
        continue;
      }
      for (int i = 0; i < 3; i++)
        {
          bc_unpack1(bc, my_in, buf, i,
                     recvreq, sendreq,
                     recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                     thread_id, chunksize);
          bc_unpack2(bc, buf, i,
                     recvreq, sendreq, recvbuf, chunksize);
        }
      for (int m = 0; m < chunksize; m++) {
        if (self->k == 2) {
          if (real) {
            if (self->interpolate)
              interpolate_k2_3d_d<1, false>(self->skip, buf + (size_t)m * ng2,
                                            bc->size2, my_out + (size_t)m * out_ng,
                                            buf2);
            else
              restrict_k2_3d_d<1, false, false>(buf + (size_t)m * ng2, bc->size2,
                                                my_out + (size_t)m * out_ng,
                                                nullptr, 0.0, buf2);
          } else {
            if (self->interpolate)
              interpolate_k2_3d_d<2, false>(self->skip, buf + (size_t)m * ng2,
                                            bc->size2, my_out + (size_t)m * out_ng,
                                            buf2);
            else
              restrict_k2_3d_d<2, false, false>(buf + (size_t)m * ng2, bc->size2,
                                                my_out + (size_t)m * out_ng,
                                                nullptr, 0.0, buf2);
          }
        } else if (real) {
          if (self->interpolate)
            bmgs_interpolate(self->k, self->skip, buf + (size_t)m * ng2, bc->size2,
                             my_out + (size_t)m * out_ng, buf2);
          else
            bmgs_restrict(self->k, buf + (size_t)m * ng2, bc->size2,
                          my_out + (size_t)m * out_ng, buf2);
        } else {
          if (self->interpolate)
            bmgs_interpolatez(self->k, self->skip,
                              (double_complex*)(buf + (size_t)m * ng2),
                              bc->size2,
                              (double_complex*)(my_out + (size_t)m * out_ng),
                              (double_complex*)buf2);
          else
            bmgs_restrictz(self->k, (double_complex*)(buf + (size_t)m * ng2),
                           bc->size2,
                           (double_complex*)(my_out + (size_t)m * out_ng),
                           (double_complex*)buf2);
        }
      }
    }
}

void transapply_worker_restrict_dual(TransformerObject *self, int chunksize,
                                     int start, int end, int thread_id,
                                     int nthreads,
                                     const double* in,
                                     double* out_r, double* out_d,
                                     double scale, bool negate,
                                     bool real, const double_complex* ph)
{
  (void)nthreads;
  if (start >= end)
    return;
  if (self->k != 2 || self->interpolate) {
    transapply_worker(self, chunksize, start, end, thread_id, nthreads,
                      in, out_r, real, ph);
    const size_t out_ng = (size_t)self->bc->ndouble * self->size_out[0] *
                          self->size_out[1] * self->size_out[2];
    const size_t off = (size_t)start * out_ng;
    const size_t len = (size_t)(end - start) * out_ng;
    double* GPAW_RESTRICT rp = out_r + off;
    double* GPAW_RESTRICT dp = out_d + off;
    if (negate) {
#ifdef _OPENMP
#pragma omp simd
#endif
      for (size_t i = 0; i < len; i++) {
        const double v = -rp[i];
        rp[i] = v;
        dp[i] = scale * v;
      }
    } else {
#ifdef _OPENMP
#pragma omp simd
#endif
      for (size_t i = 0; i < len; i++)
        dp[i] = scale * rp[i];
    }
    return;
  }

  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  const size_t ng = (size_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  const size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2];
  const size_t out_ng = (size_t)bc->ndouble * self->size_out[0] *
                        self->size_out[1] * self->size_out[2];
  const size_t buf2size = (size_t)bc->ndouble * size2[2];

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  double* buf2 = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize,
                 (size_t)bc->maxrecv * chunksize,
                 ng2 * chunksize,
                 buf2size,
                 &sendbuf, &recvbuf, &buf, &buf2);
  MPI_Request recvreq[2];
  MPI_Request sendreq[2];

  const bool no_alias =
      (out_r + (size_t)end * out_ng <= in + (size_t)start * ng ||
       in + (size_t)end * ng <= out_r + (size_t)start * out_ng) &&
      (out_d + (size_t)end * out_ng <= in + (size_t)start * ng ||
       in + (size_t)end * ng <= out_d + (size_t)start * out_ng);
  const int first_mpi = no_alias ? trans_first_mpi_axis(bc) : -1;
  int out_n[3] = {0, 0, 0};
  int in_lo[3] = {0, 0, 0};
  int in_hi[3] = {0, 0, 0};
  const bool can_overlap =
      (first_mpi >= 0) && trans_k2_interior_box(self, out_n, in_lo, in_hi);
  const int shift_zero[3] = {0, 0, 0};

  for (int n = start; n < end; n += chunksize) {
    if (n + chunksize >= end && chunksize > 1)
      chunksize = end - n;
    const double* my_in = in + (size_t)n * ng;
    double* my_r = out_r + (size_t)n * out_ng;
    double* my_d = out_d + (size_t)n * out_ng;
    if (can_overlap) {
      for (int i = 0; i < first_mpi; i++) {
        bc_unpack1(bc, my_in, buf, i, recvreq, sendreq,
                   recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                   thread_id, chunksize);
        bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
      }
      bc_unpack1(bc, my_in, buf, first_mpi, recvreq, sendreq,
                 recvbuf, sendbuf, ph ? (ph + 2 * first_mpi) : NULL,
                 thread_id, chunksize);
      for (int m = 0; m < chunksize; m++) {
        const double* im = my_in + (size_t)m * ng;
        double* rm = my_r + (size_t)m * out_ng;
        double* dm = my_d + (size_t)m * out_ng;
        if (real) {
          if (negate)
            restrict_k2_3d_box_d<1, true, true>(
                im, size1, out_n, bc->padding,
                in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                rm, dm, scale, buf2);
          else
            restrict_k2_3d_box_d<1, true, false>(
                im, size1, out_n, bc->padding,
                in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                rm, dm, scale, buf2);
        } else {
          if (negate)
            restrict_k2_3d_box_d<2, true, true>(
                im, size1, out_n, bc->padding,
                in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                rm, dm, scale, buf2);
          else
            restrict_k2_3d_box_d<2, true, false>(
                im, size1, out_n, bc->padding,
                in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
                rm, dm, scale, buf2);
        }
      }
      bc_unpack2(bc, buf, first_mpi, recvreq, sendreq, recvbuf, chunksize);
      for (int i = first_mpi + 1; i < 3; i++) {
        bc_unpack1(bc, my_in, buf, i, recvreq, sendreq,
                   recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                   thread_id, chunksize);
        bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
      }
      for (int m = 0; m < chunksize; m++) {
        const double* bm = buf + (size_t)m * ng2;
        double* rm = my_r + (size_t)m * out_ng;
        double* dm = my_d + (size_t)m * out_ng;
        eval_trans_boundary_6slabs(
            out_n, in_lo, in_hi,
            [&](int x0, int x1, int y0, int y1, int z0, int z1) {
              if (real) {
                if (negate)
                  restrict_k2_3d_box_d<1, true, true>(
                      bm, size2, out_n, shift_zero,
                      x0, x1, y0, y1, z0, z1, rm, dm, scale, buf2);
                else
                  restrict_k2_3d_box_d<1, true, false>(
                      bm, size2, out_n, shift_zero,
                      x0, x1, y0, y1, z0, z1, rm, dm, scale, buf2);
              } else {
                if (negate)
                  restrict_k2_3d_box_d<2, true, true>(
                      bm, size2, out_n, shift_zero,
                      x0, x1, y0, y1, z0, z1, rm, dm, scale, buf2);
                else
                  restrict_k2_3d_box_d<2, true, false>(
                      bm, size2, out_n, shift_zero,
                      x0, x1, y0, y1, z0, z1, rm, dm, scale, buf2);
              }
            });
      }
      continue;
    }
    for (int i = 0; i < 3; i++) {
      bc_unpack1(bc, my_in, buf, i, recvreq, sendreq,
                 recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                 thread_id, chunksize);
      bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
    }
    for (int m = 0; m < chunksize; m++) {
      const double* bm = buf + (size_t)m * ng2;
      double* rm = my_r + (size_t)m * out_ng;
      double* dm = my_d + (size_t)m * out_ng;
      if (real) {
        if (negate)
          restrict_k2_3d_d<1, true, true>(bm, bc->size2, rm, dm, scale, buf2);
        else
          restrict_k2_3d_d<1, true, false>(bm, bc->size2, rm, dm, scale, buf2);
      } else {
        if (negate)
          restrict_k2_3d_d<2, true, true>(bm, bc->size2, rm, dm, scale, buf2);
        else
          restrict_k2_3d_d<2, true, false>(bm, bc->size2, rm, dm, scale, buf2);
      }
    }
  }
}

void transapply_worker_interp_sub(TransformerObject *self, int chunksize,
                                  int start, int end, int thread_id,
                                  int nthreads,
                                  const double* in,
                                  double* out_d, double* scratch_q,
                                  bool real, const double_complex* ph)
{
  (void)nthreads;
  if (start >= end)
    return;
  if (self->k != 2 || !self->interpolate) {
    transapply_worker(self, chunksize, start, end, thread_id, nthreads,
                      in, scratch_q, real, ph);
    const size_t out_ng = (size_t)self->bc->ndouble * self->size_out[0] *
                          self->size_out[1] * self->size_out[2];
    const size_t off = (size_t)start * out_ng;
    const size_t len = (size_t)(end - start) * out_ng;
    double* GPAW_RESTRICT dp = out_d + off;
    const double* GPAW_RESTRICT qp = scratch_q + off;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (size_t i = 0; i < len; i++)
      dp[i] -= qp[i];
    return;
  }

  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  const size_t ng = (size_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  const size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2];
  const size_t out_ng = (size_t)bc->ndouble * self->size_out[0] *
                        self->size_out[1] * self->size_out[2];
  const size_t buf2size = (size_t)bc->ndouble * size2[2];

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  double* buf2 = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize,
                 (size_t)bc->maxrecv * chunksize,
                 ng2 * chunksize,
                 buf2size,
                 &sendbuf, &recvbuf, &buf, &buf2);
  MPI_Request recvreq[2];
  MPI_Request sendreq[2];

  const bool no_alias =
      (out_d + (size_t)end * out_ng <= in + (size_t)start * ng ||
       in + (size_t)end * ng <= out_d + (size_t)start * out_ng);
  const int first_mpi = no_alias ? trans_first_mpi_axis(bc) : -1;
  int out_n[3] = {0, 0, 0};
  int in_lo[3] = {0, 0, 0};
  int in_hi[3] = {0, 0, 0};
  const bool can_overlap =
      (first_mpi >= 0) && trans_k2_interior_box(self, out_n, in_lo, in_hi);
  const int shift_zero[3] = {0, 0, 0};

  for (int n = start; n < end; n += chunksize) {
    if (n + chunksize >= end && chunksize > 1)
      chunksize = end - n;
    const double* my_in = in + (size_t)n * ng;
    double* my_d = out_d + (size_t)n * out_ng;
    if (can_overlap) {
      for (int i = 0; i < first_mpi; i++) {
        bc_unpack1(bc, my_in, buf, i, recvreq, sendreq,
                   recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                   thread_id, chunksize);
        bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
      }
      bc_unpack1(bc, my_in, buf, first_mpi, recvreq, sendreq,
                 recvbuf, sendbuf, ph ? (ph + 2 * first_mpi) : NULL,
                 thread_id, chunksize);
      for (int m = 0; m < chunksize; m++) {
        const double* im = my_in + (size_t)m * ng;
        double* dm = my_d + (size_t)m * out_ng;
        if (real)
          interpolate_k2_3d_box_d<1, true>(
              self->skip, im, size1, out_n, bc->padding,
              in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
              dm, buf2);
        else
          interpolate_k2_3d_box_d<2, true>(
              self->skip, im, size1, out_n, bc->padding,
              in_lo[0], in_hi[0], in_lo[1], in_hi[1], in_lo[2], in_hi[2],
              dm, buf2);
      }
      bc_unpack2(bc, buf, first_mpi, recvreq, sendreq, recvbuf, chunksize);
      for (int i = first_mpi + 1; i < 3; i++) {
        bc_unpack1(bc, my_in, buf, i, recvreq, sendreq,
                   recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                   thread_id, chunksize);
        bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
      }
      for (int m = 0; m < chunksize; m++) {
        const double* bm = buf + (size_t)m * ng2;
        double* dm = my_d + (size_t)m * out_ng;
        eval_trans_boundary_6slabs(
            out_n, in_lo, in_hi,
            [&](int x0, int x1, int y0, int y1, int z0, int z1) {
              if (real)
                interpolate_k2_3d_box_d<1, true>(
                    self->skip, bm, size2, out_n, shift_zero,
                    x0, x1, y0, y1, z0, z1, dm, buf2);
              else
                interpolate_k2_3d_box_d<2, true>(
                    self->skip, bm, size2, out_n, shift_zero,
                    x0, x1, y0, y1, z0, z1, dm, buf2);
            });
      }
      continue;
    }
    for (int i = 0; i < 3; i++) {
      bc_unpack1(bc, my_in, buf, i, recvreq, sendreq,
                 recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                 thread_id, chunksize);
      bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
    }
    for (int m = 0; m < chunksize; m++) {
      const double* bm = buf + (size_t)m * ng2;
      double* dm = my_d + (size_t)m * out_ng;
      if (real)
        interpolate_k2_3d_d<1, true>(self->skip, bm, bc->size2, dm, buf2);
      else
        interpolate_k2_3d_d<2, true>(self->skip, bm, bc->size2, dm, buf2);
    }
  }
}


static PyObject* Transformer_apply(TransformerObject *self, PyObject *args)
{
  PyArrayObject* input;
  PyArrayObject* output;
  PyArrayObject* phases = 0;
  if (!PyArg_ParseTuple(args, "OO|O", &input, &output, &phases))
    return NULL;

  int nin = 1;
  if (PyArray_NDIM(input) == 4)
    nin = PyArray_DIMS(input)[0];

  boundary_conditions* bc = self->bc;

  const double* in = DOUBLEP(input);
  double* out = DOUBLEP(output);
  bool real = (PyArray_DESCR(input)->type_num == NPY_DOUBLE);
  const double_complex* ph = (real ? 0 : COMPLEXP(phases));

  if (nin <= 0)
    Py_RETURN_NONE;

  // Chunk size must depend only on domain-invariant inputs across MPI ranks.
  constexpr size_t MAX_BYTES_PER_THREAD = 64ULL * 1024ULL * 1024ULL;
  int chunksize = bc_compute_chunksize(bc, nin, real, 1, MAX_BYTES_PER_THREAD);

#ifdef _OPENMP
  int max_threads = omp_get_max_threads();
  int safe_threads = bc_safe_threads(bc, max_threads);
#pragma omp parallel num_threads(safe_threads)
#endif
  {
  int thread_id = 0;
  int nthreads = 1;
  int start, end;
#ifdef _OPENMP
  thread_id = omp_get_thread_num();
  nthreads = omp_get_num_threads();
#endif
  SHARE_WORK(nin, nthreads, thread_id, &start, &end);
  transapply_worker(self, chunksize, start, end, thread_id, nthreads,
		    in, out, real, ph);
  } // omp parallel for
  Py_RETURN_NONE;
}

static PyObject * Transformer_get_async_sizes(TransformerObject *self, PyObject *args)
{
  if (!PyArg_ParseTuple(args, ""))
    return NULL;

#ifdef GPAW_ASYNC
  return Py_BuildValue("(ii)", 1, GPAW_ASYNC_D);
#else
  return Py_BuildValue("(ii)", 0, GPAW_ASYNC_D);
#endif
}

static PyMethodDef Transformer_Methods[] = {
    {"apply", (PyCFunction)Transformer_apply, METH_VARARGS, NULL},
#ifdef GPAW_GPU
    {"apply_gpu", (PyCFunction)Transformer_apply_gpu,
        METH_VARARGS, NULL},
#endif
    {"get_async_sizes",
     (PyCFunction)Transformer_get_async_sizes, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

PyTypeObject TransformerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "Transformer",
    sizeof(TransformerObject),
    0,
    (destructor)Transformer_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    "Transformer object",
    0, 0, 0, 0, 0, 0,
    Transformer_Methods
};

PyObject * NewTransformerObject(PyObject *obj, PyObject *args)
{
  PyArrayObject* size_in;
  PyArrayObject* size_out;
  int k;
  PyArrayObject* paddings;
  PyArrayObject* npaddings;
  PyArrayObject* skip;
  PyArrayObject* neighbors;
  int real;
  PyObject* comm_obj;
  int interpolate;
  int use_gpu = 0;
  if (!PyArg_ParseTuple(args, "OOiOOOOiOi|i",
                        &size_in, &size_out, &k, &paddings, &npaddings, &skip,
                        &neighbors, &real, &comm_obj,
                        &interpolate, &use_gpu))
    return NULL;

  TransformerObject* self = PyObject_NEW(TransformerObject, &TransformerType);
  if (self == NULL)
    return NULL;

  self->k = k;
  self->interpolate = interpolate;

  MPI_Comm comm = MPI_COMM_NULL;
  if (comm_obj != Py_None)
    comm = *((MPI_Comm*) PyLong_AsVoidPtr(comm_obj));

  const long (*nb)[2] = (const long (*)[2])LONGP(neighbors);
  const long (*pad)[2] = (const long (*)[2])LONGP(paddings);
  const long (*npad)[2] = (const long (*)[2])LONGP(npaddings);
  const long (*skp)[2] = (const long (*)[2])LONGP(skip);
  self->bc = bc_init(LONGP(size_in), pad, npad, nb, comm, real, 0);

  for (int c = 0; c < 3; c++)
      self->size_out[c] = LONGP(size_out)[c];

  for (int c = 0; c < 3; c++)
    for (int d = 0; d < 2; d++)
      self->skip[c][d] = (int)skp[c][d];

#ifdef GPAW_GPU
  self->use_gpu = use_gpu;
  if (self->use_gpu) {
    transformer_init_gpu(self);
  }
#endif
  return (PyObject*)self;
}
