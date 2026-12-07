/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Copyright (C) 2005-2020  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

//*** Double buffering code based on original code by             ***//
//*** Mads R. B. Kristensen - madsbk@diku.dk                      ***//

#include "python_utils.h"
#include "gpaw_utils.h"
#include "extensions.h"
#include "bc.h"
#include "mympi.h"

#ifdef _OPENMP
#include <omp.h>
#endif
#include "threading.h"
#include "operators.h"

#ifdef GPAW_ASYNC
  #define GPAW_ASYNC3 3
  #define GPAW_ASYNC2 2
#else
  #define GPAW_ASYNC3 1
  #define GPAW_ASYNC2 1
#endif

#ifdef GPAW_GPU
#include "gpu/gpu.h"
PyObject* Operator_relax_gpu(OperatorObject *self, PyObject *args);
PyObject* Operator_apply_gpu(OperatorObject *self, PyObject *args);
#endif

#include <algorithm>
#include <cstring>
#include <stdlib.h>
#include <vector>

void bmgs_fd_vt(const bmgsstencil* s, const double* a, const double* vt,
                double* b);
void bmgs_fd_vtz(const bmgsstencil* s, const double_complex* a, const double* vt,
                 double_complex* b);

static constexpr int OP_MAX_STENCIL = 128;

struct StencilSplitPlan {
  bool can_split = false;
  bool can_compact = false;
  bool is_axis_only = false;
  bool has_fast = false;
  int r = 0;
  int n[3] = {0, 0, 0};
  long pad_s0 = 0;
  long pad_s1 = 0;
  long unpad_s0 = 0;
  long unpad_s1 = 0;
  long pad_center_off = 0;
  bool is_ortho3 = false;
  bool is_ortho1 = false;
  double c0 = 0.0;
  double cx1 = 0.0, cx2 = 0.0, cx3 = 0.0;
  double cy1 = 0.0, cy2 = 0.0, cy3 = 0.0;
  double cz1 = 0.0, cz2 = 0.0, cz3 = 0.0;
  int npairs = 0;
  int nsingles = 0;
  long pair_pad[OP_MAX_STENCIL];
  long pair_unpad[OP_MAX_STENCIL];
  int pair_dx[OP_MAX_STENCIL];
  int pair_dy[OP_MAX_STENCIL];
  int pair_dz[OP_MAX_STENCIL];
  double pair_w[OP_MAX_STENCIL];
  long single_pad[OP_MAX_STENCIL];
  long single_unpad[OP_MAX_STENCIL];
  int single_dx[OP_MAX_STENCIL];
  int single_dy[OP_MAX_STENCIL];
  int single_dz[OP_MAX_STENCIL];
  double single_w[OP_MAX_STENCIL];
  int ncoefs = 0;
  const double* coefs = nullptr;
  const long* pad_offsets = nullptr;
  std::vector<long> unpad_offsets_vec;
};

static StencilSplitPlan build_stencil_split_plan(const bmgsstencil* s,
                                                 const boundary_conditions* bc,
                                                 bool allow_split,
                                                 bool real)
{
  (void)real;
  StencilSplitPlan plan;
  const int n0 = bc->size1[0];
  const int n1 = bc->size1[1];
  const int n2 = bc->size1[2];
  if (n0 <= 0 || n1 <= 0 || n2 <= 0)
    return plan;
  if (s->n[0] != n0 || s->n[1] != n1 || s->n[2] != n2)
    return plan;

  const long ps1 = (long)n2 + s->j[2];
  const long ps0 = (long)n1 * ps1 + s->j[1];
  const long us1 = (long)n2;
  const long us0 = (long)n1 * us1;

  plan.n[0] = n0;
  plan.n[1] = n1;
  plan.n[2] = n2;
  plan.pad_s0 = ps0;
  plan.pad_s1 = ps1;
  plan.unpad_s0 = us0;
  plan.unpad_s1 = us1;
  plan.pad_center_off = (s->j[0] + s->j[1] + s->j[2]) / 2;
  plan.ncoefs = s->ncoefs;
  plan.coefs = s->coefs;
  plan.pad_offsets = s->offsets;

  const int r = bc->padding[0];
  bool can_try_split = allow_split &&
      r > 0 && bc->padding[1] == r && bc->padding[2] == r &&
      bc->size2[0] == n0 + 2 * r &&
      bc->size2[1] == n1 + 2 * r &&
      bc->size2[2] == n2 + 2 * r &&
      bc->sendstart[0][0][0] == r &&
      bc->sendstart[0][0][1] == r &&
      bc->sendstart[0][0][2] == r &&
      s->j[2] == 2 * r &&
      s->j[1] == 2 * r * ps1 &&
      s->j[0] == 2 * r * ps0 &&
      n0 > 4 * r && n1 > 4 * r && n2 > 4 * r &&
      n0 >= 2 * r + 4 && n1 >= 2 * r + 4 && n2 >= 2 * r + 4;
  plan.r = can_try_split ? r : 0;

  auto decode_unpad = [&](long off, long& unpad_out,
                          int& dx_out, int& dy_out, int& dz_out) -> bool {
    if (!can_try_split)
      return false;
    long dx = (off >= 0) ? (off + ps0 / 2) / ps0 : -((-off + ps0 / 2) / ps0);
    long rem = off - dx * ps0;
    long dy = (rem >= 0) ? (rem + ps1 / 2) / ps1 : -((-rem + ps1 / 2) / ps1);
    long dz = rem - dy * ps1;
    if (dx < -r || dx > r || dy < -r || dy > r || dz < -r || dz > r ||
        dx * ps0 + dy * ps1 + dz != off)
      return false;
    unpad_out = dx * us0 + dy * us1 + dz;
    dx_out = (int)dx;
    dy_out = (int)dy;
    dz_out = (int)dz;
    return true;
  };

  auto check_compact = [&]() -> bool {
    if (bc->cfd && !plan.is_axis_only)
      return false;
    if (!plan.can_split || !plan.has_fast || plan.r <= 0 || plan.r > 6)
      return false;
    const int rr = plan.r;
    const int exp_w[3][3] = {
      {rr, n1, n2},
      {bc->cfd ? n0 : (n0 + 2 * rr), rr, n2},
      {bc->cfd ? n0 : (n0 + 2 * rr), bc->cfd ? n1 : (n1 + 2 * rr), rr}
    };
    for (int i = 0; i < 3; i++) {
      const ptrdiff_t fe = (ptrdiff_t)bc->ndouble *
                           exp_w[i][0] * exp_w[i][1] * exp_w[i][2];
      for (int d = 0; d < 2; d++) {
        for (int j = 0; j < 3; j++) {
          if (bc->sendsize[i][d][j] != exp_w[i][j] ||
              bc->recvsize[i][d][j] != exp_w[i][j])
            return false;
        }
        if (bc->sendproc[i][d] >= 0 && bc->nsend[i][d] != fe)
          return false;
        if (bc->recvproc[i][d] >= 0 && bc->nrecv[i][d] != fe)
          return false;
      }
    }
    return true;
  };

  if (s->ncoefs > OP_MAX_STENCIL) {
    if (can_try_split) {
      plan.unpad_offsets_vec.resize(s->ncoefs);
      for (int c = 0; c < s->ncoefs; c++) {
        int dxt = 0, dyt = 0, dzt = 0;
        if (!decode_unpad(s->offsets[c], plan.unpad_offsets_vec[c],
                          dxt, dyt, dzt))
          return plan;
      }
      plan.can_split = true;
    }
    return plan;
  }

  long unpad_tmp[OP_MAX_STENCIL] = {};
  int dx_tmp[OP_MAX_STENCIL] = {};
  int dy_tmp[OP_MAX_STENCIL] = {};
  int dz_tmp[OP_MAX_STENCIL] = {};
  if (can_try_split) {
    for (int c = 0; c < s->ncoefs; c++) {
      if (!decode_unpad(s->offsets[c], unpad_tmp[c],
                        dx_tmp[c], dy_tmp[c], dz_tmp[c])) {
        can_try_split = false;
        break;
      }
    }
  }
  plan.has_fast = true;
  plan.can_split = can_try_split;
  if (!can_try_split)
    plan.r = 0;

  if (r == 3 && s->ncoefs == 19) {
    double c0_d = 0.0;
    double cx_p[4] = {}, cx_m[4] = {};
    double cy_p[4] = {}, cy_m[4] = {};
    double cz_p[4] = {}, cz_m[4] = {};
    bool ortho3 = true;
    for (int c = 0; c < 19; c++) {
      long off = s->offsets[c];
      double w = s->coefs[c];
      if (off == 0) {
        c0_d += w;
      } else if (off >= 1 && off <= 3) {
        cz_p[off] += w;
      } else if (off <= -1 && off >= -3) {
        cz_m[-off] += w;
      } else if (off == ps1 || off == 2 * ps1 || off == 3 * ps1) {
        cy_p[off / ps1] += w;
      } else if (off == -ps1 || off == -2 * ps1 || off == -3 * ps1) {
        cy_m[-off / ps1] += w;
      } else if (off == ps0 || off == 2 * ps0 || off == 3 * ps0) {
        cx_p[off / ps0] += w;
      } else if (off == -ps0 || off == -2 * ps0 || off == -3 * ps0) {
        cx_m[-off / ps0] += w;
      } else {
        ortho3 = false;
        break;
      }
    }
    if (ortho3 &&
        cx_p[1] == cx_m[1] && cx_p[2] == cx_m[2] && cx_p[3] == cx_m[3] &&
        cy_p[1] == cy_m[1] && cy_p[2] == cy_m[2] && cy_p[3] == cy_m[3] &&
        cz_p[1] == cz_m[1] && cz_p[2] == cz_m[2] && cz_p[3] == cz_m[3]) {
      plan.is_ortho3 = true;
      plan.is_axis_only = true;
      plan.c0 = c0_d;
      plan.cx1 = cx_p[1]; plan.cx2 = cx_p[2]; plan.cx3 = cx_p[3];
      plan.cy1 = cy_p[1]; plan.cy2 = cy_p[2]; plan.cy3 = cy_p[3];
      plan.cz1 = cz_p[1]; plan.cz2 = cz_p[2]; plan.cz3 = cz_p[3];
      plan.can_compact = check_compact();
      return plan;
    }
  }

  if (r == 1 && s->ncoefs == 7) {
    double c0_d = 0.0;
    double cx_p = 0.0, cx_m = 0.0;
    double cy_p = 0.0, cy_m = 0.0;
    double cz_p = 0.0, cz_m = 0.0;
    bool ortho1 = true;
    for (int c = 0; c < 7; c++) {
      long off = s->offsets[c];
      double w = s->coefs[c];
      if (off == 0)
        c0_d += w;
      else if (off == 1)
        cz_p += w;
      else if (off == -1)
        cz_m += w;
      else if (off == ps1)
        cy_p += w;
      else if (off == -ps1)
        cy_m += w;
      else if (off == ps0)
        cx_p += w;
      else if (off == -ps0)
        cx_m += w;
      else {
        ortho1 = false;
        break;
      }
    }
    if (ortho1 && cx_p == cx_m && cy_p == cy_m && cz_p == cz_m) {
      plan.is_ortho1 = true;
      plan.is_axis_only = true;
      plan.c0 = c0_d;
      plan.cx1 = cx_p;
      plan.cy1 = cy_p;
      plan.cz1 = cz_p;
      plan.can_compact = check_compact();
      return plan;
    }
  }

  const long nd_scale = real ? 1 : 2;
  bool used[OP_MAX_STENCIL] = {};
  double c0_d = 0.0;
  bool axis_only = true;
  for (int c = 0; c < s->ncoefs; c++) {
    if (used[c])
      continue;
    long off_p = s->offsets[c];
    long off_u = unpad_tmp[c];
    int dxc = dx_tmp[c], dyc = dy_tmp[c], dzc = dz_tmp[c];
    double w = s->coefs[c];
    if (off_p == 0) {
      c0_d += w;
      used[c] = true;
      continue;
    }
    if (((dxc != 0) + (dyc != 0) + (dzc != 0)) > 1)
      axis_only = false;
    int match = -1;
    for (int d = c + 1; d < s->ncoefs; d++) {
      if (!used[d] && s->offsets[d] == -off_p && s->coefs[d] == w) {
        match = d;
        break;
      }
    }
    used[c] = true;
    if (match >= 0) {
      used[match] = true;
      const int idx = plan.npairs++;
      if (off_p > 0) {
        plan.pair_pad[idx] = off_p * nd_scale;
        plan.pair_unpad[idx] = off_u * nd_scale;
        plan.pair_dx[idx] = dxc;
        plan.pair_dy[idx] = dyc;
        plan.pair_dz[idx] = dzc;
      } else {
        plan.pair_pad[idx] = -off_p * nd_scale;
        plan.pair_unpad[idx] = -off_u * nd_scale;
        plan.pair_dx[idx] = -dxc;
        plan.pair_dy[idx] = -dyc;
        plan.pair_dz[idx] = -dzc;
      }
      plan.pair_w[idx] = w;
    } else {
      const int idx = plan.nsingles++;
      plan.single_pad[idx] = off_p * nd_scale;
      plan.single_unpad[idx] = off_u * nd_scale;
      plan.single_dx[idx] = dxc;
      plan.single_dy[idx] = dyc;
      plan.single_dz[idx] = dzc;
      plan.single_w[idx] = w;
    }
  }
  plan.c0 = c0_d;
  plan.is_axis_only = axis_only;
  plan.can_compact = check_compact();
  if (!real && !plan.can_compact) {
    plan.can_split = false;
    plan.r = 0;
  }
  return plan;
}

template <bool HAS_VT, bool USE_PAD, int ND>
static void eval_fd_pencil_1b(const StencilSplitPlan& plan,
                              const double* GPAW_RESTRICT a_band,
                              const double* GPAW_RESTRICT vt,
                              double* GPAW_RESTRICT b_band,
                              long x0, long x1,
                              long jb1, long jb1_end,
                              long jb2, long jb2_end)
{
  const long a_s0 = (USE_PAD ? plan.pad_s0 : plan.unpad_s0) * ND;
  const long a_s1 = (USE_PAD ? plan.pad_s1 : plan.unpad_s1) * ND;
  const long vt_s0 = plan.unpad_s0;
  const long vt_s1 = plan.unpad_s1;
  const long b_s0 = vt_s0 * ND;
  const long b_s1 = vt_s1 * ND;
  constexpr long B2_D = (ND == 2) ? 128 : 64;
  const long len_z = jb2_end - jb2;
  const long len_d = len_z * ND;
  const long k_beg = jb2 * ND;
  const long k_end = jb2_end * ND;

  if (plan.is_ortho3) {
    const double c0 = plan.c0;
    const double cx1 = plan.cx1, cx2 = plan.cx2, cx3 = plan.cx3;
    const double cy1 = plan.cy1, cy2 = plan.cy2, cy3 = plan.cy3;
    const double cz1 = plan.cz1, cz2 = plan.cz2, cz3 = plan.cz3;
    const long s0_1 = a_s0, s0_2 = 2 * a_s0, s0_3 = 3 * a_s0;
    const long s1_1 = a_s1, s1_2 = 2 * a_s1, s1_3 = 3 * a_s1;

    for (long i0 = x0; i0 < x1; i0++) {
      const double* a_i0 = a_band + i0 * a_s0;
      double* b_i0 = b_band + i0 * b_s0;
      const double* vt_i0 = HAS_VT ? (vt + i0 * vt_s0) : nullptr;
      for (long i1 = jb1; i1 < jb1_end; i1++) {
        const double* ac = a_i0 + i1 * a_s1;
        double* bc_row = b_i0 + i1 * b_s1;
        if constexpr (!HAS_VT) {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = k_beg; k < k_end; k++) {
            bc_row[k] = c0 * ac[k]
                + cz1 * (ac[k + ND] + ac[k - ND])
                + cz2 * (ac[k + 2 * ND] + ac[k - 2 * ND])
                + cz3 * (ac[k + 3 * ND] + ac[k - 3 * ND])
                + cy1 * (ac[k + s1_1] + ac[k - s1_1])
                + cy2 * (ac[k + s1_2] + ac[k - s1_2])
                + cy3 * (ac[k + s1_3] + ac[k - s1_3])
                + cx1 * (ac[k + s0_1] + ac[k - s0_1])
                + cx2 * (ac[k + s0_2] + ac[k - s0_2])
                + cx3 * (ac[k + s0_3] + ac[k - s0_3]);
          }
        } else if constexpr (ND == 1) {
          const double* vt_row = vt_i0 + i1 * vt_s1;
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long i2 = jb2; i2 < jb2_end; i2++) {
            bc_row[i2] = (c0 + vt_row[i2]) * ac[i2]
                + cz1 * (ac[i2 + 1] + ac[i2 - 1])
                + cz2 * (ac[i2 + 2] + ac[i2 - 2])
                + cz3 * (ac[i2 + 3] + ac[i2 - 3])
                + cy1 * (ac[i2 + s1_1] + ac[i2 - s1_1])
                + cy2 * (ac[i2 + s1_2] + ac[i2 - s1_2])
                + cy3 * (ac[i2 + s1_3] + ac[i2 - s1_3])
                + cx1 * (ac[i2 + s0_1] + ac[i2 - s0_1])
                + cx2 * (ac[i2 + s0_2] + ac[i2 - s0_2])
                + cx3 * (ac[i2 + s0_3] + ac[i2 - s0_3]);
          }
        } else {
          const double* vtc = vt_i0 + i1 * vt_s1 + jb2;
          double vt_dup[B2_D];
          for (long j = 0; j < len_z; j++) {
            const double v = c0 + vtc[j];
            vt_dup[2 * j] = v;
            vt_dup[2 * j + 1] = v;
          }
          const double* ac0 = ac + k_beg;
          double* bc0 = bc_row + k_beg;
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = 0; k < len_d; k++) {
            bc0[k] = vt_dup[k] * ac0[k]
                + cz1 * (ac0[k + 2] + ac0[k - 2])
                + cz2 * (ac0[k + 4] + ac0[k - 4])
                + cz3 * (ac0[k + 6] + ac0[k - 6])
                + cy1 * (ac0[k + s1_1] + ac0[k - s1_1])
                + cy2 * (ac0[k + s1_2] + ac0[k - s1_2])
                + cy3 * (ac0[k + s1_3] + ac0[k - s1_3])
                + cx1 * (ac0[k + s0_1] + ac0[k - s0_1])
                + cx2 * (ac0[k + s0_2] + ac0[k - s0_2])
                + cx3 * (ac0[k + s0_3] + ac0[k - s0_3]);
          }
        }
      }
    }
    return;
  }

  if (plan.is_ortho1) {
    const double c0 = plan.c0;
    const double cx1 = plan.cx1, cy1 = plan.cy1, cz1 = plan.cz1;
    const long s0_1 = a_s0, s1_1 = a_s1;
    for (long i0 = x0; i0 < x1; i0++) {
      const double* a_i0 = a_band + i0 * a_s0;
      double* b_i0 = b_band + i0 * b_s0;
      const double* vt_i0 = HAS_VT ? (vt + i0 * vt_s0) : nullptr;
      for (long i1 = jb1; i1 < jb1_end; i1++) {
        const double* ac = a_i0 + i1 * a_s1;
        double* bc_row = b_i0 + i1 * b_s1;
        if constexpr (!HAS_VT) {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = k_beg; k < k_end; k++) {
            bc_row[k] = c0 * ac[k]
                + cz1 * (ac[k + ND] + ac[k - ND])
                + cy1 * (ac[k + s1_1] + ac[k - s1_1])
                + cx1 * (ac[k + s0_1] + ac[k - s0_1]);
          }
        } else if constexpr (ND == 1) {
          const double* vt_row = vt_i0 + i1 * vt_s1;
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long i2 = jb2; i2 < jb2_end; i2++) {
            bc_row[i2] = (c0 + vt_row[i2]) * ac[i2]
                + cz1 * (ac[i2 + 1] + ac[i2 - 1])
                + cy1 * (ac[i2 + s1_1] + ac[i2 - s1_1])
                + cx1 * (ac[i2 + s0_1] + ac[i2 - s0_1]);
          }
        } else {
          const double* vtc = vt_i0 + i1 * vt_s1 + jb2;
          double vt_dup[B2_D];
          for (long j = 0; j < len_z; j++) {
            const double v = c0 + vtc[j];
            vt_dup[2 * j] = v;
            vt_dup[2 * j + 1] = v;
          }
          const double* ac0 = ac + k_beg;
          double* bc0 = bc_row + k_beg;
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = 0; k < len_d; k++) {
            bc0[k] = vt_dup[k] * ac0[k]
                + cz1 * (ac0[k + 2] + ac0[k - 2])
                + cy1 * (ac0[k + s1_1] + ac0[k - s1_1])
                + cx1 * (ac0[k + s0_1] + ac0[k - s0_1]);
          }
        }
      }
    }
    return;
  }

  if (plan.ncoefs <= OP_MAX_STENCIL) {
    const double c0 = plan.c0;
    const long* pair_off = USE_PAD ? plan.pair_pad : plan.pair_unpad;
    const long* single_off = USE_PAD ? plan.single_pad : plan.single_unpad;

    for (long i0 = x0; i0 < x1; i0++) {
      const double* a_i0 = a_band + i0 * a_s0;
      double* b_i0 = b_band + i0 * b_s0;
      const double* vt_i0 = HAS_VT ? (vt + i0 * vt_s0) : nullptr;
      for (long i1 = jb1; i1 < jb1_end; i1++) {
        const double* ac = a_i0 + i1 * a_s1 + k_beg;
        double* bc_row = b_i0 + i1 * b_s1 + k_beg;
        double acc[B2_D];
        int p = 0;
        if constexpr (!HAS_VT) {
          if (plan.npairs >= 4) {
            const double w0 = plan.pair_w[0], w1 = plan.pair_w[1];
            const double w2 = plan.pair_w[2], w3 = plan.pair_w[3];
            const double* ap0 = ac + pair_off[0];
            const double* am0 = ac - pair_off[0];
            const double* ap1 = ac + pair_off[1];
            const double* am1 = ac - pair_off[1];
            const double* ap2 = ac + pair_off[2];
            const double* am2 = ac - pair_off[2];
            const double* ap3 = ac + pair_off[3];
            const double* am3 = ac - pair_off[3];
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len_d; k++)
              acc[k] = c0 * ac[k]
                  + w0 * (ap0[k] + am0[k])
                  + w1 * (ap1[k] + am1[k])
                  + w2 * (ap2[k] + am2[k])
                  + w3 * (ap3[k] + am3[k]);
            p = 4;
          } else {
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len_d; k++)
              acc[k] = c0 * ac[k];
          }
        } else if constexpr (ND == 1) {
          const double* vtc = vt_i0 + i1 * vt_s1 + jb2;
          if (plan.npairs >= 4) {
            const double w0 = plan.pair_w[0], w1 = plan.pair_w[1];
            const double w2 = plan.pair_w[2], w3 = plan.pair_w[3];
            const double* ap0 = ac + pair_off[0];
            const double* am0 = ac - pair_off[0];
            const double* ap1 = ac + pair_off[1];
            const double* am1 = ac - pair_off[1];
            const double* ap2 = ac + pair_off[2];
            const double* am2 = ac - pair_off[2];
            const double* ap3 = ac + pair_off[3];
            const double* am3 = ac - pair_off[3];
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len_z; k++)
              acc[k] = (c0 + vtc[k]) * ac[k]
                  + w0 * (ap0[k] + am0[k])
                  + w1 * (ap1[k] + am1[k])
                  + w2 * (ap2[k] + am2[k])
                  + w3 * (ap3[k] + am3[k]);
            p = 4;
          } else {
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len_z; k++)
              acc[k] = (c0 + vtc[k]) * ac[k];
          }
        } else {
          const double* vtc = vt_i0 + i1 * vt_s1 + jb2;
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long j = 0; j < len_z; j++) {
            const double v = c0 + vtc[j];
            acc[2 * j] = v * ac[2 * j];
            acc[2 * j + 1] = v * ac[2 * j + 1];
          }
        }
        for (; p + 3 < plan.npairs; p += 4) {
          const double w0 = plan.pair_w[p], w1 = plan.pair_w[p + 1];
          const double w2 = plan.pair_w[p + 2], w3 = plan.pair_w[p + 3];
          const double* ap0 = ac + pair_off[p];
          const double* am0 = ac - pair_off[p];
          const double* ap1 = ac + pair_off[p + 1];
          const double* am1 = ac - pair_off[p + 1];
          const double* ap2 = ac + pair_off[p + 2];
          const double* am2 = ac - pair_off[p + 2];
          const double* ap3 = ac + pair_off[p + 3];
          const double* am3 = ac - pair_off[p + 3];
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = 0; k < len_d; k++)
            acc[k] += w0 * (ap0[k] + am0[k])
                    + w1 * (ap1[k] + am1[k])
                    + w2 * (ap2[k] + am2[k])
                    + w3 * (ap3[k] + am3[k]);
        }
        for (; p < plan.npairs; p++) {
          const double w0 = plan.pair_w[p];
          const double* ap0 = ac + pair_off[p];
          const double* am0 = ac - pair_off[p];
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = 0; k < len_d; k++)
            acc[k] += w0 * (ap0[k] + am0[k]);
        }
        for (int q = 0; q < plan.nsingles; q++) {
          const double w0 = plan.single_w[q];
          const double* aq = ac + single_off[q];
#ifdef _OPENMP
#pragma omp simd
#endif
          for (long k = 0; k < len_d; k++)
            acc[k] += w0 * aq[k];
        }
#ifdef _OPENMP
#pragma omp simd
#endif
        for (long k = 0; k < len_d; k++)
          bc_row[k] = acc[k];
      }
    }
    return;
  }

  const long* offs = USE_PAD ? plan.pad_offsets : plan.unpad_offsets_vec.data();
  for (long i0 = x0; i0 < x1; i0++) {
    const double* vt_i0 = HAS_VT ? (vt + i0 * vt_s0) : nullptr;
    for (long i1 = jb1; i1 < jb1_end; i1++) {
      const double* vt_row = HAS_VT ? (vt_i0 + i1 * vt_s1) : nullptr;
      const double* a_row = a_band + i0 * a_s0 + i1 * a_s1;
      double* b_row = b_band + i0 * b_s0 + i1 * b_s1;
      for (long i2 = jb2; i2 < jb2_end; i2++) {
        for (int d = 0; d < ND; d++) {
          const long k = i2 * ND + d;
          double x = 0.0;
          for (int c = 0; c < plan.ncoefs; c++)
            x += a_row[k + offs[c] * ND] * plan.coefs[c];
          if constexpr (HAS_VT)
            x += vt_row[i2] * a_row[k];
          b_row[k] = x;
        }
      }
    }
  }
}

template <bool USE_PAD>
static void eval_fd_subbox_batch(const StencilSplitPlan& plan,
                                 const double* a_base, ptrdiff_t a_stride,
                                 const double* vt,
                                 double* b_base, ptrdiff_t b_stride,
                                 int nb, bool real,
                                 long x0, long x1,
                                 long y0, long y1,
                                 long z0, long z1)
{
  if (x0 >= x1 || y0 >= y1 || z0 >= z1 || nb <= 0)
    return;
  const ptrdiff_t center_off =
      USE_PAD ? (real ? plan.pad_center_off : 2 * plan.pad_center_off) : 0;
  constexpr long B1 = 16;
  const long B2_Z = 64;

  if (!vt) {
    for (int m = 0; m < nb; m++) {
      const double* a_m = a_base + (ptrdiff_t)m * a_stride + center_off;
      double* b_m = b_base + (ptrdiff_t)m * b_stride;
      for (long jb1 = y0; jb1 < y1; jb1 += B1) {
        const long jb1_end = std::min(jb1 + B1, y1);
        for (long jb2 = z0; jb2 < z1; jb2 += B2_Z) {
          const long jb2_end = std::min(jb2 + B2_Z, z1);
          if (real)
            eval_fd_pencil_1b<false, USE_PAD, 1>(
                plan, a_m, nullptr, b_m, x0, x1, jb1, jb1_end, jb2, jb2_end);
          else
            eval_fd_pencil_1b<false, USE_PAD, 2>(
                plan, a_m, nullptr, b_m, x0, x1, jb1, jb1_end, jb2, jb2_end);
        }
      }
    }
    return;
  }

  // Band-outer over spatial tiles so each band's 7 x-planes and overlapping
  // y-tile boundaries stay hot in L1/L2 without evicting other bands.
  for (int m = 0; m < nb; m++) {
    const double* a_m = a_base + (ptrdiff_t)m * a_stride + center_off;
    double* b_m = b_base + (ptrdiff_t)m * b_stride;
    for (long jb1 = y0; jb1 < y1; jb1 += B1) {
      const long jb1_end = std::min(jb1 + B1, y1);
      for (long jb2 = z0; jb2 < z1; jb2 += B2_Z) {
        const long jb2_end = std::min(jb2 + B2_Z, z1);
        if (real)
          eval_fd_pencil_1b<true, USE_PAD, 1>(
              plan, a_m, vt, b_m, x0, x1, jb1, jb1_end, jb2, jb2_end);
        else
          eval_fd_pencil_1b<true, USE_PAD, 2>(
              plan, a_m, vt, b_m, x0, x1, jb1, jb1_end, jb2, jb2_end);
      }
    }
  }
}

static inline void eval_fd_interior_batch(const StencilSplitPlan& plan,
                                          const double* in_base,
                                          ptrdiff_t ng,
                                          const double* vt,
                                          double* out_base,
                                          int nb, bool real)
{
  const int r = plan.r;
  eval_fd_subbox_batch<false>(
      plan, in_base, ng, vt, out_base, ng, nb, real,
      r, plan.n[0] - r, r, plan.n[1] - r, r, plan.n[2] - r);
}

static inline void eval_fd_boundary_batch(const StencilSplitPlan& plan,
                                          const double* buf_base,
                                          ptrdiff_t ng2,
                                          const double* vt,
                                          double* out_base,
                                          ptrdiff_t ng,
                                          int nb, bool real)
{
  const int r = plan.r;
  const int n0 = plan.n[0], n1 = plan.n[1], n2 = plan.n[2];
  // Band-outer across the 6 boundary faces so each band's padded halo buffer
  // stays hot in L2 cache instead of streaming all nb buffers 6 times.
  for (int m = 0; m < nb; m++) {
    const double* b_m = buf_base + (ptrdiff_t)m * ng2;
    double* o_m = out_base + (ptrdiff_t)m * ng;
    eval_fd_subbox_batch<true>(plan, b_m, ng2, vt, o_m, ng, 1, real,
                               0, r, 0, n1, 0, n2);
    eval_fd_subbox_batch<true>(plan, b_m, ng2, vt, o_m, ng, 1, real,
                               n0 - r, n0, 0, n1, 0, n2);
    eval_fd_subbox_batch<true>(plan, b_m, ng2, vt, o_m, ng, 1, real,
                               r, n0 - r, 0, r, 0, n2);
    eval_fd_subbox_batch<true>(plan, b_m, ng2, vt, o_m, ng, 1, real,
                               r, n0 - r, n1 - r, n1, 0, n2);
    eval_fd_subbox_batch<true>(plan, b_m, ng2, vt, o_m, ng, 1, real,
                               r, n0 - r, r, n1 - r, 0, r);
    eval_fd_subbox_batch<true>(plan, b_m, ng2, vt, o_m, ng, 1, real,
                               r, n0 - r, r, n1 - r, n2 - r, n2);
  }
}

template <bool USE_PAD, bool HAS_BETA, int ND>
static void eval_fd_subbox_epilogue_1b(const StencilSplitPlan& plan,
                                       const double* GPAW_RESTRICT a_band,
                                       const double* GPAW_RESTRICT r_band,
                                       double* GPAW_RESTRICT b_band,
                                       double alpha, double beta,
                                       long x0, long x1, long y0, long y1,
                                       long z0, long z1)
{
  if (x0 >= x1 || y0 >= y1 || z0 >= z1)
    return;

  const long a_s0 = (USE_PAD ? plan.pad_s0 : plan.unpad_s0) * ND;
  const long a_s1 = (USE_PAD ? plan.pad_s1 : plan.unpad_s1) * ND;
  const long b_s0 = plan.unpad_s0 * ND;
  const long b_s1 = plan.unpad_s1 * ND;
  constexpr long B1 = 16;
  constexpr long B2_D = (ND == 2) ? 128 : 64;
  constexpr long B2_Z = B2_D / ND;

  if (plan.is_ortho3) {
    const double c0 = plan.c0;
    const double cx1 = plan.cx1, cx2 = plan.cx2, cx3 = plan.cx3;
    const double cy1 = plan.cy1, cy2 = plan.cy2, cy3 = plan.cy3;
    const double cz1 = plan.cz1, cz2 = plan.cz2, cz3 = plan.cz3;
    const long s0_1 = a_s0, s0_2 = 2 * a_s0, s0_3 = 3 * a_s0;
    const long s1_1 = a_s1, s1_2 = 2 * a_s1, s1_3 = 3 * a_s1;

    for (long jb1 = y0; jb1 < y1; jb1 += B1) {
      const long jb1_end = std::min(jb1 + B1, y1);
      for (long jb2 = z0; jb2 < z1; jb2 += B2_Z) {
        const long k_beg = jb2 * ND;
        const long k_end = std::min(jb2 + B2_Z, z1) * ND;
        for (long i0 = x0; i0 < x1; i0++) {
          const double* a_i0 = a_band + i0 * a_s0;
          const double* r_i0 = r_band + i0 * b_s0;
          double* b_i0 = b_band + i0 * b_s0;
          for (long i1 = jb1; i1 < jb1_end; i1++) {
            const double* GPAW_RESTRICT ac = a_i0 + i1 * a_s1;
            const double* GPAW_RESTRICT rc = r_i0 + i1 * b_s1;
            double* GPAW_RESTRICT bc_row = b_i0 + i1 * b_s1;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = k_beg; k < k_end; k++) {
              const double x = c0 * ac[k]
                  + cz1 * (ac[k + ND] + ac[k - ND])
                  + cz2 * (ac[k + 2 * ND] + ac[k - 2 * ND])
                  + cz3 * (ac[k + 3 * ND] + ac[k - 3 * ND])
                  + cy1 * (ac[k + s1_1] + ac[k - s1_1])
                  + cy2 * (ac[k + s1_2] + ac[k - s1_2])
                  + cy3 * (ac[k + s1_3] + ac[k - s1_3])
                  + cx1 * (ac[k + s0_1] + ac[k - s0_1])
                  + cx2 * (ac[k + s0_2] + ac[k - s0_2])
                  + cx3 * (ac[k + s0_3] + ac[k - s0_3]);
              if constexpr (HAS_BETA)
                bc_row[k] = alpha * (x - rc[k]) + beta * ac[k];
              else
                bc_row[k] = alpha * (x - rc[k]);
            }
          }
        }
      }
    }
    return;
  }

  if (plan.is_ortho1) {
    const double c0 = plan.c0;
    const double cx1 = plan.cx1, cy1 = plan.cy1, cz1 = plan.cz1;
    const long s0_1 = a_s0, s1_1 = a_s1;
    for (long jb1 = y0; jb1 < y1; jb1 += B1) {
      const long jb1_end = std::min(jb1 + B1, y1);
      for (long jb2 = z0; jb2 < z1; jb2 += B2_Z) {
        const long k_beg = jb2 * ND;
        const long k_end = std::min(jb2 + B2_Z, z1) * ND;
        for (long i0 = x0; i0 < x1; i0++) {
          const double* a_i0 = a_band + i0 * a_s0;
          const double* r_i0 = r_band + i0 * b_s0;
          double* b_i0 = b_band + i0 * b_s0;
          for (long i1 = jb1; i1 < jb1_end; i1++) {
            const double* GPAW_RESTRICT ac = a_i0 + i1 * a_s1;
            const double* GPAW_RESTRICT rc = r_i0 + i1 * b_s1;
            double* GPAW_RESTRICT bc_row = b_i0 + i1 * b_s1;
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = k_beg; k < k_end; k++) {
              const double x = c0 * ac[k]
                  + cz1 * (ac[k + ND] + ac[k - ND])
                  + cy1 * (ac[k + s1_1] + ac[k - s1_1])
                  + cx1 * (ac[k + s0_1] + ac[k - s0_1]);
              if constexpr (HAS_BETA)
                bc_row[k] = alpha * (x - rc[k]) + beta * ac[k];
              else
                bc_row[k] = alpha * (x - rc[k]);
            }
          }
        }
      }
    }
    return;
  }

  if (plan.ncoefs <= OP_MAX_STENCIL) {
    const double c0 = plan.c0;
    const long* pair_off = USE_PAD ? plan.pair_pad : plan.pair_unpad;
    const long* single_off = USE_PAD ? plan.single_pad : plan.single_unpad;

    for (long jb1 = y0; jb1 < y1; jb1 += B1) {
      const long jb1_end = std::min(jb1 + B1, y1);
      for (long jb2 = z0; jb2 < z1; jb2 += B2_Z) {
        const long len_d = std::min(B2_Z, z1 - jb2) * ND;
        const long k_beg = jb2 * ND;
        for (long i0 = x0; i0 < x1; i0++) {
          const double* a_i0 = a_band + i0 * a_s0;
          const double* r_i0 = r_band + i0 * b_s0;
          double* b_i0 = b_band + i0 * b_s0;
          for (long i1 = jb1; i1 < jb1_end; i1++) {
            const double* GPAW_RESTRICT ac = a_i0 + i1 * a_s1 + k_beg;
            const double* GPAW_RESTRICT rc = r_i0 + i1 * b_s1 + k_beg;
            double* GPAW_RESTRICT bc_row = b_i0 + i1 * b_s1 + k_beg;
            double acc[B2_D];
            int p = 0;
            if (plan.npairs >= 4) {
              const double w0 = plan.pair_w[0], w1 = plan.pair_w[1];
              const double w2 = plan.pair_w[2], w3 = plan.pair_w[3];
              const double* ap0 = ac + pair_off[0];
              const double* am0 = ac - pair_off[0];
              const double* ap1 = ac + pair_off[1];
              const double* am1 = ac - pair_off[1];
              const double* ap2 = ac + pair_off[2];
              const double* am2 = ac - pair_off[2];
              const double* ap3 = ac + pair_off[3];
              const double* am3 = ac - pair_off[3];
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len_d; k++)
                acc[k] = c0 * ac[k]
                    + w0 * (ap0[k] + am0[k])
                    + w1 * (ap1[k] + am1[k])
                    + w2 * (ap2[k] + am2[k])
                    + w3 * (ap3[k] + am3[k]);
              p = 4;
            } else {
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len_d; k++)
                acc[k] = c0 * ac[k];
            }
            for (; p + 3 < plan.npairs; p += 4) {
              const double w0 = plan.pair_w[p], w1 = plan.pair_w[p + 1];
              const double w2 = plan.pair_w[p + 2], w3 = plan.pair_w[p + 3];
              const double* ap0 = ac + pair_off[p];
              const double* am0 = ac - pair_off[p];
              const double* ap1 = ac + pair_off[p + 1];
              const double* am1 = ac - pair_off[p + 1];
              const double* ap2 = ac + pair_off[p + 2];
              const double* am2 = ac - pair_off[p + 2];
              const double* ap3 = ac + pair_off[p + 3];
              const double* am3 = ac - pair_off[p + 3];
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len_d; k++)
                acc[k] += w0 * (ap0[k] + am0[k])
                        + w1 * (ap1[k] + am1[k])
                        + w2 * (ap2[k] + am2[k])
                        + w3 * (ap3[k] + am3[k]);
            }
            for (; p < plan.npairs; p++) {
              const double w0 = plan.pair_w[p];
              const double* ap0 = ac + pair_off[p];
              const double* am0 = ac - pair_off[p];
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len_d; k++)
                acc[k] += w0 * (ap0[k] + am0[k]);
            }
            for (int q = 0; q < plan.nsingles; q++) {
              const double w0 = plan.single_w[q];
              const double* aq = ac + single_off[q];
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len_d; k++)
                acc[k] += w0 * aq[k];
            }
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len_d; k++) {
              if constexpr (HAS_BETA)
                bc_row[k] = alpha * (acc[k] - rc[k]) + beta * ac[k];
              else
                bc_row[k] = alpha * (acc[k] - rc[k]);
            }
          }
        }
      }
    }
    return;
  }

  const long* offs = USE_PAD ? plan.pad_offsets : plan.unpad_offsets_vec.data();
  for (long i0 = x0; i0 < x1; i0++) {
    for (long i1 = y0; i1 < y1; i1++) {
      const double* a_row = a_band + i0 * a_s0 + i1 * a_s1;
      const double* r_row = r_band + i0 * b_s0 + i1 * b_s1;
      double* b_row = b_band + i0 * b_s0 + i1 * b_s1;
      for (long k = z0 * ND; k < z1 * ND; k++) {
        double x = 0.0;
        for (int c = 0; c < plan.ncoefs; c++)
          x += a_row[k + offs[c] * ND] * plan.coefs[c];
        if constexpr (HAS_BETA)
          b_row[k] = alpha * (x - r_row[k]) + beta * a_row[k];
        else
          b_row[k] = alpha * (x - r_row[k]);
      }
    }
  }
}

template <bool USE_PAD>
static void eval_fd_subbox_epilogue_batch(const StencilSplitPlan& plan,
                                          const double* a_base,
                                          ptrdiff_t a_stride,
                                          const double* rhs_base,
                                          double* b_base,
                                          ptrdiff_t b_stride,
                                          int nb, double alpha, double beta,
                                          bool real,
                                          long x0, long x1,
                                          long y0, long y1,
                                          long z0, long z1)
{
  const ptrdiff_t center_off =
      USE_PAD ? (real ? plan.pad_center_off : 2 * plan.pad_center_off) : 0;
  const bool has_beta = (beta != 0.0);
  for (int m = 0; m < nb; m++) {
    const double* a_m = a_base + (ptrdiff_t)m * a_stride + center_off;
    const double* r_m = rhs_base + (ptrdiff_t)m * b_stride;
    double* b_m = b_base + (ptrdiff_t)m * b_stride;
    if (real) {
      if (has_beta)
        eval_fd_subbox_epilogue_1b<USE_PAD, true, 1>(
            plan, a_m, r_m, b_m, alpha, beta, x0, x1, y0, y1, z0, z1);
      else
        eval_fd_subbox_epilogue_1b<USE_PAD, false, 1>(
            plan, a_m, r_m, b_m, alpha, 0.0, x0, x1, y0, y1, z0, z1);
    } else {
      if (has_beta)
        eval_fd_subbox_epilogue_1b<USE_PAD, true, 2>(
            plan, a_m, r_m, b_m, alpha, beta, x0, x1, y0, y1, z0, z1);
      else
        eval_fd_subbox_epilogue_1b<USE_PAD, false, 2>(
            plan, a_m, r_m, b_m, alpha, 0.0, x0, x1, y0, y1, z0, z1);
    }
  }
}

static inline void eval_fd_interior_epilogue_batch(const StencilSplitPlan& plan,
                                                   const double* in_base,
                                                   ptrdiff_t ng,
                                                   const double* rhs_base,
                                                   double* out_base,
                                                   int nb,
                                                   double alpha, double beta,
                                                   bool real)
{
  const int r = plan.r;
  eval_fd_subbox_epilogue_batch<false>(
      plan, in_base, ng, rhs_base, out_base, ng, nb, alpha, beta, real,
      r, plan.n[0] - r, r, plan.n[1] - r, r, plan.n[2] - r);
}

static inline void eval_fd_boundary_epilogue_batch(const StencilSplitPlan& plan,
                                                   const double* buf_base,
                                                   ptrdiff_t ng2,
                                                   const double* rhs_base,
                                                   double* out_base,
                                                   ptrdiff_t ng,
                                                   int nb,
                                                   double alpha, double beta,
                                                   bool real)
{
  const int r = plan.r;
  const int n0 = plan.n[0], n1 = plan.n[1], n2 = plan.n[2];
  for (int m = 0; m < nb; m++) {
    const double* b_m = buf_base + (ptrdiff_t)m * ng2;
    const double* r_m = rhs_base + (ptrdiff_t)m * ng;
    double* o_m = out_base + (ptrdiff_t)m * ng;
    eval_fd_subbox_epilogue_batch<true>(
        plan, b_m, ng2, r_m, o_m, ng, 1, alpha, beta, real,
        0, r, 0, n1, 0, n2);
    eval_fd_subbox_epilogue_batch<true>(
        plan, b_m, ng2, r_m, o_m, ng, 1, alpha, beta, real,
        n0 - r, n0, 0, n1, 0, n2);
    eval_fd_subbox_epilogue_batch<true>(
        plan, b_m, ng2, r_m, o_m, ng, 1, alpha, beta, real,
        r, n0 - r, 0, r, 0, n2);
    eval_fd_subbox_epilogue_batch<true>(
        plan, b_m, ng2, r_m, o_m, ng, 1, alpha, beta, real,
        r, n0 - r, n1 - r, n1, 0, n2);
    eval_fd_subbox_epilogue_batch<true>(
        plan, b_m, ng2, r_m, o_m, ng, 1, alpha, beta, real,
        r, n0 - r, r, n1 - r, 0, r);
    eval_fd_subbox_epilogue_batch<true>(
        plan, b_m, ng2, r_m, o_m, ng, 1, alpha, beta, real,
        r, n0 - r, r, n1 - r, n2 - r, n2);
  }
}

template <bool HAS_BETA>
static void eval_fd_stencil_epilogue_impl(const bmgsstencil* s,
                                          const double* GPAW_RESTRICT buf_m,
                                          const double* GPAW_RESTRICT rhs_m,
                                          double* GPAW_RESTRICT out_m,
                                          double alpha, double beta, int nd)
{
  const long n0 = s->n[0], n1 = s->n[1], n2 = s->n[2];
  if (n0 <= 0 || n1 <= 0 || n2 <= 0)
    return;
  const double* a = buf_m + ((s->j[0] + s->j[1] + s->j[2]) / 2) * nd;
  const long row_len = n2 * nd;
  const long a_s1 = (s->j[2] + n2) * nd;
  const long a_s0 = (s->j[1] + n1 * (s->j[2] + n2)) * nd;
  const long b_s1 = row_len;
  const long b_s0 = n1 * row_len;
  constexpr long B1 = 16;
  constexpr long B2 = 64;

  // Fast paired-symmetric SIMD path for stencils with <= OP_MAX_STENCIL points
  // (covers all standard real & complex FD Laplacians, ortho and non-ortho).
  if (s->ncoefs <= OP_MAX_STENCIL) {
    bool used[OP_MAX_STENCIL] = {};
    double c0 = 0.0;
    long pair_off[OP_MAX_STENCIL];
    double pair_w[OP_MAX_STENCIL];
    long single_off[OP_MAX_STENCIL];
    double single_w[OP_MAX_STENCIL];
    int npairs = 0, nsingles = 0;
    for (int c = 0; c < s->ncoefs; c++) {
      if (used[c])
        continue;
      long off = s->offsets[c];
      double w = s->coefs[c];
      if (off == 0) {
        c0 += w;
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
        pair_off[npairs] = ((off > 0) ? off : -off) * nd;
        pair_w[npairs] = w;
        npairs++;
      } else {
        single_off[nsingles] = off * nd;
        single_w[nsingles] = w;
        nsingles++;
      }
    }

    for (long jb1 = 0; jb1 < n1; jb1 += B1) {
      const long jb1_end = std::min(jb1 + B1, n1);
      for (long jb2 = 0; jb2 < row_len; jb2 += B2) {
        const long len = std::min(B2, row_len - jb2);
        for (long i0 = 0; i0 < n0; i0++) {
          const double* a_i0 = a + i0 * a_s0;
          const double* r_i0 = rhs_m + i0 * b_s0;
          double* b_i0 = out_m + i0 * b_s0;
          for (long i1 = jb1; i1 < jb1_end; i1++) {
            const double* ac = a_i0 + i1 * a_s1 + jb2;
            const double* rc = r_i0 + i1 * b_s1 + jb2;
            double* bc_row = b_i0 + i1 * b_s1 + jb2;
            double acc[B2];
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len; k++)
              acc[k] = c0 * ac[k];
            int p = 0;
            for (; p + 3 < npairs; p += 4) {
              const double w0 = pair_w[p], w1 = pair_w[p + 1];
              const double w2 = pair_w[p + 2], w3 = pair_w[p + 3];
              const double* ap0 = ac + pair_off[p];
              const double* am0 = ac - pair_off[p];
              const double* ap1 = ac + pair_off[p + 1];
              const double* am1 = ac - pair_off[p + 1];
              const double* ap2 = ac + pair_off[p + 2];
              const double* am2 = ac - pair_off[p + 2];
              const double* ap3 = ac + pair_off[p + 3];
              const double* am3 = ac - pair_off[p + 3];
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
              const double w0 = pair_w[p];
              const double* ap0 = ac + pair_off[p];
              const double* am0 = ac - pair_off[p];
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len; k++)
                acc[k] += w0 * (ap0[k] + am0[k]);
            }
            for (int q = 0; q < nsingles; q++) {
              const double w0 = single_w[q];
              const double* aq = ac + single_off[q];
#ifdef _OPENMP
#pragma omp simd
#endif
              for (long k = 0; k < len; k++)
                acc[k] += w0 * aq[k];
            }
#ifdef _OPENMP
#pragma omp simd
#endif
            for (long k = 0; k < len; k++) {
              if constexpr (HAS_BETA)
                bc_row[k] = alpha * (acc[k] - rc[k]) + beta * ac[k];
              else
                bc_row[k] = alpha * (acc[k] - rc[k]);
            }
          }
        }
      }
    }
    return;
  }

  for (long i0 = 0; i0 < n0; i0++) {
    const double* a_i0 = a + i0 * a_s0;
    const double* r_i0 = rhs_m + i0 * b_s0;
    double* b_i0 = out_m + i0 * b_s0;
    for (long i1 = 0; i1 < n1; i1++) {
      const double* ac = a_i0 + i1 * a_s1;
      const double* rc = r_i0 + i1 * b_s1;
      double* bc_row = b_i0 + i1 * b_s1;
      for (long k = 0; k < row_len; k++) {
        double x = 0.0;
        for (int c = 0; c < s->ncoefs; c++)
          x += ac[k + s->offsets[c] * nd] * s->coefs[c];
        if constexpr (HAS_BETA)
          bc_row[k] = alpha * (x - rc[k]) + beta * ac[k];
        else
          bc_row[k] = alpha * (x - rc[k]);
      }
    }
  }
}

static inline void eval_fd_stencil_epilogue(const bmgsstencil* stencil,
                                            const double* buf_m,
                                            const double* rhs_m,
                                            double* out_m,
                                            double alpha, double beta,
                                            bool real)
{
  const int nd = real ? 1 : 2;
  if (beta != 0.0)
    eval_fd_stencil_epilogue_impl<true>(
        stencil, buf_m, rhs_m, out_m, alpha, beta, nd);
  else
    eval_fd_stencil_epilogue_impl<false>(
        stencil, buf_m, rhs_m, out_m, alpha, 0.0, nd);
}

template <typename T>
static inline void paste_boundary_shell_impl(const T* GPAW_RESTRICT src,
                                             T* GPAW_RESTRICT dst,
                                             int n0, int n1, int n2, int r)
{
  const int p1 = n1 + 2 * r;
  const int p2 = n2 + 2 * r;
  const int cx0 = std::min(2 * r, n0);
  const int cx1 = std::max(cx0, n0 - 2 * r);
  const int cy0 = std::min(2 * r, n1);
  const int cy1 = std::max(cy0, n1 - 2 * r);
  const int cz0 = std::min(2 * r, n2);
  const int cz1 = std::max(cz0, n2 - 2 * r);

  auto copy_row_full = [&](int i0, int i1) {
    const T* s = src + ((ptrdiff_t)i0 * n1 + i1) * n2;
    T* d = dst + (((ptrdiff_t)i0 + r) * p1 + (i1 + r)) * p2 + r;
    std::memcpy(d, s, (size_t)n2 * sizeof(T));
  };

  if (cx0 >= cx1 || cy0 >= cy1 || cz0 >= cz1) {
    for (int i0 = 0; i0 < n0; i0++)
      for (int i1 = 0; i1 < n1; i1++)
        copy_row_full(i0, i1);
    return;
  }

  for (int i0 = 0; i0 < cx0; i0++)
    for (int i1 = 0; i1 < n1; i1++)
      copy_row_full(i0, i1);

  for (int i0 = cx0; i0 < cx1; i0++) {
    for (int i1 = 0; i1 < cy0; i1++)
      copy_row_full(i0, i1);
    for (int i1 = cy0; i1 < cy1; i1++) {
      const T* s = src + ((ptrdiff_t)i0 * n1 + i1) * n2;
      T* d = dst + (((ptrdiff_t)i0 + r) * p1 + (i1 + r)) * p2 + r;
      for (int k = 0; k < cz0; k++)
        d[k] = s[k];
      for (int k = cz1; k < n2; k++)
        d[k] = s[k];
    }
    for (int i1 = cy1; i1 < n1; i1++)
      copy_row_full(i0, i1);
  }

  for (int i0 = cx1; i0 < n0; i0++)
    for (int i1 = 0; i1 < n1; i1++)
      copy_row_full(i0, i1);
}

static inline void paste_boundary_shell(const double* src, double* dst,
                                        int n0, int n1, int n2, int r,
                                        bool real)
{
  if (real)
    paste_boundary_shell_impl<double>(src, dst, n0, n1, n2, r);
  else
    paste_boundary_shell_impl<double_complex>(
        (const double_complex*)src, (double_complex*)dst, n0, n1, n2, r);
}

template <typename T>
static inline void op_box_zero(T* a, const int n[3], const int c[3],
                               const int s[3])
{
  a += (ptrdiff_t)c[2] +
       ((ptrdiff_t)c[1] + (ptrdiff_t)c[0] * n[1]) * n[2];
  for (int i0 = 0; i0 < s[0]; i0++) {
    for (int i1 = 0; i1 < s[1]; i1++) {
      std::fill_n(a, s[2], T{});
      a += n[2];
    }
    a += (ptrdiff_t)n[2] * (n[1] - s[1]);
  }
}

template <typename T>
static inline void op_box_cut(const T* a, const int n[3], const int c[3],
                              T* b, const int m[3])
{
  a += (ptrdiff_t)c[2] +
       ((ptrdiff_t)c[1] + (ptrdiff_t)c[0] * n[1]) * n[2];
  for (int i0 = 0; i0 < m[0]; i0++) {
    for (int i1 = 0; i1 < m[1]; i1++) {
      std::memcpy(b, a, (size_t)m[2] * sizeof(T));
      a += n[2];
      b += m[2];
    }
    a += (ptrdiff_t)n[2] * (n[1] - m[1]);
  }
}

static inline void op_box_cutm(const double_complex* a, const int sizea[3],
                               const int start[3], double_complex* b,
                               const int sizeb[3], double_complex p)
{
  a += (ptrdiff_t)start[2] +
       ((ptrdiff_t)start[1] + (ptrdiff_t)start[0] * sizea[1]) * sizea[2];
  for (int i0 = 0; i0 < sizeb[0]; i0++) {
    for (int i1 = 0; i1 < sizeb[1]; i1++) {
      for (int i2 = 0; i2 < sizeb[2]; i2++)
        b[i2] = p * a[i2];
      a += sizea[2];
      b += sizeb[2];
    }
    a += (ptrdiff_t)sizea[2] * (sizea[1] - sizeb[1]);
  }
}

template <typename T>
static inline void op_box_translate(T* a, const int sizea[3], const int size[3],
                                    const int start1[3], const int start2[3])
{
  const T* GPAW_RESTRICT s = a + (ptrdiff_t)start1[2] +
      ((ptrdiff_t)start1[1] + (ptrdiff_t)start1[0] * sizea[1]) * sizea[2];
  T* GPAW_RESTRICT d = a + (ptrdiff_t)start2[2] +
      ((ptrdiff_t)start2[1] + (ptrdiff_t)start2[0] * sizea[1]) * sizea[2];
  for (int i0 = 0; i0 < size[0]; i0++) {
    for (int i1 = 0; i1 < size[1]; i1++) {
      std::memcpy(d, s, (size_t)size[2] * sizeof(T));
      s += sizea[2];
      d += sizea[2];
    }
    s += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
    d += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
  }
}

static inline void op_box_translatem(double_complex* a, const int sizea[3],
                                     const int size[3], const int start1[3],
                                     const int start2[3], double_complex phase)
{
  const double_complex* GPAW_RESTRICT s = a + (ptrdiff_t)start1[2] +
      ((ptrdiff_t)start1[1] + (ptrdiff_t)start1[0] * sizea[1]) * sizea[2];
  double_complex* GPAW_RESTRICT d = a + (ptrdiff_t)start2[2] +
      ((ptrdiff_t)start2[1] + (ptrdiff_t)start2[0] * sizea[1]) * sizea[2];
  for (int i0 = 0; i0 < size[0]; i0++) {
    for (int i1 = 0; i1 < size[1]; i1++) {
      for (int i2 = 0; i2 < size[2]; i2++)
        d[i2] = phase * s[i2];
      s += sizea[2];
      d += sizea[2];
    }
    s += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
    d += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
  }
}

static void bc_unpack1_nopaste(const boundary_conditions* bc,
                               double* aa2, int i,
                               MPI_Request recvreq[2],
                               MPI_Request sendreq[2],
                               double* rbuff, double* sbuff,
                               const double_complex phases[2],
                               int thd, int nin)
{
  ptrdiff_t ng2 =
      (ptrdiff_t)bc->ndouble * bc->size2[0] * bc->size2[1] * bc->size2[2];
  bool real = (bc->ndouble == 1);

  for (int d = 0; d < 2; d++)
    if (bc->recvproc[i][d] == DO_NOTHING && bc->recvsize[i][d][i] > 0)
      for (int m = 0; m < nin; m++) {
        if (real)
          op_box_zero(aa2 + (ptrdiff_t)m * ng2, bc->size2,
                      bc->recvstart[i][d], bc->recvsize[i][d]);
        else
          op_box_zero((double_complex*)(aa2 + (ptrdiff_t)m * ng2), bc->size2,
                      bc->recvstart[i][d], bc->recvsize[i][d]);
      }

#ifdef PARALLEL
  for (int d = 0; d < 2; d++) {
    int p = bc->recvproc[i][d];
    if (p >= 0) {
      if (bc->rjoin[i]) {
        if (d == 0)
          MPI_Irecv(rbuff,
                    (int)((bc->nrecv[i][0] + bc->nrecv[i][1]) * nin),
                    MPI_DOUBLE, p, 10 * thd + 1000 * i + 100000,
                    bc->comm, &recvreq[0]);
      } else {
        MPI_Irecv(rbuff, (int)(bc->nrecv[i][d] * nin), MPI_DOUBLE, p,
                  d + 10 * thd + 1000 * i, bc->comm, &recvreq[d]);
        rbuff += (ptrdiff_t)bc->nrecv[i][d] * nin;
      }
    }
  }

  double* sbuf = sbuff;
  double* sbuf0 = sbuff;
  for (int d = 0; d < 2; d++) {
    sendreq[d] = 0;
    int p = bc->sendproc[i][d];
    if (p >= 0) {
      const int* start = bc->sendstart[i][d];
      const int* size = bc->sendsize[i][d];

      for (int m = 0; m < nin; m++)
        if (real)
          op_box_cut(aa2 + (ptrdiff_t)m * ng2, bc->size2, start,
                     sbuf + (ptrdiff_t)m * bc->nsend[i][d], size);
        else
          op_box_cutm((const double_complex*)(aa2 + (ptrdiff_t)m * ng2),
                      bc->size2, start,
                      (double_complex*)(sbuf + (ptrdiff_t)m * bc->nsend[i][d]),
                      size, phases[d]);

      if (bc->sjoin[i]) {
        if (d == 1) {
          MPI_Isend(sbuf0,
                    (int)((bc->nsend[i][0] + bc->nsend[i][1]) * nin),
                    MPI_DOUBLE, p, 10 * thd + 1000 * i + 100000,
                    bc->comm, &sendreq[0]);
        }
      } else {
        MPI_Isend(sbuf, (int)(bc->nsend[i][d] * nin), MPI_DOUBLE, p,
                  1 - d + 10 * thd + 1000 * i, bc->comm, &sendreq[d]);
      }
      sbuf += (ptrdiff_t)bc->nsend[i][d] * nin;
    }
  }
#else
  (void)recvreq;
  (void)sendreq;
  (void)rbuff;
  (void)sbuff;
  (void)thd;
#endif

  for (int m = 0; m < nin; m++) {
    for (int d = 0; d < 2; d++)
      if (bc->sendproc[i][d] == COPY_DATA) {
        if (real)
          op_box_translate(aa2 + (ptrdiff_t)m * ng2, bc->size2,
                           bc->sendsize[i][d], bc->sendstart[i][d],
                           bc->recvstart[i][1 - d]);
        else
          op_box_translatem((double_complex*)(aa2 + (ptrdiff_t)m * ng2),
                            bc->size2, bc->sendsize[i][d],
                            bc->sendstart[i][d], bc->recvstart[i][1 - d],
                            phases[d]);
      }
  }
}

static inline void eval_fd_stencil(const bmgsstencil* stencil,
                                   const double* buf_m,
                                   const double* vt,
                                   double* out_m,
                                   bool real)
{
  if (real) {
    if (vt)
      bmgs_fd_vt(stencil, buf_m, vt, out_m);
    else
      bmgs_fd(stencil, buf_m, out_m);
  } else {
    if (vt)
      bmgs_fd_vtz(stencil, (const double_complex*)buf_m, vt,
                  (double_complex*)out_m);
    else
      bmgs_fdz(stencil, (const double_complex*)buf_m,
               (double_complex*)out_m);
  }
}

struct CompactSurfLayout {
  int r = 0;
  int n0 = 0, n1 = 0, n2 = 0;
  int xw1 = 0, yw2 = 0;
  int nd = 1;
  bool cfd = false;
  ptrdiff_t face_elems[3] = {0, 0, 0};
  ptrdiff_t axis_off[3] = {0, 0, 0};
  ptrdiff_t surf_per_band = 0;

  void init(const boundary_conditions* bc, int radius) {
    r = radius;
    n0 = bc->size1[0];
    n1 = bc->size1[1];
    n2 = bc->size1[2];
    nd = bc->ndouble;
    cfd = bc->cfd;
    xw1 = cfd ? n0 : (n0 + 2 * r);
    yw2 = cfd ? n1 : (n1 + 2 * r);
    face_elems[0] = (ptrdiff_t)nd * r * n1 * n2;
    face_elems[1] = (ptrdiff_t)nd * xw1 * r * n2;
    face_elems[2] = (ptrdiff_t)nd * xw1 * yw2 * r;
    axis_off[0] = 0;
    axis_off[1] = 2 * face_elems[0];
    axis_off[2] = 2 * (face_elems[0] + face_elems[1]);
    surf_per_band = 2 * (face_elems[0] + face_elems[1] + face_elems[2]);
  }

  inline void get_face_bases(const boundary_conditions* bc,
                             double* slot_buf, int slot_cap, int nin,
                             double* face_base[3][2]) const {
    for (int i = 0; i < 3; i++) {
      double* ax = slot_buf + axis_off[i] * (ptrdiff_t)slot_cap;
      const ptrdiff_t stride = face_elems[i] * (ptrdiff_t)nin;
      if (bc->rjoin[i]) {
        face_base[i][1] = ax;
        face_base[i][0] = ax + stride;
      } else {
        face_base[i][0] = ax;
        face_base[i][1] = ax + stride;
      }
    }
  }
};

static inline void compact_copy_or_phase(double* GPAW_RESTRICT dst,
                                         const double* GPAW_RESTRICT src,
                                         ptrdiff_t count_pts,
                                         bool real,
                                         const double_complex* phase_ptr)
{
  if (real) {
    std::memcpy(dst, src, (size_t)count_pts * sizeof(double));
  } else {
    const double pr = phase_ptr->real();
    const double pi = phase_ptr->imag();
#ifdef _OPENMP
#pragma omp simd
#endif
    for (ptrdiff_t k = 0; k < count_pts; k++) {
      const double sr = src[2 * k];
      const double si = src[2 * k + 1];
      dst[2 * k] = pr * sr - pi * si;
      dst[2 * k + 1] = pr * si + pi * sr;
    }
  }
}

static void compact_pack_face(const CompactSurfLayout& lay,
                              int axis, int dir,
                              const double* in_m,
                              const double* hx0_m, const double* hx1_m,
                              const double* hy0_m, const double* hy1_m,
                              double* dst,
                              bool real,
                              const double_complex* phase_ptr)
{
  const int r = lay.r;
  const int n0 = lay.n0, n1 = lay.n1, n2 = lay.n2;
  const int nd = lay.nd;
  const ptrdiff_t n2d = (ptrdiff_t)n2 * nd;
  const ptrdiff_t n12d = (ptrdiff_t)n1 * n2d;

  if (axis == 0) {
    const int xs = (dir == 0) ? 0 : (n0 - r);
    const double* src = in_m + (ptrdiff_t)xs * n12d;
    compact_copy_or_phase(dst, src, (ptrdiff_t)r * n1 * n2, real, phase_ptr);
    return;
  }

  if (axis == 1) {
    const int ys = (dir == 0) ? 0 : (n1 - r);
    const ptrdiff_t row_pts = (ptrdiff_t)r * n2;
    const ptrdiff_t row_d = row_pts * nd;
    if (lay.cfd) {
      for (int x = 0; x < n0; x++) {
        const double* src = in_m + ((ptrdiff_t)x * n1 + ys) * n2d;
        compact_copy_or_phase(dst + (ptrdiff_t)x * row_d, src,
                              row_pts, real, phase_ptr);
      }
    } else {
      const int xw = lay.xw1;
      for (int X = 0; X < xw; X++) {
        const double* src;
        if (X < r)
          src = hx0_m + ((ptrdiff_t)X * n1 + ys) * n2d;
        else if (X < n0 + r)
          src = in_m + ((ptrdiff_t)(X - r) * n1 + ys) * n2d;
        else
          src = hx1_m + ((ptrdiff_t)(X - n0 - r) * n1 + ys) * n2d;
        compact_copy_or_phase(dst + (ptrdiff_t)X * row_d, src,
                              row_pts, real, phase_ptr);
      }
    }
    return;
  }

  // axis == 2
  const int zs = (dir == 0) ? 0 : (n2 - r);
  const ptrdiff_t rd = (ptrdiff_t)r * nd;
  if (lay.cfd) {
    for (int x = 0; x < n0; x++) {
      const double* in_x = in_m + (ptrdiff_t)x * n12d + (ptrdiff_t)zs * nd;
      double* dst_x = dst + (ptrdiff_t)x * n1 * rd;
      for (int y = 0; y < n1; y++) {
        compact_copy_or_phase(dst_x + (ptrdiff_t)y * rd,
                              in_x + (ptrdiff_t)y * n2d,
                              r, real, phase_ptr);
      }
    }
  } else {
    const int xw = lay.xw1;
    const int yw = lay.yw2;
    const ptrdiff_t zsd = (ptrdiff_t)zs * nd;
    for (int X = 0; X < xw; X++) {
      double* dst_X = dst + (ptrdiff_t)X * yw * rd;
      const double* hy0_X = hy0_m + (ptrdiff_t)X * r * n2d + zsd;
      const double* hy1_X = hy1_m + (ptrdiff_t)X * r * n2d + zsd;
      const double* mid_X;
      if (X < r)
        mid_X = hx0_m + (ptrdiff_t)X * n12d + zsd;
      else if (X < n0 + r)
        mid_X = in_m + (ptrdiff_t)(X - r) * n12d + zsd;
      else
        mid_X = hx1_m + (ptrdiff_t)(X - n0 - r) * n12d + zsd;
      for (int Y = 0; Y < r; Y++)
        compact_copy_or_phase(dst_X + (ptrdiff_t)Y * rd,
                              hy0_X + (ptrdiff_t)Y * n2d,
                              r, real, phase_ptr);
      for (int y = 0; y < n1; y++)
        compact_copy_or_phase(dst_X + (ptrdiff_t)(y + r) * rd,
                              mid_X + (ptrdiff_t)y * n2d,
                              r, real, phase_ptr);
      for (int Y = 0; Y < r; Y++)
        compact_copy_or_phase(dst_X + (ptrdiff_t)(n1 + r + Y) * rd,
                              hy1_X + (ptrdiff_t)Y * n2d,
                              r, real, phase_ptr);
    }
  }
}

static void compact_axis_start(const boundary_conditions* bc,
                               const CompactSurfLayout& lay,
                               int i,
                               const double* my_in, ptrdiff_t ng,
                               double* face_base[3][2],
                               MPI_Request recvreq[2],
                               MPI_Request sendreq[2],
                               double* sbuff,
                               const double_complex* phases,
                               int thd, int nin)
{
  const bool real = (bc->ndouble == 1);
  const ptrdiff_t fe = lay.face_elems[i];

  for (int d = 0; d < 2; d++) {
    if (bc->recvproc[i][d] == DO_NOTHING) {
      std::memset(face_base[i][d], 0,
                  (size_t)fe * (size_t)nin * sizeof(double));
    }
  }

#ifdef PARALLEL
  for (int d = 0; d < 2; d++) {
    int p = bc->recvproc[i][d];
    if (p >= 0) {
      if (bc->rjoin[i]) {
        if (d == 0)
          MPI_Irecv(face_base[i][1], (int)(2 * fe * nin), MPI_DOUBLE,
                    p, 10 * thd + 1000 * i + 100000, bc->comm, &recvreq[0]);
      } else {
        MPI_Irecv(face_base[i][d], (int)(fe * nin), MPI_DOUBLE,
                  p, d + 10 * thd + 1000 * i, bc->comm, &recvreq[d]);
      }
    }
  }

  double* sbuf = sbuff;
  double* sbuf0 = sbuff;
  for (int d = 0; d < 2; d++) {
    sendreq[d] = 0;
    int p = bc->sendproc[i][d];
    if (p >= 0) {
      for (int m = 0; m < nin; m++) {
        compact_pack_face(
            lay, i, d,
            my_in + (ptrdiff_t)m * ng,
            face_base[0][0] + (ptrdiff_t)m * lay.face_elems[0],
            face_base[0][1] + (ptrdiff_t)m * lay.face_elems[0],
            face_base[1][0] + (ptrdiff_t)m * lay.face_elems[1],
            face_base[1][1] + (ptrdiff_t)m * lay.face_elems[1],
            sbuf + (ptrdiff_t)m * fe,
            real, phases ? (phases + d) : nullptr);
      }
      if (bc->sjoin[i]) {
        if (d == 1) {
          MPI_Isend(sbuf0, (int)(2 * fe * nin), MPI_DOUBLE,
                    p, 10 * thd + 1000 * i + 100000, bc->comm, &sendreq[0]);
        }
      } else {
        MPI_Isend(sbuf, (int)(fe * nin), MPI_DOUBLE,
                  p, 1 - d + 10 * thd + 1000 * i, bc->comm, &sendreq[d]);
      }
      sbuf += fe * (ptrdiff_t)nin;
    }
  }
#else
  (void)recvreq;
  (void)sendreq;
  (void)sbuff;
  (void)thd;
#endif

  for (int d = 0; d < 2; d++) {
    if (bc->sendproc[i][d] == COPY_DATA) {
      double* dst_base = face_base[i][1 - d];
      for (int m = 0; m < nin; m++) {
        compact_pack_face(
            lay, i, d,
            my_in + (ptrdiff_t)m * ng,
            face_base[0][0] + (ptrdiff_t)m * lay.face_elems[0],
            face_base[0][1] + (ptrdiff_t)m * lay.face_elems[0],
            face_base[1][0] + (ptrdiff_t)m * lay.face_elems[1],
            face_base[1][1] + (ptrdiff_t)m * lay.face_elems[1],
            dst_base + (ptrdiff_t)m * fe,
            real, phases ? (phases + d) : nullptr);
      }
    }
  }
}

static inline void compact_axis_wait(const boundary_conditions* bc, int i,
                                     MPI_Request recvreq[2],
                                     MPI_Request sendreq[2])
{
#ifdef PARALLEL
  for (int d = 0; d < 2; d++) {
    if (bc->recvproc[i][d] >= 0) {
      if (bc->rjoin[i]) {
        if (d == 0)
          MPI_Wait(&recvreq[0], MPI_STATUS_IGNORE);
      } else {
        MPI_Wait(&recvreq[d], MPI_STATUS_IGNORE);
      }
    }
  }
  for (int d = 0; d < 2; d++) {
    if (sendreq[d] != 0)
      MPI_Wait(&sendreq[d], MPI_STATUS_IGNORE);
  }
#else
  (void)bc;
  (void)i;
  (void)recvreq;
  (void)sendreq;
#endif
}

template <bool HAS_VT, bool HAS_EPILOGUE, bool HAS_BETA, int ND>
static void eval_fd_boundary_compact_impl(const StencilSplitPlan& plan,
                                          const CompactSurfLayout& lay,
                                          const double* in_m,
                                          const double* hx0, const double* hx1,
                                          const double* hy0, const double* hy1,
                                          const double* hz0, const double* hz1,
                                          const double* vt,
                                          const double* rhs_m,
                                          double* out_m,
                                          double alpha, double beta)
{
  const int r = lay.r;
  const int n0 = lay.n0, n1 = lay.n1, n2 = lay.n2;
  const int yw2 = lay.yw2;
  const bool cfd = lay.cfd;
  const ptrdiff_t n2d = (ptrdiff_t)n2 * ND;
  const ptrdiff_t n12d = (ptrdiff_t)n1 * n2d;
  const ptrdiff_t rd = (ptrdiff_t)r * ND;

  auto mid_row = [&](int x, int y) -> const double* {
    if (y < 0) {
      const int rx = cfd ? x : (x + r);
      return hy0 + ((ptrdiff_t)rx * r + (y + r)) * n2d;
    }
    if (y >= n1) {
      const int rx = cfd ? x : (x + r);
      return hy1 + ((ptrdiff_t)rx * r + (y - n1)) * n2d;
    }
    if (x < 0)
      return hx0 + ((ptrdiff_t)(x + r) * n1 + y) * n2d;
    if (x >= n0)
      return hx1 + ((ptrdiff_t)(x - n0) * n1 + y) * n2d;
    return in_m + (ptrdiff_t)x * n12d + (ptrdiff_t)y * n2d;
  };

  auto z_halo = [&](int x, int y, int side) -> const double* {
    const double* hz = side ? hz1 : hz0;
    const int rx = cfd ? x : (x + r);
    const int ry = cfd ? y : (y + r);
    return hz + ((ptrdiff_t)rx * yw2 + ry) * rd;
  };

  auto write_val = [&](double* dst_row, const double* vt_row,
                       const double* rhs_row, const double* ac_row,
                       ptrdiff_t k, double val) {
    if constexpr (HAS_EPILOGUE) {
      if constexpr (HAS_BETA)
        dst_row[k] = alpha * (val - rhs_row[k]) + beta * ac_row[k];
      else
        dst_row[k] = alpha * (val - rhs_row[k]);
    } else if constexpr (HAS_VT) {
      const ptrdiff_t iz = (ND == 1) ? k : (k >> 1);
      dst_row[k] = val + vt_row[iz] * ac_row[k];
    } else {
      dst_row[k] = val;
    }
  };

  auto eval_z_interior = [&](int x, int y) {
    const ptrdiff_t off_xy = (ptrdiff_t)x * n1 + y;
    const double* ac = in_m + off_xy * n2d;
    const double* vt_row = HAS_VT ? (vt + off_xy * n2) : nullptr;
    const double* rhs_row = HAS_EPILOGUE ? (rhs_m + off_xy * n2d) : nullptr;
    double* dst_row = out_m + off_xy * n2d;
    const ptrdiff_t k_beg = (ptrdiff_t)r * ND;
    const ptrdiff_t k_end = (ptrdiff_t)(n2 - r) * ND;

    if (plan.is_ortho3) {
      const double c0 = plan.c0;
      const double cx1 = plan.cx1, cx2 = plan.cx2, cx3 = plan.cx3;
      const double cy1 = plan.cy1, cy2 = plan.cy2, cy3 = plan.cy3;
      const double cz1 = plan.cz1, cz2 = plan.cz2, cz3 = plan.cz3;
      const double* pxm1 = mid_row(x - 1, y);
      const double* pxp1 = mid_row(x + 1, y);
      const double* pxm2 = mid_row(x - 2, y);
      const double* pxp2 = mid_row(x + 2, y);
      const double* pxm3 = mid_row(x - 3, y);
      const double* pxp3 = mid_row(x + 3, y);
      const double* pym1 = mid_row(x, y - 1);
      const double* pyp1 = mid_row(x, y + 1);
      const double* pym2 = mid_row(x, y - 2);
      const double* pyp2 = mid_row(x, y + 2);
      const double* pym3 = mid_row(x, y - 3);
      const double* pyp3 = mid_row(x, y + 3);
#ifdef _OPENMP
#pragma omp simd
#endif
      for (ptrdiff_t k = k_beg; k < k_end; k++) {
        const double val =
            c0 * ac[k]
            + cz1 * (ac[k - ND] + ac[k + ND])
            + cz2 * (ac[k - 2 * ND] + ac[k + 2 * ND])
            + cz3 * (ac[k - 3 * ND] + ac[k + 3 * ND])
            + cy1 * (pym1[k] + pyp1[k])
            + cy2 * (pym2[k] + pyp2[k])
            + cy3 * (pym3[k] + pyp3[k])
            + cx1 * (pxm1[k] + pxp1[k])
            + cx2 * (pxm2[k] + pxp2[k])
            + cx3 * (pxm3[k] + pxp3[k]);
        write_val(dst_row, vt_row, rhs_row, ac, k, val);
      }
      return;
    }

    if (plan.is_ortho1) {
      const double c0 = plan.c0;
      const double cx1 = plan.cx1, cy1 = plan.cy1, cz1 = plan.cz1;
      const double* pxm1 = mid_row(x - 1, y);
      const double* pxp1 = mid_row(x + 1, y);
      const double* pym1 = mid_row(x, y - 1);
      const double* pyp1 = mid_row(x, y + 1);
#ifdef _OPENMP
#pragma omp simd
#endif
      for (ptrdiff_t k = k_beg; k < k_end; k++) {
        const double val =
            c0 * ac[k]
            + cz1 * (ac[k - ND] + ac[k + ND])
            + cy1 * (pym1[k] + pyp1[k])
            + cx1 * (pxm1[k] + pxp1[k]);
        write_val(dst_row, vt_row, rhs_row, ac, k, val);
      }
      return;
    }

    const int npairs = plan.npairs;
    const int nsingles = plan.nsingles;
    const double* pp[OP_MAX_STENCIL];
    const double* pm[OP_MAX_STENCIL];
    for (int p = 0; p < npairs; p++) {
      pp[p] = mid_row(x + plan.pair_dx[p], y + plan.pair_dy[p])
              + (ptrdiff_t)plan.pair_dz[p] * ND;
      pm[p] = mid_row(x - plan.pair_dx[p], y - plan.pair_dy[p])
              - (ptrdiff_t)plan.pair_dz[p] * ND;
    }
    const double* sp[OP_MAX_STENCIL];
    for (int q = 0; q < nsingles; q++) {
      sp[q] = mid_row(x + plan.single_dx[q], y + plan.single_dy[q])
              + (ptrdiff_t)plan.single_dz[q] * ND;
    }
    const double c0 = plan.c0;
    constexpr ptrdiff_t B2_D = (ND == 2) ? 128 : 64;
    for (ptrdiff_t kb = k_beg; kb < k_end; kb += B2_D) {
      const ptrdiff_t len = std::min(B2_D, k_end - kb);
      double acc[B2_D];
      const double* acb = ac + kb;
#ifdef _OPENMP
#pragma omp simd
#endif
      for (ptrdiff_t j = 0; j < len; j++)
        acc[j] = c0 * acb[j];
      for (int p = 0; p < npairs; p++) {
        const double wp = plan.pair_w[p];
        const double* ap = pp[p] + kb;
        const double* am = pm[p] + kb;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (ptrdiff_t j = 0; j < len; j++)
          acc[j] += wp * (ap[j] + am[j]);
      }
      for (int q = 0; q < nsingles; q++) {
        const double wq = plan.single_w[q];
        const double* aq = sp[q] + kb;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (ptrdiff_t j = 0; j < len; j++)
          acc[j] += wq * aq[j];
      }
      for (ptrdiff_t j = 0; j < len; j++)
        write_val(dst_row, vt_row, rhs_row, ac, kb + j, acc[j]);
    }
  };

  auto eval_z_edge = [&](int x, int y, int side) {
    const ptrdiff_t off_xy = (ptrdiff_t)x * n1 + y;
    const double* ac = in_m + off_xy * n2d;
    const double* vt_row = HAS_VT ? (vt + off_xy * n2) : nullptr;
    const double* rhs_row = HAS_EPILOGUE ? (rhs_m + off_xy * n2d) : nullptr;
    double* dst_row = out_m + off_xy * n2d;
    const int zbeg = side ? (n2 - r) : 0;
    const int zend = side ? n2 : r;

    if (plan.is_axis_only) {
      // Stack-resident 3*r padded z-line for branchless z-neighbors (r <= 6).
      double zline[3 * 6 * ND];
      const double* hzc = z_halo(x, y, side);
      if (side == 0) {
        std::memcpy(zline, hzc, (size_t)rd * sizeof(double));
        std::memcpy(zline + rd, ac, (size_t)(2 * rd) * sizeof(double));
      } else {
        std::memcpy(zline, ac + (ptrdiff_t)(n2 - 2 * r) * ND,
                    (size_t)(2 * rd) * sizeof(double));
        std::memcpy(zline + 2 * rd, hzc, (size_t)rd * sizeof(double));
      }
      // z in [zbeg, zend) maps to zline[(z - zbeg + r) * ND]:
      const double* zc = zline + rd;

      if (plan.is_ortho3) {
        const double c0 = plan.c0;
        const double cx1 = plan.cx1, cx2 = plan.cx2, cx3 = plan.cx3;
        const double cy1 = plan.cy1, cy2 = plan.cy2, cy3 = plan.cy3;
        const double cz1 = plan.cz1, cz2 = plan.cz2, cz3 = plan.cz3;
        const double* pxm1 = mid_row(x - 1, y);
        const double* pxp1 = mid_row(x + 1, y);
        const double* pxm2 = mid_row(x - 2, y);
        const double* pxp2 = mid_row(x + 2, y);
        const double* pxm3 = mid_row(x - 3, y);
        const double* pxp3 = mid_row(x + 3, y);
        const double* pym1 = mid_row(x, y - 1);
        const double* pyp1 = mid_row(x, y + 1);
        const double* pym2 = mid_row(x, y - 2);
        const double* pyp2 = mid_row(x, y + 2);
        const double* pym3 = mid_row(x, y - 3);
        const double* pyp3 = mid_row(x, y + 3);
        const ptrdiff_t k0 = (ptrdiff_t)zbeg * ND;
        for (ptrdiff_t j = 0; j < rd; j++) {
          const ptrdiff_t k = k0 + j;
          const double val =
              c0 * zc[j]
              + cz1 * (zc[j - ND] + zc[j + ND])
              + cz2 * (zc[j - 2 * ND] + zc[j + 2 * ND])
              + cz3 * (zc[j - 3 * ND] + zc[j + 3 * ND])
              + cy1 * (pym1[k] + pyp1[k])
              + cy2 * (pym2[k] + pyp2[k])
              + cy3 * (pym3[k] + pyp3[k])
              + cx1 * (pxm1[k] + pxp1[k])
              + cx2 * (pxm2[k] + pxp2[k])
              + cx3 * (pxm3[k] + pxp3[k]);
          write_val(dst_row, vt_row, rhs_row, ac, k, val);
        }
        return;
      }

      if (plan.is_ortho1) {
        const double c0 = plan.c0;
        const double cx1 = plan.cx1, cy1 = plan.cy1, cz1 = plan.cz1;
        const double* pxm1 = mid_row(x - 1, y);
        const double* pxp1 = mid_row(x + 1, y);
        const double* pym1 = mid_row(x, y - 1);
        const double* pyp1 = mid_row(x, y + 1);
        const ptrdiff_t k0 = (ptrdiff_t)zbeg * ND;
        for (ptrdiff_t j = 0; j < rd; j++) {
          const ptrdiff_t k = k0 + j;
          const double val =
              c0 * zc[j]
              + cz1 * (zc[j - ND] + zc[j + ND])
              + cy1 * (pym1[k] + pyp1[k])
              + cx1 * (pxm1[k] + pxp1[k]);
          write_val(dst_row, vt_row, rhs_row, ac, k, val);
        }
        return;
      }

      const ptrdiff_t k0 = (ptrdiff_t)zbeg * ND;
      for (ptrdiff_t j = 0; j < rd; j++) {
        const ptrdiff_t k = k0 + j;
        double val = plan.c0 * zc[j];
        for (int p = 0; p < plan.npairs; p++) {
          if (plan.pair_dz[p] != 0) {
            const ptrdiff_t dzd = (ptrdiff_t)plan.pair_dz[p] * ND;
            val += plan.pair_w[p] * (zc[j + dzd] + zc[j - dzd]);
          } else {
            const double* ap = mid_row(x + plan.pair_dx[p],
                                       y + plan.pair_dy[p]);
            const double* am = mid_row(x - plan.pair_dx[p],
                                       y - plan.pair_dy[p]);
            val += plan.pair_w[p] * (ap[k] + am[k]);
          }
        }
        for (int q = 0; q < plan.nsingles; q++) {
          if (plan.single_dz[q] != 0) {
            const ptrdiff_t dzd = (ptrdiff_t)plan.single_dz[q] * ND;
            val += plan.single_w[q] * zc[j + dzd];
          } else {
            const double* aq = mid_row(x + plan.single_dx[q],
                                       y + plan.single_dy[q]);
            val += plan.single_w[q] * aq[k];
          }
        }
        write_val(dst_row, vt_row, rhs_row, ac, k, val);
      }
      return;
    }

    // General non-orthogonal diagonal/cross stencil on thin Z-edge strip:
    auto fetch_ptr = [&](int nx, int ny, int nz) -> const double* {
      if (nz < 0)
        return z_halo(nx, ny, 0) + (ptrdiff_t)(nz + r) * ND;
      if (nz >= n2)
        return z_halo(nx, ny, 1) + (ptrdiff_t)(nz - n2) * ND;
      return mid_row(nx, ny) + (ptrdiff_t)nz * ND;
    };
    for (int z = zbeg; z < zend; z++) {
      const ptrdiff_t kz = (ptrdiff_t)z * ND;
      double val[ND];
      for (int c = 0; c < ND; c++)
        val[c] = plan.c0 * ac[kz + c];
      for (int p = 0; p < plan.npairs; p++) {
        const double wp = plan.pair_w[p];
        const double* ap = fetch_ptr(x + plan.pair_dx[p],
                                     y + plan.pair_dy[p],
                                     z + plan.pair_dz[p]);
        const double* am = fetch_ptr(x - plan.pair_dx[p],
                                     y - plan.pair_dy[p],
                                     z - plan.pair_dz[p]);
        for (int c = 0; c < ND; c++)
          val[c] += wp * (ap[c] + am[c]);
      }
      for (int q = 0; q < plan.nsingles; q++) {
        const double wq = plan.single_w[q];
        const double* aq = fetch_ptr(x + plan.single_dx[q],
                                     y + plan.single_dy[q],
                                     z + plan.single_dz[q]);
        for (int c = 0; c < ND; c++)
          val[c] += wq * aq[c];
      }
      for (int c = 0; c < ND; c++)
        write_val(dst_row, vt_row, rhs_row, ac, kz + c, val[c]);
    }
  };

  // X-lo and X-hi slabs:
  for (int x = 0; x < r; x++) {
    for (int y = 0; y < n1; y++) {
      eval_z_edge(x, y, 0);
      eval_z_interior(x, y);
      eval_z_edge(x, y, 1);
    }
  }
  for (int x = n0 - r; x < n0; x++) {
    for (int y = 0; y < n1; y++) {
      eval_z_edge(x, y, 0);
      eval_z_interior(x, y);
      eval_z_edge(x, y, 1);
    }
  }
  // Y-lo, Y-hi, Z-lo, Z-hi slabs for interior x in [r, n0 - r):
  for (int x = r; x < n0 - r; x++) {
    for (int y = 0; y < r; y++) {
      eval_z_edge(x, y, 0);
      eval_z_interior(x, y);
      eval_z_edge(x, y, 1);
    }
    for (int y = r; y < n1 - r; y++) {
      eval_z_edge(x, y, 0);
      eval_z_edge(x, y, 1);
    }
    for (int y = n1 - r; y < n1; y++) {
      eval_z_edge(x, y, 0);
      eval_z_interior(x, y);
      eval_z_edge(x, y, 1);
    }
  }
}

static void eval_fd_boundary_compact_batch(const StencilSplitPlan& plan,
                                           const CompactSurfLayout& lay,
                                           const double* my_in, ptrdiff_t ng,
                                           double* face_base[3][2],
                                           const double* vt,
                                           double* my_out,
                                           int nin, bool real)
{
  for (int m = 0; m < nin; m++) {
    const double* in_m = my_in + (ptrdiff_t)m * ng;
    double* out_m = my_out + (ptrdiff_t)m * ng;
    const double* hx0 = face_base[0][0] + (ptrdiff_t)m * lay.face_elems[0];
    const double* hx1 = face_base[0][1] + (ptrdiff_t)m * lay.face_elems[0];
    const double* hy0 = face_base[1][0] + (ptrdiff_t)m * lay.face_elems[1];
    const double* hy1 = face_base[1][1] + (ptrdiff_t)m * lay.face_elems[1];
    const double* hz0 = face_base[2][0] + (ptrdiff_t)m * lay.face_elems[2];
    const double* hz1 = face_base[2][1] + (ptrdiff_t)m * lay.face_elems[2];
    if (real) {
      if (vt)
        eval_fd_boundary_compact_impl<true, false, false, 1>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            vt, nullptr, out_m, 0.0, 0.0);
      else
        eval_fd_boundary_compact_impl<false, false, false, 1>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            nullptr, nullptr, out_m, 0.0, 0.0);
    } else {
      if (vt)
        eval_fd_boundary_compact_impl<true, false, false, 2>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            vt, nullptr, out_m, 0.0, 0.0);
      else
        eval_fd_boundary_compact_impl<false, false, false, 2>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            nullptr, nullptr, out_m, 0.0, 0.0);
    }
  }
}

static void eval_fd_boundary_compact_epilogue_batch(
    const StencilSplitPlan& plan,
    const CompactSurfLayout& lay,
    const double* my_in, ptrdiff_t ng,
    double* face_base[3][2],
    const double* my_rhs,
    double* my_out,
    int nin, double alpha, double beta, bool real)
{
  const bool has_beta = (beta != 0.0);
  for (int m = 0; m < nin; m++) {
    const double* in_m = my_in + (ptrdiff_t)m * ng;
    const double* rhs_m = my_rhs + (ptrdiff_t)m * ng;
    double* out_m = my_out + (ptrdiff_t)m * ng;
    const double* hx0 = face_base[0][0] + (ptrdiff_t)m * lay.face_elems[0];
    const double* hx1 = face_base[0][1] + (ptrdiff_t)m * lay.face_elems[0];
    const double* hy0 = face_base[1][0] + (ptrdiff_t)m * lay.face_elems[1];
    const double* hy1 = face_base[1][1] + (ptrdiff_t)m * lay.face_elems[1];
    const double* hz0 = face_base[2][0] + (ptrdiff_t)m * lay.face_elems[2];
    const double* hz1 = face_base[2][1] + (ptrdiff_t)m * lay.face_elems[2];
    if (real) {
      if (has_beta)
        eval_fd_boundary_compact_impl<false, true, true, 1>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            nullptr, rhs_m, out_m, alpha, beta);
      else
        eval_fd_boundary_compact_impl<false, true, false, 1>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            nullptr, rhs_m, out_m, alpha, 0.0);
    } else {
      if (has_beta)
        eval_fd_boundary_compact_impl<false, true, true, 2>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            nullptr, rhs_m, out_m, alpha, beta);
      else
        eval_fd_boundary_compact_impl<false, true, false, 2>(
            plan, lay, in_m, hx0, hx1, hy0, hy1, hz0, hz1,
            nullptr, rhs_m, out_m, alpha, 0.0);
    }
  }
}

static void Operator_dealloc(OperatorObject *self)
{

#ifdef GPAW_GPU
  if (self->use_gpu) {
    operator_dealloc_gpu(0);
    bc_dealloc_gpu(0);
  }
#endif
  bc_free(self->bc);
  PyObject_DEL(self);
}


static PyObject * Operator_relax(OperatorObject *self,
                                 PyObject *args)
{
  int relax_method;
  PyArrayObject* func;
  PyArrayObject* source;
  int nrelax;
  double w = 1.0;
  if (!PyArg_ParseTuple(args, "iOOi|d", &relax_method, &func, &source,
                        &nrelax, &w))
    return NULL;

  boundary_conditions* bc = self->bc;

  double* fun = DOUBLEP(func);
  const double* src = DOUBLEP(source);
  const double_complex* ph;

  const int* size2 = bc->size2;
  size_t ng2 = (size_t)size2[0] * size2[1] * size2[2] * bc->ndouble;
  double* buf = NULL;
  double* sendbuf = NULL;
  double* recvbuf = NULL;
  bc_get_buffers(bc, 0, (size_t)bc->maxsend, (size_t)bc->maxrecv, ng2, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  ph = 0;

  for (int n = 0; n < nrelax; n++ )
    {
      for (int i = 0; i < 3; i++)
        {
          bc_unpack1(bc, fun, buf, i,
               self->recvreq, self->sendreq,
               recvbuf, sendbuf, ph + 2 * i, 0, 1);
          bc_unpack2(bc, buf, i,
               self->recvreq, self->sendreq, recvbuf, 1);
        }
      bmgs_relax(relax_method, &self->stencil, buf, fun, src, w);
    }
  Py_RETURN_NONE;
}


// The actual computation routine for simple finite difference operation
// Separating this routine helps using the same code in
// C-preconditioner
static void apply_worker_impl(OperatorObject *self, int chunksize, int start,
                              int end, int thread_id, int nthreads,
                              const double* in, double* out,
                              bool real, const double_complex* ph,
                              const double* vt)
{
  (void)nthreads;
  if (start >= end)
    return;
  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * size2[0] * size2[1] * size2[2];

  const bool no_alias =
      (out + (ptrdiff_t)end * ng <= in + (ptrdiff_t)start * ng ||
       in + (ptrdiff_t)end * ng <= out + (ptrdiff_t)start * ng);
  const StencilSplitPlan plan =
      build_stencil_split_plan(&self->stencil, bc, no_alias, real);

  MPI_Request recvreq[6];
  MPI_Request sendreq[6];
  const size_t comm_mult = (plan.can_split && bc->cfd) ? 3 : 1;

  if (plan.can_compact) {
    CompactSurfLayout lay;
    lay.init(bc, plan.r);
    const int alloc_chunk = chunksize;
    double* sendbuf = NULL;
    double* surf_buf = NULL;
    bc_get_buffers(bc, thread_id,
                   (size_t)bc->maxsend * alloc_chunk * comm_mult,
                   0,
                   (size_t)lay.surf_per_band * alloc_chunk, 0,
                   &sendbuf, NULL, &surf_buf, NULL);
    const ptrdiff_t cs_send = bc->maxsend * (ptrdiff_t)alloc_chunk;

    for (int n = start; n < end; n += chunksize) {
      if (n + chunksize >= end && chunksize > 1)
        chunksize = end - n;
      const double* my_in = in + (ptrdiff_t)n * ng;
      double* my_out = out + (ptrdiff_t)n * ng;
      double* face_base[3][2];
      lay.get_face_bases(bc, surf_buf, alloc_chunk, chunksize, face_base);

      if (bc->cfd) {
        for (int i = 0; i < 3; i++)
          compact_axis_start(bc, lay, i, my_in, ng, face_base,
                             recvreq + 2 * i, sendreq + 2 * i,
                             sendbuf + (ptrdiff_t)i * cs_send,
                             ph ? (ph + 2 * i) : NULL, thread_id, chunksize);
        eval_fd_interior_batch(plan, my_in, ng, vt, my_out, chunksize, real);
        for (int i = 0; i < 3; i++)
          compact_axis_wait(bc, i, recvreq + 2 * i, sendreq + 2 * i);
      } else {
        compact_axis_start(bc, lay, 0, my_in, ng, face_base,
                           recvreq, sendreq, sendbuf,
                           ph ? ph : NULL, thread_id, chunksize);
        eval_fd_interior_batch(plan, my_in, ng, vt, my_out, chunksize, real);
        compact_axis_wait(bc, 0, recvreq, sendreq);
        for (int i = 1; i < 3; i++) {
          compact_axis_start(bc, lay, i, my_in, ng, face_base,
                             recvreq, sendreq, sendbuf,
                             ph ? (ph + 2 * i) : NULL, thread_id, chunksize);
          compact_axis_wait(bc, i, recvreq, sendreq);
        }
      }
      eval_fd_boundary_compact_batch(
          plan, lay, my_in, ng, face_base, vt, my_out, chunksize, real);
    }
    return;
  }

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize * comm_mult,
                 (size_t)bc->maxrecv * chunksize * comm_mult,
                 (size_t)ng2 * chunksize, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  const double* my_in;
  double* my_out;

  for (int n = start; n < end; n += chunksize)
    {
      if (n + chunksize >= end && chunksize > 1)
        chunksize = end - n;
      my_in = in + (ptrdiff_t)n * ng;
      my_out = out + (ptrdiff_t)n * ng;
      if (!plan.can_split) {
        for (int i = 0; i < 3; i++)
          {
            bc_unpack1(bc, my_in, buf, i,
                       recvreq, sendreq,
                       recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                       thread_id, chunksize);
            bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
          }
        if (plan.has_fast) {
          eval_fd_subbox_batch<true>(
              plan, buf, ng2, vt, my_out, ng, chunksize, real,
              0, plan.n[0], 0, plan.n[1], 0, plan.n[2]);
        } else {
          for (int m = 0; m < chunksize; m++)
            eval_fd_stencil(&self->stencil, buf + (ptrdiff_t)m * ng2, vt,
                            my_out + (ptrdiff_t)m * ng, real);
        }
        continue;
      }

      for (int m = 0; m < chunksize; m++)
        paste_boundary_shell(my_in + (ptrdiff_t)m * ng,
                             buf + (ptrdiff_t)m * ng2,
                             size1[0], size1[1], size1[2], plan.r, real);

      if (bc->cfd) {
        const ptrdiff_t cs_send = bc->maxsend * (ptrdiff_t)chunksize;
        const ptrdiff_t cs_recv = bc->maxrecv * (ptrdiff_t)chunksize;
        for (int i = 0; i < 3; i++)
          bc_unpack1_nopaste(bc, buf, i, recvreq + 2 * i, sendreq + 2 * i,
                             recvbuf + (ptrdiff_t)i * cs_recv,
                             sendbuf + (ptrdiff_t)i * cs_send,
                             ph ? (ph + 2 * i) : NULL, thread_id, chunksize);
        eval_fd_interior_batch(plan, my_in, ng, vt, my_out, chunksize, real);
        for (int i = 0; i < 3; i++)
          bc_unpack2(bc, buf, i, recvreq + 2 * i, sendreq + 2 * i,
                     recvbuf + (ptrdiff_t)i * cs_recv, chunksize);
      } else {
        bc_unpack1_nopaste(bc, buf, 0, recvreq, sendreq,
                           recvbuf, sendbuf, ph ? ph : NULL,
                           thread_id, chunksize);
        eval_fd_interior_batch(plan, my_in, ng, vt, my_out, chunksize, real);
        bc_unpack2(bc, buf, 0, recvreq, sendreq, recvbuf, chunksize);
        for (int i = 1; i < 3; i++) {
          bc_unpack1_nopaste(bc, buf, i, recvreq, sendreq,
                             recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                             thread_id, chunksize);
          bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
        }
      }
      eval_fd_boundary_batch(plan, buf, ng2, vt, my_out, ng, chunksize, real);
    }
}

void apply_worker(OperatorObject *self, int chunksize, int start,
                  int end, int thread_id, int nthreads,
                  const double* in, double* out,
                  bool real, const double_complex* ph)
{
  apply_worker_impl(self, chunksize, start, end, thread_id, nthreads,
                    in, out, real, ph, NULL);
}

void apply_worker_epilogue(OperatorObject *self, int chunksize, int start,
                           int end, int thread_id, int nthreads,
                           const double* in, const double* rhs, double* out,
                           double alpha, double beta,
                           bool real, const double_complex* ph)
{
  (void)nthreads;
  if (start >= end)
    return;
  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * size2[0] * size2[1] * size2[2];

  const bool no_alias =
      (out + (ptrdiff_t)end * ng <= in + (ptrdiff_t)start * ng ||
       in + (ptrdiff_t)end * ng <= out + (ptrdiff_t)start * ng) &&
      (out + (ptrdiff_t)end * ng <= rhs + (ptrdiff_t)start * ng ||
       rhs + (ptrdiff_t)end * ng <= out + (ptrdiff_t)start * ng);
  const StencilSplitPlan plan =
      build_stencil_split_plan(&self->stencil, bc, no_alias, real);

  MPI_Request recvreq[6];
  MPI_Request sendreq[6];
  const size_t comm_mult = (plan.can_split && bc->cfd) ? 3 : 1;

  if (plan.can_compact) {
    CompactSurfLayout lay;
    lay.init(bc, plan.r);
    const int alloc_chunk = chunksize;
    double* sendbuf = NULL;
    double* surf_buf = NULL;
    bc_get_buffers(bc, thread_id,
                   (size_t)bc->maxsend * alloc_chunk * comm_mult,
                   0,
                   (size_t)lay.surf_per_band * alloc_chunk, 0,
                   &sendbuf, NULL, &surf_buf, NULL);
    const ptrdiff_t cs_send = bc->maxsend * (ptrdiff_t)alloc_chunk;

    for (int n = start; n < end; n += chunksize) {
      if (n + chunksize >= end && chunksize > 1)
        chunksize = end - n;
      const double* my_in = in + (ptrdiff_t)n * ng;
      const double* my_rhs = rhs + (ptrdiff_t)n * ng;
      double* my_out = out + (ptrdiff_t)n * ng;
      double* face_base[3][2];
      lay.get_face_bases(bc, surf_buf, alloc_chunk, chunksize, face_base);

      if (bc->cfd) {
        for (int i = 0; i < 3; i++)
          compact_axis_start(bc, lay, i, my_in, ng, face_base,
                             recvreq + 2 * i, sendreq + 2 * i,
                             sendbuf + (ptrdiff_t)i * cs_send,
                             ph ? (ph + 2 * i) : NULL, thread_id, chunksize);
        eval_fd_interior_epilogue_batch(plan, my_in, ng, my_rhs, my_out,
                                        chunksize, alpha, beta, real);
        for (int i = 0; i < 3; i++)
          compact_axis_wait(bc, i, recvreq + 2 * i, sendreq + 2 * i);
      } else {
        compact_axis_start(bc, lay, 0, my_in, ng, face_base,
                           recvreq, sendreq, sendbuf,
                           ph ? ph : NULL, thread_id, chunksize);
        eval_fd_interior_epilogue_batch(plan, my_in, ng, my_rhs, my_out,
                                        chunksize, alpha, beta, real);
        compact_axis_wait(bc, 0, recvreq, sendreq);
        for (int i = 1; i < 3; i++) {
          compact_axis_start(bc, lay, i, my_in, ng, face_base,
                             recvreq, sendreq, sendbuf,
                             ph ? (ph + 2 * i) : NULL, thread_id, chunksize);
          compact_axis_wait(bc, i, recvreq, sendreq);
        }
      }
      eval_fd_boundary_compact_epilogue_batch(
          plan, lay, my_in, ng, face_base, my_rhs, my_out,
          chunksize, alpha, beta, real);
    }
    return;
  }

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize * comm_mult,
                 (size_t)bc->maxrecv * chunksize * comm_mult,
                 (size_t)ng2 * chunksize, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  for (int n = start; n < end; n += chunksize) {
    if (n + chunksize >= end && chunksize > 1)
      chunksize = end - n;
    const double* my_in = in + (ptrdiff_t)n * ng;
    const double* my_rhs = rhs + (ptrdiff_t)n * ng;
    double* my_out = out + (ptrdiff_t)n * ng;
    if (!plan.can_split) {
      for (int i = 0; i < 3; i++) {
        bc_unpack1(bc, my_in, buf, i,
                   recvreq, sendreq,
                   recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                   thread_id, chunksize);
        bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
      }
      if (plan.has_fast && no_alias) {
        eval_fd_subbox_epilogue_batch<true>(
            plan, buf, ng2, my_rhs, my_out, ng, chunksize,
            alpha, beta, real, 0, plan.n[0], 0, plan.n[1], 0, plan.n[2]);
      } else {
        for (int m = 0; m < chunksize; m++)
          eval_fd_stencil_epilogue(&self->stencil, buf + (ptrdiff_t)m * ng2,
                                   my_rhs + (ptrdiff_t)m * ng,
                                   my_out + (ptrdiff_t)m * ng,
                                   alpha, beta, real);
      }
      continue;
    }

    for (int m = 0; m < chunksize; m++)
      paste_boundary_shell(my_in + (ptrdiff_t)m * ng,
                           buf + (ptrdiff_t)m * ng2,
                           size1[0], size1[1], size1[2], plan.r, real);

    if (bc->cfd) {
      const ptrdiff_t cs_send = bc->maxsend * (ptrdiff_t)chunksize;
      const ptrdiff_t cs_recv = bc->maxrecv * (ptrdiff_t)chunksize;
      for (int i = 0; i < 3; i++)
        bc_unpack1_nopaste(bc, buf, i, recvreq + 2 * i, sendreq + 2 * i,
                           recvbuf + (ptrdiff_t)i * cs_recv,
                           sendbuf + (ptrdiff_t)i * cs_send,
                           ph ? (ph + 2 * i) : NULL, thread_id, chunksize);
      eval_fd_interior_epilogue_batch(plan, my_in, ng, my_rhs, my_out,
                                      chunksize, alpha, beta, real);
      for (int i = 0; i < 3; i++)
        bc_unpack2(bc, buf, i, recvreq + 2 * i, sendreq + 2 * i,
                   recvbuf + (ptrdiff_t)i * cs_recv, chunksize);
    } else {
      bc_unpack1_nopaste(bc, buf, 0, recvreq, sendreq,
                         recvbuf, sendbuf, ph ? ph : NULL,
                         thread_id, chunksize);
      eval_fd_interior_epilogue_batch(plan, my_in, ng, my_rhs, my_out,
                                      chunksize, alpha, beta, real);
      bc_unpack2(bc, buf, 0, recvreq, sendreq, recvbuf, chunksize);
      for (int i = 1; i < 3; i++) {
        bc_unpack1_nopaste(bc, buf, i, recvreq, sendreq,
                           recvbuf, sendbuf, ph ? (ph + 2 * i) : NULL,
                           thread_id, chunksize);
        bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
      }
    }
    eval_fd_boundary_epilogue_batch(plan, buf, ng2, my_rhs, my_out, ng,
                                    chunksize, alpha, beta, real);
  }
}

// Double buffering async worker for central difference stencils
// based on original code by Mads R. B. Kristensen - madsbk@diku.dk
static void apply_worker_cfd_impl(OperatorObject *self, int chunksize, int chunkinc,
                                  int start, int end, int thread_id, int nthreads,
                                  const double* in, double* out,
                                  bool real, const double_complex* ph,
                                  const double* vt)
{
  (void)nthreads;
  if (start >= end)
    return;
  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * size2[0] * size2[1] * size2[2];

  const bool no_alias =
      (out + (ptrdiff_t)end * ng <= in + (ptrdiff_t)start * ng ||
       in + (ptrdiff_t)end * ng <= out + (ptrdiff_t)start * ng);
  const StencilSplitPlan plan =
      build_stencil_split_plan(&self->stencil, bc, no_alias, real);

  MPI_Request recvreq[2 * GPAW_ASYNC3 * GPAW_ASYNC2];
  MPI_Request sendreq[2 * GPAW_ASYNC3 * GPAW_ASYNC2];

  if ((end - start) < chunksize)
    chunksize = end - start;

  if (plan.can_compact && bc->cfd) {
    CompactSurfLayout lay;
    lay.init(bc, plan.r);
    double* sendbuf = NULL;
    double* surf_buf = NULL;
    bc_get_buffers(bc, thread_id,
                   (size_t)bc->maxsend * chunksize * GPAW_ASYNC3 * GPAW_ASYNC2,
                   0,
                   (size_t)lay.surf_per_band * chunksize * GPAW_ASYNC2, 0,
                   &sendbuf, NULL, &surf_buf, NULL);

    int chunk = chunkinc;
    if (chunk > chunksize)
      chunk = chunksize;

    const ptrdiff_t cs_surf = lay.surf_per_band * (ptrdiff_t)chunksize;
    const ptrdiff_t cs_maxsend = bc->maxsend * (ptrdiff_t)chunksize;
    double* face_base_slot[2][3][2];

    int odd = 0;
    const double* my_in = in + (ptrdiff_t)start * ng;
    lay.get_face_bases(bc, surf_buf + (ptrdiff_t)odd * cs_surf,
                       chunksize, chunk, face_base_slot[odd]);
    for (int i = 0; i < 3; i++)
      compact_axis_start(
          bc, lay, i, my_in, ng, face_base_slot[odd],
          recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
          sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
          ph ? (ph + 2 * i) : NULL, thread_id, chunk);
    odd ^= 1;
    int last_chunk = chunk;
    for (int n = start + chunk; n < end; n += chunk) {
      last_chunk += chunkinc;
      if (last_chunk > chunksize)
        last_chunk = chunksize;
      if (n + last_chunk >= end && last_chunk > 1)
        last_chunk = end - n;
      my_in = in + (ptrdiff_t)n * ng;
      const double* cur_in = in + (ptrdiff_t)(n - chunk) * ng;
      double* my_out = out + (ptrdiff_t)(n - chunk) * ng;
      lay.get_face_bases(bc, surf_buf + (ptrdiff_t)odd * cs_surf,
                         chunksize, last_chunk, face_base_slot[odd]);
      for (int i = 0; i < 3; i++)
        compact_axis_start(
            bc, lay, i, my_in, ng, face_base_slot[odd],
            recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
            sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
            ph ? (ph + 2 * i) : NULL, thread_id, last_chunk);
      odd ^= 1;
      eval_fd_interior_batch(plan, cur_in, ng, vt, my_out, chunk, real);
      for (int i = 0; i < 3; i++)
        compact_axis_wait(bc, i,
                          recvreq + odd * 2 + i * 4,
                          sendreq + odd * 2 + i * 4);
      eval_fd_boundary_compact_batch(
          plan, lay, cur_in, ng, face_base_slot[odd],
          vt, my_out, chunk, real);
      chunk = last_chunk;
    }
    odd ^= 1;
    const double* last_in = in + (ptrdiff_t)(end - last_chunk) * ng;
    double* my_out = out + (ptrdiff_t)(end - last_chunk) * ng;
    eval_fd_interior_batch(plan, last_in, ng, vt, my_out, last_chunk, real);
    for (int i = 0; i < 3; i++)
      compact_axis_wait(bc, i,
                        recvreq + odd * 2 + i * 4,
                        sendreq + odd * 2 + i * 4);
    eval_fd_boundary_compact_batch(
        plan, lay, last_in, ng, face_base_slot[odd],
        vt, my_out, last_chunk, real);
    return;
  }

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize * GPAW_ASYNC3 * GPAW_ASYNC2,
                 (size_t)bc->maxrecv * chunksize * GPAW_ASYNC3 * GPAW_ASYNC2,
                 (size_t)ng2 * chunksize * GPAW_ASYNC2, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  int chunk = chunkinc;
  if (chunk > chunksize)
    chunk = chunksize;

  const ptrdiff_t cs_ng2 = ng2 * (ptrdiff_t)chunksize;
  const ptrdiff_t cs_maxrecv = bc->maxrecv * (ptrdiff_t)chunksize;
  const ptrdiff_t cs_maxsend = bc->maxsend * (ptrdiff_t)chunksize;

  int odd = 0;
  const double* my_in = in + (ptrdiff_t)start * ng;
  double* my_out;
  if (plan.can_split) {
    for (int m = 0; m < chunk; m++)
      paste_boundary_shell(my_in + (ptrdiff_t)m * ng,
                           buf + (ptrdiff_t)odd * cs_ng2 + (ptrdiff_t)m * ng2,
                           size1[0], size1[1], size1[2], plan.r, real);
    for (int i = 0; i < 3; i++)
      bc_unpack1_nopaste(
          bc, buf + (ptrdiff_t)odd * cs_ng2, i,
          recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
          recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2,
          sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
          ph ? (ph + 2 * i) : NULL, thread_id, chunk);
  } else {
    for (int i = 0; i < 3; i++)
      bc_unpack1(bc, my_in, buf + (ptrdiff_t)odd * cs_ng2, i,
                 recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                 recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2,
                 sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
                 ph ? (ph + 2 * i) : NULL, thread_id, chunk);
  }
  odd = odd ^ 1;
  int last_chunk = chunk;
  for (int n = start+chunk; n < end; n += chunk)
    {
      last_chunk += chunkinc;
      if (last_chunk > chunksize)
        last_chunk = chunksize;

      if (n + last_chunk >= end && last_chunk > 1)
        last_chunk = end - n;
      my_in = in + (ptrdiff_t)n * ng;
      const double* cur_in = in + (ptrdiff_t)(n - chunk) * ng;
      my_out = out + (ptrdiff_t)(n - chunk) * ng;
      if (plan.can_split) {
        for (int m = 0; m < last_chunk; m++)
          paste_boundary_shell(
              my_in + (ptrdiff_t)m * ng,
              buf + (ptrdiff_t)odd * cs_ng2 + (ptrdiff_t)m * ng2,
              size1[0], size1[1], size1[2], plan.r, real);
        for (int i = 0; i < 3; i++)
          bc_unpack1_nopaste(
              bc, buf + (ptrdiff_t)odd * cs_ng2, i,
              recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
              recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2,
              sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
              ph ? (ph + 2 * i) : NULL, thread_id, last_chunk);
      } else {
        for (int i = 0; i < 3; i++)
          bc_unpack1(bc, my_in, buf + (ptrdiff_t)odd * cs_ng2, i,
                     recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                     recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2,
                     sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
                     ph ? (ph + 2 * i) : NULL, thread_id, last_chunk);
      }
      odd = odd ^ 1;
      if (plan.can_split) {
        eval_fd_interior_batch(plan, cur_in, ng, vt, my_out, chunk, real);
      }
      for (int i = 0; i < 3; i++)
        {
          bc_unpack2(bc, buf + (ptrdiff_t)odd * cs_ng2, i,
                     recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                     recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2, chunk);
        }
      if (plan.can_split) {
        eval_fd_boundary_batch(
            plan, buf + (ptrdiff_t)odd * cs_ng2, ng2,
            vt, my_out, ng, chunk, real);
      } else if (plan.has_fast) {
        eval_fd_subbox_batch<true>(
            plan, buf + (ptrdiff_t)odd * cs_ng2, ng2,
            vt, my_out, ng, chunk, real,
            0, plan.n[0], 0, plan.n[1], 0, plan.n[2]);
      } else {
        for (int m = 0; m < chunk; m++)
          eval_fd_stencil(&self->stencil,
                          buf + (ptrdiff_t)m * ng2 + (ptrdiff_t)odd * cs_ng2,
                          vt, my_out + (ptrdiff_t)m * ng, real);
      }
      chunk = last_chunk;
    }

  odd = odd ^ 1;
  const double* last_in = in + (ptrdiff_t)(end - last_chunk) * ng;
  my_out = out + (ptrdiff_t)(end - last_chunk) * ng;
  if (plan.can_split) {
    eval_fd_interior_batch(plan, last_in, ng, vt, my_out, last_chunk, real);
  }
  for (int i = 0; i < 3; i++)
    {
      bc_unpack2(bc, buf + (ptrdiff_t)odd * cs_ng2, i,
                 recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                 recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2, last_chunk);
    }
  if (plan.can_split) {
    eval_fd_boundary_batch(
        plan, buf + (ptrdiff_t)odd * cs_ng2, ng2,
        vt, my_out, ng, last_chunk, real);
  } else if (plan.has_fast) {
    eval_fd_subbox_batch<true>(
        plan, buf + (ptrdiff_t)odd * cs_ng2, ng2,
        vt, my_out, ng, last_chunk, real,
        0, plan.n[0], 0, plan.n[1], 0, plan.n[2]);
  } else {
    for (int m = 0; m < last_chunk; m++)
      eval_fd_stencil(&self->stencil,
                      buf + (ptrdiff_t)m * ng2 + (ptrdiff_t)odd * cs_ng2,
                      vt, my_out + (ptrdiff_t)m * ng, real);
  }
}

static PyObject * Operator_apply(OperatorObject *self,
                                 PyObject *args)
{
  PyArrayObject* input;
  PyArrayObject* output;
  PyObject* phases_obj = Py_None;
  PyObject* vt_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|OO", &input, &output, &phases_obj, &vt_obj))
    return NULL;

  if (!PyArray_Check((PyObject*)input) || !PyArray_Check((PyObject*)output)) {
    PyErr_SetString(PyExc_TypeError,
                    "input and output must be numpy arrays.");
    return NULL;
  }

  boundary_conditions* bc = self->bc;
  const int expected_type = (bc->ndouble == 1) ? NPY_DOUBLE : NPY_CDOUBLE;

  if (!PyArray_ISCARRAY_RO(input) || !PyArray_ISCARRAY(output)) {
    PyErr_SetString(PyExc_TypeError,
                    "input and output must be contiguous arrays.");
    return NULL;
  }
  if (PyArray_TYPE(input) != expected_type ||
      PyArray_TYPE(output) != expected_type) {
    PyErr_SetString(PyExc_TypeError,
                    "input/output dtype does not match operator precision.");
    return NULL;
  }

  const int ndim = PyArray_NDIM(input);
  if ((ndim != 3 && ndim != 4) || PyArray_NDIM(output) != ndim) {
    PyErr_SetString(PyExc_ValueError,
                    "input and output must be matching 3D or 4D arrays.");
    return NULL;
  }
  for (int d = 0; d < ndim; d++) {
    if (PyArray_DIM(input, d) != PyArray_DIM(output, d)) {
      PyErr_SetString(PyExc_ValueError,
                      "input and output shapes do not match.");
      return NULL;
    }
  }
  const int g_off = ndim - 3;
  if (PyArray_DIM(input, g_off + 0) != bc->size1[0] ||
      PyArray_DIM(input, g_off + 1) != bc->size1[1] ||
      PyArray_DIM(input, g_off + 2) != bc->size1[2]) {
    PyErr_SetString(PyExc_ValueError,
                    "input/output grid shape does not match operator grid.");
    return NULL;
  }

  int nin = (ndim == 4) ? (int)PyArray_DIM(input, 0) : 1;
  bool real = (bc->ndouble == 1);

  const double* in = DOUBLEP(input);
  double* out = DOUBLEP(output);
  const double_complex* ph;

  if (real)
    ph = 0;
  else {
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

  const double* vt = NULL;
  if (vt_obj != NULL && vt_obj != Py_None) {
    if (!PyArray_Check(vt_obj)) {
      PyErr_SetString(PyExc_TypeError, "vt must be a numpy array.");
      return NULL;
    }
    PyArrayObject* vt_arr = (PyArrayObject*)vt_obj;
    const npy_intp expected =
        (npy_intp)bc->size1[0] * bc->size1[1] * bc->size1[2];
    if (PyArray_DESCR(vt_arr)->type_num != NPY_DOUBLE ||
        !PyArray_IS_C_CONTIGUOUS(vt_arr) ||
        PyArray_SIZE(vt_arr) != expected) {
      PyErr_SetString(PyExc_ValueError,
                      "vt must be a contiguous float64 grid array.");
      return NULL;
    }
    vt = DOUBLEP(vt_arr);
  }

  if (nin <= 0)
    Py_RETURN_NONE;

  const size_t full_doubles =
      (size_t)nin * (size_t)bc->ndouble *
      (size_t)bc->size1[0] * (size_t)bc->size1[1] * (size_t)bc->size1[2];
  const char* in_c = (const char*)in;
  const char* out_c = (const char*)out;
  const size_t total_bytes = full_doubles * sizeof(double);
  std::vector<double> in_snapshot;
  if (in_c != out_c &&
      !(out_c + total_bytes <= in_c || in_c + total_bytes <= out_c)) {
    in_snapshot.assign(in, in + full_doubles);
    in = in_snapshot.data();
  }

  // Chunk size must depend only on domain-invariant inputs so all MPI domain
  // ranks agree on message sizes and tag counts.
#ifdef GPAW_ASYNC
  const size_t buf_mult = (bc->cfd == 0) ? 1 : (size_t)GPAW_ASYNC2;
#else
  const size_t buf_mult = 1;
#endif
  constexpr size_t MAX_BYTES_PER_THREAD = 64ULL * 1024ULL * 1024ULL;
  int chunksize = bc_compute_chunksize(bc, nin, real, buf_mult,
                                       MAX_BYTES_PER_THREAD);

  int chunkinc = chunksize;
  if (getenv("GPAW_CHUNK_INC") != NULL)
    chunkinc = atoi(getenv("GPAW_CHUNK_INC"));
  if (chunkinc < 1)
    chunkinc = 1;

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

#ifndef GPAW_ASYNC
  if (1)
#else
  if (bc->cfd == 0)
#endif
    {
      apply_worker_impl(self, chunksize, start, end, thread_id, nthreads,
                        in, out, real, ph, vt);
    }
  else
    {
      apply_worker_cfd_impl(self, chunksize, chunkinc, start, end,
                            thread_id, nthreads, in, out, real, ph, vt);
    }
}
  Py_RETURN_NONE;
}


static PyObject * Operator_get_diagonal_element(OperatorObject *self,
                                              PyObject *args)
{
  if (!PyArg_ParseTuple(args, ""))
    return NULL;

  const bmgsstencil* s = &self->stencil;
  double d = 0.0;
  for (int n = 0; n < s->ncoefs; n++)
    if (s->offsets[n] == 0)
      d = s->coefs[n];

  return Py_BuildValue("d", d);
}

static PyObject * Operator_get_async_sizes(OperatorObject *self, PyObject *args)
{
  if (!PyArg_ParseTuple(args, ""))
    return NULL;

#ifdef GPAW_ASYNC
  return Py_BuildValue("(iii)", 1, GPAW_ASYNC2, GPAW_ASYNC3);
#else
  return Py_BuildValue("(iii)", 0, GPAW_ASYNC2, GPAW_ASYNC3);
#endif
}

static PyMethodDef Operator_Methods[] = {
    {"apply",
     (PyCFunction)Operator_apply, METH_VARARGS, NULL},
    {"relax",
     (PyCFunction)Operator_relax, METH_VARARGS, NULL},
#ifdef GPAW_GPU
    {"apply_gpu",
     (PyCFunction)Operator_apply_gpu, METH_VARARGS, NULL},
    {"relax_gpu",
     (PyCFunction)Operator_relax_gpu, METH_VARARGS, NULL},
#endif
    {"get_diagonal_element",
     (PyCFunction)Operator_get_diagonal_element, METH_VARARGS, NULL},
    {"get_async_sizes",
     (PyCFunction)Operator_get_async_sizes, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}

};


PyTypeObject OperatorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "Operator",
    sizeof(OperatorObject),
    0,
    (destructor)Operator_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    "FD-operator object",
    0, 0, 0, 0, 0, 0,
    Operator_Methods
};

PyObject * NewOperatorObject(PyObject *obj, PyObject *args)
{
  PyArrayObject* coefs;
  PyArrayObject* offsets;
  PyArrayObject* size;
  int range;
  PyArrayObject* neighbors;
  int real;
  PyObject* comm_obj;
  int cfd;
  int use_gpu = 0;

  if (!PyArg_ParseTuple(args, "OOOiOiOi|i",
                        &coefs, &offsets, &size, &range, &neighbors,
                        &real, &comm_obj, &cfd, &use_gpu))
    return NULL;

  OperatorObject *self = PyObject_NEW(OperatorObject, &OperatorType);
  if (self == NULL)
    return NULL;

  self->stencil = bmgs_stencil(PyArray_DIMS(coefs)[0], DOUBLEP(coefs),
                               LONGP(offsets), range, LONGP(size));

  const long (*nb)[2] = (const long (*)[2])LONGP(neighbors);
  const long padding[3][2] = {{range, range},
                             {range, range},
                             {range, range}};

  MPI_Comm comm = MPI_COMM_NULL;
  if (comm_obj != Py_None)
    comm = *((MPI_Comm*) PyLong_AsVoidPtr(comm_obj));

  self->bc = bc_init(LONGP(size), padding, padding, nb, comm, real, cfd);
#ifdef GPAW_GPU
  self->use_gpu = use_gpu;
  if (self->use_gpu) {
    operator_init_gpu(self);
  }
#endif
  return (PyObject*)self;
}
