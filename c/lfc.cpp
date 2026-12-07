/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2009  CAMd
 *  Copyright (C) 2010,2020  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

#include "python_utils.h"
#include "gpaw_utils.h"
#include "spline.h"
#include "lfc.h"
#include "bmgs/spherical_harmonics.h"
#include "bmgs/bmgs.h"

#ifdef GPAW_GPU
#include "gpu/lfc_gpu.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <complex>  // std::conj
#include <deque>
#include <unordered_map>
#include <vector>

// FIXME: just include a BLAS header instead of doing whatever this is
#ifdef GPAW_NO_UNDERSCORE_BLAS
#  define zgemm_  zgemm
#  define dgemm_  dgemm
#  define dsyrk_  dsyrk
#endif
#ifndef GPAW_WITHOUT_BLAS
CLINKAGE void dgemm_(const char *transa, const char *transb, int *m, int * n,
            int *k, double *alpha, const double *a, int *lda,
            const double *b, int *ldb, double *beta,
            double *c, int *ldc);
CLINKAGE void dsyrk_(const char *uplo, const char *trans, int *n, int *k,
            double *alpha, const double *a, int *lda,
            double *beta, double *c, int *ldc);
CLINKAGE void zgemm_(const char *transa, const char *transb, int *m, int * n,
            int *k, void *alpha, void *a, int *lda,
            const void *b, int *ldb, void *beta,
            void *c, int *ldc);
#define myzgemm zgemm_
#else
void myzgemm(const char *transa, const char *transb, int *m, int * n,
             int *k, void *alpha, void *a, int *lda,
             const void *b, int *ldb, void *beta,
             void *c, int *ldc)
{
    const double_complex *a_GM = (double_complex*)a;
    const double_complex *b_xM = (double_complex*)b;
    double_complex *c_xG = (double_complex*)c;
    for (int x = 0; x < *n; x++)
        for (int G = 0; G < *m; G++)
            for (int M = 0; M < *k; M++)
                c_xG[*ldc * x + G] += (conj(a_GM[*lda * G + M]) *
                                       b_xM[*ldb * x + M]);
}
#endif

struct LFCVolSeg {
  int Ga;
  int nG;
};

struct LFCVolTile {
  int seg_beg;
  int seg_end;
  int nG;
  size_t g_off;
};

struct LFCSegRef {
  int Ga;
  int nG;
  int item_off;
  int ni;
};

struct LFCSegItem {
  int W;
  const double* A_gm;
};

struct LFCBatchDesc {
  int seg_beg;
  int seg_end;
  int batch_G;
};

struct LFCBatchPlanKey {
  int B_G;
  int MAX_NW;
  int Mstart;
  int Mstop;
  bool has_row_filter;
  bool operator==(const LFCBatchPlanKey& o) const {
    return B_G == o.B_G && MAX_NW == o.MAX_NW &&
           has_row_filter == o.has_row_filter &&
           (!has_row_filter || (Mstart == o.Mstart && Mstop == o.Mstop));
  }
};

struct LFCBatchPlan {
  LFCBatchPlanKey key;
  std::vector<LFCSegRef> segs;
  std::vector<LFCSegItem> items;
  std::vector<LFCBatchDesc> batches;
};

struct LFCMRun {
  int M_beg;
  int len;
  int panel_off;
};

struct LFCXGroup {
  int x_val;
  int w_beg;
  int w_end;
  int c_off;
  int c_len;
  int r_off;
  int r_len;
  int rrun_beg;
  int rrun_end;
  int crun_beg;
  int crun_end;
};

struct LFCBatchWInfo {
  int W;
  int M;
  int nm;
  int c2;
  int r1;
  int M1p;
  int nm1p;
  int m1s;
};

struct LFCSegCopyMeta {
  int g_cur;
  int nG;
  int Ga;
  int item_beg;
  int item_end;
};

struct LFCItemCopyMeta {
  const double* A_gm;
  int W;
  int nm;
  int c2;
  int r1;
  int m1s;
  int nm1p;
};

struct LFCPanelBatch {
  int seg_beg;
  int seg_end;
  int batch_G;
  int NW;
  int NW1;
  bool same_A1;
  std::vector<LFCBatchWInfo> batch_w;
  std::vector<LFCXGroup> x_groups;
  std::vector<LFCMRun> row_runs;
  std::vector<LFCMRun> col_runs;
  std::vector<int16_t> pair_g_beg;
  std::vector<int16_t> pair_g_end;
  std::vector<LFCSegCopyMeta> seg_meta;
  std::vector<LFCItemCopyMeta> item_meta;
  std::vector<double> A_batch;
  std::vector<double> A1_batch;
};

struct LFCPanelPlanKey {
  int B_G;
  int MAX_NW;
  int Mstart;
  int Mstop;
  bool has_row_filter;
  uint64_t x_W_hash;
  int x_W_len;
  bool operator==(const LFCPanelPlanKey& o) const {
    return B_G == o.B_G && MAX_NW == o.MAX_NW &&
           has_row_filter == o.has_row_filter &&
           (!has_row_filter || (Mstart == o.Mstart && Mstop == o.Mstop)) &&
           x_W_hash == o.x_W_hash && x_W_len == o.x_W_len;
  }
};

struct LFCPanelPlan {
  LFCPanelPlanKey key;
  std::vector<int> x_W_copy;
  std::vector<LFCPanelBatch> batches;
  bool panels_cached = false;
  size_t panel_bytes = 0;
};

struct LFCGammaShell {
  int M;
  int nm;
  int col;
  int M1p;
  int nm1p;
  int r1;
  int m1s;
};

struct LFCGammaSegSpan {
  int g_cur;
  int nG;
  int Ga;
};

struct LFCGammaPanelBatch {
  int batch_G = 0;
  int Nu = 0;
  int Nu1 = 0;
  bool same_A1 = true;
  int seg_beg = 0;
  int seg_end = 0;
  std::vector<LFCGammaShell> shells;
  std::vector<LFCMRun> row_runs;
  std::vector<LFCMRun> col_runs;
  std::vector<LFCGammaSegSpan> seg_spans;
  std::vector<int> item_u;
  std::vector<double> A_fold;
  std::vector<double> A1_fold;
};

struct LFCGammaPanelPlan {
  LFCBatchPlanKey key;
  std::vector<LFCGammaPanelBatch> batches;
  bool panels_cached = false;
  size_t panel_bytes = 0;
};

struct LFCPlanCache {
  bool vol_built = false;
  std::vector<LFCVolSeg> vol_segs;
  std::vector<LFCVolTile> vol_tiles;
  std::vector<int> vol_tile_off;
  std::deque<LFCBatchPlan> batch_plans;
  std::deque<LFCPanelPlan> panel_plans;
  std::deque<LFCGammaPanelPlan> gamma_panel_plans;
  size_t total_panel_bytes = 0;

  bool dA_valid = false;
  bool force_seen = false;
  size_t dA_bytes = 0;
  std::vector<double> dA_data;
  std::vector<size_t> dA_off_W;
  long dA_n_c[3] = {0, 0, 0};
  long dA_beg_c[3] = {0, 0, 0};
  double dA_h_cv[9] = {0.0};
  std::vector<double> dA_pos_Wc;
  std::vector<const SplineObject*> dA_splines;
  void clear_dA_splines() {
    if (Py_IsInitialized()) {
      for (const SplineObject* sp : dA_splines)
        Py_XDECREF((PyObject*)sp);
    }
    dA_splines.clear();
  }
  ~LFCPlanCache() {
    clear_dA_splines();
  }
};

static const LFCPlanCache& ensure_vol_plan(LFCObject* lfc)
{
  if (!lfc->plan_cache)
    lfc->plan_cache = new LFCPlanCache();
  LFCPlanCache* cache = lfc->plan_cache;
  if (cache->vol_built)
    return *cache;

  const int nW = lfc->nW;
  const int G_BLK = 256;
  std::vector<std::vector<LFCVolSeg>> raw_segs(nW);

  GRID_LOOP_START(lfc, -1, 0) {
    for (int i = 0; i < ni; i++) {
      int W = volume_i[i]->W;
      auto& vs = raw_segs[W];
      if (!vs.empty() && vs.back().Ga + vs.back().nG == Ga) {
        vs.back().nG += nG;
      } else {
        vs.push_back({Ga, nG});
      }
    }
  }
  GRID_LOOP_STOP(lfc, -1, 0);

  cache->vol_tile_off.resize(nW + 1, 0);
  for (int W = 0; W < nW; W++) {
    cache->vol_tile_off[W] = (int)cache->vol_tiles.size();
    const auto& vs = raw_segs[W];
    size_t g_off = 0;
    int tile_seg_beg = (int)cache->vol_segs.size();
    int tile_G = 0;
    size_t tile_g_off = 0;
    for (const auto& s : vs) {
      int rem = s.nG;
      int cur_Ga = s.Ga;
      while (rem > 0) {
        if (tile_G >= G_BLK) {
          cache->vol_tiles.push_back(
              {tile_seg_beg, (int)cache->vol_segs.size(), tile_G, tile_g_off});
          tile_seg_beg = (int)cache->vol_segs.size();
          tile_G = 0;
          tile_g_off = g_off;
        }
        int take = std::min(rem, G_BLK - tile_G);
        cache->vol_segs.push_back({cur_Ga, take});
        tile_G += take;
        cur_Ga += take;
        g_off += (size_t)take;
        rem -= take;
      }
    }
    if (tile_G > 0) {
      cache->vol_tiles.push_back(
          {tile_seg_beg, (int)cache->vol_segs.size(), tile_G, tile_g_off});
    }
  }
  cache->vol_tile_off[nW] = (int)cache->vol_tiles.size();
  cache->vol_built = true;
  return *cache;
}

static void lfc_dealloc(LFCObject *self)
{
    delete self->plan_cache;
    self->plan_cache = nullptr;
    if (self->bloch_boundary_conditions)
        free(self->phase_i);
    free(self->volume_i);
    free(self->work_gm);
    free(self->ngm_W);
    free(self->i_W);
    free(self->volume_W);
#ifdef GPAW_GPU
    if (self->use_gpu) {
        lfc_dealloc_gpu(self);
    }
#endif
    PyObject_DEL(self);
}


PyObject* calculate_potential_matrix(LFCObject *self, PyObject *args);
PyObject* calculate_potential_matrices(LFCObject *self, PyObject *args);
PyObject* calculate_potential_matrices_sparse(LFCObject *self, PyObject *args);
PyObject* active_x_displacements(LFCObject *self, PyObject *args);
PyObject* active_x_masks(LFCObject *self, PyObject *args);
PyObject* sparse_block_diag_product(PyObject *self, PyObject *args);
PyObject* lfcintegrate(LFCObject *self, PyObject *args);
PyObject* derivative(LFCObject *self, PyObject *args);
PyObject* normalized_derivative(LFCObject *self, PyObject *args);
PyObject* construct_density(LFCObject *self, PyObject *args);
PyObject* construct_density1(LFCObject *self, PyObject *args);
PyObject* construct_density_x(LFCObject *self, PyObject *args);
PyObject* construct_density_x_sparse(LFCObject *self, PyObject *args);
PyObject* ae_valence_density_correction(LFCObject *self, PyObject *args);
PyObject* ae_core_density_correction(LFCObject *self, PyObject *args);
PyObject* lcao_to_grid(LFCObject *self, PyObject *args);
PyObject* lcao_to_grid_k(LFCObject *self, PyObject *args);
PyObject* add(LFCObject *self, PyObject *args);
PyObject* calculate_potential_matrix_derivative(LFCObject *self,
                                                PyObject *args);
PyObject* calculate_potential_matrix_force_contribution(LFCObject *self,
                                                        PyObject *args);
PyObject* calculate_potential_matrix_force_contribution_cf(LFCObject *self,
                                                           PyObject *args);
PyObject* calculate_potential_matrix_force_contribution_x(LFCObject *self,
                                                          PyObject *args);
PyObject* second_derivative(LFCObject *self, PyObject *args);
PyObject* add_derivative(LFCObject *self, PyObject *args);


static PyMethodDef lfc_methods[] = {
    {"calculate_potential_matrix",
     (PyCFunction)calculate_potential_matrix, METH_VARARGS, 0},
    {"calculate_potential_matrices",
     (PyCFunction)calculate_potential_matrices, METH_VARARGS, 0},
    {"calculate_potential_matrices_sparse",
     (PyCFunction)calculate_potential_matrices_sparse, METH_VARARGS, 0},
    {"active_x_displacements",
     (PyCFunction)active_x_displacements, METH_VARARGS, 0},
    {"active_x_masks",
     (PyCFunction)active_x_masks, METH_VARARGS, 0},
    {"sparse_block_diag_product",
     (PyCFunction)sparse_block_diag_product, METH_VARARGS | METH_STATIC, 0},
    {"integrate",
     (PyCFunction)lfcintegrate, METH_VARARGS, 0},
    {"derivative",
     (PyCFunction)derivative, METH_VARARGS, 0},
    {"normalized_derivative",
     (PyCFunction)normalized_derivative, METH_VARARGS, 0},
    {"construct_density",
     (PyCFunction)construct_density, METH_VARARGS, 0},
    {"construct_density1",
     (PyCFunction)construct_density1, METH_VARARGS, 0},
    {"construct_density_x",
     (PyCFunction)construct_density_x, METH_VARARGS, 0},
    {"construct_density_x_sparse",
     (PyCFunction)construct_density_x_sparse, METH_VARARGS, 0},
    {"ae_valence_density_correction",
     (PyCFunction)ae_valence_density_correction, METH_VARARGS, 0},
    {"ae_core_density_correction",
     (PyCFunction)ae_core_density_correction, METH_VARARGS, 0},
    {"lcao_to_grid",
     (PyCFunction)lcao_to_grid, METH_VARARGS, 0},
    {"lcao_to_grid_k",
     (PyCFunction)lcao_to_grid_k, METH_VARARGS, 0},
    {"add",
     (PyCFunction)add, METH_VARARGS, 0},
    {"calculate_potential_matrix_derivative",
     (PyCFunction)calculate_potential_matrix_derivative, METH_VARARGS, 0},
    {"calculate_potential_matrix_force_contribution",
     (PyCFunction)calculate_potential_matrix_force_contribution, METH_VARARGS, 0},
    {"calculate_potential_matrix_force_contribution_cf",
     (PyCFunction)calculate_potential_matrix_force_contribution_cf, METH_VARARGS, 0},
    {"calculate_potential_matrix_force_contribution_x",
     (PyCFunction)calculate_potential_matrix_force_contribution_x, METH_VARARGS, 0},
    {"second_derivative",
     (PyCFunction)second_derivative, METH_VARARGS, 0},
    {"add_derivative",
     (PyCFunction)add_derivative, METH_VARARGS, 0},
#ifdef GPAW_GPU
    {"integrate_gpu",
     (PyCFunction)integrate_gpu, METH_VARARGS, 0},
    {"add_gpu",
     (PyCFunction)add_gpu, METH_VARARGS, 0},
#endif
    {NULL, NULL, 0, NULL}
};


PyTypeObject LFCType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "LocalizedFunctionsCollection",
    sizeof(LFCObject),
    0,
    (destructor)lfc_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    "LFC object",
    0, 0, 0, 0, 0, 0,
    lfc_methods
};

PyObject * NewLFCObject(PyObject *obj, PyObject *args)
{
  PyObject* A_Wgm_obj;
  PyArrayObject* M_W_obj;
  PyArrayObject* G_B_obj;
  PyArrayObject* W_B_obj;
  double dv;
  PyArrayObject* phase_kW_obj;
  int use_gpu = 0;

  if (!PyArg_ParseTuple(args, "OOOOdO|i",
                        &A_Wgm_obj, &M_W_obj, &G_B_obj, &W_B_obj, &dv,
                        &phase_kW_obj, &use_gpu))
    return NULL;

  LFCObject *self = PyObject_NEW(LFCObject, &LFCType);
  if (self == NULL)
    return NULL;

#ifdef GPAW_GPU
  self->use_gpu = false;
#endif
  self->plan_cache = nullptr;
  self->dv = dv;

  const int* M_W = (const int*)PyArray_DATA(M_W_obj);
  self->G_B = (int*)PyArray_DATA(G_B_obj);
  self->W_B = (int*)PyArray_DATA(W_B_obj);

  if (PyArray_DIMS(phase_kW_obj)[0] > 0) {
    self->bloch_boundary_conditions = true;
    self->nk = (int)PyArray_DIMS(phase_kW_obj)[0];
    self->phase_kW = (double_complex*)PyArray_DATA(phase_kW_obj);
  }
  else {
    self->bloch_boundary_conditions = false;
    self->nk = 0;
    self->phase_kW = NULL;
  }

  int nB = PyArray_DIMS(G_B_obj)[0];
  int nW = PyList_Size(A_Wgm_obj);

  self->nW = nW;
  self->nB = nB;

  int nimax = 0;
  int ngmax = 0;
  int ni = 0;
  int Ga = 0;
  for (int B = 0; B < nB; B++) {
    int Gb = self->G_B[B];
    int nG = Gb - Ga;
    if (ni > 0 && nG > ngmax)
      ngmax = nG;
    if (self->W_B[B] >= 0)
      ni += 1;
    else {
      if (ni > nimax)
        nimax = ni;
      ni--;
    }
    Ga = Gb;
  }
  self->nimax = nimax;
  assert(ni == 0);

#ifdef _OPENMP
  int nthreads = omp_get_max_threads();
#else
  int nthreads = 1;
#endif

  // we need private volume for each thread.
  // (Constant) data is same for all threads
  self->volume_W = GPAW_MALLOC(LFVolume, nthreads * nW);
  self->i_W      = GPAW_MALLOC(int, nthreads * nW);
  self->ngm_W = GPAW_MALLOC(int, nW);
  self->nimax = nimax;

  int nmmax = 0;
  for (int W = 0; W < nW; W++) {
    PyArrayObject* A_gm_obj = (PyArrayObject*)PyList_GetItem(A_Wgm_obj, W);
    self->ngm_W[W] = PyArray_DIMS(A_gm_obj)[0] * PyArray_DIMS(A_gm_obj)[1];
    for (int i = 0; i < nthreads; i++) {
      LFVolume* volume = &self->volume_W[W + i * nW];
      volume->A_gm = (const double*)PyArray_DATA(A_gm_obj);
      volume->nm = PyArray_DIMS(A_gm_obj)[1];
      volume->M = M_W[W];
      volume->W = W;
      if (volume->nm > nmmax)
        nmmax = volume->nm;
    }
  }

  self->work_gm = GPAW_MALLOC(double, 3 * ngmax * nmmax);
  self->volume_i = GPAW_MALLOC(LFVolume *, nthreads * nimax);
  self->phase_i  = NULL;
  if (self->bloch_boundary_conditions) {
    self->phase_i = GPAW_MALLOC(double_complex, nthreads * nimax);
  }

  /* Zero volume_i just in case since it will contain pointers to volume_W. */
  memset(self->volume_i, 0, sizeof(LFVolume *) * nthreads * nimax);

#ifdef GPAW_GPU
  if (use_gpu) {
    if (NewLFCObject_gpu(self, args) == NULL) {
      Py_DECREF(self);
      return NULL;
    }
  }
#endif
  return (PyObject*)self;
}

#ifdef _OPENMP
struct alignas(64) LFCLock {
  omp_lock_t lock;
};
static inline void lfc_lock_init(LFCLock* l) { omp_init_lock(&l->lock); }
static inline void lfc_lock_destroy(LFCLock* l) { omp_destroy_lock(&l->lock); }
static inline void lfc_lock_set(LFCLock* l) { omp_set_lock(&l->lock); }
static inline void lfc_lock_unset(LFCLock* l) { omp_unset_lock(&l->lock); }
#else
struct alignas(64) LFCLock {};
static inline void lfc_lock_init(LFCLock*) {}
static inline void lfc_lock_destroy(LFCLock*) {}
static inline void lfc_lock_set(LFCLock*) {}
static inline void lfc_lock_unset(LFCLock*) {}
#endif

#ifndef GPAW_WITHOUT_BLAS
static void build_unique_shells(
    int nW, const LFVolume* volume_W, int Mstart, int Mstop,
    std::vector<int>& shell_M, std::vector<int>& shell_nm,
    std::vector<int>& shell_M1p, std::vector<int>& shell_nm1p)
{
  std::vector<std::pair<int, int>> ms;
  ms.reserve(nW);
  for (int W = 0; W < nW; W++)
    ms.emplace_back(volume_W[W].M, volume_W[W].nm);
  std::sort(ms.begin(), ms.end());
  ms.erase(std::unique(ms.begin(), ms.end()), ms.end());
  shell_M.clear();
  shell_nm.clear();
  shell_M1p.clear();
  shell_nm1p.clear();
  for (const auto& p : ms) {
    int M = p.first;
    int nm = p.second;
    int M1p = MAX(M, Mstart);
    int nm1p = MIN(M + nm, Mstop) - M1p;
    shell_M.push_back(M);
    shell_nm.push_back(nm);
    shell_M1p.push_back(M1p);
    shell_nm1p.push_back(nm1p);
  }
}

struct LFCThreadWS {
  std::vector<int> M_to_u;
  std::vector<int> uniq_M, uniq_nm, uniq_col, uniq_M1p, uniq_nm1p, uniq_r1;
  std::vector<int> item_u;
  std::vector<double> A_fold, A1_fold, W_buf, R_sub, B_buf;
  std::vector<double_complex> C_sub, Out_c, Ac_fold, Rc_sub, Wc_buf;

  void init(int nM) {
    if ((int)M_to_u.size() != nM)
      M_to_u.assign(nM, -1);
  }
};

static void fold_batch_items(
    const LFCBatchDesc& batch,
    const LFCSegRef* segs,
    const LFCSegItem* items,
    const LFVolume* vol_W,
    int nM, int Mstart, int Mstop,
    LFCThreadWS& ws,
    int& Nu, int& Nu1)
{
  ws.init(nM);
  ws.uniq_M.clear();
  ws.uniq_nm.clear();
  ws.uniq_col.clear();
  ws.uniq_M1p.clear();
  ws.uniq_nm1p.clear();
  ws.uniq_r1.clear();

  int total_items = 0;
  for (int s = batch.seg_beg; s < batch.seg_end; s++)
    total_items += segs[s].ni;
  int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;
  ws.item_u.resize(total_items);

  Nu = 0;
  Nu1 = 0;
  for (int s = batch.seg_beg; s < batch.seg_end; s++) {
    const LFCSegRef& seg = segs[s];
    for (int k = 0; k < seg.ni; k++) {
      int it_idx = seg.item_off + k;
      int W = items[it_idx].W;
      int M = vol_W[W].M;
      int nm = vol_W[W].nm;
      int u = (M >= 0 && M < nM) ? ws.M_to_u[M] : -1;
      if (u < 0 || ws.uniq_nm[u] != nm) {
        if (u >= 0) {
          int found = -1;
          for (int ku = 0; ku < (int)ws.uniq_M.size(); ku++) {
            if (ws.uniq_M[ku] == M && ws.uniq_nm[ku] == nm) {
              found = ku;
              break;
            }
          }
          u = found;
        }
        if (u < 0) {
          u = (int)ws.uniq_M.size();
          if (M >= 0 && M < nM && ws.M_to_u[M] < 0)
            ws.M_to_u[M] = u;
          ws.uniq_M.push_back(M);
          ws.uniq_nm.push_back(nm);
          ws.uniq_col.push_back(Nu);
          Nu += nm;
          int M1p = MAX(M, Mstart);
          int nm1p = MIN(M + nm, Mstop) - M1p;
          ws.uniq_M1p.push_back(M1p);
          ws.uniq_nm1p.push_back(nm1p);
          ws.uniq_r1.push_back(Nu1);
          if (nm1p > 0)
            Nu1 += nm1p;
        }
      }
      ws.item_u[it_idx - base_item] = u;
    }
  }
  for (size_t u = 0; u < ws.uniq_M.size(); u++) {
    int M = ws.uniq_M[u];
    if (M >= 0 && M < nM)
      ws.M_to_u[M] = -1;
  }
}

static void pack_A_fold_real(
    const LFCBatchDesc& batch,
    const LFCSegRef* segs,
    const LFCSegItem* items,
    LFCThreadWS& ws,
    int Nu)
{
  ws.A_fold.assign((size_t)batch.batch_G * Nu, 0.0);
  int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;
  int g_cur = 0;
  for (int s = batch.seg_beg; s < batch.seg_end; s++) {
    const LFCSegRef& seg = segs[s];
    for (int k = 0; k < seg.ni; k++) {
      int it_idx = seg.item_off + k;
      int u = ws.item_u[it_idx - base_item];
      int col = ws.uniq_col[u];
      int nm = ws.uniq_nm[u];
      const double* A_gm = items[it_idx].A_gm;
      for (int g = 0; g < seg.nG; g++) {
        double* dst = ws.A_fold.data() + (size_t)(g_cur + g) * Nu + col;
        const double* src = A_gm + (size_t)g * nm;
        for (int m = 0; m < nm; m++)
          dst[m] += src[m];
      }
    }
    g_cur += seg.nG;
  }
}

static void pack_Ac_fold_complex(
    const LFCBatchDesc& batch,
    const LFCSegRef* segs,
    const LFCSegItem* items,
    const double_complex* phase_W,
    LFCThreadWS& ws,
    int Nu)
{
  ws.Ac_fold.assign((size_t)batch.batch_G * Nu, double_complex(0.0, 0.0));
  int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;
  int g_cur = 0;
  for (int s = batch.seg_beg; s < batch.seg_end; s++) {
    const LFCSegRef& seg = segs[s];
    for (int k = 0; k < seg.ni; k++) {
      int it_idx = seg.item_off + k;
      int u = ws.item_u[it_idx - base_item];
      int col = ws.uniq_col[u];
      int nm = ws.uniq_nm[u];
      double_complex ph = phase_W[items[it_idx].W];
      const double* A_gm = items[it_idx].A_gm;
      for (int g = 0; g < seg.nG; g++) {
        double_complex* dst = ws.Ac_fold.data() + (size_t)(g_cur + g) * Nu + col;
        const double* src = A_gm + (size_t)g * nm;
        for (int m = 0; m < nm; m++)
          dst[m] += ph * src[m];
      }
    }
    g_cur += seg.nG;
  }
}

static void pack_A_fold_complex(
    const LFCBatchDesc& batch,
    const LFCSegRef* segs,
    const LFCSegItem* items,
    const double_complex* phase_W,
    LFCThreadWS& ws,
    int Nu)
{
  const int TwoNu = 2 * Nu;
  ws.A_fold.assign((size_t)batch.batch_G * TwoNu, 0.0);
  int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;
  int g_cur = 0;
  for (int s = batch.seg_beg; s < batch.seg_end; s++) {
    const LFCSegRef& seg = segs[s];
    for (int k = 0; k < seg.ni; k++) {
      int it_idx = seg.item_off + k;
      int u = ws.item_u[it_idx - base_item];
      int col = ws.uniq_col[u];
      int nm = ws.uniq_nm[u];
      double_complex ph = phase_W[items[it_idx].W];
      double pr = creal(ph);
      double pi = cimag(ph);
      const double* A_gm = items[it_idx].A_gm;
      for (int g = 0; g < seg.nG; g++) {
        double* dr = ws.A_fold.data() + (size_t)(g_cur + g) * TwoNu + col;
        double* di = dr + Nu;
        const double* src = A_gm + (size_t)g * nm;
        for (int m = 0; m < nm; m++) {
          double a = src[m];
          dr[m] += pr * a;
          di[m] += pi * a;
        }
      }
    }
    g_cur += seg.nG;
  }
}

template <typename EmitFn>
static void walk_lfc_batches(
    LFCObject* lfc, int B_G, int MAX_NW,
    const uint8_t* has_row_W,
    std::vector<LFCSegRef>& segs,
    std::vector<LFCSegItem>& items,
    EmitFn&& emit_batch)
{
  const int nW = lfc->nW;
  std::vector<int> stamp_W(nW, 0);
  int cur_stamp = 1;
  int batch_G = 0;
  int batch_NW = 0;
  size_t batch_nnz = 0;
  int seg_beg = 0;

  GRID_LOOP_START(lfc, -1, 0) {
    bool active = (ni > 0);
    if (active && has_row_W != nullptr) {
      active = false;
      for (int i = 0; i < ni; i++) {
        if (has_row_W[volume_i[i]->W]) {
          active = true;
          break;
        }
      }
    }
    if (active) {
      int seg_NW = 0;
      int new_NW = 0;
      for (int i = 0; i < ni; i++) {
        LFVolume* v = volume_i[i];
        seg_NW += v->nm;
        if (stamp_W[v->W] != cur_stamp)
          new_NW += v->nm;
      }
      int add_G = std::min(nG, B_G - batch_G);
      int new_tot_NW = batch_NW + new_NW;
      int new_tot_G = batch_G + add_G;
      size_t new_nnz = batch_nnz + (size_t)add_G * (size_t)seg_NW;
      bool low_occupancy = (
          batch_G >= 12 && new_NW > 0 && new_tot_NW > 96 &&
          new_nnz * 100ULL <
              62ULL * (size_t)new_tot_G * (size_t)new_tot_NW);
      if (batch_G > 0 &&
          (batch_G >= B_G ||
           (batch_G >= 8 && new_NW > 0 && new_tot_NW > MAX_NW) ||
           low_occupancy)) {
        emit_batch(seg_beg, (int)segs.size(), batch_G);
        seg_beg = (int)segs.size();
        batch_G = 0;
        batch_NW = 0;
        batch_nnz = 0;
        cur_stamp++;
      }
      int g_off = 0;
      while (g_off < nG) {
        if (batch_G >= B_G) {
          emit_batch(seg_beg, (int)segs.size(), batch_G);
          seg_beg = (int)segs.size();
          batch_G = 0;
          batch_NW = 0;
          batch_nnz = 0;
          cur_stamp++;
        }
        int chunk = std::min(nG - g_off, B_G - batch_G);
        int item_off = (int)items.size();
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          int W = v->W;
          if (stamp_W[W] != cur_stamp) {
            stamp_W[W] = cur_stamp;
            batch_NW += v->nm;
          }
          items.push_back({W, v->A_gm + (size_t)g_off * v->nm});
        }
        segs.push_back({Ga + g_off, chunk, item_off, ni});
        batch_G += chunk;
        batch_nnz += (size_t)chunk * (size_t)seg_NW;
        g_off += chunk;
      }
    }
  }
  GRID_LOOP_STOP(lfc, -1, 0);
  if (batch_G > 0)
    emit_batch(seg_beg, (int)segs.size(), batch_G);
}

static const LFCBatchPlan& get_or_build_batch_plan(
    LFCObject* lfc, int B_G, int MAX_NW,
    const uint8_t* has_row_W, int Mstart, int Mstop)
{
  if (!lfc->plan_cache)
    lfc->plan_cache = new LFCPlanCache();
  LFCPlanCache* cache = lfc->plan_cache;
  LFCBatchPlanKey key{B_G, MAX_NW, Mstart, Mstop, has_row_W != nullptr};
  for (size_t i = 0; i < cache->batch_plans.size(); i++) {
    if (cache->batch_plans[i].key == key) {
      if (i + 1 < cache->batch_plans.size()) {
        LFCBatchPlan found = std::move(cache->batch_plans[i]);
        cache->batch_plans.erase(cache->batch_plans.begin() + (ptrdiff_t)i);
        cache->batch_plans.push_back(std::move(found));
      }
      return cache->batch_plans.back();
    }
  }
  if (cache->batch_plans.size() >= 8)
    cache->batch_plans.pop_front();
  cache->batch_plans.emplace_back();
  LFCBatchPlan& plan = cache->batch_plans.back();
  plan.key = key;
  walk_lfc_batches(lfc, B_G, MAX_NW, has_row_W, plan.segs, plan.items,
                   [&](int sb, int se, int bg) {
                     plan.batches.push_back({sb, se, bg});
                   });
  return plan;
}

static inline uint64_t lfc_hash_ints(const int* data, int n)
{
  uint64_t h = 14695981039346656037ULL;
  for (int i = 0; i < n; i++) {
    h ^= (uint64_t)(uint32_t)data[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static const size_t LFC_MAX_PANEL_CACHE_BYTES = 32ULL * 1024ULL * 1024ULL;

static const LFCPanelPlan& get_or_build_panel_plan(
    LFCObject* lfc, int B_G, int MAX_NW,
    const uint8_t* has_row_W, int Mstart, int Mstop,
    const int* x_W)
{
  const int nW = lfc->nW;
  const uint64_t xh = lfc_hash_ints(x_W, nW);
  const LFCPanelPlanKey key{
      B_G, MAX_NW, Mstart, Mstop, has_row_W != nullptr, xh, nW};
  if (!lfc->plan_cache)
    lfc->plan_cache = new LFCPlanCache();
  LFCPlanCache* cache = lfc->plan_cache;

  for (size_t i = 0; i < cache->panel_plans.size(); i++) {
    const LFCPanelPlan& cand = cache->panel_plans[i];
    if (cand.key == key &&
        cand.x_W_copy.size() == (size_t)nW &&
        (nW == 0 || std::memcmp(cand.x_W_copy.data(), x_W,
                                (size_t)nW * sizeof(int)) == 0)) {
      if (i + 1 < cache->panel_plans.size()) {
        LFCPanelPlan found = std::move(cache->panel_plans[i]);
        cache->panel_plans.erase(cache->panel_plans.begin() + (ptrdiff_t)i);
        cache->panel_plans.push_back(std::move(found));
      }
      return cache->panel_plans.back();
    }
  }

  const LFCBatchPlan& bplan = get_or_build_batch_plan(
      lfc, B_G, MAX_NW, has_row_W, Mstart, Mstop);
  const LFVolume* vol_W = lfc->volume_W;

  if (cache->panel_plans.size() >= 4) {
    cache->total_panel_bytes -= cache->panel_plans.front().panel_bytes;
    cache->panel_plans.pop_front();
  }

  cache->panel_plans.emplace_back();
  LFCPanelPlan& pplan = cache->panel_plans.back();
  pplan.key = key;
  pplan.x_W_copy.assign(x_W, x_W + nW);
  pplan.batches.resize(bplan.batches.size());

  std::vector<int> stamp_W(nW, -1);
  std::vector<int> col2_W(nW, 0);
  std::vector<int> row1_W(nW, -1);
  std::vector<int> xg_W(nW, -1);
  std::vector<int> tmp_W;
  size_t est_panel_bytes = 0;

  for (size_t b = 0; b < bplan.batches.size(); b++) {
    const LFCBatchDesc& batch = bplan.batches[b];
    LFCPanelBatch& pb = pplan.batches[b];
    pb.seg_beg = batch.seg_beg;
    pb.seg_end = batch.seg_end;
    pb.batch_G = batch.batch_G;

    tmp_W.clear();
    const int mark = (int)b;
    for (int s = batch.seg_beg; s < batch.seg_end; s++) {
      const LFCSegRef& seg = bplan.segs[s];
      for (int k = 0; k < seg.ni; k++) {
        int W = bplan.items[seg.item_off + k].W;
        if (stamp_W[W] != mark) {
          stamp_W[W] = mark;
          tmp_W.push_back(W);
        }
      }
    }

    if (tmp_W.empty()) {
      pb.NW = 0;
      pb.NW1 = 0;
      pb.same_A1 = true;
      continue;
    }

    std::sort(tmp_W.begin(), tmp_W.end(), [&](int a, int b_w) {
      int xa = x_W[a], xb = x_W[b_w];
      if (xa != xb)
        return xa < xb;
      return vol_W[a].M < vol_W[b_w].M;
    });

    pb.batch_w.reserve(tmp_W.size());
    int NW = 0, NW1 = 0;
    bool all_same = true;
    for (size_t idx = 0; idx < tmp_W.size();) {
      int x_val = x_W[tmp_W[idx]];
      int gx_id = (int)pb.x_groups.size();
      size_t end = idx;
      int c_start = NW;
      int r_start = NW1;
      int rrun_beg = (int)pb.row_runs.size();
      int crun_beg = (int)pb.col_runs.size();
      while (end < tmp_W.size() && x_W[tmp_W[end]] == x_val) {
        int W = tmp_W[end];
        int M1 = vol_W[W].M;
        int nm = vol_W[W].nm;
        int c2 = NW;
        col2_W[W] = c2;
        xg_W[W] = gx_id;
        NW += nm;
        if ((int)pb.col_runs.size() > crun_beg &&
            pb.col_runs.back().M_beg + pb.col_runs.back().len == M1 &&
            pb.col_runs.back().panel_off + pb.col_runs.back().len == c2) {
          pb.col_runs.back().len += nm;
        } else {
          pb.col_runs.push_back({M1, nm, c2});
        }
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm, Mstop) - M1p;
        int m1s = M1p - M1;
        int r1 = -1;
        if (nm1p > 0) {
          r1 = NW1;
          NW1 += nm1p;
          if ((int)pb.row_runs.size() > rrun_beg &&
              pb.row_runs.back().M_beg + pb.row_runs.back().len == M1p &&
              pb.row_runs.back().panel_off + pb.row_runs.back().len == r1) {
            pb.row_runs.back().len += nm1p;
          } else {
            pb.row_runs.push_back({M1p, nm1p, r1});
          }
          if (r1 != c2 || m1s != 0 || nm1p != nm)
            all_same = false;
        } else {
          all_same = false;
        }
        row1_W[W] = r1;
        pb.batch_w.push_back({W, M1, nm, c2, r1, M1p, nm1p, m1s});
        end++;
      }
      pb.x_groups.push_back({x_val, (int)idx, (int)end,
                             c_start, NW - c_start,
                             r_start, NW1 - r_start,
                             rrun_beg, (int)pb.row_runs.size(),
                             crun_beg, (int)pb.col_runs.size()});
      idx = end;
    }

    pb.NW = NW;
    pb.NW1 = NW1;
    pb.same_A1 = all_same && (NW == NW1);

    if (NW > 0 && NW1 > 0) {
      pb.seg_meta.reserve((size_t)(batch.seg_end - batch.seg_beg));
      const int n_xg_b = (int)pb.x_groups.size();
      const bool track_pairs = (n_xg_b > 0 && n_xg_b <= 64 &&
                                pb.batch_G <= INT16_MAX);
      if (track_pairs) {
        pb.pair_g_beg.assign((size_t)n_xg_b * n_xg_b, (int16_t)pb.batch_G);
        pb.pair_g_end.assign((size_t)n_xg_b * n_xg_b, 0);
      }
      int g_cur = 0;
      for (int s = batch.seg_beg; s < batch.seg_end; s++) {
        const LFCSegRef& seg = bplan.segs[s];
        int item_beg = (int)pb.item_meta.size();
        uint64_t mask_c = 0;
        uint64_t mask_r = 0;
        for (int k = 0; k < seg.ni; k++) {
          const LFCSegItem& it = bplan.items[seg.item_off + k];
          int W = it.W;
          int M1 = vol_W[W].M;
          int nm = vol_W[W].nm;
          int M1p = MAX(M1, Mstart);
          int nm1p = MIN(M1 + nm, Mstop) - M1p;
          pb.item_meta.push_back({
              it.A_gm, W, nm, col2_W[W], row1_W[W], M1p - M1, nm1p});
          if (track_pairs) {
            int gx = xg_W[W];
            mask_c |= (1ULL << gx);
            if (nm1p > 0)
              mask_r |= (1ULL << gx);
          }
        }
        int item_end = (int)pb.item_meta.size();
        pb.seg_meta.push_back({g_cur, seg.nG, seg.Ga, item_beg, item_end});
        if (track_pairs && mask_r != 0 && mask_c != 0) {
          int16_t g0 = (int16_t)g_cur;
          int16_t g1_end = (int16_t)(g_cur + seg.nG);
          for (uint64_t mr = mask_r; mr != 0; mr &= (mr - 1)) {
            int g1 = __builtin_ctzll(mr);
            int row_base = g1 * n_xg_b;
            for (uint64_t mc = mask_c; mc != 0; mc &= (mc - 1)) {
              int g2 = __builtin_ctzll(mc);
              int p = row_base + g2;
              if (g0 < pb.pair_g_beg[p])
                pb.pair_g_beg[p] = g0;
              if (g1_end > pb.pair_g_end[p])
                pb.pair_g_end[p] = g1_end;
            }
          }
        }
        g_cur += seg.nG;
      }
      est_panel_bytes += (size_t)pb.batch_G * NW * sizeof(double);
      if (!pb.same_A1)
        est_panel_bytes += (size_t)pb.batch_G * NW1 * sizeof(double);
    }
  }

  if (est_panel_bytes <= LFC_MAX_PANEL_CACHE_BYTES) {
    for (size_t i = 0;
         i + 1 < cache->panel_plans.size() &&
         cache->total_panel_bytes + est_panel_bytes > LFC_MAX_PANEL_CACHE_BYTES;
         i++) {
      LFCPanelPlan& old = cache->panel_plans[i];
      if (old.panels_cached) {
        for (auto& opb : old.batches) {
          std::vector<double>().swap(opb.A_batch);
          std::vector<double>().swap(opb.A1_batch);
        }
        cache->total_panel_bytes -= old.panel_bytes;
        old.panel_bytes = 0;
        old.panels_cached = false;
      }
    }
    for (size_t i = 0;
         i < cache->gamma_panel_plans.size() &&
         cache->total_panel_bytes + est_panel_bytes > LFC_MAX_PANEL_CACHE_BYTES;
         i++) {
      LFCGammaPanelPlan& old = cache->gamma_panel_plans[i];
      if (old.panels_cached) {
        for (auto& ogb : old.batches) {
          std::vector<double>().swap(ogb.A_fold);
          std::vector<double>().swap(ogb.A1_fold);
        }
        cache->total_panel_bytes -= old.panel_bytes;
        old.panel_bytes = 0;
        old.panels_cached = false;
      }
    }

    if (cache->total_panel_bytes + est_panel_bytes <= LFC_MAX_PANEL_CACHE_BYTES) {
      for (auto& pb : pplan.batches) {
        if (pb.NW <= 0 || pb.NW1 <= 0)
          continue;
        const int K = pb.batch_G;
        pb.A_batch.assign((size_t)K * pb.NW, 0.0);
        if (!pb.same_A1)
          pb.A1_batch.assign((size_t)K * pb.NW1, 0.0);
        for (const auto& sm : pb.seg_meta) {
          for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
            const LFCItemCopyMeta& im = pb.item_meta[idx];
            for (int g = 0; g < sm.nG; g++) {
              std::memcpy(
                  pb.A_batch.data() + (size_t)(sm.g_cur + g) * pb.NW + im.c2,
                  im.A_gm + (size_t)g * im.nm,
                  (size_t)im.nm * sizeof(double));
            }
            if (!pb.same_A1 && im.r1 >= 0) {
              for (int g = 0; g < sm.nG; g++) {
                std::memcpy(
                    pb.A1_batch.data() + (size_t)(sm.g_cur + g) * pb.NW1 + im.r1,
                    im.A_gm + (size_t)g * im.nm + im.m1s,
                    (size_t)im.nm1p * sizeof(double));
              }
            }
          }
        }
      }
      pplan.panels_cached = true;
      pplan.panel_bytes = est_panel_bytes;
      cache->total_panel_bytes += est_panel_bytes;
    }
  }

  return pplan;
}

static const LFCGammaPanelPlan& get_or_build_gamma_panel_plan(
    LFCObject* lfc, int B_G, int MAX_NW,
    const uint8_t* has_row_W, int Mstart, int Mstop, int nM_i)
{
  const LFCBatchPlanKey key{B_G, MAX_NW, Mstart, Mstop, has_row_W != nullptr};
  if (!lfc->plan_cache)
    lfc->plan_cache = new LFCPlanCache();
  LFCPlanCache* cache = lfc->plan_cache;

  for (size_t i = 0; i < cache->gamma_panel_plans.size(); i++) {
    if (cache->gamma_panel_plans[i].key == key) {
      if (i + 1 < cache->gamma_panel_plans.size()) {
        LFCGammaPanelPlan found = std::move(cache->gamma_panel_plans[i]);
        cache->gamma_panel_plans.erase(
            cache->gamma_panel_plans.begin() + (ptrdiff_t)i);
        cache->gamma_panel_plans.push_back(std::move(found));
      }
      return cache->gamma_panel_plans.back();
    }
  }

  const LFCBatchPlan& bplan = get_or_build_batch_plan(
      lfc, B_G, MAX_NW, has_row_W, Mstart, Mstop);
  const LFVolume* vol_W = lfc->volume_W;

  if (cache->gamma_panel_plans.size() >= 4) {
    cache->total_panel_bytes -= cache->gamma_panel_plans.front().panel_bytes;
    cache->gamma_panel_plans.pop_front();
  }

  cache->gamma_panel_plans.emplace_back();
  LFCGammaPanelPlan& gplan = cache->gamma_panel_plans.back();
  gplan.key = key;
  gplan.batches.resize(bplan.batches.size());

  LFCThreadWS ws;
  std::vector<int> perm, inv_perm;
  size_t est_panel_bytes = 0;

  for (size_t b = 0; b < bplan.batches.size(); b++) {
    const LFCBatchDesc& batch = bplan.batches[b];
    LFCGammaPanelBatch& gb = gplan.batches[b];
    gb.batch_G = batch.batch_G;
    gb.seg_beg = batch.seg_beg;
    gb.seg_end = batch.seg_end;

    int Nu_raw = 0, Nu1_raw = 0;
    fold_batch_items(batch, bplan.segs.data(), bplan.items.data(), vol_W,
                     nM_i, Mstart, Mstop, ws, Nu_raw, Nu1_raw);
    int nu = (int)ws.uniq_M.size();
    if (nu <= 0 || Nu1_raw <= 0 || Nu_raw <= 0) {
      gb.Nu = 0;
      gb.Nu1 = 0;
      gb.same_A1 = true;
      continue;
    }

    // Sort unique shells by (M, nm) so M1 > M2 => r1 > c2 and runs coalesce.
    perm.resize(nu);
    for (int u = 0; u < nu; u++)
      perm[u] = u;
    std::sort(perm.begin(), perm.end(), [&](int a, int b_u) {
      if (ws.uniq_M[a] != ws.uniq_M[b_u])
        return ws.uniq_M[a] < ws.uniq_M[b_u];
      return ws.uniq_nm[a] < ws.uniq_nm[b_u];
    });
    inv_perm.resize(nu);
    for (int new_u = 0; new_u < nu; new_u++)
      inv_perm[perm[new_u]] = new_u;

    gb.shells.resize(nu);
    int Nu = 0, Nu1 = 0;
    bool all_same = true;
    for (int new_u = 0; new_u < nu; new_u++) {
      int old_u = perm[new_u];
      int M = ws.uniq_M[old_u];
      int nm = ws.uniq_nm[old_u];
      int M1p = ws.uniq_M1p[old_u];
      int nm1p = ws.uniq_nm1p[old_u];
      int col = Nu;
      Nu += nm;
      if (!gb.col_runs.empty() &&
          gb.col_runs.back().M_beg + gb.col_runs.back().len == M &&
          gb.col_runs.back().panel_off + gb.col_runs.back().len == col) {
        gb.col_runs.back().len += nm;
      } else {
        gb.col_runs.push_back({M, nm, col});
      }
      int r1 = -1;
      int m1s = M1p - M;
      if (nm1p > 0) {
        r1 = Nu1;
        Nu1 += nm1p;
        if (!gb.row_runs.empty() &&
            gb.row_runs.back().M_beg + gb.row_runs.back().len == M1p &&
            gb.row_runs.back().panel_off + gb.row_runs.back().len == r1) {
          gb.row_runs.back().len += nm1p;
        } else {
          gb.row_runs.push_back({M1p, nm1p, r1});
        }
        if (r1 != col || m1s != 0 || nm1p != nm)
          all_same = false;
      } else {
        all_same = false;
      }
      gb.shells[new_u] = {M, nm, col, M1p, nm1p, r1, m1s};
    }

    gb.Nu = Nu;
    gb.Nu1 = Nu1;
    gb.same_A1 = all_same && (Nu == Nu1);

    gb.seg_spans.reserve((size_t)(batch.seg_end - batch.seg_beg));
    int g_cur = 0;
    for (int s = batch.seg_beg; s < batch.seg_end; s++) {
      const LFCSegRef& seg = bplan.segs[s];
      gb.seg_spans.push_back({g_cur, seg.nG, seg.Ga});
      g_cur += seg.nG;
    }

    gb.item_u.resize(ws.item_u.size());
    for (size_t i = 0; i < ws.item_u.size(); i++)
      gb.item_u[i] = inv_perm[ws.item_u[i]];

    est_panel_bytes += (size_t)gb.batch_G * Nu * sizeof(double);
    if (!gb.same_A1)
      est_panel_bytes += (size_t)gb.batch_G * Nu1 * sizeof(double);
  }

  if (est_panel_bytes <= LFC_MAX_PANEL_CACHE_BYTES) {
    for (size_t i = 0;
         i < cache->panel_plans.size() &&
         cache->total_panel_bytes + est_panel_bytes > LFC_MAX_PANEL_CACHE_BYTES;
         i++) {
      LFCPanelPlan& old = cache->panel_plans[i];
      if (old.panels_cached) {
        for (auto& opb : old.batches) {
          std::vector<double>().swap(opb.A_batch);
          std::vector<double>().swap(opb.A1_batch);
        }
        cache->total_panel_bytes -= old.panel_bytes;
        old.panel_bytes = 0;
        old.panels_cached = false;
      }
    }
    for (size_t i = 0;
         i + 1 < cache->gamma_panel_plans.size() &&
         cache->total_panel_bytes + est_panel_bytes > LFC_MAX_PANEL_CACHE_BYTES;
         i++) {
      LFCGammaPanelPlan& old = cache->gamma_panel_plans[i];
      if (old.panels_cached) {
        for (auto& ogb : old.batches) {
          std::vector<double>().swap(ogb.A_fold);
          std::vector<double>().swap(ogb.A1_fold);
        }
        cache->total_panel_bytes -= old.panel_bytes;
        old.panel_bytes = 0;
        old.panels_cached = false;
      }
    }

    if (cache->total_panel_bytes + est_panel_bytes <= LFC_MAX_PANEL_CACHE_BYTES) {
      for (auto& gb : gplan.batches) {
        if (gb.Nu <= 0 || gb.Nu1 <= 0)
          continue;
        const int K = gb.batch_G;
        gb.A_fold.assign((size_t)K * gb.Nu, 0.0);
        int base_item = (gb.seg_beg < gb.seg_end)
            ? bplan.segs[gb.seg_beg].item_off : 0;
        int g_cur = 0;
        for (int s = gb.seg_beg; s < gb.seg_end; s++) {
          const LFCSegRef& seg = bplan.segs[s];
          for (int k = 0; k < seg.ni; k++) {
            int it_idx = seg.item_off + k;
            int u = gb.item_u[it_idx - base_item];
            const LFCGammaShell& sh = gb.shells[u];
            const double* A_gm = bplan.items[it_idx].A_gm;
            for (int g = 0; g < seg.nG; g++) {
              double* dst = gb.A_fold.data() + (size_t)(g_cur + g) * gb.Nu + sh.col;
              const double* src = A_gm + (size_t)g * sh.nm;
              for (int m = 0; m < sh.nm; m++)
                dst[m] += src[m];
            }
          }
          g_cur += seg.nG;
        }
        if (!gb.same_A1) {
          gb.A1_fold.resize((size_t)K * gb.Nu1);
          for (const auto& sh : gb.shells) {
            if (sh.nm1p <= 0)
              continue;
            for (int g = 0; g < K; g++) {
              std::memcpy(
                  gb.A1_fold.data() + (size_t)g * gb.Nu1 + sh.r1,
                  gb.A_fold.data() + (size_t)g * gb.Nu + sh.col + sh.m1s,
                  (size_t)sh.nm1p * sizeof(double));
            }
          }
        }
      }
      gplan.panels_cached = true;
      gplan.panel_bytes = est_panel_bytes;
      cache->total_panel_bytes += est_panel_bytes;
    }
  }

  return gplan;
}

static inline void lfc_lock_x_row_range(
    LFCLock* locks, int nl, int x, int M_beg, int nm_len, bool acquire)
{
  if (!locks || nm_len <= 0 || nl <= 0)
    return;
  int b0 = M_beg >> 4;
  int b1 = (M_beg + nm_len - 1) >> 4;
  const uint32_t xhash = (uint32_t)x * 2654435761u;
  if (b0 == b1) {
    int idx = (int)((xhash + (uint32_t)b0) % (uint32_t)nl);
    if (acquire)
      lfc_lock_set(&locks[idx]);
    else
      lfc_lock_unset(&locks[idx]);
    return;
  }
  int n_b = std::min(b1 - b0 + 1, nl);
  int idxs_s[256];
  std::vector<int> idxs_v;
  int* idxs = idxs_s;
  if (n_b > 256) {
    idxs_v.resize(n_b);
    idxs = idxs_v.data();
  }
  for (int i = 0; i < n_b; i++)
    idxs[i] = (int)((xhash + (uint32_t)(b0 + i)) % (uint32_t)nl);
  std::sort(idxs, idxs + n_b);
  int uniq = (int)(std::unique(idxs, idxs + n_b) - idxs);
  if (acquire) {
    for (int i = 0; i < uniq; i++)
      lfc_lock_set(&locks[idxs[i]]);
  } else {
    for (int i = uniq - 1; i >= 0; i--)
      lfc_lock_unset(&locks[idxs[i]]);
  }
}

static inline void lfc_lock_row_range(
    LFCLock* locks, int nl, int M_beg, int nm_len, bool acquire)
{
  lfc_lock_x_row_range(locks, nl, 0, M_beg, nm_len, acquire);
}
#endif

PyObject* calculate_potential_matrix(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* vt_G_obj;
  PyArrayObject* Vt_MM_obj;
  int k;
  int Mstart;
  int Mstop;

  if (!PyArg_ParseTuple(args, "OOiii", &vt_G_obj, &Vt_MM_obj, &k,
                        &Mstart, &Mstop))
    return NULL;

  const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);

  npy_intp nM = PyArray_DIMS(Vt_MM_obj)[1];
  if (Mstop <= Mstart || nM <= 0)
    Py_RETURN_NONE;
  int Mloc = Mstop - Mstart;
  double dv = lfc->dv;
  double* work_gm = lfc->work_gm;
  const bool bloch = lfc->bloch_boundary_conditions;
  const int k_arg = bloch ? k : -1;

#ifndef GPAW_WITHOUT_BLAS
  if (nM <= INT32_MAX) {
    std::vector<uint8_t> has_row_W(lfc->nW, 0);
    for (int W = 0; W < lfc->nW; W++) {
      int M = lfc->volume_W[W].M;
      int nm = lfc->volume_W[W].nm;
      has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
    }

    const LFVolume* vol_W = lfc->volume_W;
    int nM_i = (int)nM;

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    const int B_G = 64;
    const int MAX_NW = 512;

    if (!bloch) {
      const LFCGammaPanelPlan& gplan = get_or_build_gamma_panel_plan(
          lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop, nM_i);
      const LFCBatchPlan* bplan_ptr = gplan.panels_cached
          ? nullptr
          : &get_or_build_batch_plan(
                lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop);
      double* Vt_MM = (double*)PyArray_DATA(Vt_MM_obj);

      auto process_gamma_pot_batch = [&](const LFCGammaPanelBatch& gb,
                                         LFCThreadWS& ws,
                                         LFCLock* row_locks, int nlocks) {
        const int Nu = gb.Nu;
        const int Nu1 = gb.Nu1;
        if (Nu <= 0 || Nu1 <= 0)
          return;
        const int K = gb.batch_G;
        const double* A_ptr = nullptr;
        const double* A1_ptr = nullptr;

        if (gplan.panels_cached) {
          A_ptr = gb.A_fold.data();
          A1_ptr = gb.same_A1 ? A_ptr : gb.A1_fold.data();
        } else {
          ws.A_fold.assign((size_t)K * Nu, 0.0);
          const auto& segs = bplan_ptr->segs;
          const auto& items = bplan_ptr->items;
          int base_item = (gb.seg_beg < gb.seg_end)
              ? segs[gb.seg_beg].item_off : 0;
          int g_cur = 0;
          for (int s = gb.seg_beg; s < gb.seg_end; s++) {
            const LFCSegRef& seg = segs[s];
            for (int k_i = 0; k_i < seg.ni; k_i++) {
              int it_idx = seg.item_off + k_i;
              int u = gb.item_u[it_idx - base_item];
              const LFCGammaShell& sh = gb.shells[u];
              const double* A_gm = items[it_idx].A_gm;
              for (int g = 0; g < seg.nG; g++) {
                double* dst = ws.A_fold.data() + (size_t)(g_cur + g) * Nu + sh.col;
                const double* src = A_gm + (size_t)g * sh.nm;
                for (int m = 0; m < sh.nm; m++)
                  dst[m] += src[m];
              }
            }
            g_cur += seg.nG;
          }
          A_ptr = ws.A_fold.data();
          if (gb.same_A1) {
            A1_ptr = A_ptr;
          } else {
            ws.A1_fold.resize((size_t)K * Nu1);
            for (const auto& sh : gb.shells) {
              if (sh.nm1p <= 0)
                continue;
              for (int g = 0; g < K; g++) {
                std::memcpy(
                    ws.A1_fold.data() + (size_t)g * Nu1 + sh.r1,
                    A_ptr + (size_t)g * Nu + sh.col + sh.m1s,
                    (size_t)sh.nm1p * sizeof(double));
              }
            }
            A1_ptr = ws.A1_fold.data();
          }
        }

        ws.B_buf.resize((size_t)Nu1 * Nu);
        bool used_syrk = false;

        if (gb.same_A1 && Nu >= 16) {
          int K_pos = 0, K_neg = 0;
          bool all_finite = true;
          for (const auto& sp : gb.seg_spans) {
            for (int g = 0; g < sp.nG; g++) {
              double v = vt_G[sp.Ga + g] * dv;
              if (!std::isfinite(v)) {
                all_finite = false;
                break;
              }
              if (v > 0.0)
                K_pos++;
              else if (v < 0.0)
                K_neg++;
            }
            if (!all_finite)
              break;
          }
          if (all_finite) {
            if (K_pos == 0 && K_neg == 0)
              return;
            used_syrk = true;
            double beta = 0.0;
            if (K_pos > 0) {
              ws.W_buf.resize((size_t)K_pos * Nu);
              int p = 0;
              for (const auto& sp : gb.seg_spans) {
                for (int g = 0; g < sp.nG; g++) {
                  double v = vt_G[sp.Ga + g] * dv;
                  if (v > 0.0) {
                    double sv = std::sqrt(v);
                    const double* src = A_ptr + (size_t)(sp.g_cur + g) * Nu;
                    double* dst = ws.W_buf.data() + (size_t)p * Nu;
                    for (int c = 0; c < Nu; c++)
                      dst[c] = sv * src[c];
                    p++;
                  }
                }
              }
              double one = 1.0;
              dsyrk_("U", "N", const_cast<int*>(&Nu), &K_pos, &one,
                     ws.W_buf.data(), const_cast<int*>(&Nu),
                     &beta, ws.B_buf.data(), const_cast<int*>(&Nu));
              beta = 1.0;
            }
            if (K_neg > 0) {
              ws.W_buf.resize((size_t)K_neg * Nu);
              int p = 0;
              for (const auto& sp : gb.seg_spans) {
                for (int g = 0; g < sp.nG; g++) {
                  double v = vt_G[sp.Ga + g] * dv;
                  if (v < 0.0) {
                    double sv = std::sqrt(-v);
                    const double* src = A_ptr + (size_t)(sp.g_cur + g) * Nu;
                    double* dst = ws.W_buf.data() + (size_t)p * Nu;
                    for (int c = 0; c < Nu; c++)
                      dst[c] = sv * src[c];
                    p++;
                  }
                }
              }
              double minus_one = -1.0;
              dsyrk_("U", "N", const_cast<int*>(&Nu), &K_neg, &minus_one,
                     ws.W_buf.data(), const_cast<int*>(&Nu),
                     &beta, ws.B_buf.data(), const_cast<int*>(&Nu));
            }
          }
        }

        if (!used_syrk) {
          ws.W_buf.resize((size_t)K * Nu1);
          for (const auto& sp : gb.seg_spans) {
            for (int g = 0; g < sp.nG; g++) {
              double vtdv = vt_G[sp.Ga + g] * dv;
              const double* src = A1_ptr + (size_t)(sp.g_cur + g) * Nu1;
              double* dst = ws.W_buf.data() + (size_t)(sp.g_cur + g) * Nu1;
              for (int m1 = 0; m1 < Nu1; m1++)
                dst[m1] = vtdv * src[m1];
            }
          }
          double one = 1.0, zero = 0.0;
          dgemm_("N", "T", const_cast<int*>(&Nu), const_cast<int*>(&Nu1),
                 const_cast<int*>(&K), &one,
                 A_ptr, const_cast<int*>(&Nu),
                 ws.W_buf.data(), const_cast<int*>(&Nu1),
                 &zero, ws.B_buf.data(), const_cast<int*>(&Nu));
        }

        const int nu = (int)gb.shells.size();
        for (int u1 = 0; u1 < nu; u1++) {
          const LFCGammaShell& s1 = gb.shells[u1];
          if (s1.nm1p <= 0)
            continue;
          lfc_lock_row_range(row_locks, nlocks, s1.M1p, s1.nm1p, true);
          for (int u2 = 0; u2 < nu; u2++) {
            const LFCGammaShell& s2 = gb.shells[u2];
            if (s1.M < s2.M)
              break;
            double* Vt_mm = Vt_MM + (ptrdiff_t)(s1.M1p - Mstart) * nM + s2.M;
            if (used_syrk && s1.M == s2.M) {
              for (int m1 = 0; m1 < s1.nm1p; m1++) {
                double* dst = Vt_mm + (ptrdiff_t)m1 * nM;
                int r_idx = s1.r1 + m1;
                for (int m2 = 0; m2 < s2.nm; m2++) {
                  int c_idx = s2.col + m2;
                  int rr = (r_idx >= c_idx) ? r_idx : c_idx;
                  int cc = (r_idx >= c_idx) ? c_idx : r_idx;
                  dst[m2] += ws.B_buf[(size_t)rr * Nu + cc];
                }
              }
            } else {
              const double* B_mm = ws.B_buf.data() + (size_t)s1.r1 * Nu + s2.col;
              for (int m1 = 0; m1 < s1.nm1p; m1++) {
                double* dst = Vt_mm + (ptrdiff_t)m1 * nM;
                const double* src = B_mm + (size_t)m1 * Nu;
                for (int m2 = 0; m2 < s2.nm; m2++)
                  dst[m2] += src[m2];
              }
            }
          }
          lfc_lock_row_range(row_locks, nlocks, s1.M1p, s1.nm1p, false);
        }
      };

      int nb = (int)gplan.batches.size();
      if (nb > 0) {
        if (max_threads <= 1 || lfc->nB < 16) {
          LFCThreadWS ws;
          for (int b = 0; b < nb; b++)
            process_gamma_pot_batch(gplan.batches[b], ws, nullptr, 0);
        } else {
#ifdef _OPENMP
          const int nlocks = 1024;
          std::vector<LFCLock> row_locks(nlocks);
          for (int l = 0; l < nlocks; l++)
            lfc_lock_init(&row_locks[l]);
          #pragma omp parallel
          {
            LFCThreadWS ws;
            #pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < nb; b++)
              process_gamma_pot_batch(gplan.batches[b], ws, row_locks.data(), nlocks);
          }
          for (int l = 0; l < nlocks; l++)
            lfc_lock_destroy(&row_locks[l]);
#else
          LFCThreadWS ws;
          for (int b = 0; b < nb; b++)
            process_gamma_pot_batch(gplan.batches[b], ws, nullptr, 0);
#endif
        }
      }
      (void)k_arg;
      (void)Mloc;
      (void)work_gm;
      Py_RETURN_NONE;
    }

    if (nM <= 320 && max_threads <= 1) {
      std::vector<int> shell_M, shell_nm, shell_M1p, shell_nm1p;
      build_unique_shells(lfc->nW, lfc->volume_W, Mstart, Mstop,
                          shell_M, shell_nm, shell_M1p, shell_nm1p);
      int B_G_dense = std::max(32, std::min(128, 16384 / std::max(1, nM_i)));
      if (!bloch) {
        double* Vt_MM = (double*)PyArray_DATA(Vt_MM_obj);
        std::vector<double> Phi_buf((size_t)B_G_dense * nM_i);
        std::vector<double> W_batch((size_t)B_G_dense * Mloc);
        std::vector<double> B_MM((size_t)Mloc * nM_i, 0.0);
        int batch_len = 0;
        auto flush_pot_real = [&]() {
          if (batch_len == 0)
            return;
          double one = 1.0;
          int K = batch_len;
          dgemm_("N", "T", &nM_i, &Mloc, &K, &one,
                 Phi_buf.data(), &nM_i,
                 W_batch.data(), &Mloc,
                 &one, B_MM.data(), &nM_i);
          batch_len = 0;
        };
        GRID_LOOP_START(lfc, -1, 0) {
          int g_off = 0;
          while (g_off < nG) {
            if (batch_len == B_G_dense)
              flush_pot_real();
            int chunk = std::min(nG - g_off, B_G_dense - batch_len);
            std::memset(Phi_buf.data() + (size_t)batch_len * nM_i, 0,
                        (size_t)chunk * nM_i * sizeof(double));
            for (int i = 0; i < ni; i++) {
              LFVolume* v = volume_i[i];
              int M = v->M;
              int nm = v->nm;
              const double* A_gm = v->A_gm + (size_t)g_off * nm;
              for (int g = 0; g < chunk; g++) {
                double* dst = Phi_buf.data() + (size_t)(batch_len + g) * nM_i + M;
                const double* src = A_gm + (size_t)g * nm;
                for (int m = 0; m < nm; m++)
                  dst[m] += src[m];
              }
            }
            for (int g = 0; g < chunk; g++) {
              double vtdv = vt_G[Ga + g_off + g] * dv;
              const double* src = Phi_buf.data() + (size_t)(batch_len + g) * nM_i + Mstart;
              double* dst = W_batch.data() + (size_t)(batch_len + g) * Mloc;
              for (int m = 0; m < Mloc; m++)
                dst[m] = vtdv * src[m];
            }
            batch_len += chunk;
            g_off += chunk;
          }
        }
        GRID_LOOP_STOP(lfc, -1, 0);
        flush_pot_real();
        size_t ns = shell_M.size();
        for (size_t s1 = 0; s1 < ns; s1++) {
          int nm1p = shell_nm1p[s1];
          if (nm1p <= 0)
            continue;
          int M1 = shell_M[s1];
          int M1p = shell_M1p[s1];
          for (size_t s2 = 0; s2 < ns; s2++) {
            int M2 = shell_M[s2];
            if (M1 >= M2) {
              int nm2 = shell_nm[s2];
              double* Vt_mm = Vt_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
              const double* B_mm = B_MM.data() + (size_t)(M1p - Mstart) * nM_i + M2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                double* dst = Vt_mm + (ptrdiff_t)m1 * nM;
                const double* src = B_mm + (size_t)m1 * nM_i;
                for (int m2 = 0; m2 < nm2; m2++)
                  dst[m2] += src[m2];
              }
            }
          }
        }
      } else {
        double_complex* Vt_MM = (double_complex*)PyArray_DATA(Vt_MM_obj);
        std::vector<double_complex> Phi_c((size_t)B_G_dense * nM_i);
        std::vector<double_complex> W_c((size_t)B_G_dense * Mloc);
        std::vector<double_complex> B_MM((size_t)Mloc * nM_i, double_complex(0.0, 0.0));
        int batch_len = 0;
        auto flush_pot_complex = [&]() {
          if (batch_len == 0)
            return;
          double_complex one(1.0, 0.0);
          int K = batch_len;
          myzgemm("N", "T", &nM_i, &Mloc, &K, &one,
                  Phi_c.data(), &nM_i,
                  W_c.data(), &Mloc,
                  &one, B_MM.data(), &nM_i);
          batch_len = 0;
        };
        GRID_LOOP_START(lfc, k, 0) {
          int g_off = 0;
          while (g_off < nG) {
            if (batch_len == B_G_dense)
              flush_pot_complex();
            int chunk = std::min(nG - g_off, B_G_dense - batch_len);
            std::memset(reinterpret_cast<double*>(Phi_c.data() + (size_t)batch_len * nM_i), 0,
                        2 * (size_t)chunk * nM_i * sizeof(double));
            for (int i = 0; i < ni; i++) {
              LFVolume* v = volume_i[i];
              int M = v->M;
              int nm = v->nm;
              double pr = creal(phase_i[i]);
              double pi = cimag(phase_i[i]);
              const double* A_gm = v->A_gm + (size_t)g_off * nm;
              for (int g = 0; g < chunk; g++) {
                double* dst = reinterpret_cast<double*>(
                    Phi_c.data() + (size_t)(batch_len + g) * nM_i + M);
                const double* src = A_gm + (size_t)g * nm;
                for (int m = 0; m < nm; m++) {
                  double a = src[m];
                  dst[2 * m] += pr * a;
                  dst[2 * m + 1] += pi * a;
                }
              }
            }
            for (int g = 0; g < chunk; g++) {
              double vtdv = vt_G[Ga + g_off + g] * dv;
              const double* src = reinterpret_cast<const double*>(
                  Phi_c.data() + (size_t)(batch_len + g) * nM_i + Mstart);
              double* dst = reinterpret_cast<double*>(
                  W_c.data() + (size_t)(batch_len + g) * Mloc);
              for (int m = 0; m < Mloc; m++) {
                dst[2 * m] = vtdv * src[2 * m];
                dst[2 * m + 1] = -vtdv * src[2 * m + 1];
              }
            }
            batch_len += chunk;
            g_off += chunk;
          }
        }
        GRID_LOOP_STOP(lfc, k, 0);
        flush_pot_complex();
        size_t ns = shell_M.size();
        for (size_t s1 = 0; s1 < ns; s1++) {
          int nm1p = shell_nm1p[s1];
          if (nm1p <= 0)
            continue;
          int M1 = shell_M[s1];
          int M1p = shell_M1p[s1];
          for (size_t s2 = 0; s2 < ns; s2++) {
            int M2 = shell_M[s2];
            if (M1 >= M2) {
              int nm2 = shell_nm[s2];
              double_complex* Vt_mm = Vt_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
              const double_complex* B_mm = B_MM.data() + (size_t)(M1p - Mstart) * nM_i + M2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                double_complex* dst = Vt_mm + (ptrdiff_t)m1 * nM;
                const double_complex* src = B_mm + (size_t)m1 * nM_i;
                for (int m2 = 0; m2 < nm2; m2++)
                  dst[m2] += src[m2];
              }
            }
          }
        }
      }
      (void)work_gm;
      Py_RETURN_NONE;
    }

    const LFCBatchPlan& plan = get_or_build_batch_plan(
        lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop);
    const std::vector<LFCSegRef>& segs = plan.segs;
    const std::vector<LFCSegItem>& items = plan.items;
    const std::vector<LFCBatchDesc>& batches = plan.batches;
    const double_complex* phase_W = bloch ? (lfc->phase_kW + k * lfc->nW) : nullptr;

    auto process_pot_batch = [&](const LFCBatchDesc& batch, LFCThreadWS& ws,
                                 void* vt_dst, LFCLock* row_locks, int nlocks) {
      int Nu = 0, Nu1 = 0;
      fold_batch_items(batch, segs.data(), items.data(), vol_W,
                       nM_i, Mstart, Mstop, ws, Nu, Nu1);
      if (Nu1 <= 0 || Nu <= 0)
        return;
      int nu = (int)ws.uniq_M.size();
      int K = batch.batch_G;

      if (!bloch) {
        pack_A_fold_real(batch, segs.data(), items.data(), ws, Nu);
        ws.W_buf.resize((size_t)K * Nu1);
        int g_cur = 0;
        for (int s = batch.seg_beg; s < batch.seg_end; s++) {
          const LFCSegRef& seg = segs[s];
          for (int g = 0; g < seg.nG; g++) {
            double vtdv = vt_G[seg.Ga + g] * dv;
            const double* a_row = ws.A_fold.data() + (size_t)(g_cur + g) * Nu;
            double* w_row = ws.W_buf.data() + (size_t)(g_cur + g) * Nu1;
            for (int u = 0; u < nu; u++) {
              int nm1p = ws.uniq_nm1p[u];
              if (nm1p <= 0)
                continue;
              int col = ws.uniq_col[u];
              int r1 = ws.uniq_r1[u];
              int m1s = ws.uniq_M1p[u] - ws.uniq_M[u];
              const double* src = a_row + col + m1s;
              double* dst = w_row + r1;
              for (int m1 = 0; m1 < nm1p; m1++)
                dst[m1] = vtdv * src[m1];
            }
          }
          g_cur += seg.nG;
        }
        ws.B_buf.resize((size_t)Nu1 * Nu);
        double one = 1.0, zero = 0.0;
        dgemm_("N", "T", &Nu, &Nu1, &K, &one,
               ws.A_fold.data(), &Nu,
               ws.W_buf.data(), &Nu1,
               &zero, ws.B_buf.data(), &Nu);

        double* Vt_MM = static_cast<double*>(vt_dst);
        for (int u1 = 0; u1 < nu; u1++) {
          int nm1p = ws.uniq_nm1p[u1];
          if (nm1p <= 0)
            continue;
          int M1 = ws.uniq_M[u1];
          int M1p = ws.uniq_M1p[u1];
          int r1 = ws.uniq_r1[u1];
          lfc_lock_row_range(row_locks, nlocks, M1p, nm1p, true);
          for (int u2 = 0; u2 < nu; u2++) {
            int M2 = ws.uniq_M[u2];
            if (M1 >= M2) {
              int nm2 = ws.uniq_nm[u2];
              int c2 = ws.uniq_col[u2];
              double* Vt_mm = Vt_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
              const double* B_mm = ws.B_buf.data() + (size_t)r1 * Nu + c2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                double* dst = Vt_mm + (ptrdiff_t)m1 * nM;
                const double* src = B_mm + (size_t)m1 * Nu;
                for (int m2 = 0; m2 < nm2; m2++)
                  dst[m2] += src[m2];
              }
            }
          }
          lfc_lock_row_range(row_locks, nlocks, M1p, nm1p, false);
        }
      } else {
        pack_A_fold_complex(batch, segs.data(), items.data(), phase_W, ws, Nu);
        int TwoNu = 2 * Nu;
        int TwoNu1 = 2 * Nu1;
        ws.W_buf.resize((size_t)K * TwoNu1);
        int g_cur = 0;
        for (int s = batch.seg_beg; s < batch.seg_end; s++) {
          const LFCSegRef& seg = segs[s];
          for (int g = 0; g < seg.nG; g++) {
            double vtdv = vt_G[seg.Ga + g] * dv;
            const double* ar_row = ws.A_fold.data() + (size_t)(g_cur + g) * TwoNu;
            const double* ai_row = ar_row + Nu;
            double* wr_row = ws.W_buf.data() + (size_t)(g_cur + g) * TwoNu1;
            double* wi_row = wr_row + Nu1;
            for (int u = 0; u < nu; u++) {
              int nm1p = ws.uniq_nm1p[u];
              if (nm1p <= 0)
                continue;
              int col = ws.uniq_col[u];
              int r1 = ws.uniq_r1[u];
              int m1s = ws.uniq_M1p[u] - ws.uniq_M[u];
              const double* sr = ar_row + col + m1s;
              const double* si = ai_row + col + m1s;
              double* dr = wr_row + r1;
              double* di = wi_row + r1;
              for (int m1 = 0; m1 < nm1p; m1++) {
                dr[m1] = vtdv * sr[m1];
                di[m1] = vtdv * si[m1];
              }
            }
          }
          g_cur += seg.nG;
        }
        ws.B_buf.resize((size_t)TwoNu1 * TwoNu);
        double one = 1.0, zero = 0.0;
        dgemm_("N", "T", &TwoNu, &TwoNu1, &K, &one,
               ws.A_fold.data(), &TwoNu,
               ws.W_buf.data(), &TwoNu1,
               &zero, ws.B_buf.data(), &TwoNu);

        double_complex* Vt_MM = static_cast<double_complex*>(vt_dst);
        for (int u1 = 0; u1 < nu; u1++) {
          int nm1p = ws.uniq_nm1p[u1];
          if (nm1p <= 0)
            continue;
          int M1 = ws.uniq_M[u1];
          int M1p = ws.uniq_M1p[u1];
          int r1 = ws.uniq_r1[u1];
          lfc_lock_row_range(row_locks, nlocks, M1p, nm1p, true);
          for (int u2 = 0; u2 < nu; u2++) {
            int M2 = ws.uniq_M[u2];
            if (M1 >= M2) {
              int nm2 = ws.uniq_nm[u2];
              int c2 = ws.uniq_col[u2];
              double_complex* Vt_mm = Vt_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
              const double* B_rr = ws.B_buf.data() + (size_t)r1 * TwoNu + c2;
              const double* B_ri = B_rr + Nu;
              const double* B_ir = ws.B_buf.data() + (size_t)(Nu1 + r1) * TwoNu + c2;
              const double* B_ii = B_ir + Nu;
              for (int m1 = 0; m1 < nm1p; m1++) {
                double_complex* dst = Vt_mm + (ptrdiff_t)m1 * nM;
                const double* rr = B_rr + (size_t)m1 * TwoNu;
                const double* ri = B_ri + (size_t)m1 * TwoNu;
                const double* ir = B_ir + (size_t)m1 * TwoNu;
                const double* ii = B_ii + (size_t)m1 * TwoNu;
                for (int m2 = 0; m2 < nm2; m2++) {
                  dst[m2] += double_complex(rr[m2] + ii[m2], ri[m2] - ir[m2]);
                }
              }
            }
          }
          lfc_lock_row_range(row_locks, nlocks, M1p, nm1p, false);
        }
      }
    };

    void* vt_data = PyArray_DATA(Vt_MM_obj);
    int nb = (int)batches.size();
    if (nb > 0) {
      if (max_threads <= 1 || lfc->nB < 16) {
        LFCThreadWS ws;
        for (int b = 0; b < nb; b++)
          process_pot_batch(batches[b], ws, vt_data, nullptr, 0);
      } else {
#ifdef _OPENMP
        const int nlocks = 1024;
        std::vector<LFCLock> row_locks(nlocks);
        for (int l = 0; l < nlocks; l++)
          lfc_lock_init(&row_locks[l]);
        #pragma omp parallel
        {
          LFCThreadWS ws;
          #pragma omp for schedule(dynamic, 1)
          for (int b = 0; b < nb; b++)
            process_pot_batch(batches[b], ws, vt_data, row_locks.data(), nlocks);
        }
        for (int l = 0; l < nlocks; l++)
          lfc_lock_destroy(&row_locks[l]);
#else
        LFCThreadWS ws;
        for (int b = 0; b < nb; b++)
          process_pot_batch(batches[b], ws, vt_data, nullptr, 0);
#endif
      }
    }
    (void)k_arg;
    (void)Mloc;
    (void)work_gm;
    Py_RETURN_NONE;
  }
#endif

  if (!bloch) {
    double* Vt_MM = (double*)PyArray_DATA(Vt_MM_obj);
    GRID_LOOP_START(lfc, -1, 0) {
      for (int i1 = 0; i1 < ni; i1++) {
        LFVolume* v1 = volume_i[i1];
        int M1 = v1->M;
        int nm1 = v1->nm;
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm1, Mstop) - M1p;
        if (nm1p <= 0)
          continue;
        int gm = M1p - M1;
        int gm1 = 0;
        const double* A1_gm = v1->A_gm;
        for (int G = Ga; G < Gb; G++, gm += nm1 - nm1p) {
          double vtdv = vt_G[G] * dv;
          for (int m1 = 0; m1 < nm1p; m1++, gm1++, gm++)
            work_gm[gm1] = vtdv * A1_gm[gm];
        }
        for (int i2 = 0; i2 < ni; i2++) {
          LFVolume* v2 = volume_i[i2];
          int M2 = v2->M;
          if (M1 >= M2) {
            int nm2 = v2->nm;
            const double* A2_gm = v2->A_gm;
            double* Vt_mm = Vt_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
            for (int g = 0; g < nG; g++) {
              int gnm1 = g * nm1p;
              int gnm2 = g * nm2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                ptrdiff_t m1nM = (ptrdiff_t)m1 * nM;
                for (int m2 = 0; m2 < nm2; m2++)
                  Vt_mm[m2 + m1nM] += A2_gm[gnm2 + m2] * work_gm[gnm1 + m1];
              }
            }
          }
        }
      }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
  }
  else {
    double_complex* Vt_MM = (double_complex*)PyArray_DATA(Vt_MM_obj);
    GRID_LOOP_START(lfc, k, 0) {
      for (int i1 = 0; i1 < ni; i1++) {
        LFVolume* v1 = volume_i[i1];
        double_complex conjphase1 = conj(phase_i[i1]);
        int M1 = v1->M;
        int nm1 = v1->nm;
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm1, Mstop) - M1p;
        if (nm1p <= 0)
          continue;
        int gm = M1p - M1;
        int gm1 = 0;
        const double* A1_gm = v1->A_gm;
        for (int G = Ga; G < Gb; G++, gm += nm1 - nm1p) {
          double vtdv = vt_G[G] * dv;
          for (int m1 = 0; m1 < nm1p; m1++, gm1++, gm++)
            work_gm[gm1] = vtdv * A1_gm[gm];
        }
        for (int i2 = 0; i2 < ni; i2++) {
          LFVolume* v2 = volume_i[i2];
          const double* A2_gm = v2->A_gm;
          int M2 = v2->M;
          if (M1 >= M2) {
            int nm2 = v2->nm;
            double_complex phase = conjphase1 * phase_i[i2];
            double_complex* Vt_mm = Vt_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
            for (int g = 0; g < nG; g++) {
              int gnm1 = g * nm1p;
              int gnm2 = g * nm2;
              ptrdiff_t m1nM = 0;
              for (int m1 = 0; m1 < nm1p; m1++, m1nM += nM) {
                double_complex wphase = work_gm[gnm1 + m1] * phase;
                for (int m2 = 0; m2 < nm2; m2++) {
                  Vt_mm[m1nM + m2] += A2_gm[gnm2 + m2] * wphase;
                }
              }
            }
          }
        }
      }
    }
    GRID_LOOP_STOP(lfc, k, 0);
  }
  Py_RETURN_NONE;
}

PyObject* active_x_displacements(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* x_W_obj;
    int n_x;

    if (!PyArg_ParseTuple(args, "Oi", &x_W_obj, &n_x))
        return NULL;

    if (!PyArray_Check(x_W_obj) || !PyArray_ISCARRAY_RO(x_W_obj) ||
        PyArray_TYPE(x_W_obj) != NPY_INT) {
        PyErr_SetString(PyExc_TypeError,
                        "active_x_displacements expects contiguous intc x_W.");
        return NULL;
    }
    if (PyArray_NDIM(x_W_obj) != 1 || PyArray_SIZE(x_W_obj) < lfc->nW) {
        PyErr_SetString(PyExc_ValueError,
                        "active_x_displacements expects 1D x_W with length >= nW.");
        return NULL;
    }

    npy_intp dims[1] = {MAX(0, n_x)};
    PyArrayObject* mask_obj =
        (PyArrayObject*)PyArray_ZEROS(1, dims, NPY_INT, 0);
    if (!mask_obj)
        return NULL;
    if (n_x <= 0)
        return (PyObject*)mask_obj;

    const int* x_W = (const int*)PyArray_DATA(x_W_obj);
    int* mask = (int*)PyArray_DATA(mask_obj);
    mask[0] = 1;

    const int nW = lfc->nW;
    const int nB = lfc->nB;
    if (nW == 0 || nB == 0)
        return (PyObject*)mask_obj;

    const int* G_B = lfc->G_B;
    const int* W_B = lfc->W_B;

    int x_min = x_W[0];
    int x_max = x_W[0];
    for (int W = 1; W < nW; W++) {
        if (x_W[W] < x_min) x_min = x_W[W];
        if (x_W[W] > x_max) x_max = x_W[W];
    }
    ptrdiff_t span = (ptrdiff_t)x_max - (ptrdiff_t)x_min + 1;

    if (span <= 262144) {
        std::vector<int> count((size_t)span, 0);
        std::vector<int> pos((size_t)span, -1);
        std::vector<uint8_t> in_dirty((size_t)span, 0);
        std::vector<int> active_x;
        std::vector<int> dirty_x;
        active_x.reserve(64);
        dirty_x.reserve(64);

        int Ga = 0;
        for (int B = 0; B < nB; B++) {
            int Gb = G_B[B];
            if (Gb > Ga) {
                if (!dirty_x.empty()) {
                    const size_t n_act = active_x.size();
                    for (int xn : dirty_x) {
                        size_t idx = (size_t)((ptrdiff_t)xn - (ptrdiff_t)x_min);
                        in_dirty[idx] = 0;
                        if (count[idx] == 0)
                            continue;
                        for (size_t j = 0; j < n_act; j++) {
                            int xo = active_x[j];
                            ptrdiff_t d1 = (ptrdiff_t)xo - (ptrdiff_t)xn;
                            if (d1 >= 0 && d1 < n_x)
                                mask[d1] = 1;
                            ptrdiff_t d2 = (ptrdiff_t)xn - (ptrdiff_t)xo;
                            if (d2 >= 0 && d2 < n_x)
                                mask[d2] = 1;
                        }
                    }
                    dirty_x.clear();
                }
                Ga = Gb;
            }
            int Wnew = W_B[B];
            if (Wnew >= 0) {
                int x = x_W[Wnew];
                size_t idx = (size_t)((ptrdiff_t)x - (ptrdiff_t)x_min);
                if (count[idx] == 0) {
                    pos[idx] = (int)active_x.size();
                    active_x.push_back(x);
                    if (!in_dirty[idx]) {
                        in_dirty[idx] = 1;
                        dirty_x.push_back(x);
                    }
                }
                count[idx]++;
            } else {
                int Wold = -1 - Wnew;
                int x = x_W[Wold];
                size_t idx = (size_t)((ptrdiff_t)x - (ptrdiff_t)x_min);
                count[idx]--;
                if (count[idx] == 0) {
                    int p = pos[idx];
                    int last_x = active_x.back();
                    active_x[p] = last_x;
                    pos[(size_t)((ptrdiff_t)last_x - (ptrdiff_t)x_min)] = p;
                    active_x.pop_back();
                    pos[idx] = -1;
                }
            }
        }
    } else {
        std::unordered_map<int, int> count;
        std::unordered_map<int, int> pos;
        std::unordered_map<int, uint8_t> in_dirty;
        std::vector<int> active_x;
        std::vector<int> dirty_x;
        int Ga = 0;
        for (int B = 0; B < nB; B++) {
            int Gb = G_B[B];
            if (Gb > Ga) {
                if (!dirty_x.empty()) {
                    const size_t n_act = active_x.size();
                    for (int xn : dirty_x) {
                        in_dirty[xn] = 0;
                        if (count[xn] == 0)
                            continue;
                        for (size_t j = 0; j < n_act; j++) {
                            int xo = active_x[j];
                            ptrdiff_t d1 = (ptrdiff_t)xo - (ptrdiff_t)xn;
                            if (d1 >= 0 && d1 < n_x)
                                mask[d1] = 1;
                            ptrdiff_t d2 = (ptrdiff_t)xn - (ptrdiff_t)xo;
                            if (d2 >= 0 && d2 < n_x)
                                mask[d2] = 1;
                        }
                    }
                    dirty_x.clear();
                }
                Ga = Gb;
            }
            int Wnew = W_B[B];
            if (Wnew >= 0) {
                int x = x_W[Wnew];
                int& c = count[x];
                if (c == 0) {
                    pos[x] = (int)active_x.size();
                    active_x.push_back(x);
                    if (!in_dirty[x]) {
                        in_dirty[x] = 1;
                        dirty_x.push_back(x);
                    }
                }
                c++;
            } else {
                int Wold = -1 - Wnew;
                int x = x_W[Wold];
                int& c = count[x];
                c--;
                if (c == 0) {
                    int p = pos[x];
                    int last_x = active_x.back();
                    active_x[p] = last_x;
                    pos[last_x] = p;
                    active_x.pop_back();
                    pos[x] = -1;
                }
            }
        }
    }

    return (PyObject*)mask_obj;
}

PyObject* active_x_masks(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* x_W_obj;
    int n_x_out;
    int Mstart;
    int Mstop;
    int nM;
    PyObject* x_map_obj = Py_None;
    int reverse_x = 0;

    if (!PyArg_ParseTuple(args, "Oiiii|Oi", &x_W_obj, &n_x_out,
                          &Mstart, &Mstop, &nM, &x_map_obj, &reverse_x))
        return NULL;

    if (!PyArray_Check(x_W_obj) ||
        !PyArray_ISCARRAY_RO(x_W_obj) ||
        PyArray_TYPE(x_W_obj) != NPY_INT) {
        PyErr_SetString(PyExc_TypeError,
                        "active_x_masks expects contiguous intc x_W.");
        return NULL;
    }
    if (PyArray_NDIM(x_W_obj) != 1 || PyArray_SIZE(x_W_obj) < lfc->nW) {
        PyErr_SetString(PyExc_ValueError,
                        "active_x_masks expects 1D x_W with length >= nW.");
        return NULL;
    }

    const int* x_map = nullptr;
    int n_x_map = 0;
    if (x_map_obj != Py_None) {
        if (!PyArray_Check(x_map_obj) ||
            !PyArray_ISCARRAY_RO((PyArrayObject*)x_map_obj) ||
            PyArray_TYPE((PyArrayObject*)x_map_obj) != NPY_INT) {
            PyErr_SetString(PyExc_TypeError,
                            "x_map must be a contiguous intc NumPy array.");
            return NULL;
        }
        x_map = (const int*)PyArray_DATA((PyArrayObject*)x_map_obj);
        n_x_map = (int)PyArray_SIZE((PyArrayObject*)x_map_obj);
    }

    int req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
        int end_M = lfc->volume_W[W].M + lfc->volume_W[W].nm;
        if (end_M > req_M)
            req_M = end_M;
    }
    if (Mstart < 0 || (lfc->nW > 0 && nM < req_M)) {
        PyErr_SetString(PyExc_ValueError,
                        "active_x_masks Mstart/nM out of bounds for LFC.");
        return NULL;
    }

    int Mloc = MAX(0, Mstop - Mstart);
    npy_intp rdims[2] = {MAX(0, n_x_out), Mloc};
    npy_intp cdims[2] = {MAX(0, n_x_out), MAX(0, nM)};
    PyArrayObject* row_mask_obj =
        (PyArrayObject*)PyArray_ZEROS(2, rdims, NPY_UINT8, 0);
    if (!row_mask_obj)
        return NULL;
    PyArrayObject* col_mask_obj =
        (PyArrayObject*)PyArray_ZEROS(2, cdims, NPY_UINT8, 0);
    if (!col_mask_obj) {
        Py_DECREF(row_mask_obj);
        return NULL;
    }

    if (n_x_out <= 1 || Mloc <= 0 || nM <= 0) {
        PyObject* ret = PyTuple_Pack(2, row_mask_obj, col_mask_obj);
        Py_DECREF(row_mask_obj);
        Py_DECREF(col_mask_obj);
        return ret;
    }

    const int* x_W = (const int*)PyArray_DATA(x_W_obj);
    uint8_t* row_mask = (uint8_t*)PyArray_DATA(row_mask_obj);
    uint8_t* col_mask = (uint8_t*)PyArray_DATA(col_mask_obj);

    std::vector<uint8_t> has_row_W(lfc->nW, 0);
    for (int W = 0; W < lfc->nW; W++) {
        int M = lfc->volume_W[W].M;
        int nm = lfc->volume_W[W].nm;
        has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
    }

    GRID_LOOP_START(lfc, -1, 0) {
        bool any_row = false;
        for (int i = 0; i < ni; i++) {
            if (has_row_W[volume_i[i]->W]) {
                any_row = true;
                break;
            }
        }
        if (any_row) {
            for (int i1 = 0; i1 < ni; i1++) {
                const LFVolume* v1 = volume_i[i1];
                if (!has_row_W[v1->W])
                    continue;
                int x1 = x_W[v1->W];
                int M1p = MAX(v1->M, Mstart);
                int nm1p = MIN(v1->M + v1->nm, Mstop) - M1p;
                int r_beg = M1p - Mstart;
                for (int i2 = 0; i2 < ni; i2++) {
                    const LFVolume* v2 = volume_i[i2];
                    ptrdiff_t x_raw = reverse_x
                        ? ((ptrdiff_t)x1 - (ptrdiff_t)x_W[v2->W])
                        : ((ptrdiff_t)x_W[v2->W] - (ptrdiff_t)x1);
                    ptrdiff_t x_pt = x_raw;
                    if (x_map != nullptr) {
                        if (x_raw < 0 || x_raw >= n_x_map)
                            continue;
                        x_pt = x_map[x_raw];
                    }
                    if (x_pt <= 0 || x_pt >= n_x_out)
                        continue;
                    int x = (int)x_pt;
                    uint8_t* rm = row_mask + (size_t)x * Mloc + r_beg;
                    for (int m1 = 0; m1 < nm1p; m1++)
                        rm[m1] = 1;
                    uint8_t* cm = col_mask + (size_t)x * nM + v2->M;
                    for (int m2 = 0; m2 < v2->nm; m2++)
                        cm[m2] = 1;
                }
            }
        }
    }
    GRID_LOOP_STOP(lfc, -1, 0);

    PyObject* ret = PyTuple_Pack(2, row_mask_obj, col_mask_obj);
    Py_DECREF(row_mask_obj);
    Py_DECREF(col_mask_obj);
    return ret;
}

static PyObject* calculate_potential_matrices_impl(
    LFCObject *lfc,
    const double* vt_G,
    const int* x_W,
    int Mstart,
    int Mstop,
    int nM,
    int n_x_out,
    const int* x_map,
    int n_x_map,
    double* Vt_xMM,
    double* Vt_0,
    double* const* V_sub_ptrs,
    const int* sub_nrows,
    const int* sub_ncols,
    const int* row_map_xM,
    const int* col_map_xM,
    int batch_offset = 0,
    int batch_stride = 1,
    int ncomp = 1,
    size_t vt_cstride = 0,
    size_t V_cstride = 0)
{
    double dv = lfc->dv;
    double* work_gm = lfc->work_gm;
    int Mloc = Mstop - Mstart;
    if (Mloc <= 0 || nM <= 0 || n_x_out <= 0 || ncomp <= 0)
        Py_RETURN_NONE;
    if (batch_stride < 1 || batch_offset < 0 || batch_offset >= batch_stride) {
        PyErr_SetString(PyExc_ValueError,
                        "Invalid batch_offset/batch_stride.");
        return NULL;
    }
#ifndef GPAW_WITHOUT_BLAS
    size_t xstride = (size_t)Mloc * nM;
    const int nW = lfc->nW;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    const int B_G = 64;
    const int MAX_NW = (nM > 512) ? 512 : 720;
    struct PotMatWS {
        std::vector<double> A_batch, A1_batch, W_batch, B_buf, vtdv_vec;
    };

    std::vector<uint8_t> has_row_W(nW, 0);
    for (int W = 0; W < nW; W++) {
        int M = lfc->volume_W[W].M;
        int nm = lfc->volume_W[W].nm;
        has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
    }

    const LFCPanelPlan& plan = get_or_build_panel_plan(
        lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop, x_W);
    const std::vector<LFCPanelBatch>& batches = plan.batches;
    const bool panels_cached = plan.panels_cached;

    auto process_pot_mat_batch = [&](const LFCPanelBatch& pb, PotMatWS& ws,
                                     LFCLock* locks, int nlocks) {
        if (pb.NW1 <= 0 || pb.NW <= 0)
            return;

        int NW = pb.NW;
        int NW1 = pb.NW1;
        int K_len = pb.batch_G;
        const double* A_ptr = nullptr;
        const double* A1_ptr = nullptr;

        if (panels_cached) {
            A_ptr = pb.A_batch.data();
            A1_ptr = pb.same_A1 ? pb.A_batch.data() : pb.A1_batch.data();
        } else if (ncomp > 1) {
            ws.A_batch.assign((size_t)K_len * NW, 0.0);
            ws.A1_batch.assign((size_t)K_len * NW1, 0.0);
            for (const auto& sm : pb.seg_meta) {
                for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
                    const LFCItemCopyMeta& im = pb.item_meta[idx];
                    for (int g = 0; g < sm.nG; g++) {
                        std::memcpy(ws.A_batch.data() +
                                        (size_t)(sm.g_cur + g) * NW + im.c2,
                                    im.A_gm + (size_t)g * im.nm,
                                    (size_t)im.nm * sizeof(double));
                    }
                    if (im.r1 >= 0) {
                        for (int g = 0; g < sm.nG; g++) {
                            std::memcpy(ws.A1_batch.data() +
                                            (size_t)(sm.g_cur + g) * NW1 + im.r1,
                                        im.A_gm + (size_t)g * im.nm + im.m1s,
                                        (size_t)im.nm1p * sizeof(double));
                        }
                    }
                }
            }
            A_ptr = ws.A_batch.data();
            A1_ptr = ws.A1_batch.data();
        } else {
            ws.A_batch.assign((size_t)K_len * NW, 0.0);
            ws.W_batch.assign((size_t)K_len * NW1, 0.0);
            for (const auto& sm : pb.seg_meta) {
                for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
                    const LFCItemCopyMeta& im = pb.item_meta[idx];
                    for (int g = 0; g < sm.nG; g++) {
                        std::memcpy(ws.A_batch.data() +
                                        (size_t)(sm.g_cur + g) * NW + im.c2,
                                    im.A_gm + (size_t)g * im.nm,
                                    (size_t)im.nm * sizeof(double));
                    }
                    if (im.r1 >= 0) {
                        for (int g = 0; g < sm.nG; g++) {
                            double vtdv = vt_G[sm.Ga + g] * dv;
                            const double* a_g = im.A_gm + (size_t)g * im.nm + im.m1s;
                            double* w_g = ws.W_batch.data() +
                                          (size_t)(sm.g_cur + g) * NW1 + im.r1;
                            for (int m1 = 0; m1 < im.nm1p; m1++)
                                w_g[m1] = vtdv * a_g[m1];
                        }
                    }
                }
            }
            A_ptr = ws.A_batch.data();
        }

        const int n_xg = (int)pb.x_groups.size();
        const bool have_pairs = !pb.pair_g_beg.empty();
        int n_slices = (n_xg >= 6 && K_len >= 24 && (ptrdiff_t)NW1 * NW >= 16384) ? 3 : 1;
        int s_beg[4] = {0, 0, 0, n_xg};
        if (n_slices == 3) {
            int target1 = NW / 3;
            int target2 = (2 * NW) / 3;
            int s1 = 1;
            while (s1 < n_xg - 2 && pb.x_groups[s1].c_off < target1)
                s1++;
            int s2 = s1 + 1;
            while (s2 < n_xg - 1 && pb.x_groups[s2].c_off < target2)
                s2++;
            s_beg[1] = s1;
            s_beg[2] = s2;
        } else {
            s_beg[1] = n_xg;
        }
        double one = 1.0, zero = 0.0;

        if (ncomp == 1) {
            if (panels_cached) {
                double vtdv_stack[64];
                double* vtdv = vtdv_stack;
                if (K_len > 64) {
                    ws.vtdv_vec.resize(K_len);
                    vtdv = ws.vtdv_vec.data();
                }
                for (const auto& sm : pb.seg_meta) {
                    for (int g = 0; g < sm.nG; g++)
                        vtdv[sm.g_cur + g] = vt_G[sm.Ga + g] * dv;
                }
                ws.W_batch.resize((size_t)K_len * NW1);
                for (int g = 0; g < K_len; g++) {
                    const double s = vtdv[g];
                    const double* a1 = A1_ptr + (size_t)g * NW1;
                    double* w = ws.W_batch.data() + (size_t)g * NW1;
                    for (int j = 0; j < NW1; j++)
                        w[j] = s * a1[j];
                }
            }
            for (int sl1 = 0; sl1 < n_slices; sl1++) {
                int gb1 = s_beg[sl1], ge1 = s_beg[sl1 + 1];
                int r_off0 = pb.x_groups[gb1].r_off;
                int r_tot = (pb.x_groups[ge1 - 1].r_off + pb.x_groups[ge1 - 1].r_len) - r_off0;
                if (r_tot <= 0)
                    continue;
                for (int sl2 = sl1; sl2 < n_slices; sl2++) {
                    int gb2 = s_beg[sl2], ge2 = s_beg[sl2 + 1];
                    int c_off0 = pb.x_groups[gb2].c_off;
                    int c_tot = (pb.x_groups[ge2 - 1].c_off + pb.x_groups[ge2 - 1].c_len) - c_off0;
                    if (c_tot <= 0)
                        continue;
                    int g_beg = 0;
                    int g_end = K_len;
                    if (have_pairs) {
                        g_beg = K_len;
                        g_end = 0;
                        for (int gx1 = gb1; gx1 < ge1; gx1++) {
                            if (pb.x_groups[gx1].r_len <= 0)
                                continue;
                            int gx2_start = (sl1 == sl2) ? gx1 : gb2;
                            int row_base = gx1 * n_xg;
                            for (int gx2 = gx2_start; gx2 < ge2; gx2++) {
                                int p = row_base + gx2;
                                int pbeg = pb.pair_g_beg[p];
                                int pend = pb.pair_g_end[p];
                                if (pbeg < pend) {
                                    if (pbeg < g_beg) g_beg = pbeg;
                                    if (pend > g_end) g_end = pend;
                                }
                            }
                        }
                        if (g_beg >= g_end)
                            continue;
                    }
                    int K_sub = g_end - g_beg;
                    ws.B_buf.resize((size_t)r_tot * c_tot);
                    dgemm_("N", "T", &c_tot, &r_tot, &K_sub, &one,
                           A_ptr + (size_t)g_beg * NW + c_off0, &NW,
                           ws.W_batch.data() + (size_t)g_beg * NW1 + r_off0, &NW1,
                           &zero, ws.B_buf.data(), &c_tot);
                    for (int gx1 = gb1; gx1 < ge1; gx1++) {
                        const LFCXGroup& g1 = pb.x_groups[gx1];
                        if (g1.r_len <= 0)
                            continue;
                        int gx2_start = (sl1 == sl2) ? gx1 : gb2;
                        for (int gx2 = gx2_start; gx2 < ge2; gx2++) {
                            if (have_pairs) {
                                int p = gx1 * n_xg + gx2;
                                if (pb.pair_g_beg[p] >= pb.pair_g_end[p])
                                    continue;
                            }
                            const LFCXGroup& g2 = pb.x_groups[gx2];
                            ptrdiff_t x_raw = (ptrdiff_t)g2.x_val - (ptrdiff_t)g1.x_val;
                            ptrdiff_t x_pt = x_raw;
                            if (x_map != nullptr) {
                                if (x_raw < 0 || x_raw >= n_x_map)
                                    continue;
                                x_pt = x_map[x_raw];
                            }
                            if (x_pt < 0 || x_pt >= n_x_out)
                                continue;
                            int x = (int)x_pt;
                            bool sparse_x = (Vt_xMM == nullptr && x > 0);
                            double* Vt_x = (Vt_xMM != nullptr)
                                ? (Vt_xMM + (size_t)x * xstride)
                                : ((x == 0) ? Vt_0 : V_sub_ptrs[x]);
                            if (!Vt_x)
                                continue;
                            if (!sparse_x) {
                                for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
                                    const LFCMRun& r1 = pb.row_runs[rr];
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, true);
                                    const double* B_row0 = ws.B_buf.data() +
                                        (size_t)(r1.panel_off - r_off0) * c_tot;
                                    double* Vt_row0 = Vt_x + (size_t)(r1.M_beg - Mstart) * nM;
                                    for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                                        const LFCMRun& c2 = pb.col_runs[cr];
                                        double* Vt_mm = Vt_row0 + c2.M_beg;
                                        const double* B_mm = B_row0 + (c2.panel_off - c_off0);
                                        for (int m1 = 0; m1 < r1.len; m1++) {
                                            double* dst = Vt_mm + (size_t)m1 * nM;
                                            const double* src = B_mm + (size_t)m1 * c_tot;
                                            for (int m2 = 0; m2 < c2.len; m2++)
                                                dst[m2] += src[m2];
                                        }
                                    }
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, false);
                                }
                            } else {
                                const int* rmap = row_map_xM + (size_t)x * Mloc;
                                const int* cmap = col_map_xM + (size_t)x * nM;
                                const int sub_nr = sub_nrows[x];
                                const int sub_nc = sub_ncols[x];
                                for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
                                    const LFCMRun& r1 = pb.row_runs[rr];
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, true);
                                    const double* B_row0 = ws.B_buf.data() +
                                        (size_t)(r1.panel_off - r_off0) * c_tot;
                                    const int r_off_local = r1.M_beg - Mstart;
                                    for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                                        const LFCMRun& c2 = pb.col_runs[cr];
                                        const double* B_mm = B_row0 + (c2.panel_off - c_off0);
                                        const int* cm2 = cmap + c2.M_beg;
                                        for (int m1 = 0; m1 < r1.len; m1++) {
                                            int rm = rmap[r_off_local + m1];
                                            if ((unsigned)rm >= (unsigned)sub_nr)
                                                continue;
                                            double* dst = Vt_x + (size_t)rm * sub_nc;
                                            const double* src = B_mm + (size_t)m1 * c_tot;
                                            for (int m2 = 0; m2 < c2.len; m2++) {
                                                int cm = cm2[m2];
                                                if ((unsigned)cm < (unsigned)sub_nc)
                                                    dst[cm] += src[m2];
                                            }
                                        }
                                    }
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, false);
                                }
                            }
                        }
                    }
                }
            }
            return;
        }

        // Multi-field path (ncomp > 1): reuse shared basis panels A_ptr/A1_ptr
        // across bounded field tiles (F_TILE <= 4) with unit-stride SIMD
        // W_batch layout [g][ci][j] and stacked dgemm producing [ci][m1][m2].
        constexpr int F_TILE = 4;
        for (int c0 = 0; c0 < ncomp; c0 += F_TILE) {
            const int nc = MIN(F_TILE, ncomp - c0);
            ws.vtdv_vec.resize((size_t)K_len * nc);
            double* vtdv = ws.vtdv_vec.data();
            for (const auto& sm : pb.seg_meta) {
                for (int g = 0; g < sm.nG; g++) {
                    double* vd = vtdv + (size_t)(sm.g_cur + g) * nc;
                    for (int ci = 0; ci < nc; ci++) {
                        vd[ci] = vt_G[(size_t)(c0 + ci) * vt_cstride + (sm.Ga + g)] * dv;
                    }
                }
            }

            for (int sl1 = 0; sl1 < n_slices; sl1++) {
                int gb1 = s_beg[sl1], ge1 = s_beg[sl1 + 1];
                int r_off0 = pb.x_groups[gb1].r_off;
                int r_tot = (pb.x_groups[ge1 - 1].r_off + pb.x_groups[ge1 - 1].r_len) - r_off0;
                if (r_tot <= 0)
                    continue;
                int r_tot_nc = r_tot * nc;
                ws.W_batch.resize((size_t)K_len * r_tot_nc);
                for (int g = 0; g < K_len; g++) {
                    const double* vd = vtdv + (size_t)g * nc;
                    const double* a1 = A1_ptr + (size_t)g * NW1 + r_off0;
                    double* wg = ws.W_batch.data() + (size_t)g * r_tot_nc;
                    for (int ci = 0; ci < nc; ci++) {
                        const double s = vd[ci];
                        double* wc = wg + (size_t)ci * r_tot;
                        for (int j = 0; j < r_tot; j++)
                            wc[j] = s * a1[j];
                    }
                }
                for (int sl2 = sl1; sl2 < n_slices; sl2++) {
                    int gb2 = s_beg[sl2], ge2 = s_beg[sl2 + 1];
                    int c_off0 = pb.x_groups[gb2].c_off;
                    int c_tot = (pb.x_groups[ge2 - 1].c_off + pb.x_groups[ge2 - 1].c_len) - c_off0;
                    if (c_tot <= 0)
                        continue;
                    int g_beg = 0;
                    int g_end = K_len;
                    if (have_pairs) {
                        g_beg = K_len;
                        g_end = 0;
                        for (int gx1 = gb1; gx1 < ge1; gx1++) {
                            if (pb.x_groups[gx1].r_len <= 0)
                                continue;
                            int gx2_start = (sl1 == sl2) ? gx1 : gb2;
                            int row_base = gx1 * n_xg;
                            for (int gx2 = gx2_start; gx2 < ge2; gx2++) {
                                int p = row_base + gx2;
                                int pbeg = pb.pair_g_beg[p];
                                int pend = pb.pair_g_end[p];
                                if (pbeg < pend) {
                                    if (pbeg < g_beg) g_beg = pbeg;
                                    if (pend > g_end) g_end = pend;
                                }
                            }
                        }
                        if (g_beg >= g_end)
                            continue;
                    }
                    int K_sub = g_end - g_beg;
                    const size_t B_cstride = (size_t)r_tot * c_tot;
                    ws.B_buf.resize((size_t)nc * B_cstride);
                    dgemm_("N", "T", &c_tot, &r_tot_nc, &K_sub, &one,
                           A_ptr + (size_t)g_beg * NW + c_off0, &NW,
                           ws.W_batch.data() + (size_t)g_beg * r_tot_nc, &r_tot_nc,
                           &zero, ws.B_buf.data(), &c_tot);
                    for (int gx1 = gb1; gx1 < ge1; gx1++) {
                        const LFCXGroup& g1 = pb.x_groups[gx1];
                        if (g1.r_len <= 0)
                            continue;
                        int gx2_start = (sl1 == sl2) ? gx1 : gb2;
                        for (int gx2 = gx2_start; gx2 < ge2; gx2++) {
                            if (have_pairs) {
                                int p = gx1 * n_xg + gx2;
                                if (pb.pair_g_beg[p] >= pb.pair_g_end[p])
                                    continue;
                            }
                            const LFCXGroup& g2 = pb.x_groups[gx2];
                            ptrdiff_t x_raw = (ptrdiff_t)g2.x_val - (ptrdiff_t)g1.x_val;
                            ptrdiff_t x_pt = x_raw;
                            if (x_map != nullptr) {
                                if (x_raw < 0 || x_raw >= n_x_map)
                                    continue;
                                x_pt = x_map[x_raw];
                            }
                            if (x_pt < 0 || x_pt >= n_x_out)
                                continue;
                            int x = (int)x_pt;
                            bool sparse_x = (Vt_xMM == nullptr && x > 0);
                            double* Vt_x = (Vt_xMM != nullptr)
                                ? (Vt_xMM + (size_t)x * xstride)
                                : ((x == 0) ? Vt_0 : V_sub_ptrs[x]);
                            if (!Vt_x)
                                continue;
                            if (!sparse_x) {
                                const size_t c_stride_use = V_cstride;
                                for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
                                    const LFCMRun& r1 = pb.row_runs[rr];
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, true);
                                    const size_t B_r_off = (size_t)(r1.panel_off - r_off0) * c_tot;
                                    double* Vt_row0 = Vt_x + (size_t)(r1.M_beg - Mstart) * nM;
                                    for (int ci = 0; ci < nc; ci++) {
                                        const double* B_ci_r = ws.B_buf.data() +
                                            (size_t)ci * B_cstride + B_r_off;
                                        double* Vt_ci_r = Vt_row0 +
                                            (size_t)(c0 + ci) * c_stride_use;
                                        for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                                            const LFCMRun& c2 = pb.col_runs[cr];
                                            double* Vt_mm = Vt_ci_r + c2.M_beg;
                                            const double* B_mm = B_ci_r + (c2.panel_off - c_off0);
                                            for (int m1 = 0; m1 < r1.len; m1++) {
                                                double* dst = Vt_mm + (size_t)m1 * nM;
                                                const double* src = B_mm + (size_t)m1 * c_tot;
                                                for (int m2 = 0; m2 < c2.len; m2++)
                                                    dst[m2] += src[m2];
                                            }
                                        }
                                    }
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, false);
                                }
                            } else {
                                const int* rmap = row_map_xM + (size_t)x * Mloc;
                                const int* cmap = col_map_xM + (size_t)x * nM;
                                const int sub_nr = sub_nrows[x];
                                const int sub_nc = sub_ncols[x];
                                const size_t sub_cstride = (size_t)sub_nr * sub_nc;
                                for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
                                    const LFCMRun& r1 = pb.row_runs[rr];
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, true);
                                    const size_t B_r_off = (size_t)(r1.panel_off - r_off0) * c_tot;
                                    const int r_off_local = r1.M_beg - Mstart;
                                    for (int ci = 0; ci < nc; ci++) {
                                        const double* B_ci_r = ws.B_buf.data() +
                                            (size_t)ci * B_cstride + B_r_off;
                                        double* Vt_ci = Vt_x +
                                            (size_t)(c0 + ci) * sub_cstride;
                                        for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                                            const LFCMRun& c2 = pb.col_runs[cr];
                                            const double* B_mm = B_ci_r + (c2.panel_off - c_off0);
                                            const int* cm2 = cmap + c2.M_beg;
                                            for (int m1 = 0; m1 < r1.len; m1++) {
                                                int rm = rmap[r_off_local + m1];
                                                if ((unsigned)rm >= (unsigned)sub_nr)
                                                    continue;
                                                double* dst = Vt_ci + (size_t)rm * sub_nc;
                                                const double* src = B_mm + (size_t)m1 * c_tot;
                                                for (int m2 = 0; m2 < c2.len; m2++) {
                                                    int cm = cm2[m2];
                                                    if ((unsigned)cm < (unsigned)sub_nc)
                                                        dst[cm] += src[m2];
                                                }
                                            }
                                        }
                                    }
                                    if (locks)
                                        lfc_lock_x_row_range(locks, nlocks, x, r1.M_beg, r1.len, false);
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    int nb = (int)batches.size();
    int n_work = (batch_offset < nb)
        ? ((nb - 1 - batch_offset) / batch_stride + 1)
        : 0;
    if (n_work > 0) {
        if (max_threads <= 1 || lfc->nB < 16 || n_work <= 1) {
            PotMatWS ws;
            for (int bi = 0; bi < n_work; bi++) {
                int b = batch_offset + bi * batch_stride;
                process_pot_mat_batch(batches[b], ws, nullptr, 0);
            }
        } else {
            const int nlocks = 1024;
            std::vector<LFCLock> locks(nlocks);
            for (int l = 0; l < nlocks; l++)
                lfc_lock_init(&locks[l]);
            #pragma omp parallel
            {
                PotMatWS ws;
                #pragma omp for schedule(dynamic, 1)
                for (int bi = 0; bi < n_work; bi++) {
                    int b = batch_offset + bi * batch_stride;
                    process_pot_mat_batch(batches[b], ws, locks.data(), nlocks);
                }
            }
            for (int l = 0; l < nlocks; l++)
                lfc_lock_destroy(&locks[l]);
        }
    }
    (void)work_gm;
    Py_RETURN_NONE;
#else
    if (batch_offset != 0)
        Py_RETURN_NONE;
    for (int comp = 0; comp < ncomp; comp++) {
        const double* vt_c = vt_G + (size_t)comp * vt_cstride;
        double* Vt_xMM_c = (Vt_xMM != nullptr) ? (Vt_xMM + (size_t)comp * V_cstride) : nullptr;
        double* Vt_0_c = (Vt_0 != nullptr) ? (Vt_0 + (size_t)comp * V_cstride) : nullptr;
        GRID_LOOP_START(lfc, -1, 0) {
            for (int i1 = 0; i1 < ni; i1++) {
                LFVolume* v1 = volume_i[i1];
                int M1 = v1->M;
                int nm1 = v1->nm;
                int M1p = MAX(M1, Mstart);
                int nm1p = MIN(M1 + nm1, Mstop) - M1p;
                if (nm1p <= 0)
                    continue;

                int x1 = x_W[v1->W];
                int gm = M1p - M1;
                int gm1 = 0;
                const double* A1_gm = v1->A_gm;
                for (int G = Ga; G < Gb; G++, gm += nm1 - nm1p) {
                    double vtdv = vt_c[G] * dv;
                    for (int m1 = 0; m1 < nm1p; m1++, gm1++, gm++)
                        work_gm[gm1] = vtdv * A1_gm[gm];
                }
                for (int i2 = 0; i2 < ni; i2++) {
                    LFVolume* v2 = volume_i[i2];
                    ptrdiff_t x_raw = (ptrdiff_t)x_W[v2->W] - (ptrdiff_t)x1;
                    if (x_raw >= 0) {
                        ptrdiff_t x_pt = x_raw;
                        if (x_map != nullptr) {
                            if (x_raw >= n_x_map)
                                continue;
                            x_pt = x_map[x_raw];
                        }
                        if (x_pt < 0 || x_pt >= n_x_out)
                            continue;
                        int x = (int)x_pt;
                        int M2 = v2->M;
                        int nm2 = v2->nm;
                        const double* A2_gm = v2->A_gm;
                        if (Vt_xMM_c != nullptr || x == 0) {
                            double* Vt_base = (Vt_xMM_c != nullptr)
                                ? (Vt_xMM_c + (ptrdiff_t)x * Mloc * nM)
                                : Vt_0_c;
                            double* Vt_mm = Vt_base + (ptrdiff_t)(M1p - Mstart) * nM + M2;
                            for (int g = 0; g < nG; g++) {
                                int gnm1 = g * nm1p;
                                int gnm2 = g * nm2;
                                for (int m1 = 0; m1 < nm1p; m1++) {
                                    int m1nM = m1 * nM;
                                    for (int m2 = 0; m2 < nm2; m2++)
                                        Vt_mm[m2 + m1nM] += (A2_gm[gnm2 + m2] *
                                                             work_gm[gnm1 + m1]);
                                }
                            }
                        } else {
                            double* Vt_sub = V_sub_ptrs[x];
                            if (!Vt_sub)
                                continue;
                            int sub_nr = sub_nrows[x];
                            int sub_nc = sub_ncols[x];
                            Vt_sub += (size_t)comp * (size_t)sub_nr * sub_nc;
                            const int* rmap = row_map_xM + (size_t)x * Mloc + (M1p - Mstart);
                            const int* cmap = col_map_xM + (size_t)x * nM + M2;
                            for (int g = 0; g < nG; g++) {
                                int gnm1 = g * nm1p;
                                int gnm2 = g * nm2;
                                for (int m1 = 0; m1 < nm1p; m1++) {
                                    int rm = rmap[m1];
                                    if ((unsigned)rm >= (unsigned)sub_nr)
                                        continue;
                                    double* dst = Vt_sub + (size_t)rm * sub_nc;
                                    for (int m2 = 0; m2 < nm2; m2++) {
                                        int cm = cmap[m2];
                                        if ((unsigned)cm < (unsigned)sub_nc)
                                            dst[cm] += (A2_gm[gnm2 + m2] *
                                                        work_gm[gnm1 + m1]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        GRID_LOOP_STOP(lfc, -1, 0);
    }
    Py_RETURN_NONE;
#endif
}

PyObject* calculate_potential_matrices(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* vt_G_obj;
    PyArrayObject* Vt_xMM_obj;
    PyArrayObject* x_W_obj;
    int Mstart;
    int Mstop;
    PyObject* x_map_obj = Py_None;
    int batch_offset = 0;
    int batch_stride = 1;

    if (!PyArg_ParseTuple(args, "OOOii|Oii", &vt_G_obj, &Vt_xMM_obj, &x_W_obj,
                          &Mstart, &Mstop, &x_map_obj,
                          &batch_offset, &batch_stride))
        return NULL;

    if (!PyArray_Check(vt_G_obj) || !PyArray_Check(Vt_xMM_obj) ||
        !PyArray_Check(x_W_obj)) {
        PyErr_SetString(PyExc_TypeError,
                        "calculate_potential_matrices expects NumPy arrays.");
        return NULL;
    }
    if (!PyArray_ISCARRAY_RO(vt_G_obj) || PyArray_TYPE(vt_G_obj) != NPY_DOUBLE ||
        !PyArray_ISCARRAY(Vt_xMM_obj) || PyArray_TYPE(Vt_xMM_obj) != NPY_DOUBLE ||
        !PyArray_ISCARRAY_RO(x_W_obj) || PyArray_TYPE(x_W_obj) != NPY_INT) {
        PyErr_SetString(PyExc_TypeError,
                        "calculate_potential_matrices expects contiguous float64/intc arrays.");
        return NULL;
    }
    const int vt_ndim = PyArray_NDIM(vt_G_obj);
    const int V_ndim = PyArray_NDIM(Vt_xMM_obj);
    if (!((V_ndim == 3 && vt_ndim == 3) || (V_ndim == 4 && vt_ndim == 4)) ||
        PyArray_NDIM(x_W_obj) != 1 ||
        PyArray_SIZE(x_W_obj) < lfc->nW) {
        PyErr_SetString(PyExc_ValueError,
                        "Unexpected array shape in calculate_potential_matrices.");
        return NULL;
    }
    const int ncomp = (V_ndim == 4) ? (int)PyArray_DIMS(Vt_xMM_obj)[0] : 1;
    if (V_ndim == 4 && PyArray_DIMS(vt_G_obj)[0] != ncomp) {
        PyErr_SetString(PyExc_ValueError,
                        "Component count mismatch in calculate_potential_matrices.");
        return NULL;
    }
    const int d_off = (V_ndim == 4) ? 1 : 0;

    const int* x_map = nullptr;
    int n_x_map = 0;
    if (x_map_obj != Py_None) {
        if (!PyArray_Check(x_map_obj) ||
            !PyArray_ISCARRAY_RO((PyArrayObject*)x_map_obj) ||
            PyArray_TYPE((PyArrayObject*)x_map_obj) != NPY_INT) {
            PyErr_SetString(PyExc_TypeError,
                            "x_map must be a contiguous intc NumPy array.");
            return NULL;
        }
        x_map = (const int*)PyArray_DATA((PyArrayObject*)x_map_obj);
        n_x_map = (int)PyArray_SIZE((PyArrayObject*)x_map_obj);
    }
    int n_x_out = (int)PyArray_DIMS(Vt_xMM_obj)[d_off + 0];
    int nM = (int)PyArray_DIMS(Vt_xMM_obj)[d_off + 2];
    if (ncomp <= 0 || Mstop <= Mstart || nM <= 0 || n_x_out <= 0)
        Py_RETURN_NONE;

    npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
    npy_intp req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
        npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
        if (end_M > req_M)
            req_M = end_M;
    }
    const npy_intp vt_cstride =
        (V_ndim == 4) ? (PyArray_SIZE(vt_G_obj) / ncomp) : PyArray_SIZE(vt_G_obj);
    const npy_intp V_rows = PyArray_DIMS(Vt_xMM_obj)[d_off + 1];
    const npy_intp Mloc_req = (npy_intp)(Mstop - Mstart);
    if (Mstart < 0 || V_rows < Mloc_req ||
        ((ncomp > 1 || n_x_out > 1) && V_rows != Mloc_req) ||
        PyArray_DIMS(Vt_xMM_obj)[d_off + 2] < req_M || vt_cstride < req_G) {
        PyErr_SetString(PyExc_ValueError,
                        "Array bounds mismatch for LFC volumes in calculate_potential_matrices.");
        return NULL;
    }

    const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);
    double* Vt_xMM = (double*)PyArray_DATA(Vt_xMM_obj);
    const int* x_W = (const int*)PyArray_DATA(x_W_obj);
    const size_t V_cstride = (size_t)n_x_out * (size_t)V_rows * (size_t)nM;
    return calculate_potential_matrices_impl(
        lfc, vt_G, x_W, Mstart, Mstop, nM, n_x_out, x_map, n_x_map,
        Vt_xMM, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        batch_offset, batch_stride, ncomp, (size_t)vt_cstride, V_cstride);
}

PyObject* calculate_potential_matrices_sparse(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* vt_G_obj;
    PyArrayObject* Vt_0_obj;
    PyObject* V_sub_list_obj;
    PyArrayObject* row_map_obj;
    PyArrayObject* col_map_obj;
    PyArrayObject* x_W_obj;
    int Mstart;
    int Mstop;
    PyObject* x_map_obj = Py_None;
    int batch_offset = 0;
    int batch_stride = 1;

    if (!PyArg_ParseTuple(args, "OOOOOOii|Oii", &vt_G_obj, &Vt_0_obj,
                          &V_sub_list_obj, &row_map_obj, &col_map_obj,
                          &x_W_obj, &Mstart, &Mstop, &x_map_obj,
                          &batch_offset, &batch_stride))
        return NULL;

    if (!PyArray_Check(vt_G_obj) || !PyArray_Check(Vt_0_obj) ||
        !PyArray_Check(row_map_obj) || !PyArray_Check(col_map_obj) ||
        !PyArray_Check(x_W_obj) || !PySequence_Check(V_sub_list_obj)) {
        PyErr_SetString(PyExc_TypeError,
                        "calculate_potential_matrices_sparse expects NumPy arrays and sequence.");
        return NULL;
    }
    if (!PyArray_ISCARRAY_RO(vt_G_obj) || PyArray_TYPE(vt_G_obj) != NPY_DOUBLE ||
        !PyArray_ISCARRAY(Vt_0_obj) || PyArray_TYPE(Vt_0_obj) != NPY_DOUBLE ||
        !PyArray_ISCARRAY_RO(row_map_obj) || PyArray_TYPE(row_map_obj) != NPY_INT ||
        !PyArray_ISCARRAY_RO(col_map_obj) || PyArray_TYPE(col_map_obj) != NPY_INT ||
        !PyArray_ISCARRAY_RO(x_W_obj) || PyArray_TYPE(x_W_obj) != NPY_INT) {
        PyErr_SetString(PyExc_TypeError,
                        "calculate_potential_matrices_sparse expects contiguous float64/intc arrays.");
        return NULL;
    }
    const int vt_ndim = PyArray_NDIM(vt_G_obj);
    const int vt0_ndim = PyArray_NDIM(Vt_0_obj);
    if (!((vt_ndim == 3 && vt0_ndim == 2) || (vt_ndim == 4 && vt0_ndim == 3)) ||
        PyArray_NDIM(row_map_obj) != 2 ||
        PyArray_NDIM(col_map_obj) != 2 || PyArray_NDIM(x_W_obj) != 1 ||
        PyArray_SIZE(x_W_obj) < lfc->nW) {
        PyErr_SetString(PyExc_ValueError,
                        "Unexpected array shape in calculate_potential_matrices_sparse.");
        return NULL;
    }
    const int ncomp = (vt_ndim == 4) ? (int)PyArray_DIMS(vt_G_obj)[0] : 1;
    if (vt_ndim == 4 && PyArray_DIMS(Vt_0_obj)[0] != ncomp) {
        PyErr_SetString(PyExc_ValueError,
                        "Component count mismatch in calculate_potential_matrices_sparse.");
        return NULL;
    }
    const int d0 = (vt_ndim == 4) ? 1 : 0;

    int n_x_out = (int)PyArray_DIMS(row_map_obj)[0];
    int Mloc = MAX(0, Mstop - Mstart);
    int nM = (int)PyArray_DIMS(Vt_0_obj)[d0 + 1];
    if (PyArray_DIMS(col_map_obj)[0] != n_x_out ||
        PyArray_DIMS(row_map_obj)[1] != Mloc ||
        PyArray_DIMS(col_map_obj)[1] != nM ||
        PySequence_Size(V_sub_list_obj) != n_x_out) {
        PyErr_SetString(PyExc_ValueError,
                        "Mismatched dimensions in calculate_potential_matrices_sparse.");
        return NULL;
    }

    const int* x_map = nullptr;
    int n_x_map = 0;
    if (x_map_obj != Py_None) {
        if (!PyArray_Check(x_map_obj) ||
            !PyArray_ISCARRAY_RO((PyArrayObject*)x_map_obj) ||
            PyArray_TYPE((PyArrayObject*)x_map_obj) != NPY_INT) {
            PyErr_SetString(PyExc_TypeError,
                            "x_map must be a contiguous intc NumPy array.");
            return NULL;
        }
        x_map = (const int*)PyArray_DATA((PyArrayObject*)x_map_obj);
        n_x_map = (int)PyArray_SIZE((PyArrayObject*)x_map_obj);
    }

    if (ncomp <= 0 || Mstop <= Mstart || nM <= 0 || n_x_out <= 0)
        Py_RETURN_NONE;

    npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
    npy_intp req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
        npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
        if (end_M > req_M)
            req_M = end_M;
    }
    const npy_intp vt_cstride =
        (vt_ndim == 4) ? (PyArray_SIZE(vt_G_obj) / ncomp) : PyArray_SIZE(vt_G_obj);
    const npy_intp Vt0_rows = PyArray_DIMS(Vt_0_obj)[d0 + 0];
    if (Mstart < 0 || Vt0_rows < Mloc ||
        (ncomp > 1 && Vt0_rows != Mloc) ||
        nM < req_M || vt_cstride < req_G) {
        PyErr_SetString(PyExc_ValueError,
                        "Array bounds mismatch for LFC volumes in calculate_potential_matrices_sparse.");
        return NULL;
    }

    const int exp_sub_ndim = (vt_ndim == 4) ? 3 : 2;
    std::vector<double*> V_sub_ptrs(n_x_out, nullptr);
    std::vector<int> sub_nrows(n_x_out, 0);
    std::vector<int> sub_ncols(n_x_out, 0);
    std::vector<PyObject*> borrowed_refs;
    for (int x = 1; x < n_x_out; x++) {
        PyObject* item = PySequence_GetItem(V_sub_list_obj, x);
        if (!item) {
            for (PyObject* r : borrowed_refs) Py_DECREF(r);
            return NULL;
        }
        borrowed_refs.push_back(item);
        if (item == Py_None)
            continue;
        if (!PyArray_Check(item) ||
            !PyArray_ISCARRAY((PyArrayObject*)item) ||
            PyArray_TYPE((PyArrayObject*)item) != NPY_DOUBLE ||
            PyArray_NDIM((PyArrayObject*)item) != exp_sub_ndim ||
            (vt_ndim == 4 && PyArray_DIMS((PyArrayObject*)item)[0] != ncomp)) {
            for (PyObject* r : borrowed_refs) Py_DECREF(r);
            PyErr_SetString(PyExc_TypeError,
                            "V_sub entries must be contiguous float64 arrays of expected ndim or None.");
            return NULL;
        }
        PyArrayObject* arr = (PyArrayObject*)item;
        if (PyArray_SIZE(arr) > 0) {
            V_sub_ptrs[x] = (double*)PyArray_DATA(arr);
            sub_nrows[x] = (int)PyArray_DIMS(arr)[d0 + 0];
            sub_ncols[x] = (int)PyArray_DIMS(arr)[d0 + 1];
        }
    }

    const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);
    double* Vt_0 = (double*)PyArray_DATA(Vt_0_obj);
    const int* x_W = (const int*)PyArray_DATA(x_W_obj);
    const int* row_map = (const int*)PyArray_DATA(row_map_obj);
    const int* col_map = (const int*)PyArray_DATA(col_map_obj);

    const size_t Vt0_cstride = (size_t)Vt0_rows * (size_t)nM;
    PyObject* res = calculate_potential_matrices_impl(
        lfc, vt_G, x_W, Mstart, Mstop, nM, n_x_out, x_map, n_x_map,
        nullptr, Vt_0, V_sub_ptrs.data(), sub_nrows.data(), sub_ncols.data(),
        row_map, col_map, batch_offset, batch_stride,
        ncomp, (size_t)vt_cstride, Vt0_cstride);
    for (PyObject* r : borrowed_refs) Py_DECREF(r);
    return res;
}

PyObject* sparse_block_diag_product(PyObject* /*self*/, PyObject* args)
{
    PyArrayObject* P_flat_obj;
    PyArrayObject* dH_flat_obj;
    PyArrayObject* col_flat_obj;
    PyArrayObject* meta_obj;
    int M1;
    PyArrayObject* out_obj;

    if (!PyArg_ParseTuple(args, "OOOOiO", &P_flat_obj, &dH_flat_obj,
                          &col_flat_obj, &meta_obj, &M1, &out_obj))
        return NULL;

    if (!PyArray_Check(P_flat_obj) || !PyArray_Check(dH_flat_obj) ||
        !PyArray_Check(col_flat_obj) || !PyArray_Check(meta_obj) ||
        !PyArray_Check(out_obj)) {
        PyErr_SetString(PyExc_TypeError,
                        "sparse_block_diag_product expects NumPy arrays.");
        return NULL;
    }

    int dtype = PyArray_TYPE(P_flat_obj);
    if ((dtype != NPY_DOUBLE && dtype != NPY_CDOUBLE) ||
        PyArray_TYPE(dH_flat_obj) != dtype ||
        PyArray_TYPE(out_obj) != dtype ||
        PyArray_TYPE(col_flat_obj) != NPY_INT ||
        PyArray_TYPE(meta_obj) != NPY_INT64 ||
        !PyArray_ISCARRAY_RO(P_flat_obj) ||
        !PyArray_ISCARRAY_RO(dH_flat_obj) ||
        !PyArray_ISCARRAY_RO(col_flat_obj) ||
        !PyArray_ISCARRAY_RO(meta_obj) ||
        !PyArray_ISCARRAY(out_obj)) {
        PyErr_SetString(PyExc_TypeError,
                        "Unexpected dtype or non-contiguous array in sparse_block_diag_product.");
        return NULL;
    }
    if (PyArray_NDIM(meta_obj) != 2 || PyArray_DIMS(meta_obj)[1] != 7 ||
        PyArray_NDIM(out_obj) != 2) {
        PyErr_SetString(PyExc_ValueError,
                        "Unexpected shape in sparse_block_diag_product.");
        return NULL;
    }

    int nat = (int)PyArray_DIMS(meta_obj)[0];
    int Mloc = (int)PyArray_DIMS(out_obj)[0];
    int nM = (int)PyArray_DIMS(out_obj)[1];
    if (nat == 0 || Mloc <= 0 || nM <= 0)
        Py_RETURN_NONE;

    const npy_int64* meta = (const npy_int64*)PyArray_DATA(meta_obj);
    const int* col_flat = (const int*)PyArray_DATA(col_flat_obj);
    npy_intp P_size = PyArray_SIZE(P_flat_obj);
    npy_intp dH_size = PyArray_SIZE(dH_flat_obj);
    npy_intp col_size = PyArray_SIZE(col_flat_obj);

    for (int a = 0; a < nat; a++) {
        const npy_int64* m = meta + (size_t)a * 7;
        npy_int64 p_off = m[0], d_off = m[1], c_off = m[2];
        npy_int64 nM_a = m[3], ni = m[4], i1 = m[5], i2 = m[6];
        if (nM_a < 0 || ni < 0 || i1 < 0 || i2 < i1 || i2 > nM_a ||
            p_off < 0 || p_off > P_size ||
            (ni > 0 && nM_a > (P_size - p_off) / ni) ||
            d_off < 0 || d_off > dH_size ||
            (ni > 0 && ni > (dH_size - d_off) / ni) ||
            c_off < 0 || c_off > col_size || nM_a > col_size - c_off) {
            PyErr_SetString(PyExc_ValueError,
                            "Invalid metadata or buffer bounds in sparse_block_diag_product.");
            return NULL;
        }
        const int* cols = col_flat + c_off;
        for (npy_int64 c = 0; c < nM_a; c++) {
            int col = cols[c];
            if (col < 0 || col >= nM) {
                PyErr_SetString(PyExc_ValueError,
                                "Column index out of bounds in sparse_block_diag_product.");
                return NULL;
            }
            if (c >= i1 && c < i2) {
                int row = col - M1;
                if (row < 0 || row >= Mloc) {
                    PyErr_SetString(PyExc_ValueError,
                                    "Row index out of bounds in sparse_block_diag_product.");
                    return NULL;
                }
            }
        }
    }

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    bool use_omp = (max_threads > 1 && nat >= 8);
    const int nlocks = 1024;
    std::vector<LFCLock> locks;
    if (use_omp) {
        locks.resize(nlocks);
        for (int l = 0; l < nlocks; l++)
            lfc_lock_init(&locks[l]);
    }

    if (dtype == NPY_DOUBLE) {
        const double* P_flat = (const double*)PyArray_DATA(P_flat_obj);
        const double* dH_flat = (const double*)PyArray_DATA(dH_flat_obj);
        double* out_MM = (double*)PyArray_DATA(out_obj);

        auto run_atom = [&](int a, std::vector<double>& PB_buf,
                            std::vector<double>& C_buf, LFCLock* lk) {
            const npy_int64* m = meta + (size_t)a * 7;
            npy_int64 p_off = m[0], d_off = m[1], c_off = m[2];
            int nM_a = (int)m[3], ni = (int)m[4];
            int i1 = (int)m[5], i2 = (int)m[6];
            int nM_row = i2 - i1;
            if (nM_row <= 0 || nM_a <= 0 || ni <= 0)
                return;
            const double* P_loc = P_flat + p_off;
            const double* P1 = P_loc + (size_t)i1 * ni;
            const double* dH = dH_flat + d_off;
            const int* cols = col_flat + c_off;

            PB_buf.resize((size_t)nM_row * ni);
            C_buf.resize((size_t)nM_row * nM_a);
#ifndef GPAW_WITHOUT_BLAS
            double one = 1.0, zero = 0.0;
            dgemm_("N", "N", &ni, &nM_row, &ni, &one,
                   dH, &ni, P1, &ni, &zero, PB_buf.data(), &ni);
            dgemm_("T", "N", &nM_a, &nM_row, &ni, &one,
                   P_loc, &ni, PB_buf.data(), &ni, &zero, C_buf.data(), &nM_a);
#else
            for (int r = 0; r < nM_row; r++) {
                for (int j = 0; j < ni; j++) {
                    double s = 0.0;
                    for (int i = 0; i < ni; i++)
                        s += P1[(size_t)r * ni + i] * dH[(size_t)i * ni + j];
                    PB_buf[(size_t)r * ni + j] = s;
                }
                for (int c = 0; c < nM_a; c++) {
                    double s = 0.0;
                    for (int j = 0; j < ni; j++)
                        s += PB_buf[(size_t)r * ni + j] * P_loc[(size_t)c * ni + j];
                    C_buf[(size_t)r * nM_a + c] = s;
                }
            }
#endif
            for (int r = 0; r < nM_row; r++) {
                int row = cols[i1 + r] - M1;
                if (lk)
                    lfc_lock_set(&lk[(unsigned)(row >> 4) % (unsigned)nlocks]);
                double* dst = out_MM + (size_t)row * nM;
                const double* src = C_buf.data() + (size_t)r * nM_a;
                for (int c = 0; c < nM_a; c++)
                    dst[cols[c]] += src[c];
                if (lk)
                    lfc_lock_unset(&lk[(unsigned)(row >> 4) % (unsigned)nlocks]);
            }
        };

        if (!use_omp) {
            std::vector<double> PB_buf, C_buf;
            for (int a = 0; a < nat; a++)
                run_atom(a, PB_buf, C_buf, nullptr);
        } else {
            #pragma omp parallel
            {
                std::vector<double> PB_buf, C_buf;
                #pragma omp for schedule(dynamic, 1)
                for (int a = 0; a < nat; a++)
                    run_atom(a, PB_buf, C_buf, locks.data());
            }
        }
    } else {
        const double_complex* P_flat = (const double_complex*)PyArray_DATA(P_flat_obj);
        const double_complex* dH_flat = (const double_complex*)PyArray_DATA(dH_flat_obj);
        double_complex* out_MM = (double_complex*)PyArray_DATA(out_obj);

        auto run_atom_c = [&](int a,
                              std::vector<double_complex>& PB_buf,
                              std::vector<double_complex>& C_buf, LFCLock* lk) {
            const npy_int64* m = meta + (size_t)a * 7;
            npy_int64 p_off = m[0], d_off = m[1], c_off = m[2];
            int nM_a = (int)m[3], ni = (int)m[4];
            int i1 = (int)m[5], i2 = (int)m[6];
            int nM_row = i2 - i1;
            if (nM_row <= 0 || nM_a <= 0 || ni <= 0)
                return;
            const double_complex* P_loc = P_flat + p_off;
            const double_complex* P1 = P_loc + (size_t)i1 * ni;
            const double_complex* dH = dH_flat + d_off;
            const int* cols = col_flat + c_off;

            PB_buf.resize((size_t)nM_row * ni);
            C_buf.resize((size_t)nM_row * nM_a);
#ifndef GPAW_WITHOUT_BLAS
            double_complex one(1.0, 0.0), zero(0.0, 0.0);
            myzgemm("N", "N", &ni, &nM_row, &ni, &one,
                    const_cast<double_complex*>(dH), &ni,
                    const_cast<double_complex*>(P1), &ni,
                    &zero, PB_buf.data(), &ni);
            for (size_t k = 0; k < (size_t)nM_row * ni; k++)
                PB_buf[k] = double_complex(creal(PB_buf[k]), -cimag(PB_buf[k]));
            myzgemm("T", "N", &nM_a, &nM_row, &ni, &one,
                    const_cast<double_complex*>(P_loc), &ni,
                    PB_buf.data(), &ni, &zero, C_buf.data(), &nM_a);
#else
            for (int r = 0; r < nM_row; r++) {
                for (int j = 0; j < ni; j++) {
                    double_complex s(0.0, 0.0);
                    for (int i = 0; i < ni; i++)
                        s += P1[(size_t)r * ni + i] * dH[(size_t)i * ni + j];
                    PB_buf[(size_t)r * ni + j] =
                        double_complex(creal(s), -cimag(s));
                }
                for (int c = 0; c < nM_a; c++) {
                    double_complex s(0.0, 0.0);
                    for (int j = 0; j < ni; j++)
                        s += PB_buf[(size_t)r * ni + j] * P_loc[(size_t)c * ni + j];
                    C_buf[(size_t)r * nM_a + c] = s;
                }
            }
#endif
            for (int r = 0; r < nM_row; r++) {
                int row = cols[i1 + r] - M1;
                if (lk)
                    lfc_lock_set(&lk[(unsigned)(row >> 4) % (unsigned)nlocks]);
                double_complex* dst = out_MM + (size_t)row * nM;
                const double_complex* src = C_buf.data() + (size_t)r * nM_a;
                for (int c = 0; c < nM_a; c++)
                    dst[cols[c]] += src[c];
                if (lk)
                    lfc_lock_unset(&lk[(unsigned)(row >> 4) % (unsigned)nlocks]);
            }
        };

        if (!use_omp) {
            std::vector<double_complex> PB_buf, C_buf;
            for (int a = 0; a < nat; a++)
                run_atom_c(a, PB_buf, C_buf, nullptr);
        } else {
            #pragma omp parallel
            {
                std::vector<double_complex> PB_buf, C_buf;
                #pragma omp for schedule(dynamic, 1)
                for (int a = 0; a < nat; a++)
                    run_atom_c(a, PB_buf, C_buf, locks.data());
            }
        }
    }

    if (use_omp) {
        for (int l = 0; l < nlocks; l++)
            lfc_lock_destroy(&locks[l]);
    }
    Py_RETURN_NONE;
}

PyObject* lfcintegrate(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* a_xG_obj;
  PyArrayObject* c_xM_obj;
  int q;

  if (!PyArg_ParseTuple(args, "OOi", &a_xG_obj, &c_xM_obj, &q))
    return NULL;

  if (!PyArray_Check(a_xG_obj) || !PyArray_Check(c_xM_obj)) {
    PyErr_SetString(PyExc_TypeError, "lfcintegrate expects NumPy arrays.");
    return NULL;
  }
  const int expected_type =
      lfc->bloch_boundary_conditions ? NPY_CDOUBLE : NPY_DOUBLE;
  if (!PyArray_ISCARRAY_RO(a_xG_obj) || !PyArray_ISCARRAY(c_xM_obj) ||
      PyArray_TYPE(a_xG_obj) != expected_type ||
      PyArray_TYPE(c_xM_obj) != expected_type) {
    PyErr_SetString(
        PyExc_TypeError,
        "lfcintegrate requires contiguous float64 (Gamma) or complex128 (k) arrays.");
    return NULL;
  }

  int nd = PyArray_NDIM(a_xG_obj);
  if (nd < 3 || PyArray_NDIM(c_xM_obj) < 1) {
    PyErr_SetString(PyExc_ValueError, "Unexpected array dimensions in lfcintegrate.");
    return NULL;
  }
  npy_intp* dims = PyArray_DIMS(a_xG_obj);
  npy_intp nx = PyArray_MultiplyList(dims, nd - 3);
  npy_intp nx_c = PyArray_MultiplyList(PyArray_DIMS(c_xM_obj),
                                       PyArray_NDIM(c_xM_obj) - 1);
  npy_intp grid_nG = PyArray_MultiplyList(dims + nd - 3, 3);
  npy_intp nM = PyArray_DIMS(c_xM_obj)[PyArray_NDIM(c_xM_obj) - 1];
  double dv = lfc->dv;
  if (nx != nx_c) {
    PyErr_SetString(PyExc_ValueError, "Batch size mismatch in lfcintegrate.");
    return NULL;
  }
  if (lfc->bloch_boundary_conditions && (q < 0 || q >= lfc->nk)) {
    PyErr_SetString(PyExc_IndexError, "k-point index q out of range in lfcintegrate.");
    return NULL;
  }
  if (nx == 0 || grid_nG == 0)
    Py_RETURN_NONE;
  {
    npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
    npy_intp req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
      npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
      if (end_M > req_M)
        req_M = end_M;
    }
    if (grid_nG < req_G || nM < req_M) {
      PyErr_SetString(PyExc_ValueError,
                      "Array bounds too small for LFC volumes in lfcintegrate.");
      return NULL;
    }
  }

  const npy_intp B = 16;
  const LFCPlanCache& plan = ensure_vol_plan(lfc);
  const LFVolume* vol_W = lfc->volume_W;
  const int nW = lfc->nW;

  #pragma omp parallel if (nx > 1)
  {
    int thread_id = 0;
    int nthreads = 1;
#ifdef _OPENMP
    thread_id = omp_get_thread_num();
    nthreads = omp_get_num_threads();
#endif
    const npy_intp min_chunk = (nx >= 4) ? 4 : 1;
    npy_intp eff_threads = MIN((npy_intp)nthreads,
                               (nx + min_chunk - 1) / min_chunk);
    if (eff_threads < 1)
      eff_threads = 1;
    npy_intp chunk = (nx + eff_threads - 1) / eff_threads;
    npy_intp xstart = (thread_id < eff_threads)
        ? (npy_intp)thread_id * chunk : nx;
    npy_intp xend = MIN(xstart + chunk, nx);

  if (!lfc->bloch_boundary_conditions) {
    const double* a_xG = (const double*)PyArray_DATA(a_xG_obj);
    double* c_xM = (double*)PyArray_DATA(c_xM_obj);
    std::vector<double> a_tile, c_loc;
    for (npy_intp x0 = xstart; x0 < xend; x0 += B) {
      int bx = (int)MIN(B, xend - x0);
      if (bx == 1) {
        const double* a_src = a_xG + (ptrdiff_t)x0 * grid_nG;
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          c_loc.assign((size_t)nm, 0.0);
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            const double* A_ptr = A_base + tile.g_off * nm;
            int g_tile = 0;
            for (int s = tile.seg_beg; s < tile.seg_end; s++) {
              const LFCVolSeg& seg = plan.vol_segs[s];
              const double* a_seg = a_src + seg.Ga;
              for (int g = 0; g < seg.nG; g++, g_tile++) {
                double av = a_seg[g];
                const double* A_row = A_ptr + (size_t)g_tile * nm;
                for (int m = 0; m < nm; m++)
                  c_loc[m] += av * A_row[m];
              }
            }
          }
          double* c_row = c_xM + (ptrdiff_t)x0 * nM + M;
          for (int m = 0; m < nm; m++)
            c_row[m] += dv * c_loc[m];
        }
      } else {
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          c_loc.resize((size_t)bx * nm);
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            int tile_G = tile.nG;
            const double* A_ptr = A_base + tile.g_off * nm;
            a_tile.resize((size_t)bx * tile_G);
            for (int b = 0; b < bx; b++) {
              const double* a_src_b = a_xG + (ptrdiff_t)(x0 + b) * grid_nG;
              double* dst = a_tile.data() + (size_t)b * tile_G;
              for (int s = tile.seg_beg; s < tile.seg_end; s++) {
                const LFCVolSeg& seg = plan.vol_segs[s];
                std::memcpy(dst, a_src_b + seg.Ga,
                            (size_t)seg.nG * sizeof(double));
                dst += seg.nG;
              }
            }
#ifndef GPAW_WITHOUT_BLAS
            if (tile_G >= 4 || (ptrdiff_t)bx * nm * tile_G >= 64) {
              double dvv = dv;
              double beta = (t == t0) ? 0.0 : 1.0;
              dgemm_("N", "N", &nm, &bx, &tile_G, &dvv, A_ptr, &nm,
                     a_tile.data(), &tile_G, &beta, c_loc.data(), &nm);
            } else
#endif
            {
              if (t == t0)
                std::fill(c_loc.begin(), c_loc.end(), 0.0);
              for (int b = 0; b < bx; b++) {
                const double* a_b = a_tile.data() + (size_t)b * tile_G;
                double* c_b = c_loc.data() + (size_t)b * nm;
                for (int g = 0; g < tile_G; g++) {
                  double av = a_b[g] * dv;
                  const double* A_row = A_ptr + (size_t)g * nm;
                  for (int m = 0; m < nm; m++)
                    c_b[m] += av * A_row[m];
                }
              }
            }
          }
          for (int b = 0; b < bx; b++) {
            double* c_row = c_xM + (ptrdiff_t)(x0 + b) * nM + M;
            const double* src = c_loc.data() + (size_t)b * nm;
            for (int m = 0; m < nm; m++)
              c_row[m] += src[m];
          }
        }
      }
    }
  }
  else {
    const double_complex* a_xG = (const double_complex*)PyArray_DATA(a_xG_obj);
    double_complex* c_xM = (double_complex*)PyArray_DATA(c_xM_obj);
    const double_complex* phase_W = lfc->phase_kW + (ptrdiff_t)q * nW;
    std::vector<double> acc_re, acc_im, acc_2b, a_tile_2b;
    for (npy_intp x0 = xstart; x0 < xend; x0 += B) {
      int bx = (int)MIN(B, xend - x0);
      if (bx == 1) {
        const double_complex* a_src = a_xG + (ptrdiff_t)x0 * grid_nG;
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          double_complex vphase = phase_W[W] * dv;
          acc_re.assign((size_t)nm, 0.0);
          acc_im.assign((size_t)nm, 0.0);
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            const double* A_ptr = A_base + tile.g_off * nm;
            int g_tile = 0;
            for (int s = tile.seg_beg; s < tile.seg_end; s++) {
              const LFCVolSeg& seg = plan.vol_segs[s];
              const double_complex* a_seg = a_src + seg.Ga;
              for (int g = 0; g < seg.nG; g++, g_tile++) {
                double ar = creal(a_seg[g]);
                double ai = cimag(a_seg[g]);
                const double* A_row = A_ptr + (size_t)g_tile * nm;
                for (int m = 0; m < nm; m++) {
                  double am = A_row[m];
                  acc_re[m] += ar * am;
                  acc_im[m] += ai * am;
                }
              }
            }
          }
          double_complex* c_row = c_xM + (ptrdiff_t)x0 * nM + M;
          double pr = creal(vphase), pi = cimag(vphase);
          for (int m = 0; m < nm; m++) {
            double re = acc_re[m] * pr - acc_im[m] * pi;
            double im = acc_re[m] * pi + acc_im[m] * pr;
            c_row[m] += double_complex(re, im);
          }
        }
      } else {
        int bx2 = 2 * bx;
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          double_complex vphase = phase_W[W] * dv;
          acc_2b.resize((size_t)bx2 * nm);
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            int tile_G = tile.nG;
            const double* A_ptr = A_base + tile.g_off * nm;
            a_tile_2b.resize((size_t)bx2 * tile_G);
            for (int b = 0; b < bx; b++) {
              const double_complex* a_src_b = a_xG + (ptrdiff_t)(x0 + b) * grid_nG;
              double* dst_r = a_tile_2b.data() + (size_t)(2 * b) * tile_G;
              double* dst_i = dst_r + tile_G;
              for (int s = tile.seg_beg; s < tile.seg_end; s++) {
                const LFCVolSeg& seg = plan.vol_segs[s];
                const double_complex* src = a_src_b + seg.Ga;
                for (int g = 0; g < seg.nG; g++) {
                  dst_r[g] = creal(src[g]);
                  dst_i[g] = cimag(src[g]);
                }
                dst_r += seg.nG;
                dst_i += seg.nG;
              }
            }
#ifndef GPAW_WITHOUT_BLAS
            if (tile_G >= 4 || (ptrdiff_t)bx2 * nm * tile_G >= 64) {
              double one = 1.0;
              double beta = (t == t0) ? 0.0 : 1.0;
              dgemm_("N", "N", &nm, &bx2, &tile_G, &one, A_ptr, &nm,
                     a_tile_2b.data(), &tile_G, &beta, acc_2b.data(), &nm);
            } else
#endif
            {
              if (t == t0)
                std::fill(acc_2b.begin(), acc_2b.end(), 0.0);
              for (int col = 0; col < bx2; col++) {
                const double* a_c = a_tile_2b.data() + (size_t)col * tile_G;
                double* r_c = acc_2b.data() + (size_t)col * nm;
                for (int g = 0; g < tile_G; g++) {
                  double av = a_c[g];
                  const double* A_row = A_ptr + (size_t)g * nm;
                  for (int m = 0; m < nm; m++)
                    r_c[m] += av * A_row[m];
                }
              }
            }
          }
          double pr = creal(vphase), pi = cimag(vphase);
          for (int b = 0; b < bx; b++) {
            double_complex* c_row = c_xM + (ptrdiff_t)(x0 + b) * nM + M;
            const double* rr = acc_2b.data() + (size_t)(2 * b) * nm;
            const double* ri = rr + nm;
            for (int m = 0; m < nm; m++) {
              double re = rr[m] * pr - ri[m] * pi;
              double im = rr[m] * pi + ri[m] * pr;
              c_row[m] += double_complex(re, im);
            }
          }
        }
      }
    }
  }
  }
  Py_RETURN_NONE;
}

PyObject* construct_density(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* rho_MM_obj;
  PyArrayObject* nt_G_obj;
  int k;
  int Mstart, Mstop;

  if (!PyArg_ParseTuple(args, "OOiii", &rho_MM_obj, &nt_G_obj, &k,
                        &Mstart, &Mstop))
    return NULL;

  double* nt_G = (double*)PyArray_DATA(nt_G_obj);

  npy_intp nM = PyArray_DIMS(rho_MM_obj)[1];
  if (Mstop <= Mstart || nM <= 0)
    Py_RETURN_NONE;

  double* work_gm = lfc->work_gm;
  const bool bloch = lfc->bloch_boundary_conditions;
  const int k_arg = bloch ? k : -1;

  if (!bloch) {
    if (!(PyArray_DESCR(rho_MM_obj)->kind == 'f' &&
          PyArray_DESCR(rho_MM_obj)->type_num == NPY_DOUBLE)) {
      PyErr_SetString(PyExc_ValueError,
                      "Expected float64 dtype for rho_MM array.");
      return NULL;
    }
  } else {
    if (!(PyArray_DESCR(rho_MM_obj)->kind == 'c' &&
          PyArray_DESCR(rho_MM_obj)->type_num == NPY_COMPLEX128)) {
      PyErr_SetString(PyExc_ValueError,
                      "Expected complex128 dtype for rho_MM array.");
      return NULL;
    }
  }

#ifndef GPAW_WITHOUT_BLAS
  if (nM <= INT32_MAX) {
    std::vector<uint8_t> has_row_W(lfc->nW, 0);
    for (int W = 0; W < lfc->nW; W++) {
      int M = lfc->volume_W[W].M;
      int nm = lfc->volume_W[W].nm;
      has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
    }

    const LFVolume* vol_W = lfc->volume_W;
    int nM_i = (int)nM;

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    const int B_G = 64;
    const int MAX_NW = 512;

    if (!bloch) {
      const LFCGammaPanelPlan& gplan = get_or_build_gamma_panel_plan(
          lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop, nM_i);
      const LFCBatchPlan* bplan_ptr = gplan.panels_cached
          ? nullptr
          : &get_or_build_batch_plan(
                lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop);
      const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);

      auto process_gamma_density_batch = [&](const LFCGammaPanelBatch& gb,
                                             LFCThreadWS& ws) {
        const int Nu = gb.Nu;
        const int Nu1 = gb.Nu1;
        if (Nu <= 0 || Nu1 <= 0)
          return;
        const int K = gb.batch_G;
        const double* A_ptr = nullptr;
        const double* A1_ptr = nullptr;

        if (gplan.panels_cached) {
          A_ptr = gb.A_fold.data();
          A1_ptr = gb.same_A1 ? A_ptr : gb.A1_fold.data();
        } else {
          ws.A_fold.assign((size_t)K * Nu, 0.0);
          const auto& segs = bplan_ptr->segs;
          const auto& items = bplan_ptr->items;
          int base_item = (gb.seg_beg < gb.seg_end)
              ? segs[gb.seg_beg].item_off : 0;
          int g_cur = 0;
          for (int s = gb.seg_beg; s < gb.seg_end; s++) {
            const LFCSegRef& seg = segs[s];
            for (int k_i = 0; k_i < seg.ni; k_i++) {
              int it_idx = seg.item_off + k_i;
              int u = gb.item_u[it_idx - base_item];
              const LFCGammaShell& sh = gb.shells[u];
              const double* A_gm = items[it_idx].A_gm;
              for (int g = 0; g < seg.nG; g++) {
                double* dst = ws.A_fold.data() + (size_t)(g_cur + g) * Nu + sh.col;
                const double* src = A_gm + (size_t)g * sh.nm;
                for (int m = 0; m < sh.nm; m++)
                  dst[m] += src[m];
              }
            }
            g_cur += seg.nG;
          }
          A_ptr = ws.A_fold.data();
          if (gb.same_A1) {
            A1_ptr = A_ptr;
          } else {
            ws.A1_fold.resize((size_t)K * Nu1);
            for (const auto& sh : gb.shells) {
              if (sh.nm1p <= 0)
                continue;
              for (int g = 0; g < K; g++) {
                std::memcpy(
                    ws.A1_fold.data() + (size_t)g * Nu1 + sh.r1,
                    A_ptr + (size_t)g * Nu + sh.col + sh.m1s,
                    (size_t)sh.nm1p * sizeof(double));
              }
            }
            A1_ptr = ws.A1_fold.data();
          }
        }

        ws.R_sub.resize((size_t)Nu1 * Nu);
        for (const auto& r1 : gb.row_runs) {
          const double* rho_row0 = rho_MM + (ptrdiff_t)(r1.M_beg - Mstart) * nM;
          for (const auto& c2 : gb.col_runs) {
            const double* src_mm = rho_row0 + c2.M_beg;
            double* dst_mm = ws.R_sub.data() + (size_t)r1.panel_off * Nu + c2.panel_off;
            for (int m1 = 0; m1 < r1.len; m1++) {
              std::memcpy(dst_mm + (size_t)m1 * Nu,
                          src_mm + (ptrdiff_t)m1 * nM,
                          (size_t)c2.len * sizeof(double));
            }
          }
        }

        ws.W_buf.resize((size_t)K * Nu);
        if ((ptrdiff_t)K * Nu1 * Nu >= 512) {
          double one = 1.0, zero = 0.0;
          dgemm_("N", "N", const_cast<int*>(&Nu), const_cast<int*>(&K),
                 const_cast<int*>(&Nu1), &one,
                 ws.R_sub.data(), const_cast<int*>(&Nu),
                 A1_ptr, const_cast<int*>(&Nu1),
                 &zero, ws.W_buf.data(), const_cast<int*>(&Nu));
        } else {
          for (int g = 0; g < K; g++) {
            const double* a1_g = A1_ptr + (size_t)g * Nu1;
            double* w_g = ws.W_buf.data() + (size_t)g * Nu;
            std::memset(w_g, 0, (size_t)Nu * sizeof(double));
            for (int r = 0; r < Nu1; r++) {
              double a1 = a1_g[r];
              const double* r_row = ws.R_sub.data() + (size_t)r * Nu;
              for (int c = 0; c < Nu; c++)
                w_g[c] += a1 * r_row[c];
            }
          }
        }

        for (const auto& sp : gb.seg_spans) {
          for (int g = 0; g < sp.nG; g++) {
            const double* w_g = ws.W_buf.data() + (size_t)(sp.g_cur + g) * Nu;
            const double* a_g = A_ptr + (size_t)(sp.g_cur + g) * Nu;
            double nt = 0.0;
            for (int c = 0; c < Nu; c++)
              nt += w_g[c] * a_g[c];
            nt_G[sp.Ga + g] += nt;
          }
        }
      };

      int nb = (int)gplan.batches.size();
      if (nb > 0) {
        if (max_threads <= 1 || lfc->nB < 16) {
          LFCThreadWS ws;
          for (int b = 0; b < nb; b++)
            process_gamma_density_batch(gplan.batches[b], ws);
        } else {
          #pragma omp parallel
          {
            LFCThreadWS ws;
            #pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < nb; b++)
              process_gamma_density_batch(gplan.batches[b], ws);
          }
        }
      }
      (void)k_arg;
      (void)work_gm;
      Py_RETURN_NONE;
    }

    if (nM <= 320 && max_threads <= 1) {
      int Mloc = Mstop - Mstart;
      int B_G_dense = std::max(32, std::min(128, 16384 / std::max(1, nM_i)));
      std::vector<int> batch_Ga(B_G_dense);
      if (!bloch) {
        const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
        std::vector<double> Phi_buf((size_t)B_G_dense * nM_i);
        std::vector<double> W_batch((size_t)B_G_dense * nM_i);
        int batch_len = 0;
        auto flush_dense_real = [&]() {
          if (batch_len == 0)
            return;
          double one = 1.0, zero = 0.0;
          int K = batch_len;
          dgemm_("N", "N", &nM_i, &K, &Mloc, &one,
                 const_cast<double*>(rho_MM), &nM_i,
                 Phi_buf.data() + Mstart, &nM_i,
                 &zero, W_batch.data(), &nM_i);
          for (int b = 0; b < K; b++) {
            const double* w = W_batch.data() + (size_t)b * nM_i;
            const double* p = Phi_buf.data() + (size_t)b * nM_i;
            double nt = 0.0;
            for (int m = 0; m < nM_i; m++)
              nt += w[m] * p[m];
            nt_G[batch_Ga[b]] += nt;
          }
          batch_len = 0;
        };
        GRID_LOOP_START(lfc, -1, 0) {
          bool any_row = false;
          for (int i = 0; i < ni; i++) {
            if (has_row_W[volume_i[i]->W]) {
              any_row = true;
              break;
            }
          }
          if (any_row) {
            int g_off = 0;
            while (g_off < nG) {
              if (batch_len == B_G_dense)
                flush_dense_real();
              int chunk = std::min(nG - g_off, B_G_dense - batch_len);
              std::memset(Phi_buf.data() + (size_t)batch_len * nM_i, 0,
                          (size_t)chunk * nM_i * sizeof(double));
              for (int g = 0; g < chunk; g++)
                batch_Ga[batch_len + g] = Ga + g_off + g;
              for (int i = 0; i < ni; i++) {
                LFVolume* v = volume_i[i];
                int M = v->M;
                int nm = v->nm;
                const double* A_gm = v->A_gm + (size_t)g_off * nm;
                for (int g = 0; g < chunk; g++) {
                  double* dst = Phi_buf.data() + (size_t)(batch_len + g) * nM_i + M;
                  const double* src = A_gm + (size_t)g * nm;
                  for (int m = 0; m < nm; m++)
                    dst[m] += src[m];
                }
              }
              batch_len += chunk;
              g_off += chunk;
            }
          }
        }
        GRID_LOOP_STOP(lfc, -1, 0);
        flush_dense_real();
      } else {
        const double_complex* rho_MM = (const double_complex*)PyArray_DATA(rho_MM_obj);
        std::vector<double_complex> Phi_c((size_t)B_G_dense * nM_i);
        std::vector<double_complex> W_c((size_t)B_G_dense * nM_i);
        int batch_len = 0;
        auto flush_dense_complex = [&]() {
          if (batch_len == 0)
            return;
          double_complex one(1.0, 0.0), zero(0.0, 0.0);
          int K = batch_len;
          myzgemm("N", "N", &nM_i, &K, &Mloc, &one,
                  const_cast<double_complex*>(rho_MM), &nM_i,
                  Phi_c.data() + Mstart, &nM_i,
                  &zero, W_c.data(), &nM_i);
          const int two_nM = 2 * nM_i;
          for (int b = 0; b < K; b++) {
            const double* w = reinterpret_cast<const double*>(
                W_c.data() + (size_t)b * nM_i);
            const double* p = reinterpret_cast<const double*>(
                Phi_c.data() + (size_t)b * nM_i);
            double nt = 0.0;
            for (int m = 0; m < two_nM; m++)
              nt += w[m] * p[m];
            nt_G[batch_Ga[b]] += nt;
          }
          batch_len = 0;
        };
        GRID_LOOP_START(lfc, k, 0) {
          bool any_row = false;
          for (int i = 0; i < ni; i++) {
            if (has_row_W[volume_i[i]->W]) {
              any_row = true;
              break;
            }
          }
          if (any_row) {
            int g_off = 0;
            while (g_off < nG) {
              if (batch_len == B_G_dense)
                flush_dense_complex();
              int chunk = std::min(nG - g_off, B_G_dense - batch_len);
              std::memset(reinterpret_cast<double*>(Phi_c.data() + (size_t)batch_len * nM_i), 0,
                          2 * (size_t)chunk * nM_i * sizeof(double));
              for (int g = 0; g < chunk; g++)
                batch_Ga[batch_len + g] = Ga + g_off + g;
              for (int i = 0; i < ni; i++) {
                LFVolume* v = volume_i[i];
                int M = v->M;
                int nm = v->nm;
                double pr = creal(phase_i[i]);
                double pi = cimag(phase_i[i]);
                const double* A_gm = v->A_gm + (size_t)g_off * nm;
                for (int g = 0; g < chunk; g++) {
                  double* dst = reinterpret_cast<double*>(
                      Phi_c.data() + (size_t)(batch_len + g) * nM_i + M);
                  const double* src = A_gm + (size_t)g * nm;
                  for (int m = 0; m < nm; m++) {
                    double a = src[m];
                    dst[2 * m] += pr * a;
                    dst[2 * m + 1] += pi * a;
                  }
                }
              }
              batch_len += chunk;
              g_off += chunk;
            }
          }
        }
        GRID_LOOP_STOP(lfc, k, 0);
        flush_dense_complex();
      }
      (void)work_gm;
      Py_RETURN_NONE;
    }

    const LFCBatchPlan& plan = get_or_build_batch_plan(
        lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop);
    const std::vector<LFCSegRef>& segs = plan.segs;
    const std::vector<LFCSegItem>& items = plan.items;
    const std::vector<LFCBatchDesc>& batches = plan.batches;
    const double_complex* phase_W = bloch ? (lfc->phase_kW + k * lfc->nW) : nullptr;

    auto process_density_batch = [&](const LFCBatchDesc& batch, LFCThreadWS& ws) {
      int Nu = 0, Nu1 = 0;
      fold_batch_items(batch, segs.data(), items.data(), vol_W,
                       nM_i, Mstart, Mstop, ws, Nu, Nu1);
      if (Nu1 <= 0 || Nu <= 0)
        return;
      int nu = (int)ws.uniq_M.size();
      int K = batch.batch_G;

      if (!bloch) {
        const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
        pack_A_fold_real(batch, segs.data(), items.data(), ws, Nu);
        const double* A1_ptr = ws.A_fold.data();
        if (Nu1 != Nu) {
          ws.A1_fold.resize((size_t)K * Nu1);
          for (int u = 0; u < nu; u++) {
            int nm1p = ws.uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            int col = ws.uniq_col[u];
            int r1 = ws.uniq_r1[u];
            int m1s = ws.uniq_M1p[u] - ws.uniq_M[u];
            for (int g = 0; g < K; g++) {
              std::memcpy(ws.A1_fold.data() + (size_t)g * Nu1 + r1,
                          ws.A_fold.data() + (size_t)g * Nu + col + m1s,
                          nm1p * sizeof(double));
            }
          }
          A1_ptr = ws.A1_fold.data();
        }
        ws.R_sub.resize((size_t)Nu1 * Nu);
        for (int u1 = 0; u1 < nu; u1++) {
          int nm1p = ws.uniq_nm1p[u1];
          if (nm1p <= 0)
            continue;
          int M1p = ws.uniq_M1p[u1];
          int r1 = ws.uniq_r1[u1];
          for (int u2 = 0; u2 < nu; u2++) {
            int M2 = ws.uniq_M[u2];
            int nm2 = ws.uniq_nm[u2];
            int c2 = ws.uniq_col[u2];
            const double* rho_mm = rho_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
            double* R_mm = ws.R_sub.data() + (size_t)r1 * Nu + c2;
            for (int m1 = 0; m1 < nm1p; m1++) {
              std::memcpy(R_mm + (size_t)m1 * Nu,
                          rho_mm + (ptrdiff_t)m1 * nM,
                          nm2 * sizeof(double));
            }
          }
        }
        ws.W_buf.resize((size_t)K * Nu);
        if ((ptrdiff_t)K * Nu1 * Nu >= 512) {
          double one = 1.0, zero = 0.0;
          dgemm_("N", "N", &Nu, &K, &Nu1, &one,
                 ws.R_sub.data(), &Nu,
                 const_cast<double*>(A1_ptr), &Nu1,
                 &zero, ws.W_buf.data(), &Nu);
        } else {
          for (int g = 0; g < K; g++) {
            const double* a1_g = A1_ptr + (size_t)g * Nu1;
            double* w_g = ws.W_buf.data() + (size_t)g * Nu;
            std::memset(w_g, 0, (size_t)Nu * sizeof(double));
            for (int r = 0; r < Nu1; r++) {
              double a1 = a1_g[r];
              const double* r_row = ws.R_sub.data() + (size_t)r * Nu;
              for (int c = 0; c < Nu; c++)
                w_g[c] += a1 * r_row[c];
            }
          }
        }
        int g_cur = 0;
        for (int s = batch.seg_beg; s < batch.seg_end; s++) {
          const LFCSegRef& seg = segs[s];
          for (int g = 0; g < seg.nG; g++) {
            const double* w_g = ws.W_buf.data() + (size_t)(g_cur + g) * Nu;
            const double* a_g = ws.A_fold.data() + (size_t)(g_cur + g) * Nu;
            double nt = 0.0;
            for (int c = 0; c < Nu; c++)
              nt += w_g[c] * a_g[c];
            nt_G[seg.Ga + g] += nt;
          }
          g_cur += seg.nG;
        }
      } else {
        const double_complex* rho_MM = (const double_complex*)PyArray_DATA(rho_MM_obj);
        pack_Ac_fold_complex(batch, segs.data(), items.data(), phase_W, ws, Nu);
        const double_complex* Ac1_ptr = ws.Ac_fold.data();
        if (Nu1 != Nu) {
          ws.C_sub.resize((size_t)K * Nu1);
          for (int u = 0; u < nu; u++) {
            int nm1p = ws.uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            int col = ws.uniq_col[u];
            int r1 = ws.uniq_r1[u];
            int m1s = ws.uniq_M1p[u] - ws.uniq_M[u];
            for (int g = 0; g < K; g++) {
              std::memcpy(ws.C_sub.data() + (size_t)g * Nu1 + r1,
                          ws.Ac_fold.data() + (size_t)g * Nu + col + m1s,
                          (size_t)nm1p * sizeof(double_complex));
            }
          }
          Ac1_ptr = ws.C_sub.data();
        }
        ws.Rc_sub.resize((size_t)Nu1 * Nu);
        for (int u1 = 0; u1 < nu; u1++) {
          int nm1p = ws.uniq_nm1p[u1];
          if (nm1p <= 0)
            continue;
          int M1p = ws.uniq_M1p[u1];
          int r1 = ws.uniq_r1[u1];
          for (int u2 = 0; u2 < nu; u2++) {
            int M2 = ws.uniq_M[u2];
            int nm2 = ws.uniq_nm[u2];
            int c2 = ws.uniq_col[u2];
            const double_complex* rho_mm = rho_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
            double_complex* R_mm = ws.Rc_sub.data() + (size_t)r1 * Nu + c2;
            for (int m1 = 0; m1 < nm1p; m1++) {
              std::memcpy(R_mm + (size_t)m1 * Nu,
                          rho_mm + (ptrdiff_t)m1 * nM,
                          (size_t)nm2 * sizeof(double_complex));
            }
          }
        }
        ws.Wc_buf.resize((size_t)K * Nu);
        if ((ptrdiff_t)K * Nu1 * Nu >= 128) {
          double_complex one(1.0, 0.0), zero(0.0, 0.0);
          myzgemm("N", "N", &Nu, &K, &Nu1, &one,
                  ws.Rc_sub.data(), &Nu,
                  const_cast<double_complex*>(Ac1_ptr), &Nu1,
                  &zero, ws.Wc_buf.data(), &Nu);
        } else {
          for (int g = 0; g < K; g++) {
            const double_complex* a1_g = Ac1_ptr + (size_t)g * Nu1;
            double_complex* w_g = ws.Wc_buf.data() + (size_t)g * Nu;
            std::fill_n(w_g, Nu, double_complex(0.0, 0.0));
            for (int r = 0; r < Nu1; r++) {
              double_complex a1 = a1_g[r];
              const double_complex* r_row = ws.Rc_sub.data() + (size_t)r * Nu;
              for (int c = 0; c < Nu; c++)
                w_g[c] += a1 * r_row[c];
            }
          }
        }
        int g_cur = 0;
        const int two_Nu = 2 * Nu;
        for (int s = batch.seg_beg; s < batch.seg_end; s++) {
          const LFCSegRef& seg = segs[s];
          for (int g = 0; g < seg.nG; g++) {
            const double* w_g = reinterpret_cast<const double*>(
                ws.Wc_buf.data() + (size_t)(g_cur + g) * Nu);
            const double* a_g = reinterpret_cast<const double*>(
                ws.Ac_fold.data() + (size_t)(g_cur + g) * Nu);
            double nt = 0.0;
            for (int c = 0; c < two_Nu; c++)
              nt += w_g[c] * a_g[c];
            nt_G[seg.Ga + g] += nt;
          }
          g_cur += seg.nG;
        }
      }
    };

    int nb = (int)batches.size();
    if (nb > 0) {
      if (max_threads <= 1 || lfc->nB < 16) {
        LFCThreadWS ws;
        for (int b = 0; b < nb; b++)
          process_density_batch(batches[b], ws);
      } else {
        #pragma omp parallel
        {
          LFCThreadWS ws;
          #pragma omp for schedule(dynamic, 1)
          for (int b = 0; b < nb; b++)
            process_density_batch(batches[b], ws);
        }
      }
    }
    (void)k_arg;
    (void)work_gm;
    Py_RETURN_NONE;
  }
#endif

  if (!bloch) {
    const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
    GRID_LOOP_START(lfc, -1, 0) {
      for (int i1 = 0; i1 < ni; i1++) {
        LFVolume* v1 = volume_i[i1];
        int M1 = v1->M;
        int nm1 = v1->nm;

        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm1, Mstop) - M1p;
        if (nm1p <= 0)
          continue;

        memset(work_gm, 0, nG * nm1 * sizeof(double));
        double factor = 1.0;

        int m1end = MIN(nm1, Mstop - M1);
        int m1start = MAX(0, Mstart - M1);

        for (int i2 = i1; i2 < ni; i2++) {
          LFVolume* v2 = volume_i[i2];
          int M2 = v2->M;
          int nm2 = v2->nm;
          const double* rho_mm = rho_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
          for (int g = 0; g < nG; g++) {
            for (int m1 = m1start, m1p = 0; m1 < m1end; m1++, m1p++) {
              for (int m2 = 0; m2 < nm2; m2++) {
                work_gm[g * nm1 + m1] += (v2->A_gm[g * nm2 + m2] *
                                          rho_mm[(ptrdiff_t)m1p * nM + m2] *
                                          factor);
              }
            }
          }
          factor = 2.0;
        }
        int gm1 = 0;
        for (int G = Ga; G < Gb; G++) {
          double nt = 0.0;
          for (int m1 = 0; m1 < nm1; m1++, gm1++) {
            nt += v1->A_gm[gm1] * work_gm[gm1];
          }
          nt_G[G] += nt;
        }
      }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
  }
  else {
    const double_complex* rho_MM = (const double_complex*)PyArray_DATA(rho_MM_obj);
    GRID_LOOP_START(lfc, k, 0) {
      for (int i1 = 0; i1 < ni; i1++) {
        LFVolume* v1 = volume_i[i1];
        int M1 = v1->M;
        int nm1 = v1->nm;

        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm1, Mstop) - M1p;
        if (nm1p <= 0)
          continue;

        memset(work_gm, 0, nG * nm1 * sizeof(double));
        double_complex factor = 1.0;

        int m1end = MIN(nm1, Mstop - M1);
        int m1start = MAX(0, Mstart - M1);

        for (int i2 = i1; i2 < ni; i2++) {
          if (i2 > i1)
            factor = 2.0 * phase_i[i1] * conj(phase_i[i2]);

          double rfactor = creal(factor);
          double ifactor = cimag(factor);

          LFVolume* v2 = volume_i[i2];
          const double* A2_gm = v2->A_gm;
          int M2 = v2->M;
          int nm2 = v2->nm;
          const double_complex* rho_mm = rho_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
          double rrho, irho, rwork, iwork;
          double_complex rho;
          for (int g = 0; g < nG; g++) {
            int gnm1 = g * nm1;
            int gnm2 = g * nm2;
            for (int m1 = m1start, m1p = 0; m1 < m1end; m1++, m1p++) {
              ptrdiff_t m1pnM = (ptrdiff_t)m1p * nM;
              iwork = 0;
              rwork = 0;
              for (int m2 = 0; m2 < nm2; m2++) {
                rho = rho_mm[m1pnM + m2];
                rrho = creal(rho);
                irho = cimag(rho);
                rwork += A2_gm[gnm2 + m2] * rrho;
                iwork += A2_gm[gnm2 + m2] * irho;
              }
              work_gm[m1 + gnm1] += rwork * rfactor - iwork * ifactor;
            }
          }
        }
        int gm1 = 0;
        const double* A1_gm = v1->A_gm;
        for (int G = Ga; G < Gb; G++) {
          double nt = 0.0;
          for (int m1 = 0; m1 < nm1; m1++, gm1++) {
            nt += A1_gm[gm1] * work_gm[gm1];
          }
          nt_G[G] += nt;
        }
      }
    }
    GRID_LOOP_STOP(lfc, k, 0);
  }
  Py_RETURN_NONE;
}

PyObject* construct_density1(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* f_M_obj;
  PyArrayObject* nt_G_obj;

  if (!PyArg_ParseTuple(args, "OO", &f_M_obj, &nt_G_obj))
    return NULL;

  const double* f_M = (const double*)PyArray_DATA(f_M_obj);
  double* nt_G = (double*)PyArray_DATA(nt_G_obj);

  GRID_LOOP_START(lfc, -1, 0) {
    for (int i = 0; i < ni; i++) {
      LFVolume* v = volume_i[i];
      const double* A_gm = v->A_gm;
      const double* f_m = f_M + v->M;
      int nm = v->nm;
      for (int g = 0; g < nG; g++) {
        const double* A_m = A_gm + (size_t)g * nm;
        double sum = 0.0;
        for (int m = 0; m < nm; m++) {
          double a = A_m[m];
          sum += a * a * f_m[m];
        }
        nt_G[Ga + g] += sum;
      }
    }
  }
  GRID_LOOP_STOP(lfc, -1, 0);
  Py_RETURN_NONE;
}

static PyObject* construct_density_x_impl(
    LFCObject *lfc,
    double* nt_G,
    const int* x_W,
    int Mstart,
    int Mstop,
    int nM,
    int n_x_out,
    const int* x_map,
    int n_x_map,
    const double* rho_xMM,
    const double* rho_0,
    const double* const* R_sub_ptrs,
    const int* sub_nrows,
    const int* sub_ncols,
    const int* row_map_xM,
    const int* col_map_xM,
    int batch_offset = 0,
    int batch_stride = 1,
    int ncomp = 1,
    size_t nt_cstride = 0)
{
  int Mloc = Mstop - Mstart;
  if (Mloc <= 0 || nM <= 0 || n_x_out <= 0 || ncomp <= 0)
    Py_RETURN_NONE;
  if (batch_stride < 1 || batch_offset < 0 || batch_offset >= batch_stride) {
    PyErr_SetString(PyExc_ValueError,
                    "Invalid batch_offset/batch_stride.");
    return NULL;
  }

#ifndef GPAW_WITHOUT_BLAS
  size_t xstride = (size_t)Mloc * nM;
  size_t rho_cstride = (size_t)n_x_out * xstride;
  const int nW = lfc->nW;
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = omp_get_max_threads();
#endif
  const int B_G = 64;
  const int MAX_NW = (nM > 512) ? 512 : 720;

  struct DenXWS {
    std::vector<double> A_batch, A1_batch, W_acc, R_sub;
  };

  std::vector<uint8_t> has_row_W(nW, 0);
  for (int W = 0; W < nW; W++) {
    int M = lfc->volume_W[W].M;
    int nm = lfc->volume_W[W].nm;
    has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
  }

  const LFCPanelPlan& plan = get_or_build_panel_plan(
      lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop, x_W);
  const std::vector<LFCPanelBatch>& batches = plan.batches;
  const bool panels_cached = plan.panels_cached;

  auto process_density_x_batch = [&](const LFCPanelBatch& pb, DenXWS& ws) {
    if (pb.NW1 <= 0 || pb.NW <= 0)
      return;

    int K = pb.batch_G;
    int NW = pb.NW;
    int NW1 = pb.NW1;
    const double* A_ptr = nullptr;
    const double* A1_ptr = nullptr;

    if (panels_cached) {
      A_ptr = pb.A_batch.data();
      A1_ptr = pb.same_A1 ? pb.A_batch.data() : pb.A1_batch.data();
    } else {
      ws.A_batch.assign((size_t)K * NW, 0.0);
      if (!pb.same_A1)
        ws.A1_batch.assign((size_t)K * NW1, 0.0);
      for (const auto& sm : pb.seg_meta) {
        for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
          const LFCItemCopyMeta& im = pb.item_meta[idx];
          for (int g = 0; g < sm.nG; g++) {
            std::memcpy(ws.A_batch.data() + (size_t)(sm.g_cur + g) * NW + im.c2,
                        im.A_gm + (size_t)g * im.nm, (size_t)im.nm * sizeof(double));
          }
          if (!pb.same_A1 && im.r1 >= 0) {
            for (int g = 0; g < sm.nG; g++) {
              std::memcpy(ws.A1_batch.data() + (size_t)(sm.g_cur + g) * NW1 + im.r1,
                          im.A_gm + (size_t)g * im.nm + im.m1s,
                          (size_t)im.nm1p * sizeof(double));
            }
          }
        }
      }
      A_ptr = ws.A_batch.data();
      A1_ptr = pb.same_A1 ? ws.A_batch.data() : ws.A1_batch.data();
    }

    const int n_xg = (int)pb.x_groups.size();
    const bool have_pairs = !pb.pair_g_beg.empty();
    double one = 1.0;

    for (int comp = 0; comp < ncomp; comp++) {
      const double* rho_comp = (rho_xMM != nullptr)
          ? (rho_xMM + (size_t)comp * rho_cstride)
          : nullptr;
      double* nt_comp = nt_G + (size_t)comp * nt_cstride;

      ws.W_acc.assign((size_t)K * NW, 0.0);
      for (int gx1 = 0; gx1 < n_xg; gx1++) {
        const LFCXGroup& g1 = pb.x_groups[gx1];
        if (g1.r_len <= 0)
          continue;
        for (int gx2 = 0; gx2 <= gx1; gx2++) {
          int g_beg = 0;
          int g_end = K;
          if (have_pairs) {
            int p = gx1 * n_xg + gx2;
            g_beg = pb.pair_g_beg[p];
            g_end = pb.pair_g_end[p];
            if (g_beg >= g_end)
              continue;
          }
          const LFCXGroup& g2 = pb.x_groups[gx2];
          ptrdiff_t x_raw = (ptrdiff_t)g1.x_val - (ptrdiff_t)g2.x_val;
          if (x_raw < 0)
            continue;
          ptrdiff_t x_pt = x_raw;
          if (x_map != nullptr) {
            if (x_raw >= n_x_map)
              continue;
            x_pt = x_map[x_raw];
          }
          if (x_pt < 0 || x_pt >= n_x_out)
            continue;
          int x = (int)x_pt;
          bool sparse_x = (rho_comp == nullptr && x > 0);
          const double* R_x = (rho_comp != nullptr)
              ? (rho_comp + (size_t)x * xstride)
              : ((x == 0) ? rho_0 : R_sub_ptrs[x]);
          if (!R_x)
            continue;
          double factor = (x_raw == 0) ? 1.0 : 2.0;

          int r_len = g1.r_len;
          int c_len = g2.c_len;
          ws.R_sub.resize((size_t)r_len * c_len);

          if (!sparse_x) {
            for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
              const LFCMRun& r1 = pb.row_runs[rr];
              int r_sub_off = r1.panel_off - g1.r_off;
              const double* R_row0 = R_x + (ptrdiff_t)(r1.M_beg - Mstart) * nM;
              for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                const LFCMRun& c2 = pb.col_runs[cr];
                int c_sub_off = c2.panel_off - g2.c_off;
                const double* src_mm = R_row0 + c2.M_beg;
                double* dst_mm = ws.R_sub.data() + (size_t)r_sub_off * c_len + c_sub_off;
                for (int m1 = 0; m1 < r1.len; m1++) {
                  std::memcpy(dst_mm + (size_t)m1 * c_len,
                              src_mm + (ptrdiff_t)m1 * nM,
                              (size_t)c2.len * sizeof(double));
                }
              }
            }
          } else {
            const int* rmap_x = row_map_xM + (size_t)x * Mloc;
            const int* cmap_x = col_map_xM + (size_t)x * nM;
            const int sub_nr = sub_nrows[x];
            const int sub_nc = sub_ncols[x];
            for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
              const LFCMRun& r1 = pb.row_runs[rr];
              int r_sub_off = r1.panel_off - g1.r_off;
              const int* rmap = rmap_x + (r1.M_beg - Mstart);
              for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                const LFCMRun& c2 = pb.col_runs[cr];
                int c_sub_off = c2.panel_off - g2.c_off;
                const int* cm2 = cmap_x + c2.M_beg;
                for (int m1 = 0; m1 < r1.len; m1++) {
                  double* dst = ws.R_sub.data() +
                      (size_t)(r_sub_off + m1) * c_len + c_sub_off;
                  int rm = rmap[m1];
                  if ((unsigned)rm >= (unsigned)sub_nr) {
                    std::memset(dst, 0, (size_t)c2.len * sizeof(double));
                  } else {
                    const double* src = R_x + (size_t)rm * sub_nc;
                    for (int m2 = 0; m2 < c2.len; m2++) {
                      int cm = cm2[m2];
                      dst[m2] = ((unsigned)cm < (unsigned)sub_nc) ? src[cm] : 0.0;
                    }
                  }
                }
              }
            }
          }

          int K_sub = g_end - g_beg;
          if ((ptrdiff_t)K_sub * r_len * c_len >= 512) {
            dgemm_("N", "N", &c_len, &K_sub, &r_len, &factor,
                   ws.R_sub.data(), &c_len,
                   A1_ptr + (size_t)g_beg * NW1 + g1.r_off, &NW1,
                   &one, ws.W_acc.data() + (size_t)g_beg * NW + g2.c_off, &NW);
          } else {
            for (int g = g_beg; g < g_end; g++) {
              const double* a1_g = A1_ptr + (size_t)g * NW1 + g1.r_off;
              double* w_g = ws.W_acc.data() + (size_t)g * NW + g2.c_off;
              for (int r = 0; r < r_len; r++) {
                double a1 = factor * a1_g[r];
                const double* r_row = ws.R_sub.data() + (size_t)r * c_len;
                for (int c = 0; c < c_len; c++)
                  w_g[c] += a1 * r_row[c];
              }
            }
          }
        }
      }

      for (const auto& sm : pb.seg_meta) {
        for (int g = 0; g < sm.nG; g++) {
          const double* w_g = ws.W_acc.data() + (size_t)(sm.g_cur + g) * NW;
          const double* a_g = A_ptr + (size_t)(sm.g_cur + g) * NW;
          double nt = 0.0;
          for (int c = 0; c < NW; c++)
            nt += w_g[c] * a_g[c];
          nt_comp[sm.Ga + g] += nt;
        }
      }
    }
  };

  int nb = (int)batches.size();
  int n_work = (batch_offset < nb)
      ? ((nb - 1 - batch_offset) / batch_stride + 1)
      : 0;
  if (n_work > 0) {
    if (max_threads <= 1 || lfc->nB < 16 || n_work <= 1) {
      DenXWS ws;
      for (int bi = 0; bi < n_work; bi++) {
        int b = batch_offset + bi * batch_stride;
        process_density_x_batch(batches[b], ws);
      }
    } else {
      #pragma omp parallel
      {
        DenXWS ws;
        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < n_work; bi++) {
          int b = batch_offset + bi * batch_stride;
          process_density_x_batch(batches[b], ws);
        }
      }
    }
  }
  Py_RETURN_NONE;
#else
  if (batch_offset != 0)
    Py_RETURN_NONE;
  size_t rho_cstride = (size_t)n_x_out * Mloc * nM;
  for (int comp = 0; comp < ncomp; comp++) {
    const double* rho_comp = (rho_xMM != nullptr)
        ? (rho_xMM + (size_t)comp * rho_cstride)
        : nullptr;
    double* nt_comp = nt_G + (size_t)comp * nt_cstride;
    GRID_LOOP_START(lfc, -1, 0) {
      for (int i1 = 0; i1 < ni; i1++) {
        LFVolume* v1 = volume_i[i1];
        int M1 = v1->M;
        int nm1 = v1->nm;
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm1, Mstop) - M1p;
        if (nm1p <= 0)
          continue;
        int x1 = x_W[v1->W];
        int m1s = M1p - M1;
        const double* A1_gm = v1->A_gm;
        for (int i2 = 0; i2 < ni; i2++) {
          LFVolume* v2 = volume_i[i2];
          ptrdiff_t x_raw = (ptrdiff_t)x1 - (ptrdiff_t)x_W[v2->W];
          if (x_raw < 0)
            continue;
          ptrdiff_t x_pt = x_raw;
          if (x_map != nullptr) {
            if (x_raw >= n_x_map)
              continue;
            x_pt = x_map[x_raw];
          }
          if (x_pt < 0 || x_pt >= n_x_out)
            continue;
          int x = (int)x_pt;
          double factor = (x_raw == 0) ? 1.0 : 2.0;
          int M2 = v2->M;
          int nm2 = v2->nm;
          const double* A2_gm = v2->A_gm;
          if (rho_comp != nullptr || x == 0) {
            const double* R_base = (rho_comp != nullptr)
                ? (rho_comp + (ptrdiff_t)x * Mloc * nM)
                : rho_0;
            const double* R_mm = R_base + (ptrdiff_t)(M1p - Mstart) * nM + M2;
            for (int g = 0; g < nG; g++) {
              const double* a1 = A1_gm + (size_t)g * nm1 + m1s;
              const double* a2 = A2_gm + (size_t)g * nm2;
              double nt = 0.0;
              for (int m1 = 0; m1 < nm1p; m1++) {
                const double* r_row = R_mm + (ptrdiff_t)m1 * nM;
                double a1v = a1[m1];
                for (int m2 = 0; m2 < nm2; m2++)
                  nt += a1v * r_row[m2] * a2[m2];
              }
              nt_comp[Ga + g] += factor * nt;
            }
          } else {
            const double* R_sub = R_sub_ptrs[x];
            if (!R_sub)
              continue;
            int sub_nr = sub_nrows[x];
            int sub_nc = sub_ncols[x];
            const int* rmap = row_map_xM + (size_t)x * Mloc + (M1p - Mstart);
            const int* cmap = col_map_xM + (size_t)x * nM + M2;
            for (int g = 0; g < nG; g++) {
              const double* a1 = A1_gm + (size_t)g * nm1 + m1s;
              const double* a2 = A2_gm + (size_t)g * nm2;
              double nt = 0.0;
              for (int m1 = 0; m1 < nm1p; m1++) {
                int rm = rmap[m1];
                if ((unsigned)rm >= (unsigned)sub_nr)
                  continue;
                const double* r_row = R_sub + (size_t)rm * sub_nc;
                double a1v = a1[m1];
                for (int m2 = 0; m2 < nm2; m2++) {
                  int cm = cmap[m2];
                  if ((unsigned)cm < (unsigned)sub_nc)
                    nt += a1v * r_row[cm] * a2[m2];
                }
              }
              nt_comp[Ga + g] += factor * nt;
            }
          }
        }
      }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
  }
  Py_RETURN_NONE;
#endif
}

PyObject* construct_density_x(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* rho_xMM_obj;
  PyArrayObject* nt_G_obj;
  PyArrayObject* x_W_obj;
  int Mstart;
  int Mstop;
  PyObject* x_map_obj = Py_None;
  int batch_offset = 0;
  int batch_stride = 1;

  if (!PyArg_ParseTuple(args, "OOOii|Oii", &rho_xMM_obj, &nt_G_obj, &x_W_obj,
                        &Mstart, &Mstop, &x_map_obj,
                        &batch_offset, &batch_stride))
    return NULL;

  if (!PyArray_Check(rho_xMM_obj) || !PyArray_Check(nt_G_obj) ||
      !PyArray_Check(x_W_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "construct_density_x expects NumPy arrays.");
    return NULL;
  }
  if (!PyArray_ISCARRAY_RO(rho_xMM_obj) || PyArray_TYPE(rho_xMM_obj) != NPY_DOUBLE ||
      !PyArray_ISCARRAY(nt_G_obj) || PyArray_TYPE(nt_G_obj) != NPY_DOUBLE ||
      !PyArray_ISCARRAY_RO(x_W_obj) || PyArray_TYPE(x_W_obj) != NPY_INT) {
    PyErr_SetString(PyExc_TypeError,
                    "construct_density_x expects contiguous float64/intc arrays.");
    return NULL;
  }
  int rho_ndim = PyArray_NDIM(rho_xMM_obj);
  if ((rho_ndim != 3 && rho_ndim != 4) || PyArray_NDIM(x_W_obj) != 1 ||
      PyArray_SIZE(x_W_obj) < lfc->nW) {
    PyErr_SetString(PyExc_ValueError,
                    "Unexpected array shape in construct_density_x.");
    return NULL;
  }

  int ncomp = 1;
  int n_x_out = 0;
  npy_intp rho_Mloc = 0;
  int nM = 0;
  size_t nt_cstride = (size_t)PyArray_SIZE(nt_G_obj);
  if (rho_ndim == 3) {
    n_x_out = (int)PyArray_DIMS(rho_xMM_obj)[0];
    rho_Mloc = PyArray_DIMS(rho_xMM_obj)[1];
    nM = (int)PyArray_DIMS(rho_xMM_obj)[2];
  } else {
    ncomp = (int)PyArray_DIMS(rho_xMM_obj)[0];
    n_x_out = (int)PyArray_DIMS(rho_xMM_obj)[1];
    rho_Mloc = PyArray_DIMS(rho_xMM_obj)[2];
    nM = (int)PyArray_DIMS(rho_xMM_obj)[3];
    if (PyArray_NDIM(nt_G_obj) < 2 || PyArray_DIMS(nt_G_obj)[0] != ncomp) {
      PyErr_SetString(PyExc_ValueError,
                      "4D rho_cxMM requires nt_cG with matching leading ncomp dimension.");
      return NULL;
    }
    nt_cstride = (ncomp > 0) ? ((size_t)PyArray_SIZE(nt_G_obj) / (size_t)ncomp) : 0;
  }

  const int* x_map = nullptr;
  int n_x_map = 0;
  if (x_map_obj != Py_None) {
    if (!PyArray_Check(x_map_obj) ||
        !PyArray_ISCARRAY_RO((PyArrayObject*)x_map_obj) ||
        PyArray_TYPE((PyArrayObject*)x_map_obj) != NPY_INT) {
      PyErr_SetString(PyExc_TypeError,
                      "x_map must be a contiguous intc NumPy array.");
      return NULL;
    }
    x_map = (const int*)PyArray_DATA((PyArrayObject*)x_map_obj);
    n_x_map = (int)PyArray_SIZE((PyArrayObject*)x_map_obj);
  }
  if (Mstop <= Mstart || nM <= 0 || n_x_out <= 0 || ncomp <= 0)
    Py_RETURN_NONE;

  npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
  npy_intp req_M = 0;
  for (int W = 0; W < lfc->nW; W++) {
    npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
    if (end_M > req_M)
      req_M = end_M;
  }
  if (Mstart < 0 || rho_Mloc != (npy_intp)(Mstop - Mstart) ||
      nM < req_M || (npy_intp)nt_cstride < req_G) {
    PyErr_SetString(PyExc_ValueError,
                    "Array bounds too small for LFC volumes in construct_density_x.");
    return NULL;
  }

  const double* rho_xMM = (const double*)PyArray_DATA(rho_xMM_obj);
  double* nt_G = (double*)PyArray_DATA(nt_G_obj);
  const int* x_W = (const int*)PyArray_DATA(x_W_obj);
  return construct_density_x_impl(
      lfc, nt_G, x_W, Mstart, Mstop, nM, n_x_out, x_map, n_x_map,
      rho_xMM, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      batch_offset, batch_stride, ncomp, nt_cstride);
}

PyObject* construct_density_x_sparse(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* rho_0_obj;
  PyObject* R_sub_list_obj;
  PyArrayObject* row_map_obj;
  PyArrayObject* col_map_obj;
  PyArrayObject* nt_G_obj;
  PyArrayObject* x_W_obj;
  int Mstart;
  int Mstop;
  PyObject* x_map_obj = Py_None;
  int batch_offset = 0;
  int batch_stride = 1;

  if (!PyArg_ParseTuple(args, "OOOOOOii|Oii", &rho_0_obj, &R_sub_list_obj,
                        &row_map_obj, &col_map_obj, &nt_G_obj,
                        &x_W_obj, &Mstart, &Mstop, &x_map_obj,
                        &batch_offset, &batch_stride))
    return NULL;

  if (!PyArray_Check(rho_0_obj) || !PyArray_Check(row_map_obj) ||
      !PyArray_Check(col_map_obj) || !PyArray_Check(nt_G_obj) ||
      !PyArray_Check(x_W_obj) || !PySequence_Check(R_sub_list_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "construct_density_x_sparse expects NumPy arrays and sequence.");
    return NULL;
  }
  if (!PyArray_ISCARRAY_RO(rho_0_obj) || PyArray_TYPE(rho_0_obj) != NPY_DOUBLE ||
      !PyArray_ISCARRAY_RO(row_map_obj) || PyArray_TYPE(row_map_obj) != NPY_INT ||
      !PyArray_ISCARRAY_RO(col_map_obj) || PyArray_TYPE(col_map_obj) != NPY_INT ||
      !PyArray_ISCARRAY(nt_G_obj) || PyArray_TYPE(nt_G_obj) != NPY_DOUBLE ||
      !PyArray_ISCARRAY_RO(x_W_obj) || PyArray_TYPE(x_W_obj) != NPY_INT) {
    PyErr_SetString(PyExc_TypeError,
                    "construct_density_x_sparse expects contiguous float64/intc arrays.");
    return NULL;
  }
  if (PyArray_NDIM(rho_0_obj) != 2 || PyArray_NDIM(row_map_obj) != 2 ||
      PyArray_NDIM(col_map_obj) != 2 || PyArray_NDIM(x_W_obj) != 1 ||
      PyArray_SIZE(x_W_obj) < lfc->nW) {
    PyErr_SetString(PyExc_ValueError,
                    "Unexpected array shape in construct_density_x_sparse.");
    return NULL;
  }

  int n_x_out = (int)PyArray_DIMS(row_map_obj)[0];
  int Mloc = MAX(0, Mstop - Mstart);
  int nM = (int)PyArray_DIMS(rho_0_obj)[1];
  if (PyArray_DIMS(col_map_obj)[0] != n_x_out ||
      PyArray_DIMS(row_map_obj)[1] != Mloc ||
      PyArray_DIMS(col_map_obj)[1] != nM ||
      PySequence_Size(R_sub_list_obj) != n_x_out) {
    PyErr_SetString(PyExc_ValueError,
                    "Mismatched dimensions in construct_density_x_sparse.");
    return NULL;
  }

  const int* x_map = nullptr;
  int n_x_map = 0;
  if (x_map_obj != Py_None) {
    if (!PyArray_Check(x_map_obj) ||
        !PyArray_ISCARRAY_RO((PyArrayObject*)x_map_obj) ||
        PyArray_TYPE((PyArrayObject*)x_map_obj) != NPY_INT) {
      PyErr_SetString(PyExc_TypeError,
                      "x_map must be a contiguous intc NumPy array.");
      return NULL;
    }
    x_map = (const int*)PyArray_DATA((PyArrayObject*)x_map_obj);
    n_x_map = (int)PyArray_SIZE((PyArrayObject*)x_map_obj);
  }

  if (Mstop <= Mstart || nM <= 0 || n_x_out <= 0)
    Py_RETURN_NONE;

  npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
  npy_intp req_M = 0;
  for (int W = 0; W < lfc->nW; W++) {
    npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
    if (end_M > req_M)
      req_M = end_M;
  }
  if (Mstart < 0 || PyArray_DIMS(rho_0_obj)[0] < Mloc ||
      nM < req_M || PyArray_SIZE(nt_G_obj) < req_G) {
    PyErr_SetString(PyExc_ValueError,
                    "Array bounds too small for LFC volumes in construct_density_x_sparse.");
    return NULL;
  }

  std::vector<const double*> R_sub_ptrs(n_x_out, nullptr);
  std::vector<int> sub_nrows(n_x_out, 0);
  std::vector<int> sub_ncols(n_x_out, 0);
  std::vector<PyObject*> borrowed_refs;
  for (int x = 1; x < n_x_out; x++) {
    PyObject* item = PySequence_GetItem(R_sub_list_obj, x);
    if (!item) {
      for (PyObject* r : borrowed_refs) Py_DECREF(r);
      return NULL;
    }
    borrowed_refs.push_back(item);
    if (item == Py_None)
      continue;
    if (!PyArray_Check(item) ||
        !PyArray_ISCARRAY_RO((PyArrayObject*)item) ||
        PyArray_TYPE((PyArrayObject*)item) != NPY_DOUBLE ||
        PyArray_NDIM((PyArrayObject*)item) != 2) {
      for (PyObject* r : borrowed_refs) Py_DECREF(r);
      PyErr_SetString(PyExc_TypeError,
                      "R_sub entries must be contiguous 2D float64 arrays or None.");
      return NULL;
    }
    PyArrayObject* arr = (PyArrayObject*)item;
    if (PyArray_SIZE(arr) > 0) {
      R_sub_ptrs[x] = (const double*)PyArray_DATA(arr);
      sub_nrows[x] = (int)PyArray_DIMS(arr)[0];
      sub_ncols[x] = (int)PyArray_DIMS(arr)[1];
    }
  }

  double* nt_G = (double*)PyArray_DATA(nt_G_obj);
  const double* rho_0 = (const double*)PyArray_DATA(rho_0_obj);
  const int* x_W = (const int*)PyArray_DATA(x_W_obj);
  const int* row_map = (const int*)PyArray_DATA(row_map_obj);
  const int* col_map = (const int*)PyArray_DATA(col_map_obj);

  PyObject* res = construct_density_x_impl(
      lfc, nt_G, x_W, Mstart, Mstop, nM, n_x_out, x_map, n_x_map,
      nullptr, rho_0, R_sub_ptrs.data(), sub_nrows.data(), sub_ncols.data(),
      row_map, col_map, batch_offset, batch_stride, 1,
      (size_t)PyArray_SIZE(nt_G_obj));
  for (PyObject* r : borrowed_refs) Py_DECREF(r);
  return res;
}

PyObject* lcao_to_grid(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* c_M_obj;
  PyArrayObject* psit_G_obj;
  int k;

  if (!PyArg_ParseTuple(args, "OOi", &c_M_obj, &psit_G_obj, &k))
    return NULL;

  if (!PyArray_Check(c_M_obj) || !PyArray_Check(psit_G_obj)) {
    PyErr_SetString(PyExc_TypeError, "lcao_to_grid expects NumPy arrays.");
    return NULL;
  }
  int dt_c = PyArray_TYPE(c_M_obj);
  int dt_g = PyArray_TYPE(psit_G_obj);
  if ((dt_c != NPY_DOUBLE && dt_c != NPY_CDOUBLE) || dt_c != dt_g ||
      (lfc->bloch_boundary_conditions && dt_c != NPY_CDOUBLE)) {
    PyErr_SetString(
        PyExc_TypeError,
        "lcao_to_grid expects matching float64/complex128 (or complex128 for k-points) arrays.");
    return NULL;
  }
  if (!PyArray_ISCARRAY_RO(c_M_obj) || !PyArray_ISCARRAY(psit_G_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "lcao_to_grid expects C-contiguous arrays.");
    return NULL;
  }

  int nd_c = PyArray_NDIM(c_M_obj);
  int nd_g = PyArray_NDIM(psit_G_obj);
  if (nd_c < 1 || nd_g < 3) {
    PyErr_SetString(PyExc_ValueError, "Unexpected array dimensions in lcao_to_grid.");
    return NULL;
  }
  if (lfc->bloch_boundary_conditions &&
      (PyArray_TYPE(c_M_obj) != NPY_CDOUBLE ||
       PyArray_TYPE(psit_G_obj) != NPY_CDOUBLE)) {
    PyErr_SetString(PyExc_TypeError,
                    "lcao_to_grid with Bloch phases requires complex128 arrays.");
    return NULL;
  }
  if (!lfc->bloch_boundary_conditions &&
      PyArray_TYPE(c_M_obj) != PyArray_TYPE(psit_G_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "lcao_to_grid requires matching c_M and psit_G dtypes.");
    return NULL;
  }
  npy_intp nx = PyArray_MultiplyList(PyArray_DIMS(c_M_obj), nd_c - 1);
  npy_intp nx_g = PyArray_MultiplyList(PyArray_DIMS(psit_G_obj), nd_g - 3);
  npy_intp Mmax = PyArray_DIMS(c_M_obj)[nd_c - 1];
  npy_intp Gmax = PyArray_MultiplyList(PyArray_DIMS(psit_G_obj) + nd_g - 3, 3);
  if (nx != nx_g) {
    PyErr_SetString(PyExc_ValueError, "Batch size mismatch in lcao_to_grid.");
    return NULL;
  }
  if (lfc->bloch_boundary_conditions && (k < 0 || k >= lfc->nk)) {
    PyErr_SetString(PyExc_IndexError, "k-point index k out of range in lcao_to_grid.");
    return NULL;
  }
  if (nx == 0 || Gmax == 0 || Mmax == 0)
    Py_RETURN_NONE;
  {
    npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
    npy_intp req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
      npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
      if (end_M > req_M)
        req_M = end_M;
    }
    if (Gmax < req_G || Mmax < req_M) {
      PyErr_SetString(PyExc_ValueError,
                      "Array bounds too small for LFC volumes in lcao_to_grid.");
      return NULL;
    }
  }

#ifndef GPAW_WITHOUT_BLAS
  if (!lfc->bloch_boundary_conditions && nx >= 2 &&
      PyArray_ISCARRAY_RO(c_M_obj) && PyArray_ISCARRAY(psit_G_obj) &&
      Mmax <= INT32_MAX &&
      (PyArray_DESCR(c_M_obj)->type_num == NPY_DOUBLE ||
       PyArray_DESCR(c_M_obj)->type_num == NPY_CDOUBLE) &&
      PyArray_DESCR(c_M_obj)->type_num == PyArray_DESCR(psit_G_obj)->type_num) {
    const bool is_complex = (PyArray_DESCR(c_M_obj)->type_num == NPY_CDOUBLE);
    const int B_G = 128;
    const int MAX_NW = 512;
    const npy_intp BX = 128;
    const LFVolume* vol_W = lfc->volume_W;
    int Mmax_i = (int)Mmax;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif

    // L2-cache-resident dense single-thread fast path (Wave-2/Wave-3 guard)
    if (!is_complex && Mmax <= 320 && max_threads <= 1 &&
        nx <= INT32_MAX && Gmax <= INT32_MAX) {
      const double* c_xM = (const double*)PyArray_DATA(c_M_obj);
      double* psit_xG = (double*)PyArray_DATA(psit_G_obj);
      int nx_i = (int)nx;
      int Gmax_i = (int)Gmax;
      int Mcur = Mmax_i;
      int B_G_dense = std::max(32, std::min(192, 16384 / std::max(1, Mcur)));
      std::vector<double> tmp_GM((size_t)B_G_dense * Mcur);
      bool chunk_active = false;
      int G0 = 0;
      int G_hi = 0;
      auto flush_lcao_real = [&]() {
        if (!chunk_active)
          return;
        int cnt = G_hi - G0;
        if (cnt > 0) {
          double one = 1.0;
          dgemm_("T", "N", &cnt, &nx_i, &Mcur, &one,
                 tmp_GM.data(), &Mcur,
                 const_cast<double*>(c_xM), &Mmax_i,
                 &one, psit_xG + G0, &Gmax_i);
        }
        chunk_active = false;
      };
      GRID_LOOP_START(lfc, -1, 0) {
        int g_pos = Ga;
        while (g_pos < Gb) {
          if (chunk_active && g_pos >= G0 + B_G_dense)
            flush_lcao_real();
          if (!chunk_active) {
            G0 = g_pos;
            G_hi = g_pos;
            int zlen = std::min(B_G_dense, Gmax_i - G0);
            std::memset(tmp_GM.data(), 0,
                        (size_t)zlen * Mcur * sizeof(double));
            chunk_active = true;
          }
          int g_end = std::min(Gb, G0 + B_G_dense);
          int cnt = g_end - g_pos;
          G_hi = std::max(G_hi, g_end);
          for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            int M1 = v->M;
            int nm = v->nm;
            const double* A_gm = v->A_gm + (size_t)(g_pos - Ga) * nm;
            for (int g = 0; g < cnt; g++) {
              double* dst = tmp_GM.data() + (size_t)(g_pos - G0 + g) * Mcur + M1;
              const double* src = A_gm + (size_t)g * nm;
              for (int m = 0; m < nm; m++)
                dst[m] += src[m];
            }
          }
          g_pos = g_end;
        }
      }
      GRID_LOOP_STOP(lfc, -1, 0);
      flush_lcao_real();
      Py_RETURN_NONE;
    }

    // Batched active-M-folded OpenMP + dgemm path
    const LFCBatchPlan& plan = get_or_build_batch_plan(
        lfc, B_G, MAX_NW, nullptr, 0, 0);
    const std::vector<LFCSegRef>& segs = plan.segs;
    const std::vector<LFCSegItem>& items = plan.items;
    const std::vector<LFCBatchDesc>& batches = plan.batches;

    auto process_lcao_gamma_batch = [&](const LFCBatchDesc& batch,
                                        LFCThreadWS& ws) {
      int Nu = 0, Nu1 = 0;
      fold_batch_items(batch, segs.data(), items.data(), vol_W,
                       Mmax_i, 0, Mmax_i, ws, Nu, Nu1);
      if (Nu <= 0)
        return;
      int nu = (int)ws.uniq_M.size();
      int K = batch.batch_G;
      pack_A_fold_real(batch, segs.data(), items.data(), ws, Nu);

      double one = 1.0, zero = 0.0;
      if (!is_complex) {
        const double* c_xM = (const double*)PyArray_DATA(c_M_obj);
        double* psit_xG = (double*)PyArray_DATA(psit_G_obj);
        for (npy_intp x0 = 0; x0 < nx; x0 += BX) {
          int bx = (int)std::min(BX, nx - x0);
          ws.B_buf.resize((size_t)bx * Nu);
          ws.W_buf.resize((size_t)bx * K);
          for (int b = 0; b < bx; b++) {
            const double* c_row = c_xM + (ptrdiff_t)(x0 + b) * Mmax;
            double* dst_row = ws.B_buf.data() + (size_t)b * Nu;
            for (int u = 0; u < nu; u++) {
              std::memcpy(dst_row + ws.uniq_col[u],
                          c_row + ws.uniq_M[u],
                          (size_t)ws.uniq_nm[u] * sizeof(double));
            }
          }
          dgemm_("T", "N", &K, &bx, &Nu, &one,
                 ws.A_fold.data(), &Nu,
                 ws.B_buf.data(), &Nu,
                 &zero, ws.W_buf.data(), &K);
          for (int b = 0; b < bx; b++) {
            double* psit_row = psit_xG + (ptrdiff_t)(x0 + b) * Gmax;
            const double* out_row = ws.W_buf.data() + (size_t)b * K;
            int gc = 0;
            for (int s = batch.seg_beg; s < batch.seg_end; s++) {
              const LFCSegRef& seg = segs[s];
              double* dst = psit_row + seg.Ga;
              const double* src = out_row + gc;
              for (int g = 0; g < seg.nG; g++)
                dst[g] += src[g];
              gc += seg.nG;
            }
          }
        }
      } else {
        const double_complex* c_xM =
            (const double_complex*)PyArray_DATA(c_M_obj);
        double_complex* psit_xG =
            (double_complex*)PyArray_DATA(psit_G_obj);
        for (npy_intp x0 = 0; x0 < nx; x0 += BX) {
          int bx = (int)std::min(BX, nx - x0);
          int two_bx = 2 * bx;
          ws.B_buf.resize((size_t)two_bx * Nu);
          ws.W_buf.resize((size_t)two_bx * K);
          for (int b = 0; b < bx; b++) {
            const double* c_row = reinterpret_cast<const double*>(
                c_xM + (ptrdiff_t)(x0 + b) * Mmax);
            double* dr = ws.B_buf.data() + (size_t)b * Nu;
            double* di = ws.B_buf.data() + (size_t)(bx + b) * Nu;
            for (int u = 0; u < nu; u++) {
              const double* src = c_row + 2 * ws.uniq_M[u];
              int col = ws.uniq_col[u];
              int nm = ws.uniq_nm[u];
              for (int m = 0; m < nm; m++) {
                dr[col + m] = src[2 * m];
                di[col + m] = src[2 * m + 1];
              }
            }
          }
          dgemm_("T", "N", &K, &two_bx, &Nu, &one,
                 ws.A_fold.data(), &Nu,
                 ws.B_buf.data(), &Nu,
                 &zero, ws.W_buf.data(), &K);
          for (int b = 0; b < bx; b++) {
            double* psit_row = reinterpret_cast<double*>(
                psit_xG + (ptrdiff_t)(x0 + b) * Gmax);
            const double* or_row = ws.W_buf.data() + (size_t)b * K;
            const double* oi_row = ws.W_buf.data() + (size_t)(bx + b) * K;
            int gc = 0;
            for (int s = batch.seg_beg; s < batch.seg_end; s++) {
              const LFCSegRef& seg = segs[s];
              double* dst = psit_row + 2 * seg.Ga;
              for (int g = 0; g < seg.nG; g++) {
                dst[2 * g] += or_row[gc + g];
                dst[2 * g + 1] += oi_row[gc + g];
              }
              gc += seg.nG;
            }
          }
        }
      }
    };

    int nb = (int)batches.size();
    if (nb > 0) {
      if (max_threads <= 1 || lfc->nB < 16) {
        LFCThreadWS ws;
        for (int b = 0; b < nb; b++)
          process_lcao_gamma_batch(batches[b], ws);
      } else {
        #pragma omp parallel
        {
          LFCThreadWS ws;
          #pragma omp for schedule(dynamic, 1)
          for (int b = 0; b < nb; b++)
            process_lcao_gamma_batch(batches[b], ws);
        }
      }
    }
    Py_RETURN_NONE;
  }
#endif

  if (!lfc->bloch_boundary_conditions) {
    if (PyArray_DESCR(c_M_obj)->type_num == NPY_DOUBLE) {
      const double* c_xM = (const double*)PyArray_DATA(c_M_obj);
      double* psit_xG = (double*)PyArray_DATA(psit_G_obj);
      for (npy_intp x = 0; x < nx; x++) {
        const double* c_M = c_xM + (ptrdiff_t)x * Mmax;
        double* psit_G = psit_xG + (ptrdiff_t)x * Gmax;
        GRID_LOOP_START(lfc, -1, 0) {
          for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            for (int gm = 0, G = Ga; G < Gb; G++) {
              for (int m = 0; m < v->nm; m++, gm++) {
                psit_G[G] += v->A_gm[gm] * c_M[v->M + m];
              }
            }
          }
        }
        GRID_LOOP_STOP(lfc, -1, 0);
      }
    }
    else {
      const double_complex* c_xM =
          (const double_complex*)PyArray_DATA(c_M_obj);
      double_complex* psit_xG = (double_complex*)PyArray_DATA(psit_G_obj);
      for (npy_intp x = 0; x < nx; x++) {
        const double_complex* c_M = c_xM + (ptrdiff_t)x * Mmax;
        double_complex* psit_G = psit_xG + (ptrdiff_t)x * Gmax;
        GRID_LOOP_START(lfc, -1, 0) {
          for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            for (int gm = 0, G = Ga; G < Gb; G++) {
              for (int m = 0; m < v->nm; m++, gm++) {
                psit_G[G] += v->A_gm[gm] * c_M[v->M + m];
              }
            }
          }
        }
        GRID_LOOP_STOP(lfc, -1, 0);
      }
    }
  }
  else {
    const double_complex* c_xM = (const double_complex*)PyArray_DATA(c_M_obj);
    double_complex* psit_xG = (double_complex*)PyArray_DATA(psit_G_obj);
    for (npy_intp x = 0; x < nx; x++) {
      const double_complex* c_M = c_xM + (ptrdiff_t)x * Mmax;
      double_complex* psit_G = psit_xG + (ptrdiff_t)x * Gmax;
      GRID_LOOP_START(lfc, k, 0) {
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          double_complex conjphase = conj(phase_i[i]);
          const double* A_gm = v->A_gm;
          const double_complex* c_M1 = c_M + v->M;
          for (int gm = 0, G = Ga; G < Gb; G++) {
            double_complex psit = 0.0;
            for (int m = 0; m < v->nm; m++, gm++) {
              psit += A_gm[gm] * c_M1[m];
            }
            psit_G[G] += psit * conjphase;
          }
        }
      }
      GRID_LOOP_STOP(lfc, k, 0);
    }
  }
  Py_RETURN_NONE;
}

// Faster implementation of lcao_to_grid() function specialized
// for k-points: single-pass GRID_LOOP with active-M folding and OpenMP
PyObject* lcao_to_grid_k(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* c_xM_obj;
    PyArrayObject* psit_xG_obj;
    int k;
    int Mblock;

    if (!PyArg_ParseTuple(args, "OOii", &c_xM_obj, &psit_xG_obj, &k,
                          &Mblock))
        return NULL;

    const double_complex* c_xM = (const double_complex*)PyArray_DATA(c_xM_obj);
    double_complex* psit_xG = (double_complex*)PyArray_DATA(psit_xG_obj);

    int nd = PyArray_NDIM(psit_xG_obj);
    npy_intp* dims = PyArray_DIMS(psit_xG_obj);
    npy_intp nx = PyArray_MultiplyList(dims, nd - 3);
    npy_intp Gmax = PyArray_MultiplyList(dims + nd - 3, 3);
    npy_intp Mmax = PyArray_DIMS(c_xM_obj)[PyArray_NDIM(c_xM_obj) - 1];
    if (nx == 0 || Gmax == 0 || Mmax == 0)
        Py_RETURN_NONE;

#ifndef GPAW_WITHOUT_BLAS
    if (Mmax <= INT32_MAX) {
        const int B_G = 128;
        const int MAX_NW = 512;
        const npy_intp BX = 128;
        const LFVolume* vol_W = lfc->volume_W;
        int Mmax_i = (int)Mmax;

        int max_threads = 1;
#ifdef _OPENMP
        max_threads = omp_get_max_threads();
#endif

        if (Mmax <= 320 && max_threads <= 1 &&
            nx <= INT32_MAX && Gmax <= INT32_MAX) {
            int nx_i = (int)nx;
            int Gmax_i = (int)Gmax;
            int Mcur = Mmax_i;
            int B_G_dense = std::max(32, std::min(192, 16384 / std::max(1, Mcur)));
            std::vector<double_complex> tmp_GM((size_t)B_G_dense * Mcur);
            bool chunk_active = false;
            int G0 = 0;
            int G_hi = 0;
            auto flush_lcao = [&]() {
                if (!chunk_active)
                    return;
                int cnt = G_hi - G0;
                if (cnt > 0) {
                    double_complex one(1.0, 0.0);
                    myzgemm("C", "N", &cnt, &nx_i, &Mcur, &one,
                            tmp_GM.data(), &Mcur,
                            const_cast<double_complex*>(c_xM), &Mmax_i,
                            &one, psit_xG + G0, &Gmax_i);
                }
                chunk_active = false;
            };
            GRID_LOOP_START(lfc, k, 0) {
                int g_pos = Ga;
                while (g_pos < Gb) {
                    if (chunk_active && g_pos >= G0 + B_G_dense)
                        flush_lcao();
                    if (!chunk_active) {
                        G0 = g_pos;
                        G_hi = g_pos;
                        int zlen = std::min(B_G_dense, Gmax_i - G0);
                        std::memset(reinterpret_cast<double*>(tmp_GM.data()), 0,
                                    2 * (size_t)zlen * Mcur * sizeof(double));
                        chunk_active = true;
                    }
                    int g_end = std::min(Gb, G0 + B_G_dense);
                    int cnt = g_end - g_pos;
                    G_hi = std::max(G_hi, g_end);
                    double* dst_base = reinterpret_cast<double*>(tmp_GM.data());
                    for (int i = 0; i < ni; i++) {
                        LFVolume* v = volume_i[i];
                        int M1 = v->M;
                        int nm = v->nm;
                        double pr = creal(phase_i[i]);
                        double pi = cimag(phase_i[i]);
                        const double* A_gm = v->A_gm + (size_t)(g_pos - Ga) * nm;
                        for (int g = 0; g < cnt; g++) {
                            double* dst = dst_base + 2 * ((size_t)(g_pos - G0 + g) * Mcur + M1);
                            const double* src = A_gm + (size_t)g * nm;
                            for (int m = 0; m < nm; m++) {
                                double a = src[m];
                                dst[2 * m] += pr * a;
                                dst[2 * m + 1] += pi * a;
                            }
                        }
                    }
                    g_pos = g_end;
                }
            }
            GRID_LOOP_STOP(lfc, k, 0);
            flush_lcao();
            (void)Mblock;
            Py_RETURN_NONE;
        }

        const LFCBatchPlan& plan = get_or_build_batch_plan(
            lfc, B_G, MAX_NW, nullptr, 0, 0);
        const std::vector<LFCSegRef>& segs = plan.segs;
        const std::vector<LFCSegItem>& items = plan.items;
        const std::vector<LFCBatchDesc>& batches = plan.batches;
        const double_complex* phase_W = lfc->phase_kW + k * lfc->nW;

        auto process_lcao_k_batch = [&](const LFCBatchDesc& batch, LFCThreadWS& ws) {
            int Nu = 0, Nu1 = 0;
            fold_batch_items(batch, segs.data(), items.data(), vol_W,
                             Mmax_i, 0, Mmax_i, ws, Nu, Nu1);
            if (Nu <= 0)
                return;
            int nu = (int)ws.uniq_M.size();
            int K = batch.batch_G;

            // Pack complex Phi_buf of shape (K, Nu) using ws.A_fold storage
            ws.A_fold.assign((size_t)2 * K * Nu, 0.0);
            double* phi_d = ws.A_fold.data();
            double_complex* phi_c = reinterpret_cast<double_complex*>(phi_d);
            int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;
            int g_cur = 0;
            for (int s = batch.seg_beg; s < batch.seg_end; s++) {
                const LFCSegRef& seg = segs[s];
                for (int it_k = 0; it_k < seg.ni; it_k++) {
                    int it_idx = seg.item_off + it_k;
                    int u = ws.item_u[it_idx - base_item];
                    int col = ws.uniq_col[u];
                    int nm = ws.uniq_nm[u];
                    double_complex ph = phase_W[items[it_idx].W];
                    double pr = creal(ph);
                    double pi = cimag(ph);
                    const double* A_gm = items[it_idx].A_gm;
                    for (int g = 0; g < seg.nG; g++) {
                        double* dst = phi_d + 2 * ((size_t)(g_cur + g) * Nu + col);
                        const double* src = A_gm + (size_t)g * nm;
                        for (int m = 0; m < nm; m++) {
                            double a = src[m];
                            dst[2 * m] += pr * a;
                            dst[2 * m + 1] += pi * a;
                        }
                    }
                }
                g_cur += seg.nG;
            }

            double_complex one(1.0, 0.0), zero(0.0, 0.0);
            for (npy_intp x0 = 0; x0 < nx; x0 += BX) {
                int bx = (int)std::min(BX, nx - x0);
                ws.C_sub.resize((size_t)bx * Nu);
                ws.Out_c.resize((size_t)bx * K);
                for (int b = 0; b < bx; b++) {
                    const double_complex* c_row = c_xM + (ptrdiff_t)(x0 + b) * Mmax;
                    double_complex* dst_row = ws.C_sub.data() + (size_t)b * Nu;
                    for (int u = 0; u < nu; u++) {
                        std::memcpy(dst_row + ws.uniq_col[u],
                                    c_row + ws.uniq_M[u],
                                    (size_t)ws.uniq_nm[u] * sizeof(double_complex));
                    }
                }
                myzgemm("C", "N", &K, &bx, &Nu, &one,
                        phi_c, &Nu,
                        ws.C_sub.data(), &Nu,
                        &zero, ws.Out_c.data(), &K);

                for (int b = 0; b < bx; b++) {
                    double_complex* psit_row = psit_xG + (ptrdiff_t)(x0 + b) * Gmax;
                    const double_complex* out_row = ws.Out_c.data() + (size_t)b * K;
                    int gc = 0;
                    for (int s = batch.seg_beg; s < batch.seg_end; s++) {
                        const LFCSegRef& seg = segs[s];
                        double_complex* dst = psit_row + seg.Ga;
                        const double_complex* src = out_row + gc;
                        for (int g = 0; g < seg.nG; g++)
                            dst[g] += src[g];
                        gc += seg.nG;
                    }
                }
            }
        };

        int nb = (int)batches.size();
        if (nb > 0) {
            if (max_threads <= 1 || lfc->nB < 16) {
                LFCThreadWS ws;
                for (int b = 0; b < nb; b++)
                    process_lcao_k_batch(batches[b], ws);
            } else {
                #pragma omp parallel
                {
                    LFCThreadWS ws;
                    #pragma omp for schedule(dynamic, 1)
                    for (int b = 0; b < nb; b++)
                        process_lcao_k_batch(batches[b], ws);
                }
            }
        }
        (void)Mblock;
        Py_RETURN_NONE;
    }
#endif

    // Scalar fallback when GPAW_WITHOUT_BLAS or Mmax > INT32_MAX
    GRID_LOOP_START(lfc, k, 0) {
        for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            double_complex conjphase = conj(phase_i[i]);
            const double* A_gm = v->A_gm;
            int nm = v->nm;
            int M = v->M;
            for (npy_intp x = 0; x < nx; x++) {
                const double_complex* c_m = c_xM + (ptrdiff_t)x * Mmax + M;
                double_complex* psit_G = psit_xG + (ptrdiff_t)x * Gmax;
                for (int g = 0; g < nG; g++) {
                    double_complex sum = 0.0;
                    const double* a_m = A_gm + (size_t)g * nm;
                    for (int m = 0; m < nm; m++)
                        sum += a_m[m] * c_m[m];
                    psit_G[Ga + g] += sum * conjphase;
                }
            }
        }
    }
    GRID_LOOP_STOP(lfc, k, 0);
    Py_RETURN_NONE;
}

PyObject* add(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* c_xM_obj;
  PyArrayObject* a_xG_obj;
  int q;

  if (!PyArg_ParseTuple(args, "OOi", &c_xM_obj, &a_xG_obj, &q))
    return NULL;

  if (!PyArray_Check(c_xM_obj) || !PyArray_Check(a_xG_obj)) {
    PyErr_SetString(PyExc_TypeError, "add expects NumPy arrays.");
    return NULL;
  }
  const int expected_type =
      lfc->bloch_boundary_conditions ? NPY_CDOUBLE : NPY_DOUBLE;
  if (!PyArray_ISCARRAY_RO(c_xM_obj) || !PyArray_ISCARRAY(a_xG_obj) ||
      PyArray_TYPE(c_xM_obj) != expected_type ||
      PyArray_TYPE(a_xG_obj) != expected_type) {
    PyErr_SetString(
        PyExc_TypeError,
        "add requires contiguous float64 (Gamma) or complex128 (k) arrays.");
    return NULL;
  }

  int nd = PyArray_NDIM(a_xG_obj);
  if (nd < 3 || PyArray_NDIM(c_xM_obj) < 1) {
    PyErr_SetString(PyExc_ValueError, "Unexpected array dimensions in add.");
    return NULL;
  }
  npy_intp* dims = PyArray_DIMS(a_xG_obj);
  npy_intp nx = PyArray_MultiplyList(dims, nd - 3);
  npy_intp nx_c = PyArray_MultiplyList(PyArray_DIMS(c_xM_obj),
                                       PyArray_NDIM(c_xM_obj) - 1);
  npy_intp grid_nG = PyArray_MultiplyList(dims + nd - 3, 3);
  npy_intp nM = PyArray_DIMS(c_xM_obj)[PyArray_NDIM(c_xM_obj) - 1];
  if (nx != nx_c) {
    PyErr_SetString(PyExc_ValueError, "Batch size mismatch in add.");
    return NULL;
  }
  if (lfc->bloch_boundary_conditions && (q < 0 || q >= lfc->nk)) {
    PyErr_SetString(PyExc_IndexError, "k-point index q out of range in add.");
    return NULL;
  }
  if (nx == 0 || grid_nG == 0)
    Py_RETURN_NONE;
  {
    npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
    npy_intp req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
      npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
      if (end_M > req_M)
        req_M = end_M;
    }
    if (grid_nG < req_G || nM < req_M) {
      PyErr_SetString(PyExc_ValueError,
                      "Array bounds too small for LFC volumes in add.");
      return NULL;
    }
  }

  const npy_intp B = 16;
  const LFCPlanCache& plan = ensure_vol_plan(lfc);
  const LFVolume* vol_W = lfc->volume_W;
  const int nW = lfc->nW;

  #pragma omp parallel if (nx > 1)
  {
    int thread_id = 0;
    int nthreads = 1;
#ifdef _OPENMP
    thread_id = omp_get_thread_num();
    nthreads = omp_get_num_threads();
#endif
    const npy_intp min_chunk = (nx >= 4) ? 4 : 1;
    npy_intp eff_threads = MIN((npy_intp)nthreads,
                               (nx + min_chunk - 1) / min_chunk);
    if (eff_threads < 1)
      eff_threads = 1;
    npy_intp chunk = (nx + eff_threads - 1) / eff_threads;
    npy_intp xstart = (thread_id < eff_threads)
        ? (npy_intp)thread_id * chunk : nx;
    npy_intp xend = MIN(xstart + chunk, nx);

  if (!lfc->bloch_boundary_conditions) {
    const double* c_xM = (const double*)PyArray_DATA(c_xM_obj);
    double* a_xG = (double*)PyArray_DATA(a_xG_obj);
    std::vector<double> a_tile, c_loc;
    for (npy_intp x0 = xstart; x0 < xend; x0 += B) {
      int bx = (int)MIN(B, xend - x0);
      if (bx == 1) {
        const double* c_src = c_xM + (ptrdiff_t)x0 * nM;
        double* a_dst = a_xG + (ptrdiff_t)x0 * grid_nG;
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          const double* c_row = c_src + M;
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            const double* A_ptr = A_base + tile.g_off * nm;
            int g_tile = 0;
            for (int s = tile.seg_beg; s < tile.seg_end; s++) {
              const LFCVolSeg& seg = plan.vol_segs[s];
              double* a_seg = a_dst + seg.Ga;
              for (int g = 0; g < seg.nG; g++, g_tile++) {
                const double* A_row = A_ptr + (size_t)g_tile * nm;
                double sum = 0.0;
                for (int m = 0; m < nm; m++)
                  sum += A_row[m] * c_row[m];
                a_seg[g] += sum;
              }
            }
          }
        }
      } else {
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          c_loc.resize((size_t)bx * nm);
          for (int b = 0; b < bx; b++) {
            std::memcpy(c_loc.data() + (size_t)b * nm,
                        c_xM + (ptrdiff_t)(x0 + b) * nM + M,
                        (size_t)nm * sizeof(double));
          }
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            int tile_G = tile.nG;
            const double* A_ptr = A_base + tile.g_off * nm;
            a_tile.resize((size_t)bx * tile_G);
#ifndef GPAW_WITHOUT_BLAS
            if (tile_G >= 4 || (ptrdiff_t)bx * nm * tile_G >= 64) {
              double one = 1.0, zero = 0.0;
              dgemm_("T", "N", &tile_G, &bx, &nm, &one, A_ptr, &nm,
                     c_loc.data(), &nm, &zero, a_tile.data(), &tile_G);
            } else
#endif
            {
              for (int b = 0; b < bx; b++) {
                const double* c_b = c_loc.data() + (size_t)b * nm;
                double* a_b = a_tile.data() + (size_t)b * tile_G;
                for (int g = 0; g < tile_G; g++) {
                  const double* A_row = A_ptr + (size_t)g * nm;
                  double sum = 0.0;
                  for (int m = 0; m < nm; m++)
                    sum += A_row[m] * c_b[m];
                  a_b[g] = sum;
                }
              }
            }
            for (int b = 0; b < bx; b++) {
              double* a_dst_b = a_xG + (ptrdiff_t)(x0 + b) * grid_nG;
              const double* src = a_tile.data() + (size_t)b * tile_G;
              for (int s = tile.seg_beg; s < tile.seg_end; s++) {
                const LFCVolSeg& seg = plan.vol_segs[s];
                double* dst = a_dst_b + seg.Ga;
                for (int g = 0; g < seg.nG; g++)
                  dst[g] += src[g];
                src += seg.nG;
              }
            }
          }
        }
      }
    }
  }
  else {
    const double_complex* c_xM = (const double_complex*)PyArray_DATA(c_xM_obj);
    double_complex* a_xG = (double_complex*)PyArray_DATA(a_xG_obj);
    const double_complex* phase_W = lfc->phase_kW + (ptrdiff_t)q * nW;
    std::vector<double> c_re, c_im, c_2b, a_tile_2b;
    for (npy_intp x0 = xstart; x0 < xend; x0 += B) {
      int bx = (int)MIN(B, xend - x0);
      if (bx == 1) {
        const double_complex* c_src = c_xM + (ptrdiff_t)x0 * nM;
        double_complex* a_dst = a_xG + (ptrdiff_t)x0 * grid_nG;
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          double_complex conjphase = conj(phase_W[W]);
          double pr = creal(conjphase), pi = cimag(conjphase);
          c_re.resize((size_t)nm);
          c_im.resize((size_t)nm);
          const double_complex* c_row = c_src + M;
          for (int m = 0; m < nm; m++) {
            double cr = creal(c_row[m]), ci = cimag(c_row[m]);
            c_re[m] = cr * pr - ci * pi;
            c_im[m] = cr * pi + ci * pr;
          }
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            const double* A_ptr = A_base + tile.g_off * nm;
            int g_tile = 0;
            for (int s = tile.seg_beg; s < tile.seg_end; s++) {
              const LFCVolSeg& seg = plan.vol_segs[s];
              double_complex* a_seg = a_dst + seg.Ga;
              for (int g = 0; g < seg.nG; g++, g_tile++) {
                const double* A_row = A_ptr + (size_t)g_tile * nm;
                double ar = 0.0, ai = 0.0;
                for (int m = 0; m < nm; m++) {
                  double am = A_row[m];
                  ar += am * c_re[m];
                  ai += am * c_im[m];
                }
                a_seg[g] += double_complex(ar, ai);
              }
            }
          }
        }
      } else {
        int bx2 = 2 * bx;
        for (int W = 0; W < nW; W++) {
          int t0 = plan.vol_tile_off[W];
          int t1 = plan.vol_tile_off[W + 1];
          if (t0 == t1)
            continue;
          int nm = vol_W[W].nm;
          int M = vol_W[W].M;
          const double* A_base = vol_W[W].A_gm;
          double_complex conjphase = conj(phase_W[W]);
          double pr = creal(conjphase), pi = cimag(conjphase);
          c_2b.resize((size_t)bx2 * nm);
          for (int b = 0; b < bx; b++) {
            const double_complex* c_row = c_xM + (ptrdiff_t)(x0 + b) * nM + M;
            double* dr = c_2b.data() + (size_t)(2 * b) * nm;
            double* di = dr + nm;
            for (int m = 0; m < nm; m++) {
              double cr = creal(c_row[m]), ci = cimag(c_row[m]);
              dr[m] = cr * pr - ci * pi;
              di[m] = cr * pi + ci * pr;
            }
          }
          for (int t = t0; t < t1; t++) {
            const LFCVolTile& tile = plan.vol_tiles[t];
            int tile_G = tile.nG;
            const double* A_ptr = A_base + tile.g_off * nm;
            a_tile_2b.resize((size_t)bx2 * tile_G);
#ifndef GPAW_WITHOUT_BLAS
            if (tile_G >= 4 || (ptrdiff_t)bx2 * nm * tile_G >= 64) {
              double one = 1.0, zero = 0.0;
              dgemm_("T", "N", &tile_G, &bx2, &nm, &one, A_ptr, &nm,
                     c_2b.data(), &nm, &zero, a_tile_2b.data(), &tile_G);
            } else
#endif
            {
              for (int col = 0; col < bx2; col++) {
                const double* c_c = c_2b.data() + (size_t)col * nm;
                double* a_c = a_tile_2b.data() + (size_t)col * tile_G;
                for (int g = 0; g < tile_G; g++) {
                  const double* A_row = A_ptr + (size_t)g * nm;
                  double acc = 0.0;
                  for (int m = 0; m < nm; m++)
                    acc += A_row[m] * c_c[m];
                  a_c[g] = acc;
                }
              }
            }
            for (int b = 0; b < bx; b++) {
              double_complex* a_dst_b = a_xG + (ptrdiff_t)(x0 + b) * grid_nG;
              const double* sr = a_tile_2b.data() + (size_t)(2 * b) * tile_G;
              const double* si = sr + tile_G;
              for (int s = tile.seg_beg; s < tile.seg_end; s++) {
                const LFCVolSeg& seg = plan.vol_segs[s];
                double_complex* dst = a_dst_b + seg.Ga;
                for (int g = 0; g < seg.nG; g++)
                  dst[g] += double_complex(sr[g], si[g]);
                sr += seg.nG;
                si += seg.nG;
              }
            }
          }
        }
      }
    }
  }
  }
  Py_RETURN_NONE;
}

PyObject* spline_to_grid(PyObject *self, PyObject *args)
{
  SplineObject* spline_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* end_c_obj;
  PyArrayObject* pos_v_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  PyArrayObject* gdcorner_c_obj;
  if (!PyArg_ParseTuple(args, "OOOOOOO", &spline_obj,
                        &beg_c_obj, &end_c_obj, &pos_v_obj, &h_cv_obj,
                        &n_c_obj, &gdcorner_c_obj))
    return NULL;

  const bmgsspline* spline = (const bmgsspline*)(&(spline_obj->spline));
  long* beg_c = LONGP(beg_c_obj);
  long* end_c = LONGP(end_c_obj);
  double* pos_v = DOUBLEP(pos_v_obj);
  double* h_cv = DOUBLEP(h_cv_obj);
  long* n_c = LONGP(n_c_obj);
  long* gdcorner_c = LONGP(gdcorner_c_obj);

  int l = spline_obj->spline.l;
  int nm = 2 * l + 1;
  double rcut = spline->dr * spline->nbins;

  int ngmax = ((end_c[0] - beg_c[0]) *
               (end_c[1] - beg_c[1]) *
               (end_c[2] - beg_c[2]));
  double* A_gm = GPAW_MALLOC(double, ngmax * nm);

  int nBmax = ((end_c[0] - beg_c[0]) *
               (end_c[1] - beg_c[1]));
  int* G_B = GPAW_MALLOC(int, 2 * nBmax);

  int nB = 0;
  int ngm = 0;
  int G = -gdcorner_c[2] + n_c[2] * (beg_c[1] - gdcorner_c[1] + n_c[1]
                    * (beg_c[0] - gdcorner_c[0]));

  for (int g0 = beg_c[0]; g0 < end_c[0]; g0++) {
    for (int g1 = beg_c[1]; g1 < end_c[1]; g1++) {
      int g2_beg = -1; // function boundary coordinates
      int g2_end = -1;
      for (int g2 = beg_c[2]; g2 < end_c[2]; g2++) {
        double x = h_cv[0] * g0 + h_cv[3] * g1 + h_cv[6] * g2 - pos_v[0];
        double y = h_cv[1] * g0 + h_cv[4] * g1 + h_cv[7] * g2 - pos_v[1];
        double z = h_cv[2] * g0 + h_cv[5] * g1 + h_cv[8] * g2 - pos_v[2];
        double r2 = x * x + y * y + z * z;
        double r = sqrt(r2);
        if (r < rcut) {
          if (g2_beg < 0)
            g2_beg = g2; // found boundary
          g2_end = g2;
          double A = bmgs_splinevalue(spline, r);
          double* p = A_gm + ngm;

          spherical_harmonics(l, A, x, y, z, r2, p);

          ngm += nm;
        }
      }
      if (g2_end >= 0) {
        g2_end++;
        G_B[nB++] = G + g2_beg;
        G_B[nB++] = G + g2_end;
      }
      G += n_c[2];
    }
    G += n_c[2] * (n_c[1] - end_c[1] + beg_c[1]);
  }
  npy_intp gm_dims[2] = {ngm / (2 * l + 1), 2 * l + 1};
  PyArrayObject* A_gm_obj = (PyArrayObject*)PyArray_SimpleNew(2, gm_dims,
                                                              NPY_DOUBLE);

  memcpy(PyArray_DATA(A_gm_obj), A_gm, ngm * sizeof(double));
  free(A_gm);

  npy_intp B_dims[1] = {nB};
  PyArrayObject* G_B_obj = (PyArrayObject*)PyArray_SimpleNew(1, B_dims,
                                                             NPY_INT);
  memcpy(PyArray_DATA(G_B_obj), G_B, nB * sizeof(int));
  free(G_B);

  // PyObjects created in the C code will be initialized with a refcount
  // of 1, for which reason we'll have to decref them when done here
  PyObject* values = Py_BuildValue("(OO)", A_gm_obj, G_B_obj);
  Py_DECREF(A_gm_obj);
  Py_DECREF(G_B_obj);
  return values;
}


// Horrible copy-paste of calculate_potential_matrix
// Surely it must be possible to find a way to actually reuse code
// Maybe some kind of preprocessor thing
PyObject* calculate_potential_matrix_derivative(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* vt_G_obj;
  PyArrayObject* DVt_MM_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  int k, c;
  PyArrayObject* spline_obj_M_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* pos_Wc_obj;
  int Mstart, Mstop;

  if (!PyArg_ParseTuple(args, "OOOOiiOOOii", &vt_G_obj, &DVt_MM_obj,
                        &h_cv_obj, &n_c_obj, &k, &c,
                        &spline_obj_M_obj, &beg_c_obj,
                        &pos_Wc_obj, &Mstart, &Mstop))
    return NULL;

  if (!PyArray_Check(vt_G_obj) || !PyArray_ISCARRAY_RO(vt_G_obj) ||
      !PyArray_Check(DVt_MM_obj) || !PyArray_ISCARRAY(DVt_MM_obj) ||
      !PyArray_Check(h_cv_obj) || !PyArray_ISCARRAY_RO(h_cv_obj) ||
      !PyArray_Check(n_c_obj) || !PyArray_Check(beg_c_obj) ||
      !PyArray_Check(spline_obj_M_obj) || !PyArray_Check(pos_Wc_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "calculate_potential_matrix_derivative expects contiguous NumPy arrays.");
    return NULL;
  }

  const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);
  const double* h_cv = (const double*)PyArray_DATA(h_cv_obj);
  const long* n_c = (const long*)PyArray_DATA(n_c_obj);
  const SplineObject** spline_obj_M = \
    (const SplineObject**)PyArray_DATA(spline_obj_M_obj);
  const double (*pos_Wc)[3] = (const double (*)[3])PyArray_DATA(pos_Wc_obj);

  long* beg_c = LONGP(beg_c_obj);
  int nM = PyArray_DIMS(DVt_MM_obj)[1];
  double* work_gm = lfc->work_gm;
  double dv = lfc->dv;

  if (!lfc->bloch_boundary_conditions) {
    double* DVt_MM = (double*)PyArray_DATA(DVt_MM_obj);
    {
      GRID_LOOP_START(lfc, -1, 0) {
        // In one grid loop iteration, only z changes.
        int iza = Ga % n_c[2] + beg_c[2];
        int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
        int ix = Ga / (n_c[2] * n_c[1]) + beg_c[0];
        int iz = iza;

        //assert(Ga == ((ix - beg_c[0]) * n_c[1] + (iy - beg_c[1]))
        //       * n_c[2] + iza - beg_c[2]);

        for (int i1 = 0; i1 < ni; i1++) {
          iz = iza;
          LFVolume* v1 = volume_i[i1];
          int M1 = v1->M;
          const SplineObject* spline_obj = spline_obj_M[M1];
          const bmgsspline* spline = \
            (const bmgsspline*)(&(spline_obj->spline));

          int nm1 = v1->nm;

          int M1p = MAX(M1, Mstart);
          int nm1p = MIN(M1 + nm1, Mstop) - M1p;
          if (nm1p <= 0)
            continue;

          double fdYdc_m[nm1];
          double rlYdfdr_m[nm1];
          double f, dfdr;
          int l = (nm1 - 1) / 2;
          const double* pos_c = pos_Wc[v1->W];
          //assert(2 * l + 1 == nm1);
          //assert(spline_obj->spline.l == l);
          int gm1 = 0;
          for (int G = Ga; G < Gb; G++, iz++) {
            double x = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iz - pos_c[0];
            double y = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iz - pos_c[1];
            double z = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iz - pos_c[2];
            double vtdv = vt_G[G] * dv;

            double R_c[] = {x, y, z};

            double r2 = x * x + y * y + z * z;
            double r = sqrt(r2);
            double Rcinvr = r > 1e-15 ? R_c[c] / r : 0.0;
            //assert(G == ((ix - beg_c[0]) * n_c[1] +
            //             (iy - beg_c[1])) * n_c[2] + iz - beg_c[2]);

            bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
            //assert (r <= spline->dr * spline->nbins); // important

            switch(c) {
            case 0:
              spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYdc_m);
              break;
            case 1:
              spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYdc_m);
              break;
            case 2:
              spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYdc_m);
              break;
            }
            spherical_harmonics(l, dfdr * Rcinvr, x, y, z, r2, rlYdfdr_m);

            int m1start = M1p - M1;
            for (int m1 = 0; m1 < nm1p; m1++, gm1++) {
              work_gm[gm1] = vtdv * (fdYdc_m[m1 + m1start]
                                     + rlYdfdr_m[m1 + m1start]);
            }
          } // end loop over G
          for (int i2 = 0; i2 < ni; i2++) {
            LFVolume* v2 = volume_i[i2];
            int M2 = v2->M;
            const double* A2_start_gm = v2->A_gm;
            const double* A2_gm;
            int nm2 = v2->nm;
            double* DVt_start_mm = DVt_MM + (M1p - Mstart) * nM + M2;
            double* DVt_mm;
            double work;
            for (int g = 0; g < nG; g++) {
              A2_gm = A2_start_gm + g * nm2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                work = work_gm[g * nm1p + m1];
                DVt_mm = DVt_start_mm + m1 * nM;
                for (int m2 = 0; m2 < nm2; m2++) {
                  DVt_mm[m2] += A2_gm[m2] * work;
                }
              }
            }
          } // i2 loop
        } // G loop
      } // i1 loop
      GRID_LOOP_STOP(lfc, -1, 0);
    } // c loop

  }
  else {
    double_complex* DVt_MM = (double_complex*)PyArray_DATA(DVt_MM_obj);
    {
      GRID_LOOP_START(lfc, k, 0) {
        // In one grid loop iteration, only z changes.
        int iza = Ga % n_c[2] + beg_c[2];
        int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
        int ix = Ga / (n_c[2] * n_c[1]) + beg_c[0];
        int iz = iza;

        for (int i1 = 0; i1 < ni; i1++) {
          iz = iza;
          LFVolume* v1 = volume_i[i1];
          int M1 = v1->M;
          const SplineObject* spline_obj = spline_obj_M[M1];
          const bmgsspline* spline = \
            (const bmgsspline*)(&(spline_obj->spline));

          int nm1 = v1->nm;

          int M1p = MAX(M1, Mstart);
          int nm1p = MIN(M1 + nm1, Mstop) - M1p;
          if (nm1p <= 0)
            continue;

          double fdYdc_m[nm1];
          double rlYdfdr_m[nm1];
          double f, dfdr;
          int l = (nm1 - 1) / 2;
          //assert(2 * l + 1 == nm1);
          //assert(spline_obj->spline.l == l);
          const double* pos_c = pos_Wc[v1->W];

          int gm1 = 0;
          for (int G = Ga; G < Gb; G++, iz++) {
            double x = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iz - pos_c[0];
            double y = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iz - pos_c[1];
            double z = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iz - pos_c[2];
            double vtdv = vt_G[G] * dv;

            double R_c[] = {x, y, z};

            double r2 = x * x + y * y + z * z;
            double r = sqrt(r2);
            double Rc_over_r = r > 1e-15 ? R_c[c] / r : 0.0;
            bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
            //assert (r <= spline->dr * spline->nbins);

            switch(c) {
            case 0:
              spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYdc_m);
              break;
            case 1:
              spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYdc_m);
              break;
            case 2:
              spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYdc_m);
              break;
            }
            spherical_harmonics(l, dfdr * Rc_over_r, x, y, z, r2, rlYdfdr_m);

            int m1start = M1p - M1;
            for (int m1 = 0; m1 < nm1p; m1++, gm1++) {
              work_gm[gm1] = vtdv * (fdYdc_m[m1 + m1start]
                                     + rlYdfdr_m[m1 + m1start]);
            }
          } // end loop over G

          for (int i2 = 0; i2 < ni; i2++) {
            LFVolume* v2 = volume_i[i2];
            int M2 = v2->M;
            const double* A2_start_gm = v2->A_gm;
            const double* A2_gm;
            double_complex* DVt_start_mm = DVt_MM + (M1p - Mstart) * nM + M2;
            double_complex* DVt_mm;
            double_complex work;
            int nm2 = v2->nm;
            double_complex phase = conj(phase_i[i1]) * phase_i[i2];

            for (int g = 0; g < nG; g++) {
              A2_gm = A2_start_gm + g * nm2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                work = work_gm[g * nm1p + m1] * phase;
                DVt_mm = DVt_start_mm + m1 * nM;
                for (int m2 = 0; m2 < nm2; m2++) {
                  DVt_mm[m2] += A2_gm[m2] * work;
                }
              }
            }
          } // i2 loop
        } // G loop
      } // i1 loop
      GRID_LOOP_STOP(lfc, k, 0);
    } // c loop
  }
  Py_RETURN_NONE;
}


template <bool Bloch>
static inline void force_eval_fused_v1(
    const LFVolume* v1, const SplineObject* const* spline_obj_M,
    const double (*pos_Wc)[3], const double* h_cv, const double* vt_G,
    double dv, int Ga_sub, int seg_nG,
    double xG0, double yG0, double zG0,
    int Mstart, int Mstop, int W_col_off, int W_stride,
    const void* W_ptr, double_complex phase1,
    double* F0, double* F1, double* F2)
{
  int M1 = v1->M;
  int nm1 = v1->nm;
  int M1p = MAX(M1, Mstart);
  int nm1p = MIN(M1 + nm1, Mstop) - M1p;
  if (nm1p <= 0)
    return;
  int m1start = M1p - M1;
  const bmgsspline* spline = (const bmgsspline*)(&(spline_obj_M[M1]->spline));
  int l = (nm1 - 1) / 2;
  const double* pos_c = pos_Wc[v1->W];
  double x = xG0 - pos_c[0];
  double y = yG0 - pos_c[1];
  double z = zG0 - pos_c[2];

  double stack_buf[4 * 32 + 3 * 32];
  std::vector<double> heap_buf;
  double* buf = stack_buf;
  if (nm1 > 32) {
    heap_buf.resize(7 * (size_t)nm1);
    buf = heap_buf.data();
  }
  double* fdYx_m = buf;
  double* fdYy_m = buf + nm1;
  double* fdYz_m = buf + 2 * nm1;
  double* rlY_m = buf + 3 * nm1;
  double* f0_loc = buf + 4 * nm1;
  double* f1_loc = buf + 5 * nm1;
  double* f2_loc = buf + 6 * nm1;
  for (int m1 = 0; m1 < nm1p; m1++) {
    f0_loc[m1] = 0.0;
    f1_loc[m1] = 0.0;
    f2_loc[m1] = 0.0;
  }

  double p1r = creal(phase1), p1i = cimag(phase1);
  double f, dfdr;
  for (int g = 0; g < seg_nG; g++) {
    double vtdv = vt_G[Ga_sub + g] * dv;
    double r2 = x * x + y * y + z * z;
    double r = sqrt(r2);
    bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
    double dfdr_over_r = r > 1e-15 ? dfdr / r : 0.0;

    spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYx_m);
    spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYy_m);
    spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYz_m);
    spherical_harmonics(l, dfdr_over_r, x, y, z, r2, rlY_m);

    if (!Bloch) {
      const double* W_g = static_cast<const double*>(W_ptr) + (size_t)g * W_stride + W_col_off;
      for (int m1 = 0; m1 < nm1p; m1++) {
        int idx = m1 + m1start;
        double wv = vtdv * W_g[m1];
        double rl = rlY_m[idx];
        f0_loc[m1] += wv * (fdYx_m[idx] + rl * x);
        f1_loc[m1] += wv * (fdYy_m[idx] + rl * y);
        f2_loc[m1] += wv * (fdYz_m[idx] + rl * z);
      }
    } else {
      const double_complex* W_g = static_cast<const double_complex*>(W_ptr) + (size_t)g * W_stride + W_col_off;
      for (int m1 = 0; m1 < nm1p; m1++) {
        int idx = m1 + m1start;
        double_complex wc = W_g[m1];
        double wv = vtdv * (p1r * creal(wc) + p1i * cimag(wc));
        double rl = rlY_m[idx];
        f0_loc[m1] += wv * (fdYx_m[idx] + rl * x);
        f1_loc[m1] += wv * (fdYy_m[idx] + rl * y);
        f2_loc[m1] += wv * (fdYz_m[idx] + rl * z);
      }
    }
    x += h_cv[6];
    y += h_cv[7];
    z += h_cv[8];
  }

  int moff = M1p - Mstart;
  for (int m1 = 0; m1 < nm1p; m1++) {
    F0[moff + m1] += f0_loc[m1];
    F1[moff + m1] += f1_loc[m1];
    F2[moff + m1] += f2_loc[m1];
  }
}

template <bool Bloch>
static inline void force_eval_comp_v1(
    const LFVolume* v1, const SplineObject* const* spline_obj_M,
    const double (*pos_Wc)[3], const double* h_cv, const double* vt_G,
    double dv, int c, int Ga_sub, int seg_nG,
    double xG0, double yG0, double zG0,
    int Mstart, int Mstop, int W_col_off, int W_stride,
    const void* W_ptr, double_complex phase1,
    double* F_M)
{
  int M1 = v1->M;
  int nm1 = v1->nm;
  int M1p = MAX(M1, Mstart);
  int nm1p = MIN(M1 + nm1, Mstop) - M1p;
  if (nm1p <= 0)
    return;
  int m1start = M1p - M1;
  const bmgsspline* spline = (const bmgsspline*)(&(spline_obj_M[M1]->spline));
  int l = (nm1 - 1) / 2;
  const double* pos_c = pos_Wc[v1->W];
  double x = xG0 - pos_c[0];
  double y = yG0 - pos_c[1];
  double z = zG0 - pos_c[2];

  double stack_buf[3 * 32];
  std::vector<double> heap_buf;
  double* buf = stack_buf;
  if (nm1 > 32) {
    heap_buf.resize(3 * (size_t)nm1);
    buf = heap_buf.data();
  }
  double* fdYdc_m = buf;
  double* rlYdfdr_m = buf + nm1;
  double* f_loc = buf + 2 * nm1;
  for (int m1 = 0; m1 < nm1p; m1++)
    f_loc[m1] = 0.0;

  double p1r = creal(phase1), p1i = cimag(phase1);
  double f, dfdr;
  for (int g = 0; g < seg_nG; g++) {
    double vtdv = vt_G[Ga_sub + g] * dv;
    double R_c[] = {x, y, z};
    double r2 = x * x + y * y + z * z;
    double r = sqrt(r2);
    double Rcinvr = r > 1e-15 ? R_c[c] / r : 0.0;
    bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
    switch (c) {
    case 0:
      spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYdc_m);
      break;
    case 1:
      spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYdc_m);
      break;
    case 2:
      spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYdc_m);
      break;
    }
    spherical_harmonics(l, dfdr * Rcinvr, x, y, z, r2, rlYdfdr_m);

    if (!Bloch) {
      const double* W_g = static_cast<const double*>(W_ptr) + (size_t)g * W_stride + W_col_off;
      for (int m1 = 0; m1 < nm1p; m1++) {
        int idx = m1 + m1start;
        f_loc[m1] += vtdv * W_g[m1] * (fdYdc_m[idx] + rlYdfdr_m[idx]);
      }
    } else {
      const double_complex* W_g = static_cast<const double_complex*>(W_ptr) + (size_t)g * W_stride + W_col_off;
      for (int m1 = 0; m1 < nm1p; m1++) {
        int idx = m1 + m1start;
        double_complex wc = W_g[m1];
        double wv = vtdv * (p1r * creal(wc) + p1i * cimag(wc));
        f_loc[m1] += wv * (fdYdc_m[idx] + rlYdfdr_m[idx]);
      }
    }
    x += h_cv[6];
    y += h_cv[7];
    z += h_cv[8];
  }

  int moff = M1p - Mstart;
  for (int m1 = 0; m1 < nm1p; m1++)
    F_M[moff + m1] += f_loc[m1];
}

#ifndef GPAW_WITHOUT_BLAS
static const size_t LFC_MAX_DA_CACHE_BYTES = 32ULL * 1024ULL * 1024ULL;

static bool get_or_build_dA_cache(
    LFCObject* lfc,
    const SplineObject* const* spline_obj_M,
    const double (*pos_Wc)[3],
    const double* h_cv,
    const long* n_c,
    const long* beg_c,
    int req_M,
    bool allow_build,
    const double*& dA_ptr,
    const size_t*& dA_off_ptr)
{
  dA_ptr = nullptr;
  dA_off_ptr = nullptr;
  if (!lfc->plan_cache)
    lfc->plan_cache = new LFCPlanCache();
  LFCPlanCache* cache = lfc->plan_cache;
  const int nW = lfc->nW;

  if (cache->dA_valid &&
      cache->dA_n_c[0] == n_c[0] && cache->dA_n_c[1] == n_c[1] &&
      cache->dA_n_c[2] == n_c[2] &&
      cache->dA_beg_c[0] == beg_c[0] && cache->dA_beg_c[1] == beg_c[1] &&
      cache->dA_beg_c[2] == beg_c[2] &&
      std::memcmp(cache->dA_h_cv, h_cv, 9 * sizeof(double)) == 0 &&
      cache->dA_pos_Wc.size() == (size_t)3 * nW &&
      (nW == 0 || std::memcmp(cache->dA_pos_Wc.data(), pos_Wc,
                              (size_t)3 * nW * sizeof(double)) == 0) &&
      (int)cache->dA_splines.size() >= req_M &&
      (req_M == 0 || std::memcmp(cache->dA_splines.data(), spline_obj_M,
                                 (size_t)req_M * sizeof(const SplineObject*)) == 0)) {
    dA_ptr = cache->dA_data.data();
    dA_off_ptr = cache->dA_off_W.data();
    return true;
  }

  if (!allow_build) {
    cache->force_seen = true;
    return false;
  }

  std::vector<size_t> off_W(nW, 0);
  size_t total_doubles = 0;
  for (int W = 0; W < nW; W++) {
    off_W[W] = total_doubles;
    total_doubles += 3 * (size_t)lfc->ngm_W[W];
  }
  size_t bytes = total_doubles * sizeof(double);
  if (total_doubles == 0 || bytes > LFC_MAX_DA_CACHE_BYTES) {
    cache->force_seen = true;
    return false;
  }

  cache->dA_valid = false;
  cache->dA_off_W = std::move(off_W);
  cache->dA_data.assign(total_doubles, 0.0);

  const LFCBatchPlan& bplan = get_or_build_batch_plan(
      lfc, 128, 1024, nullptr, 0, req_M);
  const LFVolume* vol_W = lfc->volume_W;
  const ptrdiff_t nc12 = (ptrdiff_t)n_c[2] * n_c[1];
  const int nb = (int)bplan.batches.size();
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = omp_get_max_threads();
#endif

  auto fill_dA_batch = [&](int b,
                           std::vector<int>& grp_head,
                           std::vector<int>& grp_next,
                           std::vector<int>& grp_W,
                           std::vector<int>& grp_items) {
    const LFCBatchDesc& batch = bplan.batches[b];
    for (int s = batch.seg_beg; s < batch.seg_end; s++) {
      const LFCSegRef& seg = bplan.segs[s];
      int iza = seg.Ga % n_c[2] + beg_c[2];
      int iy = (seg.Ga / n_c[2]) % n_c[1] + beg_c[1];
      int ix = (int)(seg.Ga / nc12) + beg_c[0];
      double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
      double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
      double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;

      grp_head.clear();
      grp_next.clear();
      grp_W.clear();
      grp_items.clear();
      for (int it_k = 0; it_k < seg.ni; it_k++) {
        int it_idx = seg.item_off + it_k;
        int W = bplan.items[it_idx].W;
        const double* p = pos_Wc[W];
        int pg = -1;
        for (size_t q = 0; q < grp_W.size(); q++) {
          const double* pq = pos_Wc[grp_W[q]];
          if (pq[0] == p[0] && pq[1] == p[1] && pq[2] == p[2]) {
            pg = (int)q;
            break;
          }
        }
        int idx = (int)grp_items.size();
        if (pg < 0) {
          pg = (int)grp_W.size();
          grp_W.push_back(W);
          grp_head.push_back(idx);
          grp_next.push_back(-1);
        } else {
          grp_next.push_back(grp_head[pg]);
          grp_head[pg] = idx;
        }
        grp_items.push_back(it_idx);
      }

      for (size_t pg = 0; pg < grp_head.size(); pg++) {
        const double* pos_c = pos_Wc[grp_W[pg]];
        double x = xG0 - pos_c[0];
        double y = yG0 - pos_c[1];
        double z = zG0 - pos_c[2];
        for (int g = 0; g < seg.nG; g++) {
          double r2 = x * x + y * y + z * z;
          double r = sqrt(r2);
          uint8_t l_done[5] = {0, 0, 0, 0, 0};
          double dYx[5][9], dYy[5][9], dYz[5][9], rlY[5][9];
          for (int idx = grp_head[pg]; idx >= 0; idx = grp_next[idx]) {
            const LFCSegItem& it = bplan.items[grp_items[idx]];
            int W = it.W;
            const LFVolume* v1 = &vol_W[W];
            int nm = v1->nm;
            int l = (nm - 1) / 2;
            const bmgsspline* spline =
                (const bmgsspline*)(&(spline_obj_M[v1->M]->spline));
            double f, dfdr;
            bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
            double dfdr_over_r = (r > 1e-15) ? (dfdr / r) : 0.0;
            size_t ngm = (size_t)lfc->ngm_W[W];
            size_t gm_off = (size_t)(it.A_gm - v1->A_gm) + (size_t)g * nm;
            double* dAx = cache->dA_data.data() + cache->dA_off_W[W] + gm_off;
            double* dAy = dAx + ngm;
            double* dAz = dAy + ngm;
            if (l == 0) {
              double c0 = dfdr_over_r * 0.28209479177387814;
              dAx[0] = c0 * x;
              dAy[0] = c0 * y;
              dAz[0] = c0 * z;
            } else if (l <= 4) {
              if (!l_done[l]) {
                spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dYx[l]);
                spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dYy[l]);
                spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dYz[l]);
                spherical_harmonics(l, 1.0, x, y, z, r2, rlY[l]);
                l_done[l] = 1;
              }
              for (int m = 0; m < nm; m++) {
                double rls = dfdr_over_r * rlY[l][m];
                dAx[m] = f * dYx[l][m] + rls * x;
                dAy[m] = f * dYy[l][m] + rls * y;
                dAz[m] = f * dYz[l][m] + rls * z;
              }
            } else {
              std::vector<double> dx(nm), dy(nm), dz(nm), rly(nm);
              spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dx.data());
              spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dy.data());
              spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dz.data());
              spherical_harmonics(l, 1.0, x, y, z, r2, rly.data());
              for (int m = 0; m < nm; m++) {
                double rls = dfdr_over_r * rly[m];
                dAx[m] = f * dx[m] + rls * x;
                dAy[m] = f * dy[m] + rls * y;
                dAz[m] = f * dz[m] + rls * z;
              }
            }
          }
          x += h_cv[6];
          y += h_cv[7];
          z += h_cv[8];
        }
      }
    }
  };

  if (nb > 0) {
    if (max_threads <= 1 || lfc->nB < 16) {
      std::vector<int> grp_head, grp_next, grp_W, grp_items;
      for (int b = 0; b < nb; b++)
        fill_dA_batch(b, grp_head, grp_next, grp_W, grp_items);
    } else {
      #pragma omp parallel
      {
        std::vector<int> grp_head, grp_next, grp_W, grp_items;
        #pragma omp for schedule(dynamic, 1)
        for (int b = 0; b < nb; b++)
          fill_dA_batch(b, grp_head, grp_next, grp_W, grp_items);
      }
    }
  }

  for (int i = 0; i < 3; i++) {
    cache->dA_n_c[i] = n_c[i];
    cache->dA_beg_c[i] = beg_c[i];
  }
  std::memcpy(cache->dA_h_cv, h_cv, 9 * sizeof(double));
  cache->dA_pos_Wc.assign(&pos_Wc[0][0], &pos_Wc[0][0] + (size_t)3 * nW);
  cache->clear_dA_splines();
  cache->dA_splines.reserve(req_M);
  for (int M = 0; M < req_M; M++) {
    Py_INCREF((PyObject*)spline_obj_M[M]);
    cache->dA_splines.push_back(spline_obj_M[M]);
  }
  cache->dA_bytes = bytes;
  cache->dA_valid = true;
  cache->force_seen = true;
  dA_ptr = cache->dA_data.data();
  dA_off_ptr = cache->dA_off_W.data();
  return true;
}
#endif

// Batched, folded, atom-grouped, OpenMP-parallel force contribution
static PyObject* calculate_potential_matrix_force_contribution_impl(
    LFCObject *lfc,
    const double* vt_G,
    const void* rho_MM_data,
    const void* C_occ_data,
    const double* f_occ,
    int n_occ,
    double* F_M,
    npy_intp F_stride,
    const double* h_cv,
    const long* n_c,
    int k,
    int c,
    const SplineObject** spline_obj_M,
    const long* beg_c,
    const double (*pos_Wc)[3],
    int Mstart,
    int Mstop,
    npy_intp nM)
{
  const bool use_cf = (C_occ_data != nullptr);
  if (Mstop <= Mstart || nM <= 0 || (use_cf && n_occ <= 0))
    Py_RETURN_NONE;
  int Mloc = Mstop - Mstart;
  double dv = lfc->dv;
  const bool bloch = lfc->bloch_boundary_conditions;
  const int k_arg = bloch ? k : -1;

  double* F0 = F_M;
  double* F1 = F_M;
  double* F2 = F_M;
  if (c == -1) {
    F0 = F_M;
    F1 = F_M + F_stride;
    F2 = F_M + 2 * F_stride;
  }

  std::vector<uint8_t> has_row_W(lfc->nW, 0);
  int req_M = 0;
  for (int W = 0; W < lfc->nW; W++) {
    int M = lfc->volume_W[W].M;
    int nm = lfc->volume_W[W].nm;
    has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
    if (M + nm > req_M)
      req_M = M + nm;
  }

#ifndef GPAW_WITHOUT_BLAS
  if (nM <= INT32_MAX) {
    const int B_G = 128;
    const int MAX_NW = (nM > 512) ? 512 : 1024;
    const LFVolume* vol_W = lfc->volume_W;
    int nM_i = (int)nM;

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif

    const double* dA_ptr = nullptr;
    const size_t* dA_off_ptr = nullptr;
    bool have_dA = false;
    if (c == -1) {
      bool allow_build =
          (bloch && lfc->nk > 1) ||
          (lfc->plan_cache && lfc->plan_cache->force_seen);
      have_dA = get_or_build_dA_cache(
          lfc, spline_obj_M, pos_Wc, h_cv, n_c, beg_c, req_M,
          allow_build, dA_ptr, dA_off_ptr);
    }

    if (!use_cf && nM <= 320 && max_threads <= 1) {
      int B_G_dense = std::max(32, std::min(128, 16384 / std::max(1, nM_i)));
      struct ForceSegRec {
        int Ga;
        int nG;
        int g_off_batch;
        double xG0, yG0, zG0;
        int item_off;
        int ni;
      };
      struct ForceSegItem {
        const LFVolume* v;
        size_t gm_off;
        double_complex phase;
      };
      std::vector<ForceSegRec> batch_segs;
      std::vector<ForceSegItem> batch_items;
      std::vector<int> grp_head, grp_next, grp_W, grp_act;
      int batch_len = 0;

      auto eval_dense_seg_grouped = [&](const ForceSegRec& seg,
                                        const void* W_seg,
                                        bool is_bloch) {
        if (have_dA) {
          for (int i1 = 0; i1 < seg.ni; i1++) {
            const ForceSegItem& it = batch_items[seg.item_off + i1];
            const LFVolume* v1 = it.v;
            int W = v1->W;
            if (!has_row_W[W])
              continue;
            int M1 = v1->M;
            int nm1 = v1->nm;
            int M1p = MAX(M1, Mstart);
            int nm1p = MIN(M1 + nm1, Mstop) - M1p;
            if (nm1p <= 0)
              continue;
            int m1start = M1p - M1;
            int moff = M1p - Mstart;
            size_t ngm = (size_t)lfc->ngm_W[W];
            const double* dAx_base = dA_ptr + dA_off_ptr[W] + it.gm_off + m1start;
            const double* dAy_base = dAx_base + ngm;
            const double* dAz_base = dAy_base + ngm;
            double p1r = creal(it.phase), p1i = cimag(it.phase);
            double f0_loc[32], f1_loc[32], f2_loc[32];
            std::vector<double> f_heap;
            double *f0 = f0_loc, *f1 = f1_loc, *f2 = f2_loc;
            if (nm1p > 32) {
              f_heap.assign(3 * (size_t)nm1p, 0.0);
              f0 = f_heap.data();
              f1 = f0 + nm1p;
              f2 = f1 + nm1p;
            } else {
              for (int m1 = 0; m1 < nm1p; m1++) {
                f0[m1] = 0.0;
                f1[m1] = 0.0;
                f2[m1] = 0.0;
              }
            }
            for (int g = 0; g < seg.nG; g++) {
              double vtdv = vt_G[seg.Ga + g] * dv;
              const double* dAx = dAx_base + (size_t)g * nm1;
              const double* dAy = dAy_base + (size_t)g * nm1;
              const double* dAz = dAz_base + (size_t)g * nm1;
              if (!is_bloch) {
                const double* W_g = static_cast<const double*>(W_seg) +
                                    (size_t)g * Mloc + moff;
                for (int m1 = 0; m1 < nm1p; m1++) {
                  double wv = vtdv * W_g[m1];
                  f0[m1] += wv * dAx[m1];
                  f1[m1] += wv * dAy[m1];
                  f2[m1] += wv * dAz[m1];
                }
              } else {
                const double_complex* W_g =
                    static_cast<const double_complex*>(W_seg) +
                    (size_t)g * Mloc + moff;
                for (int m1 = 0; m1 < nm1p; m1++) {
                  double_complex wc = W_g[m1];
                  double wv = vtdv * (p1r * creal(wc) + p1i * cimag(wc));
                  f0[m1] += wv * dAx[m1];
                  f1[m1] += wv * dAy[m1];
                  f2[m1] += wv * dAz[m1];
                }
              }
            }
            for (int m1 = 0; m1 < nm1p; m1++) {
              F0[moff + m1] += f0[m1];
              F1[moff + m1] += f1[m1];
              F2[moff + m1] += f2[m1];
            }
          }
          return;
        }

        grp_head.clear();
        grp_next.clear();
        grp_W.clear();
        grp_act.clear();
        for (int i1 = 0; i1 < seg.ni; i1++) {
          int it_idx = seg.item_off + i1;
          const LFVolume* v1 = batch_items[it_idx].v;
          if (!has_row_W[v1->W])
            continue;
          const double* p = pos_Wc[v1->W];
          int pg = -1;
          for (size_t q = 0; q < grp_W.size(); q++) {
            const double* pq = pos_Wc[grp_W[q]];
            if (pq[0] == p[0] && pq[1] == p[1] && pq[2] == p[2]) {
              pg = (int)q;
              break;
            }
          }
          int idx = (int)grp_act.size();
          if (pg < 0) {
            pg = (int)grp_W.size();
            grp_W.push_back(v1->W);
            grp_head.push_back(idx);
            grp_next.push_back(-1);
          } else {
            grp_next.push_back(grp_head[pg]);
            grp_head[pg] = idx;
          }
          grp_act.push_back(it_idx);
        }

        for (size_t pg = 0; pg < grp_head.size(); pg++) {
          const double* pos_c = pos_Wc[grp_W[pg]];
          double x = seg.xG0 - pos_c[0];
          double y = seg.yG0 - pos_c[1];
          double z = seg.zG0 - pos_c[2];
          for (int g = 0; g < seg.nG; g++) {
            double vtdv = vt_G[seg.Ga + g] * dv;
            double r2 = x * x + y * y + z * z;
            double r = sqrt(r2);
            uint8_t l_done[5] = {0, 0, 0, 0, 0};
            double dYx[5][9], dYy[5][9], dYz[5][9], rlY[5][9];
            const double* W_g = !is_bloch
                ? (static_cast<const double*>(W_seg) + (size_t)g * Mloc)
                : nullptr;
            const double_complex* Wc_g = is_bloch
                ? (static_cast<const double_complex*>(W_seg) + (size_t)g * Mloc)
                : nullptr;
            for (int idx = grp_head[pg]; idx >= 0; idx = grp_next[idx]) {
              const ForceSegItem& it = batch_items[grp_act[idx]];
              const LFVolume* v1 = it.v;
              int M1 = v1->M;
              int nm1 = v1->nm;
              int M1p = MAX(M1, Mstart);
              int nm1p = MIN(M1 + nm1, Mstop) - M1p;
              int m1start = M1p - M1;
              int moff = M1p - Mstart;
              int l = (nm1 - 1) / 2;
              const bmgsspline* spline =
                  (const bmgsspline*)(&(spline_obj_M[M1]->spline));
              double f, dfdr;
              bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
              double dfdr_over_r = (r > 1e-15) ? (dfdr / r) : 0.0;
              double p1r = creal(it.phase), p1i = cimag(it.phase);
              if (l == 0) {
                double w = !is_bloch
                    ? W_g[moff]
                    : (p1r * creal(Wc_g[moff]) + p1i * cimag(Wc_g[moff]));
                double wdf = vtdv * w * dfdr_over_r * 0.28209479177387814;
                F0[moff] += wdf * x;
                F1[moff] += wdf * y;
                F2[moff] += wdf * z;
              } else if (l <= 4) {
                if (!l_done[l]) {
                  spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dYx[l]);
                  spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dYy[l]);
                  spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dYz[l]);
                  spherical_harmonics(l, 1.0, x, y, z, r2, rlY[l]);
                  l_done[l] = 1;
                }
                for (int m1 = 0; m1 < nm1p; m1++) {
                  int mi = m1 + m1start;
                  double w = !is_bloch
                      ? W_g[moff + m1]
                      : (p1r * creal(Wc_g[moff + m1]) + p1i * cimag(Wc_g[moff + m1]));
                  double wv = vtdv * w;
                  double rls = dfdr_over_r * rlY[l][mi];
                  F0[moff + m1] += wv * (f * dYx[l][mi] + rls * x);
                  F1[moff + m1] += wv * (f * dYy[l][mi] + rls * y);
                  F2[moff + m1] += wv * (f * dYz[l][mi] + rls * z);
                }
              } else {
                std::vector<double> dx(nm1), dy(nm1), dz(nm1), rly(nm1);
                spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dx.data());
                spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dy.data());
                spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dz.data());
                spherical_harmonics(l, 1.0, x, y, z, r2, rly.data());
                for (int m1 = 0; m1 < nm1p; m1++) {
                  int mi = m1 + m1start;
                  double w = !is_bloch
                      ? W_g[moff + m1]
                      : (p1r * creal(Wc_g[moff + m1]) + p1i * cimag(Wc_g[moff + m1]));
                  double wv = vtdv * w;
                  double rls = dfdr_over_r * rly[mi];
                  F0[moff + m1] += wv * (f * dx[mi] + rls * x);
                  F1[moff + m1] += wv * (f * dy[mi] + rls * y);
                  F2[moff + m1] += wv * (f * dz[mi] + rls * z);
                }
              }
            }
            x += h_cv[6];
            y += h_cv[7];
            z += h_cv[8];
          }
        }
      };

      const LFCBatchPlan& dense_plan = get_or_build_batch_plan(
          lfc, B_G_dense, 1000000, has_row_W.data(), Mstart, Mstop);
      const ptrdiff_t nc12 = (ptrdiff_t)n_c[2] * n_c[1];
      const double_complex* phase_W = bloch ? (lfc->phase_kW + k * lfc->nW) : nullptr;

      if (!bloch) {
        const double* rho_MM = (const double*)rho_MM_data;
        std::vector<double> Phi_buf((size_t)B_G_dense * nM_i);
        std::vector<double> W_buf((size_t)B_G_dense * Mloc);
        auto flush_force_real = [&]() {
          if (batch_len == 0)
            return;
          double one = 1.0, zero = 0.0;
          int K = batch_len;
          dgemm_("T", "N", &Mloc, &K, &nM_i, &one,
                 const_cast<double*>(rho_MM), &nM_i,
                 Phi_buf.data(), &nM_i,
                 &zero, W_buf.data(), &Mloc);
          for (const auto& seg : batch_segs) {
            const double* W_seg = W_buf.data() + (size_t)seg.g_off_batch * Mloc;
            if (c == -1) {
              eval_dense_seg_grouped(seg, W_seg, false);
            } else {
              for (int i1 = 0; i1 < seg.ni; i1++) {
                const LFVolume* v1 = batch_items[seg.item_off + i1].v;
                if (!has_row_W[v1->W])
                  continue;
                int M1p = MAX(v1->M, Mstart);
                force_eval_comp_v1<false>(
                    v1, spline_obj_M, pos_Wc, h_cv, vt_G, dv, c,
                    seg.Ga, seg.nG, seg.xG0, seg.yG0, seg.zG0,
                    Mstart, Mstop, M1p - Mstart, Mloc, W_seg, 1.0,
                    F_M);
              }
            }
          }
          batch_len = 0;
          batch_segs.clear();
          batch_items.clear();
        };

        for (const auto& bdesc : dense_plan.batches) {
          for (int s = bdesc.seg_beg; s < bdesc.seg_end; s++) {
            const LFCSegRef& seg = dense_plan.segs[s];
            if (batch_len + seg.nG > B_G_dense)
              flush_force_real();
            int iza = seg.Ga % n_c[2] + beg_c[2];
            int iy = (seg.Ga / n_c[2]) % n_c[1] + beg_c[1];
            int ix = (int)(seg.Ga / nc12) + beg_c[0];
            double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
            double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
            double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
            std::memset(Phi_buf.data() + (size_t)batch_len * nM_i, 0,
                        (size_t)seg.nG * nM_i * sizeof(double));
            int item_off = (int)batch_items.size();
            for (int k_i = 0; k_i < seg.ni; k_i++) {
              const LFCSegItem& it = dense_plan.items[seg.item_off + k_i];
              const LFVolume* v = &vol_W[it.W];
              int M = v->M;
              int nm = v->nm;
              const double* A_gm = it.A_gm;
              for (int g = 0; g < seg.nG; g++) {
                double* dst = Phi_buf.data() + (size_t)(batch_len + g) * nM_i + M;
                const double* src = A_gm + (size_t)g * nm;
                for (int m = 0; m < nm; m++)
                  dst[m] += src[m];
              }
              batch_items.push_back({v, (size_t)(A_gm - v->A_gm), 1.0});
            }
            batch_segs.push_back({
                seg.Ga, seg.nG, batch_len, xG0, yG0, zG0, item_off, seg.ni});
            batch_len += seg.nG;
          }
        }
        flush_force_real();
      } else {
        const double_complex* rho_MM = (const double_complex*)rho_MM_data;
        std::vector<double_complex> Phi_c((size_t)B_G_dense * nM_i);
        std::vector<double_complex> W_c((size_t)B_G_dense * Mloc);
        auto flush_force_complex = [&]() {
          if (batch_len == 0)
            return;
          double_complex one(1.0, 0.0), zero(0.0, 0.0);
          int K = batch_len;
          myzgemm("T", "N", &Mloc, &K, &nM_i, &one,
                  const_cast<double_complex*>(rho_MM), &nM_i,
                  Phi_c.data(), &nM_i,
                  &zero, W_c.data(), &Mloc);
          for (const auto& seg : batch_segs) {
            const double_complex* W_seg = W_c.data() + (size_t)seg.g_off_batch * Mloc;
            if (c == -1) {
              eval_dense_seg_grouped(seg, W_seg, true);
            } else {
              for (int i1 = 0; i1 < seg.ni; i1++) {
                const ForceSegItem& it = batch_items[seg.item_off + i1];
                const LFVolume* v1 = it.v;
                if (!has_row_W[v1->W])
                  continue;
                int M1p = MAX(v1->M, Mstart);
                force_eval_comp_v1<true>(
                    v1, spline_obj_M, pos_Wc, h_cv, vt_G, dv, c,
                    seg.Ga, seg.nG, seg.xG0, seg.yG0, seg.zG0,
                    Mstart, Mstop, M1p - Mstart, Mloc, W_seg, it.phase,
                    F_M);
              }
            }
          }
          batch_len = 0;
          batch_segs.clear();
          batch_items.clear();
        };

        for (const auto& bdesc : dense_plan.batches) {
          for (int s = bdesc.seg_beg; s < bdesc.seg_end; s++) {
            const LFCSegRef& seg = dense_plan.segs[s];
            if (batch_len + seg.nG > B_G_dense)
              flush_force_complex();
            int iza = seg.Ga % n_c[2] + beg_c[2];
            int iy = (seg.Ga / n_c[2]) % n_c[1] + beg_c[1];
            int ix = (int)(seg.Ga / nc12) + beg_c[0];
            double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
            double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
            double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
            std::memset(reinterpret_cast<double*>(Phi_c.data() + (size_t)batch_len * nM_i), 0,
                        2 * (size_t)seg.nG * nM_i * sizeof(double));
            int item_off = (int)batch_items.size();
            for (int k_i = 0; k_i < seg.ni; k_i++) {
              const LFCSegItem& it = dense_plan.items[seg.item_off + k_i];
              const LFVolume* v = &vol_W[it.W];
              int M = v->M;
              int nm = v->nm;
              double_complex ph = phase_W[v->W];
              double pr = creal(ph);
              double pi = cimag(ph);
              const double* A_gm = it.A_gm;
              for (int g = 0; g < seg.nG; g++) {
                double* dst = reinterpret_cast<double*>(
                    Phi_c.data() + (size_t)(batch_len + g) * nM_i + M);
                const double* src = A_gm + (size_t)g * nm;
                for (int m = 0; m < nm; m++) {
                  double a = src[m];
                  dst[2 * m] += pr * a;
                  dst[2 * m + 1] += pi * a;
                }
              }
              batch_items.push_back({v, (size_t)(A_gm - v->A_gm), ph});
            }
            batch_segs.push_back({
                seg.Ga, seg.nG, batch_len, xG0, yG0, zG0, item_off, seg.ni});
            batch_len += seg.nG;
          }
        }
        flush_force_complex();
      }
      (void)k_arg;
      Py_RETURN_NONE;
    }

    const LFCBatchPlan& plan = get_or_build_batch_plan(
        lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop);
    const std::vector<LFCSegRef>& segs = plan.segs;
    const std::vector<LFCSegItem>& items = plan.items;
    const std::vector<LFCBatchDesc>& batches = plan.batches;
    const double_complex* phase_W = bloch ? (lfc->phase_kW + k * lfc->nW) : nullptr;

    struct ActiveVolInfo {
      const LFVolume* v;
      int r1;
      int M1p;
      int nm1p;
      int m1start;
      double_complex phase;
      int pos_grp;
    };

    auto process_force_batch = [&](
        const LFCBatchDesc& batch, LFCThreadWS& ws,
        double* dst_F0, double* dst_F1, double* dst_F2, double* dst_Fc,
        std::vector<ActiveVolInfo>& act_vols,
        std::vector<int>& grp_head, std::vector<int>& grp_next,
        std::vector<int>& grp_W) {
      int Nu = 0, Nu1 = 0;
      fold_batch_items(batch, segs.data(), items.data(), vol_W,
                       nM_i, Mstart, Mstop, ws, Nu, Nu1);
      if (Nu1 <= 0 || Nu <= 0)
        return;
      int nu = (int)ws.uniq_M.size();
      int K = batch.batch_G;
      int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;

      if (!bloch) {
        pack_A_fold_real(batch, segs.data(), items.data(), ws, Nu);
        if (use_cf) {
          const double* C_occ = (const double*)C_occ_data;
          ws.W_buf.assign((size_t)K * Nu1, 0.0);
          const int Bn = 256;
          double one = 1.0, zero = 0.0;
          for (int n0 = 0; n0 < n_occ; n0 += Bn) {
            int bn = std::min(Bn, n_occ - n0);
            ws.B_buf.resize((size_t)bn * Nu);
            ws.R_sub.resize((size_t)bn * Nu1);
            ws.A1_fold.resize((size_t)K * bn);
            for (int n = 0; n < bn; n++) {
              const double* c_row = C_occ + (ptrdiff_t)(n0 + n) * nM;
              double f = f_occ[n0 + n];
              double* dst2 = ws.B_buf.data() + (size_t)n * Nu;
              double* dst1 = ws.R_sub.data() + (size_t)n * Nu1;
              for (int u = 0; u < nu; u++) {
                std::memcpy(dst2 + ws.uniq_col[u], c_row + ws.uniq_M[u],
                            (size_t)ws.uniq_nm[u] * sizeof(double));
                int nm1p = ws.uniq_nm1p[u];
                if (nm1p > 0) {
                  const double* src1 = c_row + ws.uniq_M1p[u];
                  double* d1 = dst1 + ws.uniq_r1[u];
                  for (int m1 = 0; m1 < nm1p; m1++)
                    d1[m1] = f * src1[m1];
                }
              }
            }
            dgemm_("T", "N", &bn, &K, &Nu, &one,
                   ws.B_buf.data(), &Nu,
                   ws.A_fold.data(), &Nu,
                   &zero, ws.A1_fold.data(), &bn);
            dgemm_("N", "N", &Nu1, &K, &bn, &one,
                   ws.R_sub.data(), &Nu1,
                   ws.A1_fold.data(), &bn,
                   &one, ws.W_buf.data(), &Nu1);
          }
        } else {
        const double* rho_MM = (const double*)rho_MM_data;
        ws.W_buf.resize((size_t)K * Nu1);
        if (K >= 2 && (ptrdiff_t)K * Nu1 * Nu >= 256) {
          ws.R_sub.resize((size_t)Nu1 * Nu);
          for (int u1 = 0; u1 < nu; u1++) {
            int nm1p = ws.uniq_nm1p[u1];
            if (nm1p <= 0)
              continue;
            int M1p = ws.uniq_M1p[u1];
            int r1 = ws.uniq_r1[u1];
            for (int u2 = 0; u2 < nu; u2++) {
              int M2 = ws.uniq_M[u2];
              int nm2 = ws.uniq_nm[u2];
              int c2 = ws.uniq_col[u2];
              const double* rho_mm = rho_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
              double* R_mm = ws.R_sub.data() + (size_t)r1 * Nu + c2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                std::memcpy(R_mm + (size_t)m1 * Nu,
                            rho_mm + (ptrdiff_t)m1 * nM,
                            nm2 * sizeof(double));
              }
            }
          }
          double one = 1.0, zero = 0.0;
          dgemm_("T", "N", &Nu1, &K, &Nu, &one,
                 ws.R_sub.data(), &Nu,
                 ws.A_fold.data(), &Nu,
                 &zero, ws.W_buf.data(), &Nu1);
        } else {
          for (int g = 0; g < K; g++) {
            const double* a_g = ws.A_fold.data() + (size_t)g * Nu;
            double* w_g = ws.W_buf.data() + (size_t)g * Nu1;
            for (int u1 = 0; u1 < nu; u1++) {
              int nm1p = ws.uniq_nm1p[u1];
              if (nm1p <= 0)
                continue;
              int M1p = ws.uniq_M1p[u1];
              int r1 = ws.uniq_r1[u1];
              for (int m1 = 0; m1 < nm1p; m1++) {
                const double* rho_row = rho_MM + (ptrdiff_t)(M1p - Mstart + m1) * nM;
                double sum = 0.0;
                for (int u2 = 0; u2 < nu; u2++) {
                  int M2 = ws.uniq_M[u2];
                  int nm2 = ws.uniq_nm[u2];
                  int c2 = ws.uniq_col[u2];
                  const double* r_mm = rho_row + M2;
                  const double* a_mm = a_g + c2;
                  for (int m2 = 0; m2 < nm2; m2++)
                    sum += a_mm[m2] * r_mm[m2];
                }
                w_g[r1 + m1] = sum;
              }
            }
          }
        }
        }
      } else {
        pack_Ac_fold_complex(batch, segs.data(), items.data(), phase_W, ws, Nu);
        if (use_cf) {
          const double_complex* C_occ = (const double_complex*)C_occ_data;
          ws.Wc_buf.assign((size_t)K * Nu1, double_complex(0.0, 0.0));
          const int Bn = 256;
          double_complex one(1.0, 0.0), zero(0.0, 0.0);
          for (int n0 = 0; n0 < n_occ; n0 += Bn) {
            int bn = std::min(Bn, n_occ - n0);
            ws.C_sub.resize((size_t)bn * Nu);
            ws.Rc_sub.resize((size_t)bn * Nu1);
            ws.Out_c.resize((size_t)K * bn);
            for (int n = 0; n < bn; n++) {
              const double_complex* c_row = C_occ + (ptrdiff_t)(n0 + n) * nM;
              double f = f_occ[n0 + n];
              double_complex* dst2 = ws.C_sub.data() + (size_t)n * Nu;
              double_complex* dst1 = ws.Rc_sub.data() + (size_t)n * Nu1;
              for (int u = 0; u < nu; u++) {
                const double_complex* src2 = c_row + ws.uniq_M[u];
                double_complex* d2 = dst2 + ws.uniq_col[u];
                int nm2 = ws.uniq_nm[u];
                for (int m2 = 0; m2 < nm2; m2++)
                  d2[m2] = conj(src2[m2]);
                int nm1p = ws.uniq_nm1p[u];
                if (nm1p > 0) {
                  const double_complex* src1 = c_row + ws.uniq_M1p[u];
                  double_complex* d1 = dst1 + ws.uniq_r1[u];
                  for (int m1 = 0; m1 < nm1p; m1++)
                    d1[m1] = f * src1[m1];
                }
              }
            }
            myzgemm("T", "N", &bn, &K, &Nu, &one,
                    ws.C_sub.data(), &Nu,
                    ws.Ac_fold.data(), &Nu,
                    &zero, ws.Out_c.data(), &bn);
            myzgemm("N", "N", &Nu1, &K, &bn, &one,
                    ws.Rc_sub.data(), &Nu1,
                    ws.Out_c.data(), &bn,
                    &one, ws.Wc_buf.data(), &Nu1);
          }
        } else {
        const double_complex* rho_MM = (const double_complex*)rho_MM_data;
        ws.Wc_buf.resize((size_t)K * Nu1);
        if (K >= 2 && (ptrdiff_t)K * Nu1 * Nu >= 64) {
          ws.Rc_sub.resize((size_t)Nu1 * Nu);
          for (int u1 = 0; u1 < nu; u1++) {
            int nm1p = ws.uniq_nm1p[u1];
            if (nm1p <= 0)
              continue;
            int M1p = ws.uniq_M1p[u1];
            int r1 = ws.uniq_r1[u1];
            for (int u2 = 0; u2 < nu; u2++) {
              int M2 = ws.uniq_M[u2];
              int nm2 = ws.uniq_nm[u2];
              int c2 = ws.uniq_col[u2];
              const double_complex* rho_mm = rho_MM + (ptrdiff_t)(M1p - Mstart) * nM + M2;
              double_complex* R_mm = ws.Rc_sub.data() + (size_t)r1 * Nu + c2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                std::memcpy(R_mm + (size_t)m1 * Nu,
                            rho_mm + (ptrdiff_t)m1 * nM,
                            nm2 * sizeof(double_complex));
              }
            }
          }
          double_complex one(1.0, 0.0), zero(0.0, 0.0);
          myzgemm("T", "N", &Nu1, &K, &Nu, &one,
                  ws.Rc_sub.data(), &Nu,
                  ws.Ac_fold.data(), &Nu,
                  &zero, ws.Wc_buf.data(), &Nu1);
        } else {
          for (int g = 0; g < K; g++) {
            const double_complex* a_g = ws.Ac_fold.data() + (size_t)g * Nu;
            double_complex* w_g = ws.Wc_buf.data() + (size_t)g * Nu1;
            for (int u1 = 0; u1 < nu; u1++) {
              int nm1p = ws.uniq_nm1p[u1];
              if (nm1p <= 0)
                continue;
              int M1p = ws.uniq_M1p[u1];
              int r1 = ws.uniq_r1[u1];
              for (int m1 = 0; m1 < nm1p; m1++) {
                const double_complex* rho_row = rho_MM + (ptrdiff_t)(M1p - Mstart + m1) * nM;
                double_complex sum(0.0, 0.0);
                for (int u2 = 0; u2 < nu; u2++) {
                  int M2 = ws.uniq_M[u2];
                  int nm2 = ws.uniq_nm[u2];
                  int c2 = ws.uniq_col[u2];
                  const double_complex* r_mm = rho_row + M2;
                  const double_complex* a_mm = a_g + c2;
                  for (int m2 = 0; m2 < nm2; m2++)
                    sum += a_mm[m2] * r_mm[m2];
                }
                w_g[r1 + m1] = sum;
              }
            }
          }
        }
        }
      }

      const ptrdiff_t nc12 = (ptrdiff_t)n_c[2] * n_c[1];
      int g_cur = 0;
      for (int s = batch.seg_beg; s < batch.seg_end; s++) {
        const LFCSegRef& seg = segs[s];
        int iza = seg.Ga % n_c[2] + beg_c[2];
        int iy = (seg.Ga / n_c[2]) % n_c[1] + beg_c[1];
        int ix = (int)(seg.Ga / nc12) + beg_c[0];
        double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
        double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
        double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;

        if (c == -1 && have_dA) {
          for (int it_k = 0; it_k < seg.ni; it_k++) {
            int it_idx = seg.item_off + it_k;
            int u = ws.item_u[it_idx - base_item];
            int nm1p = ws.uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            const LFCSegItem& it = items[it_idx];
            int W = it.W;
            const LFVolume* v1 = &vol_W[W];
            int M1 = v1->M;
            int nm1 = v1->nm;
            int M1p = MAX(M1, Mstart);
            int m1start = M1p - M1;
            int moff = M1p - Mstart;
            int r1 = ws.uniq_r1[u];
            size_t ngm = (size_t)lfc->ngm_W[W];
            size_t gm_off = (size_t)(it.A_gm - v1->A_gm) + (size_t)m1start;
            const double* dAx_base = dA_ptr + dA_off_ptr[W] + gm_off;
            const double* dAy_base = dAx_base + ngm;
            const double* dAz_base = dAy_base + ngm;
            double_complex ph = bloch ? phase_W[W] : double_complex(1.0, 0.0);
            double p1r = creal(ph), p1i = cimag(ph);
            double f0_loc[32], f1_loc[32], f2_loc[32];
            std::vector<double> f_heap;
            double *f0 = f0_loc, *f1 = f1_loc, *f2 = f2_loc;
            if (nm1p > 32) {
              f_heap.assign(3 * (size_t)nm1p, 0.0);
              f0 = f_heap.data();
              f1 = f0 + nm1p;
              f2 = f1 + nm1p;
            } else {
              for (int m1 = 0; m1 < nm1p; m1++) {
                f0[m1] = 0.0;
                f1[m1] = 0.0;
                f2[m1] = 0.0;
              }
            }
            for (int g = 0; g < seg.nG; g++) {
              double vtdv = vt_G[seg.Ga + g] * dv;
              const double* dAx = dAx_base + (size_t)g * nm1;
              const double* dAy = dAy_base + (size_t)g * nm1;
              const double* dAz = dAz_base + (size_t)g * nm1;
              if (!bloch) {
                const double* W_g = ws.W_buf.data() + (size_t)(g_cur + g) * Nu1 + r1;
                for (int m1 = 0; m1 < nm1p; m1++) {
                  double wv = vtdv * W_g[m1];
                  f0[m1] += wv * dAx[m1];
                  f1[m1] += wv * dAy[m1];
                  f2[m1] += wv * dAz[m1];
                }
              } else {
                const double_complex* Wc_g = ws.Wc_buf.data() + (size_t)(g_cur + g) * Nu1 + r1;
                for (int m1 = 0; m1 < nm1p; m1++) {
                  double_complex wc = Wc_g[m1];
                  double wv = vtdv * (p1r * creal(wc) + p1i * cimag(wc));
                  f0[m1] += wv * dAx[m1];
                  f1[m1] += wv * dAy[m1];
                  f2[m1] += wv * dAz[m1];
                }
              }
            }
            for (int m1 = 0; m1 < nm1p; m1++) {
              dst_F0[moff + m1] += f0[m1];
              dst_F1[moff + m1] += f1[m1];
              dst_F2[moff + m1] += f2[m1];
            }
          }
        } else if (c == -1) {
          act_vols.clear();
          grp_head.clear();
          grp_next.clear();
          grp_W.clear();
          for (int it_k = 0; it_k < seg.ni; it_k++) {
            int it_idx = seg.item_off + it_k;
            int u = ws.item_u[it_idx - base_item];
            int nm1p = ws.uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            const LFVolume* v1 = &vol_W[items[it_idx].W];
            int M1 = v1->M;
            int M1p = MAX(M1, Mstart);
            const double* p = pos_Wc[v1->W];
            int pg = -1;
            for (size_t q = 0; q < grp_W.size(); q++) {
              const double* pq = pos_Wc[grp_W[q]];
              if (pq[0] == p[0] && pq[1] == p[1] && pq[2] == p[2]) {
                pg = (int)q;
                break;
              }
            }
            int idx = (int)act_vols.size();
            if (pg < 0) {
              pg = (int)grp_W.size();
              grp_W.push_back(v1->W);
              grp_head.push_back(idx);
              grp_next.push_back(-1);
            } else {
              grp_next.push_back(grp_head[pg]);
              grp_head[pg] = idx;
            }
            double_complex ph = bloch ? phase_W[v1->W] : double_complex(1.0, 0.0);
            act_vols.push_back({v1, ws.uniq_r1[u], M1p, nm1p, M1p - M1, ph, pg});
          }

          for (size_t pg = 0; pg < grp_head.size(); pg++) {
            const double* pos_c = pos_Wc[grp_W[pg]];
            double x = xG0 - pos_c[0];
            double y = yG0 - pos_c[1];
            double z = zG0 - pos_c[2];
            for (int g = 0; g < seg.nG; g++) {
              double vtdv = vt_G[seg.Ga + g] * dv;
              double r2 = x * x + y * y + z * z;
              double r = sqrt(r2);
              uint8_t l_done[5] = {0, 0, 0, 0, 0};
              double dYx[5][9], dYy[5][9], dYz[5][9], rlY[5][9];
              const double* W_g = !bloch ? (ws.W_buf.data() + (size_t)(g_cur + g) * Nu1) : nullptr;
              const double_complex* Wc_g = bloch ? (ws.Wc_buf.data() + (size_t)(g_cur + g) * Nu1) : nullptr;
              for (int idx = grp_head[pg]; idx >= 0; idx = grp_next[idx]) {
                const ActiveVolInfo& av = act_vols[idx];
                const LFVolume* v1 = av.v;
                int nm1 = v1->nm;
                int l = (nm1 - 1) / 2;
                const bmgsspline* spline =
                    (const bmgsspline*)(&(spline_obj_M[v1->M]->spline));
                double f, dfdr;
                bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
                double dfdr_over_r = (r > 1e-15) ? (dfdr / r) : 0.0;
                double p1r = creal(av.phase), p1i = cimag(av.phase);
                int moff = av.M1p - Mstart;
                if (l == 0) {
                  double w = !bloch
                      ? W_g[av.r1]
                      : (p1r * creal(Wc_g[av.r1]) + p1i * cimag(Wc_g[av.r1]));
                  double wdf = vtdv * w * dfdr_over_r * 0.28209479177387814;
                  dst_F0[moff] += wdf * x;
                  dst_F1[moff] += wdf * y;
                  dst_F2[moff] += wdf * z;
                } else if (l <= 4) {
                  if (!l_done[l]) {
                    spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dYx[l]);
                    spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dYy[l]);
                    spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dYz[l]);
                    spherical_harmonics(l, 1.0, x, y, z, r2, rlY[l]);
                    l_done[l] = 1;
                  }
                  for (int m1 = 0; m1 < av.nm1p; m1++) {
                    int mi = m1 + av.m1start;
                    double w = !bloch
                        ? W_g[av.r1 + m1]
                        : (p1r * creal(Wc_g[av.r1 + m1]) + p1i * cimag(Wc_g[av.r1 + m1]));
                    double wv = vtdv * w;
                    double rls = dfdr_over_r * rlY[l][mi];
                    dst_F0[moff + m1] += wv * (f * dYx[l][mi] + rls * x);
                    dst_F1[moff + m1] += wv * (f * dYy[l][mi] + rls * y);
                    dst_F2[moff + m1] += wv * (f * dYz[l][mi] + rls * z);
                  }
                } else {
                  std::vector<double> dx(nm1), dy(nm1), dz(nm1), rly(nm1);
                  spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dx.data());
                  spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dy.data());
                  spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dz.data());
                  spherical_harmonics(l, 1.0, x, y, z, r2, rly.data());
                  for (int m1 = 0; m1 < av.nm1p; m1++) {
                    int mi = m1 + av.m1start;
                    double w = !bloch
                        ? W_g[av.r1 + m1]
                        : (p1r * creal(Wc_g[av.r1 + m1]) + p1i * cimag(Wc_g[av.r1 + m1]));
                    double wv = vtdv * w;
                    double rls = dfdr_over_r * rly[mi];
                    dst_F0[moff + m1] += wv * (f * dx[mi] + rls * x);
                    dst_F1[moff + m1] += wv * (f * dy[mi] + rls * y);
                    dst_F2[moff + m1] += wv * (f * dz[mi] + rls * z);
                  }
                }
              }
              x += h_cv[6];
              y += h_cv[7];
              z += h_cv[8];
            }
          }
        } else {
          for (int it_k = 0; it_k < seg.ni; it_k++) {
            int it_idx = seg.item_off + it_k;
            int u = ws.item_u[it_idx - base_item];
            int nm1p = ws.uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            const LFVolume* v1 = &vol_W[items[it_idx].W];
            int M1 = v1->M;
            int nm1 = v1->nm;
            int M1p = MAX(M1, Mstart);
            int m1start = M1p - M1;
            const bmgsspline* spline =
                (const bmgsspline*)(&(spline_obj_M[M1]->spline));
            int l = (nm1 - 1) / 2;
            const double* pos_c = pos_Wc[v1->W];
            double x = xG0 - pos_c[0];
            double y = yG0 - pos_c[1];
            double z = zG0 - pos_c[2];
            double stack_buf[3 * 32];
            std::vector<double> heap_buf;
            double* buf = (nm1 > 32) ? (heap_buf.resize(3 * (size_t)nm1), heap_buf.data()) : stack_buf;
            double* fdYdc_m = buf;
            double* rlYdfdr_m = buf + nm1;
            double* f_loc = buf + 2 * nm1;
            for (int m1 = 0; m1 < nm1p; m1++)
              f_loc[m1] = 0.0;
            double_complex ph = bloch ? phase_W[v1->W] : double_complex(1.0, 0.0);
            double p1r = creal(ph), p1i = cimag(ph);
            int r1 = ws.uniq_r1[u];
            for (int g = 0; g < seg.nG; g++) {
              double vtdv = vt_G[seg.Ga + g] * dv;
              double R_c[] = {x, y, z};
              double r2 = x * x + y * y + z * z;
              double r = sqrt(r2);
              double Rcinvr = r > 1e-15 ? R_c[c] / r : 0.0;
              double f, dfdr;
              bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
              switch (c) {
              case 0: spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYdc_m); break;
              case 1: spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYdc_m); break;
              case 2: spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYdc_m); break;
              }
              spherical_harmonics(l, dfdr * Rcinvr, x, y, z, r2, rlYdfdr_m);
              const double* W_g = !bloch ? (ws.W_buf.data() + (size_t)(g_cur + g) * Nu1) : nullptr;
              const double_complex* Wc_g = bloch ? (ws.Wc_buf.data() + (size_t)(g_cur + g) * Nu1) : nullptr;
              for (int m1 = 0; m1 < nm1p; m1++) {
                int idx = m1 + m1start;
                double w = !bloch
                    ? W_g[r1 + m1]
                    : (p1r * creal(Wc_g[r1 + m1]) + p1i * cimag(Wc_g[r1 + m1]));
                f_loc[m1] += vtdv * w * (fdYdc_m[idx] + rlYdfdr_m[idx]);
              }
              x += h_cv[6];
              y += h_cv[7];
              z += h_cv[8];
            }
            int moff = M1p - Mstart;
            for (int m1 = 0; m1 < nm1p; m1++)
              dst_Fc[moff + m1] += f_loc[m1];
          }
        }
        g_cur += seg.nG;
      }
    };

    int nb = (int)batches.size();
    if (nb > 0) {
      if (max_threads <= 1 || lfc->nB < 16) {
        LFCThreadWS ws;
        std::vector<ActiveVolInfo> act_vols;
        std::vector<int> grp_head, grp_next, grp_W;
        for (int b = 0; b < nb; b++)
          process_force_batch(batches[b], ws, F0, F1, F2, F_M,
                              act_vols, grp_head, grp_next, grp_W);
      } else {
        #pragma omp parallel
        {
          LFCThreadWS ws;
          std::vector<ActiveVolInfo> act_vols;
          std::vector<int> grp_head, grp_next, grp_W;
          std::vector<double> F_loc((c == -1 ? 3 : 1) * (size_t)Mloc, 0.0);
          double* l0 = F_loc.data();
          double* l1 = (c == -1) ? (F_loc.data() + Mloc) : F_loc.data();
          double* l2 = (c == -1) ? (F_loc.data() + 2 * Mloc) : F_loc.data();
          #pragma omp for schedule(dynamic, 1)
          for (int b = 0; b < nb; b++)
            process_force_batch(batches[b], ws, l0, l1, l2, l0,
                                act_vols, grp_head, grp_next, grp_W);
          #pragma omp critical
          {
            if (c == -1) {
              for (int m = 0; m < Mloc; m++) {
                F0[m] += l0[m];
                F1[m] += l1[m];
                F2[m] += l2[m];
              }
            } else {
              for (int m = 0; m < Mloc; m++)
                F_M[m] += l0[m];
            }
          }
        }
      }
    }
    (void)k_arg;
    Py_RETURN_NONE;
  }
#endif

  // Fallback for GPAW_WITHOUT_BLAS or nM > INT32_MAX
  std::vector<int> M_to_u(nM, -1);
  std::vector<int> uniq_M, uniq_nm, uniq_col, uniq_M1p, uniq_nm1p, uniq_r1;
  std::vector<int> u_of_i;
  auto fold_seg = [&](int ni, LFVolume* const* volume_i,
                      int& Nu, int& Nu1) {
    u_of_i.resize(ni);
    uniq_M.clear();
    uniq_nm.clear();
    uniq_col.clear();
    uniq_M1p.clear();
    uniq_nm1p.clear();
    uniq_r1.clear();
    Nu = 0; Nu1 = 0;
    for (int i = 0; i < ni; i++) {
      LFVolume* v = volume_i[i];
      int M = v->M;
      int nm = v->nm;
      int u = (M >= 0 && M < nM) ? M_to_u[M] : -1;
      if (u < 0 || uniq_nm[u] != nm) {
        if (u >= 0) {
          int found = -1;
          for (int k_u = 0; k_u < (int)uniq_M.size(); k_u++) {
            if (uniq_M[k_u] == M && uniq_nm[k_u] == nm) {
              found = k_u;
              break;
            }
          }
          u = found;
        }
        if (u < 0) {
          u = (int)uniq_M.size();
          if (M >= 0 && M < nM && M_to_u[M] < 0)
            M_to_u[M] = u;
          uniq_M.push_back(M);
          uniq_nm.push_back(nm);
          uniq_col.push_back(Nu);
          Nu += nm;
          int M1p = MAX(M, Mstart);
          int nm1p = MIN(M + nm, Mstop) - M1p;
          uniq_M1p.push_back(M1p);
          uniq_nm1p.push_back(nm1p);
          uniq_r1.push_back(Nu1);
          if (nm1p > 0)
            Nu1 += nm1p;
        }
      }
      u_of_i[i] = u;
    }
    for (size_t u = 0; u < uniq_M.size(); u++) {
      int M = uniq_M[u];
      if (M >= 0 && M < nM)
        M_to_u[M] = -1;
    }
  };

  if (!bloch) {
    const double* rho_MM = (const double*)rho_MM_data;
    const double* C_occ = (const double*)C_occ_data;
    std::vector<double> A_fold, W_buf, c_dot_a;
    GRID_LOOP_START(lfc, -1, 0) {
      int Nu = 0, Nu1 = 0;
      fold_seg(ni, volume_i, Nu, Nu1);
      if (Nu1 > 0 && Nu > 0) {
        int nu = (int)uniq_M.size();
        A_fold.assign((size_t)nG * Nu, 0.0);
        for (int i = 0; i < ni; i++) {
          int u = u_of_i[i];
          int col = uniq_col[u];
          int nm = uniq_nm[u];
          const double* A_gm = volume_i[i]->A_gm;
          for (int g = 0; g < nG; g++) {
            double* dst = A_fold.data() + (size_t)g * Nu + col;
            const double* src = A_gm + (size_t)g * nm;
            for (int m = 0; m < nm; m++)
              dst[m] += src[m];
          }
        }
        W_buf.resize((size_t)nG * Nu1);
        if (use_cf) {
          c_dot_a.resize((size_t)n_occ);
          for (int g = 0; g < nG; g++) {
            const double* a_g = A_fold.data() + (size_t)g * Nu;
            double* w_g = W_buf.data() + (size_t)g * Nu1;
            for (int n = 0; n < n_occ; n++) {
              const double* c_row = C_occ + (ptrdiff_t)n * nM;
              double s = 0.0;
              for (int u2 = 0; u2 < nu; u2++) {
                int M2 = uniq_M[u2];
                int nm2 = uniq_nm[u2];
                int c2 = uniq_col[u2];
                for (int m2 = 0; m2 < nm2; m2++)
                  s += a_g[c2 + m2] * c_row[M2 + m2];
              }
              c_dot_a[n] = f_occ[n] * s;
            }
            for (int u1 = 0; u1 < nu; u1++) {
              int nm1p = uniq_nm1p[u1];
              if (nm1p <= 0)
                continue;
              int M1p = uniq_M1p[u1];
              int r1 = uniq_r1[u1];
              for (int m1 = 0; m1 < nm1p; m1++) {
                double sum = 0.0;
                for (int n = 0; n < n_occ; n++)
                  sum += c_dot_a[n] * C_occ[(ptrdiff_t)n * nM + (M1p + m1)];
                w_g[r1 + m1] = sum;
              }
            }
          }
        } else {
        for (int g = 0; g < nG; g++) {
          const double* a_g = A_fold.data() + (size_t)g * Nu;
          double* w_g = W_buf.data() + (size_t)g * Nu1;
          for (int u1 = 0; u1 < nu; u1++) {
            int nm1p = uniq_nm1p[u1];
            if (nm1p <= 0)
              continue;
            int M1p = uniq_M1p[u1];
            int r1 = uniq_r1[u1];
            for (int m1 = 0; m1 < nm1p; m1++) {
              const double* rho_row = rho_MM + (ptrdiff_t)(M1p - Mstart + m1) * nM;
              double sum = 0.0;
              for (int u2 = 0; u2 < nu; u2++) {
                int M2 = uniq_M[u2];
                int nm2 = uniq_nm[u2];
                int c2 = uniq_col[u2];
                const double* r_mm = rho_row + M2;
                const double* a_mm = a_g + c2;
                for (int m2 = 0; m2 < nm2; m2++)
                  sum += a_mm[m2] * r_mm[m2];
              }
              w_g[r1 + m1] = sum;
            }
          }
        }
        }
        int iza = Ga % n_c[2] + beg_c[2];
        int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
        int ix = Ga / (n_c[2] * n_c[1]) + beg_c[0];
        double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
        double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
        double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
        for (int i1 = 0; i1 < ni; i1++) {
          int u1 = u_of_i[i1];
          if (uniq_nm1p[u1] <= 0)
            continue;
          if (c == -1) {
            force_eval_fused_v1<false>(
                volume_i[i1], spline_obj_M, pos_Wc, h_cv, vt_G, dv,
                Ga, nG, xG0, yG0, zG0,
                Mstart, Mstop, uniq_r1[u1], Nu1, W_buf.data(), 1.0,
                F0, F1, F2);
          } else {
            force_eval_comp_v1<false>(
                volume_i[i1], spline_obj_M, pos_Wc, h_cv, vt_G, dv, c,
                Ga, nG, xG0, yG0, zG0,
                Mstart, Mstop, uniq_r1[u1], Nu1, W_buf.data(), 1.0,
                F_M);
          }
        }
      }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
  } else {
    const double_complex* rho_MM = (const double_complex*)rho_MM_data;
    const double_complex* C_occ = (const double_complex*)C_occ_data;
    std::vector<double_complex> A_fold, W_buf, c_dot_a;
    GRID_LOOP_START(lfc, k, 0) {
      int Nu = 0, Nu1 = 0;
      fold_seg(ni, volume_i, Nu, Nu1);
      if (Nu1 > 0 && Nu > 0) {
        int nu = (int)uniq_M.size();
        A_fold.assign((size_t)nG * Nu, double_complex(0.0, 0.0));
        for (int i = 0; i < ni; i++) {
          int u = u_of_i[i];
          int col = uniq_col[u];
          int nm = uniq_nm[u];
          double pr = creal(phase_i[i]);
          double pi = cimag(phase_i[i]);
          const double* A_gm = volume_i[i]->A_gm;
          for (int g = 0; g < nG; g++) {
            double* dst = reinterpret_cast<double*>(
                A_fold.data() + (size_t)g * Nu + col);
            const double* src = A_gm + (size_t)g * nm;
            for (int m = 0; m < nm; m++) {
              double a = src[m];
              dst[2 * m] += pr * a;
              dst[2 * m + 1] += pi * a;
            }
          }
        }
        W_buf.resize((size_t)nG * Nu1);
        if (use_cf) {
          c_dot_a.resize((size_t)n_occ);
          for (int g = 0; g < nG; g++) {
            const double_complex* a_g = A_fold.data() + (size_t)g * Nu;
            double_complex* w_g = W_buf.data() + (size_t)g * Nu1;
            for (int n = 0; n < n_occ; n++) {
              const double_complex* c_row = C_occ + (ptrdiff_t)n * nM;
              double_complex s(0.0, 0.0);
              for (int u2 = 0; u2 < nu; u2++) {
                int M2 = uniq_M[u2];
                int nm2 = uniq_nm[u2];
                int c2 = uniq_col[u2];
                for (int m2 = 0; m2 < nm2; m2++)
                  s += a_g[c2 + m2] * conj(c_row[M2 + m2]);
              }
              c_dot_a[n] = f_occ[n] * s;
            }
            for (int u1 = 0; u1 < nu; u1++) {
              int nm1p = uniq_nm1p[u1];
              if (nm1p <= 0)
                continue;
              int M1p = uniq_M1p[u1];
              int r1 = uniq_r1[u1];
              for (int m1 = 0; m1 < nm1p; m1++) {
                double_complex sum(0.0, 0.0);
                for (int n = 0; n < n_occ; n++)
                  sum += c_dot_a[n] * C_occ[(ptrdiff_t)n * nM + (M1p + m1)];
                w_g[r1 + m1] = sum;
              }
            }
          }
        } else {
        for (int g = 0; g < nG; g++) {
          const double_complex* a_g = A_fold.data() + (size_t)g * Nu;
          double_complex* w_g = W_buf.data() + (size_t)g * Nu1;
          for (int u1 = 0; u1 < nu; u1++) {
            int nm1p = uniq_nm1p[u1];
            if (nm1p <= 0)
              continue;
            int M1p = uniq_M1p[u1];
            int r1 = uniq_r1[u1];
            for (int m1 = 0; m1 < nm1p; m1++) {
              const double_complex* rho_row = rho_MM + (ptrdiff_t)(M1p - Mstart + m1) * nM;
              double_complex sum(0.0, 0.0);
              for (int u2 = 0; u2 < nu; u2++) {
                int M2 = uniq_M[u2];
                int nm2 = uniq_nm[u2];
                int c2 = uniq_col[u2];
                const double_complex* r_mm = rho_row + M2;
                const double_complex* a_mm = a_g + c2;
                for (int m2 = 0; m2 < nm2; m2++)
                  sum += a_mm[m2] * r_mm[m2];
              }
              w_g[r1 + m1] = sum;
            }
          }
        }
        }
        int iza = Ga % n_c[2] + beg_c[2];
        int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
        int ix = Ga / (n_c[2] * n_c[1]) + beg_c[0];
        double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
        double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
        double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
        for (int i1 = 0; i1 < ni; i1++) {
          int u1 = u_of_i[i1];
          if (uniq_nm1p[u1] <= 0)
            continue;
          if (c == -1) {
            force_eval_fused_v1<true>(
                volume_i[i1], spline_obj_M, pos_Wc, h_cv, vt_G, dv,
                Ga, nG, xG0, yG0, zG0,
                Mstart, Mstop, uniq_r1[u1], Nu1, W_buf.data(), phase_i[i1],
                F0, F1, F2);
          } else {
            force_eval_comp_v1<true>(
                volume_i[i1], spline_obj_M, pos_Wc, h_cv, vt_G, dv, c,
                Ga, nG, xG0, yG0, zG0,
                Mstart, Mstop, uniq_r1[u1], Nu1, W_buf.data(), phase_i[i1],
                F_M);
          }
        }
      }
    }
    GRID_LOOP_STOP(lfc, k, 0);
  }
  Py_RETURN_NONE;
}

PyObject* calculate_potential_matrix_force_contribution(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* vt_G_obj;
  PyArrayObject* rho_MM_obj;
  PyArrayObject* F_M_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  int k, c;
  PyArrayObject* spline_obj_M_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* pos_Wc_obj;
  int Mstart, Mstop;

  if (!PyArg_ParseTuple(args, "OOOOOiiOOOii", &vt_G_obj, &rho_MM_obj,
                        &F_M_obj,
                        &h_cv_obj, &n_c_obj, &k, &c,
                        &spline_obj_M_obj, &beg_c_obj,
                        &pos_Wc_obj, &Mstart, &Mstop))
    return NULL;

  if (!PyArray_Check(vt_G_obj) || !PyArray_ISCARRAY_RO(vt_G_obj) ||
      !PyArray_Check(rho_MM_obj) || !PyArray_ISCARRAY_RO(rho_MM_obj) ||
      !PyArray_Check(F_M_obj) || !PyArray_ISCARRAY(F_M_obj) ||
      !PyArray_Check(h_cv_obj) || !PyArray_ISCARRAY_RO(h_cv_obj) ||
      !PyArray_Check(n_c_obj) || !PyArray_Check(beg_c_obj) ||
      !PyArray_Check(spline_obj_M_obj) || !PyArray_Check(pos_Wc_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "calculate_potential_matrix_force_contribution expects contiguous NumPy arrays.");
    return NULL;
  }

  npy_intp F_stride = (c == -1) ? PyArray_DIMS(F_M_obj)[1] : 0;
  return calculate_potential_matrix_force_contribution_impl(
      lfc,
      (const double*)PyArray_DATA(vt_G_obj),
      PyArray_DATA(rho_MM_obj),
      nullptr,
      nullptr,
      0,
      (double*)PyArray_DATA(F_M_obj),
      F_stride,
      (const double*)PyArray_DATA(h_cv_obj),
      (const long*)PyArray_DATA(n_c_obj),
      k, c,
      (const SplineObject**)PyArray_DATA(spline_obj_M_obj),
      LONGP(beg_c_obj),
      (const double (*)[3])PyArray_DATA(pos_Wc_obj),
      Mstart, Mstop,
      PyArray_DIMS(rho_MM_obj)[1]);
}

PyObject* calculate_potential_matrix_force_contribution_cf(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* vt_G_obj;
  PyArrayObject* C_occ_obj;
  PyArrayObject* f_occ_obj;
  PyArrayObject* F_M_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  int k, c;
  PyArrayObject* spline_obj_M_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* pos_Wc_obj;
  int Mstart, Mstop;

  if (!PyArg_ParseTuple(args, "OOOOOOiiOOOii", &vt_G_obj, &C_occ_obj,
                        &f_occ_obj, &F_M_obj,
                        &h_cv_obj, &n_c_obj, &k, &c,
                        &spline_obj_M_obj, &beg_c_obj,
                        &pos_Wc_obj, &Mstart, &Mstop))
    return NULL;

  if (!PyArray_Check(vt_G_obj) || !PyArray_ISCARRAY_RO(vt_G_obj) ||
      !PyArray_Check(C_occ_obj) || !PyArray_ISCARRAY_RO(C_occ_obj) ||
      !PyArray_Check(f_occ_obj) || !PyArray_ISCARRAY_RO(f_occ_obj) ||
      !PyArray_Check(F_M_obj) || !PyArray_ISCARRAY(F_M_obj) ||
      !PyArray_Check(h_cv_obj) || !PyArray_ISCARRAY_RO(h_cv_obj) ||
      !PyArray_Check(n_c_obj) || !PyArray_ISCARRAY_RO(n_c_obj) ||
      !PyArray_Check(beg_c_obj) || !PyArray_ISCARRAY_RO(beg_c_obj) ||
      !PyArray_Check(spline_obj_M_obj) || !PyArray_ISCARRAY_RO(spline_obj_M_obj) ||
      !PyArray_Check(pos_Wc_obj) || !PyArray_ISCARRAY_RO(pos_Wc_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "calculate_potential_matrix_force_contribution_cf expects contiguous NumPy arrays.");
    return NULL;
  }
  const int expected_type =
      lfc->bloch_boundary_conditions ? NPY_CDOUBLE : NPY_DOUBLE;
  if (PyArray_TYPE(vt_G_obj) != NPY_DOUBLE ||
      PyArray_TYPE(F_M_obj) != NPY_DOUBLE ||
      PyArray_TYPE(h_cv_obj) != NPY_DOUBLE ||
      PyArray_TYPE(n_c_obj) != NPY_LONG ||
      PyArray_TYPE(beg_c_obj) != NPY_LONG ||
      PyArray_TYPE(pos_Wc_obj) != NPY_DOUBLE ||
      PyArray_TYPE(spline_obj_M_obj) != NPY_OBJECT ||
      PyArray_TYPE(C_occ_obj) != expected_type ||
      PyArray_TYPE(f_occ_obj) != NPY_DOUBLE ||
      PyArray_NDIM(C_occ_obj) != 2 || PyArray_NDIM(f_occ_obj) != 1 ||
      PyArray_DIMS(C_occ_obj)[0] != PyArray_DIMS(f_occ_obj)[0]) {
    PyErr_SetString(PyExc_TypeError,
                    "Invalid array shape/dtype in calculate_potential_matrix_force_contribution_cf.");
    return NULL;
  }
  if (c < -1 || c > 2 || Mstart < 0 || Mstop < Mstart ||
      (lfc->bloch_boundary_conditions && (k < 0 || k >= lfc->nk))) {
    PyErr_SetString(PyExc_ValueError,
                    "Invalid index/bounds in calculate_potential_matrix_force_contribution_cf.");
    return NULL;
  }
  npy_intp Mloc = (npy_intp)(Mstop - Mstart);
  if ((c == -1 && (PyArray_NDIM(F_M_obj) != 2 ||
                   PyArray_DIMS(F_M_obj)[0] < 3 ||
                   PyArray_DIMS(F_M_obj)[1] < Mloc)) ||
      (c != -1 && (PyArray_NDIM(F_M_obj) != 1 ||
                   PyArray_DIMS(F_M_obj)[0] < Mloc))) {
    PyErr_SetString(PyExc_ValueError,
                    "Invalid F_M shape in calculate_potential_matrix_force_contribution_cf.");
    return NULL;
  }
  npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
  npy_intp req_M = 0;
  for (int W = 0; W < lfc->nW; W++) {
    npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
    if (end_M > req_M)
      req_M = end_M;
  }
  if (PyArray_SIZE(h_cv_obj) < 9 ||
      PyArray_SIZE(n_c_obj) < 3 ||
      PyArray_SIZE(beg_c_obj) < 3 ||
      PyArray_SIZE(pos_Wc_obj) < (npy_intp)3 * lfc->nW ||
      PyArray_SIZE(vt_G_obj) < req_G ||
      PyArray_DIMS(C_occ_obj)[1] < req_M ||
      PyArray_SIZE(spline_obj_M_obj) < req_M) {
    PyErr_SetString(PyExc_ValueError,
                    "Array bounds too small in calculate_potential_matrix_force_contribution_cf.");
    return NULL;
  }
  PyObject** sp_objs = (PyObject**)PyArray_DATA(spline_obj_M_obj);
  for (npy_intp M = 0; M < req_M; M++) {
    if (!sp_objs[M] || !PyObject_TypeCheck(sp_objs[M], &SplineType)) {
      PyErr_SetString(PyExc_TypeError,
                      "spline_obj_M must contain Spline instances.");
      return NULL;
    }
  }

  npy_intp F_stride = (c == -1) ? PyArray_DIMS(F_M_obj)[1] : 0;
  return calculate_potential_matrix_force_contribution_impl(
      lfc,
      (const double*)PyArray_DATA(vt_G_obj),
      nullptr,
      PyArray_DATA(C_occ_obj),
      (const double*)PyArray_DATA(f_occ_obj),
      (int)PyArray_DIMS(C_occ_obj)[0],
      (double*)PyArray_DATA(F_M_obj),
      F_stride,
      (const double*)PyArray_DATA(h_cv_obj),
      (const long*)PyArray_DATA(n_c_obj),
      k, c,
      (const SplineObject**)PyArray_DATA(spline_obj_M_obj),
      LONGP(beg_c_obj),
      (const double (*)[3])PyArray_DATA(pos_Wc_obj),
      Mstart, Mstop,
      PyArray_DIMS(C_occ_obj)[1]);
}

PyObject* calculate_potential_matrix_force_contribution_x(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* vt_G_obj;
  PyObject* rho_pos_py;
  PyObject* rho_neg_py;
  PyArrayObject* F_M_obj;
  PyArrayObject* x_W_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  PyArrayObject* spline_obj_M_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* pos_Wc_obj;
  int Mstart, Mstop;
  PyObject* x_map_obj = Py_None;
  int batch_offset = 0;
  int batch_stride = 1;
  PyObject* row_map_py = Py_None;
  PyObject* col_map_py = Py_None;

  if (!PyArg_ParseTuple(args, "OOOOOOOOOOii|OiiOO",
                        &vt_G_obj, &rho_pos_py, &rho_neg_py, &F_M_obj,
                        &x_W_obj, &h_cv_obj, &n_c_obj,
                        &spline_obj_M_obj, &beg_c_obj, &pos_Wc_obj,
                        &Mstart, &Mstop, &x_map_obj,
                        &batch_offset, &batch_stride,
                        &row_map_py, &col_map_py))
    return NULL;
  if (batch_stride < 1 || batch_offset < 0 || batch_offset >= batch_stride) {
    PyErr_SetString(PyExc_ValueError,
                    "Invalid batch_offset/batch_stride.");
    return NULL;
  }

  const bool is_sparse = (row_map_py != Py_None || col_map_py != Py_None);
  if (is_sparse && (row_map_py == Py_None || col_map_py == Py_None)) {
    PyErr_SetString(PyExc_ValueError,
                    "Both row_map and col_map must be provided for sparse force_contribution_x.");
    return NULL;
  }

  if (!PyArray_Check(vt_G_obj) || !PyArray_ISCARRAY_RO(vt_G_obj) ||
      !PyArray_Check(F_M_obj) || !PyArray_ISCARRAY(F_M_obj) ||
      !PyArray_Check(x_W_obj) || !PyArray_ISCARRAY_RO(x_W_obj) ||
      !PyArray_Check(h_cv_obj) || !PyArray_ISCARRAY_RO(h_cv_obj) ||
      !PyArray_Check(n_c_obj) || !PyArray_ISCARRAY_RO(n_c_obj) ||
      !PyArray_Check(beg_c_obj) || !PyArray_ISCARRAY_RO(beg_c_obj) ||
      !PyArray_Check(spline_obj_M_obj) || !PyArray_ISCARRAY_RO(spline_obj_M_obj) ||
      !PyArray_Check(pos_Wc_obj) || !PyArray_ISCARRAY_RO(pos_Wc_obj)) {
    PyErr_SetString(PyExc_TypeError,
                    "calculate_potential_matrix_force_contribution_x expects contiguous NumPy arrays.");
    return NULL;
  }

  const int* x_map = nullptr;
  int n_x_map = 0;
  if (x_map_obj != Py_None) {
    if (!PyArray_Check(x_map_obj) || !PyArray_ISCARRAY_RO((PyArrayObject*)x_map_obj) ||
        PyArray_TYPE((PyArrayObject*)x_map_obj) != NPY_INT ||
        PyArray_NDIM((PyArrayObject*)x_map_obj) != 1) {
      PyErr_SetString(PyExc_TypeError,
                      "x_map must be a 1D contiguous intc array.");
      return NULL;
    }
    x_map = (const int*)PyArray_DATA((PyArrayObject*)x_map_obj);
    n_x_map = (int)PyArray_SIZE((PyArrayObject*)x_map_obj);
  }

  const int vt_ndim = PyArray_NDIM(vt_G_obj);
  if (PyArray_TYPE(vt_G_obj) != NPY_DOUBLE ||
      PyArray_TYPE(F_M_obj) != NPY_DOUBLE ||
      PyArray_TYPE(x_W_obj) != NPY_INT ||
      PyArray_TYPE(h_cv_obj) != NPY_DOUBLE ||
      PyArray_TYPE(n_c_obj) != NPY_LONG ||
      PyArray_TYPE(beg_c_obj) != NPY_LONG ||
      PyArray_TYPE(pos_Wc_obj) != NPY_DOUBLE ||
      PyArray_TYPE(spline_obj_M_obj) != NPY_OBJECT ||
      (vt_ndim != 3 && vt_ndim != 4) ||
      PyArray_NDIM(F_M_obj) != 2 ||
      PyArray_NDIM(x_W_obj) != 1) {
    PyErr_SetString(PyExc_TypeError,
                    "Invalid array shape/dtype in calculate_potential_matrix_force_contribution_x.");
    return NULL;
  }

  if (Mstart < 0 || Mstop < Mstart) {
    PyErr_SetString(PyExc_ValueError,
                    "Invalid Mstart/Mstop bounds in calculate_potential_matrix_force_contribution_x.");
    return NULL;
  }
  const int ncomp = (vt_ndim == 4) ? (int)PyArray_DIMS(vt_G_obj)[0] : 1;
  const int d_off = (vt_ndim == 4) ? 1 : 0;
  int Mloc = Mstop - Mstart;
  int n_x_out = 0;
  npy_intp nM = 0;

  const double* rho_pos = nullptr;
  const double* rho_neg = nullptr;
  const int* row_map = nullptr;
  const int* col_map = nullptr;
  std::vector<const double*> rpos_sub_ptrs;
  std::vector<const double*> rneg_sub_ptrs;
  std::vector<int> sub_nrows;
  std::vector<int> sub_ncols;
  std::vector<PyObject*> borrowed_refs;
  auto release_refs = [&]() {
    for (PyObject* r : borrowed_refs) Py_DECREF(r);
    borrowed_refs.clear();
  };

  if (!is_sparse) {
    if (!PyArray_Check(rho_pos_py) || !PyArray_ISCARRAY_RO((PyArrayObject*)rho_pos_py) ||
        !PyArray_Check(rho_neg_py) || !PyArray_ISCARRAY_RO((PyArrayObject*)rho_neg_py)) {
      PyErr_SetString(PyExc_TypeError,
                      "Dense calculate_potential_matrix_force_contribution_x expects contiguous NumPy rho arrays.");
      return NULL;
    }
    PyArrayObject* rho_pos_obj = (PyArrayObject*)rho_pos_py;
    PyArrayObject* rho_neg_obj = (PyArrayObject*)rho_neg_py;
    if (PyArray_TYPE(rho_pos_obj) != NPY_DOUBLE ||
        PyArray_TYPE(rho_neg_obj) != NPY_DOUBLE ||
        PyArray_NDIM(rho_pos_obj) != vt_ndim ||
        PyArray_NDIM(rho_neg_obj) != vt_ndim) {
      PyErr_SetString(PyExc_TypeError,
                      "Invalid rho dtype/ndim in calculate_potential_matrix_force_contribution_x.");
      return NULL;
    }
    n_x_out = (int)PyArray_DIMS(rho_pos_obj)[d_off + 0];
    nM = PyArray_DIMS(rho_pos_obj)[d_off + 2];
    if ((vt_ndim == 4 &&
         (PyArray_DIMS(rho_pos_obj)[0] != ncomp ||
          PyArray_DIMS(rho_neg_obj)[0] != ncomp)) ||
        PyArray_DIMS(rho_pos_obj)[d_off + 1] != Mloc ||
        PyArray_DIMS(rho_neg_obj)[d_off + 0] != n_x_out ||
        PyArray_DIMS(rho_neg_obj)[d_off + 1] != Mloc ||
        PyArray_DIMS(rho_neg_obj)[d_off + 2] != nM) {
      PyErr_SetString(PyExc_ValueError,
                      "Invalid rho bounds/shapes in calculate_potential_matrix_force_contribution_x.");
      return NULL;
    }
    rho_pos = (const double*)PyArray_DATA(rho_pos_obj);
    rho_neg = (const double*)PyArray_DATA(rho_neg_obj);
  } else {
    if (!PyArray_Check(row_map_py) || !PyArray_ISCARRAY_RO((PyArrayObject*)row_map_py) ||
        !PyArray_Check(col_map_py) || !PyArray_ISCARRAY_RO((PyArrayObject*)col_map_py) ||
        PyArray_TYPE((PyArrayObject*)row_map_py) != NPY_INT ||
        PyArray_TYPE((PyArrayObject*)col_map_py) != NPY_INT ||
        PyArray_NDIM((PyArrayObject*)row_map_py) != 2 ||
        PyArray_NDIM((PyArrayObject*)col_map_py) != 2 ||
        !PySequence_Check(rho_pos_py) || !PySequence_Check(rho_neg_py)) {
      PyErr_SetString(PyExc_TypeError,
                      "Sparse calculate_potential_matrix_force_contribution_x expects sequences and 2D intc maps.");
      return NULL;
    }
    PyArrayObject* rmap_obj = (PyArrayObject*)row_map_py;
    PyArrayObject* cmap_obj = (PyArrayObject*)col_map_py;
    n_x_out = (int)PyArray_DIMS(rmap_obj)[0];
    nM = PyArray_DIMS(cmap_obj)[1];
    if (PyArray_DIMS(rmap_obj)[1] != Mloc ||
        PyArray_DIMS(cmap_obj)[0] != n_x_out ||
        PySequence_Size(rho_pos_py) != n_x_out ||
        PySequence_Size(rho_neg_py) != n_x_out) {
      PyErr_SetString(PyExc_ValueError,
                      "Mismatched sparse map/sequence dimensions in calculate_potential_matrix_force_contribution_x.");
      return NULL;
    }
    row_map = (const int*)PyArray_DATA(rmap_obj);
    col_map = (const int*)PyArray_DATA(cmap_obj);
    rpos_sub_ptrs.assign(n_x_out, nullptr);
    rneg_sub_ptrs.assign(n_x_out, nullptr);
    sub_nrows.assign(n_x_out, 0);
    sub_ncols.assign(n_x_out, 0);
    const int exp_ndim = (vt_ndim == 4) ? 3 : 2;
    for (int x = 0; x < n_x_out; x++) {
      PyObject* p_item = PySequence_GetItem(rho_pos_py, x);
      if (!p_item) { release_refs(); return NULL; }
      borrowed_refs.push_back(p_item);
      PyObject* n_item = PySequence_GetItem(rho_neg_py, x);
      if (!n_item) { release_refs(); return NULL; }
      borrowed_refs.push_back(n_item);
      if (p_item == Py_None && n_item == Py_None)
        continue;
      if (p_item == Py_None || n_item == Py_None ||
          !PyArray_Check(p_item) || !PyArray_ISCARRAY_RO((PyArrayObject*)p_item) ||
          !PyArray_Check(n_item) || !PyArray_ISCARRAY_RO((PyArrayObject*)n_item) ||
          PyArray_TYPE((PyArrayObject*)p_item) != NPY_DOUBLE ||
          PyArray_TYPE((PyArrayObject*)n_item) != NPY_DOUBLE ||
          PyArray_NDIM((PyArrayObject*)p_item) != exp_ndim ||
          PyArray_NDIM((PyArrayObject*)n_item) != exp_ndim) {
        release_refs();
        PyErr_SetString(PyExc_TypeError,
                        "Sparse rho entries must be matching contiguous float64 arrays or None.");
        return NULL;
      }
      PyArrayObject* pa = (PyArrayObject*)p_item;
      PyArrayObject* na = (PyArrayObject*)n_item;
      if ((vt_ndim == 4 && (PyArray_DIMS(pa)[0] != ncomp || PyArray_DIMS(na)[0] != ncomp)) ||
          PyArray_DIMS(pa)[d_off + 0] != PyArray_DIMS(na)[d_off + 0] ||
          PyArray_DIMS(pa)[d_off + 1] != PyArray_DIMS(na)[d_off + 1]) {
        release_refs();
        PyErr_SetString(PyExc_ValueError,
                        "Sparse rho_pos/rho_neg shape mismatch.");
        return NULL;
      }
      int nr = (int)PyArray_DIMS(pa)[d_off + 0];
      int nc = (int)PyArray_DIMS(pa)[d_off + 1];
      if (x == 0 && (nr != Mloc || nc != nM)) {
        release_refs();
        PyErr_SetString(PyExc_ValueError,
                        "Sparse x=0 block must have shape (Mloc, nM).");
        return NULL;
      }
      if (nr > 0 && nc > 0) {
        rpos_sub_ptrs[x] = (const double*)PyArray_DATA(pa);
        rneg_sub_ptrs[x] = (const double*)PyArray_DATA(na);
        sub_nrows[x] = nr;
        sub_ncols[x] = nc;
      }
    }
  }

  if (PyArray_DIMS(F_M_obj)[0] < 3 ||
      PyArray_DIMS(F_M_obj)[1] < Mloc ||
      PyArray_SIZE(x_W_obj) < lfc->nW) {
    release_refs();
    PyErr_SetString(PyExc_ValueError,
                    "Invalid bounds/shapes in calculate_potential_matrix_force_contribution_x.");
    return NULL;
  }

  if (ncomp <= 0 || Mloc <= 0 || nM <= 0 || n_x_out <= 0) {
    release_refs();
    Py_RETURN_NONE;
  }

  npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
  npy_intp req_M = 0;
  for (int W = 0; W < lfc->nW; W++) {
    npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
    if (end_M > req_M)
      req_M = end_M;
  }
  const long* n_c_chk = (const long*)PyArray_DATA(n_c_obj);
  if (PyArray_SIZE(h_cv_obj) < 9 ||
      PyArray_SIZE(n_c_obj) < 3 ||
      PyArray_SIZE(beg_c_obj) < 3 ||
      PyArray_SIZE(pos_Wc_obj) < (npy_intp)3 * lfc->nW ||
      nM < req_M ||
      PyArray_SIZE(spline_obj_M_obj) < req_M) {
    release_refs();
    PyErr_SetString(PyExc_ValueError,
                    "Array bounds too small in calculate_potential_matrix_force_contribution_x.");
    return NULL;
  }
  if (n_c_chk[0] <= 0 || n_c_chk[1] <= 0 || n_c_chk[2] <= 0) {
    release_refs();
    PyErr_SetString(PyExc_ValueError,
                    "Grid extents n_c must be positive in calculate_potential_matrix_force_contribution_x.");
    return NULL;
  }
  npy_intp ngrid_tot =
      (npy_intp)n_c_chk[0] * (npy_intp)n_c_chk[1] * (npy_intp)n_c_chk[2];
  if (ngrid_tot < req_G || PyArray_SIZE(vt_G_obj) < (npy_intp)ncomp * ngrid_tot) {
    release_refs();
    PyErr_SetString(PyExc_ValueError,
                    "vt_G size smaller than grid extent product in calculate_potential_matrix_force_contribution_x.");
    return NULL;
  }
  PyObject** sp_objs = (PyObject**)PyArray_DATA(spline_obj_M_obj);
  for (npy_intp M = 0; M < req_M; M++) {
    if (!sp_objs[M] || !PyObject_TypeCheck(sp_objs[M], &SplineType)) {
      release_refs();
      PyErr_SetString(PyExc_TypeError,
                      "spline_obj_M must contain Spline instances.");
      return NULL;
    }
  }

  const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);
  double* F_M = (double*)PyArray_DATA(F_M_obj);
  npy_intp F_stride = PyArray_DIMS(F_M_obj)[1];
  double* F0 = F_M;
  double* F1 = F_M + F_stride;
  double* F2 = F_M + 2 * F_stride;
  const int* x_W = (const int*)PyArray_DATA(x_W_obj);
  const double* h_cv = (const double*)PyArray_DATA(h_cv_obj);
  const long* n_c = (const long*)PyArray_DATA(n_c_obj);
  const SplineObject** spline_obj_M =
      (const SplineObject**)PyArray_DATA(spline_obj_M_obj);
  const long* beg_c = LONGP(beg_c_obj);
  const double (*pos_Wc)[3] = (const double (*)[3])PyArray_DATA(pos_Wc_obj);
  double dv = lfc->dv;
  const int nW = lfc->nW;
  const LFVolume* vol_W = lfc->volume_W;

#ifndef GPAW_WITHOUT_BLAS
  const int B_G = 64;
  const int MAX_NW = (nM > 512) ? 512 : 720;
  size_t xstride = (size_t)Mloc * nM;
  int max_threads = 1;
#ifdef _OPENMP
  max_threads = omp_get_max_threads();
#endif

  std::vector<uint8_t> has_row_W(nW, 0);
  for (int W = 0; W < nW; W++) {
    int M = vol_W[W].M;
    int nm = vol_W[W].nm;
    has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
  }

  const LFCPanelPlan& plan = get_or_build_panel_plan(
      lfc, B_G, MAX_NW, has_row_W.data(), Mstart, Mstop, x_W);
  const std::vector<LFCPanelBatch>& batches = plan.batches;
  const bool panels_cached = plan.panels_cached;

  const double* dA_ptr = nullptr;
  const size_t* dA_off_ptr = nullptr;
  bool allow_build_dA = (lfc->plan_cache && lfc->plan_cache->force_seen);
  bool have_dA = get_or_build_dA_cache(
      lfc, spline_obj_M, pos_Wc, h_cv, n_c, beg_c, (int)req_M,
      allow_build_dA, dA_ptr, dA_off_ptr);
  const ptrdiff_t nc12 = (ptrdiff_t)n_c[2] * n_c[1];

  const size_t vt_cstride = (size_t)ngrid_tot;
  const size_t rho_cstride = (size_t)n_x_out * xstride;

  struct ForceXWS {
    std::vector<double> A_batch, W_batch, W_eff, R_sub;
    std::vector<int> grp_head, grp_next, grp_W, grp_items;
  };

  auto process_force_x_batch = [&](
      const LFCPanelBatch& pb, ForceXWS& ws,
      double* dst_F0, double* dst_F1, double* dst_F2) {
    if (pb.NW1 <= 0 || pb.NW <= 0)
      return;

    int K = pb.batch_G;
    int NW = pb.NW;
    int NW1 = pb.NW1;
    const double* A_ptr = nullptr;

    if (panels_cached) {
      A_ptr = pb.A_batch.data();
    } else {
      ws.A_batch.assign((size_t)K * NW, 0.0);
      for (const auto& sm : pb.seg_meta) {
        for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
          const LFCItemCopyMeta& im = pb.item_meta[idx];
          for (int g = 0; g < sm.nG; g++) {
            std::memcpy(ws.A_batch.data() + (size_t)(sm.g_cur + g) * NW + im.c2,
                        im.A_gm + (size_t)g * im.nm,
                        (size_t)im.nm * sizeof(double));
          }
        }
      }
      A_ptr = ws.A_batch.data();
    }

    const int n_xg = (int)pb.x_groups.size();
    const bool have_pairs = !pb.pair_g_beg.empty();
    double one = 1.0;

    auto compute_W_for_comp = [&](int comp) {
      ws.W_batch.assign((size_t)K * NW1, 0.0);
      const double* rpos_c = is_sparse ? nullptr : (rho_pos + (size_t)comp * rho_cstride);
      const double* rneg_c = is_sparse ? nullptr : (rho_neg + (size_t)comp * rho_cstride);
      for (int gx1 = 0; gx1 < n_xg; gx1++) {
        const LFCXGroup& g1 = pb.x_groups[gx1];
        if (g1.r_len <= 0)
          continue;
        int r_len = g1.r_len;
        for (int gx2 = 0; gx2 < n_xg; gx2++) {
          int g_beg = 0;
          int g_end = K;
          if (have_pairs) {
            int p = gx1 * n_xg + gx2;
            g_beg = pb.pair_g_beg[p];
            g_end = pb.pair_g_end[p];
            if (g_beg >= g_end)
              continue;
          }
          const LFCXGroup& g2 = pb.x_groups[gx2];
          int c_len = g2.c_len;
          ptrdiff_t d = (ptrdiff_t)g2.x_val - (ptrdiff_t)g1.x_val;
          ptrdiff_t x_raw = (d >= 0) ? d : -d;
          ptrdiff_t x_pt = x_raw;
          if (x_map != nullptr) {
            if (x_raw >= n_x_map)
              continue;
            x_pt = x_map[x_raw];
          }
          if (x_pt < 0 || x_pt >= n_x_out)
            continue;
          int x = (int)x_pt;

          if (!is_sparse || x == 0) {
            const double* R_x = nullptr;
            if (!is_sparse) {
              R_x = ((d >= 0) ? rpos_c : rneg_c) + (size_t)x * xstride;
            } else {
              const double* base = (d >= 0) ? rpos_sub_ptrs[0] : rneg_sub_ptrs[0];
              if (!base)
                continue;
              R_x = base + (size_t)comp * xstride;
            }
            ws.R_sub.resize((size_t)r_len * c_len);
            for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
              const LFCMRun& r1 = pb.row_runs[rr];
              int r_sub_off = r1.panel_off - g1.r_off;
              const double* R_row0 = R_x + (ptrdiff_t)(r1.M_beg - Mstart) * nM;
              for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                const LFCMRun& c2 = pb.col_runs[cr];
                int c_sub_off = c2.panel_off - g2.c_off;
                const double* src_mm = R_row0 + c2.M_beg;
                double* dst_mm = ws.R_sub.data() + (size_t)r_sub_off * c_len + c_sub_off;
                for (int m1 = 0; m1 < r1.len; m1++) {
                  std::memcpy(dst_mm + (size_t)m1 * c_len,
                              src_mm + (ptrdiff_t)m1 * nM,
                              (size_t)c2.len * sizeof(double));
                }
              }
            }
          } else {
            const double* base = (d >= 0) ? rpos_sub_ptrs[x] : rneg_sub_ptrs[x];
            if (!base)
              continue;
            const int sub_nr = sub_nrows[x];
            const int sub_nc = sub_ncols[x];
            const double* R_x = base + (size_t)comp * (size_t)sub_nr * sub_nc;
            const int* rmap = row_map + (size_t)x * Mloc;
            const int* cmap = col_map + (size_t)x * nM;
            ws.R_sub.assign((size_t)r_len * c_len, 0.0);
            for (int rr = g1.rrun_beg; rr < g1.rrun_end; rr++) {
              const LFCMRun& r1 = pb.row_runs[rr];
              int r_sub_off = r1.panel_off - g1.r_off;
              int r_loc0 = r1.M_beg - Mstart;
              for (int cr = g2.crun_beg; cr < g2.crun_end; cr++) {
                const LFCMRun& c2 = pb.col_runs[cr];
                int c_sub_off = c2.panel_off - g2.c_off;
                const int* cm2 = cmap + c2.M_beg;
                double* dst_mm = ws.R_sub.data() + (size_t)r_sub_off * c_len + c_sub_off;
                for (int m1 = 0; m1 < r1.len; m1++) {
                  int rm = rmap[r_loc0 + m1];
                  if ((unsigned)rm >= (unsigned)sub_nr)
                    continue;
                  const double* src_row = R_x + (size_t)rm * sub_nc;
                  double* dst_row = dst_mm + (size_t)m1 * c_len;
                  for (int m2 = 0; m2 < c2.len; m2++) {
                    int cm = cm2[m2];
                    if ((unsigned)cm < (unsigned)sub_nc)
                      dst_row[m2] = src_row[cm];
                  }
                }
              }
            }
          }

          int K_sub = g_end - g_beg;
          if ((ptrdiff_t)K_sub * r_len * c_len >= 512) {
            dgemm_("T", "N", &r_len, &K_sub, &c_len, &one,
                   ws.R_sub.data(), &c_len,
                   A_ptr + (size_t)g_beg * NW + g2.c_off, &NW,
                   &one, ws.W_batch.data() + (size_t)g_beg * NW1 + g1.r_off, &NW1);
          } else {
            for (int g = g_beg; g < g_end; g++) {
              const double* a_g = A_ptr + (size_t)g * NW + g2.c_off;
              double* w_g = ws.W_batch.data() + (size_t)g * NW1 + g1.r_off;
              for (int r = 0; r < r_len; r++) {
                const double* r_row = ws.R_sub.data() + (size_t)r * c_len;
                double sum = 0.0;
                for (int c2 = 0; c2 < c_len; c2++)
                  sum += r_row[c2] * a_g[c2];
                w_g[r] += sum;
              }
            }
          }
        }
      }
    };

    const double* W_use = nullptr;
    if (ncomp == 1) {
      compute_W_for_comp(0);
      W_use = ws.W_batch.data();
    } else {
      ws.W_eff.assign((size_t)K * NW1, 0.0);
      for (int comp = 0; comp < ncomp; comp++) {
        compute_W_for_comp(comp);
        const double* vt_c = vt_G + (size_t)comp * vt_cstride;
        for (const auto& sm : pb.seg_meta) {
          for (int g = 0; g < sm.nG; g++) {
            double vtdv = vt_c[sm.Ga + g] * dv;
            const double* src = ws.W_batch.data() + (size_t)(sm.g_cur + g) * NW1;
            double* dst = ws.W_eff.data() + (size_t)(sm.g_cur + g) * NW1;
            for (int r = 0; r < NW1; r++)
              dst[r] += vtdv * src[r];
          }
        }
      }
      W_use = ws.W_eff.data();
    }

    for (const auto& sm : pb.seg_meta) {
      if (have_dA) {
        for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
          const LFCItemCopyMeta& im = pb.item_meta[idx];
          if (im.r1 < 0 || im.nm1p <= 0)
            continue;
          int W = im.W;
          const LFVolume* v1 = &vol_W[W];
          int M1p = v1->M + im.m1s;
          int moff = M1p - Mstart;
          size_t ngm = (size_t)lfc->ngm_W[W];
          size_t gm_off = (size_t)(im.A_gm - v1->A_gm) + (size_t)im.m1s;
          const double* dAx_base = dA_ptr + dA_off_ptr[W] + gm_off;
          const double* dAy_base = dAx_base + ngm;
          const double* dAz_base = dAy_base + ngm;
          double f0_loc[32], f1_loc[32], f2_loc[32];
          std::vector<double> f_heap;
          double *f0 = f0_loc, *f1 = f1_loc, *f2 = f2_loc;
          if (im.nm1p > 32) {
            f_heap.assign(3 * (size_t)im.nm1p, 0.0);
            f0 = f_heap.data();
            f1 = f0 + im.nm1p;
            f2 = f1 + im.nm1p;
          } else {
            for (int m1 = 0; m1 < im.nm1p; m1++) {
              f0[m1] = 0.0;
              f1[m1] = 0.0;
              f2[m1] = 0.0;
            }
          }
          for (int g = 0; g < sm.nG; g++) {
            double vtdv = (ncomp == 1) ? (vt_G[sm.Ga + g] * dv) : 1.0;
            const double* W_g = W_use + (size_t)(sm.g_cur + g) * NW1 + im.r1;
            const double* dAx = dAx_base + (size_t)g * im.nm;
            const double* dAy = dAy_base + (size_t)g * im.nm;
            const double* dAz = dAz_base + (size_t)g * im.nm;
            for (int m1 = 0; m1 < im.nm1p; m1++) {
              double wv = vtdv * W_g[m1];
              f0[m1] += wv * dAx[m1];
              f1[m1] += wv * dAy[m1];
              f2[m1] += wv * dAz[m1];
            }
          }
          for (int m1 = 0; m1 < im.nm1p; m1++) {
            dst_F0[moff + m1] += f0[m1];
            dst_F1[moff + m1] += f1[m1];
            dst_F2[moff + m1] += f2[m1];
          }
        }
        continue;
      }

      int iza = sm.Ga % n_c[2] + beg_c[2];
      int iy = (sm.Ga / n_c[2]) % n_c[1] + beg_c[1];
      int ix = (int)(sm.Ga / nc12) + beg_c[0];
      double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
      double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
      double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;

      ws.grp_head.clear();
      ws.grp_next.clear();
      ws.grp_W.clear();
      ws.grp_items.clear();
      for (int idx = sm.item_beg; idx < sm.item_end; idx++) {
        const LFCItemCopyMeta& im = pb.item_meta[idx];
        if (im.r1 < 0 || im.nm1p <= 0)
          continue;
        const double* p = pos_Wc[im.W];
        int pg = -1;
        for (size_t q = 0; q < ws.grp_W.size(); q++) {
          const double* pq = pos_Wc[ws.grp_W[q]];
          if (pq[0] == p[0] && pq[1] == p[1] && pq[2] == p[2]) {
            pg = (int)q;
            break;
          }
        }
        int gidx = (int)ws.grp_items.size();
        if (pg < 0) {
          pg = (int)ws.grp_W.size();
          ws.grp_W.push_back(im.W);
          ws.grp_head.push_back(gidx);
          ws.grp_next.push_back(-1);
        } else {
          ws.grp_next.push_back(ws.grp_head[pg]);
          ws.grp_head[pg] = gidx;
        }
        ws.grp_items.push_back(idx);
      }

      for (size_t pg = 0; pg < ws.grp_head.size(); pg++) {
        const double* pos_c = pos_Wc[ws.grp_W[pg]];
        double x = xG0 - pos_c[0];
        double y = yG0 - pos_c[1];
        double z = zG0 - pos_c[2];
        for (int g = 0; g < sm.nG; g++) {
          double vtdv = (ncomp == 1) ? (vt_G[sm.Ga + g] * dv) : 1.0;
          double r2 = x * x + y * y + z * z;
          double r = sqrt(r2);
          uint8_t l_done[5] = {0, 0, 0, 0, 0};
          double dYx[5][9], dYy[5][9], dYz[5][9], rlY[5][9];
          const double* W_g = W_use + (size_t)(sm.g_cur + g) * NW1;
          for (int gidx = ws.grp_head[pg]; gidx >= 0; gidx = ws.grp_next[gidx]) {
            const LFCItemCopyMeta& im = pb.item_meta[ws.grp_items[gidx]];
            const LFVolume* v1 = &vol_W[im.W];
            int M1 = v1->M;
            int nm1 = im.nm;
            int l = (nm1 - 1) / 2;
            const bmgsspline* spline =
                (const bmgsspline*)(&(spline_obj_M[M1]->spline));
            double f, dfdr;
            bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
            double dfdr_over_r = (r > 1e-15) ? (dfdr / r) : 0.0;
            int moff = (M1 + im.m1s) - Mstart;
            if (l == 0) {
              double wdf = vtdv * W_g[im.r1] * dfdr_over_r * 0.28209479177387814;
              dst_F0[moff] += wdf * x;
              dst_F1[moff] += wdf * y;
              dst_F2[moff] += wdf * z;
            } else if (l <= 4) {
              if (!l_done[l]) {
                spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dYx[l]);
                spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dYy[l]);
                spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dYz[l]);
                spherical_harmonics(l, 1.0, x, y, z, r2, rlY[l]);
                l_done[l] = 1;
              }
              for (int m1 = 0; m1 < im.nm1p; m1++) {
                int mi = m1 + im.m1s;
                double wv = vtdv * W_g[im.r1 + m1];
                double rls = dfdr_over_r * rlY[l][mi];
                dst_F0[moff + m1] += wv * (f * dYx[l][mi] + rls * x);
                dst_F1[moff + m1] += wv * (f * dYy[l][mi] + rls * y);
                dst_F2[moff + m1] += wv * (f * dYz[l][mi] + rls * z);
              }
            } else {
              std::vector<double> dx(nm1), dy(nm1), dz(nm1), rly(nm1);
              spherical_harmonics_derivative_x(l, 1.0, x, y, z, r2, dx.data());
              spherical_harmonics_derivative_y(l, 1.0, x, y, z, r2, dy.data());
              spherical_harmonics_derivative_z(l, 1.0, x, y, z, r2, dz.data());
              spherical_harmonics(l, 1.0, x, y, z, r2, rly.data());
              for (int m1 = 0; m1 < im.nm1p; m1++) {
                int mi = m1 + im.m1s;
                double wv = vtdv * W_g[im.r1 + m1];
                double rls = dfdr_over_r * rly[mi];
                dst_F0[moff + m1] += wv * (f * dx[mi] + rls * x);
                dst_F1[moff + m1] += wv * (f * dy[mi] + rls * y);
                dst_F2[moff + m1] += wv * (f * dz[mi] + rls * z);
              }
            }
          }
          x += h_cv[6];
          y += h_cv[7];
          z += h_cv[8];
        }
      }
    }
  };

  int nb = (int)batches.size();
  int n_work = (batch_offset < nb)
      ? ((nb - 1 - batch_offset) / batch_stride + 1)
      : 0;
  if (n_work > 0) {
    if (max_threads <= 1 || lfc->nB < 16 || n_work <= 1) {
      ForceXWS ws;
      for (int bi = 0; bi < n_work; bi++) {
        int b = batch_offset + bi * batch_stride;
        process_force_x_batch(batches[b], ws, F0, F1, F2);
      }
    } else {
      #pragma omp parallel
      {
        ForceXWS ws;
        std::vector<double> F_loc(3 * (size_t)Mloc, 0.0);
        double* l0 = F_loc.data();
        double* l1 = l0 + Mloc;
        double* l2 = l1 + Mloc;
        #pragma omp for schedule(dynamic, 1)
        for (int bi = 0; bi < n_work; bi++) {
          int b = batch_offset + bi * batch_stride;
          process_force_x_batch(batches[b], ws, l0, l1, l2);
        }
        #pragma omp critical
        {
          for (int m = 0; m < Mloc; m++) {
            F0[m] += l0[m];
            F1[m] += l1[m];
            F2[m] += l2[m];
          }
        }
      }
    }
  }
#else
  if (batch_offset != 0) {
    release_refs();
    Py_RETURN_NONE;
  }
  size_t xstride = (size_t)Mloc * nM;
  const size_t vt_cstride = (size_t)ngrid_tot;
  const size_t rho_cstride = (size_t)n_x_out * xstride;
  for (int comp = 0; comp < ncomp; comp++) {
    const double* vt_c = vt_G + (size_t)comp * vt_cstride;
    const double* rpos_c = is_sparse ? nullptr : (rho_pos + (size_t)comp * rho_cstride);
    const double* rneg_c = is_sparse ? nullptr : (rho_neg + (size_t)comp * rho_cstride);
    GRID_LOOP_START(lfc, -1, 0) {
      int iza = Ga % n_c[2] + beg_c[2];
      int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
      int ix = (int)(Ga / ((ptrdiff_t)n_c[2] * n_c[1])) + beg_c[0];
      double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
      double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
      double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
      for (int i1 = 0; i1 < ni; i1++) {
        LFVolume* v1 = volume_i[i1];
        int M1 = v1->M;
        int nm1 = v1->nm;
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm1, Mstop) - M1p;
        if (nm1p <= 0)
          continue;
        int x1 = x_W[v1->W];
        std::vector<double> W_g(nG * nm1p, 0.0);
        for (int i2 = 0; i2 < ni; i2++) {
          LFVolume* v2 = volume_i[i2];
          ptrdiff_t d = (ptrdiff_t)x_W[v2->W] - (ptrdiff_t)x1;
          ptrdiff_t x_raw = (d >= 0) ? d : -d;
          ptrdiff_t x_pt = x_raw;
          if (x_map != nullptr) {
            if (x_raw >= n_x_map)
              continue;
            x_pt = x_map[x_raw];
          }
          if (x_pt < 0 || x_pt >= n_x_out)
            continue;
          int x = (int)x_pt;
          int M2 = v2->M;
          int nm2 = v2->nm;
          const double* A2_gm = v2->A_gm;
          if (!is_sparse || x == 0) {
            const double* R_x = nullptr;
            if (!is_sparse) {
              R_x = ((d >= 0) ? rpos_c : rneg_c) + (size_t)x * xstride;
            } else {
              const double* base = (d >= 0) ? rpos_sub_ptrs[0] : rneg_sub_ptrs[0];
              if (!base)
                continue;
              R_x = base + (size_t)comp * xstride;
            }
            const double* R_mm = R_x + (ptrdiff_t)(M1p - Mstart) * nM + M2;
            for (int g = 0; g < nG; g++) {
              for (int m1 = 0; m1 < nm1p; m1++) {
                double s = 0.0;
                for (int m2 = 0; m2 < nm2; m2++)
                  s += R_mm[(ptrdiff_t)m1 * nM + m2] * A2_gm[(size_t)g * nm2 + m2];
                W_g[(size_t)g * nm1p + m1] += s;
              }
            }
          } else {
            const double* base = (d >= 0) ? rpos_sub_ptrs[x] : rneg_sub_ptrs[x];
            if (!base)
              continue;
            const int sub_nr = sub_nrows[x];
            const int sub_nc = sub_ncols[x];
            const double* R_x = base + (size_t)comp * (size_t)sub_nr * sub_nc;
            const int* rmap = row_map + (size_t)x * Mloc + (M1p - Mstart);
            const int* cmap = col_map + (size_t)x * nM + M2;
            for (int g = 0; g < nG; g++) {
              for (int m1 = 0; m1 < nm1p; m1++) {
                int rm = rmap[m1];
                if ((unsigned)rm >= (unsigned)sub_nr)
                  continue;
                const double* src_row = R_x + (size_t)rm * sub_nc;
                double s = 0.0;
                for (int m2 = 0; m2 < nm2; m2++) {
                  int cm = cmap[m2];
                  if ((unsigned)cm < (unsigned)sub_nc)
                    s += src_row[cm] * A2_gm[(size_t)g * nm2 + m2];
                }
                W_g[(size_t)g * nm1p + m1] += s;
              }
            }
          }
        }
        force_eval_fused_v1<false>(
            v1, spline_obj_M, pos_Wc, h_cv, vt_c, dv,
            Ga, nG, xG0, yG0, zG0,
            Mstart, Mstop, 0, nm1p, W_g.data(), 1.0,
            F0, F1, F2);
      }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
  }
#endif
  release_refs();
  Py_RETURN_NONE;
}




PyObject* derivative(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* a_xG_obj;
  PyArrayObject* c_xMv_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  PyObject* spline_M_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* pos_Wc_obj;
  int q;

  if (!PyArg_ParseTuple(args, "OOOOOOOi", &a_xG_obj, &c_xMv_obj,
                        &h_cv_obj, &n_c_obj,
                        &spline_M_obj, &beg_c_obj,
                        &pos_Wc_obj, &q))
    return NULL;

  if (!PyArray_Check(a_xG_obj) || !PyArray_Check(c_xMv_obj) ||
      !PyArray_Check(h_cv_obj) || !PyArray_Check(n_c_obj) ||
      !PyArray_Check(beg_c_obj) || !PyArray_Check(pos_Wc_obj)) {
    PyErr_SetString(PyExc_TypeError, "derivative expects NumPy arrays.");
    return NULL;
  }
  if (!PyArray_ISCARRAY_RO(a_xG_obj) || !PyArray_ISCARRAY(c_xMv_obj) ||
      !PyArray_ISCARRAY_RO(h_cv_obj) || PyArray_TYPE(h_cv_obj) != NPY_DOUBLE ||
      !PyArray_ISCARRAY_RO(n_c_obj) || PyArray_TYPE(n_c_obj) != NPY_LONG ||
      !PyArray_ISCARRAY_RO(beg_c_obj) || PyArray_TYPE(beg_c_obj) != NPY_LONG ||
      !PyArray_ISCARRAY_RO(pos_Wc_obj) || PyArray_TYPE(pos_Wc_obj) != NPY_DOUBLE) {
    PyErr_SetString(PyExc_TypeError,
                    "derivative expects contiguous arrays with matching dtypes.");
    return NULL;
  }

  int nd = PyArray_NDIM(a_xG_obj);
  int nd_c = PyArray_NDIM(c_xMv_obj);
  if (nd < 3 || nd_c < 2 || PyArray_DIMS(c_xMv_obj)[nd_c - 1] != 3 ||
      PyArray_SIZE(h_cv_obj) != 9 || PyArray_SIZE(n_c_obj) != 3 ||
      PyArray_SIZE(beg_c_obj) != 3 ||
      PyArray_NDIM(pos_Wc_obj) != 2 || PyArray_DIMS(pos_Wc_obj)[1] != 3 ||
      PyArray_DIMS(pos_Wc_obj)[0] < lfc->nW) {
    PyErr_SetString(PyExc_ValueError, "Unexpected array shape in derivative.");
    return NULL;
  }
  npy_intp* dims = PyArray_DIMS(a_xG_obj);
  npy_intp nx = PyArray_MultiplyList(dims, nd - 3);
  npy_intp nx_c = PyArray_MultiplyList(PyArray_DIMS(c_xMv_obj), nd_c - 2);
  npy_intp nG = PyArray_MultiplyList(dims + nd - 3, 3);
  npy_intp nM = PyArray_DIMS(c_xMv_obj)[nd_c - 2];
  const bool bloch = lfc->bloch_boundary_conditions;
  const int expected_type = bloch ? NPY_CDOUBLE : NPY_DOUBLE;
  if (PyArray_TYPE(a_xG_obj) != expected_type ||
      PyArray_TYPE(c_xMv_obj) != expected_type) {
    PyErr_SetString(
        PyExc_TypeError,
        "derivative requires float64 (Gamma) or complex128 (k) arrays.");
    return NULL;
  }
  if (nx != nx_c) {
    PyErr_SetString(PyExc_ValueError, "Batch size mismatch in derivative.");
    return NULL;
  }
  if (bloch && (q < 0 || q >= lfc->nk)) {
    PyErr_SetString(PyExc_IndexError, "k-point index q out of range in derivative.");
    return NULL;
  }
  if (nx == 0 || nG == 0 || nM == 0)
    Py_RETURN_NONE;
  {
    npy_intp req_G = (lfc->nB > 0) ? (npy_intp)lfc->G_B[lfc->nB - 1] : 0;
    npy_intp req_M = 0;
    for (int W = 0; W < lfc->nW; W++) {
      npy_intp end_M = (npy_intp)lfc->volume_W[W].M + lfc->volume_W[W].nm;
      if (end_M > req_M)
        req_M = end_M;
    }
    if (nG < req_G || nM < req_M) {
      PyErr_SetString(PyExc_ValueError,
                      "Array bounds too small for LFC volumes in derivative.");
      return NULL;
    }
  }
  if (!PyList_Check(spline_M_obj) || PyList_GET_SIZE(spline_M_obj) < nM) {
    PyErr_SetString(PyExc_TypeError,
                    "derivative expects spline_M to be a list of length >= nM.");
    return NULL;
  }

  const double* h_cv = (const double*)PyArray_DATA(h_cv_obj);
  const long* n_c = (const long*)PyArray_DATA(n_c_obj);
  const double (*pos_Wc)[3] = (const double (*)[3])PyArray_DATA(pos_Wc_obj);
  long* beg_c = LONGP(beg_c_obj);

  // Pre-extract spline pointers on the main thread (CPython calls not OMP-safe)
  std::vector<const bmgsspline*> splines_M((size_t)nM);
  for (npy_intp M = 0; M < nM; M++) {
    PyObject* item = PyList_GET_ITEM(spline_M_obj, (Py_ssize_t)M);
    if (!PyObject_TypeCheck(item, &SplineType)) {
      PyErr_SetString(PyExc_TypeError,
                      "derivative expects Spline instances in spline_M.");
      return NULL;
    }
    splines_M[(size_t)M] =
        (const bmgsspline*)&((const SplineObject*)item)->spline;
  }

#ifndef GPAW_WITHOUT_BLAS
  if (nx >= 2 && nM <= INT32_MAX &&
      PyArray_ISCARRAY_RO(a_xG_obj) && PyArray_ISCARRAY(c_xMv_obj)) {
    const int B_G = 64;
    const int MAX_NW = 256;
    const npy_intp BX = 64;
    const LFVolume* vol_W = lfc->volume_W;
    const double dv = lfc->dv;
    int nM_i = (int)nM;
    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif

    const LFCBatchPlan& plan = get_or_build_batch_plan(
        lfc, B_G, MAX_NW, nullptr, 0, 0);
    const std::vector<LFCSegRef>& segs = plan.segs;
    const std::vector<LFCSegItem>& items = plan.items;
    const std::vector<LFCBatchDesc>& batches = plan.batches;
    const double_complex* phase_W = bloch ? (lfc->phase_kW + q * lfc->nW) : nullptr;

    auto process_deriv_batch = [&](const LFCBatchDesc& batch, LFCThreadWS& ws,
                                   LFCLock* row_locks, int nlocks) {
      int Nu = 0, Nu1 = 0;
      fold_batch_items(batch, segs.data(), items.data(), vol_W,
                       nM_i, 0, nM_i, ws, Nu, Nu1);
      if (Nu <= 0)
        return;
      int nu = (int)ws.uniq_M.size();
      int K = batch.batch_G;
      int ThreeNu = 3 * Nu;
      int base_item = (batch.seg_beg < batch.seg_end) ? segs[batch.seg_beg].item_off : 0;
      const ptrdiff_t nc12 = (ptrdiff_t)n_c[2] * n_c[1];

      int max_nm = 1;
      for (int u = 0; u < nu; u++)
        max_nm = std::max(max_nm, ws.uniq_nm[u]);
      std::vector<double> sh_buf((size_t)4 * max_nm);
      double* fdYx_m = sh_buf.data();
      double* fdYy_m = fdYx_m + max_nm;
      double* fdYz_m = fdYy_m + max_nm;
      double* rly_m = fdYz_m + max_nm;

      if (!bloch) {
        ws.A_fold.assign((size_t)K * ThreeNu, 0.0);
        int g_cur = 0;
        for (int s = batch.seg_beg; s < batch.seg_end; s++) {
          const LFCSegRef& seg = segs[s];
          int i2 = seg.Ga % n_c[2] + beg_c[2];
          int i1 = (seg.Ga / n_c[2]) % n_c[1] + beg_c[1];
          int i0 = (int)(seg.Ga / nc12) + beg_c[0];
          double xG = h_cv[0] * i0 + h_cv[3] * i1 + h_cv[6] * i2;
          double yG = h_cv[1] * i0 + h_cv[4] * i1 + h_cv[7] * i2;
          double zG = h_cv[2] * i0 + h_cv[5] * i1 + h_cv[8] * i2;
          for (int g = 0; g < seg.nG; g++) {
            double* D_row = ws.A_fold.data() + (size_t)(g_cur + g) * ThreeNu;
            for (int it_k = 0; it_k < seg.ni; it_k++) {
              int it_idx = seg.item_off + it_k;
              int W = items[it_idx].W;
              int u = ws.item_u[it_idx - base_item];
              int col = ws.uniq_col[u];
              int M = vol_W[W].M;
              int nm = vol_W[W].nm;
              int l = (nm - 1) / 2;
              double x = xG - pos_Wc[W][0];
              double y = yG - pos_Wc[W][1];
              double z = zG - pos_Wc[W][2];
              double r2 = x * x + y * y + z * z;
              double r = sqrt(r2);
              double f = 0.0, dfdr = 0.0;
              bmgs_get_value_and_derivative(splines_M[M], r, &f, &dfdr);
              spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYx_m);
              spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYy_m);
              spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYz_m);
              double* d_mv = D_row + 3 * col;
              if (r > 1e-15) {
                spherical_harmonics(l, dfdr / r, x, y, z, r2, rly_m);
                for (int m = 0; m < nm; m++) {
                  double rl = rly_m[m];
                  d_mv[3 * m] += dv * (fdYx_m[m] + rl * x);
                  d_mv[3 * m + 1] += dv * (fdYy_m[m] + rl * y);
                  d_mv[3 * m + 2] += dv * (fdYz_m[m] + rl * z);
                }
              } else {
                for (int m = 0; m < nm; m++) {
                  d_mv[3 * m] += dv * fdYx_m[m];
                  d_mv[3 * m + 1] += dv * fdYy_m[m];
                  d_mv[3 * m + 2] += dv * fdYz_m[m];
                }
              }
            }
            xG += h_cv[6];
            yG += h_cv[7];
            zG += h_cv[8];
          }
          g_cur += seg.nG;
        }

        const double* a_xG = (const double*)PyArray_DATA(a_xG_obj);
        double* c_xMv = (double*)PyArray_DATA(c_xMv_obj);
        double one = 1.0, zero = 0.0;
        for (npy_intp x0 = 0; x0 < nx; x0 += BX) {
          int bx = (int)std::min(BX, nx - x0);
          ws.W_buf.resize((size_t)bx * K);
          ws.R_sub.resize((size_t)bx * ThreeNu);
          for (int b = 0; b < bx; b++) {
            const double* a_row = a_xG + (ptrdiff_t)(x0 + b) * nG;
            double* dst = ws.W_buf.data() + (size_t)b * K;
            int gc = 0;
            for (int s = batch.seg_beg; s < batch.seg_end; s++) {
              const LFCSegRef& seg = segs[s];
              std::memcpy(dst + gc, a_row + seg.Ga,
                          (size_t)seg.nG * sizeof(double));
              gc += seg.nG;
            }
          }
          dgemm_("N", "N", &ThreeNu, &bx, &K, &one,
                 ws.A_fold.data(), &ThreeNu,
                 ws.W_buf.data(), &K,
                 &zero, ws.R_sub.data(), &ThreeNu);
          for (int u = 0; u < nu; u++) {
            int M = ws.uniq_M[u];
            int nm = ws.uniq_nm[u];
            int col3 = 3 * ws.uniq_col[u];
            int nm3 = 3 * nm;
            lfc_lock_row_range(row_locks, nlocks, M, nm, true);
            for (int b = 0; b < bx; b++) {
              double* dst = c_xMv + ((ptrdiff_t)(x0 + b) * nM + M) * 3;
              const double* src = ws.R_sub.data() + (size_t)b * ThreeNu + col3;
              for (int k3 = 0; k3 < nm3; k3++)
                dst[k3] += src[k3];
            }
            lfc_lock_row_range(row_locks, nlocks, M, nm, false);
          }
        }
      } else {
        ws.Ac_fold.assign((size_t)K * ThreeNu, double_complex(0.0, 0.0));
        int g_cur = 0;
        for (int s = batch.seg_beg; s < batch.seg_end; s++) {
          const LFCSegRef& seg = segs[s];
          int i2 = seg.Ga % n_c[2] + beg_c[2];
          int i1 = (seg.Ga / n_c[2]) % n_c[1] + beg_c[1];
          int i0 = (int)(seg.Ga / nc12) + beg_c[0];
          double xG = h_cv[0] * i0 + h_cv[3] * i1 + h_cv[6] * i2;
          double yG = h_cv[1] * i0 + h_cv[4] * i1 + h_cv[7] * i2;
          double zG = h_cv[2] * i0 + h_cv[5] * i1 + h_cv[8] * i2;
          for (int g = 0; g < seg.nG; g++) {
            double_complex* D_row =
                ws.Ac_fold.data() + (size_t)(g_cur + g) * ThreeNu;
            for (int it_k = 0; it_k < seg.ni; it_k++) {
              int it_idx = seg.item_off + it_k;
              int W = items[it_idx].W;
              int u = ws.item_u[it_idx - base_item];
              int col = ws.uniq_col[u];
              int M = vol_W[W].M;
              int nm = vol_W[W].nm;
              int l = (nm - 1) / 2;
              double_complex phdv = phase_W[W] * dv;
              double x = xG - pos_Wc[W][0];
              double y = yG - pos_Wc[W][1];
              double z = zG - pos_Wc[W][2];
              double r2 = x * x + y * y + z * z;
              double r = sqrt(r2);
              double f = 0.0, dfdr = 0.0;
              bmgs_get_value_and_derivative(splines_M[M], r, &f, &dfdr);
              spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdYx_m);
              spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdYy_m);
              spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdYz_m);
              double_complex* d_mv = D_row + 3 * col;
              if (r > 1e-15) {
                spherical_harmonics(l, dfdr / r, x, y, z, r2, rly_m);
                for (int m = 0; m < nm; m++) {
                  double rl = rly_m[m];
                  d_mv[3 * m] += phdv * (fdYx_m[m] + rl * x);
                  d_mv[3 * m + 1] += phdv * (fdYy_m[m] + rl * y);
                  d_mv[3 * m + 2] += phdv * (fdYz_m[m] + rl * z);
                }
              } else {
                for (int m = 0; m < nm; m++) {
                  d_mv[3 * m] += phdv * fdYx_m[m];
                  d_mv[3 * m + 1] += phdv * fdYy_m[m];
                  d_mv[3 * m + 2] += phdv * fdYz_m[m];
                }
              }
            }
            xG += h_cv[6];
            yG += h_cv[7];
            zG += h_cv[8];
          }
          g_cur += seg.nG;
        }

        const double_complex* a_xG =
            (const double_complex*)PyArray_DATA(a_xG_obj);
        double_complex* c_xMv = (double_complex*)PyArray_DATA(c_xMv_obj);
        double_complex one(1.0, 0.0), zero(0.0, 0.0);
        for (npy_intp x0 = 0; x0 < nx; x0 += BX) {
          int bx = (int)std::min(BX, nx - x0);
          ws.Wc_buf.resize((size_t)bx * K);
          ws.Out_c.resize((size_t)bx * ThreeNu);
          for (int b = 0; b < bx; b++) {
            const double_complex* a_row = a_xG + (ptrdiff_t)(x0 + b) * nG;
            double_complex* dst = ws.Wc_buf.data() + (size_t)b * K;
            int gc = 0;
            for (int s = batch.seg_beg; s < batch.seg_end; s++) {
              const LFCSegRef& seg = segs[s];
              std::memcpy(dst + gc, a_row + seg.Ga,
                          (size_t)seg.nG * sizeof(double_complex));
              gc += seg.nG;
            }
          }
          myzgemm("N", "N", &ThreeNu, &bx, &K, &one,
                  ws.Ac_fold.data(), &ThreeNu,
                  ws.Wc_buf.data(), &K,
                  &zero, ws.Out_c.data(), &ThreeNu);
          for (int u = 0; u < nu; u++) {
            int M = ws.uniq_M[u];
            int nm = ws.uniq_nm[u];
            int col3 = 3 * ws.uniq_col[u];
            int nm3 = 3 * nm;
            lfc_lock_row_range(row_locks, nlocks, M, nm, true);
            for (int b = 0; b < bx; b++) {
              double_complex* dst = c_xMv + ((ptrdiff_t)(x0 + b) * nM + M) * 3;
              const double_complex* src =
                  ws.Out_c.data() + (size_t)b * ThreeNu + col3;
              for (int k3 = 0; k3 < nm3; k3++)
                dst[k3] += src[k3];
            }
            lfc_lock_row_range(row_locks, nlocks, M, nm, false);
          }
        }
      }
    };

    int nb = (int)batches.size();
    if (nb > 0) {
      if (max_threads <= 1 || lfc->nB < 16) {
        LFCThreadWS ws;
        for (int b = 0; b < nb; b++)
          process_deriv_batch(batches[b], ws, nullptr, 0);
      } else {
#ifdef _OPENMP
        const int nlocks = 1024;
        std::vector<LFCLock> row_locks(nlocks);
        for (int l = 0; l < nlocks; l++)
          lfc_lock_init(&row_locks[l]);
        #pragma omp parallel
        {
          LFCThreadWS ws;
          #pragma omp for schedule(dynamic, 1)
          for (int b = 0; b < nb; b++)
            process_deriv_batch(batches[b], ws, row_locks.data(), nlocks);
        }
        for (int l = 0; l < nlocks; l++)
          lfc_lock_destroy(&row_locks[l]);
#else
        LFCThreadWS ws;
        for (int b = 0; b < nb; b++)
          process_deriv_batch(batches[b], ws, nullptr, 0);
#endif
      }
    }
    Py_RETURN_NONE;
  }
#endif

  if (!bloch) {
    const double* a_G = (const double*)PyArray_DATA(a_xG_obj);
    double* c_Mv = (double*)PyArray_DATA(c_xMv_obj);
    std::vector<double> sh_buf;
    for (npy_intp x_b = 0; x_b < nx; x_b++) {
      GRID_LOOP_START(lfc, -1, 0) {
        int i2 = Ga % n_c[2] + beg_c[2];
        int i1 = (Ga / n_c[2]) % n_c[1] + beg_c[1];
        int i0 = Ga / (n_c[2] * n_c[1]) + beg_c[0];
        double xG = h_cv[0] * i0 + h_cv[3] * i1 + h_cv[6] * i2;
        double yG = h_cv[1] * i0 + h_cv[4] * i1 + h_cv[7] * i2;
        double zG = h_cv[2] * i0 + h_cv[5] * i1 + h_cv[8] * i2;
        for (int G = Ga; G < Gb; G++) {
          for (int i = 0; i < ni; i++) {
            LFVolume* vol = volume_i[i];
            int M = vol->M;
            double* c_mv = c_Mv + 3 * M;
            const bmgsspline* spline = splines_M[M];
            int nm = vol->nm;
            int l = (nm - 1) / 2;
            sh_buf.resize(2 * nm);
            double* afdrlYdx_m = sh_buf.data();
            double* arlm1Ydfdr_m = afdrlYdx_m + nm;
            double x = xG - pos_Wc[vol->W][0];
            double y = yG - pos_Wc[vol->W][1];
            double z = zG - pos_Wc[vol->W][2];
            double R_c[] = {x, y, z};
            double r2 = x * x + y * y + z * z;
            double r = sqrt(r2);
            double af;
            double dfdr;
            bmgs_get_value_and_derivative(spline, r, &af, &dfdr);
            af *= a_G[G] * lfc->dv;
            spherical_harmonics_derivative_x(l, af, x, y, z, r2, afdrlYdx_m);
            for (int m = 0; m < nm; m++)
              c_mv[3 * m] += afdrlYdx_m[m];
            spherical_harmonics_derivative_y(l, af, x, y, z, r2, afdrlYdx_m);
            for (int m = 0; m < nm; m++)
              c_mv[3 * m + 1] += afdrlYdx_m[m];
            spherical_harmonics_derivative_z(l, af, x, y, z, r2, afdrlYdx_m);
            for (int m = 0; m < nm; m++)
              c_mv[3 * m + 2] += afdrlYdx_m[m];
            if (r > 1e-15) {
              double arm1dfdr = a_G[G] / r * dfdr * lfc->dv;
              spherical_harmonics(l, arm1dfdr, x, y, z, r2, arlm1Ydfdr_m);
              for (int m = 0; m < nm; m++)
                for (int v = 0; v < 3; v++)
                  c_mv[m * 3 + v] += arlm1Ydfdr_m[m] * R_c[v];
            }
          }
          xG += h_cv[6];
          yG += h_cv[7];
          zG += h_cv[8];
        }
      }
      GRID_LOOP_STOP(lfc, -1, 0);
      c_Mv += 3 * nM;
      a_G += nG;
    }
  }
  else {
    const double_complex* a_G = (const double_complex*)PyArray_DATA(a_xG_obj);
    double_complex* c_Mv = (double_complex*)PyArray_DATA(c_xMv_obj);
    std::vector<double> sh_buf;
    for (npy_intp x_b = 0; x_b < nx; x_b++) {
      GRID_LOOP_START(lfc, q, 0) {
        int i2 = Ga % n_c[2] + beg_c[2];
        int i1 = (Ga / n_c[2]) % n_c[1] + beg_c[1];
        int i0 = Ga / (n_c[2] * n_c[1]) + beg_c[0];
        double xG = h_cv[0] * i0 + h_cv[3] * i1 + h_cv[6] * i2;
        double yG = h_cv[1] * i0 + h_cv[4] * i1 + h_cv[7] * i2;
        double zG = h_cv[2] * i0 + h_cv[5] * i1 + h_cv[8] * i2;
        for (int G = Ga; G < Gb; G++) {
          for (int i = 0; i < ni; i++) {
            LFVolume* vol = volume_i[i];
            int M = vol->M;
            double_complex* c_mv = c_Mv + 3 * M;
            const bmgsspline* spline = splines_M[M];
            int nm = vol->nm;
            int l = (nm - 1) / 2;
            sh_buf.resize(2 * nm);
            double* fdrlYdx_m = sh_buf.data();
            double* rlm1Ydfdr_m = fdrlYdx_m + nm;
            double x = xG - pos_Wc[vol->W][0];
            double y = yG - pos_Wc[vol->W][1];
            double z = zG - pos_Wc[vol->W][2];
            double R_c[] = {x, y, z};
            double r2 = x * x + y * y + z * z;
            double r = sqrt(r2);
            double f;
            double dfdr;
            bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
            double_complex ap = a_G[G] * phase_i[i] * lfc->dv;
            spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdrlYdx_m);
            for (int m = 0; m < nm; m++)
              c_mv[3 * m    ] += ap * fdrlYdx_m[m];
            spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdrlYdx_m);
            for (int m = 0; m < nm; m++)
              c_mv[3 * m + 1] += ap * fdrlYdx_m[m];
            spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdrlYdx_m);
            for (int m = 0; m < nm; m++)
              c_mv[3 * m + 2] += ap * fdrlYdx_m[m];
            if (r > 1e-15) {
              double rm1dfdr = dfdr / r;
              spherical_harmonics(l, rm1dfdr, x, y, z, r2, rlm1Ydfdr_m);
              for (int m = 0; m < nm; m++)
                for (int v = 0; v < 3; v++)
                  c_mv[m * 3 + v] += ap * rlm1Ydfdr_m[m] * R_c[v];
            }
          }
          xG += h_cv[6];
          yG += h_cv[7];
          zG += h_cv[8];
        }
      }
      GRID_LOOP_STOP(lfc, q, 0);
      c_Mv += 3 * nM;
      a_G += nG;
    }
  }
  Py_RETURN_NONE;
}

PyObject* normalized_derivative(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* a_G_obj;
  PyArrayObject* c_Mv_obj;
  PyArrayObject* h_cv_obj;
  PyArrayObject* n_c_obj;
  PyObject* spline_M_obj;
  PyArrayObject* beg_c_obj;
  PyArrayObject* pos_Wc_obj;

  if (!PyArg_ParseTuple(args, "OOOOOOO", &a_G_obj, &c_Mv_obj,
                        &h_cv_obj, &n_c_obj,
                        &spline_M_obj, &beg_c_obj,
                        &pos_Wc_obj))
    return NULL;

  const double* h_cv = (const double*)PyArray_DATA(h_cv_obj);
  const long* n_c = (const long*)PyArray_DATA(n_c_obj);
  const double (*pos_Wc)[3] = (const double (*)[3])PyArray_DATA(pos_Wc_obj);
  long* beg_c = LONGP(beg_c_obj);
  const double* a_G = (const double*)PyArray_DATA(a_G_obj);
  double* c_Mv = (double*)PyArray_DATA(c_Mv_obj);
  GRID_LOOP_START(lfc, -1, 0) {
    int i2 = Ga % n_c[2] + beg_c[2];
    int i1 = (Ga / n_c[2]) % n_c[1] + beg_c[1];
    int i0 = Ga / (n_c[2] * n_c[1]) + beg_c[0];
    double xG = h_cv[0] * i0 + h_cv[3] * i1 + h_cv[6] * i2;
    double yG = h_cv[1] * i0 + h_cv[4] * i1 + h_cv[7] * i2;
    double zG = h_cv[2] * i0 + h_cv[5] * i1 + h_cv[8] * i2;
    for (int G = Ga; G < Gb; G++) {
      for (int i = 0; i < ni; i++) {
        LFVolume* vol = volume_i[i];
        int M = vol->M;
        double* c_mv = c_Mv + 7 * M;
        const bmgsspline* spline = (const bmgsspline*)                  \
          &((const SplineObject*)PyList_GetItem(spline_M_obj, M))->spline;

        int nm = vol->nm;
        int l = (nm - 1) / 2;
        double x = xG - pos_Wc[vol->W][0];
        double y = yG - pos_Wc[vol->W][1];
        double z = zG - pos_Wc[vol->W][2];
        double R_c[] = {x, y, z};
        double r2 = x * x + y * y + z * z;
        double r = sqrt(r2);
        double f;
        double dfdr;
        bmgs_get_value_and_derivative(spline, r, &f, &dfdr);
        f *= lfc->dv;
        double a = a_G[G];
        if (l == 0)
          c_mv[6] += 0.28209479177387814 * a * f;
        double fdrlYdx_m[nm];  // f * d(r^l * Y)/dx
        spherical_harmonics_derivative_x(l, f, x, y, z, r2, fdrlYdx_m);
        for (int m = 0; m < nm; m++) {
          c_mv[7 * m    ] += a * fdrlYdx_m[m];
          c_mv[7 * m + 3] += fdrlYdx_m[m];
        }
        spherical_harmonics_derivative_y(l, f, x, y, z, r2, fdrlYdx_m);
        for (int m = 0; m < nm; m++) {
          c_mv[7 * m + 1] += a * fdrlYdx_m[m];
          c_mv[7 * m + 4] += fdrlYdx_m[m];
        }
        spherical_harmonics_derivative_z(l, f, x, y, z, r2, fdrlYdx_m);
        for (int m = 0; m < nm; m++) {
          c_mv[7 * m + 2] += a * fdrlYdx_m[m];
          c_mv[7 * m + 5] += fdrlYdx_m[m];
        }
        if (r > 1e-15) {
          double rlm1Ydfdr_m[nm]; // r^(l-1) * Y * df/dr
          double rm1dfdr = dfdr * lfc->dv / r;
          spherical_harmonics(l, rm1dfdr, x, y, z, r2, rlm1Ydfdr_m);
          for (int m = 0; m < nm; m++)
            for (int v = 0; v < 3; v++) {
              c_mv[m * 7 + v] += a * rlm1Ydfdr_m[m] * R_c[v];
              c_mv[m * 7 + v + 3] += rlm1Ydfdr_m[m] * R_c[v];
            }
        }
      }
      xG += h_cv[6];
      yG += h_cv[7];
      zG += h_cv[8];
    }
  }
  GRID_LOOP_STOP(lfc, -1, 0);
  Py_RETURN_NONE;
}


PyObject* ae_valence_density_correction(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* rho_MM_obj;
    PyArrayObject* n_G_obj;
    PyArrayObject* a_W_obj;
    PyArrayObject* I_a_obj;
    PyArrayObject* x_W_obj;

    if (!PyArg_ParseTuple(args, "OOOOO", &rho_MM_obj, &n_G_obj,
                          &a_W_obj, &I_a_obj, &x_W_obj))
        return NULL;

    double* n_G = (double*)PyArray_DATA(n_G_obj);
    int* a_W = (int*)PyArray_DATA(a_W_obj);
    double* I_a = (double*)PyArray_DATA(I_a_obj);
    const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
    int* x_W = (int*)PyArray_DATA(x_W_obj);

    int nM = PyArray_DIMS(rho_MM_obj)[0];

    GRID_LOOP_START(lfc, -1, 0) {
        for (int i1 = 0; i1 < ni; i1++) {
            LFVolume* v1 = volume_i[i1];
            int x1 = x_W[v1->W];
            int a1 = a_W[v1->W];
            int M1 = v1->M;
            int nm1 = v1->nm;
            double Ia = 0.0;
            for (int i2 = 0; i2 < ni; i2++) {
                LFVolume* v2 = volume_i[i2];
                int x2 = x_W[v2->W];
                if (x1 != x2)
                    continue;
                int a2 = a_W[v2->W];
                if (a1 != a2)
                    continue;
                int M2 = v2->M;
                int nm2 = v2->nm;
                const double* rho_mm = rho_MM + M1 * nM + M2;
                for (int g = 0; g < nG; g++) {
                    double density = 0.0;
                    for (int m2 = 0; m2 < nm2; m2++)
                        for (int m1 = 0; m1 < nm1; m1++)
                            density += (rho_mm[m2 + m1 * nM] *
                                        v1->A_gm[g * nm1 + m1] *
                                        v2->A_gm[g * nm2 + m2]);
                    n_G[Ga + g] += density;
                    Ia += density;
                }
            }
            I_a[a1] += Ia * lfc->dv;
        }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
    Py_RETURN_NONE;
}

PyObject* ae_core_density_correction(LFCObject *lfc, PyObject *args)
{
  double scale;
  PyArrayObject* n_G_obj;
  PyArrayObject* a_W_obj;
  PyArrayObject* I_a_obj;

  if (!PyArg_ParseTuple(args, "dOOO", &scale, &n_G_obj,
                        &a_W_obj, &I_a_obj))
    return NULL;

  double* n_G = (double*)PyArray_DATA(n_G_obj);
  int* a_W = (int*)PyArray_DATA(a_W_obj);
  double* I_a = (double*)PyArray_DATA(I_a_obj);

  GRID_LOOP_START(lfc, -1, 0) {
    for (int i = 0; i < ni; i++) {
      LFVolume* v = volume_i[i];
      double Ia = 0.0;
      for (int g = 0; g < nG; g++) {
        double density = scale * v->A_gm[g];
        n_G[Ga + g] += density;
        Ia += density;
      }
      I_a[a_W[v->W]] += Ia * lfc->dv;
    }
  }
  GRID_LOOP_STOP(lfc, -1, 0);
  Py_RETURN_NONE;
}
