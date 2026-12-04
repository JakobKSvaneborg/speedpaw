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
#include <vector>

// FIXME: just include a BLAS header instead of doing whatever this is
#ifdef GPAW_NO_UNDERSCORE_BLAS
#  define zgemm_  zgemm
#  define dgemm_  dgemm
#endif
#ifndef GPAW_WITHOUT_BLAS
CLINKAGE void dgemm_(const char *transa, const char *transb, int *m, int * n,
            int *k, double *alpha, const double *a, int *lda,
            const double *b, int *ldb, double *beta,
            double *c, int *ldc);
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

static void lfc_dealloc(LFCObject *self)
{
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
PyObject* lfcintegrate(LFCObject *self, PyObject *args);
PyObject* derivative(LFCObject *self, PyObject *args);
PyObject* normalized_derivative(LFCObject *self, PyObject *args);
PyObject* construct_density(LFCObject *self, PyObject *args);
PyObject* construct_density1(LFCObject *self, PyObject *args);
PyObject* ae_valence_density_correction(LFCObject *self, PyObject *args);
PyObject* ae_core_density_correction(LFCObject *self, PyObject *args);
PyObject* lcao_to_grid(LFCObject *self, PyObject *args);
PyObject* lcao_to_grid_k(LFCObject *self, PyObject *args);
PyObject* add(LFCObject *self, PyObject *args);
PyObject* calculate_potential_matrix_derivative(LFCObject *self,
                                                PyObject *args);
PyObject* calculate_potential_matrix_force_contribution(LFCObject *self,
                                                        PyObject *args);
PyObject* second_derivative(LFCObject *self, PyObject *args);
PyObject* add_derivative(LFCObject *self, PyObject *args);


static PyMethodDef lfc_methods[] = {
    {"calculate_potential_matrix",
     (PyCFunction)calculate_potential_matrix, METH_VARARGS, 0},
    {"calculate_potential_matrices",
     (PyCFunction)calculate_potential_matrices, METH_VARARGS, 0},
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
  self->use_gpu = use_gpu;
#endif
  self->dv = dv;

  const int* M_W = (const int*)PyArray_DATA(M_W_obj);
  self->G_B = (int*)PyArray_DATA(G_B_obj);
  self->W_B = (int*)PyArray_DATA(W_B_obj);

  if (PyArray_DIMS(phase_kW_obj)[0] > 0) {
    self->bloch_boundary_conditions = true;
    self->phase_kW = (double_complex*)PyArray_DATA(phase_kW_obj);
  }
  else {
    self->bloch_boundary_conditions = false;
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
  int nthreads;
  #pragma omp parallel
  {
    nthreads = omp_get_num_threads();
  }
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
    NewLFCObject_gpu(self, args);
  }
#endif
  return (PyObject*)self;
}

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

  int nM = PyArray_DIMS(Vt_MM_obj)[1];
  if (Mstop <= Mstart || nM <= 0)
    Py_RETURN_NONE;
  int Mloc = Mstop - Mstart;
  double dv = lfc->dv;
  double* work_gm = lfc->work_gm;
#ifndef GPAW_WITHOUT_BLAS
  std::vector<double> W_buf, A_buf, B_buf;
  std::vector<int> off1_v, off2_v, M1p_v, nm1p_v;
#endif
  if (!lfc->bloch_boundary_conditions) {
    double* Vt_MM = (double*)PyArray_DATA(Vt_MM_obj);
#ifndef GPAW_WITHOUT_BLAS
    if (nM <= 320) {
      std::vector<int> shell_M, shell_nm, shell_M1p, shell_nm1p;
      build_unique_shells(lfc->nW, lfc->volume_W, Mstart, Mstop,
                          shell_M, shell_nm, shell_M1p, shell_nm1p);
      int B_G = std::max(32, std::min(128, 16384 / std::max(1, nM)));
      std::vector<double> Phi_buf((size_t)B_G * nM);
      std::vector<double> W_batch((size_t)B_G * Mloc);
      std::vector<double> B_MM((size_t)Mloc * nM, 0.0);
      int batch_len = 0;
      auto flush_pot_real = [&]() {
        if (batch_len == 0)
          return;
        double one = 1.0;
        int K = batch_len;
        dgemm_("N", "T", &nM, &Mloc, &K, &one,
               Phi_buf.data(), &nM,
               W_batch.data(), &Mloc,
               &one, B_MM.data(), &nM);
        batch_len = 0;
      };
      GRID_LOOP_START(lfc, -1, 0) {
        int g_off = 0;
        while (g_off < nG) {
          if (batch_len == B_G)
            flush_pot_real();
          int chunk = std::min(nG - g_off, B_G - batch_len);
          std::memset(Phi_buf.data() + (size_t)batch_len * nM, 0,
                      (size_t)chunk * nM * sizeof(double));
          for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            int M = v->M;
            int nm = v->nm;
            const double* A_gm = v->A_gm + (size_t)g_off * nm;
            for (int g = 0; g < chunk; g++) {
              double* dst = Phi_buf.data() + (size_t)(batch_len + g) * nM + M;
              const double* src = A_gm + (size_t)g * nm;
              for (int m = 0; m < nm; m++)
                dst[m] += src[m];
            }
          }
          for (int g = 0; g < chunk; g++) {
            double vtdv = vt_G[Ga + g_off + g] * dv;
            const double* src = Phi_buf.data() + (size_t)(batch_len + g) * nM + Mstart;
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
            double* Vt_mm = Vt_MM + (size_t)(M1p - Mstart) * nM + M2;
            const double* B_mm = B_MM.data() + (size_t)(M1p - Mstart) * nM + M2;
            for (int m1 = 0; m1 < nm1p; m1++) {
              double* dst = Vt_mm + (size_t)m1 * nM;
              const double* src = B_mm + (size_t)m1 * nM;
              for (int m2 = 0; m2 < nm2; m2++)
                dst[m2] += src[m2];
            }
          }
        }
      }
      Py_RETURN_NONE;
    }
#endif
    GRID_LOOP_START(lfc, -1, 0) { // ORDINARY/GAMMA-POINT
#ifndef GPAW_WITHOUT_BLAS
      int N1 = 0, N2 = 0;
      for (int i = 0; i < ni; i++) {
        LFVolume* v = volume_i[i];
        int M1 = v->M;
        int nm = v->nm;
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm, Mstop) - M1p;
        if (nm1p > 0)
          N1 += nm1p;
        N2 += nm;
      }
      if (N1 > 0 && N2 > 0 && (long)nG * N1 * N2 >= 256) {
        W_buf.resize((size_t)nG * N1);
        A_buf.resize((size_t)nG * N2);
        B_buf.resize((size_t)N1 * N2);
        off1_v.resize(ni);
        off2_v.resize(ni);
        M1p_v.resize(ni);
        nm1p_v.resize(ni);
        int c1 = 0, c2 = 0;
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          int M1 = v->M;
          int nm = v->nm;
          int M1p = MAX(M1, Mstart);
          int nm1p = MIN(M1 + nm, Mstop) - M1p;
          M1p_v[i] = M1p;
          nm1p_v[i] = nm1p;
          off2_v[i] = c2;
          const double* A_gm = v->A_gm;
          for (int g = 0; g < nG; g++) {
            std::memcpy(A_buf.data() + (size_t)g * N2 + c2,
                        A_gm + (size_t)g * nm, nm * sizeof(double));
          }
          c2 += nm;
          if (nm1p > 0) {
            off1_v[i] = c1;
            int m1s = M1p - M1;
            for (int g = 0; g < nG; g++) {
              double vtdv = vt_G[Ga + g] * dv;
              const double* a_g = A_gm + (size_t)g * nm + m1s;
              double* w_g = W_buf.data() + (size_t)g * N1 + c1;
              for (int m1 = 0; m1 < nm1p; m1++)
                w_g[m1] = vtdv * a_g[m1];
            }
            c1 += nm1p;
          }
        }
        double one = 1.0, zero = 0.0;
        int nG_i = nG;
        dgemm_("N", "T", &N2, &N1, &nG_i, &one, A_buf.data(), &N2,
               W_buf.data(), &N1, &zero, B_buf.data(), &N2);
        for (int i1 = 0; i1 < ni; i1++) {
          int nm1p = nm1p_v[i1];
          if (nm1p <= 0)
            continue;
          int M1 = volume_i[i1]->M;
          int M1p = M1p_v[i1];
          int r1 = off1_v[i1];
          for (int i2 = 0; i2 < ni; i2++) {
            int M2 = volume_i[i2]->M;
            if (M1 >= M2) {
              int nm2 = volume_i[i2]->nm;
              int c2_off = off2_v[i2];
              double* Vt_mm = Vt_MM + (M1p - Mstart) * nM + M2;
              const double* B_mm = B_buf.data() + (size_t)r1 * N2 + c2_off;
              for (int m1 = 0; m1 < nm1p; m1++) {
                double* dst = Vt_mm + m1 * nM;
                const double* src = B_mm + m1 * N2;
                for (int m2 = 0; m2 < nm2; m2++)
                  dst[m2] += src[m2];
              }
            }
          }
        }
      } else
#endif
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
            double* Vt_mm = Vt_MM + (M1p - Mstart) * nM + M2;
            for (int g = 0; g < nG; g++){
              int gnm1 = g * nm1p;
              int gnm2 = g * nm2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                int m1nM = m1 * nM;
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
#ifndef GPAW_WITHOUT_BLAS
    if (nM <= 320) {
      std::vector<int> shell_M, shell_nm, shell_M1p, shell_nm1p;
      build_unique_shells(lfc->nW, lfc->volume_W, Mstart, Mstop,
                          shell_M, shell_nm, shell_M1p, shell_nm1p);
      int B_G = std::max(32, std::min(128, 16384 / std::max(1, nM)));
      std::vector<double_complex> Phi_c((size_t)B_G * nM);
      std::vector<double_complex> W_c((size_t)B_G * Mloc);
      std::vector<double_complex> B_MM((size_t)Mloc * nM, double_complex(0.0, 0.0));
      int batch_len = 0;
      auto flush_pot_complex = [&]() {
        if (batch_len == 0)
          return;
        double_complex one(1.0, 0.0);
        int K = batch_len;
        myzgemm("N", "T", &nM, &Mloc, &K, &one,
                Phi_c.data(), &nM,
                W_c.data(), &Mloc,
                &one, B_MM.data(), &nM);
        batch_len = 0;
      };
      GRID_LOOP_START(lfc, k, 0) {
        int g_off = 0;
        while (g_off < nG) {
          if (batch_len == B_G)
            flush_pot_complex();
          int chunk = std::min(nG - g_off, B_G - batch_len);
          std::memset(reinterpret_cast<double*>(Phi_c.data() + (size_t)batch_len * nM), 0,
                      2 * (size_t)chunk * nM * sizeof(double));
          for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            int M = v->M;
            int nm = v->nm;
            double pr = creal(phase_i[i]);
            double pi = cimag(phase_i[i]);
            const double* A_gm = v->A_gm + (size_t)g_off * nm;
            for (int g = 0; g < chunk; g++) {
              double* dst = reinterpret_cast<double*>(
                  Phi_c.data() + (size_t)(batch_len + g) * nM + M);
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
                Phi_c.data() + (size_t)(batch_len + g) * nM + Mstart);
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
            double_complex* Vt_mm = Vt_MM + (size_t)(M1p - Mstart) * nM + M2;
            const double_complex* B_mm = B_MM.data() + (size_t)(M1p - Mstart) * nM + M2;
            for (int m1 = 0; m1 < nm1p; m1++) {
              double_complex* dst = Vt_mm + (size_t)m1 * nM;
              const double_complex* src = B_mm + (size_t)m1 * nM;
              for (int m2 = 0; m2 < nm2; m2++)
                dst[m2] += src[m2];
            }
          }
        }
      }
      Py_RETURN_NONE;
    }
#endif
    GRID_LOOP_START(lfc, k, 0) {  // KPOINT CALC POT MATRIX
#ifndef GPAW_WITHOUT_BLAS
      int N1 = 0, N2 = 0;
      for (int i = 0; i < ni; i++) {
        LFVolume* v = volume_i[i];
        int M1 = v->M;
        int nm = v->nm;
        int M1p = MAX(M1, Mstart);
        int nm1p = MIN(M1 + nm, Mstop) - M1p;
        if (nm1p > 0)
          N1 += nm1p;
        N2 += nm;
      }
      if (N1 > 0 && N2 > 0 && (long)nG * N1 * N2 >= 256) {
        W_buf.resize((size_t)nG * N1);
        A_buf.resize((size_t)nG * N2);
        B_buf.resize((size_t)N1 * N2);
        off1_v.resize(ni);
        off2_v.resize(ni);
        M1p_v.resize(ni);
        nm1p_v.resize(ni);
        int c1 = 0, c2 = 0;
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          int M1 = v->M;
          int nm = v->nm;
          int M1p = MAX(M1, Mstart);
          int nm1p = MIN(M1 + nm, Mstop) - M1p;
          M1p_v[i] = M1p;
          nm1p_v[i] = nm1p;
          off2_v[i] = c2;
          const double* A_gm = v->A_gm;
          for (int g = 0; g < nG; g++) {
            std::memcpy(A_buf.data() + (size_t)g * N2 + c2,
                        A_gm + (size_t)g * nm, nm * sizeof(double));
          }
          c2 += nm;
          if (nm1p > 0) {
            off1_v[i] = c1;
            int m1s = M1p - M1;
            for (int g = 0; g < nG; g++) {
              double vtdv = vt_G[Ga + g] * dv;
              const double* a_g = A_gm + (size_t)g * nm + m1s;
              double* w_g = W_buf.data() + (size_t)g * N1 + c1;
              for (int m1 = 0; m1 < nm1p; m1++)
                w_g[m1] = vtdv * a_g[m1];
            }
            c1 += nm1p;
          }
        }
        double one = 1.0, zero = 0.0;
        int nG_i = nG;
        dgemm_("N", "T", &N2, &N1, &nG_i, &one, A_buf.data(), &N2,
               W_buf.data(), &N1, &zero, B_buf.data(), &N2);
        for (int i1 = 0; i1 < ni; i1++) {
          int nm1p = nm1p_v[i1];
          if (nm1p <= 0)
            continue;
          int M1 = volume_i[i1]->M;
          int M1p = M1p_v[i1];
          int r1 = off1_v[i1];
          double_complex conjphase1 = conj(phase_i[i1]);
          for (int i2 = 0; i2 < ni; i2++) {
            int M2 = volume_i[i2]->M;
            if (M1 >= M2) {
              int nm2 = volume_i[i2]->nm;
              int c2_off = off2_v[i2];
              double_complex phase = conjphase1 * phase_i[i2];
              double_complex* Vt_mm = Vt_MM + (M1p - Mstart) * nM + M2;
              const double* B_mm = B_buf.data() + (size_t)r1 * N2 + c2_off;
              for (int m1 = 0; m1 < nm1p; m1++) {
                double_complex* dst = Vt_mm + m1 * nM;
                const double* src = B_mm + m1 * N2;
                for (int m2 = 0; m2 < nm2; m2++)
                  dst[m2] += src[m2] * phase;
              }
            }
          }
        }
      } else
#endif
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
            double_complex* Vt_mm = Vt_MM + (M1p - Mstart) * nM + M2;
            for (int g = 0; g < nG; g++) {
              int gnm1 = g * nm1p;
              int gnm2 = g * nm2;
              int m1nM = 0;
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

PyObject* calculate_potential_matrices(LFCObject *lfc, PyObject *args)
{
    PyArrayObject* vt_G_obj;
    PyArrayObject* Vt_xMM_obj;
    PyArrayObject* x_W_obj;
    int Mstart;
    int Mstop;

    if (!PyArg_ParseTuple(args, "OOOii", &vt_G_obj, &Vt_xMM_obj, &x_W_obj,
                          &Mstart, &Mstop))
        return NULL;

    const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);

    int nM = PyArray_DIMS(Vt_xMM_obj)[2];
    if (Mstop <= Mstart || nM <= 0)
        Py_RETURN_NONE;
    double dv = lfc->dv;
    double* work_gm = lfc->work_gm;
    double* Vt_xMM = (double*)PyArray_DATA(Vt_xMM_obj);
    int* x_W = (int*)PyArray_DATA(x_W_obj);
#ifndef GPAW_WITHOUT_BLAS
    size_t xstride = (size_t)(Mstop - Mstart) * nM;
    const int nW = lfc->nW;
    const int B_G = 64;
    const int MAX_NW = 720;
    struct PotSegRec {
        int Ga;
        int nG;
        int item_off;
        int ni;
    };
    struct PotSegItem {
        int W;
        const double* A_gm;
    };
    struct XGroup {
        int x_val;
        size_t w_beg;
        size_t w_end;
        int c_off;
        int c_len;
        int r_off;
        int r_len;
    };
    std::vector<int> stamp_W(nW, 0);
    std::vector<int> col2_W(nW, 0);
    std::vector<int> row1_W(nW, -1);
    std::vector<int> batch_W;
    std::vector<PotSegRec> batch_segs;
    std::vector<PotSegItem> batch_items;
    std::vector<XGroup> x_groups;
    std::vector<double> A_batch, W_batch, B_buf;
    int cur_stamp = 1;
    int batch_G = 0;
    int batch_NW = 0;

    auto flush_pot_matrices = [&]() {
        if (batch_G == 0 || batch_W.empty()) {
            batch_G = 0;
            batch_NW = 0;
            batch_W.clear();
            batch_segs.clear();
            batch_items.clear();
            cur_stamp++;
            return;
        }
        const LFVolume* vol_W = lfc->volume_W;
        std::sort(batch_W.begin(), batch_W.end(), [&](int a, int b) {
            int xa = x_W[a], xb = x_W[b];
            if (xa != xb)
                return xa < xb;
            return vol_W[a].M < vol_W[b].M;
        });
        x_groups.clear();
        int NW = 0, NW1 = 0;
        for (size_t idx = 0; idx < batch_W.size();) {
            int x_val = x_W[batch_W[idx]];
            size_t end = idx;
            int c_start = NW;
            int r_start = NW1;
            while (end < batch_W.size() && x_W[batch_W[end]] == x_val) {
                int W = batch_W[end];
                int M1 = vol_W[W].M;
                int nm = vol_W[W].nm;
                col2_W[W] = NW;
                NW += nm;
                int M1p = MAX(M1, Mstart);
                int nm1p = MIN(M1 + nm, Mstop) - M1p;
                if (nm1p > 0) {
                    row1_W[W] = NW1;
                    NW1 += nm1p;
                } else {
                    row1_W[W] = -1;
                }
                end++;
            }
            x_groups.push_back({x_val, idx, end, c_start, NW - c_start,
                                r_start, NW1 - r_start});
            idx = end;
        }
        if (NW1 > 0 && NW > 0) {
            A_batch.assign((size_t)batch_G * NW, 0.0);
            W_batch.assign((size_t)batch_G * NW1, 0.0);
            int g_cur = 0;
            for (const auto& seg : batch_segs) {
                for (int k = 0; k < seg.ni; k++) {
                    const PotSegItem& it = batch_items[seg.item_off + k];
                    int W = it.W;
                    int M1 = vol_W[W].M;
                    int nm = vol_W[W].nm;
                    int c2 = col2_W[W];
                    const double* A_gm = it.A_gm;
                    for (int g = 0; g < seg.nG; g++) {
                        std::memcpy(A_batch.data() + (size_t)(g_cur + g) * NW + c2,
                                    A_gm + (size_t)g * nm, nm * sizeof(double));
                    }
                    int r1 = row1_W[W];
                    if (r1 >= 0) {
                        int M1p = MAX(M1, Mstart);
                        int nm1p = MIN(M1 + nm, Mstop) - M1p;
                        int m1s = M1p - M1;
                        for (int g = 0; g < seg.nG; g++) {
                            double vtdv = vt_G[seg.Ga + g] * dv;
                            const double* a_g = A_gm + (size_t)g * nm + m1s;
                            double* w_g = W_batch.data() + (size_t)(g_cur + g) * NW1 + r1;
                            for (int m1 = 0; m1 < nm1p; m1++)
                                w_g[m1] = vtdv * a_g[m1];
                        }
                    }
                }
                g_cur += seg.nG;
            }
            // Partition x_groups into <= 3 slices so we only compute upper-triangle blocks
            const int n_xg = (int)x_groups.size();
            int n_slices = (n_xg >= 6 && batch_G >= 24 && (long)NW1 * NW >= 16384) ? 3 : 1;
            int s_beg[4] = {0, 0, 0, n_xg};
            if (n_slices == 3) {
                int target1 = NW / 3;
                int target2 = (2 * NW) / 3;
                int s1 = 1;
                while (s1 < n_xg - 2 && x_groups[s1].c_off < target1)
                    s1++;
                int s2 = s1 + 1;
                while (s2 < n_xg - 1 && x_groups[s2].c_off < target2)
                    s2++;
                s_beg[1] = s1;
                s_beg[2] = s2;
            } else {
                s_beg[1] = n_xg;
            }
            double one = 1.0, zero = 0.0;
            for (int sl1 = 0; sl1 < n_slices; sl1++) {
                int gb1 = s_beg[sl1], ge1 = s_beg[sl1 + 1];
                int r_off0 = x_groups[gb1].r_off;
                int r_tot = (x_groups[ge1 - 1].r_off + x_groups[ge1 - 1].r_len) - r_off0;
                if (r_tot <= 0)
                    continue;
                for (int sl2 = sl1; sl2 < n_slices; sl2++) {
                    int gb2 = s_beg[sl2], ge2 = s_beg[sl2 + 1];
                    int c_off0 = x_groups[gb2].c_off;
                    int c_tot = (x_groups[ge2 - 1].c_off + x_groups[ge2 - 1].c_len) - c_off0;
                    if (c_tot <= 0)
                        continue;
                    B_buf.resize((size_t)r_tot * c_tot);
                    dgemm_("N", "T", &c_tot, &r_tot, &batch_G, &one,
                           A_batch.data() + c_off0, &NW,
                           W_batch.data() + r_off0, &NW1,
                           &zero, B_buf.data(), &c_tot);
                    for (int gx1 = gb1; gx1 < ge1; gx1++) {
                        const XGroup& g1 = x_groups[gx1];
                        if (g1.r_len <= 0)
                            continue;
                        int gx2_start = (sl1 == sl2) ? gx1 : gb2;
                        for (int gx2 = gx2_start; gx2 < ge2; gx2++) {
                            const XGroup& g2 = x_groups[gx2];
                            int x = g2.x_val - g1.x_val;
                            double* Vt_x = Vt_xMM + (size_t)x * xstride;
                            for (size_t k1 = g1.w_beg; k1 < g1.w_end; k1++) {
                                int W1 = batch_W[k1];
                                int r1 = row1_W[W1];
                                if (r1 < 0)
                                    continue;
                                int M1 = vol_W[W1].M;
                                int nm1 = vol_W[W1].nm;
                                int M1p = MAX(M1, Mstart);
                                int nm1p = MIN(M1 + nm1, Mstop) - M1p;
                                double* Vt_row0 = Vt_x + (size_t)(M1p - Mstart) * nM;
                                const double* B_row0 = B_buf.data() + (size_t)(r1 - r_off0) * c_tot;
                                for (size_t k2 = g2.w_beg; k2 < g2.w_end; k2++) {
                                    int W2 = batch_W[k2];
                                    int M2 = vol_W[W2].M;
                                    int nm2 = vol_W[W2].nm;
                                    int c2 = col2_W[W2];
                                    double* Vt_mm = Vt_row0 + M2;
                                    const double* B_mm = B_row0 + (c2 - c_off0);
                                    for (int m1 = 0; m1 < nm1p; m1++) {
                                        double* dst = Vt_mm + (size_t)m1 * nM;
                                        const double* src = B_mm + (size_t)m1 * c_tot;
                                        for (int m2 = 0; m2 < nm2; m2++)
                                            dst[m2] += src[m2];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        batch_G = 0;
        batch_NW = 0;
        batch_W.clear();
        batch_segs.clear();
        batch_items.clear();
        cur_stamp++;
    };

    GRID_LOOP_START(lfc, -1, 0) {
        int new_NW = 0;
        for (int i = 0; i < ni; i++) {
            LFVolume* v = volume_i[i];
            if (stamp_W[v->W] != cur_stamp)
                new_NW += v->nm;
        }
        if (batch_G > 0 && (batch_G >= B_G || (batch_G >= 8 && batch_NW + new_NW > MAX_NW)))
            flush_pot_matrices();
        int g_off = 0;
        while (g_off < nG) {
            if (batch_G >= B_G)
                flush_pot_matrices();
            int chunk = std::min(nG - g_off, B_G - batch_G);
            int item_off = (int)batch_items.size();
            for (int i = 0; i < ni; i++) {
                LFVolume* v = volume_i[i];
                int W = v->W;
                if (stamp_W[W] != cur_stamp) {
                    stamp_W[W] = cur_stamp;
                    batch_W.push_back(W);
                    batch_NW += v->nm;
                }
                batch_items.push_back({W, v->A_gm + (size_t)g_off * v->nm});
            }
            batch_segs.push_back({Ga + g_off, chunk, item_off, ni});
            batch_G += chunk;
            g_off += chunk;
        }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
    flush_pot_matrices();
    (void)work_gm;
    Py_RETURN_NONE;
#else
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
                double vtdv = vt_G[G] * dv;
                for (int m1 = 0; m1 < nm1p; m1++, gm1++, gm++)
                    work_gm[gm1] = vtdv * A1_gm[gm];
            }
            for (int i2 = 0; i2 < ni; i2++) {
                LFVolume* v2 = volume_i[i2];
                int x = x_W[v2->W] - x1;
                if (x >= 0) {
                    int M2 = v2->M;
                    int nm2 = v2->nm;
                    const double* A2_gm = v2->A_gm;
                    double* Vt_mm = (Vt_xMM +
                                     (M1p - Mstart) * nM + M2 +
                                     x * (Mstop - Mstart) * nM);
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
                }
            }
        }
    }
    GRID_LOOP_STOP(lfc, -1, 0);
    Py_RETURN_NONE;
#endif
}

PyObject* lfcintegrate(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* a_xG_obj;
  PyArrayObject* c_xM_obj;
  int q;

  if (!PyArg_ParseTuple(args, "OOi", &a_xG_obj, &c_xM_obj, &q))
    return NULL;

  int nd = PyArray_NDIM(a_xG_obj);
  npy_intp* dims = PyArray_DIMS(a_xG_obj);
  int nx = PyArray_MultiplyList(dims, nd - 3);
  int grid_nG = PyArray_MultiplyList(dims + nd - 3, 3);
  int nM = PyArray_DIMS(c_xM_obj)[PyArray_NDIM(c_xM_obj) - 1];
  double dv = lfc->dv;
  if (nx == 0 || grid_nG == 0)
    Py_RETURN_NONE;

  const int B = 16;

  #pragma omp parallel
  {
    int thread_id = 0;
    int nthreads = 1;
#ifdef _OPENMP
    thread_id = omp_get_thread_num();
    nthreads = omp_get_num_threads();
#endif
    int chunk = (nx + nthreads - 1) / nthreads;
    int xstart = thread_id * chunk;
    int xend = MIN(xstart + chunk, nx);

  if (!lfc->bloch_boundary_conditions) {
    const double* a_xG = (const double*)PyArray_DATA(a_xG_obj);
    double* c_xM = (double*)PyArray_DATA(c_xM_obj);
    for (int x0 = xstart; x0 < xend; x0 += B) {
        int bx = MIN(B, xend - x0);
        GRID_LOOP_START(lfc, -1, thread_id) {
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          const double* A_gm = v->A_gm;
          int nm = v->nm;
          int M = v->M;
#ifndef GPAW_WITHOUT_BLAS
          if (bx >= 4 && nG >= 4 && nthreads == 1) {
            double one = 1.0;
            double dvv = dv;
            int nG_i = nG;
            int ld_a = grid_nG;
            dgemm_("N", "N", &nm, &bx, &nG_i, &dvv, A_gm, &nm,
                   a_xG + (size_t)x0 * grid_nG + Ga, &ld_a,
                   &one, c_xM + (size_t)x0 * nM + M, &nM);
          } else
#endif
          {
            for (int g = 0; g < nG; g++) {
              const double* a_col = a_xG + (size_t)x0 * grid_nG + Ga + g;
              const double* A_row = A_gm + (size_t)g * nm;
              for (int b = 0; b < bx; b++) {
                double av = a_col[(size_t)b * grid_nG] * dv;
                double* c_row = c_xM + (size_t)(x0 + b) * nM + M;
                for (int m = 0; m < nm; m++)
                  c_row[m] += av * A_row[m];
              }
            }
          }
        }
        }
        GRID_LOOP_STOP(lfc, -1, thread_id);
    }
  }
  else {
    const double_complex* a_xG = (const double_complex*)PyArray_DATA(a_xG_obj);
    double_complex* c_xM = (double_complex*)PyArray_DATA(c_xM_obj);
    std::vector<double> acc_re, acc_im;
    for (int x0 = xstart; x0 < xend; x0 += B) {
        int bx = MIN(B, xend - x0);
        GRID_LOOP_START(lfc, q, thread_id) {
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          int nm = v->nm;
          int M = v->M;
          const double* A_gm = v->A_gm;
          double_complex vphase = phase_i[i] * dv;
          if ((size_t)bx * nm <= 256) {
            acc_re.assign((size_t)bx * nm, 0.0);
            acc_im.assign((size_t)bx * nm, 0.0);
            for (int g = 0; g < nG; g++) {
              const double_complex* a_col = a_xG + (size_t)x0 * grid_nG + Ga + g;
              const double* A_row = A_gm + (size_t)g * nm;
              for (int b = 0; b < bx; b++) {
                double_complex ag = a_col[(size_t)b * grid_nG];
                double ar = creal(ag), ai = cimag(ag);
                double* rr = acc_re.data() + (size_t)b * nm;
                double* ri = acc_im.data() + (size_t)b * nm;
                for (int m = 0; m < nm; m++) {
                  double am = A_row[m];
                  rr[m] += ar * am;
                  ri[m] += ai * am;
                }
              }
            }
            for (int b = 0; b < bx; b++) {
              double_complex* c_row = c_xM + (size_t)(x0 + b) * nM + M;
              const double* rr = acc_re.data() + (size_t)b * nm;
              const double* ri = acc_im.data() + (size_t)b * nm;
              for (int m = 0; m < nm; m++) {
                double_complex sum(rr[m], ri[m]);
                c_row[m] += sum * vphase;
              }
            }
          } else {
            for (int g = 0; g < nG; g++) {
              const double_complex* a_col = a_xG + (size_t)x0 * grid_nG + Ga + g;
              const double* A_row = A_gm + (size_t)g * nm;
              for (int b = 0; b < bx; b++) {
                double_complex avphase = a_col[(size_t)b * grid_nG] * vphase;
                double_complex* c_row = c_xM + (size_t)(x0 + b) * nM + M;
                for (int m = 0; m < nm; m++)
                  c_row[m] += avphase * A_row[m];
              }
            }
          }
        }
        }
        GRID_LOOP_STOP(lfc, q, thread_id);
    }
  }
  }
  Py_RETURN_NONE;
}

#ifndef GPAW_WITHOUT_BLAS
static void fold_volumes_by_M(
    int ni, LFVolume* const* volume_i, int nM, int Mstart, int Mstop,
    std::vector<int>& M_to_u, std::vector<int>& u_of_i,
    std::vector<int>& uniq_M, std::vector<int>& uniq_nm,
    std::vector<int>& uniq_col, std::vector<int>& uniq_M1p,
    std::vector<int>& uniq_nm1p, std::vector<int>& uniq_r1,
    int& Nu, int& Nu1, int& N1, int& N2)
{
  u_of_i.resize(ni);
  uniq_M.clear();
  uniq_nm.clear();
  uniq_col.clear();
  uniq_M1p.clear();
  uniq_nm1p.clear();
  uniq_r1.clear();
  Nu = 0;
  Nu1 = 0;
  N1 = 0;
  N2 = 0;
  for (int i = 0; i < ni; i++) {
    LFVolume* v = volume_i[i];
    int M = v->M;
    int nm = v->nm;
    N2 += nm;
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
    if (uniq_nm1p[u] > 0)
      N1 += uniq_nm1p[u];
    u_of_i[i] = u;
  }
  for (size_t u = 0; u < uniq_M.size(); u++) {
    int M = uniq_M[u];
    if (M >= 0 && M < nM)
      M_to_u[M] = -1;
  }
}

static void eval_bilinear_folded(
    int nG, int rows, int cols,
    const double* A1_ptr, const double* A_ptr, const double* R_sub,
    std::vector<double>& W_buf, double* nt_seg)
{
  if (nG == 1) {
    double nt = 0.0;
    for (int r = 0; r < rows; r++) {
      double a1 = A1_ptr[r];
      if (a1 == 0.0)
        continue;
      const double* r_row = R_sub + (size_t)r * cols;
      double acc = 0.0;
      for (int c = 0; c < cols; c++)
        acc += r_row[c] * A_ptr[c];
      nt += a1 * acc;
    }
    nt_seg[0] += nt;
    return;
  }
  if ((long)nG * rows * cols >= 512) {
    W_buf.resize((size_t)nG * cols);
    double one = 1.0, zero = 0.0;
    int nG_i = nG;
    dgemm_("N", "N", &cols, &nG_i, &rows, &one,
           const_cast<double*>(R_sub), &cols,
           const_cast<double*>(A1_ptr), &rows,
           &zero, W_buf.data(), &cols);
    for (int g = 0; g < nG; g++) {
      const double* w_g = W_buf.data() + (size_t)g * cols;
      const double* a_g = A_ptr + (size_t)g * cols;
      double nt = 0.0;
      for (int c = 0; c < cols; c++)
        nt += w_g[c] * a_g[c];
      nt_seg[g] += nt;
    }
  } else {
    for (int g = 0; g < nG; g++) {
      const double* a1_g = A1_ptr + (size_t)g * rows;
      const double* a_g = A_ptr + (size_t)g * cols;
      double nt = 0.0;
      for (int r = 0; r < rows; r++) {
        double a1 = a1_g[r];
        const double* r_row = R_sub + (size_t)r * cols;
        double acc = 0.0;
        for (int c = 0; c < cols; c++)
          acc += r_row[c] * a_g[c];
        nt += a1 * acc;
      }
      nt_seg[g] += nt;
    }
  }
}
#endif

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

  int nM = PyArray_DIMS(rho_MM_obj)[1];
  if (Mstop <= Mstart || nM <= 0)
    Py_RETURN_NONE;
  int Mloc = Mstop - Mstart;

  double* work_gm = lfc->work_gm;
#ifndef GPAW_WITHOUT_BLAS
  std::vector<int> M_to_u(nM, -1);
  std::vector<int> uniq_M, uniq_nm, uniq_col, uniq_M1p, uniq_nm1p, uniq_r1;
  std::vector<int> u_of_i;
  std::vector<double> A_fold, A1_fold, R_sub, W_buf;
  std::vector<double> A1_buf, A2_buf, R_buf;
  std::vector<int> off1_v, off2_v, M1p_v, nm1p_v;
#endif

  if (!lfc->bloch_boundary_conditions) {

    if (!(PyArray_DESCR(rho_MM_obj)->kind == 'f' && PyArray_DESCR(rho_MM_obj)->type_num == NPY_DOUBLE))
    {
        PyErr_SetString(PyExc_ValueError ,"Expected float64 dtype for rho_MM array.");
        return NULL;
    }

    const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
#ifndef GPAW_WITHOUT_BLAS
    if (nM <= 320) {
      std::vector<uint8_t> has_row_W(lfc->nW, 0);
      for (int W = 0; W < lfc->nW; W++) {
        int M = lfc->volume_W[W].M;
        int nm = lfc->volume_W[W].nm;
        has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
      }
      int B_G = std::max(32, std::min(128, 16384 / std::max(1, nM)));
      std::vector<int> batch_Ga(B_G);
      std::vector<double> Phi_buf((size_t)B_G * nM);
      std::vector<double> W_batch((size_t)B_G * nM);
      int batch_len = 0;
      auto flush_dense_real = [&]() {
        if (batch_len == 0)
          return;
        double one = 1.0, zero = 0.0;
        int K = batch_len;
        dgemm_("N", "N", &nM, &K, &Mloc, &one,
               const_cast<double*>(rho_MM), &nM,
               Phi_buf.data() + Mstart, &nM,
               &zero, W_batch.data(), &nM);
        for (int b = 0; b < K; b++) {
          const double* w = W_batch.data() + (size_t)b * nM;
          const double* p = Phi_buf.data() + (size_t)b * nM;
          double nt = 0.0;
          for (int m = 0; m < nM; m++)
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
            if (batch_len == B_G)
              flush_dense_real();
            int chunk = std::min(nG - g_off, B_G - batch_len);
            std::memset(Phi_buf.data() + (size_t)batch_len * nM, 0,
                        (size_t)chunk * nM * sizeof(double));
            for (int g = 0; g < chunk; g++)
              batch_Ga[batch_len + g] = Ga + g_off + g;
            for (int i = 0; i < ni; i++) {
              LFVolume* v = volume_i[i];
              int M = v->M;
              int nm = v->nm;
              const double* A_gm = v->A_gm + (size_t)g_off * nm;
              for (int g = 0; g < chunk; g++) {
                double* dst = Phi_buf.data() + (size_t)(batch_len + g) * nM + M;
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
      Py_RETURN_NONE;
    }
#endif
    GRID_LOOP_START(lfc, -1, 0) {
#ifndef GPAW_WITHOUT_BLAS
      int Nu = 0, Nu1 = 0, N1 = 0, N2 = 0;
      fold_volumes_by_M(ni, volume_i, nM, Mstart, Mstop,
                        M_to_u, u_of_i, uniq_M, uniq_nm, uniq_col,
                        uniq_M1p, uniq_nm1p, uniq_r1, Nu, Nu1, N1, N2);
      int nu = (int)uniq_M.size();
      if (Nu1 > 0 && Nu > 0 && (ni > nu || (long)nG * Nu * Nu >= 512)) {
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
        const double* A1_ptr = A_fold.data();
        if (Nu1 != Nu) {
          A1_fold.resize((size_t)nG * Nu1);
          for (int u = 0; u < nu; u++) {
            int nm1p = uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            int col = uniq_col[u];
            int r1 = uniq_r1[u];
            int m1s = uniq_M1p[u] - uniq_M[u];
            for (int g = 0; g < nG; g++) {
              std::memcpy(A1_fold.data() + (size_t)g * Nu1 + r1,
                          A_fold.data() + (size_t)g * Nu + col + m1s,
                          nm1p * sizeof(double));
            }
          }
          A1_ptr = A1_fold.data();
        }
        R_sub.resize((size_t)Nu1 * Nu);
        for (int u1 = 0; u1 < nu; u1++) {
          int nm1p = uniq_nm1p[u1];
          if (nm1p <= 0)
            continue;
          int M1p = uniq_M1p[u1];
          int r1 = uniq_r1[u1];
          for (int u2 = 0; u2 < nu; u2++) {
            int M2 = uniq_M[u2];
            int nm2 = uniq_nm[u2];
            int c2 = uniq_col[u2];
            const double* rho_mm = rho_MM + (size_t)(M1p - Mstart) * nM + M2;
            double* R_mm = R_sub.data() + (size_t)r1 * Nu + c2;
            for (int m1 = 0; m1 < nm1p; m1++) {
              std::memcpy(R_mm + (size_t)m1 * Nu,
                          rho_mm + (size_t)m1 * nM,
                          nm2 * sizeof(double));
            }
          }
        }
        eval_bilinear_folded(nG, Nu1, Nu, A1_ptr, A_fold.data(),
                             R_sub.data(), W_buf, nt_G + Ga);
      } else
#endif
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
          const double* rho_mm = rho_MM + (M1p - Mstart) * nM + M2;
          for (int g = 0; g < nG; g++) {
            for (int m1 = m1start, m1p = 0; m1 < m1end; m1++, m1p++) {
              for (int m2 = 0; m2 < nm2; m2++) {
                work_gm[g * nm1 + m1] += (v2->A_gm[g * nm2 + m2] *
                                          rho_mm[m1p * nM + m2] *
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

    if (!(PyArray_DESCR(rho_MM_obj)->kind == 'c' && PyArray_DESCR(rho_MM_obj)->type_num == NPY_COMPLEX128))
    {
        PyErr_SetString(PyExc_ValueError, "Expected complex128 dtype for rho_MM array.");
        return NULL;
    }

    const double_complex* rho_MM = (const double_complex*)PyArray_DATA(rho_MM_obj);
#ifndef GPAW_WITHOUT_BLAS
    if (nM <= 320) {
      std::vector<uint8_t> has_row_W(lfc->nW, 0);
      for (int W = 0; W < lfc->nW; W++) {
        int M = lfc->volume_W[W].M;
        int nm = lfc->volume_W[W].nm;
        has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
      }
      int B_G = std::max(32, std::min(128, 16384 / std::max(1, nM)));
      std::vector<int> batch_Ga(B_G);
      std::vector<double_complex> Phi_c((size_t)B_G * nM);
      std::vector<double_complex> W_c((size_t)B_G * nM);
      int batch_len = 0;
      auto flush_dense_complex = [&]() {
        if (batch_len == 0)
          return;
        double_complex one(1.0, 0.0), zero(0.0, 0.0);
        int K = batch_len;
        myzgemm("N", "N", &nM, &K, &Mloc, &one,
                const_cast<double_complex*>(rho_MM), &nM,
                Phi_c.data() + Mstart, &nM,
                &zero, W_c.data(), &nM);
        const int two_nM = 2 * nM;
        for (int b = 0; b < K; b++) {
          const double* w = reinterpret_cast<const double*>(
              W_c.data() + (size_t)b * nM);
          const double* p = reinterpret_cast<const double*>(
              Phi_c.data() + (size_t)b * nM);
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
            if (batch_len == B_G)
              flush_dense_complex();
            int chunk = std::min(nG - g_off, B_G - batch_len);
            std::memset(reinterpret_cast<double*>(Phi_c.data() + (size_t)batch_len * nM), 0,
                        2 * (size_t)chunk * nM * sizeof(double));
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
                    Phi_c.data() + (size_t)(batch_len + g) * nM + M);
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
      Py_RETURN_NONE;
    }
#endif
    GRID_LOOP_START(lfc, k, 0) {
#ifndef GPAW_WITHOUT_BLAS
      int Nu = 0, Nu1 = 0, N1 = 0, N2 = 0;
      fold_volumes_by_M(ni, volume_i, nM, Mstart, Mstop,
                        M_to_u, u_of_i, uniq_M, uniq_nm, uniq_col,
                        uniq_M1p, uniq_nm1p, uniq_r1, Nu, Nu1, N1, N2);
      int nu = (int)uniq_M.size();
      if (Nu1 > 0 && Nu > 0 && N2 > 2 * Nu) {
        int TwoNu = 2 * Nu;
        int TwoNu1 = 2 * Nu1;
        A_fold.assign((size_t)nG * TwoNu, 0.0);
        for (int i = 0; i < ni; i++) {
          int u = u_of_i[i];
          int col = uniq_col[u];
          int nm = uniq_nm[u];
          double pr = creal(phase_i[i]);
          double pi = cimag(phase_i[i]);
          const double* A_gm = volume_i[i]->A_gm;
          for (int g = 0; g < nG; g++) {
            double* dr = A_fold.data() + (size_t)g * TwoNu + col;
            double* di = dr + Nu;
            const double* src = A_gm + (size_t)g * nm;
            for (int m = 0; m < nm; m++) {
              double a = src[m];
              dr[m] += pr * a;
              di[m] += pi * a;
            }
          }
        }
        const double* A1_ptr = A_fold.data();
        if (Nu1 != Nu) {
          A1_fold.resize((size_t)nG * TwoNu1);
          for (int u = 0; u < nu; u++) {
            int nm1p = uniq_nm1p[u];
            if (nm1p <= 0)
              continue;
            int col = uniq_col[u];
            int r1 = uniq_r1[u];
            int m1s = uniq_M1p[u] - uniq_M[u];
            for (int g = 0; g < nG; g++) {
              const double* sr = A_fold.data() + (size_t)g * TwoNu + col + m1s;
              const double* si = sr + Nu;
              double* dr1 = A1_fold.data() + (size_t)g * TwoNu1 + r1;
              double* di1 = dr1 + Nu1;
              std::memcpy(dr1, sr, nm1p * sizeof(double));
              std::memcpy(di1, si, nm1p * sizeof(double));
            }
          }
          A1_ptr = A1_fold.data();
        }
        R_sub.resize((size_t)TwoNu1 * TwoNu);
        for (int u1 = 0; u1 < nu; u1++) {
          int nm1p = uniq_nm1p[u1];
          if (nm1p <= 0)
            continue;
          int M1p = uniq_M1p[u1];
          int r1 = uniq_r1[u1];
          for (int u2 = 0; u2 < nu; u2++) {
            int M2 = uniq_M[u2];
            int nm2 = uniq_nm[u2];
            int c2 = uniq_col[u2];
            const double_complex* rho_mm = rho_MM + (size_t)(M1p - Mstart) * nM + M2;
            for (int m1 = 0; m1 < nm1p; m1++) {
              const double_complex* src = rho_mm + (size_t)m1 * nM;
              double* rtl = R_sub.data() + (size_t)(r1 + m1) * TwoNu + c2;
              double* rtr = rtl + Nu;
              double* rbl = R_sub.data() + (size_t)(Nu1 + r1 + m1) * TwoNu + c2;
              double* rbr = rbl + Nu;
              for (int m2 = 0; m2 < nm2; m2++) {
                double_complex rho = src[m2];
                double rr = creal(rho);
                double ri = cimag(rho);
                rtl[m2] = rr;
                rtr[m2] = ri;
                rbl[m2] = -ri;
                rbr[m2] = rr;
              }
            }
          }
        }
        eval_bilinear_folded(nG, TwoNu1, TwoNu, A1_ptr, A_fold.data(),
                             R_sub.data(), W_buf, nt_G + Ga);
      } else if (N1 > 0 && N2 > 0 && (long)nG * N1 * N2 >= 2048) {
        A1_buf.resize((size_t)nG * N1);
        A2_buf.resize((size_t)nG * N2);
        R_buf.assign((size_t)N1 * N2, 0.0);
        W_buf.resize((size_t)nG * N2);
        off1_v.resize(ni);
        off2_v.resize(ni);
        M1p_v.resize(ni);
        nm1p_v.resize(ni);
        int c1 = 0, c2 = 0;
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          int M1 = v->M;
          int nm = v->nm;
          int M1p = MAX(M1, Mstart);
          int nm1p = MIN(M1 + nm, Mstop) - M1p;
          M1p_v[i] = M1p;
          nm1p_v[i] = nm1p;
          off2_v[i] = c2;
          const double* A_gm = v->A_gm;
          for (int g = 0; g < nG; g++) {
            std::memcpy(A2_buf.data() + (size_t)g * N2 + c2,
                        A_gm + (size_t)g * nm, nm * sizeof(double));
          }
          c2 += nm;
          if (nm1p > 0) {
            off1_v[i] = c1;
            int m1s = M1p - M1;
            for (int g = 0; g < nG; g++) {
              std::memcpy(A1_buf.data() + (size_t)g * N1 + c1,
                          A_gm + (size_t)g * nm + m1s, nm1p * sizeof(double));
            }
            c1 += nm1p;
          }
        }
        for (int i1 = 0; i1 < ni; i1++) {
          int nm1p = nm1p_v[i1];
          if (nm1p <= 0)
            continue;
          int M1p = M1p_v[i1];
          int r1 = off1_v[i1];
          for (int i2 = i1; i2 < ni; i2++) {
            double_complex factor = (i2 == i1) ? 1.0 :
              2.0 * phase_i[i1] * conj(phase_i[i2]);
            double rfactor = creal(factor);
            double ifactor = cimag(factor);
            int M2 = volume_i[i2]->M;
            int nm2 = volume_i[i2]->nm;
            int c2_off = off2_v[i2];
            const double_complex* rho_mm = rho_MM + (M1p - Mstart) * nM + M2;
            double* R_mm = R_buf.data() + (size_t)r1 * N2 + c2_off;
            for (int m1 = 0; m1 < nm1p; m1++) {
              const double_complex* src = rho_mm + m1 * nM;
              double* dst = R_mm + m1 * N2;
              for (int m2 = 0; m2 < nm2; m2++) {
                double_complex rho = src[m2];
                dst[m2] = rfactor * creal(rho) - ifactor * cimag(rho);
              }
            }
          }
        }
        double one = 1.0, zero = 0.0;
        int nG_i = nG;
        dgemm_("N", "N", &N2, &nG_i, &N1, &one, R_buf.data(), &N2,
               A1_buf.data(), &N1, &zero, W_buf.data(), &N2);
        for (int g = 0; g < nG; g++) {
          const double* w_g = W_buf.data() + (size_t)g * N2;
          const double* a2_g = A2_buf.data() + (size_t)g * N2;
          double nt = 0.0;
          for (int c = 0; c < N2; c++)
            nt += w_g[c] * a2_g[c];
          nt_G[Ga + g] += nt;
        }
      } else
#endif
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
          const double_complex* rho_mm = rho_MM + (M1p - Mstart) * nM + M2;
          double rrho, irho, rwork, iwork;
          double_complex rho;
          for (int g = 0; g < nG; g++) {
            int gnm1 = g * nm1;
            int gnm2 = g * nm2;
            int m1pnM = 0;
            for (int m1 = m1start, m1p=0; m1 < m1end; m1++, m1p++) {
              m1pnM = m1p * nM;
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

PyObject* lcao_to_grid(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* c_M_obj;
  PyArrayObject* psit_G_obj;
  int k;

  if (!PyArg_ParseTuple(args, "OOi", &c_M_obj, &psit_G_obj, &k))
    return NULL;

  if (!lfc->bloch_boundary_conditions) {
    if (PyArray_DESCR(c_M_obj)->type_num == NPY_DOUBLE) {
      const double* c_M = (const double*)PyArray_DATA(c_M_obj);
      double* psit_G = (double*)PyArray_DATA(psit_G_obj);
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
    else {
      const double_complex* c_M = (const double_complex*)PyArray_DATA(c_M_obj);
      double_complex* psit_G = (double_complex*)PyArray_DATA(psit_G_obj);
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
    const double_complex* c_M = (const double_complex*)PyArray_DATA(c_M_obj);
    double_complex* psit_G = (double_complex*)PyArray_DATA(psit_G_obj);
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
  Py_RETURN_NONE;
}

// Faster implementation of lcao_to_grid() function specialized
// for k-points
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
    int nx = PyArray_MultiplyList(dims, nd - 3);
    int Gmax = PyArray_MultiplyList(dims + nd - 3, 3);
    int Mmax = PyArray_DIMS(c_xM_obj)[PyArray_NDIM(c_xM_obj) - 1];
    if (nx == 0 || Gmax == 0 || Mmax == 0)
        Py_RETURN_NONE;

    int Mchunk = (Mmax <= 1024) ? Mmax : 512;
    std::vector<double_complex> tmp_GM;

    for (int Mstart = 0; Mstart < Mmax; Mstart += Mchunk) {
        int Mstop = std::min(Mmax, Mstart + Mchunk);
        int Mcur = Mstop - Mstart;
        int B_G = std::max(32, std::min(192, 16384 / std::max(1, Mcur)));
        tmp_GM.resize((size_t)B_G * Mcur);

        bool chunk_active = false;
        int G0 = 0;
        int G_hi = 0;
        auto flush_lcao = [&]() {
            if (!chunk_active)
                return;
            int cnt = G_hi - G0;
            if (cnt > 0) {
                double_complex one(1.0, 0.0);
                myzgemm("C", "N", &cnt, &nx, &Mcur, &one,
                        tmp_GM.data(), &Mcur,
                        const_cast<double_complex*>(c_xM + Mstart), &Mmax,
                        &one, psit_xG + G0, &Gmax);
            }
            chunk_active = false;
        };

        GRID_LOOP_START(lfc, k, 0) {
            bool any_m = (Mcur == Mmax);
            if (!any_m) {
                for (int i = 0; i < ni; i++) {
                    LFVolume* v = volume_i[i];
                    if (v->M < Mstop && v->M + v->nm > Mstart) {
                        any_m = true;
                        break;
                    }
                }
            }
            if (any_m) {
                int g_pos = Ga;
                while (g_pos < Gb) {
                    if (chunk_active && g_pos >= G0 + B_G)
                        flush_lcao();
                    if (!chunk_active) {
                        G0 = g_pos;
                        G_hi = g_pos;
                        int zlen = std::min(B_G, Gmax - G0);
                        std::memset(reinterpret_cast<double*>(tmp_GM.data()), 0,
                                    2 * (size_t)zlen * Mcur * sizeof(double));
                        chunk_active = true;
                    }
                    int g_end = std::min(Gb, G0 + B_G);
                    int cnt = g_end - g_pos;
                    G_hi = std::max(G_hi, g_end);
                    double* dst_base = reinterpret_cast<double*>(tmp_GM.data());
                    for (int i = 0; i < ni; i++) {
                        LFVolume* v = volume_i[i];
                        int M1 = v->M;
                        if (M1 >= Mstop)
                            continue;
                        int nm = v->nm;
                        int M2 = M1 + nm;
                        if (M2 <= Mstart)
                            continue;
                        int M1p = MAX(M1, Mstart);
                        int M2p = MIN(M2, Mstop);
                        if (M1p >= M2p)
                            continue;
                        int m_off = M1p - M1;
                        int m_cnt = M2p - M1p;
                        int col_off = M1p - Mstart;
                        double pr = creal(phase_i[i]);
                        double pi = cimag(phase_i[i]);
                        const double* A_gm = v->A_gm + (size_t)(g_pos - Ga) * nm + m_off;
                        for (int g = 0; g < cnt; g++) {
                            double* dst = dst_base + 2 * ((size_t)(g_pos - G0 + g) * Mcur + col_off);
                            const double* src = A_gm + (size_t)g * nm;
                            for (int m = 0; m < m_cnt; m++) {
                                double a = src[m];
                                dst[2 * m] += pr * a;
                                dst[2 * m + 1] += pi * a;
                            }
                        }
                    }
                    g_pos = g_end;
                }
            }
        }
        GRID_LOOP_STOP(lfc, k, 0);
        flush_lcao();
    }
    Py_RETURN_NONE;
}

PyObject* add(LFCObject *lfc, PyObject *args)
{
  PyArrayObject* c_xM_obj;
  PyArrayObject* a_xG_obj;
  int q;

  if (!PyArg_ParseTuple(args, "OOi", &c_xM_obj, &a_xG_obj, &q))
    return NULL;

  int nd = PyArray_NDIM(a_xG_obj);
  npy_intp* dims = PyArray_DIMS(a_xG_obj);
  int nx = PyArray_MultiplyList(dims, nd - 3);
  int grid_nG = PyArray_MultiplyList(dims + nd - 3, 3);
  int nM = PyArray_DIMS(c_xM_obj)[PyArray_NDIM(c_xM_obj) - 1];
  if (nx == 0 || grid_nG == 0)
    Py_RETURN_NONE;

  const int B = 16;

  #pragma omp parallel
  {
    int thread_id = 0;
    int nthreads = 1;
#ifdef _OPENMP
    thread_id = omp_get_thread_num();
    nthreads = omp_get_num_threads();
#endif
    int chunk = (nx + nthreads - 1) / nthreads;
    int xstart = thread_id * chunk;
    int xend = MIN(xstart + chunk, nx);

  if (!lfc->bloch_boundary_conditions) {
    const double* c_xM = (const double*)PyArray_DATA(c_xM_obj);
    double* a_xG = (double*)PyArray_DATA(a_xG_obj);
    for (int x0 = xstart; x0 < xend; x0 += B) {
        int bx = MIN(B, xend - x0);
        GRID_LOOP_START(lfc, -1, thread_id) {
        for (int i = 0; i < ni; i++) {
          LFVolume* v = volume_i[i];
          int nm = v->nm;
          int M = v->M;
          const double* A_gm = v->A_gm;
#ifndef GPAW_WITHOUT_BLAS
          if (bx >= 4 && nG >= 4 && nthreads == 1) {
            double one = 1.0;
            int nG_i = nG;
            int ld_a = grid_nG;
            dgemm_("T", "N", &nG_i, &bx, &nm, &one, A_gm, &nm,
                   c_xM + (size_t)x0 * nM + M, &nM,
                   &one, a_xG + (size_t)x0 * grid_nG + Ga, &ld_a);
          } else
#endif
          {
            for (int g = 0; g < nG; g++) {
              double* a_col = a_xG + (size_t)x0 * grid_nG + Ga + g;
              const double* A_row = A_gm + (size_t)g * nm;
              for (int b = 0; b < bx; b++) {
                const double* c_row = c_xM + (size_t)(x0 + b) * nM + M;
                double sum = 0.0;
                for (int m = 0; m < nm; m++)
                  sum += A_row[m] * c_row[m];
                a_col[(size_t)b * grid_nG] += sum;
              }
            }
          }
        }
        }
        GRID_LOOP_STOP(lfc, -1, thread_id);
    }
  }
  else {
    const double_complex* c_xM = (const double_complex*)PyArray_DATA(c_xM_obj);
    double_complex* a_xG = (double_complex*)PyArray_DATA(a_xG_obj);
    std::vector<double_complex> c_scaled;
    for (int x0 = xstart; x0 < xend; x0 += B) {
        int bx = MIN(B, xend - x0);
        GRID_LOOP_START(lfc, q, thread_id) {
        for (int i = 0; i < ni; i++) {
          double_complex conjphase = conj(phase_i[i]);
          LFVolume* v = volume_i[i];
          int nm = v->nm;
          int M = v->M;
          const double* A_gm = v->A_gm;
          if ((size_t)bx * nm <= 256) {
            c_scaled.resize((size_t)bx * nm);
            for (int b = 0; b < bx; b++) {
              const double_complex* c_row = c_xM + (size_t)(x0 + b) * nM + M;
              double_complex* dst = c_scaled.data() + (size_t)b * nm;
              for (int m = 0; m < nm; m++)
                dst[m] = c_row[m] * conjphase;
            }
            for (int g = 0; g < nG; g++) {
              double_complex* a_col = a_xG + (size_t)x0 * grid_nG + Ga + g;
              const double* A_row = A_gm + (size_t)g * nm;
              for (int b = 0; b < bx; b++) {
                const double_complex* cs = c_scaled.data() + (size_t)b * nm;
                double ar = 0.0, ai = 0.0;
                for (int m = 0; m < nm; m++) {
                  double am = A_row[m];
                  ar += am * creal(cs[m]);
                  ai += am * cimag(cs[m]);
                }
                a_col[(size_t)b * grid_nG] += double_complex(ar, ai);
              }
            }
          } else {
            for (int g = 0; g < nG; g++) {
              double_complex* a_col = a_xG + (size_t)x0 * grid_nG + Ga + g;
              const double* A_row = A_gm + (size_t)g * nm;
              for (int b = 0; b < bx; b++) {
                const double_complex* c_row = c_xM + (size_t)(x0 + b) * nM + M;
                double_complex a = 0.0;
                for (int m = 0; m < nm; m++)
                  a += A_row[m] * c_row[m];
                a_col[(size_t)b * grid_nG] += a * conjphase;
              }
            }
          }
        }
        }
        GRID_LOOP_STOP(lfc, q, thread_id);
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

            int m1start = M1 < Mstart ? nm1 - nm1p : 0;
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

            int m1start = M1 < Mstart ? nm1 - nm1p : 0;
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
  int m1start = M1 < Mstart ? nm1 - nm1p : 0;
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
  int m1start = M1 < Mstart ? nm1 - nm1p : 0;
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

// Horrible copy-paste of calculate_potential_matrix
// Surely it must be possible to find a way to actually reuse code
// Maybe some kind of preprocessor thing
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

  const double* vt_G = (const double*)PyArray_DATA(vt_G_obj);
  const double* h_cv = (const double*)PyArray_DATA(h_cv_obj);
  const long* n_c = (const long*)PyArray_DATA(n_c_obj);
  const SplineObject** spline_obj_M = \
    (const SplineObject**)PyArray_DATA(spline_obj_M_obj);
  const double (*pos_Wc)[3] = (const double (*)[3])PyArray_DATA(pos_Wc_obj);
  double* F_M = (double*)PyArray_DATA(F_M_obj);

  long* beg_c = LONGP(beg_c_obj);
  int nM = PyArray_DIMS(rho_MM_obj)[1];
  if (Mstop <= Mstart || nM <= 0)
    Py_RETURN_NONE;
  int Mloc = Mstop - Mstart;
  double dv = lfc->dv;
  const bool bloch = lfc->bloch_boundary_conditions;
  const int k_arg = bloch ? k : -1;

  double* F0 = F_M;
  double* F1 = F_M;
  double* F2 = F_M;
  if (c == -1) {
    int nM_loc = PyArray_DIMS(F_M_obj)[1];
    F0 = F_M;
    F1 = F_M + nM_loc;
    F2 = F_M + 2 * nM_loc;
  }

  std::vector<uint8_t> has_row_W(lfc->nW, 0);
  for (int W = 0; W < lfc->nW; W++) {
    int M = lfc->volume_W[W].M;
    int nm = lfc->volume_W[W].nm;
    has_row_W[W] = (MIN(M + nm, Mstop) > MAX(M, Mstart)) ? 1 : 0;
  }

#ifndef GPAW_WITHOUT_BLAS
  if (nM <= 320) {
    int B_G = std::max(32, std::min(128, 16384 / std::max(1, nM)));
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
      double_complex phase;
    };
    std::vector<ForceSegRec> batch_segs;
    std::vector<ForceSegItem> batch_items;
    int batch_len = 0;

    if (!bloch) {
      const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
      std::vector<double> Phi_buf((size_t)B_G * nM);
      std::vector<double> W_buf((size_t)B_G * Mloc);
      auto flush_force_real = [&]() {
        if (batch_len == 0)
          return;
        double one = 1.0, zero = 0.0;
        int K = batch_len;
        dgemm_("T", "N", &Mloc, &K, &nM, &one,
               const_cast<double*>(rho_MM), &nM,
               Phi_buf.data(), &nM,
               &zero, W_buf.data(), &Mloc);
        for (const auto& seg : batch_segs) {
          const double* W_seg = W_buf.data() + (size_t)seg.g_off_batch * Mloc;
          for (int i1 = 0; i1 < seg.ni; i1++) {
            const LFVolume* v1 = batch_items[seg.item_off + i1].v;
            if (!has_row_W[v1->W])
              continue;
            int M1p = MAX(v1->M, Mstart);
            if (c == -1) {
              force_eval_fused_v1<false>(
                  v1, spline_obj_M, pos_Wc, h_cv, vt_G, dv,
                  seg.Ga, seg.nG, seg.xG0, seg.yG0, seg.zG0,
                  Mstart, Mstop, M1p - Mstart, Mloc, W_seg, 1.0,
                  F0, F1, F2);
            } else {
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

      GRID_LOOP_START(lfc, k_arg, 0) {
        bool any_row = false;
        for (int i = 0; i < ni; i++) {
          if (has_row_W[volume_i[i]->W]) {
            any_row = true;
            break;
          }
        }
        if (any_row) {
          int iza = Ga % n_c[2] + beg_c[2];
          int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
          int ix = Ga / (n_c[2] * n_c[1]) + beg_c[0];
          double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
          double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
          double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
          int g_off = 0;
          while (g_off < nG) {
            if (batch_len == B_G)
              flush_force_real();
            int chunk = std::min(nG - g_off, B_G - batch_len);
            std::memset(Phi_buf.data() + (size_t)batch_len * nM, 0,
                        (size_t)chunk * nM * sizeof(double));
            int item_off = (int)batch_items.size();
            for (int i = 0; i < ni; i++) {
              LFVolume* v = volume_i[i];
              int M = v->M;
              int nm = v->nm;
              const double* A_gm = v->A_gm + (size_t)g_off * nm;
              for (int g = 0; g < chunk; g++) {
                double* dst = Phi_buf.data() + (size_t)(batch_len + g) * nM + M;
                const double* src = A_gm + (size_t)g * nm;
                for (int m = 0; m < nm; m++)
                  dst[m] += src[m];
              }
              batch_items.push_back({v, 1.0});
            }
            batch_segs.push_back({
                Ga + g_off, chunk, batch_len,
                xG0 + g_off * h_cv[6], yG0 + g_off * h_cv[7], zG0 + g_off * h_cv[8],
                item_off, ni});
            batch_len += chunk;
            g_off += chunk;
          }
        }
      }
      GRID_LOOP_STOP(lfc, k_arg, 0);
      flush_force_real();
    } else {
      const double_complex* rho_MM = (const double_complex*)PyArray_DATA(rho_MM_obj);
      std::vector<double_complex> Phi_c((size_t)B_G * nM);
      std::vector<double_complex> W_c((size_t)B_G * Mloc);
      auto flush_force_complex = [&]() {
        if (batch_len == 0)
          return;
        double_complex one(1.0, 0.0), zero(0.0, 0.0);
        int K = batch_len;
        myzgemm("T", "N", &Mloc, &K, &nM, &one,
                const_cast<double_complex*>(rho_MM), &nM,
                Phi_c.data(), &nM,
                &zero, W_c.data(), &Mloc);
        for (const auto& seg : batch_segs) {
          const double_complex* W_seg = W_c.data() + (size_t)seg.g_off_batch * Mloc;
          for (int i1 = 0; i1 < seg.ni; i1++) {
            const ForceSegItem& it = batch_items[seg.item_off + i1];
            const LFVolume* v1 = it.v;
            if (!has_row_W[v1->W])
              continue;
            int M1p = MAX(v1->M, Mstart);
            if (c == -1) {
              force_eval_fused_v1<true>(
                  v1, spline_obj_M, pos_Wc, h_cv, vt_G, dv,
                  seg.Ga, seg.nG, seg.xG0, seg.yG0, seg.zG0,
                  Mstart, Mstop, M1p - Mstart, Mloc, W_seg, it.phase,
                  F0, F1, F2);
            } else {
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

      GRID_LOOP_START(lfc, k_arg, 0) {
        bool any_row = false;
        for (int i = 0; i < ni; i++) {
          if (has_row_W[volume_i[i]->W]) {
            any_row = true;
            break;
          }
        }
        if (any_row) {
          int iza = Ga % n_c[2] + beg_c[2];
          int iy = (Ga / n_c[2]) % n_c[1] + beg_c[1];
          int ix = Ga / (n_c[2] * n_c[1]) + beg_c[0];
          double xG0 = h_cv[0] * ix + h_cv[3] * iy + h_cv[6] * iza;
          double yG0 = h_cv[1] * ix + h_cv[4] * iy + h_cv[7] * iza;
          double zG0 = h_cv[2] * ix + h_cv[5] * iy + h_cv[8] * iza;
          int g_off = 0;
          while (g_off < nG) {
            if (batch_len == B_G)
              flush_force_complex();
            int chunk = std::min(nG - g_off, B_G - batch_len);
            std::memset(reinterpret_cast<double*>(Phi_c.data() + (size_t)batch_len * nM), 0,
                        2 * (size_t)chunk * nM * sizeof(double));
            int item_off = (int)batch_items.size();
            for (int i = 0; i < ni; i++) {
              LFVolume* v = volume_i[i];
              int M = v->M;
              int nm = v->nm;
              double pr = creal(phase_i[i]);
              double pi = cimag(phase_i[i]);
              const double* A_gm = v->A_gm + (size_t)g_off * nm;
              for (int g = 0; g < chunk; g++) {
                double* dst = reinterpret_cast<double*>(
                    Phi_c.data() + (size_t)(batch_len + g) * nM + M);
                const double* src = A_gm + (size_t)g * nm;
                for (int m = 0; m < nm; m++) {
                  double a = src[m];
                  dst[2 * m] += pr * a;
                  dst[2 * m + 1] += pi * a;
                }
              }
              batch_items.push_back({v, phase_i[i]});
            }
            batch_segs.push_back({
                Ga + g_off, chunk, batch_len,
                xG0 + g_off * h_cv[6], yG0 + g_off * h_cv[7], zG0 + g_off * h_cv[8],
                item_off, ni});
            batch_len += chunk;
            g_off += chunk;
          }
        }
      }
      GRID_LOOP_STOP(lfc, k_arg, 0);
      flush_force_complex();
    }
    Py_RETURN_NONE;
  }
#endif

  // Large/sparse (nM > 320) or GPAW_WITHOUT_BLAS: per-segment periodic-image folding
  std::vector<int> M_to_u(nM, -1);
  std::vector<int> uniq_M, uniq_nm, uniq_col, uniq_M1p, uniq_nm1p, uniq_r1;
  std::vector<int> u_of_i;
  auto fold_seg = [&](int ni, LFVolume* const* volume_i,
                      int& Nu, int& Nu1, int& N1, int& N2) {
    u_of_i.resize(ni);
    uniq_M.clear();
    uniq_nm.clear();
    uniq_col.clear();
    uniq_M1p.clear();
    uniq_nm1p.clear();
    uniq_r1.clear();
    Nu = 0; Nu1 = 0; N1 = 0; N2 = 0;
    for (int i = 0; i < ni; i++) {
      LFVolume* v = volume_i[i];
      int M = v->M;
      int nm = v->nm;
      N2 += nm;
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
      if (uniq_nm1p[u] > 0)
        N1 += uniq_nm1p[u];
      u_of_i[i] = u;
    }
    for (size_t u = 0; u < uniq_M.size(); u++) {
      int M = uniq_M[u];
      if (M >= 0 && M < nM)
        M_to_u[M] = -1;
    }
  };

  if (!bloch) {
    const double* rho_MM = (const double*)PyArray_DATA(rho_MM_obj);
    std::vector<double> A_fold, R_sub, W_buf;
    GRID_LOOP_START(lfc, -1, 0) {
      int Nu = 0, Nu1 = 0, N1 = 0, N2 = 0;
      fold_seg(ni, volume_i, Nu, Nu1, N1, N2);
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
#ifndef GPAW_WITHOUT_BLAS
        if (nG >= 2 && (long)nG * Nu1 * Nu >= 256) {
          R_sub.resize((size_t)Nu1 * Nu);
          for (int u1 = 0; u1 < nu; u1++) {
            int nm1p = uniq_nm1p[u1];
            if (nm1p <= 0)
              continue;
            int M1p = uniq_M1p[u1];
            int r1 = uniq_r1[u1];
            for (int u2 = 0; u2 < nu; u2++) {
              int M2 = uniq_M[u2];
              int nm2 = uniq_nm[u2];
              int c2 = uniq_col[u2];
              const double* rho_mm = rho_MM + (size_t)(M1p - Mstart) * nM + M2;
              double* R_mm = R_sub.data() + (size_t)r1 * Nu + c2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                std::memcpy(R_mm + (size_t)m1 * Nu,
                            rho_mm + (size_t)m1 * nM,
                            nm2 * sizeof(double));
              }
            }
          }
          double one = 1.0, zero = 0.0;
          int nG_i = nG;
          dgemm_("T", "N", &Nu1, &nG_i, &Nu, &one,
                 R_sub.data(), &Nu,
                 A_fold.data(), &Nu,
                 &zero, W_buf.data(), &Nu1);
        } else
#endif
        {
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
                const double* rho_row = rho_MM + (size_t)(M1p - Mstart + m1) * nM;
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
    const double_complex* rho_MM = (const double_complex*)PyArray_DATA(rho_MM_obj);
    std::vector<double_complex> A_fold, R_sub, W_buf;
    GRID_LOOP_START(lfc, k, 0) {
      int Nu = 0, Nu1 = 0, N1 = 0, N2 = 0;
      fold_seg(ni, volume_i, Nu, Nu1, N1, N2);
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
#ifndef GPAW_WITHOUT_BLAS
        if (nG >= 2 && (long)nG * Nu1 * Nu >= 256) {
          R_sub.resize((size_t)Nu1 * Nu);
          for (int u1 = 0; u1 < nu; u1++) {
            int nm1p = uniq_nm1p[u1];
            if (nm1p <= 0)
              continue;
            int M1p = uniq_M1p[u1];
            int r1 = uniq_r1[u1];
            for (int u2 = 0; u2 < nu; u2++) {
              int M2 = uniq_M[u2];
              int nm2 = uniq_nm[u2];
              int c2 = uniq_col[u2];
              const double_complex* rho_mm = rho_MM + (size_t)(M1p - Mstart) * nM + M2;
              double_complex* R_mm = R_sub.data() + (size_t)r1 * Nu + c2;
              for (int m1 = 0; m1 < nm1p; m1++) {
                std::memcpy(R_mm + (size_t)m1 * Nu,
                            rho_mm + (size_t)m1 * nM,
                            nm2 * sizeof(double_complex));
              }
            }
          }
          double_complex one(1.0, 0.0), zero(0.0, 0.0);
          int nG_i = nG;
          myzgemm("T", "N", &Nu1, &nG_i, &Nu, &one,
                  R_sub.data(), &Nu,
                  A_fold.data(), &Nu,
                  &zero, W_buf.data(), &Nu1);
        } else
#endif
        {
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
                const double_complex* rho_row = rho_MM + (size_t)(M1p - Mstart + m1) * nM;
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

  int nd = PyArray_NDIM(a_xG_obj);
  npy_intp* dims = PyArray_DIMS(a_xG_obj);
  int nx = PyArray_MultiplyList(dims, nd - 3);
  int nG = PyArray_MultiplyList(dims + nd - 3, 3);
  int nM = PyArray_DIMS(c_xMv_obj)[PyArray_NDIM(c_xMv_obj) - 2];

  const double* h_cv = (const double*)PyArray_DATA(h_cv_obj);
  const long* n_c = (const long*)PyArray_DATA(n_c_obj);
  const double (*pos_Wc)[3] = (const double (*)[3])PyArray_DATA(pos_Wc_obj);

  long* beg_c = LONGP(beg_c_obj);

  if (!lfc->bloch_boundary_conditions) {
    const double* a_G = (const double*)PyArray_DATA(a_xG_obj);
    double* c_Mv = (double*)PyArray_DATA(c_xMv_obj);
    for (int x = 0; x < nx; x++) {
      GRID_LOOP_START(lfc, -1, 0) {
        // In one grid loop iteration, only i2 changes.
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
            const bmgsspline* spline = (const bmgsspline*) \
              &((const SplineObject*)PyList_GetItem(spline_M_obj, M))->spline;

            int nm = vol->nm;
            int l = (nm - 1) / 2;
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
            double afdrlYdx_m[nm];  // a * f * d(r^l * Y)/dx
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
              double arlm1Ydfdr_m[nm]; // a * r^(l-1) * Y * df/dr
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
    for (int x = 0; x < nx; x++) {
      GRID_LOOP_START(lfc, q, 0) {
        // In one grid loop iteration, only i2 changes.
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
            const bmgsspline* spline = (const bmgsspline*) \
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
            double fdrlYdx_m[nm];  // a * f * d(r^l * Y)/dx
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
              double rlm1Ydfdr_m[nm];  // r^(l-1) * Y * df/dr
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
