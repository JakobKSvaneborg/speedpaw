/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2009  CAMd
 *  Please see the accompanying LICENSE file for further information. */

#include "python_utils.h"
#include "gpaw_utils.h"
#include "xc_gpaw.h"
#include "pbe_inline.h"
#include "extensions.h"
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cassert>
#ifdef _OPENMP
#include <omp.h>
#endif

//
//          __  2
// a2    = |\/n|
//
//         dE
// dedrs = ---
//         dr
//           s
//
//            dE
// deda2 = ---------
//            __  2
//         d(|\/n| )
//

#ifndef GPAW_WITHOUT_LIBXC
void init_mgga(void** params, int code, int nspin);
void calc_mgga(void** params, int nspin, int ng,
               const double* n_g, const double* sigma_g, const double* tau_g,
               double *e_g, double *v_g, double *dedsigma_g, double *dedtau_g);
#endif
double pbe_exchange(const xc_parameters* par,
                    double n, double rs, double a2,
                    double* dedrs, double* deda2);
double pbe_correlation(double n, double rs, double zeta, double a2,
                       bool gga, bool spinpol,
                       double* dedrs, double* dedzeta, double* deda2);
double pw91_exchange(const xc_parameters* par,
                     double n, double rs, double a2,
                     double* dedrs, double* deda2);
double pw91_correlation(double n, double rs, double zeta, double a2,
                        bool gga, bool spinpol,
                        double* dedrs, double* dedzeta, double* deda2);
double rpbe_exchange(const xc_parameters* par,
                     double n, double rs, double a2,
                     double* dedrs, double* deda2);
double beefvdw_exchange(const xc_parameters* par,
                        double n, double rs, double a2,
                        double* dedrs, double* deda2);

//
typedef struct
{
  PyObject_HEAD
  double (*exchange)(const xc_parameters* par,
                     double n, double rs, double a2,
                     double* dedrs, double* deda2);
  double (*correlation)(double n, double rs, double zeta, double a2,
                        bool gga, bool spinpol,
                        double* dedrs, double* dedzeta, double* deda2);
  xc_parameters par;
  // below added by cpo for mgga functionals outside of libxc (TPSS, M06L, etc.)
  void* mgga;
} XCFunctionalObject;

static void XCFunctional_dealloc(XCFunctionalObject *self)
{
  PyObject_DEL(self);
}

template <bool gga, bool spinpol, bool use_pbe_ex, bool use_pbe_corr>
static void xc_calculate_loop(const XCFunctionalObject* self,
                              npy_intp ng,
                              const double* n_g,
                              const double* sigma_g,
                              double* e_g,
                              double* v_g,
                              double* dedsigma_g)
{
  const xc_parameters* par = &self->par;
  const double kappa = use_pbe_ex ? par->kappa : 0.0;

  if constexpr (!spinpol)
    {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (ng >= 4096)
#endif
      for (npy_intp g = 0; g < ng; g++)
        {
          double n = n_g[g];
          if (n < NMIN)
            n = NMIN;
          double rs = std::cbrt(C0I / n);
          double dexdrs;
          double dexda2 = 0.0;
          double ex;
          double decdrs;
          double decda2 = 0.0;
          double ec;
          if constexpr (gga)
            {
              double a2 = sigma_g[g];
              if constexpr (use_pbe_ex)
                ex = pbe_exchange_impl<true>(kappa, n, rs, a2, &dexdrs, &dexda2);
              else
                ex = self->exchange(par, n, rs, a2, &dexdrs, &dexda2);
              if constexpr (use_pbe_corr)
                ec = pbe_correlation_impl<true, false>(
                    n, rs, 0.0, a2, &decdrs, 0, &decda2);
              else
                ec = self->correlation(
                    n, rs, 0.0, a2, 1, 0, &decdrs, 0, &decda2);
              dedsigma_g[g] = n * (dexda2 + decda2);
            }
          else
            {
              if constexpr (use_pbe_ex)
                ex = pbe_exchange_impl<false>(kappa, n, rs, 0.0, &dexdrs, 0);
              else
                ex = self->exchange(par, n, rs, 0.0, &dexdrs, 0);
              if constexpr (use_pbe_corr)
                ec = pbe_correlation_impl<false, false>(
                    n, rs, 0.0, 0.0, &decdrs, 0, 0);
              else
                ec = self->correlation(
                    n, rs, 0.0, 0.0, 0, 0, &decdrs, 0, 0);
            }
          e_g[g] = n * (ex + ec);
          v_g[g] += ex + ec - rs * (dexdrs + decdrs) / 3.0;
        }
    }
  else
    {
      const double* na_g = n_g;
      double* va_g = v_g;
      const double* nb_g = na_g + ng;
      double* vb_g = va_g + ng;

      const double* sigma0_g = 0;
      const double* sigma1_g = 0;
      const double* sigma2_g = 0;
      double* dedsigma0_g = 0;
      double* dedsigma1_g = 0;
      double* dedsigma2_g = 0;

      if constexpr (gga)
        {
          sigma0_g = sigma_g;
          sigma1_g = sigma0_g + ng;
          sigma2_g = sigma1_g + ng;
          dedsigma0_g = dedsigma_g;
          dedsigma1_g = dedsigma0_g + ng;
          dedsigma2_g = dedsigma1_g + ng;
        }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (ng >= 4096)
#endif
      for (npy_intp g = 0; g < ng; g++)
        {
          double na = 2.0 * na_g[g];
          if (na < NMIN)
            na = NMIN;
          double rsa = std::cbrt(C0I / na);
          double nb = 2.0 * nb_g[g];
          if (nb < NMIN)
            nb = NMIN;
          double rsb = std::cbrt(C0I / nb);
          double n = 0.5 * (na + nb);
          double rs = std::cbrt(C0I / n);
          double zeta = 0.5 * (na - nb) / n;
          double dexadrs;
          double dexada2 = 0.0;
          double exa;
          double dexbdrs;
          double dexbda2 = 0.0;
          double exb;
          double decdrs;
          double decdzeta;
          double decda2 = 0.0;
          double ec;
          if constexpr (gga)
            {
              if constexpr (use_pbe_ex)
                {
                  exa = pbe_exchange_impl<true>(
                      kappa, na, rsa, 4.0 * sigma0_g[g], &dexadrs, &dexada2);
                  exb = pbe_exchange_impl<true>(
                      kappa, nb, rsb, 4.0 * sigma2_g[g], &dexbdrs, &dexbda2);
                }
              else
                {
                  exa = self->exchange(
                      par, na, rsa, 4.0 * sigma0_g[g], &dexadrs, &dexada2);
                  exb = self->exchange(
                      par, nb, rsb, 4.0 * sigma2_g[g], &dexbdrs, &dexbda2);
                }
              double a2 = sigma0_g[g] + 2 * sigma1_g[g] + sigma2_g[g];
              if constexpr (use_pbe_corr)
                ec = pbe_correlation_impl<true, true>(
                    n, rs, zeta, a2, &decdrs, &decdzeta, &decda2);
              else
                ec = self->correlation(
                    n, rs, zeta, a2, 1, 1, &decdrs, &decdzeta, &decda2);
              dedsigma0_g[g] = 2 * na * dexada2 + n * decda2;
              dedsigma1_g[g] = 2 * n * decda2;
              dedsigma2_g[g] = 2 * nb * dexbda2 + n * decda2;
            }
          else
            {
              if constexpr (use_pbe_ex)
                {
                  exa = pbe_exchange_impl<false>(
                      kappa, na, rsa, 0.0, &dexadrs, 0);
                  exb = pbe_exchange_impl<false>(
                      kappa, nb, rsb, 0.0, &dexbdrs, 0);
                }
              else
                {
                  exa = self->exchange(par, na, rsa, 0.0, &dexadrs, 0);
                  exb = self->exchange(par, nb, rsb, 0.0, &dexbdrs, 0);
                }
              if constexpr (use_pbe_corr)
                ec = pbe_correlation_impl<false, true>(
                    n, rs, zeta, 0.0, &decdrs, &decdzeta, 0);
              else
                ec = self->correlation(
                    n, rs, zeta, 0.0, 0, 1, &decdrs, &decdzeta, 0);
            }
          e_g[g] = 0.5 * (na * exa + nb * exb) + n * ec;
          va_g[g] += (exa + ec -
                      (rsa * dexadrs + rs * decdrs) / 3.0 -
                      (zeta - 1.0) * decdzeta);
          vb_g[g] += (exb + ec -
                      (rsb * dexbdrs + rs * decdrs) / 3.0 -
                      (zeta + 1.0) * decdzeta);
        }
    }
}

static PyObject*
XCFunctional_calculate(XCFunctionalObject *self, PyObject *args)
{
  PyArrayObject* e_array;
  PyArrayObject* n_array;
  PyArrayObject* v_array;
  PyArrayObject* sigma_array = 0;
  PyArrayObject* dedsigma_array = 0;
  PyArrayObject* tau_array = 0;
  PyArrayObject* dedtau_array = 0;

  if (!PyArg_ParseTuple(args, "OOO|OOOO", &e_array, &n_array, &v_array,
                        &sigma_array, &dedsigma_array, &tau_array, &dedtau_array))
    return NULL;

  npy_intp ng = 1;
  for (int d = 0; d < PyArray_NDIM(e_array); d++)
    ng *= PyArray_DIM(e_array, d);

  xc_parameters* par = &self->par;

  double* e_g = DOUBLEP(e_array);
  const double* n_g = DOUBLEP(n_array);
  double* v_g = DOUBLEP(v_array);

  const double* sigma_g = 0;
  double* dedsigma_g = 0;
  if (par->gga)
    {
      sigma_g = DOUBLEP(sigma_array);
      dedsigma_g = DOUBLEP(dedsigma_array);
    }

#ifndef GPAW_WITHOUT_LIBXC
  const double* tau_g = 0;
  double* dedtau_g = 0;
  if (self->mgga)
    {
      if (ng > INT_MAX)
        {
          PyErr_SetString(PyExc_OverflowError,
                          "grid size exceeds INT_MAX in calc_mgga.");
          return NULL;
        }
      tau_g = DOUBLEP(tau_array);
      dedtau_g = DOUBLEP(dedtau_array);
      int nspin = PyArray_DIM(n_array, 0) == 1 ? 1 : 2;
      calc_mgga(&self->mgga, nspin, (int)ng, n_g, sigma_g, tau_g, e_g, v_g,
                dedsigma_g, dedtau_g);
      Py_RETURN_NONE;
    }
#endif

  const bool is_gga = par->gga;
  const bool is_spinpol = (PyArray_DIM(n_array, 0) != 1);
  const bool is_pbe_ex = (self->exchange == pbe_exchange);
  const bool is_pbe_corr = (self->correlation == pbe_correlation);

  if (!is_spinpol)
    {
      if (!is_gga)
        {
          if (is_pbe_ex && is_pbe_corr)
            xc_calculate_loop<false, false, true, true>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
          else
            xc_calculate_loop<false, false, false, false>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
        }
      else
        {
          if (is_pbe_ex && is_pbe_corr)
            xc_calculate_loop<true, false, true, true>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
          else if (is_pbe_corr)
            xc_calculate_loop<true, false, false, true>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
          else
            xc_calculate_loop<true, false, false, false>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
        }
    }
  else
    {
      if (!is_gga)
        {
          if (is_pbe_ex && is_pbe_corr)
            xc_calculate_loop<false, true, true, true>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
          else
            xc_calculate_loop<false, true, false, false>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
        }
      else
        {
          if (is_pbe_ex && is_pbe_corr)
            xc_calculate_loop<true, true, true, true>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
          else if (is_pbe_corr)
            xc_calculate_loop<true, true, false, true>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
          else
            xc_calculate_loop<true, true, false, false>(
                self, ng, n_g, sigma_g, e_g, v_g, dedsigma_g);
        }
    }
  Py_RETURN_NONE;
}

static PyMethodDef XCFunctional_Methods[] = {
    {"calculate",
     (PyCFunction)XCFunctional_calculate, METH_VARARGS, 0},
    {NULL, NULL, 0, NULL}
};


PyTypeObject XCFunctionalType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "XCFunctional",
    sizeof(XCFunctionalObject),
    0,
    (destructor)XCFunctional_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    "XC object",
    0, 0, 0, 0, 0, 0,
    XCFunctional_Methods
};

PyObject * NewXCFunctionalObject(PyObject *obj, PyObject *args)
{
  int code;
  PyArrayObject* parameters = 0;
  if (!PyArg_ParseTuple(args, "i|O", &code, &parameters))
    return NULL;

  XCFunctionalObject *self = PyObject_NEW(XCFunctionalObject,
                                          &XCFunctionalType);
  if (self == NULL)
    return NULL;

  self->mgga = NULL;

  self->par.gga = 1;
  self->par.kappa = 0.0;

  self->correlation = pbe_correlation;
  self->exchange = pbe_exchange;

  if (code == -1) {
    // LDA
    self->par.gga = 0;
  }
  else if (code == 0) {
    // PBE
    self->par.kappa = 0.804;
  }
  else if (code == 1) {
    // revPBE
    self->par.kappa = 1.245;
  }
  else if (code == 2) {
    // RPBE
    self->exchange = rpbe_exchange;
  }
  else if (code == 14) {
    // PW91
    self->exchange = pw91_exchange;
  }
#ifndef GPAW_WITHOUT_LIBXC
  else if (code == 20 || code == 21 || code == 22) {
    // MGGA
    const int nspin = 1; // a guess, perhaps corrected later in calc_mgga
    init_mgga(&self->mgga,code,nspin);
  }
#endif
  else {
    assert (code == 17);
    // BEEF-vdW
    self->exchange = beefvdw_exchange;
    int n = PyArray_DIM(parameters, 0);
    assert(n <= 110);
    double* p = (double*)PyArray_BYTES(parameters);
    for (int i = 0; i < n; i++)
      self->par.parameters[i] = p[i];
    self->par.nparameters = n / 2;
  }
  return (PyObject*)self;
}

static bool check_f64_carray(PyObject* obj, PyArrayObject** out, int ndim,
                             bool writable)
{
  if (!PyArray_Check(obj)) {
    PyErr_SetString(PyExc_TypeError, "Expected a numpy ndarray.");
    return false;
  }
  PyArrayObject* arr = (PyArrayObject*)obj;
  if (PyArray_TYPE(arr) != NPY_DOUBLE) {
    PyErr_SetString(PyExc_TypeError, "Expected float64 ndarray.");
    return false;
  }
  if (writable ? !PyArray_ISCARRAY(arr) : !PyArray_ISCARRAY_RO(arr)) {
    PyErr_SetString(PyExc_TypeError, "Expected C-contiguous float64 ndarray.");
    return false;
  }
  if (ndim >= 0 && PyArray_NDIM(arr) != ndim) {
    PyErr_SetString(PyExc_ValueError, "Unexpected ndarray dimensionality.");
    return false;
  }
  *out = arr;
  return true;
}

static bool arrays_overlap(PyArrayObject* a, PyArrayObject* b)
{
  if (!a || !b)
    return false;
  npy_intp sa = PyArray_NBYTES(a);
  npy_intp sb = PyArray_NBYTES(b);
  if (sa <= 0 || sb <= 0)
    return false;
  uintptr_t a0 = (uintptr_t)PyArray_BYTES(a);
  uintptr_t a1 = a0 + (uintptr_t)sa;
  uintptr_t b0 = (uintptr_t)PyArray_BYTES(b);
  uintptr_t b1 = b0 + (uintptr_t)sb;
  return (a0 < b1) && (b0 < a1);
}

static bool reject_writable_overlaps(
    PyArrayObject* const* outs, int n_outs,
    PyArrayObject* const* ins, int n_ins,
    const char* errmsg)
{
  for (int i = 0; i < n_outs; i++) {
    PyArrayObject* o = outs[i];
    if (!o)
      continue;
    for (int j = i + 1; j < n_outs; j++) {
      if (arrays_overlap(o, outs[j])) {
        PyErr_SetString(PyExc_ValueError, errmsg);
        return false;
      }
    }
    for (int j = 0; j < n_ins; j++) {
      if (arrays_overlap(o, ins[j])) {
        PyErr_SetString(PyExc_ValueError, errmsg);
        return false;
      }
    }
  }
  return true;
}

static PyObject* paw_gga_radial_deriv_cpu(PyObject* self, PyObject* args)
{
  (void)self;
  PyObject *saLg_obj, *dr_obj, *saLg_LsAG_obj, *deriv_LsAG_obj, *core_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OOOO|O", &saLg_obj, &dr_obj, &saLg_LsAG_obj,
                        &deriv_LsAG_obj, &core_obj))
    return NULL;

  PyArrayObject *saLg_arr, *dr_arr, *out_arr, *deriv_arr, *core_arr = NULL;
  const bool has_core = (core_obj != NULL && core_obj != Py_None);
  if (!check_f64_carray(saLg_obj, &saLg_arr, 4, false) ||
      !check_f64_carray(dr_obj, &dr_arr, 1, false) ||
      !check_f64_carray(saLg_LsAG_obj, &out_arr, 4, true) ||
      !check_f64_carray(deriv_LsAG_obj, &deriv_arr, 4, true))
    return NULL;

  const npy_intp nspins = PyArray_DIM(saLg_arr, 0);
  const npy_intp natoms = PyArray_DIM(saLg_arr, 1);
  const npy_intp nL = PyArray_DIM(saLg_arr, 2);
  const npy_intp nG = PyArray_DIM(saLg_arr, 3);
  if (PyArray_DIM(dr_arr, 0) != nG ||
      PyArray_DIM(out_arr, 0) != nL || PyArray_DIM(out_arr, 1) != nspins ||
      PyArray_DIM(out_arr, 2) != natoms || PyArray_DIM(out_arr, 3) != nG ||
      PyArray_DIM(deriv_arr, 0) != nL || PyArray_DIM(deriv_arr, 1) != nspins ||
      PyArray_DIM(deriv_arr, 2) != natoms || PyArray_DIM(deriv_arr, 3) != nG) {
    PyErr_SetString(PyExc_ValueError,
                    "Shape mismatch in paw_gga_radial_deriv_cpu.");
    return NULL;
  }
  if (nG < 2) {
    PyErr_SetString(PyExc_ValueError, "nradial must be >= 2.");
    return NULL;
  }
  if (has_core) {
    if (!check_f64_carray(core_obj, &core_arr, 2, false))
      return NULL;
    if (PyArray_DIM(core_arr, 0) != nspins || PyArray_DIM(core_arr, 1) != nG) {
      PyErr_SetString(PyExc_ValueError,
                      "core_sg shape mismatch in paw_gga_radial_deriv_cpu.");
      return NULL;
    }
  }
  if (nspins == 0 || natoms == 0 || nL == 0)
    Py_RETURN_NONE;
  {
    PyArrayObject* outs[] = {out_arr, deriv_arr};
    PyArrayObject* ins[] = {saLg_arr, dr_arr, core_arr};
    if (!reject_writable_overlaps(outs, 2, ins, 3,
                                  "Overlapping buffers in paw_gga_radial_deriv_cpu."))
      return NULL;
  }

  const double* GPAW_RESTRICT saLg = DOUBLEP(saLg_arr);
  const double* GPAW_RESTRICT dr = DOUBLEP(dr_arr);
  double* GPAW_RESTRICT out = DOUBLEP(out_arr);
  double* GPAW_RESTRICT deriv = DOUBLEP(deriv_arr);
  const double* GPAW_RESTRICT core = core_arr ? DOUBLEP(core_arr) : NULL;

  const npy_intp nSA = nspins * natoms;
  const npy_intp nrows = nSA * nL;
  const double inv_dr0 = 1.0 / dr[0];
  const double inv_dr_last = 1.0 / dr[nG - 1];

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nrows * nG >= 16384)
#endif
  for (npy_intp row = 0; row < nrows; row++) {
    const npy_intp l = row / nSA;
    const npy_intp sa = row - l * nSA;
    const npy_intp s = sa / natoms;
    const double* GPAW_RESTRICT v_in = saLg + (sa * nL + l) * nG;
    double* GPAW_RESTRICT v_out = out + row * nG;
    double* GPAW_RESTRICT d = deriv + row * nG;
    if (core && l == 0) {
      const double* GPAW_RESTRICT c_row = core + s * nG;
#ifdef _OPENMP
#pragma omp simd
#endif
      for (npy_intp g = 0; g < nG; g++)
        v_out[g] = v_in[g] + c_row[g];
    } else {
      std::memcpy(v_out, v_in, (size_t)nG * sizeof(double));
    }
    d[0] = (v_out[1] - v_out[0]) * inv_dr0;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (npy_intp g = 1; g < nG - 1; g++)
      d[g] = 0.5 * (v_out[g + 1] - v_out[g - 1]) / dr[g];
    d[nG - 1] = (v_out[nG - 1] - v_out[nG - 2]) * inv_dr_last;
  }
  Py_RETURN_NONE;
}

static PyObject* paw_gga_forward_cpu(PyObject* self, PyObject* args)
{
  (void)self;
  PyObject *dt_obj, *rad_obj, *ir2_obj, *dens_obj, *sig_obj;
  PyObject *tau_obj = Py_None, *tauc_obj = Py_None;
  Py_ssize_t nangular_in, ncart_in;
  if (!PyArg_ParseTuple(args, "OOOOOnn|OO",
                        &dt_obj, &rad_obj, &ir2_obj, &dens_obj, &sig_obj,
                        &nangular_in, &ncart_in, &tau_obj, &tauc_obj))
    return NULL;

  PyArrayObject *dt_arr, *rad_arr, *ir2_arr, *dens_arr, *sig_arr;
  PyArrayObject *tau_arr = NULL, *tauc_arr = NULL;
  if (!check_f64_carray(dt_obj, &dt_arr, 4, false) ||
      !check_f64_carray(rad_obj, &rad_arr, 4, false) ||
      !check_f64_carray(ir2_obj, &ir2_arr, 1, false) ||
      !check_f64_carray(dens_obj, &dens_arr, 2, true) ||
      !check_f64_carray(sig_obj, &sig_arr, 2, true))
    return NULL;

  // dt_arr: (nNV, nspins, natoms, nG), rad_arr: (nN, nspins, natoms, nG)
  const npy_intp nN = PyArray_DIM(rad_arr, 0);
  const npy_intp nspins = PyArray_DIM(rad_arr, 1);
  const npy_intp natoms = PyArray_DIM(rad_arr, 2);
  const npy_intp nG = PyArray_DIM(rad_arr, 3);
  const npy_intp nC = (npy_intp)ncart_in;
  if ((nspins != 1 && nspins != 2) || nN != (npy_intp)nangular_in || nC < 1) {
    PyErr_SetString(PyExc_ValueError, "Invalid dimensions in paw_gga_forward_cpu.");
    return NULL;
  }
  const npy_intp nNV = (1 + nC) * nN;
  const npy_intp nang_rad = natoms * nN * nG;
  const npy_intp nsig = (nspins == 1) ? 1 : 3;
  if (PyArray_DIM(dt_arr, 0) != nNV || PyArray_DIM(dt_arr, 1) != nspins ||
      PyArray_DIM(dt_arr, 2) != natoms || PyArray_DIM(dt_arr, 3) != nG ||
      PyArray_DIM(ir2_arr, 0) != nG ||
      PyArray_DIM(dens_arr, 0) != nspins || PyArray_DIM(dens_arr, 1) != nang_rad ||
      PyArray_DIM(sig_arr, 0) != nsig || PyArray_DIM(sig_arr, 1) != nang_rad) {
    PyErr_SetString(PyExc_ValueError, "Shape mismatch in paw_gga_forward_cpu.");
    return NULL;
  }

  const bool has_tau = (tau_obj != NULL && tau_obj != Py_None &&
                        tauc_obj != NULL && tauc_obj != Py_None);
  if (has_tau) {
    if (!check_f64_carray(tau_obj, &tau_arr, 4, true) ||
        !check_f64_carray(tauc_obj, &tauc_arr, 1, false))
      return NULL;
    if (PyArray_DIM(tau_arr, 0) != nspins || PyArray_DIM(tau_arr, 1) != natoms ||
        PyArray_DIM(tau_arr, 2) != nN || PyArray_DIM(tau_arr, 3) != nG ||
        PyArray_DIM(tauc_arr, 0) != nG) {
      PyErr_SetString(PyExc_ValueError, "tau shape mismatch in paw_gga_forward_cpu.");
      return NULL;
    }
  }
  if (natoms == 0 || nN == 0 || nG == 0)
    Py_RETURN_NONE;
  {
    PyArrayObject* outs[] = {dens_arr, sig_arr, tau_arr};
    PyArrayObject* ins[] = {dt_arr, rad_arr, ir2_arr, tauc_arr};
    if (!reject_writable_overlaps(outs, 3, ins, 4,
                                  "Overlapping buffers in paw_gga_forward_cpu."))
      return NULL;
  }

  const double* GPAW_RESTRICT dt = DOUBLEP(dt_arr);
  const double* GPAW_RESTRICT rad = DOUBLEP(rad_arr);
  const double* GPAW_RESTRICT ir2 = DOUBLEP(ir2_arr);
  double* GPAW_RESTRICT dens = DOUBLEP(dens_arr);
  double* GPAW_RESTRICT sig = DOUBLEP(sig_arr);
  double* GPAW_RESTRICT tau = tau_arr ? DOUBLEP(tau_arr) : NULL;
  const double* GPAW_RESTRICT tauc = tauc_arr ? DOUBLEP(tauc_arr) : NULL;

  const npy_intp nSAG = nspins * natoms * nG;
  const npy_intp nAG = natoms * nG;
  const npy_intp nAN = natoms * nN;
  const npy_intp spin_ang = nAN * nG;

  if (nspins == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (spin_ang >= 16384)
#endif
    for (npy_intp an = 0; an < nAN; an++) {
      const npy_intp a = an / nN;
      const npy_intp n = an - a * nN;
      const npy_intp sa_g = a * nG;
      const double* GPAW_RESTRICT d_src = dt + n * nSAG + sa_g;
      const double* GPAW_RESTRICT r_src = rad + n * nSAG + sa_g;
      const npy_intp t_row0 = nN + n * nC;
      double* GPAW_RESTRICT d_dst = dens + an * nG;
      double* GPAW_RESTRICT s_dst = sig + an * nG;
      double* GPAW_RESTRICT tau_dst = tau ? (tau + an * nG) : NULL;

      if (nC == 3) {
        const double* GPAW_RESTRICT t0 = dt + (t_row0 + 0) * nSAG + sa_g;
        const double* GPAW_RESTRICT t1 = dt + (t_row0 + 1) * nSAG + sa_g;
        const double* GPAW_RESTRICT t2 = dt + (t_row0 + 2) * nSAG + sa_g;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (npy_intp g = 0; g < nG; g++) {
          d_dst[g] = d_src[g];
          const double r = r_src[g];
          const double tt = t0[g] * t0[g] + t1[g] * t1[g] + t2[g] * t2[g];
          s_dst[g] = r * r + tt * ir2[g];
          if (tau_dst)
            tau_dst[g] += tauc[g];
        }
      } else {
        for (npy_intp g = 0; g < nG; g++) {
          d_dst[g] = d_src[g];
          double tt = 0.0;
          for (npy_intp v = 0; v < nC; v++) {
            const double tv = dt[(t_row0 + v) * nSAG + sa_g + g];
            tt += tv * tv;
          }
          const double r = r_src[g];
          s_dst[g] = r * r + tt * ir2[g];
          if (tau_dst)
            tau_dst[g] += tauc[g];
        }
      }
    }
  } else {
    double* GPAW_RESTRICT dens0 = dens;
    double* GPAW_RESTRICT dens1 = dens + spin_ang;
    double* GPAW_RESTRICT saa = sig;
    double* GPAW_RESTRICT sab = sig + spin_ang;
    double* GPAW_RESTRICT sbb = sig + 2 * spin_ang;
    double* GPAW_RESTRICT tau0 = tau ? tau : NULL;
    double* GPAW_RESTRICT tau1 = tau ? (tau + spin_ang) : NULL;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (spin_ang >= 8192)
#endif
    for (npy_intp an = 0; an < nAN; an++) {
      const npy_intp a = an / nN;
      const npy_intp n = an - a * nN;
      const npy_intp s0_g = a * nG;
      const npy_intp s1_g = nAG + a * nG;
      const npy_intp ang_off = an * nG;
      const npy_intp t_row0 = nN + n * nC;

      const double* GPAW_RESTRICT da_src = dt + n * nSAG + s0_g;
      const double* GPAW_RESTRICT db_src = dt + n * nSAG + s1_g;
      const double* GPAW_RESTRICT ra = rad + n * nSAG + s0_g;
      const double* GPAW_RESTRICT rb = rad + n * nSAG + s1_g;
      double* GPAW_RESTRICT da_dst = dens0 + ang_off;
      double* GPAW_RESTRICT db_dst = dens1 + ang_off;
      double* GPAW_RESTRICT saa_d = saa + ang_off;
      double* GPAW_RESTRICT sab_d = sab + ang_off;
      double* GPAW_RESTRICT sbb_d = sbb + ang_off;
      double* GPAW_RESTRICT tau_a = tau0 ? (tau0 + ang_off) : NULL;
      double* GPAW_RESTRICT tau_b = tau1 ? (tau1 + ang_off) : NULL;

      if (nC == 3) {
        const double* GPAW_RESTRICT ta0 = dt + (t_row0 + 0) * nSAG + s0_g;
        const double* GPAW_RESTRICT ta1 = dt + (t_row0 + 1) * nSAG + s0_g;
        const double* GPAW_RESTRICT ta2 = dt + (t_row0 + 2) * nSAG + s0_g;
        const double* GPAW_RESTRICT tb0 = dt + (t_row0 + 0) * nSAG + s1_g;
        const double* GPAW_RESTRICT tb1 = dt + (t_row0 + 1) * nSAG + s1_g;
        const double* GPAW_RESTRICT tb2 = dt + (t_row0 + 2) * nSAG + s1_g;
#ifdef _OPENMP
#pragma omp simd
#endif
        for (npy_intp g = 0; g < nG; g++) {
          da_dst[g] = da_src[g];
          db_dst[g] = db_src[g];
          const double rav = ra[g];
          const double rbv = rb[g];
          const double ta2v = ta0[g] * ta0[g] + ta1[g] * ta1[g] + ta2[g] * ta2[g];
          const double tabv = ta0[g] * tb0[g] + ta1[g] * tb1[g] + ta2[g] * tb2[g];
          const double tb2v = tb0[g] * tb0[g] + tb1[g] * tb1[g] + tb2[g] * tb2[g];
          const double ir2v = ir2[g];
          saa_d[g] = rav * rav + ta2v * ir2v;
          sab_d[g] = rav * rbv + tabv * ir2v;
          sbb_d[g] = rbv * rbv + tb2v * ir2v;
          if (tau_a) {
            const double tc = tauc[g];
            tau_a[g] += tc;
            tau_b[g] += tc;
          }
        }
      } else {
        for (npy_intp g = 0; g < nG; g++) {
          da_dst[g] = da_src[g];
          db_dst[g] = db_src[g];
          double ta2v = 0.0, tabv = 0.0, tb2v = 0.0;
          for (npy_intp v = 0; v < nC; v++) {
            const double av = dt[(t_row0 + v) * nSAG + s0_g + g];
            const double bv = dt[(t_row0 + v) * nSAG + s1_g + g];
            ta2v += av * av;
            tabv += av * bv;
            tb2v += bv * bv;
          }
          const double rav = ra[g];
          const double rbv = rb[g];
          const double ir2v = ir2[g];
          saa_d[g] = rav * rav + ta2v * ir2v;
          sab_d[g] = rav * rbv + tabv * ir2v;
          sbb_d[g] = rbv * rbv + tb2v * ir2v;
          if (tau_a) {
            const double tc = tauc[g];
            tau_a[g] += tc;
            tau_b[g] += tc;
          }
        }
      }
    }
  }
  Py_RETURN_NONE;
}

static PyObject* paw_gga_backward_cpu(PyObject* self, PyObject* args)
{
  (void)self;
  PyObject *enr_obj, *pot_obj, *dsig_obj, *quad_obj, *ir2_obj;
  PyObject *rad_obj, *dt_obj, *ddt_obj, *drad_obj, *ena_obj;
  PyObject *dtau_in_obj = Py_None, *dtau_out_obj = Py_None;
  Py_ssize_t nangular_in, ncart_in;
  if (!PyArg_ParseTuple(
          args, "OOOOOOOOOOnn|OO",
          &enr_obj, &pot_obj, &dsig_obj, &quad_obj, &ir2_obj,
          &rad_obj, &dt_obj, &ddt_obj, &drad_obj, &ena_obj,
          &nangular_in, &ncart_in, &dtau_in_obj, &dtau_out_obj))
    return NULL;

  PyArrayObject *enr_arr, *pot_arr, *dsig_arr, *quad_arr, *ir2_arr;
  PyArrayObject *rad_arr, *dt_arr, *ddt_arr, *drad_arr, *ena_arr;
  PyArrayObject *dtau_in_arr = NULL, *dtau_out_arr = NULL;
  if (!check_f64_carray(enr_obj, &enr_arr, 1, false) ||
      !check_f64_carray(pot_obj, &pot_arr, 2, false) ||
      !check_f64_carray(dsig_obj, &dsig_arr, 2, false) ||
      !check_f64_carray(quad_obj, &quad_arr, 2, false) ||
      !check_f64_carray(ir2_obj, &ir2_arr, 1, false) ||
      !check_f64_carray(rad_obj, &rad_arr, 4, false) ||
      !check_f64_carray(dt_obj, &dt_arr, 4, false) ||
      !check_f64_carray(ddt_obj, &ddt_arr, 4, true) ||
      !check_f64_carray(drad_obj, &drad_arr, 4, true) ||
      !check_f64_carray(ena_obj, &ena_arr, 1, true))
    return NULL;

  // rad_arr: (nN, nspins, natoms, nG), dt_arr: (nNV, nspins, natoms, nG)
  const npy_intp nN = PyArray_DIM(rad_arr, 0);
  const npy_intp nspins = PyArray_DIM(rad_arr, 1);
  const npy_intp natoms = PyArray_DIM(rad_arr, 2);
  const npy_intp nG = PyArray_DIM(rad_arr, 3);
  const npy_intp nC = (npy_intp)ncart_in;
  if ((nspins != 1 && nspins != 2) || nN != (npy_intp)nangular_in || nC < 1) {
    PyErr_SetString(PyExc_ValueError, "Invalid dimensions in paw_gga_backward_cpu.");
    return NULL;
  }
  const npy_intp nNV = (1 + nC) * nN;
  const npy_intp nang_rad = natoms * nN * nG;
  const npy_intp nsig = (nspins == 1) ? 1 : 3;
  if (PyArray_DIM(enr_arr, 0) != nang_rad ||
      PyArray_DIM(pot_arr, 0) != nspins || PyArray_DIM(pot_arr, 1) != nang_rad ||
      PyArray_DIM(dsig_arr, 0) != nsig || PyArray_DIM(dsig_arr, 1) != nang_rad ||
      PyArray_DIM(quad_arr, 0) != nN || PyArray_DIM(quad_arr, 1) != nG ||
      PyArray_DIM(ir2_arr, 0) != nG ||
      PyArray_DIM(dt_arr, 0) != nNV || PyArray_DIM(dt_arr, 1) != nspins ||
      PyArray_DIM(dt_arr, 2) != natoms || PyArray_DIM(dt_arr, 3) != nG ||
      PyArray_DIM(ddt_arr, 0) != nNV || PyArray_DIM(ddt_arr, 1) != nspins ||
      PyArray_DIM(ddt_arr, 2) != natoms || PyArray_DIM(ddt_arr, 3) != nG ||
      PyArray_DIM(drad_arr, 0) != nN || PyArray_DIM(drad_arr, 1) != nspins ||
      PyArray_DIM(drad_arr, 2) != natoms || PyArray_DIM(drad_arr, 3) != nG ||
      PyArray_DIM(ena_arr, 0) != natoms ||
      PyArray_DATA(ddt_arr) == PyArray_DATA(dt_arr) ||
      PyArray_DATA(drad_arr) == PyArray_DATA(rad_arr)) {
    PyErr_SetString(PyExc_ValueError, "Shape/alias error in paw_gga_backward_cpu.");
    return NULL;
  }

  const bool has_tau = (dtau_in_obj != NULL && dtau_in_obj != Py_None &&
                        dtau_out_obj != NULL && dtau_out_obj != Py_None);
  if (has_tau) {
    if (!check_f64_carray(dtau_in_obj, &dtau_in_arr, 2, false) ||
        !check_f64_carray(dtau_out_obj, &dtau_out_arr, 4, true))
      return NULL;
    if (PyArray_DIM(dtau_in_arr, 0) != nspins ||
        PyArray_DIM(dtau_in_arr, 1) != nang_rad ||
        PyArray_DIM(dtau_out_arr, 0) != nspins ||
        PyArray_DIM(dtau_out_arr, 1) != natoms ||
        PyArray_DIM(dtau_out_arr, 2) != nN ||
        PyArray_DIM(dtau_out_arr, 3) != nG) {
      PyErr_SetString(PyExc_ValueError, "tau shape mismatch in paw_gga_backward_cpu.");
      return NULL;
    }
  }
  if (natoms == 0)
    Py_RETURN_NONE;
  {
    PyArrayObject* outs[] = {ddt_arr, drad_arr, ena_arr, dtau_out_arr};
    PyArrayObject* ins[] = {enr_arr, pot_arr, dsig_arr, quad_arr, ir2_arr,
                            rad_arr, dt_arr, dtau_in_arr};
    if (!reject_writable_overlaps(outs, 4, ins, 8,
                                  "Shape/alias error in paw_gga_backward_cpu."))
      return NULL;
  }

  const double* GPAW_RESTRICT enr = DOUBLEP(enr_arr);
  const double* GPAW_RESTRICT pot = DOUBLEP(pot_arr);
  const double* GPAW_RESTRICT dsig = DOUBLEP(dsig_arr);
  const double* GPAW_RESTRICT quad = DOUBLEP(quad_arr);
  const double* GPAW_RESTRICT ir2 = DOUBLEP(ir2_arr);
  const double* GPAW_RESTRICT rad = DOUBLEP(rad_arr);
  const double* GPAW_RESTRICT dt = DOUBLEP(dt_arr);
  double* GPAW_RESTRICT ddt = DOUBLEP(ddt_arr);
  double* GPAW_RESTRICT drad = DOUBLEP(drad_arr);
  double* GPAW_RESTRICT ena = DOUBLEP(ena_arr);
  const double* GPAW_RESTRICT dtau_in = dtau_in_arr ? DOUBLEP(dtau_in_arr) : NULL;
  double* GPAW_RESTRICT dtau_out = dtau_out_arr ? DOUBLEP(dtau_out_arr) : NULL;

  const npy_intp nSAG = nspins * natoms * nG;
  const npy_intp nAG = natoms * nG;
  const npy_intp spin_ang = natoms * nN * nG;

  if (nspins == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (natoms > 1 && spin_ang >= 16384)
#endif
    for (npy_intp a = 0; a < natoms; a++) {
      double e_sum = 0.0;
      const npy_intp sa_g = a * nG;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:e_sum) schedule(static) if (natoms == 1 && nN * nG >= 16384)
#endif
      for (npy_intp n = 0; n < nN; n++) {
        const npy_intp ang_off = (a * nN + n) * nG;
        const npy_intp t_row0 = nN + n * nC;
        const double* GPAW_RESTRICT q_row = quad + n * nG;
        const double* GPAW_RESTRICT e_row = enr + ang_off;
        const double* GPAW_RESTRICT p_row = pot + ang_off;
        const double* GPAW_RESTRICT ds_row = dsig + ang_off;
        const double* GPAW_RESTRICT r_row = rad + n * nSAG + sa_g;
        double* GPAW_RESTRICT dd_row = ddt + n * nSAG + sa_g;
        double* GPAW_RESTRICT dr_row = drad + n * nSAG + sa_g;
        const double* GPAW_RESTRICT dti_row = dtau_in ? (dtau_in + ang_off) : NULL;
        double* GPAW_RESTRICT dto_row = dtau_out ? (dtau_out + ang_off) : NULL;

        if (nC == 3) {
          const double* GPAW_RESTRICT t0 = dt + (t_row0 + 0) * nSAG + sa_g;
          const double* GPAW_RESTRICT t1 = dt + (t_row0 + 1) * nSAG + sa_g;
          const double* GPAW_RESTRICT t2 = dt + (t_row0 + 2) * nSAG + sa_g;
          double* GPAW_RESTRICT dt0 = ddt + (t_row0 + 0) * nSAG + sa_g;
          double* GPAW_RESTRICT dt1 = ddt + (t_row0 + 1) * nSAG + sa_g;
          double* GPAW_RESTRICT dt2 = ddt + (t_row0 + 2) * nSAG + sa_g;
          double es_n = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+:es_n)
#endif
          for (npy_intp g = 0; g < nG; g++) {
            const double q = q_row[g];
            es_n += e_row[g] * q;
            dd_row[g] = p_row[g] * q;
            const double ds2 = 2.0 * ds_row[g] * q;
            const double ds2_r2 = ds2 * ir2[g];
            dr_row[g] = ds2 * r_row[g];
            dt0[g] = ds2_r2 * t0[g];
            dt1[g] = ds2_r2 * t1[g];
            dt2[g] = ds2_r2 * t2[g];
            if (dto_row)
              dto_row[g] = dti_row[g] * q;
          }
          e_sum += es_n;
        } else {
          double es_n = 0.0;
          for (npy_intp g = 0; g < nG; g++) {
            const double q = q_row[g];
            es_n += e_row[g] * q;
            dd_row[g] = p_row[g] * q;
            const double ds2 = 2.0 * ds_row[g] * q;
            const double ds2_r2 = ds2 * ir2[g];
            dr_row[g] = ds2 * r_row[g];
            for (npy_intp v = 0; v < nC; v++)
              ddt[(t_row0 + v) * nSAG + sa_g + g] =
                  ds2_r2 * dt[(t_row0 + v) * nSAG + sa_g + g];
            if (dto_row)
              dto_row[g] = dti_row[g] * q;
          }
          e_sum += es_n;
        }
      }
      ena[a] = e_sum;
    }
  } else {
    const double* GPAW_RESTRICT pot0 = pot;
    const double* GPAW_RESTRICT pot1 = pot + spin_ang;
    const double* GPAW_RESTRICT d_aa = dsig;
    const double* GPAW_RESTRICT d_ab = dsig + spin_ang;
    const double* GPAW_RESTRICT d_bb = dsig + 2 * spin_ang;
    const double* GPAW_RESTRICT dti0 = dtau_in ? dtau_in : NULL;
    const double* GPAW_RESTRICT dti1 = dtau_in ? (dtau_in + spin_ang) : NULL;
    double* GPAW_RESTRICT dto0 = dtau_out ? dtau_out : NULL;
    double* GPAW_RESTRICT dto1 = dtau_out ? (dtau_out + spin_ang) : NULL;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (natoms > 1 && spin_ang >= 8192)
#endif
    for (npy_intp a = 0; a < natoms; a++) {
      double e_sum = 0.0;
      const npy_intp s0_g = a * nG;
      const npy_intp s1_g = nAG + a * nG;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:e_sum) schedule(static) if (natoms == 1 && nN * nG >= 8192)
#endif
      for (npy_intp n = 0; n < nN; n++) {
        const npy_intp ang_off = (a * nN + n) * nG;
        const npy_intp t_row0 = nN + n * nC;
        const double* GPAW_RESTRICT q_row = quad + n * nG;
        const double* GPAW_RESTRICT e_row = enr + ang_off;
        const double* GPAW_RESTRICT pa_row = pot0 + ang_off;
        const double* GPAW_RESTRICT pb_row = pot1 + ang_off;
        const double* GPAW_RESTRICT daa_row = d_aa + ang_off;
        const double* GPAW_RESTRICT dab_row = d_ab + ang_off;
        const double* GPAW_RESTRICT dbb_row = d_bb + ang_off;
        const double* GPAW_RESTRICT ra_row = rad + n * nSAG + s0_g;
        const double* GPAW_RESTRICT rb_row = rad + n * nSAG + s1_g;
        double* GPAW_RESTRICT dda_row = ddt + n * nSAG + s0_g;
        double* GPAW_RESTRICT ddb_row = ddt + n * nSAG + s1_g;
        double* GPAW_RESTRICT dra_row = drad + n * nSAG + s0_g;
        double* GPAW_RESTRICT drb_row = drad + n * nSAG + s1_g;
        const double* GPAW_RESTRICT dtia = dti0 ? (dti0 + ang_off) : NULL;
        const double* GPAW_RESTRICT dtib = dti1 ? (dti1 + ang_off) : NULL;
        double* GPAW_RESTRICT dtoa = dto0 ? (dto0 + ang_off) : NULL;
        double* GPAW_RESTRICT dtob = dto1 ? (dto1 + ang_off) : NULL;

        if (nC == 3) {
          const double* GPAW_RESTRICT ta0 = dt + (t_row0 + 0) * nSAG + s0_g;
          const double* GPAW_RESTRICT ta1 = dt + (t_row0 + 1) * nSAG + s0_g;
          const double* GPAW_RESTRICT ta2 = dt + (t_row0 + 2) * nSAG + s0_g;
          const double* GPAW_RESTRICT tb0 = dt + (t_row0 + 0) * nSAG + s1_g;
          const double* GPAW_RESTRICT tb1 = dt + (t_row0 + 1) * nSAG + s1_g;
          const double* GPAW_RESTRICT tb2 = dt + (t_row0 + 2) * nSAG + s1_g;
          double* GPAW_RESTRICT dta0 = ddt + (t_row0 + 0) * nSAG + s0_g;
          double* GPAW_RESTRICT dta1 = ddt + (t_row0 + 1) * nSAG + s0_g;
          double* GPAW_RESTRICT dta2 = ddt + (t_row0 + 2) * nSAG + s0_g;
          double* GPAW_RESTRICT dtb0 = ddt + (t_row0 + 0) * nSAG + s1_g;
          double* GPAW_RESTRICT dtb1 = ddt + (t_row0 + 1) * nSAG + s1_g;
          double* GPAW_RESTRICT dtb2 = ddt + (t_row0 + 2) * nSAG + s1_g;
          double es_n = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+:es_n)
#endif
          for (npy_intp g = 0; g < nG; g++) {
            const double q = q_row[g];
            es_n += e_row[g] * q;
            dda_row[g] = pa_row[g] * q;
            ddb_row[g] = pb_row[g] * q;
            const double daa = daa_row[g] * q;
            const double dab = dab_row[g] * q;
            const double dbb = dbb_row[g] * q;
            const double rav = ra_row[g];
            const double rbv = rb_row[g];
            dra_row[g] = 2.0 * daa * rav + dab * rbv;
            drb_row[g] = 2.0 * dbb * rbv + dab * rav;
            const double ir2v = ir2[g];
            const double daa2 = 2.0 * daa * ir2v;
            const double dab_r = dab * ir2v;
            const double dbb2 = 2.0 * dbb * ir2v;
            dta0[g] = daa2 * ta0[g] + dab_r * tb0[g];
            dta1[g] = daa2 * ta1[g] + dab_r * tb1[g];
            dta2[g] = daa2 * ta2[g] + dab_r * tb2[g];
            dtb0[g] = dbb2 * tb0[g] + dab_r * ta0[g];
            dtb1[g] = dbb2 * tb1[g] + dab_r * ta1[g];
            dtb2[g] = dbb2 * tb2[g] + dab_r * ta2[g];
            if (dtoa) {
              dtoa[g] = dtia[g] * q;
              dtob[g] = dtib[g] * q;
            }
          }
          e_sum += es_n;
        } else {
          double es_n = 0.0;
          for (npy_intp g = 0; g < nG; g++) {
            const double q = q_row[g];
            es_n += e_row[g] * q;
            dda_row[g] = pa_row[g] * q;
            ddb_row[g] = pb_row[g] * q;
            const double daa = daa_row[g] * q;
            const double dab = dab_row[g] * q;
            const double dbb = dbb_row[g] * q;
            const double rav = ra_row[g];
            const double rbv = rb_row[g];
            dra_row[g] = 2.0 * daa * rav + dab * rbv;
            drb_row[g] = 2.0 * dbb * rbv + dab * rav;
            const double ir2v = ir2[g];
            const double daa2 = 2.0 * daa * ir2v;
            const double dab_r = dab * ir2v;
            const double dbb2 = 2.0 * dbb * ir2v;
            for (npy_intp v = 0; v < nC; v++) {
              const double tav = dt[(t_row0 + v) * nSAG + s0_g + g];
              const double tbv = dt[(t_row0 + v) * nSAG + s1_g + g];
              ddt[(t_row0 + v) * nSAG + s0_g + g] = daa2 * tav + dab_r * tbv;
              ddt[(t_row0 + v) * nSAG + s1_g + g] = dbb2 * tbv + dab_r * tav;
            }
            if (dtoa) {
              dtoa[g] = dtia[g] * q;
              dtob[g] = dtib[g] * q;
            }
          }
          e_sum += es_n;
        }
      }
      ena[a] = e_sum;
    }
  }
  Py_RETURN_NONE;
}

static PyObject* paw_radial_deriv_backward_cpu(PyObject* self, PyObject* args)
{
  (void)self;
  PyObject *dderiv_obj, *dsaLg_LsAG_obj, *dr_obj, *dsaLg_obj;
  if (!PyArg_ParseTuple(args, "OOOO", &dderiv_obj, &dsaLg_LsAG_obj,
                        &dr_obj, &dsaLg_obj))
    return NULL;

  PyArrayObject *dderiv_arr, *src_arr, *dr_arr, *dsaLg_arr;
  if (!check_f64_carray(dderiv_obj, &dderiv_arr, 4, false) ||
      !check_f64_carray(dsaLg_LsAG_obj, &src_arr, 4, false) ||
      !check_f64_carray(dr_obj, &dr_arr, 1, false) ||
      !check_f64_carray(dsaLg_obj, &dsaLg_arr, 4, true))
    return NULL;

  const npy_intp nL = PyArray_DIM(dderiv_arr, 0);
  const npy_intp nspins = PyArray_DIM(dderiv_arr, 1);
  const npy_intp natoms = PyArray_DIM(dderiv_arr, 2);
  const npy_intp nG = PyArray_DIM(dderiv_arr, 3);
  if (PyArray_DIM(src_arr, 0) != nL || PyArray_DIM(src_arr, 1) != nspins ||
      PyArray_DIM(src_arr, 2) != natoms || PyArray_DIM(src_arr, 3) != nG ||
      PyArray_DIM(dr_arr, 0) != nG ||
      PyArray_DIM(dsaLg_arr, 0) != nspins ||
      PyArray_DIM(dsaLg_arr, 1) != natoms ||
      PyArray_DIM(dsaLg_arr, 2) != nL ||
      PyArray_DIM(dsaLg_arr, 3) != nG ||
      PyArray_DATA(dderiv_arr) == PyArray_DATA(dsaLg_arr)) {
    PyErr_SetString(PyExc_ValueError,
                    "Shape/alias mismatch in paw_radial_deriv_backward_cpu.");
    return NULL;
  }
  if (nG < 2) {
    PyErr_SetString(PyExc_ValueError, "nradial must be >= 2.");
    return NULL;
  }
  if (nspins == 0 || natoms == 0 || nL == 0)
    Py_RETURN_NONE;
  {
    PyArrayObject* outs[] = {dsaLg_arr};
    PyArrayObject* ins[] = {dderiv_arr, src_arr, dr_arr};
    if (!reject_writable_overlaps(outs, 1, ins, 3,
                                  "Shape/alias mismatch in paw_radial_deriv_backward_cpu."))
      return NULL;
  }

  const double* GPAW_RESTRICT dderiv = DOUBLEP(dderiv_arr);
  const double* GPAW_RESTRICT src_arr_p = DOUBLEP(src_arr);
  const double* GPAW_RESTRICT dr = DOUBLEP(dr_arr);
  double* GPAW_RESTRICT dsaLg = DOUBLEP(dsaLg_arr);

  const npy_intp nSA = nspins * natoms;
  const npy_intp nrows = nSA * nL;
  const double inv_dr0 = 1.0 / dr[0];
  const double inv_dr_last = 1.0 / dr[nG - 1];

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nrows * nG >= 16384)
#endif
  for (npy_intp row = 0; row < nrows; row++) {
    const npy_intp l = row / nSA;
    const npy_intp sa = row - l * nSA;
    const double* GPAW_RESTRICT d = dderiv + row * nG;
    const double* GPAW_RESTRICT src = src_arr_p + row * nG;
    double* GPAW_RESTRICT out = dsaLg + (sa * nL + l) * nG;
    if (nG == 2) {
      const double t = d[0] * inv_dr0 + d[1] * inv_dr_last;
      out[0] = src[0] - t;
      out[1] = src[1] + t;
    } else if (nG == 3) {
      const double f = d[0] * inv_dr0;
      const double c = 0.5 * d[1] / dr[1];
      const double b = d[2] * inv_dr_last;
      out[0] = src[0] - (f + c);
      out[1] = src[1] + (f - b);
      out[2] = src[2] + (c + b);
    } else {
      out[0] = src[0] - (d[0] * inv_dr0 + 0.5 * d[1] / dr[1]);
      out[1] = src[1] + (d[0] * inv_dr0 - 0.5 * d[2] / dr[2]);
#ifdef _OPENMP
#pragma omp simd
#endif
      for (npy_intp g = 2; g < nG - 2; g++) {
        out[g] = src[g] + 0.5 * (d[g - 1] / dr[g - 1] - d[g + 1] / dr[g + 1]);
      }
      out[nG - 2] = src[nG - 2] + (0.5 * d[nG - 3] / dr[nG - 3] - d[nG - 1] * inv_dr_last);
      out[nG - 1] = src[nG - 1] + (0.5 * d[nG - 2] / dr[nG - 2] + d[nG - 1] * inv_dr_last);
    }
  }
  Py_RETURN_NONE;
}

static PyMethodDef paw_xc_methods[] = {
    {"paw_gga_radial_deriv_cpu", paw_gga_radial_deriv_cpu, METH_VARARGS, NULL},
    {"paw_gga_forward_cpu", paw_gga_forward_cpu, METH_VARARGS, NULL},
    {"paw_gga_backward_cpu", paw_gga_backward_cpu, METH_VARARGS, NULL},
    {"paw_radial_deriv_backward_cpu", paw_radial_deriv_backward_cpu, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

bool bind_paw_xc_extras(PyObject* m)
{
  return PyModule_AddFunctions(m, paw_xc_methods) == 0;
}
