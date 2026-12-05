#include "python_utils.h"
#include "array.h"
#include "extensions.h"
#include <cstdlib>
#include <cmath>

template <typename T>
bool _pw_insert(npy_intp nG,
                npy_intp nQ,
                const T* c_G,
                const npy_int32* Q_G,
                double scale,
                T* tmp_Q)
// Does the same as these two lines of Python:
//
//     tmp_Q[:] = 0.0
//     tmp_Q.ravel()[Q_G] = c_G * scale
{
    for (npy_intp G = 0; G < nG; G++) {
        npy_intp Q2 = (npy_intp)Q_G[G];
        npy_intp prev = (G > 0) ? (npy_intp)Q_G[G - 1] : -1;
        if (Q2 < 0 || Q2 >= nQ || Q2 <= prev)
            return false;
    }
    using Real = typename T::value_type;
    const Real s = static_cast<Real>(scale);
    npy_intp Q1 = 0;
    for (npy_intp G = 0; G < nG; G++) {
        npy_intp Q2 = (npy_intp)Q_G[G];
        for (; Q1 < Q2; Q1++)
            tmp_Q[Q1] = T(0.0, 0.0);
        tmp_Q[Q1++] = c_G[G] * s;
    }
    for (; Q1 < nQ; Q1++)
        tmp_Q[Q1] = T(0.0, 0.0);
    return true;
}

PyObject *pw_insert(PyObject *self, PyObject *args)
// Python wrapper
{
    PyArrayObject *c_G_obj, *Q_G_obj, *tmp_Q_obj;
    double scale;

    if (!PyArg_ParseTuple(args, "OOdO",
                          &c_G_obj, &Q_G_obj, &scale, &tmp_Q_obj))
        return NULL;

    if (!PyArray_Check(c_G_obj) || !PyArray_Check(Q_G_obj) ||
        !PyArray_Check(tmp_Q_obj)) {
        PyErr_SetString(PyExc_TypeError, "pw_insert expects NumPy arrays.");
        return NULL;
    }
    CHK_ARRAY_RO(c_G_obj);
    CHK_ARRAY_RO(Q_G_obj);
    CHK_ARRAY(tmp_Q_obj);

    if (PyArray_TYPE(Q_G_obj) != NPY_INT32) {
        PyErr_SetString(PyExc_TypeError, "Q_G must be int32.");
        return NULL;
    }
    int c_type = PyArray_TYPE(c_G_obj);
    int q_type = PyArray_TYPE(tmp_Q_obj);
    if (c_type != q_type || (c_type != NPY_CDOUBLE && c_type != NPY_CFLOAT)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pw_insert requires matching complex64 or complex128 arrays.");
        return NULL;
    }

    npy_int32 *Q_G = (npy_int32*) PyArray_DATA(Q_G_obj);
    npy_intp nG = PyArray_SIZE(c_G_obj);
    npy_intp nQ = PyArray_SIZE(tmp_Q_obj);
    if (PyArray_SIZE(Q_G_obj) != nG) {
        PyErr_SetString(PyExc_ValueError, "Q_G length must match c_G length.");
        return NULL;
    }
    bool ok;
    if (c_type == NPY_CDOUBLE) {
        ok = _pw_insert<double_complex>(
            nG, nQ,
            (const double_complex*)PyArray_DATA(c_G_obj),
            Q_G, scale,
            (double_complex*)PyArray_DATA(tmp_Q_obj));
    } else {
        ok = _pw_insert<std::complex<float>>(
            nG, nQ,
            (const std::complex<float>*)PyArray_DATA(c_G_obj),
            Q_G, scale,
            (std::complex<float>*)PyArray_DATA(tmp_Q_obj));
    }
    if (!ok) {
        PyErr_SetString(
            PyExc_ValueError,
            "Q_G indices must be strictly increasing and within [0, len(tmp_Q)).");
        return NULL;
    }
    Py_RETURN_NONE;
}


template <typename TComplex, typename TG2>
static void _pw_precond(npy_intp nG,
                        const TG2* G2_G,
                        const TComplex* R_G,
                        double ekin,
                        TComplex* out_G)
{
    using TReal = typename TComplex::value_type;
    const double inv_ekin3 = 1.0 / (3.0 * ekin);
    const double scale = -4.0 / (3.0 * ekin);
    for (npy_intp G = 0; G < nG; G++) {
        double x = inv_ekin3 * static_cast<double>(G2_G[G]);
        double a = 27.0 + x * (18.0 + x * (12.0 + x * 8.0));
        double xx = x * x;
        TReal fac = static_cast<TReal>(scale * a / (a + 16.0 * xx * xx));
        out_G[G] = fac * R_G[G];
    }
}

PyObject *pw_precond(PyObject *self, PyObject *args)
{
    PyArrayObject *G2_G_obj;
    PyArrayObject *R_G_obj;
    double ekin;
    PyArrayObject *out_G_obj;

    if (!PyArg_ParseTuple(args, "OOdO",
                          &G2_G_obj, &R_G_obj, &ekin, &out_G_obj))
        return NULL;

    if (!PyArray_Check(G2_G_obj) || !PyArray_Check(R_G_obj) ||
        !PyArray_Check(out_G_obj)) {
        PyErr_SetString(PyExc_TypeError, "pw_precond expects NumPy arrays.");
        return NULL;
    }
    CHK_ARRAY_RO(G2_G_obj);
    CHK_ARRAY_RO(R_G_obj);
    CHK_ARRAY(out_G_obj);

    npy_intp nG = PyArray_SIZE(G2_G_obj);
    if (PyArray_SIZE(R_G_obj) != nG || PyArray_SIZE(out_G_obj) != nG) {
        PyErr_SetString(PyExc_ValueError,
                        "pw_precond arrays must have equal length.");
        return NULL;
    }

    int g2_type = PyArray_TYPE(G2_G_obj);
    int r_type = PyArray_TYPE(R_G_obj);
    int o_type = PyArray_TYPE(out_G_obj);
    if ((g2_type != NPY_DOUBLE && g2_type != NPY_FLOAT) ||
        r_type != o_type || (r_type != NPY_CDOUBLE && r_type != NPY_CFLOAT)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pw_precond requires float32/float64 G2_G and matching complex64/complex128 R_G, out_G.");
        return NULL;
    }

    if (r_type == NPY_CDOUBLE) {
        auto* R_G = (const double_complex*)PyArray_DATA(R_G_obj);
        auto* out_G = (double_complex*)PyArray_DATA(out_G_obj);
        if (g2_type == NPY_DOUBLE) {
            _pw_precond(nG, (const double*)PyArray_DATA(G2_G_obj),
                        R_G, ekin, out_G);
        } else {
            _pw_precond(nG, (const float*)PyArray_DATA(G2_G_obj),
                        R_G, ekin, out_G);
        }
    } else {
        auto* R_G = (const std::complex<float>*)PyArray_DATA(R_G_obj);
        auto* out_G = (std::complex<float>*)PyArray_DATA(out_G_obj);
        if (g2_type == NPY_DOUBLE) {
            _pw_precond(nG, (const double*)PyArray_DATA(G2_G_obj),
                        R_G, ekin, out_G);
        } else {
            _pw_precond(nG, (const float*)PyArray_DATA(G2_G_obj),
                        R_G, ekin, out_G);
        }
    }
    Py_RETURN_NONE;
}

static inline void gpaw_sincos(double x, double* s, double* c)
{
#if defined(__GLIBC__)
    sincos(x, s, c);
#else
    *s = std::sin(x);
    *c = std::cos(x);
#endif
}

template <bool is_complex, bool swap_ri>
static inline void pwlfc_expand_j_tile(
    int len,
    int nsplines,
    int nL,
    int nI,
    int G0,
    int s,
    int l,
    int I1,
    double sr,
    double si,
    const double* f_Gs,
    const double* Y_GL,
    const double* emiGR_r,
    const double* emiGR_i,
    double* f_GI)
{
    const int l2 = l * l;
    const int nm = 2 * l + 1;
    for (int g = 0; g < len; g++) {
        const size_t G = (size_t)(G0 + g);
        const double fs = f_Gs[G * nsplines + s];
        const double f1_r = (swap_ri ? emiGR_i[g] : emiGR_r[g]) * (sr * fs);
        const double f1_i = (swap_ri ? emiGR_r[g] : emiGR_i[g]) * (si * fs);
        const double* __restrict Y = Y_GL + G * nL + l2;
        if constexpr (is_complex) {
            double* __restrict out = f_GI + 2 * (G * nI + I1);
            for (int m = 0; m < nm; m++) {
                const double y = Y[m];
                out[2 * m + 0] = f1_r * y;
                out[2 * m + 1] = f1_i * y;
            }
        } else {
            double* __restrict out_r = f_GI + 2 * G * nI + I1;
            double* __restrict out_i = out_r + nI;
            for (int m = 0; m < nm; m++) {
                const double y = Y[m];
                out_r[m] = f1_r * y;
                out_i[m] = f1_i * y;
            }
        }
    }
}

template <bool is_complex>
static void pwlfc_expand_impl(
    int nG,
    int nJ,
    int nL,
    int nsplines,
    int nI,
    bool cc,
    const double* f_Gs,
    const double* GK_Gv,
    const double* pos_av,
    const double_complex* eikR_a,
    const double* Y_GL,
    const npy_int32* l_s,
    const npy_int32* a_J,
    const npy_int32* s_J,
    double* f_GI)
{
    constexpr int TILE = 128;
    double f0_buf[TILE];
    double emiGR_r[TILE];
    double emiGR_i[TILE];

    for (int G0 = 0; G0 < nG; G0 += TILE) {
        const int len = (G0 + TILE <= nG) ? TILE : (nG - G0);
        const double* gk = GK_Gv + (size_t)3 * G0;
        int J1 = 0;
        int I1 = 0;
        while (J1 < nJ) {
            const int a = a_J[J1];
            int J2 = J1 + 1;
            while (J2 < nJ && a_J[J2] == a)
                J2++;

            const double px = pos_av[3 * a + 0];
            const double py = pos_av[3 * a + 1];
            const double pz = pos_av[3 * a + 2];
            const double er = creal(eikR_a[a]);
            const double ei = cimag(eikR_a[a]);

            for (int g = 0; g < len; g++) {
                f0_buf[g] = (gk[3 * g + 0] * px +
                             gk[3 * g + 1] * py +
                             gk[3 * g + 2] * pz);
            }
            for (int g = 0; g < len; g++) {
                double s, c;
                gpaw_sincos(f0_buf[g], &s, &c);
                emiGR_r[g] = c * er + s * ei;
                emiGR_i[g] = c * ei - s * er;
            }

            for (int J = J1; J < J2; J++) {
                const int s = s_J[J];
                const int l = l_s[s];
                if (l < 0)
                    continue;
                const int mod4 = l & 3;
                const bool swap_ri = (mod4 & 1) != 0;
                const double sr = (mod4 >= 2) ? -1.0 : 1.0;
                double si = (mod4 == 0 || mod4 == 3) ? 1.0 : -1.0;
                if (cc)
                    si = -si;

                if (swap_ri) {
                    pwlfc_expand_j_tile<is_complex, true>(
                        len, nsplines, nL, nI, G0, s, l, I1,
                        sr, si, f_Gs, Y_GL, emiGR_r, emiGR_i, f_GI);
                } else {
                    pwlfc_expand_j_tile<is_complex, false>(
                        len, nsplines, nL, nI, G0, s, l, I1,
                        sr, si, f_Gs, Y_GL, emiGR_r, emiGR_i, f_GI);
                }
                I1 += 2 * l + 1;
            }
            J1 = J2;
        }
    }
}

PyObject *pwlfc_expand(PyObject *self, PyObject *args)
{
    // This algorithm depends on a_J being sorted, for
    // optimal performance.
    PyArrayObject *f_Gs_obj;
    PyArrayObject *GK_Gv_obj;
    PyArrayObject *pos_av_obj;
    PyArrayObject *eikR_a_obj;
    PyArrayObject *Y_GL_obj;
    PyArrayObject *l_s_obj;
    PyArrayObject *a_J_obj;
    PyArrayObject *s_J_obj;
    int cc;
    PyArrayObject *f_GI_obj;

    if (!PyArg_ParseTuple(args, "OOOOOOOOiO",
                          &f_Gs_obj, &GK_Gv_obj, &pos_av_obj,
                          &eikR_a_obj, &Y_GL_obj,
                          &l_s_obj, &a_J_obj, &s_J_obj,
                          &cc, &f_GI_obj))
        return NULL;

    CHK_ARRAY(f_Gs_obj);
    CHK_ARRAY(GK_Gv_obj);
    CHK_ARRAY(pos_av_obj);
    CHK_ARRAY(eikR_a_obj);
    CHK_ARRAY(Y_GL_obj);
    CHK_ARRAY(l_s_obj);
    CHK_ARRAY(a_J_obj);
    CHK_ARRAY(s_J_obj);
    CHK_ARRAY(f_GI_obj);

    if (PyArray_TYPE(f_Gs_obj) != NPY_DOUBLE ||
        PyArray_TYPE(GK_Gv_obj) != NPY_DOUBLE ||
        PyArray_TYPE(pos_av_obj) != NPY_DOUBLE ||
        PyArray_TYPE(eikR_a_obj) != NPY_CDOUBLE ||
        PyArray_TYPE(Y_GL_obj) != NPY_DOUBLE ||
        (PyArray_TYPE(f_GI_obj) != NPY_DOUBLE &&
         PyArray_TYPE(f_GI_obj) != NPY_CDOUBLE)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_expand requires float64/complex128 arrays.");
        return NULL;
    }

    double *f_Gs = (double*) PyArray_DATA(f_Gs_obj);
    double *GK_Gv = (double*) PyArray_DATA(GK_Gv_obj);
    double *pos_av = (double*) PyArray_DATA(pos_av_obj);
    double_complex *eikR_a = (double_complex*) PyArray_DATA(eikR_a_obj);

    double *Y_GL = (double*) PyArray_DATA(Y_GL_obj);
    npy_int32 *l_s = (npy_int32*) PyArray_DATA(l_s_obj);
    npy_int32 *a_J = (npy_int32*) PyArray_DATA(a_J_obj);
    npy_int32 *s_J = (npy_int32*) PyArray_DATA(s_J_obj);
    double *f_GI = (double*) PyArray_DATA(f_GI_obj);

    int nG = PyArray_DIM(GK_Gv_obj, 0);
    int nJ = PyArray_DIM(a_J_obj, 0);
    int nL = PyArray_DIM(Y_GL_obj, 1);
    int nsplines = PyArray_DIM(f_Gs_obj, 1);
    int nI = PyArray_DIM(f_GI_obj, 1);

    if (PyArray_ITEMSIZE(f_GI_obj) == 16) {
        pwlfc_expand_impl<true>(
            nG, nJ, nL, nsplines, nI, cc != 0,
            f_Gs, GK_Gv, pos_av, eikR_a, Y_GL,
            l_s, a_J, s_J, f_GI);
    } else {
        pwlfc_expand_impl<false>(
            nG, nJ, nL, nsplines, nI, cc != 0,
            f_Gs, GK_Gv, pos_av, eikR_a, Y_GL,
            l_s, a_J, s_J, f_GI);
    }

    Py_RETURN_NONE;
}

PyObject *pwlfc_expand_old(PyObject *self, PyObject *args)
{
    PyArrayObject *f_Gs_obj;
    PyArrayObject *emiGR_Ga_obj;
    PyArrayObject *Y_GL_obj;
    PyArrayObject *l_s_obj;
    PyArrayObject *a_J_obj;
    PyArrayObject *s_J_obj;
    int cc;
    PyArrayObject *f_GI_obj;

    if (!PyArg_ParseTuple(args, "OOOOOOiO",
                          &f_Gs_obj, &emiGR_Ga_obj, &Y_GL_obj,
                          &l_s_obj, &a_J_obj, &s_J_obj,
                          &cc, &f_GI_obj))
        return NULL;

    CHK_ARRAY(f_Gs_obj);
    CHK_ARRAY(emiGR_Ga_obj);
    CHK_ARRAY(Y_GL_obj);
    CHK_ARRAY(l_s_obj);
    CHK_ARRAY(a_J_obj);
    CHK_ARRAY(s_J_obj);
    CHK_ARRAY(f_GI_obj);

    if (PyArray_TYPE(f_Gs_obj) != NPY_DOUBLE ||
        PyArray_TYPE(emiGR_Ga_obj) != NPY_CDOUBLE ||
        PyArray_TYPE(Y_GL_obj) != NPY_DOUBLE ||
        (PyArray_TYPE(f_GI_obj) != NPY_DOUBLE &&
         PyArray_TYPE(f_GI_obj) != NPY_CDOUBLE)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_expand_old requires float64/complex128 arrays.");
        return NULL;
    }

    double *f_Gs = (double*) PyArray_DATA(f_Gs_obj);
    double_complex *emiGR_Ga = (double_complex*) PyArray_DATA(emiGR_Ga_obj);
    double *Y_GL = (double*) PyArray_DATA(Y_GL_obj);
    npy_int32 *l_s = (npy_int32*) PyArray_DATA(l_s_obj);
    npy_int32 *a_J = (npy_int32*) PyArray_DATA(a_J_obj);
    npy_int32 *s_J = (npy_int32*) PyArray_DATA(s_J_obj);
    double *f_GI = (double*) PyArray_DATA(f_GI_obj);

    int nG = PyArray_DIM(emiGR_Ga_obj, 0);
    int nJ = PyArray_DIM(a_J_obj, 0);
    int nL = PyArray_DIM(Y_GL_obj, 1);
    int natoms = PyArray_DIM(emiGR_Ga_obj, 1);
    int nsplines = PyArray_DIM(f_Gs_obj, 1);

    double_complex imag_powers[4] = {1.0, -I, -1.0, I};

    if (PyArray_ITEMSIZE(f_GI_obj) == 16)
        for(int G = 0; G < nG; G++) {
            for (int J = 0; J < nJ; J++) {
                int s = s_J[J];
                int l = l_s[s];
                double_complex f1 = (emiGR_Ga[a_J[J]] *
                                     f_Gs[s] *
                                     imag_powers[l % 4]);
                for (int m = 0; m < 2 * l + 1; m++) {
                    double_complex f = f1 * Y_GL[l * l + m];
                    *f_GI++ = creal(f);
                    *f_GI++ = cc ? -cimag(f) : cimag(f);
                }
            }
            f_Gs += nsplines;
            emiGR_Ga += natoms;
            Y_GL += nL;
        }
    else {
        int nI = PyArray_DIM(f_GI_obj, 1);
        for(int G = 0; G < nG; G++) {
            for (int J = 0; J < nJ; J++) {
                int s = s_J[J];
                int l = l_s[s];
                double_complex f1 = (emiGR_Ga[a_J[J]] *
                                     f_Gs[s] *
                                     imag_powers[l % 4]);
                for (int m = 0; m < 2 * l + 1; m++) {
                    double_complex f = f1 * Y_GL[l * l + m];
                    f_GI[0] = creal(f);
                    f_GI[nI] = cc ? -cimag(f) : cimag(f);
                    f_GI++;
                }
            }
            f_Gs += nsplines;
            emiGR_Ga += natoms;
            Y_GL += nL;
            f_GI += nI;
        }
    }

    Py_RETURN_NONE;
}

PyObject *plane_wave_grid(PyObject *self, PyObject *args)
{
  PyArrayObject* beg_c;
  PyArrayObject* end_c;
  PyArrayObject* h_c;
  PyArrayObject* k_c;
  PyArrayObject* r0_c;
  PyArrayObject* pw_g;

  if (!PyArg_ParseTuple(args, "OOOOOO", &beg_c, &end_c, &h_c,
                        &k_c, &r0_c, &pw_g))
    return NULL;

  CHK_ARRAY(beg_c);
  CHK_ARRAY(end_c);
  CHK_ARRAY(h_c);
  CHK_ARRAY(k_c);
  CHK_ARRAY(r0_c);
  CHK_ARRAY(pw_g);

  long *beg = LONGP(beg_c);
  long *end = LONGP(end_c);
  double *h = DOUBLEP(h_c);
  double *vk = DOUBLEP(k_c);
  double *vr0 = DOUBLEP(r0_c);
  double_complex *pw = COMPLEXP(pw_g);

  double kr[3], kr0[3];
  int n[3], ij;
  for (int c = 0; c < 3; c++) {
    n[c] = end[c] - beg[c];
    kr0[c] = vk[c] * vr0[c];
  }
  for (int i = 0; i < n[0]; i++) {
    kr[0] = vk[0] * h[0] * (beg[0] + i) - kr0[0];
    for (int j = 0; j < n[1]; j++) {
      kr[1] = kr[0] + vk[1] * h[1] * (beg[1] + j) - kr0[1];
      ij = (i*n[1] + j)*n[2];
      for (int k = 0; k < n[2]; k++) {
        kr[2] = kr[1] + vk[2] * h[2] * (beg[2] + k) - kr0[2];
        pw[ij + k] = cos(kr[2]) + I * sin(kr[2]);
      }
    }
  }
  Py_RETURN_NONE;
}


PyObject* pawexxvv(PyObject *self, PyObject *args)
{
  PyArrayObject* M_pp_obj;
  PyArrayObject* D_ii_obj;

  if (!PyArg_ParseTuple(args, "OO", &M_pp_obj, &D_ii_obj))
      return NULL;

  CHK_ARRAY(M_pp_obj);
  CHK_ARRAY(D_ii_obj);

  if ((PyArray_ITEMSIZE(M_pp_obj) != 8) ||
      (PyArray_ITEMSIZE(D_ii_obj) != 8))
  {
      PyErr_SetString(PyExc_RuntimeError, "Real inputs expected.");
      return NULL;
  }
  int NI = PyArray_DIM(D_ii_obj, 0);
  int NP = PyArray_DIM(M_pp_obj, 0);

  double* M_pp = (double*) PyArray_DATA(M_pp_obj);
  double* D_ii = (double*) PyArray_DATA(D_ii_obj);

  PyArrayObject* V_ii_obj = (PyArrayObject*) PyArray_NewLikeArray(D_ii_obj, NPY_KEEPORDER, NULL, 1);
  double* V_ii = (double*) PyArray_DATA(V_ii_obj);
  for (int i1=0; i1<NI; i1++)
  {
      for (int i2=0; i2<NI; i2++)
      {
          double V = 0.0;
          for (int i3=0; i3<NI; i3++)
          {
              int p13 = (MIN(i3,i1) * (2 * NI - 1 - MIN(i3, i1)) / 2) + MAX(i3, i1);
              for (int i4=0; i4<NI; i4++)
              {
                  int p24 = (MIN(i2, i4) * (2 * NI - 1 - MIN(i2, i4)) / 2) + MAX(i2, i4);
                  V += M_pp[p13 * NP + p24] * D_ii[i3 * NI + i4];
              }
          }
          V_ii[i1 * NI + i2] = V;
      }
  }
  return (PyObject*) V_ii_obj;
}
