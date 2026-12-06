#include "python_utils.h"
#include "array.h"
#include "extensions.h"
#include <cstdlib>
#include <cmath>
#include <climits>
#include <vector>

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


template <typename T>
static bool _pw_insert_deriv(npy_intp ny,
                             npy_intp nG,
                             npy_intp N0,
                             npy_intp N1,
                             npy_intp N2_Q,
                             const T* __restrict c_bG,
                             const T* __restrict iG_vG,
                             const npy_int32* __restrict Q_G,
                             T* __restrict tmp_3bQ,
                             bool is_real)
{
    const npy_intp nQ = N0 * N1 * N2_Q;
    for (npy_intp G = 0; G < nG; G++) {
        npy_intp Q2 = (npy_intp)Q_G[G];
        npy_intp prev = (G > 0) ? (npy_intp)Q_G[G - 1] : -1;
        if (Q2 < 0 || Q2 >= nQ || Q2 <= prev)
            return false;
    }

    const npy_intp hx = N0 / 2 - 1;
    const npy_intp hy = N1 / 2 - 1;
    const npy_intp stride_i = N1 * N2_Q;

    for (npy_intp v = 0; v < 3; v++) {
        const T* __restrict ig_G = iG_vG + v * nG;
        for (npy_intp b = 0; b < ny; b++) {
            const T* __restrict c_G = c_bG + b * nG;
            T* __restrict dst_Q = tmp_3bQ + (v * ny + b) * nQ;
            npy_intp Q1 = 0;
            for (npy_intp G = 0; G < nG; G++) {
                const npy_intp Q2 = (npy_intp)Q_G[G];
                for (; Q1 < Q2; Q1++)
                    dst_Q[Q1] = T(0, 0);
                dst_Q[Q1++] = c_G[G] * ig_G[G];
            }
            for (; Q1 < nQ; Q1++)
                dst_Q[Q1] = T(0, 0);

            if (is_real) {
                if (hy > 0) {
                    for (npy_intp j = 1; j <= hy; j++)
                        dst_Q[(N1 - j) * N2_Q] = std::conj(dst_Q[j * N2_Q]);
                }
                if (hx > 0) {
                    for (npy_intp i = 1; i <= hx; i++)
                        dst_Q[(N0 - i) * stride_i] = std::conj(dst_Q[i * stride_i]);
                }
                if (hx > 0 && hy > 0) {
                    for (npy_intp i = 1; i <= hx; i++) {
                        T* row_pos = dst_Q + i * stride_i;
                        T* row_neg = dst_Q + (N0 - i) * stride_i;
                        for (npy_intp j = 1; j <= hy; j++) {
                            row_pos[(N1 - j) * N2_Q] = std::conj(row_neg[j * N2_Q]);
                            row_neg[(N1 - j) * N2_Q] = std::conj(row_pos[j * N2_Q]);
                        }
                    }
                }
            }
        }
    }
    return true;
}

PyObject *pw_insert_deriv(PyObject *self, PyObject *args)
{
    PyArrayObject *c_bG_obj, *iG_vG_obj, *Q_G_obj, *tmp_3bQ_obj;
    int is_real;

    if (!PyArg_ParseTuple(args, "OOOOi",
                          &c_bG_obj, &iG_vG_obj, &Q_G_obj, &tmp_3bQ_obj,
                          &is_real))
        return NULL;

    if (!PyArray_Check(c_bG_obj) || !PyArray_Check(iG_vG_obj) ||
        !PyArray_Check(Q_G_obj) || !PyArray_Check(tmp_3bQ_obj)) {
        PyErr_SetString(PyExc_TypeError,
                        "pw_insert_deriv expects NumPy arrays.");
        return NULL;
    }
    CHK_ARRAY_RO(c_bG_obj);
    CHK_ARRAY_RO(iG_vG_obj);
    CHK_ARRAY_RO(Q_G_obj);
    CHK_ARRAY(tmp_3bQ_obj);

    if (PyArray_TYPE(Q_G_obj) != NPY_INT32) {
        PyErr_SetString(PyExc_TypeError, "Q_G must be int32.");
        return NULL;
    }
    int c_type = PyArray_TYPE(c_bG_obj);
    if (c_type != PyArray_TYPE(iG_vG_obj) ||
        c_type != PyArray_TYPE(tmp_3bQ_obj) ||
        (c_type != NPY_CDOUBLE && c_type != NPY_CFLOAT)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pw_insert_deriv requires matching complex64 or complex128 arrays.");
        return NULL;
    }
    if (PyArray_NDIM(c_bG_obj) != 2 || PyArray_NDIM(iG_vG_obj) != 2 ||
        PyArray_NDIM(tmp_3bQ_obj) != 4 || PyArray_DIM(iG_vG_obj, 0) != 3) {
        PyErr_SetString(PyExc_ValueError,
                        "Unexpected array dimensions for pw_insert_deriv.");
        return NULL;
    }
    const npy_intp ny = PyArray_DIM(c_bG_obj, 0);
    const npy_intp nG = PyArray_DIM(c_bG_obj, 1);
    if (PyArray_DIM(iG_vG_obj, 1) != nG || PyArray_SIZE(Q_G_obj) != nG ||
        PyArray_DIM(tmp_3bQ_obj, 0) != 3 * ny) {
        PyErr_SetString(PyExc_ValueError,
                        "Mismatched array sizes for pw_insert_deriv.");
        return NULL;
    }
    const npy_intp N0 = PyArray_DIM(tmp_3bQ_obj, 1);
    const npy_intp N1 = PyArray_DIM(tmp_3bQ_obj, 2);
    const npy_intp N2_Q = PyArray_DIM(tmp_3bQ_obj, 3);
    const npy_int32* Q_G = (const npy_int32*)PyArray_DATA(Q_G_obj);

    bool ok;
    if (c_type == NPY_CDOUBLE) {
        ok = _pw_insert_deriv<double_complex>(
            ny, nG, N0, N1, N2_Q,
            (const double_complex*)PyArray_DATA(c_bG_obj),
            (const double_complex*)PyArray_DATA(iG_vG_obj),
            Q_G,
            (double_complex*)PyArray_DATA(tmp_3bQ_obj),
            is_real != 0);
    } else {
        ok = _pw_insert_deriv<std::complex<float>>(
            ny, nG, N0, N1, N2_Q,
            (const std::complex<float>*)PyArray_DATA(c_bG_obj),
            (const std::complex<float>*)PyArray_DATA(iG_vG_obj),
            Q_G,
            (std::complex<float>*)PyArray_DATA(tmp_3bQ_obj),
            is_real != 0);
    }
    if (!ok) {
        PyErr_SetString(
            PyExc_ValueError,
            "Q_G indices must be strictly increasing and within grid bounds.");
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

template <bool is_complex, bool do_cc>
static void pwlfc_expand_old_impl(
    int nG,
    int nJ,
    int nL,
    int nsplines,
    int nI,
    int natoms,
    const double* __restrict f_Gs,
    const double* __restrict emiGR_Ga,
    const double* __restrict Y_GL,
    const npy_int32* __restrict l_s,
    const npy_int32* __restrict a_J,
    const npy_int32* __restrict s_J,
    double* __restrict f_GI)
{
    for (int G = 0; G < nG; G++) {
        const double* __restrict f_row = f_Gs + (size_t)G * nsplines;
        const double* __restrict emi_row = emiGR_Ga + 2 * (size_t)G * natoms;
        const double* __restrict Y_row = Y_GL + (size_t)G * nL;
        double* __restrict out_base = f_GI + 2 * (size_t)G * nI;

        int J1 = 0;
        int I1 = 0;
        while (J1 < nJ) {
            const int a = a_J[J1];
            int J2 = J1 + 1;
            while (J2 < nJ && a_J[J2] == a)
                J2++;

            const double er = emi_row[2 * a + 0];
            const double ei = emi_row[2 * a + 1];

            for (int J = J1; J < J2; J++) {
                const int s = s_J[J];
                const int l = l_s[s];
                if (l < 0)
                    continue;
                const int mod4 = l & 3;
                const double fs = f_row[s];
                double f1_r, f1_i;
                if (mod4 == 0) {
                    f1_r = er * fs;
                    f1_i = (do_cc ? -ei : ei) * fs;
                } else if (mod4 == 1) {
                    f1_r = ei * fs;
                    f1_i = (do_cc ? er : -er) * fs;
                } else if (mod4 == 2) {
                    f1_r = -er * fs;
                    f1_i = (do_cc ? ei : -ei) * fs;
                } else {
                    f1_r = -ei * fs;
                    f1_i = (do_cc ? -er : er) * fs;
                }
                const double* __restrict Y = Y_row + l * l;
                const int nm = 2 * l + 1;
                if constexpr (is_complex) {
                    double* __restrict out = out_base + 2 * I1;
                    if (l == 0) {
                        const double y0 = Y[0];
                        out[0] = f1_r * y0;
                        out[1] = f1_i * y0;
                    } else if (l == 1) {
                        out[0] = f1_r * Y[0]; out[1] = f1_i * Y[0];
                        out[2] = f1_r * Y[1]; out[3] = f1_i * Y[1];
                        out[4] = f1_r * Y[2]; out[5] = f1_i * Y[2];
                    } else {
                        for (int m = 0; m < nm; m++) {
                            const double y = Y[m];
                            out[2 * m + 0] = f1_r * y;
                            out[2 * m + 1] = f1_i * y;
                        }
                    }
                } else {
                    double* __restrict out_r = out_base + I1;
                    double* __restrict out_i = out_r + nI;
                    if (l == 0) {
                        const double y0 = Y[0];
                        out_r[0] = f1_r * y0;
                        out_i[0] = f1_i * y0;
                    } else if (l == 1) {
                        out_r[0] = f1_r * Y[0]; out_i[0] = f1_i * Y[0];
                        out_r[1] = f1_r * Y[1]; out_i[1] = f1_i * Y[1];
                        out_r[2] = f1_r * Y[2]; out_i[2] = f1_i * Y[2];
                    } else {
                        for (int m = 0; m < nm; m++) {
                            const double y = Y[m];
                            out_r[m] = f1_r * y;
                            out_i[m] = f1_i * y;
                        }
                    }
                }
                I1 += nm;
            }
            J1 = J2;
        }
    }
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

    const double *f_Gs = (const double*) PyArray_DATA(f_Gs_obj);
    const double *emiGR_Ga = (const double*) PyArray_DATA(emiGR_Ga_obj);
    const double *Y_GL = (const double*) PyArray_DATA(Y_GL_obj);
    const npy_int32 *l_s = (const npy_int32*) PyArray_DATA(l_s_obj);
    const npy_int32 *a_J = (const npy_int32*) PyArray_DATA(a_J_obj);
    const npy_int32 *s_J = (const npy_int32*) PyArray_DATA(s_J_obj);
    double *f_GI = (double*) PyArray_DATA(f_GI_obj);

    const int nG = PyArray_DIM(emiGR_Ga_obj, 0);
    const int nJ = PyArray_DIM(a_J_obj, 0);
    const int nL = PyArray_DIM(Y_GL_obj, 1);
    const int natoms = PyArray_DIM(emiGR_Ga_obj, 1);
    const int nsplines = PyArray_DIM(f_Gs_obj, 1);
    const int nI = PyArray_DIM(f_GI_obj, 1);

    if (nG == 0 || nJ == 0)
        Py_RETURN_NONE;

    const bool is_complex = (PyArray_ITEMSIZE(f_GI_obj) == 16);
    if (is_complex) {
        if (cc) {
            pwlfc_expand_old_impl<true, true>(
                nG, nJ, nL, nsplines, nI, natoms,
                f_Gs, emiGR_Ga, Y_GL, l_s, a_J, s_J, f_GI);
        } else {
            pwlfc_expand_old_impl<true, false>(
                nG, nJ, nL, nsplines, nI, natoms,
                f_Gs, emiGR_Ga, Y_GL, l_s, a_J, s_J, f_GI);
        }
    } else {
        if (cc) {
            pwlfc_expand_old_impl<false, true>(
                nG, nJ, nL, nsplines, nI, natoms,
                f_Gs, emiGR_Ga, Y_GL, l_s, a_J, s_J, f_GI);
        } else {
            pwlfc_expand_old_impl<false, false>(
                nG, nJ, nL, nsplines, nI, natoms,
                f_Gs, emiGR_Ga, Y_GL, l_s, a_J, s_J, f_GI);
        }
    }

    Py_RETURN_NONE;
}

template <typename TReal, bool is_complex, typename TIdx>
static void pwlfc_expand_sep_impl(
    int nG,
    int nJ,
    int nL,
    int nsplines,
    int nI,
    int natoms,
    bool cc,
    const TReal* __restrict f_Gs,
    const TReal* __restrict p0,
    const TReal* __restrict p1,
    const TReal* __restrict p2,
    const TIdx* __restrict i0,
    const TIdx* __restrict i1,
    const TIdx* __restrict i2,
    const TReal* __restrict Y_GL,
    const npy_int32* __restrict l_s,
    const npy_int32* __restrict a_J,
    const npy_int32* __restrict s_J,
    TReal* __restrict f_GI)
{
    if (nG <= 0 || nJ <= 0)
        return;

    std::vector<double> p01_r(natoms);
    std::vector<double> p01_i(natoms);
    double* __restrict r01_ptr = p01_r.data();
    double* __restrict i01_ptr = p01_i.data();
    npy_intp prev_i0 = -1;
    npy_intp prev_i1 = -1;

    for (int G = 0; G < nG; G++) {
        const npy_intp cur_i0 = (npy_intp)i0[G];
        const npy_intp cur_i1 = (npy_intp)i1[G];
        if (cur_i0 != prev_i0 || cur_i1 != prev_i1) {
            const TReal* __restrict p0_row = p0 + 2 * (size_t)cur_i0 * natoms;
            const TReal* __restrict p1_row = p1 + 2 * (size_t)cur_i1 * natoms;
            for (int a = 0; a < natoms; a++) {
                const double a0r = static_cast<double>(p0_row[2 * a + 0]);
                const double a0i = static_cast<double>(p0_row[2 * a + 1]);
                const double a1r = static_cast<double>(p1_row[2 * a + 0]);
                const double a1i = static_cast<double>(p1_row[2 * a + 1]);
                r01_ptr[a] = a0r * a1r - a0i * a1i;
                i01_ptr[a] = a0r * a1i + a0i * a1r;
            }
            prev_i0 = cur_i0;
            prev_i1 = cur_i1;
        }
        const TReal* __restrict p2_row = p2 + 2 * (size_t)i2[G] * natoms;
        const TReal* __restrict f_row = f_Gs + (size_t)G * nsplines;
        const TReal* __restrict Y_row = Y_GL + (size_t)G * nL;
        TReal* __restrict out_base = f_GI + 2 * (size_t)G * nI;

        int J1 = 0;
        int I1 = 0;
        while (J1 < nJ) {
            const int a = a_J[J1];
            int J2 = J1 + 1;
            while (J2 < nJ && a_J[J2] == a)
                J2++;

            const double r01 = r01_ptr[a];
            const double i01 = i01_ptr[a];
            const double p2r = static_cast<double>(p2_row[2 * a + 0]);
            const double p2i = static_cast<double>(p2_row[2 * a + 1]);
            const double er = r01 * p2r - i01 * p2i;
            const double ei = r01 * p2i + i01 * p2r;

            for (int J = J1; J < J2; J++) {
                const int s = s_J[J];
                const int l = l_s[s];
                if (l < 0)
                    continue;
                const int mod4 = l & 3;
                const double fs = static_cast<double>(f_row[s]);
                double f1_r, f1_i;
                if (mod4 == 0) {
                    f1_r = er * fs;
                    f1_i = (cc ? -ei : ei) * fs;
                } else if (mod4 == 1) {
                    f1_r = ei * fs;
                    f1_i = (cc ? er : -er) * fs;
                } else if (mod4 == 2) {
                    f1_r = -er * fs;
                    f1_i = (cc ? ei : -ei) * fs;
                } else {
                    f1_r = -ei * fs;
                    f1_i = (cc ? -er : er) * fs;
                }
                const TReal* __restrict Y = Y_row + l * l;
                const int nm = 2 * l + 1;
                if constexpr (is_complex) {
                    TReal* __restrict out = out_base + 2 * I1;
                    if (l == 0) {
                        const double y0 = static_cast<double>(Y[0]);
                        out[0] = static_cast<TReal>(f1_r * y0);
                        out[1] = static_cast<TReal>(f1_i * y0);
                    } else if (l == 1) {
                        const double y0 = static_cast<double>(Y[0]);
                        const double y1 = static_cast<double>(Y[1]);
                        const double y2 = static_cast<double>(Y[2]);
                        out[0] = static_cast<TReal>(f1_r * y0);
                        out[1] = static_cast<TReal>(f1_i * y0);
                        out[2] = static_cast<TReal>(f1_r * y1);
                        out[3] = static_cast<TReal>(f1_i * y1);
                        out[4] = static_cast<TReal>(f1_r * y2);
                        out[5] = static_cast<TReal>(f1_i * y2);
                    } else {
                        for (int m = 0; m < nm; m++) {
                            const double y = static_cast<double>(Y[m]);
                            out[2 * m + 0] = static_cast<TReal>(f1_r * y);
                            out[2 * m + 1] = static_cast<TReal>(f1_i * y);
                        }
                    }
                } else {
                    TReal* __restrict out_r = out_base + I1;
                    TReal* __restrict out_i = out_r + nI;
                    if (l == 0) {
                        const double y0 = static_cast<double>(Y[0]);
                        out_r[0] = static_cast<TReal>(f1_r * y0);
                        out_i[0] = static_cast<TReal>(f1_i * y0);
                    } else if (l == 1) {
                        const double y0 = static_cast<double>(Y[0]);
                        const double y1 = static_cast<double>(Y[1]);
                        const double y2 = static_cast<double>(Y[2]);
                        out_r[0] = static_cast<TReal>(f1_r * y0);
                        out_i[0] = static_cast<TReal>(f1_i * y0);
                        out_r[1] = static_cast<TReal>(f1_r * y1);
                        out_i[1] = static_cast<TReal>(f1_i * y1);
                        out_r[2] = static_cast<TReal>(f1_r * y2);
                        out_i[2] = static_cast<TReal>(f1_i * y2);
                    } else {
                        for (int m = 0; m < nm; m++) {
                            const double y = static_cast<double>(Y[m]);
                            out_r[m] = static_cast<TReal>(f1_r * y);
                            out_i[m] = static_cast<TReal>(f1_i * y);
                        }
                    }
                }
                I1 += nm;
            }
            J1 = J2;
        }
    }
}

template <typename TReal, bool is_real_pw, typename TIdx>
static void pwlfc_add_sep_1_impl(
    int nG,
    int nJ,
    int nL,
    int nsplines,
    int natoms,
    bool cc,
    double inv_dv,
    const TReal* __restrict f_Gs,
    const TReal* __restrict p0,
    const TReal* __restrict p1,
    const TReal* __restrict p2,
    const TIdx* __restrict i0,
    const TIdx* __restrict i1,
    const TIdx* __restrict i2,
    const TReal* __restrict Y_GL,
    const npy_int32* __restrict l_s,
    const npy_int32* __restrict a_J,
    const npy_int32* __restrict s_J,
    const TReal* __restrict c_I,
    TReal* __restrict a_G)
{
    if (nG <= 0 || nJ <= 0)
        return;

    struct SplineInfo {
        int s;
        int l;
        int l2;
        int nm;
        int off;
        bool swap_ri;
        double sr;
        double si;
    };
    struct JInfo {
        int off;
        int nm;
        int I1;
    };
    struct AtomGroup {
        int a;
        int j_begin;
        int j_end;
    };

    std::vector<int> ch_off(nsplines, -1);
    std::vector<SplineInfo> active_splines;
    active_splines.reserve(nsplines);
    int nch = 0;
    for (int s = 0; s < nsplines; s++) {
        const int l = l_s[s];
        if (l < 0)
            continue;
        const int nm = 2 * l + 1;
        const int mod4 = l & 3;
        const bool swap_ri = (mod4 & 1) != 0;
        const double sr = (mod4 >= 2) ? -1.0 : 1.0;
        double si = (mod4 == 0 || mod4 == 3) ? 1.0 : -1.0;
        if (cc)
            si = -si;
        ch_off[s] = nch;
        active_splines.push_back(
            {s, l, l * l, nm, nch, swap_ri, sr, si});
        nch += nm;
    }
    if (nch == 0)
        return;

    std::vector<JInfo> j_list;
    j_list.reserve(nJ);
    std::vector<AtomGroup> groups;
    groups.reserve(natoms);
    {
        int J1 = 0;
        int I1 = 0;
        while (J1 < nJ) {
            const int a = a_J[J1];
            int J2 = J1 + 1;
            while (J2 < nJ && a_J[J2] == a)
                J2++;
            const int jb = (int)j_list.size();
            for (int J = J1; J < J2; J++) {
                const int s = s_J[J];
                const int l = l_s[s];
                if (l < 0)
                    continue;
                const int nm = 2 * l + 1;
                j_list.push_back({ch_off[s], nm, I1});
                I1 += nm;
            }
            const int je = (int)j_list.size();
            if (je > jb)
                groups.push_back({a, jb, je});
            J1 = J2;
        }
    }
    if (groups.empty())
        return;

    constexpr int STACK_NCH = 256;
    double stack_r[STACK_NCH];
    double stack_i[STACK_NCH];
    std::vector<double> heap_r, heap_i;
    double* __restrict sum_r = stack_r;
    double* __restrict sum_i = stack_i;
    if (nch > STACK_NCH) {
        heap_r.resize(nch);
        heap_i.resize(nch);
        sum_r = heap_r.data();
        sum_i = heap_i.data();
    }

    const int ngroups = (int)groups.size();
    const int nsp_act = (int)active_splines.size();
    const AtomGroup* __restrict grp_ptr = groups.data();
    const JInfo* __restrict j_ptr = j_list.data();
    const SplineInfo* __restrict sp_ptr = active_splines.data();

    std::vector<double> p01_r(natoms);
    std::vector<double> p01_i(natoms);
    double* __restrict r01_ptr = p01_r.data();
    double* __restrict i01_ptr = p01_i.data();
    npy_intp prev_i0 = -1;
    npy_intp prev_i1 = -1;

    for (int G = 0; G < nG; G++) {
        for (int ch = 0; ch < nch; ch++) {
            sum_r[ch] = 0.0;
            sum_i[ch] = 0.0;
        }

        const npy_intp cur_i0 = (npy_intp)i0[G];
        const npy_intp cur_i1 = (npy_intp)i1[G];
        if (cur_i0 != prev_i0 || cur_i1 != prev_i1) {
            const TReal* __restrict p0_row = p0 + 2 * (size_t)cur_i0 * natoms;
            const TReal* __restrict p1_row = p1 + 2 * (size_t)cur_i1 * natoms;
            for (int a = 0; a < natoms; a++) {
                const double a0r = static_cast<double>(p0_row[2 * a + 0]);
                const double a0i = static_cast<double>(p0_row[2 * a + 1]);
                const double a1r = static_cast<double>(p1_row[2 * a + 0]);
                const double a1i = static_cast<double>(p1_row[2 * a + 1]);
                r01_ptr[a] = a0r * a1r - a0i * a1i;
                i01_ptr[a] = a0r * a1i + a0i * a1r;
            }
            prev_i0 = cur_i0;
            prev_i1 = cur_i1;
        }
        const TReal* __restrict p2_row = p2 + 2 * (size_t)i2[G] * natoms;

        for (int gi = 0; gi < ngroups; gi++) {
            const int a = grp_ptr[gi].a;
            const double r01 = r01_ptr[a];
            const double i01 = i01_ptr[a];
            const double p2r = static_cast<double>(p2_row[2 * a + 0]);
            const double p2i = static_cast<double>(p2_row[2 * a + 1]);
            const double er = r01 * p2r - i01 * p2i;
            const double ei_raw = r01 * p2i + i01 * p2r;
            const double ei = cc ? -ei_raw : ei_raw;

            const int jb = grp_ptr[gi].j_begin;
            const int je = grp_ptr[gi].j_end;
            for (int ji = jb; ji < je; ji++) {
                const int off = j_ptr[ji].off;
                const int nm = j_ptr[ji].nm;
                const int I1 = j_ptr[ji].I1;
                double* __restrict sr_dst = sum_r + off;
                double* __restrict si_dst = sum_i + off;
                if constexpr (is_real_pw) {
                    const TReal* __restrict cJ = c_I + I1;
                    if (nm == 1) {
                        const double c0 = static_cast<double>(cJ[0]);
                        sr_dst[0] += c0 * er;
                        si_dst[0] += c0 * ei;
                    } else if (nm == 3) {
                        const double c0 = static_cast<double>(cJ[0]);
                        const double c1 = static_cast<double>(cJ[1]);
                        const double c2 = static_cast<double>(cJ[2]);
                        sr_dst[0] += c0 * er; si_dst[0] += c0 * ei;
                        sr_dst[1] += c1 * er; si_dst[1] += c1 * ei;
                        sr_dst[2] += c2 * er; si_dst[2] += c2 * ei;
                    } else {
                        for (int m = 0; m < nm; m++) {
                            const double cm = static_cast<double>(cJ[m]);
                            sr_dst[m] += cm * er;
                            si_dst[m] += cm * ei;
                        }
                    }
                } else {
                    const TReal* __restrict cJ = c_I + 2 * I1;
                    for (int m = 0; m < nm; m++) {
                        const double cr = static_cast<double>(cJ[2 * m + 0]);
                        const double ci = static_cast<double>(cJ[2 * m + 1]);
                        sr_dst[m] += cr * er - ci * ei;
                        si_dst[m] += cr * ei + ci * er;
                    }
                }
            }
        }

        const TReal* __restrict f_row = f_Gs + (size_t)G * nsplines;
        const TReal* __restrict Y_row = Y_GL + (size_t)G * nL;
        double acc_r = 0.0;
        double acc_i = 0.0;
        for (int si_idx = 0; si_idx < nsp_act; si_idx++) {
            const SplineInfo& sp = sp_ptr[si_idx];
            const TReal* __restrict Y = Y_row + sp.l2;
            const double* __restrict sr_src = sum_r + sp.off;
            const double* __restrict si_src = sum_i + sp.off;
            double dr = 0.0;
            double di = 0.0;
            for (int m = 0; m < sp.nm; m++) {
                const double y = static_cast<double>(Y[m]);
                dr += y * sr_src[m];
                di += y * si_src[m];
            }
            const double fs = static_cast<double>(f_row[sp.s]);
            dr *= fs;
            di *= fs;
            if (sp.swap_ri) {
                acc_r += -sp.si * di;
                acc_i += sp.si * dr;
            } else {
                acc_r += sp.sr * dr;
                acc_i += sp.sr * di;
            }
        }

        TReal* __restrict out = a_G + 2 * (size_t)G;
        out[0] = static_cast<TReal>(
            static_cast<double>(out[0]) + inv_dv * acc_r);
        out[1] = static_cast<TReal>(
            static_cast<double>(out[1]) + inv_dv * acc_i);
    }
}

template <typename TReal, bool is_real_pw, typename TIdx>
static void pwlfc_integrate_sep_1_impl(
    int nG,
    int nJ,
    int nL,
    int nsplines,
    int nI,
    int natoms,
    bool cc,
    bool has_g0,
    bool add_to,
    const TReal* f_Gs,
    const TReal* p0,
    const TReal* p1,
    const TReal* p2,
    const TIdx* i0,
    const TIdx* i1,
    const TIdx* i2,
    const TReal* Y_GL,
    const npy_int32* l_s,
    const npy_int32* a_J,
    const npy_int32* s_J,
    const TReal* a_G,
    TReal* b_I)
{
    if (!add_to) {
        const int nvals = is_real_pw ? nI : (2 * nI);
        for (int i = 0; i < nvals; i++)
            b_I[i] = static_cast<TReal>(0.0);
    }
    if (nG <= 0 || nJ <= 0)
        return;

    constexpr int TILE = 64;
    double aw_r[TILE];
    double aw_i[TILE];
    double ae_r[TILE];
    double ae_i[TILE];

    for (int G0 = 0; G0 < nG; G0 += TILE) {
        const int len = (G0 + TILE <= nG) ? TILE : (nG - G0);
        const TReal* __restrict a_ptr = a_G + 2 * (size_t)G0;
        if constexpr (is_real_pw) {
            for (int g = 0; g < len; g++) {
                const double w = (has_g0 && G0 == 0 && g == 0) ? 1.0 : 2.0;
                aw_r[g] = w * static_cast<double>(a_ptr[2 * g + 0]);
                aw_i[g] = w * static_cast<double>(a_ptr[2 * g + 1]);
            }
        } else {
            for (int g = 0; g < len; g++) {
                aw_r[g] = static_cast<double>(a_ptr[2 * g + 0]);
                aw_i[g] = static_cast<double>(a_ptr[2 * g + 1]);
            }
        }

        int J1 = 0;
        int I1 = 0;
        while (J1 < nJ) {
            const int a = a_J[J1];
            int J2 = J1 + 1;
            while (J2 < nJ && a_J[J2] == a)
                J2++;

            for (int g = 0; g < len; g++) {
                const size_t G = (size_t)(G0 + g);
                const size_t o0 = (size_t)i0[G] * natoms + a;
                const size_t o1 = (size_t)i1[G] * natoms + a;
                const size_t o2 = (size_t)i2[G] * natoms + a;
                const double p0r = static_cast<double>(p0[2 * o0 + 0]);
                const double p0i = static_cast<double>(p0[2 * o0 + 1]);
                const double p1r = static_cast<double>(p1[2 * o1 + 0]);
                const double p1i = static_cast<double>(p1[2 * o1 + 1]);
                const double p2r = static_cast<double>(p2[2 * o2 + 0]);
                const double p2i = static_cast<double>(p2[2 * o2 + 1]);
                const double r01 = p0r * p1r - p0i * p1i;
                const double i01 = p0r * p1i + p0i * p1r;
                const double er = r01 * p2r - i01 * p2i;
                const double ei = r01 * p2i + i01 * p2r;
                const double ar = aw_r[g];
                const double ai = aw_i[g];
                if constexpr (is_real_pw) {
                    const double eic = cc ? ei : -ei;
                    ae_r[g] = ar * er - ai * eic;
                    ae_i[g] = ar * eic + ai * er;
                } else {
                    const double eie = cc ? -ei : ei;
                    ae_r[g] = ar * er - ai * eie;
                    ae_i[g] = ar * eie + ai * er;
                }
            }

            for (int J = J1; J < J2; J++) {
                const int s = s_J[J];
                const int l = l_s[s];
                if (l < 0)
                    continue;
                const int nm = 2 * l + 1;
                const int l2 = l * l;
                const int mod4 = l & 3;
                const bool swap_ri = (mod4 & 1) != 0;
                const double sr = (mod4 >= 2) ? -1.0 : 1.0;
                double si = (mod4 == 0 || mod4 == 3) ? 1.0 : -1.0;
                if (cc)
                    si = -si;

                if constexpr (is_real_pw) {
                    double acc_m[16] = {0.0};
                    double* acc_ptr = (nm <= 16) ? acc_m : new double[nm]();
                    for (int g = 0; g < len; g++) {
                        const size_t G = (size_t)(G0 + g);
                        const double fs =
                            static_cast<double>(f_Gs[G * nsplines + s]);
                        const double t =
                            (swap_ri ? (si * ae_i[g]) : (sr * ae_r[g])) * fs;
                        const TReal* __restrict Y = Y_GL + G * nL + l2;
                        for (int m = 0; m < nm; m++)
                            acc_ptr[m] += t * static_cast<double>(Y[m]);
                    }
                    TReal* __restrict dst = b_I + I1;
                    for (int m = 0; m < nm; m++)
                        dst[m] = static_cast<TReal>(
                            static_cast<double>(dst[m]) + acc_ptr[m]);
                    if (nm > 16)
                        delete[] acc_ptr;
                } else {
                    double acc_mr[16] = {0.0};
                    double acc_mi[16] = {0.0};
                    double* ar_ptr = (nm <= 16) ? acc_mr : new double[nm]();
                    double* ai_ptr = (nm <= 16) ? acc_mi : new double[nm]();
                    for (int g = 0; g < len; g++) {
                        const size_t G = (size_t)(G0 + g);
                        const double fs =
                            static_cast<double>(f_Gs[G * nsplines + s]);
                        const double tr = (swap_ri ? (-si * ae_i[g])
                                                   : (sr * ae_r[g])) * fs;
                        const double ti = (swap_ri ? (si * ae_r[g])
                                                   : (sr * ae_i[g])) * fs;
                        const TReal* __restrict Y = Y_GL + G * nL + l2;
                        for (int m = 0; m < nm; m++) {
                            const double y = static_cast<double>(Y[m]);
                            ar_ptr[m] += tr * y;
                            ai_ptr[m] += ti * y;
                        }
                    }
                    TReal* __restrict dst = b_I + 2 * I1;
                    for (int m = 0; m < nm; m++) {
                        dst[2 * m + 0] = static_cast<TReal>(
                            static_cast<double>(dst[2 * m + 0]) + ar_ptr[m]);
                        dst[2 * m + 1] = static_cast<TReal>(
                            static_cast<double>(dst[2 * m + 1]) + ai_ptr[m]);
                    }
                    if (nm > 16) {
                        delete[] ar_ptr;
                        delete[] ai_ptr;
                    }
                }
                I1 += nm;
            }
            J1 = J2;
        }
    }
}

static bool validate_sep_common(
    const char *fn_name,
    PyArrayObject *f_Gs_obj,
    PyArrayObject *p0_obj,
    PyArrayObject *p1_obj,
    PyArrayObject *p2_obj,
    PyArrayObject *i0_obj,
    PyArrayObject *i1_obj,
    PyArrayObject *i2_obj,
    PyArrayObject *Y_GL_obj,
    PyArrayObject *l_s_obj,
    PyArrayObject *a_J_obj,
    PyArrayObject *s_J_obj,
    int i0_type,
    int &nG,
    int &nJ,
    int &nL,
    int &nsplines,
    int &natoms,
    npy_intp &expected_nI)
{
    if (PyArray_NDIM(f_Gs_obj) != 2 || PyArray_NDIM(Y_GL_obj) != 2 ||
        PyArray_NDIM(p0_obj) != 2 || PyArray_NDIM(p1_obj) != 2 ||
        PyArray_NDIM(p2_obj) != 2 ||
        PyArray_NDIM(i0_obj) != 1 || PyArray_NDIM(i1_obj) != 1 ||
        PyArray_NDIM(i2_obj) != 1 || PyArray_NDIM(l_s_obj) != 1 ||
        PyArray_NDIM(a_J_obj) != 1 || PyArray_NDIM(s_J_obj) != 1) {
        PyErr_Format(PyExc_ValueError,
                     "%s: unexpected array ndim.", fn_name);
        return false;
    }

    const npy_intp nG_p = PyArray_DIM(f_Gs_obj, 0);
    const npy_intp nspl_p = PyArray_DIM(f_Gs_obj, 1);
    const npy_intp nJ_p = PyArray_DIM(a_J_obj, 0);
    const npy_intp nL_p = PyArray_DIM(Y_GL_obj, 1);
    const npy_intp nat_p = PyArray_DIM(p0_obj, 1);
    const npy_intp n0 = PyArray_DIM(p0_obj, 0);
    const npy_intp n1 = PyArray_DIM(p1_obj, 0);
    const npy_intp n2 = PyArray_DIM(p2_obj, 0);

    if (PyArray_DIM(Y_GL_obj, 0) != nG_p ||
        PyArray_DIM(i0_obj, 0) != nG_p ||
        PyArray_DIM(i1_obj, 0) != nG_p ||
        PyArray_DIM(i2_obj, 0) != nG_p ||
        PyArray_DIM(p1_obj, 1) != nat_p ||
        PyArray_DIM(p2_obj, 1) != nat_p ||
        PyArray_DIM(l_s_obj, 0) != nspl_p ||
        PyArray_DIM(s_J_obj, 0) != nJ_p) {
        PyErr_Format(PyExc_ValueError,
                     "%s: mismatched array dimensions.", fn_name);
        return false;
    }
    if (nG_p > INT_MAX || nspl_p > INT_MAX || nJ_p > INT_MAX ||
        nL_p > INT_MAX || nat_p > INT_MAX) {
        PyErr_Format(PyExc_ValueError,
                     "%s: dimension exceeds int32 range.", fn_name);
        return false;
    }

    const npy_int32 *l_s = (const npy_int32*)PyArray_DATA(l_s_obj);
    for (npy_intp s = 0; s < nspl_p; s++) {
        npy_int32 l = l_s[s];
        if (l < 0 || ((npy_intp)l + 1) * ((npy_intp)l + 1) > nL_p) {
            PyErr_Format(PyExc_ValueError,
                         "%s: l_s value out of Y_GL range.", fn_name);
            return false;
        }
    }

    const npy_int32 *a_J = (const npy_int32*)PyArray_DATA(a_J_obj);
    const npy_int32 *s_J = (const npy_int32*)PyArray_DATA(s_J_obj);
    npy_intp exp_nI = 0;
    for (npy_intp J = 0; J < nJ_p; J++) {
        npy_int32 a = a_J[J];
        npy_int32 s = s_J[J];
        if (a < 0 || a >= nat_p || s < 0 || s >= nspl_p) {
            PyErr_Format(PyExc_ValueError,
                         "%s: a_J or s_J index out of bounds.", fn_name);
            return false;
        }
        exp_nI += 2 * (npy_intp)l_s[s] + 1;
    }

    auto check_idx = [&](const void *i0p, const void *i1p, const void *i2p,
                         auto tag) {
        using T = decltype(tag);
        const T *p_i0 = (const T*)i0p;
        const T *p_i1 = (const T*)i1p;
        const T *p_i2 = (const T*)i2p;
        for (npy_intp G = 0; G < nG_p; G++) {
            npy_intp v0 = (npy_intp)p_i0[G];
            npy_intp v1 = (npy_intp)p_i1[G];
            npy_intp v2 = (npy_intp)p_i2[G];
            if (v0 < 0 || v0 >= n0 || v1 < 0 || v1 >= n1 ||
                v2 < 0 || v2 >= n2) {
                return false;
            }
        }
        return true;
    };
    const bool idx_ok = (i0_type == NPY_INT16)
        ? check_idx(PyArray_DATA(i0_obj), PyArray_DATA(i1_obj),
                    PyArray_DATA(i2_obj), npy_int16(0))
        : check_idx(PyArray_DATA(i0_obj), PyArray_DATA(i1_obj),
                    PyArray_DATA(i2_obj), npy_int32(0));
    if (!idx_ok) {
        PyErr_Format(PyExc_ValueError,
                     "%s: i0/i1/i2 index out of phase table range.", fn_name);
        return false;
    }

    nG = (int)nG_p;
    nJ = (int)nJ_p;
    nL = (int)nL_p;
    nsplines = (int)nspl_p;
    natoms = (int)nat_p;
    expected_nI = exp_nI;
    return true;
}

PyObject *pwlfc_expand_sep(PyObject *self, PyObject *args)
{
    PyArrayObject *f_Gs_obj, *p0_obj, *p1_obj, *p2_obj;
    PyArrayObject *i0_obj, *i1_obj, *i2_obj, *Y_GL_obj;
    PyArrayObject *l_s_obj, *a_J_obj, *s_J_obj, *f_GI_obj;
    int cc;

    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOiO",
                          &f_Gs_obj, &p0_obj, &p1_obj, &p2_obj,
                          &i0_obj, &i1_obj, &i2_obj, &Y_GL_obj,
                          &l_s_obj, &a_J_obj, &s_J_obj,
                          &cc, &f_GI_obj))
        return NULL;

    CHK_ARRAY_RO(f_Gs_obj);
    CHK_ARRAY_RO(p0_obj);
    CHK_ARRAY_RO(p1_obj);
    CHK_ARRAY_RO(p2_obj);
    CHK_ARRAY_RO(i0_obj);
    CHK_ARRAY_RO(i1_obj);
    CHK_ARRAY_RO(i2_obj);
    CHK_ARRAY_RO(Y_GL_obj);
    CHK_ARRAY_RO(l_s_obj);
    CHK_ARRAY_RO(a_J_obj);
    CHK_ARRAY_RO(s_J_obj);
    CHK_ARRAY(f_GI_obj);

    const int f_type = PyArray_TYPE(f_Gs_obj);
    const int p0_type = PyArray_TYPE(p0_obj);
    const int p1_type = PyArray_TYPE(p1_obj);
    const int p2_type = PyArray_TYPE(p2_obj);
    const int y_type = PyArray_TYPE(Y_GL_obj);
    const int gi_type = PyArray_TYPE(f_GI_obj);
    const int i0_type = PyArray_TYPE(i0_obj);
    const int i1_type = PyArray_TYPE(i1_obj);
    const int i2_type = PyArray_TYPE(i2_obj);

    const bool is_fp64 = (f_type == NPY_DOUBLE);
    const bool is_fp32 = (f_type == NPY_FLOAT);
    if (!is_fp64 && !is_fp32) {
        PyErr_SetString(PyExc_TypeError,
                        "pwlfc_expand_sep requires float32 or float64 f_Gs.");
        return NULL;
    }
    const int c_expected = is_fp64 ? NPY_CDOUBLE : NPY_CFLOAT;
    if (p0_type != c_expected || p1_type != c_expected ||
        p2_type != c_expected || y_type != f_type ||
        (gi_type != f_type && gi_type != c_expected)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_expand_sep array dtypes do not match precision.");
        return NULL;
    }
    if ((i0_type != NPY_INT16 && i0_type != NPY_INT32) ||
        i1_type != i0_type || i2_type != i0_type) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_expand_sep requires matching int16 or int32 i0, i1, i2.");
        return NULL;
    }
    if (PyArray_TYPE(l_s_obj) != NPY_INT32 ||
        PyArray_TYPE(a_J_obj) != NPY_INT32 ||
        PyArray_TYPE(s_J_obj) != NPY_INT32) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_expand_sep requires int32 l_s, a_J, s_J.");
        return NULL;
    }

    int nG, nJ, nL, nsplines, natoms;
    npy_intp expected_nI;
    if (!validate_sep_common("pwlfc_expand_sep",
                             f_Gs_obj, p0_obj, p1_obj, p2_obj,
                             i0_obj, i1_obj, i2_obj, Y_GL_obj,
                             l_s_obj, a_J_obj, s_J_obj, i0_type,
                             nG, nJ, nL, nsplines, natoms, expected_nI))
        return NULL;

    const bool is_complex = (gi_type == c_expected);
    const npy_intp expected_rows =
        is_complex ? (npy_intp)nG : 2 * (npy_intp)nG;
    if (PyArray_NDIM(f_GI_obj) != 2 ||
        PyArray_DIM(f_GI_obj, 0) != expected_rows ||
        PyArray_DIM(f_GI_obj, 1) < expected_nI ||
        PyArray_DIM(f_GI_obj, 1) > INT_MAX) {
        PyErr_SetString(
            PyExc_ValueError,
            "pwlfc_expand_sep: invalid f_GI shape.");
        return NULL;
    }
    const int nI = (int)PyArray_DIM(f_GI_obj, 1);

    if (nG == 0 || nJ == 0)
        Py_RETURN_NONE;

    const bool idx_i16 = (i0_type == NPY_INT16);
    const npy_int32 *l_s = (const npy_int32*)PyArray_DATA(l_s_obj);
    const npy_int32 *a_J = (const npy_int32*)PyArray_DATA(a_J_obj);
    const npy_int32 *s_J = (const npy_int32*)PyArray_DATA(s_J_obj);

    if (is_fp64) {
        const double *f_Gs = (const double*)PyArray_DATA(f_Gs_obj);
        const double *p0 = (const double*)PyArray_DATA(p0_obj);
        const double *p1 = (const double*)PyArray_DATA(p1_obj);
        const double *p2 = (const double*)PyArray_DATA(p2_obj);
        const double *Y_GL = (const double*)PyArray_DATA(Y_GL_obj);
        double *f_GI = (double*)PyArray_DATA(f_GI_obj);
        if (is_complex) {
            if (idx_i16) {
                pwlfc_expand_sep_impl<double, true, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            } else {
                pwlfc_expand_sep_impl<double, true, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            }
        } else {
            if (idx_i16) {
                pwlfc_expand_sep_impl<double, false, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            } else {
                pwlfc_expand_sep_impl<double, false, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            }
        }
    } else {
        const float *f_Gs = (const float*)PyArray_DATA(f_Gs_obj);
        const float *p0 = (const float*)PyArray_DATA(p0_obj);
        const float *p1 = (const float*)PyArray_DATA(p1_obj);
        const float *p2 = (const float*)PyArray_DATA(p2_obj);
        const float *Y_GL = (const float*)PyArray_DATA(Y_GL_obj);
        float *f_GI = (float*)PyArray_DATA(f_GI_obj);
        if (is_complex) {
            if (idx_i16) {
                pwlfc_expand_sep_impl<float, true, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            } else {
                pwlfc_expand_sep_impl<float, true, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            }
        } else {
            if (idx_i16) {
                pwlfc_expand_sep_impl<float, false, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            } else {
                pwlfc_expand_sep_impl<float, false, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms, cc != 0, f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, f_GI);
            }
        }
    }

    Py_RETURN_NONE;
}

PyObject *pwlfc_add_sep_1(PyObject *self, PyObject *args)
{
    PyArrayObject *f_Gs_obj, *p0_obj, *p1_obj, *p2_obj;
    PyArrayObject *i0_obj, *i1_obj, *i2_obj, *Y_GL_obj;
    PyArrayObject *l_s_obj, *a_J_obj, *s_J_obj, *c_I_obj, *a_G_obj;
    double inv_dv;
    int cc;

    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOdiO",
                          &f_Gs_obj, &p0_obj, &p1_obj, &p2_obj,
                          &i0_obj, &i1_obj, &i2_obj, &Y_GL_obj,
                          &l_s_obj, &a_J_obj, &s_J_obj,
                          &c_I_obj, &inv_dv, &cc, &a_G_obj))
        return NULL;

    CHK_ARRAY_RO(f_Gs_obj);
    CHK_ARRAY_RO(p0_obj);
    CHK_ARRAY_RO(p1_obj);
    CHK_ARRAY_RO(p2_obj);
    CHK_ARRAY_RO(i0_obj);
    CHK_ARRAY_RO(i1_obj);
    CHK_ARRAY_RO(i2_obj);
    CHK_ARRAY_RO(Y_GL_obj);
    CHK_ARRAY_RO(l_s_obj);
    CHK_ARRAY_RO(a_J_obj);
    CHK_ARRAY_RO(s_J_obj);
    CHK_ARRAY_RO(c_I_obj);
    CHK_ARRAY(a_G_obj);

    const int f_type = PyArray_TYPE(f_Gs_obj);
    const bool is_fp64 = (f_type == NPY_DOUBLE);
    const bool is_fp32 = (f_type == NPY_FLOAT);
    if (!is_fp64 && !is_fp32) {
        PyErr_SetString(PyExc_TypeError,
                        "pwlfc_add_sep_1 requires float32 or float64 f_Gs.");
        return NULL;
    }
    const int c_expected = is_fp64 ? NPY_CDOUBLE : NPY_CFLOAT;
    if (PyArray_TYPE(p0_obj) != c_expected ||
        PyArray_TYPE(p1_obj) != c_expected ||
        PyArray_TYPE(p2_obj) != c_expected ||
        PyArray_TYPE(Y_GL_obj) != f_type ||
        PyArray_TYPE(a_G_obj) != c_expected ||
        (PyArray_TYPE(c_I_obj) != f_type &&
         PyArray_TYPE(c_I_obj) != c_expected)) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_add_sep_1 array dtypes do not match precision.");
        return NULL;
    }
    const int i0_type = PyArray_TYPE(i0_obj);
    if ((i0_type != NPY_INT16 && i0_type != NPY_INT32) ||
        PyArray_TYPE(i1_obj) != i0_type || PyArray_TYPE(i2_obj) != i0_type) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_add_sep_1 requires matching int16 or int32 i0, i1, i2.");
        return NULL;
    }
    if (PyArray_TYPE(l_s_obj) != NPY_INT32 ||
        PyArray_TYPE(a_J_obj) != NPY_INT32 ||
        PyArray_TYPE(s_J_obj) != NPY_INT32) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_add_sep_1 requires int32 l_s, a_J, s_J.");
        return NULL;
    }

    int nG, nJ, nL, nsplines, natoms;
    npy_intp expected_nI;
    if (!validate_sep_common("pwlfc_add_sep_1",
                             f_Gs_obj, p0_obj, p1_obj, p2_obj,
                             i0_obj, i1_obj, i2_obj, Y_GL_obj,
                             l_s_obj, a_J_obj, s_J_obj, i0_type,
                             nG, nJ, nL, nsplines, natoms, expected_nI))
        return NULL;

    if (PyArray_SIZE(c_I_obj) < expected_nI ||
        PyArray_SIZE(a_G_obj) < (npy_intp)nG) {
        PyErr_SetString(
            PyExc_ValueError,
            "pwlfc_add_sep_1: c_I or a_G too small.");
        return NULL;
    }
    if (nG == 0 || nJ == 0)
        Py_RETURN_NONE;

    const bool is_real_pw = (PyArray_TYPE(c_I_obj) == f_type);
    const bool idx_i16 = (i0_type == NPY_INT16);
    const npy_int32 *l_s = (const npy_int32*)PyArray_DATA(l_s_obj);
    const npy_int32 *a_J = (const npy_int32*)PyArray_DATA(a_J_obj);
    const npy_int32 *s_J = (const npy_int32*)PyArray_DATA(s_J_obj);

    if (is_fp64) {
        const double *f_Gs = (const double*)PyArray_DATA(f_Gs_obj);
        const double *p0 = (const double*)PyArray_DATA(p0_obj);
        const double *p1 = (const double*)PyArray_DATA(p1_obj);
        const double *p2 = (const double*)PyArray_DATA(p2_obj);
        const double *Y_GL = (const double*)PyArray_DATA(Y_GL_obj);
        const double *c_I = (const double*)PyArray_DATA(c_I_obj);
        double *a_G = (double*)PyArray_DATA(a_G_obj);
        if (is_real_pw) {
            if (idx_i16) {
                pwlfc_add_sep_1_impl<double, true, npy_int16>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            } else {
                pwlfc_add_sep_1_impl<double, true, npy_int32>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            }
        } else {
            if (idx_i16) {
                pwlfc_add_sep_1_impl<double, false, npy_int16>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            } else {
                pwlfc_add_sep_1_impl<double, false, npy_int32>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            }
        }
    } else {
        const float *f_Gs = (const float*)PyArray_DATA(f_Gs_obj);
        const float *p0 = (const float*)PyArray_DATA(p0_obj);
        const float *p1 = (const float*)PyArray_DATA(p1_obj);
        const float *p2 = (const float*)PyArray_DATA(p2_obj);
        const float *Y_GL = (const float*)PyArray_DATA(Y_GL_obj);
        const float *c_I = (const float*)PyArray_DATA(c_I_obj);
        float *a_G = (float*)PyArray_DATA(a_G_obj);
        if (is_real_pw) {
            if (idx_i16) {
                pwlfc_add_sep_1_impl<float, true, npy_int16>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            } else {
                pwlfc_add_sep_1_impl<float, true, npy_int32>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            }
        } else {
            if (idx_i16) {
                pwlfc_add_sep_1_impl<float, false, npy_int16>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            } else {
                pwlfc_add_sep_1_impl<float, false, npy_int32>(
                    nG, nJ, nL, nsplines, natoms, cc != 0, inv_dv,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, c_I, a_G);
            }
        }
    }

    Py_RETURN_NONE;
}

PyObject *pwlfc_integrate_sep_1(PyObject *self, PyObject *args)
{
    PyArrayObject *f_Gs_obj, *p0_obj, *p1_obj, *p2_obj;
    PyArrayObject *i0_obj, *i1_obj, *i2_obj, *Y_GL_obj;
    PyArrayObject *l_s_obj, *a_J_obj, *s_J_obj, *a_G_obj, *b_I_obj;
    int is_real, cc, has_g0, add_to;

    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOiiiiO",
                          &f_Gs_obj, &p0_obj, &p1_obj, &p2_obj,
                          &i0_obj, &i1_obj, &i2_obj, &Y_GL_obj,
                          &l_s_obj, &a_J_obj, &s_J_obj,
                          &a_G_obj, &is_real, &cc, &has_g0, &add_to, &b_I_obj))
        return NULL;

    CHK_ARRAY_RO(f_Gs_obj);
    CHK_ARRAY_RO(p0_obj);
    CHK_ARRAY_RO(p1_obj);
    CHK_ARRAY_RO(p2_obj);
    CHK_ARRAY_RO(i0_obj);
    CHK_ARRAY_RO(i1_obj);
    CHK_ARRAY_RO(i2_obj);
    CHK_ARRAY_RO(Y_GL_obj);
    CHK_ARRAY_RO(l_s_obj);
    CHK_ARRAY_RO(a_J_obj);
    CHK_ARRAY_RO(s_J_obj);
    CHK_ARRAY_RO(a_G_obj);
    CHK_ARRAY(b_I_obj);

    const int f_type = PyArray_TYPE(f_Gs_obj);
    const bool is_fp64 = (f_type == NPY_DOUBLE);
    const bool is_fp32 = (f_type == NPY_FLOAT);
    if (!is_fp64 && !is_fp32) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_integrate_sep_1 requires float32 or float64 f_Gs.");
        return NULL;
    }
    const int c_expected = is_fp64 ? NPY_CDOUBLE : NPY_CFLOAT;
    const int b_expected = is_real ? f_type : c_expected;
    if (PyArray_TYPE(p0_obj) != c_expected ||
        PyArray_TYPE(p1_obj) != c_expected ||
        PyArray_TYPE(p2_obj) != c_expected ||
        PyArray_TYPE(Y_GL_obj) != f_type ||
        PyArray_TYPE(a_G_obj) != c_expected ||
        PyArray_TYPE(b_I_obj) != b_expected) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_integrate_sep_1 array dtypes do not match precision/mode.");
        return NULL;
    }
    const int i0_type = PyArray_TYPE(i0_obj);
    if ((i0_type != NPY_INT16 && i0_type != NPY_INT32) ||
        PyArray_TYPE(i1_obj) != i0_type || PyArray_TYPE(i2_obj) != i0_type) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_integrate_sep_1 requires matching int16/int32 i0, i1, i2.");
        return NULL;
    }
    if (PyArray_TYPE(l_s_obj) != NPY_INT32 ||
        PyArray_TYPE(a_J_obj) != NPY_INT32 ||
        PyArray_TYPE(s_J_obj) != NPY_INT32) {
        PyErr_SetString(
            PyExc_TypeError,
            "pwlfc_integrate_sep_1 requires int32 l_s, a_J, s_J.");
        return NULL;
    }

    int nG, nJ, nL, nsplines, natoms;
    npy_intp expected_nI;
    if (!validate_sep_common("pwlfc_integrate_sep_1",
                             f_Gs_obj, p0_obj, p1_obj, p2_obj,
                             i0_obj, i1_obj, i2_obj, Y_GL_obj,
                             l_s_obj, a_J_obj, s_J_obj, i0_type,
                             nG, nJ, nL, nsplines, natoms, expected_nI))
        return NULL;

    if (PyArray_SIZE(a_G_obj) < (npy_intp)nG ||
        PyArray_SIZE(b_I_obj) < expected_nI ||
        PyArray_SIZE(b_I_obj) > INT_MAX) {
        PyErr_SetString(
            PyExc_ValueError,
            "pwlfc_integrate_sep_1: a_G or b_I too small.");
        return NULL;
    }
    const int nI = (int)PyArray_SIZE(b_I_obj);

    const bool idx_i16 = (i0_type == NPY_INT16);
    const npy_int32 *l_s = (const npy_int32*)PyArray_DATA(l_s_obj);
    const npy_int32 *a_J = (const npy_int32*)PyArray_DATA(a_J_obj);
    const npy_int32 *s_J = (const npy_int32*)PyArray_DATA(s_J_obj);

    if (is_fp64) {
        const double *f_Gs = (const double*)PyArray_DATA(f_Gs_obj);
        const double *p0 = (const double*)PyArray_DATA(p0_obj);
        const double *p1 = (const double*)PyArray_DATA(p1_obj);
        const double *p2 = (const double*)PyArray_DATA(p2_obj);
        const double *Y_GL = (const double*)PyArray_DATA(Y_GL_obj);
        const double *a_G = (const double*)PyArray_DATA(a_G_obj);
        double *b_I = (double*)PyArray_DATA(b_I_obj);
        if (is_real) {
            if (idx_i16) {
                pwlfc_integrate_sep_1_impl<double, true, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            } else {
                pwlfc_integrate_sep_1_impl<double, true, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            }
        } else {
            if (idx_i16) {
                pwlfc_integrate_sep_1_impl<double, false, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            } else {
                pwlfc_integrate_sep_1_impl<double, false, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            }
        }
    } else {
        const float *f_Gs = (const float*)PyArray_DATA(f_Gs_obj);
        const float *p0 = (const float*)PyArray_DATA(p0_obj);
        const float *p1 = (const float*)PyArray_DATA(p1_obj);
        const float *p2 = (const float*)PyArray_DATA(p2_obj);
        const float *Y_GL = (const float*)PyArray_DATA(Y_GL_obj);
        const float *a_G = (const float*)PyArray_DATA(a_G_obj);
        float *b_I = (float*)PyArray_DATA(b_I_obj);
        if (is_real) {
            if (idx_i16) {
                pwlfc_integrate_sep_1_impl<float, true, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            } else {
                pwlfc_integrate_sep_1_impl<float, true, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            }
        } else {
            if (idx_i16) {
                pwlfc_integrate_sep_1_impl<float, false, npy_int16>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int16*)PyArray_DATA(i0_obj),
                    (const npy_int16*)PyArray_DATA(i1_obj),
                    (const npy_int16*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            } else {
                pwlfc_integrate_sep_1_impl<float, false, npy_int32>(
                    nG, nJ, nL, nsplines, nI, natoms,
                    cc != 0, has_g0 != 0, add_to != 0,
                    f_Gs, p0, p1, p2,
                    (const npy_int32*)PyArray_DATA(i0_obj),
                    (const npy_int32*)PyArray_DATA(i1_obj),
                    (const npy_int32*)PyArray_DATA(i2_obj),
                    Y_GL, l_s, a_J, s_J, a_G, b_I);
            }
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
