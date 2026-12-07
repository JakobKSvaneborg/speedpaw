/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2009  CAMd
 *  Please see the accompanying LICENSE file for further information. */

#include "python_utils.h"
#include "array.h"
#include "extensions.h"
#include "bmgs/bmgs.h"
#include "spline.h"
#include <cstddef>
#include <cmath>
#include <cassert>
#include <cstring>
#include <vector>

namespace {

constexpr int TCI_NATIVE_SH_LMAX = 12;

struct SolidHarmonicNorms {
    double norm[(TCI_NATIVE_SH_LMAX + 1) * (TCI_NATIVE_SH_LMAX + 1)];
    SolidHarmonicNorms() {
        constexpr double inv_4pi = 1.0 / (4.0 * 3.1415926535897932384626433832795);
        constexpr double sqrt2 = 1.4142135623730950488016887242097;
        for (int l = 0; l <= TCI_NATIVE_SH_LMAX; l++) {
            double fac = 1.0;  // (l - m)! / (l + m)!
            double base = (2 * l + 1) * inv_4pi;
            norm[l * (TCI_NATIVE_SH_LMAX + 1) + 0] = std::sqrt(base);
            for (int m = 1; m <= l; m++) {
                fac /= static_cast<double>((l - m + 1) * (l + m));
                norm[l * (TCI_NATIVE_SH_LMAX + 1) + m] =
                    std::sqrt(base * fac) * sqrt2;
            }
        }
    }
};

static const SolidHarmonicNorms g_sh_norms;

inline void eval_solid_harmonics_native(
    int lmax,
    double x, double y, double z,
    bool need_deriv,
    double* rlY_L,
    double* drlYdR_Lc)
{
    constexpr int LD = TCI_NATIVE_SH_LMAX + 2;
    double C[TCI_NATIVE_SH_LMAX + 1][LD] = {};
    double S[TCI_NATIVE_SH_LMAX + 1][LD] = {};
    const double r2 = x * x + y * y + z * z;

    C[0][0] = 1.0;
    S[0][0] = 0.0;
    for (int m = 1; m <= lmax; m++) {
        const double f = static_cast<double>(2 * m - 1);
        C[m][m] = f * (x * C[m - 1][m - 1] - y * S[m - 1][m - 1]);
        S[m][m] = f * (y * C[m - 1][m - 1] + x * S[m - 1][m - 1]);
    }
    for (int m = 0; m < lmax; m++) {
        const double f1 = static_cast<double>(2 * m + 1) * z;
        C[m + 1][m] = f1 * C[m][m];
        S[m + 1][m] = f1 * S[m][m];
        for (int l = m + 2; l <= lmax; l++) {
            const double inv_lm = 1.0 / static_cast<double>(l - m);
            const double c1 = static_cast<double>(2 * l - 1) * z;
            const double c2 = static_cast<double>(l + m - 1) * r2;
            C[l][m] = (c1 * C[l - 1][m] - c2 * C[l - 2][m]) * inv_lm;
            S[l][m] = (c1 * S[l - 1][m] - c2 * S[l - 2][m]) * inv_lm;
        }
    }

    for (int l = 0; l <= lmax; l++) {
        const int L0 = l * l;
        const double* nrm_l = &g_sh_norms.norm[l * (TCI_NATIVE_SH_LMAX + 1)];
        rlY_L[L0 + l] = nrm_l[0] * C[l][0];
        for (int m = 1; m <= l; m++) {
            const double nm = nrm_l[m];
            rlY_L[L0 + l + m] = nm * C[l][m];
            rlY_L[L0 + l - m] = nm * S[l][m];
        }
    }

    if (!need_deriv)
        return;

    drlYdR_Lc[0] = 0.0;
    drlYdR_Lc[1] = 0.0;
    drlYdR_Lc[2] = 0.0;
    for (int l = 1; l <= lmax; l++) {
        const int L0 = l * l;
        const double* nrm_l = &g_sh_norms.norm[l * (TCI_NATIVE_SH_LMAX + 1)];
        // m == 0
        {
            const double n0 = nrm_l[0];
            double* d0 = drlYdR_Lc + (L0 + l) * 3;
            d0[0] = (l >= 2) ? (-n0 * C[l - 1][1]) : 0.0;
            d0[1] = (l >= 2) ? (-n0 * S[l - 1][1]) : 0.0;
            d0[2] = n0 * static_cast<double>(l) * C[l - 1][0];
        }
        for (int m = 1; m <= l; m++) {
            const double nm = nrm_l[m];
            const double cp_r = (m + 1 <= l - 1) ? -C[l - 1][m + 1] : 0.0;
            const double cp_i = (m + 1 <= l - 1) ? -S[l - 1][m + 1] : 0.0;
            const double fac = static_cast<double>((l + m) * (l + m - 1));
            const double cm_r = (m - 1 <= l - 1) ? fac * C[l - 1][m - 1] : 0.0;
            const double cm_i = (m - 1 <= l - 1) ? fac * S[l - 1][m - 1] : 0.0;
            const double cz = (m <= l - 1) ? static_cast<double>(l + m) * C[l - 1][m] : 0.0;
            const double sz = (m <= l - 1) ? static_cast<double>(l + m) * S[l - 1][m] : 0.0;

            double* dC = drlYdR_Lc + (L0 + l + m) * 3;
            dC[0] = nm * 0.5 * (cp_r + cm_r);
            dC[1] = nm * 0.5 * (cp_i - cm_i);
            dC[2] = nm * cz;

            double* dS = drlYdR_Lc + (L0 + l - m) * 3;
            dS[0] = nm * 0.5 * (cp_i + cm_i);
            dS[1] = nm * (-0.5 * (cp_r - cm_r));
            dS[2] = nm * sz;
        }
    }
}

}  // namespace


//                    +-----------n
//  +----m   +----m   | +----c+m  |
//  |    |   |    |   | |    |    |
//  |  b | = |  v | * | |  a |    |
//  |    |   |    |   | |    |    |
//  0----+   0----+   | c----+    |
//                    |           |
//                    0-----------+
void cut(const double* a, const int n[3], const int c[3],
         const double* v,
         double* b, const int m[3])
{
  a += c[2] + (c[1] + c[0] * n[1]) * n[2];
  for (int i0 = 0; i0 < m[0]; i0++)
    {
      for (int i1 = 0; i1 < m[1]; i1++)
        {
          for (int i2 = 0; i2 < m[2]; i2++)
            b[i2] = v[i2] * a[i2];
          a += n[2];
          b += m[2];
          v += m[2];
        }
      a += n[2] * (n[1] - m[1]);
    }
}


PyObject *tci_overlap(PyObject *self, PyObject *args)
{
    /*
    Calculate two-center integral overlaps:

             --       --          l      _
      X   =  >  s (r) >  G       r  Y   (r)
       LL'   --  l    --  LL'L''     L''
              l       L''

    or derivatives

    / dX \       ^ --        --        l     _
    | -- |    =  R >   s'(r) > G      r Y   (r)
    \ dR /LL'      --   l    -- LL'L''   L''
                    l        L''
                                           l  _
                   --       --        / d r Y(r) \
                 + >  s (r) > G       | -----    |    ,
                   --  l    -- LL'L'' \   dR     /L''
                    l       L''
                                                        ^
    where dR denotes movement of one of the centers and R is a unit vector
    parallel to the displacement vector r.

    Without derivatives, Rhat_c_obj, drLYdR_Lc_obj, and dxdR_cmi_obj must still
    be numpy arrays but are otherwise ignored (may have size 0).

    With derivatives, x_mi_obj can be likewise ignored.

    */

    int la, lb;
    PyArrayObject *G_LLL_obj;
    PyObject *spline_l;
    double r;

    PyArrayObject *rlY_L_obj, *x_mi_obj;
    int is_derivative;
    PyArrayObject *Rhat_c_obj, *drlYdR_Lc_obj, *dxdR_cmi_obj;

    if (!PyArg_ParseTuple(args, "iiOOdOOiOOO", &la, &lb, &G_LLL_obj, &spline_l,
                          &r, &rlY_L_obj, &x_mi_obj,
                          &is_derivative,
                          &Rhat_c_obj, &drlYdR_Lc_obj,
                          &dxdR_cmi_obj))
        return NULL;

    CHK_ARRAY(G_LLL_obj);
    CHK_ARRAY(rlY_L_obj);
    // x_mi can be non-contiguous
    assert(PyArray_Check(x_mi_obj));
    CHK_ARRAY(Rhat_c_obj);
    CHK_ARRAY(drlYdR_Lc_obj);
    // dxdR_cmi_obj can be non-contigous;
    assert(PyArray_Check(dxdR_cmi_obj));

    SplineObject *spline_obj;
    bmgsspline *spline;

    double *x_mi = (double *) PyArray_DATA(x_mi_obj);
    double *G_LLL = (double *) PyArray_DATA(G_LLL_obj);
    double *rlY_L = (double *) PyArray_DATA(rlY_L_obj);

    double *Rhat_c = (double *) PyArray_DATA(Rhat_c_obj);
    double *drlYdR_Lc = (double *) PyArray_DATA(drlYdR_Lc_obj);
    double *dxdR_cmi = (double *) PyArray_DATA(dxdR_cmi_obj);

    int Lastart = la * la;
    int Lbstart = lb * lb;

    int l = (la + lb) % 2;
    int nsplines = PyList_Size(spline_l);
    int ispline;

    int itemsize = PyArray_ITEMSIZE(G_LLL_obj);
    npy_intp *strides = PyArray_STRIDES(G_LLL_obj);
    npy_intp *xstrides = PyArray_STRIDES(x_mi_obj);
    int stride0 = strides[0] / itemsize;
    int stride1 = strides[1] / itemsize;
    int xstride = xstrides[0] / itemsize;

    G_LLL += Lastart * stride0 + Lbstart * stride1;

    for(ispline=0; ispline < nsplines; ispline++, l+=2) {
        int Lstart = l * l;
        spline_obj = (SplineObject*)PyList_GET_ITEM(spline_l, ispline);
        spline = &spline_obj->spline;
        double s, dsdr;
        if(is_derivative) {
            bmgs_get_value_and_derivative(spline, r, &s, &dsdr);
        } else {
            s = bmgs_splinevalue(spline, r);
        }

        if(fabs(s) < 1e-10) {
            continue;
        }

        int nm1 = 2 * la + 1;
        int nm2 = 2 * lb + 1;

        int m1, m2, L;
        int nL = 2 * l + 1;
        double srlY_L[2 * l + 1];  // Variable but very small alloc on stack
        for(L=0; L < nL; L++) {
            srlY_L[L] = s * rlY_L[Lstart + L];
        }

        if(!is_derivative) {
            for(m1=0; m1 < nm1; m1++) {
                for(m2=0; m2 < nm2; m2++) {
                    double x = 0.0;
                    for(L=0; L < nL; L++) {
                        x += G_LLL[stride0 * m1 + stride1 * m2 + Lstart + L] * srlY_L[L];
                    }
                    x_mi[m1 * xstride + m2] += x;
                }
            }
            continue;
        }

        // Derivative only
        int c;

        npy_intp *dxdRstrides = PyArray_STRIDES(dxdR_cmi_obj);
        int dxdRstride0 = dxdRstrides[0] / itemsize;
        int dxdRstride1 = dxdRstrides[1] / itemsize;

        double dsdr_Rhat_c[3];
        for(c=0; c < 3; c++) {
            dsdr_Rhat_c[c] = dsdr * Rhat_c[c];
        }

        double s_drlYdR_Lc[nL * 3];
        for(L=0; L < nL; L++) {
            for(c=0; c < 3; c++) {
                s_drlYdR_Lc[L * 3 + c] = s * drlYdR_Lc[(Lstart + L) * 3 + c];
            }
        }

        // This loop can probably be written a lot better, but it turns out
        // it is so fast that we need not worry for a long time.
        for(m1=0; m1 < nm1; m1++) {
            for(m2=0; m2 < nm2; m2++) {
                double GrlY_mi = 0.0;
                for(L=0; L < nL; L++) {
                    GrlY_mi += G_LLL[stride0 * m1 + stride1 * m2 + Lstart + L] * rlY_L[Lstart + L];
                }
                for(c=0; c < 3; c++) {
                    double derivative = 0.0;
                    derivative += dsdr_Rhat_c[c] * GrlY_mi;
                    for(L=0; L < nL; L++) {
                        derivative += G_LLL[stride0 * m1 + stride1 * m2 + Lstart + L] * s_drlYdR_Lc[L * 3 + c];
                    }
                    dxdR_cmi[dxdRstride0 * c + dxdRstride1 * m1 + m2] += derivative;
                }
            }
        }
    }

    Py_RETURN_NONE;
}


PyObject *tci_overlap_batch(PyObject *self, PyObject *args)
{
    /*
    Batched evaluation of all shell pairs in a TwoSiteOverlapExpansions
    object, eliminating per-shell-pair Python slicing and dispatch overhead.
    */
    PyArrayObject *la_obj, *lb_obj, *m1_obj, *m2_obj, *sp_off_obj;
    PyObject *spline_flat;
    PyArrayObject *G_LLL_obj;
    double r;
    PyObject *rlY_L_py, *x_MM_py;
    int is_derivative;
    PyObject *Rhat_c_py, *drlYdR_Lc_py, *dxdR_cMM_py;
    PyObject *R_c_py = Py_None;
    PyObject *phases_q_py = Py_None;
    PyObject *dst_q_py = Py_None;

    if (!PyArg_ParseTuple(args, "OOOOOOOdOOiOOO|OOO",
                          &la_obj, &lb_obj, &m1_obj, &m2_obj, &sp_off_obj,
                          &spline_flat, &G_LLL_obj, &r,
                          &rlY_L_py, &x_MM_py, &is_derivative,
                          &Rhat_c_py, &drlYdR_Lc_py, &dxdR_cMM_py,
                          &R_c_py, &phases_q_py, &dst_q_py))
        return NULL;

    if (!PyArray_Check(la_obj) || !PyArray_ISCARRAY_RO(la_obj) ||
        PyArray_TYPE(la_obj) != NPY_INT ||
        !PyArray_Check(lb_obj) || !PyArray_ISCARRAY_RO(lb_obj) ||
        PyArray_TYPE(lb_obj) != NPY_INT ||
        !PyArray_Check(m1_obj) || !PyArray_ISCARRAY_RO(m1_obj) ||
        PyArray_TYPE(m1_obj) != NPY_INT ||
        !PyArray_Check(m2_obj) || !PyArray_ISCARRAY_RO(m2_obj) ||
        PyArray_TYPE(m2_obj) != NPY_INT ||
        !PyArray_Check(sp_off_obj) || !PyArray_ISCARRAY_RO(sp_off_obj) ||
        PyArray_TYPE(sp_off_obj) != NPY_INT ||
        !PyList_Check(spline_flat)) {
        PyErr_SetString(PyExc_TypeError,
                        "tci_overlap_batch expects intc descriptor arrays and spline list.");
        return NULL;
    }

    if (!PyArray_Check(G_LLL_obj) || !PyArray_ISCARRAY_RO(G_LLL_obj) ||
        PyArray_TYPE(G_LLL_obj) != NPY_DOUBLE || PyArray_NDIM(G_LLL_obj) != 3) {
        PyErr_SetString(PyExc_TypeError,
                        "tci_overlap_batch expects contiguous 3D float64 G_LLL.");
        return NULL;
    }

    const bool use_native_sh = (rlY_L_py == Py_None && R_c_py != Py_None);
    const bool use_dst_q = (dst_q_py != Py_None);

    npy_intp npairs = PyArray_SIZE(la_obj);
    if (npairs == 0)
        Py_RETURN_NONE;
    if (PyArray_SIZE(lb_obj) != npairs ||
        PyArray_SIZE(m1_obj) != npairs ||
        PyArray_SIZE(m2_obj) != npairs ||
        PyArray_SIZE(sp_off_obj) < npairs + 1) {
        PyErr_SetString(PyExc_ValueError,
                        "Descriptor array length mismatch in tci_overlap_batch.");
        return NULL;
    }

    const int *la_p = (const int *)PyArray_DATA(la_obj);
    const int *lb_p = (const int *)PyArray_DATA(lb_obj);
    const int *m1_p = (const int *)PyArray_DATA(m1_obj);
    const int *m2_p = (const int *)PyArray_DATA(m2_obj);
    const int *sp_off = (const int *)PyArray_DATA(sp_off_obj);
    const Py_ssize_t n_splines = PyList_GET_SIZE(spline_flat);
    if (sp_off[0] < 0 || sp_off[npairs] > n_splines) {
        PyErr_SetString(PyExc_ValueError,
                        "Invalid spline offsets in tci_overlap_batch.");
        return NULL;
    }

    const double *G_LLL_root = (const double *)PyArray_DATA(G_LLL_obj);
    const npy_intp g_dim0 = PyArray_DIMS(G_LLL_obj)[0];
    const npy_intp g_dim1 = PyArray_DIMS(G_LLL_obj)[1];
    const npy_intp g_dim2 = PyArray_DIMS(G_LLL_obj)[2];
    const npy_intp g_itemsize = PyArray_ITEMSIZE(G_LLL_obj);
    const npy_intp *gstrides = PyArray_STRIDES(G_LLL_obj);
    const ptrdiff_t stride0 = gstrides[0] / g_itemsize;
    const ptrdiff_t stride1 = gstrides[1] / g_itemsize;

    double rlY_native[(TCI_NATIVE_SH_LMAX + 1) * (TCI_NATIVE_SH_LMAX + 1)];
    double drlY_native[(TCI_NATIVE_SH_LMAX + 1) * (TCI_NATIVE_SH_LMAX + 1) * 3];
    double Rhat_native[3] = {0.0, 0.0, 0.0};
    const double *rlY_L = nullptr;
    npy_intp n_rly = 0;
    const double *Rhat_c = nullptr;
    const double *drlYdR_Lc = nullptr;
    npy_intp n_drly = 0;

    // Pre-validate non-output per-pair descriptor bounds and compute lmax_req
    // before accessing any spline or spherical harmonic arrays.
    int lmax_req = 0;
    for (npy_intp p = 0; p < npairs; p++) {
        const int la = la_p[p];
        const int lb = lb_p[p];
        const int M1 = m1_p[p];
        const int M2 = m2_p[p];
        const int sp0 = sp_off[p];
        const int sp1 = sp_off[p + 1];
        if (la < 0 || lb < 0 || M1 < 0 || M2 < 0 ||
            sp0 < 0 || sp1 < sp0 || sp1 > n_splines) {
            PyErr_SetString(PyExc_ValueError,
                            "Invalid shell descriptor or non-monotone spline offset in tci_overlap_batch.");
            return NULL;
        }
        if ((npy_intp)((la + 1) * (la + 1)) > g_dim0 ||
            (npy_intp)((lb + 1) * (lb + 1)) > g_dim1) {
            PyErr_SetString(PyExc_ValueError,
                            "G_LLL dimensions too small for (la, lb) in tci_overlap_batch.");
            return NULL;
        }
        if (sp1 > sp0) {
            const int lm = (la + lb) % 2 + 2 * (sp1 - sp0 - 1);
            if (lm > lmax_req)
                lmax_req = lm;
            for (int isp = sp0; isp < sp1; isp++) {
                PyObject *sp_item = PyList_GET_ITEM(spline_flat, isp);
                if (!PyObject_TypeCheck(sp_item, &SplineType)) {
                    PyErr_SetString(PyExc_TypeError,
                                    "spline_flat must contain only Spline objects in tci_overlap_batch.");
                    return NULL;
                }
            }
        }
    }

    if (use_native_sh) {
        if (!PyArray_Check(R_c_py) || !PyArray_ISCARRAY_RO((PyArrayObject*)R_c_py) ||
            PyArray_TYPE((PyArrayObject*)R_c_py) != NPY_DOUBLE ||
            PyArray_SIZE((PyArrayObject*)R_c_py) < 3) {
            PyErr_SetString(PyExc_TypeError,
                            "tci_overlap_batch expects contiguous float64 R_c of length >= 3.");
            return NULL;
        }
        if (lmax_req > TCI_NATIVE_SH_LMAX) {
            PyErr_SetString(PyExc_ValueError,
                            "Angular momentum exceeds native solid harmonic limit.");
            return NULL;
        }
        const double* R_c = (const double*)PyArray_DATA((PyArrayObject*)R_c_py);
        const double rx = R_c[0], ry = R_c[1], rz = R_c[2];
        if (r < 0.0)
            r = std::sqrt(rx * rx + ry * ry + rz * rz);
        if (r > 0.0) {
            const double inv_r = 1.0 / r;
            Rhat_native[0] = rx * inv_r;
            Rhat_native[1] = ry * inv_r;
            Rhat_native[2] = rz * inv_r;
        }
        eval_solid_harmonics_native(
            lmax_req, rx, ry, rz, is_derivative != 0,
            rlY_native, drlY_native);
        rlY_L = rlY_native;
        n_rly = (npy_intp)(lmax_req + 1) * (lmax_req + 1);
        Rhat_c = Rhat_native;
        drlYdR_Lc = drlY_native;
        n_drly = n_rly;
    } else {
        PyArrayObject *rlY_L_obj = (PyArrayObject *)rlY_L_py;
        if (!PyArray_Check(rlY_L_obj) || !PyArray_ISCARRAY_RO(rlY_L_obj) ||
            PyArray_TYPE(rlY_L_obj) != NPY_DOUBLE || PyArray_NDIM(rlY_L_obj) != 1) {
            PyErr_SetString(PyExc_TypeError,
                            "tci_overlap_batch expects contiguous 1D float64 rlY_L.");
            return NULL;
        }
        rlY_L = (const double *)PyArray_DATA(rlY_L_obj);
        n_rly = PyArray_DIMS(rlY_L_obj)[0];
        if (is_derivative) {
            PyArrayObject *Rhat_c_obj = (PyArrayObject *)Rhat_c_py;
            PyArrayObject *drlYdR_Lc_obj = (PyArrayObject *)drlYdR_Lc_py;
            if (!PyArray_Check(Rhat_c_obj) || !PyArray_ISCARRAY_RO(Rhat_c_obj) ||
                PyArray_TYPE(Rhat_c_obj) != NPY_DOUBLE ||
                PyArray_SIZE(Rhat_c_obj) < 3) {
                PyErr_SetString(PyExc_TypeError,
                                "tci_overlap_batch expects contiguous float64 Rhat_c of length >= 3.");
                return NULL;
            }
            if (!PyArray_Check(drlYdR_Lc_obj) ||
                !PyArray_ISCARRAY_RO(drlYdR_Lc_obj) ||
                PyArray_TYPE(drlYdR_Lc_obj) != NPY_DOUBLE) {
                PyErr_SetString(PyExc_TypeError,
                                "tci_overlap_batch expects contiguous float64 drlYdR_Lc.");
                return NULL;
            }
            const int drly_ndim = PyArray_NDIM(drlYdR_Lc_obj);
            if (drly_ndim == 1) {
                if (PyArray_DIMS(drlYdR_Lc_obj)[0] % 3 != 0) {
                    PyErr_SetString(PyExc_ValueError,
                                    "1D drlYdR_Lc length must be a multiple of 3 in tci_overlap_batch.");
                    return NULL;
                }
                n_drly = PyArray_DIMS(drlYdR_Lc_obj)[0] / 3;
            } else if (drly_ndim == 2 && PyArray_DIMS(drlYdR_Lc_obj)[1] == 3) {
                n_drly = PyArray_DIMS(drlYdR_Lc_obj)[0];
            } else {
                PyErr_SetString(PyExc_TypeError,
                                "tci_overlap_batch expects contiguous (3*L,) or (L, 3) float64 drlYdR_Lc.");
                return NULL;
            }
            Rhat_c = (const double *)PyArray_DATA(Rhat_c_obj);
            drlYdR_Lc = (const double *)PyArray_DATA(drlYdR_Lc_obj);
        }
    }

    double *x_MM = nullptr;
    ptrdiff_t xstride0 = 0, xstride1 = 1;
    double *dxdR_cMM = nullptr;
    ptrdiff_t dstride0 = 0, dstride1 = 0, dstride2 = 1;
    npy_intp out_M1 = 0, out_M2 = 0;

    // Optional direct Bloch phase accumulation destination
    PyArrayObject *dst_q_obj = nullptr;
    const double_complex *phases_q = nullptr;
    npy_intp nq = 0;
    int dst_q_type = 0;
    bool direct_to_dst_q = false;
    double blk_stack[1024];
    std::vector<double> blk_vec;

    if (use_dst_q) {
        dst_q_obj = (PyArrayObject *)dst_q_py;
        const int exp_ndim = is_derivative ? 4 : 3;
        if (!PyArray_Check(dst_q_obj) || !PyArray_ISCARRAY(dst_q_obj) ||
            PyArray_NDIM(dst_q_obj) != exp_ndim) {
            PyErr_SetString(PyExc_TypeError,
                            "dst_q must be a writeable C-contiguous 3D/4D array in tci_overlap_batch.");
            return NULL;
        }
        dst_q_type = PyArray_TYPE(dst_q_obj);
        if (dst_q_type != NPY_DOUBLE && dst_q_type != NPY_CDOUBLE) {
            PyErr_SetString(PyExc_TypeError,
                            "dst_q must have float64 or complex128 dtype in tci_overlap_batch.");
            return NULL;
        }
        nq = PyArray_DIMS(dst_q_obj)[0];
        if (is_derivative) {
            if (PyArray_DIMS(dst_q_obj)[1] != 3) {
                PyErr_SetString(PyExc_ValueError,
                                "dst_q must have shape (nq, 3, M1, M2) for derivatives.");
                return NULL;
            }
            out_M1 = PyArray_DIMS(dst_q_obj)[2];
            out_M2 = PyArray_DIMS(dst_q_obj)[3];
        } else {
            out_M1 = PyArray_DIMS(dst_q_obj)[1];
            out_M2 = PyArray_DIMS(dst_q_obj)[2];
        }
        if (phases_q_py != Py_None) {
            PyArrayObject *ph_obj = (PyArrayObject *)phases_q_py;
            if (!PyArray_Check(ph_obj) || !PyArray_ISCARRAY_RO(ph_obj) ||
                PyArray_TYPE(ph_obj) != NPY_CDOUBLE ||
                PyArray_NDIM(ph_obj) != 1 || PyArray_SIZE(ph_obj) != nq) {
                PyErr_SetString(PyExc_TypeError,
                                "phases_q must be 1D contiguous complex128 of length nq.");
                return NULL;
            }
            if (dst_q_type != NPY_CDOUBLE) {
                PyErr_SetString(PyExc_TypeError,
                                "Complex phases_q requires complex128 dst_q.");
                return NULL;
            }
            phases_q = (const double_complex *)PyArray_DATA(ph_obj);
        } else if (nq != 1) {
            PyErr_SetString(PyExc_ValueError,
                            "Null phases requires nq == 1 in tci_overlap_batch.");
            return NULL;
        }
        if (nq == 0 || out_M1 == 0 || out_M2 == 0)
            Py_RETURN_NONE;

        if (dst_q_type == NPY_DOUBLE && phases_q == nullptr && nq == 1) {
            direct_to_dst_q = true;
            if (!is_derivative) {
                x_MM = (double *)PyArray_DATA(dst_q_obj);
                xstride0 = out_M2;
                xstride1 = 1;
            } else {
                dxdR_cMM = (double *)PyArray_DATA(dst_q_obj);
                dstride0 = out_M1 * out_M2;
                dstride1 = out_M2;
                dstride2 = 1;
            }
        } else {
            const size_t n_blk = (size_t)(is_derivative ? 3 : 1) *
                                 (size_t)out_M1 * (size_t)out_M2;
            double *blk_ptr = blk_stack;
            if (n_blk > 1024) {
                blk_vec.assign(n_blk, 0.0);
                blk_ptr = blk_vec.data();
            } else {
                std::memset(blk_ptr, 0, n_blk * sizeof(double));
            }
            if (!is_derivative) {
                x_MM = blk_ptr;
                xstride0 = out_M2;
                xstride1 = 1;
            } else {
                dxdR_cMM = blk_ptr;
                dstride0 = out_M1 * out_M2;
                dstride1 = out_M2;
                dstride2 = 1;
            }
        }
    } else if (!is_derivative) {
        PyArrayObject *x_MM_obj = (PyArrayObject *)x_MM_py;
        if (!PyArray_Check(x_MM_obj) || PyArray_TYPE(x_MM_obj) != NPY_DOUBLE ||
            PyArray_NDIM(x_MM_obj) != 2 || !PyArray_ISWRITEABLE(x_MM_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "tci_overlap_batch expects writeable 2D float64 x_MM.");
            return NULL;
        }
        const npy_intp x_itemsize = PyArray_ITEMSIZE(x_MM_obj);
        const npy_intp *xstrides = PyArray_STRIDES(x_MM_obj);
        if (xstrides[0] % x_itemsize != 0 || xstrides[1] % x_itemsize != 0) {
            PyErr_SetString(PyExc_ValueError,
                            "Unaligned strides for x_MM in tci_overlap_batch.");
            return NULL;
        }
        x_MM = (double *)PyArray_DATA(x_MM_obj);
        xstride0 = xstrides[0] / x_itemsize;
        xstride1 = xstrides[1] / x_itemsize;
        out_M1 = PyArray_DIMS(x_MM_obj)[0];
        out_M2 = PyArray_DIMS(x_MM_obj)[1];
    } else {
        PyArrayObject *dxdR_cMM_obj = (PyArrayObject *)dxdR_cMM_py;
        if (!PyArray_Check(dxdR_cMM_obj) ||
            PyArray_TYPE(dxdR_cMM_obj) != NPY_DOUBLE ||
            PyArray_NDIM(dxdR_cMM_obj) != 3 ||
            PyArray_DIMS(dxdR_cMM_obj)[0] < 3 ||
            !PyArray_ISWRITEABLE(dxdR_cMM_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "tci_overlap_batch expects writeable (3, M1, M2) float64 dxdR_cMM.");
            return NULL;
        }
        const npy_intp d_itemsize = PyArray_ITEMSIZE(dxdR_cMM_obj);
        const npy_intp *dstrides = PyArray_STRIDES(dxdR_cMM_obj);
        if (dstrides[0] % d_itemsize != 0 || dstrides[1] % d_itemsize != 0 ||
            dstrides[2] % d_itemsize != 0) {
            PyErr_SetString(PyExc_ValueError,
                            "Unaligned strides for dxdR_cMM in tci_overlap_batch.");
            return NULL;
        }
        dxdR_cMM = (double *)PyArray_DATA(dxdR_cMM_obj);
        dstride0 = dstrides[0] / d_itemsize;
        dstride1 = dstrides[1] / d_itemsize;
        dstride2 = dstrides[2] / d_itemsize;
        out_M1 = PyArray_DIMS(dxdR_cMM_obj)[1];
        out_M2 = PyArray_DIMS(dxdR_cMM_obj)[2];
    }

    // Pre-validate per-pair output and spherical-harmonic / Gaunt bounds.
    for (npy_intp p = 0; p < npairs; p++) {
        const int la = la_p[p];
        const int lb = lb_p[p];
        const int M1 = m1_p[p];
        const int M2 = m2_p[p];
        const int sp0 = sp_off[p];
        const int sp1 = sp_off[p + 1];
        const int nm1 = 2 * la + 1;
        const int nm2 = 2 * lb + 1;
        if ((npy_intp)(M1 + nm1) > out_M1 || (npy_intp)(M2 + nm2) > out_M2) {
            PyErr_SetString(PyExc_ValueError,
                            "Output matrix too small for shell descriptors in tci_overlap_batch.");
            return NULL;
        }
        if (sp1 > sp0) {
            const int l_max = (la + lb) % 2 + 2 * (sp1 - sp0 - 1);
            const npy_intp req_L = (npy_intp)(l_max + 1) * (l_max + 1);
            if (req_L > g_dim2 || req_L > n_rly ||
                (is_derivative && req_L > n_drly)) {
                PyErr_SetString(PyExc_ValueError,
                                "Spherical harmonic / Gaunt array too short in tci_overlap_batch.");
                return NULL;
            }
        }
    }

    double srlY_stack[64];
    double s_drlYdR_stack[64 * 3];
    std::vector<double> srlY_vec;
    std::vector<double> s_drlYdR_vec;

    for (npy_intp p = 0; p < npairs; p++) {
        const int la = la_p[p];
        const int lb = lb_p[p];
        const int nm1 = 2 * la + 1;
        const int nm2 = 2 * lb + 1;
        const int M1 = m1_p[p];
        const int M2 = m2_p[p];
        const int sp0 = sp_off[p];
        const int sp1 = sp_off[p + 1];

        const double *G_LLL = G_LLL_root + (ptrdiff_t)(la * la) * stride0
                                         + (ptrdiff_t)(lb * lb) * stride1;
        int l = (la + lb) % 2;

        for (int isp = sp0; isp < sp1; isp++, l += 2) {
            const int Lstart = l * l;
            SplineObject *spline_obj =
                (SplineObject *)PyList_GET_ITEM(spline_flat, isp);
            bmgsspline *spline = &spline_obj->spline;
            double s, dsdr = 0.0;
            if (is_derivative) {
                bmgs_get_value_and_derivative(spline, r, &s, &dsdr);
            } else {
                s = bmgs_splinevalue(spline, r);
            }
            if (fabs(s) < 1e-10)
                continue;

            const int nL = 2 * l + 1;
            if (!is_derivative) {
                double *srlY_L = srlY_stack;
                if (nL > 64) {
                    srlY_vec.resize(nL);
                    srlY_L = srlY_vec.data();
                }
                for (int L = 0; L < nL; L++)
                    srlY_L[L] = s * rlY_L[Lstart + L];

                double *x_blk = x_MM + (ptrdiff_t)M1 * xstride0 + (ptrdiff_t)M2 * xstride1;
                for (int m1 = 0; m1 < nm1; m1++) {
                    const double *G_m1 = G_LLL + (ptrdiff_t)m1 * stride0 + Lstart;
                    double *x_row = x_blk + (ptrdiff_t)m1 * xstride0;
                    for (int m2 = 0; m2 < nm2; m2++) {
                        const double *G_m12 = G_m1 + (ptrdiff_t)m2 * stride1;
                        double acc = 0.0;
                        for (int L = 0; L < nL; L++)
                            acc += G_m12[L] * srlY_L[L];
                        x_row[(ptrdiff_t)m2 * xstride1] += acc;
                    }
                }
            } else {
                double dsdr_Rhat_c[3] = {
                    dsdr * Rhat_c[0], dsdr * Rhat_c[1], dsdr * Rhat_c[2]
                };
                double *s_drlYdR_Lc = s_drlYdR_stack;
                if (nL > 64) {
                    s_drlYdR_vec.resize((size_t)nL * 3);
                    s_drlYdR_Lc = s_drlYdR_vec.data();
                }
                for (int L = 0; L < nL; L++) {
                    const double *src = drlYdR_Lc + (ptrdiff_t)(Lstart + L) * 3;
                    s_drlYdR_Lc[L * 3 + 0] = s * src[0];
                    s_drlYdR_Lc[L * 3 + 1] = s * src[1];
                    s_drlYdR_Lc[L * 3 + 2] = s * src[2];
                }
                double *d_blk0 = dxdR_cMM + (ptrdiff_t)M1 * dstride1 + (ptrdiff_t)M2 * dstride2;
                double *d_blk1 = d_blk0 + dstride0;
                double *d_blk2 = d_blk1 + dstride0;
                for (int m1 = 0; m1 < nm1; m1++) {
                    const double *G_m1 = G_LLL + (ptrdiff_t)m1 * stride0 + Lstart;
                    double *r0 = d_blk0 + (ptrdiff_t)m1 * dstride1;
                    double *r1 = d_blk1 + (ptrdiff_t)m1 * dstride1;
                    double *r2 = d_blk2 + (ptrdiff_t)m1 * dstride1;
                    for (int m2 = 0; m2 < nm2; m2++) {
                        const double *G_m12 = G_m1 + (ptrdiff_t)m2 * stride1;
                        double GrlY = 0.0;
                        double d0 = 0.0, d1 = 0.0, d2 = 0.0;
                        for (int L = 0; L < nL; L++) {
                            double gval = G_m12[L];
                            GrlY += gval * rlY_L[Lstart + L];
                            d0 += gval * s_drlYdR_Lc[L * 3 + 0];
                            d1 += gval * s_drlYdR_Lc[L * 3 + 1];
                            d2 += gval * s_drlYdR_Lc[L * 3 + 2];
                        }
                        ptrdiff_t off2 = (ptrdiff_t)m2 * dstride2;
                        r0[off2] += dsdr_Rhat_c[0] * GrlY + d0;
                        r1[off2] += dsdr_Rhat_c[1] * GrlY + d1;
                        r2[off2] += dsdr_Rhat_c[2] * GrlY + d2;
                    }
                }
            }
        }
    }

    if (use_dst_q && !direct_to_dst_q) {
        const double *blk = is_derivative ? dxdR_cMM : x_MM;
        const npy_intp n_blk = (npy_intp)(is_derivative ? 3 : 1) * out_M1 * out_M2;
        if (dst_q_type == NPY_CDOUBLE) {
            double *dst_re = (double *)PyArray_DATA(dst_q_obj);
            if (phases_q != nullptr) {
                for (npy_intp q = 0; q < nq; q++) {
                    const double pr = phases_q[q].real();
                    const double pi_v = phases_q[q].imag();
                    double *dq = dst_re + (size_t)q * (size_t)n_blk * 2;
                    if (pi_v == 0.0) {
                        for (npy_intp idx = 0; idx < n_blk; idx++)
                            dq[2 * idx] += pr * blk[idx];
                    } else {
                        for (npy_intp idx = 0; idx < n_blk; idx++) {
                            const double v = blk[idx];
                            dq[2 * idx] += pr * v;
                            dq[2 * idx + 1] += pi_v * v;
                        }
                    }
                }
            } else {
                for (npy_intp idx = 0; idx < n_blk; idx++)
                    dst_re[2 * idx] += blk[idx];
            }
        } else {
            double *dst_d = (double *)PyArray_DATA(dst_q_obj);
            for (npy_intp idx = 0; idx < n_blk; idx++)
                dst_d[idx] += blk[idx];
        }
    }
    Py_RETURN_NONE;
}
