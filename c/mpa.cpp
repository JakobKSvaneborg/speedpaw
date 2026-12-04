#include "python_utils.h"
#include "extensions.h"
#include <cstddef>


static PyObject* contract_mpa_hw_impl(PyObject* args)
{
    PyArrayObject* sigma_m_obj;
    PyArrayObject* dsigma_m_obj;
    PyArrayObject* deps_m_obj;
    PyArrayObject* occ_m_obj;
    PyArrayObject* myn_gm_obj;
    PyArrayObject* n_Gm_obj;
    PyArrayObject* omegat_GGp_obj;
    PyArrayObject* W_GGp_obj;
    double eta;
    double factor;

    if (!PyArg_ParseTuple(args, "OOOOOOOOdd",
                          &sigma_m_obj, &dsigma_m_obj,
                          &deps_m_obj, &occ_m_obj,
                          &myn_gm_obj, &n_Gm_obj,
                          &omegat_GGp_obj, &W_GGp_obj,
                          &eta, &factor))
        return NULL;

    if (PyArray_NDIM(omegat_GGp_obj) != 3 || PyArray_NDIM(W_GGp_obj) != 3)
    {
        PyErr_SetString(PyExc_TypeError, "omegat_GGp and W_GGp should be 3D.");
        return NULL;
    }
    if (PyArray_NDIM(myn_gm_obj) != 2 || PyArray_NDIM(n_Gm_obj) != 2)
    {
        PyErr_SetString(PyExc_TypeError, "myn_gm and n_Gm should be 2D.");
        return NULL;
    }
    if (PyArray_NDIM(deps_m_obj) != 1 || PyArray_NDIM(occ_m_obj) != 1 ||
        PyArray_NDIM(sigma_m_obj) != 1 || PyArray_NDIM(dsigma_m_obj) != 1)
    {
        PyErr_SetString(PyExc_TypeError, "1D arrays expected for band vectors.");
        return NULL;
    }

    npy_intp nG1 = PyArray_DIMS(omegat_GGp_obj)[0];
    npy_intp nG2 = PyArray_DIMS(omegat_GGp_obj)[1];
    npy_intp np = PyArray_DIMS(omegat_GGp_obj)[2];
    npy_intp M = PyArray_DIMS(deps_m_obj)[0];

    if (PyArray_DIMS(W_GGp_obj)[0] != nG1 ||
        PyArray_DIMS(W_GGp_obj)[1] != nG2 ||
        PyArray_DIMS(W_GGp_obj)[2] != np ||
        PyArray_DIMS(myn_gm_obj)[0] != nG1 ||
        PyArray_DIMS(myn_gm_obj)[1] != M ||
        PyArray_DIMS(n_Gm_obj)[0] != nG2 ||
        PyArray_DIMS(n_Gm_obj)[1] != M ||
        PyArray_DIMS(occ_m_obj)[0] != M ||
        PyArray_DIMS(sigma_m_obj)[0] != M ||
        PyArray_DIMS(dsigma_m_obj)[0] != M)
    {
        PyErr_SetString(PyExc_ValueError, "Dimension mismatch in contract_mpa_hw.");
        return NULL;
    }

    if (PyArray_TYPE(sigma_m_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(dsigma_m_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(myn_gm_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(n_Gm_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(omegat_GGp_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(W_GGp_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(deps_m_obj) != NPY_FLOAT64 ||
        PyArray_TYPE(occ_m_obj) != NPY_FLOAT64)
    {
        PyErr_SetString(PyExc_TypeError, "Unexpected array dtype in contract_mpa_hw.");
        return NULL;
    }

    if (!PyArray_IS_C_CONTIGUOUS(sigma_m_obj) ||
        !PyArray_IS_C_CONTIGUOUS(dsigma_m_obj) ||
        !PyArray_IS_C_CONTIGUOUS(deps_m_obj) ||
        !PyArray_IS_C_CONTIGUOUS(occ_m_obj) ||
        !PyArray_IS_C_CONTIGUOUS(myn_gm_obj) ||
        !PyArray_IS_C_CONTIGUOUS(n_Gm_obj) ||
        !PyArray_IS_C_CONTIGUOUS(omegat_GGp_obj) ||
        !PyArray_IS_C_CONTIGUOUS(W_GGp_obj))
    {
        PyErr_SetString(PyExc_TypeError, "Arrays need to be c-contiguous.");
        return NULL;
    }

    double_complex* sigma_m = (double_complex*)PyArray_DATA(sigma_m_obj);
    double_complex* dsigma_m = (double_complex*)PyArray_DATA(dsigma_m_obj);
    const double* deps_m = (const double*)PyArray_DATA(deps_m_obj);
    const double* occ_m = (const double*)PyArray_DATA(occ_m_obj);
    const double_complex* myn_gm = (const double_complex*)PyArray_DATA(myn_gm_obj);
    const double_complex* n_Gm = (const double_complex*)PyArray_DATA(n_Gm_obj);
    const double_complex* omegat_GGp = (const double_complex*)PyArray_DATA(omegat_GGp_obj);
    const double_complex* W_GGp = (const double_complex*)PyArray_DATA(W_GGp_obj);

    for (npy_intp m = 0; m < M; m++)
    {
        sigma_m[m] = 0.0;
        dsigma_m[m] = 0.0;
    }

    if (M == 0 || nG1 == 0 || nG2 == 0 || np == 0)
        Py_RETURN_NONE;

    for (npy_intp m = 0; m < M; m++)
    {
        if (occ_m[m] < 0.0 || occ_m[m] > 1.0)
        {
            PyErr_SetString(PyExc_TypeError, "Occupation out of bounds.");
            return NULL;
        }
    }

    const double scale = 2.0 * factor;
    const double_complex ieta(0.0, eta);
    constexpr npy_intp MB = 64;

    double_complex omega_m_minus[MB];
    double_complex omega_m_plus[MB];
    double_complex prod_m[MB];
    double_complex res_m[MB];
    double_complex dres_m[MB];

    for (npy_intp m0 = 0; m0 < M; m0 += MB)
    {
        npy_intp mc = (m0 + MB <= M) ? MB : (M - m0);
        bool all_occ = true;
        bool all_unocc = true;
        for (npy_intp k = 0; k < mc; k++)
        {
            double f = occ_m[m0 + k];
            if (f <= 1.0 - 1e-10)
                all_occ = false;
            if (f >= 1e-10)
                all_unocc = false;
            double om = deps_m[m0 + k];
            omega_m_minus[k] = om - ieta;
            omega_m_plus[k] = om + ieta;
        }

        for (npy_intp G1 = 0; G1 < nG1; G1++)
        {
            const double_complex* myn_row = myn_gm + G1 * M + m0;
            for (npy_intp G2 = 0; G2 < nG2; G2++)
            {
                const double_complex* n_row = n_Gm + G2 * M + m0;
                for (npy_intp k = 0; k < mc; k++)
                {
                    prod_m[k] = myn_row[k] * std::conj(n_row[k]);
                    res_m[k] = 0.0;
                    dres_m[k] = 0.0;
                }

                const npy_intp base = (G1 * nG2 + G2) * np;
                const double_complex* ot_p = omegat_GGp + base;
                const double_complex* W_p = W_GGp + base;

                if (all_occ)
                {
                    for (npy_intp p = 0; p < np; p++)
                    {
                        double_complex ot = ot_p[p];
                        double_complex Wp = W_p[p];
                        for (npy_intp k = 0; k < mc; k++)
                        {
                            double_complex x1 = 1.0 / (omega_m_minus[k] + ot);
                            res_m[k] += x1 * Wp;
                            dres_m[k] -= x1 * x1 * Wp;
                        }
                    }
                }
                else if (all_unocc)
                {
                    for (npy_intp p = 0; p < np; p++)
                    {
                        double_complex ot = ot_p[p];
                        double_complex Wp = W_p[p];
                        for (npy_intp k = 0; k < mc; k++)
                        {
                            double_complex x2 = 1.0 / (omega_m_plus[k] - ot);
                            res_m[k] += x2 * Wp;
                            dres_m[k] -= x2 * x2 * Wp;
                        }
                    }
                }
                else
                {
                    for (npy_intp p = 0; p < np; p++)
                    {
                        double_complex ot = ot_p[p];
                        double_complex Wp = W_p[p];
                        for (npy_intp k = 0; k < mc; k++)
                        {
                            double f = occ_m[m0 + k];
                            if (f > 1.0 - 1e-10)
                            {
                                double_complex x1 = 1.0 / (omega_m_minus[k] + ot);
                                res_m[k] += x1 * Wp;
                                dres_m[k] -= x1 * x1 * Wp;
                            }
                            else if (f < 1e-10)
                            {
                                double_complex x2 = 1.0 / (omega_m_plus[k] - ot);
                                res_m[k] += x2 * Wp;
                                dres_m[k] -= x2 * x2 * Wp;
                            }
                            else
                            {
                                double_complex inv1 = 1.0 / (omega_m_minus[k] + ot);
                                double_complex inv2 = 1.0 / (omega_m_plus[k] - ot);
                                double omf = 1.0 - f;
                                res_m[k] += (f * inv1 + omf * inv2) * Wp;
                                dres_m[k] -= (f * inv1 * inv1 + omf * inv2 * inv2) * Wp;
                            }
                        }
                    }
                }

                for (npy_intp k = 0; k < mc; k++)
                {
                    sigma_m[m0 + k] += prod_m[k] * std::conj(res_m[k]) * scale;
                    dsigma_m[m0 + k] += prod_m[k] * std::conj(dres_m[k]) * scale;
                }
            }
        }
    }

    Py_RETURN_NONE;
}


// Evaluate the multipole expansion
// Supports:
//  - 8 args: (x_GG, dx_GG, omega, f, omegat_nGG, W_nGG, eta, factor)
//  - 9 args: (x_GG, dx_GG, omega, f, omegat, W, eta, factor, trailing)
//  - 10 args: band-batched contraction (sigma_m, dsigma_m, deps_m, occ_m,
//             myn_gm, n_Gm, omegat_GGp, W_GGp, eta, factor)
__attribute__((optimize("fast-math")))
PyObject* evaluate_mpa_poly(PyObject *self, PyObject *args)
{
    if (PyTuple_GET_SIZE(args) == 10)
        return contract_mpa_hw_impl(args);

    PyArrayObject* x_GG_obj;
    PyArrayObject* dx_GG_obj;
    double omega;
    double f;
    PyArrayObject* omegat_obj;
    PyArrayObject* W_obj;
    double eta;
    double factor;
    int trailing = 0;

    if (!PyArg_ParseTuple(args, "OOddOOdd|p",
                          &x_GG_obj, &dx_GG_obj, &omega, &f,
                          &omegat_obj, &W_obj, &eta, &factor, &trailing))
        return NULL;

    if (PyArray_NDIM(W_obj) != 3)
    {
         PyErr_SetString(PyExc_TypeError, "W should be 3 dimensional");
         return NULL;
    }

    if (PyArray_NDIM(omegat_obj) != 3)
    {
         PyErr_SetString(PyExc_TypeError, "omegat should be 3 dimensional");
         return NULL;
    }

    int np, nG1, nG2;
    if (trailing)
    {
        nG1 = PyArray_DIMS(omegat_obj)[0];
        nG2 = PyArray_DIMS(omegat_obj)[1];
        np = PyArray_DIMS(omegat_obj)[2];
        if ((nG1 != PyArray_DIMS(W_obj)[0]) ||
            (nG2 != PyArray_DIMS(W_obj)[1]) ||
            (np != PyArray_DIMS(W_obj)[2]))
        {
            PyErr_SetString(PyExc_TypeError, "Unmatched dimensions between omegat_GGp and W_GGp.");
            return NULL;
        }
    }
    else
    {
        np = PyArray_DIMS(omegat_obj)[0];
        nG1 = PyArray_DIMS(omegat_obj)[1];
        nG2 = PyArray_DIMS(omegat_obj)[2];
        if ((np != PyArray_DIMS(W_obj)[0]) ||
            (nG1 != PyArray_DIMS(W_obj)[1]) ||
            (nG2 != PyArray_DIMS(W_obj)[2]))
        {
            PyErr_SetString(PyExc_TypeError, "Unmatched dimensions between omegat_nnG and W_nGG.");
            return NULL;
        }
    }

    // Check input types
    if ((PyArray_TYPE(omegat_obj) != NPY_COMPLEX128) ||
        (PyArray_TYPE(W_obj) != NPY_COMPLEX128))
    {
         PyErr_SetString(PyExc_TypeError, "Expected complex arrays for omegat and W.");
         return NULL;
    }

    if (PyArray_TYPE(x_GG_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(dx_GG_obj) != NPY_COMPLEX128)
    {
         PyErr_SetString(PyExc_TypeError, "x_GG expected to be a complex array.");
         return NULL;
    }

    if (!PyArray_IS_C_CONTIGUOUS(x_GG_obj)
        || !PyArray_IS_C_CONTIGUOUS(dx_GG_obj)
        || !PyArray_IS_C_CONTIGUOUS(W_obj)
        || !PyArray_IS_C_CONTIGUOUS(omegat_obj))
    {
        PyErr_SetString(PyExc_TypeError, "Arrays need to be c-contiguous.");
        return NULL;
    }

    double_complex* x_GG = (double_complex*)PyArray_DATA(x_GG_obj);
    double_complex* dx_GG = (double_complex*)PyArray_DATA(dx_GG_obj);
    const double_complex* omegat = (const double_complex*)PyArray_DATA(omegat_obj);
    const double_complex* W = (const double_complex*)PyArray_DATA(W_obj);

    double_complex omega_eta_m = omega - eta * I;
    double_complex omega_eta_p = omega + eta * I;

    if (f<0 || f>1)
    {
        PyErr_SetString(PyExc_TypeError, "Occupation out of bounds.");
        return NULL;
    }

    const npy_intp stride_p = trailing ? 1 : (npy_intp)nG1 * nG2;
    const npy_intp stride_G2 = trailing ? np : 1;
    const npy_intp stride_G1 = trailing ? (npy_intp)nG2 * np : nG2;
    const double scale = 2.0 * factor;

    // Optimizations for things being close to one, or close to zero
    // such that only one branch is evaluated
    if (f > 1 - 1e-10)
    {
        for (int G1=0; G1<nG1; G1++)
        {
            for (int G2=0; G2<nG2; G2++)
            {
                double_complex result = 0;
                double_complex dresult = 0;
                npy_intp base = G1 * stride_G1 + G2 * stride_G2;
                for (int p=0; p<np; p++)
                {
                    npy_intp index = base + p * stride_p;
                    double_complex ot = omegat[index];
                    double_complex x1 = 1.0 / (omega_eta_m + ot);
                    result += x1 * W[index];
                    dresult -= x1 * x1 * W[index];
                }
                *x_GG++ = result * scale;
                *dx_GG++ = dresult * scale;
            }
        }
    }
    else if (f < 1e-10)
    {
        for (int G1=0; G1<nG1; G1++)
        {
            for (int G2=0; G2<nG2; G2++)
            {
                double_complex result = 0;
                double_complex dresult = 0;
                npy_intp base = G1 * stride_G1 + G2 * stride_G2;
                for (int p=0; p<np; p++)
                {
                    npy_intp index = base + p * stride_p;
                    double_complex ot = omegat[index];
                    double_complex x2 = 1.0 / (omega_eta_p - ot);
                    result += x2 * W[index];
                    dresult -= x2 * x2 * W[index];
                }
                *x_GG++ = result * scale;
                *dx_GG++ = dresult * scale;
            }
        }
    }
    else
    {
        for (int G1=0; G1<nG1; G1++)
        {
            for (int G2=0; G2<nG2; G2++)
            {
                double_complex result = 0;
                double_complex dresult = 0;
                npy_intp base = G1 * stride_G1 + G2 * stride_G2;
                double omf = 1.0 - f;
                for (int p=0; p<np; p++)
                {
                    npy_intp index = base + p * stride_p;
                    double_complex ot = omegat[index];
                    double_complex inv1 = 1.0 / (omega_eta_m + ot);
                    double_complex inv2 = 1.0 / (omega_eta_p - ot);
                    result += (f * inv1 + omf * inv2) * W[index];
                    dresult -= (f * inv1 * inv1 + omf * inv2 * inv2) * W[index];
                }
                *x_GG++ = result * scale;
                *dx_GG++ = dresult * scale;
            }
        }
    }
    Py_RETURN_NONE;
}
