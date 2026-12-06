#include "python_utils.h"
#include "extensions.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif


#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-fast-math")))
#elif defined(__clang__)
#pragma float_control(precise, on, push)
#endif
static inline bool mpa_cdiv(double ar, double ai, double br, double bi,
                            double& qr, double& qi)
{
    double abr = std::abs(br);
    double abi = std::abs(bi);
    if (abr == 0.0 && abi == 0.0)
        return false;
    if (abr >= abi)
    {
        double r = bi / br;
        double den = br + bi * r;
        if (den == 0.0 || !std::isfinite(den))
            return false;
        qr = (ar + ai * r) / den;
        qi = (ai - ar * r) / den;
    }
    else
    {
        double r = br / bi;
        double den = br * r + bi;
        if (den == 0.0 || !std::isfinite(den))
            return false;
        qr = (ar * r + ai) / den;
        qi = (ai * r - ar) / den;
    }
    return std::isfinite(qr) && std::isfinite(qi);
}


#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-fast-math")))
#endif
static PyObject* aberth_roots_impl(PyObject* args)
{
    PyArrayObject* b_GGm_obj;
    PyArrayObject* E_GGp_obj;
    PyArrayObject* fallback_GG_obj;

    if (!PyArg_ParseTuple(args, "OOO",
                          &b_GGm_obj, &E_GGp_obj, &fallback_GG_obj))
        return NULL;

    if (!PyArray_Check(b_GGm_obj) || !PyArray_Check(E_GGp_obj) ||
        !PyArray_Check(fallback_GG_obj))
    {
        PyErr_SetString(PyExc_TypeError, "aberth_roots expects NumPy arrays.");
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(E_GGp_obj) ||
        !PyArray_ISWRITEABLE(fallback_GG_obj))
    {
        PyErr_SetString(PyExc_ValueError, "Output arrays must be writeable.");
        return NULL;
    }

    if (PyArray_NDIM(b_GGm_obj) != 3 || PyArray_NDIM(E_GGp_obj) != 3 ||
        PyArray_NDIM(fallback_GG_obj) != 2)
    {
        PyErr_SetString(PyExc_TypeError, "Unexpected ndim in aberth_roots.");
        return NULL;
    }

    npy_intp nG1 = PyArray_DIMS(b_GGm_obj)[0];
    npy_intp nG2 = PyArray_DIMS(b_GGm_obj)[1];
    npy_intp nm = PyArray_DIMS(b_GGm_obj)[2];
    npy_intp np = nm - 1;

    if (np < 1 || np > 16 ||
        PyArray_DIMS(E_GGp_obj)[0] != nG1 ||
        PyArray_DIMS(E_GGp_obj)[1] != nG2 ||
        PyArray_DIMS(E_GGp_obj)[2] != np ||
        PyArray_DIMS(fallback_GG_obj)[0] != nG1 ||
        PyArray_DIMS(fallback_GG_obj)[1] != nG2)
    {
        PyErr_SetString(PyExc_ValueError, "Dimension mismatch in aberth_roots.");
        return NULL;
    }

    if (PyArray_TYPE(b_GGm_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(E_GGp_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(fallback_GG_obj) != NPY_UINT8)
    {
        PyErr_SetString(PyExc_TypeError, "Unexpected dtype in aberth_roots.");
        return NULL;
    }

    if (!PyArray_IS_C_CONTIGUOUS(b_GGm_obj) ||
        !PyArray_IS_C_CONTIGUOUS(E_GGp_obj) ||
        !PyArray_IS_C_CONTIGUOUS(fallback_GG_obj))
    {
        PyErr_SetString(PyExc_TypeError, "Arrays must be C-contiguous.");
        return NULL;
    }

    const double* b_data = (const double*)PyArray_DATA(b_GGm_obj);
    double* E_data = (double*)PyArray_DATA(E_GGp_obj);
    unsigned char* fb_data = (unsigned char*)PyArray_DATA(fallback_GG_obj);
    const npy_intp ntot = nG1 * nG2;
    constexpr double TWO_PI = 6.283185307179586476925286766559;

    #pragma omp parallel for schedule(dynamic, 64)
    for (npy_intp idx = 0; idx < ntot; idx++)
    {
        const double* b = b_data + idx * nm * 2;
        double* out = E_data + idx * np * 2;

        double br[16], bi[16], mag[16];
        bool ok = true;
        npy_intp k0 = np;
        for (npy_intp k = 0; k < np; k++)
        {
            br[k] = b[2 * k];
            bi[k] = b[2 * k + 1];
            if (!std::isfinite(br[k]) || !std::isfinite(bi[k]))
            {
                ok = false;
                break;
            }
            mag[k] = std::hypot(br[k], bi[k]);
            if (mag[k] > 0.0 && k < k0)
                k0 = k;
        }
        if (!ok)
        {
            fb_data[idx] = 1;
            continue;
        }
        if (k0 == np)
        {
            for (npy_intp j = 0; j < np; j++)
            {
                out[2 * j] = 0.0;
                out[2 * j + 1] = 0.0;
            }
            fb_data[idx] = 0;
            continue;
        }

        // Factor out exact zero roots z^k0 = 0
        for (npy_intp j = 0; j < k0; j++)
        {
            out[2 * j] = 0.0;
            out[2 * j + 1] = 0.0;
        }
        const npy_intp deg = np - k0;
        if (deg == 1)
        {
            out[2 * k0] = -br[np - 1];
            out[2 * k0 + 1] = -bi[np - 1];
            fb_data[idx] = 0;
            continue;
        }

        double ar[16], ai[16], u[17];
        for (npy_intp m = 0; m < deg; m++)
        {
            ar[m] = br[k0 + m];
            ai[m] = bi[k0 + m];
        }

        // Bini's Newton-polygon multi-ring initialization via upper convex hull
        // of (m, log |a_m|) for m in 0..deg.
        npy_intp hull[17];
        npy_intp nhull = 0;
        for (npy_intp m = 0; m <= deg; m++)
        {
            double mk = (m == deg) ? 1.0 : mag[k0 + m];
            if (mk <= 0.0)
                continue;
            double um = (m == deg) ? 0.0 : std::log(mk);
            u[m] = um;
            while (nhull >= 2)
            {
                npy_intp hi = hull[nhull - 2];
                npy_intp hj = hull[nhull - 1];
                if ((u[hj] - u[hi]) * double(m - hj)
                        <= (um - u[hj]) * double(hj - hi))
                    nhull--;
                else
                    break;
            }
            hull[nhull++] = m;
        }

        double zr[16], zi[16];
        npy_intp r_idx = 0;
        for (npy_intp e = 0; e < nhull - 1; e++)
        {
            npy_intp h1 = hull[e];
            npy_intp h2 = hull[e + 1];
            npy_intp mult = h2 - h1;
            double log_rad = std::clamp((u[h1] - u[h2]) / double(mult),
                                        -345.0, 345.0);
            double rad = std::exp(log_rad);
            double phase0 = 0.37 * double(e) + 0.123456789;
            for (npy_intp s = 0; s < mult; s++)
            {
                double ang = TWO_PI * (double(s) + 0.5) / double(mult) + phase0;
                zr[r_idx] = rad * std::cos(ang);
                zi[r_idx] = rad * std::sin(ang);
                r_idx++;
            }
        }

        bool converged = false;
        for (int iter = 0; iter < 100; iter++)
        {
            double max_step = 0.0;
            bool step_ok = true;
            for (npy_intp j = 0; j < deg; j++)
            {
                double xr = zr[j], xi = zi[j];
                double az = std::hypot(xr, xi);
                double wr, wi;
                if (az <= 1.0)
                {
                    double pr = 1.0, pi = 0.0;
                    double dpr = 0.0, dpi = 0.0;
                    for (npy_intp k = deg - 1; k >= 0; k--)
                    {
                        double ndpr = dpr * xr - dpi * xi + pr;
                        double ndpi = dpr * xi + dpi * xr + pi;
                        dpr = ndpr;
                        dpi = ndpi;
                        double npr = pr * xr - pi * xi + ar[k];
                        double npi = pr * xi + pi * xr + ai[k];
                        pr = npr;
                        pi = npi;
                    }
                    if (!mpa_cdiv(pr, pi, dpr, dpi, wr, wi))
                    {
                        step_ok = false;
                        break;
                    }
                }
                else
                {
                    double ur = 0.0, ui = 0.0;
                    if (!mpa_cdiv(1.0, 0.0, xr, xi, ur, ui))
                    {
                        step_ok = false;
                        break;
                    }
                    double qr = ar[0], qi = ai[0];
                    double dqr = 0.0, dqi = 0.0;
                    for (npy_intp k = 1; k < deg; k++)
                    {
                        double ndqr = dqr * ur - dqi * ui + qr;
                        double ndqi = dqr * ui + dqi * ur + qi;
                        dqr = ndqr;
                        dqi = ndqi;
                        double nqr = qr * ur - qi * ui + ar[k];
                        double nqi = qr * ui + qi * ur + ai[k];
                        qr = nqr;
                        qi = nqi;
                    }
                    double ndqr = dqr * ur - dqi * ui + qr;
                    double ndqi = dqr * ui + dqi * ur + qi;
                    dqr = ndqr;
                    dqi = ndqi;
                    double nqr = qr * ur - qi * ui + 1.0;
                    double nqi = qr * ui + qi * ur;
                    qr = nqr;
                    qi = nqi;

                    double dr = double(deg) * qr - (ur * dqr - ui * dqi);
                    double di = double(deg) * qi - (ur * dqi + ui * dqr);
                    double num_r = xr * qr - xi * qi;
                    double num_i = xr * qi + xi * qr;
                    if (!mpa_cdiv(num_r, num_i, dr, di, wr, wi))
                    {
                        step_ok = false;
                        break;
                    }
                }

                double sr = 0.0, si = 0.0;
                for (npy_intp k = 0; k < deg; k++)
                {
                    if (k == j)
                        continue;
                    double inv_r, inv_i;
                    if (!mpa_cdiv(1.0, 0.0, xr - zr[k], xi - zi[k],
                                  inv_r, inv_i))
                    {
                        step_ok = false;
                        break;
                    }
                    sr += inv_r;
                    si += inv_i;
                }
                if (!step_ok)
                    break;

                double den_r = 1.0 - (wr * sr - wi * si);
                double den_i = -(wr * si + wi * sr);
                double dzr, dzi;
                if (!mpa_cdiv(wr, wi, den_r, den_i, dzr, dzi))
                {
                    step_ok = false;
                    break;
                }
                zr[j] -= dzr;
                zi[j] -= dzi;
                if (!std::isfinite(zr[j]) || !std::isfinite(zi[j]))
                {
                    step_ok = false;
                    break;
                }
                double az_new = std::hypot(zr[j], zi[j]);
                double step = std::hypot(dzr, dzi) / std::max(1e-15, az_new);
                if (step > max_step)
                    max_step = step;
            }
            if (!step_ok)
                break;
            if (max_step <= 1e-13)
            {
                converged = true;
                break;
            }
        }

        if (!converged)
        {
            fb_data[idx] = 1;
            continue;
        }

        bool res_ok = true;
        for (npy_intp j = 0; j < deg; j++)
        {
            double xr = zr[j], xi = zi[j];
            double az = std::hypot(xr, xi);
            double rel_res;
            if (az <= 1.0)
            {
                double pr = 1.0, pi = 0.0;
                double norm = 1.0;
                for (npy_intp k = deg - 1; k >= 0; k--)
                {
                    double npr = pr * xr - pi * xi + ar[k];
                    double npi = pr * xi + pi * xr + ai[k];
                    pr = npr;
                    pi = npi;
                    norm = norm * az + mag[k0 + k];
                }
                rel_res = std::hypot(pr, pi) / std::max(1e-300, norm);
            }
            else
            {
                double ur = 0.0, ui = 0.0;
                if (!mpa_cdiv(1.0, 0.0, xr, xi, ur, ui))
                {
                    res_ok = false;
                    break;
                }
                double au = 1.0 / az;
                double qr = ar[0], qi = ai[0];
                double norm = mag[k0];
                for (npy_intp k = 1; k < deg; k++)
                {
                    double nqr = qr * ur - qi * ui + ar[k];
                    double nqi = qr * ui + qi * ur + ai[k];
                    qr = nqr;
                    qi = nqi;
                    norm = norm * au + mag[k0 + k];
                }
                double nqr = qr * ur - qi * ui + 1.0;
                double nqi = qr * ui + qi * ur;
                norm = norm * au + 1.0;
                rel_res = std::hypot(nqr, nqi) / std::max(1e-300, norm);
            }
            if (!std::isfinite(rel_res) || rel_res > 1e-11)
            {
                res_ok = false;
                break;
            }
            out[2 * (k0 + j)] = xr;
            out[2 * (k0 + j) + 1] = xi;
        }
        fb_data[idx] = res_ok ? 0 : 1;
    }

    Py_RETURN_NONE;
}
#if defined(__clang__)
#pragma float_control(pop)
#endif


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

    if (!PyArray_Check(sigma_m_obj) || !PyArray_Check(dsigma_m_obj) ||
        !PyArray_Check(deps_m_obj) || !PyArray_Check(occ_m_obj) ||
        !PyArray_Check(myn_gm_obj) || !PyArray_Check(n_Gm_obj) ||
        !PyArray_Check(omegat_GGp_obj) || !PyArray_Check(W_GGp_obj))
    {
        PyErr_SetString(PyExc_TypeError, "contract_mpa_hw expects NumPy arrays.");
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(sigma_m_obj) ||
        !PyArray_ISWRITEABLE(dsigma_m_obj))
    {
        PyErr_SetString(PyExc_ValueError, "sigma_m and dsigma_m must be writeable.");
        return NULL;
    }
    if (PyArray_DATA(sigma_m_obj) == PyArray_DATA(dsigma_m_obj))
    {
        PyErr_SetString(PyExc_ValueError, "sigma_m and dsigma_m must not alias.");
        return NULL;
    }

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
    constexpr npy_intp MB = 64;
    constexpr npy_intp M_TILE = 512;
    const npy_intp nchunks = (M + MB - 1) / MB;

    // Classify each m0 chunk once: 0 = all_occ, 1 = all_unocc, 2 = mixed.
    std::vector<unsigned char> chunk_type(nchunks);
    for (npy_intp c = 0; c < nchunks; c++)
    {
        npy_intp m0 = c * MB;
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
        }
        chunk_type[c] = all_occ ? 0 : (all_unocc ? 1 : 2);
    }

    const double* myn_d = (const double*)myn_gm;
    const double* n_d = (const double*)n_Gm;
    const double* ot_d = (const double*)omegat_GGp;
    const double* W_d = (const double*)W_GGp;
    double* sigma_d = (double*)sigma_m;
    double* dsigma_d = (double*)dsigma_m;

    #pragma omp parallel
    {
        #ifdef _OPENMP
        std::vector<double> s_re(M, 0.0), s_im(M, 0.0);
        std::vector<double> ds_re(M, 0.0), ds_im(M, 0.0);
        double* loc_sr = s_re.data();
        double* loc_si = s_im.data();
        double* loc_dsr = ds_re.data();
        double* loc_dsi = ds_im.data();
        #else
        double* loc_sr = sigma_d;
        double* loc_dsr = dsigma_d;
        #endif

        double ot_re_s[32], ot_im_s[32], w_re_s[32], w_im_s[32];
        std::vector<double> ot_re_v, ot_im_v, w_re_v, w_im_v;
        double* ot_re = ot_re_s;
        double* ot_im = ot_im_s;
        double* w_re = w_re_s;
        double* w_im = w_im_s;
        if (np > 32)
        {
            ot_re_v.resize(np);
            ot_im_v.resize(np);
            w_re_v.resize(np);
            w_im_v.resize(np);
            ot_re = ot_re_v.data();
            ot_im = ot_im_v.data();
            w_re = w_re_v.data();
            w_im = w_im_v.data();
        }

        for (npy_intp mt0 = 0; mt0 < M; mt0 += M_TILE)
        {
            npy_intp mt1 = (mt0 + M_TILE <= M) ? (mt0 + M_TILE) : M;

            #pragma omp for collapse(2) schedule(static) nowait
            for (npy_intp G1 = 0; G1 < nG1; G1++)
            {
                for (npy_intp G2 = 0; G2 < nG2; G2++)
                {
                    const npy_intp base = (G1 * nG2 + G2) * np * 2;
                    for (npy_intp p = 0; p < np; p++)
                    {
                        ot_re[p] = ot_d[base + 2 * p];
                        ot_im[p] = ot_d[base + 2 * p + 1];
                        w_re[p] = W_d[base + 2 * p];
                        w_im[p] = W_d[base + 2 * p + 1];
                    }

                    const double* myn_row = myn_d + G1 * M * 2;
                    const double* n_row = n_d + G2 * M * 2;

                    for (npy_intp m0 = mt0; m0 < mt1; m0 += MB)
                    {
                        npy_intp mc = (m0 + MB <= mt1) ? MB : (mt1 - m0);
                        unsigned char ctype = chunk_type[m0 / MB];

                        double prod_re[MB], prod_im[MB];
                        double res_re[MB], res_im[MB];
                        double dres_re[MB], dres_im[MB];
                        double deps_k[MB];

                        for (npy_intp k = 0; k < mc; k++)
                        {
                            npy_intp idx2 = 2 * (m0 + k);
                            double ar = myn_row[idx2];
                            double ai = myn_row[idx2 + 1];
                            double br = n_row[idx2];
                            double bi = n_row[idx2 + 1];
                            // prod = a * conj(b)
                            prod_re[k] = ar * br + ai * bi;
                            prod_im[k] = ai * br - ar * bi;
                            deps_k[k] = deps_m[m0 + k];
                            res_re[k] = 0.0;
                            res_im[k] = 0.0;
                            dres_re[k] = 0.0;
                            dres_im[k] = 0.0;
                        }

                        if (ctype == 0)
                        {
                            for (npy_intp p = 0; p < np; p++)
                            {
                                double otr = ot_re[p];
                                double oti = ot_im[p] - eta;
                                double wr = w_re[p];
                                double wi = w_im[p];
                                #pragma omp simd
                                for (npy_intp k = 0; k < mc; k++)
                                {
                                    double ar = deps_k[k] + otr;
                                    double ai = oti;
                                    double inv = 1.0 / (ar * ar + ai * ai);
                                    double x1r = ar * inv;
                                    double x1i = -ai * inv;
                                    double x2r = x1r * x1r - x1i * x1i;
                                    double x2i = 2.0 * x1r * x1i;
                                    res_re[k] += x1r * wr - x1i * wi;
                                    res_im[k] += x1r * wi + x1i * wr;
                                    dres_re[k] -= x2r * wr - x2i * wi;
                                    dres_im[k] -= x2r * wi + x2i * wr;
                                }
                            }
                        }
                        else if (ctype == 1)
                        {
                            for (npy_intp p = 0; p < np; p++)
                            {
                                double otr = ot_re[p];
                                double oti = eta - ot_im[p];
                                double wr = w_re[p];
                                double wi = w_im[p];
                                #pragma omp simd
                                for (npy_intp k = 0; k < mc; k++)
                                {
                                    double br = deps_k[k] - otr;
                                    double bi = oti;
                                    double inv = 1.0 / (br * br + bi * bi);
                                    double x2r = br * inv;
                                    double x2i = -bi * inv;
                                    double x22r = x2r * x2r - x2i * x2i;
                                    double x22i = 2.0 * x2r * x2i;
                                    res_re[k] += x2r * wr - x2i * wi;
                                    res_im[k] += x2r * wi + x2i * wr;
                                    dres_re[k] -= x22r * wr - x22i * wi;
                                    dres_im[k] -= x22r * wi + x22i * wr;
                                }
                            }
                        }
                        else
                        {
                            for (npy_intp p = 0; p < np; p++)
                            {
                                double otr = ot_re[p];
                                double oti_m = ot_im[p] - eta;
                                double oti_p = eta - ot_im[p];
                                double wr = w_re[p];
                                double wi = w_im[p];
                                for (npy_intp k = 0; k < mc; k++)
                                {
                                    double f = occ_m[m0 + k];
                                    if (f > 1.0 - 1e-10)
                                    {
                                        double ar = deps_k[k] + otr;
                                        double ai = oti_m;
                                        double inv = 1.0 / (ar * ar + ai * ai);
                                        double x1r = ar * inv;
                                        double x1i = -ai * inv;
                                        double x2r = x1r * x1r - x1i * x1i;
                                        double x2i = 2.0 * x1r * x1i;
                                        res_re[k] += x1r * wr - x1i * wi;
                                        res_im[k] += x1r * wi + x1i * wr;
                                        dres_re[k] -= x2r * wr - x2i * wi;
                                        dres_im[k] -= x2r * wi + x2i * wr;
                                    }
                                    else if (f < 1e-10)
                                    {
                                        double br = deps_k[k] - otr;
                                        double bi = oti_p;
                                        double inv = 1.0 / (br * br + bi * bi);
                                        double x2r = br * inv;
                                        double x2i = -bi * inv;
                                        double x22r = x2r * x2r - x2i * x2i;
                                        double x22i = 2.0 * x2r * x2i;
                                        res_re[k] += x2r * wr - x2i * wi;
                                        res_im[k] += x2r * wi + x2i * wr;
                                        dres_re[k] -= x22r * wr - x22i * wi;
                                        dres_im[k] -= x22r * wi + x22i * wr;
                                    }
                                    else
                                    {
                                        double ar = deps_k[k] + otr;
                                        double ai = oti_m;
                                        double inv1 = 1.0 / (ar * ar + ai * ai);
                                        double x1r = ar * inv1;
                                        double x1i = -ai * inv1;
                                        double x12r = x1r * x1r - x1i * x1i;
                                        double x12i = 2.0 * x1r * x1i;

                                        double br = deps_k[k] - otr;
                                        double bi = oti_p;
                                        double inv2 = 1.0 / (br * br + bi * bi);
                                        double x2r = br * inv2;
                                        double x2i = -bi * inv2;
                                        double x22r = x2r * x2r - x2i * x2i;
                                        double x22i = 2.0 * x2r * x2i;

                                        double omf = 1.0 - f;
                                        double tr = f * x1r + omf * x2r;
                                        double ti = f * x1i + omf * x2i;
                                        double dtr = f * x12r + omf * x22r;
                                        double dti = f * x12i + omf * x22i;

                                        res_re[k] += tr * wr - ti * wi;
                                        res_im[k] += tr * wi + ti * wr;
                                        dres_re[k] -= dtr * wr - dti * wi;
                                        dres_im[k] -= dtr * wi + dti * wr;
                                    }
                                }
                            }
                        }

                        for (npy_intp k = 0; k < mc; k++)
                        {
                            npy_intp m = m0 + k;
                            double pr = prod_re[k];
                            double pi = prod_im[k];
                            double sr = (pr * res_re[k] + pi * res_im[k]) * scale;
                            double si = (pi * res_re[k] - pr * res_im[k]) * scale;
                            double dsr = (pr * dres_re[k] + pi * dres_im[k]) * scale;
                            double dsi = (pi * dres_re[k] - pr * dres_im[k]) * scale;
                            #ifdef _OPENMP
                            loc_sr[m] += sr;
                            loc_si[m] += si;
                            loc_dsr[m] += dsr;
                            loc_dsi[m] += dsi;
                            #else
                            loc_sr[2 * m] += sr;
                            loc_sr[2 * m + 1] += si;
                            loc_dsr[2 * m] += dsr;
                            loc_dsr[2 * m + 1] += dsi;
                            #endif
                        }
                    }
                }
            }
        }

        #ifdef _OPENMP
        #pragma omp critical
        {
            for (npy_intp m = 0; m < M; m++)
            {
                sigma_d[2 * m] += loc_sr[m];
                sigma_d[2 * m + 1] += loc_si[m];
                dsigma_d[2 * m] += loc_dsr[m];
                dsigma_d[2 * m + 1] += loc_dsi[m];
            }
        }
        #endif
    }

    Py_RETURN_NONE;
}
#if defined(__clang__)
#pragma float_control(pop)
#endif


// Evaluate the multipole expansion
// Supports:
//  - 3 args: Aberth-Ehrlich polynomial roots (b_GGm, E_GGp, fallback_GG)
//  - 8 args: (x_GG, dx_GG, omega, f, omegat_nGG, W_nGG, eta, factor)
//  - 9 args: (x_GG, dx_GG, omega, f, omegat, W, eta, factor, trailing)
//  - 10 args: band-batched contraction (sigma_m, dsigma_m, deps_m, occ_m,
//             myn_gm, n_Gm, omegat_GGp, W_GGp, eta, factor)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-math-errno")))
#endif
static PyObject* evaluate_mpa_poly_8_9(PyObject* args)
{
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

    if (!PyArray_Check(x_GG_obj) || !PyArray_Check(dx_GG_obj) ||
        !PyArray_Check(omegat_obj) || !PyArray_Check(W_obj))
    {
         PyErr_SetString(PyExc_TypeError, "evaluate_mpa_poly expects NumPy arrays.");
         return NULL;
    }
    if (!PyArray_ISWRITEABLE(x_GG_obj) || !PyArray_ISWRITEABLE(dx_GG_obj))
    {
         PyErr_SetString(PyExc_ValueError, "x_GG and dx_GG must be writeable.");
         return NULL;
    }
    if (PyArray_DATA(x_GG_obj) == PyArray_DATA(dx_GG_obj))
    {
         PyErr_SetString(PyExc_ValueError, "x_GG and dx_GG must not alias.");
         return NULL;
    }

    if (PyArray_NDIM(x_GG_obj) != 2 || PyArray_NDIM(dx_GG_obj) != 2)
    {
         PyErr_SetString(PyExc_TypeError, "x_GG and dx_GG should be 2 dimensional.");
         return NULL;
    }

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

    if (PyArray_DIMS(x_GG_obj)[0] != nG1 || PyArray_DIMS(x_GG_obj)[1] != nG2 ||
        PyArray_DIMS(dx_GG_obj)[0] != nG1 || PyArray_DIMS(dx_GG_obj)[1] != nG2)
    {
         PyErr_SetString(PyExc_ValueError, "x_GG and dx_GG dimensions do not match omegat.");
         return NULL;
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
#if defined(__clang__)
#pragma float_control(pop)
#endif

PyObject* evaluate_mpa_poly(PyObject *self, PyObject *args)
{
    if (PyTuple_GET_SIZE(args) == 3)
        return aberth_roots_impl(args);
    if (PyTuple_GET_SIZE(args) == 10)
        return contract_mpa_hw_impl(args);
    return evaluate_mpa_poly_8_9(args);
}
