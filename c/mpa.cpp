#include "python_utils.h"
#include "extensions.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
    qr = NAN;
    qi = NAN;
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
__attribute__((optimize("no-fast-math")))
#endif
static inline bool mpa_cdiv_fast(double ar, double ai, double br, double bi,
                                 double& qr, double& qi)
{
    double d2 = br * br + bi * bi;
    if (d2 > 1e-250 && d2 < 1e250)
    {
        double inv = 1.0 / d2;
        qr = (ar * br + ai * bi) * inv;
        qi = (ai * br - ar * bi) * inv;
        return std::isfinite(qr) && std::isfinite(qi);
    }
    return mpa_cdiv(ar, ai, br, bi, qr, qi);
}


#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-fast-math")))
#endif
static inline bool mpa_cinv_fast(double br, double bi, double& qr, double& qi)
{
    double d2 = br * br + bi * bi;
    if (d2 > 1e-250 && d2 < 1e250)
    {
        double inv = 1.0 / d2;
        qr = br * inv;
        qi = -bi * inv;
        return true;
    }
    return mpa_cdiv(1.0, 0.0, br, bi, qr, qi);
}


#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-fast-math")))
#endif
static inline double mpa_abs_fast(double x, double y)
{
    double s2 = x * x + y * y;
    if (s2 > 1e-250 && s2 < 1e250)
        return std::sqrt(s2);
    return std::hypot(x, y);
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
            mag[k] = mpa_abs_fast(br[k], bi[k]);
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
            double max_step2 = 0.0;
            bool step_ok = true;
            for (npy_intp j = 0; j < deg; j++)
            {
                double xr = zr[j], xi = zi[j];
                double wr, wi;
                bool inside_unit = (std::abs(xr) <= 1.0 && std::abs(xi) <= 1.0
                                    && (xr * xr + xi * xi) <= 1.0);
                if (inside_unit)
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
                    if (!mpa_cdiv_fast(pr, pi, dpr, dpi, wr, wi))
                    {
                        step_ok = false;
                        break;
                    }
                }
                else
                {
                    double ur = 0.0, ui = 0.0;
                    if (!mpa_cinv_fast(xr, xi, ur, ui))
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
                    if (!mpa_cdiv_fast(num_r, num_i, dr, di, wr, wi))
                    {
                        step_ok = false;
                        break;
                    }
                }

                double sr = 0.0, si = 0.0;
                double diff_r[16], diff_i[16], diff_d2[16];
                npy_intp n_other = 0;
                bool batch_ok = true;
                double prod_d2 = 1.0;
                for (npy_intp k = 0; k < deg; k++)
                {
                    if (k == j)
                        continue;
                    double dx = xr - zr[k];
                    double dy = xi - zi[k];
                    double d2 = dx * dx + dy * dy;
                    diff_r[n_other] = dx;
                    diff_i[n_other] = dy;
                    diff_d2[n_other] = d2;
                    prod_d2 *= d2;
                    if (!(d2 > 1e-250 && d2 < 1e250)
                        || !(prod_d2 > 1e-250 && prod_d2 < 1e250))
                        batch_ok = false;
                    n_other++;
                }
                if (batch_ok && n_other > 1)
                {
                    double pref[16];
                    pref[0] = 1.0;
                    for (npy_intp m = 1; m < n_other; m++)
                        pref[m] = pref[m - 1] * diff_d2[m - 1];
                    double inv_cur = 1.0 / prod_d2;
                    for (npy_intp m = n_other - 1; m >= 0; m--)
                    {
                        double inv_m = pref[m] * inv_cur;
                        inv_cur *= diff_d2[m];
                        sr += diff_r[m] * inv_m;
                        si -= diff_i[m] * inv_m;
                    }
                }
                else
                {
                    for (npy_intp m = 0; m < n_other; m++)
                    {
                        double inv_r, inv_i;
                        if (!mpa_cinv_fast(diff_r[m], diff_i[m], inv_r, inv_i))
                        {
                            step_ok = false;
                            break;
                        }
                        sr += inv_r;
                        si += inv_i;
                    }
                }
                if (!step_ok)
                    break;

                double den_r = 1.0 - (wr * sr - wi * si);
                double den_i = -(wr * si + wi * sr);
                double dzr, dzi;
                if (!mpa_cdiv_fast(wr, wi, den_r, den_i, dzr, dzi))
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
                double dz2 = dzr * dzr + dzi * dzi;
                double z2 = zr[j] * zr[j] + zi[j] * zi[j];
                double step2;
                if (dz2 < 1e200 && z2 < 1e200)
                {
                    step2 = dz2 / std::max(1e-30, z2);
                }
                else
                {
                    double az_new = std::hypot(zr[j], zi[j]);
                    double step = std::hypot(dzr, dzi) / std::max(1e-15, az_new);
                    step2 = step * step;
                }
                if (step2 > max_step2)
                    max_step2 = step2;
            }
            if (!step_ok)
                break;
            if (max_step2 <= 1e-26)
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
            double az = mpa_abs_fast(xr, xi);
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
                rel_res = mpa_abs_fast(pr, pi) / std::max(1e-300, norm);
            }
            else
            {
                double ur = 0.0, ui = 0.0;
                if (!mpa_cinv_fast(xr, xi, ur, ui))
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
                rel_res = mpa_abs_fast(nqr, nqi) / std::max(1e-300, norm);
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


#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-fast-math")))
#elif defined(__clang__)
#pragma float_control(precise, on, push)
#endif
static inline bool mpa_batch_inv_real_checked(const double* __restrict__ d_arr,
                                              double* __restrict__ inv_arr,
                                              npy_intp mc)
{
    bool all_normal = true;
    npy_intp k = 0;
    for (; k + 15 < mc; k += 16)
    {
        bool safe = true;
        for (int j = 0; j < 16; j++)
        {
            double dv = d_arr[k + j];
            if (!(dv > 1e-70 && dv < 1e70))
                safe = false;
        }
        if (safe)
        {
            #pragma omp simd
            for (int j = 0; j < 4; j++)
            {
                double d0 = d_arr[k + j];
                double d1 = d_arr[k + 4 + j];
                double d2 = d_arr[k + 8 + j];
                double d3 = d_arr[k + 12 + j];
                double p01 = d0 * d1;
                double p23 = d2 * d3;
                double inv_all = 1.0 / (p01 * p23);
                double inv01 = p23 * inv_all;
                double inv23 = p01 * inv_all;
                inv_arr[k + j] = d1 * inv01;
                inv_arr[k + 4 + j] = d0 * inv01;
                inv_arr[k + 8 + j] = d3 * inv23;
                inv_arr[k + 12 + j] = d2 * inv23;
            }
        }
        else
        {
            for (int j = 0; j < 16; j++)
            {
                double dv = d_arr[k + j];
                if (dv > 1e-250 && dv < 1e250)
                    inv_arr[k + j] = 1.0 / dv;
                else
                {
                    inv_arr[k + j] = 0.0;
                    all_normal = false;
                }
            }
        }
    }
    for (; k + 7 < mc; k += 8)
    {
        bool safe = true;
        for (int j = 0; j < 8; j++)
        {
            double dv = d_arr[k + j];
            if (!(dv > 1e-70 && dv < 1e70))
                safe = false;
        }
        if (safe)
        {
            #pragma omp simd
            for (int j = 0; j < 2; j++)
            {
                double d0 = d_arr[k + j];
                double d1 = d_arr[k + 2 + j];
                double d2 = d_arr[k + 4 + j];
                double d3 = d_arr[k + 6 + j];
                double p01 = d0 * d1;
                double p23 = d2 * d3;
                double inv_all = 1.0 / (p01 * p23);
                double inv01 = p23 * inv_all;
                double inv23 = p01 * inv_all;
                inv_arr[k + j] = d1 * inv01;
                inv_arr[k + 2 + j] = d0 * inv01;
                inv_arr[k + 4 + j] = d3 * inv23;
                inv_arr[k + 6 + j] = d2 * inv23;
            }
        }
        else
        {
            for (int j = 0; j < 8; j++)
            {
                double dv = d_arr[k + j];
                if (dv > 1e-250 && dv < 1e250)
                    inv_arr[k + j] = 1.0 / dv;
                else
                {
                    inv_arr[k + j] = 0.0;
                    all_normal = false;
                }
            }
        }
    }
    for (; k + 3 < mc; k += 4)
    {
        double d0 = d_arr[k], d1 = d_arr[k + 1];
        double d2 = d_arr[k + 2], d3 = d_arr[k + 3];
        if (d0 > 1e-70 && d0 < 1e70 && d1 > 1e-70 && d1 < 1e70 &&
            d2 > 1e-70 && d2 < 1e70 && d3 > 1e-70 && d3 < 1e70)
        {
            double p01 = d0 * d1;
            double p23 = d2 * d3;
            double inv_all = 1.0 / (p01 * p23);
            double inv01 = p23 * inv_all;
            double inv23 = p01 * inv_all;
            inv_arr[k] = d1 * inv01;
            inv_arr[k + 1] = d0 * inv01;
            inv_arr[k + 2] = d3 * inv23;
            inv_arr[k + 3] = d2 * inv23;
        }
        else
        {
            for (int j = 0; j < 4; j++)
            {
                double dv = d_arr[k + j];
                if (dv > 1e-250 && dv < 1e250)
                    inv_arr[k + j] = 1.0 / dv;
                else
                {
                    inv_arr[k + j] = 0.0;
                    all_normal = false;
                }
            }
        }
    }
    for (; k < mc; k++)
    {
        double dv = d_arr[k];
        if (dv > 1e-250 && dv < 1e250)
            inv_arr[k] = 1.0 / dv;
        else
        {
            inv_arr[k] = 0.0;
            all_normal = false;
        }
    }
    return all_normal;
}
#if defined(__clang__)
#pragma float_control(pop)
#endif


static inline void mpa_accum_pole_chunk(const double* __restrict__ deps_ptr,
                                        npy_intp mc,
                                        double shift_r,
                                        double neg_ai,
                                        double ai2,
                                        double wr,
                                        double wi,
                                        double* __restrict__ res_re,
                                        double* __restrict__ res_im,
                                        double* __restrict__ dres_re,
                                        double* __restrict__ dres_im)
{
    alignas(64) double ar_arr[64];
    alignas(64) double d_arr[64];
    alignas(64) double inv_arr[64];

    #pragma omp simd
    for (npy_intp k = 0; k < mc; k++)
    {
        double ar = deps_ptr[k] + shift_r;
        ar_arr[k] = ar;
        d_arr[k] = ar * ar + ai2;
    }

    if (mpa_batch_inv_real_checked(d_arr, inv_arr, mc))
    {
        #pragma omp simd
        for (npy_intp k = 0; k < mc; k++)
        {
            double inv = inv_arr[k];
            double x1r = ar_arr[k] * inv;
            double x1i = neg_ai * inv;
            double twr = x1r * wr - x1i * wi;
            double twi = x1r * wi + x1i * wr;
            res_re[k] += twr;
            res_im[k] += twi;
            dres_re[k] -= x1r * twr - x1i * twi;
            dres_im[k] -= x1r * twi + x1i * twr;
        }
    }
    else
    {
        const double ai = -neg_ai;
        for (npy_intp k = 0; k < mc; k++)
        {
            double x1r, x1i;
            double d = d_arr[k];
            if (d > 1e-250 && d < 1e250)
            {
                double inv = inv_arr[k];
                x1r = ar_arr[k] * inv;
                x1i = neg_ai * inv;
            }
            else
            {
                mpa_cdiv(1.0, 0.0, ar_arr[k], ai, x1r, x1i);
            }
            double twr = x1r * wr - x1i * wi;
            double twi = x1r * wi + x1i * wr;
            res_re[k] += twr;
            res_im[k] += twi;
            dres_re[k] -= x1r * twr - x1i * twi;
            dres_im[k] -= x1r * twi + x1i * twr;
        }
    }
}


static inline void mpa_accum_pole_chunk_frac(
    const double* __restrict__ deps_ptr,
    const double* __restrict__ occ_ptr,
    const double* __restrict__ omf_ptr,
    npy_intp mc,
    double otr,
    double oti_m,
    double oti_p,
    double wr,
    double wi,
    double* __restrict__ res_re,
    double* __restrict__ res_im,
    double* __restrict__ dres_re,
    double* __restrict__ dres_im)
{
    alignas(64) double ar_arr[64];
    alignas(64) double br_arr[64];
    alignas(64) double d12_arr[128];
    alignas(64) double inv12_arr[128];

    const double ai2_m = oti_m * oti_m;
    const double ai2_p = oti_p * oti_p;
    const double neg_oti_m = -oti_m;
    const double neg_oti_p = -oti_p;

    #pragma omp simd
    for (npy_intp k = 0; k < mc; k++)
    {
        double dep = deps_ptr[k];
        double ar = dep + otr;
        double br = dep - otr;
        ar_arr[k] = ar;
        br_arr[k] = br;
        d12_arr[k] = ar * ar + ai2_m;
        d12_arr[mc + k] = br * br + ai2_p;
    }

    if (mpa_batch_inv_real_checked(d12_arr, inv12_arr, 2 * mc))
    {
        #pragma omp simd
        for (npy_intp k = 0; k < mc; k++)
        {
            double inv1 = inv12_arr[k];
            double x1r = ar_arr[k] * inv1;
            double x1i = neg_oti_m * inv1;
            double x12r = x1r * x1r - x1i * x1i;
            double x12i = 2.0 * x1r * x1i;

            double inv2 = inv12_arr[mc + k];
            double x2r = br_arr[k] * inv2;
            double x2i = neg_oti_p * inv2;
            double x22r = x2r * x2r - x2i * x2i;
            double x22i = 2.0 * x2r * x2i;

            double f = occ_ptr[k];
            double omf = omf_ptr[k];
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
    else
    {
        for (npy_intp k = 0; k < mc; k++)
        {
            double x1r, x1i;
            double d1 = d12_arr[k];
            if (d1 > 1e-250 && d1 < 1e250)
            {
                double inv1 = inv12_arr[k];
                x1r = ar_arr[k] * inv1;
                x1i = neg_oti_m * inv1;
            }
            else
            {
                mpa_cdiv(1.0, 0.0, ar_arr[k], oti_m, x1r, x1i);
            }
            double x12r = x1r * x1r - x1i * x1i;
            double x12i = 2.0 * x1r * x1i;

            double x2r, x2i;
            double d2 = d12_arr[mc + k];
            if (d2 > 1e-250 && d2 < 1e250)
            {
                double inv2 = inv12_arr[mc + k];
                x2r = br_arr[k] * inv2;
                x2i = neg_oti_p * inv2;
            }
            else
            {
                mpa_cdiv(1.0, 0.0, br_arr[k], oti_p, x2r, x2i);
            }
            double x22r = x2r * x2r - x2i * x2i;
            double x22i = 2.0 * x2r * x2i;

            double f = occ_ptr[k];
            double omf = omf_ptr[k];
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
    const npy_intp denom_g = (nG1 + nG2 > 0) ? (nG1 + nG2) : 1;
    npy_intp m_tile_cap = (8 * 1024 * 1024) / (denom_g * 16);
    if (m_tile_cap < MB)
        m_tile_cap = MB;
    if (m_tile_cap > 512)
        m_tile_cap = 512;
    const npy_intp M_TILE = (M < m_tile_cap) ? M : m_tile_cap;

    auto occ_type = [](double f) -> unsigned char {
        if (f > 1.0 - 1e-10)
            return 0;
        if (f < 1e-10)
            return 1;
        return 2;
    };

    const double* myn_d = (const double*)myn_gm;
    const double* n_d = (const double*)n_Gm;
    const double* ot_d = (const double*)omegat_GGp;
    const double* W_d = (const double*)W_GGp;
    double* sigma_d = (double*)sigma_m;
    double* dsigma_d = (double*)dsigma_m;
    const bool same_pair = (myn_gm == n_Gm && nG1 == nG2);

    #ifdef _OPENMP
    const bool use_omp = (omp_get_max_threads() > 1 && nG1 * nG2 > 1);
    #endif

    std::vector<npy_intp> orig_m(M_TILE);
    std::vector<double> packed_deps(M_TILE);
    std::vector<double> packed_occ(M_TILE);
    std::vector<double> packed_omf(M_TILE);
    std::vector<double> myn_re((size_t)nG1 * (size_t)M_TILE);
    std::vector<double> myn_im((size_t)nG1 * (size_t)M_TILE);
    std::vector<double> n_re_buf;
    std::vector<double> n_im_buf;
    if (!same_pair)
    {
        n_re_buf.resize((size_t)nG2 * (size_t)M_TILE);
        n_im_buf.resize((size_t)nG2 * (size_t)M_TILE);
    }

    for (npy_intp mt0 = 0; mt0 < M; mt0 += M_TILE)
    {
        const npy_intp mt1 = (mt0 + M_TILE <= M) ? (mt0 + M_TILE) : M;
        const npy_intp mt_len = mt1 - mt0;

        // Prepack band tile into contiguous occupied / unoccupied / fractional
        // buckets so short interleaved runs fill SIMD lanes cleanly.
        npy_intp c_counts[3] = {0, 0, 0};
        for (npy_intp m = mt0; m < mt1; m++)
            c_counts[occ_type(occ_m[m])]++;

        npy_intp c_pos[3] = {0, c_counts[0], c_counts[0] + c_counts[1]};
        for (npy_intp m = mt0; m < mt1; m++)
        {
            unsigned char ct = occ_type(occ_m[m]);
            npy_intp dst = c_pos[ct]++;
            orig_m[dst] = m;
            packed_deps[dst] = deps_m[m];
            packed_occ[dst] = occ_m[m];
            packed_omf[dst] = 1.0 - occ_m[m];
        }

        // Pack pair densities for this tile into contiguous SoA layout.
        const npy_intp* orig_ptr = orig_m.data();
        for (npy_intp g = 0; g < nG1; g++)
        {
            const double* src_row = myn_d + g * M * 2;
            double* dst_re = myn_re.data() + g * mt_len;
            double* dst_im = myn_im.data() + g * mt_len;
            for (npy_intp t = 0; t < mt_len; t++)
            {
                npy_intp idx2 = 2 * orig_ptr[t];
                dst_re[t] = src_row[idx2];
                dst_im[t] = src_row[idx2 + 1];
            }
        }
        const double* n_re_ptr = myn_re.data();
        const double* n_im_ptr = myn_im.data();
        if (!same_pair)
        {
            for (npy_intp g = 0; g < nG2; g++)
            {
                const double* src_row = n_d + g * M * 2;
                double* dst_re = n_re_buf.data() + g * mt_len;
                double* dst_im = n_im_buf.data() + g * mt_len;
                for (npy_intp t = 0; t < mt_len; t++)
                {
                    npy_intp idx2 = 2 * orig_ptr[t];
                    dst_re[t] = src_row[idx2];
                    dst_im[t] = src_row[idx2 + 1];
                }
            }
            n_re_ptr = n_re_buf.data();
            n_im_ptr = n_im_buf.data();
        }
        const double* myn_re_ptr = myn_re.data();
        const double* myn_im_ptr = myn_im.data();
        const double* pdeps_base = packed_deps.data();
        const double* pocc_base = packed_occ.data();
        const double* pomf_base = packed_omf.data();

        #pragma omp parallel if(use_omp)
        {
            alignas(64) double loc_sr[512];
            alignas(64) double loc_si[512];
            alignas(64) double loc_dsr[512];
            alignas(64) double loc_dsi[512];
            for (npy_intp t = 0; t < mt_len; t++)
            {
                loc_sr[t] = 0.0;
                loc_si[t] = 0.0;
                loc_dsr[t] = 0.0;
                loc_dsi[t] = 0.0;
            }

            #pragma omp for collapse(2) schedule(static) nowait
            for (npy_intp G1 = 0; G1 < nG1; G1++)
            {
                for (npy_intp G2 = 0; G2 < nG2; G2++)
                {
                    const npy_intp base = (G1 * nG2 + G2) * np * 2;
                    const double* ot_p = ot_d + base;
                    const double* W_p = W_d + base;

                    const double* myn_re_row = myn_re_ptr + G1 * mt_len;
                    const double* myn_im_row = myn_im_ptr + G1 * mt_len;
                    const double* n_re_row = n_re_ptr + G2 * mt_len;
                    const double* n_im_row = n_im_ptr + G2 * mt_len;

                    npy_intp cls_off[3] = {0, c_counts[0], c_counts[0] + c_counts[1]};
                    for (unsigned char ct = 0; ct < 3; ct++)
                    {
                        const npy_intp cnt = c_counts[ct];
                        if (cnt == 0)
                            continue;
                        const npy_intp o0 = cls_off[ct];
                        for (npy_intp k0 = 0; k0 < cnt; k0 += MB)
                        {
                            const npy_intp mc = (k0 + MB <= cnt) ? MB : (cnt - k0);
                            const npy_intp pos = o0 + k0;
                            const double* deps_ptr = pdeps_base + pos;

                            alignas(64) double res_re[MB];
                            alignas(64) double res_im[MB];
                            alignas(64) double dres_re[MB];
                            alignas(64) double dres_im[MB];

                            for (npy_intp k = 0; k < mc; k++)
                            {
                                res_re[k] = 0.0;
                                res_im[k] = 0.0;
                                dres_re[k] = 0.0;
                                dres_im[k] = 0.0;
                            }

                            if (ct == 0)
                            {
                                for (npy_intp p = 0; p < np; p++)
                                {
                                    double wr = W_p[2 * p];
                                    double wi = W_p[2 * p + 1];
                                    if (wr == 0.0 && wi == 0.0)
                                        continue;
                                    double otr = ot_p[2 * p];
                                    double oti = ot_p[2 * p + 1] - eta;
                                    mpa_accum_pole_chunk(
                                        deps_ptr, mc, otr, -oti, oti * oti,
                                        wr, wi, res_re, res_im, dres_re, dres_im);
                                }
                            }
                            else if (ct == 1)
                            {
                                for (npy_intp p = 0; p < np; p++)
                                {
                                    double wr = W_p[2 * p];
                                    double wi = W_p[2 * p + 1];
                                    if (wr == 0.0 && wi == 0.0)
                                        continue;
                                    double otr = ot_p[2 * p];
                                    double oti = eta - ot_p[2 * p + 1];
                                    mpa_accum_pole_chunk(
                                        deps_ptr, mc, -otr, -oti, oti * oti,
                                        wr, wi, res_re, res_im, dres_re, dres_im);
                                }
                            }
                            else
                            {
                                const double* occ_ptr = pocc_base + pos;
                                const double* omf_ptr = pomf_base + pos;
                                for (npy_intp p = 0; p < np; p++)
                                {
                                    double wr = W_p[2 * p];
                                    double wi = W_p[2 * p + 1];
                                    if (wr == 0.0 && wi == 0.0)
                                        continue;
                                    double otr = ot_p[2 * p];
                                    double oti_m = ot_p[2 * p + 1] - eta;
                                    double oti_p = eta - ot_p[2 * p + 1];
                                    mpa_accum_pole_chunk_frac(
                                        deps_ptr, occ_ptr, omf_ptr, mc,
                                        otr, oti_m, oti_p, wr, wi,
                                        res_re, res_im, dres_re, dres_im);
                                }
                            }

                            const double* __restrict__ ar_p = myn_re_row + pos;
                            const double* __restrict__ ai_p = myn_im_row + pos;
                            const double* __restrict__ br_p = n_re_row + pos;
                            const double* __restrict__ bi_p = n_im_row + pos;
                            double* __restrict__ sr_p = loc_sr + pos;
                            double* __restrict__ si_p = loc_si + pos;
                            double* __restrict__ dsr_p = loc_dsr + pos;
                            double* __restrict__ dsi_p = loc_dsi + pos;

                            #pragma omp simd
                            for (npy_intp k = 0; k < mc; k++)
                            {
                                double ar = ar_p[k];
                                double ai = ai_p[k];
                                double br = br_p[k];
                                double bi = bi_p[k];
                                double pr = ar * br + ai * bi;
                                double pi = ai * br - ar * bi;
                                sr_p[k] += pr * res_re[k] + pi * res_im[k];
                                si_p[k] += pi * res_re[k] - pr * res_im[k];
                                dsr_p[k] += pr * dres_re[k] + pi * dres_im[k];
                                dsi_p[k] += pi * dres_re[k] - pr * dres_im[k];
                            }
                        }
                    }
                }
            }

            #ifdef _OPENMP
            if (use_omp)
            {
                #pragma omp critical
                {
                    for (npy_intp t = 0; t < mt_len; t++)
                    {
                        npy_intp idx2 = 2 * orig_ptr[t];
                        sigma_d[idx2] += loc_sr[t] * scale;
                        sigma_d[idx2 + 1] += loc_si[t] * scale;
                        dsigma_d[idx2] += loc_dsr[t] * scale;
                        dsigma_d[idx2 + 1] += loc_dsi[t] * scale;
                    }
                }
            }
            else
            #endif
            {
                for (npy_intp t = 0; t < mt_len; t++)
                {
                    npy_intp idx2 = 2 * orig_ptr[t];
                    sigma_d[idx2] += loc_sr[t] * scale;
                    sigma_d[idx2 + 1] += loc_si[t] * scale;
                    dsigma_d[idx2] += loc_dsr[t] * scale;
                    dsigma_d[idx2 + 1] += loc_dsi[t] * scale;
                }
            }
        }
    }

    Py_RETURN_NONE;
}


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

    double* x_d = (double*)PyArray_DATA(x_GG_obj);
    double* dx_d = (double*)PyArray_DATA(dx_GG_obj);
    const double* ot_d = (const double*)PyArray_DATA(omegat_obj);
    const double* W_d = (const double*)PyArray_DATA(W_obj);

    if (f < 0 || f > 1)
    {
        PyErr_SetString(PyExc_TypeError, "Occupation out of bounds.");
        return NULL;
    }

    const npy_intp ntot = (npy_intp)nG1 * nG2;
    const double scale = 2.0 * factor;
    const bool occ_one = (f > 1.0 - 1e-10);
    const bool occ_zero = (f < 1e-10);
    const double omf = 1.0 - f;

    if (trailing)
    {
        #pragma omp parallel for schedule(static) if(ntot >= 4096)
        for (npy_intp idx = 0; idx < ntot; idx++)
        {
            const double* ot_p = ot_d + idx * np * 2;
            const double* W_p = W_d + idx * np * 2;
            double rr = 0.0, ri = 0.0;
            double drr = 0.0, dri = 0.0;
            if (occ_one)
            {
                for (int p = 0; p < np; p++)
                {
                    double wr = W_p[2 * p], wi = W_p[2 * p + 1];
                    if (wr == 0.0 && wi == 0.0)
                        continue;
                    double ar = omega + ot_p[2 * p];
                    double ai = ot_p[2 * p + 1] - eta;
                    double d2 = ar * ar + ai * ai;
                    double x1r, x1i;
                    if (d2 > 1e-250 && d2 < 1e250)
                    {
                        double inv = 1.0 / d2;
                        x1r = ar * inv;
                        x1i = -ai * inv;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, ar, ai, x1r, x1i);
                    }
                    double twr = x1r * wr - x1i * wi;
                    double twi = x1r * wi + x1i * wr;
                    rr += twr;
                    ri += twi;
                    drr -= x1r * twr - x1i * twi;
                    dri -= x1r * twi + x1i * twr;
                }
            }
            else if (occ_zero)
            {
                for (int p = 0; p < np; p++)
                {
                    double wr = W_p[2 * p], wi = W_p[2 * p + 1];
                    if (wr == 0.0 && wi == 0.0)
                        continue;
                    double br = omega - ot_p[2 * p];
                    double bi = eta - ot_p[2 * p + 1];
                    double d2 = br * br + bi * bi;
                    double x2r, x2i;
                    if (d2 > 1e-250 && d2 < 1e250)
                    {
                        double inv = 1.0 / d2;
                        x2r = br * inv;
                        x2i = -bi * inv;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, br, bi, x2r, x2i);
                    }
                    double twr = x2r * wr - x2i * wi;
                    double twi = x2r * wi + x2i * wr;
                    rr += twr;
                    ri += twi;
                    drr -= x2r * twr - x2i * twi;
                    dri -= x2r * twi + x2i * twr;
                }
            }
            else
            {
                for (int p = 0; p < np; p++)
                {
                    double wr = W_p[2 * p], wi = W_p[2 * p + 1];
                    if (wr == 0.0 && wi == 0.0)
                        continue;
                    double ar = omega + ot_p[2 * p];
                    double ai = ot_p[2 * p + 1] - eta;
                    double x1r, x1i;
                    double d1 = ar * ar + ai * ai;
                    if (d1 > 1e-250 && d1 < 1e250)
                    {
                        double inv1 = 1.0 / d1;
                        x1r = ar * inv1;
                        x1i = -ai * inv1;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, ar, ai, x1r, x1i);
                    }
                    double br = omega - ot_p[2 * p];
                    double bi = eta - ot_p[2 * p + 1];
                    double x2r, x2i;
                    double d2 = br * br + bi * bi;
                    if (d2 > 1e-250 && d2 < 1e250)
                    {
                        double inv2 = 1.0 / d2;
                        x2r = br * inv2;
                        x2i = -bi * inv2;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, br, bi, x2r, x2i);
                    }
                    double x12r = x1r * x1r - x1i * x1i;
                    double x12i = 2.0 * x1r * x1i;
                    double x22r = x2r * x2r - x2i * x2i;
                    double x22i = 2.0 * x2r * x2i;
                    double tr = f * x1r + omf * x2r;
                    double ti = f * x1i + omf * x2i;
                    double dtr = f * x12r + omf * x22r;
                    double dti = f * x12i + omf * x22i;
                    rr += tr * wr - ti * wi;
                    ri += tr * wi + ti * wr;
                    drr -= dtr * wr - dti * wi;
                    dri -= dtr * wi + dti * wr;
                }
            }
            x_d[2 * idx] = rr * scale;
            x_d[2 * idx + 1] = ri * scale;
            dx_d[2 * idx] = drr * scale;
            dx_d[2 * idx + 1] = dri * scale;
        }
    }
    else
    {
        for (npy_intp idx = 0; idx < 2 * ntot; idx++)
        {
            x_d[idx] = 0.0;
            dx_d[idx] = 0.0;
        }
        for (int p = 0; p < np; p++)
        {
            const double* ot_p = ot_d + (npy_intp)p * ntot * 2;
            const double* W_p = W_d + (npy_intp)p * ntot * 2;
            if (occ_one)
            {
                #pragma omp parallel for schedule(static) if(ntot >= 4096)
                for (npy_intp idx = 0; idx < ntot; idx++)
                {
                    double wr = W_p[2 * idx], wi = W_p[2 * idx + 1];
                    if (wr == 0.0 && wi == 0.0)
                        continue;
                    double ar = omega + ot_p[2 * idx];
                    double ai = ot_p[2 * idx + 1] - eta;
                    double d2 = ar * ar + ai * ai;
                    double x1r, x1i;
                    if (d2 > 1e-250 && d2 < 1e250)
                    {
                        double inv = 1.0 / d2;
                        x1r = ar * inv;
                        x1i = -ai * inv;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, ar, ai, x1r, x1i);
                    }
                    double twr = x1r * wr - x1i * wi;
                    double twi = x1r * wi + x1i * wr;
                    x_d[2 * idx] += twr;
                    x_d[2 * idx + 1] += twi;
                    dx_d[2 * idx] -= x1r * twr - x1i * twi;
                    dx_d[2 * idx + 1] -= x1r * twi + x1i * twr;
                }
            }
            else if (occ_zero)
            {
                #pragma omp parallel for schedule(static) if(ntot >= 4096)
                for (npy_intp idx = 0; idx < ntot; idx++)
                {
                    double wr = W_p[2 * idx], wi = W_p[2 * idx + 1];
                    if (wr == 0.0 && wi == 0.0)
                        continue;
                    double br = omega - ot_p[2 * idx];
                    double bi = eta - ot_p[2 * idx + 1];
                    double d2 = br * br + bi * bi;
                    double x2r, x2i;
                    if (d2 > 1e-250 && d2 < 1e250)
                    {
                        double inv = 1.0 / d2;
                        x2r = br * inv;
                        x2i = -bi * inv;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, br, bi, x2r, x2i);
                    }
                    double twr = x2r * wr - x2i * wi;
                    double twi = x2r * wi + x2i * wr;
                    x_d[2 * idx] += twr;
                    x_d[2 * idx + 1] += twi;
                    dx_d[2 * idx] -= x2r * twr - x2i * twi;
                    dx_d[2 * idx + 1] -= x2r * twi + x2i * twr;
                }
            }
            else
            {
                #pragma omp parallel for schedule(static) if(ntot >= 4096)
                for (npy_intp idx = 0; idx < ntot; idx++)
                {
                    double wr = W_p[2 * idx], wi = W_p[2 * idx + 1];
                    if (wr == 0.0 && wi == 0.0)
                        continue;
                    double ar = omega + ot_p[2 * idx];
                    double ai = ot_p[2 * idx + 1] - eta;
                    double x1r, x1i;
                    double d1 = ar * ar + ai * ai;
                    if (d1 > 1e-250 && d1 < 1e250)
                    {
                        double inv1 = 1.0 / d1;
                        x1r = ar * inv1;
                        x1i = -ai * inv1;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, ar, ai, x1r, x1i);
                    }
                    double br = omega - ot_p[2 * idx];
                    double bi = eta - ot_p[2 * idx + 1];
                    double x2r, x2i;
                    double d2 = br * br + bi * bi;
                    if (d2 > 1e-250 && d2 < 1e250)
                    {
                        double inv2 = 1.0 / d2;
                        x2r = br * inv2;
                        x2i = -bi * inv2;
                    }
                    else
                    {
                        mpa_cdiv(1.0, 0.0, br, bi, x2r, x2i);
                    }
                    double x12r = x1r * x1r - x1i * x1i;
                    double x12i = 2.0 * x1r * x1i;
                    double x22r = x2r * x2r - x2i * x2i;
                    double x22i = 2.0 * x2r * x2i;
                    double tr = f * x1r + omf * x2r;
                    double ti = f * x1i + omf * x2i;
                    double dtr = f * x12r + omf * x22r;
                    double dti = f * x12i + omf * x22i;
                    x_d[2 * idx] += tr * wr - ti * wi;
                    x_d[2 * idx + 1] += tr * wi + ti * wr;
                    dx_d[2 * idx] -= dtr * wr - dti * wi;
                    dx_d[2 * idx + 1] -= dtr * wi + dti * wr;
                }
            }
        }
        #pragma omp parallel for schedule(static) if(ntot >= 4096)
        for (npy_intp idx = 0; idx < 2 * ntot; idx++)
        {
            x_d[idx] *= scale;
            dx_d[idx] *= scale;
        }
    }
    Py_RETURN_NONE;
}

PyObject* evaluate_mpa_poly(PyObject *self, PyObject *args)
{
    if (PyTuple_GET_SIZE(args) == 3)
        return aberth_roots_impl(args);
    if (PyTuple_GET_SIZE(args) == 10)
        return contract_mpa_hw_impl(args);
    return evaluate_mpa_poly_8_9(args);
}


static void array_byte_span(PyArrayObject* arr, uintptr_t& lo, uintptr_t& hi)
{
    const int nd = PyArray_NDIM(arr);
    const npy_intp* dims = PyArray_DIMS(arr);
    const npy_intp* strides = PyArray_STRIDES(arr);
    const npy_intp itemsize = PyArray_ITEMSIZE(arr);
    intptr_t min_off = 0;
    intptr_t max_off = 0;
    for (int d = 0; d < nd; d++)
    {
        if (dims[d] <= 0)
        {
            lo = hi = 0;
            return;
        }
        intptr_t span = (intptr_t)(dims[d] - 1) * (intptr_t)strides[d];
        if (span < 0)
            min_off += span;
        else
            max_off += span;
    }
    uintptr_t base = (uintptr_t)PyArray_DATA(arr);
    lo = (uintptr_t)((intptr_t)base + min_off);
    hi = (uintptr_t)((intptr_t)base + max_off + (intptr_t)itemsize);
}


static bool arrays_may_overlap(PyArrayObject* a, PyArrayObject* b)
{
    uintptr_t alo, ahi, blo, bhi;
    array_byte_span(a, alo, ahi);
    array_byte_span(b, blo, bhi);
    if (alo == ahi || blo == bhi)
        return false;
    return (alo < bhi) && (blo < ahi);
}


PyObject* gather_fft_scaled(PyObject *self, PyObject *args)
{
    PyArrayObject* src_obj;
    PyArrayObject* idx_obj;
    double scale;
    PyArrayObject* out_obj;

    if (!PyArg_ParseTuple(args, "OOdO", &src_obj, &idx_obj, &scale, &out_obj))
        return NULL;

    if (!PyArray_Check(src_obj) || !PyArray_Check(idx_obj) ||
        !PyArray_Check(out_obj))
    {
        PyErr_SetString(PyExc_TypeError, "gather_fft_scaled expects NumPy arrays.");
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(out_obj))
    {
        PyErr_SetString(PyExc_ValueError, "out must be writeable.");
        return NULL;
    }
    if (!PyArray_ISALIGNED(src_obj) || !PyArray_ISALIGNED(idx_obj) ||
        !PyArray_ISALIGNED(out_obj) ||
        !PyArray_ISNOTSWAPPED(src_obj) || !PyArray_ISNOTSWAPPED(idx_obj) ||
        !PyArray_ISNOTSWAPPED(out_obj))
    {
        PyErr_SetString(PyExc_ValueError,
                        "Arrays must be aligned and native-endian in gather_fft_scaled.");
        return NULL;
    }
    if (PyArray_TYPE(src_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(out_obj) != NPY_COMPLEX128 ||
        (PyArray_TYPE(idx_obj) != NPY_INT32 &&
         PyArray_TYPE(idx_obj) != NPY_INT64))
    {
        PyErr_SetString(PyExc_TypeError, "Unexpected array dtypes in gather_fft_scaled.");
        return NULL;
    }
    if (!PyArray_IS_C_CONTIGUOUS(src_obj) || !PyArray_IS_C_CONTIGUOUS(idx_obj))
    {
        PyErr_SetString(PyExc_TypeError, "src and idx must be C-contiguous.");
        return NULL;
    }
    if (PyArray_NDIM(src_obj) != 2 || PyArray_NDIM(idx_obj) != 1)
    {
        PyErr_SetString(PyExc_ValueError, "src must be 2D and idx must be 1D.");
        return NULL;
    }
    const int out_ndim = PyArray_NDIM(out_obj);
    if (out_ndim != 2 && out_ndim != 3)
    {
        PyErr_SetString(PyExc_ValueError, "out must be 2D or 3D.");
        return NULL;
    }

    const npy_intp cnt = PyArray_DIM(src_obj, 0);
    const npy_intp nQ = PyArray_DIM(src_obj, 1);
    const npy_intp nG = PyArray_DIM(idx_obj, 0);
    npy_intp n0 = (out_ndim == 2) ? PyArray_DIM(out_obj, 0) : PyArray_DIM(out_obj, 0);
    npy_intp n1 = (out_ndim == 2) ? 1 : PyArray_DIM(out_obj, 1);
    npy_intp out_nG = PyArray_DIM(out_obj, out_ndim - 1);
    if (n0 * n1 != cnt || out_nG != nG)
    {
        PyErr_SetString(PyExc_ValueError, "Dimension mismatch in gather_fft_scaled.");
        return NULL;
    }
    if (arrays_may_overlap(src_obj, out_obj) ||
        arrays_may_overlap(idx_obj, out_obj))
    {
        PyErr_SetString(PyExc_ValueError,
                        "out must not overlap src or idx in gather_fft_scaled.");
        return NULL;
    }
    if (cnt == 0 || nG == 0)
        Py_RETURN_NONE;

    const double_complex* src_base = (const double_complex*)PyArray_DATA(src_obj);
    char* out_base = (char*)PyArray_DATA(out_obj);
    const npy_intp s0 = PyArray_STRIDES(out_obj)[0];
    const npy_intp s1 = (out_ndim == 3) ? PyArray_STRIDES(out_obj)[1] : 0;
    const npy_intp sg = PyArray_STRIDES(out_obj)[out_ndim - 1];
    const bool unit_g = (sg == (npy_intp)sizeof(double_complex));

    auto run_loop = [&](const auto* idx_ptr) -> PyObject* {
        for (npy_intp g = 0; g < nG; g++)
        {
            npy_intp q = (npy_intp)idx_ptr[g];
            if (q < 0 || q >= nQ)
            {
                PyErr_SetString(PyExc_IndexError, "Index out of bounds in gather_fft_scaled.");
                return NULL;
            }
        }
        npy_intp row = 0;
        for (npy_intp i = 0; i < n0; i++)
        {
            char* out_i = out_base + i * s0;
            for (npy_intp j = 0; j < n1; j++, row++)
            {
                const double_complex* s_row = src_base + row * nQ;
                char* out_ij = out_i + j * s1;
                if (unit_g)
                {
                    double_complex* dst = (double_complex*)out_ij;
                    for (npy_intp g = 0; g < nG; g++)
                        dst[g] = s_row[idx_ptr[g]] * scale;
                }
                else
                {
                    for (npy_intp g = 0; g < nG; g++)
                        *(double_complex*)(out_ij + g * sg) = s_row[idx_ptr[g]] * scale;
                }
            }
        }
        Py_RETURN_NONE;
    };

    if (PyArray_TYPE(idx_obj) == NPY_INT32)
        return run_loop((const npy_int32*)PyArray_DATA(idx_obj));
    return run_loop((const npy_int64*)PyArray_DATA(idx_obj));
}


PyObject* map_pseudo_waves_gather(PyObject *self, PyObject *args)
{
    PyArrayObject* src_obj;
    PyArrayObject* perm_obj;
    PyArrayObject* out_obj;
    int conj_flag;

    if (!PyArg_ParseTuple(args, "OOOi", &src_obj, &perm_obj, &out_obj, &conj_flag))
        return NULL;

    if (!PyArray_Check(src_obj) || !PyArray_Check(perm_obj) ||
        !PyArray_Check(out_obj))
    {
        PyErr_SetString(PyExc_TypeError, "map_pseudo_waves_gather expects NumPy arrays.");
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(out_obj))
    {
        PyErr_SetString(PyExc_ValueError, "out must be writeable.");
        return NULL;
    }
    if (!PyArray_ISALIGNED(src_obj) || !PyArray_ISALIGNED(perm_obj) ||
        !PyArray_ISALIGNED(out_obj) ||
        !PyArray_ISNOTSWAPPED(src_obj) || !PyArray_ISNOTSWAPPED(perm_obj) ||
        !PyArray_ISNOTSWAPPED(out_obj))
    {
        PyErr_SetString(PyExc_ValueError,
                        "Arrays must be aligned and native-endian in map_pseudo_waves_gather.");
        return NULL;
    }
    if (!PyArray_IS_C_CONTIGUOUS(src_obj) ||
        !PyArray_IS_C_CONTIGUOUS(perm_obj) ||
        !PyArray_IS_C_CONTIGUOUS(out_obj))
    {
        PyErr_SetString(PyExc_TypeError, "Arrays must be C-contiguous.");
        return NULL;
    }
    if (PyArray_NDIM(src_obj) != 2 || PyArray_NDIM(out_obj) != 2 ||
        PyArray_NDIM(perm_obj) != 1)
    {
        PyErr_SetString(PyExc_ValueError, "src/out must be 2D and perm must be 1D.");
        return NULL;
    }
    const npy_intp n = PyArray_DIM(src_obj, 0);
    const npy_intp nR = PyArray_DIM(src_obj, 1);
    if (PyArray_DIM(out_obj, 0) != n || PyArray_DIM(out_obj, 1) != nR ||
        PyArray_DIM(perm_obj, 0) != nR)
    {
        PyErr_SetString(PyExc_ValueError, "Dimension mismatch in map_pseudo_waves_gather.");
        return NULL;
    }
    if (arrays_may_overlap(src_obj, out_obj) ||
        arrays_may_overlap(perm_obj, out_obj))
    {
        PyErr_SetString(PyExc_ValueError,
                        "out must not overlap src or perm in map_pseudo_waves_gather.");
        return NULL;
    }
    const int stype = PyArray_TYPE(src_obj);
    if (stype != PyArray_TYPE(out_obj) ||
        (stype != NPY_COMPLEX128 && stype != NPY_FLOAT64) ||
        (PyArray_TYPE(perm_obj) != NPY_INT32 &&
         PyArray_TYPE(perm_obj) != NPY_INT64))
    {
        PyErr_SetString(PyExc_TypeError, "Unsupported dtypes in map_pseudo_waves_gather.");
        return NULL;
    }
    if (n == 0 || nR == 0)
        Py_RETURN_NONE;

    auto dispatch_perm = [&](const auto* perm) -> PyObject* {
        for (npy_intp r = 0; r < nR; r++)
        {
            npy_intp p = (npy_intp)perm[r];
            if (p < 0 || p >= nR)
            {
                PyErr_SetString(PyExc_IndexError, "Permutation index out of bounds.");
                return NULL;
            }
        }
        if (stype == NPY_COMPLEX128)
        {
            const double_complex* src = (const double_complex*)PyArray_DATA(src_obj);
            double_complex* dst = (double_complex*)PyArray_DATA(out_obj);
            if (conj_flag)
            {
                for (npy_intp b = 0; b < n; b++)
                {
                    const double_complex* s = src + b * nR;
                    double_complex* d = dst + b * nR;
                    for (npy_intp r = 0; r < nR; r++)
                    {
                        double_complex v = s[perm[r]];
                        d[r] = double_complex(v.real(), -v.imag());
                    }
                }
            }
            else
            {
                for (npy_intp b = 0; b < n; b++)
                {
                    const double_complex* s = src + b * nR;
                    double_complex* d = dst + b * nR;
                    for (npy_intp r = 0; r < nR; r++)
                        d[r] = s[perm[r]];
                }
            }
        }
        else
        {
            const double* src = (const double*)PyArray_DATA(src_obj);
            double* dst = (double*)PyArray_DATA(out_obj);
            for (npy_intp b = 0; b < n; b++)
            {
                const double* s = src + b * nR;
                double* d = dst + b * nR;
                for (npy_intp r = 0; r < nR; r++)
                    d[r] = s[perm[r]];
            }
        }
        Py_RETURN_NONE;
    };

    if (PyArray_TYPE(perm_obj) == NPY_INT32)
        return dispatch_perm((const npy_int32*)PyArray_DATA(perm_obj));
    return dispatch_perm((const npy_int64*)PyArray_DATA(perm_obj));
}


PyObject* symmetrize_wGG_batch(PyObject *self, PyObject *args)
{
    PyArrayObject* A_obj;
    PyArrayObject* G_obj;
    PyArrayObject* sign_obj;

    if (!PyArg_ParseTuple(args, "OOO", &A_obj, &G_obj, &sign_obj))
        return NULL;

    if (!PyArray_Check(A_obj) || !PyArray_Check(G_obj) || !PyArray_Check(sign_obj))
    {
        PyErr_SetString(PyExc_TypeError, "symmetrize_wGG_batch expects NumPy arrays.");
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(A_obj))
    {
        PyErr_SetString(PyExc_ValueError, "A_wGG must be writeable.");
        return NULL;
    }
    if (!PyArray_ISALIGNED(A_obj) || !PyArray_ISALIGNED(G_obj) ||
        !PyArray_ISALIGNED(sign_obj) ||
        !PyArray_ISNOTSWAPPED(A_obj) || !PyArray_ISNOTSWAPPED(G_obj) ||
        !PyArray_ISNOTSWAPPED(sign_obj))
    {
        PyErr_SetString(PyExc_ValueError,
                        "Arrays must be aligned and native-endian in symmetrize_wGG_batch.");
        return NULL;
    }
    if (!PyArray_IS_C_CONTIGUOUS(A_obj) ||
        !PyArray_IS_C_CONTIGUOUS(G_obj) ||
        !PyArray_IS_C_CONTIGUOUS(sign_obj))
    {
        PyErr_SetString(PyExc_TypeError, "Arrays must be C-contiguous.");
        return NULL;
    }
    if (PyArray_NDIM(A_obj) != 3 || PyArray_NDIM(G_obj) != 2 ||
        PyArray_NDIM(sign_obj) != 1)
    {
        PyErr_SetString(PyExc_ValueError, "Expected A_wGG(3D), G_sG(2D), sign_s(1D).");
        return NULL;
    }
    if (PyArray_TYPE(A_obj) != NPY_COMPLEX128 ||
        PyArray_TYPE(G_obj) != NPY_INT32 ||
        PyArray_TYPE(sign_obj) != NPY_INT32)
    {
        PyErr_SetString(PyExc_TypeError, "Expected complex128 A_wGG and int32 G_sG/sign_s.");
        return NULL;
    }

    const npy_intp nw = PyArray_DIM(A_obj, 0);
    const npy_intp nG = PyArray_DIM(A_obj, 1);
    const npy_intp nsym = PyArray_DIM(G_obj, 0);
    if (PyArray_DIM(A_obj, 2) != nG || PyArray_DIM(G_obj, 1) != nG ||
        PyArray_DIM(sign_obj, 0) != nsym)
    {
        PyErr_SetString(PyExc_ValueError, "Dimension mismatch in symmetrize_wGG_batch.");
        return NULL;
    }
    if (nw == 0 || nG == 0 || nsym == 0)
        Py_RETURN_NONE;

    const npy_int32* G_sG = (const npy_int32*)PyArray_DATA(G_obj);
    const npy_int32* sign_s = (const npy_int32*)PyArray_DATA(sign_obj);
    for (npy_intp s = 0; s < nsym; s++)
    {
        if (sign_s[s] != 1 && sign_s[s] != -1)
        {
            PyErr_SetString(PyExc_ValueError, "sign_s elements must be +1 or -1.");
            return NULL;
        }
        const npy_int32* G_G = G_sG + s * nG;
        for (npy_intp g = 0; g < nG; g++)
        {
            if (G_G[g] < 0 || G_G[g] >= nG)
            {
                PyErr_SetString(PyExc_IndexError, "G_sG index out of bounds.");
                return NULL;
            }
        }
    }

    double_complex* A_base = (double_complex*)PyArray_DATA(A_obj);
    const npy_intp nG2 = nG * nG;
    const double inv_nsym = 1.0 / (double)nsym;

    #ifdef _OPENMP
    constexpr size_t MAX_SCRATCH_BYTES = 256ULL * 1024ULL * 1024ULL;
    const size_t mat_bytes = (size_t)nG2 * sizeof(double_complex);
    int nthreads = omp_get_max_threads();
    if ((npy_intp)nthreads > nw)
        nthreads = (int)nw;
    if (mat_bytes > 0)
    {
        const size_t max_by_mem = MAX_SCRATCH_BYTES / mat_bytes;
        if (max_by_mem < (size_t)nthreads)
            nthreads = (int)max_by_mem;
    }
    if (nthreads < 1)
        nthreads = 1;
    const bool use_omp = (nthreads > 1 && nw > 1);
    #endif

    #pragma omp parallel if(use_omp) num_threads(nthreads)
    {
        std::vector<double_complex> tmp_buf((size_t)nG2);
        double_complex* tmp_GG = tmp_buf.data();

        #pragma omp for schedule(static)
        for (npy_intp w = 0; w < nw; w++)
        {
            double_complex* A_GG = A_base + w * nG2;
            for (npy_intp i = 0; i < nG2; i++)
                tmp_GG[i] = double_complex(0.0, 0.0);

            for (npy_intp s = 0; s < nsym; s++)
            {
                const npy_int32* G_G = G_sG + s * nG;
                if (sign_s[s] == 1)
                {
                    for (npy_intp g0 = 0; g0 < nG; g0++)
                    {
                        const double_complex* a_row = A_GG + (npy_intp)G_G[g0] * nG;
                        double_complex* b_row = tmp_GG + g0 * nG;
                        for (npy_intp g1 = 0; g1 < nG; g1++)
                            b_row[g1] += a_row[G_G[g1]];
                    }
                }
                else
                {
                    constexpr npy_intp TB = 32;
                    for (npy_intp g0_b = 0; g0_b < nG; g0_b += TB)
                    {
                        const npy_intp g0_e = (g0_b + TB <= nG) ? (g0_b + TB) : nG;
                        for (npy_intp g1_b = 0; g1_b < nG; g1_b += TB)
                        {
                            const npy_intp g1_e = (g1_b + TB <= nG) ? (g1_b + TB) : nG;
                            for (npy_intp g1 = g1_b; g1 < g1_e; g1++)
                            {
                                const double_complex* a_row = A_GG + (npy_intp)G_G[g1] * nG;
                                for (npy_intp g0 = g0_b; g0 < g0_e; g0++)
                                    tmp_GG[g0 * nG + g1] += a_row[G_G[g0]];
                            }
                        }
                    }
                }
            }

            for (npy_intp i = 0; i < nG2; i++)
                A_GG[i] = tmp_GG[i] * inv_nsym;
        }
    }

    Py_RETURN_NONE;
}
