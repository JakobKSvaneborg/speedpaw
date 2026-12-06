"""Exact double-precision GPU CuPy RawKernel/RawModule XC evaluators.

Implements:
- Exact spin-unpolarized SCAN (``MGGA_X_SCAN`` + ``MGGA_C_SCAN`` with
  ``disable_fhc=True``, ``nspins=1``) matching LibXC 7.0 across all
  density/gradient/kinetic-energy regimes.
- Exact spin-unpolarized and spin-polarized hybrid semilocal GGA kernels
  (``HYB_GGA_XC_HSE06``, ``HYB_GGA_XC_HSE03``, ``HYB_GGA_XC_PBEH``) matching
  LibXC 7.0 across all density, gradient, and spin-polarization regimes.
- Fused PAW GGA/MGGA radial/angular prep and adjoint kernels compiled in a
  single ``RawModule`` (1 NVRTC compilation instead of 4).

Functionals whose extreme spin-polarization ``1 - |zeta|`` cancellation breaks
``< 1e-11`` parity (e.g. spin-polarized ``SCAN`` at ``n_min / n_max < 1e-5``)
intentionally fall back cleanly to LibXC.
"""
from __future__ import annotations

import math

import numpy as np

import gpaw.cgpaw as cgpaw
from gpaw.xc.libxc import LibXC

_SCAN_X_ID = 263
_SCAN_C_ID = 267
_SCAN_NSPINS1_ARGS = (-1, _SCAN_X_ID, _SCAN_C_ID, 1)

_HSE06_ID = (cgpaw.lxcXCFuncNum('HYB_GGA_XC_HSE06')
             if hasattr(cgpaw, 'lxcXCFuncNum') else 428)
_HSE03_ID = (cgpaw.lxcXCFuncNum('HYB_GGA_XC_HSE03')
             if hasattr(cgpaw, 'lxcXCFuncNum') else 427)
_PBEH_ID = (cgpaw.lxcXCFuncNum('HYB_GGA_XC_PBEH')
            if hasattr(cgpaw, 'lxcXCFuncNum') else 406)

# (xc_id, -1, -1) -> (mode: 0=PBEH, 1=HSE/WPBEH, beta, omega_pbe)
_HYB_GGA_SPECS: dict[tuple[int, int, int], tuple[int, float, float]] = {}
if _HSE06_ID is not None:
    _HYB_GGA_SPECS[(int(_HSE06_ID), -1, -1)] = (1, 0.25, 0.11)
if _HSE03_ID is not None:
    _HYB_GGA_SPECS[(int(_HSE03_ID), -1, -1)] = (
        1, 0.25, 0.18898815748423098)
if _PBEH_ID is not None:
    _HYB_GGA_SPECS[(int(_PBEH_ID), -1, -1)] = (0, 0.25, 0.0)

_GPU_SCAN_KERNELS: dict[int, object] = {}
_GPU_HYB_GGA_KERNELS: dict[int, tuple[object, object]] = {}


def is_gpu_scan_supported(xc, nspins: int) -> bool:
    """Return True iff *xc* can be evaluated identically by our GPU kernel."""
    if int(nspins) != 1:
        return False
    kernel = getattr(xc, 'kernel', None)
    if not isinstance(kernel, LibXC):
        return False
    if getattr(kernel, '_creation_args', None) != _SCAN_NSPINS1_ARGS:
        return False
    if not bool(getattr(kernel, 'disable_fhc', False)):
        return False
    if not bool(getattr(kernel, '_fhc_disabled', False)):
        return False
    if getattr(kernel, 'omega', None) is not None:
        return False
    return True


_SCAN_NSPINS1_CUDA_SRC = r"""
#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

__device__ __forceinline__ double pw92_unpol(
        double rs, double A, double alpha1,
        double beta1, double beta2, double beta3, double beta4,
        double* d_drs)
{
    double rsh = sqrt(rs);
    double Q0 = -2.0 * A * (1.0 + alpha1 * rs);
    double dQ0 = -2.0 * A * alpha1;
    double Q1 = 2.0 * A * rsh * (
        beta1 + rsh * (beta2 + rsh * (beta3 + beta4 * rsh)));
    double dQ1 = 2.0 * A * (
        0.5 * beta1 / rsh + beta2 + 1.5 * beta3 * rsh + 2.0 * beta4 * rs);
    double Q2 = log(1.0 + 1.0 / Q1);
    double dQ2 = -dQ1 / (Q1 * (Q1 + 1.0));
    *d_drs = dQ0 * Q2 + Q0 * dQ2;
    return Q0 * Q2;
}

extern "C" __global__ void gpaw_xc_scan_nspins1_f64(
        const double* __restrict__ n_g,
        double* __restrict__ dedn_g,
        double* __restrict__ e_g,
        const double* __restrict__ sigma_g,
        double* __restrict__ dedsigma_g,
        const double* __restrict__ tau_g,
        double* __restrict__ dedtau_g,
        long long ng)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng)
        return;

    const double NMIN = 1.0e-10;
    const double TMIN = 1.0e-20;

    double rho = n_g[i];
    if (rho < NMIN)
        rho = NMIN;

    double sig = sigma_g[i];
    if (sig < 0.0)
        sig = 0.0;

    double tau = tau_g[i];
    if (tau < TMIN)
        tau = TMIN;

    // ------------------------------------------------------------------
    // 1. Exchange: MGGA_X_SCAN (unpolarized)
    // ------------------------------------------------------------------
    const double k1 = 0.065;
    const double a1_x = 4.9479;
    const double b3_x = 0.5;
    const double b2_x = sqrt(5913.0 / 405000.0);
    const double b1_x = (511.0 / 13500.0) / (2.0 * b2_x);
    const double mu_ak = 10.0 / 81.0;
    const double c1_x = 0.667;
    const double c2_x = 0.8;
    const double d_x = 1.24;

    const double ckf = pow(3.0 * M_PI * M_PI, 1.0 / 3.0);
    const double ax = -0.75 * pow(3.0 / M_PI, 1.0 / 3.0);
    const double ctau_unif = 0.3 * pow(3.0 * M_PI * M_PI, 2.0 / 3.0);

    double rho13 = pow(rho, 1.0 / 3.0);
    double rho43 = rho * rho13;
    double rho83 = rho43 * rho43;
    // alpha = (tau - tauw) / tau_unif
    double tau_unif = ctau_unif * rho43 * rho13;
    double den_p = 4.0 * ckf * ckf * rho83;
    double p = sig / den_p;
    double dp_dn = -(8.0 / 3.0) * p / rho;
    double dp_dsig = 1.0 / den_p;

    // tauw = |grad n|^2 / (8 * n)
    double tauw = sig / (8.0 * rho);
    double dtauw_dn = -tauw / rho;
    double dtauw_dsig = 1.0 / (8.0 * rho);

    double alpha = (tau - tauw) / tau_unif;
    double dalpha_dn = (
        (-dtauw_dn - (5.0 / 3.0) * (tau - tauw) / rho) / tau_unif);
    double dalpha_dsig = -dtauw_dsig / tau_unif;
    double dalpha_dtau = 1.0 / tau_unif;

    // x(p, alpha) and h1x(x)
    double b4 = mu_ak * mu_ak / k1 - 1606.0 / 18225.0 - b1_x * b1_x;
    double oma = 1.0 - alpha;

    double x_var = (
        mu_ak * p
        + b4 * p * p * exp(-fabs(b4) * p / mu_ak)
        + (b1_x * p + b2_x * oma * exp(-b3_x * oma * oma))
        * (b1_x * p + b2_x * oma * exp(-b3_x * oma * oma)));

    // Derivative of x wrt p
    double dx_dp = (
        mu_ak
        + b4 * p * (2.0 - fabs(b4) * p / mu_ak) * exp(-fabs(b4) * p / mu_ak)
        + 2.0 * b1_x * (b1_x * p + b2_x * oma * exp(-b3_x * oma * oma)));

    // Derivative of x wrt alpha
    double e_b3 = exp(-b3_x * oma * oma);
    double d_b2part = b2_x * (-1.0 + 2.0 * b3_x * oma * oma) * e_b3;
    double dx_dalpha = 2.0 * (b1_x * p + b2_x * oma * e_b3) * d_b2part;

    double h1x_den = k1 + x_var;
    double h1x = 1.0 + k1 - k1 * k1 / h1x_den;
    double dh1x_dx = (k1 * k1) / (h1x_den * h1x_den);

    // gx(p) = 1 - exp(-a1_x / p^(1/4))
    double gx, dgx_dp;
    if (p > 1.0e-30) {
        double p14 = pow(p, 0.25);
        double arg = a1_x / p14;
        if (arg > 700.0) {
            gx = 1.0;
            dgx_dp = 0.0;
        } else {
            double e_gx = exp(-arg);
            gx = -expm1(-arg);
            dgx_dp = -0.25 * (arg / p) * e_gx;
        }
    } else {
        gx = 1.0;
        dgx_dp = 0.0;
    }

    // fx(alpha)
    double fx, dfx_dalpha;
    if (alpha < 1.0) {
        double a1m = 1.0 - alpha;
        double e_fx = exp(-c1_x * alpha / a1m);
        fx = e_fx;
        dfx_dalpha = -(c1_x / (a1m * a1m)) * e_fx;
    } else if (alpha > 1.0) {
        double am1 = alpha - 1.0;
        double e_fx = exp(-c2_x / am1);
        fx = -d_x * e_fx;
        dfx_dalpha = -d_x * (c2_x / (am1 * am1)) * e_fx;
    } else {
        fx = 0.0;
        dfx_dalpha = 0.0;
    }

    const double h0x = 1.174;
    double F_x = (h1x + fx * (h0x - h1x)) * gx;
    double dFx_dp = (
        (dh1x_dx * dx_dp * (1.0 - fx)) * gx
        + (h1x + fx * (h0x - h1x)) * dgx_dp);
    double dFx_dalpha = (
        (dh1x_dx * dx_dalpha * (1.0 - fx) + dfx_dalpha * (h0x - h1x)) * gx);

    double ex_unif = ax * rho13;
    double ex_density = rho * ex_unif * F_x;
    double vx_dn = (4.0 / 3.0) * ex_unif * F_x + rho * ex_unif * (
        dFx_dp * dp_dn + dFx_dalpha * dalpha_dn);
    double vx_dsig = rho * ex_unif * (
        dFx_dp * dp_dsig + dFx_dalpha * dalpha_dsig);
    double vx_dtau = rho * ex_unif * dFx_dalpha * dalpha_dtau;

    // ------------------------------------------------------------------
    // 2. Correlation: MGGA_C_SCAN (unpolarized)
    // ------------------------------------------------------------------
    const double rs_fac = pow(3.0 / (4.0 * M_PI), 1.0 / 3.0);
    double rs = rs_fac / rho13;
    double drs_dn = -(1.0 / 3.0) * rs / rho;

    // PW92_MOD spin=0 params (unpolarized)
    double dec0_drs;
    double ec0_lda = pw92_unpol(
        rs,
        0.0310907, 0.21370,
        7.5957, 3.5876, 1.6382, 0.49294,
        &dec0_drs);

    // t^2 = sigma / (4 * ks^2 * rho^2) = pi * sigma / (16 * ckf * rho^(7/3))
    double den_t2 = (16.0 / M_PI) * ckf * rho * rho43;
    double t2 = sig / den_t2;
    double dt2_dn = -(7.0 / 3.0) * t2 / rho;
    double dt2_dsig = 1.0 / den_t2;

    // beta_c(rs)
    const double beta0 = 0.06672455060314922;
    const double beta1 = 0.1;
    const double beta2 = 0.1778;
    double bden = 1.0 + beta2 * rs;
    double beta_c = beta0 * (1.0 + beta1 * rs) / bden;
    double dbeta_drs = beta0 * (beta1 - beta2) / (bden * bden);

    // w1 = exp(-ec0_lda / gamma1) - 1, gamma1 = (1 - ln 2) / pi^2
    const double gamma1 = (1.0 - log(2.0)) / (M_PI * M_PI);
    double exp_ec1 = exp(-ec0_lda / gamma1);
    double w1 = exp_ec1 - 1.0;
    double dw1_drs = -(dec0_drs / gamma1) * exp_ec1;

    // g_inf(s) = (1 + 4 * chi_inf * p)^(-1/4)
    const double chi_inf = 0.12802585262625815;
    double g_base = 1.0 + 4.0 * chi_inf * p;
    double g_c = pow(g_base, -0.25);
    double dgc_dp = -chi_inf * pow(g_base, -1.25);

    double A_t = beta_c / (gamma1 * w1);
    double dAt_drs = (
        dbeta_drs / (gamma1 * w1)
        - beta_c * dw1_drs / (gamma1 * w1 * w1));

    double A_t2 = A_t * t2;
    double gc1 = pow(1.0 + 4.0 * A_t2, -0.25);
    double dgc1_dAt2 = -pow(1.0 + 4.0 * A_t2, -1.25);
    double arg_H1 = 1.0 + w1 * (1.0 - gc1);
    double H1 = gamma1 * log(arg_H1);
    double dH1_dw1 = gamma1 * (1.0 - gc1) / arg_H1;
    double dH1_dgc1 = -gamma1 * w1 / arg_H1;
    double dH1_drs = dH1_dw1 * dw1_drs + dH1_dgc1 * dgc1_dAt2 * t2 * dAt_drs;
    double dH1_dt2 = dH1_dgc1 * dgc1_dAt2 * A_t;

    double ec1 = ec0_lda + H1;
    double dec1_drs = dec0_drs + dH1_drs;

    // Ec0 (alpha = 0, unpolarized G_c(0) = 1.0)
    const double b1c = 0.0285764;
    const double b2c = 0.0889;
    const double b3c = 0.125541;
    double rsh = sqrt(rs);
    double ec0_denom = 1.0 + b2c * rsh + b3c * rs;
    double ec0 = -b1c / ec0_denom;
    double dec0_0_drs = (
        b1c * (0.5 * b2c / rsh + b3c) / (ec0_denom * ec0_denom));

    double w0 = exp(-ec0 / b1c) - 1.0;
    double dw0_drs = -(dec0_0_drs / b1c) * (w0 + 1.0);

    double arg_H0 = 1.0 + w0 * (1.0 - g_c);
    double H0 = b1c * log(arg_H0);
    double dH0_dw0 = b1c * (1.0 - g_c) / arg_H0;
    double dH0_dgc = -b1c * w0 / arg_H0;
    double dH0_drs = dH0_dw0 * dw0_drs;
    double dH0_dp = dH0_dgc * dgc_dp;

    double ec0_full = ec0 + H0;
    double dec0_full_drs = dec0_0_drs + dH0_drs;
    double dec0_full_dp = dH0_dp;

    // fc(alpha)
    const double c1_c = 0.64;
    const double c2_c = 1.5;
    const double d_c = 0.7;
    double fc, dfc_dalpha;
    if (alpha < 1.0) {
        double a1m = 1.0 - alpha;
        double e_fc = exp(-c1_c * alpha / a1m);
        fc = e_fc;
        dfc_dalpha = -(c1_c / (a1m * a1m)) * e_fc;
    } else if (alpha > 1.0) {
        double am1 = alpha - 1.0;
        double e_fc = exp(-c2_c / am1);
        fc = -d_c * e_fc;
        dfc_dalpha = -d_c * (c2_c / (am1 * am1)) * e_fc;
    } else {
        fc = 0.0;
        dfc_dalpha = 0.0;
    }

    double ec = ec1 + fc * (ec0_full - ec1);
    double dec_drs = dec1_drs + fc * (dec0_full_drs - dec1_drs);
    double dec_dt2 = (1.0 - fc) * dH1_dt2;
    double dec_dp = fc * dec0_full_dp;
    double dec_dalpha = dfc_dalpha * (ec0_full - ec1);

    double ec_density = rho * ec;
    double vc_dn = ec + rho * (
        dec_drs * drs_dn + dec_dt2 * dt2_dn
        + dec_dp * dp_dn + dec_dalpha * dalpha_dn);
    double vc_dsig = rho * (
        dec_dt2 * dt2_dsig + dec_dp * dp_dsig + dec_dalpha * dalpha_dsig);
    double vc_dtau = rho * dec_dalpha * dalpha_dtau;

    // Combine exchange + correlation
    e_g[i] = ex_density + ec_density;
    dedn_g[i] += vx_dn + vc_dn;
    dedsigma_g[i] = vx_dsig + vc_dsig;
    dedtau_g[i] = vx_dtau + vc_dtau;
}
"""


def _scan_nspins1_reference(n_arr: np.ndarray,
                            sigma_arr: np.ndarray,
                            tau_arr: np.ndarray):
    """Exact NumPy mirror of gpaw_xc_scan_nspins1_f64 for CPU verification."""
    n = np.asarray(n_arr, dtype=np.float64)
    sig_in = np.asarray(sigma_arr, dtype=np.float64)
    tau_in = np.asarray(tau_arr, dtype=np.float64)

    rho = np.maximum(n, 1.0e-10)
    sig = np.maximum(sig_in, 0.0)
    tau = np.maximum(tau_in, 1.0e-20)

    # Exchange
    k1 = 0.065
    a1_x = 4.9479
    b3_x = 0.5
    b2_x = math.sqrt(5913.0 / 405000.0)
    b1_x = (511.0 / 13500.0) / (2.0 * b2_x)
    mu_ak = 10.0 / 81.0
    c1_x = 0.667
    c2_x = 0.8
    d_x = 1.24

    ckf = (3.0 * math.pi * math.pi) ** (1.0 / 3.0)
    ax = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0)
    ctau_unif = 0.3 * (3.0 * math.pi * math.pi) ** (2.0 / 3.0)

    rho13 = np.power(rho, 1.0 / 3.0)
    rho43 = rho * rho13
    rho83 = rho43 * rho43
    tau_unif = ctau_unif * rho43 * rho13

    den_p = 4.0 * ckf * ckf * rho83
    p = sig / den_p
    dp_dn = -(8.0 / 3.0) * p / rho
    dp_dsig = 1.0 / den_p

    tauw = sig / (8.0 * rho)
    dtauw_dn = -tauw / rho
    dtauw_dsig = 1.0 / (8.0 * rho)

    alpha = (tau - tauw) / tau_unif
    dalpha_dn = (-dtauw_dn - (5.0 / 3.0) * (tau - tauw) / rho) / tau_unif
    dalpha_dsig = -dtauw_dsig / tau_unif
    dalpha_dtau = 1.0 / tau_unif

    b4 = mu_ak * mu_ak / k1 - 1606.0 / 18225.0 - b1_x * b1_x
    oma = 1.0 - alpha
    e_b3 = np.exp(-b3_x * oma * oma)
    x_var = (
        mu_ak * p
        + b4 * p * p * np.exp(-abs(b4) * p / mu_ak)
        + (b1_x * p + b2_x * oma * e_b3) ** 2)
    dx_dp = (
        mu_ak
        + b4 * p * (2.0 - abs(b4) * p / mu_ak) * np.exp(-abs(b4) * p / mu_ak)
        + 2.0 * b1_x * (b1_x * p + b2_x * oma * e_b3))
    dx_dalpha = (
        2.0 * (b1_x * p + b2_x * oma * e_b3)
        * (b2_x * (-1.0 + 2.0 * b3_x * oma * oma) * e_b3))

    h1x_den = k1 + x_var
    h1x = 1.0 + k1 - k1 * k1 / h1x_den
    dh1x_dx = (k1 * k1) / (h1x_den * h1x_den)

    gx = np.ones_like(p)
    dgx_dp = np.zeros_like(p)
    p_pos = p > 1.0e-30
    if np.any(p_pos):
        pp = p[p_pos]
        arg = a1_x / np.power(pp, 0.25)
        e_gx = np.where(arg > 700.0, 0.0, np.exp(-np.minimum(arg, 700.0)))
        gx[p_pos] = np.where(
            arg > 700.0, 1.0, -np.expm1(-np.minimum(arg, 700.0)))
        dgx_dp[p_pos] = -0.25 * (arg / pp) * e_gx

    fx = np.zeros_like(alpha)
    dfx_da = np.zeros_like(alpha)
    a_lt = alpha < 1.0
    a_gt = alpha > 1.0
    if np.any(a_lt):
        a1m = 1.0 - alpha[a_lt]
        efx = np.exp(-c1_x * alpha[a_lt] / a1m)
        fx[a_lt] = efx
        dfx_da[a_lt] = -(c1_x / (a1m * a1m)) * efx
    if np.any(a_gt):
        am1 = alpha[a_gt] - 1.0
        efx = np.exp(-c2_x / am1)
        fx[a_gt] = -d_x * efx
        dfx_da[a_gt] = -d_x * (c2_x / (am1 * am1)) * efx

    h0x = 1.174
    Fx = (h1x + fx * (h0x - h1x)) * gx
    dFx_dp = (
        dh1x_dx * dx_dp * (1.0 - fx) * gx
        + (h1x + fx * (h0x - h1x)) * dgx_dp)
    dFx_da = (dh1x_dx * dx_dalpha * (1.0 - fx) + dfx_da * (h0x - h1x)) * gx

    ex_unif = ax * rho13
    ex_dens = rho * ex_unif * Fx
    vx_dn = (4.0 / 3.0) * ex_unif * Fx + rho * ex_unif * (
        dFx_dp * dp_dn + dFx_da * dalpha_dn)
    vx_dsig = rho * ex_unif * (dFx_dp * dp_dsig + dFx_da * dalpha_dsig)
    vx_dtau = rho * ex_unif * dFx_da * dalpha_dtau

    # Correlation
    rs_fac = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
    rs = rs_fac / rho13
    drs_dn = -(1.0 / 3.0) * rs / rho
    rsh = np.sqrt(rs)

    A0, alpha1_0 = 0.0310907, 0.21370
    b1_0, b2_0, b3_0, b4_0 = 7.5957, 3.5876, 1.6382, 0.49294
    Q0 = -2.0 * A0 * (1.0 + alpha1_0 * rs)
    dQ0 = -2.0 * A0 * alpha1_0
    Q1 = 2.0 * A0 * rsh * (b1_0 + rsh * (b2_0 + rsh * (b3_0 + b4_0 * rsh)))
    dQ1 = 2.0 * A0 * (
        0.5 * b1_0 / rsh + b2_0 + 1.5 * b3_0 * rsh + 2.0 * b4_0 * rs)
    Q2 = np.log(1.0 + 1.0 / Q1)
    dQ2 = -dQ1 / (Q1 * (Q1 + 1.0))
    ec0_lda = Q0 * Q2
    dec0_drs = dQ0 * Q2 + Q0 * dQ2

    den_t2 = (16.0 / math.pi) * ckf * rho * rho43
    t2 = sig / den_t2
    dt2_dn = -(7.0 / 3.0) * t2 / rho
    dt2_dsig = 1.0 / den_t2

    beta0 = 0.06672455060314922
    beta1 = 0.1
    beta2 = 0.1778
    bden = 1.0 + beta2 * rs
    beta_c = beta0 * (1.0 + beta1 * rs) / bden
    dbeta_drs = beta0 * (beta1 - beta2) / (bden * bden)

    gamma1 = (1.0 - math.log(2.0)) / (math.pi * math.pi)
    exp_ec1 = np.exp(-ec0_lda / gamma1)
    w1 = exp_ec1 - 1.0
    dw1_drs = -(dec0_drs / gamma1) * exp_ec1

    chi_inf = 0.12802585262625815
    g_base = 1.0 + 4.0 * chi_inf * p
    g_c = np.power(g_base, -0.25)
    dgc_dp = -chi_inf * np.power(g_base, -1.25)

    A_t = beta_c / (gamma1 * w1)
    dAt_drs = (
        dbeta_drs / (gamma1 * w1)
        - beta_c * dw1_drs / (gamma1 * w1 * w1))
    A_t2 = A_t * t2
    gc1 = np.power(1.0 + 4.0 * A_t2, -0.25)
    dgc1_dAt2 = -np.power(1.0 + 4.0 * A_t2, -1.25)
    arg_H1 = 1.0 + w1 * (1.0 - gc1)
    H1 = gamma1 * np.log(arg_H1)
    dH1_dw1 = gamma1 * (1.0 - gc1) / arg_H1
    dH1_dgc1 = -gamma1 * w1 / arg_H1
    dH1_drs = dH1_dw1 * dw1_drs + dH1_dgc1 * dgc1_dAt2 * t2 * dAt_drs
    dH1_dt2 = dH1_dgc1 * dgc1_dAt2 * A_t

    ec1 = ec0_lda + H1
    dec1_drs = dec0_drs + dH1_drs

    b1c, b2c, b3c = 0.0285764, 0.0889, 0.125541
    ec0_denom = 1.0 + b2c * rsh + b3c * rs
    ec0 = -b1c / ec0_denom
    dec0_0_drs = b1c * (0.5 * b2c / rsh + b3c) / (ec0_denom * ec0_denom)
    w0 = np.exp(-ec0 / b1c) - 1.0
    dw0_drs = -(dec0_0_drs / b1c) * (w0 + 1.0)
    arg_H0 = 1.0 + w0 * (1.0 - g_c)
    H0 = b1c * np.log(arg_H0)
    dH0_drs = (b1c * (1.0 - g_c) / arg_H0) * dw0_drs
    dH0_dp = (-b1c * w0 / arg_H0) * dgc_dp

    ec0_full = ec0 + H0
    dec0_full_drs = dec0_0_drs + dH0_drs
    dec0_full_dp = dH0_dp

    c1_c, c2_c, d_c = 0.64, 1.5, 0.7
    fc = np.zeros_like(alpha)
    dfc_da = np.zeros_like(alpha)
    if np.any(a_lt):
        a1m = 1.0 - alpha[a_lt]
        efc = np.exp(-c1_c * alpha[a_lt] / a1m)
        fc[a_lt] = efc
        dfc_da[a_lt] = -(c1_c / (a1m * a1m)) * efc
    if np.any(a_gt):
        am1 = alpha[a_gt] - 1.0
        efc = np.exp(-c2_c / am1)
        fc[a_gt] = -d_c * efc
        dfc_da[a_gt] = -d_c * (c2_c / (am1 * am1)) * efc

    ec = ec1 + fc * (ec0_full - ec1)
    dec_drs = dec1_drs + fc * (dec0_full_drs - dec1_drs)
    dec_dt2 = (1.0 - fc) * dH1_dt2
    dec_dp = fc * dec0_full_dp
    dec_da = dfc_da * (ec0_full - ec1)

    ec_dens = rho * ec
    vc_dn = ec + rho * (
        dec_drs * drs_dn + dec_dt2 * dt2_dn
        + dec_dp * dp_dn + dec_da * dalpha_dn)
    vc_dsig = rho * (
        dec_dt2 * dt2_dsig + dec_dp * dp_dsig + dec_da * dalpha_dsig)
    vc_dtau = rho * dec_da * dalpha_dtau

    e_out = ex_dens + ec_dens
    vr_out = vx_dn + vc_dn
    vs_out = vx_dsig + vc_dsig
    vt_out = vx_dtau + vc_dtau
    return e_out, vr_out, vs_out, vt_out


def _get_gpu_scan_kernel(xp):
    key = id(xp)
    kern = _GPU_SCAN_KERNELS.get(key)
    if kern is None:
        kern = xp.RawKernel(_SCAN_NSPINS1_CUDA_SRC, 'gpaw_xc_scan_nspins1_f64')
        _GPU_SCAN_KERNELS[key] = kern
    return kern


def evaluate_scan_nspins1_gpu(e_r,
                              n_sr,
                              dedn_sr,
                              sigma_xr,
                              dedsigma_xr,
                              tau_sr,
                              dedtau_sr,
                              xp) -> bool:
    """Launch exact GPU SCAN RawKernel for spin-unpolarized float64 arrays.

    Returns True if evaluated on GPU, False if array layout/dtype is
    unsupported (caller falls back to LibXC).
    """
    if not hasattr(xp, 'RawKernel'):
        return False
    arrays = (e_r, n_sr, dedn_sr, sigma_xr, dedsigma_xr, tau_sr, dedtau_sr)
    if any(arr.dtype != np.float64 or not arr.flags.c_contiguous
           for arr in arrays):
        return False
    ng = int(e_r.size)
    expected_s_shape = (1, *e_r.shape)
    if (n_sr.shape != expected_s_shape or dedn_sr.shape != expected_s_shape
            or sigma_xr.shape != expected_s_shape
            or dedsigma_xr.shape != expected_s_shape
            or tau_sr.shape != expected_s_shape
            or dedtau_sr.shape != expected_s_shape):
        return False
    if ng == 0:
        return True
    kernel = _get_gpu_scan_kernel(xp)
    threads = 256
    blocks = (ng + threads - 1) // threads
    kernel(
        (blocks,), (threads,),
        (n_sr.ravel(), dedn_sr.ravel(), e_r.ravel(),
         sigma_xr.ravel(), dedsigma_xr.ravel(),
         tau_sr.ravel(), dedtau_sr.ravel(), np.int64(ng)))
    return True


_PAW_GGA_CUDA_SRC = r"""
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
__device__ __forceinline__ double gpaw_atomic_add_f64(double* addr, double val)
{
    unsigned long long int* addr_as_ull = (unsigned long long int*)addr;
    unsigned long long int old = *addr_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(
            addr_as_ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#else
__device__ __forceinline__ double gpaw_atomic_add_f64(double* addr, double val)
{
    return atomicAdd(addr, val);
}
#endif

extern "C" __global__ void gpaw_paw_add_core_radial_deriv_f64(
        const double* __restrict__ saLg_sALG,
        const double* __restrict__ core_sg,
        const double* __restrict__ dr_g,
        double* __restrict__ saLg_LsAG,
        double* __restrict__ deriv_LsAG,
        int nspins, int natoms, int nL, int nG)
{
    long long row = (long long)blockIdx.x;
    long long nSA = (long long)nspins * natoms;
    long long nrows = nSA * nL;
    if (row >= nrows || nG < 2)
        return;

    long long l = row / nSA;
    long long sa = row - l * nSA;
    long long s = sa / natoms;
    const double* v_in = saLg_sALG + (sa * nL + l) * nG;
    double* v_out = saLg_LsAG + row * nG;
    double* d = deriv_LsAG + row * nG;

    if (l == 0 && core_sg != nullptr) {
        const double* c = core_sg + (long long)s * nG;
        for (int g = threadIdx.x; g < nG; g += blockDim.x) {
            v_out[g] = v_in[g] + c[g];
        }
    } else {
        for (int g = threadIdx.x; g < nG; g += blockDim.x) {
            v_out[g] = v_in[g];
        }
    }
    __syncthreads();

    for (int g = threadIdx.x; g < nG; g += blockDim.x) {
        if (g == 0) {
            d[0] = (v_out[1] - v_out[0]) / dr_g[0];
        } else if (g == nG - 1) {
            d[g] = (v_out[g] - v_out[g - 1]) / dr_g[g];
        } else {
            d[g] = 0.5 * (v_out[g + 1] - v_out[g - 1]) / dr_g[g];
        }
    }
}

extern "C" __global__ void gpaw_paw_gga_forward_sigma_f64(
        const double* __restrict__ dt,
        const double* __restrict__ rad,
        const double* __restrict__ ir2,
        double* __restrict__ dens,
        double* __restrict__ sig,
        double* __restrict__ tau,
        const double* __restrict__ tauc,
        int nspins, int natoms, int nN, int nC, int nG, int has_tau)
{
    long long nAN = (long long)natoms * nN;
    long long spin_ang = nAN * nG;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= spin_ang)
        return;

    int g = (int)(tid % nG);
    long long an = tid / nG;
    int a = (int)(an / nN);
    int n = (int)(an - (long long)a * nN);
    long long nSAG = (long long)nspins * natoms * nG;
    long long nAG = (long long)natoms * nG;
    long long s0_g = (long long)a * nG + g;
    long long t_row0 = nN + (long long)n * nC;
    double ir2v = ir2[g];

    if (nspins == 1) {
        dens[tid] = dt[(long long)n * nSAG + s0_g];
        double tt = 0.0;
        for (int v = 0; v < nC; ++v) {
            double tv = dt[(t_row0 + v) * nSAG + s0_g];
            tt += tv * tv;
        }
        double rv = rad[(long long)n * nSAG + s0_g];
        sig[tid] = rv * rv + tt * ir2v;
        if (has_tau) {
            tau[tid] += tauc[g];
        }
    } else {
        long long s1_g = nAG + s0_g;
        dens[tid] = dt[(long long)n * nSAG + s0_g];
        dens[spin_ang + tid] = dt[(long long)n * nSAG + s1_g];
        double ta2 = 0.0, tab = 0.0, tb2 = 0.0;
        for (int v = 0; v < nC; ++v) {
            long long base = (t_row0 + v) * nSAG;
            double av = dt[base + s0_g];
            double bv = dt[base + s1_g];
            ta2 += av * av;
            tab += av * bv;
            tb2 += bv * bv;
        }
        double rav = rad[(long long)n * nSAG + s0_g];
        double rbv = rad[(long long)n * nSAG + s1_g];
        sig[tid] = rav * rav + ta2 * ir2v;
        sig[spin_ang + tid] = rav * rbv + tab * ir2v;
        sig[2 * spin_ang + tid] = rbv * rbv + tb2 * ir2v;
        if (has_tau) {
            double tc = tauc[g];
            tau[tid] += tc;
            tau[spin_ang + tid] += tc;
        }
    }
}

extern "C" __global__ void gpaw_paw_gga_backward_prep_f64(
        const double* __restrict__ enr,
        const double* __restrict__ pot,
        const double* __restrict__ dsig,
        const double* __restrict__ quad,
        const double* __restrict__ ir2,
        const double* __restrict__ rad,
        const double* __restrict__ dt,
        double* __restrict__ ddt,
        double* __restrict__ drad,
        double* __restrict__ ena,
        const double* __restrict__ dtau_in,
        double* __restrict__ dtau_out,
        int nspins, int natoms, int nN, int nC, int nG, int has_tau,
        int atom_offset)
{
    __shared__ double sdata[256];
    long long a = (long long)atom_offset + blockIdx.y;
    if (a >= natoms)
        return;

    long long nNG = (long long)nN * nG;
    long long tid_in_atom = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double esum = 0.0;

    if (tid_in_atom < nNG) {
        int n = (int)(tid_in_atom / nG);
        int g = (int)(tid_in_atom - (long long)n * nG);
        double q = quad[tid_in_atom];
        long long ang_off = (long long)a * nNG + tid_in_atom;
        esum = enr[ang_off] * q;

        long long spin_ang = (long long)natoms * nNG;
        long long nSAG = (long long)nspins * natoms * nG;
        long long nAG = (long long)natoms * nG;
        long long s0_g = (long long)a * nG + g;
        long long t_row0 = nN + (long long)n * nC;
        double ir2v = ir2[g];

        if (nspins == 1) {
            ddt[(long long)n * nSAG + s0_g] = pot[ang_off] * q;
            double ds2 = 2.0 * dsig[ang_off] * q;
            double ds2_r2 = ds2 * ir2v;
            long long nsag_idx = (long long)n * nSAG + s0_g;
            drad[nsag_idx] = ds2 * rad[nsag_idx];
            for (int v = 0; v < nC; ++v) {
                long long idx = (t_row0 + v) * nSAG + s0_g;
                ddt[idx] = ds2_r2 * dt[idx];
            }
            if (has_tau) {
                dtau_out[ang_off] = dtau_in[ang_off] * q;
            }
        } else {
            long long s1_g = nAG + s0_g;
            ddt[(long long)n * nSAG + s0_g] = pot[ang_off] * q;
            ddt[(long long)n * nSAG + s1_g] = pot[spin_ang + ang_off] * q;
            double daa = dsig[ang_off] * q;
            double dab = dsig[spin_ang + ang_off] * q;
            double dbb = dsig[2 * spin_ang + ang_off] * q;
            double rav = rad[(long long)n * nSAG + s0_g];
            double rbv = rad[(long long)n * nSAG + s1_g];
            drad[(long long)n * nSAG + s0_g] = 2.0 * daa * rav + dab * rbv;
            drad[(long long)n * nSAG + s1_g] = 2.0 * dbb * rbv + dab * rav;
            double daa2 = 2.0 * daa * ir2v;
            double dab_r = dab * ir2v;
            double dbb2 = 2.0 * dbb * ir2v;
            for (int v = 0; v < nC; ++v) {
                long long base = (t_row0 + v) * nSAG;
                double tav = dt[base + s0_g];
                double tbv = dt[base + s1_g];
                ddt[base + s0_g] = daa2 * tav + dab_r * tbv;
                ddt[base + s1_g] = dbb2 * tbv + dab_r * tav;
            }
            if (has_tau) {
                dtau_out[ang_off] = dtau_in[ang_off] * q;
                dtau_out[spin_ang + ang_off] = dtau_in[spin_ang + ang_off] * q;
            }
        }
    }

    sdata[threadIdx.x] = esum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        gpaw_atomic_add_f64(ena + a, sdata[0]);
    }
}

extern "C" __global__ void gpaw_paw_radial_deriv_backward_f64(
        const double* __restrict__ dderiv_LsAG,
        const double* __restrict__ dsaLg_LsAG,
        const double* __restrict__ dr_g,
        double* __restrict__ dsaLg_sALG,
        int nspins, int natoms, int nL, int nG)
{
    long long nSA = (long long)nspins * natoms;
    long long total = nSA * nL * nG;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total || nG < 2)
        return;

    int g = (int)(tid % nG);
    long long row = tid / nG;
    long long l = row / nSA;
    long long sa = row - l * nSA;
    const double* d = dderiv_LsAG + row * nG;
    double acc = 0.0;

    if (nG == 2) {
        double t = d[0] / dr_g[0] + d[1] / dr_g[1];
        acc = (g == 0) ? -t : t;
    } else if (nG == 3) {
        if (g == 0) {
            acc = -d[0] / dr_g[0] - 0.5 * d[1] / dr_g[1];
        } else if (g == 1) {
            acc = d[0] / dr_g[0] - d[2] / dr_g[2];
        } else {
            acc = 0.5 * d[1] / dr_g[1] + d[2] / dr_g[2];
        }
    } else {
        if (g == 0) {
            acc = -d[0] / dr_g[0] - 0.5 * d[1] / dr_g[1];
        } else if (g == 1) {
            acc = d[0] / dr_g[0] - 0.5 * d[2] / dr_g[2];
        } else if (g == nG - 2) {
            acc = 0.5 * d[nG - 3] / dr_g[nG - 3] - d[nG - 1] / dr_g[nG - 1];
        } else if (g == nG - 1) {
            acc = 0.5 * d[nG - 2] / dr_g[nG - 2] + d[nG - 1] / dr_g[nG - 1];
        } else {
            acc = 0.5 * (d[g - 1] / dr_g[g - 1] - d[g + 1] / dr_g[g + 1]);
        }
    }
    dsaLg_sALG[(sa * nL + l) * nG + g] = dsaLg_LsAG[tid] + acc;
}
"""

_PAW_GGA_GPU_KERNELS: dict[int, tuple[object, object, object, object]] = {}


def _get_paw_gga_gpu_kernels(xp):
    key = id(xp)
    kernels = _PAW_GGA_GPU_KERNELS.get(key)
    if kernels is None:
        if hasattr(xp, 'RawModule'):
            mod = xp.RawModule(code=_PAW_GGA_CUDA_SRC)
            kernels = (
                mod.get_function('gpaw_paw_add_core_radial_deriv_f64'),
                mod.get_function('gpaw_paw_gga_forward_sigma_f64'),
                mod.get_function('gpaw_paw_gga_backward_prep_f64'),
                mod.get_function('gpaw_paw_radial_deriv_backward_f64'),
            )
        else:
            kernels = (
                xp.RawKernel(_PAW_GGA_CUDA_SRC,
                             'gpaw_paw_add_core_radial_deriv_f64'),
                xp.RawKernel(_PAW_GGA_CUDA_SRC,
                             'gpaw_paw_gga_forward_sigma_f64'),
                xp.RawKernel(_PAW_GGA_CUDA_SRC,
                             'gpaw_paw_gga_backward_prep_f64'),
                xp.RawKernel(_PAW_GGA_CUDA_SRC,
                             'gpaw_paw_radial_deriv_backward_f64'),
            )
        _PAW_GGA_GPU_KERNELS[key] = kernels
    return kernels


def _validate_int32_dims(**dims: int) -> None:
    max_i32 = 2_147_483_647
    for name, val in dims.items():
        if val < 0 or val > max_i32:
            raise ValueError(f'{name}={val} exceeds int32 range.')


def paw_gga_add_core_radial_deriv_gpu(saLg_sALG, core_sg, dr_g,
                                      saLg_LsAG, deriv_LsAG, xp):
    """Fused GPU core addition, (L,S,A,G) layout, and radial derivative."""
    nspins, natoms, nL, nG = saLg_sALG.shape
    nrows = nspins * natoms * nL
    if nrows == 0 or nG < 2:
        return
    _validate_int32_dims(nspins=nspins, natoms=natoms, nL=nL, nG=nG)
    k_deriv, _, _, _ = _get_paw_gga_gpu_kernels(xp)
    threads = 256
    k_deriv(
        (nrows,), (threads,),
        (saLg_sALG.ravel(), core_sg.ravel(), dr_g.ravel(),
         saLg_LsAG.ravel(), deriv_LsAG.ravel(),
         np.int32(nspins), np.int32(natoms), np.int32(nL), np.int32(nG)))


def paw_gga_forward_sigma_gpu(dt_NVsAG, rad_NsAG, inv_r2_g,
                              density_sx, sigma_xr, nangular: int,
                              ncart: int, xp, tau_sang=None, tauc0_g=None):
    """Fused GPU density extraction, sigma assembly, and optional tau_c add."""
    _, nspins, natoms, nG = rad_NsAG.shape
    total = natoms * nangular * nG
    if total == 0:
        return
    _validate_int32_dims(
        nspins=nspins, natoms=natoms, nangular=nangular, ncart=ncart, nG=nG)
    _, k_fwd, _, _ = _get_paw_gga_gpu_kernels(xp)
    threads = 256
    blocks = (total + threads - 1) // threads
    has_tau = 1 if (tau_sang is not None and tauc0_g is not None) else 0
    tau_ptr = tau_sang.ravel() if has_tau else density_sx.ravel()
    tauc_ptr = tauc0_g.ravel() if has_tau else inv_r2_g.ravel()
    k_fwd(
        (blocks,), (threads,),
        (dt_NVsAG.ravel(), rad_NsAG.ravel(), inv_r2_g.ravel(),
         density_sx.ravel(), sigma_xr.ravel(), tau_ptr, tauc_ptr,
         np.int32(nspins), np.int32(natoms), np.int32(nangular),
         np.int32(ncart), np.int32(nG), np.int32(has_tau)))


def paw_gga_backward_prep_gpu(energy_r, potential_sx, sigma_deriv_xr,
                              quadrature_ng, inv_r2_g, rad_NsAG,
                              dt_NVsAG, d_dt_NVsAG,
                              d_rad_NsAG, energy_a, nangular: int,
                              ncart: int, xp, tau_deriv_sx=None,
                              d_tau_sang=None):
    """Fused GPU energy quadrature reduction and backward GGA derivatives."""
    _, nspins, natoms, nG = rad_NsAG.shape
    energy_a.fill(0.0)
    if natoms == 0 or nangular == 0 or nG == 0:
        return
    _validate_int32_dims(
        nspins=nspins, natoms=natoms, nangular=nangular, ncart=ncart, nG=nG)
    _, _, k_bwd, _ = _get_paw_gga_gpu_kernels(xp)
    threads = 256
    nNG = nangular * nG
    blocks_x = (nNG + threads - 1) // threads
    has_tau = 1 if (tau_deriv_sx is not None and d_tau_sang is not None) else 0
    dtau_in_ptr = tau_deriv_sx.ravel() if has_tau else potential_sx.ravel()
    dtau_out_ptr = d_tau_sang.ravel() if has_tau else d_rad_NsAG.ravel()
    max_grid_y = 65535
    for atom_off in range(0, natoms, max_grid_y):
        batch_atoms = min(max_grid_y, natoms - atom_off)
        k_bwd(
            (blocks_x, batch_atoms), (threads,),
            (energy_r.ravel(), potential_sx.ravel(), sigma_deriv_xr.ravel(),
             quadrature_ng.ravel(), inv_r2_g.ravel(), rad_NsAG.ravel(),
             dt_NVsAG.ravel(), d_dt_NVsAG.ravel(),
             d_rad_NsAG.ravel(), energy_a.ravel(),
             dtau_in_ptr, dtau_out_ptr,
             np.int32(nspins), np.int32(natoms), np.int32(nangular),
             np.int32(ncart), np.int32(nG), np.int32(has_tau),
             np.int32(atom_off)))


def paw_radial_deriv_backward_gpu(d_deriv_LsAG, d_saLg_LsAG, dr_g,
                                  d_saLg_sALG, xp):
    """Fused GPU adjoint of radial FD + transpose back to (S,A,L,G)."""
    nL, nspins, natoms, nG = d_deriv_LsAG.shape
    total = nspins * natoms * nL * nG
    if total == 0 or nG < 2:
        return
    _validate_int32_dims(nspins=nspins, natoms=natoms, nL=nL, nG=nG)
    _, _, _, k_rback = _get_paw_gga_gpu_kernels(xp)
    threads = 256
    blocks = (total + threads - 1) // threads
    k_rback(
        (blocks,), (threads,),
        (d_deriv_LsAG.ravel(), d_saLg_LsAG.ravel(), dr_g.ravel(),
         d_saLg_sALG.ravel(),
         np.int32(nspins), np.int32(natoms), np.int32(nL), np.int32(nG)))


def _get_hyb_gga_spec(xc, nspins: int) -> tuple[int, float, float] | None:
    if int(nspins) not in (1, 2):
        return None
    kernel = getattr(xc, 'kernel', None)
    if not isinstance(kernel, LibXC):
        return None
    if getattr(kernel, 'omega', None) is not None:
        return None
    cargs = getattr(kernel, '_creation_args', None)
    if cargs is None or len(cargs) < 3:
        return None
    return _HYB_GGA_SPECS.get((int(cargs[0]), int(cargs[1]), int(cargs[2])))


def is_gpu_hyb_gga_supported(xc, nspins: int) -> bool:
    """Return True iff *xc* is a supported hybrid semilocal GGA for GPU."""
    return _get_hyb_gga_spec(xc, nspins) is not None


_HYB_GGA_CUDA_SRC = r"""
#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

struct Dual2 {
    double v;
    double dw;
    double ds;
};

__device__ __forceinline__ Dual2 d2_const(double x) {
    Dual2 r = {x, 0.0, 0.0};
    return r;
}
__device__ __forceinline__ Dual2 d2_add(Dual2 a, Dual2 b) {
    Dual2 r = {a.v + b.v, a.dw + b.dw, a.ds + b.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_add_s(Dual2 a, double b) {
    Dual2 r = {a.v + b, a.dw, a.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_sub(Dual2 a, Dual2 b) {
    Dual2 r = {a.v - b.v, a.dw - b.dw, a.ds - b.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_neg(Dual2 a) {
    Dual2 r = {-a.v, -a.dw, -a.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_mul(Dual2 a, Dual2 b) {
    Dual2 r = {
        a.v * b.v,
        a.dw * b.v + a.v * b.dw,
        a.ds * b.v + a.v * b.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_mul_s(Dual2 a, double b) {
    Dual2 r = {a.v * b, a.dw * b, a.ds * b};
    return r;
}
__device__ __forceinline__ Dual2 d2_div(Dual2 a, Dual2 b) {
    double inv = 1.0 / b.v;
    double inv2 = inv * inv;
    Dual2 r = {
        a.v * inv,
        (a.dw * b.v - a.v * b.dw) * inv2,
        (a.ds * b.v - a.v * b.ds) * inv2};
    return r;
}
__device__ __forceinline__ Dual2 d2_sdiv(double a, Dual2 b) {
    double inv = 1.0 / b.v;
    double c = -a * inv * inv;
    Dual2 r = {a * inv, c * b.dw, c * b.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_sqrt(Dual2 a) {
    double sq = sqrt(a.v);
    double c = 0.5 / sq;
    Dual2 r = {sq, c * a.dw, c * a.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_log(Dual2 a) {
    double c = 1.0 / a.v;
    Dual2 r = {log(a.v), c * a.dw, c * a.ds};
    return r;
}
__device__ __forceinline__ Dual2 d2_erfcx(Dual2 a) {
    double val = erfcx(a.v);
    double deriv = 2.0 * a.v * val - 2.0 / sqrt(M_PI);
    Dual2 r = {val, deriv * a.dw, deriv * a.ds};
    return r;
}

__device__ __forceinline__ double e1_scaled_dev(double x) {
    if (x <= 1.5) {
        const double gamma = 0.577215664901532860606512090082402431;
        double term = 1.0;
        double s = 0.0;
        for (int k = 1; k < 25; ++k) {
            term *= -x / (double)k;
            s += term / (double)k;
            if (fabs(term) < 1.0e-17 * (fabs(s) + 1.0))
                break;
        }
        return exp(x) * (-gamma - log(x) - s);
    }
    double b = x + 1.0;
    double c = 1.0e300;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i < 100; ++i) {
        double a = -(double)i * (double)i;
        b += 2.0;
        d = a * d + b;
        if (fabs(d) < 1.0e-300) d = 1.0e-300;
        c = b + a / c;
        if (fabs(c) < 1.0e-300) c = 1.0e-300;
        d = 1.0 / d;
        double delta = d * c;
        h *= delta;
        if (fabs(delta - 1.0) < 1.0e-16)
            break;
    }
    return h;
}

__device__ __forceinline__ Dual2 d2_e1_scaled(Dual2 a) {
    double val = e1_scaled_dev(a.v);
    double deriv = val - 1.0 / a.v;
    Dual2 r = {val, deriv * a.dw, deriv * a.ds};
    return r;
}

__device__ __forceinline__ Dual2 wpbeh_f0_dev(double w_in, double s_raw) {
    const double smax = 8.572844;
    double s_val, ds_dsraw;
    if (s_raw < 1.0) {
        s_val = s_raw;
        ds_dsraw = 1.0;
    } else if (s_raw > 15.0) {
        s_val = smax;
        ds_dsraw = 0.0;
    } else {
        double ex = exp(s_raw - smax);
        s_val = s_raw - log1p(ex);
        ds_dsraw = 1.0 / (1.0 + ex);
    }
    if (s_val < 1.0e-15) {
        s_val = 1.0e-15;
        ds_dsraw = 0.0;
    }
    Dual2 s = {s_val, 0.0, ds_dsraw};
    Dual2 w = {w_in, 1.0, 0.0};

    const double A = 1.0161144;
    const double B = -0.37170836;
    const double C = -0.077215461;
    const double D = 0.57786348;
    const double E = -0.051955731;
    const double Ha1 = 0.00979681;
    const double Ha2 = 0.0410834;
    const double Ha3 = 0.187440;
    const double Ha4 = 0.00120824;
    const double Ha5 = 0.0347188;

    Dual2 s2 = d2_mul(s, s);
    Dual2 s4 = d2_mul(s2, s2);
    Dual2 s5 = d2_mul(s4, s);
    Dual2 s6 = d2_mul(s4, s2);
    Dual2 H_num = d2_add(d2_mul_s(s2, Ha1), d2_mul_s(s4, Ha2));
    Dual2 H_den = d2_add_s(
        d2_add(d2_add(d2_mul_s(s4, Ha3), d2_mul_s(s5, Ha4)),
               d2_mul_s(s6, Ha5)),
        1.0);
    Dual2 H = d2_div(H_num, H_den);
    Dual2 F = d2_add_s(d2_mul_s(H, 6.4753871), 0.47965830);

    const double eb1 = (w_in <= 14.0) ? 1.455915450052607 : 2.0;
    const double c_a = 9.0 / (4.0 * A);
    Dual2 s2H = d2_mul(s2, H);
    Dual2 w2 = d2_mul(w, w);
    Dual2 aux1 = d2_add_s(s2H, D);
    Dual2 aux2 = d2_mul_s(s2H, c_a);
    Dual2 aux3 = d2_add(aux1, w2);
    Dual2 aux4 = d2_add(s2H, d2_mul_s(w2, eb1));
    Dual2 aux5 = d2_mul_s(aux4, c_a);
    Dual2 aux6 = d2_add_s(aux4, D);

    Dual2 aux1_2 = d2_mul(aux1, aux1);
    Dual2 aux1_3 = d2_mul(aux1_2, aux1);
    Dual2 Fs2 = d2_mul(F, s2);

    Dual2 EG;
    if (s_val > 0.08) {
        const double sq_pi = sqrt(M_PI);
        Dual2 aux1_72 = d2_mul(aux1_3, d2_sqrt(aux1));
        Dual2 poly = d2_add_s(
            d2_add(
                d2_add(
                    d2_mul_s(d2_mul(d2_add_s(Fs2, 1.0), aux1), 6.0 * C),
                    d2_mul_s(aux1_2, 4.0 * B)),
                d2_mul_s(aux1_3, 8.0 * A)),
            15.0 * E);
        Dual2 Ga = d2_sub(
            d2_div(d2_mul_s(poly, sq_pi), d2_mul_s(aux1_72, 16.0)),
            d2_mul_s(d2_erfcx(d2_sqrt(aux2)), 0.75 * M_PI * sqrt(A)));
        Dual2 Gb = d2_div(d2_mul_s(s2, 15.0 * sq_pi), d2_mul_s(aux1_72, 16.0));
        EG = d2_neg(d2_div(d2_add_s(Ga, 0.75 * M_PI), Gb));
    } else {
        EG = d2_add_s(
            d2_add(d2_mul_s(s2, -0.07117647788), d2_mul_s(s4, 0.08534541323)),
            -0.02628417880);
    }

    Dual2 s2EG = d2_mul(s2, EG);
    Dual2 CF_s2 = d2_mul_s(Fs2, C);
    Dual2 t2_num = d2_add_s(
        d2_add(
            d2_add(d2_mul_s(aux1_2, B), d2_mul_s(aux1, C)),
            d2_add(d2_mul(aux1, CF_s2), d2_mul_s(s2EG, 2.0))),
        2.0 * E);
    Dual2 t2 = d2_div(t2_num, d2_mul_s(aux1_3, 2.0));

    if (w_in == 0.0) {
        double x = aux5.v;
        double e1_v, comb_v;
        if (x <= 1.5) {
            const double gamma = 0.577215664901532860606512090082402431;
            double term = 1.0;
            double ss = 0.0;
            for (int k = 1; k < 25; ++k) {
                term *= -x / (double)k;
                ss += term / (double)k;
                if (fabs(term) < 1.0e-17 * (fabs(ss) + 1.0))
                    break;
            }
            double ex = exp(x);
            double exm1 = expm1(x);
            comb_v = ex * (-gamma - log(c_a) - ss) - exm1 * log(aux4.v);
            e1_v = ex * (-gamma - log(x) - ss);
        } else {
            e1_v = e1_scaled_dev(x);
            comb_v = e1_v + log(aux4.v);
        }
        Dual2 comb = {comb_v, 0.0, c_a * e1_v * aux4.ds};
        Dual2 t1_tot = d2_mul_s(d2_sub(comb, d2_log(aux6)), 0.5 * A);
        return d2_mul_s(d2_add(t1_tot, t2), -8.0 / 9.0);
    }

    Dual2 aux3_2 = d2_mul(aux3, aux3);
    Dual2 aux3_52 = d2_mul(aux3_2, d2_sqrt(aux3));
    Dual2 t3_num = d2_add_s(
        d2_add(
            d2_add(d2_mul_s(aux3_2, 4.0 * B), d2_mul_s(aux3, 6.0 * C)),
            d2_add(d2_mul_s(d2_mul(aux3, CF_s2), 6.0), d2_mul_s(s2EG, 15.0))),
        15.0 * E);
    Dual2 t3 = d2_neg(d2_div(d2_mul(w, t3_num),
                             d2_mul_s(d2_mul(aux1, aux3_52), 8.0)));

    Dual2 w3 = d2_mul(w2, w);
    Dual2 w5 = d2_mul(w3, w2);
    Dual2 t4_num = d2_add_s(
        d2_add(d2_mul_s(aux3, C),
               d2_add(d2_mul(aux3, CF_s2), d2_mul_s(s2EG, 5.0))),
        5.0 * E);
    Dual2 t4 = d2_neg(d2_div(d2_mul(w3, t4_num),
                             d2_mul_s(d2_mul(aux1_2, aux3_52), 2.0)));
    Dual2 t5 = d2_neg(d2_div(d2_mul(w5, d2_add_s(s2EG, E)),
                             d2_mul(aux1_3, aux3_52)));

    Dual2 t1_tot;
    if (w_in > 14.0) {
        t1_tot = d2_mul_s(
            d2_sub(d2_sub(d2_log(aux6), d2_e1_scaled(aux5)), d2_log(aux4)),
            -0.5 * A);
    } else {
        const double ea1 = -1.128223946706117;
        const double ea2 =  1.452736265762971;
        const double ea3 = -1.243162299390327;
        const double ea4 =  0.971824836115601;
        const double ea5 = -0.568861079687373;
        const double ea6 =  0.246880514820192;
        const double ea7 = -0.065032363850763;
        const double ea8 =  0.008401793031216;
        const double sqA = sqrt(A);
        const double A2 = A * A;
        const double A3 = A2 * A;
        const double sq_pi = sqrt(M_PI);

        Dual2 w4 = d2_mul(w2, w2);
        Dual2 w6 = d2_mul(w4, w2);
        Dual2 w7 = d2_mul(w6, w);
        Dual2 w8 = d2_mul(w4, w4);

        Dual2 np1 = d2_add(
            d2_add(d2_mul_s(w, -1.5 * ea1 * sqA),
                   d2_mul_s(w3, 27.0 * ea3 / (8.0 * sqA))),
            d2_add(d2_mul_s(w5, -243.0 * ea5 / (32.0 * A * sqA)),
                   d2_mul_s(w7, 2187.0 * ea7 / (128.0 * A2 * sqA))));
        Dual2 np2 = d2_add_s(
            d2_add(
                d2_add(d2_mul_s(w2, 9.0 * ea2 / 4.0),
                       d2_mul_s(w4, -81.0 * ea4 / (16.0 * A))),
                d2_add(d2_mul_s(w6, 729.0 * ea6 / (64.0 * A2)),
                       d2_mul_s(w8, -6561.0 * ea8 / (256.0 * A3)))),
            -A);
        Dual2 t1 = d2_mul_s(
            d2_sub(d2_mul_s(d2_mul(np1, d2_erfcx(d2_sqrt(aux5))), M_PI),
                   d2_mul(np2, d2_e1_scaled(aux5))),
            0.5);
        Dual2 t10 = d2_mul_s(d2_log(d2_div(aux4, aux6)), 0.5 * A);

        Dual2 a6_12 = d2_sqrt(aux6);
        Dual2 a6_2 = d2_mul(aux6, aux6);
        Dual2 a6_3 = d2_mul(a6_2, aux6);
        Dual2 a6_4 = d2_mul(a6_2, a6_2);
        Dual2 a6_32 = d2_mul(aux6, a6_12);
        Dual2 a6_52 = d2_mul(a6_2, a6_12);
        Dual2 a6_72 = d2_mul(a6_3, a6_12);

        Dual2 a4_12 = d2_sqrt(aux4);
        Dual2 a4_2 = d2_mul(aux4, aux4);
        Dual2 a4_3 = d2_mul(a4_2, aux4);
        Dual2 a4_32 = d2_mul(aux4, a4_12);
        Dual2 a4_52 = d2_mul(a4_2, a4_12);

        Dual2 f2 = d2_sdiv(0.5 * ea1 * sq_pi * A, a6_12);
        Dual2 f3 = d2_sdiv(0.5 * ea2 * A, aux6);
        Dual2 f4 = d2_mul_s(
            d2_add(d2_sdiv(-9.0 / 8.0, a4_12), d2_sdiv(0.25 * A, a6_32)),
            ea3 * sq_pi);
        Dual2 f5 = d2_mul_s(
            d2_add(d2_sdiv(-144.0, aux4), d2_sdiv(64.0 * A, a6_2)),
            ea4 / 128.0);
        Dual2 f6_num = d2_add(
            d2_mul_s(d2_mul(a6_52, d2_add_s(d2_mul_s(aux4, 9.0), -2.0 * A)),
                     3.0),
            d2_mul_s(a4_32, 4.0 * A2));
        Dual2 f6 = d2_div(
            d2_mul_s(f6_num, ea5 * 3.0 * sq_pi),
            d2_mul_s(d2_mul(a6_52, a4_32), 32.0 * A));
        Dual2 f7 = d2_mul_s(
            d2_add(d2_sdiv(32.0 * A, a6_3),
                   d2_div(d2_add_s(d2_mul_s(s2H, 81.0 / A), -36.0), a4_2)),
            ea6 / 32.0);
        Dual2 f8_inner = d2_add_s(
            d2_add(d2_mul_s(a4_2, 27.0), d2_mul_s(aux4, -6.0 * A)),
            4.0 * A2);
        Dual2 f8_num = d2_add(
            d2_mul_s(a4_52, -40.0 * A3),
            d2_mul_s(d2_mul(a6_72, f8_inner), 9.0));
        Dual2 f8 = d2_div(
            d2_mul_s(f8_num, -3.0 * ea7 * sq_pi),
            d2_mul_s(d2_mul(a6_72, a4_52), 128.0 * A2));
        Dual2 f9_inner = d2_add_s(
            d2_add(d2_mul_s(a4_2, -729.0), d2_mul_s(aux4, 324.0 * A)),
            -288.0 * A2);
        Dual2 f9_num = d2_add(
            d2_mul_s(d2_mul(a6_4, aux4), 324.0 * ea6 * eb1 * A),
            d2_mul_s(d2_add(d2_mul_s(a4_3, 384.0 * A3),
                            d2_mul(a6_4, f9_inner)),
                     ea8));
        Dual2 f9 = d2_div(f9_num, d2_mul_s(d2_mul(a6_4, a4_3), 128.0 * A2));

        Dual2 t2t9 = d2_add(
            d2_add(d2_add(d2_mul(f2, w), d2_mul(f3, w2)),
                   d2_add(d2_mul(f4, w3), d2_mul(f5, w4))),
            d2_add(d2_add(d2_mul(f6, w5), d2_mul(f7, w6)),
                   d2_add(d2_mul(f8, w7), d2_mul(f9, w8))));
        t1_tot = d2_add(d2_add(t1, t2t9), t10);
    }

    Dual2 tot = d2_add(d2_add(d2_add(t1_tot, t2), d2_add(t3, t4)), t5);
    return d2_mul_s(tot, -8.0 / 9.0);
}

__device__ __forceinline__ double wpbeh_spin_ex_dev(
        double n_s, double sig_s, double omega,
        double* dedn, double* dedsig) {
    if (n_s <= 1.0e-15) {
        *dedn = 0.0;
        *dedsig = 0.0;
        return 0.0;
    }
    double kf = cbrt(3.0 * M_PI * M_PI * (2.0 * n_s));
    double w = omega / kf;
    double dw_dns = -(1.0 / 3.0) * w / n_s;
    double sq_sig = (sig_s > 0.0) ? sqrt(sig_s) : 0.0;
    double den_s = 2.0 * kf * n_s;
    double s = sq_sig / den_s;
    double s_eval = (s < 1.0e-10) ? 1.0e-10 : s;
    double ds_dns = -(4.0 / 3.0) * s / n_s;
    Dual2 F = wpbeh_f0_dev(w, s_eval);
    double cx = -0.75 * cbrt(6.0 / M_PI);
    double n13 = cbrt(n_s);
    double ex0 = cx * n_s * n13;
    *dedn = ((4.0 / 3.0) * cx * n13 * F.v
             + ex0 * (F.dw * dw_dns + F.ds * ds_dns));
    *dedsig = ex0 * (F.ds / s_eval) / (2.0 * den_s * den_s);
    return ex0 * F.v;
}

__device__ __forceinline__ double pbe_x_spin_dev(
        double n_s, double sig_s, double* dedn, double* dedsig) {
    if (n_s <= 1.0e-15) {
        *dedn = 0.0;
        *dedsig = 0.0;
        return 0.0;
    }
    double kf = cbrt(3.0 * M_PI * M_PI * (2.0 * n_s));
    double den = 4.0 * kf * kf * n_s * n_s;
    double s2 = (sig_s > 0.0) ? (sig_s / den) : 0.0;
    const double MU = 0.06672455060314922 * (M_PI * M_PI) / 3.0;
    const double KAPPA = 0.8040;
    double x = 1.0 + MU * s2 / KAPPA;
    double Fx = 1.0 + KAPPA - KAPPA / x;
    double dFx_ds2 = MU / (x * x);
    double ds2_dn = -(8.0 / 3.0) * s2 / n_s;
    double ds2_dsig = 1.0 / den;
    double cx = -0.75 * cbrt(6.0 / M_PI);
    double n13 = cbrt(n_s);
    double ex0 = cx * n_s * n13;
    *dedn = (4.0 / 3.0) * cx * n13 * Fx + ex0 * dFx_ds2 * ds2_dn;
    *dedsig = ex0 * dFx_ds2 * ds2_dsig;
    return ex0 * Fx;
}

__device__ __forceinline__ double pw92_G_dev(
        double rs, double A, double alpha1,
        double beta1, double beta2, double beta3, double beta4,
        double* d_drs) {
    double rsh = sqrt(rs);
    double Q0 = -2.0 * A * (1.0 + alpha1 * rs);
    double dQ0 = -2.0 * A * alpha1;
    double Q1 = 2.0 * A * rsh * (
        beta1 + rsh * (beta2 + rsh * (beta3 + beta4 * rsh)));
    double dQ1 = 2.0 * A * (
        0.5 * beta1 / rsh + beta2 + 1.5 * beta3 * rsh + 2.0 * beta4 * rs);
    double Q2 = log(1.0 + 1.0 / Q1);
    double dQ2 = -dQ1 / (Q1 * (Q1 + 1.0));
    *d_drs = dQ0 * Q2 + Q0 * dQ2;
    return Q0 * Q2;
}

__device__ __forceinline__ void pbe_c_unpol_dev(
        double rho, double sig,
        double* e_out, double* v_out, double* ds_out) {
    double rs = cbrt(3.0 / (4.0 * M_PI * rho));
    double drs_dn = -(1.0 / 3.0) * rs / rho;
    const double GAMMA = (1.0 - log(2.0)) / (M_PI * M_PI);
    const double BETA = 0.06672455060314922;
    double dec_drs;
    double ec_lda = pw92_G_dev(
        rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, &dec_drs);
    double kf = cbrt(3.0 * M_PI * M_PI * rho);
    double den_t2 = (16.0 / M_PI) * kf * rho * rho;
    double t2 = sig / den_t2;
    double dt2_dn = -(7.0 / 3.0) * t2 / rho;
    double dt2_dsig = 1.0 / den_t2;

    double y = -ec_lda / GAMMA;
    double A, dA_dy;
    if (y > 500.0) {
        A = 0.0;
        dA_dy = 0.0;
    } else {
        double ex_m1 = expm1(y);
        double ex = ex_m1 + 1.0;
        A = (fabs(y) > 1.0e-12)
            ? (BETA / (GAMMA * ex_m1))
            : (BETA / (GAMMA * y * (1.0 + 0.5 * y)));
        dA_dy = -(GAMMA / BETA) * A * A * ex;
    }
    double u = A * t2;
    double H, dH_dt2, dH_dA;
    if (u < 1.0e4) {
        double nom = 1.0 + u;
        double denom = nom + u * u;
        double arg = (BETA / GAMMA) * t2 * nom / denom;
        H = GAMMA * log1p(arg);
        double fac = BETA / (denom * (denom + (BETA / GAMMA) * t2 * nom));
        dH_dt2 = fac * (1.0 + 2.0 * u);
        dH_dA = -fac * t2 * t2 * u * (2.0 + u);
    } else {
        double inv_u = 1.0 / u;
        double d_s = 1.0 + inv_u + inv_u * inv_u;
        double n_s = 1.0 + inv_u;
        double arg = (BETA / (GAMMA * A)) * n_s / d_s;
        H = GAMMA * log1p(arg);
        double fac = BETA / (d_s * (d_s + arg * d_s));
        dH_dt2 = fac * (inv_u * inv_u * (inv_u * inv_u + 2.0 * inv_u));
        dH_dA = -fac * (1.0 + 2.0 * inv_u) / (A * A);
    }
    double dH_drs = dH_dA * dA_dy * (-dec_drs / GAMMA);
    double ec = ec_lda + H;
    double dec_dn = (dec_drs + dH_drs) * drs_dn + dH_dt2 * dt2_dn;
    *e_out = rho * ec;
    *v_out = ec + rho * dec_dn;
    *ds_out = rho * dH_dt2 * dt2_dsig;
}

__device__ __forceinline__ void pbe_c_pol_dev(
        double n_up, double n_dn, double sig_tot,
        double* e_out, double* v_up_out, double* v_dn_out, double* ds_out) {
    double rho = n_up + n_dn;
    double rs = cbrt(3.0 / (4.0 * M_PI * rho));
    double drs_dn = -(1.0 / 3.0) * rs / rho;
    const double GAMMA = (1.0 - log(2.0)) / (M_PI * M_PI);
    const double BETA = 0.06672455060314922;
    const double ZTHR = 2.220446049250313e-16;
    const double c_fz = 1.0 / (pow(2.0, 4.0 / 3.0) - 2.0);
    const double f20 = 4.0 / (9.0 * (cbrt(2.0) - 1.0));

    double dec0, dec1, dac;
    double ec0 = pw92_G_dev(
        rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, &dec0);
    double ec1 = pw92_G_dev(
        rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, &dec1);
    double ac = -pw92_G_dev(
        rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, &dac);
    dac = -dac;

    double zp_raw = 2.0 * n_up / rho;
    double zm_raw = 2.0 * n_dn / rho;
    double zeta = (n_up - n_dn) / rho;
    double zp_c = (zp_raw <= ZTHR) ? ZTHR : zp_raw;
    double dzp_dz = (zp_raw <= ZTHR) ? 0.0 : 1.0;
    double zm_c = (zm_raw <= ZTHR) ? ZTHR : zm_raw;
    double dzm_dz = (zm_raw <= ZTHR) ? 0.0 : -1.0;

    double xp = cbrt(zp_c);
    double xm = cbrt(zm_c);
    double f = (zp_c * xp + zm_c * xm - 2.0) * c_fz;
    double df_dz = (4.0 / 3.0) * (xp * dzp_dz + xm * dzm_dz) * c_fz;
    double z2 = zeta * zeta;
    double z3 = z2 * zeta;
    double z4 = z2 * z2;
    double omz4 = zp_raw * zm_raw * (1.0 + z2);
    double ec_lda = ec0 + (ac / f20) * f * omz4 + (ec1 - ec0) * f * z4;
    double dec_drs = dec0 * (1.0 - f * z4) + dec1 * f * z4
        + (dac / f20) * f * omz4;
    double dec_dz = df_dz * (z4 * (ec1 - ec0) + omz4 * (ac / f20))
        + 4.0 * z3 * f * (ec1 - ec0 - ac / f20);
    double phi = 0.5 * (xp * xp + xm * xm);
    double dphi_dz = (1.0 / 3.0) * (dzp_dz / xp + dzm_dz / xm);
    double phi2 = phi * phi;
    double phi3 = phi2 * phi;

    double kf = cbrt(3.0 * M_PI * M_PI * rho);
    double den_t2 = (16.0 / M_PI) * kf * rho * rho * phi2;
    double t2 = sig_tot / den_t2;
    double dt2_dn = -(7.0 / 3.0) * t2 / rho;
    double dt2_dsig = 1.0 / den_t2;
    double dt2_dz = -2.0 * t2 * dphi_dz / phi;

    double y = -ec_lda / (GAMMA * phi3);
    double A, dA_dy;
    if (y > 500.0) {
        A = 0.0;
        dA_dy = 0.0;
    } else {
        double ex_m1 = expm1(y);
        double ex = ex_m1 + 1.0;
        A = (fabs(y) > 1.0e-12)
            ? (BETA / (GAMMA * ex_m1))
            : (BETA / (GAMMA * y * (1.0 + 0.5 * y)));
        dA_dy = -(GAMMA / BETA) * A * A * ex;
    }
    double u = A * t2;
    double H, dH_dt2, dH_dA;
    if (u < 1.0e4) {
        double nom = 1.0 + u;
        double denom = nom + u * u;
        double arg = (BETA / GAMMA) * t2 * nom / denom;
        H = GAMMA * phi3 * log1p(arg);
        double fac = (BETA * phi3
                      / (denom * (denom + (BETA / GAMMA) * t2 * nom)));
        dH_dt2 = fac * (1.0 + 2.0 * u);
        dH_dA = -fac * t2 * t2 * u * (2.0 + u);
    } else {
        double inv_u = 1.0 / u;
        double d_s = 1.0 + inv_u + inv_u * inv_u;
        double n_s = 1.0 + inv_u;
        double arg = (BETA / (GAMMA * A)) * n_s / d_s;
        H = GAMMA * phi3 * log1p(arg);
        double fac = BETA * phi3 / (d_s * (d_s + arg * d_s));
        dH_dt2 = fac * (inv_u * inv_u * (inv_u * inv_u + 2.0 * inv_u));
        dH_dA = -fac * (1.0 + 2.0 * inv_u) / (A * A);
    }
    double dH_drs = dH_dA * dA_dy * (-dec_drs / (GAMMA * phi3));
    double ec = ec_lda + H;
    double dec_dn = (dec_drs + dH_drs) * drs_dn + dH_dt2 * dt2_dn;
    double dy_dz = -(dec_dz - 3.0 * ec_lda * dphi_dz / phi) / (GAMMA * phi3);
    double dH_dz = 3.0 * H * dphi_dz / phi + dH_dt2 * dt2_dz
        + dH_dA * dA_dy * dy_dz;
    double dec_dz_tot = dec_dz + dH_dz;

    *e_out = rho * ec;
    *v_up_out = ec + rho * dec_dn + zm_raw * dec_dz_tot;
    *v_dn_out = ec + rho * dec_dn - zp_raw * dec_dz_tot;
    *ds_out = rho * dH_dt2 * dt2_dsig;
}

extern "C" __global__ void gpaw_xc_hyb_gga_nspins1_f64(
        const double* __restrict__ n_g,
        double* __restrict__ dedn_g,
        double* __restrict__ e_g,
        const double* __restrict__ sigma_g,
        double* __restrict__ dedsigma_g,
        int mode,
        double beta,
        double omega_pbe,
        long long ng)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng)
        return;

    const double NMIN = 1.0e-10;
    double rho = n_g[i];
    if (rho < NMIN)
        rho = NMIN;
    double sig = sigma_g[i];
    if (sig < 0.0)
        sig = 0.0;

    double ex, vx, dsx;
    if (mode == 0) {
        double e0, v0, d0;
        e0 = pbe_x_spin_dev(0.5 * rho, 0.25 * sig, &v0, &d0);
        double fac = 1.0 - beta;
        ex = 2.0 * fac * e0;
        vx = fac * v0;
        dsx = 0.5 * fac * d0;
    } else {
        double e0, v0, d0, e1, v1, d1;
        e0 = wpbeh_spin_ex_dev(0.5 * rho, 0.25 * sig, 0.0, &v0, &d0);
        e1 = wpbeh_spin_ex_dev(0.5 * rho, 0.25 * sig, omega_pbe, &v1, &d1);
        ex = 2.0 * (e0 - beta * e1);
        vx = v0 - beta * v1;
        dsx = 0.5 * (d0 - beta * d1);
    }

    double ec, vc, dsc;
    pbe_c_unpol_dev(rho, sig, &ec, &vc, &dsc);

    e_g[i] = ex + ec;
    dedn_g[i] += vx + vc;
    dedsigma_g[i] = dsx + dsc;
}

extern "C" __global__ void gpaw_xc_hyb_gga_nspins2_f64(
        const double* __restrict__ n_sg,
        double* __restrict__ dedn_sg,
        double* __restrict__ e_g,
        const double* __restrict__ sigma_xg,
        double* __restrict__ dedsigma_xg,
        int mode,
        double beta,
        double omega_pbe,
        long long ng)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng)
        return;

    const double NMIN = 1.0e-10;
    double na = n_sg[i];
    double nb = n_sg[ng + i];
    if (na < NMIN) na = NMIN;
    if (nb < NMIN) nb = NMIN;

    double saa = sigma_xg[i];
    double sab = sigma_xg[ng + i];
    double sbb = sigma_xg[2 * ng + i];
    if (saa < 0.0) saa = 0.0;
    if (sbb < 0.0) sbb = 0.0;
    double stot = saa + 2.0 * sab + sbb;
    if (stot < 0.0) stot = 0.0;

    double exa, vxa, dsxa, exb, vxb, dsxb;
    if (mode == 0) {
        double ea0, va0, da0, eb0, vb0, db0;
        ea0 = pbe_x_spin_dev(na, saa, &va0, &da0);
        eb0 = pbe_x_spin_dev(nb, sbb, &vb0, &db0);
        double fac = 1.0 - beta;
        exa = fac * ea0; vxa = fac * va0; dsxa = fac * da0;
        exb = fac * eb0; vxb = fac * vb0; dsxb = fac * db0;
    } else {
        double ea0, va0, da0, ea1, va1, da1;
        double eb0, vb0, db0, eb1, vb1, db1;
        ea0 = wpbeh_spin_ex_dev(na, saa, 0.0, &va0, &da0);
        ea1 = wpbeh_spin_ex_dev(na, saa, omega_pbe, &va1, &da1);
        eb0 = wpbeh_spin_ex_dev(nb, sbb, 0.0, &vb0, &db0);
        eb1 = wpbeh_spin_ex_dev(nb, sbb, omega_pbe, &vb1, &db1);
        exa = ea0 - beta * ea1;
        vxa = va0 - beta * va1;
        dsxa = da0 - beta * da1;
        exb = eb0 - beta * eb1;
        vxb = vb0 - beta * vb1;
        dsxb = db0 - beta * db1;
    }

    double ec, vca, vcb, dsc;
    pbe_c_pol_dev(na, nb, stot, &ec, &vca, &vcb, &dsc);

    e_g[i] = exa + exb + ec;
    dedn_sg[i] += vxa + vca;
    dedn_sg[ng + i] += vxb + vcb;
    dedsigma_xg[i] = dsxa + dsc;
    dedsigma_xg[ng + i] = 2.0 * dsc;
    dedsigma_xg[2 * ng + i] = dsxb + dsc;
}
"""


def _get_gpu_hyb_gga_kernels(xp):
    key = id(xp)
    kernels = _GPU_HYB_GGA_KERNELS.get(key)
    if kernels is None:
        if hasattr(xp, 'RawModule'):
            mod = xp.RawModule(code=_HYB_GGA_CUDA_SRC)
            kernels = (
                mod.get_function('gpaw_xc_hyb_gga_nspins1_f64'),
                mod.get_function('gpaw_xc_hyb_gga_nspins2_f64'),
            )
        else:
            kernels = (
                xp.RawKernel(_HYB_GGA_CUDA_SRC,
                             'gpaw_xc_hyb_gga_nspins1_f64'),
                xp.RawKernel(_HYB_GGA_CUDA_SRC,
                             'gpaw_xc_hyb_gga_nspins2_f64'),
            )
        _GPU_HYB_GGA_KERNELS[key] = kernels
    return kernels


def evaluate_hyb_gga_gpu(xc,
                         e_r,
                         n_sr,
                         dedn_sr,
                         sigma_xr,
                         dedsigma_xr,
                         xp) -> bool:
    """Launch exact GPU hybrid semilocal GGA kernel (HSE06/HSE03/PBE0).

    Returns True if evaluated on GPU, False if unsupported (caller falls back
    to LibXC).
    """
    if not (hasattr(xp, 'RawModule') or hasattr(xp, 'RawKernel')):
        return False
    nspins = int(n_sr.shape[0])
    spec = _get_hyb_gga_spec(xc, nspins)
    if spec is None:
        return False
    arrays = (e_r, n_sr, dedn_sr, sigma_xr, dedsigma_xr)
    if any(arr.dtype != np.float64 or not arr.flags.c_contiguous
           for arr in arrays):
        return False
    ng = int(e_r.size)
    nsig = 1 if nspins == 1 else 3
    if (n_sr.shape != (nspins, *e_r.shape)
            or dedn_sr.shape != (nspins, *e_r.shape)
            or sigma_xr.shape != (nsig, *e_r.shape)
            or dedsigma_xr.shape != (nsig, *e_r.shape)):
        return False
    if ng == 0:
        return True
    mode, beta, omega_pbe = spec
    k1, k2 = _get_gpu_hyb_gga_kernels(xp)
    kern = k1 if nspins == 1 else k2
    threads = 256
    blocks = (ng + threads - 1) // threads
    kern(
        (blocks,), (threads,),
        (n_sr.ravel(), dedn_sr.ravel(), e_r.ravel(),
         sigma_xr.ravel(), dedsigma_xr.ravel(),
         np.int32(mode), np.float64(beta), np.float64(omega_pbe),
         np.int64(ng)))
    return True


def _hyb_gga_reference(mode: int,
                       beta: float,
                       omega_pbe: float,
                       n_sg: np.ndarray,
                       sigma_xg: np.ndarray):
    """Exact scalar mirror of gpaw_xc_hyb_gga_nspins{1,2}_f64 for CPU tests."""
    n_arr = np.asarray(n_sg, dtype=np.float64)
    sig_arr = np.asarray(sigma_xg, dtype=np.float64)
    nspins = n_arr.shape[0]
    shape = n_arr.shape[1:]
    ng = int(np.prod(shape))
    n_flat = n_arr.reshape((nspins, ng))
    sig_flat = sig_arr.reshape((1 if nspins == 1 else 3, ng))

    e_out = np.zeros(ng, dtype=np.float64)
    v_out = np.zeros((nspins, ng), dtype=np.float64)
    ds_out = np.zeros_like(sig_flat)

    class _D2:
        __slots__ = ('v', 'dw', 'ds')

        def __init__(self, v, dw=0.0, ds=0.0):
            self.v = float(v)
            self.dw = float(dw)
            self.ds = float(ds)

        def __add__(self, o):
            if isinstance(o, _D2):
                return _D2(self.v + o.v, self.dw + o.dw, self.ds + o.ds)
            return _D2(self.v + o, self.dw, self.ds)

        __radd__ = __add__

        def __sub__(self, o):
            if isinstance(o, _D2):
                return _D2(self.v - o.v, self.dw - o.dw, self.ds - o.ds)
            return _D2(self.v - o, self.dw, self.ds)

        def __rsub__(self, o):
            return _D2(o - self.v, -self.dw, -self.ds)

        def __neg__(self):
            return _D2(-self.v, -self.dw, -self.ds)

        def __mul__(self, o):
            if isinstance(o, _D2):
                return _D2(self.v * o.v,
                           self.dw * o.v + self.v * o.dw,
                           self.ds * o.v + self.v * o.ds)
            return _D2(self.v * o, self.dw * o, self.ds * o)

        __rmul__ = __mul__

        def __truediv__(self, o):
            if isinstance(o, _D2):
                inv = 1.0 / o.v
                inv2 = inv * inv
                return _D2(self.v * inv,
                           (self.dw * o.v - self.v * o.dw) * inv2,
                           (self.ds * o.v - self.v * o.ds) * inv2)
            inv = 1.0 / o
            return _D2(self.v * inv, self.dw * inv, self.ds * inv)

        def __rtruediv__(self, o):
            inv = 1.0 / self.v
            c = -o * inv * inv
            return _D2(o * inv, c * self.dw, c * self.ds)

    def _d_sqrt(a):
        r = math.sqrt(a.v)
        c = 0.5 / r
        return _D2(r, c * a.dw, c * a.ds)

    def _d_log(a):
        c = 1.0 / a.v
        return _D2(math.log(a.v), c * a.dw, c * a.ds)

    def _d_erfcx(a):
        x = a.v
        if x < 26.0:
            val = math.exp(x * x) * math.erfc(x)
        else:
            inv2 = 1.0 / (2.0 * x * x)
            val = (1.0 / (math.sqrt(math.pi) * x)) * (
                1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2)))
        deriv = 2.0 * x * val - 2.0 / math.sqrt(math.pi)
        return _D2(val, deriv * a.dw, deriv * a.ds)

    def _e1_scaled(x):
        if x <= 1.5:
            gamma = 0.577215664901532860606512090082402431
            term = 1.0
            ss = 0.0
            for k in range(1, 25):
                term *= -x / k
                ss += term / k
                if abs(term) < 1e-17 * (abs(ss) + 1.0):
                    break
            return math.exp(x) * (-gamma - math.log(x) - ss)
        b = x + 1.0
        c = 1.0e300
        d = 1.0 / b
        h = d
        for ii in range(1, 100):
            a = -float(ii * ii)
            b += 2.0
            d = a * d + b
            if abs(d) < 1e-300:
                d = 1e-300
            c = b + a / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-16:
                break
        return h

    def _d_e1_scaled(a):
        val = _e1_scaled(a.v)
        deriv = val - 1.0 / a.v
        return _D2(val, deriv * a.dw, deriv * a.ds)

    def _wpbeh_f0(w_in, s_raw):
        smax = 8.572844
        if s_raw < 1.0:
            s_val, ds_dsraw = s_raw, 1.0
        elif s_raw > 15.0:
            s_val, ds_dsraw = smax, 0.0
        else:
            ex = math.exp(s_raw - smax)
            s_val = s_raw - math.log1p(ex)
            ds_dsraw = 1.0 / (1.0 + ex)
        if s_val < 1e-15:
            s_val, ds_dsraw = 1e-15, 0.0
        s = _D2(s_val, 0.0, ds_dsraw)
        w = _D2(w_in, 1.0, 0.0)
        A = 1.0161144
        B = -0.37170836
        C = -0.077215461
        D = 0.57786348
        E = -0.051955731
        Ha1, Ha2 = 0.00979681, 0.0410834
        Ha3, Ha4, Ha5 = 0.187440, 0.00120824, 0.0347188
        s2 = s * s
        s4 = s2 * s2
        s5 = s4 * s
        s6 = s4 * s2
        H = (Ha1 * s2 + Ha2 * s4) / (1.0 + Ha3 * s4 + Ha4 * s5 + Ha5 * s6)
        F = 6.4753871 * H + 0.47965830
        eb1 = 1.455915450052607 if w_in <= 14.0 else 2.0
        c_a = 9.0 / (4.0 * A)
        s2H = s2 * H
        aux1 = D + s2H
        aux2 = c_a * s2H
        aux3 = aux1 + w * w
        aux4 = s2H + eb1 * (w * w)
        aux5 = c_a * aux4
        aux6 = D + aux4
        aux1_2 = aux1 * aux1
        aux1_3 = aux1_2 * aux1
        if s_val > 0.08:
            sq_pi = math.sqrt(math.pi)
            aux1_72 = aux1_3 * _d_sqrt(aux1)
            Ga = (
                sq_pi * (15.0 * E + 6.0 * C * (1.0 + F * s2) * aux1
                         + 4.0 * B * aux1_2 + 8.0 * A * aux1_3)
                / (16.0 * aux1_72)
                - (0.75 * math.pi * math.sqrt(A)) * _d_erfcx(_d_sqrt(aux2)))
            Gb = (15.0 * sq_pi * s2) / (16.0 * aux1_72)
            EG = -(0.75 * math.pi + Ga) / Gb
        else:
            EG = -0.02628417880 - 0.07117647788 * s2 + 0.08534541323 * s4
        t2 = (aux1_2 * B + aux1 * C + 2.0 * E
              + aux1 * s2 * C * F + 2.0 * s2 * EG) / (2.0 * aux1_3)
        if w_in == 0.0:
            x = aux5.v
            if x <= 1.5:
                gamma = 0.577215664901532860606512090082402431
                term, ss = 1.0, 0.0
                for k in range(1, 25):
                    term *= -x / k
                    ss += term / k
                    if abs(term) < 1e-17 * (abs(ss) + 1.0):
                        break
                ex = math.exp(x)
                exm1 = math.expm1(x)
                comb_v = ex * (-gamma - math.log(c_a) - ss) - exm1 * math.log(
                    aux4.v)
                e1_v = ex * (-gamma - math.log(x) - ss)
            else:
                e1_v = _e1_scaled(x)
                comb_v = e1_v + math.log(aux4.v)
            comb = _D2(comb_v, 0.0, c_a * e1_v * aux4.ds)
            return -(8.0 / 9.0) * (0.5 * A * (comb - _d_log(aux6)) + t2)
        aux3_2 = aux3 * aux3
        aux3_52 = aux3_2 * _d_sqrt(aux3)
        t3 = -w * (4.0 * aux3_2 * B + 6.0 * aux3 * C + 15.0 * E
                   + 6.0 * aux3 * s2 * C * F + 15.0 * s2 * EG) / (
                       8.0 * aux1 * aux3_52)
        w2 = w * w
        w3 = w2 * w
        w5 = w3 * w2
        t4 = -w3 * (aux3 * C + 5.0 * E + aux3 * s2 * C * F + 5.0 * s2 * EG) / (
            2.0 * aux1_2 * aux3_52)
        t5 = -w5 * (E + s2 * EG) / (aux1_3 * aux3_52)
        if w_in > 14.0:
            t1_tot = -0.5 * A * (-_d_e1_scaled(aux5) + _d_log(aux6)
                                 - _d_log(aux4))
        else:
            ea1, ea2 = -1.128223946706117, 1.452736265762971
            ea3, ea4 = -1.243162299390327, 0.971824836115601
            ea5, ea6 = -0.568861079687373, 0.246880514820192
            ea7, ea8 = -0.065032363850763, 0.008401793031216
            sqA = math.sqrt(A)
            A2 = A * A
            A3 = A2 * A
            sq_pi = math.sqrt(math.pi)
            w4 = w2 * w2
            w6 = w4 * w2
            w7 = w6 * w
            w8 = w4 * w4
            np1 = (-1.5 * ea1 * sqA * w + 27.0 * ea3 * w3 / (8.0 * sqA)
                   - 243.0 * ea5 * w5 / (32.0 * A * sqA)
                   + 2187.0 * ea7 * w7 / (128.0 * A2 * sqA))
            np2 = (-A + 9.0 * ea2 * w2 / 4.0 - 81.0 * ea4 * w4 / (16.0 * A)
                   + 729.0 * ea6 * w6 / (64.0 * A2)
                   - 6561.0 * ea8 * w8 / (256.0 * A3))
            t1 = 0.5 * (np1 * math.pi * _d_erfcx(_d_sqrt(aux5))
                        - np2 * _d_e1_scaled(aux5))
            t10 = 0.5 * A * _d_log(aux4 / aux6)
            a6_12 = _d_sqrt(aux6)
            a6_2 = aux6 * aux6
            a6_3 = a6_2 * aux6
            a6_4 = a6_2 * a6_2
            a6_32 = aux6 * a6_12
            a6_52 = a6_2 * a6_12
            a6_72 = a6_3 * a6_12
            a4_12 = _d_sqrt(aux4)
            a4_2 = aux4 * aux4
            a4_3 = a4_2 * aux4
            a4_32 = aux4 * a4_12
            a4_52 = a4_2 * a4_12
            f2 = 0.5 * ea1 * sq_pi * A / a6_12
            f3 = 0.5 * ea2 * A / aux6
            f4 = ea3 * sq_pi * (-9.0 / (8.0 * a4_12) + 0.25 * A / a6_32)
            f5 = (ea4 / 128.0) * (-144.0 / aux4 + 64.0 * A / a6_2)
            f6 = ea5 * (3.0 * sq_pi * (
                3.0 * a6_52 * (9.0 * aux4 - 2.0 * A) + 4.0 * a4_32 * A2)) / (
                    32.0 * a6_52 * a4_32 * A)
            f7 = ea6 * (32.0 * A / a6_3
                        + (-36.0 + 81.0 * s2H / A) / a4_2) / 32.0
            f8 = ea7 * (-3.0 * sq_pi * (
                -40.0 * a4_52 * A3
                + 9.0 * a6_72 * (27.0 * a4_2 - 6.0 * aux4 * A + 4.0 * A2))) / (
                    128.0 * a6_72 * a4_52 * A2)
            f9 = (324.0 * ea6 * eb1 * a6_4 * aux4 * A
                  + ea8 * (384.0 * a4_3 * A3
                           + a6_4 * (-729.0 * a4_2 + 324.0 * aux4 * A
                                     - 288.0 * A2))) / (
                                         128.0 * a6_4 * a4_3 * A2)
            t2t9 = (f2 * w + f3 * w2 + f4 * w3 + f5 * w4
                    + f6 * w5 + f7 * w6 + f8 * w7 + f9 * w8)
            t1_tot = t1 + t2t9 + t10
        return -(8.0 / 9.0) * (t1_tot + t2 + t3 + t4 + t5)

    def _wpbeh_spin(n_s, sig_s, om):
        if n_s <= 1e-15:
            return 0.0, 0.0, 0.0
        kf = math.cbrt(3.0 * math.pi * math.pi * (2.0 * n_s))
        w = om / kf
        dw_dn = -(1.0 / 3.0) * w / n_s
        sq_s = math.sqrt(sig_s) if sig_s > 0.0 else 0.0
        den_s = 2.0 * kf * n_s
        s = sq_s / den_s
        s_eval = 1.0e-10 if s < 1.0e-10 else s
        ds_dn = -(4.0 / 3.0) * s / n_s
        F = _wpbeh_f0(w, s_eval)
        cx = -0.75 * math.cbrt(6.0 / math.pi)
        n13 = math.cbrt(n_s)
        ex0 = cx * n_s * n13
        return (ex0 * F.v,
                (4.0 / 3.0) * cx * n13 * F.v
                + ex0 * (F.dw * dw_dn + F.ds * ds_dn),
                ex0 * (F.ds / s_eval) / (2.0 * den_s * den_s))

    def _pbe_x_spin(n_s, sig_s):
        if n_s <= 1e-15:
            return 0.0, 0.0, 0.0
        kf = math.cbrt(3.0 * math.pi * math.pi * (2.0 * n_s))
        den = 4.0 * kf * kf * n_s * n_s
        s2 = sig_s / den if sig_s > 0.0 else 0.0
        MU = 0.06672455060314922 * (math.pi * math.pi) / 3.0
        KAPPA = 0.8040
        x = 1.0 + MU * s2 / KAPPA
        Fx = 1.0 + KAPPA - KAPPA / x
        dFx = MU / (x * x)
        cx = -0.75 * math.cbrt(6.0 / math.pi)
        n13 = math.cbrt(n_s)
        ex0 = cx * n_s * n13
        return (ex0 * Fx,
                (4.0 / 3.0) * cx * n13 * Fx
                + ex0 * dFx * (-(8.0 / 3.0) * s2 / n_s),
                ex0 * dFx / den)

    def _pw92_G(rs, A, a1, b1, b2, b3, b4):
        rsh = math.sqrt(rs)
        Q0 = -2.0 * A * (1.0 + a1 * rs)
        dQ0 = -2.0 * A * a1
        Q1 = 2.0 * A * rsh * (b1 + rsh * (b2 + rsh * (b3 + b4 * rsh)))
        dQ1 = 2.0 * A * (
            0.5 * b1 / rsh + b2 + 1.5 * b3 * rsh + 2.0 * b4 * rs)
        Q2 = math.log(1.0 + 1.0 / Q1)
        dQ2 = -dQ1 / (Q1 * (Q1 + 1.0))
        return Q0 * Q2, dQ0 * Q2 + Q0 * dQ2

    GAMMA = (1.0 - math.log(2.0)) / (math.pi * math.pi)
    BETA = 0.06672455060314922
    ZTHR = 2.220446049250313e-16
    c_fz = 1.0 / (2.0 ** (4.0 / 3.0) - 2.0)
    f20 = 4.0 / (9.0 * (math.cbrt(2.0) - 1.0))

    for i in range(ng):
        if nspins == 1:
            rho = max(float(n_flat[0, i]), 1e-10)
            sig = max(float(sig_flat[0, i]), 0.0)
            if mode == 0:
                e0, v0, d0 = _pbe_x_spin(0.5 * rho, 0.25 * sig)
                fac = 1.0 - beta
                ex, vx, dsx = 2.0 * fac * e0, fac * v0, 0.5 * fac * d0
            else:
                e0, v0, d0 = _wpbeh_spin(0.5 * rho, 0.25 * sig, 0.0)
                e1, v1, d1 = _wpbeh_spin(0.5 * rho, 0.25 * sig, omega_pbe)
                ex = 2.0 * (e0 - beta * e1)
                vx = v0 - beta * v1
                dsx = 0.5 * (d0 - beta * d1)
            rs = math.cbrt(3.0 / (4.0 * math.pi * rho))
            drs_dn = -(1.0 / 3.0) * rs / rho
            ec_lda, dec_drs = _pw92_G(
                rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
            kf = math.cbrt(3.0 * math.pi * math.pi * rho)
            den_t2 = (16.0 / math.pi) * kf * rho * rho
            t2 = sig / den_t2
            y = -ec_lda / GAMMA
            if y > 500.0:
                A_c = 0.0
                dA_dy = 0.0
            else:
                ex_m1 = math.expm1(y)
                A_c = (BETA / (GAMMA * ex_m1) if abs(y) > 1e-12
                       else BETA / (GAMMA * y * (1.0 + 0.5 * y)))
                dA_dy = -(GAMMA / BETA) * A_c * A_c * (ex_m1 + 1.0)
            u = A_c * t2
            if u < 1.0e4:
                nom = 1.0 + u
                denom = nom + u * u
                arg = (BETA / GAMMA) * t2 * nom / denom
                H = GAMMA * math.log1p(arg)
                fac = BETA / (denom * (denom + (BETA / GAMMA) * t2 * nom))
                dH_dt2 = fac * (1.0 + 2.0 * u)
                dH_dA = -fac * t2 * t2 * u * (2.0 + u)
            else:
                inv_u = 1.0 / u
                d_s = 1.0 + inv_u + inv_u * inv_u
                n_s = 1.0 + inv_u
                arg = (BETA / (GAMMA * A_c)) * n_s / d_s
                H = GAMMA * math.log1p(arg)
                fac = BETA / (d_s * (d_s + arg * d_s))
                dH_dt2 = fac * (inv_u * inv_u * (inv_u * inv_u + 2.0 * inv_u))
                dH_dA = -fac * (1.0 + 2.0 * inv_u) / (A_c * A_c)
            dH_drs = dH_dA * dA_dy * (-dec_drs / GAMMA)
            ec = ec_lda + H
            dec_dn = (dec_drs + dH_drs) * drs_dn + dH_dt2 * (
                -(7.0 / 3.0) * t2 / rho)
            e_out[i] = ex + rho * ec
            v_out[0, i] = vx + ec + rho * dec_dn
            ds_out[0, i] = dsx + rho * dH_dt2 / den_t2
        else:
            na = max(float(n_flat[0, i]), 1e-10)
            nb = max(float(n_flat[1, i]), 1e-10)
            saa = max(float(sig_flat[0, i]), 0.0)
            sab = float(sig_flat[1, i])
            sbb = max(float(sig_flat[2, i]), 0.0)
            stot = max(saa + 2.0 * sab + sbb, 0.0)
            if mode == 0:
                ea0, va0, da0 = _pbe_x_spin(na, saa)
                eb0, vb0, db0 = _pbe_x_spin(nb, sbb)
                fac = 1.0 - beta
                exa, vxa, dsxa = fac * ea0, fac * va0, fac * da0
                exb, vxb, dsxb = fac * eb0, fac * vb0, fac * db0
            else:
                ea0, va0, da0 = _wpbeh_spin(na, saa, 0.0)
                ea1, va1, da1 = _wpbeh_spin(na, saa, omega_pbe)
                eb0, vb0, db0 = _wpbeh_spin(nb, sbb, 0.0)
                eb1, vb1, db1 = _wpbeh_spin(nb, sbb, omega_pbe)
                exa = ea0 - beta * ea1
                vxa = va0 - beta * va1
                dsxa = da0 - beta * da1
                exb = eb0 - beta * eb1
                vxb = vb0 - beta * vb1
                dsxb = db0 - beta * db1
            rho = na + nb
            rs = math.cbrt(3.0 / (4.0 * math.pi * rho))
            drs_dn = -(1.0 / 3.0) * rs / rho
            ec0, dec0 = _pw92_G(
                rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
            ec1, dec1 = _pw92_G(
                rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
            ac, dac = _pw92_G(
                rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
            ac, dac = -ac, -dac
            zp_raw = 2.0 * na / rho
            zm_raw = 2.0 * nb / rho
            zeta = (na - nb) / rho
            zp_c = ZTHR if zp_raw <= ZTHR else zp_raw
            dzp_dz = 0.0 if zp_raw <= ZTHR else 1.0
            zm_c = ZTHR if zm_raw <= ZTHR else zm_raw
            dzm_dz = 0.0 if zm_raw <= ZTHR else -1.0
            xp = math.cbrt(zp_c)
            xm = math.cbrt(zm_c)
            f = (zp_c * xp + zm_c * xm - 2.0) * c_fz
            df_dz = (4.0 / 3.0) * (xp * dzp_dz + xm * dzm_dz) * c_fz
            z2 = zeta * zeta
            z3 = z2 * zeta
            z4 = z2 * z2
            omz4 = zp_raw * zm_raw * (1.0 + z2)
            ec_lda = ec0 + (ac / f20) * f * omz4 + (ec1 - ec0) * f * z4
            dec_drs = dec0 * (1.0 - f * z4) + dec1 * f * z4 + (
                dac / f20) * f * omz4
            dec_dz = (df_dz * (z4 * (ec1 - ec0) + omz4 * (ac / f20))
                      + 4.0 * z3 * f * (ec1 - ec0 - ac / f20))
            phi = 0.5 * (xp * xp + xm * xm)
            dphi_dz = (1.0 / 3.0) * (dzp_dz / xp + dzm_dz / xm)
            phi2 = phi * phi
            phi3 = phi2 * phi
            kf = math.cbrt(3.0 * math.pi * math.pi * rho)
            den_t2 = (16.0 / math.pi) * kf * rho * rho * phi2
            t2 = stot / den_t2
            y = -ec_lda / (GAMMA * phi3)
            if y > 500.0:
                A_c = 0.0
                dA_dy = 0.0
            else:
                ex_m1 = math.expm1(y)
                A_c = (BETA / (GAMMA * ex_m1) if abs(y) > 1e-12
                       else BETA / (GAMMA * y * (1.0 + 0.5 * y)))
                dA_dy = -(GAMMA / BETA) * A_c * A_c * (ex_m1 + 1.0)
            u = A_c * t2
            if u < 1.0e4:
                nom = 1.0 + u
                denom = nom + u * u
                arg = (BETA / GAMMA) * t2 * nom / denom
                H = GAMMA * phi3 * math.log1p(arg)
                fac = (BETA * phi3
                       / (denom * (denom + (BETA / GAMMA) * t2 * nom)))
                dH_dt2 = fac * (1.0 + 2.0 * u)
                dH_dA = -fac * t2 * t2 * u * (2.0 + u)
            else:
                inv_u = 1.0 / u
                d_s = 1.0 + inv_u + inv_u * inv_u
                n_s = 1.0 + inv_u
                arg = (BETA / (GAMMA * A_c)) * n_s / d_s
                H = GAMMA * phi3 * math.log1p(arg)
                fac = BETA * phi3 / (d_s * (d_s + arg * d_s))
                dH_dt2 = fac * (inv_u * inv_u * (inv_u * inv_u + 2.0 * inv_u))
                dH_dA = -fac * (1.0 + 2.0 * inv_u) / (A_c * A_c)
            dH_drs = dH_dA * dA_dy * (-dec_drs / (GAMMA * phi3))
            ec = ec_lda + H
            dec_dn = (dec_drs + dH_drs) * drs_dn + dH_dt2 * (
                -(7.0 / 3.0) * t2 / rho)
            dy_dz = -(dec_dz - 3.0 * ec_lda * dphi_dz / phi) / (GAMMA * phi3)
            dH_dz = (3.0 * H * dphi_dz / phi
                     + dH_dt2 * (-2.0 * t2 * dphi_dz / phi)
                     + dH_dA * dA_dy * dy_dz)
            dec_dz_tot = dec_dz + dH_dz
            dsc = rho * dH_dt2 / den_t2
            e_out[i] = exa + exb + rho * ec
            v_out[0, i] = vxa + ec + rho * dec_dn + zm_raw * dec_dz_tot
            v_out[1, i] = vxb + ec + rho * dec_dn - zp_raw * dec_dz_tot
            ds_out[0, i] = dsxa + dsc
            ds_out[1, i] = 2.0 * dsc
            ds_out[2, i] = dsxb + dsc

    return (e_out.reshape(shape),
            v_out.reshape((nspins, *shape)),
            ds_out.reshape((1 if nspins == 1 else 3, *shape)))
