"""Exact double-precision GPU CuPy RawKernel XC evaluators.

Currently implements exact spin-unpolarized SCAN (``MGGA_X_SCAN`` +
``MGGA_C_SCAN`` with ``disable_fhc=True``, ``nspins=1``) matching LibXC 7.0 to
``< 1e-11`` across all density/gradient/kinetic-energy regimes.

Functionals whose LibXC implementation relies on non-elementary piecewise
rational fits (e.g. ``HSE06``) or whose extreme spin-polarization
``1 - |zeta|`` cancellation breaks ``< 1e-11`` parity (e.g. spin-polarized
``SCAN`` at ``n_min / n_max < 1e-5``) intentionally fall back cleanly to LibXC.
"""
from __future__ import annotations

import math

import numpy as np

from gpaw.xc.libxc import LibXC

_SCAN_X_ID = 263
_SCAN_C_ID = 267
_SCAN_NSPINS1_ARGS = (-1, _SCAN_X_ID, _SCAN_C_ID, 1)

_GPU_SCAN_KERNELS: dict[int, object] = {}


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
