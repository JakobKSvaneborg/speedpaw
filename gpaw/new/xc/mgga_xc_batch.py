"""Spin-paired and spin-polarized MGGA PAW correction batches."""

from __future__ import annotations

from functools import partial
from weakref import WeakKeyDictionary

import numpy as np

from gpaw.gpu import as_np, cpupy, cupy as cp, cupy_is_fake
from gpaw.new.xc.gga_xc_batch import (GGAXCCorrection, _radial_derivative,
                                      _radial_derivative_backward)

_TAU_TABLE_CACHE: WeakKeyDictionary = WeakKeyDictionary()


class MGGAXCCorrection(GGAXCCorrection):
    """Prepared atom batch for spin-paired/spin-polarized MGGA PAW."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.setup.xc_correction is None:
            return
        from gpaw.xc.libvdwxc import VDWXC

        xp = self.xp
        xcc = self.setup.xc_correction
        xc = getattr(self.functional, 'xc', None)
        if isinstance(xc, VDWXC):
            xc = xc.semilocal_xc
        if xcc.tau_npg is None:
            xcc.tau_npg, xcc.taut_npg = xc.initialize_kinetic(xcc)

        np_packed = self.density_sap.shape[-1]
        by_xp = _TAU_TABLE_CACHE.setdefault(xcc, {})
        tkey = (id(xp), np_packed)
        cached_tables = by_xp.get(tkey)
        if cached_tables is None:
            ae_tau_p_ng_np = xcc.tau_npg.transpose(1, 0, 2).reshape(
                np_packed, -1)
            ps_tau_p_ng_np = xcc.taut_npg.transpose(1, 0, 2).reshape(
                np_packed, -1)
            cached_tables = (
                xp.asarray(ae_tau_p_ng_np),
                xp.asarray(ae_tau_p_ng_np.T.copy()),
                xp.asarray(ps_tau_p_ng_np),
                xp.asarray(ps_tau_p_ng_np.T.copy()),
            )
            by_xp[tkey] = cached_tables
        (self.ae_tau_p_ng, self.ae_tau_ng_p,
         self.ps_tau_p_ng, self.ps_tau_ng_p) = cached_tables

        nspins = self.density_sap.shape[0]
        norm = np.sqrt(4.0 * np.pi) * nspins
        tauc_g = xcc.tauc_g if xcc.tauc_g is not None else np.zeros_like(
            xcc.nc_g)
        tauct_g = xcc.tauct_g if xcc.tauct_g is not None else np.zeros_like(
            xcc.nct_g)
        self.tauc0_g = xp.asarray(tauc_g / norm)
        self.tauct0_g = xp.asarray(tauct_g / norm)

    def _select_xc_evaluator(self):
        from gpaw.new.xc.gpu_xc_kernels import is_gpu_scan_supported
        from gpaw.xc.libvdwxc import VDWXC

        xc = getattr(self.functional, 'xc', None)
        if isinstance(xc, VDWXC):
            xc = xc.semilocal_xc
        kernel = xc.kernel
        if self.xp is np or self.xp is cpupy or cupy_is_fake:
            return partial(_evaluate_mgga_cpu, kernel)
        if getattr(kernel, 'gpu_available', False):
            return partial(_evaluate_mgga_libxc_gpu, kernel)
        nspins = self.density_sap.shape[0]
        if is_gpu_scan_supported(xc, nspins):
            return partial(_evaluate_mgga_scan_gpu, kernel, self.xp)
        return partial(_evaluate_mgga_gpu_via_cpu, kernel)

    def _eval_grid_mgga(self, D_saLq, radial_qg, radial_gq, core_sg,
                        tau_p_ng, tau_ng_p, tauc0_g):
        xp = self.xp
        saLg = D_saLq @ radial_qg
        saLg[:, :, 0, :] += core_sg[:, None, :]

        nspins, natoms, _, nradial = saLg.shape
        nangular = self.angular_nL.shape[0]
        ncart = self.angular_gradient_nLv.shape[2]

        density_sang = self.angular_nL @ saLg
        derivative_saLg = _radial_derivative(saLg, self.radial_spacing_g, xp)
        radial_sang = self.angular_nL @ derivative_saLg
        tangent_sanvg = (self.ang_grad_nV_L @ saLg).reshape(
            (nspins, natoms, nangular, ncart, nradial))

        inv_r2_g = self.inverse_radius2_g
        if not self.spinpol:
            tangent2_sang = (tangent_sanvg * tangent_sanvg).sum(axis=-2)
            sigma_xang = (radial_sang * radial_sang +
                          tangent2_sang * inv_r2_g)
        else:
            r_a, r_b = radial_sang[0], radial_sang[1]
            t_a, t_b = tangent_sanvg[0], tangent_sanvg[1]
            sigma_aa = r_a * r_a + (t_a * t_a).sum(axis=-2) * inv_r2_g
            sigma_ab = r_a * r_b + (t_a * t_b).sum(axis=-2) * inv_r2_g
            sigma_bb = r_b * r_b + (t_b * t_b).sum(axis=-2) * inv_r2_g
            sigma_xang = xp.stack((sigma_aa, sigma_ab, sigma_bb), axis=0)

        tau_sang = (
            (self.density_sap @ tau_p_ng).reshape(
                (nspins, natoms, nangular, nradial)) +
            tauc0_g[None, None, None, :])

        density_sx = density_sang.reshape((nspins, -1))
        sigma_xr = sigma_xang.reshape((sigma_xang.shape[0], -1))
        tau_sx = tau_sang.reshape((nspins, -1))
        potential_sx = xp.zeros_like(density_sx)
        sigma_derivative_xr = xp.zeros_like(sigma_xr)
        tau_derivative_sx = xp.zeros_like(tau_sx)
        energy_r = xp.zeros(density_sx.shape[1:], density_sang.dtype)

        self.evaluate_xc(density_sx, potential_sx, energy_r,
                         sigma_xr, sigma_derivative_xr,
                         tau_sx, tau_derivative_sx)

        energy_ang = energy_r.reshape((natoms, nangular, nradial))
        energy_a = (energy_ang * self.quadrature_ng).sum(axis=(-2, -1))

        quad = self.quadrature_ng[None, None, :, :]
        d_density_sang = potential_sx.reshape(density_sang.shape) * quad
        d_sigma_xang = sigma_derivative_xr.reshape(sigma_xang.shape) * quad
        d_tau_sang = tau_derivative_sx.reshape(tau_sang.shape) * quad

        if not self.spinpol:
            d_radial_sang = 2.0 * d_sigma_xang * radial_sang
            d_tangent_sanvg = (
                (2.0 * d_sigma_xang * inv_r2_g)[:, :, :, None, :] *
                tangent_sanvg)
        else:
            d_aa = d_sigma_xang[0]
            d_ab = d_sigma_xang[1]
            d_bb = d_sigma_xang[2]
            d_radial_sang = xp.empty_like(radial_sang)
            d_radial_sang[0] = 2.0 * d_aa * r_a + d_ab * r_b
            d_radial_sang[1] = 2.0 * d_bb * r_b + d_ab * r_a

            d_aa_r2 = (d_aa * inv_r2_g)[:, :, None, :]
            d_ab_r2 = (d_ab * inv_r2_g)[:, :, None, :]
            d_bb_r2 = (d_bb * inv_r2_g)[:, :, None, :]
            d_tangent_sanvg = xp.empty_like(tangent_sanvg)
            d_tangent_sanvg[0] = 2.0 * d_aa_r2 * t_a + d_ab_r2 * t_b
            d_tangent_sanvg[1] = 2.0 * d_bb_r2 * t_b + d_ab_r2 * t_a

        d_saLg = self.angular_Ln @ d_density_sang
        d_saLg += self.ang_grad_L_nV @ d_tangent_sanvg.reshape(
            (nspins, natoms, nangular * ncart, nradial))
        d_derivative_saLg = self.angular_Ln @ d_radial_sang
        _radial_derivative_backward(
            d_derivative_saLg, self.radial_spacing_g, d_saLg)
        d_D_saLq = d_saLg @ radial_gq
        d_tau_sap = (
            d_tau_sang.reshape((nspins, natoms, nangular * nradial)) @
            tau_ng_p)
        return energy_a, d_D_saLq, d_tau_sap

    def evaluate(self):
        if self.setup.xc_correction is None:
            return super(GGAXCCorrection, self).evaluate()

        nspins, natoms, _ = self.density_sap.shape
        _, nradial_q, nangular_L = self.basis_pqL.shape
        D_saLq = (self.density_sap @ self.basis_p_Lq).reshape(
            (nspins, natoms, nangular_L, nradial_q))

        ae_energy_a, d_D_ae, d_tau_ae = self._eval_grid_mgga(
            D_saLq, self.ae_radial_qg, self.ae_radial_gq, self.nc0_sg,
            self.ae_tau_p_ng, self.ae_tau_ng_p, self.tauc0_g)
        ps_energy_a, d_D_ps, d_tau_ps = self._eval_grid_mgga(
            D_saLq, self.pseudo_radial_qg, self.pseudo_radial_gq,
            self.nct0_sg, self.ps_tau_p_ng, self.ps_tau_ng_p, self.tauct0_g)

        energy_a = ae_energy_a - ps_energy_a - self.reference_energy
        d_D_saLq = d_D_ae - d_D_ps
        self.gradient_sap[:] = (
            d_D_saLq.reshape((nspins, natoms, nangular_L * nradial_q)) @
            self.basis_Lq_p) + (d_tau_ae - d_tau_ps)
        return energy_a, self.gradient_sap


def _evaluate_mgga_cpu(kernel,
                       density_sx,
                       potential_sx,
                       energy_x,
                       sigma_xr,
                       sigma_derivative_xr,
                       tau_sx,
                       tau_derivative_sx):
    """Adapt GPAW's CPU MGGA evaluator to the batch convention."""
    density_sx = getattr(density_sx, '_data', density_sx)
    potential_sx = getattr(potential_sx, '_data', potential_sx)
    energy_x = getattr(energy_x, '_data', energy_x)
    sigma_xr = getattr(sigma_xr, '_data', sigma_xr)
    sigma_derivative_xr = getattr(sigma_derivative_xr, '_data',
                                  sigma_derivative_xr)
    tau_sx = getattr(tau_sx, '_data', tau_sx)
    tau_derivative_sx = getattr(tau_derivative_sx, '_data',
                                tau_derivative_sx)

    kernel.calculate(
        energy_x, density_sx, potential_sx,
        sigma_xr, sigma_derivative_xr,
        tau_sx, tau_derivative_sx)


def _evaluate_mgga_libxc_gpu(kernel,
                             density_sx,
                             potential_sx,
                             energy_x,
                             sigma_xr,
                             sigma_derivative_xr,
                             tau_sx,
                             tau_derivative_sx):
    """Evaluate a LibXC MGGA kernel directly on GPU device arrays."""
    kernel.calculate_gpu(
        energy_x, density_sx, potential_sx,
        sigma_xr, sigma_derivative_xr,
        tau_sx, tau_derivative_sx)


def _evaluate_mgga_scan_gpu(kernel,
                            xp,
                            density_sx,
                            potential_sx,
                            energy_x,
                            sigma_xr,
                            sigma_derivative_xr,
                            tau_sx,
                            tau_derivative_sx):
    """Evaluate unpolarized SCAN directly on GPU, falling back if needed."""
    from gpaw.new.xc.gpu_xc_kernels import evaluate_scan_nspins1_gpu

    if evaluate_scan_nspins1_gpu(
            energy_x, density_sx, potential_sx,
            sigma_xr, sigma_derivative_xr,
            tau_sx, tau_derivative_sx, xp):
        return
    _evaluate_mgga_gpu_via_cpu(
        kernel, density_sx, potential_sx, energy_x,
        sigma_xr, sigma_derivative_xr, tau_sx, tau_derivative_sx)


def _evaluate_mgga_gpu_via_cpu(kernel,
                               density_sx,
                               potential_sx,
                               energy_x,
                               sigma_xr,
                               sigma_derivative_xr,
                               tau_sx,
                               tau_derivative_sx):
    """Evaluate a CPU-only MGGA kernel from GPU batch arrays via staging."""
    e_cpu = np.empty(energy_x.shape, dtype=energy_x.dtype)
    v_cpu = np.zeros(potential_sx.shape, dtype=potential_sx.dtype)
    ds_cpu = np.zeros(sigma_derivative_xr.shape,
                      dtype=sigma_derivative_xr.dtype)
    dt_cpu = np.zeros(tau_derivative_sx.shape,
                      dtype=tau_derivative_sx.dtype)
    kernel.calculate(
        e_cpu, as_np(density_sx), v_cpu,
        as_np(sigma_xr), ds_cpu,
        as_np(tau_sx), dt_cpu)
    energy_x[:] = cp.asarray(e_cpu)
    potential_sx[:] = cp.asarray(v_cpu)
    sigma_derivative_xr[:] = cp.asarray(ds_cpu)
    tau_derivative_sx[:] = cp.asarray(dt_cpu)
