"""Spin-paired and spin-polarized PBE PAW correction programs, as well as tools
for GGAs.

See also the LDA XC batch.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from gpaw.gpu import as_np, cpupy, cupy_is_fake
from gpaw.new.c import evaluate_pbe_gpu
from gpaw.new.xc.lda_xc_batch import prepare_xc_batch_matrices
from gpaw.new.xc.paw_xc_batch import PAWXCBatch


def _radial_derivative(values, spacing, xp):
    """Radial finite difference along the last axis."""
    derivative = xp.empty_like(values)
    derivative[..., 0] = (values[..., 1] - values[..., 0]) / spacing[0]
    derivative[..., 1:-1] = 0.5 * (
        values[..., 2:] - values[..., :-2]) / spacing[1:-1]
    derivative[..., -1] = (values[..., -1] - values[..., -2]) / spacing[-1]
    return derivative


def _radial_derivative_backward(d_deriv, spacing, out) -> None:
    """Accumulate adjoint of radial finite difference into ``out``."""
    forward = d_deriv[..., 0] / spacing[0]
    out[..., 0] -= forward
    out[..., 1] += forward
    centered = 0.5 * d_deriv[..., 1:-1] / spacing[1:-1]
    out[..., 2:] += centered
    out[..., :-2] -= centered
    backward = d_deriv[..., -1] / spacing[-1]
    out[..., -1] += backward
    out[..., -2] -= backward


class GGAXCCorrection(PAWXCBatch):
    """Additional radial and angular arrays needed by GGA functionals."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evaluate_xc = self._select_xc_evaluator()
        if self.setup.xc_correction is None:
            return
        xp = self.xp
        setup = self.setup
        rgd = setup.xc_correction.rgd
        self.radial_g = xp.asarray(rgd.r_g)
        self.radial_spacing_g = xp.asarray(rgd.dr_g)
        self.inverse_radius2_g = xp.zeros_like(self.radial_g)
        self.inverse_radius2_g[self.radial_g != 0] = (
            1.0 / self.radial_g[self.radial_g != 0]**2)

        rnablaY_nLv = setup.xc_correction.rnablaY_nLv
        self.angular_gradient_nLv = xp.asarray(rnablaY_nLv)
        prepare_xc_batch_matrices(self)
        nangular, nangular_L, ncart = rnablaY_nLv.shape
        ang_grad_nV_L = rnablaY_nLv.transpose(0, 2, 1).reshape(
            nangular * ncart, nangular_L)
        self.ang_grad_nV_L = xp.asarray(ang_grad_nV_L)
        self.ang_grad_L_nV = xp.asarray(ang_grad_nV_L.T.copy())

    def _select_xc_evaluator(self):
        from gpaw.xc.libvdwxc import VDWXC

        xc = getattr(self.functional, 'xc', None)
        if isinstance(xc, VDWXC):
            xc = xc.semilocal_xc
        kernel = xc.kernel
        if self.xp is np or self.xp is cpupy or cupy_is_fake:
            return partial(_evaluate_gga_cpu, kernel)
        if self.functional.name == 'PBE':
            return evaluate_pbe_gpu
        if getattr(kernel, 'gpu_available', False):
            return partial(_evaluate_gga_libxc_gpu, kernel)
        return partial(_evaluate_gga_gpu_via_cpu, kernel)

    def _eval_grid_gga(self, D_saLq, radial_qg, radial_gq, core_sg):
        xp = self.xp
        saLg = D_saLq @ radial_qg
        saLg[:, :, 0, :] += core_sg[:, None, :]

        nspins, natoms, nangular_L, nradial = saLg.shape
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

        density_sx = density_sang.reshape((nspins, -1))
        sigma_xr = sigma_xang.reshape((sigma_xang.shape[0], -1))
        potential_sx = xp.zeros_like(density_sx)
        sigma_derivative_xr = xp.zeros_like(sigma_xr)
        energy_r = xp.zeros(density_sx.shape[1:], density_sang.dtype)
        self.evaluate_xc(density_sx, potential_sx, energy_r,
                         sigma_xr, sigma_derivative_xr)

        energy_ang = energy_r.reshape((natoms, nangular, nradial))
        energy_a = (energy_ang * self.quadrature_ng).sum(axis=(-2, -1))

        quad = self.quadrature_ng[None, None, :, :]
        d_density_sang = potential_sx.reshape(density_sang.shape) * quad
        d_sigma_xang = sigma_derivative_xr.reshape(sigma_xang.shape) * quad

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
        return energy_a, d_D_saLq

    def evaluate(self):
        if self.setup.xc_correction is None:
            return super().evaluate()

        nspins, natoms, _ = self.density_sap.shape
        _, nradial_q, nangular_L = self.basis_pqL.shape
        D_saLq = (self.density_sap @ self.basis_p_Lq).reshape(
            (nspins, natoms, nangular_L, nradial_q))

        ae_energy_a, d_D_ae = self._eval_grid_gga(
            D_saLq, self.ae_radial_qg, self.ae_radial_gq, self.nc0_sg)
        ps_energy_a, d_D_ps = self._eval_grid_gga(
            D_saLq, self.pseudo_radial_qg, self.pseudo_radial_gq,
            self.nct0_sg)

        energy_a = ae_energy_a - ps_energy_a - self.reference_energy
        d_D_saLq = d_D_ae - d_D_ps
        self.gradient_sap[:] = (
            d_D_saLq.reshape((nspins, natoms, nangular_L * nradial_q)) @
            self.basis_Lq_p)
        return energy_a, self.gradient_sap


class PBEXCCorrection(GGAXCCorrection):
    """Prepared atom batch for GGA PAW corrections (legacy alias)."""


def _evaluate_gga_cpu(kernel,
                      density_sx,
                      potential_sx,
                      energy_x,
                      sigma_xr,
                      sigma_derivative_xr):
    """Adapt GPAW's CPU GGA evaluator to the batch convention."""
    # In case of cpupy we want to get the _data object (the numpy array)
    density_sx = getattr(density_sx, '_data', density_sx)
    potential_sx = getattr(potential_sx, '_data', potential_sx)
    energy_x = getattr(energy_x, '_data', energy_x)
    sigma_xr = getattr(sigma_xr, '_data', sigma_xr)
    sigma_derivative_xr = getattr(sigma_derivative_xr, '_data',
                                  sigma_derivative_xr)

    kernel.calculate(
        energy_x, density_sx, potential_sx,
        sigma_xr, sigma_derivative_xr)


def _evaluate_gga_libxc_gpu(kernel,
                            density_sx,
                            potential_sx,
                            energy_x,
                            sigma_xr,
                            sigma_derivative_xr):
    """Evaluate a LibXC GGA kernel directly on GPU device arrays."""
    kernel.calculate_gpu(
        energy_x, density_sx, potential_sx,
        sigma_xr, sigma_derivative_xr)


def _evaluate_gga_gpu_via_cpu(kernel,
                              density_sx,
                              potential_sx,
                              energy_x,
                              sigma_xr,
                              sigma_derivative_xr):
    """Evaluate a CPU-only GGA kernel from GPU batch arrays via staging."""
    e_cpu = np.empty(energy_x.shape, dtype=energy_x.dtype)
    v_cpu = np.zeros(potential_sx.shape, dtype=potential_sx.dtype)
    ds_cpu = np.zeros(sigma_derivative_xr.shape,
                      dtype=sigma_derivative_xr.dtype)
    kernel.calculate(
        e_cpu, as_np(density_sx), v_cpu,
        as_np(sigma_xr), ds_cpu)
    energy_x.set(e_cpu)
    potential_sx.set(v_cpu)
    sigma_derivative_xr.set(ds_cpu)


def _evaluate_pbe_cpu(functional,
                      density_sx,
                      potential_sx,
                      energy_x,
                      sigma_xr,
                      sigma_derivative_xr):
    """Backwards-compatible helper for CPU PBE batch evaluation."""
    _evaluate_gga_cpu(
        functional.xc.kernel,
        density_sx, potential_sx, energy_x, sigma_xr, sigma_derivative_xr)
