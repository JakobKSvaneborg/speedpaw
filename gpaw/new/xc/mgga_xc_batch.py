"""Spin-paired and spin-polarized MGGA PAW correction batches."""

from __future__ import annotations

from functools import partial
from weakref import WeakKeyDictionary

import numpy as np

from gpaw.gpu import as_np, cpupy, cupy as cp, cupy_is_fake
from gpaw.new.xc.gga_xc_batch import (GGAXCCorrection, _lease_gga_scratch,
                                      _matmul_out)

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
            ae_tau_p_ng_np = np.ascontiguousarray(
                xcc.tau_npg.transpose(1, 0, 2).reshape(np_packed, -1))
            ps_tau_p_ng_np = np.ascontiguousarray(
                xcc.taut_npg.transpose(1, 0, 2).reshape(np_packed, -1))
            ae_tau_p_ng = xp.asarray(ae_tau_p_ng_np)
            ps_tau_p_ng = xp.asarray(ps_tau_p_ng_np)
            # Zero-copy transpose views halve host/device memory and transfer
            # cost; BLAS/cuBLAS matmul natively handles transposed operand B.
            cached_tables = (
                ae_tau_p_ng,
                ae_tau_p_ng.T,
                ps_tau_p_ng,
                ps_tau_p_ng.T,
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
                        tau_p_ng, tau_ng_p, tauc0_g,
                        out_energy_a=None, out_d_D_saLq=None,
                        out_d_tau_sap=None, scratch=None):
        return self._eval_grid_impl(
            D_saLq, radial_qg, radial_gq, core_sg,
            tau_p_ng=tau_p_ng, tau_ng_p=tau_ng_p, tauc0_g=tauc0_g,
            out_energy_a=out_energy_a, out_d_D_saLq=out_d_D_saLq,
            out_d_tau_sap=out_d_tau_sap, scratch=scratch)

    def evaluate(self):
        if self.setup.xc_correction is None:
            return super(GGAXCCorrection, self).evaluate()

        xp = self.xp
        nspins, natoms, np_packed = self.density_sap.shape
        _, nradial_q, nangular_L = self.basis_pqL.shape
        nangular = self.angular_nL.shape[0]
        nradial = self.ae_radial_qg.shape[1]
        ncart = self.angular_gradient_nLv.shape[2]
        with _lease_gga_scratch(
                xp, nspins, natoms, nangular, nangular_L, nradial, nradial_q,
                ncart, np_packed) as scratch:
            D_saLq = scratch['D_saLq']
            _matmul_out(
                xp, self.density_sap, self.basis_p_Lq,
                D_saLq.reshape((nspins, natoms, nangular_L * nradial_q)))

            ae_energy_a, d_D_ae, d_tau_ae = self._eval_grid_mgga(
                D_saLq, self.ae_radial_qg, self.ae_radial_gq, self.nc0_sg,
                self.ae_tau_p_ng, self.ae_tau_ng_p, self.tauc0_g,
                out_energy_a=scratch['energy_ae'],
                out_d_D_saLq=scratch['d_D_ae'],
                out_d_tau_sap=scratch['d_tau_ae'],
                scratch=scratch)
            ps_energy_a, d_D_ps, d_tau_ps = self._eval_grid_mgga(
                D_saLq, self.pseudo_radial_qg, self.pseudo_radial_gq,
                self.nct0_sg, self.ps_tau_p_ng, self.ps_tau_ng_p,
                self.tauct0_g,
                out_energy_a=scratch['energy_ps'],
                out_d_D_saLq=scratch['d_D_ps'],
                out_d_tau_sap=scratch['d_tau_ps'],
                scratch=scratch)

            energy_a = ae_energy_a - ps_energy_a - self.reference_energy
            d_D_ae -= d_D_ps
            d_tau_ae -= d_tau_ps
            _matmul_out(
                xp, d_D_ae.reshape((nspins, natoms, nangular_L * nradial_q)),
                self.basis_Lq_p, self.gradient_sap)
            self.gradient_sap += d_tau_ae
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
