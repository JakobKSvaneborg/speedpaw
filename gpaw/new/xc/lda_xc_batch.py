"""Spin-paired and spin-polarized LDA PAW correction programs.

The correction classes express the physical calculation as direct matrix
multiplications with analytical reverse-mode derivatives.
GPAW's existing point evaluators supply local XC energies and derivatives.

Array suffixes document tensor indices throughout the module:

``a`` atom, ``s`` spin, ``p`` packed density-matrix element,
``q`` radial basis function, ``L`` spherical harmonic, ``n`` angular point,
``v`` Cartesian direction, ``g`` radial point, and ``x`` a packed spin pair
(aa, ab, bb).

This experimental implementation deliberately excludes MGGA.  Unsupported
functionals and density layouts continue through GPAW's established PAW
correction implementation.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from gpaw.gpu import cpupy, cupy_is_fake
from gpaw.new.c import evaluate_lda_gpu
from gpaw.new.xc.paw_xc_batch import PAWXCBatch


def prepare_xc_batch_matrices(batch: PAWXCBatch) -> None:
    """Precompute reshaped basis and quadrature matrices for a PAW XC batch."""
    xp = batch.xp
    xcc = batch.setup.xc_correction
    basis_pqL = xcc.B_pqL
    _, nradial_q, nangular_L = basis_pqL.shape
    basis_p_Lq = basis_pqL.transpose(0, 2, 1).reshape(
        -1, nangular_L * nradial_q)
    batch.basis_p_Lq = xp.asarray(basis_p_Lq)
    batch.basis_Lq_p = xp.asarray(basis_p_Lq.T.copy())
    batch.angular_Ln = xp.asarray(xcc.Y_nL.T.copy())
    batch.ae_radial_gq = xp.asarray(xcc.n_qg.T.copy())
    batch.pseudo_radial_gq = xp.asarray(xcc.nt_qg.T.copy())
    batch.quadrature_ng = (batch.angular_weight_n[:, None] *
                           batch.radial_weight_g[None, :])


class LDAXCCorrection(PAWXCBatch):
    """Prepared atom batch for the spin-polarized LDA PAW correction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        xp = self.xp
        self.evaluate_xc = (
            partial(_evaluate_lda_cpu, self.functional)
            if xp is np or xp is cpupy or cupy_is_fake
            else evaluate_lda_gpu)
        if self.setup.xc_correction is not None:
            prepare_xc_batch_matrices(self)

    def _eval_grid_lda(self, D_saLq, radial_qg, radial_gq, core_sg):
        xp = self.xp
        saLg = D_saLq @ radial_qg
        saLg[:, :, 0, :] += core_sg[:, None, :]
        density_sang = self.angular_nL @ saLg

        nspins, natoms, nangular, nradial = density_sang.shape
        density_sx = density_sang.reshape((nspins, -1))
        potential_sx = xp.zeros_like(density_sx)
        energy_x = xp.empty(density_sx.shape[1:], density_sang.dtype)
        self.evaluate_xc(density_sx, potential_sx, energy_x)

        energy_ang = energy_x.reshape((natoms, nangular, nradial))
        energy_a = (energy_ang * self.quadrature_ng).sum(axis=(-2, -1))
        d_sang = (potential_sx.reshape(density_sang.shape) *
                  self.quadrature_ng[None, None, :, :])
        d_saLg = self.angular_Ln @ d_sang
        d_D_saLq = d_saLg @ radial_gq
        return energy_a, d_D_saLq

    def evaluate(self):
        if self.setup.xc_correction is None:
            return super().evaluate()

        nspins, natoms, _ = self.density_sap.shape
        _, nradial_q, nangular_L = self.basis_pqL.shape
        D_saLq = (self.density_sap @ self.basis_p_Lq).reshape(
            (nspins, natoms, nangular_L, nradial_q))

        ae_energy_a, d_D_ae = self._eval_grid_lda(
            D_saLq, self.ae_radial_qg, self.ae_radial_gq, self.nc0_sg)
        ps_energy_a, d_D_ps = self._eval_grid_lda(
            D_saLq, self.pseudo_radial_qg, self.pseudo_radial_gq,
            self.nct0_sg)

        energy_a = ae_energy_a - ps_energy_a - self.reference_energy
        d_D_saLq = d_D_ae - d_D_ps
        self.gradient_sap[:] = (
            d_D_saLq.reshape((nspins, natoms, nangular_L * nradial_q)) @
            self.basis_Lq_p)
        return energy_a, self.gradient_sap


def _evaluate_lda_cpu(functional, density_sx, potential_sx, energy_x):
    """Adapt GPAW's CPU LDA evaluator to the batch convention."""
    from gpaw.xc.libvdwxc import VDWXC

    density_sx = getattr(density_sx, '_data', density_sx)
    potential_sx = getattr(potential_sx, '_data', potential_sx)
    energy_x = getattr(energy_x, '_data', energy_x)
    xc = getattr(functional, 'xc', None)
    if isinstance(xc, VDWXC):
        xc = xc.semilocal_xc
    xc.kernel.calculate(energy_x, density_sx, potential_sx)
