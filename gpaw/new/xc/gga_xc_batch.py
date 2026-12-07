"""Spin-paired and spin-polarized PBE PAW correction programs, as well as tools
for GGAs.

See also the LDA XC batch.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from functools import partial
import threading
from weakref import WeakKeyDictionary

import numpy as np

import _gpaw
from gpaw.gpu import as_np, cpupy, cupy_is_fake
from gpaw.new.c import evaluate_pbe_gpu
from gpaw.new.xc.gpu_xc_kernels import (
    evaluate_hyb_gga_gpu,
    is_gpu_hyb_gga_supported,
    paw_gga_add_core_radial_deriv_gpu,
    paw_gga_backward_prep_gpu,
    paw_gga_forward_sigma_gpu,
    paw_radial_deriv_backward_gpu)
from gpaw.new.xc.lda_xc_batch import prepare_xc_batch_matrices
from gpaw.new.xc.paw_xc_batch import PAWXCBatch

_HAS_PAW_GGA_CPU = all(
    hasattr(_gpaw, name)
    for name in (
        'paw_gga_radial_deriv_cpu',
        'paw_gga_forward_cpu',
        'paw_gga_backward_cpu',
        'paw_radial_deriv_backward_cpu',
    ))

_ANG_STACK_CACHE: WeakKeyDictionary = WeakKeyDictionary()
_GGA_SCRATCH_LOCK = threading.Lock()
_GGA_SCRATCH_CACHE: OrderedDict[tuple, list[tuple[int, object, dict]]] = (
    OrderedDict())
_GGA_SCRATCH_BYTES = 0
_MAX_GGA_SCRATCH_ENTRIES = 8
_MAX_GGA_SCRATCH_BYTES = 512 * 1024 * 1024


def _matmul_out(xp, a, b, out):
    if xp is np:
        np.matmul(a, b, out=out)
    elif xp is cpupy or cupy_is_fake:
        out[:] = a @ b
    else:
        xp.matmul(a, b, out=out)
    return out


def _transpose(xp, a, axes):
    if xp is cpupy or not hasattr(xp, 'transpose'):
        return cpupy.ndarray(a._data.transpose(axes))
    return xp.transpose(a, axes)


def _gpu_device_id(xp) -> int:
    if xp is np or xp is cpupy or cupy_is_fake:
        return -1
    try:
        return int(xp.cuda.runtime.getDevice())
    except Exception:
        return 0


def _alloc_gga_scratch(xp, nspins: int, natoms: int, nangular: int,
                       nangular_L: int, nradial: int, nradial_q: int,
                       ncart: int, np_packed: int) -> tuple[int, dict]:
    nsigma = 1 if nspins == 1 else 3
    nang_rad = natoms * nangular * nradial
    nNV = (1 + ncart) * nangular

    scratch = {
        'D_saLq': xp.empty((nspins, natoms, nangular_L, nradial_q),
                           dtype=np.float64),
        'saLg': xp.empty((nspins, natoms, nangular_L, nradial),
                         dtype=np.float64),
        'saLg_LsAG': xp.empty((nangular_L, nspins, natoms, nradial),
                              dtype=np.float64),
        'derivative_LsAG': xp.empty((nangular_L, nspins, natoms, nradial),
                                    dtype=np.float64),
        'dt_NVsAG': xp.empty((nNV, nspins, natoms, nradial),
                             dtype=np.float64),
        'rad_NsAG': xp.empty((nangular, nspins, natoms, nradial),
                             dtype=np.float64),
        'density_sx': xp.empty((nspins, nang_rad), dtype=np.float64),
        'potential_sx': xp.empty((nspins, nang_rad), dtype=np.float64),
        'sigma_xr': xp.empty((nsigma, nang_rad), dtype=np.float64),
        'sigma_derivative_xr': xp.empty((nsigma, nang_rad), dtype=np.float64),
        'energy_r': xp.empty((nang_rad,), dtype=np.float64),
        'd_dt_NVsAG': xp.empty((nNV, nspins, natoms, nradial),
                               dtype=np.float64),
        'd_rad_NsAG': xp.empty((nangular, nspins, natoms, nradial),
                               dtype=np.float64),
        'd_deriv_LsAG': xp.empty((nangular_L, nspins, natoms, nradial),
                                 dtype=np.float64),
        'd_saLg_LsAG': xp.empty((nangular_L, nspins, natoms, nradial),
                                dtype=np.float64),
        'd_saLg': xp.empty((nspins, natoms, nangular_L, nradial),
                           dtype=np.float64),
        'd_D_ae': xp.empty((nspins, natoms, nangular_L, nradial_q),
                           dtype=np.float64),
        'd_D_ps': xp.empty((nspins, natoms, nangular_L, nradial_q),
                           dtype=np.float64),
        'energy_ae': xp.empty((natoms,), dtype=np.float64),
        'energy_ps': xp.empty((natoms,), dtype=np.float64),
    }
    if np_packed > 0:
        scratch['tau_sang'] = xp.empty(
            (nspins, natoms, nangular, nradial), dtype=np.float64)
        scratch['tau_derivative_sx'] = xp.empty(
            (nspins, nang_rad), dtype=np.float64)
        scratch['d_tau_sang'] = xp.empty(
            (nspins, natoms, nangular, nradial), dtype=np.float64)
        scratch['d_tau_ae'] = xp.empty(
            (nspins, natoms, np_packed), dtype=np.float64)
        scratch['d_tau_ps'] = xp.empty(
            (nspins, natoms, np_packed), dtype=np.float64)

    entry_bytes = sum(int(arr.size) * 8 for arr in scratch.values())
    return entry_bytes, scratch


@contextmanager
def _lease_gga_scratch(xp, nspins: int, natoms: int, nangular: int,
                       nangular_L: int, nradial: int, nradial_q: int,
                       ncart: int, np_packed: int = 0):
    """Exclusively lease reusable PAW GGA/MGGA scratch per thread/device."""
    global _GGA_SCRATCH_BYTES

    dev_id = _gpu_device_id(xp)
    key = (nspins, natoms, nangular, nangular_L, nradial, nradial_q,
           ncart, np_packed > 0, np_packed, dev_id, id(xp))

    entry = None
    with _GGA_SCRATCH_LOCK:
        bucket = _GGA_SCRATCH_CACHE.get(key)
        if bucket:
            if dev_id >= 0:
                for idx in range(len(bucket) - 1, -1, -1):
                    ev = bucket[idx][1]
                    if ev is None or ev.done:
                        entry = bucket.pop(idx)
                        _GGA_SCRATCH_BYTES -= entry[0]
                        if not bucket:
                            del _GGA_SCRATCH_CACHE[key]
                        else:
                            _GGA_SCRATCH_CACHE.move_to_end(key)
                        break
            else:
                entry = bucket.pop()
                _GGA_SCRATCH_BYTES -= entry[0]
                if not bucket:
                    del _GGA_SCRATCH_CACHE[key]
                else:
                    _GGA_SCRATCH_CACHE.move_to_end(key)

    if entry is None:
        entry_bytes, scratch = _alloc_gga_scratch(
            xp, nspins, natoms, nangular, nangular_L, nradial, nradial_q,
            ncart, np_packed)
        ev = (xp.cuda.Event(disable_timing=True)
              if dev_id >= 0 else None)
    else:
        entry_bytes, ev, scratch = entry

    try:
        yield scratch
    finally:
        if ev is not None:
            try:
                ev.record()
            except Exception:
                ev = None
        if entry_bytes <= _MAX_GGA_SCRATCH_BYTES:
            with _GGA_SCRATCH_LOCK:
                while (_GGA_SCRATCH_BYTES + entry_bytes >
                       _MAX_GGA_SCRATCH_BYTES or
                       len(_GGA_SCRATCH_CACHE) >= _MAX_GGA_SCRATCH_ENTRIES):
                    if not _GGA_SCRATCH_CACHE:
                        break
                    old_key, old_bucket = next(
                        iter(_GGA_SCRATCH_CACHE.items()))
                    old_entry = old_bucket.pop(0)
                    _GGA_SCRATCH_BYTES -= old_entry[0]
                    if not old_bucket:
                        del _GGA_SCRATCH_CACHE[old_key]
                _GGA_SCRATCH_CACHE.setdefault(key, []).append(
                    (entry_bytes, ev, scratch))
                _GGA_SCRATCH_CACHE.move_to_end(key)
                _GGA_SCRATCH_BYTES += entry_bytes


def _radial_derivative_into(values, spacing, derivative) -> None:
    """Write radial finite difference along last axis into ``derivative``."""
    derivative[..., 0] = (values[..., 1] - values[..., 0]) / spacing[0]
    derivative[..., 1:-1] = 0.5 * (
        values[..., 2:] - values[..., :-2]) / spacing[1:-1]
    derivative[..., -1] = (values[..., -1] - values[..., -2]) / spacing[-1]


def _radial_derivative(values, spacing, xp):
    """Radial finite difference along the last axis."""
    derivative = xp.empty_like(values)
    _radial_derivative_into(values, spacing, derivative)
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
        xcc = setup.xc_correction
        by_xp = _ANG_STACK_CACHE.setdefault(xcc, {})
        cached_ang = by_xp.get(id(xp))
        if cached_ang is None:
            nangular, nangular_L, ncart = rnablaY_nLv.shape
            ang_grad_nV_L = rnablaY_nLv.transpose(0, 2, 1).reshape(
                nangular * ncart, nangular_L)
            ang_and_grad_NV_L = np.vstack((xcc.Y_nL, ang_grad_nV_L))
            cached_ang = (
                xp.asarray(ang_grad_nV_L),
                xp.asarray(ang_grad_nV_L.T.copy()),
                xp.asarray(ang_and_grad_NV_L),
                xp.asarray(ang_and_grad_NV_L.T.copy()),
            )
            by_xp[id(xp)] = cached_ang
        (self.ang_grad_nV_L, self.ang_grad_L_nV,
         self.ang_and_grad_NV_L, self.ang_and_grad_L_NV) = cached_ang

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
        if is_gpu_hyb_gga_supported(xc, self.density_sap.shape[0]):
            return partial(_evaluate_gga_hyb_gpu, xc, kernel, self.xp)
        return partial(_evaluate_gga_gpu_via_cpu, kernel)

    def _eval_grid_impl(self, D_saLq, radial_qg, radial_gq, core_sg, *,
                        tau_p_ng=None, tau_ng_p=None, tauc0_g=None,
                        out_energy_a=None, out_d_D_saLq=None,
                        out_d_tau_sap=None, scratch=None):
        xp = self.xp
        nspins, natoms, nangular_L, nradial_q = D_saLq.shape
        nradial = radial_qg.shape[1]
        nangular = self.angular_nL.shape[0]
        ncart = self.angular_gradient_nLv.shape[2]
        is_mgga = tau_p_ng is not None
        np_packed = self.density_sap.shape[-1] if is_mgga else 0

        energy_a = (out_energy_a if out_energy_a is not None
                    else xp.empty(natoms, dtype=D_saLq.dtype))
        d_D_saLq = (out_d_D_saLq if out_d_D_saLq is not None
                    else xp.empty_like(D_saLq))
        if natoms == 0 or nangular == 0 or nradial == 0:
            energy_a.fill(0.0)
            d_D_saLq.fill(0.0)
            if is_mgga:
                d_tau_sap = (out_d_tau_sap if out_d_tau_sap is not None
                             else xp.zeros((nspins, natoms, np_packed),
                                           dtype=D_saLq.dtype))
                d_tau_sap.fill(0.0)
                return energy_a, d_D_saLq, d_tau_sap
            return energy_a, d_D_saLq

        if scratch is None:
            with _lease_gga_scratch(
                    xp, nspins, natoms, nangular, nangular_L, nradial,
                    nradial_q, ncart, np_packed) as leased_scratch:
                return self._eval_grid_impl(
                    D_saLq, radial_qg, radial_gq, core_sg,
                    tau_p_ng=tau_p_ng, tau_ng_p=tau_ng_p, tauc0_g=tauc0_g,
                    out_energy_a=energy_a, out_d_D_saLq=d_D_saLq,
                    out_d_tau_sap=out_d_tau_sap, scratch=leased_scratch)

        saLg = scratch['saLg']
        saLg_LsAG = scratch['saLg_LsAG']
        derivative_LsAG = scratch['derivative_LsAG']
        dt_NVsAG = scratch['dt_NVsAG']
        rad_NsAG = scratch['rad_NsAG']
        density_sx = scratch['density_sx']
        potential_sx = scratch['potential_sx']
        sigma_xr = scratch['sigma_xr']
        sigma_derivative_xr = scratch['sigma_derivative_xr']
        energy_r = scratch['energy_r']
        d_dt_NVsAG = scratch['d_dt_NVsAG']
        d_rad_NsAG = scratch['d_rad_NsAG']
        d_deriv_LsAG = scratch['d_deriv_LsAG']
        d_saLg_LsAG = scratch['d_saLg_LsAG']
        d_saLg = scratch['d_saLg']

        _matmul_out(xp, D_saLq, radial_qg, saLg)

        use_cpu_c = (
            xp is np and _HAS_PAW_GGA_CPU and nradial >= 2
            and saLg.flags.c_contiguous and core_sg.flags.c_contiguous
            and self.radial_spacing_g.flags.c_contiguous
            and self.inverse_radius2_g.flags.c_contiguous
            and self.quadrature_ng.flags.c_contiguous)
        use_gpu_cuda = (
            xp is not np and xp is not cpupy and not cupy_is_fake
            and nradial >= 2 and hasattr(xp, 'RawKernel'))

        nNV = (1 + ncart) * nangular
        sag = nspins * natoms * nradial

        if use_cpu_c:
            _gpaw.paw_gga_radial_deriv_cpu(
                saLg, self.radial_spacing_g, saLg_LsAG, derivative_LsAG,
                core_sg)
        elif use_gpu_cuda:
            paw_gga_add_core_radial_deriv_gpu(
                saLg, core_sg, self.radial_spacing_g,
                saLg_LsAG, derivative_LsAG, xp)
        else:
            saLg[:, :, 0, :] += core_sg[:, None, :]
            saLg_LsAG[:] = _transpose(xp, saLg, (2, 0, 1, 3))
            _radial_derivative_into(
                saLg_LsAG, self.radial_spacing_g, derivative_LsAG)

        _matmul_out(
            xp, self.ang_and_grad_NV_L,
            saLg_LsAG.reshape((nangular_L, sag)),
            dt_NVsAG.reshape((nNV, sag)))
        _matmul_out(
            xp, self.angular_nL,
            derivative_LsAG.reshape((nangular_L, sag)),
            rad_NsAG.reshape((nangular, sag)))

        if is_mgga:
            tau_sang = scratch['tau_sang']
            _matmul_out(
                xp, self.density_sap, tau_p_ng,
                tau_sang.reshape((nspins, natoms, nangular * nradial)))
        else:
            tau_sang = None

        inv_r2_g = self.inverse_radius2_g
        if use_cpu_c:
            _gpaw.paw_gga_forward_cpu(
                dt_NVsAG, rad_NsAG, inv_r2_g,
                density_sx, sigma_xr, nangular, ncart,
                tau_sang if is_mgga else None,
                tauc0_g if is_mgga else None)
        elif use_gpu_cuda:
            paw_gga_forward_sigma_gpu(
                dt_NVsAG, rad_NsAG, inv_r2_g,
                density_sx, sigma_xr, nangular, ncart, xp,
                tau_sang=tau_sang if is_mgga else None,
                tauc0_g=tauc0_g if is_mgga else None)
        else:
            density_sang = _transpose(xp, dt_NVsAG[:nangular], (1, 2, 0, 3))
            tangent_sanvg = _transpose(
                xp,
                dt_NVsAG[nangular:].reshape(
                    (nangular, ncart, nspins, natoms, nradial)),
                (2, 3, 0, 1, 4))
            radial_sang = _transpose(xp, rad_NsAG, (1, 2, 0, 3))
            density_sx[:] = density_sang.reshape((nspins, -1))
            sigma_xang = sigma_xr.reshape(
                (sigma_xr.shape[0], natoms, nangular, nradial))
            if not self.spinpol:
                tangent2_sang = (tangent_sanvg * tangent_sanvg).sum(axis=-2)
                sigma_xang[0] = (radial_sang[0] * radial_sang[0] +
                                 tangent2_sang[0] * inv_r2_g)
            else:
                r_a, r_b = radial_sang[0], radial_sang[1]
                t_a, t_b = tangent_sanvg[0], tangent_sanvg[1]
                sigma_xang[0] = (r_a * r_a +
                                 (t_a * t_a).sum(axis=-2) * inv_r2_g)
                sigma_xang[1] = (r_a * r_b +
                                 (t_a * t_b).sum(axis=-2) * inv_r2_g)
                sigma_xang[2] = (r_b * r_b +
                                 (t_b * t_b).sum(axis=-2) * inv_r2_g)
            if is_mgga:
                tau_sang += tauc0_g[None, None, None, :]

        potential_sx.fill(0.0)
        sigma_derivative_xr.fill(0.0)
        energy_r.fill(0.0)
        if is_mgga:
            tau_sx = tau_sang.reshape((nspins, -1))
            tau_derivative_sx = scratch['tau_derivative_sx']
            tau_derivative_sx.fill(0.0)
            self.evaluate_xc(density_sx, potential_sx, energy_r,
                             sigma_xr, sigma_derivative_xr,
                             tau_sx, tau_derivative_sx)
            d_tau_sang = scratch['d_tau_sang']
        else:
            tau_derivative_sx = None
            d_tau_sang = None
            self.evaluate_xc(density_sx, potential_sx, energy_r,
                             sigma_xr, sigma_derivative_xr)

        if use_cpu_c:
            _gpaw.paw_gga_backward_cpu(
                energy_r, potential_sx, sigma_derivative_xr,
                self.quadrature_ng, inv_r2_g, rad_NsAG,
                dt_NVsAG, d_dt_NVsAG,
                d_rad_NsAG, energy_a, nangular, ncart,
                tau_derivative_sx, d_tau_sang)
        elif use_gpu_cuda:
            paw_gga_backward_prep_gpu(
                energy_r, potential_sx, sigma_derivative_xr,
                self.quadrature_ng, inv_r2_g, rad_NsAG,
                dt_NVsAG, d_dt_NVsAG,
                d_rad_NsAG, energy_a, nangular, ncart, xp,
                tau_deriv_sx=tau_derivative_sx, d_tau_sang=d_tau_sang)
        else:
            energy_ang = energy_r.reshape((natoms, nangular, nradial))
            energy_a[:] = (energy_ang * self.quadrature_ng).sum(axis=(-2, -1))
            quad = self.quadrature_ng[None, None, :, :]
            d_dt_NVsAG[:nangular] = _transpose(
                xp,
                potential_sx.reshape((nspins, natoms, nangular, nradial))
                * quad, (2, 0, 1, 3))
            d_sigma_xang = sigma_derivative_xr.reshape(
                (sigma_xr.shape[0], natoms, nangular, nradial)) * quad
            radial_sang = _transpose(xp, rad_NsAG, (1, 2, 0, 3))
            tangent_sanvg = _transpose(
                xp,
                dt_NVsAG[nangular:].reshape(
                    (nangular, ncart, nspins, natoms, nradial)),
                (2, 3, 0, 1, 4))
            if not self.spinpol:
                d_rad_NsAG[:] = _transpose(
                    xp,
                    2.0 * d_sigma_xang[0] * radial_sang[0],
                    (1, 0, 2))[:, None, :, :]
                d_tang = (
                    (2.0 * d_sigma_xang[0] * inv_r2_g)[:, :, None, :] *
                    tangent_sanvg[0])
                d_dt_NVsAG[nangular:] = _transpose(
                    xp, d_tang, (1, 2, 0, 3)).reshape(
                        (nangular * ncart, 1, natoms, nradial))
            else:
                d_aa = d_sigma_xang[0]
                d_ab = d_sigma_xang[1]
                d_bb = d_sigma_xang[2]
                r_a, r_b = radial_sang[0], radial_sang[1]
                t_a, t_b = tangent_sanvg[0], tangent_sanvg[1]
                d_rad0 = 2.0 * d_aa * r_a + d_ab * r_b
                d_rad1 = 2.0 * d_bb * r_b + d_ab * r_a
                d_rad_NsAG[:, 0] = _transpose(xp, d_rad0, (1, 0, 2))
                d_rad_NsAG[:, 1] = _transpose(xp, d_rad1, (1, 0, 2))
                d_aa_r2 = (d_aa * inv_r2_g)[:, :, None, :]
                d_ab_r2 = (d_ab * inv_r2_g)[:, :, None, :]
                d_bb_r2 = (d_bb * inv_r2_g)[:, :, None, :]
                d_t0 = 2.0 * d_aa_r2 * t_a + d_ab_r2 * t_b
                d_t1 = 2.0 * d_bb_r2 * t_b + d_ab_r2 * t_a
                d_dt_NVsAG[nangular:, 0] = _transpose(
                    xp, d_t0, (1, 2, 0, 3)).reshape(
                        (nangular * ncart, natoms, nradial))
                d_dt_NVsAG[nangular:, 1] = _transpose(
                    xp, d_t1, (1, 2, 0, 3)).reshape(
                        (nangular * ncart, natoms, nradial))
            if is_mgga:
                d_tau_sang[:] = tau_derivative_sx.reshape(
                    (nspins, natoms, nangular, nradial)) * quad

        _matmul_out(
            xp, self.ang_and_grad_L_NV,
            d_dt_NVsAG.reshape((nNV, sag)),
            d_saLg_LsAG.reshape((nangular_L, sag)))
        _matmul_out(
            xp, self.angular_Ln,
            d_rad_NsAG.reshape((nangular, sag)),
            d_deriv_LsAG.reshape((nangular_L, sag)))
        if use_cpu_c:
            _gpaw.paw_radial_deriv_backward_cpu(
                d_deriv_LsAG, d_saLg_LsAG, self.radial_spacing_g, d_saLg)
        elif use_gpu_cuda:
            paw_radial_deriv_backward_gpu(
                d_deriv_LsAG, d_saLg_LsAG, self.radial_spacing_g, d_saLg, xp)
        else:
            _radial_derivative_backward(
                d_deriv_LsAG, self.radial_spacing_g, d_saLg_LsAG)
            d_saLg[:] = _transpose(xp, d_saLg_LsAG, (1, 2, 0, 3))
        _matmul_out(xp, d_saLg, radial_gq, d_D_saLq)
        if is_mgga:
            d_tau_sap = (out_d_tau_sap if out_d_tau_sap is not None
                         else xp.empty((nspins, natoms, np_packed),
                                       dtype=D_saLq.dtype))
            _matmul_out(
                xp, d_tau_sang.reshape((nspins, natoms, nangular * nradial)),
                tau_ng_p, d_tau_sap)
            return energy_a, d_D_saLq, d_tau_sap
        return energy_a, d_D_saLq

    def _eval_grid_gga(self, D_saLq, radial_qg, radial_gq, core_sg,
                       out_energy_a=None, out_d_D_saLq=None, scratch=None):
        return self._eval_grid_impl(
            D_saLq, radial_qg, radial_gq, core_sg,
            out_energy_a=out_energy_a, out_d_D_saLq=out_d_D_saLq,
            scratch=scratch)

    def evaluate(self):
        if self.setup.xc_correction is None:
            return super().evaluate()

        xp = self.xp
        nspins, natoms, _ = self.density_sap.shape
        _, nradial_q, nangular_L = self.basis_pqL.shape
        nangular = self.angular_nL.shape[0]
        nradial = self.ae_radial_qg.shape[1]
        ncart = self.angular_gradient_nLv.shape[2]
        with _lease_gga_scratch(
                xp, nspins, natoms, nangular, nangular_L, nradial, nradial_q,
                ncart) as scratch:
            D_saLq = scratch['D_saLq']
            _matmul_out(
                xp, self.density_sap, self.basis_p_Lq,
                D_saLq.reshape((nspins, natoms, nangular_L * nradial_q)))

            ae_energy_a, d_D_ae = self._eval_grid_gga(
                D_saLq, self.ae_radial_qg, self.ae_radial_gq, self.nc0_sg,
                out_energy_a=scratch['energy_ae'],
                out_d_D_saLq=scratch['d_D_ae'],
                scratch=scratch)
            ps_energy_a, d_D_ps = self._eval_grid_gga(
                D_saLq, self.pseudo_radial_qg, self.pseudo_radial_gq,
                self.nct0_sg,
                out_energy_a=scratch['energy_ps'],
                out_d_D_saLq=scratch['d_D_ps'],
                scratch=scratch)

            energy_a = ae_energy_a - ps_energy_a - self.reference_energy
            d_D_ae -= d_D_ps
            _matmul_out(
                xp, d_D_ae.reshape((nspins, natoms, nangular_L * nradial_q)),
                self.basis_Lq_p, self.gradient_sap)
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


def _evaluate_gga_hyb_gpu(xc,
                          kernel,
                          xp,
                          density_sx,
                          potential_sx,
                          energy_x,
                          sigma_xr,
                          sigma_derivative_xr):
    """Evaluate supported hybrid semilocal GGA directly on GPU arrays."""
    if evaluate_hyb_gga_gpu(
            xc, energy_x, density_sx, potential_sx,
            sigma_xr, sigma_derivative_xr, xp):
        return
    _evaluate_gga_gpu_via_cpu(
        kernel, density_sx, potential_sx, energy_x,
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
