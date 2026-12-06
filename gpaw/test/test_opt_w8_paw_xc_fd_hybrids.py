from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import _gpaw
from gpaw import GPAW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.gpu import as_np, cpupy, cupy as cp, cupy_is_fake
from gpaw.mpi import serial_comm
from gpaw.new.brillouin import MonkhorstPackKPoints
from gpaw.new.pw.hybrids import Psit, PWHybridHamiltonian
from gpaw.new.xc import gpu_xc_kernels
from gpaw.new.xc.gga_xc_batch import (GGAXCCorrection, _radial_derivative,
                                      _radial_derivative_backward)
from gpaw.new.xc.mgga_xc_batch import MGGAXCCorrection
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.preconditioner import Preconditioner
from gpaw.setup import Setups, create_setup
from gpaw.xc import XC
import gpaw.new.xc.gga_xc_batch as gga_mod


def _ref_eval_grid_gga(batch: GGAXCCorrection, D_saLq, radial_qg,
                       radial_gq, core_sg):
    xp = batch.xp
    saLg = D_saLq @ radial_qg
    saLg[:, :, 0, :] += core_sg[:, None, :]
    nspins, natoms, _, nradial = saLg.shape
    nangular = batch.angular_nL.shape[0]
    ncart = batch.angular_gradient_nLv.shape[2]

    density_sang = batch.angular_nL @ saLg
    derivative_saLg = _radial_derivative(saLg, batch.radial_spacing_g, xp)
    radial_sang = batch.angular_nL @ derivative_saLg
    tangent_sanvg = (batch.ang_grad_nV_L @ saLg).reshape(
        (nspins, natoms, nangular, ncart, nradial))

    inv_r2_g = batch.inverse_radius2_g
    if not batch.spinpol:
        tangent2_sang = (tangent_sanvg * tangent_sanvg).sum(axis=-2)
        sigma_xang = radial_sang * radial_sang + tangent2_sang * inv_r2_g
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
    batch.evaluate_xc(density_sx, potential_sx, energy_r,
                      sigma_xr, sigma_derivative_xr)

    energy_ang = energy_r.reshape((natoms, nangular, nradial))
    energy_a = (energy_ang * batch.quadrature_ng).sum(axis=(-2, -1))

    quad = batch.quadrature_ng[None, None, :, :]
    d_density_sang = potential_sx.reshape(density_sang.shape) * quad
    d_sigma_xang = sigma_derivative_xr.reshape(sigma_xang.shape) * quad

    if not batch.spinpol:
        d_radial_sang = 2.0 * d_sigma_xang * radial_sang
        d_tangent_sanvg = (
            (2.0 * d_sigma_xang * inv_r2_g)[:, :, :, None, :] * tangent_sanvg)
    else:
        d_aa, d_ab, d_bb = d_sigma_xang[0], d_sigma_xang[1], d_sigma_xang[2]
        d_radial_sang = xp.empty_like(radial_sang)
        d_radial_sang[0] = 2.0 * d_aa * r_a + d_ab * r_b
        d_radial_sang[1] = 2.0 * d_bb * r_b + d_ab * r_a
        d_aa_r2 = (d_aa * inv_r2_g)[:, :, None, :]
        d_ab_r2 = (d_ab * inv_r2_g)[:, :, None, :]
        d_bb_r2 = (d_bb * inv_r2_g)[:, :, None, :]
        d_tangent_sanvg = xp.empty_like(tangent_sanvg)
        d_tangent_sanvg[0] = 2.0 * d_aa_r2 * t_a + d_ab_r2 * t_b
        d_tangent_sanvg[1] = 2.0 * d_bb_r2 * t_b + d_ab_r2 * t_a

    d_saLg = batch.angular_Ln @ d_density_sang
    d_saLg += batch.ang_grad_L_nV @ d_tangent_sanvg.reshape(
        (nspins, natoms, nangular * ncart, nradial))
    d_derivative_saLg = batch.angular_Ln @ d_radial_sang
    _radial_derivative_backward(
        d_derivative_saLg, batch.radial_spacing_g, d_saLg)
    d_D_saLq = d_saLg @ radial_gq
    return energy_a, d_D_saLq


def _make_fake_paw_batch(cls, symbol: str, xc_name: str, nspins: int,
                         natoms: int, xp, seed: int = 17):
    setup = create_setup(symbol, xc=xc_name)
    xc = XC(xc_name)
    functional = SimpleNamespace(name=xc_name, xc=xc, type=xc.type)
    ni = setup.ni
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((nspins, natoms, ni, ni)) * 0.25
    D_saii_np = np.einsum('saik,sajk->saij', A, A)
    # Symmetrize and keep positive definite
    D_saii_np = 0.5 * (D_saii_np + D_saii_np.swapaxes(-1, -2))
    D_saii_flat = xp.asarray(D_saii_np.reshape(nspins, natoms * ni * ni))
    myindices = [(a, a * ni * ni, (a + 1) * ni * ni) for a in range(natoms)]
    D_asii = SimpleNamespace(
        data=D_saii_flat,
        mydims=(nspins,),
        layout=SimpleNamespace(xp=xp, myindices=myindices),
    )
    V_aL = {
        a: xp.asarray(rng.standard_normal(setup.Delta_pL.shape[1]) * 0.05)
        for a in range(natoms)
    }
    setups = {a: setup for a in range(natoms)}
    batch = cls(list(range(natoms)), D_asii, V_aL, setups, functional)
    return batch


@pytest.mark.parametrize('natoms', [1, 4])
@pytest.mark.parametrize('nspins', [1, 2])
@pytest.mark.parametrize('symbol', ['H', 'Fe'])
def test_w8_paw_gga_exact_parity_and_fd_gradient(
        natoms, nspins, symbol, monkeypatch):
    xp = cp if cp is not np and not cupy_is_fake else np
    batch = _make_fake_paw_batch(GGAXCCorrection, symbol, 'PBE', nspins,
                                 natoms, xp, seed=10 + natoms + nspins)

    # Reference pure-Python evaluation
    D_saLq = (batch.density_sap @ batch.basis_p_Lq).reshape(
        (nspins, natoms, batch.basis_pqL.shape[2], batch.basis_pqL.shape[1]))
    e_ae_ref, d_ae_ref = _ref_eval_grid_gga(
        batch, D_saLq, batch.ae_radial_qg, batch.ae_radial_gq, batch.nc0_sg)
    e_ps_ref, d_ps_ref = _ref_eval_grid_gga(
        batch, D_saLq, batch.pseudo_radial_qg, batch.pseudo_radial_gq,
        batch.nct0_sg)
    e_ref = as_np(e_ae_ref - e_ps_ref - batch.reference_energy)
    g_ref = as_np((d_ae_ref - d_ps_ref).reshape(
        (nspins, natoms, -1)) @ batch.basis_Lq_p)

    # Optimized evaluation (called twice to test scratch reuse)
    e_opt1, g_opt1 = batch.evaluate()
    e_opt2, g_opt2 = batch.evaluate()
    assert np.allclose(as_np(e_opt1), e_ref, rtol=1e-13, atol=1e-13)
    assert np.allclose(as_np(g_opt1), g_ref, rtol=1e-13, atol=1e-13)
    assert np.allclose(as_np(e_opt2), e_ref, rtol=1e-13, atol=1e-13)
    assert np.allclose(as_np(g_opt2), g_ref, rtol=1e-13, atol=1e-13)

    # Also verify pure-Python fallback path when C++ helpers are disabled
    if xp is np:
        monkeypatch.setattr(gga_mod, '_HAS_PAW_GGA_CPU', False)
        e_fb, g_fb = batch.evaluate()
        assert np.allclose(e_fb, e_ref, rtol=1e-13, atol=1e-13)
        assert np.allclose(g_fb, g_ref, rtol=1e-13, atol=1e-13)
        monkeypatch.undo()

    # Finite-difference check: E_xc(D + eps dD) - E_xc(D - eps dD) vs grad
    rng = np.random.default_rng(99)
    dD = xp.asarray(rng.standard_normal(batch.density_sap.shape) * 1e-2)
    D0 = batch.density_sap.copy()
    eps = 1e-5
    batch.density_sap = D0 + eps * dD
    e_p, _ = batch.evaluate()
    e_p_tot = float(as_np(e_p).sum())
    batch.density_sap = D0 - eps * dD
    e_m, _ = batch.evaluate()
    e_m_tot = float(as_np(e_m).sum())
    batch.density_sap = D0
    fd_deriv = (e_p_tot - e_m_tot) / (2.0 * eps)
    an_deriv = float(np.sum(as_np(g_opt1) * as_np(dD)))
    assert abs(fd_deriv - an_deriv) < 1e-7 * max(1.0, abs(an_deriv))


@pytest.mark.parametrize('natoms', [1, 3])
@pytest.mark.parametrize('nspins', [1, 2])
def test_w8_paw_mgga_exact_parity_and_fd_gradient(natoms, nspins, monkeypatch):
    xp = cp if cp is not np and not cupy_is_fake else np
    batch = _make_fake_paw_batch(MGGAXCCorrection, 'Si', 'SCAN', nspins,
                                 natoms, xp, seed=42 + natoms + nspins)
    e_opt1, g_opt1 = batch.evaluate()
    e_opt1_np = as_np(e_opt1).copy()
    g_opt1_np = as_np(g_opt1).copy()

    # Compare against pure-Python fallback path
    if xp is np:
        monkeypatch.setattr(gga_mod, '_HAS_PAW_GGA_CPU', False)
        e_fb, g_fb = batch.evaluate()
        assert np.allclose(e_fb, e_opt1_np, rtol=1e-12, atol=1e-12)
        assert np.allclose(g_fb, g_opt1_np, rtol=1e-13, atol=1e-13)
        monkeypatch.undo()

    # Finite-difference check of total E_xc vs gradient_sap
    rng = np.random.default_rng(77)
    dD = xp.asarray(rng.standard_normal(batch.density_sap.shape) * 1e-2)
    D0 = batch.density_sap.copy()
    eps = 1e-5
    batch.density_sap = D0 + eps * dD
    e_p, _ = batch.evaluate()
    e_p_tot = float(as_np(e_p).sum())
    batch.density_sap = D0 - eps * dD
    e_m, _ = batch.evaluate()
    e_m_tot = float(as_np(e_m).sum())
    batch.density_sap = D0
    fd_deriv = (e_p_tot - e_m_tot) / (2.0 * eps)
    an_deriv = float(np.sum(g_opt1_np * as_np(dD)))
    assert abs(fd_deriv - an_deriv) < 1e-6 * max(1.0, abs(an_deriv))


@pytest.mark.parametrize('nG', [2, 3, 4, 15])
@pytest.mark.parametrize('nspins', [1, 2])
def test_w8_paw_cpp_kernels_edge_nradial_and_additive_bwd(nG, nspins):
    rng = np.random.default_rng(123 + nG + nspins)
    natoms, nL, nN, nC = 2, 4, 6, 3
    saLg = rng.standard_normal((nspins, natoms, nL, nG))
    core_sg = rng.standard_normal((nspins, nG))
    dr_g = rng.uniform(0.05, 0.2, size=nG)
    inv_r2_g = np.zeros(nG)
    inv_r2_g[1:] = 1.0 / (np.arange(1, nG) * 0.1) ** 2
    quad_ng = rng.uniform(0.01, 0.5, size=(nN, nG))

    # Forward radial deriv + core
    saLg_ref = saLg.copy()
    saLg_ref[:, :, 0, :] += core_sg[:, None, :]
    deriv_ref = _radial_derivative(saLg_ref, dr_g, np)

    saLg_LsAG = np.empty((nL, nspins, natoms, nG))
    deriv_c = np.empty((nL, nspins, natoms, nG))
    _gpaw.paw_gga_radial_deriv_cpu(saLg, dr_g, saLg_LsAG, deriv_c, core_sg)
    assert np.allclose(saLg_LsAG, saLg_ref.transpose(2, 0, 1, 3),
                       rtol=1e-14, atol=1e-14)
    assert np.allclose(deriv_c, deriv_ref.transpose(2, 0, 1, 3),
                       rtol=1e-14, atol=1e-14)

    # Backward radial deriv (must combine d_saLg_LsAG + adjoint(d_deriv))
    d_deriv = rng.standard_normal((nL, nspins, natoms, nG))
    init = rng.standard_normal((nL, nspins, natoms, nG))
    d_saLg_ref = init.copy()
    _radial_derivative_backward(d_deriv, dr_g, d_saLg_ref)

    d_saLg_c = np.empty((nspins, natoms, nL, nG))
    _gpaw.paw_radial_deriv_backward_cpu(d_deriv, init, dr_g, d_saLg_c)
    assert np.allclose(d_saLg_c, d_saLg_ref.transpose(1, 2, 0, 3),
                       rtol=1e-14, atol=1e-14)

    # Forward/backward sigma kernels
    dt = rng.standard_normal(((1 + nC) * nN, nspins, natoms, nG))
    rad = rng.standard_normal((nN, nspins, natoms, nG))
    dens_sx = np.empty((nspins, natoms * nN * nG))
    nsig = 1 if nspins == 1 else 3
    sig_xr = np.empty((nsig, natoms * nN * nG))
    _gpaw.paw_gga_forward_cpu(dt, rad, inv_r2_g, dens_sx, sig_xr, nN, nC)

    assert np.allclose(dens_sx.reshape(nspins, natoms, nN, nG),
                       dt[:nN].transpose(1, 2, 0, 3), rtol=1e-15, atol=1e-15)
    tang = dt[nN:].reshape(nN, nC, nspins, natoms, nG).transpose(
        2, 3, 0, 1, 4)
    rad_sang = rad.transpose(1, 2, 0, 3)
    if nspins == 1:
        sig_ref = (rad_sang * rad_sang +
                   (tang * tang).sum(axis=-2) * inv_r2_g).reshape(1, -1)
    else:
        sig_ref = np.stack((
            rad_sang[0] * rad_sang[0] +
            (tang[0] * tang[0]).sum(-2) * inv_r2_g,
            rad_sang[0] * rad_sang[1] +
            (tang[0] * tang[1]).sum(-2) * inv_r2_g,
            rad_sang[1] * rad_sang[1] +
            (tang[1] * tang[1]).sum(-2) * inv_r2_g,
        ), axis=0).reshape(3, -1)
    assert np.allclose(sig_xr, sig_ref, rtol=1e-14, atol=1e-14)

    enr = rng.standard_normal(natoms * nN * nG)
    pot = rng.standard_normal((nspins, natoms * nN * nG))
    dsig = rng.standard_normal((nsig, natoms * nN * nG))
    ddt = np.empty_like(dt)
    drad = np.empty_like(rad)
    ena = np.empty(natoms)
    _gpaw.paw_gga_backward_cpu(
        enr, pot, dsig, quad_ng, inv_r2_g, rad, dt, ddt, drad, ena, nN, nC)
    ena_ref = (enr.reshape(natoms, nN, nG) * quad_ng).sum(axis=(-2, -1))
    assert np.allclose(ena, ena_ref, rtol=1e-14, atol=1e-14)
    assert np.allclose(
        ddt[:nN].transpose(1, 2, 0, 3),
        pot.reshape(nspins, natoms, nN, nG) * quad_ng[None, None, :, :],
        rtol=1e-14, atol=1e-14)


def test_w8_paw_gpu_rawkernel_dispatch_contract():
    launched = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __call__(self, grid, block, args):
            launched.append((self.name, grid, block, args))

    class _FakeXP:
        @staticmethod
        def RawKernel(code, name):
            assert name in code
            return _FakeKernel(name)

    saLg = np.zeros((2, 3, 9, 20))
    saLg_LsAG = np.zeros((9, 2, 3, 20))
    deriv_LsAG = np.zeros((9, 2, 3, 20))
    core_sg = np.zeros((2, 20))
    dr_g = np.ones(20)
    gpu_xc_kernels.paw_gga_add_core_radial_deriv_gpu(
        saLg, core_sg, dr_g, saLg_LsAG, deriv_LsAG, _FakeXP)

    dt = np.zeros((4 * 10, 2, 3, 20))
    rad = np.zeros((10, 2, 3, 20))
    ir2 = np.zeros(20)
    dens = np.zeros((2, 3 * 10 * 20))
    sig = np.zeros((3, 3 * 10 * 20))
    gpu_xc_kernels.paw_gga_forward_sigma_gpu(
        dt, rad, ir2, dens, sig, 10, 3, _FakeXP)

    enr = np.zeros(3 * 10 * 20)
    pot = np.zeros_like(dens)
    dsig = np.zeros_like(sig)
    quad = np.zeros((10, 20))
    ddt = np.zeros_like(dt)
    drad = np.zeros_like(rad)
    ena = np.ones(3)
    gpu_xc_kernels.paw_gga_backward_prep_gpu(
        enr, pot, dsig, quad, ir2, rad, dt, ddt, drad, ena, 10, 3, _FakeXP)
    assert np.all(ena == 0.0)

    dsaLg = np.zeros_like(saLg)
    gpu_xc_kernels.paw_radial_deriv_backward_gpu(
        deriv_LsAG, saLg_LsAG, dr_g, dsaLg, _FakeXP)

    names = [item[0] for item in launched]
    assert names == [
        'gpaw_paw_add_core_radial_deriv_f64',
        'gpaw_paw_gga_forward_sigma_f64',
        'gpaw_paw_gga_backward_prep_f64',
        'gpaw_paw_radial_deriv_backward_f64',
    ]


def _ref_fd_apply(coefs, offsets_xyz, arr, vt, phases=None):
    """Exact pure-NumPy 3D periodic/zero-BC FD stencil reference."""
    single = arr.ndim == 3
    if single:
        arr = arr[np.newaxis]
    nb, n0, n1, n2 = arr.shape
    out = np.zeros_like(arr)
    for b in range(nb):
        for c, (ox, oy, oz) in zip(coefs, offsets_xyz):
            for i0 in range(n0):
                j0 = i0 + ox
                p0 = 1.0
                if j0 < 0:
                    j0 += n0
                    p0 = phases[0, 1] if phases is not None else 1.0
                elif j0 >= n0:
                    j0 -= n0
                    p0 = phases[0, 0] if phases is not None else 1.0
                for i1 in range(n1):
                    j1 = i1 + oy
                    p1 = 1.0
                    if j1 < 0:
                        j1 += n1
                        p1 = phases[1, 1] if phases is not None else 1.0
                    elif j1 >= n1:
                        j1 -= n1
                        p1 = phases[1, 0] if phases is not None else 1.0
                    for i2 in range(n2):
                        j2 = i2 + oz
                        p2 = 1.0
                        if j2 < 0:
                            j2 += n2
                            p2 = phases[2, 1] if phases is not None else 1.0
                        elif j2 >= n2:
                            j2 -= n2
                            p2 = phases[2, 0] if phases is not None else 1.0
                        out[b, i0, i1, i2] += (
                            c * p0 * p1 * p2 * arr[b, j0, j1, j2])
        if vt is not None:
            out[b] += vt * arr[b]
    return out[0] if single else out


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('nn', [1, 3])
@pytest.mark.parametrize('size', [(14, 14, 14), (24, 24, 12), (8, 8, 8)])
@pytest.mark.parametrize('with_vt', [False, True])
@pytest.mark.parametrize('ortho', [True, False])
def test_w8_fd_operator_interior_split_parity(
        mpi, dtype, nn, size, with_vt, ortho):
    from gpaw.fd_operators import Laplace

    if ortho:
        cell = np.diag([5.0, 5.5, 6.0])
    else:
        cell = np.array([[5.0, 1.2, 0.0],
                         [0.4, 5.2, 0.8],
                         [0.0, 0.5, 5.6]])
    gd = GridDescriptor(size, cell, pbc_c=(True, True, True), comm=mpi.comm)
    # Build global reference operator on comm=serial_comm for small tests
    gd_ser = (GridDescriptor(size, cell, pbc_c=(True, True, True),
                             comm=serial_comm)
              if mpi.comm.size > 1 else gd)
    lap_ser = Laplace(gd_ser, -0.5, nn, dtype)
    lap = Laplace(gd, -0.5, nn, dtype)

    rng = np.random.default_rng(314 + nn + sum(size))
    nb = 5
    arr_glob = rng.standard_normal((nb, *size))
    if dtype is complex:
        arr_glob = arr_glob + 1j * rng.standard_normal((nb, *size))
        kpt_c = np.array([0.15, 0.23, -0.31])
        phases_ser = np.exp(2j * np.pi * gd_ser.sdisp_cd * kpt_c[:, None])
        phases_loc = np.exp(2j * np.pi * gd.sdisp_cd * kpt_c[:, None])
    else:
        phases_ser = np.ones((3, 2), dtype=complex)
        phases_loc = phases_ser
    vt_glob = rng.standard_normal(size) if with_vt else None

    # Exact serial reference via _ref_fd_apply on small grid
    if mpi.comm.rank == 0 and np.prod(size) <= 3000:
        ref_direct = _ref_fd_apply(
            lap_ser.coef_p, lap_ser.offset_pc, arr_glob, vt_glob,
            phases_ser if dtype is complex else None)
    else:
        ref_direct = None

    # Local slices
    beg = gd.beg_c
    end = gd.end_c
    arr_loc = np.ascontiguousarray(
        arr_glob[:, beg[0]:end[0], beg[1]:end[1], beg[2]:end[2]])
    out_loc = np.empty_like(arr_loc)
    vt_loc = (np.ascontiguousarray(
        vt_glob[beg[0]:end[0], beg[1]:end[1], beg[2]:end[2]])
        if with_vt else None)

    lap.operator.apply(
        arr_loc, out_loc,
        phases_loc if dtype is complex else None,
        vt_loc)

    if mpi.comm.size == 1 and ref_direct is not None:
        assert np.allclose(out_loc, ref_direct, rtol=1e-13, atol=1e-13)

    # Also test in-place aliasing fallback (in is out)
    inplace = arr_loc.copy()
    lap.operator.apply(
        inplace, inplace,
        phases_loc if dtype is complex else None,
        vt_loc)
    assert np.allclose(inplace, out_loc, rtol=1e-13, atol=1e-13)

    # Gather distributed output and compare with serial Laplace
    out_ser = np.empty_like(arr_glob)
    lap_ser.operator.apply(
        arr_glob, out_ser,
        phases_ser if dtype is complex else None,
        vt_glob)
    ref_slice = out_ser[:, beg[0]:end[0], beg[1]:end[1], beg[2]:end[2]]
    assert np.allclose(out_loc, ref_slice, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('fp32', [False, True])
@pytest.mark.parametrize('dtype', [float, complex])
def test_w8_fd_preconditioner_parity(mpi, fp32, dtype):
    from gpaw.fd_operators import Laplace

    gd = GridDescriptor((16, 16, 16), (6.0, 6.0, 6.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin = Laplace(gd, -0.5, 3, dtype)
    pc = Preconditioner(gd, kin, dtype=dtype, block=4, fp32=fp32)
    rng = np.random.default_rng(77 + int(fp32))
    res = rng.standard_normal((3, *gd.n_c))
    if dtype is complex:
        res = res + 1j * rng.standard_normal((3, *gd.n_c))
        kpt_c = np.array([0.1, 0.2, 0.0])
        phases = np.exp(2j * np.pi * gd.sdisp_cd * kpt_c[:, None])
    else:
        phases = np.ones((3, 2), dtype=complex)
    out = pc(res, phases=phases)
    assert out.shape == res.shape
    assert np.all(np.isfinite(out))

    # Compare against pure-Python Preconditioner (use_c_precond=False)
    pc_ref = Preconditioner(gd, kin, dtype=dtype, block=4, fp32=False)
    pc_ref.use_c_precond = False
    out_ref = pc_ref(res, phases=phases)
    tol = 1e-5 if fp32 else 1e-12
    assert np.allclose(out, out_ref, rtol=tol, atol=tol)


def test_w8_mpi_fd_gga_mgga_and_pw_hse06_scf(mpi):
    # Test FD GGA (spinpol) & MGGA and PW HSE06 under MPI-4 / serial
    si = bulk('Si', 'diamond', a=5.43)
    atoms_gga = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.75]],
                      cell=[5.0, 5.0, 5.5], pbc=True)
    atoms_gga.set_initial_magnetic_moments([0.5, -0.5])

    calc_gga = GPAW(
        mode='fd',
        xc='PBE',
        h=0.3,
        kpts=(2, 1, 1),
        spinpol=True,
        convergence={'density': 1e-5},
        communicator=mpi.comm,
        txt=None)
    atoms_gga.calc = calc_gga
    e_gga = atoms_gga.get_potential_energy()
    assert np.isfinite(e_gga)

    calc_mgga = GPAW(
        mode='fd',
        xc='SCAN',
        h=0.3,
        kpts=(2, 1, 1),
        convergence={'density': 1e-5},
        communicator=mpi.comm,
        txt=None)
    si_mgga = si.copy()
    si_mgga.calc = calc_mgga
    e_mgga = si_mgga.get_potential_energy()
    assert np.isfinite(e_mgga)

    calc_hse = GPAW(
        mode={'name': 'pw', 'ecut': 250},
        xc='HSE06',
        kpts=(2, 1, 1),
        convergence={'density': 1e-5},
        communicator=mpi.comm,
        txt=None)
    si_hse = si.copy()
    si_hse.calc = calc_hse
    e_hse = si_hse.get_potential_energy()
    assert np.isfinite(e_hse)


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('need_potential', [True, False])
def test_w8_apply3_device_energy_accum_parity(dtype, need_potential):
    symbols = [14, 14]
    natoms = len(symbols)
    is_real = (dtype is float)
    grid = UGDesc.from_cell_and_grid_spacing(
        [5.4, 5.4, 5.4, 90, 90, 90], 0.4, dtype=dtype, comm=serial_comm)
    kpt = [0.0, 0.0, 0.0] if is_real else [0.25, 0.0, 0.0]
    pw = PWDesc(cell=grid.cell, ecut=grid.ekin_max() * 0.7,
                kpt=kpt, dtype=dtype, comm=serial_comm)
    rng = np.random.default_rng(808 + int(is_real))
    relpos_ac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    xc = SimpleNamespace(exx_fraction=0.25, exx_omega=0.11, exx_yukawa=False)
    setups = Setups(symbols, 'paw', {}, 'LDA', world=serial_comm)
    bz = MonkhorstPackKPoints(np.array([1 if is_real else 2, 1, 1]))
    ham_np = PWHybridHamiltonian(
        grid, pw, xc, setups, relpos_ac, log=None,
        bz=bz, kpt_comm=serial_comm, band_comm=serial_comm, comm=serial_comm)
    ham_np.nbzk = 1 if is_real else 2

    n1, n2 = 3, 5
    atomdist = AtomDistribution.from_number_of_atoms(natoms, serial_comm)
    layout = AtomArraysLayout([s.ni for s in setups], atomdist=atomdist,
                              dtype=dtype)
    ut1 = grid.empty(n1)
    ut2 = grid.empty(n2)
    P1 = layout.empty(n1)
    P2 = layout.empty(n2)
    for arr in (ut1.data, ut2.data, P1.data, P2.data):
        if is_real:
            arr[:] = rng.normal(size=arr.shape)
        else:
            arr[:] = rng.normal(size=arr.shape) + 1j * rng.normal(
                size=arr.shape)
    f1_n = np.array([1.0, 0.5, 0.0])
    # Include an empty tail tile to exercise all-zero f2_n tile path
    f2_n = np.array([1.0, 0.5, 0.0, 0.0, 0.0])
    Q1_aniL = {
        a: np.einsum('ijL, nj -> niL', setups[a].Delta_iiL,
                     P1[a] if is_real else P1[a].conj())
        for a in range(natoms)}
    psit1 = Psit(ut_nR=ut1, P_ani=P1, f_n=f1_n,
                 kpt_c=np.array(kpt), Q_aniL=Q1_aniL, spin=0)
    v_G = 1.0 / (0.1 + pw.ekin_G)
    H_np = pw.zeros(n2)
    V2_np = P2.new()
    V2_np.data[:] = 0.0
    e_np = ham_np._apply3(
        pw, v_G, psit1, ut2, P2, H_np, V2_np, f2_n,
        calculate_energy=True, F1_av=None, w=1.0,
        need_potential=need_potential, weight_k1=1.0)

    # Now test with xp = cpupy (or real CuPy if available)
    xp = cp if cp is not np and not cupy_is_fake else cpupy
    ham_xp = PWHybridHamiltonian(
        grid, pw, xc, setups, relpos_ac, log=None,
        bz=bz, kpt_comm=serial_comm, band_comm=serial_comm,
        comm=serial_comm, xp=xp)
    ham_xp.nbzk = ham_np.nbzk
    layout_xp = AtomArraysLayout([s.ni for s in setups], atomdist=atomdist,
                                 dtype=dtype, xp=xp)
    ut1_xp = grid.empty(n1, xp=xp)
    ut2_xp = grid.empty(n2, xp=xp)
    P1_xp = layout_xp.empty(n1)
    P2_xp = layout_xp.empty(n2)
    ut1_xp.data[:] = xp.asarray(ut1.data)
    ut2_xp.data[:] = xp.asarray(ut2.data)
    P1_xp.data[:] = xp.asarray(P1.data)
    P2_xp.data[:] = xp.asarray(P2.data)
    Q1_xp = {a: xp.asarray(v) for a, v in Q1_aniL.items()}
    psit1_xp = Psit(ut_nR=ut1_xp, P_ani=P1_xp, f_n=f1_n,
                    kpt_c=np.array(kpt), Q_aniL=Q1_xp, spin=0)
    H_xp = pw.zeros(n2, xp=xp)
    V2_xp = P2_xp.new()
    V2_xp.data[:] = 0.0
    e_xp = ham_xp._apply3(
        pw, xp.asarray(v_G), psit1_xp, ut2_xp, P2_xp, H_xp, V2_xp, f2_n,
        calculate_energy=True, F1_av=None, w=1.0,
        need_potential=need_potential, weight_k1=1.0)

    assert e_xp == pytest.approx(e_np, abs=1e-13, rel=1e-13)
    if need_potential:
        assert np.allclose(as_np(H_xp.data), H_np.data, atol=1e-13, rtol=1e-13)
        assert np.allclose(as_np(V2_xp.data), V2_np.data,
                           atol=1e-13, rtol=1e-13)
    else:
        assert np.all(as_np(H_xp.data) == 0.0)
        assert np.all(as_np(V2_xp.data) == 0.0)


def test_w8_paw_cpp_overlap_rejection_and_fd_shifted_overlap():
    """Audit regression: overlap guard & FD shifted-band partial overlap."""
    import _gpaw
    from gpaw.fd_operators import Laplace

    # 1. C++ PAW-XC kernels must reject overlapping buffers
    dt = np.ones((8, 1, 2, 4), dtype=float)
    rad = np.ones((2, 1, 2, 4), dtype=float)
    ir2 = np.ones(4, dtype=float)
    # Overlap sig with dens via slice of same underlying storage
    buf = np.zeros((2, 16), dtype=float)
    dens_alias = buf[0:1]
    sig_alias = buf[0:1]
    with pytest.raises(ValueError, match='Overlapping buffers'):
        _gpaw.paw_gga_forward_cpu(
            dt, rad, ir2, dens_alias, sig_alias, 2, 3, None, None)

    # 2. FD Operator.apply shifted-band overlap must match out-of-place
    if serial_comm.size == 1:
        gd = GridDescriptor([16, 16, 16], [8.0, 8.0, 8.0],
                            pbc_c=True, comm=serial_comm)
        op = Laplace(gd, scale=-0.5, n=3, dtype=float)
        rng = np.random.default_rng(77)
        nb = 6
        base = rng.normal(size=(nb + 1, *gd.n_c))
        ref_in = base[:-1].copy()
        ref_out = np.empty_like(ref_in)
        op.apply(ref_in, ref_out)

        work = base.copy()
        op.apply(work[:-1], work[1:])
        np.testing.assert_allclose(work[1:], ref_out, atol=1e-13, rtol=1e-13)
