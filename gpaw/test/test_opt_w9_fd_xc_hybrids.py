"""Wave 9C tests: GPU hybrid GGA XC, hybrids real-space accumulation & MPI,
FD move LFC cache, MGGA create_kinetic / tau-view / RawModule, and fused CPU
FD preconditioner epilogue."""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from gpaw.core import UGDesc
from gpaw.dft import GPAW
from gpaw.fd_operators import Laplace
from gpaw.gpu import as_np, cupy_is_fake
from gpaw.new.pwfd.move_wfs import move_wave_functions
from gpaw.new.xc.gpu_xc_kernels import (
    _get_gpu_hyb_gga_kernels,
    _get_paw_gga_gpu_kernels,
    _hyb_gga_reference,
    evaluate_hyb_gga_gpu,
    is_gpu_hyb_gga_supported,
)
from gpaw.preconditioner import Preconditioner, _get_gpu_precond_kernels
from gpaw.setup import create_setup
from gpaw.xc import XC
from gpaw.xc.libxc import LibXC
from gpaw.xc.mgga import create_kinetic


def _create_kinetic_ref(xcc, ny, phi_jg, tau_ypg):
    """Unvectorized reference implementation of gpaw.xc.mgga.create_kinetic."""
    nj = len(phi_jg)
    dphidr_jg = np.zeros(np.shape(phi_jg))
    for j in range(nj):
        xcc.rgd.derivative(phi_jg[j], dphidr_jg[j])

    for y in range(ny):
        i1 = 0
        p = 0
        Y_L = xcc.Y_nL[y]
        for j1, _l1, L1 in xcc.jlL:
            for j2, _l2, L2 in xcc.jlL[i1:]:
                tau_ypg[y, p, :] += (Y_L[L1] * Y_L[L2]
                                     * dphidr_jg[j1] * dphidr_jg[j2])
                p += 1
            i1 += 1

    for y in range(ny):
        i1 = 0
        p = 0
        rnablaY_Lv = xcc.rnablaY_nLv[y, :xcc.Lmax]
        Ax_L = rnablaY_Lv[:, 0]
        Ay_L = rnablaY_Lv[:, 1]
        Az_L = rnablaY_Lv[:, 2]
        for j1, _l1, L1 in xcc.jlL:
            for j2, _l2, L2 in xcc.jlL[i1:]:
                temp = (Ax_L[L1] * Ax_L[L2] + Ay_L[L1] * Ay_L[L2]
                        + Az_L[L1] * Az_L[L2]) * phi_jg[j1] * phi_jg[j2]
                temp[1:] /= xcc.rgd.r_g[1:]**2
                temp[0] = temp[1]
                tau_ypg[y, p, :] += temp
                p += 1
            i1 += 1
    tau_ypg *= 0.5


@pytest.mark.parametrize('xcname,mode,beta,omega_pbe', [
    ('HYB_GGA_XC_HSE06', 1, 0.25, 0.11),
    ('HYB_GGA_XC_HSE03', 1, 0.25, 0.18898815748423098),
    ('HYB_GGA_XC_PBEH', 0, 0.25, 0.0),
])
@pytest.mark.parametrize('nspins', [1, 2])
def test_w9_hyb_gga_xc_libxc_parity(xcname, mode, beta, omega_pbe, nspins):
    """Exact parity between our GPU hybrid GGA math and LibXC 7.0."""
    rng = np.random.default_rng(2026 + nspins)
    ng = 128
    n = np.exp(rng.uniform(-16.0, 5.0, size=(nspins, ng)))
    if nspins == 1:
        kf = (3.0 * np.pi**2 * n[0])**(1.0 / 3.0)
        s_val = np.exp(rng.uniform(-5.0, 3.0, size=ng))
        sig = ((2.0 * kf * n[0] * s_val)**2)[None, :]
        # Include exact edge cases: zero sigma, tiny density, large s, large w
        n[0, 0] = 1e-12
        sig[0, 0] = 0.0
        n[0, 1] = 1.0
        sig[0, 1] = 0.0
        n[0, 2] = 1e-9
        sig[0, 2] = 1e-10
    else:
        g0 = rng.normal(size=(3, ng)) * n[0] * np.exp(
            rng.uniform(-3.0, 1.5, size=ng))
        g1 = rng.normal(size=(3, ng)) * n[1] * np.exp(
            rng.uniform(-3.0, 1.5, size=ng))
        sig = np.vstack([
            (g0 * g0).sum(0),
            (g0 * g1).sum(0),
            (g1 * g1).sum(0),
        ])
        n[0, 0], n[1, 0] = 2.0, 1e-12
        n[0, 1], n[1, 1] = 1e-12, 1e-12
        sig[:, 1] = 0.0

    kernel = LibXC(xcname)
    e_ref = np.zeros(ng, dtype=np.float64)
    v_ref = np.zeros_like(n)
    ds_ref = np.zeros_like(sig)
    kernel.calculate(e_ref, n, v_ref, sig, ds_ref)

    e_my, v_my, ds_my = _hyb_gga_reference(mode, beta, omega_pbe, n, sig)

    np.testing.assert_allclose(e_my, e_ref, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(v_my, v_ref, rtol=1e-6, atol=1e-9)
    # LibXC's Maple-generated GGA_X_WPBEH suffers cancellation in dedsigma
    # for ultra-small s (s < 1e-5) or sigma == 0; compare dedsigma where
    # s >= 1e-5 and separately verify our smooth finite limit at sigma == 0.
    if nspins == 1:
        kf_chk = (3.0 * np.pi**2 * np.maximum(n[0], 1e-10))**(1.0 / 3.0)
        s_chk = np.sqrt(np.maximum(sig[0], 0.0)) / (
            2.0 * kf_chk * np.maximum(n[0], 1e-10))
        mask = (sig[0] > 0.0) & (s_chk >= 1e-5)
        np.testing.assert_allclose(
            ds_my[0, mask], ds_ref[0, mask], rtol=1e-6, atol=1e-9)
        # Verify smooth analytic limit as sigma -> 0 at n=1.0
        _, _, ds_lim = _hyb_gga_reference(
            mode, beta, omega_pbe, np.array([[1.0]]), np.array([[1e-10]]))
        np.testing.assert_allclose(ds_my[0, 1], ds_lim[0, 0], rtol=1e-7)
    else:
        n_cl = np.maximum(n, 1e-10)
        kf0 = (3.0 * np.pi**2 * (2.0 * n_cl[0]))**(1.0 / 3.0)
        kf1 = (3.0 * np.pi**2 * (2.0 * n_cl[1]))**(1.0 / 3.0)
        s0 = np.sqrt(np.maximum(sig[0], 0.0)) / (2.0 * kf0 * n_cl[0])
        s1 = np.sqrt(np.maximum(sig[2], 0.0)) / (2.0 * kf1 * n_cl[1])
        mask = (sig[0] > 0.0) & (sig[2] > 0.0) & (s0 >= 1e-4) & (s1 >= 1e-4)
        np.testing.assert_allclose(
            ds_my[:, mask], ds_ref[:, mask], rtol=1e-6, atol=1e-9)


def test_w9_hyb_gga_support_and_rawmodule_compilation():
    """Verify hybrid GGA GPU dispatch and single-RawModule compilation."""
    for name in ('HSE06', 'HSE03', 'PBE0'):
        hyb = XC(name)
        assert is_gpu_hyb_gga_supported(hyb.xc, 1)
        assert is_gpu_hyb_gga_supported(hyb.xc, 2)
        assert not is_gpu_hyb_gga_supported(hyb.xc, 3)

    assert not is_gpu_hyb_gga_supported(XC('PBE'), 1)
    assert not is_gpu_hyb_gga_supported(XC('B3LYP').xc, 1)
    assert not is_gpu_hyb_gga_supported(XC('SCAN'), 1)

    class _MockModule:
        def __init__(self, code):
            self.code = code

        def get_function(self, name):
            def _fn(grid, block, args):
                launches.append((name, grid, block, args))
            return _fn

    class _MockXP:
        def __init__(self):
            self.module_compiles = 0

        def RawModule(self, code):
            self.module_compiles += 1
            return _MockModule(code)

        def ElementwiseKernel(self, *args, **kwargs):
            return ('ew', args, kwargs)

    launches = []
    mock_xp = _MockXP()

    # PAW GGA kernels: 4 functions, 1 RawModule compilation!
    paw_ks = _get_paw_gga_gpu_kernels(mock_xp)
    assert len(paw_ks) == 4
    assert mock_xp.module_compiles == 1
    assert _get_paw_gga_gpu_kernels(mock_xp) is paw_ks
    assert mock_xp.module_compiles == 1

    # Hybrid GGA kernels: 2 functions (nspins=1,2), 1 RawModule compilation!
    hyb_ks = _get_gpu_hyb_gga_kernels(mock_xp)
    assert len(hyb_ks) == 2
    assert mock_xp.module_compiles == 2
    hse = XC('HSE06').xc
    e_r = np.zeros((4, 4), dtype=np.float64)
    n_sr = np.ones((1, 4, 4), dtype=np.float64)
    v_sr = np.zeros_like(n_sr)
    s_xr = np.ones((1, 4, 4), dtype=np.float64)
    ds_xr = np.zeros_like(s_xr)
    ok = evaluate_hyb_gga_gpu(hse, e_r, n_sr, v_sr, s_xr, ds_xr, mock_xp)
    assert ok
    assert len(launches) == 1
    assert launches[0][0] == 'gpaw_xc_hyb_gga_nspins1_f64'
    assert int(launches[0][3][5]) == 1
    assert float(launches[0][3][6]) == pytest.approx(0.25)
    assert float(launches[0][3][7]) == pytest.approx(0.11)
    assert int(launches[0][3][8]) == 16

    # GPU preconditioner kernels: 6 RawKernel functions -> 1 RawModule compile!
    pc_ks = _get_gpu_precond_kernels(mock_xp, True)
    assert len(pc_ks) == 12
    assert mock_xp.module_compiles == 3


def test_w9_mgga_create_kinetic_and_tau_view_memory(mpi):
    """Verify vectorized create_kinetic parity and zero-copy MGGA tau views."""
    for symbol in ('O', 'Si'):
        setup = create_setup(symbol, xc='PBE')
        xcc = setup.xc_correction
        ny = len(xcc.rnablaY_nLv)
        ng = len(xcc.phi_jg[0])
        nii = xcc.nii

        tau_vec = np.zeros((ny, nii, ng))
        tau_ref = np.zeros((ny, nii, ng))
        create_kinetic(xcc, ny, xcc.phi_jg, tau_vec)
        _create_kinetic_ref(xcc, ny, xcc.phi_jg, tau_ref)
        np.testing.assert_allclose(tau_vec, tau_ref, rtol=1e-13, atol=1e-14)

        taut_vec = np.zeros((ny, nii, ng))
        taut_ref = np.zeros((ny, nii, ng))
        create_kinetic(xcc, ny, xcc.phit_jg, taut_vec)
        _create_kinetic_ref(xcc, ny, xcc.phit_jg, taut_ref)
        np.testing.assert_allclose(taut_vec, taut_ref, rtol=1e-13, atol=1e-14)

    # Verify MGGAXCCorrection uses zero-copy transpose views and matches CPU
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.8]],
                  cell=[4, 4, 4], pbc=True)
    calc = GPAW(mode='pw', xc='SCAN', h=0.25, txt=None,
                communicator=mpi.comm)
    atoms.calc = calc
    atoms.get_potential_energy()
    func = calc.dft.pot_calc.xc
    batches = getattr(func, 'paw_xc_batches', None)
    assert batches is not None
    assert mpi.comm.sum_scalar(len(batches)) > 0

    def _same_mem(a, b) -> bool:
        if isinstance(a, np.ndarray):
            return bool(np.shares_memory(a, b))
        if hasattr(a, '_data'):
            return bool(np.shares_memory(a._data, b._data))
        return int(a.data.ptr) == int(b.data.ptr)

    for b in batches:
        assert b.ae_tau_ng_p.shape == b.ae_tau_p_ng.T.shape
        assert b.ps_tau_ng_p.shape == b.ps_tau_p_ng.T.shape
        assert _same_mem(b.ae_tau_ng_p, b.ae_tau_p_ng)
        assert _same_mem(b.ps_tau_ng_p, b.ps_tau_p_ng)


@pytest.mark.parametrize('dtype,kpt', [
    (float, (0.0, 0.0, 0.0)),
    (complex, (0.25, 0.1, 0.0)),
])
def test_w9_fd_move_wfs_lfc_cache_and_mpi(mpi, dtype, kpt):
    """Verify 2-slot FD partial-wave LFC cache across multi-step moves,
    2 spins, periodic wrapping, atom migration, and cell invalidation."""
    grid = UGDesc(cell=[5.0, 5.0, 5.0], size=(20, 20, 20),
                  pbc=True, kpt=kpt, dtype=dtype, comm=mpi.comm)
    setups = [create_setup('H', xc='PBE'), create_setup('H', xc='PBE')]

    # Trajectory crosses domain boundaries and wraps periodically across 1.0:
    positions = [
        np.array([[0.22, 0.25, 0.25], [0.72, 0.50, 0.50]]),
        np.array([[0.27, 0.28, 0.25], [0.76, 0.52, 0.50]]),
        np.array([[0.52, 0.30, 0.25], [0.98, 0.55, 0.50]]),
        np.array([[0.55, 0.32, 0.25], [0.03, 0.57, 0.50]]),
    ]

    rng = np.random.default_rng(77)
    nbands = 3
    shape = (nbands,) + tuple(grid.mysize_c)
    if dtype is float:
        psi0_data = rng.normal(size=shape)
        psi1_data = rng.normal(size=shape)
    else:
        psi0_data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        psi1_data = rng.normal(size=shape) + 1j * rng.normal(size=shape)

    psit_ref = [grid.from_data(psi0_data.copy()),
                grid.from_data(psi1_data.copy())]
    psit_opt = [grid.from_data(psi0_data.copy()),
                grid.from_data(psi1_data.copy())]

    cache: dict = {}
    orig_acf = UGDesc.atom_centered_functions
    build_count = 0

    def _counting_acf(self, *args, **kwargs):
        nonlocal build_count
        build_count += 1
        return orig_acf(self, *args, **kwargs)

    for step in range(len(positions) - 1):
        pos_old = positions[step]
        pos_new = positions[step + 1]
        pt_old = grid.atom_centered_functions(
            [s.pt_j for s in setups], pos_old)
        P_s = [pt_old.integrate(psit_ref[s]) for s in range(2)]

        # Uncached reference for both spins:
        for s in range(2):
            move_wave_functions(pos_old, pos_new, P_s[s], psit_ref[s],
                                setups, phit_cache=None)

        # Cached FD path for both spins (count new ACF constructions):
        UGDesc.atom_centered_functions = _counting_acf
        try:
            for s in range(2):
                move_wave_functions(pos_old, pos_new, P_s[s], psit_opt[s],
                                    setups, phit_cache=cache,
                                    phit_cache_maxsize=4)
        finally:
            UGDesc.atom_centered_functions = orig_acf

        for s in range(2):
            np.testing.assert_allclose(
                psit_opt[s].data, psit_ref[s].data, rtol=1e-13, atol=1e-13)

    # 3 steps x 2 spins = 6 moves, but only 2 ACF objects ever constructed!
    assert build_count == 2
    assert len(cache) == 1

    # Cell change must evict stale FD cache entries cleanly:
    grid2 = UGDesc(cell=[5.2, 5.0, 5.0], size=(20, 20, 20),
                   pbc=True, kpt=kpt, dtype=dtype, comm=mpi.comm)
    pt2 = grid2.atom_centered_functions([s.pt_j for s in setups], positions[0])
    psi2 = grid2.from_data(psi0_data.copy())
    P2 = pt2.integrate(psi2)
    move_wave_functions(positions[0], positions[1], P2, psi2, setups,
                        phit_cache=cache, phit_cache_maxsize=4)
    assert len(cache) == 1


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('fp32', [False, True])
@pytest.mark.parametrize('pbc', [True, False])
def test_w9_fd_precond_fused_epilogue_parity(mpi, dtype, fp32, pbc):
    """Verify fused CPU C++ fd_precond stencil epilogue vs Python reference."""
    cell = [[5.2, 0.0, 0.0], [0.4, 5.0, 0.0], [0.0, 0.0, 4.8]]
    grid = UGDesc(cell=cell, size=(16, 16, 16), pbc=pbc,
                  dtype=dtype, comm=mpi.comm)
    gd = grid._gd
    kin0 = Laplace(gd, -0.5, 3, dtype)
    pc_c = Preconditioner(gd, kin0, dtype, block=3, fp32=fp32)
    pc_py = Preconditioner(gd, kin0, dtype, block=3, fp32=False)
    pc_py.use_c_precond = False

    rng = np.random.default_rng(101 + (1 if dtype is complex else 0))
    nb = 3
    if dtype is float:
        res = rng.normal(size=(nb,) + tuple(gd.n_c))
        phases = np.ones((3, 2), dtype=complex)
    else:
        res = (rng.normal(size=(nb,) + tuple(gd.n_c))
               + 1j * rng.normal(size=(nb,) + tuple(gd.n_c)))
        phases = np.exp(1j * rng.uniform(-1.0, 1.0, size=(3, 2)))
    res[1] *= 1e-12  # small-magnitude band to exercise FP32 scaling

    out_c = pc_c(res, phases=phases).copy()
    out_py = pc_py(res, phases=phases).copy()

    if fp32:
        np.testing.assert_allclose(out_c, out_py, rtol=1e-4, atol=1e-5)
    else:
        np.testing.assert_allclose(out_c, out_py, rtol=1e-12, atol=1e-12)


def test_w9_hybrids_realspace_acc_and_mpi_collectives(mpi):
    """Verify PWHybridHamiltonian real-space accumulation, single energy
    collective, and ibz2bz geometry cache parity (real/complex, CPU/cpupy)."""
    if mpi.comm.size > 2:
        pytest.skip('Small 2-atom H2 hybrid test runs on 1-2 ranks')

    atoms = Atoms('H2', positions=[[2.0, 2.0, 1.625], [2.0, 2.0, 2.375]],
                  cell=[4.0, 4.0, 4.0], pbc=True)
    params = dict(
        mode={'name': 'pw', 'ecut': 200.0},
        xc='HSE06',
        kpts=(2, 1, 1),
        convergence={'density': 1e-6},
        txt=None,
    )
    if not cupy_is_fake:
        params['parallel'] = {'gpu': True}
    calc = GPAW(**params, communicator=mpi.comm)
    atoms.calc = calc
    e1 = atoms.get_potential_energy()
    f1 = atoms.get_forces()

    # Directly verify _apply2 (real-space accumulation) vs unfused _apply3
    ham = calc.dft.scf_loop.hamiltonian
    ibzwfs = calc.dft.ibzwfs
    wfs0 = next(iter(ibzwfs))
    psit_g = wfs0.psit_nX.gather()
    P_g = wfs0.pt_aiX.integrate(wfs0.psit_nX).gather()
    if psit_g is not None:
        psit_loc = psit_g[:]
        P_loc = P_g
        V_fused = psit_loc.new()
        V_fused.data[:] = 0.0
        Va_fused = P_loc.new()
        Va_fused.data[:] = 0.0
        f2 = np.asarray(wfs0.occ_n, dtype=float)
        e_fused = ham._apply2(
            psit_loc, P_loc, wfs0.spin, V_fused, Va_fused, f2,
            calculate_energy=True, w=wfs0.weight, reduce_energy=False)

        # Verify apply-only call (calculate_energy=False) performs 0 scalar
        # MPI reductions!
        orig_comm = ham.comm
        calls = [0]

        class _CountingComm:
            def __getattr__(self, name):
                return getattr(orig_comm, name)

            def sum_scalar(self, val):
                calls[0] += 1
                return orig_comm.sum_scalar(val)

        V_no_e = psit_loc.new()
        V_no_e.data[:] = 0.0
        Va_no_e = P_loc.new()
        Va_no_e.data[:] = 0.0
        ham.comm = _CountingComm()
        try:
            e_no_e = ham._apply2(
                psit_loc, P_loc, wfs0.spin, V_no_e, Va_no_e, f2,
                calculate_energy=False, w=wfs0.weight)
        finally:
            ham.comm = orig_comm
        assert e_no_e == 0.0
        assert calls[0] == 0
        np.testing.assert_allclose(
            as_np(V_no_e.data), as_np(V_fused.data), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            as_np(Va_no_e.data), as_np(Va_fused.data), rtol=1e-12, atol=1e-12)

        # Compare against direct unfused _apply3 (acc_nR=None)
        ut2_nR = ham.grid_local.empty(len(psit_loc), xp=psit_loc.xp)
        psit_loc.ifft(out=ut2_nR, plan=ham._get_batch_plan(), periodic=False)
        V_ref = psit_loc.new()
        V_ref.data[:] = 0.0
        Va_ref = P_loc.new()
        Va_ref.data[:] = 0.0
        e_ref = 0.0
        pw2 = psit_loc.desc
        for psit1 in ham.mypsits:
            if psit1.spin == wfs0.spin and np.any(np.abs(psit1.f_n) > 0.0):
                pw = pw2.new(kpt=pw2.kpt_c - psit1.kpt_c)
                v_G = ham._get_coulomb_xp(pw)
                e_ref += ham._apply3(
                    pw, v_G, psit1, ut2_nR, P_loc, V_ref, Va_ref, f2,
                    True, None, wfs0.weight, need_potential=True, acc_nR=None)
        e_ref *= -ham.exx_fraction / ham.nbzk

        np.testing.assert_allclose(
            as_np(V_fused.data), as_np(V_ref.data), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            as_np(Va_fused.data), as_np(Va_ref.data), rtol=1e-12, atol=1e-12)
        assert e_fused == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    # Verify ibz2bz cache was populated and clears cleanly on move()
    assert len(ham._ibz2bz_cache) > 0
    ham.move(atoms.get_scaled_positions())
    assert len(ham._ibz2bz_cache) == 0

    # Sanity check energy and forces are finite and symmetric on H2
    assert np.isfinite(e1)
    assert np.all(np.isfinite(f1))
    np.testing.assert_allclose(f1[0], -f1[1], atol=1e-5)


def test_hyb_gga_high_density_overflow_and_w14_boundary():
    """High-density y > 500 must not NaN, and w_in == 14 matches <= 14."""
    n1 = np.array([[1.0e5], [1.0e-12]])
    s1 = np.array([[1.0e4], [0.0], [0.0]])
    e, v, ds = _hyb_gga_reference(1, 0.25, 0.11, n1, s1)
    assert np.all(np.isfinite(e))
    assert np.all(np.isfinite(v))
    assert np.all(np.isfinite(ds))

    # Construct density giving w = omega / kf <= 14.0 right at boundary 14
    omega = 0.11
    kf = omega / 14.0
    n_eq = (kf**3) / (6.0 * np.pi**2)
    n2 = np.array([[n_eq, n_eq * (1.0 + 1e-12)],
                   [n_eq, n_eq * (1.0 + 1e-12)]])
    s2 = np.full((3, 2), 1.0e-12)
    e2, v2, ds2 = _hyb_gga_reference(1, 0.25, omega, n2, s2)
    assert np.isclose(e2[0], e2[1], rtol=1e-9, atol=1e-14)
    assert np.allclose(v2[:, 0], v2[:, 1], rtol=1e-6, atol=1e-14)
    assert np.allclose(ds2[:, 0], ds2[:, 1], rtol=1e-6, atol=1e-14)


def test_ibz2bz_standalone_cache_invalidates_on_geometry():
    """Standalone ibz2bz cache must invalidate when relpos_ac changes."""
    from gpaw.new.pw.hybrids import ibz2bz

    atoms = Atoms('H2', positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
                  cell=[4.0, 4.0, 4.0], pbc=True)
    atoms.calc = GPAW(mode=dict(name='pw', ecut=120.0), xc='PBE',
                      symmetry='off', txt=None)
    atoms.get_potential_energy()
    dft = atoms.calc.dft
    xp = dft.ibzwfs.xp
    shared_cache: dict = {}
    grid = dft.density.nt_sR.desc.new(comm=None)
    plan = grid.fft_plans(xp=xp)
    psits1, _ = ibz2bz(dft.ibzwfs, dft.setups, dft.relpos_ac.copy(),
                       grid, plan, cache=shared_cache)
    sig1 = shared_cache.get('_geom_sig')
    relpos2 = dft.relpos_ac.copy()
    relpos2[1, 2] += 0.05
    psits2, _ = ibz2bz(dft.ibzwfs, dft.setups, relpos2,
                       grid, plan, cache=shared_cache)
    assert shared_cache.get('_geom_sig') != sig1
    assert dft.ibzwfs.comm.sum_scalar(len(psits1)) > 0
    if psits1 and psits2:
        assert not np.allclose(
            as_np(psits1[0].P_ani[1]), as_np(psits2[0].P_ani[1]))


def test_w9_fd_move_wfs_cache_byte_budget(mpi):
    """FD move_wave_functions cache respects byte budget without leaking."""
    from collections import OrderedDict

    from gpaw.new.pwfd.move_wfs import (_estimate_fd_acf_bytes,
                                        move_wave_functions)

    atoms = Atoms('H2', positions=[[1.4, 2.0, 2.0], [2.6, 2.0, 2.0]],
                  cell=[5.0, 5.0, 5.0], pbc=True)
    setups = [create_setup('H', xc='PBE'), create_setup('H', xc='PBE')]
    pos0 = atoms.get_scaled_positions()
    pos1 = pos0.copy()
    pos1[1, 0] += 0.04

    rng = np.random.default_rng(77)
    grid0 = UGDesc(cell=atoms.cell, size=(20, 20, 20), pbc=True,
                   kpt=[0.0, 0.0, 0.0], dtype=complex, comm=mpi.comm)
    grid1 = UGDesc(cell=atoms.cell, size=(20, 20, 20), pbc=True,
                   kpt=[0.25, 0.0, 0.0], dtype=complex, comm=mpi.comm)
    shape = (2,) + tuple(grid0.mysize_c)
    raw = (rng.normal(size=shape)
           + 1j * rng.normal(size=shape))

    psi_ref0 = grid0.from_data(raw.copy())
    psi_tiny = grid0.from_data(raw.copy())
    pt0 = grid0.atom_centered_functions([s.pt_j for s in setups], pos0)
    P0 = pt0.integrate(psi_ref0)

    move_wave_functions(pos0, pos1, P0, psi_ref0, setups, phit_cache=None)
    tiny_cache: OrderedDict = OrderedDict()
    move_wave_functions(pos0, pos1, P0, psi_tiny, setups,
                        phit_cache=tiny_cache, phit_cache_maxsize=8,
                        fd_cache_max_bytes=1)
    np.testing.assert_allclose(
        psi_tiny.data, psi_ref0.data, rtol=1e-13, atol=1e-13)
    if mpi.comm.rank == 0:
        assert len(tiny_cache) == 0

    # Allow 1 k-point entry (2 slots) in budget, then verify inserting a
    # second distinct k-point evicts the first entry cleanly.
    psi_k0 = grid0.from_data(raw.copy())
    budget_cache: OrderedDict = OrderedDict()
    move_wave_functions(pos0, pos1, P0, psi_k0, setups,
                        phit_cache=budget_cache, phit_cache_maxsize=8,
                        fd_cache_max_bytes=64 * 1024 * 1024)
    np.testing.assert_allclose(
        psi_k0.data, psi_ref0.data, rtol=1e-13, atol=1e-13)
    assert len(budget_cache) == 1
    first_key, first_slots = next(iter(budget_cache.items()))
    entry_bytes = sum(_estimate_fd_acf_bytes(acf) for _p, acf in first_slots)
    assert mpi.comm.sum_scalar(entry_bytes) > 0

    psi_ref1 = grid1.from_data(raw.copy())
    psi_k1 = grid1.from_data(raw.copy())
    pt1 = grid1.atom_centered_functions([s.pt_j for s in setups], pos0)
    P1 = pt1.integrate(psi_ref1)
    move_wave_functions(pos0, pos1, P1, psi_ref1, setups, phit_cache=None)
    move_wave_functions(pos0, pos1, P1, psi_k1, setups,
                        phit_cache=budget_cache, phit_cache_maxsize=8,
                        fd_cache_max_bytes=int(entry_bytes * 1.5))
    np.testing.assert_allclose(
        psi_k1.data, psi_ref1.data, rtol=1e-13, atol=1e-13)
    if entry_bytes > 0:
        assert len(budget_cache) == 1
        assert first_key not in budget_cache
