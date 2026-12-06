"""Regression and accuracy tests for Wave 10B LCAO / LFC / TCI / Mixer opts."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk

import _gpaw as cgpaw
from gpaw import GPAW
from gpaw.core import PWDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.core.matrix import Matrix, root_invcholesky
from gpaw.gpu import as_np
from gpaw.lcao.tci import (DerivativeAtomicDisplacement,
                           TCIExpansions)
from gpaw.lfc import BasisFunctions, LocalizedFunctionsCollection
from gpaw.mixer.base import BaseMixer
from gpaw.mpi import serial_comm, world
from gpaw.new.lcao.eigensolver import (_nc_backtransform_cpu,
                                       _nc_transform_block_cpu)
from gpaw.new.lcao.forces import (add_force_contributions,
                                  add_force_contributions_ibz)
from gpaw.new.lcao.wave_functions import _pack_tril, _unpack_tril
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.setup import Setups
from gpaw.spline import Spline
from gpaw.xc import XC


def _make_splines(lmax: int = 2, rcut: float = 2.4) -> list[Spline]:
    """Create smooth compactly supported radial splines for l = 0..lmax."""
    n = 65
    r = np.linspace(0.0, rcut, n)
    x = r / rcut
    env = (1.0 - x**2) ** 3
    env[-1] = 0.0
    splines = []
    for l_val in range(lmax + 1):
        # Smooth polynomial radial profile vanishing with zero slope at rcut
        f_r = env * (1.0 + 0.35 * l_val * x**2 - 0.15 * x**3)
        f_r[-1] = 0.0
        splines.append(Spline.from_data(l_val, rcut, f_r))
    return splines


def test_w10b_pack_unpack_tril():
    """Verify LAPACK packed lower-triangle round-trip for real and complex."""
    rng = np.random.default_rng(1001)
    for dtype in (np.float64, np.complex128):
        for M in (1, 7, 64, 73):
            A = rng.standard_normal((M, M))
            if dtype is np.complex128:
                A = A + 1j * rng.standard_normal((M, M))
            A = np.ascontiguousarray(A, dtype=dtype)
            ap = _pack_tril(A)
            assert len(ap) == M * (M + 1) // 2
            B = _unpack_tril(M, ap)
            il = np.tril_indices(M)
            np.testing.assert_array_equal(B[il], A[il])


def test_w10b_noncollinear_spatial_eighl():
    """Spatial-L block transform matches dense 2M x 2M H.eighl(L_2M)."""
    rng = np.random.default_rng(1002)
    for M, N in [(12, 10), (12, 24), (29, 20), (29, 58)]:
        X = rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M))
        S_raw = X @ X.conj().T + 2.0 * np.eye(M)
        S_M = Matrix(M, M, dtype=complex, data=np.ascontiguousarray(S_raw))
        L_M = S_M.copy()
        root_invcholesky(L_M, serial_comm)

        L_2M_data = np.zeros((2 * M, 2 * M), dtype=complex)
        L_2M_data[:M, :M] = L_M.data
        L_2M_data[M:, M:] = L_M.data
        L_2M = Matrix(2 * M, 2 * M, dtype=complex, data=L_2M_data)

        A = rng.standard_normal((2 * M, 2 * M)) + (
            1j * rng.standard_normal((2 * M, 2 * M)))
        H_raw = 0.5 * (A + A.conj().T)

        H_ref = Matrix(2 * M, 2 * M, dtype=complex, data=H_raw.copy())
        eps_ref = H_ref.eighl(L_2M)[:N]
        # Matrix.eighl stores eigenvectors in columns; transpose to row layout
        C_ref = H_ref.data.T[:N].copy()

        # Test production spatial-L block transform helpers directly
        L_arr = np.ascontiguousarray(L_M.data, dtype=np.complex128)
        H_arr = H_raw.copy()
        Ht = np.empty((2 * M, 2 * M), dtype=complex)
        Ht[:M, :M] = _nc_transform_block_cpu(L_arr, H_arr[:M, :M])
        Ht[M:, M:] = _nc_transform_block_cpu(L_arr, H_arr[M:, M:])
        Ht10 = _nc_transform_block_cpu(L_arr, H_arr[M:, :M])
        Ht[M:, :M] = Ht10
        Ht[:M, M:] = Ht10.T.conj()

        H_opt = Matrix(2 * M, 2 * M, dtype=complex, data=Ht)
        eps_opt = H_opt.eigh(limit=N)
        C_opt = np.empty((N, 2 * M), dtype=complex)
        C_opt[:, :M] = _nc_backtransform_cpu(L_arr, H_opt.data[:N, :M])
        C_opt[:, M:] = _nc_backtransform_cpu(L_arr, H_opt.data[:N, M:])

        np.testing.assert_allclose(eps_opt, eps_ref, atol=1e-12, rtol=1e-12)

        S_2M = np.zeros((2 * M, 2 * M), dtype=complex)
        S_2M[:M, :M] = S_raw
        S_2M[M:, M:] = S_raw
        # Compare subspace projector P = C^H @ C (invariant under phase/degen)
        P_ref = C_ref.conj().T @ C_ref
        P_opt = C_opt.conj().T @ C_opt
        np.testing.assert_allclose(P_opt, P_ref, atol=1e-11, rtol=1e-11)
        orth_err = np.max(np.abs(C_opt @ S_2M.T @ C_opt.conj().T - np.eye(N)))
        assert orth_err < 1e-11


def test_w10b_gamma_active_panels_dsyrk_and_density():
    """Gamma active-orbital sign-split DSYRK and construct_density parity."""
    if world.size > 1:
        # Pure unit test of local serial LFC kernels
        return

    rng = np.random.default_rng(1003)
    cell_cv = np.array([[5.6, 0.0, 0.0],
                        [0.0, 5.8, 0.0],
                        [0.0, 0.0, 6.0]])
    gd = GridDescriptor((24, 24, 24), cell_cv, pbc_c=(True, True, True),
                        comm=serial_comm)
    spl_a = _make_splines(lmax=2, rcut=2.5)
    spl_b = _make_splines(lmax=1, rcut=2.1)
    # Place atoms near periodic boundaries to exercise periodic-image folding
    spos_ac = np.array([
        [0.04, 0.06, 0.05],
        [0.95, 0.10, 0.92],
        [0.48, 0.51, 0.49],
        [0.52, 0.02, 0.55],
    ])
    spline_aj = [spl_a, spl_b, spl_a, spl_b]
    bf = BasisFunctions(gd, spline_aj, kd=None, dtype=float)
    bf.set_positions(spos_ac)
    Mmax = bf.Mmax

    # Build exact dense basis array Phi_MG on grid using lcao_to_grid(I)
    eye_MM = np.eye(Mmax, dtype=float)
    Phi_MG = np.zeros((Mmax,) + tuple(gd.n_c), dtype=float)
    bf.lcao_to_grid(eye_MM, Phi_MG, q=0)
    Phi_flat = Phi_MG.reshape(Mmax, -1)

    # Test calculate_potential_matrix for positive, negative, mixed, zero vt
    vt_cases = {
        'positive': np.abs(rng.standard_normal(tuple(gd.n_c))) + 0.5,
        'negative': -(np.abs(rng.standard_normal(tuple(gd.n_c))) + 0.5),
        'mixed': rng.standard_normal(tuple(gd.n_c)),
        'mixed_zeros': np.where(
            rng.random(tuple(gd.n_c)) < 0.35, 0.0,
            rng.standard_normal(tuple(gd.n_c))),
    }

    for Mstart, Mstop in [(0, Mmax), (3, Mmax - 4), (Mmax // 2, Mmax)]:
        bf.Mstart = Mstart
        bf.Mstop = Mstop
        Mloc = Mstop - Mstart
        for name, vt_G in vt_cases.items():
            vt_G = np.ascontiguousarray(vt_G, dtype=float)
            V_MM = np.zeros((Mloc, Mmax), dtype=float)
            bf.calculate_potential_matrix(vt_G, V_MM, q=0)
            V_ref = (Phi_flat[Mstart:Mstop] * (
                vt_G.ravel() * gd.dv)[None, :]) @ Phi_flat.T
            # calculate_potential_matrix fills lower triangle (mu >= nu)
            for mloc in range(Mloc):
                mu = Mstart + mloc
                np.testing.assert_allclose(
                    V_MM[mloc, :mu + 1], V_ref[mloc, :mu + 1],
                    atol=1e-12, rtol=1e-12,
                    err_msg=f'V_MM mismatch ({name}, {Mstart}:{Mstop})')

        # Test construct_density with symmetric and general rho_MM
        A = rng.standard_normal((Mmax, Mmax))
        rho_sym = np.ascontiguousarray(0.5 * (A + A.T), dtype=float)
        rho_sub = np.ascontiguousarray(rho_sym[Mstart:Mstop], dtype=float)
        nt_G = np.zeros(tuple(gd.n_c), dtype=float)
        bf.construct_density(rho_sub, nt_G, q=0)
        nt_ref = np.einsum(
            'mg,mn,ng->g',
            Phi_flat[Mstart:Mstop], rho_sub, Phi_flat).reshape(tuple(gd.n_c))
        np.testing.assert_allclose(
            nt_G, nt_ref, atol=1e-12, rtol=1e-12,
            err_msg=f'construct_density mismatch ({Mstart}:{Mstop})')


def test_w10b_complex_lfc_add_integrate_2xband():
    """Complex multi-band LFC.add and LFC.integrate 2xband DGEMM & adjoint."""
    if world.size > 1:
        return

    rng = np.random.default_rng(1004)
    cell_cv = np.array([[5.2, 0.4, 0.0],
                        [0.0, 5.4, 0.3],
                        [0.2, 0.0, 5.6]])
    gd = GridDescriptor((20, 20, 20), cell_cv, pbc_c=(True, True, True),
                        comm=serial_comm)
    kd = KPointDescriptor(np.array([[0.25, -0.15, 0.35],
                                    [-0.1, 0.4, 0.2]]))
    spl0 = _make_splines(lmax=2, rcut=2.3)
    spl1 = _make_splines(lmax=1, rcut=2.0)
    spos_ac = np.array([
        [0.05, 0.95, 0.08],
        [0.45, 0.50, 0.52],
        [0.88, 0.12, 0.91],
    ])
    lfc = LocalizedFunctionsCollection(
        gd, [spl0, spl1, spl0], kd=kd, dtype=complex)
    lfc.set_positions(spos_ac)

    for q in range(len(kd.ibzk_qc)):
        for nx in (1, 3, 16, 25):
            c_axi = {
                a: np.ascontiguousarray(
                    rng.standard_normal((nx, lfc.sphere_a[a].Mmax)) +
                    1j * rng.standard_normal((nx, lfc.sphere_a[a].Mmax)))
                for a in lfc.atom_indices
            }
            a_xG = np.zeros((nx,) + tuple(gd.n_c), dtype=complex)
            lfc.add(a_xG, c_axi, q=q)

            # Single-band reference for add
            a_ref = np.zeros_like(a_xG)
            for x in range(nx):
                c1 = {a: c_axi[a][x] for a in lfc.atom_indices}
                lfc.add(a_ref[x], c1, q=q)
            np.testing.assert_allclose(a_xG, a_ref, atol=1e-13, rtol=1e-13)

            # Multi-band integrate vs single-band reference
            b_xG = np.ascontiguousarray(
                rng.standard_normal((nx,) + tuple(gd.n_c)) +
                1j * rng.standard_normal((nx,) + tuple(gd.n_c)))
            d_axi = {
                a: np.zeros((nx, lfc.sphere_a[a].Mmax), dtype=complex)
                for a in lfc.atom_indices
            }
            lfc.integrate(b_xG, d_axi, q=q)
            for x in range(nx):
                d1 = {
                    a: np.zeros(lfc.sphere_a[a].Mmax, dtype=complex)
                    for a in lfc.atom_indices
                }
                lfc.integrate(b_xG[x], d1, q=q)
                for a in lfc.atom_indices:
                    np.testing.assert_allclose(
                        d_axi[a][x], d1[a], atol=1e-13, rtol=1e-13)

            # Adjoint identity: <b | add(c)> * dv == <integrate(b) | c>
            lhs = np.sum(b_xG.conj() * a_xG, axis=(1, 2, 3)) * gd.dv
            rhs = np.zeros(nx, dtype=complex)
            for a in lfc.atom_indices:
                rhs += np.sum(d_axi[a].conj() * c_axi[a], axis=1)
            np.testing.assert_allclose(lhs, rhs, atol=1e-13, rtol=1e-13)


def _ref_active_x_displacements(G_B, W_B, x_W, n_x):
    """Exact pairwise reference for active_x_displacements."""
    mask = np.zeros(n_x, dtype=bool)
    active = []
    nB = len(G_B)
    for b in range(nB):
        W = int(W_B[b])
        if W >= 0:
            active.append(W)
        else:
            active.remove(-W - 1)
        if b + 1 < nB and G_B[b + 1] > G_B[b]:
            for w1 in active:
                x1 = int(x_W[w1])
                for w2 in active:
                    dx = int(x_W[w2]) - x1
                    if 0 <= dx < n_x:
                        mask[dx] = True
    return mask


def test_w10b_active_x_displacements_parity():
    """O(events) active_x_displacements matches exact pairwise reference."""
    if world.size > 1:
        return

    cell_cv = np.array([[4.6, 0.0, 0.0],
                        [0.0, 4.6, 0.0],
                        [0.0, 0.0, 4.6]])
    gd = GridDescriptor((18, 18, 18), cell_cv, pbc_c=(True, True, True),
                        comm=serial_comm)
    kd = KPointDescriptor(np.array([[0.25, 0.25, 0.0]]))
    spl = _make_splines(lmax=1, rcut=2.5)
    bf = BasisFunctions(gd, [spl, spl, spl], kd=kd, dtype=complex)

    for shift in (0.0, 0.13, -0.07):
        spos_ac = (np.array([[0.0, 0.0, 0.0],
                             [0.5, 0.5, 0.5],
                             [0.25, 0.75, 0.125]]) + shift) % 1.0
        bf.set_positions(spos_ac)
        n_x = len(bf._x_map) if bf._x_map is not None else len(bf.sdisp_xc)
        got = bf.lfc.active_x_displacements(bf.x_W, n_x)
        ref = _ref_active_x_displacements(bf.G_B, bf.W_B, bf.x_W, n_x)
        np.testing.assert_array_equal(got, ref)


def test_w10b_batched_tci_evaluate_and_derivative():
    """C++ batched tci_overlap_batch matches scalar tci_overlap."""
    if world.size > 1:
        return

    assert hasattr(cgpaw, 'tci_overlap_batch')
    setups = Setups([6, 8], 'paw', 'dzp', XC('LDA'), world=serial_comm)
    tci = TCIExpansions.new_from_setups(setups)
    tso_T = tci.T_expansions.get(0, 1)
    tso_O = tci.O_expansions.get(0, 1)
    tso_same = tci.O_expansions.get(0, 0)

    test_vecs = [
        np.array([0.0, 0.0, 0.0]),
        np.array([1e-12, 0.0, 0.0]),
        np.array([0.7, -1.1, 0.4]),
        np.array([2.2, 0.5, -1.3]),
        np.array([0.0, 0.0, 3.1]),
        np.array([15.0, 0.0, 0.0]),  # beyond cutoff
    ]
    for tso in (tso_T, tso_O, tso_same):
        rcmax = max(sp.get_cutoff() for _, _, oe in tso._slices
                    for sp in oe.spline_l)
        boundary_vecs = test_vecs + [
            np.array([rcmax - 1e-5, 0.0, 0.0]),
            np.array([rcmax + 1e-5, 0.0, 0.0]),
        ]
        for R_c in boundary_vecs:
            disp = DerivativeAtomicDisplacement(
                None, 0, 1, R_c, np.zeros(3, int), phases=None)
            tso._has_batch = True
            got_e = tso.evaluate(disp.r, disp.rlY_lm)
            got_d = tso.derivative(disp.r, disp.Rhat_c, disp.rlY_lm,
                                   disp.drlYdr_lmc)

            tso._has_batch = False
            ref_e = tso.evaluate(disp.r, disp.rlY_lm)
            ref_d = tso.derivative(disp.r, disp.Rhat_c, disp.rlY_lm,
                                   disp.drlYdr_lmc)
            tso._has_batch = True
            np.testing.assert_allclose(got_e, ref_e, atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(got_d, ref_d, atol=1e-13, rtol=1e-13)

    # Also verify error handling for invalid descriptors/spline objects
    import pytest
    tso0 = tso_O
    disp0 = DerivativeAtomicDisplacement(
        None, 0, 1, np.array([1.0, 0.0, 0.0]), np.zeros(3, int), phases=None)
    rlY_L = disp0.rlY_lm.toarray(tso0.lmaxspline)
    x_ro = tso0.zeros()
    x_ro.setflags(write=False)
    with pytest.raises(TypeError):
        cgpaw.tci_overlap_batch(
            tso0._batch_la, tso0._batch_lb, tso0._batch_m1, tso0._batch_m2,
            tso0._batch_sp_off, tso0._batch_splines, tso0._G_LLL, disp0.r,
            rlY_L, x_ro, False, tso0._nil, tso0._nil, tso0._nil)

    bad_off = tso0._batch_sp_off.copy()
    if len(bad_off) >= 2 and bad_off[1] > bad_off[0]:
        bad_off[1] = bad_off[0] - 1
        with pytest.raises(ValueError):
            cgpaw.tci_overlap_batch(
                tso0._batch_la, tso0._batch_lb, tso0._batch_m1,
                tso0._batch_m2, bad_off, tso0._batch_splines, tso0._G_LLL,
                disp0.r, rlY_L, tso0.zeros(), False,
                tso0._nil, tso0._nil, tso0._nil)

    bad_splines = list(tso0._batch_splines)
    bad_splines[0] = object()
    with pytest.raises(TypeError):
        cgpaw.tci_overlap_batch(
            tso0._batch_la, tso0._batch_lb, tso0._batch_m1, tso0._batch_m2,
            tso0._batch_sp_off, bad_splines, tso0._G_LLL, disp0.r,
            rlY_L, tso0.zeros(), False, tso0._nil, tso0._nil, tso0._nil)


def test_w10b_gamma_panel_cache_eviction():
    """Revisiting an evicted Gamma panel plan must not segfault or drift."""
    if world.size > 1:
        return

    rng = np.random.default_rng(1009)
    # Size chosen so each clipped plan uses >12 MiB of cached A_fold+A1_fold,
    # forcing eviction under the 32 MiB LFC_MAX_PANEL_CACHE_BYTES budget across
    # 3 distinct (Mstart, Mstop) slices while keeping the stub in the 4-slot
    # gamma_panel_plans LRU cache.
    cell_cv = np.diag([10.0, 10.0, 10.0])
    gd = GridDescriptor((56, 56, 48), cell_cv, pbc_c=(True, True, True),
                        comm=serial_comm)
    spl = _make_splines(lmax=2, rcut=3.2)
    n_at = 24
    spos_ac = rng.random((n_at, 3))
    bf = BasisFunctions(gd, [spl] * n_at, kd=None, dtype=float)
    bf.set_positions(spos_ac)
    Mmax = bf.Mmax

    vt_G = np.ascontiguousarray(rng.standard_normal(tuple(gd.n_c)))
    A = rng.standard_normal((Mmax, Mmax))
    rho_full = np.ascontiguousarray(0.5 * (A + A.T))

    # Build 3 distinct clipped row ranges (same B_G/MAX_NW, different Mstart)
    r0 = (0, Mmax // 3)
    r1 = (Mmax // 3, 2 * Mmax // 3)
    r2 = (2 * Mmax // 3, Mmax)

    bf.Mstart, bf.Mstop = r0
    V0_cached = np.zeros((r0[1] - r0[0], Mmax), dtype=float)
    bf.calculate_potential_matrix(vt_G, V0_cached, q=0)
    nt0_cached = np.zeros(tuple(gd.n_c), dtype=float)
    bf.construct_density(
        np.ascontiguousarray(rho_full[r0[0]:r0[1]]), nt0_cached, q=0)

    # Evict r0's cached A_fold/A1_fold by building r1 and r2 (>32 MiB total)
    for r_mid in (r1, r2):
        bf.Mstart, bf.Mstop = r_mid
        V_tmp = np.zeros((r_mid[1] - r_mid[0], Mmax), dtype=float)
        bf.calculate_potential_matrix(vt_G, V_tmp, q=0)

    # Revisit r0 (now evicted -> panels_cached=False, uses gb.item_u fallback)
    bf.Mstart, bf.Mstop = r0
    V0_evicted = np.zeros((r0[1] - r0[0], Mmax), dtype=float)
    bf.calculate_potential_matrix(vt_G, V0_evicted, q=0)
    nt0_evicted = np.zeros(tuple(gd.n_c), dtype=float)
    bf.construct_density(
        np.ascontiguousarray(rho_full[r0[0]:r0[1]]), nt0_evicted, q=0)

    np.testing.assert_allclose(V0_evicted, V0_cached, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(
        nt0_evicted, nt0_cached, atol=1e-13, rtol=1e-13)

    # Also verify _get_gpu_conjphase guards q < 0 and phase_qW is None
    assert bf._get_gpu_conjphase(-1) is None
    bf_k = BasisFunctions(
        gd, [spl], kd=KPointDescriptor(np.array([[0.25, 0.0, 0.0]])),
        dtype=complex)
    bf_k.set_positions(spos_ac[:1])
    assert bf_k._get_gpu_conjphase(-1) is None
    bf_k.phase_qW = None
    assert bf_k._get_gpu_conjphase(0) is None


class _MockXP:
    """Minimal cpupy-like xp (no dtype kwarg on ascontiguousarray)."""

    def ascontiguousarray(self, a):
        return np.ascontiguousarray(a)

    def __getattr__(self, name):
        return getattr(np, name)


def test_w10b_mixer_batched_comp_charge():
    """Batched BaseMixer.add_compensation_charge parity (NumPy & non-np)."""
    if world.size > 1:
        return

    rng = np.random.default_rng(1005)

    class _FakeSetup:
        def __init__(self, ni, nL):
            self.ni = ni
            self.Delta_iiL = rng.standard_normal((ni, ni, nL))
            self.Delta0 = float(rng.standard_normal())

    class _FakeDensity:
        def __init__(self, setups, xp):
            self.delta_aiiL = [xp.asarray(s.Delta_iiL) for s in setups]
            self.delta0_a = [s.Delta0 for s in setups]

    class _FakeXArray:
        def __init__(self, data):
            self.data = data

        def copy(self):
            return _FakeXArray(self.data.copy())

    class _CapturingGhat:
        def __init__(self):
            self.last_ccc = None

        def add_to(self, out, ccc_asL):
            self.last_ccc = ccc_asL

    sA = _FakeSetup(ni=4, nL=9)
    sB = _FakeSetup(ni=3, nL=4)
    sC = _FakeSetup(ni=5, nL=16)

    # Test both contiguous and interleaved species, plus plan cache reset
    configs = [
        [sA, sA, sB, sB],            # contiguous groups
        [sA, sB, sA, sC, sB, sA],    # interleaved groups
        [sC],                        # single atom
    ]
    for xp in (np, _MockXP()):
        for setups in configs:
            for dtype, ns in [(float, 1), (float, 2), (complex, 4)]:
                dist = AtomDistribution(np.zeros(len(setups), dtype=int),
                                        serial_comm)
                D_layout = AtomArraysLayout(
                    [(s.ni, s.ni) for s in setups],
                    dist, dtype=dtype, xp=xp)
                D_asii = D_layout.empty(ns)
                if dtype is complex:
                    D_asii.data[:] = xp.asarray(
                        rng.standard_normal(D_asii.data.shape) +
                        1j * rng.standard_normal(D_asii.data.shape))
                else:
                    D_asii.data[:] = xp.asarray(
                        rng.standard_normal(D_asii.data.shape))

                mixer = BaseMixer.__new__(BaseMixer)
                mixer.xp = xp
                mixer.setups = setups
                mixer.ncomponents = ns
                mixer.noncol = (ns == 4)
                mixer.atom_layout = D_layout
                mixer.ghat_aLr = _CapturingGhat()
                mixer._comp_charge_plan = None

                density = _FakeDensity(setups, xp)
                dummy_n = _FakeXArray(xp.zeros((ns, 4), dtype=float))

                for add_delta0 in (False, True):
                    mixer.add_compensation_charge(
                        dummy_n, D_asii, density, add_delta0=add_delta0)
                    ccc_got = mixer.ghat_aLr.last_ccc

                    # Exact reference loop matching pre-optimization code
                    for a, D_sii in D_asii.items():
                        Q_sL = np.einsum(
                            'sij,ijL->sL',
                            as_np(D_sii).real, setups[a].Delta_iiL)
                        if add_delta0:
                            Q_sL[0, 0] += setups[a].Delta0
                        np.testing.assert_allclose(
                            as_np(ccc_got[a]), Q_sL,
                            atol=1e-13, rtol=1e-13)

                assert mixer._comp_charge_plan is not None


def test_w10b_noncollinear_lcao_forces():
    """Non-collinear LCAO SCF + batched vs unbatched forces (serial & MPI)."""
    atoms = Atoms(
        'Fe2',
        positions=[[0.0, 0.0, 0.0], [2.15, 0.12, -0.08]],
        cell=[5.0, 4.8, 4.9],
        pbc=True)
    atoms.calc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        kpts=(2, 2, 1),
        symmetry='off',
        experimental={'magmoms': [[2.0, 0.6, 0.2], [-1.6, 0.9, -0.3]],
                      'soc': False},
        h=0.24,
        convergence={'density': 1e-6, 'eigenstates': 1e-6},
        txt=None)
    e = atoms.get_potential_energy()
    F_batched = atoms.get_forces()

    # Compare batched add_force_contributions_ibz directly against per-kpt
    # unbatched add_force_contributions on the converged state
    dft = atoms.calc.dft
    ibzwfs = dft.ibzwfs
    pot = dft.potential
    F_ref = np.zeros((len(atoms), 3))
    for wfs in ibzwfs:
        add_force_contributions(wfs, pot, F_ref)
    ibzwfs.kpt_comm.sum(F_ref)
    ibzwfs.band_comm.sum(F_ref)
    ibzwfs.domain_comm.sum(F_ref)

    F_opt = np.zeros((len(atoms), 3))
    add_force_contributions_ibz(ibzwfs, pot, F_opt)
    ibzwfs.kpt_comm.sum(F_opt)
    ibzwfs.band_comm.sum(F_opt)
    ibzwfs.domain_comm.sum(F_opt)

    np.testing.assert_allclose(F_opt, F_ref, atol=1e-11, rtol=1e-11)
    assert np.isfinite(e)
    assert np.all(np.isfinite(F_batched))
    # Net force on isolated periodic unit cell must vanish closely
    np.testing.assert_allclose(F_batched.sum(axis=0), 0.0, atol=2e-2)

    # Also verify non-collinear to_pw_expansion works cleanly in serial & MPI
    wfs0 = next(iter(ibzwfs))
    pw = PWDesc(ecut=150.0 / 27.211386245988, cell=wfs0.basis.grid.cell,
                kpt=wfs0.kpt_c, dtype=wfs0.dtype,
                comm=wfs0.basis.grid.comm)
    psit_nsG = wfs0.to_pw_expansion(wfs0.nbands, pw)
    assert psit_nsG.dims == (wfs0.nbands, 2)
    assert np.all(np.isfinite(as_np(psit_nsG.data)))


def test_w10b_lcao_gamma_and_kpt_scf_and_forces():
    """Gamma molecule and periodic spinpol k-pt LCAO SCF + forces parity."""
    # 1) Gamma molecule (exercises packed-tril MPI.sum, Gamma active-orbital
    #    DSYRK, batched pot_calc sums, and to_pw_expansion)
    h2o = Atoms(
        'OH2',
        positions=[[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=True)
    h2o.center()
    h2o.calc = GPAW(
        mode='lcao',
        basis='dzp',
        xc='PBE',
        h=0.22,
        convergence={'density': 1e-6, 'eigenstates': 1e-6},
        txt=None)
    e_h2o = h2o.get_potential_energy()
    F_h2o = h2o.get_forces()

    # Check batched vs unbatched force contributions
    dft = h2o.calc.dft
    F_ref = np.zeros((len(h2o), 3))
    for wfs in dft.ibzwfs:
        add_force_contributions(wfs, dft.potential, F_ref)
    dft.ibzwfs.kpt_comm.sum(F_ref)
    dft.ibzwfs.band_comm.sum(F_ref)
    dft.ibzwfs.domain_comm.sum(F_ref)

    F_opt = np.zeros((len(h2o), 3))
    add_force_contributions_ibz(dft.ibzwfs, dft.potential, F_opt)
    dft.ibzwfs.kpt_comm.sum(F_opt)
    dft.ibzwfs.band_comm.sum(F_opt)
    dft.ibzwfs.domain_comm.sum(F_opt)

    np.testing.assert_allclose(F_opt, F_ref, atol=1e-11, rtol=1e-11)
    assert np.isfinite(e_h2o)
    assert np.all(np.isfinite(F_h2o))
    # O-H stretch force on O is along +y and symmetric in x
    assert abs(F_h2o[0, 0]) < 0.05
    assert abs(F_h2o[1, 0] + F_h2o[2, 0]) < 0.05

    # Verify collinear to_pw_expansion
    wfs0 = next(iter(dft.ibzwfs))
    pw = PWDesc(ecut=150.0 / 27.211386245988, cell=wfs0.basis.grid.cell,
                kpt=wfs0.kpt_c, dtype=wfs0.dtype,
                comm=wfs0.basis.grid.comm)
    psit_nG = wfs0.to_pw_expansion(wfs0.nbands, pw)
    assert psit_nG.dims == (wfs0.nbands,)
    assert np.all(np.isfinite(as_np(psit_nG.data)))

    # 2) Spin-polarized k-point crystal (exercises multi-spin batched
    #    calculate_potential_matrices_multi, O(events) active_x_displacements,
    #    batched TCI, and batched k-pt forces)
    si = bulk('Si', 'diamond', a=5.43)
    si.positions[1] += [0.08, -0.05, 0.03]
    si.calc = GPAW(
        mode='lcao',
        basis='dzp',
        xc='LDA',
        kpts=(2, 2, 2),
        spinpol=True,
        h=0.24,
        convergence={'density': 1e-6, 'eigenstates': 1e-6},
        txt=None)
    e_si = si.get_potential_energy()
    F_si = si.get_forces()

    dft_si = si.calc.dft
    F_si_ref = np.zeros((len(si), 3))
    for wfs in dft_si.ibzwfs:
        add_force_contributions(wfs, dft_si.potential, F_si_ref)
    dft_si.ibzwfs.kpt_comm.sum(F_si_ref)
    dft_si.ibzwfs.band_comm.sum(F_si_ref)
    dft_si.ibzwfs.domain_comm.sum(F_si_ref)

    F_si_opt = np.zeros((len(si), 3))
    add_force_contributions_ibz(dft_si.ibzwfs, dft_si.potential, F_si_opt)
    dft_si.ibzwfs.kpt_comm.sum(F_si_opt)
    dft_si.ibzwfs.band_comm.sum(F_si_opt)
    dft_si.ibzwfs.domain_comm.sum(F_si_opt)

    np.testing.assert_allclose(F_si_opt, F_si_ref, atol=1e-11, rtol=1e-11)
    assert np.isfinite(e_si)
    assert np.all(np.isfinite(F_si))
    np.testing.assert_allclose(F_si.sum(axis=0), 0.0, atol=0.1)
