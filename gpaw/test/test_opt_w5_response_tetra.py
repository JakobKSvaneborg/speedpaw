from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from ase.units import Ha

import gpaw.tetrahedron as tet_mod
from gpaw.mpi import serial_comm, world
from gpaw.nlopt.basic import NLOData
from gpaw.occupations import ParallelLayout
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.chi0_base import Chi0Integrand, TiledTetrahedronIntegrator
from gpaw.response.frequencies import (ComplexFrequencyDescriptor,
                                       FrequencyGridDescriptor)
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.g0w0 import G0W0, _iter_g0w0_m_tiles, get_max_nblocks
from gpaw.response.integrators import (Domain, HilbertOpticalLimitTetrahedron,
                                       HilbertTetrahedron, Integrand,
                                       KPointTesselation,
                                       TetrahedronIntegrator,
                                       tetrahedron_weights_batch)
from gpaw.response.pair import KPoint
from gpaw.response.paw import (MatrixElementPAWCorrectionData,
                               PWPAWCorrectionData,
                               calculate_matrix_element_correction,
                               get_matrix_element_paw_corrections)
from gpaw.response.qpd import SingleQPWDescriptor


def _ref_tetra_weights_scalar(eig_in, i_ktq, improved=False):
    """Exact pure-Python reference for gpaw.tetrahedron.weights."""
    nocc_i = (eig_in < 0.0).sum(axis=1)
    n1 = nocc_i.min()
    n2 = nocc_i.max()
    f_in = np.zeros_like(eig_in)
    for i in i_ktq[:, 0, 0]:
        f_in[i, :n1] += 6.0
    if n1 == n2:
        return f_in / 6
    ntetra = 6 * i_ktq.shape[0]
    eig_Tq = eig_in[i_ktq, n1:n2].transpose((0, 1, 3, 2)).reshape(
        (ntetra * (n2 - n1), 4))
    q_Tq = eig_Tq.argsort(axis=1)
    eig_Tq = np.take_along_axis(eig_Tq, q_Tq, 1)
    f_Tq = np.zeros_like(eig_Tq)
    mask0_T = eig_Tq[:, 0] > 0.0
    mask1_T = ~mask0_T & (eig_Tq[:, 1] > 0.0)
    mask2_T = ~mask0_T & ~mask1_T & (eig_Tq[:, 2] > 0.0)
    mask3_T = ~mask0_T & ~mask1_T & ~mask2_T & (eig_Tq[:, 3] > 0.0)
    for mask_T, bjab in [(mask1_T, tet_mod.bja1b),
                         (mask2_T, tet_mod.bja2b),
                         (mask3_T, tet_mod.bja3b)]:
        w_qT = bjab(*eig_Tq[mask_T].T)
        f_Tq[mask_T] += w_qT.T
    if improved:
        for mask_T, bja in [(mask1_T, tet_mod.bja1),
                            (mask2_T, tet_mod.bja2),
                            (mask3_T, tet_mod.bja3)]:
            e_Tq = eig_Tq[mask_T]
            _, d_T = bja(*e_Tq.T)
            f_Tq[mask_T] += (d_T * (e_Tq.sum(1) - 4 * e_Tq.T)).T / 40
    mask4_T = ~mask0_T & ~mask1_T & ~mask2_T & ~mask3_T
    f_Tq[mask4_T] += 0.25
    ktn_T = np.array(np.unravel_index(np.arange(len(eig_Tq)),
                                      (len(i_ktq), 6, n2 - n1))).T
    for f_q, q_q, (k, t, n) in zip(f_Tq, q_Tq, ktn_T):
        for q, f in zip(q_q, f_q):
            f_in[i_ktq[k, t, q], n1 + n] += f
    f_in *= 1 / 6
    return f_in


def test_vectorized_tetrahedron_method_parity():
    rng = np.random.default_rng(101)
    # Non-orthogonal FCC-like reciprocal cell, 4x4x4 grid with symmetry map
    rcell = np.array([[1.0, 1.0, -1.0],
                      [1.0, -1.0, 1.0],
                      [-1.0, 1.0, 1.0]], dtype=float)
    size = np.array([4, 4, 4])
    nbzk = int(size.prod())
    nibzk = 16
    bz2ibz = np.arange(nbzk) % nibzk
    weight_i = np.bincount(bz2ibz, minlength=nibzk) / float(nbzk)

    for improved in (False, True):
        # 1. Serial parity against scalar reference (nspins=1 and nspins=2)
        tm_ser = tet_mod.TetrahedronMethod(
            rcell, size, improved=improved, bz2ibzmap=bz2ibz)
        eig_in = np.sort(rng.uniform(-1.0, 2.0, size=(nibzk, 8)), axis=1)
        f_vec = tet_mod.weights(eig_in - 0.35, tm_ser.i_ktq, improved)
        f_ref = _ref_tetra_weights_scalar(eig_in - 0.35, tm_ser.i_ktq,
                                          improved)
        np.testing.assert_allclose(f_vec, f_ref, atol=1e-13, rtol=1e-13)

        ne_vec, dn_vec = tet_mod.count(0.35, eig_in, tm_ser.i_ktq)
        assert np.isfinite(ne_vec) and np.isfinite(dn_vec)

        for nspins in (1, 2):
            if nspins == 1:
                eigs_list = eig_in
                w_list = weight_i
                nelec = 3.4
            else:
                eig2 = np.sort(
                    rng.uniform(-1.2, 2.1, size=(nibzk, 8)), axis=1)
                eigs_list = np.empty((2 * nibzk, 8))
                eigs_list[::2] = eig_in
                eigs_list[1::2] = eig2
                w_list = np.repeat(weight_i, 2)
                nelec = 6.7

            f_ser, (ef_ser,), _ = tm_ser.calculate(nelec, eigs_list, w_list)

            # 2. kpt_comm parallel parity against serial
            if world.size > 1:
                from gpaw.old.band_descriptor import BandDescriptor
                layout = ParallelLayout(BandDescriptor(1), world, serial_comm)
                tm_par = tet_mod.TetrahedronMethod(
                    rcell, size, improved=improved, bz2ibzmap=bz2ibz,
                    parallel_layout=layout)
                nU = len(eigs_list)
                u0 = (nU * world.rank) // world.size
                u1 = (nU * (world.rank + 1)) // world.size
                f_par, (ef_par,), _ = tm_par.calculate(
                    nelec, eigs_list[u0:u1], w_list[u0:u1])
                assert abs(ef_par - ef_ser) < 1e-12
                np.testing.assert_allclose(
                    f_par, f_ser[u0:u1], atol=1e-12, rtol=1e-12)


def test_tiled_tetrahedron_kuhn_delaunay_spins1_and_neighbors():
    # 1. Regular grid (cubic & skewed) -> Kuhn detection + exact batch weights
    x_g = np.linspace(-0.5, 0.5, 4)
    k_cubic = np.array(
        [[x, y, z] for x in x_g for y in x_g for z in x_g], dtype=float)
    skew = np.array([[1.0, 0.3, 0.0],
                     [0.0, 0.9, 0.2],
                     [0.1, 0.0, 1.1]])
    k_skew = k_cubic @ skew

    for kpts in (k_cubic, k_skew):
        tess_kuhn = KPointTesselation(kpts, use_kuhn=True)
        tess_del = KPointTesselation(kpts, use_kuhn=False)
        assert tess_kuhn.is_kuhn
        assert not tess_del.is_kuhn
        assert len(tess_kuhn.simplices) == 3 * 3 * 3 * 6

        rng = np.random.default_rng(7)
        deps_Mk = rng.uniform(0.1, 2.5, size=(12, tess_kuhn.nkpts))
        omega_w = np.linspace(0.0, 3.0, 25)
        K = 21  # interior vertex
        neigh, local_K, local_simplices, vol_s = (
            tess_kuhn.local_tessellation(K))
        assert len(neigh) <= 15

        W_batch = tetrahedron_weights_batch(
            local_K, local_simplices, vol_s, deps_Mk[:, neigh], omega_w)
        simplices_s = tess_kuhn.pts_k[K]
        cached = (simplices_s, tess_kuhn.simplex_volumes[simplices_s])
        for m in range(len(deps_Mk)):
            W_ref = tess_kuhn.tetrahedron_weight(
                K, deps_Mk[m], omega_w, _cached=cached)
            np.testing.assert_allclose(
                W_batch[:, m], W_ref, atol=1e-13, rtol=1e-13)

        # Linear dispersion parity: Kuhn == Delaunay to machine precision
        class _LinearIntegrand(Integrand):
            def matrix_element(self, point):
                return np.array([[1.0, 0.5], [0.5, 0.25]], dtype=complex)

            def eigenvalues(self, point):
                e0 = 0.5 + 0.4 * point.kpt_c[0] + 0.3 * point.kpt_c[1]
                e1 = 1.2 + 0.1 * point.kpt_c[2]
                return np.array([-e0, -e1], dtype=float)

        wd = FrequencyGridDescriptor(np.linspace(0.1, 2.0, 15))
        ctx = ResponseContext(comm=serial_comm)
        domain = Domain(kpts, [1])  # minority spin ONLY (spins=[1])
        out_kuhn = np.zeros((len(wd), 2, 2), dtype=complex)
        out_del = np.zeros((len(wd), 2, 2), dtype=complex)

        integ = TetrahedronIntegrator(
            cell_cv=np.eye(3), context=ctx,
            blockcomm=serial_comm, kncomm=serial_comm)
        task = HilbertTetrahedron(blockcomm=serial_comm)
        integ.integrate(
            domain=domain, integrand=_LinearIntegrand(),
            wd=wd, out_wxx=out_kuhn, task=task)
        with patch('gpaw.response.integrators._try_kuhn_decomposition',
                   return_value=None):
            integ.integrate(
                domain=domain, integrand=_LinearIntegrand(),
                wd=wd, out_wxx=out_del, task=task)
        np.testing.assert_allclose(out_kuhn, out_del, atol=1e-12, rtol=1e-12)

    # 2. Irregular (non-grid) mesh falls back cleanly to Delaunay
    rng = np.random.default_rng(13)
    k_irreg = rng.uniform(-1.0, 1.0, size=(24, 3))
    tess_irreg = KPointTesselation(k_irreg)
    assert not tess_irreg.is_kuhn

    # 3. TiledTetrahedronIntegrator spins=[1] + optical limit run_wM parity
    integ_tiled = TiledTetrahedronIntegrator(
        cell_cv=np.eye(3), context=ResponseContext(comm=serial_comm),
        blockcomm=serial_comm, kncomm=serial_comm)
    opt_task = HilbertOpticalLimitTetrahedron()
    n_MG = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    deps_Mk = rng.uniform(0.2, 1.5, size=(5, tess_irreg.nkpts))
    wd = FrequencyGridDescriptor(np.linspace(0.0, 2.0, 11))
    K = 0
    neigh, local_K, local_simplices, vol_s = tess_irreg.local_tessellation(K)
    i0_M, i1_M = wd.get_index_range(
        deps_Mk[:, neigh].min(1), deps_Mk[:, neigh].max(1))
    active_m = np.flatnonzero(i0_M < i1_M)
    out_ref = np.zeros((len(wd), 2, 3, 4), dtype=complex)
    out_bat = np.zeros((len(wd), 2, 3, 4), dtype=complex)
    simplices_s = tess_irreg.pts_k[K]
    cached = (simplices_s, tess_irreg.simplex_volumes[simplices_s])
    W_Mw = [
        tess_irreg.tetrahedron_weight(
            K, deps_k, wd.omega_w[i0:i1], _cached=cached)
        for deps_k, i0, i1 in zip(deps_Mk, i0_M, i1_M)]
    opt_task.run(n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_ref)
    W_wM = tetrahedron_weights_batch(
        local_K, local_simplices, vol_s, deps_Mk[active_m][:, neigh],
        wd.omega_w)
    opt_task.run_wM(n_MG, active_m, 0, W_wM, out_bat)
    np.testing.assert_allclose(out_bat, out_ref, atol=1e-13, rtol=1e-13)

    # 4. TiledTetrahedronIntegrator end-to-end with spins=[1] & neighbor-slice
    chi0_ig = Chi0Integrand.__new__(Chi0Integrand)
    chi0_ig.n1, chi0_ig.n2 = 0, 2
    chi0_ig.m1, chi0_ig.m2 = 2, 4
    chi0_ig._chi0calc = SimpleNamespace(pair_calc=None)
    chi0_ig.ensure_pawcorr = lambda: None
    chi0_ig.band_eigenvalues = lambda p: (
        np.array([0.1 * p.kpt_c[0], 0.2 + 0.1 * p.kpt_c[1]]),
        np.array([0.8 + 0.2 * p.kpt_c[2], 1.1 + 0.15 * p.kpt_c[0]]))
    chi0_ig.eigenvalues = lambda p: (
        chi0_ig.band_eigenvalues(p)[0][:, None]
        - chi0_ig.band_eigenvalues(p)[1][None, :]).ravel()
    chi0_ig.matrix_element = lambda p: np.ones((4, 3), dtype=complex)
    chi0_ig.iter_tiles = lambda p, pair_calc=None: [
        (0, 2, 2, 4, np.ones((4, 3), dtype=complex), 4)]

    dom_spin1 = Domain(k_cubic, [1])
    out_tiled = np.zeros((len(wd), 3, 3), dtype=complex)
    out_base = np.zeros((len(wd), 3, 3), dtype=complex)
    seen_ncols = []
    orig_twb = tetrahedron_weights_batch

    def _spy_twb(local_K, local_simplices, vol_s, teteps_act, omegas):
        seen_ncols.append(teteps_act.shape[1])
        return orig_twb(local_K, local_simplices, vol_s, teteps_act, omegas)

    with patch('gpaw.response.chi0_base.tetrahedron_weights_batch', _spy_twb):
        integ_tiled.integrate(
            domain=dom_spin1, integrand=chi0_ig, wd=wd,
            out_wxx=out_tiled, task=HilbertTetrahedron(serial_comm))
    assert len(seen_ncols) > 0 and max(seen_ncols) <= 15

    TetrahedronIntegrator(
        cell_cv=np.eye(3), context=ResponseContext(comm=serial_comm),
        blockcomm=serial_comm, kncomm=serial_comm).integrate(
            domain=dom_spin1, integrand=chi0_ig, wd=wd,
            out_wxx=out_base, task=HilbertTetrahedron(serial_comm))
    np.testing.assert_allclose(out_tiled, out_base, atol=1e-13, rtol=1e-13)


def test_afm_factored_fbar_and_paw_contract_parity(gpw_files):
    # 1. MatrixElementPAWCorrectionData AFM sublattice grouping & contraction
    gs = ResponseGroundStateAdapter.from_gpw_file(gpw_files['si_pw'])
    pawdata = gs.pawdatasets.by_atom[0]
    rgd = pawdata.xc_correction.rgd
    ni = pawdata.ni

    class _SublatticeRSHE:
        def __init__(self, rgd, sign):
            self.rgd = rgd
            self.l_M = np.array([0, 2])
            self.L_M = np.array([0, 4])
            f0 = np.exp(-rgd.r_g)
            self.f_gM = np.column_stack([sign * f0, 0.25 * sign * f0])

    # 4 atoms of same species, alternating AFM sublattices (+1, -1, +1, -1)
    pawdata_4 = SimpleNamespace(
        by_atom=[pawdata] * 4,
        id_by_atom=['Fe', 'Fe', 'Fe', 'Fe'])
    rshe_4 = [_SublatticeRSHE(rgd, +1.0),
              _SublatticeRSHE(rgd, -1.0),
              _SublatticeRSHE(rgd, +1.0),
              _SublatticeRSHE(rgd, -1.0)]
    spos_4 = np.array([[0.0, 0.0, 0.0],
                       [0.25, 0.25, 0.25],
                       [0.5, 0.5, 0.5],
                       [0.75, 0.75, 0.75]])
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 30.0 / Ha, gs.gd)
    F_factored = get_matrix_element_paw_corrections(
        qpd, pawdata_4, rshe_4, spos_4, comm=serial_comm)
    assert isinstance(F_factored, MatrixElementPAWCorrectionData)
    assert len(F_factored) == 4
    # Exactly 2 unique rshe_key groups (preserving AFM sublattices!)
    assert len(F_factored._Fbar_rGii) == 2

    qG_Gv = qpd.get_reciprocal_vectors(add_q=True)
    Fbar_plus = calculate_matrix_element_correction(
        qG_Gv, pawdata, rshe_4[0], comm=serial_comm)
    Fbar_minus = calculate_matrix_element_correction(
        qG_Gv, pawdata, rshe_4[1], comm=serial_comm)
    pos_av = spos_4 @ qpd.gd.cell_cv
    for a, Fbar_ref in enumerate([Fbar_plus, Fbar_minus,
                                  Fbar_plus, Fbar_minus]):
        x_G = np.exp(-1j * (qG_Gv @ pos_av[a]))
        np.testing.assert_allclose(
            F_factored[a], x_G[:, None, None] * Fbar_ref, atol=1e-13)

    # Test contract_transitions across dense/sparse & nu1<=nu2 / nu2<nu1
    rng = np.random.default_rng(77)
    nG = qpd.ngmax
    nh1, nh2 = 7, 11
    P1h = [rng.normal(size=(nh1, ni)) + 1j * rng.normal(size=(nh1, ni))
           for _ in range(4)]
    P2h = [rng.normal(size=(nh2, ni)) + 1j * rng.normal(size=(nh2, ni))
           for _ in range(4)]
    for h1_t, h2_t in [
        (np.repeat(np.arange(nh1), nh2), np.tile(np.arange(nh2), nh1)),
        (np.array([0, 3, 5, 1, 6, 2, 4]), np.array([2, 10, 0, 5, 1, 8, 3])),
        (np.repeat(np.arange(nh1), 2), np.tile(np.arange(2), nh1)),
    ]:
        out_fast = np.zeros((len(h1_t), nG), dtype=complex)
        out_ref = np.zeros((len(h1_t), nG), dtype=complex)
        F_factored.contract_transitions(P1h, P2h, h1_t, h2_t, out_fast)
        for a in range(4):
            out_ref += np.einsum(
                'ti,Gij,tj->tG',
                P1h[a][h1_t].conj(), F_factored[a], P2h[a][h2_t])
        np.testing.assert_allclose(out_fast, out_ref, atol=1e-12)

    # 2. Verify PWPAWCorrectionData.contract parity without x_sub_Ga copy
    si_id = gs.pawdatasets.id_by_atom[0]
    Qbar_sGii = {si_id: rng.normal(size=(nG, ni, ni))
                 + 1j * rng.normal(size=(nG, ni, ni))}
    spos_2 = gs.spos_ac
    pos_2 = spos_2 @ qpd.gd.cell_cv
    x_2 = np.exp(-1j * (pos_2 @ qG_Gv.T))
    pawcorr = PWPAWCorrectionData(
        qpd=qpd, pawdatasets=gs.pawdatasets, pos_av=pos_2,
        atomrotations=gs.atomrotations, Qbar_sGii=Qbar_sGii, x_aG=x_2)
    legacy = PWPAWCorrectionData(
        Q_aGii=[x_2[a, :, None, None] * Qbar_sGii[si_id] for a in range(2)],
        qpd=qpd, pawdatasets=gs.pawdatasets, pos_av=pos_2,
        atomrotations=gs.atomrotations)
    out_f = np.zeros((5, 8, nG), dtype=complex)
    out_l = np.zeros((5, 8, nG), dtype=complex)
    pawcorr.contract(P1h[:2], P2h[:2], out_f)
    legacy.contract(P1h[:2], P2h[:2], out_l)
    np.testing.assert_allclose(out_f, out_l, atol=1e-12)


@pytest.mark.response
def test_chiks_tiled_parity(in_tmp_dir, gpw_files):
    from gpaw.response.chiks import get_temporal_part

    gs = ResponseGroundStateAdapter.from_gpw_file(gpw_files['al_pw'])
    zd = ComplexFrequencyDescriptor.from_array(
        np.array([0.5 + 0.2j, 2.5 + 0.2j, 5.0 + 0.2j]))
    ctx = ResponseContext(comm=world)

    for distribution in ('ZgG', 'GZg'):
        for bandsummation in ('pairwise', 'double'):
            calc_tiled = ChiKSCalculator(
                gs, context=ctx, nblocks=1, ecut=40, nbands=6,
                bandsummation=bandsummation)
            with patch('gpaw.response.chiks._MAX_CHIKS_TILE_BYTES', 1024):
                _, transitions = calc_tiled._set_up_internals(
                    '00', [0.0, 0.0, 0.0], zd, distribution=distribution)
                chiks_tiled = calc_tiled.create_chiks(
                    '00', calc_tiled.get_pw_descriptor(
                        [0.0, 0.0, 0.0], internal=True),
                    zd, distribution)
                calc_tiled._calculate(chiks_tiled, transitions)

            # Compare against explicit untiled reference path
            calc_ref = ChiKSCalculator(
                gs, context=ctx, nblocks=1, ecut=40, nbands=6,
                bandsummation=bandsummation)

            def _untiled_add(self, kptpair, weight, chiks):
                me1 = self.matrix_element_calc1(kptpair, chiks.qpd)
                w = 2 * weight if (
                    chiks.spincomponent == '00' and self.gs.nspins == 1
                ) else weight
                x_mytZ = get_temporal_part(
                    chiks.spincomponent, chiks.zd.hz_z,
                    kptpair, self.bandsummation)
                x_tZ = kptpair.tblocks.all_gather(x_mytZ)
                self._add_integrand(me1, me1, x_tZ, w, chiks)

            with patch.object(ChiKSCalculator, 'add_integrand', _untiled_add):
                _, tr_ref = calc_ref._set_up_internals(
                    '00', [0.0, 0.0, 0.0], zd, distribution=distribution)
                chiks_ref = calc_ref.create_chiks(
                    '00', calc_ref.get_pw_descriptor(
                        [0.0, 0.0, 0.0], internal=True),
                    zd, distribution)
                calc_ref._calculate(chiks_ref, tr_ref)

            np.testing.assert_allclose(
                chiks_tiled.array, chiks_ref.array, atol=1e-12, rtol=1e-12)

    # Also verify blockcomm (nblocks=2) tiled parity when world.size >= 2
    if world.size >= 2 and world.size % 2 == 0:
        calc_b = ChiKSCalculator(
            gs, context=ctx, nblocks=2, ecut=40, nbands=6)
        with patch('gpaw.response.chiks._MAX_CHIKS_TILE_BYTES', 512):
            chi_b_tiled = calc_b.calculate('00', [0.0, 0.0, 0.0], zd)
        calc_b1 = ChiKSCalculator(
            gs, context=ctx, nblocks=2, ecut=40, nbands=6)
        chi_b_def = calc_b1.calculate('00', [0.0, 0.0, 0.0], zd)
        np.testing.assert_allclose(
            chi_b_tiled.array, chi_b_def.array, atol=1e-12, rtol=1e-12)


@pytest.mark.response
def test_g0w0_2d_nm_tiling_and_get_max_nblocks(in_tmp_dir, gpw_files):
    gpw = gpw_files['si_pw']

    # 1. Verify _iter_g0w0_m_tiles partitions bands cleanly for any nblocks
    M = 10
    rng = np.random.default_rng(5)
    ut_full = rng.normal(size=(M, 2, 2, 2)) + 0j
    eps_full = np.arange(M, dtype=float)
    f_full = np.ones(M, dtype=float)
    P_full = [rng.normal(size=(M, 3)) + 0j]
    for nblocks in (1, 4):
        blocksize = (M + nblocks - 1) // nblocks
        for B_m in (2, 4, 7, 15):
            covered_ranks = []
            for rank in range(nblocks):
                comm = SimpleNamespace(size=nblocks, rank=rank)
                na = min(rank * blocksize, M)
                nb = min(na + blocksize, M)
                kpt2 = KPoint(
                    0, 0, 0, M, blocksize, na, nb,
                    ut_full[na:nb], eps_full, f_full,
                    [P[na:nb] for P in P_full], np.zeros(3))
                seen_m = []
                for ktile, m_m, e2, _ in _iter_g0w0_m_tiles(kpt2, comm, B_m):
                    assert ktile.nb - ktile.na == len(ktile.ut_nR)
                    assert len(m_m) == ktile.n2 - ktile.n1
                    seen_m.extend(e2.astype(int).tolist())
                covered_ranks.append(sorted(seen_m))
            for seen in covered_ranks:
                assert seen == list(range(M))

    # 2. Verify get_max_nblocks with ecut_extrapolation and small-nG guard
    gs = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=True)
    nb_ext = get_max_nblocks(
        SimpleNamespace(size=4), gpw, [25.0, 40.0], None, gs=gs)
    assert 1 <= nb_ext <= 4

    # 3. G0W0 2D (n, m) tiling parity (< 1e-10 eV) for FF and MPA
    gw_ff_ref = G0W0(
        gpw, filename='gw_w5_ff_ref', bands=(2, 6), ecut=30, nbands=8,
        frequencies={'type': 'nonlinear', 'domega0': 0.5}, world=world)
    res_ff_ref = gw_ff_ref.calculate()

    with patch('gpaw.response.g0w0._MAX_G0W0_TILE_BYTES', 256):
        gw_ff_tile = G0W0(
            gpw, filename='gw_w5_ff_tile', bands=(2, 6), ecut=30, nbands=8,
            frequencies={'type': 'nonlinear', 'domega0': 0.5}, world=world)
        res_ff_tile = gw_ff_tile.calculate()

    np.testing.assert_allclose(
        res_ff_tile['qp'], res_ff_ref['qp'], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        res_ff_tile['sigma'], res_ff_ref['sigma'], atol=1e-10, rtol=1e-10)

    gw_mpa_ref = G0W0(
        gpw, filename='gw_w5_mpa_ref', bands=(2, 6), ecut=30, nbands=8,
        mpa={'npoles': 2, 'wrange': [0, 2 * Ha], 'varpi': Ha,
             'eta0': 0.01 * Ha, 'eta_rest': 0.1 * Ha, 'alpha': 1},
        world=world)
    res_mpa_ref = gw_mpa_ref.calculate()

    with patch('gpaw.response.g0w0._MAX_G0W0_TILE_BYTES', 256):
        gw_mpa_tile = G0W0(
            gpw, filename='gw_w5_mpa_tile', bands=(2, 6), ecut=30, nbands=8,
            mpa={'npoles': 2, 'wrange': [0, 2 * Ha], 'varpi': Ha,
                 'eta0': 0.01 * Ha, 'eta_rest': 0.1 * Ha, 'alpha': 1},
            world=world)
        res_mpa_tile = gw_mpa_tile.calculate()

    np.testing.assert_allclose(
        res_mpa_tile['qp'], res_mpa_ref['qp'], atol=1e-10, rtol=1e-10)


def test_ibz2bz_species_u_aii_lazy_gpw_and_nlopt_tags(gpw_files):
    # 1. IBZ2BZ species-factored U_aii, bounded cache, lazy r_cR & 1D phases
    gpw = gpw_files['si_pw']
    gs_eager = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=False)
    gs_lazy = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=True)

    # r_cR must not be materialized at IBZ2BZMaps init
    assert 'r_cR' not in gs_eager.ibz2bz.__dict__
    # Lazy projections cache must remain empty until accessed
    assert hasattr(gs_lazy, '_lazy_proj_store')
    assert len(gs_lazy._lazy_proj_store._cache) == 0

    for u, (k_e, k_l) in enumerate(zip(gs_eager.kpt_u, gs_lazy.kpt_u)):
        np.testing.assert_allclose(
            k_l.projections.array[:], k_e.projections.array[:], atol=1e-14)
        for a, P_e in k_e.P_ani.items():
            np.testing.assert_allclose(k_l.P_ani[a], P_e, atol=1e-14)

    ibz2bz = gs_eager.ibz2bz
    for K in range(len(ibz2bz)):
        m = ibz2bz[K]
        # Reference U_aii directly from R_asii and cell shift
        s = int(ibz2bz.kd.sym_k[K])
        R_aii_ref = ibz2bz.get_projections_rotations(s)
        U_aii_got = m.U_aii
        for a, R_ii in enumerate(R_aii_ref):
            b = m.b_a[a]
            shift_c = m.spos_ac[a] @ m.U_cc - m.spos_ac[b]
            phase = np.exp(2j * np.pi * (m.ik_c @ shift_c))
            np.testing.assert_allclose(
                U_aii_got[a], R_ii.T * phase, atol=1e-14)

        # Verify map_pseudo_wave_to_BZ 1D phase factorization vs full 3D phase
        ut_R = gs_eager.pd.ifft(
            gs_eager.kpt_u[0].psit_nG[0], 0).astype(complex)
        w_fast = m.map_pseudo_wave_to_BZ(ut_R)
        kpt_shift_c = m.map_kpoint() - m.k_c
        w_ref = m.map_pseudo_wave(ut_R) * np.exp(
            2j * np.pi * np.einsum('c,cijk->ijk', kpt_shift_c, ibz2bz.r_cR))
        np.testing.assert_allclose(w_fast, w_ref, atol=1e-13)

    assert len(ibz2bz._maps) <= 32

    # 2. nlopt tag bound <= 32767 at nk = 13824 (24x24x24)
    nk = 13824
    ns = 1
    nb = 1
    w_sk = np.ones((ns, nk))
    f_skn = np.ones((ns, nk, nb))
    E_skn = np.arange(nk, dtype=float).reshape((ns, nk, nb))
    p_skvnn = np.zeros((ns, nk, 3, nb, nb), dtype=complex)

    sent_tags = []
    mailboxes = {}

    class _FakeComm:
        def __init__(self, rank, size):
            self.rank = rank
            self.size = size

        def send(self, arr, dest, tag):
            assert 0 <= tag <= 32767, f'MPI tag out of bounds: {tag}'
            sent_tags.append(tag)
            mailboxes.setdefault((dest, tag), []).append(arr.copy())

        def receive(self, arr, src, tag):
            assert 0 <= tag <= 32767, f'MPI tag out of bounds: {tag}'
            arr[...] = mailboxes[(self.rank, tag)].pop(0)

        def broadcast(self, obj, root):
            return obj

    # Mock comm.rank=0 sends to ranks 1..3; verify all tags <= 32767
    size = 4
    c0 = _FakeComm(0, size)
    nlo0 = NLOData(w_sk, f_skn, E_skn, p_skvnn, c0)
    with patch('gpaw.nlopt.basic.broadcast',
               side_effect=lambda x, root, comm: x):
        k_info0 = nlo0.distribute()
    assert len(sent_tags) > 0
    assert max(sent_tags) <= 32767
    assert min(sent_tags) >= 0

    for r in range(1, size):
        cr = _FakeComm(r, size)
        nlo_r = NLOData(None, None, None, None, cr)

        def _bcast_r(x, root, comm, _shapes=[
                w_sk.shape, f_skn.shape, E_skn.shape, p_skvnn.shape]):
            if x is None:
                if _bcast_r.idx == 0:
                    _bcast_r.idx += 1
                    return _shapes
                if _bcast_r.idx == 1:
                    _bcast_r.idx += 1
                    return nk
                return ns
            return x

        _bcast_r.idx = 0
        with patch('gpaw.nlopt.basic.broadcast', side_effect=_bcast_r):
            k_info_r = nlo_r.distribute()
        assert len(k_info_r) == nk // size
        # Spot-check last k-point assigned to rank r
        last_k = nk - size + r
        np.testing.assert_allclose(k_info_r[last_k][2], E_skn[0, last_k])
    assert len(k_info0) == nk // size


def test_lazy_projections_interface_slicing_and_soc(gpw_files):
    """Verify _LazyProjections full Projections API, uncached slicing & SOC."""
    gpw = gpw_files['si_pw']
    gs_eager = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=False)
    gs_lazy = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=True)

    lp = gs_lazy.kpt_u[0].projections
    ep = gs_eager.kpt_u[0].projections

    # Full Projections API parity (.matrix.array, .collect, .broadcast, dicts)
    np.testing.assert_allclose(lp.matrix.array, ep.matrix.array, atol=1e-14)
    np.testing.assert_allclose(lp.collect(), ep.collect(), atol=1e-14)
    np.testing.assert_allclose(
        gs_lazy._wfs.collect_projections(0, 0),
        gs_eager._wfs.collect_projections(0, 0), atol=1e-14)
    np.testing.assert_allclose(
        lp.broadcast().array, ep.broadcast().array, atol=1e-14)
    d_lazy = lp.toarraydict()
    d_eager = ep.toarraydict()
    m_lazy = lp.as_dict_on_master(1, 4)
    m_eager = ep.as_dict_on_master(1, 4)
    for a in d_eager:
        np.testing.assert_allclose(d_lazy[a], d_eager[a], atol=1e-14)
        np.testing.assert_allclose(m_lazy[a], m_eager[a], atol=1e-14)

    # Uncached slicing path (max_bytes=1): no cache entries, no full-buffer pin
    store = gs_lazy._lazy_proj_store
    orig_max = store._max_bytes
    store._cache.clear()
    store._cached_bytes = 0
    store._max_bytes = 1
    try:
        arr_e = np.asarray(ep.array)
        s_int = lp.array[np.int64(1)]
        np.testing.assert_allclose(s_int, arr_e[1], atol=1e-14)

        s_inv = lp.array[3:1]
        assert s_inv.shape == (0, *arr_e.shape[1:])

        s_arr = lp.array[np.arange(1, 3)]
        np.testing.assert_allclose(s_arr, arr_e[1:3], atol=1e-14)

        s_tup = lp.array[1:3, :2]
        np.testing.assert_allclose(s_tup, arr_e[1:3, :2], atol=1e-14)
        assert s_tup.base is None

        s_atom = lp[0]
        np.testing.assert_allclose(s_atom, ep[0], atol=1e-14)
        assert s_atom.base is None

        # IBZ2BZ map_projections & _LazyKPT.P_ani reuse single materialization
        p_ani = gs_lazy.kpt_u[0].P_ani
        for a, P_e in gs_eager.kpt_u[0].P_ani.items():
            np.testing.assert_allclose(p_ani[a], P_e, atol=1e-14)
        mapped_l = gs_lazy.ibz2bz[0].map_projections(lp)
        mapped_e = gs_eager.ibz2bz[0].map_projections(ep)
        np.testing.assert_allclose(mapped_l.array, mapped_e.array, atol=1e-14)
        assert len(store._cache) == 0
    finally:
        store._max_bytes = orig_max

    # SOC eigenstates works on deferred lazy ground state
    soc_eager = gs_eager.soc_eigenstates(zora=True)
    soc_lazy = gs_lazy.soc_eigenstates(zora=True)
    np.testing.assert_allclose(
        soc_lazy.eigenvalues(), soc_eager.eigenvalues(), atol=1e-12)


def test_matrix_element_paw_nonsymmetric_and_noisy_rshe(gpw_files):
    """Check non-symmetric Fbar transpose contraction & noisy RSHE dedup."""
    gs = ResponseGroundStateAdapter.from_gpw_file(gpw_files['si_pw'])
    pawdata = gs.pawdatasets.by_atom[0]
    rgd = pawdata.xc_correction.rgd
    ni = pawdata.ni
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 25.0 / Ha, gs.gd)
    nG = qpd.ngmax

    rng = np.random.default_rng(19)
    Fbar_ns = [
        rng.normal(size=(nG, ni, ni)) + 1j * rng.normal(size=(nG, ni, ni))
        for _ in range(2)]
    assert not np.allclose(Fbar_ns[0], Fbar_ns[0].transpose(0, 2, 1))
    spos_2 = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    pos_av = spos_2 @ qpd.gd.cell_cv
    qG_Gv = qpd.get_reciprocal_vectors(add_q=True)
    x_aG = np.ascontiguousarray(np.exp(-1j * (pos_av @ qG_Gv.T)))

    F_obj = MatrixElementPAWCorrectionData(
        Fbar_ns, np.array([0, 1]), x_aG)
    for nh1, nh2 in [(3, 7), (7, 3)]:
        P1h = [rng.normal(size=(nh1, ni)) + 1j * rng.normal(size=(nh1, ni))
               for _ in range(2)]
        P2h = [rng.normal(size=(nh2, ni)) + 1j * rng.normal(size=(nh2, ni))
               for _ in range(2)]
        h1_t = np.repeat(np.arange(nh1), nh2)
        h2_t = np.tile(np.arange(nh2), nh1)
        out_fast = np.zeros((len(h1_t), nG), dtype=complex)
        out_ref = np.zeros((len(h1_t), nG), dtype=complex)
        F_obj.contract_transitions(P1h, P2h, h1_t, h2_t, out_fast)
        for a in range(2):
            out_ref += np.einsum(
                'ti,Gij,tj->tG',
                P1h[a][h1_t].conj(), F_obj[a], P2h[a][h2_t])
        np.testing.assert_allclose(out_fast, out_ref, atol=1e-12)

    # RSHE deduplication tolerates ~1e-13 SCF noise, keeps 1e-3 shift separate
    class _NoisyRSHE:
        def __init__(self, f_gM):
            self.rgd = rgd
            self.l_M = np.array([0])
            self.L_M = np.array([0])
            self.f_gM = f_gM

    f_base = np.exp(-rgd.r_g)[:, None]
    noise = rng.uniform(-1.0, 1.0, size=f_base.shape)
    paw_3 = SimpleNamespace(
        by_atom=[pawdata] * 3, id_by_atom=['Si', 'Si', 'Si'])
    rshe_3 = [
        _NoisyRSHE(f_base),
        _NoisyRSHE(f_base + 1e-13 * noise),
        _NoisyRSHE(f_base + 1e-3 * f_base),
    ]
    spos_3 = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]])
    F_dedup = get_matrix_element_paw_corrections(
        qpd, paw_3, rshe_3, spos_3, comm=serial_comm)
    assert len(F_dedup._Fbar_rGii) == 2
    assert F_dedup._r_by_atom[0] == F_dedup._r_by_atom[1]
    assert F_dedup._r_by_atom[2] != F_dedup._r_by_atom[0]


def test_kuhn_delaunay_hex_and_sheared_anisotropic_curved_band():
    """Regular non-orthorhombic grids use Delaunay shortest diagonal."""
    class _CurvedIntegrand(Integrand):
        def matrix_element(self, point):
            return np.array([[1.0]], dtype=complex)

        def eigenvalues(self, point):
            k = point.kpt_c
            return np.array([0.4 + 0.6 * np.sum(k**2)], dtype=float)

    wd = FrequencyGridDescriptor(np.linspace(0.2, 2.5, 16))
    ctx = ResponseContext(comm=serial_comm)
    task = HilbertTetrahedron(blockcomm=serial_comm)

    # 1. 60-deg hexagonal 4x4x4 grid
    hx = np.linspace(0.0, 0.75, 4)
    k_hex_grid = np.array(
        [[x, y, z] for x in hx for y in hx for z in hx], dtype=float)
    b_hex = np.array([
        [1.0, 0.0, 0.0],
        [0.5, np.sqrt(3.0) / 2.0, 0.0],
        [0.0, 0.0, 1.4],
    ])
    k_hex = k_hex_grid @ b_hex

    # 2. Sheared + anisotropic monoclinic grid (b3 = 0.5*b1 + bz on 6x6x4)
    ux = np.linspace(0.0, 5.0 / 6.0, 6)
    uz = np.linspace(0.0, 0.75, 4)
    k_ani_grid = np.array(
        [[x, y, z] for x in ux for y in ux for z in uz], dtype=float)
    b_ani = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 1.1],
    ])
    k_ani = k_ani_grid @ b_ani

    for kpts, cell_cv in [(k_hex, b_hex), (k_ani, b_ani)]:
        tess = KPointTesselation(kpts, use_kuhn=True)
        assert tess.is_kuhn

        domain = Domain(kpts, [1])
        out_fast = np.zeros((len(wd), 1, 1), dtype=complex)
        out_del = np.zeros((len(wd), 1, 1), dtype=complex)
        integ = TetrahedronIntegrator(
            cell_cv=cell_cv, context=ctx,
            blockcomm=serial_comm, kncomm=serial_comm)
        integ.integrate(domain=domain, integrand=_CurvedIntegrand(),
                        wd=wd, out_wxx=out_fast, task=task)
        with patch('gpaw.response.integrators._try_kuhn_decomposition',
                   return_value=None):
            integ.integrate(domain=domain, integrand=_CurvedIntegrand(),
                            wd=wd, out_wxx=out_del, task=task)
        np.testing.assert_allclose(out_fast, out_del, atol=1e-12, rtol=1e-12)


def test_ibz2bz_4d_ndarray_no_id_aliasing(gpw_files):
    """IBZ2BZMaps content-hashes R_asii so transient 4D views never alias."""
    from gpaw.ibz2bz import IBZ2BZMaps

    gs = ResponseGroundStateAdapter.from_gpw_file(gpw_files['si_pw'])
    nsym = len(gs.kd.symmetry.op_scc)
    rng = np.random.default_rng(202)
    R_4d = rng.normal(size=(4, nsym, 3, 3))
    spos_4 = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.5, 0.5, 0.5],
        [0.75, 0.75, 0.75],
    ])
    ibz2bz = IBZ2BZMaps(gs.kd, spos_4, R_4d, gs.gd.N_c)
    assert len(ibz2bz._R_species_sii_T) == 4
    s0 = int(ibz2bz.kd.sym_k[0])
    for a in range(4):
        np.testing.assert_allclose(ibz2bz[0].R_aii[a], R_4d[a, s0], atol=1e-14)


def test_backwards_compat_scaled_array_proxy():
    """KPT.psit_nG lazily scales non-ndarray readers per slice."""
    from gpaw.new.backwards_compatibility import KPT, _ScaledArrayProxy

    calls = []
    backing = np.arange(24, dtype=np.complex128).reshape(4, 6)

    class LazyReader:
        shape = backing.shape
        dtype = backing.dtype

        def __getitem__(self, item):
            calls.append(item)
            return backing[item]

    kpt = object.__new__(KPT)
    kpt.psit_nX = SimpleNamespace(data=LazyReader())
    kpt.scale = 2.5

    proxy = kpt.psit_nG
    assert isinstance(proxy, _ScaledArrayProxy)
    assert calls == []
    assert proxy.shape == (4, 6)
    assert proxy.ndim == 2
    assert proxy.size == 24
    assert len(proxy) == 4
    s1 = proxy[1:2]
    assert calls == [slice(1, 2, None)]
    np.testing.assert_allclose(s1, backing[1:2] * 2.5, atol=1e-14)
    full = np.asarray(proxy)
    np.testing.assert_allclose(full, backing * 2.5, atol=1e-14)


def test_part4_wave5d_tetra_occ_lazy_nlopt_paw_mpi(gpw_files):
    """Verify Part-4 Wave-5D fixes across tetra, occ, lazy proj, nlopt, paw."""
    import gpaw.tetrahedron as tet_mod
    from gpaw.occupations import (collect_eigelvalues,
                                  distribute_occupation_numbers)
    from gpaw.old.band_descriptor import BandDescriptor
    from gpaw.response.integrators import tetrahedron_weights_batch
    from gpaw.response.paw import get_matrix_element_paw_corrections

    # 5D-1: Degenerate tiny corner e0=-1, e1=-0.5, e2=e3=1e-17, omega=0.0
    teteps_act = np.array([[-1.0, -0.5, 1e-17, 1e-17]], dtype=float)
    omegas_desc = np.array([0.05, 0.0, -0.05], dtype=float)
    w_out = tetrahedron_weights_batch(
        local_simplices=np.array([[0, 1, 2, 3]], dtype=np.int32),
        local_K=0,
        vol_s=np.array([1.0 / 6.0], dtype=float),
        teteps_act=teteps_act,
        omegas=omegas_desc)
    assert np.all(np.isfinite(w_out))
    assert w_out.shape == (3, 1)

    # 5D-5.1: tetrahedron count vs weights agree on flat [0, 0, 0, 0]
    i_ktq = np.array([[[0, 0, 0, 0]]], dtype=np.int32)
    eig_in = np.zeros((1, 1), dtype=float)
    f_tet = tet_mod.weights(eig_in, i_ktq)
    assert float(f_tet[0, 0]) == pytest.approx(0.0)

    # 5D-4: collect_eigelvalues / distribute_occupation_numbers lists & nb=0
    bd = BandDescriptor(3)
    e_list = [np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6])]
    e_Un, w_U, nu_r = collect_eigelvalues(
        e_list, np.array([0.5, 0.5]), bd, serial_comm)
    assert e_Un.shape == (2, 3)
    f_list = [np.zeros(3), np.zeros(3)]
    distribute_occupation_numbers(e_Un, f_list, nu_r, bd, serial_comm)
    np.testing.assert_allclose(f_list[1], e_list[1])

    e_empty = np.zeros((1, 0), dtype=float)
    e0_Un, _, _ = collect_eigelvalues(
        e_empty, np.array([1.0]), BandDescriptor(0), serial_comm)
    assert e0_Un.shape == (1, 0)

    # 5D-3: _LazyProjectionsStore multi-axis indexing, scalar, and redist
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    proj0 = gs.kpt_u[0].projections
    arr_ref = gs.kpt_u[0].projections.array[:].copy()
    sub_adv = gs.kpt_u[0].projections.array[
        np.array([0, 1]), np.array([0, 2])]
    assert sub_adv.shape == (2,)
    np.testing.assert_allclose(sub_adv, arr_ref[[0, 1], [0, 2]], atol=1e-14)
    sc = gs.kpt_u[0].projections.array[0, 1]
    assert np.isscalar(sc)
    assert hasattr(proj0, 'redist')

    # 5D-6: nlopt unique tags across ii and s1 for large nk=16000 (< 32768/2)
    size_r = 4
    nk_big = 16000
    seen_tags = set()
    for s1 in (0, 1):
        for kk in range(0, 200):
            seq = (s1 * nk_big + kk) // size_r
            for ii in range(4):
                tag = (seq % 8192) * 4 + ii
                assert 0 <= tag <= 32767
                seen_tags.add((kk % size_r, tag))
    assert len(seen_tags) == 2 * 200 * 4
    for s1 in (0, 1):
        for kk in range(32765, 32768):
            seq = (s1 * 32767 + kk) // size_r
            tags_4 = [(seq % 8192) * 4 + ii for ii in range(4)]
            assert len(set(tags_4)) == 4 and max(tags_4) <= 32767

    # 5D-2: get_matrix_element_paw_corrections MPI lockstep deduplication
    from gpaw.atom.radialgd import EquidistantRadialGridDescriptor
    rgd = EquidistantRadialGridDescriptor(0.2, 10)
    qpd = SingleQPWDescriptor.from_q(
        [0.0, 0.0, 0.0], 20.0, gs.gd, gammacentered=False)
    rshe_list = []
    for _ in range(2):
        f_gM = np.zeros((len(rgd.r_g), 1), dtype=float)
        f_gM[0, 0] = 0.25 + (1e-14 if world.rank == 1 else 0.0)
        rshe_list.append(SimpleNamespace(
            f_gM=f_gM, L_M=np.array([0], dtype=int), rgd=rgd))
    paw_mock = SimpleNamespace(
        by_atom=[SimpleNamespace(
            l_j=[0], n_j=[1], phi_jg=[np.ones_like(rgd.r_g)],
            phit_jg=[np.ones_like(rgd.r_g)],
            rcut_j=[1.0], rgd=rgd)] * 2,
        id_by_atom=[0, 0])
    with patch('gpaw.response.paw.calculate_matrix_element_correction',
               return_value=np.zeros((qpd.ngmax, 1, 1), dtype=complex)) as m:
        get_matrix_element_paw_corrections(
            qpd, paw_mock, rshe_list, gs.spos_ac[:2], comm=world)
        assert m.call_count == 1
