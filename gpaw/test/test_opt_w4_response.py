from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import gpaw.response.pw_parallelization as pwp
from gpaw.cgpaw import evaluate_mpa_poly
from gpaw.mpi import SerialCommunicator, serial_comm, world
from gpaw.response.bse import _get_local_ranks
from gpaw.response.chi0_base import (Chi0Integrand, TiledPointIntegrator,
                                     TiledTetrahedronIntegrator)
from gpaw.response.mpa_interpolation import fit_residue, pade_solve
from gpaw.response.paw import PWPAWCorrectionData


class _DummyPAWDatasets:
    def __init__(self, id_by_atom):
        self.id_by_atom = list(id_by_atom)
        self.by_atom = [None] * len(self.id_by_atom)
        self.by_species = {s: None for s in set(self.id_by_atom)}


class _DummyAtomRotations:
    def __init__(self, R_by_species, id_by_atom):
        self._R = R_by_species
        self._id = id_by_atom

    def get_by_a(self, a):
        return SimpleNamespace(R_sii=self._R[self._id[a]])


def test_species_paw_correction_and_contract():
    rng = np.random.default_rng(42)
    id_by_atom = ['A', 'B', 'A', 'A', 'B']
    natoms = len(id_by_atom)
    nG = 19
    ni_by_s = {'A': 5, 'B': 3}

    Qbar_sGii = {
        s: rng.normal(size=(nG, ni, ni)) + 1j * rng.normal(size=(nG, ni, ni))
        for s, ni in ni_by_s.items()}
    pos_av = rng.normal(size=(natoms, 3))
    G_Gv = rng.normal(size=(nG, 3))
    x_aG = np.exp(-1j * (pos_av @ G_Gv.T))

    # Orthogonal rotation matrices per species
    R_by_s = {}
    for s, ni in ni_by_s.items():
        q0, _ = np.linalg.qr(rng.normal(size=(ni, ni)))
        q1, _ = np.linalg.qr(rng.normal(size=(ni, ni)))
        R_by_s[s] = np.stack([q0, q1], axis=0)

    pawdatasets = _DummyPAWDatasets(id_by_atom)
    atomrotations = _DummyAtomRotations(R_by_s, id_by_atom)

    factored = PWPAWCorrectionData(
        qpd=None, pawdatasets=pawdatasets, pos_av=pos_av,
        atomrotations=atomrotations, Qbar_sGii=Qbar_sGii, x_aG=x_aG)
    Q_ref_list = [
        x_aG[a, :, None, None] * Qbar_sGii[id_by_atom[a]]
        for a in range(natoms)]
    legacy = PWPAWCorrectionData(
        Q_aGii=Q_ref_list, qpd=None, pawdatasets=pawdatasets,
        pos_av=pos_av, atomrotations=atomrotations)

    assert len(factored.Qbar_sGii) == 2
    for q_f, q_l in zip(factored.Q_aGii, legacy.Q_aGii):
        np.testing.assert_allclose(q_f, q_l, atol=1e-13)

    M_vv, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    for sign in (1, -1):
        f_rem = factored.remap(M_vv, G_Gv, sym=1, sign=sign)
        l_rem = legacy.remap(M_vv, G_Gv, sym=1, sign=sign)
        assert f_rem.Qbar_sGii is not None
        for q_f, q_l in zip(f_rem.Q_aGii, l_rem.Q_aGii):
            np.testing.assert_allclose(q_f, q_l, atol=1e-12)

    G_sub = np.array([0, 3, 7, 11, 18])
    f_red = factored.reduce_ecut(G_sub)
    l_red = legacy.reduce_ecut(G_sub)
    assert f_red.almost_equal(legacy, G_sub)
    assert f_red.almost_equal(l_red, np.arange(len(G_sub)))

    for Bn, Bm in [(4, 9), (9, 4), (1, 7), (7, 1)]:
        P1_ani = [
            rng.normal(size=(Bn, ni_by_s[s]))
            + 1j * rng.normal(size=(Bn, ni_by_s[s]))
            for s in id_by_atom]
        P2_ami = [
            rng.normal(size=(Bm, ni_by_s[s]))
            + 1j * rng.normal(size=(Bm, ni_by_s[s]))
            for s in id_by_atom]

        C_f = factored.multiply(P1_ani, band=0)
        C_l = legacy.multiply(P1_ani, band=0)
        for cf, cl in zip(C_f, C_l):
            np.testing.assert_allclose(cf, cl, atol=1e-12)

        out_f = np.zeros((Bn, Bm, nG), dtype=complex)
        out_l = np.zeros((Bn, Bm, nG), dtype=complex)
        factored.contract(P1_ani, P2_ami, out_f)
        legacy.contract(P1_ani, P2_ami, out_l)
        np.testing.assert_allclose(out_f, out_l, atol=1e-11)


def test_mpa_bini_multiscale_aberth_and_nan():
    rng = np.random.default_rng(7)
    # Roots spanning 7+ decades (Drude + plasmon + semicore) at npols=6 and 16
    for npols in (6, 12, 16):
        exps = np.linspace(-4.0, 3.5, npols)
        roots = -(10.0**exps) * (1.0 + 0.15j * rng.uniform(0.1, 1.0, npols))
        poly = np.poly(roots)[::-1]  # ascending power order: b_0..b_np
        b_GGm = np.zeros((2, 2, npols + 1), dtype=np.complex128)
        b_GGm[0, 0] = poly
        b_GGm[0, 1] = np.poly(roots * 0.5)[::-1]
        # Exact zero root + nonzero roots
        roots_z = roots.copy()
        roots_z[0] = 0.0
        roots_z[1] = 0.0
        b_GGm[1, 0] = np.poly(roots_z)[::-1]
        # NaN entry must trigger fallback_GG == 1 instead of returning NaN
        b_GGm[1, 1] = poly
        b_GGm[1, 1, 1] = np.nan

        E_GGp = np.empty((2, 2, npols), dtype=np.complex128)
        fallback_GG = np.empty((2, 2), dtype=np.uint8)
        evaluate_mpa_poly(b_GGm, E_GGp, fallback_GG)

        assert fallback_GG[0, 0] == 0
        assert fallback_GG[0, 1] == 0
        assert fallback_GG[1, 0] == 0
        assert fallback_GG[1, 1] == 1

        for idx, r_ref in [((0, 0), roots),
                           ((0, 1), roots * 0.5),
                           ((1, 0), roots_z)]:
            got = np.sort_complex(E_GGp[idx])
            ref = np.sort_complex(r_ref)
            np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-11)


def test_mpa_fit_residue_chunked_parity():
    rng = np.random.default_rng(123)
    npols = 6
    nw = 2 * npols
    nG1, nG2 = 17, 13
    omega_w = np.linspace(0.1, 12.0, nw) + 0.05j
    E_pGG = (
        rng.uniform(0.2, 10.0, size=(npols, nG1, nG2))
        - 1j * rng.uniform(0.01, 0.5, size=(npols, nG1, nG2)))
    R_true = (rng.normal(size=(npols, nG1, nG2))
              + 1j * rng.normal(size=(npols, nG1, nG2)))
    X_wGG = np.sum(
        2.0 * E_pGG[:, None, :, :] * R_true[:, None, :, :]
        / (omega_w[None, :, None, None]**2 - E_pGG[:, None, :, :]**2),
        axis=0)
    npr_GG = np.full((nG1, nG2), npols, dtype=int)
    npr_GG[0, 0] = 3
    npr_GG[5, 7] = 1

    # Compare chunked fit_residue against explicit unchunked solve
    R_got = fit_residue(npr_GG, omega_w, X_wGG, E_pGG)
    assert R_got.shape == (npols, nG1, nG2)

    E_pGG_2, npr_2 = pade_solve(X_wGG, omega_w**2)
    assert E_pGG_2.shape == (nG1, nG2, npols)
    assert npr_2.shape == (nG1, nG2)

    for g1 in range(nG1):
        for g2 in range(nG2):
            k = int(npr_GG[g1, g2])
            e_sub = E_pGG[:k, g1, g2]
            A = 2.0 * e_sub[None, :] / (
                omega_w[:, None]**2 - e_sub[None, :]**2)
            A_H = A.conj().T
            r_ref = np.linalg.solve(A_H @ A, A_H @ X_wGG[:, g1, g2])
            np.testing.assert_allclose(R_got[:k, g1, g2], r_ref, atol=1e-13)
            np.testing.assert_allclose(R_got[k:, g1, g2], 0.0, atol=1e-14)
            if k == npols:
                np.testing.assert_allclose(
                    R_got[:k, g1, g2], R_true[:k, g1, g2], atol=1e-6)


def test_get_local_ranks_env_and_fallback():
    fake_comm = SimpleNamespace(size=1024, rank=0)
    clean_env = {
        k: v for k, v in {}.items()
    }
    with patch.dict('os.environ', clean_env, clear=True):
        with patch('os.cpu_count', return_value=64):
            assert _get_local_ranks(fake_comm) == 64

    with patch.dict('os.environ', {'PALS_LOCAL_SIZE': '32'}, clear=True):
        assert _get_local_ranks(fake_comm) == 32

    with patch.dict('os.environ', {'OMPI_COMM_WORLD_LOCAL_SIZE': '16'},
                    clear=True):
        assert _get_local_ranks(fake_comm) == 16

    with patch.dict('os.environ', {'MPI_LOCALNRANKS': '8'}, clear=True):
        assert _get_local_ranks(fake_comm) == 8

    with patch.dict('os.environ', {'MV2_COMM_WORLD_LOCAL_SIZE': '4'},
                    clear=True):
        assert _get_local_ranks(fake_comm) == 4

    with patch.dict('os.environ', {'SLURM_NTASKS_PER_NODE': '16(x2)'},
                    clear=True):
        assert _get_local_ranks(fake_comm) == 16


def test_pw_parallelization_chunked_redistribute():
    if world.size == 1:
        comm = SerialCommunicator()
        dist = pwp.PlaneWaveBlockDistributor(comm, comm, comm)
        arr = np.ones((3, 5, 5), dtype=complex)
        assert dist._redistribute(arr, 3) is arr
        return

    comm = world
    blockcomm, intrablockcomm = pwp.block_partition(comm, comm.size)
    dist = pwp.PlaneWaveBlockDistributor(comm, blockcomm, intrablockcomm)
    nw = 5
    nG = 11
    rng = np.random.default_rng(99)
    full = rng.normal(size=(nw, nG, nG)) + 1j * rng.normal(size=(nw, nG, nG))
    comm.broadcast(full, 0)

    wblocks = pwp.Blocks1D(comm, nw)
    gblocks = pwp.Blocks1D(comm, nG)
    in_wGG = np.ascontiguousarray(full[wblocks.myslice])

    WgG_ref = dist.distribute_as(in_wGG, nw, 'WgG')
    np.testing.assert_allclose(
        WgG_ref, full[:, gblocks.myslice, :], atol=1e-14)

    with patch.object(pwp, '_MAX_BLACS_ELEMS', 30):
        dist_chunked = pwp.PlaneWaveBlockDistributor(
            comm, blockcomm, intrablockcomm)
        WgG_chunk = dist_chunked.distribute_as(in_wGG, nw, 'WgG')
        np.testing.assert_allclose(WgG_chunk, WgG_ref, atol=1e-14)
        wGG_back = dist_chunked.distribute_as(WgG_chunk, nw, 'wGG')
        np.testing.assert_allclose(wGG_back, in_wGG, atol=1e-14)
        freq_chunk = dist_chunked.distribute_frequencies(WgG_chunk, nw)
        np.testing.assert_allclose(freq_chunk, in_wGG, atol=1e-14)


@pytest.mark.response
def test_chi0_tiled_and_g0w0_batched_parity(in_tmp_dir, gpw_files):
    from ase.units import Ha
    from gpaw.response import ResponseContext
    from gpaw.response.chi0 import Chi0Calculator, get_frequency_descriptor
    from gpaw.response.g0w0 import G0W0, get_max_nblocks

    gpw = gpw_files['si_pw']

    # Verify get_max_nblocks works cleanly without constructing N_BZ QPDs
    nb = get_max_nblocks(world, gpw, 50.0, None)
    assert 1 <= nb <= world.size

    wd = get_frequency_descriptor(
        {'type': 'nonlinear', 'domega0': 0.5, 'omegamax': 20.0})
    ctx = ResponseContext(comm=world)

    # Compare tiled Chi0 against untiled small-tile forced run
    chi0_ref = Chi0Calculator(
        gpw, context=ctx, wd=wd, nblocks=1, ecut=40, nbands=8,
        hilbert=False, eta=0.2, intraband=False)
    assert isinstance(
        chi0_ref.chi0_body_calc.integrator, TiledPointIntegrator)

    chi0_data_default = chi0_ref.calculate([0.0, 0.0, 0.0])

    orig_iter = Chi0Integrand.iter_tiles

    def tiny_iter(self, point, pair_calc=None,
                  max_tile_bytes=128 * 1024 * 1024):
        # Force multiple small (n, m) tiles for both body and optical extension
        yield from orig_iter(self, point, pair_calc=pair_calc,
                             max_tile_bytes=1024)

    with patch.object(Chi0Integrand, 'iter_tiles', tiny_iter):
        chi0_tiny = Chi0Calculator(
            gpw, context=ctx, wd=wd, nblocks=1, ecut=40, nbands=8,
            hilbert=False, eta=0.2, intraband=False)
        chi0_data_tiny = chi0_tiny.calculate([0.0, 0.0, 0.0])

    np.testing.assert_allclose(
        chi0_data_tiny.body.data_WgG,
        chi0_data_default.body.data_WgG,
        atol=1e-11)
    np.testing.assert_allclose(
        chi0_data_tiny.optical_extension.head_Wvv,
        chi0_data_default.optical_extension.head_Wvv,
        atol=1e-11)
    np.testing.assert_allclose(
        chi0_data_tiny.optical_extension.wings_WxvG,
        chi0_data_default.optical_extension.wings_WxvG,
        atol=1e-11)

    # Also test TetrahedronIntegrator tiling parity (qsymmetry=False on si_pw)
    chi0_tet = Chi0Calculator(
        gpw, context=ctx, wd=wd, nblocks=1, ecut=40, nbands=8,
        hilbert=True, integrationmode='tetrahedron integration',
        qsymmetry=False, eta=0.2, intraband=False)
    assert isinstance(
        chi0_tet.chi0_body_calc.integrator, TiledTetrahedronIntegrator)
    tet_def = chi0_tet.calculate([0.0, 0.0, 0.0])
    with patch.object(Chi0Integrand, 'iter_tiles', tiny_iter):
        chi0_tet_tiny = Chi0Calculator(
            gpw, context=ctx, wd=wd, nblocks=1, ecut=40, nbands=8,
            hilbert=True, integrationmode='tetrahedron integration',
            qsymmetry=False, eta=0.2, intraband=False)
        tet_tiny = chi0_tet_tiny.calculate([0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        tet_tiny.body.data_WgG, tet_def.body.data_WgG, atol=1e-11)

    # Metallic optical limit (n == m partial occupations) tiling parity on Al
    al_gpw = gpw_files['al_pw']
    chi0_al = Chi0Calculator(
        al_gpw, context=ctx, wd=wd, nblocks=1, ecut=40, nbands=6,
        hilbert=False, eta=0.2, intraband=False)
    al_def = chi0_al.calculate([0.0, 0.0, 0.0])
    with patch.object(Chi0Integrand, 'iter_tiles', tiny_iter):
        chi0_al_tiny = Chi0Calculator(
            al_gpw, context=ctx, wd=wd, nblocks=1, ecut=40, nbands=6,
            hilbert=False, eta=0.2, intraband=False)
        al_tiny = chi0_al_tiny.calculate([0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        al_tiny.body.data_WgG, al_def.body.data_WgG, atol=1e-11)
    np.testing.assert_allclose(
        al_tiny.optical_extension.head_Wvv,
        al_def.optical_extension.head_Wvv, atol=1e-11)
    np.testing.assert_allclose(
        al_tiny.optical_extension.wings_WxvG,
        al_def.optical_extension.wings_WxvG, atol=1e-11)

    # G0W0 batched left-band parity (FF + MPA)
    gw_ff = G0W0(
        gpw, filename='gw_ff_w4', bands=(2, 6), ecut=30, nbands=8,
        frequencies={'type': 'nonlinear', 'domega0': 0.5},
        world=world)
    res_ff = gw_ff.calculate()
    assert np.all(np.isfinite(res_ff['qp']))

    gw_mpa = G0W0(
        gpw, filename='gw_mpa_w4', bands=(2, 6), ecut=30, nbands=8,
        mpa={'npoles': 2, 'wrange': [0, 2 * Ha], 'varpi': Ha,
             'eta0': 0.01 * Ha, 'eta_rest': 0.1 * Ha, 'alpha': 1},
        world=world)
    res_mpa = gw_mpa.calculate()
    assert np.all(np.isfinite(res_mpa['qp']))

    # Exact parity between batched left-band chunk (4 bands) and 1-band run
    gw_ff_1 = G0W0(
        gpw, filename='gw_ff_1b_w4', bands=(2, 3), ecut=30, nbands=8,
        frequencies={'type': 'nonlinear', 'domega0': 0.5},
        world=world)
    res_ff_1 = gw_ff_1.calculate()
    np.testing.assert_allclose(
        res_ff['qp'][..., :1], res_ff_1['qp'], atol=1e-11)


@pytest.mark.response
def test_bse_hamiltonian_and_distributed_rho_parity(in_tmp_dir, gpw_files):
    from gpaw.response.bse import BSE

    gpw = gpw_files['si_pw']
    bse = BSE(gpw,
              ecut=30.,
              valence_bands=range(2, 4),
              conduction_bands=range(4, 6),
              eshift=0.8,
              nbands=8,
              comm=world)
    bse_mat = bse.get_bse_matrix(optical=True)
    assert np.all(np.isfinite(bse_mat.H_sS))

    if world.size == 1:
        w_T, _, _ = bse_mat.diagonalize_tammdancoff(bse)
        assert np.all(np.isfinite(w_T))
        assert np.all(np.diff(w_T) >= -1e-12)
    else:
        # Also verify distributed indirect-kernel path matches gathered path
        H_ref = bse.collect_A_SS(bse_mat.H_sS)
        # Force distributed indirect kernel with empty rhoex_KmmG
        H_kmmKmm = np.zeros(
            (bse.myKsize, bse.nv, bse.nc, bse.nK, bse.nv, bse.nc),
            dtype=complex)
        bse.add_indirect_kernel(None, None, H_kmmKmm)
        H_dist_ind = bse.collect_A_SS(
            H_kmmKmm.reshape((bse.myKsize * bse.nv * bse.nc, bse.nS)))

        H_kmmKmm_g = np.zeros_like(H_kmmKmm)
        bse.add_indirect_kernel(None, bse.rho_SG, H_kmmKmm_g)
        H_gath_ind = bse.collect_A_SS(
            H_kmmKmm_g.reshape((bse.myKsize * bse.nv * bse.nc, bse.nS)))

        if world.rank == 0:
            assert H_ref.shape == (bse.nS, bse.nS)
            np.testing.assert_allclose(H_dist_ind, H_gath_ind, atol=1e-12)


def test_mpa_adversarial_zero_and_aliasing():
    from gpaw.cgpaw import contract_mpa_hw

    # Identically zero & constant X_wGG must not trigger LinAlgError / NaN
    omega_w = np.array([0.05, 0.25, 0.75, 1.8], dtype=float)
    z_w = omega_w**2
    for val in (0.0 + 0.0j, 1.25 + 0.0j):
        X_wGG = np.full((len(omega_w), 2, 2), val, dtype=np.complex128)
        E_GGp, npr_GG = pade_solve(X_wGG, z_w)
        assert np.all(npr_GG == 0)
        assert np.all(np.isfinite(E_GGp))
        R_pGG = fit_residue(npr_GG, omega_w, X_wGG, E_GGp.transpose((2, 0, 1)))
        assert np.all(np.isfinite(R_pGG))
        assert np.allclose(R_pGG, 0.0)

    # Extreme polynomial root radii in c/mpa.cpp
    b_extreme = np.array([
        [1e-220, 0.0, 1.0],
        [1e220, 1e110, 1.0],
    ], dtype=np.complex128)
    roots = np.empty((2, 2), dtype=np.complex128)
    fb = np.empty(2, dtype=np.uint8)
    evaluate_mpa_poly(b_extreme, roots, fb)
    assert np.all((fb != 0) | np.all(np.isfinite(roots), axis=1))

    # Aliased output arrays must be rejected
    w_arr = np.ones((2, 2, 1), dtype=np.complex128)
    same = np.zeros((2, 2), dtype=np.complex128)
    with pytest.raises(ValueError):
        evaluate_mpa_poly(same, same, 1.0, 0.5, w_arr, w_arr, 0.1, 1.0)
    v_same = np.zeros(2, dtype=np.complex128)
    with pytest.raises(ValueError):
        contract_mpa_hw(v_same, v_same, np.ones(2), np.ones(2),
                        np.ones((2, 2, 2), dtype=np.complex128),
                        np.ones((2, 2, 2), dtype=np.complex128),
                        np.ones((2, 2, 1), dtype=np.complex128),
                        np.ones((2, 2, 1), dtype=np.complex128), 0.1, 1.0)


def test_tiled_tetrahedron_spins_subset_and_g0w0_shifted_kpts(in_tmp_dir):
    from types import SimpleNamespace as _NS
    from ase.build import bulk
    from ase.units import Ha
    from gpaw import GPAW, PW
    from gpaw.response import ResponseContext, ResponseGroundStateAdapter
    from gpaw.response.g0w0 import get_max_nblocks
    from gpaw.response.qpd import SingleQPWDescriptor
    from gpaw.response.screened_interaction import QPointDescriptor

    # 1. TiledTetrahedronIntegrator with spins=[1] only must not IndexError
    integrator = TiledTetrahedronIntegrator(
        cell_cv=np.eye(3), context=ResponseContext(comm=serial_comm),
        blockcomm=serial_comm, kncomm=serial_comm)
    pt = _NS(spin=1, K=0)
    alldomains = [pt]

    class _Tess:
        nkpts = 1
        pts_k = [np.array([0])]
        simplex_volumes = np.array([1.0])
        neighbours_k = [np.array([0])]

        def tetrahedron_weight(self, K, deps_k, omegas, _cached=None):
            return np.ones_like(omegas)

    domain = _NS(tesselation=lambda: (_Tess(), alldomains))
    integrand = Chi0Integrand.__new__(Chi0Integrand)
    integrand.n1, integrand.n2 = 0, 1
    integrand.m1, integrand.m2 = 1, 2
    integrand._chi0calc = _NS(pair_calc=None)
    integrand.band_eigenvalues = lambda p: (np.array([0.0]), np.array([1.0]))
    integrand.ensure_pawcorr = lambda: None
    integrand.iter_tiles = lambda p, pair_calc=None: [
        (0, 1, 1, 2, np.ones((1, 2), dtype=complex), 1)]

    wd = _NS(
        get_index_range=lambda a, b: (np.array([0]), np.array([1])),
        omega_w=np.array([1.0]),
    )
    called = []
    task = _NS(
        symmetrizable_unless_blocked=False,
        run=lambda *a: called.append(True),
    )
    out_wxx = np.zeros((1, 2, 2), dtype=complex)
    integrator.integrate(
        domain=domain, integrand=integrand, wd=wd, out_wxx=out_wxx, task=task)
    assert called == [True]

    # 2. Shifted MP k-grid get_max_nblocks must use QPointDescriptor q-vectors
    if world.size == 1:
        si = bulk('Si', 'diamond', a=5.43)
        si.calc = GPAW(
            mode=PW(150),
            xc='LDA',
            kpts={'size': (2, 2, 2), 'gamma': False},
            nbands=6,
            convergence={'density': 1e-4},
            communicator=serial_comm,
            txt=None,
        )
        si.get_potential_energy()
        si.calc.write('si_shifted.gpw')
        gs = ResponseGroundStateAdapter.from_gpw_file(
            'si_shifted.gpw', lazy=True)
        qd = QPointDescriptor.from_gs(gs)
        ecut_ev = 50.0
        nG_expected = min(
            SingleQPWDescriptor.from_q(q_c, ecut_ev / Ha, gs.gd).ngmax
            for q_c in qd.ibzk_kc)
        comm_mock = _NS(size=4)
        expected = min(4, None or 4)
        while expected > nG_expected**0.5 + 1 or 4 % expected != 0:
            expected -= 1
        assert get_max_nblocks(
            comm_mock, 'si_shifted.gpw', ecut_ev, None, gs=gs) == expected
