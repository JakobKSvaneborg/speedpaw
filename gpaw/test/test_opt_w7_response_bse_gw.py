from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.units import Hartree as Ha

import gpaw.response.bse as bse_mod
import gpaw.response.kspair as kspair_mod
from gpaw import FermiDirac
from gpaw.mpi import serial_comm
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.bse import BSE, BSEMatrix
from gpaw.response.chi0 import Chi0Calculator
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.coulomb_kernels import CoulombKernel
from gpaw.response.dielectric_calculator import DielectricFunctionCalculator
from gpaw.response.frequencies import ComplexFrequencyDescriptor
from gpaw.response.g0w0 import G0W0, _LazyG0W0KPoint
from gpaw.response.ifft_cache import FixedStrideIFFTCache, get_ifft_cache
from gpaw.response.kspair import (KohnShamKPointPairExtractor,
                                  _StreamingPsiTHG)
from gpaw.response.pair_transitions import PairTransitions
from gpaw.response.screened_interaction import (GammaIntegrationMode,
                                                initialize_w_calculator)


@pytest.mark.response
def test_w7_haydock_bse_cache_spill_cf_and_zero_work(in_tmp_dir, mpi):
    """Test cached batched Haydock, spill/partial cache, CF, and zero-work."""
    a = 5.431
    atoms = bulk('Si', 'diamond', a=a)
    atoms.positions -= a / 8
    # 2x1x1 grid with symmetry='off' -> nK=2 so MPI-4 exercises myKsize==0
    calc = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 1, 1), 'gamma': True},
        symmetry='off',
        occupations=FermiDirac(0.001),
        nbands=8,
        convergence={'bands': -2})
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Si_w7_haydock.gpw', 'all')

    w_w = np.linspace(0.0, 8.0, 201)
    common = dict(
        ecut=35.0,
        valence_bands=range(4),
        conduction_bands=range(4, 8),
        eshift=0.8,
        nbands=8,
        txt=None)

    if mpi.comm.rank == 0:
        bse_dense = BSE('Si_w7_haydock.gpw', comm=serial_comm, **common)
        _, eps_dense = bse_dense.get_dielectric_function(
            filename=None, eta=0.2, w_w=w_w, write_eig=None)
    else:
        eps_dense = np.empty(len(w_w), dtype=complex)
    mpi.comm.broadcast(eps_dense, 0)

    # 1. Full-cache hit + single final eigh_tridiagonal call (CF used in loop)
    bse_full = BSE('Si_w7_haydock.gpw', solver='haydock',
                   haydock_max_iter=35, haydock_tol=1e-6,
                   comm=mpi.comm, **common)
    dm_calls = 0
    orig_dm = bse_full.get_density_matrix

    def _counting_dm(*args, **kwargs):
        nonlocal dm_calls
        dm_calls += 1
        return orig_dm(*args, **kwargs)

    bse_full.get_density_matrix = _counting_dm

    eigh_calls = 0
    orig_eigh = bse_mod.eigh_tridiagonal

    def _counting_eigh(*args, **kwargs):
        nonlocal eigh_calls
        eigh_calls += 1
        return orig_eigh(*args, **kwargs)

    bse_mod.eigh_tridiagonal = _counting_eigh
    try:
        _, eps_full = bse_full.get_dielectric_function(
            filename=None, eta=0.2, w_w=w_w, write_eig=None)
    finally:
        bse_mod.eigh_tridiagonal = orig_eigh

    rel_full = np.max(np.abs(eps_full - eps_dense)) / np.max(np.abs(eps_dense))
    assert rel_full < 2.5e-3
    # Zero-work ranks (myKsize == 0) must do 0 density-matrix calls; active
    # ranks compute each (iQ, iK1) pair ONCE (2 calls per pair) on iter 0 only.
    expected_dm = bse_full.qd.nbzkpts * bse_full.myKsize * 2
    assert dm_calls == expected_dm
    if mpi.comm.rank == 0:
        assert eigh_calls <= 1

    # RPA parity on the same 2x1x1 zero-work MPI-4 split must be machine-exact
    if mpi.comm.rank == 0:
        bse_rpa_d = BSE('Si_w7_haydock.gpw', mode='RPA',
                        comm=serial_comm, **common)
        _, eps_rd = bse_rpa_d.get_dielectric_function(
            filename=None, eta=0.2, w_w=w_w, write_eig=None)
    else:
        eps_rd = np.empty(len(w_w), dtype=complex)
    mpi.comm.broadcast(eps_rd, 0)
    bse_rpa_h = BSE('Si_w7_haydock.gpw', mode='RPA', solver='haydock',
                    haydock_max_iter=35, haydock_tol=1e-12,
                    comm=mpi.comm, **common)
    _, eps_rh = bse_rpa_h.get_dielectric_function(
        filename=None, eta=0.2, w_w=w_w, write_eig=None)
    assert np.max(np.abs(eps_rh - eps_rd)) / np.max(np.abs(eps_rd)) < 1e-11

    # 2. Partial-cache budget & tiny-budget disk spill parity vs full cache
    for budget in (64, 60_000):
        bse_part = BSE('Si_w7_haydock.gpw', solver='haydock',
                       haydock_max_iter=35, haydock_tol=1e-6,
                       comm=mpi.comm, **common)
        vchi_part = bse_part.get_vchi(
            w_w=w_w, eta=0.2, optical=True, write_eig=None,
            max_w_bytes=budget)
        eps_part = -vchi_part + 1.0
        rel_part = np.max(np.abs(eps_part - eps_full)) / np.max(
            np.abs(eps_full))
        assert rel_part < 1e-12


@pytest.mark.response
def test_w7_fractional_tda_parity_and_negative_df_guard(in_tmp_dir, mpi):
    """Verify symmetrized Dense TDA == Haydock TDA for fractional df >= 0."""
    a = 5.431
    atoms = bulk('Si', 'diamond', a=a)
    atoms.positions -= a / 8
    # Finite electronic temperature creates unequal fractional df >= 0
    calc = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 2, 2), 'gamma': True},
        occupations=FermiDirac(0.6),
        nbands=8,
        convergence={'bands': -2})
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Si_w7_frac.gpw', 'all')

    w_w = np.linspace(0.5, 10.0, 96)
    common = dict(
        ecut=40.0,
        valence_bands=range(4),
        conduction_bands=range(4, 8),
        mode='BSE',
        nbands=8,
        q_c=[0.0, 0.0, 0.0],
        txt=None)

    bse_dense = BSE('Si_w7_frac.gpw', comm=serial_comm, **common)
    bse_hay = BSE('Si_w7_frac.gpw', solver='haydock',
                  haydock_max_iter=50, haydock_tol=1e-7,
                  comm=mpi.comm, **common)

    if mpi.comm.rank == 0:
        bse_mat = bse_dense.get_bse_matrix(optical=True)
        df_R = bse_mat.df_S[np.abs(bse_mat.deps_S) <= bse_mat.deps_max]
        # Verify we actually have non-uniform fractional df >= 0
        assert np.all(df_R >= -1e-12)
        assert np.max(df_R) - np.min(df_R) > 1e-3

        H_SS = bse_dense.collect_A_SS(bse_mat.H_sS)
        # Symmetrized TDA avoids the O(df_max - df_min) asymmetry of df*K
        assert np.max(np.abs(H_SS - H_SS.conj().T)) < 2e-3

        bse_dense.eig_data = bse_dense.diagonalize_bse_matrix(bse_mat)
        bse_dense.eig_data_irreducible = False
        bse_dense.eig_data_optical = True
        vchi_dense = bse_dense.get_vchi(
            w_w=w_w, eta=0.3, optical=True, write_eig=None)
        chi_wGG = bse_dense.get_chi_wGG(
            w_w=w_w, eta=0.3, optical=True)
        assert np.allclose(
            vchi_dense, 4 * np.pi * chi_wGG[:, 0, 0],
            rtol=1e-10, atol=1e-10)

        # Also test exact Hermitian RPA mode with fractional df >= 0
        bse_rpa_d = BSE('Si_w7_frac.gpw', comm=serial_comm,
                        **{**common, 'mode': 'RPA'})
        vchi_rpa_d = bse_rpa_d.get_vchi(
            w_w=w_w, eta=0.3, optical=True, write_eig=None)
        H_rpa = bse_rpa_d.get_bse_matrix(optical=True).H_sS
        assert np.max(np.abs(H_rpa - H_rpa.conj().T)) < 1e-12
    else:
        vchi_dense = np.empty(len(w_w), dtype=complex)
        vchi_rpa_d = np.empty(len(w_w), dtype=complex)
    mpi.comm.broadcast(vchi_dense, 0)
    mpi.comm.broadcast(vchi_rpa_d, 0)

    vchi_hay = bse_hay.get_vchi(
        w_w=w_w, eta=0.3, optical=True, write_eig=None)
    rel_diff = np.max(np.abs(vchi_hay - vchi_dense)) / np.max(
        np.abs(vchi_dense))
    assert rel_diff < 5e-4

    bse_rpa_h = BSE('Si_w7_frac.gpw', solver='haydock',
                    haydock_max_iter=50, haydock_tol=1e-11,
                    comm=mpi.comm, **{**common, 'mode': 'RPA'})
    vchi_rpa_h = bse_rpa_h.get_vchi(
        w_w=w_w, eta=0.3, optical=True, write_eig=None)
    assert np.max(np.abs(vchi_rpa_h - vchi_rpa_d)) / np.max(
        np.abs(vchi_rpa_d)) < 1e-10

    # Negative-df guard: inverted bands have df < 0 -> Dense disables TDA
    # and Haydock + diagonalize_tammdancoff reject explicitly.
    if mpi.comm.rank == 0:
        bad_mat = BSEMatrix(
            df_S=np.array([0.5, -0.2]),
            H_sS=np.eye(2, dtype=complex),
            deps_S=np.array([0.1, 0.2]),
            deps_max=10.0)
        with pytest.raises(ValueError, match='non-negative'):
            bad_mat.diagonalize_tammdancoff(bse_dense)

    inv_kwargs = dict(
        ecut=30.0,
        valence_bands=range(4, 6),
        conduction_bands=range(2, 4),
        mode='RPA',
        nbands=8,
        q_c=[0.5, 0.0, 0.0],
        txt=None)
    bse_inv = BSE('Si_w7_frac.gpw', comm=mpi.comm, **inv_kwargs)
    assert bse_inv.use_tammdancoff is True
    vchi_inv = bse_inv.get_vchi(
        w_w=w_w, eta=0.3, optical=False, write_eig=None)
    assert bse_inv.use_tammdancoff is False
    assert np.isfinite(vchi_inv).all()

    bse_inv_hay = BSE('Si_w7_frac.gpw', solver='haydock',
                      comm=mpi.comm, **inv_kwargs)
    with pytest.raises(NotImplementedError):
        bse_inv_hay.get_vchi(w_w=w_w, eta=0.3, optical=False, write_eig=None)


@pytest.mark.response
def test_w7_shared_fixed_stride_ifft_cache(in_tmp_dir, gpw_files, mpi):
    """Verify canonical keys, LRU bound, and shared reuse."""
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    cache = get_ifft_cache(gs)
    assert isinstance(cache, FixedStrideIFFTCache)

    # 1. Canonical key format (state_id, spin, ik, sym_rep, block_idx)
    ut0 = cache.get_band_slice(gs, 0, 0, 0, 4)
    assert len(cache._cache) >= 1
    for key in cache._cache:
        assert len(key) == 5
        state_id, spin, ik, sym_rep, block_idx = key
        assert state_id == cache.state_id
        assert isinstance(spin, int)
        assert isinstance(ik, int)
        assert isinstance(block_idx, int)
        assert sym_rep is None or (
            isinstance(sym_rep, tuple) and len(sym_rep) == 2)
    # Subsequent overlapping read must hit cache with 0 new ifft_calls
    iffts_before = cache.ifft_calls
    ut_sub = cache.get_band_slice(gs, 0, 0, 1, 3)
    assert cache.ifft_calls == iffts_before
    assert np.allclose(ut_sub, ut0[1:3], atol=1e-14)

    # 2. ChiKS -> Chi0 -> _LazyG0W0KPoint sharing on the same gs
    cache.clear()
    cache.hits = 0
    cache.misses = 0
    cache.ifft_calls = 0

    zd = ComplexFrequencyDescriptor.from_array(np.array([0.0 + 0.2j]) / Ha)
    chiks_calc = ChiKSCalculator(
        gs, ResponseContext(txt=None, comm=serial_comm),
        nblocks=1, ecut=35, nbands=6)
    chiks_res = chiks_calc.calculate('00', [0.0, 0.0, 0.0], zd)
    iffts_after_chiks = cache.ifft_calls
    assert iffts_after_chiks > 0
    assert len(cache._cache) > 0

    # Chi0Calculator sharing gs reuses cached band blocks
    chi0_calc = Chi0Calculator(
        gs, ResponseContext(txt=None, comm=serial_comm),
        wd=zd, ecut=35, nbands=6, hilbert=False, eta=0.2)
    chi0 = chi0_calc.calculate([0.0, 0.0, 0.0])
    assert np.isfinite(chi0.body.data_WgG).all()
    assert cache.hits > 0
    assert cache.ifft_calls == iffts_after_chiks

    # _LazyG0W0KPoint.load_tile hits cached blocks for overlapping bands
    hits_before_lazy = cache.hits
    iffts_before_lazy = cache.ifft_calls
    kpt2 = _LazyG0W0KPoint(gs, 0, 0, 0, 6)
    ut_tile, _ = kpt2.load_tile(0, 4)
    assert cache.hits > hits_before_lazy
    assert cache.ifft_calls == iffts_before_lazy
    assert np.allclose(ut_tile, ut0, atol=1e-14)

    # Parity check against an uncached fresh gs (including MPI communicator)
    gs_mpi = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    chiks_mpi = ChiKSCalculator(
        gs_mpi, ResponseContext(txt=None, comm=mpi.comm),
        nblocks=1, ecut=35, nbands=6).calculate('00', [0.0, 0.0, 0.0], zd)
    assert np.allclose(chiks_mpi.array, chiks_res.array, atol=1e-13)

    # Bounded LRU eviction check
    small_cache = FixedStrideIFFTCache(
        state_id=999, gd=gs.gd, dtype=gs.dtype,
        max_bytes=int(ut0[:1].nbytes) * 2, stride=1)
    for b in range(4):
        _ = small_cache.get_band_slice(gs, 0, 0, b, b + 1)
    assert small_cache.nbytes <= small_cache.max_bytes

    # G0W0 cutoff extrapolation reuse check
    bn_gpw = gpw_files['bn_pw']
    if mpi.comm.rank == 0:
        gw = G0W0(
            bn_gpw, filename='gw_w7_extrap',
            bands=(3, 5), nblocks=1, ecut=50,
            ecut_extrapolation=[35, 50],
            world=serial_comm, integrate_gamma='sphere', ppa=True)
        res_gw = gw.calculate()
        assert np.isfinite(res_gw['qp']).all()
        gw_cache = get_ifft_cache(gw.chi0calc.gs)
        assert gw_cache.hits > 0


@pytest.mark.response
def test_w7_dielectric_and_w_idle_rank_allocations(in_tmp_dir, gpw_files, mpi):
    """Verify idle ranks skip dense (nG, nG) / V_GG / I_GG for nblocks > nw."""
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    zd = ComplexFrequencyDescriptor.from_array(
        np.array([0.1, 0.5]) + 0.1j)
    nblocks = mpi.comm.size
    chi0calc = Chi0Calculator(
        gs, ResponseContext(txt=None, comm=mpi.comm),
        wd=zd, nblocks=nblocks, ecut=30, nbands=6,
        hilbert=False, eta=0.1)
    chi0 = chi0calc.calculate([0.0, 0.0, 0.0])
    nG = chi0.qpd.ngmax
    coulomb = CoulombKernel.from_gs(gs, truncation=None)
    wcalc = initialize_w_calculator(
        chi0calc, ResponseContext(txt=None, comm=mpi.comm),
        coulomb=coulomb, xc='RPA',
        integrate_gamma=GammaIntegrationMode('reciprocal'))

    dfc = DielectricFunctionCalculator(chi0, coulomb, wcalc.xckernel, 'GW')
    einv_wGG = dfc.get_epsinv_wGG(only_correlation=True)
    assert einv_wGG.shape == (dfc.wblocks.nlocal, nG, nG)
    # Neither active nor idle ranks should allocate V_GG or I_GG in GW mode
    assert 'V_GG' not in dfc.__dict__
    assert 'I_GG' not in dfc.__dict__
    if dfc.wblocks.nlocal == 0:
        assert 'sqrtV_G' not in dfc.__dict__

    W_wGG = wcalc.calculate_W_wGG(chi0, fxc_mode='GW', only_correlation=True)
    assert W_wGG.shape == (dfc.wblocks.nlocal, nG, nG)
    if dfc.wblocks.nlocal > 0:
        sqrtV_G = coulomb.sqrtV(qpd=chi0.qpd, q_v=None)
        ref = einv_wGG * (sqrtV_G * sqrtV_G[:, None])
        assert np.allclose(W_wGG[:, 1:, 1:], ref[:, 1:, 1:], atol=1e-13)
        V0, sqrtV0 = wcalc.get_V0sqrtV0(chi0)
        assert np.allclose(W_wGG[:, 0, 0], einv_wGG[:, 0, 0] * V0, atol=1e-13)
        assert np.allclose(
            W_wGG[:, 0, 1:], einv_wGG[:, 0, 1:] * sqrtV_G[1:] * sqrtV0,
            atol=1e-13)

    # Also test collective XC (xc='rALDA', fxc_mode='GWP') with nblocks > nw
    wcalc_lda = initialize_w_calculator(
        chi0calc, ResponseContext(txt=None, comm=mpi.comm),
        coulomb=coulomb, xc='rALDA',
        integrate_gamma=GammaIntegrationMode('reciprocal'))
    W_lda = wcalc_lda.calculate_W_wGG(
        chi0, fxc_mode='GWP', only_correlation=True)
    assert W_lda.shape == (dfc.wblocks.nlocal, nG, nG)


@pytest.mark.response
def test_w7_kspair_streaming_view_indexing_and_itemsize(
        in_tmp_dir, gpw_files, monkeypatch):
    """Verify _StreamingPsiTHG indexing parity and dtype itemsize threshold."""
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    context = ResponseContext(txt=None, comm=serial_comm)
    extractor = KohnShamKPointPairExtractor(
        gs, context,
        transitions_blockcomm=serial_comm,
        kpts_blockcomm=serial_comm)
    nb = gs.nbands
    n1_t = np.repeat(np.arange(0, 4), nb)
    n2_t = np.tile(np.arange(0, nb), 4)
    s_t = np.zeros(len(n1_t), dtype=int)
    transitions = PairTransitions(
        n1_t=n1_t, n2_t=n2_t, s1_t=s_t, s2_t=s_t)
    k_pc = gs.kd.bzk_kc[:1]

    # 1. Verify threshold uses dtype.itemsize (not hardcoded 16)
    kptpair_ram = extractor.get_kpoint_pairs(k_pc, k_pc, transitions)
    psit_ref = kptpair_ram.ikpt2.psit_hG
    assert isinstance(psit_ref, np.ndarray)
    nh, nG = psit_ref.shape
    # Threshold between 8*nh*nG and 16*nh*nG
    mid_thresh = nh * nG * 12
    monkeypatch.setattr(kspair_mod, '_STREAM_PSIT_THRESHOLD_BYTES', mid_thresh)
    if np.dtype(gs.dtype).itemsize == 16:
        kpt_stream = extractor.get_kpoint_pairs(k_pc, k_pc, transitions)
        assert isinstance(kpt_stream.ikpt2.psit_hG, _StreamingPsiTHG)

    # Also test itemsize=8 stays ndarray below mid_thresh
    monkeypatch.setattr(gs, 'dtype', np.dtype(np.float64), raising=False)
    for kpt in gs.kpt_u:
        real_psit = np.ascontiguousarray(np.asarray(kpt.psit_nG).real)
        monkeypatch.setattr(kpt, 'psit_nG', real_psit, raising=False)
        monkeypatch.setattr(
            kpt, 'psit',
            SimpleNamespace(array=np.empty((1, 1), dtype=np.float64)))
    kpt_f64 = extractor.get_kpoint_pairs(k_pc, k_pc, transitions)
    assert isinstance(kpt_f64.ikpt2.psit_hG, np.ndarray)
    monkeypatch.undo()

    # Also test float64 gs dtype vs complex128 gs dtype across itemsize
    monkeypatch.setattr(kspair_mod, '_STREAM_PSIT_THRESHOLD_BYTES', 0)
    kptpair = extractor.get_kpoint_pairs(k_pc, k_pc, transitions)
    view = kptpair.ikpt2.psit_hG
    assert isinstance(view, _StreamingPsiTHG)
    ref = np.asarray(view)
    assert np.allclose(ref, psit_ref, atol=1e-14)

    # 2. Comprehensive selector parity vs NumPy
    bmask = np.zeros(nh, dtype=bool)
    bmask[[0, 2, nh - 1]] = True
    empty_bmask = np.zeros(nh, dtype=bool)
    idx_2d = np.array([[0, 1], [2, -1]])

    selectors = [
        0,
        -1,
        np.int64(2),
        np.array(1),
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        slice(1, 5),
        slice(None, None, -2),
        slice(None),
        bmask,
        empty_bmask,
        bmask.tolist(),
        [],
        ([], 0),
        (True,),
        (np.arange(nh * psit_ref.shape[1]).reshape(nh, -1) % 3 == 0,),
        np.array([2, 0, -1]),
        idx_2d,
        (),
        (bmask, slice(1, 4)),
        (bmask, 2),
        (0, slice(1, 4)),
        (np.array([0, 2]), np.array([1, 3])),
        (None, slice(1, 3)),
        (slice(0, 3), None),
        (Ellipsis, slice(2, 5)),
    ]
    for sel in selectors:
        got = view[sel]
        exp = ref[sel]
        assert got.shape == exp.shape, f'Shape mismatch for {sel!r}'
        assert np.allclose(got, exp, atol=1e-14), f'Value mismatch for {sel!r}'

    # Error cases matching NumPy
    for bad_sel in (
        np.array([True, False]),
        nh,
        -nh - 1,
        np.array([0, nh]),
        np.array([1.5]),
        (0, 0, 0),
    ):
        with pytest.raises(IndexError):
            _ = view[bad_sel]


@pytest.mark.response
def test_w7_haydock_bse_nc1_parity_and_q0corr(in_tmp_dir, mpi):
    """Verify nc == 1 Haydock BSE does not alias rho4_c2 in rho_cache."""
    a = 5.431
    atoms = bulk('Si', 'diamond', a=a)
    atoms.positions -= a / 8
    calc = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 1, 1), 'gamma': True},
        symmetry='off',
        occupations=FermiDirac(0.001),
        nbands=6,
        convergence={'bands': -1})
    atoms.calc = calc
    atoms.get_potential_energy()
    gpw = 'si_nc1_bse.gpw'
    calc.write(gpw, mode='all')

    # nc == 1 triggers C-contiguous rho4_nnG.transpose(1, 0, 2) aliasing check
    common = dict(
        valence_bands=range(2, 4),
        conduction_bands=range(4, 5),
        mode='BSE',
        ecut=30,
        nbands=6,
        txt=None)
    w_w = np.linspace(0.0, 10.0, 21)
    if mpi.comm.rank == 0:
        bse_exact = BSE(gpw, comm=serial_comm, **common)
        _, df_exact = bse_exact.get_dielectric_function(
            filename=None, w_w=w_w, eta=0.3, write_eig=None)
    else:
        df_exact = np.empty(len(w_w), dtype=complex)
    mpi.comm.broadcast(df_exact, 0)
    bse_hay = BSE(gpw, comm=mpi.comm, solver='haydock',
                  haydock_max_iter=35, haydock_tol=1e-10, **common)
    _, df_haydock = bse_hay.get_dielectric_function(
        filename=None, w_w=w_w, eta=0.3, write_eig=None)
    assert np.allclose(df_haydock.imag, df_exact.imag, rtol=1e-4, atol=1e-4)


def test_w7_as_np_cpupy_unwrap_and_ifft_cache_stride1_ibz_lru(gpw_files):
    """Verify as_np, _ScaledArrayProxy, and stride=1 cache."""
    from gpaw.gpu import as_np
    from gpaw.gpu.cpupy import asarray as cpupy_asarray
    from gpaw.new.backwards_compatibility import _ScaledArrayProxy

    rng = np.random.default_rng(707)
    arr = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    cp_arr = cpupy_asarray(arr)
    out = as_np(cp_arr)
    assert type(out) is np.ndarray
    assert np.allclose(out, arr, atol=1e-15)

    scaled = _ScaledArrayProxy(cp_arr, 2.5)
    sub = scaled[1:3]
    full = np.asarray(scaled)
    assert type(sub) is np.ndarray
    assert type(full) is np.ndarray
    assert np.allclose(sub, arr[1:3] * 2.5, atol=1e-15)
    assert np.allclose(full, arr * 2.5, atol=1e-15)

    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    cache = FixedStrideIFFTCache(state_id=1001, gd=gs.gd, dtype=gs.dtype)
    assert cache.stride == 1

    # 1. Unaligned slice [2, 5) must only populate bands 2, 3, 4 (no overshoot)
    ut_25 = cache.get_band_slice(gs, 0, 0, 2, 5)
    assert ut_25.shape[0] == 3
    cached_bands = {k[4] for k in cache._cache}
    assert cached_bands == {2, 3, 4}
    assert cache.ifft_calls == 1

    # 2. Non-contiguous get_bands uses IBZ reuse across symmetry-related BZ K
    k_bz = 1 if len(gs.ibz2bz) > 1 else 0
    ik_k = int(gs.kd.bz2ibz_k[k_bz])
    if ik_k == 0 and k_bz > 0:
        iffts_before = cache.ifft_calls
        ut_sym = cache.get_bands(gs, k_bz, [0, 0], [2, 4])
        assert ut_sym.shape[0] == 2
        assert cache.ifft_calls == iffts_before

    # 3. Tight LRU budget evicts BZ entries before IBZ entries and
    #    stays bounded
    band_bytes = int(ut_25[:1].nbytes)
    ibz_cache = FixedStrideIFFTCache(
        state_id=1002, gd=gs.gd, dtype=gs.dtype,
        max_bytes=band_bytes * 3, stride=1)
    # Find a non-identity K mapping to an IBZ k-point
    k_non_id = next(
        (k for k in range(len(gs.ibz2bz))
         if not getattr(gs.ibz2bz[k], '_is_identity', False)),
        None)
    if k_non_id is not None:
        _ = ibz_cache.get_band_slice(gs, 0, k_non_id, 0, 1)
        _ = ibz_cache.get_band_slice(gs, 0, k_non_id, 1, 2)
        assert ibz_cache.nbytes <= ibz_cache.max_bytes
        # Raw IBZ keys (sym_rep is None) must be retained over older BZ keys
        assert any(k[3] is None for k in ibz_cache._cache)
    # Tight 2-band cache stays strictly within max_bytes across identity/BZ
    _ = ibz_cache.get_band_slice(gs, 0, 0, 2, 4)
    assert ibz_cache.nbytes <= ibz_cache.max_bytes
