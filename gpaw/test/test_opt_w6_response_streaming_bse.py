from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.io.ulm import Reader
from ase.units import Hartree as Ha

import gpaw.response.kspair as kspair_mod
from gpaw import FermiDirac
from gpaw.mpi import serial_comm
from gpaw.new.backwards_compatibility import KPT, LazyPWDescriptor
from gpaw.old.pw.descriptor import PWDescriptor
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.bse import BSE, read_bse_eigenvalues
from gpaw.response.chi0 import Chi0Calculator
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.dyson import (DysonEquation, DysonEquationsWithKernel,
                                 HXCKernel, NoKernel)
from gpaw.response.frequencies import ComplexFrequencyDescriptor
from gpaw.response.g0w0 import (G0W0, PairDistribution, _iter_g0w0_m_tiles,
                                _LazyG0W0KPoint)
from gpaw.response.kspair import KohnShamKPointPairExtractor, _StreamingPsiTHG
from gpaw.response.mpa_interpolation import pade_solve
from gpaw.response.pair import KPointPairFactory
from gpaw.response.pair_functions import Chi
from gpaw.response.pair_transitions import PairTransitions
from gpaw.response.pw_parallelization import (Blocks1D,
                                              PlaneWaveBlockDistributor,
                                              block_partition)
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.screened_interaction import _transpose_WgG
from gpaw.utilities.partition import AtomPartition


@pytest.mark.response
def test_lazy_pwdescriptor_and_gpw_startup(in_tmp_dir, gpw_files):
    """Verify LazyPWDescriptor, shared global_pd, and lazy indices/eigs."""
    gpw = gpw_files['si_pw']
    gs = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=True)

    # 1. FakeWFS.pd and gs.global_pd must share one LazyPWDescriptor
    assert isinstance(gs.pd, LazyPWDescriptor)
    assert gs.global_pd is gs.pd
    assert isinstance(gs.pd, PWDescriptor)
    assert 'ngmin' in gs.pd.__dict__
    assert 'ngmax' in gs.pd.__dict__
    assert 'maxmyng' in gs.pd.__dict__
    assert len(gs.pd._q_cache) == 0

    # 2. Reading ng_q does not populate the Q_qG/G2_qG LRU cache
    ng_q = list(gs.pd.ng_q)
    assert len(ng_q) == gs.kd.nibzkpts
    assert len(gs.pd._q_cache) == 0

    # 3. Compare Q_qG, G2_qG, myQ_qG, and ifft_many against eager PWDescriptor
    eager = PWDescriptor(
        gs.pd.ecut, gs.gd, dtype=gs.pd.dtype, kd=gs.kd.copy(),
        fftwflags=gs.pd.fftwflags, gammacentered=gs.pd.gammacentered)
    assert ng_q == list(eager.ng_q)
    assert gs.pd.ngmax == eager.ngmax
    assert gs.pd.ngmin == eager.ngmin

    for q in range(len(ng_q)):
        assert np.array_equal(gs.pd.Q_qG[q], eager.Q_qG[q])
        assert np.array_equal(gs.pd.myQ_qG[q], eager.myQ_qG[q])
        assert np.allclose(gs.pd.G2_qG[q], eager.G2_qG[q], atol=1e-14)
    assert len(gs.pd._q_cache) <= gs.pd._max_cache_entries

    # 4. Verify bounded LRU eviction when max_cache_entries is small
    small_pd = LazyPWDescriptor(
        gs.pd.ecut, gs.gd, dtype=gs.pd.dtype, kd=gs.kd.copy(),
        max_cache_entries=2)
    for q in range(len(ng_q)):
        _ = small_pd.Q_qG[q]
        assert len(small_pd._q_cache) <= 2

    # 5. Verify eigenvalues match direct ULM reader
    with Reader(str(gpw)) as reader:
        eig_ref = reader.wave_functions.eigenvalues / reader.ha
    for k in range(gs.kd.nibzkpts):
        for s in range(gs.nspins):
            assert np.allclose(
                gs.kpt_ks[k][s].eps_n, eig_ref[s, k], atol=1e-13)

    # 6. Verify KPT.S_MM is lazy (not materialized until accessed) + setter
    s_mm_reads = 0
    S_ref = np.array([[1.0 + 0.0j, 0.2 - 0.1j],
                      [0.2 + 0.1j, 1.0 + 0.0j]])

    class _LazySMM:
        @property
        def data(self):
            nonlocal s_mm_reads
            s_mm_reads += 1
            return S_ref

    mock_wfs = SimpleNamespace(
        nbands=2,
        P_ani=SimpleNamespace(
            comm=serial_comm,
            data=np.zeros((2, 1), dtype=complex),
            layout=SimpleNamespace(shape_a=[(1,)])),
        ncomponents=1,
        spin=0,
        k=0,
        q=0,
        spin_degeneracy=2,
        weight=1.0,
        C_nM=SimpleNamespace(data=np.eye(2, dtype=complex)),
        S_MM=_LazySMM(),
        P_aMi=None)
    atom_part = AtomPartition(serial_comm, np.zeros(1, dtype=int))
    kpt_lcao = KPT('lcao', mock_wfs, atom_part, 1.0, None, gs.gd)
    assert s_mm_reads == 0
    assert np.allclose(kpt_lcao.S_MM, S_ref.conj())
    assert s_mm_reads == 1
    custom_S = np.eye(2, dtype=complex) * 3.0
    kpt_lcao.S_MM = custom_S
    assert kpt_lcao.S_MM is custom_S
    assert s_mm_reads == 1


@pytest.mark.response
def test_streaming_kspair_and_chiks(in_tmp_dir, gpw_files, mpi, monkeypatch):
    """Verify RAM fast path, _StreamingPsiTHG masks, and ChiKS in MPI."""
    gpw = gpw_files['si_pw']
    gs = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=True)
    context = ResponseContext(txt=None, comm=mpi.comm)

    # 1. Default small-size fast path materializes ndarray in RAM directly
    nblocks = min(2, mpi.comm.size)
    blockcomm, kncomm = block_partition(mpi.comm, nblocks)
    extractor = KohnShamKPointPairExtractor(
        gs, context,
        transitions_blockcomm=blockcomm,
        kpts_blockcomm=kncomm)
    nb = gs.nbands
    n1_t = np.repeat(np.arange(0, 4), nb)
    n2_t = np.tile(np.arange(0, nb), 4)
    s_t = np.zeros(len(n1_t), dtype=int)
    transitions = PairTransitions(
        n1_t=n1_t, n2_t=n2_t, s1_t=s_t, s2_t=s_t)

    k_pc = gs.kd.bzk_kc[:kncomm.size]
    kptpair_ram = extractor.get_kpoint_pairs(k_pc, k_pc, transitions)
    if kptpair_ram is not None:
        assert isinstance(kptpair_ram.ikpt2.psit_hG, np.ndarray)

    # 2. Above threshold: _StreamingPsiTHG slices + boolean masks lazily
    monkeypatch.setattr(kspair_mod, '_STREAM_PSIT_THRESHOLD_BYTES', 0)
    kptpair = extractor.get_kpoint_pairs(k_pc, k_pc, transitions)
    if kptpair is not None:
        assert isinstance(kptpair.ikpt2.psit_hG, _StreamingPsiTHG)
        full = np.asarray(kptpair.ikpt2.psit_hG)
        assert np.allclose(full, kptpair_ram.ikpt2.psit_hG, atol=1e-14)
        sub = kptpair.ikpt2.psit_hG[np.array([1, 3, 4])]
        assert np.allclose(sub, full[[1, 3, 4]], atol=1e-13)
        assert np.allclose(kptpair.ikpt2.psit_hG[2:5], full[2:5], atol=1e-13)
        assert np.allclose(kptpair.ikpt2.psit_hG[0], full[0], atol=1e-13)

        nh_cur = len(full)
        bmask = np.zeros(nh_cur, dtype=bool)
        bmask[[0, 2, nh_cur - 1]] = True
        assert np.allclose(
            kptpair.ikpt2.psit_hG[bmask], full[bmask], atol=1e-13)
        assert np.allclose(
            kptpair.ikpt2.psit_hG[bmask, 1:4], full[bmask, 1:4], atol=1e-13)
        empty_mask = np.zeros(nh_cur, dtype=bool)
        assert kptpair.ikpt2.psit_hG[empty_mask].shape == (0, full.shape[1])
        with pytest.raises(IndexError):
            _ = kptpair.ikpt2.psit_hG[np.array([True, False])]

    # 2. Verify ChiKSCalculator works identically in serial / MPI nblocks
    zd = ComplexFrequencyDescriptor.from_array(np.array([0.0 + 0.2j]) / Ha)
    chiks1 = ChiKSCalculator(
        gs, ResponseContext(txt=None, comm=mpi.comm),
        nblocks=1, ecut=40, nbands=8).calculate('00', [0.0, 0.0, 0.0], zd)
    arr1 = chiks1.blockdist.distribute_as(chiks1.array, len(zd), 'ZgG')

    if mpi.comm.size > 1:
        chiks2 = ChiKSCalculator(
            gs, ResponseContext(txt=None, comm=mpi.comm),
            nblocks=nblocks, ecut=40, nbands=8).calculate(
                '00', [0.0, 0.0, 0.0], zd)
        arr2 = chiks2.blockdist.distribute_as(chiks2.array, len(zd), 'ZgG')
        assert np.allclose(
            arr2, arr1[:, chiks2.blocks1d.myslice, :], atol=1e-12)


@pytest.mark.response
def test_streaming_g0w0_m_tiles(in_tmp_dir, gpw_files, mpi):
    """Verify PairDistribution + _iter_g0w0_m_tiles stream kpt2 lazily."""
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    context = ResponseContext(txt=None, comm=mpi.comm)
    kpf = KPointPairFactory(gs=gs, context=context)
    blockcomm, _ = block_partition(mpi.comm, mpi.comm.size)

    pdist = PairDistribution(kpf, blockcomm, [(0, 0, 0, 2)])
    pairs = list(pdist.kpt_pairs_by_q(np.array([0.0, 0.0, 0.0]), 0, 6))
    assert len(pairs) == 1
    _, kpt1, kpt2 = pairs[0]
    assert isinstance(kpt2, _LazyG0W0KPoint)
    assert kpt2._ut_nR_cached is None

    # Stream tiles with small B_m so multiple tiles are exercised
    B_m = max(1, mpi.comm.size)
    streamed_ut = {}
    for tile_idx, (ktile, m_m, e2, _) in enumerate(
            _iter_g0w0_m_tiles(kpt2, blockcomm, B_m)):
        assert len(ktile.ut_nR) <= max(1, B_m // blockcomm.size)
        streamed_ut[tile_idx] = (m_m.copy(), ktile.ut_nR.copy(), e2.copy())

    # Full-band cache on kpt2 was NEVER triggered!
    assert kpt2._ut_nR_cached is None
    assert kpt2._P_ani_cached is None

    # Compare against eager KPoint tiles
    kpt2_eager = kpf.get_k_point(0, kpt2.K, 0, 6, blockcomm=blockcomm)
    for tile_idx, (ktile, m_m, e2, _) in enumerate(
            _iter_g0w0_m_tiles(kpt2_eager, blockcomm, B_m)):
        m_ref, ut_ref, e2_ref = streamed_ut[tile_idx]
        assert np.array_equal(m_m, m_ref)
        assert np.allclose(ktile.ut_nR, ut_ref, atol=1e-13)
        assert np.allclose(e2, e2_ref, atol=1e-13)


@pytest.mark.response
def test_mpa_uncapped_nblocks_and_pade(in_tmp_dir, gpw_files, mpi):
    """Verify _transpose_WgG, MPA nblocks > npoles, and pade_solve parity."""
    # 1. _transpose_WgG + distribute_as unit test for nblocks > nw (nw=2, 3)
    nG = 13
    npoles = 3
    blockcomm, intrablockcomm = block_partition(mpi.comm, mpi.comm.size)
    bdist = PlaneWaveBlockDistributor(mpi.comm, blockcomm, intrablockcomm)
    gb = Blocks1D(blockcomm, nG)
    rng = np.random.default_rng(42)
    A_full = (rng.normal(size=(npoles, nG, nG))
              + 1j * rng.normal(size=(npoles, nG, nG)))
    A_loc = A_full[:, gb.myslice, :].copy()
    AT_loc = _transpose_WgG(blockcomm, A_loc, nG)
    assert np.allclose(
        AT_loc, A_full.transpose(0, 2, 1)[:, gb.myslice, :], atol=1e-14)

    for nw_test in (2, 3):
        wb = Blocks1D(blockcomm, nw_test)
        W_ref = (rng.normal(size=(nw_test, nG, nG))
                 + 1j * rng.normal(size=(nw_test, nG, nG)))
        W_wGG = np.ascontiguousarray(W_ref[wb.myslice])
        W_WgG = bdist.distribute_as(W_wGG, nw_test, 'WgG')
        assert W_WgG.shape == (nw_test, gb.nlocal, nG)
        assert np.allclose(W_WgG, W_ref[:, gb.myslice, :], atol=1e-14)
        W_wGG_rt = bdist.distribute_as(W_WgG, nw_test, 'wGG')
        assert W_wGG_rt.shape == (wb.nlocal, nG, nG)
        assert np.allclose(W_wGG_rt, W_wGG, atol=1e-14)
        WT_WgG = _transpose_WgG(blockcomm, W_WgG, nG)
        assert np.allclose(
            WT_WgG, W_ref.transpose(0, 2, 1)[:, gb.myslice, :], atol=1e-14)

    # 2. pade_solve accuracy check (chunked ping-pong vs direct reference)
    omega_w = np.array([0.05 + 0.1j, 0.2 + 0.1j, 0.5 + 0.5j, 1.2 + 0.5j])
    poles_ref = np.array([[0.4 - 0.02j, 0.9 - 0.03j]])
    res_ref = np.array([[0.3 + 0.01j, 0.5 - 0.02j]])
    z_w = omega_w**2
    X_wGG = np.sum(
        2 * poles_ref[None, :, :] * res_ref[None, :, :]
        / (z_w[:, None, None] - poles_ref[None, :, :]**2),
        axis=2).reshape(len(omega_w), 1, 1)
    # Replicate across a 3x3 matrix to test chunking & vectorization
    X_mat = np.broadcast_to(X_wGG, (len(omega_w), 3, 3)).copy()
    E_GGp, npr_GG = pade_solve(X_mat, z_w)
    assert np.all(npr_GG == 2)
    assert np.allclose(np.sort(E_GGp[0, 0].real), [0.4, 0.9], atol=1e-6)

    # 3. End-to-end G0W0 MPA with nblocks > npoles under MPI
    if mpi.comm.size > 1:
        mpa_dict = {'npoles': 2, 'wrange': [0 * Ha, 2 * Ha],
                    'varpi': Ha, 'eta0': 0.01 * Ha,
                    'eta_rest': 0.1 * Ha, 'alpha': 1}
        gw1 = G0W0(
            gpw_files['bn_pw'], filename='gw_n1',
            bands=(3, 5), nblocks=1, ecut=40, nbands=9,
            world=mpi.comm, integrate_gamma='sphere', mpa=mpa_dict)
        res1 = gw1.calculate()

        # nblocks = comm.size >= 2; when comm.size == 4, nblocks > npoles = 2
        gwN = G0W0(
            gpw_files['bn_pw'], filename='gw_nN',
            bands=(3, 5), nblocks=mpi.comm.size, ecut=40, nbands=9,
            world=mpi.comm, integrate_gamma='sphere', mpa=mpa_dict)
        resN = gwN.calculate()
        assert np.allclose(resN['qp'], res1['qp'], atol=1e-7)
        assert np.allclose(resN['sigma'], res1['sigma'], atol=1e-7)

        # PPA has nw=2; under MPI-4, nblocks=4 > nw=2 leaves ranks 2..3 with
        # 0 local frequencies during dielectric inversion & distribute_as.
        gw_ppa1 = G0W0(
            gpw_files['bn_pw'], filename='gw_ppa1',
            bands=(3, 5), nblocks=1, ecut=40, nbands=9,
            world=mpi.comm, integrate_gamma='sphere', ppa=True)
        res_ppa1 = gw_ppa1.calculate()

        gw_ppaN = G0W0(
            gpw_files['bn_pw'], filename='gw_ppaN',
            bands=(3, 5), nblocks=mpi.comm.size, ecut=40, nbands=9,
            world=mpi.comm, integrate_gamma='sphere', ppa=True)
        res_ppaN = gw_ppaN.calculate()
        assert np.allclose(res_ppaN['qp'], res_ppa1['qp'], atol=1e-7)
        assert np.allclose(res_ppaN['sigma'], res_ppa1['sigma'], atol=1e-7)


@pytest.mark.response
def test_dyson_and_chi0_tile_skip(in_tmp_dir, gpw_files, mpi):
    """Verify DysonEquationsWithKernel.invert and Chi0 tile-skip parity."""
    nG = 8
    nz = 3
    rng = np.random.default_rng(7)
    gd = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True).gd
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gd)
    nG = qpd.ngmax
    zd = ComplexFrequencyDescriptor.from_array(
        np.linspace(0.1, 0.5, nz) + 0.05j)
    blockcomm, intrablockcomm = block_partition(mpi.comm, mpi.comm.size)
    bdist = PlaneWaveBlockDistributor(mpi.comm, blockcomm, intrablockcomm)
    chiks = Chi('00', qpd, zd, bdist, distribution='zGG')
    chiks.array[:] = (rng.normal(size=chiks.array.shape)
                      + 1j * rng.normal(size=chiks.array.shape)) * 0.05

    class _MockKernel(NoKernel):
        def _add_to(self, x_GG):
            x_GG += np.eye(self.nG) * 0.4 + 0.01j

    hxc = HXCKernel(_MockKernel(nG=nG), NoKernel(nG=nG))
    eqs = DysonEquationsWithKernel(chiks, hxc_kernel=hxc)
    chi_fast = eqs.invert()
    for z in range(len(eqs)):
        xi_GG = chiks.array[z] @ eqs.Khxc_GG
        chi_ref = DysonEquation(chiks.array[z], xi_GG).invert()
        assert np.allclose(chi_fast.array[z], chi_ref, atol=1e-13)

    # Chi0Calculator check with nbands including partially filled/unocc
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    chi0calc = Chi0Calculator(
        gs, ResponseContext(txt=None, comm=mpi.comm),
        wd=zd, ecut=30, nbands=8, hilbert=False, eta=0.1)
    chi0 = chi0calc.calculate([0.0, 0.0, 0.0])
    assert np.isfinite(chi0.body.data_WgG).all()


@pytest.mark.response
def test_bse_matrix_free_haydock_vs_dense_si(in_tmp_dir, mpi):
    """Verify matrix-free Haydock-Lanczos BSE matches dense BSE on Si."""
    a = 5.431
    atoms = bulk('Si', 'diamond', a=a)
    atoms.positions -= a / 8
    calc = mpi.GPAW(
        mode='pw',
        kpts={'size': (2, 2, 2), 'gamma': True},
        occupations=FermiDirac(0.001),
        nbands=10,
        convergence={'bands': -2})
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Si_w6.gpw', 'all')

    w_w = np.linspace(0.0, 8.0, 801)
    common = dict(
        ecut=40.0,
        valence_bands=range(4),
        conduction_bands=range(4, 8),
        eshift=0.8,
        nbands=8,
        txt=None)

    # Compute dense reference in serial_comm to avoid system ScaLAPACK ZLADIV
    # ABI issue on MPI hosts without MKL-matched ScaLAPACK, then broadcast.
    if mpi.comm.rank == 0:
        bse_dense = BSE('Si_w6.gpw', comm=serial_comm, **common)
        _, eps_dense = bse_dense.get_dielectric_function(
            filename=None, eta=0.2, w_w=w_w, write_eig=None)
    else:
        eps_dense = np.empty(len(w_w), dtype=complex)
    mpi.comm.broadcast(eps_dense, 0)

    # Matrix-free Haydock runs across all MPI ranks and must NOT call calculate
    bse_haydock = BSE('Si_w6.gpw', solver='haydock',
                      haydock_max_iter=35, haydock_tol=1e-5,
                      comm=mpi.comm, **common)
    orig_calc = bse_haydock.calculate

    def _forbid_dense(*args, **kwargs):
        raise AssertionError('Dense calculate() must not be called in haydock')

    bse_haydock.calculate = _forbid_dense
    _, eps_haydock = bse_haydock.get_dielectric_function(
        filename=None, eta=0.2, w_w=w_w, write_eig=None)
    bse_haydock.calculate = orig_calc

    assert not hasattr(bse_haydock, 'eig_data')
    rel_diff = np.max(np.abs(eps_haydock - eps_dense)) / np.max(
        np.abs(eps_dense))
    assert rel_diff < 2e-4, f'Haydock vs dense BSE rel_diff={rel_diff}'

    # Also test RPA mode + optical=False (EELS) via solver='haydock' on MPI
    if mpi.comm.rank == 0:
        bse_rpa_dense = BSE(
            'Si_w6.gpw', mode='RPA', comm=serial_comm, **common)
        _, eels_dense = bse_rpa_dense.get_eels_spectrum(
            filename=None, eta=0.2, w_w=w_w, write_eig=None)
    else:
        eels_dense = np.empty(len(w_w), dtype=float)
    mpi.comm.broadcast(eels_dense, 0)

    bse_rpa = BSE('Si_w6.gpw', mode='RPA', comm=mpi.comm, **common)
    _, eels_haydock = bse_rpa.get_eels_spectrum(
        filename=None, eta=0.2, w_w=w_w, write_eig=None,
        solver='haydock', max_iter=60, tol=1e-8)
    assert np.max(np.abs(eels_haydock - eels_dense)) < 1e-7

    # Exercise Haydock disk spill (tiny max_w_bytes=64) + MPI-synchronized
    # early termination: W_GG must be computed once per IBZ q (== nibzkpts),
    # never re-evaluated across Lanczos steps.
    bse_spill = BSE('Si_w6.gpw', solver='haydock',
                    haydock_max_iter=60, haydock_tol=1e-3,
                    comm=mpi.comm, **common)
    w_calls = 0
    orig_w_calc = bse_spill._compute_screened_potential_for_q

    def _counting_w_calc(q_c):
        nonlocal w_calls
        w_calls += 1
        return orig_w_calc(q_c)

    bse_spill._compute_screened_potential_for_q = _counting_w_calc
    vchi_spill = bse_spill.get_vchi(
        w_w=w_w, eta=0.2, optical=True,
        write_eig='haydock_spill_eig.dat', max_w_bytes=64)
    eps_spill = -vchi_spill + 1.0
    nq_ibz = bse_spill.qd.nibzkpts
    assert w_calls == nq_ibz
    assert mpi.comm.min_scalar(w_calls) == mpi.comm.max_scalar(w_calls)
    mpi.comm.barrier()
    if mpi.comm.rank == 0:
        w_eig, _ = read_bse_eigenvalues('haydock_spill_eig.dat')
        assert 10 <= len(w_eig) < 60
    rel_spill = np.max(np.abs(eps_spill - eps_dense)) / np.max(
        np.abs(eps_dense))
    assert rel_spill < 2e-3

    # Verify non-convergence warning when haydock_max_iter is exhausted
    bse_warn = BSE(
        'Si_w6.gpw', mode='RPA', solver='haydock',
        haydock_max_iter=2, haydock_tol=1e-14, comm=mpi.comm,
        ecut=40.0, valence_bands=range(4), conduction_bands=range(4, 8),
        eshift=0.8, nbands=8, txt='bse_haydock_warn.txt')
    bse_warn.get_vchi(w_w=w_w, eta=0.2, optical=True, write_eig=None)
    bse_warn.context.close()
    mpi.comm.barrier()
    if mpi.comm.rank == 0:
        warn_txt = Path('bse_haydock_warn.txt').read_text()
        assert 'WARNING: Haydock BSE did not converge' in warn_txt

    vchi_empty = bse_rpa.get_vchi(
        w_w=np.array([]), eta=0.2, optical=True,
        write_eig=None, solver='haydock')
    assert vchi_empty.shape == (0,)


@pytest.mark.response
@pytest.mark.parametrize('nG', [0, 1])
def test_blockdist_nG_zero_one_distribute_as(nG):
    """Verify PlaneWaveBlockDistributor at nG=0 and nG=1 across MPI ranks."""
    from gpaw.mpi import world

    blockdist = PlaneWaveBlockDistributor(world, world, serial_comm)
    nw = 5
    gblocks = Blocks1D(world, nG)
    wblocks = Blocks1D(world, nw)

    arr_WgG = np.zeros((nw, gblocks.nlocal, nG), dtype=complex)
    assert blockdist.has_distribution(arr_WgG, nw, 'WgG')
    if world.size > 1:
        assert not blockdist.has_distribution(arr_WgG, nw, 'wGG')

    arr_wGG = blockdist.distribute_as(arr_WgG, nw, 'wGG')
    assert arr_wGG.shape == (wblocks.nlocal, nG, nG)
    assert blockdist.has_distribution(arr_wGG, nw, 'wGG')
    if world.size > 1:
        assert not blockdist.has_distribution(arr_wGG, nw, 'WgG')

    arr_back = blockdist.distribute_as(arr_wGG, nw, 'WgG')
    assert arr_back.shape == arr_WgG.shape
