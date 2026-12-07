"""Tests for Wave 11D response optimizations."""
import numpy as np
import pytest
from ase.build import bulk

from gpaw import GPAW, PW
from gpaw.mpi import world
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.pw.descriptor import PWDescriptor
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.bse import BSE
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.dielectric_calculator import _invert_eps_GG
from gpaw.response.frequencies import ComplexFrequencyDescriptor
from gpaw.response.g0w0 import _MPAContractionQueue
from gpaw.response.hilbert import (GWHilbertTransforms, HilbertTransform,
                                   _HILBERT_H_CACHE)
from gpaw.response.kspair import (KohnShamKPointPairExtractor,
                                  _StreamingPsiTHG)
from gpaw.response.pw_parallelization import (Blocks1D,
                                              PlaneWaveBlockDistributor,
                                              block_partition)
from gpaw.response.screened_interaction import MPAHWModel
from gpaw.response.symmetrize import WingSymmetryOperators


def _full_fft_ref(pd, f_nR, Q_G):
    """Reference full 3D FFT via PWDescriptor.fft()."""
    out = np.empty((len(f_nR), len(Q_G)), dtype=complex)
    for i in range(len(f_nR)):
        out[i] = pd.fft(f_nR[i], q=0, Q_G=Q_G, local=True)
    return out


def _full_ifft_ref(pd, c_nG):
    """Reference full 3D iFFT via PWDescriptor.ifft()."""
    out = np.empty((len(c_nG), *pd.gd.N_c), dtype=pd.dtype)
    for i in range(len(c_nG)):
        out[i] = pd.ifft(c_nG[i], q=0, local=True)
    return out


@pytest.mark.parametrize('dtype', [complex, float])
@pytest.mark.parametrize('N_c', [(16, 16, 16), (12, 14, 18), (10, 12, 16)])
def test_pruned_fft_and_ifft_parity(dtype, N_c):
    """Pruned 3D FFT/iFFT must match full 3D FFTW to < 1e-13."""
    cell = np.diag([6.0, 6.5, 7.0])
    gd = GridDescriptor(N_c, cell, pbc_c=True)
    # Use a low ecut so reciprocal support is sparse and triggers pruning.
    pd = PWDescriptor(ecut=2.5, gd=gd, dtype=dtype)
    Q_G = pd.Q_qG[0]
    is_real = (np.dtype(pd.dtype) == np.float64)
    plan_f = pd._get_pruned_fft_plan(Q_G, is_real=is_real, for_ifft=False)
    plan_i = pd._get_pruned_fft_plan(Q_G, is_real=is_real, for_ifft=True)
    assert plan_f is not None
    assert plan_i is not None

    rng = np.random.default_rng(123 + sum(N_c))
    B = 5
    if is_real:
        f_bR = rng.standard_normal((B, *N_c))
    else:
        f_bR = (rng.standard_normal((B, *N_c))
                + 1j * rng.standard_normal((B, *N_c)))

    ref_f = _full_fft_ref(pd, f_bR, Q_G)
    f_bR_orig = f_bR.copy()
    got_f = pd.fft_many(f_bR, q=0, Q_G=Q_G, local=True)
    assert np.max(np.abs(got_f - ref_f)) < 1e-13
    # Verify FFTW_PRESERVE_INPUT: real/complex input is never mutated.
    assert np.array_equal(f_bR, f_bR_orig)

    # Also test scaled 3D strided output (like pair.py n_local_nmG slice)
    if not is_real:
        out_3d = np.full((2, 3, len(Q_G) + 2), -99.0 + 0j, dtype=complex)
        sub = out_3d[:, :2, :len(Q_G)]
        ok = pd.pruned_fft_scaled(f_bR[:4], Q_G, 0.37, sub)
        assert ok
        assert np.max(np.abs(sub.reshape(4, -1) - ref_f[:4] * 0.37)) < 1e-13

    # Shifted Q_G (wrapping across grid boundaries) for complex c2c
    if not is_real:
        coords = np.unravel_index(Q_G, N_c)
        shifted_Q = np.ravel_multi_index(
            (coords[0] + 3, coords[1] - 2, coords[2] + 5), N_c, 'wrap')
        ref_sh = _full_fft_ref(pd, f_bR, shifted_Q)
        got_sh = pd.fft_many(f_bR, q=0, Q_G=shifted_Q, local=True)
        assert np.max(np.abs(got_sh - ref_sh)) < 1e-13

    # Inverse FFT (c2c and c2r with kz == 0 Hermitian fixup)
    c_bG = (rng.standard_normal((B, len(Q_G)))
            + 1j * rng.standard_normal((B, len(Q_G))))
    if is_real:
        # Ensure G=0 is real for real-space symmetry
        c_bG[:, 0] = c_bG[:, 0].real
    ref_i = _full_ifft_ref(pd, c_bG)
    got_i = pd.ifft_many(c_bG, q=0, local=True)
    assert got_i.dtype == np.dtype(dtype)
    assert np.max(np.abs(got_i - ref_i)) < 1e-13


def test_pruned_fft_dense_mask_fallback():
    """Dense Q_G masks must cleanly fall back to full 3D FFT."""
    N_c = (8, 8, 8)
    gd = GridDescriptor(N_c, np.diag([4.0, 4.0, 4.0]), pbc_c=True)
    pd = PWDescriptor(ecut=1.5, gd=gd, dtype=complex)
    dense_Q = np.arange(int(np.prod(N_c)), dtype=np.int32)
    assert pd._get_pruned_fft_plan(
        dense_Q, is_real=False, for_ifft=False) is None
    rng = np.random.default_rng(7)
    f_bR = (rng.standard_normal((3, *N_c))
            + 1j * rng.standard_normal((3, *N_c)))
    ref = _full_fft_ref(pd, f_bR, dense_Q)
    got = pd.fft_many(f_bR, q=0, Q_G=dense_Q, local=True)
    assert np.max(np.abs(got - ref)) < 1e-13


def test_pruned_fft_plan_cache_lru_eviction():
    """Exceeding the 512-entry 1D FFTW plan cache must evict safely."""
    import gpaw.cgpaw as cgpaw
    rng = np.random.default_rng(314)
    # Create >600 distinct (N2, N1, kind) keys on small grids so
    # RespFft1dCache (MAX_PLANS=512) performs >100 LRU evictions while
    # 3 plans (plan_z, plan_y, plan_x) are held simultaneously per call.
    akz = np.array([0], dtype=np.int32)
    koff = np.array([0, 1], dtype=np.int32)
    kval = np.array([0], dtype=np.int32)
    oflat = np.array([0], dtype=np.int32)
    empty = np.empty(0, dtype=np.int32)
    for n1 in range(4, 34):
        for n2 in range(4, 24):
            N0 = 4
            f_bR = (rng.standard_normal((1, N0, n1, n2))
                    + 1j * rng.standard_normal((1, N0, n1, n2)))
            out = np.empty((1, 1), dtype=np.complex128)
            ok = cgpaw.gather_fft_scaled(
                f_bR, akz, koff, kval, oflat, 1.0, out, 0)
            assert ok
            assert np.allclose(out[0, 0], f_bR.sum(), atol=1e-11)
    # Also exercise inverse plans right after evictions
    out_r = np.empty((1, 4, 5, 6), dtype=np.complex128)
    val = np.array([[2.5 - 1.5j]], dtype=np.complex128)
    ok_i = cgpaw.gather_fft_scaled(
        val, akz, koff, kval, oflat, empty, empty,
        1.0 / (4 * 5 * 6), out_r, 0)
    assert ok_i
    assert np.allclose(out_r, val[0, 0] / (4 * 5 * 6), atol=1e-13)


def test_wing_symmetrization_cpp_parity():
    """Fused C++ wing symmetrization matches exact reference to < 1e-14."""
    rng = np.random.default_rng(99)
    nw, nG, nsym = 17, 131, 12
    # Non-orthogonal (hexagonal-like) rotation matrices
    cell_cv = np.array([[3.0, 0.0, 0.0],
                        [-1.5, 2.59807621135, 0.0],
                        [0.2, 0.1, 5.0]])
    icell_cv = np.linalg.inv(cell_cv).T
    U_list = [np.eye(3), -np.eye(3)]
    for _ in range(nsym - 2):
        U_list.append(rng.standard_normal((3, 3)))
    M_svv = np.array([cell_cv.T @ U.T @ icell_cv for U in U_list],
                     dtype=np.float64)
    G_sG = np.array([rng.permutation(nG) for _ in range(nsym)],
                    dtype=np.int32)
    sign_s = np.array([1 if i % 2 == 0 else -1 for i in range(nsym)],
                      dtype=np.int32)

    def _ref(A_in, G_m, s_m, M_m):
        out = np.zeros_like(A_in)
        for s in range(len(s_m)):
            M_c = s_m[s] * M_m[s]
            gath = A_in[:, :, :, G_m[s]]
            rot = np.einsum('wxug,uv->wxvg', gath, M_c)
            if s_m[s] == -1:
                rot = rot[:, ::-1, :, :]
            out += rot
        return out / len(s_m)

    A = (rng.standard_normal((nw, 2, 3, nG))
         + 1j * rng.standard_normal((nw, 2, 3, nG)))

    # 1. Mixed +1 / -1 symmetries (C++ path)
    ws = object.__new__(WingSymmetryOperators)
    ws.M_svv = M_svv
    ws.sign_s = sign_s
    ws.nsym = nsym
    ws.G_sG = G_sG
    A_got = A.copy()
    ws.symmetrize_wxvG(A_got)
    A_ref = _ref(A, G_sG, sign_s, M_svv)
    assert np.max(np.abs(A_got - A_ref)) < 1e-14

    # 2. Time-reversal-only group (nsym=1, sign=-1)
    ws_tr = object.__new__(WingSymmetryOperators)
    ws_tr.M_svv = M_svv[:1]
    ws_tr.sign_s = np.array([-1], dtype=np.int32)
    ws_tr.nsym = 1
    ws_tr.G_sG = G_sG[:1]
    A_tr = A.copy()
    ws_tr.symmetrize_wxvG(A_tr)
    assert np.max(np.abs(A_tr - _ref(A, G_sG[:1], [-1], M_svv[:1]))) < 1e-14

    # 3. Identity-only group (no-op)
    ws_id = object.__new__(WingSymmetryOperators)
    ws_id.M_svv = np.eye(3)[None]
    ws_id.sign_s = np.array([1], dtype=np.int32)
    ws_id.nsym = 1
    ws_id.G_sG = np.arange(nG, dtype=np.int32)[None]
    A_id = A.copy()
    ws_id.symmetrize_wxvG(A_id)
    assert np.array_equal(A_id, A)

    # 4. Empty array
    A_empty = np.empty((0, 2, 3, nG), dtype=complex)
    ws.symmetrize_wxvG(A_empty)

    # 5. Non-contiguous array (fallback path)
    A_nc = np.asfortranarray(A)
    ws.symmetrize_wxvG(A_nc)
    assert np.max(np.abs(A_nc - A_ref)) < 1e-14


def test_mpa_transition_major_and_queue_parity():
    """Transition-major MPA kernel and cross-batch queue match reference."""
    rng = np.random.default_rng(2026)
    nG1, nG2, npols = 23, 51, 6
    g_start, g_stop = 11, 11 + nG1
    myslice = slice(g_start, g_stop)
    W_GGp = (rng.standard_normal((nG1, nG2, npols))
             + 1j * rng.standard_normal((nG1, nG2, npols)))
    ot_GGp = (rng.standard_normal((nG1, nG2, npols))
              + 1j * rng.uniform(0.05, 1.5, (nG1, nG2, npols)))
    # Include zero-residue pole and near-zero denominator edge case
    W_GGp[0, 0, 0] = 0.0
    model = MPAHWModel(W_GGp, ot_GGp, eta=0.05, factor=0.17, pole_last=True)

    M = 136
    deps = rng.standard_normal(M)
    occ = rng.choice([0.0, 1.0, 0.25, 0.75], size=M)
    n_mG = (rng.standard_normal((M, nG2))
            + 1j * rng.standard_normal((M, nG2)))

    # Reference via explicit strided fallback (forces 10-arg path)
    s_got, ds_got = model.contract_HW(deps, occ, n_mG, myslice)
    # Reference via get_HW per transition
    s_ref = np.empty(M, dtype=complex)
    ds_ref = np.empty(M, dtype=complex)
    for m in range(M):
        S_gG, dS_gG = model.get_HW(deps[m], occ[m])
        nc = n_mG[m].conj()
        myn = n_mG[m, myslice]
        s_ref[m] = myn @ S_gG @ nc
        ds_ref[m] = myn @ dS_gG @ nc
    assert np.allclose(s_got, s_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(ds_got, ds_ref, rtol=1e-12, atol=1e-12)

    # Test _MPAContractionQueue across multiple small batches + partial flush
    class _DummySigma:
        def __init__(self, n_slots):
            self.sigma_eskn = np.zeros((1, 1, 1, n_slots), dtype=float)
            self.dsigma_eskn = np.zeros((1, 1, 1, n_slots), dtype=float)

    class _DummyTimer:
        def start(self, name):
            pass

        def stop(self, name):
            pass

    sig_q = _DummySigma(10)
    sig_r = _DummySigma(10)
    queue = _MPAContractionQueue(model, sig_q, myslice, nG2)
    queue.capacity = 40  # Force multiple flushes + remainder flush
    timer = _DummyTimer()

    pos = 0
    for bn, bm, nn0 in [(2, 7, 0), (3, 11, 2), (1, 45, 5), (4, 11, 6)]:
        K = bn * bm
        slot = (0, 0, 0, slice(nn0, nn0 + bn))
        d_sub = deps[pos:pos + K]
        f_sub = occ[pos:pos + K]
        n_sub = n_mG[pos:pos + K].copy()
        queue.enqueue(d_sub, f_sub, n_sub, slot, bn, bm, timer)
        # Overwrite source buffer immediately to verify queue owns its payload
        n_sub[:] = 1e9
        s_k, ds_k = model.contract_HW(
            d_sub, f_sub, n_mG[pos:pos + K], myslice)
        sig_r.sigma_eskn[slot] += s_k.reshape(bn, bm).real.sum(axis=1)
        sig_r.dsigma_eskn[slot] += ds_k.reshape(bn, bm).real.sum(axis=1)
        pos += K
    queue.flush(timer)
    assert np.max(np.abs(sig_q.sigma_eskn - sig_r.sigma_eskn)) < 1e-12
    assert np.max(np.abs(sig_q.dsigma_eskn - sig_r.dsigma_eskn)) < 1e-12


def test_lapack_invert_eps_gg():
    """LAPACK zgetrf/zgetri inversion matches np.linalg.inv and errors."""
    rng = np.random.default_rng(11)
    # nG = 0 and nG = 1
    assert _invert_eps_GG(np.empty((0, 0), complex)).shape == (0, 0)
    m1 = np.array([[2.0 + 1.0j]])
    assert np.allclose(_invert_eps_GG(m1), 1.0 / m1)

    # General complex non-Hermitian (both copy and overwrite_a=True)
    nG = 37
    A = (rng.standard_normal((nG, nG)) + 1j * rng.standard_normal((nG, nG)))
    A = 0.1 * A + np.eye(nG)
    ref = np.linalg.inv(A)
    got_copy = _invert_eps_GG(A, is_imag_or_static=False, overwrite_a=False)
    assert np.max(np.abs(got_copy - ref)) < 1e-13
    # Verify A was not mutated when overwrite_a=False
    assert np.max(np.abs(A @ got_copy - np.eye(nG))) < 1e-13

    A_in = A.copy()
    got_ip = _invert_eps_GG(A_in, is_imag_or_static=False, overwrite_a=True)
    assert got_ip is A_in
    assert np.max(np.abs(got_ip - ref)) < 1e-13

    # HPD static matrix
    H = A @ A.conj().T + np.eye(nG)
    H_in = H.copy()
    got_hpd = _invert_eps_GG(H_in, is_imag_or_static=True, overwrite_a=True)
    assert np.max(np.abs(got_hpd - np.linalg.inv(H))) < 1e-13

    # Singular matrix raises LinAlgError
    S = np.zeros((4, 4), dtype=complex)
    with pytest.raises(np.linalg.LinAlgError):
        _invert_eps_GG(S, is_imag_or_static=False, overwrite_a=True)


def test_hilbert_transform_cache():
    """HilbertTransform and GWHilbertTransforms reuse cached H matrices."""
    omega_w = np.linspace(0.0, 2.0, 41)
    ht1 = HilbertTransform(omega_w, 0.05, timeordered=False)
    ht2 = HilbertTransform(omega_w.copy(), 0.05, timeordered=False)
    assert ht1.H_ww is ht2.H_ww
    assert not ht1.H_ww.flags.writeable
    assert len(_HILBERT_H_CACHE) >= 1

    # Different parameters must not collide
    ht_to = HilbertTransform(omega_w, 0.05, timeordered=True)
    ht_eta = HilbertTransform(omega_w, 0.10, timeordered=False)
    assert ht_to.H_ww is not ht1.H_ww
    assert ht_eta.H_ww is not ht1.H_ww

    # GWHilbertTransforms caches stacked array and matches exact transform
    gw1 = GWHilbertTransforms(omega_w, 0.05)
    gw2 = GWHilbertTransforms(omega_w, 0.05)
    assert gw1._stacked_H_nww is gw2._stacked_H_nww
    rng = np.random.default_rng(5)
    A = (rng.standard_normal((len(omega_w), 4, 4))
         + 1j * rng.standard_normal((len(omega_w), 4, 4)))
    out_pair = gw1(A)
    A_p = A.copy()
    gw1.htp(A_p)
    A_m = A.copy()
    gw1.htm(A_m)
    assert np.max(np.abs(out_pair[0] - A_p)) < 1e-13
    assert np.max(np.abs(out_pair[1] - A_m)) < 1e-13


@pytest.mark.parametrize('nG,nw', [(0, 5), (0, 0), (5, 0), (1, 3), (7, 5)])
def test_issue44_distribute_frequencies_empty_and_uneven(nG, nw):
    """Regression test for Issue #44: distribute_frequencies at nG=0/nw=0."""
    for nblocks in sorted({1, world.size}):
        blockcomm, intrablockcomm = block_partition(world, nblocks)
        dist = PlaneWaveBlockDistributor(world, blockcomm, intrablockcomm)
        gblocks = Blocks1D(blockcomm, nG)
        rng = np.random.default_rng(17)
        full = (rng.standard_normal((nw, nG, nG))
                + 1j * rng.standard_normal((nw, nG, nG)))
        in_WgG = np.ascontiguousarray(full[:, gblocks.myslice, :])
        out_wGG = dist.distribute_frequencies(in_WgG, nw)
        mynw = (nw + world.size - 1) // world.size
        wa = min(world.rank * mynw, nw)
        wb = min(wa + mynw, nw)
        assert out_wGG.shape == (wb - wa, nG, nG)
        if wb > wa and nG > 0:
            assert np.allclose(out_wGG, full[wa:wb], atol=1e-14)


def test_bse_tda_lower_triangle_and_haydock_w_folding(in_tmp_dir):
    """Dense TDA lower-triangle assembly & Haydock W folding match full BSE."""
    atoms = bulk('Si', 'diamond', a=5.43)
    calc = GPAW(
        mode=PW(150),
        xc='LDA',
        kpts={'size': (2, 2, 2), 'gamma': True},
        nbands=8,
        convergence={'bands': 8},
        txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('si_bse.gpw', mode='all')
    world.barrier()

    w_w = np.linspace(0.0, 8.0, 41)

    # 1. TDA dense: lower_triangle_only vs full assembly (serial & MPI)
    bse_full = BSE('si_bse.gpw', valence_bands=range(2, 4),
                   conduction_bands=range(4, 7),
                   ecut=30.0, nbands=8, mode='BSE', txt=None)
    mat_full = bse_full.calculate(optical=True, _lower_triangle_only=False)
    assert not mat_full.lower_triangle_only
    eig_full = bse_full.diagonalize_bse_matrix(mat_full)

    bse_low = BSE('si_bse.gpw', valence_bands=range(2, 4),
                  conduction_bands=range(4, 7),
                  ecut=30.0, nbands=8, mode='BSE', txt=None)
    mat_low = bse_low.calculate(optical=True, _lower_triangle_only=True)
    assert mat_low.lower_triangle_only
    eig_low = bse_low.diagonalize_bse_matrix(mat_low)
    assert np.max(np.abs(eig_low[0] - eig_full[0])) < 1e-11

    # Compare optical spectrum from folded Haydock vs unfolded Haydock
    # (max_w_bytes=1 forces uncached/unfolded path) for nv=2 <= nc=3.
    vchi_dense = bse_low.get_vchi(w_w=w_w, eta=0.2, optical=True)
    vchi_dense_full = bse_full.get_vchi(w_w=w_w, eta=0.2, optical=True)
    assert np.max(np.abs(vchi_dense - vchi_dense_full)) < 1e-10

    vchi_hay_fold = bse_low.get_vchi(
        w_w=w_w, eta=0.2, optical=True, solver='haydock', max_iter=60,
        tol=1e-10)
    vchi_hay_unfold = bse_low.get_vchi(
        w_w=w_w, eta=0.2, optical=True, solver='haydock', max_iter=60,
        tol=1e-10, max_w_bytes=1)
    assert np.max(np.abs(vchi_hay_fold - vchi_hay_unfold)) < 1e-10

    # 2. Haydock with nc < nv (folds W into rho4)
    bse_nvgt = BSE('si_bse.gpw', valence_bands=range(1, 4),
                   conduction_bands=range(4, 6),
                   ecut=30.0, nbands=8, mode='BSE', txt=None)
    vchi_h2_fold = bse_nvgt.get_vchi(
        w_w=w_w, eta=0.2, optical=True, solver='haydock', max_iter=60,
        tol=1e-10)
    vchi_h2_unfold = bse_nvgt.get_vchi(
        w_w=w_w, eta=0.2, optical=True, solver='haydock', max_iter=60,
        tol=1e-10, max_w_bytes=1)
    assert np.max(np.abs(vchi_h2_fold - vchi_h2_unfold)) < 1e-10

    # 3. Non-TDA (coupling: overlapping val & con bands -> full assembly)
    bse_nontda = BSE('si_bse.gpw', valence_bands=range(3, 5),
                     conduction_bands=range(3, 5),
                     ecut=30.0, nbands=8, mode='BSE', txt=None)
    assert not bse_nontda.use_tammdancoff
    vchi_nt = bse_nontda.get_vchi(w_w=w_w, eta=0.2, optical=True)
    assert np.all(np.isfinite(vchi_nt))


def test_chiks_lazy_serial_extraction(in_tmp_dir):
    """ChiKS uses lazy _StreamingPsiTHG on serial GS and matches eager."""
    atoms = bulk('Si', 'diamond', a=5.43)
    calc = GPAW(
        mode=PW(150),
        xc='LDA',
        kpts={'size': (2, 2, 2), 'gamma': True},
        nbands=8,
        convergence={'bands': 8},
        txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('si_chiks.gpw', mode='all')
    world.barrier()

    gs = ResponseGroundStateAdapter.from_gpw_file('si_chiks.gpw')
    ctx = ResponseContext(txt=None, comm=world)

    # Verify lazy_psit returns _StreamingPsiTHG even for tiny arrays
    ext = KohnShamKPointPairExtractor(
        gs, ctx,
        transitions_blockcomm=world,
        kpts_blockcomm=block_partition(world, world.size)[1])
    k_pc = np.array([[0.0, 0.0, 0.0]])
    n_t = np.array([0, 1, 2, 3])
    s_t = np.zeros(4, dtype=int)
    ext.tblocks = Blocks1D(world, len(n_t))
    ext.lazy_psit = True
    data_lazy = ext.serial_extract_kptdata(k_pc, n_t, s_t)
    ext.lazy_psit = False
    data_eager = ext.serial_extract_kptdata(k_pc, n_t, s_t)
    if data_lazy is not None:
        assert isinstance(data_lazy[5], _StreamingPsiTHG)
        assert isinstance(data_eager[5], np.ndarray)
        assert np.allclose(np.asarray(data_lazy[5]), data_eager[5], atol=1e-14)
        if len(data_lazy[5]) > 0:
            assert np.allclose(data_lazy[5][0], data_eager[5][0], atol=1e-14)

    # End-to-end ChiKS parity: lazy shared-iFFT path vs non-shared fallback
    zd = ComplexFrequencyDescriptor.from_array(np.array([0.0 + 0.2j,
                                                         1.0 + 0.2j]))
    chiks_calc = ChiKSCalculator(gs, context=ctx, ecut=30.0, nbands=8)
    chi_lazy = chiks_calc.calculate('00', [0.0, 0.0, 0.0], zd)
    orig_can = chiks_calc._can_use_shared_ifft
    chiks_calc._can_use_shared_ifft = lambda: False
    try:
        chi_eager = chiks_calc.calculate('00', [0.0, 0.0, 0.0], zd)
    finally:
        chiks_calc._can_use_shared_ifft = orig_can
    assert np.allclose(chi_lazy.array, chi_eager.array, atol=1e-13)
