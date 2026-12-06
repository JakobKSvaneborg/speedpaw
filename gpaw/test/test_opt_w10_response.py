import numpy as np
import pytest
from ase.units import Ha

import gpaw.cgpaw as cgpaw
from gpaw import fftw
from gpaw.ffbt import c_lm, ffbt, rescaled_fourier_bessel_transform
from gpaw.ibz2bz import IBZ2BZMap
from gpaw.mpi import serial_comm
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.bse import BSE
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.df import DielectricFunction
from gpaw.response.dielectric_calculator import _DielectricFunctionCalculator
from gpaw.response.frequencies import ComplexFrequencyDescriptor
from gpaw.response.g0w0 import G0W0, QSymmetryOp
from gpaw.response.ifft_cache import FixedStrideIFFTCache
from gpaw.response.screened_interaction import MPAHWModel
from gpaw.response.symmetrize import BodySymmetryOperators
from gpaw.spline import Spline


def test_fftw_lazy_directions_weak_cache_subplan_and_wisdom(monkeypatch):
    if not fftw.have_fftw():
        pytest.skip('FFTW not compiled')

    fftw.clear_plan_cache()
    try:
        # 1. Lazy direction creation for main plans and subplans
        plan = fftw.FFTWPlans((12, 12, 12), complex,
                              flags=fftw.ESTIMATE, blocksize=4)
        assert plan._fftplan is None
        assert plan._ifftplan is None
        assert len(plan._subplans_fft) == 0
        assert len(plan._subplans_ifft) == 0

        rng = np.random.default_rng(11)
        data = rng.normal(size=(4, 12, 12, 12)) + 1j * rng.normal(
            size=(4, 12, 12, 12))
        plan.tmp_R[:] = data
        plan.fft()
        assert plan._fftplan is not None
        assert plan._ifftplan is None

        # Subplan creation for n=2 must NOT overwrite live tmp_R[:2] or tmp_Q
        live = rng.normal(size=(4, 12, 12, 12)) + 1j * rng.normal(
            size=(4, 12, 12, 12))
        plan.tmp_R[:] = live
        sub_fft = plan._get_subplan_fft(2)
        assert sub_fft is not None
        assert 2 in plan._subplans_fft
        assert 2 not in plan._subplans_ifft
        assert np.array_equal(plan.tmp_R, live)

        # Executing subplan fft(2) matches numpy fftn on first 2 slices
        plan.fft(2)
        ref_q = np.fft.fftn(live[:2], axes=(-3, -2, -1))
        assert np.allclose(plan.tmp_Q[:2], ref_q, atol=1e-13)
        # Untouched slices [2:4] stay intact
        assert np.array_equal(plan.tmp_R[2:], live[2:])

        # Real-grid subplan creation must also preserve live tmp_R/tmp_Q
        rplan = fftw.FFTWPlans((12, 12, 12), float,
                               flags=fftw.ESTIMATE, blocksize=4)
        rlive = rng.normal(size=(4, 12, 12, 12))
        rplan.tmp_R[:] = rlive
        _ = rplan._get_subplan_fft(3)
        assert np.array_equal(rplan.tmp_R, rlive)
        rplan.fft(3)
        ref_rq = np.fft.rfftn(rlive[:3], axes=(-3, -2, -1))
        assert np.allclose(rplan.tmp_Q[:3], ref_rq, atol=1e-13)

        # 2. Lazy MEASURE preserves pre-filled buffers (including real padding)
        # and matches ESTIMATE
        monkeypatch.setattr(fftw.FFTWPlans, '_overwrite_flags', None)
        p_mea = fftw.FFTWPlans((16, 16, 16), complex, flags=fftw.MEASURE)
        p_est = fftw.FFTWPlans((16, 16, 16), complex, flags=fftw.ESTIMATE)
        arr = rng.normal(size=(16, 16, 16)) + 1j * rng.normal(
            size=(16, 16, 16))
        p_mea.tmp_R[:] = arr
        p_est.tmp_R[:] = arr
        p_mea.fft()
        p_est.fft()
        assert np.allclose(p_mea.tmp_Q, p_est.tmp_Q, atol=1e-13)
        p_mea.ifft()
        p_est.ifft()
        assert np.allclose(p_mea.tmp_R, p_est.tmp_R, atol=1e-13)
        assert np.allclose(p_mea.tmp_R / arr.size, arr, atol=1e-13)

        # Real-grid lazy MEASURE preserves full tmp_Q backing buffer (with pad)
        rp_mea = fftw.FFTWPlans((16, 16, 16), float, flags=fftw.MEASURE)
        rp_est = fftw.FFTWPlans((16, 16, 16), float, flags=fftw.ESTIMATE)
        rarr = rng.normal(size=(16, 16, 16))
        rp_mea.tmp_R[:] = rarr
        rp_est.tmp_R[:] = rarr
        pad_view = rp_mea.tmp_Q.view(float)[..., 16:]
        pad_sentinel = rng.normal(size=pad_view.shape)
        pad_view[:] = pad_sentinel
        rp_mea._ensure_fftplan(preserve_buffers=True)
        assert np.array_equal(rp_mea.tmp_R, rarr)
        assert np.array_equal(rp_mea.tmp_Q.view(float)[..., 16:], pad_sentinel)
        rp_mea.fft()
        rp_est.fft()
        assert np.allclose(rp_mea.tmp_Q, rp_est.tmp_Q, atol=1e-13)

        # Large / batched grids preserve MEASURE when _overwrite_flags is None
        p_large = fftw.create_plans((32, 32, 32), complex,
                                    flags=fftw.MEASURE, blocksize=2)
        assert p_large._flags == fftw.MEASURE
        p_med_single = fftw.create_plans((24, 24, 24), float,
                                         flags=fftw.MEASURE)
        assert p_med_single._flags == fftw.ESTIMATE

        # 3. _weak_plan_cache retains still-live plans evicted from _plan_cache
        fftw.clear_plan_cache()
        kept = fftw.create_plans((10, 10, 10), complex, flags=fftw.ESTIMATE)
        others = []
        for k in range(fftw._MAX_PLAN_CACHE + 4):
            others.append(
                fftw.create_plans((10 + 2 * (k + 1), 10, 10), complex,
                                  flags=fftw.ESTIMATE))
        # `kept` was evicted from _plan_cache but stays live via weak cache
        assert len(fftw._plan_cache) <= fftw._MAX_PLAN_CACHE
        reused = fftw.create_plans((10, 10, 10), complex, flags=fftw.ESTIMATE)
        assert reused is kept
        del others

        # 4. FFTW wisdom export/import round-trip and size cap
        w_str = fftw.export_wisdom()
        assert isinstance(w_str, str) and len(w_str) > 0
        assert fftw.import_wisdom(w_str) is True
        assert fftw.import_wisdom(w_str, max_bytes=4) is False
        assert fftw.import_wisdom('') is False
    finally:
        monkeypatch.undo()
        fftw.clear_plan_cache()


def test_ibz2bz_map_pseudo_waves_out_and_gather_fft_scaled():
    rng = np.random.default_rng(7)
    N_c = (8, 10, 12)
    U_rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=int)
    U_id = np.eye(3, dtype=int)

    for dtype in (np.complex128, np.float64):
        if dtype is np.complex128:
            ut = (rng.normal(size=(5, *N_c))
                  + 1j * rng.normal(size=(5, *N_c)))
        else:
            ut = rng.normal(size=(5, *N_c))

        for U_cc in (U_id, U_rot):
            for tr in (False, True):
                m = IBZ2BZMap(
                    ik_c=np.zeros(3), U_cc=U_cc, b_a=np.array([0]),
                    R_aii=[], time_reversal=tr, spos_ac=np.zeros((1, 3)),
                    k_c=np.zeros(3))
                # Public fresh-result contract
                res = m.map_pseudo_waves(ut)
                assert res is not ut
                ref = np.stack([m.map_pseudo_wave(u) for u in ut], axis=0)
                assert np.allclose(res, ref, atol=1e-14)

                # Direct out= buffer
                out = np.empty_like(ut)
                ret = m.map_pseudo_waves(ut, out=out)
                assert ret is out
                assert np.allclose(out, ref, atol=1e-14)

                # Aliased out= must remain exact
                aliased = ut.copy()
                ret2 = m.map_pseudo_waves(aliased, out=aliased)
                assert ret2 is aliased
                assert np.allclose(aliased, ref, atol=1e-14)

                # allow_view=True returns zero-copy view only on pure identity
                v = m.map_pseudo_waves(ut, allow_view=True)
                assert np.allclose(v, ref, atol=1e-14)
                if (U_cc == U_id).all() and not tr:
                    assert v is ut

    # gather_fft_scaled on contiguous and strided 3D outputs
    src = rng.normal(size=(6, 120)) + 1j * rng.normal(size=(6, 120))
    idx32 = rng.integers(0, 120, size=35, dtype=np.int32)
    idx64 = idx32.astype(np.int64)
    dv = 0.137
    ref = src[:, idx32].reshape(2, 3, 35) * dv

    out_contig = np.empty((2, 3, 35), dtype=np.complex128)
    cgpaw.gather_fft_scaled(src, idx32, dv, out_contig)
    assert np.allclose(out_contig, ref, atol=1e-14)

    big = np.zeros((2, 3, 40), dtype=np.complex128)
    strided = big[:, :, 2:37]
    cgpaw.gather_fft_scaled(src, idx64, dv, strided)
    assert np.allclose(strided, ref, atol=1e-14)
    assert np.all(big[:, :, :2] == 0.0)
    assert np.all(big[:, :, 37:] == 0.0)

    # C helpers reject overlapping and byte-swapped arrays cleanly
    with pytest.raises(ValueError):
        cgpaw.gather_fft_scaled(src, idx32, dv, src[:, :35])
    swapped_src = src.byteswap().view(src.dtype.newbyteorder())
    with pytest.raises(ValueError):
        cgpaw.gather_fft_scaled(swapped_src, idx32, dv, out_contig)

    m_rot = IBZ2BZMap(
        ik_c=np.zeros(3), U_cc=U_rot, b_a=np.array([0]),
        R_aii=[], time_reversal=True, spos_ac=np.zeros((1, 3)),
        k_c=np.zeros(3))
    ut_c = rng.normal(size=(3, *N_c)) + 1j * rng.normal(size=(3, *N_c))
    perm = m_rot._get_grid_permutation(N_c)
    with pytest.raises(ValueError):
        cgpaw.map_pseudo_waves_gather(
            ut_c.reshape(3, -1), perm, ut_c.reshape(3, -1), 1)
    # Python wrapper falls back cleanly on byte-swapped inputs
    ut_swap = ut_c.byteswap().view(ut_c.dtype.newbyteorder())
    assert np.allclose(
        m_rot.map_pseudo_waves(ut_swap), m_rot.map_pseudo_waves(ut_c),
        atol=1e-14)


@pytest.mark.response
def test_ifft_cache_run_eviction_and_duplicate_bands(gpw_files):
    gs = ResponseGroundStateAdapter.from_gpw_file(
        gpw_files['si_pw'], lazy=True)
    ut_probe = gs.pd.ifft_many(gs.kpt_ks[0][0].psit_nG[0:1], 0)
    band_bytes = int(ut_probe.nbytes)

    # Allocation-level eviction: storing a 3-band run charges 3*band_bytes once
    cache = FixedStrideIFFTCache(
        state_id=5101, gd=gs.gd, dtype=gs.dtype,
        max_bytes=band_bytes * 4, stride=1)
    ut_03 = cache.get_band_slice(gs, 0, 0, 0, 3)
    assert cache.nbytes == band_bytes * 3
    assert len(cache._runs) == 1
    assert not ut_03.flags.writeable

    # Zero-copy slice hit when out is None (must remain read-only)
    ut_13 = cache.get_band_slice(gs, 0, 0, 1, 3)
    assert np.shares_memory(ut_13, ut_03)
    assert not ut_13.flags.writeable
    assert np.allclose(ut_13, ut_03[1:3], atol=1e-14)
    with pytest.raises(ValueError):
        ut_13[0, 0, 0, 0] = 0.0

    # Stride-1 get_block() after multi-band caching must slice only block 1!
    blk1 = cache.get_block(gs, 0, 0, 1)
    assert blk1.shape[0] == 1
    assert not blk1.flags.writeable
    assert np.allclose(blk1[0], ut_03[1], atol=1e-14)

    # out= writes into caller buffer and keeps caller buffer writable
    buf = gs.gd.empty(2, gs.dtype)
    ut_13_out = cache.get_band_slice(gs, 0, 0, 1, 3, out=buf)
    assert np.shares_memory(ut_13_out, buf)
    assert ut_13_out.flags.writeable
    assert np.allclose(ut_13_out, ut_03[1:3], atol=1e-14)

    # Adding a 2-band run evicts the 3-band run atomically (no leftover keys)
    _ = cache.get_band_slice(gs, 0, 0, 3, 5)
    assert cache.nbytes <= cache.max_bytes
    assert len(cache._runs) == 1
    assert {k[4] for k in cache._cache} == {3, 4}

    # Duplicate and non-contiguous band requests
    ut_dup = cache.get_bands(gs, 0, [0, 0, 0, 0], [4, 1, 4, 2])
    assert ut_dup.shape[0] == 4
    assert np.allclose(ut_dup[0], ut_dup[2], atol=1e-14)
    assert np.allclose(ut_dup[1], ut_03[1], atol=1e-14)
    assert np.allclose(ut_dup[3], ut_03[2], atol=1e-14)


@pytest.mark.response
def test_bse_kpt_cache_respects_rss_budget(gpw_files):
    from gpaw.response.pair import KPointPairFactory
    gpw = gpw_files['si_pw']
    bse = BSE(
        gpw, ecut=30, valence_bands=[2, 3], conduction_bands=[4, 5],
        nbands=8, eshift=0.0, mode='BSE', integrate_gamma='sphere',
        comm=serial_comm, txt=None)
    kpf = KPointPairFactory(gs=bse.gs, context=bse.context)

    # Tight 1 MiB budget AND ultra-tight 2-entry budget to exercise both
    # oversized rejection and IBZ->BZ eviction accounting on identity K-points.
    probe = kpf.get_k_point(0, 0, 0, 4)
    entry_bytes = int(probe.ut_nR.nbytes) + sum(
        int(P.nbytes) for P in probe.P_ani)
    for cap in (1024 * 1024, max(1, entry_bytes // 2), entry_bytes * 2):
        get_kpt = bse._create_bse_kpt_caches(max_cache_bytes=cap)
        for K in range(len(bse.kd.bzk_kc)):
            for n1, n2 in ((0, 4), (4, 8)):
                kpt = get_kpt(kpf, 0, K, n1, n2)
                assert not hasattr(kpt, '_ut_conj_cache')

                # Count actual live unique array bytes held in both caches
                seen_ids: set[int] = set()
                live_bytes = 0
                for arr, _ in get_kpt._ibz_ut_cache.values():
                    if id(arr) not in seen_ids:
                        seen_ids.add(id(arr))
                        live_bytes += int(arr.nbytes)
                for kobj, _ in get_kpt._bz_kpt_cache.values():
                    if id(kobj.ut_nR) not in seen_ids:
                        seen_ids.add(id(kobj.ut_nR))
                        live_bytes += int(kobj.ut_nR.nbytes)
                    for P in kobj.P_ani:
                        if id(P) not in seen_ids:
                            seen_ids.add(id(P))
                            live_bytes += int(P.nbytes)
                assert live_bytes <= cap


def test_mpa_contract_hw_vectorized_parity_and_edge_cases():
    rng = np.random.default_rng(2026)
    nG1, nG2, npoles = 12, 16, 6
    eta = 0.04
    factor = 0.091

    W_GGp = (rng.normal(size=(nG1, nG2, npoles))
             + 1j * rng.normal(size=(nG1, nG2, npoles)))
    # Include exact zero residues
    W_GGp[0, :, 2] = 0.0
    W_GGp[:, 3, 4] = 0.0
    ot_GGp = (np.abs(rng.normal(scale=0.6, size=(nG1, nG2, npoles))) + 0.08
              - 1j * (np.abs(rng.normal(scale=0.25, size=(nG1, nG2, npoles)))
                      + 0.02))
    # Near-resonant pole (very small imaginary part near eta)
    ot_GGp[1, 1, 0] = 0.25 + 1j * (eta - 1e-6)
    # Extreme pole for mpa_cdiv fallback
    ot_GGp[2, 2, 1] = 1e140 - 1j * 1e140

    model = MPAHWModel(W_GGp, ot_GGp, eta, factor, pole_last=True)

    # Interleaved occupied, empty, and fractional occupations across sizes
    for M in (1, 3, 7, 19, 67, 130):
        occ = np.empty(M, dtype=float)
        for m in range(M):
            r = m % 5
            if r == 0:
                occ[m] = 1.0
            elif r == 1:
                occ[m] = 0.0
            elif r == 2:
                occ[m] = 0.37
            elif r == 3:
                occ[m] = 0.81
            else:
                occ[m] = 0.0
        deps = rng.normal(scale=0.5, size=M)
        deps[0] = -0.25  # Hits near-resonant pole at (1, 1, 0)
        n_mG = rng.normal(size=(M, nG2)) + 1j * rng.normal(size=(M, nG2))

        for myslice in (slice(0, nG1), slice(2, 2 + nG1)):
            if myslice.stop > nG2:
                continue
            s, ds = model.contract_HW(deps, occ, n_mG, myslice)
            ref_s = np.zeros(M, dtype=complex)
            ref_ds = np.zeros(M, dtype=complex)
            for m in range(M):
                S_gG, dS_gG = model.get_HW(deps[m], occ[m])
                myn = n_mG[m, myslice]
                nc = n_mG[m].conj()
                ref_s[m] = myn @ S_gG @ nc
                ref_ds[m] = myn @ dS_gG @ nc
            assert np.allclose(s, ref_s, rtol=1e-12, atol=1e-12)
            assert np.allclose(ds, ref_ds, rtol=1e-12, atol=1e-12)


def test_symmetrize_wgg_batch_dielectric_solve_and_ffbt():
    rng = np.random.default_rng(99)
    # 1. symmetrize_wGG_batch vs GG_shuffle reference
    nw, nG, nsym = 17, 29, 8
    A = rng.normal(size=(nw, nG, nG)) + 1j * rng.normal(size=(nw, nG, nG))
    G_sG = np.array([rng.permutation(nG) for _ in range(nsym)],
                    dtype=np.int32)
    sign_s = np.array([1, -1, 1, -1, 1, 1, -1, -1], dtype=np.int32)

    A_ref = A.copy()
    tmp = np.empty((nG, nG), dtype=np.complex128)
    for w in range(nw):
        tmp.fill(0.0)
        for s in range(nsym):
            cgpaw.GG_shuffle(G_sG[s], int(sign_s[s]), A_ref[w], tmp)
        A_ref[w] = tmp / nsym

    ops = BodySymmetryOperators.__new__(BodySymmetryOperators)
    ops.G_sG = G_sG
    ops.sign_s = sign_s
    ops.nsym = nsym
    ops._G_sG_i32 = G_sG
    ops._sign_s_i32 = sign_s
    A_new = A.copy()
    ops.symmetrize_wGG(A_new)
    assert np.allclose(A_new, A_ref, rtol=1e-14, atol=1e-14)

    # 2. GWP / GWS solve vs explicit inv @ B
    sqrtV = rng.uniform(0.5, 2.0, size=18)
    chi0 = (rng.normal(scale=0.05, size=(18, 18))
            + 1j * rng.normal(scale=0.05, size=(18, 18)))
    fxc = (rng.normal(scale=0.05, size=(18, 18))
           + 1j * rng.normal(scale=0.05, size=(18, 18)))
    I_GG = np.eye(18)
    chiVV = (chi0 * sqrtV[:, None]) * sqrtV
    chiVVfxc = chiVV @ fxc
    for mode, ref_eps in [
        ('GWP', I_GG - np.linalg.inv(I_GG - chiVVfxc + chiVV) @ chiVV),
        ('GWS', np.linalg.inv(I_GG + chiVVfxc - chiVV) @ (I_GG - chiVV)),
    ]:
        dfc = _DielectricFunctionCalculator(
            sqrtV, chi0, mode, fxc_GG=fxc, I_GG=I_GG)
        assert np.allclose(dfc.get_eps_GG(), ref_eps, rtol=1e-13, atol=1e-13)

    # 3. QSymmetryOp.get_M_vv cached inverse vs direct
    cell = np.array([[3.2, 0.4, 0.1], [0.2, 4.1, 0.3], [0.0, 0.1, 5.0]])
    U = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    symop = QSymmetryOp(0, U, 1)
    M_ref = cell.T @ U.T @ np.linalg.inv(cell).T
    assert np.allclose(symop.get_M_vv(cell), M_ref, atol=1e-14)
    assert np.allclose(
        symop.get_M_vv(cell, icell_cv=np.linalg.inv(cell).T),
        M_ref, atol=1e-14)

    # 4. ffbt exactness sanity check
    N = 256
    Q = 512
    dr = 10.0 / N
    r_g = np.arange(N) * dr
    k_q = np.arange(Q) * (np.pi / (Q * dr))
    f_g = np.exp(-0.5 * r_g**2)
    for l in range(5):
        got = ffbt(l, f_g, r_g, k_q)
        ref = np.zeros(Q)
        for m in range(l + 1):
            ref += (k_q**m
                    * np.fft.fft(c_lm[l][m] * r_g**(m + 1) * f_g, 2 * Q)
                    [:Q].real) * dr
        assert np.allclose(got, ref, rtol=1e-13, atol=1e-13)
    sp = Spline.from_data(1, 5.0, np.exp(-np.linspace(0, 5, 50)**2))
    ksp = rescaled_fourier_bessel_transform(sp, N=256)
    assert np.isfinite(ksp(0.0))


@pytest.mark.response
def test_w10_end_to_end_df_chiks_gw_mpa_bse_parity(gpw_files, mpi,
                                                   in_tmp_dir):
    gpw = gpw_files['si_pw']
    comm = mpi.comm

    # 1. DF parity (MPI vs serial)
    df_mpi = DielectricFunction(
        gpw, ecut=35, nbands=8, nblocks=comm.size,
        frequencies={'type': 'nonlinear', 'domega0': 0.4},
        world=comm, txt=None)
    eps0_mpi, eps_mpi = df_mpi.get_dielectric_function(filename=None)
    if comm.rank == 0:
        df_ser = DielectricFunction(
            gpw, ecut=35, nbands=8, nblocks=1,
            frequencies={'type': 'nonlinear', 'domega0': 0.4},
            world=serial_comm, txt=None)
        eps0_ser, eps_ser = df_ser.get_dielectric_function(filename=None)
        assert np.allclose(eps0_mpi, eps0_ser, rtol=1e-9, atol=1e-9)
        assert np.allclose(eps_mpi, eps_ser, rtol=1e-9, atol=1e-9)

    # 2. ChiKS parity (MPI vs serial)
    gs = ResponseGroundStateAdapter.from_gpw_file(gpw, lazy=True)
    zd = ComplexFrequencyDescriptor.from_array(np.array([0.0 + 0.2j]) / Ha)
    chi_mpi = ChiKSCalculator(
        gs, ResponseContext(txt=None, comm=comm),
        nblocks=comm.size, ecut=35, nbands=8).calculate(
            '00', [0.0, 0.0, 0.0], zd)
    if comm.rank == 0:
        chi_ser = ChiKSCalculator(
            gs, ResponseContext(txt=None, comm=serial_comm),
            nblocks=1, ecut=35, nbands=8).calculate(
                '00', [0.0, 0.0, 0.0], zd)
        ref_arr = chi_ser.array
    else:
        ref_arr = np.empty((1, chi_mpi.qpd.ngmax, chi_mpi.qpd.ngmax),
                           dtype=complex)
    comm.broadcast(ref_arr, 0)
    assert np.allclose(
        chi_mpi.array, ref_arr[:, chi_mpi.blocks1d.myslice, :],
        rtol=1e-9, atol=1e-9)

    # 3. G0W0 full-frequency parity + verify reduced scalapack_redist count
    orig_redist = cgpaw.scalapack_redist
    redist_count = [0]

    def _count_redist(*args, **kwargs):
        redist_count[0] += 1
        return orig_redist(*args, **kwargs)

    cgpaw.scalapack_redist = _count_redist
    try:
        gw_mpi = G0W0(
            gpw, filename='gw_w10_ff_mpi',
            bands=(2, 6), nblocks=comm.size, ecut=30, nbands=8,
            frequencies={'type': 'nonlinear', 'domega0': 0.5},
            world=comm, integrate_gamma='sphere').calculate()
    finally:
        cgpaw.scalapack_redist = orig_redist

    if comm.size > 1:
        # With keep_wGG on final chi0 update, each q-point runs <= 2 redist
        # calls (WgG->wGG for symmetry, then wGG->WgG for W) instead of 4.
        nq_ibz = len(G0W0(
            gpw, filename='gw_w10_ff_meta',
            bands=(2, 6), nblocks=comm.size, ecut=30, nbands=8,
            frequencies={'type': 'nonlinear', 'domega0': 0.5},
            world=comm, integrate_gamma='sphere').wcalc.qd.ibzk_kc)
        assert redist_count[0] <= 2 * nq_ibz

    if comm.rank == 0:
        gw_ser = G0W0(
            gpw, filename='gw_w10_ff_ser',
            bands=(2, 6), nblocks=1, ecut=30, nbands=8,
            frequencies={'type': 'nonlinear', 'domega0': 0.5},
            world=serial_comm, integrate_gamma='sphere').calculate()
        assert np.max(np.abs(gw_mpi['qp'] - gw_ser['qp'])) <= 1e-8

    # 4. G0W0 MPA parity (MPI vs serial)
    mpa_cfg = {'npoles': 4, 'wrange': [0, 100], 'varpi': 1,
               'eta0': 0.1, 'eta_rest': 0.1, 'alpha': 1}
    gw_mpa_mpi = G0W0(
        gpw, filename='gw_w10_mpa_mpi',
        bands=(2, 6), nblocks=comm.size, ecut=30, nbands=8,
        mpa=mpa_cfg, world=comm, integrate_gamma='sphere').calculate()
    if comm.rank == 0:
        gw_mpa_ser = G0W0(
            gpw, filename='gw_w10_mpa_ser',
            bands=(2, 6), nblocks=1, ecut=30, nbands=8,
            mpa=mpa_cfg, world=serial_comm,
            integrate_gamma='sphere').calculate()
        assert np.max(np.abs(gw_mpa_mpi['qp'] - gw_mpa_ser['qp'])) <= 1e-8

    # 5. BSE dense (matrix parity in MPI-4 + spectrum) & Haydock parity
    w_w = np.linspace(0.0, 8.0, 41)
    bse_dense_mpi = BSE(
        gpw, ecut=30, valence_bands=[2, 3], conduction_bands=[4, 5],
        nbands=8, eshift=0.0, mode='BSE', integrate_gamma='sphere',
        comm=comm, txt=None)
    bse_mat_mpi = bse_dense_mpi.calculate(optical=True)
    H_SS_mpi = bse_dense_mpi.collect_A_SS(bse_mat_mpi.H_sS)

    bse_hay_mpi = BSE(
        gpw, ecut=30, valence_bands=[2, 3], conduction_bands=[4, 5],
        nbands=8, eshift=0.0, mode='BSE', integrate_gamma='sphere',
        solver='haydock', haydock_max_iter=80, haydock_tol=1e-12,
        comm=comm, txt=None)
    _, eps_hay_mpi = bse_hay_mpi.get_dielectric_function(
        w_w=w_w, eta=0.3, filename=None)

    if comm.rank == 0:
        bse_dense_ser = BSE(
            gpw, ecut=30, valence_bands=[2, 3], conduction_bands=[4, 5],
            nbands=8, eshift=0.0, mode='BSE', integrate_gamma='sphere',
            comm=serial_comm, txt=None)
        bse_mat_ser = bse_dense_ser.calculate(optical=True)
        assert np.allclose(H_SS_mpi, bse_mat_ser.H_sS, rtol=1e-12, atol=1e-12)
        _, eps_dense_ser = bse_dense_ser.get_dielectric_function(
            w_w=w_w, eta=0.3, filename=None)
        assert np.allclose(eps_hay_mpi, eps_dense_ser, rtol=1e-6, atol=1e-6)

        bse_hay_ser = BSE(
            gpw, ecut=30, valence_bands=[2, 3], conduction_bands=[4, 5],
            nbands=8, eshift=0.0, mode='BSE', integrate_gamma='sphere',
            solver='haydock', haydock_max_iter=80, haydock_tol=1e-12,
            comm=serial_comm, txt=None)
        _, eps_hay_ser = bse_hay_ser.get_dielectric_function(
            w_w=w_w, eta=0.3, filename=None)
        assert np.allclose(eps_hay_mpi, eps_hay_ser, rtol=1e-9, atol=1e-9)

        # Confirm cross-request FFT batching is actually dispatched on complex
        # SingleQPWDescriptor (where qpd.dtype is Python's complex type).
        orig_batch = BSE._compute_density_matrices_batch
        batch_calls = [0]

        def _counting_batch(self, *args, **kwargs):
            batch_calls[0] += 1
            return orig_batch(self, *args, **kwargs)

        BSE._compute_density_matrices_batch = _counting_batch
        try:
            bse_dispatch = BSE(
                gpw, ecut=30, valence_bands=[2, 3], conduction_bands=[4, 5],
                nbands=8, eshift=0.0, mode='BSE', integrate_gamma='sphere',
                comm=serial_comm, txt=None)
            _ = bse_dispatch.calculate(optical=True)
        finally:
            BSE._compute_density_matrices_batch = orig_batch
        assert batch_calls[0] > 0
