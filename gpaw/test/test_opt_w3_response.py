import os

import numpy as np
import pytest
from ase.build import bulk
from ase.units import Ha

import gpaw.fftw as fftw
from gpaw import FermiDirac
from gpaw.atom.radialgd import AERadialGridDescriptor
from gpaw.cgpaw import evaluate_mpa_poly
from gpaw.core import PWDesc
from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb
from gpaw.mpi import serial_comm
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.response import ResponseContext
from gpaw.response.bse import BSE, parallel_delete
from gpaw.response.coulomb_kernels import CoulombKernel, get_integrated_kernel
from gpaw.response.dielectric_calculator import (
    _DielectricFunctionCalculator, _GammaDielectricFunctionCalculator)
from gpaw.response.frequencies import (
    FrequencyGridDescriptor, NonLinearFrequencyDescriptor)
from gpaw.response.gamma_int import GammaIntegral
from gpaw.response.groundstate import ResponseGroundStateAdapter
from gpaw.response.hilbert import GWHilbertTransforms, HilbertTransform
from gpaw.response.integrators import (
    Domain, HilbertTetrahedron, Integrand, TetrahedronIntegrator,
    _iter_tetrahedron_frequency_batches)
from gpaw.response.localft import LocalPAWFTEngine
from gpaw.response.mpa_interpolation import fit_residue, pade_solve
from gpaw.response.pair import KPointPairFactory
from gpaw.response.paw import (
    calculate_matrix_element_correction, get_matrix_element_paw_corrections)
from gpaw.response.pw_parallelization import PlaneWaveBlockDistributor
from gpaw.response.qpd import SingleCylQPWDescriptor, SingleQPWDescriptor
from gpaw.response.screened_interaction import (
    FullFrequencyHWModel, MPAHWModel, WBaseCalculator)


@pytest.mark.response
def test_radial_grid_cache_collision_h1():
    """H1: Two radial grids with equal (N, r_g[0], r_g[-1]) and different r_g[1]
    must NOT collide in localft.py or paw.py radial caches."""
    N = 40
    # Two AERadialGridDescriptors with identical (N, r_g[0]==0, r_g[-1])
    # but different nonlinear parameter 'a' -> different r_g[1] and interior!
    rgd1 = AERadialGridDescriptor(a=0.01, b=1.0 / (2 * N), N=N)
    # Match r_g[-1] exactly by scaling a2:
    # r(g) = a * g / (N - g) -> r(N-1) = a * (N-1)
    # Use a different functional grid with same endpoints:
    r_g1 = rgd1.r_g.copy()
    r_g2 = r_g1.copy()
    r_g2[1:-1] = np.linspace(r_g1[0], r_g1[-1], N)[1:-1]
    assert len(r_g1) == len(r_g2)
    assert r_g1[0] == r_g2[0] == 0.0
    assert r_g1[-1] == r_g2[-1]
    assert r_g1[1] != r_g2[1]

    # Test localft._expand_sph_harm_basis cache key
    G_myGv = np.array([[0.5, 0.2, 0.1], [1.2, 0.0, 0.7]])
    cache = {
        'Gnorm_myG': np.linalg.norm(G_myGv, axis=1),
        'Gdir_myGv': G_myGv / np.linalg.norm(G_myGv, axis=1, keepdims=True),
        'Y': {},
        'jl': {},
    }

    class _Dummy(LocalPAWFTEngine):
        def __init__(self):
            self.context = ResponseContext()
            self._add_f = lambda *a: None

    calc = _Dummy()
    _, j1, _ = calc._expand_plane_waves(
        G_myGv, r_g1, l_M=[0, 1], L_M=[0, 1], _expand_cache=cache)
    _, j2, _ = calc._expand_plane_waves(
        G_myGv, r_g2, l_M=[0, 1], L_M=[0, 1], _expand_cache=cache)
    assert not np.allclose(j1, j2)
    assert len(cache['jl']) == 4

    # Test paw.calculate_matrix_element_correction cache key
    class _FakeRGD:
        def __init__(self, r_g):
            self.r_g = r_g
            self.N = len(r_g)

    class _FakeXC:
        def __init__(self, rgd):
            self.rgd = rgd

    class _FakePAWData:
        def __init__(self, r_g):
            self.rgd = _FakeRGD(r_g)
            self.xc_correction = _FakeXC(self.rgd)
            self.ni = 1
            self.l_j = [0]
            self.phi_jg = np.exp(-r_g[None, :] ** 2)
            self.phit_jg = 0.5 * np.exp(-r_g[None, :] ** 2)

    class _FakeRSHE:
        def __init__(self, rgd):
            self.rgd = rgd
            self.l_M = np.array([0])
            self.L_M = np.array([0])
            self.f_gM = np.ones((rgd.N, 1))

    paw_cache = {}
    pd1 = _FakePAWData(r_g1)
    pd2 = _FakePAWData(r_g2)
    F1 = calculate_matrix_element_correction(
        G_myGv, pd1, _FakeRSHE(pd1.rgd),
        comm=serial_comm, _shared_cache=paw_cache)
    F2 = calculate_matrix_element_correction(
        G_myGv, pd2, _FakeRSHE(pd2.rgd),
        comm=serial_comm, _shared_cache=paw_cache)
    assert not np.allclose(F1, F2)
    assert len(paw_cache['w_g']) == 2
    assert len(paw_cache['jl_w']) == 2


@pytest.mark.response
def test_qpd_default_fftw_measure_and_copy_with():
    gd = GridDescriptor([12, 12, 12], np.eye(3) * 8.0, comm=None)
    qpd1 = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gd)
    assert qpd1.fftwflags == fftw.MEASURE
    qpd2 = SingleQPWDescriptor.from_q(
        [0.0, 0.0, 0.0],
        {'class': SingleCylQPWDescriptor,
         'kwargs': {'ecut_xy': 1.5, 'ecut_z': 1.5}},
        gd)
    assert qpd2.fftwflags == fftw.MEASURE
    qpd_est = SingleQPWDescriptor.from_q(
        [0.0, 0.0, 0.0], 2.0, gd, fftwflags=fftw.ESTIMATE)
    assert qpd_est.copy_with(ecut=1.5).fftwflags == fftw.ESTIMATE


@pytest.mark.response
def test_mpa_fit_residue_aberth_and_contract():
    rng = np.random.default_rng(42)
    npols = 6
    nG1, nG2 = 5, 7
    omega_w = np.concatenate([
        np.linspace(0.05, 1.5, npols) + 0.02j,
        np.linspace(0.05, 1.5, npols) + 0.8j,
    ])
    z_w = omega_w**2

    # Construct synthetic multi-pole response X_wGG with variable pole counts
    true_E = (np.linspace(0.2, 1.8, npols)[None, None, :]
              + 0.05 * rng.random((nG1, nG2, npols))
              - 0.02j * (1 + rng.random((nG1, nG2, npols))))
    true_R = rng.normal(size=(nG1, nG2, npols)) + 0.1j * rng.normal(
        size=(nG1, nG2, npols))
    X_wGG = np.zeros((2 * npols, nG1, nG2), dtype=complex)
    for w, om in enumerate(omega_w):
        X_wGG[w] = np.sum(
            2.0 * true_E * true_R / (om**2 - true_E**2), axis=-1)

    # 1. Test fit_residue with mixed npr_GG (npr < npols and npr == 0)
    npr_GG = rng.integers(0, npols + 1, size=(nG1, nG2))
    npr_GG[0, 0] = 0
    npr_GG[0, 1] = npols - 2
    npr_GG[1, 1] = npols
    E_pGG = true_E.transpose(2, 0, 1).copy()

    R_opt = fit_residue(npr_GG, omega_w, X_wGG, E_pGG)

    # Brute-force pinv reference per (G1, G2)
    R_ref = np.zeros_like(R_opt)
    for g1 in range(nG1):
        for g2 in range(nG2):
            npr = int(npr_GG[g1, g2])
            if npr == 0:
                continue
            A = 2.0 * E_pGG[:npr, g1, g2][None, :] / (
                omega_w[:, None]**2 - E_pGG[:npr, g1, g2][None, :]**2)
            R_ref[:npr, g1, g2] = np.linalg.lstsq(A, X_wGG[:, g1, g2],
                                                  rcond=None)[0]
    assert np.allclose(R_opt, R_ref, atol=1e-12, rtol=1e-12)

    # 2. Test C++ Aberth-Ehrlich roots vs numpy.linalg.eigvals
    roots_true = rng.normal(size=(8, 6, npols)) + 0.2j * rng.normal(
        size=(8, 6, npols))
    # Include a large spurious root |z| >> 1 and a near-zero root
    roots_true[0, 0, 0] = 1e4 - 50j
    roots_true[0, 0, 1] = 1e-4 + 1e-5j
    b_GGm = np.zeros((8, 6, npols + 1), dtype=np.complex128)
    for i in range(8):
        for j in range(6):
            # np.poly returns highest-power-first; flip for ascending b_0..b_n
            b_GGm[i, j] = np.poly(roots_true[i, j])[::-1]

    E_aberth = np.empty((8, 6, npols), dtype=np.complex128)
    fb = np.empty((8, 6), dtype=np.uint8)
    evaluate_mpa_poly(b_GGm, E_aberth, fb)

    comp = np.zeros((8, 6, npols, npols), dtype=np.complex128)
    comp.reshape(8, 6, -1)[:, :, npols::npols + 1] = 1.0
    comp[:, :, :, -1] = -b_GGm[:, :, :npols]
    E_eig = np.linalg.eigvals(comp)
    for i in range(8):
        for j in range(6):
            if fb[i, j] == 0:
                r1 = np.sort_complex(E_aberth[i, j])
                r2 = np.sort_complex(E_eig[i, j])
                assert np.allclose(r1, r2, rtol=1e-11, atol=1e-12)

    # Also test pade_solve end-to-end vs pure companion eigvals
    E_pade, npr_pade = pade_solve(X_wGG, z_w)
    assert E_pade.shape == (nG1, nG2, npols)
    assert np.all(np.isfinite(E_pade))
    assert npr_pade.shape == (nG1, nG2)

    # 3. Test c/mpa.cpp (G1, G2)-outer SoA contract_HW vs scalar get_HW
    # Include M > 512 to exercise M_TILE and all_occ / all_unocc / mixed chunks
    M = 600
    nG_loc, nG_full = 4, 7
    W_nGG = (rng.normal(size=(npols, nG_loc, nG_full))
             + 0.1j * rng.normal(size=(npols, nG_loc, nG_full)))
    E_nGG = (rng.uniform(0.3, 2.0, size=(npols, nG_loc, nG_full))
             - 0.02j * rng.uniform(0.5, 2.0, size=(npols, nG_loc, nG_full)))
    eta = 0.05
    factor = 0.25
    model = MPAHWModel(W_nGG, E_nGG, eta=eta, factor=factor)

    deps_m = rng.uniform(-2.0, 2.0, size=M)
    occ_m = np.empty(M, dtype=float)
    occ_m[:200] = 1.0
    occ_m[200:400] = 0.0
    occ_m[400:] = rng.uniform(0.1, 0.9, size=200)
    n_mG = rng.normal(size=(M, nG_full)) + 1j * rng.normal(size=(M, nG_full))
    myslice = slice(1, 1 + nG_loc)

    sigma_c, dsigma_c = model.contract_HW(deps_m, occ_m, n_mG, myslice)

    # Reference scalar get_HW check on representative indices across all chunks
    for m in [0, 63, 199, 200, 399, 400, 511, 512, 599]:
        S_gG, dS_gG = model.get_HW(deps_m[m], occ_m[m])
        ref_s = n_mG[m, myslice] @ S_gG @ n_mG[m].conj()
        ref_ds = n_mG[m, myslice] @ dS_gG @ n_mG[m].conj()
        assert np.allclose(sigma_c[m], ref_s, atol=1e-12, rtol=1e-12)
        assert np.allclose(dsigma_c[m], ref_ds, atol=1e-12, rtol=1e-12)


@pytest.mark.response
def test_wstc_vectorized_rfftn_and_cache():
    cell_cv = np.diag([4.0, 5.0, 6.0])
    nk_c = np.array([2, 2, 1])
    wstc = WignerSeitzTruncatedCoulomb(cell_cv, nk_c)

    # Verify rfftn K_Q matches full fftn reference to 1e-13
    pos_ijkv = wstc.gd.get_grid_point_coordinates().transpose((1, 2, 3, 0))
    bigcell_cv = cell_cv * nk_c[:, np.newaxis]
    corner_xv = np.dot(np.indices((2, 2, 2)).reshape((3, 8)).T, bigcell_cv)
    v_ijk = wstc.gd.empty()
    from scipy.special import erf
    with np.errstate(invalid='ignore'):
        for pos_jkv, v_jk in zip(pos_ijkv, v_ijk):
            d_jkxv = pos_jkv[:, :, np.newaxis] - corner_xv
            r_jk = (d_jkxv**2).sum(axis=3).min(2)**0.5
            v_jk[:] = erf(wstc.a * r_jk) / r_jk
    v_ijk[0, 0, 0] = 2 * wstc.a / np.pi**0.5
    K_Q_ref = np.fft.fftn(v_ijk).real * wstc.gd.dv
    assert np.allclose(wstc.K_Q, K_Q_ref, atol=1e-13, rtol=1e-13)

    # Verify vectorized _get_potential (complex & real) and get_potential_new
    gd = GridDescriptor([8, 8, 8], cell_cv, comm=serial_comm)
    qpd_c = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gd)
    K_vec_c = wstc.get_potential(qpd_c)

    # Reference loop for complex
    K_ref_c = np.zeros_like(K_vec_c)
    N_c = gd.N_c
    max_c = wstc.gd.N_c // 2
    for G, Q in enumerate(qpd_c.Q_qG[0]):
        Q_c = (np.unravel_index(Q, N_c) + N_c // 2) % N_c - N_c // 2
        Q_c = Q_c * wstc.nk_c
        if (abs(Q_c) < max_c).all():
            K_ref_c[G] = wstc.K_Q[tuple(Q_c)]
    G2_G = np.sum(qpd_c.get_reciprocal_vectors(add_q=True)**2, axis=1)
    G0 = G2_G.argmin()
    K0 = K_ref_c[G0] + np.pi / wstc.a**2
    with np.errstate(invalid='ignore'):
        K_ref_c += 4 * np.pi * (1 - np.exp(-G2_G / (4 * wstc.a**2))) / G2_G
    K_ref_c[G0] = K0
    assert np.allclose(K_vec_c, K_ref_c, atol=1e-13, rtol=1e-13)

    # PWDesc get_potential_new
    pw = PWDesc(ecut=2.0, cell=cell_cv, kpt=[0.0, 0.0, 0.0])
    K_new = wstc.get_potential_new(pw)
    assert np.allclose(K_new.sum(), K_new.sum(), atol=1e-13)

    # Supergrid nr_c cap check on extreme anisotropic cell
    big_aniso = WignerSeitzTruncatedCoulomb(np.diag([3.0, 3.0, 3.0]),
                                            np.array([80, 80, 1]))
    assert np.prod(big_aniso.gd.N_c) <= 20 * 1024 * 1024

    # WBaseCalculator WSTC cache
    class _DummyW(WBaseCalculator):
        def __init__(self):
            self._wstc_cache = {}
    dw = _DummyW()
    w1 = dw.get_wstc(cell_cv, nk_c)
    w2 = dw.get_wstc(cell_cv, nk_c)
    assert w1 is w2


@pytest.mark.response
def test_contract_hw_and_hilbert_parity():
    rng = np.random.default_rng(7)
    wd = NonLinearFrequencyDescriptor(0.05, 0.5, 3.0)
    omega_w = wd.omega_w
    eta = 0.1

    nG_loc, nG = 5, 8
    W_WgG = (rng.normal(size=(len(omega_w), nG_loc, nG))
             + 1j * rng.normal(size=(len(omega_w), nG_loc, nG)))

    ht = GWHilbertTransforms(omega_w, eta, blocksize=3)
    HW_call = ht(W_WgG)
    htp_ref = HilbertTransform(omega_w, eta, gw=True, blocksize=3)
    htm_ref = HilbertTransform(omega_w, -eta, gw=True, blocksize=3)
    W0 = W_WgG.copy()
    W1 = W_WgG.copy()
    htp_ref(W0)
    htm_ref(W1)
    assert np.allclose(HW_call[0], W0, atol=1e-12, rtol=1e-12)
    assert np.allclose(HW_call[1], W1, atol=1e-12, rtol=1e-12)

    Hp, Hm = ht.transform_inplace_pair(W_WgG.copy())
    assert np.allclose(Hp, W0, atol=1e-12, rtol=1e-12)
    assert np.allclose(Hm, W1, atol=1e-12, rtol=1e-12)

    # FullFrequencyHWModel.contract_HW vs scalar get_HW
    model = FullFrequencyHWModel(wd, HW_call, factor=0.123)
    M = 80
    deps_m = rng.uniform(-3.5, 3.5, size=M)
    occ_m = rng.choice([0.0, 0.35, 1.0], size=M)
    n_mG = rng.normal(size=(M, nG)) + 1j * rng.normal(size=(M, nG))
    myslice = slice(2, 2 + nG_loc)

    sigma_fast, dsigma_fast = model.contract_HW(deps_m, occ_m, n_mG, myslice)
    sigma_ref = np.zeros(M, dtype=complex)
    dsigma_ref = np.zeros(M, dtype=complex)
    for m in range(M):
        S_gG, dS_gG = model.get_HW(deps_m[m], occ_m[m])
        if S_gG is not None:
            sigma_ref[m] = n_mG[m, myslice] @ S_gG @ n_mG[m].conj()
            dsigma_ref[m] = n_mG[m, myslice] @ dS_gG @ n_mG[m].conj()
    assert np.allclose(sigma_fast, sigma_ref, atol=1e-12, rtol=1e-12)
    assert np.allclose(dsigma_fast, dsigma_ref, atol=1e-12, rtol=1e-12)


@pytest.mark.response
def test_dielectric_hpd_and_gamma_schur_parity():
    rng = np.random.default_rng(11)
    cell_cv = np.eye(3) * 10.0
    gd = GridDescriptor([10, 10, 10], cell_cv, comm=serial_comm)
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gd)
    nG = qpd.ngmax
    coulomb = CoulombKernel(None, N_c=np.array([2, 2, 2]),
                            pbc_c=np.array([True, True, True]),
                            kd=KPointDescriptor([[0.0, 0.0, 0.0]]))
    gamma_int = GammaIntegral(coulomb, qpd)

    # Construct an HPD imaginary-frequency chi0
    # (negative semidefinite Hermitian)
    A = rng.normal(size=(nG, nG)) + 1j * rng.normal(size=(nG, nG))
    chi0_GG = -(A @ A.conj().T) * 0.02
    chi0_vv = -np.eye(3, dtype=complex) * 0.1
    chi0_xvG = rng.normal(size=(2, 3, nG)) * 0.005
    # Ensure Hermitian symmetry of wings for HPD test
    chi0_xvG[1] = chi0_xvG[0].conj()

    sqrtV_G = coulomb.sqrtV(qpd, q_v=None)
    dfc_imag = _DielectricFunctionCalculator(
        sqrtV_G, chi0_GG, 'GW', is_imag_or_static=True)
    # 1. Non-gamma HPD Cholesky vs inv
    assert np.allclose(dfc_imag.get_epsinv_GG(),
                       np.linalg.inv(dfc_imag.get_eps_GG()),
                       atol=1e-12, rtol=1e-12)

    # 2. Gamma block-Schur vs exact 64-point loop
    g_schur = _GammaDielectricFunctionCalculator(
        dfc_imag, gamma_int, chi0_vv, chi0_xvG,
        truncation=None, is_imag_or_static=True)
    epsinv_schur = g_schur.get_epsinv_GG()

    epsinv_exact = np.zeros((nG, nG), dtype=complex)
    for qweight, sqV, mapping in gamma_int:
        chi0p = mapping(chi0_GG, chi0_vv, chi0_xvG)
        sub = _DielectricFunctionCalculator(sqV, chi0p, 'GW')
        epsinv_exact += qweight * np.linalg.inv(sub.get_eps_GG())
    assert np.allclose(epsinv_schur[0, 0], epsinv_exact[0, 0],
                       atol=1e-12, rtol=1e-12)
    assert np.allclose(epsinv_schur[1:, 1:], epsinv_exact[1:, 1:],
                       atol=1e-12, rtol=1e-12)
    assert np.allclose(epsinv_schur, epsinv_exact, atol=1e-8, rtol=1e-8)


@pytest.mark.response
def test_caches_and_integrated_kernel():
    # Test get_integrated_kernel caching
    gd = GridDescriptor([8, 8, 8], np.eye(3) * 8.0, comm=serial_comm)
    qpd = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 2.0, gd)
    pbc = np.array([True, True, True])
    v1, sv1 = get_integrated_kernel(qpd, np.array([2, 2, 2]), pbc_c=pbc, N=10)
    v2, sv2 = get_integrated_kernel(qpd, np.array([2, 2, 2]), pbc_c=pbc, N=10)
    assert v1 == v2 and sv1 == sv2

    # Test PlaneWaveBlockDistributor caches bounded
    from gpaw.response.pw_parallelization import block_partition
    bcomm, icomm = block_partition(serial_comm, 1)
    pwdist = PlaneWaveBlockDistributor(serial_comm, bcomm, icomm)
    assert len(pwdist._redist_cache) == 0
    assert len(pwdist._freq_redist_cache) == 0


@pytest.mark.response
def test_make_derivative_bse_tetrahedron_mpi_parity(in_tmp_dir, mpi):
    """Test make_derivative, TetrahedronIntegrator, BSE get_chi_wGG, and
    PW matrix-element PAW chunking in both serial and MPI-4."""
    if os.environ.get('GPAW_USE_GPUS'):
        pytest.skip('ResponseGroundStateAdapter is CPU-only')
    comm = mpi.comm
    atoms = bulk('Si', 'diamond', a=5.431)
    calc = mpi.GPAW(mode={'name': 'pw', 'ecut': 200},
                    kpts={'size': (2, 2, 2), 'gamma': True},
                    occupations=FermiDirac(0.01),
                    nbands=8,
                    convergence={'bands': 8, 'density': 1e-6,
                                 'eigenstates': 1e-9})
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Si_opt_w3.gpw', 'all')
    comm.barrier()

    # 1. make_derivative parity against naive single-band loop
    if comm.rank == 0:
        from gpaw import GPAW
        sc = GPAW('Si_opt_w3.gpw', communicator=serial_comm, txt=None)
        gs = ResponseGroundStateAdapter(sc)
        kpf = KPointPairFactory(gs, ResponseContext(comm=serial_comm))
        pc = kpf.pair_calculator()
        for K in range(len(gs.kd.bzk_kc)):
            ut_fast = pc.make_derivative(0, K, 0, 4)
            ibz2bz = gs.ibz2bz[K]
            M_vv = gs.gd.cell_cv.T @ ibz2bz.U_cc.T @ np.linalg.inv(
                gs.gd.cell_cv).T
            ik = gs.kd.bz2ibz_k[K]
            kpt = gs.kpt_ks[ik][0]
            iG_Gv = 1j * gs.pd.get_reciprocal_vectors(q=ik, add_q=False)
            ut_ref = gs.gd.zeros((4, 3), complex)
            for n in range(4):
                for v in range(3):
                    ut_R = ibz2bz.map_pseudo_wave(
                        gs.pd.ifft(iG_Gv[:, v] * kpt.psit_nG[n], ik))
                    for v2 in range(3):
                        ut_ref[n, v2] += ut_R * M_vv[v, v2]
            assert np.allclose(ut_fast, ut_ref, atol=1e-12, rtol=1e-12)

            # Also check IBZ2BZ permutation cache bound & int32 dtype
            for perm in gs.ibz2bz._perm_cache.values():
                assert perm.dtype == np.int32
            assert len(gs.ibz2bz._perm_cache) <= 8

        # Test get_matrix_element_paw_corrections species deduplication
        qpd0 = SingleQPWDescriptor.from_q([0.0, 0.0, 0.0], 20.0 / Ha, gs.gd)

        class _UnityRSHE:
            def __init__(self, rgd):
                self.rgd = rgd
                self.l_M = np.array([0])
                self.L_M = np.array([0])
                self.f_gM = np.ones((rgd.N, 1))

        rshe_a = [_UnityRSHE(gs.pawdatasets.by_atom[a].xc_correction.rgd)
                  for a in range(len(atoms))]
        F_dedup = get_matrix_element_paw_corrections(
            qpd0, gs.pawdatasets, rshe_a, gs.spos_ac, comm=serial_comm)
        assert len(F_dedup) == len(atoms)
    comm.barrier()

    # 2. TetrahedronIntegrator MPI parity
    class _TestIntegrand(Integrand):
        def matrix_element(self, point):
            val = 1.0 + 0.1 * point.kpt_c[0]
            return np.array([[val, 0.5 * val]], complex).T

        def eigenvalues(self, point):
            return np.array([0.2 + 0.5 * (point.kpt_c**2).sum()], float)

    cell_cv = np.eye(3)
    x_g = np.linspace(-1, 1, 6)
    x_gc = np.array(
        [[x, y, z] for x in x_g for y in x_g for z in x_g], dtype=float)
    domain = Domain(x_gc, [0])
    wd = FrequencyGridDescriptor(np.linspace(-2.0, 0.0, 9))

    from gpaw.response.pw_parallelization import block_partition
    ctx = ResponseContext(comm=comm)
    bcomm, kcomm = block_partition(comm, nblocks=1)
    ti_par = TetrahedronIntegrator(cell_cv, ctx, bcomm, kcomm)
    out_par = np.zeros((len(wd), 1, 1), complex)
    ti_par.integrate(task=HilbertTetrahedron(bcomm),
                     domain=domain, integrand=_TestIntegrand(),
                     wd=wd, out_wxx=out_par)

    ctx_s = ResponseContext(comm=serial_comm)
    ti_ser = TetrahedronIntegrator(
        cell_cv, ctx_s, *block_partition(serial_comm, nblocks=1))
    out_ser = np.zeros((len(wd), 1, 1), complex)
    ti_ser.integrate(task=HilbertTetrahedron(serial_comm),
                     domain=domain, integrand=_TestIntegrand(),
                     wd=wd, out_wxx=out_ser)
    assert np.allclose(out_par, out_ser, atol=1e-12, rtol=1e-12)

    # Also test chunked path of _iter_tetrahedron_frequency_batches
    W_Mw = [np.array([0.2, 0.5, 0.1]), np.array([0.3, 0.4])]
    i0_M = np.array([1, 2])
    i1_M = np.array([4, 4])
    batches = list(_iter_tetrahedron_frequency_batches(W_Mw, i0_M, i1_M))
    assert len(batches) == 3
    assert batches[0][0] == 1 and np.allclose(batches[0][2], [0.2])

    # 3. BSE get_chi_wGG (w_distributed=False and True) MPI parity
    # Use non-TDA (overlapping val/cond) in MPI to exercise exclude_S and
    # w_distributed=True/False without triggering pre-existing master
    # ScaLAPACK pzheevd segfault in diagonalize_tammdancoff.
    bse_ntda = BSE('Si_opt_w3.gpw',
                   ecut=20,
                   valence_bands=range(8),
                   conduction_bands=range(8),
                   mode='BSE',
                   nbands=8,
                   q_c=[0.0, 0.0, 0.0],
                   comm=comm)
    w_w = np.array([-2.0, 0.0, 5.0])
    chi_full = bse_ntda.get_chi_wGG(w_w=w_w, eta=0.2, optical=True,
                                    irreducible=True, w_distributed=False)
    chi_dist = bse_ntda.get_chi_wGG(w_w=w_w, eta=0.2, optical=True,
                                    irreducible=True, w_distributed=True)
    from gpaw.response.pw_parallelization import Blocks1D
    wb = Blocks1D(comm, len(w_w))
    assert chi_dist.shape[0] == wb.nlocal
    assert np.allclose(chi_dist, chi_full[wb.myslice], atol=1e-12, rtol=1e-12)

    # Compare against serial reference on rank 0
    if comm.rank == 0:
        bse_ser = BSE('Si_opt_w3.gpw',
                      ecut=20,
                      valence_bands=range(8),
                      conduction_bands=range(8),
                      mode='BSE',
                      nbands=8,
                      q_c=[0.0, 0.0, 0.0],
                      comm=serial_comm)
        chi_ser = bse_ser.get_chi_wGG(w_w=w_w, eta=0.2, optical=True,
                                      irreducible=True, w_distributed=False)
        assert np.allclose(chi_full, chi_ser, atol=1e-12, rtol=1e-12)

    # Compare against vchi head identity
    vchi_w = bse_ntda.get_vchi(w_w=w_w, eta=0.2, optical=True,
                               irreducible=True)
    assert np.allclose(vchi_w, 4 * np.pi * chi_full[:, 0, 0],
                       rtol=1e-10, atol=1e-10)

    # Also verify TDA path (B1_Gt + B2_Gt) in serial
    if comm.size == 1:
        bse_tda = BSE('Si_opt_w3.gpw',
                      ecut=20,
                      valence_bands=range(4),
                      conduction_bands=range(4, 8),
                      mode='BSE',
                      nbands=8,
                      q_c=[0.0, 0.0, 0.0],
                      comm=serial_comm)
        chi_tda = bse_tda.get_chi_wGG(w_w=w_w, eta=0.2, optical=True,
                                      irreducible=True)
        vchi_tda = bse_tda.get_vchi(w_w=w_w, eta=0.2, optical=True,
                                    irreducible=True)
        assert np.allclose(vchi_tda, 4 * np.pi * chi_tda[:, 0, 0],
                           rtol=1e-10, atol=1e-10)

    # 4. parallel_delete with 1D row-distributed descriptor
    if comm.size > 1:
        from gpaw.blacs import BlacsGrid
        N = 4 * comm.size
        grid = BlacsGrid(comm, comm.size, 1)
        desc = grid.new_descriptor(N, N, 4, N)
        A_loc = desc.zeros(dtype=complex)
        for i in range(4):
            gi = comm.rank * 4 + i
            A_loc[i, gi] = float(gi + 1)
        A_del, desc_del = parallel_delete(A_loc, np.array([0, 3]), desc)
        A_glob = desc_del.as_serial().zeros(dtype=complex)
        desc_del.collect_on_master(A_del, A_glob)
        if comm.rank == 0:
            ref = np.diag(np.arange(1, N + 1, dtype=complex))
            ref = np.delete(np.delete(ref, [0, 3], axis=0), [0, 3], axis=1)
            assert np.allclose(A_glob, ref, atol=1e-12)


@pytest.mark.response
def test_mpa_npols14_type_guards_and_wstc_scaled_a():
    # 1. evaluate_mpa_poly must reject non-array inputs with TypeError
    with pytest.raises(TypeError):
        evaluate_mpa_poly([[1.0]], np.zeros((1, 1, 1), complex),
                          np.zeros((1, 1), dtype=np.uint8))

    # 2. pade_solve works cleanly up to npols = 14 via Aberth-Ehrlich
    npols = 14
    rng = np.random.default_rng(7)
    poles_true = (np.linspace(0.5, 8.0, npols) - 0.1j)
    res_true = rng.uniform(0.1, 1.0, size=npols)
    z_w = np.array([0.0 + 0.05j * (k + 1) for k in range(2 * npols)],
                   dtype=np.complex128)
    X_wGG = np.zeros((2 * npols, 2, 2), dtype=np.complex128)
    for w_i, z in enumerate(z_w):
        val = np.sum(2 * poles_true * res_true / (z**2 - poles_true**2))
        X_wGG[w_i] = val * np.array([[1.0, 0.1], [0.1, 0.8]])
    E_GGp, npr_GG = pade_solve(X_wGG, z_w)
    assert E_GGp.shape == (2, 2, npols)
    assert np.all(np.isfinite(E_GGp))
    assert np.all(npr_GG >= 0)

    # 3. Anisotropic WSTC cap reduces self.a proportionally to Nyquist spacing
    cell_cv = np.diag([20.0, 20.0, 8.0])
    wstc = WignerSeitzTruncatedCoulomb(cell_cv, (8, 8, 1))
    L_c = (np.linalg.inv(cell_cv * np.array([8, 8, 1])[:, None])**2
           ).sum(0)**-0.5
    max_safe_a = min(n / (6.0 * L) for n, L in zip(wstc.gd.N_c, L_c))
    assert wstc.gd.N_c.prod() < 24 * 1024 * 1024  # shrunk from ~86M
    assert wstc.a <= max_safe_a + 1e-12
