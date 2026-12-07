from types import SimpleNamespace

import numpy as np
import pytest

import gpaw.fftw as fftw
import gpaw.gpu as gpaw_gpu
import gpaw.gpu.cpupy as cpupy
import gpaw.gpu.cpupyx as cpupyx
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.fd_operators import Gradient, Laplace
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake
from gpaw.mixer.base import BaseMixer
from gpaw.mixer.metric import FFTMetric
from gpaw.mixer.msr1 import MSR1Mixer
from gpaw.mixer.pulay import PulayMixer
from gpaw.mpi import serial_comm
from gpaw.new.c import GPU_ENABLED
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.new.pw.hamiltonian import PWHamiltonian, SpinorPWHamiltonian
from gpaw.new.xc import Functional, create_functional, gradient_and_sigma
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.preconditioner import Preconditioner
from gpaw.setup import Setups, create_setup
from gpaw.utilities import pack_density
from gpaw.xc import XC
from gpaw.xc.gga import add_gradient_correction, get_gradient_ops


class _MockSetups(list):
    @property
    def id_a(self):
        return [setup.fingerprint for setup in self]


_CAN_RUN_GPU_XP = (not GPU_ENABLED) or (not cupy_is_fake)


@pytest.mark.gpu
@pytest.mark.parametrize('cell', [
    [5.0, 5.2, 5.4],
    [[5.0, 0.0, 0.0], [2.5, 4.33, 0.0], [0.5, 0.7, 5.1]],
])
@pytest.mark.parametrize('nspins', [1, 2])
def test_gpu_cpupy_gga_gradients_ortho_and_nonortho(cell, nspins):
    grid_cpu = UGDesc(cell=cell, size=[10, 12, 12], comm=serial_comm)
    grid_gpu = grid_cpu

    rng = np.random.default_rng(101 + nspins)
    nt_cpu = grid_cpu.empty(nspins, xp=np)
    nt_cpu.data[:] = 0.2 + 0.05 * rng.uniform(size=nt_cpu.data.shape)
    nt_gpu = grid_gpu.empty(nspins, xp=cp)
    nt_gpu.data[:] = cp.asarray(nt_cpu.data)

    grad_cpu = [Gradient(grid_cpu._gd, v, n=2, xp=np) for v in range(3)]
    grad_gpu = [Gradient(grid_gpu._gd, v, n=2, xp=cp) for v in range(3)]

    gradn_cpu, sigma_cpu = gradient_and_sigma(grad_cpu, nt_cpu)
    gradn_gpu, sigma_gpu = gradient_and_sigma(grad_gpu, nt_gpu)

    assert isinstance(gradn_gpu.data, cp.ndarray)
    assert isinstance(sigma_gpu.data, cp.ndarray)
    assert np.allclose(as_np(gradn_gpu.data), gradn_cpu.data, atol=1e-13)
    assert np.allclose(as_np(sigma_gpu.data), sigma_cpu.data, atol=1e-13)

    dedsigma_cpu = rng.normal(size=sigma_cpu.data.shape)
    dedsigma_gpu = cp.asarray(dedsigma_cpu)
    v_cpu = np.zeros_like(nt_cpu.data)
    v_gpu = cp.zeros_like(nt_gpu.data)

    ops_cpu = get_gradient_ops(grid_cpu._gd, 2, np)
    ops_gpu = get_gradient_ops(grid_gpu._gd, 2, cp)
    assert ops_gpu[0].__self__.xp is cp

    add_gradient_correction(
        ops_cpu, gradn_cpu.data, sigma_cpu.data.copy(), dedsigma_cpu, v_cpu)
    add_gradient_correction(
        ops_gpu, gradn_gpu.data, sigma_gpu.data.copy(), dedsigma_gpu, v_gpu)
    assert np.allclose(as_np(v_gpu), v_cpu, atol=1e-12)

    xc_cpu = create_functional('PBE', grid_cpu, xp=np)
    xc_gpu = create_functional('PBE', grid_gpu, xp=cp)
    e_cpu, vxc_cpu, _ = xc_cpu.calculate(nt_cpu)
    e_gpu, vxc_gpu, _ = xc_gpu.calculate(nt_gpu)
    # GPU PBE uses PurePythonGGAKernel while CPU uses LibXC (~1e-8 diff)
    assert e_gpu == pytest.approx(e_cpu, rel=1e-6, abs=1e-6)
    assert np.allclose(as_np(vxc_gpu.data), vxc_cpu.data, rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize('ncomponents', [1, 2, 4])
@pytest.mark.parametrize('mixer_cls', [BaseMixer, PulayMixer, MSR1Mixer])
def test_gpu_cpupy_mixer_on_device_ghat(ncomponents, mixer_cls):
    grid = UGDesc(cell=[5.0, 5.0, 5.0], size=[10, 10, 10], comm=serial_comm)
    setups = Setups([1], 'paw', {}, XC('LDA'))
    relpos_ac = np.array([[0.5, 0.5, 0.5]])
    atomdist = AtomDistribution([0], serial_comm)

    def make_mixer(xp):
        metric = FFTMetric(weight=0.2, sigma=0.5, ncomponents=ncomponents,
                           grid=grid, xp=xp)
        if mixer_cls is BaseMixer:
            return BaseMixer(metric, grid, atomdist, setups, relpos_ac,
                             ncomponents, serial_comm, xp=xp)
        if mixer_cls is PulayMixer:
            return PulayMixer(3, 0.25, metric, grid, atomdist, setups,
                              relpos_ac, ncomponents, serial_comm, xp=xp)
        return MSR1Mixer(3, 0.25, 1e-6, 1.0, 0.5, 1.0, 2.0, 10.0,
                         metric, grid, atomdist, setups, relpos_ac,
                         ncomponents, serial_comm, xp=xp)

    m_cpu = make_mixer(np)
    m_gpu = make_mixer(cp)
    assert m_gpu.ghat_aLr.xp is cp

    rng = np.random.default_rng(7 + ncomponents)
    delta_aiiL = [setups[0].Delta_iiL]
    delta0_a = np.array([setups[0].Delta0])
    dtype = complex if ncomponents == 4 else float

    def make_density(xp, step_scale):
        nt_sR = grid.empty(ncomponents, xp=xp)
        nt_arr = 0.05 + step_scale * rng.uniform(0.0, 0.02, nt_sR.data.shape)
        nt_sR.data[:] = xp.asarray(nt_arr)
        D_asii = AtomArraysLayout(
            [(setups[0].ni, setups[0].ni)],
            atomdist=atomdist, dtype=dtype, xp=xp).empty(ncomponents)
        D_arr = step_scale * rng.uniform(-0.1, 0.1, D_asii.data.shape)
        if dtype is complex:
            D_arr = D_arr + 0j
        D_asii.data[:] = xp.asarray(D_arr)
        return SimpleNamespace(
            nt_sR=nt_sR,
            D_asii=D_asii,
            delta_aiiL=[xp.asarray(d) for d in delta_aiiL],
            delta0_a=delta0_a)

    for step_idx in range(3):
        d_cpu = make_density(np, 1.0 + 0.1 * step_idx)
        d_gpu = make_density(cp, 1.0 + 0.1 * step_idx)
        # Ensure exact same random numbers for both cpu and gpu:
        d_gpu.nt_sR.data[:] = cp.asarray(d_cpu.nt_sR.data)
        d_gpu.D_asii.data[:] = cp.asarray(d_cpu.D_asii.data)

        slosh_cpu = m_cpu.mix(d_cpu)
        slosh_gpu = m_gpu.mix(d_gpu)
        if np.isfinite(slosh_cpu):
            assert slosh_gpu == pytest.approx(slosh_cpu, rel=1e-12, abs=1e-12)
        else:
            assert not np.isfinite(slosh_gpu)
        assert np.allclose(
            as_np(d_gpu.nt_sR.data), d_cpu.nt_sR.data, atol=1e-12)
        assert np.allclose(
            as_np(d_gpu.D_asii.data), d_cpu.D_asii.data, atol=1e-12)

    # Also check move() keeps ghat_aLr on xp
    new_pos = np.array([[0.25, 0.25, 0.25]])
    m_gpu.move(new_pos, atomdist)
    assert m_gpu.ghat_aLr.xp is cp


@pytest.mark.gpu
def test_cupy_fft_plan_caching_and_flags():
    fftw.clear_plan_cache()
    assert len(fftw._plan_cache) == 0
    assert fftw._plan_cache_bytes == 0

    try:
        p1 = fftw.create_plans((8, 8, 8), float, xp=cp, blocksize=2)
        p2 = fftw.create_plans((8, 8, 8), float, xp=cp, blocksize=2)
        assert p1 is p2
        assert len(fftw._plan_cache) == 1
        assert fftw._plan_cache_bytes == p1.tmp_Q.nbytes

        # Test bounded eviction
        for k in range(fftw._MAX_PLAN_CACHE + 4):
            fftw.create_plans(
                (6, 6, 6 + 2 * k), float, xp=cp, blocksize=1)
        assert len(fftw._plan_cache) <= fftw._MAX_PLAN_CACHE
        assert fftw._plan_cache_bytes <= fftw._MAX_TOTAL_PLAN_BYTES

        # Test real ifft_sphere parity on cp vs np (Gamma conjugation)
        pw = PWDesc(ecut=20.0, cell=[4.0, 4.0, 4.0], dtype=float,
                    comm=serial_comm)
        grid = pw.minimal_uniform_grid()
        rng = np.random.default_rng(11)
        coef_cpu = rng.normal(size=(2, pw.shape[0])) + 1j * rng.normal(
            size=(2, pw.shape[0]))
        # Real-space Gamma wavefunctions must have real G=0
        coef_cpu[:, 0] = coef_cpu[:, 0].real
        coef_gpu = cp.asarray(coef_cpu)

        out_cpu = grid.empty(2, xp=np)
        out_gpu = grid.empty(2, xp=cp)
        plan_cpu = grid.fft_plans(xp=np, blocksize=2)
        plan_gpu = grid.fft_plans(xp=cp, blocksize=2)
        plan_cpu.ifft_sphere(coef_cpu, pw, out_cpu)
        plan_gpu.ifft_sphere(coef_gpu, pw, out_gpu)
        assert np.allclose(as_np(out_gpu.data), out_cpu.data, atol=1e-11)
    finally:
        fftw.clear_plan_cache()


def test_fftw_measure_flag_preserved(monkeypatch):
    fftw.clear_plan_cache()
    try:
        # Large supercell blocksize=2 must NOT downgrade MEASURE->ESTIMATE
        if fftw.have_fftw():
            seen_flags = []

            class FakeFFTWPlans(fftw.FFTWPlans):
                def __init__(self, size_c, dtype, flags=fftw.MEASURE,
                             blocksize=None):
                    seen_flags.append((tuple(size_c), flags, blocksize))
                    self.size_c = size_c
                    self.blocksize = blocksize
                    self.tmp_Q = np.empty((1,), dtype=complex)
                    self.tmp_R = self.tmp_Q
                    self._flags = flags

                def __del__(self):
                    pass

            monkeypatch.setattr(fftw.FFTWPlans, '_overwrite_flags', None)
            monkeypatch.setattr(fftw, 'FFTWPlans', FakeFFTWPlans)
            fftw.create_plans((130, 130, 130), complex, flags=fftw.MEASURE,
                              xp=np, blocksize=2)
            assert seen_flags[-1] == ((130, 130, 130), fftw.MEASURE, 2)
    finally:
        fftw.clear_plan_cache()


@pytest.mark.parametrize('dtype', [float, complex])
def test_pw_and_fd_mgga_batched(mpi, dtype):
    kpt = None if dtype is float else [0.1, 0.2, 0.3]
    pw = PWDesc(ecut=15.0, cell=[4.5, 4.5, 4.5], kpt=kpt, dtype=dtype,
                comm=mpi.comm)
    grid = pw.minimal_uniform_grid().new(kpt=(0, 0, 0))
    rng = np.random.default_rng(42)

    dedtaut = grid.empty(xp=np)
    dedtaut.data[:] = 0.3 + 0.1 * rng.uniform(size=dedtaut.data.shape)

    # PW MGGA test against single-band unbatched reference
    psit_pw = pw.empty(5, xp=np)
    psit_pw.data[:] = rng.normal(size=psit_pw.data.shape) + 1j * rng.normal(
        size=psit_pw.data.shape)
    out_pw = pw.zeros(5, xp=np)

    pw_ham = PWHamiltonian(grid, dtype, xp=np, blocksize=2)
    pw_ham.apply_mgga(dedtaut, psit_pw, out_pw)

    # Reference single-band PW apply_mgga
    ref_pw = pw.zeros(5, xp=np)
    Gplusk_Gv = pw.reciprocal_vectors(np)
    dpsit_R = grid.new(dtype=pw.dtype).empty(xp=np)
    tmp_G = pw.empty(xp=np)
    for psit_G, vt_G in zip(psit_pw, ref_pw):
        for v in range(3):
            tmp_G.data[:] = psit_G.data
            tmp_G.data *= 1j * Gplusk_Gv[:, v]
            tmp_G.ifft(out=dpsit_R)
            dpsit_R.data *= dedtaut.data
            dpsit_R.fft(out=tmp_G)
            vt_G.data -= 0.5j * Gplusk_Gv[:, v] * tmp_G.data
    assert np.allclose(out_pw.data, ref_pw.data, atol=1e-12)

    # Serial cp check for PW MGGA
    if mpi.comm.size == 1 and _CAN_RUN_GPU_XP:
        psit_pw_gpu = pw.empty(5, xp=cp)
        psit_pw_gpu.data[:] = cp.asarray(psit_pw.data)
        out_pw_gpu = pw.zeros(5, xp=cp)
        dedtaut_gpu = grid.empty(xp=cp)
        dedtaut_gpu.data[:] = cp.asarray(dedtaut.data)
        pw_ham_gpu = PWHamiltonian(grid, dtype, xp=cp, blocksize=2)
        pw_ham_gpu.apply_mgga(dedtaut_gpu, psit_pw_gpu, out_pw_gpu)
        assert np.allclose(as_np(out_pw_gpu.data), ref_pw.data, atol=1e-12)

    # FD MGGA test against single-band unbatched reference
    psit_fd = grid.empty(5, xp=np)
    psit_fd.data[:] = rng.normal(size=psit_fd.data.shape)
    if dtype is complex:
        psit_fd.data[:] = psit_fd.data + 1j * rng.normal(
            size=psit_fd.data.shape)
    out_fd = grid.zeros(5, xp=np)
    fd_ham = FDHamiltonian(grid, kin_stencil=2, xp=np)
    fd_ham.apply_mgga(dedtaut, psit_fd, out_fd)

    ref_fd = grid.zeros(5, xp=np)
    grad_v = [Gradient(grid._gd, v, n=3, dtype=grid.dtype) for v in range(3)]
    tmp_R = grid.empty()
    for p_R, o_R in zip(psit_fd, ref_fd):
        for grad in grad_v:
            grad(p_R, tmp_R)
            tmp_R.data *= dedtaut.data
            grad(tmp_R, tmp_R)
            tmp_R.data *= 0.5
            o_R.data -= tmp_R.data
    assert np.allclose(out_fd.data, ref_fd.data, atol=1e-12)

    # GPU check for FD MGGA
    if _CAN_RUN_GPU_XP:
        psit_fd_gpu = grid.empty(5, xp=cp)
        psit_fd_gpu.data[:] = cp.asarray(psit_fd.data)
        out_fd_gpu = grid.zeros(5, xp=cp)
        dedtaut_gpu = grid.empty(xp=cp)
        dedtaut_gpu.data[:] = cp.asarray(dedtaut.data)
        fd_ham_gpu = FDHamiltonian(grid, kin_stencil=2, xp=cp)
        fd_ham_gpu.apply_mgga(dedtaut_gpu, psit_fd_gpu, out_fd_gpu)
        assert np.allclose(as_np(out_fd_gpu.data), ref_fd.data, atol=1e-12)


@pytest.mark.parametrize('name', [
    'LDA',
    'LDA_X+LDA_C_VWN',
    'PBE',
    'RPBE',
    'PBEsol',
    'revPBE',
    'BLYP',
    'PW91',
    'BEEF-vdW',
    'vdW-DF',
    'vdW-DF2',
])
@pytest.mark.parametrize('nspins', [1, 2])
@pytest.mark.parametrize('xp', [np, cpupy])
def test_universal_paw_xc_batch_all_functionals(name, nspins, xp):
    rng = np.random.default_rng(29 + nspins)
    xc = XC(name)
    setup_xc = 'LDA' if xc.type == 'LDA' else 'PBE'
    setup = create_setup('N', setup_xc)
    setups = _MockSetups([setup, setup])

    D_asii = AtomArraysLayout(
        [(setup.ni, setup.ni), (setup.ni, setup.ni)], xp=xp).empty(nspins)
    for s in range(nspins):
        for a in range(2):
            m = rng.uniform(0.0, 0.15, (setup.ni, setup.ni))
            D_asii[a][s] = xp.asarray(m @ m.T)

    V_aL = AtomArraysLayout(
        [setup.Delta_pL.shape[1], setup.Delta_pL.shape[1]], xp=xp).empty()
    V_aL.data[:] = xp.asarray(rng.uniform(-0.5, 0.5, V_aL.data.shape))

    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8], comm=serial_comm)
    functional = Functional(xc, grid, xp=xp)
    corr = functional.calculate_paw_corrections(setups, D_asii, V_aL)
    assert corr is not None

    for a in range(2):
        D_np = D_asii[a].get() if xp is not np else D_asii[a]
        V_np = V_aL[a].get() if xp is not np else V_aL[a]
        D_sp = pack_density(D_np)
        g_sp = np.zeros_like(D_sp)
        e_ref = xc.calculate_paw_correction(setup, D_sp, g_sp, a=a)
        D_p = D_sp.sum(0)
        g_sp += (setup.K_p + setup.M_p + setup.MB_p +
                 2.0 * D_p @ setup.M_pp.T + V_np @ setup.Delta_pL.T)
        assert corr[a]['e_xc'] == pytest.approx(e_ref, abs=1e-12)
        grad_sp = (corr[a]['gradient_sp'].get()
                   if xp is not np else corr[a]['gradient_sp'])
        assert grad_sp == pytest.approx(g_sp, abs=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize('name', [
    'LDA',
    'LDA_X+LDA_C_VWN',
    'PBE',
    'RPBE',
    'BLYP',
    'vdW-DF',
])
@pytest.mark.parametrize('nspins', [1, 2])
def test_universal_paw_xc_batch_real_gpu(name, nspins):
    rng = np.random.default_rng(129 + nspins)
    xc = XC(name)
    setup_xc = 'LDA' if xc.type == 'LDA' else 'PBE'
    setup = create_setup('N', setup_xc)
    setups = _MockSetups([setup, setup])

    D_asii = AtomArraysLayout(
        [(setup.ni, setup.ni), (setup.ni, setup.ni)], xp=cp).empty(nspins)
    for s in range(nspins):
        for a in range(2):
            m = rng.uniform(0.0, 0.15, (setup.ni, setup.ni))
            D_asii[a][s] = cp.asarray(m @ m.T)

    V_aL = AtomArraysLayout(
        [setup.Delta_pL.shape[1], setup.Delta_pL.shape[1]], xp=cp).empty()
    V_aL.data[:] = cp.asarray(rng.uniform(-0.5, 0.5, V_aL.data.shape))

    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8], comm=serial_comm)
    functional = Functional(xc, grid, xp=cp)
    corr = functional.calculate_paw_corrections(setups, D_asii, V_aL)
    assert corr is not None

    for a in range(2):
        D_np = as_np(D_asii[a])
        V_np = as_np(V_aL[a])
        D_sp = pack_density(D_np)
        g_sp = np.zeros_like(D_sp)
        e_ref = xc.calculate_paw_correction(setup, D_sp, g_sp, a=a)
        D_p = D_sp.sum(0)
        g_sp += (setup.K_p + setup.M_p + setup.MB_p +
                 2.0 * D_p @ setup.M_pp.T + V_np @ setup.Delta_pL.T)
        assert corr[a]['e_xc'] == pytest.approx(e_ref, abs=1e-12)
        grad_sp = as_np(corr[a]['gradient_sp'])
        assert grad_sp == pytest.approx(g_sp, abs=1e-8)


def test_paw_xc_batch_falls_back_for_mgga_and_qna():
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8], comm=serial_comm)
    xc_mgga = XC('TPSS')
    setup = create_setup('N', 'PBE')
    setups = _MockSetups([setup])
    D_asii = AtomArraysLayout([(setup.ni, setup.ni)], xp=np).zeros(1)
    V_aL = AtomArraysLayout([setup.Delta_pL.shape[1]], xp=np).zeros()

    func_mgga = Functional(xc_mgga, grid, xp=np)
    assert func_mgga.calculate_paw_corrections(
        setups, D_asii, V_aL) is not None

    from ase import Atoms
    atoms = Atoms('N', cell=[4, 4, 4])
    xc_qna = XC({'name': 'QNA', 'parameters': {'N': (0.12, 0.05)},
                 'setup_name': 'PBE', 'alpha': 2.0})
    xc_qna.atoms = atoms
    func_qna = Functional(xc_qna, grid, xp=np)
    assert func_qna.calculate_paw_corrections(setups, D_asii, V_aL) is None


def test_bmgs_relax_gauss_seidel_and_jacobi(mpi):
    gd = GridDescriptor((12, 12, 12), (5.0, 5.0, 5.0),
                        pbc_c=(False, False, False), comm=mpi.comm)
    lap = Laplace(gd, -1.0, 1, float)
    x, y, z = gd.get_grid_point_coordinates()
    cx, cy, cz = 2.5, 2.5, 2.5
    rho = np.exp(-((x - cx)**2 + (y - cy)**2 + (z - cz)**2))

    # Gauss-Seidel (method=1) and Jacobi (method=2) should both reduce residual
    for method in (1, 2):
        phi = gd.zeros(dtype=float)
        res_prev = np.linalg.norm(rho)
        lap.relax(method, phi, rho, n=40, w=0.6)
        lap_phi = gd.zeros(dtype=float)
        lap.apply(phi, lap_phi)
        res_after = np.linalg.norm(rho - lap_phi)
        assert res_after < res_prev * 0.5

    # Exact parity check of Gauss-Seidel on serial domain (Issue #25)
    if mpi.comm.size == 1:
        phi_c = gd.zeros(dtype=float)
        lap.relax(1, phi_c, rho, n=5, w=1.0)
        # Reference pure-Python Gauss-Seidel with 7-point stencil
        h2 = gd.h_cv[0, 0]**2
        c0 = 6.0 / h2
        c1 = -1.0 / h2
        phi_ref = np.zeros_like(phi_c)
        nx, ny, nz = phi_ref.shape
        for _ in range(5):
            for i in range(nx):
                for j in range(ny):
                    for k in range(nz):
                        s = 0.0
                        if i > 0:
                            s += c1 * phi_ref[i - 1, j, k]
                        if i + 1 < nx:
                            s += c1 * phi_ref[i + 1, j, k]
                        if j > 0:
                            s += c1 * phi_ref[i, j - 1, k]
                        if j + 1 < ny:
                            s += c1 * phi_ref[i, j + 1, k]
                        if k > 0:
                            s += c1 * phi_ref[i, j, k - 1]
                        if k + 1 < nz:
                            s += c1 * phi_ref[i, j, k + 1]
                        phi_ref[i, j, k] = (rho[i, j, k] - s) / c0
        assert np.allclose(phi_c, phi_ref, rtol=1e-13, atol=1e-13)


def test_fd_precond_lazy_scratch_and_per_band_scaling(mpi):
    gd = GridDescriptor((16, 16, 16), (6.0, 6.0, 6.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin = Laplace(gd, -0.5, 3, float)
    pc_fp32 = Preconditioner(gd, kin, dtype=float, block=4, fp32=True)
    pc_fp64 = Preconditioner(gd, kin, dtype=float, block=4, fp32=False)

    # scratch1 & scratch2 must NOT be eagerly allocated when fp32=True
    assert pc_fp32._scratch1 is None
    assert pc_fp32._scratch2 is None
    assert pc_fp64._scratch1 is not None
    assert pc_fp64._scratch2 is not None

    # Test mixed per-band scales: band 0 ~ 1.0, band 1 ~ 1e-42, band 2 == 0.0
    rng = np.random.default_rng(77)
    res = np.zeros((3,) + tuple(gd.n_c), dtype=float)
    res[0] = rng.normal(size=tuple(gd.n_c))
    res[1] = rng.normal(size=tuple(gd.n_c)) * 1e-42
    res[2] = 0.0

    phases = np.ones((3, 2), dtype=complex)
    kpt = SimpleNamespace(phase_cd=phases)
    out32 = np.empty_like(res)
    out64 = np.empty_like(res)
    pc_fp32(res, kpt, out=out32)
    pc_fp64(res, kpt, out=out64)

    # Calling pc_fp32 must NOT have triggered coarse FP64 scratch allocation
    assert pc_fp32._scratch1 is None
    assert pc_fp32._scratch2 is None

    for b in (0, 1):
        rel_err = (np.linalg.norm(out32[b] - out64[b]) /
                   max(np.linalg.norm(out64[b]), 1e-60))
        assert rel_err < 1e-5
    assert np.all(out32[2] == 0.0)

    # Check FDHamiltonian.create_preconditioner fp32 toggle
    ug = UGDesc(cell=[6.0, 6.0, 6.0], size=[16, 16, 16], comm=mpi.comm)
    ham = FDHamiltonian(ug, kin_stencil=3)
    apply_fp32 = ham.create_preconditioner(2, fp32=True)
    apply_fp64 = ham.create_preconditioner(2, fp32=False)
    psit = ug.zeros(2)
    r_ug = ug.empty(2)
    r_ug.data[:] = res[:2]
    o32 = ug.empty(2)
    o64 = ug.empty(2)
    apply_fp32(psit, r_ug, o32)
    apply_fp64(psit, r_ug, o64)
    assert (np.linalg.norm(o32.data[1] - o64.data[1]) /
            max(np.linalg.norm(o64.data[1]), 1e-60)) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [float, complex])
def test_gpu_pw_hamiltonian_apply_local_potential_cpupy(dtype):
    kpt = None if dtype is float else [0.1, 0.2, 0.3]
    pw = PWDesc(ecut=15.0, cell=[4.5, 4.5, 4.5], kpt=kpt, dtype=dtype,
                comm=serial_comm)
    grid = pw.minimal_uniform_grid().new(kpt=(0, 0, 0))
    rng = np.random.default_rng(19)

    vt_grid = grid.new(dtype=float)

    vt_cpu = vt_grid.empty(xp=np)
    vt_cpu.data[:] = rng.normal(size=vt_cpu.data.shape)
    vt_gpu = vt_grid.empty(xp=cp)
    vt_gpu.data[:] = cp.asarray(vt_cpu.data)

    psit_cpu = pw.empty(3, xp=np)
    arr = rng.normal(size=psit_cpu.data.shape) + 1j * rng.normal(
        size=psit_cpu.data.shape)
    if dtype is float:
        arr[:, 0] = arr[:, 0].real
    psit_cpu.data[:] = arr
    psit_gpu = pw.empty(3, xp=cp)
    psit_gpu.data[:] = cp.asarray(psit_cpu.data)

    out_cpu = pw.zeros(3, xp=np)
    out_gpu = pw.zeros(3, xp=cp)
    ham_cpu = PWHamiltonian(grid, dtype, xp=np, blocksize=2)
    ham_gpu = PWHamiltonian(grid, dtype, xp=cp, blocksize=2)
    ham_cpu.apply_local_potential(vt_cpu, psit_cpu, out_cpu)
    ham_gpu.apply_local_potential(vt_gpu, psit_gpu, out_gpu)
    assert np.allclose(as_np(out_gpu.data), out_cpu.data, atol=1e-11)

    if dtype is complex:
        vt4_cpu = vt_grid.empty(4, xp=np)
        vt4_cpu.data[:] = rng.normal(size=vt4_cpu.data.shape)
        vt4_gpu = vt_grid.empty(4, xp=cp)
        vt4_gpu.data[:] = cp.asarray(vt4_cpu.data)

        spin_cpu = pw.empty((2, 2), xp=np)
        spin_cpu.data[:] = rng.normal(size=spin_cpu.data.shape) + (
            1j * rng.normal(size=spin_cpu.data.shape))
        spin_gpu = pw.empty((2, 2), xp=cp)
        spin_gpu.data[:] = cp.asarray(spin_cpu.data)
        sout_cpu = pw.zeros((2, 2), xp=np)
        sout_gpu = pw.zeros((2, 2), xp=cp)
        sham_cpu = SpinorPWHamiltonian(None)
        sham_gpu = SpinorPWHamiltonian(None)
        sham_cpu.apply(vt4_cpu, None, None, None, spin_cpu, sout_cpu, 0)
        sham_gpu.apply(vt4_gpu, None, None, None, spin_gpu, sout_gpu, 0)
        assert np.allclose(as_np(sout_gpu.data), sout_cpu.data, atol=1e-11)


def test_fd_precond_subnormal_and_nan_propagation(mpi):
    gd = GridDescriptor((12, 12, 12), (6.0, 6.0, 6.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin = Laplace(gd, -0.5, 3, float)
    pc_fp32 = Preconditioner(gd, kin, dtype=float, block=4, fp32=True)
    pc_fp64 = Preconditioner(gd, kin, dtype=float, block=4, fp32=False)

    rng = np.random.default_rng(808)
    # Band 0: subnormal (~1e-310); Band 1: NaN;
    # Band 2: exact zero; Band 3: normal
    res = np.zeros((4,) + tuple(gd.n_c), dtype=float)
    base = rng.normal(size=tuple(gd.n_c))
    mpi.comm.broadcast(base, 0)
    res[0] = base * 1e-310
    res[1] = base
    if res[1].size > 0:
        res[1].ravel()[0] = np.nan
    res[2] = 0.0
    res[3] = base

    phases = np.ones((3, 2), dtype=complex)
    kpt = SimpleNamespace(phase_cd=phases)
    out32 = np.empty_like(res)
    out64 = np.empty_like(res)
    pc_fp32(res, kpt, out=out32)
    pc_fp64(res, kpt, out=out64)

    # Subnormal band must not be dropped as zero; NaN band preserves NaN;
    # zero band is exact zero; normal band matches fp64 within 1e-5
    assert np.all(np.isfinite(out32[0]))
    if res[0].size > 0:
        assert np.max(np.abs(out32[0])) > 0.0
        assert np.all(np.isnan(out32[1]))
    assert np.all(out32[2] == 0.0)
    assert (np.linalg.norm(out32[3] - out64[3]) /
            max(np.linalg.norm(out64[3]), 1e-60)) < 1e-5


def test_spinor_nb2_ppcg_diag0_and_irfftn_patch(monkeypatch):
    import sys
    from ase import Atoms
    from gpaw.dft import DFT
    import gpaw.new.pw.hamiltonian as pw_ham_mod

    # 1. fftw.irfftn_patch on size_c[2]==1 and even size_c[2]==6
    rng = np.random.default_rng(91)
    with monkeypatch.context() as m:
        m.setitem(sys.modules, 'cupy', cpupy)
        m.setattr(gpaw_gpu, 'cupyx', cpupyx)
        m.setattr(
            cpupyx.scipy.fft, 'ifftn',
            lambda a, axes=None: cpupy.asarray(
                np.fft.ifftn(a._data, axes=axes)))
        b1 = rng.normal(size=(1, 4, 4, 1)) + 0j
        rec1 = fftw.irfftn_patch(cpupy.asarray(b1), (1, 4, 4, 1))
        assert np.allclose(rec1._data, np.fft.irfftn(
            b1, s=(4, 4, 1), axes=(-3, -2, -1)), atol=1e-12)

        x6 = rng.normal(size=(2, 4, 4, 6))
        spec6 = np.fft.rfftn(x6, axes=(-3, -2, -1))
        rec6 = fftw.irfftn_patch(cpupy.asarray(spec6), (2, 4, 4, 6))
        assert np.allclose(rec6._data, x6, atol=1e-12)

    # 2. SpinorPWHamiltonian with nb >= 2 and use_gpu_spinor=True path
    if _CAN_RUN_GPU_XP:
        pw = PWDesc(ecut=12.0, cell=[4.5, 4.5, 4.5], kpt=[0.1, 0.2, 0.3],
                    dtype=complex, comm=serial_comm)
        grid = pw.minimal_uniform_grid().new(kpt=(0, 0, 0))
        vt_grid = grid.new(dtype=float)
        vt4 = vt_grid.empty(4, xp=cp)
        vt4.data[:] = cp.asarray(rng.normal(size=(4,) + tuple(grid.size_c)))
        spin_gpu = pw.empty((2, 2), xp=cp)
        spin_gpu.data[:] = cp.asarray(
            rng.normal(size=spin_gpu.data.shape) +
            1j * rng.normal(size=spin_gpu.data.shape))
        sout_gpu = pw.zeros((2, 2), xp=cp)

        called = []

        def _fake_spinor_kernel():
            def _k(a, b, v, x, y, z, out0, out1):
                c_contig = (a._data.flags.c_contiguous
                            if hasattr(a, '_data') else a.flags.c_contiguous)
                called.append(bool(c_contig))
                iy = y * 1j
                out0[:] = a * (v + z) + b * (x - iy)
                out1[:] = a * (x + iy) + b * (v - z)
            return _k

        sham = SpinorPWHamiltonian(None)
        if cupy_is_fake:
            monkeypatch.setattr(pw_ham_mod, 'cpupy', object())
        monkeypatch.setattr(pw_ham_mod, 'cupy_is_fake', False)
        monkeypatch.setattr(pw_ham_mod, '_get_gpu_spinor_pot_kernel',
                            _fake_spinor_kernel)
        sham.apply(vt4, None, None, None, spin_gpu, sout_gpu, 0)
        assert called == [False]
        assert np.all(np.isfinite(as_np(sout_gpu.data)))

    # 3. PPCG handles converged zero-residual (diag_s == 0.0) without Inf/NaN
    # or non-posdef S_bb corruption on CPU/GPU
    from ase.units import Ha
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.8]],
                  cell=[4.0, 4.0, 4.0], pbc=True)
    atoms.center()
    dft = DFT(atoms, mode={'name': 'pw', 'ecut': 180}, xc='LDA', nbands=2,
              eigensolver={'name': 'ppcg', 'niter': 3},
              convergence={'eigenstates': 1e-12},
              communicator=serial_comm, txt=None)
    dft.converge()
    e1 = float(dft.energies.total_free * Ha)
    assert -10.0 < e1 < -5.0
    dft.converge()
    e2 = float(dft.energies.total_free * Ha)
    assert abs(e2 - e1) < 1e-8
    for wfs in dft.ibzwfs:
        assert np.all(np.isfinite(wfs.myeig_n))
        assert np.all(np.isfinite(as_np(wfs.psit_nX.data)))
