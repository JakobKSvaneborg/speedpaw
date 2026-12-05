import numpy as np
import pytest
from ase import Atoms

import gpaw.cgpaw as cgpaw
import gpaw.core.pwacf as pwacf_mod
from gpaw import GPAW, PW, fftw
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomDistribution
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm, world
from gpaw.new.c import GPU_AWARE_MPI
from gpaw.new.pw.hamiltonian import (PWHamiltonian, SpinorPWHamiltonian,
                                     precondition)
from gpaw.new.pwfd.davidson import sliced_preconditioner
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.purepython import pwlfc_expand_old as pp_pwlfc_expand_old
from gpaw.setup import Setups
from gpaw.spline import Spline


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('cc', [False, True])
def test_pwlfc_expand_old_cpp_matches_purepython(dtype, cc):
    rng = np.random.default_rng(601)
    nG = 140
    natoms = 5
    nsplines = 3
    nL = 9
    l_s = np.array([0, 1, 2], dtype=np.int32)
    a_J = np.array([0, 0, 1, 2, 2, 3, 4], dtype=np.int32)
    s_J = np.array([0, 1, 2, 0, 2, 1, 0], dtype=np.int32)
    nI = sum(2 * int(l_s[s]) + 1 for s in s_J)

    f_Gs = rng.normal(size=(nG, nsplines))
    emiGR_Ga = rng.normal(size=(nG, natoms)) + 1j * rng.normal(
        size=(nG, natoms))
    Y_GL = rng.normal(size=(nG, nL))

    is_real = np.issubdtype(dtype, np.floating)
    out_shape = (2 * nG, nI) if is_real else (nG, nI)
    out_dtype = np.float64 if is_real else np.complex128
    out_cpp = np.empty(out_shape, dtype=out_dtype)
    out_ref = np.empty(out_shape, dtype=out_dtype)

    cgpaw.pwlfc_expand_old(
        f_Gs, emiGR_Ga, Y_GL, l_s, a_J, s_J, int(cc), out_cpp)
    pp_pwlfc_expand_old(
        f_Gs, emiGR_Ga, Y_GL, l_s, a_J, s_J, cc, out_ref)

    np.testing.assert_allclose(out_cpp, out_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('dtype,kpt', [
    (float, [0.0, 0.0, 0.0]),
    (complex, [0.17, -0.23, 0.11]),
    (np.float32, [0.0, 0.0, 0.0]),
    (np.complex64, [0.17, -0.23, 0.11]),
])
def test_pwlfc_cache_invalidation_and_ops(dtype, kpt):
    s0 = Spline.from_data(0, 1.3, np.linspace(1.0, 0.0, 21))
    p0 = Spline.from_data(1, 1.2, np.linspace(0.8, 0.0, 21))
    natoms = 10  # > 8 so separable phase path is exercised on CPU
    splines = [[s0, p0] for _ in range(natoms)]
    rng = np.random.default_rng(602)
    relpos1 = rng.uniform(0.05, 0.95, size=(natoms, 3))
    relpos2 = relpos1.copy()
    relpos2[0, 0] += 0.11
    relpos2[-1, 2] -= 0.07

    for xp in ([np] if not cupy_is_fake else [np, cp]):
        comm = (CuPyMPI(world) if (xp is not np and not GPU_AWARE_MPI)
                else world)
        pw = PWDesc(ecut=10.0, cell=[6.0, 6.2, 6.4], kpt=kpt, dtype=dtype,
                    comm=comm)
        atomdist = AtomDistribution([a % comm.size for a in range(natoms)],
                                    comm)
        acf = pw.atom_centered_functions(
            splines, relpos1, atomdist=atomdist, save_memory=True, xp=xp)
        acf._lazy_init()
        lfc = acf._lfc

        psi = pw.empty(4, xp=xp)
        psi.randomize(seed=17)

        P_ani = acf.integrate(psi)
        # Also test add_to=True and dict fallback
        P_add = P_ani.new()
        P_add.data[:] = P_ani.data
        acf.integrate(psi, out=P_add, add_to=True)
        np.testing.assert_allclose(
            as_np(P_add.data), 2.0 * as_np(P_ani.data), rtol=1e-5, atol=1e-5)

        out_pw = pw.zeros(4, xp=xp)
        acf.add_to(out_pw, P_ani)
        assert np.all(np.isfinite(as_np(out_pw.data)))

        d_ani = acf.derivative(psi)
        assert np.all(np.isfinite(as_np(d_ani.data)))

        if np.dtype(dtype) in (np.float64, np.complex128):
            st = acf.stress_contribution(psi, P_ani)
            assert st.shape == (3, 3)
            assert np.all(np.isfinite(as_np(st)))

        # Verify move() invalidates all position-dependent caches
        if xp is np:
            assert lfc._sep_phase_c is not None
        acf.move(relpos2, atomdist)
        assert lfc._sep_phase_c is None
        assert lfc._sep_idx_c is None
        assert len(lfc._f_GI_cache) == 0
        assert len(lfc._tiles_cache) == 0

        # Fresh PWLFC at relpos2 must match moved PWLFC identically
        acf_ref = pw.atom_centered_functions(
            splines, relpos2, atomdist=atomdist, save_memory=False, xp=xp)
        P_moved = acf.integrate(psi)
        P_ref = acf_ref.integrate(psi)
        np.testing.assert_allclose(
            as_np(P_moved.data), as_np(P_ref.data), rtol=1e-5, atol=1e-5)

        out_moved = pw.zeros(4, xp=xp)
        out_ref = pw.zeros(4, xp=xp)
        acf.add_to(out_moved, P_moved)
        acf_ref.add_to(out_ref, P_ref)
        np.testing.assert_allclose(
            as_np(out_moved.data), as_np(out_ref.data), rtol=1e-5, atol=1e-5)

        d_moved = acf.derivative(psi)
        d_ref = acf_ref.derivative(psi)
        np.testing.assert_allclose(
            as_np(d_moved.data), as_np(d_ref.data), rtol=1e-5, atol=1e-5)


def test_pwlfc_gpu_vs_cpu_atom_blocking_thresholds(monkeypatch):
    pw = PWDesc(ecut=12.0, cell=[8.0, 8.0, 8.0], dtype=float, comm=world)
    s0 = Spline.from_data(0, 1.2, np.linspace(1.0, 0.0, 15))
    p0 = Spline.from_data(1, 1.2, np.linspace(0.8, 0.0, 15))
    # 12 atoms * 4 projectors -> nI=48
    natoms = 12
    splines = [[s0, p0] for _ in range(natoms)]
    relpos = np.linspace(0.1, 0.9, natoms * 3).reshape((natoms, 3))
    atomdist = AtomDistribution([a % world.size for a in range(natoms)], world)

    acf_cpu = pw.atom_centered_functions(
        splines, relpos, atomdist=atomdist, xp=np)
    acf_cpu._lazy_init()
    lfc_cpu = acf_cpu._lfc

    acf_gpu = pw.atom_centered_functions(
        splines, relpos, atomdist=atomdist, xp=cp)
    acf_gpu._lazy_init()
    lfc_gpu = acf_gpu._lfc

    # Set CPU window tiny (between 32B and GPU 256MiB) and simulate real GPU
    monkeypatch.setattr(pwacf_mod, '_ATOM_WINDOW_MAX_BYTES', 512)
    monkeypatch.setattr(pwacf_mod, '_ATOM_BLOCK_NI_THRESHOLD', 32)
    monkeypatch.setattr(pwacf_mod, '_ATOM_GPU_WINDOW_MAX_BYTES', 256 * 1024**2)
    monkeypatch.setattr(pwacf_mod, '_ATOM_GPU_BLOCK_NI_THRESHOLD', 2048)
    monkeypatch.setattr(pwacf_mod, 'cupy_is_fake', False)

    assert lfc_cpu._is_real_gpu() is False
    assert lfc_gpu._is_real_gpu() is True
    assert lfc_cpu._use_atom_blocking(4) is True
    assert lfc_gpu._use_atom_blocking(4) is False

    # Symmetry across ranks even with empty trailing Y_GL
    orig_Y = lfc_gpu.Y_GL
    lfc_gpu.Y_GL = orig_Y[:0]
    try:
        dec_arr = np.empty(world.size, dtype=int)
        world.all_gather(
            np.array([int(lfc_gpu._use_atom_blocking(4))], dtype=int), dec_arr)
        assert len(set(dec_arr.tolist())) == 1
    finally:
        lfc_gpu.Y_GL = orig_Y


@pytest.mark.parametrize('dtype,kpt', [
    (float, [0.0, 0.0, 0.0]),
    (complex, [0.15, -0.2, 0.1]),
])
def test_pw_hamiltonian_abs_square_and_precond_parity(dtype, kpt):
    cell = [6.0, 6.0, 6.0]
    pw = PWDesc(ecut=10.0, cell=cell, kpt=kpt, dtype=dtype, comm=world)
    grid = pw.minimal_uniform_grid(n=2)
    vt_R = grid.empty()
    vt_R.data[:] = 0.25

    psi_cpu = pw.empty(5)
    psi_cpu.randomize(seed=603)
    out_ref = pw.empty(5)

    ham_ref = PWHamiltonian(grid, dtype, blocksize=2)
    ham_ref.plan = fftw.NumpyFFTPlans(grid.size_c, dtype, blocksize=2)
    ham_ref.apply_local_potential(vt_R, psi_cpu, out_ref)

    # CPU batched FFTW path (out distinct and out aliasing psit)
    ham_cpu = PWHamiltonian(grid, dtype, blocksize=2)
    out_cpu = pw.empty(5)
    ham_cpu.apply_local_potential(vt_R, psi_cpu, out_cpu)
    np.testing.assert_allclose(
        out_cpu.data, out_ref.data, rtol=1e-12, atol=1e-12)

    inplace_cpu = psi_cpu.copy()
    ham_cpu.apply_local_potential(vt_R, inplace_cpu, inplace_cpu)
    np.testing.assert_allclose(
        inplace_cpu.data, out_ref.data, rtol=1e-12, atol=1e-12)

    # Cached ekin_G_xp identity & in-place precondition parity
    e1 = pw.ekin_G_xp(np, np.float64, scale=2.0)
    e2 = pw.ekin_G_xp(np, np.float64, scale=2.0)
    assert e1 is e2

    res_ref = out_ref.copy()
    pre_ref = pw.empty(5)
    precondition(psi_cpu, res_ref, pre_ref)
    res_inp = out_ref.copy()
    sliced_preconditioner(psi_cpu, res_inp, pw.empty(2), precondition)
    np.testing.assert_allclose(
        res_inp.data, pre_ref.data, rtol=1e-12, atol=1e-12)

    # abs_square direct path with zero and nonzero weights
    weights = np.array([1.2, 0.0, 0.7, 0.0, 0.3])
    rho_grid = grid.new(kpt=(0.0, 0.0, 0.0), dtype=float)
    rho_cpu = rho_grid.zeros()
    psi_cpu.abs_square(weights, rho_cpu)

    if cupy_is_fake:
        comm_gpu = world if GPU_AWARE_MPI else CuPyMPI(world)
        pw_gpu = PWDesc(ecut=10.0, cell=cell, kpt=kpt, dtype=dtype,
                        comm=comm_gpu)
        grid_gpu = pw_gpu.minimal_uniform_grid(n=2)
        rho_grid_gpu = grid_gpu.new(kpt=(0.0, 0.0, 0.0), dtype=float)
        psi_gpu = pw_gpu.from_data(cp.asarray(psi_cpu.data))
        vt_gpu = grid_gpu.from_data(cp.asarray(vt_R.data))
        ham_gpu = PWHamiltonian(grid_gpu, dtype, xp=cp, blocksize=2)
        out_gpu = pw_gpu.empty(5, xp=cp)
        ham_gpu.apply_local_potential(vt_gpu, psi_gpu, out_gpu)
        np.testing.assert_allclose(
            as_np(out_gpu.data), out_ref.data, rtol=1e-12, atol=1e-12)

        inplace_gpu = psi_gpu.copy()
        ham_gpu.apply_local_potential(vt_gpu, inplace_gpu, inplace_gpu)
        np.testing.assert_allclose(
            as_np(inplace_gpu.data), out_ref.data, rtol=1e-12, atol=1e-12)

        rho_gpu = rho_grid_gpu.zeros(xp=cp)
        psi_gpu.abs_square(weights, rho_gpu)
        np.testing.assert_allclose(
            as_np(rho_gpu.data), rho_cpu.data, rtol=1e-12, atol=1e-12)

        res_gpu = pw_gpu.from_data(cp.asarray(out_ref.data))
        sliced_preconditioner(psi_gpu, res_gpu, pw_gpu.empty(2, xp=cp),
                              precondition)
        np.testing.assert_allclose(
            as_np(res_gpu.data), pre_ref.data, rtol=1e-12, atol=1e-12)


def test_matrix_tril2full_and_cupy_eighl_nv_lt_m():
    if world.size > 1:
        return
    rng = np.random.default_rng(604)
    for dtype in (float, complex):
        M = 10
        A = rng.normal(size=(M, M))
        B = rng.normal(size=(M, M))
        if dtype is complex:
            A = A + 1j * rng.normal(size=(M, M))
            B = B + 1j * rng.normal(size=(M, M))
        H_sym = A + A.T.conj() + 20.0 * np.eye(M)
        S_sym = np.eye(M) + 0.05 * (B + B.T.conj())

        S_cpu = Matrix(M, M, dtype=dtype, xp=np)
        S_cpu.data[:] = np.tril(H_sym)
        S_cpu.tril2full()
        np.testing.assert_allclose(S_cpu.data, H_sym, atol=1e-13)

        H_mat = Matrix(M, M, dtype=dtype, xp=cp)
        H_mat.data[:] = cp.asarray(np.tril(H_sym))
        S_mat = Matrix(M, M, dtype=dtype, xp=cp)
        S_mat.data[:] = cp.asarray(np.tril(S_sym))

        eigs = H_mat.eigh(S_mat, limit=4)
        assert len(eigs) == 4
        from scipy.linalg import eigh as scipy_eigh
        eigs_ref, _ = scipy_eigh(
            H_sym, S_sym, lower=True, subset_by_index=(0, 3))
        np.testing.assert_allclose(as_np(eigs), eigs_ref, atol=1e-11)
        # Verify eigenvectors satisfy C H C^H = diag(eigs)
        C = as_np(H_mat.data[:4])
        np.testing.assert_allclose(
            C.conj() @ H_sym @ C.T, np.diag(eigs_ref), atol=1e-10)
        np.testing.assert_allclose(
            C.conj() @ S_sym @ C.T, np.eye(4), atol=1e-11)

        # Also test full eighl (nv == M)
        H_full = Matrix(M, M, dtype=dtype, xp=cp)
        H_full.data[:] = cp.asarray(np.tril(H_sym))
        S_full = Matrix(M, M, dtype=dtype, xp=cp)
        S_full.data[:] = cp.asarray(np.tril(S_sym))
        eigs_all = H_full.eigh(S_full)
        eigs_ref_all, _ = scipy_eigh(H_sym, S_sym, lower=True)
        np.testing.assert_allclose(as_np(eigs_all), eigs_ref_all, atol=1e-11)


@pytest.mark.parametrize('eigensolver', ['davidson', 'ppcg'])
def test_pw_scf_spin_polarized_and_noncollinear(eigensolver):
    if world.size > 1 and eigensolver == 'davidson':
        # Keep MPI test fast while still exercising both solvers
        pass
    # Spin-polarized H2 with k-points
    h2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.78]],
               cell=[5.0, 5.0, 5.8], pbc=True)
    h2.set_initial_magnetic_moments([0.5, -0.5])
    calc_spin = GPAW(
        mode=PW(220),
        xc='LDA',
        kpts=(2, 1, 1),
        eigensolver=eigensolver,
        convergence={'density': 1e-5},
    )
    h2.calc = calc_spin
    e_spin = h2.get_potential_energy()
    f_spin = h2.get_forces()
    assert np.isfinite(e_spin)
    assert np.all(np.isfinite(f_spin))

    # Non-collinear PW SCF + forces (serial or MPI)
    if eigensolver == 'davidson':
        h2_nc = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.80]],
                      cell=[4.5, 4.5, 5.0], pbc=True)
        calc_nc = GPAW(
            mode=PW(220),
            xc='LDA',
            kpts=(2, 1, 1),
            symmetry='off',
            magmoms=[[0.0, 0.4, 0.6], [0.0, -0.4, 0.6]],
            convergence={'density': 1e-5},
        )
        h2_nc.calc = calc_nc
        e_nc = h2_nc.get_potential_energy()
        f_nc = h2_nc.get_forces()
        assert np.isfinite(e_nc)
        assert np.all(np.isfinite(f_nc))


def test_noncollinear_spinor_hamiltonian_and_forces_cpupy():
    if world.size > 1:
        return
    grid = UGDesc(cell=[5.0, 5.0, 5.0], size=[8, 8, 8])
    vt_xR = grid.zeros(4)
    vt_xR.data[0] = 0.3
    vt_xR.data[1] = 0.05
    vt_xR.data[2] = -0.02
    vt_xR.data[3] = 0.1

    pw = PWDesc(ecut=8.0, cell=grid.cell_cv, kpt=[0.1, 0.0, 0.0],
                dtype=complex)
    sham = SpinorPWHamiltonian(qspiral_v=None)
    psi_cpu = pw.empty((3, 2))
    psi_cpu.randomize(seed=605)
    out_cpu = pw.empty((3, 2))
    sham.apply(vt_xR, None, None, None, psi_cpu, out_cpu, spin=0)

    if cupy_is_fake:
        psi_gpu = pw.from_data(cp.asarray(psi_cpu.data))
        vt_gpu = grid.from_data(cp.asarray(vt_xR.data))
        out_gpu = pw.empty((3, 2), xp=cp)
        sham_gpu = SpinorPWHamiltonian(qspiral_v=None)
        sham_gpu.apply(vt_gpu, None, None, None, psi_gpu, out_gpu, spin=0)
        np.testing.assert_allclose(
            as_np(out_gpu.data), out_cpu.data, rtol=1e-12, atol=1e-12)

    # Also test PWFDWaveFunctions._non_collinear_force_contribution with cpupy
    setups = Setups([1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution([0], serial_comm)
    relpos = np.array([[0.25, 0.25, 0.25]])
    wfs_cpu = PWFDWaveFunctions(
        psi_cpu, spin=0, q=0, k=0, setups=setups, relpos_ac=relpos,
        atomdist=atomdist, domain_band_comm=serial_comm, ncomponents=4)
    wfs_cpu.eig_n = np.array([-0.5, -0.2, 0.1])
    wfs_cpu._occ_n = np.array([1.0, 1.0, 0.0])
    dH_asii = {0: np.ones((4, setups[0].ni, setups[0].ni)) * 0.1}
    F_cpu = np.zeros((1, 3))
    wfs_cpu._non_collinear_force_contribution(dH_asii, wfs_cpu.myocc_n, F_cpu)

    if cupy_is_fake:
        psi_g = pw.from_data(cp.asarray(psi_cpu.data))
        wfs_gpu = PWFDWaveFunctions(
            psi_g, spin=0, q=0, k=0, setups=setups, relpos_ac=relpos,
            atomdist=atomdist, domain_band_comm=serial_comm, ncomponents=4)
        wfs_gpu.eig_n = wfs_cpu.eig_n.copy()
        wfs_gpu._occ_n = wfs_cpu._occ_n.copy()
        dH_gpu = {0: cp.asarray(dH_asii[0])}
        F_gpu = cp.zeros((1, 3))
        wfs_gpu._non_collinear_force_contribution(
            dH_gpu, cp.asarray(wfs_gpu.myocc_n), F_gpu)
        np.testing.assert_allclose(as_np(F_gpu), F_cpu, rtol=1e-12, atol=1e-12)
