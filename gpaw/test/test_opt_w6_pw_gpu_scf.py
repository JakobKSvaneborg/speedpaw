import numpy as np
import pytest
from ase import Atoms

import gpaw.cgpaw as cgpaw
import gpaw.core.matrix as matrix_mod
import gpaw.core.pwacf as pwacf_mod
import gpaw.core.uniform_grid as ug_mod
import gpaw.new.pwfd.wave_functions as wf_mod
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


def test_ug_transformer_stencil9_noncontig_and_chunked(monkeypatch):
    g_same = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8], comm=serial_comm)
    g_coarse = UGDesc(
        cell=[8.0, 16.0, 16.0], size=[16, 32, 32], comm=serial_comm)
    g_fine = UGDesc(
        cell=[8.0, 16.0, 16.0], size=[32, 64, 64], comm=serial_comm)
    rng = np.random.default_rng(610)
    src_same_np = rng.normal(size=(2, 2, 8, 8, 8))
    src_coarse_np = rng.normal(size=(2, 3, 16, 32, 32))

    for xp in [np, cp]:
        # stencil_range=9 dummy transformer: contiguous & non-contiguous 2D out
        tr9 = g_same.transformer(g_same, stencil_range=9, xp=xp)
        src_s = g_same.from_data(xp.asarray(src_same_np.copy()))
        out_c = tr9(src_s)
        np.testing.assert_allclose(as_np(out_c.data), src_same_np)

        raw9 = xp.zeros((4, 2, 8, 8, 8), dtype=float)
        out_nc9 = g_same.from_data(raw9[::2])
        assert not out_nc9.data.flags.c_contiguous
        tr9(src_s, out=out_nc9)
        np.testing.assert_allclose(as_np(out_nc9.data), src_same_np)
        np.testing.assert_allclose(as_np(raw9[1::2]), 0.0)

        # Real stencil_range=3 transformer: non-contiguous 2D out preservation
        tr3 = g_coarse.transformer(g_fine, stencil_range=3, xp=xp)
        src_c = g_coarse.from_data(xp.asarray(src_coarse_np.copy()))
        ref3 = tr3(src_c)
        raw3 = xp.zeros((4, 3, 32, 64, 64), dtype=float)
        out_nc3 = g_fine.from_data(raw3[::2])
        assert not out_nc3.data.flags.c_contiguous
        tr3(src_c, out=out_nc3)
        np.testing.assert_allclose(
            as_np(out_nc3.data), as_np(ref3.data), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(as_np(raw3[1::2]), 0.0)

    # Chunked GPU transformer parity (13 bands > B=10 for 32x64x64 grid)
    src13_np = rng.normal(size=(13, 16, 32, 32))
    src13_cp = g_coarse.from_data(cp.asarray(src13_np))
    ref13 = g_coarse.transformer(g_fine, stencil_range=3, xp=np)(
        g_coarse.from_data(src13_np))
    monkeypatch.setattr(ug_mod, 'cupy_is_fake', False)
    tr_chunked = g_coarse.transformer(g_fine, stencil_range=3, xp=cp)
    out13_cp = tr_chunked(src13_cp)
    np.testing.assert_allclose(
        as_np(out13_cp.data), ref13.data, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('dtype,kpt', [
    (float, [0.0, 0.0, 0.0]),
    (complex, [0.1, -0.2, 0.05]),
])
def test_pw_abs_square_1d_3d_noncontig_and_float32(dtype, kpt):
    cell = [5.0, 5.0, 5.0]
    for xp in ([np] if (world.size > 1 and not cupy_is_fake
                        and not GPU_AWARE_MPI) else [np, cp]):
        comm = (CuPyMPI(world) if (xp is not np and not GPU_AWARE_MPI)
                else world)
        pw = PWDesc(ecut=8.0, cell=cell, kpt=kpt, dtype=dtype, comm=comm)
        grid = pw.minimal_uniform_grid(n=2)
        rho_grid = grid.new(kpt=(0.0, 0.0, 0.0), dtype=float)

        # 1) 1D PWArray with scalar weight
        psi_1d = pw.empty(xp=xp)
        psi_1d.randomize(seed=611)
        psi_2d_ref = pw.from_data(
            psi_1d.data.reshape((1,) + psi_1d.myshape).copy())
        out_1d = rho_grid.zeros(xp=xp)
        out_1d_ref = rho_grid.zeros(xp=xp)
        psi_1d.abs_square(1.7, out_1d)
        psi_2d_ref.abs_square(np.array([1.7]), out_1d_ref)
        np.testing.assert_allclose(
            as_np(out_1d.data), as_np(out_1d_ref.data), rtol=1e-12, atol=1e-12)

        # 2) 3D PWArray (e.g. spinor-like dims=(3, 2))
        psi_3d = pw.empty((3, 2), xp=xp)
        psi_3d.randomize(seed=612)
        w_band = np.array([1.2, 0.0, 0.6])
        w_flat = np.repeat(w_band, 2)
        psi_flat_ref = pw.from_data(
            psi_3d.data.reshape((6,) + psi_3d.myshape).copy())
        out_3d = rho_grid.zeros(xp=xp)
        out_3d_ref = rho_grid.zeros(xp=xp)
        psi_3d.abs_square(w_band, out_3d)
        psi_flat_ref.abs_square(w_flat, out_3d_ref)
        np.testing.assert_allclose(
            as_np(out_3d.data), as_np(out_3d_ref.data), rtol=1e-12, atol=1e-12)

        # 3) Non-contiguous PWArray and non-contiguous out
        psi_nc = pw.from_data(psi_flat_ref.data[::2])
        if psi_nc.data.size > 0:
            assert not psi_nc.data.flags.c_contiguous
        psi_c = psi_nc.copy()
        sh = rho_grid.myshape
        raw_strided = xp.zeros((sh[0], sh[1], sh[2], 2), dtype=float)
        out_nc = rho_grid.from_data(raw_strided[..., 0])
        if out_nc.data.size > 0:
            assert not out_nc.data.flags.c_contiguous
        out_c = rho_grid.zeros(xp=xp)
        psi_nc.abs_square(w_band, out_nc)
        psi_c.abs_square(w_band, out_c)
        np.testing.assert_allclose(
            as_np(out_nc.data), as_np(out_c.data), rtol=1e-12, atol=1e-12)

        # 4) float32 out fallback parity
        rho_f32_grid = rho_grid.new(dtype=np.float32)
        out_f32 = rho_f32_grid.zeros(xp=xp)
        out_f32.data.fill(0.25)
        psi_c.abs_square(w_band, out_f32)
        np.testing.assert_allclose(
            as_np(out_f32.data), 0.25 + as_np(out_c.data),
            rtol=1e-5, atol=1e-5)


def test_matrix_tril2full_single_buffer_gpu(monkeypatch):
    if world.size > 1:
        return
    rng = np.random.default_rng(613)
    for dtype in (np.float64, np.complex128, np.float32, np.complex64):
        M = 9
        A = rng.normal(size=(M, M))
        if np.issubdtype(dtype, np.complexfloating):
            A = A + 1j * rng.normal(size=(M, M))
        H_sym = (A + A.T.conj()).astype(dtype)

        mat_cp = Matrix(M, M, dtype=dtype, xp=cp)
        mat_cp.data[:] = cp.asarray(np.tril(H_sym))
        mat_cp.tril2full()
        tol = 1e-5 if dtype in (np.float32, np.complex64) else 1e-13
        np.testing.assert_allclose(as_np(mat_cp.data), H_sym, atol=tol)

    if cupy_is_fake:
        calls = []

        class _FakeElementwiseKernel:
            def __init__(self, in_params, out_params, operation, name):
                assert in_params == 'int64 M'
                assert out_params in ('raw T a', 'raw C a')
                assert 'if (r < c)' in operation
                self.is_complex = (out_params == 'raw C a')
                self.name = name

            def __call__(self, M_val, a_raw, *, size):
                assert size == M_val * M_val
                assert a_raw.ndim == 1
                buf = a_raw._data
                writes = 0
                for idx in range(size):
                    r = idx // M_val
                    c = idx - r * M_val
                    if r < c:
                        v = buf[c * M_val + r]
                        buf[idx] = np.conj(v) if self.is_complex else v
                        writes += 1
                calls.append((self.name, writes))

        monkeypatch.setattr(matrix_mod, '_GPU_TRIL2FULL_REAL', None)
        monkeypatch.setattr(matrix_mod, '_GPU_TRIL2FULL_COMPLEX', None)
        monkeypatch.setattr(
            cp, 'ElementwiseKernel', _FakeElementwiseKernel, raising=False)
        monkeypatch.setattr(matrix_mod, 'cupy_is_fake', False)

        for dtype in (float, complex):
            M = 6
            A = rng.normal(size=(M, M))
            if dtype is complex:
                A = A + 1j * rng.normal(size=(M, M))
            H_sym = A + A.T.conj()
            mat = Matrix(M, M, dtype=dtype, xp=cp)
            mat.data[:] = cp.asarray(np.tril(H_sym))
            mat.tril2full()
            np.testing.assert_allclose(as_np(mat.data), H_sym, atol=1e-13)
        assert calls == [
            ('gpaw_tril2full_real', 6 * 5 // 2),
            ('gpaw_tril2full_complex', 6 * 5 // 2),
        ]


@pytest.mark.parametrize('dtype,kpt', [
    (float, [0.0, 0.0, 0.0]),
    (complex, [0.15, -0.1, 0.2]),
])
def test_pwlfc_stress_atom_blocked_win_nx_cap_parity(dtype, kpt, monkeypatch):
    s0 = Spline.from_data(0, 1.3, np.linspace(1.0, 0.0, 21))
    p0 = Spline.from_data(1, 1.2, np.linspace(0.8, 0.0, 21))
    natoms = 9
    splines = [[s0, p0] for _ in range(natoms)]
    rng = np.random.default_rng(614)
    relpos = rng.uniform(0.05, 0.95, size=(natoms, 3))

    for xp in ([np] if (world.size > 1 and not cupy_is_fake
                        and not GPU_AWARE_MPI) else [np, cp]):
        comm = (CuPyMPI(world) if (xp is not np and not GPU_AWARE_MPI)
                else world)
        pw = PWDesc(
            ecut=9.0, cell=[6.0, 6.2, 6.4], kpt=kpt, dtype=dtype, comm=comm)
        atomdist = AtomDistribution(
            [a % comm.size for a in range(natoms)], comm)
        acf = pw.atom_centered_functions(
            splines, relpos, atomdist=atomdist, save_memory=True, xp=xp)
        psi = pw.empty(7, xp=xp)
        psi.randomize(seed=615)
        P_ani = acf.integrate(psi)

        # Unblocked reference
        st_ref = acf.stress_contribution(psi, P_ani)
        lfc = acf._lfc
        if xp is np and lfc._sep_idx_c is not None:
            assert lfc._sep_idx_c[0].dtype == np.int16
        assert not hasattr(lfc, '_sep_emi_buf')

        # Force atom-blocked stress with tight window & win_nx cap
        with monkeypatch.context() as mp:
            mp.setattr(pwacf_mod, '_ATOM_WINDOW_MAX_BYTES', 2048)
            mp.setattr(pwacf_mod, '_ATOM_GPU_WINDOW_MAX_BYTES', 2048)
            lfc._tiles_cache.clear()
            assert lfc._use_atom_blocking(7, stress=True) is True
            st_blk = acf.stress_contribution(psi, P_ani)
            np.testing.assert_allclose(
                as_np(st_blk), as_np(st_ref), rtol=1e-12, atol=1e-12)


def test_precondition_scale1_cache_and_noncollinear_force_parity():
    if world.size > 1:
        return
    # 1) Precondition analytical parity & no scale=2.0 cache duplication
    for dtype in (float, complex, np.complex64):
        kpt = [0.0, 0.0, 0.0] if dtype is float else [0.12, -0.08, 0.05]
        pw_cpu = PWDesc(ecut=9.0, cell=[5.5, 5.5, 5.5], kpt=kpt, dtype=dtype)
        psi_cpu = pw_cpu.empty(4)
        psi_cpu.randomize(seed=616)
        res_cpu = pw_cpu.empty(4)
        res_cpu.randomize(seed=617)
        out_cpu = pw_cpu.empty(4)
        ekin_n = precondition(psi_cpu, res_cpu, out_cpu)
        assert len(pw_cpu._ekin_xp_cache) == 0

        x = (2.0 / 3.0) * pw_cpu.ekin_G[None, :] / ekin_n[:, None]
        a = 27.0 + x * (18.0 + x * (12.0 + x * 8.0))
        expected = (-4.0 / 3.0 / ekin_n[:, None] * a / (a + 16.0 * x**4)
                    * res_cpu.data)
        tol = 1e-5 if dtype == np.complex64 else 1e-12
        np.testing.assert_allclose(out_cpu.data, expected, rtol=tol, atol=tol)

        pw_gpu = PWDesc(ecut=9.0, cell=[5.5, 5.5, 5.5], kpt=kpt, dtype=dtype)
        psi_gpu = pw_gpu.from_data(cp.asarray(psi_cpu.data))
        res_gpu = pw_gpu.from_data(cp.asarray(res_cpu.data))
        out_gpu = pw_gpu.empty(4, xp=cp)
        precondition(psi_gpu, res_gpu, out_gpu)
        assert all(key[2] == 1.0 for key in pw_gpu._ekin_xp_cache)
        np.testing.assert_allclose(
            as_np(out_gpu.data), expected, rtol=tol, atol=tol)

    # 2) Noncollinear force contribution parity + shared _P_work_cache
    pw1 = PWDesc(ecut=8.0, cell=[5.0, 5.0, 5.0], kpt=[0.1, 0.2, -0.1],
                 dtype=complex)
    pw2 = PWDesc(ecut=8.0, cell=[5.0, 5.0, 5.0], kpt=[-0.15, 0.05, 0.2],
                 dtype=complex)
    setups = Setups([1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution([0], serial_comm)
    relpos = np.array([[0.3, 0.2, 0.4]])
    psi1 = pw1.empty((3, 2))
    psi1.randomize(seed=618)
    psi2 = pw2.empty((3, 2))
    psi2.randomize(seed=619)

    wfs1 = PWFDWaveFunctions(
        psi1, spin=0, q=0, k=0, setups=setups, relpos_ac=relpos,
        atomdist=atomdist, domain_band_comm=serial_comm, ncomponents=4)
    wfs2 = PWFDWaveFunctions(
        psi2, spin=0, q=1, k=1, setups=setups, relpos_ac=relpos,
        atomdist=atomdist, domain_band_comm=serial_comm, ncomponents=4)
    assert '_P_work_ani' not in wfs1.__dict__
    work1 = wfs1._get_P_work_ani(wfs1.P_ani)
    work2 = wfs2._get_P_work_ani(wfs2.P_ani)
    assert work1 is work2
    assert work1 is not wfs1.P_ani and work1.data is not wfs1.P_ani.data
    assert len(wf_mod._P_work_cache) <= wf_mod._P_WORK_MAX_ENTRIES

    rng = np.random.default_rng(620)
    ni = setups[0].ni
    dH_0 = rng.normal(size=(4, ni, ni)) * 0.15
    dH_0 = 0.5 * (dH_0 + np.swapaxes(dH_0, 1, 2))
    dH_asii = {0: dH_0}
    wfs1.eig_n = np.array([-0.6, -0.25, 0.15])
    wfs1._occ_n = np.array([1.0, 0.8, 0.2])
    F_cpu = np.zeros((1, 3))
    wfs1._non_collinear_force_contribution(dH_asii, wfs1.myocc_n, F_cpu)

    # Explicit reference without einsum optimization shortcuts
    F_nsvi = wfs1.pt_aiX.derivative(psi1)[0].conj()
    P_nsi = wfs1.P_ani[0]
    dH_ssii = np.empty((2, 2, ni, ni), dtype=complex)
    dH_ssii[0, 0] = dH_0[0] + dH_0[3]
    dH_ssii[0, 1] = dH_0[1] - 1j * dH_0[2]
    dH_ssii[1, 0] = dH_0[1] + 1j * dH_0[2]
    dH_ssii[1, 1] = dH_0[0] - dH_0[3]
    F_ref = np.zeros(3)
    for n in range(3):
        for s in range(2):
            for t in range(2):
                F_ref += wfs1.myocc_n[n] * (
                    F_nsvi[n, s] @ dH_ssii[s, t] @ P_nsi[n, t]).real
        for s in range(2):
            F_ref -= wfs1.myocc_n[n] * wfs1.eig_n[n] * (
                F_nsvi[n, s] @ setups[0].dO_ii @ P_nsi[n, s]).real
    F_ref *= 2.0
    np.testing.assert_allclose(F_cpu[0], F_ref, rtol=1e-12, atol=1e-12)

    psi1_gpu = pw1.from_data(cp.asarray(psi1.data))
    wfs1_gpu = PWFDWaveFunctions(
        psi1_gpu, spin=0, q=0, k=0, setups=setups, relpos_ac=relpos,
        atomdist=atomdist, domain_band_comm=serial_comm, ncomponents=4)
    wfs1_gpu.eig_n = wfs1.eig_n.copy()
    wfs1_gpu._occ_n = wfs1._occ_n.copy()
    F_gpu = cp.zeros((1, 3))
    wfs1_gpu._non_collinear_force_contribution(
        {0: cp.asarray(dH_0)}, cp.asarray(wfs1_gpu.myocc_n), F_gpu)
    np.testing.assert_allclose(as_np(F_gpu)[0], F_ref, rtol=1e-12, atol=1e-12)


def test_ug_transformer_and_fd_ham_mixed_dtype_parity(monkeypatch):
    """Mixed-dtype UGDesc.transformer and FDHamiltonian destination guards."""
    import gpaw.new.fd.hamiltonian as fd_ham_mod
    from gpaw.new.fd.hamiltonian import FDHamiltonian

    coarse = UGDesc(
        cell=[4.5, 4.5, 4.5], size=(8, 8, 8), dtype=float, comm=serial_comm)
    fine = coarse.new(size=(16, 16, 16))
    in_f64 = coarse.empty(3, xp=cp)
    in_f64.randomize(seed=621)
    in_f32 = coarse.new(dtype=np.float32).from_data(
        in_f64.data.astype(np.float32))

    tr = coarse.transformer(fine, xp=cp)
    out_f64 = fine.empty(3, xp=cp)
    out_f64_f32 = fine.new(dtype=np.float32).empty(3, xp=cp)
    tr(in_f64, out=out_f64)
    tr(in_f64, out=out_f64_f32)
    np.testing.assert_allclose(
        as_np(out_f64_f32.data), as_np(out_f64.data), rtol=1e-5, atol=1e-5)

    out_f32_f64 = fine.empty(3, xp=cp)
    out_f32_f32 = fine.new(dtype=np.float32).empty(3, xp=cp)
    tr(in_f32, out=out_f32_f64)
    tr(in_f32, out=out_f32_f32)
    np.testing.assert_allclose(
        as_np(out_f32_f64.data), as_np(out_f64.data), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        as_np(out_f32_f32.data), as_np(out_f64.data), rtol=1e-5, atol=1e-5)

    in_c128 = coarse.new(dtype=complex).empty(2, xp=cp)
    in_c128.randomize(seed=622)
    with pytest.raises(TypeError):
        tr(in_c128)

    for grid_dtype, out_dtype in [
        (float, np.float32),
        (complex, np.complex64),
    ]:
        fd_grid = UGDesc(
            cell=[4.5, 4.5, 4.5], size=(10, 10, 10),
            dtype=grid_dtype, comm=serial_comm)
        ham = FDHamiltonian(fd_grid, xp=cp)
        vt = fd_grid.new(dtype=float).zeros(xp=cp)
        vt.data[:] = 0.35
        psi = fd_grid.empty(2, xp=cp)
        psi.randomize(seed=623)
        fd_out_sp = fd_grid.new(dtype=out_dtype).zeros(2, xp=cp)

        class _ZeroKin:
            xp = cp
            dtype = fd_grid.dtype

            def __call__(self, in_arr, out_arr):
                out_arr.data[:] = 0.0

        monkeypatch.setattr(ham, 'kin', _ZeroKin())
        monkeypatch.setattr(fd_ham_mod, 'cupy_is_fake', False)
        monkeypatch.setattr(cp, 'RawKernel', object(), raising=False)
        called = []
        monkeypatch.setattr(
            fd_ham_mod, '_get_gpu_fd_vt_kernel',
            lambda *a, **kw: called.append(a))

        ham.apply_local_potential(vt, psi, fd_out_sp)
        assert called == []
        np.testing.assert_allclose(
            as_np(fd_out_sp.data),
            as_np(psi.data * vt.data),
            rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_pw_paste_noncontig_and_spinor_block_diag_gpu():
    """PWDesc.paste (non-contiguous GPU) and 3D spinor block_diag_multiply."""
    if world.size > 1:
        return
    from gpaw.core.atom_arrays import AtomArraysLayout

    grid = UGDesc(cell=[4.5, 4.5, 4.5], size=(10, 10, 10), dtype=complex,
                  comm=serial_comm)
    pw = PWDesc(ecut=10.0, cell=grid.cell_cv, kpt=[0.1, 0.0, 0.0],
                dtype=complex, comm=serial_comm)
    rng = np.random.default_rng(624)
    nG = pw.myshape[0]
    buf = cp.asarray(
        rng.normal(size=(3, 4, nG)) + 1j * rng.normal(size=(3, 4, nG)))
    noncontig = buf[:, :1, :].reshape((3, nG))
    assert not noncontig.flags.c_contiguous

    arr_gpu = cp.empty((3, *grid.size_c), dtype=complex)
    pw.paste(noncontig, arr_gpu, grid.size_c)
    arr_ref = cp.empty((3, *grid.size_c), dtype=complex)
    pw.paste(cp.ascontiguousarray(noncontig), arr_ref, grid.size_c)
    np.testing.assert_allclose(as_np(arr_gpu), as_np(arr_ref), atol=1e-13)

    # 3D spinor P_ani (nb, 2, nI) block_diag_multiply parity
    setups = Setups([1, 1], 'paw', {}, 'LDA', world=serial_comm, filter=None)
    atomdist = AtomDistribution([0, 0], serial_comm)
    p_layout = AtomArraysLayout([s.ni for s in setups], atomdist,
                                dtype=complex, xp=np)
    dS_layout = AtomArraysLayout([(s.ni, s.ni) for s in setups], atomdist,
                                 dtype=float, xp=np)
    P_cpu = p_layout.empty((4, 2))
    P_cpu.data[:] = (rng.normal(size=P_cpu.data.shape) +
                     1j * rng.normal(size=P_cpu.data.shape))
    dS_cpu = dS_layout.empty()
    dS_cpu.data[:] = rng.normal(size=dS_cpu.data.shape)
    out_cpu = P_cpu.new()
    P_cpu.block_diag_multiply(dS_cpu, out_ani=out_cpu)

    P_gpu = P_cpu.to_xp(cp)
    dS_gpu = dS_cpu.to_xp(cp)
    out_gpu = P_gpu.new()
    P_gpu.block_diag_multiply(dS_gpu, out_ani=out_gpu)
    np.testing.assert_allclose(as_np(out_gpu.data), out_cpu.data, atol=1e-12)
