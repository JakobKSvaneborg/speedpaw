import numpy as np
import pytest
from ase.build import bulk

import gpaw.cgpaw as cgpaw
import gpaw.core.matrix as matrix_mod
import gpaw.core.pwacf as pwacf_mod
import gpaw.new.builder as builder_mod
from gpaw import GPAW, PW
from gpaw.core import PWDesc
from gpaw.core.atom_arrays import AtomDistribution
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cupy as cp
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import world
from gpaw.new.builder import _choose_band_parallelization
from gpaw.new.pw.bloechl_poisson import BloechlPAWPoissonSolver
from gpaw.new.pw.poisson import PWPoissonSolver
from gpaw.new.pwfd.ppcg import _align_pw_blocksize
from gpaw.spline import Spline


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('use_cpupy', [False, True])
def test_pwlfc_atom_blocked_and_separable_phase_parity(
        monkeypatch, dtype, use_cpupy):
    xp = cp if use_cpupy else np
    comm = CuPyMPI(world) if use_cpupy else world
    kpt = [0.15, -0.25, 0.1] if dtype is complex else None
    pw = PWDesc(ecut=14.0, cell=[6.0, 6.5, 7.0], kpt=kpt,
                dtype=dtype, comm=comm)

    s0 = Spline.from_data(0, 1.4, np.linspace(1.0, 0.0, 25))
    p0 = Spline.from_data(1, 1.3, np.linspace(0.8, 0.0, 25))
    d0 = Spline.from_data(2, 1.2, np.linspace(0.6, 0.0, 25))
    natoms = 6
    splines = [[s0, p0, d0] if a % 2 == 0 else [s0, p0]
               for a in range(natoms)]
    rng = np.random.default_rng(42)
    relpos = rng.uniform(0.05, 0.95, size=(natoms, 3))
    # Deliberately non-contiguous rank ownership across MPI ranks
    ranks = np.array([(a * 3 + 1) % comm.size for a in range(natoms)])
    atomdist = AtomDistribution(ranks, comm)

    acf_ref = pw.atom_centered_functions(
        splines, relpos, atomdist=atomdist, xp=xp, save_memory=False)
    acf_ref._lazy_init()

    # Reference outputs (fast path)
    psi = pw.empty((3, 2), xp=xp)
    psi_np = rng.normal(size=psi.data.shape)
    if np.issubdtype(psi.data.dtype, np.complexfloating):
        psi_np = psi_np + 1j * rng.normal(size=psi.data.shape)
    psi.data[:] = xp.asarray(psi_np)

    P_ref = acf_ref.integrate(psi)
    P_add_ref = P_ref.new()
    P_add_ref.data[:] = xp.asarray(
        rng.normal(size=P_ref.data.shape) if dtype is float
        else (rng.normal(size=P_ref.data.shape) +
              1j * rng.normal(size=P_ref.data.shape)))
    P_add_init = P_add_ref.data.copy()
    acf_ref.integrate(psi, out=P_add_ref, add_to=True)

    dP_ref = acf_ref.derivative(psi)

    out_ref = pw.zeros((3, 2), xp=xp)
    acf_ref.add_to(out_ref, P_ref)

    psi_1d = pw.zeros(xp=xp)
    acf_ref.add_to(psi_1d, 0.75)

    stress_ref = acf_ref.stress_contribution(psi, P_ref)

    # Atom-blocked + separable 1D phase path (low thresholds via monkeypatch)
    monkeypatch.setattr(pwacf_mod, '_ATOM_BLOCK_NI_THRESHOLD', 1)
    monkeypatch.setattr(pwacf_mod, '_ATOM_TILE_MAX_NI', 7)
    monkeypatch.setattr(pwacf_mod, '_ATOM_WINDOW_MAX_BYTES', 256)
    monkeypatch.setattr(pwacf_mod, '_EMIGR_MAX_BYTES', 1)

    acf_blk = pw.atom_centered_functions(
        splines, relpos, atomdist=atomdist, xp=xp, save_memory=False)
    acf_blk._lazy_init()
    assert acf_blk._lfc.emiGR_Ga is None

    P_blk = acf_blk.integrate(psi)
    assert xp.allclose(P_blk.data, P_ref.data, atol=1e-11, rtol=1e-11)

    P_add_blk = P_add_ref.new()
    P_add_blk.data[:] = P_add_init
    acf_blk.integrate(psi, out=P_add_blk, add_to=True)
    assert xp.allclose(P_add_blk.data, P_add_ref.data, atol=1e-11, rtol=1e-11)

    dP_blk = acf_blk.derivative(psi)
    assert xp.allclose(dP_blk.data, dP_ref.data, atol=1e-11, rtol=1e-11)

    out_blk = pw.zeros((3, 2), xp=xp)
    acf_blk.add_to(out_blk, P_blk)
    assert xp.allclose(out_blk.data, out_ref.data, atol=1e-11, rtol=1e-11)

    psi_1d_blk = pw.zeros(xp=xp)
    acf_blk.add_to(psi_1d_blk, 0.75)
    assert xp.allclose(psi_1d_blk.data, psi_1d.data, atol=1e-11, rtol=1e-11)

    stress_blk = acf_blk.stress_contribution(psi, P_blk)
    assert xp.allclose(stress_blk, stress_ref, atol=1e-11, rtol=1e-11)


def test_pwlfc_emigr_global_lru_bound(monkeypatch):
    monkeypatch.setattr(pwacf_mod, '_EMIGR_GLOBAL_MAX_BYTES', 4096)
    s = Spline.from_data(0, 1.5, np.linspace(1.0, 0.0, 25))
    pos = np.array([[0.25, 0.25, 0.25], [0.75, 0.5, 0.25]])
    acfs = []
    for k in range(8):
        pwk = PWDesc(ecut=6.0, cell=[4.0, 4.0, 4.0],
                     kpt=[0.05 * k, 0.1, 0.0])
        acf = pwk.atom_centered_functions([[s], [s]], pos, save_memory=False)
        acf._lazy_init()
        acfs.append(acf)
    assert pwacf_mod._emigr_global_bytes <= 4096
    # Verify any evicted instance still integrates cleanly via separable 1D
    evicted = [a for a in acfs if a._lfc.emiGR_Ga is None]
    assert len(evicted) >= 1
    for acf in acfs:
        arr = acf.pw.zeros(2)
        arr.data[:, 0] = 1.0
        out = acf.integrate(arr)
        assert np.all(np.isfinite(out.data))


def test_streaming_gpw_write_read_roundtrip(in_tmp_dir):
    atoms = bulk('Si', 'diamond', a=5.431)
    parallel = {'band': 2} if world.size >= 2 else {}
    calc = GPAW(
        mode=PW(240),
        xc='LDA',
        nbands=8,
        kpts=(2, 1, 1),
        eigensolver={'name': 'ppcg', 'niter': 2},
        convergence={'energy': 1e-6, 'eigenstates': 1e-7},
        parallel=parallel,
        communicator=world,
        txt=None,
    )
    si = atoms.copy()
    si.calc = calc
    e_ref = si.get_potential_energy()

    # Check sliced gather_wave_function_coefficients against full gather
    wfs0 = calc.dft.ibzwfs._wfs_u[0]
    full_coef = wfs0.gather_wave_function_coefficients()
    sub_coef = wfs0.gather_wave_function_coefficients(2, 6)
    if wfs0.domain_band_comm.rank == 0:
        assert full_coef is not None and sub_coef is not None
        assert np.allclose(sub_coef, full_coef[2:6], atol=1e-13)

    gpw_path = 'stream_test.gpw'
    calc.write(gpw_path, mode='all')
    world.barrier()

    # Multi-chunk streaming (B_io=3 < nbands=8) must be byte-for-byte identical
    import gpaw.new.ibzwfs as ibzwfs_mod
    old_chunk = ibzwfs_mod._GPW_IO_BAND_CHUNK
    try:
        ibzwfs_mod._GPW_IO_BAND_CHUNK = 3
        gpw_chunk_path = 'stream_test_chunk3.gpw'
        calc.write(gpw_chunk_path, mode='all')
    finally:
        ibzwfs_mod._GPW_IO_BAND_CHUNK = old_chunk
    world.barrier()
    if world.rank == 0:
        with open(gpw_path, 'rb') as f1, open(gpw_chunk_path, 'rb') as f2:
            assert f1.read() == f2.read()
    world.barrier()

    calc2 = GPAW(gpw_path, communicator=world, txt=None)
    eigs1 = calc.dft.ibzwfs.get_all_eigs(broadcast=True)
    eigs2 = calc2.dft.ibzwfs.get_all_eigs(broadcast=True)
    assert np.allclose(eigs1, eigs2, atol=1e-10)

    for w1, w2 in zip(calc.dft.ibzwfs, calc2.dft.ibzwfs):
        p1 = w1.P_ani.gathergather()
        p2 = w2.P_ani.gathergather()
        if p1 is not None and p2 is not None:
            assert np.allclose(p1.data, p2.data, atol=1e-10)

    e_read = calc2.get_potential_energy()
    assert e_read == pytest.approx(e_ref, abs=1e-8)


def test_blacs_native_davidson_and_limit_b():
    atoms = bulk('Si', 'diamond', a=5.431)
    # Reference PPCG
    calc_ref = GPAW(
        mode=PW(220),
        xc='LDA',
        nbands=8,
        kpts=(1, 1, 1),
        eigensolver={'name': 'ppcg', 'niter': 3},
        convergence={'energy': 1e-6, 'eigenstates': 1e-7},
        communicator=world,
        txt=None,
    )
    a_ref = atoms.copy()
    a_ref.calc = calc_ref
    e_ref = a_ref.get_potential_energy()

    # BLACS-native Davidson on 2x2 grid when world.size >= 4
    es_params = {'name': 'davidson', 'niter': 2}
    parallel_dav = {}
    if world.size >= 4:
        parallel_dav = {'band': 2, 'sl_diagonalize': (2, 2, 2)}
    calc_dav = GPAW(
        mode=PW(220),
        xc='LDA',
        nbands=8,
        kpts=(1, 1, 1),
        eigensolver=es_params,
        convergence={'energy': 1e-6, 'eigenstates': 1e-7},
        parallel=parallel_dav,
        communicator=world,
        txt=None,
    )
    a_dav = atoms.copy()
    a_dav.calc = calc_dav
    e_dav = a_dav.get_potential_energy()
    assert e_dav == pytest.approx(e_ref, abs=1e-6)
    if world.size >= 4:
        assert calc_dav.dft.scf_loop.eigensolver._blacs_native is True


def test_multi_gpu_pinned_scalapack_and_cholesky_safety(monkeypatch):
    # Force multi-GPU pinned-host 2D ScaLAPACK fallback at M=16 on MPI-4
    monkeypatch.setattr(matrix_mod, '_MULTI_GPU_SCALAPACK_MIN_M', 16)
    monkeypatch.setattr(matrix_mod, '_MULTI_GPU_SCALAPACK_MIN_RANKS', 4)

    M = 16
    rng = np.random.default_rng(7)
    A = rng.normal(size=(M, M))
    H_np = 0.5 * (A + A.T)
    B = rng.normal(size=(M, M))
    S_np = B @ B.T + 0.5 * np.eye(M)

    comm_gpu = CuPyMPI(world)
    H_cpu = Matrix(M, M, dtype=float, dist=(world, world.size, 1), xp=np)
    S_cpu = Matrix(M, M, dtype=float, dist=(world, world.size, 1), xp=np)
    H_cpu.scatter_from(Matrix(M, M, data=H_np.copy())
                       if world.rank == 0 else None)
    S_cpu.scatter_from(Matrix(M, M, data=S_np.copy())
                       if world.rank == 0 else None)

    H_gpu = Matrix(M, M, dtype=float, dist=(comm_gpu, comm_gpu.size, 1),
                   data=cp.asarray(H_cpu.data.copy()), xp=cp)
    S_gpu = Matrix(M, M, dtype=float, dist=(comm_gpu, comm_gpu.size, 1),
                   data=cp.asarray(S_cpu.data.copy()), xp=cp)

    eig_cpu = H_cpu.eigh(S_cpu.copy(), limit=8)
    eig_gpu = H_gpu.eigh(S_gpu.copy(), limit=8)
    assert np.allclose(as_np(eig_gpu), eig_cpu, atol=1e-11)

    S_cpu.invcholesky()
    S_gpu.invcholesky()
    S_cpu_g = S_cpu.gather()
    S_gpu_g = S_gpu.gather()
    if world.rank == 0:
        assert np.allclose(as_np(S_gpu_g.data), S_cpu_g.data, atol=1e-11)

    # Non-positive-definite S on GPU must raise LinAlgError
    if world.rank == 0:
        S_bad = Matrix(4, 4, dtype=float, data=cp.asarray(-np.eye(4)), xp=cp)
        with pytest.raises(np.linalg.LinAlgError):
            S_bad.invcholesky()


def test_matrix_eighl_edge_cases_and_c_blacs():
    M = 8
    rng = np.random.default_rng(11)
    A = rng.normal(size=(M, M))
    H_np = 0.5 * (A + A.T)
    B = rng.normal(size=(M, M))
    S_np = B @ B.T + np.eye(M)
    L_ref = np.linalg.inv(np.linalg.cholesky(S_np))

    # Non-contiguous Fortran-ordered H and L in Matrix.eighl
    H_f = Matrix(M, M, dtype=float, data=np.asfortranarray(H_np))
    L_f = Matrix(M, M, dtype=float, data=np.asfortranarray(L_ref))
    eig_f = H_f.eighl(L_f, n_vecs=4)

    H_c = Matrix(M, M, dtype=float, data=H_np.copy())
    L_c = Matrix(M, M, dtype=float, data=L_ref.copy())
    eig_c = H_c.eighl(L_c, n_vecs=4)
    assert np.allclose(eig_f, eig_c, atol=1e-12)
    assert np.allclose(H_f.data[:, :4], H_c.data[:, :4], atol=1e-11)

    # r*c < comm.size in BLACS Matrix.eighl with n_vecs < M must not deadlock
    if world.size >= 4 and matrix_mod.HAS_SCALAPACK:
        H_bl = Matrix(M, M, dtype=float, dist=(world, 2, 1, 2, 2))
        L_bl = Matrix(M, M, dtype=float, dist=(world, 2, 1, 2, 2))
        H_bl.scatter_from(
            Matrix(M, M, dtype=float, data=H_np.copy())
            if world.rank == 0 else None)
        L_bl.scatter_from(L_c if world.rank == 0 else None)
        eig_bl = H_bl.eighl(L_bl, n_vecs=4)
        assert np.allclose(eig_bl, eig_c, atol=1e-11)

    # Empty n=0 guard in c/blacs.cpp
    if world.size >= 2 and matrix_mod.HAS_SCALAPACK:
        desc0 = np.array([1, -1, 0, 0, 1, 1, 0, 0, 1], np.intc)
        empty = np.empty((0, 0), dtype=float)
        w0 = np.empty(0, dtype=float)
        assert cgpaw.scalapack_diagonalize_dc(
            empty, desc0, 'U', empty, w0) == 0
        assert cgpaw.scalapack_general_diagonalize_dc(
            empty, desc0, 'U', empty, empty, w0) == 0


def test_ppcg_align_pw_blocksize_no_cliff():
    assert _align_pw_blocksize(32, 128, 512) == 128
    # S > 128 chooses clean divisors without dropping to unaligned 32
    b129 = _align_pw_blocksize(32, 129, 512)
    assert 129 % b129 == 0 and b129 == 43
    b144 = _align_pw_blocksize(32, 144, 512)
    assert 144 % b144 == 0 and b144 >= 32
    b192 = _align_pw_blocksize(32, 192, 512)
    assert 192 % b192 == 0 and b192 >= 32
    b256 = _align_pw_blocksize(32, 256, 512)
    assert 256 % b256 == 0 and b256 >= 32
    # Prime S > 128 falls back cleanly to target
    assert _align_pw_blocksize(32, 131, 512) == 32


def test_builder_lcao_band_split_and_memory_headroom(monkeypatch):
    # LCAO unlocks band_comm > 1 when nao >= 2000, stays 1 for nao < 2000
    assert _choose_band_parallelization(
        16, 1200, (64, 64, 64), 'lcao', nao=1500) == 1
    assert _choose_band_parallelization(
        16, 1200, (64, 64, 64), 'lcao', nao=2400) > 1

    # Invalid domain = navail // b (subgrid < 1 on size_c) is rejected
    b_tiny = _choose_band_parallelization(
        64, 32, (4, 4, 4), 'pw')
    if b_tiny > 1:
        from gpaw.old.domain import decompose_domain
        parsize = decompose_domain((4, 4, 4), 64 // b_tiny)
        assert (np.array([4, 4, 4]) >= np.array(parsize)).all()

    # Memory-headroom awareness avoids OOM at domain=1, band=1 on dense-k
    monkeypatch.setattr(builder_mod, 'compiled_with_sl', lambda: True)
    monkeypatch.setattr(
        builder_mod, '_available_rank_memory_bytes',
        lambda xp, comm: 64 * 1024**2)

    class _FakeComm:
        def __init__(self, size):
            self.size = size
            self.rank = 0

        def min_scalar(self, v):
            return v

        def new_communicator(self, ranks):
            return _FakeComm(len(ranks))

    fake_comm = _FakeComm(16)
    comms = builder_mod.create_communicators(
        fake_comm, nibzkpts=16, xp=np,
        nbands=512, size_c=(48, 48, 48), mode='pw')
    assert comms['k'].size < 16
    assert comms['d'].size * comms['b'].size > 1


@pytest.mark.parametrize('use_cpupy', [False, True])
def test_bloechl_poisson_vectorized_parity(use_cpupy):
    xp = cp if use_cpupy else np
    comm = CuPyMPI(world) if use_cpupy else world
    pw = PWDesc(ecut=12.0, cell=[7.0, 7.5, 8.0], comm=comm)
    relpos_ac = np.array([
        [0.15, 0.25, 0.30],
        [0.55, 0.45, 0.60],
        [0.80, 0.70, 0.20],
    ])
    atomdist = AtomDistribution([a % comm.size for a in range(3)], comm)
    ps = PWPoissonSolver(pw)
    solver = BloechlPAWPoissonSolver(
        pw, [0.35, 0.40, 0.35], ps, relpos_ac, atomdist, xp=xp)

    Q_aL = solver.ghat_aLg.empty()
    rng = np.random.default_rng(123)
    q_np = rng.normal(size=Q_aL.data.shape)
    Q_aL.data[:] = xp.asarray(q_np)

    e_vec, dV_vec = solver.pair_pot_correction(Q_aL)

    # Explicit reference loop over solver._v_aaLL
    Q_all = Q_aL.to_cpu().gather(broadcast=True)
    dV_ref = Q_all.new()
    dV_ref.data[:] = 0.0
    e_ref = 0.0
    for (a1, a2), v_LL in solver._v_aaLL.items():
        vQ2_L = v_LL @ Q_all[a2]
        dV_ref[a1] += vQ2_L / 2
        dV_ref[a2] += Q_all[a1] @ v_LL / 2
        e_ref -= float(Q_all[a1] @ vQ2_L)
    e_ref *= -0.5

    assert e_vec == pytest.approx(e_ref, abs=1e-12)
    assert np.allclose(dV_vec.data, dV_ref.data, atol=1e-12)


def test_pwlfc_atom_blocking_consistent_across_ranks_critical1(monkeypatch):
    """PWLFC atom-blocking & tile caps must match across uneven nG ranks."""
    pw = PWDesc(ecut=10.0, cell=[6.0, 6.2, 6.4], dtype=complex, comm=world)
    s0 = Spline.from_data(0, 1.3, np.linspace(1.0, 0.0, 21))
    p0 = Spline.from_data(1, 1.2, np.linspace(0.8, 0.0, 21))
    splines = [[s0, p0] for _ in range(4)]
    relpos = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.3, 0.2],
        [0.2, 0.8, 0.7],
    ])
    atomdist = AtomDistribution([a % world.size for a in range(4)], world)
    acf = pw.atom_centered_functions(splines, relpos, atomdist=atomdist)
    acf._lazy_init()
    lfc = acf._lfc

    # Lower threshold so maxmysize exceeds window even when trailing rank has 0
    monkeypatch.setattr(pwacf_mod, '_ATOM_WINDOW_MAX_BYTES', 512)
    dec_arr = np.empty(world.size, dtype=int)
    world.all_gather(np.array([int(lfc._use_atom_blocking(1))], dtype=int),
                     dec_arr)
    cap_arr = np.empty(world.size, dtype=int)
    world.all_gather(
        np.array([int(lfc._tile_cap_nI(stress=True))], dtype=int), cap_arr)
    assert len(set(dec_arr.tolist())) == 1
    assert len(set(cap_arr.tolist())) == 1

    # Also simulate empty trailing rank directly (Y_GL rows = 0) with maxmysize
    orig_Y = lfc.Y_GL
    lfc.Y_GL = orig_Y[:0]
    try:
        assert lfc._use_atom_blocking(1) == bool(dec_arr[0])
        assert lfc._tile_cap_nI(stress=True) == int(cap_arr[0])
    finally:
        lfc.Y_GL = orig_Y


def test_cupy_distribution_shape_and_nested_unwrap_critical2():
    """CuPyDistribution col > 0 has 0 columns and unwraps nested CuPyMPI."""
    c_nested = CuPyMPI(CuPyMPI(world))
    assert matrix_mod._unwrap_cpu_comm(c_nested) is world

    cols = max(2, world.size)
    fake_c = type('_Comm', (), {'rank': 0, 'size': cols})()
    d0 = matrix_mod.CuPyDistribution(8, 8, fake_c, 1, cols, 8, 8)
    assert d0.shape == (8, 8)

    fake_c1 = type('_Comm', (), {'rank': 1, 'size': cols})()
    d1 = matrix_mod.CuPyDistribution(8, 8, fake_c1, 1, cols, 8, 8)
    assert d1.shape == (8, 0)
    if world.size >= 2:
        real_d = matrix_mod.CuPyDistribution(8, 8, world, 1, world.size, 8, 8)
        assert real_d.to_xp(np).shape == (8, 8 if world.rank == 0 else 0)


def test_cupympi_gather_waitall_and_new_comm_high7():
    """Verify CuPyMPI gather(b=None), new_communicator, waitall, reductions."""
    import math
    from gpaw.gpu import cupy_is_fake
    from gpaw.new.c import GPU_ENABLED

    c = CuPyMPI(world)
    if world.rank == 0:
        b_out = np.empty(world.size, dtype=float)
        c.gather(np.array([0.0]), 0, b_out)
        np.testing.assert_allclose(b_out, np.arange(world.size, dtype=float))
    else:
        c.gather(np.array([float(world.rank)]), 0)

    sub = c.new_communicator([0])
    if world.rank == 0:
        assert isinstance(sub, CuPyMPI)
    else:
        assert sub is None

    c.waitall([])
    assert bool(c.testall([]))

    if (not GPU_ENABLED) and cupy_is_fake:
        arr_min = cp.array([float(world.rank + 1)])
        c.min(arr_min, root=-1)
        assert float(as_np(arr_min)[0]) == pytest.approx(1.0)

        arr_prod = cp.array([float(world.rank + 1)])
        c.product(arr_prod, root=-1)
        assert float(as_np(arr_prod)[0]) == pytest.approx(
            float(math.factorial(world.size)))


def test_distribute_occupation_numbers_empty_bands_medium12():
    """distribute_occupation_numbers handles nbands==0 / f_Un=None cleanly."""
    from gpaw.occupations import distribute_occupation_numbers
    from gpaw.old.band_descriptor import BandDescriptor

    bd = BandDescriptor(0)
    f_un = np.empty((1, 0), dtype=float)
    nu_r = np.ones(world.size, dtype=int)
    distribute_occupation_numbers(None, f_un, nu_r, bd, world)
    assert f_un.shape == (1, 0)


def test_part4_wave5a_matrix_mpi_builder_pwlfc_ppcg():
    """Verify Part-4 Wave-5A fixes across Matrix, MPI, PWLFC, and PPCG."""
    from gpaw.gpu import cupy as cp_mod
    from gpaw.gpu.mpi import copy_from_host_buffer
    from gpaw.mpi import serial_comm

    # 5A-3: CuPyDistribution all_data_on_rank_zero agrees on all ranks + str
    if world.size >= 2:
        d_blk = matrix_mod.CuPyDistribution(8, 8, world, 1, world.size, 8, 8)
        assert d_blk.all_data_on_rank_zero is True
        d_blk.to_xp(np)
        assert 'local=' in str(d_blk)

    # 5A-4 & 5A-5: Matrix.eigh(limit < M) and invcholesky guards on cpupy
    rng = np.random.default_rng(701)
    A = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    H_cpu = A + A.T.conj() + 10.0 * np.eye(6)
    H_cp = Matrix(6, 6, dtype=complex, xp=cp_mod)
    H_cp.data[:] = cp_mod.asarray(H_cpu)
    eigs_lim = H_cp.eigh(limit=3)
    assert len(eigs_lim) == 3
    np.testing.assert_allclose(
        as_np(eigs_lim), np.linalg.eigvalsh(H_cpu)[:3], atol=1e-12)

    S_bad = Matrix(2, 2, dtype=float, xp=cp_mod)
    S_bad.data[:] = cp_mod.asarray([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        S_bad.invcholesky()

    S_ok = Matrix(4, 4, dtype=complex, xp=cp_mod)
    S_ok.data[:] = cp_mod.asarray(H_cpu[:4, :4])
    S_ok.invcholesky()
    if np.issubdtype(S_ok.dtype, np.complexfloating):
        np.testing.assert_allclose(
            np.triu(as_np(S_ok.data), 1), 0.0, atol=1e-13)

    # 5A-2: copy_from_host_buffer handles non-contiguous strided slice
    dst_full = cp_mod.zeros((4, 4), dtype=float)
    dst_slice = dst_full[:, ::2]
    src_host = np.arange(8, dtype=float).reshape((4, 2))
    copy_from_host_buffer(dst_slice, src_host)
    np.testing.assert_allclose(as_np(dst_slice), src_host)

    # 5A-9: PWLFC copies spos_ac, handles nx==0, and 0D scalar stress
    pw = PWDesc(ecut=8.0, cell=[6.0, 6.0, 6.0], comm=serial_comm)
    s0 = Spline.from_data(0, 1.2, np.linspace(1.0, 0.0, 15))
    spos = np.array([[0.1, 0.2, 0.3]])
    lfc = pw.atom_centered_functions([[s0]], spos)
    lfc._lazy_init()
    spos[0, 0] += 0.25
    assert lfc._lfc._spos_ac[0, 0] == pytest.approx(0.1)

    empty_xG = pw.empty(0)
    assert lfc.integrate(empty_xG) is not None
    c_zero = lfc.derivative(empty_xG)
    assert c_zero is not None and len(c_zero) == 1

    psit_2 = pw.empty(2)
    psit_2.data[:] = 0.0
    psit_2.data[:, 0] = 1.0
    c_0d = {0: np.float64(1.0)}
    st = lfc.stress_contribution(psit_2, c_0d)
    assert np.all(np.isfinite(st))

    # 5A-11: ppcg allows max_blocksize > 128 when S > 128
    assert _align_pw_blocksize(256, 256, 256) == 256

    # 5B-7: LCAO memory estimate scales with nao^2, not n_gpts * nbands
    est_lcao = builder_mod._estimate_rank_memory_bytes(
        nibzkpts=16, kpt_size=1, domain_band=1, nbands=64,
        size_c=(100, 100, 100), mode='lcao', nao=80)
    assert est_lcao < 100 * 1024 * 1024


def test_phase9c_pw_single_precision_ked_and_matrix_fixes():
    """Verify C1/H1 add_ked/dot_product, C2 single PWLFC, H3/H4 Matrix."""
    from ase import Atoms
    from gpaw.core import UGDesc
    from gpaw.gpu import cupy_is_fake
    from gpaw.mpi import serial_comm
    from gpaw.new.xc import dot_product
    import gpaw.cgpaw as cgpaw

    # H3 & H4: serial Matrix.eigh(limit=k, S=None) and CuPyDistribution.simple
    rng = np.random.default_rng(909)
    A = rng.normal(size=(8, 8))
    H_sym = A + A.T
    H_mat = Matrix(8, 8, data=H_sym.copy(), xp=np)
    eigs_lim = H_mat.eigh(limit=3)
    assert len(eigs_lim) == 3
    np.testing.assert_allclose(eigs_lim, np.linalg.eigvalsh(H_sym)[:3],
                               atol=1e-12)
    np.testing.assert_allclose(
        H_mat.data[:3].conj() @ H_sym @ H_mat.data[:3].T,
        np.diag(eigs_lim), atol=1e-11)

    if world.size >= 2:
        d_col2 = matrix_mod.CuPyDistribution(8, 8, world, 1, world.size, 8, 8)
        assert d_col2.simple is False

    # C2: single-precision PW PWLFC expand works & C++ rejects wrong dtype
    atoms = Atoms('H2', positions=[[2.0, 2.0, 2.0], [2.0, 2.0, 2.8]],
                  cell=[4.5, 4.5, 5.3], pbc=True)
    pw32 = PWDesc(ecut=8.0, cell=atoms.cell, dtype=np.float32,
                  comm=serial_comm)
    s0 = Spline.from_data(0, 1.0, np.linspace(1.0, 0.0, 15))
    lfc32 = pw32.atom_centered_functions([[s0], [s0]],
                                         atoms.get_scaled_positions())
    lfc32._lazy_init()
    f32_GI = lfc32._lfc.expand(0, pw32.myshape[0])
    assert f32_GI.dtype == np.float32
    assert np.all(np.isfinite(f32_GI))
    with pytest.raises(TypeError):
        cgpaw.pwlfc_expand(
            np.ones((2, 1), dtype=np.float32),
            np.ones((2, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.ones(1, dtype=np.complex128),
            np.ones((2, 1), dtype=np.float64),
            np.zeros(1, dtype=np.intc),
            np.zeros(1, dtype=np.intc),
            np.zeros(1, dtype=np.intc),
            0,
            np.zeros((2, 1), dtype=np.complex64))

    # C1 & H1: add_ked & dot_product work under cpupy without CUDA driver
    if cupy_is_fake:
        pw_c = PWDesc(ecut=8.0, cell=[4.0, 4.0, 4.0], dtype=float,
                      comm=serial_comm)
        g_c = UGDesc(cell=[4.0, 4.0, 4.0], size=(8, 8, 8), comm=serial_comm)
        psit_c = pw_c.empty(2, xp=cp)
        psit_c.data[:] = 0.25 + 0.1j
        tau_pw = g_c.zeros(xp=cp)
        psit_c.add_ked(np.array([1.0, 0.5]), tau_pw)
        assert np.all(np.isfinite(as_np(tau_pw.data)))

        u_c = g_c.empty(2, xp=cp)
        u_c.data[:] = 0.5
        tau_ug = g_c.zeros(xp=cp)
        u_c.add_ked(np.array([1.0, 0.5]), tau_ug)
        assert np.all(np.isfinite(as_np(tau_ug.data)))

        a_vr = g_c.zeros(3, xp=cp)
        a_vr.data[:] = 2.0
        out_r = g_c.zeros(xp=cp)
        dot_product(a_vr, None, out_r)
        np.testing.assert_allclose(as_np(out_r.data), 12.0, atol=1e-13)
