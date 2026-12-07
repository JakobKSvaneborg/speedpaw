"""Wave 9A tests: CuPyMPI size-1 fast paths, hardened fast-32bit alltoallv,
distributed PW apply_mgga, CuPyFFTPlans plan caching, PPCG collective
elimination, and GPU/CPU diagonalization parity.
"""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from gpaw import GPAW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.arrays import XArray
from gpaw.core.matrix import Matrix
from gpaw.fftw import CuPyFFTPlans, clear_plan_cache
from gpaw.gpu import as_np, cupy as cp
from gpaw.gpu.diagonalization.diagonalizer import (CPUPYDiagonalizer,
                                                   DiagonalizerOptions)
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm, world
from gpaw.mpi4pywrapper import MPI4PYWrapper
from gpaw.new.pw.hamiltonian import PWHamiltonian


def test_cupy_mpi_size1_zero_copy_fast_paths(monkeypatch):
    """CuPyMPI(size=1) must stay device-only without host staging copies."""
    import gpaw.gpu.mpi as gmpi

    def _forbid(*args, **kwargs):
        raise AssertionError('Host staging must not be invoked for size == 1')

    monkeypatch.setattr(gmpi, 'copy_to_host_buffer', _forbid)
    monkeypatch.setattr(gmpi, 'copy_from_host_buffer', _forbid)
    monkeypatch.setattr(gmpi, 'get_pinned_staging_buffer', _forbid)

    sub = world.new_communicator([world.rank])
    comm = CuPyMPI(sub)
    assert comm.size == 1

    # Reduce ops & broadcast: in-place no-ops on GPU arrays
    arr = cp.asarray(np.arange(12, dtype=np.float64).reshape(3, 4))
    ref = arr.copy()
    comm.sum(arr)
    comm.max(arr)
    comm.min(arr)
    comm.product(arr)
    comm.broadcast(arr, 0)
    assert np.array_equal(as_np(arr), as_np(ref))

    # all_gather: same shape, leading-1 shape, and flat shape
    b_same = cp.zeros_like(arr)
    comm.all_gather(arr, b_same)
    assert np.array_equal(as_np(b_same), as_np(ref))

    b_lead1 = cp.zeros((1, 3, 4), dtype=np.float64)
    comm.all_gather(arr, b_lead1)
    assert np.array_equal(as_np(b_lead1[0]), as_np(ref))

    b_flat = cp.zeros((12,), dtype=np.float64)
    comm.all_gather(arr, b_flat)
    assert np.array_equal(as_np(b_flat), as_np(ref).ravel())

    # gather (including b=None) and scatter
    g_out = cp.zeros((1, 3, 4), dtype=np.float64)
    comm.gather(arr, 0, g_out)
    assert np.array_equal(as_np(g_out[0]), as_np(ref))
    comm.gather(arr, 0, None)

    s_out = cp.zeros((3, 4), dtype=np.float64)
    comm.scatter(g_out, s_out, 0)
    assert np.array_equal(as_np(s_out), as_np(ref))

    # alltoallv: distinct buffers, zero-count, aliased shifted slice
    src = cp.asarray(np.arange(10, dtype=np.complex128))
    dst = cp.zeros(10, dtype=np.complex128)
    comm.alltoallv(src, np.array([4]), np.array([2]),
                   dst, np.array([4]), np.array([5]))
    assert np.array_equal(
        as_np(dst[5:9]), np.arange(2, 6, dtype=np.complex128))

    # Zero-count no-op
    dst_before = as_np(dst).copy()
    comm.alltoallv(src, np.array([0]), np.array([10]),
                   dst, np.array([0]), np.array([10]))
    assert np.array_equal(as_np(dst), dst_before)

    # Aliased overlapping shift
    alias = cp.asarray(np.arange(10, dtype=np.float64))
    comm.alltoallv(alias, np.array([4]), np.array([1]),
                   alias, np.array([4]), np.array([3]))
    assert np.array_equal(as_np(alias[3:7]), np.array([1.0, 2.0, 3.0, 4.0]))

    with pytest.raises(ValueError):
        comm.alltoallv(src, np.array([3]), np.array([0]),
                       dst, np.array([4]), np.array([0]))


def test_mpi_alltoallv_hardening_and_fast_32bit():
    """Verify normalized zero-count displs, empty buffers, aliased buffers,
    and fast_32bit parity in c/mpi.cpp::mpi_alltoallv.
    """
    P = world.size
    rank = world.rank
    rng = np.random.default_rng(1000 + rank)

    # 1. Uneven counts with zero-count peers whose displs point past buffer end
    active = max(1, P // 2)
    scnt = np.zeros(P, dtype=np.int64)
    scnt[:active] = np.arange(1, active + 1, dtype=np.int64) + rank
    sdispl = np.zeros(P, dtype=np.int64)
    if P > 1:
        np.cumsum(scnt[:-1], out=sdispl[1:])
    # Intentionally leave zero-count displs at end-of-buffer!
    sbuf = rng.normal(size=int(scnt.sum())) + 1j * rng.normal(
        size=int(scnt.sum()))

    rcnt = np.zeros(P, dtype=np.int64)
    if rank < active:
        rcnt[:] = (rank + 1) + np.arange(P, dtype=np.int64)
    rdispl = np.zeros(P, dtype=np.int64)
    if P > 1:
        np.cumsum(rcnt[:-1], out=rdispl[1:])
    rbuf_ref = np.zeros(int(rcnt.sum()), dtype=np.complex128)
    world.alltoallv(sbuf, scnt, sdispl, rbuf_ref, rcnt, rdispl)

    if getattr(world, 'backend', None) == 'cgpaw':
        rbuf_fast = np.zeros(int(rcnt.sum()), dtype=np.complex128)
        world.alltoallv(sbuf, scnt, sdispl, rbuf_fast, rcnt, rdispl, 1)
        assert np.array_equal(rbuf_fast, rbuf_ref)

    # 2. Completely empty buffers (0 bytes on all or some ranks)
    empty_s = np.empty(0, dtype=np.complex128)
    empty_r = np.empty(0, dtype=np.complex128)
    zeros = np.zeros(P, dtype=np.int64)
    world.alltoallv(empty_s, zeros, zeros, empty_r, zeros, zeros)
    if getattr(world, 'backend', None) == 'cgpaw':
        world.alltoallv(empty_s, zeros, zeros, empty_r, zeros, zeros, 1)

    # 3. Overlapping / aliased send & recv host buffers
    buf = np.arange(2 * P, dtype=np.float64) + 100.0 * rank
    expected_self = buf.copy()
    sc = np.full(P, 2, dtype=np.int64)
    sd = np.arange(P, dtype=np.int64) * 2
    world.alltoallv(buf, sc, sd, buf, sc, sd)
    for src_r in range(P):
        got = buf[2 * src_r:2 * (src_r + 1)]
        exp = np.array([2 * rank, 2 * rank + 1], dtype=np.float64) + (
            100.0 * src_r)
        assert np.allclose(got, exp)
    assert expected_self.shape == buf.shape

    # 4. Size-1 communicator via C backend
    sub = world.new_communicator([rank])
    s1 = np.arange(6, dtype=np.float64)
    r1 = np.zeros(6, dtype=np.float64)
    sub.alltoallv(s1, np.array([3]), np.array([2]),
                  r1, np.array([3]), np.array([1]))
    assert np.array_equal(r1[1:4], np.array([2.0, 3.0, 4.0]))


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('nm', [1, 2, 3])
@pytest.mark.parametrize('nbands', [1, 3, 5, 11])
def test_pw_fullshape_iter_by_dims_uneven_c72_stress(dtype, nm, nbands):
    """Stress-test PWArray.fullshape_iter_by_dims with uneven G and band tiles,
    normalized zero-count displacements, and non-contiguous outputs.
    """
    kpt = [0.0, 0.0, 0.0] if dtype is float else [0.15, 0.25, 0.35]
    pw_dist = PWDesc(ecut=3.5, cell=[4.1, 4.3, 4.7], kpt=kpt,
                     dtype=dtype, comm=world)
    pw_local = pw_dist.new(comm=serial_comm)

    rng = np.random.default_rng(42)
    full_in = (rng.normal(size=(nbands, pw_local.shape[0])) +
               1j * rng.normal(size=(nbands, pw_local.shape[0])))
    if dtype is float:
        full_in[:, 0] = full_in[:, 0].real

    arr_dist = pw_dist.empty(nbands)
    arr_dist.scatter_from(full_in if world.rank == 0 else None)

    # Verify normalized zero-count displacements in cached transpose plan
    if world.size > 1:
        _, sc, sd, rc, rd = arr_dist._batch_a2a_info(min(nbands, world.size))
        assert np.all(sd[sc == 0] == 0)
        assert np.all(rd[rc == 0] == 0)
        sc1, sd1, rc1, rd1 = arr_dist.a2a_stuff(min(nbands, world.size))
        assert np.all(sd1[sc1 == 0] == 0)
        assert np.all(rd1[rc1 == 0] == 0)

    buf_xG = pw_local.empty(nm)
    out_dist = pw_dist.empty(nbands)

    # Forward + transform + reverse
    for y, psit_yG in arr_dist.fullshape_iter_by_dims(buf_xG, out_dist):
        if len(y) == 0:
            continue
        assert np.allclose(psit_yG.data, full_in[y], atol=1e-13)
        psit_yG.data *= 2.5

    gathered = out_dist.gather()
    if world.rank == 0:
        assert np.allclose(gathered.data, 2.5 * full_in, atol=1e-13)

    # Also test non-contiguous out_dist view (strided along band axis)
    out_parent = np.zeros((2 * nbands, pw_dist.myshape[0]),
                          dtype=np.complex128)
    out_strided = pw_dist.from_data(out_parent[::2])
    assert (not out_strided.data.flags.c_contiguous or nbands <= 1 or
            pw_dist.myshape[0] == 0)
    for y, psit_yG in arr_dist.fullshape_iter_by_dims(buf_xG, out_strided):
        if len(y) == 0:
            continue
        psit_yG.data *= -1.5
    gathered_s = out_strided.gather()
    if world.rank == 0:
        assert np.allclose(gathered_s.data, -1.5 * full_in, atol=1e-13)


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('nbands', [1, 3, 7])
def test_pw_apply_mgga_distributed_exact_parity(dtype, nbands):
    """Distributed PWHamiltonian.apply_mgga must match serial reference
    to machine precision for real/complex PW, uneven/empty tiles, and
    accumulation into non-zero vt_nG (plus cache invalidation).
    """
    cell = [5.2, 5.4, 5.6]
    kpt = [0.0, 0.0, 0.0] if dtype is float else [0.17, 0.23, 0.31]
    grid_dist = UGDesc(cell=cell, size=(12, 12, 12), comm=world)
    grid_ser = UGDesc(cell=cell, size=(12, 12, 12), comm=serial_comm)
    pw_dist = PWDesc(ecut=3.0, cell=cell, kpt=kpt, dtype=dtype, comm=world)
    pw_ser = pw_dist.new(comm=serial_comm)

    rng = np.random.default_rng(77)
    psit_full = (rng.normal(size=(nbands, pw_ser.shape[0])) +
                 1j * rng.normal(size=(nbands, pw_ser.shape[0])))
    vt0_full = (rng.normal(size=(nbands, pw_ser.shape[0])) +
                1j * rng.normal(size=(nbands, pw_ser.shape[0])))
    if dtype is float:
        psit_full[:, 0] = psit_full[:, 0].real
        vt0_full[:, 0] = vt0_full[:, 0].real

    dedtaut1_full = rng.normal(size=(12, 12, 12))
    dedtaut2_full = rng.normal(size=(12, 12, 12)) * 2.0 - 0.5

    ham_ser = PWHamiltonian(grid_ser, dtype=dtype, xp=np)
    ham_dist = PWHamiltonian(grid_dist, dtype=dtype, xp=np)

    for ded_full in (dedtaut1_full, dedtaut2_full):
        # Serial reference
        psit_s = pw_ser.from_data(psit_full.copy())
        vt_s = pw_ser.from_data(vt0_full.copy())
        ded_s = grid_ser.from_data(ded_full.copy())
        ham_ser.apply_mgga(ded_s, psit_s, vt_s)

        # Distributed PW + distributed dedtaut_R
        psit_d = pw_dist.empty(nbands)
        psit_d.scatter_from(psit_full if world.rank == 0 else None)
        vt_d = pw_dist.empty(nbands)
        vt_d.scatter_from(vt0_full if world.rank == 0 else None)
        ded_d = grid_dist.empty()
        ded_d.scatter_from(ded_full if world.rank == 0 else None)

        ham_dist.apply_mgga(ded_d, psit_d, vt_d)
        vt_d_gathered = vt_d.gather()
        if world.rank == 0:
            assert np.allclose(vt_d_gathered.data, vt_s.data,
                               atol=1e-12, rtol=1e-12)

        # Distributed PW + pre-gathered dedtaut_R (as from eigensolver.iterate)
        vt_d2 = pw_dist.empty(nbands)
        vt_d2.scatter_from(vt0_full if world.rank == 0 else None)
        ham_dist.apply_mgga(ded_s, psit_d, vt_d2)
        vt_d2_gathered = vt_d2.gather()
        if world.rank == 0:
            assert np.allclose(vt_d2_gathered.data, vt_s.data,
                               atol=1e-12, rtol=1e-12)


def test_pw_apply_mgga_gpu_plan_no_thrash():
    """apply_mgga must reuse its FFT plan when nbands varies across calls."""
    cell = [5.0, 5.0, 5.0]
    grid = UGDesc(cell=cell, size=(10, 10, 10), comm=serial_comm)
    pw = PWDesc(ecut=2.5, cell=cell, dtype=float, comm=serial_comm)
    ham = PWHamiltonian(grid, dtype=float, xp=cp, blocksize=9)

    rng = np.random.default_rng(11)
    ded = grid.from_data(cp.asarray(rng.normal(size=(10, 10, 10))))

    p1 = pw.from_data(cp.asarray(
        rng.normal(size=(4, pw.shape[0])) +
        1j * rng.normal(size=(4, pw.shape[0]))))
    p1.data[:, 0] = p1.data[:, 0].real
    v1 = pw.from_data(cp.zeros_like(p1.data))
    ham.apply_mgga(ded, p1, v1)
    plan_first = ham._mgga_plan

    p2 = pw.from_data(cp.asarray(
        rng.normal(size=(2, pw.shape[0])) +
        1j * rng.normal(size=(2, pw.shape[0]))))
    p2.data[:, 0] = p2.data[:, 0].real
    v2 = pw.from_data(cp.zeros_like(p2.data))
    ham.apply_mgga(ded, p2, v2)
    assert ham._mgga_plan is plan_first


def test_pw_mgga_scf_mpi_parity():
    """End-to-end MGGA (TPSS) PW SCF under domain parallelization matches
    serial energy and forces, including spin-polarized case.
    """
    si = bulk('Si', 'diamond', a=5.43)
    si.positions[0, 0] += 0.05

    calc = GPAW(mode={'name': 'pw', 'ecut': 250},
                xc='TPSS',
                kpts=(2, 2, 2),
                parallel={'domain': world.size},
                convergence={'density': 1e-6, 'eigenstates': 1e-8},
                txt=None)
    si.calc = calc
    e_dist = si.get_potential_energy()
    f_dist = si.get_forces()

    # Serial reference on rank 0 (broadcast to compare)
    if world.rank == 0:
        si_s = bulk('Si', 'diamond', a=5.43)
        si_s.positions[0, 0] += 0.05
        si_s.calc = GPAW(mode={'name': 'pw', 'ecut': 250},
                         xc='TPSS',
                         kpts=(2, 2, 2),
                         communicator=serial_comm,
                         convergence={'density': 1e-6, 'eigenstates': 1e-8},
                         txt=None)
        e_ref = si_s.get_potential_energy()
        f_ref = si_s.get_forces()
        assert abs(e_dist - e_ref) < 1e-6
        assert np.allclose(f_dist, f_ref, atol=1e-5)

    # Spin-polarized MGGA check (exercises 2-spin dedtaut cache)
    si_sp = bulk('Si', 'diamond', a=5.43)
    si_sp.set_initial_magnetic_moments([0.2, -0.2])
    si_sp.calc = GPAW(mode={'name': 'pw', 'ecut': 200},
                      xc='TPSS',
                      spinpol=True,
                      kpts=(2, 1, 1),
                      parallel={'domain': world.size},
                      convergence={'density': 1e-6, 'eigenstates': 1e-8},
                      txt=None)
    e_sp = si_sp.get_potential_energy()
    if world.rank == 0:
        si_sp_s = bulk('Si', 'diamond', a=5.43)
        si_sp_s.set_initial_magnetic_moments([0.2, -0.2])
        si_sp_s.calc = GPAW(mode={'name': 'pw', 'ecut': 200},
                            xc='TPSS',
                            spinpol=True,
                            kpts=(2, 1, 1),
                            communicator=serial_comm,
                            convergence={'density': 1e-6, 'eigenstates': 1e-8},
                            txt=None)
        e_sp_ref = si_sp_s.get_potential_energy()
        assert abs(e_sp - e_sp_ref) < 1e-6, (e_sp, e_sp_ref)


def test_ppcg_skips_create_work_buffer_for_pw(monkeypatch):
    """PPCG.iterate1 must skip XArray.create_work_buffer (and its 2 MPI
    collectives) when direct contiguous PW preconditioning applies.
    """
    calls = []
    orig = XArray.create_work_buffer

    def _spy(self, data_buffer):
        calls.append(self)
        return orig(self, data_buffer)

    monkeypatch.setattr(XArray, 'create_work_buffer', _spy)

    h2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]], cell=[4.5, 4.5, 4.5],
               pbc=True)
    h2.calc = GPAW(mode={'name': 'pw', 'ecut': 200},
                   xc='LDA',
                   eigensolver={'name': 'ppcg', 'niter': 2},
                   convergence={'density': 1e-6, 'eigenstates': 1e-8},
                   txt=None)
    e_ppcg = h2.get_potential_energy()
    assert len(calls) == 0, f'Expected 0 create_work_buffer calls, got {calls}'

    h2_ref = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                   cell=[4.5, 4.5, 4.5], pbc=True)
    h2_ref.calc = GPAW(mode={'name': 'pw', 'ecut': 200},
                       xc='LDA',
                       eigensolver='davidson',
                       convergence={'density': 1e-6, 'eigenstates': 1e-8},
                       txt=None)
    e_dav = h2_ref.get_potential_energy()
    assert abs(e_ppcg - e_dav) < 1e-6


def test_cufft_plan_cache_and_fast_lookup():
    """CuPyFFTPlans must reuse cufft plans across instances via module cache
    and hit fast per-instance lookup without re-calling _get_cufft_plan.
    """
    clear_plan_cache()
    created = []
    executed = []

    class _FakePlan:
        def __init__(self, args):
            self.args = args

        def fft(self, src, dst, direction):
            executed.append((self, direction, src.shape, dst.shape))

    class _FakeCuFFT:
        CUFFT_FORWARD = -1
        CUFFT_INVERSE = 1
        CUFFT_Z2Z = 10
        CUFFT_C2C = 11
        CUFFT_D2Z = 12
        CUFFT_Z2D = 13
        CUFFT_R2C = 14
        CUFFT_C2R = 15

        @staticmethod
        def PlanNd(*args):
            p = _FakePlan(args)
            created.append(p)
            return p

    class _FakeRuntime:
        @staticmethod
        def getDevice():
            return 0

    class _FakeCuda:
        runtime = _FakeRuntime()

    class _FakeXP:
        cuda = _FakeCuda()

    def _wire_fake(plan_obj):
        plan_obj.xp = _FakeXP()
        plan_obj._cufft = _FakeCuFFT
        plan_obj._cufft_forward = _FakeCuFFT.CUFFT_FORWARD
        plan_obj._cufft_inverse = _FakeCuFFT.CUFFT_INVERSE
        plan_obj._use_cufft_plan = True

    p1 = CuPyFFTPlans((8, 8, 8), np.float64, blocksize=4)
    _wire_fake(p1)
    p1.fft(4)
    p1.ifft(4)
    assert len(created) == 2

    # Second call on p1 hits _fast_fft_plans / _fast_ifft_plans directly
    orig_get = p1._get_cufft_plan

    def _forbid_get(*args, **kwargs):
        raise AssertionError('Expected fast-path hit without _get_cufft_plan')

    p1._get_cufft_plan = _forbid_get
    p1.fft(4)
    p1.ifft(4)
    p1._get_cufft_plan = orig_get
    assert len(created) == 2
    assert len(executed) == 4

    # New CuPyFFTPlans instance with same shape/dtype reuses module cache!
    p2 = CuPyFFTPlans((8, 8, 8), np.float64, blocksize=4)
    _wire_fake(p2)
    p2.fft(4)
    p2.ifft(4)
    assert len(created) == 2
    assert len(executed) == 6

    clear_plan_cache()
    p3 = CuPyFFTPlans((8, 8, 8), np.float64, blocksize=4)
    _wire_fake(p3)
    p3.fft(4)
    assert len(created) == 3
    clear_plan_cache()


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('M', [4, 32, 128])
def test_gpu_matrix_eigh_invcholesky_and_diagonalizer(dtype, M):
    """Verify Matrix.eigh, eighl, invcholesky, and CPUPYDiagonalizer on GPU/
    cpupy for both small (M=4) and medium (M=32) matrices.
    """
    rng = np.random.default_rng(321 + M)
    A = rng.normal(size=(M, M))
    B = rng.normal(size=(M, M))
    if np.issubdtype(dtype, np.complexfloating):
        A = A + 1j * rng.normal(size=(M, M))
        B = B + 1j * rng.normal(size=(M, M))
    H_np = (A + A.T.conj()).astype(dtype)
    S_np = (B @ B.T.conj() + M * np.eye(M)).astype(dtype)

    # Standard eigh via Matrix (cp) vs CPU reference
    H_cpu = Matrix(M, M, dtype=dtype, data=H_np.copy(), xp=np)
    eigs_cpu = H_cpu.eigh()

    H_gpu = Matrix(M, M, dtype=dtype, data=cp.asarray(H_np.copy()), xp=cp)
    eigs_gpu = H_gpu.eigh()
    assert np.allclose(as_np(eigs_gpu), eigs_cpu, atol=1e-11)

    # Generalized eigh with limit < M
    lim = max(2, M // 2)
    H_cpu_g = Matrix(M, M, dtype=dtype, data=H_np.copy(), xp=np)
    S_cpu_g = Matrix(M, M, dtype=dtype, data=S_np.copy(), xp=np)
    eigs_cpu_g = H_cpu_g.eigh(S_cpu_g, limit=lim)

    H_gpu_g = Matrix(M, M, dtype=dtype, data=cp.asarray(H_np.copy()), xp=cp)
    S_gpu_g = Matrix(M, M, dtype=dtype, data=cp.asarray(S_np.copy()), xp=cp)
    eigs_gpu_g = H_gpu_g.eigh(S_gpu_g, limit=lim)
    assert np.allclose(as_np(eigs_gpu_g), eigs_cpu_g, atol=1e-10)
    # Verify generalized eigenpair residual H C = S C diag(eigs)
    C_gpu = as_np(H_gpu_g.data[:lim]).T
    res = H_np @ C_gpu - S_np @ C_gpu @ np.diag(as_np(eigs_gpu_g))
    assert np.linalg.norm(res) / np.linalg.norm(H_np) < 1e-10

    # Non-positive-definite S must still raise LinAlgError in invcholesky
    S_bad = Matrix(M, M, dtype=dtype, data=cp.asarray(-S_np.copy()), xp=cp)
    with pytest.raises(np.linalg.LinAlgError):
        S_bad.invcholesky()

    # CPUPYDiagonalizer direct test (evd driver)
    diag = CPUPYDiagonalizer()
    H_d = Matrix(M, M, dtype=dtype, data=cp.asarray(H_np.copy()), xp=cp)
    ev, vecs = diag.eigh(H_d, DiagonalizerOptions(uplo='L', inplace=False))
    assert np.allclose(as_np(ev), eigs_cpu, atol=1e-11)
    assert vecs is not H_d


def test_mpi4py_wrapper_size1_fast_paths():
    """MPI4PYWrapper(size=1) must short-circuit collectives without MPI."""
    class _StubComm:
        size = 1
        rank = 0

        def allreduce(self, *args, **kwargs):
            raise AssertionError('Should not call MPI allreduce on size=1')

        def Allreduce(self, *args, **kwargs):
            raise AssertionError('Should not call MPI Allreduce on size=1')

        def Bcast(self, *args, **kwargs):
            raise AssertionError('Should not call MPI Bcast on size=1')

        def Alltoallv(self, *args, **kwargs):
            raise AssertionError('Should not call MPI Alltoallv on size=1')

    w = MPI4PYWrapper(_StubComm())
    assert w.sum_scalar(3.5) == 3.5
    arr = np.arange(5, dtype=np.float64)
    w.sum(arr)
    w.broadcast(arr, 0)
    dst = np.zeros(5, dtype=np.float64)
    w.alltoallv(arr, np.array([3]), np.array([1]),
                dst, np.array([3]), np.array([2]))
    assert np.array_equal(dst[2:5], np.array([1.0, 2.0, 3.0]))


def test_size1_alltoallv_overlap_bounds_and_noncontig():
    """Verify size==1 alltoallv overlap, bounds, and non-contiguous copy."""
    from gpaw.gpu.mpi import _copy_local_array

    # Overlapping distinct views in CuPyMPI(serial_comm)
    cm = CuPyMPI(serial_comm)
    buf = cp.asarray(np.arange(10, dtype=np.float64))
    cm.alltoallv(buf[:6], [4], [0], buf[2:8], [4], [0])
    np.testing.assert_allclose(as_np(buf[2:6]), [0.0, 1.0, 2.0, 3.0])

    # Non-contiguous destination in _copy_local_array
    src = cp.asarray(np.arange(6, dtype=np.float64).reshape((2, 3)))
    dst_full = cp.zeros((3, 3), dtype=float)
    _copy_local_array(src, dst_full[:, :2])
    np.testing.assert_allclose(as_np(dst_full[:, :2]),
                               np.arange(6.0).reshape((3, 2)))

    # Out-of-bounds and non-contiguous guards
    with pytest.raises(ValueError):
        cm.alltoallv(buf, [5], [8], buf, [5], [0])
    with pytest.raises(ValueError):
        cm.alltoallv(buf, [2], [0], dst_full[:, :2], [2], [0])

    # Same overlap and bounds safety in MPI4PYWrapper(size==1)
    class _SerialStub:
        rank = 0
        size = 1

    w = MPI4PYWrapper(_SerialStub())
    hbuf = np.arange(10, dtype=np.float64)
    w.alltoallv(hbuf[:6], [4], [0], hbuf[2:8], [4], [0])
    np.testing.assert_allclose(hbuf[2:6], [0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        w.alltoallv(hbuf, [4], [7], hbuf, [4], [0])


def test_apply_mgga_multidim_distributed_pre_gathered():
    """Distributed multi-dim apply_mgga with pre-gathered dedtaut_R."""
    grid_dist = UGDesc.from_cell_and_grid_spacing(
        [4.0, 4.0, 4.0], 0.5, pbc=True, comm=world)
    grid_ser = grid_dist.new(comm=serial_comm)
    pw = PWDesc(ecut=20.0, cell=grid_dist.cell_cv, comm=world)
    ham = PWHamiltonian(grid_dist, pw.dtype)

    dedtaut_full = grid_ser.empty()
    dedtaut_full.data[:] = 0.25

    rng = np.random.default_rng(17)
    psit_2d = pw.empty((2, 2))
    raw_2d = rng.standard_normal((2, 2, pw.myshape[0]))
    if np.issubdtype(pw.dtype, np.complexfloating):
        raw_2d = raw_2d + 1j * rng.standard_normal((2, 2, pw.myshape[0]))
    psit_2d.data[:] = raw_2d.astype(pw.dtype)
    vt_2d = pw.zeros((2, 2))
    ham.apply_mgga(dedtaut_full, psit_2d, vt_2d)

    pt = pw.from_data(np.ascontiguousarray(psit_2d.data).reshape(
        (4, pw.myshape[0])))
    psit_1d = pt
    vt_1d = pw.zeros(4)
    ham.apply_mgga(dedtaut_full, psit_1d, vt_1d)
    np.testing.assert_allclose(
        vt_2d.data.reshape((4, -1)), vt_1d.data, rtol=1e-12, atol=1e-12)


def test_mpi4py_wrapper_size_gt1_overlap_and_zero_count_displs():
    """Verify MPI4PYWrapper copies overlapping host buffers and zeros displs
    for zero-count peers when size > 1.
    """
    calls = []

    class _MockComm:
        size = 2
        rank = 0

        def Alltoallv(self, send_spec, recv_spec):
            sbuf, (sc, sd), sdt = send_spec
            rbuf, (rc, rd), rdt = recv_spec
            calls.append((sbuf, np.asarray(sc).copy(), np.asarray(sd).copy(),
                          sdt, rbuf, np.asarray(rc).copy(),
                          np.asarray(rd).copy(), rdt))

    w = MPI4PYWrapper(_MockComm())
    buf = np.arange(8, dtype=np.float64)
    sc = np.array([2, 0], dtype=np.int64)
    sd = np.array([0, 99], dtype=np.int64)
    rc = np.array([0, 2], dtype=np.int64)
    rd = np.array([77, 2], dtype=np.int64)
    w.alltoallv(buf, sc, sd, buf, rc, rd)

    assert len(calls) == 1
    s_arg, _, sd_arg, _, r_arg, _, rd_arg, _ = calls[0]
    assert not np.shares_memory(s_arg, r_arg)
    assert np.array_equal(sd_arg, [0, 0])
    assert np.array_equal(rd_arg, [0, 2])
