from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

import gpaw.cgpaw as cgpaw
import gpaw.poisson as poisson_mod
from gpaw import GPAW
from gpaw.fd_operators import Gradient, Laplace
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.poisson import FastPoissonSolver
from gpaw.preconditioner import Preconditioner
from gpaw.transformers import Transformer


@pytest.mark.parametrize('pbc', [
    (True, True, True),
    (True, True, False),
    (True, False, False),
    (False, False, False),
])
def test_fast_poisson_float32_and_rfft_fallback(mpi, monkeypatch, pbc):
    gd = GridDescriptor((16, 16, 16), (6.0, 6.0, 6.0),
                        pbc_c=pbc, comm=mpi.comm)
    rng = np.random.default_rng(42 + sum(pbc))
    rho64 = rng.normal(size=tuple(gd.n_c))
    # Zero net charge so solve() and solve(..., charge=0.0) take the same path
    rho64 -= gd.integrate(rho64) / (
        gd.dv * gd.get_size_of_global_array().prod())

    ps_ref = FastPoissonSolver()
    ps_ref.set_grid_descriptor(gd)
    phi_ref64 = gd.zeros(dtype=float)
    ps_ref.solve(phi_ref64, rho64)

    # 1. float32 density & potential must fall back without AssertionError
    rho32 = rho64.astype(np.float32)
    phi32 = gd.zeros(dtype=np.float32)
    ps_ref.solve(phi32, rho32, charge=0.0)
    assert phi32.dtype == np.float32
    assert np.all(np.isfinite(phi32))
    assert np.allclose(phi32, phi_ref64, rtol=1e-5, atol=1e-5)

    # 2. Mixed float32 density / float64 potential must also work cleanly
    phi64_from_32 = gd.zeros(dtype=float)
    ps_ref.solve(phi64_from_32, rho32, charge=0.0)
    assert np.allclose(phi64_from_32, phi_ref64, rtol=1e-5, atol=1e-5)

    # 3. RuntimeError from _decompose_2d on domain_r falls back cleanly
    if any(pbc):
        orig_decompose = poisson_mod._decompose_2d
        calls = [0]

        def failing_rfft_decompose(domain, serial_axis, ncores):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError('Simulated tight rfft domain failure')
            return orig_decompose(domain, serial_axis, ncores)

        monkeypatch.setattr(poisson_mod, '_decompose_2d',
                            failing_rfft_decompose)
        ps_fb = FastPoissonSolver()
        ps_fb.set_grid_descriptor(gd)
        assert ps_fb._use_rfft is False
        phi_fb = gd.zeros(dtype=float)
        ps_fb.solve(phi_fb, rho64)
        assert np.allclose(phi_fb, phi_ref64, rtol=1e-12, atol=1e-12)


def test_fast_poisson_tight_domain_mpi(mpi):
    """Tight domain where N_c // 2 + 1 fails uniform decomposition."""
    import gpaw.old.domain as domain_mod

    gd = GridDescriptor((8, 8, 8), (4.0, 4.0, 4.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    old_uniform = domain_mod.UNIFORM
    try:
        domain_mod.UNIFORM = True
        ps = FastPoissonSolver()
        ps.set_grid_descriptor(gd)
        rng = np.random.default_rng(123)
        rho = rng.normal(size=tuple(gd.n_c))
        rho -= gd.integrate(rho) / gd.volume
        phi = gd.zeros(dtype=float)
        ps.solve(phi, rho)
        assert np.all(np.isfinite(phi))
    finally:
        domain_mod.UNIFORM = old_uniform


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('cell,pbc', [
    ((6.0, 6.4, 6.8), (True, True, True)),
    ((6.0, 6.4, 6.8), (True, False, True)),
    ((6.0, 6.4, 6.8), (False, False, False)),
    ([[6.0, 0.0, 0.0], [3.0, 5.2, 0.0], [0.0, 0.0, 6.8]],
     (True, True, False)),
])
def test_fd_precond_fp32_vs_python(mpi, dtype, cell, pbc):
    # Small grid (8^3 -> 4^3 -> 2^3) and standard grid (16^3 -> 8^3 -> 4^3)
    for N_c in [(8, 8, 8), (16, 16, 16)]:
        gd = GridDescriptor(N_c, cell, pbc_c=pbc, comm=mpi.comm)
        kin = Laplace(gd, -0.5, 3, dtype)
        # On 4 ranks, 8^3 -> 2^3 may raise RealSpaceGridTooSmallError
        try:
            pc_fp32 = Preconditioner(gd, kin, dtype=dtype, block=4, fp32=True)
            pc_py = Preconditioner(gd, kin, dtype=dtype, block=4, fp32=False)
        except ValueError:
            continue
        pc_py.use_c_precond = False

        rng = np.random.default_rng(77 + N_c[0])
        phases = np.exp(2j * np.pi * rng.random((3, 2)))
        kpt = SimpleNamespace(phase_cd=phases)

        for nb in [None, 1, 3, 5]:
            shape = tuple(gd.n_c) if nb is None else (nb,) + tuple(gd.n_c)
            res = rng.normal(size=shape)
            if dtype is complex:
                res = res + 1j * rng.normal(size=shape)

            out_fp32 = np.empty_like(res)
            out_py = np.empty_like(res)
            pc_fp32(res, kpt, out=out_fp32)
            pc_py(res, kpt, out=out_py)
            rel_err = (np.linalg.norm(out_fp32 - out_py) /
                       max(np.linalg.norm(out_py), 1e-12))
            assert rel_err < 1e-5

        # Also check nresiduals path with FP32 flag enabled
        res4 = rng.normal(size=(4,) + tuple(gd.n_c))
        if dtype is complex:
            res4 = res4 + 1j * rng.normal(size=res4.shape)
        out_nres = np.empty_like(res4)
        out_ref = np.empty_like(res4)
        q0 = pc_fp32.scratch0[1, :4]
        r1, d1, q1 = pc_fp32.scratch1[:, :4]
        r2, d2, q2 = pc_fp32.scratch2[:, :4]
        cgpaw.fd_precond(
            *pc_fp32._c_args, out_nres, q0, r1, d1, q1, r2, d2, q2,
            res4, -res4, pc_fp32.step, phases, 1)
        pc_fp32(res4, kpt, out=out_ref)
        assert np.allclose(out_nres, out_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('cell,pbc,kpts', [
    ([4.8, 4.8, 4.8], False, (1, 1, 1)),
    ([[4.8, 0.0, 0.0], [2.4, 4.157, 0.0], [0.0, 0.0, 4.8]],
     (True, True, False), (2, 2, 1)),
    ([4.8, 4.8, 4.8], (True, False, True), (2, 1, 1)),
])
def test_fd_scf_fp32_precond_energy_parity(mpi, monkeypatch, cell, pbc, kpts):
    """Full FD SCF with FP32 inner multigrid matches FP64 within 1e-8 eV."""
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=cell, pbc=pbc)
    atoms.center()

    # FP32 inner multigrid (default in FDHamiltonian.create_preconditioner)
    atoms.calc = GPAW(mode='fd', h=0.28, nbands=2, kpts=kpts,
                      txt=None, communicator=mpi.comm)
    e_fp32 = atoms.get_potential_energy()
    f_fp32 = atoms.get_forces()

    # Force FP64 preconditioner via create_preconditioner wrapper
    orig_create = FDHamiltonian.create_preconditioner

    def create_fp64_pc(self, blocksize, xp=np):
        pc = Preconditioner(self._gd, self.kin, self.grid.dtype,
                            blocksize, xp=xp, fp32=False)

        def apply(psit, residuals, out, ekin_n=None):
            pc(residuals.data, out=out.data,
               phases=psit.desc.phase_factor_cd)

        return apply

    monkeypatch.setattr(FDHamiltonian, 'create_preconditioner', create_fp64_pc)
    try:
        atoms2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                       cell=cell, pbc=pbc)
        atoms2.center()
        atoms2.calc = GPAW(mode='fd', h=0.28, nbands=2, kpts=kpts,
                           txt=None, communicator=mpi.comm)
        e_fp64 = atoms2.get_potential_energy()
        f_fp64 = atoms2.get_forces()
    finally:
        monkeypatch.setattr(FDHamiltonian, 'create_preconditioner',
                            orig_create)

    assert abs(e_fp32 - e_fp64) < 1e-8
    assert np.allclose(f_fp32, f_fp64, atol=1e-6)


@pytest.mark.parametrize('opt_msg_size', [None, '1', '4', '64', '1024'])
def test_uneven_domain_mpi_optimal_msg_size_and_pool(
        mpi, monkeypatch, opt_msg_size):
    """Uneven domain splits + GPAW_MPI_OPTIMAL_MSG_SIZE do not truncate."""
    if opt_msg_size is None:
        monkeypatch.delenv('GPAW_MPI_OPTIMAL_MSG_SIZE', raising=False)
    else:
        monkeypatch.setenv('GPAW_MPI_OPTIMAL_MSG_SIZE', opt_msg_size)

    # 1) Non-periodic (16, 20, 24) has 15x19x23 interior points -> uneven
    #    on 4 ranks while still allowing 2x multigrid coarsening
    gd0 = GridDescriptor((16, 20, 24), (6.0, 7.0, 8.0),
                         pbc_c=(False, False, False), comm=mpi.comm)
    gd1 = gd0.coarsen()
    # 2) Periodic uneven grid (14, 18, 22) for Operator & Transformer
    gd_pbc = GridDescriptor((14, 18, 22), (6.0, 7.0, 8.0),
                            pbc_c=(True, True, True), comm=mpi.comm)
    gd_pbc1 = gd_pbc.coarsen()
    rng = np.random.default_rng(999)
    phases = np.exp(2j * np.pi * rng.random((3, 2)))

    for dtype in [float, complex]:
        nb = 12
        arr = rng.normal(size=(nb,) + tuple(gd0.n_c))
        arr_p = rng.normal(size=(nb,) + tuple(gd_pbc.n_c))
        if dtype is complex:
            arr = arr + 1j * rng.normal(size=arr.shape)
            arr_p = arr_p + 1j * rng.normal(size=arr_p.shape)

        lap = Laplace(gd0, -0.5, 3, dtype)
        grad = Gradient(gd0, 0, n=2, dtype=dtype)
        rest = Transformer(gd0, gd1, 1, dtype)
        pc_fp32 = Preconditioner(gd0, lap, dtype=dtype, block=nb, fp32=True)
        pc_py = Preconditioner(gd0, lap, dtype=dtype, block=nb, fp32=False)
        pc_py.use_c_precond = False

        out_lap = np.empty_like(arr)
        out_grad = np.empty_like(arr)
        out_rest = gd1.empty(nb, dtype=dtype)
        out_pc32 = np.empty_like(arr)
        out_pc_py = np.empty_like(arr)

        lap.apply(arr, out_lap, phases)
        grad.apply(arr, out_grad, phases)
        rest.apply(arr, out_rest, phases)
        pc_fp32(arr, out=out_pc32, phases=phases)
        pc_py(arr, out=out_pc_py, phases=phases)

        # Single-band reference for Operator
        out_lap1 = np.empty_like(arr[0])
        lap.apply(arr[0], out_lap1, phases)
        assert np.allclose(out_lap[0], out_lap1, rtol=1e-13, atol=1e-13)
        assert np.all(np.isfinite(out_grad))
        assert np.all(np.isfinite(out_rest))
        rel_err = (np.linalg.norm(out_pc32 - out_pc_py) /
                   max(np.linalg.norm(out_pc_py), 1e-12))
        assert rel_err < 1e-5

        # Periodic uneven domain check
        lap_p = Laplace(gd_pbc, -0.5, 3, dtype)
        rest_p = Transformer(gd_pbc, gd_pbc1, 1, dtype)
        out_lap_p = np.empty_like(arr_p)
        out_lap_p1 = np.empty_like(arr_p[0])
        out_rest_p = gd_pbc1.empty(nb, dtype=dtype)
        lap_p.apply(arr_p, out_lap_p, phases)
        lap_p.apply(arr_p[0], out_lap_p1, phases)
        rest_p.apply(arr_p, out_rest_p, phases)
        assert np.allclose(out_lap_p[0], out_lap_p1, rtol=1e-13, atol=1e-13)
        assert np.all(np.isfinite(out_rest_p))


def test_fd_hamiltonian_kinetic_energy_cupy_mask_guard():
    """Verify calculate_kinetic_energy converts boolean mask via xp.asarray."""
    from gpaw.core import UGDesc

    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8])
    ham = FDHamiltonian(grid, kin_stencil=1)

    class StrictArray:
        """Minimal array wrapper rejecting numpy bool mask indexing."""

        def __init__(self, arr):
            self._arr = np.asarray(arr)
            self.shape = self._arr.shape
            self.dtype = self._arr.dtype
            self.ndim = self._arr.ndim
            self.flags = self._arr.flags

        def __getitem__(self, item):
            if isinstance(item, np.ndarray) and item.dtype == bool:
                raise TypeError('Unsupported numpy bool mask on device array')
            if isinstance(item, StrictArray):
                item = item._arr
            return StrictArray(self._arr[item])

        def reshape(self, *shape):
            return StrictArray(self._arr.reshape(*shape))

        def __array__(self, dtype=None, copy=None):
            return np.asarray(self._arr, dtype=dtype)

    class StrictXP:
        ndarray = StrictArray

        @staticmethod
        def asarray(x, dtype=None):
            if isinstance(x, StrictArray):
                return x
            return StrictArray(np.asarray(x, dtype=dtype))

        @staticmethod
        def empty_like(x):
            arr = x._arr if isinstance(x, StrictArray) else x
            return StrictArray(np.empty_like(arr))

        @staticmethod
        def empty(shape, dtype=float):
            return StrictArray(np.empty(shape, dtype=dtype))

        @staticmethod
        def vdot(a, b):
            aa = a._arr if isinstance(a, StrictArray) else a
            bb = b._arr if isinstance(b, StrictArray) else b
            return np.vdot(aa, bb)

    # Patch ham.kin to accept StrictArray in place of cupy array
    class FakeKin:
        def __call__(self, psit_b, kin_b):
            rng_arr = psit_b.data._arr
            kin_b.data._arr[:] = 0.5 * rng_arr

    ham.kin = FakeKin()
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(4, 8, 8, 8))

    class FakePsit:
        def __init__(self, data, desc):
            self.data = data
            self.desc = desc

        def __getitem__(self, idx):
            return FakePsit(self.data[idx], self.desc)

    class FakeDesc:
        def __init__(self, base_desc):
            self._base = base_desc
            self.dv = base_desc.dv
            self.comm = base_desc.comm

        def empty(self, dims=(), xp=np):
            shape = (dims,) + tuple(self._base.size) if isinstance(
                dims, int) else tuple(dims) + tuple(self._base.size)
            return FakePsit(xp.empty(shape), self)

    fake_desc = FakeDesc(grid)

    # Non-contiguous mask [True, False, True, False] exercises the mask branch!
    wfs_noncontig = SimpleNamespace(
        myocc_n=np.array([2.0, 0.0, 1.0, 0.0]),
        xp=StrictXP,
        psit_nX=FakePsit(StrictArray(raw), fake_desc),
        band_comm=grid.comm,
        spin_degeneracy=1.0,
    )
    e_noncontig = ham.calculate_kinetic_energy(wfs_noncontig, skip_sum=True)
    expected = (2.0 * np.sum(raw[0] * 0.5 * raw[0]) +
                1.0 * np.sum(raw[2] * 0.5 * raw[2])) * grid.dv
    assert np.isclose(e_noncontig, expected, rtol=1e-13, atol=1e-13)

    # Contiguous mask [True, True, False, False] exercises the slice branch!
    wfs_contig = SimpleNamespace(
        myocc_n=np.array([2.0, 1.0, 0.0, 0.0]),
        xp=StrictXP,
        psit_nX=FakePsit(StrictArray(raw), fake_desc),
        band_comm=grid.comm,
        spin_degeneracy=1.0,
    )
    e_contig = ham.calculate_kinetic_energy(wfs_contig, skip_sum=True)
    expected_c = (2.0 * np.sum(raw[0] * 0.5 * raw[0]) +
                  1.0 * np.sum(raw[1] * 0.5 * raw[1])) * grid.dv
    assert np.isclose(e_contig, expected_c, rtol=1e-13, atol=1e-13)


def test_fd_precond_4d_shape_guard_and_tiny_scaling(mpi):
    gd = GridDescriptor((16, 16, 16), (6.0, 6.0, 6.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin = Laplace(gd, -0.5, 3, float)
    pc_fp32 = Preconditioner(gd, kin, dtype=float, block=2, fp32=True)
    pc_fp64 = Preconditioner(gd, kin, dtype=float, block=2, fp32=False)

    # 1. 4D mismatched spatial shape must raise TypeError cleanly (no OOB)
    bad_res = np.zeros((2, 4, 4, 4), dtype=float)
    with pytest.raises(TypeError):
        cgpaw.fd_precond(
            *pc_fp32._c_args,
            pc_fp32.scratch0[0, :2], pc_fp32.scratch0[1, :2],
            pc_fp32.scratch1[0, :2], pc_fp32.scratch1[1, :2],
            pc_fp32.scratch1[2, :2],
            pc_fp32.scratch2[0, :2], pc_fp32.scratch2[1, :2],
            pc_fp32.scratch2[2, :2],
            bad_res, None, pc_fp32.step, None, 1)

    # 2. Ultra-tiny 1e-42 residuals stay normal & match FP64 after scaling
    rng = np.random.default_rng(19)
    res_tiny = rng.normal(size=(2,) + tuple(gd.n_c)) * 1e-42
    kpt = SimpleNamespace(phase_cd=None)
    out32 = np.empty_like(res_tiny)
    out64 = np.empty_like(res_tiny)
    pc_fp32(res_tiny, kpt, out=out32)
    pc_fp64(res_tiny, kpt, out=out64)
    rel_err = (np.linalg.norm(out32 - out64) /
               max(np.linalg.norm(out64), 1e-55))
    assert rel_err < 1e-5
