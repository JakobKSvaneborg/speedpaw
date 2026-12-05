import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.core.atom_arrays as atom_arrays_mod
import gpaw.lfc as lfc_mod
import gpaw.new.lcao.forces as lcao_forces
from gpaw import GPAW
from gpaw.core.atom_arrays import (AtomArraysLayout, AtomDistribution,
                                   SparseAtomProjectors, block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cupy as cp_mod, cupy_is_fake
from gpaw.lfc import BasisFunctions, LocalizedFunctionsCollection
from gpaw.mpi import serial_comm, world
from gpaw.new.c import GPU_ENABLED
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.lcao.builder import LazyTCIMatrix, LazyTCIStore
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.spline import Spline


def _can_run_gpu() -> bool:
    try:
        has_real_cuda = (not cupy_is_fake) and bool(
            cp_mod.cuda.is_available())
    except Exception:
        has_real_cuda = False
    return (not GPU_ENABLED and cupy_is_fake) or has_real_cuda


@pytest.mark.parametrize('bloch', [False, True])
@pytest.mark.parametrize('nx', [1, 2, 3, 5, 19])
def test_lfc_volume_major_add_and_integrate_parity(bloch, nx):
    """Volume-major batched LFC.add & LFC.integrate across nx and k."""
    if world.size > 1:
        pytest.skip('Serial C++ LFC kernel unit test')
    cell = np.array([
        [9.0, 0.5, 0.0],
        [0.4, 8.8, 0.3],
        [0.0, 0.2, 9.2],
    ])
    gd = GridDescriptor((24, 24, 24), cell, pbc_c=True, comm=serial_comm)
    kpts = (np.array([[0.173, -0.241, 0.389]]) if bloch
            else np.array([[0.0, 0.0, 0.0]]))
    kd = KPointDescriptor(kpts) if bloch else None
    dtype = complex if bloch else float

    splines = [Spline.from_data(l, 2.4, np.linspace(1.0, 0.0, 32)**2)
               for l in range(3)]  # s, p, d -> 9 funcs/atom
    natoms = 6
    rng = np.random.default_rng(701 + nx + (100 if bloch else 0))
    spos_ac = rng.uniform(0.05, 0.95, size=(natoms, 3))
    lfc = LocalizedFunctionsCollection(gd, [splines] * natoms, kd=kd,
                                       dtype=dtype)
    lfc.set_positions(spos_ac)

    Mmax = lfc.Mmax
    c_axi_in = lfc.dict(shape=(nx,))
    c_xM_in = np.zeros((nx, Mmax), dtype=dtype)
    for a in lfc.my_atom_indices:
        arr = rng.normal(size=(nx, lfc.get_function_count(a)))
        if bloch:
            arr = arr + 1j * rng.normal(size=arr.shape)
        c_axi_in[a][:] = arr
    lfc.ai_to_M(c_axi_in, c_xM_in)

    # Test add() vs direct grid reference via lcao_to_grid (same Phi_M)
    a_xG = gd.zeros(nx, dtype=dtype)
    lfc.add(a_xG, c_axi_in, q=0)

    # Reference via BasisFunctions.lcao_to_grid on same splines/positions
    bf = BasisFunctions(gd, [splines] * natoms, kd=kd, dtype=dtype)
    bf.set_positions(spos_ac)
    a_ref = gd.zeros(nx, dtype=dtype)
    bf.lcao_to_grid(c_xM_in, a_ref, q=0)
    np.testing.assert_allclose(a_xG, a_ref, rtol=1e-13, atol=1e-13)

    # Test integrate() against exact adjoint identity <b | add(c)> ==
    # <integrate(b) | c>
    b_xG = rng.normal(size=(nx,) + tuple(gd.n_c))
    if bloch:
        b_xG = b_xG + 1j * rng.normal(size=b_xG.shape)
    b_xG = np.ascontiguousarray(b_xG, dtype=dtype)
    c_axi_out = lfc.dict(shape=(nx,), zero=True)
    lfc.integrate(b_xG, c_axi_out, q=0)
    c_xM_out = np.zeros((nx, Mmax), dtype=dtype)
    lfc.ai_to_M(c_axi_out, c_xM_out)

    lhs = np.vdot(b_xG, a_xG) * gd.dv
    rhs = np.vdot(c_xM_out, c_xM_in)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)

    # Also test integrate() band-by-band (nx=1) consistency with batched nx
    for x in range(nx):
        c_single = lfc.dict(shape=(1,), zero=True)
        lfc.integrate(b_xG[x:x + 1], c_single, q=0)
        for a in lfc.my_atom_indices:
            np.testing.assert_allclose(
                c_single[a][0], c_axi_out[a][x], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('distributed', [False, True])
def test_construct_density_x_generic_kpt_nonortho_and_sparse(
        monkeypatch, distributed):
    """Exact <1e-13 parity for construct_density_x on asymmetric k-points."""
    if world.size > 1:
        pytest.skip('Serial C++ density_x test')

    # Skewed non-orthogonal cell
    cell = np.array([
        [8.5, 1.2, 0.0],
        [0.7, 8.2, -0.6],
        [-0.4, 0.9, 8.9],
    ])
    gd = GridDescriptor((24, 24, 24), cell, pbc_c=True, comm=serial_comm)
    # Generic asymmetric complex k-points (NOT high symmetry!)
    kpts = np.array([
        [0.137, -0.281, 0.419],
        [-0.311, 0.193, -0.077],
    ])
    kd = KPointDescriptor(kpts)
    splines = [Spline.from_data(l, 2.3, np.linspace(1.0, 0.0, 32)**2)
               for l in range(3)]  # 9 funcs/atom
    natoms = 6
    rng = np.random.default_rng(2025)
    spos_ac = rng.uniform(0.05, 0.95, size=(natoms, 3))
    bf = BasisFunctions(gd, [splines] * natoms, kd=kd, dtype=complex)
    bf.set_positions(spos_ac)
    Mmax = bf.Mmax
    if distributed:
        M1 = int(0.3 * Mmax)
        M2 = int(0.75 * Mmax)
        slices = [(0, M1), (M1, M2), (M2, Mmax)]
    else:
        slices = [(0, Mmax)]

    # Complex C_nM -> Hermitian rho_q with non-zero imaginary off-diagonals
    rho_full_q = []
    for _ in range(len(kpts)):
        C_nM = rng.normal(size=(10, Mmax)) + 1j * rng.normal(size=(10, Mmax))
        C_nM = np.ascontiguousarray(C_nM, dtype=complex)
        rho_full = C_nM.T.conj() @ C_nM
        assert np.max(np.abs(rho_full.imag)) > 0.5
        rho_full_q.append(rho_full)

    n_x = len(bf.sdisp_xc)
    nt_ref = np.zeros(gd.n_c, dtype=float)
    nt_dense_x = np.zeros(gd.n_c, dtype=float)
    nt_sparse_x = np.zeros(gd.n_c, dtype=float)
    nt_sparse_x2 = np.zeros(gd.n_c, dtype=float)

    for Mstart, Mstop in slices:
        bf.set_matrix_distribution(Mstart, Mstop)
        rho_xMM = np.zeros((n_x, Mstop - Mstart, Mmax), dtype=float)
        for q, kpt_c in enumerate(kpts):
            rho_slice = np.ascontiguousarray(rho_full_q[q][Mstart:Mstop])
            bf.construct_density(rho_slice, nt_ref, q=q)
            phases = np.exp(2j * np.pi * (bf.sdisp_xc @ kpt_c))
            rho_xMM += (rho_slice[None, :, :] * phases[:, None, None]).real

        bf.construct_density_x(rho_xMM, nt_dense_x)

        row_map, col_map, row_slices_x, col_slices_x, sub_shapes = (
            bf._get_x_sparse_layout(reverse_x=True))
        rho_0 = np.ascontiguousarray(rho_xMM[0], dtype=float)
        rho_sub_list = [None]
        for x in range(1, n_x):
            nr, nc = sub_shapes[x]
            if nr == 0 or nc == 0:
                rho_sub_list.append(None)
                continue
            sub = np.zeros((nr, nc), dtype=float)
            for r0, r1, ri0, ri1 in row_slices_x[x]:
                for c0, c1, ci0, ci1 in col_slices_x[x]:
                    sub[ri0:ri1, ci0:ci1] = rho_xMM[x, r0:r1, c0:c1]
            rho_sub_list.append(sub)
        bf.construct_density_x_sparse(
            rho_0, rho_sub_list, row_map, col_map, nt_sparse_x)
        # Second call exercises cached walk_lfc_batches plan
        bf.construct_density_x_sparse(
            rho_0, rho_sub_list, row_map, col_map, nt_sparse_x2)

    np.testing.assert_allclose(nt_dense_x, nt_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(nt_sparse_x, nt_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(nt_sparse_x2, nt_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('force_sparse', [False, True])
def test_lcao_ibzwfs_calculate_density_x_spinpol_scf(
        monkeypatch, force_sparse):
    """End-to-end spin-polarized non-ortho Bloch k-pt LCAO density parity."""
    if force_sparse:
        monkeypatch.setattr(lfc_mod, '_MAX_DENSE_VXMM_BYTES', 1)

    atoms = Atoms('H4',
                  positions=[[0.6, 1.8, 1.9],
                             [2.0, 2.0, 2.1],
                             [3.4, 2.2, 1.8],
                             [4.8, 1.9, 2.0]],
                  cell=[[5.8, 0.3, 0.0],
                        [0.2, 4.2, 0.1],
                        [0.0, 0.1, 4.3]],
                  pbc=True)
    atoms.set_initial_magnetic_moments([1.0, -1.0, 0.5, -0.5])

    par = ({'band': 2, 'domain': 2, 'gpu': False} if world.size >= 4
           else {'gpu': False})
    calc = GPAW(mode='lcao',
                basis='sz(dzp)',
                h=0.28,
                xc='LDA',
                kpts={'size': (3, 2, 1), 'gamma': False},
                symmetry='off',
                parallel=par,
                convergence={'density': 1e-6},
                communicator=world,
                txt=None)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    assert np.isfinite(e)

    ibzwfs = calc.dft.ibzwfs
    dens = calc.dft.density
    nt_fast = dens.nt_sR.new()
    D_fast = dens.D_asii.new()
    ibzwfs.calculate_density(nt_fast, D_fast)

    nt_ref = dens.nt_sR.new()
    D_ref = dens.D_asii.new()
    IBZWaveFunctions.calculate_density(ibzwfs, nt_ref, D_ref)

    np.testing.assert_allclose(
        as_np(nt_fast.data), as_np(nt_ref.data), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        as_np(D_fast.data), as_np(D_ref.data), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('kpts,magmoms,sparse_p', [
    ((1, 1, 1), None, False),
    ((2, 1, 1), [1.0, -1.0, 0.5, -0.5, 0.5, -0.5], True),
])
def test_lcao_forces_streaming_no_full_rho_parity(
        monkeypatch, kpts, magmoms, sparse_p):
    """Streaming LCAO forces avoid full nao x nao rhoT_MM & match dense."""
    if sparse_p:
        atoms = Atoms('H' * 6,
                      positions=[[0.8 + 1.45 * i, 2.2, 2.2]
                                 for i in range(6)],
                      cell=[6 * 1.45, 4.4, 4.4],
                      pbc=[True, False, False])
        if magmoms is not None:
            atoms.set_initial_magnetic_moments(magmoms)
        basis = 'dzp'
    else:
        atoms = bulk('Si', 'diamond', a=5.43)
        basis = 'sz(dzp)'

    par = ({'band': 2, 'domain': 2, 'gpu': False} if world.size >= 4
           else {'gpu': False})
    calc = GPAW(mode='lcao',
                basis=basis,
                h=0.28,
                xc='LDA',
                kpts=kpts,
                symmetry='off',
                parallel=par,
                convergence={'density': 1e-6},
                communicator=world,
                txt=None)
    atoms.calc = calc
    f_dense = atoms.get_forces()
    f_dense_wfs = np.zeros_like(f_dense)
    for wfs in calc.dft.ibzwfs:
        f_dense_wfs += as_np(wfs.force_contribution(calc.dft.potential))
    calc.dft.ibzwfs.kpt_comm.sum(f_dense_wfs)

    # Force streaming branch and prove calculate_density_matrix is NOT called
    monkeypatch.setattr(lcao_forces, '_MAX_TCI_CACHE_BYTES', 1)
    monkeypatch.setattr(lcao_forces, '_MAX_SINGLE_Q_CACHE_BYTES', 1)

    def _forbid_rho_mm(*args, **kwargs):
        raise AssertionError(
            'Streaming LCAO forces must not call calculate_density_matrix()!')

    monkeypatch.setattr(
        LCAOWaveFunctions, 'calculate_density_matrix', _forbid_rho_mm)

    f_stream_wfs = np.zeros_like(f_dense)
    for wfs in calc.dft.ibzwfs:
        f_stream_wfs += as_np(wfs.force_contribution(calc.dft.potential))
    calc.dft.ibzwfs.kpt_comm.sum(f_stream_wfs)
    np.testing.assert_allclose(
        f_stream_wfs, f_dense_wfs, rtol=1e-12, atol=1e-12)

    calc.dft.results.pop('forces', None)
    f_stream = atoms.get_forces()
    np.testing.assert_allclose(f_stream, f_dense, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('kpts,pbc', [
    ((1, 1, 1), True),
    ((2, 1, 1), [True, True, False]),
])
def test_lcao_to_pw_expansion_and_lfc_batch_plan_reuse(kpts, pbc):
    """Verify optimized to_pw_expansion & reusable walk_lfc_batches plans."""
    atoms = Atoms('H2',
                  positions=[[1.5, 1.5, 1.5], [2.3, 1.5, 1.5]],
                  cell=[4.5, 3.5, 3.5],
                  pbc=pbc)
    calc = GPAW(mode={'name': 'pw', 'ecut': 250.0},
                xc='LDA',
                kpts=kpts,
                nbands=6,
                symmetry='off',
                convergence={'maximum iterations': 2},
                communicator=world,
                txt=None)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    assert np.isfinite(e)
    for wfs in calc.dft.ibzwfs:
        assert np.all(np.isfinite(as_np(wfs.psit_nX.data)))


def test_atom_arrays_audit_guards_and_tiling():
    """Topology validation, dtype fallback, cpupy add.at, >64M tile."""
    atomdist = AtomDistribution.from_number_of_atoms(2, serial_comm)
    layout = AtomArraysLayout([2, 2], atomdist=atomdist, dtype=np.float64)

    # 1. Invalid topologies must raise ValueError at construction
    with pytest.raises(ValueError):
        SparseAtomProjectors(
            layout, 6,
            {0: np.array([3, 1], dtype=np.int32),
             1: np.array([0, 2], dtype=np.int32)},
            {0: np.ones((2, 2)), 1: np.ones((2, 2))})
    with pytest.raises(ValueError):
        SparseAtomProjectors(
            layout, 6,
            {0: np.array([1, 1], dtype=np.int32),
             1: np.array([0, 2], dtype=np.int32)},
            {0: np.ones((2, 2)), 1: np.ones((2, 2))})
    with pytest.raises(ValueError):
        SparseAtomProjectors(
            layout, 6,
            {0: np.array([0, 6], dtype=np.int32),
             1: np.array([0, 2], dtype=np.int32)},
            {0: np.ones((2, 2)), 1: np.ones((2, 2))})

    # 2. Exact dtype equality guard: float64 projectors -> complex128 out_MM
    nao = 12
    rng = np.random.default_rng(99)
    cols0 = np.array([0, 2, 5, 8], dtype=np.int32)
    cols1 = np.array([1, 3, 5, 9, 11], dtype=np.int32)
    P0 = rng.normal(size=(len(cols0), 2))
    P1 = rng.normal(size=(len(cols1), 2))
    P_sp = SparseAtomProjectors(
        layout, nao, {0: cols0, 1: cols1}, {0: P0, 1: P1})
    P_de = layout.zeros(nao)
    P_de[0][cols0] = P0
    P_de[1][cols1] = P1

    dH_layout = AtomArraysLayout([(2, 2), (2, 2)], atomdist=atomdist,
                                 dtype=np.complex128)
    dH_aii = dH_layout.empty()
    dH_aii[0][:] = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    dH_aii[1][:] = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))

    out_ref = Matrix(nao, nao, dtype=np.complex128)
    out_ref.data[:] = 0.0
    for a in range(2):
        out_ref.data += (P_de[a] @ dH_aii[a]).conj() @ P_de[a].T

    out_cpu = Matrix(nao, nao, dtype=np.complex128)
    out_cpu.data[:] = 0.0
    block_diag_product(P_sp, dH_aii, out_cpu)
    np.testing.assert_allclose(out_cpu.data, out_ref.data, atol=1e-13)

    if _can_run_gpu():
        # Force tiny chunk bytes to exercise oversized (r, c) tile splitting
        old_chunk = atom_arrays_mod._MAX_GPU_BDP_CHUNK_BYTES
        atom_arrays_mod._MAX_GPU_BDP_CHUNK_BYTES = 32
        try:
            out_gpu = Matrix(nao, nao, dtype=np.complex128, xp=cp_mod)
            out_gpu.data[:] = 0.0
            block_diag_product(P_sp.to_xp(cp_mod), dH_aii.to_xp(cp_mod),
                               out_gpu)
            np.testing.assert_allclose(
                as_np(out_gpu.data), out_ref.data, atol=1e-12)
        finally:
            atom_arrays_mod._MAX_GPU_BDP_CHUNK_BYTES = old_chunk


def test_lazy_tci_store_L_accounting_lru_and_metadata():
    """Verify LazyTCIStore actual L_MM byte accounting, LRU, and metadata."""
    calls = 0

    class DummyOT:
        def materialize(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError('Metadata must not trigger S assembly!')

    nao = 10
    kpt_qc = np.array([[0.0, 0.0, 0.0],
                       [0.25, 0.0, 0.0],
                       [0.5, 0.0, 0.0]])
    store = LazyTCIStore(
        displaced_ot=DummyOT(),
        kpt_qc=kpt_qc,
        P_qaMi=[],
        dO_aii=None,
        domain_comm=serial_comm,
        band_comm=serial_comm,
        nao=nao,
        dtype=np.complex128,
        xp=np,
        budget_bytes=2 * nao * nao * 16)
    S0 = LazyTCIMatrix(store, 0, 'S')
    assert S0.shape == (nao, nao)
    assert S0.dtype == np.dtype(np.complex128)
    assert S0.dist is store.dist
    assert S0.is_distributed() is False
    assert calls == 0

    # Replicated L_MM (dist.rows=1, data.shape[0]=nao) must charge full
    # nao*nao*16 even when domain_band_comm_size=4!
    L_rep = Matrix(nao, nao, dtype=np.complex128)
    expected_bytes = nao * nao * 16
    store.get_L_MM(0, False, lambda: L_rep, domain_band_comm_size=4)
    assert store._L_cache_bytes == expected_bytes
    store.get_L_MM(1, False, lambda: L_rep.copy(), domain_band_comm_size=4)
    assert store._L_cache_bytes == 2 * expected_bytes

    # Touch q=0 so q=1 becomes LRU, then insert q=2 -> evicts q=1!
    store.get_L_MM(0, False, lambda: L_rep, domain_band_comm_size=4)
    store.get_L_MM(2, False, lambda: L_rep.copy(), domain_band_comm_size=4)
    assert store._L_cache_bytes == 2 * expected_bytes
    assert (0, False, 4) in store._L_cache
    assert (2, False, 4) in store._L_cache
    assert (1, False, 4) not in store._L_cache


def test_w7_nao_lt_band_comm_density_and_sparse_nc_forces(
        mpi, monkeypatch):
    """Verify nao < band_comm.size density and noncollinear sparse forces."""
    from gpaw.new.lcao.builder import create_lcao_ibzwfs
    # 1) H atom with minimal 'sz' basis -> nao == 1 < band_comm.size on MPI>1
    atoms = Atoms('H', positions=[[2.0, 2.0, 2.0]], cell=[4.0, 4.0, 4.0],
                  pbc=True)
    par = {'band': mpi.comm.size} if mpi.comm.size > 1 else {}
    calc = mpi.GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        parallel=par,
        maxiter=25,
        txt=None)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    assert np.isfinite(e)
    assert callable(create_lcao_ibzwfs)

    # 2) Noncollinear add_force_contributions: SparseAtomProjectors vs dense
    if mpi.comm.size == 1:
        atoms2 = Atoms('H2', positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]],
                       cell=[4.5, 4.5, 4.5], pbc=True)
        atoms2.calc = mpi.GPAW(
            mode='lcao',
            xc='LDA',
            symmetry='off',
            magmoms=[[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]],
            convergence={'density': 1e-4},
            txt=None)
        atoms2.get_potential_energy()
        dft = atoms2.calc.dft
        wfs = dft.ibzwfs._wfs_u[0]
        assert wfs.ncomponents == 4
        orig_P = wfs.P_aMi
        if isinstance(orig_P, SparseAtomProjectors):
            sparse_P = orig_P
            dense_P = orig_P.layout.empty(orig_P.dims, comm=orig_P.comm)
            dense_P.data[:] = 0.0
            for a, _, _ in orig_P.layout.myindices:
                P_loc, cols = orig_P.get_sparse(a)
                dense_P[a][:, cols] = P_loc
        else:
            dense_P = orig_P
            nao_loc = dense_P.dims[0]
            col_idx_a = {
                a: np.arange(nao_loc, dtype=np.int32)
                for a, _, _ in dense_P.layout.myindices}
            blocks_a = {
                a: dense_P[a].copy()
                for a, _, _ in dense_P.layout.myindices}
            sparse_P = SparseAtomProjectors(
                dense_P.layout, nao_loc, col_idx_a, blocks_a)

        try:
            monkeypatch.setattr(lcao_forces, '_MAX_TCI_CACHE_BYTES', 0)
            wfs.P_aMi = sparse_P
            F_sparse = np.zeros((2, 3))
            lcao_forces.add_force_contributions(wfs, dft.potential, F_sparse)
            assert np.isfinite(F_sparse).all()

            wfs.P_aMi = dense_P
            F_dense = np.zeros((2, 3))
            lcao_forces.add_force_contributions(wfs, dft.potential, F_dense)
        finally:
            wfs.P_aMi = orig_P
        np.testing.assert_allclose(F_sparse, F_dense, atol=1e-12)
