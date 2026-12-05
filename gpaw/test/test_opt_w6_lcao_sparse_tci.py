import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.new.lcao.builder as lcao_builder
from gpaw import GPAW
from gpaw.core.atom_arrays import (AtomArraysLayout, AtomDistribution,
                                   SparseAtomProjectors, block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cupy as cp_mod, cupy_is_fake
from gpaw.lfc import BasisFunctions
from gpaw.mpi import serial_comm, world
from gpaw.new.c import GPU_ENABLED
from gpaw.new.lcao.builder import LazyTCIMatrix
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.spline import Spline
from gpaw.utilities.timing import NullTimer


def _can_run_gpu() -> bool:
    try:
        has_real_cuda = (not cupy_is_fake) and bool(
            cp_mod.cuda.is_available())
    except Exception:
        has_real_cuda = False
    return (not GPU_ENABLED and cupy_is_fake) or has_real_cuda


def _run_lcao(atoms, monkeypatch=None, *,
              force_lazy_st=False, kpts=(1, 1, 1), magmoms=None,
              parallel=None, basis='dzp', h=0.28, xc='LDA',
              convergence=None):
    if monkeypatch is not None and force_lazy_st:
        monkeypatch.setattr(lcao_builder, '_MAX_DENSE_ST_BYTES', 1)

    kw = dict(mode='lcao',
              basis=basis,
              h=h,
              symmetry='off',
              xc=xc,
              parallel=parallel or {'gpu': False},
              communicator=world,
              txt=None)
    if kpts != (1, 1, 1):
        kw['kpts'] = kpts
    if magmoms is not None:
        kw['magmoms'] = magmoms
    if convergence is not None:
        kw['convergence'] = convergence
    a = atoms.copy()
    a.calc = GPAW(**kw)
    e = a.get_potential_energy()
    f = a.get_forces()
    return e, f, a.calc


@pytest.mark.parametrize('kpts', [(1, 1, 1), (3, 1, 1)])
def test_lazy_st_dense_parity_scf_and_forces(monkeypatch, kpts):
    """Exact <1e-12 SCF energy & force parity for lazy S_qMM / T_qMM."""
    atoms = bulk('Si', 'diamond', a=5.43)
    e_dense, f_dense, calc_dense = _run_lcao(
        atoms, kpts=kpts, basis='sz(dzp)', h=0.25)
    wfs_dense = calc_dense.dft.ibzwfs._wfs_u[0]
    assert not isinstance(wfs_dense.S_MM, LazyTCIMatrix)
    assert not isinstance(wfs_dense.T_MM, LazyTCIMatrix)

    e_lazy, f_lazy, calc_lazy = _run_lcao(
        atoms, monkeypatch, force_lazy_st=True, kpts=kpts, basis='sz(dzp)',
        h=0.25)
    for wfs_d, wfs_l in zip(calc_dense.dft.ibzwfs, calc_lazy.dft.ibzwfs):
        assert isinstance(wfs_l.S_MM, LazyTCIMatrix)
        assert isinstance(wfs_l.T_MM, LazyTCIMatrix)
        assert wfs_l.S_MM.shape == wfs_d.S_MM.shape
        assert wfs_l.T_MM.shape == wfs_d.T_MM.shape
        assert np.allclose(as_np(wfs_l.S_MM.data), as_np(wfs_d.S_MM.data),
                           rtol=1e-12, atol=1e-12)
        assert np.allclose(as_np(wfs_l.T_MM.data), as_np(wfs_d.T_MM.data),
                           rtol=1e-12, atol=1e-12)
        # Budget=1 enforces zero retained matrices in cache
        assert len(wfs_l.S_MM.store._cache) == 0
        assert len(wfs_l.S_MM.store._L_cache) == 0

    assert abs(e_lazy - e_dense) < 1e-12
    assert np.allclose(f_lazy, f_dense, rtol=1e-10, atol=1e-10)

    # Exercise move() with lazy S_MM / T_MM
    pos = atoms.get_positions().copy()
    pos[0, 2] += 0.05
    calc_lazy.atoms.set_positions(pos)
    e_moved = calc_lazy.get_potential_energy()
    assert np.isfinite(e_moved)


def test_lazy_st_spin_polarized_and_memory_scaling(monkeypatch):
    """Spin-polarized lazy S_qMM/T_qMM parity and O(nnz) TCI memory."""
    atoms = Atoms('H' * 8,
                  positions=[[1.0 + 1.4 * i, 2.5, 2.5] for i in range(8)],
                  cell=[8 * 1.4, 5.0, 5.0],
                  pbc=[True, False, False])
    magmoms = [1.0 if i % 2 == 0 else -1.0 for i in range(8)]

    e_d, f_d, _ = _run_lcao(atoms, kpts=(2, 1, 1), magmoms=magmoms,
                            basis='sz(dzp)', h=0.28)
    e_l, f_l, calc_l = _run_lcao(atoms, monkeypatch, force_lazy_st=True,
                                 kpts=(2, 1, 1), magmoms=magmoms,
                                 basis='sz(dzp)', h=0.28)
    assert abs(e_l - e_d) < 1e-11
    assert np.allclose(f_l, f_d, rtol=1e-10, atol=1e-10)

    # Verify DisplacedOverlapKinetic memory is O(nnz), independent of nq
    wfs0 = calc_l.dft.ibzwfs._wfs_u[0]
    assert isinstance(wfs0.S_MM, LazyTCIMatrix)
    tciexp = calc_l.dft.ibzwfs.tciexpansions
    kpts_many = (np.linspace(0.0, 0.5, 64)[:, None] *
                 np.array([[1.0, 0.0, 0.0]]))
    many_many = tciexp.get_manytci_calculator(
        wfs0.setups, calc_l.dft.ibzwfs.grid._gd, wfs0.relpos_ac,
        kpts_many, complex, NullTimer())
    disp_ot = many_many.displaced_O_T(serial_comm, 0, wfs0.setups.nao, True)
    stored_bytes = sum(
        blk.nbytes for blks in disp_ot.O_blocks_x for _, _, _, _, blk in blks)
    dense_bytes = 64 * (wfs0.setups.nao ** 2) * 16
    assert stored_bytes < dense_bytes / 10
    mat_q = disp_ot.materialize('O', kpts_many[7], complex)
    assert mat_q.shape == (wfs0.setups.nao, wfs0.setups.nao)


def test_lazy_st_mpi_band_domain_and_noncollinear(monkeypatch):
    """MPI band_comm=2, domain_comm=2, and noncollinear SOC parity."""
    if world.size >= 4:
        atoms = Atoms('H' * 8,
                      positions=[[1.0 + 1.4 * i, 2.5, 2.5] for i in range(8)],
                      cell=[8 * 1.4, 5.0, 5.0],
                      pbc=True)
        for par in [{'band': 2, 'domain': 2, 'gpu': False},
                    {'band': 2, 'kpt': 2, 'gpu': False}]:
            e_d, f_d, _ = _run_lcao(atoms, kpts=(2, 1, 1), basis='sz(dzp)',
                                    h=0.28, parallel=par)
            e_l, f_l, calc_l = _run_lcao(atoms, monkeypatch,
                                         force_lazy_st=True, kpts=(2, 1, 1),
                                         basis='sz(dzp)', h=0.28, parallel=par)
            assert isinstance(calc_l.dft.ibzwfs._wfs_u[0].S_MM, LazyTCIMatrix)
            assert abs(e_l - e_d) < 1e-11
            assert np.allclose(f_l, f_d, rtol=1e-9, atol=1e-9)

    # Non-collinear SOC parity with lazy S_qMM / T_qMM (serial)
    if world.size == 1:
        d_o2 = 1.21
        o2 = Atoms('O2',
                   positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 3.0 + d_o2]],
                   cell=[6.0, 6.0, 8.0], pbc=True)
        e_nd, f_nd, _ = _run_lcao(
            o2, kpts=(2, 1, 1), basis='sz(dzp)', h=0.28,
            magmoms=[[0.5, 0.3, 0.7], [-0.5, 0.3, 0.7]],
            parallel={'gpu': False},
            convergence={'density': 1e-6})
        e_nl, f_nl, calc_nl = _run_lcao(
            o2, monkeypatch, force_lazy_st=True,
            kpts=(2, 1, 1), basis='sz(dzp)', h=0.28,
            magmoms=[[0.5, 0.3, 0.7], [-0.5, 0.3, 0.7]],
            parallel={'gpu': False},
            convergence={'density': 1e-6})
        assert isinstance(calc_nl.dft.ibzwfs._wfs_u[0].S_MM, LazyTCIMatrix)
        assert abs(e_nl - e_nd) < 1e-11
        assert np.allclose(f_nl, f_nd, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('dh_on_gpu', [False, True])
def test_gpu_batched_sparse_projectors_parity(dtype, dh_on_gpu):
    """Batched GPU SparseAtomProjectors block_diag_product and project()."""
    if not _can_run_gpu():
        pytest.skip('No GPU or cpupy backend active')

    nao = 42
    nat = 12
    rng = np.random.default_rng(101 if dtype == np.float64 else 202)
    ni_a = [2 + (a % 4) for a in range(nat)]
    atomdist = AtomDistribution.from_number_of_atoms(nat, serial_comm)
    layout = AtomArraysLayout(ni_a, atomdist=atomdist, dtype=dtype)
    dH_layout = AtomArraysLayout([(ni, ni) for ni in ni_a],
                                 atomdist=atomdist, dtype=dtype)
    dH_aii = dH_layout.empty()

    col_idx_a = {}
    blocks_a = {}
    P_dense = layout.zeros(nao)
    for a in range(nat):
        # Varied column counts to trigger multiple buckets & padding
        ncol = 7 + (a * 5) % 15
        cols = np.sort(rng.choice(nao, size=ncol, replace=False)).astype(
            np.intc)
        ni = ni_a[a]
        P_loc = rng.normal(size=(ncol, ni))
        dH = rng.normal(size=(ni, ni))
        if dtype == np.complex128:
            P_loc = P_loc + 1j * rng.normal(size=(ncol, ni))
            dH = dH + 1j * rng.normal(size=(ni, ni))
            # Leave non-Hermitian for complex to verify exact .conj() order
        col_idx_a[a] = cols
        blocks_a[a] = np.ascontiguousarray(P_loc, dtype=dtype)
        dH_aii[a][:] = dH
        P_dense[a][cols] = P_loc

    P_sp_cpu = SparseAtomProjectors(layout, nao, col_idx_a, blocks_a)
    out_ref = Matrix(nao, nao, dtype=dtype)
    out_ref.data[:] = 0.0
    block_diag_product(P_dense, dH_aii, out_ref)

    P_sp_gpu = P_sp_cpu.to_xp(cp_mod)
    dH_arg = dH_aii.to_xp(cp_mod) if dh_on_gpu else dH_aii

    # Full matrix
    out_gpu = Matrix(nao, nao, dtype=dtype, xp=cp_mod)
    out_gpu.data[:] = 0.0
    block_diag_product(P_sp_gpu, dH_arg, out_gpu)
    np.testing.assert_allclose(as_np(out_gpu.data), out_ref.data, atol=1e-12)
    # Second call exercises cached GPU batches
    out_gpu.data[:] = 0.0
    block_diag_product(P_sp_gpu, dH_arg, out_gpu)
    np.testing.assert_allclose(as_np(out_gpu.data), out_ref.data, atol=1e-12)

    # Row-sliced distribution (simulating band_comm > 1)
    M1, M2 = 9, 27
    out_sub = Matrix(M2 - M1, nao, dtype=dtype, xp=cp_mod)
    out_sub.data[:] = 0.0
    orig_range = out_sub.dist.my_row_range
    out_sub.dist.my_row_range = lambda: (M1, M2)
    try:
        block_diag_product(P_sp_gpu, dH_arg, out_sub)
    finally:
        out_sub.dist.my_row_range = orig_range
    np.testing.assert_allclose(
        as_np(out_sub.data), out_ref.data[M1:M2], atol=1e-12)

    # Batched GPU SparseAtomProjectors.project()
    nbands = 10
    C_nM_np = rng.normal(size=(nbands, nao))
    if dtype == np.complex128:
        C_nM_np = C_nM_np + 1j * rng.normal(size=(nbands, nao))
    C_nM_np = np.ascontiguousarray(C_nM_np, dtype=dtype)
    P_ani_ref = np.zeros((nbands, layout.mysize), dtype=dtype)
    P_sp_cpu.project(C_nM_np, P_ani_ref)

    P_ani_gpu = cp_mod.empty((nbands, layout.mysize), dtype=dtype)
    P_sp_gpu.project(cp_mod.asarray(C_nM_np), P_ani_gpu)
    np.testing.assert_allclose(as_np(P_ani_gpu), P_ani_ref, atol=1e-12)


def test_gpu_lcao_scf_and_forces_with_lazy_st(monkeypatch):
    """GPU (cpupy/CUDA) LCAO SCF, density matrix, forces, and lazy S/T."""
    if not _can_run_gpu():
        pytest.skip('No GPU or cpupy backend active')
    if world.size > 1:
        pytest.skip('Serial GPU test')

    atoms = Atoms('H' * 14,
                  positions=[[1.2 + 1.4 * i, 2.4, 2.4] for i in range(14)],
                  cell=[1.4 * 14 + 2.4, 4.8, 4.8],
                  pbc=[True, False, False])
    e_cpu, f_cpu, _ = _run_lcao(
        atoms, kpts=(2, 1, 1), basis='dzp', h=0.32,
        parallel={'gpu': False}, convergence={'density': 1e-5})
    e_gpu, f_gpu, calc_gpu = _run_lcao(
        atoms, monkeypatch, force_lazy_st=True,
        kpts=(2, 1, 1), basis='dzp', h=0.32,
        parallel={'gpu': True}, convergence={'density': 1e-5})
    assert isinstance(calc_gpu.dft.ibzwfs._wfs_u[0].S_MM, LazyTCIMatrix)
    assert isinstance(calc_gpu.dft.ibzwfs._wfs_u[0].P_aMi,
                      SparseAtomProjectors)
    assert abs(e_gpu - e_cpu) < 1e-10
    assert np.allclose(f_gpu, f_cpu, rtol=1e-8, atol=1e-8)

    # Verify GPU calculate_density_matrix parity with transposed/eigs flags
    wfs_g = calc_gpu.dft.ibzwfs._wfs_u[0]
    rho_g = as_np(wfs_g.calculate_density_matrix())
    rho_gt = as_np(wfs_g.calculate_density_matrix(transposed=True))
    np.testing.assert_allclose(rho_gt, rho_g.conj(), atol=1e-12)
    erho_g = as_np(wfs_g.calculate_density_matrix(eigs=True))
    erho_gt = as_np(
        wfs_g.calculate_density_matrix(eigs=True, transposed=True))
    np.testing.assert_allclose(erho_gt, erho_g.conj(), atol=1e-12)


@pytest.mark.parametrize('bloch', [False, True])
def test_cpp_lfc_construct_density_and_potential_large_nm(bloch):
    """Verify C++ construct_density & pot_matrices for nM > 320."""
    if world.size > 1:
        pytest.skip('Serial C++ kernel test')
    a = 12.0
    gd = GridDescriptor((24, 24, 24), [a, a, a], pbc_c=True, comm=serial_comm)
    kpts = (np.array([[0.12, -0.22, 0.31]]) if bloch
            else np.array([[0.0, 0.0, 0.0]]))
    kd = KPointDescriptor(kpts) if bloch else None
    dtype = complex if bloch else float
    splines = [Spline.from_data(l, 2.2, np.linspace(1.0, 0.0, 30)**2)
               for l in range(3)]  # 9 functions/atom -> 38 atoms = 342 > 320
    natoms = 38
    rng = np.random.default_rng(314)
    spos_ac = rng.uniform(0.05, 0.95, size=(natoms, 3))
    bf = BasisFunctions(gd, [splines] * natoms, kd=kd, dtype=dtype)
    bf.set_positions(spos_ac)
    M = bf.Mmax
    assert M > 320

    C_nM = rng.normal(size=(20, M))
    if bloch:
        C_nM = C_nM + 1j * rng.normal(size=(20, M))
    C_nM = np.ascontiguousarray(C_nM, dtype=dtype)
    rho_MM = np.ascontiguousarray(C_nM.T.conj() @ C_nM, dtype=dtype)

    nt_part_sum = np.zeros(gd.n_c, dtype=float)
    for Mstart, Mstop in [(0, 120), (120, 240), (240, M)]:
        bf.set_matrix_distribution(Mstart, Mstop)
        nt_fast = np.zeros(gd.n_c, dtype=float)
        bf.construct_density(rho_MM[Mstart:Mstop], nt_fast, q=0)
        nt_part_sum += nt_fast

    psi_nG = np.zeros((20,) + tuple(gd.n_c), dtype=dtype)
    bf.lcao_to_grid(C_nM, psi_nG, q=0)
    nt_ref = np.sum((psi_nG.conj() * psi_nG).real, axis=0)
    np.testing.assert_allclose(nt_part_sum, nt_ref, rtol=1e-11, atol=1e-11)

    bf.set_matrix_distribution(0, M)
    nt_full = np.zeros(gd.n_c, dtype=float)
    bf.construct_density(rho_MM, nt_full, q=0)
    np.testing.assert_allclose(nt_full, nt_ref, rtol=1e-11, atol=1e-11)

    vt_G = rng.uniform(0.5, 1.5, size=gd.n_c)
    Vt_xMM = bf.calculate_potential_matrices(vt_G)
    assert np.all(np.isfinite(Vt_xMM))
