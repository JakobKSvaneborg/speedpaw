import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.core.atom_arrays as atom_arrays_mod
import gpaw.new.lcao.builder as lcao_builder
from gpaw import GPAW
from gpaw.core.atom_arrays import (AtomArraysLayout, AtomDistribution,
                                   SparseAtomProjectors, block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cupy as cp_mod, cupy_is_fake
from gpaw.lfc import BasisFunctions
from gpaw.mpi import serial_comm, world
from gpaw.new.c import GPU_ENABLED
from gpaw.new.lcao.builder import LazyTCIMatrix, LazyTCIStore
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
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


def test_lazy_tci_complex64_bloch_phases_and_proxy(monkeypatch):
    """np.complex64 LazyTCIMatrix preserves non-Gamma Bloch phases & proxy."""
    atoms = bulk('Si', 'diamond', a=5.43)
    kpts = [(0.17, -0.23, 0.31)]
    _, _, calc = _run_lcao(
        atoms, kpts=kpts, basis='sz(dzp)', h=0.28,
        convergence={'density': 1e-4})
    ibzwfs = calc.dft.ibzwfs
    wfs0 = ibzwfs._wfs_u[0]

    monkeypatch.setattr(lcao_builder, '_MAX_DENSE_ST_BYTES', 256 * 1024 * 1024)
    S_ref, T_ref, _, _, _ = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, np.complex128, wfs0.setups, np, nspins=1)
    S_c64_d, T_c64_d, P_c64, _, tci_deriv = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, np.complex64, wfs0.setups, np, nspins=1)
    assert not isinstance(S_c64_d[0], LazyTCIMatrix)

    monkeypatch.setattr(lcao_builder, '_MAX_DENSE_ST_BYTES', 1)
    S_c64_l, T_c64_l, _, _, _ = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, np.complex64, wfs0.setups, np, nspins=1)
    assert isinstance(S_c64_l[0], LazyTCIMatrix)
    assert isinstance(T_c64_l[0], LazyTCIMatrix)
    assert S_c64_l[0].dtype == np.dtype(np.complex64)
    assert T_c64_l[0].dtype == np.dtype(np.complex64)

    s_lazy_full = S_c64_l[0].gather(broadcast=True).data
    t_lazy_full = T_c64_l[0].gather(broadcast=True).data
    s_dense_full = S_c64_d[0].gather(broadcast=True).data
    t_dense_full = T_c64_d[0].gather(broadcast=True).data
    s_ref_full = S_ref[0].gather(broadcast=True).data
    t_ref_full = T_ref[0].gather(broadcast=True).data

    t_tot = t_lazy_full.copy()
    ibzwfs.domain_comm.sum(t_tot)
    assert np.max(np.abs(s_lazy_full.imag)) > 1e-3
    assert np.max(np.abs(t_tot.imag)) > 1e-3
    np.testing.assert_allclose(
        s_lazy_full, s_dense_full, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        t_lazy_full, t_dense_full, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        s_lazy_full, s_ref_full, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        t_lazy_full, t_ref_full, rtol=1e-5, atol=1e-5)

    # Verify LazyTCIMatrix read-only attribute/method forwarding
    S_c128_l, T_c128_l, _, _, _ = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, np.complex128, wfs0.setups, np, nspins=1)
    assert S_c64_l[0].myshape == S_c64_d[0].dist.shape
    assert S_c64_l[0].is_distributed() == S_c64_d[0].is_distributed()
    prod_l = S_c128_l[0].multiply(T_c128_l[0])
    prod_d = S_ref[0].multiply(T_ref[0])
    np.testing.assert_allclose(
        prod_l.gather(broadcast=True).data,
        prod_d.gather(broadcast=True).data, rtol=1e-12, atol=1e-12)
    dst = S_ref[0].new()
    S_c128_l[0].redist(dst)
    np.testing.assert_allclose(dst.data, S_ref[0].data, rtol=1e-12, atol=1e-12)
    with pytest.raises(AttributeError):
        _ = S_c64_l[0].invcholesky

    # Single-precision density matrix MPI broadcast dtype check
    nao = wfs0.setups.nao
    C_sp = Matrix(wfs0.nbands, nao, dtype=np.complex64,
                  dist=(wfs0.band_comm, wfs0.band_comm.size, 1))
    C_sp.data[:] = wfs0.C_nM.data.astype(np.complex64)
    wfs_sp = LCAOWaveFunctions(
        setups=wfs0.setups,
        tci_derivatives=tci_deriv,
        basis=wfs0.basis,
        C_nM=C_sp,
        S_MM=S_c64_l[0],
        T_MM=T_c64_l[0],
        P_aMi=P_c64[0],
        relpos_ac=wfs0.relpos_ac,
        atomdist=wfs0.atomdist,
        domain_band_comm=wfs0.domain_band_comm,
        kpt_c=wfs0.kpt_c,
        spin=wfs0.spin,
        q=wfs0.q,
        k=wfs0.k,
        weight=wfs0.weight,
        ncomponents=wfs0.ncomponents)
    wfs_sp.eig_n = wfs0.eig_n.copy()
    wfs_sp._occ_n = wfs0.occ_n.copy()
    rho_sp = wfs_sp.calculate_density_matrix()
    assert rho_sp.dtype == np.dtype(np.complex64)


def test_lazy_st_rank_invariant_uneven_nao_and_eviction(monkeypatch):
    """Rank-invariant use_lazy_st and LazyTCIStore accounting for odd nao."""
    # 7 H atoms with sz(dzp) -> nao = 7 (prime, uneven across band_comm >= 2)
    atoms = Atoms('H' * 7,
                  positions=[[1.0 + 1.45 * i, 2.5, 2.5] for i in range(7)],
                  cell=[7 * 1.45, 5.0, 5.0],
                  pbc=[True, False, False])
    magmoms = [1.0 if i % 2 == 0 else -1.0 for i in range(7)]
    band_sz = 2 if world.size >= 2 else 1
    dom_sz = max(1, world.size // band_sz)
    par = {'band': band_sz, 'domain': dom_sz, 'gpu': False}

    # Choose threshold right between rank-min and rank-max row counts for nao=7
    nao = 7
    nq = 2
    itemsize = 16  # complex128 for kpts=(2, 1, 1)
    myM_max = -(-nao // band_sz)
    myM_min = nao // band_sz
    if band_sz > 1:
        # Between 2*nq*myM_min*nao*16 and 2*nq*myM_max*nao*16:
        # previously rank 0 chose lazy while rank 1 chose dense -> deadlock!
        thresh = 2 * nq * myM_min * nao * itemsize + itemsize
    else:
        thresh = 2 * nq * myM_max * nao * itemsize - 1

    monkeypatch.setattr(lcao_builder, '_MAX_DENSE_ST_BYTES', thresh)
    e_l, _, calc_l = _run_lcao(
        atoms, kpts=(2, 1, 1), magmoms=magmoms,
        basis='sz(dzp)', h=0.3, parallel=par,
        convergence={'density': 1e-5})
    assert np.isfinite(e_l)

    wfs0 = calc_l.dft.ibzwfs._wfs_u[0]
    is_lazy = int(isinstance(wfs0.S_MM, LazyTCIMatrix))
    assert wfs0.domain_band_comm.min_scalar(is_lazy) == 1
    assert wfs0.domain_band_comm.max_scalar(is_lazy) == 1

    store = wfs0.S_MM.store
    expected_st = myM_max * nao * itemsize
    assert store._st_entry_bytes == expected_st
    assert wfs0.domain_band_comm.min_scalar(store._cache_bytes) == (
        wfs0.domain_band_comm.max_scalar(store._cache_bytes))
    assert wfs0.domain_band_comm.min_scalar(store._L_cache_bytes) == (
        wfs0.domain_band_comm.max_scalar(store._L_cache_bytes))

    # Also verify rank-invariant L_MM byte charging even if local data is 0xM
    fake_store = LazyTCIStore(
        displaced_ot=store.displaced_ot,
        kpt_qc=store.kpt_qc,
        P_qaMi=store.P_qaMi,
        dO_aii=store.dO_aii,
        domain_comm=serial_comm,
        band_comm=serial_comm,
        nao=7,
        dtype=np.complex128,
        xp=np,
        budget_bytes=2048)
    empty_rank_L = Matrix(0, 7, dtype=np.complex128)
    empty_rank_L.shape = (7, 7)
    fake_store.get_L_MM(
        0, False, lambda: empty_rank_L, domain_band_comm_size=4)
    assert (0, False, 4) in fake_store._L_cache
    assert fake_store._L_cache_bytes == (-(-7 // 4)) * 7 * 16


def test_lazy_tci_store_retains_L_MM_over_ST_under_tight_budget(monkeypatch):
    """L_MM evicts S/T entries under tight budget and never thrashes."""
    atoms = Atoms('H' * 16,
                  positions=[[1.0 + 1.4 * i, 2.5, 2.5] for i in range(16)],
                  cell=[16 * 1.4, 5.0, 5.0],
                  pbc=[True, False, False])
    _, _, calc = _run_lcao(
        atoms, kpts=(2, 1, 1), basis='sz(dzp)', h=0.3,
        convergence={'density': 1e-4})
    ibzwfs = calc.dft.ibzwfs
    wfs_list = list(ibzwfs)
    nao = wfs_list[0].setups.nao
    nq = len(wfs_list)
    db_size = max(1, wfs_list[0].domain_band_comm.size)
    l_entry_bytes = (
        (-(-nao // db_size)) * nao * np.dtype(ibzwfs.dtype).itemsize)

    # Tight budget: fits nq L_MM matrices, NOT L_MM + S_MM + T_MM
    tight_budget = max(1024, nq * l_entry_bytes)
    monkeypatch.setattr(lcao_builder, '_MAX_DENSE_ST_BYTES', tight_budget)
    S_qMM, T_qMM, _, _, _ = lcao_builder.tci_helper(
        wfs_list[0].basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs_list[0].relpos_ac, wfs_list[0].atomdist,
        ibzwfs.grid, ibzwfs.dtype, wfs_list[0].setups, np,
        nspins=ibzwfs.nspins)
    assert isinstance(S_qMM[0], LazyTCIMatrix)
    store = S_qMM[0].store

    # Populate S/T cache first
    for q in range(len(S_qMM)):
        _ = T_qMM[q].data
        _ = S_qMM[q].data
    if store._st_entry_bytes <= tight_budget:
        assert len(store._cache) > 0

    # Compute L_MM across 3 simulated SCF iterations; count compute_fn calls
    compute_calls = 0

    def make_compute(w):
        def _comp():
            nonlocal compute_calls
            compute_calls += 1
            _ = S_qMM[w.q].copy()
            return w._compute_L_MM()
        return _comp

    for _scf_iter in range(3):
        for w in wfs_list:
            _ = T_qMM[w.q].data
            L = store.get_L_MM(
                w.q, False, make_compute(w), w.domain_band_comm.size)
            assert L.shape == (nao, nao)
            assert (w.q, False, max(1, w.domain_band_comm.size)) in (
                store._L_cache)

    # Every q computed L_MM exactly once; S/T evicted, L_MM retained!
    assert compute_calls == len(S_qMM)
    assert len(store._L_cache) == len(S_qMM)
    assert store._L_cache_bytes + store._cache_bytes <= tight_budget


def test_lcao_collect_bands_and_domain_distributed_lazy_st(monkeypatch):
    """collect_bands / collect_bands_and_domain set S_MM=None & do not hang."""
    atoms = Atoms('H' * 6,
                  positions=[[1.0 + 1.4 * i, 2.5, 2.5] for i in range(6)],
                  cell=[6 * 1.4, 5.0, 5.0],
                  pbc=[True, False, False])
    par_configs = []
    if world.size >= 2:
        par_configs.append(
            {'band': 2, 'domain': max(1, world.size // 2), 'gpu': False})
        par_configs.append(
            {'band': 1, 'domain': world.size, 'gpu': False})
    else:
        par_configs.append({'band': 1, 'domain': 1, 'gpu': False})

    for par in par_configs:
        _, _, calc = _run_lcao(
            atoms, monkeypatch, force_lazy_st=True,
            kpts=(2, 1, 1), basis='sz(dzp)', h=0.3,
            parallel=par, convergence={'density': 1e-5})
        wfs = calc.dft.ibzwfs._wfs_u[0]
        assert isinstance(wfs.S_MM, LazyTCIMatrix)

        w_b = wfs.collect_bands(0, 2)
        if wfs.band_comm.size > 1:
            if wfs.band_comm.rank == 0:
                assert w_b is not None
                assert w_b.S_MM is None
                assert w_b.T_MM is None
                assert w_b.C_nM.shape[0] == 2
            else:
                assert w_b is None
        else:
            assert w_b is not None

        w_bd = wfs.collect_bands_and_domain(0, 2)
        if wfs.band_comm.size > 1 or wfs.domain_comm.size > 1:
            if wfs.band_comm.rank == 0 and wfs.domain_comm.rank == 0:
                assert w_bd is not None
                assert w_bd.S_MM is None
                assert w_bd.T_MM is None
                assert w_bd.C_nM.shape[0] == 2
                assert w_bd.P_ani.dims == (2,)
                with pytest.raises(RuntimeError):
                    _ = w_bd.L_MM
            else:
                assert w_bd is None
        else:
            assert w_bd is not None
        world.barrier()


@pytest.mark.parametrize('dtype', [np.float64, np.complex128, np.complex64])
@pytest.mark.parametrize('dh_on_gpu', [False, True])
def test_gpu_chunked_sparse_projectors_heterogeneous_and_slices(
        monkeypatch, dtype, dh_on_gpu):
    """Chunked GPU SparseAtomProjectors parity across ni & row slices."""
    if not _can_run_gpu():
        pytest.skip('No GPU or cpupy backend active')

    # Force multi-chunk K-splitting inside buckets
    monkeypatch.setattr(atom_arrays_mod, '_MAX_GPU_BDP_CHUNK_BYTES', 512)

    nao = 37
    ni_a = [1, 4, 4, 9, 9, 9, 13, 13, 4, 9, 13, 1]
    nat = len(ni_a)
    rng = np.random.default_rng(707)
    atomdist = AtomDistribution.from_number_of_atoms(nat, serial_comm)
    layout = AtomArraysLayout(ni_a, atomdist=atomdist, dtype=dtype)
    dH_layout = AtomArraysLayout([(ni, ni) for ni in ni_a],
                                 atomdist=atomdist, dtype=dtype)
    dH_aii = dH_layout.empty()

    col_idx_a_0 = {}
    col_idx_a_1 = {}
    blocks_a_0 = {}
    blocks_a_1 = {}
    P_dense = layout.zeros(nao)
    for a in range(nat):
        # Overlapping columns across atoms to test atomic/scatter accumulation
        base = (a * 3) % (nao - 12)
        extra = rng.choice(nao, size=6 + (a % 5), replace=False)
        cols = np.unique(
            np.concatenate([np.arange(base, base + 8), extra])).astype(np.intc)
        ni = ni_a[a]
        P0 = rng.normal(size=(len(cols), ni))
        P1 = rng.normal(size=(len(cols), ni))
        dH = rng.normal(size=(ni, ni))
        if np.issubdtype(dtype, np.complexfloating):
            P0 = P0 + 1j * rng.normal(size=(len(cols), ni))
            P1 = P1 + 1j * rng.normal(size=(len(cols), ni))
            dH = dH + 1j * rng.normal(size=(ni, ni))
        col_idx_a_0[a] = cols
        col_idx_a_1[a] = cols.copy()
        blocks_a_0[a] = np.ascontiguousarray(P0, dtype=dtype)
        blocks_a_1[a] = np.ascontiguousarray(P1, dtype=dtype)
        dH_aii[a][:] = np.asarray(dH, dtype=dtype)
        P_dense[a][cols] = blocks_a_0[a]

    P_sp0_gpu = SparseAtomProjectors(
        layout, nao, col_idx_a_0, blocks_a_0).to_xp(cp_mod)
    P_sp1_gpu = SparseAtomProjectors(
        layout, nao, col_idx_a_1, blocks_a_1).to_xp(cp_mod)

    # Matching column topology across q shares _topo and compact int32 cols_c
    assert P_sp0_gpu._topo is P_sp1_gpu._topo

    out_ref = Matrix(nao, nao, dtype=dtype)
    out_ref.data[:] = 0.0
    for a in range(nat):
        P_a = P_dense[a]
        out_ref.data += (P_a @ dH_aii[a]).conj() @ P_a.T

    dH_arg = dH_aii.to_xp(cp_mod) if dh_on_gpu else dH_aii
    atol = 2e-5 if dtype == np.complex64 else 1e-12

    # Full matrix (0, nao): verify zero-copy P_batch sharing and int32 indices
    out_full = Matrix(nao, nao, dtype=dtype, xp=cp_mod)
    out_full.data[:] = 0.0
    block_diag_product(P_sp0_gpu, dH_arg, out_full)
    np.testing.assert_allclose(as_np(out_full.data), out_ref.data, atol=atol)

    g0, _ = P_sp0_gpu._get_gpu_batches(0, nao, cp_mod)
    g1, _ = P_sp1_gpu._get_gpu_batches(0, nao, cp_mod)
    for grp0, grp1 in zip(g0, g1):
        # Compact int32 2D tables shared across q, and P1_batch is P_loc_batch
        assert grp0[7].dtype == np.int32
        assert grp0[8].dtype == np.int32
        assert grp0[7] is grp0[8]
        assert grp0[8] is grp1[8]
        assert grp0[9] is grp0[10]

    # Varying consecutive (M1, M2) slices (verifies _get_gpu_dh_gather key!)
    assembled = np.zeros((nao, nao), dtype=dtype)
    for M1, M2 in [(0, 12), (12, 25), (25, nao)]:
        out_sub = Matrix(M2 - M1, nao, dtype=dtype, xp=cp_mod)
        out_sub.data[:] = 0.0
        orig_range = out_sub.dist.my_row_range
        out_sub.dist.my_row_range = lambda m1=M1, m2=M2: (m1, m2)
        try:
            block_diag_product(P_sp0_gpu, dH_arg, out_sub)
        finally:
            out_sub.dist.my_row_range = orig_range
        sub_np = as_np(out_sub.data)
        np.testing.assert_allclose(sub_np, out_ref.data[M1:M2], atol=atol)
        assembled[M1:M2] = sub_np
    np.testing.assert_allclose(assembled, out_ref.data, atol=atol)


@pytest.mark.parametrize('dtype,kpts', [
    (np.float32, (1, 1, 1)),
    (np.complex64, (2, 1, 1)),
])
def test_distributed_sp_tci_tril2full_parity(dtype, kpts, monkeypatch):
    """Distributed SP eager & lazy TCI assemble/tril2full safely."""
    atoms = bulk('Si', 'diamond', a=5.43)
    calc = GPAW(mode='lcao', basis='dzp', xc='LDA', kpts=kpts,
                parallel={'band': world.size, 'domain': 1},
                convergence={'maximum iterations': 1},
                txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    ibzwfs = calc.dft.ibzwfs
    wfs0 = ibzwfs._wfs_u[0]
    ref_dtype = (np.complex128 if np.issubdtype(dtype, np.complexfloating)
                 else np.float64)

    S_ref, T_ref, _, _, _ = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, ref_dtype, wfs0.setups, np, nspins=1)
    S_eag, T_eag, _, _, _ = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, dtype, wfs0.setups, np, nspins=1)

    monkeypatch.setattr(lcao_builder, '_MAX_DENSE_ST_BYTES', 1)
    S_laz, T_laz, _, _, _ = lcao_builder.tci_helper(
        wfs0.basis, ibzwfs.ibz, ibzwfs.domain_comm, ibzwfs.band_comm,
        ibzwfs.kpt_comm, wfs0.relpos_ac, wfs0.atomdist,
        ibzwfs.grid, dtype, wfs0.setups, np, nspins=1)
    assert isinstance(S_laz[0], LazyTCIMatrix)
    assert isinstance(T_laz[0], LazyTCIMatrix)

    def _gather_dp(mat):
        if mat.dist.comm.size == 1:
            return mat.data
        tmp = Matrix(
            *mat.shape,
            data=np.ascontiguousarray(mat.data.astype(ref_dtype)),
            dist=(mat.dist.comm, mat.dist.rows, mat.dist.columns))
        return tmp.gather(broadcast=True).data

    for q in range(len(S_ref)):
        s_ref_d = S_ref[q].gather(broadcast=True).data
        t_ref_d = T_ref[q].gather(broadcast=True).data
        M1, M2 = S_ref[q].dist.my_row_range()
        assert S_eag[q].dtype == np.dtype(dtype)
        assert T_eag[q].dtype == np.dtype(dtype)
        assert S_laz[q].dtype == np.dtype(dtype)
        assert T_laz[q].dtype == np.dtype(dtype)
        np.testing.assert_allclose(
            S_eag[q].data, s_ref_d[M1:M2], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            T_eag[q].data, t_ref_d[M1:M2], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            S_laz[q].data, s_ref_d[M1:M2], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            T_laz[q].data, t_ref_d[M1:M2], rtol=1e-5, atol=1e-5)
        s_eag_d = _gather_dp(S_eag[q])
        t_laz_d = _gather_dp(T_laz[q])
        np.testing.assert_allclose(s_eag_d, s_eag_d.T.conj(), atol=1e-6)
        np.testing.assert_allclose(t_laz_d, t_laz_d.T.conj(), atol=1e-6)
