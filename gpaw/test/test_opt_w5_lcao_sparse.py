import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.lfc as lfc_mod
import gpaw.new.lcao.builder as lcao_builder
import gpaw.new.lcao.forces as lcao_forces
from gpaw import GPAW
from gpaw.core.atom_arrays import (AtomArraysLayout, AtomDistribution,
                                   SparseAtomProjectors, block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.lfc import BasisFunctions, SparseDisplacedPotentialMatrices
from gpaw.mpi import serial_comm, world
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.spline import Spline
from gpaw.utilities.tools import tri2full


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_cpp_sparse_block_diag_product_parity(dtype):
    """Verify C++ sparse_block_diag_product vs dense reference."""
    nao = 36
    nat = 10
    rng = np.random.default_rng(17 if dtype == np.float64 else 29)
    ni_a = [3 + (a % 4) for a in range(nat)]
    atomdist = AtomDistribution.from_number_of_atoms(nat, world)
    layout = AtomArraysLayout(ni_a, atomdist=atomdist, dtype=dtype)
    dH_layout = AtomArraysLayout([(ni, ni) for ni in ni_a],
                                 atomdist=atomdist, dtype=dtype)
    dH_aii = dH_layout.empty()

    col_idx_a = {}
    blocks_a = {}
    P_dense = layout.zeros(nao)
    for a in atomdist.indices:
        cols = np.sort(rng.choice(nao, size=14, replace=False)).astype(np.intc)
        ni = ni_a[a]
        P_loc = rng.normal(size=(len(cols), ni))
        dH = rng.normal(size=(ni, ni))
        if dtype == np.complex128:
            P_loc = P_loc + 1j * rng.normal(size=(len(cols), ni))
            dH = dH + 1j * rng.normal(size=(ni, ni))
        dH = 0.5 * (dH + dH.T.conj())
        col_idx_a[a] = cols
        blocks_a[a] = np.ascontiguousarray(P_loc, dtype=dtype)
        dH_aii[a][:] = dH
        P_dense[a][cols] = P_loc

    P_sparse = SparseAtomProjectors(layout, nao, col_idx_a, blocks_a)

    for dist in [(serial_comm, 1, 1), (world, world.size, 1)]:
        out_sp = Matrix(nao, nao, dtype=dtype, dist=dist)
        out_de = Matrix(nao, nao, dtype=dtype, dist=dist)
        out_sp.data[:] = 0.0
        out_de.data[:] = 0.0

        block_diag_product(P_sparse, dH_aii, out_sp)
        block_diag_product(P_dense, dH_aii, out_de)
        assert np.allclose(out_sp.data, out_de.data, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('Mstart_frac,Mstop_frac', [(0.0, 1.0), (0.25, 0.75)])
def test_lfc_potential_matrices_omp_and_sparse_x_parity(
        monkeypatch, Mstart_frac, Mstop_frac):
    """Verify (x, M_block) OpenMP locking and sparse V_sxMM."""
    a = 9.0
    gd = GridDescriptor((24, 24, 24), [a, a, a], pbc_c=True, comm=world)
    kpts = np.array([[0.15, -0.25, 0.35], [0.0, 0.5, 0.0]])
    kd = KPointDescriptor(kpts)
    splines = [Spline.from_data(l, 2.3, np.linspace(1.0, 0.0, 35)**2)
               for l in range(3)]  # 9 functions per atom
    natoms = 8
    spos_ac = np.array([
        [0.05 + 0.12 * i,
         0.08 + 0.11 * ((i * 3) % 7),
         0.1 + 0.1 * ((i * 5) % 8)]
        for i in range(natoms)
    ]) % 1.0
    basis = BasisFunctions(gd, [splines] * natoms, kd=kd, dtype=complex)
    basis.set_positions(spos_ac)
    Mstart = int(Mstart_frac * basis.Mmax)
    Mstop = int(Mstop_frac * basis.Mmax)
    basis.set_matrix_distribution(Mstart, Mstop)

    rng = np.random.default_rng(42)
    vt_G = rng.uniform(0.3, 1.7, size=gd.n_c)

    # Dense path (exercising (x, M_block) OpenMP locking)
    Vt_dense = basis.calculate_potential_matrices(vt_G)
    assert isinstance(Vt_dense, np.ndarray)

    # Sparse x>0 path
    monkeypatch.setattr(lfc_mod, '_MAX_DENSE_VXMM_BYTES', 1)
    Vt_sparse = basis.calculate_potential_matrices(vt_G, allow_sparse=True)
    if len(basis.sdisp_xc) > 1:
        assert isinstance(Vt_sparse, SparseDisplacedPotentialMatrices)
        assert np.allclose(Vt_sparse.to_dense(), Vt_dense,
                           rtol=1e-12, atol=1e-12)

    # Full matrix reconstruction parity vs calculate_potential_matrix
    if Mstart == 0 and Mstop == basis.Mmax:
        for q, kpt_c in enumerate(kpts):
            V_ref = np.zeros((basis.Mmax, basis.Mmax), dtype=complex)
            basis.calculate_potential_matrix(vt_G, V_ref, q)
            tri2full(V_ref)

            phases = np.exp(-2j * np.pi * (basis.sdisp_xc[1:] @ kpt_c))
            V_rec = Vt_dense[0].astype(complex)
            if len(phases) > 0:
                V_rec = V_rec + 2.0 * np.einsum('x,xmn->mn',
                                                phases, Vt_dense[1:])
            V_rec = 0.5 * (V_rec + V_rec.T.conj())
            assert np.allclose(V_rec, V_ref.conj(), rtol=1e-11, atol=1e-11)

            if isinstance(Vt_sparse, SparseDisplacedPotentialMatrices):
                V_sp = np.empty((basis.Mmax, basis.Mmax), dtype=complex)
                Vt_sparse.accumulate_kpt(kpt_c, V_sp)
                V_sp = 0.5 * (V_sp + V_sp.T.conj())
                assert np.allclose(V_sp, V_ref.conj(), rtol=1e-11, atol=1e-11)


def _run_lcao(atoms, monkeypatch=None, *,
              force_sparse_v=False, force_stream_f=False,
              kpts=(1, 1, 1), magmoms=None, parallel=None,
              basis='dzp', h=0.25, convergence=None):
    if monkeypatch is not None:
        if force_sparse_v:
            monkeypatch.setattr(lfc_mod, '_MAX_DENSE_VXMM_BYTES', 1)
        if force_stream_f:
            monkeypatch.setattr(lcao_forces, '_MAX_TCI_CACHE_BYTES', 1)
            monkeypatch.setattr(lcao_forces, '_MAX_SINGLE_Q_CACHE_BYTES', 1)

    kw = dict(mode='lcao',
              basis=basis,
              h=h,
              symmetry='off',
              xc='LDA',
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


def test_sparse_p_qami_chain_gamma_and_kpts_parity(monkeypatch):
    """Sparse P_qaMi + sparse V_sxMM + streaming forces on sparse 1D chain."""
    # 14-atom H chain along x with dzp (nao=70 >= 64, well below 0.65 active)
    n_at = 14
    atoms = Atoms('H' * n_at,
                  positions=[[1.8 + 1.5 * i, 3.0, 3.0] for i in range(n_at)],
                  cell=[1.5 * n_at + 3.6, 6.0, 6.0],
                  pbc=[True, False, False])

    # Run sparse P_qaMi (default for nao >= 64 & sparse)
    e_sp, f_sp, calc_sp = _run_lcao(atoms, kpts=(2, 1, 1), basis='dzp', h=0.28)
    wfs_sp = calc_sp.dft.ibzwfs._wfs_u[0]
    assert isinstance(wfs_sp.P_aMi, SparseAtomProjectors)

    # Also test sparse P_qaMi with forced sparse V_sxMM & streaming forces
    e_sp2, f_sp2, _ = _run_lcao(atoms, monkeypatch, force_sparse_v=True,
                                force_stream_f=True, kpts=(2, 1, 1),
                                basis='dzp', h=0.28)
    assert abs(e_sp - e_sp2) < 1e-10
    assert np.allclose(f_sp, f_sp2, rtol=1e-9, atol=1e-9)

    # Verify against dense P_qaMi constructed from SparseAtomProjectors
    for u, wfs in enumerate(calc_sp.dft.ibzwfs):
        if len(wfs.P_aMi) > 0:
            for a_idx in wfs.P_aMi:
                P_dense = wfs.P_aMi[a_idx]
                P_loc, cols = wfs.P_aMi.get_sparse(a_idx)
                assert P_dense.shape == (wfs.setups.nao, wfs.setups[a_idx].ni)
                assert np.allclose(P_dense[cols], P_loc)
                mask = np.ones(wfs.setups.nao, dtype=bool)
                mask[cols] = False
                assert np.all(P_dense[mask] == 0.0)


def test_sparse_p_qami_dense_vs_sparse_exact_parity(monkeypatch):
    """Exact SCF energy + force parity between dense and sparse P_qaMi."""
    n_at = 14
    atoms = Atoms('H' * n_at,
                  positions=[[1.8 + 1.5 * i, 3.0 + 0.05 * (i % 2), 3.0]
                             for i in range(n_at)],
                  cell=[1.5 * n_at + 3.6, 6.0, 6.0],
                  pbc=True)

    # 1. Sparse P_qaMi (auto-enabled: nao=70 >= 64 and sparse)
    e_sp, f_sp, calc_sp = _run_lcao(atoms, basis='dzp', h=0.28)
    wfs_sp = calc_sp.dft.ibzwfs._wfs_u[0]
    assert isinstance(wfs_sp.P_aMi, SparseAtomProjectors)

    orig_tci_helper = lcao_builder.tci_helper

    def dense_tci_helper(*args, **kwargs):
        S_qMM, T_qMM, P_qaMi, tciexp, tcider = orig_tci_helper(*args, **kwargs)
        dense_P = []
        for P in P_qaMi:
            if isinstance(P, SparseAtomProjectors):
                aa = P.layout.zeros(P.nao)
                for a_idx in P:
                    aa[a_idx][:] = P[a_idx]
                dense_P.append(aa)
            else:
                dense_P.append(P)
        return S_qMM, T_qMM, dense_P, tciexp, tcider

    monkeypatch.setattr(lcao_builder, 'tci_helper', dense_tci_helper)
    e_de, f_de, calc_de = _run_lcao(atoms, basis='dzp', h=0.28)
    assert not isinstance(calc_de.dft.ibzwfs._wfs_u[0].P_aMi,
                          SparseAtomProjectors)

    assert abs(e_sp - e_de) < 1e-10
    assert np.allclose(f_sp, f_de, rtol=1e-9, atol=1e-9)


def test_sparse_small_cell_self_image_overlap():
    """Small periodic cell with self-image overlaps and nao >= 64."""
    # Bulk Si 2x2x1 (8 atoms, sz(dzp) nao=72 >= 64) with self-image overlaps
    atoms = bulk('Si', 'diamond', a=5.43).repeat((2, 2, 1))
    e, f, calc = _run_lcao(atoms, kpts=(2, 1, 1), basis='sz(dzp)')
    assert np.isfinite(e)
    assert np.all(np.isfinite(f))
    # Finite-difference check on atom 0 z-force
    eps = 1e-4
    pos0 = atoms.get_positions().copy()
    a_p = atoms.copy()
    a_p.set_positions(pos0 + np.array([[0, 0, eps]] + [[0, 0, 0]] * 7))
    ep, _, _ = _run_lcao(a_p, kpts=(2, 1, 1), basis='sz(dzp)')
    a_m = atoms.copy()
    a_m.set_positions(pos0 - np.array([[0, 0, eps]] + [[0, 0, 0]] * 7))
    em, _, _ = _run_lcao(a_m, kpts=(2, 1, 1), basis='sz(dzp)')
    fz_fd = -(ep - em) / (2.0 * eps)
    assert abs(fz_fd - f[0, 2]) < 5e-4


def test_vacuum_slab_mpi_zero_atom_ranks(monkeypatch):
    """Vacuum slab in MPI-4 where at least one rank owns 0 atoms."""
    # Place 8 C atoms on one side of a large cell so domain ranks on the vacuum
    # side receive 0 atoms in atomdist.
    atoms = Atoms('C' * 8,
                  positions=[[1.2 + 1.3 * i, 1.5, 1.5] for i in range(8)],
                  cell=[14.0, 12.0, 12.0],
                  pbc=True)
    e_sp, f_sp, calc_sp = _run_lcao(
        atoms, basis='sz(dzp)',
        parallel={'domain': world.size, 'gpu': False})
    assert np.isfinite(e_sp)
    assert f_sp.shape == (8, 3)

    # Also test streaming forces + sparse V_sxMM on vacuum slab
    e_st, f_st, _ = _run_lcao(
        atoms, monkeypatch, force_sparse_v=True, force_stream_f=True,
        kpts=(2, 1, 1), basis='sz(dzp)',
        parallel={'domain': world.size, 'gpu': False})
    assert np.isfinite(e_st)
    assert f_st.shape == (8, 3)


def test_spin_polarized_and_noncollinear_lcao_density_parity(monkeypatch):
    """Spin-polarized and noncollinear LCAO SCF + forces parity."""
    # Spin-polarized O2
    atoms_sp = Atoms('O2', [[0, 0, 0], [0, 0, 1.24]],
                     cell=[6.0, 6.0, 7.0], pbc=True)
    atoms_sp.center()
    e1, f1, _ = _run_lcao(atoms_sp, kpts=(2, 1, 1), magmoms=[1.0, 1.0],
                          basis='sz(dzp)')
    e2, f2, _ = _run_lcao(atoms_sp, monkeypatch, force_sparse_v=True,
                          force_stream_f=True, kpts=(2, 1, 1),
                          magmoms=[1.0, 1.0], basis='sz(dzp)')
    assert abs(e1 - e2) < 1e-10
    assert np.allclose(f1, f2, rtol=1e-9, atol=1e-9)

    # Non-collinear O2: fast lcao_to_grid spinor density vs construct_density
    from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions

    def _fixed_norm(self, density):
        pseudo_charge = density.nt_sR[:density.ndensities].integrate().sum()
        ccc_aL = density.calculate_compensation_charge_coefficients()
        comp_charge = (4 * math.pi)**0.5 * sum(
            float(ccc_L[0]) for ccc_L in ccc_aL.values())
        comp_charge = ccc_aL.layout.atomdist.comm.sum_scalar(comp_charge)
        density.nt_sR.data *= (-comp_charge - density.charge) / pseudo_charge

    monkeypatch.setattr(LCAOIBZWaveFunctions, 'normalize_density', _fixed_norm)
    atoms_nc = Atoms('O2', [[0, 0, 0], [0, 0, 1.25]],
                     cell=[5.5, 5.5, 6.5], pbc=False)
    atoms_nc.center()
    e_nc, f_nc, calc_nc = _run_lcao(
        atoms_nc, magmoms=[[0.3, 0.4, 0.8], [-0.2, 0.5, 0.7]],
        basis='sz(dzp)')
    wfs0 = calc_nc.dft.ibzwfs._wfs_u[0]
    M = wfs0.T_MM.shape[0]
    nt_ref = np.zeros((4,) + tuple(wfs0.basis.gd.n_c))
    rho_MM = wfs0.calculate_density_matrix()
    wfs0.basis.construct_density(rho_MM[:M, :M] + rho_MM[M:, M:],
                                 nt_ref[0], q=wfs0.q)
    wfs0.basis.construct_density(rho_MM[:M, M:] + rho_MM[M:, :M],
                                 nt_ref[1], q=wfs0.q)
    wfs0.basis.construct_density(-1j * (rho_MM[:M, M:] - rho_MM[M:, :M]),
                                 nt_ref[2], q=wfs0.q)
    wfs0.basis.construct_density(rho_MM[:M, :M] - rho_MM[M:, M:],
                                 nt_ref[3], q=wfs0.q)

    nt_fast = np.zeros_like(nt_ref)
    D_dummy = calc_nc.dft.density.D_asii.new()
    D_dummy.data[:] = 0.0
    nt_arr = calc_nc.dft.density.nt_sR.new()
    nt_arr.data[:] = 0.0
    wfs0.add_to_density(nt_arr, D_dummy)
    nt_fast[:] = nt_arr.data
    assert np.allclose(nt_fast, nt_ref, rtol=1e-13, atol=1e-13)
    assert np.isfinite(e_nc)
    assert np.all(np.isfinite(f_nc))


@pytest.mark.parametrize('kpts', [(1, 1, 1), (2, 1, 1)])
@pytest.mark.parametrize('spinpol', [False, True])
def test_lcao_band_comm_parallel_parity(kpts, spinpol):
    """Verify clean band_comm > 1 support in LCAO SCF and forces."""
    if world.size < 2:
        pytest.skip('band_comm > 1 test requires MPI size >= 2')

    if spinpol:
        atoms = Atoms('O2', [[0, 0, 0], [0, 0, 1.24]],
                      cell=[5.5, 5.5, 6.5], pbc=True)
        atoms.center()
        magmoms = [1.0, 1.0]
    else:
        atoms = Atoms('C' * 6,
                      positions=[[1.5 + 1.4 * i, 3.0, 3.0] for i in range(6)],
                      cell=[10.5, 6.0, 6.0],
                      pbc=True)
        magmoms = None

    conv = {'energy': 1e-10, 'density': 1e-9}
    e_ref, f_ref, _ = _run_lcao(
        atoms, kpts=kpts, magmoms=magmoms, basis='sz(dzp)',
        parallel={'domain': world.size, 'gpu': False}, convergence=conv)

    band_sz = 2
    dom_sz = world.size // band_sz
    e_bc, f_bc, calc_bc = _run_lcao(
        atoms, kpts=kpts, magmoms=magmoms, basis='sz(dzp)',
        parallel={'band': band_sz, 'domain': dom_sz, 'gpu': False},
        convergence=conv)

    assert calc_bc.dft.ibzwfs.band_comm.size == band_sz
    assert abs(e_bc - e_ref) < 1e-9
    assert np.allclose(f_bc, f_ref, rtol=1e-8, atol=1e-8)


def test_lcao_band_comm_noncollinear_parity(monkeypatch):
    """Verify band_comm > 1 support for non-collinear LCAO SCF + forces."""
    if world.size < 2:
        pytest.skip('band_comm > 1 test requires MPI size >= 2')

    from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions

    def _fixed_norm(self, density):
        pseudo_charge = density.nt_sR[:density.ndensities].integrate().sum()
        ccc_aL = density.calculate_compensation_charge_coefficients()
        comp_charge = (4 * math.pi)**0.5 * sum(
            float(ccc_L[0]) for ccc_L in ccc_aL.values())
        comp_charge = ccc_aL.layout.atomdist.comm.sum_scalar(comp_charge)
        density.nt_sR.data *= (-comp_charge - density.charge) / pseudo_charge

    monkeypatch.setattr(LCAOIBZWaveFunctions, 'normalize_density', _fixed_norm)
    atoms = Atoms('O2', [[0, 0, 0], [0, 0, 1.25]],
                  cell=[5.5, 5.5, 6.5], pbc=False)
    atoms.center()
    magmoms = [[0.3, 0.4, 0.8], [-0.2, 0.5, 0.7]]
    e_ref, f_ref, _ = _run_lcao(
        atoms, magmoms=magmoms, basis='sz(dzp)',
        parallel={'domain': world.size, 'gpu': False})

    band_sz = 2
    dom_sz = world.size // band_sz
    e_bc, f_bc, calc_bc = _run_lcao(
        atoms, magmoms=magmoms, basis='sz(dzp)',
        parallel={'band': band_sz, 'domain': dom_sz, 'gpu': False})

    assert calc_bc.dft.ibzwfs.band_comm.size == band_sz
    assert abs(e_bc - e_ref) < 1e-10
    assert np.allclose(f_bc, f_ref, rtol=1e-9, atol=1e-9)


def test_sparse_forces_cpupy_and_noncollinear_gpu_ham():
    """Verify SparseAtomProjectors + GPU cols & NonCollinearHamiltonian xp."""
    from gpaw.gpu import as_np, cupy as real_cupy, cupy_is_fake
    from gpaw.new.c import GPU_ENABLED
    from gpaw.new.lcao.hamiltonian import (
        NonCollinearHamiltonianMatrixCalculator)

    if GPU_ENABLED and not cupy_is_fake:
        try:
            has_gpu = bool(real_cupy.cuda.is_available())
        except Exception:
            has_gpu = False
        if not has_gpu:
            pytest.skip('CUDA driver unavailable on host')
    xp = real_cupy

    # 1. CRITICAL-3: SparseAtomProjectors with device col_idx in forces
    nao = 6
    ni = 3
    rng = np.random.default_rng(7)
    P_np = rng.normal(size=(4, ni))
    dO_ii = rng.normal(size=(ni, ni))
    dH_ii = rng.normal(size=(ni, ni))
    dPdR = rng.normal(size=(3, nao, ni))
    erhoT = rng.normal(size=(nao, nao))
    rhoT = rng.normal(size=(nao, nao))
    cols_np = np.array([0, 2, 3, 5], dtype=np.intc)
    cols_gpu = xp.asarray(cols_np)
    P_gpu = xp.asarray(P_np)
    indices = [(0, 0, nao)]

    F_ref = np.zeros((1, 3))
    F_gpu = np.zeros((1, 3))
    lcao_forces.add_den_mat_paw_term(
        0, dO_ii, P_np, dPdR, erhoT, indices, F_ref, (0, nao),
        col_idx=cols_np)
    lcao_forces.add_den_mat_paw_term(
        0, dO_ii, P_gpu, dPdR, erhoT, indices, F_gpu, (0, nao),
        col_idx=cols_gpu)
    np.testing.assert_allclose(F_gpu, F_ref, atol=1e-12)

    F_ref2 = np.zeros((1, 3))
    F_gpu2 = np.zeros((1, 3))
    lcao_forces.add_atomic_density_term(
        0, dH_ii, P_np, dPdR, rhoT, indices, F_ref2, (0, nao),
        col_idx=cols_np)
    lcao_forces.add_atomic_density_term(
        0, dH_ii, P_gpu, dPdR, xp.asarray(rhoT), indices, F_gpu2, (0, nao),
        col_idx=cols_gpu)
    np.testing.assert_allclose(F_gpu2, F_ref2, atol=1e-12)

    # 2. HIGH-9: NonCollinearHamiltonianMatrixCalculator keeps wfs.xp
    M = 4
    T_MM = Matrix(M, M, dtype=float, xp=xp)
    t_raw = rng.normal(size=(M, M))
    T_MM.data[:] = xp.asarray(0.5 * (t_raw + t_raw.T))
    V_sMM = [Matrix(M, M, dtype=float, xp=xp) for _ in range(4)]
    for V in V_sMM:
        v_raw = rng.normal(size=(M, M))
        V.data[:] = xp.asarray(0.5 * (v_raw + v_raw.T))

    class _DummyCollinearCalc:
        V_sxMM = [[V] for V in V_sMM]
        dH_asii = np.empty((1, 4), dtype=object)

        def _calculate_matrix_without_kinetic(self, wfs, V_xMM, dH_aii):
            return V_xMM[0].copy()

    wfs_dummy = type('_W', (), {
        'T_MM': T_MM, 'dtype': float, 'xp': xp,
        'domain_comm': serial_comm, 'band_comm': serial_comm,
    })()
    ncc = NonCollinearHamiltonianMatrixCalculator(_DummyCollinearCalc())
    H_sMsM = ncc.calculate_matrix(wfs_dummy)
    assert H_sMsM.xp is xp
    v0 = as_np(V_sMM[0].data + T_MM.data)
    z0 = as_np(V_sMM[3].data)
    np.testing.assert_allclose(
        as_np(H_sMsM.data[:M, :M]), v0 + z0, atol=1e-12)


def test_basis_allow_sparse_and_slice_indexing_critical4(monkeypatch):
    """BasisFunctions.calculate_potential_matrices defaults to dense."""
    s0 = Spline.from_data(0, 2.3, np.linspace(1.0, 0.0, 21))
    gd = GridDescriptor([12, 12, 12], [6.5, 6.5, 6.5],
                        pbc_c=(True, True, True), comm=serial_comm)
    kd = KPointDescriptor([[0.1, 0.2, 0.0]])
    bfs = BasisFunctions(gd, [[s0]] * 4, kd, dtype=complex)
    bfs.set_positions(np.array([
        [0.1, 0.1, 0.1],
        [0.4, 0.4, 0.4],
        [0.7, 0.7, 0.7],
        [0.85, 0.2, 0.5],
    ]))
    vt_G = np.ones(tuple(gd.n_c)) * 0.25

    monkeypatch.setattr(lfc_mod, '_MAX_DENSE_VXMM_BYTES', 1)
    Vt_dense = bfs.calculate_potential_matrices(vt_G)
    assert isinstance(Vt_dense, np.ndarray)

    Vt_sparse = bfs.calculate_potential_matrices(vt_G, allow_sparse=True)
    assert len(bfs.sdisp_xc) > 1
    assert isinstance(Vt_sparse, SparseDisplacedPotentialMatrices)
    np.testing.assert_allclose(Vt_sparse[1:], Vt_dense[1:], atol=1e-13)
    np.testing.assert_allclose(Vt_sparse[-1], Vt_dense[-1], atol=1e-13)
    np.testing.assert_allclose(Vt_sparse.to_dense(), Vt_dense, atol=1e-13)


def test_lcao_band_comm_collect_gpw_and_convert_critical5_high10(in_tmp_dir):
    """Test LCAO band_comm > 1 collect_bands, chunked gather & convert_to."""
    from ase.units import Bohr
    from gpaw.core import PWDesc

    if world.size < 2:
        pytest.skip('Requires MPI size >= 2')

    atoms = Atoms('C' * 6,
                  positions=[[1.5 + 1.4 * i, 3.0, 3.0] for i in range(6)],
                  cell=[10.5, 6.0, 6.0], pbc=True)
    _, _, calc = _run_lcao(
        atoms, basis='sz(dzp)',
        parallel={'band': 2, 'domain': world.size // 2, 'gpu': False},
        convergence={'energy': 1e-8, 'density': 1e-7})

    ibzwfs = calc.dft.ibzwfs
    wfs = ibzwfs._wfs_u[0]
    assert wfs.band_comm.size == 2

    C_full = wfs.gather_wave_function_coefficients()
    C_sub = wfs.gather_wave_function_coefficients(1, 5)
    if wfs.domain_band_comm.rank == 0:
        np.testing.assert_allclose(C_sub, C_full[1:5], atol=1e-13)

    w_col = wfs.collect_bands(1, 5)
    if wfs.band_comm.rank == 0:
        assert w_col is not None
        assert w_col.nbands == 4
        if wfs.domain_band_comm.rank == 0:
            np.testing.assert_allclose(
                w_col.C_nM.data, C_full[1:5], atol=1e-13)

    psit_ug = wfs.to_uniform_grid(1, 5)
    assert psit_ug.dims == (4,)

    pw = PWDesc(ecut=8.0, cell=atoms.cell / Bohr, comm=wfs.domain_comm)
    pw_ibz = ibzwfs.convert_to('pw', pw=pw, nbands=wfs.nbands + 2)
    assert pw_ibz.nbands == wfs.nbands + 2

    calc.write('lcao_stream_test.gpw', mode='all')
    world.barrier()
    calc2 = GPAW('lcao_stream_test.gpw', parallel={'gpu': False}, txt=None)
    assert abs(calc2.get_potential_energy()
               - calc.get_potential_energy()) < 1e-9


def test_sparse_block_diag_product_bounds_and_int64_high6():
    """C++ sparse_block_diag_product uses int64 meta and validates bounds."""
    from gpaw.core.atom_arrays import _get_sparse_block_diag_product_fn

    fn = _get_sparse_block_diag_product_fn()
    if fn is None:
        pytest.skip('sparse_block_diag_product C++ helper unavailable')

    P_flat = np.ones(6, dtype=np.float64)
    dH_flat = np.eye(2, dtype=np.float64).ravel()
    cols = np.array([0, 1, 2], dtype=np.intc)
    out = np.zeros((3, 3), dtype=np.float64)

    # Wrong meta dtype (int32) rejected with TypeError
    with pytest.raises(TypeError):
        fn(P_flat, dH_flat, cols,
           np.array([[0, 0, 0, 3, 2, 0, 3]], dtype=np.intc), 0, out)

    # Out-of-bounds p_off / column index rejected with ValueError
    with pytest.raises(ValueError):
        fn(P_flat, dH_flat, cols,
           np.array([[99, 0, 0, 3, 2, 0, 3]], dtype=np.int64), 0, out)
    bad_cols = np.array([0, 99, 2], dtype=np.intc)
    with pytest.raises(ValueError):
        fn(P_flat, dH_flat, bad_cols,
           np.array([[0, 0, 0, 3, 2, 0, 3]], dtype=np.int64), 0, out)

    # Valid int64 call succeeds
    fn(P_flat, dH_flat, cols,
       np.array([[0, 0, 0, 3, 2, 0, 3]], dtype=np.int64), 0, out)
    np.testing.assert_allclose(out, 2.0, atol=1e-13)


def test_part4_wave5b_noncollinear_sparse_and_lcao_fixes(tmp_path):
    """Verify O2 sigma_y sign, non-Hermitian sparse BDP, masks, kick, gpw."""
    from gpaw.core.atom_arrays import _get_sparse_block_diag_product_fn
    from gpaw.gpu import (as_np, cupy as cp_mod, cupy_is_fake)
    from gpaw.new.c import GPU_ENABLED
    from gpaw.new.lcao.hamiltonian import CollinearHamiltonianMatrixCalculator

    # 5B-2: Non-collinear O2 LCAO magmoms along +y and +z agree identically
    d_o2 = 1.21
    o2_z = Atoms('O2', positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 3.0 + d_o2]],
                 cell=[6.0, 6.0, 8.0], pbc=False)
    o2_y = o2_z.copy()
    o2_z.calc = GPAW(
        mode='lcao', basis='sz(dzp)', xc='LDA', symmetry='off',
        magmoms=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        convergence={'density': 1e-6}, communicator=serial_comm, txt=None)
    e_z = o2_z.get_potential_energy()

    o2_y.calc = GPAW(
        mode='lcao', basis='sz(dzp)', xc='LDA', symmetry='off',
        magmoms=[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        convergence={'density': 1e-6}, communicator=serial_comm, txt=None)
    e_y = o2_y.get_potential_energy()
    assert abs(e_y - e_z) < 1e-7

    # 5B-4 & 5B-1B: Non-Hermitian complex sparse block_diag_product (CPU & GPU)
    nao = 12
    atomdist = AtomDistribution([0, 0], serial_comm)
    layout = AtomArraysLayout([3, 2], atomdist=atomdist, dtype=np.complex128)
    dH_layout = AtomArraysLayout([(3, 3), (2, 2)], atomdist=atomdist,
                                 dtype=np.complex128)
    rng = np.random.default_rng(702)
    P_dense = layout.empty(nao)
    P_dense.data[:] = 0.0
    cols0 = np.array([1, 3, 5, 7, 9], dtype=np.intc)
    cols1 = np.array([2, 4, 8, 10], dtype=np.intc)
    b0 = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    b1 = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    P_dense.data[cols0, 0:3] = b0
    P_dense.data[cols1, 3:5] = b1
    dH_aii = dH_layout.empty()
    for a, ni in enumerate([3, 2]):
        dH_aii[a] = rng.normal(size=(ni, ni)) + 1j * rng.normal(size=(ni, ni))

    out_ref = Matrix(nao, nao, dtype=np.complex128)
    out_ref.data[:] = 0.0
    block_diag_product(P_dense, dH_aii, out_ref)

    sp_cpu = SparseAtomProjectors(
        layout, nao, {0: cols0, 1: cols1}, {0: b0.copy(), 1: b1.copy()})
    out_cpu = Matrix(nao, nao, dtype=np.complex128)
    out_cpu.data[:] = 0.0
    block_diag_product(sp_cpu, dH_aii, out_cpu)
    np.testing.assert_allclose(out_cpu.data, out_ref.data, atol=1e-12)

    # cpupy path with non-zero M1 offset via mocked my_row_range
    sp_gpu = sp_cpu.to_xp(cp_mod)
    out_gpu = Matrix(4, nao, dtype=np.complex128, xp=cp_mod)
    out_gpu.data[:] = 0.0
    orig_range = out_gpu.dist.my_row_range
    out_gpu.dist.my_row_range = lambda: (4, 8)
    try:
        block_diag_product(sp_gpu, dH_aii.to_xp(cp_mod), out_gpu)
    finally:
        out_gpu.dist.my_row_range = orig_range
    np.testing.assert_allclose(
        as_np(out_gpu.data), out_ref.data[4:8], atol=1e-12)
    assert callable(_get_sparse_block_diag_product_fn())

    # 5B-3: active_x_masks rejects Mstart < 0 or nM < req_M with ValueError
    atoms = Atoms('H2', positions=[[2.0, 2.0, 2.0], [2.0, 2.0, 2.8]],
                  cell=[4.0, 4.0, 4.8], pbc=True)
    gd = GridDescriptor([8, 8, 10], atoms.cell, pbc_c=True, comm=serial_comm)
    sp0 = Spline.from_data(0, 1.0, np.linspace(1.0, 0.0, 15))
    bf = BasisFunctions(gd, [[sp0], [sp0]], cut=True)
    bf.set_positions(atoms.get_scaled_positions())
    xw = np.zeros(len(bf.lfc.get_volume_indices()
                      if hasattr(bf.lfc, 'get_volume_indices')
                      else [0, 1]), dtype=np.intc)
    if len(bf.atom_indices) == 2:
        xw = np.zeros(2, dtype=np.intc)
        with pytest.raises(ValueError):
            bf.lfc.active_x_masks(xw, 2, -1, 2, 2)
        with pytest.raises(ValueError):
            bf.lfc.active_x_masks(xw, 2, 0, 2, 0)

    # 5B-1A & 5B-1C & 5B-9 & 5B-6: GPU (cpupy or real CUDA) LCAO forces + gpw
    try:
        has_real_cuda = (not cupy_is_fake) and bool(cp_mod.cuda.is_available())
    except Exception:
        has_real_cuda = False
    can_run_gpu = (not GPU_ENABLED and cupy_is_fake) or has_real_cuda

    h2_ref = Atoms('H2', positions=[[2.0, 2.0, 2.0], [2.0, 2.0, 2.8]],
                   cell=[5.0, 5.0, 5.8], pbc=True)
    if can_run_gpu:
        h2_ref.calc = GPAW(
            mode='lcao', basis='sz(dzp)', xc='LDA',
            parallel={'gpu': True},
            convergence={'density': 1e-5}, communicator=serial_comm, txt=None)
        e_g = h2_ref.get_potential_energy()
        F_g = h2_ref.get_forces()
        assert np.all(np.isfinite(F_g))

        gpw_path = str(tmp_path / 'lcao_gpu_p4_test.gpw')
        h2_ref.calc.write(gpw_path, mode='all')
        calc_re = GPAW(gpw_path, parallel={'gpu': True},
                       communicator=serial_comm, txt=None)
        assert abs(calc_re.get_potential_energy() - e_g) < 1e-8
    else:
        h2_ref.calc = GPAW(
            mode='lcao', basis='sz(dzp)', xc='LDA',
            convergence={'density': 1e-5}, communicator=serial_comm, txt=None)
        h2_ref.get_potential_energy()

    # 5B-9: CollinearHamiltonianMatrixCalculator(include_kinetic=False)
    ham_calc = CollinearHamiltonianMatrixCalculator(
        V_sxMM=h2_ref.calc.dft.potential.v_sMM if hasattr(
            h2_ref.calc.dft.potential, 'v_sMM') else [np.zeros((1, 2, 2))],
        dH_asii=h2_ref.calc.dft.potential.dH_asii,
        basis=h2_ref.calc.dft.scf_loop.hamiltonian.basis,
        include_kinetic=False)
    wfs_g = h2_ref.calc.dft.ibzwfs._wfs_u[0]
    V_test = np.zeros((1, wfs_g.C_nM.shape[1], wfs_g.C_nM.shape[1]))
    V_test[0] = np.eye(V_test.shape[1]) * 0.5
    ham_calc.V_sxMM = [V_test]
    V_orig = V_test.copy()
    ham_calc.calculate_matrix(wfs_g)
    np.testing.assert_allclose(V_test, V_orig, atol=1e-14)


def test_part4_lcao_all_electron_wf_mpi():
    """Verify get_all_electron_wave_function in LCAO across world ranks."""
    atoms = Atoms('H2', positions=[[2.0, 2.0, 2.0], [2.0, 2.0, 2.8]],
                  cell=[5.0, 5.0, 5.8], pbc=True)
    atoms.calc = GPAW(
        mode='lcao', basis='sz(dzp)', xc='LDA',
        kpts=(2, 1, 1),
        convergence={'density': 1e-5}, communicator=world, txt=None)
    atoms.get_potential_energy()
    psi = atoms.calc.dft.ibzwfs.get_all_electron_wave_function(
        band=0, kpt=min(1, len(atoms.calc.dft.ibzwfs.ibz) - 1),
        grid_spacing=0.2)
    if world.rank == 0:
        assert psi is not None and np.all(np.isfinite(psi.data))
    else:
        assert psi is None


def test_phase9c_spinor_lcao_to_uniform_grid():
    """Verify H5 spinor ncomponents==4 LCAOWaveFunctions.to_uniform_grid."""
    from gpaw.gpu import as_np
    atoms = Atoms('H2', positions=[[2.0, 2.0, 2.0], [2.0, 2.0, 2.8]],
                  cell=[4.5, 4.5, 5.3], pbc=True)
    atoms.calc = GPAW(
        mode='lcao', basis='sz(dzp)', xc='LDA', symmetry='off',
        magmoms=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        convergence={'density': 1e-4}, communicator=serial_comm, txt=None)
    atoms.get_potential_energy()
    wfs = atoms.calc.dft.ibzwfs._wfs_u[0]
    psit_nsR = wfs.to_uniform_grid(0, 2)
    assert psit_nsR.data.shape[:2] == (2, 2)
    assert np.all(np.isfinite(as_np(psit_nsR.data)))

    orig_pmi = wfs.P_aMi
    wfs._P_ani = None
    wfs.P_aMi = None
    try:
        with pytest.raises(RuntimeError):
            _ = wfs.P_ani
    finally:
        wfs.P_aMi = orig_pmi
