import math
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as sla
from ase import Atoms
from ase.build import bulk

from gpaw.gpu import as_np, cupy as cp
import gpaw.new.lcao.forces as lcao_forces
from gpaw import GPAW
from gpaw.benchmark.systems import systems
from gpaw.core.atom_arrays import AtomDistribution
from gpaw.core.matrix import Matrix
from gpaw.lfc import BasisFunctions
from gpaw.lfc import LocalizedFunctionsCollection as LFC
from gpaw.mpi import serial_comm, world
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.spline import Spline
from gpaw.utilities.tools import tri2full


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('dist_mode', ['serial', 'rank0', 'row_dist'])
def test_matrix_eighl_trmm_and_partial_nvecs(dtype, dist_mode):
    if dist_mode == 'serial' and world.size > 1:
        comm = serial_comm
    else:
        comm = world

    M = 24
    rng = np.random.default_rng(101 if dtype == np.float64 else 202)
    A = rng.normal(size=(M, M))
    H_raw = rng.normal(size=(M, M))
    if dtype == np.complex128:
        A = A + 1j * rng.normal(size=(M, M))
        H_raw = H_raw + 1j * rng.normal(size=(M, M))
    S_ref = A @ A.T.conj() + 2.0 * np.eye(M)
    H_ref = 0.5 * (H_raw + H_raw.T.conj())

    eigs_ref, C_ref = sla.eigh(H_ref, S_ref)
    L_ref = sla.inv(sla.cholesky(S_ref, lower=True))

    if dist_mode == 'serial':
        dist = None
    elif dist_mode == 'rank0':
        dist = (comm, 1, 1)
    else:
        dist = (comm, comm.size, 1)

    for n_vecs in [None, 1, 7, M]:
        H0 = Matrix(M, M, dtype=dtype, dist=(comm, 1, 1))
        L0 = H0.new()
        if comm.rank == 0:
            H0.data[:] = H_ref
            L0.data[:] = L_ref
        if dist is None:
            H = Matrix(M, M, dtype=dtype)
            L = Matrix(M, M, dtype=dtype)
            H.data[:] = H_ref
            L.data[:] = L_ref
        else:
            H = H0.new(dist=dist)
            L = L0.new(dist=dist)
            H0.redist(H)
            L0.redist(L)

        eigs = H.eighl(L, n_vecs=n_vecs)
        nv = M if n_vecs is None else n_vecs
        assert len(eigs) == nv
        assert np.allclose(eigs, eigs_ref[:nv], rtol=1e-13, atol=1e-13)

        H_check = Matrix(M, M, dtype=dtype, dist=(comm, 1, 1))
        if dist is None:
            H_check.data[:] = H.data
        else:
            H.redist(H_check)

        if comm.rank == 0:
            C_got = H_check.data[:, :nv]
            res = H_ref @ C_got - S_ref @ C_got @ np.diag(eigs)
            assert np.max(np.abs(res)) < 1e-12
            overlap = C_got.T.conj() @ S_ref @ C_got
            assert np.allclose(overlap, np.eye(nv), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_cupy_eighl_partial_nvecs(dtype):
    if world.size > 1:
        return
    M = 14
    nv = 5
    rng = np.random.default_rng(55 if dtype == np.float64 else 66)
    A = rng.normal(size=(M, M))
    H_raw = rng.normal(size=(M, M))
    if dtype == np.complex128:
        A = A + 1j * rng.normal(size=(M, M))
        H_raw = H_raw + 1j * rng.normal(size=(M, M))
    S_ref = A @ A.T.conj() + 2.0 * np.eye(M)
    H_ref = 0.5 * (H_raw + H_raw.T.conj())
    eigs_ref, _ = sla.eigh(H_ref, S_ref)
    L_ref = sla.inv(sla.cholesky(S_ref, lower=True))

    H = Matrix(M, M, dtype=dtype, data=cp.asarray(H_ref.copy()), xp=cp)
    L = Matrix(M, M, dtype=dtype, data=cp.asarray(L_ref.copy()), xp=cp)
    eigs = H.eighl(L, n_vecs=nv)
    assert len(eigs) == nv
    eigs_np = as_np(eigs)
    assert np.allclose(eigs_np, eigs_ref[:nv], rtol=1e-12, atol=1e-12)
    C_got = as_np(H.data)[:, :nv]
    res = H_ref @ C_got - S_ref @ C_got @ np.diag(eigs_np)
    assert np.max(np.abs(res)) < 1e-11


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('transposed', [False, True])
@pytest.mark.parametrize('eigs_flag', [False, True])
def test_parallel_rho_mm_and_l_mm(dtype, transposed, eigs_flag):
    M = 28
    nbands = 12
    rng = np.random.default_rng(707 if dtype == np.float64 else 808)
    C_data = rng.normal(size=(nbands, M))
    A = rng.normal(size=(M, M))
    if dtype == np.complex128:
        C_data = C_data + 1j * rng.normal(size=(nbands, M))
        A = A + 1j * rng.normal(size=(M, M))
    S_data = A @ A.T.conj() + 2.0 * np.eye(M)
    occ_n = np.array([2.0, 2.0, 1.5, 1.0, 0.5, 0.25, -0.5, 0.0,
                      1.0, 0.0, 0.0, 0.0])
    eig_n = np.linspace(-2.5, 1.2, nbands)

    atomdist = AtomDistribution.from_atom_indices(
        [0] if world.rank == 0 else [], comm=world, natoms=1)
    C_nM = Matrix(nbands, M, dtype=dtype, data=C_data.copy())
    S_MM = Matrix(M, M, dtype=dtype, data=S_data.copy())
    T_MM = Matrix(M, M, dtype=dtype, data=np.zeros((M, M), dtype=dtype))
    P_aMi = SimpleNamespace(data=np.zeros((M, 0), dtype=dtype))
    wfs = LCAOWaveFunctions(
        setups=SimpleNamespace(nao=M),
        tci_derivatives=None,
        basis=SimpleNamespace(sphere_a=[]),
        C_nM=C_nM,
        S_MM=S_MM,
        T_MM=T_MM,
        P_aMi=P_aMi,
        relpos_ac=np.zeros((1, 3)),
        atomdist=atomdist,
        domain_band_comm=world,
        weight=0.5,
        ncomponents=1)
    wfs._occ_n = occ_n.copy()
    wfs.eig_n = eig_n.copy()

    rho_got = wfs.calculate_density_matrix(
        eigs=eigs_flag, transposed=transposed)

    f_n = wfs.weight * wfs.spin_degeneracy * occ_n
    if eigs_flag:
        f_n = f_n * eig_n
    rho_ref = (C_data.T.conj() * f_n) @ C_data
    if transposed:
        rho_ref = rho_ref.conj()
    assert np.allclose(rho_got, rho_ref, rtol=1e-14, atol=1e-14)

    # Also verify non-redundant L_MM matches serial S_MM.invcholesky()
    L_ref = S_MM.copy()
    L_ref.invcholesky()
    L_got = wfs.L_MM
    L_full = L_ref.new(dist=(world, 1, 1))
    L_got.redist(L_full)
    if world.rank == 0:
        assert np.allclose(L_full.data, L_ref.data, rtol=1e-13, atol=1e-13)


def test_sparse_tci_and_streaming_nq_forces(monkeypatch):
    # Periodic Si supercell with 2 k-points: verify sparse O(N) TCI and
    # streaming forces (with forced _MAX_TCI_CACHE_BYTES = 1) match cached.
    atoms = bulk('Si', 'diamond', a=5.43).repeat((2, 1, 1))
    calc = GPAW(mode='lcao',
                basis='sz(dzp)',
                h=0.25,
                kpts=(2, 1, 1),
                parallel={'domain': world.size, 'gpu': False},
                symmetry='off',
                xc='LDA',
                communicator=world,
                txt=None)
    atoms.calc = calc
    F_cached = atoms.get_forces()

    # Verify AtomPairRegistry neighbors consistency
    wfs0 = calc.dft.ibzwfs._wfs_u[0]
    tci = wfs0.tci_derivatives.manytci.tci
    nat = len(atoms)
    for a1 in range(nat):
        nbrs = set(tci.a1a2.get_neighbors(a1))
        expected = {a2 for a2 in range(nat)
                    if tci.a1a2.get(a1, a2) is not None}
        assert nbrs == expected

    # Force streaming mode and tiny pair cache to exercise single-q uncached
    # nesting and sparse neighbor iteration
    monkeypatch.setattr(lcao_forces, '_MAX_TCI_CACHE_BYTES', 1)
    monkeypatch.setattr(lcao_forces, '_MAX_SINGLE_Q_CACHE_BYTES', 1)
    wfs0.tci_derivatives._derivatives_q.clear()
    wfs0.tci_derivatives._pair_ot_cache.clear()
    wfs0.tci_derivatives._pair_p_cache.clear()
    wfs0.tci_derivatives._pair_cache_bytes = 0

    calls = []
    orig_ot = tci.dOdR_dTdR

    def wrapped_ot(a1, a2, q=None):
        calls.append((a1, a2, q))
        return orig_ot(a1, a2, q=q)

    monkeypatch.setattr(tci, 'dOdR_dTdR', wrapped_ot)
    calc.dft.results.pop('forces', None)
    F_stream = calc.dft.calculate_forces()
    assert np.allclose(F_stream, F_cached, rtol=1e-12, atol=1e-12)
    # Every uncached pair (a1, a2) is evaluated at most once per q (a2 <= a1)
    assert world.sum_scalar(len(calls)) > 0
    assert len(calls) == len(set(calls))
    assert all(q_arg is not None for _, _, q_arg in calls)


def test_noncollinear_lcao_forces_issue21(monkeypatch):
    from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions

    # Work around upstream LCAOIBZWaveFunctions.normalize_density bug (which
    # sums magnetization components into pseudo_charge) to validate FD parity.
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
    calc = GPAW(mode='lcao',
                basis='sz(dzp)',
                h=0.25,
                magmoms=[[0.3, 0.4, 0.8], [-0.2, 0.5, 0.7]],
                symmetry='off',
                xc='LDA',
                parallel={'gpu': False},
                communicator=world,
                txt=None)
    atoms.calc = calc
    F_cached = atoms.get_forces()

    # Finite-difference reference on z-coordinate
    eps = 1e-4
    pos0 = atoms.get_positions().copy()
    atoms.set_positions(pos0 + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, eps]]))
    e_p = atoms.get_potential_energy()
    atoms.set_positions(pos0 - np.array([[0.0, 0.0, 0.0], [0.0, 0.0, eps]]))
    e_m = atoms.get_potential_energy()
    fz_fd = -(e_p - e_m) / (2.0 * eps)
    assert abs(fz_fd - F_cached[1, 2]) < 5e-4

    # Streaming mode parity for non-collinear forces (at identical SCF state)
    atoms.set_positions(pos0)
    F_ref = atoms.get_forces()
    wfs0 = calc.dft.ibzwfs._wfs_u[0]
    monkeypatch.setattr(lcao_forces, '_MAX_TCI_CACHE_BYTES', 1)
    wfs0.tci_derivatives._derivatives_q.clear()
    calc.dft.results.pop('forces', None)
    F_stream = calc.dft.calculate_forces()
    assert np.allclose(F_stream, F_ref, rtol=1e-12, atol=1e-12)


def test_v3cl6_2n_noncollinear_forces():
    if world.size > 1:
        return
    atoms = systems['V3Cl6-2N']()
    calc = GPAW(mode='lcao',
                basis='dzp',
                h=0.25,
                magmoms=getattr(atoms, '_magmoms', None),
                symmetry='off',
                xc='LDA',
                parallel={'gpu': False},
                convergence={'maximum iterations': 2, 'density': 1e-1},
                txt=None)
    atoms.calc = calc
    F = atoms.get_forces()
    assert F.shape == (len(atoms), 3)
    assert np.all(np.isfinite(F))


def test_sparse_vt_xmm_and_sdisp_xc_compression():
    # Molecule placed near corner of periodic cell with small cutoff so
    # create_displacement_arrays spans multiple periodic cells, most empty.
    a = 8.0
    gd = GridDescriptor((24, 24, 24), [a, a, a], pbc_c=True, comm=world)
    kd = KPointDescriptor([(0.17, -0.23, 0.31)])
    splines = [Spline.from_data(l, 2.2, np.linspace(1.0, 0.0, 35)**2)
               for l in range(2)]
    spos_ac = np.array([[0.05, 0.05, 0.05], [0.95, 0.95, 0.95]])
    basis = BasisFunctions(gd, [splines] * 2, kd, dtype=complex)
    basis.set_positions(spos_ac)

    _, full_sdisp = basis.create_displacement_arrays()
    assert basis.sdisp_xc[0].tolist() == [0, 0, 0]
    assert len(basis.sdisp_xc) <= len(full_sdisp)

    rng = np.random.default_rng(314)
    vt_G = rng.uniform(0.5, 1.5, size=gd.n_c)
    Vt_xMM = basis.calculate_potential_matrices(vt_G)
    assert Vt_xMM.shape == (len(basis.sdisp_xc), basis.Mmax, basis.Mmax)

    kpt_c = np.array([0.17, -0.23, 0.31])
    phases = np.exp(2j * np.pi * (basis.sdisp_xc @ kpt_c))
    V_rest = np.einsum('x,xmn->mn', phases[1:], Vt_xMM[1:])
    V_reconstructed = Vt_xMM[0] + V_rest + V_rest.T.conj()

    V_ref = np.zeros((basis.Mmax, basis.Mmax), dtype=complex)
    basis.calculate_potential_matrix(vt_G, V_ref, 0)
    tri2full(V_ref)
    assert np.allclose(V_reconstructed, V_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('M_target', [64, 352])
def test_batched_gamma_lcao_to_grid_and_integrate2(dtype, M_target):
    L = 14.0
    gd = GridDescriptor((24, 24, 24), [L, L, L], pbc_c=False, comm=world)
    kd = None if dtype is np.float64 else KPointDescriptor(None)
    splines = [Spline.from_data(l, 2.0, np.linspace(1.0, 0.0, 35)**2)
               for l in range(3)]  # 9 per atom
    natoms = max(2, M_target // 9)
    spos_ac = np.array([
        [0.35 + 0.02 * (a % 6), 0.35 + 0.02 * ((a // 6) % 6), 0.50]
        for a in range(natoms)
    ])
    basis = BasisFunctions(gd, [splines] * natoms, kd=kd, dtype=dtype)
    basis.set_positions(spos_ac)

    rng = np.random.default_rng(11 if dtype == np.float64 else 22)
    nb = 7
    C_nM = rng.normal(size=(nb, basis.Mmax))
    if dtype is np.complex128:
        C_nM = C_nM + 1j * rng.normal(size=(nb, basis.Mmax))
    psit_batched = gd.zeros(nb, dtype=dtype)
    psit_ref = gd.zeros(nb, dtype=dtype)

    basis.lcao_to_grid(C_nM, psit_batched, q=0)
    for n in range(nb):
        basis.lfc.lcao_to_grid(C_nM[n], psit_ref[n], 0)
    assert np.allclose(psit_batched, psit_ref, rtol=1e-12, atol=1e-12)

    # Batched BasisFunctions.integrate2 vs single-band lfc.integrate
    c_batched = np.zeros((nb, basis.Mmax), dtype=dtype)
    c_ref = np.zeros((nb, basis.Mmax), dtype=dtype)
    basis.integrate2(psit_batched, c_batched, q=0)
    for n in range(nb):
        basis.lfc.integrate(psit_batched[n], c_ref[n], 0)
    assert np.allclose(c_batched, c_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_inverted_lfc_derivative(dtype):
    a = 8.0
    gd = GridDescriptor((24, 24, 24), [a, a, a], pbc_c=True, comm=world)
    kd = KPointDescriptor(
        None if dtype is np.float64 else [(0.13, -0.17, 0.29)])
    sp0 = Spline.from_data(0, 2.5, np.linspace(1.0, 0.0, 40)**2)
    sp1 = Spline.from_data(1, 2.5, np.linspace(1.0, 0.0, 40)**2)
    sp2 = Spline.from_data(2, 2.5, np.linspace(1.0, 0.0, 40)**2)
    spos = np.array([[0.30, 0.30, 0.30],
                     [0.37, 0.34, 0.32],
                     [0.44, 0.39, 0.35]])
    lfc = LFC(gd, [[sp0, sp1, sp2]] * 3, kd=kd, dtype=dtype)
    lfc.set_positions(spos)

    rng = np.random.default_rng(77 if dtype == np.float64 else 88)
    nb = 10
    a_xG = rng.normal(size=(nb,) + tuple(gd.n_c))
    if dtype is np.complex128:
        a_xG = a_xG + 1j * rng.normal(size=(nb,) + tuple(gd.n_c))

    q = -1 if dtype is np.float64 else 0
    c_batched = lfc.dict(nb, derivative=True)
    lfc.derivative(a_xG, c_batched, q=q)

    for b in range(nb):
        c_ref = lfc.dict(1, derivative=True)
        lfc.derivative(a_xG[b:b + 1], c_ref, q=q)
        for a_idx in c_batched:
            assert np.allclose(c_batched[a_idx][b], c_ref[a_idx][0],
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_matrix_eighl_noncontiguous_and_blacs_partial(dtype):
    M = 10
    nv = 3
    rng = np.random.default_rng(314 if dtype == np.float64 else 271)
    A = rng.normal(size=(M, M))
    H_raw = rng.normal(size=(M, M))
    if dtype == np.complex128:
        A = A + 1j * rng.normal(size=(M, M))
        H_raw = H_raw + 1j * rng.normal(size=(M, M))
    S_ref = A @ A.T.conj() + 2.0 * np.eye(M)
    H_ref = 0.5 * (H_raw + H_raw.T.conj())
    eigs_ref, _ = sla.eigh(H_ref, S_ref)
    L_ref = sla.inv(sla.cholesky(S_ref, lower=True))

    # Non-C-contiguous rank-0 H and L must still hit rank-0 transform
    comm0 = serial_comm
    H_nc = Matrix(M, M, dtype=dtype, dist=(comm0, 1, 1),
                  data=np.asfortranarray(H_ref.copy()))
    L_nc = Matrix(M, M, dtype=dtype, dist=(comm0, 1, 1),
                  data=np.asfortranarray(L_ref.copy()))
    assert not H_nc.data.flags.c_contiguous
    eigs_nc = H_nc.eighl(L_nc, n_vecs=nv)
    assert np.allclose(eigs_nc, eigs_ref[:nv], rtol=1e-12, atol=1e-12)
    C_nc = H_nc.data[:, :nv]
    assert np.max(
        np.abs(H_ref @ C_nc - S_ref @ C_nc @ np.diag(eigs_nc))) < 1e-11

    # Distributed BLACSDistribution (r, c, br=4, bc=4) with nv=3 < br
    if world.size >= 2:
        r = 2
        c = world.size // 2 if world.size % 2 == 0 else 1
        if r * c == world.size:
            H0 = Matrix(M, M, dtype=dtype, dist=(world, 1, 1))
            L0 = Matrix(M, M, dtype=dtype, dist=(world, 1, 1))
            if world.rank == 0:
                H0.data[:] = H_ref
                L0.data[:] = L_ref
            H_b = Matrix(M, M, dtype=dtype, dist=(world, r, c, 4, 4))
            L_b = Matrix(M, M, dtype=dtype, dist=(world, r, c, 4, 4))
            H0.redist(H_b)
            L0.redist(L_b)
            eigs_b = H_b.eighl(L_b, n_vecs=nv)
            assert np.allclose(eigs_b, eigs_ref[:nv], rtol=1e-12, atol=1e-12)
            H_b.redist(H0)
            if world.rank == 0:
                C_b = H0.data[:, :nv]
                res_b = H_ref @ C_b - S_ref @ C_b @ np.diag(eigs_b)
                assert np.max(np.abs(res_b)) < 1e-11


def test_lfc_adversarial_validation():
    gd = GridDescriptor((16, 16, 16), [8.0, 8.0, 8.0], pbc_c=True,
                        comm=serial_comm)
    sp = Spline.from_data(0, 2.0, np.linspace(1.0, 0.0, 30)**2)
    basis = BasisFunctions(gd, [[sp]], kd=None, dtype=np.float64)
    basis.set_positions([[0.5, 0.5, 0.5]])
    lfc = basis.lfc

    with pytest.raises((TypeError, ValueError)):
        lfc.active_x_displacements(np.zeros(0, dtype=np.intc), 1)
    with pytest.raises((TypeError, ValueError)):
        lfc.calculate_potential_matrices(
            np.zeros(16 * 16 * 16, dtype=np.complex128),
            np.zeros((1, basis.Mmax, basis.Mmax)),
            np.zeros(lfc.nW if hasattr(lfc, 'nW') else 1, dtype=np.intc),
            0, basis.Mmax)
    with pytest.raises((TypeError, ValueError)):
        lfc.lcao_to_grid(np.zeros((2, basis.Mmax)),
                         np.zeros((1,) + tuple(gd.n_c)), -1)
    with pytest.raises((TypeError, ValueError)):
        lfc.lcao_to_grid(np.zeros((1, basis.Mmax)),
                         np.zeros((1, 2, 2, 2)), -1)
    with pytest.raises((TypeError, ValueError)):
        lfc.derivative(np.zeros((1,) + tuple(gd.n_c)),
                       np.zeros((1, basis.Mmax, 3)),
                       np.eye(3), np.array(gd.n_c, dtype=int),
                       ['bad_spline'] * basis.Mmax,
                       np.zeros(3, dtype=int), np.zeros((10, 3)), -1)


def test_lcao_forces_global_ni_parity(monkeypatch):
    from gpaw.core.matrix import HAS_SCALAPACK
    import gpaw.cgpaw as cgpaw

    # 1. Verify scalapack_redist rejects non-float64/complex128 dtypes
    if HAS_SCALAPACK:
        desc = np.array([1, -1, 2, 2, 2, 2, 0, 0, 2], dtype=np.intc)
        f32 = np.zeros((2, 2), dtype=np.float32)
        with pytest.raises(TypeError):
            cgpaw.scalapack_redist(
                desc, desc, f32, f32, 2, 2, 1, 1, 1, 1, -1, 'G')

    # 2. Asymmetric atom near corner ensures some MPI ranks have nI == 0
    # Must not deadlock regardless of _MAX_TCI_CACHE_BYTES
    atoms = Atoms('H2', positions=[[0.5, 0.5, 0.5], [0.5, 0.5, 1.3]],
                  cell=[8.0, 8.0, 8.0], pbc=True)
    a1 = atoms.copy()
    a1.calc = GPAW(mode='lcao', basis='sz(dzp)', xc='LDA',
                   parallel={'gpu': False},
                   communicator=world, txt=None)
    f_ref = a1.get_forces()

    monkeypatch.setattr(lcao_forces, '_MAX_TCI_CACHE_BYTES', 1)
    a2 = atoms.copy()
    a2.calc = GPAW(mode='lcao', basis='sz(dzp)', xc='LDA',
                   parallel={'gpu': False},
                   communicator=world, txt=None)
    f_stream = a2.get_forces()
    assert np.allclose(f_stream, f_ref, atol=1e-11)
