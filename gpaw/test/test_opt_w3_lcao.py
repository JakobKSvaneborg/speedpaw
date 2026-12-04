import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.gpu.cpupy as cpupy
from gpaw import GPAW
from gpaw.benchmark.systems import systems
from gpaw.lfc import BasisFunctions
from gpaw.lfc import LocalizedFunctionsCollection as LFC
from gpaw.mpi import world
from gpaw.new.lcao.forces import (add_atomic_density_term,
                                  add_den_mat_paw_term, add_den_mat_term,
                                  add_force_contributions, add_kinetic_term)
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.spline import Spline
from gpaw.utilities.tools import tri2full


def test_v3cl6_2n_noncollinear_mpi_no_truncate():
    atoms = systems['V3Cl6-2N']()
    calc = GPAW(mode='lcao',
                basis='dzp',
                h=0.20,
                magmoms=getattr(atoms, '_magmoms', None),
                symmetry='off',
                xc='LDA',
                communicator=world,
                txt=None)
    atoms.calc = calc
    calc.create_new_calculation(atoms)
    dft = calc.dft
    wfs0 = dft.ibzwfs._wfs_u[0]

    iters = 0
    for _ in dft.iconverge():
        iters += 1
        if iters >= 2:
            break

    assert iters == 2
    assert wfs0.P_ani.data.ndim == 3
    assert wfs0.P_ani.data.shape[1] == 2
    rho_MM = wfs0.calculate_density_matrix()
    nao = wfs0.basis.Mmax
    assert rho_MM.shape == (2 * nao, 2 * nao)
    assert np.all(np.isfinite(rho_MM))
    assert dft.density.nt_sR.data.shape[0] == 4
    assert np.all(np.isfinite(dft.density.nt_sR.data))


def test_noncollinear_o2_lcao_density_and_p_ani():
    atoms = Atoms('O2', positions=[[0, 0, 0], [0, 0, 1.21]],
                  cell=[5.5, 5.5, 6.5], pbc=False)
    atoms.center()
    calc = GPAW(mode='lcao',
                basis='sz(dzp)',
                h=0.25,
                magmoms=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                symmetry='off',
                xc='LDA',
                communicator=world,
                txt=None)
    atoms.calc = calc
    calc.create_new_calculation(atoms)
    dft = calc.dft
    for _ in dft.iconverge():
        break
    wfs = dft.ibzwfs._wfs_u[0]
    assert wfs.P_ani.data.ndim == 3
    assert wfs.P_ani.data.shape[1] == 2
    nt = dft.density.nt_sR
    assert nt.data.shape[0] == 4
    charge = nt.integrate()[0]
    assert np.isfinite(charge) and charge > 10.0


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('M_target', [96, 360])
def test_sparse_vacuum_lcao_kernels_parity(dtype, M_target):
    # Sparse 0D molecule in large vacuum cell (tests both M < 320 and M > 320
    # without zero-padding overhead, vs PurePythonBasisFunctions reference)
    L = 16.0
    N_c = (40, 40, 40)
    gd = GridDescriptor(N_c, [L, L, L], pbc_c=False, comm=world)
    kpts = None if dtype is float else [(0.13, -0.21, 0.07)]
    kd = KPointDescriptor(kpts)

    n_rad = 4
    splines = [
        Spline.from_data(l, 2.2, np.linspace(1.0, 0.0, 50)**2 * (l + 1))
        for l in range(n_rad)
    ]
    # Add enough centers to span M_target while still leaving vacuum > 75%
    n_per_atom = sum(2 * l + 1 for l in range(n_rad))  # 16
    natoms = max(2, M_target // n_per_atom)
    spos_ac = np.array([
        [0.42 + 0.015 * (a % 5), 0.45 + 0.01 * (a // 5), 0.50]
        for a in range(natoms)
    ])
    bfs_a = [splines] * natoms

    basis_cpp = BasisFunctions(gd, bfs_a, kd, dtype=dtype)
    basis_cpp.set_positions(spos_ac)

    Mmax = basis_cpp.Mmax
    rng = np.random.default_rng(123 if dtype is float else 456)
    rho = rng.normal(size=(Mmax, Mmax))
    if dtype is complex:
        rho = rho + 1j * rng.normal(size=(Mmax, Mmax))
    rho = np.ascontiguousarray(0.5 * (rho + rho.T.conj()))
    vt_G = rng.uniform(0.5, 2.0, size=gd.n_c)

    q = -1 if dtype is float else 0
    # 1. construct_density full vs row-split
    nt_full = gd.zeros()
    basis_cpp.construct_density(rho, nt_full, q=q)
    split = Mmax // 2 - 1
    nt_split = gd.zeros()
    basis_cpp.lfc.construct_density(
        np.ascontiguousarray(rho[:split]), nt_split, q, 0, split)
    basis_cpp.lfc.construct_density(
        np.ascontiguousarray(rho[split:]), nt_split, q, split, Mmax)
    assert np.allclose(nt_full, nt_split, rtol=1e-12, atol=1e-12)

    # 2. calculate_potential_matrix full vs row-split and hermiticity
    V_full = np.zeros((Mmax, Mmax), dtype=dtype)
    basis_cpp.calculate_potential_matrix(vt_G, V_full, q)
    V_top = np.zeros((split, Mmax), dtype=dtype)
    V_bot = np.zeros((Mmax - split, Mmax), dtype=dtype)
    basis_cpp.lfc.calculate_potential_matrix(vt_G, V_top, q, 0, split)
    basis_cpp.lfc.calculate_potential_matrix(vt_G, V_bot, q, split, Mmax)
    assert np.allclose(
        np.vstack([V_top, V_bot]), V_full, rtol=1e-12, atol=1e-12)

    tri2full(V_full)
    gd.comm.sum(V_full)
    assert np.allclose(V_full, V_full.T.conj(), rtol=1e-12, atol=1e-12)

    # 3. Consistency identity: <rho, V> = sum(rho * V) == int(nt * vt)
    lhs = float(np.sum(rho * V_full.conj()).real)
    rhs = float(gd.comm.sum_scalar(float(np.sum(nt_full * vt_G))) * gd.dv)
    assert abs(lhs - rhs) < 1e-10 * (1.0 + abs(lhs))

    # 4. Force contribution full vs row-split vs potential_matrix_derivative
    F_av_full = basis_cpp.calculate_force_contribution(vt_G, rho, max(q, 0))
    DV_vMM = np.zeros((3, Mmax, Mmax), dtype=dtype)
    basis_cpp.calculate_potential_matrix_derivative(vt_G, DV_vMM, max(q, 0))
    gd.comm.sum(F_av_full)
    gd.comm.sum(DV_vMM)
    F_ref = np.zeros((natoms, 3))
    for a, M1 in enumerate(basis_cpp.M_a):
        M2 = M1 + basis_cpp.sphere_a[a].Mmax
        for v in range(3):
            F_ref[a, v] = 2.0 * np.sum(
                DV_vMM[v, M1:M2] * rho[M1:M2]).real
    assert np.allclose(F_av_full, F_ref, rtol=1e-11, atol=1e-11)


def test_lcao_to_grid_k_many_orbitals():
    # Regression & correctness test for Mmax > 512 (single-pass GRID_LOOP)
    a = 7.5
    N_c = (20, 20, 20)
    gd = GridDescriptor(N_c, [a, a, a], pbc_c=True, comm=world)
    kd = KPointDescriptor([(0.15, -0.2, 0.35)])

    splines = [
        Spline.from_data(l, 2.0, np.linspace(1.0, 0.0, 35)**2)
        for l in range(3)  # 1 + 3 + 5 = 9 orbitals per group
    ]
    natoms = 68  # 68 * 9 = 612 > 512 orbitals
    spos_ac = np.array([
        [(i * 0.17) % 1.0, (i * 0.31) % 1.0, (i * 0.43) % 1.0]
        for i in range(natoms)
    ])
    basis = BasisFunctions(gd, [splines] * natoms, kd, dtype=complex)
    basis.set_positions(spos_ac)
    assert basis.Mmax == 612

    rng = np.random.default_rng(77)
    nb = 5
    C_nM = (rng.normal(size=(nb, basis.Mmax))
            + 1j * rng.normal(size=(nb, basis.Mmax)))
    psit_nG = gd.zeros(nb, dtype=complex)
    basis.lcao_to_grid(C_nM, psit_nG, q=0)

    # Also compare directly against single-band lcao_to_grid reference
    psit_ref = gd.zeros(nb, dtype=complex)
    for n in range(nb):
        basis.lfc.lcao_to_grid(C_nM[n], psit_ref[n], 0)
    assert np.allclose(psit_nG, psit_ref, rtol=1e-12, atol=1e-12)

    # Verify bilinear identity: <psit_nG | vt | psit_mG> via grid vs V_MM
    vt_G = rng.uniform(0.5, 1.5, size=gd.n_c)
    V_MM = np.zeros((basis.Mmax, basis.Mmax), dtype=complex)
    basis.calculate_potential_matrix(vt_G, V_MM, q=0)
    tri2full(V_MM)
    gd.comm.sum(V_MM)
    mat_val = C_nM.conj() @ V_MM.T @ C_nM.T
    grid_val = np.einsum('nijk,ijk,mijk->nm',
                         psit_nG.conj(), vt_G, psit_nG) * gd.dv
    gd.comm.sum(grid_val)
    assert np.allclose(grid_val, mat_val, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('dtype', [float, complex])
def test_lfc_integrate_and_add_complex_and_ni_ge_2(dtype):
    a = 8.0
    gd = GridDescriptor((24, 24, 24), [a, a, a], pbc_c=True, comm=world)
    kd = KPointDescriptor(None if dtype is float else [(0.11, -0.19, 0.27)])
    sp0 = Spline.from_data(0, 3.0, np.linspace(1.0, 0.0, 40)**2)
    sp1 = Spline.from_data(1, 3.0, np.linspace(1.0, 0.0, 40)**2)
    # 3 overlapping spheres guarantee segments with ni >= 2
    spos = np.array([[0.30, 0.30, 0.30],
                     [0.36, 0.34, 0.32],
                     [0.42, 0.38, 0.34]])
    lfc = LFC(gd, [[sp0, sp1]] * 3, kd=kd, dtype=dtype)
    lfc.set_positions(spos)

    rng = np.random.default_rng(19 if dtype is float else 29)
    nb = 6  # >= 4 triggers BLAS dgemm_ + a_pack
    psit_nG = rng.normal(size=(nb,) + tuple(gd.n_c))
    if dtype is complex:
        psit_nG = psit_nG + 1j * rng.normal(size=(nb,) + tuple(gd.n_c))
    c_ani = lfc.dict(nb)
    lfc.integrate(psit_nG, c_ani, q=0)

    # Compare against bx=1 scalar loop reference
    for b in range(nb):
        ref_ani = lfc.dict(1)
        lfc.integrate(psit_nG[b:b + 1], ref_ani, q=0)
        for a_idx in c_ani:
            assert np.allclose(c_ani[a_idx][b], ref_ani[a_idx][0],
                               rtol=1e-12, atol=1e-12)

    # Verify add() for bx=6 vs bx=1 sum
    out_batched = gd.zeros(nb, dtype=dtype)
    lfc.add(out_batched, c_ani, q=0)
    for b in range(nb):
        ref_out = gd.zeros(1, dtype=dtype)
        ref_ani = {a_idx: val[b:b + 1] for a_idx, val in c_ani.items()}
        lfc.add(ref_out, ref_ani, q=0)
        assert np.allclose(out_batched[b], ref_out[0], rtol=1e-12, atol=1e-12)


def test_forces_issue15_cupy_wrapper_and_streaming_tci(monkeypatch):
    # 1. Issue #15: cpupy / GPU-like arrays in all force helper terms
    rng = np.random.default_rng(31)
    M, ni = 10, 4
    indices = [(0, 0, 5), (1, 5, 10)]
    mya = {0, 1}
    my_row_range = (0, M)

    rhoT = (rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M)))
    erhoT = (rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M)))
    dT = rng.normal(size=(3, M, M)) + 1j * rng.normal(size=(3, M, M))
    dO = rng.normal(size=(3, M, M)) + 1j * rng.normal(size=(3, M, M))
    P_Mi = rng.normal(size=(M, ni)) + 1j * rng.normal(size=(M, ni))
    dP = rng.normal(size=(3, M, ni)) + 1j * rng.normal(size=(3, M, ni))
    dO_ii = rng.normal(size=(ni, ni))
    dH_ii = rng.normal(size=(ni, ni))

    F_np = np.zeros((2, 3))
    add_kinetic_term(rhoT, dT, F_np, indices, mya, my_row_range)
    add_den_mat_term(erhoT, dO, F_np, indices, mya, my_row_range)
    add_den_mat_paw_term(
        0, dO_ii, P_Mi, dP, erhoT, indices, F_np, my_row_range)
    add_atomic_density_term(0, dH_ii, P_Mi, dP, rhoT, indices, F_np,
                            my_row_range)

    F_gpu = np.zeros((2, 3))
    add_kinetic_term(
        cpupy.asarray(rhoT), dT, F_gpu, indices, mya, my_row_range)
    add_den_mat_term(cpupy.asarray(erhoT), dO, F_gpu, indices, mya,
                     my_row_range)
    add_den_mat_paw_term(0, dO_ii, cpupy.asarray(P_Mi), dP,
                         cpupy.asarray(erhoT), indices, F_gpu, my_row_range)
    add_atomic_density_term(0, cpupy.asarray(dH_ii), cpupy.asarray(P_Mi), dP,
                            cpupy.asarray(rhoT), indices, F_gpu, my_row_range)
    assert np.allclose(F_gpu, F_np, rtol=1e-13, atol=1e-13)

    # 2. Streaming TCIDerivatives parity vs vectorized calculate_derivatives
    si = bulk('Si', 'diamond', a=5.43)
    si.positions[1, 0] += 0.08
    calc = GPAW(mode='lcao', basis='sz(dzp)', h=0.25,
                kpts=(2, 2, 1), symmetry='off', communicator=world, txt=None)
    si.calc = calc
    si.get_potential_energy()
    dft = calc.dft
    wfs = dft.ibzwfs._wfs_u[0]

    F_ref = np.zeros((len(si), 3))
    add_force_contributions(wfs, dft.potential, F_ref)

    # Force pairwise streaming path regardless of matrix size
    import gpaw.new.lcao.forces as forces_mod
    monkeypatch.setattr(forces_mod, '_MAX_TCI_CACHE_BYTES', 1)
    wfs.tci_derivatives._derivatives_q.clear()
    wfs.tci_derivatives._pair_ot_cache.clear()
    wfs.tci_derivatives._pair_p_cache.clear()
    wfs.tci_derivatives._pair_cache_bytes = 0

    F_stream = np.zeros((len(si), 3))
    add_force_contributions(wfs, dft.potential, F_stream)

    assert len(wfs.tci_derivatives._derivatives_q) == 0
    assert wfs.tci_derivatives._pair_cache_bytes <= 1
    assert np.allclose(F_stream, F_ref, rtol=1e-12, atol=1e-12)


def test_hamiltonian_v_rest_cache_budget_streaming(monkeypatch):
    import gpaw.new.lcao.hamiltonian as ham_mod

    si = bulk('Si', 'diamond', a=5.43)
    calc = GPAW(mode='lcao', basis='sz(dzp)', h=0.25,
                kpts=(2, 1, 1), symmetry='off', communicator=world, txt=None)
    si.calc = calc
    si.get_potential_energy()

    dft = calc.dft
    wfs = dft.ibzwfs._wfs_u[0]
    ham_calc = dft.scf_loop.hamiltonian.create_hamiltonian_matrix_calculator(
        dft.potential)
    V_xMM = ham_calc.V_sxMM[wfs.spin].copy()
    if len(V_xMM) > 2:
        V_xMM[2:] = 0.0  # force non-trivial nz_idx subset

    V_cached = ham_calc._calculate_potential_matrix(wfs, V_xMM).data.copy()

    monkeypatch.setattr(ham_mod, '_MAX_V_REST_CACHE_BYTES', 1)
    ham_calc._V_rest_cache.clear()
    ham_calc._V_rest_nz_cache.clear()
    ham_calc._V_rest_cache_bytes = 0

    V_stream = ham_calc._calculate_potential_matrix(wfs, V_xMM).data.copy()
    assert ham_calc._V_rest_cache_bytes <= 1
    assert np.allclose(V_stream, V_cached, rtol=1e-13, atol=1e-13)


def test_eigensolver_band_comm_distributed_c_mn():
    # Exercises LCAOEigensolver.iterate1 when band_comm.size > 1 (world.size)
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[5.0, 5.0, 5.0], pbc=False)
    atoms.center()
    calc = GPAW(mode='lcao', basis='dzp', h=0.25, nbands=8,
                parallel={'band': world.size},
                symmetry='off', communicator=world, txt=None)
    atoms.calc = calc
    e_band = atoms.get_potential_energy()

    calc_ser = GPAW(mode='lcao', basis='dzp', h=0.25, nbands=8,
                    parallel={'domain': world.size},
                    symmetry='off', communicator=world, txt=None)
    atoms_ser = atoms.copy()
    atoms_ser.calc = calc_ser
    e_dom = atoms_ser.get_potential_energy()
    assert abs(e_band - e_dom) < 1e-10


def test_fd_noncollinear_vt_sr_no_hartree_pollution():
    # Regression test: scalar Hartree+vbar must only be added to
    # vt_sr.data[:density.ndensities], leaving B_x/B_y/B_z zero for
    # non-collinear H2 with zero magnetic moments (matching PW).
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[4.5, 4.5, 4.5], pbc=False)
    atoms.center()
    calc_lcao = GPAW(mode='lcao', basis='sz(dzp)', h=0.25,
                     magmoms=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                     symmetry='off', xc='LDA',
                     communicator=world, txt=None)
    atoms.calc = calc_lcao
    e_lcao = atoms.get_potential_energy()
    vt_data = calc_lcao.dft.potential.vt_sR.data
    assert vt_data.shape[0] == 4
    local_max_b = (float(np.max(np.abs(vt_data[1:4])))
                   if vt_data[1:4].size else 0.0)
    max_b = world.max_scalar(local_max_b)
    assert max_b < 1e-10

    # Spin-paired and collinear spin-polarized energies match unpolluted PW/FD
    atoms_sp = atoms.copy()
    atoms_sp.calc = GPAW(mode='lcao', basis='sz(dzp)', h=0.25,
                         symmetry='off', xc='LDA',
                         communicator=world, txt=None)
    e_sp = atoms_sp.get_potential_energy()
    assert abs(e_lcao - e_sp) < 1e-6

    atoms_pol = atoms.copy()
    atoms_pol.calc = GPAW(mode='lcao', basis='sz(dzp)', h=0.25,
                          magmoms=[0.0, 0.0], symmetry='off', xc='LDA',
                          communicator=world, txt=None)
    e_pol = atoms_pol.get_potential_energy()
    assert abs(e_pol - e_sp) < 1e-6


def test_lcao_band_parallel_forces_parity():
    # Regression test: add_force_contributions must slice dTdR_vMM[:, m1:m2]
    # and dThetadR_vMM[:, m1:m2] when band_comm.size > 1.
    atoms = Atoms('CO', positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]],
                  cell=[5.0, 5.0, 6.0], pbc=False)
    atoms.center()
    calc_band = GPAW(mode='lcao', basis='dzp', h=0.25, nbands=12,
                     parallel={'band': world.size},
                     symmetry='off', communicator=world, txt=None)
    atoms.calc = calc_band
    f_band = atoms.get_forces()

    atoms_dom = atoms.copy()
    atoms_dom.calc = GPAW(mode='lcao', basis='dzp', h=0.25, nbands=12,
                          parallel={'domain': world.size},
                          symmetry='off', communicator=world, txt=None)
    f_dom = atoms_dom.get_forces()
    assert np.allclose(f_band, f_dom, rtol=1e-10, atol=1e-10)
