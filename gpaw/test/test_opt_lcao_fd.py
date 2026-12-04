import numpy as np
import pytest
from ase import Atoms

from gpaw import GPAW
from gpaw.fd_operators import Laplace
from gpaw.lfc import LocalizedFunctionsCollection as LFC
from gpaw.new.lcao.forces import (add_atomic_density_term,
                                  add_den_mat_paw_term)
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.poisson import FastPoissonSolver
from gpaw.spline import Spline
from gpaw.transformers import Transformer
from gpaw.utilities.blas import mmm
from gpaw.utilities.gauss import Gaussian
from gpaw.utilities.timing import NullTimer


def test_lcao_tci_cache_and_move_atoms():
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[5.0, 5.0, 5.0], pbc=False)
    atoms.center()
    calc = GPAW(mode='lcao', basis='sz(dzp)', h=0.25,
                kpts=(1, 1, 1), symmetry='off', txt=None)
    atoms.calc = calc
    e1 = atoms.get_potential_energy()
    f1 = atoms.get_forces()
    tci1 = calc.dft.ibzwfs.tciexpansions
    assert tci1 is not None

    atoms.positions[1, 2] += 0.05
    e2 = atoms.get_potential_energy()
    f2 = atoms.get_forces()
    tci2 = calc.dft.ibzwfs.tciexpansions
    assert tci2 is tci1
    assert np.isfinite(e2) and e2 != e1
    assert f2.shape == (2, 3) and not np.allclose(f1, f2)


def test_lcao_forces_kpts_and_paw_contraction():
    # Verify O(N_atoms * M * ni) PAW force contraction against dense M x M ref
    rng = np.random.default_rng(7)
    M, ni = 11, 5
    indices = [(0, 0, 5), (1, 5, 11)]
    for dtype in (float, complex):
        P_Mi = rng.normal(size=(M, ni))
        dPdR_vMi = rng.normal(size=(3, M, ni))
        erhoT_MM = rng.normal(size=(M, M))
        rhoT_MM = rng.normal(size=(M, M))
        if dtype is complex:
            P_Mi = P_Mi + 1j * rng.normal(size=(M, ni))
            dPdR_vMi = dPdR_vMi + 1j * rng.normal(size=(3, M, ni))
            erhoT_MM = erhoT_MM + 1j * rng.normal(size=(M, M))
            rhoT_MM = rhoT_MM + 1j * rng.normal(size=(M, M))
        dO_ii = rng.normal(size=(ni, ni))
        dH_ii = rng.normal(size=(ni, ni))

        F_opt = np.zeros((2, 3))
        add_den_mat_paw_term(1, dO_ii, P_Mi, dPdR_vMi, erhoT_MM,
                             indices, F_opt, (0, M))
        add_atomic_density_term(1, dH_ii, P_Mi, dPdR_vMi, rhoT_MM,
                                indices, F_opt, (0, M))

        F_ref = np.zeros((2, 3))
        dOP_iM = np.zeros((ni, M), dtype)
        dHP_iM = np.zeros((ni, M), dtype)
        mmm(1.0, dO_ii.astype(dtype), 'N', P_Mi, 'C', 0.0, dOP_iM)
        mmm(1.0, dH_ii.astype(dtype), 'N', P_Mi, 'C', 0.0, dHP_iM)
        Z_MM = np.zeros((M, M), dtype)
        A_MM = np.zeros((M, M), dtype)
        for v in range(3):
            mmm(1.0, dPdR_vMi[v], 'N', dOP_iM, 'N', 0.0, Z_MM)
            ZE_M = np.einsum('MN, MN -> M', Z_MM, erhoT_MM).real
            mmm(1.0, dPdR_vMi[v], 'N', dHP_iM, 'N', 0.0, A_MM)
            AR_M = np.einsum('MN, MN -> M', A_MM, rhoT_MM).real
            for a, M1, M2 in indices:
                dE_z = 2 * ZE_M[M1:M2].sum()
                dE_a = 2 * AR_M[M1:M2].sum()
                F_ref[a, v] -= dE_z - dE_a
                F_ref[1, v] += dE_z - dE_a
        assert np.allclose(F_opt, F_ref, atol=1e-12)


def test_lcao_kpts_scf_and_forces():
    # Periodic 1D chain with k-points exercises complex H_MM,
    # construct_density, and fused force contributions.
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.8]],
                  cell=[4.5, 4.5, 2.0], pbc=(False, False, True))
    atoms.center(axis=(0, 1))
    calc = GPAW(mode='lcao', basis='dzp', h=0.18, kpts=(1, 1, 5),
                nbands=4, txt=None)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    # Verify finite-difference force consistency along periodic z
    eps = 1e-3
    atoms_p = atoms.copy()
    atoms_p.positions[1, 2] += eps
    atoms_p.calc = GPAW(mode='lcao', basis='dzp', h=0.18, kpts=(1, 1, 5),
                        nbands=4, txt=None)
    ep = atoms_p.get_potential_energy()
    atoms_m = atoms.copy()
    atoms_m.positions[1, 2] -= eps
    atoms_m.calc = GPAW(mode='lcao', basis='dzp', h=0.18, kpts=(1, 1, 5),
                        nbands=4, txt=None)
    em = atoms_m.get_potential_energy()
    f_fd = -(ep - em) / (2 * eps)
    assert abs(f[1, 2] - f_fd) < 2e-3


def test_lfc_band_blocked_integrate_add_and_basis():
    gd = GridDescriptor((16, 16, 16), (6.0, 6.0, 6.0), pbc_c=True)
    s = Spline.from_data(l=0, rmax=2.0, f_g=np.array([1.0, 0.8, 0.2, 0.0]))
    p = Spline.from_data(l=1, rmax=2.0, f_g=np.array([1.0, 0.8, 0.2, 0.0]))
    spos_ac = np.array([[0.2, 0.3, 0.4], [0.55, 0.6, 0.5]])

    for dtype, kpts in ((float, None), (complex, [(0.1, 0.2, 0.3)])):
        kd = KPointDescriptor(kpts) if kpts is not None else None
        lfc = LFC(gd, [[s, p], [s, p]], kd=kd, dtype=dtype)
        lfc.set_positions(spos_ac)
        # 21 bands exercises B=16 + remainder 5
        nb = 21
        rng = np.random.default_rng(12)
        c_ani = lfc.dict(nb)
        for a in c_ani:
            arr = rng.normal(size=c_ani[a].shape)
            if dtype is complex:
                arr = arr + 1j * rng.normal(size=c_ani[a].shape)
            c_ani[a][:] = arr
        psi_multi = gd.zeros(nb, dtype=dtype)
        psi_single = gd.zeros(nb, dtype=dtype)
        lfc.add(psi_multi, c_ani, q=0)
        for n in range(nb):
            c_1 = {a: c_ani[a][n:n + 1] for a in c_ani}
            lfc.add(psi_single[n:n + 1], c_1, q=0)
        assert np.allclose(psi_multi, psi_single, atol=1e-13)

        out_multi = lfc.dict(nb)
        out_single = lfc.dict(nb)
        lfc.integrate(psi_multi, out_multi, q=0)
        for n in range(nb):
            o_1 = {a: out_single[a][n:n + 1] for a in out_single}
            lfc.integrate(psi_multi[n:n + 1], o_1, q=0)
        for a in out_multi:
            assert np.allclose(out_multi[a], out_single[a], atol=1e-13)


@pytest.mark.parametrize('pbc', [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (True, True, False),
    (True, False, True),
    (False, True, True),
    (True, True, True),
])
def test_fast_poisson_rfft_and_cached_plan(pbc):
    gd = GridDescriptor((15, 16, 17), (7.0, 8.0, 9.0), pbc_c=pbc)
    gauss = Gaussian(gd)
    rho = gauss.get_gauss(0) - gauss.get_gauss(1)
    if all(pbc):
        rho -= gd.integrate(rho) / gd.volume
    ps = FastPoissonSolver(nn=3)
    ps.set_grid_descriptor(gd)
    phi_fast = gd.zeros()
    ps.solve_neutral(phi_fast, rho, timer=NullTimer())
    phi_ref = gd.zeros()
    ps.solve_neutral(phi_ref, rho.astype(complex), timer=NullTimer())
    err = gd.comm.max_scalar(float(np.max(np.abs(phi_fast - phi_ref))))
    assert err < 1e-12


def test_fd_scf_forces_and_ortho3_stencil():
    # Test orthogonal nn=3 Laplace, persistent BC buffers, batched operators,
    # preconditioner, and batched calculate_kinetic_energy.
    gd = GridDescriptor(
        (16, 20, 24), (6.0, 7.0, 8.0), pbc_c=(True, False, True))
    lap_ortho = Laplace(gd, -0.5, 3, float)
    rng = np.random.default_rng(99)
    a_xg = rng.normal(size=(10,) + tuple(gd.n_c))
    out1 = np.empty_like(a_xg)
    out2 = np.empty_like(a_xg)
    lap_ortho.apply(a_xg, out1)
    for m in range(10):
        lap_ortho.apply(a_xg[m], out2[m])
    assert np.allclose(out1, out2, atol=1e-13)

    # Test Transformer restrict/interpolate batched vs single
    gd_f = gd.refine()
    tr = Transformer(gd_f, gd, 3, float)
    af_xg = rng.normal(size=(10,) + tuple(gd_f.n_c))
    c_batched = np.empty_like(a_xg)
    c_single = np.empty_like(a_xg)
    tr.apply(af_xg, c_batched)
    for m in range(10):
        tr.apply(af_xg[m], c_single[m])
    assert np.allclose(c_batched, c_single, atol=1e-13)

    # Full FD SCF + forces check
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.75]],
                  cell=[4.5, 4.5, 4.5], pbc=(False, True, False))
    atoms.center()
    atoms.calc = GPAW(mode='fd', h=0.25, nbands=3, txt=None)
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-4)


def test_lcao_zero_offcell_v_rest():
    from types import SimpleNamespace
    from gpaw.mpi import serial_comm
    from gpaw.new.lcao.hamiltonian import CollinearHamiltonianMatrixCalculator

    rng = np.random.default_rng(7)
    sdisp_xc = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    basis = SimpleNamespace(sdisp_xc=sdisp_xc)
    V_xMM = np.zeros((3, 4, 4), dtype=float)
    V_xMM[0] = rng.normal(size=(4, 4))

    calc = CollinearHamiltonianMatrixCalculator(
        [V_xMM], None, basis, include_kinetic=False)
    sdisp_out, V_xN = calc._get_V_rest(V_xMM)
    assert len(sdisp_out) == 0
    assert V_xN.shape == (0, 0)

    wfs = SimpleNamespace(
        dtype=complex,
        band_comm=serial_comm,
        xp=np,
        kpt_c=np.array([0.25, 0.1, 0.0]),
    )
    V_MM = calc._calculate_potential_matrix(wfs, V_xMM)
    assert np.allclose(V_MM.data.real, V_xMM[0])
    assert np.allclose(V_MM.data.imag, 0.0)


def test_fd_uneven_mpi_chunksize(comm):
    # Odd non-periodic grid splits produce different local ng2 across domains;
    # MPI chunksize must agree across all domain ranks.
    from gpaw.mpi import serial_comm
    g_c = (24, 22, 20)
    cell = (7.0, 6.5, 6.0)
    gd_par = GridDescriptor(g_c, cell, pbc_c=(False, False, False), comm=comm)
    gd_ser = GridDescriptor(
        g_c, cell, pbc_c=(False, False, False), comm=serial_comm)
    rng = np.random.default_rng(11)
    a_full = rng.normal(size=(7,) + tuple(gd_ser.n_c))
    s0 = gd_par.beg_c - gd_ser.beg_c
    s1 = gd_par.end_c - gd_ser.beg_c
    a_loc = np.ascontiguousarray(a_full[:, s0[0]:s1[0], s0[1]:s1[1], s0[2]:s1[2]])
    lap_par = Laplace(gd_par, -0.5, 3, float)
    lap_ser = Laplace(gd_ser, -0.5, 3, float)
    out_loc = np.empty_like(a_loc)
    out_ser = np.empty_like(a_full)
    lap_par.apply(a_loc, out_loc)
    lap_ser.apply(a_full, out_ser)
    ref_loc = out_ser[:, s0[0]:s1[0], s0[1]:s1[1], s0[2]:s1[2]]
    assert np.allclose(out_loc, ref_loc, atol=1e-12)


def test_lfc_construct_density_periodic_folding():
    from gpaw.lfc import BasisFunctions
    from gpaw.mpi import serial_comm
    # Small periodic cell with extended splines creates many periodic images
    # per basis orbital (ni >> nu), exercising construct_density folding.
    gd = GridDescriptor((10, 10, 10), (3.0, 3.0, 3.0),
                        pbc_c=True, comm=serial_comm)
    s = Spline.from_data(l=0, rmax=3.2, f_g=np.array([1.0, 0.7, 0.2, 0.0]))
    p = Spline.from_data(l=1, rmax=3.2, f_g=np.array([1.0, 0.7, 0.2, 0.0]))
    spos_ac = np.array([[0.15, 0.25, 0.35], [0.65, 0.7, 0.5]])

    rng = np.random.default_rng(77)
    for dtype, kpts in ((float, None), (complex, [(0.15, 0.25, 0.35)])):
        kd = KPointDescriptor(kpts) if kpts is not None else None
        basis = BasisFunctions(gd, [[s, p], [s, p]], kd=kd, dtype=dtype)
        basis.set_positions(spos_ac)
        lfc = LFC(gd, [[s, p], [s, p]], kd=kd, dtype=dtype)
        lfc.set_positions(spos_ac)
        Mmax = basis.Mmax
        rho = rng.normal(size=(Mmax, Mmax))
        if dtype is complex:
            rho = rho + 1j * rng.normal(size=(Mmax, Mmax))
        rho = 0.5 * (rho + rho.T.conj())

        c_ani = {a: np.zeros((Mmax, sp.Mmax), dtype=dtype)
                 for a, sp in enumerate(basis.sphere_a)}
        for a, sp in enumerate(basis.sphere_a):
            m0 = basis.M_a[a]
            c_ani[a][m0:m0 + sp.Mmax] = np.eye(sp.Mmax, dtype=dtype)
        phi_MG = gd.zeros(Mmax, dtype=dtype)
        q_arg = -1 if dtype is float else 0
        lfc.add(phi_MG, c_ani, q=q_arg)
        phi_flat = phi_MG.reshape(Mmax, -1)
        nt_ref = np.einsum(
            'mg,mn,ng->g', phi_flat.conj(), rho, phi_flat,
        ).real.reshape(gd.n_c)

        nt_out = gd.zeros()
        basis.construct_density(rho, nt_out, q=q_arg)
        assert np.allclose(nt_out, nt_ref, rtol=1e-11, atol=1e-12)

        # Also exercise row-distributed [Mstart:Mstop] path (e.g. band split)
        mid = basis.sphere_a[0].Mmax
        nt_split = gd.zeros()
        basis.set_matrix_distribution(0, mid)
        basis.construct_density(
            np.ascontiguousarray(rho[:mid]), nt_split, q=q_arg)
        basis.set_matrix_distribution(mid, Mmax)
        basis.construct_density(
            np.ascontiguousarray(rho[mid:]), nt_split, q=q_arg)
        assert np.allclose(nt_split, nt_ref, rtol=1e-11, atol=1e-12)



