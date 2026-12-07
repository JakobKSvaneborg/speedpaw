import numpy as np
import pytest
from ase import Atoms

from gpaw import GPAW
from gpaw.lfc import BasisFunctions, LocalizedFunctionsCollection as LFC
from gpaw.lcao.overlap import BlochPhases, LazySphericalHarmonicsDerivative
from gpaw.mpi import serial_comm
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.sphere.spherical_harmonics import nablarlYL
from gpaw.spline import Spline


def _make_periodic_basis(M_target_gt_320=False, dtype=float, kpts=None,
                         grid_n=(10, 10, 10), cell=(3.2, 3.2, 3.2)):
    gd = GridDescriptor(grid_n, cell, pbc_c=True, comm=serial_comm)
    s = Spline.from_data(l=0, rmax=3.0, f_g=np.array([1.0, 0.7, 0.2, 0.0]))
    p = Spline.from_data(l=1, rmax=3.0, f_g=np.array([1.0, 0.7, 0.2, 0.0]))
    d = Spline.from_data(l=2, rmax=2.5, f_g=np.array([1.0, 0.6, 0.15, 0.0]))
    if not M_target_gt_320:
        splines = [[s, p, d], [s, p]]  # 9 + 4 = 13
        spos_ac = np.array([[0.15, 0.25, 0.35], [0.65, 0.7, 0.5]])
    else:
        # 36 atoms * 9 = 324 > 320 to exercise sparse nM > 320 path
        rng = np.random.default_rng(123)
        splines = [[s, p, d] for _ in range(36)]
        spos_ac = rng.uniform(0.05, 0.95, size=(36, 3))
    kd = KPointDescriptor(kpts) if kpts is not None else None
    basis = BasisFunctions(gd, splines, kd=kd, dtype=dtype, cut=True)
    basis.set_positions(spos_ac)
    lfc = LFC(gd, splines, kd=kd, dtype=dtype, cut=True)
    lfc.set_positions(spos_ac)
    return gd, basis, lfc


@pytest.mark.parametrize('nM_gt_320', [False, True])
@pytest.mark.parametrize('dtype,kpts', [
    (float, None),
    (complex, [(0.15, 0.25, 0.35)]),
])
def test_force_contribution_and_row_dist(nM_gt_320, dtype, kpts):
    gd, basis, _ = _make_periodic_basis(
        M_target_gt_320=nM_gt_320, dtype=dtype, kpts=kpts,
        grid_n=(8, 8, 8) if nM_gt_320 else (10, 10, 10))
    rng = np.random.default_rng(42)
    Mmax = basis.Mmax
    vt_G = rng.normal(size=tuple(gd.n_c))
    rho_MM = rng.normal(size=(Mmax, Mmax))
    if dtype is complex:
        rho_MM = rho_MM + 1j * rng.normal(size=(Mmax, Mmax))
    rho_MM = np.ascontiguousarray(0.5 * (rho_MM + rho_MM.T.conj()))
    q = -1 if dtype is float else 0

    # Reference from independent calculate_potential_matrix_derivative
    DVt_vMM = np.zeros((3, Mmax, Mmax), dtype=dtype)
    basis.set_matrix_distribution(0, Mmax)
    basis.calculate_potential_matrix_derivative(vt_G, DVt_vMM, q)
    F_ref_vM = np.einsum('vmn,mn->vm', DVt_vMM, rho_MM).real

    # Full range c == -1 via BasisFunctions.calculate_force_contribution
    F_av_full = basis.calculate_force_contribution(vt_G, rho_MM, q)

    # Also test raw C++ c == -1 vs c = 0, 1, 2 directly and split inside shell
    cspline_M = basis._cspline_M_arr
    h_cv = basis._h_cv_c
    split = 2 if not nM_gt_320 else 5  # splits inside p/d shell
    F_vM_split = np.zeros((3, Mmax))
    F_c_split = np.zeros((3, Mmax))
    for Mstart, Mstop in [(0, split), (split, Mmax)]:
        rho_sub = np.ascontiguousarray(rho_MM[Mstart:Mstop])
        F_loc = np.zeros((3, Mstop - Mstart))
        basis.lfc.calculate_potential_matrix_force_contribution(
            vt_G, rho_sub, F_loc, h_cv, gd.n_c, q, -1,
            cspline_M, gd.beg_c, basis.pos_Wv, Mstart, Mstop)
        F_vM_split[:, Mstart:Mstop] = F_loc

        for c in range(3):
            Fc_loc = np.zeros(Mstop - Mstart)
            basis.lfc.calculate_potential_matrix_force_contribution(
                vt_G, rho_sub, Fc_loc, h_cv, gd.n_c, q, c,
                cspline_M, gd.beg_c, basis.pos_Wv, Mstart, Mstop)
            F_c_split[c, Mstart:Mstop] = Fc_loc

    assert np.allclose(F_vM_split, F_ref_vM, rtol=1e-11, atol=1e-12)
    assert np.allclose(F_c_split, F_ref_vM, rtol=1e-11, atol=1e-12)

    F_av_ref = np.zeros((len(basis.M_a), 3))
    for a, M1 in enumerate(basis.M_a):
        M2 = M1 + basis.sphere_a[a].Mmax
        F_av_ref[a] = 2.0 * F_ref_vM[:, M1:M2].sum(axis=1)
    assert np.allclose(F_av_full, F_av_ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize('nM_gt_320', [False, True])
@pytest.mark.parametrize('dtype,kpts', [
    (float, None),
    (complex, [(0.15, 0.25, 0.35)]),
])
def test_construct_density_and_potential_matrices(nM_gt_320, dtype, kpts):
    gd, basis, lfc = _make_periodic_basis(
        M_target_gt_320=nM_gt_320, dtype=dtype, kpts=kpts,
        grid_n=(8, 8, 8) if nM_gt_320 else (10, 10, 10))
    rng = np.random.default_rng(77)
    Mmax = basis.Mmax
    q = -1 if dtype is float else 0

    # Build basis function grid values explicitly via lfc.add
    c_ani = {a: np.zeros((Mmax, sp.Mmax), dtype=dtype)
             for a, sp in enumerate(basis.sphere_a)}
    for a, sp in enumerate(basis.sphere_a):
        m0 = basis.M_a[a]
        c_ani[a][m0:m0 + sp.Mmax] = np.eye(sp.Mmax, dtype=dtype)
    phi_MG = gd.zeros(Mmax, dtype=dtype)
    lfc.add(phi_MG, c_ani, q=q)
    phi_flat = phi_MG.reshape(Mmax, -1)

    # 1. construct_density (full and shell-splitting row distribution)
    rho = rng.normal(size=(Mmax, Mmax))
    if dtype is complex:
        rho = rho + 1j * rng.normal(size=(Mmax, Mmax))
    rho = np.ascontiguousarray(0.5 * (rho + rho.T.conj()))
    nt_ref = np.einsum('mg,mn,ng->g', phi_flat.conj(), rho,
                       phi_flat).real.reshape(gd.n_c)

    nt_full = gd.zeros()
    basis.set_matrix_distribution(0, Mmax)
    basis.construct_density(rho, nt_full, q=q)
    assert np.allclose(nt_full, nt_ref, rtol=1e-11, atol=1e-12)

    split = 2 if not nM_gt_320 else 5
    nt_split = gd.zeros()
    basis.set_matrix_distribution(0, split)
    basis.construct_density(np.ascontiguousarray(rho[:split]), nt_split, q=q)
    basis.set_matrix_distribution(split, Mmax)
    basis.construct_density(np.ascontiguousarray(rho[split:]), nt_split, q=q)
    assert np.allclose(nt_split, nt_ref, rtol=1e-11, atol=1e-12)

    # 2. calculate_potential_matrix (full & shell-split)
    vt_G = rng.normal(size=tuple(gd.n_c))
    V_ref = (phi_flat * (vt_G.ravel() * gd.dv)) @ phi_flat.conj().T
    V_out = np.zeros((Mmax, Mmax), dtype=dtype)
    basis.set_matrix_distribution(0, Mmax)
    basis.calculate_potential_matrix(vt_G, V_out, q)
    assert np.allclose(np.tril(V_out), np.tril(V_ref), rtol=1e-11, atol=1e-12)

    V_split = np.zeros((Mmax, Mmax), dtype=dtype)
    for Mstart, Mstop in [(0, split), (split, Mmax)]:
        basis.set_matrix_distribution(Mstart, Mstop)
        V_loc = np.zeros((Mstop - Mstart, Mmax), dtype=dtype)
        basis.calculate_potential_matrix(vt_G, V_loc, q)
        V_split[Mstart:Mstop] = V_loc
    assert np.allclose(
        np.tril(V_split), np.tril(V_ref), rtol=1e-11, atol=1e-12)

    # 3. calculate_potential_matrices (periodic displacement matrices)
    if dtype is complex:
        basis.set_matrix_distribution(0, Mmax)
        Vt_xMM = basis.calculate_potential_matrices(vt_G)
        kpt_c = np.array(kpts[0])
        phases = np.exp(2j * np.pi * (basis.sdisp_xc @ kpt_c))
        V_rest = np.einsum('x,xmn->mn', phases[1:], Vt_xMM[1:])
        V_reconstructed = Vt_xMM[0] + V_rest + V_rest.T.conj()
        assert np.allclose(V_reconstructed, V_ref, rtol=1e-11, atol=1e-12)

        # Row-distributed calculate_potential_matrices
        Vt_x_split = np.zeros_like(Vt_xMM)
        for Mstart, Mstop in [(0, split), (split, Mmax)]:
            basis.set_matrix_distribution(Mstart, Mstop)
            Vt_x_split[:, Mstart:Mstop] = basis.calculate_potential_matrices(
                vt_G)
        assert np.allclose(Vt_x_split, Vt_xMM, rtol=1e-11, atol=1e-12)


def test_lcao_to_grid_k_accuracy():
    gd, basis, _ = _make_periodic_basis(
        M_target_gt_320=False, dtype=complex, kpts=[(0.1, 0.2, 0.3)],
        grid_n=(14, 14, 14))
    rng = np.random.default_rng(99)
    Mmax = basis.Mmax
    nx = 13
    C_xM = rng.normal(size=(nx, Mmax)) + 1j * rng.normal(size=(nx, Mmax))
    psit_init = (rng.normal(size=(nx,) + tuple(gd.n_c))
                 + 1j * rng.normal(size=(nx,) + tuple(gd.n_c)))

    psit_ref = psit_init.copy()
    for n in range(nx):
        basis.lfc.lcao_to_grid(C_xM[n], psit_ref[n], 0)

    psit_k = psit_init.copy()
    basis.lfc.lcao_to_grid_k(C_xM, psit_k, 0, 10)
    assert np.allclose(psit_k, psit_ref, rtol=1e-12, atol=1e-12)


def test_overlap_spherical_harmonics_deriv_and_bloch_phases():
    rng = np.random.default_rng(31)
    R_c = rng.normal(size=3)
    d = LazySphericalHarmonicsDerivative(R_c)
    for l in range(6):
        got = d.evaluate(l)
        ref = np.array([nablarlYL(l**2 + m, R_c) for m in range(2 * l + 1)])
        assert np.allclose(got, ref, rtol=1e-14, atol=1e-14)

    ibzk_qc = rng.normal(size=(5, 3))
    offset = np.array([1, -1, 0])
    bp = BlochPhases(ibzk_qc, offset)
    src = rng.normal(size=(3, 4, 5))
    dst_opt = (rng.normal(size=(5, 3, 4, 5))
               + 1j * rng.normal(size=(5, 3, 4, 5)))
    dst_ref = dst_opt.copy()
    for phase, d_x in zip(bp.phase_q, dst_ref):
        d_x[:] += phase * src
    bp.apply(src, dst_opt)
    assert np.allclose(dst_opt, dst_ref, rtol=1e-14, atol=1e-14)


def test_lcao_periodic_forces_mpi_consistent():
    atoms = Atoms('C2', positions=[[0, 0, 0], [0.9, 0.9, 0.9]],
                  cell=[[0, 1.8, 1.8], [1.8, 0, 1.8], [1.8, 1.8, 0]],
                  pbc=True)
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', kpts=(2, 2, 2),
                convergence={'maximum iterations': 3}, txt=None)
    atoms.calc = calc
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-8)
