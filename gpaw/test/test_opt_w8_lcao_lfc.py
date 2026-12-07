import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from gpaw import GPAW
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake
from gpaw.mpi import world
from gpaw.new.ibzwfs import IBZWaveFunctions


def test_lfc_panel_cache_reuse_x_w_verify_and_geom_invalidation():
    """Verify LFC panel cache reuse, exact x_W verification, and geom reset."""
    atoms = bulk('Si', 'diamond', a=5.43)
    atoms.positions[0, 0] += 0.08

    calc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        kpts=(2, 2, 2),
        nbands=6,
        symmetry='off',
        txt=None,
    )
    atoms.calc = calc
    e1 = atoms.get_potential_energy()
    assert np.isfinite(e1)

    dft = calc.dft
    wfs0 = next(iter(dft.ibzwfs))
    basis = wfs0.basis
    vt_G = as_np(dft.potential.vt_sR[0].data).copy()

    V1 = as_np(basis.calculate_potential_matrices(vt_G)).copy()
    V2 = as_np(basis.calculate_potential_matrices(vt_G)).copy()
    np.testing.assert_allclose(V2, V1, rtol=0.0, atol=1e-13)

    Mloc = basis.Mstop - basis.Mstart
    rng = np.random.default_rng(7)
    n_x = len(basis.sdisp_xc)
    rho_xMM = rng.standard_normal((n_x, Mloc, basis.Mmax))
    nt1 = np.zeros(basis.gd.n_c, dtype=float)
    nt2 = np.zeros(basis.gd.n_c, dtype=float)
    basis.construct_density_x(rho_xMM, nt1)
    basis.construct_density_x(rho_xMM, nt2)
    np.testing.assert_allclose(nt2, nt1, rtol=0.0, atol=1e-13)

    # Exact x_W verification: mutating x_W must produce the modified result
    if world.size == 1 and len(basis.x_W) > 1 and n_x > 2:
        x_W_mod = basis.x_W.copy()
        x_W_mod[0] += 1
        Vt_a = np.zeros((n_x, Mloc, basis.Mmax))
        Vt_b = np.zeros((n_x, Mloc, basis.Mmax))
        x_map = getattr(basis, '_x_map', None)
        if x_map is not None:
            basis.lfc.calculate_potential_matrices(
                vt_G, Vt_a, x_W_mod, basis.Mstart, basis.Mstop, x_map)
            basis.lfc.calculate_potential_matrices(
                vt_G, Vt_b, x_W_mod.copy(), basis.Mstart, basis.Mstop, x_map)
        else:
            basis.lfc.calculate_potential_matrices(
                vt_G, Vt_a, x_W_mod, basis.Mstart, basis.Mstop)
            basis.lfc.calculate_potential_matrices(
                vt_G, Vt_b, x_W_mod.copy(), basis.Mstart, basis.Mstop)
        np.testing.assert_allclose(Vt_b, Vt_a, rtol=0.0, atol=1e-13)
        # Subsequent call with original x_W must still match V1
        V3 = as_np(basis.calculate_potential_matrices(vt_G)).copy()
        np.testing.assert_allclose(V3, V1, rtol=0.0, atol=1e-13)

    # Geometry move must invalidate cached panels and dA caches cleanly
    atoms.positions[1, 2] -= 0.12
    e_moved = atoms.get_potential_energy()
    f_moved = atoms.get_forces()

    atoms_fresh = atoms.copy()
    atoms_fresh.calc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        kpts=(2, 2, 2),
        nbands=6,
        symmetry='off',
        txt=None,
    )
    e_fresh = atoms_fresh.get_potential_energy()
    f_fresh = atoms_fresh.get_forces()
    assert abs(e_moved - e_fresh) < 1e-7
    np.testing.assert_allclose(f_moved, f_fresh, rtol=0.0, atol=5e-5)

    # Machine-precision verification of LFC cache invalidation after move
    vt_moved = as_np(calc.dft.potential.vt_sR[0].data).copy()
    basis_moved = next(iter(calc.dft.ibzwfs)).basis
    basis_fresh = next(iter(atoms_fresh.calc.dft.ibzwfs)).basis
    V_moved = as_np(basis_moved.calculate_potential_matrices(vt_moved))
    V_fresh = as_np(basis_fresh.calculate_potential_matrices(vt_moved))
    np.testing.assert_allclose(V_moved, V_fresh, rtol=0.0, atol=1e-12)

    wfs_m = next(iter(calc.dft.ibzwfs))
    rhoT_m = as_np(wfs_m.calculate_density_matrix(transposed=True))
    F_m = basis_moved.calculate_force_contribution(vt_moved, rhoT_m, wfs_m.q)
    F_f = basis_fresh.calculate_force_contribution(vt_moved, rhoT_m, wfs_m.q)
    np.testing.assert_allclose(F_m, F_f, rtol=0.0, atol=1e-12)


def test_force_contribution_x_vs_per_kpt_parity():
    """Verify calculate_force_contribution_x vs per-kpt reference."""
    # Skewed cell with non-gamma k-points testing nM<=320 and dA cache reuse
    cell = [[3.9, 0.35, 0.08], [0.15, 3.8, -0.22], [0.07, 0.18, 4.0]]
    atoms = Atoms(
        'Si2',
        positions=[[0.1, 0.2, 0.3], [1.9, 1.8, 2.0]],
        cell=cell,
        pbc=True,
    )
    calc = GPAW(
        mode='lcao',
        basis='dzp',
        xc='LDA',
        kpts=(3, 2, 2),
        txt=None,
    )
    atoms.calc = calc
    atoms.get_potential_energy()

    dft = calc.dft
    ibzwfs = dft.ibzwfs
    wfs_list = list(ibzwfs)
    basis = wfs_list[0].basis
    vt_G = np.ascontiguousarray(as_np(dft.potential.vt_sR[0].data))

    Mloc = basis.Mstop - basis.Mstart
    Mmax = basis.Mmax
    sdisp_xc = basis.sdisp_xc
    n_x = len(sdisp_xc)
    C_xMM = np.zeros((n_x, Mloc, Mmax), dtype=float)
    S_xMM = np.zeros((n_x, Mloc, Mmax), dtype=float)
    F_ref = np.zeros((len(atoms), 3), dtype=float)

    for wfs in wfs_list:
        rhoT_MM = as_np(wfs.calculate_density_matrix(transposed=True))
        # Repeat per-q call twice on first kpt to test dA cache build + hit
        F_q = basis.calculate_force_contribution(vt_G, rhoT_MM, wfs.q)
        F_ref += F_q
        if wfs.q == 0:
            F_q2 = basis.calculate_force_contribution(vt_G, rhoT_MM, wfs.q)
            np.testing.assert_allclose(F_q2, F_q, rtol=0.0, atol=1e-12)

        if Mloc > 0 and Mmax > 0:
            phases_x = np.exp(2j * np.pi * (sdisp_xc @ wfs.kpt_c))
            C_xMM += phases_x.real[:, None, None] * rhoT_MM.real[None, :, :]
            if np.iscomplexobj(rhoT_MM):
                S_xMM += phases_x.imag[:, None, None] * rhoT_MM.imag[
                    None, :, :]

    F_x = basis.calculate_force_contribution_x(vt_G, C_xMM - S_xMM,
                                               C_xMM + S_xMM)
    np.testing.assert_allclose(F_x, F_ref, rtol=0.0, atol=1e-11)

    # Also test IBZWaveFunctions.forces vs LCAOIBZWaveFunctions.forces parity
    D_asii = dft.density.D_asii
    ham = dft.scf_loop.hamiltonian
    F_fast = as_np(ibzwfs.forces(dft.potential, ham, D_asii))
    F_base = as_np(IBZWaveFunctions.forces(ibzwfs, dft.potential, ham, D_asii))
    np.testing.assert_allclose(F_fast, F_base, rtol=0.0, atol=1e-11)


def test_force_contribution_x_large_nM_parity():
    """Verify calculate_force_contribution_x parity for nM > 320."""
    if world.size > 1:
        pytest.skip('Direct LFC BasisFunctions check is serial')
    from ase.build import make_supercell

    si2 = bulk('Si', 'diamond', a=5.43)
    atoms = make_supercell(si2, [[5, 0, 0], [0, 3, 0], [0, 0, 1]])
    atoms.positions[0, 0] += 0.09
    calc = GPAW(
        mode='lcao',
        basis='dzp',
        h=0.35,
        xc='LDA',
        kpts=(2, 1, 1),
        txt=None,
    )
    calc.initialize(atoms)
    basis = calc.dft.ibzwfs._wfs_u[0].basis
    assert basis.Mmax > 320

    Mmax = basis.Mmax
    rng = np.random.default_rng(123)
    vt_G = rng.standard_normal(basis.gd.n_c)
    rhoT_MM = (rng.standard_normal((Mmax, Mmax)) +
               1j * rng.standard_normal((Mmax, Mmax)))
    rhoT_MM = 0.5 * (rhoT_MM + rhoT_MM.T.conj())

    wfs0 = calc.dft.ibzwfs._wfs_u[0]
    F_ref = basis.calculate_force_contribution(vt_G, rhoT_MM, wfs0.q)

    sdisp_xc = basis.sdisp_xc
    phases_x = np.exp(2j * np.pi * (sdisp_xc @ wfs0.kpt_c))
    C_xMM = phases_x.real[:, None, None] * rhoT_MM.real[None, :, :]
    S_xMM = phases_x.imag[:, None, None] * rhoT_MM.imag[None, :, :]
    F_x = basis.calculate_force_contribution_x(vt_G, C_xMM - S_xMM,
                                               C_xMM + S_xMM)
    np.testing.assert_allclose(F_x, F_ref, rtol=0.0, atol=1e-10)


def test_lcao_spinpol_multikpt_density_and_forces_parity():
    """Verify spinpol multi-kpt density/forces match IBZWaveFunctions base."""
    atoms = Atoms(
        'Fe2',
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.25]],
        cell=[4.5, 4.5, 6.0],
        pbc=True,
    )
    atoms.set_initial_magnetic_moments([2.0, 2.0])
    calc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        kpts=(3, 2, 1),
        occupations={'name': 'fermi-dirac', 'width': 0.1},
        parallel={'kpt': 1 if world.size == 1 else min(2, world.size)},
        txt=None,
    )
    atoms.calc = calc
    atoms.get_potential_energy()
    f_lcao = atoms.get_forces()

    dft = calc.dft
    ibzwfs = dft.ibzwfs
    D_asii = dft.density.D_asii
    ham = dft.scf_loop.hamiltonian
    f_ref = -as_np(IBZWaveFunctions.forces(ibzwfs, dft.potential, ham, D_asii))
    f_ibz = -as_np(ibzwfs.forces(dft.potential, ham, D_asii))
    np.testing.assert_allclose(f_ibz, f_ref, rtol=0.0, atol=1e-11)
    assert f_lcao.shape == (2, 3)

    # Compare density computed via LCAOIBZWaveFunctions vs base class
    nt1 = dft.density.nt_sR.new(zeroed=True)
    D1 = D_asii.new()
    ibzwfs.calculate_density(nt1, D1)

    nt2 = dft.density.nt_sR.new(zeroed=True)
    D2 = D_asii.new()
    IBZWaveFunctions.calculate_density(ibzwfs, nt2, D2)

    np.testing.assert_allclose(as_np(nt1.data), as_np(nt2.data),
                               rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(as_np(D1.data), as_np(D2.data),
                               rtol=0.0, atol=1e-11)


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('M,nv', [(0, 0), (16, 0), (16, 8), (64, 24),
                                  (256, 60)])
def test_eighl_partial_degenerate_and_broadcast(dtype, M, nv):
    """Verify Matrix.eighl partial eigensolve, degenerate spectra, & MPI."""
    xp = cp if (cp is not np and cupy_is_fake and world.size == 1) else np
    rng = np.random.default_rng(42 + M + nv + (1 if dtype is complex else 0))

    if M == 0:
        H = Matrix(0, 0, dtype=dtype, dist=(world, 1, 1), xp=xp)
        L = Matrix(0, 0, dtype=dtype, dist=(world, 1, 1), xp=xp)
        eigs = H.eighl(L, n_vecs=nv)
        assert len(eigs) == 0
        return

    # Construct SPD S and Hermitian H with clustered/degenerate spectrum
    A = rng.standard_normal((M, M))
    if dtype is complex:
        A = A + 1j * rng.standard_normal((M, M))
    S_full = (A @ A.T.conj()) / M + 2.0 * np.eye(M)
    Q, _ = np.linalg.qr(rng.standard_normal((M, M)) +
                        (1j * rng.standard_normal((M, M))
                         if dtype is complex else 0.0))
    evals_target = np.linspace(-2.0, 5.0, M)
    if M >= 16:
        # Exact 6-fold degeneracy + tight 1e-13 cluster straddling/inside nv
        evals_target[:6] = -1.5
        evals_target[6:10] = -0.5 + np.array([0.0, 1e-13, 2e-13, 3e-13])
        evals_target.sort()
    H_tilde = (Q * evals_target) @ Q.T.conj()
    H_tilde = 0.5 * (H_tilde + H_tilde.T.conj())
    L_full = np.linalg.inv(np.linalg.cholesky(S_full))
    # H = L^{-1} H_tilde L^{-H} so L H L^H = H_tilde
    Linv = np.linalg.inv(L_full)
    H_full = Linv @ H_tilde @ Linv.T.conj()
    H_full = 0.5 * (H_full + H_full.T.conj())

    if world.size > 1:
        # Test comm2 broadcast on replicated matrix (broadcast over world)
        H_mat = Matrix(M, M, dtype=dtype, xp=xp)
        L_mat = Matrix(M, M, dtype=dtype, xp=xp)
        if world.rank == 0:
            H_mat.data[:] = xp.asarray(H_full)
            L_mat.data[:] = xp.asarray(L_full)
        eigs = H_mat.eighl(L_mat, comm2=world, n_vecs=nv)
        assert len(eigs) == nv
        if nv > 0:
            eigs_np = as_np(eigs)
            np.testing.assert_allclose(eigs_np, evals_target[:nv],
                                       rtol=0.0, atol=1e-10)
            C = as_np(H_mat.data[:, :nv])
            resid = H_full @ C - S_full @ (C * eigs_np)
            ortho = C.T.conj() @ S_full @ C - np.eye(nv)
            assert np.linalg.norm(resid) < 1e-9
            assert np.linalg.norm(ortho) < 1e-9
    else:
        # Test both contiguous and non-contiguous slices
        raw_H = np.empty((M, 2 * M), dtype=dtype)
        raw_L = np.empty((M, 2 * M), dtype=dtype)
        raw_H[:, ::2] = H_full
        raw_L[:, ::2] = L_full
        H_mat = Matrix(M, M, dtype=dtype, data=xp.asarray(raw_H[:, ::2]),
                       xp=xp)
        L_mat = Matrix(M, M, dtype=dtype, data=xp.asarray(raw_L[:, ::2]),
                       xp=xp)
        eigs = H_mat.eighl(L_mat, n_vecs=nv)
        assert len(eigs) == nv
        if nv > 0:
            eigs_np = as_np(eigs)
            np.testing.assert_allclose(eigs_np, evals_target[:nv],
                                       rtol=0.0, atol=1e-10)
            C = as_np(H_mat.data[:, :nv])
            resid = H_full @ C - S_full @ (C * eigs_np)
            ortho = C.T.conj() @ S_full @ C - np.eye(nv)
            assert np.linalg.norm(resid) < 1e-9
            assert np.linalg.norm(ortho) < 1e-9


def test_mpi_mixed_band_domain_kpt_zero_row_lcao():
    """Verify domain/band/kpt MPI LCAO + forces (including band > M if >1)."""
    atoms = bulk('Si', 'diamond', a=5.43)
    atoms.positions[0, 1] += 0.05
    configs = [{}]
    if world.size == 4:
        configs = [
            {'domain': 2, 'band': 2},
            {'domain': 4},
            {'band': 4},
            {'kpt': 2, 'domain': 2},
        ]
    results = []
    for parallel in configs:
        calc = GPAW(
            mode='lcao',
            basis='dzp',
            xc='LDA',
            kpts=(2, 2, 1),
            nbands=8,  # < M (=26) to exercise partial eigensolve + rect bcast
            parallel=parallel,
            txt=None,
        )
        atoms_c = atoms.copy()
        atoms_c.calc = calc
        e = atoms_c.get_potential_energy()
        f = atoms_c.get_forces()
        results.append((e, f))
    e0, f0 = results[0]
    for e, f in results[1:]:
        assert abs(e - e0) < 1e-10
        np.testing.assert_allclose(f, f0, rtol=0.0, atol=1e-9)


def test_eighl_zero_row_rank_and_spinor_2m():
    """Verify zero-row rank handling and non-collinear 2M spinor layout."""
    if world.size > 1:
        # M=2 row-distributed across world (>2 ranks): ranks 2.. have 0 rows
        M = 2
        H_mat = Matrix(M, M, dtype=complex, dist=(world, world.size, 1))
        L_mat = Matrix(M, M, dtype=complex, dist=(world, world.size, 1))
        H_full = np.array([[2.0, 0.5j], [-0.5j, 3.0]])
        L_full = np.eye(M, dtype=complex)
        r1, r2 = H_mat.dist.my_row_range()
        if r2 > r1:
            H_mat.data[:] = H_full[r1:r2]
            L_mat.data[:] = L_full[r1:r2]
        eigs = H_mat.eighl(L_mat, n_vecs=1)
        assert len(eigs) == 1
        ref_eig = np.linalg.eigvalsh(H_full)[0]
        assert abs(eigs[0] - ref_eig) < 1e-12

    # Non-collinear spinor 2M layout with nbands < 2M
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[4.5, 4.5, 5.0], pbc=True)
    atoms.calc = GPAW(
        mode='lcao',
        basis='dzp',
        xc='LDA',
        kpts=(1, 1, 1),
        symmetry='off',
        magmoms=[[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]],
        nbands=4,  # < 2 * M (= 2 * 10 = 20)
        txt=None,
    )
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    assert f.shape == (2, 3) and np.all(np.isfinite(f))
