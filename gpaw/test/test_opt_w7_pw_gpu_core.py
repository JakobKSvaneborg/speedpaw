import numpy as np
import pytest
from ase import Atoms

from gpaw import GPAW, PW, debug
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomDistribution
from gpaw.core.matrix import Matrix
from gpaw.core.plane_waves import find_reciprocal_vectors
from gpaw.core.pwacf import PWAtomCenteredFunctions
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake
from gpaw.gpu.diagonalization import suggest_diagonalizer
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm, world
from gpaw.new.c import GPU_ENABLED, GPU_AWARE_MPI
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.poisson import FastPoissonSolver
from gpaw.setup import Setups
from gpaw.spline import Spline
from gpaw.utilities import as_complex_dtype, as_real_dtype


def _make_splines(natoms: int):
    r = np.linspace(0.0, 2.0, 50)
    s0 = Spline.from_data(0, 2.0, np.exp(-r**2))
    s1 = Spline.from_data(1, 2.0, np.exp(-1.5 * r**2))
    s2 = Spline.from_data(2, 2.0, np.exp(-2.0 * r**2))
    return [[s0, s1, s2] for _ in range(natoms)]


@pytest.mark.parametrize('dtype,kpt', [
    (np.float64, [0.0, 0.0, 0.0]),
    (np.complex128, [0.2, -0.3, 0.4]),
    (np.float32, [0.0, 0.0, 0.0]),
    (np.complex64, [0.15, 0.25, -0.35]),
])
@pytest.mark.parametrize('cc', [False, True])
def test_pwlfc_expand_sep_matches_reference(dtype, kpt, cc):
    cell = np.diag([9.0, 9.5, 10.0])
    pw = PWDesc(ecut=12.0, cell=cell, kpt=kpt, dtype=dtype, comm=world)
    natoms = 5
    rng = np.random.default_rng(701)
    spos = rng.random((natoms, 3))
    splines = _make_splines(natoms)
    atomdist = AtomDistribution.from_number_of_atoms(natoms, world)

    acf_sep = PWAtomCenteredFunctions(splines, spos, pw, atomdist=atomdist,
                                      xp=np, save_memory=True)
    acf_sep._lazy_init()
    lfc_sep = acf_sep._lfc
    assert lfc_sep._can_use_separable_phase()

    acf_ref = PWAtomCenteredFunctions(splines, spos, pw, atomdist=atomdist,
                                      xp=np, save_memory=True)
    acf_ref._lazy_init()
    lfc_ref = acf_ref._lfc
    lfc_ref._can_sep_phase = False

    nG = lfc_sep.Y_GL.shape[0]
    f_sep = lfc_sep.expand(0, nG, cc=cc)
    f_ref = lfc_ref.expand(0, nG, cc=cc)
    tol = 5e-6 if np.dtype(as_real_dtype(dtype)) == np.float32 else 1e-12
    np.testing.assert_allclose(f_sep, f_ref, rtol=tol, atol=tol)

    # Also test tiled expand path directly:
    tiles = lfc_sep._get_atom_tiles(max_nI=10)
    is_real = np.issubdtype(dtype, np.floating)
    fdtype = as_real_dtype(dtype) if is_real else as_complex_dtype(dtype)
    nrows = (2 * nG) if is_real else nG
    for tile in tiles:
        f_tile_sep = np.empty((nrows, tile.nI_tile), dtype=fdtype)
        f_tile_ref = np.empty((nrows, tile.nI_tile), dtype=fdtype)
        lfc_sep._expand_tile(tile, 0, nG, cc, f_tile_sep)
        # Compare against slice from reference full expand:
        cols = []
        for a_glob, _, _ in tile.local_indices:
            J1, J2 = lfc_ref._atom_J_ranges[a_glob]
            for J in range(J1, J2):
                I1 = int(lfc_ref._I_J_np[J])
                l = int(lfc_ref._l_s_np[lfc_ref._s_J_np[J]])
                cols.extend(range(I1, I1 + 2 * l + 1))
        f_tile_ref[:] = f_ref[:, cols]
        np.testing.assert_allclose(f_tile_sep, f_tile_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize('dtype,kpt', [
    (np.float64, [0.0, 0.0, 0.0]),
    (np.complex128, [0.2, -0.3, 0.4]),
    (np.float32, [0.0, 0.0, 0.0]),
    (np.complex64, [0.15, 0.25, -0.35]),
])
@pytest.mark.parametrize('add_to', [False, True])
def test_pwlfc_add_and_integrate_sep_1(dtype, kpt, add_to):
    cell = np.diag([9.0, 9.5, 10.0])
    pw = PWDesc(ecut=12.0, cell=cell, kpt=kpt, dtype=dtype, comm=world)
    natoms = 6
    rng = np.random.default_rng(702)
    spos = rng.random((natoms, 3))
    splines = _make_splines(natoms)
    atomdist = AtomDistribution.from_number_of_atoms(natoms, world)

    acf_sep = PWAtomCenteredFunctions(splines, spos, pw, atomdist=atomdist,
                                      xp=np, save_memory=True)
    acf_sep._lazy_init()
    lfc_sep = acf_sep._lfc

    acf_ref = PWAtomCenteredFunctions(splines, spos, pw, atomdist=atomdist,
                                      xp=np, save_memory=True)
    acf_ref._lazy_init()
    lfc_ref = acf_ref._lfc
    lfc_ref._can_sep_phase = False

    tol = 5e-5 if np.dtype(as_real_dtype(dtype)) == np.float32 else 1e-11
    is_real = np.issubdtype(dtype, np.floating)

    # 1. Test add() with AtomArrays and with dict:
    c_axi = acf_sep.empty()
    c_dict = {}
    for a, I1, I2 in lfc_sep.my_indices:
        arr = rng.normal(size=I2 - I1)
        if not is_real:
            arr = arr + 1j * rng.normal(size=I2 - I1)
        arr = arr.astype(dtype)
        c_axi[a][:] = arr
        c_dict[a] = arr.copy()

    a_sep = pw.zeros()
    a_ref = pw.zeros()
    a_sep.data[:] = 0.25 + (0.0j if is_real else 0.1j)
    a_ref.data[:] = a_sep.data.copy()
    lfc_sep.add(a_sep.data, c_axi)
    lfc_ref.add(a_ref.data, c_axi)
    np.testing.assert_allclose(a_sep.data, a_ref.data, rtol=tol, atol=tol)

    a_dict_sep = pw.zeros()
    a_dict_ref = pw.zeros()
    lfc_sep.add(a_dict_sep.data, c_dict)
    lfc_ref.add(a_dict_ref.data, c_dict)
    np.testing.assert_allclose(
        a_dict_sep.data, a_dict_ref.data, rtol=tol, atol=tol)

    # Verify add() does NOT apply 0.5 half-sphere multiplier at G=0
    if is_real:
        c_full = np.zeros(lfc_ref.nI, dtype=dtype)
        for a, I1, I2 in lfc_ref.my_indices:
            c_full[I1:I2] = c_dict[a]
        world.sum(c_full)
        if world.rank == 0 and a_dict_sep.data.size > 0:
            f_0I = lfc_ref.expand(0, 1, cc=False)[0]
            expected_g0 = float(np.dot(f_0I, c_full)) / pw.dv
            np.testing.assert_allclose(
                a_dict_sep.data[0].real, expected_g0, rtol=tol, atol=tol)

    # 2. Test integrate() with AtomArrays and add_to=False/True:
    a_in = pw.zeros()
    nG = a_in.data.shape[0]
    a_in.data[:] = (rng.normal(size=nG) + 1j * rng.normal(size=nG)).astype(
        a_in.data.dtype)
    if is_real and world.rank == 0 and nG > 0:
        a_in.data[0] = a_in.data[0].real

    out_sep = acf_sep.empty()
    out_ref = acf_ref.empty()
    out_sep.data[:] = rng.normal(size=out_sep.data.shape).astype(dtype)
    if not is_real:
        out_sep.data[:] = (
            out_sep.data + 1j * rng.normal(size=out_sep.data.shape)).astype(
                dtype)
    out_ref.data[:] = out_sep.data.copy()

    lfc_sep.integrate(a_in.data, out_sep, add_to=add_to)
    lfc_ref.integrate(a_in.data, out_ref, add_to=add_to)
    np.testing.assert_allclose(
        out_sep.data, out_ref.data, rtol=tol, atol=tol)

    # 3. Also test atom-blocked nx=1 path directly:
    a_blk_sep = pw.zeros()
    a_blk_ref = pw.zeros()
    lfc_sep._add_atom_blocked(a_blk_sep.data, c_axi, nx=1, win_max=1024)
    lfc_ref._add_atom_blocked(a_blk_ref.data, c_axi, nx=1, win_max=1024)
    np.testing.assert_allclose(
        a_blk_sep.data, a_blk_ref.data, rtol=tol, atol=tol)

    out_blk_sep = acf_sep.empty()
    out_blk_ref = acf_ref.empty()
    lfc_sep._integrate_atom_blocked(
        a_in.data, out_blk_sep, False, (), 1, win_max=1024)
    lfc_ref._integrate_atom_blocked(
        a_in.data, out_blk_ref, False, (), 1, win_max=1024)
    np.testing.assert_allclose(
        out_blk_sep.data, out_blk_ref.data, rtol=tol, atol=tol)


@pytest.mark.parametrize('nbands,nm', [
    (8, 2),   # even on MPI-4 (max_offset=2)
    (10, 3),  # ragged tail on MPI-4
    (2, 2),   # zero-count peers on MPI-4
    (13, 2),  # multi-tile with ragged last tile
])
@pytest.mark.parametrize('use_xp', [False, True])
def test_batched_fullshape_iter_by_dims(nbands, nm, use_xp):
    xp = cp if use_xp else np
    comm = (CuPyMPI(world)
            if (use_xp and world.size > 1 and not GPU_AWARE_MPI) else world)
    pw = PWDesc(ecut=10.0, cell=np.diag([8.0, 8.5, 9.0]), comm=comm)
    pw_local = pw.new(comm=None)
    rng = np.random.default_rng(703)

    psit_nG = pw.empty(nbands, xp=xp)
    global_in = (
        rng.normal(size=(nbands, pw.shape[0])) +
        1j * rng.normal(size=(nbands, pw.shape[0])))
    g1, g2 = pw.ng1, pw.ng2
    if psit_nG.mydims[0] > 0:
        psit_nG.data[:] = xp.asarray(global_in[:, g1:g2])
    out_nG = pw.empty(nbands, xp=xp)
    buf_mG = pw_local.empty(nm, xp=xp)

    seen_bands = []
    for y_idx, y_G in psit_nG.fullshape_iter_by_dims(buf_mG, out_nG):
        seen_bands.append(y_idx.copy())
        assert y_G.data.shape == (len(y_idx), pw.shape[0])
        if len(y_idx) > 0:
            np.testing.assert_allclose(
                as_np(y_G.data), global_in[y_idx], rtol=1e-14, atol=1e-14)
            scale = xp.asarray((y_idx + 2.0)[:, None], dtype=np.float64)
            y_G.data *= scale

    expected_bands = np.arange(world.rank, nbands, world.size)
    all_seen = (np.concatenate(seen_bands)
                if seen_bands else np.empty(0, dtype=int))
    np.testing.assert_array_equal(all_seen, expected_bands)

    # Verify inverse roundtrip into out_nG
    expected_out = global_in * (np.arange(nbands)[:, None] + 2.0)
    if out_nG.mydims[0] > 0:
        np.testing.assert_allclose(
            as_np(out_nG.data), expected_out[:, g1:g2], rtol=1e-14, atol=1e-14)
    assert comm is not None


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('use_xp', [False, True])
def test_invcholesky_contract_and_errors(dtype, use_xp):
    xp = cp if use_xp else np
    rng = np.random.default_rng(704)
    M = 6
    A = rng.normal(size=(M, M))
    if np.issubdtype(dtype, np.complexfloating):
        A = A + 1j * rng.normal(size=(M, M))
    spd = (A @ A.T.conj() + 2.0 * np.eye(M)).astype(dtype)

    # Lower-only input with NaN in upper triangle & imag on complex diag:
    lower_only = spd.copy()
    lower_only[np.triu_indices(M, 1)] = np.nan
    if np.issubdtype(dtype, np.complexfloating):
        np.fill_diagonal(lower_only, lower_only.diagonal().real + 0.25j)

    mat = Matrix(M, M, dtype=dtype, dist=(world, 1, 1), xp=xp)
    if world.rank == 0:
        mat.data[:] = xp.asarray(lower_only)
    mat.invcholesky()

    if world.rank == 0:
        L = as_np(mat.data)
        # Upper triangle must be strictly zero:
        np.testing.assert_array_equal(
            L[np.triu_indices(M, 1)], np.zeros(M * (M - 1) // 2, dtype=dtype))
        # L @ S @ L^H == I (with real diag on S):
        spd_clean = np.tril(lower_only) + np.tril(lower_only, -1).T.conj()
        np.fill_diagonal(spd_clean, spd_clean.diagonal().real)
        prod_mat = L @ spd_clean @ L.T.conj()
        np.testing.assert_allclose(
            prod_mat, np.eye(M, dtype=dtype), rtol=1e-12, atol=1e-12)

    # Non-positive-definite detection (including distributed MPI propagation):
    bad = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=dtype)
    mat_bad = Matrix(2, 2, dtype=dtype, dist=(world, 1, 1), xp=xp)
    if world.rank == 0:
        mat_bad.data[:] = xp.asarray(bad)
    with pytest.raises(np.linalg.LinAlgError):
        mat_bad.invcholesky()

    # NaN in lower triangle:
    if use_xp or debug:
        nan_mat = np.eye(3, dtype=dtype)
        nan_mat[2, 1] = np.nan
        mat_nan = Matrix(3, 3, dtype=dtype, dist=(world, 1, 1), xp=xp)
        if world.rank == 0:
            mat_nan.data[:] = xp.asarray(nan_mat)
        with pytest.raises(np.linalg.LinAlgError):
            mat_nan.invcholesky()

    # Check suggest_diagonalizer returns valid singleton diagonalizer:
    diag_small, _ = suggest_diagonalizer(mat)
    assert diag_small is not None


def test_msr1_mix_parity_np_vs_cpupy():
    if world.size > 1:
        return
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6],
                  pbc=True)
    common = dict(
        mode=PW(200),
        mixer={'backend': 'msr1', 'nmaxold': 5, 'beta': 0.25},
        convergence={'density': 1e-7, 'eigenstates': 1e-9},
        txt=None)
    atoms_np = atoms.copy()
    atoms_np.calc = GPAW(**common)
    e_np = atoms_np.get_potential_energy()

    if not GPU_ENABLED and cupy_is_fake:
        atoms_cp = atoms.copy()
        atoms_cp.calc = GPAW(**common, parallel={'gpu': True})
        e_cp = atoms_cp.get_potential_energy()
        np.testing.assert_allclose(e_cp, e_np, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('cell,pbc', [
    (np.diag([6.0, 6.0, 6.0]), (True, True, True)),
    (np.array([[6.0, 0.0, 0.0],
               [3.0, 5.2, 0.0],
               [0.0, 0.0, 7.0]]), (True, True, True)),
    (np.array([[6.0, 0.5, 0.0],
               [0.4, 6.2, 0.3],
               [0.0, 0.2, 6.5]]), (True, True, True)),
    (np.diag([6.0, 7.0, 8.0]), (False, True, False)),
    (np.diag([6.0, 7.0, 8.0]), (False, False, False)),
])
def test_fast_poisson_inv_lambdas_and_solve(cell, pbc):
    N_c = (12, 16, 12)
    gd = GridDescriptor(N_c, cell, pbc_c=pbc, comm=world)
    solver = FastPoissonSolver(nn=2, xp=np)
    solver.set_grid_descriptor(gd)

    # Reference explicit 3D formula check against solver.inv_fft_lambdas:
    if not solver._use_pencil and solver.gd2d is not None:
        from gpaw.fd_operators import Laplace
        laplace = Laplace(gd, -0.25 / np.pi, solver.nn)
        fftfst_axes = solver.fft_axes + solver.fst_axes
        gd2d = solver.gd2d
        r_cx = np.indices(gd2d.n_c)
        r_cx += gd2d.beg_c[:, None, None, None]
        r_cx = r_cx.astype(complex)
        for ax in fftfst_axes:
            r_cx[ax] *= 2j * np.pi / gd.N_c[ax]
            if ax in solver.fst_axes:
                r_cx[ax] /= 2
        np.exp(r_cx, out=r_cx)
        fft_lambdas = np.zeros_like(r_cx[0], dtype=complex)
        for coeff, offset_c in zip(laplace.coef_p, laplace.offset_pc):
            offset_c = np.array(offset_c)
            if not any(offset_c):
                continue
            nz, = np.where(offset_c)
            if set(nz).issubset(fftfst_axes):
                temp = np.ones_like(fft_lambdas)
                for ax in fftfst_axes:
                    temp *= r_cx[ax] ** offset_c[ax]
                fft_lambdas += coeff * (temp - 1.0)
        fft_lambdas = fft_lambdas.real.copy()
        with np.errstate(divide='ignore'):
            inv_ref = np.where(
                np.abs(fft_lambdas) > 1e-10, 1.0 / fft_lambdas, 0.0)
        np.testing.assert_allclose(
            solver.inv_fft_lambdas, inv_ref, rtol=1e-13, atol=1e-13)

    # Solve test: neutral Gaussian dipole/quadrupole density
    from gpaw.utilities.gauss import Gaussian
    gauss = Gaussian(gd)
    rho = gauss.get_gauss(1)
    if all(pbc):
        rho -= gd.integrate(rho) / gd.volume
    phi = gd.zeros()
    solver.solve(phi, rho)
    assert np.isfinite(phi).all()


@pytest.mark.parametrize('dtype,kpt,cell', [
    (float, np.array([0.0, 0.0, 0.0]), np.diag([7.0, 8.0, 9.0])),
    (complex, np.array([0.25, -0.1, 0.33]),
     np.array([[7.0, 1.0, 0.2], [0.5, 8.0, -0.3], [0.1, 0.2, 9.0]])),
])
def test_find_reciprocal_vectors_parity(dtype, kpt, cell):
    ecut = 15.0
    G, e, idx = find_reciprocal_vectors(ecut, cell, kpt=kpt, dtype=dtype)

    # Reference implementation with np.indices:
    Gcut = (2 * ecut)**0.5
    kpt_arr = np.asarray(kpt)
    n = Gcut * (cell**2).sum(axis=1)**0.5 / (2 * np.pi) + abs(kpt_arr)
    size = 2 * n.astype(int) + 4
    real = np.issubdtype(dtype, np.floating)
    if real:
        size[2] = size[2] // 2 + 1
        i_Qc = np.indices(size, np.int16).transpose((1, 2, 3, 0))
        i_Qc[..., :2] += size[:2] // 2
        i_Qc[..., :2] %= size[:2]
        i_Qc[..., :2] -= size[:2] // 2
    else:
        i_Qc = np.indices(size, np.int16).transpose((1, 2, 3, 0))
        half = [s // 2 for s in size]
        i_Qc += half
        i_Qc %= size
        i_Qc -= half
    B_cv = 2.0 * np.pi * np.linalg.inv(cell).T
    G_Qv = (i_Qc + kpt_arr) @ B_cv
    ekin_Q = 0.5 * (G_Qv**2).sum(axis=3)
    mask = ekin_Q <= ecut
    if real:
        mask &= ((i_Qc[..., 2] > 0) |
                 (i_Qc[..., 1] > 0) |
                 ((i_Qc[..., 0] >= 0) & (i_Qc[..., 1] == 0)))
    idx_ref = i_Qc[mask].T
    e_ref = ekin_Q[mask]
    G_ref = G_Qv[mask]

    assert idx.dtype == np.int16
    assert idx.shape == idx_ref.shape
    np.testing.assert_array_equal(idx, idx_ref)
    np.testing.assert_allclose(G, G_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(e, e_ref, rtol=1e-14, atol=1e-14)


def test_scratch_caches_exclusive_and_device_keyed():
    # 1. _sep_scratch_cache exclusive ownership & sequential reuse:
    pw = PWDesc(ecut=10.0, cell=np.diag([8.0, 8.0, 8.0]), comm=world)
    acf = PWAtomCenteredFunctions(_make_splines(3),
                                  np.array([[0.1, 0.2, 0.3],
                                            [0.4, 0.5, 0.6],
                                            [0.7, 0.8, 0.9]]),
                                  pw, xp=np, save_memory=True)
    acf._lazy_init()
    lfc = acf._lfc

    e1, t1 = lfc._get_sep_scratch(32, 3)
    e2, t2 = lfc._get_sep_scratch(32, 3)
    assert not np.shares_memory(e1, e2)
    assert not np.shares_memory(t1, t2)
    key = lfc._sep_scratch_key()
    assert len(key) == 4  # (id(xp), device_ordinal, stream_ptr, cdtype)

    with lfc._acquire_sep_scratch(32, 3) as (ae1, at1):
        with lfc._acquire_sep_scratch(32, 3) as (ae2, at2):
            assert not np.shares_memory(ae1, ae2)
            assert not np.shares_memory(at1, at2)
    with lfc._acquire_sep_scratch(32, 3) as (ae3, _):
        assert ae3.base is ae1.base

    # 2. _P_work_cache exclusive ownership & sequential reuse:
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[6, 6, 6], pbc=True)
    setups = Setups([1, 1], 'paw', {}, 'LDA')
    atomdist = AtomDistribution.from_number_of_atoms(2, world)
    psit_nG = pw.empty(4, xp=np)
    wfs = PWFDWaveFunctions(psit_nG, spin=0, q=0, k=0, setups=setups,
                            relpos_ac=atoms.get_scaled_positions(),
                            atomdist=atomdist, domain_band_comm=world)
    P_ani = wfs.pt_aiX.empty(psit_nG.dims, psit_nG.comm)
    pkey = wfs._p_work_key(P_ani)
    assert len(pkey) == 8

    with wfs._acquire_P_work_ani(P_ani) as aw1:
        with wfs._acquire_P_work_ani(P_ani) as aw2:
            assert aw1.data is not aw2.data
        w_other = wfs._get_P_work_ani(P_ani)
        assert w_other.data is not aw1.data
    with wfs._acquire_P_work_ani(P_ani) as aw3:
        assert aw3.data is aw1.data


def test_pw_hamiltonian_vt_gather_cache_invalidation(mpi):
    grid = UGDesc(cell=[8.0, 8.0, 8.0], size=(12, 12, 12), comm=world)
    pw = PWDesc(ecut=10.0, cell=grid.cell, comm=world)
    ham = PWHamiltonian(grid, dtype=float, xp=np)

    rng = np.random.default_rng(705)
    vt_R = grid.zeros()
    vt_R.data[:] = rng.normal(size=vt_R.data.shape)
    psit_nG = pw.empty(4)
    psit_nG.data[:] = rng.normal(size=psit_nG.data.shape) + 1j * rng.normal(
        size=psit_nG.data.shape)
    out1 = pw.empty(4)
    out2 = pw.empty(4)

    ham.apply_local_potential(vt_R, psit_nG, out1)
    ham.apply_local_potential(vt_R, psit_nG, out2)
    np.testing.assert_allclose(out2.data, out1.data, rtol=1e-13, atol=1e-13)

    # Mutate vt_R in-place and ensure cache is invalidated:
    vt_R.data[:] += 1.5
    out3 = pw.empty(4)
    ham.apply_local_potential(vt_R, psit_nG, out3)
    assert np.max(np.abs(out3.data - out1.data)) > 0.1


def test_w7_vt_gather_cache_regrouped_comms_and_mpi4py_min(mpi):
    """Verify _gather_vt_cached distinguishes regrouped comms + mpi4py min."""
    try:
        from mpi4py import MPI
        from gpaw.mpi4pywrapper import MPI4PYWrapper
        mw = MPI4PYWrapper(MPI.COMM_WORLD)
        buf = np.array([mw.rank + 3, -(mw.rank + 1)], dtype=int)
        mw.min(buf)
        assert buf[0] == 3
        assert buf[1] == -mw.size
    except ImportError:
        pass

    comm1 = world
    comm2 = world.new_communicator(list(reversed(range(world.size))))
    grid1 = UGDesc(cell=[8.0, 8.0, 8.0], size=(8, 8, 8), comm=comm1)
    grid2 = UGDesc(cell=[8.0, 8.0, 8.0], size=(8, 8, 8), comm=comm2)
    ham = PWHamiltonian(grid1, dtype=float, xp=np)

    vt1 = grid1.zeros()
    vt1.data[:] = float(comm1.rank + 1)
    g1 = ham._gather_vt_cached(vt1)
    exp1 = vt1.gather(broadcast=True)
    np.testing.assert_allclose(g1.data, exp1.data)

    vt2 = grid2.zeros()
    vt2.data[:] = float(comm1.rank + 1)
    g2 = ham._gather_vt_cached(vt2)
    if world.size > 1:
        assert g2 is not g1
        exp2 = vt2.gather(broadcast=True)
        np.testing.assert_allclose(g2.data, exp2.data)
    else:
        np.testing.assert_allclose(g2.data, 1.0)


def test_w7_fullshape_iter_by_dims_32bit_uneven_myng():
    """Ensure 32-bit alltoallv step uses maxmyng across ranks, not myng."""
    from types import SimpleNamespace
    from gpaw.core.arrays import XArray

    class _Fake32BitComm:
        backend = 'fake32'
        size = 2
        rank = 0

        def alltoallv(self, *args, **kwargs):
            pass

    arr = object.__new__(XArray)
    arr.xp = np
    arr.data = np.zeros((4, 1), dtype=np.float64)
    arr._data = arr.data
    arr.desc = SimpleNamespace(
        comm=_Fake32BitComm(),
        xp=np,
        shape=(100000,),
        myshape=(1,),
        maxmysize=200000000)
    arr.dims = (4,)
    arr.mydims = (4,)
    arr._batch_a2a_info = lambda n_sub: (
        2, np.zeros(2, dtype=int), np.zeros(2, dtype=int),
        np.zeros(2, dtype=int), np.zeros(2, dtype=int))
    # Single offset: max(2 * 200e6, 100000) * 8 = 3.2e9 > limit_32 -> raises
    buf = SimpleNamespace(mydims=(4,), data=np.zeros((4, 100000)))
    with pytest.raises(ValueError, match='32-bit MPI'):
        list(arr.fullshape_iter_by_dims(buf))


def test_w7_root_invcholesky_error_propagation(mpi):
    """Verify root invcholesky failure raises cleanly on all domain ranks."""
    from gpaw.core.matrix import root_invcholesky
    bad = Matrix(3, 3, dtype=float, dist=(serial_comm, 1, 1))
    bad.data[:] = 0.0
    if world.size == 1:
        with pytest.raises(Exception):
            root_invcholesky(bad, world)
    elif world.rank == 0:
        with pytest.raises(Exception):
            root_invcholesky(bad, world)
    else:
        with pytest.raises(RuntimeError, match='invcholesky failed'):
            root_invcholesky(bad, world)


def test_w7_pwlfc_sep_bounds_validation():
    """Verify separable PW-LFC C++ helpers reject invalid indices cleanly."""
    import gpaw.cgpaw as cgpaw
    f_Gs = np.ones((2, 1), dtype=np.float64)
    p = np.ones((3, 1), dtype=np.complex128)
    bad_i = np.array([0, 99], dtype=np.int32)
    ok_i = np.array([0, 1], dtype=np.int32)
    Y_GL = np.ones((2, 1), dtype=np.float64)
    l_s = np.array([0], dtype=np.int32)
    a_J = np.array([0], dtype=np.int32)
    s_J = np.array([0], dtype=np.int32)
    out = np.empty((2, 1), dtype=np.complex128)
    with pytest.raises(ValueError):
        cgpaw.pwlfc_expand_sep(
            f_Gs, p, p, p, bad_i, ok_i, ok_i, Y_GL, l_s, a_J, s_J, 0, out)
