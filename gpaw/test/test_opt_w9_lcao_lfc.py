from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.lfc as lfc_mod
from gpaw import GPAW
from gpaw.gpu import as_np, cupy_is_fake
from gpaw.mpi import world
from gpaw.new.ibzwfs import IBZWaveFunctions


def _make_bloch_si_calc(kpts=(2, 2, 1), parallel=None, spinpol=False,
                        symmetry='off'):
    atoms = bulk('Si', 'diamond', a=5.43)
    if spinpol:
        atoms.set_initial_magnetic_moments([0.6, -0.4])
    kwargs = dict(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        h=0.28,
        kpts={'size': kpts, 'gamma': False},
        symmetry=symmetry,
        occupations={'name': 'fermi-dirac', 'width': 0.1},
        convergence={'density': 1e-7, 'eigenstates': 1e-7},
        txt=None,
    )
    if parallel is not None:
        kwargs['parallel'] = parallel
    atoms.calc = GPAW(**kwargs)
    return atoms


def _make_noncollinear_calc(kpts=(2, 2, 1), parallel=None):
    atoms = Atoms(
        'Fe2',
        positions=[(0.0, 0.0, 0.0), (1.43, 1.43, 1.43)],
        cell=(2.86, 2.86, 2.86),
        pbc=True,
    )
    magmoms = [[1.2, 0.7, 1.5], [-0.5, 1.1, 0.9]]
    kwargs = dict(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        h=0.28,
        kpts={'size': kpts, 'gamma': False},
        magmoms=magmoms,
        symmetry='off',
        occupations={'name': 'fermi-dirac', 'width': 0.1},
        convergence={'density': 1e-6, 'eigenstates': 1e-6},
        txt=None,
    )
    if parallel is not None:
        kwargs['parallel'] = parallel
    atoms.calc = GPAW(**kwargs)
    return atoms


def test_lfc_batch_stride_and_multicomp_parity():
    """Verify (batch_offset, batch_stride) and 4D construct_density_x."""
    atoms = _make_bloch_si_calc(kpts=(2, 2, 2))
    atoms.get_potential_energy()
    dft = atoms.calc.dft
    basis = dft.scf_loop.hamiltonian.basis
    vt_G = np.ascontiguousarray(as_np(dft.potential.vt_sR[0].data))
    Mloc = basis.Mstop - basis.Mstart
    Mmax = basis.Mmax
    n_x = len(basis.sdisp_xc)
    x_map = getattr(basis, '_x_map', None)

    # 1. Dense calculate_potential_matrices batch_stride parity
    V_ref = np.zeros((n_x, Mloc, Mmax), dtype=float)
    basis.lfc.calculate_potential_matrices(
        vt_G, V_ref, basis.x_W, basis.Mstart, basis.Mstop, x_map)
    for stride in (2, 3, 4):
        V_sum = np.zeros_like(V_ref)
        for off in range(stride):
            V_part = np.zeros_like(V_ref)
            basis.lfc.calculate_potential_matrices(
                vt_G, V_part, basis.x_W, basis.Mstart, basis.Mstop,
                x_map, off, stride)
            V_sum += V_part
        np.testing.assert_allclose(V_sum, V_ref, rtol=1e-12, atol=1e-12)

    # 2. Sparse calculate_potential_matrices_sparse batch_stride parity
    row_map, col_map, _, _, sub_shapes = basis._get_x_sparse_layout()
    Vt_0_ref = np.zeros((Mloc, Mmax), dtype=float)
    V_sub_ref = [None] + [
        np.zeros(sh, dtype=float) if (sh[0] > 0 and sh[1] > 0) else None
        for sh in sub_shapes[1:]]
    basis.lfc.calculate_potential_matrices_sparse(
        vt_G, Vt_0_ref, V_sub_ref, row_map, col_map,
        basis.x_W, basis.Mstart, basis.Mstop, x_map)

    Vt_0_sum = np.zeros_like(Vt_0_ref)
    V_sub_sum = [None] + [
        np.zeros_like(a) if a is not None else None for a in V_sub_ref[1:]]
    for off in range(3):
        Vt_0_p = np.zeros_like(Vt_0_ref)
        V_sub_p = [None] + [
            np.zeros_like(a) if a is not None else None for a in V_sub_ref[1:]]
        basis.lfc.calculate_potential_matrices_sparse(
            vt_G, Vt_0_p, V_sub_p, row_map, col_map,
            basis.x_W, basis.Mstart, basis.Mstop, x_map, off, 3)
        Vt_0_sum += Vt_0_p
        for x in range(1, n_x):
            if V_sub_p[x] is not None:
                V_sub_sum[x] += V_sub_p[x]
    np.testing.assert_allclose(Vt_0_sum, Vt_0_ref, rtol=1e-12, atol=1e-12)
    for x in range(1, n_x):
        if V_sub_ref[x] is not None:
            np.testing.assert_allclose(
                V_sub_sum[x], V_sub_ref[x], rtol=1e-12, atol=1e-12)

    # 3. 3D & 4D construct_density_x batch_stride + multi-component parity
    rng = np.random.default_rng(12345)
    rho_4x = rng.standard_normal((4, n_x, Mloc, Mmax))
    grid_shape = tuple(basis.gd.n_c)

    nt_ref = np.zeros((4,) + grid_shape, dtype=float)
    for c in range(4):
        basis.construct_density_x(rho_4x[c], nt_ref[c])

    nt_4d = np.zeros((4,) + grid_shape, dtype=float)
    basis.construct_density_x(rho_4x, nt_4d)
    np.testing.assert_allclose(nt_4d, nt_ref, rtol=1e-12, atol=1e-12)

    nt_split = np.zeros((4,) + grid_shape, dtype=float)
    for off in range(3):
        basis.construct_density_x(
            rho_4x, nt_split, batch_offset=off, batch_stride=3)
    np.testing.assert_allclose(nt_split, nt_ref, rtol=1e-12, atol=1e-12)

    # 4. Sparse construct_density_x_sparse batch_stride parity
    r_row, r_col, r_rsl, r_csl, r_shapes = basis._get_x_sparse_layout(
        reverse_x=True)
    rho_0 = rng.standard_normal((Mloc, Mmax))
    rho_subs = [None] + [
        rng.standard_normal(sh) if (sh[0] > 0 and sh[1] > 0) else None
        for sh in r_shapes[1:]]
    nt_sref = np.zeros(grid_shape, dtype=float)
    basis.construct_density_x_sparse(rho_0, rho_subs, r_row, r_col, nt_sref)
    nt_ssplit = np.zeros(grid_shape, dtype=float)
    for off in range(4):
        basis.construct_density_x_sparse(
            rho_0, rho_subs, r_row, r_col, nt_ssplit,
            batch_offset=off, batch_stride=4)
    np.testing.assert_allclose(nt_ssplit, nt_sref, rtol=1e-12, atol=1e-12)

    # 5. Force contribution_x batch_stride parity
    rho_pos = rng.standard_normal((n_x, Mloc, Mmax))
    rho_neg = rng.standard_normal((n_x, Mloc, Mmax))
    F_ref = basis.calculate_force_contribution_x(vt_G, rho_pos, rho_neg)
    F_split = np.zeros_like(F_ref)
    for off in range(3):
        F_split += basis.calculate_force_contribution_x(
            vt_G, rho_pos, rho_neg, batch_offset=off, batch_stride=3)
    np.testing.assert_allclose(F_split, F_ref, rtol=1e-12, atol=1e-12)

    # 6. Invalid batch_offset / batch_stride raises ValueError
    with pytest.raises(ValueError):
        basis.construct_density_x(
            rho_4x[0], np.zeros(grid_shape), batch_offset=2, batch_stride=2)
    with pytest.raises(ValueError):
        basis.construct_density_x(
            rho_4x[0], np.zeros(grid_shape), batch_offset=-1, batch_stride=2)
    with pytest.raises(ValueError):
        basis.construct_density_x(
            rho_4x[0], np.zeros(grid_shape), batch_offset=0, batch_stride=0)


def test_noncollinear_density_and_layout_parity(monkeypatch):
    """Verify non-collinear k-summed density, sparse path, & _layout reuse."""
    atoms = _make_noncollinear_calc(kpts=(2, 2, 1))
    atoms.get_potential_energy()
    dft = atoms.calc.dft
    ibzwfs = dft.ibzwfs

    # Verify _layout reuses P_aMi.layout without calling from_atom_indices
    for wfs in ibzwfs:
        if getattr(wfs.P_aMi, 'layout', None) is not None:
            assert wfs._layout.atomdist is wfs.P_aMi.layout.atomdist

    # Reference via IBZWaveFunctions.calculate_density (lcao_to_grid_k path)
    nt_ref = dft.density.nt_sR.new()
    D_ref = dft.density.D_asii.new()
    IBZWaveFunctions.calculate_density(ibzwfs, nt_ref, D_ref)

    # Dense k-summed non-collinear path (with kpt_comm split if world.size > 1)
    nt_new = dft.density.nt_sR.new()
    D_new = dft.density.D_asii.new()
    ibzwfs.calculate_density(nt_new, D_new)

    np.testing.assert_allclose(
        as_np(nt_new.data), as_np(nt_ref.data), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        as_np(D_new.data), as_np(D_ref.data), rtol=1e-11, atol=1e-11)
    # Non-trivial magnetization in x, y, z components
    for c in range(4):
        assert np.max(np.abs(as_np(nt_new.data[c]))) > 1e-4

    # Forced sparse non-collinear path
    monkeypatch.setattr(lfc_mod, '_MAX_DENSE_VXMM_BYTES', 1)
    nt_sp = dft.density.nt_sR.new()
    D_sp = dft.density.D_asii.new()
    ibzwfs.calculate_density(nt_sp, D_sp)
    np.testing.assert_allclose(
        as_np(nt_sp.data), as_np(nt_ref.data), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        as_np(D_sp.data), as_np(D_ref.data), rtol=1e-11, atol=1e-11)


def test_noncollinear_mpi_domain_and_band_parity():
    """Verify non-collinear density & packed Pauli MPI.sum under MPI."""
    layouts = [None]
    if world.size >= 2:
        layouts.append({'domain': 2})
        layouts.append({'band': 2})
    if world.size >= 4:
        layouts.append({'kpt': 2, 'domain': 2})

    ref_energy = None
    ref_magmom = None
    for par in layouts:
        atoms = _make_noncollinear_calc(kpts=(2, 2, 1), parallel=par)
        e = atoms.get_potential_energy()
        m = atoms.get_magnetic_moment()
        if ref_energy is None:
            ref_energy = e
            ref_magmom = m
        else:
            assert abs(e - ref_energy) < 1e-6
            np.testing.assert_allclose(m, ref_magmom, rtol=1e-5, atol=1e-5)


def test_kpt_comm_batch_split_end_to_end(monkeypatch):
    """Verify G-way kpt_comm batch splitting matches unsplit SCF+forces."""
    if world.size < 2:
        pytest.skip('Requires MPI with at least 2 ranks')

    # Test both unpolarized and spin-polarized (where kpt_comm splits spins)
    for spinpol in (False, True):
        monkeypatch.setattr(lfc_mod, '_MAX_KPT_SPLIT_BYTES', 64 * 1024 * 1024)
        a_split = _make_bloch_si_calc(
            kpts=(2, 2, 2), parallel={'kpt': world.size}, spinpol=spinpol)
        e_split = a_split.get_potential_energy()
        f_split = a_split.get_forces()

        monkeypatch.setattr(lfc_mod, '_MAX_KPT_SPLIT_BYTES', 0)
        a_ref = _make_bloch_si_calc(
            kpts=(2, 2, 2), parallel={'kpt': world.size}, spinpol=spinpol)
        e_ref = a_ref.get_potential_energy()
        f_ref = a_ref.get_forces()

        assert abs(e_split - e_ref) < 1e-8
        np.testing.assert_allclose(f_split, f_ref, rtol=1e-7, atol=1e-7)


def test_single_kpt_complex_uses_construct_density_x():
    """Verify single-kpt-per-rank Bloch uses fast construct_density_x."""
    atoms = _make_bloch_si_calc(kpts=(1, 1, 2))
    atoms.get_potential_energy()
    dft = atoms.calc.dft
    ibzwfs = dft.ibzwfs
    basis = dft.scf_loop.hamiltonian.basis

    # Compare construct_density_x path against direct complex construct_density
    nt_x = dft.density.nt_sR.new()
    D_x = dft.density.D_asii.new()
    ibzwfs.calculate_density(nt_x, D_x)

    nt_c = dft.density.nt_sR.new()
    nt_c.data[:] = 0.0
    for wfs in ibzwfs:
        rho_c = np.ascontiguousarray(
            as_np(wfs.calculate_density_matrix()), dtype=complex)
        buf = np.zeros(nt_c.data.shape[1:], dtype=float)
        basis.construct_density(rho_c, buf, wfs.q)
        nt_c.data[wfs.spin] += ibzwfs.xp.asarray(buf)
    ibzwfs.kpt_comm.sum(nt_c.data)
    ibzwfs.band_comm.sum(nt_c.data)

    np.testing.assert_allclose(
        as_np(nt_x.data), as_np(nt_c.data), rtol=1e-12, atol=1e-12)


def test_uneven_kpt_ranks_no_deadlock():
    """Ensure no MPI deadlock when kpt_comm ranks hold uneven kpt counts."""
    if world.size < 2:
        pytest.skip('Needs >= 2 MPI ranks')
    # 3 IBZ k-points across 2 kpt ranks -> uneven k-point distribution
    atoms = _make_bloch_si_calc(kpts=(3, 1, 1), parallel={'kpt': 2})
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    assert np.all(np.isfinite(f))


def test_gpu_lfc_dispatch_mock(monkeypatch):
    """Verify BasisFunctions GPU LFC lazy builder & device dispatch wiring."""
    atoms = _make_bloch_si_calc(kpts=(2, 1, 1))
    atoms.get_potential_energy()
    basis = atoms.calc.dft.scf_loop.hamiltonian.basis

    if cupy_is_fake:
        # Ensure GPAW_CPUPY=1 safely returns None from _get_gpu_lfc
        assert basis._get_gpu_lfc() is None
        return

    calls: list[str] = []

    class FakeDevArr:
        def __init__(self, arr: np.ndarray):
            self._arr = np.ascontiguousarray(arr)
            self.dtype = self._arr.dtype
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
            self.size = self._arr.size
            self.flags = self._arr.flags

        def __getitem__(self, item):
            return FakeDevArr(self._arr[item])

    class FakeXP:
        @staticmethod
        def asarray(a, dtype=None):
            return FakeDevArr(np.asarray(a, dtype=dtype))

        @staticmethod
        def ascontiguousarray(a, dtype=None):
            arr = a._arr if isinstance(a, FakeDevArr) else np.asarray(a)
            return FakeDevArr(np.ascontiguousarray(arr, dtype=dtype))

        @staticmethod
        def zeros(shape, dtype=float):
            return FakeDevArr(np.zeros(shape, dtype=dtype))

        @staticmethod
        def empty(shape, dtype=float):
            return FakeDevArr(np.empty(shape, dtype=dtype))

    class FakeGpuLFC:
        def calculate_potential_matrices(self, vt_G, out_V, x_i, x_map,
                                         m0, m1):
            assert isinstance(vt_G, FakeDevArr)
            assert isinstance(out_V, FakeDevArr)
            assert x_i.dtype == np.int32
            assert x_map.dtype == np.int32
            calls.append('calc_pot_x')
            out_V._arr[:] = 1.5

        def construct_density_x(self, nt_G, rho_x, x_i, x_map, m0, m1):
            assert isinstance(nt_G, FakeDevArr)
            assert isinstance(rho_x, FakeDevArr)
            assert x_i.dtype == np.int32
            assert x_map.dtype == np.int32
            calls.append('construct_den_x')
            nt_G._arr[:] += 2.25

    old_xp = basis.xp
    try:
        basis.xp = FakeXP
        basis._gpu_lfc = FakeGpuLFC()
        basis._gpu_lfc_built = True
        basis._gpu_x_W = None
        basis._gpu_x_map = None

        vt_dev = FakeDevArr(np.ones(tuple(basis.gd.n_c), dtype=np.float64))
        V_out = basis.calculate_potential_matrices(vt_dev, allow_sparse=False)
        assert isinstance(V_out, FakeDevArr)
        assert np.all(V_out._arr == 1.5)

        n_x = len(basis.sdisp_xc)
        Mloc = basis.Mstop - basis.Mstart
        rho_dev = FakeDevArr(np.zeros((4, n_x, Mloc, basis.Mmax)))
        nt_dev = FakeDevArr(np.zeros((4,) + tuple(basis.gd.n_c)))
        basis.construct_density_x(rho_dev, nt_dev)
        assert np.all(nt_dev._arr == 2.25)
        assert calls == ['calc_pot_x', 'construct_den_x']
    finally:
        basis.xp = old_xp
        basis._gpu_lfc = None
        basis._gpu_lfc_built = False
        basis._gpu_x_W = None
        basis._gpu_x_map = None


def test_lcao_uneven_kpt_and_empty_m_band_ranks():
    """No deadlock on uneven kpt_comm or band_comm ranks with Mloc == 0."""
    from gpaw.new.lcao.eigensolver import make_sure_we_have_lcao_coefs

    # H2 with 'sz(dzp)' has M=2 orbitals, so band_comm=4 gives Mloc=0 on >=2
    nb = min(world.size, 4)
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[5.0, 5.0, 5.0], pbc=True)
    atoms.calc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        h=0.35,
        kpts={'size': (1, 1, 1)},
        parallel={'band': nb, 'domain': max(1, world.size // nb), 'kpt': 1},
        symmetry='off',
        txt=None,
    )
    e = atoms.get_potential_energy()
    assert np.isfinite(e)
    # Also test make_sure_we_have_lcao_coefs with populated C_nM on world
    nk_par = 2 if world.size >= 2 else 1
    dom_par = max(1, world.size // nk_par)
    atoms2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                   cell=[5.0, 5.0, 5.0], pbc=True)
    atoms2.calc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        h=0.35,
        kpts={'size': (3, 1, 1)},
        parallel={'kpt': nk_par, 'domain': dom_par, 'band': 1},
        symmetry='off',
        txt=None,
    )
    atoms2.get_potential_energy()
    make_sure_we_have_lcao_coefs(atoms2.calc.dft)


def test_gpu_lfc_empty_mloc_skips_device_calls(monkeypatch):
    """GPU LFC wrappers must return early without invoking C++ device kernels
    when Mstart == Mstop (0-element local orbital slice).
    """
    atoms = _make_bloch_si_calc(kpts=(2, 1, 1))
    atoms.get_potential_energy()
    basis = atoms.calc.dft.scf_loop.hamiltonian.basis

    class DummyDevArr:
        def __init__(self, arr: np.ndarray):
            self._arr = np.ascontiguousarray(arr)
            self.dtype = self._arr.dtype
            self.shape = self._arr.shape
            self.ndim = self._arr.ndim
            self.size = self._arr.size
            self.flags = self._arr.flags

        def __getitem__(self, item):
            return DummyDevArr(self._arr[item])

        def __setitem__(self, item, val):
            self._arr[item] = val

    class DummyXP:
        @staticmethod
        def asarray(a, dtype=None):
            return DummyDevArr(np.asarray(a, dtype=dtype))

        @staticmethod
        def ascontiguousarray(a, dtype=None):
            arr = a._arr if isinstance(a, DummyDevArr) else np.asarray(a)
            return DummyDevArr(np.ascontiguousarray(arr, dtype=dtype))

        @staticmethod
        def zeros(shape, dtype=float):
            return DummyDevArr(np.zeros(shape, dtype=dtype))

        @staticmethod
        def empty(shape, dtype=float):
            return DummyDevArr(np.empty(shape, dtype=dtype))

        @staticmethod
        def arange(n, dtype=np.int32):
            return DummyDevArr(np.arange(n, dtype=dtype))

    class ForbidGpuLFC:
        def construct_density(self, *args):
            raise AssertionError('construct_density called on empty Mloc')

        def construct_density_x(self, *args):
            raise AssertionError('construct_density_x called on empty Mloc')

        def calculate_potential_matrix(self, *args):
            raise AssertionError('calculate_potential_matrix called on empty')

        def calculate_potential_matrices(self, *args):
            raise AssertionError(
                'calculate_potential_matrices called on empty Mloc')

    old_xp = basis.xp
    old_m = (basis.Mstart, basis.Mstop)
    old_gamma, old_dtype = basis.gamma, basis.dtype
    try:
        monkeypatch.setattr(lfc_mod, 'cupy_is_fake', False)
        basis.xp = DummyXP
        basis._gpu_lfc = ForbidGpuLFC()
        basis._gpu_lfc_built = True
        basis._gpu_x_W = None
        basis._gpu_x_map = None
        basis.set_matrix_distribution(basis.Mmax, basis.Mmax)

        vt_dev = DummyDevArr(np.ones(tuple(basis.gd.n_c), dtype=np.float64))
        nt_dev = DummyDevArr(np.zeros(tuple(basis.gd.n_c), dtype=np.float64))
        n_x = len(basis.sdisp_xc)
        rho_x_empty = DummyDevArr(
            np.zeros((n_x, 0, basis.Mmax), dtype=np.float64))
        basis.construct_density_x(rho_x_empty, nt_dev)
        V_out = basis.calculate_potential_matrices(vt_dev, allow_sparse=False)
        assert V_out.shape == (n_x, 0, basis.Mmax)

        basis.gamma = True
        basis.dtype = float
        rho_empty = DummyDevArr(np.zeros((0, basis.Mmax), dtype=np.float64))
        Vt_empty = DummyDevArr(np.zeros((0, basis.Mmax), dtype=np.float64))
        basis.construct_density(rho_empty, nt_dev, q=-1)
        basis.calculate_potential_matrix(vt_dev, Vt_empty, q=-1)
    finally:
        basis.xp = old_xp
        basis.gamma = old_gamma
        basis.dtype = old_dtype
        basis._gpu_lfc = None
        basis._gpu_lfc_built = False
        basis._gpu_x_W = None
        basis._gpu_x_map = None
        basis.set_matrix_distribution(*old_m)


def test_to_pw_expansion_uneven_domain_batch_parity():
    """Uniform batch size across uneven domain ranks in to_pw_expansion."""
    from gpaw.mpi import serial_comm
    import gpaw.new.lcao.wave_functions as lwf_mod

    atoms = Atoms('C4',
                  positions=[[0.5, 0.5, 0.5],
                             [1.9, 0.5, 0.5],
                             [0.5, 1.9, 0.5],
                             [1.9, 1.9, 0.5]],
                  cell=[4.1, 4.3, 4.0],
                  pbc=True)
    # Odd/prime-ish grid dimensions force uneven mysize_c across domain ranks
    # while checking LCAO->PW conversion parity with serial reference.
    seen_batches: list[int] = []
    orig_fft = None
    from gpaw.core.uniform_grid import UGArray
    orig_fft = UGArray.fft

    def _spy_fft(self, *args, **kwargs):
        seen_batches.append(int(self.dims[0]) if self.dims else 1)
        return orig_fft(self, *args, **kwargs)

    UGArray.fft = _spy_fft
    try:
        atoms.calc = GPAW(
            mode={'name': 'pw', 'ecut': 250.0},
            xc='LDA',
            gpts=(13, 15, 12),
            kpts=(1, 1, 1),
            nbands=36,
            parallel={'domain': world.size},
            convergence={'density': 1e-6, 'eigenstates': 1e-8},
            txt=None)
        e_dom = atoms.get_potential_energy()
    finally:
        UGArray.fft = orig_fft

    assert np.isfinite(e_dom)
    assert len(seen_batches) > 0
    for nb in seen_batches:
        assert world.min_scalar(nb) == world.max_scalar(nb), (
            f'Domain ranks passed mismatched batch sizes to UGArray.fft: {nb}')

    if world.rank == 0:
        a_ref = atoms.copy()
        a_ref.calc = GPAW(
            mode={'name': 'pw', 'ecut': 250.0},
            xc='LDA',
            gpts=(13, 15, 12),
            kpts=(1, 1, 1),
            nbands=36,
            communicator=serial_comm,
            convergence={'density': 1e-6, 'eigenstates': 1e-8},
            txt=None)
        e_ref = a_ref.get_potential_energy()
        assert abs(e_dom - e_ref) < 1e-6
    assert hasattr(lwf_mod, 'LCAOWaveFunctions')
