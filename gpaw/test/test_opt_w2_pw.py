import numpy as np
import pytest

import gpaw.core.pwacf as pwacf_mod
from gpaw import fftw
from gpaw.core import PWDesc, UGDesc
from gpaw.fftw import NumpyFFTPlans, create_plans, have_fftw
from gpaw.mpi import serial_comm
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.symmetry import Symmetries, SymmetryAnalysisBug
from gpaw.sphere.gaunt import gaunt, nabla, super_gaunt
from gpaw.sphere.spherical_harmonics import YL, gam
from gpaw.spline import Spline


def test_pw_hamiltonian_lazy_plan():
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8])
    ham = PWHamiltonian(grid, complex)
    assert ham._plan is None
    plan = ham.plan
    assert ham._plan is plan


def test_fftw_lru_cache_and_eviction():
    p1 = create_plans((6, 6, 8), float, flags=fftw.ESTIMATE, blocksize=1)
    p2 = create_plans([6, 6, 8], np.float64, flags=fftw.ESTIMATE, blocksize=1)
    p3 = create_plans(np.array([6, 6, 8]), np.dtype('float64'),
                      flags=fftw.ESTIMATE, blocksize=1)
    assert p1 is p2
    assert p1 is p3

    # Fill LRU past _MAX_PLAN_CACHE while holding a strong reference to p1
    held_data = np.ones((1, 6, 6, 8), dtype=float)
    p1.tmp_R[:] = held_data
    p1.fft()
    ref_Q = p1.tmp_Q.copy()

    extras = []
    for k in range(fftw._MAX_PLAN_CACHE + 5):
        extras.append(
            create_plans((4, 4, 4 + 2 * (k % 20)), float,
                         flags=fftw.ESTIMATE, blocksize=k + 2))
    assert len(fftw._plan_cache) <= fftw._MAX_PLAN_CACHE

    # Evicted p1 must still be alive and functional because caller holds ref
    p1.tmp_R[:] = held_data
    p1.fft()
    assert np.allclose(p1.tmp_Q, ref_Q)
    p1.ifft()
    assert np.allclose(p1.tmp_R, held_data * (6 * 6 * 8))


@pytest.mark.skipif(not have_fftw(), reason='FFTW not compiled')
@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('blocksize', [1, 4])
def test_fused_apply_local_potential(comm, dtype, blocksize):
    kpt = None if dtype is float else [0.15, -0.1, 0.25]
    grid = UGDesc(cell=[4.5, 5.0, 5.5], size=[10, 12, 14],
                  dtype=float, comm=comm)
    pw = PWDesc(ecut=15.0, cell=grid.cell_cv, kpt=kpt,
                dtype=dtype, comm=comm)

    rng = np.random.default_rng(42)
    vt_global = grid.new(comm=serial_comm).empty()
    if comm.rank == 0:
        vt_global.data[:] = rng.normal(size=grid.size_c)
    comm.broadcast(vt_global.data, 0)
    vt_R = grid.empty()
    vt_R.scatter_from(vt_global if comm.rank == 0 else None)

    psit_nG = pw.empty(6)
    psit_global = pw.new(comm=serial_comm).empty(6)
    if comm.rank == 0:
        psit_global.randomize(seed=99)
    psit_nG.scatter_from(psit_global if comm.rank == 0 else None)

    ham_fftw = PWHamiltonian(grid, dtype, blocksize=blocksize)
    out_fftw = pw.empty(6)
    ham_fftw.apply_local_potential(vt_R, psit_nG, out_fftw)

    # In-place test
    in_place = psit_nG.copy()
    ham_fftw.apply_local_potential(vt_R, in_place, in_place)
    assert np.allclose(in_place.data, out_fftw.data, atol=1e-12)

    # Reference via NumpyFFTPlans
    ham_ref = PWHamiltonian(grid, dtype, blocksize=blocksize)
    ham_ref.plan = NumpyFFTPlans(grid.size_c, dtype, blocksize=blocksize)
    out_ref = pw.empty(6)
    ham_ref.apply_local_potential(vt_R, psit_nG, out_ref)

    assert np.allclose(out_fftw.data, out_ref.data, atol=1e-12)


@pytest.mark.skipif(not have_fftw(), reason='FFTW not compiled')
@pytest.mark.parametrize('dtype', [float, complex])
def test_fused_abs_square(comm, dtype, monkeypatch):
    kpt = None if dtype is float else [0.2, 0.1, -0.15]
    grid = UGDesc(cell=[4.5, 5.0, 5.5], size=[10, 12, 14],
                  dtype=float, comm=comm)
    pw = PWDesc(ecut=15.0, cell=grid.cell_cv, kpt=kpt,
                dtype=dtype, comm=comm)

    psit_nG = pw.empty(5)
    psit_global = pw.new(comm=serial_comm).empty(5)
    if comm.rank == 0:
        psit_global.randomize(seed=77)
    psit_nG.scatter_from(psit_global if comm.rank == 0 else None)

    weights = np.array([1.5, 0.0, 0.7, 0.0, 2.1])
    out_fftw = grid.zeros()
    psit_nG.abs_square(weights, out_fftw)

    # Reference forcing NumpyFFTPlans
    monkeypatch.setattr(fftw, 'have_fftw', lambda: False)
    out_ref = grid.zeros()
    psit_nG.abs_square(weights, out_ref)

    assert np.allclose(out_fftw.data, out_ref.data, atol=1e-12)


@pytest.mark.parametrize('dtype', [float, complex])
def test_pwlfc_cache_and_invalidation(comm, dtype, monkeypatch):
    kpt = None if dtype is float else [0.1, -0.2, 0.05]
    pw = PWDesc(ecut=15.0, cell=[5.0, 5.0, 5.0], kpt=kpt,
                dtype=dtype, comm=comm)
    r = np.linspace(0.0, 2.5, 50)
    s_sp = Spline.from_data(0, 2.5, np.exp(-r**2))
    p_sp = Spline.from_data(1, 2.5, np.exp(-1.1 * r**2))
    pos1 = np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.4]])
    pos2 = np.array([[0.2, 0.3, 0.1], [0.5, 0.6, 0.5]])

    acf = pw.atom_centered_functions([[s_sp, p_sp], [s_sp]], pos1)
    acf._lazy_init()
    lfc = acf._lfc
    assert lfc is not None

    a = pw.empty(3)
    a_global = pw.new(comm=serial_comm).empty(3)
    if comm.rank == 0:
        a_global.randomize(seed=31)
    a.scatter_from(a_global if comm.rank == 0 else None)

    # Exercise integrate + add_to + derivative with cache populated
    c_axi = acf.integrate(a)
    assert len(lfc._f_GI_cache) >= 1
    out_cached = pw.zeros(3)
    acf.add_to(out_cached, c_axi)
    deriv_cached = acf.derivative(a)

    # Compare against uncached path (tiny max bytes limit)
    monkeypatch.setattr(pwacf_mod, '_F_GI_CACHE_MAX_BYTES', 1)
    acf_uncached = pw.atom_centered_functions([[s_sp, p_sp], [s_sp]], pos1,
                                              atomdist=acf.atomdist)
    c_ref = acf_uncached.integrate(a)
    assert len(acf_uncached._lfc._f_GI_cache) == 0
    out_ref = pw.zeros(3)
    acf_uncached.add_to(out_ref, c_ref)
    deriv_ref = acf_uncached.derivative(a)

    for atom_idx in list(c_axi.keys()):
        assert np.allclose(c_axi[atom_idx], c_ref[atom_idx], atol=1e-12)
        assert np.allclose(deriv_cached[atom_idx], deriv_ref[atom_idx],
                           atol=1e-12)
    assert np.allclose(out_cached.data, out_ref.data, atol=1e-12)

    # Invalidate on set_positions
    monkeypatch.undo()
    lfc.set_positions(pos2, acf.atomdist)
    assert len(lfc._f_GI_cache) == 0
    c_pos2 = acf.integrate(a)
    assert len(lfc._f_GI_cache) >= 1
    acf_pos2 = pw.atom_centered_functions([[s_sp, p_sp], [s_sp]], pos2,
                                          atomdist=acf.atomdist)
    c_pos2_ref = acf_pos2.integrate(a)
    for atom_idx in list(c_pos2.keys()):
        assert np.allclose(c_pos2[atom_idx], c_pos2_ref[atom_idx], atol=1e-12)


def test_gaunt_and_symmetry_group_check():
    for lmax in range(5):
        Lmax = (lmax + 1)**2
        L2max = (2 * lmax + 1)**2
        G_ref = np.zeros((Lmax, L2max, L2max))
        for L1 in range(Lmax):
            for L2 in range(L2max):
                for L in range(L2max):
                    val = 0.0
                    for c1, n1 in YL[L1]:
                        for c2, n2 in YL[L2]:
                            for c, n in YL[L]:
                                val += c * c1 * c2 * gam(
                                    n1[0] + n2[0] + n[0],
                                    n1[1] + n2[1] + n[1],
                                    n1[2] + n2[2] + n[2])
                    G_ref[L1, L2, L] = val
        assert np.allclose(gaunt(lmax), G_ref, atol=1e-14)
    assert nabla(2).shape == (9, 9, 3)
    assert super_gaunt(1).shape == (4, 4, 9, 25)

    from ase.build import bulk
    si = bulk('Si', 'diamond', a=5.43)
    sym = Symmetries.from_cell(si.cell)
    sym.group_check()

    # Non-symmorphic group (diamond glide / fractional translation)
    sym_ns = sym.analyze_positions(si.get_scaled_positions(), [0, 0],
                                   symmorphic=False)
    sym_ns.group_check()

    with pytest.raises(SymmetryAnalysisBug):
        Symmetries(cell=si.cell, rotations=sym.rotation_scc[:-1])


def test_fftw_guards_and_pw_fallback():
    import gpaw.cgpaw as cgpaw
    from gpaw.core import PWDesc, UGDesc
    from gpaw.fftw import create_plans
    from gpaw.new.pw.hamiltonian import PWHamiltonian

    if not hasattr(cgpaw, 'FFTWExecute'):
        return

    with pytest.raises((TypeError, ValueError)):
        cgpaw.FFTWExecute(0)

    # Batched FFTW apply_local_potential & abs_square with blocksize=None
    # and ny > blocksize
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8])
    pw = PWDesc(ecut=80.0 / 27.211386, cell=grid.cell, dtype=complex)
    rng = np.random.default_rng(7)
    psit = pw.from_data(rng.standard_normal((5, pw.shape[0])) +
                        1j * rng.standard_normal((5, pw.shape[0])))
    vt = grid.zeros()
    vt.data[:] = 0.5
    Q_G = pw.indices(grid.size)

    for bsize in [None, 2]:
        plan = create_plans(grid.size, complex, blocksize=bsize)
        out_fast = np.empty_like(psit.data)
        plan.apply_local_potential(psit.data, out_fast, Q_G, pw.ekin_G,
                                   vt.data, False, batched=True)
        out_ref = np.empty_like(psit.data)
        plan.apply_local_potential(psit.data, out_ref, Q_G, pw.ekin_G,
                                   vt.data, False, batched=False)
        assert np.allclose(out_fast, out_ref, atol=1e-12)

        dens_fast = np.zeros(grid.size, dtype=float)
        dens_ref = np.zeros(grid.size, dtype=float)
        w = np.ones(5, dtype=float)
        plan.abs_square(psit.data, Q_G, w, dens_fast, False, batched=True)
        plan.abs_square(psit.data, Q_G, w, dens_ref, False, batched=False)
        assert np.allclose(dens_fast, dens_ref, atol=1e-12)

    # Non-contiguous output falls back cleanly in PWHamiltonian & abs_square
    ham = PWHamiltonian(grid, pw)
    raw = np.empty((10, pw.shape[0]), dtype=complex)
    out_nc = pw.from_data(raw[::2])
    ham.apply_local_potential(vt, psit, out_nc)
    out_c = pw.empty(5)
    ham.apply_local_potential(vt, psit, out_c)
    assert np.allclose(out_nc.data, out_c.data, atol=1e-12)
