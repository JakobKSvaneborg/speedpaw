"""Wave 11C optimization parity and correctness tests.

Covers:
1. 2D (source x target) hybrid pair FFT batching + early collective ACE hit
   check & device-resident ACE snapshot (CPU and cpupy).
2. Overlapping CPU FD restrict/interpolate interior work with MPI halo
   exchange (Transformers + FP64/FP32 FD preconditioner).
3. Compact CPU FD boundary surface storage in Operator.apply (orthogonal and
   non-orthogonal cells, stencil orders 1..4, real & complex, with/without vt).
4. Device-resident GPU/cpupy PAW XC energy reduction and CPU MPI PAW XC batch
   load balancing (LDA, PBE, SCAN, HSE06).
5. Displaced-atom-only subset FD Move corrections (zero, partial, full,
   periodic-image wrap with complex k-points, cell change).
"""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

import gpaw.gpu.cpupy as cpupy
from gpaw import GPAW
from gpaw.core import UGArray, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.fd_operators import Laplace
from gpaw.mpi import world
from gpaw.new.pw.hybrids import PWHybridHamiltonian
from gpaw.new.pwfd.move_wfs import move_wave_functions
from gpaw.new.xc import create_functional
from gpaw.new.xc.paw_xc_batch import (
    evaluate_paw_xc_load_balanced,
    pack_xc_batches,
    plan_paw_xc_load_balance,
    unpack_xc_batches_device,
)
from gpaw.preconditioner import Preconditioner
from gpaw.transformers import Transformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ug_desc(cell, size, pbc=(True, True, True),
                  dtype=float, kpt=(0.0, 0.0, 0.0), comm=world):
    if dtype is complex:
        kpt = tuple(float(k) if p else 0.0 for k, p in zip(kpt, pbc))
    else:
        kpt = (0.0, 0.0, 0.0)
    return UGDesc(cell=cell, size=size, pbc=pbc, dtype=dtype,
                  kpt=kpt, comm=comm)


def _gather_ug(arr: UGArray) -> np.ndarray:
    gathered = arr.gather()
    if world.rank == 0:
        data = gathered.data.copy()
    else:
        data = np.empty(arr.dims + tuple(arr.desc.size), dtype=arr.desc.dtype)
    world.broadcast(data, 0)
    return data


def _scatter_ug(desc: UGDesc, full_data: np.ndarray,
                dims: tuple[int, ...] = ()) -> UGArray:
    arr = desc.empty(dims)
    arr.scatter_from(full_data if world.rank == 0 else None)
    return arr


# ---------------------------------------------------------------------------
# Target 1: 2D hybrid pair FFT batching + early ACE hit check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('n_atoms', [2, 6])
@pytest.mark.parametrize('complex_kpt', [False, True])
def test_hybrid_2d_batching_parity(n_atoms, complex_kpt):
    """Compare 2D (source x target) hybrid pair batching against 1D path."""
    if world.size > 1:
        pytest.skip('Direct _apply3 unit test runs in serial')

    positions = [[0.5 + 0.8 * i, 2.0, 2.0] for i in range(n_atoms)]
    cell = [max(5.5, 1.2 * n_atoms + 2.0), 4.5, 4.5]
    atoms = Atoms(f'H{n_atoms}', positions=positions, cell=cell, pbc=True)
    kpts = {'size': (2, 1, 1), 'gamma': True} if complex_kpt else (1, 1, 1)

    calc = GPAW(
        mode={'name': 'pw', 'ecut': 200.0},
        xc='HSE06',
        kpts=kpts,
        nbands=max(8, n_atoms + 4),
        convergence={'maximum iterations': 2},
        txt=None,
        parallel={'gpu': False},
    )
    atoms.calc = calc
    atoms.get_potential_energy()

    dft = calc.dft
    ibzwfs = dft.ibzwfs
    ham = dft.scf_loop.hamiltonian
    assert isinstance(ham, PWHybridHamiltonian)
    D_asii = dft.density.D_asii

    wfs = list(ibzwfs)[-1]
    # Slice target bands to N2=3 so N2 <= B//2 guarantees 2D (source x target)
    # tiling (m1_2d >= 2) with N1_act >= 2 occupied bands!
    psit2 = wfs.psit_nX[:3]

    # Reference: force blocksize=1 plan (disables 2D tiling)
    orig_plan = ham._get_batch_plan
    assert orig_plan().blocksize >= 6
    plan1 = ham.grid_local.fft_plans(blocksize=1, xp=np)
    ham._get_batch_plan = lambda: plan1
    ham.evv = 0.0
    ht_ref = psit2.new()
    ht_ref.data[:] = 0.0
    ham.apply_orbital_dependent(
        ibzwfs, D_asii, psit2, 0, ht_ref, calculate_energy=True)
    e_ref = ham.evv

    # Optimized 2D batched path
    ham._get_batch_plan = orig_plan
    ham.evv = 0.0
    ht_opt = psit2.new()
    ht_opt.data[:] = 0.0
    ham.apply_orbital_dependent(
        ibzwfs, D_asii, psit2, 0, ht_opt, calculate_energy=True)
    e_opt = ham.evv

    assert abs(e_opt - e_ref) < 1e-11
    assert np.max(np.abs(ht_opt.data - ht_ref.data)) < 1e-11


def test_hybrid_early_ace_hit_and_cpupy_snapshot(monkeypatch):
    """Verify early ACE collective hit skips pawexxvv and cpupy snapshot."""
    if world.size > 1:
        pytest.skip('Direct ACE unit test runs in serial')

    atoms = Atoms('H2', positions=[[1.0, 2.0, 2.0], [1.75, 2.0, 2.0]],
                  cell=[4.5, 4.5, 4.5], pbc=True)
    calc = GPAW(
        mode={'name': 'pw', 'ecut': 200.0},
        xc='HSE06',
        nbands=4,
        convergence={'maximum iterations': 4},
        txt=None,
        parallel={'gpu': False},
    )
    atoms.calc = calc
    e_hse = atoms.get_potential_energy()
    assert np.isfinite(e_hse)

    ham = calc.dft.scf_loop.hamiltonian
    assert isinstance(ham, PWHybridHamiltonian)
    ibzwfs = calc.dft.ibzwfs
    D_asii = calc.dft.density.D_asii

    # First call builds ACE (calculate_energy=False); second call with
    # identical state must hit early without calling pawexxvv.
    kpt = next(iter(ibzwfs))
    Htpsit1 = kpt.psit_nX.new()
    Htpsit1.data[:] = 0.0
    ham.apply_orbital_dependent(
        ibzwfs, D_asii, kpt.psit_nX, 0, Htpsit1, calculate_energy=False)

    calls = {'n': 0}
    import gpaw.hybrids.paw as hyb_paw_mod
    orig_pawexxvv = hyb_paw_mod.pawexxvv

    def spy_pawexxvv(*args, **kwargs):
        calls['n'] += 1
        return orig_pawexxvv(*args, **kwargs)

    monkeypatch.setattr(hyb_paw_mod, 'pawexxvv', spy_pawexxvv)

    Htpsit2 = kpt.psit_nX.new()
    Htpsit2.data[:] = 0.0
    ham.apply_orbital_dependent(
        ibzwfs, D_asii, kpt.psit_nX, 0, Htpsit2, calculate_energy=False)

    assert calls['n'] == 0, 'Early ACE hit should skip per-atom pawexxvv!'
    assert np.max(np.abs(Htpsit2.data - Htpsit1.data)) < 1e-12

    # Perturbing density must invalidate ACE and trigger rebuild
    D_pert = D_asii.copy()
    D_pert.data[:] *= 1.05
    Htpsit3 = kpt.psit_nX.new()
    Htpsit3.data[:] = 0.0
    ham.apply_orbital_dependent(
        ibzwfs, D_pert, kpt.psit_nX, 0, Htpsit3, calculate_energy=False)
    assert calls['n'] > 0, 'Density perturbation must invalidate ACE!'

    # Verify cpupy device-resident ACE density snapshot comparison helper
    ref_dev = cpupy.asarray(D_asii.data)
    same_dev = cpupy.asarray(D_asii.data.copy())
    diff_dev = cpupy.asarray(D_asii.data * 1.02)
    assert ham._ace_density_matches(same_dev, 1, ref_dev, True, cpupy)
    assert not ham._ace_density_matches(diff_dev, 1, ref_dev, True, cpupy)


# ---------------------------------------------------------------------------
# Target 2: Overlapping CPU FD restrict/interpolate & FD preconditioner
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('pbc', [(True, True, True),
                                 (True, False, True),
                                 (False, False, False)])
@pytest.mark.parametrize('size_c', [(12, 12, 12), (8, 8, 8)])
def test_transformer_overlap_parity_mpi(dtype, pbc, size_c):
    """Compare distributed overlapping k=2 Transformer against serial ref."""
    cell = np.diag([6.0, 5.5, 5.0])
    kpt = (0.17, -0.23, 0.31) if dtype is complex else (0.0, 0.0, 0.0)
    size_f = tuple(2 * n for n in size_c)

    coarse_dist = _make_ug_desc(cell, size_c, pbc=pbc, dtype=dtype,
                                kpt=kpt, comm=world)
    fine_dist = _make_ug_desc(cell, size_f, pbc=pbc, dtype=dtype,
                              kpt=kpt, comm=world)
    ser_comm = world.new_communicator([world.rank])
    coarse_ser = _make_ug_desc(cell, size_c, pbc=pbc, dtype=dtype,
                               kpt=kpt, comm=ser_comm)
    fine_ser = _make_ug_desc(cell, size_f, pbc=pbc, dtype=dtype,
                             kpt=kpt, comm=ser_comm)

    rng = np.random.default_rng(1234 + size_c[0])
    nb = 5
    full_c = rng.standard_normal((nb,) + size_c)
    full_f = rng.standard_normal((nb,) + size_f)
    if dtype is complex:
        full_c = full_c + 1j * rng.standard_normal((nb,) + size_c)
        full_f = full_f + 1j * rng.standard_normal((nb,) + size_f)
    world.broadcast(full_c, 0)
    world.broadcast(full_f, 0)

    # Interpolate (coarse -> fine)
    interp_dist = Transformer(coarse_dist._gd, fine_dist._gd, nn=2,
                              dtype=dtype)
    interp_ser = Transformer(coarse_ser._gd, fine_ser._gd, nn=2, dtype=dtype)

    in_c_dist = _scatter_ug(coarse_dist, full_c, (nb,))
    out_f_dist = fine_dist.empty(nb)
    phases_dist = coarse_dist.phase_factor_cd if dtype is complex else None
    phases_ser = coarse_ser.phase_factor_cd if dtype is complex else None
    interp_dist.apply(in_c_dist.data, out_f_dist.data, phases_dist)

    out_f_ser = fine_ser.empty(nb)
    interp_ser.apply(full_c.copy(), out_f_ser.data, phases_ser)
    assert np.max(np.abs(_gather_ug(out_f_dist) - out_f_ser.data)) < 1e-13

    # Restrict (fine -> coarse)
    restr_dist = Transformer(fine_dist._gd, coarse_dist._gd, nn=2,
                             dtype=dtype)
    restr_ser = Transformer(fine_ser._gd, coarse_ser._gd, nn=2, dtype=dtype)

    in_f_dist = _scatter_ug(fine_dist, full_f, (nb,))
    out_c_dist = coarse_dist.empty(nb)
    restr_dist.apply(in_f_dist.data, out_c_dist.data, phases_dist)

    out_c_ser = coarse_ser.empty(nb)
    restr_ser.apply(full_f.copy(), out_c_ser.data, phases_ser)
    assert np.max(np.abs(_gather_ug(out_c_dist) - out_c_ser.data)) < 1e-13


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('pbc', [(True, True, True), (False, False, False)])
@pytest.mark.parametrize('fp32', [False, True])
def test_fd_preconditioner_overlap_parity_mpi(dtype, pbc, fp32):
    """Compare distributed Preconditioner (FP64/FP32) against serial ref."""
    cell = np.diag([6.4, 6.4, 6.4])
    size = (16, 16, 16)
    kpt = (0.11, 0.21, -0.15) if dtype is complex else (0.0, 0.0, 0.0)

    desc_dist = _make_ug_desc(cell, size, pbc=pbc, dtype=dtype,
                              kpt=kpt, comm=world)
    ser_comm = world.new_communicator([world.rank])
    desc_ser = _make_ug_desc(cell, size, pbc=pbc, dtype=dtype,
                             kpt=kpt, comm=ser_comm)

    rng = np.random.default_rng(777)
    nb = 4
    full = rng.standard_normal((nb,) + size)
    if dtype is complex:
        full = full + 1j * rng.standard_normal((nb,) + size)
    world.broadcast(full, 0)

    phases_dist = desc_dist.phase_factor_cd
    phases_ser = desc_ser.phase_factor_cd
    kin_dist = Laplace(desc_dist._gd, -0.5, 1, dtype)
    kin_ser = Laplace(desc_ser._gd, -0.5, 1, dtype)
    pc_dist = Preconditioner(desc_dist._gd, kin_dist, dtype=dtype,
                             block=nb, fp32=fp32)
    pc_ser = Preconditioner(desc_ser._gd, kin_ser, dtype=dtype,
                            block=nb, fp32=fp32)

    in_dist = _scatter_ug(desc_dist, full, (nb,))
    out_dist = pc_dist(in_dist.data, None, phases=phases_dist)
    out_ser = pc_ser(full.copy(), None, phases=phases_ser)

    arr_out_dist = desc_dist.empty(nb)
    arr_out_dist.data[:] = out_dist
    tol = 1e-5 if fp32 else 1e-12
    max_err = np.max(np.abs(_gather_ug(arr_out_dist) - out_ser))
    assert max_err < tol


# ---------------------------------------------------------------------------
# Target 3: Compact CPU FD boundary surface storage in Operator.apply
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('cell_type', ['ortho', 'hex', 'triclinic'])
@pytest.mark.parametrize('nn', [1, 2, 3, 4])
@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('with_vt', [False, True])
def test_compact_fd_operator_parity_mpi(cell_type, nn, dtype, with_vt):
    """Compare compact CPU FD Operator.apply against serial reference."""
    if cell_type == 'ortho':
        cell = np.diag([6.0, 5.4, 4.8])
    elif cell_type == 'hex':
        cell = np.array([
            [5.4, 0.0, 0.0],
            [-2.7, 5.4 * np.sqrt(3) / 2, 0.0],
            [0.0, 0.0, 5.0],
        ])
    else:
        cell = np.array([
            [5.6, 0.4, 0.2],
            [0.5, 5.2, 0.3],
            [0.2, 0.4, 5.0],
        ])

    size = (16, 16, 16)
    pbc = (True, True, True) if cell_type != 'ortho' else (True, False, True)
    kpt = (0.19, -0.27, 0.13) if dtype is complex else (0.0, 0.0, 0.0)

    desc_dist = _make_ug_desc(cell, size, pbc=pbc, dtype=dtype,
                              kpt=kpt, comm=world)
    ser_comm = world.new_communicator([world.rank])
    desc_ser = _make_ug_desc(cell, size, pbc=pbc, dtype=dtype,
                             kpt=kpt, comm=ser_comm)

    rng = np.random.default_rng(42 + nn)
    nb = 5
    full_in = rng.standard_normal((nb,) + size)
    if dtype is complex:
        full_in = full_in + 1j * rng.standard_normal((nb,) + size)
    full_vt = rng.standard_normal(size)
    world.broadcast(full_in, 0)
    world.broadcast(full_vt, 0)

    op_dist = Laplace(desc_dist._gd, -0.5, n=nn, dtype=dtype)
    op_ser = Laplace(desc_ser._gd, -0.5, n=nn, dtype=dtype)
    phases_dist = desc_dist.phase_factor_cd if dtype is complex else None
    phases_ser = desc_ser.phase_factor_cd if dtype is complex else None

    in_dist = _scatter_ug(desc_dist, full_in, (nb,))
    out_dist = desc_dist.empty(nb)
    out_ser = desc_ser.empty(nb)

    if with_vt:
        vt_desc_dist = _make_ug_desc(cell, size, pbc=pbc, dtype=float,
                                     comm=world)
        vt_dist = _scatter_ug(vt_desc_dist, full_vt)
        op_dist.operator.apply(in_dist.data, out_dist.data, phases_dist,
                               vt_dist.data)
        op_ser.operator.apply(full_in.copy(), out_ser.data, phases_ser,
                              full_vt.copy())
    else:
        op_dist.apply(in_dist.data, out_dist.data, phases_dist)
        op_ser.apply(full_in.copy(), out_ser.data, phases_ser)

    max_err = np.max(np.abs(_gather_ug(out_dist) - out_ser.data))
    assert max_err < 1e-12


def test_compact_fd_operator_thin_slab_and_aliasing_mpi():
    """Verify thin grids (empty interior) and aliased/zero-BC edge cases."""
    cell = np.diag([4.0, 4.0, 4.0])
    size = (8, 8, 8)
    desc_dist = _make_ug_desc(cell, size, pbc=(False, False, False),
                              dtype=float, comm=world)
    ser_comm = world.new_communicator([world.rank])
    desc_ser = _make_ug_desc(cell, size, pbc=(False, False, False),
                             dtype=float, comm=ser_comm)

    rng = np.random.default_rng(99)
    full_in = rng.standard_normal((3,) + size)
    world.broadcast(full_in, 0)

    op_dist = Laplace(desc_dist._gd, -0.5, n=3, dtype=float)
    op_ser = Laplace(desc_ser._gd, -0.5, n=3, dtype=float)

    in_dist = _scatter_ug(desc_dist, full_in, (3,))
    out_dist = desc_dist.empty(3)
    out_ser = desc_ser.empty(3)
    op_dist.apply(in_dist.data, out_dist.data)
    op_ser.apply(full_in.copy(), out_ser.data)

    assert np.max(np.abs(_gather_ug(out_dist) - out_ser.data)) < 1e-13


# ---------------------------------------------------------------------------
# Target 5: GPU/cpupy PAW XC device reduction + CPU MPI PAW XC load balance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('xc_name', ['LDA', 'PBE', 'SCAN'])
@pytest.mark.parametrize('nspins', [1, 2])
def test_paw_xc_device_energy_reduction_cpupy(xc_name, nspins):
    """Compare device-resident PAW XC reduction on cpupy vs CPU atom loop."""
    if world.size > 1:
        pytest.skip('cpupy unit test runs in serial')

    atoms = Atoms('H2O',
                  positions=[[2.0, 2.0, 2.0],
                             [2.75, 2.58, 2.0],
                             [1.25, 2.58, 2.0]],
                  cell=[5.0, 5.0, 5.0], pbc=True)
    if nspins == 2:
        atoms.set_initial_magnetic_moments([0.2, 0.1, -0.1])

    calc = GPAW(
        mode={'name': 'pw', 'ecut': 200.0},
        xc='PBE',
        convergence={'maximum iterations': 2},
        txt=None,
        parallel={'gpu': False},
    )
    atoms.calc = calc
    atoms.get_potential_energy()

    setups = calc.dft.setups
    D_asii = calc.dft.density.D_asii
    fine_grid = calc.dft.pot_calc.fine_grid
    rng = np.random.default_rng(101 + nspins)
    V_layout = AtomArraysLayout(
        [s.Delta_iiL.shape[2] for s in setups],
        atomdist=D_asii.layout.atomdist, dtype=float)
    V_aL = V_layout.empty()
    V_aL.data[:] = rng.standard_normal(V_aL.data.shape) * 0.1

    xc_cpu = create_functional(xc_name, fine_grid, xp=np)
    xc_dev = create_functional(xc_name, fine_grid, xp=cpupy)

    # Reference CPU atom-by-atom / standard path
    e_ref_dict = xc_cpu.calculate_paw_corrections(setups, D_asii, V_aL)
    dH_ref = D_asii.new()
    dH_ref.data[:] = 0.0
    e_kin_ref = 0.0
    e_cou_ref = 0.0
    e_zero_ref = 0.0
    e_xc_ref = 0.0
    for a, D_sii in D_asii.items():
        corr = e_ref_dict[a]
        dH_sii = corr['gradient_sii']
        dH_ref[a][:] = dH_sii
        e_kin_ref += corr['e_kin'] - float(
            np.einsum('sij,sij->', D_sii.real, dH_sii))
        e_cou_ref += corr['e_cou']
        e_zero_ref += corr['e_0']
        e_xc_ref += corr['e_xc']

    # Device-resident cpupy path
    D_dev = D_asii.to_xp(cpupy)
    V_dev = V_aL.to_xp(cpupy)
    dH_dev = D_dev.new()
    dH_dev.data[:] = 0.0
    e_dev_arr = xc_dev.calculate_paw_corrections_device(
        setups, D_dev, V_dev, dH_dev)

    assert e_dev_arr is not None
    assert abs(e_dev_arr[0] - e_kin_ref) < 1e-11
    assert abs(e_dev_arr[1] - e_cou_ref) < 1e-11
    assert abs(e_dev_arr[2] - e_zero_ref) < 1e-11
    assert abs(e_dev_arr[3] - e_xc_ref) < 1e-11
    assert np.max(np.abs(dH_dev.data.get() - dH_ref.data)) < 1e-11

    # Also test unpack_xc_batches_device directly with pack_xc_batches
    batches = pack_xc_batches(D_dev, V_dev, setups, functional=xc_dev)
    assert len(batches) > 0
    results = [batch.evaluate() for batch in batches]
    dH_out = D_dev.new()
    dH_out.data[:] = 0.0
    e_tot = unpack_xc_batches_device(batches, results, dH_out)
    assert abs(e_tot[0] - e_kin_ref) < 1e-11
    assert abs(e_tot[1] - e_cou_ref) < 1e-11
    assert abs(e_tot[2] - e_zero_ref) < 1e-11
    assert abs(e_tot[3] - e_xc_ref) < 1e-11
    assert np.max(np.abs(dH_out.data.get() - dH_ref.data)) < 1e-11


@pytest.mark.parametrize('xc_name', ['PBE', 'SCAN', 'HSE06'])
@pytest.mark.parametrize('nspins', [1, 2])
def test_paw_xc_load_balanced_mpi(xc_name, nspins):
    """Compare CPU MPI PAW XC load balancing with skewed atom ownership."""
    atoms = Atoms(
        'H6O2',
        positions=[
            [1.0, 1.0, 1.0], [1.8, 1.0, 1.0], [2.6, 1.0, 1.0],
            [1.0, 2.5, 1.0], [1.8, 2.5, 1.0], [2.6, 2.5, 1.0],
            [1.4, 1.75, 2.5], [2.2, 1.75, 2.5],
        ],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    if nspins == 2:
        atoms.set_initial_magnetic_moments([0.1, -0.1] * 4)

    calc = GPAW(
        mode={'name': 'pw', 'ecut': 180.0},
        xc='PBE',
        convergence={'maximum iterations': 2},
        txt=None,
        parallel={'gpu': False},
    )
    atoms.calc = calc
    atoms.get_potential_energy()

    setups = calc.dft.setups
    D_full = calc.dft.density.D_asii.gather()

    # Create maximally skewed AtomDistribution: ALL atoms owned by rank 0!
    rank_a = np.zeros(len(atoms), dtype=int)
    skewed_dist = AtomDistribution(rank_a, world)
    layout = AtomArraysLayout(
        [(s.ni, s.ni) for s in setups], atomdist=skewed_dist, dtype=float)
    D_skew = layout.empty(nspins)
    if world.rank == 0:
        D_skew.data[:] = D_full.data

    rng = np.random.default_rng(202 + nspins)
    V_layout = AtomArraysLayout(
        [s.Delta_iiL.shape[2] for s in setups],
        atomdist=skewed_dist, dtype=float)
    V_skew = V_layout.empty()
    if world.rank == 0:
        V_skew.data[:] = rng.standard_normal(V_skew.data.shape) * 0.1

    xc = create_functional(xc_name, calc.dft.pot_calc.fine_grid)

    # Check planner actually offloads work when world.size > 1
    helper_a = plan_paw_xc_load_balance(setups, rank_a, nspins, world.size)
    if world.size > 1:
        assert helper_a is not None
        assert len(set(helper_a.tolist())) > 1
    else:
        assert helper_a is None

    # Reference: rank 0 computes all atoms locally (unbalanced, comm=None)
    ref_out = xc.calculate_paw_corrections(setups, D_skew, V_skew, comm=None)

    # Load-balanced evaluation via Functional.calculate_paw_corrections
    # (called twice to test cached helper batches)
    for _ in range(2):
        lb_out = xc.calculate_paw_corrections(
            setups, D_skew, V_skew, comm=world)
        assert set(lb_out.keys()) == set(ref_out.keys())
        for a in ref_out:
            for key in ('e_xc', 'e_kin', 'e_0', 'e_cou'):
                assert abs(lb_out[a][key] - ref_out[a][key]) < 1e-11
            assert np.max(np.abs(
                lb_out[a]['gradient_sii'] - ref_out[a]['gradient_sii']
            )) < 1e-11

    # Also test evaluate_paw_xc_load_balanced directly
    batches = pack_xc_batches(D_skew, V_skew, setups, functional=xc)
    direct_res = evaluate_paw_xc_load_balanced(
        batches, D_skew, setups, xc, world)
    if world.size > 1:
        assert direct_res is not None
        assert len(direct_res) == len(batches)
    else:
        assert direct_res is None


# ---------------------------------------------------------------------------
# Target 6: Displaced-atom-only subset FD Move corrections
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('move_mode', [
    'zero', 'one_of_four', 'two_of_four', 'all_four', 'pbc_wrap_kpt',
])
def test_fd_move_subset_displaced_atoms_mpi(move_mode):
    """Compare subset displaced-atom FD Move against uncached full Move."""
    pos = [
        [1.5, 2.0, 2.0],
        [2.3, 2.0, 2.0],
        [5.76 if move_mode == 'pbc_wrap_kpt' else 3.5, 2.0, 2.0],
        [4.3, 2.0, 2.0],
    ]
    atoms = Atoms('H4', positions=pos, cell=[6.0, 4.5, 4.5], pbc=True)
    kpts = (2, 1, 1) if move_mode == 'pbc_wrap_kpt' else (1, 1, 1)
    calc = GPAW(
        mode='fd',
        h=0.25,
        xc='PBE',
        kpts=kpts,
        nbands=4,
        convergence={'maximum iterations': 3},
        txt=None,
        parallel={'gpu': False},
    )
    atoms.calc = calc
    atoms.get_potential_energy()

    dft = calc.dft
    ibzwfs = dft.ibzwfs
    old_relpos = atoms.get_scaled_positions().copy()

    new_relpos = old_relpos.copy()
    if move_mode == 'zero':
        pass
    elif move_mode == 'one_of_four':
        new_relpos[1, 0] += 0.03
    elif move_mode == 'two_of_four':
        new_relpos[0, 1] -= 0.02
        new_relpos[3, 2] += 0.025
    elif move_mode == 'all_four':
        new_relpos[:, 0] += np.array([0.01, -0.015, 0.02, -0.01])
    elif move_mode == 'pbc_wrap_kpt':
        # Atom 2 crosses the periodic cell boundary (0.96 -> 0.03):
        # round(new - old) == -1 -> Bloch phase exp(-2pi i k_x) MUST be
        # applied while atoms 0, 1, 3 stay strictly unchanged!
        new_relpos[2, 0] = 0.03

    # Save exact pre-move wavefunction data and projections
    wfs_list = list(ibzwfs)
    saved = [
        (wfs.psit_nX.data.copy(), wfs.P_ani.copy())
        for wfs in wfs_list
    ]

    # Reference: uncached full FD move (phit_cache=None)
    ref_psit = []
    for idx, wfs in enumerate(wfs_list):
        psit_data, P_ani = saved[idx]
        psit_ref = wfs.psit_nX.new()
        psit_ref.data[:] = psit_data
        move_wave_functions(
            old_relpos, new_relpos, P_ani, psit_ref, wfs.setups,
            phit_cache=None,
        )
        ref_psit.append(psit_ref.data.copy())

    # Optimized: cached FD move (uses displaced-atom subset 'fd_sub' when
    # 0 < n_moved <= 3/4 * n_atoms, and early return when n_moved == 0)
    cache = {}
    kpts_kc = [wfs.kpt_c for wfs in wfs_list]
    for idx, wfs in enumerate(wfs_list):
        psit_data, P_ani = saved[idx]
        psit_opt = wfs.psit_nX.new()
        psit_opt.data[:] = psit_data
        move_wave_functions(
            old_relpos, new_relpos, P_ani, psit_opt, wfs.setups,
            phit_cache=cache,
            kpts_kc=kpts_kc,
        )
        max_err = np.max(np.abs(psit_opt.data - ref_psit[idx]))
        assert max_err < 1e-12, f'{move_mode} (idx={idx}): err={max_err}'

    if move_mode in ('one_of_four', 'two_of_four', 'pbc_wrap_kpt'):
        assert any(k[0] == 'fd_sub' for k in cache), (
            f'Expected fd_sub cache entry for {move_mode}, got {list(cache)}'
        )
    elif move_mode == 'zero':
        assert len(cache) == 0
    elif move_mode == 'all_four':
        assert any(k[0] == 'fd' for k in cache)

    # Exercise cell_key invalidation & parity under cell strain when subset
    # cache is populated (e.g., variable-cell relaxation / EOS step).
    if move_mode == 'one_of_four':
        old_keys = set(cache.keys())
        wfs0 = wfs_list[0]
        psit_data, P_ani = saved[0]
        desc0 = wfs0.psit_nX.desc
        strained_desc = UGDesc(
            cell=desc0.cell_cv * 1.03,
            size=desc0.size_c,
            pbc=desc0.pbc_c,
            dtype=desc0.dtype,
            kpt=desc0.kpt_c,
            comm=desc0.comm,
        )
        psit_strain_ref = strained_desc.empty(
            wfs0.psit_nX.dims, comm=wfs0.psit_nX.comm)
        psit_strain_ref.data[:] = psit_data
        move_wave_functions(
            old_relpos, new_relpos, P_ani, psit_strain_ref, wfs0.setups,
            phit_cache=None,
        )

        psit_strain_opt = strained_desc.empty(
            wfs0.psit_nX.dims, comm=wfs0.psit_nX.comm)
        psit_strain_opt.data[:] = psit_data
        move_wave_functions(
            old_relpos, new_relpos, P_ani, psit_strain_opt, wfs0.setups,
            phit_cache=cache,
            kpts_kc=kpts_kc,
        )
        assert np.max(np.abs(
            psit_strain_opt.data - psit_strain_ref.data
        )) < 1e-12
        # Stale cell_key entries must be evicted and replaced by new cell_key
        assert old_keys.isdisjoint(cache.keys())
        assert any(k[0] == 'fd_sub' for k in cache)
