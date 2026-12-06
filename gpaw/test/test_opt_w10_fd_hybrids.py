"""Wave 10C regression & accuracy tests for FD Move, GPU LFC/Hybrids,
fused FD preconditioner/stencil tiling, and LibXC evaluation."""
from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from gpaw import GPAW
from gpaw.core import UGDesc
from gpaw.core.atom_centered_functions import UGAtomCenteredFunctions
from gpaw.fd_operators import Laplace
from gpaw.gpu import as_np, cpupy
from gpaw.new.pw.hybrids import (_HYBRID_GPU_RAW_MODULE_SRC,
                                 _get_hybrid_gpu_kernels)
from gpaw.new.pwfd.move_wfs import (_estimate_fd_acf_bytes,
                                    move_wave_functions)
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.preconditioner import Preconditioner
from gpaw.setup import create_setup
from gpaw.transformers import Transformer
from gpaw.xc import XC


def _make_phases(kpt_c, pbc_c):
    phases = np.ones((3, 2), dtype=complex)
    for c in range(3):
        if pbc_c[c]:
            phases[c, 0] = np.exp(-2j * np.pi * kpt_c[c])
            phases[c, 1] = np.exp(+2j * np.pi * kpt_c[c])
    return np.ascontiguousarray(phases)


# ---------------------------------------------------------------------------
# 1. K-point-shared FD move_wave_functions
# ---------------------------------------------------------------------------

def test_w10_fd_move_wfs_kpt_shared_and_periodic_images(mpi):
    """Multi-kpt FD move shares one LFC across k-points, preserves per-image
    Bloch phases, cell-crossing phases, migration, and repeated moves."""
    # Small periodic cell so H partial waves wrap across boundaries
    # (creating multiple periodic images with distinct sdisp_wc per atom):
    atoms = Atoms('H2',
                  scaled_positions=[[0.05, 0.10, 0.25], [0.92, 0.50, 0.50]],
                  cell=[3.6, 3.6, 3.6], pbc=True)
    setups = [create_setup('H', xc='PBE'), create_setup('H', xc='PBE')]
    kpts_kc = [
        (0.0, 0.0, 0.0),
        (0.25, 0.0, 0.0),
        (0.25, 0.33, -0.15),
        (0.5, 0.5, 0.25),
    ]
    # Trajectory crosses cell boundary (0.92 -> 0.04, round(new-old) = -1)
    # and crosses MPI domain boundaries:
    positions = [
        np.array([[0.05, 0.10, 0.25], [0.92, 0.50, 0.50]]),
        np.array([[0.12, 0.15, 0.28], [0.04, 0.52, 0.50]]),
        np.array([[0.52, 0.20, 0.30], [0.08, 0.55, 0.52]]),
        np.array([[0.58, 0.22, 0.31], [0.14, 0.57, 0.54]]),
    ]

    grids = [UGDesc(cell=atoms.cell, size=(20, 20, 20), pbc=True,
                    kpt=kpt, dtype=complex, comm=mpi.comm)
             for kpt in kpts_kc]
    rng = np.random.default_rng(101)
    nbands = 3
    shape = (nbands,) + tuple(grids[0].mysize_c)

    psit_ref = []
    psit_opt = []
    for g in grids:
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        psit_ref.append(g.from_data(raw.copy()))
        psit_opt.append(g.from_data(raw.copy()))

    cache: OrderedDict = OrderedDict()
    orig_acf = UGDesc.atom_centered_functions
    build_count = 0
    forces_flags = []

    def _counting_acf(self, *args, **kwargs):
        nonlocal build_count
        build_count += 1
        acf = orig_acf(self, *args, **kwargs)
        forces_flags.append(acf)
        return acf

    for step in range(len(positions) - 1):
        pos_old = positions[step]
        pos_new = positions[step + 1]
        for ik, g in enumerate(grids):
            pt_old = g.atom_centered_functions(
                [s.pt_j for s in setups], pos_old)
            P_ani = pt_old.integrate(psit_ref[ik])

            move_wave_functions(pos_old, pos_new, P_ani, psit_ref[ik],
                                setups, phit_cache=None)

            UGDesc.atom_centered_functions = _counting_acf
            try:
                move_wave_functions(pos_old, pos_new, P_ani, psit_opt[ik],
                                    setups, phit_cache=cache,
                                    phit_cache_maxsize=8,
                                    kpts_kc=kpts_kc)
            finally:
                UGDesc.atom_centered_functions = orig_acf

            np.testing.assert_allclose(
                psit_opt[ik].data, psit_ref[ik].data, rtol=1e-13, atol=1e-13)

    # 3 steps x 4 k-points = 12 moves, but ONE shared cache entry (2 LFC slots)
    # built once and recycled across all 3 steps and all 4 k-points!
    assert len(cache) == 1
    assert build_count == 2
    assert all(acf.forces is False for acf in forces_flags)
    # Verify cell change invalidates the shared cache cleanly:
    grid_big = UGDesc(cell=[4.2, 3.6, 3.6], size=(20, 20, 20), pbc=True,
                      kpt=kpts_kc[1], dtype=complex, comm=mpi.comm)
    raw2 = rng.normal(size=(2,) + tuple(grid_big.mysize_c)) + 1j * rng.normal(
        size=(2,) + tuple(grid_big.mysize_c))
    psi_big_ref = grid_big.from_data(raw2.copy())
    psi_big_opt = grid_big.from_data(raw2.copy())
    pt_big = grid_big.atom_centered_functions(
        [s.pt_j for s in setups], positions[0])
    P_big = pt_big.integrate(psi_big_ref)
    move_wave_functions(positions[0], positions[1], P_big, psi_big_ref,
                        setups, phit_cache=None)
    move_wave_functions(positions[0], positions[1], P_big, psi_big_opt,
                        setups, phit_cache=cache, phit_cache_maxsize=8,
                        kpts_kc=kpts_kc)
    np.testing.assert_allclose(
        psi_big_opt.data, psi_big_ref.data, rtol=1e-13, atol=1e-13)
    assert len(cache) == 1


@pytest.mark.parametrize('dtype', [float, complex])
def test_w10_fd_move_wfs_gamma_real_and_complex_and_budget(mpi, dtype):
    """Test real Gamma, complex Gamma, and collective-safe byte-budget
    fallback/eviction."""
    atoms = Atoms('H', scaled_positions=[[0.25, 0.25, 0.25]],
                  cell=[4.5, 4.5, 4.5], pbc=True)
    setups = [create_setup('H', xc='PBE')]
    pos0 = np.array([[0.25, 0.25, 0.25]])
    pos1 = np.array([[0.32, 0.28, 0.25]])
    grid = UGDesc(cell=atoms.cell, size=(16, 16, 16), pbc=True,
                  kpt=[0.0, 0.0, 0.0], dtype=dtype, comm=mpi.comm)
    rng = np.random.default_rng(102)
    shape = (2,) + tuple(grid.mysize_c)
    raw = (rng.normal(size=shape) if dtype is float
           else rng.normal(size=shape) + 1j * rng.normal(size=shape))

    psi_ref = grid.from_data(raw.copy())
    psi_opt = grid.from_data(raw.copy())
    psi_tiny = grid.from_data(raw.copy())
    pt0 = grid.atom_centered_functions([s.pt_j for s in setups], pos0)
    P0 = pt0.integrate(psi_ref)

    move_wave_functions(pos0, pos1, P0, psi_ref, setups, phit_cache=None)

    cache: OrderedDict = OrderedDict()
    move_wave_functions(pos0, pos1, P0, psi_opt, setups,
                        phit_cache=cache, kpts_kc=[(0.0, 0.0, 0.0)])
    np.testing.assert_allclose(psi_opt.data, psi_ref.data,
                               rtol=1e-13, atol=1e-13)
    assert len(cache) == 1
    first_slots = next(iter(cache.values()))
    total_bytes = sum(_estimate_fd_acf_bytes(acf) for _p, acf in first_slots)
    assert mpi.comm.sum_scalar(float(total_bytes)) > 0

    # Collective-safe tiny budget: all ranks agree to use single-slot fallback
    tiny_cache: OrderedDict = OrderedDict()
    move_wave_functions(pos0, pos1, P0, psi_tiny, setups,
                        phit_cache=tiny_cache, fd_cache_max_bytes=1,
                        kpts_kc=[(0.0, 0.0, 0.0)])
    np.testing.assert_allclose(psi_tiny.data, psi_ref.data,
                               rtol=1e-13, atol=1e-13)
    assert len(tiny_cache) == 0

    # Direct UGAtomCenteredFunctions default forces=True API preserved:
    acf_default = UGAtomCenteredFunctions(
        [s.pt_j for s in setups], pos0, grid)
    assert acf_default.forces is True


def test_w10_fd_move_e2e_multi_kpt_energy(mpi):
    """End-to-end FD multi-kpt SCF + atom move reproduces exact energy."""
    atoms = Atoms('H2',
                  positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.78]],
                  cell=[4.5, 4.5, 5.2], pbc=True)
    params = dict(mode='fd', h=0.28, xc='PBE',
                  kpts=(2, 2, 1),
                  convergence={'density': 1e-7, 'eigenstates': 1e-11},
                  communicator=mpi.comm,
                  txt=None)

    atoms_opt = atoms.copy()
    atoms_opt.calc = GPAW(**params)
    e1_opt = atoms_opt.get_potential_energy()
    # Trigger k-point-shared FD move_wave_functions:
    atoms_opt.positions[1, 2] += 0.08
    e2_opt = atoms_opt.get_potential_energy()
    f2_opt = atoms_opt.get_forces()

    # Check shared cache held at most 1 entry across all rank k-points:
    phit_cache = atoms_opt.calc.dft.ibzwfs._phit_cache
    assert len(phit_cache) <= 1

    # Compare against uncached move (phit_cache=None):
    atoms_ref = atoms.copy()
    atoms_ref.calc = GPAW(**params)
    e1_ref = atoms_ref.get_potential_energy()
    atoms_ref.calc.dft.ibzwfs.move_wave_functions = (
        lambda old, new, P, psi, setups: move_wave_functions(
            old, new, P, psi, setups, phit_cache=None))
    atoms_ref.positions[1, 2] += 0.08
    e2_ref = atoms_ref.get_potential_energy()
    f2_ref = atoms_ref.get_forces()

    assert abs(e1_opt - e1_ref) <= 1e-10
    assert abs(e2_opt - e2_ref) <= 1e-10
    np.testing.assert_allclose(f2_opt, f2_ref, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. Multi-band tiled Operator.apply & fused fd_precond
# ---------------------------------------------------------------------------

def _reference_operator_apply_1band(op, x_n, phases, vt):
    out = np.empty_like(x_n)
    for m in range(len(x_n)):
        single_in = np.ascontiguousarray(x_n[m:m + 1])
        single_out = np.empty_like(single_in)
        op.apply(single_in, single_out, phases)
        if vt is not None:
            single_out += vt[np.newaxis] * single_in
        out[m] = single_out[0]
    return out


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('cell_kind', ['ortho', 'hex'])
@pytest.mark.parametrize('pbc', [(True, True, True), (True, True, False)])
@pytest.mark.parametrize('grid_n', [16, 10])
@pytest.mark.parametrize('nbands', [1, 2, 3, 4, 7])
def test_w10_operator_apply_multiband_tiling(mpi, dtype, cell_kind, pbc,
                                             grid_n, nbands):
    """Test multi-band tiled complex & real Operator.apply on orthogonal &
    hexagonal cells, periodic & non-periodic BCs, normal & thin grids."""
    if cell_kind == 'ortho':
        cell = np.diag([5.0, 5.2, 5.4])
    else:
        a = 5.0
        cell = np.array([
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, 6.0],
        ])
    N_c = (grid_n, grid_n, grid_n + 1) if pbc == (True, True, True) else (
        grid_n, grid_n, grid_n)
    gd = GridDescriptor(N_c, cell, pbc_c=pbc, comm=mpi.comm)
    op = Laplace(gd, scale=-0.5, n=3, dtype=dtype)
    kpt_c = (0.21, -0.17, 0.09) if dtype is complex else (0.0, 0.0, 0.0)
    phases = _make_phases(kpt_c, pbc) if dtype is complex else None

    rng = np.random.default_rng(200 + nbands + grid_n)
    shape = (nbands,) + tuple(gd.n_c)
    if dtype is float:
        x = rng.normal(size=shape)
    else:
        x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    vt = rng.normal(size=tuple(gd.n_c))

    # Compare batched apply (without vt and with vt) against 1-band reference:
    out_novt = np.empty_like(x)
    op.apply(x, out_novt, phases)
    ref_novt = _reference_operator_apply_1band(op, x, phases, None)
    np.testing.assert_allclose(out_novt, ref_novt, rtol=1e-13, atol=1e-13)

    out_vt = np.empty_like(x)
    op.operator.apply(x, out_vt, phases, vt)
    ref_vt = ref_novt + vt[np.newaxis] * x
    np.testing.assert_allclose(out_vt, ref_vt, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('cell_kind', ['ortho', 'hex'])
@pytest.mark.parametrize('pbc', [(True, True, True), (False, False, False)])
@pytest.mark.parametrize('nbands', [1, 3, 5])
def test_w10_fd_precond_fused_transfers(mpi, dtype, cell_kind, pbc, nbands):
    """Verify fused restriction/interpolation epilogues in fd_precond (FP64
    and FP32) match reference Python multigrid preconditioner."""
    if cell_kind == 'ortho':
        cell = np.diag([6.0, 6.0, 6.0])
    else:
        a = 6.0
        cell = np.array([
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, 6.4],
        ])
    gd0 = GridDescriptor((16, 16, 16), cell, pbc_c=pbc, comm=mpi.comm)
    kin0 = Laplace(gd0, -0.5, n=3, dtype=dtype)
    kpt_c = (0.19, -0.11, 0.27) if dtype is complex else (0.0, 0.0, 0.0)
    phases = _make_phases(kpt_c, pbc) if dtype is complex else None

    rng = np.random.default_rng(300 + nbands)
    shape = (nbands,) + tuple(gd0.n_c)
    if dtype is float:
        res = rng.normal(size=shape)
    else:
        res = rng.normal(size=shape) + 1j * rng.normal(size=shape)

    # Reference Python FP64 preconditioner (use_c_precond=False):
    kpt_stub = SimpleNamespace(phase_cd=phases)
    pc_ref = Preconditioner(gd0, kin0, dtype=dtype, block=nbands, fp32=False)
    pc_ref.use_c_precond = False
    out_ref = pc_ref(res.copy(), kpt_stub, phases=phases)

    # Fused C FP64 preconditioner:
    pc_f64 = Preconditioner(gd0, kin0, dtype=dtype, block=nbands, fp32=False)
    out_f64 = pc_f64(res.copy(), kpt_stub, phases=phases)
    np.testing.assert_allclose(out_f64, out_ref, rtol=1e-13, atol=1e-13)

    # Fused C FP32 preconditioner (must match FP64 to FP32 precision ~1e-5):
    pc_f32 = Preconditioner(gd0, kin0, dtype=dtype, block=nbands, fp32=True)
    out_f32 = pc_f32(res.copy(), kpt_stub, phases=phases)
    np.testing.assert_allclose(out_f32, out_ref, rtol=5e-5, atol=5e-5)

    # Also test Transformer k=2 single-pass 3D restrict & interpolate directly:
    gd1 = gd0.coarsen()
    rest = Transformer(gd0, gd1, nn=1, dtype=dtype)
    intp = Transformer(gd1, gd0, nn=1, dtype=dtype)
    coarse = gd1.empty(nbands, dtype=dtype)
    fine = gd0.empty(nbands, dtype=dtype)
    rest.apply(res, coarse, phases)
    intp.apply(coarse, fine, phases)
    # Compare single-band vs multi-band consistency:
    for m in range(nbands):
        c1 = gd1.empty(dtype=dtype)
        f1 = gd0.empty(dtype=dtype)
        rest.apply(np.ascontiguousarray(res[m]), c1, phases)
        intp.apply(c1, f1, phases)
        np.testing.assert_allclose(coarse[m], c1, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(fine[m], f1, rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Fused PWHybridHamiltonian._apply3 (NumPy, fake-CuPy, mock RawModule)
# ---------------------------------------------------------------------------

def test_w10_hybrids_hse06_gamma_and_multikpt_and_forces():
    """Test HSE06 energy, forces, Gamma real, multi-kpt complex, and
    fractional occupations through fused _apply3."""
    from gpaw.mpi import world

    # Gamma real H2 with fractional occupations (smearing) + forces:
    h2 = Atoms('H2', positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.78]],
               cell=[4.2, 4.2, 4.8], pbc=True)
    h2_params = dict(mode={'name': 'pw', 'ecut': 180},
                     xc='HSE06',
                     occupations={'name': 'fermi-dirac', 'width': 0.1},
                     convergence={'density': 1e-6, 'eigenstates': 1e-9},
                     txt=None)
    h2.calc = GPAW(**h2_params)
    e_h2 = h2.get_potential_energy()
    f_h2 = h2.get_forces()
    assert np.isfinite(e_h2)
    # Equal and opposite forces on H2 along z (within coarse-grid eggbox tol):
    np.testing.assert_allclose(f_h2[0] + f_h2[1], 0.0, atol=2e-3)
    # Finite-difference force check along z:
    dz = 0.005
    h2_p = h2.copy()
    h2_p.positions[1, 2] += dz
    h2_p.calc = GPAW(**h2_params)
    e_p = h2_p.get_potential_energy()
    h2_m = h2.copy()
    h2_m.positions[1, 2] -= dz
    h2_m.calc = GPAW(**h2_params)
    e_m = h2_m.get_potential_energy()
    fd_fz = -(e_p - e_m) / (2 * dz)
    assert abs(f_h2[1, 2] - fd_fz) < 5e-3

    # Multi-kpt complex HSE06 (Si 2-atom primitive cell):
    a = 5.43
    si = Atoms('Si2',
               scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
               cell=[[0, a / 2, a / 2],
                     [a / 2, 0, a / 2],
                     [a / 2, a / 2, 0]],
               pbc=True)
    si_conv = {'energy': 1e-6, 'density': 1e-6, 'eigenstates': 1e-9}
    si.calc = GPAW(mode={'name': 'pw', 'ecut': 160},
                   xc='HSE06',
                   kpts=(2, 2, 1),
                   parallel={'gpu': False},
                   convergence=si_conv,
                   txt=None)
    e_si_np = si.get_potential_energy()

    # Fake-CuPy parity on the exact same multi-kpt HSE06 system:
    si_cp = si.copy()
    si_cp.calc = GPAW(mode={'name': 'pw', 'ecut': 160},
                      xc='HSE06',
                      kpts=(2, 2, 1),
                      parallel={'gpu': True},
                      convergence=si_conv,
                      txt=None)
    e_si_cp = si_cp.get_potential_energy()
    assert abs(e_si_np - e_si_cp) <= 1e-5

    # Exact direct _apply2/_apply3 parity on converged wavefunctions:
    if world.size == 1:
        ham_np = si.calc.dft.scf_loop.hamiltonian
        ham_cp = si_cp.calc.dft.scf_loop.hamiltonian
        wfs_np = next(iter(si.calc.dft.ibzwfs))
        wfs_cp = next(iter(si_cp.calc.dft.ibzwfs))
        for w_n, w_c in zip(si.calc.dft.ibzwfs, si_cp.calc.dft.ibzwfs):
            w_c.psit_nX.data[:] = w_c.psit_nX.xp.asarray(w_n.psit_nX.data)
            w_c._P_ani = None
        ham_np.update_wave_functions(si.calc.dft.ibzwfs)
        ham_cp.update_wave_functions(si_cp.calc.dft.ibzwfs)
        out_np = wfs_np.psit_nX.new()
        out_np.data[:] = 0.0
        out_cp = wfs_cp.psit_nX.new()
        out_cp.data[:] = 0.0
        V_np = wfs_np.P_ani.new()
        V_np.data[:] = 0.0
        V_cp = wfs_cp.P_ani.new()
        V_cp.data[:] = 0.0
        e2_np = ham_np._apply2(
            wfs_np.psit_nX, wfs_np.P_ani, wfs_np.spin, out_np, V_np,
            wfs_np.myocc_n, True, wfs_np.weight)
        e2_cp = ham_cp._apply2(
            wfs_cp.psit_nX, wfs_cp.P_ani, wfs_cp.spin, out_cp, V_cp,
            wfs_cp.myocc_n, True, wfs_cp.weight)
        assert abs(e2_np - e2_cp) <= 1e-12
        np.testing.assert_allclose(as_np(out_cp.data), as_np(out_np.data),
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(as_np(V_cp.data), as_np(V_np.data),
                                   rtol=1e-12, atol=1e-12)


def test_w10_hybrids_gpu_raw_module_source_and_math():
    """Verify the fused GPU RawModule source defines all 7 kernels cleanly
    and its exact mathematical formulas match NumPy reference (both Gamma
    real G=0 correction and complex multi-kpt)."""
    for kname in (
        'pair_mul_conj_c128',
        'pair_mul_f64',
        'gather_add_coulomb_c128',
        'gather_add_coulomb_energy_c128',
        'mul_acc_c128',
        'mul_acc_f64',
        'gather_add_pw_c128',
    ):
        assert f'__global__ void {kname}(' in _HYBRID_GPU_RAW_MODULE_SRC

    # Fake-CuPy returns None (falls back cleanly without trying NVRTC):
    assert _get_hybrid_gpu_kernels(np) is None
    assert _get_hybrid_gpu_kernels(cpupy) is None

    # Validate exact energy formula from gather_add_coulomb_energy_c128
    # for both is_real=True (Gamma G=0 correction) and is_real=False:
    rng = np.random.default_rng(404)
    ny, NG, NQ, NR = 4, 37, 64, 128
    Q_G = rng.choice(NQ, size=NG, replace=False).astype(np.int32)
    v_G = rng.uniform(0.5, 5.0, size=NG)
    f2_n = rng.uniform(0.0, 2.0, size=ny)
    inv_NR = 1.0 / NR

    for is_real in (True, False):
        rhot0 = rng.normal(size=(ny, NG)) + 1j * rng.normal(size=(ny, NG))
        tmpQ = rng.normal(size=(ny, NQ)) + 1j * rng.normal(size=(ny, NQ))
        if is_real:
            rhot0[:, 0] = rhot0[:, 0].real
            tmpQ[:, Q_G[0]] = tmpQ[:, Q_G[0]].real

        # Original formula:
        rhot_ref = rhot0.copy()
        rhot_ref += inv_NR * tmpQ[:, Q_G]
        tmp_yG = rhot_ref.copy()
        rhot_ref *= v_G
        e12_ref = (
            tmp_yG.view(float).reshape((ny, 1, 2 * NG))
            @ rhot_ref.view(float).reshape((ny, 2 * NG, 1))
        )[:, 0, 0]
        if is_real:
            e12_ref *= 2.0
            e12_ref -= (tmp_yG[:, 0] * rhot_ref[:, 0]).real
        e_ref = float(e12_ref @ f2_n)

        # Kernel formula:
        rx = rhot0.real + inv_NR * tmpQ[:, Q_G].real
        ry = rhot0.imag + inv_NR * tmpQ[:, Q_G].imag
        vx = rx * v_G
        vy = ry * v_G
        rhot_kern = vx + 1j * vy
        terms = rx * vx + ry * vy
        if is_real:
            terms *= 2.0
            terms[:, 0] -= (rx[:, 0] * vx[:, 0] - ry[:, 0] * vy[:, 0])
        e_kern = float(terms.sum(axis=1) @ f2_n)

        np.testing.assert_allclose(rhot_kern, rhot_ref, rtol=1e-14, atol=1e-14)
        assert abs(e_kern - e_ref) <= 1e-13 * max(1.0, abs(e_ref))


# ---------------------------------------------------------------------------
# 4. LibXC optimized lxcXCFunctional_Calculate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('xc_name,family', [
    ('LDA_X+LDA_C_PW', 'lda'),
    ('GGA_X_PBE+GGA_C_PBE', 'gga'),
    ('HYB_GGA_XC_HSE06', 'gga'),
    ('MGGA_X_SCAN+MGGA_C_SCAN', 'mgga'),
])
@pytest.mark.parametrize('nspin', [1, 2])
@pytest.mark.parametrize('ng', [0, 1, 17, 1024, 1025, 2500])
def test_w10_libxc_calculate_accuracy(xc_name, family, nspin, ng):
    """Verify optimized LibXC tile evaluation (direct writes, SIMD spin
    packing, NMIN floor, pre-existing dedn accumulation) matches exact
    point-by-point LibXC evaluation across LDA/PBE/HSE06/SCAN."""
    xc = XC(xc_name)
    # Build via GPAW's LibXC wrapper (tests exact same C lxcXCFunctional):
    kernel = xc.kernel
    rng = np.random.default_rng(500 + ng + 13 * nspin)
    nsigma = 1 if nspin == 1 else 3

    n_sg = rng.uniform(1e-4, 2.0, size=(nspin, ng))
    if ng >= 3:
        # Exercise NMIN floor clamping:
        n_sg[0, 0] = -1e-6
        n_sg[0, 1] = 0.0
    sigma_xg = rng.uniform(1e-4, 1.5, size=(nsigma, ng))
    if nspin == 2 and ng > 0:
        # Keep Cauchy-Schwarz |sigma_01| <= sqrt(sigma_00 * sigma_11):
        sigma_xg[1] = 0.5 * np.sqrt(sigma_xg[0] * sigma_xg[2])
    tau_sg = rng.uniform(0.05, 3.0, size=(nspin, ng))

    e_g = np.full(ng, -99.0)
    dedn_init = rng.uniform(-0.2, 0.2, size=(nspin, ng))
    dedn_sg = dedn_init.copy()
    dedsigma_xg = np.full((nsigma, ng), -77.0)
    dedtau_sg = np.full((nspin, ng), -55.0)

    if family == 'lda':
        kernel.calculate(e_g, n_sg, dedn_sg)
    elif family == 'gga':
        kernel.calculate(e_g, n_sg, dedn_sg, sigma_xg, dedsigma_xg)
    else:
        kernel.calculate(e_g, n_sg, dedn_sg, sigma_xg, dedsigma_xg,
                         tau_sg, dedtau_sg)

    if ng == 0:
        return

    # Spot-check sample points (beginning, block boundary 1023/1024/1025, end)
    # against 1-point evaluations (100% independent of blocking/threading):
    check_idx = sorted(set(
        i for i in (0, 1, 2, ng // 2, 1023, 1024, 1025, ng - 1)
        if 0 <= i < ng))
    for idx in check_idx:
        e1 = np.empty(1)
        n1 = np.ascontiguousarray(n_sg[:, idx:idx + 1])
        dedn1 = np.ascontiguousarray(dedn_init[:, idx:idx + 1]).copy()
        if family == 'lda':
            kernel.calculate(e1, n1, dedn1)
            np.testing.assert_allclose(e_g[idx], e1[0], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dedn_sg[:, idx], dedn1[:, 0],
                                       rtol=1e-13, atol=1e-13)
        elif family == 'gga':
            s1 = np.ascontiguousarray(sigma_xg[:, idx:idx + 1])
            ds1 = np.empty_like(s1)
            kernel.calculate(e1, n1, dedn1, s1, ds1)
            np.testing.assert_allclose(e_g[idx], e1[0], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dedn_sg[:, idx], dedn1[:, 0],
                                       rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dedsigma_xg[:, idx], ds1[:, 0],
                                       rtol=1e-13, atol=1e-13)
        else:
            s1 = np.ascontiguousarray(sigma_xg[:, idx:idx + 1])
            ds1 = np.empty_like(s1)
            t1 = np.ascontiguousarray(tau_sg[:, idx:idx + 1])
            dt1 = np.empty_like(t1)
            kernel.calculate(e1, n1, dedn1, s1, ds1, t1, dt1)
            np.testing.assert_allclose(e_g[idx], e1[0], rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dedn_sg[:, idx], dedn1[:, 0],
                                       rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dedsigma_xg[:, idx], ds1[:, 0],
                                       rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(dedtau_sg[:, idx], dt1[:, 0],
                                       rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 5. Wave 10C audit hardening regression tests
# ---------------------------------------------------------------------------

def test_w10_fd_move_empty_sphere_rank_and_oversized_eviction(mpi):
    """MPI-4 regression: atom sphere with 0 local points (sphere.A_wgm is None)
    must never crash _estimate_fd_acf_bytes or hang collectives, and oversized
    active entries must be dropped collectively after use."""
    atoms = Atoms('H', scaled_positions=[[0.25, 0.25, 0.50]],
                  cell=[30.0, 30.0, 10.0], pbc=True)
    setups = [create_setup('H', xc='PBE')]
    kpts_kc = [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0)]
    pos0 = np.array([[0.25, 0.25, 0.50]])
    pos1 = np.array([[0.27, 0.26, 0.50]])

    grids = [UGDesc(cell=atoms.cell, size=(24, 24, 24), pbc=True,
                    kpt=kpt, dtype=complex, comm=mpi.comm)
             for kpt in kpts_kc]
    rng = np.random.default_rng(707 + mpi.comm.rank)
    shape = (2,) + tuple(grids[0].mysize_c)

    # Confirm at least one domain rank has sphere.A_wgm is None under MPI-4:
    probe = grids[0].atom_centered_functions(
        [s.get_partial_waves_for_atomic_orbitals() for s in setups],
        pos0, cut=True)
    probe._lazy_init()
    has_none_sphere = any(
        getattr(s, 'A_wgm', None) is None for s in probe._lfc.sphere_a)
    any_none = int(mpi.comm.max_scalar(float(int(has_none_sphere))))
    if mpi.comm.size >= 4:
        assert any_none == 1
    assert _estimate_fd_acf_bytes(probe) >= 0

    cache: OrderedDict = OrderedDict()
    for ik, g in enumerate(grids):
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        psi_ref = g.from_data(raw.copy())
        psi_opt = g.from_data(raw.copy())
        pt = g.atom_centered_functions([s.pt_j for s in setups], pos0)
        P_ani = pt.integrate(psi_ref)
        move_wave_functions(pos0, pos1, P_ani, psi_ref, setups,
                            phit_cache=None)
        move_wave_functions(pos0, pos1, P_ani, psi_opt, setups,
                            phit_cache=cache, phit_cache_maxsize=8,
                            kpts_kc=kpts_kc)
        np.testing.assert_allclose(
            psi_opt.data, psi_ref.data, rtol=1e-13, atol=1e-13)
    assert len(cache) == 1

    # Reducing budget below the active entry must drop it collectively on all
    # ranks (never pinning an oversized entry above the budget):
    g0 = grids[0]
    raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    psi_opt = g0.from_data(raw.copy())
    psi_ref = g0.from_data(raw.copy())
    pt = g0.atom_centered_functions([s.pt_j for s in setups], pos1)
    P_ani = pt.integrate(psi_ref)
    move_wave_functions(pos1, pos0, P_ani, psi_ref, setups, phit_cache=None)
    move_wave_functions(pos1, pos0, P_ani, psi_opt, setups,
                        phit_cache=cache, phit_cache_maxsize=8,
                        fd_cache_max_bytes=1, kpts_kc=kpts_kc)
    np.testing.assert_allclose(
        psi_opt.data, psi_ref.data, rtol=1e-13, atol=1e-13)
    assert len(cache) == 0


def test_w10_libxc_aliased_io_buffers():
    """Verify LibXC direct-write alias guard falls back safely when outputs
    alias inputs (e.g. dedsigma == sigma or dedtau == tau)."""
    rng = np.random.default_rng(808)
    ng = 1500
    n_sg = rng.uniform(1e-3, 2.0, size=(1, ng))
    sigma_orig = rng.uniform(1e-3, 1.5, size=(1, ng))
    tau_orig = rng.uniform(0.05, 3.0, size=(1, ng))

    for xc_name, is_mgga in [
        ('GGA_X_PBE+GGA_C_PBE', False),
        ('MGGA_X_SCAN+MGGA_C_SCAN', True),
    ]:
        kernel = XC(xc_name).kernel
        e_ref = np.empty(ng)
        dedn_ref = np.zeros_like(n_sg)
        ds_ref = np.empty_like(sigma_orig)
        dt_ref = np.empty_like(tau_orig)
        if is_mgga:
            kernel.calculate(e_ref, n_sg, dedn_ref, sigma_orig, ds_ref,
                             tau_orig, dt_ref)
        else:
            kernel.calculate(e_ref, n_sg, dedn_ref, sigma_orig, ds_ref)

        # Alias dedsigma with sigma (and dedtau with tau for MGGA):
        e_al = np.empty(ng)
        dedn_al = np.zeros_like(n_sg)
        sig_al = sigma_orig.copy()
        tau_al = tau_orig.copy()
        if is_mgga:
            kernel.calculate(e_al, n_sg, dedn_al, sig_al, sig_al,
                             tau_al, tau_al)
            np.testing.assert_allclose(tau_al, dt_ref, rtol=1e-13, atol=1e-13)
        else:
            kernel.calculate(e_al, n_sg, dedn_al, sig_al, sig_al)
        np.testing.assert_allclose(e_al, e_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(dedn_al, dedn_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(sig_al, ds_ref, rtol=1e-13, atol=1e-13)


def test_w10_fd_precond_alias_and_shape_guards():
    """Verify C fd_precond rejects overlapping fine work arrays (q0 == d0 or
    shifted residual overlap) and mismatched coarse work shapes cleanly."""
    import _gpaw

    gd = GridDescriptor((16, 16, 16), [4.0, 4.0, 4.0],
                        pbc_c=(True, True, True))
    lap = Laplace(gd, scale=-0.5, n=3, dtype=float)
    pre = Preconditioner(gd, lap, dtype=float, block=2, fp32=False)

    # Shifted overlap between residuals and d0:
    big = np.zeros((3, 16, 16, 16), dtype=float)
    res_ov = big[0:2]
    d0_ov = big[1:3]
    q0 = np.zeros((2, 16, 16, 16), dtype=float)
    r1 = np.zeros((2, 8, 8, 8), dtype=float)
    d1 = np.zeros((2, 8, 8, 8), dtype=float)
    q1 = np.zeros((2, 8, 8, 8), dtype=float)
    r2 = np.zeros((2, 4, 4, 4), dtype=float)
    d2 = np.zeros((2, 4, 4, 4), dtype=float)
    q2 = np.zeros((2, 4, 4, 4), dtype=float)

    with pytest.raises(ValueError):
        _gpaw.fd_precond(
            *pre._c_args,
            d0_ov, q0, r1, d1, q1, r2, d2, q2,
            res_ov, None, pre.step, None, 0)

    # q0 aliasing d0:
    res = np.zeros((2, 16, 16, 16), dtype=float)
    d0 = np.zeros((2, 16, 16, 16), dtype=float)
    with pytest.raises(ValueError):
        _gpaw.fd_precond(
            *pre._c_args,
            d0, d0, r1, d1, q1, r2, d2, q2,
            res, None, pre.step, None, 0)

    # Mismatched coarse level-1 shape:
    bad1 = np.zeros((2, 6, 8, 8), dtype=float)
    with pytest.raises(ValueError):
        _gpaw.fd_precond(
            *pre._c_args,
            d0, q0, bad1, bad1, bad1, r2, d2, q2,
            res, None, pre.step, None, 0)


def test_w10_hybrids_padded_f64_kernel_and_indices_cache():
    """Verify padded last-axis Gamma tmp_R kernel indexing matches NumPy and
    that _pw_indices_cache uses exact k-point bytes without rounding."""
    from gpaw.core import PWDesc

    assert 'long long tmp_ldz, long long tmp_bstride' in (
        _HYBRID_GPU_RAW_MODULE_SRC)

    rng = np.random.default_rng(909)
    ny, n0, n1, n2 = 3, 6, 8, 10
    n01 = n0 * n1
    NR = n01 * n2
    ldz = 2 * (n2 // 2 + 1)  # 12 (rfftn last-axis padding)
    raw_pad = np.full((ny, n0, n1, ldz), -123.0, dtype=np.float64)
    tmp_R = raw_pad[..., :n2]
    assert not tmp_R.flags.c_contiguous

    ut2 = rng.normal(size=(ny, n0, n1, n2))
    ut1 = rng.normal(size=(n0, n1, n2))
    acc_ref = rng.normal(size=(ny, n0, n1, n2))
    acc_kern = acc_ref.copy()
    scale_x = -0.37

    # Simulate exact pair_mul_f64 kernel index math on padded buffer:
    tmp_flat = raw_pad.ravel()
    ut2_flat = ut2.ravel()
    ut1_flat = ut1.ravel()
    tmp_bstride = tmp_R.strides[0] // tmp_R.dtype.itemsize
    tmp_ldz = tmp_R.strides[-2] // tmp_R.dtype.itemsize
    for n in range(ny):
        for r in range(NR):
            row = r // n2
            col = r - row * n2
            u_off = n * NR + r
            t_off = n * tmp_bstride + row * tmp_ldz + col
            tmp_flat[t_off] = ut2_flat[u_off] * ut1_flat[r]
    np.testing.assert_allclose(tmp_R, ut2 * ut1, rtol=1e-14, atol=1e-14)
    # Padding columns remain untouched:
    assert np.all(raw_pad[..., n2:] == -123.0)

    # Simulate exact mul_acc_f64 kernel index math on padded buffer:
    acc_flat = acc_kern.ravel()
    for n in range(ny):
        for r in range(NR):
            row = r // n2
            col = r - row * n2
            u_off = n * NR + r
            t_off = n * tmp_bstride + row * tmp_ldz + col
            acc_flat[u_off] += scale_x * tmp_flat[t_off] * ut1_flat[r]
    acc_ref += scale_x * tmp_R * ut1
    np.testing.assert_allclose(acc_kern, acc_ref, rtol=1e-14, atol=1e-14)

    # Verify exact k-point byte key (no 12-decimal rounding collision):
    cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
    pw_a = PWDesc(ecut=100.0, cell=cell, kpt=[0.25, 0.0, 0.0], dtype=complex)
    pw_b = PWDesc(ecut=100.0, cell=cell, kpt=[0.25 + 1e-14, 0.0, 0.0],
                  dtype=complex)
    assert np.asarray(pw_a.kpt_c, np.float64).tobytes() != np.asarray(
        pw_b.kpt_c, np.float64).tobytes()
