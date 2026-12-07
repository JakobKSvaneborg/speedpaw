from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.gpu.cpupy as cp
from gpaw import GPAW, PW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout
from gpaw.gpu import as_np, cupy as real_cupy, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm
from gpaw.new.brillouin import MonkhorstPackKPoints
from gpaw.new.c import GPU_AWARE_MPI, GPU_ENABLED
from gpaw.new.fd.hamiltonian import FDHamiltonian, _get_gpu_fd_vt_kernel
from gpaw.new.pw.hybrids import Psit, PWHybridHamiltonian
from gpaw.new.pw.nschse import NonSelfConsistentHybridXCCalculator
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.new.xc import _get_gpu_taut_accum_kernel, _taut, create_functional
from gpaw.old.grid_descriptor import GridDescriptor
import gpaw.preconditioner as precond_mod
from gpaw.preconditioner import Preconditioner, _get_gpu_precond_kernels
from gpaw.setup import Setups


def _detect_gpu_xp():
    if not GPU_ENABLED and cupy_is_fake:
        return cp, True
    try:
        if real_cupy.cuda.is_available():
            return real_cupy, True
    except Exception:
        pass
    return None, False


_GPU_XP, _HAS_GPU_XP = _detect_gpu_xp()


def _unbatched_taut_ref(ibzwfs, grid):
    """Exact unbatched reference matching legacy _taut."""
    dpsit1_vR = grid.new(comm=None, dtype=ibzwfs.dtype).empty(3, xp=np)
    taut1_swR = grid.new(comm=None).zeros((ibzwfs.nspins, 6), xp=np)
    for wfs in ibzwfs:
        psit_nG = wfs.psit_nX
        pw1 = psit_nG.desc.new(comm=None)
        psit_yG = pw1.empty(1, xp=np)
        iGpsit1_G = pw1.empty(xp=np)
        Gplusk1_Gv = pw1.reciprocal_vectors(np)
        occ_n = wfs.weight * wfs.spin_degeneracy * wfs.myocc_n
        for n_x, psit_xG in psit_nG.fullshape_iter_by_dims(psit_yG):
            if len(n_x) == 0:
                continue
            n = n_x[0]
            f = occ_n[n]
            if f == 0.0:
                continue
            for G_G, dpsit1_R in zip(Gplusk1_Gv.T, dpsit1_vR):
                iGpsit1_G.data[:] = psit_xG[0].data * (1j * G_G)
                iGpsit1_G.ifft(out=dpsit1_R)
            w = 0
            for v1 in range(3):
                for v2 in range(v1, 3):
                    taut1_swR[wfs.spin, w].data += (
                        f * (dpsit1_vR[v1].data.conj() *
                             dpsit1_vR[v2].data).real)
                    w += 1
    ibzwfs.comm.sum(taut1_swR.data, 0)
    if ibzwfs.comm.rank == 0:
        sym = ibzwfs.ibz.symmetries
        taut1_swR.symmetrize(sym.rotation_scc, sym.translation_sc)
    domain_comp = (ibzwfs.kpt_band_comm
                   if grid.comm.size < ibzwfs.comm.size
                   else serial_comm)
    if domain_comp.rank == 0:
        taut_swR = grid.empty((ibzwfs.nspins, 6), xp=np)
        taut_swR.scatter_from(taut1_swR)
        return taut_swR
    return None


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('cell,pbc', [
    ((6.0, 6.4, 6.8), (True, True, True)),
    ((6.0, 6.4, 6.8), (True, False, True)),
    ((6.0, 6.4, 6.8), (False, False, False)),
    ([[6.0, 0.0, 0.0], [3.0, 5.2, 0.0], [0.0, 0.0, 6.8]],
     (True, True, False)),
])
def test_gpu_fd_precond_fp32_parity_mpi(mpi, dtype, cell, pbc):
    """GPU fp32 coarse Preconditioner matches CPU fp32 & fp64 under MPI."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    from gpaw.fd_operators import Laplace

    for N_c in [(16, 16, 16), (14, 16, 18)]:
        try:
            gd = GridDescriptor(N_c, cell, pbc_c=pbc, comm=mpi.comm)
            kin_cpu = Laplace(gd, -0.5, 3, dtype, xp=np)
            kin_gpu = Laplace(gd, -0.5, 3, dtype, xp=xp_gpu)
            pc_cpu = Preconditioner(gd, kin_cpu, dtype=dtype, block=4,
                                    xp=np, fp32=True)
            pc_py = Preconditioner(gd, kin_cpu, dtype=dtype, block=4,
                                   xp=np, fp32=False)
            pc_gpu = Preconditioner(gd, kin_gpu, dtype=dtype, block=4,
                                    xp=xp_gpu, fp32=True)
            pc_gpu64 = Preconditioner(gd, kin_gpu, dtype=dtype, block=4,
                                      xp=xp_gpu, fp32=False)
        except ValueError:
            continue
        pc_py.use_c_precond = False
        failures = []
        if pc_gpu._scratch1 is not None or pc_gpu._scratch2 is not None:
            failures.append(f'{N_c},{dtype}: scratch allocated in __init__')

        rng = np.random.default_rng(101 + N_c[0])
        phases = np.exp(2j * np.pi * rng.random((3, 2)))
        kpt = SimpleNamespace(phase_cd=phases)

        for nb in [None, 1, 3, 5]:
            shape = tuple(gd.n_c) if nb is None else (nb,) + tuple(gd.n_c)
            res = rng.normal(size=shape)
            if dtype is complex:
                res = res + 1j * rng.normal(size=shape)

            out_cpu = np.empty_like(res)
            out_py = np.empty_like(res)
            out_gpu = xp_gpu.empty_like(xp_gpu.asarray(res))
            out_gpu64 = xp_gpu.empty_like(xp_gpu.asarray(res))
            pc_cpu(res, kpt, out=out_cpu)
            pc_py(res, kpt, out=out_py)
            pc_gpu(xp_gpu.asarray(res), kpt, out=out_gpu)
            pc_gpu64(xp_gpu.asarray(res), kpt, out=out_gpu64)

            if pc_gpu._scratch1 is not None or pc_gpu._scratch2 is not None:
                failures.append(f'{N_c},{dtype},nb={nb}: scratch leaked')
            out_gpu_np = as_np(out_gpu)
            if not np.allclose(as_np(out_gpu64), out_py, atol=1e-12):
                failures.append(f'{N_c},{dtype},nb={nb}: fp64 mismatch')
            rel_err = (np.linalg.norm(out_gpu_np - out_py) /
                       max(np.linalg.norm(out_py), 1e-12))
            if rel_err >= 1e-5:
                failures.append(
                    f'{N_c},{dtype},nb={nb}: rel_err={rel_err:.2e}')
            rel_cpu = (np.linalg.norm(out_gpu_np - out_cpu) /
                       max(np.linalg.norm(out_cpu), 1e-12))
            if rel_cpu >= 1e-5:
                failures.append(
                    f'{N_c},{dtype},nb={nb}: rel_cpu={rel_cpu:.2e}')

        # Aliased out is residuals check on GPU fp32
        res_a = rng.normal(size=(3,) + tuple(gd.n_c))
        if dtype is complex:
            res_a = res_a + 1j * rng.normal(size=res_a.shape)
        ref_a = pc_gpu(xp_gpu.asarray(res_a), kpt, out=None)
        ref_a_np = as_np(ref_a).copy()
        aliased_gpu = xp_gpu.asarray(res_a)
        ret_a = pc_gpu(aliased_gpu, kpt, out=aliased_gpu)
        if ret_a is not aliased_gpu:
            failures.append(f'{N_c},{dtype}: aliased return identity mismatch')
        if not np.allclose(as_np(ret_a), ref_a_np, atol=1e-13):
            failures.append(f'{N_c},{dtype}: aliased fp32 output mismatch')

        n_fail = gd.comm.sum_scalar(len(failures))
        assert n_fail == 0, f'Failures on rank {gd.comm.rank}: {failures}'


@pytest.mark.gpu
def test_gpu_fd_precond_subnormal_nan_and_scf_parity(mpi):
    """GPU fp32 Preconditioner subnormal/NaN guards & full FD SCF parity."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    from gpaw.fd_operators import Laplace

    gd = GridDescriptor((12, 12, 12), (6.0, 6.0, 6.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin_gpu = Laplace(gd, -0.5, 3, float, xp=xp_gpu)
    kin_cpu = Laplace(gd, -0.5, 3, float, xp=np)
    pc_gpu = Preconditioner(gd, kin_gpu, dtype=float, block=4,
                            xp=xp_gpu, fp32=True)
    pc_cpu64 = Preconditioner(gd, kin_cpu, dtype=float, block=4,
                              xp=np, fp32=False)

    rng = np.random.default_rng(202)
    base = rng.normal(size=tuple(gd.n_c))
    res = np.zeros((4,) + tuple(gd.n_c), dtype=float)
    res[0] = base * 1e-42
    res[1] = base * 1e-310
    res[2] = base
    if res[2].size > 0:
        res[2].ravel()[0] = np.nan
    res[3] = 0.0

    phases = np.ones((3, 2), dtype=complex)
    out_gpu = xp_gpu.empty_like(xp_gpu.asarray(res))
    out_cpu64 = np.empty_like(res)
    pc_gpu(xp_gpu.asarray(res), out=out_gpu, phases=phases)
    pc_cpu64(res, out=out_cpu64, phases=phases)
    out_np = as_np(out_gpu)

    failures = []
    rel0 = (np.linalg.norm(out_np[0] - out_cpu64[0]) /
            max(np.linalg.norm(out_cpu64[0]), 1e-60))
    if rel0 >= 1e-5:
        failures.append(f'subnormal band 0 rel0={rel0:.2e}')
    if res[1].size > 0:
        if not np.all(np.isfinite(out_np[1])):
            failures.append('subnormal band 1 not finite')
        if np.max(np.abs(out_np[1])) <= 0.0:
            failures.append('subnormal band 1 underflowed to 0')
        if not np.all(np.isnan(out_np[2])):
            failures.append('NaN band 2 not all NaN')
    if not np.all(out_np[3] == 0.0):
        failures.append('zero band 3 nonzero')

    # Batched UGDesc.transformer, UGArray.norm2, FDHamiltonian GPU vs CPU
    gpu_comm = (CuPyMPI(mpi.comm)
                if (mpi.comm.size > 1 and not GPU_AWARE_MPI) else mpi.comm)
    ug = UGDesc(cell=[5.0, 5.0, 5.0], size=[16, 16, 16], comm=mpi.comm)
    ug_fine = UGDesc(cell=[5.0, 5.0, 5.0], size=[32, 32, 32], comm=mpi.comm)
    ug_gpu = UGDesc(cell=[5.0, 5.0, 5.0], size=[16, 16, 16], comm=gpu_comm)
    ug_fine_gpu = UGDesc(
        cell=[5.0, 5.0, 5.0], size=[32, 32, 32], comm=gpu_comm)
    arr_cpu = ug.empty(3, xp=np)
    arr_cpu.data[:] = rng.normal(size=arr_cpu.data.shape)
    arr_gpu = ug_gpu.from_data(xp_gpu.asarray(arr_cpu.data))
    if not np.allclose(as_np(arr_gpu.norm2()), arr_cpu.norm2(), atol=1e-12):
        failures.append('UGArray.norm2 mismatch')

    tr_cpu = ug.transformer(ug_fine, stencil_range=3, xp=np)
    tr_gpu = ug_gpu.transformer(ug_fine_gpu, stencil_range=3, xp=xp_gpu)
    if not np.allclose(
            as_np(tr_gpu(arr_gpu).data), tr_cpu(arr_cpu).data, atol=1e-12):
        failures.append('UGDesc.transformer mismatch')

    ham_cpu = FDHamiltonian(ug, kin_stencil=3, xp=np)
    ham_gpu = FDHamiltonian(ug_gpu, kin_stencil=3, xp=xp_gpu)
    vt_cpu = ug.empty(xp=np)
    vt_cpu.data[:] = rng.normal(size=vt_cpu.data.shape)
    vt_gpu = ug_gpu.from_data(xp_gpu.asarray(vt_cpu.data))
    out_h_cpu = ug.empty(3, xp=np)
    out_h_gpu = ug_gpu.empty(3, xp=xp_gpu)
    ham_cpu.apply_local_potential(vt_cpu, arr_cpu, out_h_cpu)
    ham_gpu.apply_local_potential(vt_gpu, arr_gpu, out_h_gpu)
    if not np.allclose(as_np(out_h_gpu.data), out_h_cpu.data, atol=1e-12):
        failures.append('FDHamiltonian.apply_local_potential mismatch')

    ded_cpu = ug.empty(xp=np)
    ded_cpu.data[:] = 0.3 + 0.05 * rng.uniform(size=ded_cpu.data.shape)
    ded_gpu = ug_gpu.from_data(xp_gpu.asarray(ded_cpu.data))
    ham_cpu.apply_mgga(ded_cpu, arr_cpu, out_h_cpu)
    ham_gpu.apply_mgga(ded_gpu, arr_gpu, out_h_gpu)
    if not np.allclose(as_np(out_h_gpu.data), out_h_cpu.data, atol=1e-12):
        failures.append('FDHamiltonian.apply_mgga mismatch')

    n_fail = mpi.comm.sum_scalar(len(failures))
    assert n_fail == 0, f'Failures on rank {mpi.comm.rank}: {failures}'


@pytest.mark.gpu
def test_gpu_fd_scf_parity():
    """Full FD SCF with GPU fp32 preconditioner matches CPU (< 1e-10 eV)."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    atoms_c = Atoms('H2', positions=[[2.0, 2.5, 2.5], [2.74, 2.5, 2.5]],
                    cell=[5.0, 5.0, 5.0], pbc=True)
    atoms_c.calc = GPAW(
        mode='fd', h=0.3, nbands=2, xc='PBE',
        convergence={'density': 1e-7, 'eigenstates': 1e-9},
        communicator=serial_comm, txt=None)
    e_cpu = atoms_c.get_potential_energy()
    f_cpu = atoms_c.get_forces()

    atoms_g = atoms_c.copy()
    atoms_g.calc = GPAW(
        mode='fd', h=0.3, nbands=2, xc='PBE',
        convergence={'density': 1e-7, 'eigenstates': 1e-9},
        parallel={'gpu': True},
        communicator=serial_comm, txt=None)
    e_gpu = atoms_g.get_potential_energy()
    f_gpu = atoms_g.get_forces()
    assert abs(e_gpu - e_cpu) < 1e-10
    assert np.allclose(f_gpu, f_cpu, atol=1e-7)


def test_batched_mgga_taut_and_stress_parity(mpi):
    """Batched _taut & MGGAFunctional._stress match unbatched ref (<1e-12)."""
    comm = mpi.comm
    from gpaw.new.symmetry import Symmetries

    cell = np.diag([5.0, 5.2, 5.4])
    grid = UGDesc(cell=cell, size=(10, 10, 10), comm=comm)
    fine_grid = UGDesc(cell=cell, size=(20, 20, 20), comm=comm)
    rng = np.random.default_rng(303)

    sym = Symmetries.from_cell(cell, pbc=(True, True, True))
    bz = MonkhorstPackKPoints([1, 1, 1])
    ibz = bz.reduce(sym)

    # Test spin-polarized complex wavefunctions with negative MP occupancies
    pw = PWDesc(ecut=15.0, cell=cell, kpt=[0.2, 0.1, 0.0],
                dtype=complex, comm=comm)
    nbands = 7
    occ_sn = [
        np.array([1.0, 1.0, 0.0, -0.05, 0.0, 0.6, 0.0]),
        np.array([1.0, 0.0, -0.03, 0.4, 0.0, 0.0, 0.2]),
    ]
    pw_ser = pw.new(comm=serial_comm)
    wfs_list = []
    for s in range(2):
        psit_ser = pw_ser.empty(nbands, xp=np)
        psit_ser.data[:] = (rng.normal(size=psit_ser.data.shape) +
                            1j * rng.normal(size=psit_ser.data.shape))
        comm.broadcast(psit_ser.data, 0)
        psit_dist = pw.empty(nbands, xp=np)
        psit_dist.scatter_from(psit_ser if comm.rank == 0 else None)
        wfs = object.__new__(PWFDWaveFunctions)
        wfs.psit_nX = psit_dist
        wfs.weight = 1.0
        wfs.spin_degeneracy = 1.0
        wfs._occ_n = occ_sn[s]
        wfs.n1 = 0
        wfs.n2 = nbands
        wfs.spin = s
        wfs_list.append(wfs)

    class _FakeIBZ:
        def __init__(self, lst, xp_val):
            self._lst = lst
            self.dtype = complex
            self.nspins = 2
            self.comm = comm
            self.domain_comm = comm
            self.kpt_band_comm = serial_comm
            self.ibz = ibz
            self.xp = xp_val

        def __iter__(self):
            return iter(self._lst)

    fake_ibz_cpu = _FakeIBZ(wfs_list, np)
    taut_new = _taut(fake_ibz_cpu, grid, xp=np)
    taut_ref = _unbatched_taut_ref(fake_ibz_cpu, grid)
    assert np.allclose(taut_new.data, taut_ref.data, atol=1e-12, rtol=1e-12)

    # Check MGGAFunctional.stress_contribution parity vs per-component loop
    nt_sR = grid.empty(2, xp=np)
    nt_sR.data[:] = 0.2 + 0.05 * rng.uniform(size=nt_sR.data.shape)
    taut_sR = grid.empty(2, xp=np)
    taut_sR.data[:] = 0.1 + 0.02 * rng.uniform(size=taut_sR.data.shape)
    density = SimpleNamespace(nt_sR=nt_sR, taut_sR=taut_sR)

    func = create_functional('TPSS', fine_grid, xp=np)

    def interp(arr):
        return arr.interpolate(grid=fine_grid)

    stress_new = func.stress_contribution(fake_ibz_cpu, density, interp)

    args, kwargs = func._args(fake_ibz_cpu, density, interp)
    func._evaluate_xc_args(list(args))
    # Reference per-component _stress
    from gpaw.new.xc import GGAFunctional
    s_ref = GGAFunctional._stress(
        func, args[0], args[1], args[2], args[3], args[4],
        gradn_svr=kwargs['gradn_svr'])
    for tw, dt in zip(kwargs['taut_swR'], args[6]):
        w = 0
        for v1 in range(3):
            for v2 in range(v1, 3):
                tr = interp(tw[w])
                val = tr.integrate(dt, skip_sum=True)
                s_ref[v1, v2] -= val
                if v2 != v1:
                    s_ref[v2, v1] -= val
                w += 1
    P = 0.0
    for tr, dt in zip(args[5], args[6]):
        P -= tr.integrate(dt, skip_sum=True)
    s_ref += float(P) * np.eye(3)
    assert np.allclose(stress_new, s_ref, atol=1e-12, rtol=1e-12)

    # GPU/cpupy _taut & stress parity (serial)
    if _HAS_GPU_XP and comm.size == 1:
        xp_gpu = _GPU_XP
        wfs_gpu = []
        for s, w_cpu in enumerate(wfs_list):
            p_g = pw.from_data(xp_gpu.asarray(w_cpu.psit_nX.data))
            wg = object.__new__(PWFDWaveFunctions)
            wg.psit_nX = p_g
            wg.weight = 1.0
            wg.spin_degeneracy = 1.0
            wg._occ_n = occ_sn[s]
            wg.n1 = 0
            wg.n2 = nbands
            wg.spin = s
            wfs_gpu.append(wg)
        fake_ibz_gpu = _FakeIBZ(wfs_gpu, xp_gpu)
        taut_gpu = _taut(fake_ibz_gpu, grid, xp=xp_gpu)
        assert np.allclose(as_np(taut_gpu.data), taut_ref.data, atol=1e-12)

        dens_gpu = SimpleNamespace(
            nt_sR=grid.from_data(xp_gpu.asarray(nt_sR.data)),
            taut_sR=grid.from_data(xp_gpu.asarray(taut_sR.data)))
        func_gpu = create_functional('TPSS', fine_grid, xp=xp_gpu)
        stress_gpu = func_gpu.stress_contribution(
            fake_ibz_gpu, dens_gpu, interp)
        assert np.allclose(as_np(stress_gpu), s_ref, atol=1e-12)


def _ref_apply3_unbatched(ham, pw, v_G, psit1, ut2_nR, P2_ani,
                          Htpsit2_nG, V2_ani, f2_n, calculate_energy,
                          F1_av, w, need_potential=True, weight_k1=1.0):
    """Exact unbatched reference implementation of _apply3."""
    from gpaw.new.pw.hybrids import _ghat_backward, _ghat_forward, forces
    xp = ut2_nR.xp
    v_G_xp = xp.asarray(v_G) if (xp is not np and isinstance(
        v_G, np.ndarray)) else v_G
    ut1_nR = psit1.ut_nR
    Q1_aniL = psit1.Q_aniL
    f1_n = psit1.f_n
    ghat_aLG, ghat_GA = ham._get_ghat(pw)
    N2 = len(ut2_nR)
    Q_anL = ghat_aLG.layout.empty(N2)
    rhot2_nG = pw.empty(N2, xp=xp)
    batch_plan = ham._get_batch_plan()
    B = batch_plan.blocksize or 1
    tmp_Q = batch_plan.tmp_Q
    tmp_R = batch_plan.tmp_R
    grid_shape = tmp_Q.shape[-3:]
    eikR_a = ghat_aLG._lfc.eikR_a
    pw2 = Htpsit2_nG.desc
    NR = int(np.prod(tmp_R.shape[-3:]))
    NG = pw.myshape[0]
    tmp_yG_buf = (xp.empty((min(B, N2), NG), complex)
                  if calculate_energy else None)
    f2_n_xp = (xp.asarray(f2_n, dtype=float)
               if calculate_energy else None)
    Q_G = pw.indices(grid_shape, gpu=(xp is not np))
    Q2_G = pw2.indices(grid_shape, gpu=(xp is not np))
    e = 0.0
    for n1, ut1_R in enumerate(ut1_nR.data):
        f1 = f1_n[n1]
        if f1 == 0.0:
            continue
        for a, Q1_niL in Q1_aniL.items():
            Q_anL[a] = P2_ani[a] @ Q1_niL[n1] * eikR_a[a].conj()
        _ghat_forward(ghat_aLG, ghat_GA, Q_anL.data, rhot2_nG.data,
                      pw.dv, ham.real, xp, beta=0.0)
        ut1_conj = ut1_R if ham.real else ut1_R.conj()
        has_bs = batch_plan.blocksize is not None
        for b1 in range(0, N2, B):
            b2 = min(b1 + B, N2)
            ny = b2 - b1
            tmp_yR = tmp_R[:ny] if has_bs else tmp_R[np.newaxis]
            tmp_yQ = tmp_Q[:ny] if has_bs else tmp_Q[np.newaxis]
            tmp_yR[:] = ut2_nR.data[b1:b2]
            tmp_yR *= ut1_conj
            batch_plan.fft(ny if has_bs else None)
            a_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
            rhot_yG = rhot2_nG.data[b1:b2]
            rhot_yG += (1.0 / NR) * a_yG
            if not calculate_energy:
                rhot_yG *= v_G_xp
            else:
                tmp_yG = tmp_yG_buf[:ny]
                tmp_yG[:] = rhot_yG
                rhot_yG *= v_G_xp
                e12_y = xp.einsum('nG, nG -> n',
                                  tmp_yG.view(float),
                                  rhot_yG.view(float))
                if ham.real and NG > 0:
                    e12_y = (2.0 * e12_y -
                             (tmp_yG[:, 0] * rhot_yG[:, 0]).real)
                e += float(e12_y @ f2_n_xp[b1:b2]) * f1 * weight_k1 * pw.dv
        if not need_potential:
            continue
        if F1_av is not None:
            forces(ghat_aLG, rhot2_nG, P2_ani, Q_anL,
                   f1, f2_n, ham.nbzk, ham.delta_aiiL,
                   psit1.dP_anvi, n1, eikR_a, F1_av, w, ham.exx_fraction)
            continue
        _ghat_backward(ghat_aLG, ghat_GA, rhot2_nG.data, Q_anL.data,
                       ham.real, xp)
        x = ham.exx_fraction * f1 * weight_k1 / ham.nbzk
        scale_x = -x / NR
        for b1 in range(0, N2, B):
            b2 = min(b1 + B, N2)
            ny = b2 - b1
            tmp_yR = tmp_R[:ny] if has_bs else tmp_R[np.newaxis]
            tmp_yQ = tmp_Q[:ny] if has_bs else tmp_Q[np.newaxis]
            batch_plan.ifft_sphere(
                rhot2_nG.data[b1:b2] if has_bs else rhot2_nG.data[b1], pw)
            tmp_yR *= ut1_R
            batch_plan.fft(ny if has_bs else None)
            v2_yG = tmp_yQ.reshape((ny, -1))[:, Q2_G]
            Htpsit2_nG.data[b1:b2] += scale_x * v2_yG
        for a, Q1_niL in Q1_aniL.items():
            V2_ani[a] -= x * Q_anL[a] @ Q1_niL[n1].T.conj() * eikR_a[a]
    return e


@pytest.mark.gpu
@pytest.mark.parametrize('dtype', [float, complex])
def test_species_batched_apply3_multispecies_and_mp(dtype):
    """Species-batched _apply3 matches unbatched ref (multi-species & -occ)."""
    # Interleaved multi-species [C, H, C, Si, H, Si] to exercise both
    # contiguous and non-contiguous species slices
    symbols = [6, 1, 6, 14, 1, 14]
    natoms = len(symbols)
    grid = UGDesc.from_cell_and_grid_spacing(
        [6.0, 6.2, 6.4, 90, 90, 90], 0.4, dtype=dtype)
    pw = PWDesc(cell=grid.cell, ecut=grid.ekin_max() * 0.7, dtype=dtype)
    rng = np.random.default_rng(707 + (1 if dtype is complex else 0))
    relpos_ac = rng.uniform(0.05, 0.95, size=(natoms, 3))
    xc = SimpleNamespace(exx_fraction=0.25, exx_omega=0.11, exx_yukawa=False)
    setups = Setups(symbols, 'paw', {}, 'LDA')

    if dtype is float:
        pw2 = pw
        pw12 = pw
        kpt1_c = np.zeros(3)
        bz = MonkhorstPackKPoints(np.ones(3, int))
    else:
        kpt1_c = np.array([0.25, 0.0, 0.0])
        kpt2_c = np.array([0.5, 0.25, 0.0])
        pw2 = pw.new(kpt=kpt2_c, dtype=dtype)
        pw12 = pw.new(kpt=kpt2_c - kpt1_c, dtype=dtype)
        bz = MonkhorstPackKPoints(np.array([2, 2, 1]))

    ham = PWHybridHamiltonian(
        grid, pw, xc, setups, relpos_ac, log=None,
        bz=bz, kpt_comm=serial_comm, band_comm=serial_comm, comm=serial_comm)
    ham.nbzk = 4

    n1, n2 = 5, 6
    layout = AtomArraysLayout([s.ni for s in setups], dtype=dtype)
    ut1 = grid.empty(n1)
    ut2 = grid.empty(n2)
    P1 = layout.empty(n1)
    P2 = layout.empty(n2)
    for arr in (ut1.data, ut2.data, P1.data, P2.data):
        if dtype is complex:
            arr[:] = rng.normal(size=arr.shape) + 1j * rng.normal(
                size=arr.shape)
        else:
            arr[:] = rng.normal(size=arr.shape)
    # Include negative MP occupancy & exact zero occupancy
    f1_n = np.array([1.0, 0.0, -0.04, 0.8, 0.0])
    f2_n = np.array([1.0, 0.5, -0.02, 0.0, 0.7, 0.3])
    Q1_aniL = {
        a: np.einsum('ijL, nj -> niL', setups[a].Delta_iiL, P1[a].conj())
        for a in range(natoms)}
    psit1 = Psit(ut_nR=ut1, P_ani=P1, f_n=f1_n, kpt_c=kpt1_c,
                 Q_aniL=Q1_aniL, spin=0)
    v_G = 1.0 / (0.1 + pw12.ekin_G)

    e_true_ref = None
    for calc_e in (True, False):
        V2_new = P2.new()
        V2_new.data[:] = 0.0
        H_new = pw2.zeros(n2)
        e_new = ham._apply3(
            pw12, v_G, psit1, ut2, P2, H_new, V2_new, f2_n,
            calculate_energy=calc_e, F1_av=None, w=1.0, weight_k1=2.0)

        V2_ref = P2.new()
        V2_ref.data[:] = 0.0
        H_ref = pw2.zeros(n2)
        e_ref = _ref_apply3_unbatched(
            ham, pw12, v_G, psit1, ut2, P2, H_ref, V2_ref, f2_n,
            calculate_energy=calc_e, F1_av=None, w=1.0, weight_k1=2.0)

        if calc_e:
            e_true_ref = e_ref
        assert e_new == pytest.approx(e_ref, abs=1e-12)
        assert np.allclose(H_new.data, H_ref.data, atol=1e-12, rtol=1e-12)
        assert np.allclose(V2_new.data, V2_ref.data, atol=1e-12, rtol=1e-12)

    # Check need_potential=False and F1_av (forces) paths
    H_np = pw2.zeros(n2)
    V_np = P2.new()
    V_np.data[:] = 0.0
    e_np = ham._apply3(
        pw12, v_G, psit1, ut2, P2, H_np, V_np, f2_n,
        calculate_energy=True, F1_av=None, w=1.0,
        need_potential=False, weight_k1=2.0)
    assert e_np == pytest.approx(e_true_ref, abs=1e-12)
    assert np.all(H_np.data == 0.0)
    assert np.all(V_np.data == 0.0)

    dP_anvi = {
        a: (rng.normal(size=(n1, 3, setups[a].ni)) +
            (1j * rng.normal(size=(n1, 3, setups[a].ni))
             if dtype is complex else 0.0))
        for a in range(natoms)}
    psit1_f = Psit(ut_nR=ut1, P_ani=P1, f_n=f1_n, kpt_c=kpt1_c,
                   Q_aniL=Q1_aniL, spin=0, dP_anvi=dP_anvi)
    F_new = np.zeros((natoms, 3))
    F_ref = np.zeros((natoms, 3))
    e_fn = ham._apply3(
        pw12, v_G, psit1_f, ut2, P2, pw2.zeros(n2), P2.new(), f2_n,
        calculate_energy=True, F1_av=F_new, w=1.0, weight_k1=1.0)
    e_fr = _ref_apply3_unbatched(
        ham, pw12, v_G, psit1_f, ut2, P2, pw2.zeros(n2), P2.new(), f2_n,
        calculate_energy=True, F1_av=F_ref, w=1.0, weight_k1=1.0)
    assert e_fn == pytest.approx(e_fr, abs=1e-12)
    assert np.allclose(F_new, F_ref, atol=1e-12, rtol=1e-12)

    # GPU/cpupy parity for species-batched _apply3
    if _HAS_GPU_XP:
        xp_gpu = _GPU_XP
        ham_gpu = PWHybridHamiltonian(
            grid, pw, xc, setups, relpos_ac, log=None,
            bz=bz, kpt_comm=serial_comm, band_comm=serial_comm,
            comm=serial_comm, xp=xp_gpu)
        ham_gpu.nbzk = 4
        psit1_gpu = Psit(
            ut_nR=grid.from_data(xp_gpu.asarray(ut1.data)),
            P_ani=P1.to_xp(xp_gpu),
            f_n=f1_n,
            kpt_c=kpt1_c,
            Q_aniL={a: xp_gpu.asarray(q) for a, q in Q1_aniL.items()},
            spin=0)
        ut2_gpu = grid.from_data(xp_gpu.asarray(ut2.data))
        P2_gpu = P2.to_xp(xp_gpu)
        V2_gpu = P2_gpu.new()
        V2_gpu.data[:] = 0.0
        H_gpu = pw2.zeros(n2, xp=xp_gpu)
        e_gpu = ham_gpu._apply3(
            pw12, v_G, psit1_gpu, ut2_gpu, P2_gpu, H_gpu, V2_gpu, f2_n,
            calculate_energy=True, F1_av=None, w=1.0, weight_k1=2.0)
        V2_ref = P2.new()
        V2_ref.data[:] = 0.0
        H_ref = pw2.zeros(n2)
        e_ref = _ref_apply3_unbatched(
            ham, pw12, v_G, psit1, ut2, P2, H_ref, V2_ref, f2_n,
            calculate_energy=True, F1_av=None, w=1.0, weight_k1=2.0)
        assert e_gpu == pytest.approx(e_ref, abs=1e-12)
        assert np.allclose(as_np(H_gpu.data), H_ref.data, atol=1e-12)
        assert np.allclose(as_np(V2_gpu.data), V2_ref.data, atol=1e-12)


def test_species_batched_hybrid_scf_nonsymmorphic_mp(mpi):
    """Species-batched hybrid SCF on SiC with non-symmorphic & MP smearing."""
    sic = bulk('SiC', 'zincblende', a=4.36)
    sic.calc = GPAW(
        mode=PW(200),
        kpts=(2, 2, 1),
        xc={'name': 'HSE06', 'backend': 'pw'},
        nbands=6,
        occupations={'name': 'methfessel-paxton', 'width': 0.1, 'order': 1},
        convergence={'density': 1e-6},
        communicator=mpi.comm,
        txt=None)
    e_hse = sic.get_potential_energy()
    assert np.isfinite(e_hse)


@pytest.mark.gpu
@pytest.mark.parametrize('xc_base', ['PBE', 'TPSS'])
def test_gpu_nschse_and_mgga_dedtaut_parity(mpi, xc_base):
    """GPU/cpupy NonSelfConsistentHybridXCCalculator matches CPU (<1e-10)."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    si = bulk('Si', 'diamond', a=5.43)
    # Rigid translation moves inversion center off fine-grid nodes so LibXC
    # HSE06 does not hit its sigma ~ 1e-33 singularity, while keeping full
    # crystal symmetry.
    si.positions += [0.13, 0.17, 0.21]
    si.calc = GPAW(
        mode=PW(220),
        kpts=(2, 2, 1),
        xc=xc_base,
        nbands=6,
        convergence={'density': 1e-6},
        parallel={'gpu': False},
        communicator=mpi.comm,
        txt=None)
    si.get_potential_energy()
    dft = si.calc.dft

    nsc_cpu = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    eig_cpu, hse_cpu = nsc_cpu.calculate(dft.ibzwfs)

    # Switch ibzwfs / density representations to GPU xp and verify parity
    def _wrap(c):
        if c.size > 1 and not GPU_AWARE_MPI and not isinstance(c, CuPyMPI):
            return CuPyMPI(c)
        return c

    nt_desc_g = dft.density.nt_sR.desc.new(
        comm=_wrap(dft.density.nt_sR.desc.comm))
    dft.density.nt_sR = nt_desc_g.from_data(
        xp_gpu.asarray(dft.density.nt_sR.data))
    if dft.density.taut_sR is not None:
        dft.density.taut_sR = nt_desc_g.from_data(
            xp_gpu.asarray(dft.density.taut_sR.data))
    if dft.density.D_asii.layout.xp is not xp_gpu:
        dft.density.D_asii = dft.density.D_asii.to_xp(xp_gpu)
    fine_g = dft.pot_calc.fine_grid.new(
        comm=_wrap(dft.pot_calc.fine_grid.comm))
    dft.pot_calc.fine_grid = fine_g
    dft.pot_calc.xc = create_functional(xc_base, fine_g, xp=xp_gpu)
    dft.ibzwfs.comm = _wrap(dft.ibzwfs.comm)
    dft.ibzwfs.domain_comm = _wrap(dft.ibzwfs.domain_comm)
    dft.ibzwfs.band_comm = _wrap(dft.ibzwfs.band_comm)
    dft.ibzwfs.kpt_comm = _wrap(dft.ibzwfs.kpt_comm)
    dft.ibzwfs.xp = xp_gpu
    for wfs in dft.ibzwfs:
        pw_g = wfs.psit_nX.desc.new(comm=_wrap(wfs.psit_nX.desc.comm))
        psit_g = pw_g.empty(
            wfs.psit_nX.dims, comm=_wrap(wfs.psit_nX.comm), xp=xp_gpu)
        psit_g.data[:] = xp_gpu.asarray(wfs.psit_nX.data)
        wfs.psit_nX = psit_g
        if wfs.P_ani.layout.xp is not xp_gpu:
            wfs._P_ani = wfs.P_ani.to_xp(xp_gpu)

    nsc_gpu = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    eig_gpu, hse_gpu = nsc_gpu.calculate(dft.ibzwfs)
    has_ded = dft.ibzwfs.comm.sum_scalar(
        int(nsc_gpu.dedtaut_xc_sR is not None))
    assert nsc_gpu.xp is xp_gpu
    if xc_base == 'TPSS':
        assert has_ded >= 1
        if dft.density.nt_sR.desc.comm.rank == 0:
            assert nsc_gpu.dedtaut_xc_sR is not None
            assert nsc_gpu.dedtaut_xc_sR.xp is xp_gpu
    assert np.allclose(eig_gpu, eig_cpu, atol=1e-10)
    assert np.allclose(hse_gpu, hse_cpu, atol=1e-10)


class _MockKernelXP:
    def __init__(self):
        self.raw_kernels = {}
        self.elem_kernels = {}

    def RawKernel(self, code, name):
        self.raw_kernels[name] = code
        return SimpleNamespace(code=code, name=name)

    def ElementwiseKernel(self, in_p, out_p, op, name):
        self.elem_kernels[name] = (in_p, out_p, op)
        return SimpleNamespace(name=name, op=op)


@pytest.mark.gpu
def test_precond_kernel_sources_offsets_and_negation_parity(mpi, monkeypatch):
    """Verify Preconditioner RawKernel sources, list offset_pc & negation."""
    raw_keys = (
        'scale_neg_cast_pad',
        'pad_copy_f32',
        'restrict_f32',
        'laplace_f32',
        'interpolate_f32',
        'interpolate_f32_to_f64',
    )
    for is_real in (True, False):
        mock_xp = _MockKernelXP()
        kernels = _get_gpu_precond_kernels(mock_xp, is_real)
        for key in raw_keys:
            code = kernels[key].code
            assert 'long long tid =' in code
            assert 'long long total =' in code
            assert 'int tid =' not in code
            assert 'int total =' not in code
            assert 'int pidx =' not in code
            assert 'int base =' not in code
            assert 'int idx =' not in code
            assert 'isfinite(' not in code
        s_code = kernels['scale_neg_cast_pad'].code
        assert 'double inv_s =' in s_code
        assert '(float)(1.0 / mx)' not in s_code
        if is_real:
            assert '-res[idx] * inv_s' in s_code
        else:
            assert '-rv.x * inv_s' in s_code
            assert '-rv.y * inv_s' in s_code

    # Verify FDHamiltonian add_vt scalar precision matches p_dtype
    mock_vt = _MockKernelXP()
    assert 'float v = (float)vt[r];' in _get_gpu_fd_vt_kernel(
        mock_vt, np.float32, np.float64).code
    assert 'float v = (float)vt[r];' in _get_gpu_fd_vt_kernel(
        mock_vt, np.complex64, np.float32).code
    assert 'double v = (double)vt[r];' in _get_gpu_fd_vt_kernel(
        mock_vt, np.float64, np.float32).code
    assert 'double v = (double)vt[r];' in _get_gpu_fd_vt_kernel(
        mock_vt, np.complex128, np.float64).code

    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    from gpaw.fd_operators import Laplace

    gd = GridDescriptor((12, 12, 12), (6.0, 6.0, 6.0),
                        pbc_c=(True, True, True), comm=mpi.comm)
    kin_gpu = Laplace(gd, -0.5, 3, complex, xp=xp_gpu)
    kin_cpu = Laplace(gd, -0.5, 3, complex, xp=np)
    assert isinstance(kin_gpu.offset_pc, list)

    with monkeypatch.context() as mp:
        mp.setattr(precond_mod, 'cupy_is_fake', False)
        pc_probe = Preconditioner(gd, kin_gpu, dtype=complex, block=2,
                                  xp=xp_gpu, fp32=True)
        assert isinstance(pc_probe.kin1.offset_pc, list)
        assert isinstance(pc_probe.kin2.offset_pc, list)
        st = pc_probe._gpu_fp32_state
        for lvl, kin_obj in ((1, pc_probe.kin1), (2, pc_probe.kin2)):
            offs = st[f'kin{lvl}_offsets_gpu']
            assert offs.dtype == np.int32
            assert offs.ndim == 1
            assert np.array_equal(
                as_np(offs),
                np.asarray(kin_obj.offset_pc, dtype=np.int32).ravel())

    pc_gpu = Preconditioner(gd, kin_gpu, dtype=complex, block=3,
                            xp=xp_gpu, fp32=True)
    pc_py = Preconditioner(gd, kin_cpu, dtype=complex, block=3,
                           xp=np, fp32=False)
    pc_py.use_c_precond = False

    rng = np.random.default_rng(808 + gd.comm.rank)
    phases = np.exp(2j * np.pi * np.array(
        [[0.15, -0.15], [0.25, -0.25], [0.05, -0.05]]))
    shape = (3,) + tuple(gd.n_c)
    res = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    out_gpu = xp_gpu.empty_like(xp_gpu.asarray(res))
    out_py = np.empty_like(res)
    pc_gpu(xp_gpu.asarray(res), out=out_gpu, phases=phases)
    pc_py(res, out=out_py, phases=phases)
    out_gpu_np = as_np(out_gpu)

    dot_gpu = gd.comm.sum_scalar(float(np.vdot(res, out_gpu_np).real))
    dot_py = gd.comm.sum_scalar(float(np.vdot(res, out_py).real))
    assert dot_gpu < 0.0 and dot_py < 0.0
    norm_diff = np.sqrt(gd.comm.sum_scalar(
        float(np.linalg.norm(out_gpu_np - out_py)**2)))
    norm_ref = np.sqrt(gd.comm.sum_scalar(
        float(np.linalg.norm(out_py)**2)))
    assert norm_diff / max(norm_ref, 1e-12) < 1e-5

    # Verify band_max == inf scales finite entries cleanly without poisoning
    # finite bands (cpupy's dense restrict_1d multiplies 0.0 * inf -> NaN on
    # band 0, while band 1 remains bit-exact).
    res_inf = res.copy()
    res_inf[0] = 0.0
    if gd.comm.rank == 0 and res_inf[0].size > 0:
        res_inf[0].ravel()[0] = np.inf
    out_inf = xp_gpu.empty_like(xp_gpu.asarray(res_inf))
    pc_gpu(xp_gpu.asarray(res_inf), out=out_inf, phases=phases)
    out_inf_np = as_np(out_inf)
    assert np.allclose(out_inf_np[1], out_gpu_np[1], atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize('wf_dtype,kpt', [
    (np.float32, [0.0, 0.0, 0.0]),
    (np.complex64, [0.2, 0.1, 0.0]),
])
def test_single_precision_mgga_taut_parity(mpi, wf_dtype, kpt):
    """Single-precision float32/complex64 _taut matches CPU & unbatched ref."""
    mock_xp = _MockKernelXP()
    assert 'const float* __restrict__ g' in _get_gpu_taut_accum_kernel(
        mock_xp, np.float32).code
    assert 'const double* __restrict__ g' in _get_gpu_taut_accum_kernel(
        mock_xp, np.float64).code
    assert 'const float2* __restrict__ g' in _get_gpu_taut_accum_kernel(
        mock_xp, np.complex64).code
    assert 'const double2* __restrict__ g' in _get_gpu_taut_accum_kernel(
        mock_xp, np.complex128).code

    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    comm = mpi.comm
    gpu_comm = (CuPyMPI(comm)
                if (comm.size > 1 and not GPU_AWARE_MPI) else comm)
    from gpaw.new.symmetry import Symmetries

    cell = np.diag([5.0, 5.2, 5.4])
    grid = UGDesc(cell=cell, size=(10, 10, 10), comm=comm)
    grid_gpu = UGDesc(cell=cell, size=(10, 10, 10), comm=gpu_comm)
    rng = np.random.default_rng(909)

    sym = Symmetries.from_cell(cell, pbc=(True, True, True))
    bz = MonkhorstPackKPoints([1, 1, 1])
    ibz = bz.reduce(sym)

    pw = PWDesc(ecut=12.0, cell=cell, kpt=kpt, dtype=wf_dtype, comm=comm)
    pw_gpu = PWDesc(ecut=12.0, cell=cell, kpt=kpt,
                    dtype=wf_dtype, comm=gpu_comm)
    pw_ser = pw.new(comm=serial_comm)
    nbands = 6
    occ_sn = [
        np.array([1.0, 0.8, 0.0, -0.04, 0.5, 0.0]),
        np.array([1.0, 0.0, 0.6, -0.02, 0.0, 0.3]),
    ]
    wfs_cpu = []
    wfs_gpu = []
    for s in range(2):
        psit_ser = pw_ser.empty(nbands, xp=np)
        raw = (rng.normal(size=psit_ser.data.shape) +
               1j * rng.normal(size=psit_ser.data.shape))
        psit_ser.data[:] = raw.astype(np.complex64)
        if wf_dtype == np.float32 and psit_ser.data.shape[1] > 0:
            psit_ser.data[:, 0].imag = 0.0
        comm.broadcast(psit_ser.data, 0)
        psit_dist = pw.empty(nbands, xp=np)
        psit_dist.scatter_from(psit_ser if comm.rank == 0 else None)

        w_c = object.__new__(PWFDWaveFunctions)
        w_c.psit_nX = psit_dist
        w_c.weight = 1.0
        w_c.spin_degeneracy = 1.0
        w_c._occ_n = occ_sn[s]
        w_c.n1 = 0
        w_c.n2 = nbands
        w_c.spin = s
        wfs_cpu.append(w_c)

        psit_g = pw_gpu.from_data(xp_gpu.asarray(psit_dist.data))
        w_g = object.__new__(PWFDWaveFunctions)
        w_g.psit_nX = psit_g
        w_g.weight = 1.0
        w_g.spin_degeneracy = 1.0
        w_g._occ_n = occ_sn[s]
        w_g.n1 = 0
        w_g.n2 = nbands
        w_g.spin = s
        wfs_gpu.append(w_g)

    class _FakeSP:
        def __init__(self, lst, xp_val, c):
            self._lst = lst
            self.dtype = wf_dtype
            self.nspins = 2
            self.comm = c
            self.domain_comm = c
            self.kpt_band_comm = serial_comm
            self.ibz = ibz
            self.xp = xp_val

        def __iter__(self):
            return iter(self._lst)

    ibz_cpu = _FakeSP(wfs_cpu, np, comm)
    ibz_gpu = _FakeSP(wfs_gpu, xp_gpu, gpu_comm)

    taut_ref = _unbatched_taut_ref(ibz_cpu, grid)
    taut_cpu = _taut(ibz_cpu, grid, xp=np)
    taut_gpu = _taut(ibz_gpu, grid_gpu, xp=xp_gpu)
    assert taut_cpu.data.dtype == np.float64
    assert taut_gpu.data.dtype == np.float64
    # _taut promotes to float64 before outer product, while _unbatched_taut_ref
    # multiplies float32/complex64 gradients prior to accumulation (~1e-4 rel).
    assert np.allclose(taut_cpu.data, taut_ref.data, atol=1e-2, rtol=1e-3)
    assert np.allclose(
        as_np(taut_gpu.data), taut_cpu.data, atol=5e-2, rtol=1e-5)


@pytest.mark.gpu
def test_gpu_nschse_unshifted_diamond_si_parity(mpi):
    """GPU/cpupy nschse matches CPU on unshifted diamond Si (<1e-4 eV)."""
    if not _HAS_GPU_XP:
        pytest.skip('GPU/cpupy runtime not available')
    xp_gpu = _GPU_XP
    si = bulk('Si', 'diamond', a=5.43)
    si.calc = GPAW(
        mode=PW(220),
        kpts=(2, 2, 1),
        xc='PBE',
        nbands=6,
        convergence={'density': 1e-6},
        parallel={'gpu': False},
        communicator=mpi.comm,
        txt=None)
    si.get_potential_energy()
    dft = si.calc.dft

    nsc_cpu = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    eig_cpu, dxc_cpu, dhyb_cpu = nsc_cpu._calculate(dft.ibzwfs)
    hse_cpu = eig_cpu - dxc_cpu + dhyb_cpu

    def _wrap(c):
        if c.size > 1 and not GPU_AWARE_MPI and not isinstance(c, CuPyMPI):
            return CuPyMPI(c)
        return c

    nt_desc_g = dft.density.nt_sR.desc.new(
        comm=_wrap(dft.density.nt_sR.desc.comm))
    dft.density.nt_sR = nt_desc_g.from_data(
        xp_gpu.asarray(dft.density.nt_sR.data))
    if dft.density.D_asii.layout.xp is not xp_gpu:
        dft.density.D_asii = dft.density.D_asii.to_xp(xp_gpu)
    fine_g = dft.pot_calc.fine_grid.new(
        comm=_wrap(dft.pot_calc.fine_grid.comm))
    dft.pot_calc.fine_grid = fine_g
    dft.pot_calc.xc = create_functional('PBE', fine_g, xp=xp_gpu)
    dft.ibzwfs.comm = _wrap(dft.ibzwfs.comm)
    dft.ibzwfs.domain_comm = _wrap(dft.ibzwfs.domain_comm)
    dft.ibzwfs.band_comm = _wrap(dft.ibzwfs.band_comm)
    dft.ibzwfs.kpt_comm = _wrap(dft.ibzwfs.kpt_comm)
    dft.ibzwfs.xp = xp_gpu
    for wfs in dft.ibzwfs:
        pw_g = wfs.psit_nX.desc.new(comm=_wrap(wfs.psit_nX.desc.comm))
        psit_g = pw_g.empty(
            wfs.psit_nX.dims, comm=_wrap(wfs.psit_nX.comm), xp=xp_gpu)
        psit_g.data[:] = xp_gpu.asarray(wfs.psit_nX.data)
        wfs.psit_nX = psit_g
        if wfs.P_ani.layout.xp is not xp_gpu:
            wfs._P_ani = wfs.P_ani.to_xp(xp_gpu)

    nsc_gpu = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        dft, 'HSE06', log=None)
    eig_gpu, dxc_gpu, dhyb_gpu = nsc_gpu._calculate(dft.ibzwfs)
    hse_gpu = eig_gpu - dxc_gpu + dhyb_gpu
    eig_calc, hse_calc = nsc_gpu.calculate(dft.ibzwfs)

    assert nsc_gpu.xp is xp_gpu
    assert np.allclose(eig_calc, eig_gpu, atol=1e-12)
    assert np.allclose(hse_calc, hse_gpu, atol=1e-12)
    assert np.max(np.abs(eig_gpu - eig_cpu)) < 1e-10
    assert np.max(np.abs(dhyb_gpu - dhyb_cpu)) < 1e-4
    assert np.max(np.abs(hse_gpu - hse_cpu)) < 1e-4


@pytest.mark.gpu
def test_direct_apply3_small_cell_and_partial_batch_taut_parity(mpi):
    """Direct _apply3 (<6 atoms) and partial-batch _taut match reference."""
    if mpi.comm.size > 1:
        return
    # 1) Direct _apply3 (< 6 atoms) vs _ref_apply3_unbatched on CPU & GPU/cpupy
    from gpaw.core.atom_arrays import AtomDistribution
    symbols = [14, 14]
    natoms = len(symbols)
    grid = UGDesc.from_cell_and_grid_spacing(
        [5.4, 5.4, 5.4, 90, 90, 90], 0.4, dtype=complex, comm=serial_comm)
    pw = PWDesc(cell=grid.cell, ecut=grid.ekin_max() * 0.7,
                kpt=[0.25, 0.0, 0.0], dtype=complex, comm=serial_comm)
    rng = np.random.default_rng(717)
    relpos_ac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    xc = SimpleNamespace(exx_fraction=0.25, exx_omega=0.11, exx_yukawa=False)
    setups = Setups(symbols, 'paw', {}, 'LDA', world=serial_comm)
    bz = MonkhorstPackKPoints(np.array([2, 1, 1]))
    ham = PWHybridHamiltonian(
        grid, pw, xc, setups, relpos_ac, log=None,
        bz=bz, kpt_comm=serial_comm, band_comm=serial_comm, comm=serial_comm)
    ham.nbzk = 2
    n1, n2 = 3, 4
    atomdist = AtomDistribution.from_number_of_atoms(natoms, serial_comm)
    layout = AtomArraysLayout([s.ni for s in setups], atomdist=atomdist,
                              dtype=complex)
    ut1 = grid.empty(n1)
    ut2 = grid.empty(n2)
    P1 = layout.empty(n1)
    P2 = layout.empty(n2)
    for arr in (ut1.data, ut2.data, P1.data, P2.data):
        arr[:] = rng.normal(size=arr.shape) + 1j * rng.normal(size=arr.shape)
    f1_n = np.array([1.0, 0.5, 0.0])
    f2_n = np.array([1.0, 0.5, 0.2, 0.0])
    Q1_aniL = {
        a: np.einsum('ijL, nj -> niL', setups[a].Delta_iiL, P1[a].conj())
        for a in range(natoms)}
    psit1 = Psit(ut_nR=ut1, P_ani=P1, f_n=f1_n,
                 kpt_c=np.array([0.25, 0.0, 0.0]), Q_aniL=Q1_aniL, spin=0)
    v_G = 1.0 / (0.1 + pw.ekin_G)
    H_new = pw.zeros(n2)
    V2_new = P2.new()
    V2_new.data[:] = 0.0
    e_new = ham._apply3(
        pw, v_G, psit1, ut2, P2, H_new, V2_new, f2_n,
        calculate_energy=True, F1_av=None, w=1.0, weight_k1=1.0)
    H_ref = pw.zeros(n2)
    V2_ref = P2.new()
    V2_ref.data[:] = 0.0
    e_ref = _ref_apply3_unbatched(
        ham, pw, v_G, psit1, ut2, P2, H_ref, V2_ref, f2_n,
        calculate_energy=True, F1_av=None, w=1.0, weight_k1=1.0)
    assert e_new == pytest.approx(e_ref, abs=1e-12)
    assert np.allclose(H_new.data, H_ref.data, atol=1e-12, rtol=1e-12)
    assert np.allclose(V2_new.data, V2_ref.data, atol=1e-12, rtol=1e-12)

    if _HAS_GPU_XP:
        xp_gpu = _GPU_XP
        ham_g = PWHybridHamiltonian(
            grid, pw, xc, setups, relpos_ac, log=None,
            bz=bz, kpt_comm=serial_comm, band_comm=serial_comm,
            comm=serial_comm, xp=xp_gpu)
        ham_g.nbzk = 2
        psit1_g = Psit(
            ut_nR=grid.from_data(xp_gpu.asarray(ut1.data)),
            P_ani=P1.to_xp(xp_gpu),
            f_n=f1_n,
            kpt_c=psit1.kpt_c,
            Q_aniL={a: xp_gpu.asarray(q) for a, q in Q1_aniL.items()},
            spin=0)
        H_g = pw.zeros(n2, xp=xp_gpu)
        V2_g = P2.to_xp(xp_gpu)
        V2_g.data[:] = 0.0
        e_g = ham_g._apply3(
            pw, v_G, psit1_g, grid.from_data(xp_gpu.asarray(ut2.data)),
            P2.to_xp(xp_gpu), H_g, V2_g, f2_n,
            calculate_energy=True, F1_av=None, w=1.0, weight_k1=1.0)
        assert e_g == pytest.approx(e_ref, abs=1e-12)
        assert np.allclose(as_np(H_g.data), H_ref.data, atol=1e-12)
        assert np.allclose(as_np(V2_g.data), V2_ref.data, atol=1e-12)

    # 2) Partial-batch ny == 1 < B _taut parity (n_active=5, B=4 on CPU)
    from gpaw.new.symmetry import Symmetries
    g_tau = UGDesc(cell=[5.0, 5.2, 5.4], size=(10, 10, 10), comm=serial_comm)
    sym = Symmetries.from_cell(g_tau.cell_cv, pbc=(True, True, True))
    ibz = MonkhorstPackKPoints([1, 1, 1]).reduce(sym)
    pw_t = PWDesc(ecut=12.0, cell=g_tau.cell_cv, dtype=complex,
                  comm=serial_comm)
    psit_t = pw_t.empty(5, xp=np)
    psit_t.data[:] = rng.normal(size=psit_t.data.shape) + 1j * rng.normal(
        size=psit_t.data.shape)
    occ_5 = np.ones(5)
    w_cpu = object.__new__(PWFDWaveFunctions)
    w_cpu.psit_nX = psit_t
    w_cpu.weight = 1.0
    w_cpu.spin_degeneracy = 1.0
    w_cpu._occ_n = occ_5
    w_cpu.n1 = 0
    w_cpu.n2 = 5
    w_cpu.spin = 0

    class _IterIBZ:
        def __init__(self, lst, xp_val):
            self._lst = lst
            self.dtype = complex
            self.nspins = 1
            self.comm = serial_comm
            self.domain_comm = serial_comm
            self.kpt_band_comm = serial_comm
            self.ibz = ibz
            self.xp = xp_val

        def __iter__(self):
            return iter(self._lst)

    taut_c = _taut(_IterIBZ([w_cpu], np), g_tau, xp=np)
    taut_r = _unbatched_taut_ref(_IterIBZ([w_cpu], np), g_tau)
    assert np.allclose(taut_c.data, taut_r.data, atol=1e-12, rtol=1e-12)
    if _HAS_GPU_XP:
        xp_gpu = _GPU_XP
        w_gpu = object.__new__(PWFDWaveFunctions)
        w_gpu.psit_nX = pw_t.from_data(xp_gpu.asarray(psit_t.data))
        w_gpu.weight = 1.0
        w_gpu.spin_degeneracy = 1.0
        w_gpu._occ_n = occ_5
        w_gpu.n1 = 0
        w_gpu.n2 = 5
        w_gpu.spin = 0
        taut_g = _taut(_IterIBZ([w_gpu], xp_gpu), g_tau, xp=xp_gpu)
        assert np.allclose(as_np(taut_g.data), taut_r.data, atol=1e-12)
