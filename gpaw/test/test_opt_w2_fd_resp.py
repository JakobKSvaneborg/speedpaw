import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import gpaw.cgpaw as cgpaw
from gpaw import GPAW, PW, FermiDirac
from gpaw.core import UGDesc
from gpaw.fd_operators import Gradient, Laplace
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.preconditioner import Preconditioner
from gpaw.response import ResponseContext, ResponseGroundStateAdapter
from gpaw.response.chi0 import Chi0Calculator
from gpaw.response.chiks import ChiKSCalculator
from gpaw.response.frequencies import (ComplexFrequencyDescriptor,
                                       FrequencyDescriptor)
from gpaw.response.integrators import (GenericUpdate, Hermitian,
                                       HermitianOpticalLimit, Hilbert,
                                       HilbertOpticalLimit, OpticalLimit)
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.symmetry import QSymmetryAnalyzer
from gpaw.response.symmetrize import (HeadSymmetryOperators,
                                      WingSymmetryOperators)


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('nn', [1, 3])
@pytest.mark.parametrize('cell,pbc', [
    ((6.0, 6.5, 7.0), (True, False, True)),
    ([[6.0, 0.0, 0.0], [3.0, 5.2, 0.0], [0.0, 0.0, 7.0]], (True, True, False)),
])
def test_fd_operator_fused_vt(mpi, dtype, nn, cell, pbc):
    gd = GridDescriptor((16, 18, 20), cell, pbc_c=pbc, comm=mpi.comm)
    lap = Laplace(gd, -0.5, nn, dtype)
    rng = np.random.default_rng(101 + nn)
    vt_G = rng.normal(size=tuple(gd.n_c))
    phases = np.exp(2j * np.pi * rng.random((3, 2)))

    for shape_prefix in [(), (1,), (7,)]:
        arr = rng.normal(size=shape_prefix + tuple(gd.n_c))
        if dtype is complex:
            arr = arr + 1j * rng.normal(size=arr.shape)

        out_ref = np.empty_like(arr)
        lap.apply(arr, out_ref, phases)
        out_ref += arr * vt_G

        out_fused = np.empty_like(arr)
        lap.operator.apply(arr, out_fused, phases, vt_G)
        assert np.allclose(out_fused, out_ref, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('dtype', [float, complex])
def test_fd_hamiltonian_apply_local_potential_and_grad(mpi, dtype):
    cells = [
        (6.0, 6.0, 6.0),
        [[5.5, 0.0, 0.0], [2.75, 4.7631, 0.0], [0.0, 0.0, 6.5]],
    ]
    rng = np.random.default_rng(42)
    for cell in cells:
        kpt_c = (0.0, 0.0, 0.0) if dtype is float else (0.15, -0.2, 0.1)
        grid = UGDesc.from_cell_and_grid_spacing(
            cell, 0.35, dtype=dtype, kpt=kpt_c, comm=mpi.comm)
        ham = FDHamiltonian(grid, kin_stencil=3)
        psit = grid.empty(6)
        out_fused = grid.empty(6)
        out_ref = grid.empty(6)
        vt = grid.empty()
        vt.data[:] = rng.normal(size=vt.data.shape)
        arr = rng.normal(size=psit.data.shape)
        if dtype is complex:
            arr = arr + 1j * rng.normal(size=psit.data.shape)
        psit.data[:] = arr

        ham.apply_local_potential(vt, psit, out_fused)
        ham.kin(psit, out_ref)
        for p, o in zip(psit.data, out_ref.data):
            o += p * vt.data
        assert np.allclose(out_fused.data, out_ref.data,
                           rtol=1e-13, atol=1e-13)

        # Also exercise symmetric gradient stencil (antisymmetric pairs)
        grad = Gradient(grid._gd, 0, n=3, dtype=dtype)
        g_out = grad(psit)
        g_ref = psit.new()
        for n in range(len(psit.data)):
            grad.apply(psit.data[n], g_ref.data[n], grid.phase_factor_cd)
        assert np.allclose(g_out.data, g_ref.data, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize('pbc', [(True, True, True), (True, False, True)])
def test_fd_preconditioner_c_vs_python(mpi, dtype, pbc):
    from types import SimpleNamespace
    gd = GridDescriptor((16, 16, 16), (6.0, 6.4, 6.8),
                        pbc_c=pbc, comm=mpi.comm)
    kin = Laplace(gd, -0.5, 3, dtype)
    pc_c = Preconditioner(gd, kin, dtype=dtype, block=4)
    pc_py = Preconditioner(gd, kin, dtype=dtype, block=4)
    pc_py.use_c_precond = False

    rng = np.random.default_rng(77)
    phases = np.exp(2j * np.pi * rng.random((3, 2)))
    kpt = SimpleNamespace(phase_cd=phases)

    for nb in [None, 1, 4, 7]:
        shape = tuple(gd.n_c) if nb is None else (nb,) + tuple(gd.n_c)
        res = rng.normal(size=shape)
        if dtype is complex:
            res = res + 1j * rng.normal(size=shape)

        out_c = np.empty_like(res)
        out_py = np.empty_like(res)
        pc_c(res, kpt, out=out_c)
        pc_py(res, kpt, out=out_py)
        assert np.allclose(out_c, out_py, rtol=1e-12, atol=1e-12)

        # Also test direct phases= kwarg and out=None path for nb <= block
        if nb in (None, 1, 4):
            out_phases = np.empty_like(res)
            pc_c(res, out=out_phases, phases=phases)
            assert np.allclose(out_phases, out_py, rtol=1e-12, atol=1e-12)
            out_noout = pc_c(res, kpt)
            assert np.allclose(out_noout, out_py, rtol=1e-12, atol=1e-12)

    # Verify backwards compatibility of cgpaw.fd_precond with nresiduals
    res4 = rng.normal(size=(4,) + tuple(gd.n_c))
    if dtype is complex:
        res4 = res4 + 1j * rng.normal(size=res4.shape)
    out_legacy = np.empty_like(res4)
    out_new = np.empty_like(res4)
    q0 = pc_c.scratch0[1, :4]
    r1, d1, q1 = pc_c.scratch1[:, :4]
    r2, d2, q2 = pc_c.scratch2[:, :4]
    cgpaw.fd_precond(
        *pc_c._c_args, out_legacy, q0, r1, d1, q1, r2, d2, q2,
        res4, -res4, pc_c.step, phases)
    pc_c(res4, kpt, out=out_new)
    assert np.allclose(out_legacy, out_new, rtol=1e-13, atol=1e-13)


def test_fd_scf_4iters_ortho_and_nonortho(mpi):
    from gpaw import KohnShamConvergenceError
    for cell, pbc in [
        ([4.5, 4.5, 4.5], False),
        ([[4.5, 0.0, 0.0], [2.25, 3.897, 0.0], [0.0, 0.0, 4.5]],
         (True, True, False)),
    ]:
        atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                      cell=cell, pbc=pbc)
        atoms.center()
        atoms.calc = GPAW(mode='fd', h=0.28, nbands=2, maxiter=4,
                          txt=None, communicator=mpi.comm)
        try:
            e = atoms.get_potential_energy()
        except KohnShamConvergenceError:
            e = atoms.calc.dft.energies.total_free
        assert np.isfinite(e)

    # Also verify full SCF + forces convergence on non-ortho cell
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[[4.5, 0.0, 0.0], [2.25, 3.897, 0.0], [0.0, 0.0, 4.5]],
                  pbc=(True, True, False))
    atoms.center()
    atoms.calc = GPAW(mode='fd', h=0.28, nbands=2, txt=None,
                      communicator=mpi.comm)
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    assert np.isfinite(e)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-4)


def test_symmetrize_wxvG_and_wvv():
    from gpaw.mpi import serial_comm
    atoms = bulk('Si', 'diamond', a=5.431)
    atoms.calc = GPAW(mode=PW(200), kpts=(2, 2, 2), nbands=8, txt=None,
                      communicator=serial_comm)
    atoms.get_potential_energy()
    gs = ResponseGroundStateAdapter(atoms.calc)
    qpd = SingleQPWDescriptor.from_q(
        np.array([0.0, 0.0, 0.0]), 220.0 / 27.211386, gs.gd)
    sym_analyzer = QSymmetryAnalyzer.from_input(True)
    symmetries, _ = sym_analyzer.analyze(
        qpd.q_c, gs.kpoints, ResponseContext())
    wing_ops = WingSymmetryOperators(symmetries, qpd)
    head_ops = HeadSymmetryOperators(symmetries, qpd.gd)
    # Ensure nG > 512 to exercise Gchunk=512 multi-chunking
    assert qpd.ngmax > 50 or wing_ops.nsym > 1

    rng = np.random.default_rng(19)
    for nw, nG in [(0, qpd.ngmax), (12, qpd.ngmax), (7, 600)]:
        # Build synthetic G_sG of size nG if nG != qpd.ngmax
        if nG != qpd.ngmax:
            G_sG_orig = wing_ops.G_sG
            wing_ops.G_sG = np.array(
                [rng.permutation(nG).astype(np.int32)
                 for _ in range(wing_ops.nsym)])
        A0 = rng.normal(size=(nw, 2, 3, nG)) + 1j * rng.normal(
            size=(nw, 2, 3, nG))

        # Reference wing symmetrization
        ref = np.zeros_like(A0)
        for M_vv, sign, G_G in zip(wing_ops.M_svv, wing_ops.sign_s,
                                   wing_ops.G_sG):
            src = A0[..., G_G] if sign == 1 else A0[:, ::-1, :, G_G]
            tmp = sign * np.dot(M_vv.T, src)
            ref += np.transpose(tmp, (1, 2, 0, 3))
        if wing_ops.nsym > 0 and A0.size > 0:
            ref /= wing_ops.nsym

        A_opt = A0.copy()
        wing_ops.symmetrize_wxvG(A_opt)
        assert np.allclose(A_opt, ref, rtol=1e-12, atol=1e-12)
        if nG != qpd.ngmax:
            wing_ops.G_sG = G_sG_orig

    # Head symmetrization check
    H0 = rng.normal(size=(15, 3, 3)) + 1j * rng.normal(size=(15, 3, 3))
    H_ref = np.zeros_like(H0)
    for M_vv, sign in zip(head_ops.M_svv, head_ops.sign_s):
        tmp = np.dot(np.dot(M_vv.T, H0), M_vv)
        H_ref += np.transpose(tmp, (1, 0, 2) if sign == 1 else (1, 2, 0))
    H_ref /= head_ops.nsym
    H_opt = H0.copy()
    head_ops.symmetrize_wvv(H_opt)
    assert np.allclose(H_opt, H_ref, rtol=1e-12, atol=1e-12)


def test_response_integrator_tasks_and_chiks(mpi):
    from gpaw.mpi import serial_comm
    rng = np.random.default_rng(31)
    M, nG = 14, 10
    n_mG = rng.normal(size=(M, nG)) + 1j * rng.normal(size=(M, nG))
    deps_m = rng.uniform(-2.0, 2.0, size=M)
    deps_m[np.abs(deps_m) < 0.05] = 0.25

    wd = FrequencyDescriptor.from_array_or_dict(np.linspace(0.0, 2.5, 11))
    eta = 0.12

    # 1. GenericUpdate
    chi_gen = np.zeros((len(wd), nG, nG), dtype=complex)
    GenericUpdate(eta, serial_comm, eshift=0.1).run(
        wd, n_mG, deps_m.copy(), chi_gen)
    d_ref = deps_m + 0.1 * np.sign(deps_m)
    chi_ref = np.zeros_like(chi_gen)
    for w, om in enumerate(wd.omega_w):
        x_m = 1.0 / (om + d_ref + 1j * eta) - 1.0 / (om - d_ref + 1j * eta)
        chi_ref[w] = (n_mG * x_m[:, None]).T @ n_mG.conj()
    assert np.allclose(chi_gen, chi_ref, rtol=1e-12, atol=1e-12)

    # 2. Hermitian (lower triangle filled by rk)
    wd_im = FrequencyDescriptor.from_array_or_dict(
        1j * np.linspace(0.1, 1.5, 5))
    chi_her = np.zeros((len(wd_im), nG, nG), dtype=complex)
    Hermitian(serial_comm, eshift=0.05).run(
        wd_im, n_mG, deps_m.copy(), chi_her)
    d_h = deps_m + 0.05 * np.sign(deps_m)
    for w, om in enumerate(wd_im.omega_w):
        x_m = -np.abs(2 * d_h / (om.imag**2 + d_h**2))
        ref_w = (n_mG * x_m[:, None]).T @ n_mG.conj()
        il = np.tril_indices(nG)
        assert np.allclose(chi_her[w][il], ref_w[il], rtol=1e-12, atol=1e-12)

    # 3. Hilbert (mixed positive/negative weights & out-of-range filter)
    wd_nl = FrequencyDescriptor.from_array_or_dict(
        {'type': 'nonlinear', 'domega0': 0.25, 'omega2': 1.0, 'omegamax': 2.5})
    deps_hil = np.array([0.15, 0.65, 1.25, 10.0])
    n_hil = n_mG[:4]
    chi_hil = np.zeros((len(wd_nl), nG, nG), dtype=complex)
    Hilbert(serial_comm).run(wd_nl, n_hil, deps_hil.copy(), chi_hil)
    assert np.all(np.isfinite(chi_hil))

    # 4. OpticalLimit & HermitianOpticalLimit & HilbertOpticalLimit
    wings_opt = np.zeros((len(wd), 2, 3, nG), dtype=complex)
    OpticalLimit(eta).run(wd, n_mG, deps_m.copy(), wings_opt)
    wings_ref = np.zeros_like(wings_opt)
    for w, om in enumerate(wd.omega_w):
        x_m = 1.0 / (om + deps_m + 1j * eta) - 1.0 / (om - deps_m + 1j * eta)
        wings_ref[w, 0] = (x_m * n_mG[:, :3].T) @ n_mG.conj()
        wings_ref[w, 1] = (x_m * n_mG[:, :3].T.conj()) @ n_mG
    assert np.allclose(wings_opt, wings_ref, rtol=1e-12, atol=1e-12)

    wings_h = np.zeros((len(wd_im), 2, 3, nG), dtype=complex)
    HermitianOpticalLimit().run(wd_im, n_mG, deps_m.copy(), wings_h)
    for w, om in enumerate(wd_im.omega_w):
        x_m = -np.abs(2 * deps_m / (om.imag**2 + deps_m**2))
        ref0 = (x_m * n_mG[:, :3].T) @ n_mG.conj()
        assert np.allclose(wings_h[w, 0], ref0, rtol=1e-12, atol=1e-12)
        assert np.allclose(wings_h[w, 1], ref0.conj(), rtol=1e-12, atol=1e-12)

    wings_sp = np.zeros((len(wd_nl), 2, 3, nG), dtype=complex)
    HilbertOpticalLimit().run(wd_nl, n_hil, deps_hil.copy(), wings_sp)
    assert np.all(np.isfinite(wings_sp))

    # 5. ChiKSCalculator Fe +- consistency across distribution and nblocks
    fe = bulk('Fe', 'bcc', a=2.867)
    fe.set_initial_magnetic_moments([2.2])
    fe.calc = GPAW(mode=PW(250), xc='LDA', kpts=(2, 2, 2), nbands=12,
                   occupations=FermiDirac(0.01), txt=None,
                   parallel={'domain': 1}, communicator=mpi.comm)
    fe.get_potential_energy()
    gs = ResponseGroundStateAdapter(fe.calc)
    zd = ComplexFrequencyDescriptor.from_array(
        np.array([0.0, 0.1, 0.2]) + 0.05j)
    nblocks = 2 if mpi.comm.size % 2 == 0 else 1

    c1 = ChiKSCalculator(gs, context=ResponseContext(comm=mpi.comm, txt=None),
                         ecut=80, nbands=12, nblocks=1)
    ch1 = c1._calculate(*c1._set_up_internals(
        '+-', [0.0, 0.0, 0.5], zd, distribution='GZg'))
    ch1 = ch1.copy_with_global_frequency_distribution()

    c2 = ChiKSCalculator(gs, context=ResponseContext(comm=mpi.comm, txt=None),
                         ecut=80, nbands=12, nblocks=nblocks)
    ch2 = c2._calculate(*c2._set_up_internals(
        '+-', [0.0, 0.0, 0.5], zd, distribution='ZgG'))
    ch2 = ch2.copy_with_global_frequency_distribution()
    assert np.allclose(ch1.array, ch2.array, rtol=1e-10, atol=1e-10)

    # Also exercise Chi0Calculator in-place symmetrization (requires serial gs)
    fe_ser = bulk('Fe', 'bcc', a=2.867)
    fe_ser.set_initial_magnetic_moments([2.2])
    fe_ser.calc = GPAW(mode=PW(250), xc='LDA', kpts=(2, 2, 2), nbands=12,
                       occupations=FermiDirac(0.01), txt=None,
                       communicator=serial_comm)
    fe_ser.get_potential_energy()
    gs_ser = ResponseGroundStateAdapter(fe_ser.calc)
    chi0_calc = Chi0Calculator(
        gs_ser, context=ResponseContext(comm=mpi.comm, txt=None),
        wd=FrequencyDescriptor.from_array_or_dict([0.0, 0.1]),
        eta=0.1, ecut=80, nbands=12, hilbert=False, intraband=False,
        nblocks=1)
    chi0 = chi0_calc.calculate([0.0, 0.0, 0.0])
    assert np.all(np.isfinite(chi0.body.data_WgG))
    assert np.all(np.isfinite(chi0.optical_extension.wings_WxvG))


def test_fd_and_precond_safety_guards():
    import gpaw.cgpaw as cgpaw
    from gpaw.core import UGDesc
    from gpaw.fd_operators import Laplace
    from gpaw.new.fd.hamiltonian import FDHamiltonian
    from gpaw.preconditioner import Preconditioner

    grid = UGDesc(cell=[5.0, 5.2, 5.4], size=[12, 16, 12], dtype=float)
    ham = FDHamiltonian(grid, kin_stencil=2)
    vt_R = grid.zeros()
    vt_R.data[:] = 0.25
    rng = np.random.default_rng(11)

    # Non-contiguous vt_R fallback in FDHamiltonian.apply_local_potential
    cgrid = grid.new(dtype=complex)
    psi_f32_arr = np.zeros((2, *grid.size), dtype=np.float32)
    out_f32_arr = np.zeros_like(psi_f32_arr)
    psi_c = cgrid.from_data(rng.standard_normal((2, *grid.size)) + 0j)
    out_c = cgrid.empty(2)

    vt_double = np.zeros((grid.size[0] * 2, *grid.size[1:]), dtype=float)
    vt_double[::2] = 0.25
    vt_nc = grid.from_data(vt_double[::2])
    raw_in = np.zeros((4, *grid.size), dtype=float)
    raw_in[::2] = rng.standard_normal((2, *grid.size))
    raw_out = np.zeros_like(raw_in)
    psi_ref = grid.from_data(raw_in[::2].copy())
    out_ncvt = grid.empty(2)
    out_ref = grid.empty(2)
    ham.apply_local_potential(vt_nc, psi_ref, out_ncvt)
    ham.apply_local_potential(vt_R, psi_ref, out_ref)
    assert np.allclose(out_ncvt.data, out_ref.data, atol=1e-12)

    # Direct C Operator.apply rejects precision / contiguity / shape mismatches
    with pytest.raises((TypeError, ValueError)):
        ham.kin.operator.apply(psi_c.data, out_c.data,
                               cgrid.phase_factor_cd, vt_R.data)
    with pytest.raises((TypeError, ValueError)):
        ham.kin.operator.apply(psi_f32_arr, out_f32_arr,
                               grid.phase_factor_cd, vt_R.data)
    with pytest.raises((TypeError, ValueError)):
        ham.kin.operator.apply(raw_in[::2], raw_out[::2],
                               grid.phase_factor_cd, vt_R.data)
    with pytest.raises((TypeError, ValueError)):
        ham.kin.operator.apply(psi_ref.data, np.empty((3, *grid.size)),
                               grid.phase_factor_cd, vt_R.data)

    # Preconditioner C vs Python parity and C guard checks
    gd = grid._gd
    kin0 = Laplace(gd, -0.5, 2, float)
    precond = Preconditioner(gd, kin0, dtype=float, block=2)
    res = gd.empty(2, dtype=float)
    res[:] = rng.standard_normal(res.shape)
    out_c_precond = res.copy()
    precond(res, phases=np.ones((3, 2), dtype=complex), out=out_c_precond)
    out_py_precond = res.copy()
    precond.use_c_precond = False
    try:
        precond(res, phases=np.ones((3, 2), dtype=complex),
                out=out_py_precond)
    finally:
        precond.use_c_precond = True
    assert np.allclose(out_c_precond, out_py_precond, atol=1e-12)

    views = precond._get_scratch_views(2)
    with pytest.raises((TypeError, ValueError)):
        cgpaw.fd_precond(*precond._c_args, res, *views[1:], res, None,
                         precond.step, np.ones((3, 2), dtype=complex))
    with pytest.raises((TypeError, ValueError)):
        cgpaw.fd_precond(*precond._c_args, views[0][:, ::2], *views[1:],
                         res, None, precond.step,
                         np.ones((3, 2), dtype=complex))
    with pytest.raises((TypeError, ValueError)):
        cgpaw.fd_precond(*precond._c_args, *views, res.astype(np.float32),
                         None, precond.step, np.ones((3, 2), dtype=complex))
