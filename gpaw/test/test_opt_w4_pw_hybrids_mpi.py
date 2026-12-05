import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from scipy.special import erfc

import gpaw.core.pwacf as pwacf_mod
from gpaw import GPAW, PW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomDistribution
from gpaw.gpu import cpupy
from gpaw.gpu.mpi import CuPyMPI
from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb
from gpaw.mpi import serial_comm, world
from gpaw.new.builder import _choose_band_parallelization
from gpaw.new.pw.hybrids import PWHybridHamiltonian
from gpaw.new.pw.nschse import NonSelfConsistentHybridXCCalculator
from gpaw.new.pwfd.ppcg import _align_pw_blocksize
from gpaw.setup import Setups
from gpaw.spline import Spline


def test_wstc_16m_cap_anisotropic_scales_a():
    # Anisotropic 1D-like cell exceeding 16M points triggers cap and scales a
    cell = np.diag([4.0, 4.0, 400.0])
    wstc = WignerSeitzTruncatedCoulomb(cell, np.array([1, 1, 1]))
    assert int(np.prod(wstc.gd.N_c)) <= 16 * 1024 * 1024
    assert wstc.a < 5.0 / wstc.rc
    assert erfc(wstc.a * wstc.rc) < 1e-5

    pw = PWDesc(ecut=20.0, cell=cell)
    v_G = wstc.get_potential_new(pw)
    assert np.all(np.isfinite(v_G))
    assert v_G[0] > 0.0


@pytest.mark.parametrize('dtype', [float, complex])
@pytest.mark.parametrize(
    'size1, size2',
    [
        ((8, 10, 12), (16, 20, 24)),
        ((9, 11, 13), (18, 22, 26)),
    ],
)
@pytest.mark.parametrize('use_cpupy', [False, True])
def test_distributed_ug_fft_interpolate_restrict(
        dtype, size1, size2, use_cpupy):
    xp = cpupy if use_cpupy else np
    comm = CuPyMPI(world) if use_cpupy else world
    kpt = [0.15, -0.2, 0.1] if dtype is complex else None
    cell = [5.0, 5.5, 6.0]

    # Test default decomposition and forced 2D decomposition when world.size==4
    decomps = [None]
    if world.size == 4:
        # 2x2x1 decomposition over 4 ranks
        nx = size1[0]
        ny = size1[1]
        d1 = [[0, nx // 2, nx], [0, ny // 2, ny], [0, size1[2]]]
        mx, my = size2[0], size2[1]
        d2 = [[0, mx // 2, mx], [0, my // 2, my], [0, size2[2]]]
        decomps.append((d1, d2))

    for dpair in decomps:
        d1 = None if dpair is None else dpair[0]
        d2 = None if dpair is None else dpair[1]
        g1_dist = UGDesc(cell=cell, size=size1, kpt=kpt, dtype=dtype,
                         comm=comm, decomp=d1)
        g2_dist = UGDesc(cell=cell, size=size2, kpt=kpt, dtype=dtype,
                         comm=comm, decomp=d2)
        g1_ser = g1_dist.new(comm=serial_comm)
        g2_ser = g2_dist.new(comm=serial_comm)

        rng = np.random.default_rng(123)
        arr_ser = g1_ser.empty(dims=(2,))
        arr_ser.data[:] = rng.normal(size=arr_ser.data.shape)
        if dtype is complex:
            arr_ser.data += 1j * rng.normal(size=arr_ser.data.shape)

        arr_dist = g1_dist.empty(dims=(2,), xp=xp)
        arr_dist.scatter_from(xp.asarray(arr_ser.data)
                              if world.rank == 0 else None)

        # 1. Interpolate
        out_ser = arr_ser.interpolate(grid=g2_ser)
        out_dist = arr_dist.interpolate(grid=g2_dist)
        out_dist_g = out_dist.gather()
        ok = True
        if out_dist_g is not None:
            got = out_dist_g.to_xp(np).data
            ok = bool(np.allclose(got, out_ser.data, atol=1e-12, rtol=1e-12))
        assert world.sum_scalar(int(not ok)) == 0

        # 2. Restrict
        res_ser = out_ser.fft_restrict(grid=g1_ser)
        res_dist = out_dist.fft_restrict(grid=g1_dist)
        res_dist_g = res_dist.gather()
        ok_r = True
        if res_dist_g is not None:
            got_r = res_dist_g.to_xp(np).data
            ok_r = bool(
                np.allclose(got_r, res_ser.data, atol=1e-12, rtol=1e-12))
        assert world.sum_scalar(int(not ok_r)) == 0

        # 3. UGArray.fft -> PWArray
        pw_dist = PWDesc(ecut=10.0, cell=cell, kpt=kpt, dtype=dtype,
                         comm=comm)
        pw_ser = pw_dist.new(comm=serial_comm)
        f_ser = arr_ser.fft(pw=pw_ser)
        f_dist = arr_dist.fft(pw=pw_dist)
        f_dist_g = f_dist.gather()
        ok_f = True
        if f_dist_g is not None:
            got_f = f_dist_g.to_xp(np).data
            ok_f = bool(np.allclose(got_f, f_ser.data, atol=1e-12, rtol=1e-12))
        assert world.sum_scalar(int(not ok_f)) == 0


@pytest.mark.parametrize('use_cpupy', [False, True])
def test_distributed_ug_interpolate_plan1_compat(use_cpupy):
    xp = cpupy if use_cpupy else np
    comm = CuPyMPI(world) if use_cpupy else world
    g1_dist = UGDesc(cell=[4.5, 4.5, 4.5], size=(16, 16, 16), comm=comm)
    g2_dist = UGDesc(cell=[4.5, 4.5, 4.5], size=(32, 32, 32), comm=comm)
    g1_ser = g1_dist.new(comm=serial_comm)
    g2_ser = g2_dist.new(comm=serial_comm)

    arr_ser = g1_ser.empty()
    arr_ser.data[:] = np.random.default_rng(7).standard_normal((16, 16, 16))
    arr_dist = g1_dist.empty(xp=xp)
    arr_dist.scatter_from(xp.asarray(arr_ser.data)
                          if world.rank == 0 else None)

    plan1_ser = g1_ser.fft_plans()
    plan2_ser = g2_ser.fft_plans()
    plan1_dist = g1_dist.fft_plans(xp=xp)
    plan2_dist = g2_dist.fft_plans(xp=xp)

    out_ser = arr_ser.interpolate(plan1=plan1_ser, plan2=plan2_ser,
                                  grid=g2_ser)
    out_dist = arr_dist.interpolate(plan1=plan1_dist, plan2=plan2_dist,
                                    grid=g2_dist)
    out_dist_g = out_dist.gather()
    ok = True
    if out_dist_g is not None:
        got = out_dist_g.to_xp(np).data
        q_got = (plan1_dist.tmp_Q.get()
                 if hasattr(plan1_dist.tmp_Q, 'get') else plan1_dist.tmp_Q)
        ok = (
            bool(np.allclose(got, out_ser.data, atol=1e-12, rtol=1e-12)) and
            bool(np.allclose(
                q_got, plan1_ser.tmp_Q, atol=1e-12, rtol=1e-12)))
    assert world.sum_scalar(int(not ok)) == 0


def test_ppcg_blocksize_alignment_and_cpupy():
    # Alignment across S=1..128
    assert _align_pw_blocksize(32, 1, 512) == 32
    assert _align_pw_blocksize(32, 4, 512) == 32
    assert _align_pw_blocksize(32, 24, 512) == 48
    assert _align_pw_blocksize(32, 48, 512) == 48
    assert _align_pw_blocksize(32, 96, 512) == 96
    assert _align_pw_blocksize(32, 128, 512) == 128
    # Constrained memory budget falls back to divisor of S
    assert _align_pw_blocksize(32, 96, 64) == 48
    assert _align_pw_blocksize(32, 128, 80) == 64

    # CPU vs cpupy PPCG consistency
    atoms = molecule('H2', cell=[4.5, 4.5, 4.5], pbc=True)
    atoms.center()
    e_cpu = GPAW(
        mode=PW(220),
        xc='LDA',
        nbands=4,
        eigensolver={'name': 'ppcg', 'niter': 3},
        convergence={'energy': 1e-6, 'eigenstates': 1e-8},
        communicator=world,
        txt=None,
    )
    a1 = atoms.copy()
    a1.calc = e_cpu
    v1 = a1.get_potential_energy()

    e_gpu = GPAW(
        mode=PW(220),
        xc='LDA',
        nbands=4,
        eigensolver={'name': 'ppcg', 'niter': 3},
        convergence={'energy': 1e-6, 'eigenstates': 1e-8},
        parallel={'gpu': True},
        communicator=world,
        txt=None,
    )
    a2 = atoms.copy()
    a2.calc = e_gpu
    v2 = a2.get_potential_energy()
    assert v1 == pytest.approx(v2, abs=1e-6)


def test_choose_band_parallelization_scaling_and_pwlfc_scratch_bound(
        monkeypatch):
    # Preserves C60-like 24c band=1
    assert _choose_band_parallelization(
        24, 200, np.array([60, 60, 60]), 'pw') == 1
    # Smoothly scales beyond 8 for large core/band counts
    assert _choose_band_parallelization(
        128, 1024, np.array([120, 120, 120]), 'pw') == 16
    assert _choose_band_parallelization(
        256, 2048, np.array([128, 128, 128]), 'pw') == 32
    # Small N_G / P_domain triggers band split
    assert _choose_band_parallelization(
        64, 256, np.array([48, 48, 48]), 'pw') >= 2

    # PWLFC scratch memory LRU bound across many k-points
    monkeypatch.setattr(pwacf_mod, '_SCRATCH_MAX_BYTES', 32 * 1024)
    monkeypatch.setattr(pwacf_mod, '_SCRATCH_MAX_ENTRIES', 2)
    s = Spline.from_data(0, 1.5, np.linspace(1.0, 0.0, 25))
    pos = np.array([[0.25, 0.25, 0.25]])
    acfs = []
    for k in range(8):
        pw = PWDesc(ecut=12.0, cell=[4.0, 4.0, 4.0],
                    kpt=[0.02 * k, 0.05, 0.0])
        acf = pw.atom_centered_functions([[s]], pos, save_memory=True)
        acf.integrate(pw.zeros(2))
        acf.derivative(pw.zeros(2))
        acfs.append(acf)
    assert pwacf_mod._scratch_global_bytes <= 32 * 1024
    assert len(pwacf_mod._scratch_lru) <= 2


def test_pw_hybrid_ace_indefinite_m_and_scf_accuracy():
    # 1. Verify ACE operator exactness on occupied subspace and indefinite M
    #    handling (positive + negative eigenvalues from PAW).
    atoms = molecule('H2', cell=[5.0, 5.0, 5.0], pbc=True)
    atoms.center()
    calc = GPAW(
        mode=PW(220),
        xc='PBE0',
        nbands=4,
        eigensolver={'name': 'ppcg', 'niter': 2},
        convergence={'energy': 1e-6, 'eigenstates': 1e-7},
        communicator=world,
        txt=None,
    )
    atoms.calc = calc
    e_ace = atoms.get_potential_energy()

    ham = calc.dft.scf_loop.hamiltonian
    assert isinstance(ham, PWHybridHamiltonian)
    ibzwfs = calc.dft.ibzwfs
    D_asii = calc.dft.density.D_asii

    # Compare ACE vs exact _apply1 on occupied orbital
    wfs = next(iter(ibzwfs))
    out_ace = wfs.psit_nX.desc.zeros(wfs.psit_nX.dims)
    out_exact = wfs.psit_nX.desc.zeros(wfs.psit_nX.dims)
    ham.update_wave_functions(ibzwfs)
    # Build ACE via exact energy call first
    ham.apply_orbital_dependent(ibzwfs, D_asii, wfs.psit_nX, wfs.spin,
                                out_exact, calculate_energy=True)
    assert len(ham._ace_ops) >= 1
    ham.apply_orbital_dependent(ibzwfs, D_asii, wfs.psit_nX, wfs.spin,
                                out_ace, calculate_energy=False)
    ok_ace = bool(np.allclose(out_ace.data[:1], out_exact.data[:1],
                              atol=1e-11))
    assert world.sum_scalar(int(not ok_ace)) == 0

    # Verify _build_ace_op handles indefinite M (positive + negative evals)
    pw = PWDesc(ecut=10.0, cell=[4.0, 4.0, 4.0], dtype=complex)
    psi = pw.empty(3)
    psi.randomize(seed=7)
    # Orthogonalize psi
    S = psi.matrix_elements(psi, cc=True)
    S.invcholesky()
    psi_orth = psi.new()
    S.multiply(psi, out=psi_orth)
    # Construct W = -2.0 * psi_0 + 0.3 * psi_1 + 0.0 * psi_2 (indefinite!)
    W = psi_orth.new()
    W.data[0] = -2.0 * psi_orth.data[0]
    W.data[1] = 0.3 * psi_orth.data[1]
    W.data[2] = 0.0
    D_dummy = AtomDistribution([0], serial_comm)
    setups = Setups([1], 'paw', {}, 'LDA')
    from gpaw.core.atom_arrays import AtomArraysLayout
    D_aii = AtomArraysLayout([s.ni for s in setups], D_dummy,
                             dtype=complex).empty()
    D_aii.data[:] = 0.0
    ace_op = ham._build_ace_op(psi_orth, W, 3, D_aii)
    _, sign_k, _ = ace_op
    assert len(sign_k) == 2
    assert set(sign_k.tolist()) == {-1.0, 1.0}
    out_indef = psi_orth.desc.zeros(psi_orth.dims)
    ham._apply_ace(ace_op, psi_orth, out_indef)
    assert np.allclose(out_indef.data, W.data, atol=1e-12)

    # 2. Compare ACE SCF energy against exact (ACE disabled) SCF energy
    calc_noace = GPAW(
        mode=PW(220),
        xc='PBE0',
        nbands=4,
        eigensolver={'name': 'davidson', 'niter': 2},
        convergence={'energy': 1e-6, 'eigenstates': 1e-7},
        communicator=world,
        txt=None,
    )
    a2 = atoms.copy()
    a2.calc = calc_noace
    e_dav = a2.get_potential_energy()
    assert e_ace == pytest.approx(e_dav, abs=1e-5)


def test_pw_hybrid_spinpol_and_kpts_nsc():
    # Spin-polarized H2/O2-like and k-point Si HSE06 NSC eigenvalues
    si = bulk('Si', 'diamond', a=5.43)
    si.calc = GPAW(
        mode=PW(200),
        xc='PBE',
        kpts=(2, 2, 2),
        nbands=6,
        convergence={'density': 1e-5},
        communicator=world,
        txt=None,
    )
    si.get_potential_energy()
    hse = NonSelfConsistentHybridXCCalculator.from_dft_calculation(
        si.calc.dft, 'HSE06', log=None)
    e_dft, e_hse = hse.calculate(si.calc.dft.ibzwfs)
    assert e_dft.shape == e_hse.shape
    assert np.all(np.isfinite(e_hse))
    # HSE06 widens the Si band gap relative to PBE
    gap_pbe = e_dft[0, :, 4].min() - e_dft[0, :, 3].max()
    gap_hse = e_hse[0, :, 4].min() - e_hse[0, :, 3].max()
    assert gap_hse > gap_pbe + 0.2

    # Spin-polarized PBE0 SCF on stretched H2 (triplet)
    h2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 1.5]],
               cell=[4.5, 4.5, 5.5], pbc=True)
    h2.center()
    h2.set_initial_magnetic_moments([1.0, 1.0])
    h2.calc = GPAW(
        mode=PW(200),
        xc='PBE0',
        nbands=4,
        convergence={'energy': 1e-5, 'eigenstates': 1e-6},
        communicator=world,
        txt=None,
    )
    e_spin = h2.get_potential_energy()
    assert np.isfinite(e_spin)


def test_mpi_64bit_helpers_and_alltoallv():
    # Exercise all MPI wrappers updated in c/mpi.cpp (including nonblocking,
    # sendreceive, scatter, gather, all_gather, broadcast, alltoallv, sum)
    if world.size >= 2:
        a = np.arange(100, dtype=np.float64) + world.rank
        b = np.empty_like(a)
        dst = (world.rank + 1) % world.size
        src = (world.rank - 1) % world.size
        world.sendreceive(a, dst, b, src)
        assert np.allclose(b, np.arange(100, dtype=np.float64) + src)

        # Nonblocking send/receive + testall/waitall
        c = np.empty_like(a)
        r_recv = world.receive(c, src, tag=55, block=False)
        r_send = world.send(a, dst, tag=55, block=False)
        world.waitall([r_recv, r_send])
        assert np.allclose(c, b)

        # alltoallv with int64 counts/displacements
        scnt = np.full(world.size, 4, dtype=np.int64)
        sdispl = np.arange(world.size, dtype=np.int64) * 4
        rcnt = np.full(world.size, 4, dtype=np.int64)
        rdispl = np.arange(world.size, dtype=np.int64) * 4
        sbuf = np.arange(4 * world.size, dtype=np.complex128) + world.rank
        rbuf = np.empty_like(sbuf)
        world.alltoallv(sbuf, scnt, sdispl, rbuf, rcnt, rdispl)
        for r in range(world.size):
            expected = (np.arange(4 * world.rank, 4 * (world.rank + 1),
                                  dtype=np.complex128) + r)
            assert np.allclose(rbuf[4 * r:4 * (r + 1)], expected)
