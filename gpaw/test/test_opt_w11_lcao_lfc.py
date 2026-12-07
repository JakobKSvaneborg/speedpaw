"""Regression and accuracy tests for Wave 11B LCAO / LFC / Mixer / TCI opts."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk

import gpaw.cgpaw as cgpaw
from gpaw import GPAW
from gpaw.utilities import compiled_with_sl
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np, cpupy, cupy as cp, cupy_is_fake
from gpaw.lcao.tci import (DerivativeAtomicDisplacement, ManyTCICalculator,
                           TCIExpansions)
from gpaw.lfc import BasisFunctions
from gpaw.mixer.msr1 import MSR1Mixer
from gpaw.mpi import serial_comm, world
from gpaw.new.density import Density
from gpaw.new.lcao.eigensolver import (_choose_nc_eigh_strategy,
                                       _get_subcomm,
                                       _solve_nc_distributed)
from gpaw.new.lcao.forces import (add_force_contributions,
                                  add_force_contributions_ibz)
from gpaw.new.lcao.hamiltonian import CollinearHamiltonianMatrixCalculator
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.setup import Setups
from gpaw.spline import Spline
from gpaw.xc import XC


def _make_splines(lmax: int = 2, rcut: float = 2.4) -> list[Spline]:
    """Create smooth compactly supported radial splines for l = 0..lmax."""
    n = 65
    r = np.linspace(0.0, rcut, n)
    x = r / rcut
    env = (1.0 - x**2) ** 3
    env[-1] = 0.0
    splines = []
    for l_val in range(lmax + 1):
        f_r = env * (1.0 + 0.35 * l_val * x**2 - 0.15 * x**3)
        f_r[-1] = 0.0
        splines.append(Spline.from_data(l_val, rcut, f_r))
    return splines


def test_w11b_nc_strategy_and_distributed_eigh():
    """Verify NC eigh strategy selector, subcomm cache, and parallel solve."""
    assert _choose_nc_eigh_strategy(
        512, 256, 1, True, True, True) == ('serial', 1, 1, 0)
    assert _choose_nc_eigh_strategy(
        512, 256, 4, False, False, False) == ('serial', 1, 1, 0)
    assert _choose_nc_eigh_strategy(
        128, 64, 4, True, True, True) == ('serial', 1, 1, 0)
    assert _choose_nc_eigh_strategy(
        256, 128, 4, True, True, True)[:3] == ('elpa', 2, 2)
    assert _choose_nc_eigh_strategy(
        256, 128, 6, True, True, True)[:3] == ('elpa', 2, 2)
    assert _choose_nc_eigh_strategy(
        256, 128, 9, True, True, True)[:3] == ('elpa', 3, 3)
    assert _choose_nc_eigh_strategy(
        256, 128, 2, True, True, True) == ('serial', 1, 1, 0)
    assert _choose_nc_eigh_strategy(
        384, 100, 2, True, True, True)[:3] == ('mr3', 2, 1)
    assert _choose_nc_eigh_strategy(
        384, 300, 2, True, True, True)[:3] == ('dc', 2, 1)
    assert _choose_nc_eigh_strategy(
        384, 100, 4, True, False, True)[:3] == ('mr3', 2, 2)
    assert _choose_nc_eigh_strategy(
        384, 100, 4, True, False, False)[:3] == ('dc', 2, 2)
    assert _choose_nc_eigh_strategy(
        384, 100, 4, True, False, True,
        min_size_sl=512) == ('serial', 1, 1, 0)

    if world.size >= 2:
        sc1 = _get_subcomm(world, 2)
        sc2 = _get_subcomm(world, 2)
        assert sc1 is sc2

    # Direct distributed Hermitian eigensolve parity (works in serial & MPI)
    rng = np.random.default_rng(1101)
    for M2, N in [(32, 20), (32, 32), (48, 30)]:
        if world.rank == 0:
            A = (rng.standard_normal((M2, M2)) +
                 1j * rng.standard_normal((M2, M2)))
            H_raw = np.ascontiguousarray(0.5 * (A + A.T.conj()))
        else:
            H_raw = np.empty((M2, M2), dtype=np.complex128)
        world.broadcast(H_raw, 0)

        H_ref = Matrix(M2, M2, dtype=complex, data=H_raw.copy())
        eps_ref = H_ref.eigh(limit=N)
        C_ref = H_ref.data[:N].copy()

        if world.size > 1 and compiled_with_sl():
            modes = ['dc']
            if hasattr(cgpaw, 'scalapack_diagonalize_mr3'):
                modes.append('mr3')
            for sl_mode in modes:
                H_in = Matrix(M2, M2, dtype=complex, data=H_raw.copy())
                r = 2 if world.size >= 4 else world.size
                c = world.size // r
                b = max(4, min(16, M2 // max(r, c)))
                eps_opt, C_opt = _solve_nc_distributed(
                    world, H_in, M2, N, sl_mode, r, c, b)
                assert eps_opt is not None
                # Verify H_in.data on rank 0 was left unmodified
                if world.rank == 0:
                    np.testing.assert_array_equal(H_in.data, H_raw)
                    assert C_opt is not None and C_opt.shape == (N, M2)
                    np.testing.assert_allclose(
                        eps_opt, eps_ref, atol=1e-12, rtol=1e-12)
                    orth_err = np.max(np.abs(
                        C_opt @ C_opt.T.conj() - np.eye(N)))
                    assert orth_err < 1e-11
                    res_err = np.max(np.abs(
                        C_opt @ H_raw.T - eps_opt[:, None] * C_opt))
                    assert res_err < 1e-11
                    P_ref = C_ref.T.conj() @ C_ref
                    P_opt = C_opt.T.conj() @ C_opt
                    np.testing.assert_allclose(
                        P_opt, P_ref, atol=1e-11, rtol=1e-11)


def test_w11b_nc_lcao_scf_distributed_parity():
    """End-to-end non-collinear LCAO SCF: distributed vs serial eigensolve."""
    atoms = Atoms('O2', positions=[[0, 0, 0], [0, 0, 1.22]],
                  cell=[5.0, 5.0, 6.2], pbc=True)
    atoms.center()
    magmoms = [[0.0, 0.0, 1.0], [0.0, 0.7, 0.7]]

    def _run(min_size: int):
        calc = GPAW(
            mode={'name': 'lcao'},
            basis='sz(dzp)',
            xc='LDA',
            h=0.28,
            kpts=(2, 1, 1),
            symmetry='off',
            magmoms=magmoms,
            parallel={'gpu': False, 'kpt': 1},
            mixer={'backend': 'msr1'},
            convergence={'density': 1e-6, 'eigenstates': 1e-7},
            txt=None)
        atoms_c = atoms.copy()
        atoms_c.calc = calc
        # Trigger initialization and set threshold on eigensolver before SCF
        from gpaw.new.lcao.eigensolver import LCAOEigensolver
        orig_init = LCAOEigensolver.__init__

        def _patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            self._nc_parallel_min_size = min_size

        LCAOEigensolver.__init__ = _patched_init
        try:
            e = atoms_c.get_potential_energy()
            f = atoms_c.get_forces()
            mag = atoms_c.get_magnetic_moments()
        finally:
            LCAOEigensolver.__init__ = orig_init
        return e, f, mag

    e_ser, f_ser, m_ser = _run(10**9)
    e_par, f_par, m_par = _run(1)
    assert abs(e_par - e_ser) < 1e-10
    np.testing.assert_allclose(f_par, f_ser, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(m_par, m_ser, atol=1e-9, rtol=1e-9)


def test_w11b_packed_hermitian_and_row_tiled_H():
    """Verify packed complex Hermitian H reduction and row-tiled dist H."""
    rng = np.random.default_rng(1102 + 17 * world.rank)
    for dtype in (np.float64, np.complex128):
        M = 68  # >= 64 to exercise packed lower-triangle reduction path
        # Build local partial Hermitian-like contribution on each rank
        A_loc = rng.standard_normal((M, M))
        if dtype is np.complex128:
            A_loc = A_loc + 1j * rng.standard_normal((M, M))
        A_loc = np.ascontiguousarray(A_loc, dtype=dtype)

        # Reference: full sum then symmetrize lower triangle
        A_ref = A_loc.copy()
        world.sum(A_ref)
        H_ref = Matrix(M, M, dtype=dtype, data=A_ref)
        if dtype is np.complex128:
            H_ref.add_hermitian_conjugate(0.5)
        H_ref.tril2full()

        # Optimized helper
        class _DummyWFS:
            domain_comm = world
            xp = np

        _DummyWFS.dtype = dtype

        calc_dummy = object.__new__(CollinearHamiltonianMatrixCalculator)
        H_opt = Matrix(M, M, dtype=dtype, data=A_loc.copy())
        calc_dummy._sum_and_symmetrize_H(_DummyWFS(), H_opt)

        if world.rank == 0:
            np.testing.assert_allclose(H_opt.data, H_ref.data,
                                       atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(H_opt.data, H_opt.data.T.conj(),
                                       atol=1e-14, rtol=1e-14)

    # End-to-end collinear LCAO test with domain parallelization checking
    # calculate_matrix_distributed vs standard calculate_matrix
    atoms = bulk('Si', 'diamond', a=5.43)
    for kpts in [(1, 1, 1), (2, 1, 1)]:
        calc = GPAW(
            mode='lcao',
            basis='dzp',
            xc='LDA',
            h=0.28,
            kpts=kpts,
            parallel={'gpu': False, 'kpt': 1, 'band': 1},
            convergence={'density': 1e-6},
            txt=None)
        atoms_c = atoms.copy()
        atoms_c.calc = calc
        atoms_c.get_potential_energy()

        dft = calc.dft
        pot = dft.potential
        ham = dft.scf_loop.hamiltonian
        matcalc = ham.create_hamiltonian_matrix_calculator(pot)
        wfs = next(iter(dft.ibzwfs))
        H_std = matcalc.calculate_matrix(wfs)
        H_ref_dist = H_std.new(dist=(wfs.domain_comm, wfs.domain_comm.size, 1))
        H_std.redist(H_ref_dist)

        H_opt_dist = matcalc.calculate_matrix_distributed(wfs, H_ref_dist.dist)
        np.testing.assert_allclose(
            H_opt_dist.data, H_ref_dist.data, atol=1e-12, rtol=1e-12)


def test_w11b_nc_band_partner_exchange_and_packed_H():
    """Verify NC Hamiltonian matrix with packed reduction & band exchange."""
    atoms = Atoms('O2', positions=[[0, 0, 0], [0, 0, 1.22]],
                  cell=[5.0, 5.0, 6.2], pbc=True)
    atoms.center()
    magmoms = [[0.0, 0.0, 1.0], [0.0, 0.7, 0.7]]

    def _run(band_par: int):
        calc = GPAW(
            mode='lcao',
            basis='sz(dzp)',
            xc='LDA',
            h=0.28,
            kpts=(2, 1, 1),
            symmetry='off',
            magmoms=magmoms,
            parallel={'gpu': False, 'kpt': 1, 'band': band_par},
            convergence={'density': 1e-6, 'eigenstates': 1e-7},
            txt=None)
        a = atoms.copy()
        a.calc = calc
        return a.get_potential_energy(), a.get_forces()

    e1, f1 = _run(1)
    if world.size >= 2:
        e2, f2 = _run(2)
        assert abs(e2 - e1) < 1e-10
        np.testing.assert_allclose(f2, f1, atol=1e-9, rtol=1e-9)


def test_w11b_msr1_batched_gram_and_cpupy():
    """Verify MSR1 batched Gram & trial-norm parity (CPU/MPI/cpupy)."""
    from gpaw.dft import MSR1

    setups = Setups([1, 8, 1], 'paw', {}, XC('LDA'), world=serial_comm)
    relpos_ac = np.array([[0.2, 0.2, 0.2], [0.5, 0.5, 0.5], [0.8, 0.7, 0.3]])

    def _run_sequence(desc, atomdist, comm, ncomponents: int, xp,
                      nsteps: int = 7):
        mixer = MSR1(beta=0.15, nmaxold=5, weight=20.0,
                     soft_lim=2.5, hard_lim=5.0).build(
            desc=desc, atomdist=atomdist, setups=setups,
            relpos_ac=relpos_ac, world=comm,
            ncomponents=ncomponents, xp=xp)
        assert isinstance(mixer, MSR1Mixer)

        D_dtype = complex if ncomponents == 4 else float
        D_layout = AtomArraysLayout(
            [(s.ni, s.ni) for s in setups], atomdist=atomdist,
            dtype=D_dtype, xp=xp)
        rng = np.random.default_rng(1105 + comm.rank)
        nt_hist = []
        D_hist = []
        nt = desc.empty(ncomponents, xp=xp)
        nt_cpu = rng.standard_normal(nt.data.shape) * 0.08 + 0.4
        nt.data[:] = xp.asarray(nt_cpu)
        D = D_layout.empty(ncomponents)
        for _, arr in D.items():
            v = rng.standard_normal(arr.shape) * 0.03
            v = 0.5 * (v + np.swapaxes(v, -1, -2))
            arr[:] = xp.asarray(v)

        dens = Density.from_data_and_setups(
            nt_sR=nt, taut_sR=None, D_asii=D,
            charge=0.0, setups=setups, nct_aX=None, tauct_aX=None)

        for step in range(nsteps):
            scale = 0.06 if step in (2, 3) else 0.015
            nt_step = desc.empty(ncomponents, xp=xp)
            nt_step.data[:] = nt.data + xp.asarray(
                rng.standard_normal(nt.data.shape) * scale)
            D_step = D_layout.empty(ncomponents)
            for a, arr in D_step.items():
                v = rng.standard_normal(arr.shape) * (0.2 * scale)
                v = 0.5 * (v + np.swapaxes(v, -1, -2))
                arr[:] = D[a] + xp.asarray(v)
            mixer._mix(nt_step, D_step, dens)
            nt.data[:] = nt_step.data
            D.data[:] = D_step.data
            nt_hist.append(as_np(nt.data).copy())
            D_hist.append(as_np(D.data).copy())
        return nt_hist, D_hist, mixer, nt

    # 1a. MPI UGDesc (ncomp=1, 2, 4) CPU batched Gram + _local_norm2
    ug_mpi = UGDesc(cell=[4.0, 4.0, 4.0], size=[10, 10, 10],
                    comm=world, dtype=float)
    adist_mpi = AtomDistribution(
        ug_mpi.ranks_from_fractional_positions(relpos_ac), world)
    for ncomp in (1, 2, 4):
        nt_mpi, _, mixer_mpi, nt_last = _run_sequence(
            ug_mpi, adist_mpi, world, ncomp, np)
        assert np.all(np.isfinite(nt_mpi[-1]))
        n2_loc = np.array([mixer_mpi._local_norm2(nt_last)], dtype=np.float64)
        ug_mpi.comm.sum(n2_loc)
        n2_ref = float(nt_last.norm2().sum())
        np.testing.assert_allclose(n2_loc[0], n2_ref, atol=1e-12, rtol=1e-12)

    # 1b. CPU vs GPU/cpupy parity on serial_comm for UGDesc (ncomp=1, 2, 4)
    gpu_xp = cp if not cupy_is_fake else cpupy
    ug_s = UGDesc(cell=[4.0, 4.0, 4.0], size=[10, 10, 10],
                  comm=serial_comm, dtype=float)
    adist_s = AtomDistribution(np.zeros(3, dtype=int), serial_comm)
    for ncomp in (1, 2, 4):
        nt_cpu, D_cpu, _, _ = _run_sequence(
            ug_s, adist_s, serial_comm, ncomp, np)
        nt_gpu, D_gpu, _, _ = _run_sequence(
            ug_s, adist_s, serial_comm, ncomp, gpu_xp)
        for a_c, a_g in zip(nt_cpu, nt_gpu):
            np.testing.assert_allclose(a_g, a_c, atol=1e-12, rtol=1e-12)
        for d_c, d_g in zip(D_cpu, D_gpu):
            np.testing.assert_allclose(d_g, d_c, atol=1e-12, rtol=1e-12)

    # 2. PWDesc _local_norm2 parity (ncomp=1, 2, 4, checks G=0 handling)
    pw = PWDesc(ecut=10.0, cell=[4.0, 4.0, 4.0], comm=world, dtype=float)
    for ncomp in (1, 2, 4):
        rng_pw = np.random.default_rng(1108 + ncomp + world.rank)
        nt_pw = pw.empty((1, ncomp))
        nt_pw.data[:] = (rng_pw.standard_normal(nt_pw.data.shape) +
                         1j * rng_pw.standard_normal(nt_pw.data.shape))
        if pw.comm.rank == 0:
            nt_pw.data[..., 0] = nt_pw.data[..., 0].real
        dummy_m = object.__new__(MSR1Mixer)
        dummy_m.desc = pw
        dummy_m.xp = np
        n2_loc = np.array([dummy_m._local_norm2(nt_pw)], dtype=np.float64)
        pw.comm.sum(n2_loc)
        n2_ref = float(nt_pw.norm2().sum())
        np.testing.assert_allclose(n2_loc[0], n2_ref, atol=1e-12, rtol=1e-12)


def test_w11b_comp_charge_and_monopole_normalize():
    """Verify setup-grouped Q_aL contraction and monopole-only normalize."""
    atoms = Atoms('H2O2', positions=[
        [0.0, 0.0, 0.0], [0.95, 0.0, 0.0],
        [2.5, 0.5, 0.2], [2.5, 1.45, 0.2]],
        cell=[6.0, 6.0, 6.0], pbc=True)
    setups = Setups(atoms.numbers, 'paw', {}, XC('LDA'), world=serial_comm)
    ug = UGDesc(cell=atoms.cell, size=[16, 16, 16], comm=world, dtype=float)
    adist = AtomDistribution.from_number_of_atoms(len(atoms), world)

    gpu_xp = cp if not cupy_is_fake else cpupy
    for xp in (np, gpu_xp):
        for ncomp in (1, 2, 4):
            D_layout = AtomArraysLayout(
                [(s.ni, s.ni) for s in setups], atomdist=adist, xp=xp)
            D_asii = D_layout.empty(ncomp)
            rng = np.random.default_rng(1110 + ncomp)
            for a, arr in D_asii.items():
                val = rng.standard_normal(arr.shape) * 0.2
                val = 0.5 * (val + np.swapaxes(val, -1, -2))
                arr[:] = xp.asarray(val)

            nt_sR = ug.empty(ncomp, xp=xp)
            nt_sR.data[:] = xp.asarray(
                np.abs(rng.standard_normal(nt_sR.data.shape)) + 0.1)

            dens = Density.from_data_and_setups(
                nt_sR=nt_sR,
                taut_sR=None,
                D_asii=D_asii,
                charge=0.0,
                setups=setups,
                nct_aX=None,
                tauct_aX=None)

            # Compare setup-grouped Q_aL against per-atom einsum reference
            Q_aL = dens.calculate_compensation_charge_coefficients()
            for a, Q_L in Q_aL.items():
                setup = setups[a]
                D_ii = as_np(D_asii[a])[:dens.ndensities].sum(axis=0)
                D_p = gpaw_pack_sym(D_ii)
                Q_ref = D_p @ setup.Delta_pL
                Q_ref[0] += setup.Delta0
                np.testing.assert_allclose(
                    as_np(Q_L), Q_ref, atol=1e-13, rtol=1e-13)

            # Verify monopole-only helper matches sqrt(4*pi) * sum(Q_aL[:, 0])
            mono_loc = float(as_np(
                dens.calculate_compensation_charge_monopole_local()))
            mono_sum = np.array([mono_loc], dtype=np.float64)
            adist.comm.sum(mono_sum)
            ref_loc = sum(
                float(as_np(Q_L)[0]) for Q_L in Q_aL.values())
            ref_sum = np.array([ref_loc * np.sqrt(4.0 * np.pi)],
                               dtype=np.float64)
            adist.comm.sum(ref_sum)
            np.testing.assert_allclose(
                mono_sum[0], ref_sum[0], atol=1e-13, rtol=1e-13)

            # Verify Density.normalize produces exact total charge = 0
            dens.normalize(background_charge=0.0)
            tot_pseudo = np.array([
                float(as_np(
                    nt_sR[:dens.ndensities].integrate(skip_sum=True)).sum())],
                dtype=np.float64)
            ug.comm.sum(tot_pseudo)
            Q_after = dens.calculate_compensation_charge_coefficients()
            q0_after = np.array([
                sum(float(as_np(Q_L)[0]) for Q_L in Q_after.values())
                * np.sqrt(4.0 * np.pi)], dtype=np.float64)
            adist.comm.sum(q0_after)
            assert abs(tot_pseudo[0] + q0_after[0]) < 1e-11


def gpaw_pack_sym(D_ii: np.ndarray) -> np.ndarray:
    """Reference upper-triangle symmetric packer matching pack_density."""
    from gpaw.utilities import pack_density
    return pack_density(D_ii)


def test_w11b_native_tci_and_kpt_folding():
    """Verify native C++ TCI harmonics/Bloch accum & in-place folding."""
    if world.size > 1:
        # Pure local kernel test for TCI native vs Python fallback
        pass

    atoms = bulk('Si', 'diamond', a=5.43)
    setups = Setups(atoms.numbers, 'paw', {'Si': 'dzp'},
                    XC('LDA'), world=serial_comm)
    tciexp = TCIExpansions.new_from_setups(setups)
    ibzk_qc = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.125, 0.0],
        [0.5, 0.25, 0.125],
    ], dtype=float)

    # 1. Compare native TCICalculator._calculate vs Python fallback for O, T, P
    # and derivatives dOdR, dTdR, dPdR
    spos_ac = atoms.get_scaled_positions()
    for gamma, kpts in [(True, np.zeros((1, 3))), (False, ibzk_qc)]:
        dtype = float if gamma else complex
        tciexp_py = TCIExpansions.new_from_setups(setups)
        # Disable native C++ path on tciexp_py
        for msoe in (tciexp_py.O_expansions,
                     tciexp_py.T_expansions,
                     tciexp_py.P_expansions):
            for tsoe_row in msoe.tsoe_II:
                for tsoe in tsoe_row:
                    tsoe._can_native_sh = False

        calc_nat = tciexp.get_tci_calculator(
            atoms.cell, spos_ac, atoms.pbc, kpts, dtype)
        calc_py = tciexp_py.get_tci_calculator(
            atoms.cell, spos_ac, atoms.pbc, kpts, dtype)

        for a1 in range(len(atoms)):
            for a2 in range(len(atoms)):
                O_n, T_n = calc_nat.O_T(a1, a2)
                O_p, T_p = calc_py.O_T(a1, a2)
                np.testing.assert_allclose(O_n, O_p, atol=1e-13, rtol=1e-13)
                np.testing.assert_allclose(T_n, T_p, atol=1e-13, rtol=1e-13)

                P_n = calc_nat.P(a1, a2)
                P_p = calc_py.P(a1, a2)
                np.testing.assert_allclose(P_n, P_p, atol=1e-13, rtol=1e-13)

                dO_n, dT_n = calc_nat.dOdR_dTdR(a1, a2)
                dO_p, dT_p = calc_py.dOdR_dTdR(a1, a2)
                np.testing.assert_allclose(dO_n, dO_p, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(dT_n, dT_p, atol=1e-12, rtol=1e-12)

                dP_n = calc_nat.dPdR(a1, a2)
                dP_p = calc_py.dPdR(a1, a2)
                np.testing.assert_allclose(dP_n, dP_p, atol=1e-12, rtol=1e-12)

    # 2. Verify ManyTCICalculator.displaced_O_T matches O_qMM_T_qMM
    from gpaw.utilities.timing import NullTimer
    gd_s = GridDescriptor((16, 16, 16), atoms.cell, pbc_c=atoms.pbc,
                          comm=serial_comm)
    many = ManyTCICalculator(
        tciexp, setups, gd_s, spos_ac, ibzk_qc, complex, NullTimer())
    nao = setups.nao
    O_ref, T_ref = many.O_qMM_T_qMM(serial_comm, 0, nao, ignore_upper=True)
    disp = many.displaced_O_T(serial_comm, 0, nao, complex_phases=True)
    for q, kpt_c in enumerate(ibzk_qc):
        O_q = disp.materialize('O', kpt_c, complex)
        T_q = disp.materialize('T', kpt_c, complex)
        np.testing.assert_allclose(
            O_q, O_ref[q].conj(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(
            T_q, T_ref[q].conj(), atol=1e-12, rtol=1e-12)

    # 3. Verify DerivativeAtomicDisplacement at origin R=(0,0,0) and general R
    tsoe = tciexp.O_expansions.tsoe_II[0][0]
    for R_vec in [np.array([0.0, 0.0, 0.0]),
                  np.array([0.0, 0.0, 1.3]),
                  np.array([0.7, -1.1, 0.9])]:
        r_val = float(np.linalg.norm(R_vec))
        dad = DerivativeAtomicDisplacement(
            None, 0, 0, R_vec, np.zeros(3, dtype=int), None, r=r_val)
        ref_d = dad.derivative_without_phases(tsoe)
        nat_v = tsoe.evaluate_native(r_val, R_vec)
        np.testing.assert_allclose(
            nat_v, tsoe.evaluate(r_val, dad.rlY_lm), atol=1e-13, rtol=1e-13)
        dst = np.zeros((1, 3, *tsoe.shape), dtype=float)
        tsoe.accumulate_native(
            r_val, R_vec, None, dst, derivative=True)
        np.testing.assert_allclose(dst[0], ref_d, atol=1e-12, rtol=1e-12)

    # 4. Verify in-place k-point density folding via real multi-k LCAO calc
    calc_k = GPAW(
        mode='lcao',
        basis='dzp',
        xc='LDA',
        h=0.25,
        kpts=(3, 3, 2),
        parallel={'gpu': False},
        convergence={'density': 1e-6},
        txt=None)
    a_k = atoms.copy()
    a_k.calc = calc_k
    e_k = a_k.get_potential_energy()
    # Compare batched/in-place k-point density folding vs per-kpt reference
    ibzwfs = calc_k.dft.ibzwfs
    dens = calc_k.dft.density
    nt_opt = dens.nt_sR.new()
    nt_opt.data[:] = 0.0
    D_opt = dens.D_asii.new()
    D_opt.data[:] = 0.0
    ibzwfs.calculate_density(nt_opt, D_opt)

    nt_ref = dens.nt_sR.new()
    nt_ref.data[:] = 0.0
    D_ref = dens.D_asii.new()
    D_ref.data[:] = 0.0
    super(type(ibzwfs), ibzwfs).calculate_density(nt_ref, D_ref)
    np.testing.assert_allclose(
        nt_opt.data, nt_ref.data, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        D_opt.data, D_ref.data, atol=1e-12, rtol=1e-12)
    assert np.isfinite(e_k)


def test_w11b_multifield_lfc_and_compact_nc_forces():
    """Verify multi-field LFC panel reuse, owned NC rhoT, and sparse forces."""
    import gpaw.lfc as lfc_mod
    import gpaw.new.lcao.forces as forces_mod

    # 1. Multi-field calculate_potential_matrices_multi (dense & sparse)
    cell = np.diag([6.0, 6.0, 6.0])
    gd = GridDescriptor((16, 16, 16), cell, pbc_c=(True, True, True),
                        comm=world)
    kd = KPointDescriptor(np.array([[0.0, 0.0, 0.0], [0.25, 0.125, 0.0]]))
    splines = _make_splines(lmax=2, rcut=2.2)
    basis = BasisFunctions(gd, [splines, splines], kd, dtype=complex)
    spos_ac = np.array([[0.15, 0.25, 0.35], [0.65, 0.70, 0.45]])
    basis.set_positions(spos_ac)
    basis.set_matrix_distribution(0, basis.Mmax)

    rng = np.random.default_rng(1120 + world.rank)
    for ncomp in (2, 4):
        vt_sG = [rng.standard_normal(tuple(gd.n_c)) for _ in range(ncomp)]
        ref_list = [basis.calculate_potential_matrices(v, allow_sparse=False)
                    for v in vt_sG]
        opt_dense = basis.calculate_potential_matrices_multi(
            vt_sG, allow_sparse=False)
        for r, o in zip(ref_list, opt_dense):
            np.testing.assert_allclose(o, r, atol=1e-13, rtol=1e-13)

        # Force sparse multi-field path
        orig_max = lfc_mod._MAX_DENSE_VXMM_BYTES
        lfc_mod._MAX_DENSE_VXMM_BYTES = 1
        try:
            opt_sparse = basis.calculate_potential_matrices_multi(
                vt_sG, allow_sparse=True)
            kpt_c = np.array([0.25, 0.125, 0.0])
            for r, o in zip(ref_list, opt_sparse):
                o_dense = o.to_dense() if hasattr(o, 'to_dense') else o
                np.testing.assert_allclose(
                    o_dense, r, atol=1e-13, rtol=1e-13)
                if hasattr(o, '_accumulate_kpt_cpu'):
                    phases = np.exp(
                        -2j * np.pi * (basis.sdisp_xc[1:] @ kpt_c))
                    V_ref = r[0].astype(complex) + 2.0 * np.einsum(
                        'x,xMN->MN', phases, r[1:])
                    V_opt = np.zeros_like(V_ref)
                    o._accumulate_kpt_cpu(kpt_c, V_opt)
                    np.testing.assert_allclose(
                        V_opt, V_ref, atol=1e-13, rtol=1e-13)
        finally:
            lfc_mod._MAX_DENSE_VXMM_BYTES = orig_max

    # 2. Compact/sparse Bloch forces & streaming TCI vs dense cached forces
    # Collinear multi-k Si
    si = bulk('Si', 'diamond', a=5.43)
    si.rattle(stdev=0.05, seed=11)
    calc_si = GPAW(
        mode='lcao',
        basis='dzp',
        xc='LDA',
        h=0.28,
        kpts=(2, 2, 1),
        parallel={'gpu': False},
        convergence={'density': 1e-6},
        txt=None)
    si.calc = calc_si
    si.get_potential_energy()
    dft_si = calc_si.dft

    F_ref = np.zeros((len(si), 3))
    for wfs in dft_si.ibzwfs:
        add_force_contributions(wfs, dft_si.potential, F_ref)
    dft_si.ibzwfs.kpt_comm.sum(F_ref)
    dft_si.ibzwfs.domain_comm.sum(F_ref)

    F_dense = np.zeros((len(si), 3))
    add_force_contributions_ibz(dft_si.ibzwfs, dft_si.potential, F_dense)
    dft_si.ibzwfs.kpt_comm.sum(F_dense)
    dft_si.ibzwfs.domain_comm.sum(F_dense)
    np.testing.assert_allclose(F_dense, F_ref, atol=1e-11, rtol=1e-11)

    orig_max_v = lfc_mod._MAX_DENSE_VXMM_BYTES
    orig_max_tci = forces_mod._MAX_TCI_CACHE_BYTES
    lfc_mod._MAX_DENSE_VXMM_BYTES = 1
    forces_mod._MAX_TCI_CACHE_BYTES = 1
    try:
        F_sparse = np.zeros((len(si), 3))
        add_force_contributions_ibz(dft_si.ibzwfs, dft_si.potential, F_sparse)
        dft_si.ibzwfs.kpt_comm.sum(F_sparse)
        dft_si.ibzwfs.domain_comm.sum(F_sparse)
    finally:
        lfc_mod._MAX_DENSE_VXMM_BYTES = orig_max_v
        forces_mod._MAX_TCI_CACHE_BYTES = orig_max_tci
    np.testing.assert_allclose(F_sparse, F_ref, atol=1e-11, rtol=1e-11)

    # 3. Non-collinear multi-k forces (dense vs compact sparse + streaming TCI
    # + owned spatial-row calculate_noncollinear_force_density_matrices)
    o2 = Atoms('O2', positions=[[0.0, 0.0, 0.0], [0.1, 0.05, 1.25]],
               cell=[5.0, 5.0, 6.2], pbc=True)
    o2.center()
    calc_nc = GPAW(
        mode='lcao',
        basis='sz(dzp)',
        xc='LDA',
        h=0.28,
        kpts=(2, 1, 1),
        symmetry='off',
        magmoms=[[0.2, -0.3, 0.9], [-0.1, 0.8, 0.5]],
        parallel={'gpu': False},
        convergence={'density': 1e-6, 'eigenstates': 1e-7},
        txt=None)
    o2.calc = calc_nc
    o2.get_potential_energy()
    dft_nc = calc_nc.dft

    F_nc_ref = np.zeros((len(o2), 3))
    for wfs in dft_nc.ibzwfs:
        add_force_contributions(wfs, dft_nc.potential, F_nc_ref)
    dft_nc.ibzwfs.kpt_comm.sum(F_nc_ref)
    dft_nc.ibzwfs.domain_comm.sum(F_nc_ref)

    F_nc_dense = np.zeros((len(o2), 3))
    add_force_contributions_ibz(dft_nc.ibzwfs, dft_nc.potential, F_nc_dense)
    dft_nc.ibzwfs.kpt_comm.sum(F_nc_dense)
    dft_nc.ibzwfs.domain_comm.sum(F_nc_dense)
    np.testing.assert_allclose(F_nc_dense, F_nc_ref, atol=1e-11, rtol=1e-11)

    lfc_mod._MAX_DENSE_VXMM_BYTES = 1
    forces_mod._MAX_TCI_CACHE_BYTES = 1
    try:
        F_nc_sparse = np.zeros((len(o2), 3))
        add_force_contributions_ibz(
            dft_nc.ibzwfs, dft_nc.potential, F_nc_sparse)
        dft_nc.ibzwfs.kpt_comm.sum(F_nc_sparse)
        dft_nc.ibzwfs.domain_comm.sum(F_nc_sparse)
    finally:
        lfc_mod._MAX_DENSE_VXMM_BYTES = orig_max_v
        forces_mod._MAX_TCI_CACHE_BYTES = orig_max_tci
    np.testing.assert_allclose(F_nc_sparse, F_nc_ref, atol=1e-11, rtol=1e-11)

    # Also verify owned spatial-row NC density matrices directly against full
    # Pauli decomposition of rho_2M2M
    wfs_nc = next(iter(dft_nc.ibzwfs))
    m1, m2 = wfs_nc.T_MM.dist.my_row_range()
    rhoT_s_opt, erhoT_opt = (
        wfs_nc.calculate_noncollinear_force_density_matrices(m1, m2))
    rho_full = wfs_nc.calculate_density_matrix(transposed=True)
    erho_full = wfs_nc.calculate_density_matrix(
        eigs=True, transposed=True)
    if world.rank == 0:
        M = wfs_nc.setups.nao
        r = rho_full.reshape(2, M, 2, M)
        r_ref = [
            (r[0, :, 0, :] + r[1, :, 1, :])[m1:m2],
            (r[0, :, 1, :] + r[1, :, 0, :])[m1:m2],
            (+1j * r[0, :, 1, :] - 1j * r[1, :, 0, :])[m1:m2],
            (r[0, :, 0, :] - r[1, :, 1, :])[m1:m2],
        ]
        er = erho_full.reshape(2, M, 2, M)
        er_ref = (er[0, :, 0, :] + er[1, :, 1, :])[m1:m2]
        for c in range(4):
            np.testing.assert_allclose(
                rhoT_s_opt[c], r_ref[c], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(erhoT_opt, er_ref, atol=1e-12, rtol=1e-12)


def test_w11b_audit_hardening():
    """Verify P1/P2 audit hardening across TCI, LFC, MSR1, Density & MPI."""
    import pytest

    # 1. MSR1 _linear_combine_grid slice-safe writeback for non-contiguous out
    m = object.__new__(MSR1Mixer)
    m.xp = np
    rng = np.random.default_rng(1199)
    arr1 = rng.standard_normal((3, 4, 5))
    arr2 = rng.standard_normal((2, 4, 5))
    w1 = np.array([0.4, -0.3, 0.9])
    w2 = np.array([0.2, 0.5])
    buf = np.zeros((4, 10), dtype=np.float64)
    out_nc = buf[:, ::2]  # non-contiguous view of shape (4, 5)
    assert not out_nc.flags.c_contiguous
    m._linear_combine_grid(w1, arr1, out_nc, w2, arr2)
    ref = np.tensordot(w1, arr1, axes=1) + np.tensordot(w2, arr2, axes=1)
    np.testing.assert_allclose(out_nc, ref, atol=1e-13, rtol=1e-13)

    # 2. C-API calculate_potential_matrices rejects padded rows for ncomp > 1
    gd = GridDescriptor((12, 12, 12), np.diag([5.0, 5.0, 5.0]),
                        pbc_c=(True, True, True), comm=serial_comm)
    kd = KPointDescriptor(np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]]))
    splines = _make_splines(lmax=1, rcut=1.8)
    basis = BasisFunctions(gd, [splines], kd, dtype=complex)
    basis.set_positions(np.array([[0.5, 0.5, 0.5]]))
    basis.set_matrix_distribution(0, basis.Mmax)
    n_x = len(basis.sdisp_xc)
    vt_c = np.zeros((2, *gd.n_c), dtype=float)
    Vt_padded = np.zeros((2, n_x, basis.Mmax + 2, basis.Mmax), dtype=float)
    with pytest.raises(ValueError):
        basis.lfc.calculate_potential_matrices(
            vt_c, Vt_padded, basis.x_W, 0, basis.Mmax)

    # 3. C-API tci_overlap_batch rejects negative la/sp_off before lmax_req
    bad_la = np.array([-1], dtype=np.intc)
    good_0 = np.array([0], dtype=np.intc)
    bad_off = np.array([0, 0], dtype=np.intc)
    G = np.zeros((4, 4, 4), dtype=np.float64)
    out_mm = np.zeros((1, 1), dtype=np.float64)
    with pytest.raises(ValueError):
        cgpaw.tci_overlap_batch(
            bad_la, good_0, good_0, good_0, bad_off, [], G,
            1.0, None, out_mm, False, None, None, None,
            np.array([1.0, 0.0, 0.0]))

    # 4. Density comp-charge handles float32 D_asii cleanly
    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.8]],
                  cell=[4.0, 4.0, 4.0], pbc=True)
    setups = Setups(atoms.numbers, 'paw', {}, XC('LDA'), world=serial_comm)
    ug = UGDesc(cell=atoms.cell, size=[10, 10, 10], comm=serial_comm)
    adist = AtomDistribution(np.zeros(2, dtype=int), serial_comm)
    lay32 = AtomArraysLayout([(s.ni, s.ni) for s in setups],
                             atomdist=adist, dtype=np.float32)
    lay64 = AtomArraysLayout([(s.ni, s.ni) for s in setups],
                             atomdist=adist, dtype=np.float64)
    D32 = lay32.empty(1)
    D64 = lay64.empty(1)
    for a, arr32 in D32.items():
        v = rng.standard_normal(arr32.shape).astype(np.float32)
        v = 0.5 * (v + np.swapaxes(v, -1, -2))
        arr32[:] = v
        D64[a][:] = v.astype(np.float64)
    d32 = Density.from_data_and_setups(
        ug.zeros(1), None, D32, 0.0, setups, None, None)
    d64 = Density.from_data_and_setups(
        ug.zeros(1), None, D64, 0.0, setups, None, None)
    np.testing.assert_allclose(
        d32.calculate_compensation_charge_coefficients().data,
        d64.calculate_compensation_charge_coefficients().data,
        atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(
        d32.calculate_compensation_charge_monopole_local(),
        d64.calculate_compensation_charge_monopole_local(),
        atol=1e-6, rtol=1e-6)

    # 5. Instance-local subcomm cache reuses subcomm without global mutation
    if world.size >= 2:
        local_cache: list = []
        sub_n = 2 if world.size > 2 else 1
        s1 = _get_subcomm(world, sub_n, cache=local_cache)
        s2 = _get_subcomm(world, sub_n, cache=local_cache)
        assert s1 is s2 and len(local_cache) == 1
