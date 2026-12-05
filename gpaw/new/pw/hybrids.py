from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from math import pi
from pathlib import Path
from time import time
from typing import IO, TYPE_CHECKING
import weakref

import numpy as np
from ase.units import Ha
from scipy.linalg.blas import get_blas_funcs

from gpaw.core import PWArray, PWDesc, UGArray, UGDesc
from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution)
from gpaw.core.pwacf import PWAtomCenteredFunctions
from gpaw.mpi import serial_comm
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.logger import Logger
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.new.xc import create_functional
from gpaw.setup import Setups
from gpaw.utilities import pack_density, unpack_hermitian
from gpaw.utilities.blas import mmm

if TYPE_CHECKING:
    from gpaw.dft import DFT


@dataclass
class Psit:
    ut_nR: UGArray
    P_ani: AtomArrays
    f_n: np.ndarray
    kpt_c: np.ndarray
    Q_aniL: dict[int, np.ndarray]
    spin: int
    dP_anvi: AtomArrays | None = None  # used for forces


def truncated_coulomb(cell_cv,
                      bz,
                      omega: float = 0.11,
                      yukawa: bool = False) -> Callable[[PWDesc], np.ndarray]:
    """Fourier transform of truncated Coulomb.

    For the yukawa=False case, we have in real space:::

        erfc(ωr)
        --------.
           r

    In reciprocal space:::

        4π             _ _ 2     2
      ------(1 - exp(-(G+k) /(4 ω )))
       _ _ 2
      (G+k)

    (G+k=0 limit is pi/ω^2).
    """
    from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb

    if yukawa:
        return lambda pw: 2 * pi / (pw.ekin_G + 0.5 * omega**2)

    if omega != 0.0:
        def f(pw):
            G2_G = pw.ekin_G * 2
            v_G = 4 * pi * (1 - np.exp(-G2_G / (4 * omega**2)))
            ok_G = G2_G > 1e-10
            v_G[ok_G] /= G2_G[ok_G]
            v_G[~ok_G] = pi / omega**2
            return v_G
        return f

    wstc = WignerSeitzTruncatedCoulomb(cell_cv, bz.size_c)
    return lambda pw: wstc.get_potential_new(pw)


def ibz2bz(ibzwfs: PWFDIBZWaveFunctions,
           setups: Setups,
           relpos_ac: np.ndarray,
           grid: UGDesc,
           plan,  # FFT-plan
           log: Logger | None = None,
           forces: bool = False) -> tuple[list[Psit], int]:
    """Compute BZ from IBZ and distribute."""
    log = log or Logger(None, None)
    nocc_s = ibzwfs.highest_occupied_bands()
    nocc = int(np.max(nocc_s))

    nspins = ibzwfs.nspins
    ibz = ibzwfs.ibz
    log(ibz)
    log('Occupied bands:', nocc)

    log('Transforming wave functions from IBZ to BZ: ', end='')
    t1 = time()
    nbzk = len(ibz.bz)
    comm = ibzwfs.comm
    symmetries = ibzwfs.ibz.symmetries
    rank_Ks = np.zeros((nbzk, nspins), int)
    kpt_Kc = np.zeros((nbzk, 3))
    psit_KsnG = {}
    for wfs1 in ibzwfs:
        wfs = wfs1.collect_bands_and_domain(0, nocc)
        if wfs is None:
            continue
        for K, k in enumerate(ibz.bz2ibz_K):
            if k != wfs.k:
                continue
            rank_Ks[K, wfs.spin] = comm.rank
            s = ibz.s_K[K]
            U_cc = symmetries.rotation_scc[s]
            complex_conjugate = ibz.time_reversal_K[K]
            assert isinstance(wfs, PWFDWaveFunctions)
            psit1_nG = wfs.psit_nX
            assert isinstance(psit1_nG, PWArray)
            psit2_nG = psit1_nG.transform(U_cc, complex_conjugate)
            if wfs.spin == 0:
                kpt_Kc[K] = psit2_nG.desc.kpt_c
            dk_c = psit2_nG.desc.kpt_c - ibz.bz.kpt_Kc[K]
            assert abs(dk_c - dk_c.round()).max() < 1e-8
            psit_KsnG[(K, wfs.spin)] = psit2_nG
    comm.sum(rank_Ks)
    comm.sum(kpt_Kc)
    t2 = time()
    log(f'{t2 - t1:.3f} seconds')

    nocc_total = nocc * nbzk
    blocksize = (nocc_total + comm.size - 1) // comm.size
    blocks = []
    for rank in range(comm.size):
        Ka, na = divmod(rank * blocksize, nocc)
        Kb, nb = divmod((rank + 1) * blocksize, nocc)
        for K in range(Ka, min(Kb, nbzk)):
            blocks.append((rank, K, (na, nocc)))
            na = 0
        if nb > na and Kb < nbzk:
            blocks.append((rank, Kb, (na, nb)))

    log('Distributing wave functions and iFFT-ing to real space: ', end='')
    t1 = time()
    requests = []
    for rank, KK, (na, nb) in blocks:
        if rank == comm.rank:
            continue
        for spin in range(nspins):
            psit_nG = psit_KsnG.get((KK, spin))
            if psit_nG is not None:
                tag = (KK * nspins + spin) % 32767
                requests.append(
                    comm.send(psit_nG.data[na:nb], rank,
                              block=False, tag=tag))

    occ_skn = ibzwfs.get_all_occs(broadcast=True)

    pw = ibzwfs._wfs_u[0].psit_nX.desc.new(comm=None)

    mypsits = []
    for rank, K, (na, nb) in blocks:
        if rank != comm.rank:
            continue
        pt_aiG = None
        for spin in range(nspins):
            if rank_Ks[K, spin] == rank:
                psit_nG = psit_KsnG[(K, spin)][na:nb]
            else:
                psit_nG = pw.new(kpt=kpt_Kc[K]).empty(nb - na)
                tag = (K * nspins + spin) % 32767
                comm.receive(psit_nG.data, rank_Ks[K, spin],
                             tag=tag)
            pt_aiG = pt_aiG or psit_nG.desc.atom_centered_functions(
                [setup.pt_j for setup in setups],
                relpos_ac)
            P_ani = pt_aiG.integrate(psit_nG)
            psit_nR = psit_nG.ifft(grid=grid, plan=plan, periodic=False)
            Q_aniL = {a: np.einsum('ijL, nj -> niL',
                                   setup.Delta_iiL, P_ani[a].conj())
                      for a, setup in enumerate(setups)}
            k = ibz.bz2ibz_K[K]
            f_n = occ_skn[spin, k, na:nb]
            psit = Psit(psit_nR, P_ani, f_n, psit_nG.desc.kpt_c, Q_aniL, spin)
            if forces:
                psit.dP_anvi = pt_aiG.derivative(psit_nG)
            mypsits.append(psit)

    comm.waitall(requests)

    t2 = time()
    log(f'{t2 - t1:.3f} seconds')

    return mypsits, nocc


class PWHybridHamiltonian(PWHamiltonian):
    band_local = False

    def __init__(self,
                 grid: UGDesc,
                 pw: PWDesc,
                 xc,
                 setups: Setups,
                 relpos_ac,
                 log,
                 bz,
                 kpt_comm,
                 band_comm,
                 comm):
        super().__init__(grid, pw.dtype, blocksize=1)
        self.pw = pw
        self.exx_fraction = xc.exx_fraction
        self.xc = xc
        self.kpt_comm = kpt_comm
        self.band_comm = band_comm
        self.comm = comm
        self.log = log
        self.delta_aiiL = [setup.Delta_iiL for setup in setups]
        self.relpos_ac = relpos_ac
        self.setups = setups
        self.nbzk = len(bz)
        self.real = np.issubdtype(pw.dtype, np.floating)
        self.zaxpy = get_blas_funcs('axpy', dtype=complex)

        # Stuff for PAW core-core, core-valence and valence-valence correctios:
        self.exx_cc = sum(setup.ExxC for setup in setups) * self.exx_fraction
        self.VC_aii = [unpack_hermitian(setup.X_p * self.exx_fraction)
                       for setup in setups]
        self.delta_aiiL = [setup.Delta_iiL for setup in setups]
        self.VV_app = [setup.M_pp * self.exx_fraction for setup in setups]

        # Globally distributed wave functions:
        self.mypsits: list[Psit] = []

        # Cached potential for gamma-point calculation:
        self.coulomb = truncated_coulomb(
            grid.cell_cv, bz, xc.exx_omega, xc.exx_yukawa)

        self.nupdates = 0
        self.devc = np.nan
        self.devv = np.nan
        self.evv = np.nan
        self.dekin = np.nan

        self._batch_plan = None
        self._ghat_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ghat_cache_maxsize = 512
        self._ghat_cache_bytes = 0
        self._ghat_cache_maxbytes = 256 * 1024 * 1024
        self._serial_atom_layout = AtomArraysLayout(
            [setup.ni for setup in setups],
            AtomDistribution.from_number_of_atoms(len(setups), serial_comm),
            dtype=pw.dtype)
        self._ace_ops: dict[tuple[tuple[float, ...], int], tuple] = {}
        self._ace_keys: set[tuple[tuple[float, ...], int]] = set()
        self._ace_ibzwfs_ref: weakref.ref | None = None
        self._ace_has_occs = False
        self._ace_enabled = True

    def _get_batch_plan(self):
        if self._batch_plan is None:
            bytes_per_grid = max(
                1,
                int(np.prod(self.grid_local.size_c)) *
                np.dtype(self.pw.dtype).itemsize)
            batch_b = max(1, min(16, (32 * 1024**2) // bytes_per_grid))
            if batch_b == 1:
                self._batch_plan = self.plan
            else:
                self._batch_plan = self.grid_local.fft_plans(
                    xp=self._xp, blocksize=batch_b)
        return self._batch_plan

    def _get_ghat(self, pw: PWDesc):
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype)
        cached = self._ghat_cache.get(key)
        if cached is not None:
            self._ghat_cache.move_to_end(key)
            return cached
        ghat_aLG = self.setups.create_compensation_charges(pw, self.relpos_ac)
        ghat_aLG._lazy_init()
        ghat_GA = ghat_aLG._lfc.expand(cc=not self.real)
        cached = (ghat_aLG, ghat_GA)
        entry_bytes = int(ghat_GA.nbytes)
        if entry_bytes <= self._ghat_cache_maxbytes:
            self._ghat_cache[key] = cached
            self._ghat_cache_bytes += entry_bytes
            while self._ghat_cache and (
                    len(self._ghat_cache) > self._ghat_cache_maxsize or
                    self._ghat_cache_bytes > self._ghat_cache_maxbytes):
                _, (_, old_GA) = self._ghat_cache.popitem(last=False)
                self._ghat_cache_bytes = max(
                    0, self._ghat_cache_bytes - int(old_GA.nbytes))
        return cached

    def update_wave_functions(self,
                              ibzwfs: PWFDIBZWaveFunctions,
                              forces=False) -> None:
        """Compute BZ from IBZ and distribute over the entire world!"""
        self.mypsits, _ = ibz2bz(
            ibzwfs, self.setups, self.relpos_ac, self.grid_local,
            self._get_batch_plan(),
            self.log if self.nupdates == 0 else None, forces)
        self._ace_ops.clear()
        self._ace_keys.clear()
        self._ace_ibzwfs_ref = None
        self._ace_enabled = not forces
        self._ace_has_occs = bool(ibzwfs.has_occs)
        if self._ace_has_occs and not forces:
            self._ace_ibzwfs_ref = weakref.ref(ibzwfs)
            for wfs in ibzwfs:
                kkey = tuple(np.round(wfs.psit_nX.desc.kpt_c, 12))
                self._ace_keys.add((kkey, wfs.spin))
        self.devc = 0.0
        self.devv = 0.0
        self.evv = 0.0
        self.dekin = 0.0
        self.nupdates += 1

    def hybrid_energy_contributions(self) -> tuple[float, float, float, float]:
        devc = self.comm.sum_scalar(self.devc)
        devv = self.comm.sum_scalar(self.devv)
        dekin = -devc - 2 * devv
        energies = (self.exx_cc,
                    devc,
                    devv + self.evv,
                    dekin + self.dekin)
        self.devc = np.nan
        self.devv = np.nan
        self.evv = np.nan
        self.dekin = np.nan
        return energies

    def move(self, relpos_av: np.ndarray) -> None:
        self.relpos_ac = relpos_av
        self._ghat_cache.clear()
        self._ghat_cache_bytes = 0
        self._ace_ops.clear()
        self._ace_keys.clear()
        self._ace_ibzwfs_ref = None

    def _build_ace_op(self,
                      psit_nG: PWArray,
                      W_nG: PWArray,
                      n_ace: int,
                      D_aii) -> tuple:
        """Build ACE operator from exact V_EXX |psit> via Hermitian eigh."""
        bcomm = psit_nG.comm
        domain_comm = psit_nG.desc.comm
        if bcomm.size == 1:
            psit_ace = psit_nG[:n_ace]
            W_ace = W_nG[:n_ace]
        else:
            dims0 = psit_nG.dims[0]
            mydims0 = (dims0 + bcomm.size - 1) // bcomm.size
            counts = []
            for r in range(bcomm.size):
                d1 = min(r * mydims0, dims0)
                d2 = min((r + 1) * mydims0, dims0)
                counts.append(max(0, min(d2, n_ace) - d1))
            max_c = max(counts)
            my_c = counts[bcomm.rank]
            my_nG = psit_nG.myshape[0]
            s_psi = np.zeros((max_c, my_nG), dtype=psit_nG.data.dtype)
            s_W = np.zeros((max_c, my_nG), dtype=W_nG.data.dtype)
            if my_c > 0:
                s_psi[:my_c] = psit_nG.data[:my_c]
                s_W[:my_c] = W_nG.data[:my_c]
            all_psi = np.empty((bcomm.size, max_c, my_nG),
                               dtype=psit_nG.data.dtype)
            all_W = np.empty((bcomm.size, max_c, my_nG),
                             dtype=W_nG.data.dtype)
            bcomm.all_gather(s_psi, all_psi)
            bcomm.all_gather(s_W, all_W)
            psi_list = [all_psi[r, :c] for r, c in enumerate(counts) if c > 0]
            W_list = [all_W[r, :c] for r, c in enumerate(counts) if c > 0]
            psi_data = (np.concatenate(psi_list, axis=0) if psi_list
                        else np.empty((0, my_nG), dtype=psit_nG.data.dtype))
            W_data = (np.concatenate(W_list, axis=0) if W_list
                      else np.empty((0, my_nG), dtype=W_nG.data.dtype))
            psit_ace = psit_nG.desc.from_data(psi_data)
            W_ace = W_nG.desc.from_data(W_data)

        M_mm = psit_ace.matrix_elements(W_ace, cc=False, domain_sum=True)
        M = 0.5 * (M_mm.data + M_mm.data.T.conj())
        real_dtype = np.empty(0, dtype=M.dtype).real.dtype
        if domain_comm.rank == 0:
            evals, Q = np.linalg.eigh(M)
        else:
            evals = np.empty(n_ace, dtype=real_dtype)
            Q = np.empty((n_ace, n_ace), dtype=M.dtype)
        if domain_comm.size > 1:
            domain_comm.broadcast(evals, 0)
            domain_comm.broadcast(Q, 0)

        max_abs = float(np.max(np.abs(evals))) if evals.size else 0.0
        tol = max(1e-12 * max_abs, 1e-14)
        keep = np.abs(evals) > tol
        if not np.any(keep):
            U_kG = psit_ace.desc.empty(0)
            sign_k = np.empty(0, dtype=np.float64)
        else:
            evals_k = evals[keep]
            Q_k = Q[:, keep]
            sign_k = np.sign(evals_k).astype(np.float64)
            C_nk = np.ascontiguousarray(
                Q_k / np.sqrt(np.abs(evals_k))[None, :])
            is_real = np.issubdtype(psit_nG.desc.dtype, np.floating)
            U_kG = psit_ace.desc.empty(len(sign_k))
            if U_kG.myshape[0] > 0:
                if is_real:
                    mmm(1.0, np.ascontiguousarray(C_nk.T), 'N',
                        W_ace.data.view(float), 'N',
                        0.0, U_kG.data.view(float))
                else:
                    mmm(1.0, np.ascontiguousarray(C_nk.T), 'N',
                        W_ace.data, 'N', 0.0, U_kG.data)
        meta = (float(psit_nG.desc.ecut), psit_nG.desc.dtype,
                psit_nG.desc.comm.size, D_aii.data.copy())
        return (U_kG, sign_k, meta)

    def _apply_ace(self,
                   ace_op: tuple,
                   psit2_nG: PWArray,
                   Htpsit2_nG: PWArray) -> None:
        U_kG, sign_k, _ = ace_op
        if len(sign_k) == 0 or psit2_nG.mydims[0] == 0:
            return
        phi_local = psit2_nG.desc.from_data(psit2_nG.data)
        X_km = U_kG.matrix_elements(phi_local, cc=False, domain_sum=True)
        X_km.data *= sign_k[:, None]
        X_mk = np.ascontiguousarray(X_km.data.T)
        if U_kG.myshape[0] == 0:
            return
        is_real = np.issubdtype(psit2_nG.desc.dtype, np.floating)
        if is_real:
            mmm(1.0, X_mk, 'N', U_kG.data.view(float), 'N',
                1.0, Htpsit2_nG.data.view(float))
        else:
            mmm(1.0, X_mk, 'N', U_kG.data, 'N',
                1.0, Htpsit2_nG.data)

    def apply_orbital_dependent(self,
                                ibzwfs: IBZWaveFunctions,
                                D_asii: AtomArrays,
                                psit2_nG: XArray,
                                spin: int,
                                Htpsit2_nG: XArray | None = None,
                                calculate_energy: bool = False,
                                F_av: np.ndarray | None = None) -> None:
        from gpaw.hybrids.paw import pawexxvv

        assert isinstance(psit2_nG, PWArray)
        assert Htpsit2_nG is None or isinstance(Htpsit2_nG, PWArray)
        assert isinstance(ibzwfs, PWFDIBZWaveFunctions)

        if D_asii.layout.atomdist.comm.size != ibzwfs.atomdist.comm.size:
            D_asii = D_asii.redist(
                ibzwfs.atomdist, serial_comm, ibzwfs.kpt_band_comm)

        if F_av is not None:
            F1_av = np.zeros_like(F_av)
        else:
            F1_av = None

        # Find projectors and k-point weight for psit2_nG:
        for u, wfs in enumerate(ibzwfs):
            if wfs.spin != spin:
                continue
            if np.allclose(wfs.psit_nX.desc.kpt_c, psit2_nG.desc.kpt_c):
                pt_aiG = wfs.pt_aiX
                assert isinstance(pt_aiG, PWAtomCenteredFunctions)
                kweight = wfs.weight
                break
        else:  # no break
            assert False, f'k-point not found: {psit2_nG.desc.kpt_c}'

        D_aii = D_asii[:, spin].copy()
        if ibzwfs.nspins == 1:
            D_aii = D_aii.copy()
            D_aii.data *= 0.5

        # PAW-corrections:
        V_aii = D_aii.new()
        for a, D_ii in D_aii.items():
            VV_ii = pawexxvv(self.VV_app[a], D_ii)
            VC_ii = self.VC_aii[a]
            V_ii = -VC_ii - 2 * VV_ii
            V_aii[a] = V_ii
            if not calculate_energy:
                continue
            if wfs.k > 0 or self.band_comm.rank > 0:
                # Doesn't depend on k
                continue
            if wfs.weight == 0.0:
                # zero-padding
                continue
            ec = (D_ii * VC_ii).sum()
            ev = (D_ii * VV_ii).sum()
            self.devv -= ev * ibzwfs.spin_degeneracy
            self.devc -= ec * ibzwfs.spin_degeneracy

        kkey = tuple(np.round(psit2_nG.desc.kpt_c, 12))
        ace_key = (kkey, spin)
        ace_op = self._ace_ops.get(ace_key)
        ace_active = (
            self._ace_enabled and
            self._ace_has_occs and
            'update_wave_functions' not in self.__dict__ and
            self._ace_ibzwfs_ref is not None and
            self._ace_ibzwfs_ref() is ibzwfs)

        can_use_ace = (
            not calculate_energy and
            F1_av is None and
            Htpsit2_nG is not None and
            ace_active and
            ace_op is not None and
            psit2_nG.desc.ecut == ace_op[2][0] and
            psit2_nG.desc.dtype == ace_op[2][1] and
            psit2_nG.desc.comm.size == ace_op[2][2] and
            np.allclose(D_aii.data, ace_op[2][3], atol=1e-13, rtol=0.0))

        if (not calculate_energy and F1_av is None and
                Htpsit2_nG is not None and self.comm.size > 1):
            can_use_ace = bool(self.comm.min_scalar(int(can_use_ace)))

        if can_use_ace:
            assert ace_op is not None and Htpsit2_nG is not None
            self._apply_ace(ace_op, psit2_nG, Htpsit2_nG)
            return

        should_build_ace = (
            F1_av is None and
            Htpsit2_nG is not None and
            ace_active and
            ace_key in self._ace_keys and
            psit2_nG.dims == wfs.psit_nX.dims and
            psit2_nG.desc.comm.size == wfs.psit_nX.desc.comm.size)

        evv, W_nG = self._apply1(
            spin, D_aii, pt_aiG,
            psit2_nG, Htpsit2_nG,
            kweight, wfs.myocc_n, V_aii,
            calculate_energy, F1_av,
            return_exx=should_build_ace)

        if should_build_ace and W_nG is not None:
            self._ace_ops[ace_key] = self._build_ace_op(
                psit2_nG, W_nG, psit2_nG.dims[0], D_aii)

        evv *= 0.5 * ibzwfs.spin_degeneracy
        if calculate_energy:
            self.evv += evv
            self.dekin -= 2 * evv

        if F1_av is not None:
            assert F_av is not None
            F_av += ibzwfs.spin_degeneracy * F1_av

    def force_contribution(self,
                           ibzwfs: PWFDIBZWaveFunctions,
                           D_asii: AtomArrays) -> np.ndarray:
        from gpaw.hybrids.paw import pawexxvv

        self.update_wave_functions(ibzwfs, forces=True)

        F_av = np.zeros((len(D_asii), 3))
        spin_degeneracy = 2 // D_asii.dims[0]

        V_asii = D_asii.new()
        for a, D_sii in D_asii.items():
            for spin, D_ii in enumerate(D_sii):
                if spin_degeneracy == 2:
                    D_ii = 0.5 * D_ii
                VV_ii = pawexxvv(self.VV_app[a], D_ii)
                VC_ii = self.VC_aii[a]
                V_ii = -VC_ii - 2 * VV_ii
                V_asii[a][spin] = V_ii

        V_asii = V_asii.gather(broadcast=True)
        for a, V_sii in V_asii.items():
            for psit in self.mypsits:
                dP_anvi = psit.dP_anvi
                assert dP_anvi is not None
                force_v = np.einsum('ni, nvi, n -> v',
                                    psit.P_ani[a] @ V_sii[psit.spin],
                                    dP_anvi[a].conj(),
                                    psit.f_n).real
                F_av[a] += 2 * spin_degeneracy / self.nbzk * force_v

        for wfs in ibzwfs.zero_padded_iter():
            self.apply_orbital_dependent(
                ibzwfs, D_asii, wfs.psit_nX, wfs.spin,
                calculate_energy=False, F_av=F_av)

        self.comm.sum(F_av)
        return F_av

    def _apply1(self,
                spin: int,
                D_aii,
                pt_aiG: PWAtomCenteredFunctions,
                psit_nG: PWArray,
                Htpsit_nG: PWArray | None,
                kweight: float,
                f_n: np.ndarray,
                V_aii,
                calculate_energy: bool,
                F1_av=None,
                return_exx: bool = False):
        comm = self.comm
        band_comm = self.band_comm
        domain_comm = psit_nG.desc.comm

        P_ani = pt_aiG.integrate(psit_nG)

        V0_ani = P_ani.new()

        for a, D_ii in D_aii.items():
            V0_ani[a] = P_ani[a] @ V_aii[a]

        W_out_nG = None
        e = 0.0
        need_f2 = calculate_energy or F1_av is not None
        for krank in range(self.kpt_comm.size):
            for brank in range(band_comm.size):
                rank = (brank + krank * band_comm.size) * domain_comm.size
                if comm.size == 1:
                    psit2_nG = psit_nG[:]
                    P2_ani = AtomArrays(P_ani.layout,
                                        dims=(len(P_ani.data),),
                                        data=P_ani.data)
                    f2_n = f_n if need_f2 else np.empty(0, dtype=np.float64)
                    s = spin
                    w = kweight
                else:
                    meta = np.empty(7, dtype=np.float64)
                    psit2_nG = None
                    P2_ani = None
                    if krank == self.kpt_comm.rank and brank == band_comm.rank:
                        psit_g = psit_nG.gather()
                        P_g = P_ani.gather()
                        if psit_g is not None:
                            psit2_nG = psit_g[:]
                            P2_ani = AtomArrays(
                                P_g.layout,
                                dims=(len(P_g.data),),
                                data=np.ascontiguousarray(P_g.data))
                            kpt_c = psit2_nG.desc.kpt_c
                            meta[0] = float(len(psit2_nG))
                            meta[1:4] = kpt_c
                            meta[4] = float(spin)
                            meta[5] = float(kweight)
                            meta[6] = float(psit2_nG.desc.ecut)
                    comm.broadcast(meta, rank)
                    n_loc = int(round(meta[0]))
                    kpt_c = meta[1:4]
                    s = int(round(meta[4]))
                    w = float(meta[5])
                    ecut = float(meta[6])
                    if comm.rank != rank:
                        pw_b = psit_nG.desc.new(
                            ecut=ecut, kpt=kpt_c, comm=serial_comm)
                        psit2_nG = pw_b.empty(n_loc)
                        P2_ani = self._serial_atom_layout.empty(n_loc)
                        f2_n = (np.empty(n_loc, dtype=np.float64)
                                if need_f2 else np.empty(0, dtype=np.float64))
                    else:
                        f2_n = (np.ascontiguousarray(f_n, dtype=np.float64)
                                if need_f2 else np.empty(0, dtype=np.float64))
                    assert psit2_nG is not None and P2_ani is not None
                    if n_loc > 0:
                        comm.broadcast(psit2_nG.data, rank)
                        comm.broadcast(P2_ani.data, rank)
                        if need_f2:
                            comm.broadcast(f2_n, rank)

                need_potential = Htpsit_nG is not None or F1_av is not None
                V_nG = psit2_nG.new()
                V_nG.data[:] = 0.0
                V_ani = P2_ani.new()
                V_ani.data[:] = 0.0
                e += self._apply2(psit2_nG, P2_ani, s, V_nG, V_ani, f2_n,
                                  calculate_energy, w, F1_av,
                                  need_potential=need_potential) * w
                if Htpsit_nG is None:
                    continue
                if comm.size > 1:
                    comm.sum(V_nG.data, root=rank)
                    comm.sum(V_ani.data, root=rank)
                if krank == self.kpt_comm.rank:
                    if brank == band_comm.rank:
                        V2_nG = Htpsit_nG.new()
                        V2_nG.scatter_from(V_nG)
                        V2_ani = V0_ani.new()
                        V2_ani.scatter_from(V_ani)
                        V2_ani.data += V0_ani.data
                        if return_exx:
                            W_out_nG = V2_nG.copy()
                            pt_aiG.add_to(W_out_nG, V2_ani)
                            Htpsit_nG.data += W_out_nG.data
                        else:
                            Htpsit_nG.data += V2_nG.data
                            pt_aiG.add_to(Htpsit_nG, V2_ani)
        if return_exx:
            return e, W_out_nG
        return e, None

    def _apply2(self,
                psit2_nG: PWArray,
                P2_ani: AtomArrays,
                spin: int,
                Htpsit2_nG,
                V2_ani,
                f2_n: np.ndarray,
                calculate_energy: bool,
                w: float,
                F1_av=None,
                need_potential: bool = True) -> float:
        batch_plan = self._get_batch_plan()
        ut2_nR = self.grid_local.empty(len(psit2_nG))
        psit2_nG.ifft(out=ut2_nR, plan=batch_plan, periodic=False)

        e = 0.0
        pw2 = psit2_nG.desc
        for psit1 in self.mypsits:
            if psit1.spin == spin and np.any(psit1.f_n != 0.0):
                pw = pw2.new(kpt=pw2.kpt_c - psit1.kpt_c)
                v_G = self.coulomb(pw)
                e += self._apply3(
                    pw, v_G, psit1, ut2_nR, P2_ani, Htpsit2_nG, V2_ani, f2_n,
                    calculate_energy, F1_av, w,
                    need_potential=need_potential)

        e *= -self.exx_fraction / self.nbzk
        return self.comm.sum_scalar(e)

    def _apply3(self,
                pw: PWDesc,
                v_G: np.ndarray,
                psit1: Psit,
                ut2_nR: UGArray,
                P2_ani: AtomArrays,
                Htpsit2_nG: PWArray,
                V2_ani,
                f2_n: np.ndarray,
                calculate_energy: bool,
                F1_av: np.ndarray | None,
                w: float,
                need_potential: bool = True) -> float:
        ut1_nR = psit1.ut_nR
        Q1_aniL = psit1.Q_aniL
        f1_n = psit1.f_n
        ghat_aLG, ghat_GA = self._get_ghat(pw)
        N2 = len(ut2_nR)
        if N2 == 0:
            return 0.0
        Q_anL = ghat_aLG.layout.empty(N2)
        rhot2_nG = pw.empty(N2)
        batch_plan = self._get_batch_plan()
        B = batch_plan.blocksize or 1
        tmp_Q = batch_plan.tmp_Q
        tmp_R = batch_plan.tmp_R
        grid_shape = tmp_Q.shape[-3:]
        eikR_a = ghat_aLG._lfc.eikR_a
        pw2 = Htpsit2_nG.desc
        NR = int(np.prod(tmp_R.shape[-3:]))
        NG = pw.myshape[0]
        tmp_yG_buf = (np.empty((min(B, N2), NG), complex)
                      if calculate_energy else None)
        Q_G = pw.indices(grid_shape)
        Q2_G = pw2.indices(grid_shape)
        e = 0.0
        for n1, ut1_R in enumerate(ut1_nR.data):
            f1 = f1_n[n1]
            if f1 == 0.0:
                continue
            for a, Q1_niL in Q1_aniL.items():
                Q_anL[a] = P2_ani[a] @ Q1_niL[n1] * eikR_a[a].conj()
            if self.real:
                mmm(1.0 / pw.dv, Q_anL.data, 'N', ghat_GA, 'T',
                    0.0, rhot2_nG.data.view(float))
            else:
                mmm(1.0 / pw.dv, Q_anL.data, 'N', ghat_GA, 'C',
                    0.0, rhot2_nG.data)
            ut1_conj = ut1_R if self.real else ut1_R.conj()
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
                    rhot_yG *= v_G
                else:
                    assert tmp_yG_buf is not None
                    tmp_yG = tmp_yG_buf[:ny]
                    tmp_yG[:] = rhot_yG
                    rhot_yG *= v_G
                    e12_y = np.einsum('nG, nG -> n',
                                      tmp_yG.view(float),
                                      rhot_yG.view(float))
                    if self.real and NG > 0:
                        e12_y = (2.0 * e12_y -
                                 (tmp_yG[:, 0] * rhot_yG[:, 0]).real)
                    e += float(e12_y @ f2_n[b1:b2]) * f1 * pw.dv
            if not need_potential:
                continue
            if F1_av is not None:
                forces(ghat_aLG, rhot2_nG, P2_ani,
                       Q_anL,
                       f1, f2_n, self.nbzk, self.delta_aiiL,
                       psit1.dP_anvi,
                       n1, eikR_a, F1_av, w, self.exx_fraction)
                continue
            if self.real:
                ghat_GA[0] *= 0.5
                try:
                    mmm(2.0, rhot2_nG.data.view(float), 'N', ghat_GA, 'N',
                        0.0, Q_anL.data)
                finally:
                    ghat_GA[0] *= 2.0
            else:
                mmm(1.0, rhot2_nG.data, 'N', ghat_GA, 'N', 0.0, Q_anL.data)
            x = self.exx_fraction * f1 / self.nbzk
            scale_x = -x / NR
            for b1 in range(0, N2, B):
                b2 = min(b1 + B, N2)
                ny = b2 - b1
                tmp_yR = tmp_R[:ny] if has_bs else tmp_R[np.newaxis]
                tmp_yQ = tmp_Q[:ny] if has_bs else tmp_Q[np.newaxis]
                batch_plan.ifft_sphere(
                    rhot2_nG.data[b1:b2] if has_bs else rhot2_nG.data[b1], pw)
                tmp_yR *= ut1_R.data
                batch_plan.fft(ny if has_bs else None)
                v2_yG = tmp_yQ.reshape((ny, -1))[:, Q2_G]
                Htpsit2_nG.data[b1:b2] += scale_x * v2_yG
            for a, Q1_niL in Q1_aniL.items():
                V2_ani[a] -= x * Q_anL[a] @ Q1_niL[n1].T.conj() * eikR_a[a]
        return e


def forces(ghat_aLG, vrhot2_nG, P2_ani, Q2_anL, f1, f2_n, nbzk, delta_aiiL,
           dP_anvi, n1, eikR_a, F_av, w, exx_fraction):
    f12_n = f1 * f2_n
    w *= 1 / nbzk * exx_fraction * 4
    for a, F_nvL in ghat_aLG.derivative(vrhot2_nG).items():
        F_av[a] -= 0.25 * w * np.einsum('n, nL, nvL -> v',
                                        f12_n,
                                        (Q2_anL[a] * eikR_a[a]).conj(),
                                        F_nvL).real
    for a, F_nL in ghat_aLG.integrate(vrhot2_nG).items():
        F_iin = delta_aiiL[a] @ F_nL.T
        F_av[a] -= 0.5 * w * np.einsum('ijn, vi, nj, n -> v',
                                       F_iin,
                                       dP_anvi[a][n1],
                                       P2_ani[a].conj(),
                                       f12_n).real


def non_self_consistent_hybrid_xc_energy(
    dft: DFT,
    xc: str,
    *,
    log: str | Path | IO[str] | Logger | None = '-') -> np.ndarray:
    """
    The returned energy contributions are (in eV):

    1. DFT total free energy (not extrapolated to zero smearing)
    2. minus DFT XC energy
    3. Hybrid semi-local XC energy
    4. EXX core-core energy
    5. EXX valence-core energy
    6. EXX valence-valence energy
    """
    if not isinstance(log, Logger):
        log = Logger(log, comm=dft.comm)

    ibzwfs = dft.ibzwfs

    exx = create_functional({'name': xc, 'backend': 'pw'},
                            dft.pot_calc.fine_grid)

    hybham = PWHybridHamiltonian(
        dft.density.grid,
        next(iter(ibzwfs)).psit_nX.desc,
        exx,
        dft.setups,
        dft.relpos_ac,
        log,
        ibzwfs.ibz.bz,
        ibzwfs.kpt_comm,
        ibzwfs.band_comm,
        dft.comm)

    ibzwfs.make_sure_wfs_are_read_from_gpw_file()

    assert isinstance(ibzwfs, PWFDIBZWaveFunctions)
    hybham.update_wave_functions(ibzwfs)

    edft = dft.energies.total_extrapolated
    exc = dft.energies._energies['xc']
    log(f'DFT energy: {edft * Ha} eV')
    log(f'minus DFT-XC energy: {-exc * Ha} eV')

    log('Semi-local contribution:', end=' ', flush=True)
    t1 = time()
    semilocal_energy = _semilocal_xc_energy(dft, xc)
    t2 = time()
    log(f'{semilocal_energy * Ha:.3f} eV ({t2 - t1:.3f} seconds)')

    log('Calculating EXX contributions:', end=' ', flush=True)
    for wfs in ibzwfs.zero_padded_iter():
        hybham.apply_orbital_dependent(
            ibzwfs,
            dft.density.D_asii,
            wfs.psit_nX,
            spin=wfs.spin,
            calculate_energy=True)
    t3 = time()
    log(f'{t3 - t2:.3f} seconds')

    ecc, evc, evv, _ = hybham.hybrid_energy_contributions()
    log(f'Core-core contribution:       {ecc * Ha:12.3f}')
    log(f'Valence-core contribution:    {evc * Ha:12.3f}')
    log(f'Valence-valence contribution: {evv * Ha:12.3f}', flush=True)

    return np.array(
        [dft.energies.total_extrapolated,
         -dft.energies._energies['xc'],
         semilocal_energy,
         ecc,
         evc,
         evv]) * Ha


def _semilocal_xc_energy(dft: DFT,
                         xc: str) -> float:
    from gpaw.hybrids import parse_name
    semilocal_xc_name, exx_fraction, exx_omega, yukawa = parse_name(xc)
    fine_grid = dft.pot_calc.fine_grid
    slxc = create_functional(semilocal_xc_name, fine_grid)
    nt_sr = dft.density.nt_sR.interpolate(grid=fine_grid)
    energy = 0.0
    for a, D_sii in dft.density.D_asii.items():
        D_sp = np.array([pack_density(D_ii.real) for D_ii in D_sii])
        energy += slxc.calculate_paw_correction(dft.setups[a], D_sp)
    energy = dft.density.comm.sum_scalar(energy)
    energy += slxc.calculate(nt_sr)[0]
    return energy
