"""Non self-consistent HSE06 eigenvalues."""
from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from time import time
from typing import IO, TYPE_CHECKING

import numpy as np
from ase.units import Ha

from gpaw.core import PWArray, PWDesc, UGArray
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution)
from gpaw.gpu import as_np
from gpaw.mpi import serial_comm
from gpaw.new import zips as zip
from gpaw.new.brillouin import MonkhorstPackKPoints
from gpaw.new.c import add_to_density
from gpaw.new.density import Density
from gpaw.new.logger import Logger
from gpaw.new.pw.hybrids import (Psit, _apply_pw_sym_array,
                                 _compute_pw_sym_map, _ghat_forward,
                                 build_little_group_data, ibz2bz,
                                 truncated_coulomb)
from gpaw.new.pw.pot_calc import PlaneWavePotentialCalculator
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions
from gpaw.new.xc import create_functional
from gpaw.setup import Setups
from gpaw.utilities import pack_density, unpack_hermitian

if TYPE_CHECKING:
    from gpaw.dft import DFT


def _slice_preserves_degeneracy(full_eig: np.ndarray, na: int, nb: int,
                                tol: float = 1e-3) -> bool:
    if na == 0 and nb == len(full_eig):
        return True
    inside = full_eig[na:nb]
    if inside.size == 0:
        return True
    outside = np.concatenate([full_eig[:na], full_eig[nb:]])
    if outside.size == 0:
        return True
    diff = np.abs(inside[:, None] - outside[None, :])
    return bool(np.min(diff) > tol)


def _degenerate_groups(
    eig_n: np.ndarray, tol: float = 1e-3
) -> list[list[int]]:
    n = len(eig_n)
    if n <= 1:
        return []
    order = np.argsort(eig_n)
    groups: list[list[int]] = []
    cur = [int(order[0])]
    for idx in order[1:]:
        idx_i = int(idx)
        if abs(eig_n[idx_i] - eig_n[cur[-1]]) < tol:
            cur.append(idx_i)
        else:
            if len(cur) > 1:
                groups.append(cur)
            cur = [idx_i]
    if len(cur) > 1:
        groups.append(cur)
    return groups


class NonSelfConsistentHybridXCCalculator:
    @classmethod
    def from_dft_calculation(cls,
                             dft: DFT,
                             xc: str,
                             *,
                             log: str | Path | IO[str] | None = '-'
                             ) -> NonSelfConsistentHybridXCCalculator:
        """Create HSE06-eigenvalue calculator from DFT calculation."""
        return cls(dft.ibzwfs,  # type: ignore [arg-type]
                   dft.density,
                   dft.pot_calc,
                   dft.setups,
                   dft.relpos_ac,
                   xc,
                   log)

    def __init__(self,
                 ibzwfs: PWFDIBZWaveFunctions,
                 density: Density,
                 pot_calc: PlaneWavePotentialCalculator,
                 setups: Setups,
                 relpos_ac: np.ndarray,
                 xc: str,
                 log: str | Path | IO[str] | None = '-'):
        from gpaw.hybrids import parse_name
        from gpaw.hybrids.paw import pawexxvv
        assert isinstance(ibzwfs, PWFDIBZWaveFunctions)
        semilocal_xc_name, self.exx_fraction, exx_omega, yukawa = \
            parse_name(xc)
        self.comm = ibzwfs.comm
        self.log = Logger(log, self.comm)
        self.grid = density.nt_sR.desc.new(dtype=ibzwfs.dtype, comm=None)
        self.delta_aiiL = [setup.Delta_iiL for setup in setups]
        self.nbzk = len(ibzwfs.ibz.bz)
        xp = np
        bytes_per_grid = max(
            1,
            int(np.prod(self.grid.size_c)) * np.dtype(ibzwfs.dtype).itemsize)
        batch_b = max(1, min(16, (32 * 1024**2) // bytes_per_grid))
        self.plan = self.grid.fft_plans(xp=xp, blocksize=batch_b)
        self._ghat_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ghat_cache_bytes = 0
        self._ghat_cache_maxbytes = 128 * 1024 * 1024
        self._serial_atom_layout = AtomArraysLayout(
            [setup.ni for setup in setups],
            AtomDistribution.from_number_of_atoms(len(setups), serial_comm),
            dtype=ibzwfs.dtype)

        self.mypsits, self.nocc = ibz2bz(
            ibzwfs, setups, relpos_ac, self.grid, self.plan, self.log, xp=xp)
        for psit in self.mypsits:
            if psit.ut_nR.xp is not np:
                psit.ut_nR = psit.ut_nR.to_xp(np)
                psit.P_ani = psit.P_ani.to_xp(np)
                psit.Q_aniL = {a: as_np(q) for a, q in psit.Q_aniL.items()}
        self._lg_data = build_little_group_data(ibzwfs.ibz)
        self._pw_sym_cache: dict[tuple, tuple] = {}

        self.ghat_aLR = setups.create_compensation_charges(
            self.grid, relpos_ac)
        self.relpos_ac = relpos_ac
        self.setups = setups

        # self.dxc_sR is the xc-potential from the self-consistent
        # DFT calculation.
        # self.dhyb_sR is the xc-potential from the semi-local part
        # of the hybrid functional (for EXX, this will be all zeros).
        # self.dxc_asii and self.dhyb_asii are the corresponding PAW
        # corrections.
        (self.dxc_sR, self.dhyb_sR, self.dxc_asii, self.dhyb_asii,
         self.dedtaut_xc_sR, self.dedtaut_hyb_sR) = \
            nsc_corrections(density, pot_calc, semilocal_xc_name)

        for a, D_sii in density.D_asii.items():
            setup = setups[a]
            # Valence-core EXX PAW-corrections:
            VC_ii = unpack_hermitian(setup.X_p * self.exx_fraction)
            for D_ii, dhyb_ii in zip(as_np(D_sii), self.dhyb_asii[a]):
                # Valence-valence EXX PAW-corrections:
                VV_ii = self.exx_fraction * (
                    pawexxvv(2 * setup.M_pp, D_ii / ibzwfs.spin_degeneracy))
                dhyb_ii -= VC_ii + VV_ii

        mp = ibzwfs.ibz.bz
        assert isinstance(mp, MonkhorstPackKPoints)
        self.coulomb = truncated_coulomb(
            self.grid.cell_cv, mp, exx_omega, yukawa)

    def calculate(self,
                  ibzwfs: PWFDIBZWaveFunctions,
                  na: int = 0,
                  nb: int = 0,
                  ibz_indices: Sequence[int] | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate eigenvalues at several k-points.

        Returns DFT and HSE06 eigenvalues in eV.
        """
        eig_sin, dxc_sin, dhyb_sin = self._calculate(
            ibzwfs, na, nb, ibz_indices)
        return eig_sin, eig_sin - dxc_sin + dhyb_sin

    def _calculate(self,
                   ibzwfs: PWFDIBZWaveFunctions,
                   na: int = 0,
                   nb: int = 0,
                   ibz_indices: Sequence[int] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nb = nb if nb > 0 else ibzwfs.nbands + nb

        comm = self.comm
        domain_comm = ibzwfs.domain_comm
        band_comm = ibzwfs.band_comm
        kpt_comm = ibzwfs.kpt_comm

        if ibz_indices is None:
            ibz_indices = range(len(ibzwfs.ibz))
        nkpts = len(ibz_indices)

        comm_rank_is = np.zeros((nkpts, ibzwfs.nspins), int)
        for i, k in enumerate(ibz_indices):
            for spin in range(ibzwfs.nspins):
                if ibzwfs.rank_ks[k, spin] == kpt_comm.rank:
                    if band_comm.rank == 0 and domain_comm.rank == 0:
                        comm_rank_is[i, spin] = comm.rank
        comm.sum(comm_rank_is)

        self.log('Calculating eigenvalues:')
        self.log('  k-points:', nkpts)
        self.log(f'  Bands: {na}-{nb - 1} (inclusive)')

        tb = 0.0
        t1 = time()
        eig_isn = []  # self-consistent DFT eigenvalues
        dxc_isn = []  # DFT eigenvalue changes
        dhyb_isn = []  # Hybrid eigenvalue changes
        pw_base = next(iter(ibzwfs)).psit_nX.desc
        for i, k in enumerate(ibz_indices):
            eig_sn = []
            dxc_sn = []
            dhyb_sn = []
            for spin in range(ibzwfs.nspins):
                tb -= time()
                root_rank = int(comm_rank_is[i, spin])
                if comm.size == 1:
                    wfs_full = ibzwfs._get_wfs(k, spin)
                    full_eig = as_np(wfs_full.eig_n) * Ha
                    wfs = wfs_full.collect_bands_and_domain(na, nb)
                    assert wfs is not None
                    psit_nG = wfs.psit_nX.to_xp(np)
                    P_ani = wfs.P_ani.to_xp(np)
                    eig_n = as_np(wfs.eig_n) * Ha
                    clusters_complete = _slice_preserves_degeneracy(
                        full_eig, na, nb)
                else:
                    meta = np.empty(7, dtype=np.float64)
                    psit_nG = None
                    P_ani = None
                    eig_n = None
                    if ibzwfs.rank_ks[k, spin] == kpt_comm.rank:
                        wfs_full = ibzwfs._get_wfs(k, spin)
                        wfs = wfs_full.collect_bands_and_domain(na, nb)
                        if wfs is not None:
                            psit_src = wfs.psit_nX.to_xp(np)
                            P_src = wfs.P_ani.to_xp(np)
                            psit_nG = psit_src[:]
                            P_ani = AtomArrays(
                                P_src.layout,
                                dims=(len(P_src.data),),
                                data=np.ascontiguousarray(P_src.data))
                            eig_n = np.ascontiguousarray(
                                as_np(wfs.eig_n) * Ha, dtype=np.float64)
                            full_eig = as_np(wfs_full.eig_n) * Ha
                            clusters_complete = _slice_preserves_degeneracy(
                                full_eig, na, nb)
                            meta[0] = float(len(psit_nG))
                            meta[1:4] = psit_nG.desc.kpt_c
                            meta[4] = float(spin)
                            meta[5] = float(psit_nG.desc.ecut)
                            meta[6] = 1.0 if clusters_complete else 0.0
                    comm.broadcast(meta, root_rank)
                    n_loc = int(round(meta[0]))
                    kpt_c = meta[1:4]
                    spin = int(round(meta[4]))
                    ecut = float(meta[5])
                    clusters_complete = bool(meta[6] > 0.5)
                    if comm.rank != root_rank:
                        pw_k = pw_base.new(
                            ecut=ecut, kpt=kpt_c, comm=serial_comm)
                        psit_nG = pw_k.empty(n_loc)
                        P_ani = self._serial_atom_layout.empty(n_loc)
                        eig_n = np.empty(n_loc, dtype=np.float64)
                    assert (psit_nG is not None and P_ani is not None and
                            eig_n is not None)
                    if n_loc > 0:
                        comm.broadcast(psit_nG.data, root_rank)
                        comm.broadcast(P_ani.data, root_rank)
                        comm.broadcast(eig_n, root_rank)
                tb += time()
                eig_sn.append(eig_n)
                dxc_n, dhyb_n = self.calculate_one_kpt(
                    psit_nG, P_ani, spin,
                    eig_n=eig_n,
                    use_little_group=clusters_complete)
                dxc_sn.append(dxc_n)
                dhyb_sn.append(dhyb_n)
            eig_isn.append(eig_sn)
            dxc_isn.append(dxc_sn)
            dhyb_isn.append(dhyb_sn)
        t2 = time()
        self.log(f'  Seconds: {t2 - t1:.3f} '
                 f'(wave-function broadcasting: {tb:.3f} seconds)')

        eig_sin = np.array(eig_isn).transpose((1, 0, 2))
        dxc_sin = np.array(dxc_isn).transpose((1, 0, 2))
        dhyb_sin = np.array(dhyb_isn).transpose((1, 0, 2))
        deig_sin = dhyb_sin - dxc_sin

        self.log('Eigenvalue shifts:')
        self.log(f'  min: {deig_sin.min():.3f} eV')
        self.log(f'  ave: {deig_sin.mean():.3f} eV')
        self.log(f'  max: {deig_sin.max():.3f} eV')

        return eig_sin, dxc_sin, dhyb_sin

    def calculate_one_kpt(self,
                          psit2_nG: PWArray,
                          P2_ani: AtomArrays,
                          spin: int,
                          eig_n: np.ndarray | None = None,
                          use_little_group: bool = False
                          ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate eigenvalue-contributions at one k-point.

        Returned eigenvalue-contributions are in eV.
        """
        ut2_nR = self.grid.empty(len(psit2_nG))
        psit2_nG.ifft(out=ut2_nR, plan=self.plan, periodic=False)

        dxc_n, dhyb_n = self._semi_local_xc_parts(ut2_nR, spin, psit2_nG)

        # PAW corrections:
        for a, dxc_sii in self.dxc_asii.items():
            P2_ni = P2_ani[a]
            dxc_n += np.einsum('ni, ij, nj -> n',
                               P2_ni.conj(), dxc_sii[spin], P2_ni).real
            dhyb_sii = self.dhyb_asii[a]
            dhyb_n += np.einsum('ni, ij, nj -> n',
                                P2_ni.conj(), dhyb_sii[spin], P2_ni).real

        domain_comm = self.dxc_asii.layout.atomdist.comm
        domain_comm.sum(dxc_n)
        domain_comm.sum(dhyb_n)

        pw2 = psit2_nG.desc
        kkey = tuple(np.round(pw2.kpt_c, 12))
        lg_entry = (self._lg_data.get(kkey)
                    if (use_little_group and eig_n is not None) else None)
        orbit_weights = lg_entry[0] if lg_entry is not None else None
        stab_ops = lg_entry[1] if lg_entry is not None else []
        deg_groups = (_degenerate_groups(eig_n)
                      if (orbit_weights is not None and len(stab_ops) > 1)
                      else [])
        if (orbit_weights is not None and len(stab_ops) > 1 and
                not self._verify_subspace_invariant(
                    pw2, psit2_nG.data, deg_groups, stab_ops)):
            orbit_weights = None
            stab_ops = []
            deg_groups = []
        M_grps = ([np.zeros((len(g), len(g)), dtype=complex)
                   for g in deg_groups]
                  if deg_groups else None)

        exx_n = np.zeros(len(psit2_nG))
        for psit1 in self.mypsits:
            if psit1.spin != spin:
                continue
            if orbit_weights is not None:
                w_k1 = orbit_weights.get(psit1.k_bz, 0)
                if w_k1 == 0:
                    continue
            else:
                w_k1 = 1
            pw = pw2.new(kpt=pw2.kpt_c - psit1.kpt_c)
            v_G = self.coulomb(pw)
            exx_n += self._exx_part(
                pw, v_G, psit1, ut2_nR, P2_ani,
                weight_k1=float(w_k1),
                deg_groups=deg_groups,
                M_grps=M_grps)
        exx_n *= -self.exx_fraction / self.nbzk
        self.comm.sum(exx_n)
        if M_grps is not None:
            for grp, M_grp in zip(deg_groups, M_grps):
                self.comm.sum(M_grp)
                M_sym = self._symmetrize_deg_block(
                    pw2, psit2_nG.data[grp], M_grp, stab_ops)
                exx_n[grp] = (
                    -self.exx_fraction / self.nbzk * np.diag(M_sym).real)
        dhyb_n += exx_n

        return dxc_n * Ha, dhyb_n * Ha

    def _symmetrize_deg_block(self,
                              pw: PWDesc,
                              psi_dG: np.ndarray,
                              M_dd: np.ndarray,
                              stab_ops: list) -> np.ndarray:
        is_real = np.issubdtype(pw.dtype, np.floating)
        if is_real:
            p_f = psi_dG.view(float)
            M_pw = 2.0 * (p_f @ p_f.T) - p_f[:, :1] @ p_f[:, :1].T
        else:
            M_pw = psi_dG.conj() @ psi_dG.T
        M_pw_inv = np.linalg.inv(M_pw)
        M_pw_inv_conj = M_pw_inv if is_real else M_pw_inv.conj()
        M_acc = np.zeros_like(M_dd)
        eye3 = np.eye(3, dtype=int)
        kkey = tuple(np.round(pw.kpt_c, 12))
        for s_idx, U_cc, t_c, complex_conjugate in stab_ops:
            if ((U_cc == eye3).all() and not complex_conjugate and
                    not np.any(t_c != 0.0)):
                M_acc += M_dd
                continue
            sym_key = (
                kkey, float(pw.ecut), pw.dtype, s_idx, complex_conjugate)
            sym_map = self._pw_sym_cache.get(sym_key)
            if sym_map is None:
                sym_map = _compute_pw_sym_map(
                    pw, U_cc, t_c, complex_conjugate, np)
                self._pw_sym_cache[sym_key] = sym_map
            G1_G2, outside, phase_G = sym_map
            psi_rot = _apply_pw_sym_array(
                psi_dG, G1_G2, outside, phase_G, is_real, complex_conjugate)
            if is_real:
                pr_f = psi_rot.view(float)
                O_dd = 2.0 * (pr_f @ p_f.T) - pr_f[:, :1] @ p_f[:, :1].T
            else:
                O_dd = psi_rot.conj() @ psi_dG.T
            if complex_conjugate and not is_real:
                C_eff = M_pw_inv_conj @ O_dd
                M_use = M_dd.conj()
            else:
                C_eff = M_pw_inv @ O_dd
                M_use = M_dd
            M_acc += C_eff.T.conj() @ M_use @ C_eff
        M_acc *= (1.0 / len(stab_ops))
        return M_acc

    def _verify_subspace_invariant(self,
                                   pw: PWDesc,
                                   psi_nG: np.ndarray,
                                   deg_groups: list[list[int]],
                                   stab_ops: list,
                                   tol: float = 1e-3) -> bool:
        """Return True iff every group in psi_nG is closed under stab_ops."""
        n = psi_nG.shape[0]
        if n == 0 or len(stab_ops) <= 1:
            return True
        is_real = np.issubdtype(pw.dtype, np.floating)
        eye3 = np.eye(3, dtype=int)
        kkey = tuple(np.round(pw.kpt_c, 12))
        grouped = {idx for grp in deg_groups for idx in grp}
        blocks = list(deg_groups) + [[i] for i in range(n) if i not in grouped]

        def _pw_gram(a, b):
            if is_real:
                af = a.view(float)
                bf = b.view(float)
                return 2.0 * (af @ bf.T) - af[:, :1] @ bf[:, :1].T
            return a.conj() @ b.T

        gram_blocks = []
        gram_inv_blocks = []
        for blk in blocks:
            M_bb = _pw_gram(psi_nG[blk], psi_nG[blk])
            try:
                M_inv = np.linalg.inv(M_bb)
            except np.linalg.LinAlgError:
                return False
            gram_blocks.append(M_bb)
            gram_inv_blocks.append(M_inv)

        for s_idx, U_cc, t_c, complex_conjugate in stab_ops:
            if ((U_cc == eye3).all() and not complex_conjugate and
                    not np.any(t_c != 0.0)):
                continue
            sym_key = (
                kkey, float(pw.ecut), pw.dtype, s_idx, complex_conjugate)
            sym_map = self._pw_sym_cache.get(sym_key)
            if sym_map is None:
                sym_map = _compute_pw_sym_map(
                    pw, U_cc, t_c, complex_conjugate, np)
                self._pw_sym_cache[sym_key] = sym_map
            G1_G2, outside, phase_G = sym_map
            for blk, M_bb, M_inv in zip(blocks, gram_blocks, gram_inv_blocks):
                psi_b = psi_nG[blk]
                psi_rot = _apply_pw_sym_array(
                    psi_b, G1_G2, outside, phase_G, is_real,
                    complex_conjugate)
                A_bb = _pw_gram(psi_rot, psi_b)
                proj_norm2 = np.diag((A_bb @ M_inv @ A_bb.T.conj()).real)
                ref_norm2 = np.maximum(np.diag(M_bb).real, 1e-12)
                if np.any(ref_norm2 - proj_norm2 > tol * ref_norm2):
                    return False
        return True

    def _get_ghat(self, pw: PWDesc):
        is_real = np.issubdtype(pw.dtype, np.floating)
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype)
        cached = self._ghat_cache.get(key)
        if cached is not None:
            self._ghat_cache.move_to_end(key)
            return cached
        ghat_aLG = self.setups.create_compensation_charges(pw, self.relpos_ac)
        ghat_aLG._lazy_init()
        nG = pw.myshape[0]
        nI = ghat_aLG._lfc.nI
        itemsize = np.dtype(float if is_real else complex).itemsize
        entry_bytes = int(nG) * int(nI) * itemsize
        if entry_bytes <= self._ghat_cache_maxbytes:
            ghat_GA = ghat_aLG._lfc.expand(cc=not is_real)
            entry_bytes = int(ghat_GA.nbytes)
            cached = (ghat_aLG, ghat_GA)
            if entry_bytes <= self._ghat_cache_maxbytes:
                self._ghat_cache[key] = cached
                self._ghat_cache_bytes += entry_bytes
                while (self._ghat_cache and
                       self._ghat_cache_bytes > self._ghat_cache_maxbytes):
                    _, (_, old_GA) = self._ghat_cache.popitem(last=False)
                    self._ghat_cache_bytes = max(
                        0, self._ghat_cache_bytes - int(old_GA.nbytes))
        else:
            tile_bytes = 32 * 1024 * 1024
            row_bytes = max(1, int(nI) * itemsize * (2 if is_real else 1))
            ghat_aLG._lfc.blocksize = max(1, tile_bytes // row_bytes)
            cached = (ghat_aLG, None)
        return cached

    def _exx_part(self,
                  pw: PWDesc,
                  v_G: np.ndarray,
                  psit1: Psit,
                  ut2_nR: UGArray,
                  P2_ani: AtomArrays,
                  weight_k1: float = 1.0,
                  deg_groups: list | None = None,
                  M_grps: list | None = None) -> np.ndarray:
        """EXX contribution from one k-point in the BZ."""
        ut1_nR = psit1.ut_nR
        Q1_aniL = psit1.Q_aniL
        f1_n = psit1.f_n
        is_real = np.issubdtype(pw.dtype, np.floating)
        ghat_aLG, ghat_GA = self._get_ghat(pw)
        N2 = len(ut2_nR)
        e_n = np.zeros(N2)
        if N2 == 0:
            return e_n
        Q_anL = ghat_aLG.layout.empty(N2)
        rhot_nG = pw.empty(N2)
        eikR_a = ghat_aLG._lfc.eikR_a
        B = self.plan.blocksize or 1
        tmp_Q = self.plan.tmp_Q
        tmp_R = self.plan.tmp_R
        grid_shape = tmp_Q.shape[-3:]
        NR = int(np.prod(grid_shape))
        NG = pw.myshape[0]
        Q_G = pw.indices(grid_shape)
        for n1, ut1_R in enumerate(ut1_nR.data):
            f1 = f1_n[n1]
            if f1 == 0.0:
                continue
            for a, Q1_niL in Q1_aniL.items():
                Q_anL[a] = P2_ani[a] @ Q1_niL[n1] * eikR_a[a].conj()
            ut1_conj = ut1_R if is_real else ut1_R.conj()
            for b1 in range(0, N2, B):
                b2 = min(b1 + B, N2)
                ny = b2 - b1
                tmp_yR = (tmp_R[:ny] if self.plan.blocksize is not None
                          else tmp_R[np.newaxis])
                tmp_yQ = (tmp_Q[:ny] if self.plan.blocksize is not None
                          else tmp_Q[np.newaxis])
                tmp_yR[:] = ut2_nR.data[b1:b2]
                tmp_yR *= ut1_conj
                self.plan.fft(ny if self.plan.blocksize is not None else None)
                rhot_nG.data[b1:b2] = (
                    tmp_yQ.reshape((ny, -1))[:, Q_G] * (1.0 / NR))
            _ghat_forward(ghat_aLG, ghat_GA, Q_anL.data, rhot_nG.data,
                          pw.dv, is_real, np, beta=1.0)
            rhot_xGz = rhot_nG.data.view(float).reshape((N2, NG, 2))
            e_cur = np.einsum('xGz, xGz, G -> x', rhot_xGz, rhot_xGz, v_G)
            if is_real and NG > 0:
                e_cur = 2.0 * e_cur - rhot_nG.data[:, 0].real**2 * v_G[0]
            w1 = weight_k1 * pw.dv * f1
            e_n += e_cur * w1
            if deg_groups and M_grps is not None:
                for grp, M_grp in zip(deg_groups, M_grps):
                    r_dG = rhot_nG.data[grp]
                    M_cur = (r_dG.conj() * v_G) @ r_dG.T
                    if is_real and NG > 0:
                        M_cur = (
                            2.0 * M_cur -
                            np.outer(r_dG[:, 0].real, r_dG[:, 0].real)
                            * v_G[0])
                    M_grp += M_cur * w1
        return e_n

    def _semi_local_xc_parts(
            self,
            ut2_nR: UGArray,
            spin: int,
            psit2_nG: PWArray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        dxc_n = np.zeros(len(ut2_nR))
        dhyb_n = np.zeros(len(ut2_nR))
        if self.dxc_sR is not None:
            dxc_R = self.dxc_sR[spin]
            dhyb_R = self.dhyb_sR[spin]
            dedtaut_xc_R = (None if self.dedtaut_xc_sR is None
                            else self.dedtaut_xc_sR[spin])
            dedtaut_hyb_R = (None if self.dedtaut_hyb_sR is None
                             else self.dedtaut_hyb_sR[spin])
            need_tau = (psit2_nG is not None and
                        (dedtaut_xc_R is not None or
                         dedtaut_hyb_R is not None))
            if need_tau:
                pw2 = psit2_nG.desc
                iG_vG = 1j * pw2.reciprocal_vectors().T
                dpsit_G = pw2.empty()
                dpsit_R = ut2_nR.desc.empty()
                grad2_R = ut2_nR.desc.new(dtype=float).empty()
            nt_R = ut2_nR.desc.new(dtype=float).empty()
            for n, ut_R in enumerate(ut2_nR.data):
                nt_R.data[:] = 0.0
                add_to_density(1.0, ut_R, nt_R.data)
                dxc_n[n] = dxc_R.integrate(nt_R)
                dhyb_n[n] = dhyb_R.integrate(nt_R)
                if need_tau:
                    grad2_R.data[:] = 0.0
                    coef_G = psit2_nG.data[n]
                    for v in range(3):
                        np.multiply(iG_vG[v], coef_G, out=dpsit_G.data)
                        dpsit_G.ifft(out=dpsit_R, plan=self.plan)
                        add_to_density(0.5, dpsit_R.data, grad2_R.data)
                    if dedtaut_xc_R is not None:
                        dxc_n[n] += dedtaut_xc_R.integrate(grad2_R)
                    if dedtaut_hyb_R is not None:
                        dhyb_n[n] += dedtaut_hyb_R.integrate(grad2_R)
        return dxc_n, dhyb_n


def nsc_corrections(density: Density,
                    pot_calc: PlaneWavePotentialCalculator,
                    semilocal_xc_name: str
                    ) -> tuple[UGArray | None, UGArray | None,
                               AtomArrays, AtomArrays,
                               UGArray | None, UGArray | None]:
    """Semi-local XC-potential corrections.

    Pseudo-part (calculated from ``density.nt_sR``):::

       ~     _
       v    (r)
        σ,XC

    and PAW corrections:::

        a     / a a a _   /~a a ~a _
       v    = |φ v φ dr - |φ v  φ dr,
        σij   / i σ j     / i σ  j

    using (calculated from ``density.D_asii``):::

        a    _
       v    (r)
        σ,XC
    """
    nt_sr = density.nt_sR.interpolate(grid=pot_calc.fine_grid)
    taut_sr = None
    xc = pot_calc.xc
    hyb = create_functional(semilocal_xc_name, pot_calc.fine_grid,
                            xp=nt_sr.xp)
    if ((xc.type == 'MGGA' or hyb.type == 'MGGA') and
            density.taut_sR is not None):
        taut_sr = density.taut_sR.interpolate(grid=pot_calc.fine_grid)
    _, dxc_sr, dedtaut_xc_sr = xc.calculate(nt_sr, taut_sr)
    _, dhyb_sr, dedtaut_hyb_sr = hyb.calculate(nt_sr, taut_sr)
    dxc_sr = dxc_sr.gather()
    dhyb_sr = dhyb_sr.gather()
    if dedtaut_xc_sr is not None:
        dedtaut_xc_sr = dedtaut_xc_sr.gather()
    if dedtaut_hyb_sr is not None:
        dedtaut_hyb_sr = dedtaut_hyb_sr.gather()
    grid = density.nt_sR.desc.new(comm=None)
    if dxc_sr is not None:
        dxc_sR = dxc_sr.fft_restrict(grid=grid).to_xp(np)
        dhyb_sR = dhyb_sr.fft_restrict(grid=grid).to_xp(np)
        dedtaut_xc_sR = (
            None if dedtaut_xc_sr is None
            else dedtaut_xc_sr.fft_restrict(grid=grid).to_xp(np))
        dedtaut_hyb_sR = (
            None if dedtaut_hyb_sr is None
            else dedtaut_hyb_sr.fft_restrict(grid=grid).to_xp(np))
    else:
        dxc_sR = None
        dhyb_sR = None
        dedtaut_xc_sR = None
        dedtaut_hyb_sR = None
    asii_layout = density.D_asii.layout.new(xp=np)
    dxc_asii = asii_layout.empty(density.D_asii.dims)
    dhyb_asii = asii_layout.empty(density.D_asii.dims)
    for a, D_sii in density.D_asii.items():
        setup = pot_calc.setups[a]
        D_sii_np = as_np(D_sii)
        D_sp = np.array([pack_density(D_ii.real) for D_ii in D_sii_np])
        dV_sp = np.zeros_like(D_sp)
        xc.calculate_paw_correction(setup, D_sp, dV_sp)
        dxc_asii[a][:] = unpack_hermitian(dV_sp)
        dV_sp[:] = 0.0
        hyb.calculate_paw_correction(setup, D_sp, dV_sp)
        dhyb_asii[a][:] = unpack_hermitian(dV_sp)
        if setup.hubbard_u is not None:
            _, dHU_sii = setup.hubbard_u.calculate(setup, D_sii_np)
            dxc_asii[a][:] += dHU_sii

    return (dxc_sR, dhyb_sR, dxc_asii, dhyb_asii,
            dedtaut_xc_sR, dedtaut_hyb_sR)


def non_self_consistent_matrix_elements(dft: DFT,
                                        xc: str = 'HSE06') -> np.ndarray:
    """Calculate non self-consistent matrix elements of hybrid XC.

    Note: changes dft object in place!
    """
    dft.change(xc=xc)
    # Calculate new potential with hybrid functional:
    potential = dft.pot_calc.calculate(dft.density)[0]

    hamiltonian = dft.scf_loop.hamiltonian
    apply = partial(hamiltonian.apply,
                    potential.vt_sR,
                    potential.dedtaut_sR,
                    dft.ibzwfs, dft.density.D_asii)

    ibzwfs = dft.ibzwfs
    ibzwfs.make_sure_wfs_are_read_from_gpw_file()

    # Distribute wave-functions:
    hamiltonian.update_wave_functions(ibzwfs)

    H_sknn = np.zeros(
        (ibzwfs.nspins, len(ibzwfs.ibz), ibzwfs.nbands, ibzwfs.nbands),
        dtype=ibzwfs.dtype)
    for wfs in dft.ibzwfs.zero_padded_iter():
        dH = partial(potential.deltaH, spin=wfs.spin)
        H_nn = wfs.build_hamiltonian(apply, dH, wfs.psit_nX.new())
        H_nn = H_nn.gather()
        if H_nn is not None:
            H_sknn[wfs.spin, wfs.k] = H_nn.data

    # Collect everything everywhere (not super efficient, but who cares):
    ibzwfs.band_comm.broadcast(H_sknn, 0)
    ibzwfs.domain_comm.broadcast(H_sknn, 0)
    ibzwfs.kpt_comm.sum(H_sknn)
    return H_sknn


# Backwards compatibility:
class NonSelfConsistentHSE06(NonSelfConsistentHybridXCCalculator):
    @classmethod
    def from_dft_calculation(cls,
                             dft: DFT,
                             xc: str = 'HSE06',
                             *,
                             log: str | Path | IO[str] | None = '-'
                             ) -> NonSelfConsistentHybridXCCalculator:
        assert xc == 'HSE06'
        warnings.warn(
            'Please use gpaw.hybrids.NonSelfConsistentHybridXCCalculator '
            'object instead.')
        return NonSelfConsistentHybridXCCalculator.from_dft_calculation(
            dft, 'HSE06', log=log)
