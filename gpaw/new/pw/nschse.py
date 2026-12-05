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
from gpaw.gpu import as_np, cupy_is_fake
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm
from gpaw.new import zips as zip
from gpaw.new.brillouin import MonkhorstPackKPoints
from gpaw.new.c import GPU_AWARE_MPI
from gpaw.new.density import Density
from gpaw.new.logger import Logger
from gpaw.new.pw.hybrids import (Psit, _apply_pw_sym_array,
                                 _compute_pw_sym_map, _get_species_q1_fwd_4d,
                                 _ghat_forward, build_little_group_data,
                                 ibz2bz, truncated_coulomb)
from gpaw.new.pw.pot_calc import PlaneWavePotentialCalculator
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions
from gpaw.new.xc import create_functional
from gpaw.setup import Setups
from gpaw.utilities import pack_density, unpack_hermitian

if TYPE_CHECKING:
    from gpaw.dft import DFT

_SPECIES_PAW_MIN_ATOMS = 6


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
        xp = getattr(ibzwfs, 'xp', np)
        if xp is not np and not cupy_is_fake:
            est_bytes = self._estimate_local_vram_bytes(ibzwfs, setups)
            free_vram = self._query_free_vram(xp)
            local_fallback = int(
                free_vram is not None and
                est_bytes > max(64 * 1024**2, free_vram // 2))
            if int(self.comm.max_scalar(local_fallback)) > 0:
                self.log(
                    'Note: estimated rank-local hybrid GPU footprint '
                    f'({est_bytes / 1024**2:.1f} MiB) exceeds safe GPU '
                    'VRAM budget; falling back to host (xp=np) for '
                    'non-self-consistent hybrid calculation.')
                xp = np
        self.xp = xp
        if xp is not np and not GPU_AWARE_MPI and not isinstance(
                self.comm, CuPyMPI):
            self.comm = CuPyMPI(self.comm)
        bytes_per_grid = max(
            1,
            int(np.prod(self.grid.size_c)) * np.dtype(ibzwfs.dtype).itemsize)
        batch_b = max(1, min(16, (32 * 1024**2) // bytes_per_grid))
        self.plan = self.grid.fft_plans(xp=xp, blocksize=batch_b)
        self._tau_plan = None
        self._ghat_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ghat_tiled_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ghat_cache_bytes = 0
        self._ghat_cache_maxbytes = 128 * 1024 * 1024
        self._coulomb_xp_cache: dict[tuple, object] = {}
        self._species_paw_cache: dict[tuple, list] = {}
        self._serial_atom_layout = AtomArraysLayout(
            [setup.ni for setup in setups],
            AtomDistribution.from_number_of_atoms(len(setups), serial_comm),
            dtype=ibzwfs.dtype, xp=xp)

        self.mypsits, self.nocc = ibz2bz(
            ibzwfs, setups, relpos_ac, self.grid, self.plan, self.log, xp=xp)
        self._lg_data = build_little_group_data(ibzwfs.ibz)
        self._pw_sym_cache: dict[tuple, tuple] = {}

        self.ghat_aLR = setups.create_compensation_charges(
            self.grid, relpos_ac, xp=xp)
        self.relpos_ac = relpos_ac
        self.setups = setups

        # self.dxc_sR is the xc-potential from the self-consistent
        # DFT calculation.
        # self.dhyb_sR is the xc-potential from the semi-local part
        # of the hybrid functional (for EXX, this will be all zeros).
        # self.dxc_asii and self.dhyb_asii are the corresponding PAW
        # corrections.
        (self.dxc_sR, self.dhyb_sR, dxc_asii, dhyb_asii,
         self.dedtaut_xc_sR, self.dedtaut_hyb_sR) = \
            nsc_corrections(density, pot_calc, semilocal_xc_name, xp=xp)

        for a, D_sii in density.D_asii.items():
            setup = setups[a]
            # Valence-core EXX PAW-corrections:
            VC_ii = unpack_hermitian(setup.X_p * self.exx_fraction)
            for D_ii, dhyb_ii in zip(as_np(D_sii), dhyb_asii[a]):
                # Valence-valence EXX PAW-corrections:
                VV_ii = self.exx_fraction * (
                    pawexxvv(2 * setup.M_pp, D_ii / ibzwfs.spin_degeneracy))
                dhyb_ii -= VC_ii + VV_ii

        if xp is not np:
            self.dxc_asii = dxc_asii.to_xp(xp)
            self.dhyb_asii = dhyb_asii.to_xp(xp)
        else:
            self.dxc_asii = dxc_asii
            self.dhyb_asii = dhyb_asii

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
                    xp = getattr(self, 'xp', np)
                    psit_nG = (wfs.psit_nX if wfs.psit_nX.xp is xp
                               else wfs.psit_nX.to_xp(xp))
                    P_ani = (wfs.P_ani if wfs.P_ani.layout.xp is xp
                             else wfs.P_ani.to_xp(xp))
                    eig_n = as_np(wfs.eig_n) * Ha
                    clusters_complete = _slice_preserves_degeneracy(
                        full_eig, na, nb)
                else:
                    xp = getattr(self, 'xp', np)
                    meta = np.empty(7, dtype=np.float64)
                    psit_nG = None
                    P_ani = None
                    eig_n = None
                    if ibzwfs.rank_ks[k, spin] == kpt_comm.rank:
                        wfs_full = ibzwfs._get_wfs(k, spin)
                        wfs = wfs_full.collect_bands_and_domain(na, nb)
                        if wfs is not None:
                            psit_src = (wfs.psit_nX if wfs.psit_nX.xp is xp
                                        else wfs.psit_nX.to_xp(xp))
                            P_src = (wfs.P_ani if wfs.P_ani.layout.xp is xp
                                     else wfs.P_ani.to_xp(xp))
                            psit_view = psit_src[:]
                            psit_nG = psit_view.desc.from_data(
                                xp.ascontiguousarray(psit_view.data))
                            P_ani = AtomArrays(
                                P_src.layout,
                                dims=(len(P_src.data),),
                                data=xp.ascontiguousarray(P_src.data))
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
                        psit_nG = pw_k.empty(n_loc, xp=xp)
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
        xp = psit2_nG.xp
        ut2_nR = self.grid.empty(len(psit2_nG), xp=xp)
        psit2_nG.ifft(out=ut2_nR, plan=self.plan, periodic=False)

        dxc_n, dhyb_n = self._semi_local_xc_parts(ut2_nR, spin, psit2_nG)

        # PAW corrections:
        dxc_paw = xp.zeros(len(psit2_nG), dtype=float)
        dhyb_paw = xp.zeros(len(psit2_nG), dtype=float)
        for a, dxc_sii in self.dxc_asii.items():
            P2_ni = P2_ani[a]
            dxc_paw += xp.einsum('ni, ij, nj -> n',
                                 P2_ni.conj(), dxc_sii[spin], P2_ni).real
            dhyb_sii = self.dhyb_asii[a]
            dhyb_paw += xp.einsum('ni, ij, nj -> n',
                                  P2_ni.conj(), dhyb_sii[spin], P2_ni).real
        dxc_n += as_np(dxc_paw)
        dhyb_n += as_np(dhyb_paw)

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
        M_grps = ([xp.zeros((len(g), len(g)), dtype=complex)
                   for g in deg_groups]
                  if deg_groups else None)

        exx_n_xp = xp.zeros(len(psit2_nG), dtype=float)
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
            v_G = self._get_coulomb_xp(pw)
            exx_n_xp += self._exx_part(
                pw, v_G, psit1, ut2_nR, P2_ani,
                weight_k1=float(w_k1),
                deg_groups=deg_groups,
                M_grps=M_grps)
        exx_n = as_np(exx_n_xp).copy() * (-self.exx_fraction / self.nbzk)
        self.comm.sum(exx_n)
        if M_grps is not None:
            for grp, M_grp in zip(deg_groups, M_grps):
                M_grp_np = as_np(M_grp).copy()
                self.comm.sum(M_grp_np)
                M_sym = self._symmetrize_deg_block(
                    pw2, psit2_nG.data[grp],
                    xp.asarray(M_grp_np), stab_ops)
                exx_n[grp] = (
                    -self.exx_fraction / self.nbzk *
                    np.diag(as_np(M_sym)).real)
        dhyb_n += exx_n

        return dxc_n * Ha, dhyb_n * Ha

    def _get_coulomb_xp(self, pw: PWDesc):
        xp = getattr(self, 'xp', np)
        if xp is np:
            return self.coulomb(pw)
        cache = getattr(self, '_coulomb_xp_cache', None)
        if cache is None:
            cache = {}
            self._coulomb_xp_cache = cache
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype)
        v_xp = cache.get(key)
        if v_xp is None:
            v_xp = xp.asarray(self.coulomb(pw))
            if len(cache) > 256:
                cache.clear()
            cache[key] = v_xp
        return v_xp

    def _symmetrize_deg_block(self,
                              pw: PWDesc,
                              psi_dG,
                              M_dd,
                              stab_ops: list):
        xp = np if isinstance(psi_dG, np.ndarray) else getattr(self, 'xp', np)
        is_real = np.issubdtype(pw.dtype, np.floating)
        if is_real:
            p_f = psi_dG.view(float)
            M_pw = 2.0 * (p_f @ p_f.T) - p_f[:, :1] @ p_f[:, :1].T
        else:
            M_pw = psi_dG.conj() @ psi_dG.T
        M_pw_inv = xp.asarray(np.linalg.inv(as_np(M_pw)))
        M_pw_inv_conj = M_pw_inv if is_real else M_pw_inv.conj()
        M_acc = xp.zeros_like(M_dd)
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
                    pw, U_cc, t_c, complex_conjugate, xp)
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
                                   psi_nG,
                                   deg_groups: list[list[int]],
                                   stab_ops: list,
                                   tol: float = 1e-3) -> bool:
        """Return True iff every group in psi_nG is closed under stab_ops."""
        n = psi_nG.shape[0]
        if n == 0 or len(stab_ops) <= 1:
            return True
        xp = np if isinstance(psi_nG, np.ndarray) else getattr(self, 'xp', np)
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
            blk_idx = blk if xp is np else xp.asarray(blk)
            psi_b = psi_nG[blk_idx]
            M_bb_np = as_np(_pw_gram(psi_b, psi_b))
            try:
                M_inv_np = np.linalg.inv(M_bb_np)
            except np.linalg.LinAlgError:
                return False
            gram_blocks.append(M_bb_np)
            gram_inv_blocks.append(xp.asarray(M_inv_np))

        for s_idx, U_cc, t_c, complex_conjugate in stab_ops:
            if ((U_cc == eye3).all() and not complex_conjugate and
                    not np.any(t_c != 0.0)):
                continue
            sym_key = (
                kkey, float(pw.ecut), pw.dtype, s_idx, complex_conjugate)
            sym_map = self._pw_sym_cache.get(sym_key)
            if sym_map is None:
                sym_map = _compute_pw_sym_map(
                    pw, U_cc, t_c, complex_conjugate, xp)
                self._pw_sym_cache[sym_key] = sym_map
            G1_G2, outside, phase_G = sym_map
            for blk, M_bb_np, M_inv in zip(
                    blocks, gram_blocks, gram_inv_blocks):
                blk_idx = blk if xp is np else xp.asarray(blk)
                psi_b = psi_nG[blk_idx]
                psi_rot = _apply_pw_sym_array(
                    psi_b, G1_G2, outside, phase_G, is_real,
                    complex_conjugate)
                A_bb = _pw_gram(psi_rot, psi_b)
                proj_norm2 = np.diag(
                    as_np((A_bb @ M_inv @ A_bb.T.conj()).real))
                ref_norm2 = np.maximum(np.diag(M_bb_np).real, 1e-12)
                if np.any(ref_norm2 - proj_norm2 > tol * ref_norm2):
                    return False
        return True

    @staticmethod
    def _query_free_vram(xp) -> int | None:
        try:
            return int(xp.cuda.Device().mem_info[0])
        except Exception:
            return None

    def _estimate_local_vram_bytes(self, ibzwfs, setups) -> int:
        """Estimate this rank's distributed GPU memory footprint in bytes."""
        nocc_s = ibzwfs.highest_occupied_bands()
        nocc_est = max(1, int(np.max(nocc_s)))
        nocc_total = nocc_est * int(self.nbzk)
        blocksize = (nocc_total + self.comm.size - 1) // self.comm.size
        b0 = self.comm.rank * blocksize
        b1 = min((self.comm.rank + 1) * blocksize, nocc_total)
        my_src_bands = ibzwfs.nspins * max(0, b1 - b0)

        ngrid = int(np.prod(self.grid.size_c))
        itemsize = np.dtype(ibzwfs.dtype).itemsize
        sum_ni = sum(int(setup.ni) for setup in setups)
        sum_nL = sum(int(setup.Delta_iiL.shape[2]) for setup in setups)
        sum_ni_nL = sum(
            int(setup.Delta_iiL.shape[0] * setup.Delta_iiL.shape[2])
            for setup in setups)

        src_bytes = my_src_bands * (
            ngrid * itemsize + (sum_ni + sum_ni_nL) * itemsize)

        ndst_est = max(nocc_est, int(getattr(ibzwfs, 'nbands', nocc_est)))
        wfs_u = getattr(ibzwfs, '_wfs_u', None)
        if wfs_u:
            pw_ng = int(wfs_u[0].psit_nX.desc.new(comm=None).myshape[0])
        else:
            pw_ng = ngrid // 2
        dst_bytes = ndst_est * (
            ngrid * itemsize + (sum_ni + sum_nL) * itemsize + pw_ng * 16)

        bytes_per_grid = max(1, ngrid * itemsize)
        batch_b = max(1, min(16, (32 * 1024**2) // bytes_per_grid))
        fft_and_xc_bytes = (
            2 * batch_b * ngrid * itemsize
            + 4 * ibzwfs.nspins * ngrid * 8
            + sum_ni * sum_ni * ibzwfs.nspins * 8)
        return int(src_bytes + dst_bytes + fft_and_xc_bytes)

    def _get_ghat(self, pw: PWDesc):
        xp = getattr(self, 'xp', np)
        is_real = np.issubdtype(pw.dtype, np.floating)
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype)
        cached = self._ghat_cache.get(key)
        if cached is not None:
            self._ghat_cache.move_to_end(key)
            return cached
        tiled_cache = getattr(self, '_ghat_tiled_cache', None)
        if tiled_cache is not None:
            cached = tiled_cache.get(key)
            if cached is not None:
                tiled_cache.move_to_end(key)
                return cached
        ghat_aLG = self.setups.create_compensation_charges(
            pw, self.relpos_ac, xp=xp)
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
                return cached
        tile_bytes = 32 * 1024 * 1024
        row_bytes = max(1, int(nI) * itemsize * (2 if is_real else 1))
        ghat_aLG._lfc.blocksize = max(1, tile_bytes // row_bytes)
        cached = (ghat_aLG, None)
        if tiled_cache is not None:
            tiled_cache[key] = cached
            while len(tiled_cache) > 16:
                tiled_cache.popitem(last=False)
        return cached

    def _get_species_paw_groups(self, P2_ani, Q_anL, Q1_aniL, xp):
        atoms = tuple(Q1_aniL.keys())
        if not atoms:
            return []
        cache = getattr(self, '_species_paw_cache', None)
        if cache is None:
            cache = {}
            self._species_paw_cache = cache
        key = (
            tuple(P2_ani.layout.myindices),
            tuple(Q_anL.layout.myindices),
            atoms,
            xp is np,
        )
        groups = cache.get(key)
        if groups is not None:
            return groups

        p_slices = {a: (i1, i2) for a, i1, i2 in P2_ani.layout.myindices}
        q_slices = {a: (i1, i2) for a, i1, i2 in Q_anL.layout.myindices}
        by_shape: dict[tuple[int, int], list[int]] = {}
        for a in atoms:
            shape_iL = (int(Q1_aniL[a].shape[1]), int(Q1_aniL[a].shape[2]))
            by_shape.setdefault(shape_iL, []).append(a)

        groups = []
        for (ni, nL), atoms_g in by_shape.items():
            S = len(atoms_g)
            p_ranges = [p_slices[a] for a in atoms_g]
            q_ranges = [q_slices[a] for a in atoms_g]
            p_contig = all(
                p_ranges[k][1] == p_ranges[k + 1][0] for k in range(S - 1))
            q_contig = all(
                q_ranges[k][1] == q_ranges[k + 1][0] for k in range(S - 1))
            p_slice = (slice(p_ranges[0][0], p_ranges[-1][1])
                       if p_contig else None)
            q_slice = (slice(q_ranges[0][0], q_ranges[-1][1])
                       if q_contig else None)
            p_cols = (None if p_contig else xp.asarray(
                [c for i1, i2 in p_ranges for c in range(i1, i2)], dtype=int))
            q_cols = (None if q_contig else xp.asarray(
                [c for i1, i2 in q_ranges for c in range(i1, i2)], dtype=int))
            atoms_idx = (np.asarray(atoms_g, dtype=int) if xp is np
                         else xp.asarray(atoms_g, dtype=int))
            groups.append((
                atoms_g, atoms_idx,
                S, ni, nL,
                p_contig, p_slice, p_cols,
                q_contig, q_slice, q_cols))
        if len(cache) > 16:
            cache.clear()
        cache[key] = groups
        return groups

    def _exx_part(self,
                  pw: PWDesc,
                  v_G,
                  psit1: Psit,
                  ut2_nR: UGArray,
                  P2_ani: AtomArrays,
                  weight_k1: float = 1.0,
                  deg_groups: list | None = None,
                  M_grps: list | None = None):
        """EXX contribution from one k-point in the BZ."""
        xp = ut2_nR.xp
        v_G_xp = (xp.asarray(v_G) if (xp is not np and isinstance(
            v_G, np.ndarray)) else v_G)
        ut1_nR = psit1.ut_nR
        Q1_aniL = psit1.Q_aniL
        f1_n = psit1.f_n
        is_real = np.issubdtype(pw.dtype, np.floating)
        N2 = len(ut2_nR)
        e_n = xp.zeros(N2, dtype=float)
        if N2 == 0:
            return e_n
        active_n1 = [n1 for n1, f1 in enumerate(f1_n) if float(f1) != 0.0]
        if not active_n1:
            return e_n

        ghat_aLG, ghat_GA = self._get_ghat(pw)
        Q_anL = ghat_aLG.layout.empty(N2)
        rhot_nG = pw.empty(N2, xp=xp)
        eikR_a = ghat_aLG._lfc.eikR_a
        B = self.plan.blocksize or 1
        tmp_Q = self.plan.tmp_Q
        tmp_R = self.plan.tmp_R
        grid_shape = tmp_Q.shape[-3:]
        NR = int(np.prod(grid_shape))
        NG = pw.myshape[0]
        Q_G = pw.indices(grid_shape, gpu=(xp is not np))

        # Use species-batched PAW for medium/large cells; direct loop avoids
        # kernel/buffer overhead on small cells (< _SPECIES_PAW_MIN_ATOMS).
        N1_act = len(active_n1)
        use_species_paw = len(Q1_aniL) >= _SPECIES_PAW_MIN_ATOMS
        q_dtype = Q_anL.data.dtype
        q_is_real = bool(np.issubdtype(q_dtype, np.floating))
        grp_idx_list = (
            [grp if xp is np else xp.asarray(grp) for grp in deg_groups]
            if deg_groups else None)

        if use_species_paw:
            eikR_xp = (eikR_a
                       if (xp is np or not isinstance(eikR_a, np.ndarray))
                       else xp.asarray(eikR_a))
            species_groups = self._get_species_paw_groups(
                P2_ani, Q_anL, Q1_aniL, xp)
            prepared_species = []
            total_q_cols = 0
            total_q1_elems = 0
            for (atoms_g, atoms_idx, S, ni, nL,
                 p_contig, p_slice, p_cols,
                 q_contig, q_slice, q_cols) in species_groups:
                total_q_cols += S * nL
                total_q1_elems += S * ni * nL
                p_mat = (P2_ani.data[:, p_slice]
                         if p_contig else P2_ani.data[:, p_cols])
                P2_g = xp.ascontiguousarray(
                    xp.moveaxis(p_mat.reshape((N2, S, ni)), 0, 1))
                if xp is not np and P2_g.dtype != q_dtype:
                    P2_g = P2_g.astype(q_dtype)
                eikR_g = eikR_xp[atoms_idx]
                eikR_conj = eikR_g.real if q_is_real else eikR_g.conj()
                if eikR_conj.dtype != q_dtype:
                    eikR_conj = eikR_conj.astype(q_dtype)
                prepared_species.append((
                    atoms_g, S, ni, nL,
                    q_contig, q_slice, q_cols, P2_g, eikR_conj))

            itemsize = np.dtype(q_dtype).itemsize
            bytes_per_n1 = max(
                1, max(N2 * total_q_cols, total_q1_elems) * itemsize)
            B1 = max(1, min(N1_act, (32 * 1024 * 1024) // bytes_per_n1))
        else:
            eikR_is_np = isinstance(eikR_a, np.ndarray)
            direct_atoms = []
            for a, Q1_niL in Q1_aniL.items():
                Q1_xp = (xp.asarray(Q1_niL)
                         if (xp is not np and isinstance(Q1_niL, np.ndarray))
                         else Q1_niL)
                if eikR_is_np:
                    phase_conj = (float(eikR_a[a].real) if q_is_real
                                  else complex(eikR_a[a]).conjugate())
                else:
                    phase_conj = (eikR_a[a].real if q_is_real
                                  else eikR_a[a].conj())
                direct_atoms.append((a, Q1_xp, phase_conj))
            B1 = N1_act

        for c0 in range(0, N1_act, B1):
            c1 = min(c0 + B1, N1_act)
            nc = c1 - c0
            fwd_chunks = []
            if use_species_paw:
                sub_n1 = active_n1[c0:c1]
                sub_contig = (sub_n1[-1] - sub_n1[0] + 1 == nc)
                sub_np = (slice(sub_n1[0], sub_n1[-1] + 1)
                          if sub_contig else np.asarray(sub_n1, dtype=int))
                sub_xp = (sub_np if (sub_contig or xp is np)
                          else xp.asarray(sub_np))
                for (atoms_g, S, ni, nL, q_contig, q_slice, q_cols,
                     P2_g, eikR_conj) in prepared_species:
                    Q1_fwd_4d = _get_species_q1_fwd_4d(
                        psit1, atoms_g, S, ni, nL,
                        sub_n1, sub_np, sub_xp, eikR_conj, xp, q_dtype)
                    Q1_fwd = Q1_fwd_4d.reshape((S, ni, nc * nL))
                    Q_fwd = (P2_g @ Q1_fwd).reshape((S, N2, nc, nL))
                    Q_fwd_flat = xp.ascontiguousarray(
                        xp.moveaxis(Q_fwd, (0, 2), (2, 0))
                    ).reshape((nc, N2, S * nL))
                    fwd_chunks.append((q_contig, q_slice, q_cols, Q_fwd_flat))

            for slot, act_pos in enumerate(range(c0, c1)):
                n1 = active_n1[act_pos]
                ut1_R = ut1_nR.data[n1]
                f1 = f1_n[n1]
                if use_species_paw:
                    for q_contig, q_slice, q_cols, Q_fwd_flat in fwd_chunks:
                        if q_contig:
                            Q_anL.data[:, q_slice] = Q_fwd_flat[slot]
                        else:
                            Q_anL.data[:, q_cols] = Q_fwd_flat[slot]
                else:
                    for a, Q1_xp, phase_conj in direct_atoms:
                        Q_anL[a] = P2_ani[a] @ Q1_xp[n1] * phase_conj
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
                    self.plan.fft(
                        ny if self.plan.blocksize is not None else None)
                    rhot_nG.data[b1:b2] = (
                        tmp_yQ.reshape((ny, -1))[:, Q_G] * (1.0 / NR))
                _ghat_forward(ghat_aLG, ghat_GA, Q_anL.data, rhot_nG.data,
                              pw.dv, is_real, xp, beta=1.0)
                rhot_sq = (rhot_nG.data.real**2 + rhot_nG.data.imag**2)
                e_cur = rhot_sq @ v_G_xp
                if is_real and NG > 0:
                    e_cur = (2.0 * e_cur -
                             rhot_nG.data[:, 0].real**2 * v_G_xp[0])
                w1 = float(weight_k1 * pw.dv * f1)
                e_n += e_cur * w1
                if grp_idx_list and M_grps is not None:
                    for grp_idx, M_grp in zip(grp_idx_list, M_grps):
                        r_dG = rhot_nG.data[grp_idx]
                        M_cur = (r_dG.conj() * v_G_xp) @ r_dG.T
                        if is_real and NG > 0:
                            M_cur = (
                                2.0 * M_cur -
                                xp.outer(r_dG[:, 0].real, r_dG[:, 0].real)
                                * v_G_xp[0])
                        M_grp += M_cur * w1
        return e_n

    def _semi_local_xc_parts(
            self,
            ut2_nR: UGArray,
            spin: int,
            psit2_nG: PWArray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        nb = len(ut2_nR)
        dxc_n = np.zeros(nb, dtype=float)
        dhyb_n = np.zeros(nb, dtype=float)
        if self.dxc_sR is None or nb == 0:
            return dxc_n, dhyb_n

        xp = ut2_nR.xp
        dv = float(ut2_nR.desc.dv)
        dxc_R = self.dxc_sR[spin]
        dhyb_R = self.dhyb_sR[spin]
        if dxc_R.xp is not xp:
            dxc_R = dxc_R.to_xp(xp)
            dhyb_R = dhyb_R.to_xp(xp)

        dedtaut_xc_R = (None if self.dedtaut_xc_sR is None
                        else self.dedtaut_xc_sR[spin])
        dedtaut_hyb_R = (None if self.dedtaut_hyb_sR is None
                         else self.dedtaut_hyb_sR[spin])
        if dedtaut_xc_R is not None and dedtaut_xc_R.xp is not xp:
            dedtaut_xc_R = dedtaut_xc_R.to_xp(xp)
        if dedtaut_hyb_R is not None and dedtaut_hyb_R.xp is not xp:
            dedtaut_hyb_R = dedtaut_hyb_R.to_xp(xp)

        pot_mat = xp.stack(
            [dxc_R.data.ravel(), dhyb_R.data.ravel()], axis=1)
        ut2_2d = ut2_nR.data.reshape((nb, -1))
        is_cplx = bool(np.issubdtype(ut2_2d.dtype, np.complexfloating))
        B = min(nb, 16)
        out_xc_hyb = xp.empty((nb, 2), dtype=float)
        for b0 in range(0, nb, B):
            b1 = min(b0 + B, nb)
            u_b = ut2_2d[b0:b1]
            if is_cplx:
                rho_b = u_b.real * u_b.real + u_b.imag * u_b.imag
            else:
                rho_b = u_b * u_b
            out_xc_hyb[b0:b1] = (rho_b @ pot_mat) * dv
        out_np = as_np(out_xc_hyb)
        dxc_n += out_np[:, 0]
        dhyb_n += out_np[:, 1]

        need_tau = (psit2_nG is not None and
                    (dedtaut_xc_R is not None or
                     dedtaut_hyb_R is not None))
        if need_tau:
            assert psit2_nG is not None
            pw2 = psit2_nG.desc
            iG_vG = xp.asarray(
                1j * pw2.reciprocal_vectors().T, dtype=psit2_nG.data.dtype)
            nG = pw2.myshape[0]
            plan_b = self.plan.blocksize or 1
            if plan_b >= 3:
                tau_b = min(nb, plan_b // 3)
                tau_plan = self.plan
            else:
                tau_b = min(nb, 4)
                if (self._tau_plan is None or
                        (self._tau_plan.blocksize or 1) < 3 * tau_b):
                    self._tau_plan = ut2_nR.desc.new(
                        comm=None).fft_plans(xp=xp, blocksize=3 * tau_b)
                tau_plan = self._tau_plan
            nR = int(ut2_2d.shape[1])
            tau_cols = []
            if dedtaut_xc_R is not None:
                tau_cols.append(dedtaut_xc_R.data.ravel())
            if dedtaut_hyb_R is not None:
                tau_cols.append(dedtaut_hyb_R.data.ravel())
            tau_mat = xp.stack(tau_cols, axis=1)
            iG_buf = xp.empty((3 * tau_b, nG), dtype=psit2_nG.data.dtype)
            out_tau = xp.empty((nb, len(tau_cols)), dtype=float)
            tau_is_cplx = bool(
                np.issubdtype(tau_plan.tmp_R.dtype, np.complexfloating))
            for b0 in range(0, nb, tau_b):
                b1 = min(b0 + tau_b, nb)
                ny = b1 - b0
                coef_yG = psit2_nG.data[b0:b1]
                tmp_flat = iG_buf[:3 * ny]
                tmp_3yG = tmp_flat.reshape((3, ny, nG))
                xp.multiply(coef_yG[None, :, :], iG_vG[:, None, :], tmp_3yG)
                tau_plan.ifft_sphere(tmp_flat, pw2)
                g_3yR = tau_plan.tmp_R[:3 * ny].reshape((3, ny, nR))
                if tau_is_cplx:
                    grad2_yR = 0.5 * (
                        xp.einsum('vyr, vyr -> yr', g_3yR.real, g_3yR.real) +
                        xp.einsum('vyr, vyr -> yr', g_3yR.imag, g_3yR.imag))
                else:
                    grad2_yR = 0.5 * xp.einsum('vyr, vyr -> yr', g_3yR, g_3yR)
                out_tau[b0:b1] = (grad2_yR @ tau_mat) * dv
            tau_np = as_np(out_tau)
            col_idx = 0
            if dedtaut_xc_R is not None:
                dxc_n += tau_np[:, col_idx]
                col_idx += 1
            if dedtaut_hyb_R is not None:
                dhyb_n += tau_np[:, col_idx]
        return dxc_n, dhyb_n


def nsc_corrections(density: Density,
                    pot_calc: PlaneWavePotentialCalculator,
                    semilocal_xc_name: str,
                    xp=np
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

    def _to_xp(arr):
        if arr is None:
            return None
        return arr if arr.xp is xp else arr.to_xp(xp)

    if dxc_sr is not None:
        dxc_sR = _to_xp(dxc_sr.fft_restrict(grid=grid))
        dhyb_sR = _to_xp(dhyb_sr.fft_restrict(grid=grid))
        dedtaut_xc_sR = (
            None if dedtaut_xc_sr is None
            else _to_xp(dedtaut_xc_sr.fft_restrict(grid=grid)))
        dedtaut_hyb_sR = (
            None if dedtaut_hyb_sr is None
            else _to_xp(dedtaut_hyb_sr.fft_restrict(grid=grid)))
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
