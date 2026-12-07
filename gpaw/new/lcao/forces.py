from __future__ import annotations

import numpy as np

from gpaw.core.atom_arrays import SparseAtomProjectors
from gpaw.core.matrix import Matrix
from gpaw.core.uniform_grid import UGArray
from gpaw.gpu import as_np, cupy_is_fake
from gpaw.new import zips
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.new.potential import Potential
from gpaw.typing import Array2D, Array3D
from gpaw.utilities.tools import tri2full

Derivatives = tuple[Array3D,
                    Array3D,
                    dict[int, Array3D]]

_MAX_TCI_CACHE_BYTES = 256 * 1024 * 1024
_MAX_SINGLE_Q_CACHE_BYTES = 64 * 1024 * 1024


def _antihermitian(src, dst):
    np.conj(-src, dst)


def _fill_diagonal_pair(arr):
    arr = arr.copy()
    for tmp_mm in arr.reshape(-1, arr.shape[-2], arr.shape[-1]):
        tri2full(tmp_mm, UL='L', map=_antihermitian)
    return arr


class TCIDerivatives:
    def __init__(self, manytci, atomdist, nao: int):
        self.manytci = manytci
        self.atomdist = atomdist
        self.nao = nao

        self._derivatives_q: dict[int, Derivatives] = {}
        self._pair_ot_cache: dict[
            tuple[int, int], tuple[np.ndarray, np.ndarray] | None] = {}
        self._pair_p_cache: dict[tuple[int, int], np.ndarray | None] = {}
        self._pair_cache_bytes = 0
        self._single_q = -1
        self._single_q_ot_cache: dict[
            tuple[int, int], tuple[np.ndarray, np.ndarray] | None] = {}
        self._single_q_p_cache: dict[tuple[int, int], np.ndarray | None] = {}
        self._single_q_cache_bytes = 0

    def _reset_single_q_if_needed(self, q: int) -> None:
        if q != self._single_q:
            self._single_q = q
            self._single_q_ot_cache.clear()
            self._single_q_p_cache.clear()
            self._single_q_cache_bytes = 0

    def get_pair_OT(
        self, a1: int, a2: int, q: int
    ) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        tci = self.manytci.tci
        if tci.a1a2.get(a1, a2) is None:
            return None, None
        nq = self.manytci.nq
        key = (a1, a2) if a2 <= a1 else (a2, a1)
        Mindices = self.manytci.Mindices
        nm1 = Mindices[key[0]][1] - Mindices[key[0]][0]
        nm2 = Mindices[key[1]][1] - Mindices[key[1]][0]
        itemsize = 16 if np.issubdtype(tci.dtype, np.complexfloating) else 8
        est_bytes = nq * 6 * nm1 * nm2 * itemsize
        if nq > 1 and key in self._pair_ot_cache:
            cached = self._pair_ot_cache[key]
            if cached is None:
                return None, None
            dO_vmm, dT_vmm = cached[0][q], cached[1][q]
        elif (nq > 1 and
              self._pair_cache_bytes + est_bytes > _MAX_TCI_CACHE_BYTES):
            self._reset_single_q_if_needed(q)
            if key in self._single_q_ot_cache:
                cached = self._single_q_ot_cache[key]
                if cached is None:
                    return None, None
                dO_vmm, dT_vmm = cached
            else:
                o_1vmm, t_1vmm = tci.dOdR_dTdR(key[0], key[1], q=q)
                if o_1vmm is None:
                    self._single_q_ot_cache[key] = None
                    return None, None
                dO_vmm = (_fill_diagonal_pair(o_1vmm[0])
                          if key[0] == key[1] else o_1vmm[0])
                dT_vmm = (_fill_diagonal_pair(t_1vmm[0])
                          if key[0] == key[1] else t_1vmm[0])
                nbytes = dO_vmm.nbytes + dT_vmm.nbytes
                if (self._single_q_cache_bytes + nbytes
                        <= _MAX_SINGLE_Q_CACHE_BYTES):
                    self._single_q_ot_cache[key] = (dO_vmm, dT_vmm)
                    self._single_q_cache_bytes += nbytes
        else:
            o_qvmm, t_qvmm = tci.dOdR_dTdR(key[0], key[1])
            if o_qvmm is None:
                if nq > 1:
                    self._pair_ot_cache[key] = None
                return None, None
            if key[0] == key[1]:
                o_qvmm = _fill_diagonal_pair(o_qvmm)
                t_qvmm = _fill_diagonal_pair(t_qvmm)
            if nq > 1:
                nbytes = o_qvmm.nbytes + t_qvmm.nbytes
                if self._pair_cache_bytes + nbytes <= _MAX_TCI_CACHE_BYTES:
                    self._pair_ot_cache[key] = (o_qvmm, t_qvmm)
                    self._pair_cache_bytes += nbytes
                else:
                    self._reset_single_q_if_needed(q)
                    sq_bytes = o_qvmm[q].nbytes + t_qvmm[q].nbytes
                    if (self._single_q_cache_bytes + sq_bytes
                            <= _MAX_SINGLE_Q_CACHE_BYTES):
                        self._single_q_ot_cache[key] = (o_qvmm[q], t_qvmm[q])
                        self._single_q_cache_bytes += sq_bytes
            dO_vmm, dT_vmm = o_qvmm[q], t_qvmm[q]
        if a2 <= a1:
            return dO_vmm, dT_vmm
        return (-dO_vmm.swapaxes(-2, -1).conj(),
                -dT_vmm.swapaxes(-2, -1).conj())

    def get_pair_P(self, b: int, a: int, q: int) -> np.ndarray | None:
        tci = self.manytci.tci
        if tci.a1a2.get(b, a) is None:
            return None
        nq = self.manytci.nq
        key = (b, a)
        Mindices = self.manytci.Mindices
        nm = Mindices[a][1] - Mindices[a][0]
        ni = self.manytci.setups[b].ni
        itemsize = 16 if np.issubdtype(tci.dtype, np.complexfloating) else 8
        est_bytes = nq * 3 * nm * ni * itemsize
        if nq > 1 and key in self._pair_p_cache:
            dP_qvmi = self._pair_p_cache[key]
            return None if dP_qvmi is None else dP_qvmi[q]
        if (nq > 1 and
                self._pair_cache_bytes + est_bytes > _MAX_TCI_CACHE_BYTES):
            self._reset_single_q_if_needed(q)
            if key in self._single_q_p_cache:
                return self._single_q_p_cache[key]
            dP_1vim = tci.dPdR(b, a, q=q)
            if dP_1vim is None:
                self._single_q_p_cache[key] = None
                return None
            dP_vmi = np.ascontiguousarray(-dP_1vim[0].swapaxes(-2, -1).conj())
            nbytes = dP_vmi.nbytes
            if (self._single_q_cache_bytes + nbytes
                    <= _MAX_SINGLE_Q_CACHE_BYTES):
                self._single_q_p_cache[key] = dP_vmi
                self._single_q_cache_bytes += nbytes
            return dP_vmi
        dP_qvim = tci.dPdR(b, a)
        if dP_qvim is None:
            if nq > 1:
                self._pair_p_cache[key] = None
            return None
        dP_qvmi = np.ascontiguousarray(-dP_qvim.swapaxes(-2, -1).conj())
        if nq > 1:
            nbytes = dP_qvmi.nbytes
            if self._pair_cache_bytes + nbytes <= _MAX_TCI_CACHE_BYTES:
                self._pair_p_cache[key] = dP_qvmi
                self._pair_cache_bytes += nbytes
            else:
                self._reset_single_q_if_needed(q)
                sq_bytes = dP_qvmi[q].nbytes
                if (self._single_q_cache_bytes + sq_bytes
                        <= _MAX_SINGLE_Q_CACHE_BYTES):
                    self._single_q_p_cache[key] = dP_qvmi[q]
                    self._single_q_cache_bytes += sq_bytes
        return dP_qvmi[q]

    def calculate_derivatives(self,
                              q: int) -> Derivatives:
        if q in self._derivatives_q:
            return self._derivatives_q[q]
        dThetadR_qvMM, dTdR_qvMM = self.manytci.O_qMM_T_qMM(
            self.atomdist.comm,
            0, self.nao,
            False, derivative=True)

        self.atomdist.comm.sum(dThetadR_qvMM)
        self.atomdist.comm.sum(dTdR_qvMM)

        dPdR_aqvMi = self.manytci.P_aqMi(
            self.atomdist.indices,
            derivative=True)

        dPdR_qavMi = [{a: dPdR_qvMi[q_i]
                       for a, dPdR_qvMi in dPdR_aqvMi.items()}
                      for q_i in range(len(dThetadR_qvMM))]

        total_bytes = dThetadR_qvMM.nbytes + dTdR_qvMM.nbytes + sum(
            arr.nbytes for arr in dPdR_aqvMi.values())
        if total_bytes <= _MAX_TCI_CACHE_BYTES:
            self._derivatives_q = {
                q_i: (dThetadR_vMM, dTdR_vMM, dPdR_avMi)
                for q_i, (dThetadR_vMM, dTdR_vMM, dPdR_avMi)
                in enumerate(zips(dThetadR_qvMM, dTdR_qvMM, dPdR_qavMi))}
            return self._derivatives_q[q]

        return dThetadR_qvMM[q], dTdR_qvMM[q], dPdR_qavMi[q]


def _extract_nc_pauli_rhoT(
    wfs: LCAOWaveFunctions,
    rhoT_MM: np.ndarray,
    erhoT_MM: np.ndarray,
    m1: int,
    m2: int,
    nao: int,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Extract transposed Pauli density blocks and energy-weighted overlap block.

    Preserves the transposed sigma_y sign:
    ``rhoT_s_MM[2] = +1j * (rhoT_01 - rhoT_10)``.
    """
    if wfs.band_comm.size > 1:
        rhoT_full = Matrix(
            2 * nao, 2 * nao, dtype=wfs.dtype, data=rhoT_MM,
            dist=(wfs.band_comm, wfs.band_comm.size, 1)
        ).gather(broadcast=True).data
        erhoT_full = Matrix(
            2 * nao, 2 * nao, dtype=wfs.dtype, data=erhoT_MM,
            dist=(wfs.band_comm, wfs.band_comm.size, 1)
        ).gather(broadcast=True).data
    else:
        rhoT_full = rhoT_MM
        erhoT_full = erhoT_MM
    rhoT_s_MM = (
        rhoT_full[m1:m2, :nao] + rhoT_full[nao + m1:nao + m2, nao:],
        rhoT_full[m1:m2, nao:] + rhoT_full[nao + m1:nao + m2, :nao],
        1j * (rhoT_full[m1:m2, nao:] -
              rhoT_full[nao + m1:nao + m2, :nao]),
        rhoT_full[m1:m2, :nao] - rhoT_full[nao + m1:nao + m2, nao:],
    )
    erhoT_ovl = (erhoT_full[m1:m2, :nao] +
                 erhoT_full[nao + m1:nao + m2, nao:])
    return rhoT_s_MM, erhoT_ovl


def add_force_contributions(wfs: LCAOWaveFunctions,
                            potential: Potential,
                            F_av: Array2D) -> None:
    indices = []
    M1 = 0
    for a, sphere in enumerate(wfs.basis.sphere_a):
        M2 = M1 + sphere.Mmax
        indices.append((a, M1, M2))
        M1 = M2

    setups = wfs.setups
    my_row_range = wfs.T_MM.dist.my_row_range()
    m1, m2 = my_row_range

    tci_deriv = wfs.tci_derivatives
    q = wfs.q
    mya = set(wfs.atomdist.indices)

    nao = tci_deriv.nao
    nq = tci_deriv.manytci.nq
    nI = sum(setup.ni for setup in setups)
    itemsize = 16 if np.issubdtype(wfs.dtype, np.complexfloating) else 8
    est_bytes = nq * (6 * nao * nao + 3 * nao * nI) * itemsize
    is_sparse_p = isinstance(wfs.P_aMi, SparseAtomProjectors)

    if wfs.ncomponents == 4 or est_bytes <= _MAX_TCI_CACHE_BYTES:
        dH_asii_cpu = potential.dH_asii.to_cpu()
        if wfs.ncomponents == 4:
            rhoT_s_MM, erhoT_ovl = (
                wfs.calculate_noncollinear_force_density_matrices(m1, m2))
            rhoT_kin = rhoT_s_MM[0]
            spin_rho_pairs = list(enumerate(rhoT_s_MM))
        else:
            rhoT_MM = as_np(wfs.calculate_density_matrix(transposed=True))
            erhoT_MM = as_np(
                wfs.calculate_density_matrix(transposed=True, eigs=True))
            rhoT_kin = rhoT_MM
            erhoT_ovl = erhoT_MM
            spin_rho_pairs = [(wfs.spin, rhoT_MM)]

        if est_bytes <= _MAX_TCI_CACHE_BYTES:
            dThetadR_vMM, dTdR_vMM, dPdR_avMi = (
                tci_deriv.calculate_derivatives(q))
            add_kinetic_term(rhoT_kin, dTdR_vMM[:, m1:m2], F_av, indices, mya,
                             my_row_range)
            for s, rhoT_s in spin_rho_pairs:
                add_pot_term(potential.vt_sR[s], wfs.basis, q, rhoT_s, F_av)
            add_den_mat_term(erhoT_ovl, dThetadR_vMM[:, m1:m2], F_av, indices,
                             mya, my_row_range)
            _add_paw_terms_cached(
                wfs, setups, dH_asii_cpu, dPdR_avMi, erhoT_ovl,
                spin_rho_pairs, indices, F_av, my_row_range, is_sparse_p)
            return

        # Non-collinear streaming fallback (ncomponents == 4)
        a1a2 = tci_deriv.manytci.tci.a1a2
        if m1 == 0 and m2 == nao:
            for a1, M1, M2 in indices:
                if a1 not in mya:
                    continue
                for a2 in a1a2.get_neighbors(a1):
                    if a2 > a1:
                        break
                    _, N1, N2 = indices[a2]
                    dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
                    if dO_vmm is None:
                        continue
                    dF_v = 2.0 * (
                        np.einsum(
                            'vmM, mM -> v',
                            dT_vmm, rhoT_kin[M1:M2, N1:N2]).real
                        - np.einsum(
                            'vmM, mM -> v',
                            dO_vmm, erhoT_ovl[M1:M2, N1:N2]).real)
                    F_av[a1] += dF_v
                    if a2 < a1:
                        F_av[a2] -= dF_v
        else:
            for a1, M1, M2 in indices:
                if a1 not in mya or M2 <= m1 or M1 >= m2:
                    continue
                rm1 = max(M1, m1) - m1
                rm2 = min(M2, m2) - m1
                sm1 = max(M1, m1) - M1
                sm2 = min(M2, m2) - M1
                for a2 in a1a2.get_neighbors(a1):
                    _, N1, N2 = indices[a2]
                    dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
                    if dO_vmm is None:
                        continue
                    dT_vmm = dT_vmm[:, sm1:sm2]
                    dO_vmm = dO_vmm[:, sm1:sm2]
                    F_av[a1] += 2.0 * np.einsum(
                        'vmM, mM -> v', dT_vmm, rhoT_kin[rm1:rm2, N1:N2]).real
                    F_av[a1] -= 2.0 * np.einsum(
                        'vmM, mM -> v', dO_vmm, erhoT_ovl[rm1:rm2, N1:N2]).real

        for s, rhoT_s in spin_rho_pairs:
            add_pot_term(potential.vt_sR[s], wfs.basis, q, rhoT_s, F_av)

        if m2 > m1 and nI > 0:
            if is_sparse_p:
                for b, _, _ in wfs.P_aMi.layout.myindices:
                    P_loc, cols = wfs.P_aMi.get_sparse(b)
                    cols = as_np(cols)
                    if len(cols) == 0:
                        continue
                    P_conj = as_np(P_loc).conj()
                    dtype = P_conj.dtype
                    erhoP_mi = (
                        erhoT_ovl[:, cols].astype(dtype, copy=False) @ P_conj)
                    rhoP_s_mi = [
                        (s, rhoT_s[:, cols].astype(dtype, copy=False) @ P_conj)
                        for s, rhoT_s in spin_rho_pairs]
                    dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
                    net_mi = erhoP_mi @ dO_ii.T
                    for s, rhoP_mi in rhoP_s_mi:
                        dH_ii = as_np(dH_asii_cpu[b][s]).astype(
                            dtype, copy=False)
                        net_mi -= rhoP_mi @ dH_ii.T
                    for a in a1a2.get_neighbors(b):
                        _, M1, M2 = indices[a]
                        if M2 <= m1 or M1 >= m2:
                            continue
                        dPdR_vmi = tci_deriv.get_pair_P(b, a, q)
                        if dPdR_vmi is None:
                            continue
                        am1 = max(M1, m1) - m1
                        am2 = min(M2, m2) - m1
                        sm1 = max(M1, m1) - M1
                        sm2 = min(M2, m2) - M1
                        dE_v = 2.0 * np.einsum(
                            'vmi, mi -> vm',
                            dPdR_vmi[:, sm1:sm2],
                            net_mi[am1:am2]).real.sum(axis=1)
                        F_av[a] -= dE_v
                        F_av[b] += dE_v
            else:
                P_aMi_conj = as_np(wfs.P_aMi.data).conj()
                erhoP_mI = erhoT_ovl @ P_aMi_conj
                rhoP_s_mI = [(s, rhoT_s @ P_aMi_conj)
                             for s, rhoT_s in spin_rho_pairs]
                dtype = P_aMi_conj.dtype
                for b, I1, I2 in wfs.P_aMi.layout.myindices:
                    dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
                    net_mi = erhoP_mI[:, I1:I2] @ dO_ii.T
                    for s, rhoP_mI in rhoP_s_mI:
                        dH_ii = as_np(dH_asii_cpu[b][s]).astype(
                            dtype, copy=False)
                        net_mi -= rhoP_mI[:, I1:I2] @ dH_ii.T
                    for a in a1a2.get_neighbors(b):
                        _, M1, M2 = indices[a]
                        if M2 <= m1 or M1 >= m2:
                            continue
                        dPdR_vmi = tci_deriv.get_pair_P(b, a, q)
                        if dPdR_vmi is None:
                            continue
                        am1 = max(M1, m1) - m1
                        am2 = min(M2, m2) - m1
                        sm1 = max(M1, m1) - M1
                        sm2 = min(M2, m2) - M1
                        dE_v = 2.0 * np.einsum(
                            'vmi, mi -> vm',
                            dPdR_vmi[:, sm1:sm2],
                            net_mi[am1:am2]).real.sum(axis=1)
                        F_av[a] -= dE_v
                        F_av[b] += dE_v
        return

    # Collinear pairwise streaming without allocating full (nao, nao) rhoT_MM
    weight_deg = wfs.weight * wfs.spin_degeneracy
    if weight_deg == 0.0 or nao == 0:
        return
    occ_global = np.flatnonzero(wfs.occ_n != 0.0)
    n_occ = len(occ_global)
    if n_occ == 0:
        return

    f_occ = np.ascontiguousarray(
        weight_deg * wfs.occ_n[occ_global], dtype=float)
    fe_occ = np.ascontiguousarray(f_occ * wfs.eig_n[occ_global], dtype=float)
    if wfs.band_comm.size == 1:
        C_occ = as_np(wfs.C_nM.data[occ_global])
    elif (wfs.C_nM.dist.simple and wfs.C_nM.dist.columns == 1 and
          wfs.C_nM.dist.rows == wfs.band_comm.size):
        P = wfs.band_comm.size
        nb = wfs.nbands
        br = wfs.C_nM.dist.br
        r1, r2 = wfs.C_nM.dist.my_row_range()
        local_idx = occ_global[(occ_global >= r1) & (occ_global < r2)] - r1
        local_C = np.ascontiguousarray(as_np(wfs.C_nM.data[local_idx]))
        counts = np.empty(P, dtype=int)
        for r in range(P):
            rr1 = min(r * br, nb)
            rr2 = min(rr1 + br, nb)
            counts[r] = int(np.sum((occ_global >= rr1) & (occ_global < rr2)))
        scounts = np.full(P, len(local_idx) * nao, dtype=int)
        sdispls = np.zeros(P, dtype=int)
        rcounts = counts * nao
        rdispls = np.empty(P, dtype=int)
        rdispls[0] = 0
        if P > 1:
            np.cumsum(rcounts[:-1], out=rdispls[1:])
        C_occ = np.empty((n_occ, nao), dtype=wfs.dtype)
        wfs.band_comm.alltoallv(
            local_C.ravel(), scounts, sdispls,
            C_occ.ravel(), rcounts, rdispls)
    else:
        C_occ = as_np(wfs.C_nM.gather(broadcast=True).data[occ_global])

    a1a2 = tci_deriv.manytci.tci.a1a2
    if m1 == 0 and m2 == nao:
        for a1, M1, M2 in indices:
            if a1 not in mya or M2 <= M1:
                continue
            Cf_a1 = None
            Cfe_a1 = None
            for a2 in a1a2.get_neighbors(a1):
                if a2 > a1:
                    break
                _, N1, N2 = indices[a2]
                dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
                if dO_vmm is None:
                    continue
                if Cf_a1 is None:
                    C1 = C_occ[:, M1:M2]
                    Cf_a1 = (C1 * f_occ[:, None]).T
                    Cfe_a1 = (C1 * fe_occ[:, None]).T
                C2_conj = C_occ[:, N1:N2].conj()
                rho_blk = Cf_a1 @ C2_conj
                erho_blk = Cfe_a1 @ C2_conj
                dF_v = 2.0 * (
                    np.einsum('vmM, mM -> v', dT_vmm, rho_blk).real
                    - np.einsum('vmM, mM -> v', dO_vmm, erho_blk).real)
                F_av[a1] += dF_v
                if a2 < a1:
                    F_av[a2] -= dF_v
    else:
        for a1, M1, M2 in indices:
            if a1 not in mya or M2 <= m1 or M1 >= m2:
                continue
            rm1_g = max(M1, m1)
            rm2_g = min(M2, m2)
            sm1 = rm1_g - M1
            sm2 = rm2_g - M1
            Cf_a1 = None
            Cfe_a1 = None
            for a2 in a1a2.get_neighbors(a1):
                _, N1, N2 = indices[a2]
                dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
                if dO_vmm is None:
                    continue
                if Cf_a1 is None:
                    C1 = C_occ[:, rm1_g:rm2_g]
                    Cf_a1 = (C1 * f_occ[:, None]).T
                    Cfe_a1 = (C1 * fe_occ[:, None]).T
                C2_conj = C_occ[:, N1:N2].conj()
                rho_blk = Cf_a1 @ C2_conj
                erho_blk = Cfe_a1 @ C2_conj
                F_av[a1] += 2.0 * np.einsum(
                    'vmM, mM -> v', dT_vmm[:, sm1:sm2], rho_blk).real
                F_av[a1] -= 2.0 * np.einsum(
                    'vmM, mM -> v', dO_vmm[:, sm1:sm2], erho_blk).real

    if hasattr(wfs.basis, 'calculate_force_contribution_cf'):
        F_av += wfs.basis.calculate_force_contribution_cf(
            potential.vt_sR[wfs.spin].data, C_occ, f_occ, q)
    else:
        rhoT_s = (C_occ[:, m1:m2] * f_occ[:, None]).T @ C_occ.conj()
        add_pot_term(potential.vt_sR[wfs.spin], wfs.basis, q, rhoT_s, F_av)

    if m2 > m1 and nI > 0:
        if is_sparse_p:
            for b, _, _ in wfs.P_aMi.layout.myindices:
                P_loc, cols = wfs.P_aMi.get_sparse(b)
                cols = as_np(cols)
                if len(cols) == 0:
                    continue
                P_conj = as_np(P_loc).conj()
                dtype = P_conj.dtype
                CP_ni = (
                    C_occ[:, cols].astype(dtype, copy=False).conj() @ P_conj)
                dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
                dH_ii = as_np(potential.dH_asii[b][wfs.spin]).astype(
                    dtype, copy=False)
                W_ni = ((CP_ni * fe_occ[:, None]) @ dO_ii.T -
                        (CP_ni * f_occ[:, None]) @ dH_ii.T)
                for a in a1a2.get_neighbors(b):
                    _, M1, M2 = indices[a]
                    if M2 <= m1 or M1 >= m2:
                        continue
                    dPdR_vmi = tci_deriv.get_pair_P(b, a, q)
                    if dPdR_vmi is None:
                        continue
                    rm1_g = max(M1, m1)
                    rm2_g = min(M2, m2)
                    sm1 = rm1_g - M1
                    sm2 = rm2_g - M1
                    net_ami = (
                        C_occ[:, rm1_g:rm2_g].astype(dtype, copy=False).T
                        @ W_ni)
                    dE_v = 2.0 * np.einsum(
                        'vmi, mi -> vm',
                        dPdR_vmi[:, sm1:sm2], net_ami).real.sum(axis=1)
                    F_av[a] -= dE_v
                    F_av[b] += dE_v
        else:
            P_aMi_conj = as_np(wfs.P_aMi.data).conj()
            dtype = P_aMi_conj.dtype
            CP_nI = C_occ.astype(dtype, copy=False).conj() @ P_aMi_conj
            for b, I1, I2 in wfs.P_aMi.layout.myindices:
                dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
                dH_ii = as_np(potential.dH_asii[b][wfs.spin]).astype(
                    dtype, copy=False)
                CP_b = CP_nI[:, I1:I2]
                W_ni = ((CP_b * fe_occ[:, None]) @ dO_ii.T -
                        (CP_b * f_occ[:, None]) @ dH_ii.T)
                for a in a1a2.get_neighbors(b):
                    _, M1, M2 = indices[a]
                    if M2 <= m1 or M1 >= m2:
                        continue
                    dPdR_vmi = tci_deriv.get_pair_P(b, a, q)
                    if dPdR_vmi is None:
                        continue
                    rm1_g = max(M1, m1)
                    rm2_g = min(M2, m2)
                    sm1 = rm1_g - M1
                    sm2 = rm2_g - M1
                    net_ami = (
                        C_occ[:, rm1_g:rm2_g].astype(dtype, copy=False).T
                        @ W_ni)
                    dE_v = 2.0 * np.einsum(
                        'vmi, mi -> vm',
                        dPdR_vmi[:, sm1:sm2], net_ami).real.sum(axis=1)
                    F_av[a] -= dE_v
                    F_av[b] += dE_v


def _einsum_vmm_real(A_vmm: np.ndarray, B_mm: np.ndarray) -> np.ndarray:
    """Compute Re(sum_{m,M} A_vmm[:, m, M] * B_mm[m, M]) for (3, m, M)."""
    if A_vmm.size == 0 or B_mm.size == 0:
        return np.zeros(3, dtype=float)
    if A_vmm.shape == (3, *B_mm.shape) and A_vmm.flags.c_contiguous:
        if not np.iscomplexobj(A_vmm):
            A_2d = A_vmm.reshape(3, -1)
            B_1d = np.ascontiguousarray(B_mm.real).ravel()
            return A_2d @ B_1d
        if not np.iscomplexobj(B_mm):
            B_1d = np.ascontiguousarray(B_mm).ravel()
            return np.ascontiguousarray(A_vmm.real).reshape(3, -1) @ B_1d
        return (A_vmm.reshape(3, -1) @ B_mm.reshape(-1)).real
    return np.einsum('vmM, mM -> v', A_vmm, B_mm).real


def _add_paw_terms_cached(wfs: LCAOWaveFunctions,
                          setups,
                          dH_asii_cpu,
                          dPdR_avMi: dict[int, Array3D],
                          erhoT_ovl: np.ndarray,
                          spin_rho_pairs: list[tuple[int, np.ndarray]],
                          indices: list[tuple[int, int, int]],
                          F_av: Array2D,
                          my_row_range: tuple[int, int],
                          is_sparse_p: bool) -> None:
    """Batch PAW overlap and atomic-density force terms across local atoms."""
    m1, m2 = my_row_range
    if m2 <= m1 or not dPdR_avMi:
        return

    if is_sparse_p:
        for b, dPdR_vMi in dPdR_avMi.items():
            P_Mi, col_idx = wfs.P_aMi.get_sparse(b)
            col_idx = as_np(col_idx)
            if len(col_idx) == 0:
                continue
            P_conj = as_np(P_Mi).conj()
            dtype = P_conj.dtype
            erho_loc = erhoT_ovl[:, col_idx].astype(dtype, copy=False)
            net_mi = (erho_loc @ P_conj) @ setups[b].dO_ii.astype(
                dtype, copy=False).T
            for s, rhoT_s in spin_rho_pairs:
                rho_loc = rhoT_s[:, col_idx].astype(dtype, copy=False)
                dH_ii = as_np(dH_asii_cpu[b][s]).astype(dtype, copy=False)
                net_mi -= (rho_loc @ P_conj) @ dH_ii.T
            ZE_vM = np.einsum('vmi, mi -> vm',
                              dPdR_vMi[:, m1:m2], net_mi).real
            for a, M1, M2 in indices:
                if M2 > m1 and M1 < m2:
                    am1 = max(M1, m1) - m1
                    am2 = min(M2, m2) - m1
                    dE_v = 2 * ZE_vM[:, am1:am2].sum(axis=1)
                    F_av[a] -= dE_v
                    F_av[b] += dE_v
        return

    if wfs.P_aMi.data.size == 0:
        return
    P_aMi_conj = as_np(wfs.P_aMi.data).conj()
    dtype = P_aMi_conj.dtype
    erhoP_mI = erhoT_ovl.astype(dtype, copy=False) @ P_aMi_conj
    rhoP_s_mI = [(s, rhoT_s.astype(dtype, copy=False) @ P_aMi_conj)
                 for s, rhoT_s in spin_rho_pairs]
    my_i_range = {b: (I1, I2) for b, I1, I2 in wfs.P_aMi.layout.myindices}

    for b, dPdR_vMi in dPdR_avMi.items():
        if b in my_i_range:
            I1, I2 = my_i_range[b]
            dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
            net_mi = erhoP_mI[:, I1:I2] @ dO_ii.T
            for s, rhoP_mI in rhoP_s_mI:
                dH_ii = as_np(dH_asii_cpu[b][s]).astype(dtype, copy=False)
                net_mi -= rhoP_mI[:, I1:I2] @ dH_ii.T
        else:
            P_conj = as_np(wfs.P_aMi[b]).conj()
            dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
            net_mi = (erhoT_ovl.astype(dtype, copy=False) @ P_conj) @ dO_ii.T
            for s, rhoT_s in spin_rho_pairs:
                dH_ii = as_np(dH_asii_cpu[b][s]).astype(dtype, copy=False)
                net_mi -= (
                    rhoT_s.astype(dtype, copy=False) @ P_conj) @ dH_ii.T
        ZE_vM = np.einsum('vmi, mi -> vm', dPdR_vMi[:, m1:m2], net_mi).real
        for a, M1, M2 in indices:
            if M2 > m1 and M1 < m2:
                am1 = max(M1, m1) - m1
                am2 = min(M2, m2) - m1
                dE_v = 2 * ZE_vM[:, am1:am2].sum(axis=1)
                F_av[a] -= dE_v
                F_av[b] += dE_v


def _add_streaming_nonpot_terms(
    wfs: LCAOWaveFunctions,
    setups,
    dH_asii_cpu,
    rhoT_kin: np.ndarray,
    erhoT_ovl: np.ndarray,
    spin_rho_pairs: list[tuple[int, np.ndarray]],
    indices: list[tuple[int, int, int]],
    F_av: Array2D,
    my_row_range: tuple[int, int],
    is_sparse_p: bool,
) -> None:
    """Streaming pairwise kinetic, overlap, and PAW force contributions."""
    m1, m2 = my_row_range
    tci_deriv = wfs.tci_derivatives
    q = wfs.q
    nao = tci_deriv.nao
    mya = set(wfs.atomdist.indices)
    a1a2 = tci_deriv.manytci.tci.a1a2
    nI = sum(setup.ni for setup in setups)

    if m1 == 0 and m2 == nao:
        for a1, M1, M2 in indices:
            if a1 not in mya:
                continue
            for a2 in a1a2.get_neighbors(a1):
                if a2 > a1:
                    break
                _, N1, N2 = indices[a2]
                dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
                if dO_vmm is None:
                    continue
                dF_v = 2.0 * (
                    _einsum_vmm_real(dT_vmm, rhoT_kin[M1:M2, N1:N2])
                    - _einsum_vmm_real(dO_vmm, erhoT_ovl[M1:M2, N1:N2]))
                F_av[a1] += dF_v
                if a2 < a1:
                    F_av[a2] -= dF_v
    else:
        for a1, M1, M2 in indices:
            if a1 not in mya or M2 <= m1 or M1 >= m2:
                continue
            rm1 = max(M1, m1) - m1
            rm2 = min(M2, m2) - m1
            sm1 = max(M1, m1) - M1
            sm2 = min(M2, m2) - M1
            for a2 in a1a2.get_neighbors(a1):
                _, N1, N2 = indices[a2]
                dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
                if dO_vmm is None:
                    continue
                F_av[a1] += 2.0 * _einsum_vmm_real(
                    dT_vmm[:, sm1:sm2], rhoT_kin[rm1:rm2, N1:N2])
                F_av[a1] -= 2.0 * _einsum_vmm_real(
                    dO_vmm[:, sm1:sm2], erhoT_ovl[rm1:rm2, N1:N2])

    if m2 <= m1 or nI <= 0:
        return
    if is_sparse_p:
        for b, _, _ in wfs.P_aMi.layout.myindices:
            P_loc, cols = wfs.P_aMi.get_sparse(b)
            cols = as_np(cols)
            if len(cols) == 0:
                continue
            P_conj = as_np(P_loc).conj()
            dtype = P_conj.dtype
            erhoP_mi = (
                erhoT_ovl[:, cols].astype(dtype, copy=False) @ P_conj)
            rhoP_s_mi = [
                (s, rhoT_s[:, cols].astype(dtype, copy=False) @ P_conj)
                for s, rhoT_s in spin_rho_pairs]
            dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
            net_mi = erhoP_mi @ dO_ii.T
            for s, rhoP_mi in rhoP_s_mi:
                dH_ii = as_np(dH_asii_cpu[b][s]).astype(dtype, copy=False)
                net_mi -= rhoP_mi @ dH_ii.T
            for a in a1a2.get_neighbors(b):
                _, M1, M2 = indices[a]
                if M2 <= m1 or M1 >= m2:
                    continue
                dPdR_vmi = tci_deriv.get_pair_P(b, a, q)
                if dPdR_vmi is None:
                    continue
                am1 = max(M1, m1) - m1
                am2 = min(M2, m2) - m1
                sm1 = max(M1, m1) - M1
                sm2 = min(M2, m2) - M1
                dE_v = 2.0 * np.einsum(
                    'vmi, mi -> vm',
                    dPdR_vmi[:, sm1:sm2],
                    net_mi[am1:am2]).real.sum(axis=1)
                F_av[a] -= dE_v
                F_av[b] += dE_v
    else:
        P_aMi_conj = as_np(wfs.P_aMi.data).conj()
        erhoP_mI = erhoT_ovl @ P_aMi_conj
        rhoP_s_mI = [(s, rhoT_s @ P_aMi_conj)
                     for s, rhoT_s in spin_rho_pairs]
        dtype = P_aMi_conj.dtype
        for b, I1, I2 in wfs.P_aMi.layout.myindices:
            dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
            net_mi = erhoP_mI[:, I1:I2] @ dO_ii.T
            for s, rhoP_mI in rhoP_s_mI:
                dH_ii = as_np(dH_asii_cpu[b][s]).astype(dtype, copy=False)
                net_mi -= rhoP_mI[:, I1:I2] @ dH_ii.T
            for a in a1a2.get_neighbors(b):
                _, M1, M2 = indices[a]
                if M2 <= m1 or M1 >= m2:
                    continue
                dPdR_vmi = tci_deriv.get_pair_P(b, a, q)
                if dPdR_vmi is None:
                    continue
                am1 = max(M1, m1) - m1
                am2 = min(M2, m2) - m1
                sm1 = max(M1, m1) - M1
                sm2 = min(M2, m2) - M1
                dE_v = 2.0 * np.einsum(
                    'vmi, mi -> vm',
                    dPdR_vmi[:, sm1:sm2],
                    net_mi[am1:am2]).real.sum(axis=1)
                F_av[a] -= dE_v
                F_av[b] += dE_v


def _alloc_force_sparse_views(n_comp: int, Mloc: int, Mmax: int,
                              sub_shapes: list[tuple[int, int]]):
    """Allocate a single flat buffer backing per-x compact force blocks."""
    total_elems = Mloc * Mmax + sum(
        nr * nc for nr, nc in sub_shapes[1:] if nr > 0 and nc > 0)
    flat = np.zeros(n_comp * total_elems, dtype=float)
    off = n_comp * Mloc * Mmax
    if n_comp == 1:
        sub_list: list[np.ndarray | None] = [
            flat[:off].reshape(Mloc, Mmax)]
        for nr, nc in sub_shapes[1:]:
            if nr > 0 and nc > 0:
                sz = nr * nc
                sub_list.append(flat[off:off + sz].reshape(nr, nc))
                off += sz
            else:
                sub_list.append(None)
    else:
        sub_list = [flat[:off].reshape(n_comp, Mloc, Mmax)]
        for nr, nc in sub_shapes[1:]:
            if nr > 0 and nc > 0:
                sz = n_comp * nr * nc
                sub_list.append(flat[off:off + sz].reshape(n_comp, nr, nc))
                off += sz
            else:
                sub_list.append(None)
    return flat, sub_list


def _accum_force_sparse(rhoT_MM: np.ndarray,
                        phases_x: np.ndarray,
                        C_list: list[np.ndarray | None],
                        S_list: list[np.ndarray | None],
                        row_slices_x: list,
                        col_slices_x: list,
                        comp: int | None = None) -> bool:
    """Accumulate cos/sin-weighted rhoT into compact force blocks."""
    is_cplx = np.iscomplexobj(rhoT_MM)
    n_x = len(C_list)
    c0 = C_list[0] if comp is None else C_list[0][comp]
    c0 += float(phases_x[0].real) * rhoT_MM.real
    if is_cplx:
        s0 = S_list[0] if comp is None else S_list[0][comp]
        s0 += float(phases_x[0].imag) * rhoT_MM.imag
    for x in range(1, n_x):
        c_arr = C_list[x]
        if c_arr is None:
            continue
        c_dst = c_arr if comp is None else c_arr[comp]
        s_dst = ((S_list[x] if comp is None else S_list[x][comp])
                 if is_cplx else None)
        pr = float(phases_x[x].real)
        pi_v = float(phases_x[x].imag)
        r_sl = row_slices_x[x]
        c_sl = col_slices_x[x]
        if len(r_sl) == 1 and len(c_sl) == 1:
            r0, r1, _, _ = r_sl[0]
            c0_i, c1_i, _, _ = c_sl[0]
            blk = rhoT_MM[r0:r1, c0_i:c1_i]
            c_dst += pr * blk.real
            if is_cplx:
                s_dst += pi_v * blk.imag
        else:
            for r0, r1, ri0, ri1 in r_sl:
                for c0_i, c1_i, ci0, ci1 in c_sl:
                    blk = rhoT_MM[r0:r1, c0_i:c1_i]
                    c_dst[ri0:ri1, ci0:ci1] += pr * blk.real
                    if is_cplx:
                        s_dst[ri0:ri1, ci0:ci1] += pi_v * blk.imag
    return is_cplx


def add_force_contributions_ibz(ibzwfs,
                                potential: Potential,
                                F_av: Array2D) -> None:
    """Compute local k-point/spin force contributions across ibzwfs."""
    wfs_list = list(ibzwfs)
    kpt_comm = ibzwfs.kpt_comm

    has_wfs = 1 if wfs_list else 0
    if kpt_comm.size > 1:
        all_have_wfs = kpt_comm.min_scalar(has_wfs) == 1
    else:
        all_have_wfs = bool(has_wfs)

    if not wfs_list:
        return

    wfs0 = wfs_list[0]
    nao = wfs0.tci_derivatives.nao
    nq = wfs0.tci_derivatives.manytci.nq
    setups = wfs0.setups
    nI = sum(setup.ni for setup in setups)
    itemsize = 16 if np.issubdtype(wfs0.dtype, np.complexfloating) else 8
    est_bytes = nq * (6 * nao * nao + 3 * nao * nI) * itemsize
    use_cached_tci = (est_bytes <= _MAX_TCI_CACHE_BYTES)

    import gpaw.lfc as lfc_mod

    basis = wfs0.basis
    indices = []
    M1 = 0
    for a, sphere in enumerate(basis.sphere_a):
        M2 = M1 + sphere.Mmax
        indices.append((a, M1, M2))
        M1 = M2

    dH_asii_cpu = potential.dH_asii.to_cpu()
    Mloc = basis.Mstop - basis.Mstart
    Mmax = basis.Mmax
    sdisp_xc = getattr(basis, 'sdisp_xc', None)
    n_x = len(sdisp_xc) if sdisp_xc is not None else 0
    row_bytes = max(1, Mloc * Mmax * 8)
    chunk_x = max(1, (16 * 1024 * 1024) // row_bytes)

    is_bloch_x = (
        sdisp_xc is not None and
        hasattr(basis, 'calculate_force_contribution_x') and
        not (getattr(basis, 'gamma', True) and
             getattr(basis, 'dtype', float) == float) and
        n_x > 0 and Mloc > 0 and Mmax > 0)
    has_sparse_force = (
        is_bloch_x and n_x > 1 and
        hasattr(basis, 'calculate_force_contribution_x_sparse') and
        hasattr(basis, '_get_x_force_sparse_layout') and
        hasattr(basis.lfc, 'active_x_masks'))
    is_gpu = (wfs0.xp is not np and not cupy_is_fake)
    use_gpu_force_x = False
    if (is_gpu and is_bloch_x and
            hasattr(basis, '_can_use_gpu_lfc_x') and
            basis._can_use_gpu_lfc_x()):
        gpu_lfc = basis._get_gpu_lfc()
        if (gpu_lfc is not None and gpu_lfc != 'empty' and
                hasattr(gpu_lfc, 'calculate_force_contribution_x')):
            use_gpu_force_x = True

    if wfs0.ncomponents == 4:
        nc_pot_bytes = 4 * 2 * n_x * Mloc * Mmax * 8
        can_dense_nc = (
            is_bloch_x and nc_pot_bytes <= lfc_mod._MAX_DENSE_VXMM_BYTES)
        use_gpu_nc = use_gpu_force_x and can_dense_nc
        use_sparse_nc = (
            not can_dense_nc and has_sparse_force)
        can_pot_x_nc = can_dense_nc or use_sparse_nc
        if use_sparse_nc:
            row_map, col_map, row_slices_x, col_slices_x, sub_shapes = (
                basis._get_x_force_sparse_layout())
            sparse_elems = Mloc * Mmax + sum(
                nr * nc for nr, nc in sub_shapes[1:] if nr > 0 and nc > 0)
            payload_bytes = 4 * 2 * sparse_elems * 8
        else:
            payload_bytes = nc_pot_bytes
        use_kpt_split = (
            all_have_wfs and
            can_pot_x_nc and
            not use_gpu_nc and
            kpt_comm.size > 1 and
            hasattr(basis, '_can_kpt_split') and
            basis._can_kpt_split(kpt_comm, payload_bytes))
        batch_offset = kpt_comm.rank if use_kpt_split else 0
        batch_stride = kpt_comm.size if use_kpt_split else 1
        batch_pot_nc = (
            use_kpt_split or
            (can_pot_x_nc and (len(wfs_list) > 1 or n_x <= 27 or
                               use_sparse_nc or use_gpu_nc)))
        if not batch_pot_nc:
            for wfs in wfs_list:
                add_force_contributions(wfs, potential, F_av)
            return

        has_complex = False
        if use_sparse_nc:
            C_flat, C_list = _alloc_force_sparse_views(
                4, Mloc, Mmax, sub_shapes)
            S_flat, S_list = _alloc_force_sparse_views(
                4, Mloc, Mmax, sub_shapes)
        elif use_gpu_nc:
            xp = wfs0.xp
            C_4xMM = xp.zeros((4, n_x, Mloc, Mmax), dtype=float)
            S_4xMM = xp.zeros((4, n_x, Mloc, Mmax), dtype=float)
        else:
            C_4xMM = np.zeros((4, n_x, Mloc, Mmax), dtype=float)
            S_4xMM = np.zeros((4, n_x, Mloc, Mmax), dtype=float)

        for wfs in wfs_list:
            my_row_range = wfs.T_MM.dist.my_row_range()
            m1, m2 = my_row_range
            tci_deriv = wfs.tci_derivatives
            q = wfs.q
            mya = set(wfs.atomdist.indices)
            is_sparse_p = isinstance(wfs.P_aMi, SparseAtomProjectors)

            rhoT_s_MM, erhoT_ovl = (
                wfs.calculate_noncollinear_force_density_matrices(m1, m2))
            spin_rho_pairs = list(enumerate(rhoT_s_MM))

            if use_cached_tci:
                dThetadR_vMM, dTdR_vMM, dPdR_avMi = (
                    tci_deriv.calculate_derivatives(q))
                add_kinetic_term(rhoT_s_MM[0], dTdR_vMM[:, m1:m2], F_av,
                                 indices, mya, my_row_range)
                add_den_mat_term(erhoT_ovl, dThetadR_vMM[:, m1:m2], F_av,
                                 indices, mya, my_row_range)
                _add_paw_terms_cached(
                    wfs, setups, dH_asii_cpu, dPdR_avMi, erhoT_ovl,
                    spin_rho_pairs, indices, F_av, my_row_range, is_sparse_p)
            else:
                _add_streaming_nonpot_terms(
                    wfs, setups, dH_asii_cpu, rhoT_s_MM[0], erhoT_ovl,
                    spin_rho_pairs, indices, F_av, my_row_range, is_sparse_p)

            phases_x = np.exp(2j * np.pi * (sdisp_xc @ wfs.kpt_c))
            if use_sparse_nc:
                for c, rhoT_c in enumerate(rhoT_s_MM):
                    if _accum_force_sparse(
                            rhoT_c, phases_x, C_list, S_list,
                            row_slices_x, col_slices_x, comp=c):
                        has_complex = True
            elif use_gpu_nc:
                xp = wfs0.xp
                P_cos = xp.asarray(
                    np.ascontiguousarray(phases_x.real[:, None]))
                P_sin = xp.asarray(
                    np.ascontiguousarray(phases_x.imag[:, None]))
                for c, rhoT_c in enumerate(rhoT_s_MM):
                    rho_re = xp.asarray(
                        np.ascontiguousarray(rhoT_c.real).reshape(1, -1))
                    for x0 in range(0, n_x, chunk_x):
                        x1 = min(x0 + chunk_x, n_x)
                        C_4xMM[c, x0:x1].reshape((x1 - x0, -1))[:] += (
                            P_cos[x0:x1] @ rho_re)
                    if np.iscomplexobj(rhoT_c):
                        has_complex = True
                        rho_im = xp.asarray(
                            np.ascontiguousarray(rhoT_c.imag).reshape(1, -1))
                        for x0 in range(0, n_x, chunk_x):
                            x1 = min(x0 + chunk_x, n_x)
                            S_4xMM[c, x0:x1].reshape((x1 - x0, -1))[:] += (
                                P_sin[x0:x1] @ rho_im)
            else:
                P_cos = np.ascontiguousarray(phases_x.real[:, None])
                P_sin = np.ascontiguousarray(phases_x.imag[:, None])
                for c, rhoT_c in enumerate(rhoT_s_MM):
                    rho_re = np.ascontiguousarray(rhoT_c.real).reshape(1, -1)
                    for x0 in range(0, n_x, chunk_x):
                        x1 = min(x0 + chunk_x, n_x)
                        C_4xMM[c, x0:x1].reshape(x1 - x0, -1)[:] += (
                            P_cos[x0:x1] @ rho_re)
                    if np.iscomplexobj(rhoT_c):
                        has_complex = True
                        rho_im = np.ascontiguousarray(
                            rhoT_c.imag).reshape(1, -1)
                        for x0 in range(0, n_x, chunk_x):
                            x1 = min(x0 + chunk_x, n_x)
                            S_4xMM[c, x0:x1].reshape(x1 - x0, -1)[:] += (
                                P_sin[x0:x1] @ rho_im)

        if use_sparse_nc:
            if use_kpt_split:
                any_complex = kpt_comm.max_scalar(int(has_complex)) > 0
                kpt_comm.sum(C_flat)
                if any_complex:
                    kpt_comm.sum(S_flat)
                    has_complex = True
                else:
                    has_complex = False
            vt_4G = np.ascontiguousarray(
                np.stack([as_np(potential.vt_sR[c].data) for c in range(4)],
                         axis=0),
                dtype=float)
            if not has_complex:
                del S_flat, S_list
                F_av += basis.calculate_force_contribution_x_sparse(
                    vt_4G, C_list, C_list, row_map, col_map,
                    batch_offset=batch_offset, batch_stride=batch_stride)
                del C_flat, C_list
            else:
                tmp = C_flat - S_flat
                S_flat += C_flat
                C_flat[:] = tmp
                del tmp
                F_av += basis.calculate_force_contribution_x_sparse(
                    vt_4G, C_list, S_list, row_map, col_map,
                    batch_offset=batch_offset, batch_stride=batch_stride)
                del C_flat, S_flat, C_list, S_list
            return

        if use_gpu_nc:
            xp = wfs0.xp
            vt_4G = xp.ascontiguousarray(
                xp.stack([potential.vt_sR[c].data for c in range(4)], axis=0),
                dtype=float)
            if not has_complex:
                del S_4xMM
                F_av += basis.calculate_force_contribution_x(
                    vt_4G, C_4xMM, C_4xMM)
                del C_4xMM
            else:
                rho_pos = C_4xMM - S_4xMM
                S_4xMM += C_4xMM
                del C_4xMM
                F_av += basis.calculate_force_contribution_x(
                    vt_4G, rho_pos, S_4xMM)
                del rho_pos, S_4xMM
            return

        if use_kpt_split:
            any_complex = kpt_comm.max_scalar(int(has_complex)) > 0
            kpt_comm.sum(C_4xMM)
            if any_complex:
                kpt_comm.sum(S_4xMM)
                has_complex = True
            else:
                has_complex = False

        vt_4G = np.ascontiguousarray(
            np.stack([as_np(potential.vt_sR[c].data) for c in range(4)],
                     axis=0),
            dtype=float)
        if not has_complex:
            del S_4xMM
            F_av += basis.calculate_force_contribution_x(
                vt_4G, C_4xMM, C_4xMM,
                batch_offset=batch_offset,
                batch_stride=batch_stride)
            del C_4xMM
        else:
            tmp_diff = np.empty((min(chunk_x, n_x), Mloc, Mmax), dtype=float)
            for c in range(4):
                for x0 in range(0, n_x, chunk_x):
                    x1 = min(x0 + chunk_x, n_x)
                    t_sl = tmp_diff[:x1 - x0]
                    np.subtract(C_4xMM[c, x0:x1], S_4xMM[c, x0:x1], out=t_sl)
                    S_4xMM[c, x0:x1] += C_4xMM[c, x0:x1]  # rho_neg = C + S
                    C_4xMM[c, x0:x1] = t_sl              # rho_pos = C - S
            del tmp_diff
            F_av += basis.calculate_force_contribution_x(
                vt_4G, C_4xMM, S_4xMM,
                batch_offset=batch_offset,
                batch_stride=batch_stride)
            del C_4xMM, S_4xMM
        return

    # Collinear path
    single_q_bytes = (6 * nao * nao + 3 * nao * nI) * itemsize
    if (not use_cached_tci and
            (not is_bloch_x or single_q_bytes > _MAX_SINGLE_Q_CACHE_BYTES)):
        for wfs in wfs_list:
            add_force_contributions(wfs, potential, F_av)
        return

    vt_cpu_by_s: dict[int, np.ndarray] = {}

    wfs_by_spin: dict[int, list[LCAOWaveFunctions]] = {}
    for wfs in wfs_list:
        wfs_by_spin.setdefault(wfs.spin, []).append(wfs)

    dense_pot_bytes = 2 * n_x * Mloc * Mmax * 8
    can_dense_x = (
        is_bloch_x and dense_pot_bytes <= lfc_mod._MAX_DENSE_VXMM_BYTES)
    use_gpu_col = use_gpu_force_x and can_dense_x
    use_sparse_x = (
        not can_dense_x and has_sparse_force)
    can_pot_x = can_dense_x or use_sparse_x
    if not use_cached_tci and not can_pot_x:
        for wfs in wfs_list:
            add_force_contributions(wfs, potential, F_av)
        return

    if use_sparse_x:
        row_map, col_map, row_slices_x, col_slices_x, sub_shapes = (
            basis._get_x_force_sparse_layout())
        sparse_elems = Mloc * Mmax + sum(
            nr * nc for nr, nc in sub_shapes[1:] if nr > 0 and nc > 0)
        payload_bytes = 2 * sparse_elems * 8
    else:
        payload_bytes = dense_pot_bytes

    use_kpt_split = (
        all_have_wfs and
        can_pot_x and
        not use_gpu_col and
        Mloc > 0 and Mmax > 0 and
        kpt_comm.size > 1 and
        hasattr(basis, '_can_kpt_split') and
        basis._can_kpt_split(kpt_comm, payload_bytes))
    batch_offset = kpt_comm.rank if use_kpt_split else 0
    batch_stride = kpt_comm.size if use_kpt_split else 1

    spin_iter = (range(ibzwfs.nspins) if use_kpt_split
                 else list(wfs_by_spin.keys()))

    for s in spin_iter:
        spin_wfs = wfs_by_spin.get(s, ())
        batch_pot = (use_kpt_split or
                     (can_pot_x and (len(spin_wfs) > 1 or
                                     n_x <= 27 or
                                     use_sparse_x or
                                     use_gpu_col)))
        if batch_pot and not use_gpu_col:
            if s not in vt_cpu_by_s:
                vt_cpu_by_s[s] = np.ascontiguousarray(
                    as_np(potential.vt_sR[s].data))
            vt_cpu = vt_cpu_by_s[s]
        else:
            vt_cpu = None
        if batch_pot and Mloc > 0 and Mmax > 0:
            if use_sparse_x:
                C_flat, C_list = _alloc_force_sparse_views(
                    1, Mloc, Mmax, sub_shapes)
                S_flat, S_list = _alloc_force_sparse_views(
                    1, Mloc, Mmax, sub_shapes)
                C_xMM = S_xMM = None
            elif use_gpu_col:
                xp = wfs0.xp
                C_xMM = xp.zeros((n_x, Mloc, Mmax), dtype=float)
                S_xMM = xp.zeros((n_x, Mloc, Mmax), dtype=float)
                C_flat = S_flat = C_list = S_list = None
            else:
                C_xMM = np.zeros((n_x, Mloc, Mmax), dtype=float)
                S_xMM = np.zeros((n_x, Mloc, Mmax), dtype=float)
                C_flat = S_flat = C_list = S_list = None
            has_complex = False
        else:
            C_xMM = S_xMM = C_flat = S_flat = C_list = S_list = None
            has_complex = False

        for wfs in spin_wfs:
            my_row_range = wfs.T_MM.dist.my_row_range()
            m1, m2 = my_row_range
            tci_deriv = wfs.tci_derivatives
            q = wfs.q
            mya = set(wfs.atomdist.indices)
            is_sparse_p = isinstance(wfs.P_aMi, SparseAtomProjectors)

            rhoT_MM = as_np(wfs.calculate_density_matrix(transposed=True))
            erhoT_MM = as_np(
                wfs.calculate_density_matrix(transposed=True, eigs=True))

            if use_cached_tci:
                dThetadR_vMM, dTdR_vMM, dPdR_avMi = (
                    tci_deriv.calculate_derivatives(q))
                add_kinetic_term(rhoT_MM, dTdR_vMM[:, m1:m2], F_av, indices,
                                 mya, my_row_range)
                add_den_mat_term(erhoT_MM, dThetadR_vMM[:, m1:m2], F_av,
                                 indices, mya, my_row_range)
                _add_paw_terms_cached(
                    wfs, setups, dH_asii_cpu, dPdR_avMi, erhoT_MM,
                    [(s, rhoT_MM)], indices, F_av, my_row_range, is_sparse_p)
            else:
                _add_streaming_nonpot_terms(
                    wfs, setups, dH_asii_cpu, rhoT_MM, erhoT_MM,
                    [(s, rhoT_MM)], indices, F_av, my_row_range, is_sparse_p)

            if batch_pot:
                if Mloc > 0 and Mmax > 0:
                    phases_x = np.exp(2j * np.pi * (sdisp_xc @ wfs.kpt_c))
                    if use_sparse_x:
                        if _accum_force_sparse(
                                rhoT_MM, phases_x, C_list, S_list,
                                row_slices_x, col_slices_x):
                            has_complex = True
                    elif use_gpu_col:
                        xp = wfs0.xp
                        P_cos = xp.asarray(
                            np.ascontiguousarray(phases_x.real[:, None]))
                        rho_re = xp.asarray(
                            np.ascontiguousarray(rhoT_MM.real).reshape(1, -1))
                        for x0 in range(0, n_x, chunk_x):
                            x1 = min(x0 + chunk_x, n_x)
                            C_xMM[x0:x1].reshape((x1 - x0, -1))[:] += (
                                P_cos[x0:x1] @ rho_re)
                        if np.iscomplexobj(rhoT_MM):
                            has_complex = True
                            P_sin = xp.asarray(
                                np.ascontiguousarray(phases_x.imag[:, None]))
                            rho_im = xp.asarray(
                                np.ascontiguousarray(
                                    rhoT_MM.imag).reshape(1, -1))
                            for x0 in range(0, n_x, chunk_x):
                                x1 = min(x0 + chunk_x, n_x)
                                S_xMM[x0:x1].reshape((x1 - x0, -1))[:] += (
                                    P_sin[x0:x1] @ rho_im)
                    else:
                        P_cos = np.ascontiguousarray(phases_x.real[:, None])
                        rho_re = np.ascontiguousarray(
                            rhoT_MM.real).reshape(1, -1)
                        for x0 in range(0, n_x, chunk_x):
                            x1 = min(x0 + chunk_x, n_x)
                            C_xMM[x0:x1].reshape(x1 - x0, -1)[:] += (
                                P_cos[x0:x1] @ rho_re)
                        if np.iscomplexobj(rhoT_MM):
                            has_complex = True
                            P_sin = np.ascontiguousarray(
                                phases_x.imag[:, None])
                            rho_im = np.ascontiguousarray(
                                rhoT_MM.imag).reshape(1, -1)
                            for x0 in range(0, n_x, chunk_x):
                                x1 = min(x0 + chunk_x, n_x)
                                S_xMM[x0:x1].reshape(x1 - x0, -1)[:] += (
                                    P_sin[x0:x1] @ rho_im)
            else:
                F_av += wfs.basis.calculate_force_contribution(
                    potential.vt_sR[s].data, rhoT_MM, q)

        if batch_pot and Mloc > 0 and Mmax > 0:
            if use_sparse_x:
                if use_kpt_split:
                    any_complex = kpt_comm.max_scalar(int(has_complex)) > 0
                    kpt_comm.sum(C_flat)
                    if any_complex:
                        kpt_comm.sum(S_flat)
                        has_complex = True
                    else:
                        has_complex = False
                if not has_complex:
                    del S_flat, S_list
                    F_av += basis.calculate_force_contribution_x_sparse(
                        vt_cpu, C_list, C_list, row_map, col_map,
                        batch_offset=batch_offset,
                        batch_stride=batch_stride)
                    del C_flat, C_list
                else:
                    tmp = C_flat - S_flat
                    S_flat += C_flat
                    C_flat[:] = tmp
                    del tmp
                    F_av += basis.calculate_force_contribution_x_sparse(
                        vt_cpu, C_list, S_list, row_map, col_map,
                        batch_offset=batch_offset,
                        batch_stride=batch_stride)
                    del C_flat, S_flat, C_list, S_list
            elif use_gpu_col:
                vt_dev = potential.vt_sR[s].data
                if not has_complex:
                    del S_xMM
                    F_av += basis.calculate_force_contribution_x(
                        vt_dev, C_xMM, C_xMM)
                    del C_xMM
                else:
                    rho_pos = C_xMM - S_xMM
                    S_xMM += C_xMM
                    del C_xMM
                    F_av += basis.calculate_force_contribution_x(
                        vt_dev, rho_pos, S_xMM)
                    del rho_pos, S_xMM
            else:
                if use_kpt_split:
                    any_complex = kpt_comm.max_scalar(int(has_complex)) > 0
                    kpt_comm.sum(C_xMM)
                    if any_complex:
                        kpt_comm.sum(S_xMM)
                        has_complex = True
                    else:
                        has_complex = False
                if not has_complex:
                    del S_xMM
                    F_av += basis.calculate_force_contribution_x(
                        vt_cpu, C_xMM, C_xMM,
                        batch_offset=batch_offset,
                        batch_stride=batch_stride)
                    del C_xMM
                else:
                    tmp_diff = np.empty((min(chunk_x, n_x), Mloc, Mmax),
                                        dtype=float)
                    for x0 in range(0, n_x, chunk_x):
                        x1 = min(x0 + chunk_x, n_x)
                        t_sl = tmp_diff[:x1 - x0]
                        np.subtract(C_xMM[x0:x1], S_xMM[x0:x1], out=t_sl)
                        S_xMM[x0:x1] += C_xMM[x0:x1]  # now rho_neg = C + S
                        C_xMM[x0:x1] = t_sl            # now rho_pos = C - S
                    del tmp_diff
                    F_av += basis.calculate_force_contribution_x(
                        vt_cpu, C_xMM, S_xMM,
                        batch_offset=batch_offset,
                        batch_stride=batch_stride)
                    del C_xMM, S_xMM


def add_kinetic_term(rhoT_MM, dTdR_vMM, F_av, indices, mya, my_row_range):
    """Calculate Kinetic energy term in LCAO

    :::

                      dT
     _a        --- --   μν
     F += 2 Re >   >  ---- ρ
               --- --  _    νμ
               μ=a ν  dR
                        μν
            """

    rhoT_MM = as_np(rhoT_MM)
    for a, M1, M2 in indices:
        if a in mya and M2 > my_row_range[0] and M1 < my_row_range[1]:
            m1 = max(M1, my_row_range[0]) - my_row_range[0]
            m2 = min(M2, my_row_range[1]) - my_row_range[0]
            F_av[a, :] += 2 * _einsum_vmm_real(
                dTdR_vMM[:, m1:m2], rhoT_MM[m1:m2])


def add_pot_term(vt_R: UGArray,
                 basis,
                 q: int,
                 rhoT_MM,
                 F_av) -> None:
    """Calculate potential term"""
    # Potential contribution
    #
    #           -----      /  d Phi  (r)
    #  a         \        |        mu    ~
    # F += -2 Re  )       |   ---------- v (r)  Phi  (r) dr rho
    #            /        |     d R                nu          nu mu
    #           -----    /         a
    #        mu in a; nu
    #
    F_av += basis.calculate_force_contribution(vt_R.data,
                                               rhoT_MM,
                                               q)


def add_den_mat_term(erhoT_MM, dThetadR_vMM, F_av, indices, mya, my_row_range):
    """Calculate density matrix term in LCAO"""
    # Density matrix contribution due to basis overlap
    #
    #            ----- d Theta
    #  a          \           mu nu
    # F  += -2 Re  )   ------------  E
    #             /        d R        nu mu
    #            -----        mu nu
    #         mu in a; nu
    #
    erhoT_MM = as_np(erhoT_MM)
    for a, M1, M2 in indices:
        if a in mya and M2 > my_row_range[0] and M1 < my_row_range[1]:
            m1 = max(M1, my_row_range[0]) - my_row_range[0]
            m2 = min(M2, my_row_range[1]) - my_row_range[0]
            F_av[a, :] -= 2 * _einsum_vmm_real(
                dThetadR_vMM[:, m1:m2], erhoT_MM[m1:m2])


def add_den_mat_paw_term(b, dO_ii, P_Mi, dPdR_vMi, erhoT_MM,
                         indices, F_av, my_row_range, *, col_idx=None):
    """Calcualte PAW correction"""
    # TO DO: split this function into
    # _get_den_mat_paw_term (which calculate Frho_av) and
    # get_paw_correction (which calculate ZE_MM)
    # Density matrix contribution from PAW correction
    #
    #           -----                        -----
    #  a         \      a                     \     b
    # F +=  2 Re  )    Z      E        - 2 Re  )   Z      E
    #            /      mu nu  nu mu          /     mu nu  nu mu
    #           -----                        -----
    #           mu nu                    b; mu in a; nu
    #
    # with
    #                  b*
    #         -----  dP
    #   b      \       i mu    b   b
    #  Z     =  )   -------- dS   P
    #   mu nu  /     dR        ij  j nu
    #         -----    b mu
    #           ij
    #
    m1, m2 = my_row_range
    if m2 <= m1:
        return
    erhoT_MM = as_np(erhoT_MM)
    P_Mi = as_np(P_Mi)
    dtype = P_Mi.dtype
    if col_idx is not None:
        col_idx = as_np(col_idx)
        if len(col_idx) == 0:
            return
        ep = erhoT_MM[:, col_idx] @ P_Mi.conj()
    else:
        ep = erhoT_MM @ P_Mi.conj()
    EdOP_mi = ep @ dO_ii.astype(dtype, copy=False).T
    ZE_vM = np.einsum('vmi, mi -> vm', dPdR_vMi[:, m1:m2], EdOP_mi).real
    for a, M1, M2 in indices:
        if M2 > m1 and M1 < m2:
            am1 = max(M1, m1) - m1
            am2 = min(M2, m2) - m1
            dE_v = 2 * ZE_vM[:, am1:am2].sum(axis=1)
            F_av[a] -= dE_v  # the "b; mu in a; nu" term
            F_av[b] += dE_v  # the "mu nu" term


def add_atomic_density_term(b, dH_ii, P_Mi, dPdR_vMi, rhoT_MM,
                            indices, F_av, my_row_range, *, col_idx=None):
    # Atomic density contribution
    #            -----                         -----
    #  a          \     a                       \     b
    # F  += -2 Re  )   A      rho       + 2 Re   )   A      rho
    #             /     mu nu    nu mu          /     mu nu    nu mu
    #            -----                         -----
    #            mu nu                     b; mu in a; nu
    #
    #                  b*
    #         ----- d P
    #  b       \       i mu   b   b
    # A     =   )   ------- dH   P
    #  mu nu   /    d R       ij  j nu
    #         -----    b mu
    #           ij
    #
    m1, m2 = my_row_range
    if m2 <= m1:
        return
    rhoT_MM = as_np(rhoT_MM)
    P_Mi = as_np(P_Mi)
    dH_ii = as_np(dH_ii)
    dtype = P_Mi.dtype
    if col_idx is not None:
        col_idx = as_np(col_idx)
        if len(col_idx) == 0:
            return
        rp = rhoT_MM[:, col_idx] @ P_Mi.conj()
    else:
        rp = rhoT_MM @ P_Mi.conj()
    RHP_mi = rp @ dH_ii.astype(dtype, copy=False).T
    AR_vM = np.einsum('vmi, mi -> vm', dPdR_vMi[:, m1:m2], RHP_mi).real
    for a, M1, M2 in indices:
        if M2 > m1 and M1 < m2:
            am1 = max(M1, m1) - m1
            am2 = min(M2, m2) - m1
            dE_v = 2 * AR_vM[:, am1:am2].sum(axis=1)
            F_av[a] += dE_v  # the "b; mu in a; nu" term
            F_av[b] -= dE_v  # the "mu nu" term
