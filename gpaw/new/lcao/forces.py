from __future__ import annotations

import numpy as np

from gpaw.core.uniform_grid import UGArray
from gpaw.gpu import as_np
from gpaw.new import zips
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.new.potential import Potential
from gpaw.typing import Array2D, Array3D
from gpaw.utilities.tools import tri2full

Derivatives = tuple[Array3D,
                    Array3D,
                    dict[int, Array3D]]

_MAX_TCI_CACHE_BYTES = 256 * 1024 * 1024


def _antihermitian(src, dst):
    np.conj(-src, dst)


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

    def get_pair_OT(
        self, a1: int, a2: int, q: int
    ) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        tci = self.manytci.tci
        if tci.a1a2.get(a1, a2) is None:
            return None, None
        nq = self.manytci.nq
        key = (a1, a2) if a2 <= a1 else (a2, a1)
        if nq > 1 and key in self._pair_ot_cache:
            cached = self._pair_ot_cache[key]
            if cached is None:
                return None, None
            dO_qvmm, dT_qvmm = cached
        else:
            o_qvmm, t_qvmm = tci.dOdR_dTdR(key[0], key[1])
            if o_qvmm is None:
                if nq > 1:
                    self._pair_ot_cache[key] = None
                return None, None
            if key[0] == key[1]:
                o_qvmm = o_qvmm.copy()
                t_qvmm = t_qvmm.copy()
                for arr in (o_qvmm, t_qvmm):
                    for tmp_mm in arr.reshape(
                            -1, arr.shape[-2], arr.shape[-1]):
                        tri2full(tmp_mm, UL='L', map=_antihermitian)
            dO_qvmm, dT_qvmm = o_qvmm, t_qvmm
            if nq > 1:
                nbytes = dO_qvmm.nbytes + dT_qvmm.nbytes
                if self._pair_cache_bytes + nbytes <= _MAX_TCI_CACHE_BYTES:
                    self._pair_ot_cache[key] = (dO_qvmm, dT_qvmm)
                    self._pair_cache_bytes += nbytes
        if a2 <= a1:
            return dO_qvmm[q], dT_qvmm[q]
        return (-dO_qvmm[q].swapaxes(-2, -1).conj(),
                -dT_qvmm[q].swapaxes(-2, -1).conj())

    def get_pair_P(self, b: int, a: int, q: int) -> np.ndarray | None:
        tci = self.manytci.tci
        if tci.a1a2.get(b, a) is None:
            return None
        nq = self.manytci.nq
        key = (b, a)
        if nq > 1 and key in self._pair_p_cache:
            dP_qvmi = self._pair_p_cache[key]
            return None if dP_qvmi is None else dP_qvmi[q]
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
    rhoT_MM = as_np(wfs.calculate_density_matrix(transposed=True))
    erhoT_MM = as_np(wfs.calculate_density_matrix(transposed=True, eigs=True))

    tci_deriv = wfs.tci_derivatives
    q = wfs.q
    mya = set(wfs.atomdist.indices)

    nao = tci_deriv.nao
    nq = tci_deriv.manytci.nq
    nI = wfs.P_aMi.data.shape[1]
    itemsize = 16 if np.issubdtype(wfs.dtype, np.complexfloating) else 8
    est_bytes = nq * (6 * nao * nao + 3 * nao * nI) * itemsize

    if est_bytes <= _MAX_TCI_CACHE_BYTES:
        dThetadR_vMM, dTdR_vMM, dPdR_avMi = tci_deriv.calculate_derivatives(q)
        add_kinetic_term(rhoT_MM, dTdR_vMM[:, m1:m2], F_av, indices, mya,
                         my_row_range)
        add_pot_term(potential.vt_sR[wfs.spin], wfs.basis, q, rhoT_MM, F_av)
        add_den_mat_term(erhoT_MM, dThetadR_vMM[:, m1:m2], F_av, indices, mya,
                         my_row_range)
        for a, dPdR_vMi in dPdR_avMi.items():
            dO_ii = setups[a].dO_ii
            dH_ii = potential.dH_asii[a][wfs.spin]
            P_Mi = wfs.P_aMi[a]
            add_den_mat_paw_term(a, dO_ii, P_Mi, dPdR_vMi, erhoT_MM, indices,
                                 F_av, my_row_range)
            add_atomic_density_term(a, dH_ii, P_Mi, dPdR_vMi, rhoT_MM, indices,
                                    F_av, my_row_range)
        return

    # Stream pairwise without global (nq, 3, nao, nao)
    for a1, M1, M2 in indices:
        if a1 not in mya or M2 <= m1 or M1 >= m2:
            continue
        rm1 = max(M1, m1) - m1
        rm2 = min(M2, m2) - m1
        sm1 = max(M1, m1) - M1
        sm2 = min(M2, m2) - M1
        for a2, N1, N2 in indices:
            dO_vmm, dT_vmm = tci_deriv.get_pair_OT(a1, a2, q)
            if dO_vmm is None:
                continue
            dT_vmm = dT_vmm[:, sm1:sm2]
            dO_vmm = dO_vmm[:, sm1:sm2]
            F_av[a1] += 2.0 * np.einsum(
                'vmM, mM -> v', dT_vmm, rhoT_MM[rm1:rm2, N1:N2]).real
            F_av[a1] -= 2.0 * np.einsum(
                'vmM, mM -> v', dO_vmm, erhoT_MM[rm1:rm2, N1:N2]).real

    add_pot_term(potential.vt_sR[wfs.spin], wfs.basis, q, rhoT_MM, F_av)

    if m2 > m1 and nI > 0:
        P_aMi_conj = as_np(wfs.P_aMi.data).conj()
        erhoP_mI = erhoT_MM @ P_aMi_conj
        rhoP_mI = rhoT_MM @ P_aMi_conj
        dtype = P_aMi_conj.dtype
        for b, I1, I2 in wfs.P_aMi.layout.myindices:
            dO_ii = setups[b].dO_ii.astype(dtype, copy=False)
            dH_ii = as_np(potential.dH_asii[b][wfs.spin]).astype(
                dtype, copy=False)
            net_mi = erhoP_mI[:, I1:I2] @ dO_ii.T - rhoP_mI[:, I1:I2] @ dH_ii.T
            for a, M1, M2 in indices:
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
                    dPdR_vmi[:, sm1:sm2], net_mi[am1:am2]).real.sum(axis=1)
                F_av[a] -= dE_v
                F_av[b] += dE_v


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
            F_av[a, :] += 2 * np.einsum('vmM, mM -> v',
                                        dTdR_vMM[:, m1:m2],
                                        rhoT_MM[m1:m2]).real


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
            F_av[a, :] -= 2 * np.einsum('vmM, mM -> v',
                                        dThetadR_vMM[:, m1:m2],
                                        erhoT_MM[m1:m2]).real


def add_den_mat_paw_term(b, dO_ii, P_Mi, dPdR_vMi, erhoT_MM,
                         indices, F_av, my_row_range):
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
    EdOP_mi = (erhoT_MM @ P_Mi.conj()) @ dO_ii.astype(dtype, copy=False).T
    ZE_vM = np.einsum('vmi, mi -> vm', dPdR_vMi[:, m1:m2], EdOP_mi).real
    for a, M1, M2 in indices:
        if M2 > m1 and M1 < m2:
            am1 = max(M1, m1) - m1
            am2 = min(M2, m2) - m1
            dE_v = 2 * ZE_vM[:, am1:am2].sum(axis=1)
            F_av[a] -= dE_v  # the "b; mu in a; nu" term
            F_av[b] += dE_v  # the "mu nu" term


def add_atomic_density_term(b, dH_ii, P_Mi, dPdR_vMi, rhoT_MM,
                            indices, F_av, my_row_range):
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
    RHP_mi = (rhoT_MM @ P_Mi.conj()) @ dH_ii.astype(dtype, copy=False).T
    AR_vM = np.einsum('vmi, mi -> vm', dPdR_vMi[:, m1:m2], RHP_mi).real
    for a, M1, M2 in indices:
        if M2 > m1 and M1 < m2:
            am1 = max(M1, m1) - m1
            am2 = min(M2, m2) - m1
            dE_v = 2 * AR_vM[:, am1:am2].sum(axis=1)
            F_av[a] += dE_v  # the "b; mu in a; nu" term
            F_av[b] -= dE_v  # the "mu nu" term
