import numpy as np
import scipy.sparse as sparse
from ase.neighborlist import PrimitiveNeighborList

# from gpaw import debug
from gpaw.lcao.overlap import (AtomicDisplacement, BlochPhases,
                               DerivativeAtomicDisplacement,
                               FourierTransformer, LazySphericalHarmonics,
                               ManySiteOverlapCalculator,
                               NullPhases, TwoSiteOverlapCalculator)
# from ase.utils.timing import timer
from gpaw.utilities.tools import tri2full


def get_cutoffs(f_Ij):
    rcutmax_I = []
    for f_j in f_Ij:
        rcutmax = 0.001  # 'paranoid zero'
        for f in f_j:
            rcutmax = max(rcutmax, f.get_cutoff())
        rcutmax_I.append(rcutmax)
    return rcutmax_I


def get_lvalues(f_Ij):
    return [[f.get_angular_momentum_number() for f in f_j] for f_j in f_Ij]


class AtomPairRegistry:
    def __init__(self, cutoff_a, pbc_c, cell_cv, spos_ac):
        nl = PrimitiveNeighborList(cutoff_a, skin=0, sorted=True,
                                   self_interaction=True,
                                   use_scaled_positions=True)

        nl.update(pbc=pbc_c, cell=cell_cv, coordinates=spos_ac)
        r_and_offset_aao = {}

        def add(a1, a2, R_c, offset):
            r_and_offset_aao.setdefault((a1, a2), []).append((R_c, offset))

        for a1, spos1_c in enumerate(spos_ac):
            a2_a, offsets = nl.get_neighbors(a1)
            for a2, offset in zip(a2_a, offsets):
                spos2_c = spos_ac[a2] + offset

                R_c = np.dot(spos2_c - spos1_c, cell_cv)
                add(a1, a2, R_c, offset)
                if a1 != a2 or offset.any():
                    add(a2, a1, -R_c, -offset)
        self.r_and_offset_aao = r_and_offset_aao
        neighbors_a: dict[int, list[int]] = {}
        for a1, a2 in r_and_offset_aao:
            neighbors_a.setdefault(a1, []).append(a2)
        for a2_list in neighbors_a.values():
            a2_list.sort()
        self.neighbors_a = neighbors_a

    def get(self, a1, a2):
        R_c_and_offset_a = self.r_and_offset_aao.get((a1, a2))
        return R_c_and_offset_a

    def get_neighbors(self, a1):
        return self.neighbors_a.get(a1, ())

    def get_atompairs(self):
        return list(sorted(self.r_and_offset_aao))


class TCIExpansions:
    def __init__(self, phit_Ij, pt_Ij, I_a):
        assert len(pt_Ij) == len(phit_Ij)

        # Cutoffs by species:
        pt_rcmax_I = get_cutoffs(pt_Ij)
        phit_rcmax_I = get_cutoffs(phit_Ij)
        rcmax_I = [max(rc1, rc2) for rc1, rc2
                   in zip(pt_rcmax_I, phit_rcmax_I)]

        transformer = FourierTransformer(rcut=max(rcmax_I + [1e-3]), N=2**10)
        tsoc = TwoSiteOverlapCalculator(transformer)
        msoc = ManySiteOverlapCalculator(tsoc, I_a, I_a)
        phit_Ijq = msoc.transform(phit_Ij)
        pt_Ijq = msoc.transform(pt_Ij)
        pt_l_Ij = get_lvalues(pt_Ij)
        phit_l_Ij = get_lvalues(phit_Ij)
        self.O_expansions = msoc.calculate_expansions(phit_l_Ij, phit_Ijq,
                                                      phit_l_Ij, phit_Ijq)
        self.T_expansions = msoc.calculate_kinetic_expansions(phit_l_Ij,
                                                              phit_Ijq)
        self.P_expansions = msoc.calculate_expansions(pt_l_Ij, pt_Ijq,
                                                      phit_l_Ij, phit_Ijq)
        self.I_a = I_a  # Actually I_a belongs outside, like spos_ac.
        self.rcmax_I = rcmax_I
        self.phit_rcmax_I = phit_rcmax_I
        self.pt_rcmax_I = pt_rcmax_I

    @classmethod
    def new_from_setups(cls, setups):
        I_setup = {}
        setups_I = list(setups.setups.values())
        for I, setup in enumerate(setups_I):
            I_setup[setup] = I
        I_a = [I_setup[setup] for setup in setups]

        return TCIExpansions([s.basis_functions_J for s in setups_I],
                             [s.pt_j for s in setups_I],
                             I_a)

    def get_tci_calculator(self, cell_cv, spos_ac, pbc_c, ibzk_qc, dtype):
        return TCICalculator(self, cell_cv, spos_ac, pbc_c, ibzk_qc, dtype)

    def get_manytci_calculator(self, setups, gd, spos_ac, ibzk_qc, dtype,
                               timer):
        return ManyTCICalculator(self, setups, gd, spos_ac, ibzk_qc, dtype,
                                 timer)


class TCICalculator:
    """High-level two-center integral calculator.

    This object is not aware of parallelization.  It works with any
    pair of atoms a1, a2.

    Create the object and calculate any interatomic overlap matrix as below.

      tci = TCI(...)

    Projector/basis overlap <pt_i^a1|phi_mu> between atoms a1, a2:

      P_qim = tci.P(a1, a2)

    Derivatives of the above with respect to movement of a2:

      dPdR_qvim = tci.dPdR(a1, a2)

    Basis/basis overlap and kinetic matrix elements between atoms a1, a2:

      O_qmm, T_qmm = tci.O_T(a1, a2)

    Derivative of the above wrt. position of a2:

      dOdR_qvmm, dTdR_qvmm = tci.dOdR_dTdR(a1, a2)

    """
    def __init__(self, tciexpansions, cell_cv, spos_ac, pbc_c, ibzk_qc,
                 dtype):

        self.tciexpansions = tciexpansions
        self.dtype = dtype

        # XXX It is somewhat nasty that rcmax depends on how long our
        # longest orbital happens to be
        # Cutoffs by atom:
        I_a = tciexpansions.I_a
        cutoff_a = [tciexpansions.rcmax_I[I] for I in I_a]
        self.pt_rcmax_a = np.array([tciexpansions.pt_rcmax_I[I] for I in I_a])
        self.phit_rcmax_a = np.array([tciexpansions.phit_rcmax_I[I]
                                      for I in I_a])

        self.a1a2 = AtomPairRegistry(cutoff_a, pbc_c, cell_cv, spos_ac)

        self.ibzk_qc = ibzk_qc
        if ibzk_qc.any():
            self.get_phases = BlochPhases
        else:
            self.get_phases = NullPhases
        self._bloch_phase_cache: dict[tuple[int, int, int], BlochPhases] = {}
        self._null_phases = NullPhases(ibzk_qc, np.zeros(3, dtype=int))

        self.O_T = self._tci_shortcut(False, False)
        self.P = self._tci_shortcut(True, False)
        self.dOdR_dTdR = self._tci_shortcut(False, True)
        self.dPdR = self._tci_shortcut(True, True)

    def _tci_shortcut(self, P, derivative):
        def calculate(a1, a2, q=None):
            return self._calculate(a1, a2, P, derivative, q=q)
        return calculate

    def _calculate(self, a1, a2, P=False, derivative=False, q=None):
        """Calculate overlap of functions between atoms a1 and a2."""

        # We want to see quickly if there is no overlap because distance
        # outside bounding spheres.

        R_c_and_offset_a = self.a1a2.get(a1, a2)
        if R_c_and_offset_a is None:
            return None if P else (None, None)

        rcut1 = self.pt_rcmax_a[a1] if P else self.phit_rcmax_a[a1]
        rcut2 = self.phit_rcmax_a[a2]
        maxdist = rcut1 + rcut2

        # Filter out displacements larger than maxdist, keeping computed norms:
        filtered = []
        maxdist_sq = maxdist * maxdist
        for R_c, offset in R_c_and_offset_a:
            r2 = float(R_c[0] * R_c[0] + R_c[1] * R_c[1] + R_c[2] * R_c[2])
            if r2 < maxdist_sq:
                filtered.append((R_c, offset, r2 ** 0.5))
        if not filtered:  # There was no overlap after all
            return None if P else (None, None)

        dtype = self.dtype
        get_phases = self.get_phases

        displacement = (DerivativeAtomicDisplacement
                        if derivative
                        else AtomicDisplacement)
        ibzk_qc = self.ibzk_qc if q is None else self.ibzk_qc[q:q + 1]
        nq = len(ibzk_qc)

        shape = (nq, 3) if derivative else (nq,)

        if P:
            P_expansion = self.tciexpansions.P_expansions.get(a1, a2)
            obj = P_qim = P_expansion.zeros(shape, dtype=dtype)
        else:
            O_expansion = self.tciexpansions.O_expansions.get(a1, a2)
            T_expansion = self.tciexpansions.T_expansions.get(a1, a2)
            O_qmm = O_expansion.zeros(shape, dtype=dtype)
            T_qmm = T_expansion.zeros(shape, dtype=dtype)
            obj = O_qmm, T_qmm

        use_native = (
            np.dtype(dtype) in (np.float64, np.complex128) and
            (P_expansion._can_native_sh if P else
             (O_expansion._can_native_sh and T_expansion._can_native_sh)))

        if use_native:
            for R_c, offset, norm in filtered:
                if get_phases is NullPhases:
                    phases_q = None
                elif q is None:
                    key = (int(offset[0]), int(offset[1]), int(offset[2]))
                    phases = self._bloch_phase_cache.get(key)
                    if phases is None:
                        phases = get_phases(ibzk_qc, offset)
                        self._bloch_phase_cache[key] = phases
                    phases_q = phases.phase_q
                else:
                    phases_q = np.ascontiguousarray(
                        np.exp(-2j * np.pi * np.dot(ibzk_qc, offset)),
                        dtype=np.complex128)

                if P:
                    P_expansion.accumulate_native(
                        norm, R_c, phases_q, P_qim, derivative=derivative)
                else:
                    O_expansion.accumulate_native(
                        norm, R_c, phases_q, O_qmm, derivative=derivative)
                    T_expansion.accumulate_native(
                        norm, R_c, phases_q, T_qmm, derivative=derivative)
            return obj

        for R_c, offset, norm in filtered:
            if get_phases is NullPhases:
                phases = self._null_phases
            elif q is None:
                key = (int(offset[0]), int(offset[1]), int(offset[2]))
                phases = self._bloch_phase_cache.get(key)
                if phases is None:
                    phases = get_phases(ibzk_qc, offset)
                    self._bloch_phase_cache[key] = phases
            else:
                phases = get_phases(ibzk_qc, offset)

            disp = displacement(None, a1, a2, R_c, offset, phases, r=norm)

            if P:
                disp.evaluate_overlap(P_expansion, P_qim)
            else:
                disp.evaluate_overlap(O_expansion, O_qmm)
                disp.evaluate_overlap(T_expansion, T_qmm)

        return obj


class DisplacedOverlapKinetic:
    """Block-sparse displaced real-space O/T storage for lazy per-q assembly.

    Stores non-zero real-space overlap and kinetic blocks grouped by unique
    unit-cell displacement ``offsets_xc``, independent of the number of
    k-points ``nq``. Materializes a single k-point ``(mynao, nao)`` lower
    triangle on demand via :meth:`materialize`.
    """

    def __init__(self,
                 mynao: int,
                 nao: int,
                 offsets_xc: np.ndarray,
                 O_blocks_x: list[list[tuple[int, int, int, int, np.ndarray]]],
                 T_blocks_x: list[list[tuple[int, int, int, int, np.ndarray]]]
                 ) -> None:
        self.mynao = mynao
        self.nao = nao
        self.offsets_xc = offsets_xc
        self.O_blocks_x = O_blocks_x
        self.T_blocks_x = T_blocks_x

    def materialize(self,
                    kind: str,
                    kpt_c: np.ndarray,
                    dtype) -> np.ndarray:
        out = np.zeros((self.mynao, self.nao), dtype=dtype)
        if self.mynao == 0 or self.nao == 0 or len(self.offsets_xc) == 0:
            return out
        blocks_x = self.O_blocks_x if kind == 'O' else self.T_blocks_x
        if np.issubdtype(dtype, np.complexfloating):
            # BlochPhases uses exp(-2j * pi * k . R) and builder.py negates
            # imag, giving net phase exp(+2j * pi * k . R).
            phase_x = np.exp(2j * np.pi * (self.offsets_xc @ kpt_c))
            for x, blocks in enumerate(blocks_x):
                ph = complex(phase_x[x])
                if ph.imag == 0.0:
                    pr = ph.real
                    if pr == 1.0:
                        for m1, m2, n1, n2, blk in blocks:
                            out.real[m1:m2, n1:n2] += blk
                    else:
                        for m1, m2, n1, n2, blk in blocks:
                            out.real[m1:m2, n1:n2] += pr * blk
                else:
                    for m1, m2, n1, n2, blk in blocks:
                        out[m1:m2, n1:n2] += ph * blk
        else:
            for blocks in blocks_x:
                for m1, m2, n1, n2, blk in blocks:
                    out[m1:m2, n1:n2] += blk
        return out


class ManyTCICalculator:
    def __init__(self, tciexpansions, setups, gd, spos_ac, ibzk_qc, dtype,
                 timer):
        self.tci = tciexpansions.get_tci_calculator(gd.cell_cv, spos_ac,
                                                    gd.pbc_c,
                                                    ibzk_qc, dtype)

        self.setups = setups
        self.dtype = dtype
        self.Pindices = setups.projector_indices()
        self.Mindices = setups.basis_indices()
        self.natoms = len(setups)
        self.nq = len(ibzk_qc)
        self.nao = self.Mindices.max
        self.timer = timer

    # @timer('tci-projectors')
    def P_aqMi(self, my_atom_indices, derivative=False):
        P_axMi = {}
        if derivative:
            P = self.tci.dPdR

            def zeros(nI):
                return np.zeros((self.nq, 3, self.nao, nI), self.dtype)
        else:
            P = self.tci.P

            def zeros(nI):
                return np.zeros((self.nq, self.nao, nI), self.dtype)

        Mindices = self.Mindices
        a1a2 = self.tci.a1a2

        for a1 in my_atom_indices:
            P_xMi = zeros(self.setups[a1].ni)

            for a2 in a1a2.get_neighbors(a1):
                P_xim = P(a1, a2)
                if P_xim is not None:
                    N1, N2 = Mindices[a2]
                    P_xMi[..., N1:N2, :] = P_xim.swapaxes(-2, -1).conj()
            P_axMi[a1] = P_xMi

        if derivative:
            for a in P_axMi:
                P_axMi[a] *= -1.0
        return P_axMi

    # @timer('tci-sparseprojectors')
    def P_qIM(self, my_atom_indices):
        nq = self.nq
        P = self.tci.P
        P_qIM = [sparse.dok_matrix((self.Pindices.max, self.Mindices.max),
                                   dtype=self.dtype)
                 for _ in range(nq)]

        a1a2 = self.tci.a1a2
        for a1 in my_atom_indices:
            I1, I2 = self.Pindices[a1]

            # We can stride a2 over e.g. bd.comm and then do bd.comm.sum().
            # How should we do comm.sum() on a sparse matrix though?
            for a2 in a1a2.get_neighbors(a1):
                M1, M2 = self.Mindices[a2]
                P_qim = P(a1, a2)
                if P_qim is not None:
                    for q in range(nq):
                        P_qIM[q][I1:I2, M1:M2] = P_qim[q]
        P_qIM = [P_IM.tocsr() for P_IM in P_qIM]
        return P_qIM

    # @timer('tci-bfs')
    def O_qMM_T_qMM(self, gdcomm, Mstart, Mstop, ignore_upper=False,
                    derivative=False):
        mynao = Mstop - Mstart
        Mindices = self.Mindices

        if derivative:
            O_T = self.tci.dOdR_dTdR
            shape = (self.nq, 3, mynao, self.nao)
        else:
            O_T = self.tci.O_T
            shape = (self.nq, mynao, self.nao)

        O_xMM = np.zeros(shape, self.dtype)
        T_xMM = np.zeros(shape, self.dtype)

        a1a2 = self.tci.a1a2
        pair_idx = 0
        for a1 in range(self.natoms):
            M1, M2 = Mindices[a1]
            if M2 <= Mstart or M1 >= Mstop:
                continue

            myM1 = max(M1 - Mstart, 0)
            myM2 = min(M2 - Mstart, mynao)
            nM = myM2 - myM1

            assert nM > 0, nM

            for a2 in a1a2.get_neighbors(a1):
                if a2 > a1:
                    break
                if pair_idx % gdcomm.size != gdcomm.rank:
                    pair_idx += 1
                    continue
                pair_idx += 1

                O_xmm, T_xmm = O_T(a1, a2)
                if O_xmm is None:
                    continue

                N1, N2 = Mindices[a2]
                m1 = max(Mstart - M1, 0)
                m2 = m1 + nM  # (Slice may go beyond end of matrix but OK)
                O_xmm = O_xmm[..., m1:m2, :]
                T_xmm = T_xmm[..., m1:m2, :]
                O_xMM[..., myM1:myM2, N1:N2] = O_xmm
                T_xMM[..., myM1:myM2, N1:N2] = T_xmm

        if not ignore_upper and O_xMM.size:  # reshape() fails on size-0 arrays
            assert mynao == self.nao
            assert O_xMM.shape[-2:] == (self.nao, self.nao)
            if derivative:
                def lumap(arr, out):
                    np.conj(arr, out)
                    out *= -1.0
            else:
                lumap = np.conj

            for arr_xMM in [O_xMM, T_xMM]:
                for tmp_MM in arr_xMM.reshape(-1, self.nao, self.nao):
                    tri2full(tmp_MM, UL='L', map=lumap)

        return O_xMM, T_xMM

    def displaced_O_T(self,
                      gdcomm,
                      Mstart: int,
                      Mstop: int,
                      complex_phases: bool = True
                      ) -> DisplacedOverlapKinetic:
        """Evaluate real-space O and T blocks once, grouped by cell offset."""
        mynao = Mstop - Mstart
        Mindices = self.Mindices
        a1a2 = self.tci.a1a2
        phit_rcmax_a = self.tci.phit_rcmax_a
        O_exps = self.tci.tciexpansions.O_expansions
        T_exps = self.tci.tciexpansions.T_expansions

        o_by_off: dict[tuple[int, int, int],
                       list[tuple[int, int, int, int, np.ndarray]]] = {}
        t_by_off: dict[tuple[int, int, int],
                       list[tuple[int, int, int, int, np.ndarray]]] = {}

        pair_idx = 0
        for a1 in range(self.natoms):
            M1, M2 = Mindices[a1]
            if M2 <= Mstart or M1 >= Mstop:
                continue

            myM1 = max(M1 - Mstart, 0)
            myM2 = min(M2 - Mstart, mynao)
            nM = myM2 - myM1
            m1 = max(Mstart - M1, 0)
            m2 = m1 + nM
            rc1 = phit_rcmax_a[a1]

            for a2 in a1a2.get_neighbors(a1):
                if a2 > a1:
                    break
                if pair_idx % gdcomm.size != gdcomm.rank:
                    pair_idx += 1
                    continue
                pair_idx += 1

                R_and_off = a1a2.get(a1, a2)
                if R_and_off is None:
                    continue
                maxdist = rc1 + phit_rcmax_a[a2]
                active_disps = [(R_c, off) for R_c, off in R_and_off
                                if np.linalg.norm(R_c) < maxdist]
                if not active_disps:
                    continue

                O_exp = O_exps.get(a1, a2)
                T_exp = T_exps.get(a1, a2)
                N1, N2 = Mindices[a2]

                pair_o: dict[tuple[int, int, int], np.ndarray] = {}
                pair_t: dict[tuple[int, int, int], np.ndarray] = {}
                use_native_ot = (
                    O_exp._can_native_sh and T_exp._can_native_sh)
                for R_c, offset in active_disps:
                    r = float(np.linalg.norm(R_c))
                    if use_native_ot:
                        O_mm = O_exp.evaluate_native(r, R_c)
                        T_mm = T_exp.evaluate_native(r, R_c)
                    else:
                        rlY_lm = LazySphericalHarmonics(R_c)
                        O_mm = O_exp.evaluate(r, rlY_lm)
                        T_mm = T_exp.evaluate(r, rlY_lm)
                    if m1 > 0 or m2 < O_mm.shape[0]:
                        O_mm = np.ascontiguousarray(O_mm[m1:m2, :])
                        T_mm = np.ascontiguousarray(T_mm[m1:m2, :])
                    key = ((int(offset[0]), int(offset[1]), int(offset[2]))
                           if complex_phases else (0, 0, 0))
                    if key in pair_o:
                        pair_o[key] += O_mm
                        pair_t[key] += T_mm
                    else:
                        pair_o[key] = O_mm
                        pair_t[key] = T_mm

                for key in pair_o:
                    o_by_off.setdefault(key, []).append(
                        (myM1, myM2, int(N1), int(N2), pair_o[key]))
                    t_by_off.setdefault(key, []).append(
                        (myM1, myM2, int(N1), int(N2), pair_t[key]))

        if not o_by_off:
            return DisplacedOverlapKinetic(
                mynao, self.nao, np.zeros((0, 3), dtype=np.int64), [], [])

        sorted_keys = sorted(o_by_off)
        offsets_xc = np.array(sorted_keys, dtype=np.int64)
        O_blocks_x = [o_by_off[k] for k in sorted_keys]
        T_blocks_x = [t_by_off[k] for k in sorted_keys]
        return DisplacedOverlapKinetic(
            mynao, self.nao, offsets_xc, O_blocks_x, T_blocks_x)
