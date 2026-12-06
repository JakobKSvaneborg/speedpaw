"""Tetrahedron method for Brillouin-zone integrations.

See::

    Improved tetrahedron method for Brillouin-zone integrations.

    Peter E. Blöchl, O. Jepsen, and O. K. Andersen
    Phys. Rev. B 49, 16223 – Published 15 June 1994

    DOI:https://doi.org/10.1103/PhysRevB.49.16223
"""

from math import nan
from typing import cast

import numpy as np
from scipy.spatial import Delaunay

from gpaw.mpi import broadcast_float
from gpaw.occupations import (OccupationNumberCalculator, ParallelLayout,
                              ZeroWidth, collect_eigelvalues,
                              distribute_occupation_numbers, findroot)
from gpaw.typing import Array1D, Array2D, Array3D, ArrayLike1D, ArrayLike2D


def bja1(e1: Array1D, e2: Array1D, e3: Array1D, e4: Array1D
         ) -> tuple[float, Array1D]:
    """Eq. (A2) and (C2) from Blöchl, Jepsen and Andersen."""
    x = 1.0 / ((e2 - e1) * (e3 - e1) * (e4 - e1))
    return (-(e1**3).dot(x),
            3 * e1**2 * x)


def bja2(e1: Array1D, e2: Array1D, e3: Array1D, e4: Array1D
         ) -> tuple[float, Array1D]:
    """Eq. (A3) and (C3) from Blöchl, Jepsen and Andersen."""
    x = 1.0 / ((e3 - e1) * (e4 - e1))
    y = (e3 - e1 + e4 - e2) / ((e3 - e2) * (e4 - e2))
    return (x.dot((e2 - e1)**2
                  - 3 * (e2 - e1) * e2
                  + 3 * e2**2
                  + y * e2**3),
            x * (3 * (e2 - e1)
                 - 6 * e2
                 - 3 * y * e2**2))


def bja3(e1: Array1D, e2: Array1D, e3: Array1D, e4: Array1D
         ) -> tuple[float, Array1D]:
    """Eq. (A4) and (C4) from Blöchl, Jepsen and Andersen."""
    x = 1.0 / ((e4 - e1) * (e4 - e2) * (e4 - e3))
    return (len(e1) - x.dot(e4**3),
            3 * x * e4**2)


def bja1b(e1: Array1D, e2: Array1D, e3: Array1D, e4: Array1D) -> Array2D:
    """Eq. (B2)-(B5) from Blöchl, Jepsen and Andersen."""
    C = -0.25 * e1**3 / ((e2 - e1) * (e3 - e1) * (e4 - e1))
    w2 = -C * e1 / (e2 - e1)
    w3 = -C * e1 / (e3 - e1)
    w4 = -C * e1 / (e4 - e1)
    w1 = 4 * C - w2 - w3 - w4
    return np.array([w1, w2, w3, w4])


def bja2b(e1: Array1D, e2: Array1D, e3: Array1D, e4: Array1D) -> Array2D:
    """Eq. (B7)-(B10) from Blöchl, Jepsen and Andersen."""
    C1 = 0.25 * e1**2 / ((e4 - e1) * (e3 - e1))
    C2 = 0.25 * e1 * e2 * e3 / ((e4 - e1) * (e3 - e2) * (e3 - e1))
    C3 = 0.25 * e2**2 * e4 / ((e4 - e2) * (e3 - e2) * (e4 - e1))
    w1 = C1 + (C1 + C2) * e3 / (e3 - e1) + (C1 + C2 + C3) * e4 / (e4 - e1)
    w2 = C1 + C2 + C3 + (C2 + C3) * e3 / (e3 - e2) + C3 * e4 / (e4 - e2)
    w3 = (C1 + C2) * e1 / (e1 - e3) - (C2 + C3) * e2 / (e3 - e2)
    w4 = (C1 + C2 + C3) * e1 / (e1 - e4) + C3 * e2 / (e2 - e4)
    return np.array([w1, w2, w3, w4])


def bja3b(e1: Array1D, e2: Array1D, e3: Array1D, e4: Array1D) -> Array2D:
    """Eq. (B14)-(B17) from Blöchl, Jepsen and Andersen."""
    C = 0.25 * e4**3 / ((e4 - e1) * (e4 - e2) * (e4 - e3))
    w1 = 0.25 - C * e4 / (e4 - e1)
    w2 = 0.25 - C * e4 / (e4 - e2)
    w3 = 0.25 - C * e4 / (e4 - e3)
    w4 = 1.0 - 4 * C - w1 - w2 - w3
    return np.array([w1, w2, w3, w4])


def triangulate_submesh(rcell_cv: Array2D) -> Array3D:
    """Find the 6 tetrahedra."""
    ABC_sc = np.array([[A, B, C]
                       for A in [0, 1] for B in [0, 1] for C in [0, 1]])
    dt = Delaunay(ABC_sc.dot(rcell_cv))
    s_tq = dt.simplices
    ABC_tqc = ABC_sc[s_tq]

    # Remove zero-volume slivers:
    ABC_tqc = ABC_tqc[np.linalg.det(ABC_tqc[:, 1:] - ABC_tqc[:, :1]) != 0]

    assert ABC_tqc.shape == (6, 4, 3)
    return ABC_tqc


def triangulate_everything(size_c: Array1D,
                           ABC_tqc: Array3D,
                           i_k: Array1D) -> Array3D:
    """Triangulate the whole BZ.

    Returns i_ktq ndarray mapping:

    * k: BZ k-point index (0, 1, ...,  nbzk - 1)
    * t: tetrahedron index (0, 1, ..., 5)
    * q: tetrahedron corner index (0, 1, 2, 3)

    to i: IBZ k-point index (0, 1, ...,  nibzk - 1).
    """
    nbzk = cast(int, size_c.prod())
    ABC_ck = np.unravel_index(np.arange(nbzk), size_c)
    ABC_tqck = ABC_tqc[..., np.newaxis] + ABC_ck
    ABC_cktq = np.transpose(ABC_tqck, (2, 3, 0, 1))
    k_ktq = np.ravel_multi_index(
        ABC_cktq.reshape((3, nbzk * 6 * 4)),
        size_c,
        mode='wrap').reshape((nbzk, 6, 4))  # type: ignore
    i_ktq = i_k[k_ktq]
    return i_ktq


class TetrahedronMethod(OccupationNumberCalculator):
    name = 'tetrahedron-method'
    extrapolate_factor = 0.0

    def __init__(self,
                 rcell: ArrayLike2D,
                 size: ArrayLike1D,
                 improved=False,
                 bz2ibzmap: ArrayLike1D = None,
                 parallel_layout: ParallelLayout = None):
        """Tetrahedron method for calculating occupation numbers.

        The reciprocal cell, *rcell*, can be given in arbitrary units
        (only the shape matters) and *size* is the size of the
        Monkhorst-Pack grid.  If k-points have been symmetry-reduced
        the *bz2ibzmap* parameter  mapping BZ k-point indices to
        IBZ k-point indices must be given.
        """

        super().__init__(parallel_layout)

        self.rcell_cv = np.asarray(rcell)
        self.size_c = np.asarray(size)
        self.improved = improved

        nbzk = self.size_c.prod()

        if bz2ibzmap is None:
            bz2ibzmap = np.arange(nbzk)

        self.i_k = np.asarray(bz2ibzmap)

        assert self.size_c.shape == (3,)
        assert self.rcell_cv.shape == (3, 3)
        assert self.i_k.shape == (nbzk,)

        ABC_tqc = triangulate_submesh(
            self.rcell_cv / self.size_c[:, np.newaxis])

        self.i_ktq = triangulate_everything(self.size_c, ABC_tqc, self.i_k)

        self.nibzkpts = self.i_k.max() + 1

    def __repr__(self):
        return (
            'TetrahedronMethod('
            f'rcell={self.rcell_cv.tolist()}, '
            f'size={self.size_c.tolist()}, '
            f'bz2ibzmap={self.i_k.tolist()}, '
            'parallel_layout=<'
            f'{self.bd.comm.size}x{self.kpt_comm.size}x{self.domain_comm.size}'
            '>)')

    def copy(self,
             parallel_layout: ParallelLayout = None,
             bz2ibzmap: list[int] = None
             ) -> OccupationNumberCalculator:
        return TetrahedronMethod(
            self.rcell_cv,
            self.size_c,
            self.improved,
            self.i_k if bz2ibzmap is None else bz2ibzmap,
            parallel_layout or self.parallel_layout)

    def _calculate(self,
                   nelectrons,
                   eig_qn,
                   weight_q,
                   spin_q,
                   f_qn,
                   fermi_level_guess=nan,
                   fix_fermi_level=False) -> tuple[float, float]:
        if np.isnan(fermi_level_guess):
            zero = ZeroWidth(self.parallel_layout)
            fermi_level_guess, _ = zero._calculate(
                nelectrons, eig_qn, weight_q, spin_q, f_qn)
            if np.isinf(fermi_level_guess):
                return fermi_level_guess, 0.0

        x = fermi_level_guess

        eig_in, weight_i, nkpts_r = collect_eigelvalues(eig_qn, weight_q,
                                                        self.bd, self.kpt_comm)

        if self.bd.comm.rank == 0 and self.kpt_comm.size > 1:
            shape_arr = (np.array(eig_in.shape, dtype=int)
                         if self.kpt_comm.rank == 0
                         else np.empty(2, dtype=int))
            self.kpt_comm.broadcast(shape_arr, 0)
            if shape_arr[0] > 0 and shape_arr[1] > 0:
                if self.kpt_comm.rank != 0:
                    eig_in = np.empty(tuple(shape_arr), dtype=float)
                self.kpt_comm.broadcast(eig_in, 0)

        if eig_in.size != 0:
            if len(eig_in) == self.nibzkpts:
                nspins = 1
            else:
                nspins = 2
                assert len(eig_in) == 2 * self.nibzkpts

            nbzk = len(self.i_ktq)
            ntetra_total = 6 * nbzk
            if self.kpt_comm.size > 1:
                k0 = (nbzk * self.kpt_comm.rank) // self.kpt_comm.size
                k1 = (nbzk * (self.kpt_comm.rank + 1)) // self.kpt_comm.size
                my_i_ktq = self.i_ktq[k0:k1]
            else:
                my_i_ktq = self.i_ktq

            def func(x, eig_in=eig_in):
                """Return excess electrons and derivative."""
                if nspins == 1:
                    n, dn = count(
                        x, eig_in, my_i_ktq, ntetra_total=ntetra_total,
                        include_n1=(self.kpt_comm.rank == 0))
                else:
                    n1, dn1 = count(
                        x, eig_in[::2], my_i_ktq, ntetra_total=ntetra_total,
                        include_n1=(self.kpt_comm.rank == 0))
                    n2, dn2 = count(
                        x, eig_in[1::2], my_i_ktq, ntetra_total=ntetra_total,
                        include_n1=(self.kpt_comm.rank == 0))
                    n = n1 + n2
                    dn = dn1 + dn2
                if self.kpt_comm.size > 1:
                    buf = np.array([n, dn], dtype=float)
                    self.kpt_comm.sum(buf)
                    n, dn = float(buf[0]), float(buf[1])
                return n - nelectrons, dn

            if fix_fermi_level:
                func(x)
                fermi_level = x
            else:
                fermi_level, niter = findroot(func, x)

            def w(de_in):
                return weights(de_in, my_i_ktq, self.improved)

            if nspins == 1:
                f_in = w(eig_in - fermi_level)
            else:
                f_in = np.zeros_like(eig_in)
                f_in[::2] = w(eig_in[::2] - fermi_level)
                f_in[1::2] = w(eig_in[1::2] - fermi_level)

            if self.kpt_comm.size > 1:
                self.kpt_comm.sum(f_in, 0)

            if self.kpt_comm.rank == 0:
                f_in *= 1 / (weight_i[:, np.newaxis] * len(self.i_k))
            else:
                f_in = None
        else:
            f_in = (np.empty((len(eig_in), 0), dtype=float)
                    if self.kpt_comm.rank == 0 else None)
            fermi_level = nan

        distribute_occupation_numbers(f_in, f_qn, nkpts_r,
                                      self.bd, self.kpt_comm)

        if self.kpt_comm.rank == 0:
            fermi_level = broadcast_float(fermi_level, self.bd.comm)
        fermi_level = broadcast_float(fermi_level, self.kpt_comm)

        return fermi_level, 0.0


def count(fermi_level: float,
          eig_in: Array2D,
          i_ktq: Array3D,
          ntetra_total: int | None = None,
          include_n1: bool = True) -> tuple[float, float]:
    """Count electrons.

    Return number of electrons and derivative with respect to fermi level.
    """
    eig_in = eig_in - fermi_level
    nocc_i = (eig_in < 0.0).sum(axis=1)
    n1 = nocc_i.min()
    n2 = nocc_i.max()

    ne = float(n1) if include_n1 else 0.0
    dnedef = 0.0

    if n1 == n2 or len(i_ktq) == 0:
        return ne, dnedef

    ntetra = ntetra_total if ntetra_total is not None else 6 * i_ktq.shape[0]
    nbzk = i_ktq.shape[0]
    nb_win = int(n2 - n1)
    bc = max(1, (8 * 1024 * 1024) // max(1, nbzk * 6 * 4 * 8))
    for b0 in range(0, nb_win, bc):
        b1 = min(b0 + bc, nb_win)
        m0 = n1 + b0
        m1 = n1 + b1
        eig_Tq = eig_in[i_ktq, m0:m1].transpose((0, 1, 3, 2)).reshape(
            (nbzk * 6 * (b1 - b0), 4))
        eig_Tq.sort(axis=1)

        eig_Tq = eig_Tq[eig_Tq[:, 0] < 0.0]
        if len(eig_Tq) == 0:
            continue

        mask1_T = eig_Tq[:, 1] > 0.0
        mask2_T = ~mask1_T & (eig_Tq[:, 2] > 0.0)
        mask3_T = ~mask1_T & ~mask2_T & (eig_Tq[:, 3] > 0.0)

        for mask_T, bjaa in [
                (mask1_T, bja1), (mask2_T, bja2), (mask3_T, bja3)]:
            if np.any(mask_T):
                n, dn_T = bjaa(*eig_Tq[mask_T].T)
                ne += n / ntetra
                dnedef += dn_T.sum() / ntetra  # type: ignore

        mask4_T = ~mask1_T & ~mask2_T & ~mask3_T
        ne += mask4_T.sum() / ntetra

    return ne, dnedef


def weights(eig_in: Array2D, i_ktq: Array3D, improved=False) -> Array2D:
    """Calculate occupation numbers."""
    f_in = np.zeros_like(eig_in)
    nbzk = len(i_ktq)
    if nbzk == 0:
        return f_in

    nocc_i = (eig_in < 0.0).sum(axis=1)
    n1 = nocc_i.min()
    n2 = nocc_i.max()

    if n1 > 0:
        counts_i = np.bincount(i_ktq[:, 0, 0], minlength=len(f_in))
        f_in[:, :n1] += (6.0 * counts_i)[:, np.newaxis]

    if n1 == n2:
        return f_in / 6

    nb_win = int(n2 - n1)
    bc = max(1, (8 * 1024 * 1024) // max(1, nbzk * 6 * 4 * 8))
    for b0 in range(0, nb_win, bc):
        b1 = min(b0 + bc, nb_win)
        m0 = int(n1 + b0)
        m1 = int(n1 + b1)
        bw = b1 - b0

        eig_Tq = eig_in[i_ktq, m0:m1].transpose((0, 1, 3, 2)).reshape(
            (nbzk * 6 * bw, 4))
        q_Tq = eig_Tq.argsort(axis=1)
        eig_Tq = np.take_along_axis(eig_Tq, q_Tq, 1)
        f_Tq = np.zeros_like(eig_Tq)

        mask0_T = eig_Tq[:, 0] > 0.0
        mask1_T = ~mask0_T & (eig_Tq[:, 1] > 0.0)
        mask2_T = ~mask0_T & ~mask1_T & (eig_Tq[:, 2] > 0.0)
        mask3_T = ~mask0_T & ~mask1_T & ~mask2_T & (eig_Tq[:, 3] > 0.0)

        for mask_T, bjab in [(mask1_T, bja1b), (mask2_T, bja2b),
                             (mask3_T, bja3b)]:
            if np.any(mask_T):
                w_qT = bjab(*eig_Tq[mask_T].T)
                f_Tq[mask_T] += w_qT.T

        if improved:
            for mask_T, bja in [(mask1_T, bja1),
                                (mask2_T, bja2),
                                (mask3_T, bja3)]:
                if np.any(mask_T):
                    e_Tq = eig_Tq[mask_T]
                    _, d_T = bja(*e_Tq.T)
                    f_Tq[mask_T] += (
                        d_T * (e_Tq.sum(1) - 4 * e_Tq.T)).T / 40

        mask4_T = (~mask0_T & ~mask1_T & ~mask2_T & ~mask3_T
                   & (eig_Tq[:, 0] < 0.0))
        f_Tq[mask4_T] += 0.25

        f_ktnc = f_Tq.reshape((nbzk, 6, bw, 4))
        nz = f_ktnc != 0.0
        if np.any(nz):
            q_ktnc = q_Tq.reshape((nbzk, 6, bw, 4))
            i_ktnc = np.take_along_axis(
                np.broadcast_to(
                    i_ktq[:, :, np.newaxis, :], (nbzk, 6, bw, 4)),
                q_ktnc, axis=3)
            n_bcast = np.broadcast_to(
                (m0 + np.arange(bw))[np.newaxis, np.newaxis, :, np.newaxis],
                (nbzk, 6, bw, 4))
            np.add.at(f_in, (i_ktnc[nz], n_bcast[nz]), f_ktnc[nz])

    f_in *= 1 / 6

    return f_in
