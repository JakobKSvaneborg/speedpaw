"""This module defines Coulomb and XC kernels for the response model.
"""
import warnings
from functools import lru_cache

import numpy as np
from ase.dft import monkhorst_pack

from gpaw.old.kpt_descriptor import to1bz
from gpaw.response.dyson import PWKernel
from gpaw.response.qpd import SingleQPWDescriptor


class NewCoulombKernel(PWKernel):
    def __init__(self, Vbare_G):
        self.Vbare_G = Vbare_G

    @classmethod
    def from_qpd(cls, qpd, **kwargs):
        return cls(get_coulomb_kernel(qpd, **kwargs))

    def get_number_of_plane_waves(self):
        return len(self.Vbare_G)

    def _add_to(self, x_GG):
        x_GG.flat[::self.nG + 1] += self.Vbare_G


class CoulombKernel:
    def __init__(self, truncation, *, N_c, pbc_c, kd):
        self.truncation = truncation
        assert self.truncation in {None, '0D', '2D'}
        self.N_c = N_c
        self.pbc_c = pbc_c
        self.kd = kd

    @classmethod
    def from_gs(cls, gs, *, truncation):
        return cls(truncation,
                   N_c=gs.kd.N_c,
                   pbc_c=gs.atoms.get_pbc(),
                   kd=gs.kd)

    def new(self, *, truncation):
        return CoulombKernel(truncation,
                             N_c=self.N_c,
                             pbc_c=self.pbc_c,
                             kd=self.kd)

    def description(self):
        if self.truncation is None:
            return 'No Coulomb truncation'
        else:
            return f'{self.truncation} Coulomb truncation'

    def sqrtV(self, qpd, q_v=None):
        return self.V(qpd, q_v=q_v)**0.5

    def V(self, qpd, q_v=None):
        assert isinstance(qpd, SingleQPWDescriptor)
        return get_coulomb_kernel(qpd, self.N_c, pbc_c=self.pbc_c, q_v=q_v,
                                  truncation=self.truncation)

    def kernel(self, qpd, q_v=None):
        return np.diag(self.V(qpd, q_v=q_v))

    def integrated_kernel(self, qpd, reduced, tofirstbz=False, *, N):
        return get_integrated_kernel(
            qpd=qpd, N_c=self.N_c, pbc_c=self.pbc_c,
            truncation=self.truncation, reduced=reduced,
            tofirstbz=tofirstbz, N=N)


def get_coulomb_kernel(qpd, N_c, q_v=None, truncation=None, *, pbc_c)\
        -> np.ndarray:
    """Factory function that calls the specified flavour
    of the Coulomb interaction"""

    if truncation is None:
        qG_Gv = qpd.get_reciprocal_vectors(add_q=True)
        if q_v is not None:
            assert qpd.optical_limit
            qG_Gv += q_v
        if qpd.optical_limit and q_v is None:
            v_G = np.zeros(len(qpd.G2_qG[0]))
            v_G[0] = 4 * np.pi
            v_G[1:] = 4 * np.pi / (qG_Gv[1:]**2).sum(axis=1)
        else:
            v_G = 4 * np.pi / (qG_Gv**2).sum(axis=1)

    elif truncation == '2D':
        v_G = calculate_2D_truncated_coulomb(qpd, pbc_c=pbc_c, q_v=q_v)
        if qpd.optical_limit and q_v is None:
            v_G[0] = 0.0

    elif truncation == '0D':
        from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb
        wstc = WignerSeitzTruncatedCoulomb(qpd.gd.cell_cv, np.ones(3, int))
        v_G = wstc.get_potential(qpd)

    elif truncation in {'1D'}:
        raise feature_removed()

    else:
        raise ValueError('Truncation scheme %s not implemented' % truncation)

    return v_G.astype(complex)


def calculate_2D_truncated_coulomb(qpd, q_v=None, *, pbc_c):
    """ Simple 2D truncation of Coulomb kernel PRB 73, 205119.

        Note: q_v is only added to qG_Gv if qpd.optical_limit is True.

    """

    qG_Gv = qpd.get_reciprocal_vectors(add_q=True)
    if qpd.optical_limit:
        if q_v is not None:
            qG_Gv += q_v
        else:  # only to avoid warning. Later set to zero in factory function
            qG_Gv[0] = [1., 1., 1.]
    else:
        assert q_v is None

    # The non-periodic direction is determined from pbc_c
    Nn_c = np.where(~pbc_c)[0]
    Np_c = np.where(pbc_c)[0]
    assert len(Nn_c) == 1
    assert len(Np_c) == 2
    # Truncation length is half of cell vector in non-periodic direction
    R = qpd.gd.cell_cv[Nn_c[0], Nn_c[0]] / 2.

    qGp_G = ((qG_Gv[:, Np_c[0]])**2 + (qG_Gv[:, Np_c[1]]**2))**0.5
    qGn_G = qG_Gv[:, Nn_c[0]]

    v_G = 4 * np.pi / (qG_Gv**2).sum(axis=1)
    if np.allclose(qGn_G[0], 0) or qpd.optical_limit:
        """sin(qGn_G * R) = 0 when R = L/2 and q_n = 0.0"""
        v_G *= 1.0 - np.exp(-qGp_G * R) * np.cos(qGn_G * R)
    else:
        """Normal component of q is not zero"""
        a_G = qGn_G / qGp_G * np.sin(qGn_G * R) - np.cos(qGn_G * R)
        v_G *= 1. + np.exp(-qGp_G * R) * a_G

    return v_G.astype(complex)


@lru_cache(maxsize=64)
def _get_integrated_kernel_cached(q_key, cell_key, N_key, pbc_key,
                                  truncation, reduced, tofirstbz, N):
    from scipy.special import j0, j1, k0, k1  # type: ignore

    q_c = np.array(q_key, dtype=float)
    cell_cv = np.array(cell_key, dtype=float).reshape((3, 3))
    icell_cv = np.linalg.inv(cell_cv).T
    volume = abs(float(np.linalg.det(cell_cv)))
    N_c = np.array(N_key, dtype=int)
    pbc_c = np.array(pbc_key, dtype=bool)

    B_cv = 2 * np.pi * icell_cv
    Nf_c = np.array([N, N, N])
    if reduced:
        # Only integrate periodic directions if truncation is used
        Nf_c[np.where(~pbc_c)[0]] = 1

    Nn_c = np.where(~pbc_c)[0]
    Np_c = np.where(pbc_c)[0]
    assert len(Nn_c) + len(Np_c) == 3

    if not tofirstbz:
        # Stream 2D planes of the separable Monkhorst-Pack grid in L2 cache,
        # avoiding O(N^3) temporary coordinate/potential allocations.
        if truncation is None and len(Np_c) < 3:
            warnings.warn(f"You should be using truncation='{len(Np_c)}D'")
        elif truncation == '2D':
            assert len(Np_c) == 2
            R_2d = cell_cv[Nn_c[0], Nn_c[0]] / 2.
            p0, p1 = int(Np_c[0]), int(Np_c[1])
            n0 = int(Nn_c[0])
        elif truncation == '1D':
            assert len(Np_c) == 1
            Acell_cv = cell_cv[Nn_c, :][:, Nn_c]
            R_1d = abs(np.linalg.det(Acell_cv) / np.pi)**0.5
            n0, n1 = int(Nn_c[0]), int(Nn_c[1])
            p0 = int(Np_c[0])
        elif truncation == '0D':
            assert len(Np_c) == 0
            R_0d = (3 * volume / (4 * np.pi))**(1. / 3.)

        ax0 = (
            (np.arange(Nf_c[0], dtype=float) + 0.5) / Nf_c[0] - 0.5) / N_c[0]
        ax1 = (
            (np.arange(Nf_c[1], dtype=float) + 0.5) / Nf_c[1] - 0.5) / N_c[1]
        ax2 = (
            (np.arange(Nf_c[2], dtype=float) + 0.5) / Nf_c[2] - 0.5) / N_c[2]

        q0_v = q_c @ B_cv
        b0_v, b1_v, b2_v = B_cv[0], B_cv[1], B_cv[2]
        x12 = (ax1[:, np.newaxis] * b1_v[0]
               + ax2[np.newaxis, :] * b2_v[0] + q0_v[0])
        y12 = (ax1[:, np.newaxis] * b1_v[1]
               + ax2[np.newaxis, :] * b2_v[1] + q0_v[1])
        z12 = (ax1[:, np.newaxis] * b1_v[2]
               + ax2[np.newaxis, :] * b2_v[2] + q0_v[2])

        n0_len = int(Nf_c[0])
        ntot = float(int(Nf_c[0]) * int(Nf_c[1]) * int(Nf_c[2]))
        use_inv_sym = (not np.any(q_c))
        if use_inv_sym:
            half = n0_len // 2
            slices = [(i, 2.0) for i in range(half)]
            if n0_len % 2 == 1:
                slices.append((half, 1.0))
        else:
            slices = [(i, 1.0) for i in range(n0_len)]

        sum_V = 0.0
        sum_sqrtV = 0.0
        four_pi = 4.0 * np.pi
        sqrt_four_pi = four_pi**0.5

        for i0, w_slice in slices:
            s0 = ax0[i0]
            x = x12 + s0 * b0_v[0]
            y = y12 + s0 * b0_v[1]
            z = z12 + s0 * b0_v[2]
            q2 = x * x + y * y + z * z

            if truncation is None:
                inv_q2 = 1.0 / q2
                sum_V += w_slice * float(np.sum(inv_q2))
                sum_sqrtV += w_slice * float(np.sum(np.sqrt(inv_q2)))
                continue

            if truncation == '2D':
                coords = (x, y, z)
                qp = np.sqrt(coords[p0]**2 + coords[p1]**2)
                qn = coords[n0]
                a_q = (qn / qp) * np.sin(qn * R_2d) - np.cos(qn * R_2d)
                V = (four_pi / q2) * (1.0 + np.exp(-qp * R_2d) * a_q)
            elif truncation == '1D':
                coords = (x, y, z)
                qnR = np.sqrt(coords[n0]**2 + coords[n1]**2) * R_1d
                qpR = np.abs(coords[p0]) * R_1d
                V = (four_pi / q2) * (
                    1.0 + qnR * j1(qnR) * k0(qpR) - qpR * j0(qnR) * k1(qpR))
            elif truncation == '0D':
                V = (four_pi / q2) * (1.0 - np.cos(np.sqrt(q2) * R_0d))
            sum_V += w_slice * float(np.sum(V))
            sum_sqrtV += w_slice * float(np.sum(np.sqrt(V)))

        if truncation is None:
            return (four_pi * sum_V / ntot,
                    sqrt_four_pi * sum_sqrtV / ntot)
        return sum_V / ntot, sum_sqrtV / ntot

    q_qc = monkhorst_pack(Nf_c)

    if tofirstbz:
        # We make a 1st BZ shaped integration volume, by reducing the full
        # Monkhorts-Pack grid to the 1st BZ.
        q_qc = to1bz(q_qc, cell_cv)

    q_qc /= N_c
    q_qc += q_c

    if tofirstbz:
        # Because we added the q_c q-point vector, the integration volume is
        # no longer strictly inside the 1st BZ of the full cell. Thus, we
        # reduce it again.
        q_qc = to1bz(q_qc, cell_cv)

    q_qv = np.dot(q_qc, B_cv)

    if truncation is None:
        V_q = 4 * np.pi / np.sum(q_qv**2, axis=1)
        if len(Np_c) < 3:
            warnings.warn(f"You should be using truncation='{len(Np_c)}D'")
    elif truncation == '2D':
        assert len(Np_c) == 2

        # Truncation length is half of cell vector in non-periodic direction
        R = cell_cv[Nn_c[0], Nn_c[0]] / 2.

        qp_q = ((q_qv[:, Np_c[0]])**2 + (q_qv[:, Np_c[1]]**2))**0.5
        qn_q = q_qv[:, Nn_c[0]]

        V_q = 4 * np.pi / (q_qv**2).sum(axis=1)
        a_q = qn_q / qp_q * np.sin(qn_q * R) - np.cos(qn_q * R)
        V_q *= 1. + np.exp(-qp_q * R) * a_q
    elif truncation == '1D':
        assert len(Np_c) == 1
        # The radius is determined from area of non-periodic part of cell
        Acell_cv = cell_cv[Nn_c, :][:, Nn_c]
        R = abs(np.linalg.det(Acell_cv) / np.pi)**0.5

        qnR_q = (q_qv[:, Nn_c[0]]**2 + q_qv[:, Nn_c[1]]**2)**0.5 * R
        qpR_q = abs(q_qv[:, Np_c[0]]) * R
        V_q = 4 * np.pi / (q_qv**2).sum(axis=1)
        V_q *= (1.0 + qnR_q * j1(qnR_q) * k0(qpR_q)
                - qpR_q * j0(qnR_q) * k1(qpR_q))
    elif truncation == '0D':
        assert len(Np_c) == 0
        R = (3 * volume / (4 * np.pi))**(1. / 3.)
        q2_q = (q_qv**2).sum(axis=1)
        V_q = 4 * np.pi / q2_q
        V_q *= 1.0 - np.cos(q2_q**0.5 * R)

    return float(np.sum(V_q) / len(V_q)), float(np.sum(V_q**0.5) / len(V_q))


def get_integrated_kernel(qpd, N_c, truncation=None,
                          reduced=False, tofirstbz=False, *, pbc_c, N):
    q_key = tuple(np.round(np.asarray(qpd.q_c, dtype=float), 14))
    cell_key = tuple(
        np.round(np.asarray(qpd.gd.cell_cv, dtype=float).ravel(), 14))
    N_key = tuple(int(x) for x in N_c)
    pbc_key = tuple(bool(x) for x in pbc_c)
    return _get_integrated_kernel_cached(
        q_key, cell_key, N_key, pbc_key,
        truncation, bool(reduced), bool(tofirstbz), int(N))


def feature_removed():
    return RuntimeError(
        '0D and 1D truncation have been removed due to not being tested.  '
        'If you need them, please find them in '
        'ec9e49e25613bb99cd69eec9d2613e38b9f6e6e1 '
        'and make sure to add tests in order to have them re-added.')
