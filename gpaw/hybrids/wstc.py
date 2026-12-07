"""Wigner-Seitz truncated coulomb interaction.

See:

    Ravishankar Sundararaman and T. A. Arias:
    Phys. Rev. B 87, 165122 (2013)

    Regularization of the Coulomb singularity in exact exchange by
    Wigner-Seitz truncated interactions: Towards chemical accuracy
    in nontrivial systems
"""
from math import pi
import warnings

import numpy as np
from ase.units import Bohr
from ase.utils import seterr
from scipy.special import erf, erfc

import gpaw.mpi as mpi
from gpaw.core import PWDesc
from gpaw.fftw import get_efficient_fft_size
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.typing import Array1D


class WignerSeitzTruncatedCoulomb:
    def __init__(self, cell_cv, nk_c):
        self.nk_c = np.array(nk_c)
        bigcell_cv = cell_cv * self.nk_c[:, np.newaxis]
        L_c = (np.linalg.inv(bigcell_cv)**2).sum(0)**-0.5

        self.rc = 0.5 * L_c.min()
        a0 = 5.0 / self.rc
        max_pts = 16 * 1024 * 1024
        # Smooth continuous budget below 2^24 so get_efficient_fft_size()
        # rounding never pushes prod(nr_c) over max_pts or induces staircase
        # jumps in self.a / erfc(a * rc) under strain or slab-vacuum changes.
        m_budget = 0.68 * max_pts
        ideal_vol = float(np.prod(np.maximum(12.0, 6.0 * a0 * L_c)))
        if ideal_vol > m_budget:
            lo = 0.0
            hi = a0
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                vol = float(np.prod(np.maximum(12.0, 6.0 * mid * L_c)))
                if vol > m_budget:
                    hi = mid
                else:
                    lo = mid
            self.a = lo
        else:
            self.a = a0

        nr_c = [get_efficient_fft_size(max(12, int(np.ceil(6.0 * self.a * L))))
                for L in L_c]
        if int(np.prod(nr_c)) > max_pts:
            nr_arr = np.array(nr_c, dtype=float)
            while int(np.prod(nr_c)) > max_pts:
                free = nr_arr > 12.0
                if not free.any():
                    break
                cur_total = float(np.prod(nr_arr))
                s = min(
                    0.999,
                    (max_pts / cur_total) ** (1.0 / int(free.sum())))
                nr_arr[free] = np.maximum(12.0, nr_arr[free] * s)
                cand = [get_efficient_fft_size(max(12, int(n)))
                        for n in nr_arr]
                if int(np.prod(cand)) <= max_pts:
                    nr_c = cand
                    break
                s_adj = (max_pts / float(np.prod(cand))) * 0.99
                biggest = int(np.argmax(np.where(free, nr_arr, 0.0)))
                nr_arr[biggest] = max(12.0, nr_arr[biggest] * s_adj)
                nr_c = cand
            a_nyq6 = min(n / (6.0 * L) for n, L in zip(nr_c, L_c))
            self.a = min(self.a, a_nyq6)

        if erfc(self.a * self.rc) > 1e-3:
            warnings.warn(
                f'Wigner-Seitz truncated Coulomb grid capped at '
                f'{int(np.prod(nr_c))} points; '
                f'erfc(a * rc)={erfc(self.a * self.rc):.2e} > 1e-3.')

        self.gd = GridDescriptor(nr_c, bigcell_cv, comm=mpi.serial_comm)
        v_ijk = self.gd.empty()

        pos_ijkv = self.gd.get_grid_point_coordinates().transpose((1, 2, 3, 0))
        corner_xv = np.dot(np.indices((2, 2, 2)).reshape((3, 8)).T, bigcell_cv)

        # Ignore division by zero (in 0,0,0 corner):
        with seterr(invalid='ignore'):
            # Loop over first dimension to avoid too large ndarrays.
            for pos_jkv, v_jk in zip(pos_ijkv, v_ijk):
                # Distances to the 8 corners:
                d_jkxv = pos_jkv[:, :, np.newaxis] - corner_xv
                r_jk = (d_jkxv**2).sum(axis=3).min(2)**0.5
                v_jk[:] = erf(self.a * r_jk) / r_jk

        # Fix 0/0 corner value:
        v_ijk[0, 0, 0] = 2 * self.a / pi**0.5

        nr0, nr1, nr2 = nr_c
        K_r = np.fft.rfftn(v_ijk).real * self.gd.dv
        del v_ijk
        K_Q = np.empty(nr_c, dtype=float)
        nhalf = nr2 // 2 + 1
        K_Q[:, :, :nhalf] = K_r
        if nr2 > 2:
            neg0 = np.arange(nr0)
            neg0[1:] = nr0 - neg0[1:]
            neg1 = np.arange(nr1)
            neg1[1:] = nr1 - neg1[1:]
            rem = nr2 - nhalf
            K_Q[:, :, nhalf:] = K_r[np.ix_(neg0, neg1)][:, :, rem:0:-1]
        self.K_Q = K_Q

    def get_description(self):
        descriptors = []
        descriptors.append('Inner radius for %dx%dx%d Wigner-Seitz cell: '
                           '%.3f Ang' % (tuple(self.nk_c) + (self.rc * Bohr,)))
        descriptors.append('Range-separation parameter: %.3f Ang^-1' % (
            self.a / Bohr))
        descriptors.append('FFT size for calculating truncated Coulomb: '
                           '%dx%dx%d' % tuple(self.gd.N_c))

        return '\n'.join(descriptors)

    def get_potential_new(self, pw: PWDesc) -> np.ndarray:
        ekin_G = pw.ekin_G
        a = self.a
        with np.errstate(invalid='ignore'):
            K_G = 2 * pi * (1 - np.exp(-ekin_G / (2 * a**2))) / ekin_G
        G0 = ekin_G.argmin()
        if ekin_G[G0] < 1e-11:
            K_G[G0] = pi / a**2

        s_c = pw.kpt_c * self.nk_c
        shift_c = (s_c).round().astype(int)
        assert abs(shift_c - s_c).max() < 1e-8
        max_c = self.gd.N_c // 2
        if len(pw.indices_cG.T):
            Q_Gc = pw.indices_cG.T * self.nk_c + shift_c
            mask = (np.abs(Q_Gc) < max_c).all(axis=1)
            Qm_Gc = Q_Gc[mask]
            K_G[mask] += self.K_Q[Qm_Gc[:, 0], Qm_Gc[:, 1], Qm_Gc[:, 2]]

        return K_G

    def get_potential(self, pd) -> Array1D:
        K_G = pd.zeros()
        self._get_potential(pd.Q_qG[0],
                            pd.kd.bzk_kc[0],
                            pd.gd.N_c,
                            pd.dtype,
                            pd.get_reciprocal_vectors(add_q=True),
                            K_G)
        return K_G

    def _get_potential(self, Q_G, q_c, N_c, dtype, qG_Gv, K_G) -> None:
        s_c = q_c * self.nk_c
        shift_c = (s_c).round().astype(int)
        assert abs(shift_c - s_c).max() < 1e-8
        max_c = self.gd.N_c // 2
        if len(Q_G):
            if dtype == complex:
                i_Gc = np.column_stack(np.unravel_index(Q_G, N_c))
                Q_Gc = (
                    ((i_Gc + N_c // 2) % N_c - N_c // 2) * self.nk_c
                    + shift_c)
                mask = (np.abs(Q_Gc) < max_c).all(axis=1)
                Qm_Gc = Q_Gc[mask]
                K_G[mask] = self.K_Q[Qm_Gc[:, 0], Qm_Gc[:, 1], Qm_Gc[:, 2]]
            else:
                Nr_c = N_c.copy()
                Nr_c[2] = N_c[2] // 2 + 1
                Q_Gc = np.column_stack(np.unravel_index(Q_G, Nr_c))
                Q_Gc[:, :2] = (
                    (Q_Gc[:, :2] + N_c[:2] // 2) % N_c[:2] - N_c[:2] // 2)
                mask = (np.abs(Q_Gc) < max_c).all(axis=1)
                Qm_Gc = Q_Gc[mask]
                K_G[mask] = self.K_Q[Qm_Gc[:, 0], Qm_Gc[:, 1], Qm_Gc[:, 2]]

        G2_G = np.sum(qG_Gv**2, axis=1)
        # G2_G = pd.G2_qG[0]
        a = self.a
        G0 = G2_G.argmin()
        if G2_G[G0] < 1e-11:
            K0 = K_G[G0] + pi / a**2
        with np.errstate(invalid='ignore'):
            K_G += 4 * pi * (1 - np.exp(-G2_G / (4 * a**2))) / G2_G
        if G2_G[G0] < 1e-11:
            K_G[G0] = K0
