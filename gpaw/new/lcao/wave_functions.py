from __future__ import annotations

import numpy as np
from scipy.linalg import lapack as slapack

from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution, SparseAtomProjectors)
from gpaw.core.matrix import Matrix, root_invcholesky
from gpaw.gpu import XP, as_np, cupy_is_fake
from gpaw.mpi import MPIComm, receive, send, serial_comm
from gpaw.new import zips
from gpaw.new.potential import Potential
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.new.wave_functions import WaveFunctions
from gpaw.setup import Setups
from gpaw.typing import Array2D
from gpaw.utilities.blas import mmm, rk
from gpaw.utilities import as_real_dtype, compiled_with_sl


def _pack_tril(A: np.ndarray) -> np.ndarray:
    """Pack lower triangle of C-contiguous square (M, M) float64/complex128."""
    if A.dtype == np.float64:
        ap, info = slapack.dtrttp(A.T, uplo='U')
    else:
        ap, info = slapack.ztrttp(A.T, uplo='U')
    assert info == 0
    return ap


def _unpack_tril(M: int, ap: np.ndarray) -> np.ndarray:
    """Unpack lower triangle packed by _pack_tril into C-contiguous (M, M)."""
    if ap.dtype == np.float64:
        B_T, info = slapack.dtpttr(M, ap, uplo='U')
    else:
        B_T, info = slapack.ztpttr(M, ap, uplo='U')
    assert info == 0
    return np.ascontiguousarray(B_T.T)


def _accumulate_rho_tril(C_occ: np.ndarray,
                         f_occ: np.ndarray,
                         rho_MM: Matrix,
                         fill_full: bool = True) -> None:
    pos = f_occ > 0.0
    neg = ~pos
    beta = 0.0
    if pos.any():
        C_pos = C_occ[pos] * np.sqrt(f_occ[pos])[:, None]
        rk(1.0, C_pos, 0.0, rho_MM.data, 'n')
        beta = 1.0
    if neg.any():
        C_neg = C_occ[neg] * np.sqrt(-f_occ[neg])[:, None]
        rk(-1.0, C_neg, beta, rho_MM.data, 'n')
        beta = 1.0
    if beta == 0.0:
        rho_MM.data[:] = 0.0
    elif fill_full:
        rho_MM.tril2full()


class LCAOWaveFunctions(WaveFunctions, XP):
    def __init__(self,
                 *,
                 setups: Setups,
                 tci_derivatives,
                 basis,
                 C_nM: Matrix,
                 S_MM: Matrix,
                 T_MM: Matrix,
                 P_aMi,
                 relpos_ac: Array2D,
                 atomdist: AtomDistribution,
                 kpt_c=(0.0, 0.0, 0.0),
                 domain_band_comm: MPIComm = serial_comm,
                 spin: int = 0,
                 q: int = 0,
                 k: int = 0,
                 weight: float = 1.0,
                 ncomponents: int = 1):
        super().__init__(setups=setups,
                         nbands=C_nM.shape[0],
                         spin=spin,
                         q=q,
                         k=k,
                         kpt_c=kpt_c,
                         weight=weight,
                         relpos_ac=relpos_ac,
                         atomdist=atomdist,
                         ncomponents=ncomponents,
                         dtype=C_nM.dtype,
                         domain_band_comm=domain_band_comm,
                         band_comm=C_nM.dist.comm)
        XP.__init__(self, C_nM.xp)
        self.tci_derivatives = tci_derivatives
        self.basis = basis
        self.C_nM = C_nM
        self.T_MM = T_MM
        self.S_MM = S_MM
        self.P_aMi = P_aMi

        self.bytes_per_band = (self.array_shape(global_shape=True)[0] *
                               C_nM.data.itemsize)

        self._L_MM = None
        self._L_spatial_MM = None

    def move(self,
             relpos_ac: Array2D,
             atomdist: AtomDistribution,
             move_wave_functions) -> None:
        self._update_phases(relpos_ac)
        super().move(relpos_ac, atomdist, move_wave_functions)
        self._L_MM = None
        self._L_spatial_MM = None

    def _update_phases(self, relpos_ac):
        """Complex-rotate coefficients compensating discontinuous phase shift.

        This changes the coefficients to counteract the phase discontinuity
        of overlaps when atoms move across a cell boundary."""

        # We don't want to apply any phase shift unless we crossed a cell
        # boundary.  So we round the shift to either 0 or 1.
        #
        # Example: spos_ac goes from 0.01 to 0.99 -- this rounds to 1 and
        # we apply the phase.  If someone moves an atom by half a cell
        # without crossing a boundary, then we are out of luck.  But they
        # should have reinitialized from LCAO anyway.

        C_nM = self.C_nM.data
        if C_nM.dtype == float:
            return
        diff_ac = (relpos_ac - self.relpos_ac).round()
        if not diff_ac.any():
            return
        phase_a = np.exp(2j * np.pi * diff_ac @ self.kpt_c)
        M1 = 0
        for phase, sphere in zip(phase_a, self.basis.sphere_a):
            M2 = M1 + sphere.Mmax
            C_nM[:, M1:M2] *= phase
            M1 = M2

    def _compute_L_spatial_MM(self):
        if self.S_MM is None:
            raise RuntimeError(
                'S_MM is unavailable on collected LCAO wave functions')
        S_MM = self.S_MM.copy()
        if self.domain_comm.size > 1 and S_MM.dist.comm.size == 1:
            root_invcholesky(S_MM, self.domain_comm)
            self.domain_comm.broadcast(S_MM.data, 0)
        else:
            S_MM.invcholesky()
        return S_MM

    @property
    def L_spatial_MM(self):
        if self._L_spatial_MM is not None:
            return self._L_spatial_MM
        if hasattr(self.S_MM, 'store'):
            return self.S_MM.store.get_L_MM(
                self.q, False, self._compute_L_spatial_MM, 1)
        self._L_spatial_MM = self._compute_L_spatial_MM()
        return self._L_spatial_MM

    def _compute_L_MM(self):
        if self.S_MM is None:
            raise RuntimeError(
                'S_MM is unavailable on collected LCAO wave functions')
        S_MM = self.S_MM.copy()
        M = S_MM.shape[0]
        if self.ncomponents < 4:
            distribute = (self.domain_comm.size > 1 and
                          self.xp is np and
                          compiled_with_sl())
            if not distribute:
                if self.domain_comm.size > 1 and S_MM.dist.comm.size == 1:
                    root_invcholesky(S_MM, self.domain_comm)
                    self.domain_comm.broadcast(S_MM.data, 0)
                else:
                    S_MM.invcholesky()
                return S_MM
            # Distribute L_MM over both band and domain comms:
            S2_MM = S_MM.new(
                dist=(self.domain_band_comm,
                      self.band_comm.size, self.domain_comm.size,
                      S_MM.dist.br, M),
                data=S_MM.data if self.domain_comm.rank == 0 else None)
            L_MM = S_MM.new(
                dist=(self.domain_band_comm,
                      self.domain_band_comm.size, 1))
            if (M > 256 and self.domain_band_comm.size > 1 and
                    S_MM.dtype in (np.float64, np.complex128)):
                S2_MM.redist(L_MM)
                L_MM.invcholesky()
            else:
                root_invcholesky(S_MM, self.domain_comm)
                S2_MM.redist(L_MM)
            return L_MM

        L_sp = self.L_spatial_MM
        if self.band_comm.size == 1:
            L_sMsM = Matrix(2 * M, 2 * M, dtype=complex, xp=self.xp)
            L_sMsM.data[:] = 0.0
            L_sMsM.data[:M, :M] = L_sp.data
            L_sMsM.data[M:, M:] = L_sp.data
        else:
            S_full = L_sp.gather(broadcast=True)
            use_db = (self.domain_comm.size > 1 and
                      self.xp is np and
                      compiled_with_sl())
            l_comm = self.domain_band_comm if use_db else self.band_comm
            L_sMsM = Matrix(2 * M, 2 * M, dtype=complex,
                            dist=(l_comm, l_comm.size, 1),
                            xp=self.xp)
            L_sMsM.data[:] = 0.0
            r1, r2 = L_sMsM.dist.my_row_range()
            if r1 < M and r2 > 0:
                a1 = max(r1, 0)
                a2 = min(r2, M)
                L_sMsM.data[a1 - r1:a2 - r1, :M] = S_full.data[a1:a2]
            if r2 > M:
                b1 = max(r1, M)
                b2 = min(r2, 2 * M)
                L_sMsM.data[b1 - r1:b2 - r1, M:] = (
                    S_full.data[b1 - M:b2 - M])
        return L_sMsM

    @property
    def L_MM(self):
        if self._L_MM is not None:
            return self._L_MM
        if hasattr(self.S_MM, 'store'):
            return self.S_MM.store.get_L_MM(
                self.q, self.ncomponents >= 4, self._compute_L_MM,
                self.domain_band_comm.size)
        self._L_MM = self._compute_L_MM()
        return self._L_MM

    def _short_string(self, global_shape):
        return f'basis functions: {global_shape[0]}'

    def array_shape(self, global_shape=False):
        if global_shape:
            return self.C_nM.shape[1:]
        1 / 0

    @property
    def _layout(self):
        p_layout = getattr(self.P_aMi, 'layout', None)
        if (p_layout is not None and
                p_layout.atomdist.comm is self.domain_comm and
                len(p_layout.atomdist) == len(self.setups)):
            if p_layout.dtype == self.dtype and p_layout.xp is self.xp:
                return p_layout
            return p_layout.new(dtype=self.dtype, xp=self.xp)
        atomdist = AtomDistribution.from_atom_indices(
            list(self.P_aMi.keys()),
            self.domain_comm,
            natoms=len(self.setups))
        return AtomArraysLayout([setup.ni for setup in self.setups],
                                atomdist=atomdist,
                                dtype=self.dtype,
                                xp=self.xp)

    @property
    def P_ani(self):
        if self._P_ani is None:
            if self.P_aMi is None:
                raise RuntimeError(
                    'Projections P_ani unavailable because P_aMi is None')
            dims = (self.nbands, 2) if self.ncomponents == 4 else self.nbands
            self._P_ani = self._layout.empty(dims,
                                             comm=self.C_nM.dist.comm)
            # As a hack, builder.py injects a NaN in the first element of
            # C_nM.data in order for us to be able to tell that the
            # data is uninitialized:
            if not isinstance(self.C_nM, Matrix):
                raise RuntimeError(
                    'Can not calculate projections due to '
                    'wave function collapse!')

            C_nM = self.C_nM.data
            if self.ncomponents == 4:
                mynbands, M2 = C_nM.shape
                C_nM = C_nM.reshape((mynbands * 2, M2 // 2))
                out = self._P_ani.data.reshape((mynbands * 2, -1))
            else:
                out = self._P_ani.data

            if isinstance(self.P_aMi, SparseAtomProjectors):
                self.P_aMi.project(C_nM, out)
            elif self.xp is np:
                mmm(1.0, C_nM, 'N', self.P_aMi.data, 'N', 0.0, out)
            else:
                out[:] = C_nM @ self.P_aMi.data

        return self._P_ani

    def add_to_density(self,
                       nt_sR,
                       D_asii: AtomArrays) -> None:
        """Add density from wave functions.

        Adds to ``nt_sR`` and ``D_asii``.
        """
        f_n = self.weight * self.spin_degeneracy * self.myocc_n
        if self.ncomponents < 4:
            rho_MM = self.calculate_density_matrix()
            self.basis.construct_density(
                rho_MM, nt_sR.data[self.spin], q=self.q)
        else:
            M = self.C_nM.shape[1] // 2
            mask = f_n != 0.0
            n_occ_global = self.band_comm.sum_scalar(int(mask.sum()))
            if ((self.xp is np or self.band_comm.size > 1) and
                    np.dtype(self.dtype) in (np.float64, np.complex128) and
                    (n_occ_global <= 1.5 * M or self.band_comm.size > 1)):
                if mask.any():
                    C_occ = np.ascontiguousarray(as_np(self.C_nM.data[mask]))
                    f_occ = f_n[mask]
                    B = 16
                    nb_max = min(B, len(f_occ))
                    psit_b2R = np.empty(
                        (2 * nb_max,) + tuple(self.basis.gd.n_c),
                        dtype=self.dtype)
                    nt_target = (nt_sR.data if self.xp is np
                                 else np.zeros_like(as_np(nt_sR.data)))
                    for b0 in range(0, len(f_occ), B):
                        b1 = min(b0 + B, len(f_occ))
                        nb = b1 - b0
                        buf = psit_b2R[:2 * nb]
                        buf[:] = 0.0
                        C_b2M = np.ascontiguousarray(
                            C_occ[b0:b1]).reshape(2 * nb, M)
                        self.basis.lcao_to_grid(
                            C_b2M, buf, q=self.q, block_size=min(16, 2 * nb))
                        p = buf.reshape((nb, 2) + tuple(self.basis.gd.n_c))
                        p0 = p[:, 0]
                        p1 = p[:, 1]
                        fb = f_occ[b0:b1]
                        p0_sq = (
                            p0.real * p0.real + p0.imag * p0.imag
                        ).reshape(nb, -1)
                        p1_sq = (
                            p1.real * p1.real + p1.imag * p1.imag
                        ).reshape(nb, -1)
                        p01 = (p0.conj() * p1).reshape(nb, -1)
                        nt0 = fb @ p0_sq
                        nt1 = fb @ p1_sq
                        nt01 = (2.0 * fb) @ p01
                        nt_target[0] += (nt0 + nt1).reshape(nt_target[0].shape)
                        nt_target[3] += (nt0 - nt1).reshape(nt_target[3].shape)
                        nt_target[1] += nt01.real.reshape(nt_target[1].shape)
                        nt_target[2] += nt01.imag.reshape(nt_target[2].shape)
                    if self.xp is not np:
                        nt_sR.data += self.xp.asarray(nt_target)
            else:
                assert self.band_comm.size == 1
                rho_MM = self.calculate_density_matrix()
                rho00_MM = rho_MM[:M, :M]
                rho01_MM = rho_MM[:M, M:]
                rho10_MM = rho_MM[M:, :M]
                rho11_MM = rho_MM[M:, M:]
                self.basis.construct_density(
                    rho00_MM + rho11_MM, nt_sR.data[0], q=self.q)
                self.basis.construct_density(
                    rho01_MM + rho10_MM, nt_sR.data[1], q=self.q)
                self.basis.construct_density(
                    -1j * (rho01_MM - rho10_MM), nt_sR.data[2], q=self.q)
                self.basis.construct_density(
                    rho00_MM - rho11_MM, nt_sR.data[3], q=self.q)
        self._add_to_atomic_density_matrices_occ(f_n, D_asii)

    def _add_to_atomic_density_matrices_occ(self,
                                            f_n: np.ndarray,
                                            D_asii: AtomArrays) -> None:
        """Add atomic density matrices skipping unoccupied bands."""
        if self.xp is not np or D_asii.layout.xp is not np:
            self.add_to_atomic_density_matrices(f_n, D_asii)
            return

        mask = f_n != 0.0
        if not mask.any():
            return

        if self.ncomponents >= 4:
            f_occ = f_n[mask]
            if self._P_ani is not None:
                for D_xii, P_nsi in zips(
                        D_asii.values(), self._P_ani.values()):
                    P_occ = P_nsi[mask]
                    P0 = P_occ[:, 0]
                    P1 = P_occ[:, 1]
                    P0f = P0.T.conj() * f_occ
                    P1f = P1.T.conj() * f_occ
                    D00 = P0f @ P0
                    D11 = P1f @ P1
                    D01 = P0f @ P1
                    D10 = D01.T.conj()
                    D_xii[0] += D00 + D11
                    D_xii[1] += D01 + D10
                    D_xii[2] += -1j * (D01 - D10)
                    D_xii[3] += D00 - D11
                return

            if not isinstance(self.C_nM, Matrix):
                raise RuntimeError(
                    'Can not calculate projections due to '
                    'wave function collapse!')
            if self.P_aMi.layout.mysize == 0:
                return

            idx = np.flatnonzero(mask)
            n_occ = len(idx)
            M = self.C_nM.shape[1] // 2
            if idx[-1] - idx[0] + 1 == n_occ:
                C_occ = np.ascontiguousarray(
                    self.C_nM.data[idx[0]:idx[-1] + 1]).reshape(2 * n_occ, M)
            else:
                C_occ = np.ascontiguousarray(
                    self.C_nM.data[mask]).reshape(2 * n_occ, M)

            if isinstance(self.P_aMi, SparseAtomProjectors):
                for D_xii, a in zips(
                        D_asii.values(), self.P_aMi.layout.atomdist.indices):
                    P_loc, cols = self.P_aMi.get_sparse(a)
                    if len(cols) == 0:
                        continue
                    P_nsi = (C_occ[:, cols] @ P_loc).reshape(n_occ, 2, -1)
                    P0 = P_nsi[:, 0]
                    P1 = P_nsi[:, 1]
                    P0f = P0.T.conj() * f_occ
                    P1f = P1.T.conj() * f_occ
                    D00 = P0f @ P0
                    D11 = P1f @ P1
                    D01 = P0f @ P1
                    D10 = D01.T.conj()
                    D_xii[0] += D00 + D11
                    D_xii[1] += D01 + D10
                    D_xii[2] += -1j * (D01 - D10)
                    D_xii[3] += D00 - D11
                return

            if (C_occ.dtype == np.complex128 and
                    self.P_aMi.data.dtype == np.complex128):
                P_occ_data = np.empty(
                    (2 * n_occ, self.P_aMi.data.shape[1]), dtype=self.dtype)
                mmm(1.0, C_occ, 'N', self.P_aMi.data, 'N', 0.0, P_occ_data)
            else:
                P_occ_data = C_occ @ self.P_aMi.data
            P_occ_3d = P_occ_data.reshape(n_occ, 2, -1)
            for D_xii, (_, I1, I2) in zips(
                    D_asii.values(), self.P_aMi.layout.myindices):
                P0 = P_occ_3d[:, 0, I1:I2]
                P1 = P_occ_3d[:, 1, I1:I2]
                P0f = P0.T.conj() * f_occ
                P1f = P1.T.conj() * f_occ
                D00 = P0f @ P0
                D11 = P1f @ P1
                D01 = P0f @ P1
                D10 = D01.T.conj()
                D_xii[0] += D00 + D11
                D_xii[1] += D01 + D10
                D_xii[2] += -1j * (D01 - D10)
                D_xii[3] += D00 - D11
            return

        if self._P_ani is not None:
            f_occ = f_n[mask]
            for D_sii, P_ni in zips(D_asii.values(), self._P_ani.values()):
                P_occ = P_ni[mask]
                D_sii[self.spin] += ((P_occ.T.conj() * f_occ) @ P_occ).real
            return

        if not isinstance(self.C_nM, Matrix):
            raise RuntimeError(
                'Can not calculate projections due to '
                'wave function collapse!')

        if self.P_aMi.layout.mysize == 0:
            return

        idx = np.flatnonzero(mask)
        if idx[-1] - idx[0] + 1 == len(idx):
            C_occ = self.C_nM.data[idx[0]:idx[-1] + 1]
        else:
            C_occ = np.ascontiguousarray(self.C_nM.data[mask])

        f_occ = f_n[mask]
        if isinstance(self.P_aMi, SparseAtomProjectors):
            for D_sii, a in zips(
                    D_asii.values(), self.P_aMi.layout.atomdist.indices):
                P_loc, cols = self.P_aMi.get_sparse(a)
                if len(cols) == 0:
                    continue
                P_ni = C_occ[:, cols] @ P_loc
                D_sii[self.spin] += ((P_ni.T.conj() * f_occ) @ P_ni).real
            return

        P_occ_data = np.empty(
            (len(f_occ), self.P_aMi.data.shape[1]), dtype=self.dtype)
        mmm(1.0, C_occ, 'N', self.P_aMi.data, 'N', 0.0, P_occ_data)

        for D_sii, (_, I1, I2) in zips(
                D_asii.values(), self.P_aMi.layout.myindices):
            P_ni = P_occ_data[:, I1:I2]
            D_sii[self.spin] += ((P_ni.T.conj() * f_occ) @ P_ni).real

    def _gather_band_coefficients(self, n1: int, n2: int) -> np.ndarray | None:
        if self.band_comm.size == 1:
            return as_np(self.C_nM.data[n1:n2])
        r1, r2 = self.C_nM.dist.my_row_range()
        o1 = max(r1, n1)
        o2 = min(r2, n2)
        M = self.C_nM.shape[1]
        if self.band_comm.rank == 0:
            out = np.empty((max(0, n2 - n1), M), dtype=self.dtype)
            if o2 > o1:
                out[o1 - n1:o2 - n1] = as_np(self.C_nM.data[o1 - r1:o2 - r1])
            b_size = (self.nbands + self.band_comm.size - 1) // (
                self.band_comm.size)
            for rank in range(1, self.band_comm.size):
                rr1 = min(rank * b_size, self.nbands)
                rr2 = min(rr1 + b_size, self.nbands)
                ro1 = max(rr1, n1)
                ro2 = min(rr2, n2)
                if ro2 > ro1:
                    self.band_comm.receive(
                        out[ro1 - n1:ro2 - n1], rank, tag=41)
            return out
        if o2 > o1:
            self.band_comm.send(
                np.ascontiguousarray(as_np(self.C_nM.data[o1 - r1:o2 - r1])),
                0, tag=41)
        return None

    def gather_wave_function_coefficients(
            self,
            n1: int | None = None,
            n2: int | None = None) -> np.ndarray | None:
        if self.domain_comm.rank != 0:
            return None
        if n1 is None and n2 is None:
            C_nM = self.C_nM.gather()
            if C_nM is not None:
                return as_np(C_nM.data)
            return None
        n1 = 0 if n1 is None else n1
        n2 = self.nbands if n2 is None else n2
        return self._gather_band_coefficients(n1, n2)

    def calculate_noncollinear_density_matrices(self,
                                                Mstart: int | None = None,
                                                Mstop: int | None = None):
        """Calculate the 4 Hermitian Pauli density matrices for rows
        [Mstart, Mstop):
            D[0] = rho00 + rho11  (n)
            D[1] = rho01 + rho10  (m_x)
            D[2] = -1j * (rho01 - rho10)  (m_y)
            D[3] = rho00 - rho11  (m_z)
        """
        assert self.ncomponents == 4
        M = self.C_nM.shape[1] // 2
        if Mstart is None:
            Mstart = self.basis.Mstart
        if Mstop is None:
            Mstop = self.basis.Mstop
        Mloc = Mstop - Mstart
        xp = self.xp
        out_dtype = np.dtype(self.dtype)
        if M <= 0 or (Mloc <= 0 and self.band_comm.size == 1):
            return xp.zeros((4, max(0, Mloc), M), dtype=out_dtype)

        f_n = self.weight * self.spin_degeneracy * self.myocc_n
        occ_idx = np.flatnonzero(f_n != 0.0)
        n_occ = len(occ_idx)

        if self.band_comm.size == 1 and Mstart == 0 and Mstop == M:
            if xp is np and out_dtype == np.complex128:
                dc_size = self.domain_comm.size
                n_tri = M * (M + 1) // 2
                n_pack = 2 * n_tri + M * M

                def _local_nc_blocks(idx_arr):
                    r00 = Matrix(M, M, dtype=np.complex128)
                    r11 = Matrix(M, M, dtype=np.complex128)
                    r01 = np.zeros((M, M), dtype=np.complex128)
                    if len(idx_arr) > 0:
                        C_sub = np.ascontiguousarray(self.C_nM.data[idx_arr])
                        f_sub = f_n[idx_arr]
                        C0 = np.ascontiguousarray(C_sub[:, :M])
                        C1 = np.ascontiguousarray(C_sub[:, M:])
                        _accumulate_rho_tril(C0, f_sub, r00, fill_full=False)
                        _accumulate_rho_tril(C1, f_sub, r11, fill_full=False)
                        C0f_T = np.ascontiguousarray(
                            (C0 * f_sub[:, None]).T.conj())
                        mmm(1.0, C0f_T, 'N', C1, 'N', 0.0, r01)
                    else:
                        r00.data[:] = 0.0
                        r11.data[:] = 0.0
                    return r00, r11, r01

                if dc_size > 1 and n_occ >= dc_size:
                    dc_rank = self.domain_comm.rank
                    b1 = (dc_rank * n_occ) // dc_size
                    b2 = ((dc_rank + 1) * n_occ) // dc_size
                    my_idx = occ_idx[b1:b2]
                    r00, r11, r01 = _local_nc_blocks(my_idx)
                    pack_buf = np.empty(n_pack, dtype=np.complex128)
                    pack_buf[:n_tri] = _pack_tril(r00.data)
                    pack_buf[n_tri:2 * n_tri] = _pack_tril(r11.data)
                    pack_buf[2 * n_tri:] = r01.ravel()
                    self.domain_comm.sum(pack_buf)
                    r00 = Matrix(M, M, dtype=np.complex128,
                                 data=_unpack_tril(M, pack_buf[:n_tri]))
                    r11 = Matrix(
                        M, M, dtype=np.complex128,
                        data=_unpack_tril(M, pack_buf[n_tri:2 * n_tri]))
                    r00.tril2full()
                    r11.tril2full()
                    rho00, rho11 = r00.data, r11.data
                    rho01 = pack_buf[2 * n_tri:].reshape(M, M)
                elif dc_size > 1:
                    pack_buf = np.empty(n_pack, dtype=np.complex128)
                    if self.domain_comm.rank == 0:
                        r00, r11, r01 = _local_nc_blocks(occ_idx)
                        pack_buf[:n_tri] = _pack_tril(r00.data)
                        pack_buf[n_tri:2 * n_tri] = _pack_tril(r11.data)
                        pack_buf[2 * n_tri:] = r01.ravel()
                    self.domain_comm.broadcast(pack_buf, 0)
                    r00 = Matrix(M, M, dtype=np.complex128,
                                 data=_unpack_tril(M, pack_buf[:n_tri]))
                    r11 = Matrix(
                        M, M, dtype=np.complex128,
                        data=_unpack_tril(M, pack_buf[n_tri:2 * n_tri]))
                    r00.tril2full()
                    r11.tril2full()
                    rho00, rho11 = r00.data, r11.data
                    rho01 = pack_buf[2 * n_tri:].reshape(M, M)
                else:
                    r00, r11, rho01 = _local_nc_blocks(occ_idx)
                    r00.tril2full()
                    r11.tril2full()
                    rho00, rho11 = r00.data, r11.data
                D_4MM = np.empty((4, M, M), dtype=np.complex128)
                rho10 = rho01.T.conj()
                np.add(rho00, rho11, out=D_4MM[0])
                np.add(rho01, rho10, out=D_4MM[1])
                D_4MM[2] = -1j * (rho01 - rho10)
                np.subtract(rho00, rho11, out=D_4MM[3])
                return D_4MM

            if self.domain_comm.rank == 0:
                D_4MM = xp.zeros((4, M, M), dtype=out_dtype)
                if n_occ > 0:
                    if occ_idx[-1] - occ_idx[0] + 1 == n_occ:
                        C_sub = self.C_nM.data[occ_idx[0]:occ_idx[-1] + 1]
                    else:
                        C_sub = self.C_nM.data[xp.asarray(occ_idx)]
                    f_sub = xp.asarray(
                        f_n[occ_idx], dtype=as_real_dtype(out_dtype))
                    C0 = C_sub[:, :M]
                    C1 = C_sub[:, M:]
                    C0f_H = (C0 * f_sub[:, None]).T.conj()
                    C1f_H = (C1 * f_sub[:, None]).T.conj()
                    rho00 = C0f_H @ C0
                    rho11 = C1f_H @ C1
                    rho01 = C0f_H @ C1
                    rho10 = rho01.T.conj()
                    D_4MM[0] = rho00 + rho11
                    D_4MM[1] = rho01 + rho10
                    D_4MM[2] = -1j * (rho01 - rho10)
                    D_4MM[3] = rho00 - rho11
            else:
                D_4MM = xp.empty((4, M, M), dtype=out_dtype)
            self.domain_comm.broadcast(D_4MM, 0)
            return D_4MM

        # General band-distributed or arbitrary [Mstart, Mstop) row slice:
        P = self.band_comm.size
        b = (M + P - 1) // P
        std_dist = (Mstart == min(self.band_comm.rank * b, M) and
                    Mstop == min((self.band_comm.rank + 1) * b, M))
        all_std_dist = (
            self.band_comm.min_scalar(int(std_dist)) == 1
            if P > 1 else std_dist)
        D_4MM = xp.empty((4, max(0, Mloc), M), dtype=out_dtype)
        if self.domain_comm.rank == 0:
            if n_occ > 0:
                C_sub = np.ascontiguousarray(as_np(self.C_nM.data[occ_idx]))
                f_sub = f_n[occ_idx]
                C0 = np.ascontiguousarray(C_sub[:, :M])
                C1 = np.ascontiguousarray(C_sub[:, M:])
                C0f_T = np.ascontiguousarray((C0 * f_sub[:, None]).T.conj())
                C1f_T = np.ascontiguousarray((C1 * f_sub[:, None]).T.conj())
            else:
                C0 = C1 = C0f_T = C1f_T = None

            def _compute_block(r0: int, r1: int) -> np.ndarray:
                nr = r1 - r0
                buf = np.zeros((4, nr, M), dtype=out_dtype)
                if C0 is not None:
                    if out_dtype == np.complex128:
                        r00 = np.empty((nr, M), dtype=np.complex128)
                        r11 = np.empty((nr, M), dtype=np.complex128)
                        r01 = np.empty((nr, M), dtype=np.complex128)
                        r10 = np.empty((nr, M), dtype=np.complex128)
                        mmm(1.0, C0f_T[r0:r1], 'N', C0, 'N', 0.0, r00)
                        mmm(1.0, C1f_T[r0:r1], 'N', C1, 'N', 0.0, r11)
                        mmm(1.0, C0f_T[r0:r1], 'N', C1, 'N', 0.0, r01)
                        mmm(1.0, C1f_T[r0:r1], 'N', C0, 'N', 0.0, r10)
                    else:
                        r00 = C0f_T[r0:r1] @ C0
                        r11 = C1f_T[r0:r1] @ C1
                        r01 = C0f_T[r0:r1] @ C1
                        r10 = C1f_T[r0:r1] @ C0
                    buf[0] = r00 + r11
                    buf[1] = r01 + r10
                    buf[2] = -1j * (r01 - r10)
                    buf[3] = r00 - r11
                return buf

            if P == 1:
                buf = _compute_block(Mstart, Mstop)
                D_4MM[:] = buf if xp is np else xp.asarray(buf)
            elif all_std_dist:
                for r in range(P):
                    Mr1 = min(r * b, M)
                    Mr2 = min(Mr1 + b, M)
                    if Mr2 <= Mr1:
                        continue
                    buf = _compute_block(Mr1, Mr2)
                    self.band_comm.sum(buf, root=r)
                    if self.band_comm.rank == r:
                        D_4MM[:] = buf if xp is np else xp.asarray(buf)
            else:
                buf = _compute_block(Mstart, Mstop)
                self.band_comm.sum(buf)
                D_4MM[:] = buf if xp is np else xp.asarray(buf)
        if D_4MM.size > 0:
            self.domain_comm.broadcast(D_4MM, 0)
        return D_4MM

    def calculate_noncollinear_force_density_matrices(
            self,
            Mstart: int | None = None,
            Mstop: int | None = None
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
               np.ndarray]:
        """Calculate owned spatial-row force-transposed Pauli density blocks
        and energy-weighted overlap trace directly without gathering full
        (2M, 2M) spinor matrices.

        Returns ``((rhoT_0, rhoT_1, rhoT_2, rhoT_3), erhoT_ovl)`` on CPU,
        each of shape ``(Mstop - Mstart, M)``, preserving the transposed
        ``sigma_y`` sign ``rhoT_2 = +1j * (rhoT_01 - rhoT_10)`` and signed
        eigenvalue weights.
        """
        assert self.ncomponents == 4
        M = self.C_nM.shape[1] // 2
        if Mstart is None:
            Mstart = self.basis.Mstart
        if Mstop is None:
            Mstop = self.basis.Mstop
        Mloc = max(0, Mstop - Mstart)
        out_dtype = np.dtype(self.dtype)
        if M <= 0 or (Mloc <= 0 and self.band_comm.size == 1):
            z = np.zeros((Mloc, M), dtype=out_dtype)
            return (z.copy(), z.copy(), z.copy(), z.copy()), z.copy()

        f_n = self.weight * self.spin_degeneracy * self.myocc_n
        fe_n = f_n * self.myeig_n
        occ_idx = np.flatnonzero((f_n != 0.0) | (fe_n != 0.0))
        n_occ = len(occ_idx)

        # Fast path: band_comm.size == 1 and full spatial rows [0, M)
        if (self.band_comm.size == 1 and Mstart == 0 and Mstop == M and
                out_dtype == np.complex128):
            dc_size = self.domain_comm.size
            n_tri = M * (M + 1) // 2
            n_pack = 3 * n_tri + M * M

            def _local_force_blocks(idx_arr):
                r00 = Matrix(M, M, dtype=np.complex128)
                r11 = Matrix(M, M, dtype=np.complex128)
                e00 = Matrix(M, M, dtype=np.complex128)
                e11 = Matrix(M, M, dtype=np.complex128)
                r01 = np.zeros((M, M), dtype=np.complex128)
                if len(idx_arr) > 0:
                    C_sub = np.ascontiguousarray(
                        as_np(self.C_nM.data[idx_arr]))
                    f_sub = f_n[idx_arr]
                    fe_sub = fe_n[idx_arr]
                    C0 = np.ascontiguousarray(C_sub[:, :M])
                    C1 = np.ascontiguousarray(C_sub[:, M:])
                    _accumulate_rho_tril(C0, f_sub, r00, fill_full=False)
                    _accumulate_rho_tril(C1, f_sub, r11, fill_full=False)
                    _accumulate_rho_tril(C0, fe_sub, e00, fill_full=False)
                    _accumulate_rho_tril(C1, fe_sub, e11, fill_full=False)
                    e00.data += e11.data
                    C0f_T = np.ascontiguousarray(
                        (C0 * f_sub[:, None]).T.conj())
                    mmm(1.0, C0f_T, 'N', C1, 'N', 0.0, r01)
                else:
                    r00.data[:] = 0.0
                    r11.data[:] = 0.0
                    e00.data[:] = 0.0
                return r00, r11, e00, r01

            if dc_size > 1 and n_occ >= dc_size:
                dc_rank = self.domain_comm.rank
                b1 = (dc_rank * n_occ) // dc_size
                b2 = ((dc_rank + 1) * n_occ) // dc_size
                r00, r11, eovl, r01 = _local_force_blocks(occ_idx[b1:b2])
                pack_buf = np.empty(n_pack, dtype=np.complex128)
                pack_buf[:n_tri] = _pack_tril(r00.data)
                pack_buf[n_tri:2 * n_tri] = _pack_tril(r11.data)
                pack_buf[2 * n_tri:3 * n_tri] = _pack_tril(eovl.data)
                pack_buf[3 * n_tri:] = r01.ravel()
                self.domain_comm.sum(pack_buf)
                r00 = Matrix(M, M, dtype=np.complex128,
                             data=_unpack_tril(M, pack_buf[:n_tri]))
                r11 = Matrix(
                    M, M, dtype=np.complex128,
                    data=_unpack_tril(M, pack_buf[n_tri:2 * n_tri]))
                eovl = Matrix(
                    M, M, dtype=np.complex128,
                    data=_unpack_tril(M, pack_buf[2 * n_tri:3 * n_tri]))
                r00.tril2full()
                r11.tril2full()
                eovl.tril2full()
                rho00, rho11, erho_ovl = r00.data, r11.data, eovl.data
                rho01 = pack_buf[3 * n_tri:].reshape(M, M)
            elif dc_size > 1:
                pack_buf = np.empty(n_pack, dtype=np.complex128)
                if self.domain_comm.rank == 0:
                    r00, r11, eovl, r01 = _local_force_blocks(occ_idx)
                    pack_buf[:n_tri] = _pack_tril(r00.data)
                    pack_buf[n_tri:2 * n_tri] = _pack_tril(r11.data)
                    pack_buf[2 * n_tri:3 * n_tri] = _pack_tril(eovl.data)
                    pack_buf[3 * n_tri:] = r01.ravel()
                self.domain_comm.broadcast(pack_buf, 0)
                r00 = Matrix(M, M, dtype=np.complex128,
                             data=_unpack_tril(M, pack_buf[:n_tri]))
                r11 = Matrix(
                    M, M, dtype=np.complex128,
                    data=_unpack_tril(M, pack_buf[n_tri:2 * n_tri]))
                eovl = Matrix(
                    M, M, dtype=np.complex128,
                    data=_unpack_tril(M, pack_buf[2 * n_tri:3 * n_tri]))
                r00.tril2full()
                r11.tril2full()
                eovl.tril2full()
                rho00, rho11, erho_ovl = r00.data, r11.data, eovl.data
                rho01 = pack_buf[3 * n_tri:].reshape(M, M)
            else:
                r00, r11, eovl, rho01 = _local_force_blocks(occ_idx)
                r00.tril2full()
                r11.tril2full()
                eovl.tril2full()
                rho00, rho11, erho_ovl = r00.data, r11.data, eovl.data

            # Force-transposed Pauli blocks = conj(Pauli density blocks)
            rho10 = rho01.T.conj()
            rhoT_0 = (rho00 + rho11).conj()
            rhoT_1 = (rho01 + rho10).conj()
            rhoT_2 = (-1j * (rho01 - rho10)).conj()
            rhoT_3 = (rho00 - rho11).conj()
            erhoT_ovl = erho_ovl.conj()
            return (rhoT_0, rhoT_1, rhoT_2, rhoT_3), erhoT_ovl

        # General band-distributed or arbitrary [Mstart, Mstop) row slice:
        P = self.band_comm.size
        b = (M + P - 1) // P
        std_dist = (Mstart == min(self.band_comm.rank * b, M) and
                    Mstop == min((self.band_comm.rank + 1) * b, M))
        all_std_dist = (
            self.band_comm.min_scalar(int(std_dist)) == 1
            if P > 1 else std_dist)
        out_5MM = np.empty((5, Mloc, M), dtype=out_dtype)
        if self.domain_comm.rank == 0:
            if n_occ > 0:
                C_sub = np.ascontiguousarray(as_np(self.C_nM.data[occ_idx]))
                f_sub = f_n[occ_idx]
                fe_sub = fe_n[occ_idx]
                C0 = np.ascontiguousarray(C_sub[:, :M])
                C1 = np.ascontiguousarray(C_sub[:, M:])
                C0_conj = np.ascontiguousarray(C0.conj())
                C1_conj = np.ascontiguousarray(C1.conj())
                C0f_T = np.ascontiguousarray((C0 * f_sub[:, None]).T)
                C1f_T = np.ascontiguousarray((C1 * f_sub[:, None]).T)
                C0fe_T = np.ascontiguousarray((C0 * fe_sub[:, None]).T)
                C1fe_T = np.ascontiguousarray((C1 * fe_sub[:, None]).T)
            else:
                C0_conj = C1_conj = None
                C0f_T = C1f_T = C0fe_T = C1fe_T = None

            def _compute_5_block(r0: int, r1: int) -> np.ndarray:
                nr = r1 - r0
                buf = np.zeros((5, nr, M), dtype=out_dtype)
                if C0_conj is not None:
                    if out_dtype == np.complex128:
                        r00 = np.empty((nr, M), dtype=np.complex128)
                        r11 = np.empty((nr, M), dtype=np.complex128)
                        r01 = np.empty((nr, M), dtype=np.complex128)
                        r10 = np.empty((nr, M), dtype=np.complex128)
                        e00 = np.empty((nr, M), dtype=np.complex128)
                        mmm(1.0, C0f_T[r0:r1], 'N', C0_conj, 'N', 0.0, r00)
                        mmm(1.0, C1f_T[r0:r1], 'N', C1_conj, 'N', 0.0, r11)
                        mmm(1.0, C0f_T[r0:r1], 'N', C1_conj, 'N', 0.0, r01)
                        mmm(1.0, C1f_T[r0:r1], 'N', C0_conj, 'N', 0.0, r10)
                        mmm(1.0, C0fe_T[r0:r1], 'N', C0_conj, 'N', 0.0, e00)
                        mmm(1.0, C1fe_T[r0:r1], 'N', C1_conj, 'N', 1.0, e00)
                    else:
                        r00 = C0f_T[r0:r1] @ C0_conj
                        r11 = C1f_T[r0:r1] @ C1_conj
                        r01 = C0f_T[r0:r1] @ C1_conj
                        r10 = C1f_T[r0:r1] @ C0_conj
                        e00 = (C0fe_T[r0:r1] @ C0_conj +
                               C1fe_T[r0:r1] @ C1_conj)
                    buf[0] = r00 + r11
                    buf[1] = r01 + r10
                    buf[2] = 1j * (r01 - r10)
                    buf[3] = r00 - r11
                    buf[4] = e00
                return buf

            if P == 1:
                out_5MM[:] = _compute_5_block(Mstart, Mstop)
            elif all_std_dist:
                for r in range(P):
                    Mr1 = min(r * b, M)
                    Mr2 = min(Mr1 + b, M)
                    if Mr2 <= Mr1:
                        continue
                    buf = _compute_5_block(Mr1, Mr2)
                    self.band_comm.sum(buf, root=r)
                    if self.band_comm.rank == r:
                        out_5MM[:] = buf
            else:
                buf = _compute_5_block(Mstart, Mstop)
                self.band_comm.sum(buf)
                out_5MM[:] = buf
        if out_5MM.size > 0:
            self.domain_comm.broadcast(out_5MM, 0)
        return (out_5MM[0], out_5MM[1], out_5MM[2], out_5MM[3]), out_5MM[4]

    def calculate_density_matrix(self,
                                 *,
                                 eigs=False,
                                 transposed=False) -> np.ndarray:
        """Calculate the density matrix.

        The density matrix is:::

                -- *
          ρ   = > C  C   f
           μν   -- nμ nν  n
                n

        Returns
        -------
        The density matrix in the LCAO basis
        """
        M = self.C_nM.shape[1]
        if (self.xp is np and self.band_comm.size == 1 and
                np.dtype(self.dtype) in (np.float64, np.complex128)):
            f_n = self.weight * self.spin_degeneracy * self.myocc_n
            if eigs:
                f_n *= self.myeig_n
            occ_idx = np.flatnonzero(f_n != 0.0)
            n_occ = len(occ_idx)
            dc_size = self.domain_comm.size
            if dc_size > 1 and n_occ >= dc_size and M > 0:
                dc_rank = self.domain_comm.rank
                b1 = (dc_rank * n_occ) // dc_size
                b2 = ((dc_rank + 1) * n_occ) // dc_size
                my_idx = occ_idx[b1:b2]
                rho_MM = Matrix(M, M, dtype=self.dtype)
                if M >= 32:
                    _accumulate_rho_tril(
                        self.C_nM.data[my_idx], f_n[my_idx], rho_MM,
                        fill_full=False)
                    ap = _pack_tril(rho_MM.data)
                    self.domain_comm.sum(ap)
                    rho_MM = Matrix(M, M, dtype=self.dtype,
                                    data=_unpack_tril(M, ap))
                    rho_MM.tril2full()
                else:
                    _accumulate_rho_tril(
                        self.C_nM.data[my_idx], f_n[my_idx], rho_MM)
                    self.domain_comm.sum(rho_MM.data)
                if transposed:
                    rho_MM.complex_conjugate()
                return rho_MM.data

            if dc_size > 1 and M >= 64:
                n_tri = M * (M + 1) // 2
                if self.domain_comm.rank == 0:
                    if n_occ == 0:
                        ap = np.zeros(n_tri, dtype=self.dtype)
                    else:
                        rho_MM = Matrix(M, M, dtype=self.dtype)
                        _accumulate_rho_tril(
                            self.C_nM.data[occ_idx], f_n[occ_idx], rho_MM,
                            fill_full=False)
                        ap = _pack_tril(rho_MM.data)
                else:
                    ap = np.empty(n_tri, dtype=self.dtype)
                self.domain_comm.broadcast(ap, 0)
                rho_MM = Matrix(M, M, dtype=self.dtype,
                                data=_unpack_tril(M, ap))
                rho_MM.tril2full()
                if transposed:
                    rho_MM.complex_conjugate()
                return rho_MM.data

            if self.domain_comm.rank == 0:
                rho_MM = Matrix(M, M, dtype=self.dtype)
                rho_MM_data = rho_MM.data
                if n_occ == 0 or M == 0:
                    rho_MM_data[:] = 0.0
                else:
                    _accumulate_rho_tril(
                        self.C_nM.data[occ_idx], f_n[occ_idx], rho_MM)
                    if transposed:
                        rho_MM.complex_conjugate()
            else:
                rho_MM_data = self.xp.empty((M, M), dtype=self.dtype)
            self.domain_comm.broadcast(rho_MM_data, 0)
            return rho_MM_data

        if (self.xp is np and self.band_comm.size > 1 and
                np.dtype(self.dtype) in (np.float64, np.complex128)):
            rho_MM = Matrix(M, M, dtype=self.dtype,
                            dist=(self.band_comm, self.band_comm.size, 1))
            if self.domain_comm.rank == 0:
                f_n = self.weight * self.spin_degeneracy * self.myocc_n
                if eigs:
                    f_n = f_n * self.myeig_n
                occ_idx = np.flatnonzero(f_n != 0.0)
                if len(occ_idx) > 0:
                    if occ_idx[-1] - occ_idx[0] + 1 == len(occ_idx):
                        C_occ = np.ascontiguousarray(
                            self.C_nM.data[occ_idx[0]:occ_idx[-1] + 1])
                    else:
                        C_occ = np.ascontiguousarray(self.C_nM.data[occ_idx])
                    f_occ = f_n[occ_idx]
                    Cf_T = np.ascontiguousarray(
                        (C_occ * f_occ[:, None]).T.conj())
                else:
                    C_occ = None
                    Cf_T = None
                P = self.band_comm.size
                b = (M + P - 1) // P
                for r in range(P):
                    Mr1 = min(r * b, M)
                    Mr2 = min(Mr1 + b, M)
                    if Mr2 <= Mr1:
                        continue
                    if C_occ is not None:
                        buf = np.empty((Mr2 - Mr1, M), dtype=self.dtype)
                        mmm(1.0, Cf_T[Mr1:Mr2], 'N', C_occ, 'N', 0.0, buf)
                    else:
                        buf = np.zeros((Mr2 - Mr1, M), dtype=self.dtype)
                    self.band_comm.sum(buf, root=r)
                    if self.band_comm.rank == r:
                        rho_MM.data[:] = buf
                if transposed:
                    rho_MM.complex_conjugate()
            if rho_MM.data.size > 0:
                self.domain_comm.broadcast(rho_MM.data, 0)
            return rho_MM.data

        f_n = self.weight * self.spin_degeneracy * self.myocc_n
        if eigs:
            f_n = f_n * self.myeig_n
        if self.band_comm.size == 1:
            occ_idx = np.flatnonzero(f_n != 0.0)
            if len(occ_idx) == 0 or M == 0:
                return self.xp.zeros((M, M), dtype=self.dtype)
            if self.domain_comm.rank == 0:
                if occ_idx[-1] - occ_idx[0] + 1 == len(occ_idx):
                    C_occ = self.C_nM.data[occ_idx[0]:occ_idx[-1] + 1]
                else:
                    C_occ = self.C_nM.data[self.xp.asarray(occ_idx)]
                f_occ = self.xp.asarray(
                    f_n[occ_idx], dtype=as_real_dtype(self.dtype))
                Cf_occ = C_occ * f_occ[:, None]
                if transposed:
                    rho_MM_data = Cf_occ.T @ C_occ.conj()
                else:
                    rho_MM_data = Cf_occ.T.conj() @ C_occ
            else:
                rho_MM_data = self.xp.empty((M, M), dtype=self.dtype)
            self.domain_comm.broadcast(rho_MM_data, 0)
            return rho_MM_data

        if self.domain_comm.rank == 0:
            f_n_xp = self.xp.asarray(f_n, dtype=as_real_dtype(self.dtype))
            TempC_nM = self.C_nM.copy()
            TempC_nM.data *= f_n_xp[:, None]
            if self.xp is not np and self.band_comm.size > 1:
                rho_MM = TempC_nM.to_cpu().multiply(
                    self.C_nM.to_cpu(), opa='C').to_xp(self.xp)
            else:
                rho_MM = TempC_nM.multiply(self.C_nM, opa='C')
            if transposed:
                rho_MM.complex_conjugate()
            rho_MM_data = rho_MM.data
        else:
            rho_MM_data = Matrix(M, M, dtype=self.dtype,
                                 dist=self.band_comm,
                                 xp=self.xp).data
        self.domain_comm.broadcast(rho_MM_data, 0)

        return rho_MM_data

    def to_uniform_grid_wave_functions(self,
                                       grid,
                                       basis,
                                       *,
                                       xp=None):
        if xp is None:
            xp = self.xp
        grid = grid.new(kpt=self.kpt_c, dtype=self.dtype)
        psit_nR_cpu = grid.zeros(self.nbands, self.band_comm, xp=np)
        basis.lcao_to_grid(as_np(self.C_nM.data), psit_nR_cpu.data, self.q)
        psit_nR = psit_nR_cpu.to_xp(xp)

        wfs = PWFDWaveFunctions.from_wfs(self, psit_nR)
        if self.has_eigs:
            wfs.eig_n = self.eig_n.copy()
        return wfs

    def collect_bands(self,
                      n1: int = 0,
                      n2: int = 0) -> LCAOWaveFunctions | None:
        n2 = n2 or self.nbands
        if self.band_comm.size > 1:
            C_sub = self._gather_band_coefficients(n1, n2)
            if self.band_comm.rank != 0:
                return None
            C_data = (C_sub.copy() if self.xp is np
                      else self.xp.asarray(C_sub))
            db_comm = self.domain_comm
            S_MM = None
            T_MM = None
        else:
            C_data = self.C_nM.data[n1:n2].copy()
            db_comm = self.domain_band_comm
            S_MM = self.S_MM
            T_MM = self.T_MM
        wfs = LCAOWaveFunctions(
            setups=self.setups,
            tci_derivatives=self.tci_derivatives,
            basis=self.basis,
            C_nM=Matrix(n2 - n1,
                        self.C_nM.shape[1],
                        data=C_data,
                        xp=self.xp),
            S_MM=S_MM,
            T_MM=T_MM,
            P_aMi=self.P_aMi,
            relpos_ac=self.relpos_ac,
            atomdist=self.atomdist,
            domain_band_comm=db_comm,
            kpt_c=self.kpt_c,
            spin=self.spin,
            q=self.q,
            k=self.k,
            weight=self.weight,
            ncomponents=self.ncomponents)
        wfs.eig_n = self.eig_n[n1:n2]
        wfs._occ_n = self.occ_n[n1:n2]
        return wfs

    def collect_bands_and_domain(self,
                                 n1: int = 0,
                                 n2: int = 0) -> LCAOWaveFunctions | None:
        """Collect range of bands to master of band and domain comms."""
        wfs = self.collect_bands(n1, n2)
        if wfs is None or self.domain_comm.size == 1:
            return wfs
        P_ani_full = wfs.P_ani.gather()
        atomdist = self.atomdist.gather()
        if self.domain_comm.rank == 0:
            wfs1 = LCAOWaveFunctions(
                setups=wfs.setups,
                tci_derivatives=wfs.tci_derivatives,
                basis=wfs.basis,
                C_nM=wfs.C_nM,
                S_MM=None,
                T_MM=None,
                P_aMi=wfs.P_aMi,
                relpos_ac=wfs.relpos_ac,
                atomdist=atomdist,
                domain_band_comm=serial_comm,
                kpt_c=wfs.kpt_c,
                spin=wfs.spin,
                q=wfs.q,
                k=wfs.k,
                weight=wfs.weight,
                ncomponents=wfs.ncomponents)
            wfs1.eig_n = wfs.eig_n
            wfs1._occ_n = wfs._occ_n
            wfs1._P_ani = P_ani_full
            return wfs1
        return None

    def force_contribution(self, potential: Potential) -> Array2D:
        from gpaw.new.lcao.forces import add_force_contributions
        F_av = np.zeros_like(self.relpos_ac, order='C')
        add_force_contributions(self, potential, F_av)
        self.domain_band_comm.sum(F_av)
        return self.xp.asarray(F_av)

    def copy(self) -> LCAOWaveFunctions:
        wfs = LCAOWaveFunctions(setups=self.setups,
                                tci_derivatives=self.tci_derivatives,
                                basis=self.basis,
                                C_nM=self.C_nM.copy(),  # Copy buffer
                                S_MM=self.S_MM,
                                T_MM=self.T_MM,
                                P_aMi=self.P_aMi,
                                relpos_ac=self.relpos_ac,
                                atomdist=self.atomdist,
                                domain_band_comm=self.domain_band_comm,
                                kpt_c=self.kpt_c,
                                spin=self.spin,
                                q=self.q,
                                k=self.k,
                                weight=self.weight,
                                ncomponents=self.ncomponents)
        wfs.eig_n = self.eig_n
        wfs._occ_n = self._occ_n
        return wfs

    def send(self, rank, comm):
        P_data = None if self._P_ani is None else as_np(self._P_ani.data)
        stuff = (self.kpt_c,
                 as_np(self.C_nM.data),
                 self.spin,
                 self.q,
                 self.k,
                 self.eig_n,
                 self._occ_n,
                 self.weight,
                 self.ncomponents,
                 P_data)
        send(stuff, rank, comm)

    def receive(self, rank, comm):
        (kpt_c, data, spin, q, k,
         eig_n, occ_n, weight, ncomponents, P_data) = receive(rank, comm)
        atomdist = self.atomdist.gather()
        wfs = LCAOWaveFunctions(setups=self.setups,
                                tci_derivatives=self.tci_derivatives,
                                basis=self.basis,
                                C_nM=Matrix(*data.shape, data=self.xp.asarray(
                                    data)),
                                S_MM=None,
                                T_MM=None,
                                P_aMi=None,
                                relpos_ac=self.relpos_ac,
                                atomdist=atomdist,
                                kpt_c=kpt_c,
                                spin=spin,
                                q=q,
                                k=k,
                                weight=weight,
                                ncomponents=ncomponents)
        wfs.eig_n = eig_n
        wfs._occ_n = occ_n
        if P_data is not None:
            layout = AtomArraysLayout(
                [setup.ni for setup in self.setups],
                atomdist=atomdist,
                dtype=self.dtype,
                xp=self.xp)
            P_ani = layout.empty(P_data.shape[:-1])
            P_ani.data[:] = self.xp.asarray(P_data)
            wfs._P_ani = P_ani
        return wfs

    def _redist_C_nM_for_bands(self, n1: int, n2: int, xp=np):
        M_tot = self.C_nM.shape[1]
        if self.band_comm.size == 1:
            n_src_end = min(n2, self.nbands)
            if n_src_end <= n1:
                return xp.empty((0, M_tot), dtype=self.dtype)
            if xp is np:
                return np.ascontiguousarray(
                    as_np(self.C_nM.data[n1:n_src_end]))
            return xp.ascontiguousarray(
                xp.asarray(self.C_nM.data[n1:n_src_end]))
        if n1 == 0 and n2 == self.nbands:
            if xp is np:
                return np.ascontiguousarray(as_np(self.C_nM.data))
            return xp.ascontiguousarray(xp.asarray(self.C_nM.data))
        nb_out = n2 - n1
        C_full = self.C_nM.gather()
        if self.band_comm.rank == 0:
            C_tmp = Matrix(nb_out, M_tot, dtype=self.dtype, xp=np)
            C_tmp.data[:] = 0.0
            n_src_end = min(n2, self.nbands)
            if n_src_end > n1:
                C_src = as_np(C_full.data)
                C_tmp.data[:n_src_end - n1] = C_src[n1:n_src_end]
        else:
            C_tmp = None
        C_dst = Matrix(nb_out, M_tot, dtype=self.dtype,
                       dist=(self.band_comm, self.band_comm.size, 1), xp=np)
        C_dst.scatter_from(C_tmp)
        r1, r2 = C_dst.dist.my_row_range()
        n_src_total = max(0, min(n2, self.nbands) - n1)
        valid = max(0, min(n_src_total - r1, r2 - r1))
        out = np.ascontiguousarray(C_dst.data[:valid])
        return out if xp is np else xp.asarray(out)

    def to_pw_expansion(self, nbands, pw):
        """Evaluate wave-functions in real-space, then FFT to plane-waves."""
        grid = self.basis.grid.new(kpt=self.kpt_c, dtype=self.dtype)
        pw = pw.new(kpt=self.kpt_c)
        use_gpu = (
            self.xp is not np and not cupy_is_fake and
            hasattr(self.basis, '_can_use_gpu_lcao_to_grid') and
            self.basis._can_use_gpu_lcao_to_grid())
        work_xp = self.xp if use_gpu else np

        apply_emikr = (np.issubdtype(self.dtype, np.complexfloating) and
                       bool(np.any(self.kpt_c)))
        if apply_emikr:
            emikr_R = work_xp.asarray(grid.eikr(-self.kpt_c))

        has_zerobc = bool(grid.zerobc_c.any())
        pbc_grid = grid.new(zerobc=False) if has_zerobc else grid
        fft_grid = (pbc_grid.new(dtype=pw.dtype)
                    if pbc_grid.dtype != pw.dtype else pbc_grid)
        fft_plan = (fft_grid.fft_plans(xp=work_xp)
                    if (fft_grid.comm.size == 1 and fft_grid.comm.rank == 0)
                    else None)

        C_loc = self._redist_C_nM_for_bands(0, nbands, xp=work_xp)
        mynbands, M = C_loc.shape
        need_copy_buf = has_zerobc or (grid.dtype != pw.dtype)
        max_local_pts = 1
        for d_p in grid.decomp_cp:
            max_local_pts *= (int(np.max(np.diff(d_p)))
                              if len(d_p) > 1 else 0)
        band_bytes = max_local_pts * np.dtype(self.dtype).itemsize
        if need_copy_buf:
            max_fft_pts = 1
            for d_p in fft_grid.decomp_cp:
                max_fft_pts *= (int(np.max(np.diff(d_p)))
                                if len(d_p) > 1 else 0)
            band_bytes += max_fft_pts * np.dtype(fft_grid.dtype).itemsize
        b_cap = max(1, min(128, (64 * 1024 * 1024) // max(1, band_bytes)))

        if self.ncomponents < 4:
            psit_nG = pw.empty(nbands, self.band_comm, xp=work_xp)
            assert mynbands <= psit_nG.data.shape[0]

            B = max(min(mynbands, b_cap), 1)
            psit_bR = grid.empty(B, xp=work_xp)

            if need_copy_buf:
                pbc_bR = fft_grid.empty(B, xp=work_xp)
                if has_zerobc:
                    pbc_bR.data[:] = 0.0
                *_, gi, gj, gk = psit_bR.data.shape

            for n1 in range(0, mynbands, B):
                n2 = min(n1 + B, mynbands)
                nb = n2 - n1
                psit_cur = psit_bR[:nb] if nb < B else psit_bR
                C_bM = C_loc[n1:n2]
                psit_cur.data[:] = 0.0
                self.basis.lcao_to_grid(C_bM, psit_cur.data, self.q,
                                        block_size=nb)
                if apply_emikr:
                    psit_cur.data *= emikr_R
                if need_copy_buf:
                    pbc_cur = pbc_bR[:nb] if nb < B else pbc_bR
                    if has_zerobc:
                        pbc_cur.data[..., -gi:, -gj:, -gk:] = psit_cur.data
                    else:
                        pbc_cur.data[:] = psit_cur.data
                    pbc_cur.fft(plan=fft_plan, out=psit_nG[n1:n2])
                else:
                    psit_cur.fft(plan=fft_plan, out=psit_nG[n1:n2])
            return psit_nG if psit_nG.xp is self.xp else psit_nG.to_xp(self.xp)

        psit_nsG = pw.empty((nbands, 2), self.band_comm, xp=work_xp)
        B = max(min(mynbands, max(1, b_cap // 2)), 1)
        psit_bsR = grid.empty((B, 2), xp=work_xp)
        need_copy_buf = has_zerobc or (grid.dtype != pw.dtype)
        if need_copy_buf:
            pbc_bsR = fft_grid.empty((B, 2), xp=work_xp)
            if has_zerobc:
                pbc_bsR.data[:] = 0.0
            *_, gi, gj, gk = psit_bsR.data.shape
        else:
            pbc_bsR = None
        C_nsM = C_loc.reshape((mynbands, 2, M // 2))
        for n1 in range(0, mynbands, B):
            n2 = min(n1 + B, mynbands)
            nb = n2 - n1
            psit_cur = psit_bsR[:nb] if nb < B else psit_bsR
            psit_cur.data[:] = 0.0
            self.basis.lcao_to_grid(
                work_xp.ascontiguousarray(C_nsM[n1:n2]),
                psit_cur.data, self.q, block_size=2 * nb)
            if apply_emikr:
                psit_cur.data *= emikr_R
            if pbc_bsR is not None:
                pbc_cur = pbc_bsR[:nb] if nb < B else pbc_bsR
                if has_zerobc:
                    pbc_cur.data[..., -gi:, -gj:, -gk:] = psit_cur.data
                else:
                    pbc_cur.data[:] = psit_cur.data
                pbc_cur.fft(plan=fft_plan, out=psit_nsG[n1:n2])
            else:
                psit_cur.fft(plan=fft_plan, out=psit_nsG[n1:n2])
        return (psit_nsG if psit_nsG.xp is self.xp
                else psit_nsG.to_xp(self.xp))

    def to_uniform_grid(self, n1, n2):
        nbands = n2 - n1
        grid = self.basis.grid.new(kpt=self.kpt_c, dtype=self.dtype)
        use_gpu = (
            self.xp is not np and not cupy_is_fake and
            hasattr(self.basis, '_can_use_gpu_lcao_to_grid') and
            self.basis._can_use_gpu_lcao_to_grid())
        work_xp = self.xp if use_gpu else np
        C_loc = self._redist_C_nM_for_bands(n1, n2, xp=work_xp)
        if self.ncomponents == 4:
            psit_nR = grid.zeros((nbands, 2), self.band_comm, xp=work_xp)
            if len(C_loc) > 0:
                nb_loc, M2 = C_loc.shape
                out_view = psit_nR.data[:nb_loc].reshape(
                    (2 * nb_loc, *psit_nR.data.shape[2:]))
                self.basis.lcao_to_grid(
                    work_xp.ascontiguousarray(
                        C_loc.reshape((2 * nb_loc, M2 // 2))),
                    out_view, self.q)
            return psit_nR if psit_nR.xp is self.xp else psit_nR.to_xp(self.xp)
        psit_nR = grid.zeros(nbands, self.band_comm, xp=work_xp)
        if len(C_loc) > 0:
            self.basis.lcao_to_grid(
                C_loc, psit_nR.data[:len(C_loc)], self.q)
        return psit_nR if psit_nR.xp is self.xp else psit_nR.to_xp(self.xp)
