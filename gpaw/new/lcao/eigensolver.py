import numpy as np
from scipy.linalg import blas as sblas

from gpaw.core.matrix import Matrix, MatrixWithNoData, suggest_blocking
from gpaw.gpu import as_np
from gpaw.new.calculation import DFT
from gpaw.new.eigensolver import Eigensolver, calculate_weights
from gpaw.new.energies import DFTEnergies
from gpaw.new.lcao.hamiltonian import (
    HamiltonianMatrixCalculator, LCAOHamiltonian)
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.utilities.elpa import LibElpa


def _nc_transform_block_cpu(L_c: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute L @ B @ L^H for C-contiguous lower-triangular L and square B."""
    B_c = np.ascontiguousarray(B)
    # Row-major B <- L @ B via col-major B.T <- B.T @ L.T
    sblas.ztrmm(1.0, L_c.T, B_c.T, side=1, lower=0, trans_a=0, overwrite_b=1)
    # Row-major B <- B @ L^H via col-major B.T <- L* @ B.T
    sblas.ztrmm(1.0, L_c.T, B_c.T, side=0, lower=0, trans_a=2, overwrite_b=1)
    return B_c


def _nc_backtransform_cpu(
    L_c: np.ndarray, C_tilde_NM: np.ndarray
) -> np.ndarray:
    """Compute C_nM = C_tilde @ L* (equivalently C_Mn = L^H @ C_tilde^T)."""
    W = np.ascontiguousarray(C_tilde_NM.T)  # (M, N) C-contiguous
    sblas.ztrmm(1.0, L_c.T, W.T, side=1, lower=0, trans_a=2, overwrite_b=1)
    return W.T


class LCAOEigensolver(Eigensolver):
    def __init__(self,
                 basis,
                 converge_bands='occupied'):
        self.basis = basis
        self.converge_bands = converge_bands

    def iterate(self,
                ibzwfs,
                density,
                potential,
                hamiltonian,
                pot_calc=None,
                energies=None) -> tuple[float, float, DFTEnergies]:
        if isinstance(hamiltonian, LCAOHamiltonian):
            matrix_calculator = (
                hamiltonian.create_hamiltonian_matrix_calculator(
                    potential, kpt_comm=ibzwfs.kpt_comm))
        else:
            matrix_calculator = (
                hamiltonian.create_hamiltonian_matrix_calculator(potential))

        weight_un = calculate_weights(self.converge_bands, ibzwfs)
        eig_error = 0.0
        for wfs, weight_n in zip(ibzwfs, weight_un):
            _, temp_eig_error = \
                self.iterate_kpt(wfs, weight_n, self.iterate1,
                                 matrix_calculator=matrix_calculator)
            if eig_error < temp_eig_error:
                eig_error = temp_eig_error

        eig_error = ibzwfs.kpt_band_comm.max_scalar(eig_error)
        return eig_error, 0.0, energies

    def iterate1(self,
                 wfs: LCAOWaveFunctions,
                 weight_n: np.ndarray,  # XXX: Unused
                 matrix_calculator: HamiltonianMatrixCalculator):
        H_MM = matrix_calculator.calculate_matrix(wfs)
        if (wfs.ncomponents == 4 and wfs.band_comm.size == 1 and
                wfs.S_MM is not None and
                H_MM.shape[0] == 2 * wfs.S_MM.shape[0] and
                wfs.S_MM.shape[0] > 0 and wfs.nbands > 0):
            self._iterate1_noncollinear_spatial(wfs, H_MM)
            return
        L_MM = wfs.L_MM
        comm = L_MM.dist.comm
        if H_MM.dist.comm.size == comm.size:
            eig_M = H_MM.eighl(L_MM, wfs.domain_comm, n_vecs=wfs.nbands)
        else:
            M, M = H_MM.shape
            N = wfs.nbands
            # New view into H_MM:
            H1_MM = L_MM.new(
                dist=(comm,
                      wfs.band_comm.size, wfs.domain_comm.size,
                      H_MM.dist.br, M),
                data=H_MM.data if wfs.domain_comm.rank == 0 else None)
            H2_MM = L_MM.new()
            H1_MM.redist(H2_MM)  # distribute to L_MM layout
            eig_M = H2_MM.eighl(L_MM, n_vecs=N)
            H2_MM.redist(H1_MM)
            if wfs.domain_comm.size > 1 and H_MM.data.shape[0] > 0:
                if 0 < N < M and H_MM.dist.columns == 1:
                    if wfs.domain_comm.rank == 0:
                        buf = wfs.xp.ascontiguousarray(H_MM.data[:, :N])
                    else:
                        buf = wfs.xp.empty(
                            (H_MM.data.shape[0], N), dtype=H_MM.dtype)
                    wfs.domain_comm.broadcast(buf, 0)
                    if wfs.domain_comm.rank != 0:
                        H_MM.data[:, :N] = buf
                elif N > 0:
                    if H_MM.data.flags.c_contiguous:
                        wfs.domain_comm.broadcast(H_MM.data, 0)
                    else:
                        buf = wfs.xp.ascontiguousarray(H_MM.data)
                        wfs.domain_comm.broadcast(buf, 0)
                        if wfs.domain_comm.rank != 0:
                            H_MM.data[:] = buf
        C_Mn = H_MM  # rename (H_MM now contains the eigenvectors)
        assert len(eig_M) >= wfs.nbands
        N = wfs.nbands
        wfs.eig_n = as_np(eig_M[:N])
        comm = C_Mn.dist.comm
        if isinstance(wfs.C_nM, MatrixWithNoData):
            wfs.C_nM = wfs.C_nM.create()
        if comm.size == 1:
            wfs.C_nM.data[:] = C_Mn.data.T[:N]
        elif (C_Mn.dist.simple and wfs.C_nM.dist.simple and
              C_Mn.dist.comm is wfs.C_nM.dist.comm and
              C_Mn.shape[0] > 0 and
              C_Mn.dist.columns == 1 and wfs.C_nM.dist.columns == 1 and
              C_Mn.dist.rows == comm.size and wfs.C_nM.dist.rows == comm.size):
            P = comm.size
            M_tot = C_Mn.shape[0]
            xp = wfs.xp
            m1_my, m2_my = C_Mn.dist.my_row_range()
            n1_my, n2_my = wfs.C_nM.dist.my_row_range()
            myM = m2_my - m1_my
            myN = n2_my - n1_my
            bm = C_Mn.dist.br
            bn = wfs.C_nM.dist.br

            sbuf = xp.ascontiguousarray(C_Mn.data[:, :N].T).ravel()
            rbuf = xp.empty(myN * M_tot, dtype=C_Mn.dtype)

            scounts = np.empty(P, dtype=int)
            sdispls = np.empty(P, dtype=int)
            rcounts = np.empty(P, dtype=int)
            rdispls = np.empty(P, dtype=int)
            for q in range(P):
                nq1 = min(q * bn, N)
                nq2 = min(nq1 + bn, N)
                mq1 = min(q * bm, M_tot)
                mq2 = min(mq1 + bm, M_tot)
                scounts[q] = (nq2 - nq1) * myM
                sdispls[q] = nq1 * myM
                rcounts[q] = myN * (mq2 - mq1)
                rdispls[q] = myN * mq1

            comm.alltoallv(sbuf, scounts, sdispls, rbuf, rcounts, rdispls)
            if myN > 0:
                for q in range(P):
                    mq1 = min(q * bm, M_tot)
                    mq2 = min(mq1 + bm, M_tot)
                    cnt_m = mq2 - mq1
                    if cnt_m > 0:
                        wfs.C_nM.data[:, mq1:mq2] = rbuf[
                            rdispls[q]:rdispls[q] + rcounts[q]].reshape(
                                (myN, cnt_m))
        else:
            C_Mn = C_Mn.gather(broadcast=True)
            n1, n2 = wfs.C_nM.dist.my_row_range()
            wfs.C_nM.data[:] = C_Mn.data.T[n1:n2]

        # Make sure wfs.C_nM and (lazy) wfs.P_ani are in sync:
        wfs._P_ani = None

    def _iterate1_noncollinear_spatial(self,
                                       wfs: LCAOWaveFunctions,
                                       H_MM: Matrix) -> None:
        """Solve non-collinear generalized eigenproblem using spatial L_M.

        Exploits the block-diagonal overlap factor diag(L_M, L_M) to perform
        L H L^H on the three unique M x M spin blocks (2.67x fewer FLOPs than
        dense 2M x 2M triangular multiplies) and back-transforms the two
        M x nbands eigenvector blocks independently.
        """
        M = wfs.S_MM.shape[0]
        N = wfs.nbands
        L_M = wfs.L_spatial_MM
        dc = wfs.domain_comm

        if isinstance(wfs.C_nM, MatrixWithNoData):
            wfs.C_nM = wfs.C_nM.create()

        if wfs.xp is np and H_MM.dtype == np.complex128:
            L_c = None
            if dc.rank == 0:
                L_c = np.ascontiguousarray(L_M.data, dtype=np.complex128)
                H_data = H_MM.data
                H00_t = _nc_transform_block_cpu(L_c, H_data[:M, :M])
                H11_t = _nc_transform_block_cpu(L_c, H_data[M:, M:])
                H10_t = _nc_transform_block_cpu(L_c, H_data[M:, :M])
                H_data[:M, :M] = H00_t
                H_data[M:, M:] = H11_t
                H_data[M:, :M] = H10_t
                H_data[:M, M:] = H10_t.T.conj()

            use_elpa = False
            if dc.size > 1 and LibElpa.have_elpa() and 2 * M >= 512:
                r, c, b = suggest_blocking(2 * M, dc.size)
                if r == c and r * c == dc.size:
                    use_elpa = True

            if use_elpa:
                H_dist = Matrix(
                    2 * M, 2 * M, dtype=complex,
                    dist=(dc, 1, dc.size, 2 * M, 2 * M),
                    data=H_MM.data if dc.rank == 0 else None)
                eig_M = H_dist.eigh(scalapack=(dc, r, c, b), limit=N)
            else:
                if dc.rank == 0:
                    eig_M = H_MM.eigh(limit=N)
                else:
                    eig_M = np.empty(N, dtype=float)
                if dc.size > 1:
                    dc.broadcast(eig_M, 0)

            if dc.rank == 0:
                wfs.C_nM.data[:, :M] = _nc_backtransform_cpu(
                    L_c, H_MM.data[:N, :M])
                wfs.C_nM.data[:, M:] = _nc_backtransform_cpu(
                    L_c, H_MM.data[:N, M:])
            if dc.size > 1:
                dc.broadcast(wfs.C_nM.data, 0)
            wfs.eig_n = as_np(eig_M[:N])
            wfs._P_ani = None
            return

        # GPU (or non-complex128) spatial-L block transform
        if dc.rank == 0:
            L_data = (L_M.data if L_M.data.dtype == H_MM.dtype
                      else L_M.data.astype(H_MM.dtype))
            LH = L_data.T.conj()
            H_data = H_MM.data
            H00_t = L_data @ H_data[:M, :M] @ LH
            H11_t = L_data @ H_data[M:, M:] @ LH
            H10_t = L_data @ H_data[M:, :M] @ LH
            H_data[:M, :M] = H00_t
            H_data[M:, M:] = H11_t
            H_data[M:, :M] = H10_t
            H_data[:M, M:] = H10_t.T.conj()
            eig_M = H_MM.eigh(limit=N)
            L_conj = L_data.conj()
            wfs.C_nM.data[:, :M] = H_data[:N, :M] @ L_conj
            wfs.C_nM.data[:, M:] = H_data[:N, M:] @ L_conj
        else:
            eig_M = wfs.xp.empty(N, dtype=float)
        if dc.size > 1:
            dc.broadcast(eig_M, 0)
            dc.broadcast(wfs.C_nM.data, 0)
        wfs.eig_n = as_np(eig_M[:N])
        wfs._P_ani = None


def make_sure_we_have_lcao_coefs(dft: DFT) -> None:
    """Calculate C_nM if not already there."""
    needs_coefs = any(
        isinstance(wfs.C_nM, MatrixWithNoData) for wfs in dft.ibzwfs)
    if dft.ibzwfs.kpt_comm.size > 1:
        needs_coefs = (
            dft.ibzwfs.kpt_comm.max_scalar(int(needs_coefs)) > 0)
    if not needs_coefs:
        return
    hamiltonian = dft.scf_loop.hamiltonian
    if isinstance(hamiltonian, LCAOHamiltonian):
        matrix_calculator = hamiltonian.create_hamiltonian_matrix_calculator(
            dft.potential, kpt_comm=dft.ibzwfs.kpt_comm)
    else:
        matrix_calculator = hamiltonian.create_hamiltonian_matrix_calculator(
            dft.potential)
    for wfs in dft.ibzwfs:
        assert isinstance(wfs, LCAOWaveFunctions)
        dft.scf_loop.eigensolver.iterate1(wfs, None, matrix_calculator)
