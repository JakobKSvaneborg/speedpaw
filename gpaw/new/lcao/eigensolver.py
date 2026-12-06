import numpy as np

from gpaw.core.matrix import MatrixWithNoData
from gpaw.gpu import as_np
from gpaw.new.calculation import DFT
from gpaw.new.eigensolver import Eigensolver, calculate_weights
from gpaw.new.energies import DFTEnergies
from gpaw.new.lcao.hamiltonian import (
    HamiltonianMatrixCalculator, LCAOHamiltonian)
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions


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
