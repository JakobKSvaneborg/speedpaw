import math

import numpy as np
from scipy.linalg import blas as sblas

import gpaw.cgpaw as cgpaw
from gpaw.core.matrix import (
    Matrix, MatrixWithNoData, eigh_parallel, suggest_blocking)
from gpaw.gpu import as_np
from gpaw.new.calculation import DFT
from gpaw.new.eigensolver import Eigensolver, calculate_weights
from gpaw.new.energies import DFTEnergies
from gpaw.new.lcao.hamiltonian import (
    CollinearHamiltonianMatrixCalculator, HamiltonianMatrixCalculator,
    LCAOHamiltonian)
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.utilities import compiled_with_sl
from gpaw.utilities.elpa import LibElpa

_MAX_SUBCOMM_CACHE = 8
_SUBCOMM_CACHE: list[tuple[object, dict[int, object]]] = []


def _get_subcomm(comm, n: int, cache: list | None = None):
    """Return cached sub-communicator for ranks [0, n) of comm."""
    if n == comm.size:
        return comm
    store = _SUBCOMM_CACHE if cache is None else cache
    sub_map = None
    for c_obj, c_map in store:
        if c_obj is comm:
            sub_map = c_map
            break
    if sub_map is not None and n in sub_map:
        return sub_map[n]
    subcomm = comm.new_communicator(np.arange(n))
    if sub_map is None:
        if cache is not None or len(store) < _MAX_SUBCOMM_CACHE:
            store.append((comm, {n: subcomm}))
    else:
        sub_map[n] = subcomm
    return subcomm


def _choose_nc_eigh_strategy(
    M2: int,
    N: int,
    comm_size: int,
    has_sl: bool,
    has_elpa: bool,
    has_mr3: bool,
    *,
    min_size_elpa: int = 256,
    min_size_sl: int = 384,
) -> tuple[str, int, int, int]:
    """Select serial, square-ELPA, or rectangular-ScaLAPACK non-collinear
    eigensolve strategy for a 2M x 2M complex128 Hermitian matrix."""
    if comm_size <= 1 or not has_sl or M2 <= 0 or N <= 0:
        return 'serial', 1, 1, 0

    p = math.isqrt(comm_size)
    if has_elpa and p >= 2 and M2 >= max(min_size_elpa, 2 * p * 16):
        r, c, b = suggest_blocking(M2, p * p)
        if r == c and r * c == p * p and M2 >= r * b:
            return 'elpa', r, c, b

    if M2 >= min_size_sl:
        ncores = (comm_size if M2 >= 512
                  else min(comm_size, max(2, (M2 // 96) ** 2)))
        r, c, b = suggest_blocking(M2, ncores)
        if r * c > 1 and M2 >= max(r, c) * b:
            if has_mr3 and 0 < N < M2 and N * 2 <= M2:
                return 'mr3', r, c, b
            return 'dc', r, c, b

    return 'serial', 1, 1, 0


def _solve_nc_distributed(
    comm,
    H_MM: Matrix,
    M2: int,
    N: int,
    mode: str,
    r: int,
    c: int,
    b: int,
    subcomm_cache: list | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Solve standard 2M x 2M complex128 eigenproblem on a 2D BLACS grid
    and redistribute only the retained (N, 2M) eigenvectors back to rank 0.

    Leaves H_MM.data on rank 0 unmodified so callers can fall back to serial
    eigh cleanly if a distributed solver reports an error.
    """
    H_data_root = None
    if comm.rank == 0:
        H_data_root = (H_MM.data if H_MM.data.flags.c_contiguous
                       else np.ascontiguousarray(H_MM.data))

    H_root = Matrix(
        M2, M2, dtype=complex,
        dist=(comm, 1, comm.size, M2, M2),
        data=H_data_root)
    H_2d = Matrix(M2, M2, dtype=complex, dist=(comm, r, c, b, b))
    H_root.redist(H_2d)

    active = comm.rank < r * c
    eig_N = np.empty(N, dtype=float)
    err = 0

    if mode == 'elpa':
        sub_comm = _get_subcomm(comm, r * c, cache=subcomm_cache)
        if active:
            try:
                if sub_comm is comm:
                    H_elpa = H_2d
                else:
                    H_elpa = Matrix(
                        M2, M2, dtype=complex,
                        dist=(sub_comm, r, c, b, b),
                        data=H_2d.data)
                    if H_elpa.dist.shape != H_2d.dist.shape:
                        raise RuntimeError('ELPA subcomm local shape mismatch')
                eigh_parallel(H_elpa, None, eig_N, cc=False, limit=N)
            except Exception:
                err = 1
        if comm.max_scalar(err) != 0:
            return None, None
    else:
        eigs0 = np.empty(M2, dtype=float)
        if mode == 'mr3':
            info = 0
            if active:
                arr = H_2d.data.copy()
                np.negative(arr.imag, arr.imag)
                info = cgpaw.scalapack_diagonalize_mr3(
                    arr, H_2d.dist.desc, 'U', N, H_2d.data, eigs0)
            if comm.max_scalar(abs(int(info))) != 0:
                # Fall back to divide-and-conquer using untouched H_root
                H_root.redist(H_2d)
                mode = 'dc'
        if mode == 'dc':
            info = 0
            if active:
                arr = H_2d.data.copy()
                np.negative(arr.imag, arr.imag)
                info = cgpaw.scalapack_diagonalize_dc(
                    arr, H_2d.dist.desc, 'U', H_2d.data, eigs0)
            if comm.max_scalar(abs(int(info))) != 0:
                return None, None
        if comm.rank == 0:
            eig_N[:] = eigs0[:N]

    Z_buf = np.empty((N, M2), dtype=complex) if comm.rank == 0 else None
    Z_root = Matrix(
        N, M2, dtype=complex,
        dist=(comm, 1, comm.size, N, M2),
        data=Z_buf)
    cgpaw.scalapack_redist(
        H_2d.dist.desc, Z_root.dist.desc,
        H_2d.data, Z_root.data,
        M2, N,
        1, 1, 1, 1,
        int(Z_root.dist.desc[1]),
        'G')
    comm.broadcast(eig_N, 0)
    return eig_N, Z_buf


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
        self._nc_subcomms: list[tuple[object, dict[int, object]]] = []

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
        # Row-tiled owner reduction directly into the 1D row-distributed L_MM
        # layout when solving large collinear systems across domain_comm:
        # eliminates rank-0 assembly bottleneck and full M x M redist cycles.
        if (wfs.ncomponents < 4 and wfs.band_comm.size == 1 and
                wfs.domain_comm.size > 1 and wfs.xp is np and
                isinstance(matrix_calculator,
                           CollinearHamiltonianMatrixCalculator) and
                wfs.S_MM is not None and wfs.S_MM.shape[0] >= 512 and
                wfs.nbands > 0):
            L_MM = wfs.L_MM
            dc = wfs.domain_comm
            if (L_MM.dist.simple and L_MM.dist.comm is dc and
                    L_MM.dist.rows == dc.size and L_MM.dist.columns == 1):
                M = L_MM.shape[0]
                N = wfs.nbands
                H2_MM = matrix_calculator.calculate_matrix_distributed(
                    wfs, L_MM.dist)
                eig_M = H2_MM.eighl(L_MM, n_vecs=N)
                assert len(eig_M) >= N
                wfs.eig_n = as_np(eig_M[:N])
                if isinstance(wfs.C_nM, MatrixWithNoData):
                    wfs.C_nM = wfs.C_nM.create()
                P = dc.size
                bm = H2_MM.dist.br
                m1_my, m2_my = H2_MM.dist.my_row_range()
                myM = m2_my - m1_my
                sbuf = (np.ascontiguousarray(H2_MM.data[:, :N]).ravel()
                        if myM > 0 else np.empty(0, dtype=H2_MM.dtype))
                rbuf = np.empty(M * N, dtype=H2_MM.dtype)
                scounts = np.full(P, myM * N, dtype=int)
                sdispls = np.zeros(P, dtype=int)
                rcounts = np.empty(P, dtype=int)
                rdispls = np.empty(P, dtype=int)
                for q in range(P):
                    mq1 = min(q * bm, M)
                    mq2 = min(mq1 + bm, M)
                    rcounts[q] = (mq2 - mq1) * N
                    rdispls[q] = mq1 * N
                dc.alltoallv(sbuf, scounts, sdispls, rbuf, rcounts, rdispls)
                assert wfs.C_nM.dist.comm.size == 1
                wfs.C_nM.data[:] = rbuf.reshape(M, N).T
                wfs._P_ani = None
                return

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

            M2 = 2 * M
            min_override = getattr(self, '_nc_parallel_min_size', None)
            min_elpa = 256 if min_override is None else int(min_override)
            min_sl = 384 if min_override is None else int(min_override)
            mode, r, c, b = _choose_nc_eigh_strategy(
                M2, N, dc.size,
                has_sl=compiled_with_sl(),
                has_elpa=LibElpa.have_elpa(),
                has_mr3=hasattr(cgpaw, 'scalapack_diagonalize_mr3'),
                min_size_elpa=min_elpa,
                min_size_sl=min_sl)

            eig_M = None
            Z_NM = None
            if mode != 'serial':
                eig_M, Z_NM = _solve_nc_distributed(
                    dc, H_MM, M2, N, mode, r, c, b,
                    subcomm_cache=self._nc_subcomms)

            if eig_M is None:
                if dc.rank == 0:
                    eig_M = H_MM.eigh(limit=N)
                    Z_NM = H_MM.data[:N]
                else:
                    eig_M = np.empty(N, dtype=float)
                if dc.size > 1:
                    dc.broadcast(eig_M, 0)

            if dc.rank == 0:
                wfs.C_nM.data[:, :M] = _nc_backtransform_cpu(
                    L_c, Z_NM[:, :M])
                wfs.C_nM.data[:, M:] = _nc_backtransform_cpu(
                    L_c, Z_NM[:, M:])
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
