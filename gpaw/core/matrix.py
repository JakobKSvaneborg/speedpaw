"""BLACS distributed matrix object."""
from __future__ import annotations

from functools import lru_cache
import threading
from types import ModuleType
from typing import Literal, overload

import numpy as np
import scipy.linalg as sla
import scipy.linalg.blas as sblas

import gpaw.cgpaw as cgpaw
import gpaw.utilities.blas as blas
from gpaw import debug
from gpaw.gpu import XP, cupy_is_fake, gpu_gemm, is_hip
from gpaw.gpu import cupy as cp
from gpaw.gpu.diagonalization import (_NVIDIA_GPU_EIGH_MIN_M,
                                      suggest_diagonalizer)
from gpaw.gpu.diagonalization.diagonalizer import (
    cusolver_eigh_async, cusolver_has_native_subset,
    cusolver_invcholesky_async, cusolver_potrf_checked_async,
    cusolver_syevdx_checked, cusolver_sygvdx_checked)
from gpaw.gpu.mpi import (CuPyMPI, copy_from_host_buffer,
                          copy_to_host_buffer, get_pinned_staging_buffer)
from gpaw.mpi import MPIComm, _Communicator, serial_comm
from gpaw.typing import Array1D, Array2D, ArrayLike1D, ArrayLike2D
from gpaw.utilities import compiled_with_sl
from gpaw.utilities.elpa import LibElpa

HAS_SCALAPACK = compiled_with_sl()

_MULTI_GPU_SCALAPACK_MIN_M = 1024
_MULTI_GPU_SCALAPACK_MIN_RANKS = 4

_SUPPORTED_DTYPES = frozenset((
    np.dtype(np.float32),
    np.dtype(np.float64),
    np.dtype(np.complex64),
    np.dtype(np.complex128),
))


@lru_cache(maxsize=16)
def _tril_mask(xp, n: int):
    return xp.tri(n, k=-1, dtype=bool)


_TRIL_TRIU_CACHE_MAX_N = 512
_PACKED_PINNED_MAX_BYTES = 16 * 1024 * 1024
_packed_pinned_tls = threading.local()


def _get_thread_pinned_staging(shape, dtype, slot: int) -> np.ndarray:
    """Thread-local bounded pinned host staging buffer (zero cross-thread
    aliasing)."""
    dt = np.dtype(dtype)
    count = 1
    for s in shape:
        count *= int(s)
    nbytes = count * dt.itemsize
    if nbytes == 0:
        return np.empty(shape, dtype=dt)
    if nbytes > _PACKED_PINNED_MAX_BYTES:
        return np.empty(shape, dtype=dt)
    slots = getattr(_packed_pinned_tls, 'slots', None)
    if slots is None:
        slots = [[None, None, 0, False], [None, None, 0, False]]
        _packed_pinned_tls.slots = slots
    entry = slots[slot]
    use_pinned = not cupy_is_fake and hasattr(cp, 'cuda')
    if entry[1] is None or entry[2] < nbytes or entry[3] != use_pinned:
        if use_pinned:
            try:
                mem = cp.cuda.alloc_pinned_memory(nbytes)
                raw = np.frombuffer(mem, dtype=np.uint8, count=nbytes)
                entry[:] = [mem, raw, nbytes, True]
            except Exception:
                raw = np.empty(nbytes, dtype=np.uint8)
                entry[:] = [None, raw, nbytes, False]
        else:
            raw = np.empty(nbytes, dtype=np.uint8)
            entry[:] = [None, raw, nbytes, False]
    return entry[1][:nbytes].view(dt).reshape(shape)


@lru_cache(maxsize=64)
def _tril_indices_cpu_cached(n: int):
    return np.tril_indices(n)


def _tril_indices_cpu(n: int):
    if n <= _TRIL_TRIU_CACHE_MAX_N:
        return _tril_indices_cpu_cached(n)
    return np.tril_indices(n)


@lru_cache(maxsize=64)
def _triu_indices_cpu_cached(n: int):
    return np.triu_indices(n, 1)


def _triu_indices_cpu(n: int):
    if n <= _TRIL_TRIU_CACHE_MAX_N:
        return _triu_indices_cpu_cached(n)
    return np.triu_indices(n, 1)


_GPU_TRIL2FULL_REAL = None
_GPU_TRIL2FULL_COMPLEX = None


def _get_gpu_tril2full_kernel(is_complex: bool):
    global _GPU_TRIL2FULL_REAL, _GPU_TRIL2FULL_COMPLEX
    if is_complex:
        if _GPU_TRIL2FULL_COMPLEX is None:
            _GPU_TRIL2FULL_COMPLEX = cp.ElementwiseKernel(
                'int64 M',
                'raw C a',
                'const long long r = i / M;'
                'const long long c = i - r * M;'
                'if (r < c) {'
                '  const C v = a[c * M + r];'
                '  a[i] = C(v.real(), -v.imag());'
                '}',
                'gpaw_tril2full_complex')
        return _GPU_TRIL2FULL_COMPLEX
    if _GPU_TRIL2FULL_REAL is None:
        _GPU_TRIL2FULL_REAL = cp.ElementwiseKernel(
            'int64 M',
            'raw T a',
            'const long long r = i / M;'
            'const long long c = i - r * M;'
            'if (r < c) {'
            '  a[i] = a[c * M + r];'
            '}',
            'gpaw_tril2full_real')
    return _GPU_TRIL2FULL_REAL


_global_blacs_context_store: dict[tuple[_Communicator, int, int], int] = {}


def _unwrap_cpu_comm(comm):
    while isinstance(comm, CuPyMPI):
        comm = comm.comm
    return comm


def suggest_blocking(N: int, ncpus: int) -> tuple[int, int, int]:
    """Suggest blocking of ``NxN`` matrix.

    Returns rows, columns, blocksize tuple.

    >>> suggest_blocking(10, 6)
    (3, 2, 2)
    """

    if ncpus == 1:
        return 1, 1, 0

    nprow = ncpus
    npcol = 1

    # Make npcol and nprow as close to each other as possible
    npcol_try = npcol
    while npcol_try < nprow:
        if ncpus % npcol_try == 0:
            npcol = npcol_try
            nprow = ncpus // npcol
        npcol_try += 1

    assert npcol * nprow == ncpus

    # ScaLAPACK creates trouble if there aren't at least a few whole blocks.
    # Choose block size so that there will always be at least one whole block
    # and at least two blocks in total.
    blocksize = max((N - 2) // max(nprow, npcol), 1)
    # The next commented line would give more whole blocks.
    # blocksize = max(N // max(nprow, npcol) - 2, 1)

    # Use block size that is a power of 2 and at most 64
    blocksize = 2**int(np.log2(blocksize))
    blocksize = max(min(blocksize, 64), 1)

    return nprow, npcol, blocksize


class MatrixWithNoData:
    def __init__(self,
                 M: int,
                 N: int,
                 *,
                 dtype=None,
                 dist: MatrixDistribution | tuple | None = None,
                 xp=np):
        self.shape = (M, N)
        self.dtype = dtype
        self.data = np.empty((0, 0), dtype)
        dist = dist or ()
        if isinstance(dist, tuple):
            kwargs = {key: val for key, val in zip(['comm', 'r', 'c', 'b'],
                                                   dist)}
            dist = create_distribution(M, N, **kwargs)
        self.dist = dist
        self.xp = xp

    def create(self) -> Matrix:
        return Matrix(
            *self.shape, dtype=self.dtype, dist=self.dist, xp=self.xp)


class Matrix(XP):
    def __init__(self,
                 M: int,
                 N: int,
                 *,
                 dtype=None,
                 data: ArrayLike2D | None = None,
                 dist: MatrixDistribution | MPIComm | tuple | None = None,
                 xp=None):
        """Matrix object.

        Parameters
        ----------
        M:
            Rows.
        N:
            Columns.
        dtype:
            Data type (float or complex).
        dist:
            BLACS distribution given as
            (communicator, rows, columns, blocksize)
            tuple.  Default is None meaning no distribution.
        data:
            Numpy ndarray to use for storage.  By default, a new ndarray
            will be allocated.
            """
        self.shape = (M, N)

        if data is None or isinstance(data, (np.ndarray, cp.ndarray)):
            pass
        else:
            data = np.asarray(data)

        if dtype is None:
            if data is None:
                dtype = float
            else:
                dtype = data.dtype
        self.dtype = np.dtype(dtype)
        assert self.dtype in _SUPPORTED_DTYPES, dtype

        self.xp: ModuleType
        if xp is None:
            if data is not None:
                xp = np if isinstance(data, np.ndarray) else cp
            elif isinstance(dist, CuPyDistribution):
                xp = cp
            else:
                xp = np
        super().__init__(xp)

        if isinstance(dist, MatrixDistribution):
            assert self.shape == dist.full_shape
            dist = dist.to_xp(xp)  # make sure xp and dist match
        elif dist is None:
            if self.xp is np:
                dist = NoDistribution(M, N)
            else:
                dist = CuPyDistribution(M, N, serial_comm, 1, 1,
                                        max(1, M), max(1, N))
        elif isinstance(dist, tuple):
            dist = create_distribution(M, N, *dist[:5], xp=self.xp)
        else:
            dist = create_distribution(M, N, dist, xp=self.xp)
        self.dist = dist

        self.data: Array2D
        if data is None:
            self.data = self.xp.empty(dist.shape, self.dtype)
        else:
            assert (data.shape == dist.shape or
                    data.shape[0] == dist.shape[0] == 0), (data.shape,
                                                           dist.shape)
            self.data = data

    def __repr__(self):
        dist = str(self.dist).split('(')[1]
        if self.xp is cp:
            dist = 'xp=cp, ' + dist
        return f'Matrix({self.dtype.name}: {dist}'

    def new(self, dist='inherit', data=None) -> Matrix:
        """Create new matrix of same shape and dtype.

        Default is to use same BLACS distribution.  Use dist to use another
        distribution.
        """
        return Matrix(*self.shape,
                      dtype=self.dtype,
                      dist=self.dist if dist == 'inherit' else dist,
                      data=data,
                      xp=self.xp)

    def copy(self) -> Matrix:
        """Create a copy."""
        M = self.new()
        M.data[:] = self.data
        return M

    def __setitem__(self, item, value):
        assert item == slice(None)
        assert isinstance(value, Matrix)
        self.data[:] = value.data

    def __iadd__(self, other):
        if isinstance(other, Matrix):
            other = other.data
        self.data += other
        return self

    def is_distributed(self) -> bool:
        """True if this matrix has nontrivial BLACS or GPU distribution.
        """
        return self.dist.shape != self.shape

    def multiply(self,
                 other,
                 alpha=1.0,
                 opa='N',
                 opb='N',
                 out=None,
                 data_buffer=None,
                 beta=0.0,
                 symmetric=False) -> Matrix:
        """BLAS matrix-multiplication with other matrix."""
        if not isinstance(other, Matrix):
            other = other.matrix
        A = self
        B = other
        dist = self.dist
        if out is None:
            assert beta == 0.0
            M = A.shape[0] if opa == 'N' else A.shape[1]
            N = B.shape[1] if opb == 'N' else B.shape[0]
            out = Matrix(M, N,
                         dtype=A.dtype,
                         xp=self.xp,
                         dist=dist.comm)
        elif not isinstance(out, Matrix):
            out = out.matrix
        if out.data is other.data:
            # Repeatably call multiply using data_buffer
            assert opa == 'N', 'Not implemented'
            assert opb == 'N', 'Not implemented'
            assert not beta, 'Not implemented'
            assert other.shape[0] == self.shape[0]

            # Assert simple (only row distributed) distributions:
            assert self.shape[1] == self.data.shape[1]
            assert other.shape[1] == other.data.shape[1]
            assert out.shape[1] == out.data.shape[1]

            if data_buffer is None:
                raise ValueError('other is out, and data_buffer is None')

            assert isinstance(data_buffer, other.xp.ndarray)
            dtype = other.data.dtype
            data_buffer = data_buffer.view(dtype)
            if other.data.shape[0] > 0:
                # Obtain buffer size s.t. the maximum number of
                # columns in other.data fits into data_buffer
                buffer_size = min(
                    data_buffer.size // other.data.shape[0],
                    other.data.shape[1])
            else:
                # There is no data in other. Thus buffer_size
                # fits all.
                buffer_size = other.data.shape[1]
            buffer_size = dist.comm.min_scalar(buffer_size)
            max_B = other.data.shape[1]

            if buffer_size >= max_B:
                # No need for sliced multiply
                other_buffer = other.new(
                    data=data_buffer[:other.data.size].reshape(
                        other.data.shape))
                other_buffer.data[:] = other.data
                dist.multiply(alpha, A, opa, other_buffer, opb, beta, out,
                              symmetric=symmetric)
                return out

            # Sliced multiply
            for i in range(0, max_B, buffer_size):
                r_buffer_size = min(max(other.data.shape[1] - i, 0),
                                    buffer_size)
                l_buffer_size = r_buffer_size * other.data.shape[0]
                buffer = Matrix(
                    M=other.shape[0],
                    N=r_buffer_size,
                    data=data_buffer[
                        :l_buffer_size].reshape(
                        (other.data.shape[0], r_buffer_size)),
                    dist=dist.comm,  # .new(M=other.shape[0], N=r_buffer_size),
                    xp=other.xp)
                buffer.data[:] \
                    = other.data[:, i:i + buffer_size]
                out_view = buffer.new(
                    data=out.data[:, i:i + buffer_size])
                dist.multiply(alpha, A, opa, buffer,
                              opb, beta, out_view, symmetric=False)
            return out

        dist.multiply(alpha, A, opa, B, opb, beta, out, symmetric=symmetric)
        return out

    def redist(self, other: Matrix) -> None:
        """Redistribute to other BLACS layout.
        `other` is the output, newly distributed matrix."""
        if self is other:
            return

        d1 = self.dist
        d2 = other.dist
        n1 = d1.rows * d1.columns
        n2 = d2.rows * d2.columns

        if n1 == n2 == 1:
            other.data[:] = self.data
            return

        d1.redist(d2, self.data, other.data)

    @overload
    def gather(self, broadcast: Literal[True] = True) -> Matrix:
        ...

    @overload
    def gather(self, broadcast: Literal[False] = False) -> Matrix | None:
        ...

    def gather(self, broadcast: bool = False) -> Matrix | None:
        """Gather the Matrix on rank zero."""
        comm = self.dist.comm
        if comm.size == 1:
            return self
        if self.dist.all_data_on_rank_zero:
            M = self
        else:
            M = self.new(dist=(comm, 1, 1, *self.shape))
            self.redist(M)
        if comm.rank == 0:
            M = self.new(dist=None, data=M.data)
            if broadcast:
                comm.broadcast(M.data, 0)
            return M
        if broadcast:
            M = self.new(dist=None)
            comm.broadcast(M.data, 0)
            return M
        return None

    def scatter_from(self, other: Matrix | None) -> None:
        """Scatter from rank-0."""
        if other is self:
            return
        M = self.new(dist=(self.dist.comm, 1, 1, *self.shape),
                     data=other.data if other is not None else None)
        M.redist(self)

    @staticmethod
    def scatter(data: Array2D,
                *,
                dist: tuple[_Communicator, int, int, int | None],
                root: int = 0) -> Matrix:
        """Construct a distributed Matrix object by scattering a raw 2D array
        from 'root' rank. The 'dist' argument must specify the communicator
        and wanted distribution in same way as in the Matrix constructor
        Empty 'dist' argument is not allowed!
        """
        assert root == 0
        rows, cols = data.shape
        xp = cp if isinstance(data, cp.ndarray) else np
        matrix = Matrix(rows, cols, dtype=data.dtype, xp=xp, dist=dist)
        # Some acrobatics needed to bypass limitations in Matrix.redist()

        non_distributed_matrix = Matrix(rows, cols, data=data)
        non_distributed_matrix.redist(matrix)
        return matrix

    def inv(self, uplo='L') -> None:
        """Inplace inversion."""
        assert uplo == 'L'
        M, N = self.shape
        assert M == N
        dist = self.dist
        if dist.comm.size == 1:
            self.tril2full()
            self.data[:] = sla.inv(self.data,
                                   overwrite_a=True,
                                   check_finite=debug)
            return
        if int(dist.desc[1]) < 0:
            return
        bc, br = dist.desc[4:6]
        assert bc == br
        info = cgpaw.scalapack_inverse(self.data, dist.desc, 'U')
        if info != 0:
            raise ValueError(f'scalapack_inverse error: {info}')

    def _invcholesky_gpu_async(self):
        """Checked asynchronous in-place GPU inverse Cholesky (serial).

        Returns a 0-d device bool indicating success without syncing to host.
        """
        assert self.xp is cp and self.dist.comm.size == 1
        assert not cupy_is_fake
        M_loc = self.shape[0]
        if M_loc == 0:
            return cp.asarray(True)
        self.tril2full()
        if np.issubdtype(self.dtype, np.complexfloating):
            if self.data.flags.c_contiguous:
                diag_view = self.data.reshape(-1)[::M_loc + 1]
                diag_view[:] = diag_view.real
            else:
                d_idx = cp.arange(M_loc)
                self.data[d_idx, d_idx] = self.data[d_idx, d_idx].real
        return cusolver_invcholesky_async(self.data)

    def _cholesky_local(self) -> None:
        """In-place checked lower-triangular Cholesky on a non-distributed
        matrix: overwrites lower triangle with ``R`` where ``R @ R^H == S``.
        """
        M, N = self.shape
        assert M == N and self.dist.comm.size == 1
        if M == 0:
            return
        if isinstance(self.data, np.ndarray):
            if np.issubdtype(self.dtype, np.complexfloating):
                d = self.data.reshape(-1)[::M + 1]
                d[:] = d.real
            L = sla.cholesky(self.data,
                             lower=True,
                             overwrite_a=True,
                             check_finite=debug)
            if L is not self.data:
                self.data[:] = L
            return

        # GPU (CuPy / cpupy)
        self.tril2full()
        if np.issubdtype(self.dtype, np.complexfloating):
            if self.data.flags.c_contiguous:
                diag_view = self.data.reshape(-1)[::M + 1]
                diag_view[:] = diag_view.real
            else:
                d_idx = cp.arange(M)
                self.data[d_idx, d_idx] = self.data[d_idx, d_idx].real
        if not cupy_is_fake:
            L_nn, ok_dev = cusolver_potrf_checked_async(
                self.data, overwrite_a=True, zero_upper=False)
            if not bool(ok_dev):
                raise np.linalg.LinAlgError(
                    'Matrix is not positive definite or non-finite in '
                    'cholesky')
            if L_nn is not self.data:
                self.data[:] = L_nn
            return
        if not bool(cp.isfinite(self.data).all()):
            raise np.linalg.LinAlgError('Non-finite matrix in cholesky')
        L_nn = cp.linalg.cholesky(self.data)
        if (not bool(cp.isfinite(L_nn).all()) or
                bool((cp.diag(L_nn).real <= 0).any())):
            raise np.linalg.LinAlgError(
                'Matrix is not positive definite in cholesky')
        self.data[:] = L_nn

    def invcholesky(self) -> None:
        """In-place inverse of Cholesky decomposition.

        Calculate a lower triangle matrix `L` where:::

             †
          LSL = 1,

        and `S` is self.  Only the lower part of `S` is used.

        >>> S = Matrix(2, 2, data=[[1.0, np.nan],
        ...                        [0.1, 1.0]])
        >>> S.invcholesky()
        >>> S.data
        array([[ 1.        ,  0.        ],
               [-0.10050378,  1.00503782]])
        """
        M, N = self.shape
        assert M == N
        comm = self.dist.comm
        if (self.xp is cp and
                M >= _MULTI_GPU_SCALAPACK_MIN_M and
                comm.size >= _MULTI_GPU_SCALAPACK_MIN_RANKS and
                HAS_SCALAPACK and
                self.dist.columns == 1 and
                self.dtype in (np.float64, np.complex128)):
            cpu_comm = _unwrap_cpu_comm(comm)
            cpu_dist = create_distribution(
                M, M, cpu_comm,
                self.dist.rows, self.dist.columns,
                self.dist.br, self.dist.bc, xp=np)
            if self.dist.shape == cpu_dist.shape:
                if (self.data.size > 0
                        and cpu_dist.shape[0] * cpu_dist.shape[1] > 0):
                    h_host = get_pinned_staging_buffer(
                        self.data.shape, self.dtype, slot=0)
                    copy_to_host_buffer(self.data, h_host)
                else:
                    h_host = np.empty(cpu_dist.shape, dtype=self.dtype)
                S_cpu = Matrix(M, M, dtype=self.dtype, data=h_host,
                               dist=cpu_dist, xp=np)
                S_cpu.invcholesky()
                if self.data.size > 0 and h_host.size > 0:
                    copy_from_host_buffer(self.data, h_host)
                return

        if (comm.size > 1 and M > 256 and self.xp is np and HAS_SCALAPACK and
                self.dtype in (np.float64, np.complex128)):
            dist = self.dist
            if dist.br == dist.bc and dist.rows * dist.columns > 1:
                info = 0
                if comm.rank < dist.rows * dist.columns:
                    info = cgpaw.scalapack_inverse_cholesky(
                        self.data, dist.desc, 'U')
                err_info = comm.max_scalar(abs(int(info)))
                if err_info != 0:
                    raise RuntimeError(
                        f'scalapack_inverse_cholesky error: {err_info}')
                return
            r, c, b = suggest_blocking(M, comm.size)
            if r * c > 1:
                S = self.new(dist=(comm, r, c, b))
                self.redist(S)
                info = 0
                if comm.rank < r * c:
                    info = cgpaw.scalapack_inverse_cholesky(
                        S.data, S.dist.desc, 'U')
                err_info = comm.max_scalar(abs(int(info)))
                if err_info != 0:
                    raise RuntimeError(
                        f'scalapack_inverse_cholesky error: {err_info}')
                S.redist(self)
                return

        S = self.gather()
        err_flag = 0
        err_obj = None
        # Skip an empty array (fails for SciPy < 1.14)
        if S is not None and S.data.size > 0:
            try:
                if isinstance(S.data, np.ndarray):
                    if debug:
                        S.data[np.triu_indices(S.shape[0], 1)] = 42.0
                    L_nn = sla.cholesky(S.data,
                                        lower=True,
                                        overwrite_a=True,
                                        check_finite=debug)
                    S.data[:] = sla.inv(L_nn,
                                        overwrite_a=True,
                                        check_finite=debug)
                else:
                    if not cupy_is_fake:
                        ok_dev = S._invcholesky_gpu_async()
                        if not bool(ok_dev):
                            raise np.linalg.LinAlgError(
                                'Matrix is not positive definite or '
                                'non-finite in invcholesky')
                    else:
                        S.tril2full()
                        M_loc = S.shape[0]
                        if np.issubdtype(S.dtype, np.complexfloating):
                            if S.data.flags.c_contiguous:
                                diag_view = S.data.reshape(-1)[::M_loc + 1]
                                diag_view[:] = diag_view.real
                            else:
                                d_idx = cp.arange(M_loc)
                                S.data[d_idx, d_idx] = (
                                    S.data[d_idx, d_idx].real)
                        if not bool(cp.isfinite(S.data).all()):
                            raise np.linalg.LinAlgError(
                                'Non-finite matrix in invcholesky')
                        L_nn = cp.linalg.cholesky(S.data)
                        if (not bool(cp.isfinite(L_nn).all()) or
                                bool((cp.diag(L_nn).real <= 0).any())):
                            raise np.linalg.LinAlgError(
                                'Matrix is not positive definite in '
                                'invcholesky')
                        S.data[:] = cp.tril(cp.linalg.inv(L_nn))
                        if not bool(cp.isfinite(S.data).all()):
                            raise np.linalg.LinAlgError(
                                'Non-finite inverse Cholesky factor')
            except Exception as exc:
                if comm.size == 1:
                    raise
                err_flag = 1
                err_obj = exc

        if comm.size > 1 and comm.sum_scalar(err_flag) > 0:
            if err_obj is not None:
                raise err_obj
            raise np.linalg.LinAlgError(
                'Matrix is not positive definite in invcholesky')

        self.scatter_from(S)

    def eigh(self,
             S: Matrix | None = None,
             *,
             cc: bool = False,
             scalapack: tuple[MPIComm, int, int, int] = (serial_comm, 1, 1, 0),
             limit: int | None = None) -> Array1D:
        """Calculate eigenvectors and eigenvalues.

        Matrix must be symmetric/hermitian and stored in lower half.
        If ``S`` is given, solve a generalized eigenvalue problem.

        Parameters
        ----------
        cc: bool
            Complex conjugate matrix before finding eigenvalues.
        scalapack: tuple
            BLACS distribution for ScaLapack to use.  Default is to do serial
            diagonalization.
        limit:
            Number of eigenvector and values to find.  Defaults to all.
        """

        if limit == self.shape[0]:
            limit = None

        if limit:
            eigs = self.xp.empty(limit)
        else:
            eigs = self.xp.empty(self.shape[0])

        slcomm, rows, columns, blocksize = scalapack
        M = self.shape[0]
        if (self.xp is cp and
                M >= _MULTI_GPU_SCALAPACK_MIN_M and
                self.dist.comm.size >= _MULTI_GPU_SCALAPACK_MIN_RANKS and
                HAS_SCALAPACK and
                self.dist.columns == 1 and
                (S is None or S.dist.columns == 1) and
                self.dtype in (np.float64, np.complex128)):
            cpu_comm = _unwrap_cpu_comm(self.dist.comm)
            h_cpu_dist = create_distribution(
                M, M, cpu_comm,
                self.dist.rows, self.dist.columns,
                self.dist.br, self.dist.bc, xp=np)
            s_cpu_dist = (None if S is None else create_distribution(
                M, M, _unwrap_cpu_comm(S.dist.comm),
                S.dist.rows, S.dist.columns,
                S.dist.br, S.dist.bc, xp=np))
            if (self.dist.shape == h_cpu_dist.shape and
                    (S is None or S.dist.shape == s_cpu_dist.shape)):
                if (self.data.size > 0
                        and h_cpu_dist.shape[0] * h_cpu_dist.shape[1] > 0):
                    h_host = get_pinned_staging_buffer(
                        self.data.shape, self.dtype, slot=0)
                    copy_to_host_buffer(self.data, h_host)
                else:
                    h_host = np.empty(h_cpu_dist.shape, dtype=self.dtype)
                H_cpu = Matrix(M, M, dtype=self.dtype, data=h_host,
                               dist=h_cpu_dist, xp=np)
                if S is not None:
                    if (S.data.size > 0
                            and s_cpu_dist.shape[0] * s_cpu_dist.shape[1] > 0):
                        s_host = get_pinned_staging_buffer(
                            S.data.shape, S.dtype, slot=1)
                        copy_to_host_buffer(S.data, s_host)
                    else:
                        s_host = np.empty(s_cpu_dist.shape, dtype=S.dtype)
                    S_cpu = Matrix(M, M, dtype=S.dtype, data=s_host,
                                   dist=s_cpu_dist, xp=np)
                else:
                    S_cpu = None

                if rows * columns > 1:
                    sl_cpu = (_unwrap_cpu_comm(slcomm)
                              if slcomm is not None else cpu_comm)
                    sl_params = (sl_cpu, rows, columns, blocksize)
                else:
                    r, c, b = suggest_blocking(M, cpu_comm.size)
                    sl_params = (cpu_comm, r, c, b)

                eigs_cpu = H_cpu.eigh(
                    S_cpu, cc=cc, scalapack=sl_params, limit=limit)
                if self.data.size > 0 and h_host.size > 0:
                    copy_from_host_buffer(self.data, h_host)
                eigs[:] = cp.asarray(eigs_cpu)
                return eigs

        serial = rows * columns == 1 or self.xp is cp

        if serial:
            H = self.gather()
            if S is not None:
                S = S.gather()
            if H is not None:
                H.dist.eigh_serial(H, S, eigs, cc, limit)
            if self.dist.comm.size > 1:
                self.dist.comm.broadcast(eigs, 0)
            self.scatter_from(H)
            return eigs

        H = self.new(dist=scalapack)
        self.redist(H)
        if S is not None:
            S0 = S
            S = H.new()
            S0.redist(S)

        if slcomm is not None and slcomm.rank < rows * columns:
            eigh_parallel(H, S, eigs, cc, limit)

        if slcomm is not None and slcomm.size > 1:
            slcomm.broadcast(eigs, 0)
        if self.dist.comm is not slcomm and self.dist.comm.size > 1:
            is_sl_root = slcomm is not None and slcomm.rank == 0
            root = int(self.dist.comm.max_scalar(
                self.dist.comm.rank if is_sl_root else -1))
            if root >= 0:
                self.dist.comm.broadcast(eigs, root)

        H.redist(self)
        return eigs

    def eighl(self,
              L: Matrix,
              comm2: MPIComm = serial_comm,
              parallel_size_limit=500,
              n_vecs: int | None = None) -> Array1D:
        """Solve generalized eigenvalue problem.

        With `H` being self, we solve for the eigenvectors `C` and the
        eigenvalues `Λ` (a diagonal matrix):::

          HC = SCΛ,

        where `L` is a lower triangle matrix such that:::

             †
          LSL = 1.

        The solution has these three steps:::

           ~      †   ~~   ~         †~
           H = LHL ,  HC = CΛ,  C = L C.

        Note that `H` must be the full matrix not just half of it!

        """
        M, N = self.shape
        assert M == N
        comm = self.dist.comm
        H = self
        nv = M if n_vecs is None else min(n_vecs, M)
        eig_len = M if n_vecs is None else nv

        if M == 0 or nv <= 0:
            return self.xp.empty(0)

        def _broadcast_eigvecs() -> None:
            if comm2.size <= 1 or H.data.shape[0] == 0:
                return
            if nv < M and self.dist.columns == 1:
                if comm2.rank == 0:
                    buf = H.xp.ascontiguousarray(H.data[:, :nv])
                else:
                    buf = H.xp.empty((H.data.shape[0], nv), dtype=H.dtype)
                comm2.broadcast(buf, 0)
                if comm2.rank != 0:
                    H.data[:, :nv] = buf
            elif H.data.flags.c_contiguous:
                comm2.broadcast(H.data, 0)
            else:
                buf = H.xp.ascontiguousarray(H.data)
                comm2.broadcast(buf, 0)
                if comm2.rank != 0:
                    H.data[:] = buf

        if self.xp is cp and comm.size == 1:
            if comm2.rank == 0:
                eig_n = self.dist.eighl(H, L, n_vecs=n_vecs)
            else:
                eig_n = cp.empty(eig_len)
            if comm2.size > 1:
                comm2.broadcast(eig_n, 0)
            _broadcast_eigvecs()
            return eig_n

        if comm2.rank == 0:
            use_trmm = (
                self.xp is np and
                self.dist.all_data_on_rank_zero and
                L.dist.all_data_on_rank_zero and
                self.dtype in (np.float64, np.complex128))
            if use_trmm:
                if comm.rank == 0:
                    if (H.data.flags.c_contiguous and
                            L.data.flags.c_contiguous):
                        trmm = (sblas.dtrmm if self.dtype == np.float64
                                else sblas.ztrmm)
                        ta = 1 if self.dtype == np.float64 else 2
                        # Row-major H <- L @ H via col-major H.T <- H.T @ L.T
                        trmm(1.0, L.data.T, H.data.T,
                             side=1, lower=0, trans_a=0, overwrite_b=1)
                        # Row-major H <- H @ L^H via col-major H.T <- L* @ H.T
                        trmm(1.0, L.data.T, H.data.T,
                             side=0, lower=0, trans_a=ta, overwrite_b=1)
                    else:
                        H.data[:] = L.data @ H.data @ L.data.T.conj()
                if M > parallel_size_limit and comm.size > 1:
                    r, c, b = suggest_blocking(M, comm.size)
                    if comm.rank == 0 and not H.data.flags.c_contiguous:
                        H_c = H.new(data=np.ascontiguousarray(H.data))
                        eig_n = H_c.eigh(
                            scalapack=(comm, r, c, b),
                            limit=nv if n_vecs is not None else None)
                        H.data[:] = H_c.data
                    else:
                        eig_n = H.eigh(
                            scalapack=(comm, r, c, b),
                            limit=nv if n_vecs is not None else None)
                else:
                    lim = nv if n_vecs is not None else None
                    if comm.rank > 0 and comm.size > 1:
                        eig_n = H.eigh(limit=lim)
                    elif not H.data.flags.c_contiguous:
                        H_c = H.new(data=np.ascontiguousarray(H.data))
                        eig_n = H_c.eigh(limit=lim)
                        if nv < M:
                            H.data[:nv, :] = H_c.data[:nv, :]
                        else:
                            H.data[:] = H_c.data
                    else:
                        eig_n = H.eigh(limit=lim)
                    if n_vecs is not None and len(eig_n) > nv:
                        eig_n = eig_n[:nv]
                if comm.rank == 0 and nv > 0:
                    if (H.data.flags.c_contiguous and
                            L.data.flags.c_contiguous):
                        trmm = (sblas.dtrmm if self.dtype == np.float64
                                else sblas.ztrmm)
                        ta = 1 if self.dtype == np.float64 else 2
                        W = np.ascontiguousarray(H.data[:nv, :].T)
                        trmm(1.0, L.data.T, W.T,
                             side=1, lower=0, trans_a=ta, overwrite_b=1)
                        H.data[:, :nv] = W
                    else:
                        H.data[:, :nv] = L.data.T.conj() @ H.data[:nv, :].T
            else:
                LH = H.new()
                L.multiply(H, out=LH)
                LH.multiply(L, opb='C', out=H)
                if M > parallel_size_limit:
                    r, c, b = suggest_blocking(M, comm.size)
                    eig_n = H.eigh(scalapack=(comm, r, c, b),
                                   limit=nv if n_vecs is not None else None)
                else:
                    eig_n = H.eigh(limit=nv if n_vecs is not None else None)
                    if n_vecs is not None and len(eig_n) > nv:
                        eig_n = eig_n[:nv]
                use_sub_redist = (
                    nv < M and nv > 0 and self.xp is np and HAS_SCALAPACK and
                    self.dtype in (np.float64, np.complex128) and
                    isinstance(H.dist, BLACSDistribution) and
                    isinstance(L.dist, BLACSDistribution) and
                    (L.dist.rows, L.dist.columns) ==
                    (H.dist.rows, H.dist.columns) and
                    L.dist.rows * L.dist.columns == comm.size and
                    int(H.dist.desc[1]) >= 0 and
                    int(L.dist.desc[1]) == int(H.dist.desc[1]))
                if use_sub_redist:
                    b_nv = min(nv, L.dist.br)
                    H_sub = Matrix(
                        nv, M, dtype=H.dtype,
                        dist=(comm, L.dist.rows, L.dist.columns,
                              b_nv, L.dist.br))
                    ctx = int(H.dist.desc[1])
                    cgpaw.scalapack_redist(H.dist.desc, H_sub.dist.desc,
                                           H.data, H_sub.data,
                                           M, nv, 1, 1, 1, 1, ctx, 'G')
                    C_out = Matrix(
                        M, nv, dtype=H.dtype,
                        dist=(comm, L.dist.rows, L.dist.columns,
                              L.dist.bc, b_nv))
                    L.multiply(H_sub, opa='C', opb='T', out=C_out)
                    if (H.dist.columns == 1 and
                            C_out.dist.br == H.dist.br and
                            C_out.dist.bc == nv):
                        H.data[:, :nv] = C_out.data
                    else:
                        cgpaw.scalapack_redist(C_out.dist.desc, H.dist.desc,
                                               C_out.data, H.data,
                                               nv, M, 1, 1, 1, 1, ctx, 'G')
                else:
                    L.multiply(H, opa='C', opb='T', out=LH)
                    H.data[:] = LH.data
        else:
            eig_n = self.xp.empty(eig_len)

        comm2.broadcast(eig_n, 0)
        _broadcast_eigvecs()
        return eig_n

    def complex_conjugate(self) -> None:
        """Inplace complex conjugation."""
        if np.issubdtype(self.dtype, np.complexfloating):
            self.xp.negative(self.data.imag, self.data.imag)

    def add_hermitian_conjugate(self, scale: float = 1.0) -> None:
        """Add hermitian conjugate to myself."""
        if self.dist.comm.size == 1:
            if scale != 1.0:
                self.data *= scale
            self.data += self.data.conj().T
            return
        self.dist.add_hermitian_conjugate(self, scale)

    def tril2full(self) -> None:
        """Fill in upper triangle from lower triangle.

        For a real matrix::

          a ? ?    a b d
          b c ? -> b c e
          d e f    d e f

        For a complex matrix, the complex conjugate of the lower part will
        be inserted into the upper part.
        """
        M, N = self.shape
        assert M == N

        dist = self.dist

        if dist.all_data_on_rank_zero:
            if dist.comm.rank == 0 and M > 0:
                if (self.xp is cp and not cupy_is_fake and
                        self.data.flags.c_contiguous):
                    _get_gpu_tril2full_kernel(
                        np.issubdtype(self.dtype, np.complexfloating))(
                        M, self.data.ravel(), size=M * M)
                    return
                lower = (_tril_mask(self.xp, M) if M <= 1024
                         else self.xp.tri(M, k=-1, dtype=bool))
                if np.issubdtype(self.dtype, np.floating):
                    self.data.T[lower] = self.data[lower]
                else:
                    self.data.T[lower] = self.data[lower].conj()
            return

        if self.xp is cp or not HAS_SCALAPACK:
            a = self.gather()
            if a is not None:
                a.tril2full()
            self.scatter_from(a)
            return

        desc = dist.desc
        if int(desc[1]) < 0:
            return
        cgpaw.scalapack_set(self.data, desc, 0.0, 0.0, 'L', M - 1, M - 1, 2, 1)
        buf = self.data.copy()
        # Set diagonal to zero in the copy:
        cgpaw.scalapack_set(buf, desc, 0.0, 0.0, 'L', M, M, 1, 1)
        # Now transpose tmp_mm adding the result to the original matrix:
        cgpaw.pblas_tran(M, M, 1.0, buf, 1.0, self.data, desc, desc, True)

    def add_to_diagonal(self, d: ArrayLike1D | float) -> None:
        """Add list of numbers or single number to diagonal of matrix."""
        n1, n2 = self.dist.my_row_range()
        M, N = self.shape
        assert M == N
        if n1 == n2:
            return
        if hasattr(d, '__len__') and getattr(d, 'ndim', 1) > 0:
            n_local = n2 - n1
            if len(d) == M and M != n_local:
                d = d[n1:n2]
            elif len(d) != n_local:
                raise ValueError(
                    f'Expected 1D array of length {M} or {n_local}, '
                    f'got {len(d)}')
            if self.xp is not np and not isinstance(d, self.xp.ndarray):
                d = self.xp.asarray(d)
        self.data.ravel()[n1::N + 1] += d

    def to_cpu(self) -> Matrix:
        """Create new matrix object with values transferred from GPU to CPU."""
        return self.to_xp(np)

    def to_xp(self, xp) -> Matrix:
        """Create new matrix object with data on GPU or CPU."""
        if xp is self.xp:
            assert xp is np, 'cp -> cp should not be needed!'
            return self
        if xp is np:
            return self.dist.matrix(data=cp.asnumpy(self.data))
        return self.dist.matrix(data=cp.asarray(self.data))

    def to_dtype(self, dtype) -> Matrix:
        """Convert to new data type."""
        if dtype == self.dtype:
            return self
        return self.dist.matrix(data=self.data.astype(dtype))


def _matrix(M):
    """Dig out Matrix object from wrapper(s)."""
    if isinstance(M, Matrix):
        return M
    return _matrix(M.matrix)


def create_distribution(M: int,
                        N: int,
                        comm: MPIComm | None = None,
                        r: int = -1,
                        c: int = 1,
                        br: int = 0,
                        bc: int = 0,
                        xp=np) -> MatrixDistribution:
    assert not (r == -1 and c == -1)
    assert r == -1 or r > 0
    assert c == -1 or c > 0

    comm = comm or serial_comm

    if r == -1:
        r = comm.size // c
    elif c == -1:
        c = comm.size // r

    if br == 0 and bc == 0:
        br = max(1, (M + r - 1) // r)
        bc = max(1, (N + c - 1) // c)
    elif bc == 0:
        bc = br

    if xp is cp:
        comm = comm or serial_comm
        return CuPyDistribution(M, N, comm, r, c, br, bc)

    if comm.size == 1:
        return NoDistribution(M, N)

    return BLACSDistribution(M, N, comm, r, c, br, bc)


class MatrixDistribution:
    comm: MPIComm
    rows: int
    columns: int
    br: int
    bc: int
    shape: tuple[int, int]
    full_shape: tuple[int, int]
    desc: Array1D
    simple = True
    all_data_on_rank_zero = True

    def matrix(self, dtype=None, data=None):
        return Matrix(*self.full_shape, dtype=dtype, data=data, dist=self)

    def multiply(self, alpha, a, opa, b, opb, beta, c, symmetric):
        raise NotImplementedError

    def eighl(self, H, L):
        raise NotImplementedError

    def new(self, M, N):
        raise NotImplementedError

    def to_xp(self, xp) -> MatrixDistribution:
        raise NotImplementedError

    def my_row_range(self) -> tuple[int, int]:
        """Return indices for range of my rows.

        >>> Matrix(2, 2).dist.my_row_range()
        (0, 2)
        """
        M, N = self.full_shape
        b = (M + self.rows - 1) // self.rows
        ok = (self.rows == self.comm.size and
              self.columns == 1 and
              self.br == b and
              self.bc == N)
        if not ok:
            raise ValueError(f'Can not create slice of distribution: {self}')
        n1 = min(self.comm.rank * b, M)
        n2 = min(n1 + b, M)
        return n1, n2

    def add_hermitian_conjugate(self,
                                a: Matrix,
                                scale: float) -> None:
        raise NotImplementedError

    def eigh_serial(self,
                    H: Matrix,
                    S: Matrix | None,
                    eigs: np.ndarray,
                    cc: bool = False,
                    limit: int | None = None) -> None:
        # Skip an empty array (fails for SciPy < 1.14)
        if H.data.size == 0:
            return

        if cc and np.issubdtype(H.dtype, np.complexfloating):
            np.negative(H.data.imag, H.data.imag)
        if debug:
            H.data[np.triu_indices(H.shape[0], 1)] = 42.0
        if S is None:
            M = H.shape[0]
            if limit is not None and 0 < limit < M:
                is_cplx = np.issubdtype(H.dtype, np.complexfloating)
                # Empirically tuned evr vs evd crossover (evr wins only for
                # sufficiently large matrices & low retained-band fractions):
                use_evr = (
                    (is_cplx and (
                        (M >= 256 and limit * 4 <= M) or
                        (M >= 512 and limit * 2 <= M) or
                        (M >= 768 and limit * 10 <= 7 * M))) or
                    (not is_cplx and M >= 512 and limit * 5 <= M))
                if use_evr:
                    try:
                        eigs[:], evecs = sla.eigh(
                            H.data,
                            lower=True,
                            overwrite_a=False,
                            check_finite=debug,
                            driver='evr',
                            subset_by_index=(0, limit - 1))
                        H.data.T[:, :limit] = evecs
                        return
                    except sla.LinAlgError:
                        pass
                eig_all, evecs_all = sla.eigh(
                    H.data,
                    lower=True,
                    overwrite_a=True,
                    check_finite=debug,
                    driver='evx' if H.data.size == 1 else 'evd')
                eigs[:] = eig_all[:limit]
                H.data.T[:, :limit] = evecs_all[:, :limit]
            else:
                eigs[:], H.data.T[:] = sla.eigh(
                    H.data,
                    lower=True,
                    overwrite_a=True,
                    check_finite=debug,
                    driver='evx' if H.data.size == 1 else 'evd')
        else:
            if debug:
                S.data[np.triu_indices(H.shape[0], 1)] = 42.0
            M_loc = H.shape[0]
            if (limit and limit < M_loc and M_loc >= 64 and
                    limit * 4 <= M_loc):
                eigs[:], evecs = sla.eigh(
                    H.data,
                    S.data,
                    lower=True,
                    overwrite_a=True,
                    overwrite_b=True,
                    check_finite=debug,
                    driver='gvx',
                    subset_by_index=(0, limit - 1))
                H.data.T[:, :limit] = evecs
            else:
                eig_all, evecs_all = sla.eigh(
                    H.data,
                    S.data,
                    lower=True,
                    overwrite_a=True,
                    overwrite_b=True,
                    check_finite=debug,
                    driver='gvx' if M_loc == 1 else 'gvd')
                if limit:
                    eigs[:] = eig_all[:limit]
                    H.data.T[:, :limit] = evecs_all[:, :limit]
                else:
                    eigs[:] = eig_all
                    H.data.T[:] = evecs_all

    def redist(self, other, m1data, m2data):
        if self.all_data_on_rank_zero and other.all_data_on_rank_zero:
            if self.comm.rank == 0:
                m2data[:] = m1data
            return

        if other.all_data_on_rank_zero and self.simple:
            comm = self.comm
            if comm.rank == 0:
                M = self.full_shape[0]
                m = (M + self.rows - 1) // self.rows
                m2data[:m] = m1data
                for r in range(1, self.rows):
                    m1 = min(r * m, M)
                    m2 = min(m1 + m, M)
                    comm.receive(m2data[m1:m2], r * self.columns)
            elif (comm.rank % self.columns == 0 and
                  comm.rank < self.rows * self.columns):
                comm.send(m1data, 0)
            return

        if self.all_data_on_rank_zero and other.simple:
            comm = other.comm
            if comm.rank == 0:
                M = self.full_shape[0]
                m = (M + other.rows - 1) // other.rows
                m2data[:] = m1data[:m]
                for r in range(1, other.rows):
                    m1 = min(r * m, M)
                    m2 = min(m1 + m, M)
                    comm.send(m1data[m1:m2], r * other.columns)
            elif (comm.rank % other.columns == 0 and
                  comm.rank < other.rows * other.columns):
                comm.receive(m2data, 0)
            return

        raise NotImplementedError


class NoDistribution(MatrixDistribution):
    comm = serial_comm
    rows = 1
    columns = 1

    def __init__(self, M: int, N: int):
        self.shape = (M, N)
        self.full_shape = (M, N)
        self.br = M
        self.bc = N

    def __str__(self):
        return 'NoDistribution({}x{})'.format(*self.shape)

    def to_xp(self, xp) -> MatrixDistribution:
        if xp is np:
            return self
        return CuPyDistribution(*self.shape, serial_comm, 1, 1, *self.shape)

    def global_index(self, n):
        return n

    def new(self, M, N):
        return NoDistribution(M, N)

    def multiply(self, alpha, a, opa, b, opb, beta, c, symmetric):
        if symmetric:
            if opa == 'N':
                assert opb == 'C' or opb == 'T' and a.dtype == float
                same_data = (
                    a is b or
                    (a.data.flags.c_contiguous and
                     b.data.flags.c_contiguous and
                     a.data.ctypes.data == b.data.ctypes.data and
                     a.data.shape == b.data.shape and
                     a.data.strides == b.data.strides and
                     a.dtype == b.dtype and
                     (blas.no_c_blas or
                      a.dtype in (np.float64, np.complex128))))
                if same_data:
                    if beta == 1.0 and a.shape[1] == 0:
                        return
                    blas.rk(alpha, a.data, beta, c.data)
                else:
                    if beta == 1.0 and a.shape[1] == 0:
                        return
                    blas.r2k(0.5 * alpha, a.data, b.data, beta, c.data)
            else:
                1 / 0
                assert opa == 'C' and opb == 'N'
                assert a is not b
                blas.r2k(0.5 * alpha, a.data, b.data, beta, c.data, 'n')

        else:
            blas.mmm(alpha, a.data, opa, b.data, opb, beta, c.data)


class BLACSDistribution(MatrixDistribution):
    serial = False

    def __init__(self, M, N, comm, r, c, br, bc):
        self.comm = comm
        self.rows = r
        self.columns = c
        self.full_shape = (M, N)
        self.br = br
        self.bc = bc

        key = (comm, r, c)
        context = _global_blacs_context_store.get(key)
        if context is None:
            if HAS_SCALAPACK:
                context = cgpaw.new_blacs_context(comm.get_c_object(),
                                                  c, r, 'C')
                _global_blacs_context_store[key] = context

        self.simple = (c == 1 and
                       br == (M + r - 1) // r and
                       bc == N)
        self.all_data_on_rank_zero = (br == M and bc == N)

        if context is None:
            i, j = divmod(comm.rank, c)
            m = min((i + 1) * br, M) - min(i * br, M)
            n = min((j + 1) * bc, N) - min(j * bc, N)
        else:
            n, m = cgpaw.get_blacs_local_shape(context, N, M, bc, br, 0, 0)
        if n < 0 or m < 0:
            n = m = 0
        self.shape = (m, n)
        lld = max(1, n)
        if context is None:
            context = -1
        self.desc = np.array([1, context, N, M, bc, br, 0, 0, lld],
                             np.intc)

    def __str__(self):
        return ('BLACSDistribution(global={}, local={}, blocksize={})'
                .format(*('{}x{}'.format(*shape)
                          for shape in [self.desc[3:1:-1],
                                        self.shape,
                                        self.desc[5:3:-1]])))

    def global_index(self, myi):
        return self.comm.rank * int(self.desc[5]) + myi

    def new(self, M, N):
        return BLACSDistribution(M, N,
                                 self.comm,
                                 self.rows, self.columns,
                                 self.br, self.bc)

    def multiply(self, alpha, a, opa, b, opb, beta, c, symmetric):
        if self.comm.size > 1:
            ok = a.dist.simple and b.dist.simple and c.dist.simple
            if ok:
                # Special cases that don't need scalapack - most likely also
                # faster:
                if opa == 'N' and opb == 'N':
                    return mmm_nn(a, b, c, alpha, beta, blas.mmm)
                if opa == 'N' and opb == 'C':
                    if symmetric:
                        if beta == 1.0:
                            return mmm_nc_sym(a, b, c, alpha, blas.mmm)
                    else:
                        return mmm_nc(a, b, c, alpha, beta, blas.mmm)

        if int(c.dist.desc[1]) < 0:
            return c
        if symmetric:
            assert opa == 'N'
            assert opb == 'C' or opb == 'T' and a.dtype == float
            N, K = a.shape
            if a is b:
                cgpaw.pblas_rk(N, K, alpha, a.data,
                               beta, c.data,
                               a.dist.desc, c.dist.desc,
                               'U')
            else:
                cgpaw.pblas_r2k(N, K, 0.5 * alpha, b.data, a.data,
                                beta, c.data,
                                b.dist.desc, a.dist.desc, c.dist.desc,
                                'U')
        else:
            Ka, M = a.shape
            N, Kb = b.shape
            if opa == 'N':
                Ka, M = M, Ka
            if opb == 'N':
                N, Kb = Kb, N
            cgpaw.pblas_gemm(N, M, Ka, alpha, b.data, a.data,
                             beta, c.data,
                             b.dist.desc, a.dist.desc, c.dist.desc,
                             opb, opa)
        return c

    def add_hermitian_conjugate(self,
                                a: Matrix,
                                scale: float) -> None:
        if int(self.desc[1]) < 0:
            return
        tmp = a.copy()
        cgpaw.pblas_tran(*self.full_shape, scale, tmp.data, scale, a.data,
                         self.desc, self.desc, True)

    def to_xp(self, xp) -> MatrixDistribution:
        if xp is np:
            return self
        return CuPyDistribution(
            *self.full_shape,
            self.comm, self.rows, self.columns, self.br, self.bc)

    def redist(self, other, m1data, m2data):
        if not HAS_SCALAPACK:
            super().redist(other, m1data, m2data)
            return
        c = self.comm if self.comm.size > other.comm.size else other.comm
        M, N = self.full_shape
        d1 = create_distribution(M, N, c,
                                 self.rows, self.columns, self.br, self.bc)
        d2 = create_distribution(M, N, c,
                                 other.rows, other.columns, other.br, other.bc)
        if d1.rows * d1.columns == c.size:
            ctx = d1.desc[1]
        elif d2.rows * d2.columns == c.size:
            ctx = d2.desc[1]
        else:
            ctx = create_distribution(M, N, c, c.size, 1).desc[1]
        m1_c = m1data if m1data.flags.c_contiguous else np.ascontiguousarray(
            m1data)
        m2_c = m2data if m2data.flags.c_contiguous else np.empty(
            m2data.shape, dtype=m2data.dtype)
        cgpaw.scalapack_redist(d1.desc, d2.desc,
                               m1_c, m2_c,
                               d1.desc[2], d1.desc[3],
                               1, 1, 1, 1,  # 1-indexing
                               ctx, 'G')
        if m2_c is not m2data:
            m2data[:] = m2_c


class _ElpaBlacsGrid:
    def __init__(self, comm, context: int, myrow: int, mycol: int):
        self.comm = comm
        self.context = context
        self.myrow = myrow
        self.mycol = mycol


class _ElpaMatrixDesc:
    """Adapter exposing BLACSDistribution attributes required by LibElpa."""
    def __init__(self, H: Matrix):
        dist = H.dist
        context = int(dist.desc[1])
        myrow_f, mycol_f = cgpaw.get_blacs_gridinfo(
            context, dist.columns, dist.rows)
        # BlacsGrid swaps mycol/myrow relative to Fortran coordinates;
        # LibElpa swaps them back when calling elpa_set.
        self.blacsgrid = _ElpaBlacsGrid(dist.comm, context, mycol_f, myrow_f)
        self.gshape = H.shape
        self.shape = dist.shape
        self.mb = dist.br
        self.nb = dist.bc

    def checkassert(self, array):
        assert array.shape == self.shape


_elpa_cache: dict[tuple, LibElpa] = {}


def _get_elpa(H: Matrix, limit: int | None) -> LibElpa:
    dist = H.dist
    key = (int(dist.desc[1]), H.shape, dist.shape, dist.br, dist.bc, limit)
    elpa = _elpa_cache.get(key)
    if elpa is None:
        if len(_elpa_cache) >= 8:
            _elpa_cache.pop(next(iter(_elpa_cache)))
        elpa = LibElpa(_ElpaMatrixDesc(H), nev=limit)
        _elpa_cache[key] = elpa
    return elpa


def eigh_parallel(H: Matrix,
                  S: Matrix | None,
                  eigs: np.ndarray,
                  cc: bool = False,
                  limit: int | None = None) -> None:
    dist = H.dist
    if (LibElpa.have_elpa() and
            dist.rows == dist.columns and
            dist.rows * dist.columns == dist.comm.size and
            dist.br == dist.bc and
            H.shape[0] == H.shape[1] and
            H.dtype in (np.float64, np.complex128)):
        H.tril2full()
        if S is not None:
            S.tril2full()
        array = H.data.copy()
        if not cc and np.issubdtype(H.dtype, np.complexfloating):
            np.negative(array.imag, array.imag)
        eigs0 = np.empty(H.shape[0])
        elpa = _get_elpa(H, limit)
        if S is None:
            elpa.diagonalize(array, H.data, eigs0)
        else:
            sarray = S.data
            if not cc and np.issubdtype(H.dtype, np.complexfloating):
                np.negative(sarray.imag, sarray.imag)
            elpa.general_diagonalize(array, sarray, H.data, eigs0)
        eigs[:] = eigs0[:limit] if limit else eigs0
        return

    array = H.data.copy()
    if not cc and np.issubdtype(H.dtype, np.complexfloating):
        np.negative(array.imag, array.imag)
    eigs0 = np.empty(H.shape[0]) if limit else eigs
    if S is None:
        info = cgpaw.scalapack_diagonalize_dc(
            array, H.dist.desc, 'U', H.data, eigs0)
    else:
        sarray = S.data
        if not cc and np.issubdtype(H.dtype, np.complexfloating):
            np.negative(sarray.imag, sarray.imag)
        info = cgpaw.scalapack_general_diagonalize_dc(
            array, H.dist.desc, 'U', sarray, H.data, eigs0)
    if limit:
        eigs[:] = eigs0[:limit]
    assert info == 0, info


def cublas_mmm(alpha, a, opa, b, opb, beta, c):
    if c.size == 0:
        return
    if a.size == 0 and beta == 1.0:
        return
    gpu_gemm(opa.replace('C', 'H'), opb.replace('C', 'H'),
             a, b, c, alpha, beta)


class CuPyDistribution(MatrixDistribution):
    def __init__(self, M, N, comm, r, c, br, bc):
        self.comm = comm
        self.rows = r
        self.columns = c
        self.full_shape = (M, N)
        self.br = br
        self.bc = bc
        assert bc == max(1, N)
        row = comm.rank // c
        col = comm.rank % c
        if br >= M:
            m = M if row == 0 else 0
        elif br == (M + r - 1) // r:
            m = min((row + 1) * br, M) - min(row * br, M)
            self.all_data_on_rank_zero = False
        else:
            raise ValueError
        n = N if col == 0 else 0
        self.simple = (c == 1 and br == (M + r - 1) // r and bc == max(1, N))
        self.shape = (m, n)

    def __str__(self):
        M, N = self.full_shape
        m, n = self.shape
        return f'CuPyDistribution(global={M}x{N}, local={m}x{n})'

    def to_xp(self, xp):
        if xp is not np:
            return self
        if self.comm.size == 1:
            return NoDistribution(*self.full_shape)
        return BLACSDistribution(
            *self.full_shape,
            self.comm, self.rows, self.columns, self.br, self.bc)

    def global_index(self, n):
        1 / 0
        return n

    def new(self, M, N):
        return CuPyDistribution(M, N,
                                self.comm,
                                self.rows, self.columns, self.br, self.bc)

    def multiply(self, alpha, a, opa, b, opb, beta, c, *, symmetric=False):
        if self.comm.size > 1:
            if opa == 'N' and opb == 'N':
                return mmm_nn(a, b, c, alpha, beta, cublas_mmm)
            if opa == 'N' and opb == 'C':
                if symmetric:
                    if beta == 1.0:
                        return mmm_nc_sym(a, b, c, alpha, cublas_mmm)
                else:
                    return mmm_nc(a, b, c, alpha, beta, cublas_mmm)
            if opa == 'C' and opb == 'T' and beta == 0.0:
                # Quick'n'dirty hack:
                a = a.gather()
                b = b.gather()
                if self.comm.rank == 0:
                    c0 = b.new()
                    cublas_mmm(alpha, a.data, opa, b.data, opb, beta, c0.data)
                else:
                    c0 = None
                c.scatter_from(c0)
                return c
            1 / 0

        if symmetric:
            if opa == 'N':
                assert opb == 'C' or opb == 'T' \
                    and np.issubdtype(a.dtype, np.floating)
                if a is b:
                    blas.gpu_r2k(0.5 * alpha,
                                 a.data,
                                 a.data,
                                 beta,
                                 c.data)
                else:
                    if beta == 1.0 and a.shape[1] == 0:
                        return
                    if c.data.size > 0:
                        assert beta in [0.0, 1.0]
                        # CuPy doesn't have dsyrk, so we roll our own:
                        blas.gpu_r2k(0.5 * alpha,
                                     a.data,
                                     b.data,
                                     beta,
                                     c.data)
            else:
                1 / 0
                assert opa == 'C' and opb == 'N'
                assert a is not b
                raise NotImplementedError
                blas.gpu_r2k(0.5 * alpha, a.data, b.data, beta, c.data, 'n')

        else:
            cublas_mmm(alpha, a.data, opa, b.data, opb, beta, c.data)

    def add_hermitian_conjugate(self,
                                a: Matrix,
                                scale: float) -> None:
        # Quick'n'dirty hack:
        b = a.to_cpu()
        b.add_hermitian_conjugate(scale)
        a.data[:] = b.to_xp(cp).data

    def _eighl_gpu_async(self, H: Matrix, L: Matrix,
                         n_vecs: int | None = None):
        """Checked GPU eighl (NVIDIA CUDA, serial).

        Returns ``(eig_vals, ok_dev)`` with zero host sync on the full
        ``xsyevd`` path. When a small subset (``n_vecs <= 0.75 * M``) is
        requested on large matrices, attempts checked ``syevdx`` (which
        performs a scalar host status check on ``h_meig`` / ``ok_dev``) and
        falls back cleanly to full ``xsyevd`` on failure.
        """
        assert self.comm.size == 1 and not cupy_is_fake and not is_hip
        M = H.shape[0]
        nv = M if n_vecs is None else min(n_vecs, M)
        tmp = H.new()
        self.multiply(1.0, L, 'N', H, 'N', 0.0, tmp)
        self.multiply(1.0, tmp, 'N', L, 'C', 0.0, H, symmetric=True)
        if (nv < M and nv > 0 and M >= _NVIDIA_GPU_EIGH_MIN_M and
                nv * 4 <= M * 3 and cusolver_has_native_subset()):
            res = cusolver_syevdx_checked(
                H.data, nv, uplo='L', overwrite_a=False)
            if res is not None:
                eig_sub, evecs_sub, ok_dev = res
                if bool(ok_dev):
                    gpu_gemm('H', 'N', L.data, evecs_sub,
                             H.data[:, :nv], 1.0, 0.0)
                    return eig_sub, ok_dev
        eig_M, evecs, ok_dev = cusolver_eigh_async(
            H.data, 'L', overwrite_a=False)
        if nv < M:
            if nv > 0:
                gpu_gemm('H', 'N', L.data, evecs[:, :nv],
                         H.data[:, :nv], 1.0, 0.0)
            return eig_M[:nv], ok_dev
        gpu_gemm('H', 'N', L.data, evecs, H.data, 1.0, 0.0)
        return eig_M, ok_dev

    def _eigh_generalized_gpu_async(self, H: Matrix, S: Matrix,
                                    limit: int | None = None):
        """Checked GPU generalized eigh (NVIDIA CUDA, serial).

        Overwrites ``H.data[:limit]`` with transposed eigenvectors (matching
        ``Matrix.eigh``). Uses checked native subset ``sygvdx`` (with a scalar
        host status check on ``h_meig`` / ``ok_dev``) when
        ``limit <= 0.75 * M`` on large matrices, falling back cleanly to the
        zero-sync ``invcholesky`` + ``_eighl_gpu_async`` path.
        """
        assert self.comm.size == 1 and not cupy_is_fake and not is_hip
        M = self.shape[0]
        lim = limit or M
        if (lim < M and lim > 0 and M >= _NVIDIA_GPU_EIGH_MIN_M and
                lim * 4 <= M * 3 and cusolver_has_native_subset()):
            res = cusolver_sygvdx_checked(
                H.data, S.data, lim, overwrite_a=False, overwrite_b=False)
            if res is not None:
                eig_sub, cmin_sub, ok_dev = res
                if bool(ok_dev):
                    if np.issubdtype(H.dtype, np.complexfloating):
                        H.data[:lim] = cmin_sub.conj()
                    else:
                        H.data[:lim] = cmin_sub
                    return eig_sub, ok_dev
        ok_chol = S._invcholesky_gpu_async()
        H.tril2full()
        eig_M, ok_eigh = self._eighl_gpu_async(H, S, n_vecs=lim)
        H.data[:lim] = H.data.T[:lim].copy()
        return eig_M[:lim], (ok_chol & ok_eigh)

    def eigh_serial(self,
                    H: Matrix,
                    S: Matrix | None,
                    eigs: np.ndarray,
                    cc: bool = False,
                    limit: int | None = None) -> None:
        assert isinstance(H.data, cp.ndarray)
        if cc and np.issubdtype(H.dtype, np.complexfloating):
            cp.negative(H.data.imag, H.data.imag)
        # Handle generalized eigenproblem
        if S is not None:
            if (not debug and not cupy_is_fake and not is_hip and
                    self.comm.size == 1 and
                    H.shape[0] >= _NVIDIA_GPU_EIGH_MIN_M):
                eig_lim, ok_dev = self._eigh_generalized_gpu_async(
                    H, S, limit=limit)
                if not bool(ok_dev):
                    raise np.linalg.LinAlgError(
                        'Generalized GPU eigensolver failed or encountered '
                        'non-positive-definite overlap')
                eigs[:] = eig_lim
                return
            S.invcholesky()
            H.tril2full()
            limit = limit or self.shape[0]
            eigs[:] = self.eighl(H, S, n_vecs=limit)[:limit]
            H.data[:limit] = H.data.T[:limit].copy()
            return

        if (not debug and not cupy_is_fake and not is_hip and
                self.comm.size == 1 and
                H.shape[0] >= _NVIDIA_GPU_EIGH_MIN_M):
            eig_all, evecs, ok_dev = cusolver_eigh_async(
                H.data, 'L', overwrite_a=False)
            if not bool(ok_dev):
                raise np.linalg.LinAlgError(
                    'cuSOLVER eigensolver failed or returned non-finite data')
            H.data.T[:] = evecs
            eigs[:] = eig_all[:limit] if limit else eig_all
            return

        # TODO some way for the caller to specify options/backend
        diagonalizer, options = suggest_diagonalizer(H)
        options.uplo = 'L'
        options.inplace = True
        eig_all, _ = diagonalizer.eigh(H, options)
        eigs[:] = eig_all[:limit] if limit else eig_all

    def eighl(self, H, L, n_vecs: int | None = None):
        """
        :::

           ~      †   ~~   ~         †~
           H = LHL ,  HC = CΛ,  C = L C.
        """
        assert self.comm.size == 1
        M = H.shape[0]
        nv = M if n_vecs is None else min(n_vecs, M)
        if (not debug and not cupy_is_fake and not is_hip and
                M >= _NVIDIA_GPU_EIGH_MIN_M):
            eig_out, ok_dev = self._eighl_gpu_async(H, L, n_vecs=n_vecs)
            if not bool(ok_dev):
                raise np.linalg.LinAlgError(
                    'cuSOLVER eigensolver failed in eighl')
            return eig_out

        tmp = H.new()
        self.multiply(1.0, L, 'N', H, 'N', 0.0, tmp)
        self.multiply(1.0, tmp, 'N', L, 'C', 0.0, H, symmetric=True)

        diagonalizer, options = suggest_diagonalizer(H)
        options.inplace = False
        options.uplo = 'L'
        eig_M, Ct = diagonalizer.eigh(H, options)

        if nv < M:
            if nv > 0:
                ct_sub = Ct.data[:nv]
                if not ct_sub.flags.c_contiguous:
                    ct_sub = cp.ascontiguousarray(ct_sub)
                Ct_sub = Matrix(nv, M, dtype=H.dtype,
                                dist=(self.comm, 1, 1),
                                data=ct_sub,
                                xp=cp)
                C_out = Matrix(M, nv, dtype=H.dtype,
                               dist=(self.comm, 1, 1), xp=cp)
                self.multiply(1.0, L, 'C', Ct_sub, 'T', 0.0, C_out)
                H.data[:, :nv] = C_out.data
            return eig_M[:nv]
        Ct_MM = Ct.data.T
        if not Ct_MM.flags.f_contiguous:
            Ct_MM = cp.ascontiguousarray(Ct.data).T
        Ct = H.new(data=Ct_MM.T)
        self.multiply(1.0, L, 'C', Ct, 'T', 0.0, H)
        # H.complex_conjugate()
        return eig_M


def solve_generalized_eigh_packed_cpu(
    H_bb,
    S_bb,
    block: int,
    *,
    eps_overlap: float | None = None,
    inner_finfo_eps: float | None = None,
    hs_pack_dev=None,
    out_dtype=None,
    cmin_dev_buf=None,
    max_coeff_abs: float = 1e8,
) -> tuple[np.ndarray, object, int, bool]:
    """Single-D2H / single-H2D CPU generalized eigensolve for small GPU blocks.

    Scoped to serial callers where ``H_bb`` and ``S_bb`` are scratch buffers
    with authoritative lower triangles. Packs ``(H_bb, S_bb)`` into one
    contiguous device buffer, copies both to pinned host memory in a single
    D2H transfer, optionally checks overlap conditioning (retrying ``3b -> 2b``
    on the same host copy), solves ``H C = S C Λ`` with SciPy LAPACK, and
    returns ``(eig_b_host, cmin_dev, eff_nblocks, ok)`` where ``cmin_dev`` has
    shape ``(block, eff_nblocks)`` with row-wise eigenvectors (conjugated for
    complex dtypes, matching PPCG's ``cmin`` convention) transferred in a
    single H2D copy.
    """
    nblocks = H_bb.shape[0]
    dt = np.dtype(H_bb.dtype)
    rdt = np.dtype(H_bb.real.dtype)
    out_dt = dt if out_dtype is None else np.dtype(out_dtype)
    is_complex = np.issubdtype(dt, np.complexfloating)
    if inner_finfo_eps is None:
        inner_finfo_eps = float(np.finfo(rdt).eps)

    # Pack (H_bb, S_bb) into one contiguous (2, nblocks, nblocks) device buffer
    need_pack = 2 * nblocks * nblocks
    if (hs_pack_dev is not None and
            hs_pack_dev.size >= need_pack and
            hs_pack_dev.dtype == dt and
            hs_pack_dev.flags.c_contiguous):
        pack_dev = hs_pack_dev.ravel()[:need_pack].reshape(
            (2, nblocks, nblocks))
    else:
        pack_dev = cp.empty((2, nblocks, nblocks), dtype=dt)

    # Avoid device copy if H_bb and S_bb are already slices [0], [1] of
    # pack_dev
    already_packed = (
        not cupy_is_fake and
        H_bb.flags.c_contiguous and S_bb.flags.c_contiguous and
        H_bb.data.ptr == pack_dev[0].data.ptr and
        S_bb.data.ptr == pack_dev[1].data.ptr)
    if not already_packed:
        pack_dev[0] = H_bb
        pack_dev[1] = S_bb

    hs_host = _get_thread_pinned_staging((2, nblocks, nblocks), dt, slot=0)
    copy_to_host_buffer(pack_dev, hs_host)
    h_host = hs_host[0]
    s_host = hs_host[1]

    eff_nblocks = nblocks
    if eps_overlap is not None and eff_nblocks > 2 * block:
        # Symmetrize lower -> upper on host for Gershgorin row sums
        triu_i = _triu_indices_cpu(eff_nblocks)
        if is_complex:
            s_host[triu_i] = s_host.T[triu_i].conj()
        else:
            s_host[triu_i] = s_host.T[triu_i]
        diag_s = np.diag(s_host)
        diag_r = diag_s.real
        row_abs_sum = np.abs(s_host).sum(axis=1)
        off_sum = row_abs_sum - np.abs(diag_s)
        margin = (
            (eff_nblocks + 2) * inner_finfo_eps * float(np.max(row_abs_sum)))
        gmin = float(np.min(diag_r - off_sum)) - margin
        if not np.isfinite(gmin):
            pos_def = False
        elif gmin >= eps_overlap:
            pos_def = True
        else:
            try:
                min_eig = float(sla.eigvalsh(
                    s_host, lower=True, subset_by_index=[0, 0],
                    check_finite=False)[0])
                pos_def = (not np.isnan(min_eig) and min_eig >= eps_overlap)
            except np.linalg.LinAlgError:
                pos_def = False
        if not pos_def:
            eff_nblocks = 2 * block
            h_solve = np.ascontiguousarray(h_host[:eff_nblocks, :eff_nblocks])
            s_solve = np.ascontiguousarray(s_host[:eff_nblocks, :eff_nblocks])
        else:
            h_solve = h_host
            s_solve = s_host
    else:
        h_solve = h_host
        s_solve = s_host

    # Validate authoritative lower triangles on host before calling LAPACK
    tril_i = _tril_indices_cpu(eff_nblocks)
    if not (np.isfinite(h_solve[tril_i]).all() and
            np.isfinite(s_solve[tril_i]).all()):
        return np.empty(block, dtype=rdt), None, eff_nblocks, False

    if is_complex:
        # Ensure Hermitian diagonals are strictly real
        d_h = h_solve.ravel()[::eff_nblocks + 1]
        d_h[:] = d_h.real
        d_s = s_solve.ravel()[::eff_nblocks + 1]
        d_s[:] = d_s.real

    try:
        if eff_nblocks == 1:
            eig_all, evecs = sla.eigh(
                h_solve, s_solve, lower=True,
                overwrite_a=True, overwrite_b=True,
                check_finite=False, driver='gvx')
        elif (block < eff_nblocks and eff_nblocks >= 64 and
              block * 4 <= eff_nblocks):
            eig_all, evecs = sla.eigh(
                h_solve, s_solve, lower=True,
                overwrite_a=True, overwrite_b=True,
                check_finite=False, driver='gvx',
                subset_by_index=(0, block - 1))
        else:
            eig_all, evecs = sla.eigh(
                h_solve, s_solve, lower=True,
                overwrite_a=True, overwrite_b=True,
                check_finite=False, driver='gvd')
    except np.linalg.LinAlgError:
        return np.empty(block, dtype=rdt), None, eff_nblocks, False

    eig_b = np.array(eig_all[:block], dtype=rdt, copy=True)
    if is_complex:
        cmin_raw = evecs[:, :block].T.conj()
    else:
        cmin_raw = evecs[:, :block].T

    ok = bool(
        np.isfinite(eig_b).all() and
        np.isfinite(cmin_raw).all() and
        (cmin_raw.size == 0 or float(np.max(np.abs(cmin_raw))) < max_coeff_abs)
    )
    if not ok:
        return eig_b, None, eff_nblocks, False

    c_host = _get_thread_pinned_staging((block, eff_nblocks), out_dt, slot=1)
    c_host[:] = cmin_raw
    need_c = block * eff_nblocks
    if (cmin_dev_buf is not None and
            cmin_dev_buf.size >= need_c and
            cmin_dev_buf.dtype == out_dt and
            cmin_dev_buf.flags.c_contiguous):
        cmin_dev = cmin_dev_buf.ravel()[:need_c].reshape((block, eff_nblocks))
    else:
        cmin_dev = cp.empty((block, eff_nblocks), dtype=out_dt)
    copy_from_host_buffer(cmin_dev, c_host)
    return eig_b, cmin_dev, eff_nblocks, True


def root_cholesky(matrix: Matrix, domain_comm) -> None:
    """Run ``matrix._cholesky_local()`` on root rank and propagate errors."""
    if domain_comm.size <= 1:
        matrix._cholesky_local()
        return
    err: BaseException | None = None
    ok = np.ones(1, dtype=int)
    if domain_comm.rank == 0:
        try:
            matrix._cholesky_local()
        except BaseException as exc:
            ok[0] = 0
            err = exc
    domain_comm.broadcast(ok, 0)
    if ok[0] == 0:
        if err is not None:
            raise err
        raise np.linalg.LinAlgError(
            'Matrix cholesky failed on root domain rank')


def root_invcholesky(matrix: Matrix, domain_comm) -> None:
    """Run ``matrix.invcholesky()`` on root rank and propagate errors."""
    if domain_comm.size <= 1:
        matrix.invcholesky()
        return
    err: BaseException | None = None
    ok = np.ones(1, dtype=int)
    if domain_comm.rank == 0:
        try:
            matrix.invcholesky()
        except BaseException as exc:
            ok[0] = 0
            err = exc
    domain_comm.broadcast(ok, 0)
    if ok[0] == 0:
        if err is not None:
            raise err
        raise RuntimeError('Matrix invcholesky failed on root domain rank')


def mmm_nn(m1, m2, m3, alpha, beta, mmm):
    """Parallel matrix-matrix multiplication.

    :::

        m  <- αm m + βm
         3      1 2    3
    """
    comm = m1.dist.comm
    buf1 = m2.data
    xp = m1.xp

    N = m1.shape[1]
    assert N == m2.shape[0], f'{N}, {m2.shape[0]}'
    n = (N + comm.size - 1) // comm.size

    for r in range(comm.size):
        if r == 0:
            # Buffers...
            buf2 = xp.empty((n, buf1.shape[1]), dtype=buf1.dtype)

        rrequest = None
        srequest = None
        if r < comm.size - 1:
            rrank = (comm.rank + r + 1) % comm.size
            rn1 = min(rrank * n, N)
            rn2 = min(rn1 + n, N)
            if rn2 > rn1:
                rrequest = comm.receive(buf2[:rn2 - rn1], rrank, 21, False)
            srank = (comm.rank - r - 1) % comm.size
            if len(m2.data) > 0:
                srequest = comm.send(m2.data, srank, 21, False)

        r0 = (comm.rank + r) % comm.size
        n1 = min(r0 * n, N)
        n2 = min(n1 + n, N)
        # Contiguity...
        mmm(alpha, m1.data[:, n1:n2], 'N', buf1[:n2 - n1], 'N', beta, m3.data)

        beta = 1.0

        if r == 0:
            # Buffers...
            buf1 = xp.empty_like(buf2)

        buf1, buf2 = buf2, buf1

        if rrequest:
            comm.wait(rrequest)
        if srequest:
            comm.wait(srequest)

    return m3


def mmm_nc_sym(a, b, out, alpha, mmm):
    """Symmetric parallel matrix-matrix multiplication.

    :::

                †
        c <- αab + c

    This function utilizes the fact that c is symmetric, s.t.:
                       †     †
        c <- 0.5 * (αab + αba) + c
    Only lower half of c is updated.
    """
    comm = a.dist.comm
    M, N = b.shape
    m = (M + comm.size - 1) // comm.size
    mym = len(b.data)
    xp = a.xp

    # Buffers...
    buf1 = xp.empty((m, N), dtype=a.dtype)
    buf2 = xp.empty((m, N), dtype=a.dtype)
    half = comm.size // 2
    aa = a.data
    bb = b.data

    for r in range(half + 1):
        rrequest = None
        srequest = None

        if r < half:
            srank = (comm.rank + r + 1) % comm.size
            rrank = (comm.rank - r - 1) % comm.size
            skip = (comm.size % 2 == 0 and r == half - 1)
            m1 = min(rrank * m, M)
            m2 = min(m1 + m, M)
            if not (skip and comm.rank < half) and m2 > m1:
                rrequest = comm.receive(buf1[:m2 - m1], rrank, 11, False)
            if not (skip and comm.rank >= half) and mym > 0:
                srequest = comm.send(b.data, srank, 11, False)

        if not (comm.size % 2 == 0 and r == half and comm.rank < half):
            m1 = min(((comm.rank - r) % comm.size) * m, M)
            m2 = min(m1 + m, M)
            if r == 0:
                # symmmmmmmmmmmmmmmmmmmmmmetricccccccccccccccc
                # Contiguity...
                mmm(alpha, aa, 'N', bb, 'C', 1.0, out.data[:, m1:m2])
            else:
                beta = 1.0 if r <= comm.rank else 0.0
                mmm(alpha, aa, 'N', buf2[:m2 - m1], 'C',
                    beta, out.data[:, m1:m2])
            # out.data[:, m1:m2] = m12.data[:, :m2 - m1]

        if rrequest:
            comm.wait(rrequest)
        if srequest:
            comm.wait(srequest)

        bb = buf1
        buf1, buf2 = buf2, buf1

    requests = []
    blocks = []
    nrows = (comm.size - 1) // 2
    for row in range(nrows):
        for column in range(comm.size - nrows + row, comm.size):
            if comm.rank == row:
                m1 = min(column * m, M)
                m2 = min(m1 + m, M)
                if mym > 0 and m2 > m1:
                    requests.append(
                        comm.send(out.data[:, m1:m2].T.conj().copy(),
                                  column, 12, False))
            elif comm.rank == column:
                m1 = min(row * m, M)
                m2 = min(m1 + m, M)
                if mym > 0 and m2 > m1:
                    block = xp.empty((mym, m2 - m1), out.dtype)
                    blocks.append((m1, m2, block))
                    requests.append(comm.receive(block, row, 12, False))

    comm.waitall(requests)
    for m1, m2, block in blocks:
        out.data[:, m1:m2] += block

    return out


def mmm_nc(a, b, out, alpha, beta, mmm):
    """Parallel matrix-matrix multiplication.

    :::

                †
        c <- αab  + βc
    """
    comm = a.dist.comm
    M, N = b.shape
    m = (M + comm.size - 1) // comm.size
    mym = len(b.data)
    xp = a.xp

    # Nasty buffers
    buf1 = xp.empty((m, N), dtype=a.dtype)
    buf2 = xp.empty((m, N), dtype=a.dtype)
    aa = a.data
    bb = b.data

    for r in range(comm.size):
        rrequest = None
        srequest = None

        if r < comm.size - 1:
            srank = (comm.rank + r + 1) % comm.size
            rrank = (comm.rank - r - 1) % comm.size
            m1 = min(rrank * m, M)
            m2 = min(m1 + m, M)
            if m2 > m1:
                rrequest = comm.receive(buf1[:m2 - m1], rrank, 11, False)
            if mym > 0:
                srequest = comm.send(b.data, srank, 11, False)

        m1 = min(((comm.rank - r) % comm.size) * m, M)
        m2 = min(m1 + m, M)
        # symmmmmmmmmmmmmmmmmmmmmmetricccccccccccccccc ??
        mmm(alpha, aa, 'N', bb[:m2 - m1], 'C', beta, out.data[:, m1:m2])

        if rrequest:
            comm.wait(rrequest)
        if srequest:
            comm.wait(srequest)

        bb = buf1
        buf1, buf2 = buf2, buf1

    return out


_cp_eigvals = None


def _get_cp_eigvals():
    """Return eigvals function for cupy arrays.

    Checked lazily on first use (not at import time) so that the GPU
    device has already been initialized.

    Reason for this wrapper: cupy.linalg.eigvals is not available
    everywhere: CuPy < 14 does not have it, and CuPy 14 does not
    currently support it on the HIP (ROCm) backend.
    Fall back to computing the eigenvalues with numpy on the host
    in these cases.
    """
    global _cp_eigvals
    if _cp_eigvals is None:
        # Cupy < 14 does not have this function
        if hasattr(cp.linalg, 'eigvals'):
            try:
                # Run a short test to check if eigvals is working.
                # Cupy 14 defines this function but without HIP backend
                #   -> RuntimeError or NotImplementedError
                cp.linalg.eigvals(cp.eye(2))

                # Success: We can use cupy eigvals
                _cp_eigvals = cp.linalg.eigvals
            except (RuntimeError, NotImplementedError):
                pass

        if _cp_eigvals is None:
            # Failure: Fallback to numpy
            def _cp_eigvals(a):
                return cp.asarray(np.linalg.eigvals(a.get()))
    return _cp_eigvals


def eigvals(a):
    if isinstance(a, np.ndarray):
        return np.linalg.eigvals(a)
    else:
        return _get_cp_eigvals()(a)
