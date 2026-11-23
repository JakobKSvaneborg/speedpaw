import numpy as np
import pytest
from gpaw.core.matrix import Matrix
from gpaw.gpu import cupy as cp
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import broadcast_exception, world
from gpaw.new.c import GPU_AWARE_MPI


@pytest.mark.parametrize('xp', [np, cp])
@pytest.mark.parametrize('dtype', [float, complex])
def test_tril2full(xp, dtype, rng):
    comm = world if GPU_AWARE_MPI else CuPyMPI(world)
    N = 21
    S0 = Matrix(N, N, dist=(comm, 1, 1), dtype=dtype)
    if world.rank == 0:
        S0.data[:] = rng.random((N, N))
        if dtype == complex:
            S0.data.imag[:] = rng.random((N, N))
            S0.data.ravel().imag[::N + 1] = 0.0
    S0 = S0.to_xp(xp)
    S = Matrix(N, N, dist=(comm, comm.size, 1), dtype=dtype, xp=xp)
    S0.redist(S)
    B = S.copy()
    S.tril2full()
    S.redist(S0)
    with broadcast_exception(comm):
        if comm.rank == 0:
            data = S0.to_cpu().data
            assert abs(data - data.T.conj()).max() == 0.0
    B.add_hermitian_conjugate(0.5)
    B.redist(S0)
    with broadcast_exception(comm):
        if comm.rank == 0:
            data = S0.to_cpu().data
            assert abs(data - data.T.conj()).max() == 0.0
