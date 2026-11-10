"""Backends for the conjugate-gradient solve of PWSolvationPoissonSolver.

The backend controls whether the CG solve happens in serial or parallel mode.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from gpaw.mpi import broadcast


class SerialBackend:
    """The CG on rank 0 of comm, in GPAW's layout, with FFTW plans.

    Works for any plane waves and number of ranks. pw0 and grid0 are
    serial copies of the plane waves and of the grid eps is on.
    """
    distributed = False

    def __init__(self, pw0, grid0, comm):
        self.pw0 = pw0
        self.grid0 = grid0
        self.comm = comm
        self.rank_runs_cg = comm.rank == 0
        # index of G = 0, on the rank that holds the vectors
        self._i0 = 0 if self.rank_runs_cg else None
        self._eps_R = None  # full grid, on rank 0
        self._fft_plan = None  # created on first use, on rank 0
        if self.rank_runs_cg:
            ekin_g = pw0.ekin_G.copy()
            ekin_g[0] = 1.0
            self.Minv = 0.5 / ekin_g  # pre-conditioner

    def set_eps(self, eps0_R):
        """eps on the full grid on rank 0, None on the other ranks."""
        self._eps_R = eps0_R

    def scatter(self, a0_g):
        """GPAW-layout coefficients on rank 0 -> this backend's layout."""
        return a0_g

    def gather(self, a_g):
        """Inverse of scatter: GPAW-layout coefficients on rank 0."""
        return a_g

    def zero_average(self, a_g):
        """Set the G = 0 coefficient (the average) of a_g to zero, on the
        rank that holds it."""
        if self._i0 is not None:
            a_g[self._i0] = 0.0

    def share(self, result):
        """The CG's result, from the ranks that ran it to all ranks."""
        return broadcast(result, comm=self.comm)

    def inner(self, a_g, b_g) -> float:
        """Re <a|b>, by PWArray.integrate."""
        return self.pw0.from_data(a_g).integrate(
            self.pw0.from_data(b_g)).real

    def operator(self, phi_G):
        """Apply the generalized Poisson operator in reciprocal space.

        This computes -sum_v iG_v FFT[eps IFFT[iG_v phi]], as
        PWArray.ifft() and UGArray.fft() would, but works in place
        in one set of FFT plans that is kept between calls: no grid arrays
        are allocated and nothing is copied between them. The arithmetic
        is done in the same order, so the result is the same.
        """
        if self._fft_plan is None:
            self._fft_plan = self.grid0.fft_plans()
        plan = self._fft_plan
        pw = self.pw0
        eps_R = self._eps_R
        tmp_Q = plan.tmp_Q.reshape(-1)  # a view: tmp_Q is contiguous
        Q_G = pw.indices(plan.tmp_Q.shape)
        scale = 1 / plan.tmp_R.size

        buf_G = np.empty_like(phi_G)
        ophi_G = np.zeros_like(phi_G)
        for G_G in pw.G_plus_k_Gv.T:
            np.multiply(G_G, phi_G, out=buf_G)
            buf_G *= 1j
            plan.ifft_sphere(buf_G, pw)  # into plan.tmp_R
            plan.tmp_R *= eps_R
            plan.fft()  # into plan.tmp_Q
            np.take(tmp_Q, Q_G, out=buf_G)  # = pw.cut(plan.tmp_Q)
            buf_G *= scale
            buf_G *= G_G
            buf_G *= 1j
            ophi_G -= buf_G

        return ophi_G


class DistributedBackend:
    """The CG on all ranks of comm, in a SphereLayout, with a ParallelFFT.

    pw0 must be the real plane waves of the density (a serial copy), and
    size_c the size of the grid eps is on. Raises NotImplementedError if
    the grid or the sphere cannot be distributed this way; that decision
    is the same on all ranks.
    """
    distributed = True
    rank_runs_cg = True

    def __init__(self, pw0, size_c, comm):
        fft = ParallelFFT(size_c, comm)
        layout = SphereLayout(pw0, fft)
        self.fft = fft
        self.layout = layout
        self._i0 = layout.i0  # local index of G = 0, or None
        ekin_S = layout.ekin_S.copy()
        if self._i0 is not None:
            ekin_S[self._i0] = 1.0
        self.Minv = 0.5 / ekin_S  # pre-conditioner
        self._eps_R = None  # this rank's z-slab
        self._col_Q = np.zeros((fft.ncl, fft.shape[2]), complex)

    def set_eps(self, eps0_R):
        """eps on the full grid on rank 0 -> this rank's z-slab."""
        self._eps_R = self.fft.scatter_slabs(eps0_R)

    def scatter(self, a0_g):
        """GPAW-layout coefficients on rank 0 -> this rank's part."""
        return self.layout.scatter(a0_g)

    def gather(self, a_S):
        """Inverse of scatter: GPAW-layout coefficients on rank 0."""
        return self.layout.gather(a_S)

    def zero_average(self, a_S):
        """Set the G = 0 coefficient (the average) of a_S to zero, on the
        rank that holds it."""
        if self._i0 is not None:
            a_S[self._i0] = 0.0

    def share(self, result):
        """The CG's result, which every rank already has."""
        return result

    def inner(self, a_S, b_S) -> float:
        """Re <a|b>, as PWArray.integrate, on all ranks."""
        return self.layout.inner(a_S, b_S)

    def operator(self, phi_S):
        """SerialBackend.operator in this layout, on all ranks."""
        fft = self.fft
        loc_S = self.layout.loc_S
        col_Q = self._col_Q
        flat_Q = col_Q.reshape(-1)
        scale = 1 / np.prod(fft.shape)
        buf_S = np.empty_like(phi_S)
        ophi_S = np.zeros_like(phi_S)
        for G_S in self.layout.G_vS:
            np.multiply(G_S, phi_S, out=buf_S)
            buf_S *= 1j
            col_Q[:] = 0.0
            flat_Q[loc_S] = buf_S
            u_R = fft.inverse(col_Q)
            u_R *= self._eps_R
            np.take(fft.forward(u_R).reshape(-1), loc_S, out=buf_S)
            buf_S *= scale
            buf_S *= G_S
            buf_S *= 1j
            ophi_S -= buf_S
        return ophi_S


class ParallelFFT:
    """
    A parallelized implementation of Fast Fourier Transform, using the slab
    approach. Relies on scipy's FFT implementation, rather than those in
    UGArray and PWArray, as those gather to one rank.
    """
    def __init__(self, size_c, comm):
        self.shape = nx, ny, nz = tuple(int(n) for n in size_c)
        self.nyh = ny // 2 + 1
        self.ncol = nx * self.nyh
        self.comm = comm
        P, r = comm.size, comm.rank
        if P > nz or P > self.ncol:
            raise NotImplementedError(f'{P} ranks, but only {nz} z-planes '
                                      f'and {self.ncol} columns')
        self.zs = zs = _starts(nz, P)
        self.cs = cs = _starts(self.ncol, P)
        self.z0, self.z1 = int(zs[r]), int(zs[r + 1])
        self.c0, self.c1 = int(cs[r]), int(cs[r + 1])
        self.nzl = self.z1 - self.z0
        self.ncl = self.c1 - self.c0
        dz, dc = np.diff(zs), np.diff(cs)
        # forward: my (ncol, nzl) rows go to their column owners
        self._f = (dc * self.nzl, cs[:-1] * self.nzl,
                   self.ncl * dz, self.ncl * zs[:-1])
        # inverse: my (ncl, nz) columns' z-blocks go to the slab owners
        self._i = (self.ncl * dz, self.ncl * zs[:-1],
                   dc * self.nzl, cs[:-1] * self.nzl)
        # slab scatter (real space, from rank 0)
        self._slab_counts = nx * ny * dz
        self._slab_displs = nx * ny * zs[:-1]

    def forward(self, a_R: np.ndarray) -> np.ndarray:
        """(nx, ny, nzl) real -> (ncl, nz) complex."""
        b = sfft.rfftn(a_R, axes=(0, 1))  # rfft over y, then fft over x
        recv = np.empty(self.ncl * self.shape[2], complex)
        sc, sd, rc, rd = self._f
        self.comm.alltoallv(b.reshape(-1), sc, sd, recv, rc, rd)
        out = np.empty((self.ncl, self.shape[2]), complex)
        zs = self.zs
        for p in range(self.comm.size):
            out[:, zs[p]:zs[p + 1]] = recv[rd[p]:rd[p] + rc[p]].reshape(
                self.ncl, -1)
        return sfft.fft(out, axis=1, overwrite_x=True)

    def inverse(self, c_Q: np.ndarray) -> np.ndarray:
        """(ncl, nz) complex -> (nx, ny, nzl) real."""
        d = sfft.ifft(c_Q, axis=1, norm='forward')
        zs = self.zs
        send = np.concatenate([d[:, zs[q]:zs[q + 1]].ravel()
                               for q in range(self.comm.size)])
        recv = np.empty(self.ncol * self.nzl, complex)
        sc, sd, rc, rd = self._i
        self.comm.alltoallv(send, sc, sd, recv, rc, rd)
        b = recv.reshape(self.shape[0], self.nyh, self.nzl)
        return sfft.irfftn(b, s=self.shape[:2], axes=(0, 1), norm='forward',
                           overwrite_x=True)

    def scatter_slabs(self, a0_R: np.ndarray | None) -> np.ndarray:
        """Rank 0's full real array -> this rank's z-slab."""
        out = np.empty((self.nzl, self.shape[0], self.shape[1]))
        send = None
        if self.comm.rank == 0:
            assert a0_R is not None
            send = np.ascontiguousarray(a0_R.transpose(2, 0, 1))
        _scatterv(self.comm, send, self._slab_counts, self._slab_displs,
                  out)
        return np.ascontiguousarray(out.transpose(1, 2, 0))


class SphereLayout:
    """A real-dtype plane-wave sphere, distributed by column owner.

    Stores the plane-wave sphere of a real-dtype PWDesc by column owner.
    """
    def __init__(self, pw, fft: ParallelFFT):
        assert pw.dtype == float and pw.comm.size == 1
        nx, ny, nz = fft.shape
        nyh = fft.nyh
        i_cG = pw.indices_cG.astype(np.int64)
        if (np.abs(i_cG) > (np.array(fft.shape)[:, None] - 1) // 2).any():
            raise NotImplementedError(
                'plane-wave sphere reaches a Nyquist plane')
        gx, gy, gz = i_cG
        # GPAW's half sphere is Gz >= 0; ours is Gy >= 0, +-G on Gy = 0
        flip = gy < 0  # GPAW stores G, we store -G (conjugated)
        sgn = np.where(flip, -1, 1)
        sec = (gy == 0) & ((gx != 0) | (gz != 0))  # we also store -G
        X = np.concatenate([sgn * gx, -gx[sec]])
        Y = np.concatenate([sgn * gy, -gy[sec]])
        Z = np.concatenate([sgn * gz, -gz[sec]])
        assert (Y >= 0).all() and (Y < nyh).all()
        flat = ((X % nx) * nyh + Y) * nz + Z % nz
        order = np.argsort(flat, kind='stable')
        flat = flat[order]
        assert (np.diff(flat) > 0).all(), 'duplicate plane waves'
        self.nS = len(flat)
        self.comm = comm = fft.comm
        ss = np.searchsorted(flat, fft.cs * nz).astype(np.int64)
        self.counts, self.displs = np.diff(ss), ss[:-1].copy()
        s0, s1 = int(ss[comm.rank]), int(ss[comm.rank + 1])
        self.loc_S = flat[s0:s1] - fft.c0 * nz

        G_Gv = pw.G_plus_k_Gv
        G_Sv = np.concatenate([sgn[:, None] * G_Gv, -G_Gv[sec]])[order]
        self.G_vS = np.ascontiguousarray(G_Sv[s0:s1].T)
        self.ekin_S = 0.5 * (self.G_vS**2).sum(0)
        self.w_S = np.where(Y[order][s0:s1] == 0, 1.0, 2.0)
        zero = np.flatnonzero(self.ekin_S == 0.0)
        self.i0 = int(zero[0]) if len(zero) else None
        self.dv = pw.dv

        if comm.rank == 0:  # the maps to and from GPAW's layout
            pos = np.empty_like(order)
            pos[order] = np.arange(self.nS)
            self._prim_g = pos[:len(gx)]
            self._flip_g = flip
            self._sec_g = sec
            self._secpos = pos[len(gx):]

    def scatter(self, a0_g: np.ndarray | None) -> np.ndarray:
        """GPAW-layout coefficients on rank 0 -> this rank's part."""
        send = None
        if self.comm.rank == 0:
            assert a0_g is not None
            send = np.empty(self.nS, complex)
            send[self._prim_g] = np.where(self._flip_g, a0_g.conj(), a0_g)
            send[self._secpos] = a0_g[self._sec_g].conj()
        out = np.empty(len(self.loc_S), complex)
        _scatterv(self.comm, send, self.counts, self.displs, out)
        return out

    def gather(self, a_S: np.ndarray) -> np.ndarray | None:
        """Inverse of scatter: GPAW-layout coefficients on rank 0, else
        None."""
        full = np.empty(self.nS, complex) if self.comm.rank == 0 else None
        _gatherv(self.comm, a_S, self.counts, self.displs, full)
        if full is None:
            return None
        a = full[self._prim_g]
        return np.where(self._flip_g, a.conj(), a)

    def inner(self, a_S: np.ndarray, b_S: np.ndarray) -> float:
        """Re <a|b>, as PWArray.integrate, on all ranks."""
        x = np.array([np.dot(self.w_S, (a_S.conj() * b_S).real)])
        self.comm.sum(x)
        return float(x[0]) * self.dv


def _starts(n: int, p: int) -> np.ndarray:
    """Boundaries of a balanced split of n items over p ranks."""
    q, r = divmod(n, p)
    sizes = [q + (i < r) for i in range(p)]
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)


def _scatterv(comm, send, counts, displs, out):
    """Rank 0's send[displs[p]:displs[p] + counts[p]] to rank p's out."""
    P = comm.size
    zero = np.zeros(P, np.int64)
    rcounts = zero.copy()
    rcounts[0] = out.size
    if comm.rank == 0:
        sc, sd = counts, displs
    else:
        send = np.empty(0, out.dtype)
        sc, sd = zero, zero
    if P == 1:  # the serial communicator wants equal buffer sizes
        out.reshape(-1)[:] = send.reshape(-1)[:out.size]
        return
    comm.alltoallv(send.reshape(-1), sc, sd, out.reshape(-1), rcounts, zero)


def _gatherv(comm, mine, counts, displs, out):
    """Inverse of _scatterv; out (rank 0 only) receives everything."""
    P = comm.size
    if P == 1:
        out.reshape(-1)[:] = mine.reshape(-1)
        return
    zero = np.zeros(P, np.int64)
    scounts = zero.copy()
    scounts[0] = mine.size
    if comm.rank == 0:
        rc, rd = counts, displs
    else:
        out = np.empty(0, mine.dtype)
        rc, rd = zero, zero
    comm.alltoallv(mine.reshape(-1), scounts, zero, out.reshape(-1), rc, rd)
