from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

import numpy as np
from ase.io.ulm import NDArrayReader

import gpaw.fftw as fftw
from gpaw.core.domain import Domain
from gpaw.core.matrix import Matrix
from gpaw.gpu import XP
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import MPIComm
from gpaw.typing import Array1D, ArrayND, Self, Any

if TYPE_CHECKING:
    from gpaw.core.uniform_grid import UGArray, UGDesc

from gpaw.new import prod

DomainType = TypeVar('DomainType', bound=Domain)


class XArrayWithNoData:
    def __init__(self,
                 comm,
                 dims,
                 desc,
                 xp):
        self.comm = comm
        self.dims = dims
        self.desc = desc
        self.xp = xp
        self.data = None

    def morph(self, desc):
        from gpaw.new.calculation import ReuseWaveFunctionsError
        raise ReuseWaveFunctionsError


class XArray(Generic[DomainType], XP):
    desc: DomainType

    def __init__(self,
                 dims: int | tuple[int, ...],
                 myshape: tuple[int, ...],
                 comm: MPIComm,
                 domain_comm: MPIComm,
                 data: np.ndarray | None,
                 dv: float,
                 dtype,
                 xp=None):
        self.myshape = myshape
        self.comm = comm
        self.domain_comm = domain_comm
        self.dv = dv

        # convert int to tuple:
        self.dims = dims if isinstance(dims, tuple) else (dims,)

        if self.dims and comm.size > 1:
            mydims0 = (self.dims[0] + comm.size - 1) // comm.size
            d1 = min(comm.rank * mydims0, self.dims[0])
            d2 = min((comm.rank + 1) * mydims0, self.dims[0])
            mydims0 = d2 - d1
            self.mydims = (mydims0,) + self.dims[1:]
        else:
            self.mydims = self.dims

        fullshape = self.mydims + self.myshape

        if data is not None:
            if data.shape != fullshape:
                raise ValueError(
                    f'Bad shape for data: {data.shape} != {fullshape}')
            if data.dtype != dtype:
                raise ValueError(
                    f'Bad dtype for data: {data.dtype} != {dtype}')
            if xp is not None:
                assert (xp is np) == isinstance(
                    data, (np.ndarray, NDArrayReader)), xp
        else:
            data = (xp or np).empty(fullshape, dtype)

        self.data = data
        if isinstance(data, (np.ndarray, NDArrayReader)):
            xp = np
        else:
            from gpaw.gpu import cupy as cp
            xp = cp
        super().__init__(xp)
        self._matrix: Matrix | None = None
        self._a2a_stuff: dict[int, tuple[Any, ...]] = {}
        self._batch_a2a_stuff: dict[int, tuple[Any, ...]] = {}
        self._a2a_send_buf: Any = None
        self._a2a_recv_buf: Any = None
        self._a2a_send_buf_0: Any = None
        self._a2a_send_buf_1: Any = None
        self._a2a_recv_buf_0: Any = None
        self._a2a_recv_buf_1: Any = None
        self._a2a_rev_send_buf: Any = None
        self._a2a_rev_recv_buf: Any = None
        self._a2a_alt_yield_buf: Any = None

    def new(self, data=None, dims=None) -> XArray:
        raise NotImplementedError

    def create_work_buffer(self, data_buffer: np.ndarray):
        """Create new Distributed array object of same
        kind, to be used as a buffer array when doing
        sliced operations.

        Parameters
        ----------
        data_buffer:
            Array to use for storage.
        """
        assert isinstance(data_buffer, self.xp.ndarray)
        assert len(self.dims) >= 1
        data_buffer = data_buffer.view(self.data.dtype)
        datasize = data_buffer.size
        X = self.data.shape[1:]
        nX = int(np.prod(X))
        # Choose mybands, s.t. they fit into
        # data_buffer. Hence, datasize divided by nX
        # rounded down.
        if nX == 0:
            mybands = self.data.shape[0]
        else:
            mybands = min(datasize // nX,
                          self.data.shape[0])
        mybands = self.desc.comm.min_scalar(mybands)
        data = data_buffer[:mybands * nX].reshape(
            (mybands,) + X)
        totalbands = self.comm.sum_scalar(mybands)
        # Dims is (totalbands,) + self.dims[1:], where
        # self.dims[1:] is extra dimensions, such as spin.
        return self.new(data=data,
                        dims=(totalbands,) + self.dims[1:])

    def copy(self):
        return self.new(data=self.data.copy())

    def fullshape_iter_by_dims(self, buffer_mX, out_nX=None):
        nm = buffer_mX.mydims[0]
        b = self.mydims[0]
        comm = self.desc.comm
        if comm.size == 1:
            # Fast serial implementation
            if out_nX is not None:  # We use out as the buffer
                out_nX.data[:] = self.data
                buffer_mX = out_nX[:nm]

            for m, start in enumerate(range(0, b, comm.size * nm)):
                end = min(start + comm.size * nm, b)
                mybands = np.arange(start, end)
                buffer_aX = buffer_mX[:len(mybands)]
                if out_nX is not None:  # We use out as the buffer
                    buffer_aX.data = out_nX.data[start:end]
                else:
                    buffer_aX.data[:] = self.data[start:end]
                yield mybands, buffer_aX
            return

        if out_nX is not None:
            assert out_nX.myshape == self.myshape
            assert out_nX.desc is self.desc

        buffer_data = buffer_mX.data
        extra = prod(self.mydims[1:])
        assert extra == prod(buffer_mX.mydims[1:])
        if extra > 1:
            raise NotImplementedError('TODO, but currently not needed.')

        xp = self.xp
        P = comm.size
        rank = comm.rank
        ng = self.desc.shape[0]
        myng = self.desc.myshape[0]
        maxmyng = self.desc.maxmysize
        n_full_g = (ng // maxmyng) if (maxmyng > 0 and ng > 0) else 0
        rem_g = (ng - n_full_g * maxmyng) if (maxmyng > 0 and ng > 0) else 0
        supports_64bit = (
            getattr(comm, 'backend', None) == 'cgpaw' or
            getattr(getattr(comm, 'comm', None), 'backend', None) == 'cgpaw')
        supports_fast_32bit = (
            getattr(comm, 'backend', None) == 'cgpaw' or
            (isinstance(comm, CuPyMPI) and
             getattr(comm.comm, 'backend', None) == 'cgpaw'))
        itemsize = self.data.dtype.itemsize
        limit_32 = 2**31 - 1

        def _call_alltoallv(sbuf, sc, sd, rbuf, rc, rd, fits_32: bool):
            if supports_fast_32bit and fits_32:
                comm.alltoallv(sbuf, sc, sd, rbuf, rc, rd, 1)
            else:
                comm.alltoallv(sbuf, sc, sd, rbuf, rc, rd)

        def _get_staging(attr: str, needed: int):
            buf = getattr(self, attr)
            if (buf is not None and buf.size >= needed and
                    buf.dtype == self.data.dtype):
                return buf[:needed]
            new_buf = xp.empty(needed, dtype=self.data.dtype)
            if needed * itemsize <= 256 * 1024 * 1024:
                setattr(self, attr, new_buf)
            return new_buf

        def _pack_fwd_send(in_sub, m_sub: int, n_sub: int, slot_attr: str):
            if m_sub <= 1 and in_sub.flags.c_contiguous:
                return in_sub.ravel()
            if n_sub == 0 or myng == 0:
                return in_sub.ravel()
            send_buf = _get_staging(slot_attr, n_sub * myng)
            rem = n_sub % P
            if rem == 0:
                send_buf.reshape((P, m_sub, myng))[:] = xp.moveaxis(
                    in_sub.reshape((m_sub, P, myng)), 0, 1)
            else:
                n_full_rows = (m_sub - 1) * P
                in_full = in_sub[:n_full_rows].reshape((m_sub - 1, P, myng))
                p1 = send_buf[:rem * m_sub * myng].reshape((rem, m_sub, myng))
                p1[:, :-1, :] = xp.moveaxis(in_full[:, :rem, :], 0, 1)
                p1[:, -1, :] = in_sub[n_full_rows:]
                p2 = send_buf[rem * m_sub * myng:].reshape(
                    (P - rem, m_sub - 1, myng))
                p2[:] = xp.moveaxis(in_full[:, rem:, :], 0, 1)
            return send_buf

        def _unpack_fwd_recv(recv_buf, dst, n_my_sub: int):
            off = n_full_g * n_my_sub * maxmyng
            if n_full_g > 0:
                dst[:, :n_full_g * maxmyng] = xp.moveaxis(
                    recv_buf[:off].reshape((n_full_g, n_my_sub, maxmyng)),
                    0, 1).reshape((n_my_sub, n_full_g * maxmyng))
            if rem_g > 0:
                dst[:, n_full_g * maxmyng:] = recv_buf[off:].reshape(
                    (n_my_sub, rem_g))

        def _pack_rev_send(src, n_my_sub: int, buf_attr: str,
                           allow_direct: bool = True):
            if n_my_sub == 0:
                return src[:0].ravel()
            if allow_direct and n_my_sub == 1 and src.flags.c_contiguous:
                return src.ravel()
            recv_buf = _get_staging(buf_attr, n_my_sub * ng)
            if n_my_sub == 1:
                recv_buf[:] = src.ravel()
                return recv_buf
            off = n_full_g * n_my_sub * maxmyng
            if n_full_g > 0:
                recv_buf[:off].reshape(
                    (n_full_g, n_my_sub, maxmyng))[:] = xp.moveaxis(
                        src[:, :n_full_g * maxmyng].reshape(
                            (n_my_sub, n_full_g, maxmyng)), 0, 1)
            if rem_g > 0:
                recv_buf[off:].reshape((n_my_sub, rem_g))[:] = (
                    src[:, n_full_g * maxmyng:])
            return recv_buf

        def _unpack_rev_recv(send_buf, out_sub, m_sub: int, n_sub: int):
            if n_sub == 0 or myng == 0:
                return
            rem = n_sub % P
            if rem == 0:
                out_sub[:] = xp.moveaxis(
                    send_buf.reshape((P, m_sub, myng)), 0, 1
                ).reshape((n_sub, myng))
            else:
                n_full_rows = (m_sub - 1) * P
                p1 = send_buf[:rem * m_sub * myng].reshape((rem, m_sub, myng))
                out_sub[n_full_rows:] = p1[:, -1, :]
                if n_full_rows > 0:
                    p2 = send_buf[rem * m_sub * myng:].reshape(
                        (P - rem, m_sub - 1, myng))
                    if out_sub.flags.c_contiguous:
                        out_full = out_sub[:n_full_rows].reshape(
                            (m_sub - 1, P, myng))
                        out_full[:, :rem, :] = xp.moveaxis(p1[:, :-1, :], 0, 1)
                        out_full[:, rem:, :] = xp.moveaxis(p2, 0, 1)
                    else:
                        out_full = xp.empty(
                            (m_sub - 1, P, myng), dtype=out_sub.dtype)
                        out_full[:, :rem, :] = xp.moveaxis(p1[:, :-1, :], 0, 1)
                        out_full[:, rem:, :] = xp.moveaxis(p2, 0, 1)
                        out_sub[:n_full_rows] = out_full.reshape(
                            (n_full_rows, myng))

        tile_starts = list(range(0, b, P * nm))
        n_tiles = len(tile_starts)
        max_tile_bytes = max(P * nm * maxmyng, nm * ng) * itemsize
        async_byte_cap = (32 * 1024 * 1024 if xp is not np
                          else 64 * 1024 * 1024)
        out_disjoint_ok = (
            out_nX is None or
            out_nX.data is self.data or
            not (xp is np and np.shares_memory(self.data, out_nX.data)))
        use_async_overlap = (
            n_tiles >= 2 and
            hasattr(comm, 'ialltoallv') and
            max_tile_bytes <= limit_32 and
            max_tile_bytes <= async_byte_cap and
            buffer_data.nbytes <= 64 * 1024 * 1024 and
            out_disjoint_ok)
        if n_tiles >= 2 and comm.size > 1 and hasattr(comm, 'min_scalar'):
            use_async_overlap = bool(comm.min_scalar(int(use_async_overlap)))

        if use_async_overlap:
            alt_raw = _get_staging('_a2a_alt_yield_buf', buffer_data.size)
            alt_mX = buffer_mX.new(data=alt_raw.reshape(buffer_data.shape))
            yield_bufs = (buffer_mX, alt_mX)

            def _call_ialltoallv(sbuf, sc, sd, rbuf, rc, rd):
                if supports_fast_32bit:
                    return comm.ialltoallv(sbuf, sc, sd, rbuf, rc, rd, 1)
                return comm.ialltoallv(sbuf, sc, sd, rbuf, rc, rd)

            def _start_fwd(t_idx: int):
                slot = t_idx & 1
                start = tile_starts[t_idx]
                end = min(start + P * nm, b)
                in_sub = self.data[start:end]
                n_sub = in_sub.shape[0]
                m_sub = min(nm, (b - start + P - 1) // P)
                n_my_sub, ssize_r, soffset_r, rsize_r, roffset_r = (
                    self._batch_a2a_info(n_sub))
                send_buf = _pack_fwd_send(
                    in_sub, m_sub, n_sub, f'_a2a_send_buf_{slot}')
                y_data = yield_bufs[slot].data
                if n_my_sub == 0:
                    recv_buf = y_data[:0].ravel()
                    needs_unpack = False
                elif n_my_sub == 1 and y_data[:1].flags.c_contiguous:
                    recv_buf = y_data[:1].ravel()
                    needs_unpack = False
                else:
                    recv_buf = _get_staging(
                        f'_a2a_recv_buf_{slot}', n_my_sub * ng)
                    needs_unpack = True
                req = _call_ialltoallv(
                    send_buf, ssize_r, soffset_r, recv_buf, rsize_r, roffset_r)
                return (req, slot, start, end, n_my_sub, recv_buf,
                        needs_unpack)

            def _finish_fwd(state):
                req, slot, start, end, n_my_sub, recv_buf, needs_unpack = state
                req.wait()
                if needs_unpack:
                    _unpack_fwd_recv(
                        recv_buf, yield_bufs[slot].data[:n_my_sub], n_my_sub)
                return slot, start, end, n_my_sub

            def _start_rev(slot: int, start: int, end: int):
                assert out_nX is not None
                out_sub = out_nX.data[start:end]
                n_sub = out_sub.shape[0]
                m_sub = min(nm, (b - start + P - 1) // P)
                n_my_sub, ssize_r, soffset_r, rsize_r, roffset_r = (
                    self._batch_a2a_info(n_sub))
                # Stage into dedicated reverse send buffer so yield_bufs[slot]
                # is immediately free for tile t+2's forward receive.
                src_buf = _pack_rev_send(
                    yield_bufs[slot].data[:n_my_sub], n_my_sub,
                    '_a2a_rev_send_buf', allow_direct=False)
                if m_sub <= 1 and out_sub.flags.c_contiguous:
                    dst_buf = out_sub.ravel()
                    needs_unpack = False
                else:
                    dst_buf = _get_staging('_a2a_rev_recv_buf', n_sub * myng)
                    needs_unpack = True
                req = _call_ialltoallv(
                    src_buf, rsize_r, roffset_r, dst_buf, ssize_r, soffset_r)
                return (req, out_sub, dst_buf, m_sub, n_sub, needs_unpack)

            def _finish_rev(state):
                req, out_sub, dst_buf, m_sub, n_sub, needs_unpack = state
                req.wait()
                if needs_unpack:
                    _unpack_rev_recv(dst_buf, out_sub, m_sub, n_sub)

            pending_fwd = None
            pending_rev = None
            try:
                pending_fwd = _start_fwd(0)
                for t_idx in range(n_tiles):
                    slot, start, end, n_my_sub = _finish_fwd(pending_fwd)
                    pending_fwd = None
                    if t_idx + 1 < n_tiles:
                        pending_fwd = _start_fwd(t_idx + 1)
                    if pending_rev is not None:
                        pending_rev[0].test()
                    mybands = np.arange(start + rank, end, P)
                    yield mybands, yield_bufs[slot][:len(mybands)]
                    if out_nX is not None:
                        if pending_rev is not None:
                            _finish_rev(pending_rev)
                            pending_rev = None
                        pending_rev = _start_rev(slot, start, end)
                if pending_rev is not None:
                    _finish_rev(pending_rev)
                    pending_rev = None
            finally:
                try:
                    if pending_fwd is not None:
                        pending_fwd[0].wait()
                finally:
                    if pending_rev is not None:
                        pending_rev[0].wait()
            return

        for m, start in enumerate(tile_starts):
            end = min(start + P * nm, b)
            in_data = self.data[start:end]
            n_tile = end - start
            max_offset = min(nm, (b - start + P - 1) // P)

            if not supports_64bit:
                if max(P * maxmyng, ng) * itemsize > limit_32:
                    raise ValueError(
                        'Grid slice exceeds 32-bit MPI alltoallv buffer '
                        'limit for non-cgpaw communicator.')
                if (max(n_tile * maxmyng, max_offset * ng) * itemsize
                        > limit_32):
                    step = max(1, limit_32 // max(
                        1, max(P * maxmyng, ng) * itemsize))
                else:
                    step = max_offset
            else:
                step = max_offset

            # Forward alltoallv(s)
            o_dst = 0
            for o0 in range(0, max_offset, step):
                o1 = min(o0 + step, max_offset)
                in_sub = in_data[o0 * P:o1 * P]
                n_sub = in_sub.shape[0]
                m_sub = o1 - o0
                n_my_sub, ssize_r, soffset_r, rsize_r, roffset_r = (
                    self._batch_a2a_info(n_sub))
                fits_32 = (max(n_sub * maxmyng, m_sub * ng) * itemsize
                           <= limit_32)

                if m_sub <= 1 and in_sub.flags.c_contiguous:
                    send_buf = in_sub.ravel()
                elif n_sub == 0 or myng == 0:
                    send_buf = in_sub.ravel()
                else:
                    send_buf = _get_staging('_a2a_send_buf', n_sub * myng)
                    rem = n_sub % P
                    if rem == 0:
                        send_buf.reshape((P, m_sub, myng))[:] = xp.moveaxis(
                            in_sub.reshape((m_sub, P, myng)), 0, 1)
                    else:
                        n_full_rows = (m_sub - 1) * P
                        in_full = in_sub[:n_full_rows].reshape(
                            (m_sub - 1, P, myng))
                        p1 = send_buf[:rem * m_sub * myng].reshape(
                            (rem, m_sub, myng))
                        p1[:, :-1, :] = xp.moveaxis(
                            in_full[:, :rem, :], 0, 1)
                        p1[:, -1, :] = in_sub[n_full_rows:]
                        p2 = send_buf[rem * m_sub * myng:].reshape(
                            (P - rem, m_sub - 1, myng))
                        p2[:] = xp.moveaxis(in_full[:, rem:, :], 0, 1)

                if n_my_sub == 0:
                    recv_buf = buffer_data[:0].ravel()
                    _call_alltoallv(send_buf, ssize_r, soffset_r,
                                    recv_buf, rsize_r, roffset_r, fits_32)
                elif (n_my_sub == 1 and
                      buffer_data[o_dst:o_dst + 1].flags.c_contiguous):
                    recv_buf = buffer_data[o_dst:o_dst + 1].ravel()
                    _call_alltoallv(send_buf, ssize_r, soffset_r,
                                    recv_buf, rsize_r, roffset_r, fits_32)
                else:
                    recv_buf = _get_staging('_a2a_recv_buf', n_my_sub * ng)
                    _call_alltoallv(send_buf, ssize_r, soffset_r,
                                    recv_buf, rsize_r, roffset_r, fits_32)
                    dst = buffer_data[o_dst:o_dst + n_my_sub]
                    off = n_full_g * n_my_sub * maxmyng
                    if n_full_g > 0:
                        dst[:, :n_full_g * maxmyng] = xp.moveaxis(
                            recv_buf[:off]
                            .reshape((n_full_g, n_my_sub, maxmyng)),
                            0, 1).reshape((n_my_sub, n_full_g * maxmyng))
                    if rem_g > 0:
                        dst[:, n_full_g * maxmyng:] = recv_buf[off:].reshape(
                            (n_my_sub, rem_g))
                o_dst += n_my_sub

            mybands = np.arange(start + rank, end, P)
            yield mybands, buffer_mX[:len(mybands)]

            if out_nX is None:
                continue

            out_data = out_nX.data[start:end]
            o_src = 0
            for o0 in range(0, max_offset, step):
                o1 = min(o0 + step, max_offset)
                out_sub = out_data[o0 * P:o1 * P]
                n_sub = out_sub.shape[0]
                m_sub = o1 - o0
                n_my_sub, ssize_r, soffset_r, rsize_r, roffset_r = (
                    self._batch_a2a_info(n_sub))
                fits_32 = (max(n_sub * maxmyng, m_sub * ng) * itemsize
                           <= limit_32)

                if n_my_sub == 0:
                    recv_buf = buffer_data[:0].ravel()
                elif (n_my_sub == 1 and
                      buffer_data[o_src:o_src + 1].flags.c_contiguous):
                    recv_buf = buffer_data[o_src:o_src + 1].ravel()
                else:
                    recv_buf = _get_staging('_a2a_recv_buf', n_my_sub * ng)
                    src = buffer_data[o_src:o_src + n_my_sub]
                    off = n_full_g * n_my_sub * maxmyng
                    if n_full_g > 0:
                        recv_buf[:off].reshape(
                            (n_full_g, n_my_sub, maxmyng))[:] = xp.moveaxis(
                                src[:, :n_full_g * maxmyng]
                                .reshape((n_my_sub, n_full_g, maxmyng)),
                                0, 1)
                    if rem_g > 0:
                        recv_buf[off:].reshape((n_my_sub, rem_g))[:] = (
                            src[:, n_full_g * maxmyng:])

                if m_sub <= 1 and out_sub.flags.c_contiguous:
                    _call_alltoallv(recv_buf, rsize_r, roffset_r,
                                    out_sub.ravel(), ssize_r, soffset_r,
                                    fits_32)
                else:
                    send_buf = _get_staging('_a2a_send_buf', n_sub * myng)
                    _call_alltoallv(recv_buf, rsize_r, roffset_r,
                                    send_buf, ssize_r, soffset_r, fits_32)
                    if n_sub > 0 and myng > 0:
                        rem = n_sub % P
                        if rem == 0:
                            out_sub[:] = xp.moveaxis(
                                send_buf.reshape((P, m_sub, myng)), 0, 1
                            ).reshape((n_sub, myng))
                        else:
                            n_full_rows = (m_sub - 1) * P
                            p1 = send_buf[:rem * m_sub * myng].reshape(
                                (rem, m_sub, myng))
                            out_sub[n_full_rows:] = p1[:, -1, :]
                            if n_full_rows > 0:
                                p2 = send_buf[rem * m_sub * myng:].reshape(
                                    (P - rem, m_sub - 1, myng))
                                if out_sub.flags.c_contiguous:
                                    out_full = out_sub[:n_full_rows].reshape(
                                        (m_sub - 1, P, myng))
                                    out_full[:, :rem, :] = xp.moveaxis(
                                        p1[:, :-1, :], 0, 1)
                                    out_full[:, rem:, :] = xp.moveaxis(
                                        p2, 0, 1)
                                else:
                                    out_full = xp.empty(
                                        (m_sub - 1, P, myng),
                                        dtype=out_sub.dtype)
                                    out_full[:, :rem, :] = xp.moveaxis(
                                        p1[:, :-1, :], 0, 1)
                                    out_full[:, rem:, :] = xp.moveaxis(
                                        p2, 0, 1)
                                    out_sub[:n_full_rows] = out_full.reshape(
                                        (n_full_rows, myng))
                o_src += n_my_sub

    def sanity_check(self) -> None:
        """Sanity check."""
        pass

    def __getitem__(self, index):
        raise NotImplementedError

    def __bool__(self):
        raise ValueError

    def __len__(self):
        return self.dims[0]

    def __iter__(self):
        for index in range(self.dims[0]):
            yield self[index]

    def flat(self) -> Self:
        if len(self.dims) == 1:
            return self
        else:
            return self.new(
                data=self.data.reshape((prod(self.dims), *self.myshape)),
                dims=(prod(self.dims)))

    def to_xp(self, xp):
        if xp is self.xp:
            assert xp is np, 'cp -> cp should not be needed!'
            return self
        if xp is np:
            return self.new(data=self.xp.asnumpy(self.data))
        else:
            return self.new(data=xp.asarray(self.data))

    @property
    def matrix(self) -> Matrix:
        if self._matrix is not None:
            return self._matrix

        nx = prod(self.myshape)
        shape = (self.dims[0], prod(self.dims[1:]) * nx)
        myshape = (self.mydims[0], prod(self.mydims[1:]) * nx)
        dist = (self.comm, -1, 1)

        data = self.data.reshape(myshape)
        self._matrix = Matrix(*shape, data=data, dist=dist)

        return self._matrix

    def matrix_elements(self,
                        other: Self,
                        *,
                        out: Matrix | None = None,
                        symmetric: bool | Literal['_default'] = '_default',
                        function=None,
                        domain_sum=True,
                        cc: bool = False) -> Matrix:
        if symmetric == '_default':
            symmetric = self is other

        comm = self.comm

        if out is None:
            out = Matrix(self.dims[0], other.dims[0],
                         dist=(comm, -1, 1),
                         dtype=self.desc.dtype,
                         xp=self.xp)

        if comm.size == 1:
            if function:
                assert symmetric
                other = function(other)

            M1 = self.matrix
            M2 = other.matrix

            n = M1.shape[0]
            m = M2.shape[0]
            X = M1.shape[1]
            assert M2.shape[1] == X

            # Slice the inner product into blocks, to improve
            # numerical stability. This is especially important
            # for single precision.
            if self.data.dtype in (np.float32, np.complex64):
                blocksize = 4096
                # 4096 = 2**12. Largest blocksize, that yields
                # good numerical stability. This results in some
                # overhead, however, numericaly stability is
                # more important. In the future, we might want
                # to find improvements.
            elif self.data.dtype in (np.float64, np.complex128):
                blocksize = 16777216
                # Double is simply just the blocksize of
                # single precision squared 2**24. Most likely,
                # we will never end up slicing the matrix into
                # blocks for double precision.

            for ind in range(0, max(X, 1), blocksize):
                m1 = Matrix(n,
                            min(blocksize, X - ind),
                            data=M1.data[:, ind:ind + blocksize],
                            xp=self.xp,
                            dist=(comm, -1, 1))
                m2 = Matrix(m,
                            min(blocksize, X - ind),
                            data=M2.data[:, ind:ind + blocksize],
                            xp=self.xp,
                            dist=(comm, -1, 1))
                m1.multiply(m2, opb='C', alpha=self.dv,
                            symmetric=symmetric, out=out,
                            beta=0 if ind == 0 else 1)

            # functions needs a correction:
            self._matrix_elements_correction(M1, M2, out, symmetric)
        else:
            if symmetric:
                _parallel_me_sym(self, out, function)
            else:
                _parallel_me(self, other, out)

        if not cc:
            out.complex_conjugate()

        if domain_sum:
            self.domain_comm.sum(out.data)
        return out

    def _matrix_elements_correction(self,
                                    M1: Matrix,
                                    M2: Matrix,
                                    out: Matrix,
                                    symmetric: bool) -> None:
        """Hook for PlaneWaveExpansion."""
        pass

    def abs_square(self,
                   weights: Array1D,
                   out: UGArray) -> None:
        """Add weighted absolute square of data to output array.

        See also :xkcd:`849`.
        """
        raise NotImplementedError

    def add_ked(self,
                weights: Array1D,
                out: UGArray) -> None:
        """Add weighted absolute square of gradient of data to output array."""
        raise NotImplementedError

    def gather(self, out=None, broadcast=False):
        raise NotImplementedError

    def gathergather(self):
        a_xX = self.gather()  # gather X (grid-points or plane-waves)
        if a_xX is not None:
            m_xX = a_xX.matrix.gather()  # gather x
            if m_xX is not None:
                data = m_xX.data
                if a_xX.data.dtype != data.dtype:
                    data = data.view(complex)
                return self.desc.new(comm=None).from_data(data)

    def scatter_from(self, data: ArrayND | None = None) -> None:
        raise NotImplementedError

    def redist_to(self,
                  array,
                  comm1: MPIComm,
                  comm2: MPIComm) -> None:
        """Redistribute to new array.

        The "world" is spanned by::

            (self.desc.comm, comm1)

        and::

            (array.desc.comm, comm2).
        """
        if comm1.rank == 0:
            a = self.gather()
        else:
            a = None
        if comm2.rank == 0:
            array.scatter_from(a)
        comm2.broadcast(array.data, 0)

    def redist(self,
               domain,
               comm1: MPIComm, comm2: MPIComm) -> XArray:
        """Redistribute to new domain.

        The "world" is spanned by::

            (self.desc.comm, comm1)

        and::

            (domain.comm, comm2).
        """
        result = domain.empty(self.dims, xp=self.xp)
        self.redist_to(result, comm1, comm2)
        return result

    def interpolate(self,
                    *,
                    plan1: fftw.FFTPlans | None = None,
                    plan2: fftw.FFTPlans | None = None,
                    grid: UGDesc | None = None,
                    out: UGArray | None = None) -> UGArray:
        raise NotImplementedError

    def integrate(self, other: Self | None = None) -> np.ndarray:
        raise NotImplementedError

    def from_pbc_grid(self, pbc_array):
        raise NotImplementedError

    def norm2(self,
              kind: str = 'normal',
              weights: np.ndarray | None = None,
              skip_sum=False) -> np.ndarray:
        raise NotImplementedError

    def trace_inner_product(self, other: Self) -> float:
        raise NotImplementedError

    def a2a_stuff(self, N):
        """Create arrays for MPI alltoallv call."""
        info = self._a2a_stuff.get(N)
        if info is not None:
            return info

        comm = self.desc.comm
        ng = self.desc.shape[0]
        myng = self.desc.myshape[0]
        maxmyng = self.desc.maxmysize

        ssize_r = np.zeros(comm.size, int)
        ssize_r[:N] = myng
        soffset_r = np.arange(comm.size) * myng
        soffset_r[ssize_r == 0] = 0
        roffset_r = (np.arange(comm.size) * maxmyng).clip(max=ng)
        rsize_r = np.zeros(comm.size, int)
        if comm.rank < N:
            rsize_r[:-1] = roffset_r[1:] - roffset_r[:-1]
            rsize_r[-1] = ng - roffset_r[-1]
        roffset_r[rsize_r == 0] = 0
        info = (ssize_r, soffset_r, rsize_r, roffset_r)
        self._a2a_stuff[N] = info
        return info

    def _batch_a2a_info(self, n_sub: int):
        info = self._batch_a2a_stuff.get(n_sub)
        if info is not None:
            return info

        comm = self.desc.comm
        P = comm.size
        myng = self.desc.myshape[0]
        q, rem = divmod(n_sub, P)
        counts_p = np.full(P, q, dtype=int)
        if rem > 0:
            counts_p[:rem] += 1
        ssize_r = counts_p * myng
        soffset_r = np.zeros(P, dtype=int)
        if P > 1:
            np.cumsum(ssize_r[:-1], out=soffset_r[1:])
        soffset_r[ssize_r == 0] = 0

        n_my_sub = int(counts_p[comm.rank])
        rsize_1_r = self.a2a_stuff(P)[2]
        rsize_r = rsize_1_r * n_my_sub
        roffset_r = np.zeros(P, dtype=int)
        if P > 1:
            np.cumsum(rsize_r[:-1], out=roffset_r[1:])
        roffset_r[rsize_r == 0] = 0

        info = (n_my_sub, ssize_r, soffset_r, rsize_r, roffset_r)
        self._batch_a2a_stuff[n_sub] = info
        return info


def _parallel_me(psit1_nX: XArray,
                 psit2_nX: XArray,
                 M_nn: Matrix) -> None:

    comm = psit2_nX.comm
    nbands = psit2_nX.dims[0]

    psit1_nX = psit1_nX[:]

    B = (nbands + comm.size - 1) // comm.size

    n_r = [min(r * B, nbands) for r in range(comm.size + 1)]

    xp = psit1_nX.xp
    buf1_nX = psit1_nX.desc.empty((B,) + psit1_nX.dims[1:], xp=xp)
    buf2_nX = psit1_nX.desc.empty((B,) + psit1_nX.dims[1:], xp=xp)
    psit_nX = psit2_nX

    for shift in range(comm.size):
        rrequest = None
        srequest = None

        if shift < comm.size - 1:
            srank = (comm.rank + shift + 1) % comm.size
            rrank = (comm.rank - shift - 1) % comm.size
            n1 = n_r[rrank]
            n2 = n_r[rrank + 1]
            mynb = n2 - n1
            if buf1_nX.data[:mynb].size > 0:
                rrequest = comm.receive(buf1_nX.data[:mynb], rrank, 11, False)
            if psit2_nX.data.size > 0:
                srequest = comm.send(psit2_nX.data, srank, 11, False)

        r2 = (comm.rank - shift) % comm.size
        n1 = n_r[r2]
        n2 = n_r[r2 + 1]
        m_nn = psit1_nX.matrix_elements(psit_nX[:n2 - n1],
                                        cc=True, domain_sum=False)

        M_nn.data[:, n1:n2] = m_nn.data

        if rrequest:
            comm.wait(rrequest)
        if srequest:
            comm.wait(srequest)

        psit_nX = buf1_nX
        buf1_nX, buf2_nX = buf2_nX, buf1_nX


def _parallel_me_sym(psit1_nX: XArray,
                     M_nn: Matrix,
                     operator: None | Callable[[XArray],
                                               XArray]
                     ) -> None:
    """..."""
    comm = psit1_nX.comm
    nbands = psit1_nX.dims[0]
    B = (nbands + comm.size - 1) // comm.size
    mynbands = psit1_nX.mydims[0]

    n_r = [min(r * B, nbands) for r in range(comm.size + 1)]
    mynbands_r = [n_r[r + 1] - n_r[r] for r in range(comm.size)]
    assert mynbands_r[comm.rank] == mynbands

    xp = psit1_nX.xp
    psit2_nX = psit1_nX
    buf1_nX = psit1_nX.desc.empty((B,) + psit1_nX.dims[1:], xp=xp)
    buf2_nX = psit1_nX.desc.empty((B,) + psit1_nX.dims[1:], xp=xp)
    half = comm.size // 2

    for shift in range(half + 1):
        rrequest = None
        srequest = None

        if shift < half:
            srank = (comm.rank + shift + 1) % comm.size
            rrank = (comm.rank - shift - 1) % comm.size
            skip = comm.size % 2 == 0 and shift == half - 1
            rmynb = mynbands_r[rrank]
            if (not (skip and comm.rank < half) and
                    buf1_nX.data[:rmynb].size > 0):
                rrequest = comm.receive(buf1_nX.data[:rmynb], rrank, 11, False)
            if not (skip and comm.rank >= half) and psit1_nX.data.size > 0:
                srequest = comm.send(psit1_nX.data, srank, 11, False)

        if shift == 0:
            if operator is not None:
                op_psit1_nX = operator(psit1_nX)
            else:
                op_psit1_nX = psit1_nX
            op_psit1_nX = op_psit1_nX[:]  # local view

        if not (comm.size % 2 == 0 and shift == half and comm.rank < half):
            r2 = (comm.rank - shift) % comm.size
            n1 = n_r[r2]
            n2 = n_r[r2 + 1]
            m_nn = op_psit1_nX.matrix_elements(psit2_nX[:n2 - n1],
                                               symmetric=(shift == 0),
                                               cc=True, domain_sum=False)
            M_nn.data[:, n1:n2] = m_nn.data

        if rrequest:
            comm.wait(rrequest)
        if srequest:
            comm.wait(srequest)

        psit2_nX = buf1_nX
        buf1_nX, buf2_nX = buf2_nX, buf1_nX

    requests = []
    blocks = []
    nrows = (comm.size - 1) // 2
    for row in range(nrows):
        for column in range(comm.size - nrows + row, comm.size):
            if comm.rank == row:
                n1 = n_r[column]
                n2 = n_r[column + 1]
                if mynbands > 0 and n2 > n1:
                    requests.append(
                        comm.send(M_nn.data[:, n1:n2].T.conj().copy(),
                                  column, 12, False))
            elif comm.rank == column:
                n1 = n_r[row]
                n2 = n_r[row + 1]
                if mynbands > 0 and n2 > n1:
                    block = xp.empty((mynbands, n2 - n1), M_nn.dtype)
                    blocks.append((n1, n2, block))
                    requests.append(comm.receive(block, row, 12, False))

    comm.waitall(requests)
    for n1, n2, block in blocks:
        M_nn.data[:, n1:n2] = block
