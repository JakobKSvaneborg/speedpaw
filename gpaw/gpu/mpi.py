import numpy as np

from gpaw.gpu import cupy as cp, cupy_is_fake

_PINNED_SLOT_MAX_BYTES = 128 * 1024 * 1024


class _PinnedSlot:
    """Reusable pinned host staging buffer for GPU-CPU MPI transfers."""

    def __init__(self):
        self._mem = None
        self._raw: np.ndarray | None = None
        self._nbytes = 0
        self._is_pinned = False
        self._h2d_event = None

    def get(self, shape, dtype) -> np.ndarray:
        if self._h2d_event is not None:
            self._h2d_event.synchronize()
            self._h2d_event = None
        dt = np.dtype(dtype)
        count = 1
        for s in shape:
            count *= int(s)
        nbytes = count * dt.itemsize
        if nbytes == 0:
            return np.empty(shape, dtype=dt)
        if nbytes > _PINNED_SLOT_MAX_BYTES:
            return alloc_pinned_empty(shape, dt)
        use_pinned = not cupy_is_fake and hasattr(cp, 'cuda')
        if (self._raw is None or self._nbytes < nbytes or
                self._is_pinned != use_pinned):
            if use_pinned:
                try:
                    mem = cp.cuda.alloc_pinned_memory(nbytes)
                    self._mem = mem
                    self._raw = np.frombuffer(
                        mem, dtype=np.uint8, count=nbytes)
                    self._nbytes = nbytes
                    self._is_pinned = True
                except Exception:
                    self._mem = None
                    self._raw = np.empty(nbytes, dtype=np.uint8)
                    self._nbytes = nbytes
                    self._is_pinned = False
            else:
                self._mem = None
                self._raw = np.empty(nbytes, dtype=np.uint8)
                self._nbytes = nbytes
                self._is_pinned = False
        return self._raw[:nbytes].view(dt).reshape(shape)


_PINNED_SLOTS = (_PinnedSlot(), _PinnedSlot())
_ASYNC_PINNED_SLOT_MAX_BYTES = 32 * 1024 * 1024
_ASYNC_PINNED_PAIRS = [(_PinnedSlot(), _PinnedSlot(), False) for _ in range(6)]


def _acquire_async_pinned_pair(s_shape, s_dtype, r_shape, r_dtype):
    """Lease a free (send_slot, recv_slot) pair for async ialltoallv."""
    s_bytes = int(np.prod(s_shape)) * np.dtype(s_dtype).itemsize
    r_bytes = int(np.prod(r_shape)) * np.dtype(r_dtype).itemsize
    if (s_bytes > _ASYNC_PINNED_SLOT_MAX_BYTES or
            r_bytes > _ASYNC_PINNED_SLOT_MAX_BYTES):
        return None
    for idx, entry in enumerate(_ASYNC_PINNED_PAIRS):
        if not entry[2]:
            _ASYNC_PINNED_PAIRS[idx] = (entry[0], entry[1], True)
            return idx, entry[0], entry[1]
    return None


def _release_async_pinned_pair(idx: int) -> None:
    if idx is not None and 0 <= idx < len(_ASYNC_PINNED_PAIRS):
        s_slot, r_slot, _ = _ASYNC_PINNED_PAIRS[idx]
        _ASYNC_PINNED_PAIRS[idx] = (s_slot, r_slot, False)


def _copy_from_host_async(array, host_buf: np.ndarray,
                          recv_slot: _PinnedSlot | None = None) -> None:
    """Copy pinned host buffer to GPU without stalling host when possible."""
    if isinstance(array, np.ndarray):
        array[...] = host_buf
        return
    if cupy_is_fake:
        copy_from_host_buffer(array, host_buf)
        return
    if (array.ndim > 0 and array.flags.c_contiguous and
            host_buf.flags.c_contiguous and recv_slot is not None and
            recv_slot._is_pinned):
        stream = cp.cuda.get_current_stream()
        array.set(host_buf, stream=stream)
        ev = cp.cuda.Event()
        ev.record(stream)
        recv_slot._h2d_event = ev
    else:
        copy_from_host_buffer(array, host_buf)


class _CompletedRequest:
    """Trivial already-completed request handle."""
    status = 0

    def wait(self) -> None:
        return None

    def test(self) -> bool:
        return True


class CuPyAsyncAlltoallvRequest:
    """Non-blocking host-staged or direct MPI_Ialltoallv request."""

    def __init__(self, comm, raw_req, send_host, recv_host,
                 recv_target, lease_idx: int | None,
                 recv_slot: _PinnedSlot | None):
        self._comm = comm
        self._raw_req = raw_req
        self._send_host = send_host
        self._recv_host = recv_host
        self._recv_target = recv_target
        self._lease_idx = lease_idx
        self._recv_slot = recv_slot
        self._h2d_event = None
        self.status = 1

    def _finish_recv(self) -> None:
        if self._recv_target is not None and self._recv_host is not None:
            _copy_from_host_async(
                self._recv_target, self._recv_host, self._recv_slot)
            if (self._recv_slot is not None and
                    self._recv_slot._h2d_event is not None):
                self._h2d_event = self._recv_slot._h2d_event
        self._recv_target = None
        self._recv_host = None
        self._send_host = None
        if self._lease_idx is not None:
            _release_async_pinned_pair(self._lease_idx)
            self._lease_idx = None
        self._recv_slot = None
        self.status = 0

    def _sync_h2d_stream(self) -> None:
        if self._h2d_event is not None:
            if not cupy_is_fake and hasattr(cp, 'cuda'):
                cp.cuda.get_current_stream().wait_event(self._h2d_event, 0)
            self._h2d_event = None

    def wait(self) -> None:
        if self.status != 0:
            try:
                if self._raw_req is not None:
                    self._comm.wait(self._raw_req)
                    self._raw_req = None
            finally:
                self._finish_recv()
        self._sync_h2d_stream()

    def test(self) -> bool:
        if self.status == 0:
            self._sync_h2d_stream()
            return True
        if self._raw_req is None:
            self._finish_recv()
            return True
        done = bool(self._comm.test(self._raw_req))
        if done:
            self._raw_req = None
            self._finish_recv()
        return done

    def __del__(self):
        if getattr(self, 'status', 0):
            try:
                self.wait()
            except Exception:
                if getattr(self, '_lease_idx', None) is not None:
                    _release_async_pinned_pair(self._lease_idx)
                    self._lease_idx = None


def alloc_pinned_empty(shape, dtype) -> np.ndarray:
    """Allocate a pinned host ndarray if CUDA pinned memory is available."""
    dt = np.dtype(dtype)
    count = 1
    for s in shape:
        count *= int(s)
    nbytes = count * dt.itemsize
    if nbytes > 0 and not cupy_is_fake and hasattr(cp, 'cuda'):
        try:
            mem = cp.cuda.alloc_pinned_memory(nbytes)
            arr = np.frombuffer(mem, dtype=dt, count=count).reshape(shape)
            # Keep backing pinned memory alive via base attribute wrapper
            arr.setflags(write=True)
            return arr
        except Exception:
            pass
    return np.empty(shape, dtype=dt)


def get_pinned_staging_buffer(shape, dtype, slot: int = 0) -> np.ndarray:
    """Return persistent pinned host buffer for synchronous transfers."""
    return _PINNED_SLOTS[slot].get(shape, dtype)


def copy_to_host_buffer(array, host_buf: np.ndarray) -> np.ndarray:
    if isinstance(array, np.ndarray):
        host_buf[...] = array
    elif cupy_is_fake:
        host_buf[...] = array.get()
    else:
        if (array.ndim > 0 and array.flags.c_contiguous and
                host_buf.flags.c_contiguous):
            array.get(out=host_buf)
        else:
            host_buf[...] = array.get()
    return host_buf


def copy_from_host_buffer(array, host_buf: np.ndarray) -> None:
    if isinstance(array, np.ndarray):
        array[...] = host_buf
    elif cupy_is_fake:
        if (array.ndim > 0 and array.flags.c_contiguous and
                host_buf.flags.c_contiguous):
            array.set(host_buf)
        else:
            array[...] = cp.asarray(host_buf)
    else:
        if (array.ndim > 0 and array.flags.c_contiguous and
                host_buf.flags.c_contiguous):
            array.set(host_buf)
            cp.cuda.get_current_stream().synchronize()
        else:
            array[...] = cp.asarray(host_buf)


def _copy_local_array(src, dst) -> None:
    """Copy array data locally on device or host for size-1 communicators."""
    if src is dst:
        return
    if src.size == 0 and dst.size == 0:
        return
    src_is_np = isinstance(src, np.ndarray)
    dst_is_np = isinstance(dst, np.ndarray)
    if src_is_np == dst_is_np:
        if src.shape == dst.shape:
            dst[...] = src
        elif (dst.ndim == src.ndim + 1 and dst.shape[0] == 1 and
              dst.shape[1:] == src.shape):
            dst[0] = src
        elif (src.ndim == dst.ndim + 1 and src.shape[0] == 1 and
              src.shape[1:] == dst.shape):
            dst[...] = src[0]
        else:
            dst[...] = src.reshape(dst.shape)
        return
    if src_is_np:
        arr = cp.asarray(src)
    else:
        arr = src.get()
    _copy_local_array(arr, dst)


class CuPyMPI:
    """Quick'n'dirty wrapper to make things work without a GPU-aware MPI."""
    def __init__(self, comm):
        self.comm = comm
        self.rank = comm.rank
        self.size = comm.size

    @property
    def parent(self):
        p = getattr(self.comm, 'parent', None)
        if p is not None and not isinstance(p, CuPyMPI):
            return CuPyMPI(p)
        return p

    def __repr__(self):
        return f'CuPyMPI({self.comm})'

    def _reduce_op(self, op_name: str, array, root=-1):
        if self.size == 1:
            if isinstance(array, (int, float, complex)):
                return getattr(self.comm, op_name)(array, root)
            return
        fn = getattr(self.comm, op_name)
        if isinstance(array, np.ndarray):
            fn(array, root)
            return
        a = get_pinned_staging_buffer(array.shape, array.dtype, slot=0)
        copy_to_host_buffer(array, a)
        fn(a, root)
        if root == -1 or root == self.rank:
            copy_from_host_buffer(array, a)

    def sum(self, array, root=-1):
        self._reduce_op('sum', array, root)

    def sum_scalar(self, a, root=-1):
        return self.comm.sum_scalar(a, root)

    def min_scalar(self, a, root=-1):
        return self.comm.min_scalar(a, root)

    def max_scalar(self, a, root=-1):
        return self.comm.max_scalar(a, root)

    def max(self, array, root=-1):
        self._reduce_op('max', array, root)

    def min(self, array, root=-1):
        self._reduce_op('min', array, root)

    def product(self, array, root=-1):
        self._reduce_op('product', array, root)

    def all_gather(self, a, b):
        if self.size == 1:
            _copy_local_array(a, b)
            return
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            self.comm.all_gather(a, b)
            return
        if isinstance(a, np.ndarray):
            a_host = a
        else:
            a_host = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            copy_to_host_buffer(a, a_host)
        b_host = (b if isinstance(b, np.ndarray)
                  else get_pinned_staging_buffer(b.shape, b.dtype, slot=1))
        self.comm.all_gather(a_host, b_host)
        if not isinstance(b, np.ndarray):
            copy_from_host_buffer(b, b_host)

    def gather(self, a, rank, b=None):
        if self.size == 1:
            if rank == self.rank and b is not None:
                _copy_local_array(a, b)
            return
        if isinstance(a, np.ndarray) and (
                b is None or isinstance(b, np.ndarray)):
            self.comm.gather(a, rank, b)
            return
        if isinstance(a, np.ndarray):
            a_host = a
        else:
            a_host = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            copy_to_host_buffer(a, a_host)
        if rank == self.rank and b is not None:
            c = (b if isinstance(b, np.ndarray)
                 else get_pinned_staging_buffer(b.shape, b.dtype, slot=1))
        else:
            c = None
        self.comm.gather(a_host, rank, c)
        if rank == self.rank and b is not None and not isinstance(
                b, np.ndarray):
            copy_from_host_buffer(b, c)

    def scatter(self, fro, to, root=0):
        if self.size == 1:
            _copy_local_array(fro, to)
            return
        if (fro is None or isinstance(fro, np.ndarray)) and isinstance(
                to, np.ndarray):
            self.comm.scatter(fro, to, root)
            return
        b = (to if isinstance(to, np.ndarray)
             else get_pinned_staging_buffer(to.shape, to.dtype, slot=1))
        if self.rank == root:
            if isinstance(fro, np.ndarray):
                a = fro
            else:
                a = get_pinned_staging_buffer(fro.shape, fro.dtype, slot=0)
                copy_to_host_buffer(fro, a)
        else:
            a = None
        self.comm.scatter(a, b, root)
        if not isinstance(to, np.ndarray):
            copy_from_host_buffer(to, b)

    def broadcast(self, a, root):
        if self.size == 1:
            return
        if isinstance(a, np.ndarray):
            self.comm.broadcast(a, root)
            return
        b = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
        if self.rank == root:
            copy_to_host_buffer(a, b)
        self.comm.broadcast(b, root)
        if self.rank != root:
            copy_from_host_buffer(a, b)

    def receive(self, a, src, tag=0, block=True):
        if isinstance(a, np.ndarray):
            return self.comm.receive(a, src, tag, block)
        if block:
            b = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            self.comm.receive(b, src, tag, True)
            copy_from_host_buffer(a, b)
            return
        b = np.empty(a.shape, a.dtype)
        req = self.comm.receive(b, src, tag, False)
        return CuPyRequest(req, b, a)

    def ssend(self, a, dest, tag):
        if isinstance(a, np.ndarray):
            self.comm.ssend(a, dest, tag)
        else:
            b = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            copy_to_host_buffer(a, b)
            self.comm.ssend(b, dest, tag)

    def send(self, a, dest, tag=0, block=True):
        if isinstance(a, np.ndarray):
            return self.comm.send(a, dest, tag, block)
        if block:
            b = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            copy_to_host_buffer(a, b)
            return self.comm.send(b, dest, tag, True)
        b = a.get()
        request = self.comm.send(b, dest, tag, False)
        return CuPyRequest(request, b)

    def alltoallv(self,
                  fro, ssizes, soffsets,
                  to, rsizes, roffsets,
                  fast_32bit: int = 0):
        if self.size == 1:
            sc = int(ssizes[0])
            rc = int(rsizes[0])
            if sc < 0 or sc != rc:
                raise ValueError(
                    f'alltoallv: mismatched counts {sc} != {rc}')
            if sc == 0:
                return
            if not fro.flags.c_contiguous or not to.flags.c_contiguous:
                raise ValueError(
                    'alltoallv: send and recv buffers must be C-contiguous')
            sd = int(soffsets[0])
            rd = int(roffsets[0])
            if (sd < 0 or rd < 0 or
                    sd + sc > fro.size or rd + rc > to.size):
                raise ValueError(
                    'alltoallv: offset/count out of buffer bounds')
            src = fro.ravel()[sd:sd + sc]
            dst = to.ravel()[rd:rd + rc]
            overlaps = False
            if isinstance(src, np.ndarray) and isinstance(dst, np.ndarray):
                overlaps = bool(np.shares_memory(src, dst))
            elif (not isinstance(src, np.ndarray) and
                  not isinstance(dst, np.ndarray)):
                s_ptr = int(src.data.ptr)
                d_ptr = int(dst.data.ptr)
                s_end = s_ptr + int(src.nbytes)
                d_end = d_ptr + int(dst.nbytes)
                overlaps = (s_ptr < d_end and d_ptr < s_end)
            if overlaps:
                if (isinstance(src, np.ndarray) ==
                        isinstance(dst, np.ndarray) and
                        src.dtype == dst.dtype and
                        ((isinstance(src, np.ndarray) and
                          src.ctypes.data == dst.ctypes.data) or
                         (not isinstance(src, np.ndarray) and
                          int(src.data.ptr) == int(dst.data.ptr)))):
                    return
                dst[...] = src.copy()
            else:
                _copy_local_array(src, dst)
            return
        use_fast = (fast_32bit and
                    getattr(self.comm, 'backend', None) == 'cgpaw')
        if isinstance(fro, np.ndarray) and isinstance(to, np.ndarray):
            if use_fast:
                self.comm.alltoallv(fro, ssizes, soffsets,
                                    to, rsizes, roffsets, 1)
            else:
                self.comm.alltoallv(fro, ssizes, soffsets,
                                    to, rsizes, roffsets)
            return
        if isinstance(fro, np.ndarray):
            fro_host = fro
        else:
            fro_host = get_pinned_staging_buffer(
                fro.shape, fro.dtype, slot=0)
            copy_to_host_buffer(fro, fro_host)
        to_host = (to if isinstance(to, np.ndarray)
                   else get_pinned_staging_buffer(
                       to.shape, to.dtype, slot=1))
        if use_fast:
            self.comm.alltoallv(fro_host, ssizes, soffsets,
                                to_host, rsizes, roffsets, 1)
        else:
            self.comm.alltoallv(fro_host, ssizes, soffsets,
                                to_host, rsizes, roffsets)
        if not isinstance(to, np.ndarray):
            copy_from_host_buffer(to, to_host)

    def ialltoallv(self,
                   fro, ssizes, soffsets,
                   to, rsizes, roffsets,
                   fast_32bit: int = 0):
        if self.size == 1 or not hasattr(self.comm, 'ialltoallv'):
            self.alltoallv(fro, ssizes, soffsets, to, rsizes, roffsets,
                           fast_32bit=fast_32bit)
            return _CompletedRequest()
        use_fast = (fast_32bit and
                    getattr(self.comm, 'backend', None) == 'cgpaw')
        if isinstance(fro, np.ndarray) and isinstance(to, np.ndarray):
            if use_fast:
                return self.comm.ialltoallv(fro, ssizes, soffsets,
                                            to, rsizes, roffsets, 1)
            return self.comm.ialltoallv(fro, ssizes, soffsets,
                                        to, rsizes, roffsets)

        # Always post MPI_Ialltoallv collectively across all ranks: never fall
        # back rank-locally to blocking alltoallv on pool exhaustion or uneven
        # rank-local buffer sizes (would deadlock against peers).
        lease = _acquire_async_pinned_pair(
            fro.shape, fro.dtype, to.shape, to.dtype)
        lease_idx = None
        s_slot = None
        r_slot = None
        if lease is not None:
            lease_idx, s_slot, r_slot = lease
        try:
            if isinstance(fro, np.ndarray):
                fro_host = fro
            else:
                fro_host = (s_slot.get(fro.shape, fro.dtype)
                            if s_slot is not None
                            else alloc_pinned_empty(fro.shape, fro.dtype))
                copy_to_host_buffer(fro, fro_host)
            if isinstance(to, np.ndarray):
                to_host = to
                recv_target = None
            else:
                to_host = (r_slot.get(to.shape, to.dtype)
                           if r_slot is not None
                           else alloc_pinned_empty(to.shape, to.dtype))
                recv_target = to
            if use_fast:
                raw_req = self.comm.ialltoallv(fro_host, ssizes, soffsets,
                                               to_host, rsizes, roffsets, 1)
            else:
                raw_req = self.comm.ialltoallv(fro_host, ssizes, soffsets,
                                               to_host, rsizes, roffsets)
        except BaseException:
            if lease_idx is not None:
                _release_async_pinned_pair(lease_idx)
            raise
        return CuPyAsyncAlltoallvRequest(
            self.comm, raw_req, fro_host, to_host, recv_target,
            lease_idx, r_slot if recv_target is not None else None)

    def sendreceive(self, a, dest, b, src, sendtag=123, recvtag=123):
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            return self.comm.sendreceive(
                a, dest, b, src, sendtag=sendtag, recvtag=recvtag)
        if isinstance(a, np.ndarray):
            a_host = a
        else:
            a_host = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            copy_to_host_buffer(a, a_host)
        b_host = (b if isinstance(b, np.ndarray)
                  else get_pinned_staging_buffer(b.shape, b.dtype, slot=1))
        res = self.comm.sendreceive(
            a_host, dest, b_host, src, sendtag=sendtag, recvtag=recvtag)
        if not isinstance(b, np.ndarray):
            copy_from_host_buffer(b, b_host)
        return res

    def wait(self, request):
        if isinstance(request, (_CompletedRequest, CuPyAsyncAlltoallvRequest)):
            return request.wait()
        if not isinstance(request, CuPyRequest):
            return self.comm.wait(request)
        self.comm.wait(request.request)
        if request.target is not None:
            copy_from_host_buffer(request.target, request.buffer)
            request.target = None

    def waitall(self, requests):
        async_reqs = [r for r in requests
                      if isinstance(r, (_CompletedRequest,
                                        CuPyAsyncAlltoallvRequest))]
        other_reqs = [r for r in requests
                      if not isinstance(r, (_CompletedRequest,
                                            CuPyAsyncAlltoallvRequest))]
        if other_reqs:
            raw = [r.request if isinstance(r, CuPyRequest) else r
                   for r in other_reqs]
            self.comm.waitall(raw)
            for request in other_reqs:
                if (isinstance(request, CuPyRequest) and
                        request.target is not None):
                    copy_from_host_buffer(request.target, request.buffer)
                    request.target = None
        for r in async_reqs:
            r.wait()

    def test(self, request):
        if isinstance(request, (_CompletedRequest, CuPyAsyncAlltoallvRequest)):
            return request.test()
        if not isinstance(request, CuPyRequest):
            return self.comm.test(request)
        done = self.comm.test(request.request)
        if done and request.target is not None:
            copy_from_host_buffer(request.target, request.buffer)
            request.target = None
        return done

    def testall(self, requests):
        raw = [r.request if isinstance(r, CuPyRequest) else r
               for r in requests]
        done = self.comm.testall(raw)
        if done:
            for request in requests:
                if isinstance(request, CuPyRequest) and (
                        request.target is not None):
                    copy_from_host_buffer(request.target, request.buffer)
                    request.target = None
        return done

    def barrier(self):
        self.comm.barrier()

    def abort(self, errcode):
        return self.comm.abort(errcode)

    def name(self):
        return self.comm.name()

    def compare(self, othercomm):
        other = othercomm.comm if isinstance(othercomm, CuPyMPI) else othercomm
        return self.comm.compare(other)

    def translate_ranks(self, other, ranks):
        other = other.comm if isinstance(other, CuPyMPI) else other
        return self.comm.translate_ranks(other, ranks)

    def get_members(self):
        return self.comm.get_members()

    def get_c_object(self):
        return self.comm.get_c_object()

    def new_communicator(self, ranks):
        sub = self.comm.new_communicator(ranks)
        return CuPyMPI(sub) if sub is not None else None


class CuPyRequest:
    def __init__(self, request, buffer, target=None):
        self.request = request
        self.buffer = buffer
        self.target = target
