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

    def get(self, shape, dtype) -> np.ndarray:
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
        array.set(host_buf)
    else:
        array.set(host_buf)


class CuPyMPI:
    """Quick'n'dirty wrapper to make things work without a GPU-aware MPI."""
    def __init__(self, comm):
        self.comm = comm
        self.rank = comm.rank
        self.size = comm.size

    def __repr__(self):
        return f'CuPyMPI({self.comm})'

    def sum(self, array, root=-1):
        if isinstance(array, np.ndarray):
            self.comm.sum(array, root)
            return
        a = get_pinned_staging_buffer(array.shape, array.dtype, slot=0)
        copy_to_host_buffer(array, a)
        self.comm.sum(a, root)
        if root == -1 or root == self.rank:
            copy_from_host_buffer(array, a)

    def sum_scalar(self, a, root=-1):
        return self.comm.sum_scalar(a, root)

    def min_scalar(self, a, root=-1):
        return self.comm.min_scalar(a, root)

    def max_scalar(self, a, root=-1):
        return self.comm.max_scalar(a, root)

    def max(self, array, root=-1):
        if isinstance(array, np.ndarray):
            self.comm.max(array, root)
            return
        a = get_pinned_staging_buffer(array.shape, array.dtype, slot=0)
        copy_to_host_buffer(array, a)
        self.comm.max(a, root)
        if root == -1 or root == self.rank:
            copy_from_host_buffer(array, a)

    def all_gather(self, a, b):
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

    def gather(self, a, rank, b):
        if isinstance(a, np.ndarray):
            self.comm.gather(a, rank, b)
        else:
            a_host = get_pinned_staging_buffer(a.shape, a.dtype, slot=0)
            copy_to_host_buffer(a, a_host)
            if rank == self.rank:
                c = get_pinned_staging_buffer(b.shape, b.dtype, slot=1)
            else:
                c = None
            self.comm.gather(a_host, rank, c)
            if rank == self.rank:
                copy_from_host_buffer(b, c)

    def scatter(self, fro, to, root=0):
        if isinstance(to, np.ndarray):
            self.comm.scatter(fro, to, root)
            return
        b = get_pinned_staging_buffer(to.shape, to.dtype, slot=1)
        if self.rank == root:
            a = get_pinned_staging_buffer(fro.shape, fro.dtype, slot=0)
            copy_to_host_buffer(fro, a)
        else:
            a = None
        self.comm.scatter(a, b, root)
        copy_from_host_buffer(to, b)

    def broadcast(self, a, root):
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
                  to, rsizes, roffsets):
        if isinstance(fro, np.ndarray) and isinstance(to, np.ndarray):
            self.comm.alltoallv(fro, ssizes, soffsets, to, rsizes, roffsets)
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
        self.comm.alltoallv(fro_host, ssizes, soffsets,
                            to_host, rsizes, roffsets)
        if not isinstance(to, np.ndarray):
            copy_from_host_buffer(to, to_host)

    def wait(self, request):
        if not isinstance(request, CuPyRequest):
            return self.comm.wait(request)
        self.comm.wait(request.request)
        if request.target is not None:
            request.target.set(request.buffer)

    def waitall(self, requests):
        self.comm.waitall([request.request for request in requests])
        for request in requests:
            if request.target is not None:
                request.target.set(request.buffer)

    def barrier(self):
        self.comm.barrier()

    def get_c_object(self):
        return self.comm.get_c_object()

    def new_communicator(self, ranks):
        return self.comm.new_communicator(ranks)


class CuPyRequest:
    def __init__(self, request, buffer, target=None):
        self.request = request
        self.buffer = buffer
        self.target = target
