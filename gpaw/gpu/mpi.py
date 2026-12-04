import numpy as np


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
        a = array.get()
        self.comm.sum(a, root)
        array.set(a)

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
        a = array.get()
        self.comm.max(a, root)
        array.set(a)

    def all_gather(self, a, b):
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            self.comm.all_gather(a, b)
            return
        a_host = a if isinstance(a, np.ndarray) else a.get()
        b_host = b if isinstance(b, np.ndarray) else np.empty(b.shape, b.dtype)
        self.comm.all_gather(a_host, b_host)
        if not isinstance(b, np.ndarray):
            b.set(b_host)

    def gather(self, a, rank, b):
        if isinstance(a, np.ndarray):
            self.comm.gather(a, rank, b)
        else:
            if rank == self.rank:
                c = np.empty(b.shape, b.dtype)
            else:
                c = None
            self.comm.gather(a.get(), rank, c)
            if rank == self.rank:
                b.set(c)

    def scatter(self, fro, to, root=0):
        if isinstance(to, np.ndarray):
            self.comm.scatter(fro, to, root)
            return
        b = np.empty(to.shape, to.dtype)
        if self.rank == root:
            a = fro.get()
        else:
            a = None
        self.comm.scatter(a, b, root)
        to.set(b)

    def broadcast(self, a, root):
        if isinstance(a, np.ndarray):
            self.comm.broadcast(a, root)
            return
        b = a.get()
        self.comm.broadcast(b, root)
        a.set(b)

    def receive(self, a, src, tag=0, block=True):
        if isinstance(a, np.ndarray):
            return self.comm.receive(a, src, tag, block)
        b = np.empty(a.shape, a.dtype)
        req = self.comm.receive(b, src, tag, block)
        if block:
            a.set(b)
            return
        return CuPyRequest(req, b, a)

    def ssend(self, a, dest, tag):
        if isinstance(a, np.ndarray):
            self.comm.ssend(a, dest, tag)
        else:
            self.comm.ssend(a.get(), dest, tag)

    def send(self, a, dest, tag=0, block=True):
        if isinstance(a, np.ndarray):
            return self.comm.send(a, dest, tag, block)
        b = a.get()
        request = self.comm.send(b, dest, tag, block)
        if not block:
            return CuPyRequest(request, b)

    def alltoallv(self,
                  fro, ssizes, soffsets,
                  to, rsizes, roffsets):
        if isinstance(fro, np.ndarray) and isinstance(to, np.ndarray):
            self.comm.alltoallv(fro, ssizes, soffsets, to, rsizes, roffsets)
            return
        fro_host = fro if isinstance(fro, np.ndarray) else fro.get()
        to_host = (to if isinstance(to, np.ndarray)
                   else np.empty(to.shape, to.dtype))
        self.comm.alltoallv(fro_host, ssizes, soffsets,
                            to_host, rsizes, roffsets)
        if not isinstance(to, np.ndarray):
            to.set(to_host)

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
