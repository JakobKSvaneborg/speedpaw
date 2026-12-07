from functools import cache, cached_property

import numpy as np


@cache
def _mpi4py_major_version() -> int:
    import mpi4py
    return int(mpi4py.__version__.split('.')[0])


def maybe_sync(arr):
    from gpaw.gpu import cupy, cupy_is_fake
    if not cupy_is_fake and isinstance(arr, cupy.ndarray):
        cupy.cuda.runtime.deviceSynchronize()


class MPI4PYWrapper:
    backend = 'mpi4py'

    def __init__(self, comm, parent=None):
        self.comm = comm
        self.size = comm.size
        self.rank = comm.rank
        self.parent = parent  # XXX check C-object against comm.parent?

    def __del__(self):
        # Communicators passed to the root wrapper are borrowed (and may be
        # predefined communicators such as MPI.COMM_WORLD).  A communicator
        # with a parent was created by new_communicator() and is ours to free.
        if self.parent is not None and not self._MPI.Is_finalized():
            self.comm.Free()

    def __repr__(self):
        return f'MPIComm({self.rank}/{self.size})'

    @cached_property
    def _MPI(self):
        import mpi4py.MPI

        return mpi4py.MPI

    def new_communicator(self, ranks):
        comm = self.comm.Create(self.comm.group.Incl(ranks))
        if self.comm.rank in ranks:
            return MPI4PYWrapper(comm, parent=self)
        else:
            # This cpu is not in the new communicator:
            return None

    def max_scalar(self, a, root=-1):
        return self.sum_scalar(a, root=root, _op=self._MPI.MAX)

    def min_scalar(self, a, root=-1):
        return self.sum_scalar(a, root=root, _op=self._MPI.MIN)

    def sum_scalar(self, a, root=-1, _op=None):
        assert isinstance(a, (int, float, complex))
        if self.size == 1:
            return a
        if _op is None:
            _op = self._MPI.SUM
        if root == -1:
            return self.comm.allreduce(a, op=_op)
        else:
            return self.comm.reduce(a, root=root, op=_op)

    def sum(self, a, root=-1, _op=None):
        if self.size == 1:
            return
        if _op is None:
            _op = self._MPI.SUM

        maybe_sync(a)
        if root == -1:
            self.comm.Allreduce(self._MPI.IN_PLACE, a, op=_op)
        else:
            if root == self.rank:
                self.comm.Reduce(self._MPI.IN_PLACE, a, root=root, op=_op)
            else:
                self.comm.Reduce(a, None, root=root, op=_op)

    def max(self, a, root=-1):
        self.sum(a, root=root, _op=self._MPI.MAX)

    def min(self, a, root=-1):
        self.sum(a, root=root, _op=self._MPI.MIN)

    def product(self, a, root=-1):
        self.sum(a, root=root, _op=self._MPI.PROD)

    def scatter(self, a, b, root):
        maybe_sync(a)
        self.comm.Scatter(a, b, root)

    def alltoallv(self, sbuffer, scounts, sdispls, rbuffer, rcounts, rdispls):
        if self.size == 1:
            sc = int(scounts[0])
            rc = int(rcounts[0])
            if sc < 0 or sc != rc:
                raise ValueError(
                    f'alltoallv: mismatched counts {sc} != {rc}')
            if sc == 0:
                return
            if (not sbuffer.flags.c_contiguous or
                    not rbuffer.flags.c_contiguous):
                raise ValueError(
                    'alltoallv: send and recv buffers must be C-contiguous')
            sd = int(sdispls[0])
            rd = int(rdispls[0])
            if (sd < 0 or rd < 0 or
                    sd + sc > sbuffer.size or rd + rc > rbuffer.size):
                raise ValueError(
                    'alltoallv: offset/count out of buffer bounds')
            src = sbuffer.ravel()[sd:sd + sc]
            dst = rbuffer.ravel()[rd:rd + rc]
            if (isinstance(src, np.ndarray) and
                    isinstance(dst, np.ndarray) and
                    np.shares_memory(src, dst)):
                if (src.dtype == dst.dtype and
                        src.ctypes.data == dst.ctypes.data):
                    return
                dst[...] = src.copy()
            elif sbuffer is rbuffer:
                if sd != rd:
                    dst[...] = src.copy()
            else:
                dst[...] = src
            return
        maybe_sync(sbuffer)
        if (isinstance(sbuffer, np.ndarray) and
                isinstance(rbuffer, np.ndarray) and
                sbuffer.nbytes > 0 and rbuffer.nbytes > 0):
            s_beg = sbuffer.ctypes.data
            s_end = s_beg + sbuffer.nbytes
            r_beg = rbuffer.ctypes.data
            r_end = r_beg + rbuffer.nbytes
            if s_beg < r_end and r_beg < s_end:
                sbuffer = sbuffer.copy()
        elif sbuffer is rbuffer:
            sbuffer = sbuffer.copy()
        sc_arr = np.asarray(scounts)
        sd_arr = np.asarray(sdispls)
        if np.any((sc_arr == 0) & (sd_arr != 0)):
            sdispls = np.where(sc_arr > 0, sd_arr, 0)
        rc_arr = np.asarray(rcounts)
        rd_arr = np.asarray(rdispls)
        if np.any((rc_arr == 0) & (rd_arr != 0)):
            rdispls = np.where(rc_arr > 0, rd_arr, 0)
        self.comm.Alltoallv((sbuffer, (scounts, sdispls), sbuffer.dtype.char),
                            (rbuffer, (rcounts, rdispls), rbuffer.dtype.char))

    def all_gather(self, a, b):
        maybe_sync(a)
        self.comm.Allgather(a, b)

    def gather(self, a, root, b=None):
        maybe_sync(a)
        self.comm.Gather(a, b, root)

    def broadcast(self, a, root):
        if self.size == 1:
            return
        maybe_sync(a)
        self.comm.Bcast(a, root)

    def sendreceive(self, a, dest, b, src, sendtag=123, recvtag=123):
        maybe_sync(a)
        return self.comm.Sendrecv(a, dest, sendtag, b, src, recvtag)

    def send(self, a, dest, tag=123, block=True):
        maybe_sync(a)
        if block:
            self.comm.Send(a, dest, tag)
        else:
            return self.comm.Isend(a, dest, tag)

    def ssend(self, a, dest, tag=123):
        maybe_sync(a)
        return self.comm.Ssend(a, dest, tag)

    def receive(self, a, src, tag=123, block=True):
        maybe_sync(a)
        if block:
            self.comm.Recv(a, src, tag)
        else:
            return self.comm.Irecv(a, src, tag)

    def test(self, request):
        return request.test()

    def testall(self, requests):
        return self._MPI.Request.testall(requests)

    def wait(self, request):
        request.wait()

    def waitall(self, requests):
        self._MPI.Request.waitall(requests)

    def name(self):
        return self.comm.Get_name()

    def barrier(self):
        self.comm.barrier()

    def abort(self, errcode):
        self.comm.Abort(errcode)

    def compare(self, othercomm):
        if _mpi4py_major_version() >= 4:
            code = self.comm.Compare(othercomm.comm)
        else:
            # mpi4py < 4: Compare is a class method
            code = self.comm.Compare(self.comm, othercomm.comm)
        if code == self._MPI.IDENT:
            return 'ident'
        elif code == self._MPI.CONGRUENT:
            return 'congruent'
        elif code == self._MPI.SIMILAR:
            return 'similar'
        elif code == self._MPI.UNEQUAL:
            return 'unequal'
        else:
            raise ValueError(f'Unknown compare code {code}')

    def translate_ranks(self, other, ranks):
        group = self.comm.Get_group()
        other_group = other.comm.Get_group()
        if _mpi4py_major_version() >= 4:
            translated = group.Translate_ranks(ranks, other_group)
        else:
            # mpi4py < 4: Translate_ranks is a class method
            translated = group.Translate_ranks(group, ranks, other_group)
        other_group.Free()
        group.Free()
        return np.array(translated)

    def get_members(self):
        return self.translate_ranks(self.parent, np.arange(self.size))

    def get_c_object(self):
        return self._MPI._addressof(self.comm)
