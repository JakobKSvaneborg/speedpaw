from __future__ import annotations

import hashlib
import numbers
from collections import OrderedDict
from collections.abc import Sequence, Iterable
from typing import Literal, overload

import numpy as np

from gpaw import debug
from gpaw.core.matrix import Matrix
from gpaw.gpu import XP, cupy_is_fake
from gpaw.gpu import cupy as cp
from gpaw.mpi import MPIComm, serial_comm
from gpaw.new import prod, zips
from gpaw.new.c import dH_aii_times_P_ani_gpu
from gpaw.typing import Array1D, ArrayLike1D
from gpaw.utilities import as_real_dtype


class AtomArraysLayout(XP):
    def __init__(self,
                 shapes: Sequence[int | tuple[int, ...]],
                 atomdist: AtomDistribution | MPIComm = serial_comm,
                 dtype=float,
                 xp=None):
        """Description of layout of atom arrays.

        Parameters
        ----------
        shapes:
            Shapse of arrays - one for each atom.
        atomdist:
            Distribution of atoms.
        dtype:
            Data-type (float or complex).
        """
        self.shape_a = [shape if isinstance(shape, tuple) else (shape,)
                        for shape in shapes]
        if not isinstance(atomdist, AtomDistribution):
            atomdist = AtomDistribution(np.zeros(len(shapes), int), atomdist)
        self.atomdist = atomdist
        self.dtype = np.dtype(dtype)
        super().__init__(xp or np)

        self.size = sum(prod(shape) for shape in self.shape_a)

        self.myindices = []
        self.mysize = 0
        I1 = 0
        for a in atomdist.indices:
            I2 = I1 + prod(self.shape_a[a])
            self.myindices.append((a, I1, I2))
            self.mysize += I2 - I1
            I1 = I2

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtomArraysLayout):
            return NotImplemented
        return (self.shape_a == other.shape_a and
                self.atomdist == other.atomdist and
                self.dtype == other.dtype and
                self.xp is other.xp)

    def __len__(self):
        return len(self.shape_a)

    def __repr__(self):
        return (f'AtomArraysLayout({self.shape_a}, {self.atomdist}, '
                f'{self.dtype}, xp={self.xp.__name__})')

    def new(self, atomdist=None, dtype=None, xp=None):
        """Create new AtomsArrayLayout object with new atomdist."""
        return AtomArraysLayout(self.shape_a,
                                atomdist or self.atomdist,
                                dtype or self.dtype,
                                xp or self.xp)

    def empty(self,
              dims: int | tuple[int, ...] = (),
              comm: MPIComm = serial_comm) -> AtomArrays:
        """Create new AtomArrays object.

        parameters
        ----------
        dims:
            Extra dimensions.
        comm:
            Distribute dimensions along this communicator.
        """
        return AtomArrays(self, dims, comm)

    def zeros(self,
              dims: int | tuple[int, ...] = (),
              comm: MPIComm = serial_comm) -> AtomArrays:
        aa = self.empty(dims, comm)
        aa.data[:] = 0.0
        return aa

    def sizes(self) -> tuple[list[dict[int, int]], Array1D]:
        """Compute array sizes for all ranks.

        >>> AtomArraysLayout([3, 4]).sizes()
        ([{0: 3, 1: 4}], array([7]))
        """
        comm = self.atomdist.comm
        size_ra: list[dict[int, int]] = [{} for _ in range(comm.size)]
        size_r = np.zeros(comm.size, int)
        for a, (rank, shape) in enumerate(zips(self.atomdist.rank_a,
                                               self.shape_a)):
            size = prod(shape)
            size_ra[rank][a] = size
            size_r[rank] += size
        return size_ra, size_r


class AtomDistribution:
    def __init__(self, ranks: ArrayLike1D, comm: MPIComm = serial_comm):
        """Atom-distribution.

        Parameters
        ----------
        ranks:
            List of ranks, one rank per atom.
        comm:
            MPI-communicator.
        """
        self.comm = comm
        self.rank_a = np.array(ranks)
        # convert from np.int64 -> int:
        self.indices = [int(a) for a in np.where(self.rank_a == comm.rank)[0]]

    def __bool__(self):
        return True

    def __len__(self) -> int:
        return len(self.rank_a)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtomDistribution):
            return NotImplemented
        return (self.rank_a == other.rank_a).all()

    @classmethod
    def from_number_of_atoms(cls,
                             natoms: int,
                             comm: MPIComm = serial_comm) -> AtomDistribution:
        """Distribute atoms evenly.

        >>> AtomDistribution.from_number_of_atoms(3).rank_a
        array([0, 0, 0])
        """
        blocksize = (natoms + comm.size - 1) // comm.size
        rank_a = np.empty(natoms, int)
        a1 = 0
        for rank in range(comm.size):
            a2 = a1 + blocksize
            rank_a[a1:a2] = rank
            if a2 >= natoms:
                break
            a1 = a2
        return cls(rank_a, comm)

    @classmethod
    def from_atom_indices(cls,
                          atom_indices: Sequence[int],
                          comm: MPIComm = serial_comm,
                          *,
                          natoms: int | None = None) -> AtomDistribution:
        """Create distribution from atom indices.

        >>> AtomDistribution.from_atom_indices([0, 1, 2]).rank_a
        array([0, 0, 0])
        """
        if natoms is None:
            local_max = max(atom_indices) if len(atom_indices) > 0 else -1
            natoms = (local_max if comm.size == 1
                      else comm.max_scalar(local_max)) + 1
        rank_a = np.zeros(natoms, int)  # type: ignore
        if comm.size > 1:
            rank_a[atom_indices] = comm.rank
            comm.sum(rank_a)
        return cls(rank_a, comm)

    def __repr__(self):
        return (f'AtomDistribution(ranks={self.rank_a}, '
                f'comm={self.comm.rank}/{self.comm.size})')

    def gather(self):
        return AtomDistribution(np.zeros(len(self.rank_a), int))


class AtomArrays:
    def __init__(self,
                 layout: AtomArraysLayout,
                 dims: int | Sequence[int] = (),
                 comm: MPIComm = serial_comm,
                 data: np.ndarray | None = None):
        """AtomArrays object.

        parameters
        ----------
        layout:
            Layout-description.
        dims:
            Extra dimensions.
        comm:
            Distribute dimensions along this communicator.
        data:
            Data array for storage.
        """
        myshape = (layout.mysize,)
        domain_comm = layout.atomdist.comm
        dtype = layout.dtype

        self.myshape = myshape
        self.comm = comm
        self.domain_comm = domain_comm

        if isinstance(dims, Iterable):
            self.dims = tuple(dims)
        else:
            self.dims = (dims,)  # convert int to tuple

        if self.dims:
            d1, d2 = self.my_slice()
            mydims0 = d2 - d1
            self.mydims = (mydims0,) + self.dims[1:]
        else:
            self.mydims = ()

        fullshape = self.mydims + self.myshape

        if data is not None:
            if data.shape != fullshape:
                raise ValueError(
                    f'Bad shape for data: {data.shape} != {fullshape}')
            if data.dtype != dtype:
                raise ValueError(
                    f'Bad dtype for data: {data.dtype} != {dtype}')
        else:
            data = layout.xp.empty(fullshape, dtype)

        self.data = data
        self._matrix: Matrix | None = None  # matrix view

        self.layout = layout
        self._arrays = {}
        for a, I1, I2 in layout.myindices:
            self._arrays[a] = self.data[..., I1:I2].reshape(
                self.mydims + layout.shape_a[a])

    def __len__(self) -> int:
        return len(self.layout)

    def my_slice(self) -> tuple[int, int]:
        mydims0 = (self.dims[0] + self.comm.size - 1) // self.comm.size
        d1 = min(self.comm.rank * mydims0, self.dims[0])
        d2 = min((self.comm.rank + 1) * mydims0, self.dims[0])
        return d1, d2

    def __repr__(self):
        txt = f'AtomArrays({self.layout}, dims={self.dims}'
        if self.comm.size > 1:
            txt += f', comm={self.comm.rank}/{self.comm.size}'
        return txt + ')'

    @property
    def matrix(self) -> Matrix:
        if self._matrix is not None:
            return self._matrix

        shape = (self.dims[0], prod(self.dims[1:]) * prod(self.myshape))
        myshape = (self.mydims[0], prod(self.mydims[1:]) * prod(self.myshape))
        dist = (self.comm, -1, 1)

        data = self.data.reshape(myshape)
        self._matrix = Matrix(*shape, data=data, dist=dist)

        return self._matrix

    def new(self, *, comm='inherit', layout=None, data=None, xp=None,
            dtype=None):
        """Create new AtomArrays object of same kind.

        Parameters
        ----------
        layout:
            Layout-description.
        data:
            Array to use for storage.
        """
        if xp is not None:
            assert layout is None
            assert data is None
            if self.layout.xp is not xp:
                layout = self.layout.new(xp=xp)
        if dtype is not None:
            assert layout is None
            if dtype != self.layout.dtype:
                layout = self.layout.new(dtype=dtype)
        comm = self.comm if comm == 'inherit' else (comm or serial_comm)
        return AtomArrays(layout or self.layout,
                          self.dims,
                          comm=comm,
                          data=data)

    def to_cpu(self):
        if self.layout.xp is np:
            return self
        return self.new(layout=self.layout.new(xp=np),
                        data=cp.asnumpy(self.data))

    def to_xp(self, xp):
        if self.layout.xp is xp:
            assert xp is np, 'cp -> cp should not be needed!'
            return self
        if xp is np:
            return self.new(layout=self.layout.new(xp=np),
                            data=cp.asnumpy(self.data))
        return self.new(layout=self.layout.new(xp=cp),
                        data=cp.asarray(self.data))

    @overload
    def __getitem__(self, a: int) -> np.ndarray:
        ...

    @overload
    def __getitem__(self, a: tuple) -> AtomArrays:
        ...

    def __getitem__(self, a):
        if isinstance(a, numbers.Integral):
            return self._arrays[a]
        assert len(self.dims) >= 1
        a0, a1 = a
        assert a0 == slice(None)
        data = self.data[a1]
        a_ai = AtomArrays(self.layout, dims=data.shape[:-1], data=data)
        return a_ai

    def copy(self):
        return self.new(data=self.data.copy())

    def get(self, a):
        return self._arrays.get(a)

    def __setitem__(self, a, value):
        self._arrays[a][:] = value

    def __contains__(self, a):
        return a in self._arrays

    def items(self):
        return self._arrays.items()

    def keys(self):
        return self._arrays.keys()

    def values(self):
        return self._arrays.values()

    def __iter__(self):
        return self._arrays.keys()

    @overload
    def gather(self, broadcast: Literal[False] = False, copy: bool = False
               ) -> AtomArrays | None:
        ...

    @overload
    def gather(self, broadcast: Literal[True], copy: bool = False
               ) -> AtomArrays:
        ...

    def gather(self, broadcast=False, copy=False):
        """Gather all atoms on master."""
        comm = self.layout.atomdist.comm
        if comm.size == 1:
            if copy:
                aa = self.new()
                aa.data[:] = self.data
                return aa
            return self

        if comm.rank == 0 or broadcast:
            aa = self.new(layout=self.layout.new(atomdist=serial_comm))
        else:
            aa = None

        if comm.rank == 0:
            size_ra, size_r = self.layout.sizes()
            n = prod(self.mydims)
            m = size_r.max()
            buffer = self.layout.xp.empty(n * m, self.layout.dtype)
            for rank in range(1, comm.size):
                buf = buffer[:n * size_r[rank]].reshape((n, size_r[rank]))
                comm.receive(buf, rank)
                b1 = 0
                for a, size in size_ra[rank].items():
                    b2 = b1 + size
                    A = aa[a]
                    A[:] = buf[:, b1:b2].reshape(A.shape)
                    b1 = b2
            for a, array in self._arrays.items():
                aa[a] = array
        else:
            comm.send(self.data, 0)

        if broadcast:
            comm.broadcast(aa.data, 0)

        return aa

    def gathergather(self) -> AtomArrays | None:
        """Gather all atoms and extra dimensions on master."""
        a_axi = self.gather()  # gather a (atoms)
        if a_axi is not None:
            m_xI = a_axi.matrix.gather()  # gather x
            if m_xI is not None:
                data = m_xI.data.reshape(self.dims + (-1,))
                return AtomArrays(a_axi.layout, self.dims,
                                  data=data)
        return None

    def scatter_from(self,
                     data: np.ndarray | AtomArrays | None = None) -> None:
        """Scatter atoms."""
        if isinstance(data, AtomArrays):
            data = data.data
        comm = self.layout.atomdist.comm
        xp = self.layout.xp
        if comm.size == 1:
            assert data is not None
            self.data[:] = data
            return

        if comm.rank != 0:
            comm.receive(self.data, 0, 42)
            return

        size_ra, size_r = self.layout.sizes()
        aa = self.new(layout=self.layout.new(atomdist=serial_comm),
                      data=data)
        requests = []
        for rank, (totsize, size_a) in enumerate(zips(size_r, size_ra)):
            if rank != 0:
                buf = xp.empty(self.mydims + (totsize,), self.layout.dtype)
                b1 = 0
                for a, size in size_a.items():
                    b2 = b1 + size
                    buf[..., b1:b2] = aa[a].reshape(self.mydims + (size,))
                    b1 = b2
                request = comm.send(buf, rank, 42, False)
                # Remember to store a reference to the
                # send buffer (buf) so that is isn't
                # deallocated
                requests.append((request, buf))
            else:
                for a in size_a:
                    self[a] = aa[a]

        for request, _ in requests:
            comm.wait(request)

    def scatter_everything_from(self,
                                a_axi: AtomArrays | None = None) -> None:
        """Scatter atoms and extra dimension."""
        b_axi = self.new(comm=None)
        b_axi.scatter_from(a_axi)
        b_axi.matrix.redist(self.matrix)

    def to_lower_triangle(self):
        """Convert `N*N` matrices to `N*(N+1)/2` vectors.

        >>> a = AtomArraysLayout([(3, 3)]).empty()
        >>> a[0][:] = [[11, 12, 13],
        ...            [12, 22, 23],
        ...            [13, 23, 33]]
        >>> a.to_lower_triangle()[0]
        array([11., 12., 22., 13., 23., 33.])
        """
        shape_a = []
        for i1, i2 in self.layout.shape_a:
            assert i1 == i2
            shape_a.append((i1 * (i1 + 1) // 2,))
        xp = self.layout.xp
        layout = AtomArraysLayout(shape_a,
                                  self.layout.atomdist,
                                  dtype=self.layout.dtype,
                                  xp=xp)
        a_axp = layout.empty(self.dims)
        for a_xii, a_xp in zips(self.values(), a_axp.values()):
            i = a_xii.shape[-1]
            L = xp.tril_indices(i)
            for a_p, a_ii in zips(a_xp.reshape((-1, i * (i + 1) // 2)),
                                  a_xii.reshape((-1, i, i))):
                a_p[:] = a_ii[L]

        return a_axp

    def to_full(self):
        r"""Convert `N(N+1)/2` vectors to `N\times N` matrices.

        >>> a = AtomArraysLayout([6]).empty()
        >>> a[0][:] = [1, 2, 3, 4, 5, 6]
        >>> a.to_full()[0]
        array([[1., 2., 4.],
               [2., 3., 5.],
               [4., 5., 6.]])
        """
        shape_a = []
        for (p,) in self.layout.shape_a:
            i = int((2 * p + 0.25)**0.5)
            shape_a.append((i, i))
        layout = AtomArraysLayout(shape_a,
                                  self.layout.atomdist,
                                  self.layout.dtype)
        a_axii = layout.empty(self.dims)
        for a_xp, a_xii in zips(self.values(), a_axii.values()):
            i = a_xii.shape[-1]
            a_xii[(...,) + np.tril_indices(i)] = a_xp
            u = (...,) + np.triu_indices(i, 1)
            a_xii[u] = np.swapaxes(a_xii, -1, -2)[u].conj()
        return a_axii

    def moved(self, atomdist):
        if (self.layout.atomdist.rank_a == atomdist.rank_a).all():
            return self
        assert self.comm.size == 1
        layout = self.layout.new(atomdist=atomdist)
        new = layout.empty(self.dims)
        comm = atomdist.comm
        xp = self.layout.xp
        requests = []
        for a, I1, I2 in self.layout.myindices:
            r = layout.atomdist.rank_a[a]
            if r == comm.rank:
                new[a][:] = self[a]
            else:
                requests.append(comm.send(xp.ascontiguousarray(self[a]),
                                          r, block=False))

        for a, I1, I2 in layout.myindices:
            r = self.layout.atomdist.rank_a[a]
            if r != comm.rank:
                target = new[a]
                buf = xp.empty_like(target)
                comm.receive(buf, r)
                target[:] = buf

        comm.waitall(requests)
        return new

    def redist(self,
               atomdist: AtomDistribution,
               comm1: MPIComm,
               comm2: MPIComm) -> AtomArrays:
        layout = self.layout.new(atomdist=atomdist)
        result = layout.empty(dims=self.dims)
        if comm1.rank == 0:
            a = self.gather()
        else:
            a = None
        if comm2.rank == 0:
            result.scatter_from(a)
        comm2.broadcast(result.data, 0)
        return result

    def block_diag_multiply(self,
                            block_diag_matrix_axii: AtomArrays,
                            out_ani: AtomArrays,
                            index: int | None = None) -> None:
        """Multiply by block diagonal matrix.

        with A, B and C referring to ``self``, ``block_diag_matrix_axii`` and
        ``out_ani``:::

            --  a   a      a
            >  A   B   -> C
            --  ni  ij     nj
            i

        If index is not None, ``block_diag_matrix_axii`` must have an extra
        dimension: :math:`B_{ij}^{ax}` and x=index is used.
        """
        if debug:
            assert self.layout == out_ani.layout
            assert (block_diag_matrix_axii.layout.atomdist ==
                    self.layout.atomdist)

        xp = self.layout.xp
        if xp is np or np.iscomplexobj(block_diag_matrix_axii.data):
            if index is not None:
                block_diag_matrix_axii = block_diag_matrix_axii[:, index]
            for P_ni, dX_ii, out_ni in zips(self.values(),
                                            block_diag_matrix_axii.values(),
                                            out_ani.values()):
                out_ni[:] = P_ni @ dX_ii
            return

        ni_a = xp.array(
            [I2 - I1 for a, I1, I2 in self.layout.myindices],
            dtype=np.int32)
        data = block_diag_matrix_axii.data
        if index is not None:
            data = data[index]
        if self.data.size > 0:
            if (self.data.flags.c_contiguous and
                    out_ani.data.flags.c_contiguous):
                realdtype = as_real_dtype(self.data.dtype)
                nI = self.data.shape[-1]
                dH_aii_times_P_ani_gpu(
                    xp.asarray(data, dtype=realdtype),
                    ni_a,
                    self.data.reshape((-1, nI)),
                    out_ani.data.reshape((-1, nI)))
            else:
                if index is not None:
                    block_diag_matrix_axii = block_diag_matrix_axii[:, index]
                for P_ni, dX_ii, out_ni in zips(
                        self.values(),
                        block_diag_matrix_axii.values(),
                        out_ani.values()):
                    out_ni[:] = P_ni @ dX_ii


_SPARSE_BDP_FN = None
_SPARSE_BDP_CHECKED = False


def _get_sparse_block_diag_product_fn():
    global _SPARSE_BDP_FN, _SPARSE_BDP_CHECKED
    if _SPARSE_BDP_CHECKED:
        return _SPARSE_BDP_FN
    _SPARSE_BDP_CHECKED = True
    try:
        import gpaw.cgpaw as cgpaw
        lfc_factory = getattr(cgpaw, 'LFC', None)
        if lfc_factory is not None:
            dummy = lfc_factory(
                [],
                np.empty(0, dtype=np.intc),
                np.empty(0, dtype=np.intc),
                np.empty(0, dtype=np.intc),
                1.0,
                np.empty((0, 0), dtype=complex),
                False)
            _SPARSE_BDP_FN = getattr(
                type(dummy), 'sparse_block_diag_product', None)
    except Exception:
        _SPARSE_BDP_FN = None
    return _SPARSE_BDP_FN


_MAX_GPU_BDP_CHUNK_BYTES = 64 * 1024 * 1024
_GPU_SPARSE_BDP_KERNELS: dict[tuple[int, np.dtype], object] = {}
_SPARSE_TOPO_BY_ID: OrderedDict[tuple, tuple[dict, object]] = OrderedDict()
_SPARSE_TOPO_BY_HASH: OrderedDict[tuple, object] = OrderedDict()
_MAX_SPARSE_TOPO_CACHE = 16


def _get_gpu_sparse_bdp_kernel(xp, dtype: np.dtype):
    dt = np.dtype(dtype)
    key = (id(xp), dt)
    kern = _GPU_SPARSE_BDP_KERNELS.get(key)
    if kern is not None:
        return kern

    f64_atomic_helper = """
    __device__ __forceinline__ void gpaw_atomic_add_f64(
            double* addr, double val) {
    #if __CUDA_ARCH__ >= 600
        atomicAdd(addr, val);
    #else
        unsigned long long int* addr_ull = (unsigned long long int*)addr;
        unsigned long long int old = *addr_ull, assumed;
        do {
            assumed = old;
            old = atomicCAS(
                addr_ull, assumed,
                __double_as_longlong(val + __longlong_as_double(assumed)));
        } while (assumed != old);
    #endif
    }
    """

    if dt == np.float64:
        name = 'gpaw_sparse_bdp_scatter_f64'
        code = f"""
        {f64_atomic_helper}
        extern "C" __global__
        void {name}(
                const double* __restrict__ c_sub,
                const int* __restrict__ rows_r,
                const int* __restrict__ cols_c,
                double* __restrict__ out,
                int kc, int B_r, int B_c,
                int out_rows, int out_cols,
                long long stride_r, long long stride_c) {{
            long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long bc_tot = (long long)B_r * B_c;
            long long total = (long long)kc * bc_tot;
            if (idx >= total) return;
            int k = (int)(idx / bc_tot);
            long long rem = idx - (long long)k * bc_tot;
            int ir = (int)(rem / B_c);
            int ic = (int)(rem - (long long)ir * B_c);
            int r = rows_r[(long long)k * B_r + ir];
            if (r < 0 || r >= out_rows) return;
            int c = cols_c[(long long)k * B_c + ic];
            if (c < 0 || c >= out_cols) return;
            double val = c_sub[idx];
            if (val != 0.0) {{
                long long off = (long long)r * stride_r
                                + (long long)c * stride_c;
                gpaw_atomic_add_f64(&out[off], val);
            }}
        }}
        """
    elif dt == np.float32:
        name = 'gpaw_sparse_bdp_scatter_f32'
        code = f"""
        extern "C" __global__
        void {name}(
                const float* __restrict__ c_sub,
                const int* __restrict__ rows_r,
                const int* __restrict__ cols_c,
                float* __restrict__ out,
                int kc, int B_r, int B_c,
                int out_rows, int out_cols,
                long long stride_r, long long stride_c) {{
            long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long bc_tot = (long long)B_r * B_c;
            long long total = (long long)kc * bc_tot;
            if (idx >= total) return;
            int k = (int)(idx / bc_tot);
            long long rem = idx - (long long)k * bc_tot;
            int ir = (int)(rem / B_c);
            int ic = (int)(rem - (long long)ir * B_c);
            int r = rows_r[(long long)k * B_r + ir];
            if (r < 0 || r >= out_rows) return;
            int c = cols_c[(long long)k * B_c + ic];
            if (c < 0 || c >= out_cols) return;
            float val = c_sub[idx];
            if (val != 0.0f) {{
                long long off = (long long)r * stride_r
                                + (long long)c * stride_c;
                atomicAdd(&out[off], val);
            }}
        }}
        """
    elif dt == np.complex128:
        name = 'gpaw_sparse_bdp_scatter_c128'
        code = f"""
        {f64_atomic_helper}
        extern "C" __global__
        void {name}(
                const double* __restrict__ c_sub,
                const int* __restrict__ rows_r,
                const int* __restrict__ cols_c,
                double* __restrict__ out,
                int kc, int B_r, int B_c,
                int out_rows, int out_cols,
                long long stride_r, long long stride_c) {{
            long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long bc_tot = (long long)B_r * B_c;
            long long total = (long long)kc * bc_tot;
            if (idx >= total) return;
            int k = (int)(idx / bc_tot);
            long long rem = idx - (long long)k * bc_tot;
            int ir = (int)(rem / B_c);
            int ic = (int)(rem - (long long)ir * B_c);
            int r = rows_r[(long long)k * B_r + ir];
            if (r < 0 || r >= out_rows) return;
            int c = cols_c[(long long)k * B_c + ic];
            if (c < 0 || c >= out_cols) return;
            double re = c_sub[2 * idx];
            double im = c_sub[2 * idx + 1];
            long long off2 = 2 * ((long long)r * stride_r
                                  + (long long)c * stride_c);
            if (re != 0.0) gpaw_atomic_add_f64(&out[off2], re);
            if (im != 0.0) gpaw_atomic_add_f64(&out[off2 + 1], im);
        }}
        """
    elif dt == np.complex64:
        name = 'gpaw_sparse_bdp_scatter_c64'
        code = f"""
        extern "C" __global__
        void {name}(
                const float* __restrict__ c_sub,
                const int* __restrict__ rows_r,
                const int* __restrict__ cols_c,
                float* __restrict__ out,
                int kc, int B_r, int B_c,
                int out_rows, int out_cols,
                long long stride_r, long long stride_c) {{
            long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
            long long bc_tot = (long long)B_r * B_c;
            long long total = (long long)kc * bc_tot;
            if (idx >= total) return;
            int k = (int)(idx / bc_tot);
            long long rem = idx - (long long)k * bc_tot;
            int ir = (int)(rem / B_c);
            int ic = (int)(rem - (long long)ir * B_c);
            int r = rows_r[(long long)k * B_r + ir];
            if (r < 0 || r >= out_rows) return;
            int c = cols_c[(long long)k * B_c + ic];
            if (c < 0 || c >= out_cols) return;
            float re = c_sub[2 * idx];
            float im = c_sub[2 * idx + 1];
            long long off2 = 2 * ((long long)r * stride_r
                                  + (long long)c * stride_c);
            if (re != 0.0f) atomicAdd(&out[off2], re);
            if (im != 0.0f) atomicAdd(&out[off2 + 1], im);
        }}
        """
    else:
        return None

    kern = xp.RawKernel(code, name)
    _GPU_SPARSE_BDP_KERNELS[key] = kern
    return kern


class _SparseProjectorTopo:
    """Shared q-independent column-index topology for SparseAtomProjectors."""

    def __init__(self,
                 nao: int,
                 indices: tuple[int, ...],
                 ni_tuple: tuple[int, ...],
                 col_idx_a: dict[int, np.ndarray]):
        self.nao = nao
        self.indices = indices
        self.ni_tuple = ni_tuple
        self.col_idx_a = {}
        for a in indices:
            c = np.ascontiguousarray(col_idx_a[a], dtype=np.int32)
            if c.ndim != 1:
                raise ValueError(
                    f'col_idx_a[{a}] must be 1D, got shape {c.shape}')
            if len(c) > 0:
                if np.any(c[1:] <= c[:-1]):
                    raise ValueError(
                        f'col_idx_a[{a}] must be strictly increasing '
                        '(sorted and unique)')
                if int(c[0]) < 0 or int(c[-1]) >= nao:
                    raise ValueError(
                        f'col_idx_a[{a}] indices must be in [0, {nao})')
            self.col_idx_a[a] = c
        self.all_in_range = True
        self.col_xp_cache: dict[int, dict[int, object]] = {}
        self.proj_topo_cache: dict[int, list] = {}
        self.bdp_topo_cache: dict[tuple[int, int, int], tuple] = {}
        self.dh_gather_cache: dict[tuple, tuple] = {}

    def get_col_idx_xp(self, xp, fallback_col_idx_a: dict[int, np.ndarray]):
        if xp is np:
            return fallback_col_idx_a
        key = id(xp)
        cached = self.col_xp_cache.get(key)
        if cached is not None:
            return cached
        res = {a: xp.asarray(c) for a, c in fallback_col_idx_a.items()}
        self.col_xp_cache[key] = res
        return res


def _get_sparse_topo(nao: int,
                     layout: AtomArraysLayout,
                     col_idx_a: dict[int, np.ndarray]) -> _SparseProjectorTopo:
    indices = tuple(int(a) for a in layout.atomdist.indices)
    ni_tuple = tuple(int(prod(layout.shape_a[a])) for a in indices)
    id_key = (id(col_idx_a), nao, indices, ni_tuple)
    id_entry = _SPARSE_TOPO_BY_ID.get(id_key)
    if id_entry is not None and id_entry[0] is col_idx_a:
        _SPARSE_TOPO_BY_ID.move_to_end(id_key)
        return id_entry[1]

    parts = [np.ascontiguousarray(col_idx_a[a], dtype=np.int32)
             for a in indices]
    lengths = tuple(len(p) for p in parts)
    if parts and sum(lengths) > 0:
        digest = hashlib.blake2b(
            np.concatenate(parts).tobytes(), digest_size=16).digest()
    else:
        digest = b''
    h_key = (nao, indices, ni_tuple, lengths, digest)
    topo = _SPARSE_TOPO_BY_HASH.get(h_key)
    if topo is not None and all(
            np.array_equal(topo.col_idx_a[a], p)
            for a, p in zip(indices, parts)):
        _SPARSE_TOPO_BY_HASH.move_to_end(h_key)
    else:
        topo = _SparseProjectorTopo(nao, indices, ni_tuple, col_idx_a)
        while len(_SPARSE_TOPO_BY_HASH) >= _MAX_SPARSE_TOPO_CACHE:
            _SPARSE_TOPO_BY_HASH.popitem(last=False)
        _SPARSE_TOPO_BY_HASH[h_key] = topo

    while len(_SPARSE_TOPO_BY_ID) >= _MAX_SPARSE_TOPO_CACHE:
        _SPARSE_TOPO_BY_ID.popitem(last=False)
    _SPARSE_TOPO_BY_ID[id_key] = (col_idx_a, topo)
    return topo


class SparseAtomProjectors:
    """Neighbor-column-sparse representation of LCAO projector matrices P_aMi.

    For each local atom ``a``, stores only the active basis column indices
    ``col_idx_a[a]`` (within ``rcut_proj(a) + rcut_basis(M)``) and the
    corresponding compact contiguous array ``blocks_a[a]`` of shape
    ``(len(col_idx_a[a]), ni_a)``.
    """

    def __init__(self,
                 layout: AtomArraysLayout,
                 nao: int,
                 col_idx_a: dict[int, np.ndarray],
                 blocks_a: dict[int, np.ndarray],
                 col_idx_xp_a: dict[int, np.ndarray] | None = None,
                 _topo: _SparseProjectorTopo | None = None):
        self.layout = layout
        self.nao = nao
        self.col_idx_a = col_idx_a
        self.blocks_a = blocks_a
        self.dtype = layout.dtype
        self.xp = layout.xp
        self.dims = (nao,)
        self.mydims = (nao,)
        self.comm = serial_comm
        self.domain_comm = layout.atomdist.comm
        self._topo = (
            _topo if _topo is not None
            else _get_sparse_topo(nao, layout, col_idx_a))
        for a, I1, I2 in layout.myindices:
            expected_shape = (len(self._topo.col_idx_a[a]), I2 - I1)
            if blocks_a[a].shape != expected_shape:
                raise ValueError(
                    f'blocks_a[{a}] shape {blocks_a[a].shape} != '
                    f'{expected_shape}')
        if col_idx_xp_a is not None:
            self._col_idx_xp_a = col_idx_xp_a
        else:
            self._col_idx_xp_a = self._topo.get_col_idx_xp(self.xp, col_idx_a)
        self._cpp_cache: dict[tuple[int, int], tuple] = {}
        self._gpu_cache: dict[tuple[int, int, int], tuple] = {}
        self._gpu_proj_cache: dict[int, tuple] = {}
        self._gpu_dh_gather_cache = self._topo.dh_gather_cache

    def __len__(self) -> int:
        return len(self.layout)

    def __contains__(self, a: int) -> bool:
        return a in self.blocks_a

    def keys(self):
        return self.blocks_a.keys()

    def __iter__(self):
        return iter(self.blocks_a)

    def _dense_atom(self, a: int):
        P_loc = self.blocks_a[a]
        cols = self._col_idx_xp_a[a]
        out = self.xp.zeros((self.nao, P_loc.shape[1]), dtype=self.dtype)
        if len(cols) > 0:
            out[cols] = P_loc
        return out

    def __getitem__(self, a: int):
        return self._dense_atom(a)

    def get(self, a: int):
        if a not in self.blocks_a:
            return None
        return self._dense_atom(a)

    def values(self):
        for a in self.blocks_a:
            yield self._dense_atom(a)

    def items(self):
        for a in self.blocks_a:
            yield a, self._dense_atom(a)

    def get_sparse(self, a: int):
        return self.blocks_a[a], self._col_idx_xp_a[a]

    def items_sparse(self):
        for a in self.blocks_a:
            yield a, self._col_idx_xp_a[a], self.blocks_a[a]

    @property
    def data(self):
        out = self.xp.zeros((self.nao, self.layout.mysize), dtype=self.dtype)
        for a, I1, I2 in self.layout.myindices:
            cols = self._col_idx_xp_a[a]
            if len(cols) > 0:
                out[cols, I1:I2] = self.blocks_a[a]
        return out

    def to_xp(self, xp):
        if self.xp is xp:
            return self
        layout = self.layout.new(xp=xp)
        if xp is np:
            blocks = {a: cp.asnumpy(b) for a, b in self.blocks_a.items()}
            col_xp = self.col_idx_a
        else:
            blocks = {a: xp.asarray(b) for a, b in self.blocks_a.items()}
            col_xp = self._topo.get_col_idx_xp(xp, self.col_idx_a)
        return SparseAtomProjectors(
            layout, self.nao, self.col_idx_a, blocks,
            col_idx_xp_a=col_xp, _topo=self._topo)

    def to_cpu(self):
        return self.to_xp(np)

    def copy(self):
        blocks = {a: b.copy() for a, b in self.blocks_a.items()}
        return SparseAtomProjectors(
            self.layout, self.nao, self.col_idx_a, blocks,
            col_idx_xp_a=self._col_idx_xp_a, _topo=self._topo)

    def _get_cpp_buffers(self, M1: int, M2: int):
        key = (M1, M2)
        cached = self._cpp_cache.get(key)
        if cached is not None:
            return cached

        active_atoms: list[int] = []
        p_parts: list[np.ndarray] = []
        c_parts: list[np.ndarray] = []
        meta_rows: list[tuple[int, int, int, int, int, int, int]] = []
        p_off = 0
        d_off = 0
        c_off = 0
        for a in self.layout.atomdist.indices:
            cols = self.col_idx_a[a]
            if len(cols) == 0:
                continue
            i1 = int(np.searchsorted(cols, M1, side='left'))
            i2 = int(np.searchsorted(cols, M2, side='left'))
            if i1 >= i2:
                continue
            P_loc = np.ascontiguousarray(self.blocks_a[a], dtype=self.dtype)
            nM_a, ni = P_loc.shape
            if ni == 0:
                continue
            cols_i = np.ascontiguousarray(cols, dtype=np.intc)
            active_atoms.append(a)
            p_parts.append(P_loc.ravel())
            c_parts.append(cols_i)
            meta_rows.append((p_off, d_off, c_off, nM_a, ni, i1, i2))
            p_off += nM_a * ni
            d_off += ni * ni
            c_off += nM_a

        if not active_atoms:
            res = (active_atoms, None, None, None, 0)
        else:
            P_flat = np.ascontiguousarray(np.concatenate(p_parts),
                                          dtype=self.dtype)
            col_flat = np.ascontiguousarray(np.concatenate(c_parts),
                                            dtype=np.intc)
            meta = np.ascontiguousarray(meta_rows, dtype=np.int64)
            res = (active_atoms, P_flat, col_flat, meta, d_off)
        self._cpp_cache[key] = res
        return res

    @staticmethod
    def _bucket_dim(n: int) -> int:
        if n <= 8:
            return n
        step = max(8, 1 << max(0, n.bit_length() - 3))
        return ((n + step - 1) // step) * step

    def _get_gpu_bdp_topo(self, M1: int, M2: int, xp):
        tkey = (M1, M2, id(xp))
        cached = self._topo.bdp_topo_cache.get(tkey)
        if cached is not None:
            return cached

        is_full = (M1 == 0 and M2 == self.nao and self._topo.all_in_range)
        buckets: dict[tuple[int, int, int], list[tuple]] = {}
        for a, ni in zip(self._topo.indices, self._topo.ni_tuple):
            if ni == 0:
                continue
            cols_np = self._topo.col_idx_a[a]
            nM_col = len(cols_np)
            if nM_col == 0:
                continue
            if is_full:
                i1, i2 = 0, nM_col
            else:
                i1 = int(np.searchsorted(cols_np, M1, side='left'))
                i2 = int(np.searchsorted(cols_np, M2, side='left'))
                if i1 >= i2:
                    continue
            nM_row = i2 - i1
            b_key = (ni, self._bucket_dim(nM_row), self._bucket_dim(nM_col))
            buckets.setdefault(b_key, []).append(
                (a, i1, i2, nM_row, nM_col, cols_np))

        if not buckets:
            res = ([], [], is_full)
            self._topo.bdp_topo_cache[tkey] = res
            return res

        topo_groups = []
        active_atoms: list[int] = []
        for (ni, _, _), items in sorted(buckets.items()):
            K = len(items)
            B_r = max(it[3] for it in items)
            B_c = max(it[4] for it in items)
            atoms_g = [it[0] for it in items]
            active_atoms.extend(atoms_g)

            slices_np = np.empty((K, 4), dtype=np.int32)
            cols_c_np = np.full((K, B_c), -1, dtype=np.int32)
            if is_full:
                rows_r_np = cols_c_np
            else:
                rows_r_np = np.full((K, B_r), -1, dtype=np.int32)

            for k, (_, i1, i2, nM_r, nM_c, cols_np) in enumerate(items):
                slices_np[k] = (i1, i2, nM_r, nM_c)
                cols_c_np[k, :nM_c] = cols_np
                if not is_full:
                    rows_r_np[k, :nM_r] = cols_np[i1:i2] - M1

            cols_c_xp = xp.asarray(cols_c_np)
            rows_r_xp = cols_c_xp if is_full else xp.asarray(rows_r_np)
            topo_groups.append(
                (atoms_g, ni, B_r, B_c, slices_np,
                 rows_r_np, cols_c_np, rows_r_xp, cols_c_xp))

        res = (topo_groups, active_atoms, is_full)
        self._topo.bdp_topo_cache[tkey] = res
        return res

    def _get_gpu_batches(self, M1: int, M2: int, xp):
        key = (M1, M2, id(xp))
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached

        topo_groups, active_atoms, is_full = self._get_gpu_bdp_topo(
            M1, M2, xp)
        if not topo_groups:
            res = ([], [])
            self._gpu_cache[key] = res
            return res

        groups = []
        if is_full:
            proj_groups = self._get_gpu_proj_batches(xp)
            for (atoms_g, ni, B_r, B_c, slices_np,
                 rows_r_np, cols_c_np, rows_r_xp, cols_c_xp), p_grp in zips(
                     topo_groups, proj_groups):
                P_batch = p_grp[4]
                groups.append(
                    (atoms_g, ni, B_r, B_c, slices_np,
                     rows_r_np, cols_c_np, rows_r_xp, cols_c_xp,
                     P_batch, P_batch))
        else:
            for (atoms_g, ni, B_r, B_c, slices_np,
                 rows_r_np, cols_c_np, rows_r_xp, cols_c_xp) in topo_groups:
                K = len(atoms_g)
                if self.xp is xp:
                    P1_batch = xp.zeros((K, B_r, ni), dtype=self.dtype)
                    P_loc_batch = xp.zeros((K, B_c, ni), dtype=self.dtype)
                    for k, a in enumerate(atoms_g):
                        i1, i2, nM_r, nM_c = slices_np[k]
                        blk = self.blocks_a[a]
                        P1_batch[k, :int(nM_r)] = blk[int(i1):int(i2)]
                        P_loc_batch[k, :int(nM_c)] = blk
                else:
                    P1_np = np.zeros((K, B_r, ni), dtype=self.dtype)
                    P_loc_np = np.zeros((K, B_c, ni), dtype=self.dtype)
                    for k, a in enumerate(atoms_g):
                        i1, i2, nM_r, nM_c = slices_np[k]
                        blk = np.asarray(self.blocks_a[a], dtype=self.dtype)
                        P1_np[k, :int(nM_r)] = blk[int(i1):int(i2)]
                        P_loc_np[k, :int(nM_c)] = blk
                    P1_batch = xp.asarray(P1_np)
                    P_loc_batch = xp.asarray(P_loc_np)
                groups.append(
                    (atoms_g, ni, B_r, B_c, slices_np,
                     rows_r_np, cols_c_np, rows_r_xp, cols_c_xp,
                     P1_batch, P_loc_batch))

        res = (groups, active_atoms)
        self._gpu_cache[key] = res
        return res

    def _get_gpu_dh_gather(self, block_layout: AtomArraysLayout,
                           M1: int, M2: int, groups, xp):
        key = (M1, M2, id(block_layout.atomdist), block_layout.mysize,
               len(groups), id(xp))
        cached = self._gpu_dh_gather_cache.get(key)
        if cached is not None and cached[0] == block_layout.shape_a:
            return cached[1]
        offset_a = {a: I1 for a, I1, _ in block_layout.myindices}
        idx_dtype = (np.int32 if block_layout.mysize <= np.iinfo(np.int32).max
                     else np.int64)
        idx_per_group = []
        for grp in groups:
            atoms_g, ni = grp[0], grp[1]
            idx_np = np.empty((len(atoms_g), ni * ni), dtype=idx_dtype)
            for k, a in enumerate(atoms_g):
                I1 = offset_a[a]
                idx_np[k] = np.arange(I1, I1 + ni * ni, dtype=idx_dtype)
            idx_per_group.append(xp.asarray(idx_np))
        self._gpu_dh_gather_cache[key] = (block_layout.shape_a, idx_per_group)
        return idx_per_group

    def _get_gpu_proj_topo(self, xp):
        key = id(xp)
        cached = self._topo.proj_topo_cache.get(key)
        if cached is not None:
            return cached

        buckets: dict[tuple[int, int], list[tuple]] = {}
        for a, I1, I2 in self.layout.myindices:
            cols_np = self._topo.col_idx_a[a]
            nM_col = len(cols_np)
            ni = I2 - I1
            if nM_col == 0 or ni == 0:
                continue
            b_key = (ni, self._bucket_dim(nM_col))
            buckets.setdefault(b_key, []).append((a, I1, I2, nM_col, cols_np))

        topo_groups = []
        for (ni, _), items in sorted(buckets.items()):
            K = len(items)
            B_c = max(it[3] for it in items)
            cols_pad = np.zeros((K, B_c), dtype=np.int32)
            atoms_meta = []
            for k, (a, _, _, nM_c, cols_np) in enumerate(items):
                cols_pad[k, :nM_c] = cols_np
                atoms_meta.append((a, nM_c))

            out_cols_np = np.concatenate(
                [np.arange(I1, I2, dtype=np.int32)
                 for _, I1, I2, _, _ in items])
            contiguous_out = (
                len(out_cols_np) == int(out_cols_np[-1]) - int(out_cols_np[0])
                + 1 and bool(np.all(np.diff(out_cols_np) == 1)))
            out_slice = (slice(int(out_cols_np[0]), int(out_cols_np[-1]) + 1)
                         if contiguous_out else xp.asarray(out_cols_np))
            topo_groups.append(
                (K, B_c, ni, atoms_meta, xp.asarray(cols_pad.ravel()),
                 out_slice))

        self._topo.proj_topo_cache[key] = topo_groups
        return topo_groups

    def _get_gpu_proj_batches(self, xp):
        key = id(xp)
        cached = self._gpu_proj_cache.get(key)
        if cached is not None:
            return cached

        topo_groups = self._get_gpu_proj_topo(xp)
        groups = []
        for K, B_c, ni, atoms_meta, flat_cols_xp, out_slice in topo_groups:
            if self.xp is xp:
                P_batch = xp.zeros((K, B_c, ni), dtype=self.dtype)
                for k, (a, nM_c) in enumerate(atoms_meta):
                    P_batch[k, :nM_c] = self.blocks_a[a]
            else:
                P_np = np.zeros((K, B_c, ni), dtype=self.dtype)
                for k, (a, nM_c) in enumerate(atoms_meta):
                    P_np[k, :nM_c] = np.asarray(
                        self.blocks_a[a], dtype=self.dtype)
                P_batch = xp.asarray(P_np)
            groups.append((K, B_c, ni, flat_cols_xp, P_batch, out_slice))

        self._gpu_proj_cache[key] = groups
        return groups

    def project(self, C_nM, out) -> None:
        """Compute out[:, I1:I2] = C_nM[:, cols] @ P_loc for local atoms."""
        if self.xp is np:
            for a, I1, I2 in self.layout.myindices:
                P_loc, cols = self.get_sparse(a)
                if len(cols) == 0:
                    out[:, I1:I2] = 0.0
                else:
                    out[:, I1:I2] = C_nM[:, cols] @ P_loc
            return

        xp = self.xp
        groups = self._get_gpu_proj_batches(xp)
        out[:] = 0.0
        n_rows = C_nM.shape[0]
        if n_rows == 0 or not groups:
            return
        itemsize = self.dtype.itemsize
        for K, B_c, ni, flat_cols, P_batch, out_slice in groups:
            row_bytes = max(1, K * (B_c + ni) * itemsize)
            chunk_n = max(1, _MAX_GPU_BDP_CHUNK_BYTES // row_bytes)
            for r0 in range(0, n_rows, chunk_n):
                r1 = min(r0 + chunk_n, n_rows)
                nr = r1 - r0
                C_sub = C_nM[r0:r1, flat_cols].reshape((nr, K, B_c))
                C_kbc = xp.moveaxis(C_sub, 0, 1)
                P_kni = C_kbc @ P_batch
                P_nki = xp.moveaxis(P_kni, 1, 0).reshape((nr, K * ni))
                out[r0:r1, out_slice] = P_nki

    def block_diag_product(self,
                           block_aii: AtomArrays,
                           out_MM: Matrix) -> None:
        M1, M2 = out_MM.dist.my_row_range()
        if M2 <= M1 or self.layout.mysize == 0:
            return

        fn = _get_sparse_block_diag_product_fn()
        if (fn is not None and
                self.xp is np and
                out_MM.xp is np and
                self.dtype in (np.float64, np.complex128) and
                np.dtype(out_MM.data.dtype) == np.dtype(self.dtype) and
                out_MM.data.flags.c_contiguous):
            active_atoms, P_flat, col_flat, meta, d_tot = (
                self._get_cpp_buffers(M1, M2))
            if active_atoms:
                dH_flat = np.empty(d_tot, dtype=self.dtype)
                off = 0
                for a in active_atoms:
                    dH = np.asarray(block_aii[a], dtype=self.dtype)
                    sz = dH.size
                    dH_flat[off:off + sz] = dH.ravel()
                    off += sz
                fn(P_flat, dH_flat, col_flat, meta, M1, out_MM.data)
            return

        xp = out_MM.xp
        if xp is not np and self.xp is xp:
            groups, active_atoms = self._get_gpu_batches(M1, M2, xp)
            if not groups:
                return

            use_gather = (block_aii.layout.xp is xp and
                          block_aii.dims == () and
                          set(active_atoms).issubset(block_aii._arrays))
            out_dtype = np.dtype(out_MM.data.dtype)
            block_dtype = np.dtype(block_aii.layout.dtype)
            work_dtype = np.result_type(self.dtype, out_dtype, block_dtype)
            if use_gather:
                block_data = block_aii.data
                if block_data.dtype != work_dtype:
                    block_data = block_data.astype(work_dtype)
                flat_data = block_data.ravel()
                gather_idxs = self._get_gpu_dh_gather(
                    block_aii.layout, M1, M2, groups, xp)
                dH_batches = None
            else:
                dH_parts = [
                    np.asarray(
                        block_aii[a] if block_aii.layout.xp is np
                        else cp.asnumpy(block_aii[a]),
                        dtype=work_dtype).ravel()
                    for a in active_atoms]
                dH_all_xp = xp.asarray(np.concatenate(dH_parts))
                dH_batches = []
                off = 0
                for grp in groups:
                    atoms_g, ni = grp[0], grp[1]
                    K = len(atoms_g)
                    sz = K * ni * ni
                    dH_batches.append(
                        dH_all_xp[off:off + sz].reshape((K, ni, ni)))
                    off += sz
                gather_idxs = None

            raw_kern_ok = (out_dtype == np.dtype(self.dtype) and
                           work_dtype == np.dtype(self.dtype))
            kern = (None if (cupy_is_fake or not raw_kern_ok or
                             not hasattr(xp, 'RawKernel'))
                    else _get_gpu_sparse_bdp_kernel(xp, self.dtype))
            out_rows, out_cols = out_MM.data.shape
            itemsize = work_dtype.itemsize
            if kern is not None:
                stride_r = out_MM.data.strides[0] // itemsize
                stride_c = out_MM.data.strides[1] // itemsize

            for g_idx, (atoms_g, ni, B_r, B_c, slices_np,
                        rows_r_np, cols_c_np, rows_r_xp, cols_c_xp,
                        P1_batch, P_loc_batch) in enumerate(groups):
                K = len(atoms_g)
                per_k_bytes = max(
                    1, (B_r * B_c + B_r * ni + B_c * ni + ni * ni) * itemsize)
                chunk_k = max(1, _MAX_GPU_BDP_CHUNK_BYTES // per_k_bytes)
                for k0 in range(0, K, chunk_k):
                    k1 = min(k0 + chunk_k, K)
                    kc = k1 - k0
                    if use_gather:
                        dH_sub = flat_data[
                            gather_idxs[g_idx][k0:k1].ravel()
                        ].reshape((kc, ni, ni))
                    else:
                        dH_sub = dH_batches[g_idx][k0:k1]
                    P1_sub = xp.asarray(P1_batch[k0:k1], dtype=work_dtype)
                    P2_T_sub = xp.asarray(
                        xp.moveaxis(P_loc_batch[k0:k1], 1, 2),
                        dtype=work_dtype)
                    PH_sub = (P1_sub @ dH_sub).conj()
                    max_elems = max(
                        1, _MAX_GPU_BDP_CHUNK_BYTES // max(1, kc * itemsize))
                    tile_r = min(B_r, max(1, max_elems // max(1, B_c)))
                    tile_c = min(B_c, max(1, max_elems // max(1, tile_r)))
                    for r0 in range(0, B_r, tile_r):
                        r1 = min(r0 + tile_r, B_r)
                        br_t = r1 - r0
                        PH_r = PH_sub[:, r0:r1, :]
                        for c0 in range(0, B_c, tile_c):
                            c1 = min(c0 + tile_c, B_c)
                            bc_t = c1 - c0
                            C_sub = PH_r @ P2_T_sub[:, :, c0:c1]
                            if kern is not None:
                                C_sub_c = xp.ascontiguousarray(
                                    C_sub, dtype=self.dtype)
                                r_tile_xp = xp.ascontiguousarray(
                                    rows_r_xp[k0:k1, r0:r1])
                                c_tile_xp = xp.ascontiguousarray(
                                    cols_c_xp[k0:k1, c0:c1])
                                total = kc * br_t * bc_t
                                if total > 0:
                                    threads = 256
                                    blocks = (total + threads - 1) // threads
                                    kern((blocks,), (threads,),
                                         (C_sub_c, r_tile_xp, c_tile_xp,
                                          out_MM.data,
                                          np.int32(kc), np.int32(br_t),
                                          np.int32(bc_t),
                                          np.int32(out_rows),
                                          np.int32(out_cols),
                                          np.int64(stride_r),
                                          np.int64(stride_c)))
                            elif cupy_is_fake:
                                out_np = out_MM.data._data
                                c_np = C_sub._data
                                for k in range(kc):
                                    nr = int(slices_np[k0 + k, 2])
                                    nc = int(slices_np[k0 + k, 3])
                                    rr1 = min(r1, nr)
                                    cc1 = min(c1, nc)
                                    if rr1 <= r0 or cc1 <= c0:
                                        continue
                                    r_idx = rows_r_np[k0 + k, r0:rr1]
                                    c_idx = cols_c_np[k0 + k, c0:cc1]
                                    np.add.at(
                                        out_np,
                                        (r_idx[:, None], c_idx[None, :]),
                                        c_np[k, :rr1 - r0, :cc1 - c0])
                            else:
                                for k in range(kc):
                                    nr = int(slices_np[k0 + k, 2])
                                    nc = int(slices_np[k0 + k, 3])
                                    rr1 = min(r1, nr)
                                    cc1 = min(c1, nc)
                                    if rr1 <= r0 or cc1 <= c0:
                                        continue
                                    r_idx = rows_r_xp[k0 + k, r0:rr1]
                                    c_idx = cols_c_xp[k0 + k, c0:cc1]
                                    c_val = C_sub[k, :rr1 - r0, :cc1 - c0]
                                    if c_val.dtype != out_dtype:
                                        c_val = c_val.astype(out_dtype)
                                    out_MM.data[
                                        r_idx[:, None], c_idx[None, :]
                                    ] += c_val
            return

        work_dtype = np.result_type(
            self.dtype, out_MM.data.dtype, block_aii.layout.dtype)
        for a in self.layout.atomdist.indices:
            cols_np = self.col_idx_a[a]
            if len(cols_np) == 0:
                continue
            i1 = int(np.searchsorted(cols_np, M1, side='left'))
            i2 = int(np.searchsorted(cols_np, M2, side='left'))
            if i1 >= i2:
                continue
            P_loc = (xp.asarray(self.blocks_a[a], dtype=work_dtype)
                     if (self.xp is not xp or
                         np.dtype(self.dtype) != work_dtype)
                     else self.blocks_a[a])
            cols = (xp.asarray(cols_np) if self.xp is not xp
                    else self._col_idx_xp_a[a])
            P1 = P_loc[i1:i2]
            dH = xp.asarray(block_aii[a], dtype=work_dtype)
            PH = (P1 @ dH).conj()
            rows = xp.asarray(cols_np[i1:i2] - M1)
            nr_a = len(rows)
            nc_a = len(cols)
            itemsize = work_dtype.itemsize
            max_elems = max(1, _MAX_GPU_BDP_CHUNK_BYTES // max(1, itemsize))
            tile_r = min(nr_a, max(1, max_elems // max(1, nc_a)))
            tile_c = min(nc_a, max(1, max_elems // max(1, tile_r)))
            for r0 in range(0, nr_a, tile_r):
                r1 = min(r0 + tile_r, nr_a)
                for c0 in range(0, nc_a, tile_c):
                    c1 = min(c0 + tile_c, nc_a)
                    C_tile = PH[r0:r1] @ P_loc[c0:c1].T
                    if np.dtype(C_tile.dtype) != np.dtype(out_MM.data.dtype):
                        C_tile = C_tile.astype(out_MM.data.dtype)
                    r_sl = rows[r0:r1]
                    c_sl = cols[c0:c1]
                    if out_MM.xp is np:
                        np.add.at(out_MM.data,
                                  (r_sl[:, None], c_sl[None, :]), C_tile)
                    else:
                        out_MM.data[r_sl[:, None], c_sl[None, :]] += C_tile


def block_diag_product(P_aMi: AtomArrays | SparseAtomProjectors,
                       block_aii: AtomArrays,
                       out_MM: Matrix) -> None:
    """Perform out += P*blocks*P.T operation.

    Pseudo code::

        out_MM += P_aMi[a].conj() @ block_aii[a] @ P_aMi[a].T for all a
    """
    if isinstance(P_aMi, SparseAtomProjectors):
        P_aMi.block_diag_product(block_aii, out_MM)
        return
    M1, M2 = out_MM.dist.my_row_range()
    P1_aMi = P_aMi[:, M1:M2]
    PB_aMi = P1_aMi.new()
    P1_aMi.block_diag_multiply(block_aii, PB_aMi)
    PB_MI = PB_aMi.matrix
    PB_MI.complex_conjugate()
    if out_MM.xp is np and out_MM.dtype not in (np.float64, np.complex128):
        if M2 > M1 and PB_MI.data.shape[1] > 0:
            out_MM.data += PB_MI.data @ P_aMi.matrix.data.T
        return
    PB_MI.multiply(P_aMi.matrix, opa='N', opb='T', beta=1.0, out=out_MM)
