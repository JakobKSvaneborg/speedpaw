from __future__ import annotations

import numbers
from collections.abc import Sequence, Iterable
from typing import Literal, overload

import numpy as np

from gpaw import debug
from gpaw.core.matrix import Matrix
from gpaw.gpu import XP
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
            natoms = comm.max_scalar(max(atom_indices)) + 1
        rank_a = np.zeros(natoms, int)  # type: ignore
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
            realdtype = as_real_dtype(self.data.dtype)
            dH_aii_times_P_ani_gpu(xp.asarray(data, dtype=realdtype),
                                   ni_a, self.data, out_ani.data)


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
                 col_idx_xp_a: dict[int, np.ndarray] | None = None):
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
        if col_idx_xp_a is not None:
            self._col_idx_xp_a = col_idx_xp_a
        elif self.xp is np:
            self._col_idx_xp_a = col_idx_a
        else:
            self._col_idx_xp_a = {
                a: self.xp.asarray(cols) for a, cols in col_idx_a.items()}
        self._cpp_cache: dict[tuple[int, int], tuple] = {}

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
            col_xp = {a: xp.asarray(c) for a, c in self.col_idx_a.items()}
        return SparseAtomProjectors(
            layout, self.nao, self.col_idx_a, blocks, col_idx_xp_a=col_xp)

    def to_cpu(self):
        return self.to_xp(np)

    def copy(self):
        blocks = {a: b.copy() for a, b in self.blocks_a.items()}
        return SparseAtomProjectors(
            self.layout, self.nao, self.col_idx_a, blocks,
            col_idx_xp_a=self._col_idx_xp_a)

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
        for a in self.layout.atomdist.indices:
            cols_np = self.col_idx_a[a]
            if len(cols_np) == 0:
                continue
            i1 = int(np.searchsorted(cols_np, M1, side='left'))
            i2 = int(np.searchsorted(cols_np, M2, side='left'))
            if i1 >= i2:
                continue
            P_loc = (xp.asarray(self.blocks_a[a]) if self.xp is not xp
                     else self.blocks_a[a])
            cols = (xp.asarray(cols_np) if self.xp is not xp
                    else self._col_idx_xp_a[a])
            P1 = P_loc[i1:i2]
            dH = xp.asarray(block_aii[a], dtype=self.dtype)
            C = (P1 @ dH).conj() @ P_loc.T
            rows = xp.asarray(cols_np[i1:i2] - M1)
            out_MM.data[rows[:, None], cols[None, :]] += C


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
    PB_MI.multiply(P_aMi.matrix, opa='N', opb='T', beta=1.0, out=out_MM)
