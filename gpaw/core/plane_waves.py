from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from functools import cached_property
from math import pi
from typing import TYPE_CHECKING, Literal

import numpy as np
from ase.units import Ha

import gpaw.cgpaw as cgpaw
import gpaw.fftw as fftw
from gpaw import debug
from gpaw.core.arrays import XArray
from gpaw.core.domain import Domain
from gpaw.core.matrix import Matrix
from gpaw.core.pwacf import PWAtomCenteredFunctions
from gpaw.fftw import get_efficient_fft_size
from gpaw.gpu import cupy as cp, cupy_is_fake
from gpaw.mpi import MPIComm, serial_comm
from gpaw.new import prod, zips
from gpaw.new.c import (add_to_density, add_to_density_gpu,
                        pw_amend_insert_realwf_gpu, pw_insert,
                        pw_insert_gpu, pw_norm_gpu, pw_norm_kinetic_gpu)
from gpaw.old.pw.descriptor import pad
from gpaw.typing import (Array1D, Array2D, Array3D, ArrayLike1D, ArrayLike2D,
                         ArrayND, Vector)
from gpaw.utilities import as_complex_dtype, as_real_dtype

if TYPE_CHECKING:
    from gpaw.core import UGArray, UGDesc


_PW_RECIP_CACHE_MAXSIZE = 16
_PW_RECIP_CACHE_MAX_BYTES = 64 * 1024 * 1024
_pw_recip_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, dict]] = (
    OrderedDict())
_pw_recip_cache_bytes = 0
_GPU_PW_INSERT_DERIV_KERNEL = None


def _get_gpu_pw_insert_deriv_kernel():
    global _GPU_PW_INSERT_DERIV_KERNEL
    if _GPU_PW_INSERT_DERIV_KERNEL is None:
        _GPU_PW_INSERT_DERIV_KERNEL = cp.ElementwiseKernel(
            'raw T coef, raw T iG, raw int32 Q_G, int64 ny, int64 nG, '
            'int64 nQ',
            'raw T out',
            '''
            long long g = i % nG;
            long long rem = i / nG;
            long long b = rem % ny;
            long long v = rem / ny;
            long long q = Q_G[g];
            out[(v * ny + b) * nQ + q] = coef[b * nG + g] * iG[v * nG + g];
            ''',
            'gpaw_pw_insert_deriv')
    return _GPU_PW_INSERT_DERIV_KERNEL


class PWDesc(Domain['PWArray']):
    itemsize = 16

    def __init__(self,
                 *,
                 ecut: float | None = None,
                 gcut: float | None = None,
                 cell: ArrayLike1D | ArrayLike2D,  # bohr
                 kpt: Vector | None = None,  # in units of reciprocal cell
                 comm: MPIComm = serial_comm,
                 dtype=None,
                 _lazy=False,
                 _shared: tuple | None = None):
        """Description of plane-wave basis.

        parameters
        ----------
        ecut:
            Cutoff energy for kinetic energy of plane waves (units: hartree).
        cell:
            Unit cell given as three floats (orthorhombic grid), six floats
            (three lengths and the angles in degrees) or a 3x3 matrix
            (units: bohr).
        comm:
            Communicator for distribution of plane-waves.
        kpt:
            K-point for Block-boundary conditions specified in units of the
            reciprocal cell.
        dtype:
            Data-type (float or complex).
        """
        global _pw_recip_cache_bytes
        if ecut is None:
            assert gcut is not None
            ecut = 0.5 * gcut**2
        else:
            assert gcut is None
            gcut = (2.0 * ecut)**0.5
        self.gcut = gcut
        self.ecut = ecut
        super().__init__(cell, (True, True, True), kpt, comm, dtype)

        cache_key = (
            float(ecut),
            tuple(float(x) for x in self.cell_cv.ravel()),
            tuple(float(k) for k in self.kpt_c),
            self.dtype)

        G_plus_k_all = None
        shared_indices_cache = None
        if _shared is not None:
            self.indices_cG, ekin_G_all, G_plus_k_all, shared_indices_cache = (
                _shared)
        else:
            entry = _pw_recip_cache.get(cache_key)
            if entry is not None:
                _pw_recip_cache.move_to_end(cache_key)
                self.indices_cG, ekin_G_all, shared_indices_cache = entry
            else:
                G_plus_k_all, ekin_G_all, self.indices_cG = (
                    find_reciprocal_vectors(
                        ecut, self.cell_cv, self.kpt_c, self.dtype))
                self.indices_cG.flags.writeable = False
                ekin_G_all.flags.writeable = False
                shared_indices_cache = {}
                nbytes = int(self.indices_cG.nbytes + ekin_G_all.nbytes)
                if nbytes <= _PW_RECIP_CACHE_MAX_BYTES:
                    while (_pw_recip_cache and
                           (len(_pw_recip_cache) >= _PW_RECIP_CACHE_MAXSIZE or
                            _pw_recip_cache_bytes + nbytes >
                            _PW_RECIP_CACHE_MAX_BYTES)):
                        _, (idx_old, ek_old, _) = _pw_recip_cache.popitem(
                            last=False)
                        _pw_recip_cache_bytes = max(
                            0,
                            _pw_recip_cache_bytes -
                            int(idx_old.nbytes + ek_old.nbytes))
                    _pw_recip_cache[cache_key] = (
                        self.indices_cG, ekin_G_all, shared_indices_cache)
                    _pw_recip_cache_bytes += nbytes

        # Find distribution:
        S = comm.size
        ng = self.indices_cG.shape[1]
        self.maxmysize = (ng + S - 1) // S
        ng1 = min(comm.rank * self.maxmysize, ng)
        ng2 = min(ng1 + self.maxmysize, ng)
        self.ng1 = ng1
        self.ng2 = ng2

        if _lazy:
            # We compute these on demand:
            self._ekin_G = None
            self._G_plus_k_Gv = None
        else:
            # Distribute things:
            if G_plus_k_all is not None:
                self._G_plus_k_Gv = G_plus_k_all[ng1:ng2].copy()
            else:
                B_cv = 2.0 * pi * self.icell
                self._G_plus_k_Gv = (
                    self.indices_cG[:, ng1:ng2].T + self.kpt_c) @ B_cv
            if ekin_G_all is not None:
                self._ekin_G = ekin_G_all[ng1:ng2].copy()
            else:
                self._ekin_G = 0.5 * (self._G_plus_k_Gv**2).sum(axis=1)
            self._ekin_G.flags.writeable = False

        self.shape = (ng,)
        self.myshape = (ng2 - ng1,)

        # Convert from np.float64 to float to avoid fake cupy problem ...
        # XXX Fix cpupy!!!
        self.dv = float(abs(np.linalg.det(self.cell_cv)))
        self._shared_indices_cache = shared_indices_cache
        self._indices_cache: dict[tuple[int, ...], Array1D] = {}
        self._ekin_xp_cache: dict[tuple, Array1D] = {}

    def __repr__(self) -> str:
        m = self.myshape[0]
        n = self.shape[0]
        return super().__repr__().replace(
            'Domain(',
            f'PWDesc(ecut={self.ecut} <coefs={m}/{n}>, ')

    def _short_string(self, global_shape):
        return (f'Plane wave coefficients: {global_shape[-1]}\n'
                f'Cutoff: {self.ecut * Ha} eV\n')

    def global_shape(self) -> tuple[int, ...]:
        """Tuple with one element: number of plane waves."""
        return self.shape

    def reciprocal_vectors(self, xp=np) -> Array2D:
        """Returns reciprocal lattice vectors, G + k, in xyz coordinates."""
        if xp is np:
            return self.G_plus_k_Gv
        return self._cupy_G_plus_k_Gv

    @property
    def ekin_G(self):
        if self._ekin_G is None:
            self._ekin_G = 0.5 * (self.G_plus_k_Gv**2).sum(axis=1)
            self._ekin_G.flags.writeable = False
        return self._ekin_G

    @property
    def G_plus_k_Gv(self):
        if self._G_plus_k_Gv is None:
            B_cv = 2.0 * pi * self.icell
            self._G_plus_k_Gv = (self.indices_cG[:, self.ng1:self.ng2].T +
                                 self.kpt_c) @ B_cv
        return self._G_plus_k_Gv

    @cached_property
    def _cupy_G_plus_k_Gv(self):
        return cp.asarray(self.G_plus_k_Gv)

    def ekin_G_xp(self, xp, dtype=None, scale: float = 1.0):
        target_dtype = (np.dtype(self.ekin_G.dtype) if dtype is None
                        else np.dtype(dtype))
        if xp is np and scale == 1.0 and target_dtype == self.ekin_G.dtype:
            return self.ekin_G
        key = (xp is np, target_dtype, float(scale))
        arr = self._ekin_xp_cache.get(key)
        if arr is None:
            src = self.ekin_G if scale == 1.0 else (self.ekin_G * scale)
            arr = xp.asarray(src, dtype=target_dtype)
            self._ekin_xp_cache[key] = arr
        return arr

    def kinetic_energies(self) -> Array1D:
        """Kinetic energy of plane waves.

        :::

             _ _ 2
            |G+k| / 2

        """
        return self.ekin_G

    def empty(self,
              dims: int | tuple[int, ...] = (),
              comm: MPIComm = serial_comm,
              xp=None) -> PWArray:
        """Create new PlaneWaveExpanions object.

        parameters
        ----------
        dims:
            Extra dimensions.
        comm:
            Distribute dimensions along this communicator.
        """
        return PWArray(self, dims, comm, xp=xp)

    def from_data(self, data):
        return PWArray(self, data.shape[:-1], data=data)

    def new(self,
            *,
            ecut: float | None = None,
            gcut: float | None = None,
            kpt=None,
            dtype=None,
            comm: MPIComm | Literal['inherit'] | None = 'inherit',
            _lazy=False
            ) -> PWDesc:
        """Create new plane-wave expansion description."""
        comm = self.comm if comm == 'inherit' else comm or serial_comm
        if ecut is None and gcut is None:
            ecut = self.ecut
        elif gcut is not None:
            assert ecut is None
            ecut = 0.5 * gcut**2
        kpt_val = self.kpt_c if kpt is None else kpt
        dtype_val = dtype or self.dtype
        shared = None
        if (ecut == self.ecut and
                np.array_equal(np.asarray(kpt_val, float), self.kpt_c) and
                np.dtype(dtype_val) == self.dtype):
            full = self.comm.size == 1
            shared = (
                self.indices_cG,
                self._ekin_G if full else None,
                self._G_plus_k_Gv if full else None,
                self._shared_indices_cache)
        return PWDesc(ecut=ecut,
                      cell=self.cell_cv,
                      kpt=kpt_val,
                      dtype=dtype_val,
                      comm=comm or serial_comm,
                      _lazy=_lazy,
                      _shared=shared)

    def indices(self, shape: tuple[int, ...],
                gpu: bool = False) -> Array1D:
        """Return indices into FFT-grid."""
        key = (*shape, gpu)
        Q_G = self._indices_cache.get(key)
        if Q_G is None:
            cpu_key = (*shape, False)
            Q_cpu = self._indices_cache.get(cpu_key)
            if Q_cpu is None and self._shared_indices_cache is not None:
                Q_cpu = self._shared_indices_cache.get(cpu_key)
            if Q_cpu is None:
                # We should do this here instead of everywhere calling this:
                # if self.dtype == float:
                #     shape = (shape[0], shape[1], shape[2] // 2 + 1)
                Q_cpu = np.ravel_multi_index(
                    self.indices_cG, shape, mode='wrap').astype(np.int32)
                if (np.diff(Q_cpu) < 0).any():
                    a, b, c = shape
                    raise ValueError(f'{a}x{b}x{c} grid too small!')
                if self._shared_indices_cache is not None and len(
                        self._shared_indices_cache) < 8:
                    self._shared_indices_cache[cpu_key] = Q_cpu
            if gpu:
                Q_G = cp.array(Q_cpu)
            else:
                Q_G = Q_cpu
                self._indices_cache[cpu_key] = Q_cpu
            self._indices_cache[key] = Q_G
        return Q_G

    def minimal_uniform_grid(self,
                             n: int = 1,
                             factors: Sequence[int] = (2, 3, 5, 7)
                             ) -> UGDesc:
        from gpaw.core import UGDesc
        size_c = np.ptp(self.indices_cG, axis=1) + 1
        if np.issubdtype(self.dtype, np.floating):
            size_c[2] = size_c[2] * 2 - 1
        size_c = (size_c + n - 1) // n * n
        if factors:
            size_c = np.array([get_efficient_fft_size(N, n, factors)
                               for N in size_c])
        return UGDesc(size=size_c,
                      cell=self.cell_cv,
                      pbc=self.pbc_c,
                      kpt=self.kpt_c,
                      dtype=self.dtype,
                      comm=self.comm)

    def cut(self, array_Q: Array3D) -> Array1D:
        """Cut out G-vectors with (G+k)^2/2<E_kin."""
        return array_Q.ravel()[self.indices(array_Q.shape)]

    def paste(self, coef_nG: ArrayND, array_nQ: ArrayND,
              size_c: tuple[int, int, int]) -> None:
        """Paste G-vectors with (G+k)^2/2<E_kin into 3-D FFT grid and
        zero-pad."""
        gpu = not isinstance(coef_nG, np.ndarray)
        Q_G = self.indices(array_nQ.shape[-3:], gpu=gpu)
        if debug:
            assert (Q_G[1:] > Q_G[:-1]).all()
            assert (Q_G >= 0).all()
            assert (Q_G < array_nQ.size).all()
            assert coef_nG.shape[-1] == Q_G.size
            assert coef_nG.flags.c_contiguous
            assert Q_G.flags.c_contiguous
            assert array_nQ.flags.c_contiguous
            if coef_nG.ndim > 1:
                assert coef_nG.shape[0] \
                    == array_nQ.shape[0], (coef_nG.shape[0], array_nQ.shape[0])

        if not gpu:
            assert isinstance(array_nQ, np.ndarray)
            if coef_nG.ndim > 1:
                for coef_G, array_Q in zip(coef_nG, array_nQ):
                    pw_insert(coef_G, Q_G, 1.0, array_Q)
            else:
                pw_insert(coef_nG, Q_G, 1.0, array_nQ)
        else:
            # GPU
            if not coef_nG.flags.c_contiguous:
                coef_nG = cp.ascontiguousarray(coef_nG)
            array_nX: ArrayND
            if coef_nG.ndim > 1:
                array_nX = array_nQ.reshape((coef_nG.shape[0], -1))
            else:
                array_nX = array_nQ.ravel()
            array_nX[:] = 0
            pw_insert_gpu(coef_nG,
                          Q_G,
                          1.0,
                          array_nX,
                          *size_c)

    def paste_deriv(self, coef_nG: ArrayND, iG_vG: ArrayND,
                    array_3nQ: ArrayND,
                    size_c: tuple[int, int, int]) -> bool:
        """Paste ``i(G+k)_v * coef_nG`` for ``v in (0, 1, 2)`` directly into
        ``array_3nQ`` (shape ``(3 * ny, N0, N1, N2_Q)``) and apply Gamma
        ``kz=0`` fixup when real.

        Returns True if Gamma fixup was already applied, False otherwise.
        """
        gpu = not isinstance(coef_nG, np.ndarray)
        is_real = bool(np.issubdtype(self.dtype, np.floating))
        Q_G = self.indices(array_3nQ.shape[-3:], gpu=gpu)
        ny, nG = coef_nG.shape
        if (not gpu and hasattr(cgpaw, 'pw_insert_deriv') and
                coef_nG.flags.c_contiguous and
                iG_vG.flags.c_contiguous and
                array_3nQ.flags.c_contiguous and
                coef_nG.dtype == iG_vG.dtype == array_3nQ.dtype and
                coef_nG.dtype in (np.complex64, np.complex128)):
            cgpaw.pw_insert_deriv(
                coef_nG, iG_vG, Q_G, array_3nQ, int(is_real))
            return True
        if (gpu and not cupy_is_fake and
                Q_G.dtype == np.int32 and
                coef_nG.dtype == iG_vG.dtype == array_3nQ.dtype and
                array_3nQ.flags.c_contiguous and
                size_c[2] > 2):
            if not coef_nG.flags.c_contiguous:
                coef_nG = cp.ascontiguousarray(coef_nG)
            if not iG_vG.flags.c_contiguous:
                iG_vG = cp.ascontiguousarray(iG_vG)
            array_3nQ[:] = 0
            nQ = array_3nQ.size // (3 * ny) if ny > 0 else 0
            if ny > 0 and nG > 0:
                _get_gpu_pw_insert_deriv_kernel()(
                    coef_nG, iG_vG, Q_G, ny, nG, nQ, array_3nQ,
                    size=3 * ny * nG)
                if is_real:
                    nx = int(size_c[0]) // 2 - 1
                    ny_f = int(size_c[1]) // 2 - 1
                    if nx > 0 or ny_f > 0:
                        pw_amend_insert_realwf_gpu(array_3nQ, nx, ny_f)
            return True
        # Generic fallback (e.g. cpupy or non-contiguous)
        xp = cp if gpu else np
        tmp_3yG = xp.empty((3, ny, nG), dtype=coef_nG.dtype)
        xp.multiply(coef_nG[None, :, :], iG_vG[:, None, :], tmp_3yG)
        self.paste(tmp_3yG.reshape((3 * ny, nG)), array_3nQ, size_c)
        return False

    def map_indices(self, other: PWDesc) -> tuple[Array1D, list[Array1D]]:
        """Map from one (distributed) set of plane waves to smaller global set.

        Say we have 9 G-vector on two cores::

           5 3 4             . 3 4           0 . .
           2 0 1 -> rank=0:  2 0 1  rank=1:  . . .
           8 6 7             . . .           3 1 2

        and we want a mapping to these 5 G-vectors::

             3
           2 0 1
             4

        On rank=0: the return values are::

           [0, 1, 2, 3], [[0, 1, 2, 3], [4]]

        and for rank=1::

           [1], [[0, 1, 2, 3], [4]]
        """
        size_c = tuple(np.ptp(self.indices_cG, axis=1).astype(int) + 1)
        Q_G = self.indices(size_c)
        G_Q = np.empty(prod(size_c), int)
        G_Q[Q_G] = np.arange(len(Q_G))
        G_g = G_Q[other.indices(size_c)]
        ng1 = 0
        g_r = []
        for rank in range(self.comm.size):
            ng2 = min(ng1 + self.maxmysize, self.shape[0])
            myg = (ng1 <= G_g) & (G_g < ng2)
            g_r.append(np.nonzero(myg)[0])
            if rank == self.comm.rank:
                my_G_g = G_g[myg] - ng1
            ng1 = ng2
        return my_G_g, g_r

    def atom_centered_functions(self,
                                functions,
                                positions,
                                *,
                                qspiral_v=None,
                                atomdist=None,
                                integrals=None,
                                save_memory=True,
                                cut=False,
                                xp=None):
        """Create PWAtomCenteredFunctions object."""
        if qspiral_v is None:
            return PWAtomCenteredFunctions(functions, positions, self,
                                           atomdist=atomdist,
                                           xp=xp, integrals=integrals,
                                           save_memory=save_memory)

        from gpaw.new.spinspiral import SpiralPWACF
        return SpiralPWACF(functions, positions, self,
                           atomdist=atomdist,
                           qspiral_v=qspiral_v)

    def onaxis_mask(self) -> np.ndarray:
        """Local-rank boolean mask for on-axis G-vectors.

        Picks out the plane waves with (n1, n2) == (0, 0), i.e. those
        parallel to the third cell vector's reciprocal partner.
        """
        m0_G, m1_G = self.indices_cG[:2, self.ng1:self.ng2] == 0
        return m0_G & m1_G


class PWArray(XArray[PWDesc]):
    def __init__(self,
                 pw: PWDesc,
                 dims: int | tuple[int, ...] = (),
                 comm: MPIComm = serial_comm,
                 data: np.ndarray | None = None,
                 xp=None):
        """Object for storing function(s) as a plane-wave expansions.

        parameters
        ----------
        pw:
            Description of plane-waves.
        dims:
            Extra dimensions.
        comm:
            Distribute extra dimensions along this communicator.
        data:
            Data array for storage.
        """

        self.real_dtype = as_real_dtype(pw.dtype)
        self.complex_dtype = as_complex_dtype(pw.dtype)

        XArray. __init__(self, dims, pw.myshape,
                         comm, pw.comm,
                         data, pw.dv,
                         self.complex_dtype, xp)
        self.desc = pw
        self._matrix: Matrix | None

    def __repr__(self):
        txt = f'PWArray(pw={self.desc}, dims={self.dims}'
        if self.comm.size > 1:
            txt += f', comm={self.comm.rank}/{self.comm.size}'
        if self.xp is not np:
            txt += ', xp=cp'
        return txt + ')'

    def __getitem__(self, index: int | slice) -> PWArray:
        if self.comm.size == 1 and isinstance(index, slice) and \
                index.stop in (len(self.data), None) and \
                index.start in (0, None):
            return self
        data = self.data[index]
        return PWArray(self.desc,
                       data.shape[:-1],
                       data=data)

    def __iter__(self):
        for data in self.data:
            yield PWArray(self.desc,
                          data.shape[:-1],
                          data=data)

    def new(self,
            data=None,
            dims=None) -> PWArray:
        """Create new PWArray object of same kind.

        Parameters
        ----------
        data:
            Array to use for storage.
        dims:
            Extra dimensions (bands, spin, etc.), required if
            data does not fit the full array.
        """
        if data is None:
            assert dims is None
            data = self.xp.empty_like(self.data)
        else:
            if dims is None:
                # Number of plane-waves depends on the k-point.  We therefore
                # allow for data to be bigger than needed:
                data = data.ravel()[:self.data.size].reshape(self.data.shape)
            else:
                return PWArray(self.desc, dims, self.comm, data)
        return PWArray(self.desc,
                       self.dims,
                       self.comm,
                       data)

    def copy(self):
        """Create a copy (surprise!)."""
        a = self.new()
        a.data[:] = self.data
        return a

    def sanity_check(self) -> None:
        """Sanity check for real-valued PW expansions.

        Make sure the G=(0,0,0) coefficient doesn't have an imaginary part.
        """
        if self.xp.isnan(self.data).any():
            raise ValueError('NaN value')
        if self.desc.dtype == self.real_dtype and self.desc.comm.rank == 0:
            if (self.data[..., 0].imag != 0.0).any():
                val = self.xp.max(self.xp.abs(self.data[..., 0].imag))
                raise ValueError(
                    f'Imag value of {val}')

    def _arrays(self):
        shape = self.data.shape
        return self.data.reshape((prod(shape[:-1]), shape[-1]))

    @property
    def matrix(self) -> Matrix:
        """Matrix view of data."""
        if self._matrix is not None:
            return self._matrix

        shape = (self.dims[0], prod(self.dims[1:]) * self.myshape[0])
        myshape = (self.mydims[0], prod(self.mydims[1:]) * self.myshape[0])
        dist = (self.comm, -1, 1)
        data = self.data.reshape(myshape)

        if self.desc.dtype == self.real_dtype:
            data = data.view(self.real_dtype)
            shape = (shape[0], shape[1] * 2)

        self._matrix = Matrix(*shape, data=data, dist=dist)
        return self._matrix

    def ifft(self,
             *,
             plan=None,
             grid=None,
             grid_spacing=None,
             out=None,
             blocksize=None,
             periodic=False):
        """Do inverse FFT(s) to uniform grid(s).

        Returns:
            UGArray with values
        :::
                               _ _
              _     --        iG.R
            f(r) =  >  c(G) e
                    --
                     G

        Parameters
        ----------
        plan:
            Plan for inverse FFT.
        grid:
            Target grid.
        out:
            Target UGArray object.
        """
        comm = self.desc.comm
        xp = self.xp
        if out is None:
            if grid is None:
                grid = self.desc.uniform_grid_with_grid_spacing(grid_spacing)
            out = grid.empty(self.dims, xp=xp)
        assert self.desc.dtype == out.desc.dtype, \
            (self.desc.dtype, out.desc.dtype)

        assert not out.desc.zerobc_c.any()
        assert comm.size == out.desc.comm.size, (comm, out.desc.comm)

        plan = plan or out.desc.fft_plans(blocksize=blocksize, xp=xp)
        this = self.gather()

        if plan.blocksize is not None:
            N = prod(self.dims)
            coef_NG = None if this is None else this._arrays()
            out_NR = out.flat()
            for n1 in range(0, N, plan.blocksize):
                n2 = min(n1 + plan.blocksize, N)
                plan.ifft_sphere(
                    coef_NG if coef_NG is None else coef_NG[n1:n2],
                    self.desc, out_NR[n1:n2])
        else:
            if this is not None:
                for coef_G, out1 in zips(this._arrays(), out.flat()):
                    plan.ifft_sphere(coef_G, self.desc, out1)
            else:
                for out1 in out.flat():
                    plan.ifft_sphere(None, self.desc, out1)

        if not periodic:
            out.multiply_by_eikr()

        return out

    def interpolate(self,
                    plan1: fftw.FFTPlans | None = None,
                    plan2: fftw.FFTPlans | None = None,
                    grid: UGDesc | None = None,
                    out: UGArray | None = None) -> UGArray:
        assert plan1 is None
        return self.ifft(plan=plan2, grid=grid, out=out)

    def gather(self, out=None, broadcast=False):
        """Gather coefficients on master."""
        comm = self.desc.comm

        if comm.size == 1:
            if out is None:
                return self
            out.data[:] = self.data
            return out

        if out is None:
            if comm.rank == 0 or broadcast:
                pw = self.desc.new(comm=serial_comm)
                out = pw.empty(self.dims, comm=self.comm, xp=self.xp)
            else:
                out = Empty(self.mydims)

        if comm.rank == 0:
            data = self.xp.empty((comm.size, self.desc.maxmysize),
                                 self.complex_dtype)
        else:
            data = None

        for input, output in zips(self._arrays(), out._arrays()):
            mydata = pad(input, self.desc.maxmysize)
            comm.gather(mydata, 0, data)
            if comm.rank == 0:
                output[:] = data.ravel()[:len(output)]

        if broadcast:
            comm.broadcast(out.data, 0)

        return out if not isinstance(out, Empty) else None

    def scatter_from(self, data: Array1D | PWArray | None = None) -> None:
        """Scatter plane-wave coefficients from rank-0 to all ranks."""
        if isinstance(data, PWArray):
            data = data.data
        comm = self.desc.comm
        if comm.size == 1:
            assert data is not None
            self.data[:] = self.xp.asarray(data)  # is asarray needed?
            return

        if comm.rank == 0:
            assert isinstance(data, np.ndarray | cp.ndarray), f'{type(data)}'
            shape = data.shape
            for fro, to in zips(data.reshape((prod(shape[:-1]), shape[-1])),
                                self._arrays()):
                fro = pad(fro, comm.size * self.desc.maxmysize)
                comm.scatter(fro, to, 0)
        else:
            buf = self.xp.empty(self.desc.maxmysize, self.complex_dtype)
            for to in self._arrays():
                comm.scatter(None, buf, 0)
                to[:] = buf[:len(to)]

    def scatter_everything_from(self, array: PWArray, comm: MPIComm) -> None:
        """Scatter everything from rank-0 to all ranks."""
        assert len(self.dims) == 1
        shape = (self.dims[0], self.desc.shape[0])
        fro = Matrix(*shape,
                     data=array.data)
        to = Matrix(*shape,
                    data=self.data,
                    dist=(comm, self.comm.size, self.desc.comm.size))
        fro.redist(to)

    def _integrate_array(self, other: PWArray | None = None):
        """Internal integral returning an xp array without host scalar sync."""
        dv = self.dv
        if other is not None:
            assert self.comm.size == 1
            assert self.desc.dtype == other.desc.dtype
            a = self._arrays()
            b = other._arrays()
            if self.desc.dtype == self.real_dtype:
                a = a.view(self.real_dtype)
                b = b.view(self.real_dtype)
                dv *= 2
            result = a @ b.T.conj()
            if self.desc.dtype == self.real_dtype and self.desc.comm.rank == 0:
                result -= 0.5 * a[:, :1] @ b[:, :1].T
            self.desc.comm.sum(result)
            result = result.reshape(self.dims + other.dims)
        else:
            if self.desc.comm.rank == 0:
                result = self.data[..., 0]
            else:
                result = self.xp.empty(self.mydims, self.complex_dtype)
            if self.desc.comm.size > 1:
                if result.ndim > 0 and not result.flags.c_contiguous:
                    result = self.xp.ascontiguousarray(result)
                self.desc.comm.broadcast(result, 0)
        if self.desc.dtype == self.real_dtype:
            result = result.real
        return result * dv

    def integrate(self, other: PWArray | None = None) -> np.ndarray:
        """Integral of self or self times cc(other)."""
        result = self._integrate_array(other)
        if result.ndim == 0:
            return result.item()  # convert to scalar
        return result

    def _matrix_elements_correction(self,
                                    M1: Matrix,
                                    M2: Matrix,
                                    out: Matrix,
                                    symmetric: bool) -> None:
        if self.desc.dtype == self.real_dtype:
            if symmetric:
                # Upper triangle could contain garbadge that will overflow
                # when multiplied by 2
                out.data[np.triu_indices(M1.shape[0], 1)] = 42.0
            out.data *= 2.0
            if self.desc.comm.rank == 0:
                correction = M1.data[:, :1] @ M2.data[:, :1].T
                if symmetric:
                    correction *= 0.5 * self.dv
                    out.data -= correction
                    out.data -= correction.T
                else:
                    correction *= self.dv
                    out.data -= correction

    def norm2(self,
              kind: str = 'normal',
              weights: np.ndarray | None = None,
              skip_sum=False) -> np.ndarray:
        r"""Calculate integral over cell.

        For kind='normal' we calculate:::

          /   _  2 _   --    2
          ||a(r)| dr = > |c | V,
          /            --  G
                        G

        where V is the volume of the unit cell.

        And for kind='kinetic':::

           1  --    2  2
          --- > |c |  G V,
           2  --  G
               G

        """
        a_xG = self._arrays().view(self.real_dtype)
        if kind == 'normal':
            assert weights is None
            if self.xp is not np:
                result_x = self.xp.empty((a_xG.shape[0],),
                                         dtype=self.real_dtype)
                pw_norm_gpu(result_x, self._arrays())
            else:
                result_x = self.xp.einsum('xG, xG -> x', a_xG, a_xG)
        elif kind == 'kinetic':
            assert weights is None
            x, G2 = a_xG.shape
            if self.xp is not np:
                result_x = self.xp.empty((x,), dtype=self.real_dtype)
                pw_norm_kinetic_gpu(
                    result_x, self._arrays(),
                    self.desc.ekin_G_xp(self.xp, self.real_dtype))
            else:
                a_xGz = a_xG.reshape((x, G2 // 2, 2))
                result_x = self.xp.einsum('xGz, xGz, G -> x',
                                          a_xGz,
                                          a_xGz,
                                          self.desc.ekin_G_xp(self.xp))
        elif kind == 'weighted':
            assert weights is not None
            x, G2 = a_xG.shape
            a_xGz = a_xG.reshape((x, G2 // 2, 2))
            result_x = self.xp.einsum('xGz, xGz, G -> x',
                                      a_xGz,
                                      a_xGz,
                                      weights)
        else:
            raise ValueError(f'Unknown norm2-kind: {kind}.  '
                             'Must be normal, kinetic or weighted.')
        if self.desc.dtype == self.real_dtype:
            result_x *= 2
            if self.desc.comm.rank == 0:
                if kind == 'normal':
                    result_x -= a_xG[:, 0]**2
                elif kind == 'weighted':
                    assert weights is not None
                    result_x -= a_xG[:, 0]**2 * weights[0]
        if not skip_sum:
            self.desc.comm.sum(result_x)
        return result_x.reshape(self.mydims) * self.dv

    def abs_square(self,
                   weights: Array1D,
                   out: UGArray) -> None:
        """Add weighted absolute square of self to output array.

        With `a_n(G)` being self and `w_n` the weights:::

              _         _    --     -1    _   2
          out(r) <- out(r) + >  |FFT  [a (G)]| w
                             --         n       n
                             n

        """
        pw = self.desc
        domain_comm = pw.comm
        xp = self.xp
        a_nG = self

        # Undistributed work arrays:
        if self.xp is np:
            blocksize = 1
        else:
            bytes_per_grid = max(
                1, int(prod(out.desc.size_c)) * np.dtype(pw.dtype).itemsize)
            blocksize = max(1, min(16, (256 * 1024**2) // bytes_per_grid))
        if (domain_comm.size == 1 and out.desc.comm.size == 1 and
                a_nG.data.ndim == 2 and
                a_nG.data.flags.c_contiguous and
                out.data.flags.c_contiguous and
                out.data.dtype == np.float64 and
                np.ndim(weights) == 1 and
                len(weights) == a_nG.data.shape[0]):
            pw0 = pw
            plan = out.desc.fft_plans(blocksize=blocksize, xp=xp,
                                      dtype=pw.dtype)
            if (xp is np and isinstance(plan, fftw.FFTWPlans) and
                    a_nG.data.dtype == np.complex128):
                if a_nG.data.shape[0] > 0:
                    weights_arr = np.ascontiguousarray(weights,
                                                       dtype=np.float64)
                    if weights_arr.any():
                        is_real = bool(np.issubdtype(pw.dtype, np.floating))
                        Q_G = pw0.indices(plan.tmp_Q.shape[-3:])
                        plan.abs_square(a_nG.data, Q_G, weights_arr,
                                        out.data, is_real, batched=False)
                return

            a_2d = a_nG._arrays()
            N = a_2d.shape[0]
            if N == 0:
                return
            is_real_pw = bool(np.issubdtype(pw.dtype, np.floating))
            real_gpu = (xp is not np and not cupy_is_fake)
            weights_np = (weights if isinstance(weights, np.ndarray)
                          else None)
            weights_xp = xp.ascontiguousarray(
                xp.asarray(weights, dtype=np.float64))
            need_tmp_r = is_real_pw or (not real_gpu)
            a_yR = (out.desc.new(comm=None, dtype=pw.dtype).empty(
                blocksize, xp=xp) if need_tmp_r else None)
            for n1 in range(0, N, blocksize):
                n2 = min(n1 + blocksize, N)
                ny = n2 - n1
                if weights_np is not None:
                    if not weights_np[n1:n2].any():
                        continue
                elif (weights_xp[n1:n2] == 0.0).all():
                    continue
                weight_x = weights_xp[n1:n2]
                if real_gpu:
                    plan.ifft_sphere(a_2d[n1:n2], pw0)
                    if is_real_pw:
                        assert a_yR is not None
                        buf_R = a_yR.data[:ny]
                        buf_R[:] = plan.tmp_R[:ny]
                    else:
                        buf_R = plan.tmp_R[:ny]
                    add_to_density_gpu(weight_x, buf_R, out.data)
                else:
                    assert a_yR is not None
                    a_xR = a_yR[:ny]
                    plan.ifft_sphere(a_2d[n1:n2], pw0, a_xR)
                    if xp is np:
                        if a_xR.data.dtype in (np.float64, np.complex128):
                            for w, a_R in zip(weight_x, a_xR.data):
                                add_to_density(float(w), a_R, out.data)
                        else:
                            for w, a_R in zip(weight_x, a_xR.data):
                                sq_R = (a_R.real**2 + a_R.imag**2
                                        if np.iscomplexobj(a_R) else a_R**2)
                                out.data += float(w) * sq_R
                    else:
                        add_to_density_gpu(weight_x, a_xR.data, out.data)
            return

        if len(a_nG.dims) == 0:
            a_iter = PWArray(
                pw, (1,),
                data=xp.ascontiguousarray(a_nG.data).reshape(
                    (1,) + a_nG.myshape))
            weights_1d = xp.asarray(weights, dtype=np.float64).reshape((1,))
        elif len(a_nG.dims) == 1:
            a_iter = (a_nG if a_nG.data.flags.c_contiguous
                      else PWArray(pw, a_nG.dims, comm=a_nG.comm,
                                   data=xp.ascontiguousarray(a_nG.data)))
            w_arr = xp.asarray(weights, dtype=np.float64)
            if w_arr.ndim == 0:
                weights_1d = xp.ones(
                    (a_nG.mydims[0],), dtype=np.float64) * float(w_arr)
            else:
                weights_1d = w_arr.reshape((a_nG.mydims[0],))
        else:
            n_flat = prod(a_nG.mydims)
            a_iter = PWArray(
                pw, (n_flat,),
                data=xp.ascontiguousarray(a_nG.data).reshape(
                    (n_flat,) + a_nG.myshape))
            w_arr = xp.asarray(weights, dtype=np.float64)
            if w_arr.ndim == 0:
                weights_1d = xp.ones(
                    (n_flat,), dtype=np.float64) * float(w_arr)
            elif w_arr.shape == a_nG.mydims or w_arr.size == n_flat:
                weights_1d = w_arr.reshape((n_flat,))
            elif w_arr.ndim == 1 and len(w_arr) == a_nG.mydims[0]:
                bshape = (a_nG.mydims[0],) + (1,) * (len(a_nG.mydims) - 1)
                weights_1d = xp.broadcast_to(
                    w_arr.reshape(bshape), a_nG.mydims).reshape((n_flat,))
            else:
                raise ValueError(
                    f'Incompatible weights shape {w_arr.shape} '
                    f'for dims {a_nG.mydims}')

        desc0 = out.desc.new(comm=None, dtype=pw.dtype)
        pw0 = pw.new(comm=None)
        plan = desc0.fft_plans(blocksize=blocksize, xp=xp)

        a_yG = pw0.empty(blocksize, xp=xp)
        b1_R = out.desc.new(comm=None, dtype=float).zeros(xp=xp)

        if (xp is np and isinstance(plan, fftw.FFTWPlans) and
                a_iter.data.dtype == np.complex128):
            is_real = bool(np.issubdtype(pw.dtype, np.floating))
            Q_G = pw0.indices(plan.tmp_Q.shape[-3:])
            weights_arr = np.ascontiguousarray(weights_1d, dtype=np.float64)
            for n_x, a_xG in a_iter.fullshape_iter_by_dims(a_yG):
                if len(n_x) == 0:
                    continue
                weight_x = np.ascontiguousarray(weights_arr[n_x],
                                                dtype=np.float64)
                if not weight_x.any():
                    continue
                plan.abs_square(a_xG.data, Q_G, weight_x, b1_R.data,
                                is_real, batched=(len(n_x) > 1))
        else:
            a_yR = desc0.empty(blocksize, xp=xp)

            for n_x, a_xG in a_iter.fullshape_iter_by_dims(a_yG):
                # TODO: Vectorize
                if len(n_x) == 0:
                    # This rank has no data.
                    continue
                weight_x = xp.ascontiguousarray(weights_1d[n_x])
                a_xR = a_yR[:len(n_x)]
                if (weight_x == 0.0).all():
                    continue

                plan.ifft_sphere(a_xG.data, pw0, a_xR)
                if xp is np:
                    if a_xR.data.dtype in (np.float64, np.complex128):
                        for weight, a_R in zip(weight_x, a_xR.data):
                            add_to_density(float(weight), a_R, b1_R.data)
                    else:
                        for weight, a_R in zip(weight_x, a_xR.data):
                            sq_R = (a_R.real**2 + a_R.imag**2
                                    if np.iscomplexobj(a_R) else a_R**2)
                            b1_R.data += float(weight) * sq_R
                else:
                    add_to_density_gpu(weight_x, a_xR.data,
                                       b1_R.data)

        domain_comm.sum(b1_R.data)
        if out.desc.comm.size == 1:
            res_R = b1_R.data
        else:
            b_R = out.desc.new(dtype=float).empty(xp=xp)
            b_R.scatter_from(b1_R)
            res_R = b_R.data
        if res_R.dtype != out.data.dtype:
            out.data += res_R.astype(out.data.dtype)
        else:
            out.data += res_R

    def to_pbc_grid(self):
        return self

    def from_pbc_grid(self, pbc_array):
        self.data[:] = pbc_array.data

    def randomize(self, seed: int | None = None) -> None:
        """Insert random numbers between -0.5 and 0.5 into data."""
        if seed is None:
            seed = self.comm.rank + self.desc.comm.rank * self.comm.size
        rng = self.xp.random.default_rng(seed)

        batches = self.data.size // 5_000_000 + 1
        arrays = self.xp.array_split(self.data, batches)
        is_real = self.desc.dtype == self.real_dtype
        ekin_G = self.xp.asarray(self.desc.ekin_G)
        for a in arrays:
            # numpy does not require shape, cupy does
            # cupy just makes all elements equal to one random number
            aview = a.view(dtype=self.real_dtype)
            rng.random(aview.shape, out=aview, dtype=self.real_dtype)

            # Uniform distribution inside unit circle
            a[:] = a.real**0.5 * self.xp.exp(2j * self.xp.pi * a.imag)

            # Damp high spatial frequencies
            a[..., :] *= 0.5 / (1.00 + ekin_G[..., :])

            # Make sure gamma point G=0 does not have imaginary part
            if is_real and self.desc.comm.rank == 0:
                a[..., 0].imag = 0.0

    def moment(self):
        pw = self.desc
        # Masks:
        m0_G, m1_G, m2_G = (i_G == 0 for i_G in pw.indices_cG)
        a_G = self.gather()
        if a_G is not None:
            b_G = a_G.data.imag
            b_cs = [b_G[m1_G & m2_G],
                    b_G[m0_G & m2_G],
                    b_G[m0_G & m1_G]]
            d_c = [b_s[1:] @ (1.0 / np.arange(1, len(b_s)))
                   for b_s in b_cs]
            m_v = d_c @ pw.cell_cv / pi * pw.dv
        else:
            m_v = np.empty(3)
        pw.comm.broadcast(m_v, 0)
        return m_v

    def boundary_value(self, axis: int) -> float:
        """Calculate average value at boundary of box."""
        assert axis == 2
        pw = self.desc
        assert self.desc.dtype == self.real_dtype
        value = self.data.real[pw.onaxis_mask()].sum() * 2
        if self.desc.comm.rank == 0:
            value -= self.data[0].real
        return self.desc.comm.sum_scalar(value)

    def morph(self, pw: PWDesc) -> PWArray:
        """Transform expansion to new cell."""
        in_xG = self.gather()
        if in_xG is not None:
            pwin = in_xG.desc
            pwout = pw.new(comm=None)

            in_cG = pwin.indices_cG
            out_cG = pwout.indices_cG
            if in_cG.shape[1] > 0 and out_cG.shape[1] > 0:
                min_c = np.minimum(in_cG.min(axis=1), out_cG.min(axis=1))
                max_c = np.maximum(in_cG.max(axis=1), out_cG.max(axis=1))
                size_c = tuple((max_c - min_c + 1).tolist())
                Q_out = np.ravel_multi_index(out_cG - min_c[:, None], size_c)
                Q_in = np.ravel_multi_index(in_cG - min_c[:, None], size_c)
                G_Q = np.full(prod(size_c), -1, dtype=np.int32)
                G_Q[Q_out] = np.arange(len(Q_out), dtype=np.int32)
                G_in = G_Q[Q_in]
                mask = G_in >= 0
                G_G0 = G_in[mask]
                G0_G = np.nonzero(mask)[0]
            else:
                G_G0 = np.empty(0, dtype=np.int32)
                G0_G = np.empty(0, dtype=np.int32)

            out0_xG = pwout.zeros(self.dims,
                                  comm=self.comm,
                                  xp=self.xp)
            if len(G_G0) > 0:
                if self.xp is np:
                    out0_xG.data[..., G_G0] = in_xG.data[..., G0_G]
                else:
                    out0_xG.data[..., self.xp.asarray(G_G0)] = (
                        in_xG.data[..., self.xp.asarray(G0_G)])
        else:
            out0_xG = None

        out_xG = pw.zeros(self.dims,
                          comm=self.comm,
                          xp=self.xp)
        out_xG.scatter_from(out0_xG)
        return out_xG

    def add_ked(self,
                occ_n: Array1D,
                taut_R: UGArray) -> None:
        psit_nG = self
        pw = psit_nG.desc
        xp = psit_nG.xp
        domain_comm = pw.comm
        occ_arr = np.asarray(occ_n, dtype=float)
        mask = np.abs(occ_arr) > 0.0
        if not mask.any():
            return

        idx = np.flatnonzero(mask)
        f_active = occ_arr[idx]
        n_active = len(f_active)
        if idx[-1] - idx[0] + 1 == n_active:
            psit_active = psit_nG[int(idx[0]):int(idx[-1]) + 1]
        else:
            psit_active = pw.from_data(psit_nG.data[xp.asarray(idx)])

        B = min(n_active, 16 if xp is not np else 4)
        desc0 = taut_R.desc.new(comm=None, dtype=pw.dtype)
        pw0 = pw.new(comm=None)
        plan = desc0.fft_plans(blocksize=3 * B, xp=xp)
        Gplusk1_Gv = pw0.reciprocal_vectors(xp)
        iG_vG = xp.ascontiguousarray(
            xp.asarray(1j * Gplusk1_Gv.T, dtype=psit_nG.data.dtype))

        direct_local = (domain_comm.size == 1 and taut_R.desc.comm.size == 1)
        taut_target = (taut_R if direct_local
                       else taut_R.desc.new(comm=None).zeros(xp=xp))

        def _accum_batch(coef_yG, f_y):
            ny = len(f_y)
            ny3 = 3 * ny
            plan.ifft_sphere_deriv(coef_yG, iG_vG, pw0)
            dpsit_3yR = plan.tmp_R[:ny3]
            if xp is np:
                w_3y = np.tile(0.5 * f_y, 3)
                for w, dpsit_R in zip(w_3y, dpsit_3yR):
                    add_to_density(float(w), dpsit_R, taut_target.data)
            elif cupy_is_fake:
                w_3y = np.tile(0.5 * f_y, 3)
                for w, dpsit_R in zip(w_3y, dpsit_3yR):
                    add_to_density(float(w), dpsit_R._data,
                                   taut_target.data._data)
            else:
                w_3y = xp.asarray(np.tile(0.5 * f_y, 3), dtype=float)
                add_to_density_gpu(
                    w_3y, xp.ascontiguousarray(dpsit_3yR), taut_target.data)

        if domain_comm.size == 1:
            for b0 in range(0, n_active, B):
                b1 = min(b0 + B, n_active)
                _accum_batch(psit_active.data[b0:b1], f_active[b0:b1])
        else:
            psit_yG = pw0.empty(B, xp=xp)
            for n_x, psit_xG in psit_active.fullshape_iter_by_dims(psit_yG):
                if len(n_x) == 0:
                    continue
                _accum_batch(psit_xG.data, f_active[n_x])

        if not direct_local:
            domain_comm.sum(taut_target.data)
            tmp_R = taut_R.new()
            tmp_R.scatter_from(taut_target)
            taut_R.data += tmp_R.data

    def transform(self,
                  U_cc: np.ndarray,
                  complex_conjugate: bool = False,
                  pw: PWDesc | None = None) -> PWArray:
        """Symmetry-transform data."""
        pw1 = self.desc
        assert pw1.comm.size == 1
        pw2 = pw
        if complex_conjugate:
            U_cc = -np.asarray(U_cc)
        kpt2_c = U_cc @ pw1.kpt_c
        if pw2 is None:
            pw2 = pw1.new(kpt=kpt2_c)
        else:
            assert np.allclose(pw2.kpt_c, kpt2_c)

        size_c = np.ptp(pw1.indices_cG, axis=1) + 1
        if pw1.dtype == float:
            size_c[1:] *= 2
        Q1_G = np.ravel_multi_index(U_cc @ pw1.indices_cG,
                                    size_c,
                                    mode='wrap')
        Q2_G = np.ravel_multi_index(pw2.indices_cG,  # type: ignore
                                    size_c,
                                    mode='wrap')
        G_Q = np.empty(np.prod(size_c), dtype=int)
        G_Q[:] = -1
        G_Q[Q1_G] = np.arange(len(Q1_G), dtype=int)
        G1_G2 = G_Q[Q2_G]
        if pw1.dtype == float:
            outside_G2 = G1_G2 == -1
            Q2_G = np.ravel_multi_index(
                -pw2.indices_cG[:, outside_G2],  # type: ignore
                size_c,
                mode='wrap')
            G1_G2[outside_G2] = G_Q[Q2_G]
        assert -1 not in G1_G2
        data = self.xp.ascontiguousarray(
            self.data[..., self.xp.asarray(G1_G2)])
        if pw1.dtype == float:
            outside_xp = self.xp.asarray(outside_G2)
            data.imag[..., outside_xp] = -data.imag[..., outside_xp]
        if complex_conjugate:
            data.imag *= -1
        return PWArray(pw2, self.dims, self.comm, data)

    def trace_inner_product(self, other: PWArray) -> float:
        assert self.comm.size == 1
        assert self.desc.dtype == other.desc.dtype
        result = 0.0
        for a, b in zip(self._arrays(), other._arrays()):
            result += np.vdot(a, b)
        if self.desc.dtype == self.real_dtype and self.desc.comm.rank == 0:
            result -= 0.5 * np.vdot(self.data[:, 0], other.data[:, 0])
        result = self.desc.comm.sum_scalar(result.real)
        if self.desc.dtype == self.real_dtype:
            result *= 2
        return result * self.dv


def pw_to_grid(x_h: PWArray | None, grid: UGDesc) -> UGArray:
    """Reconstruct a real-space field on `grid` from PW coefficients.

    `x_h` may be `None` on some ranks (e.g. all but an elected owning
    rank), or present everywhere as a shard of a domain-distributed
    array. Either way, gathering it leaves (at most) a single rank
    holding the full coefficient set (``x0_h``), which is then
    inverse-FFT'd there and `scatter_from` distributes the result
    across `grid`.
    """
    x0_h = x_h.gather() if x_h is not None else None
    x_r = grid.empty()
    x_r.scatter_from(x0_h.ifft(grid=grid.new(comm=None))
                     if x0_h is not None else None)
    return x_r


class Empty:
    def __init__(self, dims):
        self.dims = dims

    def _arrays(self):
        for _ in range(prod(self.dims)):
            yield


def find_reciprocal_vectors(ecut: float,
                            cell: Array2D,
                            kpt=np.zeros(3),
                            dtype=complex) -> tuple[Array2D,
                                                    Array1D,
                                                    Array2D]:
    """Find reciprocal lattice vectors inside sphere.

    >>> cell = np.eye(3)
    >>> ecut = 0.5 * (2 * pi)**2
    >>> G, e, i = find_reciprocal_vectors(ecut, cell)
    >>> G
    array([[ 0.        ,  0.        ,  0.        ],
           [ 0.        ,  0.        ,  6.28318531],
           [ 0.        ,  0.        , -6.28318531],
           [ 0.        ,  6.28318531,  0.        ],
           [ 0.        , -6.28318531,  0.        ],
           [ 6.28318531,  0.        ,  0.        ],
           [-6.28318531,  0.        ,  0.        ]])
    >>> e
    array([ 0.       , 19.7392088, 19.7392088, 19.7392088, 19.7392088,
           19.7392088, 19.7392088])
    >>> i
    array([[ 0,  0,  0,  0,  0,  1, -1],
           [ 0,  0,  0,  1, -1,  0,  0],
           [ 0,  1, -1,  0,  0,  0,  0]], dtype=int16)
    """
    Gcut = (2 * ecut)**0.5
    n = Gcut * (cell**2).sum(axis=1)**0.5 / (2 * pi) + abs(kpt)
    size = 2 * n.astype(int) + 4

    real = np.issubdtype(dtype, np.floating)
    if real:
        size[2] = size[2] // 2 + 1

    def _wrapped_axis(s: int) -> np.ndarray:
        arr = np.arange(s, dtype=np.int16)
        h = s // 2
        arr += h
        arr %= s
        arr -= h
        return arr

    s0, s1, s2 = int(size[0]), int(size[1]), int(size[2])
    h0, h1, h2 = s0 // 2, s1 // 2, s2 // 2
    i0 = _wrapped_axis(s0)
    i1 = _wrapped_axis(s1)
    i2 = np.arange(s2, dtype=np.int16) if real else _wrapped_axis(s2)

    # Calculate reciprocal lattice vectors:
    B_cv = 2.0 * pi * np.linalg.inv(cell).T
    kpt_arr = np.asarray(kpt, dtype=np.float64)
    g0_v = (i0 + kpt_arr[0])[:, None] * B_cv[0]
    g1_v = (i1 + kpt_arr[1])[:, None] * B_cv[1]
    g2_v = (i2 + kpt_arr[2])[:, None] * B_cv[2]

    if real:
        i1_pos = i1 > 0
        i2_pos = i2 > 0
        i1_zero = i1 == 0

    g_chunks = []
    e_chunks = []
    i0_chunks = []
    i1_chunks = []
    i2_chunks = []

    chunk = max(1, min(s0, 16))
    for q0 in range(0, s0, chunk):
        q1 = min(q0 + chunk, s0)
        g01_v = g0_v[q0:q1, None, :] + g1_v[None, :, :]
        G_blk = g01_v[:, :, None, :] + g2_v[None, None, :, :]
        ekin_blk = 0.5 * (
            G_blk[..., 0]**2 + G_blk[..., 1]**2 + G_blk[..., 2]**2)
        mask_blk = ekin_blk <= ecut

        if q0 <= h0 < q1:
            assert not mask_blk[h0 - q0].any()
        assert not mask_blk[:, h1, :].any()
        if not real:
            assert not mask_blk[:, :, h2].any()
        else:
            assert not mask_blk[:, :, -1].any()

        if real:
            i0_nonneg = i0[q0:q1] >= 0
            mask_blk &= (
                i2_pos[None, None, :] |
                i1_pos[None, :, None] |
                (i0_nonneg[:, None, None] & i1_zero[None, :, None]))

        idx0, idx1, idx2 = np.nonzero(mask_blk)
        if idx0.size > 0:
            g_chunks.append(G_blk[idx0, idx1, idx2])
            e_chunks.append(ekin_blk[idx0, idx1, idx2])
            i0_chunks.append(i0[q0 + idx0])
            i1_chunks.append(i1[idx1])
            i2_chunks.append(i2[idx2])

    if not g_chunks:
        return (np.empty((0, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((3, 0), dtype=np.int16))
    if len(g_chunks) == 1:
        G_plus_k = g_chunks[0]
        ekin = e_chunks[0]
        indices = np.vstack((i0_chunks[0], i1_chunks[0], i2_chunks[0]))
    else:
        G_plus_k = np.concatenate(g_chunks, axis=0)
        ekin = np.concatenate(e_chunks, axis=0)
        indices = np.vstack((np.concatenate(i0_chunks),
                             np.concatenate(i1_chunks),
                             np.concatenate(i2_chunks)))

    return G_plus_k, ekin, indices
