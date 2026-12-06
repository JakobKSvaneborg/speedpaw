from __future__ import annotations

import contextlib
from collections import OrderedDict
from collections.abc import Callable
from functools import partial
from math import pi

import numpy as np
from scipy.linalg.blas import ctrsm, dtrmm, dtrsm, strsm, ztrmm, ztrsm

from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArrays, AtomDistribution
from gpaw.core.atom_centered_functions import AtomCenteredFunctions
from gpaw.core.matrix import root_cholesky, root_invcholesky
from gpaw.core.plane_waves import PWArray
from gpaw.core.uniform_grid import UGArray, UGDesc
from gpaw.fftw import get_efficient_fft_size
from gpaw.gpu import XP, as_np, cupy as cp, cupy_is_fake, is_hip
import gpaw.cgpaw as cgpaw
from gpaw.mpi import MPIComm, receive, send, serial_comm
from gpaw.new import prod, trace, zips
from gpaw.new.potential import Potential
from gpaw.new.wave_functions import WaveFunctions
from gpaw.setup import Setups
from gpaw.typing import Array2D, Array3D, Vector
from gpaw.utilities import as_complex_dtype, as_real_dtype

_P_WORK_MAX_ENTRIES = 2
_P_WORK_MAX_BYTES = 256 * 1024 * 1024
_P_work_cache: OrderedDict[tuple, list[AtomArrays]] = OrderedDict()

_HOST_ONE_F32 = np.ones(1, dtype=np.float32)
_HOST_ONE_F64 = np.ones(1, dtype=np.float64)
_HOST_ONE_C64 = np.ones(1, dtype=np.complex64)
_HOST_ONE_C128 = np.ones(1, dtype=np.complex128)

_CPU_TRSM_MAP = {
    np.dtype(np.float32): strsm,
    np.dtype(np.float64): dtrsm,
    np.dtype(np.complex64): ctrsm,
    np.dtype(np.complex128): ztrsm,
}


def _get_gpu_trsm(dtype):
    """Return cuBLAS TRSM dispatcher tuple for direct Cholesky solve."""
    dt = np.dtype(dtype)
    if cupy_is_fake or dt.char not in ('f', 'd', 'F', 'D'):
        return None
    cuda_mod = getattr(cp, 'cuda', None)
    cublas = getattr(cuda_mod, 'cublas', None)
    if cublas is None:
        return None
    fn_map = {
        'f': ('strsm', _HOST_ONE_F32),
        'd': ('dtrsm', _HOST_ONE_F64),
        'F': ('ctrsm', _HOST_ONE_C64),
        'D': ('ztrsm', _HOST_ONE_C128),
    }
    fn_name, one = fn_map[dt.char]
    trsm_fn = getattr(cublas, fn_name, None)
    if trsm_fn is None:
        return None
    return (cublas, trsm_fn, one)


def _gpu_trsm_left(trsm_info, L_mat, B_mat) -> None:
    """In-place solve ``L_mat @ X = B_mat`` -> ``B_mat = L_mat^{-1} @ B_mat``.

    ``L_mat`` is row-major lower-triangular ``(nb, nb)`` (so column-major
    ``L_mat^T`` is upper-triangular); ``B_mat`` is row-major ``(nb, ncols)``
    C-contiguous (column-major ``B_mat^T`` of shape ``(ncols, nb)``).
    Solving ``X^T @ L_mat^T = B_mat^T`` via cuBLAS ``TRSM`` overwrites
    ``B_mat`` in-place with zero temporary allocations.
    """
    nb, ncols = B_mat.shape
    if nb <= 0 or ncols <= 0:
        return
    cublas, trsm_fn, one = trsm_info
    handle = cp.cuda.device.get_cublas_handle()
    orig_mode = cublas.getPointerMode(handle)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    try:
        trsm_fn(
            handle,
            cublas.CUBLAS_SIDE_RIGHT,
            cublas.CUBLAS_FILL_MODE_UPPER,
            cublas.CUBLAS_OP_N,
            cublas.CUBLAS_DIAG_NON_UNIT,
            ncols,
            nb,
            one.ctypes.data,
            L_mat.data.ptr,
            nb,
            B_mat.data.ptr,
            ncols)
    finally:
        cublas.setPointerMode(handle, orig_mode)


def _get_gpu_trmm(dtype):
    """Return TRMM dispatcher tuple if native/cuBLAS GPU trmm is usable."""
    if cupy_is_fake or dtype not in (np.float64, np.complex128):
        return None
    itemsize = 8 if dtype == np.float64 else 16
    trmm_gpu = getattr(cgpaw, 'trmm_gpu', None)
    if trmm_gpu is not None:
        return ('cgpaw', trmm_gpu, itemsize)
    cuda_mod = getattr(cp, 'cuda', None)
    cublas = getattr(cuda_mod, 'cublas', None)
    if cublas is None:
        return None
    fn_name = 'dtrmm' if dtype == np.float64 else 'ztrmm'
    trmm_fn = getattr(cublas, fn_name, None)
    if trmm_fn is None:
        return None
    one = _HOST_ONE_F64 if dtype == np.float64 else _HOST_ONE_C128
    return ('cublas', cublas, trmm_fn, one)


def _gpu_trmm_left(trmm_info, L_mat, B_mat, C_mat=None) -> None:
    """Compute C_mat = L_mat @ B_mat on GPU via native or cuBLAS dtrmm/ztrmm.

    L_mat is row-major lower-triangular (nb, nb); B_mat and C_mat are
    row-major (nb, ncols) C-contiguous arrays.  C_mat may alias B_mat
    when in-place CUDA execution is requested.
    """
    nb, ncols = B_mat.shape
    if nb <= 0 or ncols <= 0:
        return
    if C_mat is None:
        C_mat = B_mat
    if trmm_info[0] == 'cgpaw':
        _, trmm_gpu, itemsize = trmm_info
        stream_ptr = None
        try:
            stream_ptr = int(cp.cuda.get_current_stream().ptr)
        except Exception:
            stream_ptr = None
        trmm_gpu(
            ncols, nb,
            L_mat.data.ptr, nb,
            B_mat.data.ptr, ncols,
            C_mat.data.ptr, ncols,
            'R', 'U', 'N', 'N',
            itemsize, stream_ptr)
        return

    _, cublas, trmm_fn, one = trmm_info
    handle = cp.cuda.device.get_cublas_handle()
    orig_mode = cublas.getPointerMode(handle)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    try:
        trmm_fn(
            handle,
            cublas.CUBLAS_SIDE_RIGHT,
            cublas.CUBLAS_FILL_MODE_UPPER,
            cublas.CUBLAS_OP_N,
            cublas.CUBLAS_DIAG_NON_UNIT,
            ncols,
            nb,
            one.ctypes.data,
            L_mat.data.ptr,
            nb,
            B_mat.data.ptr,
            ncols,
            C_mat.data.ptr,
            ncols,
        )
    finally:
        cublas.setPointerMode(handle, orig_mode)


def _p_work_device_and_stream(xp, data) -> tuple[int, int]:
    if xp is np or cupy_is_fake:
        return -1, 0
    try:
        dev = int(getattr(getattr(data, 'device', None), 'id',
                          xp.cuda.runtime.getDevice()))
    except Exception:
        dev = 0
    try:
        stream = int(xp.cuda.get_current_stream().ptr)
    except Exception:
        stream = 0
    return dev, stream


def _checkin_p_work(key: tuple, work: AtomArrays) -> None:
    if (work.data.nbytes > _P_WORK_MAX_BYTES or
            not work.data.flags.c_contiguous):
        return
    bucket = _P_work_cache.get(key)
    if bucket is None:
        bucket = []
        _P_work_cache[key] = bucket
    if len(bucket) >= 2:
        return
    bucket.append(work)
    _P_work_cache.move_to_end(key)
    while sum(len(b) for b in _P_work_cache.values()) > _P_WORK_MAX_ENTRIES:
        oldest_key, oldest_bucket = next(iter(_P_work_cache.items()))
        oldest_bucket.pop(0)
        if not oldest_bucket:
            _P_work_cache.pop(oldest_key, None)


class PWFDWaveFunctions(WaveFunctions, XP):
    def __init__(self,
                 psit_nX: XArray,
                 *,
                 spin: int,
                 q: int,
                 k: int,
                 setups: Setups,
                 relpos_ac: Array2D,
                 atomdist: AtomDistribution,
                 domain_band_comm: MPIComm,
                 weight: float = 1.0,
                 ncomponents: int = 1,
                 qspiral_v: Vector | None = None):
        # assert isinstance(atomdist, AtomDistribution)
        self.psit_nX = psit_nX
        nbands = psit_nX.dims[0]
        super().__init__(setups=setups,
                         nbands=nbands,
                         spin=spin,
                         q=q,
                         k=k,
                         kpt_c=psit_nX.desc.kpt_c,
                         relpos_ac=relpos_ac,
                         atomdist=atomdist,
                         weight=weight,
                         ncomponents=ncomponents,
                         qspiral_v=qspiral_v,
                         dtype=psit_nX.desc.dtype,
                         domain_band_comm=domain_band_comm,
                         band_comm=psit_nX.comm)
        self._pt_aiX: AtomCenteredFunctions | None = None
        self.orthonormalized = False
        self.bytes_per_band = (prod(self.array_shape(global_shape=True)) *
                               psit_nX.desc.itemsize)
        XP.__init__(self, self.psit_nX.xp)
        self.other_spin: PWFDWaveFunctions | None = None

    @classmethod
    def from_wfs(cls,
                 wfs: PWFDWaveFunctions,
                 psit_nX: XArray,
                 relpos_ac=None,
                 atomdist=None,
                 domain_band_comm=None) -> PWFDWaveFunctions:
        return cls(
            psit_nX,
            spin=wfs.spin,
            q=wfs.q,
            k=wfs.k,
            setups=wfs.setups,
            relpos_ac=wfs.relpos_ac if relpos_ac is None else relpos_ac,
            atomdist=atomdist or wfs.atomdist,
            weight=wfs.weight,
            ncomponents=wfs.ncomponents,
            domain_band_comm=domain_band_comm or wfs.domain_band_comm,
            qspiral_v=wfs.qspiral_v)

    def __del__(self):
        # We could be reading from a gpw-file
        data = self.psit_nX.data
        if hasattr(data, 'fd'):
            data.fd.close()

    def _short_string(self, global_shape: tuple[int]) -> str:
        return self.psit_nX.desc._short_string(global_shape)

    def array_shape(self, global_shape=False):
        if global_shape:
            shape = self.psit_nX.desc.global_shape()
        else:
            shape = self.psit_nX.desc.myshape
        if self.ncomponents == 4:
            shape = (2,) + shape
        return shape

    @property
    def pt_aiX(self) -> AtomCenteredFunctions:
        """PAW projector functions.

        :::

            ~a _
            p (r)
             i
        """
        if self._pt_aiX is None:
            if self.other_spin is not None:
                self._pt_aiX = self.other_spin.pt_aiX
            else:
                self._pt_aiX = self.psit_nX.desc.atom_centered_functions(
                    [setup.pt_j for setup in self.setups],
                    self.relpos_ac,
                    atomdist=self.atomdist,
                    qspiral_v=self.qspiral_v,
                    xp=self.psit_nX.xp,
                    save_memory=False)
        return self._pt_aiX

    @property
    def P_ani(self) -> AtomArrays:
        """PAW projections.

        :::

             ~a  ~
            <p | ψ >
              i   n
        """
        if self._P_ani is None:
            self._P_ani = self.pt_aiX.empty(self.psit_nX.dims,
                                            self.psit_nX.comm)
            if self.psit_nX.data is None:
                raise RuntimeError('There are no projections or wavefunctions')
            self.pt_aiX.integrate(self.psit_nX, self._P_ani)
        return self._P_ani

    def _p_work_key(self, P_ani: AtomArrays) -> tuple:
        xp = P_ani.layout.xp
        dev, stream = _p_work_device_and_stream(xp, P_ani.data)
        return (id(xp),
                dev,
                stream,
                P_ani.data.dtype,
                P_ani.data.shape,
                P_ani.dims,
                id(P_ani.comm),
                id(P_ani.domain_comm))

    def _checkout_P_work_ani(
            self, P_ani: AtomArrays) -> tuple[tuple, AtomArrays]:
        key = self._p_work_key(P_ani)
        bucket = _P_work_cache.get(key)
        if bucket:
            for idx in range(len(bucket) - 1, -1, -1):
                work = bucket[idx]
                if (work is not P_ani and
                        work.data is not P_ani.data and
                        work.data.flags.c_contiguous and
                        len(work.layout) == len(P_ani.layout) and
                        work.layout == P_ani.layout):
                    bucket.pop(idx)
                    if not bucket:
                        _P_work_cache.pop(key, None)
                    else:
                        _P_work_cache.move_to_end(key)
                    return key, work
        return key, P_ani.new()

    @contextlib.contextmanager
    def _acquire_P_work_ani(self, P_ani: AtomArrays):
        key, work = self._checkout_P_work_ani(P_ani)
        try:
            yield work
        finally:
            _checkin_p_work(key, work)

    def _get_P_work_ani(self, P_ani: AtomArrays) -> AtomArrays:
        key = self._p_work_key(P_ani)
        bucket = _P_work_cache.get(key)
        if bucket:
            for work in reversed(bucket):
                if (work is not P_ani and
                        work.data is not P_ani.data and
                        work.data.flags.c_contiguous and
                        len(work.layout) == len(P_ani.layout) and
                        work.layout == P_ani.layout):
                    _P_work_cache.move_to_end(key)
                    return work
        work = P_ani.new()
        _checkin_p_work(key, work)
        return work

    def move(self,
             relpos_ac: Array2D,
             atomdist: AtomDistribution,
             move_wave_functions: Callable[..., None]) -> None:
        if self.psit_nX.data is not None:
            move_wave_functions(
                self.relpos_ac,
                relpos_ac,
                self.P_ani,
                self.psit_nX,
                self.setups)
        super().move(relpos_ac, atomdist, move_wave_functions)
        self.orthonormalized = False
        if self.other_spin is None and self._pt_aiX is not None:
            self._pt_aiX.move(relpos_ac, atomdist)

    def add_to_density(self,
                       nt_sR: UGArray,
                       D_asii: AtomArrays) -> None:
        occ_n = self.weight * self.spin_degeneracy * self.myocc_n

        self.add_to_atomic_density_matrices(occ_n, D_asii)

        if self.ncomponents < 4:
            self.psit_nX.abs_square(weights=occ_n, out=nt_sR[self.spin])
            return

        psit_nsG = self.psit_nX
        assert isinstance(psit_nsG, PWArray)

        tmp_sR = nt_sR.desc.new(dtype=complex).empty(2, xp=self.xp)
        p1_R, p2_R = tmp_sR.data
        nt_xR = nt_sR.data

        for f, psit_sG in zips(occ_n, psit_nsG):
            psit_sG.ifft(out=tmp_sR)
            p11_R = p1_R.real**2 + p1_R.imag**2
            p22_R = p2_R.real**2 + p2_R.imag**2
            p12_R = p1_R.conj() * p2_R
            nt_xR[0] += f * (p11_R + p22_R)
            nt_xR[1] += 2 * f * p12_R.real
            nt_xR[2] += 2 * f * p12_R.imag
            nt_xR[3] += f * (p11_R - p22_R)

    def add_to_ked(self, taut_sR) -> None:
        occ_n = self.weight * self.spin_degeneracy * self.myocc_n
        self.psit_nX.add_ked(occ_n, taut_sR[self.spin])

    @trace
    def orthonormalize(self, psit2_nX=None):
        r"""Orthonormalize wave functions.

        Computes the overlap matrix:::

               / ~ _ *~ _   _   ---  a  * a   a
          S  = | ψ(r) ψ(r) dr + >  (P  ) P  ΔS
           mn  /  m    n        ---  im   jn  ij
                                aij

        With `LSL^\dagger=1`, we update the wave functions and projections
        inplace like this:::

                --  *
          Ψ  <- >  L  Ψ ,
           m    --  mn n
                n

        and:::

           a     --  *  a
          P   <- >  L  P  .
           mi    --  mn ni
                 n

        """
        if self.orthonormalized:
            return
        psit_nX = self.psit_nX
        domain_comm = psit_nX.desc.comm
        P_ani = self.P_ani

        with self._acquire_P_work_ani(P_ani) as P2_ani:
            dS_aii = self.setups.get_overlap_corrections(
                P_ani.layout.atomdist,
                self.xp,
                dtype=as_real_dtype(P_ani.data.dtype))

            # We are actually calculating S^*:
            S = psit_nX.matrix_elements(psit_nX, domain_sum=False, cc=True)
            P_ani.block_diag_multiply(dS_aii, out_ani=P2_ani)
            P_ani.matrix.multiply(
                P2_ani, opb='C', symmetric=True, out=S, beta=1.0)
            if domain_comm.size > 1:
                domain_comm.sum(S.data, 0)

            # Fast direct Cholesky (potrf) + in-place triangular solve (TRSM)
            # for band-local C-contiguous matrices: avoids computing L^{-1}
            # (solve against identity) and temporary copy buffers.
            if (psit_nX.comm.size == 1 and S.data.flags.c_contiguous):
                psit_mat = psit_nX.matrix.data
                P_mat = P_ani.matrix.data
                layouts_ok = (
                    psit_mat.dtype == S.data.dtype and
                    psit_mat.flags.c_contiguous and
                    (P_ani.data.size == 0 or
                     (P_mat.dtype == S.data.dtype and
                      P_mat.flags.c_contiguous)))
                if layouts_ok and self.xp is cp:
                    gpu_trsm = _get_gpu_trsm(S.data.dtype)
                    if gpu_trsm is not None:
                        root_cholesky(S, domain_comm)
                        if domain_comm.size > 1:
                            domain_comm.broadcast(S.data, 0)
                        if psit_mat.shape[0] > 0 and psit_mat.shape[1] > 0:
                            _gpu_trsm_left(gpu_trsm, S.data, psit_mat)
                        if P_mat.shape[0] > 0 and P_mat.shape[1] > 0:
                            _gpu_trsm_left(gpu_trsm, S.data, P_mat)
                        self.orthonormalized = True
                        return
                elif layouts_ok and self.xp is np:
                    cpu_trsm = _CPU_TRSM_MAP.get(np.dtype(S.data.dtype))
                    if cpu_trsm is not None:
                        root_cholesky(S, domain_comm)
                        if domain_comm.size > 1:
                            domain_comm.broadcast(S.data, 0)
                        if psit_mat.shape[0] > 0 and psit_mat.shape[1] > 0:
                            cpu_trsm(1.0, S.data.T, psit_mat.T,
                                     side=1, lower=0, trans_a=0, diag=0,
                                     overwrite_b=1)
                        if P_mat.shape[0] > 0 and P_mat.shape[1] > 0:
                            cpu_trsm(1.0, S.data.T, P_mat.T,
                                     side=1, lower=0, trans_a=0, diag=0,
                                     overwrite_b=1)
                        self.orthonormalized = True
                        return

            root_invcholesky(S, domain_comm)
            if domain_comm.size > 1:
                domain_comm.broadcast(S.data, 0)
            # S now contains L^*

            gpu_trmm = (_get_gpu_trmm(S.data.dtype)
                        if (psit_nX.comm.size == 1 and self.xp is cp and
                            S.data.flags.c_contiguous)
                        else None)
            trmm = (dtrmm if S.data.dtype == np.float64
                    else (ztrmm if S.data.dtype == np.complex128 else None))
            if (psit_nX.comm.size == 1 and self.xp is np and
                    trmm is not None and S.data.flags.c_contiguous):
                psit_mat = psit_nX.matrix.data
                if (psit_mat.dtype == S.data.dtype and
                        psit_mat.flags.c_contiguous):
                    if psit_mat.shape[0] > 0 and psit_mat.shape[1] > 0:
                        trmm(1.0, S.data.T, psit_mat.T, side=1, lower=0,
                             trans_a=0, diag=0, overwrite_b=1)
                else:
                    if psit2_nX is None:
                        psit2_nX = psit_nX.new()
                    S.multiply(psit_nX, out=psit2_nX)
                    psit_nX.data[:] = psit2_nX.data

                P_mat = P_ani.matrix.data
                if P_mat.dtype == S.data.dtype and P_mat.flags.c_contiguous:
                    if P_mat.shape[0] > 0 and P_mat.shape[1] > 0:
                        trmm(1.0, S.data.T, P_mat.T, side=1, lower=0,
                             trans_a=0, diag=0, overwrite_b=1)
                elif P_ani.data.size > 0:
                    S.multiply(P_ani, out=P2_ani)
                    P_ani.data[:] = P2_ani.data
            elif gpu_trmm is not None:
                psit_mat = psit_nX.matrix.data
                if (psit_mat.dtype == S.data.dtype and
                        psit_mat.flags.c_contiguous):
                    if psit_mat.shape[0] > 0 and psit_mat.shape[1] > 0:
                        if psit2_nX is not None and psit2_nX is not psit_nX:
                            psit2_mat = psit2_nX.matrix.data
                            if (psit2_mat.dtype == psit_mat.dtype and
                                    psit2_mat.shape == psit_mat.shape and
                                    psit2_mat.flags.c_contiguous):
                                _gpu_trmm_left(gpu_trmm,
                                               S.data, psit_mat, psit2_mat)
                                psit_nX.data[:] = psit2_nX.data
                            else:
                                S.multiply(psit_nX, out=psit2_nX)
                                psit_nX.data[:] = psit2_nX.data
                        elif not is_hip:
                            _gpu_trmm_left(gpu_trmm,
                                           S.data, psit_mat, psit_mat)
                        else:
                            psit2_nX = psit_nX.new()
                            _gpu_trmm_left(gpu_trmm,
                                           S.data, psit_mat,
                                           psit2_nX.matrix.data)
                            psit_nX.data[:] = psit2_nX.data
                else:
                    if psit2_nX is None:
                        psit2_nX = psit_nX.new()
                    S.multiply(psit_nX, out=psit2_nX)
                    psit_nX.data[:] = psit2_nX.data

                P_mat = P_ani.matrix.data
                if P_mat.dtype == S.data.dtype and P_mat.flags.c_contiguous:
                    if P_mat.shape[0] > 0 and P_mat.shape[1] > 0:
                        P2_mat = P2_ani.matrix.data
                        if (P2_mat.dtype == P_mat.dtype and
                                P2_mat.shape == P_mat.shape and
                                P2_mat.flags.c_contiguous):
                            _gpu_trmm_left(gpu_trmm,
                                           S.data, P_mat, P2_mat)
                            P_ani.data[:] = P2_ani.data
                        else:
                            S.multiply(P_ani, out=P2_ani)
                            P_ani.data[:] = P2_ani.data
                elif P_ani.data.size > 0:
                    S.multiply(P_ani, out=P2_ani)
                    P_ani.data[:] = P2_ani.data
            else:
                if psit2_nX is None:
                    psit2_nX = psit_nX.new()
                S.multiply(psit_nX, out=psit2_nX)
                S.multiply(P_ani, out=P2_ani)
                psit_nX.data[:] = psit2_nX.data
                P_ani.data[:] = P2_ani.data
        self.orthonormalized = True

    @trace
    def build_hamiltonian(self,
                          Ht,
                          dH,
                          psit2_nX,
                          calculate_energy=True):
        """
        psit2_nX will be used as a buffer
        for the wave functions.

        Ht(in, out):::

           ~   ^   ~
           H = T + v

        dH:::

           ~  ~    a  ~  ~
          <𝜓 |p> ΔH  <p |𝜓>
            m  i   ij  j  n
        """
        self.orthonormalize(psit2_nX)
        psit_nX = self.psit_nX
        P_ani = self.P_ani
        domain_comm = psit_nX.desc.comm

        Ht = partial(Ht, out=psit2_nX, spin=self.spin,
                     calculate_energy=calculate_energy)
        H_nn = psit_nX.matrix_elements(psit_nX,
                                       function=Ht,
                                       domain_sum=False,
                                       cc=True)
        with self._acquire_P_work_ani(P_ani) as P2_ani:
            dH(P_ani, out_ani=P2_ani, spin=self.spin)
            P_ani.matrix.multiply(P2_ani, opb='C', symmetric=True,
                                  out=H_nn, beta=1.0)
        domain_comm.sum(H_nn.data, 0)

        # XXX correct return?
        # gives correct result only on master
        return H_nn

    @trace
    def subspace_eigenvalues(self, H_nn,
                             scalapack_params=(None, 1, 1, 0),
                             broadcast: bool = True):

        psit_nX = self.psit_nX
        domain_comm = psit_nX.desc.comm
        slcomm, r, c, b = scalapack_params
        blocksize = (
            (self.nbands + self.band_comm.size - 1) // self.band_comm.size,
            self.nbands)
        H0_nn = H_nn.new(
            dist=(self.domain_band_comm,
                  self.band_comm.size,
                  self.domain_comm.size,
                  *blocksize),
            data=H_nn.data if self.domain_comm.rank == 0 else None)
        eig_n = H0_nn.eigh(scalapack=(slcomm, r, c, b))
        self.eig_n = as_np(eig_n, dtype=np.float64)
        H0_nn.complex_conjugate()
        # H.data[n, :] now contains the nth eigenvector and eps_n[n]
        # the nth eigenvalue
        if broadcast and domain_comm.size > 1:
            domain_comm.broadcast(H_nn.data, 0)

    @trace
    def canonical_transformation(self, H_nm, psit2_nX, data_buffer):
        # transform to canonical representation
        # needed for force calculations
        psit_nX = self.psit_nX
        P_ani = self.P_ani
        with self._acquire_P_work_ani(P_ani) as P2_ani:
            if data_buffer is None:
                H_nm.multiply(psit_nX, out=psit2_nX)
                self.psit_nX.data[:] = psit2_nX.data
                H_nm.multiply(P_ani, out=P2_ani)
                self.P_ani.data[:] = P2_ani.data
            else:
                H_nm.multiply(psit_nX, out=psit_nX, data_buffer=data_buffer)
                H_nm.multiply(psit2_nX, out=psit2_nX, data_buffer=data_buffer)
                H_nm.multiply(P_ani, out=P2_ani)
                P_ani.data[:] = P2_ani.data

    @trace
    def subspace_diagonalize(self,
                             Ht,
                             dH,
                             psit2_nX,
                             data_buffer=None,
                             scalapack_parameters=(None, 1, 1, 0),
                             nocc=None,
                             eigenvalues_only=False,
                             calculate_energy=True,
                             linear_ht: bool = False):
        """
        If data_buffer is None, psit2_nX will be used as a buffer
        for the wave functions.

        Ht(in, out):::

           ~   ^   ~
           H = T + v

        dH:::

           ~  ~    a  ~  ~
          <𝜓 |p> ΔH  <p |𝜓>
            m  i   ij  j  n
        """
        if (not self.orthonormalized and linear_ht and
                nocc is None and not eigenvalues_only):
            if self._subspace_diagonalize_fused(
                    Ht, dH, psit2_nX, data_buffer,
                    scalapack_parameters, calculate_energy):
                return

        H_nn = self.build_hamiltonian(Ht, dH, psit2_nX,
                                      calculate_energy=calculate_energy)
        if nocc is not None:
            # decouple occupied from unoccupied orbitals
            H_nn.data[:nocc, nocc:] = 0
            H_nn.data[nocc:, :nocc] = 0
        self.subspace_eigenvalues(H_nn,
                                  scalapack_params=scalapack_parameters)
        if eigenvalues_only:
            return
        self.canonical_transformation(H_nn, psit2_nX, data_buffer)

    def _subspace_diagonalize_fused(self,
                                    Ht,
                                    dH,
                                    psit2_nX,
                                    data_buffer,
                                    scalapack_parameters,
                                    calculate_energy) -> bool:
        """Subspace diagonalize without intermediate wavefunction rotation.

        Returns True on success, or False if S is not positive definite
        or non-finite so the caller can fall back cleanly.
        """
        psit_nX = self.psit_nX
        P_ani = self.P_ani
        domain_comm = psit_nX.desc.comm
        band_comm = psit_nX.comm

        dS_aii = self.setups.get_overlap_corrections(
            P_ani.layout.atomdist,
            self.xp,
            dtype=as_real_dtype(P_ani.data.dtype))

        with self._acquire_P_work_ani(P_ani) as P2_ani:
            S = psit_nX.matrix_elements(psit_nX, domain_sum=False, cc=True)
            P_ani.block_diag_multiply(dS_aii, out_ani=P2_ani)
            P_ani.matrix.multiply(
                P2_ani, opb='C', symmetric=True, out=S, beta=1.0)

            Ht_op = partial(Ht, out=psit2_nX, spin=self.spin,
                            calculate_energy=calculate_energy)
            H_nn = psit_nX.matrix_elements(psit_nX,
                                           function=Ht_op,
                                           domain_sum=False,
                                           cc=True)
            dH(P_ani, out_ani=P2_ani, spin=self.spin)
            P_ani.matrix.multiply(P2_ani, opb='C', symmetric=True,
                                  out=H_nn, beta=1.0)

        if domain_comm.size > 1:
            pack_bytes = int(S.data.nbytes) + int(H_nn.data.nbytes)
            if (S.data.shape == H_nn.data.shape and
                    S.data.dtype == H_nn.data.dtype and
                    pack_bytes <= 64 * 1024 * 1024):
                if S.data.size > 0:
                    packed = self.xp.empty((2,) + S.data.shape,
                                           dtype=S.data.dtype)
                    packed[0] = S.data
                    packed[1] = H_nn.data
                    domain_comm.sum(packed, 0)
                    if domain_comm.rank == 0:
                        S.data[:] = packed[0]
                        H_nn.data[:] = packed[1]
            else:
                domain_comm.sum(S.data, 0)
                domain_comm.sum(H_nn.data, 0)

        cp_linalg_err = getattr(getattr(cp, 'linalg', None),
                                'LinAlgError', np.linalg.LinAlgError)
        ok_arr = np.ones(1, dtype=int)
        try:
            root_invcholesky(S, domain_comm)
        except (np.linalg.LinAlgError, cp_linalg_err,
                RuntimeError, ValueError):
            ok_arr[0] = 0
        if ok_arr[0] == 1 and domain_comm.rank == 0:
            if (S.data.size > 0 and
                    not bool(as_np(self.xp.isfinite(S.data).all()))):
                ok_arr[0] = 0
            if band_comm.size > 1:
                ok_arr[0] = int(band_comm.min_scalar(int(ok_arr[0])))
        if domain_comm.size > 1:
            domain_comm.broadcast(ok_arr, 0)

        if ok_arr[0] == 0:
            return False

        trmm = (dtrmm if S.data.dtype == np.float64
                else (ztrmm if S.data.dtype == np.complex128 else None))
        use_cpu_trmm = (
            band_comm.size == 1 and self.xp is np and
            trmm is not None and
            S.data.flags.c_contiguous and H_nn.data.flags.c_contiguous)

        if domain_comm.rank == 0:
            H_nn.tril2full()
            if use_cpu_trmm:
                if H_nn.data.shape[0] > 0:
                    ta = 1 if S.data.dtype == np.float64 else 2
                    trmm(1.0, S.data.T, H_nn.data.T, side=1, lower=0,
                         trans_a=0, overwrite_b=1)
                    trmm(1.0, S.data.T, H_nn.data.T, side=0, lower=0,
                         trans_a=ta, overwrite_b=1)
            else:
                tmp_nn = S.multiply(H_nn)
                tmp_nn.multiply(S, opb='C', out=H_nn)

        self.subspace_eigenvalues(H_nn,
                                  scalapack_params=scalapack_parameters,
                                  broadcast=False)

        if domain_comm.rank == 0:
            if use_cpu_trmm:
                if H_nn.data.shape[0] > 0:
                    trmm(1.0, S.data.T, H_nn.data.T, side=0, lower=0,
                         trans_a=0, overwrite_b=1)
            else:
                T_nn = H_nn.multiply(S)
                H_nn.data[:] = T_nn.data

        if domain_comm.size > 1:
            domain_comm.broadcast(H_nn.data, 0)

        self.canonical_transformation(H_nn, psit2_nX, data_buffer)
        self.orthonormalized = True
        return True

    def force_contribution(self,
                           potential: Potential) -> np.ndarray:
        xp = self.xp
        dH_asii = potential.dH_asii
        myeig_n = xp.asarray(self.myeig_n)
        myocc_n = xp.asarray(
            self.weight * self.spin_degeneracy * self.myocc_n)

        F_av = xp.zeros((len(dH_asii), 3))

        if self.ncomponents == 4:
            self._non_collinear_force_contribution(dH_asii, myocc_n, F_av)
        else:
            F_anvi = self.pt_aiX.derivative(self.psit_nX)
            for a, F_nvi in F_anvi.items():
                F_nvi = F_nvi.conj()
                F_nvi *= myocc_n[:, np.newaxis, np.newaxis]
                dH_ii = dH_asii[a][self.spin]
                P_ni = self.P_ani[a]
                F_av[a] += 2 * xp.einsum(
                    'nvi, nj, ji -> v', F_nvi, P_ni, dH_ii,
                    optimize=True).real
                F_nvi *= myeig_n[:, np.newaxis, np.newaxis]
                dO_ii = xp.asarray(self.setups[a].dO_ii)
                F_av[a] -= 2 * xp.einsum(
                    'nvi, nj, ji -> v', F_nvi, P_ni, dO_ii,
                    optimize=True).real

        self.domain_band_comm.sum(F_av)
        return F_av

    def _non_collinear_force_contribution(self,
                                          dH_asii,
                                          myocc_n,
                                          F_av):
        xp = self.xp
        myeig_n = xp.asarray(self.myeig_n)
        F_ansvi = self.pt_aiX.derivative(self.psit_nX)
        for a, F_nsvi in F_ansvi.items():
            F_nsvi = F_nsvi.conj()
            F_nsvi *= myocc_n[:, np.newaxis, np.newaxis, np.newaxis]
            dH_sii = xp.asarray(dH_asii[a])
            dH_ii = dH_sii[0]
            dH_vii = dH_sii[1:]
            dH_ssii = xp.empty((2, 2) + dH_ii.shape,
                               dtype=as_complex_dtype(dH_ii.dtype))
            dH_ssii[0, 0] = dH_ii + dH_vii[2]
            dH_ssii[0, 1] = dH_vii[0] - 1j * dH_vii[1]
            dH_ssii[1, 0] = dH_vii[0] + 1j * dH_vii[1]
            dH_ssii[1, 1] = dH_ii - dH_vii[2]
            P_nsi = self.P_ani[a]
            F_v = xp.einsum(
                'nsvi, stij, ntj -> v', F_nsvi, dH_ssii, P_nsi, optimize=True)
            F_nsvi *= myeig_n[:, np.newaxis, np.newaxis, np.newaxis]
            dO_ii = xp.asarray(self.setups[a].dO_ii)
            F_v -= xp.einsum(
                'nsvi, ij, nsj -> v', F_nsvi, dO_ii, P_nsi, optimize=True)
            F_av[a] += 2 * F_v.real

    def collect_bands(self,
                      n1: int = 0,
                      n2: int = 0) -> PWFDWaveFunctions | None:
        """Collect range of bands to master of band-comm."""
        # Also collect projections instead of recomputing XXX
        n2 = n2 if n2 > 0 else self.nbands + n2
        spinors = (2,) if self.ncomponents == 4 else ()
        band_comm = self.psit_nX.comm
        grid = self.psit_nX.desc
        domain_comm = grid.comm
        nbands = self.nbands
        mynbands = (nbands + band_comm.size - 1) // band_comm.size
        rank1, b1 = divmod(n1, mynbands)
        rank2, b2 = divmod(n2, mynbands)
        if band_comm.rank == 0:
            psit_nX = grid.empty((n2 - n1, *spinors), xp=self.psit_nX.xp)
            rank = rank1
            ba = b1
            na = n1
            while (rank, ba) < (rank2, b2):
                bb = min((rank + 1) * mynbands, nbands) - rank * mynbands
                if rank == rank2 and bb > b2:
                    bb = b2
                nb = na + bb - ba
                if bb > ba:
                    if rank == 0:
                        psit_bX = self.psit_nX[ba:bb]
                        psit_nX.data[:bb - ba] = psit_bX.data
                    else:
                        band_comm.receive(psit_nX.data[na - n1:nb - n1],
                                          rank)
                rank += 1
                ba = 0
                na = nb

            wfs = PWFDWaveFunctions.from_wfs(self, psit_nX,
                                             domain_band_comm=domain_comm)
            if self.has_eigs:
                wfs.eig_n = self.eig_n[n1:n2]
                if self._occ_n is not None:
                    wfs._occ_n = self._occ_n[n1:n2]
            return wfs
        else:
            rank = band_comm.rank
            ranka, ba = max((rank1, b1), (rank, 0))
            rankb, bb = min((rank2, b2), (rank, self.psit_nX.mydims[0]))
            if (ranka, ba) < (rankb, bb):
                assert ranka == rankb == rank
                band_comm.send(self.psit_nX.data[ba:bb], dest=0)

        return None

    def collect_bands_and_domain(self,
                                 n1: int = 0,
                                 n2: int = 0) -> PWFDWaveFunctions | None:
        """Collect range of bands to master of band and domain comms."""
        wfs = self.collect_bands(n1, n2)
        domain_comm = self.psit_nX.desc.comm
        if wfs is None or domain_comm.size == 1:
            return wfs
        psit_nX = wfs.psit_nX.gather()
        atomdist = self.atomdist.gather()
        if domain_comm.rank == 0:
            wfs1 = PWFDWaveFunctions.from_wfs(
                wfs,
                psit_nX,
                atomdist=atomdist,
                domain_band_comm=serial_comm)
            wfs1._eig_n = wfs._eig_n
            wfs1._occ_n = wfs._occ_n
            return wfs1
        return None

    def copy(self) -> PWFDWaveFunctions:
        wfs = PWFDWaveFunctions(self.psit_nX.copy(),
                                spin=self.spin,
                                q=self.q,
                                k=self.k,
                                setups=self.setups,
                                relpos_ac=self.relpos_ac,
                                atomdist=self.atomdist,
                                weight=self.weight,
                                ncomponents=self.ncomponents,
                                domain_band_comm=self.domain_band_comm,
                                qspiral_v=self.qspiral_v)
        wfs.eig_n = self.eig_n
        wfs._occ_n = self._occ_n
        return wfs

    def send(self, rank, comm):
        stuff = (self.kpt_c,
                 self.psit_nX.data,
                 self.spin,
                 self.q,
                 self.k,
                 self.eig_n,
                 self._occ_n,
                 self.weight)
        send(stuff, rank, comm)

    def receive(self, rank, comm):
        kpt_c, data, spin, q, k, eig_n, occ_n, weight = receive(rank, comm)
        psit_nX = self.psit_nX.desc.new(kpt=kpt_c, comm=None).from_data(data)
        wfs = PWFDWaveFunctions(psit_nX,
                                spin=spin,
                                q=q,
                                k=k,
                                setups=self.setups,
                                relpos_ac=self.relpos_ac,
                                atomdist=self.atomdist.gather(),
                                weight=weight,
                                ncomponents=self.ncomponents,
                                domain_band_comm=serial_comm,
                                qspiral_v=self.qspiral_v)
        wfs.eig_n = eig_n
        wfs._occ_n = occ_n
        return wfs

    def dipole_matrix_elements(self) -> Array3D:
        """Calculate dipole matrix-elements.

        :::

           _    / ~ ~ _ _   ---  a  a  _a
           μ  = | 𝜓 𝜓 rdr + >   P  P  Δμ
            mn  /  m n      ---  im jn  ij
                            aij

        Returns
        -------
        Array3D:
            matrix elements in atomic units.
        """
        cell_cv = self.psit_nX.desc.cell_cv

        dipole_nnv = np.zeros((self.nbands, self.nbands, 3))

        position_av = self.relpos_ac @ cell_cv

        R_aiiv = []
        for setup, position_v in zips(self.setups, position_av):
            Delta_iiL = setup.Delta_iiL
            R_iiv = Delta_iiL[:, :, [3, 1, 2]] * (4 * pi / 3)**0.5
            R_iiv += position_v * setup.Delta_iiL[:, :, :1] * (4 * pi)**0.5
            R_aiiv.append(R_iiv)

        for a, P_ni in self.P_ani.items():
            dipole_nnv += np.einsum('mi, ijv, nj -> mnv',
                                    P_ni, R_aiiv[a], P_ni)

        self.psit_nX.desc.comm.sum(dipole_nnv)

        if isinstance(self.psit_nX, UGArray):
            psit_nR = self.psit_nX
        else:
            assert isinstance(self.psit_nX, PWArray)
            # Find size of fft grid large enough to store square of wfs.
            pw = self.psit_nX.desc
            s1, s2, s3 = np.ptp(pw.indices_cG, axis=1)  # type: ignore
            assert pw.dtype == float
            # Last dimension is special because dtype=float:
            size_c = [2 * s1 + 2,
                      2 * s2 + 2,
                      4 * s3 + 2]
            size_c = [get_efficient_fft_size(N, 2) for N in size_c]
            grid = UGDesc(cell=pw.cell_cv, size=size_c)
            psit_nR = self.psit_nX.ifft(grid=grid)

        for na, psita_R in enumerate(psit_nR):
            for nb, psitb_R in enumerate(psit_nR[:na + 1]):
                d_v = (psita_R * psitb_R).moment()
                dipole_nnv[na, nb] += d_v
                if na != nb:
                    dipole_nnv[nb, na] += d_v

        return dipole_nnv

    def gather_wave_function_coefficients(
            self,
            n1: int = 0,
            n2: int | None = None) -> np.ndarray | None:
        if n2 is None:
            n2 = self.nbands
        band_comm = self.psit_nX.comm
        domain_comm = self.psit_nX.desc.comm
        if n1 == 0 and n2 == self.nbands:
            if band_comm.size == 1 and domain_comm.size == 1:
                return as_np(self.psit_nX.data)
            psit_nX = self.psit_nX.gather()  # gather X
            if psit_nX is not None:
                data_nX = psit_nX.matrix.gather()  # gather n
                if data_nX is not None:
                    # XXX PW-gamma-point mode: float or complex matrix.dtype?
                    return as_np(data_nX.data).view(
                        psit_nX.data.dtype).reshape(
                            (-1,) + psit_nX.data.shape[1:])
            return None

        mynbands = (self.nbands + band_comm.size - 1) // band_comm.size
        b1 = min(band_comm.rank * mynbands, self.nbands)
        b2 = min((band_comm.rank + 1) * mynbands, self.nbands)
        loc_1 = max(0, min(b2 - b1, n1 - b1))
        loc_2 = max(loc_1, min(b2 - b1, n2 - b1))
        loc_cnt = loc_2 - loc_1

        if domain_comm.size == 1:
            local_nX = np.ascontiguousarray(
                as_np(self.psit_nX.data[loc_1:loc_2]))
        elif loc_cnt > 0:
            gathered_sub = self.psit_nX[loc_1:loc_2].gather()
            local_nX = (np.ascontiguousarray(as_np(gathered_sub.data))
                        if gathered_sub is not None else None)
        else:
            gshape = self.array_shape(global_shape=True)
            local_nX = (
                np.empty((0,) + gshape, dtype=self.psit_nX.data.dtype)
                if domain_comm.rank == 0 else None)

        if domain_comm.rank != 0:
            return None

        if band_comm.size == 1:
            return local_nX

        assert local_nX is not None
        if band_comm.rank == 0:
            out_nX = np.empty((n2 - n1,) + local_nX.shape[1:],
                              dtype=local_nX.dtype)
            for r in range(band_comm.size):
                rb1 = min(r * mynbands, self.nbands)
                rb2 = min((r + 1) * mynbands, self.nbands)
                ov1 = max(n1, rb1)
                ov2 = min(n2, rb2)
                if ov2 > ov1:
                    if r == 0:
                        out_nX[ov1 - n1:ov2 - n1] = local_nX
                    else:
                        band_comm.receive(out_nX[ov1 - n1:ov2 - n1], r)
            return out_nX

        if loc_cnt > 0:
            band_comm.send(local_nX, 0)
        return None

    def to_uniform_grid_wave_functions(self,
                                       grid,
                                       basis,
                                       *,
                                       xp=None):
        if isinstance(self.psit_nX, UGArray):
            return self

        if xp is None:
            xp = self.xp
        grid = grid.new(kpt=self.kpt_c, dtype=self.dtype)
        psit_nR = grid.zeros(self.nbands, self.band_comm, xp=xp)
        self.psit_nX.ifft(out=psit_nR)
        return PWFDWaveFunctions.from_wfs(self, psit_nR)

    def morph(self, desc, relpos_ac, atomdist):
        desc = desc.new(kpt=self.psit_nX.desc.kpt_c)
        psit_nX = self.psit_nX.morph(desc)

        # Save memory:
        self.psit_nX.data = None
        self._P_ani = None
        self._pt_aiX = None

        return PWFDWaveFunctions.from_wfs(self, psit_nX,
                                          relpos_ac=relpos_ac,
                                          atomdist=atomdist)
