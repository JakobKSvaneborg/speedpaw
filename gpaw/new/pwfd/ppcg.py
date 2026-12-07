from __future__ import annotations

from functools import partial

import numpy as np
import scipy.linalg as sla
from ase.units import Ha

from gpaw import debug
# from gpaw.typing import Array2D
from gpaw.core import PWDesc  # , PWArray
from gpaw.core.matrix import Matrix, solve_generalized_eigh_packed_cpu
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake, gpu_gemm, is_hip
from gpaw.gpu.diagonalization import _NVIDIA_GPU_EIGH_MIN_M
from gpaw.gpu.diagonalization.diagonalizer import (cusolver_has_native_sygvd,
                                                   cusolver_sygvd_async)
from gpaw.new import prod, tracectx  # , trace
from gpaw.new.pwfd.davidson import sliced_preconditioner
# from gpaw.mpi import broadcast_exception
from gpaw.new.pwfd.eigensolver import PWFDEigensolver, calculate_residuals
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.utilities import as_real_dtype, blas


def _resolve_block_slice(active_indicies, s0: int, s1: int):
    block = s1 - s0
    if active_indicies is None:
        return block, slice(s0, s1)
    if block == 0:
        return 0, slice(0, 0)
    sub = active_indicies[s0:s1]
    start = int(sub[0])
    stop = int(sub[-1]) + 1
    if stop - start == block:
        return block, slice(start, stop)
    return block, sub

# from gpaw.utilities import as_real_dtype


_DEFAULT_MAX_BUFFER_MEM = 200 * 1024 ** 2
_GPU_COND_COPY_KERNEL = None


def _get_gpu_cond_copy_kernel():
    global _GPU_COND_COPY_KERNEL
    if _GPU_COND_COPY_KERNEL is None:
        _GPU_COND_COPY_KERNEL = cp.ElementwiseKernel(
            'raw bool ok, T src, T cur',
            'T dst',
            'dst = ok[0] ? src : cur;',
            'gpaw_ppcg_cond_copy')
    return _GPU_COND_COPY_KERNEL


def _gpu_free_vram_bytes(xp) -> int:
    """Return available GPU VRAM in bytes (4 GiB fallback if unavailable)."""
    try:
        free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
        return max(256 * 1024**2, int(free_bytes))
    except Exception:
        return 4 * 1024**3


def _align_pw_blocksize(target: int, S: int, max_allowed: int) -> int:
    """Align PW blocksize to a multiple or divisor of domain size S."""
    if S <= 1:
        return min(target, max_allowed) if max_allowed > 0 else target
    if S <= 128:
        aligned = ((max(1, target) + S - 1) // S) * S
        if aligned <= max_allowed:
            return aligned
        mult = (max_allowed // S) * S
        if mult >= S:
            return mult
        for d in range(min(S, max_allowed), 0, -1):
            if S % d == 0:
                return d
        return max(1, max_allowed)
    # For S > 128, find a clean divisor of S within cap to avoid O(S^3)
    # block eigensolves while preserving load balance without a cliff at 129.
    cap = min(max_allowed, max(128, target)) if max_allowed > 0 else max(
        128, target)
    best_ge = None
    best_le = 1
    limit = min(cap, int(S**0.5))
    for i in range(1, limit + 1):
        if S % i == 0:
            for d in (i, S // i):
                if d <= cap:
                    if d >= target and (best_ge is None or d < best_ge):
                        best_ge = d
                    if d > best_le:
                        best_le = d
    if best_ge is not None:
        return best_ge
    if best_le >= min(max(1, target), 16):
        return best_le
    return min(target, max_allowed) if max_allowed > 0 else target


class PPCG(PWFDEigensolver):
    def __init__(self,
                 nbands: int,
                 wf_grid,
                 band_comm,
                 hamiltonian,
                 convergence,
                 domain_band_comm,
                 niter=2,
                 min_niter=1,
                 blocksize=None,
                 rr_modulo=5,
                 include_cg=True,
                 promote_inner_dtype=False,
                 tolerances: tuple[float, float, float] | None = None,
                 scalapack_parameters=None,
                 max_buffer_mem: int = 200 * 1024 ** 2):
        """
        Initialize Projected Preconditioned Conjugate Gradient eigensolver,
        a.k.a. PPCG or Not-Davidson solver.

        See https://doi.org/10.1016/j.jcp.2015.02.030 for details.

        Parameters
        ----------
        nbands : int
            Number of bands.
        wf_grid : WaveFunctionsGrid
            Grid of wave functions.
        band_comm : MPI communicator
            Communicator for band parallelization.
        hamiltonian : Hamiltonian
            Hamiltonian.
        converge_bands : str, optional
            Which bands to converge ('occupied' or 'unoccupied'). Default is
            'occupied'.
        niter : int | typle[int, int], optional
            Maximum number of iterations. Default is 2.
        min_niter : int | None, optional
            If specified as an int, the value is the minimum number of
            iterations. Where the eigensolver will stop if the residual
            is below a tolerance, and performed at least the minimum number
            of iterations, otherwise the niter mnumber of iterations is used.
            If specified as None, the minimum number of iterations is set
            to niter.
            Default is None.
        blocksize : int, optional
            Block size for the diagonal slicing. Lower values
            are more efficient on CPUs with many cores but not on GPUs. The
            value will be modified to a multiple of the number of domain
            ranks.
            Default is 128 on cpu and 1024 on gpu.
        rr_modulo : int, optional
            How often to perform subspace diagonalization. Default is 5.
        include_cg : bool, optional
            Include CG in the solver. Default is True. Can be helpful to turn
            off for single precision calculations or if memory is an issue.
        promote_inner_dtype : bool, optional
            Promote inner dtype to double precision. Default is False.
            Only relevant for single precision calculations.
        tolerances : tuple[float, float, float], optional
            Advanced setting, tolerances for the solver. Use at your own risk.
            Fist two tolerances controls freezing of converged bands, the last
            tolerance controls the early breakout criterion.
        scalapack_parameters : dict, optional
            Parameters for scalapack solver.
        max_buffer_mem : int, optional
            Maximum memory in bytes for buffer. Default is 200 * 1024 ** 2.
        """

        super().__init__(
            hamiltonian=hamiltonian,
            convergence=convergence,
            scalapack_parameters=scalapack_parameters,
            nbands=nbands,
            max_buffer_mem=max_buffer_mem,
            domain_band_comm=domain_band_comm)

        self.nbands = nbands
        self.wf_grid = wf_grid
        self.band_comm = band_comm
        self.niter = niter
        self.min_niter = min_niter if min_niter is not None else niter
        self.max_blocksize = blocksize
        self._raw_max_buffer_mem = max_buffer_mem
        self.rr_modulo = rr_modulo
        self.tolerances = tolerances
        self.MW_nn: Matrix
        self.MP_nn: Matrix
        self.include_cg = include_cg
        self.promote_inner_dtype = promote_inner_dtype

        # We disable dynamic breakout for hybrids, to avoid deadlocks
        self.allow_dynamic_breakout = hamiltonian.band_local

    def __str__(self):
        return super().__str__() + f'niter={self.niter}\n'

    def _initialize(self, ibzwfs):
        xp = ibzwfs.xp
        wfs = ibzwfs._wfs_u[0]
        assert isinstance(wfs, PWFDWaveFunctions)
        b = wfs.psit_nX.mydims[0]
        dtype_size = wfs.psit_nX.data.dtype.itemsize
        band_bytes_one = max(1, prod(ibzwfs.get_max_shape())) * dtype_size

        free_vram = (
            int(ibzwfs.comm.min_scalar(float(_gpu_free_vram_bytes(xp))))
            if xp is not np else 0)

        if self.max_blocksize is None:
            S = (self.wf_grid.comm.size
                 if isinstance(self.wf_grid, PWDesc) else 1)
            if xp is np:
                raw_mem = (self.max_buffer_mem
                           if self.max_buffer_mem is not None
                           else self._raw_max_buffer_mem)
                cpu_budget = max(512 * 1024**2, raw_mem or 512 * 1024**2)
                max_allowed = max(32, cpu_budget // max(1, 5 * band_bytes_one))
                self.max_blocksize = _align_pw_blocksize(32, S, max_allowed)
            else:
                vram_budget = min(
                    4 * 1024**3, max(256 * 1024**2, free_vram // 4))
                cap = max(
                    1, min(512, vram_budget // max(1, 5 * band_bytes_one)))
                if S > 1:
                    if cap >= S:
                        cap = (cap // S) * S
                    elif 5 * S * band_bytes_one <= vram_budget:
                        cap = S
                    else:
                        cap = _align_pw_blocksize(cap, S, cap)
                self.max_blocksize = cap
        elif isinstance(self.wf_grid, PWDesc):
            S = self.wf_grid.comm.size
            if 1 < S <= 128:
                self.max_blocksize = int(
                    np.ceil(self.max_blocksize / S)) * S
            elif S > 128:
                self.max_blocksize = _align_pw_blocksize(
                    self.max_blocksize, S, max(self.max_blocksize, 128))

        super()._initialize(ibzwfs)
        band_bytes = float(b) * band_bytes_one
        band_bytes = int(ibzwfs.comm.max_scalar(float(band_bytes)))
        raw_mem = (self.max_buffer_mem if self.max_buffer_mem is not None
                   else self._raw_max_buffer_mem)
        if xp is np:
            if raw_mem is None:
                hp_ok = 3 * band_bytes <= 512 * 1024**2
            else:
                hp_ok = band_bytes <= raw_mem
        else:
            if raw_mem is None or raw_mem == _DEFAULT_MAX_BUFFER_MEM:
                vram_hp_budget = min(
                    4 * 1024**3, max(512 * 1024**2, free_vram // 3))
                hp_ok = 3 * band_bytes <= vram_hp_budget
            else:
                hp_ok = band_bytes <= raw_mem
        self.maintain_hp = self.include_cg and self.niter > 1 and hp_ok
        if self.maintain_hp:
            self._allocate_work_arrays(ibzwfs, shape=(3,))
        elif self.include_cg:
            self._allocate_work_arrays(ibzwfs, shape=(2,))
        else:
            self._allocate_work_arrays(ibzwfs, shape=(1,))
        self._allocate_buffer_arrays(ibzwfs, shape=(1,))

        self._cached_layout = None
        self._cached_P_dims = None
        self._P2_ani = None
        self._P3_ani = None
        self._Ptemp_ani = None
        self._Pbuf_abi = None
        self._HPbuf_abi = None
        self._buff_bX_buf = None
        self._Hbuff_bX_buf = None
        self._rot_X_buf = None
        self._rot_P_buf = None
        self._hs_allreduce_buf = None
        self._hs_pack_dev = None
        self._cmin_dev_buf = None
        self._eig_ok_dev = None
        self._eye_fallback_cache: dict[tuple, object] = {}
        self._block_matrices: dict[tuple[int, int], tuple] = {}
        self._Pbuf_views: dict[tuple[int, int], tuple] = {}

        band_comm = ibzwfs.band_comm
        B = ibzwfs.nbands
        self.blocksize = max(min(self.max_blocksize, b),
                             1)
        self.nblocksizes = 3 * self.blocksize \
            if self.include_cg else 2 * self.blocksize
        dtype = wfs.psit_nX.desc.dtype

        if self.tolerances is None:
            self.tolerances = (0, 0, self.residual_target)

        assert len(self.tolerances) == 3
        # --------------- Convergence parameters ---------------
        # Mostly relevant for single precision, however the
        # breakout_tolerance could be used to speed up convergence
        # in double precision.
        #
        # tol_factor :
        #   Freeze bands with residual < tol_factor * max(residual_ns).
        #   improves numerical stability at the cost of
        #   convergence speed - up to a certain point.
        #   Probably best to not use this one.
        self.tol_factor = self.tolerances[0]
        # tolerance :
        #   Freeze bands with residual < tolerance
        #   improves numerical stability at the cost of
        #   minimum achievable residual.
        self.tolerance = self.tolerances[1]
        # breakout_tolerance :
        #   Stop iteration if sum(residual_ns) < breakout_tolerance
        #   breakout_tolerance saves time at the cost of minimum
        #   achievable residual. Can also be used to improve numerical
        #   stability.
        self.breakout_tolerance = self.tolerances[2] / Ha**2

        self.M_nn = Matrix(B, B, dtype=dtype,
                           dist=(band_comm, band_comm.size),
                           xp=xp)

        if dtype != np.float32 and dtype != np.complex64:
            self.promote_inner_dtype = False

        if self.promote_inner_dtype:
            inner_dtype = np.float64 if np.issubdtype(dtype, np.floating) \
                else np.complex128
            self.buffer_bb = xp.zeros((self.nblocksizes, self.nblocksizes),
                                      dtype=dtype)
        else:
            inner_dtype = dtype

        self._hs_bb = xp.zeros((2, self.nblocksizes, self.nblocksizes),
                               dtype=inner_dtype)
        self.H_bb = self._hs_bb[0]
        self.S_bb = self._hs_bb[1]

    def _get_block_matrices(self, block: int, nblocks: int, xp):
        key = (block, nblocks)
        cached = self._block_matrices.get(key)
        if cached is not None:
            return cached
        H_bb = self.H_bb.ravel()[:nblocks**2].reshape((nblocks, nblocks))
        S_bb = self.S_bb.ravel()[:nblocks**2].reshape((nblocks, nblocks))
        MH_bb = Matrix(M=nblocks, N=nblocks, data=H_bb, xp=xp)
        MS_bb = Matrix(M=nblocks, N=nblocks, data=S_bb, xp=xp)
        m = nblocks - block
        if self.promote_inner_dtype:
            buffer_bb = self.buffer_bb.ravel()[:nblocks**2].reshape(
                (nblocks, nblocks))
            MBuf_S_off = Matrix(M=m, N=block,
                                data=buffer_bb[block:nblocks, :block], xp=xp)
            MBuf_S_diag = Matrix(M=m, N=m,
                                 data=buffer_bb[block:nblocks, block:nblocks],
                                 xp=xp)
            MBuf_H_bb = Matrix(M=m, N=nblocks,
                               data=buffer_bb[block:nblocks], xp=xp)
        else:
            buffer_bb = S_bb
            MBuf_S_off = Matrix(M=m, N=block,
                                data=S_bb[block:nblocks, :block], xp=xp)
            MBuf_S_diag = Matrix(M=m, N=m,
                                 data=S_bb[block:nblocks, block:nblocks],
                                 xp=xp)
            MBuf_H_bb = Matrix(M=m, N=nblocks,
                               data=H_bb[block:nblocks], xp=xp)
        cached = (H_bb, S_bb, buffer_bb, MH_bb, MS_bb,
                  MBuf_S_off, MBuf_S_diag, MBuf_H_bb)
        self._block_matrices[key] = cached
        return cached

    def _get_eye_fallback(self, block: int, nblocks: int, dtype, xp):
        key = (block, nblocks, dtype)
        fb = self._eye_fallback_cache.get(key)
        if fb is None:
            fb = xp.zeros((block, nblocks), dtype=dtype)
            fb[:, :block] = xp.eye(block, dtype=dtype)
            self._eye_fallback_cache[key] = fb
        return fb

    def iterate1(self,
                 wfs: PWFDWaveFunctions,
                 Ht, potential,
                 dS_aii, weight_n):

        with tracectx('Initialize'):
            dH = partial(potential.deltaH, spin=wfs.spin)
            M_nn = self.M_nn

            xp = M_nn.xp

            psit_nX = wfs.psit_nX
            b = psit_nX.mydims[0]

            residual_nX = psit_nX.new(data=self.work_arrays[0, :b])
            if self.include_cg:
                P_nX = psit_nX.new(data=self.work_arrays[1, :b])
                if self.maintain_hp:
                    HP_nX = psit_nX.new(data=self.work_arrays[2, :b])

            linear_ht = self._is_linear_ht(Ht)
            wfs.subspace_diagonalize(
                Ht, dH,
                psit2_nX=residual_nX,
                data_buffer=self.data_buffers[0],
                scalapack_parameters=self.scalapack_parameters,
                linear_ht=linear_ht)

            P_ani = wfs.P_ani
            if (self._cached_layout != P_ani.layout or
                    self._cached_P_dims != P_ani.dims):
                self._P2_ani = P_ani.new()
                self._P3_ani = P_ani.new()
                self._Ptemp_ani = P_ani.new()
                self._Pbuf_abi = P_ani.layout.empty(
                    (self.nblocksizes, ) + psit_nX.dims[1:])
                self._HPbuf_abi = P_ani.layout.empty(
                    (self.nblocksizes - self.blocksize, ) + psit_nX.dims[1:])
                self._cached_layout = P_ani.layout
                self._cached_P_dims = P_ani.dims
                self._Pbuf_views.clear()
            P2_ani = self._P2_ani
            P3_ani = self._P3_ani
            Ptemp_ani = self._Ptemp_ani
            Pbuf_abi = self._Pbuf_abi
            HPbuf_abi = self._HPbuf_abi
            P_ani.block_diag_multiply(dS_aii, out_ani=Ptemp_ani)

            domain_comm = psit_nX.desc.comm
            band_comm = psit_nX.comm

            if weight_n is None:
                weight_n = np.zeros(b)
                weight_n[:(len(weight_n) * 3) // 4] = 1.0

            use_direct_pw_precon = (
                hasattr(psit_nX.desc, 'ekin_G') and
                getattr(self.preconditioner, '__module__', '') ==
                'gpaw.new.pw.hamiltonian' and
                psit_nX.data.flags.c_contiguous and
                residual_nX.data.flags.c_contiguous)
            buffer_array_nX = (
                None if use_direct_pw_precon
                else psit_nX.create_work_buffer(self.data_buffers[0]))

            tail_shape = psit_nX.dims[1:] + psit_nX.desc.myshape
            tail_size = prod(tail_shape)
            need_b = self.nblocksizes * tail_size
            need_hb = (self.nblocksizes - self.blocksize) * tail_size
            if (self._buff_bX_buf is None or
                    self._buff_bX_buf.size < need_b or
                    self._buff_bX_buf.dtype != psit_nX.data.dtype):
                self._buff_bX_buf = xp.empty(need_b, dtype=psit_nX.data.dtype)
                self._Hbuff_bX_buf = xp.empty(
                    need_hb, dtype=psit_nX.data.dtype)
            buff_bX = psit_nX.desc.from_data(
                self._buff_bX_buf[:need_b].reshape(
                    (self.nblocksizes,) + tail_shape))
            Hbuff_bX = psit_nX.desc.from_data(
                self._Hbuff_bX_buf[:need_hb].reshape(
                    (self.nblocksizes - self.blocksize,) + tail_shape))

        with tracectx('Residual'):
            calculate_residuals(wfs.psit_nX,
                                residual_nX,
                                wfs.pt_aiX,
                                wfs.P_ani,
                                wfs.myeig_n,
                                dH, dS_aii, P2_ani, P3_ani)

            error_n = as_np(residual_nX.norm2())
            if len(error_n.shape) > 1:
                error_n = error_n.sum(axis=1)
            dynamic_freeze = (self.allow_dynamic_breakout and
                              bool(self.tol_factor or self.tolerance))
            if dynamic_freeze:
                active_mask = np.logical_or(
                    np.greater(error_n, self.tolerance),
                    np.greater(error_n,
                               np.max(error_n, initial=0) * self.tol_factor))
                active_indicies = np.flatnonzero(active_mask)
                if len(active_indicies) == b:
                    active_indicies = None
                    active_bands = b
                else:
                    active_bands = len(active_indicies)
            else:
                active_indicies = None
                active_bands = b
            error = float(weight_n @ error_n)
            weight_sum = float(weight_n.sum())
            if band_comm.size > 1:
                stats = np.array([error, weight_sum, float(active_bands)],
                                 dtype=float)
                band_comm.sum(stats)
                b_error = float(stats[0]) / max(float(stats[1]), 0.5)
                total_weight = max(float(stats[1]), 0.5)
                n_active_global = int(round(stats[2]))
            else:
                total_weight = max(weight_sum, 0.5)
                b_error = error / total_weight
                n_active_global = active_bands
            if n_active_global == 0 or (
                    b_error < self.breakout_tolerance and
                    self.min_niter <= 1):
                if debug:
                    psit_nX.sanity_check()
                break_after_update = True
            else:
                break_after_update = False

        buff_mat = buff_bX.matrix.data
        Pbuf_mat = Pbuf_abi.matrix.data
        Hbuff_mat = Hbuff_bX.matrix.data
        psit_mat = psit_nX.matrix.data
        res_mat = residual_nX.matrix.data
        P_mat = P_ani.matrix.data
        P2_mat = P2_ani.matrix.data
        if self.include_cg:
            Pn_mat = P_nX.matrix.data
            P3_mat = P3_ani.matrix.data
            if self.maintain_hp:
                HP_mat = HP_nX.matrix.data
        has_P = P_mat.shape[1] > 0
        has_X = psit_mat.shape[1] > 0
        use_direct_mmm = (
            xp is np and
            (blas.no_c_blas or psit_mat.dtype in (np.float64, np.complex128)))
        is_real_inner = np.issubdtype(self.H_bb.dtype, np.floating)
        is_complex_inner = np.issubdtype(self.H_bb.dtype, np.complexfloating)
        psit_finfo_eps = float(np.finfo(psit_nX.data.dtype).eps)
        inner_finfo_eps = float(np.finfo(self.H_bb.dtype).eps)
        buff_views: dict[tuple[int, int], tuple] = {}
        Pbuf_views = self._Pbuf_views

        if xp is np:
            new_eigs_n = np.zeros_like(wfs.myeig_n)  # New eigenvalues
        else:
            new_eigs_n = np.zeros_like(wfs.myeig_n)
            myeig_xp = xp.asarray(wfs.myeig_n)
            need_eo = b + 1
            if (self._eig_ok_dev is None or
                    self._eig_ok_dev.size < need_eo):
                self._eig_ok_dev = xp.zeros(need_eo, dtype=np.float64)
            new_eigs_xp = self._eig_ok_dev[:b]
            new_eigs_xp[:] = 0.0
            all_ok_dev = (True if cupy_is_fake
                          else xp.ones((), dtype=bool))
        small_gpu_eigh_limit = 400 if is_hip else _NVIDIA_GPU_EIGH_MIN_M
        cmin_rdtype = as_real_dtype(psit_mat.dtype)

        for i in range(self.niter):
            with tracectx('Residual'):
                if use_direct_pw_precon:
                    if b > 0:
                        self.preconditioner(
                            psit_nX, residual_nX, out=residual_nX)
                else:
                    sliced_preconditioner(psit_nX, residual_nX,
                                          buffer=buffer_array_nX,
                                          precon=self.preconditioner)
                wfs.pt_aiX.integrate(residual_nX, out=P2_ani)
                residual_nX.matrix_elements(psit_nX, cc=True, out=M_nn,
                                            domain_sum=False,
                                            symmetric=False)
                P2_ani.matrix.multiply(Ptemp_ani, opb='C', symmetric=False,
                                       beta=1, out=M_nn)
                if domain_comm.size > 1:
                    domain_comm.sum(M_nn.data)

                M_nn.multiply(psit_nX, out=residual_nX, beta=1.0, alpha=-1.0)
                M_nn.multiply(P_ani, out=P2_ani, beta=1.0, alpha=-1.0)

            loop_limit = active_bands if self.allow_dynamic_breakout \
                else (psit_nX.dims[0] + band_comm.size - 1) // band_comm.size

            with tracectx('Block-diagonal Update'):
                used_gpu_eigs = False
                host_eig_updates: list[tuple[object, np.ndarray]] = []
                if xp is np:
                    if i > 0:
                        new_eigs_n[:] = 0.0
                else:
                    if i > 0:
                        new_eigs_n[:] = 0.0
                        myeig_xp = xp.asarray(wfs.myeig_n)
                        new_eigs_xp[:] = 0.0
                        if cupy_is_fake:
                            all_ok_dev = True
                        else:
                            all_ok_dev.fill(True)
                for j in range(0, loop_limit, self.max_blocksize):
                    s0 = min(j, active_bands)
                    s1 = min(j + self.max_blocksize, active_bands)
                    block, block_slice = _resolve_block_slice(
                        active_indicies, s0, s1)

                    if block == 0:
                        Ht(buff_bX[:0], out=Hbuff_bX[:0])
                        continue

                    buff_mat[:block] = psit_mat[block_slice]
                    Pbuf_mat[:block] = P_mat[block_slice]
                    buff_mat[block:2 * block] = res_mat[block_slice]
                    Pbuf_mat[block:2 * block] = P2_mat[block_slice]

                    if i > 0 and self.include_cg:
                        nblocks = 3 * block
                        buff_mat[2 * block:3 * block] = Pn_mat[block_slice]
                        Pbuf_mat[2 * block:3 * block] = P3_mat[block_slice]
                    else:
                        nblocks = 2 * block

                    m = nblocks - block
                    (H_bb, S_bb, buffer_bb, MH_bb, MS_bb,
                     MBuf_S_off, MBuf_S_diag, MBuf_H_bb) = \
                        self._get_block_matrices(block, nblocks, xp)

                    bkey = (block, nblocks)
                    bv = buff_views.get(bkey)
                    if bv is None:
                        bv = (buff_bX[:block],
                              buff_bX[:nblocks],
                              buff_bX[block:nblocks],
                              buff_bX[block:2 * block],
                              Hbuff_bX[:block],
                              Hbuff_bX[:m])
                        buff_views[bkey] = bv
                    buff_b, buff_n, buff_bn, buff_b2, Hbuff_b, Hbuff_m = bv

                    pv = Pbuf_views.get(bkey)
                    if pv is None:
                        pv = (Pbuf_abi[:, :block],
                              Pbuf_abi[:, :nblocks],
                              Pbuf_abi[:, block:nblocks],
                              HPbuf_abi[:, :m])
                        Pbuf_views[bkey] = pv
                    Pbuf_b, Pbuf_n, Pbuf_bn, HPbuf_m = pv

                    Pbuf_bn.block_diag_multiply(dS_aii, out_ani=HPbuf_m)
                    buff_bn.matrix_elements(
                        buff_b, cc=True, out=MBuf_S_off,
                        domain_sum=False, symmetric=False)
                    if self.promote_inner_dtype:
                        S_bb[block:nblocks, :block] = \
                            buffer_bb[block:nblocks, :block]
                        buffer_bb[block:nblocks, :block] = 0
                    HPbuf_m.matrix.multiply(
                        Pbuf_b, out=MBuf_S_off,
                        symmetric=False, beta=1, opb='C')
                    if self.promote_inner_dtype:
                        S_bb[block:nblocks, :block] += \
                            buffer_bb[block:nblocks, :block]

                    buff_bn.matrix_elements(
                        buff_bn, cc=True, out=MBuf_S_diag,
                        domain_sum=False, symmetric=True)
                    if self.promote_inner_dtype:
                        S_bb[block:nblocks, block:nblocks] = \
                            buffer_bb[block:nblocks, block:nblocks]
                        buffer_bb[block:nblocks, block:nblocks] = 0
                    HPbuf_m.matrix.multiply(
                        Pbuf_bn, out=MBuf_S_diag,
                        symmetric=True, beta=1, opb='C')
                    if self.promote_inner_dtype:
                        S_bb[block:nblocks, block:nblocks] += \
                            buffer_bb[block:nblocks, block:nblocks]

                    # Compute Ht and H_bb on unscaled buff_bn so S_bb and H_bb
                    # can share a single fused domain_comm allreduce per block:
                    if i > 0 and self.include_cg and self.maintain_hp:
                        Ht(buff_b2, out=Hbuff_b)
                        Hbuff_mat[block:m] = HP_mat[block_slice]
                    else:
                        Ht(buff_bn, out=Hbuff_m)
                    dH(Pbuf_bn, out_ani=HPbuf_m)
                    Hbuff_m.matrix_elements(
                        buff_n,
                        cc=True, out=MBuf_H_bb,
                        domain_sum=False, symmetric=False)
                    if self.promote_inner_dtype:
                        H_bb[block:nblocks] = buffer_bb[block:nblocks]
                        buffer_bb[block:nblocks] = 0
                    HPbuf_m.matrix.multiply(
                        Pbuf_n, out=MBuf_H_bb,
                        symmetric=False, beta=1, opb='C')
                    if self.promote_inner_dtype:
                        H_bb[block:nblocks] += buffer_bb[block:nblocks]

                    if domain_comm.size > 1:
                        mn = m * nblocks
                        need_ar = 2 * mn
                        if (self._hs_allreduce_buf is None or
                                self._hs_allreduce_buf.size < need_ar or
                                self._hs_allreduce_buf.dtype != S_bb.dtype):
                            self._hs_allreduce_buf = xp.empty(
                                2 * self.nblocksizes * self.nblocksizes,
                                dtype=S_bb.dtype)
                        ar_buf = self._hs_allreduce_buf[:need_ar]
                        ar_buf[:mn] = S_bb[block:nblocks].ravel()
                        ar_buf[mn:] = H_bb[block:nblocks].ravel()
                        domain_comm.sum(ar_buf)
                        S_bb[block:nblocks] = ar_buf[:mn].reshape(
                            (m, nblocks))
                        H_bb[block:nblocks] = ar_buf[mn:].reshape(
                            (m, nblocks))

                    # Scale the diagonal elements, to improve numerical
                    # stability. Here, we use the exponent -0.25, which
                    # makes the diagonal elements closer to 1, by a
                    # factor of sqrt(X), with X being the previous diagonal.
                    # Fold diag_scale_b into the tiny (block, m) rotation
                    # matrix cmin instead of scaling full wave-function
                    # buffers buff_mat, Pbuf_mat, and Hbuff_mat.
                    diag_s = S_bb.ravel()[
                        block * (nblocks + 1)::nblocks + 1].real
                    if xp is np or not cupy_is_fake:
                        diag_scale_b = xp.maximum(diag_s, 1e-30)**(-0.25)
                    else:
                        diag_scale_b = (
                            0.5 * (diag_s + 1e-30 + xp.abs(diag_s - 1e-30))
                        )**(-0.25)
                    S_bb[block:, :] *= diag_scale_b[:, None]
                    S_bb[block:, block:] *= diag_scale_b[None, :]
                    H_bb[block:, :] *= diag_scale_b[:, None]
                    H_bb[block:, block:] *= diag_scale_b[None, :]

                    H_bb[:block, :block] = 0
                    if xp is np:
                        H_bb.ravel()[:block * nblocks:nblocks + 1] = (
                            wfs.myeig_n[block_slice])
                    else:
                        H_bb.ravel()[:block * nblocks:nblocks + 1] = (
                            myeig_xp[block_slice])
                    S_bb[:block, :block] = 0
                    S_bb.ravel()[:block * nblocks:nblocks + 1] = 1.0

                    use_native_gpu_small = (
                        xp is not np and not debug and
                        not cupy_is_fake and not is_hip and
                        nblocks < small_gpu_eigh_limit and
                        cusolver_has_native_sygvd())
                    use_packed_cpu = (
                        xp is not np and not use_native_gpu_small and
                        (cupy_is_fake or nblocks < small_gpu_eigh_limit))
                    host_ok_known = False

                    if use_native_gpu_small:
                        eps_ov = (
                            psit_finfo_eps * nblocks**0.5
                            if nblocks > 2 * block else None)
                        with tracectx('eigh_sygvd_gpu', gpu=True):
                            res_gpu = cusolver_sygvd_async(
                                H_bb, S_bb,
                                n_vecs=block,
                                overwrite_a=False,
                                overwrite_b=False,
                                eps_overlap=eps_ov,
                                verify_residual=(nblocks > 2 * block))
                            res_2b = None
                            if res_gpu is not None and nblocks > 2 * block:
                                n2 = 2 * block
                                res_2b = cusolver_sygvd_async(
                                    H_bb[:n2, :n2], S_bb[:n2, :n2],
                                    n_vecs=block,
                                    overwrite_a=False,
                                    overwrite_b=False,
                                    eps_overlap=None,
                                    verify_residual=True)
                        if (res_gpu is None or
                                (nblocks > 2 * block and res_2b is None)):
                            use_packed_cpu = True
                        else:
                            eig_b, cmin_raw, solver_ok_dev = res_gpu
                            ok_dev = (solver_ok_dev &
                                      xp.isfinite(eig_b.sum()))
                            if nblocks > 2 * block:
                                eig_2b, cmin_2b, ok_2b_raw = res_2b
                                ok_2b = ok_2b_raw & xp.isfinite(eig_2b.sum())
                                n2 = 2 * block
                                cmin_2b_pad = xp.zeros(
                                    (block, nblocks), dtype=cmin_raw.dtype)
                                cmin_2b_pad[:, :n2] = cmin_2b
                                cmin_raw = xp.where(
                                    ok_dev, cmin_raw, cmin_2b_pad)
                                eig_b = xp.where(ok_dev, eig_b, eig_2b)
                                ok_dev = ok_dev | ok_2b
                            if self.promote_inner_dtype:
                                buffer_bb[:block, :nblocks] = cmin_raw
                                cmin = buffer_bb[:block, :nblocks]
                            else:
                                cmin = cmin_raw
                            used_gpu_eigs = True
                            eye_fb = self._get_eye_fallback(
                                block, nblocks, cmin.dtype, xp)
                            all_ok_dev &= ok_dev
                            cmin = xp.where(ok_dev, cmin, eye_fb)
                            new_eigs_xp[block_slice] = xp.where(
                                ok_dev, eig_b, myeig_xp[block_slice])

                    if use_packed_cpu:
                        eps_ov = (
                            psit_finfo_eps * nblocks**0.5
                            if nblocks > 2 * block else None)
                        hs_pack = (
                            self._hs_bb
                            if nblocks == self.nblocksizes
                            else self._hs_pack_dev)
                        if hs_pack is None and nblocks != self.nblocksizes:
                            self._hs_pack_dev = xp.empty(
                                2 * self.nblocksizes * self.nblocksizes,
                                dtype=H_bb.dtype)
                            hs_pack = self._hs_pack_dev
                        if (self._cmin_dev_buf is None or
                                self._cmin_dev_buf.size < block * nblocks or
                                self._cmin_dev_buf.dtype != psit_mat.dtype):
                            self._cmin_dev_buf = xp.empty(
                                self.blocksize * self.nblocksizes,
                                dtype=psit_mat.dtype)
                        with tracectx('eigh_packed_cpu', gpu=True):
                            eig_b_host, cmin, nblocks, ok = (
                                solve_generalized_eigh_packed_cpu(
                                    H_bb, S_bb, block,
                                    eps_overlap=eps_ov,
                                    inner_finfo_eps=inner_finfo_eps,
                                    hs_pack_dev=hs_pack,
                                    out_dtype=psit_mat.dtype,
                                    cmin_dev_buf=self._cmin_dev_buf))
                        if not ok:
                            break_after_update = True
                            prev_eigs = wfs.myeig_n[block_slice]
                            new_eigs_n[block_slice] = prev_eigs
                            host_eig_updates.append((block_slice, prev_eigs))
                            continue
                        new_eigs_n[block_slice] = eig_b_host
                        host_eig_updates.append((block_slice, eig_b_host))
                        host_ok_known = True
                    elif not use_native_gpu_small:
                        MS_bb.tril2full()
                        solver_ok_dev = None
                        if nblocks > 2 * block:
                            with tracectx('eigvalsh', gpu=xp is not np):
                                eps = psit_finfo_eps * nblocks**0.5
                                diag_s_bb = S_bb.ravel()[::nblocks + 1]
                                diag_r = diag_s_bb.real
                                row_abs_sum = xp.abs(S_bb).sum(axis=1)
                                off_sum = row_abs_sum - xp.abs(diag_s_bb)
                                margin = (
                                    (nblocks + 2) * inner_finfo_eps *
                                    xp.max(row_abs_sum))
                                gersh_min = xp.min(diag_r - off_sum) - margin
                                gmin = float(as_np(gersh_min))
                                if not np.isfinite(gmin):
                                    pos_def = False
                                elif gmin >= eps:
                                    pos_def = True
                                else:
                                    try:
                                        if xp is np:
                                            min_eig = float(sla.eigvalsh(
                                                S_bb, subset_by_index=[0, 0],
                                                check_finite=False)[0])
                                        else:
                                            min_eig = float(as_np(
                                                xp.linalg.eigvalsh(S_bb))[0])
                                        pos_def = (not np.isnan(min_eig) and
                                                   min_eig >= eps)
                                    except (np.linalg.LinAlgError,
                                            getattr(xp.linalg, 'LinAlgError',
                                                    np.linalg.LinAlgError)):
                                        pos_def = False
                            if not pos_def:
                                # Insufficient numerical precision for CG,
                                # thus we only do the steepest descent step
                                nblocks = 2 * block
                                MH_bb = Matrix(M=nblocks, N=nblocks,
                                               data=H_bb[:nblocks, :nblocks],
                                               xp=xp)
                                MS_bb = Matrix(M=nblocks, N=nblocks,
                                               data=S_bb[:nblocks, :nblocks],
                                               xp=xp)
                        if (xp is not np and not debug and
                                not cupy_is_fake and not is_hip and
                                nblocks >= _NVIDIA_GPU_EIGH_MIN_M):
                            eig_b, solver_ok_dev = (
                                MH_bb.dist._eigh_generalized_gpu_async(
                                    MH_bb, MS_bb, limit=block))
                        elif (xp is np and is_complex_inner and
                                nblocks > 2 * block):
                            eig_b = MH_bb.eigh(MS_bb, limit=block)
                        else:
                            eig_b = MH_bb.eigh(MS_bb)

                        if self.promote_inner_dtype:
                            buffer_bb[:block, :nblocks] = (
                                H_bb[:block, :nblocks] if is_real_inner
                                else H_bb[:block, :nblocks].conj())
                            cmin = buffer_bb[:block, :nblocks]
                        elif is_real_inner:
                            cmin = H_bb[:block, :nblocks]
                        else:
                            cmin = H_bb[:block, :nblocks].conj()

                        if xp is np:
                            if not np.isfinite(cmin).all():
                                break_after_update = True
                                new_eigs_n[block_slice] = (
                                    wfs.myeig_n[block_slice])
                                continue
                            new_eigs_n[block_slice] = eig_b[:block]
                        else:
                            used_gpu_eigs = True
                            eye_fb = self._get_eye_fallback(
                                block, nblocks, cmin.dtype, xp)
                            ok_dev = ((xp.max(xp.abs(cmin)) < 1e8) &
                                      xp.isfinite(eig_b[:block].sum()))
                            if solver_ok_dev is not None:
                                ok_dev = ok_dev & solver_ok_dev
                            all_ok_dev &= ok_dev
                            cmin = xp.where(ok_dev, cmin, eye_fb)
                            new_eigs_xp[block_slice] = xp.where(
                                ok_dev, eig_b[:block], myeig_xp[block_slice])

                    scale_r = diag_scale_b[:nblocks - block]
                    if scale_r.dtype != cmin_rdtype:
                        scale_r = scale_r.astype(cmin_rdtype)
                    cmin[:, block:] *= scale_r[None, :]

                    update_cg = (
                        self.include_cg and
                        not ((self.allow_dynamic_breakout and
                              break_after_update) or i >= self.niter - 1))
                    with tracectx('rotations', gpu=xp is not np):
                        is_slice = isinstance(block_slice, slice)
                        if is_slice and use_direct_mmm:
                            if update_cg:
                                cmin_l = cmin[:, :block]
                                cmin_r = cmin[:, block:]
                                if has_X:
                                    blas.mmm(1.0, cmin_r, 'N',
                                             buff_mat[block:nblocks], 'N',
                                             0.0, Pn_mat[block_slice])
                                    psit_mat[block_slice] = Pn_mat[block_slice]
                                    blas.mmm(1.0, cmin_l, 'N',
                                             buff_mat[:block], 'N',
                                             1.0, psit_mat[block_slice])
                                if has_P:
                                    blas.mmm(1.0, cmin_r, 'N',
                                             Pbuf_mat[block:nblocks], 'N',
                                             0.0, P3_mat[block_slice])
                                    P_mat[block_slice] = P3_mat[block_slice]
                                    blas.mmm(1.0, cmin_l, 'N',
                                             Pbuf_mat[:block], 'N',
                                             1.0, P_mat[block_slice])
                                if self.maintain_hp and has_X:
                                    blas.mmm(1.0, cmin_r, 'N',
                                             Hbuff_mat[:nblocks - block], 'N',
                                             0.0, HP_mat[block_slice])
                            else:
                                if has_X:
                                    blas.mmm(1.0, cmin, 'N',
                                             buff_mat[:nblocks], 'N',
                                             0.0, psit_mat[block_slice])
                                if has_P:
                                    blas.mmm(1.0, cmin, 'N',
                                             Pbuf_mat[:nblocks], 'N',
                                             0.0, P_mat[block_slice])
                        elif (is_slice and host_ok_known and
                                xp is not np and not cupy_is_fake):
                            if update_cg:
                                cmin_l = cmin[:, :block]
                                cmin_r = cmin[:, block:]
                                if has_X:
                                    gpu_gemm('N', 'N', cmin_r,
                                             buff_mat[block:nblocks],
                                             Pn_mat[block_slice], 1.0, 0.0)
                                    psit_mat[block_slice] = Pn_mat[block_slice]
                                    gpu_gemm('N', 'N', cmin_l,
                                             buff_mat[:block],
                                             psit_mat[block_slice], 1.0, 1.0)
                                if has_P:
                                    gpu_gemm('N', 'N', cmin_r,
                                             Pbuf_mat[block:nblocks],
                                             P3_mat[block_slice], 1.0, 0.0)
                                    P_mat[block_slice] = P3_mat[block_slice]
                                    gpu_gemm('N', 'N', cmin_l,
                                             Pbuf_mat[:block],
                                             P_mat[block_slice], 1.0, 1.0)
                                if self.maintain_hp and has_X:
                                    gpu_gemm('N', 'N', cmin_r,
                                             Hbuff_mat[:nblocks - block],
                                             HP_mat[block_slice], 1.0, 0.0)
                            else:
                                if has_X:
                                    gpu_gemm('N', 'N', cmin,
                                             buff_mat[:nblocks],
                                             psit_mat[block_slice], 1.0, 0.0)
                                if has_P:
                                    gpu_gemm('N', 'N', cmin,
                                             Pbuf_mat[:nblocks],
                                             P_mat[block_slice], 1.0, 0.0)
                        else:
                            guard_gpu = (xp is not np and not cupy_is_fake and
                                         not host_ok_known)
                            if guard_gpu and is_slice:
                                x_cols = psit_mat.shape[1]
                                p_cols = P_mat.shape[1]
                                need_rx = block * x_cols
                                if (self._rot_X_buf is None or
                                        self._rot_X_buf.size < need_rx or
                                        self._rot_X_buf.dtype !=
                                        psit_mat.dtype):
                                    self._rot_X_buf = xp.empty(
                                        self.blocksize * x_cols,
                                        dtype=psit_mat.dtype)
                                need_rp = block * p_cols
                                if (self._rot_P_buf is None or
                                        self._rot_P_buf.size < need_rp or
                                        self._rot_P_buf.dtype !=
                                        P_mat.dtype):
                                    self._rot_P_buf = xp.empty(
                                        self.blocksize * p_cols,
                                        dtype=P_mat.dtype)
                                rx = self._rot_X_buf[
                                    :need_rx].reshape((block, x_cols))
                                rp = self._rot_P_buf[
                                    :need_rp].reshape((block, p_cols))
                                cond_copy = _get_gpu_cond_copy_kernel()
                                if update_cg:
                                    cmin_l = cmin[:, :block]
                                    cmin_r = cmin[:, block:]
                                    if has_X:
                                        gpu_gemm('N', 'N', cmin_r,
                                                 buff_mat[block:nblocks], rx,
                                                 1.0, 0.0)
                                        cond_copy(
                                            ok_dev, rx, Pn_mat[block_slice],
                                            Pn_mat[block_slice])
                                        gpu_gemm('N', 'N', cmin_l,
                                                 buff_mat[:block], rx,
                                                 1.0, 1.0)
                                        cond_copy(
                                            ok_dev, rx, psit_mat[block_slice],
                                            psit_mat[block_slice])
                                    if has_P:
                                        gpu_gemm('N', 'N', cmin_r,
                                                 Pbuf_mat[block:nblocks], rp,
                                                 1.0, 0.0)
                                        cond_copy(
                                            ok_dev, rp, P3_mat[block_slice],
                                            P3_mat[block_slice])
                                        gpu_gemm('N', 'N', cmin_l,
                                                 Pbuf_mat[:block], rp,
                                                 1.0, 1.0)
                                        cond_copy(
                                            ok_dev, rp, P_mat[block_slice],
                                            P_mat[block_slice])
                                    if self.maintain_hp and has_X:
                                        gpu_gemm('N', 'N', cmin_r,
                                                 Hbuff_mat[:nblocks - block],
                                                 rx, 1.0, 0.0)
                                        cond_copy(
                                            ok_dev, rx, HP_mat[block_slice],
                                            HP_mat[block_slice])
                                else:
                                    if has_X:
                                        gpu_gemm('N', 'N', cmin,
                                                 buff_mat[:nblocks], rx,
                                                 1.0, 0.0)
                                        cond_copy(
                                            ok_dev, rx, psit_mat[block_slice],
                                            psit_mat[block_slice])
                                    if has_P:
                                        gpu_gemm('N', 'N', cmin,
                                                 Pbuf_mat[:nblocks], rp,
                                                 1.0, 0.0)
                                        cond_copy(
                                            ok_dev, rp, P_mat[block_slice],
                                            P_mat[block_slice])
                            elif update_cg:
                                buff_mat[:block] = (
                                    cmin[:, :block] @ buff_mat[:block])
                                Pbuf_mat[:block] = (
                                    cmin[:, :block] @ Pbuf_mat[:block])
                                buff_mat[block:2 * block] = \
                                    cmin[:, block:] @ buff_mat[block:nblocks]
                                Pbuf_mat[block:2 * block] = \
                                    cmin[:, block:] @ Pbuf_mat[block:nblocks]

                                if guard_gpu:
                                    Pn_mat[block_slice] = xp.where(
                                        ok_dev, buff_mat[block:2 * block],
                                        Pn_mat[block_slice])
                                    P3_mat[block_slice] = xp.where(
                                        ok_dev, Pbuf_mat[block:2 * block],
                                        P3_mat[block_slice])
                                else:
                                    Pn_mat[block_slice] = (
                                        buff_mat[block:2 * block])
                                    P3_mat[block_slice] = (
                                        Pbuf_mat[block:2 * block])
                                if self.maintain_hp:
                                    Hbuff_mat[:block] = \
                                        cmin[:, block:] @ Hbuff_mat[
                                            :nblocks - block]
                                    if guard_gpu:
                                        HP_mat[block_slice] = xp.where(
                                            ok_dev, Hbuff_mat[:block],
                                            HP_mat[block_slice])
                                    else:
                                        HP_mat[block_slice] = (
                                            Hbuff_mat[:block])

                                new_psit = (
                                    buff_mat[:block] +
                                    buff_mat[block:2 * block])
                                new_P = (
                                    Pbuf_mat[:block] +
                                    Pbuf_mat[block:2 * block])
                                if guard_gpu:
                                    psit_mat[block_slice] = xp.where(
                                        ok_dev, new_psit,
                                        psit_mat[block_slice])
                                    P_mat[block_slice] = xp.where(
                                        ok_dev, new_P, P_mat[block_slice])
                                elif is_slice:
                                    psit_mat[block_slice] = buff_mat[:block]
                                    psit_mat[block_slice] += \
                                        buff_mat[block:2 * block]
                                    P_mat[block_slice] = Pbuf_mat[:block]
                                    P_mat[block_slice] += \
                                        Pbuf_mat[block:2 * block]
                                else:
                                    psit_mat[block_slice] = new_psit
                                    P_mat[block_slice] = new_P
                            else:
                                new_psit = cmin @ buff_mat[:nblocks]
                                new_P = cmin @ Pbuf_mat[:nblocks]
                                if guard_gpu:
                                    psit_mat[block_slice] = xp.where(
                                        ok_dev, new_psit,
                                        psit_mat[block_slice])
                                    P_mat[block_slice] = xp.where(
                                        ok_dev, new_P, P_mat[block_slice])
                                else:
                                    psit_mat[block_slice] = new_psit
                                    P_mat[block_slice] = new_P

            if xp is not np and used_gpu_eigs:
                self._eig_ok_dev[b] = all_ok_dev
                eig_ok_host = as_np(self._eig_ok_dev[:b + 1])
                new_eigs_n = eig_ok_host[:b].copy()
                for h_slice, h_eigs in host_eig_updates:
                    new_eigs_n[h_slice] = h_eigs
                if not bool(eig_ok_host[b] > 0.5):
                    break_after_update = True

            if band_comm.size > 1:
                wfs.eig_n[:] = 0
                wfs.myeig_n[:] = new_eigs_n
                band_comm.sum(wfs._eig_n)
            else:
                wfs.myeig_n[:] = new_eigs_n
            wfs.orthonormalized = False
            if (self.allow_dynamic_breakout and i < self.niter - 1 and
                    (band_comm.size > 1 or domain_comm.size > 1)):
                local_break = 1 if break_after_update else 0
                if domain_comm.size > 1:
                    local_break = int(domain_comm.max_scalar(local_break))
                if band_comm.size > 1:
                    local_break = int(band_comm.max_scalar(local_break))
                break_after_update = bool(local_break)
            if (self.allow_dynamic_breakout and break_after_update) or \
                    i >= self.niter - 1:
                break

            with tracectx('Residual'):
                # Subspace diagonialization needed every once in a while
                if (i + 1) % self.rr_modulo == 0:
                    wfs.subspace_diagonalize(
                        Ht, dH,
                        psit2_nX=residual_nX,
                        data_buffer=self.data_buffers[0],
                        calculate_energy=False,
                        scalapack_parameters=self.scalapack_parameters,
                        linear_ht=linear_ht)
                else:
                    wfs.orthonormalize(residual_nX)
                    Ht(psit_nX, out=residual_nX)

                if self.include_cg and self.maintain_hp:
                    P_ani.block_diag_multiply(dS_aii, out_ani=Ptemp_ani)
                    with tracectx('P-update'):
                        P_nX.matrix_elements(psit_nX, cc=True, out=M_nn,
                                             domain_sum=False,
                                             symmetric=False)
                        P3_ani.matrix.multiply(Ptemp_ani, opb='C',
                                               symmetric=False,
                                               beta=1, out=M_nn)
                        if domain_comm.size > 1:
                            domain_comm.sum(M_nn.data)
                        M_nn.multiply(psit_nX, out=P_nX, beta=1.0, alpha=-1.0)
                        M_nn.multiply(P_ani, out=P3_ani, beta=1.0, alpha=-1.0)
                        M_nn.multiply(residual_nX, out=HP_nX,
                                      beta=1.0, alpha=-1.0)

                calculate_residuals(wfs.psit_nX,
                                    residual_nX,
                                    wfs.pt_aiX,
                                    wfs.P_ani,
                                    wfs.myeig_n,
                                    dH, dS_aii, P2_ani, Ptemp_ani)

                error_n = as_np(residual_nX.norm2())
                if len(error_n.shape) > 1:
                    error_n = error_n.sum(axis=1)

                if dynamic_freeze:
                    active_mask = np.logical_or(
                        np.greater(error_n, self.tolerance),
                        np.greater(error_n, np.max(error_n, initial=0) *
                                   self.tol_factor))
                    active_indicies = np.flatnonzero(active_mask)
                    if len(active_indicies) == b:
                        active_indicies = None
                        active_bands = b
                    else:
                        active_bands = len(active_indicies)
                error = float(weight_n @ error_n)
                if band_comm.size > 1:
                    stats = np.array([error, float(active_bands)], dtype=float)
                    band_comm.sum(stats)
                    b_error = float(stats[0]) / total_weight
                    n_active_global = int(round(stats[1]))
                else:
                    b_error = error / total_weight
                    n_active_global = active_bands

                if n_active_global == 0 \
                        or (b_error < self.breakout_tolerance
                            and i + 2 >= self.min_niter):
                    # Set 'break_after_update = True', causing the
                    # loop to break at the next iteration. This gives us
                    # one more cheap iteration (since we already
                    # calculated the residual).
                    break_after_update = True

            P_ani.block_diag_multiply(dS_aii, out_ani=Ptemp_ani)
            if self.include_cg and not self.maintain_hp:
                with tracectx('P-update'):
                    P_nX.matrix_elements(psit_nX, cc=True, out=M_nn,
                                         domain_sum=False,
                                         symmetric=False)
                    P3_ani.matrix.multiply(Ptemp_ani, opb='C',
                                           symmetric=False,
                                           beta=1, out=M_nn)
                    if domain_comm.size > 1:
                        domain_comm.sum(M_nn.data)
                    M_nn.multiply(psit_nX, out=P_nX, beta=1.0, alpha=-1.0)
                    M_nn.multiply(P_ani, out=P3_ani, beta=1.0, alpha=-1.0)

        if not wfs.orthonormalized:
            wfs.orthonormalize(residual_nX)

        if debug:
            psit_nX.sanity_check()

        return error


''' Legacy functions:
@trace
def approx_orthonormalize(wfs, residual_nX, Y1_nn, Y2_nn, Y3_nn,
                          dS_aii, domain_comm):
    """
    Approximate orthonormalization of wave functions.

    This function approximates orthonormalization of wave functions
    using a Taylor series expansion of the inverse square root.

    Parameters
    ----------
    wfs : PWFDWaveFunctions
        Wave functions to be orthonormalized.
    residual_nX : Matrix
        Residual matrix to be used as temporary storage.
    Y1_nn, Y2_nn, Y3_nn : Matrix
        Temporary matrices.
    dS_aii : Matrix
        PAW overlap matrix.
    domain_comm : MPI communicator
        Communicator for domain parallelization.
    """
    if wfs.orthonormalized:
        return
    P_ani = wfs.P_ani
    P2_ani = P_ani.new()
    P_ani.block_diag_multiply(dS_aii, out_ani=P2_ani)
    psit_nX = wfs.psit_nX
    psit_nX.matrix_elements(psit_nX, cc=True, out=Y1_nn,
                            domain_sum=False,
                            symmetric=True)
    P_ani.matrix.multiply(P2_ani, opb='C',
                          symmetric=True,
                          beta=1, out=Y1_nn)
    domain_comm.sum(Y1_nn.data)
    Y1_nn.tril2full()

    Y1_nn.add_to_diagonal(-1.0)
    Y1_nn.multiply(Y1_nn, out=Y2_nn)
    Y2_nn.multiply(Y1_nn, out=Y3_nn)
    Y1_nn.data[:] = -(1 / 2) * Y1_nn.data + \
        (3 / 8) * Y2_nn.data + \
        -(5 / 16) * Y3_nn.data

    residual_nX.data[:] = psit_nX.data
    P2_ani.data[:] = P_ani.data

    Y1_nn.multiply(residual_nX, out=psit_nX, beta=1)
    Y1_nn.multiply(P2_ani, out=P_ani, beta=1)
    wfs.orthonormalized = True


@trace
def update_eigenvalues(wfs, Hpsit_nX, P_ani, HP_ani, dH, domain_comm):
    dH(P_ani, out_ani=HP_ani)
    psit_nX = wfs.psit_nX
    xp = psit_nX.xp
    real_dtype = as_real_dtype(psit_nX.matrix.data.dtype)
    a_nX = psit_nX.matrix.data.view(real_dtype)
    h_nX = Hpsit_nX.matrix.data.view(real_dtype)
    eigs_n = xp.zeros(h_nX.shape[0], dtype=np.float64)
    for ind in range(0, h_nX.shape[1], 4048):
        eigs_n += xp.einsum('nX, nX -> n',
                            h_nX[:, ind:ind + 4048],
                            a_nX[:, ind:ind + 4048])
    eigs_n *= psit_nX.dv
    if np.issubdtype(psit_nX.matrix.data.dtype, np.floating) and \
            isinstance(psit_nX, PWArray):
        eigs_n *= 2
        if psit_nX.desc.comm.rank == 0:
            eigs_n -= psit_nX.matrix.data[:, 0] * \
                Hpsit_nX.matrix.data[:, 0] * psit_nX.dv
    p2_nX = HP_ani.matrix.data.view(real_dtype)
    p_nX = P_ani.matrix.data.view(real_dtype)
    eigs_n += xp.einsum('nX, nX -> n',
                        p2_nX,
                        p_nX)
    domain_comm.sum(eigs_n)
    wfs.myeig_n[:] = as_np(eigs_n)
'''
