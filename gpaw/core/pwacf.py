from __future__ import annotations

import contextlib
from math import pi
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import solve_banded

import gpaw.cgpaw as cgpaw
from gpaw.cgpaw import pwlfc_expand_old
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.core.atom_centered_functions import AtomCenteredFunctions
from gpaw.core.matrix import Matrix
from gpaw.core.uniform_grid import UGArray
from gpaw.ffbt import rescaled_fourier_bessel_transform
from gpaw.gpu import as_np, cupy_is_fake, gpu_gemm
# from gpaw.lfc import BaseLFC
from gpaw.new import prod, trace, tracectx
from gpaw.new.c import pwlfc_expand, pwlfc_expand_gpu
from gpaw.sphere.spherical_harmonics import Y, nablarlYL
from gpaw.spline import Spline
from gpaw.typing import ArrayLike1D
from gpaw.utilities import as_complex_dtype, as_real_dtype
from gpaw.utilities.blas import mmm

pwlfc_expand_sep = getattr(cgpaw, 'pwlfc_expand_sep', None)
pwlfc_add_sep_1 = getattr(cgpaw, 'pwlfc_add_sep_1', None)
pwlfc_integrate_sep_1 = getattr(cgpaw, 'pwlfc_integrate_sep_1', None)


def _raw_np(arr):
    return arr._data if hasattr(arr, '_data') else arr


def _gpu_device_ordinal(xp) -> int:
    if xp is np or cupy_is_fake:
        return -1
    try:
        return int(xp.cuda.runtime.getDevice())
    except Exception:
        return 0


def _gpu_stream_ptr(xp) -> int:
    if xp is np or cupy_is_fake:
        return 0
    try:
        return int(xp.cuda.get_current_stream().ptr)
    except Exception:
        return 0


def _cpu_mmm(alpha, a, opa, b, opb, beta, c):
    if (a.dtype in (np.float64, np.complex128) and
            b.dtype == a.dtype and c.dtype == a.dtype):
        mmm(alpha, a, opa, b, opb, beta, c)
        return
    a_op = a.T.conj() if opa == 'C' else (a.T if opa == 'T' else a)
    b_op = b.T.conj() if opb == 'C' else (b.T if opb == 'T' else b)
    prod_ab = alpha * (a_op @ b_op)
    if beta == 0.0:
        c[:] = prod_ab
    elif beta == 1.0:
        c += prod_ab
    else:
        c[:] = beta * c + prod_ab


def _xp_gemm(transa, transb, a, b, c, alpha, beta):
    if cupy_is_fake and a.dtype in (np.float32, np.complex64):
        _cpu_mmm(alpha, a._data, transa.replace('H', 'C'),
                 b._data, transb.replace('H', 'C'), beta, c._data)
        return
    gpu_gemm(transa, transb, a, b, c, alpha, beta)


if TYPE_CHECKING:
    from gpaw.core.plane_waves import PWArray, PWDesc


class PWAtomCenteredFunctions(AtomCenteredFunctions):
    def __init__(self,
                 functions,
                 relpos,
                 pw,
                 atomdist=None,
                 *,
                 integrals=None,
                 xp=None,
                 save_memory: bool = True):
        super().__init__(functions, relpos, atomdist)
        self.pw = pw
        self.xp = xp or np
        self.integrals = integrals
        self.save_memory = save_memory

    def new(self, pw, atomdist):
        return PWAtomCenteredFunctions(
            self.functions,
            self.relpos_ac,
            pw,
            atomdist=atomdist,
            integrals=self.integrals,
            xp=self.xp,
            save_memory=self.save_memory)

    def _lazy_init(self):
        if self._lfc is not None:
            return

        self._lfc = PWLFC(self.functions, self.pw, xp=self.xp,
                          integrals=self.integrals,
                          save_memory=self.save_memory)
        if self._atomdist is None:
            self._atomdist = AtomDistribution.from_number_of_atoms(
                len(self.relpos_ac), self.pw.comm)

        self._lfc.set_positions(self.relpos_ac, self._atomdist)
        self._layout = AtomArraysLayout([sum(2 * f.l + 1 for f in funcs)
                                         for funcs in self.functions],
                                        self._atomdist,
                                        self.pw.dtype,
                                        xp=self.xp)

    def __repr__(self):
        s = super().__repr__()
        if self.xp is np:
            return s
        return s[:-1] + ', xp=cp)'

    def to_uniform_grid(self,
                        out: UGArray,
                        scale: float = 1.0) -> UGArray:
        out_G = self.pw.zeros(xp=out.xp)
        self.add_to(out_G, scale)
        return out_G.ifft(out=out)

    def change_cell(self, new_pw):
        self.pw = new_pw
        self._lfc = None

    def multiply(self,
                 C_nM: Matrix,
                 out_nG: PWArray) -> None:
        """Convert from LCAO expansion to PW expansion."""
        self._lazy_init()
        lfc = self._lfc
        assert lfc is not None
        for G1, G2 in lfc.block():
            f_GI = lfc._expand_buffered(G1, G2, cc=False)
            a_nG = out_nG.data[:, G1:G2]
            if lfc.real:
                a_nG = a_nG.view(f_GI.dtype)
            if self.xp is np:
                _cpu_mmm(1.0 / self.pw.dv, C_nM.data, 'N', f_GI, 'T',
                         0.0, a_nG)
            else:
                _xp_gemm('N', 'T',
                         C_nM.data, f_GI, a_nG, 1.0 / self.pw.dv, 0.0)


_F_GI_CACHE_MAX_BYTES = 64 * 1024 * 1024
_F_GI_GPU_CACHE_MAX_BYTES = 256 * 1024 * 1024
_F_GI_GLOBAL_MAX_BYTES = 256 * 1024 * 1024
_F_GI_GPU_GLOBAL_MAX_BYTES = 2 * 1024**3
_F_GI_SAVE_MEMORY_MAX_BYTES = 4 * 1024 * 1024
_SCRATCH_MAX_BYTES = 64 * 1024 * 1024
_SCRATCH_GPU_MAX_BYTES = 512 * 1024 * 1024
_SCRATCH_MAX_ENTRIES = 12
_EMIGR_MAX_BYTES = 32 * 1024 * 1024
_EMIGR_GLOBAL_MAX_BYTES = 256 * 1024 * 1024
_ATOM_BLOCK_NI_THRESHOLD = 1024
_ATOM_TILE_MAX_NI = 512
_ATOM_WINDOW_MAX_BYTES = 32 * 1024 * 1024
_ATOM_GPU_BLOCK_NI_THRESHOLD = 2048
_ATOM_GPU_TILE_MAX_NI = 2048
_ATOM_GPU_WINDOW_MAX_BYTES = 256 * 1024 * 1024
_SEP_PHASE_SUBBLOCK = 1024
_SEP_SCRATCH_MAX_BYTES = 32 * 1024 * 1024
_SEP_SCRATCH_MAX_ENTRIES = 4
_SEP_PHASE_CACHE_MAX_BYTES = 16 * 1024 * 1024
_DEFAULT_BLOCKSIZE = -1


def _pwlfc_global_cap_bytes(xp) -> int:
    if xp is np or cupy_is_fake:
        return _F_GI_GLOBAL_MAX_BYTES
    try:
        free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
        return min(_F_GI_GPU_GLOBAL_MAX_BYTES,
                   max(_F_GI_GLOBAL_MAX_BYTES, int(free_bytes) // 8))
    except Exception:
        return _F_GI_GLOBAL_MAX_BYTES


def _init_f_gi_registry():
    from collections import OrderedDict
    import itertools
    import weakref
    return OrderedDict(), itertools.count(), weakref


_f_GI_lru, _pwlfc_id_counter, _weakref_mod = _init_f_gi_registry()
_f_GI_global_bytes = 0
_scratch_lru, _, _ = _init_f_gi_registry()
_scratch_global_bytes = 0
_emigr_lru, _, _ = _init_f_gi_registry()
_emigr_global_bytes = 0
_sep_scratch_cache, _, _ = _init_f_gi_registry()
_ffbt_spline_cache = _weakref_mod.WeakKeyDictionary()
_spline_deriv_cache = _weakref_mod.WeakKeyDictionary()


def _cached_rescaled_ffbt(spline: Spline) -> Spline:
    s = _ffbt_spline_cache.get(spline)
    if s is None:
        s = rescaled_fourier_bessel_transform(spline)
        try:
            _ffbt_spline_cache[spline] = s
        except TypeError:
            pass
    return s


def _pwlfc_scratch_cap_bytes(xp) -> int:
    if xp is np or cupy_is_fake:
        return _SCRATCH_MAX_BYTES
    try:
        free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
        return max(32 * 1024**2,
                   min(_SCRATCH_GPU_MAX_BYTES, int(free_bytes) // 16))
    except Exception:
        return _ATOM_GPU_WINDOW_MAX_BYTES


def _evict_pwlfc_cache(cache_id: int) -> None:
    global _f_GI_global_bytes, _scratch_global_bytes, _emigr_global_bytes
    for cc_bool in (False, True):
        entry = _f_GI_lru.pop((cache_id, cc_bool), None)
        if entry is not None:
            _f_GI_global_bytes = max(0, _f_GI_global_bytes - entry[1])
    for kind in ('f_GI', 'deriv', 'c_xI'):
        entry = _scratch_lru.pop((cache_id, kind), None)
        if entry is not None:
            _scratch_global_bytes = max(0, _scratch_global_bytes - entry[1])
    entry = _emigr_lru.pop(cache_id, None)
    if entry is not None:
        _emigr_global_bytes = max(0, _emigr_global_bytes - entry[1])


def _touch_emigr_lru(cache_id: int) -> None:
    if cache_id in _emigr_lru:
        _emigr_lru.move_to_end(cache_id)


def _register_emigr_lru(lfc: 'PWLFC', nbytes: int) -> bool:
    global _emigr_global_bytes
    old = _emigr_lru.pop(lfc._cache_id, None)
    if old is not None:
        _emigr_global_bytes = max(0, _emigr_global_bytes - old[1])
    if nbytes > _EMIGR_MAX_BYTES or nbytes > _EMIGR_GLOBAL_MAX_BYTES:
        return False
    while _emigr_lru and (
            _emigr_global_bytes + nbytes > _EMIGR_GLOBAL_MAX_BYTES):
        _old_id, (inst_ref, old_bytes) = _emigr_lru.popitem(last=False)
        _emigr_global_bytes = max(0, _emigr_global_bytes - old_bytes)
        inst = inst_ref()
        if inst is not None:
            inst.emiGR_Ga = None
    _emigr_lru[lfc._cache_id] = (_weakref_mod.ref(lfc), nbytes)
    _emigr_global_bytes += nbytes
    return True


class _AtomTile:
    """Contiguous tile of atoms owned by a single domain rank."""

    def __init__(self,
                 owner_rank: int,
                 atom_indices: np.ndarray,
                 local_indices: list[tuple[int, int, int]],
                 nI_tile: int,
                 pos_av,
                 eikR_a,
                 a_J,
                 s_J,
                 I_J,
                 atom_indices_xp=None):
        self.owner_rank = owner_rank
        self.atom_indices = atom_indices
        self.atom_indices_xp = (atom_indices if atom_indices_xp is None
                                else atom_indices_xp)
        self.local_indices = local_indices
        self.nI_tile = nI_tile
        self.pos_av = pos_av
        self.eikR_a = eikR_a
        self.a_J = a_J
        self.s_J = s_J
        self.I_J = I_J
        self.sep_phase_c = None


def _touch_scratch_lru(cache_id: int, kind: str) -> None:
    key = (cache_id, kind)
    if key in _scratch_lru:
        _scratch_lru.move_to_end(key)


def _register_scratch_lru(lfc: 'PWLFC', kind: str, nbytes: int) -> bool:
    global _scratch_global_bytes
    key = (lfc._cache_id, kind)
    old = _scratch_lru.pop(key, None)
    if old is not None:
        _scratch_global_bytes = max(0, _scratch_global_bytes - old[1])
    cap = _pwlfc_scratch_cap_bytes(lfc.xp)
    if nbytes > cap:
        return False
    while _scratch_lru and (
            len(_scratch_lru) >= _SCRATCH_MAX_ENTRIES or
            _scratch_global_bytes + nbytes > cap):
        (old_id, old_kind), (inst_ref, old_bytes) = _scratch_lru.popitem(
            last=False)
        _scratch_global_bytes = max(0, _scratch_global_bytes - old_bytes)
        inst = inst_ref()
        if inst is not None:
            if old_kind == 'f_GI':
                inst._f_GI_buf = None
            elif old_kind == 'deriv':
                inst._deriv_buf = None
            else:
                inst._c_xI_buf = None
    _scratch_lru[key] = (_weakref_mod.ref(lfc), nbytes)
    _scratch_global_bytes += nbytes
    return True


def _touch_f_gi_lru(cache_id: int, cc_bool: bool) -> None:
    key = (cache_id, cc_bool)
    if key in _f_GI_lru:
        _f_GI_lru.move_to_end(key)


def _register_f_gi_lru(lfc: 'PWLFC', cc_bool: bool, nbytes: int) -> bool:
    global _f_GI_global_bytes
    cap = _pwlfc_global_cap_bytes(lfc.xp)
    if nbytes > cap:
        return False
    while _f_GI_lru and _f_GI_global_bytes + nbytes > cap:
        (old_id, old_cc), (inst_ref, old_bytes) = _f_GI_lru.popitem(last=False)
        _f_GI_global_bytes = max(0, _f_GI_global_bytes - old_bytes)
        inst = inst_ref()
        if inst is not None:
            inst._f_GI_cache.pop(old_cc, None)
    key = (lfc._cache_id, cc_bool)
    _f_GI_lru[key] = (_weakref_mod.ref(lfc), nbytes)
    _f_GI_global_bytes += nbytes
    return True


class PWLFC:  # (BaseLFC)
    def __init__(self,
                 functions,
                 pw: PWDesc,
                 *,
                 xp,
                 integrals: ArrayLike1D | float | None = None,
                 save_memory: bool = True,
                 blocksize: int | None = _DEFAULT_BLOCKSIZE):
        """Reciprocal-space plane-wave localized function collection.

        spline_aj: list of list of spline objects
            Splines.
        pd: PWDescriptor
            Plane-wave descriptor object.
        blocksize: int
            Block-size to use when looping over G-vectors.  Use None for
            doing all G-vectors in one big block.
        """

        self.xp = xp
        self.pw = pw
        self.spline_aj = functions

        self.dtype = pw.dtype
        self.real = np.issubdtype(pw.dtype, np.floating)

        self.initialized = False

        # These will be filled in later:
        self.Y_GL = np.zeros((0, 0))
        self.f_Gs: np.ndarray = np.zeros((0, 0))
        self.l_s: np.ndarray | None = None
        self.a_J: np.ndarray | None = None
        self.s_J: np.ndarray | None = None
        self.I_J: np.ndarray | None = None
        self.lmax = -1

        if blocksize == _DEFAULT_BLOCKSIZE:
            if xp is not np and not cupy_is_fake:
                nI_est = max(
                    1,
                    sum(2 * spline.get_angular_momentum_number() + 1
                        for spline_j in functions for spline in spline_j))
                fdtype = (as_real_dtype(self.dtype) if self.real
                          else as_complex_dtype(self.dtype))
                row_bytes = (nI_est * np.dtype(fdtype).itemsize *
                             (2 if self.real else 1))
                blk_budget = min(128 * 1024 * 1024,
                                 _pwlfc_scratch_cap_bytes(xp))
                if pw.comm.size > 1:
                    blk_budget = int(pw.comm.min_scalar(blk_budget))
                blocksize = max(
                    5000, min(32768, blk_budget // max(1, row_bytes)))
            else:
                blocksize = 5000

        if blocksize is not None:
            if pw.maxmysize <= blocksize:
                # No need to block G-vectors
                blocksize = None
        self.blocksize = blocksize

        # These are set later in set_potitions():
        self.eikR_a = None
        self.my_atom_indices = None
        self.my_indices = None
        self.pos_av = None
        self.nI = None

        self.comm = pw.comm

        if isinstance(integrals, float):
            self.integral_a = np.zeros(len(functions)) + integrals
        elif integrals is None:
            self.integral_a = np.zeros(len(functions))
        else:
            self.integral_a = np.array(integrals)

        # Compute emiGR_Ga on the fly?
        self._user_save_memory = bool(save_memory)
        self.save_memory = save_memory or xp is not np
        self.emiGR_Ga = None
        self._eikR_a_complex = None
        self._f_GI_buf = None
        self._f_GI_cache: dict[bool, np.ndarray] = {}
        self._deriv_buf = None
        self._c_xI_buf = None
        self._eikR_I = None
        self._eikR_I_conj = None
        self._my_I_range: tuple[int, int] | None = None
        self._my_eikR_I = None
        self._my_eikR_I_conj = None
        self._spos_ac: np.ndarray | None = None
        self._atomdist_rank_a: np.ndarray | None = None
        self._sep_phase_c: tuple | None = None
        self._sep_idx_c: tuple | None = None
        self._sep_m_ranges: tuple[tuple[int, int], ...] | None = None
        self._can_sep_phase: bool | None = None
        self._tiles_cache: dict[int, list[_AtomTile]] = {}
        self._l_s_np: np.ndarray | None = None
        self._a_J_np: np.ndarray | None = None
        self._s_J_np: np.ndarray | None = None
        self._I_J_np: np.ndarray | None = None
        self._atom_J_ranges: list[tuple[int, int]] | None = None
        self._atom_nI: list[int] | None = None
        self._cache_id = next(_pwlfc_id_counter)
        _weakref_mod.finalize(self, _evict_pwlfc_cache, self._cache_id)

    @trace
    def initialize(self) -> None:
        """Initialize position-independent stuff."""
        if self.initialized:
            return

        xp = self.xp

        splines: dict[Spline, int] = {}
        for spline_j in self.spline_aj:
            for spline in spline_j:
                if spline not in splines:
                    splines[spline] = len(splines)
        nsplines = len(splines)

        nJ = sum(len(spline_j) for spline_j in self.spline_aj)

        self.f_Gs = xp.empty(self.pw.myshape + (nsplines,),
                             dtype=as_real_dtype(self.dtype))
        self.l_s = np.empty(nsplines, np.int32)
        self.a_J = np.empty(nJ, np.int32)
        self.s_J = np.empty(nJ, np.int32)
        self.I_J = np.empty(nJ, np.int32)
        # Fourier transform radial functions:
        J = 0
        done: set[Spline] = set()
        I = 0
        for a, spline_j in enumerate(self.spline_aj):
            for spline in spline_j:
                s = splines[spline]  # get spline index
                if spline not in done:
                    f = _cached_rescaled_ffbt(spline)
                    G_G = (2 * self.pw.ekin_G)**0.5
                    self.f_Gs[:, s] = xp.asarray(f.map(G_G))
                    l = spline.get_angular_momentum_number()
                    self.l_s[s] = l
                    integral = self.integral_a[a]
                    if l == 0 and integral != 0.0:
                        x = integral / f(0.0) * (4 * pi)**0.5
                        self.f_Gs[:, s] *= x
                    done.add(spline)
                self.a_J[J] = a
                self.s_J[J] = s
                self.I_J[J] = I
                I += 2 * spline.get_angular_momentum_number() + 1
                J += 1

        self.lmax = max(self.l_s, default=-1)

        # Spherical harmonics:
        G_Gv = self.pw.G_plus_k_Gv
        self.Y_GL = xp.empty((len(G_Gv), (self.lmax + 1)**2),
                             dtype=as_real_dtype(self.dtype))
        for L in range((self.lmax + 1)**2):
            self.Y_GL[:, L] = xp.asarray(Y(L, *G_Gv.T))

        self._l_s_np = self.l_s
        self._a_J_np = self.a_J
        self._s_J_np = self.s_J
        self._I_J_np = self.I_J
        self._atom_nI = [self.get_function_count(a)
                         for a in range(len(self.spline_aj))]
        self._atom_J_ranges = []
        J1 = 0
        for spline_j in self.spline_aj:
            J2 = J1 + len(spline_j)
            self._atom_J_ranges.append((J1, J2))
            J1 = J2

        self.l_s = xp.asarray(self.l_s)
        self.a_J = xp.asarray(self.a_J)
        self.s_J = xp.asarray(self.s_J)
        self.I_J = xp.asarray(self.I_J)

        self.initialized = True

    def get_function_count(self, a):
        return sum(2 * spline.get_angular_momentum_number() + 1
                   for spline in self.spline_aj[a])

    @trace
    def set_positions(self, spos_ac, atomdist):
        self._f_GI_cache.clear()
        self._f_GI_buf = None
        self._deriv_buf = None
        self._c_xI_buf = None
        self._eikR_I = None
        self._eikR_I_conj = None
        self._my_I_range = None
        self._my_eikR_I = None
        self._my_eikR_I_conj = None
        self.emiGR_Ga = None
        self._sep_phase_c = None
        self._sep_idx_c = None
        self._sep_m_ranges = None
        self._can_sep_phase = None
        self._tiles_cache.clear()
        _evict_pwlfc_cache(self._cache_id)
        self.initialize()

        xp = self.xp
        self._spos_ac = np.array(spos_ac, dtype=np.float64, copy=True)

        if self.real:
            self.eikR_a = xp.ones(len(spos_ac),
                                  dtype=as_real_dtype(self.dtype))
            self._eikR_a_complex = xp.ones(len(spos_ac),
                                           dtype=as_complex_dtype(self.dtype))
        else:
            self.eikR_a = xp.asarray(
                np.exp(2j * pi * (spos_ac @ self.pw.kpt_c)),
                dtype=as_complex_dtype(self.dtype))
            self._eikR_a_complex = self.eikR_a
        self.pos_av = xp.asarray(np.dot(spos_ac, self.pw.cell),
                                 dtype=as_real_dtype(self.dtype))

        self.G_plus_k_Gv = self.xp.asarray(self.pw.G_plus_k_Gv,
                                           as_real_dtype(self.dtype))

        if not self.save_memory:
            nG_local = self.Y_GL.shape[0]
            emigr_bytes = (nG_local * len(spos_ac) *
                           np.dtype(as_complex_dtype(self.dtype)).itemsize)
            if emigr_bytes == 0:
                self.emiGR_Ga = np.empty((nG_local, len(spos_ac)),
                                         dtype=as_complex_dtype(self.dtype))
            elif _register_emigr_lru(self, emigr_bytes):
                GkR_Ga = self.G_plus_k_Gv @ self.pos_av.T
                self.emiGR_Ga = (
                    np.exp(-1j * GkR_Ga) * self.eikR_a
                ).astype(as_complex_dtype(self.dtype), copy=False)

        rank_a = atomdist.rank_a
        self._atomdist_rank_a = np.asarray(rank_a, dtype=int)

        self.my_atom_indices = []
        self.my_indices = []
        I1 = 0
        for a, rank in enumerate(rank_a):
            I2 = I1 + self.get_function_count(a)
            if rank == self.comm.rank:
                self.my_atom_indices.append(a)
                self.my_indices.append((a, I1, I2))
            I1 = I2
        self.nI = I1
        if not self.my_indices:
            self._my_I_range = (0, 0)
        else:
            contiguous = True
            prev_I2 = self.my_indices[0][1]
            for _a, i1, i2 in self.my_indices:
                if i1 != prev_I2:
                    contiguous = False
                    break
                prev_I2 = i2
            self._my_I_range = (
                (self.my_indices[0][1], prev_I2) if contiguous else None)

    @trace
    def expand(self, G1=0, G2=None, cc=False):
        """Expand functions in plane-waves.

        G1: int
            Start G-vector index.
        G2: int
            End G-vector index.
        cc: bool
            Complex conjugate.
        """
        return self._expand_impl(G1, G2, cc=cc, use_buf=False)

    def _expand_buffered(self, G1=0, G2=None, cc=False):
        return self._expand_impl(G1, G2, cc=cc, use_buf=True)

    def _can_use_separable_phase(self) -> bool:
        if self._can_sep_phase is not None:
            return self._can_sep_phase
        nG = self.Y_GL.shape[0]
        if (nG == 0 or self._spos_ac is None or len(self._spos_ac) == 0 or
                not hasattr(self.pw, 'indices_cG') or
                not hasattr(self.pw, 'ng1') or not hasattr(self.pw, 'ng2')):
            self._can_sep_phase = False
            return False
        m_cG = self.pw.indices_cG[:, self.pw.ng1:self.pw.ng2]
        if m_cG.shape[1] != nG:
            self._can_sep_phase = False
            return False
        spans = [int(m_cG[c].max()) - int(m_cG[c].min()) + 1
                 for c in range(3)]
        self._can_sep_phase = max(spans) <= 8192
        return self._can_sep_phase

    def _ensure_separable_indices(self) -> None:
        if self._sep_idx_c is not None and self._sep_m_ranges is not None:
            return
        xp = self.xp
        m_cG = self.pw.indices_cG[:, self.pw.ng1:self.pw.ng2]
        m_ranges = []
        spans = []
        for c in range(3):
            m_min = int(m_cG[c].min())
            m_max = int(m_cG[c].max())
            m_ranges.append((m_min, m_max))
            spans.append(m_max - m_min + 1)
        idx_dtype = np.int16 if max(spans) <= 32767 else np.int32
        indices = [
            xp.asarray(np.asarray(m_cG[c] - m_ranges[c][0], dtype=idx_dtype))
            for c in range(3)]
        self._sep_m_ranges = tuple(m_ranges)
        self._sep_idx_c = tuple(indices)

    def _sep_phase_total_bytes(self) -> int:
        self._ensure_separable_indices()
        assert self._sep_m_ranges is not None
        assert self._spos_ac is not None
        span_sum = sum(m_max - m_min + 1
                       for m_min, m_max in self._sep_m_ranges)
        cdtype = np.dtype(as_complex_dtype(self.dtype))
        return span_sum * len(self._spos_ac) * cdtype.itemsize

    def _compute_sep_phases_for_atoms(self, atom_indices, *, on_xp: bool):
        self._ensure_separable_indices()
        assert self._sep_m_ranges is not None
        assert self._spos_ac is not None
        idx_np = (atom_indices
                  if isinstance(atom_indices, (slice, int, np.ndarray))
                  else as_np(atom_indices))
        spos_sub = self._spos_ac[idx_np]
        cdtype = as_complex_dtype(self.dtype)
        xp = self.xp
        phases = []
        for c, (m_min, m_max) in enumerate(self._sep_m_ranges):
            m_vals = np.arange(m_min, m_max + 1, dtype=np.float64)[:, None]
            p_np = np.ascontiguousarray(
                np.exp((-2j * pi) * m_vals * spos_sub[:, c][None, :]),
                dtype=cdtype)
            phases.append(xp.asarray(p_np) if on_xp else p_np)
        return tuple(phases)

    def _ensure_separable_phases(self) -> None:
        if self._sep_phase_c is not None:
            return
        self._ensure_separable_indices()
        self._sep_phase_c = self._compute_sep_phases_for_atoms(
            slice(None), on_xp=True)

    def _is_real_gpu(self) -> bool:
        return self.xp is not np and not cupy_is_fake

    def _atom_window_max_bytes(self) -> int:
        if self._is_real_gpu():
            return min(_ATOM_GPU_WINDOW_MAX_BYTES,
                       _pwlfc_scratch_cap_bytes(self.xp))
        return _ATOM_WINDOW_MAX_BYTES

    def _synced_window_max_bytes(self) -> int:
        win_max = self._atom_window_max_bytes()
        if self.comm.size > 1 and self._is_real_gpu():
            return int(self.comm.min_scalar(win_max))
        return win_max

    def _atom_block_ni_threshold(self) -> int:
        return (_ATOM_GPU_BLOCK_NI_THRESHOLD if self._is_real_gpu()
                else _ATOM_BLOCK_NI_THRESHOLD)

    def _atom_tile_max_ni(self) -> int:
        return (_ATOM_GPU_TILE_MAX_NI if self._is_real_gpu()
                else _ATOM_TILE_MAX_NI)

    def _sep_scratch_key(self):
        cdtype = np.dtype(as_complex_dtype(self.dtype))
        return (id(self.xp), _gpu_device_ordinal(self.xp),
                _gpu_stream_ptr(self.xp), cdtype)

    def _checkout_sep_scratch(self, nG_sub: int, natoms: int):
        needed = nG_sub * natoms
        cdtype = np.dtype(as_complex_dtype(self.dtype))
        key = self._sep_scratch_key()
        bucket = _sep_scratch_cache.get(key)
        if bucket:
            for idx in range(len(bucket) - 1, -1, -1):
                if bucket[idx][0].size >= needed:
                    buf_emi, buf_tmp = bucket.pop(idx)
                    if not bucket:
                        _sep_scratch_cache.pop(key, None)
                    else:
                        _sep_scratch_cache.move_to_end(key)
                    return key, buf_emi, buf_tmp
        alloc = max(needed, _SEP_PHASE_SUBBLOCK * natoms)
        buf_emi = self.xp.empty(alloc, dtype=cdtype)
        buf_tmp = self.xp.empty(alloc, dtype=cdtype)
        return key, buf_emi, buf_tmp

    def _checkin_sep_scratch(self, key, buf_emi, buf_tmp) -> None:
        cdtype = key[3]
        if 2 * buf_emi.size * cdtype.itemsize > _SEP_SCRATCH_MAX_BYTES:
            return
        bucket = _sep_scratch_cache.get(key)
        if bucket is None:
            bucket = []
            _sep_scratch_cache[key] = bucket
        if len(bucket) >= 2:
            return
        bucket.append((buf_emi, buf_tmp))
        _sep_scratch_cache.move_to_end(key)
        while sum(len(b) for b in _sep_scratch_cache.values()) > (
                _SEP_SCRATCH_MAX_ENTRIES):
            oldest_key, oldest_bucket = next(iter(_sep_scratch_cache.items()))
            oldest_bucket.pop(0)
            if not oldest_bucket:
                _sep_scratch_cache.pop(oldest_key, None)

    @contextlib.contextmanager
    def _acquire_sep_scratch(self, nG_sub: int, natoms: int):
        needed = nG_sub * natoms
        key, buf_emi, buf_tmp = self._checkout_sep_scratch(nG_sub, natoms)
        try:
            yield (buf_emi.ravel()[:needed].reshape((nG_sub, natoms)),
                   buf_tmp.ravel()[:needed].reshape((nG_sub, natoms)))
        finally:
            self._checkin_sep_scratch(key, buf_emi, buf_tmp)

    def _get_sep_scratch(self, nG_sub: int, natoms: int):
        needed = nG_sub * natoms
        _key, buf_emi, buf_tmp = self._checkout_sep_scratch(nG_sub, natoms)
        return (buf_emi.ravel()[:needed].reshape((nG_sub, natoms)),
                buf_tmp.ravel()[:needed].reshape((nG_sub, natoms)))

    def _get_c_xI_buf(self, nrows: int):
        needed = nrows * self.nI
        if (self._c_xI_buf is not None and
                self._c_xI_buf.size >= needed and
                self._c_xI_buf.dtype == self.dtype):
            _touch_scratch_lru(self._cache_id, 'c_xI')
            return self._c_xI_buf[:needed].reshape((nrows, self.nI))
        nbytes = needed * np.dtype(self.dtype).itemsize
        if _register_scratch_lru(self, 'c_xI', nbytes):
            buf = self.xp.empty(needed, dtype=self.dtype)
            self._c_xI_buf = buf
        else:
            self._c_xI_buf = None
            buf = self.xp.empty(needed, dtype=self.dtype)
        return buf[:needed].reshape((nrows, self.nI))

    def _get_my_eikR_I(self, *, conj: bool = False):
        attr = '_my_eikR_I_conj' if conj else '_my_eikR_I'
        cached = getattr(self, attr)
        if cached is not None:
            return cached
        assert self._my_I_range is not None
        I_start, I_end = self._my_I_range
        my_nI = I_end - I_start
        vec = self.xp.empty(my_nI, dtype=self.dtype)
        for a, I1, I2 in self.my_indices:
            val = self.eikR_a[a].conj() if conj else self.eikR_a[a]
            vec[I1 - I_start:I2 - I_start] = val
        setattr(self, attr, vec)
        return vec

    def _is_matching_atom_arrays(self, c_axi, xshape: tuple[int, ...]) -> bool:
        if (self._my_I_range is None or
                not hasattr(c_axi, 'data') or
                not hasattr(c_axi, 'layout')):
            return False
        data = c_axi.data
        if (data.dtype != self.dtype or
                not data.flags.c_contiguous or
                data.shape[:-1] != xshape):
            return False
        I_start, I_end = self._my_I_range
        if (data.shape[-1] != (I_end - I_start) or
                len(c_axi.layout.myindices) != len(self.my_indices)):
            return False
        if self.comm.size == 1:
            return True
        assert self._atomdist_rank_a is not None
        return np.array_equal(c_axi.layout.atomdist.rank_a,
                              self._atomdist_rank_a)

    def _eval_emiGR(self, G1: int, G2: int, atom_indices=None, *,
                    sep_phase_c=None, out=None, tmp=None):
        if self.emiGR_Ga is not None:
            _touch_emigr_lru(self._cache_id)
            if atom_indices is None:
                return self.emiGR_Ga[G1:G2]
            return np.ascontiguousarray(self.emiGR_Ga[G1:G2, atom_indices])
        if self._can_use_separable_phase():
            self._ensure_separable_indices()
            if sep_phase_c is not None:
                p0, p1, p2 = sep_phase_c
            elif (atom_indices is not None
                  and self._sep_phase_c is None
                  and self._sep_phase_total_bytes()
                  > _SEP_PHASE_CACHE_MAX_BYTES):
                p0, p1, p2 = self._compute_sep_phases_for_atoms(
                    atom_indices, on_xp=True)
            else:
                self._ensure_separable_phases()
                p0, p1, p2 = self._sep_phase_c
                if atom_indices is not None:
                    p0 = p0[:, atom_indices]
                    p1 = p1[:, atom_indices]
                    p2 = p2[:, atom_indices]
            i0, i1, i2 = self._sep_idx_c
            s0 = i0[G1:G2]
            s1 = i1[G1:G2]
            s2 = i2[G1:G2]
            if out is not None and tmp is not None and self.xp is np:
                np.take(p0, s0, axis=0, out=out)
                np.take(p1, s1, axis=0, out=tmp)
                np.multiply(out, tmp, out=out)
                np.take(p2, s2, axis=0, out=tmp)
                np.multiply(out, tmp, out=out)
                return out
            return p0[s0] * p1[s1] * p2[s2]
        pos = (self.pos_av if atom_indices is None
               else self.pos_av[atom_indices])
        eikR = (self._eikR_a_complex if atom_indices is None
                else self._eikR_a_complex[atom_indices])
        return self.xp.exp(-1j * (self.G_plus_k_Gv[G1:G2] @ pos.T)) * eikR

    def _get_atom_tiles(self, max_nI: int) -> list[_AtomTile]:
        max_nI = max(1, int(max_nI))
        cached = self._tiles_cache.get(max_nI)
        if cached is not None:
            return cached

        xp = self.xp
        rank_a = self._atomdist_rank_a
        assert rank_a is not None
        assert self._atom_nI is not None
        assert self._atom_J_ranges is not None
        assert self._s_J_np is not None

        by_rank: list[list[int]] = [[] for _ in range(self.comm.size)]
        for a, r in enumerate(rank_a):
            if self._atom_nI[a] > 0:
                by_rank[int(r)].append(a)

        tiles: list[_AtomTile] = []

        def _flush(owner: int, batch: list[int]) -> None:
            if not batch:
                return
            atom_idx_np = np.asarray(batch, dtype=np.intp)
            local_indices: list[tuple[int, int, int]] = []
            a_j_list: list[int] = []
            s_j_list: list[int] = []
            i_j_list: list[int] = []
            tI1 = 0
            for loc_a, a_glob in enumerate(batch):
                ni = self._atom_nI[a_glob]
                tI2 = tI1 + ni
                local_indices.append((a_glob, tI1, tI2))
                J1, J2 = self._atom_J_ranges[a_glob]
                cur_I = tI1
                for J in range(J1, J2):
                    s = int(self._s_J_np[J])
                    l = int(self._l_s_np[s])
                    a_j_list.append(loc_a)
                    s_j_list.append(s)
                    i_j_list.append(cur_I)
                    cur_I += 2 * l + 1
                tI1 = tI2
            if xp is np:
                idx_xp = atom_idx_np
                pos_av_t = np.ascontiguousarray(self.pos_av[atom_idx_np])
                eikR_t = np.ascontiguousarray(
                    self._eikR_a_complex[atom_idx_np])
            else:
                idx_xp = xp.asarray(atom_idx_np)
                pos_av_t = xp.ascontiguousarray(self.pos_av[idx_xp])
                eikR_t = xp.ascontiguousarray(self._eikR_a_complex[idx_xp])
            tiles.append(_AtomTile(
                owner_rank=owner,
                atom_indices=atom_idx_np,
                local_indices=local_indices,
                nI_tile=tI1,
                pos_av=pos_av_t,
                eikR_a=eikR_t,
                a_J=xp.asarray(np.asarray(a_j_list, dtype=np.int32)),
                s_J=xp.asarray(np.asarray(s_j_list, dtype=np.int32)),
                I_J=xp.asarray(np.asarray(i_j_list, dtype=np.int32)),
                atom_indices_xp=idx_xp,
            ))

        for owner, atoms_r in enumerate(by_rank):
            batch: list[int] = []
            nI_cur = 0
            for a in atoms_r:
                ni = self._atom_nI[a]
                if batch and nI_cur + ni > max_nI:
                    _flush(owner, batch)
                    batch = [a]
                    nI_cur = ni
                else:
                    batch.append(a)
                    nI_cur += ni
            _flush(owner, batch)

        while len(self._tiles_cache) >= 2:
            self._tiles_cache.pop(next(iter(self._tiles_cache)))
        self._tiles_cache[max_nI] = tiles
        return tiles

    def _use_atom_blocking(self, nx: int, *, stress: bool = False,
                           win_max: int | None = None) -> bool:
        if self.nI == 0 or nx == 0:
            return False
        if self.nI > self._atom_block_ni_threshold():
            return True
        if win_max is None:
            win_max = self._atom_window_max_bytes()
        itemsize = np.dtype(self.dtype).itemsize
        if nx * self.nI * itemsize > win_max:
            return True
        fdtype = (as_real_dtype(self.dtype) if self.real
                  else as_complex_dtype(self.dtype))
        nrows_blk = (self.blocksize or self.pw.maxmysize) * (
            2 if self.real else 1)
        if nrows_blk * self.nI * np.dtype(fdtype).itemsize > win_max:
            return True
        if stress:
            max_nG = self.blocksize or self.pw.maxmysize
            csize = np.dtype(as_complex_dtype(self.dtype)).itemsize
            if 3 * self.nI * max_nG * csize > win_max:
                return True
            if 15 * nx * self.nI * itemsize > win_max:
                return True
            if 6 * nx * max_nG * csize > win_max:
                return True
        return False

    def _expand_single_precision_cpu(
            self, f_Gs, Y_GL, l_s, a_J, s_J, cc, f_GI_out, *,
            emiGR=None, Gk_Gv=None, pos_av=None, eikR_a=None) -> None:
        out64_dtype = (
            np.complex128 if np.iscomplexobj(f_GI_out) else np.float64)
        f_GI_64 = np.empty(f_GI_out.shape, dtype=out64_dtype)
        f_Gs_64 = np.ascontiguousarray(f_Gs, dtype=np.float64)
        Y_GL_64 = np.ascontiguousarray(Y_GL, dtype=np.float64)
        if emiGR is not None:
            emiGR_64 = np.ascontiguousarray(emiGR, dtype=np.complex128)
            pwlfc_expand_old(f_Gs_64, emiGR_64, Y_GL_64,
                             l_s, a_J, s_J, cc, f_GI_64)
        else:
            Gk_Gv_64 = np.ascontiguousarray(Gk_Gv, dtype=np.float64)
            pos_av_64 = np.ascontiguousarray(pos_av, dtype=np.float64)
            eikR_a_64 = np.ascontiguousarray(eikR_a, dtype=np.complex128)
            pwlfc_expand(f_Gs_64, Gk_Gv_64, pos_av_64, eikR_a_64, Y_GL_64,
                         l_s, a_J, s_J, cc, f_GI_64)
        f_GI_out[:] = f_GI_64

    def _ensure_tile_sep_phase(self, tile: _AtomTile):
        if tile.sep_phase_c is not None:
            return tile.sep_phase_c
        self._ensure_separable_indices()
        if self._sep_phase_c is not None:
            p_tile = tuple(
                np.ascontiguousarray(_raw_np(p)[:, tile.atom_indices])
                for p in self._sep_phase_c)
        else:
            p_tile = self._compute_sep_phases_for_atoms(
                tile.atom_indices, on_xp=False)
        if self._sep_phase_total_bytes() <= _SEP_PHASE_CACHE_MAX_BYTES:
            tile.sep_phase_c = p_tile
        return p_tile

    def _expand_tile(self, tile: _AtomTile, G1: int, G2: int, cc: bool,
                     f_GI) -> None:
        xp = self.xp
        if G2 <= G1 or tile.nI_tile == 0:
            return
        need_fp64_stage = as_real_dtype(self.dtype) != np.float64
        if (self.emiGR_Ga is None and (xp is np or cupy_is_fake) and
                self._can_use_separable_phase() and
                pwlfc_expand_sep is not None):
            p0, p1, p2 = self._ensure_tile_sep_phase(tile)
            i0, i1, i2 = self._sep_idx_c
            pwlfc_expand_sep(
                _raw_np(self.f_Gs[G1:G2]),
                p0, p1, p2,
                _raw_np(i0[G1:G2]), _raw_np(i1[G1:G2]), _raw_np(i2[G1:G2]),
                _raw_np(self.Y_GL[G1:G2]),
                _raw_np(self.l_s), _raw_np(tile.a_J), _raw_np(tile.s_J),
                int(cc), _raw_np(f_GI))
            return
        if xp is np:
            if self.emiGR_Ga is not None:
                _touch_emigr_lru(self._cache_id)
                nat_all = self.emiGR_Ga.shape[1]
                if (len(tile.atom_indices) == nat_all and
                        np.array_equal(tile.atom_indices,
                                       np.arange(nat_all))):
                    emiGR = self.emiGR_Ga[G1:G2]
                    if need_fp64_stage:
                        self._expand_single_precision_cpu(
                            self.f_Gs[G1:G2], self.Y_GL[G1:G2],
                            self.l_s, tile.a_J, tile.s_J, cc, f_GI,
                            emiGR=emiGR)
                    else:
                        pwlfc_expand_old(self.f_Gs[G1:G2], emiGR,
                                         self.Y_GL[G1:G2], self.l_s,
                                         tile.a_J, tile.s_J, cc, f_GI)
                else:
                    n_tile_a = len(tile.atom_indices)
                    with self._acquire_sep_scratch(
                            G2 - G1, n_tile_a) as (emi_buf, _tmp_buf):
                        np.take(self.emiGR_Ga[G1:G2], tile.atom_indices,
                                axis=1, out=emi_buf)
                        if need_fp64_stage:
                            self._expand_single_precision_cpu(
                                self.f_Gs[G1:G2], self.Y_GL[G1:G2],
                                self.l_s, tile.a_J, tile.s_J, cc, f_GI,
                                emiGR=emi_buf)
                        else:
                            pwlfc_expand_old(self.f_Gs[G1:G2], emi_buf,
                                             self.Y_GL[G1:G2], self.l_s,
                                             tile.a_J, tile.s_J, cc, f_GI)
            elif self._can_use_separable_phase():
                p0, p1, p2 = self._ensure_tile_sep_phase(tile)
                n_tile_a = len(tile.atom_indices)
                for g0 in range(G1, G2, _SEP_PHASE_SUBBLOCK):
                    g1 = min(g0 + _SEP_PHASE_SUBBLOCK, G2)
                    r0 = 2 * (g0 - G1) if self.real else (g0 - G1)
                    r1 = 2 * (g1 - G1) if self.real else (g1 - G1)
                    with self._acquire_sep_scratch(
                            g1 - g0, n_tile_a) as (emi_buf, tmp_buf):
                        emiGR = self._eval_emiGR(
                            g0, g1, sep_phase_c=(p0, p1, p2),
                            out=emi_buf, tmp=tmp_buf)
                        if need_fp64_stage:
                            self._expand_single_precision_cpu(
                                self.f_Gs[g0:g1], self.Y_GL[g0:g1],
                                self.l_s, tile.a_J, tile.s_J, cc, f_GI[r0:r1],
                                emiGR=emiGR)
                        else:
                            pwlfc_expand_old(
                                self.f_Gs[g0:g1], emiGR, self.Y_GL[g0:g1],
                                self.l_s, tile.a_J, tile.s_J, cc, f_GI[r0:r1])
            elif need_fp64_stage:
                self._expand_single_precision_cpu(
                    self.f_Gs[G1:G2], self.Y_GL[G1:G2],
                    self.l_s, tile.a_J, tile.s_J, cc, f_GI,
                    Gk_Gv=self.G_plus_k_Gv[G1:G2],
                    pos_av=tile.pos_av, eikR_a=tile.eikR_a)
            else:
                pwlfc_expand(self.f_Gs[G1:G2], self.G_plus_k_Gv[G1:G2],
                             tile.pos_av, tile.eikR_a, self.Y_GL[G1:G2],
                             self.l_s, tile.a_J, tile.s_J, cc, f_GI)
        elif cupy_is_fake:
            if need_fp64_stage:
                self._expand_single_precision_cpu(
                    self.f_Gs[G1:G2]._data, self.Y_GL[G1:G2]._data,
                    self.l_s._data, tile.a_J._data, tile.s_J._data,
                    cc, f_GI._data,
                    Gk_Gv=self.G_plus_k_Gv[G1:G2]._data,
                    pos_av=tile.pos_av._data, eikR_a=tile.eikR_a._data)
            else:
                pwlfc_expand(self.f_Gs[G1:G2]._data,
                             self.G_plus_k_Gv[G1:G2]._data,
                             tile.pos_av._data, tile.eikR_a._data,
                             self.Y_GL[G1:G2]._data, self.l_s._data,
                             tile.a_J._data, tile.s_J._data, cc, f_GI._data)
        else:
            pwlfc_expand_gpu(self.f_Gs[G1:G2], self.G_plus_k_Gv[G1:G2],
                             tile.pos_av, tile.eikR_a, self.Y_GL[G1:G2],
                             self.l_s, tile.a_J, tile.s_J, cc, f_GI,
                             tile.I_J)

    def _run_expand(self, G1: int, G2: int, cc: bool, f_GI) -> None:
        xp = self.xp
        Gk_Gv = self.G_plus_k_Gv[G1:G2]
        pos_av = self.pos_av
        eikR_a = self._eikR_a_complex
        f_Gs = self.f_Gs[G1:G2]
        Y_GL = self.Y_GL[G1:G2]
        need_fp64_stage = as_real_dtype(self.dtype) != np.float64

        if self.emiGR_Ga is not None:
            _touch_emigr_lru(self._cache_id)
            if need_fp64_stage:
                self._expand_single_precision_cpu(
                    f_Gs, Y_GL, self.l_s, self.a_J, self.s_J, cc, f_GI,
                    emiGR=self.emiGR_Ga[G1:G2])
            else:
                pwlfc_expand_old(f_Gs, self.emiGR_Ga[G1:G2], Y_GL,
                                 self.l_s, self.a_J, self.s_J,
                                 cc, f_GI)
        elif ((xp is np or cupy_is_fake) and
              self._can_use_separable_phase() and
              pwlfc_expand_sep is not None):
            self._ensure_separable_phases()
            p0, p1, p2 = self._sep_phase_c
            i0, i1, i2 = self._sep_idx_c
            pwlfc_expand_sep(
                _raw_np(f_Gs), _raw_np(p0), _raw_np(p1), _raw_np(p2),
                _raw_np(i0[G1:G2]), _raw_np(i1[G1:G2]), _raw_np(i2[G1:G2]),
                _raw_np(Y_GL), _raw_np(self.l_s), _raw_np(self.a_J),
                _raw_np(self.s_J), int(cc), _raw_np(f_GI))
        elif xp is np:
            if len(pos_av) > 8 and self._can_use_separable_phase():
                natoms = len(pos_av)
                for g0 in range(G1, G2, _SEP_PHASE_SUBBLOCK):
                    g1 = min(g0 + _SEP_PHASE_SUBBLOCK, G2)
                    r0 = 2 * (g0 - G1) if self.real else (g0 - G1)
                    r1 = 2 * (g1 - G1) if self.real else (g1 - G1)
                    with self._acquire_sep_scratch(
                            g1 - g0, natoms) as (emi_buf, tmp_buf):
                        emiGR = self._eval_emiGR(
                            g0, g1, out=emi_buf, tmp=tmp_buf)
                        if need_fp64_stage:
                            self._expand_single_precision_cpu(
                                self.f_Gs[g0:g1], self.Y_GL[g0:g1],
                                self.l_s, self.a_J, self.s_J, cc, f_GI[r0:r1],
                                emiGR=emiGR)
                        else:
                            pwlfc_expand_old(
                                self.f_Gs[g0:g1], emiGR, self.Y_GL[g0:g1],
                                self.l_s, self.a_J, self.s_J, cc, f_GI[r0:r1])
            elif need_fp64_stage:
                self._expand_single_precision_cpu(
                    f_Gs, Y_GL, self.l_s, self.a_J, self.s_J, cc, f_GI,
                    Gk_Gv=Gk_Gv, pos_av=pos_av, eikR_a=eikR_a)
            else:
                pwlfc_expand(f_Gs, Gk_Gv, pos_av, eikR_a, Y_GL,
                             self.l_s, self.a_J, self.s_J,
                             cc, f_GI)
        elif cupy_is_fake:
            if need_fp64_stage:
                self._expand_single_precision_cpu(
                    f_Gs._data, Y_GL._data, self.l_s._data,
                    self.a_J._data, self.s_J._data, cc, f_GI._data,
                    Gk_Gv=Gk_Gv._data, pos_av=pos_av._data,
                    eikR_a=eikR_a._data)
            else:
                pwlfc_expand(f_Gs._data, Gk_Gv._data, pos_av._data,
                             eikR_a._data, Y_GL._data,
                             self.l_s._data, self.a_J._data, self.s_J._data,
                             cc, f_GI._data)
        else:
            pwlfc_expand_gpu(f_Gs, Gk_Gv, pos_av, eikR_a, Y_GL,
                             self.l_s, self.a_J, self.s_J,
                             cc, f_GI, self.I_J)

    def _expand_impl(self, G1=0, G2=None, cc=False, *, use_buf=False):
        xp = self.xp

        nG_total = self.Y_GL.shape[0]
        if G2 is None:
            G2 = nG_total

        fdtype = (as_real_dtype(self.dtype) if self.real
                  else as_complex_dtype(self.dtype))
        cc_bool = bool(cc)
        cached = self._f_GI_cache.get(cc_bool)
        if cached is not None:
            _touch_f_gi_lru(self._cache_id, cc_bool)
        elif self.nI > 0 and nG_total > 0:
            nrows_total = (2 * nG_total) if self.real else nG_total
            nbytes = nrows_total * self.nI * np.dtype(fdtype).itemsize
            if self._user_save_memory:
                inst_limit = min(_F_GI_CACHE_MAX_BYTES,
                                 _F_GI_SAVE_MEMORY_MAX_BYTES)
            elif self._is_real_gpu():
                inst_limit = min(_F_GI_GPU_CACHE_MAX_BYTES,
                                 _pwlfc_global_cap_bytes(xp) // 2)
            else:
                inst_limit = _F_GI_CACHE_MAX_BYTES
            used_bytes = sum(arr.nbytes for arr in self._f_GI_cache.values())
            if (used_bytes + nbytes <= inst_limit and
                    _register_f_gi_lru(self, cc_bool, nbytes)):
                cached = xp.empty((nrows_total, self.nI), fdtype)
                self._run_expand(0, nG_total, cc_bool, cached)
                self._f_GI_cache[cc_bool] = cached

        if cached is not None:
            r1 = (2 * G1) if self.real else G1
            r2 = (2 * G2) if self.real else G2
            sub = cached[r1:r2]
            return sub if use_buf else sub.copy()

        nrows = (G2 - G1) if not self.real else 2 * (G2 - G1)
        if use_buf:
            if (self._f_GI_buf is not None and
                    self._f_GI_buf.shape[0] >= nrows and
                    self._f_GI_buf.shape[1] == self.nI and
                    self._f_GI_buf.dtype == fdtype):
                _touch_scratch_lru(self._cache_id, 'f_GI')
                f_GI = self._f_GI_buf[:nrows]
            else:
                max_nrows = (self.blocksize or nG_total) * (
                    2 if self.real else 1)
                alloc_rows = max(max_nrows, nrows)
                nbytes = alloc_rows * self.nI * np.dtype(fdtype).itemsize
                if _register_scratch_lru(self, 'f_GI', nbytes):
                    buf = xp.empty((alloc_rows, self.nI), fdtype)
                    self._f_GI_buf = buf
                else:
                    self._f_GI_buf = None
                    buf = xp.empty((nrows, self.nI), fdtype)
                f_GI = buf[:nrows]
        else:
            f_GI = xp.empty((nrows, self.nI), fdtype)

        self._run_expand(G1, G2, cc_bool, f_GI)
        return f_GI

    def block(self, ensure_same_number_of_blocks=False):
        nG = self.Y_GL.shape[0]
        B = self.blocksize
        if B:
            G1 = 0
            while G1 < nG:
                G2 = min(G1 + B, nG)
                yield G1, G2
                G1 = G2
            if ensure_same_number_of_blocks:
                # Make sure we yield the same number of times:
                nb = (self.pw.maxmysize + B - 1) // B
                mynb = (nG + B - 1) // B
                if mynb < nb:
                    yield nG, nG  # empty block
        else:
            yield 0, nG

    def _prepare_deriv_a(self, a_xG, G1: int, G2: int, nx: int):
        xp = self.xp
        nG_blk = G2 - G1
        G_Gv = self.G_plus_k_Gv[G1:G2]
        if self.real:
            needed = 3 * nx * 2 * nG_blk
            if (self._deriv_buf is not None and
                    self._deriv_buf.size >= needed and
                    self._deriv_buf.dtype == a_xG.dtype):
                _touch_scratch_lru(self._cache_id, 'deriv')
                dbuf = self._deriv_buf
            else:
                max_nG = self.blocksize or self.Y_GL.shape[0]
                alloc_elems = max(needed, 3 * nx * 2 * max_nG)
                nbytes = alloc_elems * a_xG.dtype.itemsize
                if _register_scratch_lru(self, 'deriv', nbytes):
                    dbuf = xp.empty(alloc_elems, dtype=a_xG.dtype)
                    self._deriv_buf = dbuf
                else:
                    self._deriv_buf = None
                    dbuf = xp.empty(needed, dtype=a_xG.dtype)
            a_vxGz = dbuf[:needed].reshape((3, nx, nG_blk, 2))
            a_xGz = a_xG[:, 2 * G1:2 * G2].reshape((nx, nG_blk, 2))
            a_re = a_xGz[:, :, 0]
            a_im = a_xGz[:, :, 1]
            for v in range(3):
                gv = G_Gv[:, v][None, :]
                xp.multiply(a_im, gv, a_vxGz[v, :, :, 0])
                xp.multiply(a_re, gv, a_vxGz[v, :, :, 1])
            return a_vxGz.reshape((3 * nx, 2 * nG_blk))
        else:
            needed = 3 * nx * nG_blk
            if (self._deriv_buf is not None and
                    self._deriv_buf.size >= needed and
                    self._deriv_buf.dtype == a_xG.dtype):
                _touch_scratch_lru(self._cache_id, 'deriv')
                dbuf = self._deriv_buf
            else:
                max_nG = self.blocksize or self.Y_GL.shape[0]
                alloc_elems = max(needed, 3 * nx * max_nG)
                nbytes = alloc_elems * a_xG.dtype.itemsize
                if _register_scratch_lru(self, 'deriv', nbytes):
                    dbuf = xp.empty(alloc_elems, dtype=a_xG.dtype)
                    self._deriv_buf = dbuf
                else:
                    self._deriv_buf = None
                    dbuf = xp.empty(needed, dtype=a_xG.dtype)
            a_vxG = dbuf[:needed].reshape((3, nx, nG_blk))
            a_sub = a_xG[:, G1:G2]
            for v in range(3):
                xp.multiply(a_sub, G_Gv[:, v][None, :], a_vxG[v])
            return a_vxG.reshape((3 * nx, nG_blk))

    def _tile_cap_nI(self, *, stress: bool = False,
                     win_max: int | None = None) -> int:
        fdtype = (as_real_dtype(self.dtype) if self.real
                  else as_complex_dtype(self.dtype))
        max_nG = max(1, self.blocksize or self.pw.maxmysize)
        nrows_blk = max_nG * (2 if self.real else 1)
        if win_max is None:
            win_max = self._atom_window_max_bytes()
        cap = min(
            self._atom_tile_max_ni(),
            max(1, win_max // max(1, nrows_blk * np.dtype(fdtype).itemsize)))
        if stress:
            csize = np.dtype(as_complex_dtype(self.dtype)).itemsize
            cap = min(
                cap,
                max(1, win_max // max(1, 3 * max_nG * csize)))
        return cap

    def add(self, a_xG, c_axi=1.0, q=None):
        if self.nI == 0:
            return
        xshape = a_xG.shape[:-1]
        nx = prod(xshape)
        if nx == 0:
            return
        win_max = self._synced_window_max_bytes()
        if self._use_atom_blocking(nx, win_max=win_max):
            self._add_atom_blocked(a_xG, c_axi, nx, win_max=win_max)
            return

        if isinstance(c_axi, float):
            assert a_xG.ndim == 1
            c_xI = self._get_c_xI_buf(nx)
            c_xI[:] = c_axi
        elif self._is_matching_atom_arrays(c_axi, xshape):
            assert self._my_I_range is not None
            I_start, I_end = self._my_I_range
            c_data = c_axi.data.reshape((nx, I_end - I_start))
            if self.comm.size == 1:
                if self.real:
                    c_xI = c_data
                else:
                    c_xI = self._get_c_xI_buf(nx)
                    self.xp.multiply(
                        c_data, self._get_my_eikR_I(conj=True), c_xI)
            else:
                c_xI = self._get_c_xI_buf(nx)
                c_xI[:] = 0.0
                if self.real:
                    c_xI[:, I_start:I_end] = c_data
                else:
                    self.xp.multiply(
                        c_data, self._get_my_eikR_I(conj=True),
                        c_xI[:, I_start:I_end])
                self.comm.sum(c_xI)
        else:
            c_xI = self._get_c_xI_buf(nx)
            c_xI_view = c_xI.reshape(xshape + (self.nI,))
            if self.comm.size != 1:
                c_xI[:] = 0.0
            for a, I1, I2 in self.my_indices:
                c_xI_view[..., I1:I2] = c_axi[a] * self.eikR_a[a].conj()
            if self.comm.size != 1:
                self.comm.sum(c_xI)

        if (nx == 1 and False not in self._f_GI_cache and
                (self.xp is np or cupy_is_fake) and
                self.emiGR_Ga is None and
                self._can_use_separable_phase() and
                pwlfc_add_sep_1 is not None and
                a_xG.flags.c_contiguous):
            self._ensure_separable_phases()
            p0, p1, p2 = self._sep_phase_c
            i0, i1, i2 = self._sep_idx_c
            pwlfc_add_sep_1(
                _raw_np(self.f_Gs),
                _raw_np(p0), _raw_np(p1), _raw_np(p2),
                _raw_np(i0), _raw_np(i1), _raw_np(i2),
                _raw_np(self.Y_GL), _raw_np(self.l_s),
                _raw_np(self.a_J), _raw_np(self.s_J),
                _raw_np(c_xI.ravel()), 1.0 / self.pw.dv, 0,
                _raw_np(a_xG.ravel()))
            return

        a_xG = a_xG.reshape((nx, a_xG.shape[-1])).view(self.dtype)

        for G1, G2 in self.block():
            f_GI = self._expand_buffered(G1, G2, cc=False)

            if self.real:
                # f_IG = f_IG.view(float)
                G1 *= 2
                G2 *= 2

            with tracectx('gemm'):
                if self.xp is np:
                    _cpu_mmm(1.0 / self.pw.dv, c_xI, 'N', f_GI, 'T',
                             1.0, a_xG[:, G1:G2])
                else:
                    _xp_gemm('N', 'T',
                             c_xI, f_GI, a_xG[:, G1:G2],
                             1.0 / self.pw.dv, 1.0)

    def _add_atom_blocked(self, a_xG, c_axi, nx: int,
                          win_max: int | None = None) -> None:
        xp = self.xp
        if isinstance(c_axi, float):
            assert a_xG.ndim == 1
        if win_max is None:
            win_max = self._atom_window_max_bytes()
        tiles = self._get_atom_tiles(self._tile_cap_nI(win_max=win_max))
        if not tiles:
            return
        max_tile_nI = max(t.nI_tile for t in tiles)
        itemsize = np.dtype(self.dtype).itemsize
        win_nx = max(1, min(nx, win_max // max(
            1, max_tile_nI * itemsize)))
        c_buf = xp.empty(win_nx * max_tile_nI, dtype=self.dtype)

        use_sep_1 = (
            nx == 1 and (xp is np or cupy_is_fake) and
            self.emiGR_Ga is None and self._can_use_separable_phase() and
            pwlfc_add_sep_1 is not None and
            a_xG.flags.c_contiguous)
        if use_sep_1:
            self._ensure_separable_indices()
            i0, i1, i2 = self._sep_idx_c
            a_flat_np = _raw_np(a_xG.ravel())
            f_buf = None
        else:
            fdtype = (as_real_dtype(self.dtype) if self.real
                      else as_complex_dtype(self.dtype))
            max_nG = max(1, self.blocksize or self.pw.maxmysize)
            max_nrows = max_nG * (2 if self.real else 1)
            f_buf = xp.empty(max_nrows * max_tile_nI, dtype=fdtype)

        a_2d = a_xG.reshape((nx, a_xG.shape[-1])).view(self.dtype)
        is_scalar = isinstance(c_axi, (float, int, np.number))
        c_flat = (None if is_scalar else
                  {a: xp.asarray(c_axi[a]).reshape((nx, -1))
                   for a, _, _ in self.my_indices})

        for tile in tiles:
            nI_t = tile.nI_tile
            for x1 in range(0, nx, win_nx):
                x2 = min(x1 + win_nx, nx)
                wnx = x2 - x1
                c_wI = c_buf[:wnx * nI_t].reshape((wnx, nI_t))
                if is_scalar:
                    c_wI[:] = c_axi
                else:
                    if self.comm.rank == tile.owner_rank:
                        for a, tI1, tI2 in tile.local_indices:
                            c_wI[:, tI1:tI2] = (
                                c_flat[a][x1:x2] * self.eikR_a[a].conj())
                    if self.comm.size > 1:
                        self.comm.broadcast(c_wI, tile.owner_rank)

                if use_sep_1:
                    p0, p1, p2 = self._ensure_tile_sep_phase(tile)
                    pwlfc_add_sep_1(
                        _raw_np(self.f_Gs), p0, p1, p2,
                        _raw_np(i0), _raw_np(i1), _raw_np(i2),
                        _raw_np(self.Y_GL), _raw_np(self.l_s),
                        _raw_np(tile.a_J), _raw_np(tile.s_J),
                        _raw_np(c_wI.ravel()), 1.0 / self.pw.dv, 0,
                        a_flat_np)
                    continue

                a_wG = a_2d[x1:x2]
                for G1, G2 in self.block():
                    nG_blk = G2 - G1
                    if nG_blk == 0:
                        continue
                    nrows = (2 * nG_blk) if self.real else nG_blk
                    f_GI = f_buf[:nrows * nI_t].reshape((nrows, nI_t))
                    self._expand_tile(tile, G1, G2, False, f_GI)
                    g1 = (2 * G1) if self.real else G1
                    g2 = (2 * G2) if self.real else G2
                    with tracectx('gemm'):
                        if xp is np:
                            _cpu_mmm(1.0 / self.pw.dv, c_wI, 'N', f_GI, 'T',
                                     1.0, a_wG[:, g1:g2])
                        else:
                            _xp_gemm('N', 'T', c_wI, f_GI, a_wG[:, g1:g2],
                                     1.0 / self.pw.dv, 1.0)

    @trace
    def integrate(self, a_xG, c_axi=None, q=-1, add_to=False):
        xp = self.xp
        if self.nI == 0:
            return c_axi
        xshape = a_xG.shape[:-1]
        nx = prod(xshape)
        if c_axi is None:
            c_axi = self.dict(xshape)
        if nx == 0:
            return c_axi
        win_max = self._synced_window_max_bytes()
        if self._use_atom_blocking(nx, win_max=win_max):
            return self._integrate_atom_blocked(
                a_xG, c_axi, add_to, xshape, nx, win_max=win_max)

        matching = self._is_matching_atom_arrays(c_axi, xshape)
        direct_real = matching and self.comm.size == 1 and self.real
        nG_local = self.Y_GL.shape[0]
        if direct_real:
            if nG_local == 0:
                if not add_to:
                    c_axi.data[:] = 0.0
                return c_axi
            b_xI = c_axi.data.reshape((nx, self.nI))
            x = 1.0 if add_to else 0.0
        else:
            b_xI = self._get_c_xI_buf(nx)
            if nG_local == 0:
                b_xI[:] = 0.0
            x = 0.0

        cc_int = not self.real
        if (nx == 1 and cc_int not in self._f_GI_cache and
                (xp is np or cupy_is_fake) and
                self.emiGR_Ga is None and
                self._can_use_separable_phase() and
                pwlfc_integrate_sep_1 is not None and
                a_xG.flags.c_contiguous):
            self._ensure_separable_phases()
            p0, p1, p2 = self._sep_phase_c
            i0, i1, i2 = self._sep_idx_c
            pwlfc_integrate_sep_1(
                _raw_np(self.f_Gs),
                _raw_np(p0), _raw_np(p1), _raw_np(p2),
                _raw_np(i0), _raw_np(i1), _raw_np(i2),
                _raw_np(self.Y_GL), _raw_np(self.l_s),
                _raw_np(self.a_J), _raw_np(self.s_J),
                _raw_np(a_xG.ravel()),
                int(self.real), int(cc_int),
                int(self.comm.rank == 0),
                int(direct_real and add_to),
                _raw_np(b_xI.ravel()))
            if direct_real:
                return c_axi
        else:
            a_xG = a_xG.reshape((nx, a_xG.shape[-1]))

            alpha = 1.0
            if self.real:
                alpha *= 2
                a_xG = a_xG.view(self.dtype)

            for G1, G2 in self.block():
                if G2 <= G1:
                    continue
                f_GI = self._expand_buffered(G1, G2, cc=cc_int)
                saved_row0 = None
                if self.real:
                    if G1 == 0 and G2 > 0 and self.comm.rank == 0:
                        if False in self._f_GI_cache:
                            saved_row0 = f_GI[0].copy()
                        f_GI[0] *= 0.5
                    G1 *= 2
                    G2 *= 2
                try:
                    if xp is np:
                        _cpu_mmm(alpha, a_xG[:, G1:G2], 'N',
                                 f_GI, 'N', x, b_xI)
                    else:
                        _xp_gemm('N', 'N',
                                 a_xG[:, G1:G2], f_GI, b_xI,
                                 alpha, x)
                finally:
                    if saved_row0 is not None:
                        f_GI[0] = saved_row0
                x = 1.0

            if direct_real:
                return c_axi

        self.comm.sum(b_xI)
        with tracectx('Displace integrals', gpu=True):
            if matching:
                assert self._my_I_range is not None
                I_start, I_end = self._my_I_range
                c_data = c_axi.data.reshape((nx, I_end - I_start))
                b_sub = b_xI[:, I_start:I_end]
                if self.real:
                    if add_to:
                        c_data += b_sub
                    else:
                        c_data[:] = b_sub
                else:
                    eikR_I = self._get_my_eikR_I(conj=False)
                    if add_to:
                        c_data += b_sub * eikR_I
                    else:
                        xp.multiply(b_sub, eikR_I, c_data)
            else:
                c_xI = b_xI.reshape(xshape + (self.nI,))
                if add_to:
                    for a, I1, I2 in self.my_indices:
                        c_axi[a] += self.eikR_a[a] * c_xI[..., I1:I2]
                else:
                    for a, I1, I2 in self.my_indices:
                        c_axi[a][:] = self.eikR_a[a] * c_xI[..., I1:I2]

        return c_axi

    def _integrate_atom_blocked(self, a_xG, c_axi, add_to: bool,
                                xshape: tuple[int, ...], nx: int,
                                win_max: int | None = None):
        xp = self.xp
        if win_max is None:
            win_max = self._atom_window_max_bytes()
        tiles = self._get_atom_tiles(self._tile_cap_nI(win_max=win_max))
        if not tiles:
            return c_axi
        max_tile_nI = max(t.nI_tile for t in tiles)
        itemsize = np.dtype(self.dtype).itemsize
        win_nx = max(1, min(nx, win_max // max(
            1, max_tile_nI * itemsize)))
        b_buf = xp.empty(win_nx * max_tile_nI, dtype=self.dtype)

        cc_int = not self.real
        use_sep_1 = (
            nx == 1 and (xp is np or cupy_is_fake) and
            self.emiGR_Ga is None and self._can_use_separable_phase() and
            pwlfc_integrate_sep_1 is not None and
            a_xG.flags.c_contiguous)
        if use_sep_1:
            self._ensure_separable_indices()
            i0, i1, i2 = self._sep_idx_c
            a_flat_np = _raw_np(a_xG.ravel())
            f_buf = None
        else:
            fdtype = (as_real_dtype(self.dtype) if self.real
                      else as_complex_dtype(self.dtype))
            max_nG = max(1, self.blocksize or self.pw.maxmysize)
            max_nrows = max_nG * (2 if self.real else 1)
            f_buf = xp.empty(max_nrows * max_tile_nI, dtype=fdtype)

        a_2d = a_xG.reshape((nx, a_xG.shape[-1]))
        alpha = 2.0 if self.real else 1.0
        if self.real:
            a_2d = a_2d.view(self.dtype)

        for tile in tiles:
            nI_t = tile.nI_tile
            for x1 in range(0, nx, win_nx):
                x2 = min(x1 + win_nx, nx)
                wnx = x2 - x1
                b_wI = b_buf[:wnx * nI_t].reshape((wnx, nI_t))
                if use_sep_1:
                    p0, p1, p2 = self._ensure_tile_sep_phase(tile)
                    pwlfc_integrate_sep_1(
                        _raw_np(self.f_Gs), p0, p1, p2,
                        _raw_np(i0), _raw_np(i1), _raw_np(i2),
                        _raw_np(self.Y_GL), _raw_np(self.l_s),
                        _raw_np(tile.a_J), _raw_np(tile.s_J),
                        a_flat_np, int(self.real), int(cc_int),
                        int(self.comm.rank == 0), 0,
                        _raw_np(b_wI.ravel()))
                else:
                    a_wG = a_2d[x1:x2]
                    beta = 0.0
                    for G1, G2 in self.block():
                        nG_blk = G2 - G1
                        if nG_blk == 0:
                            continue
                        nrows = (2 * nG_blk) if self.real else nG_blk
                        f_GI = f_buf[:nrows * nI_t].reshape((nrows, nI_t))
                        self._expand_tile(tile, G1, G2, cc_int, f_GI)
                        if self.real and G1 == 0 and self.comm.rank == 0:
                            f_GI[0] *= 0.5
                        g1 = (2 * G1) if self.real else G1
                        g2 = (2 * G2) if self.real else G2
                        if xp is np:
                            _cpu_mmm(alpha, a_wG[:, g1:g2], 'N', f_GI, 'N',
                                     beta, b_wI)
                        else:
                            _xp_gemm('N', 'N', a_wG[:, g1:g2], f_GI, b_wI,
                                     alpha, beta)
                        beta = 1.0
                    if beta == 0.0:
                        b_wI[:] = 0.0

                if self.comm.size > 1:
                    self.comm.sum(b_wI, root=tile.owner_rank)

                if self.comm.rank == tile.owner_rank:
                    with tracectx('Displace integrals', gpu=True):
                        if win_nx == nx:
                            c_xI_t = b_wI.reshape(xshape + (nI_t,))
                            if add_to:
                                for a, tI1, tI2 in tile.local_indices:
                                    c_axi[a] += (self.eikR_a[a] *
                                                 c_xI_t[..., tI1:tI2])
                            else:
                                for a, tI1, tI2 in tile.local_indices:
                                    c_axi[a][:] = (self.eikR_a[a] *
                                                   c_xI_t[..., tI1:tI2])
                        else:
                            for a, tI1, tI2 in tile.local_indices:
                                dst = c_axi[a].reshape((nx, -1))
                                val = self.eikR_a[a] * b_wI[:, tI1:tI2]
                                if add_to:
                                    dst[x1:x2] += val
                                else:
                                    dst[x1:x2] = val
        return c_axi

    @trace
    def derivative(self, a_xG, c_axiv=None, q=-1):
        xp = self.xp
        xshape = a_xG.shape[:-1]
        nx = prod(xshape)
        if c_axiv is None:
            c_axiv = self.dict(xshape, derivative=True)
        if nx == 0:
            return c_axiv
        if self.nI == 0:
            return c_axiv
        win_max = self._synced_window_max_bytes()
        if self._use_atom_blocking(nx, win_max=win_max):
            return self._derivative_atom_blocked(
                a_xG, c_axiv, xshape, nx, win_max=win_max)

        b_vxI = self._get_c_xI_buf(3 * nx)
        if self.Y_GL.shape[0] == 0:
            b_vxI[:] = 0.0
        a_xG = a_xG.reshape((nx, a_xG.shape[-1])).view(self.dtype)

        alpha = 1.0
        x = 0.0
        for G1, G2 in self.block():
            nG_blk = G2 - G1
            if nG_blk == 0:
                continue
            f_GI = self._expand_buffered(G1, G2, cc=True)
            a_vxG = self._prepare_deriv_a(a_xG, G1, G2, nx)
            scale = (2 * alpha) if self.real else (-alpha)
            if xp is np:
                _cpu_mmm(scale, a_vxG, 'N', f_GI, 'N', x, b_vxI)
            else:
                _xp_gemm('N', 'N', a_vxG, f_GI, b_vxI, scale, x)
            x = 1.0

        self.comm.sum(b_vxI)
        c_vxI = b_vxI.reshape((3,) + xshape + (self.nI,))

        for v in range(3):
            if self.real:
                for a, I1, I2 in self.my_indices:
                    c_axiv[a][..., v] = c_vxI[v, ..., I1:I2]
            else:
                for a, I1, I2 in self.my_indices:
                    c_axiv[a][..., v] = (1.0j * self.eikR_a[a] *
                                         c_vxI[v, ..., I1:I2])

        return c_axiv

    def _derivative_atom_blocked(self, a_xG, c_axiv,
                                 xshape: tuple[int, ...], nx: int,
                                 win_max: int | None = None):
        xp = self.xp
        if win_max is None:
            win_max = self._atom_window_max_bytes()
        tiles = self._get_atom_tiles(self._tile_cap_nI(win_max=win_max))
        if not tiles:
            return c_axiv
        max_tile_nI = max(t.nI_tile for t in tiles)
        itemsize = np.dtype(self.dtype).itemsize
        win_nx = max(1, min(nx, win_max // max(
            1, 3 * max_tile_nI * itemsize)))
        b_buf = xp.empty(3 * win_nx * max_tile_nI, dtype=self.dtype)

        fdtype = (as_real_dtype(self.dtype) if self.real
                  else as_complex_dtype(self.dtype))
        max_nG = max(1, self.blocksize or self.pw.maxmysize)
        max_nrows = max_nG * (2 if self.real else 1)
        f_buf = xp.empty(max_nrows * max_tile_nI, dtype=fdtype)

        a_2d = a_xG.reshape((nx, a_xG.shape[-1])).view(self.dtype)
        scale = 2.0 if self.real else -1.0
        nG_total = self.Y_GL.shape[0]
        single_block = (self.blocksize is None) and (nG_total > 0)

        for x1 in range(0, nx, win_nx):
            x2 = min(x1 + win_nx, nx)
            wnx = x2 - x1
            a_wG = a_2d[x1:x2]
            if single_block:
                cached_a_vxG = self._prepare_deriv_a(a_wG, 0, nG_total, wnx)
                for tile in tiles:
                    nI_t = tile.nI_tile
                    b_vxI = b_buf[:3 * wnx * nI_t].reshape((3 * wnx, nI_t))
                    nrows = (2 * nG_total) if self.real else nG_total
                    f_GI = f_buf[:nrows * nI_t].reshape((nrows, nI_t))
                    self._expand_tile(tile, 0, nG_total, True, f_GI)
                    if xp is np:
                        _cpu_mmm(scale, cached_a_vxG, 'N', f_GI, 'N',
                                 0.0, b_vxI)
                    else:
                        _xp_gemm('N', 'N', cached_a_vxG, f_GI, b_vxI,
                                 scale, 0.0)
                    if self.comm.size > 1:
                        self.comm.sum(b_vxI, root=tile.owner_rank)
                    if self.comm.rank == tile.owner_rank:
                        self._scatter_deriv_tile(
                            b_vxI, tile, c_axiv, xshape, nx, x1, x2, wnx,
                            win_nx)
                continue

            # Group tiles under win_max so each G-block's _prepare_deriv_a
            # is computed once and reused across all tiles in the group,
            # while preserving exact tile-order MPI reductions.
            max_group_nI = max(
                max_tile_nI,
                win_max // max(1, 3 * wnx * itemsize))
            tile_groups: list[list[_AtomTile]] = []
            cur_group: list[_AtomTile] = []
            cur_nI = 0
            for tile in tiles:
                if cur_group and cur_nI + tile.nI_tile > max_group_nI:
                    tile_groups.append(cur_group)
                    cur_group = [tile]
                    cur_nI = tile.nI_tile
                else:
                    cur_group.append(tile)
                    cur_nI += tile.nI_tile
            if cur_group:
                tile_groups.append(cur_group)

            max_grp_elems = max(
                sum(3 * wnx * t.nI_tile for t in grp) for grp in tile_groups)
            if b_buf.size < max_grp_elems:
                b_buf = xp.empty(max_grp_elems, dtype=self.dtype)

            for grp in tile_groups:
                grp_views = []
                off = 0
                for tile in grp:
                    cnt = 3 * wnx * tile.nI_tile
                    grp_views.append(
                        (tile, b_buf[off:off + cnt].reshape(
                            (3 * wnx, tile.nI_tile))))
                    off += cnt
                beta = 0.0
                for G1, G2 in self.block():
                    nG_blk = G2 - G1
                    if nG_blk == 0:
                        continue
                    a_vxG = self._prepare_deriv_a(a_wG, G1, G2, wnx)
                    nrows = (2 * nG_blk) if self.real else nG_blk
                    for tile, b_vxI in grp_views:
                        nI_t = tile.nI_tile
                        f_GI = f_buf[:nrows * nI_t].reshape((nrows, nI_t))
                        self._expand_tile(tile, G1, G2, True, f_GI)
                        if xp is np:
                            _cpu_mmm(scale, a_vxG, 'N', f_GI, 'N',
                                     beta, b_vxI)
                        else:
                            _xp_gemm('N', 'N', a_vxG, f_GI, b_vxI,
                                     scale, beta)
                    beta = 1.0
                for tile, b_vxI in grp_views:
                    if beta == 0.0:
                        b_vxI[:] = 0.0
                    if self.comm.size > 1:
                        self.comm.sum(b_vxI, root=tile.owner_rank)
                    if self.comm.rank == tile.owner_rank:
                        self._scatter_deriv_tile(
                            b_vxI, tile, c_axiv, xshape, nx, x1, x2, wnx,
                            win_nx)
        return c_axiv

    def _scatter_deriv_tile(self, b_vxI, tile: _AtomTile, c_axiv,
                            xshape: tuple[int, ...], nx: int,
                            x1: int, x2: int, wnx: int, win_nx: int) -> None:
        nI_t = tile.nI_tile
        if win_nx == nx:
            c_vxI_t = b_vxI.reshape((3,) + xshape + (nI_t,))
            for v in range(3):
                if self.real:
                    for a, tI1, tI2 in tile.local_indices:
                        c_axiv[a][..., v] = c_vxI_t[v, ..., tI1:tI2]
                else:
                    for a, tI1, tI2 in tile.local_indices:
                        c_axiv[a][..., v] = (
                            1.0j * self.eikR_a[a] * c_vxI_t[v, ..., tI1:tI2])
        else:
            b_3d = b_vxI.reshape((3, wnx, nI_t))
            for v in range(3):
                for a, tI1, tI2 in tile.local_indices:
                    dst = c_axiv[a][..., v].reshape((nx, -1))
                    val = b_3d[v, :, tI1:tI2]
                    if not self.real:
                        val = 1.0j * self.eikR_a[a] * val
                    dst[x1:x2] = val

    @trace
    def stress_tensor_contribution(self, a_xG, c_axi=1.0):
        xp = self.xp
        orig_shape = a_xG.shape[:-1]
        nx = prod(orig_shape)
        if nx == 0 or self.nI == 0:
            return xp.zeros((3, 3))

        cache = {}
        things = []
        things_by_atom: list[list[tuple[int, int, int, object, object]]] = [
            [] for _ in range(len(self.spline_aj))]
        I1 = 0
        lmax = 0
        G_G = (2 * self.pw.ekin_G)**0.5
        denom_G = np.where(G_G < 1e-10, 1.0, G_G)
        for a, spline_j in enumerate(self.spline_aj):
            tI1 = 0
            for spline in spline_j:
                if spline not in cache:
                    s = _cached_rescaled_ffbt(spline)
                    f_G, dfdGoG_G = _eval_spline_value_and_df_over_g(
                        s, G_G, denom_G)
                    f_G = xp.asarray(f_G)
                    dfdGoG_G = xp.asarray(dfdGoG_G)
                    cache[spline] = (f_G, dfdGoG_G)
                else:
                    f_G, dfdGoG_G = cache[spline]
                l = spline.l
                lmax = max(l, lmax)
                nm = 2 * l + 1
                I2 = I1 + nm
                things.append((a, l, I1, I2, f_G, dfdGoG_G))
                things_by_atom[a].append((l, tI1, tI1 + nm, f_G, dfdGoG_G))
                I1 = I2
                tI1 += nm

        if isinstance(c_axi, float):
            c_axi = {a: c_axi for a in range(len(self.pos_av))}

        win_max = self._synced_window_max_bytes()
        if self._use_atom_blocking(nx, stress=True, win_max=win_max):
            return self._stress_atom_blocked(
                a_xG, c_axi, things_by_atom, lmax, orig_shape, nx,
                win_max=win_max)

        G0_Gv = self.pw.G_plus_k_Gv
        real_dtype = as_real_dtype(self.dtype)
        complex_dtype = as_complex_dtype(self.dtype)
        Y_LG = self.Y_GL.T

        b1_sxI = xp.zeros((6 * nx, self.nI), dtype=self.pw.dtype)
        b2_vxvI = xp.zeros((3 * nx, 3 * self.nI), dtype=self.pw.dtype)

        max_nG = self.blocksize or self.Y_GL.shape[0]
        f1_buf = xp.empty(self.nI * max_nG, dtype=complex_dtype)
        f2_buf = xp.empty(3 * self.nI * max_nG, dtype=complex_dtype)
        a_buf_dtype = real_dtype if self.real else complex_dtype
        a1_buf = xp.empty(6 * nx * max_nG * (2 if self.real else 1),
                          dtype=a_buf_dtype)
        a2_buf = a1_buf[:3 * nx * max_nG * (2 if self.real else 1)]

        pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        GG_buf = xp.empty(6 * max_nG, dtype=real_dtype)

        beta = 0.0
        for G1, G2 in self.block():
            nG_blk = G2 - G1
            if nG_blk == 0:
                continue
            G_Gv_np = G0_Gv[G1:G2]
            Z_vLG = xp.array(
                np.array([nablarlYL(L, G_Gv_np.T)
                          for L in range((lmax + 1)**2)]).transpose(1, 0, 2))
            G_Gv = self.G_plus_k_Gv[G1:G2]
            G_vG = xp.ascontiguousarray(G_Gv.T)
            if (xp is np and self.emiGR_Ga is None and
                    self._can_use_separable_phase()):
                sep_ctx = self._acquire_sep_scratch(nG_blk, len(self.pos_av))
            else:
                sep_ctx = contextlib.nullcontext((None, None))
            with sep_ctx as (emi_buf, tmp_buf):
                if emi_buf is not None:
                    emiGR_Ga = self._eval_emiGR(
                        G1, G2, out=emi_buf, tmp=tmp_buf)
                else:
                    emiGR_Ga = self._eval_emiGR(G1, G2)

                f1_IG = f1_buf[:self.nI * nG_blk].reshape((self.nI, nG_blk))
                f2_vIG = f2_buf[:3 * self.nI * nG_blk].reshape(
                    (3, self.nI, nG_blk))
                for a, l, I1, I2, f_G, dfdGoG_G in things:
                    L1 = l**2
                    L2 = (l + 1)**2
                    emiGR_l = emiGR_Ga[:, a] * (-1.0j)**l
                    f1_IG[I1:I2] = (
                        (emiGR_l * dfdGoG_G[G1:G2]) * Y_LG[L1:L2, G1:G2])
                    f2_vIG[:, I1:I2] = (
                        (emiGR_l * f_G[G1:G2]) * Z_vLG[:, L1:L2])

            GG_sG = GG_buf[:6 * nG_blk].reshape((6, nG_blk))
            for idx, (v1, v2) in enumerate(pairs):
                GG_sG[idx] = G_vG[v1] * G_vG[v2]
            aa_xG = a_xG[..., G1:G2].reshape((nx, nG_blk))
            if self.real:
                alpha = 2.0
                if G1 == 0 and self.pw.comm.rank == 0:
                    f1_IG[:, 0] *= 0.5
                    f2_vIG[:, :, 0] *= 0.5
                a_xGz = xp.ascontiguousarray(aa_xG).view(real_dtype).reshape(
                    (nx, nG_blk, 2))
                a1_view = a1_buf[:6 * nx * 2 * nG_blk].reshape(
                    (6, nx, nG_blk, 2))
                a1_view[:] = a_xGz[None, :, :, :] * GG_sG[:, None, :, None]
                a1_mat = a1_view.reshape((6 * nx, 2 * nG_blk))
                f1_mat = f1_IG.view(real_dtype)
                if xp is np:
                    mmm(alpha, a1_mat, 'N', f1_mat, 'C', beta, b1_sxI)
                else:
                    gpu_gemm('N', 'H', a1_mat, f1_mat, b1_sxI, alpha, beta)
                a2_view = a2_buf[:3 * nx * 2 * nG_blk].reshape(
                    (3, nx, nG_blk, 2))
                a2_view[:] = a_xGz[None, :, :, :] * G_vG[:, None, :, None]
                a2_mat = a2_view.reshape((3 * nx, 2 * nG_blk))
                f2_mat = f2_vIG.reshape((3 * self.nI, nG_blk)).view(real_dtype)
                if xp is np:
                    mmm(alpha, a2_mat, 'N', f2_mat, 'C', beta, b2_vxvI)
                else:
                    gpu_gemm('N', 'H', a2_mat, f2_mat, b2_vxvI, alpha, beta)
            else:
                alpha = 1.0
                a1_view = a1_buf[:6 * nx * nG_blk].reshape((6, nx, nG_blk))
                a1_view[:] = aa_xG[None, :, :] * GG_sG[:, None, :]
                a1_mat = a1_view.reshape((6 * nx, nG_blk))
                if xp is np:
                    mmm(alpha, a1_mat, 'N', f1_IG, 'C', beta, b1_sxI)
                else:
                    gpu_gemm('N', 'H', a1_mat, f1_IG, b1_sxI, alpha, beta)
                a2_view = a2_buf[:3 * nx * nG_blk].reshape((3, nx, nG_blk))
                a2_view[:] = aa_xG[None, :, :] * G_vG[:, None, :]
                a2_mat = a2_view.reshape((3 * nx, nG_blk))
                f2_mat = f2_vIG.reshape((3 * self.nI, nG_blk))
                if xp is np:
                    mmm(alpha, a2_mat, 'N', f2_mat, 'C', beta, b2_vxvI)
                else:
                    gpu_gemm('N', 'H', a2_mat, f2_mat, b2_vxvI, alpha, beta)
            beta = 1.0

        self.comm.sum(b1_sxI)
        self.comm.sum(b2_vxvI)

        b1 = b1_sxI.reshape((6,) + orig_shape + (self.nI,))
        b2 = (xp.moveaxis(b2_vxvI.reshape((3, nx, 3, self.nI)), 2, 1)
              .reshape((3, 3) + orig_shape + (self.nI,)))

        s1 = xp.zeros(6)
        s2 = xp.zeros((3, 3))
        for a, I1, I2 in self.my_indices:
            ca = c_axi[a]
            eikR = self.eikR_a[a]
            s1 -= (eikR * (b1[..., I1:I2] * ca).reshape((6, -1)).sum(1)).real
            s2 -= (eikR *
                   (b2[..., I1:I2] * ca).reshape((3, 3, -1)).sum(2)).real

        stress_vv = s2
        for idx, (v1, v2) in enumerate(pairs):
            stress_vv[v1, v2] += s1[idx]
            if v1 != v2:
                stress_vv[v2, v1] += s1[idx]
        return stress_vv

    def _stress_atom_blocked(self, a_xG, c_axi, things_by_atom, lmax: int,
                             orig_shape: tuple[int, ...], nx: int,
                             win_max: int | None = None):
        xp = self.xp
        if win_max is None:
            win_max = self._atom_window_max_bytes()
        tiles = self._get_atom_tiles(
            self._tile_cap_nI(stress=True, win_max=win_max))
        if not tiles:
            return xp.zeros((3, 3))

        max_tile_nI = max(t.nI_tile for t in tiles)
        itemsize = np.dtype(self.pw.dtype).itemsize
        max_nG = max(1, self.blocksize or self.pw.maxmysize)
        win_nx = max(1, min(nx, win_max // max(
            1, 15 * max_tile_nI * itemsize)))
        win_nx = min(
            win_nx,
            max(1, win_max // max(
                1, 6 * max_nG * np.dtype(
                    as_complex_dtype(self.dtype)).itemsize)))

        G0_Gv = self.pw.G_plus_k_Gv
        real_dtype = as_real_dtype(self.dtype)
        complex_dtype = as_complex_dtype(self.dtype)
        Y_LG = self.Y_GL.T

        b_reduce_buf = xp.empty(15 * win_nx * max_tile_nI, dtype=self.pw.dtype)
        f1_buf = xp.empty(max_tile_nI * max_nG, dtype=complex_dtype)
        f2_buf = xp.empty(3 * max_tile_nI * max_nG, dtype=complex_dtype)
        a_buf_dtype = real_dtype if self.real else complex_dtype
        a1_buf = xp.empty(6 * win_nx * max_nG * (2 if self.real else 1),
                          dtype=a_buf_dtype)
        a2_buf = a1_buf[:3 * win_nx * max_nG * (2 if self.real else 1)]
        pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
        GG_buf = xp.empty(6 * max_nG, dtype=real_dtype)

        # Precompute Z_vLG per G-block when bounded (<= 32 MiB) to avoid
        # repeating spherical harmonic derivatives across atom tiles.
        z_cache: dict[tuple[int, int], object] = {}
        z_bytes = 0
        for G1, G2 in self.block():
            nG_blk = G2 - G1
            if nG_blk == 0:
                continue
            need_z = 3 * (lmax + 1)**2 * nG_blk * 8
            if z_bytes + need_z <= win_max:
                G_Gv_np = G0_Gv[G1:G2]
                z_cache[(G1, G2)] = xp.array(
                    np.array([nablarlYL(L, G_Gv_np.T)
                              for L in range((lmax + 1)**2)]).transpose(
                                  1, 0, 2))
                z_bytes += need_z

        s1 = xp.zeros(6)
        s2 = xp.zeros((3, 3))
        a_2d = a_xG.reshape((nx, a_xG.shape[-1]))

        for x1 in range(0, nx, win_nx):
            x2 = min(x1 + win_nx, nx)
            wnx = x2 - x1
            for tile in tiles:
                nI_t = tile.nI_tile
                n1 = 6 * wnx * nI_t
                n2 = 9 * wnx * nI_t
                b_flat = b_reduce_buf[:n1 + n2]
                b1_sxI = b_flat[:n1].reshape((6 * wnx, nI_t))
                b2_vxvI = b_flat[n1:].reshape((3 * wnx, 3 * nI_t))

                beta = 0.0
                for G1, G2 in self.block():
                    nG_blk = G2 - G1
                    if nG_blk == 0:
                        continue
                    Z_vLG = z_cache.get((G1, G2))
                    if Z_vLG is None:
                        G_Gv_np = G0_Gv[G1:G2]
                        Z_vLG = xp.array(
                            np.array([
                                nablarlYL(L, G_Gv_np.T)
                                for L in range((lmax + 1)**2)
                            ]).transpose(1, 0, 2))
                    G_Gv = self.G_plus_k_Gv[G1:G2]
                    G_vG = xp.ascontiguousarray(G_Gv.T)
                    if (xp is np and self.emiGR_Ga is None and
                            self._can_use_separable_phase()):
                        p_tile = self._ensure_tile_sep_phase(tile)
                        sep_ctx = self._acquire_sep_scratch(
                            nG_blk, len(tile.atom_indices))
                    else:
                        p_tile = None
                        sep_ctx = contextlib.nullcontext((None, None))
                    with sep_ctx as (emi_buf, tmp_buf):
                        if emi_buf is not None:
                            emiGR_Ga = self._eval_emiGR(
                                G1, G2, sep_phase_c=p_tile,
                                out=emi_buf, tmp=tmp_buf)
                        else:
                            atom_idx = (tile.atom_indices
                                        if self.emiGR_Ga is not None
                                        else tile.atom_indices_xp)
                            emiGR_Ga = self._eval_emiGR(G1, G2, atom_idx)

                        f1_IG = f1_buf[:nI_t * nG_blk].reshape((nI_t, nG_blk))
                        f2_vIG = f2_buf[:3 * nI_t * nG_blk].reshape(
                            (3, nI_t, nG_blk))
                        for loc_a, (a_glob, tI1, _tI2) in enumerate(
                                tile.local_indices):
                            emi_a = emiGR_Ga[:, loc_a]
                            for l, rel1, rel2, f_G, dfdGoG_G in (
                                    things_by_atom[a_glob]):
                                L1 = l**2
                                L2 = (l + 1)**2
                                emiGR_l = emi_a * (-1.0j)**l
                                c1 = tI1 + rel1
                                c2 = tI1 + rel2
                                f1_IG[c1:c2] = (
                                    (emiGR_l * dfdGoG_G[G1:G2]) *
                                    Y_LG[L1:L2, G1:G2])
                                f2_vIG[:, c1:c2] = (
                                    (emiGR_l * f_G[G1:G2]) * Z_vLG[:, L1:L2])

                    GG_sG = GG_buf[:6 * nG_blk].reshape((6, nG_blk))
                    for idx, (v1, v2) in enumerate(pairs):
                        GG_sG[idx] = G_vG[v1] * G_vG[v2]
                    aa_xG = a_2d[x1:x2, G1:G2]
                    if self.real:
                        alpha = 2.0
                        if G1 == 0 and self.pw.comm.rank == 0:
                            f1_IG[:, 0] *= 0.5
                            f2_vIG[:, :, 0] *= 0.5
                        a_xGz = xp.ascontiguousarray(aa_xG).view(
                            real_dtype).reshape((wnx, nG_blk, 2))
                        a1_view = a1_buf[:6 * wnx * 2 * nG_blk].reshape(
                            (6, wnx, nG_blk, 2))
                        a1_view[:] = (
                            a_xGz[None, :, :, :] * GG_sG[:, None, :, None])
                        a1_mat = a1_view.reshape((6 * wnx, 2 * nG_blk))
                        f1_mat = f1_IG.view(real_dtype)
                        if xp is np:
                            mmm(alpha, a1_mat, 'N', f1_mat, 'C', beta, b1_sxI)
                        else:
                            gpu_gemm('N', 'H', a1_mat, f1_mat, b1_sxI,
                                     alpha, beta)
                        a2_view = a2_buf[:3 * wnx * 2 * nG_blk].reshape(
                            (3, wnx, nG_blk, 2))
                        a2_view[:] = (
                            a_xGz[None, :, :, :] * G_vG[:, None, :, None])
                        a2_mat = a2_view.reshape((3 * wnx, 2 * nG_blk))
                        f2_mat = f2_vIG.reshape(
                            (3 * nI_t, nG_blk)).view(real_dtype)
                        if xp is np:
                            mmm(alpha, a2_mat, 'N', f2_mat, 'C', beta, b2_vxvI)
                        else:
                            gpu_gemm('N', 'H', a2_mat, f2_mat, b2_vxvI,
                                     alpha, beta)
                    else:
                        alpha = 1.0
                        a1_view = a1_buf[:6 * wnx * nG_blk].reshape(
                            (6, wnx, nG_blk))
                        a1_view[:] = aa_xG[None, :, :] * GG_sG[:, None, :]
                        a1_mat = a1_view.reshape((6 * wnx, nG_blk))
                        if xp is np:
                            mmm(alpha, a1_mat, 'N', f1_IG, 'C', beta, b1_sxI)
                        else:
                            gpu_gemm('N', 'H', a1_mat, f1_IG, b1_sxI,
                                     alpha, beta)
                        a2_view = a2_buf[:3 * wnx * nG_blk].reshape(
                            (3, wnx, nG_blk))
                        a2_view[:] = aa_xG[None, :, :] * G_vG[:, None, :]
                        a2_mat = a2_view.reshape((3 * wnx, nG_blk))
                        f2_mat = f2_vIG.reshape((3 * nI_t, nG_blk))
                        if xp is np:
                            mmm(alpha, a2_mat, 'N', f2_mat, 'C', beta, b2_vxvI)
                        else:
                            gpu_gemm('N', 'H', a2_mat, f2_mat, b2_vxvI,
                                     alpha, beta)
                    beta = 1.0

                if beta == 0.0:
                    b_flat[:] = 0.0
                if self.comm.size > 1:
                    self.comm.sum(b_flat, root=tile.owner_rank)

                if self.comm.rank == tile.owner_rank:
                    b1_w = b1_sxI.reshape((6, wnx, nI_t))
                    b2_w = (xp.moveaxis(
                        b2_vxvI.reshape((3, wnx, 3, nI_t)), 2, 1)
                        .reshape((3, 3, wnx, nI_t)))
                    for a_glob, tI1, tI2 in tile.local_indices:
                        ca = c_axi[a_glob]
                        if (getattr(ca, 'ndim', 0) > 0
                                and ca.size > (tI2 - tI1)):
                            ca_w = ca.reshape((nx, -1))[x1:x2]
                        else:
                            ca_w = ca
                        eikR = self.eikR_a[a_glob]
                        s1 -= (eikR * (
                            b1_w[..., tI1:tI2] * ca_w).reshape((6, -1)).sum(
                                1)).real
                        s2 -= (eikR * (
                            b2_w[..., tI1:tI2] * ca_w).reshape((3, 3, -1)).sum(
                                2)).real

        stress_vv = s2
        for idx, (v1, v2) in enumerate(pairs):
            stress_vv[v1, v2] += s1[idx]
            if v1 != v2:
                stress_vv[v2, v1] += s1[idx]
        return stress_vv


def _get_spline_deriv_coeffs(
        s: Spline) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    cached = _spline_deriv_cache.get(s)
    if cached is not None:
        return cached
    nbins = s.get_npoints() - 1
    rmax = s.get_cutoff()
    dr = rmax / nbins
    fk = s.map(np.linspace(0.0, rmax, nbins + 1))

    c = 3.0 / (dr * dr)
    ab = np.empty((3, nbins + 1), dtype=np.float64)
    ab[0, 0] = 0.0
    ab[0, 1:] = 0.5
    ab[1, 0] = 1.0
    ab[1, 1:nbins] = 2.0
    ab[1, nbins] = 1.0
    ab[2, :-1] = 0.5
    ab[2, nbins] = 0.0

    rhs = np.empty(nbins + 1, dtype=np.float64)
    rhs[0] = (fk[1] - fk[0]) * c
    rhs[1:nbins] = (fk[2:] - 2.0 * fk[1:-1] + fk[:-2]) * c
    rhs[nbins] = fk[nbins - 1] * c

    f2 = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True,
                      check_finite=False)
    c1 = (fk[1:] - fk[:-1]) / dr - (f2[:-1] / 3.0 + f2[1:] / 6.0) * dr
    c2 = 0.5 * f2[:-1]
    c3 = (f2[1:] - f2[:-1]) / (6.0 * dr)
    coeffs = (nbins, dr, c1, c2, c3)
    try:
        _spline_deriv_cache[s] = coeffs
    except TypeError:
        pass
    return coeffs


def _eval_spline_value_and_df_over_g(
        s: Spline,
        G_G: np.ndarray,
        denom_G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate spline values and (df/dG)/G in vectorized form."""
    nbins, dr, c1, c2, c3 = _get_spline_deriv_coeffs(s)
    f_G = s.map(G_G)
    b_G = (G_G / dr).astype(int)
    mask = b_G < nbins
    b_in = b_G[mask]
    u_in = G_G[mask] - b_in * dr
    dfdG_G = np.zeros_like(G_G)
    dfdG_G[mask] = c1[b_in] + u_in * (2.0 * c2[b_in] + u_in * 3.0 * c3[b_in])
    return f_G, dfdG_G / denom_G
