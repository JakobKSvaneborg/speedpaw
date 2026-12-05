from __future__ import annotations

from math import pi
from typing import TYPE_CHECKING

import numpy as np

from gpaw.cgpaw import pwlfc_expand_old
from gpaw.core.atom_arrays import AtomArraysLayout, AtomDistribution
from gpaw.core.atom_centered_functions import AtomCenteredFunctions
from gpaw.core.matrix import Matrix
from gpaw.core.uniform_grid import UGArray
from gpaw.ffbt import rescaled_fourier_bessel_transform
from gpaw.gpu import cupy_is_fake, gpu_gemm
# from gpaw.lfc import BaseLFC
from gpaw.new import prod, trace, tracectx
from gpaw.new.c import pwlfc_expand, pwlfc_expand_gpu
from gpaw.sphere.spherical_harmonics import Y, nablarlYL
from gpaw.spline import Spline
from gpaw.typing import ArrayLike1D
from gpaw.utilities import as_complex_dtype, as_real_dtype
from gpaw.utilities.blas import mmm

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
            xp=self.xp)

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
                mmm(1.0 / self.pw.dv, C_nM.data, 'N', f_GI, 'T', 0.0, a_nG)
            else:
                gpu_gemm('N', 'T',
                         C_nM.data, f_GI, a_nG, 1.0 / self.pw.dv, 0.0)


_F_GI_CACHE_MAX_BYTES = 64 * 1024 * 1024
_F_GI_GLOBAL_MAX_BYTES = 256 * 1024 * 1024
_F_GI_GPU_GLOBAL_MAX_BYTES = 2 * 1024**3
_F_GI_SAVE_MEMORY_MAX_BYTES = 4 * 1024 * 1024
_SCRATCH_MAX_BYTES = 64 * 1024 * 1024
_SCRATCH_GPU_MAX_BYTES = 512 * 1024 * 1024
_SCRATCH_MAX_ENTRIES = 4


def _pwlfc_global_cap_bytes(xp) -> int:
    if xp is np:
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


def _pwlfc_scratch_cap_bytes(xp) -> int:
    if xp is np:
        return _SCRATCH_MAX_BYTES
    try:
        free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
        return min(_SCRATCH_GPU_MAX_BYTES,
                   max(_SCRATCH_MAX_BYTES, int(free_bytes) // 8))
    except Exception:
        return _SCRATCH_MAX_BYTES


def _evict_pwlfc_cache(cache_id: int) -> None:
    global _f_GI_global_bytes, _scratch_global_bytes
    for cc_bool in (False, True):
        entry = _f_GI_lru.pop((cache_id, cc_bool), None)
        if entry is not None:
            _f_GI_global_bytes = max(0, _f_GI_global_bytes - entry[1])
    for kind in ('f_GI', 'deriv'):
        entry = _scratch_lru.pop((cache_id, kind), None)
        if entry is not None:
            _scratch_global_bytes = max(0, _scratch_global_bytes - entry[1])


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
            else:
                inst._deriv_buf = None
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
                 blocksize: int | None = 5000):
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
                    f = rescaled_fourier_bessel_transform(spline)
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
        _evict_pwlfc_cache(self._cache_id)
        self.initialize()

        xp = self.xp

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
            GkR_Ga = self.G_plus_k_Gv @ self.pos_av.T
            self.emiGR_Ga = np.exp(-1j * GkR_Ga) * self.eikR_a

        rank_a = atomdist.rank_a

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

    def _run_expand(self, G1: int, G2: int, cc: bool, f_GI) -> None:
        xp = self.xp
        Gk_Gv = self.G_plus_k_Gv[G1:G2]
        pos_av = self.pos_av
        eikR_a = self._eikR_a_complex
        f_Gs = self.f_Gs[G1:G2]
        Y_GL = self.Y_GL[G1:G2]

        if not self.save_memory:
            pwlfc_expand_old(f_Gs, self.emiGR_Ga[G1:G2], Y_GL,
                             self.l_s, self.a_J, self.s_J,
                             cc, f_GI)
        elif xp is np:
            pwlfc_expand(f_Gs, Gk_Gv, pos_av, eikR_a, Y_GL,
                         self.l_s, self.a_J, self.s_J,
                         cc, f_GI)
        elif cupy_is_fake:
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
            inst_limit = (
                min(_F_GI_CACHE_MAX_BYTES, _F_GI_SAVE_MEMORY_MAX_BYTES)
                if self._user_save_memory else _F_GI_CACHE_MAX_BYTES)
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

    def add(self, a_xG, c_axi=1.0, q=None):
        if self.nI == 0:
            return
        c_xI = self.xp.empty(a_xG.shape[:-1] + (self.nI,), self.dtype)

        if isinstance(c_axi, float):
            assert a_xG.ndim == 1
            c_xI[:] = c_axi
        else:
            if self.comm.size != 1:
                c_xI[:] = 0.0
            for a, I1, I2 in self.my_indices:
                c_xI[..., I1:I2] = c_axi[a] * self.eikR_a[a].conj()
            if self.comm.size != 1:
                self.comm.sum(c_xI)

        nx = prod(c_xI.shape[:-1])
        if nx == 0:
            return
        c_xI = c_xI.reshape((nx, self.nI))
        a_xG = a_xG.reshape((nx, a_xG.shape[-1])).view(self.dtype)

        for G1, G2 in self.block():
            f_GI = self._expand_buffered(G1, G2, cc=False)

            if self.real:
                # f_IG = f_IG.view(float)
                G1 *= 2
                G2 *= 2

            with tracectx('gemm'):
                if self.xp is np:
                    mmm(1.0 / self.pw.dv, c_xI, 'N', f_GI, 'T',
                        1.0, a_xG[:, G1:G2])
                else:
                    gpu_gemm('N', 'T',
                             c_xI, f_GI, a_xG[:, G1:G2],
                             1.0 / self.pw.dv, 1.0)

    @trace
    def integrate(self, a_xG, c_axi=None, q=-1, add_to=False):
        xp = self.xp
        if self.nI == 0:
            return c_axi
        c_xI = xp.zeros(a_xG.shape[:-1] + (self.nI,), self.dtype)

        nx = prod(c_xI.shape[:-1])
        if nx == 0:
            return
        b_xI = c_xI.reshape((nx, self.nI))
        a_xG = a_xG.reshape((nx, a_xG.shape[-1]))

        alpha = 1.0
        if self.real:
            alpha *= 2
            a_xG = a_xG.view(self.dtype)

        if c_axi is None:
            c_axi = self.dict(a_xG.shape[:-1])

        x = 0.0
        for G1, G2 in self.block():
            f_GI = self._expand_buffered(G1, G2, cc=not self.real)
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
                    mmm(alpha, a_xG[:, G1:G2], 'N', f_GI, 'N', x, b_xI)
                else:
                    gpu_gemm('N', 'N',
                             a_xG[:, G1:G2], f_GI, b_xI,
                             alpha, x)
            finally:
                if saved_row0 is not None:
                    f_GI[0] = saved_row0
            x = 1.0

        self.comm.sum(b_xI)
        with tracectx('Displace integrals', gpu=True):
            if add_to:
                for a, I1, I2 in self.my_indices:
                    c_axi[a] += self.eikR_a[a] * c_xI[..., I1:I2]
            else:
                for a, I1, I2 in self.my_indices:
                    c_axi[a][:] = self.eikR_a[a] * c_xI[..., I1:I2]

        return c_axi

    @trace
    def derivative(self, a_xG, c_axiv=None, q=-1):
        xp = self.xp
        c_vxI = xp.zeros((3,) + a_xG.shape[:-1] + (self.nI,), self.dtype)
        nx = prod(c_vxI.shape[1:-1])
        if nx == 0:
            return
        b_vxI = c_vxI.reshape((3 * nx, self.nI))
        a_xG = a_xG.reshape((nx, a_xG.shape[-1])).view(self.dtype)

        alpha = 1.0

        if c_axiv is None:
            c_axiv = self.dict(a_xG.shape[:-1], derivative=True)

        if self.nI == 0:
            return c_axiv

        x = 0.0
        for G1, G2 in self.block():
            nG_blk = G2 - G1
            if nG_blk == 0:
                continue
            f_GI = self._expand_buffered(G1, G2, cc=True)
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
                G_vG = G_Gv.T[:, None, :]
                a_vxGz[..., 0] = a_xGz[None, :, :, 1] * G_vG
                a_vxGz[..., 1] = a_xGz[None, :, :, 0] * G_vG
                a_vxG = a_vxGz.reshape((3 * nx, 2 * nG_blk))
                if xp is np:
                    mmm(2 * alpha, a_vxG, 'N', f_GI, 'N', x, b_vxI)
                else:
                    gpu_gemm('N', 'N', a_vxG, f_GI, b_vxI, 2 * alpha, x)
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
                a_vxG[:] = a_xG[:, G1:G2][None, :, :] * G_Gv.T[:, None, :]
                a_vxG2 = a_vxG.reshape((3 * nx, nG_blk))
                if xp is np:
                    mmm(-alpha, a_vxG2, 'N', f_GI, 'N', x, b_vxI)
                else:
                    gpu_gemm('N', 'N', a_vxG2, f_GI, b_vxI, -alpha, x)
            x = 1.0

        self.comm.sum(c_vxI)

        for v in range(3):
            if self.real:
                for a, I1, I2 in self.my_indices:
                    c_axiv[a][..., v] = c_vxI[v, ..., I1:I2]
            else:
                for a, I1, I2 in self.my_indices:
                    c_axiv[a][..., v] = (1.0j * self.eikR_a[a] *
                                         c_vxI[v, ..., I1:I2])

        return c_axiv

    @trace
    def stress_tensor_contribution(self, a_xG, c_axi=1.0):
        xp = self.xp
        orig_shape = a_xG.shape[:-1]
        nx = prod(orig_shape)
        if nx == 0 or self.nI == 0:
            return xp.zeros((3, 3))

        cache = {}
        things = []
        I1 = 0
        lmax = 0
        G_G = (2 * self.pw.ekin_G)**0.5
        denom_G = np.where(G_G < 1e-10, 1.0, G_G)
        for a, spline_j in enumerate(self.spline_aj):
            for spline in spline_j:
                if spline not in cache:
                    s = rescaled_fourier_bessel_transform(spline)
                    f_G, dfdGoG_G = _eval_spline_value_and_df_over_g(
                        s, G_G, denom_G)
                    f_G = xp.asarray(f_G)
                    dfdGoG_G = xp.asarray(dfdGoG_G)
                    cache[spline] = (f_G, dfdGoG_G)
                else:
                    f_G, dfdGoG_G = cache[spline]
                l = spline.l
                lmax = max(l, lmax)
                I2 = I1 + 2 * l + 1
                things.append((a, l, I1, I2, f_G, dfdGoG_G))
                I1 = I2

        if isinstance(c_axi, float):
            c_axi = {a: c_axi for a in range(len(self.pos_av))}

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

            if not self.save_memory:
                emiGR_Ga = self.emiGR_Ga[G1:G2]
            else:
                GkR_Ga = G_Gv @ self.pos_av.T
                emiGR_Ga = xp.exp(-1j * GkR_Ga) * self.eikR_a

            f1_IG = f1_buf[:self.nI * nG_blk].reshape((self.nI, nG_blk))
            f2_vIG = f2_buf[:3 * self.nI * nG_blk].reshape(
                (3, self.nI, nG_blk))
            for a, l, I1, I2, f_G, dfdGoG_G in things:
                L1 = l**2
                L2 = (l + 1)**2
                emiGR_l = emiGR_Ga[:, a] * (-1.0j)**l
                f1_IG[I1:I2] = (emiGR_l * dfdGoG_G[G1:G2]) * Y_LG[L1:L2, G1:G2]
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


def _eval_spline_value_and_df_over_g(
        s: Spline,
        G_G: np.ndarray,
        denom_G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate spline values and (df/dG)/G in vectorized form."""
    nbins = s.get_npoints() - 1
    rmax = s.get_cutoff()
    dr = rmax / nbins
    fk = s.map(np.linspace(0.0, rmax, nbins + 1))

    c = 3.0 / (dr * dr)
    f2 = np.empty(nbins + 1)
    u_arr = np.empty(nbins)
    f2[0] = -0.5
    u_arr[0] = (fk[1] - fk[0]) * c
    for b in range(1, nbins):
        p = 0.5 * f2[b - 1] + 2.0
        f2[b] = -0.5 / p
        u_arr[b] = ((fk[b + 1] - 2.0 * fk[b] + fk[b - 1]) * c -
                    0.5 * u_arr[b - 1]) / p
    f2[nbins] = ((fk[nbins - 1] * c - 0.5 * u_arr[nbins - 1]) /
                 (0.5 * f2[nbins - 1] + 1.0))
    for b in range(nbins - 1, -1, -1):
        f2[b] = f2[b] * f2[b + 1] + u_arr[b]

    c1 = (fk[1:] - fk[:-1]) / dr - (f2[:-1] / 3.0 + f2[1:] / 6.0) * dr
    c2 = 0.5 * f2[:-1]
    c3 = (f2[1:] - f2[:-1]) / (6.0 * dr)

    f_G = s.map(G_G)
    b_G = (G_G / dr).astype(int)
    mask = b_G < nbins
    b_in = b_G[mask]
    u_in = G_G[mask] - b_in * dr
    dfdG_G = np.zeros_like(G_G)
    dfdG_G[mask] = c1[b_in] + u_in * (2.0 * c2[b_in] + u_in * 3.0 * c3[b_in])
    return f_G, dfdG_G / denom_G
