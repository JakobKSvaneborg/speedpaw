from __future__ import annotations

from collections import OrderedDict
import itertools
import os

import numpy as np


_STATE_ID_COUNTER = itertools.count(1)
_DEFAULT_MAX_CACHE_BYTES = 128 * 1024 * 1024


def _estimate_local_ranks() -> int:
    for env_var in ('PALS_LOCAL_SIZE', 'OMPI_COMM_WORLD_LOCAL_SIZE',
                    'MPI_LOCALNRANKS', 'MV2_COMM_WORLD_LOCAL_SIZE',
                    'PMI_LOCAL_SIZE', 'SLURM_NTASKS_PER_NODE',
                    'SLURM_TASKS_PER_NODE'):
        val = os.environ.get(env_var)
        if val:
            head = val.split('(', 1)[0].split(',', 1)[0].strip()
            try:
                n = int(head)
                if n > 0:
                    return n
            except ValueError:
                pass
    return 1


class FixedStrideIFFTCache:
    """Bounded byte-LRU cache for fixed-stride real-space band blocks.

    Canonical cache keys have the form::

        (state_id, spin, ik, sym_rep, block_idx)

    where ``sym_rep`` is ``(sym_idx, time_reversal)`` for BZ-mapped blocks
    and ``None`` for the raw IBZ real-space block before symmetry mapping.
    Sharing a single instance on ``ResponseGroundStateAdapter`` allows
    ``ChiKS``, ``Chi0Integrand``, and ``G0W0`` (including cutoff
    extrapolation sweeps) to reuse iFFTs across tiles, k/q-points, and
    overlapping band ranges.
    """

    def __init__(self, state_id: int, gd, dtype,
                 max_bytes: int | None = None,
                 stride: int | None = None):
        self.state_id = int(state_id)
        self.gd = gd
        self.dtype = np.dtype(dtype)
        if max_bytes is None:
            local_ranks = _estimate_local_ranks()
            max_bytes = min(
                _DEFAULT_MAX_CACHE_BYTES,
                (1024 * 1024**2) // max(1, local_ranks))
        self.max_bytes = max(0, int(max_bytes))

        grid_bytes = max(1, int(np.prod(gd.N_c)) * self.dtype.itemsize)
        if stride is None:
            stride = max(1, min(16, (16 * 1024 * 1024) // grid_bytes))
        self.stride = max(1, int(stride))

        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._ibz_key_map: dict[tuple[int, int, int, int], tuple] = {}

        # Diagnostics / test counters
        self.hits = 0
        self.misses = 0
        self.ifft_calls = 0
        self.map_calls = 0

    @property
    def nbytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        self._cache.clear()
        self._ibz_key_map.clear()
        self._bytes = 0

    def _put(self, key: tuple, arr: np.ndarray) -> bool:
        nbytes = int(arr.nbytes)
        if nbytes <= 0 or nbytes > self.max_bytes:
            return False
        if key in self._cache:
            old = self._cache.pop(key)
            self._bytes -= int(old.nbytes)
        while self._cache and self._bytes + nbytes > self.max_bytes:
            ev_key, ev_arr = self._cache.popitem(last=False)
            self._bytes -= int(ev_arr.nbytes)
            ibz_tag = (ev_key[0], ev_key[1], ev_key[2], ev_key[4])
            if self._ibz_key_map.get(ibz_tag) == ev_key:
                self._ibz_key_map.pop(ibz_tag, None)
        self._cache[key] = arr
        self._bytes += nbytes
        return True

    @staticmethod
    def _sym_rep(ibz2bz):
        sym_idx = getattr(ibz2bz, '_sym_idx', None)
        if sym_idx is not None:
            return (int(sym_idx), bool(ibz2bz.time_reversal))
        return (tuple(int(v) for v in ibz2bz.U_cc.ravel()),
                bool(ibz2bz.time_reversal))

    def get_block(self, gs, spin: int, K: int, block_idx: int) -> np.ndarray:
        """Return BZ-mapped real-space waves for a fixed-stride block."""
        spin = int(spin)
        K = int(K)
        block_idx = int(block_idx)
        ik = int(gs.kd.bz2ibz_k[K])
        ibz2bz = gs.ibz2bz[K]
        sym_rep = self._sym_rep(ibz2bz)
        key = (self.state_id, spin, ik, sym_rep, block_idx)

        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return entry

        self.misses += 1
        ibz_tag = (self.state_id, spin, ik, block_idx)
        ibz_key = self._ibz_key_map.get(ibz_tag)
        ut_ibz = self._cache.get(ibz_key) if ibz_key is not None else None
        is_identity = bool(
            getattr(ibz2bz, '_is_identity', False)
            and not ibz2bz.time_reversal)

        if ut_ibz is not None:
            self._cache.move_to_end(ibz_key)
        else:
            kpt = gs.kpt_ks[ik][spin]
            nbands_tot = len(kpt.eps_n)
            b0 = block_idx * self.stride
            b1 = min((block_idx + 1) * self.stride, nbands_tot)
            if b1 <= b0:
                return gs.gd.empty(0, gs.dtype)
            ut_ibz = gs.pd.ifft_many(kpt.psit_nG[b0:b1], ik)
            self.ifft_calls += 1
            if not is_identity:
                ibz_store_key = (self.state_id, spin, ik, None, block_idx)
                if self._put(ibz_store_key, ut_ibz):
                    self._ibz_key_map[ibz_tag] = ibz_store_key

        if is_identity:
            ut_bz = ut_ibz
            if self._put(key, ut_bz):
                self._ibz_key_map[ibz_tag] = key
        else:
            ut_bz = ibz2bz.map_pseudo_waves(ut_ibz)
            self.map_calls += 1
            self._put(key, ut_bz)
        return ut_bz

    def get_band_slice(self, gs, spin: int, K: int,
                       na: int, nb: int) -> np.ndarray:
        """Return BZ-mapped real-space wavefunctions for bands [na, nb)."""
        na = int(na)
        nb = int(nb)
        if nb <= na:
            return gs.gd.empty(0, gs.dtype)
        b_start = na // self.stride
        b_stop = (nb - 1) // self.stride
        if b_start == b_stop:
            block = self.get_block(gs, spin, K, b_start)
            off0 = na - b_start * self.stride
            return block[off0:off0 + (nb - na)]

        out = gs.gd.empty(nb - na, gs.dtype)
        dst = 0
        for bidx in range(b_start, b_stop + 1):
            block = self.get_block(gs, spin, K, bidx)
            s0 = max(na, bidx * self.stride) - bidx * self.stride
            s1 = min(nb, (bidx + 1) * self.stride) - bidx * self.stride
            cnt = s1 - s0
            out[dst:dst + cnt] = block[s0:s1]
            dst += cnt
        return out

    def get_bands(self, gs, K: int,
                  spins: np.ndarray, bands: np.ndarray) -> np.ndarray:
        """Return BZ-mapped real-space waves for arbitrary (spin, band)."""
        spins_arr = np.asarray(spins, dtype=int)
        bands_arr = np.asarray(bands, dtype=int)
        n = len(bands_arr)
        if n == 0:
            return gs.gd.empty(0, gs.dtype)
        if (np.all(spins_arr == spins_arr[0])
                and (n == 1 or np.all(np.diff(bands_arr) == 1))):
            return self.get_band_slice(
                gs, int(spins_arr[0]), K,
                int(bands_arr[0]), int(bands_arr[-1]) + 1)

        out = gs.gd.empty(n, gs.dtype)
        bidx_arr = bands_arr // self.stride
        for spin_val in np.unique(spins_arr):
            smask = (spins_arr == spin_val)
            spos = np.flatnonzero(smask)
            sbands = bands_arr[spos]
            sbidx = bidx_arr[spos]
            for bidx in np.unique(sbidx):
                bmask = (sbidx == bidx)
                pos = spos[bmask]
                block = self.get_block(gs, int(spin_val), K, int(bidx))
                out[pos] = block[sbands[bmask] - int(bidx) * self.stride]
        return out

    def get_k_point(self, kpf, s: int, K: int, n1: int, n2: int,
                    blockcomm=None):
        """Construct a KPoint reusing cached fixed-stride real-space blocks."""
        from gpaw.response.pair import KPoint

        assert n1 <= n2
        gs = kpf.gs
        kd = gs.kd

        if blockcomm is not None:
            nblocks = blockcomm.size
            rank = blockcomm.rank
        else:
            nblocks = 1
            rank = 0

        blocksize = (n2 - n1 + nblocks - 1) // nblocks
        na = min(n1 + rank * blocksize, n2)
        nb = min(na + blocksize, n2)

        ik = kd.bz2ibz_k[K]
        assert kd.comm.size == 1
        kpt = gs.kpt_ks[ik][s]
        assert n2 <= len(kpt.eps_n), \
            'Increase GS-nbands or decrease chi0-nbands!'
        eps_n = kpt.eps_n[n1:n2]
        f_n = kpt.f_n[n1:n2] / kpt.weight
        k_c = gs.ibz2bz[K].map_kpoint()

        with kpf.context.timer('load wfs'):
            ut_nR = self.get_band_slice(gs, s, K, na, nb)

        with kpf.context.timer('Load projections'):
            if nb - na > 0:
                proj = kpt.projections.new(nbands=nb - na, bcomm=None)
                proj.array[:] = kpt.projections.array[na:nb]
                proj = gs.ibz2bz[K].map_projections(proj)
                P_ani = [P_ni for _, P_ni in proj.items()]
            else:
                P_ani = []

        return KPoint(s, K, n1, n2, blocksize, na, nb,
                      ut_nR, eps_n, f_n, P_ani, k_c)


def get_ifft_cache(gs) -> FixedStrideIFFTCache:
    """Return the shared FixedStrideIFFTCache attached to ``gs``."""
    cache = getattr(gs, '_shared_ifft_cache', None)
    if cache is None:
        state_id = getattr(gs, '_ifft_state_id', None)
        if state_id is None:
            state_id = next(_STATE_ID_COUNTER)
            try:
                gs._ifft_state_id = state_id
            except AttributeError:
                pass
        cache = FixedStrideIFFTCache(
            state_id=state_id, gd=gs.gd, dtype=gs.dtype)
        try:
            gs._shared_ifft_cache = cache
        except AttributeError:
            pass
    return cache
