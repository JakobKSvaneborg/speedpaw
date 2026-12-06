from __future__ import annotations

from collections import OrderedDict
import itertools
import os

import numpy as np

from gpaw.gpu import as_np


_STATE_ID_COUNTER = itertools.count(1)
_DEFAULT_MAX_CACHE_BYTES = 64 * 1024 * 1024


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
    With the default ``stride=1``, unaligned or MPI-partitioned band slices
    compute and cache only the exact requested bands in batched ``ifft_many``
    and ``map_pseudo_waves`` calls while preserving raw IBZ reuse across
    symmetry-related BZ k-points.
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
                (512 * 1024**2) // max(1, local_ranks))
        self.max_bytes = max(0, int(max_bytes))

        if stride is None:
            stride = 1
        self.stride = max(1, int(stride))

        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bz_keys: OrderedDict[tuple, None] = OrderedDict()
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
        self._bz_keys.clear()
        self._ibz_key_map.clear()
        self._bytes = 0

    def _evict_key(self, ev_key: tuple) -> None:
        ev_arr = self._cache.pop(ev_key)
        self._bz_keys.pop(ev_key, None)
        self._bytes -= int(ev_arr.nbytes)
        ibz_tag = (ev_key[0], ev_key[1], ev_key[2], ev_key[4])
        if self._ibz_key_map.get(ibz_tag) == ev_key:
            self._ibz_key_map.pop(ibz_tag, None)

    def _touch(self, key: tuple) -> None:
        self._cache.move_to_end(key)
        if key[3] is not None:
            self._bz_keys.move_to_end(key)

    def _put(self, key: tuple, arr: np.ndarray) -> bool:
        nbytes = int(arr.nbytes)
        if self.max_bytes <= 0 or nbytes <= 0 or nbytes > self.max_bytes:
            return False
        if key in self._cache:
            old = self._cache.pop(key)
            self._bz_keys.pop(key, None)
            self._bytes -= int(old.nbytes)
        if self._bytes + nbytes > self.max_bytes and key[3] is not None:
            # Prefer evicting BZ-mapped entries before raw IBZ entries so
            # downstream symmetry-related BZ k-points still reuse iFFTs.
            while self._bz_keys and self._bytes + nbytes > self.max_bytes:
                self._evict_key(next(iter(self._bz_keys)))
        while self._cache and self._bytes + nbytes > self.max_bytes:
            ev_key = next(iter(self._cache))
            self._evict_key(ev_key)
        self._cache[key] = arr
        if key[3] is not None:
            self._bz_keys[key] = None
        self._bytes += nbytes
        return True

    @staticmethod
    def _sym_rep(ibz2bz):
        sym_idx = getattr(ibz2bz, '_sym_idx', None)
        if sym_idx is not None:
            return (int(sym_idx), bool(ibz2bz.time_reversal))
        return (tuple(int(v) for v in ibz2bz.U_cc.ravel()),
                bool(ibz2bz.time_reversal))

    @classmethod
    def _resolve_kpoint(cls, gs, K: int):
        ik = int(gs.kd.bz2ibz_k[K])
        ibz2bz = gs.ibz2bz[K]
        sym_rep = cls._sym_rep(ibz2bz)
        is_identity = bool(
            getattr(ibz2bz, '_is_identity', False)
            and not ibz2bz.time_reversal)
        return ik, ibz2bz, sym_rep, is_identity

    @staticmethod
    def _contiguous_runs(sorted_bands: list[int]):
        if not sorted_bands:
            return
        r0 = sorted_bands[0]
        r1 = r0 + 1
        for b in sorted_bands[1:]:
            if b == r1:
                r1 += 1
            else:
                yield (r0, r1)
                r0 = b
                r1 = b + 1
        yield (r0, r1)

    def _store_band(self, key: tuple, arr: np.ndarray) -> bool:
        entry = (arr if (arr.base is None and arr.flags.c_contiguous)
                 else arr.copy())
        return self._put(key, entry)

    def _fetch_missing_bands(self, gs, spin: int, ik: int,
                             ibz2bz, sym_rep, is_identity: bool,
                             miss_bands: list[int]) -> np.ndarray:
        """Compute BZ-mapped real-space arrays for missing bands in batch."""
        n_miss = len(miss_bands)
        ibz_cached: dict[int, np.ndarray] = {}
        need_ifft: list[int] = []
        for b in miss_bands:
            ibz_tag = (self.state_id, spin, ik, b)
            ibz_key = self._ibz_key_map.get(ibz_tag)
            entry = self._cache.get(ibz_key) if ibz_key is not None else None
            if entry is not None:
                self._touch(ibz_key)
                ibz_cached[b] = entry
            else:
                need_ifft.append(b)

        kpt = gs.kpt_ks[ik][spin]
        fresh_ibz: dict[int, np.ndarray] = {}
        ut_ibz_miss: np.ndarray | None = None

        if (len(need_ifft) == n_miss
                and need_ifft[-1] - need_ifft[0] + 1 == n_miss):
            ut_ibz_miss = gs.pd.ifft_many(
                as_np(kpt.psit_nG[need_ifft[0]:need_ifft[-1] + 1]), ik)
            self.ifft_calls += 1
        else:
            for r0, r1 in self._contiguous_runs(need_ifft):
                ut_run = gs.pd.ifft_many(as_np(kpt.psit_nG[r0:r1]), ik)
                self.ifft_calls += 1
                is_single_run = (r1 - r0 == 1)
                for off, b in enumerate(range(r0, r1)):
                    fresh_ibz[b] = (ut_run if is_single_run
                                    else ut_run[off:off + 1])
            ut_ibz_miss = gs.gd.empty(n_miss, gs.dtype)
            for idx, b in enumerate(miss_bands):
                if b in ibz_cached:
                    ut_ibz_miss[idx] = ibz_cached[b][0]
                else:
                    ut_ibz_miss[idx] = fresh_ibz[b][0]

        if is_identity:
            ut_bz_miss = ut_ibz_miss
            for idx, b in enumerate(miss_bands):
                bz_key = (self.state_id, spin, ik, sym_rep, b)
                arr_b = ut_bz_miss if n_miss == 1 else ut_bz_miss[idx:idx + 1]
                if self._store_band(bz_key, arr_b):
                    self._ibz_key_map[(self.state_id, spin, ik, b)] = bz_key
            return ut_bz_miss

        # Cache raw IBZ entries before BZ entries so IBZ survival is
        # prioritized.
        if fresh_ibz:
            for b in need_ifft:
                ibz_key = (self.state_id, spin, ik, None, b)
                if self._store_band(ibz_key, fresh_ibz[b]):
                    self._ibz_key_map[(self.state_id, spin, ik, b)] = ibz_key
        else:
            for idx, b in enumerate(need_ifft):
                ibz_key = (self.state_id, spin, ik, None, b)
                arr_b = (ut_ibz_miss if n_miss == 1
                         else ut_ibz_miss[idx:idx + 1])
                if self._store_band(ibz_key, arr_b):
                    self._ibz_key_map[(self.state_id, spin, ik, b)] = ibz_key

        ut_bz_miss = ibz2bz.map_pseudo_waves(ut_ibz_miss)
        self.map_calls += 1
        for idx, b in enumerate(miss_bands):
            bz_key = (self.state_id, spin, ik, sym_rep, b)
            arr_b = ut_bz_miss if n_miss == 1 else ut_bz_miss[idx:idx + 1]
            self._store_band(bz_key, arr_b)
        return ut_bz_miss

    def get_block(self, gs, spin: int, K: int, block_idx: int) -> np.ndarray:
        """Return BZ-mapped real-space waves for a fixed-stride block."""
        spin = int(spin)
        K = int(K)
        block_idx = int(block_idx)
        ik, ibz2bz, sym_rep, is_identity = self._resolve_kpoint(gs, K)
        key = (self.state_id, spin, ik, sym_rep, block_idx)

        entry = self._cache.get(key)
        if entry is not None:
            self._touch(key)
            self.hits += 1
            return entry

        self.misses += 1
        ibz_tag = (self.state_id, spin, ik, block_idx)
        ibz_key = self._ibz_key_map.get(ibz_tag)
        ut_ibz = self._cache.get(ibz_key) if ibz_key is not None else None

        if ut_ibz is not None:
            self._touch(ibz_key)
        else:
            kpt = gs.kpt_ks[ik][spin]
            nbands_tot = len(kpt.eps_n)
            b0 = block_idx * self.stride
            b1 = min((block_idx + 1) * self.stride, nbands_tot)
            if b1 <= b0:
                return gs.gd.empty(0, gs.dtype)
            ut_ibz = gs.pd.ifft_many(as_np(kpt.psit_nG[b0:b1]), ik)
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
                       na: int, nb: int,
                       out: np.ndarray | None = None) -> np.ndarray:
        """Return BZ-mapped real-space wavefunctions for bands [na, nb)."""
        na = int(na)
        nb = int(nb)
        if nb <= na:
            return gs.gd.empty(0, gs.dtype)

        if self.stride == 1:
            spin = int(spin)
            K = int(K)
            ik, ibz2bz, sym_rep, is_identity = self._resolve_kpoint(gs, K)
            n = nb - na
            hits_by_band: dict[int, np.ndarray] = {}
            miss_bands: list[int] = []
            for b in range(na, nb):
                key = (self.state_id, spin, ik, sym_rep, b)
                entry = self._cache.get(key)
                if entry is not None:
                    self._touch(key)
                    hits_by_band[b] = entry
                else:
                    miss_bands.append(b)

            n_hit = n - len(miss_bands)
            self.hits += n_hit
            self.misses += len(miss_bands)

            if not miss_bands:
                if n == 1:
                    return hits_by_band[na]
                dst_arr = (out[:n] if out is not None and out.shape[0] >= n
                           else gs.gd.empty(n, gs.dtype))
                for idx, b in enumerate(range(na, nb)):
                    dst_arr[idx] = hits_by_band[b][0]
                return dst_arr

            ut_bz_miss = self._fetch_missing_bands(
                gs, spin, ik, ibz2bz, sym_rep, is_identity, miss_bands)
            if len(miss_bands) == n:
                return ut_bz_miss

            dst_arr = (out[:n] if out is not None and out.shape[0] >= n
                       else gs.gd.empty(n, gs.dtype))
            for b, entry in hits_by_band.items():
                dst_arr[b - na] = entry[0]
            for m_idx, b in enumerate(miss_bands):
                dst_arr[b - na] = ut_bz_miss[m_idx]
            return dst_arr

        b_start = na // self.stride
        b_stop = (nb - 1) // self.stride
        if b_start == b_stop:
            block = self.get_block(gs, spin, K, b_start)
            off0 = na - b_start * self.stride
            return block[off0:off0 + (nb - na)]

        n = nb - na
        dst_arr = (out[:n] if out is not None and out.shape[0] >= n
                   else gs.gd.empty(n, gs.dtype))
        dst = 0
        for bidx in range(b_start, b_stop + 1):
            block = self.get_block(gs, spin, K, bidx)
            s0 = max(na, bidx * self.stride) - bidx * self.stride
            s1 = min(nb, (bidx + 1) * self.stride) - bidx * self.stride
            cnt = s1 - s0
            dst_arr[dst:dst + cnt] = block[s0:s1]
            dst += cnt
        return dst_arr

    def get_bands(self, gs, K: int,
                  spins: np.ndarray, bands: np.ndarray,
                  out: np.ndarray | None = None) -> np.ndarray:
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
                int(bands_arr[0]), int(bands_arr[-1]) + 1,
                out=out)

        dst_arr = (out[:n] if out is not None and out.shape[0] >= n
                   else gs.gd.empty(n, gs.dtype))
        if self.stride == 1:
            K = int(K)
            ik, ibz2bz, sym_rep, is_identity = self._resolve_kpoint(gs, K)
            for spin_val in np.unique(spins_arr):
                spin = int(spin_val)
                spos = np.flatnonzero(spins_arr == spin_val)
                sbands = bands_arr[spos]
                ubands = [int(b) for b in np.unique(sbands)]
                bz_map: dict[int, np.ndarray] = {}
                miss_bands: list[int] = []
                for b in ubands:
                    key = (self.state_id, spin, ik, sym_rep, b)
                    entry = self._cache.get(key)
                    if entry is not None:
                        self._touch(key)
                        bz_map[b] = entry[0]
                    else:
                        miss_bands.append(b)
                self.hits += len(ubands) - len(miss_bands)
                self.misses += len(miss_bands)
                if miss_bands:
                    ut_bz_miss = self._fetch_missing_bands(
                        gs, spin, ik, ibz2bz, sym_rep, is_identity,
                        miss_bands)
                    for m_idx, b in enumerate(miss_bands):
                        bz_map[b] = ut_bz_miss[m_idx]
                for p, b in zip(spos, sbands):
                    dst_arr[p] = bz_map[int(b)]
            return dst_arr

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
                dst_arr[pos] = block[sbands[bmask] - int(bidx) * self.stride]
        return dst_arr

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
                proj.array[:] = as_np(kpt.projections.array[na:nb])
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
