from __future__ import annotations

from functools import cached_property
import numbers

import numpy as np

from gpaw.gpu import as_np
from gpaw.old.projections import Projections, serial_comm
from gpaw.response import ResponseContext, ResponseGroundStateAdapter, timer
from gpaw.response.pw_parallelization import Blocks1D

_STREAM_PSIT_THRESHOLD_BYTES = 64 * 1024**2


class _StreamingPsiTHG:
    """Lazy 2D view over IrreducibleKPoint.psit_hG for serial GS extraction.

    Streams only requested band slices from ``gs.kpt_u[myu].psit_nG`` on
    demand (using contiguous slice reads where possible) instead of Eagerly
    allocating and reading all ``(nh, nG)`` plane-wave coefficients upfront.
    """

    def __init__(self, gs: ResponseGroundStateAdapter,
                 myu_eu, myn_eurn, h_eurn, nh: int, nG: int, dtype):
        self._gs = gs
        self._nh = int(nh)
        self._nG = int(nG)
        self.shape = (self._nh, self._nG)
        self.ndim = 2
        self.size = self._nh * self._nG
        self.dtype = np.dtype(dtype)
        self._segments = []
        for myu, myn_rn, h_rn in zip(myu_eu, myn_eurn, h_eurn):
            if len(h_rn) > 0:
                self._segments.append(
                    (int(h_rn[0]), int(h_rn[-1]) + 1, int(myu),
                     np.asarray(myn_rn, dtype=int)))

    def __len__(self) -> int:
        return self._nh

    def _read_rows(self, h_idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(h_idx), self._nG), dtype=self.dtype)
        if len(h_idx) == 0 or self._nG == 0:
            return out
        for h_start, h_stop, myu, myn_rn in self._segments:
            pos = np.flatnonzero((h_idx >= h_start) & (h_idx < h_stop))
            if len(pos) == 0:
                continue
            psit_nG = self._gs.kpt_u[myu].psit_nG
            myn = myn_rn[h_idx[pos] - h_start]
            if len(myn) == 1:
                out[pos[0]] = as_np(psit_nG[int(myn[0])])
                continue
            order = (None if np.all(np.diff(myn) >= 0)
                     else np.argsort(myn, kind='mergesort'))
            myn_sorted = myn if order is None else myn[order]
            pos_sorted = pos if order is None else pos[order]
            breaks = np.flatnonzero(np.diff(myn_sorted) != 1) + 1
            starts = np.concatenate(([0], breaks))
            stops = np.concatenate((breaks, [len(myn_sorted)]))
            for r0, r1 in zip(starts, stops):
                b0 = int(myn_sorted[r0])
                b1 = int(myn_sorted[r1 - 1]) + 1
                if r1 - r0 == b1 - b0:
                    out[pos_sorted[r0:r1]] = as_np(psit_nG[b0:b1])
                else:
                    # Deduplicated / repeated band indices within a run
                    block = as_np(psit_nG[b0:b1])
                    out[pos_sorted[r0:r1]] = block[myn_sorted[r0:r1] - b0]
        return out

    def _parse_axis_index(self, idx, axis_len: int):
        """Parse an array/bool/list selector for a single axis."""
        if isinstance(idx, (bool, np.bool_)):
            return 'bool0d', bool(idx)
        if isinstance(idx, (list, tuple)) and len(idx) == 0:
            arr = np.empty(0, dtype=int)
        else:
            arr = np.asarray(idx)
        if arr.dtype == bool:
            if arr.ndim == 0:
                return 'bool0d', bool(arr)
            if arr.ndim == 1:
                if len(arr) != axis_len:
                    raise IndexError(
                        'boolean index did not match indexed array along '
                        f'axis 0; size of axis is {axis_len} but size of '
                        f'corresponding boolean axis is {arr.shape}')
                return 'fancy', (np.flatnonzero(arr), None, True)
            return 'bool_nd', arr
        if not np.issubdtype(arr.dtype, np.integer):
            raise IndexError(
                'arrays used as indices must be of integer (or boolean) type')
        if arr.ndim == 0:
            return 'scalar', int(arr)
        orig_shape = arr.shape
        flat = arr.astype(int, copy=False).ravel()
        flat = np.where(flat < 0, flat + axis_len, flat)
        if np.any((flat < 0) | (flat >= axis_len)):
            raise IndexError(
                f'index out of bounds for axis with size {axis_len}')
        return 'fancy', (flat, orig_shape, False)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            if len(item) == 0:
                return np.asarray(self)
            for x in item:
                if x is None or x is Ellipsis or isinstance(x, slice):
                    continue
                if isinstance(x, (bool, np.bool_)):
                    return np.asarray(self)[item]
                arr = np.asarray(x)
                if arr.dtype == bool and arr.ndim != 1:
                    return np.asarray(self)[item]
            # Expand Ellipsis at most once
            n_ell = sum(1 for x in item if x is Ellipsis)
            if n_ell > 1:
                raise IndexError(
                    "an index can only have a single ellipsis ('...')")
            n_axes = sum(
                1 for x in item if x is not None and x is not Ellipsis)
            if n_axes > 2:
                raise IndexError(
                    'too many indices for array: array is 2-dimensional, '
                    f'but {n_axes} were indexed')
            expanded = []
            for x in item:
                if x is Ellipsis:
                    expanded.extend([slice(None)] * (2 - n_axes))
                else:
                    expanded.append(x)
            while sum(1 for x in expanded if x is not None) < 2:
                expanded.append(slice(None))

            axis_pos = [i for i, x in enumerate(expanded) if x is not None]
            row_item = expanded[axis_pos[0]]
            col_item = expanded[axis_pos[1]]

            has_none = len(expanded) > 2
            row_is_scalar = (
                isinstance(row_item, numbers.Integral)
                and not isinstance(row_item, (bool, np.bool_)))
            if row_is_scalar or isinstance(row_item, slice):
                rows = self[row_item]
                if not has_none:
                    if row_is_scalar:
                        return rows[col_item]
                    return rows[(slice(None), col_item)]
                if row_is_scalar:
                    sub_idx = tuple(
                        x for i, x in enumerate(expanded) if i != axis_pos[0])
                else:
                    sub_idx = tuple(
                        slice(None) if i == axis_pos[0] else x
                        for i, x in enumerate(expanded))
                return rows[sub_idx]

            kind_r, parsed_r = self._parse_axis_index(row_item, self._nh)
            if kind_r == 'scalar':
                rows = self[parsed_r]
                if not has_none:
                    return rows[col_item]
                sub_idx = tuple(
                    x for i, x in enumerate(expanded) if i != axis_pos[0])
                return rows[sub_idx]
            if kind_r in ('bool0d', 'bool_nd'):
                return np.asarray(self)[tuple(expanded)]

            flat_r, r_shape, r_was_bool = parsed_r
            col_is_simple = (
                isinstance(col_item, slice)
                or (isinstance(col_item, numbers.Integral)
                    and not isinstance(col_item, (bool, np.bool_))))
            if col_is_simple:
                rows_2d = self._read_rows(flat_r)
                if r_shape is not None:
                    rows = rows_2d.reshape((*r_shape, self._nG))
                else:
                    rows = rows_2d
                if not has_none and r_shape is None:
                    return rows[(slice(None), col_item)]
                if not has_none:
                    return rows[(..., col_item)]
                if r_shape is not None and len(r_shape) > 1:
                    # Preserve multi-dim fancy row dims in expanded tuple
                    sub_list = []
                    for i, x in enumerate(expanded):
                        if i == axis_pos[0]:
                            sub_list.extend([slice(None)] * len(r_shape))
                        else:
                            sub_list.append(x)
                    return rows[tuple(sub_list)]
                sub_idx = tuple(
                    slice(None) if i == axis_pos[0] else x
                    for i, x in enumerate(expanded))
                return rows[sub_idx]

            # Both row and col are array/bool selectors
            kind_c, parsed_c = self._parse_axis_index(col_item, self._nG)
            if kind_c == 'scalar':
                rows_2d = self._read_rows(flat_r)
                rows = (rows_2d if r_shape is None
                        else rows_2d.reshape((*r_shape, self._nG)))
                if not has_none:
                    return rows[..., parsed_c]
                return np.asarray(self)[tuple(expanded)]
            if kind_c in ('bool0d', 'bool_nd'):
                return np.asarray(self)[tuple(expanded)]
            if has_none:
                return np.asarray(self)[tuple(expanded)]
            flat_c, c_shape, _ = parsed_c
            rows_2d = self._read_rows(flat_r)
            r_eff_shape = (len(flat_r),) if r_shape is None else r_shape
            c_eff_shape = (len(flat_c),) if c_shape is None else c_shape
            r_grid = np.arange(len(flat_r)).reshape(r_eff_shape)
            c_grid = flat_c.reshape(c_eff_shape)
            r_bcast, c_bcast = np.broadcast_arrays(r_grid, c_grid)
            return rows_2d[r_bcast, c_bcast]

        if item is Ellipsis:
            return np.asarray(self)
        if item is None:
            return np.asarray(self)[None]
        if isinstance(item, (bool, np.bool_)):
            if not item:
                return np.empty((0, self._nh, self._nG), dtype=self.dtype)
            return np.asarray(self)[None]
        if isinstance(item, numbers.Integral):
            h = int(item)
            if h < 0:
                h += self._nh
            if h < 0 or h >= self._nh:
                raise IndexError(
                    f'index {item} out of bounds for axis 0 with size '
                    f'{self._nh}')
            for h_start, h_stop, myu, myn_rn in self._segments:
                if h_start <= h < h_stop:
                    return np.asarray(
                        as_np(self._gs.kpt_u[myu].psit_nG[
                            int(myn_rn[h - h_start])]),
                        dtype=self.dtype)
            raise IndexError(item)
        if isinstance(item, slice):
            start, stop, step = item.indices(self._nh)
            h_idx = np.arange(start, stop, step, dtype=int)
            return self._read_rows(h_idx)

        kind, parsed = self._parse_axis_index(item, self._nh)
        if kind == 'bool0d':
            if not parsed:
                return np.empty((0, self._nh, self._nG), dtype=self.dtype)
            return np.asarray(self)[None]
        if kind == 'bool_nd':
            if parsed.shape != self.shape:
                raise IndexError(
                    'boolean index did not match indexed array along '
                    f'axis 0; size of axis is {self._nh} but size of '
                    f'corresponding boolean axis is {parsed.shape}')
            return np.asarray(self)[parsed]
        if kind == 'scalar':
            return self[parsed]
        flat_idx, orig_shape, _ = parsed
        rows = self._read_rows(flat_idx)
        if orig_shape is not None:
            return rows.reshape((*orig_shape, self._nG))
        return rows

    def __array__(self, dtype=None, copy=None):
        arr = self._read_rows(np.arange(self._nh, dtype=int))
        if dtype is not None:
            return np.asarray(arr, dtype=dtype)
        return arr


class IrreducibleKPoint:
    """Irreducible k-point data pertaining to a certain set of transitions."""

    def __init__(self, ik, eps_h, f_h, Ph, psit_hG, h_myt):
        """Construct the IrreducibleKPoint data object.

        The data is indexed by the composite band and spin index h = (n, s),
        which can be unfolded to the local transition index myt.
        """
        self.ik = ik             # Irreducible k-point index
        self.eps_h = eps_h       # Eigenvalues
        self.f_h = f_h           # Occupation numbers
        self.Ph = Ph             # PAW projections
        self.psit_hG = psit_hG   # Pseudo wave function plane-wave components
        self.h_myt = h_myt       # myt -> h index mapping

    @cached_property
    def nh(self):
        nh = len(self.eps_h)
        assert len(self.f_h) == nh
        assert self.Ph.nbands == nh
        assert len(self.psit_hG) == nh

        return nh

    @property
    def eps_myt(self):
        return self.eps_h[self.h_myt]

    @property
    def f_myt(self):
        return self.f_h[self.h_myt]

    def projectors_in_transition_index(self, Ph):
        Pmyt = Ph.new(nbands=len(self.h_myt), bcomm=None)
        Pmyt.array[:] = Ph.array[self.h_myt]
        return Pmyt


class KohnShamKPointPair:
    """Data of pairs of Kohn-Sham orbital pertaining to transitions k -> k'."""

    def __init__(self, K1, K2, ikpt1, ikpt2, transitions, tblocks):
        """Construct the KohnShamKPointPair from the k-point data of k and k'.

        K1, K2 : int, int
            k-point indices of k and k'
        ikpt1, ikpt2 : IrreducibleKPoint, IrreducibleKPoint
            k-point data of the two specific k-points in the irreducible part
            of the BZ which are related to K1 and K2 by symmetry respectively.
        """

        self.K1 = K1
        self.K2 = K2
        self.ikpt1 = ikpt1
        self.ikpt2 = ikpt2
        self.transitions = transitions
        self.tblocks = tblocks

    def get_all(self, in_mytx):
        """Get a certain data array with all transitions"""
        return self.tblocks.all_gather(in_mytx)

    @property
    def deps_myt(self):
        return self.ikpt2.eps_myt - self.ikpt1.eps_myt

    @property
    def df_myt(self):
        return self.ikpt2.f_myt - self.ikpt1.f_myt

    def get_local_band_indices(self):
        n1_t, n2_t = self.transitions.get_band_indices()
        n1_myt = n1_t[self.tblocks.myslice]
        n2_myt = n2_t[self.tblocks.myslice]
        return n1_myt, n2_myt

    def get_local_spin_indices(self):
        s1_t, s2_t = self.transitions.get_spin_indices()
        s1_myt = s1_t[self.tblocks.myslice]
        s2_myt = s2_t[self.tblocks.myslice]
        return s1_myt, s2_myt

    def get_local_intraband_mask(self):
        intraband_t = self.transitions.get_intraband_mask()
        return intraband_t[self.tblocks.myslice]


class KohnShamKPointPairExtractor:
    """Functionality to extract KohnShamKPointPairs from a
    ResponseGroundStateAdapter."""

    def __init__(self, gs, context, *,
                 transitions_blockcomm, kpts_blockcomm):
        """
        Parameters
        ----------
        gs : ResponseGroundStateAdapter
        context : ResponseContext
        transitions_blockcomm : gpaw.mpi.Communicator
            Communicator to distribute band and spin transitions
        kpts_blockcomm : gpaw.mpi.Communicator
            Communicator over which the k-point are distributed
        """
        assert isinstance(gs, ResponseGroundStateAdapter)
        self.gs = gs
        assert isinstance(context, ResponseContext)
        self.context = context

        if self.gs.is_parallelized():
            assert self.context.comm is self.gs.world
            # We assume no grid-parallelization in `map_who_has()`
            assert self.gs.gd.comm.size == 1  # wave functions
            assert self.gs.finegd.comm.size == 1  # density

        self.transitions_blockcomm = transitions_blockcomm
        self.kpts_blockcomm = kpts_blockcomm

        # Prepare to distribute transitions
        self.tblocks = None

        # Prepare to redistribute kptdata
        self.rrequests = []
        self.srequests = []
        self.lazy_psit = False

    @timer('Get Kohn-Sham pairs')
    def get_kpoint_pairs(self, k1_pc, k2_pc,
                         transitions) -> KohnShamKPointPair | None:
        """Get all pairs of Kohn-Sham orbitals for transitions k -> k'

        (n1_t, k1_p, s1_t) -> (n2_t, k2_p, s2_t)

        Here, t is a composite band and spin transition index accounted for by
        the input PairTransitions object, whereas p indexes the k-point that
        each rank of the k-point block communicator needs to extract."""
        assert k1_pc.shape == k2_pc.shape

        # Distribute transitions and extract data for transitions in
        # this process' block
        self.tblocks = Blocks1D(self.transitions_blockcomm, len(transitions))

        K1, ikpt1 = self.get_kpoints(k1_pc, transitions.n1_t, transitions.s1_t)
        K2, ikpt2 = self.get_kpoints(k2_pc, transitions.n2_t, transitions.s2_t)

        # The process might not have a Kohn-Sham k-point pair to return, due to
        # the distribution over kpts_blockcomm
        if self.kpts_blockcomm.rank not in range(len(k1_pc)):
            return None

        assert K1 is not None and ikpt1 is not None
        assert K2 is not None and ikpt2 is not None

        return KohnShamKPointPair(K1, K2, ikpt1, ikpt2,
                                  transitions, self.tblocks)

    def get_kpoints(self, k_pc, n_t, s_t):
        """Get the process' own k-point data and help other processes
        extracting theirs."""
        assert len(n_t) == len(s_t)
        assert len(k_pc) <= self.kpts_blockcomm.size

        # Use the data extraction factory to extract the kptdata
        kptdata = self.extract_kptdata(k_pc, n_t, s_t)

        if self.kpts_blockcomm.rank not in range(len(k_pc)):
            return None, None  # The process has no data of its own

        assert kptdata is not None
        K = kptdata[0]
        ikpt = IrreducibleKPoint(*kptdata[1:])

        return K, ikpt

    @timer('Extracting data from the ground state calculator object')
    def extract_kptdata(self, k_pc, n_t, s_t):
        """Extract the input data needed to construct the IrreducibleKPoints.
        """
        if self.gs.is_parallelized():
            return self.parallel_extract_kptdata(k_pc, n_t, s_t)
        else:
            return self.serial_extract_kptdata(k_pc, n_t, s_t)
            # Useful for debugging:
            # return self.parallel_extract_kptdata(k_pc, n_t, s_t)

    def parallel_extract_kptdata(self, k_pc, n_t, s_t):
        """Extract the k-point data from a parallelized calculator."""
        (myK, myik, myu_eu,
         myn_eueh, ik_r2,
         nrh_r2, eh_eur2reh,
         rh_eur2reh, h_r1rh,
         h_myt) = self.get_parallel_extraction_protocol(k_pc, n_t, s_t)

        (eps_r1rh, f_r1rh,
         P_r1rhI, psit_r1rhG,
         eps_r2rh, f_r2rh,
         P_r2rhI, psit_r2rhG) = self.allocate_transfer_arrays(myik, nrh_r2,
                                                              ik_r2, h_r1rh)

        # Do actual extraction
        for myu, myn_eh, eh_r2reh, rh_r2reh in zip(myu_eu, myn_eueh,
                                                   eh_eur2reh, rh_eur2reh):

            eps_eh, f_eh, P_ehI = self.extract_wfs_data(myu, myn_eh)

            for r2, (eh_reh, rh_reh) in enumerate(zip(eh_r2reh, rh_r2reh)):
                if eh_reh:
                    eps_r2rh[r2][rh_reh] = eps_eh[eh_reh]
                    f_r2rh[r2][rh_reh] = f_eh[eh_reh]
                    P_r2rhI[r2][rh_reh] = P_ehI[eh_reh]

            # Wavefunctions are heavy objects which can only be extracted
            # for one band index at a time, handle them separately
            self.add_wave_function(myu, myn_eh, eh_r2reh,
                                   rh_r2reh, psit_r2rhG)

        self.distribute_extracted_data(eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG,
                                       eps_r2rh, f_r2rh, P_r2rhI, psit_r2rhG)

        # Some processes may not have to return a k-point
        if myik is None:
            data = None
        else:
            eps_h, f_h, Ph, psit_hG = self.collect_kptdata(
                myik, h_r1rh, eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG)
            data = myK, myik, eps_h, f_h, Ph, psit_hG, h_myt

        # Wait for communication to finish
        with self.context.timer('Waiting to complete mpi.send'):
            while self.srequests:
                self.context.comm.wait(self.srequests.pop(0))
        del eps_r2rh, f_r2rh, P_r2rhI, psit_r2rhG

        return data

    @timer('Create data extraction protocol')
    def get_parallel_extraction_protocol(self, k_pc, n_t, s_t):
        """Figure out how to extract data efficiently in parallel."""
        comm = self.context.comm
        get_extraction_info = self.create_get_extraction_info()

        # (K, ik) for each process
        mykpt = (None, None)

        # Extraction protocol
        myu_eu = []
        myn_eueh = []

        # Data distribution protocol
        nrh_r2 = np.zeros(comm.size, dtype=int)
        ik_r2 = [None for _ in range(comm.size)]
        eh_eur2reh = []
        rh_eur2reh = []
        h_r1rh = [list([]) for _ in range(comm.size)]

        # h to t index mapping
        t_myt = self.tblocks.myslice
        n_myt, s_myt = n_t[t_myt], s_t[t_myt]
        h_myt = np.empty(self.tblocks.nlocal, dtype=int)

        nt = len(n_t)
        assert nt == len(s_t)
        t_t = np.arange(nt)
        nh = 0
        for p, k_c in enumerate(k_pc):  # p indicates the receiving process
            K = self.gs.kpoints.kptfinder.find(k_c)
            ik = self.gs.kd.bz2ibz_k[K]
            for r2 in range(p * self.tblocks.blockcomm.size,
                            min((p + 1) * self.tblocks.blockcomm.size,
                                comm.size)):
                ik_r2[r2] = ik

            if p == self.kpts_blockcomm.rank:
                mykpt = (K, ik)

            # Find out who should store the data in KSKPpoint
            r2_t, myt_t = self.map_who_has(p, t_t)

            # Find out how to extract data
            # In the ground state, kpts are indexed by u=(s, k)
            for s in set(s_t):
                thiss_myt = s_myt == s
                thiss_t = s_t == s
                t_ct = t_t[thiss_t]
                n_ct = n_t[thiss_t]
                r2_ct = r2_t[t_ct]

                # Find out where data is in GS
                u = ik * self.gs.nspins + s
                myu, r1_ct, myn_ct = get_extraction_info(u, n_ct, r2_ct)

                # If the process is extracting or receiving data,
                # figure out how to do so
                if comm.rank in np.append(r1_ct, r2_ct):
                    # Does this process have anything to send?
                    thisr1_ct = r1_ct == comm.rank
                    if np.any(thisr1_ct):
                        eh_r2reh = [list([]) for _ in range(comm.size)]
                        rh_r2reh = [list([]) for _ in range(comm.size)]
                        # Find composite indeces h = (n, s)
                        n_et = n_ct[thisr1_ct]
                        n_eh = np.unique(n_et)
                        # Find composite local band indeces
                        myn_eh = np.unique(myn_ct[thisr1_ct])

                        # Where to send the data
                        r2_et = r2_ct[thisr1_ct]
                        for r2 in np.unique(r2_et):
                            thisr2_et = r2_et == r2
                            # What ns are the process sending?
                            n_reh = np.unique(n_et[thisr2_et])
                            eh_reh = np.searchsorted(n_eh, n_reh).tolist()
                            # How to send it
                            eh_r2reh[r2] = eh_reh
                            nreh = len(eh_reh)
                            rh_r2reh[r2] = np.arange(nreh) + nrh_r2[r2]
                            nrh_r2[r2] += nreh

                        myu_eu.append(myu)
                        myn_eueh.append(myn_eh)
                        eh_eur2reh.append(eh_r2reh)
                        rh_eur2reh.append(rh_r2reh)

                    # Does this process have anything to receive?
                    thisr2_ct = r2_ct == comm.rank
                    if np.any(thisr2_ct):
                        # Find unique composite indeces h = (n, s)
                        n_rt = n_ct[thisr2_ct]
                        n_rn = np.unique(n_rt)
                        nrn = len(n_rn)
                        h_rn = np.arange(nrn) + nh
                        nh += nrn

                        # Where to get the data from
                        r1_rt = r1_ct[thisr2_ct]
                        for r1 in np.unique(r1_rt):
                            thisr1_rt = r1_rt == r1
                            # What ns are the process getting?
                            n_reh = np.unique(n_rt[thisr1_rt])
                            h_idx = h_rn[np.searchsorted(n_rn, n_reh)]
                            h_r1rh[r1].extend(h_idx.tolist())

                        # Vectorized h to t mapping for this spin
                        if np.any(thiss_myt):
                            n_sub = n_myt[thiss_myt]
                            pos = np.searchsorted(n_rn, n_sub)
                            valid = (pos < nrn) & (
                                n_rn[np.minimum(pos, max(0, nrn - 1))]
                                == n_sub)
                            if np.any(valid):
                                sub_idx = np.flatnonzero(thiss_myt)[valid]
                                h_myt[sub_idx] = h_rn[pos[valid]]

        return (*mykpt, myu_eu, myn_eueh, ik_r2, nrh_r2,
                eh_eur2reh, rh_eur2reh, h_r1rh, h_myt)

    def create_get_extraction_info(self):
        """Creator component of the extraction information factory."""
        if self.gs.is_parallelized():
            return self.get_parallel_extraction_info
        else:
            return self.get_serial_extraction_info

    @staticmethod
    def get_serial_extraction_info(u, n_ct, r2_ct):
        """Figure out where to extract the data from in the gs calc"""
        # Let the process extract its own data
        myu = u  # The process has access to all data
        r1_ct = r2_ct
        myn_ct = n_ct

        return myu, r1_ct, myn_ct

    def get_parallel_extraction_info(self, u, n_ct, *unused):
        """Figure out where to extract the data from in the gs calc"""
        gs = self.gs
        # Find out where data is in GS
        k, s = divmod(u, gs.nspins)
        kptrank, myu = gs.kd.who_has(k, s)
        r1_ct, myn_ct = [], []
        for n in n_ct:
            bandrank, myn = gs.bd.who_has(n)
            # XXX this will fail when using non-standard nesting
            # of communicators.
            r1 = (kptrank * gs.gd.comm.size * gs.bd.comm.size
                  + bandrank * gs.gd.comm.size)
            r1_ct.append(r1)
            myn_ct.append(myn)

        return myu, np.array(r1_ct), np.array(myn_ct)

    @timer('Allocate transfer arrays')
    def allocate_transfer_arrays(self, myik, nrh_r2, ik_r2, h_r1rh):
        """Allocate arrays for intermediate storage of data."""
        kptex = self.gs.kpt_u[0]
        Pshape = kptex.projections.array.shape
        Pdtype = kptex.projections.matrix.dtype
        psitdtype = kptex.psit.array.dtype

        # Number of h-indeces to receive
        nrh_r1 = [len(h_rh) for h_rh in h_r1rh]

        # if self.kpts_blockcomm.rank in range(len(ik_p)):
        if myik is not None:
            ng = self.gs.global_pd.ng_q[myik]
            eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG = [], [], [], []
            for nrh in nrh_r1:
                if nrh >= 1:
                    eps_r1rh.append(np.empty(nrh))
                    f_r1rh.append(np.empty(nrh))
                    P_r1rhI.append(np.empty((nrh,) + Pshape[1:], dtype=Pdtype))
                    psit_r1rhG.append(np.empty((nrh, ng), dtype=psitdtype))
                else:
                    eps_r1rh.append(None)
                    f_r1rh.append(None)
                    P_r1rhI.append(None)
                    psit_r1rhG.append(None)
        else:
            eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG = None, None, None, None

        eps_r2rh, f_r2rh, P_r2rhI, psit_r2rhG = [], [], [], []
        for nrh, ik in zip(nrh_r2, ik_r2):
            if nrh:
                eps_r2rh.append(np.empty(nrh))
                f_r2rh.append(np.empty(nrh))
                P_r2rhI.append(np.empty((nrh,) + Pshape[1:], dtype=Pdtype))
                ng = self.gs.global_pd.ng_q[ik]
                psit_r2rhG.append(np.empty((nrh, ng), dtype=psitdtype))
            else:
                eps_r2rh.append(None)
                f_r2rh.append(None)
                P_r2rhI.append(None)
                psit_r2rhG.append(None)

        return (eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG,
                eps_r2rh, f_r2rh, P_r2rhI, psit_r2rhG)

    def map_who_has(self, p, t_t):
        """Convert k-point and transition index to global world rank
        and local transition index"""
        trank_t, myt_t = np.divmod(t_t, self.tblocks.blocksize)
        return p * self.tblocks.blockcomm.size + trank_t, myt_t

    @timer('Extracting eps, f and P_I from wfs')
    def extract_wfs_data(self, myu, myn_eh):
        kpt = self.gs.kpt_u[myu]
        # Get eig and occ
        eps_eh, f_eh = kpt.eps_n[myn_eh], kpt.f_n[myn_eh] / kpt.weight

        # Get projections
        assert kpt.projections.atom_partition.comm.size == 1
        if (isinstance(myn_eh, (list, tuple, np.ndarray))
                and len(myn_eh) > 0
                and myn_eh[-1] - myn_eh[0] + 1 == len(myn_eh)
                and (len(myn_eh) == 1 or np.all(np.diff(myn_eh) == 1))):
            P_ehI = as_np(
                kpt.projections.array[int(myn_eh[0]):int(myn_eh[-1]) + 1])
        else:
            P_ehI = as_np(kpt.projections.array[myn_eh])

        return eps_eh, f_eh, P_ehI

    @timer('Extracting wave function from wfs')
    def add_wave_function(self, myu, myn_eh,
                          eh_r2reh, rh_r2reh, psit_r2rhG):
        """Add the plane wave coefficients of the smooth part of
        the wave function to the psit_r2rtG arrays."""
        kpt = self.gs.kpt_u[myu]

        for eh_reh, rh_reh, psit_rhG in zip(eh_r2reh, rh_r2reh, psit_r2rhG):
            if eh_reh:
                for eh, rh in zip(eh_reh, rh_reh):
                    psit_rhG[rh] = as_np(kpt.psit_nG[myn_eh[eh]])

    @timer('Distributing kptdata')
    def distribute_extracted_data(self, eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG,
                                  eps_r2rh, f_r2rh, P_r2rhI, psit_r2rhG):
        """Send the extracted data to appropriate destinations"""
        comm = self.context.comm
        # Store the data extracted by the process itself
        rank = comm.rank
        # Check if there is actually some data to store
        if eps_r2rh[rank] is not None:
            eps_r1rh[rank] = eps_r2rh[rank]
            f_r1rh[rank] = f_r2rh[rank]
            P_r1rhI[rank] = P_r2rhI[rank]
            psit_r1rhG[rank] = psit_r2rhG[rank]

        # Receive data
        if eps_r1rh is not None:  # The process may not be receiving anything
            for r1, (eps_rh, f_rh,
                     P_rhI, psit_rhG) in enumerate(zip(eps_r1rh, f_r1rh,
                                                       P_r1rhI, psit_r1rhG)):
                # Check if there is any data to receive
                if r1 != rank and eps_rh is not None:
                    rreq1 = comm.receive(eps_rh, r1, tag=201, block=False)
                    rreq2 = comm.receive(f_rh, r1, tag=202, block=False)
                    rreq3 = comm.receive(P_rhI, r1, tag=203, block=False)
                    rreq4 = comm.receive(psit_rhG, r1, tag=204, block=False)
                    self.rrequests += [rreq1, rreq2, rreq3, rreq4]

        # Send data
        for r2, (eps_rh, f_rh,
                 P_rhI, psit_rhG) in enumerate(zip(eps_r2rh, f_r2rh,
                                                   P_r2rhI, psit_r2rhG)):
            # Check if there is any data to send
            if r2 != rank and eps_rh is not None:
                sreq1 = comm.send(eps_rh, r2, tag=201, block=False)
                sreq2 = comm.send(f_rh, r2, tag=202, block=False)
                sreq3 = comm.send(P_rhI, r2, tag=203, block=False)
                sreq4 = comm.send(psit_rhG, r2, tag=204, block=False)
                self.srequests += [sreq1, sreq2, sreq3, sreq4]

        with self.context.timer('Waiting to complete mpi.receive'):
            while self.rrequests:
                comm.wait(self.rrequests.pop(0))

    @timer('Collecting kptdata')
    def collect_kptdata(self, myik, h_r1rh,
                        eps_r1rh, f_r1rh, P_r1rhI, psit_r1rhG):
        """From the extracted data, collect the IrreducibleKPoint data arrays
        """
        # Allocate data arrays
        maxh_r1 = [max(h_rh) for h_rh in h_r1rh if h_rh]
        if maxh_r1:
            nh = max(maxh_r1) + 1
        else:  # Carry around empty arrays
            assert self.tblocks.a == self.tblocks.b
            nh = 0
        eps_h = np.empty(nh)
        f_h = np.empty(nh)
        Ph = self.new_projections(nh)
        psit_hG = self.new_wfs(nh, self.gs.global_pd.ng_q[myik])

        # Store extracted data in the arrays
        for (h_rh, eps_rh,
             f_rh, P_rhI, psit_rhG) in zip(h_r1rh, eps_r1rh,
                                           f_r1rh, P_r1rhI, psit_r1rhG):
            if h_rh:
                eps_h[h_rh] = eps_rh
                f_h[h_rh] = f_rh
                Ph.array[h_rh] = P_rhI
                psit_hG[h_rh] = psit_rhG

        return eps_h, f_h, Ph, psit_hG

    def new_projections(self, nh):
        proj = self.gs.kpt_u[0].projections
        # We have to initialize the projections by hand, because
        # Projections.new() interprets nbands == 0 to imply that it should
        # inherit the preexisting number of bands...
        return Projections(nh, proj.nproj_a, proj.atom_partition, serial_comm,
                           proj.collinear, proj.spin, proj.matrix.dtype)

    def new_wfs(self, nh, nG):
        assert self.gs.dtype == self.gs.kpt_u[0].psit.array.dtype
        return np.empty((nh, nG), self.gs.dtype)

    def serial_extract_kptdata(self, k_pc, n_t, s_t):
        """Extract the k-point data from a serial calculator.

        Since all the processes can access all of the data, each process
        extracts the data of its own k-point without any need for
        communication."""
        if self.kpts_blockcomm.rank not in range(len(k_pc)):
            # No data to extract
            return None

        # Find k-point indeces
        k_c = k_pc[self.kpts_blockcomm.rank]
        K = self.gs.kpoints.kptfinder.find(k_c)
        ik = self.gs.kd.bz2ibz_k[K]

        (myu_eu, myn_eurn, nh,
         h_eurn, h_myt) = self.get_serial_extraction_protocol(ik, n_t, s_t)

        # Allocate transfer arrays
        eps_h = np.empty(nh)
        f_h = np.empty(nh)
        Ph = self.new_projections(nh)
        assert self.gs.dtype == self.gs.kpt_u[0].psit.array.dtype
        itemsize = np.dtype(self.gs.dtype).itemsize
        nG = self.gs.pd.ng_q[ik]
        stream_wfs = (self.lazy_psit
                      or (nh * nG * itemsize > _STREAM_PSIT_THRESHOLD_BYTES))
        if stream_wfs:
            psit_hG = _StreamingPsiTHG(
                self.gs, myu_eu, myn_eurn, h_eurn, nh, nG, self.gs.dtype)
        else:
            psit_hG = self.new_wfs(nh, nG)

        # Extract data from the ground state
        for myu, myn_rn, h_rn in zip(myu_eu, myn_eurn, h_eurn):
            kpt = self.gs.kpt_u[myu]
            contiguous = (len(myn_rn) > 0
                          and myn_rn[-1] - myn_rn[0] + 1 == len(myn_rn)
                          and (len(myn_rn) == 1
                               or np.all(np.diff(myn_rn) == 1)))
            band_slice = (slice(int(myn_rn[0]), int(myn_rn[-1]) + 1)
                          if contiguous else None)
            with self.context.timer('Extracting eps, f and P_I from wfs'):
                eps_h[h_rn] = kpt.eps_n[myn_rn]
                f_h[h_rn] = kpt.f_n[myn_rn] / kpt.weight
                if band_slice is not None:
                    Ph.array[h_rn] = as_np(kpt.projections.array[band_slice])
                else:
                    Ph.array[h_rn] = as_np(kpt.projections.array[myn_rn])
            if not stream_wfs and len(myn_rn) > 0:
                with self.context.timer('Extracting wave function from wfs'):
                    psit_nG = kpt.psit_nG
                    if band_slice is not None:
                        psit_hG[h_rn] = as_np(psit_nG[band_slice])
                    else:
                        breaks = np.flatnonzero(np.diff(myn_rn) != 1) + 1
                        starts = np.concatenate(([0], breaks))
                        stops = np.concatenate((breaks, [len(myn_rn)]))
                        for r0, r1 in zip(starts, stops):
                            b0 = int(myn_rn[r0])
                            b1 = int(myn_rn[r1 - 1]) + 1
                            psit_hG[h_rn[r0:r1]] = as_np(psit_nG[b0:b1])

        return K, ik, eps_h, f_h, Ph, psit_hG, h_myt

    @timer('Create data extraction protocol')
    def get_serial_extraction_protocol(self, ik, n_t, s_t):
        """Figure out how to extract data efficiently in serial."""

        # Only extract the transitions handled by the process itself
        t_myt = self.tblocks.myslice
        n_myt = n_t[t_myt]
        s_myt = s_t[t_myt]

        # In the ground state, kpts are indexed by u=(s, k)
        myu_eu = []
        myn_eurn = []
        nh = 0
        h_eurn = []
        h_myt = np.empty(self.tblocks.nlocal, dtype=int)
        for s in set(s_myt):
            thiss_myt = s_myt == s
            n_ct = n_myt[thiss_myt]

            # Find unique composite h = (n, u) indeces
            n_rn = np.unique(n_ct)
            nrn = len(n_rn)
            h_rn = np.arange(nrn) + nh
            h_eurn.append(h_rn)
            nh += nrn

            # Vectorized mapping between h and the transition index
            h_myt[thiss_myt] = h_rn[np.searchsorted(n_rn, n_ct)]

            # Find out where data is
            u = ik * self.gs.nspins + s
            # The process has access to all data
            myu = u
            myn_rn = n_rn

            myu_eu.append(myu)
            myn_eurn.append(myn_rn)

        return myu_eu, myn_eurn, nh, h_eurn, h_myt
