from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable

import numpy as np

from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArrays, AtomDistribution
from gpaw.core.atom_centered_functions import UGAtomCenteredFunctions
from gpaw.core.uniform_grid import UGDesc
from gpaw.setup import Setups


_FD_PHIT_CACHE_MAX_BYTES = 32 * 1024 * 1024


def _estimate_fd_acf_bytes(acf) -> int:
    """Estimate memory in bytes held by an FD UGAtomCenteredFunctions LFC."""
    lfc = getattr(acf, '_lfc', None)
    if lfc is None:
        return 0
    total = 0
    A_Wgm = getattr(lfc, 'A_Wgm', None)
    if A_Wgm is not None:
        for arr in A_Wgm:
            total += int(getattr(arr, 'nbytes', 0))
    else:
        for sphere in getattr(lfc, 'sphere_a', ()):
            arrs = getattr(sphere, 'A_wgm', None)
            if arrs is not None:
                for arr in arrs:
                    total += int(getattr(arr, 'nbytes', 0))
    for attr in ('G_B', 'W_B', 'M_W', 'phase_qW'):
        arr = getattr(lfc, attr, None)
        if arr is not None:
            total += int(getattr(arr, 'nbytes', 0))
    if getattr(acf, 'xp', np) is not np:
        # Account for mirrored GPU LFC arenas (A_gm, GB1, nGBcum, phase_k).
        total *= 2
    return total


def _is_fd_cache_key(k) -> bool:
    return isinstance(k, tuple) and bool(k) and k[0] in ('fd', 'fd_sub')


def _fd_cache_total_bytes(phit_cache: dict) -> int:
    """Return total cached FD partial-wave LFC bytes across all FD entries."""
    total = 0
    for k, slots in phit_cache.items():
        if _is_fd_cache_key(k):
            for _pos, acf in slots:
                total += _estimate_fd_acf_bytes(acf)
    return total


def _evict_fd_cache_to_budget(phit_cache: dict,
                              keep_key,
                              max_bytes: int,
                              comm=None,
                              all_zero_budget: bool = False) -> None:
    """Collectively evict oldest FD cache entries to stay within budget.

    Drops *keep_key* as well if it still exceeds *max_bytes* on any rank after
    all older FD entries have been evicted, so oversized entries cannot remain
    pinned above the budget.
    """
    if all_zero_budget or max_bytes < 0:
        stale = [k for k in phit_cache if _is_fd_cache_key(k)]
        for k in stale:
            del phit_cache[k]
        return
    while True:
        total = _fd_cache_total_bytes(phit_cache)
        local_over = 1 if total > max_bytes else 0
        if comm is not None and comm.size > 1:
            any_over = int(comm.max_scalar(float(local_over)))
        else:
            any_over = local_over
        if not any_over:
            break
        victim = None
        for k in phit_cache:
            if k != keep_key and _is_fd_cache_key(k):
                victim = k
                break
        if victim is not None:
            del phit_cache[victim]
            continue
        if keep_key in phit_cache:
            del phit_cache[keep_key]
        break


def _sync_acf_atomdist(acf, atomdist) -> None:
    """Keep cached ACF atomdist and layout synced with migrated LFC ranks."""
    if atomdist is not acf._atomdist:
        acf._atomdist = atomdist
        if acf._layout is not None:
            acf._layout = acf._layout.new(atomdist=atomdist)


def _evict_cache_entries(phit_cache: dict,
                         cache_key,
                         cell_key,
                         phit_cache_maxsize: int) -> None:
    stale = [k for k in phit_cache if len(k) >= 3 and k[2] != cell_key]
    for k in stale:
        del phit_cache[k]
    if isinstance(phit_cache, OrderedDict):
        phit_cache.move_to_end(cache_key)
        while len(phit_cache) > max(1, phit_cache_maxsize):
            phit_cache.popitem(last=False)
    else:
        while len(phit_cache) > max(1, phit_cache_maxsize):
            del phit_cache[next(iter(phit_cache))]


def _normalize_shared_kpts(kpts_kc) -> tuple[tuple[float, float, float], ...]:
    seen = set()
    out = []
    for k in kpts_kc:
        kt = (float(k[0]), float(k[1]), float(k[2]))
        if kt not in seen:
            seen.add(kt)
            out.append(kt)
    return tuple(out)


def _move_wave_functions_fd_cached(
        oldrelpos_ac: np.ndarray,
        newrelpos_ac: np.ndarray,
        P_ani: AtomArrays,
        psit_nX: XArray,
        setups: Setups,
        phit_cache: dict,
        phit_cache_maxsize: int,
        fd_cache_max_bytes: int = _FD_PHIT_CACHE_MAX_BYTES,
        kpts_kc=None,
        get_kpts_kc: Callable | None = None) -> None:
    """FD wave-function move using a byte-bounded partial-wave LFC cache.

    When *kpts_kc* (or *get_kpts_kc*) supplies the rank's unique k-points,
    a single multi-k-point ``UGAtomCenteredFunctions`` LFC shares all real
    spline volumes, grid segments, and communication metadata across every
    k-point and spin on the rank, indexing per-k-point periodic-image Bloch
    phases via ``q``. Retaining both the ``old`` and ``new`` position LFCs
    allows step ``t + 1`` to reuse step ``t``'s ``new`` LFC as its ``old``
    LFC while recycling the stale slot in place. Entries exceeding the
    per-rank byte budget fall back collectively to the single in-place path.
    """
    desc = psit_nX.desc
    atomdist = P_ani.layout.atomdist
    comm = desc.comm
    cell_key = tuple(float(c) for c in desc.cell_cv.ravel())
    kpt_tuple = (float(desc.kpt_c[0]),
                 float(desc.kpt_c[1]),
                 float(desc.kpt_c[2]))

    use_ug_acf = isinstance(desc, UGDesc)
    shared_kpts = None
    if use_ug_acf:
        if kpts_kc is not None:
            shared_kpts = _normalize_shared_kpts(kpts_kc)
        elif get_kpts_kc is not None:
            raw_kpts = get_kpts_kc(desc.dtype)
            if raw_kpts:
                shared_kpts = _normalize_shared_kpts(raw_kpts)

    if shared_kpts and kpt_tuple in shared_kpts:
        q_idx = shared_kpts.index(kpt_tuple)
        kpts_for_lfc = np.asarray(shared_kpts, dtype=float)
        kpt_key: object = ('shared', shared_kpts)
    else:
        q_idx = 0
        kpts_for_lfc = None
        kpt_key = kpt_tuple

    old_arr = np.asarray(oldrelpos_ac, dtype=float)
    new_arr = np.asarray(newrelpos_ac, dtype=float)

    # Exact pre-wrap displacement test (no tolerance: periodic image crossings
    # alter Bloch phases even when wrapped fractional coordinates coincide).
    # Both old_arr and new_arr are replicated across comm, so subset selection
    # is automatically collective with zero MPI communication.
    moved_mask = np.any(old_arr != new_arr, axis=1)
    n_atoms = len(old_arr)
    n_moved = int(np.count_nonzero(moved_mask))
    if n_moved == 0:
        return

    use_subset = (0 < n_moved < n_atoms and n_moved * 4 <= n_atoms * 3)
    if use_subset:
        moved_atoms: tuple[int, ...] | None = tuple(
            int(a) for a in np.flatnonzero(moved_mask))
        work_old = np.ascontiguousarray(old_arr[moved_mask])
        work_new = np.ascontiguousarray(new_arr[moved_mask])
        work_setups = [setups[a] for a in moved_atoms]
        work_atomdist = AtomDistribution(
            np.asarray(atomdist.rank_a, dtype=int)[moved_mask],
            atomdist.comm)
        cache_key: tuple = (
            'fd_sub',
            kpt_key,
            cell_key,
            moved_atoms,
            tuple(int(n) for n in desc.size_c),
            tuple(bool(p) for p in desc.pbc_c),
            desc.dtype,
            comm.size,
            comm.rank,
            tuple(int(n) for n in desc.start_c),
            tuple(int(n) for n in desc.end_c),
            tuple(id(s) for s in work_setups),
            psit_nX.xp is np,
            id(psit_nX.xp),
        )
    else:
        moved_atoms = None
        work_old = old_arr
        work_new = new_arr
        work_setups = setups
        work_atomdist = atomdist
        cache_key = (
            'fd',
            kpt_key,
            cell_key,
            tuple(int(n) for n in desc.size_c),
            tuple(bool(p) for p in desc.pbc_c),
            desc.dtype,
            comm.size,
            comm.rank,
            tuple(int(n) for n in desc.start_c),
            tuple(int(n) for n in desc.end_c),
            tuple(id(s) for s in work_setups),
            psit_nX.xp is np,
            id(psit_nX.xp),
        )

    same_pos = False

    if comm.size > 1:
        b_min = int(comm.min_scalar(float(fd_cache_max_bytes)))
        b_max = int(comm.max_scalar(float(fd_cache_max_bytes)))
        # Uniform positive budget: enforce communicator-wide minimum across all
        # ranks. Heterogeneous budgets (e.g. per-rank unit test budgets) still
        # synchronize admission/eviction collectively via comm.max_scalar.
        eff_max_bytes = b_min if b_min == b_max else int(fd_cache_max_bytes)
        all_zero_budget = (b_max <= 0) or (b_min < 0)
        budget_comm = comm
    else:
        eff_max_bytes = int(fd_cache_max_bytes)
        all_zero_budget = eff_max_bytes <= 0
        budget_comm = None

    def _create_acf(relpos, adist):
        acf = desc.atom_centered_functions(
            [setup.get_partial_waves_for_atomic_orbitals()
             for setup in work_setups],
            relpos,
            atomdist=adist,
            cut=True,
            xp=psit_nX.xp)
        if isinstance(acf, UGAtomCenteredFunctions):
            acf.forces = False
            if kpts_for_lfc is not None:
                acf.kpts_kc = kpts_for_lfc
        return acf

    def _add_to_acf(acf, arr_nX, coefs):
        if use_ug_acf:
            acf.add_to(arr_nX, coefs, q=q_idx)
        else:
            acf.add_to(arr_nX, coefs)

    slots: list[tuple[np.ndarray, object]] | None = phit_cache.get(cache_key)
    if slots is None:
        phit_old = _create_acf(work_old, work_atomdist)
        P_anb = phit_old.empty(psit_nX.dims, comm=psit_nX.comm)
        for a, P_nb in P_anb.items():
            orig_a = a if moved_atoms is None else moved_atoms[a]
            P_nb[:] = -P_ani[orig_a][..., :P_nb.shape[-1]]

        # Subtract partial wave expansion at old positions:
        _add_to_acf(phit_old, psit_nX, P_anb)

        if np.issubdtype(desc.dtype, np.complexfloating):
            disp_ac = (work_new - work_old).round()
            phase_a = np.exp(2j * np.pi * disp_ac @ desc.kpt_c)
            for a, P_nb in P_anb.items():
                P_nb *= complex(-phase_a[a])
        else:
            P_anb.data *= -1.0

        acf_bytes = _estimate_fd_acf_bytes(phit_old)
        local_over = 1 if (
            all_zero_budget or 2 * acf_bytes > eff_max_bytes) else 0
        if budget_comm is not None:
            any_over = int(budget_comm.max_scalar(float(local_over)))
        else:
            any_over = local_over
        if any_over:
            if not same_pos:
                atomdist2 = phit_old.move(work_new, work_atomdist)
                _sync_acf_atomdist(phit_old, atomdist2)
                if not np.array_equal(atomdist2.rank_a, work_atomdist.rank_a):
                    P_anb = P_anb.moved(atomdist2)
            _add_to_acf(phit_old, psit_nX, P_anb)
            _evict_fd_cache_to_budget(phit_cache, None, eff_max_bytes,
                                      comm=budget_comm,
                                      all_zero_budget=all_zero_budget)
            return

        if same_pos:
            phit_new = phit_old
            new_slots = [(work_old.copy(), phit_old)]
        else:
            phit_new = _create_acf(work_new, None)
            _ = phit_new.atomdist
            new_slots = [(work_old.copy(), phit_old),
                         (work_new.copy(), phit_new)]

        atomdist2 = phit_new.atomdist
        if not np.array_equal(atomdist2.rank_a, work_atomdist.rank_a):
            P_anb = P_anb.moved(atomdist2)
        _add_to_acf(phit_new, psit_nX, P_anb)

        phit_cache[cache_key] = new_slots
        _evict_cache_entries(phit_cache, cache_key, cell_key,
                             phit_cache_maxsize)
        _evict_fd_cache_to_budget(phit_cache, cache_key, eff_max_bytes,
                                  comm=budget_comm,
                                  all_zero_budget=all_zero_budget)
        return

    if isinstance(phit_cache, OrderedDict):
        phit_cache.move_to_end(cache_key)

    # 1. Locate or build phit_old at work_old matching work_atomdist:
    old_idx = None
    for idx, (pos, acf) in enumerate(slots):
        if (np.array_equal(pos, work_old)
                and np.array_equal(acf.atomdist.rank_a, work_atomdist.rank_a)):
            old_idx = idx
            break

    if old_idx is not None:
        phit_old = slots[old_idx][1]
    elif len(slots) >= 2:
        # Recycle a slot that does not already match work_new:
        recycle_idx = 0
        if np.array_equal(slots[0][0], work_new):
            recycle_idx = 1
        recycled = slots[recycle_idx][1]
        adist_old = recycled.move(work_old, recycled.atomdist)
        _sync_acf_atomdist(recycled, adist_old)
        if not np.array_equal(recycled.atomdist.rank_a, work_atomdist.rank_a):
            phit_old = _create_acf(work_old, work_atomdist)
        else:
            phit_old = recycled
        slots[recycle_idx] = (work_old.copy(), phit_old)
        old_idx = recycle_idx
    else:
        phit_old = _create_acf(work_old, work_atomdist)
        slots.append((work_old.copy(), phit_old))
        old_idx = len(slots) - 1

    P_anb = phit_old.empty(psit_nX.dims, comm=psit_nX.comm)
    for a, P_nb in P_anb.items():
        orig_a = a if moved_atoms is None else moved_atoms[a]
        P_nb[:] = -P_ani[orig_a][..., :P_nb.shape[-1]]

    # Subtract partial wave expansion at old positions:
    _add_to_acf(phit_old, psit_nX, P_anb)

    if np.issubdtype(desc.dtype, np.complexfloating):
        disp_ac = (work_new - work_old).round()
        phase_a = np.exp(2j * np.pi * disp_ac @ desc.kpt_c)
        for a, P_nb in P_anb.items():
            P_nb *= complex(-phase_a[a])
    else:
        P_anb.data *= -1.0

    # 2. Locate, recycle, or build phit_new at work_new:
    if same_pos:
        phit_new = phit_old
        new_idx = old_idx
    else:
        new_idx = None
        for idx, (pos, _acf) in enumerate(slots):
            if np.array_equal(pos, work_new):
                new_idx = idx
                break
        if new_idx is not None:
            phit_new = slots[new_idx][1]
        elif len(slots) >= 2:
            recycle_idx = 1 - old_idx
            recycled = slots[recycle_idx][1]
            atomdist2 = recycled.move(work_new, recycled.atomdist)
            _sync_acf_atomdist(recycled, atomdist2)
            phit_new = recycled
            slots[recycle_idx] = (work_new.copy(), phit_new)
            new_idx = recycle_idx
        else:
            phit_new = _create_acf(work_new, None)
            # Trigger lazy init so atomdist matches sphere ranks immediately:
            _ = phit_new.atomdist
            slots.append((work_new.copy(), phit_new))
            new_idx = len(slots) - 1

        # Keep [old_slot, new_slot] ordering so new_slot is most recent:
        if len(slots) == 2 and new_idx == 0:
            slots[0], slots[1] = slots[1], slots[0]

    # Add partial wave expansion at new positions (handling atom migration):
    atomdist2 = phit_new.atomdist
    if not np.array_equal(atomdist2.rank_a, work_atomdist.rank_a):
        P_anb = P_anb.moved(atomdist2)
    _add_to_acf(phit_new, psit_nX, P_anb)
    _evict_fd_cache_to_budget(phit_cache, cache_key, eff_max_bytes,
                              comm=budget_comm,
                              all_zero_budget=all_zero_budget)


def move_wave_functions(
        oldrelpos_ac: np.ndarray,
        newrelpos_ac: np.ndarray,
        P_ani: AtomArrays,
        psit_nX: XArray,
        setups: Setups,
        phit_cache: dict | None = None,
        phit_cache_maxsize: int = 8,
        fd_cache_max_bytes: int = _FD_PHIT_CACHE_MAX_BYTES,
        kpts_kc=None,
        get_kpts_kc: Callable | None = None) -> None:
    """Move wavefunctions with atoms according to PAW basis

    Wavefunctions are approximated as:::

      ~ _    -- ~a _   ~a  ~
      ψ(r) = >  φ (r) <p | ψ >,
       n     --  i      i   n
             ai

    where i runs over the bound partial-waves only.
    This quantity is then subtracted and re-added at the new
    positions.
    """
    desc = psit_nX.desc
    atomdist = P_ani.layout.atomdist

    if phit_cache is not None and not hasattr(desc, 'ecut') and hasattr(
            desc, 'size_c'):
        _move_wave_functions_fd_cached(
            oldrelpos_ac, newrelpos_ac, P_ani, psit_nX, setups,
            phit_cache, phit_cache_maxsize,
            fd_cache_max_bytes=fd_cache_max_bytes,
            kpts_kc=kpts_kc,
            get_kpts_kc=get_kpts_kc)
        return

    # Create or reuse partial-wave ACF object (b denotes bound states):
    phit_abX = None
    cache_key = None
    if phit_cache is not None and hasattr(desc, 'ecut'):
        cell_key = tuple(float(c) for c in desc.cell_cv.ravel())
        cache_key = (
            tuple(float(k) for k in desc.kpt_c),
            desc.dtype,
            cell_key,
            desc.ecut,
            desc.comm.size,
            psit_nX.xp is np)
        phit_abX = phit_cache.get(cache_key)
        if phit_abX is not None:
            if isinstance(phit_cache, OrderedDict):
                phit_cache.move_to_end(cache_key)
            if (not np.array_equal(phit_abX.relpos_ac, oldrelpos_ac) or
                    phit_abX.atomdist != atomdist):
                phit_abX.move(oldrelpos_ac, atomdist)

    if phit_abX is None:
        phit_abX = desc.atom_centered_functions(
            [setup.get_partial_waves_for_atomic_orbitals()
             for setup in setups],
            oldrelpos_ac,
            atomdist=atomdist,
            cut=True,
            xp=psit_nX.xp)
        if isinstance(phit_abX, UGAtomCenteredFunctions):
            phit_abX.forces = False
        if cache_key is not None:
            phit_cache[cache_key] = phit_abX
            _evict_cache_entries(phit_cache, cache_key, cell_key,
                                 phit_cache_maxsize)

    P_anb = phit_abX.empty(psit_nX.dims, comm=psit_nX.comm)
    for a, P_nb in P_anb.items():
        P_nb[:] = -P_ani[a][..., :P_nb.shape[-1]]

    # Subtract partial wave expansion:
    phit_abX.add_to(psit_nX, P_anb)

    if np.issubdtype(desc.dtype, np.complexfloating):
        disp_ac = (newrelpos_ac - oldrelpos_ac).round()
        phase_a = np.exp(2j * np.pi * disp_ac @ desc.kpt_c)
        for a, P_nb in P_anb.items():
            P_nb *= complex(-phase_a[a])
    else:
        P_anb.data *= -1.0

    # Add partial wave expansion at new positions:
    atomdist2 = phit_abX.move(newrelpos_ac, atomdist)
    if atomdist2 is not atomdist:
        P_anb = P_anb.moved(atomdist2)
    phit_abX.add_to(psit_nX, P_anb)
