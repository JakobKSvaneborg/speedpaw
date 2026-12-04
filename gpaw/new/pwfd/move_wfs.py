from __future__ import annotations

from collections import OrderedDict

import numpy as np

from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArrays
from gpaw.setup import Setups


def move_wave_functions(oldrelpos_ac: np.ndarray,
                        newrelpos_ac: np.ndarray,
                        P_ani: AtomArrays,
                        psit_nX: XArray,
                        setups: Setups,
                        phit_cache: dict | None = None,
                        phit_cache_maxsize: int = 8) -> None:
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
        if cache_key is not None:
            stale = [k for k in phit_cache if len(k) >= 3 and k[2] != cell_key]
            for k in stale:
                del phit_cache[k]
            phit_cache[cache_key] = phit_abX
            if isinstance(phit_cache, OrderedDict):
                phit_cache.move_to_end(cache_key)
                while len(phit_cache) > max(1, phit_cache_maxsize):
                    phit_cache.popitem(last=False)
            else:
                while len(phit_cache) > max(1, phit_cache_maxsize):
                    del phit_cache[next(iter(phit_cache))]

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
