from collections import OrderedDict
from functools import partial

from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.pwfd.move_wfs import move_wave_functions
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions


class PWFDIBZWaveFunctions(IBZWaveFunctions[PWFDWaveFunctions]):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._phit_cache: OrderedDict = OrderedDict()
        self.move_wave_functions = partial(
            move_wave_functions,
            phit_cache=self._phit_cache,
            phit_cache_maxsize=max(8, len(self._wfs_u)),
            get_kpts_kc=self._get_move_kpts_kc)

        # Allow sharing of PAW-projectors between spin up and down:
        if self.nspins == 2:
            for wfs1, wfs2 in zip(self._wfs_u[:-1], self._wfs_u[1:]):
                if wfs1.q == wfs2.q:
                    wfs1.other_spin = wfs2

    def _get_move_kpts_kc(self, dtype):
        """Return unique k-points on this rank matching *dtype*."""
        seen = set()
        kpts = []
        for wfs in self._wfs_u:
            desc = wfs.psit_nX.desc
            if desc.dtype == dtype:
                kt = (float(desc.kpt_c[0]),
                      float(desc.kpt_c[1]),
                      float(desc.kpt_c[2]))
                if kt not in seen:
                    seen.add(kt)
                    kpts.append(kt)
        return tuple(kpts)

    def has_wave_functions(self):
        return self._wfs_u[0].psit_nX.data is not None
