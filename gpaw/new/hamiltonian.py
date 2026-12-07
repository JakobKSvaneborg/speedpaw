from __future__ import annotations

import numpy as np

from gpaw.core import UGArray
from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArrays


class Hamiltonian:
    band_local = True
    # Used for knowing if wavefunctions can be sliced
    # along bands, when applying the hamiltonian.

    def apply(self,
              vt_sR: UGArray,
              dedtaut_sR: UGArray | None,
              ibzwfs,
              D_asii,
              psit_nG: XArray,
              out: XArray,
              spin: int,
              calculate_energy: bool = False) -> XArray:
        if (dedtaut_sR is not None and
                hasattr(self, 'apply_local_and_mgga')):
            self.apply_local_and_mgga(
                vt_sR[spin], dedtaut_sR[spin], psit_nG, out)
        else:
            self.apply_local_potential(vt_sR[spin], psit_nG, out)
            if dedtaut_sR is not None:
                self.apply_mgga(dedtaut_sR[spin], psit_nG, out)
        self.apply_orbital_dependent(ibzwfs, D_asii, psit_nG, spin, out,
                                     calculate_energy)
        return out

    def apply_local_potential(self,
                              vt_R: UGArray,
                              psit_nG: XArray,
                              out: XArray) -> None:
        raise NotImplementedError

    def apply_mgga(self,
                   dedtaut_R: UGArray,
                   psit_nG: XArray,
                   vt_nG: XArray) -> None:
        raise NotImplementedError

    def apply_orbital_dependent(self,
                                ibzwfs,
                                D_asii,
                                psit_nG: XArray,
                                spin: int,
                                out: XArray | None = None,
                                calculate_energy: bool = False,
                                F_av: np.ndarray | None = None) -> None:
        pass

    def create_preconditioner(self, blocksize, xp=np):
        raise NotImplementedError

    def update_wave_functions(self, ibzwfs, forces=False):
        return

    def move(self, relpos_av: np.ndarray) -> None:
        pass

    def force_contribution(self,
                           ibzwfs,
                           D_asii: AtomArrays) -> np.ndarray:
        return D_asii.layout.xp.zeros((len(D_asii), 3))
