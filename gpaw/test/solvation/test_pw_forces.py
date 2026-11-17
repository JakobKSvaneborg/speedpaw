import numpy as np
import pytest
from ase.build import molecule

from gpaw import GPAW, PW
from gpaw.solvation import Solvation, get_HW14_water_kwargs
from gpaw.utilities.adjust_cell import adjust_cell


def test_pw_solvation_net_force():
    """The solvation part of the forces must sum to zero.

    In vacuum the forces need not sum to zero at this low cutoff (the
    egg-box effect), so compare the solvated net force with the vacuum one.
    When the dielectric force term used finite-difference stencils for
    |grad vHt|^2, the difference was 19 meV/Å along the dipole; with the
    spectral gradient it is below 5 meV/Å.
    """
    atoms = molecule('H2O')
    adjust_cell(atoms, 3.0, 0.2)
    atoms.positions += [0.13, -0.07, 0.05]

    sumF_v = []
    for extensions in [[], [Solvation(**get_HW14_water_kwargs())]]:
        atoms.calc = GPAW(mode=PW(300), xc='PBE', txt=None,
                          convergence={'energy': 1e-6, 'density': 1e-6},
                          extensions=extensions)
        sumF_v.append(atoms.get_forces().sum(axis=0))

    assert np.abs(sumF_v[1] - sumF_v[0]).max() < 0.01


def test_pw_solvation_second_geometry():
    """A calculator reused after a geometry step gives the same energy and
    forces as a fresh one at the new geometry, so nothing in the solvation
    (eps, the Poisson solver's caches) is left over from the first step.
    Stale eps can only occur on more than one rank."""
    atoms = molecule('H2O')
    adjust_cell(atoms, 3.0, 0.2)

    def new_calc():
        return GPAW(mode=PW(300), xc='PBE', txt=None, symmetry='off',
                    convergence={'energy': 1e-6, 'density': 1e-6},
                    extensions=[Solvation(**get_HW14_water_kwargs())])

    atoms.calc = new_calc()
    atoms.get_forces()  # first geometry
    atoms.positions[1] += [0.0, 0.15, 0.1]  # move one H
    e_reused = atoms.get_potential_energy()
    f_reused = atoms.get_forces()

    atoms.calc = new_calc()
    e_fresh = atoms.get_potential_energy()
    f_fresh = atoms.get_forces()

    assert e_reused == pytest.approx(e_fresh, abs=1e-4)
    assert np.abs(f_reused - f_fresh).max() < 1e-3
