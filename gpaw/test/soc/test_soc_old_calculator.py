import pytest
from ase import Atoms

from gpaw import GPAW
from gpaw.spinorbit import soc_eigenstates


@pytest.mark.soc
def test_old_calculator_is_rejected(in_tmp_dir):
    atoms = Atoms('H2', [(0, 0, 0), (0, 0, 0.74)])
    atoms.center(vacuum=2.0)
    atoms.calc = GPAW(mode='fd', h=0.3, legacy_gpaw=True, txt=None)
    with pytest.raises(TypeError, match='old GPAW implementation'):
        soc_eigenstates(atoms.calc, zora=False)  # before any calculation
    atoms.get_potential_energy()
    with pytest.raises(TypeError, match='old GPAW implementation'):
        soc_eigenstates(atoms.calc, zora=False)
    with pytest.raises(TypeError, match='old GPAW implementation'):
        atoms.calc.dos()

    # The gpw-file route that the soc_eigenstates() error suggests,
    # for a calculation the new implementation can read:
    atoms.calc.write('h2.gpw')
    soc = soc_eigenstates('h2.gpw', zora=False)
    assert soc.fermi_level == pytest.approx(atoms.calc.get_fermi_level(),
                                            abs=1e-3)
