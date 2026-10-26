import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from gpaw import FD, GPAW, PW


@pytest.mark.do
@pytest.mark.parametrize('mode', ['pw', 'fd'])
def test_directmin_H2(in_tmp_dir, mode):
    atoms = molecule('H2')
    atoms.center(vacuum=4.0)
    atoms.set_pbc(False)

    if mode == 'pw':
        kwargs = dict(mode=PW(300, force_complex_dtype=True))
        e0 = -6.586933
        f0 = np.array([[0., 0., 0.61711],
                       [0., 0., -0.61711]])
    else:
        kwargs = dict(mode=FD(force_complex_dtype=True))
        e0 = -6.733991
        f0 = np.array([[0., 0., 0.48365],
                       [0., 0., -0.48365]])

    calc = GPAW(**kwargs,
                xc='PBE',
                occupations={'name': 'fixed-uniform'},
                eigensolver={'name': 'etdm-fdpw',
                             'converge_unocc': False},
                mixer={'backend': 'no-mixing'},
                spinpol=True,
                symmetry='off',
                nbands=-3,
                convergence={'eigenstates': 4.0e-6})
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    f = atoms.get_forces()

    assert energy == pytest.approx(e0, abs=1.0e-4)
    assert f == pytest.approx(f0, abs=1e-2)

    calc.write('H2.gpw', mode='all')
    from gpaw import restart
    atoms, calc = restart('H2.gpw', txt='-')
    atoms.positions += 1.0e-6
    f2 = atoms.get_forces()
    niter = calc.get_number_of_iterations()

    assert niter == pytest.approx(3, abs=1)
    assert f2 == pytest.approx(f0, abs=1e-2)


@pytest.mark.do
@pytest.mark.parametrize('mode', ['pw', 'fd'])
def test_directmin_C2H4(in_tmp_dir, mode):
    atoms = Atoms('CCHHHH',
                  positions=[
                      [-0.66874198, -0.00001714, -0.00001504],
                      [0.66874210, 0.00001699, 0.00001504],
                      [-1.24409879, 0.00000108, -0.93244784],
                      [-1.24406253, 0.00000112, 0.93242153],
                      [1.24406282, -0.93242148, 0.00000108],
                      [1.24409838, 0.93244792, 0.00000112]])
    atoms.center(vacuum=4.0)
    atoms.set_pbc(False)

    if mode == 'pw':
        kwargs = dict(mode=PW(300, force_complex_dtype=True))
        e0 = -26.205455
        f0 = np.array([[-3.73061, 0.00020, -0.00011],
                       [3.72978, 0.00002, -0.00020],
                       [-0.61951, -2.63437, -0.47774],
                       [-0.62006, 2.63439, 0.47806],
                       [0.62080, -0.47803, -2.63261],
                       [0.62030, 0.47779, 2.63259]])
    else:
        kwargs = dict(mode=FD(), h=0.3)
        e0 = -24.789097
        f0 = np.array([[9.23321, -0.01615, -0.00169],
                       [-9.23057, 0.00276, 0.01506],
                       [-3.42781, -2.65716, -2.17586],
                       [-3.43347, 2.64956, 2.17609],
                       [3.43284, -2.17649, -2.65107],
                       [3.42732, 2.17634, 2.66001]])

    calc = GPAW(**kwargs,
                xc='PBE',
                occupations={'name': 'fixed-uniform'},
                eigensolver={'name': 'etdm-fdpw',
                             'converge_unocc': False},
                mixer={'backend': 'no-mixing'},
                symmetry='off',
                nbands=-5,
                convergence={'eigenstates': 4.0e-6,
                             'density': 1e-4})
    atoms.calc = calc

    # from gpaw.new.timer import global_timer
    # from gpaw.utilities.timing import Profiler
    # with global_timer.context(Profiler("cpu")) as timer:
    energy = atoms.get_potential_energy()

    f = atoms.get_forces()

    assert energy == pytest.approx(e0, abs=1.0e-4)
    assert f == pytest.approx(f0, abs=1e-2)

    if 0:
        # If unoccupied orbitals are not converged:
        #     energy(LUMO) > energy(HOMO)
        assert calc.wfs.kpt_u[0].f_n[6] == 1.0
        assert calc.wfs.kpt_u[0].f_n[5] == 0.0
        assert calc.wfs.kpt_u[0].eps_n[6] > calc.wfs.kpt_u[0].eps_n[5]

    calc.write('ethylene.gpw', mode='all')
    from gpaw import restart
    atoms, calc = restart('ethylene.gpw', txt='-')
    atoms.positions += 1.0e-6
    f2 = atoms.get_forces()
    assert f2 == pytest.approx(f0, abs=1e-2)
    niter = calc.get_number_of_iterations()
    assert niter == pytest.approx(3, abs=1)

    if 0:
        # If unoccupied orbitals are not converged:
        #     energy(LUMO) > energy(HOMO)
        assert calc.wfs.kpt_u[0].f_n[6] == 1.0
        assert calc.wfs.kpt_u[0].f_n[5] == 0.0
        assert calc.wfs.kpt_u[0].eps_n[6] > calc.wfs.kpt_u[0].eps_n[5]


if __name__ == '__main__':
    test_directmin_C2H4(1, 'pw', 1)
