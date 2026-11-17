"""Test HOMO and LUMO band-splitting for MoS2.

See:
  https://doi.org/10.1103/PhysRevB.98.155433
"""

import numpy as np
import pytest
from ase.build import mx2

from gpaw import GPAW
from gpaw.berryphase import polarization_phase
from gpaw.mpi import world
from gpaw.spinorbit import soc_eigenstates


def check(E, hsplit, lsplit):
    # print(E)
    h1, h2, l1, l2 = E[24:28]  # HOMO-1, HOMO, LUMO, LUMO+1
    print(h2 - h1)
    print(l2 - l1)
    assert abs(h2 - h1 - hsplit) < 0.01
    assert abs(l2 - l1 - lsplit) < 0.002


def check_pol(phi_c):
    pol_c = (phi_c / (2 * np.pi)) % 1
    assert abs(pol_c[0] - 2 / 3) < 0.01
    assert abs(pol_c[1] - 1 / 3) < 0.01


params = dict(kpts={'size': (3, 3, 1),
                    'gamma': True})


@pytest.mark.soc
def test_soc_self_consistent():
    """Self-consistent SOC."""
    a = mx2('MoS2')
    a.center(vacuum=3, axis=2)

    a.calc = GPAW(
        convergence={'bands': 28,
                     'density': 1e-3,
                     'eigenstates': 1e-4},
        **params,
        symmetry='off',
        magmoms=np.zeros((3, 3)),
        mode={'name': 'pw',
              'ecut': 350,
              'soc': True})
    a.get_potential_energy()
    eigs = a.calc.get_eigenvalues(kpt=0)
    check(eigs, 0.15, 0.002)

    phases_c = polarization_phase(calc=a.calc, comm=world)
    phi_c = phases_c['electronic_phase_c']
    check_pol(phi_c)


@pytest.mark.soc
@pytest.mark.skipif(world.size > 2,
                    reason='Does not work with more than 2 cores')
def test_non_collinear_plus_soc():
    a = mx2('MoS2')
    a.center(vacuum=3, axis=2)

    a.calc = GPAW(
        convergence={'bands': 28,
                     'density': 1e-3,
                     'eigenstates': 1e-4},
        symmetry='off',
        parallel={'domain': 1, 'distribute_density': False},
        magmoms=np.zeros((3, 3)),
        mode={'name': 'pw',
              'ecut': 350},
        **params)
    a.get_potential_energy()

    bzwfs = soc_eigenstates(a.calc, n2=28, zora=True)
    eigs = bzwfs.eigenvalues()[8]
    check(eigs, 0.15, 0.007)


@pytest.mark.soc
def test_soc_non_self_consistent():
    """Non self-consistent SOC."""
    a = mx2('MoS2')
    a.center(vacuum=3, axis=2)

    a.calc = GPAW(
        convergence={'bands': 14},
        parallel={'distribute_density': False},
        mode={'name': 'pw',
              'ecut': 350},
        **params)
    a.get_potential_energy()

    bzwfs = soc_eigenstates(a.calc, n2=14, zora=True)
    eigs = bzwfs.eigenvalues()
    print(eigs[:, 5])
    check(eigs[8], 0.15, 0.007)

    # Ignoring XC should not make a big difference:
    bzwfs = soc_eigenstates(a.calc, n2=14, ignore_xc_potential=True, zora=True)
    eigs = bzwfs.eigenvalues()[8]
    check(eigs, 0.15, 0.007)


def test_mode():
    """Make sure old PW object can be converted to new."""
    from gpaw import PW
    from gpaw.dft import Mode
    m1 = PW(ecut=100, soc=True)
    m2 = Mode.from_param(m1)
    assert m2.soc
