import os

import numpy as np
import pytest
from ase.build import bulk
from ase.utils.filecache import MultiFileJSONCache

from gpaw import GPAW
from gpaw.elph import DisplacementRunner, Supercell
from gpaw.mpi import broadcast, world

SUPERCELL = (2, 1, 1)


@pytest.fixture(scope='session')
def session_tmp_path(tmp_path_factory):
    if world.rank == 0:
        path = tmp_path_factory.mktemp('elph_session')
    else:
        path = None
    path = broadcast(path, comm=world)
    cwd = os.getcwd()
    os.chdir(path)
    try:
        yield path
    finally:
        os.chdir(cwd)


def get_calc(txt, parallel={}):
    return GPAW(mode='lcao',
                basis='sz(dzp)',
                kpts={'size': (1, 2, 2), 'gamma': False},
                symmetry={'point_group': False},
                convergence={'forces': 1.e-4,
                             'density': 1e-8},
                parallel=parallel,
                txt=txt)


# elph_cache should only be calculated once per session
@pytest.fixture(scope='session')
def elph_cache(session_tmp_path):
    """Minimum elph cache for Li

    Uses 1x2x2 k-points and 2x1x1 SC to allow for parallelisaiton
    test.
    Takes 6s on 4 cores.
    """
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    calc = get_calc(txt='elph_li.txt')
    atoms.calc = calc
    elph = DisplacementRunner(atoms, calc,
                              supercell=SUPERCELL, name='elph',
                              calculate_forces=True)
    elph.run()
    return elph


# supercell_cache should only be calculated once per session
@pytest.fixture(scope='session')
def supercell_cache(session_tmp_path, elph_cache):
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    elph_cache
    calc = get_calc(parallel={'domain': 1,
                              'band': 1,
                              'distribute_density': False},
                    # parallel={'sl_auto': True, 'augment_grids':True,
                    #          'band': 2, 'kpt': 1, 'domain': 1 },
                    txt='gs_li.txt')

    # create supercell cache
    sc = Supercell(atoms, supercell=SUPERCELL)
    # use calc or calcdict
    # calcdict = dict(basis='sz(dzp)',
    #                 kpts={'size': (1, 2, 2), 'gamma': False},
    #                 txt='gs_li.txt')
    sc.calculate_supercell_matrix(calc)
    return sc


@pytest.fixture(scope='session')
def supercell_cache_fd(session_tmp_path, elph_cache):
    """Gamma-centred even k-grid (time-reversal pairs and k = 1/2),
    displacements of atom 0 only."""
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    elph_cache
    sc = Supercell(atoms, supercell=SUPERCELL, supercell_name='supercell_fd',
                   indices=[0])
    sc.calculate_supercell_matrix(dict(basis='dz(dzp)',
                                       kpts={'size': (1, 4, 4),
                                             'gamma': True},
                                       txt=None))
    return sc


@pytest.fixture(scope='session')
def supercell_cache_gamma(session_tmp_path, elph_cache):
    """Gamma-only supercell calculation."""
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    elph_cache
    sc = Supercell(atoms, supercell=SUPERCELL,
                   supercell_name='supercell_gamma')
    sc.calculate_supercell_matrix(dict(basis='dz(dzp)',
                                       kpts={'size': (1, 1, 1),
                                             'gamma': True},
                                       txt=None))
    return sc


def _supercell_calc(elph_cache, symmetry):
    """LCAO supercell calculator on the grid of the elph cache."""
    gpts = list(np.array(MultiFileJSONCache('elph')['eq']['Vt_sG'])
                .shape[1:])
    return GPAW(mode='lcao', basis='dz(dzp)', gpts=gpts, txt=None,
                kpts={'size': (1, 4, 4), 'gamma': True}, symmetry=symmetry,
                parallel={'domain': 1, 'band': 1})


@pytest.fixture(scope='session')
def supercell_cache_notrs(session_tmp_path, elph_cache):
    """As supercell_cache_fd, but without time-reversal symmetry."""
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    calc = _supercell_calc(elph_cache, symmetry='off')
    calc.create_new_calculation(atoms * SUPERCELL)
    sc = Supercell(atoms, supercell=SUPERCELL,
                   supercell_name='supercell_notrs', indices=[0])
    sc.calculate_supercell_matrix(calc)
    return sc
