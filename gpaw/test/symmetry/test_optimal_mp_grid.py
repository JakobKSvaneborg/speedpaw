import pytest
from ase import Atoms

from gpaw import GPAW
from gpaw.bztools import optimal_monkhorst_pack_grid, _map_parallel_array
from ase.build import bulk
import numpy as np


def test_optimal_monkhorst_pack_grid(gpw_files):

    atoms = Atoms("H", cell=[6, 3, 8], pbc=True)

    kpts_dict = optimal_monkhorst_pack_grid(atoms, kptdensity=3.0)
    assert (kpts_dict['size'] == [4, 7, 3]).all()
    assert kpts_dict['gamma'] is False

    kpts_dict = optimal_monkhorst_pack_grid(atoms, kptdensity=3.0,
                                            force_gamma=True,
                                            force_even=True,
                                            contains_ibz_vertices=True,
                                            nmaxperdim=2)
    assert (kpts_dict['size'] == [4, 8, 4]).all()
    assert kpts_dict['gamma'] is True

    # We need a better (not cubic) system for checking is_symmetric_mp_grid..
    kpts_dict = optimal_monkhorst_pack_grid(atoms, kptdensity=3.0,
                                            is_symmetric_mp_grid=True,
                                            nmaxperdim=2)
    assert (kpts_dict['size'] == [4, 7, 3]).all()
    assert kpts_dict['gamma'] is False

    for system, kpts in [('si_pw', (16, 16, 16)), ('mos2_pw', (18, 18, 1))]:
        atoms = GPAW(gpw_files[system]).atoms
        kpts_dict = optimal_monkhorst_pack_grid(atoms,
                                                kptdensity=8.0,
                                                force_gamma=True,
                                                force_even=True,
                                                contains_ibz_vertices=True,
                                                nmaxperdim=2)
        assert (kpts_dict['size'] == kpts).all()

    for system, kpts in [('si_pw', (8, 8, 8)), ('mos2_pw', (12, 12, 1))]:
        atoms = GPAW(gpw_files[system]).atoms
        kpts_dict = optimal_monkhorst_pack_grid(atoms,
                                                kptdensity=4.0,
                                                force_gamma=True,
                                                force_even=True,
                                                contains_ibz_vertices=True)
        assert (kpts_dict['size'] == kpts).all()


def test_optimal_monkhorst_pack_grid_nonsymmorphic():
    # Use crystal with space group 9 (a fixed-point free space group!) for
    # which all k-point reduction/mapping is done by nonsymmorphic symmetries.

    positions_av = [[-1.982351883473, 3.515605610150, 2.456327118214],
                    [0.041173969901, 5.437673214195, 5.237178478313],
                    [-1.903735400758, 7.326955039070, 2.453336976008],
                    [-0.037518623933, 9.249035901386, 5.234224653946],
                    [-1.922611695625, 5.504143734679, 0.002901961514],
                    [-0.039010977390, 7.420959440353, 0.001185861923],
                    [1.923861141253, 9.315175602409, -0.000958063131],
                    [0.040582962984, 11.232308786892, -0.001804505948],
                    [1.727766125300, 7.522177157759, 0.000517113221],
                    [-1.726177173458, 11.333824316684, -0.001657469304]]

    cell_cv = [[3.888134369207, -0.000327698420, -0.000897650943],
               [0.000641082511, 7.622712055664, -0.005944132151],
               [-1.942451293790, -1.885946138206, 7.688154073738]]

    atoms = Atoms('Br4O4W2', positions=positions_av, cell=cell_cv, pbc=True)

    kwargs = {'kptdensity': 4.0,
              'force_gamma': True,
              'force_even': True,
              'is_symmetric_mp_grid': True,
              'nmaxperdim': 4}

    kpts_dict = optimal_monkhorst_pack_grid(
        atoms, **kwargs, allow_nonsymmorphic=False)
    assert (kpts_dict['size'] == [8, 4, 4]).all()
    kpts_dict = optimal_monkhorst_pack_grid(
        atoms, **kwargs, allow_nonsymmorphic=True)
    assert (kpts_dict['size'] == [8, 4, 8]).all()


def test_parallel_no_compliant_grid(mpi):
    atoms = bulk('Si', 'diamond', a=5.43)
    with pytest.raises(RuntimeError, match='contains_ibz_vertices_predicate'):
        optimal_monkhorst_pack_grid(
            atoms, kptdensity=0.5, nmaxperdim=0, force_even=True,
            force_gamma=True, contains_ibz_vertices=True, comm=mpi.comm)


def test_distributed_grid_exception(mpi):
    def evaluate(grids, atoms):
        if mpi.comm.rank == mpi.comm.size - 1:
            raise ValueError('candidate failed')
        return np.zeros(len(grids), dtype=int)

    with pytest.raises(ValueError, match='candidate failed'):
        _map_parallel_array(evaluate, np.ones((2, 3), int), mpi.comm, None)
