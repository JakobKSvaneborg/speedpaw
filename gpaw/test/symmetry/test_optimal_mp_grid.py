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

    positions_av = [[-1.9823518834734382, 3.5156056101501094, 2.4563271182147917],
                    [0.04117396990125729, 5.43767321419576, 5.237178478313351],
                    [-1.9037354007589655, 7.32695503907056, 2.453336976008251],
                    [-0.03751862393320187, 9.2490359013864, 5.234224653946577],
                    [-1.9226116956256887, 5.504143734679013, 0.002901961514943494],
                    [-0.039010977390508385, 7.420959440353363, 0.0011858619230318372],
                    [1.9238611412537316, 9.315175602409324, -0.0009580631315506578],
                    [0.04058296298494494, 11.232308786892062, -0.001804505948494785],
                    [1.7277661253007741, 7.522177157759382, 0.0005171132218471196,],
                    [-1.7261771734589297, 11.33382431668411, -0.0016574693048225693]]

    cell_cv = [[3.8881343692073767, -0.00032769842097121206, -0.0008976509436773939],
               [0.0006410825119793236, 7.6227120556648185, -0.005944132151318305],
               [-1.9424512937908804, -1.8859461382062561, 7.688154073738412]]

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
