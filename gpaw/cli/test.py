import shutil
import subprocess
import sys
from pathlib import Path

from ase import Atoms

from gpaw import GPAW, PW, setup_paths
from gpaw.mpi import world
from gpaw.cli.main import figure_out_mpi_backend


class CLICommand:
    """Test GPAW installation."""

    @staticmethod
    def add_arguments(parser):
        pass

    @staticmethod
    def run(args):
        test()


def test():
    for path in setup_paths:
        if Path(path).is_dir():
            break
    else:
        print("""Could not find any atomic PAW-data or pseudopotentials!

You need to set the GPAW_SETUP_PATH environment variable to point to
the directories where PAW dataset and basis files are stored.  See
https://gpaw.readthedocs.io/setups/setups.html#installation-of-paw-datasets
for details.""", file=sys.stderr)
        return

    if world.rank == 0:
        print(f'Doing a test calculation (CPU-cores={world.size}): ... ',
              end='', flush=True)
    run()
    if world.rank == 0:
        print(f'Done (see test-{world.size}.txt)')

    if world.size > 1:
        return

    backend = figure_out_mpi_backend()
    if backend == 'serial':
        return

    mpiexec = shutil.which('mpiexec')
    if mpiexec is None:
        print('Could not find "mpiexec" command: skipping parallel test')
        return

    subprocess.run(f'GPAW_MPI_BACKEND={backend} mpiexec -n 2 gpaw test',
                   shell=True)


def run():
    a = 2.5
    d = 0.9
    chain = Atoms('H', cell=[a, a, d], pbc=(False, False, True))
    chain.center()
    chain.calc = GPAW(mode=PW(200),
                      kpts=(1, 1, 8),
                      txt=f'test-{world.size}.txt')
    chain.get_forces()
    chain.get_stress()


if __name__ == '__main__':
    run()
