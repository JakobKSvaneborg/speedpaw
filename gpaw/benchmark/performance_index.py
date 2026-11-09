import json
from collections import defaultdict
from pathlib import Path
from time import time

import numpy as np
from ase.geometry.cell import cell_to_cellpar

from gpaw.benchmark.systems import systems
from gpaw.calcinfo import get_calculation_info
from gpaw.dft import GPAW
from gpaw.mpi import normalize_communicator
from gpaw.utilities.memory import maxrss

PARAMS = dict(
    xc='PBE',
    mode={'name': 'pw', 'ecut': 800},
    kpts={'density': 5.0},
    setups={'Cr': '14'})

# Reference numbers for 93a9f38a (2026-08-23) where the score was 135.37
#
# 1) energy
# 2) change in energy after first step
# 3) time in seconds for first SCF-loop
# 4) time in seconds for second SCF-loop
# 5) number of cores
REFERENCES = {
    'Au309-0': (-887.614304, -2.624100, 2974.199, 1465.183, 96),
    'C60-0': (-530.925349, -0.448654, 109.893, 123.068, 24),
    'H2-0': (-6.774772, 0.116978, 2.010, 1.754, 24),
    'Mo60S120-1': (-1291.310448, 7.307662, 1190.626, 1094.077, 96),
    'Al96-2': (-350.063003, -0.011439, 471.479, 313.554, 56),
    'C72-2': (-663.738614, 3.402337, 196.032, 160.110, 24),
    'OPt24-2': (-153.251314, -1.615132, 387.286, 371.150, 56),
    'CrSi2As4-2M': (-38.894335, -0.171535, 65.472, 53.413, 24),
    'ErGe-2M': (-6.368646, -0.060517, 35.275, 25.881, 24),
    'MnVS2-2M': (-29.117767, -0.000157, 31.617, 21.416, 24),
    'PtLi2O6-2M': (-41.787156, -1.634611, 205.021, 229.426, 24),
    'VI2-2M': (-12.964885, -0.000175, 22.765, 14.061, 24),
    'V3Cl6-2N': (-51.117283, -0.101856, 1213.712, 1047.167, 24),
    'Bi2Se3-3': (-8.910546, -0.000791, 34.835, 18.053, 24),
    'C2-3': (-18.196111, -0.000001, 5.178, 2.142, 24),
    'Ga2F4N4H10-3': (-99.089000, 0.000040, 34.035, 19.443, 56),
    'LiC8-3': (-75.376528, 0.646791, 16.008, 12.937, 24),
    'Ti2Br6-3': (-32.647000, -0.002832, 90.360, 67.567, 24),
    'Fe8-3M': (-72.377091, -0.007147, 54.416, 37.512, 24),
    'Fe8O8-3M': (-126.756356, -0.000000, 274.414, 65.307, 56),
    'Mn2O2-3M': (-19.122740, -0.006832, 40.559, 23.674, 24)}

RESCALE_FACTOR = 1.3675

NAMES = sorted(REFERENCES, key=lambda name: name.split('-')[::-1])


def score(data: dict[str, float]) -> tuple[float, int]:
    """GPAW's PW-index (or score).

    With `N` materials out of `N_{tot}` converging and
    times for completion of each
    material `t_i`, we get this index (normalized to 100
    for the first run with reference times `t_i^0`):::

                N
               ---  0       1/N
       100 α ( | | t  / t  )    N / N_{tot}
               i=1  i    i

    The rescaling factor α (RESCALE_FACTOR) is used for rescaling the
    index when new materials are added or hardware is updated.
    """
    s = 1.0
    N = 0
    Ntot = len(REFERENCES)
    for name, (_, _, tref1, tref2, _) in REFERENCES.items():
        t = data[name]
        if np.isinf(t):
            continue
        s *= (tref1 + tref2) / t
        N += 1
    return 100 * RESCALE_FACTOR * s**(1 / N) * N / Ntot, N


def workflow(skip: list[str] | None = None) -> list:
    """MyQueue workflow."""
    from myqueue.workflow import run
    handles = []
    for name, (_, _, t1, t2, cores) in REFERENCES.items():
        if skip and name in skip:
            continue
        tmax = '2h'
        if cores == 24:
            est_time = t1 + t2
            if est_time > 180:
                nodename = 'xeon24el9'
            else:
                nodename = 'xeon24el9_test'
                tmax = '10m'
        elif cores == 56:
            nodename = 'xeon56el9'
            tmax = '7h'
        elif cores == 96:
            nodename = 'epyc96el9'
            tmax = '2h'

        handle = run(function=work,
                     args=[name],
                     cores=cores,
                     tmax=tmax,
                     nodename=nodename,
                     name=name,
                     creates=[f'{name}.json'])
        handles.append(handle)
    return handles


def work(name: str,
         params: dict | None = None,
         world=None) -> None:
    """Do two steps."""
    world = normalize_communicator(world)

    params = params or PARAMS.copy()
    extra = Path('params.json')
    if extra.is_file():
        params |= json.loads(extra.read_text())

    if name == 'Au309-0':
        params['occupations'] = dict(name='fermi-dirac', width=0.1)

    atoms = systems[name]()

    # Do a non-colinear calculation?
    if hasattr(atoms, '_magmoms'):
        params |= dict(
            magmoms=atoms._magmoms,
            symmetry='off',
            xc='LDA')

    # Warmup:
    atoms.calc = GPAW(
        txt=None,
        convergence={'maximum iterations': 3},
        communicator=world,
        **params)
    atoms.get_potential_energy()

    atoms.calc = GPAW(
        txt=f'{name}.txt',
        communicator=world,
        **params)

    # First step:
    t1 = time()
    e1 = atoms.get_potential_energy()
    f1 = atoms.get_forces()
    i1 = atoms.calc.dft.scf_loop.niter

    if name in {'C2-3', 'Fe8-3M', 'Mn2O2-3M'}:
        # These systems have zero forces by symmetry
        assert abs(f1).max() < 0.0001
        if atoms.calc.params.mode.name == 'pw':
            stress = atoms.get_stress(voigt=False)
        else:
            # LCAO and FD-mode does not do stress
            s = {'C2-3': -0.0014,
                 'Fe8-3M': 0.0364,
                 'Mn2O2-3M': 0.0382}[name]
            stress = np.diag([s, s, s])
        atoms.set_cell(atoms.cell @ (np.eye(3) - 0.02 * stress),
                       scale_atoms=True)
    else:
        atoms.positions += 0.1 * f1
    t1 = time() - t1
    m1 = maxrss()

    # Second step:
    t2 = time()
    e2 = atoms.get_potential_energy()
    atoms.get_forces()
    i2 = atoms.calc.dft.scf_loop.niter
    t2 = time() - t2
    m2 = maxrss()

    atoms.calc.__del__()  # make sure we get timing info in log-file

    if world.rank == 0:
        Path(f'{name}.json').write_text(json.dumps([e1, t1, i1, m1,
                                                    e2, t2, i2, m2]))


def read(folder: Path,
         mode: int,
         eps: float = 0.001) -> dict[str, tuple[float, int]]:
    """Read <name>.json files."""
    data = {}
    for name, (e0, de0, _, _, _) in REFERENCES.items():
        path = folder / f'{name}.json'
        if path.is_file():
            x = json.loads(path.read_text())
            if abs(x[0] - e0) > eps:
                print(path, x[0], x[0] - e0)
            if abs((x[4] - x[0] - de0) / e0) > eps:
                print(path, 'D', x[4] - x[0], x[4] - (e0 + de0))
            if mode == 1:
                t = x[1]
                i = x[2]
            elif mode == 2:
                t = x[5]
                i = x[6]
            else:
                t = x[1] + x[5]
                i = x[2] + x[6]
        else:
            t = np.inf
            i = 999
        data[name] = (t, i)
    return data


def summary(folders: list[Path], mode: int) -> None:
    from gpaw.new.logger import GREEN, RED, RESET
    alldata = [read(folder, mode) for folder in folders]
    for i, folder in enumerate(folders):
        print(i + 1, folder)
    print('-----------------' + '+-----------------------' * len(folders))
    scores = [0.0] * len(folders)
    N = 0
    for r, name in enumerate(REFERENCES):
        print(f'{r + 1:2} {name:12} ', end='')
        times = [data[name][0] for data in alldata]
        iters = [data[name][1] for data in alldata]
        t0 = times[0]
        if max(times) < np.inf:
            N += 1
        for n, (t, i) in enumerate(zip(times, iters)):
            if t == np.inf:
                line = ' | -------(---) -------%'
            else:
                percent = f'{(t / t0 - 1) * 100:+7.1f}%'
                if t < (0.98 * t0):
                    percent = GREEN + percent + RESET
                elif t > (1.02 * t0):
                    percent = RED + percent + RESET
                line = f' | {t:7.1f}({i:3}) {percent}'
            print(line, end='')
            if max(times) < np.inf:
                scores[n] += t / t0
        print()
    print('-----------------' + '+-----------------------' * len(folders) +
          '\n           ', end='')
    for s in scores:
        print(f'{(s / N - 1) * 100:+21.1f}%', end='')
    if mode == 3:
        print('\n           ', end='')
        for data in alldata:
            s, _ = score({name: t for name, (t, i) in data.items()})
            print(f'{s:22.2f}', end='')
    print()


def average(folders: list[Path]) -> None:
    data: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(8))
    for folder in folders:
        for path in folder.glob('*-*.json'):
            x = json.loads(path.read_text())
            data[path.stem] += np.array(x)
    for name in NAMES:
        if name not in data:
            continue
        x = data[name]
        e1, t1, i1, m1, e2, t2, i2, m2 = x / len(folders)
        print(
            f'    "{name}": ['
            f'{e1:.6f}, {t1:.3f}, {round(i1):.0f}, {int(m1)}, '
            f'{e2:.6f}, {t2:.3f}, {round(i2):.0f}, {int(m2)}],')


def main(arguments: list[str] | None = None, world=None):
    from argparse import ArgumentParser
    world = normalize_communicator(world)

    parser = ArgumentParser()
    parser.add_argument(
        '-m', '--mode', type=int, default=3,
        help='1: first step, 2: second step, 3: both (default).')
    parser.add_argument(
        'folder', nargs='*',
        help='Folder with <name>.json files.')
    parser.add_argument(
        '-a', '--average', action='store_true',
        help='Write average.')
    args = parser.parse_args(arguments)
    if args.folder:
        folders = [Path(folder) for folder in args.folder]
        summary(folders=folders, mode=args.mode)
        if args.average:
            average(folders)
        return

    print('name       natoms ndim IBZ spin bands cores  vol '
          '(lengths)          (angles)')
    for name, (e, de, t1, t2, cores) in REFERENCES.items():
        atoms = systems[name]()
        info = get_calculation_info(atoms, comm=world, **PARAMS)
        print(f'{name:12} {len(atoms):4}    {atoms.pbc.sum()}',
              end=' ')
        print(f'{len(info.ibz):3}    {info.ncomponents}   {info.nbands:3}',
              end='')
        print(f' {cores} {atoms.cell.volume:7.1f}',
              end=' ')
        a, b, c, A, B, C = cell_to_cellpar(atoms.cell)
        print(f'({a:5.1f},{b:5.1f}{c:5.1f}) ({A:5.1f},{B:5.1f},{C:5.1f})')


if __name__ == '__main__':
    main()
