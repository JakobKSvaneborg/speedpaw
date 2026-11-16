import pytest
from ase import Atoms

from gpaw.dft import GPAW, PW
from gpaw.mpi import world


def par(size):
    kb = []
    for k in range(1, 3):
        if size % k != 0:
            continue
        for b in range(1, size // k + 1):
            if (size // k) % b == 0:
                kb.append((k, b))
    return kb


@pytest.mark.parametrize(
    'kb',
    [pytest.param((k, b), id=f'k{k}b{b}') for k, b in par(world.size)])
@pytest.mark.parametrize('dd', [True, False])
def test_all(kb, dd):
    k, b = kb
    a = Atoms('O2',
              [[0, 0, 0], [1.2, 0, 0]],
              cell=[6, 5, 5.5],
              magmoms=[1, 1],
              pbc=1)
    a.center()

    kwargs = dict(
        mode=PW(400),
        convergence={'density': 1e-6,
                     'forces': 1e-4},
        mixer={'beta': 0.25},
        xc='HSE06')
    a.calc = GPAW(
        parallel={'kpt': k, 'band': b, 'distribute_density': dd},
        # txt=None,
        **kwargs)
    e1 = a.get_potential_energy()
    print(e1)
    assert e1 == pytest.approx(-11.958979139905246)
    f = a.get_forces()
    f0 = -1.47358667
    print(f, f0)
    assert f.ravel() == pytest.approx([f0, 0, 0, -f0, 0, 0], abs=1e-3)


if __name__ == '__main__':
    import sys
    test_all([int(x) for x in sys.argv[1:]], True)
