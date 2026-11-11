"""Make sure GPAW is thread-safe."""
from gpaw.dft import DFT, PW
from ase import Atoms
import pytest
from concurrent.futures import ThreadPoolExecutor


def f():
    dft = DFT(Atoms('H', cell=[3, 3, 3], pbc=True),
              mode=PW(300),
              convergence={'density': 1e-3})
    return dft.calculate_energy()


@pytest.mark.serial
def test_2_threads():
    with ThreadPoolExecutor(2) as pool:
        energies = list(pool.map(lambda _: f(), range(2)))
    e1, e2 = energies
    assert e1 == pytest.approx(e2)
