import warnings

import numpy as np
import pytest
from ase.build import bulk
from ase.dft.bee import BEEFEnsemble, readbee

import gpaw.cgpaw as cgpaw
from gpaw import GPAW, PW
from gpaw.mpi import world
from gpaw.test import gen


@pytest.mark.mgga
@pytest.mark.libxc
@pytest.mark.slow
@pytest.mark.parametrize('xc', ['mBEEF', 'BEEF-vdW', 'mBEEF-vdW'])
def test_beef(in_tmp_dir, xc):
    if xc[0] == 'm':
        assert cgpaw.lxcXCFuncNum('MGGA_X_MBEEF') is not None

    results = {'mBEEF': (5.449, 0.056),
               'BEEF-vdW': (5.484, 0.071),
               'mBEEF-vdW': (5.426, 0.025)}

    kwargs = dict()
    if xc == 'mBEEF-vdW':
        kwargs['setups'] = dict(Si=gen('Si', xcname='PBEsol'))

    E = []
    V = []
    for a in np.linspace(5.4, 5.5, 3):
        si = bulk('Si', a=a)
        si.calc = GPAW(txt='Si-' + xc + '.txt',
                       xc=xc,
                       kpts=[2, 2, 2],
                       convergence={'density': 1e-3,
                                    'eigenstates': 1e-4},
                       mode=PW(200),
                       **kwargs)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', module='gpaw.xc.libxc')
            E.append(si.get_potential_energy())
        ens = BEEFEnsemble(si.calc, verbose=False)
        ens.get_ensemble_energies(200)
        ens.write(f'Si-{xc}-{a:.3f}')
        V.append(si.get_volume())
    p = np.polyfit(V, E, 2)
    v0 = np.roots(np.polyder(p))[0]
    a = (v0 * 4)**(1 / 3)

    a0, da0 = results[xc]

    assert abs(a - a0) < 0.002, (xc, a, a0)

    if world.rank == 0:
        E = []
        for a in np.linspace(5.4, 5.5, 3):
            e = readbee(f'Si-{xc}-{a:.3f}')
            E.append(e)

        A = []
        for energies in np.array(E).T:
            p = np.polyfit(V, energies, 2)
            assert p[0] > 0, (V, E, p)
            v0 = np.roots(np.polyder(p))[0]
            A.append((v0 * 4)**(1 / 3))

        A = np.array(A)
        a = A.mean()
        da = A.std()

        print(f'a(ref) = {a0:.3f} +- {da0:.3f}')
        print(f'a      = {a:.3f} +- {da:.3f}')
        assert abs(a - a0) < 0.01
        assert abs(da - da0) < 0.01
