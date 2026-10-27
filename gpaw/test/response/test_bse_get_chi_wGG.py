import numpy as np
import pytest
from ase.build import bulk

from gpaw import FermiDirac
from gpaw.response.bse import BSE


@pytest.mark.response
@pytest.mark.parametrize('tda', [False, True])
def test_bse_plus(tda, in_tmp_dir, scalapack, mpi):
    calc = mpi.GPAW(mode='pw',
                    kpts={'size': (2, 2, 2), 'gamma': True},
                    occupations=FermiDirac(0.01),
                    nbands=8,
                    symmetry='off',
                    convergence={'bands': -4, 'density': 1e-7,
                                 'eigenstates': 1e-10})

    a = 5.431
    atoms = bulk('Si', 'diamond', a=a)
    atoms.calc = calc
    atoms.get_potential_energy()
    calc.write('Si.gpw', 'all')

    val = range(4) if tda else range(8)
    cond = range(4, 8) if tda else range(8)
    bse = BSE('Si.gpw',
              ecut=20,
              valence_bands=val,
              conduction_bands=cond,
              eshift=0,
              mode='BSE',
              nbands=8,
              q_c=[0.0, 0.0, 0.0],
              comm=mpi.comm)
    w_w = np.array([-3, 0, 6])
    chi_irr_bse_wGG = bse.get_chi_wGG(eta=0.2, optical=True, irreducible=True,
                                  w_w=w_w)
    ref = [(-0.12319305784052169 - 0.005900101520066767j),
           (-3.519763508433997e-10 - 0.035759806607911705j),
           (3.031540803184087e-05 - 0.0004896329314266086j)]

    ref_ntda = [(-0.12062692823607513 - 0.007967378306545791j),
                (1.2221039158990135e-06 - 0.0395577620626965j),
                (-4.0745632474313676e-05 - 0.0005604860798409453j)]

    for i, r in enumerate(ref if tda else ref_ntda):
        assert chi_irr_bse_wGG[i, i, i + 1] == pytest.approx(r, abs=1e-6, rel=1e-4)

    # At q = 0, v * chi should be 4 pi times the head of chi_GG.
    vchi_w = bse.get_vchi(w_w=w_w, eta=0.2, optical=True, irreducible=True)
    assert vchi_w == pytest.approx(4 * np.pi * chi_irr_bse_wGG[:, 0, 0],
                                   rel=1e-10, abs=1e-10)

    # Static v * chi with and without Tamm-Dancoff approximation agree
    # within 10 %. Without the antiresonant poles, the Tamm-Dancoff value
    # would be about half as large and have an imaginary part.
    vchi0 = bse.get_vchi(w_w=np.array([0.0]), eta=0.2, optical=True,
                         irreducible=True)[0]
    ref_vchi0 = -107.37173172149812 if tda else -101.34891896530775
    assert vchi0 == pytest.approx(ref_vchi0, abs=1e-6, rel=1e-4)
