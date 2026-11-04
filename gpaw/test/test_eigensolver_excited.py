import numpy as np
import pytest

from gpaw import GPAW
from gpaw.mom import prepare_mom_calculation


def test_directopt_pw(in_tmp_dir, gpw_files):
    gpaw_new = False

    # homo-lumo in spin 0
    f_sn = [[1, 1, 1, 0, 1, 0],
            [1, 1, 1, 1, 0, 0]]

    calc_params = {'mode': {'name': 'pw', 'ecut': 300},
                   'spinpol': True,
                   'symmetry': 'off',
                   #'eigensolver': {'name': 'ppcg'},
                   'eigensolver': {'name': 'etdm-fdpw',
                                   'converge_unocc': True},
                   'mixer': {'backend': 'no-mixing'},
                   'convergence': {'eigenstates': 1e-10},
                   'occupations': {'name': 'fixed', 'numbers': f_sn}}

    calc = GPAW(gpw_files['h2o_mom_do_pw'],
                txt='-',
                legacy_gpaw=not gpaw_new)
    atoms = calc.get_atoms()
    atoms.calc = calc

    if not gpaw_new:
        calc.set(eigensolver=dict(name='etdm-fdpw',
                                  excited_state=True))
        prepare_mom_calculation(calc, atoms, f_sn)
    else:
        calc = GPAW(**calc_params,
                    txt='-',
                    legacy_gpaw=not gpaw_new)
        atoms.calc = calc

    etot = atoms.get_potential_energy()
    forces = atoms.get_forces()
    eps_sn = [atoms.calc.get_eigenvalues(spin=s).copy()
              for s in range(atoms.calc.wfs.nspins)]

    if gpaw_new:
        etot_t = 0.02710746026861818
        forces_t = np.array([[-4.07592398, -5.43988215, 0],
                             [5.57278083, -0.100626154, 0],
                             [-1.52852289, 5.38470741,  0]])
        eps_t= np.array([[-31.00632768, -17.29417227, -13.81598454,
                          -11.538142, -2.92328068,  -0.85383726],
                         [-32.22249285, -17.74114796, -14.45723195,
                          -14.10151576, -2.35115911,  -0.24602332]])
    else:
        etot_t = 0.02712103020017879
        forces_t = np.array([[-4.08791361, -5.45516065, 0],
                             [5.57778427, -0.102007679, 0],
                             [-1.53116288, 5.38954128, 0]])


    print('etot=', etot)
    print('forces=', forces)
    print('eps_sn=', eps_sn)

    assert etot == pytest.approx(etot_t, abs=1e-5)
    assert forces == pytest.approx(forces_t, abs=1e-3)
    assert eps_sn == pytest.approx(eps_t, abs=1e-3)


if __name__ == '__main__':
    test_directopt_pw()
