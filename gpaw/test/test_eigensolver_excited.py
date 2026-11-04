import numpy as np
import pytest

from gpaw import GPAW


@pytest.mark.parametrize('eigensolver', ['ppcg', 'etdm-fdpw'])
def test_directopt_pw(in_tmp_dir, gpw_files, eigensolver):

    # homo-lumo in spin 0
    f_sn = [[1, 1, 1, 0, 1, 0],
            [1, 1, 1, 1, 0, 0]]

    calc_params = {'mode': {'name': 'pw', 'ecut': 300},
                   'spinpol': True,
                   'symmetry': 'off',
                   'convergence': {'eigenstates': 1e-10},
                   'occupations': {'name': 'fixed', 'numbers': f_sn}}

    if eigensolver == 'etdm-fdpw':
        calc_params['eigensolver'] = {'name': 'etdm-fdpw',
                                      'converge_unocc': True}
        calc_params['mixer'] = {'backend': 'no-mixing'}
    else:
        calc_params['eigensolver'] = {'name': eigensolver}

    calc = GPAW(gpw_files['h2o_mom_do_pw'], txt='-')
    atoms = calc.get_atoms()

    calc = GPAW(**calc_params,
                txt='-',
                legacy_gpaw=False)
    atoms.calc = calc

    etot = atoms.get_potential_energy()
    forces = atoms.get_forces()
    eps_sn = [atoms.calc.get_eigenvalues(spin=s).copy()
              for s in range(atoms.calc.wfs.nspins)]

    etot_t = 0.02710746026861818

    forces_t = np.array([[-4.07592398, -5.43988215, 0],
                         [5.57278083, -0.100626154, 0],
                         [-1.52852289, 5.38470741, 0]])

    eps_t = np.array([[-31.00632768, -17.29417227, -13.81598454,
                      -11.538142, -2.92328068, -0.85383726],
                     [-32.22249285, -17.74114796, -14.45723195,
                      -14.10151576, -2.35115911, -0.24602332]])

    print('etot=', etot)
    print('forces=', forces)
    print('eps_sn=', eps_sn)

    assert etot == pytest.approx(etot_t, abs=1e-5)
    assert forces == pytest.approx(forces_t, abs=1e-3)
    assert eps_sn == pytest.approx(eps_t, abs=1e-3)


if __name__ == '__main__':
    test_directopt_pw()
