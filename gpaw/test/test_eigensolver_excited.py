import numpy as np
import pytest

from gpaw import GPAW


@pytest.mark.parametrize('xc', ['LDA', 'HSE06'])
@pytest.mark.parametrize('eigensolver', ['ppcg', 'etdm-fdpw'])
def test_directopt_pw(in_tmp_dir, gpw_files, xc, eigensolver):

    # homo-lumo in spin 0
    f_sn = [[1, 1, 1, 0, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0]]

    calc_params = {'xc': xc,
                   'mode': {'name': 'pw', 'ecut': 300},
                   'spinpol': True,
                   'symmetry': 'off',
                   'nbands': 9,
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
    eps_sn = np.array([atoms.calc.get_eigenvalues(spin=s).copy()
                       for s in range(atoms.calc.wfs.nspins)])

    etot_lda_t = 0.02710746026861818

    forces_lda_t = np.array([[-4.07592398, -5.43988215, 0],
                             [5.57278083, -0.100626154, 0],
                             [-1.52852289, 5.38470741, 0]])

    eps_lda_t = np.array([[-31.00632768, -17.29417227, -13.81598454,
                           -11.538142, -2.92328068, -0.85383726,
                           -0.34186246, 0.23897052, 0.4464164],
                          [-32.22249285, -17.74114796, -14.45723195,
                           -14.10151576, -2.35115911, -0.24602332,
                           -0.10057968, 0.56965455, 0.7189467]])

    etot_hse_t = -1.0482493853020138

    forces_hse_t = np.array([[-3.50206478, -4.96334691, 0],
                             [4.86012086, -8.73646523e-02, 0],
                             [-1.34597662, 4.70391796, 0]])

    eps_hse_t = np.array([[-33.71841736, -18.94684907, -15.50821912,
                           -9.07793969, -3.15340337, -0.58466522,
                           -0.1950216, 0.42453821, 0.60167435],
                          [-35.55109836, -19.30099, -16.05288483,
                           -16.04693733, -1.31718473, 0.58846755,
                           1.00429329, 1.45746429, 1.6155918]])

    etot_t = {'LDA': etot_lda_t, 'HSE06': etot_hse_t}
    forces_t = {'LDA': forces_lda_t, 'HSE06': forces_hse_t}
    eps_t = {'LDA': eps_lda_t, 'HSE06': eps_hse_t}

    print('etot=', etot)
    print('forces=', forces)
    print('eps_sn=', eps_sn)

    assert eps_sn[:, :8] == pytest.approx(eps_t[xc][:, :8], abs=1e-3)
    assert forces == pytest.approx(forces_t[xc], abs=1e-3)
    assert etot == pytest.approx(etot_t[xc], abs=1e-5)
