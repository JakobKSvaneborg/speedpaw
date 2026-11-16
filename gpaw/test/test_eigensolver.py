import pytest
import numpy as np
from ase import Atoms
from ase.build import bulk, molecule

from gpaw import GPAW
from gpaw.mpi import world


@pytest.mark.parametrize('mode', ['pw'])
@pytest.mark.parametrize('eigensolver', ['ppcg', 'etdm-fdpw'])
@pytest.mark.parametrize('setup', ['paw', 'ae'])
def test_ae(mode, eigensolver, setup):
    occupations = {'name': 'fermi-dirac', 'width': 0.01}
    if eigensolver == 'etdm-fdpw':
        eigensolver = {'name': 'etdm-fdpw', 'converge_unocc': True}
        occupations = {'name': 'fixed',
                       'numbers': [[1, 0, 0, 0], [1, 0, 0, 0]]}
        mixer = {'backend': 'no-mixing'}
        energy_tolerance = 5e-4
    else:
        energy_tolerance = 5e-5
        mixer = {}
    eig_tolerance = 1e-3
    spinpol = False

    if mode == 'pw':
        mode_d = {'name': 'pw', 'ecut': 400, 'force_complex_dtype': True}
    elif mode == 'fd':
        mode_d = {'name': 'fd'}

    atoms = molecule('H2')
    atoms.center(vacuum=2.0)
    atoms.set_pbc(True)
    e0_t = {'ae': {'pw': -30.5129632}, 'paw': {'pw': -6.9729888}}
    nocc = 1
    eig_t = {'ae': {'pw': [-10.239929, -0.147173, 1.869714, 5.100209]},
             'paw': {'pw': [-10.386695, -0.159743, 1.876333, 5.132689]}}

    params = {'mode': mode_d,
              'nbands': -3,
              'kpts': {'size': [1, 1, 1], 'gamma': True},
              'eigensolver': eigensolver,
              'spinpol': spinpol,
              'occupations': occupations,
              'setups': setup,
              'mixer': mixer,
              'convergence': {'eigenstates': 1e-8,
                              'energy': 1e-5,
                              'bands': 'all'}}

    calc = GPAW(**params)
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    eig = atoms.calc.get_eigenvalues()
    print(eigensolver, eig)
    if 0:       # will not work with mpi
        atoms.calc.diagonalize_full_hamiltonian(nbands=8)
        eig_exact = atoms.calc.get_eigenvalues()
        print('exact', eig_exact)

    eig_test = eig_t[setup][mode]
    assert e0 == pytest.approx(e0_t[setup][mode], abs=energy_tolerance)
    assert eig[:nocc] == pytest.approx(eig_test[:nocc], abs=eig_tolerance)
    assert eig == pytest.approx(eig_test, abs=eig_tolerance)


@pytest.mark.parametrize('mode', ['pw', 'fd'])
@pytest.mark.parametrize('element', ['Al', 'Si'])
@pytest.mark.parametrize('eigensolver', ['davidson', 'ppcg', 'etdm-fdpw'])
def test_eigensolver(mode, element, eigensolver):
    energy_tolerance = 1e-4
    eig_tolerance = 5e-3
    spinpol = False

    # enforce band parallelization
    if eigensolver == 'etdm-fdpw':
        parallel = {'band': 1}
    elif world.size > 1:
        parallel = {'band': 2}
    else:
        parallel = {'band': None}

    if mode == 'pw':
        mode_d = {'name': 'pw', 'ecut': 400, 'force_complex_dtype': True}
    elif mode == 'fd':
        mode_d = {'name': 'fd'}

    if eigensolver == 'etdm-fdpw':
        eigensolver = {'name': 'etdm-fdpw', 'converge_unocc': True}
        mixer = {'backend': 'no-mixing'}
    else:
        mixer = {}

    unocc = 4
    if element == 'Si':
        a = 5.431
        atoms = bulk('Si', 'diamond', a=a)
        e0_t = {'pw': 5.399042, 'fd': 5.404165}
        # occupied eigenvalues
        nocc = 4
        eig_t = {'pw': [-6.13255919, 6.1272574, 6.1272574, 6.12725741,
                        8.20382699, 8.20382699, 8.203827, 9.27983828],
                 'fd': [-6.13244429, 6.12635448, 6.12650731, 6.12650731,
                        8.2028067, 8.2028067, 8.20310601, 9.28131683]}
    elif element == 'Al':
        a = 4.05
        d = a / 2**0.5
        atoms = Atoms('Al2', positions=[[0, 0, 0], [.5, .5, .5]], pbc=True)
        atoms.set_cell((d, d, a), scale_atoms=True)
        e0_t = {'pw': -13.094688, 'fd': -13.095997}
        nocc = 3
        eig_t = {'pw': [-4.17024355, 3.99359769, 5.29824654, 12.18991991,
                        12.41017777, 12.41017777, 15.76854433, 19.42899711],
                 'fd': [-4.1705611, 3.99314069, 5.29779531, 12.18903852,
                        12.40978286, 12.40978286, 15.76715099, 19.42739856]}

    params = {'mode': mode_d,
              'nbands': 2 * 8,
              'kpts': {'size': [1, 1, 1], 'gamma': True},
              'eigensolver': eigensolver,
              'spinpol': spinpol,
              'parallel': parallel,
              'mixer': mixer,
              'occupations': {'name': 'fermi-dirac', 'width': 0.01},
              'convergence': {'eigenstates': 1e-8,
                              'energy': 1e-5,
                              'bands': 12}}

    calc = GPAW(**params)
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    eig = atoms.calc.get_eigenvalues()
    print(eigensolver, eig)
    if 0 and mode == 'pw':  # will not work with mpi
        atoms.calc.diagonalize_full_hamiltonian(nbands=8)
        eig_exact = atoms.calc.get_eigenvalues()
        print('exact', eig_exact)

    assert e0 == pytest.approx(e0_t[mode], abs=energy_tolerance)
    assert eig[:nocc] == pytest.approx(eig_t[mode][:nocc], abs=eig_tolerance)
    eig_un = eig[:nocc + unocc]
    eig_t_un = eig_t[mode][:nocc + unocc]
    assert eig_un == pytest.approx(eig_t_un, abs=eig_tolerance)


@pytest.mark.parametrize('eigensolver', ['ppcg', 'davidson', 'etdm-fdpw'])
def test_li2(eigensolver):

    et = 2.0823375
    f1 = 0.6843574
    ft = np.array([[-f1, -f1, 0], [f1, f1, 0]])
    eigt = [4.82160777, 11.61745515, 12.92459604, 13.99053004]

    atoms = Atoms('Li2',
                  [[0, 0, 0], [0.9, 0.9, 0]],
                  cell=[2.6, 2.6, 1.4],
                  pbc=True)
    atoms.center()

    if eigensolver == 'etdm-fdpw':
        eigensolver = {'name': 'etdm-fdpw', 'converge_unocc': True}
        mixer = {'backend': 'no-mixing'}
    else:
        mixer = {}

    params = {'mode': 'pw',
              'nbands': 4,
              'kpts': {'size': [1, 1, 1], 'gamma': True},
              'eigensolver': eigensolver,
              'mixer': mixer,
              'convergence': {'bands': 4}}

    calc = GPAW(**params)
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    f0 = atoms.get_forces()
    eig0 = atoms.calc.get_eigenvalues()

    assert e0 == pytest.approx(et, abs=1e-5)
    assert f0 == pytest.approx(ft, abs=1e-3)
    assert eig0 == pytest.approx(eigt, abs=1e-4)


@pytest.mark.parametrize('eigensolver', ['ppcg', 'davidson', 'etdm-fdpw'])
def test_h2(eigensolver):

    et = -7.075390
    fz = 2.14124
    ft = np.array([[0, 0, fz], [0, 0, -fz]])
    eigt = [-10.5155343, 0.05254895, 3.32638484, 5.49102227]

    atoms = molecule('H2', cell=[4, 4, 4])
    atoms.center()
    atoms.set_pbc(True)

    if eigensolver == 'etdm-fdpw':
        eigensolver = {'name': 'etdm-fdpw', 'converge_unocc': True}
        mixer = {'backend': 'no-mixing'}
    else:
        mixer = {}

    params = {'mode': 'pw',
              'nbands': 4,
              'kpts': {'size': [1, 1, 1], 'gamma': True},
              'eigensolver': eigensolver,
              'mixer': mixer,
              'convergence': {'bands': 4}}

    calc = GPAW(**params)
    atoms.calc = calc
    e0 = atoms.get_potential_energy()
    f0 = atoms.get_forces()
    eig0 = atoms.calc.get_eigenvalues()
    print(eigensolver, e0, f0, eig0)

    assert e0 == pytest.approx(et, abs=1e-5)
    assert f0 == pytest.approx(ft, abs=1e-3)
    assert eig0 == pytest.approx(eigt, abs=1e-4)


@pytest.mark.parametrize('xc', ['LDA', 'HSE06'])
@pytest.mark.parametrize('eigensolver', ['ppcg', 'etdm-fdpw'])
def test_excited(in_tmp_dir, gpw_files, xc, eigensolver):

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

    forces_hse_t = np.array([[-3.4906693291350, -4.948806118881, 0],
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

    # print('etot=', etot)
    # print('forces=', forces)
    # print('eps_sn=', eps_sn)

    assert etot == pytest.approx(etot_t[xc], abs=1e-5)
    assert eps_sn[:, :8] == pytest.approx(eps_t[xc][:, :8], abs=1e-3)
    assert forces == pytest.approx(forces_t[xc], abs=1e-3)


if __name__ == '__main__':
    test_li2('ppcg')
