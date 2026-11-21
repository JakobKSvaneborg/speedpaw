from myqueue.workflow import run


def workflow():
    # Step 1: Finite displacement run in supercell
    disp = run(script='displacement.py', tmax='10h', cores=48)
    # Step 1a: Obtain unit cell wavefunctions (LCAO)
    scf = run(script='scf.py', cores=24, tmax='15m')
    with disp:
        # Step 2: Project derivative onto LCAO orbitals
        sc = run(script='supercell.py', tmax='1h', cores=4)
    with disp:
        # Step 3a: Extract phonon modes
        ph = run(script='phonons.py', cores=1)
    with scf:
        # Step 3b: Extract dipole moments
        run(script='dipolemoment.py', cores=1)
    with disp, sc, scf, ph:
        with run(script='gmatrix.py', cores=1):
            with run(script='raman.py', cores=1):
                with run(script='plot_spectrum.py', cores=1):
                    run(function=check)


def check():
    """Read result and print the quantities to be checked.

    No asserts for now: the D6h selection rules (only A1g in zz, only E2g
    in xy+yx) are not yet reproduced, because the k-point grid is not
    closed under the point group and the electron-side supercell matrix
    is not symmetric (no minimum-image treatment).  To be enabled once
    this is fixed (#1667).
    """
    import numpy as np
    from gpaw.test import findpeak

    ri = np.load('raman_spectrum.npy')
    energy, xxyy, xy, xz, zz = ri
    imax = ri[1:].max()

    def at(spectrum, e):
        return np.interp(e, energy, spectrum) / imax

    e_a1g, i_a1g = findpeak(energy, zz)
    e_e2g, _ = findpeak(energy, xy)
    print(e_a1g, i_a1g, e_e2g, at(xy, e_a1g), at(zz, e_e2g))


if __name__ == '__main__':
    check()
