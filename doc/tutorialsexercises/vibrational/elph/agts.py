from myqueue.workflow import run


def workflow():
    el = run(script='effective_potential.py', cores=16, tmax='4h')
    scf = run(script='scf.py', cores=16, tmax='10m')
    with el:
        sc = run(script='supercell.py', cores=4, tmax='1h')
    with el, sc, scf:
        with run(script='gmatrix.py', cores=1):
            run(function=check)


def check():
    """Read result and make sure it's OK."""
    import numpy as np
    from ase.data import atomic_masses

    g_sqklnn = np.load('gsqklnn.npy')
    # VBM at Gamma (k-point 665 of the 11x11x11 grid), q = 0, optical
    # modes 3:6, degenerate valence bands 1:4.  The bare matrix uses
    # 1 amu as reference mass; convert to the unit-cell mass as in
    # PRB 104, 195201 (2021), Eq. (2).
    m_cell = 2 * atomic_masses[14]
    M_lnn = np.sqrt(m_cell) * g_sqklnn[0, 0, 665, 3:6, 1:4, 1:4]
    # Individual elements depend on the basis within the degenerate
    # subspaces; A must be proportional to the identity by symmetry.
    A_nn = np.einsum('lnm,lnp->mp', M_lnn.conj(), M_lnn)
    a = np.trace(A_nn).real / 3
    assert abs(A_nn - a * np.eye(3)).max() < 0.05 * a
    D = np.sqrt(3 * a)
    print(f'D = {D:.3f} eV/Ang')
    # TODO: set D_ref from the next AGTS run (#1667) and enable:
    # assert np.isclose(D, D_ref, rtol=0.01)
