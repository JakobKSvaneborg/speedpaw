"""Convention tests for elph/gmatrix.

Covers the Bloch phase signs (via the real transform code path), the
gauge of the phonon mode vectors, acoustic-mode detection, atom ordering
and the ASE version guard.
"""
import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.phonons import Phonons
from ase.units import Bohr, Hartree
from ase.utils.timing import Timer

from gpaw import GPAW
from gpaw.elph import ElectronPhononMatrix
from gpaw.mpi import serial_comm


class FakeElectronPhononMatrix(ElectronPhononMatrix):
    def _set_supercell_cache(self, supercell_cache, load_sc_as_needed):
        pass

    def _read_phonon_cache(self):
        pass


def bare_elph(atoms, **attrs) -> ElectronPhononMatrix:
    """Instance without caches; attributes set directly."""
    elph = ElectronPhononMatrix.__new__(ElectronPhononMatrix)
    elph.comm = serial_comm
    elph.timer = Timer()
    elph.atoms = atoms
    for key, value in attrs.items():
        setattr(elph, key, value)
    return elph


@pytest.mark.serial
@pytest.mark.elph
@pytest.mark.parametrize('precalc', [True, False])
def test_bloch_phase_convention(in_tmp_dir, precalc):
    """Transform of a supercell overlap must give C_k^* S(k) C_k^T = 1.

    The supercell overlap replaces the supercell g-matrix and the modes are
    the bare displacement directions, so this tests the Bloch phases in
    _precalculate_ket and _bloch_matrix against GPAW's own convention.
    k = +-1/3 has complex C_k, where a sign error shows.
    """
    prim = bulk('Li', 'bcc', a=3.51, cubic=True)
    nsc = 3
    common = dict(mode='lcao', basis='sz(dzp)', symmetry='off', txt=None,
                  convergence={'density': 1e-3})

    sc = prim * (nsc, 1, 1)
    calc_sc = GPAW(kpts={'size': (1, 1, 1), 'gamma': True}, **common)
    sc.calc = calc_sc
    sc.get_potential_energy()
    wfs_sc = next(iter(calc_sc.dft.ibzwfs))
    S_MM = wfs_sc.S_MM.data.real.copy()
    S_MM = np.tril(S_MM) + np.tril(S_MM, -1).T
    M = len(S_MM) // nsc
    S_NNMM = S_MM.reshape(nsc, M, nsc, M).swapaxes(1, 2).copy()
    R_Nc = np.indices((nsc, 1, 1)).reshape(3, -1).T
    R_Nc -= np.array([nsc // 2, 0, 0])

    calc = GPAW(kpts={'size': (nsc, 1, 1), 'gamma': True}, **common)
    prim.calc = calc
    prim.get_potential_energy()
    ibzwfs = calc.dft.ibzwfs
    kpt_kc = ibzwfs.ibz.kpt_kc
    assert np.abs(kpt_kc[:, 0]).max() == pytest.approx(1 / 3)
    C_knM = np.array([wfs.C_nM.data for wfs in ibzwfs], complex)
    nk, nbands, nao = C_knM.shape

    elph = bare_elph(prim, indices=[0], lattice_vectors_array=R_Nc)
    elph._yield_g_NNMM = lambda x, s: S_NNMM
    elph._yield_g_NNMM_as_needed = lambda x, s: S_NNMM
    elph._phonon_modes = lambda q_c: (np.ones(3), np.eye(3))

    if precalc:
        g_xNkMn = np.zeros((3, nsc, nk, nao, nbands), complex)
        elph._precalculate_ket(g_xNkMn, C_knM, kpt_kc, 0)
    for k, k_c in enumerate(kpt_kc):
        if precalc:
            g_xnn = elph._bloch_matrix(g_xNkMn[:, :, k], C_knM[k], k_c,
                                       np.zeros(3), prefactor=False)
        else:
            g_xnn = elph._bloch_matrix(C_knM[k], C_knM[k], k_c,
                                       np.zeros(3), prefactor=False, s=0)
        O_xnn = g_xnn / (Hartree / Bohr) / nsc
        assert O_xnn == pytest.approx(
            np.broadcast_to(np.eye(nbands), O_xnn.shape), abs=1e-10)


@pytest.mark.elph
def test_phonon_modes_cell_gauge(in_tmp_dir):
    """Mode vectors from _phonon_modes must be eigenvectors of the
    unit-cell-gauge dynamical matrix sum_N D_N exp(2 pi i q.R_N)."""
    atoms = bulk('Cu', 'fcc', a=3.6, cubic=True)
    atoms.positions += 0.3  # generic origin, tau_a != 0
    # Odd supercell: D(q) is Hermitian for any q
    ph = Phonons(atoms, EMT(), supercell=(3, 3, 3), delta=0.01,
                 name='phonon', center_refcell=True,
                 use_mean_minimum_images=False)
    ph.run()
    ph.read(acoustic=True)

    elph = bare_elph(atoms, phonon=ph, indices=list(range(len(atoms))))

    # Equal masses, so the mass scaling is a common factor
    D_avNav = ph.C_avNav / atoms.get_masses()[0]
    R_Nc = ph.lattice_vectors_array
    nx = 3 * len(atoms)
    for q_c in np.array([[0.1, 0.2, 0.3], [0.5, 0.0, 0.25]]):
        _, u_lx = elph._phonon_modes(q_c)
        phase_N = np.exp(2j * np.pi * R_Nc @ q_c)
        D_xx = np.einsum('avNbw,N->avbw', D_avNav, phase_N).reshape(nx, nx)
        for u_x in u_lx:
            Du_x = D_xx @ u_x
            lam = np.vdot(u_x, Du_x) / np.vdot(u_x, u_x)
            assert np.linalg.norm(Du_x - lam * u_x) < 1e-8 * max(
                np.linalg.norm(Du_x), 1e-8)


@pytest.mark.elph
def test_acoustic_modes(in_tmp_dir):
    """Acoustic modes found from eigenvectors at q = 0 and q = G,
    independent of mode order; unequal masses test the mass weighting."""
    atoms = bulk('Cu', 'fcc', a=3.7, cubic=True)
    atoms.symbols[0] = 'Au'  # L1_2 Cu3Au
    atoms.positions += 0.3
    ph = Phonons(atoms, EMT(), supercell=(3, 3, 3), delta=0.01,
                 name='phonon', center_refcell=True,
                 use_mean_minimum_images=False)
    ph.run()
    ph.read(acoustic=True)

    elph = bare_elph(atoms, phonon=ph, indices=list(range(len(atoms))))
    nmodes = 3 * len(atoms)
    for q_c in np.array([[0, 0, 0], [1, 0, 0], [0, -1, 2]], float):
        _, u_lx = elph._phonon_modes(q_c)
        l_i = elph._acoustic_modes(u_lx)
        assert len(l_i) == 3
        # u = e / sqrt(m): rigid translations are uniform over atoms
        u_lav = u_lx[l_i].reshape(3, len(atoms), 3)
        assert u_lav == pytest.approx(
            np.broadcast_to(u_lav[:, :1], u_lav.shape), abs=1e-8)
        # As if an imaginary optical mode sorted below the acoustic ones
        assert sorted(elph._acoustic_modes(u_lx[::-1])) == sorted(
            nmodes - 1 - l_i)

    # No translational modes if only some atoms are displaced
    elph = bare_elph(atoms, phonon=ph, indices=[0, 1])
    with pytest.warns(UserWarning, match='Not all atoms'):
        assert len(elph._acoustic_modes(np.zeros((6, 6)))) == 0


@pytest.mark.elph
def test_atom_order(comm):
    """Displacement order follows the Phonons atom order."""
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True) * (2, 1, 1)
    phonon = {'name': 'phonon', 'select_atoms': [3, 1]}
    elph = FakeElectronPhononMatrix(atoms, None, phonon, indices=[1, 3],
                                    use_mean_minimum_images=False,
                                    comm=comm)
    assert elph.indices == [3, 1]

    elph._yield_g_NNMM_as_needed = lambda x, s: np.full((1, 1, 2, 2),
                                                        float(x))
    g_xNkMn = np.zeros((6, 1, 1, 2, 2), complex)
    elph._precalculate_ket(g_xNkMn, np.eye(2, dtype=complex)[np.newaxis],
                           np.zeros((1, 3)), 0)
    assert g_xNkMn[:, 0, 0, 0, 0].real.tolist() == [9, 10, 11, 3, 4, 5]

    with pytest.raises(ValueError):
        FakeElectronPhononMatrix(atoms, None, phonon, indices=[0, 1],
                                 use_mean_minimum_images=False, comm=comm)

    # Default: the atoms of the phonon calculation
    elph = FakeElectronPhononMatrix(atoms, None, phonon,
                                    use_mean_minimum_images=False,
                                    comm=comm)
    assert elph.indices == [3, 1]


@pytest.mark.elph
def test_old_ase_rejected(comm):
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    ph = Phonons(atoms, name='phonon', use_mean_minimum_images=False)
    del ph.atom2atom_vectors  # mimic ASE <= 3.29
    with pytest.raises(RuntimeError, match='ASE'):
        FakeElectronPhononMatrix(atoms, None, ph, comm=comm)
