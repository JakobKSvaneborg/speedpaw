"""Basic test of elph/supercell/

"""
import warnings

import numpy as np
import pytest
from ase.build import bulk
from ase.phonons import Phonons
from ase.units import Bohr
from ase.utils.filecache import MultiFileJSONCache

from gpaw import GPAW
from gpaw.elph import Supercell
from gpaw.elph.supercell import (VersionError, _refcell_offset,
                                 check_supercell_cache_version)
from gpaw.mpi import serial_comm, world
from gpaw.test.elph.conftest import _supercell_calc
from gpaw.utilities import unpack_hermitian

SUPERCELL = (2, 1, 1)

g00 = np.array([[[[-7.83688132e-11, 6.49166126e-03],
                  [6.49166126e-03, 2.36718522e-02]],
                 [[1.75091083e-02, 6.49166131e-03],
                  [7.63448402e-03, 5.64258938e-11]]],
                [[[1.75091083e-02, 7.63448402e-03],
                  [6.49166131e-03, 5.64258938e-11]],
                 [[8.08818123e-11, -7.63448397e-03],
                  [-7.63448397e-03, -2.36718522e-02]]]])


@pytest.mark.slow
@pytest.mark.skipif(world.size > 2,
                    reason='world.size > 2')
@pytest.mark.elph
def test_supercell(session_tmp_path, supercell_cache, comm):
    # Generate supercell_cache
    supercell_cache

    # read supercell matrix
    g_xsNNMM, basis_info = Supercell.load_supercell_matrix()
    assert g_xsNNMM.shape == (6, 1, 2, 2, 2, 2)
    print(g_xsNNMM[0, 0])
    assert g_xsNNMM[0, 0] == pytest.approx(g00, rel=1e-2, abs=1e-4)


def _fd_hamiltonian_derivative(atoms, kpts, a: int, v: int):
    """``[H(+delta) - H(-delta)] / (2 delta)`` without kinetic term.

    ``R = 0`` block of the supercell, built from the cached potentials and
    dH with projectors at the displaced positions.  Serial on every rank.
    Returns the matrix and the slice of orbitals on the displaced atom.
    """
    cache = MultiFileJSONCache('elph')
    delta = cache['info']['delta']
    gpts = list(np.array(cache['eq']['Vt_sG']).shape[1:])
    a_sc = len(atoms) * _refcell_offset(SUPERCELL) + a
    name = f'{a}{"xyz"[v]}'
    H_pm = []
    for sign in [1, -1]:
        atoms_N = atoms * SUPERCELL
        atoms_N.positions[a_sc, v] += sign * delta
        calc = GPAW(mode='lcao', basis='dz(dzp)', gpts=gpts, txt=None,
                    kpts={'size': kpts, 'gamma': True},
                    symmetry={'point_group': False},
                    communicator=serial_comm)
        calc.create_new_calculation(atoms_N)
        dft = calc.dft
        disp = cache[name + ('+' if sign == 1 else '-')]
        vt_R = dft.density.nt_sR.desc.empty()
        vt_R.scatter_from(np.asarray(disp['Vt_sG'])[0])
        H_MM = 0.0
        for wfs in dft.ibzwfs:
            bfs = wfs.basis
            V_xMM = bfs.calculate_potential_matrices(vt_R.data)
            V_MM = np.array(V_xMM[0], complex)
            if wfs.dtype == complex:
                phase_x = np.exp(-2j * np.pi * bfs.sdisp_xc[1:] @ wfs.kpt_c)
                V_MM += np.einsum('x,xMN->MN', 2 * phase_x, V_xMM[1:])
                V_MM = 0.5 * (V_MM + V_MM.T.conj())
            else:
                V_MM = np.tril(V_MM) + np.tril(V_MM, -1).T
            for b, P_Mi in wfs.P_aMi.items():
                dH_ii = unpack_hermitian(np.asarray(disp['dH_all_asp'][b])[0])
                V_MM += P_Mi.conj() @ dH_ii @ P_Mi.T
            H_MM = H_MM + wfs.weight * V_MM
        H_pm.append(H_MM.real)
        M1 = bfs.M_a[a_sc]
        M2 = M1 + wfs.setups[a_sc].nao
    return (H_pm[0] - H_pm[1]) / (2 * delta / Bohr), slice(M1, M2)


@pytest.mark.slow
@pytest.mark.skipif(world.size > 2, reason='world.size > 2')
@pytest.mark.elph
@pytest.mark.parametrize('fixture, name, kpts', [
    ('supercell_cache_fd', 'supercell_fd', (1, 4, 4)),
    ('supercell_cache_notrs', 'supercell_notrs', (1, 4, 4)),
    pytest.param('supercell_cache_gamma', 'supercell_gamma', (1, 1, 1),
                 marks=pytest.mark.skipif(
                     world.size > 1, reason='Gamma-only needs domain '
                     'parallelisation for world.size > 1'))])
def test_supercell_finite_difference(session_tmp_path, request,
                                     fixture, name, kpts):
    """g equals dH/du for orbitals not on the displaced atom.

    Covers the local, dH^1 and projector-derivative terms and the k-sum.
    """
    request.getfixturevalue(fixture)
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    supercell_cache = MultiFileJSONCache(name)
    a = 0
    for v in range(3):
        fd_MM, on_atom = _fd_hamiltonian_derivative(atoms, kpts, a, v)
        g_NNMM = supercell_cache[str(3 * a + v)][0]
        N, _, m, _ = g_NNMM.shape
        g_MM = g_NNMM.swapaxes(1, 2).reshape(N * m, N * m)
        keep = np.ones(len(g_MM), bool)
        keep[on_atom] = False
        mask = np.ix_(keep, keep)
        assert g_MM[mask] == pytest.approx(fd_MM[mask], abs=1e-5)


@pytest.mark.slow
@pytest.mark.skipif(world.size > 1, reason='Gamma-only needs domain '
                    'parallelisation for world.size > 1')
@pytest.mark.elph
def test_supercell_gamma_symmetry(session_tmp_path, supercell_cache_gamma):
    supercell_cache_gamma
    g_xsNNMM, _ = Supercell.load_supercell_matrix(name='supercell_gamma')
    assert np.allclose(g_xsNNMM, g_xsNNMM.swapaxes(2, 3).swapaxes(4, 5),
                       atol=1e-10)


@pytest.mark.elph
@pytest.mark.parametrize('supercell', [(1, 1, 1), (2, 1, 1), (3, 2, 4),
                                       (2, 2, 2), (1, 3, 1)])
def test_refcell_offset(supercell):
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    ph = Phonons(atoms, supercell=supercell, center_refcell=True,
                 use_mean_minimum_images=False)
    offset = _refcell_offset(supercell)
    assert offset == ph.refcell_offset
    # gmatrix assumes the displaced atoms sit at R = 0
    assert (ph.lattice_vectors_array[offset] == 0).all()


@pytest.mark.elph
def test_cache_version_check():
    with pytest.raises(VersionError):
        check_supercell_cache_version({'supercell': (2, 1, 1)})
    with pytest.warns(UserWarning, match='recalculate'):
        check_supercell_cache_version({'sc_version': 1,
                                       'supercell': (2, 1, 1)})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        check_supercell_cache_version({'sc_version': 1,
                                       'supercell': (1, 1, 1)})
        check_supercell_cache_version({'sc_version': 2,
                                       'supercell': (2, 1, 1)})


@pytest.mark.skipif(world.size > 2, reason='world.size > 2')
@pytest.mark.elph
def test_point_group_not_supported(session_tmp_path, elph_cache):
    atoms = bulk('Li', crystalstructure='bcc', a=3.51, cubic=True)
    calc = _supercell_calc(elph_cache, symmetry={'point_group': True})
    calc.create_new_calculation(atoms * SUPERCELL)
    sc = Supercell(atoms, supercell=SUPERCELL,
                   supercell_name='supercell_pg', indices=[0])
    with pytest.raises(NotImplementedError, match='Point-group'):
        sc.calculate_supercell_matrix(calc)
