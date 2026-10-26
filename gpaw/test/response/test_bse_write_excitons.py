from unittest.mock import patch

import numpy as np
import pytest
from ase.units import Hartree

from gpaw.mpi import serial_comm
from gpaw.response.bse import BSE, VChi


def create_bse(gpwfile, comm, **kwargs):
    return BSE(gpwfile, ecut=50., nbands=8, eshift=0.8, comm=comm, **kwargs)


def check_write_excitons(gpwfile, comm):
    bse = create_bse(gpwfile, comm, valence_bands=3, conduction_bands=3,
                     deps_max=6)

    # The response function can be recalculated from the file
    bse.write_excitons('spectrum.npz')
    w_w = np.linspace(0, 10, 51)
    vchi = VChi.from_excitons_file('spectrum.npz', w_w, eta=0.1, comm=comm)
    _, epsfile_w = vchi.dielectric_function(filename=None)
    _, eps_w = bse.get_dielectric_function(filename=None, eta=0.1, w_w=w_w)
    assert np.allclose(epsfile_w, eps_w, rtol=1e-10, atol=0)

    bse.write_excitons('all.npz', neigenvectors='all')
    w_T, _, exclude_S = bse.eig_data
    nR = len(w_T)
    N = min(-(-nR // comm.size) + 2, nR - 1)  # spans two ranks in parallel
    bse.write_excitons('lowest.npz', neigenvectors=np.int64(N))

    # Check that A_TKvc are the eigenvectors of the BSE Hamiltonian
    H_SS = bse.collect_A_SS(bse.get_bse_matrix().H_sS)
    if comm.rank == 0:
        with np.load('all.npz') as data, np.load('lowest.npz') as lowest, \
             np.load('spectrum.npz') as spectrum:
            A_TKvc, k_Kc = spectrum['A_TKvc'], spectrum['k_Kc']
            assert spectrum['mode'].item() == 'BSE'
            assert spectrum['spinors'].item() is False
            assert spectrum['use_tammdancoff'].item() is True
            assert A_TKvc.shape == (0, len(k_Kc), 3, 3)
            assert (lowest['A_TKvc'] == data['A_TKvc'][:N]).all()
            A_TS = data['A_TKvc'].reshape(nR, -1)
            omega_T = data['omega_T']
        assert not A_TS[:, exclude_S].any()
        A_TR = np.delete(A_TS, exclude_S, axis=1)
        H_RR = np.delete(np.delete(H_SS, exclude_S, 0), exclude_S, 1)
        # H is not exactly Hermitian; the diagonalization uses its lower part
        H_RR = np.tril(H_RR) + np.tril(H_RR, -1).conj().T
        assert np.allclose(A_TR.conj() @ A_TR.T, np.eye(nR))
        assert np.allclose(H_RR @ A_TR.T, A_TR.T * omega_T / Hartree)


@pytest.mark.response
def test_bse_write_excitons(in_tmp_dir, gpw_files, scalapack, mpi):
    check_write_excitons(gpw_files['si_gw_a0_all'], mpi.comm)


@pytest.mark.serial
@pytest.mark.response
def test_bse_write_excitons_serial_comm(in_tmp_dir, gpw_files):
    with patch('gpaw.response.bse.BlacsGrid') as mock_blacs:
        check_write_excitons(gpw_files['si_gw_a0_all'], serial_comm)
    mock_blacs.assert_not_called()


@pytest.mark.response
def test_bse_write_excitons_non_tda(gpw_files):
    bse = create_bse(gpw_files['si_gw_a0_all'], serial_comm,
                     valence_bands=range(4), conduction_bands=range(3, 6))
    with pytest.raises(NotImplementedError):
        bse.write_excitons('excitons.npz', neigenvectors=1)

    # All eigenvectors can be written
    bse.write_excitons('excitons.npz', neigenvectors='all')
    w_T, v_ST, exclude_S = bse.eig_data
    nR = len(w_T)
    with np.load('excitons.npz') as spectrum:
        assert spectrum['use_tammdancoff'].item() is False
        assert np.allclose(spectrum['omega_T'], w_T * Hartree)
        A_TKvc = spectrum['A_TKvc']
    assert A_TKvc.shape == (nR, bse.nK, bse.nv, bse.nc)
    A_TS = A_TKvc.reshape(nR, -1)
    keep_S = np.delete(np.arange(bse.nS), exclude_S)
    assert np.allclose(A_TS[:, keep_S].T, v_ST)
    assert len(exclude_S) > 0
    assert np.all(A_TS[:, exclude_S] == 0)
