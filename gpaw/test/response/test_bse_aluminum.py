import numpy as np
import pytest

from gpaw.response.bse import BSE, VChi, read_spectrum
from gpaw.response.df import DielectricFunction
from gpaw.test import findpeak


@pytest.mark.dielectricfunction
@pytest.mark.response
def test_response_bse_aluminum(in_tmp_dir, gpw_files, mpi):
    df = 1
    bse = 1
    check_spectrum = 1

    q_c = np.array([0.25, 0.0, 0.0])
    w_w = np.linspace(0, 24, 241)
    eta = 0.2
    ecut = 50
    if bse:
        bse = BSE(gpw_files['bse_al'],
                  valence_bands=range(4),
                  conduction_bands=range(4),
                  mode='RPA',
                  nbands=4,
                  q_c=q_c,
                  ecut=ecut,
                  comm=mpi.comm)
        bse.get_eels_spectrum(filename='bse_eels.csv',
                              w_w=w_w,
                              eta=eta)
        omega_w, bse_w = read_spectrum('bse_eels.csv')
        bse.write_excitons('bse_al.npz', optical=False)
        with np.load('bse_al.npz') as data:
            assert data['mode'].item() == 'RPA'
            assert data['use_tammdancoff'].item() is False
        vchi = VChi.from_excitons_file('bse_al.npz', w_w, eta, mpi.comm)
        assert vchi.eels_spectrum(filename=None)[1] == pytest.approx(
            bse_w, abs=1e-8)

    if df:
        df = DielectricFunction(calc=gpw_files['bse_al'],
                                frequencies=w_w,
                                eta=eta,
                                rate=0.1,
                                ecut=ecut,
                                hilbert=False,
                                world=mpi.comm)
        df_w = df.get_eels_spectrum(q_c=q_c, filename=None)[1]

    if check_spectrum:
        assert w_w == pytest.approx(omega_w)
        w_ = 15.1423
        I_ = 25.4359
        wbse, Ibse = findpeak(w_w, bse_w)
        wdf, Idf = findpeak(w_w, df_w)
        assert wbse == pytest.approx(w_, abs=0.01)
        assert wdf == pytest.approx(w_, abs=0.01)
        assert Ibse == pytest.approx(I_, abs=0.1)
        assert Idf == pytest.approx(I_, abs=0.1)
