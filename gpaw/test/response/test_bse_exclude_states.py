import pytest

from gpaw.response.bse import BSE
from gpaw.test.response.test_bse_write_excitons import check_write_excitons


@pytest.fixture(scope='module')
def si_bse(gpw_files, scalapack, _not_world):
    bse = BSE(gpw_files['si_gw_a0_all'],
              ecut=50.,
              valence_bands=range(1, 4),
              conduction_bands=range(4, 7),
              deps_max=6,
              eshift=0.8,
              nbands=8,
              comm=_not_world)
    bse_matrix = bse.get_bse_matrix()
    bse.eig_data = bse.diagonalize_bse_matrix(bse_matrix)
    bse.eig_data_irreducible = False
    bse.eig_data_optical = True
    return bse, bse_matrix


@pytest.mark.response
def test_bse_exclude_states(si_bse, gpw_files, mpi):
    bse, _ = si_bse
    w_T, v_Rt, exclude_S = bse.eig_data

    calc = mpi.GPAW(gpw_files['si_gw_a0_all'])
    nk = calc.wfs.kd.nbzkpts
    nval = 3
    ncond = 3
    n_pairs = nk * nval * ncond
    assert len(exclude_S) == 27
    assert len(w_T) == n_pairs - len(exclude_S)
    assert w_T[0] == pytest.approx(0.1008, abs=0.001)
    assert w_T[11] == pytest.approx(0.1262, abs=0.001)
    assert w_T[29] == pytest.approx(0.1888, abs=0.001)


@pytest.mark.response
def test_bse_write_excitons(in_tmp_dir, si_bse, mpi):
    bse, bse_matrix = si_bse
    check_write_excitons(bse, bse_matrix, mpi.comm)
