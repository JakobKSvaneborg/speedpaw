import numpy as np
import pytest
from gpaw.core.atom_arrays import AtomArraysLayout
from gpaw.mpi import world
from gpaw.new.brillouin import MonkhorstPackKPoints
from gpaw.new.symmetry import Symmetries
from gpaw.spinorbit import (basis_change, diagonalize, distribute_projections,
                            to_spinors)


def test_dist(capsys):
    """Unit-test SOC code.

    1 k-point, 2 atoms: diagonalize with and without Scalapack.
    """
    layout = AtomArraysLayout([5, 13], world)
    l_aj = [[0, 0, 1], [0, 0, 1, 1, 2]]
    P_ani = layout.zeros(3)
    if 1 in P_ani:
        P_ani[1][:, 0] = 1.0
    P_ksani = {(0, 0): P_ani}
    rank_ks = np.zeros((1, 1), int)
    sym = Symmetries(cell=np.eye(3), atommaps=np.arange(2).reshape((1, 2)))
    ibz = MonkhorstPackKPoints([1, 1, 1]).reduce(sym)
    P_Ksani, kpt_comm, atomdist = distribute_projections(
        P_ksani, l_aj, rank_ks, ibz, world, 1, 3, np.zeros((2, 3)))
    P_amsi, eig_m = to_spinors(P_Ksani[0], np.ones((1, 2)))
    C_ss, s_vss = basis_change(theta=0.0, phi=0.0)
    dVL_avii = {a: np.ones((3,) + shape)
                for a, shape in enumerate(layout.shape_a)}
    P1_amsi, eig1_m, v_mn, projection_mv = diagonalize(
        P_amsi, eig_m, dVL_avii, s_vss, C_ss, Mmin=3, log=print)
    P2_amsi, eig2_m, v_mn, projection_mv = diagonalize(
        P_amsi, eig_m, dVL_avii, s_vss, C_ss, Mmin=100)
    out = capsys.readouterr().out
    n = int(world.size > 1)
    assert out.count('Diagonalizing 4x4 matrix using Scalapack') == n
    eig0_m = [1 - 12**0.5, 1, 1, 1 + 12**0.5]  # don't ask me why!
    assert eig1_m == pytest.approx(eig0_m)
    assert eig2_m == pytest.approx(eig0_m)
