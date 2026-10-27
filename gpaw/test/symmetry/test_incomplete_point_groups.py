import pytest
from ase import Atoms

from gpaw.new.symmetry import (Symmetries, SymmetryAnalysisBug,
                               create_symmetries_object)


def test_incomplete_point_group1():

    cell_cv = [[3.0787358319029257, 0.0, 0.0],
               [-1.4504494987687535, 2.7156602464528716, 0.0],
               [-1.4504494987687535, -0.976306364588358, 2.534094800244998]]

    kwargs = {'cell': cell_cv,
              'pbc': (1, 1, 1),
              'tolerance': 1e-1,
              '_backwards_compatible': False}

    with pytest.raises(SymmetryAnalysisBug):
        Symmetries.from_cell(**kwargs, guarantee_group=False)
    sym = Symmetries.from_cell(**kwargs, guarantee_group=True)
    assert len(sym) == 16

    relative_positions = [[0.5, 0.75, 0.25],
                          [0.5, 0.25, 0.75],
                          [0., 0., 0.]]
    ids = [0, 0, 1]
    sym = sym.analyze_positions(relative_positions, ids, symmorphic=True)
    assert len(sym) == 16


def test_incomplete_point_group2():

    cell_cv = [[6.484107793708888, 0.021988810132164173, 0.033790665556415],
               [-2.725837683619327, 5.883358353028015, -0.03379073060296549],
               [-2.7258376201572068, -2.4138174313122733, 5.365494543828883]]
    position_av = [[-1.36291905, 0.86738539, 1.33292615],
                   [-4.08875625, 2.60215553, 3.99877766],
                   [-1.90903349, 0.04228007, 4.60240183],
                   [1.87913321, -0.023255, 1.93654713],
                   [-0.84670072, 3.51478474, 3.42894735],
                   [2.94146598, 3.44924966, 0.76309265]]

    atoms = Atoms('Sr2Te4', cell=cell_cv, positions=position_av, pbc=True)

    kwargs = {'tolerance': 10**(-5.45), 'symmorphic': True,
              '_backwards_compatible': False}

    with pytest.raises(SymmetryAnalysisBug):
        sym = create_symmetries_object(atoms, **kwargs, guarantee_group=False)
    sym = create_symmetries_object(atoms, **kwargs, guarantee_group=True)
    assert len(sym) == 2


def test_incomplete_point_group_after_analyze_positions():

    cell_cv = [[3.71699239, 0., 0.],
               [0., 3.71699239, 0.],
               [0., 0., 5.25820428]]
    relpos_ac = [[0.50000102, 0.50000102, 0.],
                 [0.50000102, 0., 0.74578203],
                 [0., 0.50000102, 0.74578203],
                 [0.50000102, 0., 0.25421797],
                 [0., 0.50000102, 0.25421797],
                 [0., 0., 0.5]]
    id_a = [0, 1, 1, 1, 1, 2]

    sym = Symmetries.from_cell(cell_cv,
                               pbc=(True, True, True),
                               tolerance=1e-5,
                               guarantee_group=True)
    assert len(sym) == 16

    kwargs = {'relative_positions': relpos_ac,
              'ids': id_a,
              'symmorphic': True}

    with pytest.raises(SymmetryAnalysisBug):
        sym.analyze_positions(**kwargs, guarantee_group=False)
    sym = sym.analyze_positions(**kwargs, guarantee_group=True)
    assert len(sym) == 4
