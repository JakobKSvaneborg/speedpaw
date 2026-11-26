from ase.io import read
from gpaw.elph import Supercell

atoms = read('MoS2_2H_relaxed_PBE.json')
sc = Supercell(atoms, supercell=(3, 3, 2))
calcdict = {'basis': 'dzp',
            'kpts': {'size': (2, 2, 2),
                     'gamma': True},
            'txt': 'supercell.txt'}
sc.calculate_supercell_matrix(calcdict, fd_name='elph')
