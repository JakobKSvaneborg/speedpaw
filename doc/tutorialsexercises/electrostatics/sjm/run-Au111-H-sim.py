from ase import Atom
import ase.io
from ase.units import Pascal, m
from ase.optimize import BFGS
from ase.constraints import FixAtoms

from gpaw import GPAW, PW
from gpaw.extensions import SJM
from gpaw.solvation.sjm import SJMPower12Potential
from gpaw.solvation import (
    EffectivePotentialCavity,
    LinearDielectric,
    GradientSurface,
    SurfaceInteraction)

# Add an H adsorbate.
atoms = ase.io.read('Au111.traj')
atoms.append(Atom('H', atoms[2].position + (0., 0., 1.5)))

# Fix some atoms.
atoms.set_constraint(FixAtoms(indices=[0, 1]))

# Implicit solvent parameters.
epsinf = 78.36  # dielectric constant of water at 298 K
gamma = 18.4 * 1e-3 * Pascal * m
cavity = EffectivePotentialCavity(
    effective_potential=SJMPower12Potential(
        H2O_layer={'style': 'ghost_atoms'}),
    temperature=298.15,  # K
    surface_calculator=GradientSurface())
dielectric = LinearDielectric(epsinf=epsinf)
interactions = [SurfaceInteraction(surface_tension=gamma)]
sjm = SJM(
    # Implicit solvent parameters.
    solvation=dict(cavity=cavity, dielectric=dielectric,
                   interactions=interactions),
    # Solvated jellium parameters.
    potentiostat=dict(
        target_potential=4.2,
        tol=0.2,
        always_adjust=True))

# The calculator
calc = GPAW(
    # General GPAW parameters.
    mode=PW(400.),
    txt='Au111-H-sim.txt',
    gpts=(16, 16, 120),
    kpts=(9, 9, 1),
    xc='PBE',
    maxiter=1000,
    extensions=[sjm])
atoms.calc = calc

# Run the calculation.
opt = BFGS(atoms, trajectory='qn-Au111-H-sim.traj',
           logfile='qn-Au111-H-sim.log')
opt.run()

# Tighten the tolerances again.  sjm.change() reaches the running
# calculation, and keeps the wave functions.
sjm.change(potentiostat={'tol': 0.005, 'always_adjust': False,
                         'slope': None})
opt = BFGS(atoms, trajectory='qn-Au111-H-sim-1.traj',
           logfile='qn-Au111-H-sim.log')
opt.run()
