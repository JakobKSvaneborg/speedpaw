import ase.db
from ase.calculators.emt import EMT
from ase.optimize.test.test import (test_optimizer, all_optimizers,
                                    get_optimizer)
import warnings


db1 = ase.db.connect('systems.db')
db = ase.db.connect('results-emt.db', serial=True)

systems = [(row.name, row.toatoms())
           for row in db1.select() if row.formula != 'C5H12']

with warnings.catch_warnings(category=UserWarning):
    # PreconLBFGS has a number of warnings that we don't want to see:
    # "The system is likely too small to benefit from the standard
    # preconditioner, hence it is disabled. To re-enable preconditioning,
    # call `PreconLBFGS` by explicitly providing the kwarg `precon`",
    # "Passed direction which is not downhill. Aborting...: 2.450866e+00",
    # "Armijo linesearch failed, resetting Hessian and trying again".
    warnings.simplefilter('ignore')
    for opt in all_optimizers:
        if opt in {'Berny', 'CellAwareBFGS'}:
            continue
        print(opt)
        optimizer = get_optimizer(opt)
        test_optimizer(systems, optimizer, EMT, 'emt-', db)
