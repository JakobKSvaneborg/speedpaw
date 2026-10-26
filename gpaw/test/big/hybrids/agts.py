from myqueue.workflow import run


def workflow():
    run(script='kpts.py')
    run(script='AA_enthalpy.py', cores=24)
