from gpaw.dft import Eigensolver, LegacyGPAWError
from gpaw.new.pwfd.diropt import DirOptPWFD


class DirectOptimization(Eigensolver):
    name = 'etdm-fdpw'

    def __init__(self,
                 converge_unocc: bool = False,
                 excited_state: bool = False,
                 **kwargs):
        if kwargs:
            raise LegacyGPAWError
        self.converge_unocc = converge_unocc
        self.excited_state = excited_state

    def todict(self):
        return {'converge_unocc': self.converge_unocc,
                'excited_state': self.excited_state}

    def build(self,
              nbands,
              wf_desc,
              band_comm,
              domain_band_comm,
              scalapack_parameters,
              hamiltonian,
              convergence,
              setups,
              atoms):
        return DirOptPWFD(
            converge_unocc=self.converge_unocc,
            excited_state=self.excited_state,
            convergence=convergence,
            hamiltonian=hamiltonian,
            domain_band_comm=domain_band_comm,
            nbands=nbands,
            scalapack_params=scalapack_parameters)
