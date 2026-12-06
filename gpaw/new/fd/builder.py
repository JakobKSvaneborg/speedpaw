from __future__ import annotations

import numpy as np

from gpaw.core import UGArray, UGDesc
from gpaw.new.builder import calc_gpts
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.new.fd.pot_calc import FDPotentialCalculator
from gpaw.new.gpw import as_double_precision
from gpaw.new.pwfd.builder import PWFDDFTComponentsBuilder
from gpaw.transformers import RealSpaceGridTooSmallError


class FDDFTComponentsBuilder(PWFDDFTComponentsBuilder):
    use_zero_bc = True

    def __init__(self,
                 atoms,
                 params,
                 *,
                 comm,
                 log):
        self.interpolation_stencil_range = params.interpolation or 3
        super().__init__(atoms,
                         params,
                         comm=comm, log=log)
        assert not self.soc
        assert self.qspiral_v is None

        self._nct_aR = None
        self._tauct_aR = None

        self.electrostatic_potential_desc = self.fine_grid
        self.interpolation_desc = self.fine_grid

    def calculate_number_of_grid_points(self):
        return calc_gpts(
            self.mode,
            self.params.gpts,
            self.atoms.cell,
            self.atoms.pbc,
            self.ibz.symmetries,
            h=self.params.h,
            interpolation=self.interpolation_stencil_range)

    def create_wf_description(self) -> UGDesc:
        return self.wf_grid.new(dtype=self.dtype)

    def get_pseudo_core_densities(self):
        if self._nct_aR is None:
            self._nct_aR = self.setups.create_pseudo_core_densities(
                self.grid, self.relpos_ac, atomdist=self.atomdist, xp=self.xp)
        return self._nct_aR

    def get_pseudo_core_ked(self):
        if self._tauct_aR is None:
            self._tauct_aR = self.setups.create_pseudo_core_ked(
                self.grid, self.relpos_ac, atomdist=self.atomdist, xp=self.xp)
        return self._tauct_aR

    def create_poisson_solver(self, extensions):
        from gpaw.poisson import (
            BadAxesError, PoissonSolver as make_poisson_solver)
        solver = super().create_poisson_solver(extensions)
        if solver is None:
            ps = self.params.poissonsolver
            if hasattr(ps, 'params'):
                psparams = ps.params
                explicit = 'name' in psparams
            else:
                psparams = {'name': ps}
                explicit = True
            try:
                solver = make_poisson_solver(
                    **psparams,
                    xp=self.xp).build(self.fine_grid, self.xp)
            except BadAxesError:
                if explicit:
                    raise
                fallback_params = dict(psparams)
                fallback_params['name'] = 'fd'
                solver = make_poisson_solver(
                    **fallback_params,
                    xp=self.xp).build(self.fine_grid, self.xp)
        return solver

    def create_potential_calculator(self):
        extensions = self.get_extensions()
        poisson_solver = self.create_poisson_solver(extensions)
        try:
            pot_calc = FDPotentialCalculator(
                self.grid,
                self.fine_grid,
                self.setups,
                self.xc,
                poisson_solver,
                relpos_ac=self.relpos_ac,
                atomdist=self.atomdist,
                wf_grid=self.wf_grid,
                wf_atomdist=self.wf_atomdist,
                kpt_band_comm=self.communicators['D'],
                interpolation_stencil_range=self.interpolation_stencil_range,
                extensions=extensions,
                xp=self.xp)
        except RealSpaceGridTooSmallError as ex:
            raise ValueError(
                'Try disabling density-distribution: '
                'parallel=dict(distribute_density=False)') from ex
        return pot_calc

    def create_hamiltonian_operator(self):
        return FDHamiltonian(self.wf_desc,
                             kin_stencil=self.params.mode.nn,
                             xp=self.xp)

    def read_ibz_wave_functions(self, reader):
        ibzwfs = super().read_ibz_wave_functions(reader)

        if 'coefficients' in reader.wave_functions:
            name = 'coefficients'
        elif 'values' in reader.wave_functions:
            name = 'values'  # old name
        else:
            return ibzwfs

        c = reader.bohr**1.5
        if reader.version < 0:
            c = 1  # old gpw file
        singlep = reader.get('precision', 'double') == 'single'

        for wfs in ibzwfs:
            grid = self.wf_desc.new(kpt=wfs.kpt_c, dtype=self.dtype)
            index = (wfs.spin, wfs.k)
            data = reader.wave_functions.proxy(name, *index)
            data.scale = c
            if self.communicators['w'].size == 1 and not singlep:
                # Cast to the right dtype
                wfs.psit_nX = UGArray(grid, self.nbands,
                                      data=np.array(data, dtype=grid.dtype))
            else:
                band_comm = self.communicators['b']
                wfs.psit_nX = UGArray(
                    grid, self.nbands,
                    comm=band_comm)
                if grid.comm.rank == 0:
                    mynbands = (self.nbands +
                                band_comm.size - 1) // band_comm.size
                    n1 = min(band_comm.rank * mynbands, self.nbands)
                    n2 = min((band_comm.rank + 1) * mynbands, self.nbands)
                    assert wfs.psit_nX.mydims[0] == n2 - n1
                    data = data[n1:n2]  # read from file

                if singlep:
                    wfs.psit_nX.scatter_from(as_double_precision(data))
                else:
                    wfs.psit_nX.scatter_from(data)

        return ibzwfs
