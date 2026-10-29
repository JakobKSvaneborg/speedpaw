from __future__ import annotations

import os
import warnings
from functools import cached_property

import numpy as np
from ase.units import Ha

from gpaw.core import PWDesc, UGDesc
from gpaw.core.domain import Domain
from gpaw.core.plane_waves import PWArray
from gpaw.gpu import as_xp
from gpaw.new import zips
from gpaw.new.builder import create_uniform_grid
from gpaw.new.pw.bloechl_poisson import BloechlPAWPoissonSolver
from gpaw.new.pw.hamiltonian import PWHamiltonian, SpinorPWHamiltonian
from gpaw.new.pw.hybrids import PWHybridHamiltonian
from gpaw.new.pw.paw_poisson import SlowPAWPoissonSolver
from gpaw.new.pw.poisson import make_poisson_solver
from gpaw.new.pw.pot_calc import PlaneWavePotentialCalculator
from gpaw.new.pwfd.builder import PWFDDFTComponentsBuilder
from gpaw.new.xc import create_functional
from gpaw.typing import Array1D


class PWDFTComponentsBuilder(PWFDDFTComponentsBuilder):
    def __init__(self,
                 atoms,
                 params,
                 *,
                 comm=None,
                 log=None):
        mode = params.mode
        self.ecut = mode.ecut / Ha
        # mode.dedecut ???
        super().__init__(atoms, params, comm=comm, log=log)

        self._nct_ag = None
        self._tauct_ag = None

        nthreads = int(os.environ.get('OMP_NUM_THREADS', '') or '1')
        if nthreads > 1:
            warnings.warn(
                'Using OMP_NUM_THREADS>1 in PW-mode is not useful!')
        # We should just distribute the atom evenly, but that is not compatible
        # with LCAO initialization!
        # return AtomDistribution.from_number_of_atoms(len(self.relpos_ac),
        #                                              self.communicators['d'])

    def create_uniform_grids(self):
        grid = create_uniform_grid(
            'pw',
            self.params.gpts,
            self.atoms.cell,
            self.atoms.pbc,
            self.ibz.symmetries,
            h=self.params.h,
            interpolation=self.params.interpolation or 'fft',
            ecut=self.ecut,
            comm=self.communicators['w' if self.distribute_density else 'd'])
        fine_grid = grid.new(size=grid.size_c * 2)
        # decomposition=[2 * d for d in grid.decomposition]

        return grid, fine_grid

    def create_wf_description(self) -> Domain:
        return PWDesc(ecut=self.ecut,
                      cell=self.grid.cell,
                      comm=self.communicators['d'],
                      dtype=self.dtype,
                      _lazy=True)

    def create_xc_functional(self):
        return create_functional(self._xc,
                                 self.fine_grid, self.xp)

    @cached_property
    def interpolation_desc(self):
        """Plane-wave set used for interpolating from corse to fine grid."""
        # By default, the size of the grid used for the FFT's (self.grid)
        # will acommodate G-vectors up to 2 * self.ecut, but the grid-size
        # could have been set using h=... or gpts=...
        ecut = min(2 * self.ecut, self.grid.ekin_max())
        return PWDesc(ecut=ecut,
                      cell=self.grid.cell,
                      comm=self.grid.comm)

    @cached_property
    def electrostatic_potential_desc(self):
        if self.fast_poisson_solver:
            return self.interpolation_desc
        return self.interpolation_desc.new(ecut=8 * self.ecut)

    @cached_property
    def fast_poisson_solver(self) -> bool:
        fast = self.params.poissonsolver.params.get('fast', False)
        if fast:
            # Only works for gaussian compensation charges at the moment:
            fast = False
            for s in self.setups:
                if not hasattr(s, 'data'):
                    break
                if s.data.shape_function['type'] != 'gauss':
                    break
            else:  # no break
                fast = True
        return fast

    def get_pseudo_core_densities(self):
        if self._nct_ag is None:
            self._nct_ag = self.setups.create_pseudo_core_densities(
                self.interpolation_desc, self.relpos_ac, self.atomdist,
                xp=self.xp)
        return self._nct_ag

    def get_pseudo_core_ked(self):
        if self._tauct_ag is None:
            self._tauct_ag = self.setups.create_pseudo_core_ked(
                self.interpolation_desc, self.relpos_ac, self.atomdist,
                xp=self.xp)
        return self._tauct_ag

    def create_poisson_solver(self, extensions):
        ps = super().create_poisson_solver(extensions)
        if ps is not None:
            return SlowPAWPoissonSolver(
                self.interpolation_desc,
                self.setups,
                ps, self.relpos_ac, self.atomdist, self.xp)

        psparams = (self.params.poissonsolver.params.copy() or
                    {'strength': 1.0})
        psparams.pop('fast', False)

        if self.fast_poisson_solver:
            grid = self.grid
        else:
            grid = self.fine_grid

        pw = self.electrostatic_potential_desc
        ps = make_poisson_solver(pw,
                                 grid,
                                 self.charge,
                                 **psparams)

        if self.fast_poisson_solver:
            cutoff_a = [s.data.shape_function['rc'] for s in self.setups]
            return BloechlPAWPoissonSolver(
                pw, cutoff_a, ps, self.relpos_ac, self.atomdist, self.xp)

        return SlowPAWPoissonSolver(
            self.interpolation_desc,
            self.setups,
            ps, self.relpos_ac, self.atomdist, self.xp)

    def create_potential_calculator(self):
        extensions = self.get_extensions()
        return PlaneWavePotentialCalculator(
            self.grid,
            self.fine_grid,
            self.interpolation_desc,
            self.setups,
            self.xc,
            self.create_poisson_solver(extensions),
            relpos_ac=self.relpos_ac,
            atomdist=self.atomdist,
            wf_grid=self.wf_grid,
            wf_atomdist=self.wf_atomdist,
            kpt_band_comm=self.communicators['D'],
            soc='none' if not self.soc else (
                'legacy' if self.params.mode._no_zora else 'zora'),
            xp=self.xp,
            extensions=extensions)

    def create_hamiltonian_operator(self, blocksize=10):
        if self.ncomponents < 4:
            if self.xc.exx_fraction == 0.0:
                return PWHamiltonian(self.wf_grid, self.dtype, self.xp)
            return PWHybridHamiltonian(
                self.grid, self.wf_desc, self.xc, self.setups,
                self.relpos_ac, self.atomdist, self.log,
                self.ibz.bz,
                self.communicators['k'],
                self.communicators['b'],
                self.communicators['w'])
        return SpinorPWHamiltonian(self.qspiral_v)

    def read_ibz_wave_functions(self, reader):
        from gpaw.utilities import as_dtype_precision, get_dtype_precision

        def convert_precision(array):
            """Convert array to match calculation precision."""
            target_precision = get_dtype_precision(self.dtype)
            if (target_precision == 'double' and
                    array.dtype in [np.complex64, np.float32]):
                target_dtype = as_dtype_precision(array.dtype, 'double')
                return np.array(array, dtype=target_dtype)
            elif (target_precision == 'single' and
                  array.dtype in [np.complex128, np.float64]):
                target_dtype = as_dtype_precision(array.dtype, 'single')
                return np.array(array, dtype=target_dtype)
            else:
                return array

        ibzwfs = super().read_ibz_wave_functions(reader)

        if 'coefficients' not in reader.wave_functions:
            return ibzwfs

        c = reader.bohr**1.5
        if reader.version < 0:
            c = 1  # very old gpw file
        elif reader.version < 4:
            c /= self.grid.size_c.prod()

        index_kG = reader.wave_functions.indices
        shape = (self.nbands, 2) if self.ncomponents == 4 else (self.nbands,)

        for wfs in ibzwfs:
            pw = self.wf_desc.new(kpt=wfs.kpt_c,
                                  dtype=self.dtype,
                                  _lazy=True)
            if wfs.spin == 0:
                check_g_vector_ordering(self.grid, pw, index_kG[wfs.k])
            index = (wfs.spin, wfs.k) if self.ncomponents != 4 else (wfs.k,)
            data = reader.wave_functions.proxy('coefficients', *index)
            data.scale = c
            data.length_of_last_dimension = pw.shape[-1]

            if self.communicators['w'].size == 1:
                orig_shape = data.shape
                data.shape = shape + pw.shape
                converted_data = convert_precision(data)

                wfs.psit_nX = pw.from_data(converted_data)
                data.shape = orig_shape
            else:
                band_comm = self.communicators['b']
                wfs.psit_nX = PWArray(pw, shape, comm=band_comm)
                mynbands = (self.nbands + band_comm.size - 1) // band_comm.size
                n1 = min(band_comm.rank * mynbands, self.nbands)
                n2 = min((band_comm.rank + 1) * mynbands, self.nbands)
                if pw.comm.rank == 0:
                    assert wfs.psit_nX.mydims[0] == n2 - n1
                    data = data[n1:n2]  # read from file
                else:
                    data = [None] * (n2 - n1)
                for psit_G, array in zips(wfs.psit_nX, data):
                    if array is not None:
                        array = convert_precision(array)
                        array = as_xp(array, psit_G.xp)
                    psit_G.scatter_from(array)

        return ibzwfs


def check_g_vector_ordering(grid: UGDesc,
                            pw: PWDesc,
                            index_G: Array1D) -> None:
    size = tuple(grid.size)
    if np.issubdtype(pw.dtype, np.floating):
        size = (size[0], size[1], size[2] // 2 + 1)
    index0_G = pw.indices(size)
    if pw._ekin_G is None:
        # Save some memory (pw is in _lazy=True mode):
        pw._indices_cache.clear()
    nG = len(index0_G)
    assert (index0_G == index_G[:nG]).all()
    assert (index_G[nG:] == -1).all()
