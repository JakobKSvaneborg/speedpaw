from __future__ import annotations

import os
import resource
import warnings
from collections.abc import Callable
from functools import cached_property
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import kpts2sizeandoffsets
from ase.geometry.cell import cell_to_cellpar
from ase.units import Bohr

from gpaw import GPAW_CPUPY, GPAW_USE_GPUS
from gpaw.core import UGDesc
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution)
from gpaw.core.domain import Domain
from gpaw.gpu import cpupy as fake_cupy
from gpaw.gpu.mpi import CuPyMPI
from gpaw.lfc import BasisFunctions
from gpaw.mpi import (MPIComm, Parallelization, broadcast,
                      normalize_communicator, serial_comm, synchronize_atoms)
from gpaw.new import prod
from gpaw.new.basis import create_basis
from gpaw.new.brillouin import BZPoints, MonkhorstPackKPoints
from gpaw.new.c import GPU_AWARE_MPI
from gpaw.new.density import Density
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.logger import Logger
from gpaw.new.potential import Potential
from gpaw.new.scf import SCFLoop
from gpaw.new.smearing import OccupationNumberCalculator
from gpaw.new.xc import create_functional
from gpaw.setup import Setups
from gpaw.typing import Array1D, Array2D, ArrayLike1D, ArrayLike2D, DTypeLike
from gpaw.utilities.gpts import get_number_of_grid_points
from gpaw.utilities import compiled_with_sl

if TYPE_CHECKING:
    from gpaw.dft import Parameters


class DFTComponentsBuilder:
    use_zero_bc: bool  # enforce zeros at non-periodic boundaries

    def __init__(self,
                 atoms: Atoms,
                 params: Parameters,
                 *,
                 log=None,
                 comm=None,
                 world=None):
        from gpaw.gpu import set_device

        self.atoms = atoms.copy()
        self.mode = params.mode.name
        self.params = params
        if not isinstance(log, Logger):
            log = Logger(log, comm)

        self.log = log
        if comm is None:
            comm = log.comm
        else:
            assert comm.size == log.comm.size

        parallel = params.parallel
        if self.gpu:
            # XXX We should not be setting globals inside library code.
            # It should probably be set by main().
            world = normalize_communicator(world)
            set_device(log, world)

        synchronize_atoms(atoms, comm)
        self.check_cell(atoms.cell)

        self.initial_magmom_av, self.ncomponents = normalize_initial_magmoms(
            atoms, params.magmoms, params.spinpol or params.hund)

        self.soc = params.mode.soc
        self.nspins = self.ncomponents % 3
        self.spin_degeneracy = self.ncomponents % 2 + 1

        self.relpos_ac = self.atoms.get_scaled_positions()
        self.relpos_ac %= 1
        self.relpos_ac %= 1  # yes, we need to do this twice!

        xcfunc = params.xc.functional(collinear=(self.ncomponents < 4),
                                      atoms=self.atoms)

        if self.ncomponents == 4 and xcfunc.type != 'LDA':
            raise ValueError('Only LDA supported for '
                             'SC Non-collinear calculations')

        self._backwards_comatible = params.experimental.get(
            'backwards_compatible',
            all(getattr(ext, 'backwards_compatible', True)
                for ext in params.extensions))
        if not (self._backwards_comatible or
                'backwards_compatible' in params.experimental):
            self.log('Warning: Backwards compatibility was turned off by an '
                     'extension, making the resulting numbers numerically '
                     'different compared to previous GPAW versions. Note that '
                     'Solvation and SJM turn this off by default.\n')

        ffilter: Callable | None
        if self.mode != 'pw':
            # Runtime Fourier-filtering of potentials
            # (zero-potential and projectors).
            gamma = 1.6
            N_c = params.gpts
            if N_c is None:
                h = (params.h or 0.2) / Bohr
            else:
                icell_vc = np.linalg.inv(self.atoms.cell)
                h = ((icell_vc**2).sum(0)**-0.5 / N_c).max() / Bohr

            def ffilter(rgd, rcut, f_r, l=0):
                gcut = np.pi / h - 2 / rcut / gamma
                ftmp = rgd.filter(f_r, rcut * gamma, gcut, l)
                f_r[:] = ftmp[:len(f_r)]
        else:
            ffilter = None

        self.setups = Setups(
            atoms.numbers,
            params.setups,
            params.basis,
            xcfunc,
            world=comm,
            filter=ffilter,
            backwards_compatible=self._backwards_comatible)
        if params.hund:
            c = params.charge / len(atoms)
            for a, setup in enumerate(self.setups):
                self.initial_magmom_av[a, 2] = setup.get_hunds_rule_moment(c)

        symmetries = params.symmetry.build(
            atoms,
            setup_ids=self.setups.id_a,
            magmoms=self.initial_magmom_av,
            _backwards_compatible=self._backwards_comatible)

        use_time_reversal = params.symmetry.time_reversal

        symmetries._old_symmetry.time_reversal = use_time_reversal  # legacy
        self.setups.set_symmetry(symmetries._old_symmetry)  # legacy

        if self.ncomponents == 4:
            assert (len(symmetries) == 1 and not use_time_reversal)

        bz = params.kpts.build(atoms)
        self.ibz = bz.reduce(
            symmetries,
            strict=False,
            comm=comm,
            use_time_reversal=use_time_reversal)

        self.nbands = calculate_number_of_bands(params.nbands,
                                                self.setups,
                                                params.charge,
                                                self.initial_magmom_av,
                                                self.mode == 'lcao')
        if self.ncomponents == 4:
            self.nbands *= 2

        size_c = self.calculate_number_of_grid_points()

        d = parallel.get('domain', None)
        k = parallel.get('kpt', None)
        b = parallel.get('band', None)
        if hasattr(self, 'builder'):
            # Keep LCAODFTComponentsBuilder communicators identical to its
            # inner potential-calculator builder.
            self.communicators = self.builder.communicators
        else:
            es_name = getattr(params.eigensolver, 'name', None)
            is_lcao = (
                self.mode == 'lcao'
                or getattr(params.mode, '_from_lcao', False)
            )
            is_hybrid = (
                getattr(xcfunc, 'type', None) == 'HYB'
                or getattr(xcfunc, 'exx_fraction', 0.0) > 0.0
                or es_name in ('hybrid', 'hybrid-lcao')
            )
            nao = self.setups.nao
            allow_band = (
                es_name not in ('etdm-fdpw', 'hybrid-lcao', 'scissors')
                and (type(params.eigensolver).__name__
                     != 'HybridLCAOEigensolver')
                and self.ncomponents < 4
                and (
                    (not is_lcao and es_name != 'lcao')
                    or (is_lcao and not is_hybrid and nao >= 2000)
                )
            )
            self.communicators = create_communicators(
                comm, len(self.ibz) * self.nspins,
                d, k, b, self.xp,
                nbands=self.nbands,
                size_c=size_c,
                mode='lcao' if is_lcao else self.mode,
                allow_band_parallelization=allow_band,
                nao=nao)
        k = self.communicators['k'].size
        if len(self.ibz) * self.nspins < k:
            raise ValueError(
                f'Too few spins ({self.nspins}) '
                f'and IBZ k-points ({len(self.ibz)}) '
                f'for {k} ranks')

        if self.mode == 'fd':
            pass  # filter = create_fourier_filter(grid)
            # setups = setups.filter(filter)

        self.dtype: DTypeLike
        if params.mode.dtype == 'double':
            if self.params.mode.force_complex_dtype:
                self.dtype = complex
            else:
                if self.ibz.bz.gamma_only and self.ncomponents < 4:
                    self.dtype = float
                else:
                    self.dtype = complex
        elif params.mode.dtype == 'single':
            if self.params.mode.force_complex_dtype:
                self.dtype = np.complex64
            else:
                if self.ibz.bz.gamma_only and self.ncomponents < 4:
                    self.dtype = np.float32
                else:
                    self.dtype = np.complex64
        else:
            raise ValueError(f'Unknown dtype {params.mode.dtype}')

        # Figure out if we need to distribute the density
        # from the 'd' to the 'x' communicator:
        self.distribute_density = params.parallel.get('distribute_density',
                                                      '_MISSING')
        if self.distribute_density == '_MISSING':
            gpts_limit = 8**3 if self.xp is np else 16**3
            self.distribute_density = (
                xcfunc.name not in {'QNA', 'TB09'} and
                np.prod(size_c) / comm.size >= gpts_limit)
        if self.communicators['d'].size == comm.size:
            self.distribute_density = False  # already fully distributed

        if self.distribute_density:
            self.communicators['x'] = self.communicators['w']
            self.communicators['X'] = serial_comm
            log(f'Distributing density over all {comm.size} cores')
        else:
            self.communicators['x'] = self.communicators['d']
            self.communicators['X'] = self.communicators['D']

        if self.use_zero_bc:
            zerobc = ~atoms.pbc
        else:
            zerobc = [False, False, False]

        self.grid = UGDesc(
            cell=atoms.cell / Bohr,
            pbc=atoms.pbc,
            zerobc=zerobc,
            size=size_c,
            comm=self.communicators['x'])
        self.fine_grid = self.grid.new(size=size_c * 2)
        self.atomdist = AtomDistribution(
            self.grid.ranks_from_fractional_positions(self.relpos_ac),
            self.grid.comm)

        if self.distribute_density:
            self.wf_grid = self.grid.new(comm=self.communicators['d'])
            self.wf_atomdist = AtomDistribution(
                self.wf_grid.ranks_from_fractional_positions(self.relpos_ac),
                self.wf_grid.comm)
        else:
            self.wf_grid = self.grid
            self.wf_atomdist = self.atomdist

        self.xc = create_functional(xcfunc, self.fine_grid, self.xp)

        self.interpolation_desc: Domain
        self.electrostatic_potential_desc: Domain

    def __repr__(self):
        return f'{self.__class__.__name__}({self.atoms}, {self.params})'

    def get_extensions(self):
        extensions = []
        for ext in self.params.extensions:
            built = ext.build(self)  # one extension, or a list of them
            extensions += built if isinstance(built, list) else [built]
        return extensions

    @cached_property
    def charge(self) -> float:
        return self.setups.core_charge + self.params.charge

    @cached_property
    def nelectrons(self) -> float:
        return self.setups.nvalence - self.charge

    def calculate_number_of_grid_points(self) -> np.ndarray:
        raise NotImplementedError

    def check_cell(self, cell):
        number_of_lattice_vectors = cell.rank
        if number_of_lattice_vectors < 3:
            raise ValueError(
                'GPAW requires 3 lattice vectors.  '
                f'Your system has {number_of_lattice_vectors}.')
        angles = cell_to_cellpar(cell)[3:]
        if not all(40.0 < a < 140.0 for a in angles):
            a, b, c = angles
            warnings.warn(
                'The angles between your unit-cell vectors are '
                f'{a:.1f}, {b:.1f} and {c:.1f} degrees.  '
                'Results may be wrong!  '
                'Please Niggli-reduce your unit-cell so that the angles '
                'are closer to 90 degrees:\n\n'
                '  from ase.build import niggli_reduce\n'
                '  niggli_reduce(atoms)\n')

    @cached_property
    def wf_desc(self) -> Domain:
        return self.create_wf_description()

    @cached_property
    def gpu(self) -> bool:
        """Are we running on a GPU?

        If parallel dict does not specify 'gpu': True or False,
        GPAW_USE_GPUS environment variable will be used to
        determine whether we use GPUs or not.
        """
        if self.params.parallel.get('gpu', GPAW_USE_GPUS):
            from gpaw.gpu import cupy_is_fake
            if cupy_is_fake and not GPAW_CPUPY:
                parallel_source = ('the `parallel` parameter'
                                   if self.params.parallel.get('gpu') else
                                   'the environment variable `GPAW_USE_GPUS`')
                raise ValueError(
                    f'GPU calculation is requested via {parallel_source}, '
                    'but the requisite CuPy library is not found; '
                    'please set GPAW_CPUPY=1 if you really want to do "GPU" '
                    "calculations with GPAW's fake CuPy library "
                    '(gpaw.gpu.cpupy)')
            return True
        return False

    @cached_property
    def xp(self) -> ModuleType:
        """Array module: Numpy or Cupy."""
        if self.gpu:
            from gpaw.gpu import cupy
            if cupy is fake_cupy:
                self.log(fake_cupy.FAKE_CUPY_WARNING)
            return cupy
        return np

    def create_wf_description(self) -> Domain:
        raise NotImplementedError

    def get_pseudo_core_densities(self):
        raise NotImplementedError

    def get_pseudo_core_ked(self):
        raise NotImplementedError

    def create_basis_set(self):
        return create_basis(
            self.ibz,
            self.ncomponents % 3,
            self.atoms.pbc,
            self.wf_grid,
            self.setups,
            self.dtype,
            self.relpos_ac,
            self.communicators['w'],
            self.communicators['k'],
            self.communicators['b'],
            self.communicators['D'],
            self.xp,
            gpu_add_and_integrate=False,
            new_basis=self.params.experimental.get('new_basis', False))

    def density_from_superposition(self, basis_set):
        return Density.from_superposition(
            grid=self.grid,
            nct_aX=self.get_pseudo_core_densities(),
            tauct_aX=self.get_pseudo_core_ked(),
            atomdist=self.atomdist,
            setups=self.setups,
            basis_set=basis_set,
            magmom_av=self.initial_magmom_av,
            ncomponents=self.ncomponents,
            charge=self.charge,
            hund=self.params.hund,
            mgga=self.xc.type == 'MGGA')

    def create_occupation_number_calculator(self):
        return OccupationNumberCalculator(
            self.params.occupations.params,
            self.atoms.pbc,
            self.ibz,
            self.nbands,
            self.communicators,
            self.initial_magmom_av.sum(0),
            self.ncomponents,
            self.nelectrons,
            np.linalg.inv(self.atoms.cell.complete()).T,
            orbital_free=any(setup.orbital_free for setup in self.setups))

    def create_poisson_solver(self, extensions):
        """Poisson solver supplied by an extension, or None if no
        extension supplies one."""
        poisson_solvers = []
        for ext in extensions:
            ps = ext.create_poisson_solver(
                self.fine_grid,
                pw=self.electrostatic_potential_desc,
                charge=self.charge,
                xp=self.xp)
            if ps is not None:
                poisson_solvers.append((ext.name, ps))
        if not poisson_solvers:
            return None
        names = ', '.join(repr(name) for name, _ in poisson_solvers)
        if len(poisson_solvers) > 1:
            raise ValueError(
                f'Extensions {names} each supply a Poisson solver; '
                'only one can be used.')
        psparams = self.params.poissonsolver.params
        if psparams:
            raise ValueError(
                f'poissonsolver={psparams} cannot be used with the {names} '
                'extension, which supplies its own Poisson solver. Remove '
                'poissonsolver and set any electrostatics options (such as '
                'a dipole correction) on the extension instead.')
        return poisson_solvers[0][1]

    def create_mixer(self):
        return self.params.mixer.build(desc=self.grid,
                                       atomdist=self.atomdist,
                                       setups=self.setups,
                                       relpos_ac=self.relpos_ac,
                                       world=self.communicators['w'],
                                       ncomponents=self.ncomponents,
                                       xp=self.xp)

    def create_ibz_wave_functions(self,
                                  basis: BasisFunctions,
                                  potential: Potential) -> IBZWaveFunctions:
        raise NotImplementedError

    def create_hamiltonian_operator(self):
        raise NotImplementedError

    def create_eigensolver(self, hamiltonian):
        raise NotImplementedError

    def create_scf_loop(self):
        hamiltonian = self.create_hamiltonian_operator()
        occ_calc = self.create_occupation_number_calculator()
        mixer = self.create_mixer()
        eigensolver = self.create_eigensolver(hamiltonian)
        return SCFLoop(hamiltonian, occ_calc,
                       eigensolver, mixer, self.communicators['w'],
                       {key: value
                        for key, value in self.params.convergence.items()
                        if key != 'bands'},
                       self.params.maxiter)

    def read_ibz_wave_functions(self, reader):
        raise NotImplementedError

    def create_potential_calculator(self):
        raise NotImplementedError

    def read_wavefunction_values(self,
                                 reader,
                                 ibzwfs: IBZWaveFunctions) -> None:
        """Read eigenvalues, occuptions and projections and fermi levels.

        The values are read using reader and set as the appropriate properties
        of (the already instantiated) wavefunctions contained in ibzwfs
        """
        ha = reader.ha

        domain_comm = self.communicators['d']
        band_comm = self.communicators['b']

        for wfs in ibzwfs:
            index: tuple[int, ...]
            if self.ncomponents < 4:
                dims = [self.nbands]
                index = (wfs.spin, wfs.k)
            else:
                dims = [self.nbands, 2]
                index = (wfs.k,)

            wfs.eig_n = np.asarray(
                reader.wave_functions.proxy('eigenvalues', *index)[:]) / ha
            wfs._occ_n = np.asarray(
                reader.wave_functions.proxy('occupations', *index)[:])
            layout = AtomArraysLayout([(setup.ni,) for setup in self.setups],
                                      atomdist=self.wf_atomdist,
                                      dtype=self.dtype)
            P_ani = AtomArrays(layout, dims=dims, comm=band_comm)

            if domain_comm.rank == 0:
                try:
                    P_nI = reader.wave_functions.proxy('projections', *index)
                except KeyError:
                    data = None
                else:
                    b1, b2 = P_ani.my_slice()  # my bands
                    data = P_nI[b1:b2].astype(ibzwfs.dtype)  # read from file
            else:
                data = None

            have_projections = broadcast(
                data is not None if domain_comm.rank == 0 else None,
                comm=domain_comm)

            if have_projections:
                P_ani.scatter_from(data)  # distribute over atoms
                wfs._P_ani = (
                    P_ani.to_xp(self.xp) if self.xp is not np else P_ani)
            else:
                wfs._P_ani = None

        try:
            ibzwfs.fermi_levels = reader.wave_functions.fermi_levels / ha
        except AttributeError:
            # old gpw-file
            ibzwfs.fermi_levels = np.array(
                [reader.occupations.fermilevel / ha])


def _valid_domain_for_size(size_c, domain: int, mode: str) -> bool:
    if domain <= 1 or size_c is None:
        return True
    if mode not in ('fd', 'lcao', 'pw'):
        return True
    from gpaw.old.domain import decompose_domain
    try:
        parsize_c = decompose_domain(size_c, domain)
    except RuntimeError:
        return False
    sub_c = np.asarray(size_c) // np.asarray(parsize_c)
    min_req = 1 if mode == 'pw' else 2
    return int(sub_c.min()) >= min_req


def _available_rank_memory_bytes(xp: ModuleType, comm: MPIComm) -> int | None:
    """Return conservative available memory per rank in bytes, or None."""
    avail: float = -1.0
    if xp is not np:
        try:
            free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
            avail = float(free_bytes)
        except Exception:
            avail = -1.0
    else:
        mem_avail_bytes: int | None = None
        try:
            with open('/proc/meminfo', 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        mem_avail_bytes = int(line.split()[1]) * 1024
                        break
        except OSError:
            mem_avail_bytes = None
        if mem_avail_bytes is None:
            try:
                pages = os.sysconf('SC_AVPHYS_PAGES')
                psize = os.sysconf('SC_PAGE_SIZE')
                if pages > 0 and psize > 0:
                    mem_avail_bytes = int(pages) * int(psize)
            except (AttributeError, ValueError, OSError):
                mem_avail_bytes = None
        if mem_avail_bytes is not None:
            local_ranks = max(1, min(comm.size, os.cpu_count() or comm.size))
            per_rank = mem_avail_bytes // local_ranks
            try:
                soft, _ = resource.getrlimit(resource.RLIMIT_AS)
                if soft > 0 and soft != resource.RLIM_INFINITY:
                    per_rank = min(per_rank, int(soft))
            except (ValueError, OSError):
                pass
            avail = float(per_rank)

    min_avail = comm.min_scalar(avail)
    return int(min_avail) if min_avail >= 0.0 else None


def _estimate_rank_memory_bytes(nibzkpts: int,
                                kpt_size: int,
                                domain_band: int,
                                nbands: int,
                                size_c,
                                mode: str,
                                nao: int | None = None) -> int:
    n_gpts = int(np.prod(size_c))
    nk_local = (max(1, nibzkpts) + max(1, kpt_size) - 1) // max(1, kpt_size)
    db = max(1, domain_band)
    if mode == 'lcao':
        n_basis = max(1, nao or 1)
        wf_elems = n_basis
        wf_band_bytes = wf_elems * 16
        wfs_mem = nk_local * nbands * wf_band_bytes
        work_mem = 4 * nbands * wf_band_bytes
        subspace_mem = 128 * nbands * nbands
        grid_mem = (12 * n_gpts * 8) // db
        lcao_mem = (nk_local * 32 + 64) * n_basis * n_basis
        return int(wfs_mem + work_mem + subspace_mem + grid_mem + lcao_mem)
    wf_elems = max(1, n_gpts // 4 if mode == 'pw' else n_gpts)
    wf_band_bytes = wf_elems * 16
    wfs_mem = (nk_local * nbands * wf_band_bytes) // db
    work_mem = (4 * nbands * wf_band_bytes) // db
    subspace_mem = (128 * nbands * nbands) // db
    grid_mem = (128 * n_gpts) // db
    return int(wfs_mem + work_mem + subspace_mem + grid_mem)


def _choose_band_parallelization(navail: int,
                                 nbands: int | None,
                                 size_c,
                                 mode: str,
                                 *,
                                 nao: int | None = None) -> int:
    """Split remaining cores between domain and band when beneficial."""
    if navail <= 1 or nbands is None:
        return 1

    too_small_for_domain = False
    n_gpts = int(np.prod(size_c)) if size_c is not None else 0
    if mode in ('fd', 'lcao', 'pw') and size_c is not None:
        from gpaw.old.domain import decompose_domain
        try:
            parsize_c = decompose_domain(size_c, navail)
        except RuntimeError:
            too_small_for_domain = True
        else:
            sub_c = np.asarray(size_c) // np.asarray(parsize_c)
            min_sub = 4 if mode == 'pw' else (5 if mode == 'lcao' else 6)
            too_small_for_domain = (
                int(sub_c.min()) < min_sub or
                (mode == 'fd' and n_gpts // navail < 8**3))

    if too_small_for_domain:
        max_band = min(max(8, navail // 4), max(1, nbands // 4))
    elif mode == 'pw':
        gpts_per_rank = (n_gpts / navail) if n_gpts > 0 else np.inf
        max_band = 1
        if nbands >= 400 and navail >= 32:
            max_band = max(max_band, min(nbands // 16,
                                         max(8, nbands // 64),
                                         max(8, navail // 4)))
        if (n_gpts > 0 and gpts_per_rank < 2500 and
                nbands >= 64 and navail >= 32):
            needed_domain = max(1, n_gpts // 2500)
            target_b = max(2, (navail + needed_domain - 1) // needed_domain)
            max_band = max(max_band, min(nbands // 16, max(2, target_b),
                                         max(2, navail // 4)))
        if max_band <= 1:
            return 1
    elif mode == 'lcao':
        if nao is not None and nao >= 2000 and navail >= 4 and nbands >= 64:
            max_band = min(max(2, navail // 2),
                           max(2, nbands // 16),
                           max(2, nao // 500))
        else:
            return 1
    elif navail > 16 and nbands >= 64:
        max_band = min(8, nbands // 16)
    else:
        return 1

    for b in range(max_band, 1, -1):
        if navail % b == 0 and _valid_domain_for_size(
                size_c, navail // b, mode):
            return b
    return 1


def create_communicators(comm: MPIComm,
                         nibzkpts: int = 1,
                         domain: int | tuple[int, int, int] | None = None,
                         kpt: int | None = None,
                         band: int | None = None,
                         xp: ModuleType = np,
                         *,
                         nbands: int | None = None,
                         size_c: Array1D | tuple[int, int, int] | None = None,
                         mode: str = '',
                         allow_band_parallelization: bool = True,
                         nao: int | None = None
                         ) -> dict[str, MPIComm]:
    parallelization = Parallelization(comm, nibzkpts)
    if domain is not None and not isinstance(domain, int):
        domain = prod(domain)
    parallelization.set(kpt=kpt,
                        domain=domain,
                        band=band)
    if parallelization.kpt is None:
        k_opt = parallelization.get_optimal_kpt_parallelization()
        if (domain is None and band is None and k_opt > 1 and
                nbands is not None and size_c is not None):
            avail_bytes = _available_rank_memory_bytes(xp, comm)
            if avail_bytes is not None and avail_bytes > 0:
                headroom = int(0.70 * avail_bytes)
                est_opt = _estimate_rank_memory_bytes(
                    nibzkpts, k_opt, parallelization.navail // k_opt,
                    nbands, size_c, mode, nao=nao)
                if est_opt > headroom:
                    def _can_split_db(db_size: int) -> bool:
                        if _valid_domain_for_size(size_c, db_size, mode):
                            return True
                        return bool(
                            allow_band_parallelization
                            and compiled_with_sl()
                            and xp is np
                            and _choose_band_parallelization(
                                db_size, nbands, size_c, mode, nao=nao) > 1)

                    k_candidates, _ = (
                        parallelization.find_kpt_parallelizations())
                    smaller = sorted(
                        (int(x) for x in k_candidates if int(x) < k_opt),
                        reverse=True)
                    valid_smaller = [
                        k_c for k_c in smaller
                        if (parallelization.navail // k_c) > 1
                        and _can_split_db(parallelization.navail // k_c)
                    ]
                    chosen = None
                    for k_cand in valid_smaller:
                        db = parallelization.navail // k_cand
                        est_cand = _estimate_rank_memory_bytes(
                            nibzkpts, k_cand, db, nbands, size_c, mode,
                            nao=nao)
                        if est_cand <= headroom:
                            chosen = k_cand
                            break
                    if chosen is None and valid_smaller:
                        chosen = valid_smaller[-1]
                    if chosen is not None:
                        k_opt = chosen
        parallelization.set(kpt=k_opt)
    if (band is None and domain is None and
            parallelization.navail > 1 and
            allow_band_parallelization and
            compiled_with_sl() and
            xp is np):
        b = _choose_band_parallelization(
            parallelization.navail, nbands, size_c, mode, nao=nao)
        if b > 1:
            parallelization.set(domain=parallelization.navail // b, band=b)
    comms = parallelization.build_communicators()
    if not compiled_with_sl() and comms['b'].size > 1:
        raise ValueError('Parallelization over bands not supported '
                         'without Scalapack!')

    comms['w'] = comm

    # We replace size=1 MPI communications with serial_comm so that
    # serial_comm.sum(<cupy-array>) works: XXX
    comms = {key: comm if comm.size > 1 else serial_comm
             for key, comm in comms.items()}

    if xp is not np and not GPU_AWARE_MPI:
        comms = {key: comm if isinstance(comm, CuPyMPI) else CuPyMPI(comm)
                 for key, comm in comms.items()}

    return comms


def create_fourier_filter(grid):
    gamma = 1.6

    h = ((grid.icell**2).sum(1)**-0.5 / grid.size).max()

    def filter(rgd, rcut, f_r, l=0):
        gcut = np.pi / h - 2 / rcut / gamma
        ftmp = rgd.filter(f_r, rcut * gamma, gcut, l)
        f_r[:] = ftmp[:len(f_r)]

    return filter


def normalize_initial_magmoms(
        atoms: Atoms,
        magmoms: ArrayLike2D | ArrayLike1D | float | None = None,
        force_spinpol_calculation: bool = False) -> tuple[Array2D, int]:
    """Convert magnetic moments to (natoms, 3)-shaped array.

    Also return number of wave function components (1, 2 or 4).

    >>> h = Atoms('H', magmoms=[1])
    >>> normalize_initial_magmoms(h)
    (array([[0., 0., 1.]]), 2)
    >>> normalize_initial_magmoms(h, [[1, 0, 0]])
    (array([[1., 0., 0.]]), 4)
    """
    magmom_av = np.zeros((len(atoms), 3))
    ncomponents = 2

    if magmoms is None:
        magmom_av[:, 2] = atoms.get_initial_magnetic_moments()
    elif isinstance(magmoms, float):
        magmom_av[:, 2] = magmoms
    else:
        magmoms_array = np.asarray(magmoms)
        if magmoms_array.ndim == 1:
            magmom_av[:, 2] = magmoms_array
        else:
            magmom_av[:] = magmoms_array
            ncomponents = 4

    if (ncomponents == 2 and
        not force_spinpol_calculation and
        not magmom_av[:, 2].any()):
        ncomponents = 1

    return magmom_av, ncomponents


def ____create_kpts(kpts: dict[str, Any], atoms: Atoms) -> BZPoints:
    if 'kpts' in kpts:
        bz = BZPoints(kpts['kpts'])
    elif 'path' in kpts:
        path = atoms.cell.bandpath(pbc=atoms.pbc, **kpts)
        bz = BZPoints(path.kpts)
    else:
        size, offset = kpts2sizeandoffsets(**kpts, atoms=atoms)
        bz = MonkhorstPackKPoints(size, offset)
    for c, periodic in enumerate(atoms.pbc):
        if not periodic and not np.allclose(bz.kpt_Kc[:, c], 0.0):
            raise ValueError('K-points can only be used with PBCs!')
    return bz


def calculate_number_of_bands(nbands: int | str | None,
                              setups: Setups,
                              charge: float,
                              initial_magmom_av: Array2D,
                              is_lcao: bool) -> int:
    nao = setups.nao
    nvalence = setups.nvalence - charge
    M = np.linalg.norm(initial_magmom_av.sum(0))

    orbital_free = any(setup.orbital_free for setup in setups)
    if orbital_free:
        return 1

    if nbands is None:
        # Number of bound partial waves:
        nbandsmax = sum(setup.get_default_nbands()
                        for setup in setups)
        N = int(np.ceil(1.2 * (nvalence + M) / 2)) + 4
        N = min(N, nbandsmax)
        if is_lcao and N > nao:
            N = nao
    elif isinstance(nbands, str):
        if nbands == 'nao':
            N = nao
        elif nbands[-1] == '%':
            cfgbands = (nvalence + M) / 2
            N = int(np.ceil(float(nbands[:-1]) / 100 * cfgbands))
        else:
            url = 'https://gpaw.readthedocs.io/documentation/basic.html'
            raise ValueError(
                f'Bad value for nbands: {nbands!r}.  '
                f'See {url}#manual-nbands for help')
    elif nbands <= 0:
        N = max(1, int(nvalence + M + 0.5) // 2 + (-nbands))
    else:
        N = nbands

    if N > nao and is_lcao:
        raise ValueError('Too many bands for LCAO calculation: '
                         f'{N} bands and only {nao} atomic orbitals!')

    if nvalence < 0:
        raise ValueError(
            f'Charge {charge} is not possible - not enough valence electrons')

    if nvalence > 2 * N:
        raise ValueError(
            f'Too few bands!  Electrons: {nvalence}, bands: {nbands}')

    return N


def calc_gpts(mode: str,
              gpts,
              cell,
              pbc,
              symmetries,
              h: float | None = None,
              interpolation: int | str | None = None,
              ecut: float = None) -> np.ndarray:
    """Create grid in a backwards compatible way."""
    cell = cell / Bohr
    if h is not None:
        h /= Bohr

    realspace = (mode != 'pw' and interpolation != 'fft')

    if gpts is not None:
        size = gpts
    else:
        modeobj = SimpleNamespace(name=mode, ecut=ecut)
        size = get_number_of_grid_points(cell, h, modeobj, realspace,
                                         symmetries)
    return size
