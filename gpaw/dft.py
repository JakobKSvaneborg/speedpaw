from __future__ import annotations

import importlib
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, Union

import numpy as np
from ase import Atoms
from ase.calculators.calculator import kpts2sizeandoffsets
from numpy.typing import DTypeLike

import gpaw
from gpaw.mixer.base import BaseMixer
from gpaw.mixer.metric import BaseMetric, FFTMetric
from gpaw.mixer.msr1 import MSR1Mixer
from gpaw.mixer.multi import MultiMixer as MltMixer
from gpaw.mixer.pulay import PulayMixer
from gpaw.mpi import MPIComm
from gpaw.new.calculation import DFT, write_atoms
from gpaw.new.logger import Logger
from gpaw.new.pwfd.davidson import Davidson as DavidsonEigensolver
from gpaw.new.pwfd.ppcg import PPCG as PPCGEigensolver
from gpaw.new.pwfd.rmmdiis import RMMDIIS as RMMDIISEigensolver
from gpaw.new.symmetry import Symmetries, create_symmetries_object
from gpaw.typing import ArrayND
from gpaw.utilities import (check_atoms_too_close,
                            check_atoms_too_close_to_boundary)
from gpaw.new.builder import DFTComponentsBuilder


if TYPE_CHECKING:
    from gpaw.new.ase_interface import ASECalculator

PARAMETER_NAMES = [
    'mode', 'basis', 'charge', 'convergence', 'eigensolver',
    'experimental', 'extensions', 'gpts', 'h', 'hund',
    'interpolation', 'kpts', 'magmoms', 'maxiter', 'mixer', 'nbands',
    'occupations', 'parallel', 'poissonsolver', 'random', 'setups', 'soc',
    'spinpol', 'symmetry', 'xc',
    # for old GPAW:
    'background_charge', 'external']


class DeprecatedParameterWarning(FutureWarning):
    """Warning class for when a parameter or its value is deprecated."""


class Parameter:
    def __repr__(self):
        args = ', '.join(f'{k}={v!r}' for k, v in self.todict().items())
        return f'{self.__class__.__name__}({args})'

    def _not_none(self, *keys: str) -> dict:
        dct = {}
        for key in keys:
            value = self.__dict__[key]
            if value is not None:
                dct[key] = value
        return dct


class ExtensionInput(Parameter):
    @classmethod
    def from_input(self, extension: ExtensionInput | dict):
        if isinstance(extension, dict):
            dct = extension.copy()
            name = dct.pop('name')
            if name == 'd3':
                from gpaw.extensions.d3 import D3
                return D3(**dct)
            if name == 'spin_direction_constraint':
                from gpaw.new.constraints import SpinDirectionConstraint
                return SpinDirectionConstraint(**dct)
            if name == 'sjm':
                from gpaw.extensions.electrochemistry import SJM
                return SJM(**dct)
            if name == 'solvation':
                from gpaw.solvation import Solvation
                return Solvation(**dct)
            raise ValueError(f'Unknown extension: {name}')
        return extension


class Mode(Parameter):
    qspiral = None
    soc = False
    _no_zora = False

    def __init__(self,
                 *,
                 dtype: DTypeLike = 'double',
                 force_complex_dtype: bool = False,
                 interpolation=117):
        # Translate legacy dtypes
        if dtype == 'float32' or dtype == np.float32:
            dtype = 'single'
            force_complex_dtype = False
        elif dtype == 'float64' or dtype == np.float64:
            dtype = 'double'
            force_complex_dtype = False
        elif dtype == 'complex64' or dtype == np.complex64:
            dtype = 'single'
            force_complex_dtype = True
        elif dtype == 'complex128' or dtype == np.complex128:
            dtype = 'double'
            force_complex_dtype = True

        self.dtype = dtype
        self.force_complex_dtype = force_complex_dtype
        self.name = self.__class__.__name__.lower()
        if interpolation != 117:
            raise LegacyGPAWError

    def todict(self) -> dict:
        dct: dict[str, Any] = {}
        if self.force_complex_dtype:
            dct['force_complex_dtype'] = True
        if self.dtype == 'single':
            dct['dtype'] = 'single'
        return dct

    @classmethod
    def from_param(cls, mode) -> Mode:
        if isinstance(mode, Mode):
            return mode
        if isinstance(mode, str):
            mode = {'name': mode}
        elif not isinstance(mode, dict):
            mode = mode.todict()
        mode = mode.copy()
        return {'pw': PW,
                'lcao': LCAO,
                'fd': FD}[mode.pop('name')](**mode)

    def dft_components_builder(self, atoms, params, *, log=None, comm=None):
        module = importlib.import_module(f'gpaw.new.{self.name}.builder')
        return getattr(module, f'{self.name.upper()}DFTComponentsBuilder')(
            atoms, params, log=log, comm=comm)


class PW(Mode):
    def __init__(self,
                 ecut: float = 340,
                 *,
                 qspiral=None,
                 dedecut=None,
                 dtype: DTypeLike = 'double',
                 force_complex_dtype: bool = False,
                 soc: bool = False,
                 _no_zora: bool = False,
                 **kwargs):
        """PW-mode.

        Parameters
        ==========
        ecut:
            Plane-wave cutoff energy in eV.
        """
        if 'interpolation' in kwargs:
            raise LegacyGPAWError

        self.ecut = ecut
        self.qspiral = qspiral
        self.dedecut = dedecut
        self.soc = bool(soc)
        self._no_zora = bool(_no_zora)
        super().__init__(dtype=dtype,
                         force_complex_dtype=force_complex_dtype,
                         **kwargs)

    def todict(self):
        dct = super().todict()
        dct |= self._not_none('ecut', 'qspiral', 'dedecut')
        if self.soc:
            dct['soc'] = True
        if self._no_zora:
            dct['_no_zora'] = True
        return dct


class LCAO(Mode):
    distribution = '?'


class FD(Mode):
    def __init__(self,
                 *,
                 nn=3,
                 dtype: str = 'double',
                 force_complex_dtype: bool = False):
        self.nn = nn
        super().__init__(dtype=dtype,
                         force_complex_dtype=force_complex_dtype)

    def todict(self):
        dct = super().todict()
        if self.nn != 3:
            dct['nn'] = self.nn
        return dct


class Eigensolver(Parameter):
    @classmethod
    def from_param(cls, eigensolver):
        from gpaw.new.do import DirectOptimization
        from gpaw.new.eigensolver import Eigensolver as NewEigensolver
        from gpaw.old.eigensolvers.eigensolver import Eigensolver as OES

        eigensolvers = {
            'davidson': Davidson,
            'rmm-diis': RMMDIIS,
            'etdm-fdpw': DirectOptimization,
            'ppcg': PPCG,
            'lcao': LCAOEigensolver,
            'hybrid-lcao': HybridLCAOEigensolver,
            'scissors': Scissors}

        match eigensolver:
            case str(name):
                return cls.from_param({'name': name})
            case {'name': name, **kwargs}:
                if name == 'dav':
                    warnings.warn('Please use "davidson" instead of "dav"')
                    return eigensolvers['davidson'](**kwargs)
                if name in eigensolvers:
                    return eigensolvers[name](**kwargs)
                raise LegacyGPAWError
                # raise ValueError(f'Unknown name of eigensolver: {name}')
            case {**kwargs}:
                return DefaultEigensolver(kwargs)
            case NewEigensolver():
                return eigensolver
            case OES():
                return cls.from_param(eigensolver.todict())
            case _:
                raise LegacyGPAWError
                # raise ValueError(f'Unknown eigensolver input: {eigensolver}')


class DefaultEigensolver(Eigensolver):
    def __init__(self, params: dict):
        self.params = params

    def todict(self):
        return self.params


class PWFDEigensolverParameter(Eigensolver):
    def __init__(self,
                 niter: int = 2,
                 max_buffer_mem: int = 200 * 1024**2):
        self.niter = niter
        self.max_buffer_mem = max_buffer_mem

    def todict(self):
        return {'niter': self.niter}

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
        return self.cls(
            nbands,
            wf_desc,
            band_comm,
            domain_band_comm,
            hamiltonian,
            convergence,
            niter=self.niter,
            scalapack_parameters=scalapack_parameters,
            max_buffer_mem=self.max_buffer_mem)


class Davidson(PWFDEigensolverParameter):
    name = 'davidson'
    cls = DavidsonEigensolver


class PPCG(PWFDEigensolverParameter):
    name = 'ppcg'
    cls = PPCGEigensolver

    def __init__(self,
                 niter: int = 2,
                 min_niter: int | None = 1,
                 max_buffer_mem: int = 200 * 1024**2,
                 blocksize=None,
                 rr_modulo=5,
                 include_cg=True,
                 promote_inner_dtype=False,
                 tolerances: tuple[float, float, float] | None = None):
        self.niter = niter
        self.min_niter = min_niter
        self.max_buffer_mem = max_buffer_mem
        self.blocksize = blocksize
        self.rr_modulo = rr_modulo
        self.include_cg = include_cg
        self.promote_inner_dtype = promote_inner_dtype
        self.tolerances = tolerances

    def todict(self):
        return {'niter': self.niter,
                'min_niter': self.min_niter,
                'max_buffer_mem': self.max_buffer_mem,
                'blocksize': self.blocksize,
                'rr_modulo': self.rr_modulo,
                'include_cg': self.include_cg,
                'promote_inner_dtype': self.promote_inner_dtype,
                'tolerances': self.tolerances}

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
        return self.cls(
            nbands,
            wf_desc,
            band_comm,
            hamiltonian,
            convergence,
            domain_band_comm=domain_band_comm,
            scalapack_parameters=scalapack_parameters,
            niter=self.niter,
            min_niter=self.min_niter,
            max_buffer_mem=self.max_buffer_mem,
            blocksize=self.blocksize,
            rr_modulo=self.rr_modulo,
            include_cg=self.include_cg,
            promote_inner_dtype=self.promote_inner_dtype,
            tolerances=self.tolerances)


class RMMDIIS(PWFDEigensolverParameter):
    name = 'rmm-diis'
    cls = RMMDIISEigensolver

    def __init__(self,
                 niter: int = 1,
                 diis_steps: int = 1,
                 max_buffer_mem: int = 200 * 1024**2,
                 trial_step: float | None = None):
        self.niter = niter
        self.diis_steps = diis_steps
        self.max_buffer_mem = max_buffer_mem
        self.trial_step = trial_step

    def todict(self):
        return {'niter': self.niter,
                'diis_steps': self.diis_steps,
                'max_buffer_mem': self.max_buffer_mem,
                'trial_step': self.trial_step}

    def build(self,
              nbands,
              wf_desc,
              band_comm,
              domain_band_comm,
              scalapack_parameters,
              create_preconditioner,
              convergence,
              setups,
              atoms):
        return self.cls(
            nbands,
            wf_desc,
            band_comm,
            create_preconditioner,
            convergence,
            domain_band_comm=domain_band_comm,
            scalapack_parameters=scalapack_parameters,
            niter=self.niter,
            diis_steps=self.diis_steps,
            max_buffer_mem=self.max_buffer_mem,
            trial_step=self.trial_step)


class LCAOEigensolver(Eigensolver):
    name = 'lcao'

    def build_lcao(self, basis, relpos_ac, cell_cv, symmetries):
        from gpaw.new.lcao.eigensolver import LCAOEigensolver as LCAOES
        return LCAOES(basis)

    def todict(self):
        return {}


class HybridLCAOEigensolver(LCAOEigensolver):
    def build_lcao(self, basis, relpos_ac, cell_cv, symmetries):
        from gpaw.new.lcao.hybrids import HybridLCAOEigensolver as HLCAOES
        return HLCAOES(basis, relpos_ac, cell_cv)


class Scissors(LCAOEigensolver):
    name = 'scissors'

    def __init__(self, shifts: list):
        self.shifts = shifts

    def todict(self):
        return {'shifts': self.shifts}

    def build_lcao(self, basis, relpos_ac, cell_cv, symmetries):
        from gpaw.lcao.scissors import ScissorsLCAOEigensolver
        return ScissorsLCAOEigensolver(basis,
                                       self.shifts,
                                       symmetries)


class Mixer(Parameter):
    def _build_metric(self, weight, sigma, g_ss, **kwargs):
        metric_kwargs = {'ncomponents': kwargs['ncomponents'],
                         'grid': kwargs['desc'],
                         'xp': kwargs['xp']}
        if weight == 1:
            return BaseMetric(g_ss=g_ss,
                              **metric_kwargs)
        else:
            return FFTMetric(g_ss=g_ss,
                             weight=weight,
                             sigma=sigma,
                             **metric_kwargs)

    @classmethod
    def from_param(cls, mixer):
        mixer_names = {
            'no-mixing': NoMixing,
            'pulay': Pulay,
            'msr1': MSR1,
            'multi': MultiMixer
        }

        # Clean for dict for backwards compatibility
        if isinstance(mixer, dict):
            mixer = mixer.copy()
            mixer.pop('method', None)
            backend = mixer.pop('backend', None)
            if 'name' not in mixer and backend is not None:
                mixer['name'] = backend

        match mixer:
            case str(name):
                return cls.from_param({'backend': name})
            case {'name': name, **kwargs}:
                if name in mixer_names:
                    return mixer_names[name](**kwargs)
                raise ValueError(f'Unknown mixer: {name}')
            case {**kwargs}:
                return MSR1(**kwargs)
            case cls():
                return mixer
            case _:
                raise ValueError(f'Unknown mixer: {mixer}')

    def build(self, **kwargs):
        raise NotImplementedError


class NoMixing(Mixer):
    name = 'no-mixing'
    cls = BaseMixer

    def __init__(self):
        self.weight = 1.0
        self.sigma = 1.0
        self.g_ss = None

    def todict(self):
        return {'name': self.name}

    def build(self, **kwargs):
        metric = self._build_metric(self.weight, self.sigma, self.g_ss,
                                    **kwargs)
        return self.cls(metric=metric, **kwargs)


class Pulay(Mixer):
    name = 'pulay'
    cls = PulayMixer

    def __init__(self,
                 nmaxold: int = 16,
                 beta: float = 0.08,
                 weight: float = 20.0,
                 sigma: float = 0.015,
                 g_ss: ArrayND | None = None):
        self.mixer_params = {'nmaxold': nmaxold,
                             'beta': beta}
        self.metric_params = {'weight': weight,
                              'sigma': sigma,
                              'g_ss': g_ss}

    def todict(self):
        return {'name': self.name,
                **self.mixer_params,
                **self.metric_params}

    def build(self, **kwargs):
        metric = self._build_metric(**self.metric_params, **kwargs)
        return self.cls(metric=metric, **self.mixer_params, **kwargs)


class MSR1(Mixer):
    name = 'msr1'
    cls = MSR1Mixer

    def __init__(self,
                 nmaxold: int = 10,
                 beta: float = 0.05,
                 reg: float = 5e-3,
                 gb_scale: float = 1.0,
                 max_A: float = 0.75,
                 trust_scale: float = 1.0,
                 soft_lim: float = 4.0,
                 hard_lim: float = 6.0,
                 weight: float = 20.0,
                 sigma: float = 0.015,
                 g_ss: ArrayND | None = None):
        self.mixer_params = {'nmaxold': nmaxold,
                             'beta': beta,
                             'reg': reg,
                             'gb_scale': gb_scale,
                             'max_A': max_A,
                             'trust_scale': trust_scale,
                             'soft_lim': soft_lim,
                             'hard_lim': hard_lim}
        self.metric_params = {'weight': weight,
                              'sigma': sigma,
                              'g_ss': g_ss}

    def todict(self):
        return {'name': self.name,
                **self.mixer_params,
                **self.metric_params}

    def build(self, **kwargs):
        metric = self._build_metric(**self.metric_params, **kwargs)
        return self.cls(metric=metric, **self.mixer_params, **kwargs)


class MultiMixer(Mixer):
    name = 'multi'
    cls = MltMixer

    def __init__(self,
                 method: str = 'mag-dens',
                 mixer_a: Mixer | dict | str = 'msr1',
                 mixer_b: Mixer | dict | str = {'name': 'msr1',
                                                'weight': 2,
                                                'nmaxold': 8,
                                                'beta': 0.5,
                                                'max_A': 1.0}):
        self.mixer_a = Mixer.from_param(mixer_a)
        self.mixer_b = Mixer.from_param(mixer_b)
        self.method = method

    def todict(self):
        return {'name': self.name,
                'method': self.method,
                'mixer_a': self.mixer_a.todict(),
                'mixer_b': self.mixer_b.todict()}

    def build(self, **kwargs):
        return self.cls(method=self.method,
                        mixer_a=self.mixer_a,
                        mixer_b=self.mixer_b,
                        **kwargs)


class Occupations(Parameter):
    def __init__(self, params: dict):
        self.params = params

    def todict(self):
        return self.params

    @classmethod
    def from_param(cls, occupations):
        if isinstance(occupations, dict):
            return Occupations(occupations)
        return occupations


class PoissonSolver(Parameter):
    def __init__(self, params: dict):
        self.params = params

    def todict(self):
        return self.params

    @classmethod
    def from_param(cls, ps):
        if isinstance(ps, dict):
            return PoissonSolver(ps)
        return ps


def array_or_none(a):
    if a is None:
        return None
    return np.array(a)


class Symmetry(Parameter):
    def __init__(self,
                 *,
                 rotations: np.ndarray | None = None,
                 translations: np.ndarray | None = None,
                 atommaps: np.ndarray | None = None,
                 extra_ids: Sequence[int] | None = None,
                 tolerance: float | None = None,  # Å
                 point_group: bool = True,
                 symmorphic: bool = True,
                 time_reversal: bool = True):
        self.rotations = array_or_none(rotations)
        self.translations = array_or_none(translations)
        self.atommaps = array_or_none(atommaps)
        self.extra_ids = array_or_none(extra_ids)
        self.tolerance = tolerance
        self.point_group = point_group
        self.symmorphic = symmorphic
        self.time_reversal = time_reversal

    @classmethod
    def from_param(cls, s):
        if isinstance(s, Symmetry):
            return s
        if isinstance(s, str):
            if s == 'off':
                return Symmetry(point_group=False, time_reversal=False)
            if s == 'on':
                return Symmetry()
            raise ValueError()
        if 'name' in s:
            s = s.copy()
            del s['name']
        return Symmetry(**(s or {}))

    def todict(self):
        dct = self._not_none('rotations', 'translations', 'atommaps',
                             'extra_ids', 'tolerance')
        for name in ['point_group', 'symmorphic', 'time_reversal']:
            if not getattr(self, name):
                dct[name] = False
        return dct

    def build(self,
              atoms: Atoms,
              *,
              setup_ids: Sequence | None = None,
              magmoms: np.ndarray | None = None,
              _backwards_compatible=False) -> Symmetries:
        return create_symmetries_object(
            atoms,
            setup_ids=setup_ids,
            magmoms=magmoms,
            rotation_scc=self.rotations,
            translation_sc=self.translations,
            atommap_sa=self.atommaps,
            extra_ids=self.extra_ids,
            tolerance=self.tolerance,
            point_group=self.point_group,
            symmorphic=self.symmorphic,
            _backwards_compatible=_backwards_compatible)


class BZSampling(Parameter):
    @classmethod
    def from_param(cls, kpts):
        if isinstance(kpts, BZSampling):
            return kpts
        if hasattr(kpts, 'kpts'):
            return KPoints(kpts.kpts)
        if isinstance(kpts, dict):
            if 'kpts' in kpts:
                return KPoints(kpts['kpts'])
            if 'path' in kpts:
                return BandPath(**kpts)
            kpts = kpts.copy()
            kpts.pop('name', '')
        else:
            kpts = np.array(kpts)
            if kpts.ndim == 1:
                kpts = {'size': kpts}
            else:
                return KPoints(kpts)
        return MonkhorstPack(**kpts)


class KPoints(BZSampling):
    def __init__(self,
                 kpts: Sequence[Sequence[float]]):
        self.kpts = kpts

    def todict(self):
        return {'kpts': self.kpts}

    def build(self, atoms):
        from gpaw.new.brillouin import BZPoints
        return BZPoints(self.kpts)


class MonkhorstPack(BZSampling):
    def __init__(self,
                 size: Sequence[int] | None = None,
                 density: float | None = None,
                 gamma: bool | None = None,
                 even: bool | None = None,
                 offset=None):
        self.size = size
        self.density = density
        self.gamma = gamma
        self.even = even
        self.offset = offset

    def todict(self):
        dct = {}
        if self.size is not None:
            dct['size'] = self.size
        if self.density is not None:
            dct['density'] = self.density
        if self.gamma is not None:
            dct['gamma'] = self.gamma
        if self.even is not None:
            dct['even'] = self.even
        if self.offset is not None:
            dct['offset'] = self.offset
        return dct

    def build(self, atoms):
        from gpaw.new.brillouin import MonkhorstPackKPoints
        if self.offset is not None:
            size = self.size
            offset = self.offset
        else:
            kwargs = self.todict()
            size, offset = kpts2sizeandoffsets(**kwargs, atoms=atoms)
        for n, periodic in zip(size, atoms.pbc):
            if not periodic and n != 1:
                raise ValueError('K-points can only be used with PBCs!')
        return MonkhorstPackKPoints(size, offset)


class BandPath(BZSampling):
    def __init__(self,
                 path: str,
                 npoints: int):
        self.path = path
        self.npoints = npoints

    def todict(self):
        return {'path': self.path, 'npoints': self.npoints}

    def build(self, atoms):
        from gpaw.new.brillouin import BZBandPath
        return BZBandPath(atoms.cell.bandpath(self.path,
                                              npoints=self.npoints,
                                              pbc=atoms.pbc))


class XC(Parameter):
    def __init__(self, name, **kwargs):
        self.name = name
        self.kwargs = kwargs

    def todict(self):
        return {'name': self.name, **self.kwargs}

    def functional(self, *, collinear: bool, atoms: Atoms | None = None):
        from gpaw.xc import XC as xc
        return xc({'name': self.name, **self.kwargs},
                  collinear=collinear, atoms=atoms, legacy_gpaw=False)

    @classmethod
    def from_param(cls, xc):
        if isinstance(xc, XC):
            return xc
        if isinstance(xc, str):
            xc = {'name': xc}
        if not isinstance(xc, dict):
            raise LegacyGPAWError
        return XC(**xc)


KptsType = Union[Sequence[int], dict, Sequence[Sequence[float]]]

PARALLEL_KEYS = {
    'kpt', 'domain', 'band',
    'distribute_density',
    'order', 'stridebands', 'augment_grids',
    'sl_auto', 'sl_default', 'sl_diagonalize', 'sl_inverse_cholesky',
    'sl_lcao', 'sl_lrtddft', 'use_elpa', 'elpasolver', 'buffer_size', 'gpu'}


class Parameters:
    def __init__(
        self,
        *,
        mode: str | dict | Mode,
        basis: str | dict[str | int | None, str] | None = None,
        charge: float | None = None,
        convergence: dict | None = None,
        eigensolver: str | dict | Eigensolver | None = None,
        experimental: dict | None = None,
        extensions: Sequence[ExtensionInput] | None = None,
        gpts: Sequence[int] | None = None,
        h: float | None = None,
        hund: bool | None = None,
        interpolation: int | Literal['fft'] | None = None,
        kpts: KptsType | MonkhorstPack | None = None,
        magmoms: Sequence[float] | Sequence[Sequence[float]] | None = None,
        maxiter: int | None = None,
        mixer: dict | Mixer | None = None,
        nbands: int | str | None = None,
        occupations: dict | Occupations | None = None,
        parallel: dict | None = None,
        poissonsolver: dict | PoissonSolver | None = None,
        random: bool | None = None,
        setups: str | dict | None = None,
        soc: bool | None = None,  # deprecated
        spinpol: bool | None = None,
        symmetry: str | dict | Symmetry | None = None,
        xc: str | dict | XC | None = None,
        external=None):
        r"""DFT-parameters object.

        >>> p = Parameters(mode=PW(400))
        >>> p
        mode=PW(ecut=400)
        >>> p.charge
        0.0
        >>> p.xc
        XC(name='LDA')
        >>> from ase.build import molecule
        >>> atoms = molecule('H2', vacuum=3.0)
        >>> dft = p.dft_calculation(atoms, txt=None)
        >>> atoms.calc = dft.ase_calculator()

        Parameters
        ==========
        mode:
            PW, LCAO or FD mode.
        basis:
            Basis-set.  Used for LCAO calculations and wave-function initial
            guess for PW and FD calculations.  Default is to use the PAW
            pseudo partial-waves.
        charge:
            Total charge of the system in units of `|e|`.
        convergence:
            SCF-convergence criteria.
        eigensolver:
            Eigensolver.  Default for PW and FD mode is ``'davidson'``.
        gpts:
            Number of real-space grid-points for wave-functions
            (three integers).
        h:
            Grid-spacing for wave-function grid (Å).  Default value is
            0.2 Å for LCAO and FD mode calculations.  For a PW-mode
            calculation, we use the formula `h=γh_0` with `γ \simeq 1.4` and:

            .. math::

               h_0 = \frac{\pi}{\sqrt{8E_c}}.

            Ideally, we would use `\gamma=1`, but in practice, 1.4 is
            a good compromise between accuracy and efficiency.
            In eV and Å units we have `h_0=3.07/\sqrt{E_c}`.
        hund:
            Use Hund's rule for initial magnetic moments.
        experimental:
            Experimental stuff.
        extensions:
            Extensions (D3, ...).
        interpolation:
            ...
        kpts:
            Brillouin-zone sampling.  Default is Γ-point only.
        magmoms:
            Initial magnetic moments for non-collinear calculations.
        maxiter:
            Maximum number of allowed SCF-iterations.  Default is 333.
        mixer:
            Density-mixing scheme.
        nbands:
            Number of bands.
        occupations:
            ...
        parallel:
            Parallelization strategy.  Example:  Force parallelization
            over ``'kpt`` with ``{'band': 1, 'domain': 1}``.
        poissonsolver:
            ...
        random:
            Use random numbers for initial wave functions.
        setups:
            ...
        soc:
            Enable spin-orbit coupling (deprecated).
        spinpol:
            Force spin-polarized calculation.
        symmetry:
            Use of symmetry.  Default is to use ...
        xc:
            XC-functional.  Default is PZ-LDA.
        """
        if external is not None:
            raise LegacyGPAWError
        soc, magmoms = _parse_experimental(experimental, soc, magmoms)
        self._non_defaults = [
            key for key, value in locals().items()
            if value is not None and key != 'self']

        if h is not None and gpts is not None:
            raise ValueError("""You can't use both "gpts" and "h"!""")

        self.mode = Mode.from_param(mode)
        basis = basis or {}
        self.basis = ({'default': basis} if not isinstance(basis, dict)
                      else basis)
        self.charge = charge or 0.0
        self.convergence = convergence or {}
        self.eigensolver = Eigensolver.from_param(eigensolver or {})
        self.experimental = experimental or {}
        self.extensions = [ExtensionInput.from_input(ext)
                           for ext in extensions or []]
        self.gpts = np.array(gpts) if gpts is not None else None
        self.h = h
        self.hund = hund or False
        self.interpolation = interpolation
        self.kpts = BZSampling.from_param((1, 1, 1) if kpts is None else kpts)
        self.magmoms = np.array(magmoms) if magmoms is not None else None
        self.maxiter = maxiter or 333
        self.mixer = Mixer.from_param(mixer or {})
        self.nbands = nbands
        self.occupations = Occupations.from_param(occupations or {})
        self.parallel = parallel or {}
        self.poissonsolver = PoissonSolver.from_param(poissonsolver or {})
        self.random = random or False
        setups = setups or 'paw'
        self.setups = ({'default': setups} if isinstance(setups, str)
                       else setups)
        if soc is not None:
            warnings.warn(
                'I will do a calculation equivalent to '
                f'mode=PW(..., soc={soc}, _no_zora=True).  Please use '
                'this new syntax in the future.  Most likely, you will '
                f'want to use mode=PW(..., soc={soc}) in order to include '
                'the zeroth-order regular approximation (ZORA) correction.',
                category=DeprecationWarning)
            assert not self.mode.soc
            self.mode.soc = soc
            self.mode._no_zora = True
            self._non_defaults.remove('soc')
        self.spinpol = spinpol or False
        self.symmetry = Symmetry.from_param(symmetry or 'on')
        self.xc = XC.from_param(xc or 'LDA')

        _fix_legacy_stuff(self)

        for key in self.parallel:
            if key not in PARALLEL_KEYS:
                raise ValueError(
                    f'Unknown key: {key!r}.  '
                    f'Must be one of {", ".join(PARALLEL_KEYS)}')

    def __repr__(self) -> str:
        lines = []
        for key in self._non_defaults:
            value = self._value(key)
            lines.append(f'{key}={value!r}')
        return ',\n'.join(lines)

    def todict(self) -> dict:
        dct = {}
        for key in self._non_defaults:
            value = self._value(key)
            if hasattr(value, 'todict'):
                name = getattr(value, 'name', None)
                value = value.todict()
                if name is not None:
                    value['name'] = name
            elif key == 'extensions':
                value = [{'name': x.name, **x.todict()}
                         for x in self.extensions]
            dct[key] = value
        return dct

    def _value(self, key: str) -> Any:
        value = self.__dict__[key]
        if key == 'basis':
            if list(value) == [None]:
                value = value[None]
        return value

    def dft_component_builder(self,
                              atoms,
                              *,
                              comm=None,
                              log=None) -> DFTComponentsBuilder:
        return self.mode.dft_components_builder(
            atoms, self, comm=comm, log=log)

    def create_dft_calculation_components(self,
                                          atoms: Atoms,
                                          comm: MPIComm | None = None,
                                          log=None) -> tuple:
        """Create DFT object from parameters and atoms."""
        check_atoms_too_close(atoms)
        check_atoms_too_close_to_boundary(atoms)

        if not isinstance(log, Logger):
            log = Logger(log, comm)

        builder = self.dft_component_builder(atoms, log=log, comm=log.comm)

        basis_set = builder.create_basis_set()

        # The SCF-loop has a Hamiltonian that has an fft-plan that is
        # cached for later use, so best to create the SCF-loop first
        # FIX this!
        scf_loop = builder.create_scf_loop()

        pot_calc = builder.create_potential_calculator()
        density = builder.density_from_superposition(basis_set)
        if len(atoms) == 0:
            density.nt_sR.data[:] = 1.0
        density.normalize(pot_calc.charge)

        potential, energies, _ = pot_calc.calculate_without_orbitals(
            density)
        ibzwfs = builder.create_ibz_wave_functions(
            basis_set, potential)

        if ibzwfs._wfs_u[0].has_eigs:
            nelectrons = density.nvalence - density.charge + pot_calc.charge
            ibzwfs.calculate_occs(scf_loop.occ_calc, nelectrons)

        write_atoms(atoms, builder.initial_magmom_av, builder.grid, log)
        ibzwfs.summary(log)
        log(density)
        log(potential)
        log(builder.setups)
        log(scf_loop)
        log(pot_calc)

        if gpaw.dry_run:
            raise SystemExit()

        return (ibzwfs, density, potential,
                builder.setups, scf_loop, pot_calc,
                log, self, energies)

    def dft_calculation(self,
                        atoms,
                        txt: str | Path | IO[str] | None = '-',
                        communicator: MPIComm | None = None
                        ) -> DFT:
        log = Logger(txt, communicator)
        return DFT.from_parameters(atoms, self, log.comm, log)

    def dft_info(self, atoms):
        ...


def _parse_experimental(experimental: dict | None,
                        soc: bool | None,
                        magmoms) -> tuple:
    if experimental is None:
        return soc, magmoms
    if experimental.pop('niter_fixdensity', None) is not None:
        warnings.warn('Ignoring "niter_fixdensity".')
    if 'reuse_wfs_method' in experimental:
        del experimental['reuse_wfs_method']
        warnings.warn('Ignoring "reuse_wfs_method".')
    if 'soc' in experimental:
        warnings.warn('Please use new "soc" parameter.',
                      DeprecatedParameterWarning)
        assert soc is None
        soc = experimental.pop('soc')
    if 'magmoms' in experimental:
        warnings.warn('Please use new "magmoms" parameter.',
                      DeprecatedParameterWarning)
        assert magmoms is None
        magmoms = experimental.pop('magmoms')
    unknown = experimental.keys() - {'backwards_compatible',
                                     'ccirs',
                                     'pw_pot_calc',
                                     'paw_corr_mixer',
                                     'new_basis'}
    if unknown:
        warnings.warn(f'Unknown experimental keyword(s): {unknown}',
                      stacklevel=3)
    return soc, magmoms


def _fix_legacy_stuff(params: Parameters) -> None:
    if not isinstance(params.mode, Mode):
        dct = params.mode.todict()
        if 'interpolation' in dct:
            params.interpolation = dct.pop('interpolation')
        params.mode = Mode.from_param(dct)
    if not isinstance(params.eigensolver, Eigensolver):
        params.eigensolver = Eigensolver.from_param(
            params.eigensolver.todict())
    if not isinstance(params.mixer, Mixer):
        params.mixer = Mixer.from_param(params.mixer.todict())


class LegacyGPAWError(Exception):
    """Something not quite working with new GPAW - try old ..."""


def GPAW(
    filename: str | Path | IO[str] | None = None,
    *,
    basis: str | dict[str | int | None, str] | None = None,
    charge: float | None = None,
    convergence: dict | None = None,
    eigensolver: str | dict | Eigensolver | None = None,
    experimental: dict | None = None,
    extensions: Sequence[ExtensionInput] | None = None,
    gpts: Sequence[int] | None = None,
    h: float | None = None,
    hund: bool | None = None,
    interpolation: int | None = None,
    kpts: KptsType | MonkhorstPack | None = None,
    magmoms: Sequence[float] | Sequence[Sequence[float]] | None = None,
    maxiter: int | None = None,
    mixer: dict | Mixer | None = None,
    mode: str | dict | Mode | None = None,
    nbands: int | str | None = None,
    occupations: dict | Occupations | None = None,
    parallel: dict | None = None,
    poissonsolver: dict | PoissonSolver | None = None,
    random: bool | None = None,
    setups: str | dict | None = None,
    soc: bool | None = None,  # deprecated
    spinpol: bool | None = None,
    symmetry: str | dict | Symmetry | None = None,
    xc: str | dict | XC | None = None,
    txt: str | Path | IO[str] | None = '?',
    communicator: MPIComm | None = None,
    object_hooks=None,
    legacy_gpaw: bool | None = None,
    external=None,
    background_charge=None) -> ASECalculator:
    """Create ASE-compatible GPAW calculator.

    See :class:`gpaw.dft.Parameters` for the complete list of parameters.

    Parameters
    ==========
    filename:
        Name of gpw-file to restart from.
    txt:
        Text log-file.  Use ``None`` for no logging and ``'-'``
        for using standard out.
    communicator:
        MPI-communicator.  Default is to use ``gpaw.mpi.world``.
    object_hooks:
        Dictionary of hook-functions to create custom parameter-objects.
    """
    from gpaw.new.ase_interface import ASECalculator
    from gpaw.new.gpw import read_gpw

    if mode is None:
        del mode

    kwargs = {key: value for key, value in locals().items()
              if key in PARAMETER_NAMES}
    for key in ['background_charge', 'external']:
        value = kwargs[key]
        if value is None:
            del kwargs[key]
        else:
            legacy_gpaw = True

    # Sorry about the following mess, but it will become a lot simpler
    # in the near future!
    params = None
    _use_old_if_reading_new_fails = False
    if legacy_gpaw is None:
        can, params = _can_use_new(filename, kwargs)
        legacy_gpaw = not can
        _use_old_if_reading_new_fails = True

    if legacy_gpaw:
        from gpaw.old.calculator import GPAW as OldGPAW
        kwargs = {key: value
                  for key, value in kwargs.items() if value is not None}
        return OldGPAW(filename,
                       txt=txt,
                       communicator=communicator,
                       **kwargs)

    if txt == '?':
        txt = '-' if filename is None else None

    log = Logger(txt, communicator)

    if filename is not None:
        args = Parameters(mode='pw', **kwargs)._non_defaults
        if set(args) > {'mode', 'parallel'}:
            raise ValueError(
                'Illegal argument(s) when reading from a file: '
                f'{", ".join(args)}')

        try:
            atoms, dft, _ = read_gpw(filename,
                                     log=log,
                                     parallel=parallel,
                                     object_hooks=object_hooks)
        except LegacyGPAWError:
            if not _use_old_if_reading_new_fails:
                raise
            return GPAW(filename,
                        legacy_gpaw=True,
                        txt=txt,
                        communicator=communicator)

        return ASECalculator(dft.params,
                             log=log, dft=dft, atoms=atoms)

    params = params or Parameters(**kwargs)
    return ASECalculator(params, log=log)


def _can_use_new(filename, kwargs) -> tuple[bool, Parameters | None]:
    """Decide if the parameters are compatible with new-GPAW."""
    if filename is not None:
        return True, None

    try:
        params = Parameters(**kwargs)
    except LegacyGPAWError:
        return False, None
    if params.mode.name == 'lcaooooooooooooo':
        return False, None
    xcname = params.xc.name
    if xcname.startswith(('GLLB', 'TB09', 'LCY', 'CAMY')):
        return False, None
    if params.mode.name == 'fd' and xcname in ['EXX', 'PBE0', 'B3LYP']:
        return False, None
    return True, params
