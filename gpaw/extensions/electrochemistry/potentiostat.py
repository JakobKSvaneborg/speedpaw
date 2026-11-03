from __future__ import annotations

import enum
import inspect
import textwrap
import warnings
from collections import deque
from typing import Any

import numpy as np
from ase.units import Bohr, Ha, _e
from scipy.special import erf

from gpaw import ConvergenceError
from gpaw.core import PWArray, UGArray
from gpaw.mpi import broadcast_float
from gpaw.extensions import Extension
from gpaw.extensions.jellium import JelliumExtension


class Potentiostat(Extension):
    """Holds a target electrode potential by adjusting an excess charge.

    It is the GPAW extension of the potential control: it puts the charge
    into the density, moves it with the atoms and equilibrates after each
    SCF loop.

    Composes three pluggable parts:

    * ``charging``  -- a :class:`ChargingScheme`: how the excess charge is
      put into the cell (default: :class:`JelliumCharging`, a jellium slab).
    * ``optimizer`` -- a :class:`PotentialOptimizer`: the target potential
      and how the charge is stepped toward it (default:
      :class:`DirectOptimizer`).  ``target_potential=None`` gives constant
      charge; the optimizer is kept, so a mode switch keeps its settings
      and slope.
    * ``potentialprobe`` -- a :class:`PotentialProbe`: how the potential is
      read off the converged SCF state (default: :class:`WorkFunctionProbe`).

    The potentiostat runs the equilibration and holds its state; the
    optimizer holds the settings that steer and limit it.  :meth:`from_dict`
    builds one from the
    ``potentiostat`` dict of :class:`gpaw.extensions.electrochemistry.SJM`.

    Parameters
    ----------
    charging:
        The charging scheme.
    optimizer:
        The potential optimizer.
    potentialprobe:
        The potential probe.
    always_adjust:
        Once the potential is converged, stage one more step in the
        charge anyway, to be applied to the next geometry by
        :meth:`new_geometry` instead of being re-converged.  Default: False.
    grand_output:
        Report the grand-potential energy rather than the canonical energy
        in the results (see :meth:`write_results`).  Default: True.
    """

    name = 'potentiostat'

    def __init__(self,
                 *,
                 charging: ChargingScheme | None = None,
                 optimizer: PotentialOptimizer | None = None,
                 potentialprobe: PotentialProbe | None = None,
                 always_adjust: bool = False,
                 grand_output: bool = True):
        self.charging = charging or JelliumCharging()
        self.optimizer = optimizer or DirectOptimizer()
        self.potentialprobe = potentialprobe or WorkFunctionProbe()
        self.always_adjust = always_adjust
        self.grand_output = grand_output
        # Set by SJM.build():
        self.log: Any = lambda *args, **kwargs: None
        self.solvation: Any = None  # the built SolvationExtension
        self.dft = None  # the last converged calculation

        # Consecutive rejected (halved) steps since the last accepted one:
        self.reruns = 0
        # (Charge, potential in V) of every accepted attempt of the current
        # equilibration:
        self.attempts: list[tuple[float, float]] = []
        # Charge staged by always_adjust for the next geometry:
        self.pending_excess_electrons: float | None = None
        # Has the jellium been checked against the cavity (once a geometry)?
        self.region_checked = False
        # V, set by post_converged() with the energies of the calculation:
        self.electrode_potential = np.nan

    @classmethod
    def from_dict(cls, dct: dict | None) -> Potentiostat:
        """Build a potentiostat from SJM's ``potentiostat`` dict.

        Besides the settings, the dict takes the parts, as instances or as
        dicts written by :meth:`todict`, and the keywords of the default parts
        (see ``default_parts``).  Those keys configure the default class, so
        they cannot go together with an instance of a part.
        """
        dct = dict(dct or {})
        for key, default in default_parts.items():
            keys = inspect.signature(default).parameters
            given = {k: dct.pop(k) for k in keys if k in dct}
            part = dct.get(key) or {}
            if isinstance(part, dict):
                dct[key] = _from_dict({**part, **given}, default)
            elif given:
                raise ValueError(
                    f'{", ".join(given)} configure the default '
                    f'{default.__name__}; give them to '
                    f'{type(part).__name__} instead.')
        return _from_dict(dct, cls)

    def todict(self) -> dict:
        """The settings, and each part as ``{'name': class name, ...}``.

        The values are the live ones -- the equilibrated excess electrons
        and the learned slope -- so a restart picks up from them.
        """
        return {'always_adjust': self.always_adjust,
                'grand_output': self.grand_output,
                **{key: {'name': type(part).__name__, **part.todict()}
                   for key in default_parts
                   for part in [getattr(self, key)]}}

    @property
    def constant_potential(self) -> bool:
        """Is there a target potential to equilibrate to?"""
        return self.optimizer.target_potential is not None

    @property
    def excess_electrons(self) -> float:
        """Number of excess electrons."""
        return self.charging.excess_electrons

    @excess_electrons.setter
    def excess_electrons(self, q: float) -> None:
        self.charging.excess_electrons = q

    # The name GPAW sums the charge of the cell from:
    charge = excess_electrons

    @property
    def niters(self) -> int:
        """Number of attempts made in the current equilibration."""
        return len(self.attempts)

    def new_geometry(self) -> float | None:
        """Start equilibrating a new geometry.

        Applies excess electrons staged by ``always_adjust`` and returns
        them, or ``None`` if there were none.  The attempts are forgotten
        -- the optimizer's too, since a regression across the move would fit a
        line through two different systems -- but the slope estimate is
        carried over.
        """
        staged = self.pending_excess_electrons
        if staged is not None:
            self.excess_electrons = staged
        self.attempts, self.reruns, self.pending_excess_electrons = [], 0, None
        self.region_checked = False
        self.optimizer.forget_attempts()
        return staged

    def update1(self, nt_r) -> None:
        self.charging.add_charge(nt_r)

    def update1pw(self, nt_g) -> None:
        self.charging.add_charge_pw(nt_g)

    def move_atoms(self, relpos_ac) -> None:
        # A fresh budget of equilibration attempts for the new geometry,
        # starting from the value staged by always_adjust, if any:
        if self.new_geometry() is not None:
            self.log(f'Excess electrons adjusted to '
                     f'{self.excess_electrons:+.5f} for the new geometry '
                     '(always_adjust).')
        zs = self.charging.move(relpos_ac, self.charging.mask_r.desc)
        if zs is not None:
            self.log(f'Jellium region moved to {zs[0]:.3f} to '
                     f'{zs[1]:.3f} Å')

    def post_scf_convergence(self,
                             ibzwfs,
                             nelectrons: float,
                             occ_calc,
                             mixer,
                             energies,
                             log) -> bool:
        """Equilibrate once the SCF criteria have passed.

        Wraps :meth:`equilibrate` in the bookkeeping of a whole
        equilibration: accepted attempts count against ``max_iters`` and
        rejected steps in a row against ``max_reruns``, and a
        ``PotentialConvergenceError`` is raised when either runs out.
        Returns ``True`` once the potential is equilibrated (always, in
        constant-charge mode) and ``False`` when another SCF pass is needed.
        """
        # Once a geometry, warn if the jellium (scaled to a maximum of one)
        # exceeds the cavity function anywhere: charge outside the solvent.
        g_r = getattr(getattr(self.solvation, 'cavity', None), 'g_g', None)
        mask_r = getattr(self.charging, 'mask_r', None)
        if not self.region_checked and g_r is not None and mask_r is not None:
            self.region_checked = True
            comm = mask_r.desc.comm
            excess = comm.max_scalar(
                (mask_r.data / comm.max_scalar(mask_r.data.max()) - g_r).max())
            if excess > 0.01:
                msg = ('The jellium region exceeds the solvent cavity '
                       f'function by up to {excess:.2f}, so part of the '
                       'counter charge lies outside the solvent.  Lower the '
                       'top of the jellium region, or check the upper ramp '
                       'of the cavity (SJMPower12Potential(unsolv_backside='
                       '...)).')
                warnings.warn(msg)
                log(f'WARNING: {msg}')
        if not self.constant_potential:
            return True

        # Grab the values belonging to this attempt before the charge is
        # stepped on to the next one:
        excess_electrons = self.excess_electrons
        potential = self.potentialprobe.potential(
            ibzwfs, self.solvation.poisson_solver)
        omega = energies.total_extrapolated * Ha + excess_electrons * potential
        state = (f'excess_electrons = {excess_electrons:.5f}, potential = '
                 f'{potential:.5f} V, Grand potential energy: {omega:.5f} eV')

        result = self.equilibrate(ibzwfs, potential, nelectrons, occ_calc,
                                  mixer, log)
        opt = self.optimizer

        if result is EquilibrationResult.rejected:
            log(f'Rejected step: {state}; it moved the potential by more '
                f'than max_potential_stepsize ({opt.max_potential_stepsize} '
                'V) and away from the target, so the step in excess '
                f'electrons is halved to {self.excess_electrons:.5f}.')
            self.reruns += 1
            if self.reruns > opt.max_reruns:
                raise PotentialConvergenceError(
                    self._convergence_error_message(
                        log, reason=f'{opt.max_reruns:d} halvings of a step '
                        f'that kept overshooting max_potential_stepsize '
                        f'({opt.max_potential_stepsize} V)'))
            return False

        # A step was accepted (or we are already converged): the rerun
        # streak, if any, is over.
        self.reruns = 0
        self.attempts.append((excess_electrons, potential))
        log(f'Attempt {self.niters:d}/{opt.max_iters:d}: {state}')
        if opt.slope is not None:
            area = self.charging.region_area
            # Only a regressed slope is news as an apparent capacitance:
            c = f'({capacitance(opt.slope, area):.4f} muF/cm^2)'
            if opt.n_attempts > 1:
                log(f'Slope estimated from the last {opt.n_attempts:d} '
                    f'attempts is {opt.slope:.4f} V/electron {c}.')
            elif opt.slope == capacitance(10, area):
                log(f'Slope of {opt.slope:.4f} V/electron (10 muF/cm^2) '
                    'used.')
            elif opt.regressed:
                log(f'Slope of {opt.slope:.4f} V/electron {c} used, carried '
                    'over from the previous equilibration.')
            else:
                log(f'Slope of {opt.slope:.4f} V/electron used, as given by '
                    'the slope keyword.')

        if result is EquilibrationResult.converged:
            if self.always_adjust:  # stage a step for the next geometry
                self.pending_excess_electrons = opt.next_excess_electrons(
                    excess_electrons, potential,
                    area=self.charging.region_area)
            return True

        if self.niters >= opt.max_iters:
            raise PotentialConvergenceError(
                self._convergence_error_message(log))
        log('Guess of excess_electrons for the next attempt: '
            f'{self.excess_electrons:.5f}', flush=True)
        return False

    def post_converged(self, dft) -> None:
        """Finish a converged calculation.

        Reads the electrode potential and the Fermi level off the converged
        state, reports the equilibration, Legendre-transforms the energies
        to the grand potential and writes the results (see
        :meth:`write_results`).  The next calculation -- the next step of a
        relaxation, say -- then gets a fresh equilibration budget and a
        fresh record to report.
        """
        self.dft = dft
        log = dft.log
        (fermi_level,) = dft.ibzwfs.fermi_levels
        self.fermi_level = broadcast_float(float(fermi_level), dft.comm)
        self.electrode_potential = broadcast_float(
            self.potentialprobe.potential(dft.ibzwfs,
                                          self.solvation.poisson_solver),
            dft.comm)

        if self.constant_potential and self.attempts:
            log('Potential is within tolerance. Equilibrated.')
            if self.pending_excess_electrons is not None:
                log('always_adjust: the next geometry starts from '
                    f'{self.pending_excess_electrons:+.5f} excess electrons.')
            log(flush=True)

        # Legendre transform: Omega = E - N mu, with mu minus the electrode
        # potential (the Fermi level on the vacuum scale):
        N = self.converged_excess_electrons = self.excess_electrons
        self.canonical_free = broadcast_float(dft.energies.total_free,
                                              dft.comm)
        self.canonical_extrapolated = broadcast_float(
            dft.energies.total_extrapolated, dft.comm)
        mu = -self.electrode_potential / Ha
        mu_N = mu * N
        self.omega_free = self.canonical_free - mu_N
        self.omega_extrapolated = self.canonical_extrapolated - mu_N

        log('Legendre-transformed energies '
            '(grand potential, Omega = E - N mu):')
        log(f'  N (excess electrons): {N:+14.6f}')
        log(f'  mu (-potential):      {mu * Ha:+14.6f}  # eV')
        log(f'  (Grand) free energy:  {self.omega_free * Ha:+14.6f}')
        log(f'  (Grand) extrapolated: {self.omega_extrapolated * Ha:+14.6f}')
        log()

        self.write_results(dft.results, log)
        self.attempts = []  # a fresh record and budget for the next one

    def write_results(self, results: dict, log) -> None:
        """Write the last converged calculation into `results`.

        That is the excess electrons, the electrode potential and --
        depending on ``grand_output`` -- the grand-potential or the
        canonical energies.  It is cheap, so a change of ``grand_output``
        only needs to call this again.
        """
        # Unlike energy and forces, the first two are not in ASE's
        # all_properties, so an ASE trajectory silently drops them; they do
        # reach calc.results, a .gpw file and the text log.
        results['excess_electrons'] = self.converged_excess_electrons
        results['electrode_potential'] = self.electrode_potential / Ha
        if self.grand_output:
            results['free_energy'] = self.omega_free
            results['energy'] = self.omega_extrapolated
            log('Grand-potential energy was written into results.\n',
                flush=True)
        else:
            results['free_energy'] = self.canonical_free
            results['energy'] = self.canonical_extrapolated
            log('Canonical energy was written into results.\n', flush=True)

    def _convergence_error_message(self, log,
                                   reason: str | None = None) -> str:
        opt = self.optimizer
        reason = reason or f'{opt.max_iters:d} attempts'
        msg = (f'The electrode potential could not be equilibrated to '
               f'{opt.target_potential:.3f} +/- {opt.tol:.3f} V '
               f'in {reason}.  This may indicate that your '
               'work function is noisier than your potential tolerance; you '
               'may try tightening the SCF convergence criteria.  The excess '
               'electrons and the resulting potentials are listed below; '
               'plotting them could give you insight into the problem.')
        msg = textwrap.fill(msg) + '\n'
        for excess_electrons, potential in self.attempts:
            msg += f'{excess_electrons:+.6f} {potential:.6f}\n'
        log(msg, flush=True)
        return msg

    def equilibrate(self,
                    ibzwfs,
                    potential: float,  # V
                    nelectrons: float,
                    occ_calc,
                    mixer,
                    log) -> EquilibrationResult:
        """One equilibration attempt, after the SCF criteria have passed.

        ``potential`` is what the probe read off ``ibzwfs``.  Returns
        ``EquilibrationResult.converged`` when the potential is within
        tolerance (or there is no target), ``stepped`` after stepping the
        charge and re-running the occupations for another SCF pass, and
        ``rejected`` after halving a step that overshot
        ``max_potential_stepsize``.
        """
        if not self.constant_potential:
            return EquilibrationResult.converged
        optimizer = self.optimizer
        target = optimizer.target_potential
        assert target is not None

        previous = optimizer.last_attempt()
        stepsize = optimizer.max_potential_stepsize
        if stepsize is not None and previous is not None:
            prev_excess_electrons, prev_potential = previous
            moved = abs(potential - prev_potential)
            overshot = abs(prev_potential - target) < abs(potential - target)
            if moved > stepsize and overshot:
                halved = 0.5 * (prev_excess_electrons + self.excess_electrons)
                ibzwfs.calculate_occs(
                    occ_calc, nelectrons + (halved - self.excess_electrons))
                self.excess_electrons = halved
                mixer.reset()
                return EquilibrationResult.rejected

        area = self.charging.region_area
        optimizer.record_attempt(self.excess_electrons, potential, area=area)
        if optimizer.converged(potential):
            return EquilibrationResult.converged
        new_excess_electrons = optimizer.next_excess_electrons(
            self.excess_electrons, potential, area=area)
        ibzwfs.calculate_occs(
            occ_calc,
            nelectrons + (new_excess_electrons - self.excess_electrons))
        self.excess_electrons = new_excess_electrons
        mixer.reset()
        return EquilibrationResult.stepped


class EquilibrationResult(enum.Enum):
    """Outcome of one :meth:`Potentiostat.equilibrate` call."""

    # The potential is within tolerance -- the equilibration is done.
    converged = enum.auto()
    # The excess electrons were stepped; another SCF pass is needed.
    stepped = enum.auto()
    # The last step moved the potential by more than ``max_potential_stepsize``
    # and further from the target. It will be rerun with half the previous
    # step.  Does *not* count as an attempt.
    rejected = enum.auto()


class PotentialConvergenceError(ConvergenceError):
    """Raised if the electrode potential did not equilibrate."""


class ChargingScheme:
    """Puts an excess charge into the cell.

    It also reports the geometry of the electrode "plate" that the charge
    faces, which the potential optimizer needs for its first-guess slope.
    """

    # Excess electrons put into the cell; the counter charge is minus this.
    excess_electrons: float
    # Shape of the charged region.
    region: JelliumRegion
    # Its normalized mask on the fine grid, as stored by set_region().
    mask_r: UGArray

    def initialize(self, grid, pw, relpos_ac, *,
                   cavity) -> tuple[float, float]:
        """Set the charge up for a new calculation.

        ``grid`` is the fine grid, ``pw`` the descriptor of the interpolated
        density and ``cavity`` the solvation cavity.  Returns the lower and
        upper limit of the charged region in Å, for the log.
        """
        raise NotImplementedError

    def todict(self) -> dict:
        """The keyword arguments that build this scheme again."""
        return {}

    def add_charge(self, nt_r: UGArray) -> None:
        """Add the counter-charge to a real-space pseudo-density."""
        raise NotImplementedError

    def add_charge_pw(self, nt_g: PWArray | None) -> None:
        """Add the counter-charge to a plane-wave pseudo-density."""
        raise NotImplementedError

    def set_region(self, mask_r: UGArray) -> None:
        """Store (and normalize) the shape of the charged region."""
        raise NotImplementedError

    def move(self, relpos_ac, grid) -> tuple[float, float] | None:
        """Rebuild the region for a new geometry if it follows the atoms.

        Returns the new lower and upper limit in Å, or ``None`` if there
        was nothing to rebuild -- either the region does not move with the
        atoms at all, or this geometry leaves it exactly where it was.
        """
        return None

    @property
    def region_area(self) -> float:
        """Area of the electrode plate in the xy plane, in Å²."""
        raise NotImplementedError


class JelliumCharging(JelliumExtension, ChargingScheme):
    """A uniform jellium counter-charge filling a masked region.

    The excess electrons of the atomic system are balanced by a jellium of
    the opposite sign, uniform over the region: a ``SlabRegion`` by
    default, or any ``JelliumRegion``.  ``initialize()`` puts the
    region on the grid of a calculation.  The mask itself -- normalizing it
    and putting the charge into the density -- is handled by
    ``gpaw.extensions.jellium.JelliumExtension``.

    Parameters
    ----------
    excess_electrons:
        Number of excess electrons (the jellium holds minus this).
    jelliumregion:
        Shape of the region: a dict for ``build_jellium_region()`` or a
        ``JelliumRegion``.  Defaults to a ``SlabRegion``.
    """

    def __init__(self,
                 *,
                 excess_electrons: float = 0.0,
                 jelliumregion: dict | JelliumRegion | None = None):
        self.excess_electrons = excess_electrons
        self.region = build_jellium_region(jelliumregion)
        self._key: object | None = None

    def initialize(self, grid, pw, relpos_ac, *,
                   cavity) -> tuple[float, float]:
        if isinstance(self.region, CavityShapedRegion):
            self.region.cavity = cavity
        self.pw = pw
        mask_r, z1, z2 = self.region.mask(grid, relpos_ac)
        self.set_region(mask_r)
        return z1, z2

    def todict(self) -> dict:
        return {'excess_electrons': self.excess_electrons,
                'jelliumregion': self.region.todict()}

    @property
    def charge(self) -> float:
        """The same number under the name the jellium base class uses.

        ``gpaw.extensions.jellium.JelliumExtension`` stores and
        subtracts ``charge``, which puts minus the excess electrons into
        the density -- the counter charge.
        """
        return self.excess_electrons

    @charge.setter
    def charge(self, value: float) -> None:
        self.excess_electrons = value

    def set_region(self, mask_r: UGArray, key: object | None = None) -> None:
        """Normalize and store the shape of the jellium region.

        ``key`` is :meth:`JelliumRegion.key` for the geometry the mask was
        built from; :meth:`move` compares against it to spot a later
        geometry that needs no new mask.  Leaving it ``None`` just means
        the next :meth:`move` rebuilds unconditionally.
        """
        self.set_mask(mask_r)
        self._key = key

    add_charge = JelliumExtension.update1
    add_charge_pw = JelliumExtension.update1pw

    def move(self, relpos_ac, grid) -> tuple[float, float] | None:
        if not self.region.follows_atoms:
            return None
        key = self.region.key(grid, relpos_ac)
        if key is not None and key == self._key:
            # Same region as last time -- rebuilding the mask would cost a
            # grid pass, a norm and (in PW mode) a gather plus an FFT, and
            # hand back exactly the mask we already have.
            return None
        mask_r, z1, z2 = self.region.mask(grid, relpos_ac)
        self.set_region(mask_r, key)
        return z1, z2

    @property
    def region_area(self) -> float:
        cell_cv = self.mask_r.desc.cell_cv * Bohr
        return abs(np.linalg.det(cell_cv[:2, :2]))


def build_jellium_region(spec: dict | JelliumRegion | None,
                         *, cavity=None) -> JelliumRegion:
    """Map the user's ``jelliumregion`` input onto a region object.

    ``spec`` is the ``jelliumregion`` keyword: a dict of parameters, an
    already-built :class:`JelliumRegion`, or ``None`` for the default slab.
    A ``'shape'`` key in ``spec`` (``'slab'`` (default) or ``'cavity'``)
    selects the kind; the rest of the dict is passed to it.
    ``bottom='cavity_like'`` also selects ``'cavity'``, which is not
    implemented yet: its mask raises ``NotImplementedError``.
    """
    if isinstance(spec, JelliumRegion):
        return spec
    spec = dict(spec or {})
    kind = spec.pop('shape', 'slab')
    if spec.get('bottom') == 'cavity_like':  # legacy alias
        kind = 'cavity'
        del spec['bottom']
    if kind == 'slab':
        return SlabRegion(**spec)
    if kind == 'cavity':
        return CavityShapedRegion(**spec, cavity=cavity)
    raise ValueError(
        f'Unknown jellium region shape: {kind!r}.  '
        "Use 'slab' (the default) or 'cavity'.")


class JelliumRegion:
    """A region for the jellium counter-charge to fill.

    Turns the current geometry into a mask on the fine grid.  Subclass this
    to define the region a different way: :class:`SlabRegion` (a slab
    perpendicular to z) is the default; :class:`CavityShapedRegion`, where
    the counter-charge follows the implicit solvent, is not implemented
    yet.
    :func:`build_jellium_region` maps the user's ``jelliumregion`` input
    onto one of these.
    """

    @property
    def follows_atoms(self) -> bool:
        """Does :meth:`mask` have to be rebuilt when the atoms move?"""
        return False

    def mask(self, grid, relpos_ac) -> tuple[UGArray, float, float]:
        """Mask of the region on the fine grid, plus its z limits.

        Returns the un-normalized (0/1 or weighted) mask and the lower and
        upper boundary of the region in Å, the latter only for logging.
        """
        raise NotImplementedError

    def key(self, grid, relpos_ac) -> object | None:
        """Cheap value identifying the region for this geometry.

        :meth:`JelliumCharging.move` skips rebuilding the mask when the
        key has not changed since the last one, so an implementation must
        be much cheaper than :meth:`mask` and must change whenever the
        mask would.  ``None`` -- the default -- means "always rebuild".
        """
        return None

    def todict(self) -> dict:
        """The ``jelliumregion`` dict that builds this region again.

        A region of your own is written by its class name, which
        :func:`build_jellium_region` refuses when the file is read back.
        """
        return {'shape': type(self).__name__}

    def __repr__(self):
        args = ', '.join(f'{key}={value!r}' for key, value
                         in self.todict().items() if key != 'shape')
        return f'{type(self).__name__}({args})'


class SlabRegion(JelliumRegion):
    """A jellium region shaped as a slab perpendicular to z.

    It is specified by at most two of ``top``, ``bottom`` and
    ``thickness``.

    Parameters
    ----------
    top:
        Upper boundary of the region.  A positive value is the z coordinate
        in Å; a negative value is the distance below the upper cell
        boundary.  Default: -1 Å, unless ``thickness`` is given.
    bottom:
        Lower boundary of the region.  A positive value is the z coordinate
        in Å; a negative value is the distance above the highest atom, in
        which case the region follows the atoms during a relaxation unless
        ``fix_bottom`` is used.  Default: -3 Å, unless ``top`` and
        ``thickness`` are given.
    thickness:
        Thickness of the region in Å.  On its own, the region grows upward
        from the default ``bottom``.
    fix_bottom:
        Freeze a relative (negative) lower limit at the value it has for
        the first geometry, so that it does not adapt to a change in the
        atomic positions during a relaxation.
    width:
        Width in Å of the error-function edges of the region; 0 gives
        sharp edges.
    """

    def __init__(self,
                 top: float | None = None,  # Å; default: -1.0
                 bottom: float | str | None = None,  # Å; default: -3.0
                 thickness: float | None = None,  # Å
                 fix_bottom: bool = False,
                 width: float = 0.25):  # Å
        if isinstance(bottom, str):
            raise ValueError(
                f'Unknown lower limit for the jellium region: {bottom!r}.  '
                'Give a number of Angstrom instead.')

        if all(x is not None for x in (top, bottom, thickness)):
            raise ValueError(
                'The jellium region has been overspecified: give at most two '
                "of 'top', 'bottom' and 'thickness'.")
        # A missing limit keeps its default, unless a thickness fixes it; a
        # thickness on its own grows upward from the default bottom.
        if thickness is None and top is None:
            top = -1.0  # Å below the upper cell boundary
        if bottom is None and (thickness is None or top is None):
            bottom = -3.0  # Å above the highest atom

        self.top: float | None = top
        self.bottom: float | None = bottom
        self.thickness: float | None = thickness
        self.fix_bottom = fix_bottom
        self.width = width
        self._frozen_bottom: float | None = None

    def todict(self) -> dict:
        return {'top': self.top, 'bottom': self.bottom,
                'thickness': self.thickness, 'fix_bottom': self.fix_bottom,
                'width': self.width}

    @property
    def follows_atoms(self) -> bool:
        """Does the region move when the atoms move?"""
        return (self.bottom is not None and self.bottom < 0.0 and
                not self.fix_bottom)

    def limits(self,
               height: float,  # Å
               zmax: float,  # Å
               ) -> tuple[float, float]:
        """Lower and upper boundary in Å.

        ``height`` is the height of the unit cell and ``zmax`` the z
        coordinate of the highest atom.
        """
        top, bottom, thickness = self.top, self.bottom, self.thickness

        if top is not None and top < 0.0:
            top = height + top
        if bottom is not None and bottom < 0.0:
            if self._frozen_bottom is not None:
                bottom = self._frozen_bottom
            else:
                bottom = zmax - bottom
                if self.fix_bottom:
                    self._frozen_bottom = bottom

        # __init__ leaves at most one of the three unspecified:
        if top is None:
            assert bottom is not None and thickness is not None
            top = bottom + thickness
        if bottom is None:
            assert thickness is not None
            bottom = top - thickness

        if top > height:
            raise ValueError(
                f'The upper limit of the jellium region ({top:.3f} Å) lies '
                f'outside of the unit cell ({height:.3f} Å).  If you did not '
                'set it manually, increase your unit cell size or translate '
                'the atomic system down along the z axis.')
        if bottom >= top:
            raise ValueError(
                f'Your jellium region has a bottom at {bottom:.3f} Å, which '
                f'is not below the top at {top:.3f} Å.')
        return bottom, top

    def key(self, grid, relpos_ac) -> tuple[float, float]:
        """The z limits -- all that this region's shape depends on.

        Only reached when :attr:`follows_atoms` is true, which rules out
        ``fix_bottom``, so :meth:`limits` cannot freeze anything here.
        """
        height = grid.cell_cv[2, 2] * Bohr
        return self.limits(height, relpos_ac[:, 2].max() * height)

    def mask(self, grid, relpos_ac) -> tuple[UGArray, float, float]:
        """Build the 0...1 floating-point mask of the region,
        plus its limits in Å."""
        height = grid.cell_cv[2, 2] * Bohr
        bottom, top = self.limits(height, relpos_ac[:, 2].max() * height)
        z_r = grid.xyz()[:, :, :, 2]
        mask_r = grid.empty()
        if self.width > 0.0:
            w = self.width / Bohr
            mask_r.data[:] = 0.5 * (erf((z_r - bottom / Bohr) / w) -
                                    erf((z_r - top / Bohr) / w))
        else:
            mask_r.data[:] = np.logical_and(z_r > bottom / Bohr,
                                            z_r < top / Bohr)
        return mask_r, bottom, top


class CavityShapedRegion(JelliumRegion):
    """A jellium region that follows the implicit-solvent cavity.

    Everything inside the solvent cavity and below ``top`` is filled,
    weighted by the cavity function ``g_g`` -- the counter-charge then
    hugs the solvated slab instead of sitting in a flat slab above it.
    This mirrors the legacy ``gpaw.solvation.sjm.CavityShapedJellium``;
    it is not implemented in this version of SJM yet.

    Parameters
    ----------
    top:
        Upper cut-off of the region.  A positive value is the z coordinate
        in Å; a negative value is the distance below the upper cell
        boundary.  Default: -1 Å.
    cavity:
        The solvation cavity to read ``g_g`` from.
    """

    def __init__(self, top: float = -1.0, *, cavity=None):  # Å
        self.top = top
        self.cavity = cavity

    def todict(self) -> dict:
        return {'shape': 'cavity', 'top': self.top}

    @property
    def follows_atoms(self) -> bool:
        return True  # the cavity moves with the atoms

    def mask(self, grid, relpos_ac) -> tuple[UGArray, float, float]:
        raise NotImplementedError(
            'A cavity-like jellium region is not implemented in this '
            'version of SJM.  Use gpaw.solvation.sjm instead.')


class PotentialOptimizer:
    """Proposes the next excess-electron count for the target potential.

    Its settings are class attributes, so that an optimizer of your own has
    them too; :class:`Potentiostat` reads them whatever the optimizer:

    target_potential:
        Electrode potential to equilibrate to, in V on the vacuum scale.
        ``None`` gives a constant-charge calculation, which holds the charge
        where it is.
    tol:
        How close to the target the potential is converged, in V; see
        :meth:`converged`.  Default: 0.005 V.
    max_potential_stepsize:
        A step that moves the potential by more than this many volts *and*
        ends further from the target is rejected: the step in excess
        electrons is halved and the SCF re-run, and the point neither counts
        as an attempt nor feeds the slope (see
        ``EquilibrationResult.rejected``).  This keeps a bad slope from
        throwing the charge out of the linear region.  ``None`` turns it
        off.  Default: 2 V.
    max_iters:
        Maximum number of attempts to equilibrate the potential for one
        geometry before a ``PotentialConvergenceError`` is raised.
        Default: 10.
    max_reruns:
        How many times in a row a step may be rejected and halved before a
        ``PotentialConvergenceError`` is raised.  Default: 10.
    """

    target_potential: float | None = None  # V
    slope: float | None = None  # estimated d(potential)/d(charge), V/electron
    regressed = False  # whether slope comes from a previous regression
    tol: float = 0.005  # V
    max_potential_stepsize: float | None = 2  # V
    max_iters: int = 10
    max_reruns: int = 10

    def set_target_potential(self, target: float | None) -> None:
        """Change the target potential; ``None`` switches to constant charge.

        A switch between the two modes starts a fresh equilibration: the
        slope estimate is kept but not the attempts behind it.
        """
        if (target is None) != (self.target_potential is None):
            self.forget_attempts()
        self.target_potential = target

    def converged(self, potential: float) -> bool:  # V
        """Is the potential close enough to the target to stop?

        By default, within ``tol`` of it.  ``tol`` is also what the log and
        the error messages quote, so keep it meaningful if you override
        this with a different criterion.
        """
        assert self.target_potential is not None
        return abs(potential - self.target_potential) <= self.tol

    def next_excess_electrons(self,
                              excess_electrons: float,  # |e|
                              potential: float,  # V
                              *,
                              area: float) -> float:  # Å²
        """Number of excess electrons the method points at next.

        The attempt must have been handed to :meth:`record_attempt` first;
        this only proposes the step and records nothing.
        """
        raise NotImplementedError

    def record_attempt(self,
                       excess_electrons: float,  # |e|
                       potential: float,  # V
                       *,
                       area: float) -> None:  # Å²
        """Learn from an attempt, whether or not a step follows it."""

    def last_attempt(self) -> tuple[float, float] | None:
        """The most recent (excess electrons, potential) attempt, if kept.

        ``None`` from a method that records no attempts, which leaves the
        step clamp in :meth:`Potentiostat.equilibrate` nothing to compare
        against, so it never rejects.
        """
        return None

    def forget_attempts(self) -> None:
        """Drop the recorded attempts, but keep the slope estimate."""

    def reset(self) -> None:
        """Forget the slope estimate and the attempts behind it."""

    @property
    def n_attempts(self) -> int:
        """Number of attempts the slope estimate is based on."""
        return 0

    def todict(self) -> dict:
        """The keyword arguments that build this optimizer again."""
        return {}


class DirectOptimizer(PotentialOptimizer):
    """Step the charge along a damped estimate of d(potential)/d(charge).

    ``slope`` (V/electron) is the initial guess.  ``None``, or an estimate
    that is not negative, gives the slope of a 10 muF/cm^2 plate capacitor
    of the electrode ``area``.  Once the last ``slope_regression_depth``
    (default 4, at least 2) attempts hold two distinct charges, every
    attempt updates the estimate, damped by ``mixer`` (default 0.2):
    ``new = mixer * old + (1 - mixer) * regressed``.
    """

    def __init__(self,
                 *,
                 target_potential: float | None = None,  # V
                 slope: float | None = None,  # V/electron
                 mixer: float = 0.2,
                 slope_regression_depth: int = 4,
                 tol: float = 0.005,  # V
                 max_potential_stepsize: float | None = 2,  # V
                 max_iters: int = 10,
                 max_reruns: int = 10):
        self.target_potential = target_potential
        self.slope = slope
        self.tol = tol
        self.max_potential_stepsize = max_potential_stepsize
        self.max_iters = max_iters
        self.max_reruns = max_reruns
        self.mixer = mixer
        # (excess electrons, potential in V) of the last attempts:
        self.history: deque[tuple[float, float]] = deque()
        self.slope_regression_depth = slope_regression_depth

    @property
    def slope_regression_depth(self) -> int:
        return self.history.maxlen  # type: ignore[return-value]

    @slope_regression_depth.setter
    def slope_regression_depth(self, depth: int) -> None:
        if depth < 2:
            raise ValueError(
                f'slope_regression_depth must be at least 2, got {depth}.  '
                'Two attempts are the fewest that a slope can be fitted to.')
        self.history = deque(self.history, maxlen=depth)

    def todict(self) -> dict:
        return {'target_potential': self.target_potential,
                'slope': self.slope, 'mixer': self.mixer,
                'slope_regression_depth': self.slope_regression_depth,
                **{key: getattr(self, key) for key in [
                    'tol', 'max_potential_stepsize', 'max_iters',
                    'max_reruns']}}

    def last_attempt(self) -> tuple[float, float] | None:
        return self.history[-1] if self.history else None

    def forget_attempts(self) -> None:
        self.history.clear()

    def reset(self) -> None:
        self.slope, self.regressed = None, False
        self.history.clear()

    @property
    def n_attempts(self) -> int:
        return len(self.history)

    def record_attempt(self,
                       excess_electrons: float,
                       potential: float,
                       *,
                       area: float) -> None:
        """Record an attempt and update the slope estimate from it.

        Every accepted attempt counts, including the one that lands within
        tolerance: the last two attempts of an equilibration are a
        measurement of the slope like any other.  With too few distinct
        charges to regress, the estimate is left alone; one that is not
        negative is replaced by the capacitance guess.
        """
        self.history.append((excess_electrons, potential))
        slope = regress_slope(self.history)
        if slope is None:
            return
        self.slope = (self.mixer * self.slope + (1.0 - self.mixer) * slope
                      if self.slope else slope)
        self.regressed = True
        self._usable_slope(area)

    def _usable_slope(self, area: float) -> float:
        """The slope estimate, or the capacitance guess for a bad one."""
        if self.slope is None or self.slope > -1e-10:
            # No estimate yet, or one that is not usefully negative (adding
            # electrons must lower the potential) -- fall back to the
            # capacitance guess rather than trust a bad regression:
            self.slope = capacitance(10, area)  # 10 muF/cm^2, as a slope
        return self.slope

    def next_excess_electrons(self,
                              excess_electrons: float,
                              potential: float,
                              *,
                              area: float) -> float:
        """Excess electrons that the slope points at, given this potential.

        The attempt must have been recorded with :meth:`record_attempt`
        first, as the slope estimate comes from the history, which this
        leaves untouched.  The whole step the slope points at is taken;
        ``mixer`` damps the slope only.
        """
        slope = self._usable_slope(area)
        assert self.target_potential is not None
        return excess_electrons + (self.target_potential - potential) / slope


class PotentialProbe:
    """Reads the electrode potential off the converged SCF state."""

    def potential(self, ibzwfs, poisson_solver) -> float:
        """Electrode potential in V, on the vacuum scale."""
        raise NotImplementedError

    def todict(self) -> dict:
        """The keyword arguments that build this probe again."""
        return {}


class WorkFunctionProbe(PotentialProbe):
    """Electrode potential as the work function: the vacuum level at the
    top of the cell minus the Fermi level."""

    def potential(self, ibzwfs, poisson_solver) -> float:
        # The dipole layer remembers the vacuum levels of its last solve:
        top, _ = poisson_solver.vacuum_levels(None)
        return (top - ibzwfs.fermi_level) * Ha


#: Each part's default class; its keywords are keys of the potentiostat dict:
default_parts: dict[str, type] = {'charging': JelliumCharging,
                                  'optimizer': DirectOptimizer,
                                  'potentialprobe': WorkFunctionProbe}


def _from_dict(spec, cls):
    """Turn a part given as a dict into an instance of ``cls``.

    Anything but a dict is taken to be the part itself.  A ``'name'`` key,
    as :meth:`Potentiostat.todict` writes it, must name ``cls``: a class of
    your own cannot be rebuilt from a file.
    """
    if not isinstance(spec, dict):
        return spec
    spec = dict(spec)
    name = spec.pop('name', cls.__name__)
    if name != cls.__name__:
        raise ValueError(f'Unknown SJM part {name}')
    return cls(**spec)


def capacitance(slope: float, area: float) -> float:
    """Apparent capacitance in muF/cm^2 of a slope in V per electron."""
    # Å^2 -> cm^2 is 1e16 and F -> muF is 1e6:
    return -_e * 1e22 / (area * slope)


def regress_slope(attempts) -> float | None:
    """Slope of potential vs. excess electrons, in V/electron.

    ``attempts`` is a sequence of (excess electrons, potential) pairs, in
    electrons and volts.  Returns ``None`` if there are too few distinct
    values to fit a line.
    """
    n_i, potential_i = np.array(list(attempts)).reshape(-1, 2).T
    if len(n_i) < 2 or np.ptp(n_i) < 1e-10:
        return None
    return float(np.polyfit(n_i, potential_i, 1)[0])
