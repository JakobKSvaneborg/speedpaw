# Copyright (C) 2003  CAMP
# Please see the accompanying LICENSE file for further information.

import math
import warnings
from math import pi

import numpy as np
from numpy.fft import fft, fft2, fftn, ifft, ifft2, ifftn, irfft2, rfft2
from scipy.fft import (dst as scipydst, fft as scipyfft, ifft as scipyifft,
                       irfft as scipyirfft, rfft as scipyrfft)

from gpaw import PoissonConvergenceError
from gpaw.dipole_correction import DipoleCorrection, dipole_correction
from gpaw.fd_operators import Laplace, LaplaceA, LaplaceB
from gpaw.transformers import Transformer
from gpaw.utilities.ewald import madelung
from gpaw.utilities.gauss import Gaussian
from gpaw.utilities.grid import get_domains_from_gd, grid2grid
from gpaw.utilities.grid_redistribute import RedistributePlan
from gpaw.utilities.timing import NullTimer
from gpaw.utilities.tools import construct_reciprocal

POISSON_GRID_WARNING = """Grid unsuitable for FDPoissonSolver!

Consider using FastPoissonSolver instead.

The FDPoissonSolver does not have sufficient multigrid levels for good
performance and will converge inefficiently if at all, or yield wrong
results.

You may need to manually specify a grid such that the number of points
along each direction is divisible by a high power of 2, such as 8, 16,
or 32 depending on system size; examples:

  GPAW(gpts=(32, 32, 288))

or

  from gpaw.utilities import h2gpts
  GPAW(gpts=h2gpts(0.2, atoms.get_cell(), idiv=16))

Parallelizing over very small domains can also undesirably limit the
number of multigrid levels even if the total number of grid points
is divisible by a high power of 2."""


def create_poisson_solver(name=None, **kwargs):
    if isinstance(name, _PoissonSolver):
        return name
    elif isinstance(name, dict):
        kwargs.update(name)
        return create_poisson_solver(**kwargs)
    elif name == 'fft':
        return FFTPoissonSolver(**kwargs)
    elif name == 'fd':
        return FDPoissonSolverWrapper(**kwargs)
    elif name is None:
        return FastPoissonSolver(_explicit=False, **kwargs)
    elif name == 'fast':
        return FastPoissonSolver(_explicit=True, **kwargs)
    elif name == 'ExtraVacuumPoissonSolver':
        from gpaw.poisson_extravacuum import ExtraVacuumPoissonSolver
        return ExtraVacuumPoissonSolver(**kwargs)
    elif name == 'MomentCorrectionPoissonSolver':
        from gpaw.poisson_moment import MomentCorrectionPoissonSolver
        return MomentCorrectionPoissonSolver(**kwargs)
    elif name == 'nointeraction':
        return NoInteractionPoissonSolver()
    else:
        raise ValueError('Unknown poisson solver: %s' % name)


def PoissonSolver(name=None, dipolelayer=None, zero_vacuum=False, **kwargs):
    p = create_poisson_solver(name=name, **kwargs)
    if dipolelayer is not None:
        p = DipoleCorrection(p, dipolelayer, zero_vacuum=zero_vacuum)
    return p


def FDPoissonSolverWrapper(dipolelayer=None, zero_vacuum=False, **kwargs):
    if dipolelayer is not None:
        return DipoleCorrection(FDPoissonSolver(**kwargs), dipolelayer,
                                zero_vacuum=zero_vacuum)
    return FDPoissonSolver(**kwargs)


class _PoissonSolver:
    """Abstract PoissonSolver class

       This class defines an interface and a common ancestor
       for various PoissonSolver implementations (including wrappers)."""
    def __init__(self):
        object.__init__(self)

    def set_grid_descriptor(self, gd):
        raise NotImplementedError()

    def solve(self):
        raise NotImplementedError()

    def todict(self):
        raise NotImplementedError(self.__class__.__name__)

    def get_description(self):
        return self.__class__.__name__

    def estimate_memory(self, mem):
        raise NotImplementedError()

    def build(self, grid, xp):
        from gpaw.new.poisson import PoissonSolverWrapper
        self.xp = xp
        self.set_grid_descriptor(grid._gd)
        return PoissonSolverWrapper(self)


class BasePoissonSolver(_PoissonSolver):
    def __init__(self, *, remove_moment=None,
                 use_charge_center=False,
                 metallic_electrodes=False,
                 eps=None,
                 use_charged_periodic_corrections=False,
                 xp=np):

        self.xp = xp

        if eps is not None:
            warnings.warn(
                "Please do not specify the eps parameter "
                f"for {self.__class__.__name__}. "
                "The parameter doesn't do anything for this solver "
                "and defining it will throw an error in the future.",
                FutureWarning)

        if remove_moment is not None:
            warnings.warn(
                "Please do not specify the remove_moment parameter "
                f"for {self.__class__.__name__}. "
                "The remove moment functionality is deprecated in this solver "
                "and will throw an error in the future. Instead "
                "use the MomentCorrectionPoissonSolver as a wrapper to "
                f"{self.__class__.__name__}.",
                FutureWarning)

        # metallic electrodes: mirror image method to allow calculation of
        # charged, partly periodic systems
        self.gd = None
        self.remove_moment = remove_moment
        self.use_charge_center = use_charge_center
        self.use_charged_periodic_corrections = \
            use_charged_periodic_corrections
        self.charged_periodic_correction = None
        self.eps = eps
        self.metallic_electrodes = metallic_electrodes
        assert self.metallic_electrodes in [False, None, 'single', 'both']

    def todict(self):
        d = {'name': 'basepoisson'}
        if self.remove_moment:
            d['remove_moment'] = self.remove_moment
        if self.use_charge_center:
            d['use_charge_center'] = self.use_charge_center
        if self.use_charged_periodic_corrections:
            d['use_charged_periodic_corrections'] = \
                self.use_charged_periodic_corrections
        if self.metallic_electrodes:
            d['metallic_electrodes'] = self.metallic_electrodes

        return d

    def get_description(self):
        # The idea is that the subclass writes a header and main parameters,
        # then adds the below string.
        lines = []
        if self.remove_moment is not None:
            lines.append('    Remove moments up to L=%d' % self.remove_moment)
        if self.use_charge_center:
            lines.append('    Compensate for charged system using center of '
                         'majority charge')
        if self.use_charged_periodic_corrections:
            lines.append('    Subtract potential of homogeneous background')

        return '\n'.join(lines)

    def solve(self, phi, rho, charge=None, maxcharge=1e-6,
              zero_initial_phi=False, timer=NullTimer()):
        self._init()
        assert np.all(phi.shape == self.gd.n_c)
        assert np.all(rho.shape == self.gd.n_c)

        actual_charge = self.gd.integrate(rho)
        background = (actual_charge / self.gd.dv /
                      self.gd.get_size_of_global_array().prod())

        if self.remove_moment:
            assert not self.gd.pbc_c.any()
            if not hasattr(self, 'gauss'):
                self.gauss = Gaussian(self.gd)
            rho_neutral = rho.copy()
            phi_cor_L = []
            for L in range(self.remove_moment):
                phi_cor_L.append(self.gauss.remove_moment(rho_neutral, L))
            # Remove multipoles for better initial guess
            for phi_cor in phi_cor_L:
                phi -= phi_cor

            niter = self.solve_neutral(phi, rho_neutral, timer=timer)
            # correct error introduced by removing multipoles
            for phi_cor in phi_cor_L:
                phi += phi_cor

            return niter
        if charge is None:
            charge = actual_charge
        if abs(charge) <= maxcharge:
            return self.solve_neutral(phi, rho - background, timer=timer)

        elif abs(charge) > maxcharge and self.gd.pbc_c.all():
            # System is charged and periodic. Subtract a homogeneous
            # background charge

            # Set initial guess for potential
            if zero_initial_phi:
                phi[:] = 0.0

            iters = self.solve_neutral(phi, rho - background, timer=timer)

            if self.use_charged_periodic_corrections:
                if self.charged_periodic_correction is None:
                    self.charged_periodic_correction = madelung(
                        self.gd.cell_cv)
                phi += actual_charge * self.charged_periodic_correction

            return iters

        elif abs(charge) > maxcharge and not self.gd.pbc_c.any():
            # The system is charged and in a non-periodic unit cell.
            # Determine the potential by 1) subtract a gaussian from the
            # density, 2) determine potential from the neutralized density
            # and 3) add the potential from the gaussian density.

            # Load necessary attributes

            # use_charge_center: The monopole will be removed at the
            # center of the majority charge, which prevents artificial
            # dipoles.
            # Due to the shape of the Gaussian and it's Fourier-Transform,
            # the Gaussian representing the charge should stay at least
            # 7 gpts from the borders - see:
            # listserv.fysik.dtu.dk/pipermail/gpaw-developers/2015-July/005806.html
            if self.use_charge_center:
                charge_sign = actual_charge / abs(actual_charge)
                rho_sign = rho * charge_sign
                rho_sign[np.where(rho_sign < 0)] = 0
                absolute_charge = self.gd.integrate(rho_sign)
                center = - (self.gd.calculate_dipole_moment(rho_sign) /
                            absolute_charge)
                border_offset = np.inner(self.gd.h_cv, np.array((7, 7, 7)))
                borders = np.inner(self.gd.h_cv, self.gd.N_c)
                borders -= border_offset
                if np.any(center > borders) or np.any(center < border_offset):
                    raise RuntimeError('Poisson solver: '
                                       'center of charge outside borders '
                                       '- please increase box')
                    center[np.where(center > borders)] = borders
                self.load_gauss(center=center)
            else:
                self.load_gauss()

            # Remove monopole moment
            q = actual_charge / np.sqrt(4 * pi)  # Monopole moment
            rho_neutral = rho - q * self.rho_gauss  # neutralized density

            # Set initial guess for potential
            if zero_initial_phi:
                phi[:] = 0.0
            else:
                phi -= q * self.phi_gauss

            # Determine potential from neutral density using standard solver
            niter = self.solve_neutral(phi, rho_neutral, timer=timer)

            # correct error introduced by removing monopole
            phi += q * self.phi_gauss

            return niter
        else:
            # System is charged with mixed boundaryconditions
            if self.metallic_electrodes == 'single':
                self.c = 2
                origin_c = [0, 0, 0]
                origin_c[self.c] = self.gd.N_c[self.c]
                drhot_g, dvHt_g, self.correction = dipole_correction(
                    self.c,
                    self.gd,
                    rho,
                    origin_c=origin_c)
                # self.correction *=-1.
                phi -= dvHt_g
                iters = self.solve_neutral(phi, rho + drhot_g, timer=timer)
                phi += dvHt_g
                phi -= self.correction
                self.correction = 0.0

                return iters

            elif self.metallic_electrodes == 'both':
                iters = self.solve_neutral(phi, rho, timer=timer)
                return iters

            else:
                # System is charged with mixed boundaryconditions
                msg = ('Charged systems with mixed periodic/zero'
                       ' boundary conditions')
                raise NotImplementedError(msg)

    def load_gauss(self, center=None):
        if not hasattr(self, 'rho_gauss') or center is not None:
            gauss = Gaussian(self.gd, center=center)
            self.rho_gauss = self.xp.asarray(gauss.get_gauss(0))
            self.phi_gauss = self.xp.asarray(gauss.get_gauss_pot(0))


class FDPoissonSolver(BasePoissonSolver):
    def __init__(self, nn=3, relax='J', eps=2e-10, maxiter=1000,
                 remove_moment=None, use_charge_center=False,
                 metallic_electrodes=False,
                 use_charged_periodic_corrections=False, **kwargs):
        super().__init__(
            remove_moment=remove_moment,
            use_charge_center=use_charge_center,
            metallic_electrodes=metallic_electrodes,
            use_charged_periodic_corrections=use_charged_periodic_corrections,
            **kwargs)
        self.eps = eps
        self.relax = relax
        self.nn = nn
        self.maxiter = maxiter

        # Relaxation method
        if relax == 'GS':
            # Gauss-Seidel
            self.relax_method = 1
        elif relax == 'J':
            # Jacobi
            self.relax_method = 2
        else:
            raise NotImplementedError('Relaxation method %s' % relax)

        self.description = None
        self._initialized = False

    def todict(self):
        d = super().todict()
        d.update({'name': 'fd', 'nn': self.nn, 'relax': self.relax,
                  'eps': self.eps})
        return d

    def get_stencil(self):
        return self.nn

    def create_laplace(self, gd, scale=1.0, n=1, dtype=float):
        """Instantiate and return a Laplace operator

        Allows subclasses to change the Laplace operator
        """
        return Laplace(gd, scale, n, dtype, xp=self.xp)

    def set_grid_descriptor(self, gd):
        # Should probably be renamed initialize
        self.gd = gd
        scale = -0.25 / pi

        if self.nn == 'M':
            if not gd.orthogonal:
                raise RuntimeError('Cannot use Mehrstellen stencil with '
                                   'non orthogonal cell.')

            self.operators = [LaplaceA(gd, -scale, xp=self.xp)]
            self.B = LaplaceB(gd)
        else:
            self.operators = [self.create_laplace(gd, scale, self.nn)]
            self.B = None

        self.interpolators = []
        self.restrictors = []

        level = 0
        self.presmooths = [2]
        self.postsmooths = [1]

        # Weights for the relaxation,
        # only used if 'J' (Jacobi) is chosen as method
        self.weights = [2.0 / 3.0]

        while level < 8:
            try:
                gd2 = gd.coarsen()
            except ValueError:
                break
            self.operators.append(self.create_laplace(gd2, scale, 1))
            self.interpolators.append(Transformer(gd2, gd, xp=self.xp))
            self.restrictors.append(Transformer(gd, gd2, xp=self.xp))
            self.presmooths.append(4)
            self.postsmooths.append(4)
            self.weights.append(1.0)
            level += 1
            gd = gd2

        self.levels = level

        if self.operators[-1].gd.N_c.max() > 36:
            # Try to warn exactly once no matter how one uses the solver.
            if gd.comm.parent is None:
                warn = (gd.comm.rank == 0)
            else:
                warn = (gd.comm.parent.rank == 0)

            if warn:
                warntxt = '\n'.join([POISSON_GRID_WARNING, '',
                                     self.get_description()])
            else:
                warntxt = ('Poisson warning from domain rank %d'
                           % self.gd.comm.rank)

            # Warn from all ranks to avoid deadlocks.
            warnings.warn(warntxt, stacklevel=2)

        self._initialized = False
        # The Gaussians depend on the grid as well so we have to 'unload' them
        if hasattr(self, 'rho_gauss'):
            del self.rho_gauss
            del self.phi_gauss

    def get_description(self):
        name = {1: 'Gauss-Seidel', 2: 'Jacobi'}[self.relax_method]
        coarsest_grid = self.operators[-1].gd.N_c
        coarsest_grid_string = ' x '.join([str(N) for N in coarsest_grid])
        assert self.levels + 1 == len(self.operators)
        lines = ['%s solver with %d multi-grid levels'
                 % (name, self.levels + 1),
                 '    Coarsest grid: %s points' % coarsest_grid_string]
        if coarsest_grid.max() > 24:
            # This friendly warning has lower threshold than the big long
            # one that we print when things are really bad.
            lines.extend(['    Warning: Coarse grid has more than 24 points.',
                          '             More multi-grid levels recommended.'])
        lines.extend(['    Stencil: %s' % self.operators[0].description,
                      '    Max iterations: %d' % self.maxiter])
        lines.extend(['    Tolerance: %e' % self.eps])
        lines.append(super().get_description())
        return '\n'.join(lines)

    def _init(self):
        if self._initialized:
            return
        # Should probably be renamed allocate
        gd = self.gd
        self.rhos = [gd.empty(xp=self.xp)]
        self.phis = [None]
        self.residuals = [gd.empty(xp=self.xp)]
        for level in range(self.levels):
            gd2 = gd.coarsen()
            self.phis.append(gd2.empty(xp=self.xp))
            self.rhos.append(gd2.empty(xp=self.xp))
            self.residuals.append(gd2.empty(xp=self.xp))
            gd = gd2
        assert len(self.phis) == len(self.rhos)
        level += 1
        assert level == self.levels

        self.step = 0.66666666 / self.operators[0].get_diagonal_element()
        self.presmooths[level] = 8
        self.postsmooths[level] = 8
        self._initialized = True

    def solve_neutral(self, phi, rho, timer=None):
        self._init()
        self.phis[0] = phi
        eps = self.eps
        if self.B is None:
            self.rhos[0][:] = rho
        else:
            self.B.apply(rho, self.rhos[0])

        niter = 1
        maxiter = self.maxiter
        while self.iterate2(self.step) > eps and niter < maxiter:
            niter += 1
        if niter == maxiter:
            msg = 'Poisson solver did not converge in %d iterations!' % maxiter
            raise PoissonConvergenceError(msg)

        # Set the average potential to zero in periodic systems
        if (self.gd.pbc_c).all():
            phi_ave = self.gd.comm.sum_scalar(float(np.sum(phi.ravel())))
            N_c = self.gd.get_size_of_global_array()
            phi_ave /= np.prod(N_c)
            phi -= phi_ave

        return niter

    def iterate2(self, step, level=0):
        """Smooths the solution in every multigrid level"""
        self._init()

        residual = self.residuals[level]

        if level < self.levels:
            self.operators[level].relax(self.relax_method,
                                        self.phis[level],
                                        self.rhos[level],
                                        self.presmooths[level],
                                        self.weights[level])

            self.operators[level].apply(self.phis[level], residual)
            residual -= self.rhos[level]
            self.restrictors[level].apply(residual,
                                          self.rhos[level + 1])
            self.phis[level + 1][:] = 0.0
            self.iterate2(4.0 * step, level + 1)
            self.interpolators[level].apply(self.phis[level + 1], residual)
            self.phis[level] -= residual

        self.operators[level].relax(self.relax_method,
                                    self.phis[level],
                                    self.rhos[level],
                                    self.postsmooths[level],
                                    self.weights[level])
        if level == 0:
            self.operators[level].apply(self.phis[level], residual)
            residual -= self.rhos[level]
            error = self.gd.comm.sum_scalar(
                float(self.xp.dot(residual.ravel(),
                                  residual.ravel()))) * self.gd.dv

            # How about this instead:
            # error = self.gd.comm.max(abs(residual).max())

            return error

    def estimate_memory(self, mem):
        # XXX Memory estimate works only for J and GS, not FFT solver
        # Poisson solver appears to use same amount of memory regardless
        # of whether it's J or GS, which is a bit strange

        gdbytes = self.gd.bytecount()
        nbytes = -gdbytes  # No phi on finest grid, compensate ahead
        for level in range(self.levels):
            nbytes += 3 * gdbytes  # Arrays: rho, phi, residual
            gdbytes //= 8
        mem.subnode('rho, phi, residual [%d levels]' % self.levels, nbytes)

    def __repr__(self):
        template = 'FDPoissonSolver(relax=\'%s\', nn=%s, eps=%e)'
        representation = template % (self.relax, repr(self.nn), self.eps)
        return representation


class NoInteractionPoissonSolver(_PoissonSolver):
    relax_method = 0
    nn = 1

    def get_description(self):
        return 'No interaction'

    def get_stencil(self):
        return 1

    def solve(self, phi, rho, charge, timer=None):
        return 0

    def set_grid_descriptor(self, gd):
        pass

    def todict(self):
        return {'name': 'nointeraction'}

    def estimate_memory(self, mem):
        pass


class FFTPoissonSolver(BasePoissonSolver):
    """FFT Poisson solver for general unit cells."""

    relax_method = 0
    nn = 999

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._initialized = False

    def get_description(self):
        return 'Parallel FFT'

    def todict(self):
        return {'name': 'fft'}

    def set_grid_descriptor(self, gd):
        # We will probably want to use this on non-periodic grids too...
        assert gd.pbc_c.all()
        self.gd = gd

        self.grids = [gd]
        for c in range(3):
            parsize_c = _decompose_2d(gd.N_c, c, gd.comm.size)
            self.grids.append(gd.new_descriptor(parsize_c=parsize_c))
        self._initialized = False

    def _init(self):
        if self._initialized:
            return

        gd = self.grids[-1]
        k2_Q, N3 = construct_reciprocal(gd)
        self.poisson_factor_Q = 4.0 * np.pi / k2_Q
        self._initialized = True

    def solve_neutral(self, phi_g, rho_g, timer=None):
        self._init()
        # Will be a bit more efficient if reduced dimension is always
        # contiguous.  Probably more things can be improved...

        gd1 = self.gd
        work1_g = rho_g

        for c in range(3):
            gd2 = self.grids[c + 1]
            work2_g = gd2.empty(dtype=work1_g.dtype)
            grid2grid(gd1.comm, gd1, gd2, work1_g, work2_g)
            work1_g = fftn(work2_g, axes=[c])
            gd1 = gd2

        work1_g *= self.poisson_factor_Q

        for c in [2, 1, 0]:
            gd2 = self.grids[c]
            work2_g = ifftn(work1_g, axes=[c])
            work1_g = gd2.empty(dtype=work2_g.dtype)
            grid2grid(gd1.comm, gd1, gd2, work2_g, work1_g)
            gd1 = gd2

        phi_g[:] = work1_g.real
        return 1

    def estimate_memory(self, mem):
        mem.subnode('k squared', self.grids[-1].bytecount())


"""def rfst2(A_g, axes=[0,1]):
    assert axes[0] == 0
    assert axes[1] == 1
    x,y,z = A_g.shape
    temp_g = np.zeros((x*2+2, y*2+2, z))
    temp_g[1:x+1, 1:y+1,:] = A_g
    temp_g[x+2:, 1:y+1,:] = -A_g[::-1, :, :]
    temp_g[1:x+1, y+2:,:] = -A_g[:, ::-1, :]
    temp_g[x+2:, y+2:,:] = A_g[::-1, ::-1, :]
    X = -4*rfft2(temp_g, axes=axes)
    return X[1:x+1, 1:y+1, :].real

def irfst2(A_g, axes=[0,1]):
    assert axes[0] == 0
    assert axes[1] == 1
    x,y,z = A_g.shape
    temp_g = np.zeros((x*2+2, (y*2+2)//2+1, z))
    temp_g[1:x+1, 1:y+1,:] = A_g
    temp_g[x+2:, 1:y+1,:] = -A_g[::-1, :, :]
    return -0.25*irfft2(temp_g, axes=axes)[1:x+1, 1:y+1, :].real
"""


use_scipy_transforms = True


def rfst2(A_g, axes=[0, 1]):
    all = {0, 1, 2}
    third = [all.difference(set(axes)).pop()]

    if use_scipy_transforms:
        Y = A_g
        for axis in axes:
            Y = scipydst(Y, axis=axis, type=1)
        Y *= 2**len(axes)
        return Y

    A_g = np.transpose(A_g, axes + third)
    x, y, z = A_g.shape
    temp_g = np.zeros((x * 2 + 2, y * 2 + 2, z))
    temp_g[1:x + 1, 1:y + 1, :] = A_g
    temp_g[x + 2:, 1:y + 1, :] = -A_g[::-1, :, :]
    temp_g[1:x + 1, y + 2:, :] = -A_g[:, ::-1, :]
    temp_g[x + 2:, y + 2:, :] = A_g[::-1, ::-1, :]
    X = -4 * rfft2(temp_g, axes=[0, 1])[1:x + 1, 1:y + 1, :].real
    return np.transpose(X, np.argsort(axes + third))


def irfst2(A_g, axes=[0, 1]):
    if use_scipy_transforms:
        Y = A_g
        for axis in axes:
            Y = scipydst(Y, axis=axis, type=1)
        magic = 1.0 / (16 * np.prod([A_g.shape[axis] + 1 for axis in axes]))
        Y *= magic
        # Y /= 211200
        return Y

    all = {0, 1, 2}
    third = [all.difference(set(axes)).pop()]
    A_g = np.transpose(A_g, axes + third)
    x, y, z = A_g.shape
    temp_g = np.zeros((x * 2 + 2, (y * 2 + 2) // 2 + 1, z))
    temp_g[1:x + 1, 1:y + 1, :] = A_g.real
    temp_g[x + 2:, 1:y + 1, :] = -A_g[::-1, :, :].real
    X = -0.25 * irfft2(temp_g, axes=[0, 1])[1:x + 1, 1:y + 1, :]

    T = np.transpose(X, np.argsort(axes + third))
    return T


# This method needs to be taken from fftw / scipy to gain speedup of ~4x
def fst(A_g, axis):
    x, y, z = A_g.shape
    N_c = np.array([x, y, z])
    N_c[axis] = N_c[axis] * 2 + 2
    temp_g = np.zeros(N_c, dtype=A_g.dtype)
    if axis == 0:
        temp_g[1:x + 1, :, :] = A_g
        temp_g[x + 2:, :, :] = -A_g[::-1, :, :]
    elif axis == 1:
        temp_g[:, 1:y + 1, :] = A_g
        temp_g[:, y + 2:, :] = -A_g[:, ::-1, :]
    elif axis == 2:
        temp_g[:, :, 1:z + 1] = A_g
        temp_g[:, :, z + 2:] = -A_g[:, ::, ::-1]
    else:
        raise NotImplementedError()
    X = 0.5j * fft(temp_g, axis=axis)
    if axis == 0:
        return X[1:x + 1, :, :]
    elif axis == 1:
        return X[:, 1:y + 1, :]
    elif axis == 2:
        return X[:, :, 1:z + 1]


def ifst(A_g, axis):
    x, y, z = A_g.shape
    N_c = np.array([x, y, z])
    N_c[axis] = N_c[axis] * 2 + 2
    temp_g = np.zeros(N_c, dtype=A_g.dtype)

    if axis == 0:
        temp_g[1:x + 1, :, :] = A_g
        temp_g[x + 2:, :, :] = -A_g[::-1, :, :]
    elif axis == 1:
        temp_g[:, 1:y + 1, :] = A_g
        temp_g[:, y + 2:, :] = -A_g[:, ::-1, :]
    elif axis == 2:
        temp_g[:, :, 1:z + 1] = A_g
        temp_g[:, :, z + 2:] = -A_g[:, ::, ::-1]
    else:
        raise NotImplementedError()

    X_g = ifft(temp_g, axis=axis)
    if axis == 0:
        return -2j * X_g[1:x + 1, :, :]
    elif axis == 1:
        return -2j * X_g[:, 1:y + 1, :]
    elif axis == 2:
        return -2j * X_g[:, :, 1:z + 1]


def transform(A_g, axis=None, pbc=True):
    if pbc:
        if A_g.size == 0:
            return A_g.astype(complex)

        return fft(A_g, axis=axis)
    else:
        if A_g.size == 0:
            return A_g

        if not use_scipy_transforms:
            x = fst(A_g, axis)
            return x
        y = scipydst(A_g, axis=axis, type=1)
        y *= .5
        return y


def transform2(A_g, axes=None, pbc=[True, True]):
    if all(pbc):
        if A_g.size == 0:
            return A_g.astype(complex)

        return fft2(A_g, axes=axes)
    elif not any(pbc):
        if A_g.size == 0:
            return A_g

        return rfst2(A_g, axes=axes)
    else:
        return transform(transform(A_g, axis=axes[0], pbc=pbc[0]),
                         axis=axes[1], pbc=pbc[1])


def itransform(A_g, axis=None, pbc=True):
    if pbc:
        if A_g.size == 0:
            return A_g.astype(complex)

        return ifft(A_g, axis=axis)
    else:
        if A_g.size == 0:
            return A_g

        if not use_scipy_transforms:
            x = ifst(A_g, axis)
            return x
        y = scipydst(A_g, axis=axis, type=1)
        magic = 1.0 / (A_g.shape[axis] + 1)
        y *= magic
        return y


def itransform2(A_g, axes=None, pbc=[True, True]):
    if all(pbc):
        if A_g.size == 0:
            return A_g.astype(complex)

        return ifft2(A_g, axes=axes)
    elif not any(pbc):
        if A_g.size == 0:
            return A_g

        return irfst2(A_g, axes=axes)
    else:
        return itransform(itransform(A_g, axis=axes[0], pbc=pbc[0]),
                          axis=axes[1], pbc=pbc[1])


class BadAxesError(ValueError):
    pass


def _get_poisson_fft_mod(xp):
    if xp is np:
        return None
    from gpaw.gpu import cupyx
    return cupyx.scipy.fft


def _gpu_dst1_inplace(arr, axis: int, xp, fmod, scratch_buf):
    """Unnormalized Type-I DST along `axis` using preallocated GPU scratch."""
    if arr.size == 0:
        return arr
    n = arr.shape[axis]
    ext_len = 2 * (n + 1)
    ext_shape = list(arr.shape)
    ext_shape[axis] = ext_len
    ext_size = int(np.prod(ext_shape))
    ext = scratch_buf.view(arr.dtype)[:ext_size].reshape(ext_shape)

    sl0 = [slice(None)] * arr.ndim
    sl0[axis] = 0
    ext[tuple(sl0)] = 0
    sl_mid = [slice(None)] * arr.ndim
    sl_mid[axis] = n + 1
    ext[tuple(sl_mid)] = 0
    sl_pos = [slice(None)] * arr.ndim
    sl_pos[axis] = slice(1, n + 1)
    ext[tuple(sl_pos)] = arr
    sl_neg = [slice(None)] * arr.ndim
    sl_neg[axis] = slice(n + 2, ext_len)
    sl_rev = [slice(None)] * arr.ndim
    sl_rev[axis] = slice(None, None, -1)
    ext[tuple(sl_neg)] = -arr[tuple(sl_rev)]

    if np.issubdtype(arr.dtype, np.complexfloating):
        res = fmod.fftn(ext, None, axes=(axis,), overwrite_x=True)
        arr[:] = 1j * res[tuple(sl_pos)]
        return arr
    res = fmod.rfftn(ext, None, axes=(axis,), overwrite_x=True)
    arr[:] = -res[tuple(sl_pos)].imag
    return arr


def _dst1_1d(arr, axis: int, xp, fmod, scratch_buf):
    if arr.size == 0:
        return arr
    if xp is np:
        return scipydst(arr, axis=axis, type=1, overwrite_x=True)
    return _gpu_dst1_inplace(arr, axis, xp, fmod, scratch_buf)


def _cfft_1d(arr, axis: int, xp, fmod, inverse: bool = False):
    if arr.size == 0:
        return arr
    if xp is np:
        if inverse:
            return scipyifft(arr, axis=axis, overwrite_x=True)
        return scipyfft(arr, axis=axis, overwrite_x=True)
    if inverse:
        return fmod.ifftn(arr, (arr.shape[axis],), axes=(axis,),
                          overwrite_x=True)
    return fmod.fftn(arr, None, axes=(axis,), overwrite_x=True)


def _rfft_1d(arr, axis: int, xp, fmod):
    if arr.size == 0:
        return None
    if xp is np:
        return scipyrfft(arr, axis=axis)
    return xp.ascontiguousarray(fmod.rfftn(arr, None, axes=(axis,)))


def _irfft_1d(arr, n: int, axis: int, xp, fmod, scratch_buf=None):
    if arr.size == 0:
        return None
    if xp is np:
        return scipyirfft(arr, n=n, axis=axis)
    from gpaw.gpu import is_hip
    if not is_hip:
        return xp.ascontiguousarray(
            fmod.irfftn(arr, (n,), axes=(axis,), overwrite_x=True))
    full_shape = list(arr.shape)
    full_shape[axis] = n
    full_size = int(np.prod(full_shape))
    if scratch_buf is not None and (
            scratch_buf.view(arr.dtype).size >= full_size):
        full = scratch_buf.view(arr.dtype)[:full_size].reshape(full_shape)
    else:
        full = xp.empty(full_shape, dtype=arr.dtype)
    n_half = arr.shape[axis]
    sl_pos = [slice(None)] * arr.ndim
    sl_pos[axis] = slice(0, n_half)
    full[tuple(sl_pos)] = arr
    n_neg = n - n_half
    if n_neg > 0:
        sl_src = [slice(None)] * arr.ndim
        sl_src[axis] = slice(n_neg, 0, -1)
        sl_dst = [slice(None)] * arr.ndim
        sl_dst[axis] = slice(n_half, n)
        full[tuple(sl_dst)] = arr[tuple(sl_src)].conj()
    return xp.ascontiguousarray(
        fmod.ifftn(full, (n,), axes=(axis,), overwrite_x=True).real)


def _decompose_2d(N_c, serial_axis: int, size: int) -> list[int]:
    """Factorize ``size`` strictly across the two axes != ``serial_axis``."""
    parsize = [1, 1, 1]
    if size <= 1:
        return parsize
    ax0, ax1 = (ax for ax in range(3) if ax != serial_axis)
    n0, n1 = max(1, int(N_c[ax0])), max(1, int(N_c[ax1]))
    best_p0 = 1
    best_cost = None
    for d in range(1, math.isqrt(size) + 1):
        if size % d != 0:
            continue
        for p0 in (d, size // d):
            p1 = size // p0
            overflow = int(p0 > n0) + int(p1 > n1)
            cost = (overflow, abs(n0 / p0 - n1 / p1), -min(n0 / p0, n1 / p1))
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_p0 = p0
    parsize[ax0] = best_p0
    parsize[ax1] = size // best_p0
    assert parsize[serial_axis] == 1 and math.prod(parsize) == size
    return parsize


class FastPoissonSolver(BasePoissonSolver):
    def __init__(self, nn=3, _explicit=True, **kwargs):
        super().__init__(**kwargs)
        self.nn = nn
        # We may later enable this to work with Cholesky, but not now:
        self.use_cholesky = False
        self._explicit = _explicit

    def build(self, grid, xp):
        try:
            return super().build(grid, xp)
        except BadAxesError:
            if self._explicit:
                raise
            return FDPoissonSolver(
                nn=self.nn,
                remove_moment=self.remove_moment,
                use_charge_center=self.use_charge_center,
                metallic_electrodes=self.metallic_electrodes,
                eps=2e-10 if self.eps is None else self.eps,
                use_charged_periodic_corrections=(
                    self.use_charged_periodic_corrections),
                xp=xp).build(grid, xp)

    def _init(self):
        pass

    def set_grid_descriptor(self, gd):
        self.gd = gd
        axes = np.arange(3)
        pbc_c = np.array(gd.pbc_c, dtype=bool)
        periodic_axes = axes[pbc_c]
        non_periodic_axes = axes[np.logical_not(pbc_c)]

        # Find out which axes are orthogonal (0, 1 or 3)
        # Note that one expects that the axes are always rotated in
        # conventional form, thus for all axes to be
        # classified as orthogonal, the cell_cv needs to be diagonal.
        # This may always be achieved by rotating
        # the unit-cell along with the atoms. The classification is
        # inherited from grid_descriptor.orthogonal.
        dotprods = np.dot(gd.cell_cv, gd.cell_cv.T)
        # For each direction, check whether there is only one nonzero
        # element in that row (necessarily being the diagonal element,
        # since this is a cell vector length and must be > 0).
        orthogonal_c = (np.abs(dotprods) > 1e-10).sum(axis=0) == 1
        assert sum(orthogonal_c) in [0, 1, 3]

        non_orthogonal_axes = axes[np.logical_not(orthogonal_c)]

        if not all(pbc_c | orthogonal_c):
            raise BadAxesError('Each axis must be periodic or orthogonal '
                               'to other axes.  But we have pbc={} '
                               'and orthogonal={}'
                               .format(pbc_c.astype(int),
                                       orthogonal_c.astype(int)))

        # We sort them, and pick the longest non-periodic axes as the
        # cholesky axis.
        sorted_non_periodic_axes = sorted(non_periodic_axes,
                                          key=lambda c: gd.N_c[c])
        if self.use_cholesky:
            if len(sorted_non_periodic_axes) > 0:
                cholesky_axes = [sorted_non_periodic_axes[-1]]
                if cholesky_axes[0] in non_orthogonal_axes:
                    msg = ('Cholesky axis cannot be non-orthogonal. '
                           'Do you really want a non-orthogonal non-periodic '
                           'axis? If so, run with use_cholesky=False.')
                    raise NotImplementedError(msg)
                fst_axes = sorted_non_periodic_axes[0:-1]
            else:
                cholesky_axes = []
                fst_axes = []
        else:
            cholesky_axes = []
            fst_axes = sorted_non_periodic_axes
        fft_axes = list(periodic_axes)

        (self.cholesky_axes, self.fst_axes,
         self.fft_axes) = cholesky_axes, fst_axes, fft_axes

        fftfst_axes = self.fft_axes + self.fst_axes
        axes = self.fft_axes + self.fst_axes + self.cholesky_axes
        self.axes = axes

        xp = self.xp
        laplace = Laplace(self.gd, -0.25 / pi, self.nn)
        self.stencil_description = laplace.description

        def _build_inv_lambdas(gd2d_target):
            n_c = tuple(int(x) for x in gd2d_target.n_c)
            if n_c[0] == 0 or n_c[1] == 0 or n_c[2] == 0:
                return xp.empty(n_c, dtype=float)

            fftfst_set = set(fftfst_axes)
            fst_set = set(fst_axes)
            r_c = []
            for axis in range(3):
                if axis in fftfst_set:
                    idx = np.arange(
                        gd2d_target.beg_c[axis],
                        gd2d_target.beg_c[axis] + n_c[axis],
                        dtype=float)
                    scale = 2j * np.pi / gd.N_c[axis]
                    if axis in fst_set:
                        scale *= 0.5
                    r_c.append(np.exp(scale * idx))
                else:
                    r_c.append(np.ones(n_c[axis], dtype=complex))

            axis_1d = [np.zeros(n_c[axis], dtype=complex)
                       for axis in range(3)]
            pair_2d: dict[tuple[int, int], np.ndarray] = {}
            fft_lambdas = None

            for coeff, offset_c in zip(laplace.coef_p, laplace.offset_pc):
                nz = [ax for ax in range(3) if offset_c[ax] != 0]
                if not nz or not set(nz).issubset(fftfst_set):
                    continue
                if len(nz) == 1:
                    ax = nz[0]
                    axis_1d[ax] += coeff * (r_c[ax] ** offset_c[ax] - 1.0)
                elif len(nz) == 2:
                    ax0, ax1 = nz
                    key = (ax0, ax1)
                    acc = pair_2d.get(key)
                    if acc is None:
                        acc = np.zeros((n_c[ax0], n_c[ax1]), dtype=complex)
                        pair_2d[key] = acc
                    p0 = r_c[ax0] ** offset_c[ax0]
                    p1 = r_c[ax1] ** offset_c[ax1]
                    acc += coeff * (p0[:, None] * p1[None, :] - 1.0)
                else:
                    if fft_lambdas is None:
                        fft_lambdas = np.zeros(n_c, dtype=complex)
                    p0 = r_c[0] ** offset_c[0]
                    p1 = r_c[1] ** offset_c[1]
                    p2 = r_c[2] ** offset_c[2]
                    fft_lambdas += coeff * (
                        p0[:, None, None] * p1[None, :, None] *
                        p2[None, None, :] - 1.0)

            base_3d = (axis_1d[0][:, None, None] +
                       axis_1d[1][None, :, None] +
                       axis_1d[2][None, None, :])
            if fft_lambdas is None:
                fft_lambdas = base_3d
            else:
                fft_lambdas += base_3d
            for (ax0, ax1), acc in pair_2d.items():
                if (ax0, ax1) == (0, 1):
                    fft_lambdas += acc[:, :, None]
                elif (ax0, ax1) == (0, 2):
                    fft_lambdas += acc[:, None, :]
                else:
                    fft_lambdas += acc[None, :, :]

            if fft_lambdas.size > 0:
                assert np.linalg.norm(fft_lambdas.imag) < 1e-10
            fft_lambdas_real = fft_lambdas.real
            with np.errstate(divide='ignore'):
                inv = np.where(
                    np.abs(fft_lambdas_real) > 1e-10,
                    1.0 / fft_lambdas_real, 0)
            return xp.asarray(inv)

        assert len(cholesky_axes) == 0

        from gpaw.gpu.mpi import CuPyMPI
        from gpaw.new.c import GPU_AWARE_MPI
        comm = gd.comm
        plan_comm = (
            CuPyMPI(comm)
            if (xp is not np and not GPU_AWARE_MPI and
                not isinstance(comm, CuPyMPI))
            else comm)

        def _make_plan(gd_src, gd_dst):
            n1_cp, r2p1 = get_domains_from_gd(comm, gd_src)
            n2_cp, r2p2 = get_domains_from_gd(comm, gd_dst)
            return RedistributePlan(
                plan_comm, n1_cp, n2_cp, r2p1, r2p2, xp=xp)

        fst_scale = 1.0
        for axis in fst_axes:
            fst_scale *= 0.5 / gd.N_c[axis]

        self._use_pencil = False
        self._use_rfft = True
        self.gd1d = None
        self.gd2d = None
        self.inv_fft_lambdas = None
        self._inv_fft_lambdas_fst = None
        self._plan_to_1d = None
        self._plan_from_1d = None
        self._plan_1d_to_2d = None
        self._plan_2d_to_1d = None
        self._work1d_real = None
        self._work2d_real = None
        self._work1d_r = None
        self._work2d_r = None
        self._dst_scratch = None

        has_fft = len(fft_axes) > 0
        N_r_c = gd.N_c.copy()
        if has_fft:
            N_r_c[axes[0]] = gd.N_c[axes[0]] // 2 + 1

        # Use 3-stage 2D pencil decomposition when P > N_max // 2:
        N_max = int(np.max(gd.N_c))
        if gd.comm.size > max(1, N_max // 2):
            try:
                ps0 = _decompose_2d(gd.N_c, axes[0], gd.comm.size)
                gd_p0 = gd.new_descriptor(
                    parsize_c=ps0, allow_empty_domains=True)
                gd_p0_r = (
                    gd_p0.new_descriptor(N_c=N_r_c, allow_empty_domains=True)
                    if has_fft else gd_p0)
                ps1 = _decompose_2d(N_r_c, axes[1], gd.comm.size)
                gd_p1_r = gd.new_descriptor(
                    N_c=N_r_c, parsize_c=ps1, allow_empty_domains=True)
                ps2 = _decompose_2d(N_r_c, axes[2], gd.comm.size)
                gd_p2_r = gd.new_descriptor(
                    N_c=N_r_c, parsize_c=ps2, allow_empty_domains=True)
            except RuntimeError:
                pass
            else:
                self._use_pencil = True
                self._gd_p0 = gd_p0
                self._gd_p0_r = gd_p0_r
                self._gd_p1_r = gd_p1_r
                self._gd_p2_r = gd_p2_r
                self._plan_to_p0 = _make_plan(gd, gd_p0)
                self._plan_from_p0 = _make_plan(gd_p0, gd)
                self._plan_p0_to_p1 = _make_plan(gd_p0_r, gd_p1_r)
                self._plan_p1_to_p0 = _make_plan(gd_p1_r, gd_p0_r)
                self._plan_p1_to_p2 = _make_plan(gd_p1_r, gd_p2_r)
                self._plan_p2_to_p1 = _make_plan(gd_p2_r, gd_p1_r)
                self._inv_fft_lambdas_p2 = (
                    _build_inv_lambdas(gd_p2_r) * fst_scale)
                self._work_p0 = gd_p0.empty(dtype=float, xp=xp)
                work_dt = complex if has_fft else float
                self._work_p0_r = (
                    gd_p0_r.empty(dtype=complex, xp=xp)
                    if has_fft else self._work_p0)
                self._work_p1_r = gd_p1_r.empty(dtype=work_dt, xp=xp)
                self._work_p2_r = gd_p2_r.empty(dtype=work_dt, xp=xp)

        if not self._use_pencil:
            parsize_c = [1, 1, 1]
            parsize_c[axes[2]] = gd.comm.size
            gd1d = gd.new_descriptor(parsize_c=parsize_c,
                                     allow_empty_domains=True)
            self.gd1d = gd1d

            parsize_c = _decompose_2d(gd.N_c, axes[2], gd.comm.size)
            gd2d = gd.new_descriptor(parsize_c=parsize_c,
                                     allow_empty_domains=True)
            self.gd2d = gd2d
            self.inv_fft_lambdas = _build_inv_lambdas(gd2d)
            self._inv_fft_lambdas_fst = self.inv_fft_lambdas * fst_scale

            self._plan_to_1d = _make_plan(gd, gd1d)
            self._plan_from_1d = _make_plan(gd1d, gd)
            self._plan_1d_to_2d = _make_plan(gd1d, gd2d)
            self._plan_2d_to_1d = _make_plan(gd2d, gd1d)
            self._work1d_real = gd1d.empty(dtype=float, xp=xp)

            if not has_fft:
                self._work2d_real = gd2d.empty(dtype=float, xp=xp)
            else:
                try:
                    parsize_r_c = _decompose_2d(
                        N_r_c, axes[2], gd.comm.size)
                    gd1d_r = gd1d.new_descriptor(N_c=N_r_c,
                                                 allow_empty_domains=True)
                    gd2d_r = gd.new_descriptor(
                        N_c=N_r_c, parsize_c=parsize_r_c,
                        allow_empty_domains=True)
                except RuntimeError:
                    self._use_rfft = False
                    self._work1d_real = None
                    self._work2d_real = None
                else:
                    self._gd1d_r = gd1d_r
                    self._gd2d_r = gd2d_r
                    self._plan_1d_r_to_2d_r = _make_plan(gd1d_r, gd2d_r)
                    self._plan_2d_r_to_1d_r = _make_plan(gd2d_r, gd1d_r)
                    self._inv_fft_lambdas_r = (
                        _build_inv_lambdas(gd2d_r) * fst_scale)
                    self._work1d_r = gd1d_r.empty(dtype=complex, xp=xp)
                    self._work2d_r = gd2d_r.empty(dtype=complex, xp=xp)

        if xp is not np:
            # Preallocate single persistent GPU scratch buffer for DST-I
            # odd-extension and HIP irfft reconstruction:
            max_floats = 0

            def _ext_floats(n_c, axis, is_cplx):
                n_other = 1
                for c in range(3):
                    if c != axis:
                        n_other *= int(n_c[c])
                return ((2 if is_cplx else 1) * 2 *
                        (int(n_c[axis]) + 1) * n_other)

            if self._use_pencil:
                if not pbc_c[axes[0]]:
                    max_floats = max(max_floats, _ext_floats(
                        self._gd_p0.n_c, axes[0], False))
                if not pbc_c[axes[1]]:
                    max_floats = max(max_floats, _ext_floats(
                        self._gd_p1_r.n_c, axes[1], has_fft))
                if not pbc_c[axes[2]]:
                    max_floats = max(max_floats, _ext_floats(
                        self._gd_p2_r.n_c, axes[2], has_fft))
                if has_fft:
                    max_floats = max(
                        max_floats, 2 * int(np.prod(self._gd_p0.n_c)))
            elif self._use_rfft:
                if not has_fft:
                    max_floats = max(
                        max_floats,
                        _ext_floats(gd1d.n_c, axes[0], False),
                        _ext_floats(gd1d.n_c, axes[1], False),
                        _ext_floats(gd2d.n_c, axes[2], False))
                else:
                    if not pbc_c[axes[1]]:
                        max_floats = max(max_floats, _ext_floats(
                            gd1d.n_c, axes[1], False))
                    if not pbc_c[axes[2]]:
                        max_floats = max(max_floats, _ext_floats(
                            self._gd2d_r.n_c, axes[2], True))
                    max_floats = max(
                        max_floats, 2 * int(np.prod(gd1d.n_c)))
            else:
                for ax in fst_axes:
                    n_c_loc = gd1d.n_c if ax in axes[:2] else gd2d.n_c
                    max_floats = max(
                        max_floats, _ext_floats(n_c_loc, ax, True))
            self._dst_scratch = xp.empty(max(1, max_floats), dtype=float)

    def solve_neutral(self, phi_g, rho_g, timer=None):
        if len(self.cholesky_axes) != 0:
            raise NotImplementedError
        if timer is None:
            timer = NullTimer()

        gd = self.gd
        gd1d = self.gd1d
        gd2d = self.gd2d
        axes = self.axes
        xp = self.xp
        fmod = _get_poisson_fft_mod(xp)
        pbc_c = gd.pbc_c

        if self._use_pencil and self._use_rfft:
            rho_in = (rho_g if rho_g.dtype == np.float64
                      else rho_g.astype(np.float64))
            work_p0 = self._work_p0
            with timer('Communicate to P0'):
                self._plan_to_p0.execute(rho_in, work_p0)
            with timer('FFT P0'):
                if pbc_c[axes[0]]:
                    if work_p0.size > 0:
                        work_p0_r = _rfft_1d(work_p0, axes[0], xp, fmod)
                    else:
                        work_p0_r = self._work_p0_r
                else:
                    work_p0_r = _dst1_1d(
                        work_p0, axes[0], xp, fmod, self._dst_scratch)
            with timer('Communicate to P1'):
                work_p1_r = self._work_p1_r
                self._plan_p0_to_p1.execute(work_p0_r, work_p1_r)
            with timer('FFT P1'):
                if pbc_c[axes[1]]:
                    work_p1_r = _cfft_1d(
                        work_p1_r, axes[1], xp, fmod, inverse=False)
                else:
                    work_p1_r = _dst1_1d(
                        work_p1_r, axes[1], xp, fmod, self._dst_scratch)
            with timer('Communicate to P2'):
                work_p2_r = self._work_p2_r
                self._plan_p1_to_p2.execute(work_p1_r, work_p2_r)
            with timer('FFT P2'):
                if pbc_c[axes[2]]:
                    work_p2_r = _cfft_1d(
                        work_p2_r, axes[2], xp, fmod, inverse=False)
                else:
                    work_p2_r = _dst1_1d(
                        work_p2_r, axes[2], xp, fmod, self._dst_scratch)
                work_p2_r *= self._inv_fft_lambdas_p2
                if pbc_c[axes[2]]:
                    work_p2_r = _cfft_1d(
                        work_p2_r, axes[2], xp, fmod, inverse=True)
                else:
                    work_p2_r = _dst1_1d(
                        work_p2_r, axes[2], xp, fmod, self._dst_scratch)
            with timer('Communicate from P2'):
                work_p1_r = self._work_p1_r
                self._plan_p2_to_p1.execute(work_p2_r, work_p1_r)
            with timer('FFT P1'):
                if pbc_c[axes[1]]:
                    work_p1_r = _cfft_1d(
                        work_p1_r, axes[1], xp, fmod, inverse=True)
                else:
                    work_p1_r = _dst1_1d(
                        work_p1_r, axes[1], xp, fmod, self._dst_scratch)
            with timer('Communicate from P1'):
                work_p0_r = self._work_p0_r
                self._plan_p1_to_p0.execute(work_p1_r, work_p0_r)
            with timer('FFT P0'):
                if pbc_c[axes[0]]:
                    if work_p0_r.size > 0:
                        work_p0 = _irfft_1d(
                            work_p0_r, gd.N_c[axes[0]], axes[0], xp, fmod,
                            self._dst_scratch)
                    else:
                        work_p0 = self._work_p0
                else:
                    work_p0 = _dst1_1d(
                        work_p0_r, axes[0], xp, fmod, self._dst_scratch)
            with timer('Communicate from P0'):
                if phi_g.dtype == np.float64:
                    self._plan_from_p0.execute(work_p0, phi_g)
                else:
                    out_64 = gd.empty(dtype=float, xp=xp)
                    self._plan_from_p0.execute(work_p0, out_64)
                    phi_g[:] = out_64.astype(phi_g.dtype)
            return 1

        if (self._use_rfft
                and rho_g.dtype == np.float64 and phi_g.dtype == np.float64):
            work1d = self._work1d_real
            with timer('Communicate to 1D'):
                self._plan_to_1d.execute(rho_g, work1d)

            if len(self.fft_axes) == 0:
                # 0D periodic: stay float64 throughout using DST-I
                with timer('FFT 2D'):
                    if work1d.size > 0:
                        work1d = _dst1_1d(
                            work1d, axes[0], xp, fmod, self._dst_scratch)
                        work1d = _dst1_1d(
                            work1d, axes[1], xp, fmod, self._dst_scratch)
                with timer('Communicate to 2D'):
                    work2d = self._work2d_real
                    self._plan_1d_to_2d.execute(work1d, work2d)
                with timer('FFT 1D'):
                    if work2d.size > 0:
                        work2d = _dst1_1d(
                            work2d, axes[2], xp, fmod, self._dst_scratch)
                        work2d *= self._inv_fft_lambdas_fst
                        work2d = _dst1_1d(
                            work2d, axes[2], xp, fmod, self._dst_scratch)
                with timer('Communicate from 2D'):
                    work1d = self._work1d_real
                    self._plan_2d_to_1d.execute(work2d, work1d)
                with timer('FFT 2D'):
                    if work1d.size > 0:
                        work1d = _dst1_1d(
                            work1d, axes[1], xp, fmod, self._dst_scratch)
                        work1d = _dst1_1d(
                            work1d, axes[0], xp, fmod, self._dst_scratch)
                with timer('Communicate from 1D'):
                    self._plan_from_1d.execute(work1d, phi_g)
                return 1

            # 1D, 2D, or 3D periodic: use rfft along axes[0] (fft_axes[0])
            with timer('FFT 2D'):
                if work1d.size > 0:
                    if not pbc_c[axes[1]]:
                        # 1D periodic: real DST on axes[1] before rfft
                        work1d = _dst1_1d(
                            work1d, axes[1], xp, fmod, self._dst_scratch)
                    work1d_c = _rfft_1d(work1d, axes[0], xp, fmod)
                    if pbc_c[axes[1]]:
                        work1d_c = _cfft_1d(
                            work1d_c, axes[1], xp, fmod, inverse=False)
                else:
                    work1d_c = self._work1d_r
            with timer('Communicate to 2D'):
                work2d_c = self._work2d_r
                self._plan_1d_r_to_2d_r.execute(work1d_c, work2d_c)
            with timer('FFT 1D'):
                if work2d_c.size > 0:
                    if pbc_c[axes[2]]:
                        work2d_c = _cfft_1d(
                            work2d_c, axes[2], xp, fmod, inverse=False)
                    else:
                        work2d_c = _dst1_1d(
                            work2d_c, axes[2], xp, fmod, self._dst_scratch)
                    work2d_c *= self._inv_fft_lambdas_r
                    if pbc_c[axes[2]]:
                        work2d_c = _cfft_1d(
                            work2d_c, axes[2], xp, fmod, inverse=True)
                    else:
                        work2d_c = _dst1_1d(
                            work2d_c, axes[2], xp, fmod, self._dst_scratch)
            with timer('Communicate from 2D'):
                work1d_c = self._work1d_r
                self._plan_2d_r_to_1d_r.execute(work2d_c, work1d_c)
            with timer('FFT 2D'):
                if work1d_c.size > 0:
                    if pbc_c[axes[1]]:
                        work1d_c = _cfft_1d(
                            work1d_c, axes[1], xp, fmod, inverse=True)
                    work1d = _irfft_1d(
                        work1d_c, gd.N_c[axes[0]], axes[0], xp, fmod,
                        self._dst_scratch)
                    if not pbc_c[axes[1]]:
                        work1d = _dst1_1d(
                            work1d, axes[1], xp, fmod, self._dst_scratch)
                else:
                    work1d = self._work1d_real
            with timer('Communicate from 1D'):
                self._plan_from_1d.execute(work1d, phi_g)
            return 1

        with timer('Communicate to 1D'):
            work1d_g = gd1d.empty(dtype=rho_g.dtype, xp=xp)
            self._plan_to_1d.execute(rho_g, work1d_g)
        with timer('FFT 2D'):
            if xp is np:
                work1d_g = transform2(work1d_g, axes=axes[:2],
                                      pbc=gd.pbc_c[axes[:2]])
            else:
                for ax in axes[:2]:
                    if pbc_c[ax]:
                        work1d_in = (
                            work1d_g
                            if np.issubdtype(work1d_g.dtype,
                                             np.complexfloating)
                            else work1d_g.astype(complex))
                        work1d_g = _cfft_1d(
                            work1d_in, ax, xp, fmod, inverse=False)
                    else:
                        work1d_g = _dst1_1d(
                            work1d_g.copy(), ax, xp, fmod, self._dst_scratch)
                        work1d_g *= 0.5
        with timer('Communicate to 2D'):
            work2d_g = gd2d.empty(dtype=work1d_g.dtype, xp=xp)
            self._plan_1d_to_2d.execute(work1d_g, work2d_g)
        with timer('FFT 1D'):
            if xp is np:
                work2d_g = transform(work2d_g, axis=axes[2],
                                     pbc=gd.pbc_c[axes[2]])
            else:
                if pbc_c[axes[2]]:
                    work2d_in = (
                        work2d_g
                        if np.issubdtype(work2d_g.dtype, np.complexfloating)
                        else work2d_g.astype(complex))
                    work2d_g = _cfft_1d(
                        work2d_in, axes[2], xp, fmod, inverse=False)
                else:
                    work2d_g = _dst1_1d(
                        work2d_g.copy(), axes[2], xp, fmod, self._dst_scratch)
                    work2d_g *= 0.5

        # The remaining problem is 0D dimensional, i.e the problem
        # has been fully diagonalized
        work2d_g *= self.inv_fft_lambdas

        with timer('FFT 1D'):
            if xp is np:
                work2d_g = itransform(work2d_g, axis=axes[2],
                                      pbc=gd.pbc_c[axes[2]])
            else:
                if pbc_c[axes[2]]:
                    work2d_g = _cfft_1d(
                        work2d_g, axes[2], xp, fmod, inverse=True)
                else:
                    work2d_g = _dst1_1d(
                        work2d_g, axes[2], xp, fmod, self._dst_scratch)
                    work2d_g *= 1.0 / (work2d_g.shape[axes[2]] + 1)
        with timer('Communicate from 2D'):
            work1d_g = gd1d.empty(dtype=work2d_g.dtype, xp=xp)
            self._plan_2d_to_1d.execute(work2d_g, work1d_g)
        with timer('FFT 2D'):
            if xp is np:
                work1d_g = itransform2(work1d_g, axes=axes[1::-1],
                                       pbc=gd.pbc_c[axes[1::-1]])
            else:
                for ax in axes[1::-1]:
                    if pbc_c[ax]:
                        work1d_g = _cfft_1d(
                            work1d_g, ax, xp, fmod, inverse=True)
                    else:
                        work1d_g = _dst1_1d(
                            work1d_g, ax, xp, fmod, self._dst_scratch)
                        work1d_g *= 1.0 / (work1d_g.shape[ax] + 1)
        with timer('Communicate from 1D'):
            work_g = gd.empty(dtype=work1d_g.dtype, xp=xp)
            self._plan_from_1d.execute(work1d_g, work_g)

        phi_g[:] = work_g.real
        return 1  # Non-iterative method, return 1 iteration

    def todict(self):
        d = super().todict()
        d.update({'name': 'fast', 'nn': self.nn})
        return d

    def estimate_memory(self, mem):
        pass

    def get_description(self):
        lines = [f'{self.__class__.__name__} using',
                 f'    Stencil: {self.stencil_description}',
                 f'    FFT axes: {self.fft_axes}',
                 f'    FST axes: {self.fst_axes}']
        lines.append(BasePoissonSolver.get_description(self))
        return '\n'.join(lines)
