"""Poisson solvers for implicit solvation (a position-dependent dielectric).

For a dipole-corrected version, see Solvation(dipolelayer=...)
and GaussianDerivativeDipole in gpaw.solvation.

In fd mode, new GPAW uses the legacy-style WeightedFDPoissonSolver
from gpaw.old.solvation.poisson through its build() method.
"""
from math import pi
from typing import Any

import numpy as np
from ase.units import Ha

from gpaw import PoissonConvergenceError
from gpaw.core import PWArray, PWDesc, UGDesc
from gpaw.new.poisson import PoissonSolver
from gpaw.new.pw.poisson import PWPoissonSolver
from gpaw.old.solvation.poisson import WeightedFDPoissonSolver
from gpaw.solvation._cg_fft import DistributedBackend, SerialBackend
from gpaw.solvation.dielectric import Dielectric


def SolvationPoissonSolver(pw, grid, dielectric, **kwargs) -> PoissonSolver:
    """Poisson solver for continuum solvent systems. Returns the PW or FD
    version as appropriate; kwargs are passed on to it."""
    if isinstance(pw, PWDesc):
        return PWSolvationPoissonSolver(pw, grid, dielectric, **kwargs)
    else:
        solver = WeightedFDPoissonSolver(**kwargs)
        solver.set_dielectric(dielectric)
        return solver.build(grid, np)


class PWSolvationPoissonSolver(PWPoissonSolver):
    """Poisson solver using conjugate gradient method in reciprocal space.
    """

    def __init__(self,
                 pw: PWDesc,
                 grid: UGDesc,
                 dielectric: Dielectric,
                 rtol: float = 1e-4,
                 energytol: float = 1e-7,
                 reduction: float = 0.1,
                 maxiter: int = 500,
                 distributed: bool = True):
        """Initialize the conjugate gradient Poisson solver.

        Parameters
        ----------
        pw : PWDesc
            Plane wave descriptor
        grid : UGDesc
            Real-space grid on which the dielectric is defined.
        dielectric : Dielectric
            Dielectric object; eps is read from dielectric.eps_gradeps[0]
            whenever dielectric.eps_version has changed since the last
            solve.
        rtol : float
            Relative convergence threshold for the conjugate gradient
            algorithm, on the residual norm |r|/|b|.
        energytol : float
            Tolerance on a rigorous upper bound of the error in the
            electrostatic energy, eV.
        reduction : float
            Required reduction of the preconditioned residual norm
            sqrt(<r|M^-1 r>) from its starting value. On warm starts,
            rtol and energytol can already hold from the previous
            solution. Requiring a reduction makes the remaining error
            proportional to the change in density, so it vanishes as the
            SCF converges.
        maxiter : int
            Maximum number of iterations for the conjugate gradient
            algorithm before raising PoissonConvergenceError.
        distributed : bool
            Run the conjugate gradient on all ranks of pw.comm, with a
            parallel FFT, instead of only rank 0. This is done only when
            pw.comm has more than one rank and it is possible.
        """
        super().__init__(pw=pw, charge=0.)
        self.dielectric = dielectric
        self.grid = grid
        self.pw0 = pw.new(comm=None)  # serial copy
        self.grid0 = grid.new(comm=None)  # serial copy

        self.rtol = rtol
        self.energytol = energytol
        self.maxiter = maxiter
        self.reduction = reduction

        self._warm_cache: np.ndarray | None = None  # for CG initial guesses
        self.eps0_R: Any = None  # for avoiding re-gathering identical arrays
        self.eps_version: int | None = None  # for avoiding array comparisons
        self.rhot0_g: PWArray | None = None  # read by dipole-layer's check

        # self._backend contains either the serial or parallel implementation.
        backend: SerialBackend | DistributedBackend | None = None
        if distributed and self.pw.comm.size > 1:
            try:
                backend = DistributedBackend(self.pw0, self.grid.size_c,
                                             self.pw.comm)
            except NotImplementedError:  # too many ranks, or Nyquist plane
                pass
        if backend is None:
            backend = SerialBackend(self.pw0, self.grid0, self.pw.comm)
        self._backend = backend

    @property
    def distributed(self) -> bool:
        """Whether the CG runs on all ranks (else on rank 0 alone)."""
        return self._backend.distributed

    def __str__(self) -> str:
        txt = ('Conjugate gradient Poisson solver:\n'
               f'  ecut: {self.pw.ecut * Ha}  # eV\n'
               f'  rtol: {self.rtol}\n'
               f'  energytol: {self.energytol}  # eV\n'
               f'  reduction: {self.reduction}\n'
               f'  maxiter: {self.maxiter}\n')
        if self.distributed:
            txt += ('  distributed: parallel FFT over '
                    f'{self.pw.comm.size} ranks\n')
        else:
            txt += '  distributed: no (serial on rank 0)\n'
        return txt

    def solve(self,
              vHt_g: PWArray,
              rhot_g: PWArray,
              x0_g: PWArray | None = None) -> float:
        """Solve the Poisson equation, placing the result in vHt_g.

        By default (when x0_g is None), the conjugate gradient warm-starts
        from the previous solution. For an unrelated solve (namely the dipole-
        layer), supply x0_g as the initial guess of the potential, which
        ignores the local warm cache.
        """
        return self._solve(vHt_g, rhot_g, x0_g)

    def _solve(self,
               vHt_g,
               rhot_g,
               x0_g=None) -> float:
        warmstart = (x0_g is None)
        rhot0_g = rhot_g.gather()
        self._update_eps()
        backend = self._backend

        # The CG's right-hand side, b.
        b = backend.scatter(4 * pi * rhot0_g.data if self.pw.comm.rank == 0
                            else None)
        backend.zero_average(b)  # neutralizing background
        x0: np.ndarray | None
        if warmstart:
            self.rhot0_g = rhot0_g  # updated for dipole-layer region check
            x0 = self._warm_cache
        else:
            x00_g = x0_g.gather()  # None except on rank 0
            x0 = backend.scatter(None if x00_g is None else x00_g.data)

        x: np.ndarray | None = None
        result = None  # will hold convergence information
        if backend.rank_runs_cg:
            x, result = self._pcg(b, x0)
            if warmstart:
                self._warm_cache = x.copy()
        result = backend.share(result)
        if not result['converged']:
            resid_ratio = result['resid_ratio']
            energy_err = result['energy_err']
            unmet = []
            if resid_ratio > self.rtol:
                unmet.append(f'|r|/|b| = {resid_ratio:.3e} > rtol = '
                             f'{self.rtol:.3e}')
            if energy_err > self.energytol:
                unmet.append(f'energy error bound = {energy_err:.3e} eV > '
                             f'energytol = {self.energytol:.3e} eV')
            if result['reduction'] > self.reduction:
                unmet.append(f'residual reduction = '
                             f'{result["reduction"]:.3e} > reduction = '
                             f'{self.reduction:.3e}')
            raise PoissonConvergenceError(
                f'Conjugate gradient did not converge in '
                f'{self.maxiter} iterations: ' + '; '.join(unmet))

        vHt_g.scatter_from(backend.gather(x))  # via rank 0, in GPAW's layout
        # Variational energy: second order in the CG error (see ecorr in _pcg).
        epot = 0.5 * vHt_g.integrate(rhot_g) + result['ecorr']
        return epot

    def _update_eps(self) -> None:
        """Gather eps to rank 0 as self.eps0_R, unless the dielectric's
        eps_version shows that it is unchanged since the last gather."""
        if self.dielectric.eps_version == self.eps_version:
            return
        eps_R = self.grid.from_data(self.dielectric.eps_gradeps[0])
        self.eps0_R = eps_R.gather()
        self._backend.set_eps(
            None if self.eps0_R is None else self.eps0_R.data)
        self.eps_version = self.dielectric.eps_version

    def _pcg(self, b_G, x0=None):
        """Preconditioned conjugate gradient in reciprocal space.

        Uses the backend's inner product (equal to PWArray.integrate). The
        generalized Poisson operator is self-adjoint and positive definite,
        consistent with conjugate gradient's requirements.

        Parameters
        ----------
        b_G : ndarray
            Right-hand side coefficients.
        x0 : ndarray, optional
            Initial guess (warm start). None means start from zero.

        Notes
        -----
        Converges when |r|/|b| <= rtol, an upper bound on the energy error
        is <= energytol, and the preconditioned residual has dropped by the
        factor reduction since the start of the solve.

        Returns
        -------
        x_G, result : ndarray, dict
            result has 'converged', 'niter' and, if converged, 'ecorr'
            (<r|x>/8pi, Ha); if not, the diagnostics 'resid_ratio',
            'energy_err' (eV) and 'reduction' for the error message.
        """
        backend = self._backend
        operator = backend.operator
        inner_product = backend.inner
        Minv_g = backend.Minv  # pre-conditioner

        def norm(a_G):
            return np.sqrt(inner_product(a_G, a_G))

        def precondition(r_G):
            """Pre-conditioned residual z and rz = <r|z>."""
            z_G = Minv_g * r_G
            return z_G, inner_product(r_G, z_G)

        def is_converged(r_G, rz):
            """Checks residual, energy-error bound and reduction."""
            if rz > self.reduction**2 * rz0:  # sqrt(rz / rz0) <= reduction
                return False
            if norm(r_G) > threshold:  # |r|/|b| <= rtol
                return False
            # Energy error <r|A^-1 r>/8pi <= rz/8pi, as eps >= 1 gives A >= M.
            return rz / (8 * pi) * Ha <= self.energytol

        def ecorr(r_G, x_G):
            """Turns <b|x>/8pi into the variational energy, whose error is
            second order in r."""
            return inner_product(r_G, x_G) / (8 * pi)

        threshold = self.rtol * norm(b_G)

        if x0 is None:
            x_G = np.zeros_like(b_G)
            r_G = b_G.copy()
        else:
            x_G = np.array(x0, copy=True)
            r_G = b_G - operator(x_G)

        # The main PCG loop.
        niter = 0
        z_G, rz = precondition(r_G)
        rz0 = rz
        converged = is_converged(r_G, rz)
        p_G = z_G
        while not converged and niter < self.maxiter:
            niter += 1
            Ap_G = operator(p_G)
            alpha = rz / inner_product(p_G, Ap_G)  # step size
            x_G = x_G + alpha * p_G  # potential
            r_G = r_G - alpha * Ap_G  # residual
            z_G, rz_new = precondition(r_G)
            if is_converged(r_G, rz_new):
                # r_G can have some drift in it; calculate fresh to be sure.
                r_G = b_G - operator(x_G)  # residual
                z_G, rz_new = precondition(r_G)
                converged = is_converged(r_G, rz_new)
            beta = rz_new / rz  # blending coefficient
            p_G = z_G + beta * p_G  # search direction
            rz = rz_new

        backend.zero_average(x_G)  # the average potential is arbitrary

        if not converged:
            # Only the CG-updated residual was checked. Check with the true
            # residual before failing.
            r_G = b_G - operator(x_G)
            z_G, rz = precondition(r_G)
            converged = is_converged(r_G, rz)

        if converged:
            return x_G, {'converged': True, 'niter': niter,
                         'ecorr': ecorr(r_G, x_G)}

        # Give failure diagnostics.
        bn = norm(b_G)
        rn = norm(r_G)
        resid_ratio = rn / bn if bn else rn
        energy_err = rz / (8 * pi) * Ha
        reduction = np.sqrt(rz / rz0) if rz0 else 0.0
        return x_G, {'converged': False, 'niter': niter,
                     'resid_ratio': resid_ratio, 'energy_err': energy_err,
                     'reduction': reduction}
