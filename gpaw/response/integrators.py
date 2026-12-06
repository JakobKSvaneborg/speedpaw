from abc import ABC, abstractmethod
from functools import cached_property

import numpy as np
from scipy.linalg.blas import zher
from scipy.spatial import Delaunay

import gpaw.cgpaw as cgpaw
from gpaw.response import timer
from gpaw.response.pw_parallelization import Blocks1D
from gpaw.utilities.blas import mmm, rk
from gpaw.utilities.progressbar import ProgressBar


class Integrand(ABC):
    @abstractmethod
    def matrix_element(self, point):
        """Return matrix element at point."""

    @abstractmethod
    def eigenvalues(self, point):
        """Return eigenvalue at point."""


def czher(alpha: float, x, A) -> None:
    """Hermetian rank-1 update of upper half of A.

    A += alpha * np.outer(x.conj(), x)

    """
    AT = A.T
    out = zher(alpha, x, 1, 1, 0, len(x), AT, 1)
    assert out is AT


class Integrator:
    def __init__(self, cell_cv, context, blockcomm, kncomm):
        """Baseclass for Brillouin zone integration and band summation.

        Simple class to calculate integrals over Brilloun zones
        and summation of bands.

        context: ResponseContext
        """
        self.vol = abs(np.linalg.det(cell_cv))
        self.context = context
        self.blockcomm = blockcomm
        self.kncomm = kncomm

    def mydomain(self, domain):
        from gpaw.response.pw_parallelization import Blocks1D

        # This function does the same as distribute_domain
        # but on a flat list and without all the fluff.
        #
        # In progress: Getting rid of distribute_domain(),
        blocks = Blocks1D(self.kncomm, len(domain))
        return [domain[i] for i in range(blocks.a, blocks.b)]

    def integrate(self, **kwargs):
        raise NotImplementedError


class PointIntegrator(Integrator):
    """Integrate brillouin zone using a broadening technique.

    The broadening technique consists of smearing out the
    delta functions appearing in many integrals by some factor
    eta. In this code we use Lorentzians."""

    def integrate(self, *, task, wd, domain, integrand, out_wxx):
        """Integrate a response function over bands and kpoints."""

        self.context.print('Integral kind:', task.kind)

        mydomain = self.mydomain(domain)

        prefactor = (2 * np.pi)**3 / self.vol / domain.nkpts
        out_wxx /= prefactor * self.kncomm.size

        # Sum kpoints
        # Calculate integrations weight
        pb = ProgressBar(self.context.fd)
        try:
            for _, point in pb.enumerate(mydomain):
                n_MG = integrand.matrix_element(point)
                if n_MG is None:
                    continue
                deps_M = integrand.eigenvalues(point)

                task.accumulate(wd, n_MG, deps_M, out_wxx)
            task.finish(wd, out_wxx)
        except Exception:
            if hasattr(task, '_reset_buf'):
                task._reset_buf()
            raise

        # We have divided the broadcasted sum from previous update by
        # kncomm.size, and thus here is will be back to its original value.
        # This is to prevent allocating an extra large array.
        self.kncomm.sum(out_wxx)

        if self.blockcomm.size == 1 and task.symmetrizable_unless_blocked:
            # Fill in upper/lower triangle also:
            nx = out_wxx.shape[1]
            il = np.tril_indices(nx, -1)
            iu = il[::-1]

            for out_xx in out_wxx:
                out_xx[iu] = out_xx[il].conj()

        out_wxx *= prefactor


class IntegralTask(ABC):
    # Unique string for each kind of integral:
    kind = '(unset)'

    # Some integrals kinds like to calculate upper or lower half of the output
    # when nblocks==1.  In that case, this boolean signifies to the
    # integrator that the output array should be symmetrized.
    #
    # Actually: We don't gain anything much by doing this boolean
    # more systematically, since it's just Hermitian and Hilbert that need
    # it, and then one of the Tetrahedron types which is not compatible
    # anyway.  We should probably not do this.
    symmetrizable_unless_blocked = False

    @abstractmethod
    def run(self, wd, n_mG, deps_m, out_wxx):
        """Add contribution from one point to out_wxx."""

    def accumulate(self, wd, n_mG, deps_m, out_wxx):
        """Accumulate one batch into out_wxx (may buffer until finish())."""
        self.run(wd, n_mG, deps_m, out_wxx)

    def finish(self, wd, out_wxx):
        """Flush any buffered contributions into out_wxx."""


class GenericUpdate(IntegralTask):
    kind = 'response function'
    symmetrizable_unless_blocked = False

    def __init__(self, eta, blockcomm, eshift=None):
        self.eta = eta
        self.blockcomm = blockcomm
        self.eshift = eshift or 0.0

    # @timer('CHI_0 update')
    def run(self, wd, n_mG, deps_m, chi0_wGG):
        """Update chi."""
        if len(deps_m) == 0:
            return
        if self.eshift:
            deps_m += self.eshift * np.sign(deps_m)
        deps1_m = deps_m + 1j * self.eta
        deps2_m = deps_m - 1j * self.eta

        blocks1d = Blocks1D(self.blockcomm, chi0_wGG.shape[2])
        nc_mG = np.ascontiguousarray(n_mG.conj())
        n_sub = np.ascontiguousarray(
            n_mG[:, blocks1d.myslice]
            if blocks1d.blockcomm.size > 1 else n_mG)
        nx_mG = np.empty_like(n_sub)
        for omega, chi0_GG in zip(wd.omega_w, chi0_wGG):
            x_m = (1 / (omega + deps1_m) - 1 / (omega - deps2_m))
            np.multiply(n_sub, x_m[:, np.newaxis], out=nx_mG)
            mmm(1.0, nx_mG, 'T', nc_mG, 'N', 1.0, chi0_GG)


class Hermitian(IntegralTask):
    kind = 'hermitian response function'
    symmetrizable_unless_blocked = True

    def __init__(self, blockcomm, eshift=None):
        self.blockcomm = blockcomm
        self.eshift = eshift or 0.0

    # @timer('CHI_0 hermetian update')
    def run(self, wd, n_mG, deps_m, chi0_wGG):
        """If eta=0 use hermitian update."""
        if len(deps_m) == 0:
            return
        if self.eshift:
            deps_m += self.eshift * np.sign(deps_m)

        blocks1d = Blocks1D(self.blockcomm, chi0_wGG.shape[2])
        nc_mG = np.ascontiguousarray(n_mG.conj())
        deps2_m = deps_m**2
        abs2deps_m = 2.0 * np.abs(deps_m)
        if blocks1d.blockcomm.size == 1:
            nx_mG = np.empty_like(nc_mG)
            for w, omega in enumerate(wd.omega_w):
                x_m = np.sqrt(abs2deps_m / (omega.imag**2 + deps2_m))
                np.multiply(nc_mG, x_m[:, np.newaxis], out=nx_mG)
                rk(-1.0, nx_mG, 1.0, chi0_wGG[w], 'n')
        else:
            n_sub = np.ascontiguousarray(n_mG[:, blocks1d.myslice])
            nx_mG = np.empty_like(n_sub)
            for w, omega in enumerate(wd.omega_w):
                x_m = abs2deps_m / (omega.imag**2 + deps2_m)
                np.multiply(n_sub, x_m[:, np.newaxis], out=nx_mG)
                mmm(-1.0, nx_mG, 'T', nc_mG, 'N', 1.0, chi0_wGG[w])


class Hilbert(IntegralTask):
    kind = 'spectral function'
    symmetrizable_unless_blocked = True

    def __init__(self, blockcomm, eshift=None):
        self.blockcomm = blockcomm
        self.eshift = eshift or 0.0
        self._buf_n: list[np.ndarray] = []
        self._buf_o: list[np.ndarray] = []
        self._buf_w: list[np.ndarray] = []
        self._buf_bytes = 0
        self._max_buf_bytes = 32 * 1024 * 1024
        self._buf_target: tuple[object, object] | None = None

    def _reset_buf(self) -> None:
        self._buf_n.clear()
        self._buf_o.clear()
        self._buf_w.clear()
        self._buf_bytes = 0
        self._buf_target = None

    def accumulate(self, wd, n_mG, deps_m, chi0_wGG):
        if len(deps_m) == 0:
            return
        if self._buf_target is not None and (
                self._buf_target[0] is not wd or
                self._buf_target[1] is not chi0_wGG):
            self.finish(self._buf_target[0], self._buf_target[1])
        if self.eshift:
            deps_eff = deps_m + self.eshift * np.sign(deps_m)
        else:
            deps_eff = deps_m
        o_m = np.abs(deps_eff)
        w_m = wd.get_floor_index(o_m)

        valid = (w_m >= 0) & (w_m + 1 < wd.wmax)
        if not np.any(valid):
            return
        if not np.all(valid):
            o_m = o_m[valid]
            w_m = w_m[valid]
            n_sub = np.ascontiguousarray(n_mG[valid])
        else:
            n_sub = np.array(n_mG, copy=True)

        self._buf_target = (wd, chi0_wGG)
        self._buf_n.append(n_sub)
        self._buf_o.append(o_m)
        self._buf_w.append(w_m)
        self._buf_bytes += n_sub.nbytes
        if self._buf_bytes >= self._max_buf_bytes:
            self.finish(wd, chi0_wGG)

    def finish(self, wd, chi0_wGG):
        if not self._buf_n:
            self._buf_target = None
            return
        if len(self._buf_n) == 1:
            n_all = self._buf_n[0]
            o_all = self._buf_o[0]
            w_all = self._buf_w[0]
        else:
            n_all = np.concatenate(self._buf_n, axis=0)
            o_all = np.concatenate(self._buf_o, axis=0)
            w_all = np.concatenate(self._buf_w, axis=0)
        self._reset_buf()
        self._run_prepared(wd, n_all, o_all, w_all, chi0_wGG)

    # @timer('CHI_0 spectral function update (new)')
    def run(self, wd, n_mG, deps_m, chi0_wGG):
        """Update spectral function.

        Updates spectral function A_wGG and saves it to chi0_wGG for
        later hilbert-transform."""
        if len(deps_m) == 0:
            return
        if self.eshift:
            deps_m += self.eshift * np.sign(deps_m)
        o_m = abs(deps_m)
        w_m = wd.get_floor_index(o_m)

        valid = (w_m >= 0) & (w_m + 1 < wd.wmax)
        if not np.any(valid):
            return
        if not np.all(valid):
            o_m = o_m[valid]
            w_m = w_m[valid]
            n_mG = n_mG[valid]
        self._run_prepared(wd, n_mG, o_m, w_m, chi0_wGG)

    def _run_prepared(self, wd, n_mG, o_m, w_m, chi0_wGG):
        blocks1d = Blocks1D(self.blockcomm, chi0_wGG.shape[2])
        if blocks1d.nlocal == 0 or blocks1d.N == 0:
            return

        # Sort transitions by frequency bin so each grid point wg receives a
        # single contiguous BLAS-3 update combining bins (wg - 1) and wg.
        argsw_m = np.argsort(w_m, kind='mergesort')
        sortedo_m = o_m[argsw_m]
        sortedw_m = w_m[argsw_m]
        sortedn_mG = np.ascontiguousarray(n_mG[argsw_m])

        o1_all = wd.omega_w[sortedw_m]
        o2_all = wd.omega_w[sortedw_m + 1]
        p_all = np.abs(1.0 / (o2_all - o1_all)**2)
        p1_all = p_all * (o2_all - sortedo_m)
        p2_all = p_all * (sortedo_m - o1_all)

        unique_w, starts, counts = np.unique(
            sortedw_m, return_index=True, return_counts=True)
        ranges = {int(w): (int(st), int(st + cnt))
                  for w, st, cnt in zip(unique_w, starts, counts)}
        active_wg = sorted({int(w) for w in unique_w}
                           | {int(w) + 1 for w in unique_w})

        sortednc_mG = np.conj(sortedn_mG)
        max_k = 0
        for wg in active_wg:
            c_prev = (ranges[wg - 1][1] - ranges[wg - 1][0]
                      if (wg - 1) in ranges else 0)
            c_curr = (ranges[wg][1] - ranges[wg][0]
                      if wg in ranges else 0)
            if c_prev + c_curr > max_k:
                max_k = c_prev + c_curr

        w_buf = np.empty(max_k, dtype=float)
        if blocks1d.blockcomm.size > 1:
            sortedn_sub = np.ascontiguousarray(sortedn_mG[:, blocks1d.myslice])
            nx_buf = np.empty((max_k, blocks1d.nlocal), dtype=complex)
            for wg in active_wg:
                has_prev = (wg - 1) in ranges
                has_curr = wg in ranges
                if has_prev and has_curr:
                    p0, p1 = ranges[wg - 1]
                    _, p2 = ranges[wg]
                elif has_prev:
                    p0, p1 = ranges[wg - 1]
                    p2 = p1
                else:
                    p0, p2 = ranges[wg]
                    p1 = p0
                k = p2 - p0
                w_vec = w_buf[:k]
                if p1 > p0:
                    w_vec[:p1 - p0] = p2_all[p0:p1]
                if p2 > p1:
                    w_vec[p1 - p0:] = p1_all[p1:p2]
                nx = nx_buf[:k]
                np.multiply(
                    sortedn_sub[p0:p2], w_vec[:, np.newaxis], out=nx)
                mmm(1.0, nx, 'T', sortednc_mG[p0:p2], 'N', 1.0, chi0_wGG[wg])
        else:
            nx_buf = np.empty((max_k, blocks1d.N), dtype=complex)
            for wg in active_wg:
                has_prev = (wg - 1) in ranges
                has_curr = wg in ranges
                if has_prev and has_curr:
                    p0, p1 = ranges[wg - 1]
                    _, p2 = ranges[wg]
                elif has_prev:
                    p0, p1 = ranges[wg - 1]
                    p2 = p1
                else:
                    p0, p2 = ranges[wg]
                    p1 = p0
                k = p2 - p0
                w_vec = w_buf[:k]
                if p1 > p0:
                    w_vec[:p1 - p0] = p2_all[p0:p1]
                if p2 > p1:
                    w_vec[p1 - p0:] = p1_all[p1:p2]
                nx = nx_buf[:k]
                if np.all(w_vec >= 0.0):
                    np.multiply(
                        sortednc_mG[p0:p2],
                        np.sqrt(w_vec)[:, np.newaxis],
                        out=nx)
                    rk(1.0, nx, 1.0, chi0_wGG[wg], 'n')
                else:
                    np.multiply(
                        sortedn_mG[p0:p2], w_vec[:, np.newaxis], out=nx)
                    mmm(1.0, nx, 'T', sortednc_mG[p0:p2], 'N',
                        1.0, chi0_wGG[wg])


class Intraband(IntegralTask):
    kind = 'intraband'
    symmetrizable_unless_blocked = False

    # @timer('CHI_0 intraband update')
    def run(self, wd, vel_mv, deps_M, chi0_wvv):
        """Add intraband contributions"""
        # Intraband is a little bit special, we use neither wd nor deps_M

        for vel_v in vel_mv:
            x_vv = np.outer(vel_v, vel_v)
            chi0_wvv[0] += x_vv


class OpticalLimit(IntegralTask):
    kind = 'response function wings'
    symmetrizable_unless_blocked = False

    def __init__(self, eta, eshift=None):
        self.eta = eta
        self.eshift = eshift or 0.0

    # @timer('CHI_0 optical limit update')
    def run(self, wd, n_mG, deps_m, chi0_wxvG):
        """Optical limit update of chi."""
        if len(deps_m) == 0:
            return
        if self.eshift:
            deps_m += self.eshift * np.sign(deps_m)

        deps1_m = deps_m + 1j * self.eta
        deps2_m = deps_m - 1j * self.eta
        nc_mG = n_mG.conj()
        n_vT = np.ascontiguousarray(n_mG[:, :3].T)
        nc_vT = n_vT.conj()
        for w, omega in enumerate(wd.omega_w):
            x_m = (1 / (omega + deps1_m) - 1 / (omega - deps2_m))
            chi0_wxvG[w, 0] += (x_m * n_vT) @ nc_mG
            chi0_wxvG[w, 1] += (x_m * nc_vT) @ n_mG


class HermitianOpticalLimit(IntegralTask):
    kind = 'hermitian response function wings'
    symmetrizable_unless_blocked = False

    def __init__(self, eshift=None):
        self.eshift = eshift or 0.0

    # @timer('CHI_0 hermitian optical limit update')
    def run(self, wd, n_mG, deps_m, chi0_wxvG):
        """Optical limit update of hermitian chi."""
        if len(deps_m) == 0:
            return
        if self.eshift:
            deps_m += self.eshift * np.sign(deps_m)
        nc_mG = n_mG.conj()
        n_vT = np.ascontiguousarray(n_mG[:, :3].T)
        deps2_m = deps_m**2
        abs2deps_m = 2.0 * np.abs(deps_m)
        for w, omega in enumerate(wd.omega_w):
            x_m = -(abs2deps_m / (omega.imag**2 + deps2_m))
            tmp_vG = (x_m * n_vT) @ nc_mG
            chi0_wxvG[w, 0] += tmp_vG
            chi0_wxvG[w, 1] += tmp_vG.conj()


class HilbertOpticalLimit(IntegralTask):
    kind = 'spectral function wings'
    symmetrizable_unless_blocked = False

    def __init__(self, eshift=None):
        self.eshift = eshift or 0.0
        self._buf_n: list[np.ndarray] = []
        self._buf_w: list[np.ndarray] = []
        self._buf_p1: list[np.ndarray] = []
        self._buf_p2: list[np.ndarray] = []
        self._buf_bytes = 0
        self._max_buf_bytes = 32 * 1024 * 1024
        self._buf_target: tuple[object, object] | None = None

    def _reset_buf(self) -> None:
        self._buf_n.clear()
        self._buf_w.clear()
        self._buf_p1.clear()
        self._buf_p2.clear()
        self._buf_bytes = 0
        self._buf_target = None

    def _prepare(self, wd, n_mG, deps_m, *, copy_n: bool):
        if len(deps_m) == 0:
            return None
        if self.eshift:
            deps_eff = deps_m + self.eshift * np.sign(deps_m)
        else:
            deps_eff = deps_m
        o_m = np.abs(deps_eff)
        w_m = wd.get_floor_index(o_m)
        valid = (w_m >= 0) & (w_m + 1 < wd.wmax)
        if not np.any(valid):
            return None
        if not np.all(valid):
            o_m = o_m[valid]
            w_m = w_m[valid]
            n_mG = n_mG[valid]
            copied = True
        else:
            copied = False

        o1_m = wd.omega_w[w_m]
        o2_m = wd.omega_w[w_m + 1]
        in_range = o_m <= o2_m
        if not np.all(in_range):
            o_m = o_m[in_range]
            w_m = w_m[in_range]
            n_mG = n_mG[in_range]
            o1_m = o1_m[in_range]
            o2_m = o2_m[in_range]
            copied = True
        if len(w_m) == 0:
            return None
        assert np.all(o1_m <= o_m)

        p_m = 1.0 / (o2_m - o1_m)**2
        p1_m = p_m * (o2_m - o_m)
        p2_m = p_m * (o_m - o1_m)
        if copy_n and not copied:
            n_mG = np.array(n_mG, copy=True)
        return n_mG, w_m, p1_m, p2_m

    def accumulate(self, wd, n_mG, deps_m, chi0_wxvG):
        if self._buf_target is not None and (
                self._buf_target[0] is not wd or
                self._buf_target[1] is not chi0_wxvG):
            self.finish(self._buf_target[0], self._buf_target[1])
        prep = self._prepare(wd, n_mG, deps_m, copy_n=True)
        if prep is None:
            return
        n_sub, w_m, p1_m, p2_m = prep
        self._buf_target = (wd, chi0_wxvG)
        self._buf_n.append(n_sub)
        self._buf_w.append(w_m)
        self._buf_p1.append(p1_m)
        self._buf_p2.append(p2_m)
        self._buf_bytes += n_sub.nbytes
        if self._buf_bytes >= self._max_buf_bytes:
            self.finish(wd, chi0_wxvG)

    def finish(self, wd, chi0_wxvG):
        if not self._buf_n:
            self._buf_target = None
            return
        if len(self._buf_n) == 1:
            n_all = self._buf_n[0]
            w_all = self._buf_w[0]
            p1_all = self._buf_p1[0]
            p2_all = self._buf_p2[0]
        else:
            n_all = np.concatenate(self._buf_n, axis=0)
            w_all = np.concatenate(self._buf_w, axis=0)
            p1_all = np.concatenate(self._buf_p1, axis=0)
            p2_all = np.concatenate(self._buf_p2, axis=0)
        self._reset_buf()
        self._run_prepared(n_all, w_all, p1_all, p2_all, chi0_wxvG)

    # @timer('CHI_0 optical limit hilbert-update')
    def run(self, wd, n_mG, deps_m, chi0_wxvG):
        """Optical limit update of chi-head and -wings."""
        if self.eshift:
            deps_m += self.eshift * np.sign(deps_m)
        if len(deps_m) == 0:
            return
        o_m = np.abs(deps_m)
        w_m = wd.get_floor_index(o_m)
        valid = (w_m >= 0) & (w_m + 1 < wd.wmax)
        if not np.any(valid):
            return
        o_m = o_m[valid]
        w_m = w_m[valid]
        n_mG = n_mG[valid]

        o1_m = wd.omega_w[w_m]
        o2_m = wd.omega_w[w_m + 1]
        in_range = o_m <= o2_m
        if not np.all(in_range):
            o_m = o_m[in_range]
            w_m = w_m[in_range]
            n_mG = n_mG[in_range]
            o1_m = o1_m[in_range]
            o2_m = o2_m[in_range]
        if len(w_m) == 0:
            return
        assert np.all(o1_m <= o_m)

        p_m = 1.0 / (o2_m - o1_m)**2
        p1_m = p_m * (o2_m - o_m)
        p2_m = p_m * (o_m - o1_m)
        self._run_prepared(n_mG, w_m, p1_m, p2_m, chi0_wxvG)

    def _run_prepared(self, n_mG, w_m, p1_m, p2_m, chi0_wxvG):
        order = np.argsort(w_m, kind='mergesort')
        sorted_w = w_m[order]
        sorted_n = np.ascontiguousarray(n_mG[order])
        sorted_nc = np.conj(sorted_n)
        sorted_v = sorted_n[:, :3]
        sorted_p1 = p1_m[order]
        sorted_p2 = p2_m[order]

        unique_w, starts, counts = np.unique(
            sorted_w, return_index=True, return_counts=True)
        ranges = {int(w): (int(st), int(st + cnt))
                  for w, st, cnt in zip(unique_w, starts, counts)}
        active_wg = sorted({int(w) for w in unique_w}
                           | {int(w) + 1 for w in unique_w})

        for wg in active_wg:
            has_prev = (wg - 1) in ranges
            has_curr = wg in ranges
            if has_prev and has_curr:
                p0, p1 = ranges[wg - 1]
                _, p2 = ranges[wg]
                w_vec = np.concatenate((sorted_p2[p0:p1], sorted_p1[p1:p2]))
            elif has_prev:
                p0, p2 = ranges[wg - 1]
                w_vec = sorted_p2[p0:p2]
            else:
                p0, p2 = ranges[wg]
                w_vec = sorted_p1[p0:p2]
            x_vG = (w_vec[:, np.newaxis] * sorted_v[p0:p2]).T @ sorted_nc[
                p0:p2]
            chi0_wxvG[wg, 0] += x_vG
            chi0_wxvG[wg, 1] += x_vG.conj()


class Point:
    def __init__(self, kpt_c, K, spin):
        self.kpt_c = kpt_c
        self.K = K
        self.spin = spin


class Domain:
    def __init__(self, kpts_kc, spins):
        self.kpts_kc = kpts_kc
        self.spins = spins

    @property
    def nkpts(self):
        return len(self.kpts_kc)

    @property
    def nspins(self):
        return len(self.spins)

    def __len__(self):
        return self.nkpts * self.nspins

    def __getitem__(self, num) -> Point:
        K = num // self.nspins
        return Point(self.kpts_kc[K], K,
                     self.spins[num % self.nspins])

    def tesselation(self):
        tesselation = KPointTesselation(self.kpts_kc)
        tesselated_domains = Domain(tesselation.bzk_kc, self.spins)
        return tesselation, tesselated_domains


def _try_kuhn_decomposition(kpts: np.ndarray):
    """Detect a regular 3D parallelepiped grid and return (simplices, vol).

    Uses ``gpaw.tetrahedron.triangulate_submesh`` on the recovered grid basis
    so non-orthorhombic cells obey the Delaunay shortest-diagonal criterion.
    Returns ``None`` for irregular/symmetry-reduced meshes so caller falls
    back to Qhull ``Delaunay``.
    """
    from gpaw.tetrahedron import triangulate_submesh

    kpts = np.asarray(kpts, dtype=float)
    if kpts.ndim != 2 or kpts.shape[1] != 3 or len(kpts) < 8:
        return None
    nk = len(kpts)

    p_center = kpts.mean(axis=0)
    ref_idx = int(np.argmin(np.sum((kpts - p_center)**2, axis=1)))
    diffs = kpts - kpts[ref_idx]
    dists2 = np.sum(diffs**2, axis=1)
    nz = np.flatnonzero(dists2 > 1e-16)
    if len(nz) < 3:
        return None

    v0 = diffs[nz[int(np.argmin(dists2[nz]))]]
    v0_norm2 = float(np.dot(v0, v0))

    cross0 = np.sum(np.cross(diffs, v0)**2, axis=1)
    cand1_idx = np.flatnonzero(cross0 > 1e-12 * dists2 * v0_norm2)
    if len(cand1_idx) == 0:
        return None
    cand1_idx = cand1_idx[np.argsort(dists2[cand1_idx])[:6]]

    def _check_basis(V_mat):
        det = float(np.linalg.det(V_mat))
        if abs(det) <= 1e-12:
            return None
        coords = diffs @ np.linalg.inv(V_mat)
        icoords = np.round(coords).astype(int)
        if not np.allclose(coords, icoords, atol=1e-6):
            return None
        icoords -= icoords.min(axis=0)
        N_c = icoords.max(axis=0) + 1
        if np.any(N_c < 2):
            return None
        if int(np.prod(N_c)) != nk:
            # Recover true parallelepiped edge when the nearest layer-1 point
            # differs from the periodic grid vector by an in-plane shift.
            m0 = icoords[:, 2] == 0
            m1 = icoords[:, 2] == 1
            if np.any(m0) and np.any(m1):
                s0 = int(icoords[m1, 0].min() - icoords[m0, 0].min())
                s1 = int(icoords[m1, 1].min() - icoords[m0, 1].min())
                if s0 != 0 or s1 != 0:
                    V_mat = np.array([
                        V_mat[0], V_mat[1],
                        V_mat[2] + s0 * V_mat[0] + s1 * V_mat[1]])
                    coords = diffs @ np.linalg.inv(V_mat)
                    icoords = np.round(coords).astype(int)
                    if not np.allclose(coords, icoords, atol=1e-6):
                        return None
                    icoords -= icoords.min(axis=0)
                    N_c = icoords.max(axis=0) + 1
                    if np.any(N_c < 2) or int(np.prod(N_c)) != nk:
                        return None
                else:
                    return None
            else:
                return None
        flat = (
            (icoords[:, 0] * N_c[1] + icoords[:, 1]) * N_c[2] + icoords[:, 2])
        grid_to_k = np.full(nk, -1, dtype=np.int32)
        grid_to_k[flat] = np.arange(nk, dtype=np.int32)
        if np.any(grid_to_k < 0):
            return None
        return (grid_to_k.reshape(tuple(int(n) for n in N_c)),
                abs(det) / 6.0, V_mat)

    for i1 in cand1_idx:
        v1 = diffs[i1]
        n_plane = np.cross(v0, v1)
        n_norm2 = float(np.dot(n_plane, n_plane))
        proj = np.abs(diffs @ n_plane)
        nz2 = np.flatnonzero(proj**2 > 1e-12 * dists2 * n_norm2)
        if len(nz2) == 0:
            continue
        min_proj = float(np.min(proj[nz2]))
        layer1 = nz2[proj[nz2] <= min_proj * 1.05]
        cand2_idx = layer1[np.argsort(dists2[layer1])[:6]]
        for v1_try in (v1, v1 - v0, v1 + v0):
            for i2 in cand2_idx:
                v2 = diffs[i2]
                res = _check_basis(np.array([v0, v1_try, v2]))
                if res is not None:
                    grid_to_k, vol, V_mat = res
                    try:
                        sub_corners = triangulate_submesh(
                            V_mat).astype(np.int32)
                    except AssertionError:
                        return None
                    N0, N1, N2 = grid_to_k.shape
                    g0, g1, g2 = np.meshgrid(
                        np.arange(N0 - 1, dtype=np.int32),
                        np.arange(N1 - 1, dtype=np.int32),
                        np.arange(N2 - 1, dtype=np.int32),
                        indexing='ij')
                    base = np.stack(
                        [g0.ravel(), g1.ravel(), g2.ravel()], axis=1)
                    pts = (base[:, np.newaxis, np.newaxis, :]
                           + sub_corners[np.newaxis, :, :, :])
                    simplices = grid_to_k[
                        pts[..., 0], pts[..., 1], pts[..., 2]].reshape(-1, 4)
                    return simplices, vol
    return None


def tetrahedron_weights_batch(local_K: int,
                              local_simplices: np.ndarray,
                              vol_s: np.ndarray,
                              teteps_act: np.ndarray,
                              omegas: np.ndarray) -> np.ndarray:
    """Vectorized Bloechl tetrahedron weights for active transitions.

    Computes ``W_wM`` of shape ``(len(omegas), len(teteps_act))`` using only
    the neighbor-kpoint slice ``teteps_act``, matching
    ``cgpaw.tetrahedron_weight`` to machine precision.
    """
    M_act = len(teteps_act)
    nw = len(omegas)
    W_wM = np.zeros((nw, M_act), dtype=float)
    if M_act == 0 or nw == 0 or len(local_simplices) == 0:
        return W_wM

    n_s = len(local_simplices)
    et_ms4 = teteps_act[:, local_simplices].copy()
    ek_m = teteps_act[:, local_K]
    relk_ms = (et_ms4 < ek_m[:, np.newaxis, np.newaxis]).sum(axis=2)
    et_ms4.sort(axis=2)

    et0 = et_ms4[..., 0].ravel()
    et1 = et_ms4[..., 1].ravel()
    et2 = et_ms4[..., 2].ravel()
    et3 = et_ms4[..., 3].ravel()
    relk = relk_ms.ravel()
    m_idx_all = np.repeat(np.arange(M_act, dtype=np.int32), n_s)
    vol_all = np.tile(vol_s, M_act)

    delta = et3 - et0
    o_min = float(np.min(omegas))
    o_max = float(np.max(omegas))
    keep = (delta > 0.0) & (et3 >= o_min) & (et0 <= o_max)
    if not np.any(keep):
        return W_wM

    et0 = et0[keep]
    et1 = et1[keep]
    et2 = et2[keep]
    et3 = et3[keep]
    relk = relk[keep]
    m_idx_all = m_idx_all[keep]
    vol_all = vol_all[keep]
    delta = delta[keep]

    inv_30 = 1.0 / delta
    inv_10 = np.divide(1.0, et1 - et0, out=np.zeros_like(et0),
                       where=(et1 != et0))
    inv_20 = np.divide(1.0, et2 - et0, out=np.zeros_like(et0),
                       where=(et2 != et0))
    inv_21 = np.divide(1.0, et2 - et1, out=np.zeros_like(et0),
                       where=(et2 != et1))
    inv_31 = np.divide(1.0, et3 - et1, out=np.zeros_like(et0),
                       where=(et3 != et1))
    inv_32 = np.divide(1.0, et3 - et2, out=np.zeros_like(et0),
                       where=(et3 != et2))

    for iw, omega in enumerate(omegas):
        idx_w = np.flatnonzero((omega >= et0) & (omega <= et3))
        if len(idx_w) == 0:
            continue
        e0 = et0[idx_w]
        e1 = et1[idx_w]
        e2 = et2[idx_w]
        e3 = et3[idx_w]
        rk_w = relk[idx_w]
        v_w = vol_all[idx_w]
        m_w = m_idx_all[idx_w]
        i30 = inv_30[idx_w]
        i10 = inv_10[idx_w]
        i20 = inv_20[idx_w]
        i21 = inv_21[idx_w]
        i31 = inv_31[idx_w]
        i32 = inv_32[idx_w]

        contrib = np.zeros(len(idx_w), dtype=float)
        b1 = (e1 != e0) & (omega <= e1)
        b2 = (~b1) & (e1 != e2) & (e1 < omega) & (omega < e2)
        b3 = (~b1) & (~b2) & (e2 != e3) & (e2 <= omega)

        if np.any(b1):
            f10 = (omega - e0[b1]) * i10[b1]
            f20 = (omega - e0[b1]) * i20[b1]
            f30 = (omega - e0[b1]) * i30[b1]
            f01 = (e1[b1] - omega) * i10[b1]
            f02 = (e2[b1] - omega) * i20[b1]
            f03 = (e3[b1] - omega) * i30[b1]
            gw = 3.0 * f20 * f30 * i10[b1]
            r = rk_w[b1]
            Iw = np.empty_like(gw)
            m0 = r == 0
            m1 = r == 1
            m2 = r == 2
            m3 = r == 3
            Iw[m0] = (f01[m0] + f02[m0] + f03[m0]) / 3.0
            Iw[m1] = f10[m1] / 3.0
            Iw[m2] = f20[m2] / 3.0
            Iw[m3] = f30[m3] / 3.0
            contrib[b1] = v_w[b1] * Iw * gw

        if np.any(b2):
            i30_b2 = i30[b2]
            f20 = (omega - e0[b2]) * i20[b2]
            f21 = (omega - e1[b2]) * i21[b2]
            f30 = (omega - e0[b2]) * i30_b2
            f31 = (omega - e1[b2]) * i31[b2]
            f02 = (e2[b2] - omega) * i20[b2]
            f03 = (e3[b2] - omega) * i30_b2
            f12 = (e2[b2] - omega) * i21[b2]
            f13 = (e3[b2] - omega) * i31[b2]
            gw = 3.0 * i30_b2 * (f12 * f20 + f21 * f13)
            r = rk_w[b2]
            Iw_gw = np.empty_like(gw)
            m0 = r == 0
            m1 = r == 1
            m2 = r == 2
            m3 = r == 3
            Iw_gw[m0] = ((f03[m0] / 3.0) * gw[m0]
                         + f02[m0] * f20[m0] * f12[m0] * i30_b2[m0])
            Iw_gw[m1] = ((f12[m1] / 3.0) * gw[m1]
                         + f13[m1] * f13[m1] * f21[m1] * i30_b2[m1])
            Iw_gw[m2] = ((f21[m2] / 3.0) * gw[m2]
                         + f20[m2] * f20[m2] * f12[m2] * i30_b2[m2])
            Iw_gw[m3] = ((f30[m3] / 3.0) * gw[m3]
                         + f31[m3] * f13[m3] * f21[m3] * i30_b2[m3])
            contrib[b2] = v_w[b2] * Iw_gw

        if np.any(b3):
            f30 = (omega - e0[b3]) * i30[b3]
            f31 = (omega - e1[b3]) * i31[b3]
            f32 = (omega - e2[b3]) * i32[b3]
            f03 = (e3[b3] - omega) * i30[b3]
            f13 = (e3[b3] - omega) * i31[b3]
            f23 = (e3[b3] - omega) * i32[b3]
            gw = 3.0 * f03 * f13 * i32[b3]
            r = rk_w[b3]
            Iw = np.empty_like(gw)
            m0 = r == 0
            m1 = r == 1
            m2 = r == 2
            m3 = r == 3
            Iw[m0] = f03[m0] / 3.0
            Iw[m1] = f13[m1] / 3.0
            Iw[m2] = f23[m2] / 3.0
            Iw[m3] = (f30[m3] + f31[m3] + f32[m3]) / 3.0
            contrib[b3] = v_w[b3] * Iw * gw

        W_wM[iw] = np.bincount(m_w, weights=contrib, minlength=M_act)

    return W_wM


class KPointTesselation:
    def __init__(self, kpts, use_kuhn: bool = True):
        kpts_arr = np.asarray(kpts, dtype=float)
        kuhn = _try_kuhn_decomposition(kpts_arr) if use_kuhn else None
        if kuhn is not None:
            self._td = None
            self._points = kpts_arr
            self.simplices, self._kuhn_vol = kuhn
            self.is_kuhn = True
        else:
            self._td = Delaunay(kpts_arr)
            self._points = self._td.points
            self.simplices = self._td.simplices
            self._kuhn_vol = None
            self.is_kuhn = False

    @property
    def bzk_kc(self):
        return self._points

    @cached_property
    def _simplex_dets(self):
        if self.is_kuhn:
            return np.full(len(self.simplices), 6.0 * self._kuhn_vol,
                           dtype=float)
        k_skc = self._points[self.simplices]
        return np.linalg.det(k_skc[:, 1:] - k_skc[:, :1])

    @cached_property
    def simplex_volumes(self):
        if self.is_kuhn:
            return np.full(len(self.simplices), self._kuhn_vol, dtype=float)
        return np.abs(self._simplex_dets) / 6.

    def tetrahedron_weight(self, K, deps_k, omega_w, _cached=None):
        if len(omega_w) == 0:
            return np.empty(0, float)
        if _cached is None:
            simplices_s = self.pts_k[K]
            vol_s = self.simplex_volumes[simplices_s]
        else:
            simplices_s, vol_s = _cached
        W_w = np.zeros(len(omega_w), float)
        cgpaw.tetrahedron_weight(
            deps_k, self.simplices, K, simplices_s, W_w, omega_w, vol_s)
        return W_w

    def local_tessellation(self, K: int):
        """Return (neigh, local_K, local_simplices, vol_s) for vertex K."""
        neigh = self.neighbours_k[K]
        simplices_s = self.pts_k[K]
        vol_s = self.simplex_volumes[simplices_s]
        local_simplices = np.searchsorted(
            neigh, self.simplices[simplices_s]).astype(np.int32)
        local_K = int(np.searchsorted(neigh, K))
        return neigh, local_K, local_simplices, vol_s

    @cached_property
    def pts_k(self):
        if self.nkpts == 0:
            return []
        if self.is_kuhn:
            valid_s = np.arange(len(self.simplices))
            valid_simplices = self.simplices
        else:
            valid_s = np.flatnonzero(np.abs(self._simplex_dets) >= 1e-10)
            valid_simplices = self.simplices[valid_s]
        flat_K = valid_simplices.ravel()
        flat_s = np.repeat(valid_s, 4)
        order = np.argsort(flat_K, kind='stable')
        sorted_K = flat_K[order]
        sorted_s = flat_s[order]
        counts = np.bincount(sorted_K, minlength=self.nkpts)
        return np.split(sorted_s, np.cumsum(counts[:-1]))

    @property
    def nkpts(self):
        return len(self._points)

    @cached_property
    def neighbours_k(self):
        return [np.unique(self.simplices[self.pts_k[k]])
                for k in range(self.nkpts)]


class TetrahedronIntegrator(Integrator):
    """Integrate brillouin zone using tetrahedron integration.

    Tetrahedron integration uses linear interpolation of
    the eigenenergies and of the matrix elements
    between the vertices of the tetrahedron."""

    @timer('Spectral function integration')
    def integrate(self, *, domain, integrand, wd, out_wxx, task):
        """Integrate response function.

        Assume that the integral has the
        form of a response function. For the linear tetrahedron
        method it is possible calculate frequency dependent weights
        and do a point summation using these weights."""

        tesselation, alldomains = domain.tesselation()
        mydomain = self.mydomain(alldomains)
        spins = sorted({point.spin for point in alldomains})
        spin_to_idx = {spin: idx for idx, spin in enumerate(spins)}

        with self.context.timer('eigenvalues'):
            npts = len(alldomains)
            if (self.context.comm.size
                    == self.blockcomm.size * self.kncomm.size):
                eig_comm = self.context.comm
            elif self.blockcomm.size >= self.kncomm.size:
                eig_comm = self.blockcomm
            else:
                eig_comm = self.kncomm

            if npts == 0:
                deps_tMk = np.zeros([len(spins), 0, tesselation.nkpts],
                                    float)
            elif eig_comm.size == 1:
                deps_tMk = None
                for point in alldomains:
                    deps_M = -integrand.eigenvalues(point)
                    if deps_tMk is None:
                        deps_tMk = np.zeros([len(spins), *deps_M.shape,
                                             tesselation.nkpts], float)
                    deps_tMk[spin_to_idx[point.spin], :, point.K] = deps_M
            else:
                blocks = Blocks1D(eig_comm, npts)
                if eig_comm.rank == 0:
                    deps0 = -integrand.eigenvalues(alldomains[0])
                    deps_shape = deps0.shape
                else:
                    deps0 = None
                    deps_shape = None
                # Broadcast shape via a small fixed-rank buffer or object bcast
                from gpaw.mpi import broadcast
                deps_shape = broadcast(deps_shape, 0, comm=eig_comm)
                deps_tMk = np.zeros([len(spins), *deps_shape,
                                     tesselation.nkpts], float)
                if eig_comm.rank == 0 and blocks.nlocal > 0:
                    p0 = alldomains[0]
                    deps_tMk[spin_to_idx[p0.spin], :, p0.K] = deps0
                start_idx = (max(blocks.a, 1)
                             if eig_comm.rank == 0 else blocks.a)
                for idx in range(start_idx, blocks.b):
                    point = alldomains[idx]
                    deps_tMk[spin_to_idx[point.spin], :, point.K] = (
                        -integrand.eigenvalues(point))
                eig_comm.sum(deps_tMk)

        # Calculate integrations weight
        pb = ProgressBar(self.context.fd)
        use_batched = hasattr(task, 'run_wM') and hasattr(
            tesselation, 'local_tessellation')
        for _, point in pb.enumerate(mydomain):
            deps_Mk = deps_tMk[spin_to_idx[point.spin]]
            neigh = tesselation.neighbours_k[point.K]
            if len(neigh) == 0:
                continue
            teteps_MN = deps_Mk[:, neigh]
            n_MG = integrand.matrix_element(point)

            # Generate frequency weights
            i0_M, i1_M = wd.get_index_range(teteps_MN.min(1), teteps_MN.max(1))
            if use_batched:
                active_m = np.flatnonzero(i0_M < i1_M)
                if len(active_m) > 0:
                    _, local_K, local_simplices, vol_s = (
                        tesselation.local_tessellation(point.K))
                    w_min = int(i0_M[active_m].min())
                    w_max = int(i1_M[active_m].max())
                    nw_act = w_max - w_min
                    wchunk = max(
                        1, min(nw_act,
                               (32 * 1024 * 1024)
                               // max(1, len(active_m) * 8)))
                    teteps_act = teteps_MN[active_m]
                    for wc0 in range(w_min, w_max, wchunk):
                        wc1 = min(wc0 + wchunk, w_max)
                        with self.context.timer('tetrahedron weight'):
                            W_wM = tetrahedron_weights_batch(
                                local_K, local_simplices, vol_s,
                                teteps_act, wd.omega_w[wc0:wc1])
                        task.run_wM(n_MG, active_m, wc0, W_wM, out_wxx)
            else:
                with self.context.timer('tetrahedron weight'):
                    simplices_s = tesselation.pts_k[point.K]
                    vol_s = tesselation.simplex_volumes[simplices_s]
                    cached = (simplices_s, vol_s)
                    W_Mw = [
                        tesselation.tetrahedron_weight(
                            point.K, deps_k, wd.omega_w[i0:i1], _cached=cached)
                        for deps_k, i0, i1 in zip(deps_Mk, i0_M, i1_M)
                    ]

                task.run(n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_wxx)

        self.kncomm.sum(out_wxx)

        if self.blockcomm.size == 1 and task.symmetrizable_unless_blocked:
            # Fill in upper/lower triangle also:
            nx = out_wxx.shape[1]
            il = np.tril_indices(nx, -1)
            iu = il[::-1]
            for out_xx in out_wxx:
                out_xx[iu] = out_xx[il].conj()


def _iter_tetrahedron_frequency_batches(W_Mw, i0_M, i1_M):
    """Yield (w, m_idx, weights) grouped by frequency index w."""
    active_m = np.flatnonzero(i0_M < i1_M)
    if len(active_m) == 0:
        return
    w_min = int(i0_M[active_m].min())
    w_max = int(i1_M[active_m].max())
    nw_act = w_max - w_min
    max_bytes = 32 * 1024 * 1024
    if nw_act * len(active_m) * 8 <= max_bytes:
        W_wM = np.zeros((nw_act, len(active_m)), dtype=float)
        for col, m in enumerate(active_m):
            i0 = int(i0_M[m]) - w_min
            i1 = int(i1_M[m]) - w_min
            W_wM[i0:i1, col] = W_Mw[m]
        for iw in range(nw_act):
            row = W_wM[iw]
            nz = np.flatnonzero(row)
            if len(nz) > 0:
                yield w_min + iw, active_m[nz], row[nz]
        return

    i0_act = i0_M[active_m]
    i1_act = i1_M[active_m]
    wchunk = max(1, min(nw_act, max_bytes // max(1, len(active_m) * 8)))
    for wc0 in range(w_min, w_max, wchunk):
        wc1 = min(wc0 + wchunk, w_max)
        overlap = active_m[(i1_act > wc0) & (i0_act < wc1)]
        if len(overlap) == 0:
            continue
        W_wM = np.zeros((wc1 - wc0, len(overlap)), dtype=float)
        for col, m in enumerate(overlap):
            m_i0 = int(i0_M[m])
            m_i1 = int(i1_M[m])
            lo = max(m_i0, wc0)
            hi = min(m_i1, wc1)
            W_wM[lo - wc0:hi - wc0, col] = W_Mw[m][lo - m_i0:hi - m_i0]
        for iw in range(wc1 - wc0):
            row = W_wM[iw]
            nz = np.flatnonzero(row)
            if len(nz) > 0:
                yield wc0 + iw, overlap[nz], row[nz]


class HilbertTetrahedron:
    kind = 'spectral function'
    symmetrizable_unless_blocked = True

    def __init__(self, blockcomm):
        self.blockcomm = blockcomm

    @staticmethod
    def _contract_freq(blocks1d, n_sub, weights, out_xx):
        if blocks1d.blockcomm.size > 1:
            wn_Gm = np.ascontiguousarray(
                (n_sub[:, blocks1d.myslice] * weights[:, np.newaxis]).T)
            n_Gm = np.ascontiguousarray(n_sub.T)
            mmm(1.0, wn_Gm, 'N', n_Gm, 'C', 1.0, out_xx)
        elif np.all(weights >= 0):
            rk(1.0, n_sub.conj() * np.sqrt(weights)[:, np.newaxis],
               1.0, out_xx, 'n')
        else:
            wn_Gm = np.ascontiguousarray(
                (n_sub * weights[:, np.newaxis]).T)
            n_Gm = np.ascontiguousarray(n_sub.T)
            mmm(1.0, wn_Gm, 'N', n_Gm, 'C', 1.0, out_xx)

    def run(self, n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_wxx):
        """Update output array with dissipative part."""
        blocks1d = Blocks1D(self.blockcomm, out_wxx.shape[2])

        for w, m_idx, weights in _iter_tetrahedron_frequency_batches(
                W_Mw, i0_M, i1_M):
            self._contract_freq(blocks1d, n_MG[m_idx], weights, out_wxx[w])

    def run_wM(self, n_MG, active_m, w0, W_wM, out_wxx):
        """Update output array directly from batched ``W_wM`` weights."""
        blocks1d = Blocks1D(self.blockcomm, out_wxx.shape[2])
        for iw, row in enumerate(W_wM):
            nz = np.flatnonzero(row)
            if len(nz) > 0:
                self._contract_freq(
                    blocks1d, n_MG[active_m[nz]], row[nz], out_wxx[w0 + iw])


class HilbertOpticalLimitTetrahedron:
    kind = 'spectral function wings'
    symmetrizable_unless_blocked = False

    @staticmethod
    def _contract_freq(n_sub, weights, out_xvG):
        wn_mv = n_sub[:, :3] * weights[:, np.newaxis]
        x_vG = wn_mv.T @ n_sub.conj()
        out_xvG[0] += x_vG
        out_xvG[1] += x_vG.conj()

    def run(self, n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_wxvG):
        """Update optical limit output array with dissipative part of the head
        and wings."""
        for w, m_idx, weights in _iter_tetrahedron_frequency_batches(
                W_Mw, i0_M, i1_M):
            self._contract_freq(n_MG[m_idx], weights, out_wxvG[w])

    def run_wM(self, n_MG, active_m, w0, W_wM, out_wxvG):
        """Update optical limit output directly from batched ``W_wM``."""
        for iw, row in enumerate(W_wM):
            nz = np.flatnonzero(row)
            if len(nz) > 0:
                self._contract_freq(
                    n_MG[active_m[nz]], row[nz], out_wxvG[w0 + iw])
