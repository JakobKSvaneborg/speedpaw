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
        for _, point in pb.enumerate(mydomain):
            n_MG = integrand.matrix_element(point)
            if n_MG is None:
                continue
            deps_M = integrand.eigenvalues(point)

            task.run(wd, n_MG, deps_M, out_wxx)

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
        n_Gm = np.ascontiguousarray(n_mG.T)
        n_sub = (n_mG[:, blocks1d.myslice]
                 if blocks1d.blockcomm.size > 1 else n_mG)
        nx_mG = np.empty_like(n_sub)
        for omega, chi0_GG in zip(wd.omega_w, chi0_wGG):
            x_m = (1 / (omega + deps1_m) - 1 / (omega - deps2_m))
            np.multiply(n_sub, x_m[:, np.newaxis], out=nx_mG)
            mmm(1.0, nx_mG, 'T', n_Gm, 'C', 1.0, chi0_GG)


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
        nc_mG = n_mG.conj()
        deps2_m = deps_m**2
        abs2deps_m = 2.0 * np.abs(deps_m)
        if blocks1d.blockcomm.size == 1:
            nx_mG = np.empty_like(nc_mG)
            for w, omega in enumerate(wd.omega_w):
                x_m = np.sqrt(abs2deps_m / (omega.imag**2 + deps2_m))
                np.multiply(nc_mG, x_m[:, np.newaxis], out=nx_mG)
                rk(-1.0, nx_mG, 1.0, chi0_wGG[w], 'n')
        else:
            n_sub = n_mG[:, blocks1d.myslice]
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

        blocks1d = Blocks1D(self.blockcomm, chi0_wGG.shape[2])

        # Sort frequencies
        argsw_m = np.argsort(w_m)
        sortedo_m = o_m[argsw_m]
        sortedw_m = w_m[argsw_m]
        sortedn_mG = n_mG[argsw_m]

        unique_w, starts = np.unique(sortedw_m, return_index=True)
        ends = np.append(starts[1:], len(sortedw_m))

        for w, startindex, endindex in zip(unique_w, starts, ends):
            # Here, we have same frequency range w, for set of
            # electron-hole excitations from startindex to endindex.
            o1 = wd.omega_w[w]
            o2 = wd.omega_w[w + 1]
            p = np.abs(1 / (o2 - o1)**2)
            p1_m = p * (o2 - sortedo_m[startindex:endindex])
            p2_m = p * (sortedo_m[startindex:endindex] - o1)

            if blocks1d.blockcomm.size > 1:
                x_mG = sortedn_mG[startindex:endindex, blocks1d.myslice]
                mmm(1.0,
                    np.concatenate((p1_m[:, None] * x_mG,
                                    p2_m[:, None] * x_mG),
                                   axis=1).T.copy(),
                    'N',
                    sortedn_mG[startindex:endindex].T.copy(),
                    'C',
                    1.0,
                    chi0_wGG[w:w + 2].reshape((2 * blocks1d.nlocal,
                                               blocks1d.N)))
            else:
                x_mG = sortedn_mG[startindex:endindex]
                xc_mG = None
                r_Gm = None
                if np.all(p1_m >= 0):
                    xc_mG = x_mG.conj()
                    rk(1.0, xc_mG * np.sqrt(p1_m)[:, np.newaxis],
                       1.0, chi0_wGG[w], 'n')
                else:
                    r_Gm = np.ascontiguousarray(x_mG.T)
                    l_Gm = np.ascontiguousarray((p1_m[:, None] * x_mG).T)
                    mmm(1.0, r_Gm, 'N', l_Gm, 'C', 1.0, chi0_wGG[w])
                if np.all(p2_m >= 0):
                    if xc_mG is None:
                        xc_mG = x_mG.conj()
                    rk(1.0, xc_mG * np.sqrt(p2_m)[:, np.newaxis],
                       1.0, chi0_wGG[w + 1], 'n')
                else:
                    if r_Gm is None:
                        r_Gm = np.ascontiguousarray(x_mG.T)
                    l_Gm = np.ascontiguousarray((p2_m[:, None] * x_mG).T)
                    mmm(1.0, r_Gm, 'N', l_Gm, 'C', 1.0, chi0_wGG[w + 1])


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

    # @timer('CHI_0 optical limit hilbert-update')
    def run(self, wd, n_mG, deps_m, chi0_wxvG):
        """Optical limit update of chi-head and -wings."""
        deps_m += self.eshift * np.sign(deps_m)
        if len(deps_m) == 0:
            return

        o_m = abs(deps_m)
        w_m = wd.get_floor_index(o_m)
        valid = w_m + 1 < wd.wmax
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

        order = np.argsort(w_m)
        sorted_w = w_m[order]
        sorted_n = n_mG[order]
        sorted_p1 = p1_m[order]
        sorted_p2 = p2_m[order]

        unique_w, starts = np.unique(sorted_w, return_index=True)
        ends = np.append(starts[1:], len(sorted_w))
        for w, s, e in zip(unique_w, starts, ends):
            n_sub = sorted_n[s:e]
            n_sub_c = n_sub.conj()
            n_v = n_sub[:, :3]
            x1_vG = (sorted_p1[s:e, np.newaxis] * n_v).T @ n_sub_c
            x2_vG = (sorted_p2[s:e, np.newaxis] * n_v).T @ n_sub_c
            chi0_wxvG[w, 0] += x1_vG
            chi0_wxvG[w + 1, 0] += x2_vG
            chi0_wxvG[w, 1] += x1_vG.conj()
            chi0_wxvG[w + 1, 1] += x2_vG.conj()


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


class KPointTesselation:
    def __init__(self, kpts):
        self._td = Delaunay(kpts)

    @property
    def bzk_kc(self):
        return self._td.points

    @cached_property
    def _simplex_dets(self):
        k_skc = self._td.points[self._td.simplices]
        return np.linalg.det(k_skc[:, 1:] - k_skc[:, :1])

    @cached_property
    def simplex_volumes(self):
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
            deps_k, self._td.simplices, K, simplices_s, W_w, omega_w, vol_s)
        return W_w

    @cached_property
    def pts_k(self):
        if self.nkpts == 0:
            return []
        valid_s = np.flatnonzero(np.abs(self._simplex_dets) >= 1e-10)
        valid_simplices = self._td.simplices[valid_s]
        flat_K = valid_simplices.ravel()
        flat_s = np.repeat(valid_s, 4)
        order = np.argsort(flat_K, kind='stable')
        sorted_K = flat_K[order]
        sorted_s = flat_s[order]
        counts = np.bincount(sorted_K, minlength=self.nkpts)
        return np.split(sorted_s, np.cumsum(counts[:-1]))

    @property
    def nkpts(self):
        return self._td.npoints

    @cached_property
    def neighbours_k(self):
        return [np.unique(self._td.simplices[self.pts_k[k]])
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
                deps_tMk = np.zeros([alldomains.nspins, 0, tesselation.nkpts],
                                    float)
            elif eig_comm.size == 1:
                deps_tMk = None
                for point in alldomains:
                    deps_M = -integrand.eigenvalues(point)
                    if deps_tMk is None:
                        deps_tMk = np.zeros([alldomains.nspins, *deps_M.shape,
                                             tesselation.nkpts], float)
                    deps_tMk[point.spin, :, point.K] = deps_M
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
                deps_tMk = np.zeros([alldomains.nspins, *deps_shape,
                                     tesselation.nkpts], float)
                if eig_comm.rank == 0 and blocks.nlocal > 0:
                    p0 = alldomains[0]
                    deps_tMk[p0.spin, :, p0.K] = deps0
                start_idx = (max(blocks.a, 1)
                             if eig_comm.rank == 0 else blocks.a)
                for idx in range(start_idx, blocks.b):
                    point = alldomains[idx]
                    deps_tMk[point.spin, :, point.K] = -integrand.eigenvalues(
                        point)
                eig_comm.sum(deps_tMk)

        # Calculate integrations weight
        pb = ProgressBar(self.context.fd)
        for _, point in pb.enumerate(mydomain):
            deps_Mk = deps_tMk[point.spin]
            teteps_Mk = deps_Mk[:, tesselation.neighbours_k[point.K]]
            n_MG = integrand.matrix_element(point)

            # Generate frequency weights
            i0_M, i1_M = wd.get_index_range(teteps_Mk.min(1), teteps_Mk.max(1))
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

    def run(self, n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_wxx):
        """Update output array with dissipative part."""
        blocks1d = Blocks1D(self.blockcomm, out_wxx.shape[2])

        for w, m_idx, weights in _iter_tetrahedron_frequency_batches(
                W_Mw, i0_M, i1_M):
            n_sub = n_MG[m_idx]
            if blocks1d.blockcomm.size > 1:
                wn_Gm = np.ascontiguousarray(
                    (n_sub[:, blocks1d.myslice] * weights[:, np.newaxis]).T)
                n_Gm = np.ascontiguousarray(n_sub.T)
                mmm(1.0, wn_Gm, 'N', n_Gm, 'C', 1.0, out_wxx[w])
            elif np.all(weights >= 0):
                rk(1.0, n_sub.conj() * np.sqrt(weights)[:, np.newaxis],
                   1.0, out_wxx[w], 'n')
            else:
                wn_Gm = np.ascontiguousarray(
                    (n_sub * weights[:, np.newaxis]).T)
                n_Gm = np.ascontiguousarray(n_sub.T)
                mmm(1.0, wn_Gm, 'N', n_Gm, 'C', 1.0, out_wxx[w])


class HilbertOpticalLimitTetrahedron:
    kind = 'spectral function wings'
    symmetrizable_unless_blocked = False

    def run(self, n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_wxvG):
        """Update optical limit output array with dissipative part of the head
        and wings."""
        for w, m_idx, weights in _iter_tetrahedron_frequency_batches(
                W_Mw, i0_M, i1_M):
            n_sub = n_MG[m_idx]
            wn_mv = n_sub[:, :3] * weights[:, np.newaxis]
            x_vG = wn_mv.T @ n_sub.conj()
            out_wxvG[w, 0] += x_vG
            out_wxvG[w, 1] += x_vG.conj()
