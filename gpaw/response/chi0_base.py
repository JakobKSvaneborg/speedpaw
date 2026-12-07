from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from ase.units import Ha

from gpaw.bztools import convex_hull_volume
from gpaw.response import timer
from gpaw.response.frequencies import NonLinearFrequencyDescriptor
from gpaw.response.ifft_cache import get_ifft_cache
from gpaw.response.integrators import (Domain, Integrand, PointIntegrator,
                                       TetrahedronIntegrator,
                                       tetrahedron_weights_batch)
from gpaw.response.kpoints import KPointDomain, KPointDomainGenerator
from gpaw.response.pair import (KPointPair, KPointPairFactory,
                                phase_shifted_fft_indices)
from gpaw.response.pw_parallelization import Blocks1D, block_partition
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.symmetry import QSymmetryAnalyzer, QSymmetryInput
from gpaw.utilities.progressbar import ProgressBar

if TYPE_CHECKING:
    from gpaw.response.context import ResponseContext
    from gpaw.response.groundstate import ResponseGroundStateAdapter
    from gpaw.response.pair import ActualPairDensityCalculator


class Chi0Integrand(Integrand):
    def __init__(self, chi0calc: Chi0ComponentPWCalculator,
                 optical: bool,
                 qpd: SingleQPWDescriptor,
                 generator: KPointDomainGenerator,
                 n1: int,
                 n2: int,
                 m1: int,
                 m2: int):
        """
        n1 : int
            Lower occupied band index.
        n2 : int
            Upper occupied band index.
        m1 : int
            Lower unoccupied band index.
        m2 : int
            Upper unoccupied band index.
        """

        assert m1 <= m2
        assert n1 < n2 <= chi0calc.gs.nocc2
        assert n1 <= chi0calc.gs.nocc1
        assert chi0calc.gs.nocc1 <= m1
        self.m1 = m1
        self.m2 = m2
        self.n1 = n1
        self.n2 = n2

        self._chi0calc = chi0calc

        self.gs: ResponseGroundStateAdapter = chi0calc.gs

        self.context: ResponseContext = chi0calc.context
        self.kptpair_factory: KPointPairFactory = chi0calc.kptpair_factory

        self.qpd = qpd
        self.generator = generator
        self.integrationmode = chi0calc.integrationmode
        self.optical = optical
        self.blockcomm = chi0calc.blockcomm

    @timer('Get matrix element')
    def matrix_element(self, point):
        """Return pair density matrix element for integration.

        A pair density is defined as::

         <snk| e^(-i (q + G) r) |s'mk+q>,

        where s and s' are spins, n and m are band indices, k is
        the kpoint and q is the momentum transfer. For dielectric
        response s'=s, for the transverse magnetic response
        s' is flipped with respect to s.

        Parameters
        ----------
        k_v : ndarray
            Kpoint coordinate in cartesian coordinates.
        s : int
            Spin index.

        If self.optical, then return optical pair densities, that is, the
        head and wings matrix elements indexed by:
        # P = (x, y, v, G1, G2, ...).

        Return
        ------
        n_nmG : ndarray
            Pair densities.
        """

        if self.optical:
            # pair_calc: ActualPairDensityCalculator from gpaw.response.pair
            target_method = self._chi0calc.pair_calc.get_optical_pair_density
            out_ngmax = self.qpd.ngmax + 2
        else:
            target_method = self._chi0calc.pair_calc.get_pair_density
            out_ngmax = self.qpd.ngmax

        return self._get_any_matrix_element(
            point, target_method=target_method).reshape(-1, out_ngmax)

    def _get_any_matrix_element(self, point, target_method):
        qpd = self.qpd

        k_v = point.kpt_c  # XXX c/v discrepancy

        k_c = np.dot(qpd.gd.cell_cv, k_v) / (2 * np.pi)
        K = self.gs.kpoints.kptfinder.find(k_c)
        # assert point.K == K, (point.K, K)

        weight = np.sqrt(self.generator.get_kpoint_weight(k_c)
                         / self.generator.how_many_symmetries())

        # Here we're again setting pawcorr willy-nilly
        if self._chi0calc.pawcorr is None:
            pairden_paw_corr = self.gs.pair_density_paw_corrections
            self._chi0calc.pawcorr = pairden_paw_corr(qpd)

        kptpair = self.kptpair_factory.get_kpoint_pair(
            qpd, point.spin, K, self.n1, self.n2,
            self.m1, self.m2, blockcomm=self.blockcomm)

        m_m = np.arange(self.m1, self.m2)
        n_n = np.arange(self.n1, self.n2)
        n_nmG = target_method(qpd, kptpair, n_n, m_m,
                              pawcorr=self._chi0calc.pawcorr,
                              block=True)

        if self.integrationmode == 'point integration':
            n_nmG *= weight

        df_nm = kptpair.get_occupation_differences()
        df_nm[df_nm <= 1e-20] = 0.0
        n_nmG *= df_nm[..., np.newaxis]**0.5

        return n_nmG

    def ensure_pawcorr(self):
        if self._chi0calc.pawcorr is None:
            pairden_paw_corr = self.gs.pair_density_paw_corrections
            self._chi0calc.pawcorr = pairden_paw_corr(self.qpd)

    def band_eigenvalues(self, point):
        qpd = self.qpd
        gs = self.gs
        kd = gs.kd
        k_v = point.kpt_c
        k_c = np.dot(qpd.gd.cell_cv, k_v) / (2 * np.pi)
        kptfinder = self.gs.kpoints.kptfinder
        K1 = kptfinder.find(k_c)
        K2 = kptfinder.find(k_c + qpd.q_c)
        ik1 = kd.bz2ibz_k[K1]
        ik2 = kd.bz2ibz_k[K2]
        assert kd.comm.size == 1
        kpt1 = gs.kpt_ks[ik1][point.spin]
        kpt2 = gs.kpt_ks[ik2][point.spin]
        return kpt1.eps_n[self.n1:self.n2], kpt2.eps_n[self.m1:self.m2]

    def iter_tiles(self, point, pair_calc=None,
                   max_tile_bytes=128 * 1024 * 1024,
                   filter_zero_df=False):
        """Yield bounded ``(n0, n1, m0, m1, n_tile_MG, deps_tile_M)`` tiles.

        Keeps every materialized pair-density tile at or below
        ``max_tile_bytes`` (default 128 MiB) while batching multiple
        transitions per FFT/PAW/BLAS pass.
        """
        qpd = self.qpd
        k_v = point.kpt_c
        k_c = np.dot(qpd.gd.cell_cv, k_v) / (2 * np.pi)
        kptfinder = self.gs.kpoints.kptfinder
        K1 = kptfinder.find(k_c)
        K2 = kptfinder.find(k_c + qpd.q_c)

        weight = np.sqrt(self.generator.get_kpoint_weight(k_c)
                         / self.generator.how_many_symmetries())

        self.ensure_pawcorr()
        if pair_calc is None:
            pair_calc = self._chi0calc.pair_calc
        if self.optical:
            target_method = pair_calc.get_optical_pair_density
            out_ngmax = qpd.ngmax + 2
        else:
            target_method = pair_calc.get_pair_density
            out_ngmax = qpd.ngmax

        n_occ = self.n2 - self.n1
        n_unocc = self.m2 - self.m1
        if n_occ <= 0 or n_unocc <= 0 or out_ngmax <= 0:
            return

        bytes_per_grid = max(1, int(np.prod(qpd.gd.N_c)) * 16)
        bytes_per_G = max(1, out_ngmax * 16)

        max_m_wf = max(
            self.blockcomm.size,
            (max_tile_bytes * self.blockcomm.size) // bytes_per_grid)
        B_m = min(n_unocc, max_m_wf)
        if n_occ * B_m * bytes_per_G <= max_tile_bytes:
            B_n = n_occ
        else:
            B_n = min(n_occ, 16, max(1, (64 * 1024 * 1024) // bytes_per_grid))
            B_m = min(B_m, max(1, max_tile_bytes // (B_n * bytes_per_G)))
            if B_n * B_m * bytes_per_G > max_tile_bytes:
                B_n = max(1, max_tile_bytes // bytes_per_G)
                B_m = 1
        if B_m < n_unocc and B_m > self.blockcomm.size:
            B_m = (B_m // self.blockcomm.size) * self.blockcomm.size

        with self.context.timer('fft indices'):
            k1_c = self.gs.ibz2bz[K1].map_kpoint()
            k2_c = self.gs.ibz2bz[K2].map_kpoint()
            Q_G = phase_shifted_fft_indices(k1_c, k2_c, qpd)

        use_ifft_cache = (
            getattr(self.kptpair_factory.get_k_point, '__func__', None)
            is KPointPairFactory.get_k_point
            and hasattr(self.gs, 'kpt_ks')
            and hasattr(self.gs, 'ibz2bz')
            and hasattr(self.gs, 'pd'))
        ifft_cache = get_ifft_cache(self.gs) if use_ifft_cache else None

        def _get_kpt(s, K, a, b, blockcomm=None):
            if ifft_cache is not None:
                return ifft_cache.get_k_point(
                    self.kptpair_factory, s, K, a, b, blockcomm=blockcomm)
            return self.kptpair_factory.get_k_point(
                s, K, a, b, blockcomm=blockcomm)

        kpt1_full = None
        if n_occ * bytes_per_grid <= 64 * 1024 * 1024 or n_occ <= B_n:
            with self.context.timer('get k-points'):
                kpt1_full = _get_kpt(point.spin, K1, self.n1, self.n2)

        for m0 in range(self.m1, self.m2, B_m):
            m1 = min(m0 + B_m, self.m2)
            with self.context.timer('get k-points'):
                kpt2 = _get_kpt(
                    point.spin, K2, m0, m1, blockcomm=self.blockcomm)
            m_m = np.arange(m0, m1)

            for n0 in range(self.n1, self.n2, B_n):
                n1 = min(n0 + B_n, self.n2)
                if kpt1_full is not None:
                    kpt1 = kpt1_full
                else:
                    with self.context.timer('get k-points'):
                        kpt1 = _get_kpt(point.spin, K1, n0, n1)

                df_nm = (kpt1.f_n[n0 - kpt1.n1:n1 - kpt1.n1, np.newaxis]
                         - kpt2.f_n[np.newaxis, :])
                df_nm[df_nm <= 1e-20] = 0.0
                if not np.any(df_nm):
                    continue

                kptpair = KPointPair(kpt1, kpt2, Q_G)
                n_n = np.arange(n0, n1)
                with self.context.timer('Get matrix element'):
                    n_nmG = target_method(
                        qpd, kptpair, n_n, m_m,
                        pawcorr=self._chi0calc.pawcorr,
                        block=True)
                    if self.integrationmode == 'point integration':
                        n_nmG *= weight

                    n_nmG *= df_nm[..., np.newaxis]**0.5

                with self.context.timer('Get eigenvalues'):
                    deps_nm = (
                        kpt1.eps_n[n0 - kpt1.n1:n1 - kpt1.n1, np.newaxis]
                        - kpt2.eps_n[np.newaxis, :])

                n_flat = n_nmG.reshape(-1, out_ngmax)
                deps_flat = deps_nm.reshape(-1)
                if filter_zero_df:
                    df_flat = df_nm.reshape(-1)
                    nz = np.flatnonzero(df_flat > 0.0)
                    if len(nz) < len(df_flat):
                        n_flat = n_flat[nz]
                        deps_flat = deps_flat[nz]

                yield (n0, n1, m0, m1, n_flat, deps_flat)

    @timer('Get eigenvalues')
    def eigenvalues(self, point):
        """A function that can return the eigenvalues.

        A simple function describing the integrand of
        the response function which gives an output that
        is compatible with the gpaw k-point integration
        routines."""

        qpd = self.qpd
        gs = self.gs
        kd = gs.kd

        k_v = point.kpt_c  # XXX c/v discrepancy

        k_c = np.dot(qpd.gd.cell_cv, k_v) / (2 * np.pi)
        kptfinder = self.gs.kpoints.kptfinder
        K1 = kptfinder.find(k_c)
        K2 = kptfinder.find(k_c + qpd.q_c)

        ik1 = kd.bz2ibz_k[K1]
        ik2 = kd.bz2ibz_k[K2]
        kpt1 = gs.kpt_ks[ik1][point.spin]
        assert kd.comm.size == 1
        kpt2 = gs.kpt_ks[ik2][point.spin]
        deps_nm = np.subtract(kpt1.eps_n[self.n1:self.n2][:, np.newaxis],
                              kpt2.eps_n[self.m1:self.m2])
        return deps_nm.reshape(-1)


class TiledPointIntegrator(PointIntegrator):
    """PointIntegrator that streams Chi0Integrand in bounded tiles."""

    def integrate(self, *, task, wd, domain, integrand, out_wxx):
        if not isinstance(integrand, Chi0Integrand):
            return super().integrate(
                task=task, wd=wd, domain=domain,
                integrand=integrand, out_wxx=out_wxx)

        self.context.print('Integral kind:', task.kind)

        mydomain = self.mydomain(domain)

        prefactor = (2 * np.pi)**3 / self.vol / domain.nkpts
        out_wxx /= prefactor * self.kncomm.size

        integrand.ensure_pawcorr()
        pair_calc = integrand._chi0calc.pair_calc

        _iter_kwargs = (
            {'filter_zero_df': True}
            if 'filter_zero_df' in inspect.signature(
                integrand.iter_tiles).parameters
            else {})
        pb = ProgressBar(self.context.fd)
        try:
            for _, point in pb.enumerate(mydomain):
                for _, _, _, _, n_MG, deps_M in integrand.iter_tiles(
                        point, pair_calc=pair_calc, **_iter_kwargs):
                    task.accumulate(wd, n_MG, deps_M, out_wxx)
            task.finish(wd, out_wxx)
        except Exception:
            if hasattr(task, '_reset_buf'):
                task._reset_buf()
            raise

        self.kncomm.sum(out_wxx)

        if self.blockcomm.size == 1 and task.symmetrizable_unless_blocked:
            nx = out_wxx.shape[1]
            il = np.tril_indices(nx, -1)
            iu = il[::-1]
            for out_xx in out_wxx:
                out_xx[iu] = out_xx[il].conj()

        out_wxx *= prefactor


class TiledTetrahedronIntegrator(TetrahedronIntegrator):
    """TetrahedronIntegrator that streams Chi0Integrand in bounded tiles."""

    @timer('Spectral function integration')
    def integrate(self, *, domain, integrand, wd, out_wxx, task):
        if not isinstance(integrand, Chi0Integrand):
            return super().integrate(
                domain=domain, integrand=integrand,
                wd=wd, out_wxx=out_wxx, task=task)

        tesselation, alldomains = domain.tesselation()
        mydomain = self.mydomain(alldomains)

        n_occ = integrand.n2 - integrand.n1
        n_unocc = integrand.m2 - integrand.m1

        with self.context.timer('eigenvalues'):
            npts = len(alldomains)
            if (self.context.comm.size
                    == self.blockcomm.size * self.kncomm.size):
                eig_comm = self.context.comm
            elif self.blockcomm.size >= self.kncomm.size:
                eig_comm = self.blockcomm
            else:
                eig_comm = self.kncomm

            spins = sorted({point.spin for point in alldomains})
            spin_to_idx = {spin: idx for idx, spin in enumerate(spins)}
            eps1_snk = np.zeros(
                (len(spins), n_occ, tesselation.nkpts), float)
            eps2_smk = np.zeros(
                (len(spins), n_unocc, tesselation.nkpts), float)
            if npts > 0:
                if eig_comm.size == 1:
                    for point in alldomains:
                        e1, e2 = integrand.band_eigenvalues(point)
                        sidx = spin_to_idx[point.spin]
                        eps1_snk[sidx, :, point.K] = e1
                        eps2_smk[sidx, :, point.K] = e2
                else:
                    blocks = Blocks1D(eig_comm, npts)
                    for idx in range(blocks.a, blocks.b):
                        point = alldomains[idx]
                        e1, e2 = integrand.band_eigenvalues(point)
                        sidx = spin_to_idx[point.spin]
                        eps1_snk[sidx, :, point.K] = e1
                        eps2_smk[sidx, :, point.K] = e2
                    eig_comm.sum(eps1_snk)
                    eig_comm.sum(eps2_smk)

        integrand.ensure_pawcorr()
        pair_calc = integrand._chi0calc.pair_calc

        pb = ProgressBar(self.context.fd)
        use_batched = hasattr(task, 'run_wM') and hasattr(
            tesselation, 'local_tessellation')
        for _, point in pb.enumerate(mydomain):
            neigh = tesselation.neighbours_k[point.K]
            if len(neigh) == 0:
                continue
            sidx = spin_to_idx[point.spin]
            e1_nk = eps1_snk[sidx]
            e2_mk = eps2_smk[sidx]

            if use_batched:
                e1_nN = e1_nk[:, neigh]
                e2_mN = e2_mk[:, neigh]
                _, local_K, local_simplices, vol_s = (
                    tesselation.local_tessellation(point.K))
                for n0, n1, m0, m1, n_MG, _ in integrand.iter_tiles(
                        point, pair_calc=pair_calc):
                    teteps_MN = (
                        e2_mN[np.newaxis,
                              m0 - integrand.m1:m1 - integrand.m1, :]
                        - e1_nN[n0 - integrand.n1:n1 - integrand.n1,
                                np.newaxis, :]
                    ).reshape(-1, len(neigh))
                    i0_M, i1_M = wd.get_index_range(
                        teteps_MN.min(1), teteps_MN.max(1))
                    active_m = np.flatnonzero(i0_M < i1_M)
                    if len(active_m) == 0:
                        continue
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
                simplices_s = tesselation.pts_k[point.K]
                vol_s = tesselation.simplex_volumes[simplices_s]
                cached = (simplices_s, vol_s)
                for n0, n1, m0, m1, n_MG, _ in integrand.iter_tiles(
                        point, pair_calc=pair_calc):
                    deps_Mk = (
                        e2_mk[np.newaxis,
                              m0 - integrand.m1:m1 - integrand.m1, :]
                        - e1_nk[n0 - integrand.n1:n1 - integrand.n1,
                                np.newaxis, :]
                    ).reshape(-1, tesselation.nkpts)
                    teteps_Mk = deps_Mk[:, neigh]
                    i0_M, i1_M = wd.get_index_range(
                        teteps_Mk.min(1), teteps_Mk.max(1))
                    with self.context.timer('tetrahedron weight'):
                        W_Mw = [
                            tesselation.tetrahedron_weight(
                                point.K, deps_k, wd.omega_w[i0:i1],
                                _cached=cached)
                            for deps_k, i0, i1 in zip(deps_Mk, i0_M, i1_M)
                        ]
                    task.run(n_MG, deps_Mk, W_Mw, i0_M, i1_M, out_wxx)

        self.kncomm.sum(out_wxx)

        if self.blockcomm.size == 1 and task.symmetrizable_unless_blocked:
            nx = out_wxx.shape[1]
            il = np.tril_indices(nx, -1)
            iu = il[::-1]
            for out_xx in out_wxx:
                out_xx[iu] = out_xx[il].conj()


class Chi0ComponentCalculator:
    """Base class for the Chi0XXXCalculator suite."""

    def __init__(self, gs, context, *, nblocks,
                 qsymmetry: QSymmetryInput = True,
                 integrationmode='point integration'):
        """Set up attributes common to all chi0 related calculators.

        Parameters
        ----------
        nblocks : int
            Divide response function memory allocation in nblocks.
        qsymmetry: bool, dict, or QSymmetryAnalyzer
            QSymmetryAnalyzer, or bool to enable all/no symmetries,
            or dict with which to create QSymmetryAnalyzer.
            Disabling symmetries may be useful for debugging.
        integrationmode : str
            Integrator for the k-point integration.
            If == 'tetrahedron integration' then the kpoint integral is
            performed using the linear tetrahedron method.
            If == 'point integration', point integration is used.
        """
        self.gs = gs
        self.context = context
        self.kptpair_factory = KPointPairFactory(gs, context)

        self.nblocks = nblocks
        self.blockcomm, self.kncomm = block_partition(
            self.context.comm, self.nblocks)

        self.qsymmetry = QSymmetryAnalyzer.from_input(qsymmetry)

        # Set up integrator
        self.integrationmode = integrationmode
        self.integrator = self.construct_integrator()

    @property
    def pbc(self):
        return self.gs.pbc

    def construct_integrator(self):  # -> Integrator or child of Integrator
        """Construct k-point integrator"""
        cls = self.get_integrator_cls()
        return cls(
            cell_cv=self.gs.gd.cell_cv,
            context=self.context,
            blockcomm=self.blockcomm,
            kncomm=self.kncomm)

    def get_integrator_cls(self):  # -> Integrator or child of Integrator
        """Get the appointed k-point integrator class."""
        if self.integrationmode == 'point integration':
            self.context.print('Using integrator: PointIntegrator')
            cls = TiledPointIntegrator
        elif self.integrationmode == 'tetrahedron integration':
            self.context.print('Using integrator: TetrahedronIntegrator')
            cls = TiledTetrahedronIntegrator
            if not self.qsymmetry.disabled:
                self.check_high_symmetry_ibz_kpts()
        else:
            raise ValueError(f'Integration mode "{self.integrationmode}"'
                             ' not implemented.')
        return cls

    def check_high_symmetry_ibz_kpts(self):
        """Check that the ground state includes all corners of the IBZ."""
        ibz_vertices_kc = self.gs.get_ibz_vertices(context=self.context)
        # Here we mimic the k-point grid compatibility check of
        # gpaw.bztools.contains_ibz_vertices_predicate()
        bzk_kc = self.gs.kd.bzk_kc
        for ibz_vertex_c in ibz_vertices_kc:
            # Relative coordinate difference to the k-point grid
            diff_kc = np.abs(bzk_kc - ibz_vertex_c)[:, self.gs.pbc].round(6)
            # The ibz vertex should exits in the BZ grid up to a reciprocal
            # lattice vector, meaning that the relative coordinate difference
            # is allowed to be an integer. Thus, at least one relative k-point
            # difference should vanish, modulo 1
            mod_diff_kc = np.mod(np.mod(diff_kc, 1.), 1.)
            nodiff_k = np.all(mod_diff_kc < 1e-5, axis=1)
            if not np.any(nodiff_k):
                raise ValueError(
                    'The ground state k-point grid does not include all '
                    'vertices of the IBZ. Please use '
                    'optimal_monkhorst_pack_grid(..., '
                    'contains_ibz_vertices=True) from gpaw.bztools '
                    'to generate your k-point grid.')

    def get_integration_domain(self, q_c, spins):
        """Get integrator domain and prefactor for the integral."""
        for spin in spins:
            assert spin in range(self.gs.nspins)
        # The integration domain is determined by the following function
        # that reduces the integration domain to the irreducible zone
        # of the little group of q.
        symmetries, generator, kpoints = self.get_kpoints(
            q_c, integrationmode=self.integrationmode)

        domain = Domain(kpoints.k_kv, spins)

        if self.integrationmode == 'tetrahedron integration':
            # If there are non-periodic directions it is possible that the
            # integration domain is not compatible with the symmetry operations
            # which essentially means that too large domains will be
            # integrated. We normalize by vol(BZ) / vol(domain) to make
            # sure that to fix this.
            domainvol = convex_hull_volume(
                kpoints.k_kv) * generator.how_many_symmetries()
            bzvol = (2 * np.pi)**3 / self.gs.volume
            factor = bzvol / domainvol
        else:
            factor = 1

        prefactor = (2 * factor * generator.how_many_symmetries()
                     / (self.gs.nspins * (2 * np.pi)**3))  # Remember prefactor

        if self.integrationmode == 'point integration':
            nbzkpts = self.gs.kd.nbzkpts
            prefactor *= len(kpoints) / nbzkpts

        return symmetries, generator, domain, prefactor

    @timer('Get kpoints')
    def get_kpoints(self, q_c, integrationmode):
        """Get the integration domain."""
        symmetries, generator = self.qsymmetry.analyze(
            np.asarray(q_c), self.gs.kpoints, self.context)

        if integrationmode == 'point integration':
            k_kc = generator.get_kpt_domain()
        elif integrationmode == 'tetrahedron integration':
            calc = self.gs._calc
            if calc.old:
                tolerance = calc.symmetry.tol
                _backwards_compatible = True
            else:
                sym = calc.dft.ibzwfs.ibz.symmetries
                tolerance = sym.tolerance
                _backwards_compatible = sym._backwards_compatible
            atoms = calc.atoms

            k_kc = generator.get_tetrahedron_kpt_domain(
                cell_cv=atoms.cell, pbc_c=atoms.pbc, tolerance=tolerance,
                _backwards_compatible=_backwards_compatible,
                comm=self.context.comm)

        kpoints = KPointDomain(k_kc, self.gs.gd.icell_cv)

        # In the future, we probably want to put enough functionality on the
        # KPointDomain such that we don't need to also return the
        # KPointDomainGenerator XXX
        return symmetries, generator, kpoints

    def get_gs_info_string(self, tab=''):
        gs = self.gs
        gd = gs.gd

        ns = gs.nspins
        nk = gs.kd.nbzkpts
        nik = gs.kd.nibzkpts

        nocc = self.gs.nocc1
        npocc = self.gs.nocc2
        ngridpoints = gd.N_c[0] * gd.N_c[1] * gd.N_c[2]
        nstat = ns * npocc
        occsize = nstat * ngridpoints * 16. / 1024**2

        gs_list = [f'{tab}Ground state adapter containing:',
                   f'Number of spins: {ns}', f'Number of kpoints: {nk}',
                   f'Number of irreducible kpoints: {nik}',
                   f'Number of completely occupied states: {nocc}',
                   f'Number of partially occupied states: {npocc}',
                   f'Occupied states memory: {occsize} M / cpu']

        return f'\n{tab}'.join(gs_list)


class Chi0ComponentPWCalculator(Chi0ComponentCalculator, ABC):
    """Base class for Chi0XXXCalculators, which utilize a plane-wave basis."""

    def __init__(self, gs, context,
                 *,
                 wd,
                 hilbert=True,
                 nbands=None,
                 timeordered=False,
                 ecut=50.0,
                 eta=0.2,
                 **kwargs):
        """Set up attributes to calculate the chi0 body and optical extensions.

        Parameters
        ----------
        wd : FrequencyDescriptor
            Frequencies for which the chi0 component is evaluated.
        hilbert : bool
            Hilbert transform flag. If True, the dissipative part of the chi0
            component is evaluated, and the reactive part is calculated via a
            hilbert transform. Only works for frequencies on the real axis and
            requires a nonlinear frequency grid.
        nbands : int or slice
            Number of bands to include.
        timeordered : bool
            Flag for calculating the time ordered chi0 component. Used for
            G0W0, which performs its own hilbert transform.
        ecut : float | dict
            Plane-wave energy cutoff in eV or dictionary for the plane-wave
            descriptor type. See response/qpd.py for details.
        eta : float
            Artificial broadening of the chi0 component in eV.
        """
        super().__init__(gs, context, **kwargs)

        if not isinstance(ecut, dict):
            ecut /= Ha
        self.ecut = ecut
        self.nbands = nbands or self.gs.nbands

        self.wd = wd
        self.context.print(self.wd, flush=False)
        self.eta = eta / Ha
        self.hilbert = hilbert
        self.task = self.construct_integral_task()

        self.timeordered = bool(timeordered)
        if self.timeordered:
            assert self.hilbert  # Timeordered is only needed for G0W0

        self.pawcorr = None

        self.context.print('Nonperiodic BCs: ', (~self.pbc))
        if sum(self.pbc) == 1:
            raise ValueError('1-D not supported atm.')

    @property
    def pair_calc(self) -> ActualPairDensityCalculator:
        return self.kptpair_factory.pair_calculator(self.blockcomm)

    def construct_integral_task(self):
        if self.eta == 0:
            assert not self.hilbert
            # eta == 0 is used as a synonym for calculating the hermitian part
            # of the response function at a range of imaginary frequencies
            assert not self.wd.omega_w.real.any()
            return self.construct_hermitian_task()

        if self.hilbert:
            # The hilbert flag is used to calculate the reponse function via a
            # hilbert transform of its dissipative (spectral) part.
            assert isinstance(self.wd, NonLinearFrequencyDescriptor)
            return self.construct_hilbert_task()

        # Otherwise, we perform a literal evaluation of the response function
        # at the given frequencies with broadening eta
        return self.construct_literal_task()

    @abstractmethod
    def construct_hermitian_task(self):
        """Integral task for the hermitian part of chi0."""

    def construct_hilbert_task(self):
        if isinstance(self.integrator, PointIntegrator):
            return self.construct_point_hilbert_task()
        else:
            assert isinstance(self.integrator, TetrahedronIntegrator)
            return self.construct_tetra_hilbert_task()

    @abstractmethod
    def construct_point_hilbert_task(self):
        """Integral task for point integrating the spectral part of chi0."""

    @abstractmethod
    def construct_tetra_hilbert_task(self):
        """Integral task for tetrahedron integration of the spectral part."""

    @abstractmethod
    def construct_literal_task(self):
        """Integral task for a literal evaluation of chi0."""

    def get_pw_descriptor(self, q_c):
        return SingleQPWDescriptor.from_q(q_c, self.ecut, self.gs.gd)

    def get_response_info_string(self, qpd, tab=''):
        nw = len(self.wd)
        if not isinstance(self.ecut, dict):
            ecut = self.ecut * Ha
        else:
            ecut = self.ecut
        nbands = self.nbands
        ngmax = qpd.ngmax
        eta = self.eta * Ha

        res_list = [f'{tab}Number of frequency points: {nw}',
                    f'Planewave cutoff: {ecut}',
                    f'Number of bands: {nbands}',
                    f'Number of planewaves: {ngmax}',
                    f'Broadening (eta): {eta}']

        return f'\n{tab}'.join(res_list)
