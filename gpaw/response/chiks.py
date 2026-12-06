from __future__ import annotations

import warnings
from abc import abstractmethod
from time import ctime

import numpy as np
from ase.units import Hartree

from gpaw.response import ResponseContext, ResponseGroundStateAdapter, timer
from gpaw.response.frequencies import ComplexFrequencyDescriptor
from gpaw.response.ifft_cache import get_ifft_cache
from gpaw.response.matrix_elements import (NewPairDensityCalculator,
                                           PlaneWaveMatrixElementCalculator,
                                           TransversePairPotentialCalculator)
from gpaw.response.pair import phase_shifted_fft_indices
from gpaw.response.pair_functions import Chi
from gpaw.response.pair_integrator import PairFunctionIntegrator
from gpaw.response.pair_transitions import PairTransitions
from gpaw.response.paw import MatrixElementPAWCorrectionData
from gpaw.response.pw_parallelization import PlaneWaveBlockDistributor
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.symmetrize import BodySymmetryOperators
from gpaw.response.symmetry import QSymmetryAnalyzer, QSymmetryInput
from gpaw.utilities.blas import mmm

_MAX_CHIKS_TILE_BYTES = 64 * 1024 * 1024


class RealAxisWarning(UserWarning):
    """For warning users to stay off the real axis."""


class GeneralizedSuscetibilityCalculator(PairFunctionIntegrator):
    r"""Abstract calculator for generalized Kohn-Sham susceptibilities.

    For any combination of plane-wave matrix elements f(K) and g(K), one may
    define a generalized Kohn-Sham susceptibility in the Lehmann representation

                              __  __   __
                           1  \   \    \
    ̄x_KS,GG'^μν(q,ω+iη) =  ‾  /   /    /   σ^μ_ss' σ^ν_s's (f_nks - f_n'k+qs')
                           V  ‾‾  ‾‾   ‾‾
                              k   n,n' s,s'
                                    f_(nks,n'k+qs')(G+q) g_(n'k+qs',nks)(-G'-q)
                                  x ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
                                          ħω - (ε_n'k+qs' - ε_nks) + iħη

    where σ^μ and σ^ν are Pauli matrices and the plane-wave matrix elements are
    defined in terms of some real local functional of the electron
    (spin-)density f[n](r):

    f_(nks,n'k+qs')(G+q) = <ψ_nks| e^-i(G+q)r f(r) |ψ_n'k+qs'>
    """

    def __init__(self, gs: ResponseGroundStateAdapter, context=None,
                 nblocks=1,
                 ecut=50, gammacentered=False,
                 nbands=None,
                 bandsummation='pairwise',
                 **kwargs):
        """Contruct the GeneralizedSuscetibilityCalculator

        Parameters
        ----------
        gs : ResponseGroundStateAdapter
        context : ResponseContext
        nblocks : int
            Distribute the chiks_zGG array into nblocks (where nblocks is a
            divisor of context.comm.size)
        ecut : float (or None)
            Plane-wave cutoff in eV
        gammacentered : bool
            Center the grid of plane waves around the Γ-point (or the q-vector)
        nbands : int
            Number of bands to include in the sum over states
        bandsummation : str
            Band summation strategy (does not change the result, but can affect
            the run-time).
            'pairwise': sum over pairs of bands
            'double': double sum over band indices.
        kwargs : see gpaw.response.pair_integrator.PairFunctionIntegrator
        """
        if context is None:
            context = ResponseContext()
        assert isinstance(context, ResponseContext)

        super().__init__(gs, context, nblocks=nblocks, **kwargs)

        self.ecut = None if ecut is None else ecut / Hartree  # eV to Hartree
        self.gammacentered = gammacentered
        self.nbands = nbands
        self.bandsummation = bandsummation

        mecalc1, mecalc2 = self.create_matrix_element_calculators()
        self.matrix_element_calc1 = mecalc1
        self.matrix_element_calc2 = mecalc2
        if mecalc2 is not mecalc1:
            assert not self.qsymmetry.time_reversal, \
                'Cannot make use of time-reversal symmetry for generalized ' \
                'susceptibilities with two different matrix elements'

    @abstractmethod
    def create_matrix_element_calculators(self) -> tuple[
            PlaneWaveMatrixElementCalculator,
            PlaneWaveMatrixElementCalculator]:
        """Create the desired site matrix element calculators."""

    def calculate(self, spincomponent, q_c, zd) -> Chi:
        r"""Calculate ̄x_KS,GG'^μν(q,z), where z = ω + iη

        Parameters
        ----------
        spincomponent : str
            Spin component (μν) of the Kohn-Sham susceptibility.
            Currently, '00', 'uu', 'dd', '+-' and '-+' are implemented.
        q_c : list or np.array
            Wave vector in relative coordinates
        zd : ComplexFrequencyDescriptor
            Complex frequencies z to evaluate ̄x_KS,GG'^μν(q,z) at.
        """
        if self.gs.metallic and not zd.upper_half_plane:
            warnings.warn(
                'The generalized susceptibility is not well behaved at the '
                'real axis for metals. Please consider evaluating it in the '
                'upper-half complex frequency plane.',
                RealAxisWarning)
        return self._calculate(*self._set_up_internals(spincomponent, q_c, zd))

    def _set_up_internals(self, spincomponent, q_c, zd,
                          distribution='GZg'):
        r"""Set up internal data objects."""
        assert isinstance(zd, ComplexFrequencyDescriptor)

        # Set up the internal plane-wave descriptor
        qpdi = self.get_pw_descriptor(q_c, internal=True)

        # Prepare to sum over bands and spins
        transitions = self.get_band_and_spin_transitions(
            spincomponent, nbands=self.nbands,
            bandsummation=self.bandsummation)

        self.context.print(self.get_info_string(
            qpdi, len(zd), spincomponent, len(transitions)))

        # Create data structure
        chiks = self.create_chiks(spincomponent, qpdi, zd, distribution)

        return chiks, transitions

    def _can_use_shared_ifft(self) -> bool:
        return (
            isinstance(self.matrix_element_calc1,
                       PlaneWaveMatrixElementCalculator)
            and isinstance(self.matrix_element_calc2,
                           PlaneWaveMatrixElementCalculator)
            and isinstance(self.gs, ResponseGroundStateAdapter)
            and self.gs.kd.comm.size == 1
            and hasattr(self.gs, 'kpt_ks')
            and hasattr(self.gs, 'ibz2bz')
            and hasattr(self.gs, 'pd'))

    def _calculate(self, chiks: Chi, transitions: PairTransitions):
        r"""Integrate ̄x_KS according to the specified transitions."""
        self.context.print('Initializing the matrix element PAW corrections')
        self.matrix_element_calc1.initialize_paw_corrections(chiks.qpd)
        if self.matrix_element_calc2 is not self.matrix_element_calc1:
            self.matrix_element_calc2.initialize_paw_corrections(chiks.qpd)

        # Perform the actual integration
        prev_lazy = getattr(self.kptpair_extractor, 'lazy_psit', False)
        self.kptpair_extractor.lazy_psit = self._can_use_shared_ifft()
        try:
            symmetries = self._integrate(chiks, transitions)
        finally:
            self.kptpair_extractor.lazy_psit = prev_lazy

        # Symmetrize chiks according to the symmetries of the ground state
        self.symmetrize(chiks, symmetries)

        # Map to standard output format
        chiks = self.post_process(chiks)

        return chiks

    def get_pw_descriptor(self, q_c, internal=False):
        """Get plane-wave descriptor for the wave vector q_c.

        Parameters
        ----------
        q_c : list or ndarray
            Wave vector in relative coordinates
        internal : bool
            When using symmetries, the actual calculation of chiks must happen
            using a q-centered plane wave basis. If internal==True, as it is by
            default, the internal plane wave basis (used in the integration of
            chiks.array) is returned, otherwise the external descriptor is
            returned, corresponding to the requested chiks.
        """
        q_c = np.asarray(q_c, dtype=float)
        gd = self.gs.gd

        # Update to internal basis, if needed
        if internal and self.gammacentered and not self.qsymmetry.disabled:
            # In order to make use of the symmetries of the system to reduce
            # the k-point integration, the internal code assumes a plane wave
            # basis which is centered at q in reciprocal space.
            gammacentered = False
            # If we want to compute the pair function on a plane wave grid
            # which is effectively centered in the gamma point instead of q, we
            # need to extend the internal ecut such that the q-centered grid
            # encompasses all reciprocal lattice points inside the gamma-
            # centered sphere.
            # The reduction to the global gamma-centered basis will then be
            # carried out as a post processing step.

            # Compute the extended internal ecut
            B_cv = 2.0 * np.pi * gd.icell_cv  # Reciprocal lattice vectors
            q_v = q_c @ B_cv
            ecut = get_ecut_to_encompass_centered_sphere(q_v, self.ecut)
        else:
            gammacentered = self.gammacentered
            ecut = self.ecut

        qpd = SingleQPWDescriptor.from_q(q_c, ecut, gd,
                                         gammacentered=gammacentered)

        return qpd

    def create_chiks(self, spincomponent, qpd, zd, distribution):
        """Create a new Chi object to be integrated."""
        assert distribution in ['GZg', 'ZgG']
        blockdist = PlaneWaveBlockDistributor(self.context.comm,
                                              self.blockcomm,
                                              self.intrablockcomm)
        return Chi(spincomponent, qpd, zd,
                   blockdist, distribution=distribution)

    @timer('Add integrand to ̄x_KS')
    def add_integrand(self, kptpair, weight, chiks):
        r"""Add generalized susceptibility integrand for a given k-point pair.

        Calculates the relevant matrix elements and adds the susceptibility
        integrand to the output data structure for all relevant band and spin
        transitions of the given k-point pair, k -> k + q.

        Depending on the bandsummation parameter, the integrand of the
        generalized susceptibility is given by:

        bandsummation: double

                   __
                   \  σ^μ_ss' σ^ν_s's (f_nks - f_n'k's')
        (...)_k =  /  ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾ f_kt(G+q) g_kt^*(G'+q)
                   ‾‾      ħz - (ε_n'k's' - ε_nks)
                   t

        where f_kt(G+q) = f_nks,n'k's'(G+q) and k'=k+q up to a reciprocal wave
        vector.

        bandsummation: pairwise

                    __ /
                    \  | σ^μ_ss' σ^ν_s's (f_nks - f_n'k's')
        (...)_k =   /  | ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
                    ‾‾ |      ħz - (ε_n'k's' - ε_nks)
                    t  \
                                                       \
                    σ^μ_s's σ^ν_ss' (f_nks - f_n'k's') |
           - δ_n'>n ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾ | f_kt(G+q) g_kt^*(G'+q)
                         ħz + (ε_n'k's' - ε_nks)       |
                                                       /

        The integrand is added to the output array chiks_x multiplied with the
        supplied kptpair integral weight.
        """
        # Calculate the matrix elements f_kt(G+q) and g_kt(G+q)
        if (isinstance(self.matrix_element_calc1,
                       PlaneWaveMatrixElementCalculator)
                and isinstance(self.matrix_element_calc2,
                               PlaneWaveMatrixElementCalculator)):
            self._add_integrand_tiled(kptpair, weight, chiks)
            return

        # Fallback for custom non-plane-wave matrix element calculators
        matrix_element1 = self.matrix_element_calc1(kptpair, chiks.qpd)
        if self.matrix_element_calc2 is self.matrix_element_calc1:
            matrix_element2 = matrix_element1
        else:
            matrix_element2 = self.matrix_element_calc2(kptpair, chiks.qpd)
        # Calculate the temporal part of the integrand
        if chiks.spincomponent == '00' and self.gs.nspins == 1:
            weight = 2 * weight
        x_mytZ = get_temporal_part(chiks.spincomponent, chiks.zd.hz_z,
                                   kptpair, self.bandsummation)
        x_tZ = kptpair.tblocks.all_gather(x_mytZ)

        self._add_integrand(
            matrix_element1, matrix_element2, x_tZ, weight, chiks)

    def _get_tiled_workspace(self, same_calc: bool, nblocks: int,
                             nG: int, nZ: int, ng: int, N_c,
                             tc_max: int, fft_chunk: int,
                             xf_tchunk: int, B_h: int):
        """Return bounded reusable scratch buffers for _add_integrand_tiled."""
        N_c_key = tuple(int(x) for x in N_c)
        shape_key = (same_calc, nblocks, nG, nZ, ng, N_c_key,
                     np.dtype(self.gs.dtype))
        ws = getattr(self, '_tiled_workspace', None)
        if ws is None or ws['shape_key'] != shape_key:
            ws = {'shape_key': shape_key}
            self._tiled_workspace = ws

        def _ensure(name: str, needed: int, dtype=complex) -> np.ndarray:
            arr = ws.get(name)
            if arr is None or arr.size < needed:
                arr = np.empty(max(1, needed), dtype=dtype)
                ws[name] = arr
            return arr

        nt_glob_max = tc_max * nblocks
        n_fft = min(fft_chunk, tc_max)
        n_xf = min(xf_tchunk, nt_glob_max)

        ws['x_loc'] = _ensure('x_loc_raw', tc_max * nZ)[:tc_max * nZ].reshape(
            (tc_max, nZ))
        ws['f1_loc'] = _ensure(
            'f1_loc_raw', tc_max * nG)[:tc_max * nG].reshape((tc_max, nG))
        if same_calc:
            ws['f2_loc'] = None
        else:
            ws['f2_loc'] = _ensure(
                'f2_loc_raw', tc_max * nG)[:tc_max * nG].reshape((tc_max, nG))

        if nblocks > 1:
            ws['x_glob_raw'] = _ensure('x_glob_raw', nt_glob_max * nZ)
            ws['f1_glob_raw'] = _ensure('f1_glob_raw', nt_glob_max * nG)
            if not same_calc:
                ws['f2_glob_raw'] = _ensure('f2_glob_raw', nt_glob_max * nG)
            if 'cur_arr' not in ws:
                ws['cur_arr'] = np.empty(1, dtype=int)
                ws['cur_counts'] = np.empty(nblocks, dtype=int)
                ws['scounts_x'] = np.empty(nblocks, dtype=int)
                ws['scounts_g'] = np.empty(nblocks, dtype=int)
                ws['sdispls'] = np.zeros(nblocks, dtype=int)
                ws['rcounts_x'] = np.empty(nblocks, dtype=int)
                ws['rcounts_g'] = np.empty(nblocks, dtype=int)
                ws['rdispls_x'] = np.empty(nblocks, dtype=int)
                ws['rdispls_g'] = np.empty(nblocks, dtype=int)

        grid_size = int(np.prod(N_c_key))
        ws['ft_buf'] = _ensure(
            'ft_raw', n_fft * grid_size)[:n_fft * grid_size].reshape(
                (n_fft, *N_c_key))
        ws['ut1_conj_buf'] = _ensure(
            'ut1_conj_raw', B_h * grid_size)[:B_h * grid_size].reshape(
                (B_h, *N_c_key))
        ws['ut1_buf'] = _ensure(
            'ut1_raw', B_h * grid_size,
            dtype=self.gs.dtype)[:B_h * grid_size].reshape((B_h, *N_c_key))
        ws['ut2_buf'] = _ensure(
            'ut2_raw', B_h * grid_size,
            dtype=self.gs.dtype)[:B_h * grid_size].reshape((B_h, *N_c_key))
        if ng > 0:
            ws['xf_raw'] = _ensure('xf_raw', nZ * ng * n_xf)
            ws['x_work_raw'] = _ensure('x_work_raw', nt_glob_max * nZ)
            ws['f_work_raw'] = _ensure('f_work_raw', nt_glob_max * ng)
            ws['g_chunk'] = _ensure(
                'g_chunk_raw', n_xf * nG)[:n_xf * nG].reshape((n_xf, nG))
        return ws

    def _add_integrand_tiled(self, kptpair, weight, chiks):
        """Stream matrix elements & susceptibility contraction in bounded tiles.

        Keeps real-space wave functions (no full-band iFFT), pair-density
        scratch, and blockcomm all_gather buffers strictly bounded while
        contracting PAW corrections via species/sublattice-factored 2-GEMM.
        """
        mecalc1 = self.matrix_element_calc1
        mecalc2 = self.matrix_element_calc2
        same_calc = (mecalc2 is mecalc1)

        if chiks.spincomponent == '00' and self.gs.nspins == 1:
            weight = 2 * weight
        x_mytZ = get_temporal_part(chiks.spincomponent, chiks.zd.hz_z,
                                   kptpair, self.bandsummation)

        active_loc = np.flatnonzero(np.any(x_mytZ, axis=1))
        ikpt1, ikpt2 = kptpair.ikpt1, kptpair.ikpt2
        if len(active_loc) > 1:
            order = np.lexsort((ikpt2.h_myt[active_loc],
                                ikpt1.h_myt[active_loc]))
            active_loc = active_loc[order]

        blockcomm = kptpair.tblocks.blockcomm
        nblocks = blockcomm.size
        max_active = (blockcomm.max_scalar(len(active_loc))
                      if nblocks > 1 else len(active_loc))
        if max_active == 0:
            return

        qpd = chiks.qpd
        nG = qpd.ngmax
        nZ = len(chiks.zd)
        if nZ == 0 or nG == 0:
            return

        if chiks.distribution == 'ZgG':
            ng = chiks.array.shape[1]
            chiks_2d = chiks.array.reshape((nZ * ng, nG))
        elif chiks.distribution == 'GZg':
            ng = chiks.array.shape[2]
            chiks_2d = chiks.array.reshape((nG, nZ * ng))
        else:
            raise ValueError(f'Invalid distribution {chiks.distribution}')
        myslice = chiks.blocks1d.myslice

        P1h = (self.gs.ibz2bz[kptpair.K1].map_projections(ikpt1.Ph)
               if ikpt1.nh > 0 else None)
        P2h = (self.gs.ibz2bz[kptpair.K2].map_projections(ikpt2.Ph)
               if ikpt2.nh > 0 else None)
        F_corr1 = mecalc1.get_paw_corrections(qpd)
        F_corr2 = F_corr1 if same_calc else mecalc2.get_paw_corrections(qpd)

        k1_c = self.gs.ibz2bz[kptpair.K1].map_kpoint()
        k2_c = self.gs.ibz2bz[kptpair.K2].map_kpoint()
        Q_G = phase_shifted_fft_indices(k1_c, k2_c, qpd)

        f1_R = mecalc1._cached_f_R
        f2_R = None if same_calc else mecalc2._cached_f_R
        dv = self.gs.gd.dv
        global_pd = self.gs.global_pd
        ibz2bz1 = self.gs.ibz2bz[kptpair.K1]
        ibz2bz2 = self.gs.ibz2bz[kptpair.K2]

        n_arrays = 1 if same_calc else 2
        bytes_per_t = max(1, nblocks * (nG * n_arrays + nZ) * 16)
        T_loc = max(1, min(max_active, _MAX_CHIKS_TILE_BYTES // bytes_per_t))

        grid_bytes = max(1, int(np.prod(self.gs.gd.N_c)) * 16)
        B_h = max(1, min(64, (32 * 1024 * 1024) // grid_bytes))
        fft_chunk = max(1, min(64, (16 * 1024 * 1024) // grid_bytes))

        use_pruned_fft = (
            qpd.gd.comm.size == 1
            and np.dtype(qpd.dtype) == np.complex128
            and getattr(qpd, 'blocksize', None) is None
            and hasattr(qpd, '_get_pruned_fft_plan')
            and qpd._get_pruned_fft_plan(
                Q_G, is_real=False, for_ifft=False) is not None)
        use_direct_fft = (
            not use_pruned_fft
            and qpd.gd.comm.size == 1
            and getattr(qpd, 'blocksize', None) is None
            and hasattr(qpd, '_get_batch_fftplans')
            and hasattr(qpd, 'max_fft_batch_size'))
        if use_direct_fft:
            max_batch = qpd.max_fft_batch_size()
            fft_chunk = min(fft_chunk, max_batch)
            if max_batch > 1:
                fft_plans = qpd._get_batch_fftplans(max_batch)
                plan_R = fft_plans.tmp_R
                plan_Q_2d = fft_plans.tmp_Q.reshape(max_batch, -1)
            else:
                fft_plans = qpd._get_batch_fftplans(None)
                plan_R = fft_plans.tmp_R[np.newaxis]
                plan_Q_2d = fft_plans.tmp_Q.ravel()[np.newaxis]
        else:
            max_batch = 0
            fft_plans = None
            plan_R = None
            plan_Q_2d = None

        tc_max = min(T_loc, max_active)
        xf_tchunk = max(
            1, min(512, (16 * 1024 * 1024) // max(1, nZ * ng * 16)))
        ws = self._get_tiled_workspace(
            same_calc, nblocks, nG, nZ, ng, self.gs.gd.N_c,
            tc_max, fft_chunk, xf_tchunk, B_h)
        x_loc_buf = ws['x_loc']
        f1_loc_buf = ws['f1_loc']
        f2_loc_buf = ws['f2_loc']
        ft_buf = ws['ft_buf']
        ut1_conj_buf = ws['ut1_conj_buf']
        ut1_buf = ws['ut1_buf']
        ut2_buf = ws['ut2_buf']
        xf_buf = ws.get('xf_raw')
        gcc_buf = ws.get('g_chunk') if chiks.distribution == 'ZgG' else None
        g_chunk_buf = (ws.get('g_chunk')
                       if chiks.distribution != 'ZgG' else None)

        def _pack_product(out_R, u1_arr, u2_arr, l1_s, l2_s):
            """Pack u1_arr[l1_s] * u2_arr[l2_s] into out_R without temps."""
            m_len = len(l1_s)
            r0 = 0
            while r0 < m_len:
                v1 = l1_s[r0]
                if l1_s[-1] == v1:
                    r1 = m_len
                else:
                    r1 = r0 + 1
                    while r1 < m_len and l1_s[r1] == v1:
                        r1 += 1
                u1_single = u1_arr[v1]
                l2_run = l2_s[r0:r1]
                rl = r1 - r0
                if rl == 1:
                    np.multiply(u1_single, u2_arr[l2_run[0]], out=out_R[r0])
                elif (l2_run[-1] - l2_run[0] + 1 == rl
                      and (rl <= 2
                           or np.all(l2_run[1:] - l2_run[:-1] == 1))):
                    np.multiply(
                        u1_single, u2_arr[l2_run[0]:l2_run[-1] + 1],
                        out=out_R[r0:r1])
                else:
                    for off, idx2_v in enumerate(l2_run):
                        np.multiply(
                            u1_single, u2_arr[idx2_v], out=out_R[r0 + off])
                r0 = r1

        def _exec_direct_fft(kc):
            if max_batch > 1:
                fft_plans.fft(kc)
            else:
                fft_plans.fft()
            return plan_Q_2d[:kc, Q_G]

        use_shared_ifft = self._can_use_shared_ifft()
        if use_shared_ifft:
            ifft_cache = get_ifft_cache(self.gs)
            n1_myt, n2_myt = kptpair.get_local_band_indices()
            s1_myt, s2_myt = kptpair.get_local_spin_indices()
        else:
            ifft_cache = None

        for t0 in range(0, max_active, T_loc):
            t1 = min(t0 + T_loc, max_active)
            sub_loc = active_loc[t0:t1]
            cur = len(sub_loc)
            x_loc = x_loc_buf[:cur]
            f1_loc = f1_loc_buf[:cur]
            f2_loc = None if f2_loc_buf is None else f2_loc_buf[:cur]

            if cur > 0:
                x_loc[:] = x_mytZ[sub_loc]

                h1_sub = ikpt1.h_myt[sub_loc]
                h2_sub = ikpt2.h_myt[sub_loc]
                if ifft_cache is not None:
                    n1_sub = n1_myt[sub_loc]
                    s1_sub = s1_myt[sub_loc]
                    n2_sub = n2_myt[sub_loc]
                    s2_sub = s2_myt[sub_loc]

                with self.context.timer('Calculate pseudo matrix element'):
                    u1, first1, inv1 = np.unique(
                        h1_sub, return_index=True, return_inverse=True)
                    if ifft_cache is not None:
                        u1_s = s1_sub[first1]
                        u1_n = n1_sub[first1]
                    for i1_0 in range(0, len(u1), B_h):
                        i1_1 = min(i1_0 + B_h, len(u1))
                        h1_chunk = u1[i1_0:i1_1]
                        if ifft_cache is not None:
                            ut1_chunk = ifft_cache.get_bands(
                                self.gs, kptpair.K1,
                                u1_s[i1_0:i1_1], u1_n[i1_0:i1_1],
                                out=ut1_buf)
                        else:
                            ut1_chunk = ibz2bz1.map_pseudo_waves(
                                global_pd.ifft_many(
                                    ikpt1.psit_hG[h1_chunk], ikpt1.ik))
                        ut1_conj = np.conj(
                            ut1_chunk, out=ut1_conj_buf[:len(ut1_chunk)])
                        if same_calc and f1_R is not None:
                            ut1_conj *= f1_R[np.newaxis]

                        p0 = int(np.searchsorted(
                            h1_sub, h1_chunk[0], side='left'))
                        p1 = int(np.searchsorted(
                            h1_sub, h1_chunk[-1], side='right'))
                        h1_p = inv1[p0:p1] - i1_0
                        h2_p = h2_sub[p0:p1]
                        u2, first2, inv2 = np.unique(
                            h2_p, return_index=True, return_inverse=True)
                        if ifft_cache is not None:
                            u2_s = s2_sub[p0:p1][first2]
                            u2_n = n2_sub[p0:p1][first2]
                        for i2_0 in range(0, len(u2), B_h):
                            i2_1 = min(i2_0 + B_h, len(u2))
                            h2_chunk = u2[i2_0:i2_1]
                            if ifft_cache is not None:
                                ut2_chunk = ifft_cache.get_bands(
                                    self.gs, kptpair.K2,
                                    u2_s[i2_0:i2_1], u2_n[i2_0:i2_1],
                                    out=ut2_buf)
                            else:
                                ut2_chunk = ibz2bz2.map_pseudo_waves(
                                    global_pd.ifft_many(
                                        ikpt2.psit_hG[h2_chunk], ikpt2.ik))
                            all_u2 = (i2_0 == 0 and i2_1 == len(u2))
                            if all_u2:
                                n_dst = p1 - p0
                                l1 = h1_p
                                l2 = inv2
                                t_dst = None
                            else:
                                idx2 = np.flatnonzero(
                                    (inv2 >= i2_0) & (inv2 < i2_1))
                                n_dst = len(idx2)
                                t_dst = p0 + idx2
                                l1 = h1_p[idx2]
                                l2 = inv2[idx2] - i2_0
                            for k0 in range(0, n_dst, fft_chunk):
                                k1 = min(k0 + fft_chunk, n_dst)
                                kc = k1 - k0
                                l1_sub = l1[k0:k1]
                                l2_sub = l2[k0:k1]
                                dst_slice = (
                                    slice(p0 + k0, p0 + k1)
                                    if all_u2 else t_dst[k0:k1])
                                if use_direct_fft:
                                    if same_calc:
                                        _pack_product(
                                            plan_R[:kc], ut1_conj, ut2_chunk,
                                            l1_sub, l2_sub)
                                        f1_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                    elif f1_R is None and f2_R is None:
                                        _pack_product(
                                            plan_R[:kc], ut1_conj, ut2_chunk,
                                            l1_sub, l2_sub)
                                        f_tmp = _exec_direct_fft(kc)
                                        f1_loc[dst_slice] = f_tmp
                                        f2_loc[dst_slice] = f_tmp
                                    elif f1_R is None and f2_R is not None:
                                        buf = ft_buf[:kc]
                                        _pack_product(
                                            buf, ut1_conj, ut2_chunk,
                                            l1_sub, l2_sub)
                                        plan_R[:kc] = buf
                                        f1_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                        np.multiply(
                                            buf, f2_R[np.newaxis],
                                            out=plan_R[:kc])
                                        f2_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                    elif f1_R is not None and f2_R is None:
                                        buf = ft_buf[:kc]
                                        _pack_product(
                                            buf, ut1_conj, ut2_chunk,
                                            l1_sub, l2_sub)
                                        plan_R[:kc] = buf
                                        f2_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                        np.multiply(
                                            buf, f1_R[np.newaxis],
                                            out=plan_R[:kc])
                                        f1_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                    else:
                                        buf = ft_buf[:kc]
                                        _pack_product(
                                            buf, ut1_conj, ut2_chunk,
                                            l1_sub, l2_sub)
                                        np.multiply(
                                            buf, f1_R[np.newaxis],
                                            out=plan_R[:kc])
                                        f1_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                        np.multiply(
                                            buf, f2_R[np.newaxis],
                                            out=plan_R[:kc])
                                        f2_loc[dst_slice] = _exec_direct_fft(
                                            kc)
                                else:
                                    buf = ft_buf[:kc]
                                    _pack_product(
                                        buf, ut1_conj, ut2_chunk,
                                        l1_sub, l2_sub)
                                    if same_calc:
                                        f1_loc[dst_slice] = qpd.fft_many(
                                            buf, 0, Q_G)
                                    elif f1_R is None and f2_R is not None:
                                        f1_loc[dst_slice] = qpd.fft_many(
                                            buf, 0, Q_G)
                                        buf *= f2_R[np.newaxis]
                                        f2_loc[dst_slice] = qpd.fft_many(
                                            buf, 0, Q_G)
                                    elif f1_R is not None and f2_R is None:
                                        f2_loc[dst_slice] = qpd.fft_many(
                                            buf, 0, Q_G)
                                        buf *= f1_R[np.newaxis]
                                        f1_loc[dst_slice] = qpd.fft_many(
                                            buf, 0, Q_G)
                                    elif f1_R is not None:
                                        buf2 = buf * f2_R[np.newaxis]
                                        buf *= f1_R[np.newaxis]
                                        f1_loc[dst_slice] = qpd.fft_many(
                                            buf, 0, Q_G)
                                        f2_loc[dst_slice] = qpd.fft_many(
                                            buf2, 0, Q_G)
                                    else:
                                        f_tmp = qpd.fft_many(buf, 0, Q_G)
                                        f1_loc[dst_slice] = f_tmp
                                        f2_loc[dst_slice] = f_tmp

                    f1_loc *= dv
                    if f2_loc is not None:
                        f2_loc *= dv

                with self.context.timer(
                        'Calculate the matrix-element PAW corrections'):
                    if P1h is not None and P2h is not None:
                        self._contract_paw_tile(
                            F_corr1, P1h, P2h, h1_sub, h2_sub, f1_loc)
                        if not same_calc:
                            self._contract_paw_tile(
                                F_corr2, P1h, P2h, h1_sub, h2_sub, f2_loc)

            if nblocks == 1:
                x_tile = x_loc
                f_tile = f1_loc
                g_tile = f_tile if f2_loc is None else f2_loc
            else:
                with self.context.timer('Set up gcc and xf'):
                    cur_arr = ws['cur_arr']
                    cur_counts = ws['cur_counts']
                    cur_arr[0] = cur
                    blockcomm.all_gather(cur_arr, cur_counts)
                    nt_tile = int(cur_counts.sum())
                    if nt_tile == 0:
                        continue
                    x_tile = ws['x_glob_raw'][:nt_tile * nZ].reshape(
                        (nt_tile, nZ))
                    f_tile = ws['f1_glob_raw'][:nt_tile * nG].reshape(
                        (nt_tile, nG))
                    g_tile = (
                        f_tile if f2_loc is None
                        else ws['f2_glob_raw'][:nt_tile * nG].reshape(
                            (nt_tile, nG)))
                    if np.all(cur_counts == cur_counts[0]):
                        blockcomm.all_gather(x_loc, x_tile)
                        blockcomm.all_gather(f1_loc, f_tile)
                        if f2_loc is not None:
                            blockcomm.all_gather(f2_loc, g_tile)
                    else:
                        scounts_x = ws['scounts_x']
                        scounts_g = ws['scounts_g']
                        sdispls = ws['sdispls']
                        rcounts_x = ws['rcounts_x']
                        rcounts_g = ws['rcounts_g']
                        rdispls_x = ws['rdispls_x']
                        rdispls_g = ws['rdispls_g']
                        scounts_x.fill(cur * nZ)
                        scounts_g.fill(cur * nG)
                        np.multiply(cur_counts, nZ, out=rcounts_x)
                        np.multiply(cur_counts, nG, out=rcounts_g)
                        rdispls_x[0] = 0
                        rdispls_x[1:] = np.cumsum(rcounts_x[:-1])
                        rdispls_g[0] = 0
                        rdispls_g[1:] = np.cumsum(rcounts_g[:-1])
                        blockcomm.alltoallv(
                            x_loc.ravel(), scounts_x, sdispls,
                            x_tile.ravel(), rcounts_x, rdispls_x)
                        blockcomm.alltoallv(
                            f1_loc.ravel(), scounts_g, sdispls,
                            f_tile.ravel(), rcounts_g, rdispls_g)
                        if f2_loc is not None:
                            blockcomm.alltoallv(
                                f2_loc.ravel(), scounts_g, sdispls,
                                g_tile.ravel(), rcounts_g, rdispls_g)

            if ng == 0 or len(x_tile) == 0:
                continue

            nt_tile = len(x_tile)
            if chiks.distribution == 'ZgG':
                with self.context.timer('Set up gcc and xf'):
                    x_Zt = ws['x_work_raw'][:nZ * nt_tile].reshape(
                        (nZ, nt_tile))
                    np.multiply(x_tile.T, weight, out=x_Zt)
                    f_gt = ws['f_work_raw'][:ng * nt_tile].reshape(
                        (ng, nt_tile))
                    f_gt[:] = f_tile[:, myslice].T
                for s0 in range(0, nt_tile, xf_tchunk):
                    s1 = min(s0 + xf_tchunk, nt_tile)
                    sc = s1 - s0
                    with self.context.timer('Set up gcc and xf'):
                        gcc_chunk = gcc_buf[:sc]
                        np.conjugate(g_tile[s0:s1], out=gcc_chunk)
                        xf_Zgt = xf_buf[:nZ * ng * sc].reshape((nZ, ng, sc))
                        np.multiply(x_Zt[:, np.newaxis, s0:s1],
                                    f_gt[np.newaxis, :, s0:s1], out=xf_Zgt)
                    with self.context.timer(
                            'Perform sum over t-transitions of xf * gcc'):
                        mmm(1.0, xf_Zgt.reshape((nZ * ng, sc)), 'N',
                            gcc_chunk, 'N', 1.0, chiks_2d)
            else:
                with self.context.timer('Set up gcc and xf'):
                    x_tZ_w = ws['x_work_raw'][:nt_tile * nZ].reshape(
                        (nt_tile, nZ))
                    np.multiply(x_tile, weight, out=x_tZ_w)
                    if same_calc and ng == nG and f_tile.flags.c_contiguous:
                        f_tg = f_tile
                    else:
                        f_tg = ws['f_work_raw'][:nt_tile * ng].reshape(
                            (nt_tile, ng))
                        f_tg[:] = f_tile[:, myslice]
                    g_act = f_tg if (same_calc and ng == nG) else g_tile
                for s0 in range(0, nt_tile, xf_tchunk):
                    s1 = min(s0 + xf_tchunk, nt_tile)
                    sc = s1 - s0
                    with self.context.timer('Set up gcc and xf'):
                        xf_tZg = xf_buf[:sc * nZ * ng].reshape((sc, nZ, ng))
                        np.multiply(x_tZ_w[s0:s1, :, np.newaxis],
                                    f_tg[s0:s1, np.newaxis, :], out=xf_tZg)
                    with self.context.timer(
                            'Perform sum over t-transitions of gcc * xf'):
                        g_slice = g_act[s0:s1]
                        if g_slice.flags.c_contiguous:
                            g_chunk = g_slice
                        else:
                            g_chunk = g_chunk_buf[:sc]
                            g_chunk[:] = g_slice
                        mmm(1.0, g_chunk, 'C', xf_tZg.reshape((sc, nZ * ng)),
                            'N', 1.0, chiks_2d)

    @staticmethod
    def _contract_paw_tile(F_corr, P1h, P2h, h1_sub, h2_sub, out_tG):
        if isinstance(F_corr, MatrixElementPAWCorrectionData):
            F_corr.contract_transitions(P1h, P2h, h1_sub, h2_sub, out_tG)
            return
        # Fallback for plain list F_aGii
        for a, F_Gii in enumerate(F_corr):
            P1_ti = np.ascontiguousarray(P1h[a][h1_sub], dtype=complex)
            P2_ti = np.ascontiguousarray(P2h[a][h2_sub], dtype=complex)
            out_tG += np.einsum('ti,Gij,tj->tG', P1_ti.conj(), F_Gii, P2_ti)

    def _add_integrand(self, matrix_element1, matrix_element2, x_tZ,
                       weight, chiks):
        r"""Add the generalized susceptibility integrand based on distribution.

        This entail performing a sum of transition t and an outer product
        in the plane-wave components G and G',
                    __
                    \
        (...)_k =   /  x_t^μν(ħz) f_kt(G+q) g_kt^*(G'+q)
                    ‾‾
                    t

        where x_t^μν(ħz) is the temporal part of ̄x_KS,GG'^μν(q,ω+iη).
        """
        _add_integrand = self.get_add_integrand_method(chiks.distribution)
        _add_integrand(matrix_element1, matrix_element2, x_tZ, weight, chiks)

    def get_add_integrand_method(self, distribution):
        """_add_integrand seletor."""
        if distribution == 'ZgG':
            _add_integrand = self._add_integrand_ZgG
        elif distribution == 'GZg':
            _add_integrand = self._add_integrand_GZg
        else:
            raise ValueError(f'Invalid distribution {distribution}')
        return _add_integrand

    def _add_integrand_ZgG(self, matrix_element1, matrix_element2, x_tZ,
                           weight, chiks):
        """Add integrand in ZgG distribution.

        Z = global complex frequency index
        g = distributed G plane wave index
        G = global G' plane wave index
        """
        chiks_ZgG = chiks.array
        myslice = chiks.blocks1d.myslice
        nt, nZ = x_tZ.shape
        nG = chiks_ZgG.shape[2]
        ng = chiks_ZgG.shape[1]
        if nt == 0 or nZ == 0 or nG == 0:
            return

        with self.context.timer('Set up gcc and xf'):
            # Set up f_kt(G+q) and g_kt^*(G'+q) collectively on blockcomm
            f_tG = matrix_element1.get_global_array()
            if matrix_element2 is matrix_element1:
                g_tG = f_tG
            else:
                g_tG = matrix_element2.get_global_array()

            if ng == 0:
                return

            # Filter out zero-weight transitions before building xf / mmm
            active = np.flatnonzero(np.any(x_tZ, axis=1))
            if len(active) == 0:
                return
            if len(active) < nt:
                x_Zt = np.ascontiguousarray(weight * x_tZ[active].T)
                f_gt = np.ascontiguousarray(f_tG[active, myslice].T)
                g_act = g_tG[active]
                nt = len(active)
            else:
                x_Zt = np.ascontiguousarray(weight * x_tZ.T)
                f_gt = np.ascontiguousarray(f_tG[:, myslice].T)
                g_act = g_tG

        tchunk = max(16, min(512, (16 * 1024 * 1024) // max(1, nZ * ng * 16)))
        xf_buf = np.empty(nZ * ng * min(tchunk, nt), dtype=complex)
        chiks_2d = chiks_ZgG.reshape((nZ * ng, nG))
        for t0 in range(0, nt, tchunk):
            t1 = min(t0 + tchunk, nt)
            tc = t1 - t0
            with self.context.timer('Set up gcc and xf'):
                gcc_chunk = np.ascontiguousarray(g_act[t0:t1].conj())
                xf_Zgt = xf_buf[:nZ * ng * tc].reshape((nZ, ng, tc))
                np.multiply(x_Zt[:, np.newaxis, t0:t1],
                            f_gt[np.newaxis, :, t0:t1], out=xf_Zgt)

            with self.context.timer(
                    'Perform sum over t-transitions of xf * gcc'):
                mmm(1.0, xf_Zgt.reshape((nZ * ng, tc)), 'N',
                    gcc_chunk, 'N', 1.0, chiks_2d)

    def _add_integrand_GZg(self, matrix_element1, matrix_element2, x_tZ,
                           weight, chiks):
        """Add integrand in GZg distribution.

        G = global G' plane wave index
        Z = global complex frequency index
        g = distributed G plane wave index
        """
        chiks_GZg = chiks.array
        myslice = chiks.blocks1d.myslice
        nt, nZ = x_tZ.shape
        nG = chiks_GZg.shape[0]
        ng = chiks_GZg.shape[2]
        if nt == 0 or nZ == 0 or nG == 0:
            return

        with self.context.timer('Set up gcc and xf'):
            # Set up f_kt(G+q) and g_kt^*(G'+q) collectively on blockcomm
            f_tG = matrix_element1.get_global_array()
            if matrix_element2 is matrix_element1:
                g_tG = f_tG
            else:
                g_tG = matrix_element2.get_global_array()

            if ng == 0:
                return

            # Filter out zero-weight transitions before building xf / mmm
            active = np.flatnonzero(np.any(x_tZ, axis=1))
            if len(active) == 0:
                return
            if len(active) < nt:
                x_tZ = x_tZ[active]
                x_tZ *= weight
                f_tg = np.ascontiguousarray(f_tG[active, myslice])
                if g_tG is f_tG and ng == nG:
                    g_act = f_tg
                else:
                    g_act = np.ascontiguousarray(g_tG[active])
                nt = len(active)
            else:
                x_tZ *= weight
                f_tg = f_tG[:, myslice]
                g_act = g_tG

        tchunk = max(16, min(512, (16 * 1024 * 1024) // max(1, nZ * ng * 16)))
        xf_buf = np.empty((min(tchunk, nt), nZ, ng), dtype=complex)
        chiks_flat = chiks_GZg.reshape((nG, nZ * ng))
        for t0 in range(0, nt, tchunk):
            t1 = min(t0 + tchunk, nt)
            tc = t1 - t0
            with self.context.timer('Set up gcc and xf'):
                xf_tZg = xf_buf[:tc]
                np.multiply(x_tZ[t0:t1, :, np.newaxis],
                            f_tg[t0:t1, np.newaxis, :], out=xf_tZg)

            with self.context.timer(
                    'Perform sum over t-transitions of gcc * xf'):
                g_chunk = np.ascontiguousarray(g_act[t0:t1])
                mmm(1.0, g_chunk, 'C', xf_tZg.reshape((tc, nZ * ng)),
                    'N', 1.0, chiks_flat)

    @timer('Symmetrizing chiks')
    def symmetrize(self, chiks, symmetries):
        """Symmetrize chiks_zGG."""
        if len(symmetries) == 1 and symmetries.sign_s[0] == 1:
            return
        operators = BodySymmetryOperators(symmetries, chiks.qpd)
        # Distribute over frequencies and symmetrize
        nz = len(chiks.zd)
        chiks_ZgG = chiks.array_with_view('ZgG')
        tmp_zGG = chiks.blockdist.distribute_as(chiks_ZgG, nz, 'zGG')
        operators.symmetrize_zGG(tmp_zGG)
        # Distribute over plane waves
        chiks_ZgG[:] = chiks.blockdist.distribute_as(tmp_zGG, nz, 'ZgG')

    @timer('Post processing')
    def post_process(self, chiks):
        """Cast a calculated chiks into a fixed output format."""
        if chiks.distribution != 'ZgG':
            # Always output chiks with distribution 'ZgG'
            chiks = chiks.copy_with_distribution('ZgG')

        if self.gammacentered and not self.qsymmetry.disabled:
            # Reduce the q-centered plane-wave basis used internally to the
            # gammacentered basis
            assert not chiks.qpd.gammacentered  # Internal qpd
            qpd = self.get_pw_descriptor(chiks.q_c)  # External qpd
            chiks = chiks.copy_with_reduced_pd(qpd)

        return chiks

    def get_info_string(self, qpd, nz, spincomponent, nt):
        r"""Get information about the ̄x_KS,GG'^μν(q,z) calculation"""
        from gpaw.utilities.memory import maxrss

        q_c = qpd.q_c
        ecut = qpd.ecut * Hartree
        Asize = nz * qpd.ngmax**2 * 16. / 1024**2 / self.blockcomm.size
        cmem = maxrss() / 1024**2

        isl = ['',
               'Setting up a generalized Kohn-Sham susceptibility calculation '
               'with:',
               f'    Spin component: {spincomponent}',
               f'    q_c: [{q_c[0]}, {q_c[1]}, {q_c[2]}]',
               f'    Number of frequency points: {nz}',
               self.get_band_and_transitions_info_string(self.nbands, nt),
               '',
               self.get_basic_info_string(),
               '',
               'Plane-wave basis of the generalized Kohn-Sham susceptibility:',
               f'    Planewave cutoff: {ecut}',
               f'    Number of planewaves: {qpd.ngmax}',
               '    Memory estimates:',
               f'        A_zGG: {Asize} M / cpu',
               f'        Memory usage before allocation: {cmem} M / cpu',
               '',
               f'{ctime()}']

        return '\n'.join(isl)


class ChiKSCalculator(GeneralizedSuscetibilityCalculator):
    r"""Calculator class for the four-component Kohn-Sham susceptibility tensor

    For collinear systems in absence of spin-orbit coupling,
    see [PRB 103, 245110 (2021)],
                              __  __   __
                           1  \   \    \
    χ_KS,GG'^μν(q,ω+iη) =  ‾  /   /    /   σ^μ_ss' σ^ν_s's (f_nks - f_n'k+qs')
                           V  ‾‾  ‾‾   ‾‾
                              k   n,n' s,s'
                                        n_nks,n'k+qs'(G+q) n_n'k+qs',nks(-G'-q)
                                      x ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
                                            ħω - (ε_n'k+qs' - ε_nks) + iħη

    where the matrix elements

    n_nks,n'k+qs'(G+q) = <nks| e^-i(G+q)r |n'k+qs'>

    are the plane-wave pair densities of each transition.
    """

    def create_matrix_element_calculators(self):
        pair_density_calc = NewPairDensityCalculator(self.gs, self.context)
        return pair_density_calc, pair_density_calc


class SelfEnhancementCalculator(GeneralizedSuscetibilityCalculator):
    r"""Calculator class for the transverse magnetic self-enhancement function.

    For collinear systems in absence of spin-orbit coupling,
    see [publication in preparation],
                           __  __   __
                        1  \   \    \
    Ξ_GG'^++(q,ω+iη) =  ‾  /   /    /   σ^+_ss' σ^-_s's (f_nks - f_n'k+qs')
                        V  ‾‾  ‾‾   ‾‾
                           k   n,n' s,s'
                                      n_nks,n'k+qs'(G+q) W^⟂_n'k+qs',nks(-G'-q)
                                    x ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
                                           ħω - (ε_n'k+qs' - ε_nks) + iħη

    where the matrix elements

    n_nks,n'k+qs'(G+q) = <nks| e^-i(G+q)r |n'k+qs'>

    and

    W^⟂_(nks,n'k+qs')(G+q) = <ψ_nks| e^-i(G+q)r f_LDA^-+(r) |ψ_n'k+qs'>

    are the plane-wave pair densities and transverse magnetic pair potentials
    respectively.
    """

    def __init__(self, gs: ResponseGroundStateAdapter, context=None,
                 rshelmax: int = -1,
                 rshewmin: float | None = None,
                 qsymmetry: QSymmetryInput = True,
                 **kwargs):
        """Construct the SelfEnhancementCalculator.

        Parameters
        ----------
        rshelmax : int
            The maximum index l (l < 6) to use in the expansion of the
            xc-kernel f_LDA^-+(r) into real spherical harmonics for the PAW
            correction.
        rshewmin : float or None
            If None, f_LDA^-+(r) will be fully expanded up to the chosen lmax.
            Given as a float (0 < rshewmin < 1), rshewmin indicates what
            coefficients to use in the expansion. If any (l,m) coefficient
            contributes with less than a fraction of rshewmin on average, it
            will not be included.
        """
        self.rshelmax = rshelmax
        self.rshewmin = rshewmin

        qsymmetry = QSymmetryAnalyzer.from_input(qsymmetry)
        super().__init__(gs, context=context,
                         qsymmetry=QSymmetryAnalyzer(
                             point_group=qsymmetry.point_group,
                             time_reversal=False),
                         **kwargs)

    def create_matrix_element_calculators(self):
        pair_density_calc = NewPairDensityCalculator(self.gs, self.context)
        pair_potential_calc = TransversePairPotentialCalculator(
            self.gs, self.context,
            rshelmax=self.rshelmax,
            rshewmin=self.rshewmin)
        return pair_density_calc, pair_potential_calc

    def _set_up_internals(self, spincomponent, *args, **kwargs):
        # For now, we are hardcoded to use the transverse pair potential,
        # calculating Ξ^++ corresponding to χ^+-
        assert spincomponent == '+-'
        return super()._set_up_internals(spincomponent, *args, **kwargs)


def get_ecut_to_encompass_centered_sphere(q_v, ecut):
    """Calculate the minimal ecut which results in a q-centered plane wave
    basis containing all the reciprocal lattice vectors G, which lie inside a
    specific gamma-centered sphere:

    |G|^2 < 2 * ecut
    """
    q = np.linalg.norm(q_v)
    ecut += q * (np.sqrt(2 * ecut) + q / 2)

    return ecut


def get_temporal_part(spincomponent, hz_z, kptpair, bandsummation):
    """Get the temporal part of a (causal linear) susceptibility, x_t^μν(ħz).
    """
    _get_temporal_part = create_get_temporal_part(bandsummation)
    return _get_temporal_part(spincomponent, hz_z, kptpair)


def create_get_temporal_part(bandsummation):
    """Creator component, deciding how to calculate the temporal part"""
    if bandsummation == 'double':
        return get_double_temporal_part
    elif bandsummation == 'pairwise':
        return get_pairwise_temporal_part
    raise ValueError(bandsummation)


def get_double_temporal_part(spincomponent, hz_z, kptpair):
    r"""Get:

                 σ^μ_ss' σ^ν_s's (f_nks - f_n'k's')
    x_t^μν(ħz) = ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
                      ħz - (ε_n'k's' - ε_nks)
    """
    # Calculate σ^μ_ss' σ^ν_s's
    s1_myt, s2_myt = kptpair.get_local_spin_indices()
    scomps_myt = get_smat_components(spincomponent, s1_myt, s2_myt)
    # Calculate nominator
    nom_myt = -scomps_myt * kptpair.df_myt  # df = (f_n'k's' - f_nks)
    deps_myt = kptpair.deps_myt  # dε = (ε_n'k's' - ε_nks)
    x_mytZ = np.zeros((len(deps_myt), len(hz_z)), dtype=complex)
    active = nom_myt != 0.0
    if np.any(active):
        denom = hz_z[np.newaxis] - deps_myt[active, np.newaxis]
        reg = (kptpair.get_local_intraband_mask()[active]
               & (np.abs(deps_myt[active]) < 1e-8))
        if np.any(reg):
            denom[reg] = 1.0
        x_mytZ[active] = nom_myt[active, np.newaxis] / denom
    return x_mytZ


def get_pairwise_temporal_part(spincomponent, hz_z, kptpair):
    r"""Get:

                 /
                 | σ^μ_ss' σ^ν_s's (f_nks - f_n'k's')
    x_t^μν(ħz) = | ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
                 |      ħz - (ε_n'k's' - ε_nks)
                 \
                                                               \
                            σ^μ_s's σ^ν_ss' (f_nks - f_n'k's') |
                   - δ_n'>n ‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾ |
                                 ħz + (ε_n'k's' - ε_nks)       |
                                                               /
    """
    n1_myt, n2_myt = kptpair.get_local_band_indices()
    s1_myt, s2_myt = kptpair.get_local_spin_indices()
    scomps1_myt = get_smat_components(spincomponent, s1_myt, s2_myt)
    scomps2_myt = get_smat_components(spincomponent, s2_myt, s1_myt)
    df_myt = kptpair.df_myt  # df = (f_n'k's' - f_nks)
    nom1_myt = -scomps1_myt * df_myt
    nom2_myt = np.where(n2_myt > n1_myt, -scomps2_myt * df_myt, 0.0)

    deps_myt = kptpair.deps_myt  # dε = (ε_n'k's' - ε_nks)
    x_mytZ = np.zeros((len(deps_myt), len(hz_z)), dtype=complex)
    reg_mask = (kptpair.get_local_intraband_mask()
                & (np.abs(deps_myt) < 1e-8))

    m1 = nom1_myt != 0.0
    if np.any(m1):
        denom1 = hz_z[np.newaxis] - deps_myt[m1, np.newaxis]
        reg1 = reg_mask[m1]
        if np.any(reg1):
            denom1[reg1] = 1.0
        x_mytZ[m1] = nom1_myt[m1, np.newaxis] / denom1

    m2 = nom2_myt != 0.0
    if np.any(m2):
        denom2 = hz_z[np.newaxis] + deps_myt[m2, np.newaxis]
        reg2 = reg_mask[m2]
        if np.any(reg2):
            denom2[reg2] = 1.0
        x_mytZ[m2] -= nom2_myt[m2, np.newaxis] / denom2

    return x_mytZ


def regularize_intraband_transitions(denom_mytx, kptpair):
    """Regularize the denominator of the temporal part in case of degeneracy.

    If the q-vector connects two symmetrically equivalent k-points inside a
    band, the occupation differences vanish and we regularize the denominator.

    NB: In principle there *should* be a contribution from the intraband
    transitions, but this is left for future work for now."""
    intraband_myt = kptpair.get_local_intraband_mask()
    degenerate_myt = np.abs(kptpair.deps_myt) < 1e-8
    denom_mytx[intraband_myt & degenerate_myt, ...] = 1.


def get_smat_components(spincomponent, s1_t, s2_t):
    """Calculate σ^μ_ss' σ^ν_s's for spincomponent (μν)."""
    smatmu = smat(spincomponent[0])
    smatnu = smat(spincomponent[1])
    return smatmu[s1_t, s2_t] * smatnu[s2_t, s1_t]


def smat(spinrot):
    if spinrot == '0':
        return np.array([[1, 0], [0, 1]])
    elif spinrot == 'u':
        return np.array([[1, 0], [0, 0]])
    elif spinrot == 'd':
        return np.array([[0, 0], [0, 1]])
    elif spinrot == '-':
        return np.array([[0, 0], [1, 0]])
    elif spinrot == '+':
        return np.array([[0, 1], [0, 0]])
    elif spinrot == 'z':
        return np.array([[1, 0], [0, -1]])
    else:
        raise ValueError(spinrot)
