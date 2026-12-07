from math import pi

import numpy as np
from ase.dft.kpoints import monkhorst_pack
from ase.units import Ha

from gpaw.cgpaw import evaluate_mpa_poly
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.response.dielectric_calculator import DielectricFunctionCalculator
from gpaw.response.hilbert import GWHilbertTransforms
from gpaw.response.mpa_interpolation import RESolver
from gpaw.response.q0_correction import Q0Correction
from gpaw.utilities.blas import mmm


class GammaIntegrationMode:
    def __init__(self, gamma_integration):
        if isinstance(gamma_integration, GammaIntegrationMode):
            self.type = gamma_integration.type
            self.reduced = gamma_integration.reduced
            self._N = gamma_integration._N
            return

        defaults = {'sphere': {'type': 'sphere'},
                    'reciprocal': {'type': 'reciprocal'},
                    'reciprocal2D': {'type': 'reciprocal', 'reduced': True},
                    '1BZ': {'type': '1BZ'},
                    '1BZ2D': {'type': '1BZ', 'reduced': True},
                    'WS': {'type': 'WS'}}

        if isinstance(gamma_integration, int):
            raise TypeError("gamma_integration=INT is no longer supported. "
                            "Please start using the new notations, as is given"
                            " in the documentation in gpaw/response/g0w0.py"
                            " of __init__ of class G0W0.")

        if isinstance(gamma_integration, str):
            gamma_integration = defaults[gamma_integration]

        self.type = gamma_integration['type']
        self.reduced = gamma_integration.get('reduced', False)
        self._N = gamma_integration.get('N', 100)

        if self.type not in {'sphere', 'reciprocal', '1BZ', 'WS'}:
            raise TypeError('type in gamma_integration should be one of sphere'
                            ', reciprocal, 1BZ, or WS.')

        if not self.is_numerical:
            if gamma_integration.get('reduced', False):
                raise TypeError('reduced key being True is only supported for '
                                'type reciprocal or 1BZ.')

    def __repr__(self):
        return f'type: {self.type} reduced: {self.reduced}'

    @property
    def is_analytical(self):
        return self.type == 'sphere'

    @property
    def is_numerical(self):
        return self.type in {'reciprocal', '1BZ'}

    @property
    def is_Wigner_Seitz(self):
        return self.type == 'WS'

    @property
    def to_1bz(self):
        return self.type == '1BZ'

    @property
    def N(self):
        return self._N


class QPointDescriptor(KPointDescriptor):

    @staticmethod
    def from_gs(gs):
        kd, atoms = gs.kd, gs.atoms
        # Find q-vectors and weights in the IBZ:
        assert -1 not in kd.bz2bz_ks
        offset_c = 0.5 * ((kd.N_c + 1) % 2) / kd.N_c
        bzq_qc = monkhorst_pack(kd.N_c) + offset_c
        qd = KPointDescriptor(bzq_qc)
        qd.set_symmetry(atoms, kd.symmetry)
        return qd


def initialize_w_calculator(chi0calc, context, *,
                            coulomb,
                            xc='RPA',  # G0W0Kernel arguments
                            mpa=None, E0=Ha, eta=None,
                            integrate_gamma=GammaIntegrationMode('sphere'),
                            q0_correction=False):
    """Initialize a WCalculator from a Chi0Calculator.

    Parameters
    ----------
    chi0calc : Chi0Calculator
    xc : str
        Kernel to use when including vertex corrections.

    Remaining arguments: See WCalculator
    """
    from gpaw.response.g0w0_kernels import G0W0Kernel

    gs = chi0calc.gs
    qd = QPointDescriptor.from_gs(gs)

    xckernel = G0W0Kernel(xc=xc, ecut=chi0calc.chi0_body_calc.ecut,
                          gs=gs, qd=qd,
                          context=context)

    kwargs = dict()
    if mpa:
        wcalc_cls = MPACalculator
        kwargs['mpa'] = mpa
    else:
        wcalc_cls = WCalculator

    return wcalc_cls(gs, context, qd=qd,
                     coulomb=coulomb, xckernel=xckernel,
                     integrate_gamma=integrate_gamma, eta=eta,
                     q0_correction=q0_correction, **kwargs)


class WBaseCalculator():

    def __init__(self, gs, context, *, qd,
                 coulomb, xckernel,
                 integrate_gamma=GammaIntegrationMode('sphere'),
                 eta=None,
                 q0_correction=False):
        """
        Base class for W Calculator including basic initializations and Gamma
        Gamma handling.

        Parameters
        ----------
        gs : ResponseGroundStateAdapter
        context : ResponseContext
        qd : QPointDescriptor
        coulomb : CoulombKernel
        xckernel : G0W0Kernel
        integrate_gamma: GammaIntegrationMode
        q0_correction : bool
            Analytic correction to the q=0 contribution applicable to 2D
            systems.
        """
        self.gs = gs
        self.context = context
        self.qd = qd
        self.coulomb = coulomb
        self.xckernel = xckernel
        self.integrate_gamma = integrate_gamma
        self.eta = eta
        self._wstc_cache = {}

        if q0_correction:
            assert self.coulomb.truncation == '2D'
            self.q0_corrector = Q0Correction(
                cell_cv=self.gs.gd.cell_cv,
                bzk_kc=self.gs.kd.bzk_kc,
                N_c=self.qd.N_c)

            npts_c = self.q0_corrector.npts_c
            self.context.print('Applying analytical 2D correction to W:',
                               flush=False)
            self.context.print('    Evaluating Gamma point contribution to W '
                               + 'on a %dx%dx%d grid' % tuple(npts_c))
        else:
            self.q0_corrector = None

    def get_wstc(self, cell_cv, N_c):
        """Return a cached WignerSeitzTruncatedCoulomb for (cell_cv, N_c)."""
        key = (tuple(np.round(np.asarray(cell_cv, dtype=float).ravel(), 12)),
               tuple(int(x) for x in N_c))
        wstc = self._wstc_cache.get(key)
        if wstc is None:
            from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb
            wstc = WignerSeitzTruncatedCoulomb(cell_cv, N_c)
            self._wstc_cache[key] = wstc
        return wstc

    def get_V0sqrtV0(self, chi0):
        """
        Integrated Coulomb kernels.
        """
        V0 = None
        sqrtV0 = None
        if self.integrate_gamma.is_numerical:
            reduced = self.integrate_gamma.reduced
            tofirstbz = self.integrate_gamma.to_1bz
            N = self.integrate_gamma.N
            V0, sqrtV0 = self.coulomb.integrated_kernel(qpd=chi0.qpd,
                                                        reduced=reduced,
                                                        tofirstbz=tofirstbz,
                                                        N=N)
        elif self.integrate_gamma.is_analytical:
            if chi0.optical_limit:
                # The volume of reciprocal cell occupied by a single q-point
                bzvol = (2 * np.pi)**3 / self.gs.volume / self.qd.nbzkpts
                # Radius of a sphere with a volume of the bzvol above
                Rq0 = (3 * bzvol / (4 * np.pi))**(1. / 3.)
                # Analytical integral of Coulomb interaction over the sphere
                # defined above centered at q=0.
                # V0 = 1/|bzvol| int_bzvol dq 4 pi / |q^2|
                V0 = 16 * np.pi**2 * Rq0 / bzvol
                # Analytical integral of square root of Coulomb interaction
                # over the same sphere
                # sqrtV0 = 1/|bzvol| int_bzvol dq sqrt(4 pi / |q^2|)
                sqrtV0 = (4 * np.pi)**(1.5) * Rq0**2 / bzvol / 2
        else:
            raise KeyError('Unknown integrate_gamma option:'
                           f'{self.integrate_gamma}.')
        return V0, sqrtV0

    def apply_gamma_correction(self, W_GG, einv_GG, V0, sqrtV0, sqrtV_G):
        """
        Replacing q=0, (G,G')= (0,0), (0,:), (:,0) with corresponding
        matrix elements calculated with an average of the (diverging)
        Coulomb interaction.
        XXX: Understand and document exact expressions
        """
        W_GG[0, 0] = einv_GG[0, 0] * V0
        W_GG[0, 1:] = einv_GG[0, 1:] * sqrtV_G[1:] * sqrtV0
        W_GG[1:, 0] = einv_GG[1:, 0] * sqrtV0 * sqrtV_G[1:]


class WCalculator(WBaseCalculator):
    def get_HW_model(self, chi0, fxc_mode, only_correlation=True):
        assert only_correlation
        W_WgG = self.calculate_W_WgG(chi0,
                                     fxc_mode=fxc_mode,
                                     only_correlation=True)
        # HT used to calculate convulution between time-ordered G and W
        hilbert_transform = GWHilbertTransforms(chi0.wd.omega_w, self.eta)
        with self.context.timer('Hilbert'):
            HW_swgG = hilbert_transform.transform_inplace_pair(W_WgG)

        factor = 1.0 / (self.qd.nbzkpts * 2 * pi * self.gs.volume)
        return FullFrequencyHWModel(chi0.wd, HW_swgG, factor)

    def calculate_W_WgG(self, chi0,
                        fxc_mode='GW',
                        only_correlation=False):
        """Calculate the screened interaction in W_wGG or W_WgG representation.

        Additional Parameters
        ----------
        only_correlation: bool
             if true calculate Wc otherwise calculate full W
        out_dist: str
             specifices output distribution of W array (wGG or WgG)
        """
        W_wGG = self.calculate_W_wGG(chi0, fxc_mode,
                                     only_correlation=only_correlation)

        if chi0.qpd.ngmax == 0:
            return np.empty((chi0.body.nw, 0, 0), dtype=complex)
        W_WgG = chi0.body.blockdist.distribute_as(W_wGG, chi0.body.nw, 'WgG')
        return W_WgG

    def calculate_W_wGG(self, chi0, fxc_mode='GW',
                        only_correlation=False):
        """In-place calculation of the screened interaction."""
        dfc = DielectricFunctionCalculator(chi0, self.coulomb,
                                           self.xckernel, fxc_mode)
        self.context.timer.start('Dyson eq.')

        # Complete collective XC-kernel evaluation and input redistribution
        # on all ranks first; frequency-idle ranks then exit without
        # allocating dense (nG, nG) workspaces or V_GG outer products.
        if dfc.mode != 'GW':
            _ = dfc.fxc_GG
        einv_wGG = dfc.get_epsinv_wGG(only_correlation=False)
        if dfc.wblocks.nlocal == 0:
            self.context.timer.stop('Dyson eq.')
            return einv_wGG

        if self.integrate_gamma.is_Wigner_Seitz:
            wstc = self.get_wstc(chi0.qpd.gd.cell_cv, dfc.coulomb.N_c)
            sqrtV_G = wstc.get_potential(chi0.qpd)**0.5
            V0, sqrtV0 = None, None
        else:
            sqrtV_G = dfc.sqrtV_G
            V0, sqrtV0 = self.get_V0sqrtV0(chi0)

        nG = chi0.qpd.ngmax
        if only_correlation and self.q0_corrector is None:
            W_wGG = einv_wGG
        else:
            W_wGG = np.empty_like(einv_wGG)

        use_q0_corr = (
            self.q0_corrector is not None and chi0.optical_limit)
        gamma_corr = (
            not use_q0_corr
            and ((self.integrate_gamma.is_analytical and chi0.optical_limit)
                 or self.integrate_gamma.is_numerical))
        for iw, (einv_GG, W_GG) in enumerate(zip(einv_wGG, W_wGG)):
            # If only_correlation = True function spits out
            # W^c = sqrt(V)(epsinv - delta_GG')sqrt(V). However, full epsinv
            # is still needed for q0_corrector.
            if gamma_corr and nG > 0:
                einvt_00 = einv_GG[0, 0] - (1.0 if only_correlation else 0.0)
                einvt_0G = einv_GG[0, 1:].copy()
                einvt_G0 = einv_GG[1:, 0].copy()
            if W_GG is not einv_GG:
                W_GG[:] = einv_GG
            if only_correlation and nG > 0:
                W_GG.flat[::nG + 1] -= 1.0
            W_GG *= sqrtV_G[:, np.newaxis]
            W_GG *= sqrtV_G
            if self.q0_corrector is not None and chi0.optical_limit:
                W = dfc.wblocks.a + iw
                self.q0_corrector.add_q0_correction(chi0.qpd, W_GG,
                                                    einv_GG,
                                                    chi0.chi0_WxvG[W],
                                                    chi0.chi0_Wvv[W],
                                                    sqrtV_G)

                # The q0 correction returns only correlation results
                # and thus we add the Coulomb interaction here manually
                if not only_correlation and nG > 0:
                    W_GG[0, 0] += V0
                    if nG > 1:
                        diag_idx = np.arange(1, nG)
                        W_GG[diag_idx, diag_idx] += sqrtV_G[1:]**2

            elif gamma_corr and nG > 0:
                W_GG[0, 0] = einvt_00 * V0
                W_GG[0, 1:] = einvt_0G * sqrtV_G[1:] * sqrtV0
                W_GG[1:, 0] = einvt_G0 * sqrtV0 * sqrtV_G[1:]

        self.context.timer.stop('Dyson eq.')
        return W_wGG

    def dyson_and_W_new(self, iq, q_c, chi0, ecut, coulomb):
        # assert not self.do_GW_too
        assert ecut == chi0.qpd.ecut
        assert self.fxc_mode == 'GW'
        assert not np.allclose(q_c, 0)

        nW = len(self.wd)
        nG = chi0.qpd.ngmax

        from gpaw.response.wgg import Grid

        WGG = (nW, nG, nG)
        WgG_grid = Grid(
            comm=self.blockcomm,
            shape=WGG,
            cpugrid=(1, self.blockcomm.size, 1))
        assert chi0.chi0_wGG.shape == WgG_grid.myshape

        my_gslice = WgG_grid.myslice[1]

        dielectric_WgG = chi0.chi0_wGG  # XXX
        for iw, chi0_GG in enumerate(chi0.chi0_wGG):
            sqrtV_G = coulomb.sqrtV(chi0.qpd, q_v=None)
            e_GG = np.eye(nG) - chi0_GG * sqrtV_G * sqrtV_G[:, np.newaxis]
            e_gG = e_GG[my_gslice]

            dielectric_WgG[iw, :, :] = e_gG

        wgg_grid = Grid(comm=self.blockcomm, shape=WGG)

        dielectric_wgg = wgg_grid.zeros(dtype=complex)
        WgG_grid.redistribute(wgg_grid, dielectric_WgG, dielectric_wgg)

        assert np.allclose(dielectric_wgg, dielectric_WgG)

        wgg_grid.invert_inplace(dielectric_wgg)

        wgg_grid.redistribute(WgG_grid, dielectric_wgg, dielectric_WgG)
        inveps_WgG = dielectric_WgG

        self.context.timer.start('Dyson eq.')

        for iw, inveps_gG in enumerate(inveps_WgG):
            inveps_gG -= np.identity(nG)[my_gslice]
            thing_GG = sqrtV_G * sqrtV_G[:, np.newaxis]
            inveps_gG *= thing_GG[my_gslice]

        W_WgG = inveps_WgG
        Wp_wGG = W_WgG.copy()
        Wm_wGG = W_WgG.copy()
        return chi0.qpd, Wm_wGG, Wp_wGG  # not Hilbert transformed yet


class HWModel:
    """
        Hilbert Transformed W Model.
    """

    def get_HW(self, omega, occ):
        """
            Get Hilbert transformed W at frequency omega.

            occ: The occupation number for the orbital of the Greens function.
        """
        raise NotImplementedError

    def contract_HW(self, deps_m, occ_m, n_mG, myslice):
        """Contract HW with pair densities for a batch of band pairs.

        Returns sigma_m and dsigma_m with

            sigma_m[m] = n_mG[m, myslice] @ S_gG @ n_mG[m].conj(),

        (zero for indices where get_HW has no data)
        """
        sigma_m = np.zeros(len(deps_m), complex)
        dsigma_m = np.zeros(len(deps_m), complex)
        for m, (deps, f) in enumerate(zip(deps_m, occ_m)):
            S_GG, dSdw_GG = self.get_HW(deps, f)
            if S_GG is None:
                continue
            myn_G = n_mG[m, myslice]
            nc_G = n_mG[m].conj()
            sigma_m[m] = myn_G @ S_GG @ nc_G
            dsigma_m[m] = myn_G @ dSdw_GG @ nc_G
        return sigma_m, dsigma_m


class FullFrequencyHWModel(HWModel):
    def __init__(self, wd, HW_swgG, factor):
        self.wd = wd
        self.HW_swgG = HW_swgG
        self.factor = factor

    def _get_signs_and_indices(self,
                               omega: float | np.ndarray,
                               occ: float | np.ndarray):
        # For more information about how fsign and wsign works, see
        # https://backend.orbit.dtu.dk/ws/portalfiles/portal/93075765/hueser_PhDthesis.pdf
        # eq. 2.2 endind up to eq. 2.11
        # Effectively, the symmetry of time ordered W is used,
        # i.e. W(w) = -W(-w). To allow that data is only stored for w>=0.
        # Hence, the interpolation happends always to the positive side, but
        # the information of true w is keps tract using wsign.
        # In addition, whether the orbital in question at G is occupied or
        # unoccupied, which then again affects, which Hilbert transform of
        # W is chosen, is kept track with fsign.
        fsign = np.sign(2 * np.asarray(occ) - 1)
        wsign = np.sign(omega + 1e-15)
        o = np.abs(omega)
        # Pick +i*eta or -i*eta:
        s = (1 + wsign * np.sign(-fsign)).astype(int) // 2
        w = self.wd.get_floor_index(o, safe=False)
        return wsign, s, w, o

    def get_HW(self, omega: float, occ: float):
        wsign, s, w, o = self._get_signs_and_indices(omega, occ)
        wd = self.wd
        # Interpolation indexes w + 1, therefore - 2 here
        if w > len(wd) - 2:
            return None, None

        o1 = wd.omega_w[w]
        o2 = wd.omega_w[w + 1]

        C1_gG = self.HW_swgG[s][w]
        C2_gG = self.HW_swgG[s][w + 1]
        p = self.factor * wsign

        sigma_gG = ((o - o1) * C2_gG + (o2 - o) * C1_gG) / (o2 - o1)
        dsigma_gG = wsign * (C2_gG - C1_gG) / (o2 - o1)
        return -1j * p * sigma_gG, -1j * p * dsigma_gG

    def contract_HW(self, deps_m, occ_m, n_mG, myslice):
        # Efficient contraction of HW with pair densities
        # which avoids explicit construction of sigma_gG and dsigma_gG
        M = len(deps_m)
        sigma_m = np.zeros(M, complex)
        dsigma_m = np.zeros(M, complex)
        if M == 0:
            return sigma_m, dsigma_m

        nG = n_mG.shape[1]
        max_bytes = 64 * 1024 * 1024
        chunk = max(1, max_bytes // max(1, nG * 16))
        if M > chunk:
            for m0 in range(0, M, chunk):
                m1 = min(m0 + chunk, M)
                s_sub, ds_sub = self.contract_HW(
                    deps_m[m0:m1], occ_m[m0:m1], n_mG[m0:m1], myslice)
                sigma_m[m0:m1] = s_sub
                dsigma_m[m0:m1] = ds_sub
            return sigma_m, dsigma_m

        wd = self.wd
        wsign_m, s_m, w_m, o_m = self._get_signs_and_indices(deps_m, occ_m)

        myn_mg = n_mG[:, myslice]
        nG_loc = myn_mg.shape[1]

        # Interpolation indexes w + 1, therefore - 2 here
        valid_m = (w_m <= len(wd) - 2)

        # Sort bands by w_m within each branch so every active frequency
        # grid point HW_swgG[s][wg] is contracted in one contiguous GEMM
        # across both [wg - 1, wg] (upper) and [wg, wg + 1] (lower) brackets.
        Y_buf = None
        for s in range(len(self.HW_swgG)):
            valid_idx = np.flatnonzero(valid_m & (s_m == s))
            if len(valid_idx) == 0:
                continue

            order = np.argsort(w_m[valid_idx], kind='mergesort')
            sorted_idx = valid_idx[order]
            sorted_w = w_m[sorted_idx]
            full_slice = (nG_loc == nG and myslice.start == 0)
            if full_slice:
                myn_s = np.ascontiguousarray(n_mG[sorted_idx], dtype=complex)
                nc_s = myn_s.conj()
            else:
                myn_s = np.ascontiguousarray(myn_mg[sorted_idx], dtype=complex)
                nc_s = np.ascontiguousarray(n_mG[sorted_idx], dtype=complex)
                np.conj(nc_s, out=nc_s)

            unique_w, starts, counts = np.unique(
                sorted_w, return_index=True, return_counts=True)
            ranges = {int(w): (int(st), int(st + cnt))
                      for w, st, cnt in zip(unique_w, starts, counts)}
            active_wg = sorted({int(w) for w in unique_w}
                               | {int(w) + 1 for w in unique_w})

            N_s = len(sorted_idx)
            x1_all = np.empty(N_s, dtype=complex)
            x2_all = np.empty(N_s, dtype=complex)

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

                nc_blk = p2 - p0
                if nG_loc == 0 or nG == 0:
                    dots = np.zeros(nc_blk, dtype=complex)
                else:
                    if Y_buf is None or Y_buf.shape[0] < nc_blk:
                        Y_buf = np.empty((nc_blk, nG), dtype=complex)
                    Y = Y_buf[:nc_blk]
                    HW_wg = np.ascontiguousarray(
                        self.HW_swgG[s][wg], dtype=complex)
                    mmm(1.0, myn_s[p0:p2], 'N', HW_wg, 'N', 0.0, Y)
                    dots = np.einsum('rG,rG->r', Y, nc_s[p0:p2])

                if p1 > p0:
                    x2_all[p0:p1] = dots[:p1 - p0]
                if p2 > p1:
                    x1_all[p1:p2] = dots[p1 - p0:]

            o1_s = wd.omega_w[sorted_w]
            o2_s = wd.omega_w[sorted_w + 1]
            inv_do = 1.0 / (o2_s - o1_s)
            wsign_s = wsign_m[sorted_idx]
            p_s = -1j * self.factor * wsign_s * inv_do
            o_s = o_m[sorted_idx]
            sigma_m[sorted_idx] = p_s * (
                (o_s - o1_s) * x2_all + (o2_s - o_s) * x1_all)
            dsigma_m[sorted_idx] = p_s * wsign_s * (x2_all - x1_all)

        return sigma_m, dsigma_m


class MPAHWModel(HWModel):
    _supports_mpa_batch_queue = True

    def __init__(self, W_nGG, omegat_nGG, eta, factor, *,
                 pole_last: bool = False):
        if pole_last:
            self.W_GGp = np.ascontiguousarray(W_nGG, dtype=complex)
            self.omegat_GGp = np.ascontiguousarray(omegat_nGG, dtype=complex)
        else:
            self.W_GGp = np.ascontiguousarray(
                np.moveaxis(np.asarray(W_nGG, dtype=complex), 0, -1))
            self.omegat_GGp = np.ascontiguousarray(
                np.moveaxis(np.asarray(omegat_nGG, dtype=complex), 0, -1))
        self.eta = float(eta)
        self.factor = float(factor)

    def get_HW(self, omega, occ):
        x_GG = np.empty(self.omegat_GGp.shape[:2], dtype=complex)
        dx_GG = np.empty(self.omegat_GGp.shape[:2], dtype=complex)
        evaluate_mpa_poly(x_GG, dx_GG, float(omega), float(occ),
                          self.omegat_GGp, self.W_GGp,
                          self.eta, self.factor, 1)

        return x_GG.conj(), dx_GG.conj()  # Why do we have to do a conjugate

    def contract_HW(self, deps_m, occ_m, n_mG, myslice):
        M = len(deps_m)
        sigma_m = np.empty(M, dtype=complex)
        dsigma_m = np.empty(M, dtype=complex)
        if M == 0:
            return sigma_m, dsigma_m
        nG = n_mG.shape[1]
        g_start, g_stop, g_step = myslice.indices(nG)
        if g_step == 1 and (g_stop - g_start) == self.omegat_GGp.shape[0]:
            # Transition-major C++ contraction: skips Python transposes and
            # shares one SoA buffer between n_Gm and myn_gm.
            if (isinstance(n_mG, np.ndarray)
                    and n_mG.dtype == np.complex128
                    and n_mG.flags.c_contiguous):
                deps_arr = np.ascontiguousarray(deps_m, dtype=float)
                occ_arr = np.ascontiguousarray(occ_m, dtype=float)
                evaluate_mpa_poly(
                    sigma_m, dsigma_m, deps_arr, occ_arr,
                    n_mG, self.omegat_GGp, self.W_GGp,
                    self.eta, self.factor, g_start, g_stop)
                return sigma_m, dsigma_m
            max_bytes = 64 * 1024 * 1024
            chunk = max(1, max_bytes // max(1, nG * 16))
            for m0 in range(0, M, chunk):
                m1 = min(m0 + chunk, M)
                deps_arr = np.ascontiguousarray(deps_m[m0:m1], dtype=float)
                occ_arr = np.ascontiguousarray(occ_m[m0:m1], dtype=float)
                n_arr = np.ascontiguousarray(n_mG[m0:m1], dtype=complex)
                evaluate_mpa_poly(
                    sigma_m[m0:m1], dsigma_m[m0:m1], deps_arr, occ_arr,
                    n_arr, self.omegat_GGp, self.W_GGp,
                    self.eta, self.factor, g_start, g_stop)
            return sigma_m, dsigma_m

        full_slice = (myslice.start == 0 and myslice.stop == nG)
        max_bytes = 64 * 1024 * 1024
        chunk = max(1, max_bytes // max(1, nG * 16))
        if M > chunk:
            for m0 in range(0, M, chunk):
                m1 = min(m0 + chunk, M)
                deps_arr = np.ascontiguousarray(deps_m[m0:m1], dtype=float)
                occ_arr = np.ascontiguousarray(occ_m[m0:m1], dtype=float)
                n_Gm = np.ascontiguousarray(n_mG[m0:m1].T, dtype=complex)
                myn_gm = (n_Gm if full_slice else np.ascontiguousarray(
                    n_mG[m0:m1, myslice].T, dtype=complex))
                s_sub = np.empty(m1 - m0, dtype=complex)
                ds_sub = np.empty(m1 - m0, dtype=complex)
                evaluate_mpa_poly(
                    s_sub, ds_sub, deps_arr, occ_arr,
                    myn_gm, n_Gm, self.omegat_GGp, self.W_GGp,
                    self.eta, self.factor)
                sigma_m[m0:m1] = s_sub
                dsigma_m[m0:m1] = ds_sub
            return sigma_m, dsigma_m
        deps_arr = np.ascontiguousarray(deps_m, dtype=float)
        occ_arr = np.ascontiguousarray(occ_m, dtype=float)
        n_Gm = np.ascontiguousarray(n_mG.T, dtype=complex)
        myn_gm = (n_Gm if full_slice else np.ascontiguousarray(
            n_mG[:, myslice].T, dtype=complex))
        evaluate_mpa_poly(sigma_m, dsigma_m, deps_arr, occ_arr,
                          myn_gm, n_Gm, self.omegat_GGp, self.W_GGp,
                          self.eta, self.factor)
        return sigma_m, dsigma_m


def _transpose_WgG(blockcomm, A_pgG: np.ndarray, nG: int) -> np.ndarray:
    """Transpose (npoles, myng, nG) across (G, G') directly in WgG layout."""
    if blockcomm.size == 1:
        return np.ascontiguousarray(np.transpose(A_pgG, (0, 2, 1)))

    size = blockcomm.size
    npoles, myng, nG_in = A_pgG.shape
    assert nG_in == nG
    out_pgG = np.empty((npoles, myng, nG), dtype=A_pgG.dtype)
    if npoles == 0 or nG == 0:
        return out_pgG

    blocksize = (nG + size - 1) // size
    ranges = []
    counts_r = []
    for r in range(size):
        ra = min(r * blocksize, nG)
        rb = min(ra + blocksize, nG)
        ranges.append((ra, rb))
        counts_r.append(rb - ra)

    pchunk = max(1, min(npoles, (16 * 1024 * 1024) // max(
        1, blocksize * nG * A_pgG.dtype.itemsize)))
    for p0 in range(0, npoles, pchunk):
        p1 = min(p0 + pchunk, npoles)
        pc = p1 - p0
        scounts = np.array([pc * myng * nr for nr in counts_r], dtype=int)
        sdispls = np.zeros(size, dtype=int)
        sdispls[1:] = np.cumsum(scounts[:-1])
        sendbuf = np.empty(pc * myng * nG, dtype=A_pgG.dtype)
        for r, (ra, rb) in enumerate(ranges):
            nr = rb - ra
            if nr > 0 and myng > 0:
                sendbuf[sdispls[r]:sdispls[r] + scounts[r]] = (
                    A_pgG[p0:p1, :, ra:rb].transpose(0, 2, 1).ravel())

        rcounts = scounts
        rdispls = sdispls
        recvbuf = np.empty(pc * myng * nG, dtype=A_pgG.dtype)
        blockcomm.alltoallv(
            sendbuf, scounts, sdispls, recvbuf, rcounts, rdispls)
        for r, (ra, rb) in enumerate(ranges):
            nr = rb - ra
            if nr > 0 and myng > 0:
                out_pgG[p0:p1, :, ra:rb] = recvbuf[
                    rdispls[r]:rdispls[r] + rcounts[r]].reshape((pc, myng, nr))
    return out_pgG


def _transpose_gGp(blockcomm, A_gGp: np.ndarray, nG: int) -> np.ndarray:
    """Transpose (myng, nG, npols) across (G, G') in pole-last layout."""
    if blockcomm.size == 1:
        return np.ascontiguousarray(np.transpose(A_gGp, (1, 0, 2)))

    size = blockcomm.size
    myng, nG_in, npols = A_gGp.shape
    assert nG_in == nG
    out_gGp = np.empty((myng, nG, npols), dtype=A_gGp.dtype)
    if npols == 0 or nG == 0:
        return out_gGp

    blocksize = (nG + size - 1) // size
    ranges = []
    counts_r = []
    for r in range(size):
        ra = min(r * blocksize, nG)
        rb = min(ra + blocksize, nG)
        ranges.append((ra, rb))
        counts_r.append(rb - ra)

    pchunk = max(1, min(npoles := npols, (16 * 1024 * 1024) // max(
        1, blocksize * nG * A_gGp.dtype.itemsize)))
    for p0 in range(0, npoles, pchunk):
        p1 = min(p0 + pchunk, npoles)
        pc = p1 - p0
        scounts = np.array([myng * nr * pc for nr in counts_r], dtype=int)
        sdispls = np.zeros(size, dtype=int)
        sdispls[1:] = np.cumsum(scounts[:-1])
        sendbuf = np.empty(myng * nG * pc, dtype=A_gGp.dtype)
        for r, (ra, rb) in enumerate(ranges):
            nr = rb - ra
            if nr > 0 and myng > 0:
                sendbuf[sdispls[r]:sdispls[r] + scounts[r]] = (
                    A_gGp[:, ra:rb, p0:p1].transpose(1, 0, 2).ravel())

        rcounts = scounts
        rdispls = sdispls
        recvbuf = np.empty(myng * nG * pc, dtype=A_gGp.dtype)
        blockcomm.alltoallv(
            sendbuf, scounts, sdispls, recvbuf, rcounts, rdispls)
        for r, (ra, rb) in enumerate(ranges):
            nr = rb - ra
            if nr > 0 and myng > 0:
                out_gGp[:, ra:rb, p0:p1] = recvbuf[
                    rdispls[r]:rdispls[r] + rcounts[r]].reshape(
                        (myng, nr, pc))
    return out_gGp


class MPACalculator(WBaseCalculator):
    def __init__(self, gs, context, *, eta, mpa, **kwargs):
        super().__init__(gs, context, **kwargs)
        self.eta = eta
        self.mpa = mpa

    def get_HW_model(self, chi0,
                     fxc_mode='GW'):
        """Calculate the MPA parametrization of screened interaction.
        """

        dfc = DielectricFunctionCalculator(chi0,
                                           self.coulomb,
                                           self.xckernel,
                                           fxc_mode)

        self.context.timer.start('Dyson eq.')
        # Ensure collective XC-kernel evaluation runs on all ranks even when
        # nblocks > chi0.nw leaves some ranks with 0 local frequencies.
        if dfc.mode != 'GW':
            _ = dfc.fxc_GG
        einv_wGG = dfc.get_epsinv_wGG(only_correlation=True)
        if chi0.qpd.ngmax == 0:
            einv_WgG = np.empty((chi0.nw, 0, 0), dtype=complex)
        else:
            einv_WgG = chi0.body.blockdist.distribute_as(
                einv_wGG, chi0.nw, 'WgG')
        del einv_wGG

        solver = RESolver(chi0.wd.omega_w)
        E_gGp, W_gGp = solver.solve_pole_last(einv_WgG)
        del einv_WgG
        E_gGp -= 1j * self.eta  # DALV: This is just to match the FF results

        if self.integrate_gamma.is_Wigner_Seitz:
            wstc = self.get_wstc(chi0.qpd.gd.cell_cv, dfc.coulomb.N_c)
            sqrtV_G = wstc.get_potential(chi0.qpd)**0.5
        else:
            sqrtV_G = dfc.sqrtV_G

        gslice = chi0.body.blocks1d.myslice
        g0, g1 = gslice.start, gslice.stop

        assert self.q0_corrector is None
        nG = chi0.qpd.ngmax
        gamma_corr = (
            (self.integrate_gamma.is_analytical and chi0.optical_limit)
            or self.integrate_gamma.is_numerical)
        if gamma_corr and nG > 0:
            V0, sqrtV0 = self.get_V0sqrtV0(chi0)
            r00 = W_gGp[0, 0].copy() if (g0 == 0 and g1 > 0) else None
            s_G = np.array(sqrtV_G, copy=True)
            s_G[0] = sqrtV0
        else:
            V0 = None
            r00 = None
            s_G = sqrtV_G

        if g1 > g0 and nG > 0:
            W_gGp *= pi
            W_gGp *= s_G[g0:g1, np.newaxis, np.newaxis]
            W_gGp *= s_G[np.newaxis, :, np.newaxis]
            if r00 is not None:
                W_gGp[0, 0] = (pi * V0) * r00

        blockcomm = chi0.body.blockdist.blockcomm
        W_gGp = _transpose_gGp(blockcomm, W_gGp, nG)
        E_gGp = _transpose_gGp(blockcomm, E_gGp, nG)

        self.context.timer.stop('Dyson eq.')

        factor = 1.0 / (self.qd.nbzkpts * 2 * pi * self.gs.volume)
        return MPAHWModel(W_gGp, E_gGp, self.eta, factor, pole_last=True)
