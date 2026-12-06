from functools import cached_property

import numpy as np
from scipy.linalg.lapack import zpotrf, zpotri

from gpaw.response.gamma_int import GammaIntegral
from gpaw.response.pw_parallelization import Blocks1D


def _invert_eps_GG(mat_GG, is_imag_or_static=False):
    """Invert dielectric matrix, using Cholesky for HPD matrices."""
    nG = mat_GG.shape[0]
    if nG == 0:
        return np.empty((0, 0), dtype=complex)
    if nG == 1:
        return 1.0 / mat_GG
    if is_imag_or_static and np.allclose(mat_GG, mat_GG.conj().T,
                                         rtol=0.0, atol=1e-11):
        c, info = zpotrf(mat_GG, lower=False, overwrite_a=False)
        if info == 0:
            inv_GG, info2 = zpotri(c, lower=False, overwrite_c=True)
            if info2 == 0:
                iu = np.triu_indices(nG, 1)
                inv_GG[iu[1], iu[0]] = inv_GG[iu].conj()
                return inv_GG
    return np.linalg.inv(mat_GG)


class DielectricFunctionCalculator:
    def __init__(self, chi0, coulomb, xckernel, mode):
        self.coulomb = coulomb
        self.qpd = chi0.qpd
        self.mode = mode
        self.optical_limit = chi0.optical_limit
        self.chi0 = chi0
        self.xckernel = xckernel
        self.wblocks = Blocks1D(chi0.body.blockdist.blockcomm, len(chi0.wd))
        wd = getattr(chi0, 'wd', None)
        if wd is not None and hasattr(wd, 'hz_z'):
            self._freqs = np.asarray(wd.hz_z)
        elif wd is not None and hasattr(wd, 'omega_w'):
            self._freqs = np.asarray(wd.omega_w)
        else:
            self._freqs = None
        # Generate fine grid in vicinity of gamma
        if chi0.optical_limit and self.wblocks.nlocal:
            self.gamma_int = GammaIntegral(self.coulomb, self.qpd)
        else:
            self.gamma_int = None

    @cached_property
    def sqrtV_G(self):
        return self.coulomb.sqrtV(qpd=self.qpd, q_v=None)

    @cached_property
    def I_GG(self):
        return np.eye(self.qpd.ngmax)

    @cached_property
    def V_GG(self):
        return self.sqrtV_G * self.sqrtV_G[:, np.newaxis]

    @cached_property
    def fxc_GG(self):
        if self.mode == 'GW':
            return self.I_GG
        else:
            return self.xckernel.calculate(self.qpd)

    def _is_imag_or_static(self, w: int) -> bool:
        W = self.wblocks.a + w
        return (
            self.mode == 'GW'
            and self._freqs is not None
            and W < len(self._freqs)
            and abs(float(np.real(self._freqs[W]))) < 1e-12
        )

    def get_epsinv_wGG(self, only_correlation=True):
        """
        Calculates inverse dielectric matrix for all frequencies.
        """
        # Complete collective XC evaluation and chi0 redistribution on all
        # ranks first so frequency-idle ranks can skip dense (nG, nG) buffers.
        if self.mode != 'GW':
            _ = self.fxc_GG
        chi0_wGG = getattr(self.chi0.body, '_pre_sym_wGG', None)
        if chi0_wGG is None:
            chi0_wGG = self.chi0.body.array_with_distribution('wGG')
        nG = self.qpd.ngmax
        nlocal = self.wblocks.nlocal
        if nlocal == 0:
            return np.empty((0, nG, nG), dtype=complex)
        epsinv_wGG = np.empty((nlocal, nG, nG), dtype=complex)

        if self.mode == 'GW' and nG >= 2 and not self.optical_limit:
            sqrtV_G = self.sqrtV_G
            wchunk = max(
                1, min(nlocal, (32 * 1024 * 1024) // max(1, nG * nG * 16)))
            diag = np.arange(nG)
            eps_buf = np.empty((wchunk, nG, nG), dtype=complex)
            for w0 in range(0, nlocal, wchunk):
                w1 = min(w0 + wchunk, nlocal)
                wc = w1 - w0
                eps_sub = eps_buf[:wc]
                np.multiply(
                    chi0_wGG[w0:w1], -sqrtV_G[np.newaxis, :, np.newaxis],
                    out=eps_sub)
                eps_sub *= sqrtV_G[np.newaxis, np.newaxis, :]
                eps_sub[:, diag, diag] += 1.0
                hpd_idx = [
                    i for i in range(wc) if self._is_imag_or_static(w0 + i)]
                if not hpd_idx:
                    epsinv_wGG[w0:w1] = np.linalg.inv(eps_sub)
                else:
                    hpd_set = set(hpd_idx)
                    gen_idx = [i for i in range(wc) if i not in hpd_set]
                    for i in hpd_idx:
                        epsinv_wGG[w0 + i] = _invert_eps_GG(
                            eps_sub[i], is_imag_or_static=True)
                    if gen_idx:
                        epsinv_wGG[w0 + np.asarray(gen_idx)] = np.linalg.inv(
                            eps_sub[gen_idx])
                if only_correlation:
                    epsinv_wGG[w0:w1, diag, diag] -= 1.0
            return epsinv_wGG

        if (self.mode == 'GW'
                and self.optical_limit
                and nG >= 2
                and self.coulomb.truncation is None
                and hasattr(self.gamma_int, 'qf_qv')
                and len(self.gamma_int.qf_qv) > 1):
            sqrtV0_1 = self.sqrtV_G[1:]
            mG = nG - 1
            wchunk = max(
                1, min(nlocal, (32 * 1024 * 1024) // max(1, mG * mG * 16)))
            diag_m = np.arange(mG)
            diag_n = np.arange(nG)
            B_buf = np.empty((wchunk, mG, mG), dtype=complex)
            Binv_buf = np.empty((wchunk, mG, mG), dtype=complex)
            qf_qv = self.gamma_int.qf_qv
            qweights = self.gamma_int.qweights
            sqrtV_qG = self.gamma_int.sqrtV_qG
            sqrtV_q0 = sqrtV_qG[:, 0]
            sqrtV_q0_sq = sqrtV_q0 * sqrtV_q0
            scale_qG = sqrtV_q0[:, np.newaxis] * sqrtV_qG[:, 1:]
            for w0 in range(0, nlocal, wchunk):
                w1 = min(w0 + wchunk, nlocal)
                wc = w1 - w0
                B_sub = B_buf[:wc]
                np.multiply(
                    chi0_wGG[w0:w1, 1:, 1:],
                    -sqrtV0_1[np.newaxis, :, np.newaxis],
                    out=B_sub)
                B_sub *= sqrtV0_1[np.newaxis, np.newaxis, :]
                B_sub[:, diag_m, diag_m] += 1.0
                hpd_idx = [
                    i for i in range(wc) if self._is_imag_or_static(w0 + i)]
                if not hpd_idx:
                    Binv_sub = np.linalg.inv(B_sub)
                else:
                    Binv_sub = Binv_buf[:wc]
                    hpd_set = set(hpd_idx)
                    gen_idx = [i for i in range(wc) if i not in hpd_set]
                    for i in hpd_idx:
                        Binv_sub[i] = _invert_eps_GG(
                            B_sub[i], is_imag_or_static=True)
                    if gen_idx:
                        Binv_sub[gen_idx] = np.linalg.inv(B_sub[gen_idx])
                for i in range(wc):
                    W = self.wblocks.a + w0 + i
                    Binv_GG = Binv_sub[i]
                    chi0_vv = self.chi0.chi0_Wvv[W]
                    chi0_xvG = self.chi0.chi0_WxvG[W]
                    out_01_qG = qf_qv @ chi0_xvG[0][:, 1:]
                    out_10_qG = qf_qv @ chi0_xvG[1][:, 1:]
                    out_00_q = np.einsum('qv,vw,qw->q', qf_qv, chi0_vv, qf_qv)
                    a_q = 1.0 - out_00_q * sqrtV_q0_sq
                    v_qG = -(out_01_qG * scale_qG)
                    u_Gq = -(out_10_qG * scale_qG).T
                    Z_Gq = Binv_GG @ u_Gq
                    W_qG = v_qG @ Binv_GG
                    s_q = a_q - np.einsum('qg,gq->q', v_qG, Z_Gq)
                    ws_q = qweights / s_q
                    out_GG = epsinv_wGG[w0 + i]
                    out_GG[0, 0] = np.sum(ws_q)
                    out_GG[0, 1:] = -(ws_q @ W_qG)
                    out_GG[1:, 0] = -(Z_Gq @ ws_q)
                    out_GG[1:, 1:] = (
                        Binv_GG + (Z_Gq * ws_q[np.newaxis, :]) @ W_qG)
                if only_correlation:
                    epsinv_wGG[w0:w1, diag_n, diag_n] -= 1.0
            return epsinv_wGG

        work_buf = (np.empty((nG, nG), dtype=complex),
                    np.empty((nG, nG), dtype=complex))

        for w, epsinv_GG in enumerate(epsinv_wGG):
            epsinv_GG[:] = self.single_frequency_epsinv_GG(
                w, chi0_wGG, _work_buf=work_buf)
            if only_correlation and nG > 0:
                epsinv_GG.flat[::nG + 1] -= 1.0
        return epsinv_wGG

    def single_frequency_epsinv_GG(self, w, chi0_wGG, *, _work_buf=None):
        """
        Calculates inverse dielectric matrix for single frequency
        """
        W = self.wblocks.a + w
        is_imag_or_static = (
            self.mode == 'GW'
            and self._freqs is not None
            and W < len(self._freqs)
            and abs(float(np.real(self._freqs[W]))) < 1e-12
        )
        _dfc = _DielectricFunctionCalculator(
            self.sqrtV_G,
            chi0_wGG[w],
            self.mode,
            None if self.mode == 'GW' else self.fxc_GG,
            I_GG=None if self.mode == 'GW' else self.I_GG,
            V_GG=None,
            chiVV_buf=_work_buf[0] if _work_buf else None,
            is_imag_or_static=is_imag_or_static)
        if self.optical_limit:
            _dfc = _GammaDielectricFunctionCalculator(
                _dfc, self.gamma_int,
                self.chi0.chi0_Wvv[W], self.chi0.chi0_WxvG[W],
                chi0p_buf=_work_buf[1] if _work_buf else None,
                truncation=self.coulomb.truncation,
                is_imag_or_static=is_imag_or_static)
        return _dfc.get_epsinv_GG()


class _DielectricFunctionCalculator:
    def __init__(self, sqrtV_G, chi0_GG, mode, fxc_GG=None,
                 *, I_GG=None, V_GG=None, chiVV_buf=None,
                 is_imag_or_static=False):
        self.sqrtV_G = sqrtV_G
        if chiVV_buf is None:
            if V_GG is None:
                self.chiVV_GG = chi0_GG * sqrtV_G[:, np.newaxis]
                self.chiVV_GG *= sqrtV_G
            else:
                self.chiVV_GG = chi0_GG * V_GG
        else:
            if V_GG is None:
                np.multiply(chi0_GG, sqrtV_G[:, np.newaxis], out=chiVV_buf)
                chiVV_buf *= sqrtV_G
            else:
                np.multiply(chi0_GG, V_GG, out=chiVV_buf)
            self.chiVV_GG = chiVV_buf

        self._I_GG = I_GG

        self.fxc_GG = fxc_GG
        self.chi0_GG = chi0_GG
        self.mode = mode
        self.is_imag_or_static = is_imag_or_static

    @property
    def I_GG(self):
        if self._I_GG is None:
            self._I_GG = np.eye(len(self.sqrtV_G))
        return self._I_GG

    def new_with(self, *, sqrtV_G, chi0_GG, V_GG=None):
        return _DielectricFunctionCalculator(
            sqrtV_G, chi0_GG, self.mode, fxc_GG=self.fxc_GG,
            I_GG=self._I_GG, V_GG=V_GG, chiVV_buf=self.chiVV_GG,
            is_imag_or_static=self.is_imag_or_static)

    def _chiVVfxc_GG(self):
        assert self.mode != 'GW'
        assert self.fxc_GG is not None
        return self.chiVV_GG @ self.fxc_GG

    def eps_GG_gwp(self):
        A_GG = self.I_GG - self._chiVVfxc_GG() + self.chiVV_GG
        return self.I_GG - np.linalg.solve(A_GG, self.chiVV_GG)

    def eps_GG_gws(self):
        # Note how the signs are different wrt. gwp.
        # Nobody knows why.
        A_GG = self.I_GG + self._chiVVfxc_GG() - self.chiVV_GG
        return np.linalg.solve(A_GG, self.I_GG - self.chiVV_GG)

    def eps_GG_plain(self):
        eps_GG = -self.chiVV_GG
        nG = len(self.sqrtV_G)
        if nG > 0:
            eps_GG.flat[::nG + 1] += 1.0
        return eps_GG

    def eps_GG_w_fxc(self):
        return self.I_GG - self._chiVVfxc_GG()

    def get_eps_GG(self):
        mode = self.mode
        if mode == 'GWP':
            return self.eps_GG_gwp()
        elif mode == 'GWS':
            return self.eps_GG_gws()
        elif mode == 'GW':
            return self.eps_GG_plain()
        elif mode == 'GWG':
            return self.eps_GG_w_fxc()
        raise ValueError(f'Unknown mode: {mode}')

    def get_epsinv_GG(self):
        eps_GG = self.get_eps_GG()
        return _invert_eps_GG(eps_GG, is_imag_or_static=self.is_imag_or_static)


class _GammaDielectricFunctionCalculator:

    def __init__(self, _dfc, gamma_int, chi0_vv, chi0_xvG, *,
                 chi0p_buf=None, truncation=None, is_imag_or_static=False):
        self._dfc = _dfc
        self.gamma_int = gamma_int

        self.chi0_vv = chi0_vv
        self.chi0_xvG = chi0_xvG
        self.chi0p_buf = chi0p_buf
        self.truncation = truncation
        self.is_imag_or_static = is_imag_or_static

    @property
    def chi0_GG(self):
        return self._dfc.chi0_GG

    def get_epsinv_GG(self):
        # Block-Schur optical-limit inversion: for bare 3D Coulomb
        # (mode == 'GW', truncation=None), the G>0 body at q_f ~ 1e-6 agrees
        # with q_v=0 to O(1e-6) after inversion-symmetric averaging, reducing
        # 64 O(N_G^3) inversions to one (N_G-1)x(N_G-1) inversion + batched
        # rank-64 Schur updates.
        nG = self.chi0_GG.shape[0]
        if (self._dfc.mode == 'GW'
                and nG >= 2
                and self.truncation is None
                and hasattr(self.gamma_int, 'qf_qv')
                and len(self.gamma_int.qf_qv) > 1):
            return self._get_epsinv_schur_GG()

        # General fallback (non-GW kernels, nG <= 1, etc.)
        epsinv_GG = np.zeros(self.chi0_GG.shape, complex)
        chi0p_buf = self.chi0p_buf
        if chi0p_buf is None:
            chi0p_buf = np.empty_like(self.chi0_GG)
        items = getattr(self.gamma_int, '_cached_items', None)
        if items is None:
            items = self.gamma_int
        for qweight, sqrtV_G, chi0_mapping in items:
            chi0p_GG = chi0_mapping(self.chi0_GG, self.chi0_vv, self.chi0_xvG,
                                    out_GG=chi0p_buf)
            _dfc = self._dfc.new_with(
                sqrtV_G=sqrtV_G, chi0_GG=chi0p_GG, V_GG=None)
            epsinv_GG += qweight * _dfc.get_epsinv_GG()
        return epsinv_GG

    def _get_epsinv_schur_GG(self):
        nG = self.chi0_GG.shape[0]
        sqrtV0_1 = self._dfc.sqrtV_G[1:]
        B_GG = -(self.chi0_GG[1:, 1:] * sqrtV0_1[:, np.newaxis]) * sqrtV0_1
        B_GG.flat[::nG] += 1.0
        Binv_GG = _invert_eps_GG(
            B_GG, is_imag_or_static=self.is_imag_or_static)

        qf_qv = self.gamma_int.qf_qv
        qweights = self.gamma_int.qweights
        sqrtV_qG = self.gamma_int.sqrtV_qG
        sqrtV_q0 = sqrtV_qG[:, 0]

        out_01_qG = qf_qv @ self.chi0_xvG[0][:, 1:]
        out_10_qG = qf_qv @ self.chi0_xvG[1][:, 1:]
        out_00_q = np.einsum('qv,vw,qw->q', qf_qv, self.chi0_vv, qf_qv)

        a_q = 1.0 - out_00_q * (sqrtV_q0 * sqrtV_q0)
        scale_qG = sqrtV_q0[:, np.newaxis] * sqrtV_qG[:, 1:]
        v_qG = -(out_01_qG * scale_qG)
        u_Gq = -(out_10_qG * scale_qG).T

        Z_Gq = Binv_GG @ u_Gq
        W_qG = v_qG @ Binv_GG
        s_q = a_q - np.einsum('qg,gq->q', v_qG, Z_Gq)
        ws_q = qweights / s_q

        epsinv_GG = np.empty((nG, nG), dtype=complex)
        epsinv_GG[0, 0] = np.sum(ws_q)
        epsinv_GG[0, 1:] = -(ws_q @ W_qG)
        epsinv_GG[1:, 0] = -(Z_Gq @ ws_q)
        epsinv_GG[1:, 1:] = Binv_GG + (Z_Gq * ws_q[np.newaxis, :]) @ W_qG
        return epsinv_GG
