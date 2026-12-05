import numpy as np
from scipy.optimize import root_scalar

from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArrays
from gpaw.gpu import as_np
from gpaw.mixer.base import BaseMixer, DensityHistory
from gpaw.new.density import Density
from gpaw.typing import ArrayND


class MSR1Mixer(BaseMixer):
    def __init__(self,
                 nmaxold: int,
                 beta: float,
                 reg: float,
                 gb_scale: float,
                 max_A: float,
                 trust_scale: float,
                 soft_lim: float,
                 hard_lim: float,
                 *args,
                 **kwargs):
        """Multi-Secant Rank-1 (MSR1) density mixer.

        Implementation based on:
        J. Chem. Theory Comput. 2021, 17, 9, 5715–5732

        Parameters
        ----------
        nmaxold:
            Number of previous iterations to include in the history.
        beta:
            Initial linear mixing parameter (Pratt-step only).
        reg:
            Regularization parameter for SVD-based matrix inversion.
        gb_scale:
            Scaling factor for the "good Broyden" parameter.
        max_A:
            Maximum allowed value for the A mixing coefficient.
        trust_scale:
            Scaling factor for the trust region radius.
        soft_lim:
            Threshold for error increase to trigger step reordering.
        hard_lim:
            Threshold for error increase to trigger history deletion.
        *args, **kwargs:
            Additional arguments passed to :class:`~gpaw.mixer.base.BaseMixer`.
        """
        self.nmaxold = nmaxold
        self.beta = beta
        self.reg = reg
        self.gb_scale = gb_scale
        self.trust_scale = trust_scale
        self.soft_lim = soft_lim
        self.hard_lim = hard_lim
        self.A_lims: list[float] = [0.02, max_A]
        self.B_lims: list[float] = [0.2, 1.0]
        self.A_rate_ratio: list[float] = [0.5, 1.5]
        self.B_rate_ratio: list[float] = [3 / 4, 4 / 3]
        self.A: float = 0.0
        self.B: float = 1.0
        self.B_boost = 0.1
        self.trust_radius: None | float = None
        super().__init__(*args, **kwargs)

    def _initialize_history_(self):
        self.nt_hsX = DensityHistory(
            nmaxold=self.nmaxold,
            ncomponents=self.ncomponents,
            desc=self.desc,
            atom_layout=self.atom_layout,
            xp=self.xp)
        self.R_hsX = DensityHistory(
            nmaxold=self.nmaxold,
            ncomponents=self.ncomponents,
            desc=self.desc,
            atom_layout=self.atom_layout,
            xp=self.xp)
        self.ntc_hsX = DensityHistory(
            nmaxold=self.nmaxold,
            ncomponents=self.ncomponents,
            desc=self.desc,
            xp=self.xp)
        self.Rc_hsX = DensityHistory(
            nmaxold=self.nmaxold,
            ncomponents=self.ncomponents,
            desc=self.desc,
            xp=self.xp)
        self.MRc_hsX = DensityHistory(
            nmaxold=self.nmaxold,
            ncomponents=self.ncomponents,
            desc=self.desc,
            xp=self.xp)
        self.histories = [self.nt_hsX, self.ntc_hsX, self.R_hsX,
                          self.Rc_hsX, self.MRc_hsX]
        self.uk_1sX = self.desc.empty((1, self.ncomponents), xp=self.xp)
        self.pk_1sX = self.desc.empty((1, self.ncomponents), xp=self.xp)
        self.last_dNt = np.inf

    def _mix(self, nt_sX: XArray, D_asii: AtomArrays,
             density: Density) -> float:
        # Step 1: Initialize
        nold = self.nt_hsX.nold
        if nold == 0:
            self.nt_hsX.add(nt_sX, D_asii)
            self.add_compensation_charge(nt_sX, D_asii, density,
                                         out=self.ntc_hsX.next(),
                                         add_delta0=True)
            return np.inf

        _R_sX, _R_asii = self.R_hsX.next()
        self.calculate_residual(nt_sX, self.nt_hsX[-1][0], _R_sX)
        self.calculate_paw_residual(D_asii.data, self.nt_hsX[-1][1], _R_asii)

        self.add_compensation_charge(_R_sX, _R_asii, density,
                                     out=self.Rc_hsX.next())

        self.metric(self.Rc_hsX[-1], out=self.MRc_hsX.next())

        # Step 2: Do a pratt-step if nold <= 1, else discard bad steps
        if nold <= 1:
            return self.pratt_step(nt_sX, D_asii, density)

        Rc_last_sX = self.Rc_hsX[-2]
        dNt = self.calculate_charge_sloshing(self.Rc_hsX[-1])
        increased_error = dNt / self.last_dNt
        ret_dNt = dNt
        if increased_error > self.soft_lim:
            dNt = self.last_dNt * 1.1  # avoid infinite loop
            insert_pos = 0 if increased_error > self.hard_lim else -1
            for hist in self.histories:
                last_ind = hist.current_indicies.pop(-1)
                hist.current_indicies.insert(insert_pos, last_ind)

        # Step 3: Calculate the multisecants (avoid allocating my_hsX/t_hsX)
        s_hsX = self.ntc_hsX.to_multisecant()
        y_hsX = self.Rc_hsX.to_multisecant()
        y_hsX.data *= -1

        idx = self.MRc_hsX.current_indicies
        MRc_used = self.MRc_hsX._n_hsX[:max(idx) + 1]
        Py_full = as_np(y_hsX.matrix_elements(MRc_used).data)
        Ps_full = as_np(s_hsX.matrix_elements(MRc_used).data)
        Ay_hh = Py_full[:, idx[-1]][:, None] - Py_full[:, idx[:-1]]
        As_hh = Ps_full[:, idx[-1]][:, None] - Ps_full[:, idx[:-1]]
        yR_h = Py_full[:, idx[-1]]
        sR_h = Ps_full[:, idx[-1]]

        # Step 4: Decide on good broydenness
        good_broydenness = self.decide_good_broydenness(
            Ay_hh, As_hh)

        # Step 5: Rescale the multisecants (t_hsX = y_hsX + gb * s_hsX)
        y_norm = np.diag(Ay_hh)
        s_norm = np.diag(As_hh)
        t_norm_np = y_norm + good_broydenness * s_norm
        if (t_norm_np < 0).any():
            # Somethings gone terribly wrong
            good_broydenness = 0.0
            t_norm_np = y_norm
        t_norm_np = 1.0 / t_norm_np**0.5
        self.world.broadcast(t_norm_np, 0)

        t_norm = t_norm_np if self.xp is np else self.xp.asarray(t_norm_np)
        y_hsX.matrix.data *= t_norm[:, None]
        s_hsX.matrix.data *= t_norm[:, None]

        # Step 6: Calculate the mixing weights
        A_hh = (t_norm_np[:, None] * (
            Ay_hh + good_broydenness * As_hh)) * t_norm_np[None, :]
        Ys_hh = as_np(y_hsX.matrix_elements(s_hsX).data)
        S_hh = s_hsX.matrix_elements(s_hsX)
        S_hh.tril2full()
        Ss_hh = as_np(S_hh.data)
        B_hh = Ys_hh + good_broydenness * Ss_hh

        A_diag = np.mean(np.diag(A_hh))
        B_diag = np.mean(np.diag(B_hh))

        S, V, D = np.linalg.svd(B_hh)
        V /= V**2 + B_diag**2 * self.reg**2  # Regulalize
        V *= (1 + self.reg**2)               # Renormalize
        B_hh = D.T @ np.diag(V) @ S.T

        S, V, D = np.linalg.svd(A_hh)
        V /= (V**2 + A_diag**2 * self.reg**2)  # Regularize
        V *= (1 + self.reg**2)               # Renormalize
        A_hh = D.T @ np.diag(V) @ S.T

        BR_h = t_norm_np * (yR_h + good_broydenness * sR_h)
        alpha_h = A_hh @ BR_h
        self.world.broadcast(alpha_h, 0)

        # Step 7: Predict mixing coefficients
        tmp_1sX = self.uk_1sX.copy()
        tmp_1sX.data -= Rc_last_sX.data
        tmp_1sX.data *= -1
        A1 = float(as_np(self.uk_1sX.norm2().sum()))
        B1 = float(as_np(tmp_1sX.norm2().sum()))

        A2_j = as_np(self.uk_1sX.matrix_elements(y_hsX).data[0, :])
        uk_s = as_np(self.uk_1sX.matrix_elements(s_hsX).data[0, :])
        A2_i = A2_j + good_broydenness * uk_s
        A2 = float(A2_j @ B_hh @ A2_i)

        B2_i = (as_np(y_hsX.matrix_elements(self.pk_1sX).data[:, 0]) +
                good_broydenness *
                as_np(s_hsX.matrix_elements(self.pk_1sX).data[:, 0]))
        B2_j = as_np(tmp_1sX.matrix_elements(y_hsX).data[0, :])
        B2 = float(B2_j @ B_hh @ B2_i)

        trig_fact = self.A_lims[-1] * 2 / np.pi
        A2_denom = A2 * trig_fact
        if abs(A2_denom) > 1e-30:
            A_target = np.arctan(np.abs(A1 / A2_denom)) * trig_fact
        else:
            A_target = self.A_lims[1] if A1 > 0 else self.A_lims[0]
        if nold > 2:
            if abs(B2) > 1e-30:
                B_target = np.abs(B1 / B2) + self.B_boost
            else:
                B_target = self.B_lims[1] if B1 > 0 else self.B
            A_ratio = np.sqrt(A_target * self.A) / self.A
            self.A *= np.clip(
                A_ratio, self.A_rate_ratio[0],
                self.A_rate_ratio[1] if increased_error < self.soft_lim
                else 1.0)
            self.A = np.clip(self.A, self.A_lims[0], self.A_lims[1])
            B_ratio = (self.B + B_target) / (2 * self.B)
            self.B *= np.clip(B_ratio, self.B_rate_ratio[0],
                              self.B_rate_ratio[1]
                              if increased_error < self.soft_lim
                              else 1.0)
            self.B = np.clip(self.B, self.B_lims[0], self.B_lims[1])
        else:
            if self.A == 0:
                # First step: use A_target as-is
                self.A = A_target
            else:
                # If bad step, clip ratio to A_rate_ratio
                A_target /= self.A
                A_target = np.clip(A_target, self.A_rate_ratio[0],
                                   self.A_rate_ratio[1])
                self.A *= A_target
            self.A = np.clip(self.A, self.A_lims[0], self.A_lims[1])

        A = self.A
        B = self.B

        # Step 8: Trust region control
        tmp_1sX.data[:] = self.uk_1sX.data * A
        tmp_1sX.data += self.pk_1sX.data * B
        trust_radius = (self.trust_scale *
                        float(as_np(tmp_1sX.norm2().sum()))**0.5)
        if self.trust_radius is None:
            self.trust_radius = trust_radius
        else:
            self.trust_radius = (self.trust_radius * trust_radius) ** 0.5

        self.pk_1sX.data[:] = 0
        self.uk_1sX.data[:] = self.Rc_hsX[-1].data

        for h, alpha in enumerate(alpha_h):
            a_val = float(alpha)
            self.pk_1sX.data[:] += a_val * s_hsX[h].data
            self.uk_1sX.data[:] -= a_val * y_hsX[h].data

        predicted_radius = B * float(as_np(self.pk_1sX.norm2().sum()))**0.5
        if predicted_radius > self.trust_radius:
            beta_h, scale_factor = self.apply_trust_radius(
                B, nold, predicted_radius, alpha_h, s_hsX, A_hh, BR_h,
                s_hh=Ss_hh)
            A *= scale_factor
        else:
            scale_factor = 1
            beta_h = alpha_h.copy()

        # Rank 0 decides:
        ba_arr = np.array([float(B), float(A)], dtype=float)
        self.world.broadcast(ba_arr, 0)
        B = float(ba_arr[0])
        A = float(ba_arr[1])
        self.world.broadcast(beta_h, 0)

        self.pk_1sX.data[:] = 0
        self.uk_1sX.data[:] = self.Rc_hsX[-1].data

        for h, beta in enumerate(beta_h):
            b_val = float(beta)
            self.pk_1sX.data[:] += b_val * s_hsX[h].data
            self.uk_1sX.data[:] -= b_val * y_hsX[h].data

        # Step 9: Finally mix the densities
        nt_sX.data[:] = self.nt_hsX[-1][0].data
        nt_sX.data[:] += self.R_hsX[-1][0].data * A
        D_asii.data[:] = self.nt_hsX[-1][1]
        D_asii.data[:] += self.R_hsX[-1][1] * A

        beta_h *= t_norm_np

        for h, beta in enumerate(beta_h):
            b_val = float(beta)
            nt_sX.data += B * b_val * (
                self.nt_hsX[h][0].data - self.nt_hsX[-1][0].data)
            D_asii.data += B * b_val * (self.nt_hsX[h][1] - self.nt_hsX[-1][1])
            nt_sX.data += A * b_val * (
                self.R_hsX[h][0].data - self.R_hsX[-1][0].data)
            D_asii.data += A * b_val * (self.R_hsX[h][1] - self.R_hsX[-1][1])

        # Step 10: Update density history
        if increased_error > self.hard_lim:
            for hist in self.histories:
                hist.delete_oldest()
        self.nt_hsX.add(nt_sX, D_asii)
        self.add_compensation_charge(nt_sX, D_asii, density,
                                     out=self.ntc_hsX.next(),
                                     add_delta0=True)

        # Step 11: Return the mixing error
        self.last_dNt = dNt
        return ret_dNt

    def apply_trust_radius(self,
                           B: float,
                           nold: int,
                           predicted_radius: float,
                           alpha_h: ArrayND,
                           s_hsX: XArray,
                           A_hh: ArrayND,
                           BR_h: ArrayND,
                           s_hh: ArrayND | None = None):
        if s_hh is None:
            S_hh = s_hsX.matrix_elements(s_hsX)
            S_hh.tril2full()
            s_hh = as_np(S_hh.data).copy()
        else:
            s_hh = as_np(s_hh).copy()
        s_hh *= B**2

        alpha_h = as_np(alpha_h)
        BR_h = as_np(BR_h)
        A_hh = np.linalg.inv(as_np(A_hh))
        eye_h = np.eye(nold - 1)

        assert self.trust_radius is not None
        self.trust_radius = max(self.trust_radius,
                                predicted_radius * 0.5)

        def errfct(lamb):
            beta_h = np.linalg.solve(A_hh + lamb * eye_h, BR_h)
            return float((beta_h @ s_hh @ beta_h) - self.trust_radius**2)

        if errfct(self.reg) < 0:
            # We are within the trust radius
            return alpha_h.copy(), 1

        root = 1e16
        low_lim = self.reg
        # Most of the time, this loop will exit on the first iteration.
        for upp_lim in [1e1, 1e2, 1e4, 1e8]:
            if errfct(upp_lim) > 0:
                low_lim = upp_lim
                continue
            try:
                lamb = root_scalar(errfct, bracket=[low_lim, upp_lim])
                root = lamb.root
                break
            except ValueError:
                low_lim = upp_lim

        beta_h = np.linalg.solve(A_hh + root * eye_h, BR_h)
        scale_factor = self.trust_radius / predicted_radius
        return beta_h, scale_factor

    def decide_good_broydenness(self,
                                Ay_hh: ArrayND,
                                As_hh: ArrayND) -> float:
        if not self.gb_scale:
            # Multi-secant bad Broyden
            return 0

        Ay_hh = as_np(Ay_hh)
        As_hh = as_np(As_hh)
        Ay_norm = np.linalg.norm(Ay_hh, ord='fro')
        As_norm = np.linalg.norm(As_hh, ord='fro')
        max_gb = max(Ay_norm / As_norm, 0)

        y_norm = np.diag(Ay_hh)
        s_norm = np.diag(As_hh)
        fracs_i = y_norm / s_norm
        if (fracs_i <= 0).any():
            # Handle negative values in fracs_i
            # Set max_gb to a safe value
            max_gb = min(max_gb,
                         np.min(-fracs_i[fracs_i <= 0]))

        good_broydenness = 0.5 * max_gb
        for iter in range(2, 12):
            norm_vec = 1 / (y_norm + s_norm *
                            good_broydenness)**0.5
            A_hh = Ay_hh + As_hh * good_broydenness
            A_hh *= norm_vec[None, :]
            A_hh *= norm_vec[:, None]
            try:
                eigs = np.linalg.eigvals(A_hh)
            except np.linalg.LinAlgError:
                good_broydenness -= 2**(-iter) * max_gb
                continue
            min_real = np.min(eigs.real)
            max_imag = np.max(np.abs(eigs.imag))
            if min_real > max_imag:
                good_broydenness += 2**(-iter) * max_gb
            else:
                good_broydenness -= 2**(-iter) * max_gb
        good_broydenness -= 2**(-iter) * max_gb
        good_broydenness *= self.gb_scale
        gb = np.array([float(good_broydenness)], dtype=float)
        self.world.broadcast(gb, 0)
        return float(gb[0])

    def pratt_step(self, nt_sX: XArray, D_asii: AtomArrays,
                   density: Density) -> float:
        nt_sX.data[:] = self.nt_hsX[-1][0].data
        D_asii.data[:] = self.nt_hsX[-1][1]
        nt_sX.data += self.beta * self.R_hsX[-1][0].data
        D_asii.data += self.beta * self.R_hsX[-1][1]

        self.nt_hsX.add(nt_sX, D_asii)
        self.add_compensation_charge(nt_sX, D_asii, density,
                                     out=self.ntc_hsX.next(),
                                     add_delta0=True)
        self.uk_1sX.data[:] = self.Rc_hsX[-1].data
        self.pk_1sX.data[:] = 0
        self.last_dNt = self.calculate_charge_sloshing(self.Rc_hsX[-1])
        return self.last_dNt

    def reset(self):
        super().reset()
        self.A = 0.0
        self.B = 1.0
        self.last_dNt = np.inf

    def __str__(self):
        lines = ['density mixing:',
                 'MSR1-Mixer',
                 f'Pratt-step length: {self.beta}',
                 f'Maximum mixing coefficient: {self.A_lims[-1]}',
                 f'Old densities: {self.nmaxold}',
                 f'SVD Regularization: {self.reg}',
                 f'Good broyden scale: {self.gb_scale}',
                 f'Trust region scale: {self.trust_scale}',
                 f'Backstep threshold: {self.soft_lim}',
                 f'History deletion threshold: {self.hard_lim}',
                 self.metric.__str__(),
                 '']
        return '\n  '.join(lines)
