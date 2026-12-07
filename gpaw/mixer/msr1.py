import numpy as np
from scipy.linalg import blas as sblas
from scipy.optimize import root_scalar

from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArrays
from gpaw.core.uniform_grid import UGDesc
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
        self._tmp_1sX = self.desc.empty((1, self.ncomponents), xp=self.xp)
        self.last_dNt = np.inf

    def _local_norm2(self, arr: XArray):
        if isinstance(self.desc, UGDesc):
            a = arr.data.reshape(-1)
            if a.size == 0:
                return self.xp.asarray(0.0, dtype=float)
            if a.flags.c_contiguous:
                return self.xp.vdot(a, a).real * float(self.desc.dv)
            return arr.norm2(skip_sum=True).sum()
        return arr.norm2(skip_sum=True).sum()

    def _linear_combine_grid(self,
                             w1: np.ndarray,
                             arr1,
                             out,
                             w2: np.ndarray | None = None,
                             arr2=None) -> None:
        """Compute out = w1 @ arr1 (+ w2 @ arr2) with bounded memory."""
        n1 = len(w1)
        N = int(out.size)
        if N == 0:
            return
        out_is_contig = bool(out.flags.c_contiguous)
        out_flat = (out.reshape(-1) if out_is_contig
                    else self.xp.empty(N, dtype=out.dtype))
        mat1 = arr1[:n1].reshape((n1, N))
        if self.xp is np and out.dtype == np.float64:
            w1_c = np.ascontiguousarray(w1, dtype=np.float64)
            if mat1.flags.c_contiguous and out_flat.flags.c_contiguous:
                sblas.dgemv(1.0, mat1.T, w1_c, 0.0, out_flat, overwrite_y=1)
                if w2 is not None and arr2 is not None:
                    n2 = len(w2)
                    mat2 = arr2[:n2].reshape((n2, N))
                    w2_c = np.ascontiguousarray(w2, dtype=np.float64)
                    if mat2.flags.c_contiguous:
                        sblas.dgemv(
                            1.0, mat2.T, w2_c, 1.0, out_flat, overwrite_y=1)
                    else:
                        out_flat += w2_c @ mat2
                if not out_is_contig:
                    out[:] = out_flat.reshape(out.shape)
                return
            out_flat[:] = w1_c @ mat1
            if w2 is not None and arr2 is not None:
                n2 = len(w2)
                out_flat += np.ascontiguousarray(
                    w2, dtype=np.float64) @ arr2[:n2].reshape((n2, N))
            if not out_is_contig:
                out[:] = out_flat.reshape(out.shape)
            return

        xp = self.xp
        dt = out.dtype
        w1_xp = xp.asarray(w1, dtype=dt)
        w2_xp = (xp.asarray(w2, dtype=dt)
                 if (w2 is not None and arr2 is not None) else None)
        mat2 = (arr2[:len(w2)].reshape((len(w2), N))
                if (w2 is not None and arr2 is not None) else None)
        # Bound temporary buffer on GPU/complex paths to <= 32 MiB
        tile = max(1, (32 * 1024 * 1024) // max(1, out.itemsize))
        if N <= tile:
            res = w1_xp @ mat1
            if w2_xp is not None:
                res = res + w2_xp @ mat2
            out_flat[:] = res
        else:
            for i0 in range(0, N, tile):
                i1 = min(i0 + tile, N)
                res = w1_xp @ mat1[:, i0:i1]
                if w2_xp is not None:
                    res = res + w2_xp @ mat2[:, i0:i1]
                out_flat[i0:i1] = res
        if not out_is_contig:
            out[:] = out_flat.reshape(out.shape)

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
        # Phase 1: batch Py and Ps local Gram products into one MPI reduction
        # and one GPU->CPU download.
        Py_loc = y_hsX.matrix_elements(MRc_used, domain_sum=False).data
        Ps_loc = s_hsX.matrix_elements(MRc_used, domain_sum=False).data
        P_pair = self.xp.stack((Py_loc, Ps_loc), axis=0)
        P_pair_np = np.ascontiguousarray(as_np(P_pair), dtype=float)
        self.desc.comm.sum(P_pair_np)
        Py_full = P_pair_np[0]
        Ps_full = P_pair_np[1]
        Ay_hh = Py_full[:, idx[-1]][:, None] - Py_full[:, idx[:-1]]
        As_hh = Ps_full[:, idx[-1]][:, None] - Ps_full[:, idx[:-1]]
        yR_h = Py_full[:, idx[-1]]
        sR_h = Ps_full[:, idx[-1]]

        # Step 4 & 5: Decide good Broydenness and rescale multisecants
        # (single world.broadcast for both good_broydenness and t_norm_np).
        nh = len(idx) - 1
        gb_tnorm = np.empty(nh + 1, dtype=float)
        if self.world.rank == 0:
            gb = self.decide_good_broydenness(Ay_hh, As_hh, _broadcast=False)
            y_norm = np.diag(Ay_hh)
            s_norm = np.diag(As_hh)
            t_norm_np = y_norm + gb * s_norm
            if (t_norm_np < 0).any():
                # Somethings gone terribly wrong
                gb = 0.0
                t_norm_np = y_norm
            t_norm_np = 1.0 / t_norm_np**0.5
            gb_tnorm[0] = float(gb)
            gb_tnorm[1:] = t_norm_np
        self.world.broadcast(gb_tnorm, 0)
        good_broydenness = float(gb_tnorm[0])
        t_norm_np = gb_tnorm[1:]

        t_norm = t_norm_np if self.xp is np else self.xp.asarray(t_norm_np)
        y_hsX.matrix.data *= t_norm[:, None]
        s_hsX.matrix.data *= t_norm[:, None]

        # Step 6 & 7: Batch all independent Phase-2 Gram products and norms
        # into a single small FP64 MPI reduction and single GPU->CPU download.
        tmp_1sX = self._tmp_1sX
        tmp_1sX.data[:] = Rc_last_sX.data
        tmp_1sX.data -= self.uk_1sX.data

        Ys_loc = y_hsX.matrix_elements(s_hsX, domain_sum=False).data
        Ss_loc = s_hsX.matrix_elements(
            s_hsX, symmetric=(self.xp is np), domain_sum=False).data
        uk_y_loc = self.uk_1sX.matrix_elements(
            y_hsX, domain_sum=False).data[0]
        uk_s_loc = self.uk_1sX.matrix_elements(
            s_hsX, domain_sum=False).data[0]
        y_pk_loc = y_hsX.matrix_elements(
            self.pk_1sX, domain_sum=False).data[:, 0]
        s_pk_loc = s_hsX.matrix_elements(
            self.pk_1sX, domain_sum=False).data[:, 0]
        tmp_y_loc = tmp_1sX.matrix_elements(
            y_hsX, domain_sum=False).data[0]
        A1_loc = self._local_norm2(self.uk_1sX)
        B1_loc = self._local_norm2(tmp_1sX)
        pk2_loc = self._local_norm2(self.pk_1sX)
        use_gram_norms = (
            isinstance(self.desc, UGDesc) or self.ncomponents == 1)
        uk_pk_loc = (
            self.uk_1sX.matrix_elements(
                self.pk_1sX, domain_sum=False).data[0, 0]
            if use_gram_norms else self.xp.asarray(0.0, dtype=Ys_loc.dtype))

        n_sq = nh * nh
        packed_xp = self.xp.empty(2 * n_sq + 5 * nh + 4, dtype=Ys_loc.dtype)
        off = 0
        packed_xp[off:off + n_sq] = Ys_loc.ravel()
        off += n_sq
        packed_xp[off:off + n_sq] = Ss_loc.ravel()
        off += n_sq
        packed_xp[off:off + nh] = uk_y_loc
        off += nh
        packed_xp[off:off + nh] = uk_s_loc
        off += nh
        packed_xp[off:off + nh] = y_pk_loc
        off += nh
        packed_xp[off:off + nh] = s_pk_loc
        off += nh
        packed_xp[off:off + nh] = tmp_y_loc
        off += nh
        packed_xp[off] = A1_loc
        packed_xp[off + 1] = B1_loc
        packed_xp[off + 2] = pk2_loc
        packed_xp[off + 3] = uk_pk_loc

        packed_np = np.ascontiguousarray(as_np(packed_xp), dtype=float)
        self.desc.comm.sum(packed_np)

        off = 0
        Ys_hh = packed_np[off:off + n_sq].reshape(nh, nh)
        off += n_sq
        Ss_raw = packed_np[off:off + n_sq].reshape(nh, nh)
        if self.xp is np:
            Ss_hh = np.tril(Ss_raw) + np.tril(Ss_raw, -1).T
        else:
            Ss_hh = 0.5 * (Ss_raw + Ss_raw.T)
        off += n_sq
        A2_j = packed_np[off:off + nh]
        off += nh
        uk_s = packed_np[off:off + nh]
        off += nh
        y_pk = packed_np[off:off + nh]
        off += nh
        s_pk = packed_np[off:off + nh]
        off += nh
        B2_j = packed_np[off:off + nh]
        off += nh
        A1 = float(packed_np[off])
        B1 = float(packed_np[off + 1])
        pk_norm2 = float(packed_np[off + 2])
        uk_pk = float(packed_np[off + 3])

        A_hh = (t_norm_np[:, None] * (
            Ay_hh + good_broydenness * As_hh)) * t_norm_np[None, :]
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

        A2_i = A2_j + good_broydenness * uk_s
        A2 = float(A2_j @ B_hh @ A2_i)

        B2_i = y_pk + good_broydenness * s_pk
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

        # Step 8: Trust region control using Gram forms (no trial grid pass
        # unless ill-conditioned or near the trust boundary).
        # Rank 0 decides flags + (B, A, trust_radius, beta_h) collectively.
        ctrl = np.empty(nh + 5, dtype=float)
        if self.world.rank == 0:
            need_tr = not use_gram_norms
            trust_radius = 0.0
            if not need_tr:
                tr_sq = A * A * A1 + 2.0 * A * B * uk_pk + B * B * pk_norm2
                tr_scale = A * A * A1 + B * B * pk_norm2
                if tr_sq > 1e-12 * max(tr_scale, 1e-30):
                    trust_radius = self.trust_scale * float(tr_sq)**0.5
                elif tr_scale == 0.0:
                    trust_radius = 0.0
                else:
                    need_tr = True

            need_pr = need_tr or (not use_gram_norms)
            if not need_pr:
                new_tr = (trust_radius if self.trust_radius is None
                          else (self.trust_radius * trust_radius)**0.5)
                q_val = float(alpha_h @ Ss_hh @ alpha_h)
                diag_bound = float(np.sum((alpha_h**2) * np.diag(Ss_hh)))
                if q_val > 1e-12 * max(diag_bound, 1e-30):
                    pred_r = B * q_val**0.5
                    # Recompute explicitly if within 1e-6 of trust boundary
                    if (abs(pred_r - new_tr)
                            <= 1e-6 * max(new_tr, 1e-30)):
                        need_pr = True
                elif diag_bound == 0.0:
                    pred_r = 0.0
                else:
                    need_pr = True

            if not need_tr and not need_pr:
                self.trust_radius = new_tr
                if pred_r > self.trust_radius:
                    beta_h, scale_factor = self.apply_trust_radius(
                        B, nold, pred_r, alpha_h, s_hsX, A_hh, BR_h,
                        s_hh=Ss_hh)
                    A *= scale_factor
                else:
                    beta_h = alpha_h.copy()
                ctrl[0] = 0.0
                ctrl[1] = 0.0
                ctrl[2] = float(B)
                ctrl[3] = float(A)
                ctrl[4] = float(self.trust_radius)
                ctrl[5:] = beta_h
            else:
                ctrl[0] = 1.0 if need_tr else 0.0
                ctrl[1] = 1.0 if need_pr else 0.0
                ctrl[2] = float(B)
                ctrl[3] = float(A)
                ctrl[4] = (float(trust_radius) if not need_tr else 0.0)
                ctrl[5:] = alpha_h

        self.world.broadcast(ctrl, 0)
        need_tr = ctrl[0] != 0.0
        need_pr = ctrl[1] != 0.0
        B = float(ctrl[2])
        A = float(ctrl[3])

        pk_built_for_alpha = False
        if not need_tr and not need_pr:
            self.trust_radius = float(ctrl[4])
            beta_h = ctrl[5:].copy()
        else:
            alpha_h = ctrl[5:].copy()
            if need_tr:
                tmp_1sX.data[:] = self.uk_1sX.data * A
                tmp_1sX.data += self.pk_1sX.data * B
                trust_radius = (self.trust_scale *
                                float(as_np(tmp_1sX.norm2().sum()))**0.5)
            else:
                trust_radius = float(ctrl[4])
            if self.trust_radius is None:
                self.trust_radius = trust_radius
            else:
                self.trust_radius = (self.trust_radius * trust_radius)**0.5

            self._linear_combine_grid(alpha_h, s_hsX.data, self.pk_1sX.data)
            pk_built_for_alpha = True
            predicted_radius = B * float(
                as_np(self.pk_1sX.norm2().sum()))**0.5
            ba_beta = np.empty(nh + 4, dtype=float)
            if self.world.rank == 0:
                if predicted_radius > self.trust_radius:
                    beta_h, scale_factor = self.apply_trust_radius(
                        B, nold, predicted_radius, alpha_h, s_hsX, A_hh, BR_h,
                        s_hh=Ss_hh)
                    A *= scale_factor
                    changed = 1.0
                else:
                    beta_h = alpha_h.copy()
                    changed = 0.0
                ba_beta[0] = changed
                ba_beta[1] = float(B)
                ba_beta[2] = float(A)
                ba_beta[3] = float(self.trust_radius)
                ba_beta[4:] = beta_h
            self.world.broadcast(ba_beta, 0)
            if ba_beta[0] != 0.0:
                pk_built_for_alpha = False
            B = float(ba_beta[1])
            A = float(ba_beta[2])
            self.trust_radius = float(ba_beta[3])
            beta_h = ba_beta[4:].copy()

        # Materialize final pk_1sX and uk_1sX once via BLAS GEMV
        if not pk_built_for_alpha:
            self._linear_combine_grid(beta_h, s_hsX.data, self.pk_1sX.data)
        self._linear_combine_grid(-beta_h, y_hsX.data, self.uk_1sX.data)
        self.uk_1sX.data += self.Rc_hsX[-1].data

        # Step 9: Finally mix the densities in one pass (no per-h full-grid
        # temporary difference arrays).
        beta_scaled = beta_h * t_norm_np
        sum_b = float(np.sum(beta_scaled))
        nt_idx = self.nt_hsX.current_indicies
        r_idx = self.R_hsX.current_indicies
        m_nt = max(nt_idx) + 1
        m_r = max(r_idx) + 1
        w_nt = np.zeros(m_nt, dtype=float)
        w_r = np.zeros(m_r, dtype=float)
        for h in range(nh):
            b_val = float(beta_scaled[h])
            w_nt[nt_idx[h]] += B * b_val
            w_r[r_idx[h]] += A * b_val
        w_nt[nt_idx[-1]] += 1.0 - B * sum_b
        w_r[r_idx[-1]] += A * (1.0 - sum_b)

        self._linear_combine_grid(
            w_nt, self.nt_hsX._n_hsX.data, nt_sX.data,
            w_r, self.R_hsX._n_hsX.data)
        if D_asii.data.size > 0:
            self._linear_combine_grid(
                w_nt, self.nt_hsX._D_hasii.data, D_asii.data,
                w_r, self.R_hsX._D_hasii.data)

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
                                As_hh: ArrayND,
                                *,
                                _broadcast: bool = True) -> float:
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
        if _broadcast:
            gb = np.array([float(good_broydenness)], dtype=float)
            self.world.broadcast(gb, 0)
            return float(gb[0])
        return float(good_broydenness)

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
