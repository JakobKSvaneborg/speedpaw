import numpy as np

import gpaw.cgpaw as cgpaw
from gpaw import debug
from gpaw.fd_operators import Laplace
from gpaw.transformers import Transformer


class Preconditioner:
    def __init__(self, gd0, kin0, dtype=float, block=1, xp=np, fp32=False):
        gd1 = gd0.coarsen()
        gd2 = gd1.coarsen()
        self._gd1 = gd1
        self._gd2 = gd2
        self._dtype = dtype
        self._block = block
        self.kin0 = kin0
        self.kin1 = Laplace(gd1, -0.5, 1, dtype, xp=xp)
        self.kin2 = Laplace(gd2, -0.5, 1, dtype, xp=xp)
        self.scratch0 = gd0.zeros((2, block), dtype, False, xp=xp)
        self._scratch1 = None
        self._scratch2 = None
        self.step = 0.66666666 / kin0.get_diagonal_element()

        self.restrictor_object0 = Transformer(gd0, gd1, 1, dtype, xp=xp)
        self.restrictor_object1 = Transformer(gd1, gd2, 1, dtype, xp=xp)
        self.interpolator_object2 = Transformer(gd2, gd1, 1, dtype, xp=xp)
        self.interpolator_object1 = Transformer(gd1, gd0, 1, dtype, xp=xp)
        self.restrictor0 = self.restrictor_object0.apply
        self.restrictor1 = self.restrictor_object1.apply
        self.interpolator2 = self.interpolator_object2.apply
        self.interpolator1 = self.interpolator_object1.apply
        self.xp = xp
        self.fp32 = bool(fp32)

        kin0_op = getattr(self.kin0, 'operator', None)
        kin1_op = getattr(self.kin1, 'operator', None)
        kin2_op = getattr(self.kin2, 'operator', None)
        t_objs = (self.restrictor_object0,
                  self.restrictor_object1,
                  self.interpolator_object1,
                  self.interpolator_object2)
        if (xp is np and kin0_op is not None and kin1_op is not None
                and kin2_op is not None
                and all(hasattr(t, 'transformer') for t in t_objs)):
            transformers = tuple(t.transformer for t in t_objs)
            if debug:
                transformers = tuple(
                    getattr(t, 'transformer', t) for t in transformers)
            self._c_args = transformers + (kin0_op, kin1_op, kin2_op)
            self.use_c_precond = True
        else:
            self._c_args = None
            self.use_c_precond = False
        if not (self.use_c_precond and self.fp32 and self.xp is np):
            self._scratch1 = gd1.zeros((3, block), dtype, False, xp=xp)
            self._scratch2 = gd2.zeros((3, block), dtype, False, xp=xp)
        self._scratch_cache = {}

    @property
    def scratch1(self):
        if self._scratch1 is None:
            self._scratch1 = self._gd1.zeros(
                (3, self._block), self._dtype, False, xp=self.xp)
        return self._scratch1

    @scratch1.setter
    def scratch1(self, value):
        self._scratch1 = value

    @property
    def scratch2(self):
        if self._scratch2 is None:
            self._scratch2 = self._gd2.zeros(
                (3, self._block), self._dtype, False, xp=self.xp)
        return self._scratch2

    @scratch2.setter
    def scratch2(self, value):
        self._scratch2 = value

    def _get_scratch_views(self, nb):
        views = self._scratch_cache.get(nb)
        if views is None:
            d0_buf = self.scratch0[0, :nb]
            q0 = self.scratch0[1, :nb]
            r1 = self.scratch1[0, :nb]
            d1 = self.scratch1[1, :nb]
            q1 = self.scratch1[2, :nb]
            r2 = self.scratch2[0, :nb]
            d2 = self.scratch2[1, :nb]
            q2 = self.scratch2[2, :nb]
            views = (d0_buf, q0, r1, d1, q1, r2, d2, q2)
            self._scratch_cache[nb] = views
        return views

    def calculate_kinetic_energy(self, psit_xG, kpt):
        return None

    def __call__(self, residuals, kpt=None, ekin=None, out=None, phases=None):
        if residuals.ndim == 3:
            if out is None:
                return self.__call__(residuals[np.newaxis], kpt,
                                     phases=phases)[0]
            return self.__call__(residuals[np.newaxis], kpt,
                                 out=out[np.newaxis], phases=phases)[0]

        if phases is None:
            phases = kpt.phase_cd

        nb = len(residuals)  # number of bands
        nb0 = self.scratch0.shape[1]
        if nb > nb0:
            assert out is not None
            for n1 in range(0, nb, nb0):
                self(residuals[n1:n1 + nb0], kpt, out=out[n1:n1 + nb0],
                     phases=phases)
            return out

        step = self.step
        d0_buf = self.scratch0[0, :nb]
        q0 = self.scratch0[1, :nb]
        d0 = d0_buf if out is None else out
        shares_fn = getattr(self.xp, 'shares_memory', None)
        aliased = (d0 is residuals) or (
            shares_fn is not None and bool(shares_fn(d0, residuals)))
        if (self.use_c_precond and self.xp is np and self._c_args is not None
                and residuals.flags.c_contiguous and d0.flags.c_contiguous
                and residuals.dtype == self.scratch0.dtype
                and d0.dtype == residuals.dtype
                and d0.dtype in (np.float64, np.complex128)
                and not aliased):
            if self.fp32:
                cgpaw.fd_precond(*self._c_args,
                                 d0, q0, None, None, None, None, None, None,
                                 residuals, None, step, phases, 1)
            else:
                _, _, r1, d1, q1, r2, d2, q2 = self._get_scratch_views(nb)
                cgpaw.fd_precond(*self._c_args,
                                 d0, q0, r1, d1, q1, r2, d2, q2,
                                 residuals, None, step, phases, 0)
            return d0
        d0_buf, q0, r1, d1, q1, r2, d2, q2 = self._get_scratch_views(nb)
        self.restrictor0(residuals, r1, phases)
        r1 *= -1.0
        d1[:] = r1
        d1 *= 4 * step
        self.kin1.apply(d1, q1, phases)
        q1 -= r1
        self.restrictor1(q1, r2, phases)
        d2[:] = r2
        d2 *= 16 * step
        self.kin2.apply(d2, q2, phases)
        q2 -= r2
        q2 *= 16 * step
        d2 -= q2
        self.interpolator2(d2, q1, phases)
        d1 -= q1
        self.kin1.apply(d1, q1, phases)
        q1 -= r1
        q1 *= 4 * step
        d1 -= q1
        d1 *= -1.0
        work_d0 = d0_buf if aliased else d0
        self.interpolator1(d1, work_d0, phases)
        self.kin0.apply(work_d0, q0, phases)
        q0 -= residuals
        q0 *= step
        work_d0 -= q0
        work_d0 *= -1.0
        if work_d0 is not d0:
            d0[:] = work_d0
        return d0
