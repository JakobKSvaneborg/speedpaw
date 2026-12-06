"""PAW Poisson-solvers.

Adds smooth compensation charges to the pseudo density.
"""
from __future__ import annotations

import numpy as np

from gpaw.atom.radialgd import EquidistantRadialGridDescriptor as RGD
from gpaw.atom.shapefunc import shape_functions
from gpaw.core import PWArray, PWDesc
from gpaw.core.atom_arrays import AtomArrays, AtomDistribution
from gpaw.gpu import cupy as cp, cupy_is_fake
from gpaw.new.pw.poisson import PWPoissonSolver
from gpaw.setup import Setups
from gpaw.spline import Spline

_CHARGE_H_SCRATCH_MAX_BYTES = 512 * 1024 * 1024
_GPU_ADD_INDEXED_KERNEL = None
_GPU_GATHER_ADD_KERNEL = None


def _get_gpu_add_indexed_kernel():
    global _GPU_ADD_INDEXED_KERNEL
    if _GPU_ADD_INDEXED_KERNEL is None:
        _GPU_ADD_INDEXED_KERNEL = cp.ElementwiseKernel(
            'raw T src, raw int64 idx',
            'raw T dst',
            'dst[idx[i]] += src[i];',
            'gpaw_paw_poisson_add_indexed')
    return _GPU_ADD_INDEXED_KERNEL


def _get_gpu_gather_add_kernel():
    global _GPU_GATHER_ADD_KERNEL
    if _GPU_GATHER_ADD_KERNEL is None:
        _GPU_GATHER_ADD_KERNEL = cp.ElementwiseKernel(
            'raw T src, raw int64 idx',
            'T dst',
            'dst += src[idx[i]];',
            'gpaw_paw_poisson_gather_add')
    return _GPU_GATHER_ADD_KERNEL


class PAWPoissonSolver:
    def __init__(self,
                 poisson_solver):
        self.poisson_solver = poisson_solver

    def vacuum_levels(self, potential) -> tuple[float, float]:
        return self.poisson_solver.vacuum_levels(potential)

    def move(self,
             relpos_ac: np.ndarray,
             atomdist: AtomDistribution) -> None:
        raise NotImplementedError

    def solve(self,
              nt_g: PWArray,
              Q_aL: AtomArrays,
              vt0_g: PWArray,
              vHt_h: PWArray | None = None) -> tuple[float,
                                                     PWArray,
                                                     AtomArrays]:
        raise NotImplementedError


class SlowPAWPoissonSolver(PAWPoissonSolver):
    """Solve Poisson-equation on very fine grid."""
    def __init__(self,
                 pwg: PWDesc,
                 # cutoff_a,
                 setups: Setups,
                 poisson_solver,
                 relpos_ac: np.ndarray,
                 atomdist: AtomDistribution,
                 xp=np):
        super().__init__(poisson_solver)
        self.xp = xp
        self.pwg = pwg
        self.pwg0 = pwg.new(comm=None)  # not distributed
        self.pwh = poisson_solver.pw
        self.ghat_aLh = setups.create_compensation_charges(
            self.pwh, relpos_ac, atomdist, xp)
        self.h_g, self.g_r = self.pwh.map_indices(self.pwg0)
        self._g0_is_identity = (
            len(self.g_r) == 1 and
            len(self.g_r[0]) == self.pwg0.shape[0] and
            np.array_equal(self.g_r[0], np.arange(self.pwg0.shape[0])))
        if xp is cp:
            self.h_g = cp.asarray(self.h_g, dtype=np.int64)
            self.g_r = [cp.asarray(g, dtype=np.int64) for g in self.g_r]
        self._charge_h: PWArray | None = None

    def __str__(self):
        return str(self.poisson_solver)

    def move(self,
             relpos_ac: np.ndarray,
             atomdist: AtomDistribution) -> None:
        self.ghat_aLh.move(relpos_ac, atomdist)

    def _get_charge_h(self) -> PWArray:
        if self._charge_h is not None:
            self._charge_h.data[:] = 0.0
            return self._charge_h
        charge_h = self.pwh.zeros(xp=self.xp)
        if charge_h.data.nbytes <= _CHARGE_H_SCRATCH_MAX_BYTES:
            self._charge_h = charge_h
        return charge_h

    def _solve(self,
               nt0_g: PWArray,
               Q_aL: AtomArrays,
               vt0_g: PWArray,
               vHt_h: PWArray | None = None,
               *,
               defer_energy: bool = False):
        charge_h = self._get_charge_h()
        self.ghat_aLh.add_to(charge_h, Q_aL)
        pwg = self.pwg
        use_gpu_idx = (
            self.xp is cp and not cupy_is_fake and
            self._g0_is_identity and pwg.comm.size == 1 and
            charge_h.data.flags.c_contiguous and
            nt0_g.data.flags.c_contiguous and
            vt0_g.data.flags.c_contiguous and
            charge_h.data.dtype == nt0_g.data.dtype and
            len(self.h_g) > 0)

        if pwg.comm.size == 1 and self._g0_is_identity:
            if use_gpu_idx:
                _get_gpu_add_indexed_kernel()(
                    nt0_g.data, self.h_g, charge_h.data,
                    size=len(self.h_g))
            else:
                charge_h.data[self.h_g] += nt0_g.data
        elif pwg.comm.rank == 0:
            for rank, g in enumerate(self.g_r):
                if rank == 0:
                    charge_h.data[self.h_g] += nt0_g.data[g]
                else:
                    pwg.comm.send(nt0_g.data[g], rank)
        else:
            data = self.xp.empty(len(self.h_g), complex)
            pwg.comm.receive(data, 0)
            charge_h.data[self.h_g] += data

        if vHt_h is None:
            vHt_h = self.pwh.zeros(xp=self.xp)

        if defer_energy and type(self.poisson_solver) is PWPoissonSolver:
            e_coulomb = self.poisson_solver._solve_deferred(vHt_h, charge_h)
        else:
            e_coulomb = self.poisson_solver.solve(vHt_h, charge_h)

        if pwg.comm.size == 1 and self._g0_is_identity:
            if (use_gpu_idx and vHt_h.data.flags.c_contiguous and
                    vHt_h.data.dtype == vt0_g.data.dtype):
                _get_gpu_gather_add_kernel()(
                    vHt_h.data, self.h_g, vt0_g.data)
            else:
                vt0_g.data += vHt_h.data[self.h_g]
        elif pwg.comm.rank == 0:
            for rank, g in enumerate(self.g_r):
                if rank == 0:
                    vt0_g.data[g] += vHt_h.data[self.h_g]
                else:
                    data = self.xp.empty(len(g), complex)
                    pwg.comm.receive(data, rank)
                    vt0_g.data[g] += data
        else:
            pwg.comm.send(vHt_h.data[self.h_g], 0)

        V_aL = self.ghat_aLh.integrate(vHt_h)

        return e_coulomb, vHt_h, V_aL

    def solve(self,
              nt0_g: PWArray,
              Q_aL: AtomArrays,
              vt0_g: PWArray,
              vHt_h: PWArray | None = None) -> tuple[float,
                                                     PWArray,
                                                     AtomArrays]:
        return self._solve(nt0_g, Q_aL, vt0_g, vHt_h, defer_energy=False)

    def force_contribution(self, Q_aL, vHt_h, nt_g):
        force_av = self.xp.zeros((len(Q_aL), 3))

        F_avL = self.ghat_aLh.derivative(vHt_h)
        for a, dF_vL in F_avL.items():
            force_av[a] += dF_vL @ Q_aL[a]

        return force_av

    def stress_contribution(self, vHt_h, nt_h, Q_aL):
        return self.ghat_aLh.stress_contribution(vHt_h, Q_aL)


class SimplePAWPoissonSolver(PAWPoissonSolver):
    """For testing only!"""
    def __init__(self,
                 pwg: PWDesc,
                 cutoff_a,
                 poisson_solver,
                 relpos_ac: np.ndarray,
                 atomdist: AtomDistribution,
                 xp=np):
        self.xp = xp
        self.pwg = pwg
        self.pwg0 = pwg.new(comm=None)  # not distributed
        self.poisson_solver = poisson_solver
        d = 0.005
        rgd = RGD(d, int(10.0 / d))
        cache: dict[float, list[Spline]] = {}
        ghat_al = []
        for rc in cutoff_a:
            if rc in cache:
                ghat_l = cache[rc]
            else:
                g_lg = shape_functions(rgd, 'gauss', rc, lmax=2)
                ghat_l = [rgd.spline(g_g, l=l) for l, g_g in enumerate(g_lg)]
                cache[rc] = ghat_l
            ghat_al.append(ghat_l)

        self.ghat_aLg = pwg.atom_centered_functions(
            ghat_al, relpos_ac, atomdist=atomdist, xp=xp)

    def solve(self,
              nt0_g: PWArray,
              Q_aL: AtomArrays,
              vt0_g: PWArray,
              vHt_g: PWArray | None = None):

        charge_g = self.pwg.empty(xp=self.xp)
        charge_g.scatter_from(nt0_g)
        self.ghat_aLg.add_to(charge_g, Q_aL)
        pwg = self.pwg
        if vHt_g is None:
            vHt_g = pwg.empty(xp=self.xp)
        e_coulomb = self.poisson_solver.solve(vHt_g, charge_g)
        vHt0_g = vHt_g.gather()
        if pwg.comm.rank == 0:
            vt0_g.data += vHt0_g.data
        V_aL = self.ghat_aLg.integrate(vHt_g)
        return e_coulomb, vHt_g, V_aL

    def force_contribution(self, Q_aL, vHt_g, nt_g):
        force_av = self.xp.zeros((len(Q_aL), 3))

        F_avL = self.ghat_aLg.derivative(vHt_g)
        for a, dF_vL in F_avL.items():
            force_av[a] += dF_vL @ Q_aL[a]
        return force_av
