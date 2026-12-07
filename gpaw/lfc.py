from math import pi
import numbers
from typing import TYPE_CHECKING

import numpy as np
from ase.units import Bohr

import gpaw.cgpaw as cgpaw
from gpaw import debug
from gpaw.gpu import as_np, as_numpy, as_xp, cupy_is_fake
from gpaw.new import trace
from gpaw.old.grid_descriptor import GridBoundsError, GridDescriptor
from gpaw.utilities import smallest_safe_grid_spacing
from gpaw.mpi import MPIComm

if TYPE_CHECKING:
    from gpaw.core import UGDesc

"""

===  =================================================
 M   Global localized function number.
 W   Global volume number.
 G   Global grid point number.
 g   Local (inside sphere) grid point number.
 i   Index into list of current spheres for current G.
===  =================================================

l
m
b
w

Global grid point number (*G*) for a 7*6 grid::
   -------------
  |5 . . . . . .|
  |4 . . . . . .|
  |3 9 . . . . .|
  |2 8 . . . . .|
  |1 7 . . . . .|
  |0 6 . . . . .|
   -------------

For this example *G* runs from 0 to 41.

Here is a sphere inside the box with grid points (*g*) numbered from 0
to 7::

   -------------
  |. . . . . . .|
  |. . . . 5 . .|
  |. . . 1 4 7 .|
  |. . . 0 3 6 .|
  |. . . . 2 . .|
  |. . . . . . .|
   -------------

~  _  ^  ~  ~
p  v  g  n  F
 i     L  c  M

i
d  d  d  d  d
s     s
   s     s
"""


class Sphere:
    def __init__(self, spline_j):
        self.spline_j = spline_j
        self.spos_c = None
        self.rank = None  # Rank corresponding to center
        self.ranks = None  # Ranks with at least some overlap
        self.Mmax = None
        self.A_wgm = None
        self.G_wb = None
        self.M_w = None
        self.sdisp_wc = None
        self.spline_idx_w = None
        self.normalized = False
        self.I_M = None

    def set_position(self, spos_c, gd, cut):
        if self.spos_c is not None and not (self.spos_c - spos_c).any():
            return False

        self.A_wgm = []
        self.G_wb = []
        self.M_w = []
        self.sdisp_wc = []
        self.spline_idx_w = []

        ng = 0
        M = 0
        for j, spline in enumerate(self.spline_j):
            rcut = spline.get_cutoff()
            l = spline.get_angular_momentum_number()
            for beg_c, end_c, sdisp_c in gd.get_boxes(spos_c, rcut, cut):
                pos_v = np.dot(spos_c - sdisp_c, gd.cell_cv)
                A_gm, G_b = cgpaw.spline_to_grid(
                    spline.spline,
                    beg_c, end_c, pos_v,
                    np.ascontiguousarray(gd.h_cv),
                    gd.n_c, gd.beg_c)
                if len(G_b) > 0:
                    self.A_wgm.append(A_gm)
                    self.G_wb.append(G_b)
                    self.M_w.append(M)
                    self.sdisp_wc.append(sdisp_c)
                    self.spline_idx_w.append(j)
                    ng += A_gm.shape[0]
                    assert A_gm.shape[0] > 0
            M += 2 * l + 1

        self.Mmax = M

        self.rank = gd.get_rank_from_position(spos_c)
        if ng == 0:
            self.ranks = None  # What about making empty lists instead?
            self.A_wgm = None
            self.G_wb = None
            self.M_w = None
            self.sdisp_wc = None
            self.spline_idx_w = None

        self.spos_c = spos_c.copy()
        self.normalized = False
        return True

    def get_function_count(self):
        return sum([2 * spline.get_angular_momentum_number() + 1
                    for spline in self.spline_j])

    def normalize(self, integral, a, dv, comm):
        """Normalize localized functions."""
        if self.normalized or integral < 1e-15:
            self.normalized = True
            yield None
            yield None
            yield None
            return

        I_M = np.zeros(self.Mmax)

        nw = len(self.A_wgm) // len(self.spline_j)
        assert nw * len(self.spline_j) == len(self.A_wgm)

        for M, A_gm in zip(self.M_w, self.A_wgm):
            I_m = A_gm.sum(axis=0)
            I_M[M:M + len(I_m)] += I_m * dv

        requests = []
        tag = a & 0x7fff
        if len(self.ranks) > 0:
            I_rM = np.empty((len(self.ranks), self.Mmax))
            for r, J_M in zip(self.ranks, I_rM):
                requests.append(comm.receive(J_M, r, tag, False))
        if self.rank != comm.rank:
            requests.append(comm.send(I_M, self.rank, tag, False))

        yield None

        for request in requests:
            comm.wait(request)

        requests = []
        if len(self.ranks) > 0:
            I_M += I_rM.sum(axis=0)
            for r in self.ranks:
                requests.append(comm.send(I_M, r, tag, False))
        if self.rank != comm.rank:
            requests.append(comm.receive(I_M, self.rank, tag, False))

        yield None

        for request in requests:
            comm.wait(request)

        w = 0
        for M, A_gm in zip(self.M_w, self.A_wgm):
            if M == 0:
                A_gm *= integral / I_M[0]
            else:
                A_gm -= (I_M[M:M + A_gm.shape[1]] / integral *
                         self.A_wgm[w % nw])
            w += 1
        self.normalized = True
        self.I_M = I_M
        yield None

    def estimate_gridpointcount(self, gd):
        points = 0.0
        for spline in self.spline_j:
            l = spline.get_angular_momentum_number()
            rc = spline.get_cutoff()
            points += 4.0 * np.pi / 3.0 * rc**3 / gd.dv * (2 * l + 1)
        return points


# Quick hack: base class to share basic functionality across LFC classes
class BaseLFC:
    def dict(self, shape=(), derivative=False, zero=False):
        if isinstance(shape, int):
            shape = (shape,)
        if derivative:
            assert not zero
            c_axiv = {}
            for a in self.my_atom_indices:
                ni = self.get_function_count(a)
                c_axiv[a] = np.empty(shape + (ni, 3), self.dtype)
            return c_axiv
        else:
            c_axi = {}
            for a in self.my_atom_indices:
                ni = self.get_function_count(a)
                c_axi[a] = np.empty(shape + (ni,), self.dtype)
                if zero:
                    c_axi[a][:] = 0.0
            return c_axi

    def estimate_memory(self, mem):
        points = 0
        for sphere in self.sphere_a:
            points += sphere.estimate_gridpointcount(self.gd)
        nbytes = points * mem.floatsize
        mem.setsize(nbytes / self.gd.comm.size)  # Assume equal distribution


class LocalizedFunctionsCollection(BaseLFC):
    """LocalizedFunctionsCollection

    Utilizes that localized functions can be stored on a spherical subset of
    the uniform grid, as opposed to LocalizedFunctionsCollection which is just
    a wrapper around the old localized_functions which use rectangular grids.

    """
    def __init__(self, gd, spline_aj, kd=None, cut=False, dtype=float,
                 integral=None, forces=None, xp=np,
                 gpu_add_and_integrate=True):
        self.gd = gd
        self.kd = kd
        self.sphere_a = [Sphere(spline_j) for spline_j in spline_aj]
        self.cut = cut
        if np.issubdtype(dtype, np.floating):
            self.dtype = float
        elif np.issubdtype(dtype, np.complexfloating):
            self.dtype = complex
        else:
            self.dtype = dtype
        self.Mmax = None
        self.xp = xp

        # There is a legacy GPU LFC object code for two functions,
        # this enables them.
        self.gpu_add_and_integrate = gpu_add_and_integrate

        if kd is None:
            self.ibzk_qc = np.zeros((1, 3))
            self.gamma = True
        else:
            self.ibzk_qc = kd.ibzk_qc
            self.gamma = kd.gamma

        # Global or local M-indices?
        self.use_global_indices = False

        if integral is not None:
            if isinstance(integral, (float, int)):
                self.integral_a = np.empty(len(spline_aj))
                self.integral_a[:] = integral
            else:
                self.integral_a = np.array(integral)
        else:
            self.integral_a = None

        self.my_atom_indices = None
        self.lfc = None

    def set_positions(self, spos_ac, atom_partition=None) -> bool:
        """Set positions and return True if any atoms have migrated to
        another rank.
        """
        assert len(spos_ac) == len(self.sphere_a)
        spos_ac = np.asarray(spos_ac)
        movement = False
        old_ranks = [sphere.rank for sphere in self.sphere_a]
        for a, (spos_c, sphere) in enumerate(zip(spos_ac, self.sphere_a)):
            try:
                movement |= sphere.set_position(spos_c, self.gd, self.cut)
            except GridBoundsError as e:
                e.args = (f'Atom {a} too close to edge: {e}',)
                raise

        if self.my_atom_indices is None:
            self._update(spos_ac)
            return False

        if movement:
            self._update(spos_ac)
            for rank, sphere in zip(old_ranks, self.sphere_a):
                if rank != sphere.rank:
                    return True
        return False

    def _update(self, spos_ac):
        nB = 0
        nW = 0
        self.my_atom_indices = []
        self.atom_indices = []
        M = 0
        self.M_a = []
        for a, sphere in enumerate(self.sphere_a):
            self.M_a.append(M)
            if sphere.rank == self.gd.comm.rank:
                self.my_atom_indices.append(a)
            G_wb = sphere.G_wb
            if G_wb:
                nB += sum([len(G_b) for G_b in G_wb])
                nW += len(G_wb)
                self.atom_indices.append(a)

                if not self.use_global_indices:
                    M += sphere.Mmax

            if self.use_global_indices:
                M += sphere.Mmax

        self.Mmax = M

        natoms = len(spos_ac)
        # Holm-Nielsen check:
        if (self.gd.comm.sum_scalar(float(sum(self.my_atom_indices))) !=
            natoms * (natoms - 1) // 2):
            raise ValueError('Holm-Nielsen check failed.  Grid might be '
                             'too coarse.  Use h < %.3f'
                             % (smallest_safe_grid_spacing * Bohr))

        self.M_W = np.empty(nW, np.intc)
        self.G_B = np.empty(nB, np.intc)
        self.W_B = np.empty(nB, np.intc)
        self.A_Wgm = []
        sdisp_Wc = np.empty((nW, 3), int)
        self.pos_Wv = np.empty((nW, 3))

        B1 = 0
        W = 0
        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            self.A_Wgm.extend(sphere.A_wgm)
            nw = len(sphere.M_w)
            self.M_W[W:W + nw] = self.M_a[a] + np.array(sphere.M_w)
            sdisp_Wc[W:W + nw] = sphere.sdisp_wc
            self.pos_Wv[W:W + nw] = np.dot(spos_ac[a] -
                                           np.array(sphere.sdisp_wc),
                                           self.gd.cell_cv)
            for G_b in sphere.G_wb:
                B2 = B1 + len(G_b)
                self.G_B[B1:B2] = G_b
                self.W_B[B1:B2:2] = W
                self.W_B[B1 + 1:B2 + 1:2] = -W - 1
                B1 = B2
                W += 1
        assert B1 == nB

        if self.gamma:
            if self.dtype == float:
                self.phase_qW = np.empty((0, nW), complex)
            else:
                # TDDFT calculation:
                self.phase_qW = np.ones((1, nW), complex)
        else:
            self.phase_qW = np.exp(2j * pi * np.inner(self.ibzk_qc, sdisp_Wc))

        indices = np.argsort(self.G_B, kind='mergesort')
        self.G_B = self.G_B[indices]
        self.W_B = self.W_B[indices]

        # Find out which ranks have a piece of the
        # localized functions:
        x_a = np.zeros(natoms, bool)
        x_a[self.atom_indices] = True
        x_a[self.my_atom_indices] = False
        x_ra = np.empty((self.gd.comm.size, natoms), bool)
        self.gd.comm.all_gather(x_a, x_ra)
        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            if sphere.rank == self.gd.comm.rank:
                sphere.ranks = x_ra[:, a].nonzero()[0]
            else:
                sphere.ranks = []

        if self.integral_a is not None:
            iterators = []
            for a in self.atom_indices:
                iterator = self.sphere_a[a].normalize(self.integral_a[a], a,
                                                      self.gd.dv,
                                                      self.gd.comm)
                iterators.append(iterator)
            for i in range(3):
                for iterator in iterators:
                    next(iterator)

        self.lfc = cgpaw.LFC(self.A_Wgm, self.M_W, self.G_B, self.W_B,
                             self.gd.dv, self.phase_qW,
                             self.gpu_add_and_integrate
                             and self.xp is not np
                             and not cupy_is_fake)

        return sdisp_Wc

    def M_to_ai(self, src_xM, dst_axi):
        xshape = src_xM.shape[:-1]
        src_xM = src_xM.reshape(np.prod(xshape), self.Mmax)
        for a in self.my_atom_indices:
            M1 = self.M_a[a]
            M2 = M1 + self.sphere_a[a].Mmax
            dst_axi[a] = src_xM[:, M1:M2].copy()

    def ai_to_M(self, src_axi, dst_xM):
        xshape = dst_xM.shape[:-1]
        dst_xM = dst_xM.reshape(np.prod(xshape), self.Mmax)
        for a in self.my_atom_indices:
            M1 = self.M_a[a]
            M2 = M1 + self.sphere_a[a].Mmax
            dst_xM[:, M1:M2] = src_axi[a]

    def add(self, a_xG, c_axi=1.0, q=-1):
        """Add localized functions to extended arrays.

        ::

                   --  a     a
          a (G) += >  c   Phi (G)
           x       --  xi    i
                   a,i
        """

        assert not self.use_global_indices
        if q == -1:
            assert self.dtype == float

        if isinstance(c_axi, float):
            assert q == -1 and a_xG.ndim == 3
            c_xM = self.xp.empty(self.Mmax)
            c_xM.fill(c_axi)
            if self.xp is np:
                self.lfc.add(c_xM, a_xG, q)
            elif cupy_is_fake:
                self.lfc.add(c_xM._data, a_xG._data, q)
            else:
                assert self.gpu_add_and_integrate
                self.lfc.add_gpu(c_xM.data.ptr,
                                 c_xM.shape,
                                 a_xG.data.ptr,
                                 a_xG.shape, q)
            return

        dtype = a_xG.dtype

        if debug:
            assert a_xG.ndim >= 3
            assert sorted(c_axi.keys()) == self.my_atom_indices
            for c_xi in c_axi.values():
                assert c_xi.dtype == dtype

        comm = self.gd.comm
        xshape = a_xG.shape[:-3]
        assert len(xshape) <= 1
        requests = []
        M1 = 0
        b_axi = {}
        for a in self.atom_indices:
            c_xi = c_axi.get(a)
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            tag = a & 0x7fff
            if c_xi is None:
                c_xi = self.xp.empty(xshape + (sphere.Mmax,), dtype)
                b_axi[a] = c_xi
                requests.append(comm.receive(c_xi, sphere.rank, tag, False))
            else:
                for r in sphere.ranks:
                    requests.append(comm.send(c_xi.copy(), r, tag, False))

            M1 = M2

        for request in requests:
            comm.wait(request)

        c_xM = self.xp.empty(xshape + (self.Mmax,), dtype)
        M1 = 0
        for a in self.atom_indices:
            c_xi = c_axi.get(a)
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            if c_xi is None:
                c_xi = b_axi[a]
            c_xM[..., M1:M2] = c_xi
            M1 = M2

        if self.xp is np:
            self.lfc.add(c_xM, a_xG, q)
        elif cupy_is_fake:
            self.lfc.add(c_xM._data, a_xG._data, q)
        else:
            self.lfc.add_gpu(c_xM.data.ptr,
                             c_xM.shape,
                             a_xG.data.ptr,
                             a_xG.shape, q)

    def add_derivative(self, a, v, a_xG, c_axi=1.0, q=-1):
        """Add derivative of localized functions on atom to extended arrays.

        Parameters:

        a: int
            Atomic index of the derivative
        v: int
            Cartesian coordinate of the derivative (0, 1 or 2)

        This function adds the following sum to the extended arrays::

                   --  a      a
          a (G) += >  c   dPhi  (G)
           x       --  xi     iv
                    i

        where::

              a        d     a
          dPhi  (G) =  -- Phi (g)
              iv       dv    i

        is the derivative of the Phi^a and v is either x, y, or z.

        """

        assert v in [0, 1, 2]
        assert not self.use_global_indices

        if q == -1:
            assert self.dtype == float

        if isinstance(c_axi, float):
            assert q == -1
            c_xM = np.empty(self.Mmax)
            c_xM.fill(c_axi)
            self.lfc.add(c_xM, a_xG, q)
            return

        dtype = a_xG.dtype

        if debug:
            assert a_xG.ndim >= 3
            assert dtype == self.dtype
            if isinstance(c_axi, dict):
                assert sorted(c_axi.keys()) == self.my_atom_indices
            for c_xi in c_axi.values():
                assert c_xi.dtype == dtype

        cspline_M = []
        for a_ in self.atom_indices:
            for spline in self.sphere_a[a_].spline_j:
                nm = 2 * spline.get_angular_momentum_number() + 1
                cspline_M.extend([spline.spline] * nm)

        # Temp solution - set all coefficient to zero except for those at
        # atom a

        # Coefficient indices for atom a
        M1 = self.M_a[a]
        M2 = M1 + self.sphere_a[a].Mmax

        if isinstance(c_axi, float):
            assert q == -1
            c_xM = np.zeros(self.Mmax)
            c_xM[..., M1:M2] = c_axi
        else:
            xshape = a_xG.shape[:-3]
            c_xM = np.zeros(xshape + (self.Mmax,), dtype)
            c_xM[..., M1:M2] = c_axi[a]

        gd = self.gd

        self.lfc.add_derivative(c_xM, a_xG, np.ascontiguousarray(gd.h_cv),
                                gd.n_c, cspline_M,
                                gd.beg_c, self.pos_Wv, a, v, q)

    def integrate(self, a_xG, c_axi, q=-1, add_to=False):
        """Calculate integrals of arrays times localized functions.

        ::

                   /             a*
          c_axi =  | dG a (G) Phi  (G)
                   /     x       i

        """
        assert not add_to
        assert not self.use_global_indices
        if q == -1:
            assert self.dtype == float

        xshape = a_xG.shape[:-3]
        dtype = a_xG.dtype

        if debug:
            assert self.dtype == dtype
            assert a_xG.ndim >= 3
            assert sorted(c_axi.keys()) == self.my_atom_indices
            for c_xi in c_axi.values():
                assert c_xi.shape[:-1] == xshape

        comm = self.gd.comm

        c_xM = self.xp.zeros(xshape + (self.Mmax,), dtype)
        if self.xp is np:
            self.lfc.integrate(a_xG, c_xM, q)
        elif cupy_is_fake:
            self.lfc.integrate(a_xG._data, c_xM._data, q)
        else:
            assert self.gpu_add_and_integrate
            self.lfc.integrate_gpu(a_xG.data.ptr,
                                   a_xG.shape,
                                   c_xM.data.ptr,
                                   c_xM.shape, q)
            c_xM *= self.gd.dv

        rank = comm.rank
        srequests = []
        rrequests = []
        c_arxi = {}
        b_axi = {}
        M1 = 0
        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            tag = a & 0x7fff
            if sphere.rank != rank:
                c_xi = c_xM[..., M1:M2].copy()
                b_axi[a] = c_xi
                srequests.append(comm.send(c_xi,
                                           sphere.rank, tag, False))
            else:
                if len(sphere.ranks) > 0:
                    c_rxi = self.xp.empty(
                        sphere.ranks.shape + xshape + (M2 - M1,),
                        dtype)
                    c_arxi[a] = c_rxi
                    for r, b_xi in zip(sphere.ranks, c_rxi):
                        rrequests.append(comm.receive(b_xi, r, tag, False))
            M1 = M2

        for request in rrequests:
            comm.wait(request)

        M1 = 0
        for a in self.atom_indices:
            c_xi = c_axi.get(a)
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            if c_xi is not None:
                if len(sphere.ranks) > 0:
                    if c_xM.shape[-1] > M1:
                        c_xi[:] = c_xM[..., M1:M2] + c_arxi[a].sum(axis=0)
                elif c_xM.shape[-1] > M1:
                    c_xi[:] = c_xM[..., M1:M2]
            M1 = M2

        for request in srequests:
            comm.wait(request)

    def derivative(self, a_xG, c_axiv, q=-1):
        """Calculate x-, y-, and z-derivatives of localized function integrals.

        ::

                    /              a*
          c_axiv =  | dG a (G) dPhi  (G)
                    /     x        iv

        where::


              a        d     a
          dPhi  (G) =  -- Phi (g)
              iv       dv    i


        and v is either x, y, or z, and R^a_v is the center of Phi^a.

        Notice that d Phi^a_i / dR^a_v == - d Phi^a_i / d v.

        """

        assert not self.use_global_indices

        if debug:
            assert a_xG.ndim >= 3
            assert sorted(c_axiv.keys()) == self.my_atom_indices

        if self.integral_a is not None:
            # assert q == -1
            assert a_xG.ndim == 3
            assert a_xG.dtype == float
            a_cpu = (a_xG if self.xp is np
                     else np.ascontiguousarray(as_np(a_xG)))
            self._normalized_derivative(a_cpu, c_axiv)
            return

        dtype = a_xG.dtype
        a_xG_cpu = (a_xG if self.xp is np
                    else np.ascontiguousarray(as_np(a_xG)))

        xshape = a_xG_cpu.shape[:-3]
        c_xMv = np.zeros(xshape + (self.Mmax, 3), dtype)
        cspline_M = []
        for a in self.atom_indices:
            for spline in self.sphere_a[a].spline_j:
                nm = 2 * spline.get_angular_momentum_number() + 1
                cspline_M.extend([spline.spline] * nm)

        gd = self.gd
        self.lfc.derivative(a_xG_cpu, c_xMv, np.ascontiguousarray(gd.h_cv),
                            gd.n_c, cspline_M,
                            gd.beg_c, self.pos_Wv, q)

        comm = self.gd.comm
        rank = comm.rank
        srequests = []
        rrequests = []
        c_arxiv = {}  # see also https://arXiv.org
        b_axiv = {}
        M1 = 0
        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            tag = a & 0x7fff
            if sphere.rank != rank:
                c_xiv = c_xMv[..., M1:M2, :].copy()
                b_axiv[a] = c_xiv
                srequests.append(comm.send(c_xiv,
                                           sphere.rank, tag, False))
            else:
                if len(sphere.ranks) > 0:
                    c_rxiv = np.empty(sphere.ranks.shape + xshape +
                                      (M2 - M1, 3), dtype)
                    c_arxiv[a] = c_rxiv
                    for r, b_xiv in zip(sphere.ranks, c_rxiv):
                        rrequests.append(comm.receive(b_xiv, r, tag, False))
            M1 = M2

        for request in rrequests:
            comm.wait(request)

        M1 = 0
        for a in self.atom_indices:
            c_xiv = c_axiv.get(a)
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            if c_xiv is not None:
                if len(sphere.ranks) > 0:
                    val = c_xMv[..., M1:M2, :] + c_arxiv[a].sum(axis=0)
                else:
                    val = c_xMv[..., M1:M2, :]
                c_xiv[:] = val if self.xp is np else as_xp(val, self.xp)
            M1 = M2

        for request in srequests:
            comm.wait(request)

    def _normalized_derivative(self, a_G, c_aiv):
        """Calculate x-, y-, and z-derivatives of localized function integrals.

        Calculates the derivatives of this integral::

           a       /  _   _   a  -   _a
          A     =  | dr a(r) f  (r - R ),
           lm      /          lm

                    a
                  dA
                    lm
          c_aiv = ----,
                    a
                   R
                    v

        where v is either x, y, or z and i=l**2+m.  Note that the
        actual integrals used are normalized::

                      a
          ~a     a   I
          f   = f   ---,
           00    00  a
                    I
                     00

        and for l > 0::

                           a
                          I
          ~a     a     a   lm
          f   = f   - f   ---,
           lm    lm    00  a
                          I
                           00

        where

        ::

           a       /  _ -a  _   _a
          I     =  | dr f  (r - R ),
           lm      /     lm


        so the derivative look pretty ugly!
        """

        c_Mv = np.zeros((self.Mmax, 7))

        cspline_M = []
        for a in self.atom_indices:
            for spline in self.sphere_a[a].spline_j:
                nm = 2 * spline.get_angular_momentum_number() + 1
                cspline_M.extend([spline.spline] * nm)
        gd = self.gd
        a_cpu = a_G if self.xp is np else np.ascontiguousarray(as_np(a_G))
        self.lfc.normalized_derivative(a_cpu, c_Mv,
                                       np.ascontiguousarray(gd.h_cv), gd.n_c,
                                       cspline_M,
                                       gd.beg_c, self.pos_Wv)

        comm = self.gd.comm
        rank = comm.rank
        srequests = []
        rrequests = []
        c_ariv = {}
        b_aiv = {}
        M1 = 0
        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            tag = a & 0x7fff
            if sphere.rank != rank:
                c_iv = c_Mv[M1:M2].copy()
                b_aiv[a] = c_iv
                srequests.append(comm.send(c_iv, sphere.rank, tag, False))
            else:
                if len(sphere.ranks) > 0:
                    c_riv = np.empty((len(sphere.ranks), M2 - M1, 7))
                    c_ariv[a] = c_riv
                    for r, b_iv in zip(sphere.ranks, c_riv):
                        rrequests.append(comm.receive(b_iv, r, tag, False))
            M1 = M2

        for request in rrequests:
            comm.wait(request)

        M1 = 0
        for a in self.atom_indices:
            c_iv = c_aiv.get(a)
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            if c_iv is not None:
                I = self.integral_a[a]
                if I > 1e-15:
                    if len(sphere.ranks) > 0:
                        c_Mv[M1:M2] += c_ariv[a].sum(axis=0)
                    I_L = sphere.I_M
                    I0 = I_L[0]
                    c_Lv = c_Mv[M1:M2, :3]
                    b_Lv = c_Mv[M1:M2, 3:6]
                    A0 = c_Mv[M1, 6]
                    val = np.empty((M2 - M1, 3), dtype=c_iv.dtype)
                    val[0, :] = (I / I0 * c_Lv[0] -
                                 I / I0**2 * b_Lv[0] * A0)
                    val[1:, :] = (c_Lv[1:] -
                                  np.outer(I_L[1:] / I0, c_Lv[0]) -
                                  A0 / I0 * b_Lv[1:] +
                                  A0 / I0**2 * np.outer(I_L[1:], b_Lv[0]))
                    c_iv[:] = val if self.xp is np else as_xp(val, self.xp)
                else:
                    c_iv[:] = 0.0

            M1 = M2

        for request in srequests:
            comm.wait(request)

    def second_derivative(self, a_xG, c_axivv, q=-1):
        """Calculate second derivatives.

        Works only for this type of input for now::

              second_derivative(self, a_G, c_avv, q=-1)

        ::

                              2 a _ _a
                   /  _   _  d f (r-R )
          c_avv =  | dr a(r) ----------
                   /             a  a
                               dR dR
                                 i  j
        """

        assert not self.use_global_indices

        if debug:
            assert a_xG.ndim == 3
            assert a_xG.dtype == self.dtype
            assert sorted(c_axivv.keys()) == self.my_atom_indices

        dtype = a_xG.dtype

        c_Mvv = np.zeros((self.Mmax, 3, 3), dtype)

        cspline_M = []
        for a in self.atom_indices:
            # Works only for atoms with a single function
            assert len(self.sphere_a[a].spline_j) == 1
            spline = self.sphere_a[a].spline_j[0]
            # that is spherical symmetric
            assert spline.get_angular_momentum_number() == 0
            cspline_M.append(spline.spline)

        gd = self.gd

        self.lfc.second_derivative(a_xG, c_Mvv, np.ascontiguousarray(gd.h_cv),
                                   gd.n_c, cspline_M,
                                   gd.beg_c, self.pos_Wv, q)

        comm = self.gd.comm
        rank = comm.rank
        srequests = []
        rrequests = []
        c_arvv = {}
        b_avv = {}
        M1 = 0

        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            tag = a & 0x7fff
            if sphere.rank != rank:
                c_vv = c_Mvv[M1:M2].copy()
                b_avv[a] = c_vv
                srequests.append(comm.send(c_vv, sphere.rank, tag, False))
            else:
                if len(sphere.ranks) > 0:
                    c_rvv = np.empty(sphere.ranks.shape + (3, 3), dtype)
                    c_arvv[a] = c_rvv
                    for r, b_vv in zip(sphere.ranks, c_rvv):
                        rrequests.append(comm.receive(b_vv, r, tag, False))
            M1 = M2

        for request in rrequests:
            comm.wait(request)

        M1 = 0
        for a in self.atom_indices:
            c_vv = c_axivv.get(a)
            sphere = self.sphere_a[a]
            M2 = M1 + sphere.Mmax
            if c_vv is not None:
                if len(sphere.ranks) > 0:
                    c_vv[:] = c_Mvv[M1] + c_arvv[a].sum(axis=0)
                else:
                    c_vv[:] = c_Mvv[M1]
            M1 = M2

        for request in srequests:
            comm.wait(request)

    def griditer(self):
        """Iterate over grid points."""
        self.g_W = np.zeros(len(self.M_W), np.intc)
        self.current_lfindices = []
        G1 = 0
        for W, G in zip(self.W_B, self.G_B):
            G2 = G

            yield G1, G2

            self.g_W[self.current_lfindices] += G2 - G1

            if W >= 0:
                self.current_lfindices.append(W)
            else:
                self.current_lfindices.remove(-1 - W)

            G1 = G2

    def get_function_count(self, a):
        return self.sphere_a[a].get_function_count()


_MAX_DENSE_VXMM_BYTES = 128 * 1024 * 1024


def _coalesce_mask_slices(
        mask_1d: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    idx = np.flatnonzero(mask_1d)
    n = len(idx)
    if n == 0:
        return np.empty(0, dtype=np.intc), []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [n]))
    slices = [(int(idx[s]), int(idx[e - 1]) + 1, int(s), int(e))
              for s, e in zip(starts, ends)]
    return idx.astype(np.intc), slices


class SparseDisplacedPotentialMatrices:
    """Memory-bounded potential matrix storage for displaced periodic images.

    Stores ``V_0`` (``x = 0``) densely of shape ``(Mloc, Mmax)`` and each
    active ``x > 0`` slice compressed to only its active ``(rows_x, cols_x)``
    submatrix.
    """

    def __init__(self,
                 V_0: np.ndarray,
                 V_sub: list[np.ndarray | None],
                 row_slices_x: list[list[tuple[int, int, int, int]]],
                 col_slices_x: list[list[tuple[int, int, int, int]]],
                 sdisp_xc: np.ndarray,
                 Mloc: int,
                 Mmax: int,
                 xp=np):
        self.V_0 = V_0
        self.V_sub = V_sub
        self.row_slices_x = row_slices_x
        self.col_slices_x = col_slices_x
        self.sdisp_xc = sdisp_xc
        self.Mloc = Mloc
        self.Mmax = Mmax
        self.xp = xp
        self.shape = (len(sdisp_xc), Mloc, Mmax)
        self.dtype = V_0.dtype

    def __len__(self) -> int:
        return len(self.sdisp_xc)

    def __getitem__(self, x):
        if isinstance(x, slice):
            start, stop, step = x.indices(len(self.sdisp_xc))
            indices = range(start, stop, step)
            if not indices:
                out = np.empty((0, self.Mloc, self.Mmax), dtype=self.dtype)
            else:
                out = np.stack([self._get_single(i) for i in indices], axis=0)
            return out if self.xp is np else self.xp.asarray(out)
        if isinstance(x, numbers.Integral):
            out = self._get_single(int(x))
            return out if self.xp is np else self.xp.asarray(out)
        raise TypeError(f'Unsupported index type: {type(x)!r}')

    def _get_single(self, x: int) -> np.ndarray:
        nx = len(self.sdisp_xc)
        if x < 0:
            x += nx
        if x < 0 or x >= nx:
            raise IndexError(f'index {x} out of range for length {nx}')
        if x == 0:
            return self.V_0
        out = np.zeros((self.Mloc, self.Mmax), dtype=self.dtype)
        V_sub = self.V_sub[x]
        if V_sub is not None and V_sub.size > 0:
            for r0, r1, ri0, ri1 in self.row_slices_x[x]:
                dst_r = out[r0:r1]
                src_r = V_sub[ri0:ri1]
                for c0, c1, ci0, ci1 in self.col_slices_x[x]:
                    dst_r[:, c0:c1] = src_r[:, ci0:ci1]
        return out

    def to_dense(self):
        out = np.zeros(self.shape, dtype=self.dtype)
        out[0] = self.V_0
        for x in range(1, len(self.sdisp_xc)):
            if self.V_sub[x] is not None and self.V_sub[x].size > 0:
                out[x] = self._get_single(x)
        return out if self.xp is np else self.xp.asarray(out)

    def _accumulate_kpt_cpu(self, kpt_c: np.ndarray,
                            out_MM_data: np.ndarray) -> None:
        out_MM_data.real[:] = self.V_0
        out_MM_data.imag[:] = 0.0
        if len(self.sdisp_xc) <= 1:
            return
        phase_x = np.exp(-2j * np.pi * (self.sdisp_xc[1:] @ kpt_c))
        for x in range(1, len(self.sdisp_xc)):
            V_sub = self.V_sub[x]
            if V_sub is None or V_sub.size == 0:
                continue
            ph = 2.0 * phase_x[x - 1]
            r_slices = self.row_slices_x[x]
            c_slices = self.col_slices_x[x]
            if len(r_slices) == 1 and len(c_slices) == 1:
                r0, r1, ri0, ri1 = r_slices[0]
                c0, c1, ci0, ci1 = c_slices[0]
                out_MM_data[r0:r1, c0:c1] += ph * V_sub[ri0:ri1, ci0:ci1]
            else:
                scaled = ph * V_sub
                for r0, r1, ri0, ri1 in r_slices:
                    dst_r = out_MM_data[r0:r1]
                    src_r = scaled[ri0:ri1]
                    for c0, c1, ci0, ci1 in c_slices:
                        dst_r[:, c0:c1] += src_r[:, ci0:ci1]

    def accumulate_kpt(self, kpt_c: np.ndarray, out_MM_data) -> None:
        if self.Mloc == 0 or self.Mmax == 0:
            return
        if self.xp is np:
            self._accumulate_kpt_cpu(kpt_c, out_MM_data)
        else:
            tmp_MM = np.empty((self.Mloc, self.Mmax), dtype=complex)
            self._accumulate_kpt_cpu(kpt_c, tmp_MM)
            out_MM_data[:] = self.xp.asarray(tmp_MM)


_MAX_KPT_SPLIT_BYTES = 64 * 1024 * 1024


class BasisFunctions(LocalizedFunctionsCollection):
    def __init__(self,
                 gd: GridDescriptor,
                 spline_aj, kd=None, cut=False, dtype=float,
                 integral=None, forces=None, xp=np,
                 gpu_add_and_integrate=True):
        super().__init__(gd, spline_aj, kd, cut, dtype, integral, forces,
                         xp=xp, gpu_add_and_integrate=gpu_add_and_integrate)
        self.use_global_indices = True
        self.Mstart = None
        self.Mstop = None
        self.grid: UGDesc
        self.kpt_band_comm: MPIComm
        self._x_sparse_cache: dict = {}
        self._kpt_split_compat: dict = {}
        self._gpu_spline_pool = None
        self._gpu_spline_id_map: dict[int, int] | None = None
        self._gpu_spline_supported: bool | None = None
        self._gpu_lfc = None
        self._gpu_lfc_built = False
        self._gpu_x_W = None
        self._gpu_x_map = None
        self._gpu_conjphase_q: dict = {}
        self._gpu_conjphase_bytes: int = 0

    @trace
    def set_positions(self, spos_ac):
        super().set_positions(spos_ac)
        self.Mstart = 0
        self.Mstop = self.Mmax
        self._x_sparse_cache = {}
        self._kpt_split_compat = {}

    def _update(self, spos_ac):
        sdisp_Wc = super()._update(spos_ac)
        self._x_sparse_cache = {}
        self._kpt_split_compat = {}
        self._gpu_lfc = None
        self._gpu_lfc_built = False
        self._gpu_x_W = None
        self._gpu_x_map = None
        self._gpu_conjphase_q = {}
        self._gpu_conjphase_bytes = 0
        self._h_cv_c = None
        self._cspline_M_arr = None

        if not self.gamma or self.dtype == complex:
            x_W, sdisp_xc = self.create_displacement_arrays(sdisp_Wc)
            if (len(sdisp_xc) > 1 and
                    hasattr(self.lfc, 'active_x_displacements')):
                mask = self.lfc.active_x_displacements(x_W, len(sdisp_xc))
                used_idx = np.flatnonzero(mask)
                self._x_map = np.full(len(sdisp_xc), -1, dtype=np.intc)
                self._x_map[used_idx] = np.arange(len(used_idx), dtype=np.intc)
                self.sdisp_xc = np.ascontiguousarray(sdisp_xc[used_idx])
            else:
                self._x_map = None
                self.sdisp_xc = sdisp_xc
            self.x_W = x_W
        return sdisp_Wc

    def _get_gpu_lfc(self):
        """Lazily build and cache C++/CUDA LFCGpu for device contractions."""
        if self.xp is np or cupy_is_fake:
            return None
        if self._gpu_lfc_built:
            return self._gpu_lfc
        self._gpu_lfc_built = True

        if self.integral_a is not None:
            return None
        lfc_sub = getattr(cgpaw, 'lfc', None)
        if (lfc_sub is None or
                not hasattr(lfc_sub, 'LFCBuilder') or
                not hasattr(lfc_sub, 'SplinePoolGpu')):
            return None

        if self._gpu_spline_supported is False:
            return None
        if self._gpu_spline_pool is None:
            sp_builder = lfc_sub.LFCBuilder()
            id_map: dict[int, int] = {}
            n_sp = 0
            for sphere in self.sphere_a:
                for spline in sphere.spline_j:
                    sid = id(spline)
                    if sid in id_map:
                        continue
                    l_val = spline.get_angular_momentum_number()
                    npts = spline.get_npoints()
                    rcut = float(spline.get_cutoff())
                    if l_val < 0 or l_val > 4 or npts < 3 or rcut <= 0.0:
                        self._gpu_spline_supported = False
                        return None
                    bp = np.linspace(0.0, rcut, npts)
                    f_r = np.ascontiguousarray(spline.map(bp),
                                               dtype=np.float64)
                    if f_r[-1] != 0.0:
                        self._gpu_spline_supported = False
                        return None
                    sp_builder.add_spline(rcut, f_r)
                    id_map[sid] = n_sp
                    n_sp += 1
            if n_sp == 0:
                self._gpu_spline_supported = True
                self._gpu_lfc = 'empty'
                return self._gpu_lfc
            cpu_pool = sp_builder.build_spline_pool()
            self._gpu_spline_pool = lfc_sub.SplinePoolGpu(cpu_pool)
            self._gpu_spline_id_map = id_map
            self._gpu_spline_supported = True

        nW = len(self.M_W)
        nx, ny, nz = (int(self.gd.n_c[0]),
                      int(self.gd.n_c[1]),
                      int(self.gd.n_c[2]))
        if nW == 0 or nx <= 0 or ny <= 0 or nz <= 0:
            self._gpu_lfc = 'empty'
            return self._gpu_lfc

        # Block shape (8, 8, 4) = 256 threads: multiple of warpSize (32 & 64)
        Bx, By, Bz = 8, 8, 4
        nby = (ny + By - 1) // By
        nbz = (nz + Bz - 1) // Bz
        nyz = ny * nz

        builder = lfc_sub.LFCBuilder()
        builder.define_grid(
            [int(v) for v in self.gd.beg_c],
            [int(v) for v in self.gd.end_c],
            [[float(v) for v in row] for row in self.gd.h_cv],
            float(self.gd.dv))
        builder.set_block_size([Bx, By, Bz])

        block_phis: dict[int, list[int]] = {}
        W = 0
        for a in self.atom_indices:
            sphere = self.sphere_a[a]
            for w in range(len(sphere.M_w)):
                spline = sphere.spline_j[sphere.spline_idx_w[w]]
                sp_idx = self._gpu_spline_id_map[id(spline)]
                l_val = int(spline.get_angular_momentum_number())
                first_mu = int(self.M_W[W])
                pos_v = [float(v) for v in self.pos_Wv[W]]
                cell_c = [int(v) for v in sphere.sdisp_wc[w]]
                builder.add_phi(l_val, sp_idx, pos_v, first_mu, cell_c)

                G_b = sphere.G_wb[w]
                Ga = G_b[0::2]
                Gb = G_b[1::2] - 1
                if np.all(Ga // nz == Gb // nz):
                    ix = Ga // nyz
                    rem = Ga - ix * nyz
                    iy = rem // nz
                    iz0 = rem - iy * nz
                    iz1 = Gb - (Gb // nz) * nz
                    bx = ix // Bx
                    by = iy // By
                    bz0 = iz0 // Bz
                    bz1 = iz1 // Bz
                    base = (bx * nby + by) * nbz
                    max_span = int(np.max(bz1 - bz0)) if len(bz0) > 0 else 0
                    if max_span == 0:
                        keys = base + bz0
                    else:
                        parts = []
                        for dz in range(max_span + 1):
                            m = (bz0 + dz) <= bz1
                            if m.any():
                                parts.append(base[m] + bz0[m] + dz)
                        keys = np.concatenate(parts)
                    for bk in np.unique(keys):
                        block_phis.setdefault(int(bk), []).append(W)
                else:
                    pts = np.concatenate(
                        [np.arange(int(g0), int(g1) + 1)
                         for g0, g1 in zip(Ga, Gb)])
                    ix = pts // nyz
                    rem = pts - ix * nyz
                    iy = rem // nz
                    iz = rem - iy * nz
                    keys = ((ix // Bx) * nby + (iy // By)) * nbz + (iz // Bz)
                    for bk in np.unique(keys):
                        block_phis.setdefault(int(bk), []).append(W)
                W += 1

        if not block_phis:
            self._gpu_lfc = 'empty'
            return self._gpu_lfc

        beg0, beg1, beg2 = (int(self.gd.beg_c[0]),
                            int(self.gd.beg_c[1]),
                            int(self.gd.beg_c[2]))
        for bk in sorted(block_phis.keys()):
            bz = bk % nbz
            rem = bk // nbz
            by = rem % nby
            bx = rem // nby
            builder.add_block(
                [beg0 + bx * Bx, beg1 + by * By, beg2 + bz * Bz],
                block_phis[bk])

        self._gpu_lfc = builder.build_gpu(self._gpu_spline_pool)
        return self._gpu_lfc

    def _get_gpu_x_arrays(self):
        if self._gpu_x_W is None:
            self._gpu_x_W = self.xp.asarray(self.x_W, dtype=np.int32)
            x_map = getattr(self, '_x_map', None)
            if x_map is not None and len(x_map) > 0:
                self._gpu_x_map = self.xp.asarray(x_map, dtype=np.int32)
            else:
                n_x = max(1, len(getattr(self, 'sdisp_xc', ())))
                self._gpu_x_map = self.xp.arange(n_x, dtype=np.int32)
        return self._gpu_x_W, self._gpu_x_map

    def _gpu_current_stream_ptr(self) -> int:
        cuda = getattr(self.xp, 'cuda', None)
        if cuda is not None and hasattr(cuda, 'get_current_stream'):
            return int(cuda.get_current_stream().ptr)
        return 0

    def _gpu_stream_args(self) -> tuple[int, ...]:
        ptr = self._gpu_current_stream_ptr()
        return (ptr,) if ptr else ()

    def _can_use_gpu_lcao_to_grid(self) -> bool:
        """Return True if device LFCGpu supports lcao_to_grid."""
        if self.xp is np or cupy_is_fake:
            return False
        lfc_sub = getattr(cgpaw, 'lfc', None)
        lfc_cls = getattr(lfc_sub, 'LFCGpu', None)
        if not hasattr(lfc_cls, 'lcao_to_grid'):
            return False
        gpu_lfc = self._get_gpu_lfc()
        if gpu_lfc is None:
            return False
        if gpu_lfc == 'empty':
            return True
        return hasattr(gpu_lfc, 'lcao_to_grid')

    def _get_gpu_conjphase(self, q: int):
        if (self.gamma or self.dtype != complex or q < 0 or
                self.phase_qW is None):
            return None
        arr = self._gpu_conjphase_q.get(q)
        if arr is None:
            phase_w = np.ascontiguousarray(
                np.conj(self.phase_qW[q]), dtype=self.dtype)
            if phase_w.size == 0:
                return None
            arr = self.xp.asarray(phase_w)
            nbytes = int(arr.nbytes)
            max_bytes = 64 * 1024 * 1024
            if nbytes <= max_bytes:
                if self._gpu_conjphase_bytes + nbytes > max_bytes:
                    self._gpu_conjphase_q.clear()
                    self._gpu_conjphase_bytes = 0
                self._gpu_conjphase_q[q] = arr
                self._gpu_conjphase_bytes += nbytes
        return arr

    def _can_use_gpu_lfc_x(self) -> bool:
        gpu_lfc = self._get_gpu_lfc()
        if gpu_lfc is None:
            return False
        if gpu_lfc == 'empty':
            return True
        if self.gamma and self.dtype == float:
            return True
        return hasattr(gpu_lfc, 'construct_density_x')

    def _can_kpt_split(self, kpt_comm, payload_bytes: int) -> bool:
        """Check whether k-point groups can safely split LFC grid batches."""
        if kpt_comm is None or kpt_comm.size <= 1:
            return False
        if self.gamma and self.dtype == float:
            return False
        n_x = len(getattr(self, 'sdisp_xc', ()))
        key = (id(self.lfc), self.Mstart, self.Mstop, n_x, id(kpt_comm))
        compat = self._kpt_split_compat.get(key)
        if compat is None:
            sig = np.array([
                int(self.gd.beg_c[0]), int(self.gd.beg_c[1]),
                int(self.gd.beg_c[2]), int(self.gd.end_c[0]),
                int(self.gd.end_c[1]), int(self.gd.end_c[2]),
                int(self.Mstart), int(self.Mstop), int(self.Mmax),
                int(n_x), int(len(self.G_B)), int(len(self.M_W)),
            ], dtype=np.int64)
            smin = sig.copy()
            smax = sig.copy()
            kpt_comm.min(smin)
            kpt_comm.max(smax)
            compat = (bool(np.array_equal(smin, smax)) and
                      int(len(self.G_B)) >= kpt_comm.size and
                      n_x > 0)
            self._kpt_split_compat[key] = compat
        if not compat:
            return False
        return kpt_comm.min_scalar(
            int(0 < payload_bytes <= _MAX_KPT_SPLIT_BYTES)) == 1

    def create_displacement_arrays(self, sdisp_Wc=None):
        if sdisp_Wc is None:
            sdisp_Wc = np.empty((len(self.M_W), 3), int)

            W = 0
            for a in self.atom_indices:
                sphere = self.sphere_a[a]
                nw = len(sphere.M_w)
                sdisp_Wc[W:W + nw] = sphere.sdisp_wc
                W += nw

        if len(sdisp_Wc) > 0:
            n_c = sdisp_Wc.max(0) - sdisp_Wc.min(0)
        else:
            n_c = np.zeros(3, int)
        N_c = 2 * n_c + 1
        stride_c = np.array([N_c[1] * N_c[2], N_c[2], 1])
        x_W = np.dot(sdisp_Wc, stride_c).astype(np.intc)
        # use a neighbor list instead?
        x1 = np.dot(n_c, stride_c)
        sdisp_xc = np.zeros((x1 + 1, 3), int)
        r_x, sdisp_xc[:, 2] = divmod(np.arange(x1, 2 * x1 + 1), N_c[2])
        sdisp_xc.T[:2] = divmod(r_x, N_c[1])
        sdisp_xc -= n_c

        return x_W, sdisp_xc

    def set_matrix_distribution(self, Mstart, Mstop):
        assert self.Mmax is not None
        self.Mstart = Mstart
        self.Mstop = Mstop
        self._x_sparse_cache = {}
        self._kpt_split_compat = {}

    def add_to_density(self, nt_sG, f_asi):
        r"""Add linear combination of squared localized functions to density.

        :::

          ~        ---   a    a   2
          n (r) += >    f   [Φ(r)]
           s       ---   si   i
                   a,i

        """
        with as_numpy(nt_sG) as nt_sG:
            assert np.all(self.gd.n_c == nt_sG.shape[1:])
            nspins = len(nt_sG)
            f_sM = np.empty((nspins, self.Mmax))
            for a in self.atom_indices:
                sphere = self.sphere_a[a]
                M1 = self.M_a[a]
                M2 = M1 + sphere.Mmax
                f_sM[:, M1:M2] = f_asi[a]

            for nt_G, f_M in zip(nt_sG, f_sM):
                self.lfc.construct_density1(f_M, nt_G)

    def construct_density(self, rho_MM, nt_G, q):
        """Calculate electron density from density matrix.

        rho_MM: ndarray
            Density matrix.
        nt_G: ndarray
            Pseudo electron density.

        ::

          ~        --      *
          n(r) +=  >    Phi (r) rho     Phi (r)
                   --     M1       M1M2   M2
                  M1,M2
        """
        if (self.gamma and self.dtype == float and
                self.xp is not np and not cupy_is_fake and
                not isinstance(nt_G, np.ndarray) and
                not isinstance(rho_MM, np.ndarray) and
                nt_G.flags.c_contiguous and
                nt_G.dtype in (np.float32, np.float64)):
            gpu_lfc = self._get_gpu_lfc()
            if gpu_lfc == 'empty':
                return
            if gpu_lfc is not None:
                if (self.Mstop <= self.Mstart or rho_MM.size == 0 or
                        nt_G.size == 0):
                    return
                rho_gpu = self.xp.ascontiguousarray(rho_MM, dtype=nt_G.dtype)
                gpu_lfc.construct_density(
                    nt_G, rho_gpu, int(self.Mstart), int(self.Mstop))
                return
        rho_MM = as_np(rho_MM)
        with as_numpy(nt_G) as nt_G:
            self.lfc.construct_density(
                rho_MM, nt_G, q, self.Mstart, self.Mstop)

    def construct_density_x(self, rho_xMM, nt_G, *,
                            batch_offset: int = 0,
                            batch_stride: int = 1):
        """Calculate electron density from k-summed real displaced rho_xMM."""
        if (batch_stride == 1 and
                self.xp is not np and not cupy_is_fake and
                not isinstance(nt_G, np.ndarray) and
                not isinstance(rho_xMM, np.ndarray) and
                nt_G.flags.c_contiguous and
                nt_G.dtype in (np.float32, np.float64)):
            if self.gamma and self.dtype == float:
                if rho_xMM.ndim == 3:
                    assert rho_xMM.shape[0] == 1
                    self.construct_density(rho_xMM[0], nt_G, -1)
                    return
                if rho_xMM.ndim == 4:
                    assert rho_xMM.shape[1] == 1
                    for c in range(rho_xMM.shape[0]):
                        self.construct_density(rho_xMM[c, 0], nt_G[c], -1)
                    return
            else:
                gpu_lfc = self._get_gpu_lfc()
                if gpu_lfc == 'empty':
                    return
                if (gpu_lfc is not None and
                        hasattr(gpu_lfc, 'construct_density_x')):
                    if (self.Mstop <= self.Mstart or rho_xMM.size == 0 or
                            nt_G.size == 0):
                        return
                    rho_gpu = self.xp.ascontiguousarray(
                        rho_xMM, dtype=nt_G.dtype)
                    x_i, x_map = self._get_gpu_x_arrays()
                    gpu_lfc.construct_density_x(
                        nt_G, rho_gpu, x_i, x_map,
                        int(self.Mstart), int(self.Mstop),
                        *self._gpu_stream_args())
                    return

        rho_xMM = np.ascontiguousarray(as_np(rho_xMM), dtype=float)
        if self.gamma and self.dtype == float:
            if rho_xMM.ndim == 3:
                assert rho_xMM.shape[0] == 1
                self.construct_density(rho_xMM[0], nt_G, -1)
                return
            assert rho_xMM.ndim == 4 and rho_xMM.shape[1] == 1
            for c in range(rho_xMM.shape[0]):
                self.construct_density(rho_xMM[c, 0], nt_G[c], -1)
            return
        with as_numpy(nt_G) as nt_G:
            x_map = getattr(self, '_x_map', None)
            if batch_stride != 1 or batch_offset != 0:
                self.lfc.construct_density_x(
                    rho_xMM, nt_G, self.x_W, self.Mstart, self.Mstop,
                    x_map, batch_offset, batch_stride)
            elif x_map is not None:
                self.lfc.construct_density_x(
                    rho_xMM, nt_G, self.x_W, self.Mstart, self.Mstop, x_map)
            else:
                self.lfc.construct_density_x(
                    rho_xMM, nt_G, self.x_W, self.Mstart, self.Mstop)

    def construct_density_x_sparse(self, rho_0, rho_sub_list,
                                   row_map, col_map, nt_G, *,
                                   batch_offset: int = 0,
                                   batch_stride: int = 1):
        """Calculate electron density from sparse k-summed rho_xMM."""
        with as_numpy(nt_G) as nt_G:
            x_map = getattr(self, '_x_map', None)
            if batch_stride != 1 or batch_offset != 0:
                self.lfc.construct_density_x_sparse(
                    rho_0, rho_sub_list, row_map, col_map, nt_G,
                    self.x_W, self.Mstart, self.Mstop,
                    x_map, batch_offset, batch_stride)
            elif x_map is not None:
                self.lfc.construct_density_x_sparse(
                    rho_0, rho_sub_list, row_map, col_map, nt_G,
                    self.x_W, self.Mstart, self.Mstop, x_map)
            else:
                self.lfc.construct_density_x_sparse(
                    rho_0, rho_sub_list, row_map, col_map, nt_G,
                    self.x_W, self.Mstart, self.Mstop)

    def integrate2(self, a_xG, c_xM, q=-1):
        """Calculate integrals of arrays times localized functions.

        ::

                               /       *
          c_xM += <Phi | a > = | dG Phi (G) a (G)
                      M   x    /       M     x
        """
        xshape, Gshape = a_xG.shape[:-3], a_xG.shape[-3:]
        Nx = int(np.prod(xshape))
        if Nx == 0:
            return
        if (a_xG.flags.c_contiguous and c_xM.flags.c_contiguous and
                c_xM.ndim >= 1 and c_xM.shape[-1] == self.Mmax):
            self.lfc.integrate(a_xG.reshape((Nx,) + Gshape),
                               c_xM.reshape(Nx, self.Mmax), q)
            return
        for idx in np.ndindex(xshape):
            self.lfc.integrate(np.ascontiguousarray(a_xG[idx]), c_xM[idx], q)

    def _get_x_sparse_layout(self, reverse_x: bool = False):
        Mstart = self.Mstart
        Mstop = self.Mstop
        Mloc = Mstop - Mstart
        n_x = len(self.sdisp_xc)
        key = (Mstart, Mstop, n_x, self.Mmax, reverse_x)
        cached = self._x_sparse_cache.get(key)
        if cached is not None:
            return cached

        x_map = getattr(self, '_x_map', None)
        if reverse_x:
            row_mask, col_mask = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax, x_map, 1)
        elif x_map is not None:
            row_mask, col_mask = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax, x_map)
        else:
            row_mask, col_mask = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax)

        row_map = np.full((n_x, Mloc), -1, dtype=np.intc)
        col_map = np.full((n_x, self.Mmax), -1, dtype=np.intc)
        row_slices_x: list[list[tuple[int, int, int, int]]] = [[]]
        col_slices_x: list[list[tuple[int, int, int, int]]] = [[]]
        sub_shapes: list[tuple[int, int]] = [(Mloc, self.Mmax)]
        for x in range(1, n_x):
            r_idx, r_sl = _coalesce_mask_slices(row_mask[x])
            c_idx, c_sl = _coalesce_mask_slices(col_mask[x])
            if len(r_idx) > 0 and len(c_idx) > 0:
                row_map[x, r_idx] = np.arange(len(r_idx), dtype=np.intc)
                col_map[x, c_idx] = np.arange(len(c_idx), dtype=np.intc)
                sub_shapes.append((len(r_idx), len(c_idx)))
            else:
                sub_shapes.append((0, 0))
            row_slices_x.append(r_sl)
            col_slices_x.append(c_sl)

        layout = (row_map, col_map, row_slices_x, col_slices_x, sub_shapes)
        self._x_sparse_cache[key] = layout
        return layout

    def _get_x_force_sparse_layout(self):
        """Union of forward and reverse grid-coactivity masks for forces."""
        Mstart = self.Mstart
        Mstop = self.Mstop
        Mloc = Mstop - Mstart
        n_x = len(self.sdisp_xc)
        key = (Mstart, Mstop, n_x, self.Mmax, 'force')
        cached = self._x_sparse_cache.get(key)
        if cached is not None:
            return cached

        x_map = getattr(self, '_x_map', None)
        if x_map is not None:
            rm_f, cm_f = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax, x_map, 0)
            rm_r, cm_r = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax, x_map, 1)
        else:
            rm_f, cm_f = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax, None, 0)
            rm_r, cm_r = self.lfc.active_x_masks(
                self.x_W, n_x, Mstart, Mstop, self.Mmax, None, 1)
        row_mask = rm_f | rm_r
        col_mask = cm_f | cm_r

        row_map = np.full((n_x, Mloc), -1, dtype=np.intc)
        col_map = np.full((n_x, self.Mmax), -1, dtype=np.intc)
        row_slices_x: list[list[tuple[int, int, int, int]]] = [[]]
        col_slices_x: list[list[tuple[int, int, int, int]]] = [[]]
        sub_shapes: list[tuple[int, int]] = [(Mloc, self.Mmax)]
        for x in range(1, n_x):
            r_idx, r_sl = _coalesce_mask_slices(row_mask[x])
            c_idx, c_sl = _coalesce_mask_slices(col_mask[x])
            if len(r_idx) > 0 and len(c_idx) > 0:
                row_map[x, r_idx] = np.arange(len(r_idx), dtype=np.intc)
                col_map[x, c_idx] = np.arange(len(c_idx), dtype=np.intc)
                sub_shapes.append((len(r_idx), len(c_idx)))
            else:
                sub_shapes.append((0, 0))
            row_slices_x.append(r_sl)
            col_slices_x.append(c_sl)

        layout = (row_map, col_map, row_slices_x, col_slices_x, sub_shapes)
        self._x_sparse_cache[key] = layout
        return layout

    def calculate_potential_matrices(self,
                                     vt_G,
                                     *,
                                     allow_sparse: bool = False,
                                     kpt_comm=None):
        """Calculate lower part of potential matrix.

        ::

                      /
            ~         |     *  _  ~ _        _   _
            V      =  |  Phi  (r) v(r) Phi  (r) dr    for  mu >= nu
             mu nu    |     mu            nu
                      /

        Overwrites the elements of the target matrix Vt_MM. """
        assert np.all(vt_G.shape == self.gd.n_c), (vt_G.shape, self.gd.n_c)
        Mloc = self.Mstop - self.Mstart

        if (self.xp is not np and not cupy_is_fake and
                not isinstance(vt_G, np.ndarray) and
                vt_G.dtype in (np.float32, np.float64)):
            if self.gamma and self.dtype == float:
                gpu_lfc = self._get_gpu_lfc()
                if gpu_lfc is not None:
                    Vt_xMM = self.xp.zeros(
                        (1, Mloc, self.Mmax), dtype=vt_G.dtype)
                    if (gpu_lfc != 'empty' and Mloc > 0 and self.Mmax > 0 and
                            vt_G.size > 0):
                        gpu_lfc.calculate_potential_matrix(
                            self.xp.ascontiguousarray(vt_G),
                            Vt_xMM[0], int(self.Mstart), int(self.Mstop),
                            *self._gpu_stream_args())
                    return Vt_xMM
            else:
                n_x = len(self.sdisp_xc)
                rest_bytes = max(0, n_x - 1) * Mloc * self.Mmax * 8
                if not (allow_sparse and n_x > 1 and
                        rest_bytes > _MAX_DENSE_VXMM_BYTES):
                    gpu_lfc = self._get_gpu_lfc()
                    if gpu_lfc == 'empty':
                        return self.xp.zeros(
                            (n_x, Mloc, self.Mmax), dtype=vt_G.dtype)
                    if (gpu_lfc is not None and
                            hasattr(gpu_lfc, 'calculate_potential_matrices')):
                        Vt_xMM = self.xp.zeros(
                            (n_x, Mloc, self.Mmax), dtype=vt_G.dtype)
                        if Mloc > 0 and self.Mmax > 0 and vt_G.size > 0:
                            x_i, x_map = self._get_gpu_x_arrays()
                            gpu_lfc.calculate_potential_matrices(
                                self.xp.ascontiguousarray(vt_G),
                                Vt_xMM, x_i, x_map,
                                int(self.Mstart), int(self.Mstop),
                                *self._gpu_stream_args())
                        return Vt_xMM

        vt_G = as_np(vt_G)

        if self.gamma and self.dtype == float:
            Vt_xMM = np.zeros((1, Mloc, self.Mmax))
            self.lfc.calculate_potential_matrix(vt_G, Vt_xMM[0], -1,
                                                self.Mstart, self.Mstop)
        else:
            n_x = len(self.sdisp_xc)
            rest_bytes = max(0, n_x - 1) * Mloc * self.Mmax * 8
            if (allow_sparse and
                    n_x > 1 and
                    rest_bytes > _MAX_DENSE_VXMM_BYTES and
                    hasattr(self.lfc,
                            'calculate_potential_matrices_sparse') and
                    hasattr(self.lfc, 'active_x_masks')):
                row_map, col_map, row_slices_x, col_slices_x, sub_shapes = (
                    self._get_x_sparse_layout())
                total_elems = Mloc * self.Mmax + sum(
                    nr * nc for nr, nc in sub_shapes[1:]
                    if nr > 0 and nc > 0)
                split = self._can_kpt_split(kpt_comm, total_elems * 8)
                flat_buf = np.zeros(total_elems, dtype=float)
                off = Mloc * self.Mmax
                Vt_0 = flat_buf[:off].reshape(Mloc, self.Mmax)
                V_sub_list: list[np.ndarray | None] = [None]
                for nr, nc in sub_shapes[1:]:
                    if nr > 0 and nc > 0:
                        sz = nr * nc
                        V_sub_list.append(
                            flat_buf[off:off + sz].reshape(nr, nc))
                        off += sz
                    else:
                        V_sub_list.append(None)
                x_map = getattr(self, '_x_map', None)
                if split:
                    self.lfc.calculate_potential_matrices_sparse(
                        vt_G, Vt_0, V_sub_list, row_map, col_map,
                        self.x_W, self.Mstart, self.Mstop, x_map,
                        kpt_comm.rank, kpt_comm.size)
                    kpt_comm.sum(flat_buf)
                elif x_map is not None:
                    self.lfc.calculate_potential_matrices_sparse(
                        vt_G, Vt_0, V_sub_list, row_map, col_map,
                        self.x_W, self.Mstart, self.Mstop, x_map)
                else:
                    self.lfc.calculate_potential_matrices_sparse(
                        vt_G, Vt_0, V_sub_list, row_map, col_map,
                        self.x_W, self.Mstart, self.Mstop)
                return SparseDisplacedPotentialMatrices(
                    Vt_0, V_sub_list, row_slices_x, col_slices_x,
                    self.sdisp_xc, Mloc, self.Mmax, xp=self.xp)

            payload_bytes = n_x * Mloc * self.Mmax * 8
            split = self._can_kpt_split(kpt_comm, payload_bytes)
            Vt_xMM = np.zeros((n_x, Mloc, self.Mmax))
            x_map = getattr(self, '_x_map', None)
            if split:
                self.lfc.calculate_potential_matrices(
                    vt_G, Vt_xMM, self.x_W,
                    self.Mstart, self.Mstop, x_map,
                    kpt_comm.rank, kpt_comm.size)
                kpt_comm.sum(Vt_xMM)
            elif x_map is not None:
                self.lfc.calculate_potential_matrices(
                    vt_G, Vt_xMM, self.x_W,
                    self.Mstart, self.Mstop, x_map)
            else:
                self.lfc.calculate_potential_matrices(
                    vt_G, Vt_xMM, self.x_W, self.Mstart, self.Mstop)

        return as_xp(Vt_xMM, self.xp)

    def calculate_potential_matrices_multi(self,
                                           vt_sG,
                                           *,
                                           allow_sparse: bool = False,
                                           kpt_comm=None):
        """Calculate displaced potential matrices for all spin/Pauli components.

        Reuses evaluated LFC basis panels across all components on both CPU
        and GPU, and batches k-point splitting into a single collective.
        """
        ncomp = len(vt_sG)
        if ncomp <= 1:
            return [self.calculate_potential_matrices(
                vt_G, allow_sparse=allow_sparse, kpt_comm=kpt_comm)
                for vt_G in vt_sG]

        Mloc = self.Mstop - self.Mstart

        # GPU multi-field panel reuse (real CuPy only)
        if (self.xp is not np and not cupy_is_fake and
                not isinstance(vt_sG[0], np.ndarray) and
                vt_sG[0].dtype in (np.float32, np.float64)):
            if self.gamma and self.dtype == float:
                gpu_lfc = self._get_gpu_lfc()
                if gpu_lfc == 'empty':
                    return [self.xp.zeros((1, Mloc, self.Mmax),
                                          dtype=vt_sG[0].dtype)
                            for _ in range(ncomp)]
                if gpu_lfc is not None:
                    vt_cG = self.xp.ascontiguousarray(
                        self.xp.stack(vt_sG, axis=0))
                    Vt_cMN = self.xp.zeros(
                        (ncomp, Mloc, self.Mmax), dtype=vt_cG.dtype)
                    if Mloc > 0 and self.Mmax > 0 and vt_cG.size > 0:
                        gpu_lfc.calculate_potential_matrix(
                            vt_cG, Vt_cMN, int(self.Mstart), int(self.Mstop),
                            *self._gpu_stream_args())
                    return [Vt_cMN[s:s + 1] for s in range(ncomp)]
            else:
                n_x = len(self.sdisp_xc)
                rest_bytes = max(0, n_x - 1) * Mloc * self.Mmax * 8
                if not (allow_sparse and n_x > 1 and
                        rest_bytes > _MAX_DENSE_VXMM_BYTES):
                    gpu_lfc = self._get_gpu_lfc()
                    if gpu_lfc == 'empty':
                        return [self.xp.zeros((n_x, Mloc, self.Mmax),
                                              dtype=vt_sG[0].dtype)
                                for _ in range(ncomp)]
                    if (gpu_lfc is not None and
                            hasattr(gpu_lfc, 'calculate_potential_matrices')):
                        vt_cG = self.xp.ascontiguousarray(
                            self.xp.stack(vt_sG, axis=0))
                        Vt_cxMM = self.xp.zeros(
                            (ncomp, n_x, Mloc, self.Mmax), dtype=vt_cG.dtype)
                        if Mloc > 0 and self.Mmax > 0 and vt_cG.size > 0:
                            x_i, x_map = self._get_gpu_x_arrays()
                            gpu_lfc.calculate_potential_matrices(
                                vt_cG, Vt_cxMM, x_i, x_map,
                                int(self.Mstart), int(self.Mstop),
                                *self._gpu_stream_args())
                        return [Vt_cxMM[s] for s in range(ncomp)]

        if self.gamma and self.dtype == float:
            return [self.calculate_potential_matrices(
                vt_G, allow_sparse=allow_sparse, kpt_comm=kpt_comm)
                for vt_G in vt_sG]

        n_x = len(self.sdisp_xc)
        rest_bytes = max(0, n_x - 1) * Mloc * self.Mmax * 8
        use_sparse = (
            allow_sparse and
            n_x > 1 and
            rest_bytes > _MAX_DENSE_VXMM_BYTES and
            hasattr(self.lfc, 'calculate_potential_matrices_sparse') and
            hasattr(self.lfc, 'active_x_masks'))
        x_map = getattr(self, '_x_map', None)

        vt_list = [as_np(vt_G) for vt_G in vt_sG]
        for vt_cpu in vt_list:
            assert np.all(vt_cpu.shape == self.gd.n_c)
        vt_cG = np.ascontiguousarray(np.stack(vt_list, axis=0), dtype=float)

        if use_sparse:
            row_map, col_map, row_slices_x, col_slices_x, sub_shapes = (
                self._get_x_sparse_layout())
            total_elems = Mloc * self.Mmax + sum(
                nr * nc for nr, nc in sub_shapes[1:]
                if nr > 0 and nc > 0)
            split = (kpt_comm is not None and kpt_comm.size > 1 and
                     self._can_kpt_split(kpt_comm, ncomp * total_elems * 8))
            flat_buf = np.zeros(ncomp * total_elems, dtype=float)
            off = ncomp * Mloc * self.Mmax
            Vt_0_c = flat_buf[:off].reshape(ncomp, Mloc, self.Mmax)
            V_sub_c: list[np.ndarray | None] = [None]
            for nr, nc in sub_shapes[1:]:
                if nr > 0 and nc > 0:
                    sz = ncomp * nr * nc
                    V_sub_c.append(
                        flat_buf[off:off + sz].reshape(ncomp, nr, nc))
                    off += sz
                else:
                    V_sub_c.append(None)
            if split:
                self.lfc.calculate_potential_matrices_sparse(
                    vt_cG, Vt_0_c, V_sub_c, row_map, col_map,
                    self.x_W, self.Mstart, self.Mstop, x_map,
                    kpt_comm.rank, kpt_comm.size)
                kpt_comm.sum(flat_buf)
            elif x_map is not None:
                self.lfc.calculate_potential_matrices_sparse(
                    vt_cG, Vt_0_c, V_sub_c, row_map, col_map,
                    self.x_W, self.Mstart, self.Mstop, x_map)
            else:
                self.lfc.calculate_potential_matrices_sparse(
                    vt_cG, Vt_0_c, V_sub_c, row_map, col_map,
                    self.x_W, self.Mstart, self.Mstop)
            return [
                SparseDisplacedPotentialMatrices(
                    Vt_0_c[s],
                    [None if v is None else v[s] for v in V_sub_c],
                    row_slices_x, col_slices_x,
                    self.sdisp_xc, Mloc, self.Mmax, xp=self.xp)
                for s in range(ncomp)]

        payload_bytes = ncomp * n_x * Mloc * self.Mmax * 8
        split = (kpt_comm is not None and kpt_comm.size > 1 and
                 self._can_kpt_split(kpt_comm, payload_bytes))
        Vt_sxMM = np.zeros((ncomp, n_x, Mloc, self.Mmax), dtype=float)
        if split:
            self.lfc.calculate_potential_matrices(
                vt_cG, Vt_sxMM, self.x_W,
                self.Mstart, self.Mstop, x_map,
                kpt_comm.rank, kpt_comm.size)
            kpt_comm.sum(Vt_sxMM)
        elif x_map is not None:
            self.lfc.calculate_potential_matrices(
                vt_cG, Vt_sxMM, self.x_W,
                self.Mstart, self.Mstop, x_map)
        else:
            self.lfc.calculate_potential_matrices(
                vt_cG, Vt_sxMM, self.x_W, self.Mstart, self.Mstop)
        return [as_xp(Vt_sxMM[s], self.xp) for s in range(ncomp)]

    def calculate_potential_matrix(self, vt_G, Vt_MM, q):
        """Calculate lower part of potential matrix.

        ::

                      /
            ~         |     *  _  ~ _        _   _
            V      =  |  Phi  (r) v(r) Phi  (r) dr    for  mu >= nu
             mu nu    |     mu            nu
                      /

        Overwrites the elements of the target matrix Vt_MM. """
        if (self.gamma and self.dtype == float and
                self.xp is not np and not cupy_is_fake and
                not isinstance(vt_G, np.ndarray) and
                not isinstance(Vt_MM, np.ndarray) and
                Vt_MM.flags.c_contiguous and
                Vt_MM.dtype in (np.float32, np.float64)):
            gpu_lfc = self._get_gpu_lfc()
            if gpu_lfc == 'empty':
                Vt_MM[:] = 0.0
                return
            if gpu_lfc is not None:
                Vt_MM[:] = 0.0
                if (self.Mstop <= self.Mstart or Vt_MM.size == 0 or
                        vt_G.size == 0):
                    return
                gpu_lfc.calculate_potential_matrix(
                    self.xp.ascontiguousarray(vt_G, dtype=Vt_MM.dtype),
                    Vt_MM, int(self.Mstart), int(self.Mstop),
                    *self._gpu_stream_args())
                return
        vt_G = as_np(vt_G)
        with as_numpy(Vt_MM) as Vt_MM:
            Vt_MM[:] = 0.0
            self.lfc.calculate_potential_matrix(vt_G, Vt_MM, q,
                                                self.Mstart, self.Mstop)

    def lcao_to_grid(self,
                     C_xM: np.ndarray,
                     psit_xG: np.ndarray,
                     q: int,
                     block_size: int = 10) -> None:
        r"""Deploy basis functions onto grids according to coefficients.

        ::

                       ----
             ~   _     \                 _
            psi (r) +=  )    C     Phi  (r)
               n       /      n mu    mu
                       ----
                        mu
        """

        if C_xM.size == 0:
            return

        if psit_xG.dtype != self.dtype:
            raise TypeError(
                f'psit_xG has type {psit_xG.dtype}, '
                f'but expected one of {self.dtype}')

        if C_xM.dtype != self.dtype:
            raise TypeError(
                f'C_xM has type {C_xM.dtype}, '
                f'but expected one of {self.dtype}')

        xshape = C_xM.shape[:-1]
        assert psit_xG.shape[:-3] == xshape, (psit_xG.shape, xshape)
        assert (self.gd.n_c == psit_xG.shape[-3:]).all()

        C_xM = C_xM.reshape((-1,) + C_xM.shape[-1:])
        psit_xG = psit_xG.reshape((-1,) + psit_xG.shape[-3:])

        if (self.xp is not np and not cupy_is_fake and
                not isinstance(psit_xG, np.ndarray)):
            if C_xM.size == 0 or psit_xG.size == 0 or len(C_xM) == 0:
                return
            gpu_lfc = self._get_gpu_lfc()
            if gpu_lfc == 'empty':
                return
            if gpu_lfc is not None and hasattr(gpu_lfc, 'lcao_to_grid'):
                C_dev = self.xp.ascontiguousarray(
                    as_xp(C_xM, self.xp), dtype=self.dtype)
                psit_is_contig = bool(psit_xG.flags.c_contiguous)
                psit_dev = (psit_xG if psit_is_contig
                            else self.xp.ascontiguousarray(
                                psit_xG, dtype=self.dtype))
                conjphase_dev = self._get_gpu_conjphase(q)
                gpu_lfc.lcao_to_grid(
                    C_dev, psit_dev, conjphase_dev,
                    self._gpu_current_stream_ptr())
                if not psit_is_contig:
                    psit_xG[:] = psit_dev
                return
            C_cpu = np.ascontiguousarray(as_np(C_xM), dtype=self.dtype)
            with as_numpy(psit_xG) as psit_cpu:
                self.lcao_to_grid(C_cpu, psit_cpu, q, block_size=block_size)
            return

        k_arg = 0 if (self.gamma and self.kd is not None) else q
        if len(C_xM) == 1:
            C_0 = np.ascontiguousarray(C_xM[0])
            if psit_xG[0].flags.contiguous:
                self.lfc.lcao_to_grid(C_0, psit_xG[0], k_arg)
            else:
                tmp = np.array(psit_xG[0], copy=True, order='C')
                self.lfc.lcao_to_grid(C_0, tmp, k_arg)
                psit_xG[0] = tmp
        elif self.dtype == complex and self.kd is not None:
            # Do sum over unit cells first followed by sum over bands
            # in blocks of block_size orbitals at the time:
            assert C_xM.flags.contiguous
            assert psit_xG.flags.contiguous
            self.lfc.lcao_to_grid_k(
                C_xM, psit_xG, k_arg, block_size)
        else:
            assert C_xM.flags.contiguous
            assert psit_xG.flags.contiguous
            self.lfc.lcao_to_grid(C_xM, psit_xG, k_arg)

    def calculate_potential_matrix_derivative(self, vt_G, DVt_vMM, q):
        """Calculate derivatives of potential matrix elements.

        ::

                      /     *  _
                     |   Phi  (r)
           ~c        |      mu    ~ _        _   _
          DV      += |   -------- v(r) Phi  (r) dr
            mu nu    |     dr             nu
                    /        c

        Results are added to DVt_vMM.
        """
        cspline_M = []
        for a, sphere in enumerate(self.sphere_a):
            for j, spline in enumerate(sphere.spline_j):
                nm = 2 * spline.get_angular_momentum_number() + 1
                cspline_M.extend([spline.spline] * nm)
        gd = self.gd
        vt_cpu = np.ascontiguousarray(as_np(vt_G))
        is_np_dst = isinstance(DVt_vMM, np.ndarray)
        DVt_cpu = (DVt_vMM if is_np_dst
                   else np.ascontiguousarray(as_np(DVt_vMM)))
        for v in range(3):
            self.lfc.calculate_potential_matrix_derivative(
                vt_cpu, DVt_cpu[v],
                np.ascontiguousarray(gd.h_cv),
                gd.n_c, q, v,
                np.array(cspline_M),
                gd.beg_c,
                self.pos_Wv,
                self.Mstart,
                self.Mstop)
        if not is_np_dst:
            DVt_vMM[:] = as_xp(DVt_cpu, self.xp)

    def _get_force_spline_and_h(self):
        cspline_M = getattr(self, '_cspline_M_arr', None)
        if cspline_M is None:
            cspline_list = []
            for sphere in self.sphere_a:
                for spline in sphere.spline_j:
                    nm = 2 * spline.get_angular_momentum_number() + 1
                    cspline_list.extend([spline.spline] * nm)
            cspline_M = np.array(cspline_list)
            self._cspline_M_arr = cspline_M
        h_cv = getattr(self, '_h_cv_c', None)
        if h_cv is None:
            h_cv = np.ascontiguousarray(self.gd.h_cv)
            self._h_cv_c = h_cv
        return cspline_M, h_cv

    def _reduce_force_F_vM(self, F_vM: np.ndarray, Mstart: int) -> np.ndarray:
        F_av = np.zeros((len(self.M_a), 3))
        for a, M1 in enumerate(self.M_a):
            M1 -= Mstart
            M2 = M1 + self.sphere_a[a].Mmax
            if M2 < 0:
                continue
            M1 = max(0, M1)
            F_av[a, :] = 2.0 * F_vM[:, M1:M2].sum(axis=1)
        return F_av

    def calculate_force_contribution(self, vt_G, rhoT_MM, q):
        """Calculate derivatives of potential matrix elements.

        ::

                      /     *  _
                     |   Phi  (r)
           ~c        |      mu    ~ _        _   _
          DV      += |   -------- v(r) Phi  (r) dr
            mu nu    |     dr             nu
                    /        c

        Results are added to DVt_vMM.
        """
        if (self.xp is not np and not cupy_is_fake and
                self.gamma and self.dtype == float and
                not isinstance(vt_G, np.ndarray)):
            Mstart = self.Mstart
            Mstop = self.Mstop
            if Mstop <= Mstart or vt_G.size == 0 or rhoT_MM.size == 0:
                return np.zeros((len(self.M_a), 3))
            gpu_lfc = self._get_gpu_lfc()
            if gpu_lfc == 'empty':
                return np.zeros((len(self.M_a), 3))
            if (gpu_lfc is not None and
                    hasattr(gpu_lfc, 'calculate_force_contribution')):
                assert tuple(vt_G.shape) == tuple(int(x) for x in self.gd.n_c)
                assert self.Mmax == rhoT_MM.shape[1]
                assert Mstop - Mstart == rhoT_MM.shape[0]
                vt_dev = self.xp.ascontiguousarray(vt_G, dtype=float)
                rhoT_dev = self.xp.ascontiguousarray(
                    as_xp(rhoT_MM, self.xp), dtype=float)
                F_vM_dev = self.xp.zeros((3, Mstop - Mstart), dtype=float)
                gpu_lfc.calculate_force_contribution(
                    vt_dev, rhoT_dev, F_vM_dev, int(Mstart), int(Mstop),
                    self._gpu_current_stream_ptr())
                return self._reduce_force_F_vM(as_np(F_vM_dev), Mstart)
        vt_G = np.ascontiguousarray(as_np(vt_G))
        rhoT_MM = np.ascontiguousarray(as_np(rhoT_MM))
        assert np.all(vt_G.shape == self.gd.n_c)
        cspline_M, h_cv = self._get_force_spline_and_h()
        gd = self.gd
        Mstart = self.Mstart
        Mstop = self.Mstop
        F_vM = np.zeros((3, Mstop - Mstart))
        assert self.Mmax == rhoT_MM.shape[1]
        assert Mstop - Mstart == rhoT_MM.shape[0]
        assert rhoT_MM.flags.c_contiguous
        self.lfc.calculate_potential_matrix_force_contribution(
            vt_G, rhoT_MM, F_vM,
            h_cv,
            gd.n_c, q, -1,
            cspline_M,
            gd.beg_c,
            self.pos_Wv,
            Mstart,
            Mstop)
        return self._reduce_force_F_vM(F_vM, Mstart)

    def calculate_force_contribution_cf(self, vt_G, C_occ, f_occ, q):
        """Calculate potential force contribution from (C_occ, f_occ)."""
        if (self.xp is not np and not cupy_is_fake and
                self.gamma and self.dtype == float and
                not isinstance(vt_G, np.ndarray)):
            gpu_lfc = self._get_gpu_lfc()
            if gpu_lfc == 'empty':
                return np.zeros((len(self.M_a), 3))
            if (gpu_lfc is not None and
                    hasattr(gpu_lfc, 'calculate_force_contribution')):
                Mstart = self.Mstart
                Mstop = self.Mstop
                C_dev = self.xp.asarray(C_occ, dtype=float)
                f_dev = self.xp.asarray(f_occ, dtype=float)
                if len(f_dev) == 0 or Mstop <= Mstart:
                    return np.zeros((len(self.M_a), 3))
                rhoT_dev = self.xp.ascontiguousarray(
                    (C_dev[:, Mstart:Mstop] * f_dev[:, None]).T @ C_dev,
                    dtype=float)
                return self.calculate_force_contribution(vt_G, rhoT_dev, q)
        vt_G = np.ascontiguousarray(as_np(vt_G))
        C_occ = np.ascontiguousarray(as_np(C_occ), dtype=self.dtype)
        f_occ = np.ascontiguousarray(as_np(f_occ), dtype=float)
        assert np.all(vt_G.shape == self.gd.n_c)
        cspline_M, h_cv = self._get_force_spline_and_h()
        gd = self.gd
        Mstart = self.Mstart
        Mstop = self.Mstop
        F_vM = np.zeros((3, Mstop - Mstart))
        assert self.Mmax == C_occ.shape[1]
        self.lfc.calculate_potential_matrix_force_contribution_cf(
            vt_G, C_occ, f_occ, F_vM,
            h_cv,
            gd.n_c, q, -1,
            cspline_M,
            gd.beg_c,
            self.pos_Wv,
            Mstart,
            Mstop)
        return self._reduce_force_F_vM(F_vM, Mstart)

    def calculate_force_contribution_x(self, vt_G, rho_pos_xMM, rho_neg_xMM,
                                       *, batch_offset: int = 0,
                                       batch_stride: int = 1):
        """Calculate potential force contribution from k-summed rho_xMM.

        Supports both 3D single-component ``vt_G(nx, ny, nz)`` /
        ``rho_xMM(n_x, Mloc, Mmax)`` and 4D multi-component
        ``vt_G(ncomp, nx, ny, nz)`` / ``rho_xMM(ncomp, n_x, Mloc, Mmax)``.
        """
        if self.gamma and self.dtype == float:
            if rho_pos_xMM.ndim == 4:
                assert rho_pos_xMM.shape[1] == 1
                F_av = np.zeros((len(self.M_a), 3))
                for c in range(rho_pos_xMM.shape[0]):
                    F_av += self.calculate_force_contribution(
                        vt_G[c], rho_pos_xMM[c, 0], -1)
                return F_av
            assert rho_pos_xMM.shape[0] == 1
            return self.calculate_force_contribution(vt_G, rho_pos_xMM[0], -1)

        if (batch_stride == 1 and
                self.xp is not np and not cupy_is_fake and
                not isinstance(vt_G, np.ndarray) and
                not isinstance(rho_pos_xMM, np.ndarray) and
                not isinstance(rho_neg_xMM, np.ndarray)):
            Mstart = self.Mstart
            Mstop = self.Mstop
            if Mstop <= Mstart or vt_G.size == 0 or rho_pos_xMM.size == 0:
                return np.zeros((len(self.M_a), 3))
            gpu_lfc = self._get_gpu_lfc()
            if gpu_lfc == 'empty':
                return np.zeros((len(self.M_a), 3))
            if (gpu_lfc is not None and
                    hasattr(gpu_lfc, 'calculate_force_contribution_x')):
                vt_dev = self.xp.ascontiguousarray(vt_G, dtype=float)
                rpos_dev = self.xp.ascontiguousarray(rho_pos_xMM, dtype=float)
                rneg_dev = self.xp.ascontiguousarray(rho_neg_xMM, dtype=float)
                F_vM_dev = self.xp.zeros((3, Mstop - Mstart), dtype=float)
                x_i, x_map = self._get_gpu_x_arrays()
                gpu_lfc.calculate_force_contribution_x(
                    vt_dev, rpos_dev, rneg_dev, F_vM_dev, x_i, x_map,
                    int(Mstart), int(Mstop), *self._gpu_stream_args())
                return self._reduce_force_F_vM(as_np(F_vM_dev), Mstart)

        vt_G = np.ascontiguousarray(as_np(vt_G), dtype=float)
        rho_pos_xMM = np.ascontiguousarray(as_np(rho_pos_xMM), dtype=float)
        rho_neg_xMM = np.ascontiguousarray(as_np(rho_neg_xMM), dtype=float)
        assert vt_G.ndim in (3, 4) and vt_G.ndim == rho_pos_xMM.ndim
        assert rho_neg_xMM.shape == rho_pos_xMM.shape
        assert np.all(vt_G.shape[-3:] == self.gd.n_c)
        cspline_M, h_cv = self._get_force_spline_and_h()
        gd = self.gd
        Mstart = self.Mstart
        Mstop = self.Mstop
        F_vM = np.zeros((3, Mstop - Mstart))
        assert self.Mmax == rho_pos_xMM.shape[-1]
        assert Mstop - Mstart == rho_pos_xMM.shape[-2]
        x_map = getattr(self, '_x_map', None)
        if batch_stride != 1 or batch_offset != 0:
            self.lfc.calculate_potential_matrix_force_contribution_x(
                vt_G, rho_pos_xMM, rho_neg_xMM, F_vM,
                self.x_W, h_cv, gd.n_c, cspline_M, gd.beg_c,
                self.pos_Wv, Mstart, Mstop, x_map,
                batch_offset, batch_stride)
        elif x_map is not None:
            self.lfc.calculate_potential_matrix_force_contribution_x(
                vt_G, rho_pos_xMM, rho_neg_xMM, F_vM,
                self.x_W, h_cv, gd.n_c, cspline_M, gd.beg_c,
                self.pos_Wv, Mstart, Mstop, x_map)
        else:
            self.lfc.calculate_potential_matrix_force_contribution_x(
                vt_G, rho_pos_xMM, rho_neg_xMM, F_vM,
                self.x_W, h_cv, gd.n_c, cspline_M, gd.beg_c,
                self.pos_Wv, Mstart, Mstop)
        return self._reduce_force_F_vM(F_vM, Mstart)

    def calculate_force_contribution_x_sparse(self, vt_G,
                                              rho_pos_list, rho_neg_list,
                                              row_map, col_map, *,
                                              batch_offset: int = 0,
                                              batch_stride: int = 1):
        """Calculate potential force contribution from compact displaced
        rho_pos/rho_neg blocks keyed by grid coactivity."""
        vt_G = np.ascontiguousarray(as_np(vt_G), dtype=float)
        assert vt_G.ndim in (3, 4)
        assert np.all(vt_G.shape[-3:] == self.gd.n_c)
        cspline_M, h_cv = self._get_force_spline_and_h()
        gd = self.gd
        Mstart = self.Mstart
        Mstop = self.Mstop
        F_vM = np.zeros((3, Mstop - Mstart))
        x_map = getattr(self, '_x_map', None)
        self.lfc.calculate_potential_matrix_force_contribution_x(
            vt_G, rho_pos_list, rho_neg_list, F_vM,
            self.x_W, h_cv, gd.n_c, cspline_M, gd.beg_c,
            self.pos_Wv, Mstart, Mstop, x_map,
            batch_offset, batch_stride, row_map, col_map)
        return self._reduce_force_F_vM(F_vM, Mstart)


def LFC(gd, spline_aj, kd=None,
        cut=False, dtype=float,
        integral=None, forces=False):
    if isinstance(gd, GridDescriptor):
        return LocalizedFunctionsCollection(gd, spline_aj, kd,
                                            cut, dtype, integral, forces)
    else:
        return gd.get_lfc(gd, spline_aj)


def test():
    from gpaw.old.grid_descriptor import GridDescriptor

    ngpts = 40
    h = 1 / ngpts
    N_c = (ngpts, ngpts, ngpts)
    a = h * ngpts
    gd = GridDescriptor(N_c, (a, a, a))

    from gpaw.spline import Spline
    a = np.array([1, 0.9, 0.8, 0.0])
    s = Spline.from_data(0, 0.2, a)
    x = LocalizedFunctionsCollection(gd, [[s], [s]])
    x.set_positions([(0.5, 0.45, 0.5), (0.5, 0.55, 0.5)])
    n_G = gd.zeros()
    x.add(n_G)
    import matplotlib.pyplot as plt
    plt.contourf(n_G[20, :, :])
    plt.axis('equal')
    plt.show()


if __name__ == '__main__':
    test()
