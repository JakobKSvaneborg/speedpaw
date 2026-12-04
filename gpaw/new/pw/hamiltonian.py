from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable

import numpy as np

from gpaw.fftw import FFTWPlans, MEASURE
from gpaw.core.arrays import XArray
from gpaw.core.plane_waves import PWArray, PWDesc
from gpaw.core.uniform_grid import UGArray
from gpaw.gpu import cupy as cp
from gpaw.new import trace, zips
from gpaw.new.c import pw_precond
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.utilities import as_complex_dtype, as_real_dtype

_PW_CACHE_MAXSIZE = 512


def _gpu_free_vram_bytes(xp) -> int:
    """Return available GPU VRAM in bytes (4 GiB fallback if unavailable)."""
    try:
        free_bytes, _total_bytes = xp.cuda.runtime.memGetInfo()
        return max(256 * 1024**2, int(free_bytes))
    except Exception:
        return 4 * 1024**3


class PWHamiltonian(Hamiltonian):
    def __init__(self, grid, dtype, xp=np, blocksize: None | int = None):
        if blocksize is None:
            if xp is np:
                blocksize = 1
            else:
                bytes_per_grid = max(
                    1, int(np.prod(grid.size_c)) * np.dtype(dtype).itemsize)
                gpu_fft_budget = min(
                    1024 * 1024**2,
                    max(256 * 1024**2, _gpu_free_vram_bytes(xp) // 16))
                blocksize = max(1, min(16, gpu_fft_budget // bytes_per_grid))
        self.blocksize = blocksize
        self.grid = grid
        self.grid_local = grid.new(comm=None, dtype=dtype)
        self._xp = xp
        self._plan = None

        # It's a bit too expensive to create all the local PW-descriptors
        # for all the k-points every time we apply the Hamiltonian, so we
        # cache them:
        self.pw_cache: OrderedDict[tuple, tuple[PWDesc, object, object]] = (
            OrderedDict())
        self._psit_xG_buf = None

    @property
    def plan(self):
        if self._plan is None:
            self._plan = self.grid_local.fft_plans(xp=self._xp,
                                                   blocksize=self.blocksize,
                                                   flags=MEASURE)
        return self._plan

    @plan.setter
    def plan(self, value):
        self._plan = value

    @trace
    def apply_local_potential(self,
                              vt_R: UGArray,
                              psit_nG: XArray,
                              out: XArray) -> None:
        assert isinstance(psit_nG, PWArray)
        assert isinstance(out, PWArray)
        out_nG = out
        xp = psit_nG.xp
        pw = psit_nG.desc
        vt_R = vt_R.gather(broadcast=True)

        plan = self.plan
        tmp_R = plan.tmp_R
        tmp_Q = plan.tmp_Q
        key = (tuple(float(k) for k in pw.kpt_c),
               float(pw.ecut),
               pw.dtype,
               tuple(int(s) for s in tmp_Q.shape[-3:]))
        cached = self.pw_cache.get(key)
        if cached is None:
            pw_local = pw if pw.comm.size == 1 else pw.new(comm=None)
            e_kin_G = xp.asarray(
                pw_local.ekin_G, dtype=as_real_dtype(pw_local.dtype))
            Q_G = pw_local.indices(tmp_Q.shape[-3:], gpu=(xp is not np))
            cached = (pw_local, e_kin_G, Q_G)
            self.pw_cache[key] = cached
            if len(self.pw_cache) > _PW_CACHE_MAXSIZE:
                self.pw_cache.popitem(last=False)
        else:
            self.pw_cache.move_to_end(key)
            pw_local, e_kin_G, Q_G = cached

        if (xp is np and isinstance(plan, FFTWPlans) and
                psit_nG.data.dtype == np.complex128 and
                out_nG.data.dtype == np.complex128 and
                vt_R.data.dtype in (np.float64, np.complex128)):
            is_real = bool(np.issubdtype(pw_local.dtype, np.floating))
            vt_arr = np.ascontiguousarray(vt_R.data)
            if (pw.comm.size == 1 and self.blocksize == 1 and
                    psit_nG.data.ndim <= 2 and
                    psit_nG.data.flags.c_contiguous and
                    out_nG.data.flags.c_contiguous):
                if psit_nG.data.ndim == 1 or psit_nG.data.shape[0] > 0:
                    plan.apply_local_potential(
                        psit_nG.data, out_nG.data, Q_G, e_kin_G, vt_arr,
                        is_real, batched=False)
                return

        needed = self.blocksize * pw_local.myshape[0]
        if (self._psit_xG_buf is None or
                self._psit_xG_buf.size < needed or
                self._psit_xG_buf.dtype != psit_nG.data.dtype):
            self._psit_xG_buf = xp.empty(needed, dtype=psit_nG.data.dtype)
        psit_xG = pw_local.from_data(
            self._psit_xG_buf[:needed].reshape(
                (self.blocksize, pw_local.myshape[0])))

        if (xp is np and isinstance(plan, FFTWPlans) and
                psit_nG.data.ndim == 2 and
                psit_nG.data.dtype == np.complex128 and
                out_nG.data.dtype == np.complex128 and
                vt_R.data.dtype in (np.float64, np.complex128) and
                (pw.comm.size > 1 or out_nG.data.flags.c_contiguous)):
            is_real = bool(np.issubdtype(pw_local.dtype, np.floating))
            vt_arr = np.ascontiguousarray(vt_R.data)
            for y, psit_yG in psit_nG.fullshape_iter_by_dims(psit_xG, out_nG):
                ny = len(y)
                if ny == 0:
                    continue
                plan.apply_local_potential(
                    psit_yG.data, psit_yG.data, Q_G, e_kin_G, vt_arr,
                    is_real, batched=(ny > 1))
            return

        # Apply the potential
        for y, psit_yG in psit_nG.fullshape_iter_by_dims(psit_xG, out_nG):
            ny = len(y)
            if ny == 0:
                # This rank got no data
                continue

            tmp_yR = tmp_R[:ny]
            tmp_yQ = tmp_Q[:ny]
            plan.ifft_sphere(psit_yG.data, pw_local)

            tmp_yR *= vt_R.data

            plan.fft(ny)
            vtpsit_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
            vtpsit_yG *= ny / tmp_yR.size
            psit_yG.data *= e_kin_G
            psit_yG.data += vtpsit_yG

    def apply_mgga(self,
                   dedtaut_R: UGArray,
                   psit_nG: XArray,
                   vt_nG: XArray) -> None:
        pw = psit_nG.desc
        xp = psit_nG.xp
        dpsit_R = dedtaut_R.desc.new(dtype=pw.dtype).empty(xp=xp)
        Gplusk1_Gv = pw.reciprocal_vectors(xp)
        tmp_G = pw.empty(xp=xp)

        for psit_G, vt_G in zips(psit_nG, vt_nG):
            for v in range(3):
                tmp_G.data[:] = psit_G.data
                tmp_G.data *= 1j * Gplusk1_Gv[:, v]
                tmp_G.ifft(out=dpsit_R)
                dpsit_R.data *= dedtaut_R.data
                dpsit_R.fft(out=tmp_G)
                vt_G.data -= 0.5j * Gplusk1_Gv[:, v] * tmp_G.data

    def create_preconditioner(self,
                              blocksize: int,
                              xp=np
                              ) -> Callable[[PWArray,
                                             PWArray,
                                             PWArray], None]:
        return precondition

    def calculate_kinetic_energy(self, wfs, skip_sum=False):
        e_kin = 0.0
        for f, psit_G in zip(wfs.myocc_n, wfs.psit_nX):
            if f > 1.0e-10:
                e_kin += f * psit_G.norm2('kinetic', skip_sum=skip_sum)
        if not skip_sum:
            e_kin = psit_G.desc.comm.sum_scalar(e_kin)
            e_kin = wfs.band_comm.sum_scalar(e_kin)
        return e_kin * wfs.spin_degeneracy


@trace
def precondition(psit_nG: PWArray,
                 residual_nG: PWArray,
                 out: PWArray,
                 ekin_n=None) -> None:
    """Preconditioner for KS equation.

    From:

      Teter, Payne and Allen, Phys. Rev. B 40, 12255 (1989)

    as modified by:

      Kresse and Furthmüller, Phys. Rev. B 54, 11169 (1996)
    """
    xp = psit_nG.xp
    G2_G = xp.asarray(psit_nG.desc.ekin_G * 2)
    if ekin_n is None:
        ekin_n = psit_nG.norm2('kinetic')

    if xp is np:
        for r_G, o_G, ekin in zips(residual_nG.data,
                                   out.data,
                                   ekin_n):
            pw_precond(G2_G, r_G, ekin, o_G)
    else:
        out.data[:] = gpu_prec(ekin_n[:, np.newaxis],
                               G2_G[np.newaxis],
                               residual_nG.data)
    return ekin_n


@trace(gpu=True)
@cp.fuse()
def gpu_prec(ekin, G2, residual):
    x = 1 / ekin / 3 * G2
    a = 27.0 + x * (18.0 + x * (12.0 + x * 8.0))
    xx = x * x
    return -4.0 / 3 / ekin * a / (a + 16.0 * xx * xx) * residual


def spinor_precondition(psit_nsG, residual_nsG, out):
    G2_G = psit_nsG.desc.ekin_G * 2
    for r_sG, o_sG, ekin in zips(residual_nsG.data,
                                 out.data,
                                 psit_nsG.norm2('kinetic').sum(1)):
        for r_G, o_G in zips(r_sG, o_sG):
            pw_precond(G2_G, r_G, ekin, o_G)


class SpinorPWHamiltonian(Hamiltonian):
    def __init__(self, qspiral_v):
        super().__init__()
        self.qspiral_v = qspiral_v
        self.grid_local = None
        self.plan = None
        self.blocksize = 0
        self.pw_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ab_buf = None
        self._psit_buf = None

    def _ensure_plan(self, grid, xp, dtype=None):
        target_dtype = as_complex_dtype(grid.dtype if dtype is None else dtype)
        if (self.grid_local is None or
                self.plan is None or
                self.plan.xp is not xp or
                self.grid_local.dtype != target_dtype or
                not np.array_equal(self.grid_local.size_c, grid.size_c)):
            self.grid_local = grid.new(comm=None, dtype=target_dtype)
            if xp is np:
                self.blocksize = 2
            else:
                bytes_per_grid = max(
                    1,
                    int(np.prod(self.grid_local.size_c)) *
                    np.dtype(target_dtype).itemsize)
                gpu_fft_budget = min(
                    1024 * 1024**2,
                    max(256 * 1024**2, _gpu_free_vram_bytes(xp) // 16))
                cap = max(2, min(16, gpu_fft_budget // bytes_per_grid))
                self.blocksize = max(2, (cap // 2) * 2)
            self.plan = self.grid_local.fft_plans(
                xp=xp, blocksize=self.blocksize, flags=MEASURE)
            self._ab_buf = xp.empty(
                (self.blocksize, *self.grid_local.size_c), dtype=target_dtype)
            self.pw_cache.clear()

    def apply(self,
              vt_xR: UGArray,
              dedtaut_xR: UGArray | None,
              ibzwfs,
              D_asii,
              psit_nsG: XArray,
              out: XArray,
              spin: int,
              calculate_energy: bool = False) -> XArray:
        assert dedtaut_xR is None
        out_nsG = out
        pw = psit_nsG.desc
        xp = psit_nsG.xp
        vt_xR = vt_xR.gather(broadcast=True)

        self._ensure_plan(vt_xR.desc, xp, dtype=psit_nsG.desc.dtype)
        plan = self.plan
        assert plan is not None
        tmp_R = plan.tmp_R
        tmp_Q = plan.tmp_Q

        key = (tuple(float(k) for k in pw.kpt_c),
               float(pw.ecut),
               pw.dtype,
               tuple(int(s) for s in tmp_Q.shape[-3:]))
        cached = self.pw_cache.get(key)
        real_dtype = as_real_dtype(pw.dtype)
        if cached is None:
            pw_local = pw if pw.comm.size == 1 else pw.new(comm=None)
            Q_G = pw_local.indices(tmp_Q.shape[-3:], gpu=(xp is not np))
            if self.qspiral_v is None:
                ekin0_G = ekin1_G = xp.asarray(
                    pw_local.ekin_G, dtype=real_dtype)
            else:
                ekin0_G = xp.asarray(
                    0.5 * ((pw_local.G_plus_k_Gv +
                            0.5 * self.qspiral_v)**2).sum(1),
                    dtype=real_dtype)
                ekin1_G = xp.asarray(
                    0.5 * ((pw_local.G_plus_k_Gv -
                            0.5 * self.qspiral_v)**2).sum(1),
                    dtype=real_dtype)
            cached = (pw_local, Q_G, ekin0_G, ekin1_G)
            self.pw_cache[key] = cached
            if len(self.pw_cache) > _PW_CACHE_MAXSIZE:
                self.pw_cache.popitem(last=False)
        else:
            self.pw_cache.move_to_end(key)
            pw_local, Q_G, ekin0_G, ekin1_G = cached

        vt_data = (vt_xR.data.astype(real_dtype, copy=False)
                   if vt_xR.data.dtype != real_dtype else vt_xR.data)
        v, x, y, z = vt_data
        iy = y * (np.complex64(1j) if real_dtype == np.float32 else 1j)
        vpz = v + z
        vmz = v - z
        xmiy = x - iy
        xpiy = x + iy

        b = psit_nsG.mydims[0]
        if b == 0:
            return out_nsG

        if pw.comm.size == 1:
            block_bands = self.blocksize // 2
            nG = pw_local.myshape[0]
            for n1 in range(0, b, block_bands):
                n2 = min(n1 + block_bands, b)
                nb = n2 - n1
                nb2 = 2 * nb
                p_yG = psit_nsG.data[n1:n2].reshape((nb2, nG))
                plan.ifft_sphere(p_yG, pw_local)

                ab_yR = self._ab_buf[:nb2]
                ab_yR[:] = tmp_R[:nb2]
                a_yR = ab_yR[0::2]
                b_yR = ab_yR[1::2]

                tmp_yR = tmp_R[:nb2]
                xp.multiply(a_yR, vpz, out=tmp_yR[0::2])
                tmp_yR[0::2] += b_yR * xmiy
                xp.multiply(a_yR, xpiy, out=tmp_yR[1::2])
                tmp_yR[1::2] += b_yR * vmz

                plan.fft(nb2)
                vt_yG = tmp_Q[:nb2].reshape((nb, 2, -1))[:, :, Q_G]
                vt_yG *= nb2 / tmp_yR.size

                if self.qspiral_v is None:
                    xp.multiply(ekin0_G, psit_nsG.data[n1:n2],
                                out=out_nsG.data[n1:n2])
                else:
                    xp.multiply(ekin0_G, psit_nsG.data[n1:n2, 0],
                                out=out_nsG.data[n1:n2, 0])
                    xp.multiply(ekin1_G, psit_nsG.data[n1:n2, 1],
                                out=out_nsG.data[n1:n2, 1])
                out_nsG.data[n1:n2] += vt_yG
            return out_nsG

        block_bands = self.blocksize // 2
        needed = self.blocksize * pw_local.myshape[0]
        if (self._psit_buf is None or
                self._psit_buf.size < needed or
                self._psit_buf.dtype != psit_nsG.data.dtype):
            self._psit_buf = xp.empty(needed, dtype=psit_nsG.data.dtype)
        half = block_bands * pw_local.myshape[0]
        psit0_xG = pw_local.from_data(
            self._psit_buf[:half].reshape((block_bands, pw_local.myshape[0])))
        psit1_xG = pw_local.from_data(
            self._psit_buf[half:needed].reshape(
                (block_bands, pw_local.myshape[0])))

        psit0 = pw.from_data(xp.ascontiguousarray(psit_nsG.data[:, 0]))
        psit1 = pw.from_data(xp.ascontiguousarray(psit_nsG.data[:, 1]))
        out0 = pw.empty(b, xp=xp)
        out1 = pw.empty(b, xp=xp)

        for (y_idx, p0_yG), (_, p1_yG) in zips(
                psit0.fullshape_iter_by_dims(psit0_xG, out0),
                psit1.fullshape_iter_by_dims(psit1_xG, out1)):
            ny = len(y_idx)
            if ny == 0:
                continue
            tmp_yR = tmp_R[:ny]
            tmp_yQ = tmp_Q[:ny]
            scale = ny / tmp_yR.size

            plan.ifft_sphere(p0_yG.data, pw_local)
            a_yR = self._ab_buf[:ny]
            a_yR[:] = tmp_yR
            plan.ifft_sphere(p1_yG.data, pw_local)
            b_yR = self._ab_buf[ny:2 * ny]
            b_yR[:] = tmp_yR

            xp.multiply(a_yR, vpz, out=tmp_yR)
            tmp_yR += b_yR * xmiy
            plan.fft(ny)
            vt0_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
            vt0_yG *= scale
            p0_yG.data *= ekin0_G
            p0_yG.data += vt0_yG

            xp.multiply(a_yR, xpiy, out=tmp_yR)
            tmp_yR += b_yR * vmz
            plan.fft(ny)
            vt1_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
            vt1_yG *= scale
            p1_yG.data *= ekin1_G
            p1_yG.data += vt1_yG

        out_nsG.data[:, 0] = out0.data
        out_nsG.data[:, 1] = out1.data
        return out_nsG

    def create_preconditioner(self, blocksize, xp):
        return spinor_precondition
