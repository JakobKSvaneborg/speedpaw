""""""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gpaw.core import UGArray, UGDesc
from gpaw.gpu import as_np, cpupy, cupy_is_fake, einsum
from gpaw.gpu.mpi import CuPyMPI
from gpaw.new import zips
from gpaw.new.c import (add_to_density, add_to_density_gpu, evaluate_lda_gpu,
                        evaluate_pbe_gpu)
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.typing import Array2D
from gpaw.xc import XC
from gpaw.xc.functional import XCFunctional as OldXCFunctional
from gpaw.xc.gga import add_gradient_correction, get_gradient_ops
from gpaw.xc.hybrid import HybridXC as OldHybridXC
from gpaw.xc.libvdwxc import VDWXC
from gpaw.xc.mgga import MGGA, PurePython2DMGGAKernel
from gpaw.xc.qna import QNA
from gpaw.xc.vdw import VDWFunctionalBase
from gpaw.mpi import serial_comm
from gpaw.new.xc.paw_xc_batch import pack_xc_batches, unpack_xc_batches


def create_functional(xc: OldXCFunctional | str | dict,
                      grid: UGDesc,
                      xp=np) -> Functional:
    from gpaw.hybrids import HybridXC
    if isinstance(xc, OldHybridXC):
        raise NotImplementedError

    exx_fraction = 0.0
    exx_omega = 0.0
    exx_yukawa = False
    if isinstance(xc, (str, dict)):
        xc = XC(xc)
    setup_name = xc.get_setup_name()

    if xc.type == 'HYB':
        assert isinstance(xc, HybridXC)
        exx_fraction = xc.exx_fraction
        exx_omega = xc.omega
        exx_yukawa = xc.yukawa
        xc = xc.xc

    if xc.type == 'LDA':
        functional = LDAFunctional(xc, grid, xp)
    elif xc.type == 'GGA':
        functional = GGAFunctional(xc, grid, xp)
    elif xc.type == 'MGGA':
        functional = MGGAFunctional(xc, grid, xp)
    elif xc.type == 'GLLB':
        from gpaw.dft import LegacyGPAWError
        raise LegacyGPAWError
    else:
        raise ValueError(f'{xc.type} not supported')

    functional.exx_fraction = exx_fraction
    functional.exx_omega = exx_omega
    functional.exx_yukawa = exx_yukawa
    functional.setup_name = setup_name

    return functional


class Functional:
    def __init__(self,
                 xc: OldXCFunctional,
                 grid: UGDesc,
                 xp=np):
        self.xc = xc
        self.grid = grid
        self.xp = xp
        self.setup_name = self.xc.get_setup_name()
        self.name = self.xc.name
        self.type = self.xc.type
        self.xc.xp = xp
        if isinstance(self.xc, VDWXC):
            self.xc.semilocal_xc.xp = xp
        self.xc.set_grid_descriptor(grid._gd)
        self.exx_fraction = 0.0
        self.exx_omega = 0.0
        self.exx_yukawa = False
        self.energies: dict[str, float] = {}

    def __str__(self):
        return f'name: {self.xc.get_description()}'

    def calculate(self,
                  nt_sr: UGArray,
                  taut_sr: UGArray | None = None) -> tuple[float,
                                                           UGArray,
                                                           UGArray | None]:
        raise NotImplementedError

    def calculate_paw_correction(self, setup, d, h=None, a=None):
        return self.xc.calculate_paw_correction(setup, d, h, a=a)

    def calculate_paw_corrections(self, setups, D_asii, V_aL):
        """Calculate a local collection of PAW corrections.

        Supports collinear LDA, GGA, MGGA, and VDWXC (with GGA/MGGA
        semilocal XC) functionals.  Unsupported functionals and density
        layouts retain the established atom loop.
        """
        xc = getattr(self, 'xc', None)
        if xc is None or not hasattr(D_asii, 'mydims'):
            return None
        xc_base = xc.semilocal_xc if isinstance(xc, VDWXC) else xc
        kernel = getattr(xc_base, 'kernel', None)
        supported = (
            getattr(xc_base, 'type', None) in {'LDA', 'GGA', 'MGGA'}
            and kernel is not None
            and not isinstance(kernel, PurePython2DMGGAKernel)
            and type(kernel).__name__ != 'TB09Kernel'
            and getattr(xc_base, 'name', None) != 'TB09'
            and not isinstance(xc_base, QNA)
            and getattr(xc_base, 'name', None) != 'QNA'
            and D_asii.mydims[0] in {1, 2})
        if supported:
            batch_key = (D_asii.mydims[0], D_asii.layout.xp,
                         tuple(D_asii.keys()))
            if (getattr(self, 'paw_xc_batches', None) is not None and
                    getattr(self, '_paw_xc_batches_key', None) == batch_key):
                batches = self.paw_xc_batches
                for batch in batches:
                    batch.set_density(D_asii, V_aL)
            else:
                batches = pack_xc_batches(D_asii, V_aL, setups,
                                          functional=self)
                self.paw_xc_batches = batches
                self._paw_xc_batches_key = batch_key

            results = [batch.evaluate() for batch in batches]
            return unpack_xc_batches(batches, results)

    def get_setup_name(self) -> str:
        return self.setup_name

    def _init_vdw_backend(self, vdw_xc: VDWXC) -> None:
        gd = vdw_xc.gd
        comm = gd.comm
        while isinstance(comm, CuPyMPI):
            comm = comm.comm
        if comm is not gd.comm:
            gd = gd.new_descriptor(comm=comm)
        vdw_xc.initialize_backend(gd)

    def _evaluate_xc_cpu(self, args):
        if not isinstance(self.xc, (VDWXC, VDWFunctionalBase)):
            self.xc.kernel.calculate(*args)
        elif isinstance(self.xc, VDWXC):
            libvdwxc = self.xc.libvdwxc
            nspins = args[1].shape[0]
            if libvdwxc is None or self.xc._nspins != nspins:
                self.xc._nspins = nspins
                self._init_vdw_backend(self.xc)
            self.xc.semilocal_xc.kernel.calculate(*args)
            self.xc.calculate_vdw(*args[:5])
        else:
            assert isinstance(self.xc, VDWFunctionalBase)
            self.xc.kernel.calculate(*args)
            self.xc.calculate_correlation(*args[:5])

    def _evaluate_xc_args(self, args_ug: list[UGArray]) -> None:
        args = [a.data for a in args_ug]
        if self.xp is np:
            if len(args) == 3:
                self.xc.kernel.calculate(*args)
            else:
                self._evaluate_xc_cpu(args)
            return

        real_gpu = (self.xp is not cpupy and not cupy_is_fake)
        is_vdw = isinstance(self.xc, (VDWXC, VDWFunctionalBase))
        if real_gpu and not is_vdw and args[1].shape[0] in (1, 2):
            if len(args) == 3 and self.name == 'LDA':
                evaluate_lda_gpu(args[1], args[2], args[0])
                return
            if len(args) == 5 and self.name == 'PBE':
                evaluate_pbe_gpu(args[1], args[2], args[0], args[3], args[4])
                return
            kernel = getattr(self.xc, 'kernel', None)
            if getattr(kernel, 'gpu_available', False):
                kernel.calculate_gpu(*args)
                return

        # Host staging fallback for non-GPU kernels, VDWXC, or fake CuPy:
        cpu_args = []
        for idx, arr in enumerate(args):
            if idx in (1, 3, 5):  # n_sg, sigma_xg, tau_sg (inputs)
                cpu_args.append(np.ascontiguousarray(as_np(arr)))
            elif idx == 0:  # e_r (output)
                cpu_args.append(np.empty(arr.shape, dtype=arr.dtype))
            else:  # dedn_sg, dedsigma_xg, dedtau_sg (outputs, zero-init)
                cpu_args.append(np.zeros(arr.shape, dtype=arr.dtype))

        if len(cpu_args) == 3:
            self.xc.kernel.calculate(*cpu_args)
        else:
            self._evaluate_xc_cpu(cpu_args)

        for idx in (0, 2, 4, 6):
            if idx < len(args):
                args[idx][:] = self.xp.asarray(cpu_args[idx])

    def stress_contribution(self,
                            ibzwfs,
                            density,
                            interpolate: Callable[[UGArray], UGArray]
                            ) -> Array2D:
        args, kwargs = self._args(ibzwfs, density, interpolate)
        dist_dens = self.grid.comm.size != ibzwfs.domain_comm.size
        if ibzwfs.kpt_band_comm.rank == 0 or dist_dens:
            if isinstance(self.xc, VDWXC):
                if self.xp is np:
                    xck = self.xc.semilocal_xc.kernel
                    xck.calculate(*[array.data for array in args])
                    wrapper = self.xc.redist_wrapper
                    stress_vv = wrapper.calculate(args[1].data, args[3].data,
                                                  args[2].data, args[4].data,
                                                  get_stress=True)[1]
                    return stress_vv + self._stress(*args, **kwargs)
                cpu_args = []
                for idx, arr in enumerate(args):
                    data = arr.data
                    if idx in (1, 3, 5):
                        cpu_args.append(np.ascontiguousarray(as_np(data)))
                    elif idx == 0:
                        cpu_args.append(np.empty(data.shape, dtype=data.dtype))
                    else:
                        cpu_args.append(np.zeros(data.shape, dtype=data.dtype))
                libvdwxc = self.xc.libvdwxc
                nspins = cpu_args[1].shape[0]
                if libvdwxc is None or self.xc._nspins != nspins:
                    self.xc._nspins = nspins
                    self._init_vdw_backend(self.xc)
                self.xc.semilocal_xc.kernel.calculate(*cpu_args)
                wrapper = self.xc.redist_wrapper
                stress_vv = wrapper.calculate(
                    cpu_args[1], cpu_args[3], cpu_args[2], cpu_args[4],
                    get_stress=True)[1]
                for idx in (0, 2, 4, 6):
                    if idx < len(args):
                        args[idx].data[:] = self.xp.asarray(cpu_args[idx])
                return self.xp.asarray(stress_vv) + self._stress(
                    *args, **kwargs)
            self._evaluate_xc_args(list(args))
            return self._stress(*args, **kwargs)
        return self.xp.zeros((3, 3))

    def _args(self,
              ibzwfs,
              density,
              interpolate: Callable[[UGArray], UGArray]
              ) -> tuple[tuple[UGArray, ...], dict]:
        raise NotImplementedError

    def _stress(self, *args: UGArray, **kwargs) -> Array2D:
        raise NotImplementedError


class LDAFunctional(Functional):
    def calculate(self,
                  nt_sr: UGArray,
                  taut_sr: UGArray | None = None) -> tuple[float,
                                                           UGArray,
                                                           UGArray | None]:
        vxct_sr = nt_sr.new(zeroed=True)
        e_r = nt_sr.desc.empty(xp=self.xp)
        self._evaluate_xc_args([e_r, nt_sr, vxct_sr])
        exc = e_r.integrate()
        return exc, vxct_sr, None

    def _args(self, ibzwfs, density, interpolate):
        dist_dens = self.grid.comm.size != ibzwfs.domain_comm.size
        if ibzwfs.kpt_band_comm.rank == 0 or dist_dens:
            nt_sR = density.nt_sR
            e_r = self.grid.empty(xp=self.xp)
            nt_sr = interpolate(nt_sR)
            vt_sr = nt_sr.new(zeroed=True)
            return (e_r, nt_sr, vt_sr), {}
        return (), {}

    def _stress(self,  # type: ignore
                e_r: UGArray,
                nt_sr: UGArray,
                vt_sr: UGArray) -> Array2D:
        P = e_r.integrate(skip_sum=True)
        for vt_r, nt_r in zip(vt_sr, nt_sr):
            P -= vt_r.integrate(nt_r, skip_sum=True)
        return float(P) * self.xp.eye(3)


class GGAFunctional(LDAFunctional):
    def __init__(self,
                 xc: OldXCFunctional,
                 grid: UGDesc,
                 xp=np):
        super().__init__(xc, grid, xp)
        # xc already has Gradient.apply bound methods!!!
        self.grad_v = [grad.__self__ for grad in xc.grad_v]  # type: ignore

    def calculate(self,
                  nt_sr: UGArray,
                  taut_sr: UGArray | None = None) -> tuple[float,
                                                           UGArray,
                                                           UGArray | None]:
        gradn_svr, sigma_xr = gradient_and_sigma(self.grad_v, nt_sr)

        vxct_sr = nt_sr.new(zeroed=True)
        dedsigma_xr = sigma_xr.new()
        e_r = self.grid.empty(xp=self.xp)
        self._evaluate_xc_args(
            [e_r, nt_sr, vxct_sr, sigma_xr, dedsigma_xr])

        add_gradient_correction([grad.apply for grad in self.grad_v],
                                gradn_svr.data, sigma_xr.data,
                                dedsigma_xr.data, vxct_sr.data)
        exc = e_r.integrate()
        return exc, vxct_sr, None

    def _args(self,
              ibzwfs,
              density,
              interpolate: Callable[[UGArray], UGArray]
              ) -> tuple[tuple[UGArray, ...], dict]:
        args, kwargs = super()._args(ibzwfs, density, interpolate)
        if args:
            e_r, nt_sr, vt_sr = args
            gradn_svr, sigma_xr = gradient_and_sigma(self.grad_v, nt_sr)
            dedsigma_xr = sigma_xr.new()
            args += (sigma_xr, dedsigma_xr)
            kwargs = {'gradn_svr': gradn_svr}
        return args, kwargs

    def _stress(self,  # type: ignore
                e_r, nt_sr, vt_sr, sigma_xr, dedsigma_xr,
                gradn_svr) -> Array2D:
        stress_vv = super()._stress(e_r, nt_sr, vt_sr)
        P = 0.0
        for sigma_r, dedsigma_r in zip(sigma_xr, dedsigma_xr):
            P -= 2 * sigma_r.integrate(dedsigma_r, skip_sum=True)
        stress_vv += float(P) * self.xp.eye(3)

        nspins = len(nt_sr)
        for v1 in range(3):
            for v2 in range(3):
                stress_vv[v1, v2] -= 2 * dedsigma_xr[0].integrate(
                    gradn_svr[0, v1] * gradn_svr[0, v2], skip_sum=True)
                if nspins == 2:
                    stress_vv[v1, v2] -= 2 * dedsigma_xr[1].integrate(
                        gradn_svr[0, v1] * gradn_svr[1, v2], skip_sum=True)
                    stress_vv[v1, v2] -= 2 * dedsigma_xr[2].integrate(
                        gradn_svr[1, v1] * gradn_svr[1, v2], skip_sum=True)

        return stress_vv


def gradient_and_sigma(grad_v, n_sr: UGArray) -> tuple[UGArray, UGArray]:
    """Calculate gradient of density and sigma.

    Returns:::

      _    _
      ∇ n (r)
         s

    and:::

         _     _   2     _    _          _   2
      σ (r) = |∇n |, σ = ∇n . ∇n ,  σ = |∇n |
       0         0    1    0    1    2     1
    """
    nspins = n_sr.dims[0]
    xp = n_sr.xp

    gradn_svr = n_sr.desc.empty((nspins, 3), xp=xp)
    for v, grad in enumerate(grad_v):
        for s in range(nspins):
            grad(n_sr[s], gradn_svr[s, v])

    sigma_xr = n_sr.desc.empty(nspins * 2 - 1, xp=xp)
    dot_product(gradn_svr[0], None, sigma_xr[0])
    if nspins == 2:
        dot_product(gradn_svr[0], gradn_svr[1], sigma_xr[1])
        dot_product(gradn_svr[1], None, sigma_xr[2])

    return gradn_svr, sigma_xr


def dot_product(a_vr, b_vr, out_r):
    xp = a_vr.xp
    if b_vr is None:
        out_r.data[:] = 0.0
        if xp is np:
            for a_r in a_vr.data:
                add_to_density(1.0, a_r, out_r.data)
        elif cupy_is_fake:
            for a_r in a_vr.data:
                add_to_density(1.0, a_r._data, out_r.data._data)
        else:
            add_to_density_gpu(xp.ones(3), a_vr.data, out_r.data)
    else:
        einsum('vabc, vabc -> abc', a_vr.data, b_vr.data, out=out_r.data)


class MGGAFunctional(GGAFunctional):
    def __init__(self,
                 xc: OldXCFunctional,
                 grid: UGDesc,
                 xp=np):
        super().__init__(xc, grid, xp)
        if xp is not np:
            xc_mgga = xc.semilocal_xc if isinstance(xc, VDWXC) else xc
            stencil = getattr(xc_mgga, 'stencil_range', 2)
            self.grad_v = [
                grad.__self__
                for grad in get_gradient_ops(grid._gd, stencil, xp)]

    def calculate(self,
                  nt_sr: UGArray,
                  taut_sr: UGArray | None = None) -> tuple[float,
                                                           UGArray,
                                                           UGArray | None]:
        gradn_svr, sigma_xr = gradient_and_sigma(self.grad_v, nt_sr)
        if isinstance(self.xc, VDWXC):
            assert isinstance(self.xc.semilocal_xc, MGGA), self.xc.semilocal_xc
        else:
            assert isinstance(self.xc, MGGA), self.xc
        e_r = self.grid.empty(xp=self.xp)
        if taut_sr is None:
            taut_sr = nt_sr.new(zeroed=True)
        dedtaut_sr = taut_sr.new()
        vxct_sr = taut_sr.new(zeroed=True)
        dedsigma_xr = sigma_xr.new()
        self._evaluate_xc_args([e_r, nt_sr, vxct_sr, sigma_xr, dedsigma_xr,
                                taut_sr, dedtaut_sr])
        add_gradient_correction([grad.apply for grad in self.grad_v],
                                gradn_svr.data, sigma_xr.data,
                                dedsigma_xr.data, vxct_sr.data)

        return e_r.integrate(), vxct_sr, dedtaut_sr

    def _args(self,
              ibzwfs,
              density,
              interpolate: Callable[[UGArray], UGArray]):
        args, kwargs = super()._args(ibzwfs, density, interpolate)
        taut_swR = _taut(ibzwfs, density.nt_sR.desc, xp=self.xp)

        if not args:
            return (), {}

        e_r, nt_sr, vt_sr, sigma_xr, dedsigma_xr = args
        taut_sR = density.taut_sR
        assert taut_sR is not None
        taut_sr = interpolate(taut_sR)
        dedtaut_sr = taut_sr.new()
        args += (taut_sr, dedtaut_sr)
        kwargs['taut_swR'] = taut_swR
        kwargs['interpolate'] = interpolate
        return args, kwargs

    def _stress(self,  # type: ignore
                e_r,
                nt_sr, vt_sr,
                sigma_xr, dedsigma_xr,
                taut_sr, dedtaut_sr,
                gradn_svr,
                taut_swR,
                interpolate
                ) -> Array2D:  # type: ignore
        stress_vv = GGAFunctional._stress(
            self, e_r, nt_sr, vt_sr, sigma_xr, dedsigma_xr,
            gradn_svr=gradn_svr)
        for taut_wR, dedtaut_r in zips(taut_swR, dedtaut_sr):
            w = 0
            for v1 in range(3):
                for v2 in range(v1, 3):
                    taut_r = interpolate(taut_wR[w])
                    s = taut_r.integrate(dedtaut_r, skip_sum=True)
                    stress_vv[v1, v2] -= s
                    if v2 != v1:
                        stress_vv[v2, v1] -= s
                    w += 1

        P = 0.0
        for taut_r, dedtaut_r in zip(taut_sr, dedtaut_sr):
            P -= taut_r.integrate(dedtaut_r, skip_sum=True)
        stress_vv += float(P) * self.xp.eye(3)

        return stress_vv


def _taut(ibzwfs: IBZWaveFunctions, grid: UGDesc, xp=np) -> UGArray | None:
    """Calculate upper half of symmetric ked tensor.

    Returns ``taut_swR=taut_svvR``.  Mapping from ``w`` to ``vv``::

        0 1 2
        . 3 4
        . . 5

    Only cores with ``kpt_comm.rank==0`` and ``band_comm.rank==0``
    return the uniform grids - other cores return None.
    """
    # "1" refers to undistributed arrays
    dpsit1_vR = grid.new(comm=None, dtype=ibzwfs.dtype).empty(3, xp=xp)
    taut1_swR = grid.new(comm=None).zeros((ibzwfs.nspins, 6), xp=xp)
    assert isinstance(taut1_swR, UGArray)  # Argggghhh!

    for wfs in ibzwfs:
        assert isinstance(wfs, PWFDWaveFunctions)
        psit_nG = wfs.psit_nX
        pw = psit_nG.desc

        pw1 = pw.new(comm=None)
        psit_yG = pw1.empty(1, xp=xp)
        iGpsit1_G = pw1.empty(xp=xp)
        Gplusk1_Gv = pw1.reciprocal_vectors(xp)

        occ_n = wfs.weight * wfs.spin_degeneracy * wfs.myocc_n

        (N,) = psit_nG.mydims
        for n_x, psit_xG in psit_nG.fullshape_iter_by_dims(psit_yG):
            # TODO: Vectorize me
            if len(n_x) == 0:
                # No data
                continue
            n = n_x[0]
            psit1_G = psit_xG[0]
            f = occ_n[n]
            if f == 0.0:
                continue
            for Gplusk1_G, dpsit1_R in zips(Gplusk1_Gv.T, dpsit1_vR):
                iGpsit1_G.data[:] = psit1_G.data
                iGpsit1_G.data *= 1j * Gplusk1_G
                iGpsit1_G.ifft(out=dpsit1_R)
            w = 0
            for v1 in range(3):
                for v2 in range(v1, 3):
                    taut1_swR[wfs.spin, w].data += (
                        f * (dpsit1_vR[v1].data.conj() *
                             dpsit1_vR[v2].data).real)
                    w += 1

    ibzwfs.comm.sum(taut1_swR.data, 0)
    if ibzwfs.comm.rank == 0:
        symmetries = ibzwfs.ibz.symmetries
        taut1_swR.symmetrize(symmetries.rotation_scc,
                             symmetries.translation_sc)
    domain_complementary_comm = (ibzwfs.kpt_band_comm
                                 if grid.comm.size < ibzwfs.comm.size
                                 else serial_comm)
    if domain_complementary_comm.rank == 0:
        taut_swR = grid.empty((ibzwfs.nspins, 6), xp=xp)
        taut_swR.scatter_from(taut1_swR)
        return taut_swR
    return None
