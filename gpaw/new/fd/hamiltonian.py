import numpy as np

from gpaw.core import UGArray
from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import AtomArraysLayout
from gpaw.external import ConstantElectricField, ExternalPotential
from gpaw.fd_operators import Gradient, Laplace
from gpaw.gpu import cupy_is_fake
from gpaw.new import zips
from gpaw.new.fd.pot_calc import FDPotentialCalculator
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions

_GPU_FD_VT_KERNELS: dict[tuple, object] = {}


def _get_gpu_fd_vt_kernel(xp, p_dtype, vt_dtype):
    key = (xp, p_dtype, vt_dtype)
    kernel = _GPU_FD_VT_KERNELS.get(key)
    if kernel is None:
        if p_dtype == np.complex128:
            ctype = 'complex128'
        elif p_dtype == np.complex64:
            ctype = 'complex64'
        elif p_dtype == np.float32:
            ctype = 'float32'
        else:
            ctype = 'float64'
        vtype = 'float32' if vt_dtype == np.float32 else 'float64'
        kernel = xp.ElementwiseKernel(
            f'{ctype} p, raw {vtype} vt, int64 nxyz',
            f'{ctype} out',
            'out += p * vt[i % nxyz];',
            f'gpaw_fd_add_vt_{ctype}_{vtype}')
        _GPU_FD_VT_KERNELS[key] = kernel
    return kernel


class FDHamiltonian(Hamiltonian):
    def __init__(self, grid, *, kin_stencil=3, xp=np):
        self.grid = grid
        self._gd = grid._gd
        self.kin = Laplace(self._gd, -0.5, kin_stencil, grid.dtype, xp=xp)

        # For MGGA:
        self.grad_v = []

    def apply_local_potential(self,
                              vt_R: UGArray,
                              psit_nR: XArray,
                              out: XArray) -> None:
        assert isinstance(psit_nR, UGArray)
        assert isinstance(out, UGArray)
        vt_data = vt_R.data
        psit_data = psit_nR.data
        out_data = out.data
        if (hasattr(self.kin, 'operator') and self.kin.xp is np
                and psit_data.ndim in (3, 4)
                and psit_data.dtype == self.kin.dtype
                and psit_data.dtype in (np.float64, np.complex128)
                and out_data.dtype == psit_data.dtype
                and psit_data.shape == out_data.shape
                and vt_data.shape == tuple(self._gd.n_c)
                and psit_data.shape[-3:] == vt_data.shape
                and vt_data.dtype == np.float64 and vt_data.flags.c_contiguous
                and psit_data.flags.c_contiguous
                and out_data.flags.c_contiguous):
            self.kin.operator.apply(psit_data, out_data,
                                    psit_nR.desc.phase_factor_cd, vt_data)
            return
        self.kin(psit_nR, out)
        xp = self.kin.xp
        if (xp is not np and not cupy_is_fake
                and hasattr(xp, 'ElementwiseKernel')
                and psit_data.flags.c_contiguous
                and out_data.flags.c_contiguous
                and vt_data.flags.c_contiguous
                and psit_data.shape == out_data.shape
                and psit_data.shape[-3:] == vt_data.shape
                and vt_data.size > 0
                and psit_data.dtype in (
                    np.float32, np.float64, np.complex64, np.complex128)
                and vt_data.dtype in (np.float32, np.float64)):
            kernel = _get_gpu_fd_vt_kernel(
                xp, psit_data.dtype, vt_data.dtype)
            kernel(psit_data.ravel(), vt_data.ravel(), vt_data.size,
                   out_data.ravel())
            return
        if psit_data.shape[-3:] == vt_data.shape:
            out_data += psit_data * vt_data
            return
        for p, o in zips(psit_data, out_data):
            o += p * vt_data

    def apply_mgga(self,
                   dedtaut_R: UGArray,
                   psit_nR: XArray,
                   vt_nR: XArray) -> None:
        nbands = len(psit_nR.data)
        if nbands == 0:
            return
        xp = self.kin.xp
        if len(self.grad_v) == 0:
            grid = psit_nR.desc
            self.grad_v = [
                Gradient(grid._gd, v, n=3, dtype=grid.dtype, xp=xp)
                for v in range(3)]

        batch = min(16, nbands)
        tmp1_buf = psit_nR.desc.empty(batch, xp=xp)
        tmp2_buf = psit_nR.desc.empty(batch, xp=xp)
        dedtaut_data = dedtaut_R.data
        for b0 in range(0, nbands, batch):
            b1 = min(b0 + batch, nbands)
            nb = b1 - b0
            psit_bR = psit_nR[b0:b1]
            out_bR = vt_nR[b0:b1]
            tmp1_bR = tmp1_buf[:nb]
            tmp2_bR = tmp2_buf[:nb]
            for grad in self.grad_v:
                grad(psit_bR, tmp1_bR)
                tmp1_bR.data *= dedtaut_data
                grad(tmp1_bR, tmp2_bR)
                tmp2_bR.data *= 0.5
                out_bR.data -= tmp2_bR.data

    def create_preconditioner(self, blocksize, xp=np, fp32: bool = True):
        from gpaw.preconditioner import Preconditioner as PC
        pc = PC(self._gd, self.kin, self.grid.dtype, blocksize, xp=xp,
                fp32=fp32)

        def apply(psit, residuals, out, ekin_n=None):
            pc(residuals.data, out=out.data, phases=psit.desc.phase_factor_cd)

        return apply

    def calculate_kinetic_energy(self, wfs, skip_sum=False):
        e_kin = 0.0
        mask = np.abs(wfs.myocc_n) > 1.0e-10
        if mask.any():
            xp = wfs.xp
            desc = wfs.psit_nX.desc
            f_occ = wfs.myocc_n[mask]
            idx = np.flatnonzero(mask)
            if idx[-1] - idx[0] + 1 == len(idx):
                psit_occ = wfs.psit_nX[int(idx[0]):int(idx[-1]) + 1]
            else:
                if hasattr(desc, 'from_data'):
                    psit_occ = desc.from_data(
                        wfs.psit_nX.data[xp.asarray(idx)])
                else:
                    psit_occ = wfs.psit_nX[xp.asarray(idx)]
            nocc = len(f_occ)
            batch = min(16, nocc)
            kin_buf = desc.empty(batch, xp=xp)
            for b0 in range(0, nocc, batch):
                b1 = min(b0 + batch, nocc)
                nb = b1 - b0
                kin_b = kin_buf[:nb]
                psit_b = psit_occ[b0:b1]
                self.kin(psit_b, kin_b)
                p2d = psit_b.data.reshape((nb, -1))
                k2d = kin_b.data.reshape((nb, -1))
                if hasattr(xp, 'sum') and hasattr(xp, 'einsum'):
                    if np.issubdtype(p2d.dtype, np.complexfloating):
                        e_b = xp.sum(p2d.conj() * k2d, axis=1).real
                    else:
                        e_b = xp.sum(p2d * k2d, axis=1)
                    e_kin += float(
                        xp.asarray(f_occ[b0:b1], dtype=e_b.dtype) @ e_b)
                else:
                    for f, p, k in zip(f_occ[b0:b1], p2d, k2d):
                        e_kin += float(f) * float(xp.vdot(p, k).real)
            e_kin *= desc.dv
        if not skip_sum:
            e_kin = wfs.psit_nX.desc.comm.sum_scalar(e_kin)
            e_kin = wfs.band_comm.sum_scalar(e_kin)
        return e_kin * wfs.spin_degeneracy


class FDKickHamiltonian(FDHamiltonian):

    def __init__(self,
                 grid,
                 ext: ExternalPotential,
                 ibzwfs: PWFDIBZWaveFunctions,
                 pot_calc: FDPotentialCalculator,
                 layout: AtomArraysLayout,
                 **kwargs):
        """ Factory class for creating a Hamiltonian-like object
        representing a potential kick """
        self.vext_R = grid.empty()
        if not isinstance(ext, ConstantElectricField):
            raise NotImplementedError

        r_Rv = grid.xyz()
        # This is a shifted grid, compared to ext.calculate_potential
        self.vext_R.data[:] = np.einsum('xyzv,v->xyz', r_Rv, ext.field_v)
        wfs = ibzwfs._wfs_u[0]
        positions_av = wfs.relpos_ac @ grid.cell_cv
        potential_a = positions_av @ ext.field_v

        # calculate coefficient
        # ---------------------
        #
        # coeffs_ni =
        #   P_nj * c0 * 1_ij
        #   + P_nj * cx * x_ij
        #
        # where (see spherical_harmonics.py)
        #
        #   1_ij = sqrt(4pi) Delta_0ij
        #   y_ij = sqrt(4pi/3) Delta_1ij
        #   z_ij = sqrt(4pi/3) Delta_2ij
        #   x_ij = sqrt(4pi/3) Delta_3ij
        # ...

        #   1_ij = sqrt(4pi) Delta_0ij
        #   y_ij = sqrt(4pi/3) Delta_1ij
        #   z_ij = sqrt(4pi/3) Delta_2ij
        #   x_ij = sqrt(4pi/3) Delta_3ij

        # coefficients
        # coefs_ni = sum_j ( <phi_i| f(x,y,z) | phi_j>
        #                    - <phit_i| f(x,y,z) | phit_j> ) P_nj

        assert wfs.nspins == 1
        self.dH_asii = layout.empty(wfs.nspins)
        for a, c0 in enumerate(potential_a):
            Delta_iiL = wfs.setups[a].Delta_iiL
            coef_ii = np.sqrt(4 * np.pi) * c0 * Delta_iiL[..., 0]
            coef_ii += np.sqrt(4 * np.pi / 3) \
                * ext.field_v[0] * Delta_iiL[..., 3]  # x
            coef_ii += np.sqrt(4 * np.pi / 3) \
                * ext.field_v[1] * Delta_iiL[..., 1]  # y
            coef_ii += np.sqrt(4 * np.pi / 3) \
                * ext.field_v[2] * Delta_iiL[..., 2]  # z
            self.dH_asii[a][0] = coef_ii

    def dH(self, P_ani, out_ani, spin):
        assert spin == 0
        assert len(P_ani.dims) == 1, 'only collinear wave functions'

        P_ani.block_diag_multiply(self.dH_asii, out_ani, spin)

    def apply_local_potential(self,
                              vt_R: UGArray,
                              psit_nR: XArray,
                              out: XArray) -> None:
        assert isinstance(psit_nR, UGArray)
        assert isinstance(out, UGArray)
        # The supplied potential is ignored.
        # We are kicking with the potential stored by the init
        for p, o in zips(psit_nR.data, out.data):
            o += p * self.vext_R.data
