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
_GPU_FD_MGGA_SUB_KERNELS: dict[tuple, object] = {}


def _get_gpu_fd_vt_kernel(xp, p_dtype, vt_dtype):
    key = (xp, p_dtype, vt_dtype)
    kernel = _GPU_FD_VT_KERNELS.get(key)
    if kernel is None:
        if p_dtype == np.complex128:
            ptype = 'double2'
            stype = 'double'
            is_cplx = True
        elif p_dtype == np.complex64:
            ptype = 'float2'
            stype = 'float'
            is_cplx = True
        elif p_dtype == np.float32:
            ptype = 'float'
            stype = 'float'
            is_cplx = False
        else:
            ptype = 'double'
            stype = 'double'
            is_cplx = False
        vtype = 'float' if vt_dtype == np.float32 else 'double'
        if is_cplx:
            body = """
                for (int b = 0; b < nb; ++b) {
                    long long idx = (long long)b * nxyz + r;
                    p_t pv = p[idx];
                    p_t ov = out[idx];
                    ov.x += pv.x * v;
                    ov.y += pv.y * v;
                    out[idx] = ov;
                }
            """.replace('p_t', ptype)
        else:
            body = """
                for (int b = 0; b < nb; ++b) {
                    long long idx = (long long)b * nxyz + r;
                    out[idx] += p[idx] * v;
                }
            """
        kernel = xp.RawKernel(
            f"""
            extern "C" __global__
            void gpaw_fd_add_vt(
                    const {ptype}* __restrict__ p,
                    const {vtype}* __restrict__ vt,
                    {ptype}* __restrict__ out,
                    int nb, long long nxyz) {{
                long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                if (r >= nxyz) return;
                {stype} v = ({stype})vt[r];
                {body}
            }}
            """,
            'gpaw_fd_add_vt',
        )
        _GPU_FD_VT_KERNELS[key] = kernel
    return kernel


def _get_gpu_fd_mgga_sub_kernel(xp, dtype):
    key = (xp, dtype)
    kernel = _GPU_FD_MGGA_SUB_KERNELS.get(key)
    if kernel is None:
        if dtype == np.complex128:
            ctype = 'complex128'
        elif dtype == np.complex64:
            ctype = 'complex64'
        elif dtype == np.float32:
            ctype = 'float32'
        else:
            ctype = 'float64'
        kernel = xp.ElementwiseKernel(
            f'{ctype} t',
            f'{ctype} out',
            'out -= 0.5 * t;',
            f'gpaw_fd_mgga_sub_{ctype}',
        )
        _GPU_FD_MGGA_SUB_KERNELS[key] = kernel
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
        xp = self.kin.xp
        can_c_op = (
            hasattr(self.kin, 'operator')
            and (xp is np or cupy_is_fake)
            and psit_data.ndim in (3, 4)
            and psit_data.dtype == self.kin.dtype
            and psit_data.dtype in (np.float64, np.complex128)
            and out_data.dtype == psit_data.dtype
            and psit_data.shape == out_data.shape
            and vt_data.shape == tuple(self._gd.n_c)
            and psit_data.shape[-3:] == vt_data.shape
            and vt_data.dtype == np.float64)
        if can_c_op:
            p_np = psit_data if xp is np else psit_data._data
            o_np = out_data if xp is np else out_data._data
            v_np = vt_data if xp is np else vt_data._data
            if (p_np.flags.c_contiguous and o_np.flags.c_contiguous
                    and v_np.flags.c_contiguous):
                self.kin.operator.apply(
                    p_np, o_np, psit_nR.desc.phase_factor_cd, v_np)
                return
        can_gpu_op = (
            hasattr(self.kin, 'operator')
            and xp is not np
            and not cupy_is_fake
            and psit_data.ndim in (3, 4)
            and psit_data.dtype == self.kin.dtype
            and psit_data.dtype in (np.float64, np.complex128)
            and out_data.dtype == psit_data.dtype
            and psit_data.shape == out_data.shape
            and vt_data.shape == tuple(self._gd.n_c)
            and psit_data.shape[-3:] == vt_data.shape
            and vt_data.dtype == np.float64
            and psit_data.flags.c_contiguous
            and out_data.flags.c_contiguous
            and vt_data.flags.c_contiguous)
        if can_gpu_op:
            cuda = getattr(xp, 'cuda', None)
            stream_ptr = (int(cuda.get_current_stream().ptr)
                          if cuda is not None else 0)
            self.kin.operator.apply_gpu(
                psit_data.data.ptr, out_data.data.ptr,
                psit_data.shape, psit_data.dtype,
                psit_nR.desc.phase_factor_cd, vt_data.data.ptr, stream_ptr)
            return
        if out_data.dtype != psit_data.dtype:
            if np.iscomplexobj(psit_data) != np.iscomplexobj(out_data):
                raise TypeError(
                    f'Destination dtype {out_data.dtype} must match '
                    f'psit dtype {psit_data.dtype}')
            stage_out = psit_nR.new()
            self.kin(psit_nR, stage_out)
            stage_data = stage_out.data
            if psit_data.shape[-3:] == vt_data.shape:
                stage_data += psit_data * vt_data
            else:
                for p, o in zips(psit_data, stage_data):
                    o += p * vt_data
            out_data[:] = stage_data
            return
        self.kin(psit_nR, out)
        if (xp is not np and not cupy_is_fake
                and hasattr(xp, 'RawKernel')
                and psit_data.flags.c_contiguous
                and out_data.flags.c_contiguous
                and vt_data.flags.c_contiguous
                and psit_data.shape == out_data.shape
                and out_data.dtype == psit_data.dtype
                and psit_data.shape[-3:] == vt_data.shape
                and vt_data.size > 0
                and psit_data.dtype in (
                    np.float32, np.float64, np.complex64, np.complex128)
                and vt_data.dtype in (np.float32, np.float64)):
            kernel = _get_gpu_fd_vt_kernel(
                xp, psit_data.dtype, vt_data.dtype)
            nxyz = int(vt_data.size)
            nb = int(psit_data.size // nxyz)
            threads = 256
            blocks = (nxyz + threads - 1) // threads
            kernel((blocks,), (threads,),
                   (psit_data, vt_data, out_data, nb, nxyz))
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
        sub_kernel = (
            _get_gpu_fd_mgga_sub_kernel(xp, vt_nR.data.dtype)
            if (xp is not np and not cupy_is_fake
                and hasattr(xp, 'ElementwiseKernel')
                and vt_nR.data.flags.c_contiguous
                and tmp2_buf.data.flags.c_contiguous)
            else None)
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
                if sub_kernel is not None:
                    sub_kernel(tmp2_bR.data, out_bR.data)
                else:
                    tmp2_bR.data *= 0.5
                    out_bR.data -= tmp2_bR.data

    def create_preconditioner(
            self, blocksize, xp=np, fp32: bool | None = None):
        from gpaw.preconditioner import Preconditioner as PC
        if fp32 is None:
            if xp is np:
                fp32 = True
            else:
                local_bytes = (max(1, int(blocksize))
                               * int(np.prod(self._gd.n_c))
                               * np.dtype(self.grid.dtype).itemsize)
                if self._gd.comm.size > 1:
                    local_bytes = int(self._gd.comm.max_scalar(local_bytes))
                fp32 = local_bytes >= 32 * 1024 * 1024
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
                if hasattr(xp, 'einsum'):
                    if p2d.flags.c_contiguous and k2d.flags.c_contiguous:
                        if np.issubdtype(p2d.dtype, np.complexfloating):
                            fdt = (np.float32 if p2d.dtype == np.complex64
                                   else np.float64)
                            e_b = xp.einsum('nr, nr -> n',
                                            p2d.view(fdt), k2d.view(fdt))
                        else:
                            e_b = xp.einsum('nr, nr -> n', p2d, k2d)
                    elif np.issubdtype(p2d.dtype, np.complexfloating):
                        e_b = (p2d.conj() * k2d).sum(axis=1).real
                    else:
                        e_b = (p2d * k2d).sum(axis=1)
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
