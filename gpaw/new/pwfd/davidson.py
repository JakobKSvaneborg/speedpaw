from __future__ import annotations

from functools import partial

import numpy as np

from gpaw import debug
from gpaw.core.matrix import Matrix
from gpaw.gpu import as_np
from gpaw.new import prod, tracectx
from gpaw.new.pwfd.eigensolver import PWFDEigensolver, calculate_residuals
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.typing import Array2D


class Davidson(PWFDEigensolver):
    def __init__(self,
                 nbands: int,
                 wf_grid,
                 band_comm,
                 domain_band_comm,
                 hamiltonian,
                 convergence,
                 niter=2,
                 scalapack_parameters: tuple[int, int, int] | None = None,
                 max_buffer_mem: int = 200 * 1024**2):
        super().__init__(
            hamiltonian=hamiltonian,
            convergence=convergence,
            nbands=nbands,
            domain_band_comm=domain_band_comm,
            max_buffer_mem=max_buffer_mem,
            scalapack_parameters=scalapack_parameters)
        self.niter = niter
        self.H_NN: Matrix
        self.S_NN: Matrix
        self.M_nn: Matrix

    def __str__(self):
        return super().__str__() + f'niter={self.niter}\n'

    def _initialize(self, ibzwfs: PWFDIBZWaveFunctions):
        super()._initialize(ibzwfs)
        wfs = ibzwfs._wfs_u[0]
        b = wfs.psit_nX.mydims[0]
        dtype_size = wfs.psit_nX.data.dtype.itemsize
        band_bytes = float(b) * max(1, prod(ibzwfs.get_max_shape())) * dtype_size
        band_bytes = int(ibzwfs.comm.max_scalar(float(band_bytes)))
        self.maintain_hp = (
            wfs.xp is not np and
            self.niter > 1 and
            (self.max_buffer_mem is None or
             2 * band_bytes <= self.max_buffer_mem))
        self._allocate_work_arrays(
            ibzwfs, shape=(3 if self.maintain_hp else 1,))
        self._allocate_buffer_arrays(ibzwfs, shape=(1,))

        band_comm = ibzwfs.band_comm

        B = ibzwfs.nbands
        xp = ibzwfs.xp
        dtype = ibzwfs.dtype

        # H and S have everything on rank-0 of domain-band comm:
        self.H_NN = Matrix(2 * B, 2 * B, dtype=dtype, xp=xp,
                           dist=(self.domain_band_comm,
                                 -1, 1,
                                 2 * B, 2 * B))
        self.S_NN = self.H_NN.new()

        self.M_nn = Matrix(B, B, dtype=dtype,
                           dist=(band_comm, band_comm.size),
                           xp=xp)
        self.M2_nn = self.M_nn.new()
        self.M0_nn = self.M_nn.new(dist=(band_comm, 1, 1))
        self._cached_layout = None
        self._cached_P_dims = None
        self._P2_ani = None
        self._P3_ani = None

    def iterate1(self,
                 wfs: PWFDWaveFunctions,
                 Ht, potential,
                 dS_aii, weight_n):
        H_NN = self.H_NN
        S_NN = self.S_NN
        M_nn = self.M_nn
        M2_nn = self.M2_nn
        dH = partial(potential.deltaH, spin=wfs.spin)

        xp = M_nn.xp

        psit_nX = wfs.psit_nX
        B = psit_nX.dims[0]  # number of bands
        eig_n = xp.empty(B)
        b = psit_nX.mydims[0]

        psit2_nX = psit_nX.new(data=self.work_arrays[0, :b])
        if self.maintain_hp:
            Hpsit_nX = psit_nX.new(data=self.work_arrays[1, :b])
            Hpsit2_nX = psit_nX.new(data=self.work_arrays[2, :b])
        else:
            Hpsit_nX = None
            Hpsit2_nX = None
        data_buffer = self.data_buffers[0]
        wfs.subspace_diagonalize(
            Ht, dH,
            psit2_nX=psit2_nX,
            data_buffer=data_buffer,
            scalapack_parameters=self.scalapack_parameters)
        if self.maintain_hp:
            Hpsit_nX.data[:] = psit2_nX.data

        P_ani = wfs.P_ani
        if (self._cached_layout != P_ani.layout or
                self._cached_P_dims != P_ani.dims):
            self._P2_ani = P_ani.new()
            self._P3_ani = P_ani.new()
            self._cached_layout = P_ani.layout
            self._cached_P_dims = P_ani.dims
        P2_ani = self._P2_ani
        P3_ani = self._P3_ani

        domain_comm = psit_nX.desc.comm
        band_comm = psit_nX.comm
        is_domain_band_master = domain_comm.rank == 0 and band_comm.rank == 0

        M0_nn = self.M0_nn

        if domain_comm.rank == 0:
            eig_n[:] = xp.asarray(wfs.eig_n)

        me_buffer_mX = psit_nX.create_work_buffer(data_buffer)

        def me(a, b, function=None):
            """Matrix elements"""
            return a.matrix_elements(b,
                                     domain_sum=False,
                                     out=M_nn,
                                     function=function,
                                     cc=True)

        calculate_residuals(wfs.psit_nX,
                            psit2_nX,
                            wfs.pt_aiX,
                            wfs.P_ani,
                            wfs.myeig_n,
                            dH, dS_aii, P2_ani, P3_ani)

        def copy(C_nn: Array2D, M_nn: Matrix) -> None:
            domain_comm.sum(M_nn.data, 0)
            if domain_comm.rank == 0:
                M_nn.redist(M0_nn)
                if band_comm.rank == 0:
                    C_nn[:] = M0_nn.data

        for i in range(self.niter):
            if i == self.niter - 1:  # last iteration
                # Calculate error before we destroy residuals:
                if weight_n is None:
                    error = np.inf
                else:
                    error = (weight_n @ as_np(psit2_nX.norm2())).sum()

            sliced_preconditioner(psit_nX, psit2_nX,
                                  buffer=me_buffer_mX,
                                  precon=self.preconditioner)

            # Calculate projections
            wfs.pt_aiX.integrate(psit2_nX, out=P2_ani)

            # Sliced matrix elements with hamiltonian. See
            # sliced_matrix_elements docstring.
            sliced_matrix_elements(psit_nX, psit2_nX,
                                   buffer_mX=me_buffer_mX,
                                   Ht=Ht,
                                   M1_nn=M_nn,
                                   M2_nn=M2_nn,
                                   Hpsit2_nX=(Hpsit2_nX
                                              if i < self.niter - 1
                                              else None))

            # <psi2 | H | psi2>
            dH(P2_ani, out_ani=P3_ani)
            P2_ani.matrix.multiply(P3_ani, opb='C', symmetric=True, beta=1,
                                   out=M2_nn)
            copy(H_NN.data[B:, B:], M2_nn)

            # <psi2 | H | psi>
            P3_ani.matrix.multiply(P_ani, opb='C', beta=1.0, out=M_nn)
            copy(H_NN.data[B:, :B], M_nn)

            # <psi2 | S | psi2>
            me(psit2_nX, psit2_nX)
            P2_ani.block_diag_multiply(dS_aii, out_ani=P3_ani)
            P2_ani.matrix.multiply(P3_ani, opb='C', symmetric=True, beta=1,
                                   out=M_nn)
            copy(S_NN.data[B:, B:], M_nn)

            # <psi2 | S | psi>
            me(psit2_nX, psit_nX)
            P3_ani.matrix.multiply(P_ani, opb='C', beta=1.0, out=M_nn)
            copy(S_NN.data[B:, :B], M_nn)

            if is_domain_band_master:
                H_NN.data[:B, :B] = xp.diag(eig_n)
                S_NN.data[:B, :B] = xp.eye(B)
            # This may convert eigenvalues from single to double:
            eig_n[:] = H_NN.eigh(S_NN,
                                 limit=B,
                                 scalapack=self.scalapack_parameters)
            wfs.eig_n = as_np(eig_n)
            if is_domain_band_master:
                M0_nn.data[:] = H_NN.data[:B, :B]
                M0_nn.complex_conjugate()
            M0_nn.redist(M_nn)
            domain_comm.broadcast(M_nn.data, 0)

            with tracectx('Rotate Psi'):
                M_nn.multiply(psit_nX, out=psit_nX,
                              data_buffer=data_buffer)
                M_nn.multiply(P_ani, out=P3_ani)
                if self.maintain_hp and i < self.niter - 1:
                    M_nn.multiply(Hpsit_nX, out=Hpsit_nX,
                                  data_buffer=data_buffer)

                if domain_comm.rank == 0:
                    if band_comm.rank == 0:
                        M0_nn.data[:] = H_NN.data[:B, B:]
                        M0_nn.complex_conjugate()
                    M0_nn.redist(M_nn)
                domain_comm.broadcast(M_nn.data, 0)

                M_nn.multiply(psit2_nX, beta=1.0, out=psit_nX)
                M_nn.multiply(P2_ani, beta=1.0, out=P3_ani)
                if self.maintain_hp and i < self.niter - 1:
                    M_nn.multiply(Hpsit2_nX, beta=1.0, out=Hpsit_nX)
                P_ani, P3_ani = P3_ani, P_ani
                wfs._P_ani = P_ani
                self._P3_ani = P3_ani

            if i < self.niter - 1:
                if self.maintain_hp:
                    psit2_nX.data[:] = Hpsit_nX.data
                else:
                    Ht(psit_nX, out=psit2_nX)
                calculate_residuals(
                    wfs.psit_nX,
                    psit2_nX,
                    wfs.pt_aiX, wfs.P_ani, wfs.myeig_n,
                    dH, dS_aii, P2_ani, P3_ani)

        if debug:
            psit_nX.sanity_check()

        return error


def sliced_preconditioner(psit_nX, psit2_nX, buffer, precon):
    # Sliced recursive preconditioning
    buffer_size = buffer.data.shape[0]
    mybands = psit_nX.data.shape[0]
    if not mybands == 0:
        for i_local in range(0, mybands, buffer_size):
            buffer_view = buffer[:mybands - i_local]
            precon(
                psit_nX[i_local:i_local + buffer_size],
                psit2_nX[i_local:i_local + buffer_size],
                out=buffer_view)
            psit2_nX.data[i_local:i_local + buffer_size] \
                = buffer_view.data[:]


def sliced_matrix_elements(psit1_nX, psit2_nX, buffer_mX, Ht, M1_nn, M2_nn,
                           Hpsit2_nX=None):
    """Method for calculating matrix elements in a sliced manner.

    <psi2 | H | psi2> -> M2_nn
    <psi2 | H | psi1> -> M1_nn

    This function uses less memory than, but is otherwise identical to:
    psit3_nX = psit2_nX.new()
    psit2_nX.matrix_elements(psit2_nX,
                             out=M2_nn,
                             domain_sum=False,
                             function=partial(Ht, out=psit3_nX),
                             cc=True)
    psit3_nX.matrix_elements(psit1_nX,
                             out=M_nn,
                             domain_sum=False,
                             cc=True)
    """
    comm = psit1_nX.comm
    b = psit1_nX.data.shape[0]
    blocksize = buffer_mX.data.shape[0]
    blocksize_world = comm.sum_scalar(blocksize)
    totalbands = comm.sum_scalar(b)
    for i1, N1 in enumerate(
            range(0, totalbands, blocksize_world)):
        n1 = i1 * blocksize
        n2 = n1 + blocksize
        if n2 > b:
            n2 = b

        world_N = min(blocksize_world,
                      totalbands - N1)

        buffer_view_aX = buffer_mX.new(
            data=buffer_mX.data[:n2 - n1],
            dims=(world_N,) + buffer_mX.dims[1:])
        Ht(psit2_nX[n1:n2], out=buffer_view_aX)
        if Hpsit2_nX is not None:
            Hpsit2_nX.data[n1:n2] = buffer_view_aX.data

        out1 = Matrix(
            M=world_N,
            N=M1_nn.shape[1],
            data=M1_nn.data[n1:n2, :],
            dist=(comm, -1, 1),
            xp=M1_nn.xp)
        out2 = Matrix(
            M=world_N,
            N=M2_nn.shape[1],
            data=M2_nn.data[n1:n2, :],
            dist=(comm, -1, 1),
            xp=M2_nn.xp)
        buffer_view_aX.matrix_elements(psit1_nX,
                                       out=out1,
                                       symmetric=False,
                                       domain_sum=False,
                                       cc=True)
        buffer_view_aX.matrix_elements(psit2_nX,
                                       out=out2,
                                       symmetric=(comm.size == 1 and
                                                  n1 == 0 and n2 == b),
                                       domain_sum=False,
                                       cc=True)
