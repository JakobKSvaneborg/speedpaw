from __future__ import annotations

from functools import partial

import numpy as np

from gpaw.core.plane_waves import PWArray
from gpaw.gpu import as_np
from gpaw.new.fd.hamiltonian import FDHamiltonian
from gpaw.new.pwfd.eigensolver import PWFDEigensolver, calculate_residuals
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.utilities import as_real_dtype


def _batch_real_inner_products(pairs, xp):
    """Compute Re(<A_b | B_b>) for a list of (A_nX, B_nX) pairs in one
    fused FP64 domain-communicator reduction (zero GPU scalar syncs)."""
    n_pairs = len(pairs)
    first = pairs[0][0]
    B = first.data.shape[0]
    domain_comm = first.desc.comm
    res = xp.empty((n_pairs, B), dtype=np.float64)
    if B == 0:
        if domain_comm.size > 1:
            domain_comm.sum(res)
        return res

    is_pw = isinstance(first, PWArray)
    is_pw_real = is_pw and (first.desc.dtype == first.real_dtype)
    dv = float(first.dv)

    for idx, (A_nX, B_nX) in enumerate(pairs):
        a = A_nX.data.reshape((B, -1))
        b = B_nX.data.reshape((B, -1))
        ncols = a.shape[1]
        if ncols == 0:
            res[idx] = 0.0
            continue
        if np.issubdtype(a.dtype, np.complexfloating):
            rdt = as_real_dtype(a.dtype)
            if a.flags.c_contiguous and b.flags.c_contiguous:
                a_r = a.view(rdt)
                b_r = b.view(rdt)
                if rdt == np.float64:
                    dot = xp.einsum('ng,ng->n', a_r, b_r)
                else:
                    dot = xp.einsum('ng,ng->n',
                                    a_r.astype(np.float64),
                                    b_r.astype(np.float64))
            else:
                dot = (a.real.astype(np.float64) *
                       b.real.astype(np.float64) +
                       a.imag.astype(np.float64) *
                       b.imag.astype(np.float64)).sum(axis=1)
        else:
            if a.dtype == np.float64 and b.dtype == np.float64:
                dot = xp.einsum('ng,ng->n', a, b)
            else:
                dot = xp.einsum('ng,ng->n',
                                a.astype(np.float64),
                                b.astype(np.float64))

        if is_pw_real:
            dot = dot * 2.0
            if domain_comm.rank == 0:
                dot -= (a[:, 0].real.astype(np.float64) *
                        b[:, 0].real.astype(np.float64))
        res[idx] = dot * dv

    if domain_comm.size > 1:
        domain_comm.sum(res)
    return res


class RMMDIIS(PWFDEigensolver):
    def __init__(self,
                 nbands: int,
                 wf_grid,
                 band_comm,
                 hamiltonian,
                 convergence,
                 domain_band_comm,
                 niter: int = 1,
                 diis_steps: int = 1,
                 trial_step: float | None = None,
                 scalapack_parameters=None,
                 max_buffer_mem: int = 200 * 1024 ** 2):
        """RMM-DIIS eigensolver.

        Solution steps are:

        * Subspace diagonalization
        * Calculation of residuals
        * Improvement of wave functions:  psi' = psi + lambda PR + lambda PR'
        * Orthonormalization

        Parameters
        ==========
        trial_step:
            Step length for final step.  Use None for using the previously
            optimized step lengths.
        """

        super().__init__(
            hamiltonian=hamiltonian,
            convergence=convergence,
            max_buffer_mem=max_buffer_mem,
            nbands=nbands,
            scalapack_parameters=scalapack_parameters,
            domain_band_comm=domain_band_comm)
        self.trial_step = trial_step
        self.niter = niter
        self.diis_steps = diis_steps
        self.babysit_fd = isinstance(hamiltonian, FDHamiltonian)

    def _initialize(self, ibzwfs):
        super()._initialize(ibzwfs)
        self._allocate_work_arrays(ibzwfs, shape=(1,))
        self._allocate_buffer_arrays(ibzwfs, shape=(2, self.diis_steps))

    def iterate1(self,
                 wfs: PWFDWaveFunctions,
                 Ht, potential,
                 dS_aii, weight_n):
        """Do one step ...

        See here:

            https://gpaw.readthedocs.io/documentation/rmm-diis.html
        """

        dH = partial(potential.deltaH, spin=wfs.spin)
        psit_nX = wfs.psit_nX
        mynbands = psit_nX.mydims[0]

        residual_nX = psit_nX.new(data=self.work_arrays[0, :mynbands])

        P_ani = wfs.P_ani
        work1_ani = P_ani.new()
        work2_ani = P_ani.new()
        work_nX = psit_nX.create_work_buffer(self.data_buffers[0, 0])
        blocksize = work_nX.data.shape[0]
        P0_ani = P_ani.layout.empty(blocksize)
        P1_ani = P_ani.layout.empty(blocksize)
        P2_ani = P_ani.layout.empty(blocksize)

        linear_ht = self._is_linear_ht(Ht)
        for iteration in range(self.niter):
            wfs.subspace_diagonalize(Ht, dH,
                                     psit2_nX=residual_nX,
                                     data_buffer=self.data_buffers[0, 0],
                                     linear_ht=linear_ht)
            calculate_residuals(wfs.psit_nX, residual_nX, wfs.pt_aiX,
                                wfs.P_ani, wfs.myeig_n,
                                dH, dS_aii, work1_ani, work2_ani)

            if weight_n is None:
                error = np.inf
            else:
                error = weight_n @ as_np(residual_nX.norm2())

            comm = psit_nX.comm
            blocksize_world = comm.sum_scalar(blocksize)
            totalbands = comm.sum_scalar(mynbands)
            for i1, N1 in enumerate(
                    range(0, totalbands, blocksize_world)):
                n1 = i1 * blocksize
                n2 = min(n1 + blocksize, mynbands)
                sP_ani = P0_ani[:, :n2 - n1]
                sP1_ani = P1_ani[:, :n2 - n1]
                sP2_ani = P2_ani[:, :n2 - n1]
                self.block_step(
                    psit_nX[n1:n2],
                    residual_nX[n1:n2],
                    sP_ani, wfs.myeig_n[n1:n2], Ht, dH, dS_aii,
                    self.trial_step,
                    self.data_buffers,
                    sP1_ani, sP2_ani,
                    wfs.pt_aiX,
                    self.preconditioner)
            wfs._P_ani = None
            wfs.orthonormalized = False
        wfs.orthonormalize(residual_nX)
        return error

    def block_step(self,
                   psit_nX,
                   R_nX,
                   P_ani,
                   eig_n,
                   Ht,
                   dH,
                   dS_aii,
                   trial_step,
                   data_buffers,
                   P1_ani,
                   P2_ani,
                   pt_aiX,
                   preconditioner) -> None:
        """See here:

                https://gpaw.readthedocs.io/documentation/rmm-diis.html
        """
        xp = psit_nX.xp

        # RMM Part:
        PR_nX = psit_nX.create_work_buffer(self.data_buffers[0, 0])
        dR_nX = psit_nX.create_work_buffer(self.data_buffers[1, 0])

        ekin_n = preconditioner(psit_nX, R_nX, out=PR_nX)
        Ht(PR_nX, out=dR_nX)
        pt_aiX.integrate(PR_nX, out=P_ani)  # XXX: This is expensive
        calculate_residuals(PR_nX, dR_nX, pt_aiX, P_ani, eig_n,
                            dH, dS_aii, P1_ani, P2_ani)
        dots_2n = _batch_real_inner_products(
            [(dR_nX, R_nX), (dR_nX, dR_nX)], xp)
        a_n = -dots_2n[0]
        b_n = dots_2n[1]
        shape = (len(a_n),) + (1,) * (psit_nX.data.ndim - 1)
        lambda_n = (a_n / b_n).reshape(shape)

        # R1_nX = R0_nX + lambda_n * (H - S eps) * P * R0_nX
        dR_nX.data *= lambda_n
        dR_nX.data += R_nX.data
        # Psi1_nX = Psi0_nX + lambda_n * P * R0_nX
        PR_nX.data *= lambda_n
        PR_nX.data += psit_nX.data

        psits_mnX = [psit_nX, PR_nX]
        R_mnX = [R_nX, dR_nX]

        # DIIS Part (only relevant if diis_steps > 1):
        if self.diis_steps > 1:
            blocksize = psit_nX.data.shape[0]

            A_nmm = -xp.ones(
                (blocksize, self.diis_steps + 2, self.diis_steps + 2),
                dtype=float)
            b_nm = -xp.ones((blocksize, self.diis_steps + 2),
                            dtype=float)

            g0 = _batch_real_inner_products(
                [(R_mnX[0], R_mnX[0]),
                 (R_mnX[0], R_mnX[1]),
                 (R_mnX[1], R_mnX[1])], xp)
            A_nmm[:, 0, 0] = g0[0]
            A_nmm[:, 0, 1] = g0[1]
            A_nmm[:, 1, 0] = g0[1]
            A_nmm[:, 1, 1] = g0[2]

            for i in range(1, self.diis_steps + 1):
                # We are already on step 2
                if i < self.diis_steps:
                    # Create some buffers
                    psit_new_nX = psit_nX.create_work_buffer(
                        self.data_buffers[0, i])
                    R_new_nX = psit_nX.create_work_buffer(
                        self.data_buffers[1, i])
                else:
                    # Last step, overwrite original wave functions
                    psit_new_nX = psit_nX
                    R_new_nX = R_nX
                if i > 1:
                    # Avoid DIIS on the first step, since the matrix
                    # is singular.
                    gi = _batch_real_inner_products(
                        [(R_mnX[m], R_mnX[i]) for m in range(i + 1)], xp)
                    for m in range(i + 1):
                        A_nmm[:, m, i] = gi[m]
                        if m != i:
                            A_nmm[:, i, m] = gi[m]

                    A_nmm[:, i + 1, i + 1] = 0
                    b_nm[:, :i + 1] = 0
                    lambda_nm = xp.linalg.solve(
                        A_nmm[:, :i + 2, :i + 2],
                        b_nm[:, :i + 2, np.newaxis])[:, :i + 1, 0]

                    psit_new_nX.matrix.data[:] = \
                        lambda_nm[:, 0, None] * psits_mnX[0].matrix.data
                    R_new_nX.matrix.data[:] = \
                        lambda_nm[:, 0, None] * R_mnX[0].matrix.data

                    for m in range(1, i + 1):
                        psit_new_nX.matrix.data += \
                            lambda_nm[:, m, None] * psits_mnX[m].matrix.data
                        R_new_nX.matrix.data += \
                            lambda_nm[:, m, None] * R_mnX[m].matrix.data
                else:
                    # Special case for first DIIS step, which is
                    # numerically unstable:
                    psit_new_nX.data[:] = psits_mnX[-1].data
                    R_new_nX.data[:] = R_mnX[-1].data

                if i < self.diis_steps:
                    if self.babysit_fd:
                        # Gotta babysit FD mode, since in-place
                        # preconditioning is not supported for
                        # this mode.
                        PR_new_nX = R_new_nX.copy()
                    else:
                        PR_new_nX = R_new_nX
                    # Take the step!
                    preconditioner(psit_nX, R_new_nX,
                                   out=PR_new_nX, ekin_n=ekin_n)
                    psit_new_nX.data += PR_new_nX.data * lambda_n

                    # Get the next trial vector
                    Ht(psit_new_nX, out=R_new_nX)
                    pt_aiX.integrate(psit_new_nX, out=P_ani)  # XXX: Expensive
                    calculate_residuals(psit_new_nX, R_new_nX, pt_aiX,
                                        P_ani, eig_n, dH, dS_aii,
                                        P1_ani, P2_ani)
                R_mnX.append(R_new_nX)
                psits_mnX.append(psit_new_nX)
        else:
            psit_nX.data[:] = psits_mnX[-1].data

        # NUTS Part ("free" bonus diis step):
        preconditioner(psit_nX, R_mnX[-1], out=PR_nX, ekin_n=ekin_n)
        if trial_step is None:
            PR_nX.data *= lambda_n
        else:
            PR_nX.data *= trial_step
        psit_nX.data += PR_nX.data
