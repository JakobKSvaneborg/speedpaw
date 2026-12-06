from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import partial
from math import ceil, floor

import numpy as np

from gpaw.core.arrays import XArray
from gpaw.core.atom_centered_functions import AtomArrays
from gpaw.core.matrix import suggest_blocking
from gpaw.mpi import MPIComm, serial_comm
from gpaw.new import trace, zips
from gpaw.new.c import calculate_residuals_gpu
from gpaw.new.eigensolver import Eigensolver, calculate_weights
from gpaw.new.energies import DFTEnergies
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.pw.hamiltonian import PWHamiltonian, SpinorPWHamiltonian
from gpaw.new.pw.hybrids import PWHybridHamiltonian
from gpaw.utilities import as_real_dtype
from gpaw.utilities.blas import axpy, which_axpy


def slparams(nbands: int,
             comm: MPIComm,
             limit: int = 400) -> tuple[MPIComm, int, int, int]:
    """Decide on scalapack parameters."""
    if nbands < limit or comm.size <= 1:
        return serial_comm, 1, 1, 0
    # How much of comm should we use?
    # At least 30,000 numbers per core, approximately:
    ncores_est = nbands**2 / 30_000
    comm_root = int(comm.size**0.5)
    # Prefer a square BLACS grid so LibElpa (rows == columns and
    # rows * columns == comm.size) can activate when possible:
    if (comm_root * comm_root == comm.size and
            nbands >= 2 * comm_root and
            comm.size <= 4 * max(4.0, ncores_est)):
        ncores = comm.size
    elif ncores_est >= comm.size:
        ncores = comm.size
    else:
        root = max(2, int(round(ncores_est**0.5)))
        sq = root * root
        if sq <= comm.size:
            ncores = sq
        else:
            ncores = int(floor(ncores_est**0.5) * ceil(ncores_est**0.5))
            ncores = min(comm.size, max(1, ncores))
    return (comm, *suggest_blocking(nbands, ncores))


class PWFDEigensolver(Eigensolver):
    def __init__(self,
                 *,
                 hamiltonian,
                 convergence: dict,
                 nbands: int,
                 domain_band_comm,
                 blocksize: int = 10,
                 max_buffer_mem: int | None = 200 * 1024 ** 2,
                 scalapack_parameters: tuple[int, int, int] | None = None):
        self.converge_bands = convergence.get('bands', 'occupied')
        self.residual_target = convergence.get('eigenstates', 4e-8)
        self.blocksize = blocksize
        self.preconditioner: Callable
        self.preconditioner_factory = hamiltonian.create_preconditioner
        self.work_arrays: np.ndarray
        self.data_buffers: np.ndarray

        self.domain_band_comm = domain_band_comm

        self.linear_ht = (
            type(hamiltonian).apply_orbital_dependent is
            Hamiltonian.apply_orbital_dependent and
            bool(getattr(hamiltonian, 'band_local', True)))

        # Maximal memory to be used for the eigensolver
        # should be infinite if hamiltonian is not band-local (hybrids)
        self.max_buffer_mem = (
            max_buffer_mem if hamiltonian.band_local else None)

        if scalapack_parameters is None:
            self.scalapack_parameters = slparams(nbands, domain_band_comm)
        else:
            r, c, b = scalapack_parameters
            if b > nbands // max(r, c):
                warnings.warn(
                    f'{nbands}x{nbands} matrix on {r}x{c} grid with '
                    f'blocksize {b} is too small for ScaLapack.  '
                    'Using Lapack instead.')
                self.scalapack_parameters = (serial_comm, 1, 1, 0)
            else:
                slcomm = domain_band_comm
                assert r * c <= slcomm.size
                self.scalapack_parameters = (slcomm, r, c, b)

    def __str__(self):
        txt = f'{self.__class__.__name__}\n'
        txt += f'Converge bands: {self.converge_bands}\n'
        _, r, c, b = self.scalapack_parameters
        if r * c > 1:
            txt += f'Scalapack: {r}x{c} grid, blocksize={b}\n'
        return txt

    def _initialize(self, ibzwfs):
        # First time: allocate work-arrays
        self.preconditioner = self.preconditioner_factory(self.blocksize,
                                                          xp=ibzwfs.xp)

    def _allocate_buffer_arrays(self, ibzwfs, shape):
        G_max = max(1, np.prod(ibzwfs.get_max_shape()))
        b = max(wfs.n2 - wfs.n1 for wfs in ibzwfs)
        nbands = ibzwfs.nbands
        dtype_size = ibzwfs._wfs_u[0].psit_nX.data.dtype.itemsize
        domain_size = ibzwfs.domain_comm.size

        if self.max_buffer_mem is not None:
            # Buffer size needs to ensure that the number of bands
            # of the buffer is a multiple of domain_size.
            buffer_size_per_domain = max(self.max_buffer_mem,
                                         domain_size * G_max * dtype_size,
                                         nbands * dtype_size) \
                // (domain_size * G_max * dtype_size)
            buffer_size = min(buffer_size_per_domain * domain_size
                              * G_max * dtype_size,
                              b * G_max * dtype_size)
        else:
            buffer_size = max(b * G_max * dtype_size,
                              nbands * dtype_size)

        self.data_buffers = ibzwfs.xp.empty(shape + (buffer_size,),
                                            np.byte)

    def _allocate_work_arrays(self, ibzwfs, shape):
        b = max(wfs.n2 - wfs.n1 for wfs in ibzwfs)
        shape += (b,) + ibzwfs.get_max_shape()
        dtype = ibzwfs._wfs_u[0].psit_nX.data.dtype
        self.work_arrays = ibzwfs.xp.empty(shape, dtype)

    @trace
    def iterate(self,
                ibzwfs: IBZWaveFunctions,
                density,
                potential,
                hamiltonian: Hamiltonian,
                pot_calc,
                energies: DFTEnergies) -> tuple[float, float, DFTEnergies]:
        """Iterate on state given fixed hamiltonian.

        Returns
        -------
        float:
            Weighted error of residuals:::

                           ~
              R = (H - ε S)ψ
               n        n   n
        """

        if not hasattr(self, 'preconditioner'):
            self._initialize(ibzwfs)

        wfs = ibzwfs._wfs_u[0]
        dS_aii = wfs.setups.get_overlap_corrections(wfs.P_ani.layout.atomdist,
                                                    wfs.xp)

        if (not hamiltonian.band_local or
                type(hamiltonian).update_wave_functions is not
                Hamiltonian.update_wave_functions):
            ibzwfs.orthonormalize()
        # ibzwfs = kpad(ibzwfs)
        hamiltonian.update_wave_functions(ibzwfs)

        vt_sR = potential.vt_sR
        dedtaut_sR = potential.dedtaut_sR
        if isinstance(hamiltonian, (PWHamiltonian, SpinorPWHamiltonian)):
            if vt_sR.desc.comm.size > 1:
                vt_sR = vt_sR.gather(broadcast=True)
            if dedtaut_sR is not None and dedtaut_sR.desc.comm.size > 1:
                dedtaut_sR = dedtaut_sR.gather(broadcast=True)

        apply = partial(hamiltonian.apply,
                        vt_sR,
                        dedtaut_sR,
                        ibzwfs, density.D_asii)  # used by hybrids

        weight_un = calculate_weights(self.converge_bands, ibzwfs)

        if isinstance(hamiltonian, PWHybridHamiltonian):
            wfs_u = ibzwfs.zero_padded_iter()
        else:
            wfs_u = ibzwfs

        wfs_error = 0.0
        eig_error = 0.0
        # Loop over k-points:
        for u, wfs in enumerate(wfs_u):
            if u < len(weight_un):
                weight_n = weight_un[u]
            elif weight_n is not None:
                weight_n *= 0.0
            Ht = partial(apply, spin=wfs.spin)
            temp_wfs_error, temp_eig_error = \
                self.iterate_kpt(wfs, weight_n, self.iterate1,
                                 Ht=Ht, potential=potential,
                                 dS_aii=dS_aii)
            wfs_error += wfs.weight * temp_wfs_error
            if eig_error < temp_eig_error:
                eig_error = temp_eig_error

        if ibzwfs.kpt_band_comm.size > 1:
            wfs_error = ibzwfs.kpt_band_comm.sum_scalar(
                float(wfs_error)) * ibzwfs.spin_degeneracy
            eig_error = ibzwfs.kpt_band_comm.max_scalar(eig_error)
        else:
            wfs_error = float(wfs_error) * ibzwfs.spin_degeneracy

        return eig_error, wfs_error, energies

    def _is_linear_ht(self, Ht) -> bool:
        """Return True iff Ht wraps a linear, band-local Hamiltonian.apply."""
        if not self.linear_ht:
            return False
        fn = Ht
        while isinstance(fn, partial):
            fn = fn.func
        ham = getattr(fn, '__self__', None)
        if ham is not None and hasattr(ham, 'apply_orbital_dependent'):
            return (
                type(ham).apply_orbital_dependent is
                Hamiltonian.apply_orbital_dependent and
                bool(getattr(ham, 'band_local', True)))
        return False

    def iterate1(self, wfs, Ht, dH, dS_aii, weight_n):
        raise NotImplementedError


@trace
def calculate_residuals(psit_nX,
                        residual_nX: XArray,
                        pt_aiX,
                        P_ani,
                        eig_n,
                        dH: Callable[[AtomArrays, AtomArrays], AtomArrays],
                        dS_aii: AtomArrays,
                        P1_ani: AtomArrays,
                        P2_ani: AtomArrays) -> None:
    """Complete the calculation of resuduals.

    Starting from residual_nX having the values:::

       ^   ~  ~
      (T + v) ψ
               n

    add the following:::

      --   a       a   ~a ~   ~a    ~
      > (ΔH  - ε ΔS  )<p |ψ > p - ε ψ .
      --   ij   n  ij   j  n   i     n
      ij

    (P1_ani and P2_ani are work buffers).
    """
    xp = residual_nX.xp
    if xp is np:
        r_data = residual_nX.data
        p_data = psit_nX.data
        nb = len(eig_n)
        if (nb > 0 and r_data.size > 0 and
                r_data.flags.c_contiguous and p_data.flags.c_contiguous and
                r_data.dtype == p_data.dtype and
                r_data.dtype.type in which_axpy):
            axpy_fn = which_axpy[r_data.dtype.type]
            r2d = r_data.reshape(nb, -1)
            p2d = p_data.reshape(nb, -1)
            for idx in range(nb):
                axpy_fn(p2d[idx], r2d[idx], a=-float(eig_n[idx]))
        else:
            for r, e, p in zips(r_data, eig_n, p_data):
                axpy(-e, p, r)
    else:
        eig_n = xp.asarray(eig_n, dtype=as_real_dtype(residual_nX.data.dtype))
        calculate_residuals_gpu(residual_nX.data, eig_n, psit_nX.data)

    dH(P_ani, P1_ani)
    P_ani.block_diag_multiply(dS_aii, out_ani=P2_ani)

    if P2_ani.data.size > 0:
        P2_ani.matrix.data *= eig_n[:, np.newaxis]
        P1_ani.data -= P2_ani.data
    pt_aiX.add_to(residual_nX, P1_ani)
