import os
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property
from time import ctime, time

import numpy as np
from ase.dft import monkhorst_pack
from ase.units import Bohr, Hartree
from scipy.linalg import eigh, eigh_tridiagonal

import gpaw.cgpaw as cgpaw
from gpaw.blacs import BlacsDescriptor, BlacsGrid, Redistributor
from gpaw.mpi import normalize_communicator, serial_comm
from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.response import ResponseContext
from gpaw.response.chi0 import Chi0Calculator, get_frequency_descriptor
from gpaw.response.context import timer
from gpaw.response.coulomb_kernels import CoulombKernel
from gpaw.response.df import Chi0DysonEquations, write_response_function
from gpaw.response.frequencies import FrequencyDescriptor
from gpaw.response.groundstate import CellDescriptor
from gpaw.response.pair import KPointPairFactory, get_gs_and_context
from gpaw.response.pw_parallelization import Blocks1D
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.screened_interaction import (GammaIntegrationMode,
                                                initialize_w_calculator)
from gpaw.utilities.blas import mmm, no_c_blas
from gpaw.utilities.elpa import LibElpa


def _fast_mmm(alpha, A, B, trans_b, out):
    """BLAS GEMM using np.matmul for small sizes to avoid mmm overhead."""
    m, k = A.shape
    n = B.shape[0] if trans_b in ('T', 'C') else B.shape[1]
    if trans_b == 'C':
        if not no_c_blas:
            mmm(alpha, A, 'N', B, 'C', 0.0, out)
        else:
            np.matmul(A, B.conj().T, out=out)
            if alpha != 1.0:
                out *= alpha
    elif m * k * n < 2_000_000:
        B_eff = B.T if trans_b == 'T' else B
        np.matmul(A, B_eff, out=out)
        if alpha != 1.0:
            out *= alpha
    else:
        mmm(alpha, A, 'N', B, trans_b, 0.0, out)


def _pawcorr_nbytes(pawcorr) -> int:
    """Return resident array byte size of a PAWCorrectionData object."""
    if pawcorr is None:
        return 0
    total = 0
    qbar = getattr(pawcorr, '_Qbar_sGii', None)
    if qbar is not None:
        total += sum(int(arr.nbytes) for arr in qbar.values())
    x_ag = getattr(pawcorr, '_x_aG', None)
    if x_ag is not None:
        total += int(x_ag.nbytes)
    else:
        phase_terms = getattr(pawcorr, '_phase_terms', None)
        if phase_terms is not None:
            total += sum(int(p.nbytes) + int(k.nbytes)
                         for p, k in phase_terms)
    q_over = getattr(pawcorr, '_Q_aGii_override', None)
    if q_over is not None:
        total += sum(int(arr.nbytes) for arr in q_over)
    return total


def _get_local_ranks(comm):
    """Best-effort count of MPI ranks sharing the same node as this rank."""
    if comm.size <= 1:
        return 1
    for env_var in ('PALS_LOCAL_SIZE', 'OMPI_COMM_WORLD_LOCAL_SIZE',
                    'MPI_LOCALNRANKS', 'MV2_COMM_WORLD_LOCAL_SIZE',
                    'PMI_LOCAL_SIZE', 'SLURM_NTASKS_PER_NODE',
                    'SLURM_TASKS_PER_NODE'):
        val = os.environ.get(env_var)
        if val:
            head = val.split('(', 1)[0].split(',', 1)[0].strip()
            try:
                n = int(head)
                if n > 0:
                    return min(comm.size, n)
            except ValueError:
                pass
    return min(comm.size, os.cpu_count() or 64)


def decide_whether_tammdancoff(val_m, con_m):
    for n in val_m:
        if n in con_m:
            return False
    return True


@dataclass
class BSEMatrix:
    df_S: np.ndarray
    H_sS: np.ndarray
    deps_S: np.ndarray
    deps_max: float
    lower_triangle_only: bool = False

    def diagonalize_nontammdancoff(self, bse, deps_max=None):
        df_S = self.df_S
        H_sS = self.H_sS
        if deps_max is None:
            deps_max = self.deps_max
        excludef_S = np.where(np.abs(df_S) < 0.001)[0]
        excludedeps_S = np.where(np.abs(self.deps_S) > deps_max)[0]
        exclude_S = np.unique(np.concatenate((excludef_S, excludedeps_S)))
        bse.context.print('  Using numpy.linalg.eig...')
        bse.context.print('  Eliminated %s pair orbitals' % len(
            exclude_S))
        H_SS = bse.collect_A_SS(H_sS)
        w_T = np.zeros(bse.nS - len(exclude_S), complex)
        v_ST = None
        comm = bse.context.comm
        if comm.rank == 0:
            H_SS = np.delete(H_SS, exclude_S, axis=0)
            H_SS = np.delete(H_SS, exclude_S, axis=1)
            w_T, v_ST = np.linalg.eig(H_SS)
        else:
            v_ST = None
        comm.broadcast(w_T, 0)
        return w_T, v_ST, exclude_S

    def diagonalize_tammdancoff(self, bse, deps_max=None, elpa=False):
        if deps_max is None:
            deps_max = self.deps_max
        active_mask = np.abs(self.deps_S) <= deps_max
        if np.any(self.df_S[active_mask] < -1e-12):
            raise ValueError(
                'Tamm-Dancoff diagonalization requires non-negative '
                'occupation differences.')
        exclude_S = np.where(np.abs(self.deps_S) > deps_max)[0]
        H_rr, new_grid_desc = self.exclude_states(bse, exclude_S)
        comm = bse.context.comm
        if comm.size == 1:
            bse.context.print('  Using lapack...')
            w_T, v_Rt = eigh(H_rr)
            return w_T, v_Rt, exclude_S
        nR = bse.nS - len(exclude_S)
        w_T = np.empty(nR)
        v_rt = new_grid_desc.empty(dtype=complex)
        if elpa:
            if self.lower_triangle_only:
                from gpaw.utilities.scalapack import scalapack_tri2full
                scalapack_tri2full(new_grid_desc, H_rr, conj=True)
            bse.context.print('Using elpa...')
            elpa = LibElpa(new_grid_desc)
            elpa.diagonalize(H_rr, v_rt, w_T)
        else:
            bse.context.print('Using scalapack...')
            new_grid_desc.diagonalize_dc(H_rr, v_rt, w_T)

        # redistribute eigenvectors
        # we want them to be parallelized over the last index only

        grid_tR = BlacsGrid(comm, comm.size, 1)
        nt = -((-nR) // comm.size)
        desc_tR = grid_tR.new_descriptor(nR, nR, nt, nR)
        v_tR = desc_tR.zeros(dtype=complex)
        Redistributor(comm, new_grid_desc, desc_tR).redistribute(v_rt, v_tR)
        v_Rt = v_tR.conj().T
        return w_T, v_Rt, exclude_S

    def exclude_states(self, bse, exclude_S):
        """
        Removes pairs from the BSE Hamiltonian.
        A pair is removed if the absolute value of the
        transition energy eps_c - eps_v is greater than deps_max
        """
        H_sS = self.H_sS
        comm = bse.context.comm
        if comm.size == 1:
            if len(exclude_S) == 0:
                bse.context.print('  Eliminated 0 pair orbitals')
                return np.ascontiguousarray(H_sS), None
            H_rS = np.delete(H_sS, exclude_S, axis=0)
            H_rr = np.delete(H_rS, exclude_S, axis=1)
            bse.context.print('  Eliminated %s pair orbitals' % len(
                exclude_S))
            return np.ascontiguousarray(H_rr), None
        grid = BlacsGrid(comm, comm.size, 1)
        nS = bse.nS
        ns = bse.ns
        desc = grid.new_descriptor(nS, nS, ns, nS)
        H_rr, new_desc = parallel_delete(H_sS, exclude_S, desc)
        bse.context.print('  Eliminated %s pair orbitals' % len(
            exclude_S))
        return H_rr, new_desc


def parallel_delete(A_nn: np.ndarray,
                    deleteN: np.ndarray,
                    grid_desc: BlacsDescriptor,
                    new_desc=None):
    """
    Removes rows and columns from the distributed square matrix A_nn.
    This is done by redistributing the matrix to first make the second index
    global (A_nn -> A_mN), and then deleting along the second (global) index;
    then repeating the same procedure for the first index.
    --------------
    Parameters:
    A_nn: distributed matrix
    deleteN : list of (global) indices to delete
    grid_desc: BlacsDescriptor for A_nn
    new_grid: BlacsGrid on which A_nn will be returned; optional.
    If None, the output grid will be determined automatically
    by the gpaw.old.matrix.suggest_blocking function.
    -------------------
    Returns:
    A_rs: np.ndarray
    new_desc: BlacsDescriptor

    A_rs is the (new) distributed matrix after rows and columns
    have been deleted.
    new_grid is the grid on which it is distributed.
    """
    from gpaw.old.matrix import suggest_blocking
    N = grid_desc.N
    assert N == grid_desc.M, 'Matrix must be square'

    R = N - len(deleteN)  # global matrix dimension after deletion
    dtype = A_nn.dtype
    comm = grid_desc.blacsgrid.comm

    if len(deleteN) == 0:
        if new_desc is None:
            nrows, ncols, blocksize = suggest_blocking(R, comm.size)
            new_grid = BlacsGrid(comm, nrows, ncols)
            new_desc = new_grid.new_descriptor(R, R, blocksize, blocksize)
        A_rr = new_desc.zeros(dtype=dtype)
        Redistributor(comm, grid_desc, new_desc).redistribute(A_nn, A_rr)
        return A_rr, new_desc

    keep_mask = np.ones(N, dtype=bool)
    keep_mask[deleteN] = False

    # redistribute matrix, so it is distributed over first index only.
    # then we can safely delete entries from the second index.
    grid_mN = BlacsGrid(comm, comm.size, 1)
    m = -((-N) // comm.size)
    if (grid_desc.blacsgrid.nprow == comm.size
            and grid_desc.blacsgrid.npcol == 1
            and grid_desc.nb == N):
        A_mN = A_nn
        mb = grid_desc.mb
    else:
        mb = min(m, max(1, (2**28) // max(1, N)))
        desc_mN = grid_mN.new_descriptor(N, N, mb, N)
        A_mN = desc_mN.zeros(dtype=dtype)
        Redistributor(comm, grid_desc, desc_mN).redistribute(A_nn, A_mN)

    # delete, and ensure that array is still contiguous in memory
    A_mR = np.ascontiguousarray(A_mN[:, keep_mask])
    desc_mR = grid_mN.new_descriptor(N, R, mb, R)

    # now distribute over second index, so we can delete entries from 1st
    r = -((-R) // comm.size)
    nb_r = min(r, max(1, (2**28) // max(1, N)))
    grid_Nr = BlacsGrid(comm, 1, comm.size)
    desc_Nr = grid_Nr.new_descriptor(N, R, N, nb_r)
    A_Nr = desc_Nr.zeros(dtype=dtype)
    Redistributor(comm, desc_mR, desc_Nr).redistribute(A_mR, A_Nr)
    A_Rr = np.ascontiguousarray(A_Nr[keep_mask, :])
    desc_Rr = grid_Nr.new_descriptor(R, R, R, nb_r)

    # Redistribute to final grid.
    # If this is not specified by the user, we try to find the most
    # efficient grid using the suggest_blocking function.
    if new_desc is None:
        nrows, ncols, blocksize = suggest_blocking(R, comm.size)
        new_grid = BlacsGrid(comm, nrows, ncols)
        new_desc = new_grid.new_descriptor(R, R, blocksize, blocksize)
    A_rr = new_desc.zeros(dtype=dtype)
    Redistributor(comm, desc_Rr, new_desc).redistribute(A_Rr, A_rr)

    return A_rr, new_desc


@dataclass
class ScreenedPotential:
    pawcorr_q: list
    W_qGG: list
    qpd_q: list


class SpinorData:
    def __init__(self, con_m, val_m, e_km, f_km, v_kmn, soc_tol):
        self.e_km = e_km
        self.f_km = f_km
        self.v0_kmn = v_kmn[:, :, ::2]
        self.v1_kmn = v_kmn[:, :, 1::2]

        mi = val_m[0]
        mf = con_m[-1] + 1
        tmp_n = np.argwhere(np.abs(v_kmn[:, mi:mf])**2 > soc_tol)[:, 2]
        self.ni = np.min(tmp_n) // 2
        self.nf = np.max(tmp_n) // 2 + 1

        self.vslice_m = slice(val_m[0], val_m[-1] + 1)
        self.cslice_m = slice(con_m[0], con_m[-1] + 1)

    def _transform_rho(self, K1, K2, slice1, slice2,
                       rho0_nnG, rho1_nnG, susc_component='00'):
        slice_n = slice(self.ni, self.nf)
        vec0k1_mn = self.v0_kmn[K1, slice1, slice_n]
        vec0k2_mn = self.v0_kmn[K2, slice2, slice_n]
        vec1k1_mn = self.v1_kmn[K1, slice1, slice_n]
        vec1k2_mn = self.v1_kmn[K2, slice2, slice_n]
        if susc_component == '00':
            if rho1_nnG is None:
                rho1_nnG = rho0_nnG
            rho0_mmG = np.dot(vec0k1_mn.conj(), np.dot(vec0k2_mn, rho0_nnG))
            rho1_mmG = np.dot(vec1k1_mn.conj(), np.dot(vec1k2_mn, rho1_nnG))
            return rho0_mmG + rho1_mmG
        elif susc_component == '+-':
            assert rho1_nnG is None
            return np.dot(vec0k1_mn.conj(), np.dot(vec1k2_mn, rho0_nnG))
        elif susc_component == '-+':
            assert rho1_nnG is None
            return np.dot(vec1k1_mn.conj(), np.dot(vec0k2_mn, rho0_nnG))
        else:
            raise NotImplementedError('Susceptibility component not '
                                      'implemented. Please choose between '
                                      '"00", "+-" or "-+"')

    def rho_valence_valence(self, K1, K2, rho0_nnG, rho1_nnG=None):
        return self._transform_rho(K1, K2, self.vslice_m,
                                   self.vslice_m, rho0_nnG, rho1_nnG)

    def rho_conduction_conduction(self, K1, K2, rho0_nnG, rho1_nnG=None):
        return self._transform_rho(K1, K2, self.cslice_m, self.cslice_m,
                                   rho0_nnG, rho1_nnG)

    def rho_valence_conduction(self, K1, K2, rho0_nnG,
                               rho1_nnG=None, susc_component='00'):
        return self._transform_rho(K1, K2, self.vslice_m, self.cslice_m,
                                   rho0_nnG, rho1_nnG,
                                   susc_component=susc_component)

    def get_deps(self, K1, K2):
        epsv_m = self.e_km[K1, self.vslice_m]
        epsc_m = self.e_km[K2, self.cslice_m]
        return -(epsv_m[:, np.newaxis] - epsc_m)

    def get_df(self, K1, K2):
        fv_m = self.f_km[K1, self.vslice_m]
        fc_m = self.f_km[K2, self.cslice_m]
        return fv_m[:, np.newaxis] - fc_m


class BSEBackend:
    def __init__(self, *, gs, context,
                 valence_bands,
                 conduction_bands,
                 deps_max=None,
                 add_soc=False,
                 soc_tol=0.0001,
                 _no_zora=False,
                 ecut=10.,
                 scale=1.0,
                 nbands=None,
                 eshift=None,
                 gw_kn=None,
                 truncation=None,
                 integrate_gamma='reciprocal',
                 q0_correction=False,
                 mode='BSE',
                 q_c=(0.0, 0.0, 0.0),
                 direction=0,
                 solver='dense',
                 haydock_max_iter=200,
                 haydock_tol=1e-6):

        integrate_gamma = GammaIntegrationMode(integrate_gamma)
        if solver not in ('dense', 'haydock', 'lanczos'):
            raise ValueError(
                f"Invalid BSE solver {solver!r}; expected 'dense', "
                "'haydock', or 'lanczos'.")
        self.solver = solver
        self.haydock_max_iter = int(haydock_max_iter)
        self.haydock_tol = float(haydock_tol)
        self._max_w_bytes = None

        self.gs = gs
        self.q_c = list(q_c)
        self.direction = direction
        self.context = context
        self.add_soc = add_soc
        self._no_zora = _no_zora
        self.scale = scale
        self.q0_correction = q0_correction
        if q0_correction and truncation != '2D':
            raise ValueError('q0_correction should only be used with '
                             'truncation=\'2D\'.')
        assert mode in ['RPA', 'BSE']

        if deps_max is None:
            self.deps_max = np.inf
        else:
            self.deps_max = deps_max / Hartree
        self.ecut = ecut / Hartree
        self.nbands = nbands
        self.mode = mode

        if integrate_gamma.is_analytical and truncation is not None:
            self.context.print('***WARNING*** Analytical Coulomb integration' +
                               ' is not expected to work with Coulomb ' +
                               'truncation. ' +
                               'Use integrate_gamma=\'reciprocal\'')
        self.integrate_gamma = integrate_gamma

        # Find q-vectors and weights in the IBZ:
        self.kd = self.gs.kd
        if -1 in self.kd.bz2bz_ks:
            self.context.print('***WARNING*** Symmetries may not be right. '
                               'Use gamma-centered grid to be sure')
        offset_c = 0.5 * ((self.kd.N_c + 1) % 2) / self.kd.N_c
        bzq_qc = monkhorst_pack(self.kd.N_c) + offset_c
        self.qd = KPointDescriptor(bzq_qc)
        self.qd.set_symmetry(self.gs.atoms, self.kd.symmetry)

        # By default calculate the density-density response
        self.susc_component = '00'

        # Bands and spin
        self.nspins = self.gs.nspins
        self.val_m = self.parse_bands(valence_bands, gs=self.gs,
                                      band_type='valence',
                                      add_soc=self.add_soc)
        self.con_m = self.parse_bands(conduction_bands, gs=self.gs,
                                      band_type='conduction',
                                      add_soc=self.add_soc)

        self.use_tammdancoff = decide_whether_tammdancoff(self.val_m,
                                                          self.con_m)

        self.nK = self.kd.nbzkpts
        self.nv = len(self.val_m)
        self.nc = len(self.con_m)
        if eshift is not None:
            eshift /= Hartree
        if gw_kn is not None:
            assert self.nv + self.nc == len(gw_kn[0])
            assert self.kd.nibzkpts == len(gw_kn)
            gw_kn = gw_kn[self.kd.bz2ibz_k]
            gw_kn /= Hartree
        self.gw_kn = gw_kn
        self.eshift = eshift

        self.coulomb = CoulombKernel.from_gs(self.gs, truncation=truncation)

        # Distribution of kpoints
        self.myKrange, self.myKsize = self.parallelisation_kpoints()

        # Number of global and local pair orbitals. Note that self.ns is the
        # the same everywhere and adds up to a value that is larger that nS.
        # This is required for BlacsGrids in the ScalaPack diagonalization.
        self.nS = self.nK * self.nv * self.nc
        comm = self.context.comm
        self.ns = -(-self.nK // comm.size) * self.nv * self.nc

        # Print all the details
        self.print_initialization(self.use_tammdancoff, self.eshift,
                                  self.gw_kn)

        # Treat spin-polarized states as spinors without soc
        if self.nspins == 2 and not self.add_soc:
            self.add_soc = True
            self.scale = 0.0

        # Setup bands
        if self.add_soc:
            self.spinors_data = self._spinordata(soc_tol)
            # Get a wide range of pair densities to allow for SOC mixing.
            # The number of no-SOC states included are determined by soc_tol
            # such that components of the soc eigenstates are included if
            # their norm square is above soc_tol.
            # The no-SOC pair densities are then transformed to the SOC pair
            # densities. vi, vf, ci, cf here determines initial and final
            # indices of no-SOC valence ond conduction states included.
            self.vi = self.spinors_data.ni
            self.vf = self.spinors_data.nf
            self.ci = self.spinors_data.ni
            self.cf = self.spinors_data.nf
        else:
            # Here we just need the pair densities of the specified bands
            self.vi, self.vf = self.val_m[0], self.val_m[-1] + 1
            self.ci, self.cf = self.con_m[0], self.con_m[-1] + 1

    @staticmethod
    def parse_bands(bands, gs, band_type, add_soc):
        """Helper function that checks whether bands are correctly specified,
         and brings them to the format used later in the code.

        Either integers (numbers of desired bands) or lists of band indices
        must be provided. For spin-polarized calculations all
        valence/condiction bands must be specified as a single list (one
        for each) - regardless of spin. Same as if one includes SOC.

        band_type is an optional parameter that is relevant when a desired
        number of bands is given (rather than a list) to help figure out the
        correct band indices.
        """
        if hasattr(bands, '__iter__'):
            if not isinstance(bands[0], int):
                raise ValueError('The bands must be specified as a single '
                                 'list or an integer (number of bands).')
            return bands

        if bands <= 0:
            raise ValueError(
                f'\'bands\' must be a positive integer (received {bands=}).')
        n_fully_occupied_bands, n_partially_occupied_bands = \
            gs.count_occupied_bands()

        if gs.nspins == 2:
            n_fully_occupied_bands += n_partially_occupied_bands
        elif add_soc:
            n_fully_occupied_bands *= 2

        if band_type == 'valence':
            if bands > n_fully_occupied_bands:
                raise ValueError(
                    f'{bands} valence bands were requested, '
                    f'but at most {n_fully_occupied_bands} are available.')
            bands_m = range(n_fully_occupied_bands - bands,
                            n_fully_occupied_bands)

        elif band_type == 'conduction':
            bands_m = range(n_fully_occupied_bands,
                            n_fully_occupied_bands + bands)
        else:
            raise ValueError(f'Invalid band type: {band_type}')

        return bands_m

    def _spinordata(self, soc_tol):
        self.context.print('Diagonalizing spin-orbit Hamiltonian')
        # We dont need ALL the screening bands to mix in the SOC here.
        # This will give us bands up to two times the highest conduction band.
        n2 = np.min([self.con_m[-1], self.nbands])
        soc = self.gs.soc_eigenstates(n2=n2,
                                      scale=self.scale,
                                      zora=not self._no_zora)
        f_km = np.array([wf.f_m for wf in soc])
        e_km = soc.eigenvalues()
        e_km /= Hartree
        v_kmn = soc.eigenvectors()
        return SpinorData(self.con_m, self.val_m, e_km, f_km, v_kmn, soc_tol)

    def _create_bse_kpt_caches(self, max_cache_bytes: int | None = None):
        """Create bounded IBZ/BZ wavefunction caches for direct kernel."""
        from gpaw.response.pair import KPoint, KPointPairFactory

        local_ranks = _get_local_ranks(self.context.comm)
        self._max_fft_bytes = min(
            32 * 1024**2, (512 * 1024**2) // max(1, local_ranks))
        if max_cache_bytes is None:
            max_cache_bytes = min(256 * 1024**2,
                                  (2 * 1024**3) // max(1, local_ranks))
        else:
            max_cache_bytes = max(0, int(max_cache_bytes))
        ibz_ut_cache: OrderedDict[tuple[int, int, int, int],
                                  tuple[np.ndarray, int]] = OrderedDict()
        ibz_bytes = 0
        bz_kpt_cache: OrderedDict[tuple[int, int, int, int],
                                  tuple[KPoint, int]] = OrderedDict()
        bz_bytes = 0

        def get_kpt(kpf, s, K, n1, n2):
            nonlocal ibz_bytes, bz_bytes
            if type(kpf) is not KPointPairFactory:
                return kpf.get_k_point(s, K, n1, n2)
            key = (s, int(K), n1, n2)
            entry = bz_kpt_cache.get(key)
            if entry is not None:
                bz_kpt_cache.move_to_end(key)
                return entry[0]

            gs = kpf.gs
            kd = gs.kd
            ik = int(kd.bz2ibz_k[K])
            kpt = gs.kpt_ks[ik][s]
            eps_n = kpt.eps_n[n1:n2]
            f_n = kpt.f_n[n1:n2] / kpt.weight
            ibz2bz_k = gs.ibz2bz[K]
            k_c = ibz2bz_k.map_kpoint()

            ibz_key = (s, ik, n1, n2)
            ibz_entry = ibz_ut_cache.get(ibz_key)
            if ibz_entry is not None:
                ibz_ut_cache.move_to_end(ibz_key)
                ut_ik_nR = ibz_entry[0]
            else:
                with kpf.context.timer('load wfs'):
                    if n2 > n1:
                        ut_ik_nR = gs.pd.ifft_many(kpt.psit_nG[n1:n2], ik)
                    else:
                        ut_ik_nR = gs.gd.empty(0, gs.dtype)
                nbytes = ut_ik_nR.nbytes
                while ibz_bytes + bz_bytes + nbytes > max_cache_bytes:
                    if ibz_ut_cache:
                        _, (_, old_bytes) = ibz_ut_cache.popitem(last=False)
                        ibz_bytes -= old_bytes
                    elif bz_kpt_cache:
                        _, (_, old_bytes) = bz_kpt_cache.popitem(last=False)
                        bz_bytes -= old_bytes
                    else:
                        break
                if nbytes <= max_cache_bytes:
                    ibz_ut_cache[ibz_key] = (ut_ik_nR, nbytes)
                    ibz_bytes += nbytes

            with kpf.context.timer('load wfs'):
                ut_nR = ibz2bz_k.map_pseudo_waves(ut_ik_nR, allow_view=True)

            with kpf.context.timer('Load projections'):
                if n2 > n1:
                    proj = kpt.projections.new(nbands=n2 - n1, bcomm=None)
                    proj.array[:] = kpt.projections.array[n1:n2]
                    proj = ibz2bz_k.map_projections(proj)
                    P_ani = [P_ni for _, P_ni in proj.items()]
                else:
                    P_ani = []

            kpt_obj = KPoint(s, K, n1, n2, n2 - n1, n1, n2,
                             ut_nR, eps_n, f_n, P_ani, k_c)
            # Charge ut_nR.nbytes unconditionally so IBZ eviction cannot
            # leave uncharged live arrays in bz_kpt_cache and oversized
            # entries never bypass max_cache_bytes.
            ut_own_bytes = int(ut_nR.nbytes)
            kpt_bytes = ut_own_bytes + sum(int(P.nbytes) for P in P_ani)
            while ibz_bytes + bz_bytes + kpt_bytes > max_cache_bytes:
                if bz_kpt_cache:
                    _, (_, old_bytes) = bz_kpt_cache.popitem(last=False)
                    bz_bytes -= old_bytes
                elif ibz_ut_cache:
                    _, (_, old_bytes) = ibz_ut_cache.popitem(last=False)
                    ibz_bytes -= old_bytes
                else:
                    break
            if kpt_bytes <= max_cache_bytes:
                bz_kpt_cache[key] = (kpt_obj, kpt_bytes)
                bz_bytes += kpt_bytes
            return kpt_obj

        get_kpt._ibz_ut_cache = ibz_ut_cache
        get_kpt._bz_kpt_cache = bz_kpt_cache
        get_kpt._max_cache_bytes = max_cache_bytes
        return get_kpt

    def _prepare_pair_densities(self, optical, irreducible=False):
        """Prepare pair densities, energies, and occupation differences."""
        qpd0 = SingleQPWDescriptor.from_q(self.q_c, self.ecut, self.gs.gd)

        self.ikq_k = self.kd.find_k_plus_q(self.q_c)
        if irreducible:
            self.v_G = np.zeros(qpd0.ng_q[0])
        else:
            self.v_G = self.coulomb.V(qpd=qpd0, q_v=None)

        if optical:
            self.v_G[0] = 0.0

        context = ResponseContext(txt='pair.txt', timer=self.context.timer,
                                  comm=serial_comm)
        kptpair_factory = KPointPairFactory(gs=self.gs, context=context)
        pair_calc = kptpair_factory.pair_calculator()
        pawcorr = self.gs.pair_density_paw_corrections(qpd0)

        self.context.timer.start('Pair densities')
        if self.susc_component != '00':
            assert self.nspins == 2
            rhomag_kmmG = np.zeros((self.myKsize, self.nv,
                                    self.nc, len(self.v_G)), complex)
        rhoex_kmmG = np.zeros((self.myKsize, self.nv,
                               self.nc, len(self.v_G)), complex)
        df_kmm = np.zeros((self.myKsize, self.nv,
                           self.nc), float)
        deps_kmm = np.zeros((self.myKsize, self.nv,
                             self.nc), float)
        optical_limit = np.allclose(self.q_c, 0.0)

        get_pair = kptpair_factory.get_kpoint_pair
        get_pair_density = pair_calc.get_pair_density

        for ik, iK in enumerate(self.myKrange):
            pair0 = get_pair(qpd0, 0, iK, self.vi, self.vf,
                             self.ci, self.cf)
            v_n = np.arange(self.vi, self.vf)
            c_n = np.arange(self.ci, self.cf)
            iKq = self.gs.kd.find_k_plus_q(self.q_c, [iK])[0]

            if self.gw_kn is not None:
                epsv_m = self.gw_kn[iK, :self.nv]
                epsc_m = self.gw_kn[iKq, self.nv:]
                deps_kmm[ik] = -(epsv_m[:, np.newaxis] - epsc_m)
            elif self.add_soc:
                deps_kmm[ik] = self.spinors_data.get_deps(iK, iKq)
            else:
                deps_kmm[ik] = -pair0.get_transition_energies()
            if optical_limit:
                deps_kmm[ik][deps_kmm[ik] == 0] = 1.0e-9

            if self.add_soc:
                df_kmm[ik] = self.spinors_data.get_df(iK, iKq)
            else:
                df_kmm[ik] = pair0.get_occupation_differences()

            rho0_nnG = get_pair_density(qpd0, pair0, v_n, c_n,
                                        pawcorr=pawcorr)
            if optical_limit:
                n0_nnv = pair_calc.get_optical_pair_density_head(
                    qpd0, pair0, v_n, c_n)
                rho0_nnG[:, :, 0] = n0_nnv[:, :, self.direction]
            if self.nspins == 2:
                pair1 = get_pair(qpd0, 1, iK, self.vi, self.vf,
                                 self.ci, self.cf)
                rho1_nnG = get_pair_density(qpd0, pair1, v_n, c_n,
                                            pawcorr=pawcorr)
                if optical_limit:
                    n1_nnv = pair_calc.get_optical_pair_density_head(
                        qpd0, pair1, v_n, c_n)
                    rho1_nnG[:, :, 0] = n1_nnv[:, :, self.direction]
                    deps1_nn = -pair1.get_transition_energies()
                    rho1_nnG[:, :, 0] *= deps1_nn
            else:
                rho1_nnG = None

            if self.add_soc:
                if optical_limit:
                    deps0_nn = -pair0.get_transition_energies()
                    rho0_nnG[:, :, 0] *= deps0_nn
                rhoex_kmmG[ik] = \
                    self.spinors_data.rho_valence_conduction(
                        iK, iKq, rho0_nnG, rho1_nnG)
                if optical_limit:
                    rhoex_kmmG[ik, :, :, 0] /= deps_kmm[ik]
            else:
                rhoex_kmmG[ik] = rho0_nnG

            if self.susc_component != '00':
                if self.susc_component == '+-':
                    s = 0
                elif self.susc_component == '-+':
                    s = 1
                pairflip = get_pair(qpd0, s, iK, self.vi, self.vf,
                                    self.ci, self.cf, flipspin=True)
                rhoflip_nnG = get_pair_density(qpd0, pairflip, v_n, c_n,
                                               pawcorr=pawcorr)
                rhomag_kmmG[ik] = self.spinors_data.rho_valence_conduction(
                    iK, iKq, rhoflip_nnG, susc_component=self.susc_component)

        if self.eshift is not None:
            deps_kmm[df_kmm > 1e-3] += self.eshift
            deps_kmm[df_kmm < -1e-3] -= self.eshift

        comm = self.context.comm
        mySsize = self.myKsize * self.nv * self.nc
        self._rho_k_sG = np.ascontiguousarray(
            rhoex_kmmG.reshape((mySsize, len(self.v_G))))
        total_rho_bytes = self.nS * len(self.v_G) * 16
        if comm.size == 1:
            deps_Kmm = deps_kmm
            df_Kmm = df_kmm
            rhoex_KmmG = rhoex_kmmG
            self.rho_SG = self._rho_k_sG
            self._rho_S0 = None
            if self.susc_component != '00':
                rhomag_KmmG = rhomag_kmmG
        else:
            kblocks = Blocks1D(comm, self.nK)
            deps_Kmm = kblocks.all_gather(deps_kmm)
            df_Kmm = kblocks.all_gather(df_kmm)
            if total_rho_bytes <= 256 * 1024**2:
                rhoex_KmmG = kblocks.all_gather(rhoex_kmmG)
                self.rho_SG = rhoex_KmmG.reshape((self.nS, -1))
                self._rho_S0 = None
            else:
                rhoex_KmmG = None
                self.rho_SG = None
                self._rho_S0 = kblocks.all_gather(
                    np.ascontiguousarray(rhoex_kmmG[..., 0])).reshape(self.nS)
            if self.susc_component != '00':
                rhomag_KmmG = kblocks.all_gather(rhomag_kmmG)

        if self.susc_component != '00':
            self.rhomag_SG = np.reshape(rhomag_KmmG, (self.nS, -1))
            G_Gv = qpd0.get_reciprocal_vectors(add_q=False)
            self.G_Gc = np.dot(G_Gv, qpd0.gd.cell_cv.T / (2 * np.pi))
        self.context.timer.stop('Pair densities')

        df_Kmm *= 2.0 / self.nK / (self.add_soc + 1)
        self.df_S = np.reshape(df_Kmm, -1)
        self.deps_S = np.reshape(deps_Kmm, -1)
        return (kptpair_factory, pair_calc, deps_kmm, rhoex_KmmG)

    @timer('BSE calculate')
    def calculate(self, optical, irreducible=False, *,
                  _lower_triangle_only: bool = False):
        """Calculate the BSE Hamiltonian. This includes setting up all
        machinery for pair densities, KS eignevalues and occupation factors.
        At the end the direct and indirect interaction are included through
        calls to separate functions.

        The indices are indicative such that all capital letters imply
        global indices and lower case letters imply local ("my CPU")
        indices. For example, K, S and k, s are global and local k-point
        and pair state indices respectively.

        In addition the KS state indices are used such that n represents
        states without SOC and m represents states with SOC. This is not always
        possible though - the Hamiltonian, for example, is always
        denoted H_kmmKmm - also for calculations without SOC. G is reciprocal
        lattice index.

        The parameter 'irreducible' puts V=0 such that the BSE kernel only
        contians W. It is used for BSE+ calculations.
        """
        (kptpair_factory, pair_calc,
         deps_kmm, rhoex_KmmG) = self._prepare_pair_densities(
            optical=optical, irreducible=irreducible)

        df_S = self.df_S
        deps_S = self.deps_S
        active_mask = np.abs(deps_S) <= self.deps_max
        if self.use_tammdancoff and np.any(df_S[active_mask] < -1e-12):
            self.context.print(
                'Negative occupation differences detected; disabling '
                'Tamm-Dancoff approximation for diagonalization.')
            self.use_tammdancoff = False

        # Calculate Hamiltonian
        self.context.timer.start('Calculate Hamiltonian')

        self.context.print('Calculating {} matrix elements at q_c = {}'.format(
            self.mode, self.q_c))

        # Hamiltonian buffer array
        H_kmmKmm = np.zeros((self.myKsize, self.nv, self.nc,
                             self.nK, self.nv, self.nc),
                            complex)

        # Add kernels to buffer array
        self.add_indirect_kernel(kptpair_factory, rhoex_KmmG, H_kmmKmm)

        use_lower_only = False
        if self.mode != 'RPA':
            self._direct_kernel_t0 = time()
            use_lower_only = (
                _lower_triangle_only
                and self.use_tammdancoff
                and pair_calc.blockcomm.size == 1)
            self.add_direct_kernel(
                kptpair_factory, pair_calc, H_kmmKmm,
                lower_triangle_only=use_lower_only)
        H_kmmKmm /= self.gs.volume
        self.context.timer.stop('Calculate Hamiltonian')

        if self.myKsize > 0:
            iS0 = self.myKrange[0] * self.nv * self.nc

        deps_s = np.reshape(deps_kmm, -1)

        mySsize = self.myKsize * self.nv * self.nc
        H_sS = np.reshape(H_kmmKmm, (mySsize, self.nS))
        if mySsize > 0:
            if self.use_tammdancoff:
                df_sqrt_S = np.sqrt(np.maximum(df_S, 0.0))
                H_sS *= df_sqrt_S[iS0:iS0 + mySsize, np.newaxis]
                H_sS *= df_sqrt_S[np.newaxis, :]
            else:
                H_sS *= df_S[iS0:iS0 + mySsize, np.newaxis]
            H_sS[np.arange(mySsize), np.arange(iS0, iS0 + mySsize)] += deps_s

        return BSEMatrix(df_S, H_sS, deps_S, self.deps_max,
                         lower_triangle_only=use_lower_only)

    @timer('add_direct_kernel')
    def add_direct_kernel(self, kptpair_factory, pair_calc, H_kmmKmm, *,
                          lower_triangle_only: bool = False):
        """Add the direct (screened exchange) kernel to the BSE Hamiltonian.

        The loop is organized with IBZ q-points in the outer loop so that
        W_GG is computed on the fly for one q-point at a time. This avoids
        storing all W_qGG simultaneously, which can require tens of GB for
        dense k-grids with large plane-wave cutoffs.
        """
        from gpaw.response.g0w0 import QSymmetryOp

        kpf = kptpair_factory
        get_kpt_cached = self._create_bse_kpt_caches()

        def get_kpt(s, K, n1, n2):
            return get_kpt_cached(kpf, s, K, n1, n2)

        bz2ibz = self.qd.bz2ibz_k
        iq_to_bz_indices = [np.where(bz2ibz == iq)[0]
                            for iq in range(self.qd.nibzkpts)]

        comm = self.context.comm
        kblocksize = -(-self.nK // comm.size) if self.nK > 0 else 1
        ka_me = self.myKrange[0] if self.myKsize > 0 else 0

        n_iterations_done = 0
        if lower_triangle_only:
            total_iterations = max(
                1, (self.nK * (self.nK + 1) // 2 + comm.size - 1)
                // comm.size)
        else:
            total_iterations = self.myKsize * len(self.qd.bzk_kc)

        self.context.print('Calculating screened potential and direct kernel')

        def _exchange_remote_blocks(send_by_rank, nv_out, nc_out):
            n_elem = nv_out * nc_out * nv_out * nc_out
            send_counts = np.array(
                [len(send_by_rank[r]) for r in range(comm.size)], dtype=int)
            ones = np.ones(comm.size, dtype=int)
            displs_1 = np.arange(comm.size, dtype=int)
            recv_counts = np.empty(comm.size, dtype=int)
            comm.alltoallv(
                send_counts, ones, displs_1, recv_counts, ones, displs_1)
            n_send = int(send_counts.sum())
            n_recv = int(recv_counts.sum())

            send_meta = np.empty(n_send * 2, dtype=int)
            send_data = np.empty(n_send * n_elem, dtype=complex)
            pos = 0
            for r in range(comm.size):
                for iK1_r, iK2_r, blk_r in send_by_rank[r]:
                    send_meta[2 * pos] = iK1_r
                    send_meta[2 * pos + 1] = iK2_r
                    send_data[pos * n_elem:(pos + 1) * n_elem] = blk_r.ravel()
                    pos += 1
                send_by_rank[r].clear()

            sc_m = send_counts * 2
            sd_m = np.zeros(comm.size, dtype=int)
            sd_m[1:] = np.cumsum(sc_m[:-1])
            rc_m = recv_counts * 2
            rd_m = np.zeros(comm.size, dtype=int)
            rd_m[1:] = np.cumsum(rc_m[:-1])
            recv_meta = np.empty(n_recv * 2, dtype=int)
            comm.alltoallv(send_meta, sc_m, sd_m, recv_meta, rc_m, rd_m)

            sc_d = send_counts * n_elem
            sd_d = np.zeros(comm.size, dtype=int)
            sd_d[1:] = np.cumsum(sc_d[:-1])
            rc_d = recv_counts * n_elem
            rd_d = np.zeros(comm.size, dtype=int)
            rd_d[1:] = np.cumsum(rc_d[:-1])
            recv_data = np.empty(n_recv * n_elem, dtype=complex)
            comm.alltoallv(send_data, sc_d, sd_d, recv_data, rc_d, rd_d)

            for idx in range(n_recv):
                iK1_r = int(recv_meta[2 * idx])
                iK2_r = int(recv_meta[2 * idx + 1])
                blk_r = recv_data[idx * n_elem:(idx + 1) * n_elem].reshape(
                    (nv_out, nc_out, nv_out, nc_out))
                H_kmmKmm[iK1_r - ka_me, :, :, iK2_r] += blk_r

        for iq in range(self.qd.nibzkpts):
            q_c = self.qd.ibzk_kc[iq]
            bz_indices = iq_to_bz_indices[iq]

            self.context.timer.start('Compute W_GG')
            W_GG, pawcorr_q, qpd_q = \
                self._compute_screened_potential_for_q(q_c)
            self.context.timer.stop('Compute W_GG')

            nG = qpd_q.ngmax
            qG_Gv = qpd_q.get_reciprocal_vectors(add_q=True)
            N_c = qpd_q.gd.N_c
            i_cG_q = np.unravel_index(qpd_q.Q_qG[0], N_c)

            factor = -0.5 * (self.add_soc + 1)
            nv_out = self.nv
            nc_out = self.nc
            W_GG_c = np.ascontiguousarray(W_GG)
            W_GG_conj = None
            nv2 = nv_out * nv_out
            nc2 = nc_out * nc_out
            max_k_cap = (self.nK if lower_triangle_only else self.myKsize)
            B_k = max(1, min(
                max(1, max_k_cap),
                (8 * 1024 * 1024) // max(1, max(nv2, nc2) * nG * 16)))
            if nv_out <= nc_out:
                X_batch_buf = np.empty((B_k, nv2, nG), dtype=complex)
                Y_batch_buf = None
            else:
                X_batch_buf = None
                Y_batch_buf = np.empty((B_k, nc2, nG), dtype=complex)
            rho3_batch_buf = np.empty((B_k, nv2, nG), dtype=complex)
            rho4_batch_buf = np.empty((B_k, nc2, nG), dtype=complex)
            W_buf = np.empty((nv2, nc2), dtype=complex)
            use_direct_buf = (
                not self.add_soc and self.nspins == 1
                and pair_calc.blockcomm.size == 1)
            rho3_out_buf = (np.empty((nv_out, nv_out, nG), dtype=complex)
                            if use_direct_buf else None)
            rho4_out_buf = (np.empty((nc_out, nc_out, nG), dtype=complex)
                            if use_direct_buf else None)

            can_batch_fft = (
                pair_calc.blockcomm.size == 1
                and qpd_q.gd.comm.size == 1
                and np.dtype(qpd_q.dtype) == np.complex128
                and getattr(qpd_q, 'blocksize', None) is None
                and hasattr(qpd_q, '_get_batch_fftplans')
                and hasattr(qpd_q, 'max_fft_batch_size')
                and nG > 0)
            if can_batch_fft:
                _mb = qpd_q.max_fft_batch_size()
                _pl = qpd_q._get_batch_fftplans(_mb if _mb > 1 else None)
                can_batch_fft = bool(_pl.tmp_R.flags.c_contiguous)

            if lower_triangle_only:
                all_K = list(range(self.nK))
                all_lower = []
                for iQ in bz_indices:
                    Q_c = self.qd.bzk_kc[iQ]
                    iK2_all = self.kd.find_k_plus_q(Q_c, all_K)
                    for iK1 in all_K:
                        iK2 = int(iK2_all[iK1])
                        if iK1 >= iK2:
                            all_lower.append((int(iQ), iK1, iK2))

                if comm.size == 1:
                    my_rounds = [all_lower]
                    send_by_rank = None
                else:
                    N_tot = len(all_lower)
                    P = comm.size
                    quotas = [
                        (r + 1) * N_tot // P - r * N_tot // P
                        for r in range(P)]
                    owned_by: list[list[tuple[int, int, int]]] = [
                        [] for _ in range(P)]
                    for item in all_lower:
                        owned_by[item[1] // kblocksize].append(item)
                    assigned: list[list[tuple[int, int, int]]] = [
                        [] for _ in range(P)]
                    surplus: list[tuple[int, int, int]] = []
                    for r in range(P):
                        q_r = quotas[r]
                        assigned[r].extend(owned_by[r][:q_r])
                        if len(owned_by[r]) > q_r:
                            surplus.extend(owned_by[r][q_r:])
                    s_pos = 0
                    for r in range(P):
                        need = quotas[r] - len(assigned[r])
                        if need > 0:
                            assigned[r].extend(surplus[s_pos:s_pos + need])
                            s_pos += need
                    my_assigned = assigned[comm.rank]
                    my_assigned.sort(key=lambda x: (x[0], x[1]))
                    block_bytes = max(1, nv2 * nc2 * 16)
                    max_send_blocks = max(
                        1, (16 * 1024 * 1024) // block_bytes)
                    max_q = max(quotas) if quotas else 0
                    n_rounds = max(
                        1, (max_q + max_send_blocks - 1) // max_send_blocks)
                    my_rounds = [
                        my_assigned[rnd * max_send_blocks:
                                    (rnd + 1) * max_send_blocks]
                        for rnd in range(n_rounds)]
                    send_by_rank = [[] for _ in range(P)]

                for round_items in my_rounds:
                    by_iQ: dict[int, list[tuple[int, int]]] = {}
                    for iQ_val, iK1, iK2 in round_items:
                        by_iQ.setdefault(iQ_val, []).append((iK1, iK2))

                    for iQ, k_pairs in by_iQ.items():
                        Q_c = self.qd.bzk_kc[iQ]
                        with self.context.timer('Symop'):
                            sym = self.qd.sym_k[iQ]
                            U_cc = self.qd.symmetry.op_scc[sym]
                            time_reversal = self.qd.time_reversal_k[iQ]
                            sign = 1 - 2 * time_reversal
                            symop = QSymmetryOp(sym, U_cc, sign)
                            symop.check_q_Q_symmetry(Q_c, q_c)
                            M_vv = symop.get_M_vv(
                                qpd_q.gd.cell_cv, icell_cv=qpd_q.gd.icell_cv)
                            mypawcorr = pawcorr_q.remap_by_symop(
                                symop, qG_Gv, M_vv)
                            q_rot_c = symop.apply(qpd_q.q_c)
                            i_cG_rot = symop.apply(i_cG_q)
                            shift_cache = {}

                        if sign == -1 and W_GG_conj is None:
                            W_GG_conj = W_GG_c.conj()

                        def get_I_G(k1_c, k2_c):
                            shift_raw = k1_c + q_rot_c - k2_c
                            assert np.allclose(shift_raw.round(), shift_raw)
                            shift_c = shift_raw.round().astype(int)
                            key = (int(shift_c[0]), int(shift_c[1]),
                                   int(shift_c[2]))
                            I_G = shift_cache.get(key)
                            if I_G is None:
                                I_G = np.ravel_multi_index(
                                    i_cG_rot + shift_c[:, np.newaxis],
                                    N_c, 'wrap')
                                shift_cache[key] = I_G
                            return I_G

                        for b0 in range(0, len(k_pairs), B_k):
                            k_chunk = k_pairs[b0:b0 + B_k]
                            cur_k = len(k_chunk)
                            iK1_arr = []
                            iK2_arr = []
                            sign_arr = []
                            if can_batch_fft:
                                fft_reqs = []
                                chunk_meta = []
                                for bi, (iK1, iK2) in enumerate(k_chunk):
                                    kptv1_s = [
                                        get_kpt(s, iK1, self.vi, self.vf)
                                        for s in range(self.nspins)]
                                    kptc1_s = [
                                        get_kpt(s, self.ikq_k[iK1],
                                                self.ci, self.cf)
                                        for s in range(self.nspins)]
                                    kptv2_s = [
                                        get_kpt(s, iK2, self.vi, self.vf)
                                        for s in range(self.nspins)]
                                    kptc2_s = [
                                        get_kpt(s, self.ikq_k[iK2],
                                                self.ci, self.cf)
                                        for s in range(self.nspins)]
                                    I_Gv = get_I_G(
                                        kptv1_s[0].k_c, kptv2_s[0].k_c)
                                    I_Gc = get_I_G(
                                        kptc1_s[0].k_c, kptc2_s[0].k_c)
                                    if use_direct_buf:
                                        r3 = rho3_batch_buf[bi].reshape(
                                            (nv_out, nv_out, nG))
                                        r4 = rho4_batch_buf[bi].reshape(
                                            (nc_out, nc_out, nG))
                                        fft_reqs.append(
                                            (kptv1_s[0], kptv2_s[0], I_Gv, r3))
                                        fft_reqs.append(
                                            (kptc1_s[0], kptc2_s[0], I_Gc, r4))
                                    else:
                                        nv1 = len(kptv1_s[0].eps_n)
                                        nv2_l = len(kptv2_s[0].eps_n)
                                        nc1 = len(kptc1_s[0].eps_n)
                                        nc2_l = len(kptc2_s[0].eps_n)
                                        r3 = np.empty(
                                            (nv1, nv2_l, nG), dtype=complex)
                                        r4 = np.empty(
                                            (nc1, nc2_l, nG), dtype=complex)
                                        fft_reqs.append(
                                            (kptv1_s[0], kptv2_s[0], I_Gv, r3))
                                        fft_reqs.append(
                                            (kptc1_s[0], kptc2_s[0], I_Gc, r4))
                                        if self.nspins == 2:
                                            r3s1 = np.empty(
                                                (nv1, nv2_l, nG),
                                                dtype=complex)
                                            r4s1 = np.empty(
                                                (nc1, nc2_l, nG),
                                                dtype=complex)
                                            fft_reqs.append(
                                                (kptv1_s[1], kptv2_s[1],
                                                 I_Gv, r3s1))
                                            fft_reqs.append(
                                                (kptc1_s[1], kptc2_s[1],
                                                 I_Gc, r4s1))
                                        else:
                                            r3s1 = None
                                            r4s1 = None
                                        chunk_meta.append(
                                            (bi, kptv1_s[0].K, kptv2_s[0].K,
                                             kptc1_s[0].K, kptc2_s[0].K,
                                             r3, r4, r3s1, r4s1))
                                    iK1_arr.append(iK1)
                                    iK2_arr.append(iK2)
                                    sign_arr.append(symop.sign)

                                self._compute_density_matrices_batch(
                                    fft_reqs, qpd_q, mypawcorr)

                                if use_direct_buf:
                                    np.conjugate(
                                        rho3_batch_buf[:cur_k],
                                        out=rho3_batch_buf[:cur_k])
                                else:
                                    for (bi, Kv1, Kv2, Kc1, Kc2,
                                         r3, r4, r3s1, r4s1) in chunk_meta:
                                        if self.add_soc:
                                            r3 = (self.spinors_data
                                                  .rho_valence_valence(
                                                      Kv1, Kv2, r3, r3s1))
                                            r4 = (
                                                self.spinors_data
                                                .rho_conduction_conduction(
                                                    Kc1, Kc2, r4, r4s1))
                                        np.conjugate(
                                            r3.reshape((nv2, nG)),
                                            out=rho3_batch_buf[bi])
                                        rho4_batch_buf[bi] = r4.reshape(
                                            (nc2, nG))
                            else:
                                for bi, (iK1, iK2) in enumerate(k_chunk):
                                    kptv1_s = [
                                        get_kpt(s, iK1, self.vi, self.vf)
                                        for s in range(self.nspins)]
                                    kptc1_s = [
                                        get_kpt(s, self.ikq_k[iK1],
                                                self.ci, self.cf)
                                        for s in range(self.nspins)]
                                    kptv2_s = [
                                        get_kpt(s, iK2, self.vi, self.vf)
                                        for s in range(self.nspins)]
                                    kptc2_s = [
                                        get_kpt(s, self.ikq_k[iK2],
                                                self.ci, self.cf)
                                        for s in range(self.nspins)]

                                    I_Gv = get_I_G(
                                        kptv1_s[0].k_c, kptv2_s[0].k_c)
                                    rho3_nnG, _, eff_sign = (
                                        self.get_density_matrix(
                                            pair_calc, kptv1_s[0], kptv2_s[0],
                                            pawcorr0=pawcorr_q, qpd=qpd_q,
                                            symop=symop, iq=iq,
                                            pawcorr=mypawcorr,
                                            I_G=I_Gv, out=rho3_out_buf))

                                    I_Gc = get_I_G(
                                        kptc1_s[0].k_c, kptc2_s[0].k_c)
                                    rho4_nnG, _, _ = self.get_density_matrix(
                                        pair_calc, kptc1_s[0], kptc2_s[0],
                                        pawcorr0=pawcorr_q, qpd=qpd_q,
                                        symop=symop, iq=iq, pawcorr=mypawcorr,
                                        I_G=I_Gc, out=rho4_out_buf)

                                    if self.nspins == 2:
                                        rho3s1_nnG, _, _ = (
                                            self.get_density_matrix(
                                                pair_calc, kptv1_s[1],
                                                kptv2_s[1],
                                                pawcorr0=pawcorr_q, qpd=qpd_q,
                                                symop=symop, iq=iq,
                                                pawcorr=mypawcorr, I_G=I_Gv))
                                        rho4s1_nnG, _, _ = (
                                            self.get_density_matrix(
                                                pair_calc, kptc1_s[1],
                                                kptc2_s[1],
                                                pawcorr0=pawcorr_q, qpd=qpd_q,
                                                symop=symop, iq=iq,
                                                pawcorr=mypawcorr, I_G=I_Gc))
                                    else:
                                        rho3s1_nnG = None
                                        rho4s1_nnG = None

                                    if self.add_soc:
                                        rho3_nnG = (
                                            self.spinors_data
                                            .rho_valence_valence(
                                                kptv1_s[0].K, kptv2_s[0].K,
                                                rho3_nnG, rho3s1_nnG))
                                        rho4_nnG = (
                                            self.spinors_data
                                            .rho_conduction_conduction(
                                                kptc1_s[0].K, kptc2_s[0].K,
                                                rho4_nnG, rho4s1_nnG))

                                    np.conjugate(
                                        rho3_nnG.reshape((nv2, nG)),
                                        out=rho3_batch_buf[bi])
                                    rho4_batch_buf[bi] = rho4_nnG.reshape(
                                        (nc2, nG))
                                    iK1_arr.append(iK1)
                                    iK2_arr.append(iK2)
                                    sign_arr.append(eff_sign)

                            self.context.timer.start('Screened exchange')
                            if nG > 0 and nv2 > 0 and nc2 > 0:
                                if all(s == sign_arr[0] for s in sign_arr):
                                    if sign_arr[0] == -1:
                                        if W_GG_conj is None:
                                            W_GG_conj = W_GG_c.conj()
                                        W_GG_eff = W_GG_conj
                                    else:
                                        W_GG_eff = W_GG_c
                                    if X_batch_buf is not None:
                                        X_b = X_batch_buf[:cur_k]
                                        _fast_mmm(
                                            1.0,
                                            rho3_batch_buf[:cur_k].reshape(
                                                (cur_k * nv2, nG)),
                                            W_GG_eff, 'N',
                                            X_b.reshape((cur_k * nv2, nG)))
                                    else:
                                        Y_b = Y_batch_buf[:cur_k]
                                        _fast_mmm(
                                            1.0,
                                            rho4_batch_buf[:cur_k].reshape(
                                                (cur_k * nc2, nG)),
                                            W_GG_eff, 'T',
                                            Y_b.reshape((cur_k * nc2, nG)))
                                    for bi in range(cur_k):
                                        if X_batch_buf is not None:
                                            _fast_mmm(
                                                factor, X_b[bi],
                                                rho4_batch_buf[bi], 'T',
                                                W_buf)
                                        else:
                                            _fast_mmm(
                                                factor, rho3_batch_buf[bi],
                                                Y_b[bi], 'T', W_buf)
                                        blk = W_buf.reshape(
                                            (nv_out, nv_out, nc_out, nc_out)
                                        ).transpose(0, 2, 1, 3)
                                        iK1_v = iK1_arr[bi]
                                        iK2_v = iK2_arr[bi]
                                        dest = iK1_v // kblocksize
                                        if dest == comm.rank:
                                            H_kmmKmm[
                                                iK1_v - ka_me, :, :, iK2_v
                                            ] += blk
                                        else:
                                            send_by_rank[dest].append(
                                                (iK1_v, iK2_v, blk.copy()))
                                else:
                                    for bi in range(cur_k):
                                        if sign_arr[bi] == -1:
                                            if W_GG_conj is None:
                                                W_GG_conj = W_GG_c.conj()
                                            W_GG_eff = W_GG_conj
                                        else:
                                            W_GG_eff = W_GG_c
                                        if X_batch_buf is not None:
                                            X0 = X_batch_buf[0]
                                            _fast_mmm(
                                                1.0, rho3_batch_buf[bi],
                                                W_GG_eff, 'N', X0)
                                            _fast_mmm(
                                                factor, X0,
                                                rho4_batch_buf[bi], 'T',
                                                W_buf)
                                        else:
                                            Y0 = Y_batch_buf[0]
                                            _fast_mmm(
                                                1.0, rho4_batch_buf[bi],
                                                W_GG_eff, 'T', Y0)
                                            _fast_mmm(
                                                factor, rho3_batch_buf[bi],
                                                Y0, 'T', W_buf)
                                        blk = W_buf.reshape(
                                            (nv_out, nv_out, nc_out, nc_out)
                                        ).transpose(0, 2, 1, 3)
                                        iK1_v = iK1_arr[bi]
                                        iK2_v = iK2_arr[bi]
                                        dest = iK1_v // kblocksize
                                        if dest == comm.rank:
                                            H_kmmKmm[
                                                iK1_v - ka_me, :, :, iK2_v
                                            ] += blk
                                        else:
                                            send_by_rank[dest].append(
                                                (iK1_v, iK2_v, blk.copy()))
                            self.context.timer.stop('Screened exchange')
                            n_iterations_done += cur_k

                    if send_by_rank is not None:
                        _exchange_remote_blocks(send_by_rank, nv_out, nc_out)

                if iq % (self.qd.nibzkpts // 5 + 1) == 0:
                    dt = time() - self._direct_kernel_t0
                    frac = (n_iterations_done / total_iterations
                            if total_iterations > 0 else 1)
                    tleft = (dt / frac - dt) if frac > 0 else 0
                    self.context.print(
                        '  Finished IBZ q-point %d/%d (%d iterations) in %s'
                        ' - Estimated %s left'
                        % (iq + 1, self.qd.nibzkpts, n_iterations_done,
                           timedelta(seconds=round(dt)),
                           timedelta(seconds=round(tleft))))
                continue

            for iQ in bz_indices:
                Q_c = self.qd.bzk_kc[iQ]
                with self.context.timer('Symop'):
                    sym = self.qd.sym_k[iQ]
                    U_cc = self.qd.symmetry.op_scc[sym]
                    time_reversal = self.qd.time_reversal_k[iQ]
                    sign = 1 - 2 * time_reversal
                    symop = QSymmetryOp(sym, U_cc, sign)
                    symop.check_q_Q_symmetry(Q_c, q_c)
                    M_vv = symop.get_M_vv(
                        qpd_q.gd.cell_cv, icell_cv=qpd_q.gd.icell_cv)
                    mypawcorr = pawcorr_q.remap_by_symop(symop, qG_Gv, M_vv)
                    q_rot_c = symop.apply(qpd_q.q_c)
                    i_cG_rot = symop.apply(i_cG_q)
                    shift_cache = {}

                if sign == -1 and W_GG_conj is None:
                    W_GG_conj = W_GG_c.conj()

                def get_I_G(k1_c, k2_c):
                    shift_raw = k1_c + q_rot_c - k2_c
                    assert np.allclose(shift_raw.round(), shift_raw)
                    shift_c = shift_raw.round().astype(int)
                    key = (int(shift_c[0]), int(shift_c[1]), int(shift_c[2]))
                    I_G = shift_cache.get(key)
                    if I_G is None:
                        I_G = np.ravel_multi_index(
                            i_cG_rot + shift_c[:, np.newaxis], N_c, 'wrap')
                        shift_cache[key] = I_G
                    return I_G

                k_items = list(enumerate(self.myKrange))
                can_batch_fft = (
                    pair_calc.blockcomm.size == 1
                    and qpd_q.gd.comm.size == 1
                    and np.dtype(qpd_q.dtype) == np.complex128
                    and getattr(qpd_q, 'blocksize', None) is None
                    and hasattr(qpd_q, '_get_batch_fftplans')
                    and hasattr(qpd_q, 'max_fft_batch_size')
                    and nG > 0)
                if can_batch_fft:
                    _mb = qpd_q.max_fft_batch_size()
                    _pl = qpd_q._get_batch_fftplans(_mb if _mb > 1 else None)
                    can_batch_fft = bool(_pl.tmp_R.flags.c_contiguous)
                for b0 in range(0, len(k_items), B_k):
                    k_chunk = k_items[b0:b0 + B_k]
                    cur_k = len(k_chunk)
                    ik1_arr = []
                    iK2_arr = []
                    sign_arr = []
                    if can_batch_fft:
                        fft_reqs = []
                        chunk_meta = []
                        for bi, (ik1, iK1) in enumerate(k_chunk):
                            kptv1_s = [get_kpt(s, iK1, self.vi, self.vf)
                                       for s in range(self.nspins)]
                            kptc1_s = [get_kpt(s, self.ikq_k[iK1],
                                               self.ci, self.cf)
                                       for s in range(self.nspins)]
                            iK2 = self.kd.find_k_plus_q(
                                Q_c, [kptv1_s[0].K])[0]
                            kptv2_s = [get_kpt(s, iK2, self.vi, self.vf)
                                       for s in range(self.nspins)]
                            kptc2_s = [get_kpt(s, self.ikq_k[iK2],
                                               self.ci, self.cf)
                                       for s in range(self.nspins)]
                            I_Gv = get_I_G(kptv1_s[0].k_c, kptv2_s[0].k_c)
                            I_Gc = get_I_G(kptc1_s[0].k_c, kptc2_s[0].k_c)
                            if use_direct_buf:
                                r3 = rho3_batch_buf[bi].reshape(
                                    (nv_out, nv_out, nG))
                                r4 = rho4_batch_buf[bi].reshape(
                                    (nc_out, nc_out, nG))
                                fft_reqs.append(
                                    (kptv1_s[0], kptv2_s[0], I_Gv, r3))
                                fft_reqs.append(
                                    (kptc1_s[0], kptc2_s[0], I_Gc, r4))
                            else:
                                nv1 = len(kptv1_s[0].eps_n)
                                nv2_l = len(kptv2_s[0].eps_n)
                                nc1 = len(kptc1_s[0].eps_n)
                                nc2_l = len(kptc2_s[0].eps_n)
                                r3 = np.empty((nv1, nv2_l, nG), dtype=complex)
                                r4 = np.empty((nc1, nc2_l, nG), dtype=complex)
                                fft_reqs.append(
                                    (kptv1_s[0], kptv2_s[0], I_Gv, r3))
                                fft_reqs.append(
                                    (kptc1_s[0], kptc2_s[0], I_Gc, r4))
                                if self.nspins == 2:
                                    r3s1 = np.empty(
                                        (nv1, nv2_l, nG), dtype=complex)
                                    r4s1 = np.empty(
                                        (nc1, nc2_l, nG), dtype=complex)
                                    fft_reqs.append(
                                        (kptv1_s[1], kptv2_s[1], I_Gv, r3s1))
                                    fft_reqs.append(
                                        (kptc1_s[1], kptc2_s[1], I_Gc, r4s1))
                                else:
                                    r3s1 = None
                                    r4s1 = None
                                chunk_meta.append(
                                    (bi, kptv1_s[0].K, kptv2_s[0].K,
                                     kptc1_s[0].K, kptc2_s[0].K,
                                     r3, r4, r3s1, r4s1))
                            ik1_arr.append(ik1)
                            iK2_arr.append(iK2)
                            sign_arr.append(symop.sign)

                        self._compute_density_matrices_batch(
                            fft_reqs, qpd_q, mypawcorr)

                        if use_direct_buf:
                            np.conjugate(
                                rho3_batch_buf[:cur_k],
                                out=rho3_batch_buf[:cur_k])
                        else:
                            for (bi, Kv1, Kv2, Kc1, Kc2,
                                 r3, r4, r3s1, r4s1) in chunk_meta:
                                if self.add_soc:
                                    r3 = self.spinors_data.rho_valence_valence(
                                        Kv1, Kv2, r3, r3s1)
                                    r4 = (self.spinors_data
                                          .rho_conduction_conduction(
                                              Kc1, Kc2, r4, r4s1))
                                np.conjugate(
                                    r3.reshape((nv2, nG)),
                                    out=rho3_batch_buf[bi])
                                rho4_batch_buf[bi] = r4.reshape((nc2, nG))
                    else:
                        for bi, (ik1, iK1) in enumerate(k_chunk):
                            kptv1_s = [get_kpt(s, iK1, self.vi, self.vf)
                                       for s in range(self.nspins)]
                            kptc1_s = [get_kpt(s, self.ikq_k[iK1],
                                               self.ci, self.cf)
                                       for s in range(self.nspins)]
                            iK2 = self.kd.find_k_plus_q(
                                Q_c, [kptv1_s[0].K])[0]
                            kptv2_s = [get_kpt(s, iK2, self.vi, self.vf)
                                       for s in range(self.nspins)]
                            kptc2_s = [get_kpt(s, self.ikq_k[iK2],
                                               self.ci, self.cf)
                                       for s in range(self.nspins)]

                            I_Gv = get_I_G(kptv1_s[0].k_c, kptv2_s[0].k_c)
                            rho3_nnG, _, eff_sign = self.get_density_matrix(
                                pair_calc, kptv1_s[0], kptv2_s[0],
                                pawcorr0=pawcorr_q, qpd=qpd_q,
                                symop=symop, iq=iq, pawcorr=mypawcorr,
                                I_G=I_Gv, out=rho3_out_buf)

                            I_Gc = get_I_G(kptc1_s[0].k_c, kptc2_s[0].k_c)
                            rho4_nnG, _, _ = self.get_density_matrix(
                                pair_calc, kptc1_s[0], kptc2_s[0],
                                pawcorr0=pawcorr_q, qpd=qpd_q,
                                symop=symop, iq=iq, pawcorr=mypawcorr,
                                I_G=I_Gc, out=rho4_out_buf)

                            if self.nspins == 2:
                                rho3s1_nnG, _, _ = self.get_density_matrix(
                                    pair_calc, kptv1_s[1], kptv2_s[1],
                                    pawcorr0=pawcorr_q, qpd=qpd_q,
                                    symop=symop, iq=iq, pawcorr=mypawcorr,
                                    I_G=I_Gv)
                                rho4s1_nnG, _, _ = self.get_density_matrix(
                                    pair_calc, kptc1_s[1], kptc2_s[1],
                                    pawcorr0=pawcorr_q, qpd=qpd_q,
                                    symop=symop, iq=iq, pawcorr=mypawcorr,
                                    I_G=I_Gc)
                            else:
                                rho3s1_nnG = None
                                rho4s1_nnG = None

                            if self.add_soc:
                                rho3_nnG = (
                                    self.spinors_data.rho_valence_valence(
                                        kptv1_s[0].K, kptv2_s[0].K,
                                        rho3_nnG, rho3s1_nnG))
                                rho4_nnG = (
                                    self.spinors_data
                                    .rho_conduction_conduction(
                                        kptc1_s[0].K, kptc2_s[0].K,
                                        rho4_nnG, rho4s1_nnG))

                            np.conjugate(rho3_nnG.reshape((nv2, nG)),
                                         out=rho3_batch_buf[bi])
                            rho4_batch_buf[bi] = rho4_nnG.reshape((nc2, nG))
                            ik1_arr.append(ik1)
                            iK2_arr.append(iK2)
                            sign_arr.append(eff_sign)

                    self.context.timer.start('Screened exchange')
                    if nG > 0 and nv2 > 0 and nc2 > 0:
                        if all(s == sign_arr[0] for s in sign_arr):
                            if sign_arr[0] == -1:
                                if W_GG_conj is None:
                                    W_GG_conj = W_GG_c.conj()
                                W_GG_eff = W_GG_conj
                            else:
                                W_GG_eff = W_GG_c
                            if X_batch_buf is not None:
                                X_b = X_batch_buf[:cur_k]
                                _fast_mmm(
                                    1.0,
                                    rho3_batch_buf[:cur_k].reshape(
                                        (cur_k * nv2, nG)),
                                    W_GG_eff, 'N',
                                    X_b.reshape((cur_k * nv2, nG)))
                                for bi in range(cur_k):
                                    _fast_mmm(factor, X_b[bi],
                                              rho4_batch_buf[bi], 'T', W_buf)
                                    H_kmmKmm[
                                        ik1_arr[bi], :, :, iK2_arr[bi]
                                    ] += W_buf.reshape(
                                        (nv_out, nv_out, nc_out, nc_out)
                                    ).transpose(0, 2, 1, 3)
                            else:
                                Y_b = Y_batch_buf[:cur_k]
                                _fast_mmm(
                                    1.0,
                                    rho4_batch_buf[:cur_k].reshape(
                                        (cur_k * nc2, nG)),
                                    W_GG_eff, 'T',
                                    Y_b.reshape((cur_k * nc2, nG)))
                                for bi in range(cur_k):
                                    _fast_mmm(factor, rho3_batch_buf[bi],
                                              Y_b[bi], 'T', W_buf)
                                    H_kmmKmm[
                                        ik1_arr[bi], :, :, iK2_arr[bi]
                                    ] += W_buf.reshape(
                                        (nv_out, nv_out, nc_out, nc_out)
                                    ).transpose(0, 2, 1, 3)
                        else:
                            for bi in range(cur_k):
                                if sign_arr[bi] == -1:
                                    if W_GG_conj is None:
                                        W_GG_conj = W_GG_c.conj()
                                    W_GG_eff = W_GG_conj
                                else:
                                    W_GG_eff = W_GG_c
                                if X_batch_buf is not None:
                                    X0 = X_batch_buf[0]
                                    _fast_mmm(1.0, rho3_batch_buf[bi],
                                              W_GG_eff, 'N', X0)
                                    _fast_mmm(factor, X0,
                                              rho4_batch_buf[bi], 'T', W_buf)
                                else:
                                    Y0 = Y_batch_buf[0]
                                    _fast_mmm(1.0, rho4_batch_buf[bi],
                                              W_GG_eff, 'T', Y0)
                                    _fast_mmm(factor, rho3_batch_buf[bi],
                                              Y0, 'T', W_buf)
                                H_kmmKmm[
                                    ik1_arr[bi], :, :, iK2_arr[bi]
                                ] += W_buf.reshape(
                                    (nv_out, nv_out, nc_out, nc_out)
                                ).transpose(0, 2, 1, 3)
                    self.context.timer.stop('Screened exchange')
                    n_iterations_done += cur_k

            if iq % (self.qd.nibzkpts // 5 + 1) == 0:
                dt = time() - self._direct_kernel_t0
                if total_iterations > 0:
                    frac = n_iterations_done / total_iterations
                else:
                    frac = 1
                if frac > 0:
                    tleft = dt / frac - dt
                else:
                    tleft = 0
                self.context.print(
                    '  Finished IBZ q-point %d/%d (%d iterations) in %s'
                    ' - Estimated %s left'
                    % (iq + 1, self.qd.nibzkpts, n_iterations_done,
                       timedelta(seconds=round(dt)),
                       timedelta(seconds=round(tleft))))

    @timer('add_indirect_kernel')
    def add_indirect_kernel(self, kptpair_factory, rhoex_KmmG, H_kmmKmm):
        comm = self.context.comm
        mySsize = self.myKsize * self.nv * self.nc
        if rhoex_KmmG is not None:
            if self.myKsize == 0:
                return
            rho_SG = np.ascontiguousarray(rhoex_KmmG.reshape((self.nS, -1)))
            rho_sG = self._rho_k_sG
            rhoV_sG = np.ascontiguousarray(rho_sG.conj() * self.v_G)
            H_sS = H_kmmKmm.reshape((mySsize, self.nS))
            with self.context.timer('Coulomb'):
                if H_sS.flags.c_contiguous:
                    mmm(1.0, rhoV_sG, 'N', rho_SG, 'T', 1.0, H_sS)
                else:
                    H_sS += rhoV_sG @ rho_SG.T
            return

        # Large-scale distributed path: stream peer blocks without all_gather
        nG = len(self.v_G)
        pair_per_k = self.nv * self.nc
        kblocks = Blocks1D(comm, self.nK)
        rhoV_sG = (np.ascontiguousarray(self._rho_k_sG.conj() * self.v_G)
                   if mySsize > 0 else None)
        H_sS = H_kmmKmm.reshape((mySsize, self.nS)) if mySsize > 0 else None
        max_bcast_bytes = 64 * 1024 * 1024
        row_chunk = max(1, max_bcast_bytes // max(1, nG * 16))
        with self.context.timer('Coulomb'):
            for r in range(comm.size):
                ra = min(r * kblocks.blocksize, self.nK)
                rb = min(ra + kblocks.blocksize, self.nK)
                r_rows = (rb - ra) * pair_per_k
                if r_rows <= 0:
                    continue
                s0 = ra * pair_per_k
                for off0 in range(0, r_rows, row_chunk):
                    off1 = min(off0 + row_chunk, r_rows)
                    if comm.rank == r:
                        peer_chunk = np.ascontiguousarray(
                            self._rho_k_sG[off0:off1])
                    else:
                        peer_chunk = np.empty((off1 - off0, nG), dtype=complex)
                    comm.broadcast(peer_chunk, r)
                    if mySsize > 0:
                        col0 = s0 + off0
                        col1 = s0 + off1
                        H_sub = H_sS[:, col0:col1]
                        if H_sub.flags.c_contiguous:
                            mmm(1.0, rhoV_sG, 'N', peer_chunk, 'T', 1.0, H_sub)
                        else:
                            H_sub += rhoV_sG @ peer_chunk.T

    def _compute_density_matrices_batch(self, requests, qpd, pawcorr):
        """Fill FFT batches across compatible pair-density requests."""
        if not requests:
            return
        nG = qpd.ngmax
        N_c = qpd.gd.N_c
        dv = float(qpd.gd.dv)
        max_batch = qpd.max_fft_batch_size()
        if max_batch > 1:
            plans = qpd._get_batch_fftplans(max_batch)
            tmp_R = plans.tmp_R
            tmp_Q_2d = plans.tmp_Q.reshape(max_batch, -1)
        else:
            plans = qpd._get_batch_fftplans(None)
            tmp_R = plans.tmp_R[np.newaxis]
            tmp_Q_2d = plans.tmp_Q.ravel()[np.newaxis]

        gather_fn = getattr(cgpaw, 'gather_fft_scaled', None)
        can_c_gather = (
            gather_fn is not None
            and tmp_Q_2d.dtype == np.complex128
            and tmp_Q_2d.dtype.isnative
            and tmp_Q_2d.flags.c_contiguous
            and tmp_Q_2d.flags.aligned)

        pending = []
        pos = 0

        def _flush():
            nonlocal pos
            if pos == 0:
                return
            with self.context.timer('fft'):
                if max_batch > 1:
                    plans.fft(pos)
                else:
                    plans.fft()
            for (out_arr, I_G_arr, n0, n1_c, m0, m1_c, b0, b1) in pending:
                dst_slice = out_arr[n0:n1_c, m0:m1_c]
                if (can_c_gather
                        and dst_slice.dtype == np.complex128
                        and dst_slice.dtype.isnative
                        and dst_slice.flags.aligned
                        and I_G_arr.dtype in (np.int32, np.int64)
                        and I_G_arr.dtype.isnative
                        and I_G_arr.flags.aligned
                        and not np.shares_memory(tmp_Q_2d, dst_slice)
                        and not np.shares_memory(I_G_arr, dst_slice)):
                    gather_fn(
                        tmp_Q_2d[b0:b1], I_G_arr, dv, dst_slice)
                else:
                    out_arr[n0:n1_c, m0:m1_c] = (
                        tmp_Q_2d[b0:b1, I_G_arr].reshape(
                            (n1_c - n0, m1_c - m0, nG)) * dv)
            pending.clear()
            pos = 0

        with self.context.timer('Calculate pair-densities'):
            has_pruned = (
                qpd.gd.comm.size == 1
                and np.dtype(qpd.dtype) == np.complex128
                and getattr(qpd, 'blocksize', None) is None
                and hasattr(qpd, '_get_pruned_fft_plan'))
            for kpt1, kpt2, I_G, out_arr in requests:
                n1_len = len(kpt1.eps_n)
                n2_len = len(kpt2.eps_n)
                if n1_len == 0 or n2_len == 0:
                    continue
                I_G_arr = np.ascontiguousarray(I_G)
                # Keep conjugated wavefunctions transient so cached KPoint
                # objects never retain uncharged memory.
                ut1_conj = kpt1.ut_nR[:n1_len].conj()

                if (has_pruned
                        and out_arr.dtype == np.complex128
                        and out_arr.dtype.isnative
                        and out_arr.flags.aligned
                        and qpd._get_pruned_fft_plan(
                            I_G_arr, is_real=False,
                            for_ifft=False) is not None):
                    _flush()
                    if n2_len <= max_batch:
                        n_chunk_p = max(1, max_batch // n2_len)
                        for n0 in range(0, n1_len, n_chunk_p):
                            n1_c = min(n0 + n_chunk_p, n1_len)
                            cnt = (n1_c - n0) * n2_len
                            bview = tmp_R[:cnt].reshape(
                                (n1_c - n0, n2_len, *N_c))
                            np.multiply(
                                ut1_conj[n0:n1_c, np.newaxis],
                                kpt2.ut_nR[np.newaxis, :n2_len],
                                out=bview)
                            with self.context.timer('fft'):
                                if not qpd.pruned_fft_scaled(
                                        tmp_R[:cnt], I_G_arr, dv,
                                        out_arr[n0:n1_c, :n2_len]):
                                    if max_batch > 1:
                                        plans.fft(cnt)
                                    else:
                                        plans.fft()
                                    out_arr[n0:n1_c, :n2_len] = (
                                        tmp_Q_2d[:cnt, I_G_arr].reshape(
                                            (n1_c - n0, n2_len, nG)) * dv)
                    else:
                        for n in range(n1_len):
                            ut1cc_R = ut1_conj[n]
                            for m0 in range(0, n2_len, max_batch):
                                m1_c = min(m0 + max_batch, n2_len)
                                cnt = m1_c - m0
                                np.multiply(
                                    ut1cc_R, kpt2.ut_nR[m0:m1_c],
                                    out=tmp_R[:cnt])
                                with self.context.timer('fft'):
                                    if not qpd.pruned_fft_scaled(
                                            tmp_R[:cnt], I_G_arr, dv,
                                            out_arr[n, m0:m1_c]):
                                        if max_batch > 1:
                                            plans.fft(cnt)
                                        else:
                                            plans.fft()
                                        out_arr[n, m0:m1_c] = (
                                            tmp_Q_2d[:cnt, I_G_arr] * dv)
                    continue

                if n2_len <= max_batch:
                    n0 = 0
                    while n0 < n1_len:
                        avail_rows = (max_batch - pos) // n2_len
                        if avail_rows == 0:
                            _flush()
                            avail_rows = max_batch // n2_len
                        n1_c = min(n0 + avail_rows, n1_len)
                        cnt = (n1_c - n0) * n2_len
                        bview = tmp_R[pos:pos + cnt].reshape(
                            (n1_c - n0, n2_len, *N_c))
                        np.multiply(
                            ut1_conj[n0:n1_c, np.newaxis],
                            kpt2.ut_nR[np.newaxis, :n2_len],
                            out=bview)
                        pending.append(
                            (out_arr, I_G_arr, n0, n1_c, 0, n2_len,
                             pos, pos + cnt))
                        pos += cnt
                        n0 = n1_c
                        if pos == max_batch:
                            _flush()
                else:
                    _flush()
                    for n in range(n1_len):
                        ut1cc_R = ut1_conj[n]
                        for m0 in range(0, n2_len, max_batch):
                            m1_c = min(m0 + max_batch, n2_len)
                            cnt = m1_c - m0
                            np.multiply(
                                ut1cc_R, kpt2.ut_nR[m0:m1_c],
                                out=tmp_R[:cnt])
                            pending.append(
                                (out_arr, I_G_arr, n, n + 1, m0, m1_c,
                                 0, cnt))
                            pos = cnt
                            _flush()
            _flush()

            with self.context.timer('gemm'):
                for kpt1, kpt2, _, out_arr in requests:
                    n1_len = len(kpt1.eps_n)
                    n2_len = len(kpt2.eps_n)
                    if n1_len > 0 and n2_len > 0 and len(kpt1.P_ani) > 0:
                        P1_ani = [P[:n1_len] for P in kpt1.P_ani]
                        P2_ami = [P[:n2_len] for P in kpt2.P_ani]
                        pawcorr.contract(P1_ani, P2_ami, out_arr)

    @timer('get_density_matrix')
    def get_density_matrix(self, pair_calc, kpt1, kpt2,
                           pawcorr0=None, qpd=None,
                           screened_potential=None,
                           *, symop=None, iq=None, pawcorr=None, I_G=None,
                           out=None):
        """Compute pair density matrix for a k-point pair.

        Either (pawcorr0, qpd) or screened_potential must be provided.
        Using (pawcorr0, qpd) directly avoids the need to store a
        ScreenedPotential object with all W_qGG.
        """
        from gpaw.response.g0w0 import QSymmetryOp, get_nmG
        if symop is None or iq is None:
            self.context.timer.start('Symop')
            symop, iq = QSymmetryOp.get_symop_from_kpair(self.kd, self.qd,
                                                         kpt1, kpt2)
            self.context.timer.stop('Symop')
        if qpd is None:
            qpd = screened_potential.qpd_q[iq]
        nG = qpd.ngmax
        if pawcorr is None or I_G is None:
            self.context.timer.start('Symop')
            if pawcorr0 is None:
                pawcorr0 = screened_potential.pawcorr_q[iq]
            pawcorr, I_G = symop.apply_symop_q(qpd, pawcorr0, kpt1, kpt2)
            self.context.timer.stop('Symop')

        n1_len = len(kpt1.eps_n)
        n2_len = len(kpt2.eps_n)
        if pair_calc.blockcomm.size != 1 or n1_len == 0 or n2_len == 0:
            rho_nnG = np.zeros((n1_len, n2_len, nG), complex)
            for n in range(n1_len):
                rho_nnG[n] = get_nmG(kpt1, kpt2, pawcorr, n, qpd, I_G,
                                     pair_calc, timer=self.context.timer)
            return rho_nnG, iq, symop.sign

        if out is not None and out.shape == (n1_len, n2_len, nG):
            rho_nnG = out
        else:
            rho_nnG = np.empty((n1_len, n2_len, nG), dtype=complex)
        bytes_per_pair = max(1, int(np.prod(qpd.gd.N_c)) * 16)
        max_fft_bytes = getattr(self, '_max_fft_bytes', 32 * 1024 * 1024)
        max_pairs = max(1, min(64, max_fft_bytes // bytes_per_pair))
        n_chunk = max(1, max_pairs // n2_len)

        with self.context.timer('Calculate pair-densities'):
            # Keep conjugated wavefunctions transient so cached KPoint
            # objects never retain uncharged memory.
            ut1_conj = kpt1.ut_nR[:n1_len].conj()
            use_pruned_fft = (
                qpd.gd.comm.size == 1
                and np.dtype(qpd.dtype) == np.complex128
                and getattr(qpd, 'blocksize', None) is None
                and hasattr(qpd, '_get_pruned_fft_plan')
                and rho_nnG.dtype == np.complex128
                and rho_nnG.dtype.isnative
                and rho_nnG.flags.aligned
                and qpd._get_pruned_fft_plan(
                    I_G, is_real=False, for_ifft=False) is not None)
            use_direct_fft = (
                not use_pruned_fft
                and qpd.gd.comm.size == 1
                and np.dtype(qpd.dtype) == np.complex128
                and getattr(qpd, 'blocksize', None) is None
                and hasattr(qpd, '_get_batch_fftplans')
                and hasattr(qpd, 'max_fft_batch_size'))
            dv = float(qpd.gd.dv)
            gather_fn = getattr(cgpaw, 'gather_fft_scaled', None)
            I_G_arr = np.ascontiguousarray(I_G)
            if use_direct_fft:
                max_batch = qpd.max_fft_batch_size()
                if max_batch > 1:
                    plans = qpd._get_batch_fftplans(max_batch)
                else:
                    plans = qpd._get_batch_fftplans(None)
                if not plans.tmp_R.flags.c_contiguous:
                    use_direct_fft = False
            if use_pruned_fft:
                buf_p = (
                    np.empty((min(n_chunk, n1_len) * n2_len, *qpd.gd.N_c),
                             dtype=complex)
                    if n2_len <= max_pairs
                    else np.empty((max_pairs, *qpd.gd.N_c), dtype=complex))
                if n2_len <= max_pairs:
                    for n0 in range(0, n1_len, n_chunk):
                        n1 = min(n0 + n_chunk, n1_len)
                        cnt = (n1 - n0) * n2_len
                        bview = buf_p[:cnt].reshape(
                            n1 - n0, n2_len, *qpd.gd.N_c)
                        np.multiply(ut1_conj[n0:n1, np.newaxis],
                                    kpt2.ut_nR[np.newaxis, :n2_len],
                                    out=bview)
                        with self.context.timer('fft'):
                            if not qpd.pruned_fft_scaled(
                                    buf_p[:cnt], I_G_arr, dv, rho_nnG[n0:n1]):
                                rho_nnG[n0:n1] = (
                                    qpd.fft_many(
                                        buf_p[:cnt], 0, I_G_arr).reshape(
                                            (n1 - n0, n2_len, nG)) * dv)
                else:
                    for n in range(n1_len):
                        ut1cc_R = ut1_conj[n]
                        for m0 in range(0, n2_len, max_pairs):
                            m1 = min(m0 + max_pairs, n2_len)
                            cnt = m1 - m0
                            np.multiply(
                                ut1cc_R, kpt2.ut_nR[m0:m1], out=buf_p[:cnt])
                            with self.context.timer('fft'):
                                if not qpd.pruned_fft_scaled(
                                        buf_p[:cnt], I_G_arr, dv,
                                        rho_nnG[n, m0:m1]):
                                    rho_nnG[n, m0:m1] = (
                                        qpd.fft_many(
                                            buf_p[:cnt], 0, I_G_arr) * dv)
            elif use_direct_fft:
                if max_batch > 1:
                    tmp_R = plans.tmp_R
                    tmp_Q_2d = plans.tmp_Q.reshape(max_batch, -1)
                else:
                    tmp_R = plans.tmp_R[np.newaxis]
                    tmp_Q_2d = plans.tmp_Q.ravel()[np.newaxis]
                use_c_gather = (
                    gather_fn is not None
                    and tmp_Q_2d.dtype == np.complex128
                    and tmp_Q_2d.dtype.isnative
                    and tmp_Q_2d.flags.c_contiguous
                    and tmp_Q_2d.flags.aligned
                    and rho_nnG.dtype == np.complex128
                    and rho_nnG.dtype.isnative
                    and rho_nnG.flags.aligned
                    and I_G_arr.dtype in (np.int32, np.int64)
                    and I_G_arr.dtype.isnative
                    and I_G_arr.flags.aligned
                    and not np.shares_memory(tmp_Q_2d, rho_nnG)
                    and not np.shares_memory(I_G_arr, rho_nnG))
                if n2_len <= max_batch:
                    n_chunk_d = max(1, max_batch // n2_len)
                    for n0 in range(0, n1_len, n_chunk_d):
                        n1 = min(n0 + n_chunk_d, n1_len)
                        cnt = (n1 - n0) * n2_len
                        bview = tmp_R[:cnt].reshape(
                            n1 - n0, n2_len, *qpd.gd.N_c)
                        np.multiply(ut1_conj[n0:n1, np.newaxis],
                                    kpt2.ut_nR[np.newaxis, :n2_len],
                                    out=bview)
                        with self.context.timer('fft'):
                            if max_batch > 1:
                                plans.fft(cnt)
                            else:
                                plans.fft()
                        if use_c_gather:
                            gather_fn(
                                tmp_Q_2d[:cnt], I_G_arr, dv, rho_nnG[n0:n1])
                        else:
                            rho_nnG[n0:n1] = (
                                tmp_Q_2d[:cnt, I_G].reshape(
                                    (n1 - n0, n2_len, nG)) * dv)
                else:
                    for n in range(n1_len):
                        ut1cc_R = ut1_conj[n]
                        for m0 in range(0, n2_len, max_batch):
                            m1 = min(m0 + max_batch, n2_len)
                            cnt = m1 - m0
                            np.multiply(
                                ut1cc_R, kpt2.ut_nR[m0:m1], out=tmp_R[:cnt])
                            with self.context.timer('fft'):
                                if max_batch > 1:
                                    plans.fft(cnt)
                                else:
                                    plans.fft()
                            if use_c_gather:
                                gather_fn(
                                    tmp_Q_2d[:cnt], I_G_arr, dv,
                                    rho_nnG[n, m0:m1])
                            else:
                                rho_nnG[n, m0:m1] = tmp_Q_2d[:cnt, I_G] * dv
            elif n2_len <= max_pairs:
                buf = np.empty(
                    (min(n_chunk, n1_len) * n2_len, *qpd.gd.N_c),
                    dtype=complex)
                for n0 in range(0, n1_len, n_chunk):
                    n1 = min(n0 + n_chunk, n1_len)
                    cnt = (n1 - n0) * n2_len
                    bview = buf[:cnt].reshape(n1 - n0, n2_len, *qpd.gd.N_c)
                    np.multiply(ut1_conj[n0:n1, np.newaxis],
                                kpt2.ut_nR[np.newaxis, :n2_len],
                                out=bview)
                    with self.context.timer('fft'):
                        rho_nnG[n0:n1] = (
                            qpd.fft_many(buf[:cnt], 0, I_G).reshape(
                                (n1 - n0, n2_len, nG)) * dv)
            else:
                buf = np.empty((max_pairs, *qpd.gd.N_c), dtype=complex)
                for n in range(n1_len):
                    ut1cc_R = ut1_conj[n]
                    for m0 in range(0, n2_len, max_pairs):
                        m1 = min(m0 + max_pairs, n2_len)
                        bview = buf[:m1 - m0]
                        np.multiply(ut1cc_R, kpt2.ut_nR[m0:m1], out=bview)
                        with self.context.timer('fft'):
                            rho_nnG[n, m0:m1] = (
                                qpd.fft_many(bview, 0, I_G) * dv)

            if nG > 0 and len(kpt1.P_ani) > 0:
                with self.context.timer('gemm'):
                    P1_ani = [P[:n1_len] for P in kpt1.P_ani]
                    P2_ami = [P[:n2_len] for P in kpt2.P_ani]
                    pawcorr.contract(P1_ani, P2_ami, rho_nnG)

        return rho_nnG, iq, symop.sign

    @cached_property
    def _chi0calc(self):
        return Chi0Calculator(
            self.gs, self.context.with_txt('chi0.txt'),
            wd=FrequencyDescriptor([0.0]),
            eta=0.001,
            ecut=self.ecut * Hartree,
            intraband=False,
            hilbert=False,
            nbands=self.nbands)

    @cached_property
    def blockcomm(self):
        return self._chi0calc.chi0_body_calc.blockcomm

    @cached_property
    def wcontext(self):
        # XXX This was world but I changed it to self.context.comm.
        # Why was it world??  --askhl
        return ResponseContext(txt='w.txt', comm=self.context.comm)

    @cached_property
    def _wcalc(self):
        return initialize_w_calculator(
            self._chi0calc, self.wcontext,
            coulomb=self.coulomb,
            integrate_gamma=self.integrate_gamma,
            q0_correction=self.q0_correction)

    @timer('calculate_screened_potential')
    def calculate_screened_potential(self):
        """Calculate W_GG(q).

        Note: This method is no longer called during the standard BSE
        calculation path. It is kept for backward compatibility.
        The direct kernel now computes W_GG on the fly, one IBZ q-point
        at a time, to avoid storing all W_qGG simultaneously.
        """

        pawcorr_q = []
        W_qGG = []
        qpd_q = []

        t0 = time()
        self.context.print('Calculating screened potential')
        for iq, q_c in enumerate(self.qd.ibzk_kc):
            chi0 = self._chi0calc.calculate(q_c)
            W_wGG = self._wcalc.calculate_W_wGG(chi0)
            W_GG = W_wGG[0]
            # This is such a terrible way to access the paw
            # corrections. Attributes should not be groped like
            # this... Change in the future! XXX
            pawcorr_q.append(self._chi0calc.chi0_body_calc.pawcorr)
            qpd_q.append(chi0.qpd)
            W_qGG.append(W_GG)

            if iq % (self.qd.nibzkpts // 5 + 1) == 2:
                dt = time() - t0
                tleft = dt * self.qd.nibzkpts / (iq + 1) - dt
                self.context.print(
                    '  Finished {} q-points in {} - Estimated {} left'.format(
                        iq + 1, timedelta(seconds=round(dt)), timedelta(
                            seconds=round(tleft))))

        return ScreenedPotential(pawcorr_q, W_qGG, qpd_q)

    def _compute_screened_potential_for_q(self, q_c):
        """Compute chi0, W_GG, PAW corrections, and PW descriptor for one
        q-point.

        Returns (W_GG, pawcorr, qpd) tuple. This is used by the direct
        kernel to process one IBZ q-point at a time without storing all
        W_qGG in memory.
        """
        chi0 = self._chi0calc.calculate(q_c)
        W_wGG = self._wcalc.calculate_W_wGG(chi0)
        assert W_wGG.shape[0] == 1  # there should only be 1 frequency point
        W_GG = W_wGG[0]
        pawcorr = self._chi0calc.chi0_body_calc.pawcorr
        qpd = chi0.qpd
        return W_GG, pawcorr, qpd

    @timer('diagonalize')
    def diagonalize_bse_matrix(self, bsematrix):
        self.context.print('Diagonalizing Hamiltonian')
        if self.use_tammdancoff:
            return bsematrix.diagonalize_tammdancoff(self)
        else:
            return bsematrix.diagonalize_nontammdancoff(self)

    @timer('get_bse_matrix')
    def get_bse_matrix(self, optical=True, irreducible=False):
        """Calculate BSE matrix."""
        return self.calculate(optical=optical, irreducible=irreducible)

    @timer('get_spectral_weights')
    def get_spectral_weights(self, eig_data, df_S, mode_c):
        if mode_c is None:
            rho_S = (self.rho_SG[:, 0] if self.rho_SG is not None
                     else self._rho_S0)
        else:
            G_Gc = self.G_Gc
            index = np.where(np.all(np.round(G_Gc) == mode_c, axis=1))[0][0]
            rho_S = self.rhomag_SG[:, index]

        w_T, v_St = eig_data[0], eig_data[1]
        exclude_S = eig_data[2]
        comm = self.context.comm
        nS = self.nS - len(exclude_S)
        ns = -(-nS // comm.size)
        dft_S = np.delete(df_S, exclude_S)
        rhot_S = np.delete(rho_S, exclude_S)
        C_T = np.zeros(nS, complex)
        # Calculate the spectral weights C_T
        if self.use_tammdancoff:
            df_sqrt_S = np.sqrt(np.maximum(dft_S, 0.0))
            A_t = np.dot(rhot_S * df_sqrt_S, v_St)
            if comm.size == 1:
                C_T = A_t.conj() * A_t
            else:
                grid = BlacsGrid(comm, comm.size, 1)
                desc = grid.new_descriptor(nS, 1, ns, 1)
                C_t = desc.empty(dtype=complex)
                C_t[:, 0] = A_t.conj() * A_t
                C_T = desc.collect_on_master(C_t)[:, 0]
                if comm.rank != 0:
                    C_T = np.empty(nS, dtype=complex)
                comm.broadcast(C_T, 0)
        else:
            if comm.rank == 0:
                A_T = np.dot(rhot_S, v_St)
                B_T = np.dot(rhot_S * dft_S, v_St)
                tmp = np.dot(v_St.conj().T, v_St)
                overlap_TT = np.linalg.inv(tmp)
                C_T = np.dot(B_T.conj(), overlap_TT.T) * A_T
            comm.broadcast(C_T, 0)

        return w_T, C_T

    def _cache_eig_data(self, irreducible, optical):
        if (not hasattr(self, 'eig_data')
            or self.eig_data_irreducible != irreducible
            or self.eig_data_optical != optical):
            bsematrix = self.calculate(optical=optical,
                                       irreducible=irreducible,
                                       _lower_triangle_only=True)
            self.eig_data = self.diagonalize_bse_matrix(bsematrix)
            self.eig_data_irreducible = irreducible
            self.eig_data_optical = optical

    def _vchi_prefactor(self):
        """Prefactor 4 pi / (V q^2) of v * chi, where q^2 = 1 for q = 0."""
        prefactor = 4 * np.pi / self.gs.volume
        if not np.allclose(self.q_c, 0.0):
            cell_cv = self.gs.gd.cell_cv
            rcell_cv = 2 * np.pi * np.linalg.inv(cell_cv).T
            q_v = np.dot(self.q_c, rcell_cv)
            prefactor /= np.dot(q_v, q_v)
        return prefactor

    def _finalize_vchi(self, w_w, vchi_w, w_T, C_T,
                       add_antiresonant, write_eig):
        if write_eig is not None:
            assert isinstance(write_eig, str)
            if self.context.comm.rank == 0:
                write_bse_eigenvalues(write_eig, self.mode,
                                      w_T * Hartree, C_T)

        # Check f-sum rule
        nv = self.gs.nvalence
        dw_w = (w_w[1:] - w_w[:-1]) / Hartree
        wvchi_w = (w_w[1:] * vchi_w[1:] + w_w[:-1] * vchi_w[:-1]) / Hartree / 2
        N = -np.dot(dw_w, wvchi_w.imag) * self.gs.volume / (2 * np.pi**2)
        Nt = np.dot(w_T, C_T).real
        if add_antiresonant:
            Nt *= 2  # multiply by 2 to account for antiresonant transitions
        self.context.print('', flush=False)
        self.context.print('Checking f-sum rule', flush=False)
        self.context.print(f'  Valence electrons : {nv}', flush=False)
        self.context.print(f'  Frequency integral: {N:f}', flush=False)
        self.context.print(f'  Sum of weights    : {Nt:f}', flush=False)
        self.context.print('')

    @timer('get_vchi')
    def get_vchi(self, w_w=None, eta=0.1, optical=True, write_eig=None,
                 mode_c=None, irreducible=False,
                 solver=None, max_iter=None, tol=None, max_w_bytes=None):
        """Returns v * chi where v is the bare Coulomb interaction."""
        active_solver = self.solver if solver is None else solver
        if active_solver in ('haydock', 'lanczos'):
            return self.get_vchi_haydock(
                w_w=w_w, eta=eta, optical=optical, write_eig=write_eig,
                mode_c=mode_c, irreducible=irreducible,
                max_iter=max_iter, tol=tol, max_w_bytes=max_w_bytes)
        if active_solver != 'dense':
            raise ValueError(
                f"Invalid BSE solver {active_solver!r}; expected 'dense', "
                "'haydock', or 'lanczos'.")

        self._cache_eig_data(irreducible, optical)
        self.context.print(f'Calculating response function at {len(w_w)} '
                           'frequency points')

        w_T, C_T = self.get_spectral_weights(self.eig_data,
                                             self.df_S, mode_c)

        # Do not add anti-resonant poles for non-TDA or magnetic susceptibility
        # XXX: verify that this is correct!
        add_antiresonant = self.use_tammdancoff and mode_c is None
        vchi_w = sum_over_poles((w_w + 1j * eta) / Hartree, w_T, C_T,
                                add_antiresonant=add_antiresonant)
        vchi_w *= self._vchi_prefactor()
        self._finalize_vchi(w_w, vchi_w, w_T, C_T,
                            add_antiresonant, write_eig)
        return vchi_w

    @timer('get_vchi_haydock')
    def get_vchi_haydock(self, w_w=None, eta=0.1, optical=True,
                         write_eig=None, mode_c=None, irreducible=False,
                         max_iter=None, tol=None, max_w_bytes=None):
        """Matrix-free Haydock-Lanczos solver for TDA BSE optical spectra.

        Avoids allocating or diagonalizing the O(N_S^2) BSE Hamiltonian,
        using O(N_S) vector storage and streaming/bounded-cache kernels.
        """
        from gpaw.response.g0w0 import QSymmetryOp

        if not self.use_tammdancoff or mode_c is not None:
            raise NotImplementedError(
                'Matrix-free Haydock-Lanczos BSE requires Tamm-Dancoff '
                'approximation and mode_c=None.')

        max_iter = self.haydock_max_iter if max_iter is None else int(max_iter)
        if max_iter < 1:
            raise ValueError('haydock_max_iter must be >= 1')
        tol = self.haydock_tol if tol is None else float(tol)
        if max_w_bytes is None:
            max_w_bytes = self._max_w_bytes

        kptpair_factory, pair_calc, _, _ = self._prepare_pair_densities(
            optical=optical, irreducible=irreducible)

        w_w = np.asarray(w_w, dtype=float)
        self.context.print(
            f'Calculating response function at {len(w_w)} frequency points '
            f'via matrix-free Haydock-Lanczos (max_iter={max_iter})')
        if len(w_w) == 0:
            vchi_w = np.zeros(0, dtype=complex)
            self._finalize_vchi(
                w_w, vchi_w, np.empty(0), np.empty(0), True, write_eig)
            return vchi_w

        exclude_S = np.where(np.abs(self.deps_S) > self.deps_max)[0]
        keep_mask = np.ones(self.nS, dtype=bool)
        keep_mask[exclude_S] = False
        keep_idx = np.flatnonzero(keep_mask)
        nR = len(keep_idx)
        if nR == 0:
            vchi_w = np.zeros(len(w_w), dtype=complex)
            self._finalize_vchi(
                w_w, vchi_w, np.empty(0), np.empty(0), True, write_eig)
            return vchi_w

        df_R = self.df_S[keep_idx]
        if np.any(df_R < -1e-12):
            raise NotImplementedError(
                'Matrix-free Haydock-Lanczos BSE requires non-negative '
                'occupation differences.')
        df_sqrt_S = np.zeros(self.nS, dtype=float)
        df_sqrt_S[keep_idx] = np.sqrt(np.maximum(df_R, 0.0))

        comm = self.context.comm
        mySsize = self.myKsize * self.nv * self.nc
        iS0 = self.myKrange[0] * self.nv * self.nc if self.myKsize > 0 else 0
        # Keep compact Haydock Lanczos vectors in k-owned order so exchange
        # and direct kernels never need R<->k Alltoallv redistributions.
        kr0_me = int(np.searchsorted(keep_idx, iS0, side='left'))
        kr1_me = int(np.searchsorted(keep_idx, iS0 + mySsize, side='left'))
        keep_loc = keep_idx[kr0_me:kr1_me]
        active_k_loc = np.ascontiguousarray(keep_loc - iS0, dtype=int)
        n_active_k = len(active_k_loc)
        full_active_k = (n_active_k == mySsize)

        deps_loc = self.deps_S[keep_loc]
        rho_S = self.rho_SG[:, 0] if self.rho_SG is not None else self._rho_S0
        r0_loc = df_sqrt_S[keep_loc] * rho_S[keep_loc].conj()
        beta0_sq = np.array(
            [float(np.vdot(r0_loc, r0_loc).real)
             if n_active_k > 0 else 0.0],
            dtype=np.float64)
        if comm.size > 1:
            comm.sum(beta0_sq)
            if comm.rank == 0:
                beta0_sq[0] = np.sqrt(max(beta0_sq[0], 0.0))
            comm.broadcast(beta0_sq, 0)
        else:
            beta0_sq[0] = np.sqrt(max(beta0_sq[0], 0.0))
        beta0 = float(beta0_sq[0])
        if beta0 == 0.0:
            vchi_w = np.zeros(len(w_w), dtype=complex)
            self._finalize_vchi(
                w_w, vchi_w, np.empty(0), np.empty(0), True, write_eig)
            return vchi_w

        df_sqrt_loc = df_sqrt_S[iS0:iS0 + mySsize]
        df_sqrt_R_loc = df_sqrt_S[keep_loc]
        nG_ex = len(self.v_G)
        vol = self.gs.volume
        kblocks = Blocks1D(comm, self.nK) if comm.size > 1 else None
        nvc = self.nv * self.nc

        sx_k_loc = (None if full_active_k
                    else np.zeros(mySsize, dtype=complex))

        y_loc = np.zeros(mySsize, dtype=complex)
        y_dir_loc = None
        dir_send_buf = None
        sx_needed_buf = None

        w_spill_dir = None
        evals = np.empty(0)
        C_T = np.empty(0)
        vchi_w = np.zeros(len(w_w), dtype=complex)
        ctrl = np.zeros(4, dtype=np.float64)
        root_exc: Exception | None = None
        it = 0
        converged = False
        last_rel = None
        n_basis = min(max_iter, nR)

        try:
            # Upfront collective W_GG & symmetry/index preparation.
            # Zero-work ranks (myKsize == 0) participate in all collective
            # screening calls while skipping W caching, disk spill, and
            # pair-density contractions.
            iq_entries = []
            W_cache: dict[int, np.ndarray] = {}
            W_spill: dict[int, str] = {}
            rho_cache: dict[tuple[int, int],
                            tuple[np.ndarray, np.ndarray, int]] = {}
            W_cache_bytes = 0
            paw_cache_bytes = 0
            rho_cache_bytes = 0
            has_spill = False
            total_budget = 0
            scratch_bytes = 0
            max_batch = 1
            T_flat = np.empty(0, dtype=complex)
            U_flat = np.empty(0, dtype=complex)
            y_tmp_buf = np.empty((self.nv, self.nc), dtype=complex)
            rho3_out_flat = None
            rho4_out_flat = None

            if self.mode != 'RPA':
                get_kpt_cached = self._create_bse_kpt_caches()
                bz2ibz = self.qd.bz2ibz_k
                iq_to_bz_indices = [np.where(bz2ibz == iq)[0]
                                    for iq in range(self.qd.nibzkpts)]
                local_ranks = _get_local_ranks(comm)
                local_budget = (
                    min(256 * 1024**2, (2 * 1024**3) // max(1, local_ranks))
                    if max_w_bytes is None else int(max_w_bytes))
                total_budget = max(0, int(comm.min_scalar(int(local_budget))))
                reserved_scratch = (
                    min(16 * 1024**2, total_budget // 4)
                    if total_budget >= 64 * 1024 else 0)

                kpt_c_by_K = (
                    [self.gs.ibz2bz[K].map_kpoint() for K in range(self.nK)]
                    if self.myKsize > 0 else None)

                prep_err: Exception | None = None
                for iq_idx in range(self.qd.nibzkpts):
                    q_c = self.qd.ibzk_kc[iq_idx]
                    W_GG, pawcorr_q, qpd_q = (
                        self._compute_screened_potential_for_q(q_c))
                    if self.myKsize == 0:
                        del W_GG, pawcorr_q, qpd_q
                        continue
                    if prep_err is not None:
                        continue
                    nG = qpd_q.ngmax
                    if nG == 0:
                        continue

                    W_GG_c = np.ascontiguousarray(W_GG)
                    nbytes_w = int(W_GG_c.nbytes)
                    if (W_cache_bytes + paw_cache_bytes + nbytes_w
                            + reserved_scratch <= total_budget):
                        W_cache[iq_idx] = W_GG_c
                        W_cache_bytes += nbytes_w
                    else:
                        try:
                            if w_spill_dir is None:
                                w_spill_dir = tempfile.TemporaryDirectory(
                                    prefix=f'gpaw_bse_w_r{comm.rank}_')
                            spill_path = os.path.join(
                                w_spill_dir.name, f'w_{iq_idx}.npy')
                            np.save(spill_path, W_GG_c, allow_pickle=False)
                            W_spill[iq_idx] = spill_path
                        except Exception as exc:
                            prep_err = exc
                            continue
                    del W_GG, W_GG_c

                    qG_Gv = qpd_q.get_reciprocal_vectors(add_q=True)
                    paw_cache_bytes += (
                        int(qG_Gv.nbytes) + _pawcorr_nbytes(pawcorr_q))
                    N_c = qpd_q.gd.N_c
                    i_cG_q = np.unravel_index(qpd_q.Q_qG[0], N_c)

                    # Order BZ q-points by time-reversal sign so batched GEMMs
                    # group (iQ, ik1) pairs with matching effective sign.
                    bz_indices = sorted(
                        (int(iQ) for iQ in iq_to_bz_indices[iq_idx]),
                        key=lambda iQ: int(self.qd.time_reversal_k[iQ]))

                    iq_bz_list = []
                    for iQ in bz_indices:
                        Q_c = self.qd.bzk_kc[iQ]
                        sym = self.qd.sym_k[iQ]
                        U_cc = self.qd.symmetry.op_scc[sym]
                        time_reversal = self.qd.time_reversal_k[iQ]
                        sign = 1 - 2 * time_reversal
                        symop = QSymmetryOp(sym, U_cc, sign)
                        symop.check_q_Q_symmetry(Q_c, q_c)
                        M_vv = symop.get_M_vv(
                            qpd_q.gd.cell_cv, icell_cv=qpd_q.gd.icell_cv)
                        mypawcorr = pawcorr_q.remap_by_symop(
                            symop, qG_Gv, M_vv)
                        pb = _pawcorr_nbytes(mypawcorr)
                        if (W_cache_bytes + paw_cache_bytes + pb
                                + reserved_scratch <= total_budget):
                            paw_cache_bytes += pb
                        else:
                            mypawcorr = None

                        q_rot_c = symop.apply(qpd_q.q_c)
                        i_cG_rot = symop.apply(i_cG_q)
                        shift_cache = {}
                        k_entries = []
                        for ik1, iK1 in enumerate(self.myKrange):
                            iK2 = int(self.kd.find_k_plus_q(Q_c, [iK1])[0])
                            k1_v_c = kpt_c_by_K[iK1]
                            k2_v_c = kpt_c_by_K[iK2]
                            k1_c_c = kpt_c_by_K[self.ikq_k[iK1]]
                            k2_c_c = kpt_c_by_K[self.ikq_k[iK2]]

                            shift_v = k1_v_c + q_rot_c - k2_v_c
                            assert np.allclose(shift_v.round(), shift_v)
                            sv_c = shift_v.round().astype(int)
                            kv = (int(sv_c[0]), int(sv_c[1]), int(sv_c[2]))
                            I_Gv = shift_cache.get(kv)
                            if I_Gv is None:
                                I_Gv = np.ravel_multi_index(
                                    i_cG_rot + sv_c[:, np.newaxis],
                                    N_c, 'wrap')
                                shift_cache[kv] = I_Gv
                                paw_cache_bytes += int(I_Gv.nbytes)

                            shift_c = k1_c_c + q_rot_c - k2_c_c
                            assert np.allclose(shift_c.round(), shift_c)
                            sc_c = shift_c.round().astype(int)
                            kc = (int(sc_c[0]), int(sc_c[1]), int(sc_c[2]))
                            I_Gc = shift_cache.get(kc)
                            if I_Gc is None:
                                I_Gc = np.ravel_multi_index(
                                    i_cG_rot + sc_c[:, np.newaxis],
                                    N_c, 'wrap')
                                shift_cache[kc] = I_Gc
                                paw_cache_bytes += int(I_Gc.nbytes)

                            k_entries.append((ik1, iK1, iK2, I_Gv, I_Gc, iK2))
                        iq_bz_list.append(
                            (iQ, sign, symop, M_vv, mypawcorr, k_entries))

                    iq_entries.append(
                        (iq_idx, qpd_q, pawcorr_q, qG_Gv, iq_bz_list))

                if comm.size > 1:
                    if comm.max_scalar(1 if prep_err is not None else 0):
                        if prep_err is not None:
                            raise prep_err
                        raise RuntimeError(
                            'BSE Haydock W spill I/O failed on a peer rank.')
                    has_spill = bool(
                        comm.max_scalar(1 if W_spill else 0))
                elif prep_err is not None:
                    raise prep_err
                else:
                    has_spill = bool(W_spill)

                iq_view_descs = []
                if self.myKsize > 0 and iq_entries:
                    y_dir_loc = np.zeros(
                        (self.myKsize, self.nv, self.nc), dtype=complex)
                    max_nG = max(e[1].ngmax for e in iq_entries)
                    pair_scratch = max(1, 2 * nvc * max_nG * 16)
                    budget_scratch = max(
                        pair_scratch,
                        min(16 * 1024**2, max(0, total_budget // 4)))
                    max_batch = max(
                        1, min(256, budget_scratch // pair_scratch))
                    T_flat = np.empty(max_batch * nvc * max_nG, dtype=complex)
                    U_flat = np.empty(max_batch * nvc * max_nG, dtype=complex)
                    scratch_bytes = int(T_flat.nbytes + U_flat.nbytes)
                    use_direct_buf = (
                        not self.add_soc and self.nspins == 1
                        and pair_calc.blockcomm.size == 1)
                    if use_direct_buf:
                        rho3_out_flat = np.empty(
                            self.nv * self.nv * max_nG, dtype=complex)
                        rho4_out_flat = np.empty(
                            self.nc * self.nc * max_nG, dtype=complex)
                        scratch_bytes += int(
                            rho3_out_flat.nbytes + rho4_out_flat.nbytes)
                    # Prebuild per-q workspace views once per Haydock run so
                    # matvec avoids repeated per-q/per-entry reshapes.
                    nv_h = self.nv
                    nc_h = self.nc
                    for (_, qpd_q, _, _, _) in iq_entries:
                        nG = qpd_q.ngmax
                        B_iq = max(
                            1, min(max_batch, len(T_flat) // (nvc * nG)))
                        total_el = B_iq * nvc * nG
                        T_sub = T_flat[:total_el]
                        U_sub = U_flat[:total_el]
                        T_2d = T_sub.reshape((B_iq * nvc, nG))
                        T_vcG = T_sub.reshape((B_iq, nv_h, nc_h * nG))
                        U_2d = U_sub.reshape((B_iq * nvc, nG))
                        U_vc_G = U_sub.reshape((B_iq, nv_h, nc_h, nG))
                        # After W GEMM, T_sub is dead and reused as batched
                        # transpose workspace for U -> (B_iq, nv, nG, nc).
                        U_trans_4d = T_sub.reshape((B_iq, nv_h, nG, nc_h))
                        U_trans_3d = T_sub.reshape((B_iq, nv_h * nG, nc_h))
                        # Disjoint single-entry transpose views in U_sub for
                        # W-folded cache hits (avoids aliasing T_sub).
                        T0_vcG_3d = T_sub[:nvc * nG].reshape(
                            (nv_h, nc_h, nG))
                        T0_trans_3d = U_sub[:nvc * nG].reshape(
                            (nv_h, nG, nc_h))
                        T0_trans_2d = U_sub[:nvc * nG].reshape(
                            (nv_h * nG, nc_h))
                        r3_buf = (
                            rho3_out_flat[:nv_h * nv_h * nG].reshape(
                                (nv_h, nv_h, nG))
                            if rho3_out_flat is not None else None)
                        r4_buf = (
                            rho4_out_flat[:nc_h * nc_h * nG].reshape(
                                (nc_h, nc_h, nG))
                            if rho4_out_flat is not None else None)
                        iq_view_descs.append(
                            (B_iq, T_2d, T_vcG, U_2d, U_vc_G,
                             U_trans_4d, U_trans_3d,
                             T0_vcG_3d, T0_trans_3d, T0_trans_2d,
                             r3_buf, r4_buf))
                iq_total_entries = {
                    iq_i: sum(len(k_e) for *_, k_e in bz_l)
                    for iq_i, _, _, _, bz_l in iq_entries}
                iq_folded_count = {iq_i: 0 for iq_i in iq_total_entries}
                iq_all_folded = {
                    iq_i: (tot == 0) for iq_i, tot in iq_total_entries.items()}

                if comm.size > 1:
                    if self.myKsize > 0 and iq_entries:
                        needed_set = {
                            k_e[2] for _, _, _, _, bz_list in iq_entries
                            for _, _, _, _, _, k_list in bz_list
                            for k_e in k_list}
                        needed_K2 = np.array(sorted(needed_set), dtype=int)
                    else:
                        needed_K2 = np.empty(0, dtype=int)
                    k2_pos_map = {
                        int(k): idx for idx, k in enumerate(needed_K2)}
                    for _, _, _, _, bz_list in iq_entries:
                        for _, _, _, _, _, k_list in bz_list:
                            for idx, (ik1, iK1, iK2, I_Gv, I_Gc, _) in (
                                    enumerate(k_list)):
                                k_list[idx] = (
                                    ik1, iK1, iK2, I_Gv, I_Gc,
                                    k2_pos_map[int(iK2)])

                    req_k_rcounts = (
                        np.bincount(
                            needed_K2 // kblocks.blocksize,
                            minlength=comm.size).astype(int)
                        if len(needed_K2) > 0
                        else np.zeros(comm.size, dtype=int))
                    req_k_rdispls = np.zeros(comm.size, dtype=int)
                    req_k_rdispls[1:] = np.cumsum(req_k_rcounts[:-1])

                    ones = np.ones(comm.size, dtype=int)
                    displs_1 = np.arange(comm.size, dtype=int)
                    send_k_counts = np.empty(comm.size, dtype=int)
                    comm.alltoallv(
                        req_k_rcounts, ones, displs_1,
                        send_k_counts, ones, displs_1)
                    send_k_sdispls = np.zeros(comm.size, dtype=int)
                    send_k_sdispls[1:] = np.cumsum(send_k_counts[:-1])
                    n_send_k = int(send_k_counts.sum())
                    send_k_global = np.empty(n_send_k, dtype=int)
                    comm.alltoallv(
                        needed_K2, req_k_rcounts, req_k_rdispls,
                        send_k_global, send_k_counts, send_k_sdispls)
                    ka_me = self.myKrange[0] if self.myKsize > 0 else 0
                    send_k_local = np.ascontiguousarray(
                        send_k_global - ka_me, dtype=int)

                    dir_scounts = send_k_counts * nvc
                    dir_sdispls = send_k_sdispls * nvc
                    dir_rcounts = req_k_rcounts * nvc
                    dir_rdispls = req_k_rdispls * nvc
                    dir_send_buf = np.empty(n_send_k * nvc, dtype=complex)
                    sx_needed_buf = np.empty(
                        (len(needed_K2), self.nv, self.nc), dtype=complex)

            def matvec(x_loc: np.ndarray) -> np.ndarray:
                nonlocal rho_cache_bytes
                y_loc_R = deps_loc * x_loc
                if full_active_k:
                    sx_k_cur = df_sqrt_R_loc * x_loc
                else:
                    if n_active_k > 0:
                        sx_k_loc[active_k_loc] = df_sqrt_R_loc * x_loc
                    sx_k_cur = sx_k_loc

                if not irreducible and nG_ex > 0:
                    if mySsize > 0:
                        u_loc = self._rho_k_sG.T @ sx_k_cur
                    else:
                        u_loc = np.zeros(nG_ex, dtype=complex)
                    if comm.size > 1:
                        comm.sum(u_loc)
                    if mySsize > 0:
                        v_u_conj = (self.v_G * u_loc).conj()
                        y_loc[:] = (df_sqrt_loc / vol) * (
                            self._rho_k_sG @ v_u_conj).conj()
                elif mySsize > 0:
                    y_loc.fill(0.0)

                if self.mode != 'RPA':
                    if comm.size == 1:
                        sx_Kvc = sx_k_cur.reshape((self.nK, self.nv, self.nc))
                    else:
                        if n_send_k > 0:
                            dir_send_buf[:] = sx_k_cur.reshape(
                                (self.myKsize, nvc))[send_k_local].ravel()
                        comm.alltoallv(
                            dir_send_buf, dir_scounts, dir_sdispls,
                            sx_needed_buf.ravel(), dir_rcounts, dir_rdispls)
                        sx_Kvc = sx_needed_buf
                    factor = -0.5 * (self.add_soc + 1)
                    nv_out = self.nv
                    nc_out = self.nc

                    spill_err: Exception | None = None
                    if self.myKsize > 0 and iq_entries:
                        y_dir_loc.fill(0.0)

                        ik1_list = []
                        rho3_list = []

                        for ((iq_idx, qpd_q, pawcorr_q, qG_Gv, iq_bz_list),
                             (B_iq, T_2d, T_vcG, U_2d, U_vc_G,
                              U_trans_4d, U_trans_3d,
                              T0_vcG_3d, T0_trans_3d, T0_trans_2d,
                              rho3_out_buf, rho4_out_buf)) in zip(
                                  iq_entries, iq_view_descs):
                            if iq_all_folded[iq_idx]:
                                W_GG_c = None
                            else:
                                W_GG_c = W_cache.get(iq_idx)
                                if W_GG_c is None:
                                    if spill_err is not None:
                                        continue
                                    try:
                                        W_GG_c = np.load(
                                            W_spill[iq_idx],
                                            allow_pickle=False)
                                    except Exception as exc:
                                        spill_err = exc
                                        continue

                            nG = qpd_q.ngmax
                            cur = 0
                            cur_eff_sign = 0

                            def _flush_batch():
                                nonlocal cur
                                if cur == 0:
                                    return
                                n_rows = cur * nvc
                                trans_b = 'C' if cur_eff_sign == -1 else 'T'
                                _fast_mmm(
                                    1.0, T_2d[:n_rows], W_GG_c,
                                    trans_b, U_2d[:n_rows])
                                # Batched transpose into dead T_flat workspace
                                U_trans_4d[:cur] = (
                                    U_vc_G[:cur].transpose(0, 1, 3, 2))
                                for bi in range(cur):
                                    np.matmul(
                                        rho3_list[bi], U_trans_3d[bi],
                                        out=y_tmp_buf)
                                    y_dir_loc[ik1_list[bi]] += y_tmp_buf
                                cur = 0
                                ik1_list.clear()
                                rho3_list.clear()

                            for (iQ, q_sign, symop, M_vv,
                                 mypawcorr, k_entries) in iq_bz_list:
                                cur_pawcorr = mypawcorr

                                for (ik1, iK1, iK2, I_Gv, I_Gc,
                                     k2_pos) in k_entries:
                                    cache_key = (iQ, iK1)
                                    cached = rho_cache.get(cache_key)
                                    if cached is not None:
                                        (rho3_conj, rho4_c2,
                                         eff_sign, is_folded) = cached
                                    else:
                                        is_folded = False
                                        if cur_pawcorr is None:
                                            cur_pawcorr = (
                                                pawcorr_q.remap_by_symop(
                                                    symop, qG_Gv, M_vv))
                                        kptv1_s = [
                                            get_kpt_cached(
                                                kptpair_factory, s, iK1,
                                                self.vi, self.vf)
                                            for s in range(self.nspins)]
                                        kptc1_s = [
                                            get_kpt_cached(
                                                kptpair_factory, s,
                                                self.ikq_k[iK1],
                                                self.ci, self.cf)
                                            for s in range(self.nspins)]
                                        kptv2_s = [
                                            get_kpt_cached(
                                                kptpair_factory, s, iK2,
                                                self.vi, self.vf)
                                            for s in range(self.nspins)]
                                        kptc2_s = [
                                            get_kpt_cached(
                                                kptpair_factory, s,
                                                self.ikq_k[iK2],
                                                self.ci, self.cf)
                                            for s in range(self.nspins)]

                                        rho3_nnG, _, eff_sign = (
                                            self.get_density_matrix(
                                                pair_calc,
                                                kptv1_s[0], kptv2_s[0],
                                                pawcorr0=pawcorr_q, qpd=qpd_q,
                                                symop=symop, iq=iq_idx,
                                                pawcorr=cur_pawcorr,
                                                I_G=I_Gv,
                                                out=rho3_out_buf))
                                        rho4_nnG, _, _ = (
                                            self.get_density_matrix(
                                                pair_calc,
                                                kptc1_s[0], kptc2_s[0],
                                                pawcorr0=pawcorr_q, qpd=qpd_q,
                                                symop=symop, iq=iq_idx,
                                                pawcorr=cur_pawcorr,
                                                I_G=I_Gc,
                                                out=rho4_out_buf))

                                        if self.nspins == 2:
                                            rho3s1_nnG, _, _ = (
                                                self.get_density_matrix(
                                                    pair_calc,
                                                    kptv1_s[1], kptv2_s[1],
                                                    pawcorr0=pawcorr_q,
                                                    qpd=qpd_q,
                                                    symop=symop, iq=iq_idx,
                                                    pawcorr=cur_pawcorr,
                                                    I_G=I_Gv))
                                            rho4s1_nnG, _, _ = (
                                                self.get_density_matrix(
                                                    pair_calc,
                                                    kptc1_s[1], kptc2_s[1],
                                                    pawcorr0=pawcorr_q,
                                                    qpd=qpd_q,
                                                    symop=symop, iq=iq_idx,
                                                    pawcorr=cur_pawcorr,
                                                    I_G=I_Gc))
                                        else:
                                            rho3s1_nnG = None
                                            rho4s1_nnG = None

                                        if self.add_soc:
                                            rho3_nnG = (
                                                self.spinors_data
                                                .rho_valence_valence(
                                                    kptv1_s[0].K, kptv2_s[0].K,
                                                    rho3_nnG, rho3s1_nnG))
                                            rho4_nnG = (
                                                self.spinors_data
                                                .rho_conduction_conduction(
                                                    kptc1_s[0].K, kptc2_s[0].K,
                                                    rho4_nnG, rho4s1_nnG))

                                        rho3_conj = np.conjugate(
                                            rho3_nnG).reshape(
                                                (nv_out, nv_out * nG))
                                        rho4_c2 = np.ascontiguousarray(
                                            rho4_nnG.transpose(1, 0, 2)
                                        ).reshape((nc_out, nc_out * nG))

                                        entry_bytes = int(
                                            rho3_conj.nbytes + rho4_c2.nbytes)
                                        if (W_cache_bytes + paw_cache_bytes
                                                + rho_cache_bytes
                                                + scratch_bytes
                                                + entry_bytes <= total_budget):
                                            if (max_iter >= 2 and nG > 0
                                                    and nv_out > 0
                                                    and nc_out > 0):
                                                # Absorb W_GG into the smaller
                                                # density tensor in-place under
                                                # the same byte reservation.
                                                if nv_out <= nc_out:
                                                    nv2_f = nv_out * nv_out
                                                    r3_w = np.empty(
                                                        (nv2_f, nG),
                                                        dtype=complex)
                                                    if eff_sign == -1:
                                                        r3_c = np.asarray(
                                                            rho3_nnG,
                                                            order='C')
                                                        r3_src = r3_c.reshape(
                                                            (nv2_f, nG))
                                                        _fast_mmm(
                                                            1.0, r3_src,
                                                            W_GG_c, 'N', r3_w)
                                                        np.conjugate(
                                                            r3_w, out=r3_w)
                                                    else:
                                                        r3_src = (
                                                            rho3_conj.reshape(
                                                                (nv2_f, nG)))
                                                        _fast_mmm(
                                                            1.0, r3_src,
                                                            W_GG_c, 'N', r3_w)
                                                    rho3_conj = r3_w.reshape(
                                                        (nv_out, nv_out * nG))
                                                    has_r4b = (
                                                        rho4_out_buf
                                                        is not None)
                                                    r4_shared = (
                                                        has_r4b
                                                        and np.shares_memory(
                                                            rho4_c2,
                                                            rho4_out_buf))
                                                    rho4_store = (
                                                        rho4_c2.copy()
                                                        if r4_shared
                                                        else rho4_c2)
                                                else:
                                                    nc2_f = nc_out * nc_out
                                                    r4_w = np.empty(
                                                        (nc2_f, nG),
                                                        dtype=complex)
                                                    trans_w = (
                                                        'C' if eff_sign == -1
                                                        else 'T')
                                                    r4_src = rho4_c2.reshape(
                                                        (nc2_f, nG))
                                                    _fast_mmm(
                                                        1.0, r4_src,
                                                        W_GG_c, trans_w, r4_w)
                                                    rho4_store = r4_w.reshape(
                                                        (nc_out, nc_out * nG))
                                                rho4_c2 = rho4_store
                                                is_folded = True
                                                iq_folded_count[iq_idx] += 1
                                                n_tot_iq = iq_total_entries[
                                                    iq_idx]
                                                done_iq = (
                                                    iq_folded_count[iq_idx]
                                                    == n_tot_iq)
                                                if done_iq:
                                                    iq_all_folded[iq_idx] = (
                                                        True)
                                            else:
                                                has_r4b = (
                                                    rho4_out_buf is not None)
                                                r4_shared = (
                                                    has_r4b
                                                    and np.shares_memory(
                                                        rho4_c2, rho4_out_buf))
                                                rho4_store = (
                                                    rho4_c2.copy()
                                                    if r4_shared
                                                    else rho4_c2)
                                            rho_cache[cache_key] = (
                                                rho3_conj,
                                                rho4_store,
                                                eff_sign,
                                                is_folded)
                                            rho_cache_bytes += entry_bytes

                                    if is_folded:
                                        if cur > 0:
                                            _flush_batch()
                                        np.matmul(
                                            sx_Kvc[k2_pos], rho4_c2,
                                            out=T_vcG[0])
                                        T0_trans_3d[:] = (
                                            T0_vcG_3d.transpose(0, 2, 1))
                                        np.matmul(
                                            rho3_conj, T0_trans_2d,
                                            out=y_tmp_buf)
                                        y_dir_loc[ik1] += y_tmp_buf
                                    else:
                                        if (cur > 0
                                                and eff_sign != cur_eff_sign):
                                            _flush_batch()
                                        cur_eff_sign = eff_sign
                                        np.matmul(
                                            sx_Kvc[k2_pos], rho4_c2,
                                            out=T_vcG[cur])
                                        ik1_list.append(ik1)
                                        rho3_list.append(rho3_conj)
                                        cur += 1
                                        if cur == B_iq:
                                            _flush_batch()

                            _flush_batch()

                        if spill_err is None:
                            np.multiply(
                                y_dir_loc, factor / vol, out=y_dir_loc)
                            y_dir_flat = y_dir_loc.reshape(mySsize)
                            y_dir_flat *= df_sqrt_loc
                            np.add(y_loc, y_dir_flat, out=y_loc)

                    if has_spill:
                        if comm.size > 1:
                            if comm.max_scalar(
                                    1 if spill_err is not None else 0):
                                if spill_err is not None:
                                    raise spill_err
                                raise RuntimeError(
                                    'BSE Haydock W spill I/O failed on '
                                    'a peer rank.')
                        elif spill_err is not None:
                            raise spill_err

                if full_active_k:
                    y_loc_R += y_loc
                elif n_active_k > 0:
                    y_loc_R += y_loc[active_k_loc]
                return y_loc_R

            Q_basis_loc = np.empty((n_basis, n_active_k), dtype=complex)
            alphas = []
            betas = []
            q_curr = r0_loc / beta0
            q_prev = None
            beta_prev = 0.0
            z_w = (w_w + 1j * eta) / Hartree
            pref = self._vchi_prefactor()
            vchi_prev = None
            conv_hits = 0
            use_cf = bool(np.all(np.abs(z_w.imag) > 0.0))

            def _eval_cf():
                m = len(alphas)
                d_pos = z_w - alphas[-1]
                d_neg = -z_w - alphas[-1]
                for k in range(m - 2, -1, -1):
                    b2 = betas[k]**2
                    d_pos = z_w - alphas[k] - b2 / d_pos
                    d_neg = -z_w - alphas[k] - b2 / d_neg
                return (pref * (beta0**2)) * (1.0 / d_pos + 1.0 / d_neg)

            def _eval_tridiag():
                m = len(alphas)
                if m == 1:
                    ev = np.array(alphas, dtype=float)
                    ct = np.array([beta0**2], dtype=float)
                else:
                    ev, vecs = eigh_tridiagonal(
                        np.asarray(alphas, dtype=float),
                        np.asarray(betas[:m - 1], dtype=float))
                    ct = (beta0**2) * (np.abs(vecs[0])**2)
                vc = sum_over_poles(
                    z_w, ev, ct, add_antiresonant=True) * pref
                return ev, ct, vc

            for it in range(n_basis):
                Q_basis_loc[it] = q_curr
                w = matvec(q_curr)
                if q_prev is not None:
                    w -= beta_prev * q_prev
                alpha_buf = np.array(
                    [float(np.vdot(q_curr, w).real)
                     if n_active_k > 0 else 0.0],
                    dtype=np.float64)
                if comm.size > 1:
                    comm.sum(alpha_buf)
                alpha = float(alpha_buf[0])
                w -= alpha * q_curr

                # Two-pass distributed modified Gram-Schmidt
                Q_sub = Q_basis_loc[:it + 1]
                coeffs = (Q_sub.conj() @ w if n_active_k > 0
                          else np.zeros(it + 1, dtype=complex))
                if comm.size > 1:
                    comm.sum(coeffs)
                if n_active_k > 0:
                    w -= coeffs @ Q_sub
                coeffs2 = (Q_sub.conj() @ w if n_active_k > 0
                           else np.zeros(it + 1, dtype=complex))
                if comm.size > 1:
                    comm.sum(coeffs2)
                if n_active_k > 0:
                    w -= coeffs2 @ Q_sub

                beta_sq_buf = np.array(
                    [float(np.vdot(w, w).real)
                     if n_active_k > 0 else 0.0],
                    dtype=np.float64)
                if comm.size > 1:
                    comm.sum(beta_sq_buf)
                beta = float(np.sqrt(max(beta_sq_buf[0], 0.0)))

                stop_flag = 0.0
                err_flag = 0.0
                if comm.rank == 0:
                    try:
                        alphas.append(alpha)
                        check_now = (
                            it + 1 == n_basis
                            or beta < 1e-12
                            or (it + 1 >= 10 and (it + 1) % 5 == 0))
                        if check_now:
                            if use_cf:
                                vchi_w = _eval_cf()
                                if not np.isfinite(vchi_w).all():
                                    evals, C_T, vchi_w = _eval_tridiag()
                            else:
                                evals, C_T, vchi_w = _eval_tridiag()
                            if beta < 1e-12:
                                stop_flag = 1.0
                            else:
                                if vchi_prev is not None:
                                    denom = max(
                                        float(np.max(np.abs(vchi_w))), 1e-12)
                                    last_rel = (
                                        float(
                                            np.max(np.abs(vchi_w - vchi_prev)))
                                        / denom)
                                    if last_rel < tol:
                                        conv_hits += 1
                                    else:
                                        conv_hits = 0
                                    if conv_hits >= 2:
                                        stop_flag = 1.0
                                vchi_prev = vchi_w
                            if stop_flag != 0.0 or it + 1 == n_basis:
                                evals, C_T, vchi_w = _eval_tridiag()
                    except Exception as exc:
                        root_exc = exc
                        stop_flag = 1.0
                        err_flag = 1.0
                    ctrl[:] = (alpha, beta, stop_flag, err_flag)
                if comm.size > 1:
                    comm.broadcast(ctrl, 0)
                    if comm.rank != 0:
                        alphas.append(float(ctrl[0]))
                if ctrl[3] != 0.0:
                    if root_exc is not None:
                        raise root_exc
                    raise RuntimeError(
                        'BSE Haydock tridiagonal solve failed on rank 0.')
                beta = float(ctrl[1])
                stop_flag = float(ctrl[2])
                if stop_flag != 0.0:
                    converged = True
                    break

                if it + 1 < n_basis:
                    if comm.rank == 0:
                        betas.append(beta)
                    q_prev = q_curr
                    q_curr = w / beta
                    beta_prev = beta
        finally:
            if w_spill_dir is not None:
                try:
                    w_spill_dir.cleanup()
                except OSError:
                    pass

        if comm.size > 1:
            m_final = len(alphas)
            if comm.rank != 0:
                evals = np.empty(m_final, dtype=float)
                C_T = np.empty(m_final, dtype=float)
            comm.broadcast(vchi_w, 0)
            comm.broadcast(evals, 0)
            comm.broadcast(C_T, 0)

        if not converged and it + 1 < nR:
            rel_str = (f', last rel_diff={last_rel:.3e}'
                       if last_rel is not None else '')
            self.context.print(
                f'WARNING: Haydock BSE did not converge within '
                f'{max_iter} iterations (tol={tol:.2e}{rel_str}).')

        self._finalize_vchi(w_w, vchi_w, evals, C_T, True, write_eig)
        return vchi_w

    @timer('get_chi_wGG')
    def get_chi_wGG(self, w_w=None, eta=0.1, readfile=None, optical=True,
                    irreducible=False, w_distributed=False):
        """Returns chi_wGG' (or w-distributed slice if w_distributed)."""

        self._cache_eig_data(irreducible, optical)

        w_T, v_Rt, exclude_S = \
            self.eig_data[0], self.eig_data[1], self.eig_data[2]
        rho_SG = self.rho_SG
        df_S = self.df_S
        nG = (rho_SG.shape[-1] if rho_SG is not None
              else self._rho_k_sG.shape[-1])
        nR = self.nS - len(exclude_S)
        if len(exclude_S) == 0:
            keep_idx = None
            keep_mask = None
            df_R = df_S
            s_to_r = None
        else:
            keep_mask = np.ones(self.nS, dtype=bool)
            keep_mask[exclude_S] = False
            keep_idx = np.flatnonzero(keep_mask)
            df_R = df_S[keep_idx]
            s_to_r = np.full(self.nS, -1, dtype=int)
            s_to_r[keep_idx] = np.arange(nR)

        comm = self.context.comm
        nr = -(-nR // comm.size)
        # nr is the local size of the array

        self.context.print('Calculating response function at %s frequency '
                           'points' % len(w_w))
        self.blocks = Blocks1D(comm, len(w_T))

        df_sqrt_R = (np.sqrt(np.maximum(df_R, 0.0))
                     if self.use_tammdancoff else None)

        def _project_rho(v_mat):
            if rho_SG is not None:
                ncols = v_mat.shape[1]
                A_mat = np.zeros((nG, ncols), dtype=complex)
                B_mat = (None if self.use_tammdancoff
                         else np.zeros((nG, ncols), dtype=complex))
                if nR == 0 or nG == 0 or ncols == 0:
                    return A_mat, B_mat
                rchunk = max(1, (64 * 1024 * 1024) // max(1, nG * 16))
                for r0 in range(0, nR, rchunk):
                    r1 = min(r0 + rchunk, nR)
                    if keep_idx is None:
                        rho_chunk = rho_SG[r0:r1]
                    else:
                        rho_chunk = rho_SG[keep_idx[r0:r1]]
                    v_chunk = v_mat[r0:r1]
                    if self.use_tammdancoff:
                        A_mat += (
                            rho_chunk.T * df_sqrt_R[r0:r1][np.newaxis]
                        ) @ v_chunk
                    else:
                        A_mat += rho_chunk.T @ v_chunk
                        B_mat += (
                            rho_chunk.T * df_R[r0:r1][np.newaxis]) @ v_chunk
                return A_mat, B_mat

            ncols = v_mat.shape[1] if v_mat is not None else 0
            A_mat = (np.zeros((nG, ncols), dtype=complex)
                     if v_mat is not None else None)
            B_mat = (np.zeros((nG, ncols), dtype=complex)
                     if (v_mat is not None and not self.use_tammdancoff)
                     else None)
            kblocks = Blocks1D(comm, self.nK)
            pair_per_k = self.nv * self.nc
            row_chunk = max(1, (64 * 1024 * 1024) // max(1, nG * 16))
            for r in range(comm.size):
                ra = min(r * kblocks.blocksize, self.nK)
                rb = min(ra + kblocks.blocksize, self.nK)
                r_rows = (rb - ra) * pair_per_k
                if r_rows <= 0:
                    continue
                s0 = ra * pair_per_k
                for off0 in range(0, r_rows, row_chunk):
                    off1 = min(off0 + row_chunk, r_rows)
                    if comm.rank == r:
                        peer_chunk = np.ascontiguousarray(
                            self._rho_k_sG[off0:off1])
                    else:
                        peer_chunk = np.empty((off1 - off0, nG), dtype=complex)
                    comm.broadcast(peer_chunk, r)
                    if v_mat is None or nR == 0 or nG == 0 or ncols == 0:
                        continue
                    g0 = s0 + off0
                    g1 = s0 + off1
                    if s_to_r is None:
                        rho_sub = peer_chunk
                        r_idx = slice(g0, g1)
                    else:
                        local_mask = keep_mask[g0:g1]
                        if not np.any(local_mask):
                            continue
                        rho_sub = peer_chunk[local_mask]
                        r_idx = s_to_r[g0:g1][local_mask]
                    v_sub = v_mat[r_idx]
                    if self.use_tammdancoff:
                        A_mat += (
                            rho_sub.T * df_sqrt_R[r_idx][np.newaxis]
                        ) @ v_sub
                    else:
                        A_mat += rho_sub.T @ v_sub
                        B_mat += (rho_sub.T * df_R[r_idx][np.newaxis]) @ v_sub
            return A_mat, B_mat

        if not self.use_tammdancoff:
            if rho_SG is None:
                v_RT = v_Rt if comm.rank == 0 else None
                A_GT, B_GT = _project_rho(v_RT)
                if comm.rank == 0:
                    tmp = v_RT.conj().T @ v_RT
                    overlap_tt = np.linalg.inv(tmp)
                    D_GT = B_GT.conj() @ overlap_tt.T
                else:
                    A_GT = np.empty((nG, nR), dtype=complex)
                    D_GT = np.empty((nG, nR), dtype=complex)
            elif comm.rank == 0:
                v_RT = v_Rt
                A_GT, B_GT = _project_rho(v_RT)
                tmp = v_RT.conj().T @ v_RT
                overlap_tt = np.linalg.inv(tmp)
                D_GT = B_GT.conj() @ overlap_tt.T
            else:
                A_GT = np.empty((nG, nR), dtype=complex)
                D_GT = np.empty((nG, nR), dtype=complex)
            if comm.size > 1:
                comm.broadcast(A_GT, 0)
                comm.broadcast(D_GT, 0)
            w_t = w_T[self.blocks.myslice]
            B1_Gt = D_GT[:, self.blocks.myslice]
            A1_Gt = A_GT[:, self.blocks.myslice]
            B2_Gt = None
            A2_Gt = None
        else:
            A_Gt, _ = _project_rho(v_Rt)
            if comm.size == 1:
                w_t = w_T
            else:
                t_start = comm.rank * nr
                t_end = min(t_start + nr, nR)
                w_t = w_T[t_start:t_end]
            B1_Gt = A_Gt.conj()
            A1_Gt = A_Gt
            B2_Gt = None
            A2_Gt = None

        eta_ha = eta / Hartree
        nw = len(w_w)
        nt_local = len(w_t)
        wblocks = Blocks1D(comm, nw)
        if w_distributed:
            chi_out = np.zeros((wblocks.nlocal, nG, nG), dtype=complex)
        else:
            chi_out = np.zeros((nw, nG, nG), dtype=complex)

        if nw > 0 and nG > 0:
            max_bytes = 32 * 1024 * 1024
            gchunk = max(1, min(nG, max_bytes // max(1, nw * nG * 16)))
            tchunk = max(1, min(128, max_bytes // max(1, gchunk * nG * 16)))
            chi_buf = np.empty((nw, gchunk, nG), dtype=complex)
            C_buf = (np.empty((min(tchunk, nt_local), gchunk, nG),
                              dtype=complex)
                     if nt_local > 0 else None)

            if nt_local > 0:
                w_ha = w_w[None, :] / Hartree
                if self.use_tammdancoff:
                    w_pos_tw = np.ascontiguousarray(
                        (1.0 / (w_ha - w_t[:, None] + 1j * eta_ha)
                         - 1.0 / (w_ha + w_t[:, None] + 1j * eta_ha)).T)
                else:
                    w_pos_tw = np.ascontiguousarray(
                        (1.0 / (w_ha - w_t[:, None] + 1j * eta_ha)).T)
                w_neg_tw = None
            else:
                w_pos_tw = None
                w_neg_tw = None

            inv_vol = 1.0 / self.gs.volume
            for g0 in range(0, nG, gchunk):
                g1 = min(g0 + gchunk, nG)
                gc = g1 - g0
                chi_sub = chi_buf[:, :gc, :]
                chi_sub.fill(0.0)
                if nt_local > 0:
                    C_work = C_buf[:, :gc, :]
                    for t0 in range(0, nt_local, tchunk):
                        t1 = min(t0 + tchunk, nt_local)
                        tc = t1 - t0
                        C_tgG = C_work[:tc]
                        C_tgG[:] = (B1_Gt[g0:g1, t0:t1].T[:, :, np.newaxis]
                                    * A1_Gt[:, t0:t1].T[:, np.newaxis, :])
                        w_chunk = np.ascontiguousarray(w_pos_tw[:, t0:t1])
                        mmm(1.0, w_chunk, 'N',
                            C_tgG.reshape((tc, gc * nG)),
                            'N', 1.0, chi_sub.reshape((nw, gc * nG)))

                    if B2_Gt is not None:
                        for t0 in range(0, nt_local, tchunk):
                            t1 = min(t0 + tchunk, nt_local)
                            tc = t1 - t0
                            C_tgG = C_work[:tc]
                            C_tgG[:] = (B2_Gt[g0:g1, t0:t1].T[:, :, np.newaxis]
                                        * A2_Gt[:, t0:t1].T[:, np.newaxis, :])
                            w_chunk = np.ascontiguousarray(w_neg_tw[:, t0:t1])
                            mmm(1.0, w_chunk, 'N',
                                C_tgG.reshape((tc, gc * nG)),
                                'N', 1.0, chi_sub.reshape((nw, gc * nG)))

                chi_sub *= inv_vol
                if w_distributed:
                    for r in range(comm.size):
                        ra = min(r * wblocks.blocksize, nw)
                        rb = min(ra + wblocks.blocksize, nw)
                        if rb > ra:
                            part = np.ascontiguousarray(chi_sub[ra:rb])
                            comm.sum(part, root=r)
                            if comm.rank == r:
                                chi_out[:, g0:g1, :] = part
                else:
                    if comm.size > 1:
                        comm.sum(chi_sub)
                    chi_out[:, g0:g1, :] = chi_sub

        return np.swapaxes(chi_out, -1, -2)

    def get_dielectric_function(self, *args, filename='df_bse.csv', **kwargs):
        vchi = self.vchi(*args, optical=True, **kwargs)
        return vchi.dielectric_function(filename=filename)

    def get_eels_spectrum(self, *args, filename='df_bse.csv', **kwargs):
        vchi = self.vchi(*args, optical=False, **kwargs)
        return vchi.eels_spectrum(filename=filename)

    def get_polarizability(self, *args, filename='pol_bse.csv', **kwargs):
        vchi = self.vchi(*args, optical=True, **kwargs)
        return vchi.polarizability(filename=filename)

    def get_magnetic_susceptibility(self, *args, modes_Gc=[[0, 0, 0]],
                                    susc_component='+-',
                                    write_eig='eig',
                                    filename='susc_+-_bse_',
                                    **kwargs):
        """Returns and writes real and imaginary part of the magnetic
        susceptibility.

        susc_componenet: str
            Component of the susceptibility tensor. '+-' and '-+'
            are supported.
        modes_Gc: list
            List of reciprocal lattice vectors in reduced on which the
            susceptibility is calculated. Default is the [0, 0, 0]
            component which gives the response over the Brillouin zone,
            but for optical magnons other components are needed.
        """
        self.susc_component = susc_component
        assert susc_component in ['+-', '-+']
        chi_Gw = []
        for mode_c in modes_Gc:
            assert len(mode_c) == 3
            assert all(isinstance(x, int) for x in mode_c)
            file_G = filename + ''.join(str(x) for x in mode_c) + '.csv'
            eig = write_eig + ''.join(str(x) for x in mode_c) + '.dat'
            vchi = self.vchi(*args, optical=False, mode_c=mode_c,
                             write_eig=eig, **kwargs)
            chi_Gw.append(vchi.magnetic_susceptibility(filename=file_G))
        return chi_Gw

    def vchi(self, w_w=None, eta=0.1, write_eig='eig.dat',
             optical=None, mode_c=None, **kwargs):
        vchi_w = self.get_vchi(w_w=w_w, eta=eta, optical=optical,
                               write_eig=write_eig, mode_c=mode_c, **kwargs)
        return VChi(self.gs.cd, self.context, w_w, vchi_w, optical=optical)

    def write_excitons(self, filename, optical=True, neigenvectors=0):
        """Write BSE eigenvalues, spectral weights and eigenvectors to .npz.

        The excitation energies omega_T and spectral weights weight_T are
        defined such that (all in eV)

            v * chi(w) = sum_T weight_T / (w - omega_T + i eta),

        In the Tamm-Dancoff approximation, the file holds only the resonant
        poles, and the antiresonant poles must be added:

            v * chi(w) = sum_T [weight_T / (w - omega_T + i eta)
                                - weight_T^* / (w + omega_T + i eta)].

        The file can be loaded with VChi.from_excitons_file() using any
        broadening (eta) or frequency grid.

        neigenvectors must be a nonnegative integer (default 0), or 'all'
        for all eigenvectors. A_TKvc holds the eigenvectors of the lowest
        excitons: the amplitude of the transition from valence band
        val_v[v] at k-point k_Kc[K] to conduction band con_c[c] at
        k_Kc[K] + q_c. Pairs excluded by deps_max are zero.
        Without the Tamm-Dancoff approximation, omega_T is complex and
        unsorted, and only neigenvectors=0 and neigenvectors='all' are
        supported.

        Metadata includes mode ('BSE' or 'RPA'), use_tammdancoff, and spinors.
        If spinors is true, val_v and con_c index spinor states.
        """
        assert str(filename).endswith('.npz')
        write_all = (neigenvectors == 'all')
        if not write_all:
            if (isinstance(neigenvectors, (bool, np.bool_))
                or not isinstance(neigenvectors, (int, np.integer))
                or neigenvectors < 0):
                raise ValueError('neigenvectors must be a nonnegative integer '
                                 "or 'all'")
            if neigenvectors != 0 and not self.use_tammdancoff:
                raise NotImplementedError(
                    'A reduced number of eigenvectors can '
                    'only be written in the Tamm-Dancoff '
                    "approximation; use neigenvectors='all'")
        self._cache_eig_data(irreducible=False, optical=optical)
        w_T, C_T = self.get_spectral_weights(self.eig_data, self.df_S, None)
        _, v_Rt, exclude_S = self.eig_data
        nR = len(w_T)
        N = nR if write_all else min(neigenvectors, nR)

        # Collect the lowest N eigenvectors v_TR on master only
        comm = self.context.comm
        if comm.size > 1 and N > 0 and self.use_tammdancoff:
            # Row t of v_Rt.T is eigenvector T, distributed as in
            # diagonalize_tammdancoff(). Without Tamm-Dancoff, all
            # eigenvectors are already on rank 0.
            grid = BlacsGrid(comm, comm.size, 1)
            desc_tR = grid.new_descriptor(nR, nR, -(-nR // comm.size), nR)
            desc_TR = grid.new_descriptor(N, nR, N, nR)
            v_TR = desc_tR.redistribute(desc_TR, v_Rt.T, subM=N)
        elif comm.rank == 0:
            v_TR = v_Rt[:, :N].T

        if comm.rank == 0:
            A_TS = np.zeros((N, self.nS), complex)
            A_TS[:, np.delete(np.arange(self.nS), exclude_S)] = v_TR
            np.savez(filename,
                     omega_T=w_T * Hartree,
                     weight_T=C_T * self._vchi_prefactor() * Hartree,
                     A_TKvc=A_TS.reshape(N, self.nK, self.nv, self.nc),
                     k_Kc=self.kd.bzk_kc,
                     q_c=self.q_c,
                     val_v=self.val_m,
                     con_c=self.con_m,
                     direction=self.direction,
                     optical=optical,
                     mode=self.mode,
                     spinors=self.add_soc,
                     use_tammdancoff=self.use_tammdancoff,
                     cell_cv=self.gs.cd.cell_cv * Bohr,
                     pbc_c=self.gs.cd.pbc_c)
        comm.barrier()

    def collect_A_SS(self, A_sS):
        comm = self.context.comm
        if comm.rank == 0:
            A_SS = np.zeros((self.nS, self.nS), dtype=complex)
            A_SS[:len(A_sS)] = A_sS
            Ntot = len(A_sS)
            for rank in range(1, comm.size):
                _, myKsize = self.parallelisation_kpoints(rank)
                nrows = myKsize * self.nv * self.nc
                buf = np.empty((nrows, self.nS), dtype=complex)
                comm.receive(buf, rank, tag=123)
                A_SS[Ntot:Ntot + nrows] = buf
                Ntot += nrows
        else:
            comm.send(A_sS, 0, tag=123)
        comm.barrier()
        if comm.rank == 0:
            return A_SS

    def parallelisation_kpoints(self, rank=None):
        comm = self.context.comm
        if rank is None:
            rank = comm.rank
        nK = self.kd.nbzkpts
        myKsize = -(-nK // comm.size)
        myKrange = range(rank * myKsize,
                         min((rank + 1) * myKsize, nK))
        myKsize = len(myKrange)
        return myKrange, myKsize

    def print_initialization(self, td, eshift, gw_kn):
        isl = ['----------------------------------------------------------',
               f'{self.mode} Hamiltonian',
               '----------------------------------------------------------',
               f'Started at:  {ctime()}', '',
               'Atoms                          : '
               f'{self.gs.atoms.get_chemical_formula(mode="hill")}',
               f'Ground state XC functional     : {self.gs.xcname}',
               f'Valence electrons              : {self.gs.nvalence}',
               f'Spinor calculations            : {self.add_soc}',
               f'Number of bands                : {self.gs.bd.nbands}',
               f'Number of spins                : {self.gs.nspins}',
               f'Number of k-points             : {self.kd.nbzkpts}',
               f'Number of irreducible k-points : {self.kd.nibzkpts}',
               f'Number of q-points             : {self.qd.nbzkpts}',
               f'Number of irreducible q-points : {self.qd.nibzkpts}', '']

        for q in self.qd.ibzk_kc:
            isl.append(f'    q: [{q[0]:1.4f} {q[1]:1.4f} {q[2]:1.4f}]')
        isl.append('')
        if gw_kn is not None:
            isl.append('User specified BSE bands')
        isl.extend([f'Response PW cutoff             : {self.ecut * Hartree} '
                    f'eV',
                    f'Screening bands included       : {self.nbands}'])
        isl.extend([f'Valence bands                  : {self.val_m}',
                    f'Conduction bands               : {self.con_m}'])
        if eshift is not None:
            isl.append(f'Scissors operator              : {eshift * Hartree}'
                       f'eV')
        isl.extend([
            f'Tamm-Dancoff approximation     : {td}',
            f'Number of pair orbitals        : {self.nS}',
            '',
            f'Truncation of Coulomb kernel   : {self.coulomb.truncation}'])
        integrate_gamma = self.integrate_gamma.type
        if self.integrate_gamma.reduced:
            integrate_gamma += '2D'
        isl.append(
            f'Coulomb integration scheme     : {integrate_gamma}')
        worldsize = self.context.comm.size
        isl.extend([
            '',
            '----------------------------------------------------------',
            '----------------------------------------------------------',
            '',
            f'Parallelization - Total number of CPUs   : {worldsize}',
            '  Screened potential',
            f'    K-point/band decomposition           : {worldsize}',
            '  Hamiltonian',
            f'    Pair orbital decomposition           : {worldsize}'])
        self.context.print('\n'.join(isl))


class BSE(BSEBackend):
    def __init__(self, calc=None, timer=None, txt='-', comm=None, **kwargs):
        """Creates the BSE object

        calc: str or calculator object
            The string should refer to the .gpw file contaning KS orbitals
        ecut: float
            Plane wave cutoff energy (eV)
        nbands: int
            Number of bands used for the screened interaction
        valence_bands: list or integer
            Valence bands used in the BSE Hamiltonian
        conduction_bands: list or integer
            Conduction bands used in the BSE Hamiltonian
        deps_max: float or None
            Maximum absolute value of transition energy for pair
            to be included in the BSE Hamiltonian
        add_soc: bool
            If True the calculation will included non-selfconsitent SOC.
            All band indices m refers to spinors, while n indices refer to
            states without SOC.
        scale: float
            Scaling of the SOC. A value of scale=1.0 yields a proper SOC
            calculation (id add_soc=True), whereas soc_scale=0 is equivalent
            to having add_soc=False.
        soc_tol: float
            Tolerance for how many non-SOC states are included when the SOC
            states are constructed (if add_soc=True). The SOC pair densities
            are constructed as linear combinations of pair densities without
            SOC. We include all states that contribute by more than soc_tol
            to the corresponding soc eigenstates.
        eshift: float
            Scissors operator opening the gap (eV)
        q_c: list of three floats
            Wavevector in reduced units on which the response is calculated
        direction: int
            if q_c = [0, 0, 0] this gives the direction in cartesian
            coordinates - 0=x, 1=y, 2=z
        gw_kn: list / array
            List or array defining the gw quasiparticle energies in eV
            used in the BSE Hamiltonian. Should match k-points and
            valence + conduction bands
        truncation: str or None
            Coulomb truncation scheme. Can be None or 2D.
        integrate_gamma: dict
        q0_correction: bool
            Whether to use analytical correction at q=0 in the
            calculation of W, applicable for 2D systems.
            Will raise an error if used without truncation='2D'
        txt: str
            txt output
        mode: str
            Theory level used. can be RPA TDHF or BSE. Only BSE is screened.
        solver: str
            Solver for optical/EELS spectra ('dense', 'haydock', or 'lanczos').
            Default is 'dense'.
        haydock_max_iter: int
            Maximum number of Haydock-Lanczos iterations when solver='haydock'.
        haydock_tol: float
            Relative spectrum convergence tolerance for Haydock-Lanczos solver.
        """
        comm = normalize_communicator(comm)
        gs, context = get_gs_and_context(
            calc, txt, world=comm, timer=timer)

        super().__init__(gs=gs, context=context, **kwargs)


def write_bse_eigenvalues(filename, mode, w_w, C_w):
    with open(filename, 'w') as fd:
        print('# %s eigenvalues (in eV) and weights' % mode, file=fd)
        print('# Number   eig   weight', file=fd)
        for iw, (w, C) in enumerate(zip(w_w, C_w)):
            print('%8d %12.6f %12.16f' % (iw, w.real, C.real),
                  file=fd)


def read_bse_eigenvalues(filename):
    _, w_w, C_w = np.loadtxt(filename, unpack=True)
    return w_w, C_w


def write_spectrum(filename, w_w, A_w):
    with open(filename, 'w') as fd:
        for w, A in zip(w_w, A_w):
            print(f'{w:.9f}, {A:.9f}', file=fd)


def read_spectrum(filename):
    w_w, A_w = np.loadtxt(filename, delimiter=',',
                          unpack=True)
    return w_w, A_w


def sum_over_poles(z_w, w_T, C_T, add_antiresonant=False):
    """Return sum_T C_T / (z - w_T) for each complex frequency z in z_w.

    If add_antiresonant is True, the antiresonant poles -w_T
    with weights -C_T^* are included. This is done for each pair of poles
    at once:

        C / (z - w) - C^* / (z + w) = 2 (w Re C + i z Im C) / (z^2 - w^2)
    """
    vchi_w = np.empty(len(z_w), dtype=complex)
    for iw, z in enumerate(z_w):
        if add_antiresonant:
            vchi_w[iw] = np.sum(2 * (w_T * C_T.real + 1j * z * C_T.imag)
                                / (z**2 - w_T**2))
        else:
            vchi_w[iw] = np.sum(C_T / (z - w_T))
    return vchi_w


@dataclass
class VChi:
    cd: CellDescriptor
    context: ResponseContext
    w_w: np.ndarray
    vchi_w: np.ndarray
    optical: bool

    @classmethod
    def from_excitons_file(cls, filename, w_w, eta=0.1, comm=None):
        """Calculate v * chi at frequencies w_w (eV) with broadening eta (eV)
        from a file written by BSE.write_excitons()."""
        with np.load(filename) as data:
            omega_T, weight_T = data['omega_T'], data['weight_T']
            cd = CellDescriptor(data['cell_cv'] / Bohr, data['pbc_c'])
            optical = bool(data['optical'])
            tammdancoff = bool(data['use_tammdancoff'])
        vchi_w = sum_over_poles(np.asarray(w_w) + 1j * eta, omega_T,
                                weight_T, add_antiresonant=tammdancoff)
        context = ResponseContext(txt=None, comm=comm)
        return cls(cd, context, w_w, vchi_w, optical)

    def epsilon(self):
        assert self.optical
        return -self.vchi_w + 1.0

    def eels(self):
        assert not self.optical
        return -self.vchi_w.imag

    def alpha(self):
        assert self.optical
        L = self.cd.nonperiodic_hypervolume
        return -L * self.vchi_w / (4 * np.pi)

    def susceptibility(self):
        assert not self.optical
        return self.vchi_w

    def dielectric_function(self, filename='df_bse.csv'):
        """Returns and writes real and imaginary part of the dielectric
        function.

        w_w: list of frequencies (eV)
            Dielectric function is calculated at these frequencies
        eta: float
            Lorentzian broadening of the spectrum (eV)
        filename: str
            data file on which frequencies, real and imaginary part of
            dielectric function is written
        write_eig: str
            File on which the BSE eigenvalues are written
        """

        return self._hackywrite(self.epsilon(), filename)

    # XXX The default filename clashes with that of dielectric function!
    def eels_spectrum(self, filename='df_bse.csv'):
        """Returns and writes real and imaginary part of the dielectric
        function.

        w_w: list of frequencies (eV)
            Dielectric function is calculated at these frequencies
        eta: float
            Lorentzian broadening of the spectrum (eV)
        filename: str
            data file on which frequencies, real and imaginary part of
            dielectric function is written
        write_eig: str
            File on which the BSE eigenvalues are written
        """
        return self._hackywrite(self.eels(), filename)

    def polarizability(self, filename='pol_bse.csv'):
        r"""Calculate the polarizability alpha.
        In 3D the imaginary part of the polarizability is related to the
        dielectric function by Im(eps_M) = 4 pi * Im(alpha). In systems
        with reduced dimensionality the converged value of alpha is
        independent of the cell volume. This is not the case for eps_M,
        which is ill defined. A truncated Coulomb kernel will always give
        eps_M = 1.0, whereas the polarizability maintains its structure.
        pbs should be a list of booleans giving the periodic directions.

        By default, generate a file 'pol_bse.csv'. The three colomns are:
        frequency (eV), Real(alpha), Imag(alpha). The dimension of alpha
        is \AA to the power of non-periodic directions.
        """
        return self._hackywrite(self.alpha(), filename)

    def magnetic_susceptibility(self, filename='susc_+-_0_bse.csv'):
        return self._hackywrite(self.susceptibility(), filename)[1]

    def _hackywrite(self, array, filename):
        comm = self.context.comm
        if comm.rank == 0 and filename is not None:
            if array.dtype == complex:
                write_response_function(filename, self.w_w, array.real,
                                        array.imag)
            else:
                assert array.dtype == float
                write_spectrum(filename, self.w_w, array)

        comm.barrier()

        self.context.print('Calculation completed at:', ctime(), flush=False)
        self.context.print('')

        return self.w_w, array


class BSEPlus:

    def create_chi0_full_calculator(self):
        chi0calc_full = Chi0Calculator(self.gs, self.context,
                                       wd=self.wd,
                                       nbands=self.rpa_nbands,
                                       intraband=False,
                                       hilbert=False,
                                       eta=self.eta,
                                       ecut=self.ecut,
                                       eshift=self.eshift)

        return chi0calc_full

    def create_bse_calculator(self):
        bse = BSE(self.bse_gpw,
                  ecut=self.ecut,
                  valence_bands=self.bse_valence_bands,
                  conduction_bands=self.bse_conduction_bands,
                  nbands=self.bse_nbands,
                  eshift=self.eshift,
                  mode='BSE',
                  truncation=self.truncation,
                  q_c=self.q_c,
                  direction=self.bse_direction,
                  add_soc=self.bse_add_soc,
                  _no_zora=self._no_zora,
                  txt='bse_calculation.txt',
                  comm=self.comm)

        return bse

    def create_chi0_limited_calculator(self):
        # XXX changed from world to self.context.comm.  --askhl
        self.gs, self.context = get_gs_and_context(
            self.rpa_gpw, txt=None, world=self.comm, timer=None)
        self.wd = get_frequency_descriptor(
            self.w_w, gs=self.gs, nbands=self.rpa_nbands)
        chi0calc_limited = Chi0Calculator(self.gs, self.context,
                                          wd=self.wd,
                                          nbands=slice(
                                              self.n1_chi0, self.m2_chi0),
                                          intraband=False,
                                          hilbert=False,
                                          eta=self.eta,
                                          ecut=self.ecut,
                                          eshift=self.eshift)
        return chi0calc_limited

    def get_chi_RPA(self, chi0calc, q_c, coulomb_kernel, xc_kernel,
                    CellDescriptor, direction):
        self.chi0_data = chi0calc.calculate(q_c)
        dyson_eqs = Chi0DysonEquations(self.chi0_data, coulomb_kernel,
                                       xc_kernel, CellDescriptor)
        self.v_G = coulomb_kernel.V(self.chi0_data.qpd)
        chi0_wGG = dyson_eqs.get_chi0_wGG(direction)
        chi0_WGG = dyson_eqs.wblocks.all_gather(chi0_wGG)
        del chi0calc, dyson_eqs, chi0_wGG
        return chi0_WGG

    def __init__(self,
                 bse_gpw,
                 bse_valence_bands,
                 bse_conduction_bands,
                 bse_nbands,
                 rpa_gpw,
                 rpa_nbands,
                 w_w,
                 *,
                 eshift=0.0,
                 bse_add_soc=False,
                 _no_zora=False,
                 eta=0.1,
                 q_c=(0.0, 0.0, 0.0),
                 direction=0,
                 truncation=None,
                 ecut=10,
                 comm=None):

        """ BSE+ calculation of chi. BSE+ offers a way to improve
        the convergence of the BSE by including transitions outside
        the active BSE electron-hole subspace at the RPA level in
        the irreducible polarizability. It saves the chi matrix
        calculated with the BSE+, BSE and RPA as npy-files.

        Parameters
        ----------
        bse_gpw: Path or str
            Name of the calculator that the BSE calculation should be
            made from (typically a fixed density calculator with less
            kpts)
        bse_valence_bands: range or list of integers
            Number of valence bands to be included in the bse calculation
        bse_conduction_bands: range or list of integers
            Number of conduction bands to be included in the bse calculation
        bse_nbands: integer
            Number of bands used for the screened interaction
        rpa_nbands: integer
            Number of bands to be included in the RPA calculation.
        w_w: list of floats
            Dielectric function is calculated at these frequencies (eV)
        eshift: float
            Scissors operator opening the gap (eV)
        bse_add_soc: bool
            If True the calculation will included non-self-consitent SOC in the
            underlying BSE calculation. SOC is not implemented in the RPA code.
        eta: float
            Lorentzian broadening of the spectrum (eV)
        q_c: list of three floats
            Wavevector in reduced units on which the response is calculated
        direction: int
            If q_c = [0, 0, 0] this gives the direction in cartesian
            coordinates - 0=x, 1=y, 2=z
        truncation: str or None
            Coulomb truncation scheme. Can be None or 2D.
        ecut: float
            Plane wave cutoff energy (eV)
         """
        comm = normalize_communicator(comm)

        self.bse_gpw = bse_gpw
        self.bse_valence_bands = bse_valence_bands
        self.bse_conduction_bands = bse_conduction_bands
        self.bse_nbands = bse_nbands
        self.rpa_gpw = rpa_gpw
        self.rpa_nbands = rpa_nbands
        self.w_w = w_w
        self.eshift = eshift
        self.bse_add_soc = bse_add_soc
        self._no_zora = _no_zora
        self.eta = eta
        self.q_c = list(q_c)
        self.bse_direction = direction
        self.rpa_direction = ('x', 'y', 'z')[direction]
        self.truncation = truncation
        self.ecut = ecut
        self.comm = comm

        self.n1_BSE = self.bse_valence_bands[0]
        self.m2_BSE = self.bse_conduction_bands[-1]
        self.m2_chi0_full = rpa_nbands - 1

        if bse_add_soc:
            self.n1_chi0 = int(self.n1_BSE / 2)
            self.m2_chi0 = int((self.m2_BSE + 1) / 2)
        else:
            self.n1_chi0 = self.n1_BSE
            self.m2_chi0 = self.m2_BSE + 1

        assert truncation in [None, '2D']

        assert self.m2_chi0 < self.m2_chi0_full, \
            'Large chi0 calculation should contain more ' \
            'bands than the BSE calculation'

    def calculate_chi_wGG(self, optical=True, xc_kernel=None,
                          bsep_name='chi_BSEPlus',
                          save_chi_BSE=False, save_chi_RPA=False):

        # irreducibale bse chi (already frequency-distributed across self.comm)
        bse = self.create_bse_calculator()
        chi_irr_BSE_wGG = bse.get_chi_wGG(
            eta=self.eta,
            optical=optical,
            irreducible=True,
            w_w=self.w_w,
            w_distributed=True)
        del bse

        # chi0 calculation with the same bands as in the bse
        chi0calc_limited = self.create_chi0_limited_calculator()
        coulomb_kernel = CoulombKernel.from_gs(self.gs,
                                               truncation=self.truncation)
        chi0_limited_WGG = self.get_chi_RPA(chi0calc_limited, self.q_c,
                                            coulomb_kernel, xc_kernel,
                                            self.gs.cd, self.rpa_direction)

        # chi0 fully converged
        chi0calc_full = self.create_chi0_full_calculator()
        chi0_full_WGG = self.get_chi_RPA(chi0calc_full, self.q_c,
                                         coulomb_kernel, xc_kernel,
                                         self.gs.cd, self.rpa_direction)

        if self.truncation == '2D':
            pbc_c = self.gs.pbc
            assert sum(pbc_c) == 2
            coulomb_kernel_bare = CoulombKernel.from_gs(
                self.gs, truncation=None)
            v_G_bare = coulomb_kernel_bare.V(self.chi0_data.qpd, q_v=None)
            self.v_G = self.v_G / v_G_bare
            if optical:
                v_G_bare[0] = 0.0
            chi0_limited_WGG = chi0_limited_WGG * \
                v_G_bare[np.newaxis, np.newaxis, :]
            chi0_full_WGG = chi0_full_WGG * v_G_bare[np.newaxis, np.newaxis, :]
            chi_irr_BSE_wGG = chi_irr_BSE_wGG * \
                v_G_bare[np.newaxis, np.newaxis, :]
            cell_cv = self.gs.gd.cell_cv
            V = np.abs(np.linalg.det(cell_cv[~pbc_c][:, ~pbc_c]))
            V *= Bohr
        elif self.truncation is None and optical:
            self.v_G[0] = 0.0

        del self.chi0_data

        nR = len(self.w_w)
        # XXX Should this be another communicator?
        self.blocks = Blocks1D(self.comm, nR)

        chi0_full_wGG = chi0_full_WGG[self.blocks.myslice]
        chi0_limited_wGG = chi0_limited_WGG[self.blocks.myslice]

        chi_irr_BSEPlus_wGG = \
            chi_irr_BSE_wGG - chi0_limited_wGG + chi0_full_wGG
        eye = np.eye(chi_irr_BSEPlus_wGG.shape[1])

        chi_BSEPlus_wGG = \
            np.linalg.solve(eye - chi_irr_BSEPlus_wGG @ np.diag(self.v_G),
                            chi_irr_BSEPlus_wGG)

        if self.truncation == '2D':
            chi_BSEPlus_wGG *= V / (4 * np.pi)

        chi_BSEPlus_WGG = self.blocks.gather(chi_BSEPlus_wGG, 0)

        if self.comm.rank == 0:
            np.save(bsep_name + '.npy', chi_BSEPlus_WGG)
            del chi_BSEPlus_WGG
        del chi_BSEPlus_wGG, chi0_limited_wGG

        if save_chi_BSE:
            chi_BSE_wGG = \
                np.linalg.solve(eye - chi_irr_BSE_wGG @ np.diag(self.v_G),
                                chi_irr_BSE_wGG)

            if self.truncation == '2D':
                chi_BSE_wGG *= V / (4 * np.pi)

            chi_BSE_WGG = self.blocks.gather(chi_BSE_wGG, 0)

            if self.comm.rank == 0:
                np.save('chi_BSE.npy' if save_chi_BSE is True else
                        save_chi_BSE, chi_BSE_WGG)
                del chi_BSE_WGG
            del chi_BSE_wGG

        if save_chi_RPA:
            chi_full_wGG = \
                np.linalg.solve(eye - chi0_full_wGG @ np.diag(self.v_G),
                                chi0_full_wGG)

            if self.truncation == '2D':
                chi_full_wGG *= V / (4 * np.pi)

            chi_full_WGG = self.blocks.gather(chi_full_wGG, 0)

            if self.comm.rank == 0:
                np.save('chi_RPA.npy' if save_chi_RPA is True else
                        save_chi_RPA, chi_full_WGG)
                del chi_full_WGG
            del chi_full_wGG
