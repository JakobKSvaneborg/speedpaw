from __future__ import annotations

import warnings
from collections.abc import Callable, Generator
from functools import cached_property
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np
from ase.io.ulm import Writer
from ase.units import Bohr, Ha

from gpaw.core import UGArray
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution)
from gpaw.gpu import as_np
# from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import MPIComm, receive, send, serial_comm
from gpaw.new import prod, zips
from gpaw.new.brillouin import IBZ
from gpaw.new.potential import Potential
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.new.timer import trace
from gpaw.new.wave_functions import WaveFunctions
from gpaw.typing import Array1D, Array2D, Self
from gpaw.utilities import as_complex_dtype, pack_density

if TYPE_CHECKING:
    from gpaw.new.density import Density

WFT = TypeVar('WFT', bound=WaveFunctions)

_GPW_IO_BAND_CHUNK = 32


class IBZWaveFunctions(Generic[WFT]):
    def __init__(self,
                 ibz: IBZ,
                 *,
                 ncomponents: int,
                 wfs_u: list[WFT],
                 kpt_comm: MPIComm = serial_comm,
                 kpt_band_comm: MPIComm = serial_comm,
                 comm: MPIComm = serial_comm):
        """Collection of wave function objects for k-points in the IBZ."""
        self.ibz = ibz
        self.kpt_comm = kpt_comm
        self.kpt_band_comm = kpt_band_comm
        self.comm = comm
        self.ncomponents = ncomponents
        self.collinear = (ncomponents != 4)
        self.spin_degeneracy = ncomponents % 2 + 1
        self.nspins = ncomponents % 3

        # kpt_comm ranks:
        self.rank_ks = ibz.ranks(kpt_comm, self.nspins)
        self.nu_r = np.bincount(self.rank_ks.ravel())

        self._wfs_u = wfs_u
        wfs = wfs_u[0]
        self.u0 = wfs.k * self.nspins + wfs.spin
        self.u_q = {wfs.q: u for u, wfs in enumerate(wfs_u)}

        self.band_comm = wfs.band_comm
        self.domain_comm = wfs.domain_comm
        self.dtype = wfs.dtype
        self.nbands = wfs.nbands

        self.fermi_levels: Array1D | None = None  # hartree

        self.xp = wfs.xp

        self.move_wave_functions: Callable[..., None] = lambda *args: None

        self.read_from_file_init_wfs_dm = False

    @classmethod
    def create(cls,
               *,
               ibz: IBZ,
               ncomponents: int,
               create_wfs_func,
               kpt_comm: MPIComm = serial_comm,
               kpt_band_comm: MPIComm = serial_comm,
               comm: MPIComm = serial_comm
               ) -> Self:
        nspins = ncomponents % 3
        rank_ks = ibz.ranks(kpt_comm, nspins)

        wfs_u: list[WFT] = []
        q = 0
        for k in range(len(ibz)):
            for spin in range(nspins):
                if kpt_comm.rank == rank_ks[k, spin]:
                    wfs = create_wfs_func(spin, q, k,
                                          ibz.kpt_kc[k], ibz.weight_k[k])
                    wfs_u.append(wfs)
                    if spin == nspins - 1:
                        q += 1
        return cls(ibz,
                   ncomponents=ncomponents,
                   wfs_u=wfs_u,
                   kpt_comm=kpt_comm,
                   kpt_band_comm=kpt_band_comm,
                   comm=comm)

    @cached_property
    def mode(self):
        wfs = self._wfs_u[0]
        if isinstance(wfs, PWFDWaveFunctions):
            if hasattr(wfs.psit_nX.desc, 'ecut'):
                return 'pw'
            return 'fd'
        return 'lcao'

    def has_wave_functions(self) -> bool:
        raise NotImplementedError

    def get_max_shape(self, global_shape: bool = False) -> tuple[int, ...]:
        """Find the largest wave function array shape.

        For a PW-calculation, this shape could depend on k-point.
        """
        if global_shape:
            shape = np.array(max(wfs.array_shape(global_shape=True)
                                 for wfs in self))
            self.kpt_comm.max(shape)
            return tuple(shape)
        return max(wfs.array_shape() for wfs in self)

    @property
    def fermi_level(self) -> float:
        fl = self.fermi_levels
        if fl is None or len(fl) != 1:
            raise ValueError('No Fermi-level!')
        return fl[0]

    def summary(self, log):
        shape = self.get_max_shape(global_shape=True)
        wfs = self._wfs_u[0]
        nbytes = (len(self.ibz) *
                  self.nbands *
                  self.nspins *
                  wfs.bytes_per_band)
        ncores = (self.kpt_comm.size *
                  self.domain_comm.size *
                  self.band_comm.size)
        nproj = sum(len(setup.pt_j) for setup in wfs.setups)
        nbytesproj = bytes_for_projectors(self)
        if nbytesproj != -1:
            projectors_text = (
                f'  Projectors: {nbytesproj:_} bytes '
                f'({nbytesproj * self.band_comm.size // ncores:_} per core)\n')
        else:
            projectors_text = ''

        self.ibz.symmetries.summary(log)
        self.ibz.summary(log)
        log(f'{wfs._short_string(shape)}\n'
            f'Spin-components: {self.ncomponents}'
            ' (' + ('' if self.collinear else 'non-') + 'collinear spins)\n'
            f'Bands:           {self.nbands}\n'
            f'Projectors:      {nproj}\n'
            f'Spin-degeneracy: {self.spin_degeneracy}\n'
            f'Datatype:        {self.dtype}\n\n'
            'Memory:\n'
            f'  Storage: {"CPU" if self.xp is np else "GPU"}\n'
            f'  Wave functions: {nbytes:_} bytes '
            f'({nbytes // ncores:_} per core)\n' +
            projectors_text +
            '\nParallelization:\n'
            f'  kpt/spin: {self.kpt_comm.size}\n'
            f'  domain:   {self.domain_comm.size}\n'
            f'  band:     {self.band_comm.size}\n')

    def __iter__(self) -> Generator[WFT]:
        yield from self._wfs_u

    @property
    def atomdist(self):
        return self._wfs_u[0].P_ani.layout.atomdist

    def zero_padded_iter(self):
        """Load-balancing for kpt_comm when doing hybrid functionals."""
        for wfs in self._wfs_u:
            yield wfs
        npad = self.nu_r.max() - self.nu_r[self.kpt_comm.rank]
        w = wfs.weight
        wfs.weight = 0.0
        for _ in range(npad):
            yield wfs
        wfs.weight = w

    def move(self, relpos_ac, atomdist):
        self.ibz.symmetries.check_positions(relpos_ac)
        self.make_sure_wfs_are_read_from_gpw_file()
        for wfs in self:
            wfs.move(relpos_ac, atomdist, self.move_wave_functions)

    def orthonormalize(self, work_array_nX: np.ndarray = None):
        for wfs in self:
            wfs.orthonormalize(work_array_nX)

    @trace
    def calculate_occs(self,
                       occ_calc,
                       nelectrons: float,
                       fix_fermi_level=False) -> tuple[float, float, float]:
        degeneracy = self.spin_degeneracy

        # u index is q and s combined
        occ_un, fermi_levels, e_entropy = occ_calc.calculate(
            nelectrons=nelectrons / degeneracy,
            eigenvalues=[wfs.eig_n * Ha for wfs in self],
            weights=[wfs.weight for wfs in self],
            spins=[wfs.spin for wfs in self],
            fermi_levels_guess=(None
                                if self.fermi_levels is None else
                                self.fermi_levels * Ha),
            fix_fermi_level=fix_fermi_level)

        if not fix_fermi_level:
            self.fermi_levels = np.array(fermi_levels) / Ha
        else:
            assert self.fermi_levels is not None

        for occ_n, wfs in zips(occ_un, self):
            wfs._occ_n = occ_n

        e_entropy *= degeneracy / Ha
        e_band = 0.0
        for wfs in self:
            e_band += wfs.occ_n @ wfs.eig_n * wfs.weight * degeneracy
        e_band = self.kpt_comm.sum_scalar(float(e_band))  # XXX CPU float?

        return e_band, e_entropy, e_entropy * occ_calc.extrapolate_factor

    @property
    def has_occs(self) -> bool:
        flag = True
        try:
            for wfs in self:
                flag = flag and (wfs._occ_n is not None)
        except ValueError:
            return False
        return flag

    def calculate_density(self,
                          nt_sR: UGArray,
                          D_asii) -> None:
        """Compute density and place in ``nt_sR`` and ``D_asii``."""
        if nt_sR.desc.comm.size != self.domain_comm.size:
            my_nt_sR = nt_sR.desc.new(
                comm=self.domain_comm).empty(self.ncomponents, xp=self.xp)
            atomdist = self.atomdist
            my_D_asii = D_asii.layout.new(
                atomdist=atomdist, xp=self.xp).zeros(self.ncomponents)
            self.calculate_density(my_nt_sR, my_D_asii)
            my_nt_sR.redist_to(
                nt_sR, self.kpt_band_comm, serial_comm)
            D_asii.data[:] = my_D_asii.redist(
                D_asii.layout.atomdist, self.kpt_band_comm, serial_comm).data
            return

        nt_sR.data[:] = 0.0
        D_asii.data[:] = 0.0

        for wfs in self:
            wfs.add_to_density(nt_sR, D_asii)

        # This should be done in a more efficient way!!!
        # Also: where do we want the density?
        self.kpt_comm.sum(nt_sR.data)
        self.kpt_comm.sum(D_asii.data)
        self.band_comm.sum(nt_sR.data)
        self.band_comm.sum(D_asii.data)

    def normalize_density(self, density: Density) -> None:
        pass  # overwritten in LCAOIBZWaveFunctions class

    def add_to_ked(self, taut_sR) -> None:
        if taut_sR.desc.comm.size != self.domain_comm.size:
            my_taut_sR = taut_sR.desc.new(
                comm=self.domain_comm).empty(self.ncomponents, xp=self.xp)
            self.add_to_ked(my_taut_sR)
            my_taut_sR.redist_to(
                taut_sR, self.kpt_band_comm, serial_comm)
            return
        taut_sR.data[:] = 0.0
        for wfs in self:
            wfs.add_to_ked(taut_sR)
        self.kpt_comm.sum(taut_sR.data)
        self.band_comm.sum(taut_sR.data)

    def get_all_electron_wave_function(self,
                                       band,
                                       kpt=0,
                                       spin=0,
                                       grid_spacing=0.05,
                                       skip_paw_correction=False):
        if isinstance(self._wfs_u[0], PWFDWaveFunctions):
            wfs = self.get_wfs_on_master(
                kpt=kpt, spin=spin, n1=band, n2=band + 1)
            if wfs is None:
                return None
            psit_X = wfs.psit_nX[0].to_pbc_grid()
            P_ai = None if skip_paw_correction else wfs.P_ani[:, 0]
            setups = wfs.setups
            relpos_ac = wfs.relpos_ac
        else:
            krank = self.rank_ks[kpt][spin]
            psit_X = None
            P_ai = None
            wfs0 = self._wfs_u[0]
            setups = wfs0.setups
            relpos_ac = wfs0.relpos_ac
            if krank == self.kpt_comm.rank:
                wfs = self._get_wfs(kpt, spin)
                psit_bR = wfs.to_uniform_grid(band, band + 1)
                psit_ser = psit_bR.to_xp(np).gather()
                P_ani_ser = None
                if not skip_paw_correction:
                    wfs1 = wfs.collect_bands(band, band + 1)
                    if wfs1 is not None:
                        P_ani_ser = wfs1.P_ani.to_xp(np).gather()
                if wfs.domain_band_comm.rank == 0:
                    P_data = (None if P_ani_ser is None
                              else as_np(P_ani_ser.data))
                    if krank > 0:
                        send((psit_ser, P_data), 0, self.kpt_comm)
                        return None
                    psit_X = psit_ser[0].to_pbc_grid()
                    if P_ani_ser is not None:
                        P_ai = P_ani_ser[:, 0]
            elif self.comm.rank == 0:
                psit_ser, P_data = receive(krank, self.kpt_comm)
                psit_X = psit_ser[0].to_pbc_grid()
                if P_data is not None:
                    layout = AtomArraysLayout(
                        [s.ni for s in setups],
                        atomdist=AtomDistribution.from_number_of_atoms(
                            len(setups), serial_comm),
                        dtype=self.dtype)
                    P_ani_ser = layout.empty(P_data.shape[:-1])
                    P_ani_ser.data[:] = P_data
                    P_ai = P_ani_ser[:, 0]
            if psit_X is None:
                return None

        grid = psit_X.desc.uniform_grid_with_grid_spacing(grid_spacing)
        psi_r = psit_X.interpolate(grid=grid)

        if not skip_paw_correction:
            dphi_aj = setups.partial_wave_corrections()
            dphi_air = grid.atom_centered_functions(dphi_aj, relpos_ac)
            dphi_air.add_to(psi_r, P_ai)

        return psi_r

    def _get_wfs(self, kpt, spin):
        u = kpt * self.nspins + spin - self.u0
        assert u >= 0, (kpt, spin, self.nspins, self.u0)
        return self._wfs_u[u]

    def get_wfs_on_master(self,
                          *,
                          kpt: int = 0,
                          spin: int = 0,
                          n1=0,
                          n2=0):
        krank = self.rank_ks[kpt][spin]
        if krank == self.kpt_comm.rank:
            wfs = self._get_wfs(kpt, spin)
            wfs2 = wfs.collect_bands_and_domain(n1, n2)
            if krank == 0:
                return wfs2
            if wfs2 is not None:
                wfs2.send(0, self.kpt_comm)
            return
        if self.comm.rank == 0:
            return self._wfs_u[0].receive(krank, self.kpt_comm)
        return None

    def gather(self):
        # extract sizes from old wfs
        ncomponents = self.ncomponents
        nspins = ncomponents % 3
        ibz = self.ibz

        # gather wfs on master
        wfs_u = []
        for k in range(len(ibz)):
            for spin in range(nspins):
                wfs = self.get_wfs_on_master(kpt=k, spin=spin)
                wfs_u.append(wfs)

        fermi_levels = self.fermi_levels

        return ibz, ncomponents, wfs_u, fermi_levels

    def _get_eigs_or_occs(self, what: str, kpt: int, spin: int):
        attr = '_occ_n' if what == 'occs' else 'eig_n'
        if self.domain_comm.rank == 0 and self.band_comm.rank == 0:
            rank = self.rank_ks[kpt, spin]
            if rank == self.kpt_comm.rank:
                wfs = self._get_wfs(kpt, spin)
                if rank == 0:
                    return getattr(wfs, attr)
                self.kpt_comm.send(getattr(wfs, attr), 0)
            elif self.kpt_comm.rank == 0:
                x_n = np.empty(self.nbands)
                self.kpt_comm.receive(x_n, rank)
                return x_n
        return np.zeros(0)

    def get_all_eigs_and_occs(self, broadcast=False):
        warnings.warn('Please use get_all_eigs() and get_all_eigs()',
                      DeprecationWarning)
        return (self.get_all_eigs(broadcast=broadcast),
                self.get_all_occs(broadcast=broadcast))

    def get_all_eigs(self, broadcast=False):
        return self._get_all_eigs_or_occs('eigs', broadcast)

    def get_all_occs(self, broadcast=False):
        return self._get_all_eigs_or_occs('occs', broadcast)

    def _get_all_eigs_or_occs(self, what: str, broadcast: bool):
        nkpts = len(self.ibz)
        if broadcast or self.comm.rank == 0:
            x_skn = np.empty((self.nspins, nkpts, self.nbands))
        else:
            x_skn = np.empty((0, 0, 0))
        for k in range(nkpts):
            for s in range(self.nspins):
                x_n = self._get_eigs_or_occs(what, k, s)
                if self.comm.rank == 0:
                    x_skn[s, k, :] = x_n
        if broadcast:
            self.comm.broadcast(x_skn, 0)
        return x_skn

    def forces(self,
               potential: Potential,
               hamiltonian,
               D_asii) -> Array2D:
        self.make_sure_wfs_are_read_from_gpw_file()
        F_av = self.xp.zeros((len(potential.dH_asii), 3))
        for wfs in self:
            F_av += wfs.force_contribution(potential)
        self.kpt_comm.sum(F_av)
        F_av += hamiltonian.force_contribution(self, D_asii)
        return F_av

    def write(self, writer: Writer, flags) -> None:
        """Write fermi-level(s), eigenvalues, occupation numbers, ...

        ... k-points, symmetry information, projections and possibly
        also the wave functions.
        """
        eig_skn = self.get_all_eigs()
        occ_skn = self.get_all_occs()
        assert self.fermi_levels is not None
        if self.comm.rank == 0:
            if not self.collinear:
                eig_skn = eig_skn[0]
                occ_skn = occ_skn[0]
            writer.write(fermi_levels=self.fermi_levels * Ha,
                         eigenvalues=eig_skn * Ha,
                         occupations=occ_skn)
        ibz = self.ibz
        writer.child('kpts').write(
            atommap=ibz.symmetries.atommap_sa,
            bz2ibz=ibz.bz2ibz_K,
            bzkpts=ibz.bz.kpt_Kc,
            ibzkpts=ibz.kpt_kc,
            rotations=ibz.symmetries.rotation_scc,
            translations=ibz.symmetries.translation_sc,
            weights=ibz.weight_k)

        nproj = self._wfs_u[0].P_ani.layout.size

        spin_k_shape: tuple[int, ...]
        proj_shape: tuple[int, ...]

        if self.collinear:
            spin_k_shape = (self.ncomponents, len(ibz))
            proj_shape = (self.nbands, nproj)
        else:
            spin_k_shape = (len(ibz),)
            proj_shape = (self.nbands, 2, nproj)

        if flags.include_projections:
            self._write_projections(writer, spin_k_shape, proj_shape, flags)

        if flags.include_wfs and self.has_wave_functions():
            self._write_wave_functions(writer, spin_k_shape, flags)

    def _write_projections(self, writer, spin_k_shape, proj_shape, flags):
        proj_dtype = flags.storage_dtype(self.dtype)
        writer.add_array('projections', spin_k_shape + proj_shape, proj_dtype)
        if self.nbands == 0:
            return

        proj_tail = proj_shape[1:]
        bytes_per_band = max(
            1, prod(proj_tail) * np.dtype(self.dtype).itemsize)
        B_io = min(
            self.nbands,
            max(1, min(_GPW_IO_BAND_CHUNK,
                       (32 * 1024**2) // bytes_per_band)))
        recv_buf = (np.empty((B_io,) + proj_tail, dtype=self.dtype)
                    if self.comm.rank == 0 and self.kpt_comm.size > 1
                    else None)

        for spin in range(self.nspins):
            for k, rank in enumerate(self.rank_ks[:, spin]):
                for n1 in range(0, self.nbands, B_io):
                    n2 = min(n1 + B_io, self.nbands)
                    n_chunk = n2 - n1
                    if rank == self.kpt_comm.rank:
                        wfs = self._get_wfs(k, spin)
                        P_ani = wfs.P_ani
                        band_comm = P_ani.comm
                        b1, b2 = P_ani.my_slice()
                        loc_1 = max(0, min(b2 - b1, n1 - b1))
                        loc_2 = max(loc_1, min(b2 - b1, n2 - b1))
                        loc_cnt = loc_2 - loc_1

                        sub_cpu = np.ascontiguousarray(
                            as_np(P_ani.data[loc_1:loc_2]))
                        sub_aa = AtomArrays(
                            P_ani.layout.new(xp=np),
                            dims=(loc_cnt,) + P_ani.dims[1:],
                            data=sub_cpu)
                        gathered_aa = sub_aa.gather()
                        if gathered_aa is not None:
                            local_P = gathered_aa.data.reshape(
                                (loc_cnt,) + proj_tail)
                            if band_comm.size == 1:
                                chunk_P = local_P
                            elif band_comm.rank == 0:
                                mynbands = (
                                    (self.nbands + band_comm.size - 1) //
                                    band_comm.size)
                                chunk_P = np.empty(
                                    (n_chunk,) + proj_tail, dtype=self.dtype)
                                for r in range(band_comm.size):
                                    rb1 = min(r * mynbands, self.nbands)
                                    rb2 = min((r + 1) * mynbands, self.nbands)
                                    ov1 = max(n1, rb1)
                                    ov2 = min(n2, rb2)
                                    if ov2 > ov1:
                                        if r == 0:
                                            chunk_P[ov1 - n1:ov2 - n1] = (
                                                local_P)
                                        else:
                                            band_comm.receive(
                                                chunk_P[ov1 - n1:ov2 - n1], r)
                            else:
                                if loc_cnt > 0:
                                    band_comm.send(
                                        np.ascontiguousarray(local_P), 0)
                                chunk_P = None

                            if chunk_P is not None:
                                if rank == 0:
                                    writer.fill(chunk_P.astype(proj_dtype))
                                else:
                                    self.kpt_comm.send(
                                        np.ascontiguousarray(chunk_P), 0)
                    elif self.comm.rank == 0:
                        assert recv_buf is not None
                        buf = recv_buf[:n_chunk]
                        self.kpt_comm.receive(buf, rank)
                        writer.fill(buf.astype(proj_dtype))

    def _write_wave_functions(self, writer, spin_k_shape, flags):
        self.make_sure_wfs_are_read_from_gpw_file()
        xshape = self.get_max_shape(global_shape=True)
        shape = spin_k_shape + (self.nbands,) + xshape
        dtype = (as_complex_dtype(self.dtype) if self.mode == 'pw'
                 else self.dtype)
        dtype_write = flags.storage_dtype(dtype)
        c = 1.0 if self.mode == 'lcao' else Bohr**-1.5

        writer.add_array('coefficients', shape, dtype=dtype_write)
        if self.nbands == 0:
            return

        bytes_per_band = max(1, prod(xshape) * np.dtype(dtype).itemsize)
        B_io = min(
            self.nbands,
            max(1, min(_GPW_IO_BAND_CHUNK,
                       (64 * 1024**2) // bytes_per_band)))
        buf_nX: np.ndarray | None = None

        for spin in range(self.nspins):
            for k, rank in enumerate(self.rank_ks[:, spin]):
                for n1 in range(0, self.nbands, B_io):
                    n2 = min(n1 + B_io, self.nbands)
                    n_chunk = n2 - n1
                    if rank == self.kpt_comm.rank:
                        wfs = self._get_wfs(k, spin)
                        coef_nX = wfs.gather_wave_function_coefficients(
                            n1, n2)
                        if wfs.domain_band_comm.rank == 0:
                            coef_nX = as_np(coef_nX)
                            if self.mode == 'pw':
                                x = coef_nX.shape[-1]
                                if x < xshape[-1]:
                                    if buf_nX is None:
                                        buf_nX = np.empty(
                                            (B_io,) + xshape, dtype=dtype)
                                    # Zero-pad PW coefficients to max k-pt size
                                    pad_buf = buf_nX[:n_chunk]
                                    pad_buf[..., :x] = coef_nX
                                    pad_buf[..., x:] = 0.0
                                    coef_nX = pad_buf
                            if rank == 0:
                                writer.fill(
                                    flags.to_storage_dtype(coef_nX * c))
                            else:
                                self.kpt_comm.send(
                                    np.ascontiguousarray(coef_nX), 0)
                    elif self.comm.rank == 0:
                        if buf_nX is None:
                            buf_nX = np.empty((B_io,) + xshape, dtype=dtype)
                        recv_chunk = buf_nX[:n_chunk]
                        self.kpt_comm.receive(recv_chunk, rank)
                        writer.fill(flags.to_storage_dtype(recv_chunk * c))

    def write_summary(self, log):
        fl = self.fermi_levels * Ha
        if len(fl) == 1:
            log(f'\nFermi level: {fl[0]:.3f}')
        else:
            log(f'\nFermi levels: {fl[0]:.3f}, {fl[1]:.3f}')

        ibz = self.ibz

        eig_skn = self.get_all_eigs()
        occ_skn = self.get_all_occs()

        if self.comm.rank != 0:
            return

        eig_skn *= Ha

        D = self.spin_degeneracy
        nbands = eig_skn.shape[2]

        k = 0  # only show one k-point

        # First, last and +-8 bands window around Fermi level:
        rows = []
        skipping = False
        if self.nspins == 1:
            header = ['band index', 'eig [eV]', f'occ [0-{D}]']
            eig_n = eig_skn[0, k]
            n0 = (eig_n < fl[0]).sum() - 0.5
            for n, (e, f) in enumerate(zips(eig_n, occ_skn[0, k])):
                if n == 0 or abs(n - n0) < 8 or n == nbands - 1:
                    rows.append([f'{n:4}', f'{e:13.3f}', f'{D * f:9.3f}'])
                    skipping = False
                else:
                    if not skipping:
                        rows.append(['...', '', ''])
                        skipping = True
        else:
            header = ['band index',
                      'eig [eV]', 'occ [0-1]',
                      'eig [eV]', 'occ [0-1]']
            eig1_n, eig2_n = eig_skn[:, k]
            n0 = ((eig1_n < fl[0]).sum() / 2 +
                  (eig2_n < fl[-1]).sum() / 2 - 0.5)
            for n, (e1, f1, e2, f2) in enumerate(zips(eig1_n,
                                                      occ_skn[0, k],
                                                      eig2_n,
                                                      occ_skn[1, k])):
                if n == 0 or abs(n - n0) < 8 or n == nbands - 1:
                    rows.append([f'{n:4}',
                                 f'{e1:13.3f}', f'{f1:9.3f}',
                                 f'{e2:13.3f}', f'{f2:9.3f}'])
                    skipping = False
                else:
                    if not skipping:
                        rows.append(['...', '', '', '', ''])
                        skipping = True

        x, y, z = ibz.kpt_kc[k]
        title = f'Eigenvalues  # (at kpt = [{x:.3f}, {y:.3f}, {z:.3f}])'
        log.table(title, header, rows)

        try:
            from ase.dft.bandgap import GapInfo
        except ImportError:
            log('No gapinfo -- requires new ASE')
            return

        try:
            log()
            fermilevel = fl[0]
            gapinfo = GapInfo(eigenvalues=eig_skn - fermilevel)
            log(gapinfo.description(ibz_kpoints=ibz.kpt_kc))
        except ValueError:
            # Maybe we only have the occupied bands and no empty bands
            log('Could not find a gap')

    def make_sure_wfs_are_read_from_gpw_file(self):
        for wfs in self:
            psit_nX = getattr(wfs, 'psit_nX', None)
            if psit_nX is None:
                return
            if hasattr(psit_nX.data, 'fd'):  # fd=file-descriptor
                self.read_from_file_init_wfs_dm = True
                psit_nX.data = np.ascontiguousarray(psit_nX.data[:])  # read

    def get_homo_lumo(self, spin: int = None) -> Array1D:
        """Return HOMO and LUMO eigenvalues."""
        if self.ncomponents == 1:
            assert spin == 0 or spin is None
            spin = 0
        elif self.ncomponents == 2:
            if spin is None:
                h0, l0 = self.get_homo_lumo(0)
                h1, l1 = self.get_homo_lumo(1)
                return np.array([max(h0, h1), min(l0, l1)])
        else:
            assert spin == 0 or spin is None
            spin = 0

        nocc = 0.0
        for wfs in self:
            if wfs.spin == spin:
                nocc += wfs.occ_n.sum() * wfs.weight
        nocc = self.kpt_comm.sum_scalar(nocc)
        n = int(round(nocc))

        homo = -np.inf
        if n > 0:
            for wfs in self:
                if wfs.spin == spin:
                    homo = max(homo, wfs.eig_n[n - 1])
        homo = self.kpt_comm.max_scalar(homo)

        lumo = np.inf
        if n < self.nbands:
            for wfs in self:
                if wfs.spin == spin:
                    lumo = min(lumo, wfs.eig_n[n])
        lumo = self.kpt_comm.min_scalar(lumo)

        return np.array([homo, lumo])

    def calculate_kinetic_energy(self,
                                 hamiltonian,
                                 density: Density) -> float:
        e_kin = 0.0
        for wfs in self:
            e_kin += hamiltonian.calculate_kinetic_energy(wfs, skip_sum=True)
        e_kin = self.comm.sum_scalar(e_kin)

        # PAW corrections:
        e_kin_paw = 0.0
        for a, D_sii in density.D_asii.items():
            setup = wfs.setups[a]
            D_p = pack_density(D_sii.real[:density.ndensities].sum(0))
            e_kin_paw += setup.K_p @ D_p + setup.Kc
        e_kin_paw = density.grid.comm.sum_scalar(e_kin_paw)

        return e_kin + e_kin_paw

    def highest_occupied_bands(self, tolerance: float = 1e-5) -> list[int]:

        # return the highest occupied band
        nocc_s = [0 for _ in range(self.nspins)]
        for wfs in self:
            mask = np.abs(wfs.occ_n) > tolerance
            highest_occupied = np.flatnonzero(mask)[-1] if np.any(mask) else -1
            nocc_s[wfs.spin] = int(max(nocc_s[wfs.spin], highest_occupied + 1))

        return [int(self.kpt_comm.max_scalar(nocc)) for nocc in nocc_s]


def bytes_for_projectors(ibzwfs: IBZWaveFunctions) -> int:
    """Calculate number of bytes used for PAW projectors.

    Without creating them!
    """
    if ibzwfs.mode != 'pw':
        # TODO ...
        return -1
    wfs = ibzwfs._wfs_u[0]
    setups = wfs.setups
    nunique = 0
    lmax = 0
    for setup in setups.setups.values():
        nunique += len(setup.pt_j)
        lmax = max(max((pt.l for pt in setup.pt_j), default=0), lmax)
    return len(ibzwfs.ibz) * wfs.bytes_per_band * (
        (lmax + 1)**2 +  # Y_LG
        nunique +  # f_sG
        len(setups))  # emiGR_Ga
