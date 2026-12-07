from __future__ import annotations

from math import pi, sqrt

import numpy as np
from ase.units import Bohr, Ha

from gpaw.core.atom_arrays import AtomArrays, AtomDistribution
from gpaw.core.atom_centered_functions import (AtomArraysLayout,
                                               AtomCenteredFunctions)
from gpaw.core.plane_waves import PWDesc
from gpaw.core.uniform_grid import UGArray, UGDesc
from gpaw.gpu import as_np
from gpaw.mpi import MPIComm, serial_comm
from gpaw.new import trace, zips
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.symmetry import GPUSymmetrizationPlan, SymmetrizationPlan
from gpaw.setup import Setups
from gpaw.typing import Array3D, Vector
from gpaw.utilities import unpack_density, unpack_hermitian


def build_comp_charge_plan(D_layout: AtomArraysLayout,
                           atomdist: AtomDistribution,
                           delta_aiiL: list[Array3D],
                           delta0_a: list[float],
                           xp):
    """Build setup-grouped GEMM contraction plan and monopole vector."""
    ccc_layout = AtomArraysLayout(
        [delta_iiL.shape[2] for delta_iiL in delta_aiiL],
        atomdist=atomdist,
        xp=xp)

    d_ranges = {a: (I1, I2) for a, I1, I2 in D_layout.myindices}
    grouped: dict[int, list[tuple[int, int, int, int, int]]] = {}
    delta0_np = np.zeros(ccc_layout.mysize, dtype=float)
    delta0_local_sum = 0.0
    for a, L1, L2 in ccc_layout.myindices:
        I1, I2 = d_ranges[a]
        grouped.setdefault(id(delta_aiiL[a]), []).append(
            (a, I1, I2, L1, L2))
        d0 = float(delta0_a[a])
        delta0_local_sum += d0
        if L2 > L1:
            delta0_np[L1] = d0

    is_cpupy = (xp is np or getattr(xp, '__name__', '').endswith('cpupy'))
    groups = []
    for entries in grouped.values():
        a0 = entries[0][0]
        delta_iiL = delta_aiiL[a0]
        ni2 = int(delta_iiL.shape[0] * delta_iiL.shape[1])
        nL = int(delta_iiL.shape[2])
        delta_src = as_np(delta_iiL) if is_cpupy else delta_iiL
        delta_2d = xp.ascontiguousarray(
            xp.asarray(delta_src, dtype=float).reshape((ni2, nL)))
        n_a = len(entries)
        if n_a == 1:
            _, I1, I2, L1, L2 = entries[0]
            groups.append(('contig', I1, I2, L1, L2, 1, ni2, nL, delta_2d))
        else:
            is_contig = all(
                entries[k][1] == entries[k - 1][2] and
                entries[k][3] == entries[k - 1][4]
                for k in range(1, n_a))
            if is_contig:
                I1 = entries[0][1]
                I2 = entries[-1][2]
                L1 = entries[0][3]
                L2 = entries[-1][4]
                groups.append(
                    ('contig', I1, I2, L1, L2, n_a, ni2, nL, delta_2d))
            else:
                d_idx = np.concatenate(
                    [np.arange(I1, I2, dtype=np.intp)
                     for _, I1, I2, _, _ in entries])
                l_idx = np.concatenate(
                    [np.arange(L1, L2, dtype=np.intp)
                     for _, _, _, L1, L2 in entries])
                groups.append((
                    'indexed',
                    xp.asarray(d_idx),
                    xp.asarray(l_idx),
                    0, 0, n_a, ni2, nL, delta_2d))

    delta_L0_flat = xp.zeros(D_layout.mysize, dtype=float)
    for a, I1, I2 in D_layout.myindices:
        d0_arr = delta_aiiL[a][:, :, 0]
        d0_src = as_np(d0_arr) if is_cpupy else d0_arr
        delta_L0_flat[I1:I2] = xp.asarray(
            d0_src, dtype=float).reshape((-1,))

    delta0_vec = xp.asarray(delta0_np)
    return ccc_layout, groups, delta0_vec, delta_L0_flat, delta0_local_sum


class Density:
    @classmethod
    def from_data_and_setups(cls,
                             nt_sR: UGArray,
                             taut_sR: UGArray | None,
                             D_asii: AtomArrays,
                             charge: float,
                             setups: Setups,
                             nct_aX: AtomCenteredFunctions,
                             tauct_aX: AtomCenteredFunctions) -> Density:
        xp = nt_sR.xp
        return cls(nt_sR,
                   taut_sR,
                   D_asii,
                   charge,
                   setups.nvalence + setups.core_charge,
                   [xp.asarray(setup.Delta_iiL) for setup in setups],
                   [setup.Delta0 for setup in setups],
                   [unpack_hermitian(setup.N0_p) for setup in setups],
                   [setup.n_j for setup in setups],
                   [setup.l_j for setup in setups],
                   nct_aX,
                   tauct_aX)

    @classmethod
    def from_superposition(cls,
                           *,
                           grid,
                           nct_aX,
                           tauct_aX,
                           atomdist,
                           setups,
                           basis_set,
                           magmom_av,
                           ncomponents,
                           charge=0.0,
                           hund=False,
                           mgga=False):
        xp = nct_aX.xp
        atom_array_layout = AtomArraysLayout(
            [(setup.ni, setup.ni) for setup in setups],
            atomdist=atomdist, dtype=float if ncomponents < 4 else complex)
        D_asii = atom_array_layout.empty(ncomponents)
        f_asi = {a: atomic_occupation_numbers(setup,
                                              magmom_v,
                                              ncomponents,
                                              hund,
                                              charge / len(setups))
                 for a, (setup, magmom_v)
                 in enumerate(zips(setups, magmom_av))}
        nt_sR = basis_set.grid.zeros(ncomponents, xp=xp)
        basis_set.add_to_density(nt_sR.data, f_asi)
        if nt_sR.desc.comm.size != grid.comm.size:
            nt_sR = nt_sR.redist(grid, basis_set.kpt_band_comm, serial_comm)
        for a, D_sii in D_asii.items():
            D_sii[:] = unpack_density(
                setups[a].initialize_density_matrix(f_asi[a]))

        density = cls.from_data_and_setups(nt_sR,
                                           None,
                                           D_asii.to_xp(xp),
                                           charge,
                                           setups,
                                           nct_aX,
                                           tauct_aX)
        ndensities = ncomponents % 3
        density.nt_sR.data[:ndensities] += density.nct_R.data
        if mgga:
            density.taut_sR = nt_sR.new()
            density.taut_sR.data[:] = density.tauct_R.data
        return density

    def __init__(self,
                 nt_sR: UGArray,
                 taut_sR: UGArray | None,
                 D_asii: AtomArrays,
                 charge: float,
                 nvalence: float,
                 delta_aiiL: list[Array3D],
                 delta0_a: list[float],
                 N0_aii,
                 n_aj: list[list[int]],
                 l_aj: list[list[int]],
                 nct_aX: AtomCenteredFunctions,
                 tauct_aX: AtomCenteredFunctions):
        self.nt_sR = nt_sR
        self.taut_sR = taut_sR
        self.D_asii = D_asii
        self.delta_aiiL = delta_aiiL
        self.delta0_a = delta0_a
        self.N0_aii = N0_aii
        self.n_aj = n_aj
        self.l_aj = l_aj
        self.charge = charge
        self.nvalence = nvalence
        self.nct_aX = nct_aX
        self.tauct_aX = tauct_aX

        self.grid = nt_sR.desc
        self.ncomponents = nt_sR.dims[0]
        self.ndensities = self.ncomponents % 3
        self.collinear = self.ncomponents != 4
        self.natoms = len(delta0_a)
        self.comm = self.grid.comm

        self._nct_R = None
        self._tauct_R = None

        self.symplan = None
        self._comp_charge_plan = None

    def __repr__(self):
        return f'Density({self.nt_sR}, {self.D_asii}, charge={self.charge})'

    def __str__(self) -> str:
        return (f'Density:\n'
                f'  Valence electrons: {self.nvalence}\n'
                f'  Components: {self.ncomponents}\n'
                f'  Grid points: {self.nt_sR.desc.size}\n'
                f'  Charge: {self.charge}  # |e|\n')

    @property
    def atomdist(self):
        return self.D_asii.layout.atomdist

    @property
    def nct_R(self):
        if self._nct_R is None:
            self._nct_R = self.grid.empty(xp=self.nt_sR.xp)
            self.nct_aX.to_uniform_grid(out=self._nct_R,
                                        scale=1.0 / (self.ncomponents % 3))
        return self._nct_R

    @property
    def tauct_R(self):
        if self._tauct_R is None:
            self._tauct_R = self.grid.empty(xp=self.nt_sR.xp)
            self.tauct_aX.to_uniform_grid(out=self._tauct_R,
                                          scale=1.0 / (self.ncomponents % 3))
        return self._tauct_R

    def new(self, new_grid, pw, relpos_ac=None, atomdist=None):
        if relpos_ac is not None:
            self.move(relpos_ac, atomdist)
        new_pw = PWDesc(ecut=0.99 * new_grid.ekin_max(),
                        cell=new_grid.cell,
                        comm=new_grid.comm)
        old_nt_sR = self.nt_sR.to_pbc_grid()
        old_grid = old_nt_sR.desc
        old_pw = PWDesc(ecut=0.99 * old_grid.ekin_max(),
                        cell=old_grid.cell,
                        comm=new_grid.comm)
        new_nt_sR = new_grid.empty(self.ncomponents, xp=self.nt_sR.xp)
        for new_nt_R, old_nt_R in zips(new_nt_sR, old_nt_sR):
            old_nt_R.fft(pw=old_pw).morph(new_pw).ifft(out=new_nt_R)

        self.nct_aX.change_cell(pw)
        self.tauct_aX.change_cell(pw)

        return Density(
            new_nt_sR,
            None if self.taut_sR is None else new_nt_sR.new(zeroed=True),
            self.D_asii,
            self.charge,
            self.nvalence,
            self.delta_aiiL,
            self.delta0_a,
            self.N0_aii,
            self.n_aj,
            self.l_aj,
            self.nct_aX,
            self.tauct_aX)

    def _get_comp_charge_plan(self):
        D_layout = self.D_asii.layout
        xp = D_layout.xp
        delta_tuple = tuple(self.delta_aiiL)
        cached = self._comp_charge_plan
        if cached is not None:
            c_lay, c_adist, c_xp, c_n0, c_deltas, plan = cached
            if (c_lay is D_layout and c_adist is self.atomdist and
                    c_xp is xp and c_n0 == len(self.delta0_a) and
                    len(c_deltas) == len(delta_tuple) and
                    all(a is b for a, b in zip(c_deltas, delta_tuple))):
                return plan
        plan = build_comp_charge_plan(
            D_layout, self.atomdist, self.delta_aiiL, self.delta0_a, xp)
        self._comp_charge_plan = (
            D_layout, self.atomdist, xp, len(self.delta0_a), delta_tuple, plan)
        return plan

    @trace
    def calculate_compensation_charge_coefficients(self) -> AtomArrays:
        ccc_layout, groups, delta0_vec, _, _ = self._get_comp_charge_plan()
        ccc_aL = ccc_layout.empty()
        if not groups:
            return ccc_aL

        xp = ccc_layout.xp
        D_data = self.D_asii.data[:self.ndensities]
        if np.issubdtype(D_data.dtype, np.complexfloating):
            D_r = D_data.real
            D_real = xp.ascontiguousarray(
                D_r if D_r.dtype == np.float64 else D_r.astype(np.float64))
        elif D_data.dtype != np.float64:
            D_real = xp.ascontiguousarray(D_data, dtype=np.float64)
        else:
            D_real = D_data
        D_sum = (D_real[0] if self.ndensities == 1
                 else (D_real[0] + D_real[1]))
        Q_data = ccc_aL.data
        for mode, a1, a2, L1, L2, n_a, ni2, nL, delta_2d in groups:
            if mode == 'contig':
                D_blk = xp.ascontiguousarray(
                    D_sum[a1:a2]).reshape((n_a, ni2))
                Q_data[L1:L2] = (D_blk @ delta_2d).reshape((-1,))
            else:
                D_blk = xp.ascontiguousarray(
                    D_sum[a1]).reshape((n_a, ni2))
                Q_data[a2] = (D_blk @ delta_2d).reshape((-1,))
        if Q_data.size > 0:
            Q_data += delta0_vec
        return ccc_aL

    def calculate_compensation_charge_monopole_local(self):
        """Calculate local (unreduced) monopole compensation charge."""
        _, _, _, delta_L0_flat, delta0_local_sum = self._get_comp_charge_plan()
        xp = self.D_asii.layout.xp
        if delta_L0_flat.size == 0:
            return xp.asarray(delta0_local_sum * sqrt(4 * pi), dtype=float)
        D_data = self.D_asii.data[:self.ndensities]
        if np.issubdtype(D_data.dtype, np.complexfloating):
            D_r = D_data.real
            D_real = xp.ascontiguousarray(
                D_r if D_r.dtype == np.float64 else D_r.astype(np.float64))
        elif D_data.dtype != np.float64:
            D_real = xp.ascontiguousarray(D_data, dtype=np.float64)
        else:
            D_real = D_data
        D_sum = (D_real[0] if self.ndensities == 1
                 else (D_real[0] + D_real[1]))
        local_q0 = (D_sum @ delta_L0_flat) + delta0_local_sum
        return local_q0 * sqrt(4 * pi)

    def normalize(self, background_charge: float) -> None:
        local_comp = self.calculate_compensation_charge_monopole_local()
        local_pseudo = self.nt_sR[:self.ndensities].integrate(
            skip_sum=True).sum()
        xp = self.nt_sR.xp
        if xp is not np and self.D_asii.layout.xp is xp:
            pair = as_np(xp.stack((local_pseudo, local_comp)))
            buf = np.array([float(pair[0]), float(pair[1])], dtype=float)
        else:
            buf = np.array(
                [float(as_np(local_pseudo)), float(as_np(local_comp))],
                dtype=float)
        if self.comm.size > 1:
            self.comm.sum(buf)
        pseudo_charge = float(buf[0])
        comp_charge = float(buf[1])
        charge = comp_charge + self.charge - background_charge
        if pseudo_charge != 0.0:
            x = -charge / pseudo_charge
            self.nt_sR.data *= x

    @trace
    def update(self, ibzwfs: IBZWaveFunctions, ked=False):
        ibzwfs.calculate_density(self.nt_sR, self.D_asii)
        self.nt_sR.data[:self.ndensities] += self.nct_R.data

        # LCAO ...:
        ibzwfs.normalize_density(self)

        if ked:
            self.update_ked(ibzwfs, symmetrize=False)

        self.symmetrize(ibzwfs.ibz.symmetries)

    def update_ked(self, ibzwfs, symmetrize=True):
        if self.taut_sR is None:
            self.taut_sR = self.nt_sR.new()
        ibzwfs.add_to_ked(self.taut_sR)  # should be renamed to calc_ked() XXX
        self.taut_sR.data[:self.ndensities] += self.tauct_R.data
        if symmetrize:
            symmetries = ibzwfs.ibz.symmetries
            self.taut_sR.symmetrize(symmetries.rotation_scc,
                                    symmetries.translation_sc)

    @trace
    def symmetrize(self, symmetries):
        self.nt_sR.symmetrize(symmetries.rotation_scc,
                              symmetries.translation_sc)
        if self.taut_sR is not None:
            self.taut_sR.symmetrize(symmetries.rotation_scc,
                                    symmetries.translation_sc)

        xp = self.nt_sR.xp
        if xp is np:
            D_asii = self.D_asii.gather(broadcast=True, copy=True)
            if self.symplan is None:
                self.symplan = SymmetrizationPlan(symmetries, self.l_aj)
            self.symplan.apply_distributed(D_asii, self.D_asii)
        else:
            # GPU version does all the work in rank 0 for now
            D_asii = self.D_asii.gather(copy=True)
            if self.comm.rank == 0:
                if self.symplan is None:
                    self.symplan = GPUSymmetrizationPlan(
                        symmetries, self.l_aj, D_asii.layout)
                self.symplan.apply(D_asii.data, D_asii.data)
            self.D_asii.scatter_from(D_asii)

    @trace
    def move(self, relpos_ac, atomdist):
        self.nt_sR.data[:self.ndensities] -= self.nct_R.data
        self.nct_aX.move(relpos_ac, atomdist)
        self.tauct_aX.move(relpos_ac, atomdist)
        self._nct_R = None
        self._tauct_R = None
        self.nt_sR.data[:self.ndensities] += self.nct_R.data
        self.D_asii = self.D_asii.moved(atomdist)
        self._comp_charge_plan = None

    @trace
    def redist(self,
               grid: UGDesc,
               xdesc,
               atomdist: AtomDistribution,
               comm1: MPIComm,
               comm2: MPIComm) -> Density:
        return Density(
            self.nt_sR.redist(grid, comm1, comm2),
            None
            if self.taut_sR is None else
            self.taut_sR.redist(grid, comm1, comm2),
            self.D_asii.redist(atomdist, comm1, comm2),
            self.charge,
            self.nvalence,
            self.delta_aiiL,
            self.delta0_a,
            self.N0_aii,
            self.n_aj,
            self.l_aj,
            nct_aX=self.nct_aX.new(xdesc, atomdist),
            tauct_aX=self.tauct_aX.new(xdesc, atomdist))

    def calculate_dipole_moment(self, relpos_ac):
        dip_v = np.zeros(3)
        ccc_aL = self.calculate_compensation_charge_coefficients()
        ccc_aL = ccc_aL.to_cpu()
        pos_av = relpos_ac @ self.nt_sR.desc.cell_cv
        for a, ccc_L in ccc_aL.items():
            c = ccc_L[0]
            dip_v -= c * (4 * pi)**0.5 * pos_av[a]
            if len(ccc_L) > 1:
                y, z, x = ccc_L[1:4]
                dip_v -= np.array([x, y, z]) * (4 * pi / 3)**0.5
        self.comm.sum(dip_v)
        for nt_R in self.nt_sR[:self.ndensities]:
            dip_v -= as_np(nt_R.moment())
        return dip_v

    def calculate_orbital_magnetic_moments(self):
        if self.collinear:
            from gpaw.new.calculation import CalculationModeError
            raise CalculationModeError(
                'Calculator is in collinear mode. '
                'Collinear calculations require spin–orbit '
                'coupling for nonzero orbital magnetic moments.')

        D_asii = self.D_asii
        if D_asii.layout.size != D_asii.layout.mysize:
            raise ValueError(
                'Atomic density matrices should be collected on all '
                'ranks when calculating orbital magnetic moments.')

        from gpaw.new.orbmag import calculate_orbmag_from_density
        return calculate_orbmag_from_density(D_asii, self.n_aj, self.l_aj)

    def calculate_magnetic_moments(self):
        magmom_av = np.zeros((self.natoms, 3))
        magmom_v = np.zeros(3)
        domain_comm = self.comm

        if self.ncomponents == 2:
            for a, D_sii in self.D_asii.items():
                M_ii = as_np(D_sii[0] - D_sii[1])
                magmom_av[a, 2] = np.einsum('ij, ij ->', M_ii, self.N0_aii[a])
                delta_ii = as_np(self.delta_aiiL[a][:, :, 0])
                magmom_v[2] += (np.einsum('ij, ij ->', M_ii, delta_ii) *
                                sqrt(4 * pi))
            domain_comm.sum(magmom_av)
            domain_comm.sum(magmom_v)

            M_s = self.nt_sR.integrate()
            magmom_v[2] += M_s[0] - M_s[1]

        elif self.ncomponents == 4:
            for a, D_sii in self.D_asii.items():
                M_vii = as_np(D_sii[1:4].real)
                magmom_av[a] = np.einsum('vij, ij -> v',
                                         M_vii, self.N0_aii[a])
                delta_ii = as_np(self.delta_aiiL[a][:, :, 0])
                magmom_v += (np.einsum('vij, ij -> v', M_vii, delta_ii) *
                             sqrt(4 * pi))
            domain_comm.sum(magmom_av)
            domain_comm.sum(magmom_v)
            magmom_v += as_np(self.nt_sR.integrate())[1:]

        return magmom_v, magmom_av

    def gather(self):
        D_asp = self.D_asii.to_cpu().to_lower_triangle().gather()
        nt_sR = self.nt_sR.to_xp(np).gather()
        taut_sR = None
        if self.taut_sR is not None:
            taut_sR = self.taut_sR.to_xp(np).gather()
        return D_asp, nt_sR, taut_sR

    @trace
    def write_to_gpw(self, writer, flags):
        D_asp, nt_sR, taut_sR = self.gather()

        if D_asp is None:
            return  # let master do the writing
        writer.write(
            density=flags.to_storage_dtype(nt_sR.data * Bohr**-3),
            atomic_density_matrices=D_asp.data)
        if self.taut_sR is not None:
            writer.write(ked=flags.to_storage_dtype(
                taut_sR.data * (Ha * Bohr**-3)))


def atomic_occupation_numbers(setup,
                              magmom_v: Vector,
                              ncomponents: int,
                              hund: bool = False,
                              charge: float = 0.0):
    M = np.linalg.norm(magmom_v)
    nspins = min(ncomponents, 2)
    f_si = setup.calculate_initial_occupation_numbers(
        M, hund, charge=charge, nspins=nspins)

    if ncomponents == 1:
        pass
    elif ncomponents == 2:
        if magmom_v[2] < 0:
            f_si = f_si[::-1].copy()
    else:
        f_i = f_si.sum(0)
        fm_i = f_si[0] - f_si[1]
        f_si = np.zeros((4, len(f_i)))
        f_si[0] = f_i
        if M > 0:
            f_si[1:] = np.asarray(magmom_v)[:, np.newaxis] / M * fm_i

    return f_si
