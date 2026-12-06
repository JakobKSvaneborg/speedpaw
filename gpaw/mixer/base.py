import numpy as np

from gpaw import GPAW_NO_C_EXTENSION
from gpaw.core.arrays import DomainType, XArray
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution)
from gpaw.mixer.metric import BaseMetric
from gpaw.mpi import MPIComm
from gpaw.new.density import Density
from gpaw.setup import Setups
from gpaw.typing import ArrayND, Self


class BaseMixer:
    def __init__(self,
                 metric: BaseMetric,
                 desc: DomainType,
                 atomdist: AtomDistribution,
                 setups: Setups,
                 relpos_ac: ArrayND,
                 ncomponents: int,
                 world: MPIComm,
                 noncol: bool | None = None,
                 xp=np):
        """Base class for density mixers. Also operates as the
        not-mixing mixer.

        Parameters
        ----------
        metric:
            Metric object used to calculate inner products between densities.
        desc:
            Domain descriptor for the density (e.g., UniformGrid).
        atomdist:
            Distribution of atoms across MPI ranks.
        setups:
            Collection of PAW setups.
        relpos_ac:
            Positions of atoms relative to the unit cell.
        ncomponents:
            Number of density components (1 for non-polarized, 2 for polarized,
            4 for non-collinear).
        world:
            MPI communicator for synchronization across k-points/processes.
        xp:
            Array namespace (numpy or cupy).
        """
        self.metric = metric
        self.desc = desc
        self.ncomponents = ncomponents
        if noncol is None:
            noncol = ncomponents == 4
        self.noncol = noncol
        self.xp = xp
        self.setups = setups
        self.world = world  # For syncing across kpts
        self.atom_layout = AtomArraysLayout(
            [(setup.ni, setup.ni) for setup in setups],
            atomdist=atomdist, dtype=complex if self.noncol else float,
            xp=xp)
        self.histories: list[DensityHistory] = []
        self.ghat_aLr = setups.create_compensation_charges(desc,
                                                           relpos_ac,
                                                           atomdist,
                                                           xp=self.xp)
        self._comp_charge_plan = None
        self._initialize_history_()

    def _initialize_history_(self):
        self.density_history = DensityHistory(
            nmaxold=1,
            ncomponents=self.ncomponents,
            desc=self.desc,
            xp=self.xp)
        self.histories = [self.density_history]

    def mix(self, density: Density) -> float:
        nt_sX = density.nt_sR
        D_asii = density.D_asii

        if self.ncomponents == 2:
            # Don't mix each channel,
            # mix total and magnetization instead (for metric reasons)
            nt2_sX = nt_sX.copy()
            D2_asii = D_asii.copy()
            nt2_sX.data[0] = nt_sX.data[0] + nt_sX.data[1]
            D2_asii.data[0] = D_asii.data[0] + D_asii.data[1]
            nt2_sX.data[1] = nt_sX.data[0] - nt_sX.data[1]
            D2_asii.data[1] = D_asii.data[0] - D_asii.data[1]
        else:
            nt2_sX = nt_sX
            D2_asii = D_asii

        dnt = self._mix(nt2_sX, D2_asii, density)

        if self.ncomponents == 2:
            nt_sX.data[0] = 0.5 * (nt2_sX.data[0] + nt2_sX.data[1])
            nt_sX.data[1] = 0.5 * (nt2_sX.data[0] - nt2_sX.data[1])
            D_asii.data[0] = 0.5 * (D2_asii.data[0] + D2_asii.data[1])
            D_asii.data[1] = 0.5 * (D2_asii.data[0] - D2_asii.data[1])

        return dnt

    def _mix(self, nt_sX: XArray, D_asii: AtomArrays,
             density: Density) -> float:
        ntc_sX = self.add_compensation_charge(nt_sX, D_asii, density,
                                              add_delta0=True)
        if self.density_history.nold == 0:
            self.density_history.add(ntc_sX)
            return np.inf

        Rc_sX = self.calculate_residual(ntc_sX, self.density_history[-1],
                                        self.density_history[-1])
        dNt = self.calculate_charge_sloshing(Rc_sX)
        self.density_history.add(ntc_sX)
        return dNt

    def calculate_charge_sloshing(self, res_sX: XArray) -> float:
        if self.xp is np:
            local_sum = 0.0
            if res_sX.data.ndim >= 2:
                for arr in res_sX.data:
                    for plane in arr:
                        local_sum += float(np.abs(plane).sum())
            else:
                local_sum = float(np.abs(res_sX.data).sum())
            return float(self.desc.comm.sum_scalar(local_sum)) * self.desc.dv
        local_sum = float(self.xp.abs(res_sX.data).sum().get())
        return float(self.desc.comm.sum_scalar(local_sum)) * self.desc.dv

    def calculate_residual(self, ntc_sX: XArray, prev_sX: XArray,
                           res_sX: XArray) -> XArray:
        assert ntc_sX.data is not res_sX.data
        # We do density history first, in case res_sX is the same as
        # self.density_history[-1].
        res_sX.data[:] = -prev_sX.data
        res_sX.data += ntc_sX.data
        return res_sX

    def calculate_paw_residual(self,
                               D_asii: ArrayND,
                               prev_asii: ArrayND,
                               res_asii: ArrayND) -> ArrayND:
        assert D_asii is not res_asii
        res_asii[:] = -prev_asii
        res_asii += D_asii
        return res_asii

    def _get_comp_charge_plan(self, D_layout: AtomArraysLayout,
                              density: Density):
        delta_aiiL = density.delta_aiiL
        delta0_a = density.delta0_a
        key = (
            id(self.atom_layout),
            id(D_layout),
            tuple(id(d) for d in delta_aiiL),
            id(delta0_a),
            len(delta0_a),
        )
        cached = self._comp_charge_plan
        if cached is not None and cached[0] == key:
            return cached[1]

        xp = self.xp
        ccc_layout = AtomArraysLayout(
            [delta_iiL.shape[2] for delta_iiL in delta_aiiL],
            atomdist=self.atom_layout.atomdist,
            xp=xp)

        # Group local atoms sharing the same PAW setup delta_iiL tensor so
        # each group runs a single batched FP64 matrix multiplication instead
        # of per-atom einsum calls.
        d_ranges = {a: (I1, I2) for a, I1, I2 in D_layout.myindices}
        grouped: dict[int, list[tuple[int, int, int, int, int]]] = {}
        delta0_np = np.zeros(ccc_layout.mysize, dtype=float)
        for a, L1, L2 in ccc_layout.myindices:
            I1, I2 = d_ranges[a]
            grouped.setdefault(id(delta_aiiL[a]), []).append(
                (a, I1, I2, L1, L2))
            if L2 > L1:
                delta0_np[L1] = float(delta0_a[a])

        groups = []
        for entries in grouped.values():
            a0 = entries[0][0]
            delta_iiL = delta_aiiL[a0]
            ni2 = int(delta_iiL.shape[0] * delta_iiL.shape[1])
            nL = int(delta_iiL.shape[2])
            delta_2d = xp.ascontiguousarray(
                xp.asarray(delta_iiL, dtype=float).reshape((ni2, nL)))
            n_a = len(entries)
            if n_a == 1:
                _, I1, I2, L1, L2 = entries[0]
                groups.append(('contig', I1, I2, L1, L2, 1, ni2, nL, delta_2d))
            else:
                # Check if entries form a single contiguous span in both arrays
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

        delta0_vec = xp.asarray(delta0_np)
        plan = (ccc_layout, groups, delta0_vec)
        self._comp_charge_plan = (key, plan)
        return plan

    def add_compensation_charge(self, n_sX: XArray,
                                D_asii_data: AtomArrays | ArrayND,
                                density: Density,
                                out: XArray | None = None,
                                add_delta0: bool = False) -> XArray:
        # Prepare output array
        if out is None:
            out = n_sX.copy()
        else:
            out.data[:] = n_sX.data

        if GPAW_NO_C_EXTENSION:
            # We can't compensate...
            # Hopefully one day, we will be able to handle this.
            return out

        if not isinstance(D_asii_data, AtomArrays):
            D_asii = AtomArrays(layout=self.atom_layout,
                                dims=self.ncomponents,
                                data=D_asii_data)
        else:
            D_asii = D_asii_data

        ccc_layout, groups, delta0_vec = self._get_comp_charge_plan(
            D_asii.layout, density)
        ccc_asL = ccc_layout.empty(self.ncomponents)

        ncomp = self.ncomponents
        if groups:
            D_data = D_asii.data
            if np.issubdtype(D_data.dtype, np.complexfloating):
                D_r = D_data.real
                D_real = self.xp.ascontiguousarray(
                    D_r if D_r.dtype == float else D_r.astype(float))
            else:
                D_real = D_data
            Q_data = ccc_asL.data
            for mode, a1, a2, L1, L2, n_a, ni2, nL, delta_2d in groups:
                if mode == 'contig':
                    D_blk = self.xp.ascontiguousarray(
                        D_real[:, a1:a2]).reshape((ncomp * n_a, ni2))
                    Q_data[:, L1:L2] = (D_blk @ delta_2d).reshape(
                        (ncomp, n_a * nL))
                else:
                    D_blk = self.xp.ascontiguousarray(
                        D_real[:, a1]).reshape((ncomp * n_a, ni2))
                    Q_data[:, a2] = (D_blk @ delta_2d).reshape(
                        (ncomp, n_a * nL))
            if add_delta0 and Q_data.shape[1] > 0:
                Q_data[0] += delta0_vec

        # Add compensation charge to output
        self.ghat_aLr.add_to(out, ccc_asL)
        return out

    def move(self, relpos_ac: ArrayND, atomdist: AtomDistribution):
        self.relpos_ac = relpos_ac
        self.atomdist = atomdist
        self.atom_layout = AtomArraysLayout(
            [(setup.ni, setup.ni) for setup in self.setups],
            atomdist=atomdist,
            dtype=complex if self.noncol else float,
            xp=self.xp)
        self.histories = []
        self.ghat_aLr = self.setups.create_compensation_charges(
            self.desc,
            relpos_ac,
            atomdist,
            xp=self.xp)
        self._comp_charge_plan = None
        self._initialize_history_()

    def reset(self):
        for hist in self.histories:
            hist.reset()

    def __str__(self):
        lines = ['density mixing:',
                 'No mixer',
                 '']
        return '\n  '.join(lines)


class DensityHistory:
    def __init__(self,
                 nmaxold: int,
                 ncomponents: int,
                 desc: DomainType,
                 atom_layout: AtomArraysLayout | None = None,
                 xp=np):
        self.nmaxold = nmaxold
        self.ncomponents = ncomponents
        self.desc = desc
        self.atom_layout = atom_layout
        self.xp = xp
        self._n_hsX = desc.zeros((nmaxold, ncomponents), xp=xp)
        self._D_hasii = atom_layout.zeros((nmaxold, ncomponents)) \
            if atom_layout is not None else None
        self.current_indicies: list[int] = []

    def add_density(self, density: Density) -> None:
        self.add(density.nt_sR, density.D_asii)

    def add(self, n_sX: XArray,
            D_asii: AtomArrays | None = None) -> None:
        if self.nold == self.nmaxold:
            self.delete_oldest()

        self._n_hsX.data[self.next_index] = n_sX.data
        if self._D_hasii is not None:
            assert D_asii is not None
            self._D_hasii.data[self.next_index] = D_asii.data

        self.current_indicies.append(self.next_index)

    def delete_oldest(self) -> None:
        self.current_indicies.pop(0)

    def next(self) -> XArray | tuple[XArray, AtomArrays]:
        if self.nold == self.nmaxold:
            self.delete_oldest()

        if self._D_hasii is not None:
            ret = (self._n_hsX[self.next_index],
                   self._D_hasii.data[self.next_index])
        else:
            ret = self._n_hsX[self.next_index]

        self.current_indicies.append(self.next_index)
        return ret

    @property
    def nold(self) -> int:
        return len(self.current_indicies)

    @property
    def next_index(self) -> int:
        for i in range(self.nmaxold):
            if i not in self.current_indicies:
                return i
        raise ValueError('No available index')

    def reset(self):
        self.current_indicies = []

    def dotprod(self, other: Self | XArray) -> ArrayND:
        if isinstance(other, DensityHistory):
            H_hh = self._n_hsX.matrix_elements(other._n_hsX,
                                               symmetric=False)
            out = H_hh.data[self.current_indicies, :][
                :, other.current_indicies]
        else:
            assert len(other.dims) > 1
            out = self._n_hsX.matrix_elements(other).data[
                self.current_indicies, 0]
        return out

    def to_multisecant(self, out: XArray | None = None) -> XArray:
        if out is None:
            out = self.desc.empty((self.nold - 1, self.ncomponents),
                                  xp=self.xp)
        else:
            assert out.dims == (self.nold - 1, self.ncomponents)
        out.data[:] = self._n_hsX[self.current_indicies[:-1]].data
        out.data -= self._n_hsX[self.current_indicies[-1]].data
        return out

    def __getitem__(self, index: int) -> tuple[XArray, AtomArrays] | XArray:
        index = self.current_indicies[index]

        if self._D_hasii is not None:
            return self._n_hsX[index], self._D_hasii.data[index]
        else:
            return self._n_hsX[index]
