from __future__ import annotations

import numpy as np
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.external import ExternalPotential
from gpaw.lfc import BasisFunctions
from gpaw.new.fd.pot_calc import FDPotentialCalculator
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.typing import Array3D
from gpaw.utilities import unpack_hermitian


class HamiltonianMatrixCalculator:
    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        raise NotImplementedError


class CollinearHamiltonianMatrixCalculator(HamiltonianMatrixCalculator):
    def __init__(self,
                 V_sxMM: list[np.ndarray],
                 dH_asii: AtomArrays,
                 basis: BasisFunctions,
                 include_kinetic: bool = True):
        self.V_sxMM = V_sxMM
        self.dH_asii = dH_asii
        self.basis = basis
        self.include_kinetic = include_kinetic
        self._V_rest_cache: dict[
            int, tuple[Array3D, tuple[np.ndarray, Array3D]]] = {}

    def _get_V_rest(self, V_xMM: Array3D):
        key = id(V_xMM)
        cached = self._V_rest_cache.get(key)
        if cached is not None and cached[0] is V_xMM:
            return cached[1]

        sdisp_rest = self.basis.sdisp_xc[1:]
        V_rest = V_xMM[1:]
        if len(sdisp_rest) == 0 or V_rest.size == 0:
            result = (sdisp_rest[:0], V_rest[:0].reshape(0, 0))
            self._V_rest_cache[key] = (V_xMM, result)
            return result

        if isinstance(V_rest, np.ndarray):
            nz = np.any(V_rest != 0.0, axis=(1, 2))
            n_nz = int(nz.sum())
            if n_nz == 0:
                result = (sdisp_rest[:0], V_rest[:0].reshape(0, 0))
            elif n_nz == len(sdisp_rest):
                result = (sdisp_rest, V_rest.reshape(n_nz, -1))
            else:
                result = (sdisp_rest[nz],
                          np.ascontiguousarray(V_rest[nz]).reshape(n_nz, -1))
        else:
            result = (sdisp_rest, V_rest.reshape(len(sdisp_rest), -1))
        self._V_rest_cache[key] = (V_xMM, result)
        return result

    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        if self.include_kinetic:
            return self._calculate_matrix_with_kinetic(wfs)
        return self._calculate_matrix_without_kinetic(wfs)

    def _calculate_potential_matrix(self,
                                    wfs: LCAOWaveFunctions,
                                    V_xMM: Array3D) -> Matrix:
        data = V_xMM[0]
        myM, M = data.shape
        if np.issubdtype(wfs.dtype, np.complexfloating):
            V_MM = Matrix(M, M, dtype=complex, dist=(wfs.band_comm, -1, 1),
                          xp=wfs.xp)
            sdisp_xc, V_xN = self._get_V_rest(V_xMM)
            if len(sdisp_xc) > 0 and myM > 0 and M > 0:
                phase_x = np.exp(-2j * np.pi * (sdisp_xc @ wfs.kpt_c))
                if V_MM.xp is np:
                    P_2x = np.empty((2, len(phase_x)), dtype=float)
                    P_2x[0] = 2.0 * phase_x.real
                    P_2x[1] = 2.0 * phase_x.imag
                    res_2N = (P_2x @ V_xN).reshape(2, myM, M)
                    np.add(data, res_2N[0], out=V_MM.data.real)
                    V_MM.data.imag[:] = res_2N[1]
                else:
                    xp = V_MM.xp
                    V_MM.data[:] = xp.asarray(data)
                    res_N = xp.asarray(2.0 * phase_x) @ xp.asarray(V_xN)
                    V_MM.data += res_N.reshape(myM, M)
            else:
                V_MM.data.real[:] = V_MM.xp.asarray(data)
                V_MM.data.imag[:] = 0.0
            return V_MM
        return Matrix(M, M, data=data, dist=(wfs.band_comm, -1, 1), xp=wfs.xp)

    def _calculate_matrix_without_kinetic(self,
                                          wfs: LCAOWaveFunctions,
                                          V_xMM: Array3D = None,
                                          dH_aii: AtomArrays | None = None
                                          ) -> Matrix:
        if V_xMM is None:
            V_xMM = self.V_sxMM[wfs.spin]

        if dH_aii is None:
            dH_aii = self.dH_asii[:, wfs.spin]

        V_MM = self._calculate_potential_matrix(wfs, V_xMM)

        block_diag_product(wfs.P_aMi, dH_aii, V_MM)

        return V_MM

    def _calculate_matrix_with_kinetic(self,
                                       wfs: LCAOWaveFunctions) -> Matrix:
        H_MM = self._calculate_matrix_without_kinetic(wfs)
        H_MM.data += wfs.T_MM.data

        wfs.domain_comm.sum(H_MM.data, 0)

        if wfs.domain_comm.rank == 0:
            if np.issubdtype(wfs.dtype, np.complexfloating):
                H_MM.add_hermitian_conjugate(scale=0.5)
            else:
                H_MM.tril2full()
        return H_MM


class NonCollinearHamiltonianMatrixCalculator(HamiltonianMatrixCalculator):
    def __init__(self, matcalc: CollinearHamiltonianMatrixCalculator):
        self.matcalc = matcalc

    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        V_sMM = [
            self.matcalc._calculate_matrix_without_kinetic(
                wfs, V_xMM, self.matcalc.dH_asii[:, s])
            for s, V_xMM in enumerate(self.matcalc.V_sxMM)]

        V_sMM[0] += wfs.T_MM

        # assert wfs.domain_comm.size == 1
        assert wfs.band_comm.size == 1

        for V_MM in V_sMM:
            wfs.domain_comm.sum(V_MM.data, 0)

            if wfs.domain_comm.rank == 0:
                if np.issubdtype(wfs.dtype, np.complexfloating):
                    V_MM.add_hermitian_conjugate(scale=0.5)
                else:
                    V_MM.tril2full()

        _, M = V_MM.shape
        v_MM, x_MM, y_MM, z_MM = (V_MM.data for V_MM in V_sMM)
        H_sMsM = Matrix(2 * M, 2 * M, dtype=complex, dist=(wfs.band_comm,))
        H_sMsM.data[:M, :M] = v_MM + z_MM
        H_sMsM.data[:M, M:] = x_MM + 1j * y_MM
        H_sMsM.data[M:, :M] = x_MM - 1j * y_MM
        H_sMsM.data[M:, M:] = v_MM - z_MM
        return H_sMsM


class LCAOHamiltonian(Hamiltonian):
    def __init__(self,
                 basis: BasisFunctions):
        self.basis = basis

    def create_hamiltonian_matrix_calculator(self,
                                             potential
                                             ) -> HamiltonianMatrixCalculator:
        V_sxMM = [self.basis.calculate_potential_matrices(vt_R.data)
                  for vt_R in potential.vt_sR]

        dH_asii = potential.dH_asii
        matcalc = CollinearHamiltonianMatrixCalculator(V_sxMM, dH_asii,
                                                       self.basis,
                                                       include_kinetic=True)
        if len(V_sxMM) < 4:
            return matcalc

        return NonCollinearHamiltonianMatrixCalculator(matcalc)


class LCAOKickHamiltonian(LCAOHamiltonian):

    def __init__(self,
                 basis: BasisFunctions,
                 ibzwfs: LCAOIBZWaveFunctions,
                 ext: ExternalPotential,
                 pot_calc: FDPotentialCalculator):
        """ Factory class for creating a Hamiltonian-like object
        representing a potential kick """
        super().__init__(basis=basis)

        vext_r = pot_calc.vbar_r.new()
        finegd = vext_r.desc._gd

        vext_r.data = ext.get_potential(finegd)
        vext_R = pot_calc.restrict(vext_r)

        self.nspins = ibzwfs.nspins

        V_MM = self.basis.calculate_potential_matrices(vext_R.data)

        W_aL = pot_calc.ghat_aLr.integrate(vext_r)

        assert ibzwfs.ibz.bz.gamma_only

        self.V_sxMM = [V_MM for s in range(self.nspins)]

        setup_a = ibzwfs._wfs_u[0].setups
        self.dH_asii = AtomArraysLayout(
            [(setup.ni, setup.ni) for setup in setup_a],
            atomdist=W_aL.layout.atomdist).empty(self.nspins)
        for a, W_L in W_aL.items():
            dH_ii = unpack_hermitian(setup_a[a].Delta_pL @ W_L)
            self.dH_asii[a][:] = dH_ii

    def create_hamiltonian_matrix_calculator(self,
                                             potential
                                             ) -> HamiltonianMatrixCalculator:
        # The supplied potential is ignored.
        # We are kicking with the potential stored by the init
        return CollinearHamiltonianMatrixCalculator(self.V_sxMM, self.dH_asii,
                                                    self.basis,
                                                    include_kinetic=False)
