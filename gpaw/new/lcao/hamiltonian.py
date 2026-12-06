from __future__ import annotations

import numpy as np
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   block_diag_product)
from gpaw.core.matrix import Matrix
from gpaw.external import ExternalPotential
from gpaw.gpu import as_np, cupy_is_fake
from gpaw.lfc import BasisFunctions
from gpaw.new.fd.pot_calc import FDPotentialCalculator
from gpaw.new.hamiltonian import Hamiltonian
from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions
from gpaw.new.lcao.wave_functions import (
    LCAOWaveFunctions, _pack_tril, _unpack_tril)
from gpaw.typing import Array3D
from gpaw.utilities import unpack_hermitian


class HamiltonianMatrixCalculator:
    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        raise NotImplementedError


_MAX_V_REST_CACHE_BYTES = 256 * 1024 * 1024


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
            int, tuple[Array3D, tuple[np.ndarray, Array3D | None], int]] = {}
        self._V_rest_nz_cache: dict[int, tuple[Array3D, np.ndarray]] = {}
        self._V_rest_cache_bytes = 0

    def _get_V_rest(self, V_xMM: Array3D):
        key = id(V_xMM)
        cached = self._V_rest_cache.get(key)
        if cached is not None and cached[0] is V_xMM:
            return cached[1]

        sdisp_rest = self.basis.sdisp_xc[1:]
        V_rest = V_xMM[1:]
        if len(sdisp_rest) == 0 or V_rest.size == 0:
            result = (sdisp_rest[:0], V_rest[:0].reshape((0, 0)))
            self._V_rest_cache[key] = (V_xMM, result, 0)
            return result

        cached_bytes = 0
        nz_idx_stream = None
        if isinstance(V_rest, np.ndarray):
            nz = np.any(V_rest != 0.0, axis=(1, 2))
            n_nz = int(nz.sum())
            if n_nz == 0:
                result = (sdisp_rest[:0], V_rest[:0].reshape(0, 0))
            elif n_nz == len(sdisp_rest):
                result = (sdisp_rest, V_rest.reshape(n_nz, -1))
            else:
                nz_idx = np.flatnonzero(nz)
                copy_bytes = (n_nz * V_rest.shape[1] * V_rest.shape[2]
                              * V_rest.itemsize)
                if copy_bytes <= _MAX_V_REST_CACHE_BYTES:
                    V_nz = np.ascontiguousarray(V_rest[nz_idx]).reshape(
                        n_nz, -1)
                    cached_bytes = V_nz.nbytes
                    result = (sdisp_rest[nz_idx], V_nz)
                else:
                    # Stream over V_rest[nz_idx] without duplicating
                    # multi-GB matrices
                    nz_idx_stream = nz_idx
                    result = (sdisp_rest[nz_idx], None)
        else:
            xp = V_rest
            if cupy_is_fake:
                nz = np.any(V_rest._data != 0.0, axis=(1, 2))
            else:
                import cupy as _cp
                nz = as_np(_cp.any(V_rest != 0.0, axis=(1, 2)))
            n_nz = int(nz.sum())
            if n_nz == 0:
                result = (sdisp_rest[:0], V_rest[:0].reshape((0, 0)))
            elif n_nz == len(sdisp_rest):
                result = (sdisp_rest, V_rest.reshape((n_nz, -1)))
            else:
                nz_idx = np.flatnonzero(nz)
                copy_bytes = (n_nz * V_rest.shape[1] * V_rest.shape[2]
                              * V_rest.itemsize)
                if copy_bytes <= _MAX_V_REST_CACHE_BYTES:
                    if cupy_is_fake:
                        V_nz = type(xp)(
                            np.ascontiguousarray(
                                V_rest._data[nz_idx]).reshape(n_nz, -1))
                    else:
                        import cupy as _cp
                        V_nz = _cp.ascontiguousarray(
                            V_rest[_cp.asarray(nz_idx)]).reshape((n_nz, -1))
                    cached_bytes = int(V_nz.nbytes)
                    result = (sdisp_rest[nz_idx], V_nz)
                else:
                    nz_idx_stream = nz_idx
                    result = (sdisp_rest[nz_idx], None)

        while self._V_rest_cache and (
                self._V_rest_cache_bytes + cached_bytes
                > _MAX_V_REST_CACHE_BYTES):
            old_key, (_, _, old_bytes) = self._V_rest_cache.popitem()
            self._V_rest_nz_cache.pop(old_key, None)
            self._V_rest_cache_bytes = max(
                0, self._V_rest_cache_bytes - old_bytes)

        self._V_rest_cache[key] = (V_xMM, result, cached_bytes)
        self._V_rest_cache_bytes += cached_bytes
        if nz_idx_stream is not None:
            self._V_rest_nz_cache[key] = (V_xMM, nz_idx_stream)
        else:
            self._V_rest_nz_cache.pop(key, None)
        return result

    def _sum_and_symmetrize_H(self, wfs: LCAOWaveFunctions, H_MM: Matrix):
        if (wfs.domain_comm.size > 1 and wfs.xp is np and
                H_MM.dtype == np.float64 and
                H_MM.data.shape[0] == H_MM.data.shape[1] and
                H_MM.data.shape[0] >= 64 and
                H_MM.data.flags.c_contiguous):
            M = H_MM.data.shape[0]
            ap = _pack_tril(H_MM.data)
            wfs.domain_comm.sum(ap, 0)
            if wfs.domain_comm.rank == 0:
                H_MM.data[:] = _unpack_tril(M, ap)
                H_MM.tril2full()
            return H_MM
        wfs.domain_comm.sum(H_MM.data, 0)
        if wfs.domain_comm.rank == 0:
            if np.issubdtype(wfs.dtype, np.complexfloating):
                H_MM.add_hermitian_conjugate(scale=0.5)
            else:
                H_MM.tril2full()
        return H_MM

    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        if self.include_kinetic:
            return self._calculate_matrix_with_kinetic(wfs)
        H_MM = self._calculate_matrix_without_kinetic(wfs)
        return self._sum_and_symmetrize_H(wfs, H_MM)

    def _calculate_potential_matrix(self,
                                    wfs: LCAOWaveFunctions,
                                    V_xMM: Array3D) -> Matrix:
        if hasattr(V_xMM, 'accumulate_kpt'):
            myM, M = V_xMM.Mloc, V_xMM.Mmax
            if np.issubdtype(wfs.dtype, np.complexfloating):
                V_MM = Matrix(M, M, dtype=complex,
                              dist=(wfs.band_comm, -1, 1), xp=wfs.xp)
                V_xMM.accumulate_kpt(wfs.kpt_c, V_MM.data)
                return V_MM
            return Matrix(M, M, data=wfs.xp.asarray(V_xMM.V_0).copy(),
                          dist=(wfs.band_comm, -1, 1), xp=wfs.xp)

        data = V_xMM[0]
        myM, M = data.shape
        if np.issubdtype(wfs.dtype, np.complexfloating):
            V_MM = Matrix(M, M, dtype=complex, dist=(wfs.band_comm, -1, 1),
                          xp=wfs.xp)
            sdisp_xc, V_xN = self._get_V_rest(V_xMM)
            if len(sdisp_xc) > 0 and myM > 0 and M > 0:
                phase_x = np.exp(-2j * np.pi * (sdisp_xc @ wfs.kpt_c))
                if V_xN is None:
                    nz_entry = self._V_rest_nz_cache.get(id(V_xMM))
                    if nz_entry is not None and nz_entry[0] is V_xMM:
                        nz_idx = nz_entry[1]
                    else:
                        nz_idx = np.flatnonzero(
                            np.any(as_np(V_xMM[1:]) != 0.0, axis=(1, 2)))
                if V_MM.xp is np:
                    if V_xN is not None:
                        P_2x = np.empty((2, len(phase_x)), dtype=float)
                        P_2x[0] = 2.0 * phase_x.real
                        P_2x[1] = 2.0 * phase_x.imag
                        res_2N = (P_2x @ V_xN).reshape(2, myM, M)
                        np.add(data, res_2N[0], out=V_MM.data.real)
                        V_MM.data.imag[:] = res_2N[1]
                    else:
                        V_MM.data.real[:] = data
                        V_MM.data.imag[:] = 0.0
                        V_rest = V_xMM[1:]
                        row_bytes = max(1, myM * M * V_rest.itemsize)
                        chunk_x = max(1, (32 * 1024 * 1024) // row_bytes)
                        for i0 in range(0, len(nz_idx), chunk_x):
                            sl = slice(i0, min(i0 + chunk_x, len(nz_idx)))
                            idx_c = nz_idx[sl]
                            ph_c = phase_x[sl]
                            P_2c = np.empty((2, len(idx_c)), dtype=float)
                            P_2c[0] = 2.0 * ph_c.real
                            P_2c[1] = 2.0 * ph_c.imag
                            V_cN = np.ascontiguousarray(V_rest[idx_c]).reshape(
                                len(idx_c), -1)
                            res_2N = (P_2c @ V_cN).reshape(2, myM, M)
                            V_MM.data.real += res_2N[0]
                            V_MM.data.imag += res_2N[1]
                else:
                    xp = V_MM.xp
                    data_xp = xp.asarray(data)
                    if V_xN is not None:
                        P_2x = np.empty((2, len(phase_x)), dtype=float)
                        P_2x[0] = 2.0 * phase_x.real
                        P_2x[1] = 2.0 * phase_x.imag
                        res_2N = (xp.asarray(P_2x) @ xp.asarray(V_xN)).reshape(
                            (2, myM, M))
                        V_MM.data.real[:] = data_xp + res_2N[0]
                        V_MM.data.imag[:] = res_2N[1]
                    else:
                        V_MM.data.real[:] = data_xp
                        V_MM.data.imag[:] = 0.0
                        V_rest = V_xMM[1:]
                        row_bytes = max(1, myM * M * V_rest.itemsize)
                        chunk_x = max(1, (32 * 1024 * 1024) // row_bytes)
                        for i0 in range(0, len(nz_idx), chunk_x):
                            sl = slice(i0, min(i0 + chunk_x, len(nz_idx)))
                            idx_c = nz_idx[sl]
                            ph_c = phase_x[sl]
                            P_2c = np.empty((2, len(idx_c)), dtype=float)
                            P_2c[0] = 2.0 * ph_c.real
                            P_2c[1] = 2.0 * ph_c.imag
                            if cupy_is_fake:
                                V_cN = xp.asarray(
                                    np.ascontiguousarray(
                                        V_rest._data[idx_c]).reshape(
                                            len(idx_c), -1))
                            else:
                                V_cN = xp.ascontiguousarray(
                                    V_rest[xp.asarray(idx_c)]).reshape(
                                        len(idx_c), -1)
                            res_2N = (xp.asarray(P_2c) @ V_cN).reshape(
                                (2, myM, M))
                            V_MM.data.real += res_2N[0]
                            V_MM.data.imag += res_2N[1]
            else:
                V_MM.data.real[:] = V_MM.xp.asarray(data)
                V_MM.data.imag[:] = 0.0
            return V_MM
        return Matrix(M, M, data=wfs.xp.asarray(data).copy(),
                      dist=(wfs.band_comm, -1, 1), xp=wfs.xp)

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
        return self._sum_and_symmetrize_H(wfs, H_MM)


class NonCollinearHamiltonianMatrixCalculator(HamiltonianMatrixCalculator):
    def __init__(self, matcalc: CollinearHamiltonianMatrixCalculator):
        self.matcalc = matcalc

    def calculate_matrix(self,
                         wfs: LCAOWaveFunctions) -> Matrix:
        V_sMM = [
            self.matcalc._calculate_matrix_without_kinetic(
                wfs, V_xMM, self.matcalc.dH_asii[:, s])
            for s, V_xMM in enumerate(self.matcalc.V_sxMM)]

        V_sMM[0].data += wfs.T_MM.data

        if wfs.domain_comm.size > 1:
            # Pack all 4 Pauli matrices into one contiguous buffer so
            # domain_comm.sum executes a single MPI reduction instead of 4.
            xp = wfs.xp
            shape = V_sMM[0].data.shape
            V_4MM = xp.empty((4,) + shape, dtype=V_sMM[0].data.dtype)
            for s, V_MM in enumerate(V_sMM):
                V_4MM[s] = V_MM.data
            wfs.domain_comm.sum(V_4MM, 0)
            if wfs.domain_comm.rank == 0:
                is_cplx = np.issubdtype(wfs.dtype, np.complexfloating)
                for s, V_MM in enumerate(V_sMM):
                    V_MM.data[:] = V_4MM[s]
                    if is_cplx:
                        V_MM.add_hermitian_conjugate(scale=0.5)
                    else:
                        V_MM.tril2full()
        else:
            is_cplx = np.issubdtype(wfs.dtype, np.complexfloating)
            for V_MM in V_sMM:
                if is_cplx:
                    V_MM.add_hermitian_conjugate(scale=0.5)
                else:
                    V_MM.tril2full()

        _, M = V_sMM[0].shape
        if wfs.band_comm.size == 1:
            H_sMsM = Matrix(2 * M, 2 * M, dtype=complex,
                            dist=(wfs.band_comm,), xp=wfs.xp)
            if wfs.domain_comm.rank == 0:
                v_MM, x_MM, y_MM, z_MM = (V_MM.data for V_MM in V_sMM)
                H_sMsM.data[:M, :M] = v_MM + z_MM
                H_sMsM.data[:M, M:] = x_MM - 1j * y_MM
                H_sMsM.data[M:, :M] = x_MM + 1j * y_MM
                H_sMsM.data[M:, M:] = v_MM - z_MM
            return H_sMsM

        H_sMsM = Matrix(2 * M, 2 * M, dtype=complex,
                        dist=(wfs.band_comm, wfs.band_comm.size, 1),
                        xp=wfs.xp)
        if wfs.domain_comm.rank != 0:
            return H_sMsM

        v_MM, x_MM, y_MM, z_MM = (
            V_MM.gather(broadcast=True).data for V_MM in V_sMM)
        r1, r2 = H_sMsM.dist.my_row_range()
        if r1 < M and r2 > 0:
            a1 = max(r1, 0)
            a2 = min(r2, M)
            H_sMsM.data[a1 - r1:a2 - r1, :M] = v_MM[a1:a2] + z_MM[a1:a2]
            H_sMsM.data[a1 - r1:a2 - r1, M:] = x_MM[a1:a2] - 1j * y_MM[a1:a2]
        if r2 > M:
            b1 = max(r1, M)
            b2 = min(r2, 2 * M)
            H_sMsM.data[b1 - r1:b2 - r1, :M] = (
                x_MM[b1 - M:b2 - M] + 1j * y_MM[b1 - M:b2 - M])
            H_sMsM.data[b1 - r1:b2 - r1, M:] = (
                v_MM[b1 - M:b2 - M] - z_MM[b1 - M:b2 - M])
        return H_sMsM


class LCAOHamiltonian(Hamiltonian):
    def __init__(self,
                 basis: BasisFunctions):
        self.basis = basis

    def create_hamiltonian_matrix_calculator(self,
                                             potential,
                                             *,
                                             kpt_comm=None
                                             ) -> HamiltonianMatrixCalculator:
        if (len(potential.vt_sR) > 1 and
                hasattr(self.basis, 'calculate_potential_matrices_multi')):
            V_sxMM = self.basis.calculate_potential_matrices_multi(
                [vt_R.data for vt_R in potential.vt_sR],
                allow_sparse=True,
                kpt_comm=kpt_comm)
        else:
            V_sxMM = [self.basis.calculate_potential_matrices(
                vt_R.data, allow_sparse=True, kpt_comm=kpt_comm)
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

        V_MM = self.basis.calculate_potential_matrices(vext_R.data,
                                                       allow_sparse=True)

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
                                             potential,
                                             *,
                                             kpt_comm=None
                                             ) -> HamiltonianMatrixCalculator:
        # The supplied potential is ignored.
        # We are kicking with the potential stored by the init
        return CollinearHamiltonianMatrixCalculator(self.V_sxMM, self.dH_asii,
                                                    self.basis,
                                                    include_kinetic=False)
