import numpy as np

from gpaw.core.matrix import MatrixWithNoData
from gpaw.gpu import as_np, cupy_is_fake, gpu_gemm
from gpaw.mpi import serial_comm
from gpaw.new.density import Density
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.utilities.blas import mmm


class LCAOIBZWaveFunctions(IBZWaveFunctions):
    def has_wave_functions(self):
        return not isinstance(self._wfs_u[0].C_nM, MatrixWithNoData)

    def move(self, relpos_ac, atomdist):
        from gpaw.new.lcao.builder import tci_helper

        super().move(relpos_ac, atomdist)

        for wfs in self:
            basis = wfs.basis
            setups = wfs.setups
            break
        basis.set_positions(relpos_ac)
        myM = (basis.Mmax + self.band_comm.size - 1) // self.band_comm.size
        basis.set_matrix_distribution(
            min(self.band_comm.rank * myM, basis.Mmax),
            min((self.band_comm.rank + 1) * myM, basis.Mmax))

        S_qMM, T_qMM, P_qaMi, tciexpansions, tci_derivatives = tci_helper(
            basis, self.ibz, self.domain_comm, self.band_comm, self.kpt_comm,
            relpos_ac, atomdist,
            self.grid, self.dtype, setups, self.xp,
            nspins=self.nspins,
            tciexpansions=getattr(self, 'tciexpansions', None))
        self.tciexpansions = tciexpansions
        self._sdisp_phase_cache = None

        for wfs in self:
            wfs.tci_derivatives = tci_derivatives
            wfs.S_MM = S_qMM[wfs.q]
            wfs.T_MM = T_qMM[wfs.q]
            wfs.P_aMi = P_qaMi[wfs.q]

    def calculate_density(self, nt_sR, D_asii) -> None:
        """Compute density, batching Bloch k-points via construct_density_x."""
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

        if getattr(self, 'qspiral_v', None) is not None:
            super().calculate_density(nt_sR, D_asii)
            return

        wfs_list = list(self)
        if self.kpt_comm.size > 1:
            all_have_wfs = (
                self.kpt_comm.min_scalar(int(len(wfs_list) > 0)) == 1)
        else:
            all_have_wfs = bool(wfs_list)

        if not wfs_list:
            nt_sR.data[:] = 0.0
            D_asii.data[:] = 0.0
            self.kpt_comm.sum(nt_sR.data)
            self.kpt_comm.sum(D_asii.data)
            self.band_comm.sum(nt_sR.data)
            self.band_comm.sum(D_asii.data)
            return

        is_nc = self.ncomponents == 4
        basis = wfs_list[0].basis
        if (not is_nc and
                getattr(basis, 'gamma', True) and
                getattr(basis, 'dtype', float) == float):
            super().calculate_density(nt_sR, D_asii)
            return
        if not (hasattr(basis, 'sdisp_xc') and
                hasattr(basis, 'construct_density_x')):
            super().calculate_density(nt_sR, D_asii)
            return
        if is_nc and not hasattr(wfs_list[0],
                                 'calculate_noncollinear_density_matrices'):
            super().calculate_density(nt_sR, D_asii)
            return

        import gpaw.lfc as lfc_mod

        nt_sR.data[:] = 0.0
        D_asii.data[:] = 0.0

        wfs_by_spin: dict[int, list] = {}
        for wfs in wfs_list:
            f_n = wfs.weight * wfs.spin_degeneracy * wfs.myocc_n
            wfs._add_to_atomic_density_matrices_occ(f_n, D_asii)
            wfs_by_spin.setdefault(wfs.spin, []).append(wfs)

        Mstart = basis.Mstart
        Mstop = basis.Mstop
        Mloc = Mstop - Mstart
        Mmax = basis.Mmax
        if Mmax <= 0:
            self.kpt_comm.sum(nt_sR.data)
            self.kpt_comm.sum(D_asii.data)
            self.band_comm.sum(nt_sR.data)
            self.band_comm.sum(D_asii.data)
            return
        if Mloc <= 0:
            # Band-distributed ranks with Mloc == 0 must still join
            # density-matrix collectives so populated ranks do not deadlock
            # and all bands contribute.
            if self.band_comm.size > 1:
                if is_nc:
                    for wfs in wfs_list:
                        wfs.calculate_noncollinear_density_matrices(
                            Mstart, Mstop)
                else:
                    for wfs in wfs_list:
                        wfs.calculate_density_matrix()
            self.kpt_comm.sum(nt_sR.data)
            self.kpt_comm.sum(D_asii.data)
            self.band_comm.sum(nt_sR.data)
            self.band_comm.sum(D_asii.data)
            return

        sdisp_xc = basis.sdisp_xc
        n_x = len(sdisp_xc)
        rest_bytes = max(0, n_x - 1) * Mloc * Mmax * 8
        has_sparse = (
            n_x > 1 and
            hasattr(basis, 'construct_density_x_sparse') and
            hasattr(basis.lfc, 'construct_density_x_sparse') and
            hasattr(basis.lfc, 'active_x_masks'))

        is_gpu = self.xp is not np
        use_gpu_x = (
            is_gpu and
            hasattr(basis, '_can_use_gpu_lfc_x') and
            basis._can_use_gpu_lfc_x())
        # Single-q complex folding only beats real displaced dgemm when
        # periodic image multiplicity is very large or sparse fallback is
        # unavailable for oversized dense buffers.
        use_single_q_dispatch = (
            not is_nc and not use_gpu_x and
            (n_x > 27 or
             (rest_bytes > lfc_mod._MAX_DENSE_VXMM_BYTES and not has_sparse)))
        needs_x_spin = (
            is_nc or
            (all_have_wfs and self.kpt_comm.size > 1) or
            any(len(sw) > 1 or not use_single_q_dispatch
                for sw in wfs_by_spin.values()))
        use_sparse = (
            not use_gpu_x and
            needs_x_spin and
            has_sparse and
            rest_bytes > lfc_mod._MAX_DENSE_VXMM_BYTES)

        ncomp = 4 if is_nc else self.nspins
        if use_sparse:
            row_map, col_map, row_slices_x, col_slices_x, sub_shapes = (
                basis._get_x_sparse_layout(reverse_x=True))
            sparse_total_elems = Mloc * Mmax + sum(
                nr * nc for nr, nc in sub_shapes[1:] if nr > 0 and nc > 0)
            payload_bytes = ncomp * sparse_total_elems * 8
        else:
            payload_bytes = ncomp * n_x * Mloc * Mmax * 8

        use_kpt_split = (
            all_have_wfs and
            not use_gpu_x and
            self.kpt_comm.size > 1 and
            hasattr(basis, '_can_kpt_split') and
            basis._can_kpt_split(self.kpt_comm, payload_bytes))
        if use_kpt_split:
            use_single_q_dispatch = False
        batch_offset = self.kpt_comm.rank if use_kpt_split else 0
        batch_stride = self.kpt_comm.size if use_kpt_split else 1

        grid_shape = nt_sR.data.shape[1:]
        N_elem = Mloc * Mmax
        row_bytes = max(1, N_elem * 8)
        chunk_x = max(1, (16 * 1024 * 1024) // row_bytes)

        # Cache Bloch displacement phases across SCF iterations & Pauli comps
        phase_cache = getattr(self, '_sdisp_phase_cache', None)
        sdisp_key = (id(sdisp_xc), int(n_x))
        if phase_cache is None or phase_cache[0] != sdisp_key:
            phase_cache = (sdisp_key, {}, {})
            self._sdisp_phase_cache = phase_cache
        phase_cpu_map, phase_gpu_map = phase_cache[1], phase_cache[2]

        def _get_phase_2x_cpu(kpt_c: np.ndarray) -> np.ndarray:
            kkey = (float(kpt_c[0]), float(kpt_c[1]), float(kpt_c[2]))
            P_2x = phase_cpu_map.get(kkey)
            if P_2x is None:
                phases_x = np.exp(2j * np.pi * (sdisp_xc[1:] @ kpt_c))
                P_2x = np.empty((n_x - 1, 2), dtype=float)
                P_2x[:, 0] = phases_x.real
                P_2x[:, 1] = -phases_x.imag
                phase_cpu_map[kkey] = P_2x
            return P_2x

        def _get_phase_2x_gpu(kpt_c: np.ndarray, dtype):
            kkey = (float(kpt_c[0]), float(kpt_c[1]), float(kpt_c[2]),
                    np.dtype(dtype))
            P_xp = phase_gpu_map.get(kkey)
            if P_xp is None:
                P_2x = _get_phase_2x_cpu(kpt_c)
                P_xp = self.xp.asarray(
                    P_2x if P_2x.dtype == dtype else P_2x.astype(dtype))
                phase_gpu_map[kkey] = P_xp
            return P_xp

        def _accum_dense_cpu(rho_MM: np.ndarray,
                             kpt_c: np.ndarray,
                             dst_xMM: np.ndarray) -> None:
            dst_xMM[0] += rho_MM.real
            if n_x <= 1:
                return
            P_2x = _get_phase_2x_cpu(kpt_c)
            dst_rest = dst_xMM[1:].reshape(n_x - 1, N_elem)
            if np.iscomplexobj(rho_MM):
                rho_c = np.ascontiguousarray(rho_MM, dtype=np.complex128)
                rho_view = rho_c.view(np.float64).reshape(N_elem, 2)
                mmm(1.0, P_2x, 'N', rho_view, 'T', 1.0, dst_rest)
            else:
                rho_1N = np.ascontiguousarray(
                    rho_MM, dtype=np.float64).reshape(1, N_elem)
                P_1 = np.ascontiguousarray(P_2x[:, :1])
                mmm(1.0, P_1, 'N', rho_1N, 'N', 1.0, dst_rest)

        def _accum_dense_panel_cpu(items: list[tuple[np.ndarray, np.ndarray]],
                                   dst_xMM: np.ndarray) -> None:
            """Accumulate a list of (rho_MM, kpt_c) into dst_xMM in place."""
            if not items:
                return
            if n_x <= 1 or len(items) == 1:
                for rho_MM, kpt_c in items:
                    _accum_dense_cpu(rho_MM, kpt_c, dst_xMM)
                return
            bytes_per_k = max(1, 2 * N_elem * 8)
            k_panel = min(8, len(items),
                          max(1, (16 * 1024 * 1024) // bytes_per_k))
            if k_panel <= 1:
                for rho_MM, kpt_c in items:
                    _accum_dense_cpu(rho_MM, kpt_c, dst_xMM)
                return
            dst_rest = dst_xMM[1:].reshape(n_x - 1, N_elem)
            P_buf = np.empty((n_x - 1, 2 * k_panel), dtype=float)
            R_buf = np.empty((2 * k_panel, N_elem), dtype=float)
            for i0 in range(0, len(items), k_panel):
                sub = items[i0:i0 + k_panel]
                col = 0
                for rho_MM, kpt_c in sub:
                    dst_xMM[0] += rho_MM.real
                    P_2x = _get_phase_2x_cpu(kpt_c)
                    if np.iscomplexobj(rho_MM):
                        P_buf[:, col:col + 2] = P_2x
                        R_buf[col] = rho_MM.real.ravel()
                        R_buf[col + 1] = rho_MM.imag.ravel()
                        col += 2
                    else:
                        P_buf[:, col] = P_2x[:, 0]
                        R_buf[col] = rho_MM.ravel()
                        col += 1
                if col > 0:
                    P_sub = np.ascontiguousarray(P_buf[:, :col])
                    R_sub = R_buf[:col]
                    mmm(1.0, P_sub, 'N', R_sub, 'N', 1.0, dst_rest)

        def _accum_dense_gpu(rho_MM, kpt_c: np.ndarray, dst_xMM) -> None:
            xp = self.xp
            dst_xMM[0] += rho_MM.real
            if n_x <= 1:
                return
            P_2x_xp = _get_phase_2x_gpu(kpt_c, dst_xMM.dtype)
            if (not cupy_is_fake and
                    dst_xMM.flags.c_contiguous and
                    dst_xMM.dtype == np.float64 and
                    rho_MM.dtype == np.complex128):
                rho_c = xp.ascontiguousarray(rho_MM)
                rho_view = rho_c.view(np.float64).reshape((N_elem, 2))
                dst_rest = dst_xMM[1:].reshape((n_x - 1, N_elem))
                gpu_gemm('N', 'T', P_2x_xp, rho_view, dst_rest, 1.0, 1.0)
                return
            if np.issubdtype(rho_MM.dtype, np.complexfloating):
                rho_2N = xp.empty((2, N_elem), dtype=dst_xMM.dtype)
                rho_2N[0] = rho_MM.real.ravel()
                rho_2N[1] = rho_MM.imag.ravel()
                for x0 in range(0, n_x - 1, chunk_x):
                    x1 = min(x0 + chunk_x, n_x - 1)
                    dst_xMM[1 + x0:1 + x1].reshape(
                        (x1 - x0, -1))[:] += (P_2x_xp[x0:x1] @ rho_2N)
            else:
                rho_1N = rho_MM.reshape((1, -1))
                for x0 in range(0, n_x - 1, chunk_x):
                    x1 = min(x0 + chunk_x, n_x - 1)
                    dst_xMM[1 + x0:1 + x1].reshape(
                        (x1 - x0, -1))[:] += (P_2x_xp[x0:x1, :1] @ rho_1N)

        def _accum_sparse_cpu(rho_MM: np.ndarray,
                              kpt_c: np.ndarray,
                              rho_0: np.ndarray,
                              rho_sub_list: list) -> None:
            rho_0 += rho_MM.real
            P_2x = _get_phase_2x_cpu(kpt_c)
            is_cplx = np.iscomplexobj(rho_MM)
            for x in range(1, n_x):
                rho_sub = rho_sub_list[x]
                if rho_sub is None:
                    continue
                pr = float(P_2x[x - 1, 0])
                neg_pi = float(P_2x[x - 1, 1])
                r_sl = row_slices_x[x]
                c_sl = col_slices_x[x]
                if len(r_sl) == 1 and len(c_sl) == 1:
                    r0, r1, _, _ = r_sl[0]
                    c0, c1, _, _ = c_sl[0]
                    blk = rho_MM[r0:r1, c0:c1]
                    if is_cplx:
                        rho_sub += pr * blk.real + neg_pi * blk.imag
                    else:
                        rho_sub += pr * blk
                else:
                    for r0, r1, ri0, ri1 in r_sl:
                        for c0, c1, ci0, ci1 in c_sl:
                            blk = rho_MM[r0:r1, c0:c1]
                            if is_cplx:
                                rho_sub[ri0:ri1, ci0:ci1] += (
                                    pr * blk.real + neg_pi * blk.imag)
                            else:
                                rho_sub[ri0:ri1, ci0:ci1] += pr * blk

        def _alloc_sparse_views(n_comp: int):
            flat = np.zeros((n_comp, sparse_total_elems), dtype=float)
            views = []
            for c in range(n_comp):
                off = Mloc * Mmax
                rho_0 = flat[c, :off].reshape(Mloc, Mmax)
                rho_sub_list: list[np.ndarray | None] = [None]
                for nr, nc in sub_shapes[1:]:
                    if nr > 0 and nc > 0:
                        sz = nr * nc
                        rho_sub_list.append(
                            flat[c, off:off + sz].reshape(nr, nc))
                        off += sz
                    else:
                        rho_sub_list.append(None)
                views.append((rho_0, rho_sub_list))
            return flat, views

        if is_nc:
            if use_sparse:
                flat_buf, views = _alloc_sparse_views(4)
                for wfs in wfs_list:
                    D_4MM = as_np(wfs.calculate_noncollinear_density_matrices(
                        Mstart, Mstop))
                    if D_4MM.size == 0:
                        continue
                    for c in range(4):
                        _accum_sparse_cpu(
                            D_4MM[c], wfs.kpt_c, views[c][0], views[c][1])
                if use_kpt_split:
                    self.kpt_comm.sum(flat_buf)
                if is_gpu:
                    nt_buf = np.zeros((4,) + grid_shape, dtype=float)
                    for c in range(4):
                        basis.construct_density_x_sparse(
                            views[c][0], views[c][1], row_map, col_map,
                            nt_buf[c],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
                    nt_sR.data[:] = self.xp.asarray(nt_buf)
                else:
                    for c in range(4):
                        basis.construct_density_x_sparse(
                            views[c][0], views[c][1], row_map, col_map,
                            nt_sR.data[c],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
            elif use_gpu_x:
                rho_4xMM = self.xp.zeros(
                    (4, n_x, Mloc, Mmax), dtype=nt_sR.data.dtype)
                for wfs in wfs_list:
                    D_4MM = wfs.calculate_noncollinear_density_matrices(
                        Mstart, Mstop)
                    if D_4MM.size == 0:
                        continue
                    for c in range(4):
                        _accum_dense_gpu(D_4MM[c], wfs.kpt_c, rho_4xMM[c])
                basis.construct_density_x(rho_4xMM, nt_sR.data)
            else:
                rho_4xMM = np.zeros((4, n_x, Mloc, Mmax), dtype=float)
                bytes_per_k = max(1, 2 * N_elem * 8)
                k_panel = min(8, len(wfs_list),
                              max(1, (16 * 1024 * 1024) // bytes_per_k))
                if n_x > 1 and k_panel >= 2 and len(wfs_list) >= 2:
                    items_c: list[list[tuple[np.ndarray, np.ndarray]]] = [
                        [] for _ in range(4)]
                    for wfs in wfs_list:
                        D_4MM = as_np(
                            wfs.calculate_noncollinear_density_matrices(
                                Mstart, Mstop))
                        if D_4MM.size == 0:
                            continue
                        for c in range(4):
                            items_c[c].append((D_4MM[c], wfs.kpt_c))
                        if len(items_c[0]) >= k_panel:
                            for c in range(4):
                                _accum_dense_panel_cpu(
                                    items_c[c], rho_4xMM[c])
                                items_c[c].clear()
                    for c in range(4):
                        if items_c[c]:
                            _accum_dense_panel_cpu(items_c[c], rho_4xMM[c])
                else:
                    for wfs in wfs_list:
                        D_4MM = as_np(
                            wfs.calculate_noncollinear_density_matrices(
                                Mstart, Mstop))
                        if D_4MM.size == 0:
                            continue
                        for c in range(4):
                            _accum_dense_cpu(D_4MM[c], wfs.kpt_c, rho_4xMM[c])
                if use_kpt_split:
                    self.kpt_comm.sum(rho_4xMM)
                if is_gpu:
                    nt_buf = np.zeros((4,) + grid_shape, dtype=float)
                    basis.construct_density_x(
                        rho_4xMM, nt_buf,
                        batch_offset=batch_offset,
                        batch_stride=batch_stride)
                    nt_sR.data[:] = self.xp.asarray(nt_buf)
                else:
                    basis.construct_density_x(
                        rho_4xMM, nt_sR.data,
                        batch_offset=batch_offset,
                        batch_stride=batch_stride)
        elif use_kpt_split:
            nspins = self.nspins
            if use_sparse:
                flat_buf, views = _alloc_sparse_views(nspins)
                for s in range(nspins):
                    for wfs in wfs_by_spin.get(s, ()):
                        rho_MM = as_np(wfs.calculate_density_matrix())
                        if rho_MM.size == 0:
                            continue
                        _accum_sparse_cpu(
                            rho_MM, wfs.kpt_c, views[s][0], views[s][1])
                self.kpt_comm.sum(flat_buf)
                if is_gpu:
                    nt_buf = np.zeros((nspins,) + grid_shape, dtype=float)
                    for s in range(nspins):
                        basis.construct_density_x_sparse(
                            views[s][0], views[s][1], row_map, col_map,
                            nt_buf[s],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
                    nt_sR.data[:nspins] = self.xp.asarray(nt_buf)
                else:
                    for s in range(nspins):
                        basis.construct_density_x_sparse(
                            views[s][0], views[s][1], row_map, col_map,
                            nt_sR.data[s],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
            else:
                rho_sxMM = np.zeros((nspins, n_x, Mloc, Mmax), dtype=float)
                bytes_per_k = max(1, 2 * N_elem * 8)
                for s in range(nspins):
                    spin_wfs = wfs_by_spin.get(s, ())
                    k_panel = min(8, len(spin_wfs),
                                  max(1, (16 * 1024 * 1024) // bytes_per_k))
                    if n_x > 1 and k_panel >= 2 and len(spin_wfs) >= 2:
                        items: list[tuple[np.ndarray, np.ndarray]] = []
                        for wfs in spin_wfs:
                            rho_MM = as_np(wfs.calculate_density_matrix())
                            if rho_MM.size == 0:
                                continue
                            items.append((rho_MM, wfs.kpt_c))
                            if len(items) >= k_panel:
                                _accum_dense_panel_cpu(items, rho_sxMM[s])
                                items.clear()
                        if items:
                            _accum_dense_panel_cpu(items, rho_sxMM[s])
                    else:
                        for wfs in spin_wfs:
                            rho_MM = as_np(wfs.calculate_density_matrix())
                            if rho_MM.size == 0:
                                continue
                            _accum_dense_cpu(rho_MM, wfs.kpt_c, rho_sxMM[s])
                self.kpt_comm.sum(rho_sxMM)
                if is_gpu:
                    nt_buf = np.zeros((nspins,) + grid_shape, dtype=float)
                    if nspins == 1:
                        basis.construct_density_x(
                            rho_sxMM[0], nt_buf[0],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
                    else:
                        basis.construct_density_x(
                            rho_sxMM, nt_buf,
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
                    nt_sR.data[:nspins] = self.xp.asarray(nt_buf)
                else:
                    if nspins == 1:
                        basis.construct_density_x(
                            rho_sxMM[0], nt_sR.data[0],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
                    else:
                        basis.construct_density_x(
                            rho_sxMM, nt_sR.data[:nspins],
                            batch_offset=batch_offset,
                            batch_stride=batch_stride)
        else:
            for s, spin_wfs in wfs_by_spin.items():
                if len(spin_wfs) == 1 and use_single_q_dispatch:
                    wfs = spin_wfs[0]
                    rho_MM = as_np(wfs.calculate_density_matrix())
                    if rho_MM.size == 0:
                        continue
                    rho_c = np.ascontiguousarray(rho_MM, dtype=complex)
                    if is_gpu:
                        nt_buf = np.zeros(grid_shape, dtype=float)
                        basis.construct_density(rho_c, nt_buf, wfs.q)
                        nt_sR.data[s] = self.xp.asarray(nt_buf)
                    else:
                        basis.construct_density(rho_c, nt_sR.data[s], wfs.q)
                    continue

                if use_sparse:
                    _, views = _alloc_sparse_views(1)
                    rho_0, rho_sub_list = views[0]
                    for wfs in spin_wfs:
                        rho_MM = as_np(wfs.calculate_density_matrix())
                        if rho_MM.size == 0:
                            continue
                        _accum_sparse_cpu(
                            rho_MM, wfs.kpt_c, rho_0, rho_sub_list)
                    if is_gpu:
                        nt_buf = np.zeros(grid_shape, dtype=float)
                        basis.construct_density_x_sparse(
                            rho_0, rho_sub_list, row_map, col_map, nt_buf)
                        nt_sR.data[s] = self.xp.asarray(nt_buf)
                    else:
                        basis.construct_density_x_sparse(
                            rho_0, rho_sub_list, row_map, col_map,
                            nt_sR.data[s])
                elif use_gpu_x:
                    rho_xMM = self.xp.zeros(
                        (n_x, Mloc, Mmax), dtype=nt_sR.data.dtype)
                    for wfs in spin_wfs:
                        rho_MM = wfs.calculate_density_matrix()
                        if rho_MM.size == 0:
                            continue
                        _accum_dense_gpu(rho_MM, wfs.kpt_c, rho_xMM)
                    basis.construct_density_x(rho_xMM, nt_sR.data[s])
                else:
                    rho_xMM = np.zeros((n_x, Mloc, Mmax), dtype=float)
                    bytes_per_k = max(1, 2 * N_elem * 8)
                    k_panel = min(8, len(spin_wfs),
                                  max(1, (16 * 1024 * 1024) // bytes_per_k))
                    if n_x > 1 and k_panel >= 2 and len(spin_wfs) >= 2:
                        items = []
                        for wfs in spin_wfs:
                            rho_MM = as_np(wfs.calculate_density_matrix())
                            if rho_MM.size == 0:
                                continue
                            items.append((rho_MM, wfs.kpt_c))
                            if len(items) >= k_panel:
                                _accum_dense_panel_cpu(items, rho_xMM)
                                items.clear()
                        if items:
                            _accum_dense_panel_cpu(items, rho_xMM)
                    else:
                        for wfs in spin_wfs:
                            rho_MM = as_np(wfs.calculate_density_matrix())
                            if rho_MM.size == 0:
                                continue
                            _accum_dense_cpu(rho_MM, wfs.kpt_c, rho_xMM)
                    if is_gpu:
                        nt_buf = np.zeros(grid_shape, dtype=float)
                        basis.construct_density_x(rho_xMM, nt_buf)
                        nt_sR.data[s] = self.xp.asarray(nt_buf)
                    else:
                        basis.construct_density_x(rho_xMM, nt_sR.data[s])

        self.kpt_comm.sum(nt_sR.data)
        self.kpt_comm.sum(D_asii.data)
        self.band_comm.sum(nt_sR.data)
        self.band_comm.sum(D_asii.data)

    def forces(self, potential, hamiltonian, D_asii):
        from gpaw.new.lcao.forces import add_force_contributions_ibz

        self.make_sure_wfs_are_read_from_gpw_file()
        wfs0 = self._wfs_u[0]
        F_av = np.zeros((len(potential.dH_asii), 3), dtype=float)
        add_force_contributions_ibz(self, potential, F_av)
        wfs0.domain_band_comm.sum(F_av)
        self.kpt_comm.sum(F_av)
        F_av_xp = self.xp.asarray(F_av)
        F_av_xp += hamiltonian.force_contribution(self, D_asii)
        return F_av_xp

    def normalize_density(self, density: Density) -> None:
        """Normalize density using monopole-only compensation charge.

        Basis functions may extend outside box!
        """
        grid_comm = density.nt_sR.desc.comm
        atom_comm = density.D_asii.layout.atomdist.comm
        local_pseudo = density.nt_sR[:density.ndensities].integrate(
            skip_sum=True).sum()
        local_comp = density.calculate_compensation_charge_monopole_local()
        xp = density.nt_sR.xp
        if xp is not np and density.D_asii.layout.xp is xp:
            pair = as_np(xp.stack((local_pseudo, local_comp)))
            p_loc = float(pair[0])
            c_loc = float(pair[1])
        else:
            p_loc = float(as_np(local_pseudo))
            c_loc = float(as_np(local_comp))
        if grid_comm.size > 1 or atom_comm.size > 1:
            if grid_comm is atom_comm:
                buf = np.array([p_loc, c_loc], dtype=float)
                grid_comm.sum(buf)
                pseudo_charge, comp_charge = float(buf[0]), float(buf[1])
            else:
                pseudo_charge = float(grid_comm.sum_scalar(p_loc))
                comp_charge = float(atom_comm.sum_scalar(c_loc))
        else:
            pseudo_charge, comp_charge = p_loc, c_loc
        density.nt_sR.data *= (-comp_charge - density.charge) / pseudo_charge

    def convert_to(self,
                   mode: str,
                   grid=None,
                   pw=None,
                   qspiral_v=None,
                   nbands: int | None = None) -> PWFDIBZWaveFunctions:
        nbands = nbands or self.nbands

        def create_wfs(spin, q, k, kpt_c, weight):
            lcaowfs = self._get_wfs(k, spin)
            assert lcaowfs.spin == spin

            if mode == 'pw':
                psit_nX = lcaowfs.to_pw_expansion(nbands, pw)
            elif mode == 'fd':
                psit_nX = lcaowfs.to_uniform_grid(0, nbands)
            else:
                raise ValueError(f'Illegal mode: {mode}')

            mynbands = len(psit_nX.data)
            eig_n = np.empty(nbands)
            eig_n[:self.nbands] = lcaowfs.eig_n[:nbands]
            eig_n[self.nbands:] = 100.0  # set high value for random wfs.
            b_new = (nbands + lcaowfs.band_comm.size - 1) // (
                lcaowfs.band_comm.size)
            r1 = min(lcaowfs.band_comm.rank * b_new, nbands)
            valid_local = max(0, min(self.nbands - r1, mynbands))
            if valid_local < mynbands:
                psit_nX[valid_local:].randomize(
                    seed=self.comm.rank)
            wfs = PWFDWaveFunctions(
                psit_nX=psit_nX,
                spin=spin,
                q=q,
                k=k,
                weight=weight,
                setups=lcaowfs.setups,
                relpos_ac=lcaowfs.relpos_ac,
                atomdist=lcaowfs.atomdist,
                domain_band_comm=lcaowfs.domain_band_comm,
                ncomponents=self.ncomponents,
                qspiral_v=qspiral_v)
            wfs.eig_n = eig_n
            if lcaowfs.has_occs:
                wfs._occ_n = np.zeros(nbands)
                wfs._occ_n[:self.nbands] = lcaowfs._occ_n[:nbands]
            return wfs

        ibzwfs = PWFDIBZWaveFunctions.create(
            ibz=self.ibz,
            ncomponents=self.ncomponents,
            create_wfs_func=create_wfs,
            kpt_comm=self.kpt_comm,
            kpt_band_comm=self.kpt_band_comm,
            comm=self.comm)
        ibzwfs.fermi_levels = self.fermi_levels
        return ibzwfs
