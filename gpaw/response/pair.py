import numpy as np

import gpaw.cgpaw as cgpaw
from gpaw.response import ResponseContext, ResponseGroundStateAdapter, timer
from gpaw.response.pw_parallelization import block_partition
from gpaw.utilities.blas import mmm


class KPoint:
    def __init__(self, s, K, n1, n2, blocksize, na, nb,
                 ut_nR, eps_n, f_n, P_ani, k_c):
        self.s = s    # spin index
        self.K = K    # BZ k-point index
        self.n1 = n1  # first band
        self.n2 = n2  # first band not included
        self.blocksize = blocksize
        self.na = na  # first band of block
        self.nb = nb  # first band of block not included
        self.ut_nR = ut_nR      # periodic part of wave functions in real-space
        self.eps_n = eps_n      # eigenvalues
        self.f_n = f_n          # occupation numbers
        self.P_ani = P_ani      # PAW projections
        self.k_c = k_c  # k-point coordinates


class KPointPair:
    """This class defines the kpoint-pair container object.

    Used for calculating pair quantities it contains two kpoints,
    and an associated set of Fourier components."""
    def __init__(self, kpt1, kpt2, Q_G):
        self.kpt1 = kpt1
        self.kpt2 = kpt2
        self.Q_G = Q_G

    def get_transition_energies(self):
        """Return the energy difference for specified bands."""
        kpt1 = self.kpt1
        kpt2 = self.kpt2
        deps_nm = kpt1.eps_n[:, np.newaxis] - kpt2.eps_n
        return deps_nm

    def get_occupation_differences(self):
        """Get difference in occupation factor between specified bands."""
        kpt1 = self.kpt1
        kpt2 = self.kpt2
        df_nm = kpt1.f_n[:, np.newaxis] - kpt2.f_n
        return df_nm


class KPointPairFactory:
    def __init__(self, gs, context):
        self.gs = gs
        self.context = context
        assert self.gs.kd.symmetry.symmorphic
        assert self.gs.world.size == 1

    @timer('Get a k-point')
    def get_k_point(self, s, K, n1, n2, blockcomm=None):
        """Return wave functions for a specific k-point and spin.

        s: int
            Spin index (0 or 1).
        K: int
            BZ k-point index.
        n1, n2: int
            Range of bands to include.
        """

        assert n1 <= n2

        gs = self.gs
        kd = gs.kd

        if blockcomm:
            nblocks = blockcomm.size
            rank = blockcomm.rank
        else:
            nblocks = 1
            rank = 0

        blocksize = (n2 - n1 + nblocks - 1) // nblocks
        na = min(n1 + rank * blocksize, n2)
        nb = min(na + blocksize, n2)

        ik = kd.bz2ibz_k[K]
        assert kd.comm.size == 1
        kpt = gs.kpt_ks[ik][s]

        assert n2 <= len(kpt.eps_n), \
            'Increase GS-nbands or decrease chi0-nbands!'
        eps_n = kpt.eps_n[n1:n2]
        f_n = kpt.f_n[n1:n2] / kpt.weight

        k_c = self.gs.ibz2bz[K].map_kpoint()

        with self.context.timer('load wfs'):
            psit_nG = kpt.psit_nG
            if nb - na > 0:
                ut_nR = self.gs.ibz2bz[K].map_pseudo_waves(
                    gs.pd.ifft_many(psit_nG[na:nb], ik))
            else:
                ut_nR = gs.gd.empty(0, gs.dtype)

        with self.context.timer('Load projections'):
            if nb - na > 0:
                proj = kpt.projections.new(nbands=nb - na, bcomm=None)
                proj.array[:] = kpt.projections.array[na:nb]
                proj = self.gs.ibz2bz[K].map_projections(proj)
                P_ani = [P_ni for _, P_ni in proj.items()]
            else:
                P_ani = []

        return KPoint(s, K, n1, n2, blocksize, na, nb,
                      ut_nR, eps_n, f_n, P_ani, k_c)

    @timer('Get kpoint pair')
    def get_kpoint_pair(self, qpd, s, K, n1, n2, m1, m2,
                        blockcomm=None, flipspin=False):
        assert m1 <= m2
        assert n1 <= n2

        kptfinder = self.gs.kpoints.kptfinder

        k_c = self.gs.kd.bzk_kc[K]
        K1 = kptfinder.find(k_c)
        K2 = kptfinder.find(k_c + qpd.q_c)
        s1 = s
        s2 = (s + flipspin) % 2

        with self.context.timer('get k-points'):
            kpt1 = self.get_k_point(s1, K1, n1, n2)
            kpt2 = self.get_k_point(s2, K2, m1, m2, blockcomm=blockcomm)

        with self.context.timer('fft indices'):
            Q_G = phase_shifted_fft_indices(kpt1.k_c, kpt2.k_c, qpd)

        return KPointPair(kpt1, kpt2, Q_G)

    def pair_calculator(self, blockcomm=None):
        # We have decoupled the actual pair density calculator
        # from the kpoint factory, but it's still handy to
        # keep this shortcut -- for now.
        if blockcomm is None:
            blockcomm, _ = block_partition(self.context.comm, nblocks=1)
        return ActualPairDensityCalculator(self, blockcomm)


class ActualPairDensityCalculator:
    def __init__(self, kptpair_factory, blockcomm):
        # it seems weird to use kptpair_factory only for this
        self.gs = kptpair_factory.gs
        self.context = kptpair_factory.context
        self.blockcomm = blockcomm
        self.ut_sKnvR = None  # gradient of wave functions for optical limit
        self._deriv_range = None
        self._work_bufs: dict[str, np.ndarray] = {}
        self._inv_cell_T = self.gs.gd.icell_cv

    def _get_work_buf(self, key: str, shape: tuple[int, ...],
                      dtype) -> np.ndarray:
        """Return a bounded reusable scratch buffer of the requested shape."""
        needed = int(np.prod(shape))
        dt = np.dtype(dtype)
        if needed == 0:
            return np.empty(shape, dtype=dt)
        arr = self._work_bufs.get(key)
        if arr is None or arr.dtype != dt or arr.size < needed:
            if needed * dt.itemsize <= 64 * 1024 * 1024:
                arr = np.empty(needed, dtype=dt)
                self._work_bufs[key] = arr
            else:
                return np.empty(shape, dtype=dt)
        return arr[:needed].reshape(shape)

    def get_optical_pair_density(self, qpd, kptpair, n_n, m_m, *,
                                 pawcorr, block=False):
        """Get the full optical pair density, including the optical limit head
        for q=0."""

        nG = qpd.ngmax
        # P = (x, y, z, G1, G2, ...)
        n_nmP = np.empty((len(n_n), len(m_m), nG + 2), dtype=qpd.dtype)
        tmp_nmG = n_nmP[:, :, 2:]
        self.get_pair_density(qpd, kptpair, n_n, m_m,
                              pawcorr=pawcorr, block=block,
                              output_buffer=tmp_nmG)
        n_nmv = n_nmP[:, :, :3]
        self.get_optical_pair_density_head(qpd, kptpair, n_n, m_m,
                                           block=block,
                                           output_buffer=n_nmv)
        return n_nmP

    @timer('get_pair_density')
    def get_pair_density(self, qpd, kptpair, n_n, m_m, *,
                         pawcorr, block=False, output_buffer=None):
        """Get pair density for a kpoint pair."""
        kpt1 = kptpair.kpt1
        kpt2 = kptpair.kpt2
        Q_G = kptpair.Q_G  # Fourier components of kpoint pair
        nG = len(Q_G)
        n_n = np.asarray(n_n, dtype=int)
        m_m = np.asarray(m_m, dtype=int)
        Bn = len(n_n)
        Bm = len(m_m)
        if output_buffer is None:
            n_nmG = np.zeros((Bn, Bm, nG), qpd.dtype)
        else:
            assert output_buffer.shape == (Bn, Bm, nG)
            assert output_buffer.dtype == qpd.dtype
            n_nmG = output_buffer

        if Bn == 0 or Bm == 0:
            return n_nmG

        M_full = kpt2.n2 - kpt2.n1
        full_m_range = (
            Bm == M_full and (
                Bm == 0 or (
                    m_m[0] == kpt2.n1 and m_m[-1] == kpt2.n2 - 1
                    and (Bm <= 2 or np.all(m_m[1:] - m_m[:-1] == 1)))))
        if not full_m_range:
            cpd = self.calculate_pair_density
            for j, n in enumerate(n_n):
                with self.context.timer('conj'):
                    ut1cc_R = kpt1.ut_nR[int(n) - kpt1.na].conj()
                with self.context.timer('paw'):
                    C1_aGi = pawcorr.multiply(
                        kpt1.P_ani, band=int(n) - kpt1.na)
                    n_nmG[j] = cpd(
                        ut1cc_R, C1_aGi, kpt2, qpd, Q_G,
                        block=block)[m_m - kpt2.n1]
            return n_nmG

        n_idx = n_n - kpt1.na
        n_is_slice = (
            Bn == 1 or (
                n_idx[-1] - n_idx[0] + 1 == Bn
                and bool(np.all(n_idx[1:] - n_idx[:-1] == 1))))
        n_slice = (slice(int(n_idx[0]), int(n_idx[-1]) + 1)
                   if n_is_slice else None)
        myblocksize = kpt2.nb - kpt2.na
        use_block_gather = block and self.blockcomm.size > 1
        if use_block_gather:
            n_local_nmG = self._get_work_buf(
                'local_nmG', (Bn, kpt2.blocksize, nG), qpd.dtype)
            if myblocksize < kpt2.blocksize and n_local_nmG.size:
                n_local_nmG[:, myblocksize:].fill(0.0)
        else:
            n_local_nmG = n_nmG
            if myblocksize == 0 and n_local_nmG.size:
                n_local_nmG.fill(0.0)

        with self.context.timer('Calculate pair-densities'):
            if myblocksize > 0 and nG > 0:
                use_pruned_fft = (
                    qpd.gd.comm.size == 1
                    and np.dtype(qpd.dtype) == np.complex128
                    and getattr(qpd, 'blocksize', None) is None
                    and hasattr(qpd, '_get_pruned_fft_plan')
                    and n_local_nmG.dtype == np.complex128
                    and n_local_nmG.dtype.isnative
                    and n_local_nmG.flags.aligned
                    and qpd._get_pruned_fft_plan(
                        Q_G, is_real=False, for_ifft=False) is not None)
                use_direct_fft = (
                    not use_pruned_fft
                    and qpd.gd.comm.size == 1
                    and np.dtype(qpd.dtype) == np.complex128
                    and getattr(qpd, 'blocksize', None) is None
                    and hasattr(qpd, '_get_batch_fftplans')
                    and hasattr(qpd, 'max_fft_batch_size'))
                with self.context.timer('conj'):
                    if n_slice is not None:
                        ut1_view = kpt1.ut_nR[n_slice]
                        ut1cc_nR = self._get_work_buf(
                            'ut1cc', ut1_view.shape, ut1_view.dtype)
                        np.conj(ut1_view, out=ut1cc_nR)
                    else:
                        ut1cc_nR = kpt1.ut_nR[n_idx].conj()
                dv = float(qpd.gd.dv)
                if use_pruned_fft:
                    bytes_per_pair = max(1, int(np.prod(qpd.gd.N_c)) * 16)
                    max_pairs = max(
                        1, min(16, (16 * 1024 * 1024) // bytes_per_pair))
                    if myblocksize <= max_pairs:
                        n_chunk = max(1, max_pairs // myblocksize)
                        buf = self._get_work_buf(
                            'fft',
                            (min(n_chunk, Bn) * myblocksize, *qpd.gd.N_c),
                            np.complex128)
                        for j0 in range(0, Bn, n_chunk):
                            j1 = min(j0 + n_chunk, Bn)
                            cnt = (j1 - j0) * myblocksize
                            bview = buf[:cnt].reshape(
                                j1 - j0, myblocksize, *qpd.gd.N_c)
                            np.multiply(
                                ut1cc_nR[j0:j1, np.newaxis],
                                kpt2.ut_nR[np.newaxis, :myblocksize],
                                out=bview)
                            with self.context.timer('fft'):
                                if not qpd.pruned_fft_scaled(
                                        buf[:cnt], Q_G, dv,
                                        n_local_nmG[j0:j1, :myblocksize]):
                                    n_local_nmG[j0:j1, :myblocksize] = (
                                        qpd.fft_many(
                                            buf[:cnt], 0, Q_G).reshape(
                                                j1 - j0, myblocksize, nG) * dv)
                    else:
                        buf = self._get_work_buf(
                            'fft', (max_pairs, *qpd.gd.N_c), np.complex128)
                        for j in range(Bn):
                            ut1cc_R = ut1cc_nR[j]
                            for m0 in range(0, myblocksize, max_pairs):
                                m1 = min(m0 + max_pairs, myblocksize)
                                cnt = m1 - m0
                                np.multiply(
                                    ut1cc_R, kpt2.ut_nR[m0:m1], out=buf[:cnt])
                                with self.context.timer('fft'):
                                    if not qpd.pruned_fft_scaled(
                                            buf[:cnt], Q_G, dv,
                                            n_local_nmG[j, m0:m1]):
                                        n_local_nmG[j, m0:m1] = (
                                            qpd.fft_many(
                                                buf[:cnt], 0, Q_G) * dv)
                else:
                    gather_fn = getattr(cgpaw, 'gather_fft_scaled', None)
                    Q_G_arr = np.ascontiguousarray(Q_G)
                    use_c_gather = (
                        gather_fn is not None
                        and np.dtype(qpd.dtype) == np.complex128
                        and n_local_nmG.dtype == np.complex128
                        and n_local_nmG.dtype.isnative
                        and n_local_nmG.flags.aligned
                        and Q_G_arr.dtype in (np.int32, np.int64)
                        and Q_G_arr.dtype.isnative
                        and Q_G_arr.flags.aligned)
                    if use_direct_fft:
                        max_batch = qpd.max_fft_batch_size()
                        if max_batch > 1:
                            plans = qpd._get_batch_fftplans(max_batch)
                        else:
                            plans = qpd._get_batch_fftplans(None)
                        if not plans.tmp_R.flags.c_contiguous:
                            use_direct_fft = False
                    if use_direct_fft:
                        if max_batch > 1:
                            tmp_R = plans.tmp_R
                            tmp_Q_2d = plans.tmp_Q.reshape(max_batch, -1)
                        else:
                            tmp_R = plans.tmp_R[np.newaxis]
                            tmp_Q_2d = plans.tmp_Q.ravel()[np.newaxis]
                        use_c_gather = (
                            use_c_gather
                            and tmp_Q_2d.dtype == np.complex128
                            and tmp_Q_2d.dtype.isnative
                            and tmp_Q_2d.flags.c_contiguous
                            and tmp_Q_2d.flags.aligned
                            and not np.shares_memory(tmp_Q_2d, n_local_nmG)
                            and not np.shares_memory(Q_G_arr, n_local_nmG))
                        if myblocksize <= max_batch:
                            n_chunk = max(1, max_batch // myblocksize)
                            for j0 in range(0, Bn, n_chunk):
                                j1 = min(j0 + n_chunk, Bn)
                                cnt = (j1 - j0) * myblocksize
                                bview = tmp_R[:cnt].reshape(
                                    j1 - j0, myblocksize, *qpd.gd.N_c)
                                np.multiply(
                                    ut1cc_nR[j0:j1, np.newaxis],
                                    kpt2.ut_nR[np.newaxis, :myblocksize],
                                    out=bview)
                                with self.context.timer('fft'):
                                    if max_batch > 1:
                                        plans.fft(cnt)
                                    else:
                                        plans.fft()
                                if use_c_gather:
                                    gather_fn(
                                        tmp_Q_2d[:cnt], Q_G_arr, dv,
                                        n_local_nmG[j0:j1, :myblocksize])
                                else:
                                    n_local_nmG[j0:j1, :myblocksize] = (
                                        tmp_Q_2d[:cnt, Q_G].reshape(
                                            j1 - j0, myblocksize, nG) * dv)
                        else:
                            for j in range(Bn):
                                ut1cc_R = ut1cc_nR[j]
                                for m0 in range(0, myblocksize, max_batch):
                                    m1 = min(m0 + max_batch, myblocksize)
                                    cnt = m1 - m0
                                    np.multiply(
                                        ut1cc_R, kpt2.ut_nR[m0:m1],
                                        out=tmp_R[:cnt])
                                    with self.context.timer('fft'):
                                        if max_batch > 1:
                                            plans.fft(cnt)
                                        else:
                                            plans.fft()
                                    if use_c_gather:
                                        gather_fn(
                                            tmp_Q_2d[:cnt], Q_G_arr, dv,
                                            n_local_nmG[j, m0:m1])
                                    else:
                                        n_local_nmG[j, m0:m1] = (
                                            tmp_Q_2d[:cnt, Q_G] * dv)
                    else:
                        bytes_per_pair = max(1, int(np.prod(qpd.gd.N_c)) * 16)
                        max_pairs = max(
                            1, min(32, (16 * 1024 * 1024) // bytes_per_pair))
                        if myblocksize <= max_pairs:
                            n_chunk = max(1, max_pairs // myblocksize)
                            buf = self._get_work_buf(
                                'fft',
                                (min(n_chunk, Bn) * myblocksize, *qpd.gd.N_c),
                                complex)
                            for j0 in range(0, Bn, n_chunk):
                                j1 = min(j0 + n_chunk, Bn)
                                cnt = (j1 - j0) * myblocksize
                                bview = buf[:cnt].reshape(
                                    j1 - j0, myblocksize, *qpd.gd.N_c)
                                np.multiply(
                                    ut1cc_nR[j0:j1, np.newaxis],
                                    kpt2.ut_nR[np.newaxis, :myblocksize],
                                    out=bview)
                                with self.context.timer('fft'):
                                    n_local_nmG[j0:j1, :myblocksize] = (
                                        qpd.fft_many(
                                            buf[:cnt], 0, Q_G).reshape(
                                                j1 - j0, myblocksize, nG) * dv)
                        else:
                            buf = self._get_work_buf(
                                'fft', (max_pairs, *qpd.gd.N_c), complex)
                            for j in range(Bn):
                                ut1cc_R = ut1cc_nR[j]
                                for m0 in range(0, myblocksize, max_pairs):
                                    m1 = min(m0 + max_pairs, myblocksize)
                                    bview = buf[:m1 - m0]
                                    np.multiply(
                                        ut1cc_R, kpt2.ut_nR[m0:m1], out=bview)
                                    with self.context.timer('fft'):
                                        n_local_nmG[j, m0:m1] = (
                                            qpd.fft_many(bview, 0, Q_G) * dv)

            if myblocksize > 0 and nG > 0 and len(kpt1.P_ani) > 0:
                with self.context.timer('gemm'):
                    if n_slice is not None:
                        P1_sub_ani = [P_ni[n_slice] for P_ni in kpt1.P_ani]
                    else:
                        P1_sub_ani = [P_ni[n_idx] for P_ni in kpt1.P_ani]
                    pawcorr.contract(
                        P1_sub_ani, kpt2.P_ani, n_local_nmG[:, :myblocksize])

        if use_block_gather:
            n_send = self._get_work_buf(
                'send_nmG', (kpt2.blocksize, Bn, nG), qpd.dtype)
            n_send[:] = n_local_nmG.transpose(1, 0, 2)
            n_recv = self._get_work_buf(
                'recv_nmG',
                (kpt2.blocksize * self.blockcomm.size, Bn, nG),
                qpd.dtype)
            with self.context.timer('all_gather'):
                self.blockcomm.all_gather(n_send, n_recv)
            n_nmG[:] = n_recv[:M_full].transpose(1, 0, 2)
        elif n_local_nmG is not n_nmG:
            n_nmG[:] = n_local_nmG

        return n_nmG

    @timer('get_optical_pair_density_head')
    def get_optical_pair_density_head(self, qpd, kptpair, n_n, m_m,
                                      block=False, output_buffer=None):
        """Get the optical limit of the pair density head (G=0) for a k-pair.
        """
        assert np.allclose(qpd.q_c, 0.0), f"{qpd.q_c} is not the optical limit"

        kpt1 = kptpair.kpt1
        kpt2 = kptpair.kpt2
        n_n = np.asarray(n_n, dtype=int)
        m_m = np.asarray(m_m, dtype=int)
        Bn = len(n_n)
        Bm = len(m_m)

        if output_buffer is None:
            # v = (x, y, z)
            n_nmv = np.zeros((Bn, Bm, 3), qpd.dtype)
        else:
            assert output_buffer.shape == (Bn, Bm, 3)
            assert output_buffer.dtype == qpd.dtype
            n_nmv = output_buffer

        if Bn == 0 or Bm == 0:
            return n_nmv

        M_full = kpt2.n2 - kpt2.n1
        full_m_range = (
            Bm == M_full and (
                Bm == 0 or (
                    m_m[0] == kpt2.n1 and m_m[-1] == kpt2.n2 - 1
                    and (Bm <= 2 or np.all(m_m[1:] - m_m[:-1] == 1)))))
        if not full_m_range or Bn == 1:
            for j, n in enumerate(n_n):
                n_nmv[j] = self.calculate_optical_pair_density_head(
                    int(n), m_m, kpt1, kpt2, block=block)
            return n_nmv

        # Batched optical limit velocity + head computation
        n0_nmv = self._calculate_optical_pair_velocity_batch(
            n_n, kpt1, kpt2, block=block)
        eps1_n = kpt1.eps_n[n_n - kpt1.n1]
        deps_nm = (eps1_n[:, np.newaxis]
                   - kpt2.eps_n[np.newaxis, m_m - kpt2.n1])
        deps_nm[deps_nm == 0.0] = np.inf
        smallness_nmv = np.abs(-1e-3 * n0_nmv / deps_nm[:, :, np.newaxis])
        inds_nmv = np.logical_and(np.inf > smallness_nmv,
                                  smallness_nmv > 1)
        n0_nmv *= -1.0 / deps_nm[:, :, np.newaxis]
        n0_nmv[inds_nmv] = 0
        n_nmv[:] = n0_nmv
        return n_nmv

    def _calculate_optical_pair_velocity_batch(self, n_n, kpt1, kpt2,
                                               block=False):
        Bn = len(n_n)
        M_full = kpt2.n2 - kpt2.n1
        blockbands = kpt2.nb - kpt2.na
        use_block_gather = block and self.blockcomm.size > 1
        m_dim = kpt2.blocksize if use_block_gather else blockbands
        n0_local = self._get_work_buf('opt_local', (Bn, m_dim, 3), complex)

        bytes_per_band = max(1, int(np.prod(self.gs.gd.N_c)) * 3 * 16)
        bchunk = max(1, min(32, (64 * 1024 * 1024) // bytes_per_band))
        gd = self.gs.gd
        k_v = 2 * np.pi * np.dot(kpt1.k_c, self._inv_cell_T)
        atomdata_a = self.gs.pawdatasets.by_atom

        # Process in contiguous groups aligned with derivative cache blocks
        pos = 0
        while pos < Bn:
            n_first = int(n_n[pos])
            if (self.ut_sKnvR is None
                    or self._deriv_range is None
                    or self._deriv_range[0] != kpt1.s
                    or self._deriv_range[1] != kpt1.K
                    or not (self._deriv_range[2] <= n_first
                            < self._deriv_range[3])):
                c0 = kpt1.n1 + ((n_first - kpt1.n1) // bchunk) * bchunk
                c1 = min(c0 + bchunk, kpt1.n2)
                self.ut_sKnvR = self.calculate_derivatives(kpt1, n1=c0, n2=c1)
                self._deriv_range = (kpt1.s, kpt1.K, c0, c1)
            c0, c1 = self._deriv_range[2], self._deriv_range[3]
            pos_end = pos + 1
            while pos_end < Bn and c0 <= int(n_n[pos_end]) < c1:
                pos_end += 1

            n_sub = n_n[pos:pos_end]
            bn_sub = pos_end - pos
            if blockbands > 0:
                ut_nvR = self.ut_sKnvR[kpt1.s][kpt1.K][n_sub - c0]
                p_dtype = np.result_type(
                    ut_nvR.dtype, kpt2.ut_nR.dtype,
                    *(P.dtype for P in kpt1.P_ani[:1]),
                    *(P.dtype for P in kpt2.P_ani[:1]))
                sub_local = -gd.integrate(ut_nvR, kpt2.ut_nR).transpose(
                    0, 2, 1)
                nt_nm = gd.integrate(kpt1.ut_nR[n_sub - kpt1.na], kpt2.ut_nR)
                sub_flat = np.ascontiguousarray(
                    sub_local.transpose(1, 0, 2).reshape(
                        blockbands, bn_sub * 3),
                    dtype=p_dtype)
                n_idx_sub = n_sub - kpt1.na
                for atomdata, P1_ni, P2_mi in zip(
                        atomdata_a, kpt1.P_ani, kpt2.P_ani):
                    ni = P1_ni.shape[1]
                    if ni == 0:
                        continue
                    P1_sub = np.ascontiguousarray(
                        P1_ni[n_idx_sub], dtype=p_dtype)
                    nabla_flat = np.ascontiguousarray(
                        atomdata.nabla_iiv.reshape(ni, ni * 3), dtype=p_dtype)
                    C_n_iv = (P1_sub @ nabla_flat).reshape(bn_sub, ni, 3)
                    C_nv_i = np.ascontiguousarray(
                        C_n_iv.transpose(0, 2, 1).conj().reshape(
                            bn_sub * 3, ni))
                    P2_c = np.ascontiguousarray(P2_mi, dtype=p_dtype)
                    mmm(1.0, P2_c, 'N', C_nv_i, 'T', 1.0, sub_flat)
                sub_out = sub_flat.reshape(
                    blockbands, bn_sub, 3).transpose(1, 0, 2)
                n0_local[pos:pos_end, :blockbands] = (
                    sub_out
                    + 1j * nt_nm[:, :, np.newaxis]
                    * k_v[np.newaxis, np.newaxis, :])
            pos = pos_end

        if use_block_gather:
            n0_send = self._get_work_buf(
                'opt_send', (kpt2.blocksize, Bn, 3), complex)
            n0_send[:] = n0_local.transpose(1, 0, 2)
            n0_recv = self._get_work_buf(
                'opt_recv',
                (kpt2.blocksize * self.blockcomm.size, Bn, 3),
                complex)
            with self.context.timer('all_gather optical'):
                self.blockcomm.all_gather(n0_send, n0_recv)
            n0_nmv = n0_recv[:M_full].transpose(1, 0, 2)
        else:
            n0_nmv = n0_local

        return -1j * n0_nmv

    @timer('Calculate pair-densities')
    def calculate_pair_density(self, ut1cc_R, C1_aGi, kpt2, qpd, Q_G,
                               block=True):
        """Calculate FFT of pair-densities and add PAW corrections.

        ut1cc_R: 3-d complex ndarray
            Complex conjugate of the periodic part of the left hand side
            wave function.
        C1_aGi: list of ndarrays
            PAW corrections for all atoms.
        kpt2: KPoint object
            Right hand side k-point object.
        qpd: SingleQPWDescriptor
            Plane-wave descriptor for q=k2-k1.
        Q_G: 1-d int ndarray
            Mapping from flattened 3-d FFT grid to 0.5(G+q)^2<ecut sphere.
        """
        dv = qpd.gd.dv
        n_mG = qpd.empty(kpt2.blocksize)
        myblocksize = kpt2.nb - kpt2.na

        if myblocksize > 0:
            use_direct_fft = (
                qpd.gd.comm.size == 1
                and np.dtype(qpd.dtype) == np.complex128
                and getattr(qpd, 'blocksize', None) is None
                and hasattr(qpd, '_get_batch_fftplans')
                and hasattr(qpd, 'max_fft_batch_size'))
            if use_direct_fft:
                max_batch = qpd.max_fft_batch_size()
                if max_batch > 1:
                    plans = qpd._get_batch_fftplans(max_batch)
                else:
                    plans = qpd._get_batch_fftplans(None)
                if not plans.tmp_R.flags.c_contiguous:
                    use_direct_fft = False
            if use_direct_fft:
                if max_batch > 1:
                    tmp_R = plans.tmp_R
                    tmp_Q_2d = plans.tmp_Q.reshape(max_batch, -1)
                else:
                    tmp_R = plans.tmp_R[np.newaxis]
                    tmp_Q_2d = plans.tmp_Q.ravel()[np.newaxis]
                for m0 in range(0, myblocksize, max_batch):
                    m1 = min(m0 + max_batch, myblocksize)
                    cnt = m1 - m0
                    np.multiply(ut1cc_R, kpt2.ut_nR[m0:m1], out=tmp_R[:cnt])
                    with self.context.timer('fft'):
                        if max_batch > 1:
                            plans.fft(cnt)
                        else:
                            plans.fft()
                    n_mG[m0:m1] = tmp_Q_2d[:cnt, Q_G]
            else:
                bchunk = 16
                n_mR_buf = self._get_work_buf(
                    'fft', (min(bchunk, myblocksize), *qpd.gd.N_c), complex)
                for m0 in range(0, myblocksize, bchunk):
                    m1 = min(m0 + bchunk, myblocksize)
                    buf = n_mR_buf[:m1 - m0]
                    np.multiply(ut1cc_R, kpt2.ut_nR[m0:m1], out=buf)
                    with self.context.timer('fft'):
                        n_mG[m0:m1] = qpd.fft_many(buf, 0, Q_G)
            n_mG[:myblocksize] *= dv
        # PAW corrections:
        with self.context.timer('gemm'):
            if myblocksize > 0:
                for C1_Gi, P2_mi in zip(C1_aGi, kpt2.P_ani):
                    P2_c = (P2_mi if (P2_mi.dtype == n_mG.dtype
                                      and P2_mi.flags.c_contiguous)
                            else np.ascontiguousarray(P2_mi, dtype=n_mG.dtype))
                    C1_c = (C1_Gi if (C1_Gi.dtype == n_mG.dtype
                                      and C1_Gi.flags.c_contiguous)
                            else np.ascontiguousarray(C1_Gi, dtype=n_mG.dtype))
                    mmm(1.0, P2_c, 'N', C1_c, 'T', 1.0, n_mG[:myblocksize])

        if not block or self.blockcomm.size == 1:
            return n_mG
        else:
            n_MG = qpd.empty(kpt2.blocksize * self.blockcomm.size)
            with self.context.timer('all_gather'):
                self.blockcomm.all_gather(n_mG, n_MG)
            return n_MG[:kpt2.n2 - kpt2.n1]

    @timer('Optical limit')
    def calculate_optical_pair_velocity(self, n, kpt1, kpt2, block=False):
        # This has the effect of caching at most one kpoint.
        # This caching will be efficient only if we are looping over kpoints
        # in a particular way.
        #
        # It would be better to refactor so this caching is handled explicitly
        # by the caller providing the right thing.
        #
        # See https://gitlab.com/gpaw/gpaw/-/issues/625
        bytes_per_band = max(1, int(np.prod(self.gs.gd.N_c)) * 3 * 16)
        bchunk = max(1, min(32, (64 * 1024 * 1024) // bytes_per_band))
        if (self.ut_sKnvR is None
                or self._deriv_range is None
                or self._deriv_range[0] != kpt1.s
                or self._deriv_range[1] != kpt1.K
                or not (self._deriv_range[2] <= n < self._deriv_range[3])):
            c0 = kpt1.n1 + ((n - kpt1.n1) // bchunk) * bchunk
            c1 = min(c0 + bchunk, kpt1.n2)
            self.ut_sKnvR = self.calculate_derivatives(kpt1, n1=c0, n2=c1)
            self._deriv_range = (kpt1.s, kpt1.K, c0, c1)

        gd = self.gs.gd
        k_v = 2 * np.pi * np.dot(kpt1.k_c, np.linalg.inv(gd.cell_cv).T)

        ut_vR = self.ut_sKnvR[kpt1.s][kpt1.K][n - self._deriv_range[2]]
        atomdata_a = self.gs.pawdatasets.by_atom
        C_avi = [np.dot(atomdata.nabla_iiv.T, P_ni[n - kpt1.na])
                 for atomdata, P_ni in zip(atomdata_a, kpt1.P_ani)]

        blockbands = kpt2.nb - kpt2.na
        n0_mv = np.zeros((kpt2.blocksize, 3), dtype=complex)
        if blockbands > 0:
            p_dtype = np.result_type(
                ut_vR.dtype, kpt2.ut_nR.dtype,
                *(P.dtype for P in kpt1.P_ani[:1]),
                *(P.dtype for P in kpt2.P_ani[:1]))
            n0_paw = np.ascontiguousarray(
                -self.gs.gd.integrate(ut_vR, kpt2.ut_nR).T, dtype=p_dtype)
            nt_m = self.gs.gd.integrate(kpt1.ut_nR[n - kpt1.na], kpt2.ut_nR)

            for C_vi, P_mi in zip(C_avi, kpt2.P_ani):
                P_c = (P_mi if (P_mi.dtype == p_dtype
                                and P_mi.flags.c_contiguous)
                       else np.ascontiguousarray(P_mi, dtype=p_dtype))
                C_c = (C_vi if (C_vi.dtype == p_dtype
                                and C_vi.flags.c_contiguous)
                       else np.ascontiguousarray(C_vi, dtype=p_dtype))
                mmm(1.0, P_c, 'N', C_c, 'C', 1.0, n0_paw)

            n0_mv[:blockbands] = (
                n0_paw + 1j * nt_m[:, np.newaxis] * k_v[np.newaxis, :])

        if block and self.blockcomm.size > 1:
            n0_Mv = np.empty((kpt2.blocksize * self.blockcomm.size, 3),
                             dtype=complex)
            with self.context.timer('all_gather optical'):
                self.blockcomm.all_gather(n0_mv, n0_Mv)
            n0_mv = n0_Mv[:kpt2.n2 - kpt2.n1]

        return -1j * n0_mv

    def calculate_optical_pair_density_head(self, n, m_m, kpt1, kpt2,
                                            block=False):
        # Numerical threshold for the optical limit k dot p perturbation
        # theory expansion:
        threshold = 1

        eps1 = kpt1.eps_n[n - kpt1.n1]
        deps_m = (eps1 - kpt2.eps_n)[m_m - kpt2.n1]
        n0_mv = self.calculate_optical_pair_velocity(n, kpt1, kpt2,
                                                     block=block)

        deps_m = deps_m.copy()
        deps_m[deps_m == 0.0] = np.inf

        smallness_mv = np.abs(-1e-3 * n0_mv / deps_m[:, np.newaxis])
        inds_mv = (np.logical_and(np.inf > smallness_mv,
                                  smallness_mv > threshold))
        n0_mv *= - 1 / deps_m[:, np.newaxis]
        n0_mv[inds_mv] = 0

        return n0_mv

    @timer('Intraband')
    def intraband_pair_density(self, kpt, n_n):
        """Calculate intraband matrix elements of nabla"""
        # Bands and check for block parallelization
        na, nb, n1 = kpt.na, kpt.nb, kpt.n1
        vel_nv = np.zeros((nb - na, 3), dtype=complex)
        assert np.max(n_n) < nb, 'This is too many bands'
        assert np.min(n_n) >= na, 'This is too few bands'

        # Load kpoints
        gd = self.gs.gd
        k_v = 2 * np.pi * np.dot(kpt.k_c, np.linalg.inv(gd.cell_cv).T)
        atomdata_a = self.gs.pawdatasets.by_atom

        # Break bands into degenerate chunks
        degchunks_cn = []  # indexing c as chunk number
        for n in n_n:
            inds_n = np.nonzero(np.abs(kpt.eps_n[n - n1] -
                                       kpt.eps_n) < 1e-5)[0] + n1

            # Has this chunk already been computed?
            oldchunk = any([n in chunk for chunk in degchunks_cn])
            if not oldchunk:
                if not all([ind in n_n for ind in inds_n]):
                    raise RuntimeError(
                        'You are cutting over a degenerate band '
                        'using block parallelization.')
                degchunks_cn.append(inds_n)

        # Calculate matrix elements by diagonalizing each block
        p_dtype = np.result_type(
            kpt.ut_nR.dtype,
            *(P.dtype for P in kpt.P_ani[:1]))
        for ind_n in degchunks_cn:
            deg = len(ind_n)
            ut_nvR = self.gs.gd.zeros((deg, 3), p_dtype)
            vel_nnv = np.zeros((deg, deg, 3), dtype=complex)
            # States are included starting from kpt.na
            ut_nR = kpt.ut_nR[ind_n - na]

            # Get derivatives
            for ind, ut_vR in zip(ind_n, ut_nvR):
                ut_vR[:] = self.make_derivative(kpt.s, kpt.K,
                                                ind, ind + 1)[0]

            # Treat the whole degenerate chunk
            for n in range(deg):
                ut_vR = ut_nvR[n]
                C_avi = [np.dot(atomdata.nabla_iiv.T, P_ni[ind_n[n] - na])
                         for atomdata, P_ni in zip(atomdata_a, kpt.P_ani)]

                nabla0_nv = np.ascontiguousarray(
                    -self.gs.gd.integrate(ut_vR, ut_nR).T, dtype=p_dtype)
                nt_n = self.gs.gd.integrate(ut_nR[n], ut_nR)

                for C_vi, P_ni in zip(C_avi, kpt.P_ani):
                    P_c = np.ascontiguousarray(
                        P_ni[ind_n - na], dtype=p_dtype)
                    C_c = np.ascontiguousarray(C_vi, dtype=p_dtype)
                    mmm(1.0, P_c, 'N', C_c, 'C', 1.0, nabla0_nv)

                vel_nnv[n] = -1j * (
                    nabla0_nv + 1j * nt_n[:, np.newaxis] * k_v[np.newaxis, :])

            for iv in range(3):
                vel, _ = np.linalg.eig(vel_nnv[..., iv])
                vel_nv[ind_n - na, iv] = vel  # Use eigenvalues

        return vel_nv[n_n - na]

    def calculate_derivatives(self, kpt, n1=None, n2=None):
        ut_sKnvR = [{}, {}]
        if n1 is None:
            n1 = kpt.n1
        if n2 is None:
            n2 = kpt.n2
        ut_nvR = self.make_derivative(kpt.s, kpt.K, n1, n2)
        ut_sKnvR[kpt.s][kpt.K] = ut_nvR

        return ut_sKnvR

    @timer('Derivatives')
    def make_derivative(self, s, K, n1, n2):
        gs = self.gs
        ibz2bz = gs.ibz2bz[K]
        U_cc = ibz2bz.U_cc
        A_cv = gs.gd.cell_cv
        M_vv = np.dot(np.dot(A_cv.T, U_cc.T), self._inv_cell_T)
        ik = gs.kd.bz2ibz_k[K]
        assert gs.kd.comm.size == 1
        kpt = gs.kpt_ks[ik][s]
        psit_nG = kpt.psit_nG
        iG_Gv = 1j * gs.pd.get_reciprocal_vectors(q=ik, add_q=False)
        iGM_vG = np.ascontiguousarray((iG_Gv @ M_vv).T)
        ut_dtype = gs.pd.dtype
        ut_nvR = gs.gd.empty((n2 - n1, 3), ut_dtype)
        if n2 <= n1:
            return ut_nvR
        bytes_per_band = max(
            1, int(np.prod(gs.gd.N_c)) * 3 * np.dtype(ut_dtype).itemsize)
        bchunk = max(1, min(32, (64 * 1024 * 1024) // bytes_per_band))
        is_id = bool(
            getattr(ibz2bz, '_is_identity', False)
            and not ibz2bz.time_reversal)
        for b0 in range(n1, n2, bchunk):
            b1 = min(b0 + bchunk, n2)
            bc = b1 - b0
            psit_bG = np.asarray(psit_nG[b0:b1], dtype=complex)
            dpsit_bvG = (psit_bG[:, np.newaxis, :]
                         * iGM_vG[np.newaxis, :, :]).reshape((bc * 3, -1))
            dst_view = ut_nvR[b0 - n1:b1 - n1].reshape((bc * 3, *gs.gd.N_c))
            if is_id:
                gs.pd.ifft_many(dpsit_bvG, ik, out=dst_view)
            else:
                ut_bR = gs.pd.ifft_many(dpsit_bvG, ik)
                ibz2bz.map_pseudo_waves(ut_bR, out=dst_view)

        return ut_nvR


def phase_shifted_fft_indices(k1_c, k2_c, qpd, coordinate_transformation=None):
    """Get phase shifted FFT indices for G-vectors inside the cutoff sphere.

    The output 1D FFT indices Q_G can be used to extract the plane-wave
    components G of the phase shifted Fourier transform

    n_kk'(G+q) = FFT_G[e^(-i[k+q-k']r) n_kk'(r)]

    where n_kk'(r) is some lattice periodic function and the wave vector
    difference k + q - k' is commensurate with the reciprocal lattice.
    """
    N_c = qpd.gd.N_c
    Q_G = qpd.Q_qG[0]
    q_c = qpd.q_c
    if coordinate_transformation:
        q_c = coordinate_transformation(q_c)

    shift_c = k1_c + q_c - k2_c
    assert np.allclose(shift_c.round(), shift_c)
    shift_c = shift_c.round().astype(int)

    if shift_c.any() or coordinate_transformation:
        # Get the 3D FFT grid indices (relative reciprocal space coordinates)
        # of the G-vectors inside the cutoff sphere
        i_cG = np.unravel_index(Q_G, N_c)
        if coordinate_transformation:
            i_cG = coordinate_transformation(i_cG)
        # Shift the 3D FFT grid indices to account for the Bloch-phase shift
        # e^(-i[k+q-k']r)
        i_cG += shift_c[:, np.newaxis]
        # Transform back the FFT grid to 1D FFT indices
        Q_G = np.ravel_multi_index(i_cG, N_c, 'wrap')

    return Q_G


def get_gs_and_context(calc, txt, world, timer, lazy=False):
    """Interface to initialize gs and context from old input arguments.
    Should be phased out in the future!"""
    from gpaw.new.ase_interface import ASECalculator as NewGPAW
    from gpaw.old.calculator import GPAW as OldGPAW

    context = ResponseContext(txt=txt, timer=timer, comm=world)

    if isinstance(calc, (OldGPAW, NewGPAW)):
        assert calc.wfs.world.size == 1
        gs = calc.gs_adapter()
    else:
        gs = ResponseGroundStateAdapter.from_gpw_file(gpw=calc, lazy=lazy)

    return gs, context
