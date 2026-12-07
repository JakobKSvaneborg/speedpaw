import numpy as np

import gpaw.cgpaw as cgpaw
from gpaw.cgpaw import GG_shuffle
from gpaw.response.qpd import SingleQPWDescriptor
from gpaw.response.symmetry import QSymmetries
from gpaw.utilities.blas import mmm


class HeadSymmetryOperators:
    def __init__(self, symmetries, gd):
        self.M_svv = initialize_v_maps(symmetries, gd.cell_cv, gd.icell_cv)
        self.sign_s = symmetries.sign_s
        self.nsym = len(symmetries)

    def symmetrize_wvv(self, A_wvv):
        """Symmetrize chi0_wvv"""
        if A_wvv.size == 0 or (self.nsym == 1 and self.sign_s[0] == 1):
            return
        tmp_wvv = np.zeros_like(A_wvv)
        for M_vv, sign in zip(self.M_svv, self.sign_s):
            M_c = np.asarray(M_vv, dtype=A_wvv.dtype)
            rot = M_c.T @ A_wvv @ M_c
            if sign == 1:
                tmp_wvv += rot
            elif sign == -1:  # transpose head
                tmp_wvv += rot.transpose(0, 2, 1)
        # Overwrite the input
        A_wvv[:] = tmp_wvv * (1.0 / self.nsym)


class BodySymmetryOperators:
    def __init__(self, symmetries, qpd):
        self.G_sG = initialize_G_maps(symmetries, qpd)
        self.sign_s = symmetries.sign_s
        self.nsym = len(symmetries)
        self._G_sG_i32 = np.ascontiguousarray(self.G_sG, dtype=np.int32)
        self._sign_s_i32 = np.ascontiguousarray(self.sign_s, dtype=np.int32)

    def symmetrize_wGG(self, A_wGG):
        """Symmetrize an array in GG'."""
        if len(A_wGG) == 0 or (self.nsym == 1 and self.sign_s[0] == 1):
            return
        batch_fn = getattr(cgpaw, 'symmetrize_wGG_batch', None)
        if (batch_fn is not None
                and isinstance(A_wGG, np.ndarray)
                and A_wGG.ndim == 3
                and A_wGG.dtype == np.complex128
                and A_wGG.dtype.isnative
                and A_wGG.flags.c_contiguous
                and A_wGG.flags.aligned
                and A_wGG.flags.writeable):
            batch_fn(A_wGG, self._G_sG_i32, self._sign_s_i32)
            return
        tmp_GG = np.empty_like(A_wGG[0], order='C')
        inv_nsym = 1.0 / self.nsym
        for A_GG in A_wGG:
            tmp_GG.fill(0.0)
            for G_G, sign in zip(self.G_sG, self.sign_s):
                GG_shuffle(G_G, sign, A_GG, tmp_GG)
            A_GG[:] = tmp_GG * inv_nsym

    # Set up complex frequency alias
    symmetrize_zGG = symmetrize_wGG


class WingSymmetryOperators(HeadSymmetryOperators):
    def __init__(self, symmetries, qpd):
        super().__init__(symmetries, qpd.gd)
        self.G_sG = initialize_G_maps(symmetries, qpd)
        self._G_sG_src = self.G_sG
        self._sign_s_src = self.sign_s
        self._M_svv_src = self.M_svv
        self._G_sG_i32 = np.ascontiguousarray(self.G_sG, dtype=np.int32)
        self._sign_s_i32 = np.ascontiguousarray(self.sign_s, dtype=np.int32)
        self._M_svv_f64 = np.ascontiguousarray(self.M_svv, dtype=np.float64)

    def symmetrize_wxvG(self, A_wxvG):
        """Symmetrize chi0_wxvG"""
        if A_wxvG.size == 0 or (self.nsym == 1 and self.sign_s[0] == 1):
            return
        nw, nx, nv, nG = A_wxvG.shape
        assert nx == 2 and nv == 3
        batch_fn = getattr(cgpaw, 'symmetrize_wGG_batch', None)
        if (batch_fn is not None
                and isinstance(A_wxvG, np.ndarray)
                and A_wxvG.ndim == 4
                and A_wxvG.dtype == np.complex128
                and A_wxvG.dtype.isnative
                and A_wxvG.flags.c_contiguous
                and A_wxvG.flags.aligned
                and A_wxvG.flags.writeable):
            G_sG_i32 = getattr(self, '_G_sG_i32', None)
            if (G_sG_i32 is None or
                    getattr(self, '_G_sG_src', None) is not self.G_sG):
                self._G_sG_src = self.G_sG
                G_sG_i32 = np.ascontiguousarray(self.G_sG, dtype=np.int32)
                self._G_sG_i32 = G_sG_i32
            sign_s_i32 = getattr(self, '_sign_s_i32', None)
            if (sign_s_i32 is None or
                    getattr(self, '_sign_s_src', None) is not self.sign_s):
                self._sign_s_src = self.sign_s
                sign_s_i32 = np.ascontiguousarray(self.sign_s, dtype=np.int32)
                self._sign_s_i32 = sign_s_i32
            M_svv_f64 = getattr(self, '_M_svv_f64', None)
            if (M_svv_f64 is None or
                    getattr(self, '_M_svv_src', None) is not self.M_svv):
                self._M_svv_src = self.M_svv
                M_svv_f64 = np.ascontiguousarray(self.M_svv, dtype=np.float64)
                self._M_svv_f64 = M_svv_f64
            if (G_sG_i32.shape == (self.nsym, nG)
                    and sign_s_i32.shape == (self.nsym,)
                    and M_svv_f64.shape == (self.nsym, 3, 3)):
                batch_fn(A_wxvG, G_sG_i32, sign_s_i32, M_svv_f64)
                return
        # Transpose once to (nG, nw, 2, 3) so G-gathering copies contiguous
        # (nw * 6) rows and the 3x3 M_vv contraction runs as a single zgemm.
        A_Gwxv = np.ascontiguousarray(np.moveaxis(A_wxvG, 3, 0))
        K = nw * 2
        A_flat = A_Gwxv.reshape(nG, K * 3)
        acc = np.zeros((nG, nw, 2, 3), dtype=A_wxvG.dtype)
        acc_2d = acc.reshape(nG * K, 3)
        Gchunk = max(1, min(nG, 512,
                            (32 * 1024 * 1024) // max(1, K * 3 * 16)))
        buf = np.empty((Gchunk, K, 3), dtype=A_wxvG.dtype)
        use_mmm = (A_wxvG.dtype == np.complex128)

        M_cs = np.ascontiguousarray(
            self.sign_s[:, None, None] * self.M_svv, dtype=A_wxvG.dtype)

        def _accum_group(indices):
            for idx in indices:
                G_G = self.G_sG[idx]
                M_c = M_cs[idx]
                for g0 in range(0, nG, Gchunk):
                    g1 = min(g0 + Gchunk, nG)
                    gc = g1 - g0
                    buf_c = buf[:gc]
                    np.take(A_flat, G_G[g0:g1], axis=0,
                            out=buf_c.reshape(gc, K * 3))
                    if use_mmm:
                        mmm(1.0, buf_c.reshape(gc * K, 3), 'N', M_c, 'N',
                            1.0, acc_2d[g0 * K:g1 * K])
                    else:
                        acc_2d[g0 * K:g1 * K] += buf_c.reshape(gc * K, 3) @ M_c

        neg_idx = [i for i, s in enumerate(self.sign_s) if s == -1]
        pos_idx = [i for i, s in enumerate(self.sign_s) if s == 1]

        if neg_idx:
            _accum_group(neg_idx)
            # Swap wing index x=0 <-> x=1 in-place using buf as scratch
            for g0 in range(0, nG, Gchunk):
                g1 = min(g0 + Gchunk, nG)
                gc = g1 - g0
                tmp0 = buf[:gc, :nw, :]
                tmp0[:] = acc[g0:g1, :, 0, :]
                acc[g0:g1, :, 0, :] = acc[g0:g1, :, 1, :]
                acc[g0:g1, :, 1, :] = tmp0

        if pos_idx:
            _accum_group(pos_idx)

        acc *= (1.0 / self.nsym)
        A_wxvG[:] = np.moveaxis(acc, 0, 3)


def initialize_v_maps(symmetries: QSymmetries,
                      cell_cv: np.ndarray,
                      icell_cv: np.ndarray):
    """Calculate cartesian component mapping."""
    return np.array([cell_cv.T @ U_cc.T @ icell_cv
                     for U_cc in symmetries.U_scc])


def initialize_G_maps(symmetries: QSymmetries, qpd: SingleQPWDescriptor):
    """Calculate the Gvector mappings."""
    assert np.allclose(symmetries.q_c, qpd.q_c)
    G_Gv = qpd.get_reciprocal_vectors(add_q=False)
    G_Gc = np.dot(G_Gv, qpd.gd.cell_cv.T / (2.0 * np.pi))
    Q_G = qpd.Q_qG[0]

    nQ = int(np.prod(qpd.gd.N_c))
    G_Q = np.full(nQ, -1, dtype=np.int32)
    G_Q[Q_G] = np.arange(len(Q_G), dtype=np.int32)

    G_sG = []
    for U_cc, sign, shift_c in symmetries:
        iU_cc = np.linalg.inv(U_cc).T
        UG_Gc = np.dot(G_Gc - shift_c, sign * iU_cc)

        assert np.allclose(UG_Gc.round(), UG_Gc)
        UQ_G = np.ravel_multi_index(UG_Gc.round().astype(int).T,
                                    qpd.gd.N_c, 'wrap')

        G_G = G_Q[UQ_G]
        if np.any(G_G < 0):
            raise RuntimeError(
                'Something went wrong: a symmetry operation mapped a '
                'G-vector outside the plane-wave cutoff sphere')
        G_sG.append(G_G)
    return np.array(G_sG)
