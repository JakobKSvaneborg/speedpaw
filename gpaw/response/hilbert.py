import numpy as np

from gpaw.utilities.blas import mmm


class HilbertTransform:
    def __init__(self, omega_w, eta, timeordered=False, gw=False,
                 blocksize=500):
        """Analytic Hilbert transformation using linear interpolation.

        Hilbert transform::

           oo
          /           1                1
          |dw' (-------------- - --------------) S(w').
          /     w - w' + i eta   w + w' + i eta
          0

        With timeordered=True, you get::

           oo
          /           1                1
          |dw' (-------------- - --------------) S(w').
          /     w - w' - i eta   w + w' + i eta
          0

        With gw=True, you get::

           oo
          /           1                1
          |dw' (-------------- + --------------) S(w').
          /     w - w' + i eta   w + w' + i eta
          0

        """

        self.blocksize = blocksize

        if timeordered:
            self.H_ww = self.H(omega_w, -eta) + self.H(omega_w, -eta, -1)
        elif gw:
            self.H_ww = self.H(omega_w, eta) - self.H(omega_w, -eta, -1)
        else:
            self.H_ww = self.H(omega_w, eta) + self.H(omega_w, -eta, -1)

    def H(self, o_w, eta, sign=1):
        """Calculate transformation matrix.

        With s=sign (+1 or -1)::

                        oo
                       /       dw'
          X (w, eta) = | ---------------- S(w').
           s           / s w - w' + i eta
                       0

        Returns H_ij so that X_i = np.dot(H_ij, S_j), where::

            X_i = X (omega_w[i]) and S_j = S(omega_w[j])
                   s
        """

        nw = len(o_w)
        H_ij = np.zeros((nw, nw), complex)
        if nw <= 1:
            return H_ij
        do_j = o_w[1:] - o_w[:-1]
        rchunk = 256
        for i0 in range(0, nw, rchunk):
            i1 = min(i0 + rchunk, nw)
            d_ij = o_w[np.newaxis, :] - (sign * o_w[i0:i1])[:, np.newaxis]
            y_ij = (1j * np.arctan(d_ij / eta)
                    + 0.5 * np.log(d_ij**2 + eta**2))
            dy_ij = (y_ij[:, 1:] - y_ij[:, :-1]) / do_j[np.newaxis, :]
            H_ij[i0:i1, :-1] = 1 - (d_ij[:, 1:] - 1j * eta) * dy_ij
            H_ij[i0:i1, 1:] -= 1 - (d_ij[:, :-1] - 1j * eta) * dy_ij
        return H_ij

    def __call__(self, S_wx):
        """Inplace transform"""
        B_wx = S_wx.reshape((len(S_wx), -1))
        nw, nx = B_wx.shape
        tmp_wx = np.zeros((nw, min(nx, self.blocksize)), complex)
        for x in range(0, nx, self.blocksize):
            b_wx = B_wx[:, x:x + self.blocksize]
            c_wx = tmp_wx[:, :b_wx.shape[1]]
            mmm(1.0, self.H_ww, 'N', b_wx, 'N', 0.0, c_wx)
            b_wx[:] = c_wx


class GWHilbertTransforms:
    """Helper class which wraps two transforms using contiguous array.

    (This slightly speeds up things.)"""
    def __init__(self, omega_w, eta, blocksize=500):
        self.htp = htp = HilbertTransform(omega_w, eta, gw=True,
                                          blocksize=blocksize)
        self.htm = htm = HilbertTransform(omega_w, -eta, gw=True,
                                          blocksize=blocksize)
        self._stacked_H_nww = np.array([htp.H_ww, htm.H_ww])
        self.blocksize = blocksize

    def __call__(self, A_wGG):
        # (Note: This effectively duplicates the Hilbert call)
        nw = len(A_wGG)
        H_xw = np.ascontiguousarray(self._stacked_H_nww.reshape(-1, nw))
        A_wy = A_wGG.reshape(nw, -1)
        nx = A_wy.shape[1]
        tmp_xy = np.empty((H_xw.shape[0], nx), complex)
        for x in range(0, nx, self.blocksize):
            b_wy = np.ascontiguousarray(A_wy[:, x:x + self.blocksize])
            c_xy = tmp_xy[:, x:x + self.blocksize]
            mmm(1.0, H_xw, 'N', b_wy, 'N', 0.0, c_xy)
        return tmp_xy.reshape((2, *A_wGG.shape))
