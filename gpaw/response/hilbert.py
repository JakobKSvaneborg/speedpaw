from collections import OrderedDict
import math

import numpy as np

from gpaw.utilities.blas import mmm

_MAX_HILBERT_CACHE_BYTES = 128 * 1024 * 1024
_MAX_HILBERT_CACHE_ENTRIES = 16
_HILBERT_H_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_hilbert_cache_bytes = 0
_GW_STACKED_H_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_gw_stacked_cache_bytes = 0


def _hilbert_key(omega_w, eta, timeordered: bool, gw: bool) -> tuple:
    o_arr = np.ascontiguousarray(omega_w)
    eta_f = float(eta)
    return (o_arr.shape, o_arr.dtype.str, o_arr.tobytes(),
            eta_f, math.copysign(1.0, eta_f), bool(timeordered), bool(gw))


def _cache_get(cache: OrderedDict, key: tuple):
    arr = cache.get(key)
    if arr is not None:
        cache.move_to_end(key)
    return arr


def _cache_put_hilbert(key: tuple, arr: np.ndarray) -> None:
    global _hilbert_cache_bytes
    nbytes = int(arr.nbytes)
    if nbytes > _MAX_HILBERT_CACHE_BYTES:
        return
    arr.setflags(write=False)
    old = _HILBERT_H_CACHE.pop(key, None)
    if old is not None:
        _hilbert_cache_bytes -= int(old.nbytes)
    while _HILBERT_H_CACHE and (
            _hilbert_cache_bytes + nbytes > _MAX_HILBERT_CACHE_BYTES
            or len(_HILBERT_H_CACHE) >= _MAX_HILBERT_CACHE_ENTRIES):
        _, evicted = _HILBERT_H_CACHE.popitem(last=False)
        _hilbert_cache_bytes -= int(evicted.nbytes)
    _HILBERT_H_CACHE[key] = arr
    _hilbert_cache_bytes += nbytes


def _cache_put_gw_stacked(key: tuple, arr: np.ndarray) -> None:
    global _gw_stacked_cache_bytes
    nbytes = int(arr.nbytes)
    if nbytes > _MAX_HILBERT_CACHE_BYTES:
        return
    arr.setflags(write=False)
    old = _GW_STACKED_H_CACHE.pop(key, None)
    if old is not None:
        _gw_stacked_cache_bytes -= int(old.nbytes)
    while _GW_STACKED_H_CACHE and (
            _gw_stacked_cache_bytes + nbytes > _MAX_HILBERT_CACHE_BYTES
            or len(_GW_STACKED_H_CACHE) >= _MAX_HILBERT_CACHE_ENTRIES):
        _, evicted = _GW_STACKED_H_CACHE.popitem(last=False)
        _gw_stacked_cache_bytes -= int(evicted.nbytes)
    _GW_STACKED_H_CACHE[key] = arr
    _gw_stacked_cache_bytes += nbytes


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

        use_cache = (type(self).H is HilbertTransform.H)
        key = (_hilbert_key(omega_w, eta, timeordered, gw)
               if use_cache else None)
        cached = (_cache_get(_HILBERT_H_CACHE, key)
                  if key is not None else None)
        if cached is not None:
            self.H_ww = cached
            return

        if timeordered:
            H_ww = self.H(omega_w, -eta) + self.H(omega_w, -eta, -1)
        elif gw:
            H_ww = self.H(omega_w, eta) - self.H(omega_w, -eta, -1)
        else:
            H_ww = self.H(omega_w, eta) + self.H(omega_w, -eta, -1)

        if key is not None:
            _cache_put_hilbert(key, H_ww)
        self.H_ww = H_ww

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
        if nw == 0 or nx == 0:
            return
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
        key = _hilbert_key(omega_w, eta, False, True)
        stacked = _cache_get(_GW_STACKED_H_CACHE, key)
        if stacked is None:
            stacked = np.ascontiguousarray([htp.H_ww, htm.H_ww])
            _cache_put_gw_stacked(key, stacked)
        self._stacked_H_nww = stacked
        self.blocksize = blocksize

    def _transform_columns(self, A_wy, H_xw, xchunk, out_p, out_m):
        nw, nx = A_wy.shape
        b_buf = np.empty(nw * xchunk, dtype=complex)
        c_buf = np.empty(2 * nw * xchunk, dtype=complex)
        for x in range(0, nx, xchunk):
            xc = min(xchunk, nx - x)
            b_wy = b_buf[:nw * xc].reshape(nw, xc)
            b_wy[:] = A_wy[:, x:x + xc]
            c_xy = c_buf[:2 * nw * xc].reshape(2 * nw, xc)
            mmm(1.0, H_xw, 'N', b_wy, 'N', 0.0, c_xy)
            out_p[:, x:x + xc] = c_xy[:nw]
            out_m[:, x:x + xc] = c_xy[nw:]

    def __call__(self, A_wGG):
        # (Note: This effectively duplicates the Hilbert call)
        nw = len(A_wGG)
        if nw == 0 or A_wGG.size == 0:
            return np.empty((2, *A_wGG.shape), dtype=complex)
        H_xw = np.ascontiguousarray(self._stacked_H_nww.reshape(-1, nw))
        A_wy = A_wGG.reshape(nw, -1)
        nx = A_wy.shape[1]
        xchunk = max(1, min(self.blocksize, nx,
                            (64 * 1024 * 1024) // max(1, 3 * nw * 16)))
        out = np.empty((2, nw, nx), dtype=complex)
        self._transform_columns(A_wy, H_xw, xchunk, out[0], out[1])
        return out.reshape((2, *A_wGG.shape))

    def transform_inplace_pair(self, W_WgG):
        """Transform W_WgG into (H_plus(W), H_minus(W)) reusing W_WgG."""
        nw = len(W_WgG)
        if nw == 0 or W_WgG.size == 0:
            return W_WgG, np.empty_like(W_WgG)
        H_xw = np.ascontiguousarray(self._stacked_H_nww.reshape(-1, nw))
        W_wy = W_WgG.reshape(nw, -1)
        nx = W_wy.shape[1]
        xchunk = max(1, min(self.blocksize, nx,
                            (64 * 1024 * 1024) // max(1, 3 * nw * 16)))
        Hm_WgG = np.empty_like(W_WgG)
        Hm_wy = Hm_WgG.reshape(nw, -1)
        self._transform_columns(W_wy, H_xw, xchunk, W_wy, Hm_wy)
        return W_WgG, Hm_WgG
