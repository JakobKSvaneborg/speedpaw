"""
This file contains several routines to do the non linear
interpolation of poles and residues of respose fuctions
corresponding to the Multipole Approximation (MPA)
developed in the Ref. [1].

The implemented solver is the one based on Pade-Thiele
formula (See App. A of Ref. [1]).

[1] DA. Leon et al, PRB 104, 115157 (2021)
"""
from __future__ import annotations

from typing import no_type_check

import numpy as np
from numpy.linalg import eigvals

from gpaw.cgpaw import evaluate_mpa_poly
from gpaw.typing import Array1D, Array2D, Array3D


def fit_residue_pole_last(
    npr_GG: Array2D, omega_w: Array1D, X_wGG: Array3D, E_GGp: Array3D
) -> Array3D:
    """Fit MPA residues returning C-contiguous ``(nG1, nG2, npols)``."""
    nG1, nG2, npols = E_GGp.shape
    nw = len(omega_w)
    ntot = nG1 * nG2
    if ntot == 0 or npols == 0:
        return np.zeros((nG1, nG2, npols), dtype=np.complex128)

    w2_w = omega_w**2
    E_flat = np.ascontiguousarray(E_GGp, dtype=np.complex128).reshape(
        (ntot, npols))
    npr_flat = np.asarray(npr_GG).reshape(ntot)
    b_flat = np.ascontiguousarray(
        X_wGG.reshape((nw, ntot)).T, dtype=np.complex128)
    R_flat = np.empty((ntot, npols), dtype=np.complex128)

    # Bound A_sub (chunk, nw, npols) + XTX_sub (chunk, npols, npols) <= 16 MiB
    bytes_per_pair = max(1, (nw * npols + npols * npols) * 16)
    chunk = max(1, min(ntot, (16 * 1024 * 1024) // bytes_per_pair))
    p_idx = np.arange(npols)

    for i0 in range(0, ntot, chunk):
        i1 = min(ntot, i0 + chunk)
        E_sub = E_flat[i0:i1]
        E2_sub = E_sub**2
        A_sub = (2.0 * E_sub[:, np.newaxis, :]
                 / (w2_w[np.newaxis, :, np.newaxis]
                    - E2_sub[:, np.newaxis, :]))
        inactive_sub = p_idx[np.newaxis, :] >= npr_flat[i0:i1, np.newaxis]
        A_sub.swapaxes(1, 2)[inactive_sub] = 0.0

        A_H = A_sub.conj().swapaxes(-1, -2)
        temp_sub = np.matmul(A_H, b_flat[i0:i1, :, np.newaxis])[..., 0]
        XTX_sub = np.matmul(A_H, A_sub)

        if npols == 1:
            R_sub = temp_sub / np.where(inactive_sub, 1.0, XTX_sub[..., 0])
            R_sub[inactive_sub] = 0.0
        else:
            XTX_sub[:, p_idx, p_idx] = np.where(
                inactive_sub, 1.0, XTX_sub[:, p_idx, p_idx])
            temp_sub[inactive_sub] = 0.0
            try:
                R_sub = np.linalg.solve(
                    XTX_sub, temp_sub[..., np.newaxis])[..., 0]
            except np.linalg.LinAlgError:
                XTX_pinv = np.linalg.pinv(XTX_sub)
                R_sub = np.matmul(
                    XTX_pinv, temp_sub[..., np.newaxis])[..., 0]
        R_flat[i0:i1] = R_sub

    return R_flat.reshape((nG1, nG2, npols))


def fit_residue(
    npr_GG: Array2D, omega_w: Array1D, X_wGG: Array3D, E_pGG: Array3D
) -> Array3D:
    E_GGp = np.ascontiguousarray(np.moveaxis(E_pGG, 0, -1),
                                 dtype=np.complex128)
    R_GGp = fit_residue_pole_last(npr_GG, omega_w, X_wGG, E_GGp)
    return np.ascontiguousarray(np.moveaxis(R_GGp, -1, 0))


class Solver:
    """
    X(w) is approximated as a sum of poles
    Form of one pole: 2*E*R/(w**2-E**2)
    The input are two w and X(w) for each pole
    The output are E and R coefficients
    """
    def __init__(self, omega_w: Array1D, threshold=1e-5, epsilon=1e-8):
        """
        Parameters
        ----------
        omega_w : Array of complex frequencies set in mpa sampling.
                  The length corresponds to twice the number of poles
        threshold : Threshold for small and too close poles
        epsilon : Precision for positive zero imaginary part of the poles
        """
        assert len(omega_w) % 2 == 0
        self.omega_w = omega_w
        self.npoles = len(omega_w) // 2
        self.threshold = threshold
        self.epsilon = epsilon

    def solve(self, X_wGG):
        """
        X_wGG is any response function evaluated at omega_w
        it returns a tuple of poles and residues (E_pGG, R_pGG)
        where p is the pole index
        """
        raise NotImplementedError

    def solve_pole_last(self, X_wGG):
        """Return poles and residues in pole-last ``(nG1, nG2, p)``."""
        E_pGG, R_pGG = self.solve(X_wGG)
        return (np.ascontiguousarray(np.moveaxis(E_pGG, 0, -1)),
                np.ascontiguousarray(np.moveaxis(R_pGG, 0, -1)))


class SinglePoleSolver(Solver):
    def __init__(self, omega_w: Array1D):
        super().__init__(omega_w=omega_w)

    def solve_pole_last(self, X_wGG: Array3D) -> tuple[Array3D, Array3D]:
        """Interpolate X_wGG using a single pole in ``(G, G', 1)``."""
        assert len(X_wGG) == 2

        omega_w = self.omega_w
        E_GG = ((X_wGG[0, :, :] * omega_w[0]**2 -
                 X_wGG[1, :, :] * omega_w[1]**2) /
                (X_wGG[0, :, :] - X_wGG[1, :, :])
                )  # analytical solution

        E_GG.real = np.abs(E_GG.real)  # physical pole
        E_GG.imag = -np.abs(E_GG.imag)  # correct time ordering
        E_GG[:] = np.emath.sqrt(E_GG)

        mask = E_GG < self.threshold  # null pole
        E_GG[mask] = self.threshold - 1j * self.epsilon

        E_GGp = np.ascontiguousarray(
            E_GG.reshape((*E_GG.shape, 1)), dtype=np.complex128)
        R_GGp = fit_residue_pole_last(
            npr_GG=np.ones(E_GG.shape, dtype=int),
            omega_w=omega_w,
            X_wGG=X_wGG,
            E_GGp=E_GGp)
        return E_GGp, R_GGp

    def solve(self, X_wGG: Array3D) -> tuple[Array2D, Array2D]:
        """
        This interpolates X_wGG using a single pole (E_GG, R_GG)
        """
        E_GGp, R_GGp = self.solve_pole_last(X_wGG)
        return (np.ascontiguousarray(np.moveaxis(E_GGp, -1, 0)),
                np.ascontiguousarray(np.moveaxis(R_GGp, -1, 0)))


class MultipoleSolver(Solver):
    def __init__(self, omega_w: Array1D):
        super().__init__(omega_w=omega_w)

    def solve_pole_last(self, X_wGG: Array3D) -> tuple[Array3D, Array3D]:
        """Interpolate X_wGG in pole-last ``(nG1, nG2, npols)`` layout."""
        assert len(X_wGG) == 2 * self.npoles
        E_GGp, npr_GG = pade_solve(X_wGG, self.omega_w**2)
        R_GGp = fit_residue_pole_last(npr_GG, self.omega_w, X_wGG, E_GGp)
        return E_GGp, R_GGp

    def solve(self, X_wGG: Array3D) -> tuple[Array3D, Array3D]:
        """
        This interpolates X_wGG using a sveral poles (E_pGG, R_pGG)
        """
        E_GGp, R_GGp = self.solve_pole_last(X_wGG)
        return (np.ascontiguousarray(np.moveaxis(E_GGp, -1, 0)),
                np.ascontiguousarray(np.moveaxis(R_GGp, -1, 0)))


def RESolver(omega_w: Array1D):
    assert len(omega_w) % 2 == 0
    npoles = len(omega_w) / 2
    assert npoles > 0
    if npoles == 1:
        return SinglePoleSolver(omega_w)
    else:
        return MultipoleSolver(omega_w)


def mpa_cond_vectorized(
    npols: int, z_w: Array1D, E_GGp: Array3D, pole_resolution: float = 1e-5
) -> tuple[Array3D, Array2D]:
    wmax = np.max(np.real(np.emath.sqrt(z_w))) * 1.5

    E_GGp = np.emath.sqrt(E_GGp)
    args = np.abs(E_GGp.real), np.abs(E_GGp.imag)
    E_GGp = np.maximum(*args) - 1j * np.minimum(*args)
    E_GGp.sort(axis=2)  # Sort according to real part

    for i in range(npols):
        out_poles_GG = ((E_GGp[:, :, i].real > wmax) |
                        ~np.isfinite(E_GGp[:, :, i]))
        E_GGp[out_poles_GG, i] = 2 * wmax - 0.01j
        for j in range(i + 1, npols):
            diff = E_GGp[:, :, j].real - E_GGp[:, :, i].real
            equal_poles_GG = diff < pole_resolution
            if np.sum(equal_poles_GG.ravel()):
                break

            # if the poles are to close, move them to the end, set value
            # to sort to the end of array (e.g., 2x wmax)
            E_GGp[:, :, j] = np.where(
                equal_poles_GG,
                (E_GGp[:, :, j].real + E_GGp[:, :, i].real) / 2
                + 1j * np.maximum(E_GGp[:, :, i].imag, E_GGp[:, :, j].imag),
                E_GGp[:, :, j])
            E_GGp[equal_poles_GG, i] = 2 * wmax - 0.01j

    E_GGp.sort(axis=2)  # Sort according to real part

    npr_GG = np.sum(E_GGp.real < wmax, axis=2)
    return E_GGp, npr_GG


@no_type_check
def pade_solve(X_wGG: Array3D, z_w: Array1D) -> tuple[Array3D, Array2D]:
    nw, nG1, nG2 = X_wGG.shape
    npols = nw // 2
    if nG1 == 0 or nG2 == 0 or npols == 0:
        return (np.empty((nG1, nG2, npols), dtype=np.complex128),
                np.zeros((nG1, nG2), dtype=int))
    nm = npols + 1
    ntot = nG1 * nG2
    X_flat = np.ascontiguousarray(
        X_wGG.reshape((nw, ntot)).T, dtype=np.complex128)
    b_flat = np.empty((ntot, nm), dtype=np.complex128)

    bytes_per = max(1, (nw + 3 * nm) * 16)
    chunk = max(1, min(ntot, (32 * 1024 * 1024) // bytes_per))
    c_buf = np.empty((chunk, nw), dtype=np.complex128)
    b0_buf = np.empty((chunk, nm), dtype=np.complex128)
    b1_buf = np.empty((chunk, nm), dtype=np.complex128)
    b2_buf = np.empty((chunk, nm), dtype=np.complex128)

    for p0 in range(0, ntot, chunk):
        p1 = min(p0 + chunk, ntot)
        m = p1 - p0
        c_cur = c_buf[:m]
        c_cur[:] = X_flat[p0:p1]
        b0 = b0_buf[:m]
        b1 = b1_buf[:m]
        b2 = b2_buf[:m]
        b0.fill(0.0)
        b0[:, 0] = 1.0
        b1.fill(0.0)
        b1[:, 0] = 1.0

        for i in range(1, 2 * npols):
            current_z = z_w[i - 1]
            with np.errstate(divide='ignore', invalid='ignore'):
                c_cur[:, i:] = (
                    (c_cur[:, i - 1:i] - c_cur[:, i:])
                    / ((z_w[i:] - current_z) * c_cur[:, i:]))

            c_i = c_cur[:, i:i + 1]
            b2[:] = b0
            b2 -= current_z * c_i * b1
            b2[:, 1:] += c_i * b1[:, :-1]
            b0, b1, b2 = b2, b0, b1

        with np.errstate(divide='ignore', invalid='ignore'):
            b0 /= b0[:, -1:]
        b_flat[p0:p1] = b0

    b_GGm = b_flat.reshape((nG1, nG2, nm))

    def _companion_eigvals(b_sub):
        n_sub = len(b_sub)
        if n_sub == 0:
            return np.empty((0, npols), dtype=np.complex128)
        out = np.full((n_sub, npols), np.nan + 0j, dtype=np.complex128)
        finite = np.all(np.isfinite(b_sub), axis=1)
        idx = np.flatnonzero(finite)
        if len(idx) == 0:
            return out
        b_fin = b_sub[idx]
        n_fin = len(b_fin)
        bytes_per = max(1, npols * npols * 16)
        chunk = max(1, (64 * 1024 * 1024) // bytes_per)
        if n_fin <= chunk:
            companion = np.zeros((n_fin, npols, npols), dtype=np.complex128)
            companion.reshape((n_fin, -1))[:, npols::npols + 1] = 1.0
            companion[:, :, -1] = -b_fin[:, :npols]
            out[idx] = eigvals(companion)
            return out
        for i0 in range(0, n_fin, chunk):
            i1 = min(n_fin, i0 + chunk)
            m = i1 - i0
            companion = np.zeros((m, npols, npols), dtype=np.complex128)
            companion.reshape((m, -1))[:, npols::npols + 1] = 1.0
            companion[:, :, -1] = -b_fin[i0:i1, :npols]
            out[idx[i0:i1]] = eigvals(companion)
        return out

    if 1 <= npols <= 16 and nG1 > 0 and nG2 > 0:
        try:
            E_GGp = np.empty((nG1, nG2, npols), dtype=np.complex128)
            fallback_GG = np.empty((nG1, nG2), dtype=np.uint8)
            evaluate_mpa_poly(np.ascontiguousarray(b_GGm), E_GGp, fallback_GG)
            if np.any(fallback_GG):
                mask = fallback_GG.astype(bool)
                E_GGp[mask] = _companion_eigvals(b_GGm[mask])
        except (NotImplementedError, TypeError):
            E_GGp = _companion_eigvals(
                b_GGm.reshape((-1, nm))).reshape((nG1, nG2, npols))
    else:
        E_GGp = _companion_eigvals(
            b_GGm.reshape((-1, nm))).reshape((nG1, nG2, npols))

    E_GGp, npr_GG = mpa_cond_vectorized(npols=npols, z_w=z_w, E_GGp=E_GGp)
    return E_GGp, npr_GG
