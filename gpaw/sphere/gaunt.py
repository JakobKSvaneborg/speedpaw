from __future__ import annotations

from math import pi

import numpy as np

from gpaw.typing import Array3D, Array4D

_gaunt: dict[int, np.ndarray] = {}
_nabla: dict[int, np.ndarray] = {}
_super_gaunt: dict[int, np.ndarray] = {}


def _build_monomial_basis(YL_slice):
    """Build coefficient matrix C_{L,m} and exponent arrays for YL_slice."""
    monomials: dict[tuple[int, int, int], int] = {}
    for terms in YL_slice:
        for _, n in terms:
            key = (int(n[0]), int(n[1]), int(n[2]))
            if key not in monomials:
                monomials[key] = len(monomials)
    M = len(monomials)
    C = np.zeros((len(YL_slice), M), dtype=float)
    for L, terms in enumerate(YL_slice):
        for c, n in terms:
            C[L, monomials[(int(n[0]), int(n[1]), int(n[2]))]] += c
    exps = np.array(list(monomials.keys()), dtype=np.int32)
    if M == 0:
        exps = np.zeros((0, 3), dtype=np.int32)
    return C, exps


def gaunt(lmax: int = 2) -> Array3D:
    r"""Gaunt coefficients

    :::

         ^      ^     -- L      ^
      Y (r)  Y (r) =  > G    Y (r)
       L      L       -- L L  L
        1      2      L   1 2
    """

    if lmax in _gaunt:
        return _gaunt[lmax]

    Lmax = (lmax + 1)**2
    L2max = (2 * lmax + 1)**2

    # If a larger lmax is already cached, slice from it directly (copy
    # avoids aliasing if callers mutate).
    for cached_l, cached_G in _gaunt.items():
        if cached_l > lmax:
            G_LLL = cached_G[:Lmax, :L2max, :L2max].copy()
            _gaunt[lmax] = G_LLL
            return G_LLL

    from gpaw.sphere.spherical_harmonics import YL, g

    C1, e1 = _build_monomial_basis(YL[:Lmax])
    C2, e2 = _build_monomial_basis(YL[:L2max])

    M1 = len(e1)
    M2 = len(e2)
    sx = e1[:, None, None, 0] + e2[None, :, None, 0] + e2[None, None, :, 0]
    sy = e1[:, None, None, 1] + e2[None, :, None, 1] + e2[None, None, :, 1]
    sz = e1[:, None, None, 2] + e2[None, :, None, 2] + e2[None, None, :, 2]

    even = ((sx | sy | sz) & 1) == 0
    W = np.zeros((M1, M2, M2), dtype=float)
    hx = sx[even] >> 1
    hy = sy[even] >> 1
    hz = sz[even] >> 1
    g_arr = np.asarray(g, dtype=float)
    W[even] = (
        (2.0 * pi) * g_arr[hx] * g_arr[hy] * g_arr[hz] /
        g_arr[1 + hx + hy + hz]
    )

    T = (C1 @ W.reshape(M1, M2 * M2)).reshape(Lmax, M2, M2)
    G_LLL = np.matmul(C2, np.matmul(T, C2.T))
    _gaunt[lmax] = G_LLL
    return G_LLL


def nabla(lmax: int = 2) -> Array3D:
    """Create the array of derivative integrals.

    :::

      /  ^    ^   1-l' d   l'    ^
      | dr Y (r) r     --[r  Y  (r)]
      /     L           _     L'
                       dr
    """

    if lmax in _nabla:
        return _nabla[lmax]

    Lmax = (lmax + 1)**2
    from gpaw.sphere.spherical_harmonics import YL, gam
    Y_LLv = np.zeros((Lmax, Lmax, 3))
    # Insert new values
    for L1 in range(Lmax):
        for L2 in range(Lmax):
            for v in range(3):
                r = 0.0
                for c1, n1 in YL[L1]:
                    for c2, n2 in YL[L2]:
                        n = [0, 0, 0]
                        n[0] = n1[0] + n2[0]
                        n[1] = n1[1] + n2[1]
                        n[2] = n1[2] + n2[2]
                        if n2[v] > 0:
                            # apply derivative
                            n[v] -= 1
                            # add integral
                            r += n2[v] * c1 * c2 * gam(n[0], n[1], n[2])
                Y_LLv[L1, L2, v] = r
    _nabla[lmax] = Y_LLv
    return Y_LLv


def super_gaunt(lmax: int = 2) -> Array4D:
    r"""Product of two Gaunt coefficients.

    This gives the coefficients to contractions of three spherical harmonics:
                        __
       ˰     ˰     ˰    \   L       ˰
    Y (r) Y (r) Y (r) = /  G      Y (r)
     L     L     L      ‾‾  L L L  L
      1     2     3     L    1 2 3

    where:
              __
     L        \   L'    L
    G       = /  G     G
     L L L    ‾‾  L L   L' L
      1 2 3   L'   1 2      3
    """
    if lmax in _super_gaunt:
        return _super_gaunt[lmax]

    G1_LLL = gaunt(lmax)
    G2_LLL = gaunt(2 * lmax)

    Lmax1 = G1_LLL.shape[0]  # l=0 to l=lmax
    Lmax2 = G2_LLL.shape[0]  # l=0 to l=2*lmax
    G_LLLL = np.einsum('ijk,klm->ijlm',
                       G1_LLL[:, :Lmax1],
                       G2_LLL[:, :Lmax2])

    _super_gaunt[lmax] = G_LLLL
    return G_LLLL
