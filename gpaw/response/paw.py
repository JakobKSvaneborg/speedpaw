from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import spherical_jn

import gpaw
from gpaw.atom.radialgd import RadialGridDescriptor
from gpaw.ffbt import rescaled_fourier_bessel_transform
from gpaw.mpi import normalize_communicator
from gpaw.response.pw_parallelization import Blocks1D
from gpaw.sphere.gaunt import gaunt, super_gaunt
from gpaw.sphere.rshe import RealSphericalHarmonicsExpansion
from gpaw.sphere.spherical_harmonics import Y
from gpaw.spline import Spline
from gpaw.utilities.blas import mmm

# Important note: The test suite monkeypatches this value to 2**10 so
# you may get different results in tests and production until we
# implement a better solution (e.g. generating setup-dependent radial_points).
#
# The motivation for lowering to 2**10 in tests is that many tests
# take 3-4 times longer if we do not.
#
# See https://gitlab.com/gpaw/gpaw/-/issues/984
DEFAULT_RADIAL_POINTS = 2**12


@dataclass
class LeanPAWDataset:
    rgd: RadialGridDescriptor
    l_j: np.ndarray
    rcut_j: np.ndarray
    phit_jg: np.ndarray
    phi_jg: np.ndarray
    # Number of radial points in spline interpolation
    radial_points: int | None = None

    def __post_init__(self):
        if self.radial_points is None:
            # We assign this late due to monkeypatch in testing
            self.radial_points = DEFAULT_RADIAL_POINTS

        # Number of basis functions
        self.ni = np.sum([2 * l + 1 for l in self.l_j])
        # Maximum angular momentum index l
        self.lmax = np.max(self.l_j)
        # Grid cutoff to create spline representation
        self.gcut2 = self.rgd.ceil(2 * max(self.rcut_j))

        # Set up cache
        self.dn_g_cache = {}
        self.dn_kspline_cache = {}

    def dn_kspline(self, j1: int, j2: int, l: int):
        """Get spline representation of Δn_jj'l(k)."""
        if (j1, j2, l) not in self.dn_kspline_cache:
            dn_g = self.get_pair_density_correction(j1, j2)
            self.dn_kspline_cache[j1, j2, l] = \
                self.rescaled_fourier_bessel_transform(dn_g, l)
        return self.dn_kspline_cache[j1, j2, l]

    def get_pair_density_correction(self, j1: int, j2: int):
        """Get Δn_jj'(r), while keeping the newest correction cached."""
        if (j1, j2) not in self.dn_g_cache:
            self.dn_g_cache = {}  # keep only one density in cache
            self.dn_g_cache[j1, j2] = self.calculate_pair_density_correction(
                j1, j2)
        return self.dn_g_cache[j1, j2]

    def calculate_pair_density_correction(self, j1, j2):
        """Calculate the pair density PAW correction for two partial waves.
                               ˷     ˷
        Δn (r) = φ (r) φ (r) - φ (r) φ (r)
          jj'     j     j'      j     j'
        """
        # (Real) radial functions for the partial waves
        phi_jg = self.phi_jg
        phit_jg = self.phit_jg
        return phi_jg[j1] * phi_jg[j2] - phit_jg[j1] * phit_jg[j2]

    def rescaled_fourier_bessel_transform(self, f_g, l):
        """Calculate the rescaled Fourier Bessel transform f_l(k)

                    rc
                4π  ⌠  2
        f (k) = ‾‾‾ ⎪ r dr j (kr) f(r)
         l      k^l ⌡       l
                    0
        """
        # First, we make a spline representation of the radial function f(r),
        # which is rescaled by a factor of r^-l by the radial grid descriptor:
        spline = self.rgd.spline(
            f_g[:self.gcut2], l=l, points=self.radial_points)
        # Once rescaled by r^-l, we can use the gpaw.ffbt module to Fast
        # Fourier Bessel Transform the radial spline r^-l f(r) and obtain
        # f_l(k) in a reciprocal spline representation
        kspline = rescaled_fourier_bessel_transform(
            spline, N=4 * self.radial_points)
        # Since this procedures hinges on a series of hardcoded parameters, we
        # return a self-testing version of the spline. If someone wants to run
        # calculations without dynamic testing of the FFBT methodology (i.e.
        # in an "unprotected" mode), simply return the bare `kspline` here.
        return SelfTestingKSpline(self.rgd, f_g, kspline)


class SelfTestingKSpline(Spline):
    """Self-testing reciprocal spline representation, f_l(k)."""

    def __init__(self, rgd, f_g, spline: Spline):
        # Store original real-space representation of the radial function f(r)
        self.rgd = rgd
        self.f_g = f_g
        super().__init__(spline.spline)

    def map(self, k_G):
        self.test_spline_representation(k_G)
        return super().map(k_G)

    def test_spline_representation(self, k_G):
        """Test validity of the FFBT implementation on input domain.

        At present, LeanPAWDataset's FFBT implementation relies on a range of
        hardcoded parameters, which are not guaranteed to work for all cases.

        In particular, the uniform radial grid used for the FFBT is defined
        through the `rcut` and `N` parameters in
        `rescaled_fourier_bessel_transform()`
        where the former is hardcoded inside the function itself.

        Furthermore, the `points` parameter to `rgd.spline()` controls the
        fidelity of the interpolation between nonlinear and equidistant radial
        grids needed to make use of the FFBT algorithm.

        To make a generally reliable implementation, one would need to control
        all of these parameters based on the setup, e.g. the nonlinear radial
        grid spacing. In doing so, one should be mindful that the `rcut`
        parameter defines the reciprocal grid spacing of the kspline and that
        `N` controls the range of the reciprocal space domain.

        For now, we simply check that the requested plane waves are within the
        computed k-range of the FFBT and check that the resulting transforms
        match a manual calculation at a few selected K-vectors.
        """
        if len(k_G) == 0:
            return
        kmax = np.max(k_G)
        assert kmax <= self.get_cutoff()

        if not gpaw.debug:
            return

        # Manual calculation at finite k
        k_k = np.array([kmax, np.average(k_G)])
        f_k = 4 * np.pi * fourier_bessel_transform(
            np.array(k_k), self.l, self.rgd, self.f_g)
        # Manual calculation at k=0
        if self.l == 0:  # Vanishes for l>0
            k_k = np.append(k_k, [0.])
            f_k = np.append(f_k, [self.rgd.integrate(self.f_g)])
        # FFBT calculation
        myf_k = k_k**self.l * super().map(k_k)
        assert np.allclose(myf_k, f_k, rtol=1e-2, atol=1e-3), \
            f'FFBT mismatch: {myf_k}, {f_k}'


def calculate_pair_density_correction(qG_Gv: np.ndarray, *,
                                      pawdata: LeanPAWDataset):
    r"""Calculate the atom-centered PAW correction to the pair density.
                                                      ˍ
    The atom-centered pair density correction tensor, Q_aii', is defined as the
    atom-centered Fourier transform

    ˍ             /                                     ˷         ˷
    Q_aii'(G+q) = | dr e^-i(G+q)r [φ_ai^*(r) φ_ai'(r) - φ_ai^*(r) φ_ai'(r)]
                  /

    evaluated with the augmentation sphere center at the origin. The full pair
    density correction tensor is then given by
                                  ˍ
    Q_aii'(G+q) = e^(-i[G+q].R_a) Q_aii'(G+q)

    Expanding the plane wave coefficient into real spherical harmonics and
    spherical Bessel functions, the correction can split into angular and
    radial contributions

                    l
                __  __
                \   \      l  m ˰   m,m_i,m_i'
    Q_aii'(K) = /   /  (-i)  Y (K) g
                ‾‾  ‾‾        l     l,l_i,l_i'
                l  m=-l
                            rc
                            /                    a     a      ˷a    ˷a
                       × 4π | r^2 dr j_l(|K|r) [φ (r) φ (r) - φ (r) φ (r)]
                            /                    j_i   j_i'    j_i   j_i'
                            0

    where K = G+q and g denotes the Gaunt coefficients.

    For more information, see [PRB 103, 245110 (2021)]. In particular, it
    should be noted that the partial waves themselves are defined via real
    spherical harmonics and radial functions φ_j from the PAW setups:

     a       m_i ˰   a
    φ (r) = Y   (r) φ (r)
     i       l_i     j_i
    """
    ni = pawdata.ni  # Number of partial waves
    l_j = pawdata.l_j  # l-index for each radial function index j
    G_LLL = gaunt(pawdata.lmax)

    # Initialize correction tensor
    npw = qG_Gv.shape[0]
    Qbar_Gii = np.zeros((npw, ni, ni), dtype=complex)
    if npw == 0:
        return Qbar_Gii

    # K-vector norm and hoisted solid harmonics |K|^l Y_lm(K)
    k_G = np.linalg.norm(qG_Gv, axis=1)
    nL = (2 * pawdata.lmax + 1)**2
    klY_LG = np.empty((nL, npw), dtype=float)
    for L in range(nL):
        klY_LG[L] = Y(L, *qG_Gv.T)

    # Offsets for partial wave index i per radial function j
    i_offsets = np.zeros(len(l_j), dtype=int)
    for j in range(1, len(l_j)):
        i_offsets[j] = i_offsets[j - 1] + 2 * l_j[j - 1] + 1

    # Loop of radial function indices for partial waves i and i' (symmetric)
    for j1, l1 in enumerate(l_j):
        i1_s = i_offsets[j1]
        i1_e = i1_s + 2 * l1 + 1
        L1_s = l1**2
        L1_e = (l1 + 1)**2
        for j2 in range(j1, len(l_j)):
            l2 = l_j[j2]
            i2_s = i_offsets[j2]
            i2_e = i2_s + 2 * l2 + 1
            L2_s = l2**2
            L2_e = (l2 + 1)**2
            # Sample l according to the Gaunt coefficient selection rules, see
            # e.g. gpaw.test.test_gaunt
            for l in range(abs(l1 - l2), l1 + l2 + 1, 2):
                # Calculate the spherical Fourier-Bessel transform
                #                  rc
                #              4π  /
                # Δn_jj'l(k) = ‾‾‾ | r^2 dr j_l(kr) Δn_jj'(r)
                #              k^l /
                #                  0
                # To evaluate the radial integral efficiently, we rely on the
                # Fast Fourier Bessel Transform (FFBT) algorithm, see gpaw.ffbt
                # The FFBT produces a radial spline representation of
                # Δn_jj'l(k), which we map to the K-vector norms in question:
                dn_G = pawdata.dn_kspline(j1, j2, l).map(k_G)

                # Angular part of the integral
                f_G = (-1j)**l * dn_G
                G_sub = G_LLL[L1_s:L1_e, L2_s:L2_e, l**2:(l + 1)**2]
                Y_ijG = G_sub.reshape(-1, 2 * l + 1) @ klY_LG[
                    l**2:(l + 1)**2]
                Qbar_Gii[:, i1_s:i1_e, i2_s:i2_e] += (
                    Y_ijG * f_G).T.reshape((npw, 2 * l1 + 1, 2 * l2 + 1))

            if j2 > j1:
                Qbar_Gii[:, i2_s:i2_e, i1_s:i1_e] = \
                    Qbar_Gii[:, i1_s:i1_e, i2_s:i2_e].transpose(0, 2, 1)
    return Qbar_Gii


def _radial_trapz_weights(r_g: np.ndarray) -> np.ndarray:
    """Quadrature weights matching gpaw.sphere.integrate.radial_trapz."""
    r0 = r_g[:-1]
    r1 = r_g[1:]
    c0 = -r0**3 / 4. + (r1**3 - r0**3) * r1 / (12. * (r1 - r0))
    c1 = r1**3 / 4. - (r1**3 - r0**3) * r0 / (12. * (r1 - r0))
    w_g = np.zeros(len(r_g), dtype=float)
    w_g[:-1] += c0
    w_g[1:] += c1
    return w_g


def calculate_matrix_element_correction(qG_Gv, pawdata,
                                        rshe: RealSphericalHarmonicsExpansion,
                                        comm=None,
                                        *,
                                        _shared_cache=None):
    r"""Calculate the atom-centered correction to a generalized matrix element.

    For matrix elements corresponding to the expectation value of a plane wave
    coefficient e^-i(G+q)r and a known functional of the (spin-)density
    f[n](r), the PAW correction tensor is given by

    F_aii'(G+q) = <φ_ai| e^-i(G+q)r f[n](r) |φ_ai'>
                     ˷                         ˷
                  - <φ_ai| e^-i(G+q)r f[n](r) |φ_ai'>
                                  ˍ
                = e^(-i[G+q].R_a) F_aii'(G+q)
          ˍ
    where F_aii'(G+q) is the atom-centered PAW correction tensor.

    Expanding the functional f[n](r) in the atom-centered frame in real
    spherical harmonics (corresponding to the input rshe),

                  l
              __  __
         →    \   \   m ˰   m
    f[n](r) = /   /  Y (r) f (r)
              ‾‾  ‾‾  l     l
              l  m=-l

    expansion of the plane-wave coefficient in real spherical harmonics and
    spherical Bessel functions j_l(Kr) yields the following expression for the
    atom-centered correction tensor [publication in preparation]:

                       l        l'
                   __  __   __  __
    ˍ              \   \    \   \      l'  m'˰   m_i,m_i',m,m'
    F_aii'(K) = 4π /   /    /   /  (-i)   Y (K) G
                   ‾‾  ‾‾   ‾‾  ‾‾         l'    l_i,l_i',l,l'
                   l  m=-l  l' m'=-l'

                                rc
                                /  2            a     a      ˷a    ˷a      m
                              × | r dr j (Kr) [φ (r) φ (r) - φ (r) φ (r)] f (r)
                                /       l'      j_i   j_i'    j_i   j_i'   l
                                0

    where K=G+q and G_LLLL denotes the super Gaunt coefficients, which yield
    the integrals over four spherical harmonics.
    """
    comm = normalize_communicator(comm)
    rgd = rshe.rgd
    assert rgd is pawdata.xc_correction.rgd
    ni = pawdata.ni  # Number of partial waves
    l_j = pawdata.l_j  # l-index for each radial function index j
    lmax = max(l_j)
    assert max(rshe.l_M) <= 2 * lmax
    G_LLLL = super_gaunt(lmax)
    # (Real) radial functions for the partial waves
    phi_jg = pawdata.phi_jg
    phit_jg = pawdata.phit_jg
    # Truncate the radial functions to span only the radial grid coordinates
    # which need correction
    assert np.allclose(rgd.r_g, pawdata.rgd.r_g[:rgd.N])
    phi_jg = np.array(phi_jg)[:, :rgd.N]
    phit_jg = np.array(phit_jg)[:, :rgd.N]

    # Initialize correction tensor
    npw = qG_Gv.shape[0]
    Fbar_Gii = np.zeros((npw, ni, ni), dtype=complex)
    if npw == 0:
        return Fbar_Gii

    if _shared_cache is None:
        _shared_cache = {}

    if 'k_G' not in _shared_cache:
        k_G = np.linalg.norm(qG_Gv, axis=1)
        Kd_Gv = qG_Gv.copy()
        Kd_Gv[k_G > 1e-10] /= k_G[k_G > 1e-10, np.newaxis]
        Gblocks = Blocks1D(comm, npw)
        k_myG = k_G[Gblocks.myslice]
        _shared_cache['k_G'] = k_G
        _shared_cache['Kd_Gv'] = Kd_Gv
        _shared_cache['Gblocks'] = Gblocks
        _shared_cache['k_myG'] = k_myG
        _shared_cache['Y_LG'] = {}
        _shared_cache['jl_w'] = {}
        _shared_cache['w_g'] = {}
    else:
        Kd_Gv = _shared_cache['Kd_Gv']
        Gblocks = _shared_cache['Gblocks']
        k_myG = _shared_cache['k_myG']

    Y_cache = _shared_cache['Y_LG']
    jl_w_cache = _shared_cache['jl_w']
    w_g_cache = _shared_cache['w_g']

    r_arr = np.ascontiguousarray(rgd.r_g, dtype=np.float64)
    r_key = (
        rgd.N,
        float(r_arr[0]),
        float(r_arr[1]) if len(r_arr) > 1 else 0.0,
        float(r_arr[-1]),
        hashlib.blake2b(r_arr.tobytes(), digest_size=16).digest(),
    )
    if r_key not in w_g_cache:
        w_g_cache[r_key] = _radial_trapz_weights(rgd.r_g)
    w_g = w_g_cache[r_key]

    def get_Y_slice(lp):
        s_key = ('slice', lp)
        Y_mpG = Y_cache.get(s_key)
        if Y_mpG is None:
            Y_mpG = np.empty((2 * lp + 1, npw), dtype=float)
            for idx, Lp in enumerate(range(lp**2, (lp + 1)**2)):
                Y_mpG[idx] = Y(Lp, *Kd_Gv.T)
            Y_cache[s_key] = Y_mpG
        return Y_mpG

    def get_jl_w(lp):
        j_key = (r_key, lp)
        jl_w = jl_w_cache.get(j_key)
        if jl_w is None:
            kr_myGg = k_myG[:, np.newaxis] * rgd.r_g[np.newaxis, :]
            jl_myGg = spherical_jn(lp, kr_myGg)
            jl_w = np.ascontiguousarray(jl_myGg * w_g[np.newaxis, :])
            jl_w_cache[j_key] = jl_w
        return jl_w

    i_offsets = np.zeros(len(l_j), dtype=int)
    for j in range(1, len(l_j)):
        i_offsets[j] = i_offsets[j - 1] + 2 * l_j[j - 1] + 1

    # Group non-zero contributions by lp to batch radial FBT + all_gather
    tasks_by_lp: dict[int, list[tuple[int, int, np.ndarray, np.ndarray]]] = {}
    for j1, l1 in enumerate(l_j):
        L1_s = l1**2
        L1_e = (l1 + 1)**2
        for j2 in range(j1, len(l_j)):
            l2 = l_j[j2]
            L2_s = l2**2
            L2_e = (l2 + 1)**2
            dn_g = phi_jg[j1] * phi_jg[j2] - phit_jg[j1] * phit_jg[j2]

            for l, L, f_g in zip(rshe.l_M, rshe.L_M, rshe.f_gM.T):
                dnf_g = dn_g * f_g
                lpmin = np.min(abs(
                    np.arange(abs(l1 - l2), l1 + l2 + 1) - l))
                for lp in range(lpmin, l1 + l2 + l + 1):
                    if not (l1 + l2 + l + lp) % 2 == 0:
                        continue
                    G_sub = G_LLLL[L1_s:L1_e, L2_s:L2_e, L,
                                   lp**2:(lp + 1)**2]
                    if np.max(np.abs(G_sub)) <= 1e-10:
                        continue
                    tasks_by_lp.setdefault(lp, []).append(
                        (j1, j2, G_sub, dnf_g))

    for lp, tasks in tasks_by_lp.items():
        jl_w = get_jl_w(lp)
        Y_mpG = get_Y_slice(lp)
        dnf_bg = np.array([t[3] for t in tasks])
        # (nmyG, ng) @ (ng, B) -> (nmyG, B)
        dnf_myGb = jl_w @ dnf_bg.T
        dnf_Gb = Gblocks.all_gather(dnf_myGb)
        pref = 4 * np.pi * (-1j)**lp

        for idx, (j1, j2, G_sub, _) in enumerate(tasks):
            l1 = l_j[j1]
            l2 = l_j[j2]
            i1_s = i_offsets[j1]
            i1_e = i1_s + 2 * l1 + 1
            i2_s = i_offsets[j2]
            i2_e = i2_s + 2 * l2 + 1
            x_G = pref * dnf_Gb[:, idx]
            G_sub_clean = np.where(np.abs(G_sub) > 1e-10, G_sub, 0.0)
            Y_ijG = G_sub_clean.reshape(-1, 2 * lp + 1) @ Y_mpG
            Fbar_Gii[:, i1_s:i1_e, i2_s:i2_e] += (
                Y_ijG * x_G).T.reshape((npw, 2 * l1 + 1, 2 * l2 + 1))

    for j1, l1 in enumerate(l_j):
        i1_s = i_offsets[j1]
        i1_e = i1_s + 2 * l1 + 1
        for j2 in range(j1 + 1, len(l_j)):
            l2 = l_j[j2]
            i2_s = i_offsets[j2]
            i2_e = i2_s + 2 * l2 + 1
            Fbar_Gii[:, i2_s:i2_e, i1_s:i1_e] = \
                Fbar_Gii[:, i1_s:i1_e, i2_s:i2_e].transpose(0, 2, 1)
    return Fbar_Gii


def parallel_fourier_bessel_transform(k_G, *args, comm=None):
    """Distribute FBT plane-wave components over a given communicator."""
    # NB: If we need to do something similar elsewhere, we can generalize this
    # function to a decorator!
    comm = normalize_communicator(comm)
    Gblocks = Blocks1D(comm, len(k_G))
    f_myG = fourier_bessel_transform(k_G[Gblocks.myslice], *args)
    return Gblocks.all_gather(f_myG)


def fourier_bessel_transform(k_G, l, rgd, f_g):
    """Perform a spherical Fourier-Bessel transform of a radial function f(r).

    Computes the transform

            max
           r
           ⌠  2
    f(k) = ⎪ r dr j (kr) f(r)
           ⌡       l
           0

    on the supplied radial grid.
    """
    # Vectorize calculation of spherical Bessel functions
    l_Gg = l * np.ones((len(k_G), rgd.N), dtype=int)
    kr_Gg = k_G[:, np.newaxis] * rgd.r_g[np.newaxis]
    jl_Gg = spherical_jn(l_Gg, kr_Gg)  # so slow...
    # Integrate the radial grid using linear interpolation
    f_G = rgd.integrate_trapz(jl_Gg * f_g[np.newaxis])
    return f_G


# Threshold above which per-atom phase tables x_aG are computed on the fly
# per (atom, G) tile instead of stored residually as O(natoms * nG).
_MAX_RESIDENT_PHASE_BYTES = 16 * 1024 * 1024


def _eval_phase_terms(phase_terms: tuple[tuple[np.ndarray, np.ndarray], ...],
                      a_idx, g_idx) -> np.ndarray:
    """Evaluate exp(i * sum_t pos_t[a_idx] @ K_t[g_idx].T) on a tile."""
    p0, k0 = phase_terms[0]
    p0_sub = p0[a_idx]
    k0_sub = k0[g_idx]
    if p0_sub.ndim == 1:
        theta = p0_sub @ k0_sub.T
        for p, k in phase_terms[1:]:
            theta = theta + p[a_idx] @ k[g_idx].T
        return np.exp(1j * theta)
    if k0_sub.ndim == 1:
        theta = p0_sub @ k0_sub
        for p, k in phase_terms[1:]:
            theta = theta + p[a_idx] @ k[g_idx]
        return np.exp(1j * theta)
    theta = p0_sub @ k0_sub.T
    for p, k in phase_terms[1:]:
        theta += p[a_idx] @ k[g_idx].T
    return np.exp(1j * theta)


class PWPAWCorrectionData:
    """Factored species-level PAW correction data for pair densities.

    Stores unique species-level tensors ``Qbar_sGii`` (one ``(nG, ni, ni)``
    array per species) and either resident per-atom phase factors ``x_aG``
    ``(natoms, nG)`` when within ``_MAX_RESIDENT_PHASE_BYTES`` or lightweight
    ``O(natoms + nG)`` phase generators ``phase_terms`` evaluated per tile,
    avoiding both ``O(natoms * nG * ni^2)`` and extreme-scale ``O(natoms*nG)``
    resident tables. A lazy ``Q_aGii`` property is provided for backwards
    compatibility.
    """

    def __init__(self, Q_aGii=None, qpd=None, pawdatasets=None,
                 pos_av=None, atomrotations=None, *,
                 Qbar_sGii=None, x_aG=None, phase_terms=None):
        assert pos_av is not None and pawdatasets is not None
        natoms = len(pos_av)
        assert natoms == len(pawdatasets.by_atom)

        if Qbar_sGii is not None:
            assert Q_aGii is None
            assert x_aG is not None or phase_terms is not None
            if x_aG is not None:
                assert len(x_aG) == natoms
            else:
                assert len(phase_terms) > 0
                assert len(phase_terms[0][0]) == natoms
            self._Qbar_sGii = Qbar_sGii
            self._x_aG = x_aG
            self._phase_terms = phase_terms
            self._Q_aGii_override = None
        else:
            # Sometimes we loop over these in ways that are very dangerous.
            # It must be list, not dictionary.
            assert isinstance(Q_aGii, list)
            assert len(Q_aGii) == natoms
            self._Q_aGii_override = Q_aGii
            self._Qbar_sGii = None
            self._x_aG = None
            self._phase_terms = None

        self.qpd = qpd
        self.pawdatasets = pawdatasets
        self.pos_av = pos_av
        self.atomrotations = atomrotations

        species_atoms: dict = {}
        for a, species_id in enumerate(pawdatasets.id_by_atom):
            species_atoms.setdefault(species_id, []).append(a)
        self._species_atoms = {
            s: np.asarray(atoms, dtype=int)
            for s, atoms in species_atoms.items()}

    def _get_phase_tile(self, a_idx, g_idx) -> np.ndarray:
        if self._x_aG is not None:
            return self._x_aG[a_idx, g_idx]
        assert self._phase_terms is not None
        return _eval_phase_terms(self._phase_terms, a_idx, g_idx)

    @property
    def Qbar_sGii(self):
        return self._Qbar_sGii

    @property
    def x_aG(self):
        if self._x_aG is not None:
            return self._x_aG
        if self._phase_terms is not None:
            return _eval_phase_terms(
                self._phase_terms, slice(None), slice(None))
        return None

    @property
    def Q_aGii(self):
        if self._Q_aGii_override is not None:
            return self._Q_aGii_override
        id_by_atom = self.pawdatasets.id_by_atom
        return [self._get_phase_tile(a, slice(None))[:, np.newaxis, np.newaxis]
                * self._Qbar_sGii[id_by_atom[a]]
                for a in range(len(self.pos_av))]

    def _new(self, Q_aGii):
        return PWPAWCorrectionData(Q_aGii, qpd=self.qpd,
                                   pawdatasets=self.pawdatasets,
                                   pos_av=self.pos_av,
                                   atomrotations=self.atomrotations)

    def _new_species(self, Qbar_sGii, x_aG=None, *, phase_terms=None):
        return PWPAWCorrectionData(qpd=self.qpd,
                                   pawdatasets=self.pawdatasets,
                                   pos_av=self.pos_av,
                                   atomrotations=self.atomrotations,
                                   Qbar_sGii=Qbar_sGii,
                                   x_aG=x_aG,
                                   phase_terms=phase_terms)

    def remap(self, M_vv, G_Gv, sym, sign):
        if self._Qbar_sGii is None:
            Q_aGii = []
            for a, Q_Gii in enumerate(self._Q_aGii_override):
                x_G = self._get_x_G(G_Gv, M_vv, self.pos_av[a])
                U_ii = self.atomrotations.get_by_a(a).R_sii[sym]

                Q_Gii = np.einsum('ij,kjl,ml->kim',
                                  U_ii,
                                  Q_Gii * x_G[:, None, None],
                                  U_ii,
                                  optimize='optimal')
                if sign == -1:
                    Q_Gii = Q_Gii.conj()
                Q_aGii.append(Q_Gii)

            return self._new(Q_aGii)

        Qbar_new = {}
        for species_id, Qbar_Gii in self._Qbar_sGii.items():
            atom_idx = self._species_atoms.get(species_id)
            if atom_idx is None or len(atom_idx) == 0:
                Qbar_rot = Qbar_Gii.conj() if sign == -1 else Qbar_Gii
                Qbar_new[species_id] = np.ascontiguousarray(Qbar_rot)
                continue
            U_ii = self.atomrotations.get_by_a(int(atom_idx[0])).R_sii[sym]
            U_c = np.asarray(U_ii, dtype=Qbar_Gii.dtype)
            Qbar_rot = np.matmul(np.matmul(U_c, Qbar_Gii), U_c.T)
            if sign == -1:
                Qbar_rot = Qbar_rot.conj()
            Qbar_new[species_id] = np.ascontiguousarray(Qbar_rot)

        if self._x_aG is not None:
            if len(self.pos_av) > 0:
                pos_diff = self.pos_av - self.pos_av @ M_vv.T
                x_new_aG = self._x_aG * np.exp(1j * (pos_diff @ G_Gv.T))
            else:
                x_new_aG = self._x_aG.copy()
            if sign == -1:
                x_new_aG = x_new_aG.conj()
            return self._new_species(Qbar_new, np.ascontiguousarray(x_new_aG))

        assert self._phase_terms is not None
        s = float(sign)
        G_arr = np.asarray(G_Gv, dtype=float)
        if (len(self._phase_terms) == 1
                and self._phase_terms[0][0].shape == self.pos_av.shape
                and np.array_equal(self._phase_terms[0][0], self.pos_av)
                and self._phase_terms[0][1].shape == G_arr.shape
                and np.array_equal(self._phase_terms[0][1], -G_arr)):
            K_rot = np.ascontiguousarray((-s) * (G_arr @ M_vv), dtype=float)
            new_terms = ((self._phase_terms[0][0], K_rot),)
        else:
            pos_diff = np.ascontiguousarray(
                self.pos_av - self.pos_av @ M_vv.T, dtype=float)
            new_terms = (
                tuple((p, np.ascontiguousarray(k * s, dtype=float))
                      for p, k in self._phase_terms)
                + ((pos_diff, np.ascontiguousarray(G_arr * s, dtype=float)),))
        return self._new_species(Qbar_new, phase_terms=new_terms)

    def _get_x_G(self, G_Gv, M_vv, pos_v):
        # This doesn't really belong here.  Or does it?  Maybe this formula
        # is only used with PAW corrections.
        return np.exp(1j * (G_Gv @ (pos_v - M_vv @ pos_v)))

    def remap_by_symop(self, symop, G_Gv, M_vv):
        return self.remap(M_vv, G_Gv, symop.symno, symop.sign)

    def multiply(self, P_ani, band):
        assert isinstance(P_ani, list)
        natoms = len(self.pos_av)
        assert len(P_ani) == natoms

        if self._Qbar_sGii is None:
            C1_aGi = [Qa_Gii @ P1_ni[band].conj()
                      for Qa_Gii, P1_ni in zip(self._Q_aGii_override, P_ani)]
            return C1_aGi

        C1_aGi = [None] * natoms
        for species_id, atom_idx in self._species_atoms.items():
            Qbar_Gii = self._Qbar_sGii[species_id]
            nG, ni, _ = Qbar_Gii.shape
            if nG == 0 or ni == 0:
                for a in atom_idx:
                    C1_aGi[int(a)] = np.zeros((nG, ni), dtype=Qbar_Gii.dtype)
                continue
            Ks = len(atom_idx)
            ac = (Ks if self._x_aG is not None else
                  max(1, min(Ks, (8 * 1024 * 1024) // max(1, nG * 16))))
            for a0 in range(0, Ks, ac):
                a1 = min(a0 + ac, Ks)
                a_sub = atom_idx[a0:a1]
                P_Ki = np.ascontiguousarray(
                    np.stack([P_ani[int(a)][band] for a in a_sub], axis=0)
                    .conj(),
                    dtype=Qbar_Gii.dtype)
                Cbar_GiK = (Qbar_Gii.reshape(nG * ni, ni) @ P_Ki.T).reshape(
                    nG, ni, len(a_sub))
                x_Ka = self._get_phase_tile(a_sub, slice(None))
                for k, a in enumerate(a_sub):
                    C1_aGi[int(a)] = x_Ka[k, :, np.newaxis] * Cbar_GiK[:, :, k]
        return C1_aGi

    def contract(self, P1_ani, P2_ami, out_nmG):
        """Accumulate PAW pair-density corrections into ``out_nmG``.

        Uses a bounded 2-GEMM species-level contraction so per-atom
        ``(nG, ni, ni)`` tensors are never materialized.
        """
        Bn, Bm, nG = out_nmG.shape
        natoms = len(self.pos_av)
        if Bn == 0 or Bm == 0 or nG == 0 or natoms == 0:
            return

        if self._Qbar_sGii is None:
            for Q_Gii, P1_ni, P2_mi in zip(
                    self._Q_aGii_override, P1_ani, P2_ami):
                ni = Q_Gii.shape[1]
                if ni == 0:
                    continue
                P1_sub = np.asarray(P1_ni[:Bn])
                P2_sub = np.asarray(P2_mi[:Bm])
                if Bn <= Bm:
                    C1_Gin = Q_Gii @ P1_sub.conj().T
                    out_nmG += (P2_sub @ C1_Gin).transpose(2, 1, 0)
                else:
                    C2_Gni = P1_sub.conj() @ Q_Gii.transpose(0, 2, 1)
                    out_nmG += (C2_Gni @ P2_sub.T).transpose(1, 2, 0)
            return

        max_a_bytes = 8 * 1024 * 1024
        max_tile_bytes = 16 * 1024 * 1024
        small_n = (Bn <= Bm)
        B_first = Bn if small_n else Bm
        B_second = Bm if small_n else Bn

        for species_id, atom_idx in self._species_atoms.items():
            Qbar_Gii = self._Qbar_sGii[species_id]
            ni = Qbar_Gii.shape[1]
            if ni == 0:
                continue
            Ks = len(atom_idx)
            ac = max(1, min(Ks, max_a_bytes // max(1, B_second * ni * 16)))
            for a0 in range(0, Ks, ac):
                a1 = min(a0 + ac, Ks)
                ac_cur = a1 - a0
                a_slice = atom_idx[a0:a1]
                if small_n:
                    P_first = np.ascontiguousarray(
                        np.stack(
                            [P1_ani[int(a)][:Bn] for a in a_slice], axis=0
                        ).conj().transpose(2, 0, 1).reshape(
                            ni, ac_cur * Bn),
                        dtype=complex)
                    P_second = np.ascontiguousarray(
                        np.stack(
                            [P2_ami[int(a)][:Bm] for a in a_slice], axis=0
                        ).transpose(0, 2, 1).reshape(ac_cur * ni, Bm),
                        dtype=complex)
                else:
                    P_first = np.ascontiguousarray(
                        np.stack(
                            [P2_ami[int(a)][:Bm] for a in a_slice], axis=0
                        ).transpose(2, 0, 1).reshape(ni, ac_cur * Bm),
                        dtype=complex)
                    P_second = np.ascontiguousarray(
                        np.stack(
                            [P1_ani[int(a)][:Bn] for a in a_slice], axis=0
                        ).conj().transpose(0, 2, 1).reshape(
                            ac_cur * ni, Bn),
                        dtype=complex)

                bytes_per_g = max(
                    1,
                    (2 * ni * ac_cur * B_first + B_first * B_second) * 16)
                gc = max(1, min(nG, max_tile_bytes // bytes_per_g))
                Cbar_buf = np.empty((gc * ni, ac_cur * B_first), dtype=complex)
                C_buf = np.empty((gc * B_first, ac_cur * ni), dtype=complex)
                out_buf = np.empty((gc * B_first, B_second), dtype=complex)

                for g0 in range(0, nG, gc):
                    g1 = min(g0 + gc, nG)
                    g_cur = g1 - g0
                    Q_sub = (Qbar_Gii[g0:g1] if small_n
                             else Qbar_Gii[g0:g1].transpose(0, 2, 1))
                    Q_mat = np.ascontiguousarray(
                        Q_sub.reshape(g_cur * ni, ni), dtype=complex)
                    Cbar_view = Cbar_buf[:g_cur * ni]
                    if Q_mat.shape[0] * ni * P_first.shape[1] < 2_000_000:
                        np.matmul(Q_mat, P_first, out=Cbar_view)
                    else:
                        mmm(1.0, Q_mat, 'N', P_first, 'N', 0.0, Cbar_view)
                    C_view = C_buf[:g_cur * B_first].reshape(
                        g_cur, B_first, ac_cur, ni)
                    x_ga = self._get_phase_tile(a_slice, slice(g0, g1)).T
                    np.multiply(
                        Cbar_view.reshape(
                            g_cur, ni, ac_cur, B_first
                        ).transpose(0, 3, 2, 1),
                        x_ga[:, np.newaxis, :, np.newaxis],
                        out=C_view)
                    out_view = out_buf[:g_cur * B_first]
                    C_flat = C_view.reshape(g_cur * B_first, ac_cur * ni)
                    if (C_flat.shape[0] * C_flat.shape[1] * B_second
                            < 2_000_000):
                        np.matmul(C_flat, P_second, out=out_view)
                    else:
                        mmm(1.0, C_flat, 'N', P_second, 'N', 0.0, out_view)
                    if small_n:
                        out_nmG[:, :, g0:g1] += out_view.reshape(
                            g_cur, Bn, Bm).transpose(1, 2, 0)
                    else:
                        out_nmG[:, :, g0:g1] += out_view.reshape(
                            g_cur, Bm, Bn).transpose(2, 1, 0)

    def reduce_ecut(self, G2G):
        # XXX actually we should return this with another PW descriptor.
        if self._Qbar_sGii is None:
            return self._new(
                [Q_Gii.take(G2G, axis=0) for Q_Gii in self._Q_aGii_override])
        Qbar_new = {
            s: np.ascontiguousarray(Qbar.take(G2G, axis=0))
            for s, Qbar in self._Qbar_sGii.items()}
        if self._x_aG is not None:
            x_new = np.ascontiguousarray(self._x_aG[:, G2G])
            return self._new_species(Qbar_new, x_new)
        assert self._phase_terms is not None
        new_terms = tuple(
            (p, np.ascontiguousarray(k[G2G])) for p, k in self._phase_terms)
        return self._new_species(Qbar_new, phase_terms=new_terms)

    def almost_equal(self, otherpawcorr, G_G):
        if (self._Qbar_sGii is not None
                and otherpawcorr._Qbar_sGii is not None):
            id_by_atom = self.pawdatasets.id_by_atom
            other_id_by_atom = otherpawcorr.pawdatasets.id_by_atom
            for a in range(len(self.pos_av)):
                xa = self._get_phase_tile(a, slice(None))
                xb = otherpawcorr._get_phase_tile(a, G_G)
                Q_a = (xa[:, np.newaxis, np.newaxis]
                       * self._Qbar_sGii[id_by_atom[a]])
                Q_b = (xb[:, np.newaxis, np.newaxis]
                       * otherpawcorr._Qbar_sGii[other_id_by_atom[a]][G_G])
                if abs(Q_a - Q_b).max() > 1e-12:
                    return False
            return True

        for a, Q_Gii in enumerate(otherpawcorr.Q_aGii):
            e = abs(self.Q_aGii[a] - Q_Gii[G_G]).max()
            if e > 1e-12:
                return False
        return True


def get_pair_density_paw_corrections(pawdatasets, qpd, spos_ac, atomrotations,
                                     *, max_phase_bytes: int | None = None):
    r"""Calculate and bundle paw corrections to the pair densities as a
    PWPAWCorrectionData object.

    The pair density PAW correction tensor is given by:

                  /
    Q_aii'(G+q) = | dr e^(-i[G+q].r) [φ_ai^*(r-R_a) φ_ai'(r-R_a)
                  /                     ˷             ˷
                                      - φ_ai^*(r-R_a) φ_ai'(r-R_a)]
    """
    qG_Gv = qpd.get_reciprocal_vectors(add_q=True)
    pos_av = spos_ac @ qpd.gd.cell_cv

    # Calculate pair density PAW correction tensor once per species
    Qbar_sGii = {}
    for species_index, pawdata in pawdatasets.by_species.items():
        Qbar_sGii[species_index] = np.ascontiguousarray(
            calculate_pair_density_correction(qG_Gv, pawdata=pawdata))

    limit = (_MAX_RESIDENT_PHASE_BYTES if max_phase_bytes is None
             else int(max_phase_bytes))
    phase_bytes = len(pos_av) * len(qG_Gv) * 16
    if len(pos_av) == 0:
        x_aG = np.zeros((0, len(qG_Gv)), dtype=complex)
        phase_terms = None
    elif phase_bytes <= limit:
        x_aG = np.ascontiguousarray(np.exp(-1j * (pos_av @ qG_Gv.T)))
        phase_terms = None
    else:
        x_aG = None
        phase_terms = (
            (np.ascontiguousarray(pos_av, dtype=float),
             np.ascontiguousarray(-qG_Gv, dtype=float)),)

    return PWPAWCorrectionData(qpd=qpd,
                               pawdatasets=pawdatasets,
                               pos_av=pos_av,
                               atomrotations=atomrotations,
                               Qbar_sGii=Qbar_sGii,
                               x_aG=x_aG,
                               phase_terms=phase_terms)


class MatrixElementPAWCorrectionData(Sequence):
    """Factored PAW correction data for generalized matrix elements.

    Groups atom-centered tensors ``Fbar_rGii`` by ``rshe_key`` (preserving
    spin/sublattice distinctions in magnetic/AFM crystals) together with
    either resident per-atom phase factors ``x_aG`` ``(natoms, nG)`` or
    lightweight ``O(natoms + nG)`` ``phase_terms`` evaluated per tile,
    avoiding storing ``(natoms, nG, ni, ni)`` or extreme-scale ``(natoms, nG)``
    in memory while supporting both lazy per-atom indexing and bounded 2-GEMM
    transition contraction.
    """

    def __init__(self, Fbar_rGii: list[np.ndarray],
                 r_by_atom: np.ndarray,
                 x_aG: np.ndarray | None = None,
                 *,
                 phase_terms: tuple[tuple[np.ndarray, np.ndarray], ...]
                 | None = None):
        assert x_aG is not None or phase_terms is not None
        self._Fbar_rGii = Fbar_rGii
        self._r_by_atom = np.asarray(r_by_atom, dtype=int)
        self._x_aG = (None if x_aG is None
                      else np.ascontiguousarray(x_aG, dtype=complex))
        self._phase_terms = phase_terms
        self._group_atoms: dict[int, np.ndarray] = {}
        groups: dict[int, list[int]] = {}
        for a, r in enumerate(self._r_by_atom):
            groups.setdefault(int(r), []).append(a)
        self._group_atoms = {
            r: np.asarray(atoms, dtype=int) for r, atoms in groups.items()}

    def _get_phase_tile(self, a_idx, g_idx) -> np.ndarray:
        if self._x_aG is not None:
            return self._x_aG[a_idx, g_idx]
        assert self._phase_terms is not None
        return _eval_phase_terms(self._phase_terms, a_idx, g_idx)

    @property
    def x_aG(self):
        if self._x_aG is not None:
            return self._x_aG
        return _eval_phase_terms(self._phase_terms, slice(None), slice(None))

    def __len__(self) -> int:
        return len(self._r_by_atom)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[a] for a in range(*index.indices(len(self)))]
        a = int(index)
        xa = self._get_phase_tile(a, slice(None))
        return (xa[:, np.newaxis, np.newaxis]
                * self._Fbar_rGii[int(self._r_by_atom[a])])

    def contract_transitions(self, P1h, P2h, h1_t, h2_t, out_tG):
        """Accumulate PAW corrections for transition list ``(h1_t, h2_t)``.

        Evaluates ``sum_a P1^*[h1_t, a, i] * x_aG[a, G] * Fbar[r(a), G, i, j]
        * P2[h2_t, a, j]`` via bounded 2-GEMM contraction per ``rshe_key``
        group, never materializing per-atom ``F_aGii``.
        """
        nt, nG = out_tG.shape
        natoms = len(self)
        if nt == 0 or nG == 0 or natoms == 0:
            return

        h1_t = np.asarray(h1_t, dtype=int)
        h2_t = np.asarray(h2_t, dtype=int)
        u1, inv1 = np.unique(h1_t, return_inverse=True)
        u2, inv2 = np.unique(h2_t, return_inverse=True)
        nu1, nu2 = len(u1), len(u2)
        small_1 = (nu1 <= nu2)

        if small_1:
            u_first, u_second = u1, u2
            inv_first, inv_second = inv1, inv2
        else:
            u_first, u_second = u2, u1
            inv_first, inv_second = inv2, inv1
        B_first = len(u_first)
        B_second = len(u_second)

        # Sort transition indices by inv_first so each f0:f1 run is contiguous
        if nt <= 1 or np.all(inv_first[:-1] <= inv_first[1:]):
            order = None
            sorted_inv1 = inv_first
            sorted_inv2 = inv_second
        else:
            order = np.argsort(inv_first, kind='mergesort')
            sorted_inv1 = inv_first[order]
            sorted_inv2 = inv_second[order]

        counts_j = np.bincount(sorted_inv1, minlength=B_first)
        ends_j = np.cumsum(counts_j)
        starts_j = ends_j - counts_j

        max_a_bytes = 8 * 1024 * 1024
        max_tile_bytes = 16 * 1024 * 1024

        for r, atom_idx in self._group_atoms.items():
            Fbar_Gii = self._Fbar_rGii[r]
            ni = Fbar_Gii.shape[1]
            if ni == 0:
                continue
            Kr = len(atom_idx)
            ac = max(1, min(Kr, max_a_bytes // max(1, B_second * ni * 16)))

            for a0 in range(0, Kr, ac):
                a1 = min(a0 + ac, Kr)
                ac_cur = a1 - a0
                a_slice = atom_idx[a0:a1]

                if small_1:
                    P_first_all = np.ascontiguousarray(
                        np.stack([P1h[int(a)][u_first] for a in a_slice],
                                 axis=0).conj().transpose(2, 0, 1).reshape(
                                     ni, ac_cur * B_first),
                        dtype=complex)
                    P_second_all = np.ascontiguousarray(
                        np.stack([P2h[int(a)][u_second] for a in a_slice],
                                 axis=0).transpose(0, 2, 1).reshape(
                                     ac_cur * ni, B_second),
                        dtype=complex)
                else:
                    P_first_all = np.ascontiguousarray(
                        np.stack([P2h[int(a)][u_first] for a in a_slice],
                                 axis=0).transpose(2, 0, 1).reshape(
                                     ni, ac_cur * B_first),
                        dtype=complex)
                    P_second_all = np.ascontiguousarray(
                        np.stack([P1h[int(a)][u_second] for a in a_slice],
                                 axis=0).conj().transpose(0, 2, 1).reshape(
                                     ac_cur * ni, B_second),
                        dtype=complex)

                fc = max(1, min(
                    B_first,
                    (4 * 1024 * 1024) // max(1, ac_cur * ni * 16)))
                for f0 in range(0, B_first, fc):
                    f1 = min(f0 + fc, B_first)
                    f_cur = f1 - f0
                    t_s0 = int(starts_j[f0])
                    t_s1 = int(ends_j[f1 - 1])
                    if t_s0 == t_s1:
                        continue

                    if f_cur == B_first:
                        P_first = P_first_all
                    else:
                        P_first = np.ascontiguousarray(
                            P_first_all.reshape(ni, ac_cur, B_first)[
                                :, :, f0:f1].reshape(ni, ac_cur * f_cur))

                    bytes_per_g = max(
                        1, (2 * ni * ac_cur * f_cur + f_cur * B_second) * 16)
                    gc = max(1, min(nG, max_tile_bytes // bytes_per_g))
                    Cbar_buf = np.empty(
                        (gc * ni, ac_cur * f_cur), dtype=complex)
                    C_buf = np.empty(
                        (gc * f_cur, ac_cur * ni), dtype=complex)
                    n_t_sub = t_s1 - t_s0
                    use_outer = (
                        n_t_sub >= 0.75 * f_cur * B_second
                        and gc * f_cur * B_second * 16 <= max_tile_bytes)
                    if use_outer:
                        out_buf = np.empty(
                            (gc * f_cur, B_second), dtype=complex)
                    else:
                        out_buf = np.empty(gc * n_t_sub, dtype=complex)
                    t_sub_idx = (slice(t_s0, t_s1) if order is None
                                 else order[t_s0:t_s1])

                    for g0 in range(0, nG, gc):
                        g1 = min(g0 + gc, nG)
                        g_cur = g1 - g0
                        F_sub = (Fbar_Gii[g0:g1].transpose(0, 2, 1) if small_1
                                 else Fbar_Gii[g0:g1])
                        F_mat = np.ascontiguousarray(
                            F_sub.reshape(g_cur * ni, ni), dtype=complex)
                        Cbar_view = Cbar_buf[:g_cur * ni]
                        mmm(1.0, F_mat, 'N', P_first, 'N', 0.0, Cbar_view)
                        C_view = C_buf[:g_cur * f_cur].reshape(
                            g_cur, f_cur, ac_cur, ni)
                        x_ga = self._get_phase_tile(a_slice, slice(g0, g1)).T
                        np.multiply(
                            Cbar_view.reshape(
                                g_cur, ni, ac_cur, f_cur
                            ).transpose(0, 3, 2, 1),
                            x_ga[:, np.newaxis, :, np.newaxis],
                            out=C_view)

                        if use_outer:
                            out_view = out_buf[:g_cur * f_cur]
                            mmm(1.0,
                                C_view.reshape(g_cur * f_cur, ac_cur * ni),
                                'N', P_second_all, 'N', 0.0, out_view)
                            res = out_view.reshape(g_cur, f_cur, B_second)
                            out_tG[t_sub_idx, g0:g1] += res[
                                :,
                                sorted_inv1[t_s0:t_s1] - f0,
                                sorted_inv2[t_s0:t_s1]].T
                        else:
                            C_2d = C_view.reshape(
                                g_cur, f_cur, ac_cur * ni)
                            for j in range(f0, f1):
                                js0 = int(starts_j[j])
                                js1 = int(ends_j[j])
                                if js0 == js1:
                                    continue
                                mj = js1 - js0
                                C_j = np.ascontiguousarray(C_2d[:, j - f0])
                                P_sub = np.ascontiguousarray(
                                    P_second_all[:, sorted_inv2[js0:js1]])
                                tmp = out_buf[:g_cur * mj].reshape(g_cur, mj)
                                mmm(1.0, C_j, 'N', P_sub, 'N', 0.0, tmp)
                                jt_idx = (slice(js0, js1) if order is None
                                          else order[js0:js1])
                                out_tG[jt_idx, g0:g1] += tmp.T


def get_matrix_element_paw_corrections(qpd, pawdata_a, rshe_a, spos_ac,
                                       comm=None, *,
                                       max_phase_bytes: int | None = None):
    r"""Calculate the PAW correction to a generalized matrix element.

    For a given functional of the electron (spin-)density f[n](r), the PAW
    correction is given by
                                  ˍ
    F_aii'(G+q) = e^(-i[G+q].R_a) F_aii'(G+q)
          ˍ
    where F_aii'(G+q) is the atom-centered correction (see above).
    """
    comm = normalize_communicator(comm)
    qG_Gv = qpd.get_reciprocal_vectors(add_q=True)

    shared_cache = {}
    natoms = len(rshe_a)
    r_by_atom_arr = np.empty(natoms, dtype=np.int32)
    unique_atoms: list[int] = []
    if comm.rank == 0:
        Fbar_buckets: dict[tuple, list[tuple[np.ndarray, int]]] = {}
        id_by_atom = getattr(pawdata_a, 'id_by_atom', None)
        for a, (pawdata, rshe) in enumerate(zip(pawdata_a.by_atom, rshe_a)):
            # Deduplicate across atoms with identical species and matching
            # RSHE expansion on rank 0, then broadcast r_by_atom so every MPI
            # rank enters calculate_matrix_element_correction in lockstep.
            species_id = (id_by_atom[a] if id_by_atom is not None
                          else id(pawdata))
            f_gM = np.ascontiguousarray(rshe.f_gM, dtype=np.float64)
            rshe_key = (
                species_id,
                id(pawdata),
                tuple(int(L) for L in rshe.L_M),
                f_gM.shape,
            )
            bucket = Fbar_buckets.get(rshe_key)
            r_idx = None
            if bucket is not None:
                for ref_f, cand_idx in bucket:
                    if np.allclose(f_gM, ref_f, rtol=1e-7, atol=1e-9):
                        r_idx = cand_idx
                        break
            if r_idx is None:
                r_idx = len(unique_atoms)
                unique_atoms.append(a)
                Fbar_buckets.setdefault(rshe_key, []).append((f_gM, r_idx))
            r_by_atom_arr[a] = r_idx

    if comm.size > 1:
        comm.broadcast(r_by_atom_arr, 0)
        if comm.rank != 0:
            n_unique = int(r_by_atom_arr.max()) + 1 if natoms > 0 else 0
            unique_atoms = [int(np.flatnonzero(r_by_atom_arr == r)[0])
                            for r in range(n_unique)]

    Fbar_rGii: list[np.ndarray] = []
    for a in unique_atoms:
        Fbar_Gii = np.ascontiguousarray(
            calculate_matrix_element_correction(
                qG_Gv, pawdata_a.by_atom[a], rshe_a[a], comm=comm,
                _shared_cache=shared_cache))
        Fbar_rGii.append(Fbar_Gii)

    limit = (_MAX_RESIDENT_PHASE_BYTES if max_phase_bytes is None
             else int(max_phase_bytes))
    phase_bytes = len(spos_ac) * len(qG_Gv) * 16
    if len(spos_ac) == 0:
        x_aG = np.zeros((0, len(qG_Gv)), dtype=complex)
        phase_terms = None
    else:
        pos_av = spos_ac @ qpd.gd.cell_cv
        if phase_bytes <= limit:
            x_aG = np.ascontiguousarray(np.exp(-1j * (pos_av @ qG_Gv.T)))
            phase_terms = None
        else:
            x_aG = None
            phase_terms = (
                (np.ascontiguousarray(pos_av, dtype=float),
                 np.ascontiguousarray(-qG_Gv, dtype=float)),)

    return MatrixElementPAWCorrectionData(
        Fbar_rGii, r_by_atom_arr, x_aG, phase_terms=phase_terms)
