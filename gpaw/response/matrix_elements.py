from __future__ import annotations

from abc import ABC, abstractmethod
from functools import cached_property

import numpy as np

from gpaw.old.kpt_descriptor import KPointDescriptor
from gpaw.response import timer
from gpaw.response.kspair import KohnShamKPointPair
from gpaw.response.localft import add_LSDA_trans_fxc, calculate_LSDA_Wxc
from gpaw.response.pair import phase_shifted_fft_indices
from gpaw.response.site_data import AtomicSiteData
from gpaw.response.site_paw import (calculate_nonlocal_hubbard_potential,
                                    calculate_site_matrix_element_correction)
from gpaw.sphere.integrate import spherical_truncation_function_collection
from gpaw.utilities.blas import mmm


class MatrixElement(ABC):
    """Data class for transitions distributed Kohn-Sham matrix elements."""

    def __init__(self, tblocks):
        self.tblocks = tblocks
        self.array = self.zeros()
        assert self.array.shape[0] == tblocks.blocksize

    @abstractmethod
    def zeros(self):
        """Generate matrix element array with zeros."""

    @property
    def local_array_view(self):
        return self.array[:self.tblocks.nlocal]

    def get_global_array(self):
        """Get the global (all gathered) matrix element."""
        return self.tblocks.all_gather(self.array)


class MatrixElementCalculator(ABC):
    r"""Abstract base class for matrix element calculators.

    In the PAW method, Kohn-Sham matrix elements,
                            ˰
    A_(nks,n'k's') = <ψ_nks|A|ψ_n'k's'>

    can be evaluated in the space of pseudo waves using the pseudo operator
            __  __
    ˷   ˰   \   \   ˷           ˰           ˷    ˰ ˷       ˷
    A = A + /   /  |p_ai>[<φ_ai|A|φ_ai'> - <φ_ai|A|φ_ai'>]<p_ai'|
            ‾‾  ‾‾
            a   i,i'

    to which effect,
                      ˷     ˷ ˷
    A_(nks,n'k's') = <ψ_nks|A|ψ_n'k's'>

    This is an abstract base class for calculating such matrix elements for a
    number of band and spin transitions t=(n,s)->(n',s') for a given k-point
    pair k and k + q:

    A_kt = A_(nks,n'k+qs')
    """

    def __init__(self, gs, context):
        self.gs = gs
        self.context = context

    @timer('Calculate matrix element')
    def __call__(self, kptpair: KohnShamKPointPair, *args) -> MatrixElement:
        r"""Calculate the matrix element for all transitions t.

        The calculation is split into a pseudo contribution and a PAW
        correction:
               ˷
        A_kt = A_kt + ΔA_kt,

        see [PRB 103, 245110 (2021)] for additional details and references.
        """
        matrix_element = self.create_matrix_element(kptpair.tblocks, *args)
        self.add_pseudo_contribution(kptpair, matrix_element)
        self.add_paw_correction(kptpair, matrix_element)
        return matrix_element

    @abstractmethod
    def create_matrix_element(self, tblocks, *args) -> MatrixElement:
        """Return a new MatrixElement instance."""

    def add_pseudo_contribution(self, kptpair, matrix_element):
        """Add the pseudo matrix element to an output array.

        The pseudo matrix element is evaluated on the coarse real-space grid
        and integrated:

        ˷       ˷     ˰ ˷
        A_kt = <ψ_nks|A|ψ_n'k+qs'>

               /    ˷          ˰ ˷
             = | dr ψ_nks^*(r) A ψ_n'k+qs'(r)
               /
        """
        self._add_pseudo_contribution(*self.extract_pseudo_waves(kptpair),
                                      matrix_element=matrix_element)

    def extract_pseudo_waves(self, kptpair):
        """Extract the pseudo wave functions for each k-point pair transition.
        """
        ikpt1 = kptpair.ikpt1
        ikpt2 = kptpair.ikpt2

        # Map the k-points from the irreducible part of the BZ to the BZ
        # k-point K (up to a reciprocal lattice vector)
        k1_c = self.gs.ibz2bz[kptpair.K1].map_kpoint()
        k2_c = self.gs.ibz2bz[kptpair.K2].map_kpoint()

        # Fourier transform the periodic part of the pseudo waves to the coarse
        # real-space grid and map them to the BZ k-point K (up to the same
        # reciprocal lattice vector as above)
        ut1_hR = self.get_periodic_pseudo_waves(kptpair.K1, ikpt1)
        ut2_hR = self.get_periodic_pseudo_waves(kptpair.K2, ikpt2)

        # Fold out the pseudo waves to the transition index
        ut1_mytR = ut1_hR[ikpt1.h_myt]
        ut2_mytR = ut2_hR[ikpt2.h_myt]

        return k1_c, k2_c, ut1_mytR, ut2_mytR

    def add_paw_correction(self, kptpair, matrix_element):
        r"""Add the matrix element PAW correction to an output array.

        The PAW correction is calculated using the projector overlaps of the
        pseudo waves:
                __  __
                \   \   ˷     ˷              ˷     ˷
        ΔA_kt = /   /  <ψ_nks|p_ai> ΔA_aii' <p_ai'|ψ_n'k+qs'>
                ‾‾  ‾‾
                a   i,i'

        where the PAW correction tensor is calculated on a radial grid inside
        each augmentation sphere of position R_a, using the atom-centered
        partial waves φ_ai(r):
                        ˰           ˷    ˰ ˷
        ΔA_aii' = <φ_ai|A|φ_ai'> - <φ_ai|A|φ_ai'>

                  /                   ˰
                = | dr [φ_ai^*(r-R_a) A φ_ai'(r-R_a)
                  /       ˷             ˰ ˷
                        - φ_ai^*(r-R_a) A φ_ai'(r-R_a)]
        """
        ikpt1 = kptpair.ikpt1
        ikpt2 = kptpair.ikpt2

        # Map the projections from the irreducible part of the BZ to the BZ
        # k-point K
        P1h = self.gs.ibz2bz[kptpair.K1].map_projections(ikpt1.Ph)
        P2h = self.gs.ibz2bz[kptpair.K2].map_projections(ikpt2.Ph)

        # Fold out the projectors to the transition index
        assert P1h.atom_partition.comm.size == \
            P2h.atom_partition.comm.size == 1, \
            'We need access to the projections of all atoms'

        self._add_paw_correction(P1h, P2h, ikpt1.h_myt, ikpt2.h_myt,
                                 matrix_element)

    @abstractmethod
    def _add_pseudo_contribution(self, k1_c, k2_c, ut1_mytR, ut2_mytR,
                                 matrix_element: MatrixElement):
        """Add pseudo contribution based on the pseudo waves in real space."""

    @abstractmethod
    def _add_paw_correction(self, P1h, P2h, h1_myt, h2_myt,
                            matrix_element: MatrixElement):
        """Add paw correction based on the projector overlaps."""

    def get_periodic_pseudo_waves(self, K, ikpt):
        """FFT the Kohn-Sham orbitals to real space and map them from the
        irreducible k-point to the k-point in question."""
        if ikpt.nh == 0:
            return self.gs.gd.empty(0, self.gs.dtype)
        return self.gs.ibz2bz[K].map_pseudo_waves(
            self.gs.global_pd.ifft_many(ikpt.psit_hG, ikpt.ik))


class PlaneWaveMatrixElement(MatrixElement):
    def __init__(self, tblocks, qpd):
        self.qpd = qpd
        super().__init__(tblocks)

    def zeros(self):
        return self.qpd.zeros(self.tblocks.blocksize)


class PlaneWaveMatrixElementCalculator(MatrixElementCalculator):
    r"""Abstract base class for calculating plane-wave matrix elements.

    Calculates the following plane-wave matrix element for a given local
    functional of the electron (spin-)density f[n](r) = f(n(r)) and k-point
    pair (k, k + q):

    f_kt(G+q) = f_(nks,n'k+qs')(G+q) = <ψ_nks| e^-i(G+q)r f(r) |ψ_n'k+qs'>

                /
              = | dr e^-i(G+q)r ψ_nks^*(r) ψ_n'k+qs'(r) f(r)
                /
    """

    def __init__(self, gs, context,
                 rshelmax: int = -1,
                 rshewmin: float | None = None):
        """Construct the PlaneWaveMatrixElementCalculator.

        Parameters
        ----------
        rshelmax : int
            The maximum index l (l < 6) to use in the expansion of f(r) into
            real spherical harmonics for the PAW correction.
        rshewmin : float or None
            If None, the f(r) will be fully expanded up to the chosen lmax.
            Given as a float (0 < rshewmin < 1), rshewmin indicates what
            coefficients to use in the expansion. If any (l,m) coefficient
            contributes with less than a fraction of rshewmin on average, it
            will not be included.
        """
        super().__init__(gs, context)

        # Expand local functional in real spherical harmonics around each atom
        rshe_a = []
        for a, micro_setup in enumerate(self.gs.micro_setups):
            rshe, info_string = micro_setup.expand_function(
                self.add_f, lmax=rshelmax, wmin=rshewmin)
            self.print_rshe_info(a, info_string)
            rshe_a.append(rshe)
        self.rshe_a = rshe_a

        # PAW correction tensor for a given q_c
        self._currentq_c = None
        self._F_aGii = None

    _is_unity_f = False

    @cached_property
    def _cached_f_R(self):
        if self._is_unity_f:
            return None
        n_sR, gd = self.gs.get_all_electron_density(gridrefinement=1)
        f_R = gd.zeros()
        self.add_f(gd, n_sR, f_R)
        return f_R

    @abstractmethod
    def add_f(gd, n_sx, f_x):
        """Add the local functional f(n(r)) to the f_x output array."""

    def print_rshe_info(self, a, info_string):
        """Print information about the functional expansion at atom a."""
        info_string = f'RSHE of atom {a}:\n' + info_string
        self.context.print(info_string.replace('\n', '\n    ') + '\n')

    def initialize_paw_corrections(self, qpd):
        """Initialize the PAW corrections ahead of the actual calculation."""
        self.get_paw_corrections(qpd)

    def get_paw_corrections(self, qpd):
        """Get PAW corrections corresponding to a specific q-vector."""
        if self._currentq_c is None \
           or not np.allclose(qpd.q_c, self._currentq_c):
            with self.context.timer('Initialize PAW corrections'):
                self._F_aGii = self.gs.matrix_element_paw_corrections(
                    qpd, self.rshe_a, comm=self.context.comm)
                self._currentq_c = qpd.q_c
        return self._F_aGii

    @staticmethod
    def create_matrix_element(tblocks, qpd):
        return PlaneWaveMatrixElement(tblocks, qpd)

    def add_pseudo_contribution(self, kptpair, matrix_element):
        ikpt1 = kptpair.ikpt1
        ikpt2 = kptpair.ikpt2
        k1_c = self.gs.ibz2bz[kptpair.K1].map_kpoint()
        k2_c = self.gs.ibz2bz[kptpair.K2].map_kpoint()
        ut1_hR = self.get_periodic_pseudo_waves(kptpair.K1, ikpt1)
        ut2_hR = self.get_periodic_pseudo_waves(kptpair.K2, ikpt2)
        self._add_pseudo_contribution_from_h(
            k1_c, k2_c, ut1_hR, ut2_hR, ikpt1.h_myt, ikpt2.h_myt,
            matrix_element)

    @timer('Calculate pseudo matrix element')
    def _add_pseudo_contribution(self, k1_c, k2_c, ut1_mytR, ut2_mytR,
                                 matrix_element: PlaneWaveMatrixElement):
        r"""Add the pseudo matrix element to the output array.

        The pseudo matrix element is evaluated on the coarse real-space grid
        and FFT'ed to reciprocal space,

        ˷           /               ˷          ˷
        f_kt(G+q) = | dr e^-i(G+q)r ψ_nks^*(r) ψ_n'k+qs'(r) f(r)
                    /V0
                                 ˷          ˷
                  = FFT_G[e^-iqr ψ_nks^*(r) ψ_n'k+qs'(r) f(r)]

        where the Kohn-Sham orbitals are normalized to the unit cell and the
        functional f[n](r+R)=f(r) is lattice periodic.
        """
        self._add_pseudo_contribution_from_h(
            k1_c, k2_c, ut1_mytR, ut2_mytR, None, None, matrix_element)

    @timer('Calculate pseudo matrix element')
    def _add_pseudo_contribution_from_h(
            self, k1_c, k2_c, ut1_R, ut2_R, h1_myt, h2_myt,
            matrix_element: PlaneWaveMatrixElement):
        qpd = matrix_element.qpd
        f_mytG = matrix_element.local_array_view
        nt = len(f_mytG)
        if nt == 0:
            return
        Q_G = phase_shifted_fft_indices(k1_c, k2_c, qpd)
        f_R = self._cached_f_R
        dv = self.gs.gd.dv
        tchunk = 64
        ft_buf = np.empty((min(tchunk, nt), *self.gs.gd.N_c), dtype=complex)
        for t0 in range(0, nt, tchunk):
            t1 = min(t0 + tchunk, nt)
            buf = ft_buf[:t1 - t0]
            if h1_myt is None:
                np.conj(ut1_R[t0:t1], out=buf)
                buf *= ut2_R[t0:t1]
            else:
                np.conj(ut1_R[h1_myt[t0:t1]], out=buf)
                buf *= ut2_R[h2_myt[t0:t1]]
            if f_R is not None:
                buf *= f_R[np.newaxis]
            f_mytG[t0:t1] += qpd.fft_many(buf, 0, Q_G) * dv

    @timer('Evaluate pseudo matrix element')
    def _evaluate_pseudo_matrix_element(self, ut1_mytR, ut2_mytR):
        """Evaluate the pseudo matrix element in real-space."""
        nt_mytR = ut1_mytR.conj() * ut2_mytR
        f_R = self._cached_f_R
        if f_R is None:
            return nt_mytR
        return nt_mytR * f_R[np.newaxis]

    @timer('Calculate the matrix-element PAW corrections')
    def _add_paw_correction(self, P1h, P2h, h1_myt, h2_myt,
                            matrix_element: PlaneWaveMatrixElement):
        r"""Add the matrix-element PAW correction to the output array.

        The correction is calculated from
                     __  __
                     \   \   ˷     ˷     ˷    ˷
        Δf_kt(G+q) = /   /  <ψ_nks|p_ai><p_ai'|ψ_n'k+qs'> F_aii'(G+q)
                     ‾‾  ‾‾
                     a   i,i'

        where the matrix-element PAW correction tensor is given by:

                      /
        F_aii'(G+q) = | dr e^-i(G+q)r [φ_ai^*(r-R_a) φ_ai'(r-R_a)
                      /                  ˷             ˷
                                       - φ_ai^*(r-R_a) φ_ai'(r-R_a)] f[n](r)
        """
        f_mytG = matrix_element.local_array_view
        nt = len(f_mytG)
        if nt == 0:
            return
        F_aGii = self.get_paw_corrections(matrix_element.qpd)
        if hasattr(F_aGii, 'contract_transitions'):
            F_aGii.contract_transitions(P1h, P2h, h1_myt, h2_myt, f_mytG)
            return
        for a, F_Gii in enumerate(F_aGii):
            P1_h1i = np.ascontiguousarray(P1h[a], dtype=complex)
            P2_h2i = np.ascontiguousarray(P2h[a], dtype=complex)
            nh1, ni = P1_h1i.shape
            nh2 = P2_h2i.shape[0]
            nG = F_Gii.shape[0]
            if ni == 0 or nG == 0:
                continue
            tchunk = max(16, min(256, (64 * 1024 * 1024) // (nG * ni * 16)))
            hchunk = max(16, (64 * 1024 * 1024) // (nG * ni * 16))
            if nh1 <= nh2:
                F_iGj = np.ascontiguousarray(
                    F_Gii.transpose(1, 0, 2), dtype=complex).reshape(
                        (ni, nG * ni))
                if nh1 <= hchunk:
                    PF_h1Gj = np.empty((nh1, nG * ni), dtype=complex)
                    mmm(1.0, np.ascontiguousarray(P1_h1i.conj()), 'N',
                        F_iGj, 'N', 0.0, PF_h1Gj)
                    PF_h1Gj = PF_h1Gj.reshape((nh1, nG, ni))
                    for t0 in range(0, nt, tchunk):
                        t1 = min(t0 + tchunk, nt)
                        f_mytG[t0:t1] += np.matmul(
                            PF_h1Gj[h1_myt[t0:t1]],
                            P2_h2i[h2_myt[t0:t1]][..., np.newaxis])[..., 0]
                else:
                    PF_buf = np.empty((hchunk, nG * ni), dtype=complex)
                    for h0 in range(0, nh1, hchunk):
                        h1 = min(h0 + hchunk, nh1)
                        hc = h1 - h0
                        idx = np.flatnonzero((h1_myt >= h0) & (h1_myt < h1))
                        if len(idx) == 0:
                            continue
                        PF_hcGj = PF_buf[:hc]
                        mmm(1.0, np.ascontiguousarray(P1_h1i[h0:h1].conj()),
                            'N', F_iGj, 'N', 0.0, PF_hcGj)
                        PF_hcGj = PF_hcGj.reshape((hc, nG, ni))
                        for i0 in range(0, len(idx), tchunk):
                            sub = idx[i0:i0 + tchunk]
                            f_mytG[sub] += np.matmul(
                                PF_hcGj[h1_myt[sub] - h0],
                                P2_h2i[h2_myt[sub]][..., np.newaxis])[..., 0]
            else:
                F_jGi = np.ascontiguousarray(
                    F_Gii.transpose(2, 0, 1), dtype=complex).reshape(
                        (ni, nG * ni))
                if nh2 <= hchunk:
                    PF_h2Gi = np.empty((nh2, nG * ni), dtype=complex)
                    mmm(1.0, P2_h2i, 'N', F_jGi, 'N', 0.0, PF_h2Gi)
                    PF_h2Gi = PF_h2Gi.reshape((nh2, nG, ni))
                    for t0 in range(0, nt, tchunk):
                        t1 = min(t0 + tchunk, nt)
                        f_mytG[t0:t1] += np.matmul(
                            PF_h2Gi[h2_myt[t0:t1]],
                            P1_h1i[h1_myt[t0:t1]].conj()[..., np.newaxis]
                        )[..., 0]
                else:
                    PF_buf = np.empty((hchunk, nG * ni), dtype=complex)
                    for h0 in range(0, nh2, hchunk):
                        h1 = min(h0 + hchunk, nh2)
                        hc = h1 - h0
                        idx = np.flatnonzero((h2_myt >= h0) & (h2_myt < h1))
                        if len(idx) == 0:
                            continue
                        PF_hcGi = PF_buf[:hc]
                        mmm(1.0, np.ascontiguousarray(P2_h2i[h0:h1]),
                            'N', F_jGi, 'N', 0.0, PF_hcGi)
                        PF_hcGi = PF_hcGi.reshape((hc, nG, ni))
                        for i0 in range(0, len(idx), tchunk):
                            sub = idx[i0:i0 + tchunk]
                            f_mytG[sub] += np.matmul(
                                PF_hcGi[h2_myt[sub] - h0],
                                P1_h1i[h1_myt[sub]].conj()[..., np.newaxis]
                            )[..., 0]


class NewPairDensityCalculator(PlaneWaveMatrixElementCalculator):
    r"""Class for calculating pair densities

    n_kt(G+q) = n_(nks,n'k+qs')(G+q) = <ψ_nks| e^-i(G+q)r |ψ_n'k+qs'>
    """
    _is_unity_f = True

    def __init__(self, gs, context):
        super().__init__(gs, context,
                         # Expanding f(r) = 1 in real spherical harmonics only
                         # involves l = 0
                         rshelmax=0)

    def add_f(self, gd, n_sx, f_x):
        f_x[:] += 1.

    def print_rshe_info(self, *args):
        # The expansion in spherical harmonics is trivial (l = 0), so there is
        # no need to print anything
        pass


class TransversePairPotentialCalculator(PlaneWaveMatrixElementCalculator):
    r"""Calculator for the transverse magnetic pair potential.

    The transverse magnetic pair potential is a plane-wave matrix element
    where the local functional is the transverse LDA kernel:

    W^⟂_kt(G+q) = W^⟂_(nks,n'k+qs')(G+q)

                = <ψ_nks| e^-i(G+q)r f_LDA^-+(r) |ψ_n'k+qs'>
    """

    def add_f(self, gd, n_sx, f_x):
        return add_LSDA_trans_fxc(gd, n_sx, f_x, fxc='ALDA')


class SiteMatrixElement(MatrixElement):
    def __init__(self, tblocks, q_c, sites):
        self.q_c = q_c
        self.sites = sites
        super().__init__(tblocks)

    def zeros(self):
        return np.zeros(
            (self.tblocks.blocksize, len(self.sites), self.sites.npartitions),
            dtype=complex)


class SiteMatrixElementCalculator(MatrixElementCalculator):
    r"""Class for calculating site matrix elements.

    The site matrix elements are defined as the expectation value of any local
    functional of the electron density f[n](r) = f(n(r)), evaluated on a given
    site a for every site partitioning p. The sites are defined in terms of
    smooth truncation functions Θ(r∊Ω_ap), interpolating smoothly between unity
    for positions inside the spherical site volume and zero outside it:

    f^ap_kt = f^ap_(nks,n'k+qs') = <ψ_nks|Θ(r∊Ω_ap)f(r)|ψ_n'k+qs'>

             /
           = | dr Θ(r∊Ω_ap) f(r) ψ_nks^*(r) ψ_n'k+qs'(r)
             /

    For details, see [publication in preparation].
    """

    def __init__(self, gs, context, sites,
                 rshelmax: int = -1,
                 rshewmin: float | None = None):
        """Construct the SiteMatrixElementCalculator.

        Parameters
        ----------
        rshelmax : int
            The maximum index l (l < 6) to use in the expansion of f(r) into
            real spherical harmonics for the PAW correction.
        rshewmin : float or None
            If None, the f(r) will be fully expanded up to the chosen lmax.
            Given as a float (0 < rshewmin < 1), rshewmin indicates what
            coefficients to use in the expansion. If any (l,m) coefficient
            contributes with less than a fraction of rshewmin on average, it
            will not be included.
        """
        super().__init__(gs, context)
        self.sites = sites
        self.site_data = AtomicSiteData(self.gs, sites)

        # Expand local functional in real spherical harmonics around each site
        rshe_a = []
        for a, micro_setup in enumerate(self.site_data.micro_setup_a):
            rshe, info_string = micro_setup.expand_function(
                self.add_f, lmax=rshelmax, wmin=rshewmin)
            self.print_rshe_info(a, info_string)
            rshe_a.append(rshe)
        self.rshe_a = rshe_a

        # PAW correction tensor
        self._F_apii = None
        self._F_aipj = None
        self._F_ajpi = None

    _is_unity_f = False

    @cached_property
    def _cached_f_R(self):
        if self._is_unity_f:
            return None
        n_sR, gd = self.gs.get_all_electron_density(gridrefinement=1)
        f_R = gd.zeros()
        self.add_f(gd, n_sR, f_R)
        return f_R

    @abstractmethod
    def add_f(self, gd, n_sx, f_x):
        """Add the local functional f(n(r)) to the f_x output array."""

    def print_rshe_info(self, a, info_string):
        """Print information about the expansion at site a."""
        A = self.sites.A_a[a]  # Atomic index of site a
        info_string = f'RSHE of site {a} (atom {A}):\n' + info_string
        self.context.print(info_string.replace('\n', '\n    ') + '\n')

    def get_paw_correction_tensor(self):
        if self._F_apii is None:
            self._F_apii = self.calculate_paw_correction_tensor()
            self._F_aipj = [
                np.ascontiguousarray(
                    F_pii.transpose(1, 0, 2), dtype=complex).reshape(
                        (F_pii.shape[1], F_pii.shape[0] * F_pii.shape[2]))
                for F_pii in self._F_apii]
            self._F_ajpi = [
                np.ascontiguousarray(
                    F_pii.transpose(2, 0, 1), dtype=complex).reshape(
                        (F_pii.shape[2], F_pii.shape[0] * F_pii.shape[1]))
                for F_pii in self._F_apii]
        return self._F_apii

    def calculate_paw_correction_tensor(self):
        """Calculate the site matrix element correction tensor F_ii'^ap."""
        F_apii = []
        for rshe, A, rc_p, lambd_p in zip(
                self.rshe_a, self.sites.A_a,
                self.sites.rc_ap, self.site_data.lambd_ap):
            # Calculate the PAW correction
            pawdata = self.gs.pawdatasets.by_atom[A]
            F_apii.append(calculate_site_matrix_element_correction(
                pawdata, rshe, rc_p, self.site_data.drcut, lambd_p))

        return F_apii

    def create_matrix_element(self, tblocks, q_c):
        return SiteMatrixElement(tblocks, q_c, self.sites)

    @timer('Calculate pseudo site matrix element')
    def _add_pseudo_contribution(self, k1_c, k2_c, ut1_mytR, ut2_mytR,
                                 matrix_element: SiteMatrixElement):
        """Add the pseudo site matrix element to the output array.

        The pseudo matrix element is evaluated on the coarse real-space grid
        and integrated together with the smooth truncation function,

        ˷         /                   ˷          ˷
        f^ap_kt = | dr Θ(r∊Ω_ap) f(r) ψ_nks^*(r) ψ_n'k+qs'(r)
                  /

        where the Kohn-Sham orbitals are normalized to the unit cell.
        """
        # Construct pseudo waves with Bloch phases
        r_Rc = np.transpose(self.gs.ibz2bz.r_cR,  # scaled grid coordinates
                            (1, 2, 3, 0))
        psit1_mytR = np.exp(2j * np.pi * r_Rc @ k1_c)[np.newaxis] * ut1_mytR
        psit2_mytR = np.exp(2j * np.pi * r_Rc @ k2_c)[np.newaxis] * ut2_mytR
        # Calculate real-space pair densities ñ_kt(r)
        nt_mytR = psit1_mytR.conj() * psit2_mytR
        # Evaluate the local functional f(n(r)) on the coarse real-space grid
        # NB: Here we assume that f(r) is sufficiently smooth to be represented
        # on a regular grid (unlike the wave functions).
        f_R = self._cached_f_R

        # Set up spherical truncation function collection on the coarse
        # real-space grid with a KPointDescriptor including only the q-point.
        qd = KPointDescriptor([matrix_element.q_c])
        stfc = spherical_truncation_function_collection(
            self.gs.gd, self.site_data.spos_ac,
            self.sites.rc_ap, self.site_data.drcut, self.site_data.lambd_ap,
            kd=qd, dtype=complex)

        # Integrate Θ(r∊Ω_ap) f(r) ñ_kt(r)
        ntlocal = nt_mytR.shape[0]
        ft_amytp = {a: np.empty((ntlocal, self.sites.npartitions),
                                dtype=complex)
                    for a in range(len(self.sites))}
        integrand_mytR = nt_mytR if f_R is None else nt_mytR * f_R[np.newaxis]
        stfc.integrate(integrand_mytR, ft_amytp, q=0)

        # Add integral to output array
        f_mytap = matrix_element.local_array_view
        for a in range(len(self.sites)):
            f_mytap[:, a] += ft_amytp[a]

    @timer('Calculate site matrix element PAW correction')
    def _add_paw_correction(self, P1h, P2h, h1_myt, h2_myt,
                            matrix_element: SiteMatrixElement):
        r"""Add the site matrix element PAW correction to the output array.

        For every site a, we only need a PAW correction for that site itself,
                   __
                   \   ˷     ˷              ˷     ˷
        Δf^ap_kt = /  <ψ_nks|p_ai> F_apii' <p_ai'|ψ_n'k+qs'>
                   ‾‾
                   i,i'

        where F_apii' is the site matrix element correction tensor.
        """
        f_mytap = matrix_element.local_array_view
        nt = len(f_mytap)
        if nt == 0:
            return
        F_apii = self.get_paw_correction_tensor()
        tchunk = 256
        for a, (A, F_pii, F_ipj, F_jpi) in enumerate(
                zip(self.sites.A_a, F_apii, self._F_aipj, self._F_ajpi)):
            P1_h1i = np.ascontiguousarray(P1h[A], dtype=complex)
            P2_h2i = np.ascontiguousarray(P2h[A], dtype=complex)
            nh1, ni = P1_h1i.shape
            nh2 = P2_h2i.shape[0]
            np_ = F_pii.shape[0]
            if ni == 0 or np_ == 0:
                continue
            if nh1 <= nh2:
                PF_h1pj = np.empty((nh1, np_ * ni), dtype=complex)
                mmm(1.0, P1_h1i.conj(), 'N', F_ipj, 'N', 0.0, PF_h1pj)
                PF_h1pj = PF_h1pj.reshape((nh1, np_, ni))
                for t0 in range(0, nt, tchunk):
                    t1 = min(t0 + tchunk, nt)
                    f_mytap[t0:t1, a] += np.matmul(
                        PF_h1pj[h1_myt[t0:t1]],
                        P2_h2i[h2_myt[t0:t1]][..., np.newaxis])[..., 0]
            else:
                PF_h2pi = np.empty((nh2, np_ * ni), dtype=complex)
                mmm(1.0, P2_h2i, 'N', F_jpi, 'N', 0.0, PF_h2pi)
                PF_h2pi = PF_h2pi.reshape((nh2, np_, ni))
                for t0 in range(0, nt, tchunk):
                    t1 = min(t0 + tchunk, nt)
                    f_mytap[t0:t1, a] += np.matmul(
                        PF_h2pi[h2_myt[t0:t1]],
                        P1_h1i[h1_myt[t0:t1]].conj()[..., np.newaxis])[..., 0]


class SitePairDensityCalculator(SiteMatrixElementCalculator):
    """Class for calculating site pair densities.

    The site pair density corresponds to a site matrix element with f(r) = 1:

    n^ap_(nks,n'k+qs') = <ψ_nks|Θ(r∊Ω_ap)|ψ_n'k+qs'>
    """
    _is_unity_f = True

    def __init__(self, gs, context, sites):
        super().__init__(gs, context, sites,
                         # Expanding f(r) = 1 in real spherical harmonics only
                         # involves l = 0
                         rshelmax=0)

    def add_f(self, gd, n_sx, f_x):
        f_x[:] += 1.

    def print_rshe_info(self, *args):
        # The expansion in spherical harmonics is trivial (l = 0), so there is
        # no need to print anything
        pass


class SiteZeemanPairEnergyCalculator(SiteMatrixElementCalculator):
    """Class for calculating site Zeeman pair energies.

    The site Zeeman pair energy is defined as the site matrix element with
    f(r) = - W_xc^z(r):

    E^(Z,ap)_(nks,n'k+qs') = - <ψ_nks|Θ(r∊Ω_ap)W_xc^z(r)|ψ_n'k+qs'>
    """
    def add_f(self, gd, n_sx, f_x):
        f_x[:] += - calculate_LSDA_Wxc(gd, n_sx, self.gs.xcname)


class SiteSpinPairEnergyCalculator(SiteMatrixElementCalculator):
    """Class for calculating site spin pair energies.

    The site spin pair energy is defined as the site matrix element with
    f(r) = B^xc(r) = - |W_xc^z(r)|:

    d^(xc,ap)_(nks,n'k+qs') = - <ψ_nks|Θ(r∊Ω_ap)|W_xc^z(r)||ψ_n'k+qs'>
    """
    def add_f(self, gd, n_sx, f_x):
        f_x[:] += - np.abs(calculate_LSDA_Wxc(gd, n_sx, self.gs.xcname))

    def _add_paw_correction(self, P1h, P2h, h1_myt, h2_myt, matrix_element):
        # Add usual PAW correction to d^(xc,ap)
        super()._add_paw_correction(P1h, P2h, h1_myt, h2_myt, matrix_element)
        # If relevant, add Hubbard correction to the matrix element
        if self.gs.pawdatasets.includes_hubbard_corrections:
            self._add_hubbard_correction(P1h, P2h, h1_myt, h2_myt,
                                         matrix_element)

    def _add_hubbard_correction(self, P1h, P2h, h1_myt, h2_myt,
                                matrix_element: SiteMatrixElement):
        r"""Add the correction to the matrix elements required in MFT
        calculations based on DTF+U.

        The correction is given by:
                        __
                        \   ˷     ˷                      ˷     ˷
        Δd^(xc,a)_kt =  /  <ψ_nks|p_ai> W^(U,a)_(z,ii') <p_ai'|ψ_n'k+qs'>
                        ‾‾
                        i,i'

        where W^(U,a)_(z,ii') = - U^a m^a_(ii') / 2 is the nonlocal magnetic
        Hubbard potential and m^a_(ii') is the nonlocal magnetization matrix
        magnitude.
        """
        d_mytap = matrix_element.local_array_view
        if len(d_mytap) == 0:
            return
        for a, A in enumerate(self.sites.A_a):
            if a in self.WzU_aii:  # Hubbard corrected sites
                WzU_ii = self.WzU_aii[a]
                PW_h1i = P1h[A].conj() @ WzU_ii
                Ddxc_myt = np.sum(PW_h1i[h1_myt] * P2h[A][h2_myt], axis=1)
                d_mytap[:, a] += Ddxc_myt[:, np.newaxis]

    @cached_property
    def WzU_aii(self) -> dict[int, np.ndarray]:
        WzU_aii: dict[int, np.ndarray] = {}
        for a, A in enumerate(self.sites.A_a):
            pawdata = self.gs.pawdatasets.by_atom[A]
            if pawdata.hubbard_u is not None:
                WzU_aii[a] = calculate_nonlocal_hubbard_potential(
                    self.gs.density.D_asp[A], pawdata)
        return WzU_aii
