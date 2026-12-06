from collections import OrderedDict
from collections.abc import Sequence
from functools import cached_property
import hashlib

import numpy as np

import gpaw.cgpaw as cgpaw
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.old.projections import Projections
from gpaw.utilities.blas import gemmdot


_MAX_MAP_CACHE = 64
_MAX_PERM_CACHE = 64
_MAX_PERM_CACHE_BYTES = 16 * 1024 * 1024


class IBZ2BZMaps(Sequence):
    """Sequence of data maps from k-points in the IBZ to the full BZ.

    The sequence is indexed by the BZ index K."""

    def __init__(self, kd, spos_ac, R_asii, N_c):
        """Construct the IBZ2BZMapper.

        Parameters
        ----------
        kd : KPointDescriptor
        spos_ac : np.array
            Scaled atomic positions
        R_asii : list
            Rotations of the PAW projections under symmetry transformations
        N_c : iterable of 3 ints
            Number of grid points along axes
        """
        self.kd = kd
        self.spos_ac = spos_ac
        self.R_asii = R_asii

        # Store separable 1D grid axes; full 3D r_cR is constructed lazily
        self._N_c = tuple(int(n) for n in N_c)
        self._r_1d = tuple(
            np.linspace(0, 1, N, endpoint=False) for N in self._N_c)

        # Deduplicate species rotation matrices (O(N_species * N_sym * ni^2))
        self._R_species_sii_T = []
        self._species_id_a = []
        species_atoms: dict[int, list[int]] = {}
        seen: dict[tuple, int] = {}
        for a, R_sii in enumerate(R_asii):
            R_arr = np.asarray(R_sii)
            key = (
                R_arr.shape,
                R_arr.dtype.str,
                hashlib.blake2b(
                    np.ascontiguousarray(R_arr).tobytes(),
                    digest_size=16).digest(),
            )
            sid = seen.get(key)
            if sid is None:
                sid = len(self._R_species_sii_T)
                seen[key] = sid
                self._R_species_sii_T.append(
                    np.ascontiguousarray(R_arr.swapaxes(1, 2)))
            self._species_id_a.append(sid)
            species_atoms.setdefault(sid, []).append(a)
        self._species_atoms = {
            sid: np.asarray(atoms, dtype=int)
            for sid, atoms in species_atoms.items()}

        self._maps: OrderedDict[int, IBZ2BZMap] = OrderedDict()
        self._perm_cache = OrderedDict()

    @cached_property
    def r_cR(self):
        """Scaled coordinates of the real-space grid (lazy)."""
        return np.array(np.meshgrid(*self._r_1d, indexing='ij'))

    @classmethod
    def from_calculator(cls, calc):
        R_asii = calc.setups.atomrotations.get_R_asii()
        return cls(calc.wfs.kd, calc.spos_ac, R_asii, calc.wfs.gd.N_c)

    def __len__(self):
        return len(self.kd.bzk_kc)

    def __getitem__(self, K):
        K_int = int(K)
        cached = self._maps.get(K_int)
        if cached is not None:
            self._maps.move_to_end(K_int)
            return cached

        kd = self.kd
        s = int(kd.sym_k[K_int])
        R_species_ii_T = [R_sii_T[s] for R_sii_T in self._R_species_sii_T]
        m = IBZ2BZMap(
            kd.ibzk_kc[kd.bz2ibz_k[K_int]],
            self.get_rotation_matrix(s),
            self.get_atomic_permutations(s),
            None,
            kd.time_reversal_k[K_int],
            self.spos_ac,
            self.kd.bzk_kc[K_int],
            None,
            perm_cache=self._perm_cache,
            sym_idx=s,
            _r_1d=self._r_1d,
            _maps_parent=self,
            _R_species_ii_T=R_species_ii_T,
            _species_id_a=self._species_id_a,
            _species_atoms=self._species_atoms)
        if len(self._maps) >= _MAX_MAP_CACHE:
            self._maps.popitem(last=False)
        self._maps[K_int] = m
        return m

    def get_symmetry_transformations(self, s):
        return (self.get_rotation_matrix(s),
                self.get_atomic_permutations(s),
                self.get_projections_rotations(s))

    def get_rotation_matrix(self, s):
        """Coordinate rotation matrix, mapping IBZ -> K."""
        U_cc = self.kd.symmetry.op_scc[s]
        return U_cc

    def get_atomic_permutations(self, s):
        """Permutations of atomic indices in the IBZ -> K map."""
        b_a = self.kd.symmetry.a_sa[s]  # Atom a is mapped onto atom b
        return b_a

    def get_projections_rotations(self, s):
        """Rotations of the PAW projections for the IBZ -> K mapping."""
        R_aii = [R_sii[s] for R_sii in self.R_asii]
        return R_aii


class IBZ2BZMap:
    """Functionality to map orbitals from the IBZ to a specific k-point K."""

    def __init__(self, ik_c, U_cc, b_a, R_aii,
                 time_reversal, spos_ac, k_c, r_cR=None,
                 perm_cache=None, sym_idx=None, *,
                 _r_1d=None, _maps_parent=None,
                 _R_species_ii_T=None, _species_id_a=None,
                 _species_atoms=None):
        """Construct the IBZ2BZMap."""
        self.ik_c = ik_c
        self.k_c = k_c  # k_c in 1:st BZ that IBZ-kpoint is mapped to
        self._r_cR = r_cR
        self._r_1d = _r_1d
        self._maps_parent = _maps_parent
        self.U_cc = U_cc
        self.b_a = b_a
        self._R_aii = R_aii
        self._R_species_ii_T = _R_species_ii_T
        self._species_id_a = _species_id_a
        self._species_atoms = _species_atoms
        self.time_reversal = time_reversal

        self.spos_ac = spos_ac
        self._is_identity = bool((self.U_cc == np.eye(3)).all())
        self._perm_cache = (perm_cache if perm_cache is not None
                            else OrderedDict())
        self._sym_idx = sym_idx

    @property
    def r_cR(self):
        if self._r_cR is not None:
            return self._r_cR
        if self._maps_parent is not None:
            return self._maps_parent.r_cR
        if self._r_1d is not None:
            self._r_cR = np.array(np.meshgrid(*self._r_1d, indexing='ij'))
            return self._r_cR
        return None

    @property
    def R_aii(self):
        if self._R_aii is not None:
            return self._R_aii
        return [self._R_species_ii_T[sid].T for sid in self._species_id_a]

    def _get_grid_permutation(self, N_c):
        key = (
            self._sym_idx
            if self._sym_idx is not None
            else tuple(int(v) for v in self.U_cc.ravel()),
            tuple(N_c),
        )
        perm = self._perm_cache.get(key)
        if perm is not None:
            if isinstance(self._perm_cache, OrderedDict):
                self._perm_cache.move_to_end(key)
            return perm
        i_cr = np.dot(self.U_cc.T, np.indices(N_c).reshape((3, -1)))
        perm = np.ravel_multi_index(i_cr, N_c, 'wrap')
        if int(np.prod(N_c)) < 2**31:
            perm = perm.astype(np.int32, copy=False)
        perm = np.ascontiguousarray(perm)
        perm_bytes = int(perm.nbytes)
        if perm_bytes <= _MAX_PERM_CACHE_BYTES:
            total_bytes = sum(int(p.nbytes) for p in self._perm_cache.values())
            while (self._perm_cache and (
                    len(self._perm_cache) >= _MAX_PERM_CACHE
                    or total_bytes + perm_bytes > _MAX_PERM_CACHE_BYTES)):
                if isinstance(self._perm_cache, OrderedDict):
                    _, ev = self._perm_cache.popitem(last=False)
                else:
                    ev = self._perm_cache.pop(next(iter(self._perm_cache)))
                total_bytes -= int(ev.nbytes)
            self._perm_cache[key] = perm
        return perm

    def map_kpoint(self):
        """Get the relative k-point coordinates after the IBZ -> K mapping.

        NB: The mapped k-point can lie outside the BZ, but will always be
        related to kd.bzk_kc[K] by a reciprocal lattice vector.
        """
        # Apply symmetry operations to the irreducible k-point
        sign = 1 - 2 * self.time_reversal
        k_c = sign * self.U_cc @ self.ik_c

        return k_c

    def map_pseudo_wave(self, ut_R):
        """Map the periodic part of the pseudo wave from the IBZ -> K.

        For the symmetry operator U, which maps K = U ik, where ik is the
        irreducible BZ k-point and K does not necessarily lie within the 1BZ,

        psit_K(r) = psit_ik(U^T r)

        The mapping takes place on the coarse real-space grid.
        """
        # Apply symmetry operations to the periodic part of the pseudo wave
        if not self._is_identity:
            N_c = ut_R.shape
            i = self._get_grid_permutation(N_c)
            utout_R = ut_R.ravel()[i].reshape(N_c)
        else:
            utout_R = ut_R.copy()
        if self.time_reversal:
            utout_R = utout_R.conj()

        assert utout_R is not ut_R, \
            "We don't want the output array to point back at the input array"

        return utout_R

    def map_pseudo_waves(self, ut_nR, *, out=None, allow_view: bool = False):
        """Batch-map periodic parts of pseudo waves from IBZ -> K.

        By default returns a fresh array (preserving the public fresh-result
        contract). Internal callers may pass ``out=`` to write directly into a
        destination buffer or ``allow_view=True`` to permit a zero-copy view
        for identity maps without time reversal.
        """
        if len(ut_nR) == 0:
            if out is not None:
                assert out.shape == ut_nR.shape
                return out
            return ut_nR if allow_view else ut_nR.copy()

        if self._is_identity:
            if not self.time_reversal:
                if out is not None:
                    if out is not ut_nR:
                        np.copyto(out, ut_nR)
                    return out
                return ut_nR if allow_view else ut_nR.copy()
            if out is not None:
                np.conj(ut_nR, out=out)
                return out
            return np.conj(ut_nR)

        N_c = ut_nR.shape[1:]
        i = self._get_grid_permutation(N_c)
        n = ut_nR.shape[0]
        if out is None:
            utout_nR = np.empty_like(ut_nR, order='C')
        else:
            assert out.shape == ut_nR.shape
            if np.shares_memory(ut_nR, out):
                ut_nR = ut_nR.copy()
            utout_nR = out

        gather_fn = getattr(cgpaw, 'map_pseudo_waves_gather', None)
        if (gather_fn is not None
                and ut_nR.flags.c_contiguous
                and utout_nR.flags.c_contiguous
                and ut_nR.flags.aligned
                and utout_nR.flags.aligned
                and i.flags.c_contiguous
                and i.flags.aligned
                and ut_nR.dtype.isnative
                and utout_nR.dtype.isnative
                and i.dtype.isnative
                and ut_nR.dtype == utout_nR.dtype
                and ut_nR.dtype in (np.complex128, np.float64)
                and i.dtype in (np.int32, np.int64)
                and not np.shares_memory(ut_nR, utout_nR)
                and not np.shares_memory(i, utout_nR)):
            gather_fn(
                ut_nR.reshape((n, -1)), i, utout_nR.reshape((n, -1)),
                int(bool(self.time_reversal)))
            return utout_nR

        src_2d = ut_nR.reshape((n, -1))
        if utout_nR.flags.c_contiguous:
            np.take(src_2d, i, axis=1, out=utout_nR.reshape((n, -1)))
        else:
            utout_nR[:] = src_2d[:, i].reshape(ut_nR.shape)
        if self.time_reversal:
            np.conj(utout_nR, out=utout_nR)
        return utout_nR

    def map_pseudo_wave_to_BZ(self, ut_R):
        """Map the periodic part of wave function from IBZ -> k in BZ.

        Parameters
        ----------
        ut_R: np.array
              Periodic part of pseudo wf at IBZ k-point
        """
        # Map the pseudo wave and K-point using symmetry operations
        utout_R = self.map_pseudo_wave(ut_R)
        kpt_shift_c = self.map_kpoint() - self.k_c

        # Check if the resulting K-point already resides inside the BZ
        if np.allclose(kpt_shift_c, 0.0):
            return utout_R

        # Check that the mapped k-point differ from the BZ K-point by
        # a reciprocal lattice vector G
        assert np.allclose((kpt_shift_c - np.round(kpt_shift_c)), 0.0)

        # Add a phase e^iG.r to the periodic part of the wf via 1D phases
        if self._r_1d is not None:
            r0, r1, r2 = self._r_1d
            p0 = np.exp(
                2j * np.pi * kpt_shift_c[0] * r0)[:, np.newaxis, np.newaxis]
            p1 = np.exp(
                2j * np.pi * kpt_shift_c[1] * r1)[np.newaxis, :, np.newaxis]
            p2 = np.exp(
                2j * np.pi * kpt_shift_c[2] * r2)[np.newaxis, np.newaxis, :]
            out = utout_R * p0
            out *= p1
            out *= p2
            return out
        return utout_R * np.exp(2j * np.pi * gemmdot(kpt_shift_c, self.r_cR))

    def _get_phase_a(self):
        if len(self.spos_ac) == 0:
            return np.empty(0, dtype=complex)
        cell_shift_ac = self.spos_ac @ self.U_cc - self.spos_ac[self.b_a]
        assert np.allclose(cell_shift_ac.round(), cell_shift_ac, atol=1e-6)
        return np.exp(2j * np.pi * (cell_shift_ac @ self.ik_c))

    def map_projections(self, projections):
        """Perform IBZ -> K mapping of the PAW projections.

        The projections of atom "a" are mapped onto an atom related to atom
        "b" by a lattice vector:

        r_b = U^T r_a    (or equivalently: r_b^T = r_a^T U)

        This means that when mapping

        psi_K(r) = psi_ik(U^T r),

        we need to generate the projections at atom a for k-point K based on
        the projections at atom b for k-point ik.
        """
        mapped_projections = projections.new()
        if mapped_projections.atom_partition.comm.rank == 0:
            if mapped_projections.nbands == 0 or len(self.b_a) == 0:
                return mapped_projections

            phase_a = self._get_phase_a()
            P_src = np.asarray(projections.array)
            p_map = projections.map
            if self._R_species_ii_T is not None:
                lead_shape = mapped_projections.array.shape[:-1]
                nb = int(np.prod(lead_shape))
                for sid, atom_idx in self._species_atoms.items():
                    R_ii_T = self._R_species_ii_T[sid]
                    ni = R_ii_T.shape[0]
                    if ni == 0:
                        continue
                    Ka = len(atom_idx)
                    if Ka == 1:
                        a = int(atom_idx[0])
                        b = int(self.b_a[a])
                        I1_b, I2_b = p_map[b]
                        Pout_ni = (
                            P_src[..., I1_b:I2_b] @ R_ii_T) * phase_a[a]
                        if self.time_reversal:
                            np.conj(Pout_ni, out=Pout_ni)
                        I1, I2 = mapped_projections.map[a]
                        mapped_projections.array[..., I1:I2] = Pout_ni
                    else:
                        Pin_ani = np.stack(
                            [P_src[..., p_map[int(self.b_a[a])][0]:
                                   p_map[int(self.b_a[a])][1]]
                             for a in atom_idx],
                            axis=0)
                        Pout_ani = (
                            Pin_ani.reshape(Ka * nb, ni) @ R_ii_T
                        ).reshape((Ka, *lead_shape, ni))
                        p_shape = (Ka,) + (1,) * len(lead_shape) + (1,)
                        Pout_ani = Pout_ani * phase_a[atom_idx].reshape(
                            p_shape)
                        if self.time_reversal:
                            np.conj(Pout_ani, out=Pout_ani)
                        for k, a in enumerate(atom_idx):
                            I1, I2 = mapped_projections.map[int(a)]
                            mapped_projections.array[..., I1:I2] = Pout_ani[k]
            else:
                for a, (b, R_ii) in enumerate(zip(self.b_a, self.R_aii)):
                    I1_b, I2_b = p_map[b]
                    Pout_ni = (P_src[..., I1_b:I2_b] @ R_ii.T) * phase_a[a]
                    if self.time_reversal:
                        np.conj(Pout_ni, out=Pout_ni)
                    I1, I2 = mapped_projections.map[a]
                    mapped_projections.array[..., I1:I2] = Pout_ni
        else:
            assert len(mapped_projections.indices) == 0

        return mapped_projections

    @property
    def U_aii(self):
        """Phase corrected rotation matrices for the PAW projections (lazy)."""
        phase_a = self._get_phase_a()
        if self._R_species_ii_T is not None:
            return [self._R_species_ii_T[self._species_id_a[a]] * phase_a[a]
                    for a in range(len(self.b_a))]
        return [R_ii.T * phase_a[a] for a, R_ii in enumerate(self.R_aii)]


def get_overlap(bands,
                gd: GridDescriptor,
                ut1_nR, ut2_nR,
                proj1: Projections,
                proj2: Projections,
                dO_aii):
    """Computes the overlap between all-electron wave functions.

    Parameters
    ----------
    bands:  list of integers
        Band indices to calculate overlap for
    dO_aii: dict
        Overlap coefficients for the partial waves in the PAW setups.
        Can be extracted via get_overlap_coefficients().
    """
    if not hasattr(proj1, 'layout'):
        return _old_get_overlap(
            bands, gd.dv, ut1_nR, ut2_nR, proj1, proj2, dO_aii)

    nbands = len(bands)
    ut1_nR = np.reshape(ut1_nR[bands], (nbands, -1))
    ut2_nR = np.reshape(ut2_nR[bands], (nbands, -1))
    M_nn = (ut1_nR.conj() @ ut2_nR.T) * gd.dv

    for a, P1_ni in proj1.items():
        dO_ii = dO_aii[a]
        if P1_ni.ndim == 2:
            P1_ni = P1_ni[bands]
            P2_ni = proj2[a][bands]
            M_nn += P1_ni.conj() @ (dO_ii) @ (P2_ni.T)
        else:
            # We have an additional spinor index s to sum over
            P1_nsi = P1_ni[bands]
            P2_nsi = proj2[a][bands]
            assert P1_nsi.shape[1] == 2
            for s in range(2):
                M_nn += P1_nsi[:, s].conj() @ (dO_ii) @ (P2_nsi[:, s].T)

    return M_nn


def _old_get_overlap(bands, dv, ut1_nR, ut2_nR, proj1, proj2, dO_aii):
    nbands = len(bands)
    ut1_nR = np.reshape(ut1_nR[bands], (nbands, -1))
    ut2_nR = np.reshape(ut2_nR[bands], (nbands, -1))
    M_nn = (ut1_nR.conj() @ ut2_nR.T) * dv

    for a in proj1.map:
        dO_ii = dO_aii[a]
        if proj1.collinear:
            P1_ni = proj1[a][bands]
            P2_ni = proj2[a][bands]
            M_nn += P1_ni.conj() @ (dO_ii) @ (P2_ni.T)
        else:
            # We have an additional spinor index s to sum over
            P1_nsi = proj1[a][bands]
            P2_nsi = proj2[a][bands]
            assert P1_nsi.shape[1] == 2
            for s in range(2):
                M_nn += P1_nsi[:, s].conj() @ (dO_ii) @ (P2_nsi[:, s].T)

    return M_nn


def get_overlap_coefficients(wfs):
    dO_aii = {}
    for a in wfs.kpt_u[0].projections.map:
        dO_aii[a] = wfs.setups[a].dO_ii
    return dO_aii


def get_phase_shifted_overlap_coefficients(dO_aii, spos_ac, K_c):
    """Apply phase shift to overlap coefficients.

    Applies a Bloch phase factor e^(iK.R_a) to the overlap coefficients dO_aii
    at each (scaled) atomic position spos_ac (R_a) for the input (scaled) wave
    vector K_c.
    """
    new_dO_aii = {}
    for a, dO_ii in dO_aii.items():
        phase_factor = np.exp(2j * np.pi * K_c @ spos_ac[a])
        new_dO_aii[a] = phase_factor * dO_ii
    return new_dO_aii
