from __future__ import annotations

from collections import OrderedDict

import numpy as np
from gpaw.core.atom_arrays import (AtomArraysLayout, AtomDistribution,
                                   SparseAtomProjectors, block_diag_product)
from gpaw.core.matrix import Matrix, MatrixWithNoData, create_distribution
from gpaw.dft import Parameters
from gpaw.lcao.tci import TCIExpansions
from gpaw.new import zips
from gpaw.new.builder import DFTComponentsBuilder
from gpaw.new.lcao.forces import TCIDerivatives
from gpaw.new.lcao.hamiltonian import LCAOHamiltonian
from gpaw.new.lcao.hybrids import HybridXCFunctional
from gpaw.new.lcao.ibzwfs import LCAOIBZWaveFunctions
from gpaw.new.lcao.wave_functions import LCAOWaveFunctions
from gpaw.utilities.timing import NullTimer


class LCAODFTComponentsBuilder(DFTComponentsBuilder):
    def __init__(self,
                 atoms,
                 params: Parameters,
                 *,
                 comm,
                 log):
        """Builder of DFT stuff for an LCAO calculation."""

        mode_dict = params.mode.todict()
        if params.experimental.get('pw_pot_calc'):
            # Do interpolation and solve Poisson equation like it's done
            # for PW-mode (do it in reciprocal space using FFTs)
            mode_dict['name'] = 'pw'
            assert params.gpts is None
            h = params.h or 0.2
            mode_dict['ecut'] = 340.0 / (h / 0.2)**2
        else:
            mode_dict['name'] = 'fd'

        try:
            mode = params.mode
            inner_mode = mode.from_param(mode_dict)
            inner_mode._from_lcao = True
            params.mode = inner_mode
            self.builder = params.mode.dft_components_builder(
                atoms, params, log=log, comm=comm)
        finally:
            params.mode = mode

        self.use_zero_bc = self.builder.use_zero_bc
        super().__init__(atoms, params, comm=comm, log=log)
        self.distribution = params.mode.distribution  # type: ignore
        self.basis = None
        self.electrostatic_potential_desc = (
            self.builder.electrostatic_potential_desc)
        self.interpolation_desc = self.builder.interpolation_desc

    def calculate_number_of_grid_points(self):
        return self.builder.calculate_number_of_grid_points()

    def create_potential_calculator(self):
        return self.builder.create_potential_calculator()

    def get_pseudo_core_densities(self):
        return self.builder.get_pseudo_core_densities()

    def get_pseudo_core_ked(self):
        return self.builder.get_pseudo_core_ked()

    def create_xc_functional(self):
        if self.params.xc['name'] in ['HSE06', 'PBE0', 'EXX']:
            return HybridXCFunctional(self.params.xc)
        return super().create_xc_functional()

    def create_basis_set(self):
        self.basis = super().create_basis_set()
        return self.basis

    def create_hamiltonian_operator(self):
        return LCAOHamiltonian(self.basis)

    def create_eigensolver(self, hamiltonian):
        from gpaw.dft import DefaultEigensolver
        es = self.params.eigensolver
        if isinstance(es, DefaultEigensolver):
            if self.params.xc.name in ['HSE06', 'PBE0', 'EXX']:
                name = 'hybrid'
            else:
                name = 'lcao'
            es = es.from_param({'name': name, **es.params})
        return es.build_lcao(self.basis,
                             self.relpos_ac,
                             self.grid.cell_cv,
                             self.ibz.symmetries)

    def read_ibz_wave_functions(self, reader):
        c = 1
        if reader.version >= 0 and reader.version < 4:
            c = reader.bohr**1.5

        basis = self.create_basis_set()
        potential = self.create_potential_calculator()
        if 'coefficients' in reader.wave_functions:
            coefficients = reader.wave_functions.proxy('coefficients')
            coefficients.scale = c
        else:
            coefficients = None

        ibzwfs = self.create_ibz_wave_functions(basis, potential,
                                                coefficients=coefficients)

        # Set eigenvalues, occupations, etc..
        self.read_wavefunction_values(reader, ibzwfs)
        return ibzwfs

    def create_ibz_wave_functions(self,
                                  basis,
                                  potential,
                                  *,
                                  coefficients=None):
        ibzwfs, _ = create_lcao_ibzwfs(
            basis,
            self.ibz, self.communicators, self.setups,
            self.relpos_ac, self.wf_grid, self.dtype,
            self.nbands, self.ncomponents, self.wf_atomdist, self.nelectrons,
            coefficients, self.xp)
        return ibzwfs


def create_lcao_ibzwfs(basis,
                       ibz, communicators, setups,
                       relpos_ac, grid, dtype,
                       nbands, ncomponents, atomdist, nelectrons,
                       coefficients=None,
                       xp=np):
    kpt_band_comm = communicators['D']
    kpt_comm = communicators['k']
    band_comm = communicators['b']
    domain_comm = communicators['d']
    domain_band_comm = communicators['K']

    S_qMM, T_qMM, P_qaMi, tciexpansions, tci_derivatives = tci_helper(
        basis, ibz, domain_comm, band_comm, kpt_comm,
        relpos_ac, atomdist,
        grid, dtype, setups, xp,
        nspins=ncomponents % 3)

    nao = setups.nao

    def create_wfs(spin, q, k, kpt_c, weight):
        shape = (nbands, 2 * nao if ncomponents == 4 else nao)
        if coefficients is not None:
            C_nM = Matrix(*shape,
                          dtype=dtype,
                          dist=(band_comm, band_comm.size, 1),
                          xp=xp)
            n1, n2 = C_nM.dist.my_row_range()
            idx = (k,) if ncomponents == 4 else (spin, k)
            C_nM.data[:] = xp.asarray(coefficients.proxy(*idx)[n1:n2])
        else:
            C_nM = MatrixWithNoData(*shape,
                                    dtype=dtype,
                                    dist=(band_comm, band_comm.size, 1),
                                    xp=xp)
        return LCAOWaveFunctions(
            setups=setups,
            tci_derivatives=tci_derivatives,
            basis=basis,
            C_nM=C_nM,
            S_MM=S_qMM[q],
            T_MM=T_qMM[q],
            P_aMi=P_qaMi[q],
            kpt_c=kpt_c,
            relpos_ac=relpos_ac,
            atomdist=atomdist,
            domain_band_comm=domain_band_comm,
            spin=spin,
            q=q,
            k=k,
            weight=weight,
            ncomponents=ncomponents)

    ibzwfs = LCAOIBZWaveFunctions.create(
        ibz=ibz,
        ncomponents=ncomponents,
        create_wfs_func=create_wfs,
        kpt_comm=kpt_comm,
        kpt_band_comm=kpt_band_comm,
        comm=communicators['w'])
    ibzwfs.grid = grid  # The TCI-stuff needs cell and pbc from somewhere ...
    ibzwfs.tciexpansions = tciexpansions
    return ibzwfs, tciexpansions


_MAX_DENSE_ST_BYTES = 256 * 1024 * 1024

_MUTATING_MATRIX_METHODS = frozenset((
    'scatter_from',
    'scatter',
    'inv',
    'invcholesky',
    'eigh',
    'eighl',
    'complex_conjugate',
    'add_hermitian_conjugate',
    'tril2full',
    'add_to_diagonal',
))


def _tril2full_dist_safe(
        mat: Matrix, band_comm, out_dtype: np.dtype) -> Matrix:
    """Complete tril2full in double precision for distributed SP matrices."""
    out_dtype = np.dtype(out_dtype)
    if band_comm.size > 1 and out_dtype not in (np.float64, np.complex128):
        work_dtype = np.dtype(
            np.complex128 if np.issubdtype(out_dtype, np.complexfloating)
            else np.float64)
        tmp = Matrix(
            mat.shape[0], mat.shape[1],
            data=np.ascontiguousarray(mat.data.astype(work_dtype)),
            dist=(band_comm, band_comm.size, 1))
        tmp.tril2full()
        return Matrix(
            mat.shape[0], mat.shape[1],
            data=np.ascontiguousarray(tmp.data.astype(out_dtype)),
            dist=(band_comm, band_comm.size, 1))
    mat.tril2full()
    return mat


class LazyTCIStore:
    """Memory-bounded on-demand S_MM / T_MM materializer from displaced TCI."""

    def __init__(self,
                 displaced_ot,
                 kpt_qc: np.ndarray,
                 P_qaMi: list,
                 dO_aii,
                 domain_comm,
                 band_comm,
                 nao: int,
                 dtype,
                 xp,
                 budget_bytes: int) -> None:
        self.displaced_ot = displaced_ot
        self.kpt_qc = kpt_qc
        self.P_qaMi = P_qaMi
        self.dO_aii = dO_aii
        self.domain_comm = domain_comm
        self.band_comm = band_comm
        self.nao = nao
        self.dtype = np.dtype(dtype)
        self.xp = xp
        self.budget_bytes = budget_bytes
        self.nq = len(kpt_qc)
        self.dist = create_distribution(
            nao, nao, band_comm, band_comm.size, 1, xp=xp)
        self._st_entry_bytes = (
            -(-nao // max(1, band_comm.size)) * nao * self.dtype.itemsize)
        self._cache: OrderedDict[tuple[str, int], tuple[Matrix, int]] = (
            OrderedDict())
        self._cache_bytes = 0
        self._L_cache: OrderedDict[
            tuple[int, bool, int], tuple[Matrix, int]] = OrderedDict()
        self._L_cache_bytes = 0

    def _evict_st_one(self) -> None:
        for k in self._cache:
            if k[0] == 'S':
                _, old_bytes = self._cache.pop(k)
                self._cache_bytes = max(0, self._cache_bytes - old_bytes)
                return
        _, (_, old_bytes) = self._cache.popitem(last=False)
        self._cache_bytes = max(0, self._cache_bytes - old_bytes)

    def _evict_L_one(self) -> None:
        _, (_, old_bytes) = self._L_cache.popitem(last=False)
        self._L_cache_bytes = max(0, self._L_cache_bytes - old_bytes)

    def get_matrix(self, kind: str, q: int) -> Matrix:
        key = (kind, q)
        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
            return entry[0]

        if kind == 'T':
            if (self.band_comm.size > 1
                    and self.dtype not in (np.float64, np.complex128)):
                work_dtype = np.dtype(
                    np.complex128
                    if np.issubdtype(self.dtype, np.complexfloating)
                    else np.float64)
                data = self.displaced_ot.materialize(
                    'T', self.kpt_qc[q], work_dtype)
                mat = Matrix(self.nao, self.nao, data=data,
                             dist=(self.band_comm, self.band_comm.size, 1))
                mat.tril2full()
                mat = Matrix(
                    self.nao, self.nao,
                    data=np.ascontiguousarray(mat.data.astype(self.dtype)),
                    dist=(self.band_comm, self.band_comm.size, 1))
            else:
                data = self.displaced_ot.materialize(
                    'T', self.kpt_qc[q], self.dtype)
                mat = Matrix(self.nao, self.nao, data=data,
                             dist=(self.band_comm, self.band_comm.size, 1))
                mat.tril2full()
        else:
            data = self.displaced_ot.materialize(
                'O', self.kpt_qc[q], self.dtype)
            mat = Matrix(self.nao, self.nao, data=data,
                         dist=(self.band_comm, self.band_comm.size, 1))
            P_aMi_cpu = self.P_qaMi[q].to_cpu()
            block_diag_product(P_aMi_cpu, self.dO_aii, mat)
            self.domain_comm.sum(mat.data)
            mat = _tril2full_dist_safe(mat, self.band_comm, self.dtype)

        mat = mat.to_xp(self.xp)
        nbytes = self._st_entry_bytes
        avail_st = self.budget_bytes - self._L_cache_bytes
        if nbytes <= avail_st:
            while self._cache and self._cache_bytes + nbytes > avail_st:
                self._evict_st_one()
            self._cache[key] = (mat, nbytes)
            self._cache_bytes += nbytes
        return mat

    def get_L_MM(self,
                 q: int,
                 is_noncollinear: bool,
                 compute_fn,
                 domain_band_comm_size: int = 1) -> Matrix:
        db_size = max(1, int(domain_band_comm_size))
        key = (q, is_noncollinear, db_size)
        entry = self._L_cache.get(key)
        if entry is not None:
            self._L_cache.move_to_end(key)
            return entry[0]

        L_MM = compute_fn()
        M_L = L_MM.shape[0]
        N_L = L_MM.shape[1] if len(L_MM.shape) > 1 else M_L
        dist = getattr(L_MM, 'dist', None)
        if dist is not None and (dist.rows * dist.columns) > 1:
            nbytes = (
                -(-M_L // dist.rows) * -(-N_L // dist.columns) *
                L_MM.dtype.itemsize)
        elif (getattr(L_MM, 'data', None) is not None and
              L_MM.data.shape[0] < M_L):
            nbytes = (-(-M_L // db_size)) * N_L * L_MM.dtype.itemsize
        else:
            nbytes = M_L * N_L * L_MM.dtype.itemsize
        keep = (nbytes <= self.budget_bytes or
                (self.nq == 1 and self.budget_bytes >= 1024))
        if keep:
            limit = (max(self.budget_bytes, nbytes)
                     if self.nq == 1 else self.budget_bytes)
            while (self._cache and
                   self._L_cache_bytes + self._cache_bytes + nbytes > limit):
                self._evict_st_one()
            while self._L_cache and self._L_cache_bytes + nbytes > limit:
                self._evict_L_one()
            if self._L_cache_bytes + nbytes <= limit:
                self._L_cache[key] = (L_MM, nbytes)
                self._L_cache_bytes += nbytes
        return L_MM


class LazyTCIMatrix:
    """Matrix-compatible lazy proxy for per-q S_MM / T_MM."""

    def __init__(self, store: LazyTCIStore, q: int, kind: str) -> None:
        self.store = store
        self.q = q
        self.kind = kind
        self.shape = (store.nao, store.nao)
        self.dtype = store.dtype
        self.dist = store.dist
        self.xp = store.xp

    def _ensure(self) -> Matrix:
        return self.store.get_matrix(self.kind, self.q)

    @property
    def matrix(self) -> Matrix:
        return self._ensure()

    @property
    def myshape(self) -> tuple[int, int]:
        return self.dist.shape

    def is_distributed(self) -> bool:
        return self.dist.shape != self.shape

    @property
    def data(self):
        return self._ensure().data

    def copy(self) -> Matrix:
        return self._ensure().copy()

    def new(self, dist='inherit', data=None) -> Matrix:
        return Matrix(*self.shape,
                      dtype=self.dtype,
                      dist=self.dist if dist == 'inherit' else dist,
                      data=data,
                      xp=self.xp)

    def gather(self, broadcast: bool = False) -> Matrix | None:
        return self._ensure().gather(broadcast=broadcast)

    def to_xp(self, xp) -> Matrix:
        return self._ensure().to_xp(xp)

    def to_cpu(self) -> Matrix:
        return self.to_xp(np)

    def __getattr__(self, name: str):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        if name in _MUTATING_MATRIX_METHODS:
            raise AttributeError(
                f'Cannot call mutating method {name!r} on LazyTCIMatrix; '
                'call .copy() first')
        return getattr(self._ensure(), name)


def tci_helper(basis,
               ibz,
               domain_comm, band_comm, kpt_comm,
               relpos_ac, atomdist,
               grid,
               dtype,
               setups,
               xp,
               nspins,
               tciexpansions=None):
    rank_ks = ibz.ranks(kpt_comm, nspins)
    here_k = (rank_ks == kpt_comm.rank).any(axis=1)
    kpt_qc = ibz.kpt_kc[here_k]

    is_complex = np.issubdtype(dtype, np.complexfloating)
    tci_dtype = complex if is_complex else float
    if tciexpansions is None:
        tciexpansions = TCIExpansions.new_from_setups(setups)
    manytci = tciexpansions.get_manytci_calculator(
        setups, grid._gd, relpos_ac,
        kpt_qc, tci_dtype, NullTimer())

    my_atom_indices = basis.my_atom_indices
    M1 = basis.Mstart
    M2 = basis.Mstop
    nao = setups.nao
    nq = len(kpt_qc)
    myM_max = -(-nao // max(1, band_comm.size))
    itemsize = np.dtype(dtype).itemsize
    est_st_bytes = 2 * nq * myM_max * nao * itemsize
    budget_bytes = _MAX_DENSE_ST_BYTES
    use_lazy_st = est_st_bytes > budget_bytes

    if use_lazy_st:
        displaced_ot = manytci.displaced_O_T(
            domain_comm, M1, M2,
            complex_phases=(is_complex and bool(kpt_qc.any())))
    else:
        S0_qMM, T0_qMM = manytci.O_qMM_T_qMM(domain_comm, M1, M2, True)
        if is_complex:
            np.negative(S0_qMM.imag, S0_qMM.imag)
            np.negative(T0_qMM.imag, T0_qMM.imag)
        if S0_qMM.dtype != np.dtype(dtype):
            S0_qMM = S0_qMM.astype(dtype)
            if (band_comm.size == 1
                    or np.dtype(dtype) in (np.float64, np.complex128)):
                T0_qMM = T0_qMM.astype(dtype)

    atomdist = AtomDistribution.from_atom_indices(
        my_atom_indices,
        domain_comm,
        natoms=len(setups))
    layout = AtomArraysLayout([setup.ni for setup in setups],
                              atomdist=atomdist,
                              dtype=dtype)

    a1a2 = manytci.tci.a1a2
    Mindices = manytci.Mindices
    P_fn = manytci.tci.P
    pairs_a: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    col_counts_a: dict[int, int] = {}
    local_active = 0
    for a1 in my_atom_indices:
        pairs: list[tuple[int, int, np.ndarray]] = []
        n_act = 0
        for a2 in a1a2.get_neighbors(a1):
            P_qim = P_fn(a1, a2)
            if P_qim is not None:
                N1, N2 = Mindices[a2]
                pairs.append((int(N1), int(N2), P_qim))
                n_act += int(N2 - N1)
        pairs.sort(key=lambda item: item[0])
        pairs_a[a1] = pairs
        col_counts_a[a1] = n_act
        local_active += n_act

    total_active = domain_comm.sum_scalar(local_active)
    use_sparse = (nao >= 64) and (total_active <= 0.65 * len(setups) * nao)

    if use_sparse:
        col_idx_a: dict[int, np.ndarray] = {}
        for a1, pairs in pairs_a.items():
            if pairs:
                col_idx_a[a1] = np.concatenate(
                    [np.arange(N1, N2, dtype=np.intc) for N1, N2, _ in pairs])
            else:
                col_idx_a[a1] = np.empty(0, dtype=np.intc)

        P_qaMi = []
        for q in range(nq):
            blocks_a: dict[int, np.ndarray] = {}
            for a1 in my_atom_indices:
                ni = setups[a1].ni
                n_act = col_counts_a[a1]
                P_loc = np.empty((n_act, ni), dtype=dtype)
                off = 0
                for N1, N2, P_qim in pairs_a[a1]:
                    nm = N2 - N1
                    P_loc[off:off + nm] = P_qim[q].T.conj()
                    off += nm
                blocks_a[a1] = P_loc
            P_qaMi.append(
                SparseAtomProjectors(layout, nao, col_idx_a, blocks_a))
    else:
        P_qaMi = []
        for q in range(nq):
            P_aMi = layout.zeros(nao)
            for a1, P_Mi in P_aMi.items():
                for N1, N2, P_qim in pairs_a[a1]:
                    P_Mi[N1:N2] = P_qim[q].T.conj()
            P_qaMi.append(P_aMi)

    dO_aii = AtomArraysLayout([(setup.ni, setup.ni) for setup in setups],
                              atomdist=atomdist).empty()
    for a, dO_ii in dO_aii.items():
        dO_ii[:] = setups[a].dO_ii

    tci_derivatives = TCIDerivatives(manytci, atomdist, nao)

    if use_lazy_st:
        P_qaMi = [P_aMi.to_xp(xp) for P_aMi in P_qaMi]
        store = LazyTCIStore(
            displaced_ot=displaced_ot,
            kpt_qc=kpt_qc,
            P_qaMi=P_qaMi,
            dO_aii=dO_aii,
            domain_comm=domain_comm,
            band_comm=band_comm,
            nao=nao,
            dtype=dtype,
            xp=xp,
            budget_bytes=budget_bytes)
        S_qMM = [LazyTCIMatrix(store, q, 'S') for q in range(nq)]
        T_qMM = [LazyTCIMatrix(store, q, 'T') for q in range(nq)]
        return S_qMM, T_qMM, P_qaMi, tciexpansions, tci_derivatives

    S_qMM = [Matrix(nao, nao, data=S_MM,
                    dist=(band_comm, band_comm.size, 1)) for S_MM in S0_qMM]
    T_qMM = [Matrix(nao, nao, data=T_MM,
                    dist=(band_comm, band_comm.size, 1)) for T_MM in T0_qMM]

    for P_aMi, S_MM in zips(P_qaMi, S_qMM):
        block_diag_product(P_aMi, dO_aii, S_MM)
        domain_comm.sum(S_MM.data)

    for i, S_MM in enumerate(S_qMM):
        S_qMM[i] = _tril2full_dist_safe(S_MM, band_comm, dtype)
    for i, T_MM in enumerate(T_qMM):
        T_MM.tril2full()
        if T_MM.dtype != np.dtype(dtype):
            T_qMM[i] = Matrix(
                nao, nao,
                data=np.ascontiguousarray(T_MM.data.astype(dtype)),
                dist=(band_comm, band_comm.size, 1))

    # Copy to GPU if needed:
    S_qMM = [S_MM.to_xp(xp) for S_MM in S_qMM]
    T_qMM = [T_MM.to_xp(xp) for T_MM in T_qMM]
    P_qaMi = [P_aMi.to_xp(xp) for P_aMi in P_qaMi]

    return S_qMM, T_qMM, P_qaMi, tciexpansions, tci_derivatives
