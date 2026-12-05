from __future__ import annotations

import numpy as np
from gpaw.core.atom_arrays import (AtomArraysLayout, AtomDistribution,
                                   SparseAtomProjectors, block_diag_product)
from gpaw.core.matrix import Matrix, MatrixWithNoData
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

    if tciexpansions is None:
        tciexpansions = TCIExpansions.new_from_setups(setups)
    manytci = tciexpansions.get_manytci_calculator(
        setups, grid._gd, relpos_ac,
        kpt_qc, dtype, NullTimer())

    my_atom_indices = basis.my_atom_indices
    M1 = basis.Mstart
    M2 = basis.Mstop
    S0_qMM, T0_qMM = manytci.O_qMM_T_qMM(domain_comm, M1, M2, True)
    if dtype == complex:
        np.negative(S0_qMM.imag, S0_qMM.imag)
        np.negative(T0_qMM.imag, T0_qMM.imag)

    atomdist = AtomDistribution.from_atom_indices(
        my_atom_indices,
        domain_comm,
        natoms=len(setups))
    layout = AtomArraysLayout([setup.ni for setup in setups],
                              atomdist=atomdist,
                              dtype=dtype)
    nao = setups.nao
    nq = len(S0_qMM)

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

    S_qMM = [Matrix(nao, nao, data=S_MM,
                    dist=(band_comm, band_comm.size, 1)) for S_MM in S0_qMM]
    T_qMM = [Matrix(nao, nao, data=T_MM,
                    dist=(band_comm, band_comm.size, 1)) for T_MM in T0_qMM]

    dO_aii = AtomArraysLayout([(setup.ni, setup.ni) for setup in setups],
                              atomdist=atomdist).empty()
    for a, dO_ii in dO_aii.items():
        dO_ii[:] = setups[a].dO_ii

    for P_aMi, S_MM in zips(P_qaMi, S_qMM):
        block_diag_product(P_aMi, dO_aii, S_MM)
        domain_comm.sum(S_MM.data)

    for S_MM in S_qMM:
        S_MM.tril2full()
    for T_MM in T_qMM:
        T_MM.tril2full()

    tci_derivatives = TCIDerivatives(manytci, atomdist, nao)

    # Copy to GPU if needed:
    S_qMM = [S_MM.to_xp(xp) for S_MM in S_qMM]
    T_qMM = [T_MM.to_xp(xp) for T_MM in T_qMM]
    P_qaMi = [P_aMi.to_xp(xp) for P_aMi in P_qaMi]

    return S_qMM, T_qMM, P_qaMi, tciexpansions, tci_derivatives
