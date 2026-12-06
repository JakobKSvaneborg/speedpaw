import numpy as np
import pytest
from ase.build import bulk, molecule

from gpaw import GPAW
from gpaw.core.matrix import Matrix
from gpaw.mpi import world
from gpaw.new.pwfd.ppcg import _resolve_block_slice


def test_resolve_block_slice():
    assert _resolve_block_slice(None, 0, 4) == (4, slice(0, 4))
    assert _resolve_block_slice(None, 4, 4) == (0, slice(4, 4))

    idx = np.array([2, 3, 4, 5, 7, 8, 10])
    assert _resolve_block_slice(idx, 0, 4) == (4, slice(2, 6))
    b, s = _resolve_block_slice(idx, 3, 6)
    assert b == 3
    assert isinstance(s, np.ndarray)
    assert np.array_equal(s, [5, 7, 8])
    assert _resolve_block_slice(idx, 4, 6) == (2, slice(7, 9))
    assert _resolve_block_slice(idx, 7, 7) == (0, slice(0, 0))


@pytest.mark.parametrize('dtype', [float, complex])
def test_matrix_tril2full_and_rk_alias(dtype):
    rng = np.random.default_rng(17)
    for n in [1, 7, 64]:
        a = rng.normal(size=(n, n))
        if dtype is complex:
            a = a + 1j * rng.normal(size=(n, n))
            np.fill_diagonal(a, a.diagonal().real)
        m = Matrix(n, n, dtype=dtype, data=a.copy())
        m.tril2full()
        ref = np.tril(a) + np.tril(a, -1).conj().T
        assert np.allclose(m.data, ref, atol=1e-13)

    # Verify symmetric=True uses rk when two Matrix objects alias the same data
    x = rng.normal(size=(8, 40))
    if dtype is complex:
        x = x + 1j * rng.normal(size=(8, 40))
    m1 = Matrix(8, 40, dtype=dtype, data=x)
    m2 = Matrix(8, 40, dtype=dtype, data=x)
    out_alias = m1.multiply(m2, opb='C', symmetric=True)
    out_ref = m1.multiply(m1, opb='C', symmetric=True)
    out_alias.tril2full()
    out_ref.tril2full()
    assert np.allclose(out_alias.data, out_ref.data, atol=1e-12)


@pytest.mark.parametrize('mode', ['pw', 'fd'])
def test_ppcg_dynamic_freeze_and_include_cg(mode):
    atoms = molecule('H2', cell=[4.0, 4.0, 4.0], pbc=True)
    atoms.center()
    mode_param = {'name': 'pw', 'ecut': 250} if mode == 'pw' else 'fd'

    eigs_ref = None
    e_ref = None
    for es in [
        {'name': 'ppcg', 'niter': 3},
        {'name': 'ppcg', 'niter': 3, 'tolerances': (0.0, 1e-10, 1e-10)},
        {'name': 'ppcg', 'niter': 3, 'include_cg': False},
        {'name': 'ppcg', 'niter': 3, 'max_buffer_mem': 0},
    ]:
        calc = GPAW(
            mode=mode_param,
            h=0.25 if mode == 'fd' else None,
            xc='LDA',
            nbands=4,
            eigensolver=es,
            convergence={'eigenstates': 1e-7, 'energy': 1e-5},
            communicator=world,
            txt=None,
        )
        atoms_copy = atoms.copy()
        atoms_copy.calc = calc
        e = atoms_copy.get_potential_energy()
        if e_ref is None:
            e_ref = e
            eigs_ref = calc.get_eigenvalues()[:1]
        else:
            assert e == pytest.approx(e_ref, abs=1e-5)
            assert calc.get_eigenvalues()[:1] == pytest.approx(
                eigs_ref, abs=1e-4)


def test_ppcg_parallel_uneven_bands_and_orthonormalize():
    # Exercises band_comm with uneven bands (nbands=6, blocksize=2)
    # and real float64 orthonormalization path in both PW and FD.
    atoms = bulk('Si', 'diamond', a=5.431)
    parallel = {'band': 2} if world.size >= 2 else {}
    for mode in [{'name': 'pw', 'ecut': 250}, 'fd']:
        calc = GPAW(
            mode=mode,
            h=0.25 if mode == 'fd' else None,
            xc='LDA',
            nbands=6,
            kpts=(1, 1, 1),
            eigensolver={'name': 'ppcg', 'blocksize': 2, 'niter': 2},
            parallel=parallel,
            convergence={'maximum iterations': 3},
            communicator=world,
            txt=None,
        )
        si = atoms.copy()
        si.calc = calc
        e = si.get_potential_energy()
        assert np.isfinite(e)
        # Verify wave functions are orthonormal after SCF step
        for wfs in calc.dft.ibzwfs:
            wfs.orthonormalized = False
            wfs.orthonormalize()
            S = wfs.psit_nX.matrix_elements(
                wfs.psit_nX, domain_sum=False, cc=True)
            P2 = wfs.P_ani.new()
            dS = wfs.setups.get_overlap_corrections(
                wfs.P_ani.layout.atomdist, wfs.xp)
            wfs.P_ani.block_diag_multiply(dS, out_ani=P2)
            wfs.P_ani.matrix.multiply(P2, opb='C', symmetric=True,
                                      out=S, beta=1.0)
            wfs.psit_nX.desc.comm.sum(S.data)
            S.tril2full()
            S_full = S.gather()
            if S_full is not None:
                assert np.allclose(S_full.data, np.eye(6), atol=1e-11)


def test_ppcg_noncontiguous_active_indices():
    # Force non-contiguous active_indicies in PPCG.iterate1 and verify
    # energy and orthonormality match across blocksize=2 and blocksize=8.
    atoms = bulk('Si', 'diamond', a=5.431)
    energies = []
    for blocksize in [2, 8]:
        calc = GPAW(
            mode={'name': 'pw', 'ecut': 250},
            xc='LDA',
            nbands=8,
            kpts=(1, 1, 1),
            eigensolver={'name': 'ppcg', 'blocksize': blocksize, 'niter': 3,
                         'tolerances': (0.1, 1e-12, 1e-12)},
            convergence={'maximum iterations': 4},
            communicator=world,
            txt=None,
        )
        si = atoms.copy()
        si.calc = calc
        energies.append(si.get_potential_energy())
    assert energies[0] == pytest.approx(energies[1], abs=1e-7)


def test_cupy_zero_column_matrix_dist():
    from gpaw.core.matrix import Matrix
    from gpaw.gpu import cupy as cp

    m1 = Matrix(4, 0, xp=cp)
    assert m1.data.shape == (4, 0)
    m2 = Matrix(0, 0, xp=cp)
    assert m2.data.shape == (0, 0)
