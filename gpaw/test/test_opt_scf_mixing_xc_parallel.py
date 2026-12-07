from types import SimpleNamespace

import numpy as np
import pytest

from gpaw.core import UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout
from gpaw.mixer.msr1 import MSR1Mixer
from gpaw.mpi import Parallelization, serial_comm
from gpaw.new.builder import _choose_band_parallelization
from gpaw.new.symmetry import Symmetries, SymmetrizationPlan
from gpaw.new.xc.paw_xc_batch import pack_xc_batches, unpack_xc_batches
from gpaw.setup import Setups, create_setup
from gpaw.utilities import compiled_with_sl, pack_density
from gpaw.xc import XC
from gpaw.xc.gga import add_gradient_correction, get_gradient_ops


class _MockSetups(list):
    @property
    def id_a(self):
        return [s.fingerprint for s in self]


@pytest.mark.parametrize('navail, nkpts', [
    (24, 6), (24, 12), (24, 24),
    (56, 7), (56, 14), (96, 8), (96, 16),
])
def test_opt_kpt_parallelization(navail, nkpts):
    comm = SimpleNamespace(size=navail)
    p = Parallelization(comm, nkpts)
    kpt = p.get_optimal_kpt_parallelization()
    assert isinstance(kpt, int)
    assert kpt > 1
    assert navail % kpt == 0
    assert kpt <= nkpts


def test_opt_band_domain_split_heuristic():
    # PW keeps domain-only at moderate scale; splits band <= 8 at large scale
    assert _choose_band_parallelization(24, 128, None, 'pw') == 1
    assert _choose_band_parallelization(64, 512, None, 'pw') == 8
    assert _choose_band_parallelization(96, 512, None, 'pw') == 8
    assert _choose_band_parallelization(16, 128, None, 'pw') == 1
    assert _choose_band_parallelization(24, 32, None, 'pw') == 1
    # FD small subdomain avoids RealSpaceGridTooSmallError
    assert _choose_band_parallelization(32, 32, (16, 16, 16), 'fd') == 8
    # LCAO does not split unless FD grid is too small
    assert _choose_band_parallelization(24, 128, (32, 32, 32), 'lcao') == 1
    assert compiled_with_sl() in (True, False)


def test_opt_msr1_zero_division_and_backtracking():
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8], comm=serial_comm)
    setups = Setups([1], 'paw', {}, 'LDA', world=serial_comm)
    from gpaw.core.atom_arrays import AtomDistribution
    atomdist = AtomDistribution([0], serial_comm)
    from gpaw.dft import MSR1
    mixer = MSR1(soft_lim=1.5, hard_lim=5.0).build(
        desc=grid, atomdist=atomdist, setups=setups,
        relpos_ac=np.array([[0.5, 0.5, 0.5]]),
        world=serial_comm, ncomponents=1, xp=np)
    assert isinstance(mixer, MSR1Mixer)

    # Check calculate_charge_sloshing matches full abs().integrate().sum()
    arr = grid.empty(1)
    rng = np.random.default_rng(7)
    arr.data[:] = rng.normal(size=arr.data.shape)
    slosh_ref = abs(arr.data).sum() * grid.dv
    assert mixer.calculate_charge_sloshing(arr) == pytest.approx(
        slosh_ref, abs=1e-13)

    # Exercise MSR1Mixer._mix with backtracking (soft_lim) and A2==0/B2==0
    density = SimpleNamespace(
        delta_aiiL=[s.Delta_pL for s in setups],  # unused when D=0
        delta0_a=[0.0])
    # Monkeypatch add_compensation_charge to pure copy (avoid full Density)
    mixer.add_compensation_charge = (
        lambda n_sX, D, d, out=None, add_delta0=False:
            n_sX.copy() if out is None
            else (out.data.__setitem__(slice(None), n_sX.data) or out)
    )
    D_asii = AtomArraysLayout([(s.ni, s.ni) for s in setups], xp=np).zeros(1)

    def step(scale):
        nt = grid.empty(1)
        nt.data[:] = scale * arr.data
        return mixer._mix(nt, D_asii, density)

    step(1.0)  # nold=0
    step(2.0)  # nold=1 (Pratt)
    # nold=2 with exact zero uk_1sX -> A1=0, A2=0
    mixer.uk_1sX.data[:] = 0.0
    step(2.5)
    assert np.isfinite(mixer.A) and np.isfinite(mixer.B)
    # nold=3 with zero pk_1sX -> B2=0 and soft_lim spike (between 1.5 and 5.0)
    mixer.pk_1sX.data[:] = 0.0
    nt3 = grid.empty(1)
    nt3.data[:] = (mixer.nt_hsX[-1][0].data +
                   2.5 * mixer.last_dNt / slosh_ref * arr.data)
    mixer._mix(nt3, D_asii, density)
    assert np.isfinite(mixer.A) and np.isfinite(mixer.B)
    # Soft-lim backtrack should have moved bad step (idx 2) to [-2] of R_hsX
    # and [-3] of nt_hsX (before new trial idx 3 is appended)
    assert mixer.R_hsX.current_indicies == [0, 2, 1]
    assert mixer.nt_hsX.current_indicies == [0, 2, 1, 3]


@pytest.mark.parametrize('name', ['LDA', 'PBE'])
@pytest.mark.parametrize('nspins', [1, 2])
def test_opt_paw_xc_batch_chunking_and_accuracy(name, nspins):
    rng = np.random.default_rng(13)
    xc = XC(name)
    setup = create_setup('N', xc)
    natoms = 35
    setups = _MockSetups([setup] * natoms)
    D_asii = AtomArraysLayout(
        [(setup.ni, setup.ni) for _ in range(natoms)], xp=np).empty(nspins)
    for s in range(nspins):
        for a in range(natoms):
            m = rng.uniform(0.0, 0.3, (setup.ni, setup.ni))
            D_asii[a][s] = m + m.T
    V_aL = AtomArraysLayout(
        [setup.Delta_pL.shape[1] for _ in range(natoms)], xp=np).empty()
    V_aL.data[:] = rng.uniform(-0.5, 0.5, V_aL.data.shape)

    func = SimpleNamespace(xp=np, name=name, xc=xc, backwards_compatible=True)
    batches = pack_xc_batches(D_asii, V_aL, setups, functional=func)
    assert [len(b.atom_indices) for b in batches] == [32, 3]
    results = [b.evaluate() for b in batches]
    corr = unpack_xc_batches(batches, results)

    for a in [0, 31, 32, 34]:
        D_sp = pack_density(D_asii[a])
        g_sp = np.zeros_like(D_sp)
        e_ref = xc.calculate_paw_correction(setup, D_sp, g_sp, a=a)
        D_p = D_sp.sum(0)
        g_sp += (setup.K_p + setup.M_p + setup.MB_p +
                 2.0 * D_p @ setup.M_pp.T + V_aL[a] @ setup.Delta_pL.T)
        assert corr[a]['e_xc'] == pytest.approx(e_ref, abs=1e-13)
        assert corr[a]['gradient_sp'] == pytest.approx(g_sp, abs=2e-12)


def test_opt_gga_add_gradient_correction_spinpol():
    grid = UGDesc(cell=[5.0, 5.0, 5.0], size=[10, 10, 10], comm=serial_comm)
    grad_v = get_gradient_ops(grid._gd, 2, np)
    rng = np.random.default_rng(19)
    gradn_svg = rng.normal(size=(2, 3, 10, 10, 10))
    dedsigma_xg = rng.normal(size=(3, 10, 10, 10))
    sigma_xg = rng.normal(size=(3, 10, 10, 10))

    v_ref = np.zeros((2, 10, 10, 10))
    vv_g = np.empty((10, 10, 10))
    for v in range(3):
        for s in range(2):
            grad_v[v](dedsigma_xg[2 * s] * gradn_svg[s, v], vv_g)
            v_ref[s] -= 2.0 * vv_g
            grad_v[v](dedsigma_xg[1] * gradn_svg[s, v], vv_g)
            v_ref[1 - s] -= vv_g

    v_opt = np.zeros((2, 10, 10, 10))
    add_gradient_correction(grad_v, gradn_svg, sigma_xg, dedsigma_xg, v_opt)
    assert v_opt == pytest.approx(v_ref, abs=1e-13)


def test_opt_symmetry_plan_apply_distributed():
    cell = np.diag([4.0, 4.0, 4.0])
    sym = Symmetries.from_cell(cell).analyze_positions(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], ids=[1, 1])
    l_aj = [[0, 1, 2], [0, 1, 2]]
    plan = SymmetrizationPlan(sym, l_aj)
    ni = sum(2 * l + 1 for l in l_aj[0])
    layout = AtomArraysLayout([(ni, ni), (ni, ni)], xp=np)
    D_asii = layout.empty(2)
    rng = np.random.default_rng(23)
    D_asii.data[:] = rng.normal(size=D_asii.data.shape)

    dist_ref = layout.empty(2)
    for a1, D_sii in dist_ref.items():
        D_sii[:] = 0.0
        for a2, R_ii in zip(sym.atommap_sa[:, a1], plan.rotations(l_aj[a1])):
            D_sii += np.einsum('ij, sjk, lk -> sil', R_ii, D_asii[a2], R_ii)
    dist_ref.data *= 1.0 / len(sym)

    dist_opt = layout.empty(2)
    plan.apply_distributed(D_asii, dist_opt)
    assert dist_opt.data == pytest.approx(dist_ref.data, abs=1e-14)
