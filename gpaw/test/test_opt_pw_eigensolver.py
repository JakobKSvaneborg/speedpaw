import numpy as np
import pytest

from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomArraysLayout
from gpaw.core.matrix import Matrix
from gpaw.fftw import create_plans, empty as fftw_empty
from gpaw.new.pw.hamiltonian import PWHamiltonian, SpinorPWHamiltonian
from gpaw.new.pwfd.move_wfs import move_wave_functions
from gpaw.setup import create_setup
from gpaw.spline import Spline


def test_fftw_alignment_and_tail_batch():
    for dtype in [np.complex128, np.complex64]:
        for shape in [(3, 4, 5), (5, 7, 9), (8, 6, 7)]:
            arr = fftw_empty(shape, dtype=dtype)
            assert arr.ctypes.data % 64 == 0
            assert arr.shape == shape
            assert arr.dtype == np.dtype(dtype)

    size_c = (8, 10, 12)
    for dtype in [float, complex]:
        plan_full = create_plans(size_c, dtype, blocksize=4)
        plan_2 = create_plans(size_c, dtype, blocksize=2)
        rng = np.random.default_rng(7)
        if dtype is float:
            data = rng.normal(size=(2, *size_c))
        else:
            data = (rng.normal(size=(2, *size_c)) +
                    1j * rng.normal(size=(2, *size_c)))

        plan_full.tmp_R[:2] = data
        plan_full.fft(2)
        plan_2.tmp_R[:] = data
        plan_2.fft()
        assert np.allclose(plan_full.tmp_Q[:2], plan_2.tmp_Q)

        plan_full.ifft(2)
        plan_2.ifft()
        assert np.allclose(plan_full.tmp_R[:2], plan_2.tmp_R)


def test_pw_hamiltonian_and_spinor_batch():
    grid = UGDesc(cell=[4.0, 4.0, 4.0], size=[8, 8, 8])
    pw = PWDesc(ecut=15.0, cell=grid.cell_cv, kpt=[0.1, 0.2, 0.0])
    ham = PWHamiltonian(grid, complex)
    assert ham.blocksize == 1

    vt_R = grid.empty()
    vt_R.data[:] = 0.3
    psit_nG = pw.empty(5)
    psit_nG.randomize(seed=11)
    out_nG = pw.empty(5)
    ham.apply_local_potential(vt_R, psit_nG, out_nG)
    expected = psit_nG.data * (pw.ekin_G + 0.3)
    assert np.allclose(out_nG.data, expected, atol=1e-12)

    ham_batched = PWHamiltonian(grid, complex, blocksize=4)
    assert ham_batched.blocksize == 4
    out_batched = pw.empty(5)
    ham_batched.apply_local_potential(vt_R, psit_nG, out_batched)
    assert np.allclose(out_batched.data, expected, atol=1e-12)

    # SpinorPWHamiltonian with constant diagonal potential
    sham = SpinorPWHamiltonian(qspiral_v=None)
    vt_xR = grid.zeros(4)
    vt_xR.data[0] = 0.5
    vt_xR.data[3] = 0.2
    psit_nsG = pw.empty((5, 2))
    psit_nsG.randomize(seed=13)
    out_nsG = pw.empty((5, 2))
    sham.apply(vt_xR, None, None, None, psit_nsG, out_nsG, spin=0)
    assert np.allclose(
        out_nsG.data[:, 0], psit_nsG.data[:, 0] * (pw.ekin_G + 0.7),
        atol=1e-12)
    assert np.allclose(
        out_nsG.data[:, 1], psit_nsG.data[:, 1] * (pw.ekin_G + 0.3),
        atol=1e-12)


@pytest.mark.parametrize('dtype', [float, complex])
def test_pwacf_derivative_and_stress(dtype):
    kpt = None if dtype is float else [0.15, -0.2, 0.1]
    pw = PWDesc(ecut=15.0, cell=[6.0, 6.0, 6.0], kpt=kpt, dtype=dtype)
    r = np.linspace(0, 3.0, 60)
    s_sp = Spline.from_data(0, 3.0, np.exp(-r**2))
    p_sp = Spline.from_data(1, 3.0, np.exp(-1.2 * r**2))
    pos0 = np.array([[0.2, 0.4, 0.7]])
    acf = pw.atom_centered_functions([[s_sp, p_sp]], pos0, xp=np)

    a = pw.empty(3)
    a.randomize(seed=21)
    deriv = acf.derivative(a)
    assert deriv[0].shape == (3, 3, 4)

    # Compare PWLFC.derivative against finite difference via integrate
    delta = 1e-5
    for v in range(3):
        pos_p = pos0.copy()
        pos_p[0, v] += delta / np.linalg.norm(pw.cell_cv[v])
        pos_m = pos0.copy()
        pos_m[0, v] -= delta / np.linalg.norm(pw.cell_cv[v])
        acf_p = pw.atom_centered_functions(
            [[s_sp, p_sp]], pos_p, atomdist=acf.atomdist, xp=np)
        acf_m = pw.atom_centered_functions(
            [[s_sp, p_sp]], pos_m, atomdist=acf.atomdist, xp=np)
        fd_v = (acf_p.integrate(a)[0] - acf_m.integrate(a)[0]) / (2 * delta)
        assert np.allclose(deriv[0][:, v, :], -fd_v, atol=1e-7)

    # Test stress with multi-block G-vectors against reference
    from gpaw.ffbt import rescaled_fourier_bessel_transform
    from gpaw.sphere.spherical_harmonics import nablarlYL

    acf._lazy_init()
    acf._lfc.blocksize = 200
    c_axi = acf.layout.empty(3)
    c_axi[0][:] = np.array([[1.2, -0.4, 0.7, 0.3],
                            [-0.5, 0.9, -0.2, 1.1],
                            [0.3, -0.8, 0.4, -0.6]])
    s_mat = acf.stress_contribution(a, c_axi)

    lfc = acf._lfc
    G_G = (2 * pw.ekin_G)**0.5
    things = []
    I1 = 0
    for atom_i, spline_j in enumerate(lfc.spline_aj):
        for spline in spline_j:
            s_tr = rescaled_fourier_bessel_transform(spline)
            f_G, dfdGoG_G = [], []
            for G in G_G:
                f, dfdG = s_tr.get_value_and_derivative(G)
                f_G.append(f)
                dfdGoG_G.append(dfdG / (1.0 if G < 1e-10 else G))
            I2 = I1 + 2 * spline.l + 1
            things.append((atom_i, spline.l, I1, I2,
                           np.array(f_G), np.array(dfdGoG_G)))
            I1 = I2
    Z_LvG = np.array([nablarlYL(L, pw.G_plus_k_Gv.T) for L in range(4)])
    emiGR_Ga = np.exp(-1j * (pw.G_plus_k_Gv @ lfc.pos_av.T)) * lfc.eikR_a
    s_ref = np.zeros((3, 3))
    for v1 in range(3):
        for v2 in range(3):
            f_IG = np.zeros((lfc.nI, len(G_G)), complex)
            for atom_i, l, I1, I2, f_G, dfdGoG_G in things:
                L1, L2 = l**2, (l + 1)**2
                f_IG[I1:I2] = (
                    emiGR_Ga[:, atom_i] * (-1j)**l *
                    (dfdGoG_G * pw.G_plus_k_Gv[:, v1] *
                     pw.G_plus_k_Gv[:, v2] * lfc.Y_GL.T[L1:L2] +
                     f_G * pw.G_plus_k_Gv[:, v1] * Z_LvG[L1:L2, v2]))
            if dtype is float:
                c_xI = 2.0 * (a.data.view(float) @ f_IG.view(float).T)
            else:
                c_xI = a.data @ f_IG.conj().T
            s_ref[v1, v2] = -(lfc.eikR_a[0] * (c_axi[0] * c_xI).sum()).real
    assert np.allclose(s_mat, s_ref, atol=1e-12)


def test_morph_and_move_spinor():
    pw1 = PWDesc(ecut=15.0, cell=[3.0, 3.0, 3.0], kpt=[0.2, 0.1, 0.0])
    pw2 = PWDesc(ecut=12.0, cell=[3.1, 3.0, 3.0], kpt=[0.2, 0.1, 0.0])
    a1 = pw1.empty(2)
    a1.randomize(seed=3)
    a2 = a1.morph(pw2)
    d = {tuple(ic): g for g, ic in enumerate(pw2.indices_cG.T)}
    for g1, ic in enumerate(pw1.indices_cG.T):
        g2 = d.get(tuple(ic))
        if g2 is not None:
            assert np.allclose(a2.data[:, g2], a1.data[:, g1])

    # Test spinor move_wave_functions round-trip + cache
    psit_nsG = pw1.zeros((2, 2))
    pos1 = np.zeros((1, 3))
    pos2 = pos1 + 0.1
    setup = create_setup('H')
    P_ani = AtomArraysLayout([(5,)], pw1.comm, complex, np).empty((2, 2))
    P_ani[0][:] = 1.0 + 0.5j
    cache = {}
    move_wave_functions(pos1, pos2, P_ani, psit_nsG, [setup],
                        phit_cache=cache)
    assert np.abs(psit_nsG.data).max() > 0.0
    assert len(cache) == 1
    move_wave_functions(pos2, pos1, P_ani, psit_nsG, [setup],
                        phit_cache=cache)
    assert np.abs(psit_nsG.data).max() < 1e-12


def test_ug_interpolate_and_restrict_parity():
    for dtype in [float, complex]:
        kpt = None if dtype is float else [0.1, -0.2, 0.3]
        g1 = UGDesc(cell=[5, 6, 7], size=(5, 7, 7), dtype=dtype, kpt=kpt)
        g2 = UGDesc(cell=[5, 6, 7], size=(10, 11, 12), dtype=dtype, kpt=kpt)
        a1 = g1.empty()
        rng = np.random.default_rng(5)
        a1.data[:] = (rng.normal(size=g1.size_c) if dtype is float
                      else rng.normal(size=g1.size_c) +
                      1j * rng.normal(size=g1.size_c))
        b = a1.interpolate(grid=g2)
        if dtype is float:
            r = b.fft_restrict(grid=g1)
            assert np.allclose(r.data, a1.data, atol=1e-12)


def test_matrix_invcholesky_large(comm):
    if comm.size > 1:
        M = 270
        rng = np.random.default_rng(0)
        A = rng.normal(size=(M, M))
        S_full = A @ A.T + 10.0 * np.eye(M)
        S = Matrix(M, M, dist=(comm, comm.size, 1))
        S.scatter_from(Matrix(M, M, data=S_full.copy())
                       if comm.rank == 0 else None)
        S.invcholesky()
        S_out = S.gather()
        if comm.rank == 0:
            err = np.abs(S_out.data @ S_full @ S_out.data.T - np.eye(M)).max()
            assert err < 1e-10


def test_fftw_subplan_preserves_data():
    from gpaw.fftw import FFTWPlans, MEASURE, have_fftw
    if not have_fftw():
        pytest.skip('FFTW not compiled')
    size_c = (8, 8, 8)
    plan = FFTWPlans(size_c, float, flags=MEASURE, blocksize=5)
    rng = np.random.default_rng(123)
    in_R = rng.normal(size=(3, *size_c))
    in_Q = np.fft.rfftn(in_R, axes=(1, 2, 3))
    plan.tmp_Q[:3] = in_Q
    plan.ifft(3)
    ref_R = np.fft.irfftn(in_Q, s=size_c, axes=(1, 2, 3)) * np.prod(size_c)
    assert np.allclose(plan.tmp_R[:3], ref_R, atol=1e-12)


def test_pwacf_expand_does_not_alias():
    pw = PWDesc(ecut=25.0, cell=[4.0, 4.0, 4.0], dtype=float)
    spline = Spline.from_data(0, 1.5, [1.0, 0.5, 0.1, 0.0])
    lfc = pw.atom_centered_functions(
        [[spline]], np.array([[0.25, 0.25, 0.25]]), save_memory=True)
    lfc._lazy_init()
    f1 = lfc._lfc.expand(0, None, cc=False)
    f1_orig = f1.copy()
    arr = pw.empty(2)
    arr.data[:] = 0.5
    lfc.integrate(arr)
    lfc.derivative(arr)
    assert np.array_equal(f1, f1_orig)

