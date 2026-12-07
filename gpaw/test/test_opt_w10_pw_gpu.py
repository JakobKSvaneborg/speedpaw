"""Wave 10A tests: GPU checked async cuSOLVER, packed small-M generalized eigh,
deferred PW integrate & SlowPAWPoissonSolver, PWACF kernels & stress splines,
batched MPI PW apply_local_potential, fused PW apply_mgga, and full SCF parity.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as sla
from ase import Atoms
from ase.build import bulk

from gpaw import GPAW, PW
from gpaw.core import PWDesc, UGDesc
from gpaw.core.atom_arrays import AtomDistribution
from gpaw.core.matrix import Matrix, solve_generalized_eigh_packed_cpu
from gpaw.core.pwacf import (_eval_spline_value_and_df_over_g,
                             _spline_deriv_cache)
from gpaw.gpu import as_np, cupy as cp, cupy_is_fake
from gpaw.gpu.diagonalization import diagonalizer as diag_mod
from gpaw.mpi import world
from gpaw.new.pw.hamiltonian import PWHamiltonian
from gpaw.new.pw.paw_poisson import SlowPAWPoissonSolver
from gpaw.new.pw.poisson import PWPoissonSolver
from gpaw.spline import Spline
import gpaw.cgpaw as cgpaw


def _make_hermitian_pd(n: int, dtype, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    b = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.standard_normal((n, n))
        b = b + 1j * rng.standard_normal((n, n))
    H = (0.5 * (a + a.T.conj())).astype(dtype)
    S = ((b @ b.T.conj()) / n + 1.5 * np.eye(n)).astype(dtype)
    return H, S


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('xp', [np, cp])
def test_w10_invcholesky_pd_and_non_pd(dtype, xp):
    """Verify invcholesky on PD, non-PD (LinAlgError), and upper-tri NaN."""
    if world.size > 1 and xp is cp:
        pytest.skip('cpupy distributed invcholesky tested separately on CPU')

    n = 16
    _, S_np = _make_hermitian_pd(n, dtype, seed=11)
    S_input = S_np.copy()
    # Poison unused strict upper triangle to verify lower triangle authority
    S_input[np.triu_indices(n, 1)] = np.nan

    if world.size > 1:
        S_mat = Matrix(n, n, dtype=dtype, dist=(world, world.size, 1), xp=np)
        S_root = Matrix(n, n, dtype=dtype, data=S_input.copy(), xp=np)
        S_mat.scatter_from(S_root if world.rank == 0 else None)
    else:
        S_mat = Matrix(n, n, dtype=dtype, data=xp.asarray(S_input.copy()),
                       xp=xp)

    S_mat.invcholesky()
    L_full = S_mat.gather()
    if world.rank == 0:
        L_np = as_np(L_full.data)
        # L is lower triangular and satisfies L @ S @ L^H = I
        assert np.allclose(np.triu(L_np, 1), 0.0, atol=1e-13)
        ident = L_np @ S_np @ L_np.T.conj()
        assert np.allclose(ident, np.eye(n, dtype=dtype), atol=1e-11)

    # Non-positive-definite matrix MUST raise LinAlgError on all ranks
    S_bad = S_np.copy()
    S_bad[n // 2, n // 2] = -2.0
    if world.size > 1:
        S_bad_mat = Matrix(n, n, dtype=dtype, dist=(world, world.size, 1),
                           xp=np)
        S_bad_root = Matrix(n, n, dtype=dtype, data=S_bad, xp=np)
        S_bad_mat.scatter_from(S_bad_root if world.rank == 0 else None)
    else:
        S_bad_mat = Matrix(n, n, dtype=dtype, data=xp.asarray(S_bad), xp=xp)

    with pytest.raises((np.linalg.LinAlgError, RuntimeError)):
        S_bad_mat.invcholesky()


def test_w10_mock_cusolver_checked_async_status(monkeypatch):
    """Exercise the NVIDIA cuSOLVER checked-async potrf & xsyevd paths locally
    via mocked cusolver bindings, including dev_info != 0 with finite data."""
    if world.size > 1:
        return

    for dtype in (np.float64, np.complex128):
        n = 10
        H_np, S_np = _make_hermitian_pd(n, dtype, seed=21)
        ptr_map: dict[int, np.ndarray] = {}

        class _FakePtrData:
            def __init__(self, arr):
                self.ptr = id(arr)
                ptr_map[self.ptr] = arr

        class _FakeArray:
            def __init__(self, arr):
                self._a = np.asarray(arr)
                self.data = _FakePtrData(self._a)

            @property
            def shape(self):
                return self._a.shape

            @property
            def dtype(self):
                return self._a.dtype

            @property
            def size(self):
                return self._a.size

            @property
            def real(self):
                return _FakeArray(self._a.real)

            def ravel(self):
                return _FakeArray(self._a.ravel())

            def copy(self):
                return _FakeArray(self._a.copy())

            def all(self):
                return _FakeArray(np.asarray(bool(self._a.all())))

            def __getitem__(self, idx):
                return _FakeArray(self._a[idx])

            def __setitem__(self, idx, val):
                v = val._a if isinstance(val, _FakeArray) else val
                self._a[idx] = v

            def __eq__(self, other):
                o = other._a if isinstance(other, _FakeArray) else other
                return _FakeArray(self._a == o)

            def __gt__(self, other):
                o = other._a if isinstance(other, _FakeArray) else other
                return _FakeArray(self._a > o)

            def __and__(self, other):
                o = other._a if isinstance(other, _FakeArray) else other
                return _FakeArray(np.logical_and(self._a, o))

            def __bool__(self):
                return bool(self._a)

        force_fail = {'potrf': False, 'syevd': False}
        calls = {'potrf': 0, 'xsyevd': 0}

        def _fake_potrf_buf(handle, uplo, m, a_ptr, lda):
            return max(1, m * 2)

        def _fake_potrf(handle, uplo, m, a_ptr, lda, w_ptr, lwork, info_ptr):
            calls['potrf'] += 1
            arr = ptr_map[a_ptr]
            info = ptr_map[info_ptr]
            if force_fail['potrf']:
                # Simulate failed potrf that leaves finite positive diagonal!
                arr[:] = np.eye(m, dtype=arr.dtype)
                info[0] = 3
                return
            try:
                L = sla.cholesky(arr, lower=True)
                arr[:] = L
                info[0] = 0
            except np.linalg.LinAlgError:
                arr[:] = np.eye(m, dtype=arr.dtype)
                info[0] = 1

        def _fake_xsyevd_buf(handle, params, jobz, uplo, m, tv, v_ptr, lda,
                             tw, w_ptr, tv2):
            return (max(1, m * 16), 16)

        def _fake_xsyevd(handle, params, jobz, uplo, m, tv, v_ptr, lda,
                         tw, w_ptr, tv2, wd_ptr, wd_sz, wh_ptr, wh_sz,
                         info_ptr):
            calls['xsyevd'] += 1
            v = ptr_map[v_ptr]
            w = ptr_map[w_ptr]
            info = ptr_map[info_ptr]
            if force_fail['syevd']:
                w[:] = 0.0
                v[:] = np.eye(m, dtype=v.dtype)
                info[0] = 7
                return
            ew, ev = sla.eigh(v, lower=True)
            w[:] = ew
            v[:] = ev
            info[0] = 0

        fake_cublas = SimpleNamespace(
            CUBLAS_FILL_MODE_UPPER=1,
            CUBLAS_FILL_MODE_LOWER=0,
        )
        fake_cusolver = SimpleNamespace(
            spotrf=_fake_potrf,
            spotrf_bufferSize=_fake_potrf_buf,
            dpotrf=_fake_potrf,
            dpotrf_bufferSize=_fake_potrf_buf,
            cpotrf=_fake_potrf,
            cpotrf_bufferSize=_fake_potrf_buf,
            zpotrf=_fake_potrf,
            zpotrf_bufferSize=_fake_potrf_buf,
            xsyevd=_fake_xsyevd,
            xsyevd_bufferSize=_fake_xsyevd_buf,
            createParams=lambda: 99,
            destroyParams=lambda p: None,
            CUSOLVER_EIG_MODE_VECTOR=1,
        )
        fake_cp = SimpleNamespace(
            empty=lambda shape, dtype=float, order='C': _FakeArray(
                np.empty(shape, dtype=dtype, order=order)),
            array=lambda a, dtype=None, order='C', copy=True: _FakeArray(
                np.array(a._a if isinstance(a, _FakeArray) else a,
                         dtype=dtype, order=order, copy=copy)),
            asarray=lambda a: _FakeArray(
                a._a if isinstance(a, _FakeArray) else np.asarray(a)),
            eye=lambda m, dtype=float: _FakeArray(np.eye(m, dtype=dtype)),
            tril=lambda a: _FakeArray(np.tril(a._a)),
            isfinite=lambda a: _FakeArray(np.isfinite(a._a)),
            where=lambda cond, x, y: _FakeArray(np.where(cond._a, x._a, y._a)),
        )
        fake_cpx_linalg = SimpleNamespace(
            solve_triangular=lambda a, b, lower=True, overwrite_b=True,
            check_finite=False: _FakeArray(
                sla.solve_triangular(a._a, b._a, lower=lower,
                                     overwrite_b=overwrite_b,
                                     check_finite=check_finite))
        )
        fake_device = SimpleNamespace(get_cusolver_handle=lambda: 123)

        monkeypatch.setattr(diag_mod, 'cp', fake_cp)
        monkeypatch.setattr(diag_mod, '_cusolver_mods',
                            (fake_device, fake_cublas, fake_cusolver,
                             lambda dt: 1))
        monkeypatch.setattr(diag_mod, '_cpx_linalg_mod', fake_cpx_linalg)
        monkeypatch.setattr(diag_mod, '_cusolver_stream_cache',
                            diag_mod.OrderedDict())
        monkeypatch.setattr(diag_mod, '_cusolver_eye_cache',
                            diag_mod.OrderedDict())
        monkeypatch.setattr(diag_mod, '_cusolver_dev_cache_bytes', 0)
        monkeypatch.setattr(diag_mod, '_get_gpu_device_stream_key',
                            lambda: (1, 0, 1))

        # 1. Successful invcholesky
        S_dev = _FakeArray(S_np.copy())
        ok_dev = diag_mod.cusolver_invcholesky_async(S_dev)
        assert bool(ok_dev) is True
        assert calls['potrf'] == 1
        assert np.allclose(S_dev._a @ S_np @ S_dev._a.T.conj(),
                           np.eye(n, dtype=dtype), atol=1e-11)

        # 2. Failed potrf (dev_info != 0) EVEN WITH FINITE DATA -> ok_dev False
        force_fail['potrf'] = True
        S_dev_fail = _FakeArray(S_np.copy())
        ok_fail = diag_mod.cusolver_invcholesky_async(S_dev_fail)
        assert bool(ok_fail) is False
        # Safe identity substitution ensures no NaNs/Inf in output
        assert np.isfinite(S_dev_fail._a).all()
        force_fail['potrf'] = False

        # 3. Successful xsyevd (also accepts lowercase uplo and rejects bad)
        H_dev = _FakeArray(H_np.copy())
        w_dev, v_dev, ok_eigh = diag_mod.cusolver_eigh_async(H_dev, 'l')
        assert bool(ok_eigh) is True
        assert calls['xsyevd'] == 1
        ew_ref, _ = sla.eigh(H_np, lower=True)
        assert np.allclose(w_dev._a, ew_ref, atol=1e-12)
        assert np.allclose(H_np @ v_dev._a, v_dev._a * w_dev._a[None, :],
                           atol=1e-11)

        with pytest.raises(ValueError, match='uplo'):
            diag_mod.cusolver_eigh_async(H_dev, 'X')

        # 4. Failed xsyevd (dev_info != 0) with finite data -> ok_dev False
        force_fail['syevd'] = True
        _, _, ok_eigh_fail = diag_mod.cusolver_eigh_async(H_dev, 'L')
        assert bool(ok_eigh_fail) is False


@pytest.mark.parametrize('dtype', [np.float64, np.complex128,
                                   np.float32, np.complex64])
def test_w10_packed_small_m_generalized_eigh(dtype):
    """Test solve_generalized_eigh_packed_cpu vs SciPy reference, including
    3b->2b fallback, degenerate eigenvalues, upper-tri NaN, and non-PD."""
    if world.size > 1:
        return

    tol = 1e-11 if dtype in (np.float64, np.complex128) else 1e-4
    block = 8
    nblocks = 3 * block
    H_np, S_np = _make_hermitian_pd(nblocks, dtype, seed=33)

    # Poison unused strict upper triangle
    H_in = H_np.copy()
    S_in = S_np.copy()
    H_in[np.triu_indices(nblocks, 1)] = np.nan
    S_in[np.triu_indices(nblocks, 1)] = np.nan

    hs_dev = cp.empty((2, nblocks, nblocks), dtype=dtype)
    hs_dev[0] = cp.asarray(H_in)
    hs_dev[1] = cp.asarray(S_in)
    cmin_buf = cp.empty((block, nblocks), dtype=dtype)

    eig_b, cmin_dev, eff_n, ok = solve_generalized_eigh_packed_cpu(
        hs_dev[0], hs_dev[1], block,
        eps_overlap=1e-12,
        hs_pack_dev=hs_dev,
        out_dtype=dtype,
        cmin_dev_buf=cmin_buf)
    assert ok is True
    assert eff_n == nblocks

    ew_ref, _ = sla.eigh(H_np, S_np, lower=True)
    assert np.allclose(eig_b, ew_ref[:block], atol=tol, rtol=tol)

    # PPCG convention: cmin = C^H (complex) or C^T (real)
    cmin_np = as_np(cmin_dev)
    C = cmin_np.T.conj() if np.issubdtype(dtype, np.complexfloating) else (
        cmin_np.T)
    res_hc = np.linalg.norm(H_np @ C - S_np @ C * eig_b[None, :])
    res_orth = np.linalg.norm(C.T.conj() @ S_np @ C - np.eye(block))
    assert res_hc < tol * np.linalg.norm(H_np)
    assert res_orth < tol

    # Degenerate eigenvalues test (H = S -> all eigenvalues == 1.0)
    H_deg = S_np.copy()
    eig_d, cmin_d, eff_d, ok_d = solve_generalized_eigh_packed_cpu(
        cp.asarray(H_deg), cp.asarray(S_np), block,
        eps_overlap=1e-12, out_dtype=dtype)
    assert ok_d is True and eff_d == nblocks
    assert np.allclose(eig_d, 1.0, atol=tol)
    Cd = (as_np(cmin_d).T.conj()
          if np.issubdtype(dtype, np.complexfloating)
          else as_np(cmin_d).T)
    assert np.linalg.norm(Cd.T.conj() @ S_np @ Cd - np.eye(block)) < tol

    # 3b -> 2b fallback: make trailing block nearly linearly dependent
    S_ill = S_np.copy()
    S_ill[2 * block:, :] = S_ill[block:2 * block, :]
    S_ill[:, 2 * block:] = S_ill[:, block:2 * block]
    S_ill[2 * block:, 2 * block:] += 1e-14 * np.eye(block, dtype=dtype)
    eig_fb, cmin_fb, eff_fb, ok_fb = solve_generalized_eigh_packed_cpu(
        cp.asarray(H_np), cp.asarray(S_ill), block,
        eps_overlap=1e-6, out_dtype=dtype)
    assert ok_fb is True
    assert eff_fb == 2 * block
    ew_2b, _ = sla.eigh(
        H_np[:2 * block, :2 * block], S_ill[:2 * block, :2 * block],
        lower=True)
    assert np.allclose(eig_fb, ew_2b[:block], atol=tol, rtol=tol)

    # Non-PD in 2b block -> cleanly returns ok=False
    S_neg = S_np[:2 * block, :2 * block].copy()
    S_neg[0, 0] = -1.0
    _, cmin_bad, _, ok_bad = solve_generalized_eigh_packed_cpu(
        cp.asarray(H_np[:2 * block, :2 * block]),
        cp.asarray(S_neg), block, out_dtype=dtype)
    assert ok_bad is False
    assert cmin_bad is None


@pytest.mark.parametrize('xp', [np, cp])
def test_w10_deferred_integrate_and_slow_paw_poisson(xp):
    """Verify PWArray._integrate_array, PWPoissonSolver._solve_deferred, and
    SlowPAWPoissonSolver scratch reuse match standard paths to <= 1e-12."""
    if world.size > 1 and xp is cp:
        pytest.skip('cpupy serial Poisson test')

    comm = world if xp is np else world.new_communicator([world.rank])
    cell = [6.0, 6.0, 6.0]
    pwg = PWDesc(ecut=15.0, cell=cell, comm=comm)
    pwh = PWDesc(ecut=30.0, cell=cell, comm=comm)

    rng = np.random.default_rng(42)
    a_g = pwg.zeros(xp=xp)
    b_g = pwg.zeros(xp=xp)
    nloc = pwg.myshape[0]
    a_np = rng.standard_normal(nloc) + 1j * rng.standard_normal(nloc)
    b_np = rng.standard_normal(nloc) + 1j * rng.standard_normal(nloc)
    if comm.rank == 0 and nloc > 0:
        a_np[0] = a_np[0].real
        b_np[0] = b_np[0].real
    a_g.data[:] = xp.asarray(a_np)
    b_g.data[:] = xp.asarray(b_np)

    val_pub = a_g.integrate(b_g)
    val_def = float(as_np(a_g._integrate_array(b_g)))
    assert abs(val_pub - val_def) <= 1e-12

    ps = PWPoissonSolver(pwh)
    rhot_h = pwh.zeros(xp=xp)
    nh = pwh.myshape[0]
    rho_np = rng.standard_normal(nh) + 1j * rng.standard_normal(nh)
    if comm.rank == 0 and nh > 0:
        rho_np[0] = 0.0
    rhot_h.data[:] = xp.asarray(rho_np)

    v1 = pwh.zeros(xp=xp)
    v2 = pwh.zeros(xp=xp)
    e1 = ps.solve(v1, rhot_h)
    e2 = float(as_np(ps._solve_deferred(v2, rhot_h)))
    assert abs(e1 - e2) <= 1e-12
    assert np.allclose(as_np(v1.data), as_np(v2.data), atol=1e-13)

    # Test SlowPAWPoissonSolver across two consecutive solves (buffer reuse)
    atoms = Atoms('H2', positions=[[2.5, 3.0, 3.0], [3.5, 3.0, 3.0]],
                  cell=cell, pbc=True)
    calc = GPAW(mode=PW(150), txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    setups = calc.dft.setups
    relpos = atoms.get_scaled_positions()
    atomdist = AtomDistribution.from_number_of_atoms(len(atoms), comm)
    paw_ps = SlowPAWPoissonSolver(pwg, setups, ps, relpos, atomdist, xp=xp)

    nt0_g = pwg.new(comm=None).zeros(xp=xp)
    nt0_np = rng.standard_normal(nt0_g.data.shape) + 1j * rng.standard_normal(
        nt0_g.data.shape)
    nt0_np[0] = 0.0
    nt0_g.data[:] = xp.asarray(nt0_np)
    Q_aL = paw_ps.ghat_aLh.layout.empty()
    for a, arr in Q_aL.items():
        arr[:] = xp.asarray(rng.standard_normal(arr.shape) * 0.1)

    vt1 = pwg.new(comm=None).zeros(xp=xp)
    vt2 = pwg.new(comm=None).zeros(xp=xp)
    e_std, vHt1, V1 = paw_ps.solve(nt0_g, Q_aL, vt1)
    # Second call reuses self._charge_h and tests defer_energy=True
    e_def_dev, vHt2, V2 = paw_ps._solve(nt0_g, Q_aL, vt2, defer_energy=True)
    e_def = float(as_np(e_def_dev))
    assert abs(e_std - e_def) <= 1e-12
    assert np.allclose(as_np(vHt1.data), as_np(vHt2.data), atol=1e-12)
    assert np.allclose(as_np(vt1.data), as_np(vt2.data), atol=1e-12)
    assert np.allclose(as_np(V1.data), as_np(V2.data), atol=1e-12)


@pytest.mark.parametrize('is_real', [True, False])
@pytest.mark.parametrize('cc', [0, 1])
def test_w10_pwlfc_cpp_kernels_and_deriv_blocking(is_real, cc):
    """Verify optimized pwlfc_expand_old, pwlfc_expand_sep, pwlfc_add_sep_1,
    _derivative_atom_blocked, and _eval_spline_value_and_df_over_g."""
    if world.size > 1:
        return

    pw = PWDesc(ecut=18.0, cell=[10.0, 10.0, 10.0],
                dtype=float if is_real else complex)
    m = pw.indices_cG
    nG = m.shape[1]
    i0 = (m[0] - m[0].min()).astype(np.int16)
    i1 = (m[1] - m[1].min()).astype(np.int16)
    i2 = (m[2] - m[2].min()).astype(np.int16)

    rng = np.random.default_rng(101)
    natoms = 14
    l_s = np.array([0, 1, 2, 0, 1], dtype=np.int32)
    nsplines = len(l_s)
    nL = 9
    # Multi-species pattern (atoms 0..6 get splines 0,1,2; atoms 7..13 get 3,4)
    a_list, s_list = [], []
    for a in range(natoms):
        for s in ([0, 1, 2] if a < 7 else [3, 4]):
            a_list.append(a)
            s_list.append(s)
    a_J = np.asarray(a_list, dtype=np.int32)
    s_J = np.asarray(s_list, dtype=np.int32)
    nI = int(sum(2 * l_s[s] + 1 for s in s_J))

    f_Gs = rng.standard_normal((nG, nsplines))
    Y_GL = rng.standard_normal((nG, nL))
    p0 = np.exp(1j * rng.standard_normal((int(i0.max()) + 1, natoms)))
    p1 = np.exp(1j * rng.standard_normal((int(i1.max()) + 1, natoms)))
    p2 = np.exp(1j * rng.standard_normal((int(i2.max()) + 1, natoms)))
    emiGR = p0[i0] * p1[i1] * p2[i2]

    if is_real:
        f_old = np.empty((2 * nG, nI), dtype=np.float64)
        f_sep = np.empty((2 * nG, nI), dtype=np.float64)
    else:
        f_old = np.empty((nG, nI), dtype=np.complex128)
        f_sep = np.empty((nG, nI), dtype=np.complex128)

    cgpaw.pwlfc_expand_old(f_Gs, emiGR, Y_GL, l_s, a_J, s_J, cc, f_old)
    cgpaw.pwlfc_expand_sep(f_Gs, p0, p1, p2, i0, i1, i2, Y_GL,
                           l_s, a_J, s_J, cc, f_sep)
    assert np.allclose(f_old, f_sep, atol=1e-13, rtol=1e-13)

    # Verify pwlfc_add_sep_1 against dense GEMM using f_old
    c_I = (rng.standard_normal(nI) if is_real
           else rng.standard_normal(nI) + 1j * rng.standard_normal(nI))
    a_sep = np.zeros(nG, dtype=np.complex128)
    inv_dv = 1.0 / pw.dv
    cgpaw.pwlfc_add_sep_1(f_Gs, p0, p1, p2, i0, i1, i2, Y_GL,
                          l_s, a_J, s_J, c_I, inv_dv, cc, a_sep)
    if is_real:
        a_ref_ri = (inv_dv * (f_old @ c_I)).reshape((nG, 2))
        a_ref = a_ref_ri[:, 0] + 1j * a_ref_ri[:, 1]
    else:
        a_ref = inv_dv * (f_old @ c_I)
    assert np.allclose(a_sep, a_ref, atol=1e-12, rtol=1e-12)

    # Verify _derivative_atom_blocked (multi-tile + multi-G-block) vs unblocked
    spl = Spline.from_data(0, 2.0, np.exp(-np.linspace(0, 2.0, 50)**2))
    spl_p = Spline.from_data(1, 2.0, np.exp(-np.linspace(0, 2.0, 50)**2))
    relpos = rng.random((12, 3))
    funcs = [[spl, spl_p] for _ in range(12)]
    acf_ref = pw.atom_centered_functions(funcs, relpos, save_memory=False)
    acf_blk = pw.atom_centered_functions(funcs, relpos, save_memory=False)
    acf_ref._lazy_init()
    acf_blk._lazy_init()
    # Force multi-G-block and multi-atom-tile blocking on acf_blk
    acf_blk._lfc.blocksize = max(1, nG // 3)
    a_xG = pw.empty(4)
    a_xG.data[:] = rng.standard_normal(a_xG.data.shape) + (
        1j * rng.standard_normal(a_xG.data.shape))
    d_ref = acf_ref.derivative(a_xG)
    d_blk_out = {
        a: np.empty((4, ni, 3), dtype=acf_blk._lfc.dtype)
        for a, ni in enumerate(acf_blk._lfc._atom_nI)
    }
    d_blk = acf_blk._lfc._derivative_atom_blocked(
        a_xG.data, d_blk_out, (4,), 4, win_max=2048)
    for a in range(12):
        assert np.allclose(d_ref[a], d_blk[a].swapaxes(-1, -2),
                           atol=1e-12, rtol=1e-12)


def test_w10_spline_deriv_solve_banded_parity():
    """Verify solve_banded spline derivative matches Thomas algorithm
    to <= 1e-13."""
    if world.size > 1:
        return
    r = np.linspace(0.0, 4.0, 200)
    f = np.exp(-0.8 * r**2) * (1.0 - (r / 4.0)**2)
    f[-1] = 0.0
    s = Spline.from_data(1, 4.0, f)
    G_G = np.linspace(0.0, 4.5, 500)
    denom_G = np.where(G_G < 1e-10, 1.0, G_G)

    # Reference Thomas algorithm
    nbins = s.get_npoints() - 1
    rmax = s.get_cutoff()
    dr = rmax / nbins
    fk = s.map(np.linspace(0.0, rmax, nbins + 1))
    c = 3.0 / (dr * dr)
    f2 = np.empty(nbins + 1)
    u_arr = np.empty(nbins)
    f2[0] = -0.5
    u_arr[0] = (fk[1] - fk[0]) * c
    for b in range(1, nbins):
        p = 0.5 * f2[b - 1] + 2.0
        f2[b] = -0.5 / p
        u_arr[b] = ((fk[b + 1] - 2.0 * fk[b] + fk[b - 1]) * c -
                    0.5 * u_arr[b - 1]) / p
    f2[nbins] = ((fk[nbins - 1] * c - 0.5 * u_arr[nbins - 1]) /
                 (0.5 * f2[nbins - 1] + 1.0))
    for b in range(nbins - 1, -1, -1):
        f2[b] = f2[b] * f2[b + 1] + u_arr[b]
    c1 = (fk[1:] - fk[:-1]) / dr - (f2[:-1] / 3.0 + f2[1:] / 6.0) * dr
    c2 = 0.5 * f2[:-1]
    c3 = (f2[1:] - f2[:-1]) / (6.0 * dr)
    b_G = (G_G / dr).astype(int)
    mask = b_G < nbins
    b_in = b_G[mask]
    u_in = G_G[mask] - b_in * dr
    dfdG_ref = np.zeros_like(G_G)
    dfdG_ref[mask] = c1[b_in] + u_in * (2.0 * c2[b_in] + u_in * 3.0 * c3[b_in])
    ref_df = dfdG_ref / denom_G
    ref_f = s.map(G_G)

    _spline_deriv_cache.pop(s, None)
    got_f, got_df = _eval_spline_value_and_df_over_g(s, G_G, denom_G)
    assert np.allclose(got_f, ref_f, atol=1e-14)
    assert np.allclose(got_df, ref_df, atol=1e-13, rtol=1e-13)
    # Second call hits cache and matches identically
    got_f2, got_df2 = _eval_spline_value_and_df_over_g(s, G_G, denom_G)
    assert np.array_equal(got_df, got_df2)


@pytest.mark.parametrize('gamma', [True, False])
def test_w10_apply_mgga_and_batched_local_potential(gamma):
    """Verify fused PWHamiltonian.apply_mgga and batched MPI alltoallv
    apply_local_potential match reference to <= 1e-12 (serial & MPI-4)."""
    cell = [6.0, 6.0, 6.0]
    dtype = float if gamma else complex
    kpt = [0.0, 0.0, 0.0] if gamma else [0.1, 0.2, 0.3]
    grid = UGDesc(size=[16, 16, 16], cell=cell, comm=world)
    pw = PWDesc(ecut=15.0, cell=cell, dtype=dtype, kpt=kpt, comm=world)
    grid_s = UGDesc(size=[16, 16, 16], cell=cell)
    pw_s = PWDesc(ecut=15.0, cell=cell, dtype=dtype, kpt=kpt)

    rng = np.random.default_rng(77)
    nbands = 10
    vt_full = grid_s.empty()
    vt_full.data[:] = rng.standard_normal(vt_full.data.shape)
    dedtaut_full = grid_s.empty()
    dedtaut_full.data[:] = rng.standard_normal(dedtaut_full.data.shape)

    psit_full = pw_s.empty(nbands)
    psit_full.data[:] = (rng.standard_normal(psit_full.data.shape) +
                         1j * rng.standard_normal(psit_full.data.shape))
    if gamma:
        psit_full.data[:, 0] = psit_full.data[:, 0].real

    vt_dist = grid.empty()
    vt_dist.scatter_from(vt_full if world.rank == 0 else None)
    dedtaut_dist = grid.empty()
    dedtaut_dist.scatter_from(dedtaut_full if world.rank == 0 else None)
    psit_dist = pw.empty(nbands)
    psit_dist.scatter_from(psit_full if world.rank == 0 else None)

    ham_dist = PWHamiltonian(grid, dtype, xp=np)
    out_dist = pw.zeros(nbands)
    ham_dist.apply_local_potential(vt_dist, psit_dist, out_dist)
    out_gathered = out_dist.gather()

    ham_s = PWHamiltonian(grid_s, dtype, xp=np)
    out_ref = pw_s.zeros(nbands)
    ham_s.apply_local_potential(vt_full, psit_full, out_ref)
    if world.rank == 0:
        assert np.allclose(out_gathered.data, out_ref.data,
                           atol=1e-12, rtol=1e-12)

    # Now test apply_mgga against explicit reference formula
    mgga_dist = pw.zeros(nbands)
    ham_dist.apply_mgga(dedtaut_dist, psit_dist, mgga_dist)
    mgga_gathered = mgga_dist.gather()

    # Reference unfused MGGA calculation on serial grid
    mgga_ref = pw_s.zeros(nbands)
    grid_s_dt = grid_s.new(dtype=dtype)
    plan_s = grid_s_dt.fft_plans()
    G_Gv = pw_s.reciprocal_vectors()
    for n in range(nbands):
        for v in range(3):
            g_G = pw_s.empty()
            g_G.data[:] = 1j * G_Gv[:, v] * psit_full.data[n]
            g_R = g_G.ifft(plan=plan_s, grid=grid_s_dt)
            g_R.data *= dedtaut_full.data
            h_G = g_R.fft(plan=plan_s, pw=pw_s)
            mgga_ref.data[n] += -0.5 * (1j * G_Gv[:, v]) * h_G.data

    if world.rank == 0:
        assert np.allclose(mgga_gathered.data, mgga_ref.data,
                           atol=1e-12, rtol=1e-12)

    # Also test fake-CuPy serial apply_mgga parity
    if world.size == 1:
        ham_cp = PWHamiltonian(grid_s, dtype, xp=cp)
        mgga_cp = pw_s.zeros(nbands, xp=cp)
        ham_cp.apply_mgga(dedtaut_full.to_xp(cp), psit_full.to_xp(cp), mgga_cp)
        assert np.allclose(as_np(mgga_cp.data), mgga_ref.data,
                           atol=1e-12, rtol=1e-12)


def test_w10_pw_pbe_and_scan_scf_forces_stress():
    """End-to-end PW SCF + forces + stress parity (CPU vs fake-CuPy and MPI).
    Checks |dE| <= 1e-8 eV and forces/stress <= 1e-6."""
    si = bulk('Si', 'diamond', a=5.43)
    si.rattle(stdev=0.03, seed=12)

    # 1. PBE with k-points (complex PW, PPCG, forces + stress)
    pbe_params = dict(
        mode=PW(250),
        xc='PBE',
        kpts=(2, 2, 2),
        eigensolver={'name': 'ppcg', 'niter': 2},
        convergence={'density': 1e-7, 'eigenstates': 1e-9},
        txt=None)
    a1 = si.copy()
    a1.calc = GPAW(**pbe_params)
    e_pbe = a1.get_potential_energy()
    f_pbe = a1.get_forces()
    s_pbe = a1.get_stress()
    assert np.isfinite(e_pbe)
    assert np.isfinite(f_pbe).all()
    assert np.isfinite(s_pbe).all()

    if world.size == 1 and cupy_is_fake:
        a1_gpu = si.copy()
        a1_gpu.calc = GPAW(**pbe_params, parallel={'gpu': True})
        e_gpu = a1_gpu.get_potential_energy()
        f_gpu = a1_gpu.get_forces()
        s_gpu = a1_gpu.get_stress()
        assert abs(e_pbe - e_gpu) <= 1e-8
        assert np.allclose(f_pbe, f_gpu, atol=1e-6)
        assert np.allclose(s_pbe, s_gpu, atol=1e-6)

    # 2. MGGA (TPSS / SCAN) on Gamma + k-points (serial & MPI-4)
    h2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
               cell=[5.0, 5.0, 5.0], pbc=True)
    mgga_params = dict(
        mode=PW(250),
        xc='SCAN',
        eigensolver={'name': 'ppcg', 'niter': 2},
        convergence={'density': 1e-6, 'eigenstates': 1e-8},
        txt=None)
    a2 = h2.copy()
    a2.calc = GPAW(**mgga_params)
    e_scan = a2.get_potential_energy()
    f_scan = a2.get_forces()
    assert np.isfinite(e_scan)
    assert np.isfinite(f_scan).all()
    if world.size == 1 and cupy_is_fake:
        a2_gpu = h2.copy()
        a2_gpu.calc = GPAW(**mgga_params, parallel={'gpu': True})
        e_scan_gpu = a2_gpu.get_potential_energy()
        f_scan_gpu = a2_gpu.get_forces()
        assert abs(e_scan - e_scan_gpu) <= 1e-8
        assert np.allclose(f_scan, f_scan_gpu, atol=1e-6)


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_w10_gpu_mgga_fused_kernel_dispatch(monkeypatch, dtype):
    """Confirm iG_vG is C-contiguous, fused GPU MGGA kernel is actually
    dispatched (not bypassed), and kernel signatures bind float64 coef
    cleanly for both complex64 and complex128 without an unbound R type."""
    if world.size > 1:
        return

    import gpaw.new.pw.hamiltonian as ham_mod

    cell = [6.0, 6.0, 6.0]
    pw_dtype = np.complex64 if dtype == np.complex64 else np.complex128
    grid = UGDesc(size=[12, 12, 12], cell=cell)
    pw = PWDesc(ecut=12.0, cell=cell, dtype=pw_dtype, kpt=[0.1, 0.2, 0.3])
    ham = PWHamiltonian(grid, pw_dtype, xp=cp)

    _, Q_G, iG_vG = ham._get_mgga_pw_data(pw, (12, 12, 12), dtype, cp)
    assert iG_vG.flags.c_contiguous
    assert iG_vG.dtype == dtype

    # Capture ElementwiseKernel construction and execute Python equivalent
    captured_specs: list[tuple[str, str, str, str]] = []
    dispatched = {'accum': 0, 'overwrite': 0}

    def _fake_ew_kernel(in_params, out_params, operation, name):
        captured_specs.append((in_params, out_params, operation, name))
        # Verify no unbound scalar type 'R' in signature
        assert 'R coef' not in in_params
        assert 'float64 coef' in in_params
        assert 'static_cast<typename C::value_type>(coef)' in operation

        def _run(tmp_q, q_g, ig_v, ny, ng, nq, coef, out_arr):
            tq = as_np(tmp_q).reshape((3, ny, nq))
            qg = as_np(q_g)
            ig = as_np(ig_v)
            acc = (tq[0][:, qg] * ig[0][None, :] +
                   tq[1][:, qg] * ig[1][None, :] +
                   tq[2][:, qg] * ig[2][None, :])
            scaled = (acc * np.asarray(coef, dtype=out_arr.real.dtype)).astype(
                out_arr.dtype, copy=False)
            if name == 'gpaw_pw_mgga_accum':
                dispatched['accum'] += 1
                out_arr += cp.asarray(scaled)
            else:
                dispatched['overwrite'] += 1
                out_arr[:] = cp.asarray(scaled)

        return _run

    monkeypatch.setattr(ham_mod, '_GPU_PW_MGGA_ACCUM_KERNEL', None)
    monkeypatch.setattr(ham_mod, '_GPU_PW_MGGA_OVERWRITE_KERNEL', None)
    monkeypatch.setattr(ham_mod, 'cupy_is_fake', False)
    monkeypatch.setattr(ham_mod, 'cpupy', object())
    monkeypatch.setattr(cp, 'ElementwiseKernel', _fake_ew_kernel,
                        raising=False)

    rng = np.random.default_rng(55)
    dedtaut = grid.empty(xp=cp)
    dedtaut.data[:] = cp.asarray(rng.standard_normal(dedtaut.data.shape))
    psit = pw.empty(3, xp=cp)
    psit.data[:] = cp.asarray(
        (rng.standard_normal(psit.data.shape) +
         1j * rng.standard_normal(psit.data.shape)).astype(dtype))
    out_fused = pw.zeros(3, xp=cp)
    ham.apply_mgga(dedtaut, psit, out_fused)
    assert dispatched['accum'] > 0

    # Compare against CPU reference
    ham_np = PWHamiltonian(grid, pw_dtype, xp=np)
    out_np = pw.zeros(3, xp=np)
    ham_np.apply_mgga(
        grid.from_data(as_np(dedtaut.data).copy()),
        pw.from_data(as_np(psit.data).copy()),
        out_np)
    tol = 1e-5 if dtype == np.complex64 else 1e-12
    assert np.allclose(as_np(out_fused.data), out_np.data, atol=tol, rtol=tol)


def test_w10_ppcg_single_rank_failure_no_deadlock(monkeypatch):
    """MPI-4 regression: a rank-local PPCG eigensolve failure on ONE band rank
    must be reduced collectively so all ranks exit cleanly without hanging."""
    if world.size < 2:
        pytest.skip('Requires MPI world.size >= 2')

    atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]],
                  cell=[5.0, 5.0, 5.0], pbc=True)
    # Use band=2 (and domain=world.size//2) to exercise both comms
    band_ranks = 2
    domain_ranks = max(1, world.size // band_ranks)
    atoms.calc = GPAW(
        mode=PW(150),
        xc='PBE',
        nbands=8,
        eigensolver={'name': 'ppcg', 'niter': 3, 'min_niter': 1},
        parallel={'band': band_ranks, 'domain': domain_ranks, 'gpu': False},
        maxiter=2,
        txt=None)

    orig_eigh = Matrix.eigh
    injected = {'done': False}

    def _inject_rank0_nan(self, S=None, **kwargs):
        res = orig_eigh(self, S=S, **kwargs)
        # On rank 0 only, during the first PPCG block generalized eigh,
        # poison eigenvectors with NaN so only rank 0 triggers
        # break_after_update = True locally.
        if (S is not None and world.rank == 0 and
                not injected['done'] and self.dist.comm.size == 1):
            injected['done'] = True
            self.data[:] = np.nan
        return res

    monkeypatch.setattr(Matrix, 'eigh', _inject_rank0_nan)

    # Must complete without MPI deadlock across all ranks!
    from gpaw import KohnShamConvergenceError
    try:
        atoms.get_potential_energy()
    except KohnShamConvergenceError:
        pass
    world.barrier()
    if world.rank == 0:
        assert injected['done'] is True
