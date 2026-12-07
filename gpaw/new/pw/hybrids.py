from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from math import pi
from pathlib import Path
from time import time
from typing import IO, TYPE_CHECKING
import weakref

import numpy as np
from ase.units import Ha
from scipy.linalg.blas import get_blas_funcs

from gpaw.core import PWArray, PWDesc, UGArray, UGDesc
from gpaw.core.arrays import XArray
from gpaw.core.atom_arrays import (AtomArrays, AtomArraysLayout,
                                   AtomDistribution)
from gpaw.core.pwacf import PWAtomCenteredFunctions
from gpaw.gpu import as_np, cupy_is_fake, gpu_gemm
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import serial_comm
from gpaw.new.c import GPU_AWARE_MPI
from gpaw.new.ibzwfs import IBZWaveFunctions
from gpaw.new.logger import Logger
from gpaw.new.pw.hamiltonian import PWHamiltonian, _gpu_free_vram_bytes
from gpaw.new.pwfd.ibzwfs import PWFDIBZWaveFunctions
from gpaw.new.pwfd.wave_functions import PWFDWaveFunctions
from gpaw.new.xc import create_functional
from gpaw.setup import Setups
from gpaw.utilities import pack_density, unpack_hermitian
from gpaw.utilities.blas import mmm

if TYPE_CHECKING:
    from gpaw.dft import DFT

_SPECIES_PAW_MIN_ATOMS = 6

_HYBRID_GPU_RAW_MODULE_SRC = r'''
extern "C" {

__global__ void pair_mul_conj_c128(
    const double* __restrict__ ut2,
    const double* __restrict__ ut1,
    double* __restrict__ out,
    long long ny, long long NR)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)blockIdx.y;
    if (r < NR && n < ny) {
        long long o = (n * NR + r) * 2;
        long long u = r * 2;
        double ar = ut2[o];
        double ai = ut2[o + 1];
        double br = ut1[u];
        double bi = ut1[u + 1];
        out[o] = ar * br + ai * bi;
        out[o + 1] = ai * br - ar * bi;
    }
}

__global__ void pair_mul_f64(
    const double* __restrict__ ut2,
    const double* __restrict__ ut1,
    double* __restrict__ out,
    long long ny, long long n01, long long n2,
    long long tmp_ldz, long long tmp_bstride)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)blockIdx.y;
    long long NR = n01 * n2;
    if (r < NR && n < ny) {
        long long row = r / n2;
        long long col = r - row * n2;
        long long u_off = n * NR + r;
        long long t_off = n * tmp_bstride + row * tmp_ldz + col;
        out[t_off] = ut2[u_off] * ut1[r];
    }
}

__global__ void pair_mul_2d_conj_c128(
    const double* __restrict__ ut2,
    const double* __restrict__ ut1,
    double* __restrict__ out,
    long long m1, long long m2, long long NR)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long k = (long long)blockIdx.y;
    long long M = m1 * m2;
    if (r < NR && k < M) {
        long long s = k / m2;
        long long t = k - s * m2;
        long long o = (k * NR + r) * 2;
        long long u2 = (t * NR + r) * 2;
        long long u1 = (s * NR + r) * 2;
        double ar = ut2[u2];
        double ai = ut2[u2 + 1];
        double br = ut1[u1];
        double bi = ut1[u1 + 1];
        out[o] = ar * br + ai * bi;
        out[o + 1] = ai * br - ar * bi;
    }
}

__global__ void pair_mul_2d_f64(
    const double* __restrict__ ut2,
    const double* __restrict__ ut1,
    double* __restrict__ out,
    long long m1, long long m2, long long n01, long long n2,
    long long tmp_ldz, long long tmp_bstride)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long k = (long long)blockIdx.y;
    long long M = m1 * m2;
    long long NR = n01 * n2;
    if (r < NR && k < M) {
        long long s = k / m2;
        long long t = k - s * m2;
        long long row = r / n2;
        long long col = r - row * n2;
        long long u2 = t * NR + r;
        long long u1 = s * NR + r;
        long long t_off = k * tmp_bstride + row * tmp_ldz + col;
        out[t_off] = ut2[u2] * ut1[u1];
    }
}

__global__ void gather_add_coulomb_c128(
    double* __restrict__ rhot,
    const double* __restrict__ tmpQ,
    const int* __restrict__ Q_G,
    const double* __restrict__ v_G,
    double inv_NR, long long ny, long long NG, long long NQ)
{
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)blockIdx.y;
    if (g < NG && n < ny) {
        long long qo = (n * NQ + (long long)Q_G[g]) * 2;
        long long ro = (n * NG + g) * 2;
        double vg = v_G[g];
        rhot[ro] = (rhot[ro] + inv_NR * tmpQ[qo]) * vg;
        rhot[ro + 1] = (rhot[ro + 1] + inv_NR * tmpQ[qo + 1]) * vg;
    }
}

__global__ void gather_add_coulomb_energy_c128(
    double* __restrict__ rhot,
    const double* __restrict__ tmpQ,
    const int* __restrict__ Q_G,
    const double* __restrict__ v_G,
    double* __restrict__ e_partial,
    double inv_NR, long long ny, long long NG, long long NQ, long long is_real)
{
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    long long n = (long long)blockIdx.y;
    long long start = (long long)blockIdx.x * blockDim.x + tid;
    long long stride = (long long)gridDim.x * blockDim.x;
    double acc = 0.0;
    if (n < ny) {
        for (long long g = start; g < NG; g += stride) {
            long long qo = (n * NQ + (long long)Q_G[g]) * 2;
            long long ro = (n * NG + g) * 2;
            double rx = rhot[ro] + inv_NR * tmpQ[qo];
            double ry = rhot[ro + 1] + inv_NR * tmpQ[qo + 1];
            double vg = v_G[g];
            double vx = rx * vg;
            double vy = ry * vg;
            rhot[ro] = vx;
            rhot[ro + 1] = vy;
            double term = rx * vx + ry * vy;
            if (is_real) {
                term *= 2.0;
                if (g == 0) {
                    term -= (rx * vx - ry * vy);
                }
            }
            acc += term;
        }
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0 && n < ny) {
        e_partial[n * (long long)gridDim.x + (long long)blockIdx.x] = sdata[0];
    }
}

__global__ void mul_acc_c128(
    double* __restrict__ acc,
    const double* __restrict__ tmpR,
    const double* __restrict__ ut1,
    double scale_x, long long ny, long long NR)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)blockIdx.y;
    if (r < NR && n < ny) {
        long long o = (n * NR + r) * 2;
        long long u = r * 2;
        double ar = tmpR[o];
        double ai = tmpR[o + 1];
        double br = ut1[u];
        double bi = ut1[u + 1];
        acc[o] += scale_x * (ar * br - ai * bi);
        acc[o + 1] += scale_x * (ar * bi + ai * br);
    }
}

__global__ void mul_acc_f64(
    double* __restrict__ acc,
    const double* __restrict__ tmpR,
    const double* __restrict__ ut1,
    double scale_x, long long ny, long long n01, long long n2,
    long long tmp_ldz, long long tmp_bstride)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)blockIdx.y;
    long long NR = n01 * n2;
    if (r < NR && n < ny) {
        long long row = r / n2;
        long long col = r - row * n2;
        long long u_off = n * NR + r;
        long long t_off = n * tmp_bstride + row * tmp_ldz + col;
        acc[u_off] += scale_x * tmpR[t_off] * ut1[r];
    }
}

__global__ void mul_acc_2d_c128(
    double* __restrict__ acc,
    const double* __restrict__ tmpR,
    const double* __restrict__ ut1,
    const double* __restrict__ scales_x,
    long long m1, long long m2, long long NR)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long t = (long long)blockIdx.y;
    if (r < NR && t < m2) {
        long long ao = (t * NR + r) * 2;
        double acc_r = acc[ao];
        double acc_i = acc[ao + 1];
        for (long long s = 0; s < m1; ++s) {
            long long k = s * m2 + t;
            long long to = (k * NR + r) * 2;
            long long u1 = (s * NR + r) * 2;
            double sx = scales_x[s];
            double ar = tmpR[to];
            double ai = tmpR[to + 1];
            double br = ut1[u1];
            double bi = ut1[u1 + 1];
            acc_r += sx * (ar * br - ai * bi);
            acc_i += sx * (ar * bi + ai * br);
        }
        acc[ao] = acc_r;
        acc[ao + 1] = acc_i;
    }
}

__global__ void mul_acc_2d_f64(
    double* __restrict__ acc,
    const double* __restrict__ tmpR,
    const double* __restrict__ ut1,
    const double* __restrict__ scales_x,
    long long m1, long long m2, long long n01, long long n2,
    long long tmp_ldz, long long tmp_bstride)
{
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long t = (long long)blockIdx.y;
    long long NR = n01 * n2;
    if (r < NR && t < m2) {
        long long row = r / n2;
        long long col = r - row * n2;
        long long ao = t * NR + r;
        double acc_v = acc[ao];
        for (long long s = 0; s < m1; ++s) {
            long long k = s * m2 + t;
            long long t_off = k * tmp_bstride + row * tmp_ldz + col;
            long long u1 = s * NR + r;
            acc_v += scales_x[s] * tmpR[t_off] * ut1[u1];
        }
        acc[ao] = acc_v;
    }
}

__global__ void gather_add_pw_c128(
    double* __restrict__ dst,
    const double* __restrict__ tmpQ,
    const int* __restrict__ Q_G,
    double scale, long long ny, long long NG, long long NQ)
{
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)blockIdx.y;
    if (g < NG && n < ny) {
        long long qo = (n * NQ + (long long)Q_G[g]) * 2;
        long long doff = (n * NG + g) * 2;
        dst[doff] += scale * tmpQ[qo];
        dst[doff + 1] += scale * tmpQ[qo + 1];
    }
}

}
'''

_HYBRID_GPU_KERNELS_CACHE: dict[int, dict | None] = {}


def _get_hybrid_gpu_kernels(xp) -> dict | None:
    if xp is np or cupy_is_fake or not hasattr(xp, 'RawModule'):
        return None
    key = id(xp)
    if key in _HYBRID_GPU_KERNELS_CACHE:
        return _HYBRID_GPU_KERNELS_CACHE[key]
    try:
        mod = xp.RawModule(code=_HYBRID_GPU_RAW_MODULE_SRC)
        kernels = {
            'pair_mul_conj_c128': mod.get_function('pair_mul_conj_c128'),
            'pair_mul_f64': mod.get_function('pair_mul_f64'),
            'pair_mul_2d_conj_c128': mod.get_function('pair_mul_2d_conj_c128'),
            'pair_mul_2d_f64': mod.get_function('pair_mul_2d_f64'),
            'gather_add_coulomb_c128': mod.get_function(
                'gather_add_coulomb_c128'),
            'gather_add_coulomb_energy_c128': mod.get_function(
                'gather_add_coulomb_energy_c128'),
            'mul_acc_c128': mod.get_function('mul_acc_c128'),
            'mul_acc_f64': mod.get_function('mul_acc_f64'),
            'mul_acc_2d_c128': mod.get_function('mul_acc_2d_c128'),
            'mul_acc_2d_f64': mod.get_function('mul_acc_2d_f64'),
            'gather_add_pw_c128': mod.get_function('gather_add_pw_c128'),
        }
    except Exception:
        kernels = None
    _HYBRID_GPU_KERNELS_CACHE[key] = kernels
    return kernels


def _xp_mmm(xp, alpha, a, opa, b, opb, beta, c) -> None:
    if a.size == 0 or b.size == 0 or c.size == 0:
        if c.size > 0:
            if beta == 0.0:
                c[:] = 0.0
            elif beta != 1.0:
                c *= beta
        return
    if xp is np:
        mmm(alpha, a, opa, b, opb, beta, c)
    else:
        gpu_gemm(opa.replace('C', 'H'), opb.replace('C', 'H'),
                 a, b, c, alpha, beta)


def _ghat_forward(ghat_aLG, ghat_GA, Q_data, rhot_data,
                  dv: float, is_real: bool, xp, beta: float = 0.0) -> None:
    if ghat_GA is not None:
        if is_real:
            _xp_mmm(xp, 1.0 / dv, Q_data, 'N', ghat_GA, 'T',
                    beta, rhot_data.view(float))
        else:
            _xp_mmm(xp, 1.0 / dv, Q_data, 'N', ghat_GA, 'C',
                    beta, rhot_data)
        return

    lfc = ghat_aLG._lfc
    if beta == 0.0:
        rhot_data[:] = 0.0
    elif beta != 1.0:
        rhot_data *= beta
    for G1, G2 in lfc.block():
        f_GI = lfc._expand_buffered(G1, G2, cc=not is_real)
        if is_real:
            _xp_mmm(xp, 1.0 / dv, Q_data, 'N', f_GI, 'T',
                    1.0, rhot_data[:, G1:G2].view(float))
        else:
            _xp_mmm(xp, 1.0 / dv, Q_data, 'N', f_GI, 'C',
                    1.0, rhot_data[:, G1:G2])


def _ghat_backward(ghat_aLG, ghat_GA, rhot_data, Q_data,
                   is_real: bool, xp) -> None:
    if ghat_GA is not None:
        if is_real:
            ghat_GA[0] *= 0.5
            try:
                _xp_mmm(xp, 2.0, rhot_data.view(float), 'N', ghat_GA, 'N',
                        0.0, Q_data)
            finally:
                ghat_GA[0] *= 2.0
        else:
            _xp_mmm(xp, 1.0, rhot_data, 'N', ghat_GA, 'N', 0.0, Q_data)
        return

    lfc = ghat_aLG._lfc
    Q_data[:] = 0.0
    for G1, G2 in lfc.block():
        f_GI = lfc._expand_buffered(G1, G2, cc=not is_real)
        if is_real:
            if G1 == 0 and f_GI.shape[0] > 0:
                f_GI[0] *= 0.5
            try:
                _xp_mmm(xp, 2.0, rhot_data[:, G1:G2].view(float), 'N',
                        f_GI, 'N', 1.0, Q_data)
            finally:
                if G1 == 0 and f_GI.shape[0] > 0:
                    f_GI[0] *= 2.0
        else:
            _xp_mmm(xp, 1.0, rhot_data[:, G1:G2], 'N',
                    f_GI, 'N', 1.0, Q_data)


def build_little_group_data(
    ibz,
) -> dict[tuple[float, ...], tuple[dict[int, int], list]]:
    """Build stabilizer ops and BZ k1 orbit weights per IBZ k-point."""
    if ibz is None:
        return {}
    bz2bz_Ks = getattr(ibz, 'bz2bz_Ks', None)
    if bz2bz_Ks is None or len(ibz.bz) <= 1:
        return {}
    # Restrict to symmetry operations that preserve the discrete BZ mesh
    # (columns with -1 map at least one k-point outside the mesh, e.g., on
    # shifted Monkhorst-Pack grids in non-orthogonal cells).
    valid_s = np.all(bz2bz_Ks >= 0, axis=0)
    if not np.any(valid_s):
        return {}
    nbzk = len(ibz.bz)
    symmetries = ibz.symmetries
    U_scc = symmetries.rotation_scc
    t_sc = symmetries.translation_sc
    nsym = len(U_scc)
    lg_data: dict[tuple[float, ...], tuple[dict[int, int], list]] = {}
    has_reduction = False
    for k_ibz in range(len(ibz)):
        K2 = int(ibz.ibz2bz_k[k_ibz])
        kkey = tuple(np.round(ibz.kpt_kc[k_ibz], 12))
        stab = np.flatnonzero((bz2bz_Ks[K2] == K2) & valid_s)
        if len(stab) == 0:
            continue
        if len(stab) > 1:
            has_reduction = True
        visited = np.zeros(nbzk, dtype=bool)
        orbit_weights: dict[int, int] = {}
        for K1 in range(nbzk):
            if visited[K1]:
                continue
            orbit = np.unique(bz2bz_Ks[K1, stab])
            visited[orbit] = True
            orbit_weights[int(K1)] = int(len(orbit))
        stab_ops = [
            (int(s_idx), U_scc[int(s_idx) % nsym],
             t_sc[int(s_idx) % nsym], bool(int(s_idx) >= nsym))
            for s_idx in stab]
        lg_data[kkey] = (orbit_weights, stab_ops)
    return lg_data if has_reduction else {}


def _compute_pw_sym_map(pw: PWDesc,
                        U_cc: np.ndarray,
                        t_c: np.ndarray,
                        complex_conjugate: bool,
                        xp):
    """Precompute G-index permutation and phase for stabilizer op on pw."""
    is_real = np.issubdtype(pw.dtype, np.floating)
    U_eff = -np.asarray(U_cc) if complex_conjugate else np.asarray(U_cc)
    dk_c = np.round(U_eff @ pw.kpt_c - pw.kpt_c).astype(int)
    assert np.allclose(U_eff @ pw.kpt_c - pw.kpt_c, dk_c, atol=1e-8)

    g1_cG = U_eff @ pw.indices_cG + dk_c[:, None]
    g2_cG = pw.indices_cG
    gmax = np.maximum(np.max(np.abs(g1_cG), axis=1),
                      np.max(np.abs(g2_cG), axis=1))
    size_c = 2 * gmax + 2
    Q1_G = np.ravel_multi_index(g1_cG, size_c, mode='wrap')
    Q2_G = np.ravel_multi_index(g2_cG, size_c, mode='wrap')
    G_Q = np.full(int(np.prod(size_c)), -1, dtype=int)
    G_Q[Q1_G] = np.arange(len(Q1_G), dtype=int)
    G1_G2 = G_Q[Q2_G]
    outside_G2 = None
    if is_real:
        outside_G2 = G1_G2 == -1
        Q2_neg = np.ravel_multi_index(
            -g2_cG[:, outside_G2], size_c, mode='wrap')
        G1_G2[outside_G2] = G_Q[Q2_neg]
    assert -1 not in G1_G2

    phase_G_xp = None
    if np.any(t_c != 0.0):
        t_rot = np.linalg.solve(U_cc.T, t_c)
        phase_G = np.exp(2j * pi * ((g2_cG.T + pw.kpt_c) @ t_rot))
        phase_G_xp = xp.asarray(phase_G)

    return (xp.asarray(G1_G2),
            None if outside_G2 is None else xp.asarray(outside_G2),
            phase_G_xp)


def _apply_pw_sym_array(arr_nG, G1_G2_xp, outside_xp, phase_G_xp,
                        is_real: bool, complex_conjugate: bool):
    out = arr_nG[:, G1_G2_xp].copy()
    if is_real and outside_xp is not None:
        out.imag[:, outside_xp] = -out.imag[:, outside_xp]
    if complex_conjugate:
        out.imag *= -1
    if phase_G_xp is not None:
        out *= phase_G_xp
    return out


@dataclass
class Psit:
    ut_nR: UGArray
    P_ani: AtomArrays
    f_n: np.ndarray
    kpt_c: np.ndarray
    Q_aniL: dict[int, np.ndarray]
    spin: int
    dP_anvi: AtomArrays | None = None  # used for forces
    k_bz: int = -1
    _species_q1_cache: dict[tuple, object] = field(
        default_factory=dict, repr=False, compare=False)

    def invalidate_cache(self) -> None:
        """Clear cached species-packed Q1 buffers."""
        self._species_q1_cache.clear()


def _array_sig(arr) -> tuple:
    if isinstance(arr, np.ndarray):
        ptr = int(arr.ctypes.data)
    else:
        data_obj = getattr(arr, 'data', None)
        ptr = int(getattr(data_obj, 'ptr', 0))
    return (id(arr), tuple(arr.shape), str(arr.dtype), ptr)


_MAX_SPECIES_Q1_CACHE_BYTES = 64 * 1024 * 1024


def _get_direct_q1_cached(psit1: Psit, a: int, Q1_niL, xp):
    """Return cached ``(Q1_xp, Q1_H_xp)`` for direct PAW atom *a*."""
    cache = getattr(psit1, '_species_q1_cache', None)
    if cache is None:
        cache = {}
        psit1._species_q1_cache = cache
    key = ('direct', a, xp is np, _array_sig(Q1_niL))
    cached = cache.get(key)
    if cached is not None:
        return cached
    Q1_xp = (xp.asarray(Q1_niL)
             if (xp is not np and isinstance(Q1_niL, np.ndarray))
             else Q1_niL)
    if np.issubdtype(Q1_xp.dtype, np.complexfloating):
        Q1_H_xp = xp.ascontiguousarray(xp.moveaxis(Q1_xp, 1, 2).conj())
    else:
        Q1_H_xp = xp.ascontiguousarray(xp.moveaxis(Q1_xp, 1, 2))
    item_bytes = int(Q1_xp.nbytes) + int(Q1_H_xp.nbytes)
    if item_bytes <= _MAX_SPECIES_Q1_CACHE_BYTES:
        total_bytes = sum(
            (int(v[0].nbytes) + int(v[1].nbytes)) if isinstance(v, tuple)
            else int(v.nbytes)
            for v in cache.values())
        if total_bytes + item_bytes > _MAX_SPECIES_Q1_CACHE_BYTES:
            cache.clear()
        cache[key] = (Q1_xp, Q1_H_xp)
    return Q1_xp, Q1_H_xp


def _get_species_q1_fwd_4d(
        psit1: Psit,
        atoms_g: list[int],
        S: int,
        ni: int,
        nL: int,
        sub_n1: list[int],
        sub_np,
        sub_xp,
        eikR_conj,
        xp,
        q_dtype):
    """Return phased species-packed Q1 tensor ``(S, ni, nc, nL)``."""
    Q1_aniL = psit1.Q_aniL
    nc = len(sub_n1)
    cache = getattr(psit1, '_species_q1_cache', None)
    if cache is None:
        cache = {}
        psit1._species_q1_cache = cache

    arr_sig = tuple(_array_sig(Q1_aniL[a]) for a in atoms_g)
    ut_sig = _array_sig(psit1.ut_nR.data)
    kpt_sig = tuple(float(x) for x in psit1.kpt_c)
    raw_key = (
        'raw', tuple(atoms_g), ni, nL, tuple(sub_n1),
        str(np.dtype(q_dtype)), xp is np, id(Q1_aniL),
        arr_sig, ut_sig, kpt_sig)

    Q1_raw_4d = cache.get(raw_key)
    if Q1_raw_4d is None:
        if xp is not np and all(isinstance(Q1_aniL[a], np.ndarray)
                                for a in atoms_g):
            q1_host = np.empty((S, ni, nc, nL), dtype=q_dtype)
            for s_i, a in enumerate(atoms_g):
                q1_host[s_i] = np.moveaxis(Q1_aniL[a][sub_np], 0, 1)
            Q1_raw_4d = xp.asarray(q1_host)
        else:
            Q1_raw_4d = xp.empty((S, ni, nc, nL), dtype=q_dtype)
            for s_i, a in enumerate(atoms_g):
                q1_arr = Q1_aniL[a]
                if isinstance(q1_arr, np.ndarray):
                    q1_c = xp.asarray(q1_arr[sub_np], dtype=q_dtype)
                else:
                    q1_c = q1_arr[sub_xp]
                    if q1_c.dtype != q_dtype:
                        q1_c = q1_c.astype(q_dtype)
                Q1_raw_4d[s_i] = xp.moveaxis(q1_c, 0, 1)
        item_nbytes = int(Q1_raw_4d.nbytes)
        if item_nbytes <= _MAX_SPECIES_Q1_CACHE_BYTES:
            total_bytes = sum(
                (int(v[0].nbytes) + int(v[1].nbytes)) if isinstance(v, tuple)
                else int(v.nbytes)
                for v in cache.values())
            if total_bytes + item_nbytes > _MAX_SPECIES_Q1_CACHE_BYTES:
                cache.clear()
            cache[raw_key] = Q1_raw_4d

    return Q1_raw_4d * eikR_conj[:, None, None, None]


def truncated_coulomb(cell_cv,
                      bz,
                      omega: float = 0.11,
                      yukawa: bool = False) -> Callable[[PWDesc], np.ndarray]:
    """Fourier transform of truncated Coulomb.

    For the yukawa=False case, we have in real space:::

        erfc(ωr)
        --------.
           r

    In reciprocal space:::

        4π             _ _ 2     2
      ------(1 - exp(-(G+k) /(4 ω )))
       _ _ 2
      (G+k)

    (G+k=0 limit is pi/ω^2).
    """
    from gpaw.hybrids.wstc import WignerSeitzTruncatedCoulomb

    if yukawa:
        return lambda pw: 2 * pi / (pw.ekin_G + 0.5 * omega**2)

    if omega != 0.0:
        def f(pw):
            G2_G = pw.ekin_G * 2
            v_G = 4 * pi * (1 - np.exp(-G2_G / (4 * omega**2)))
            ok_G = G2_G > 1e-10
            v_G[ok_G] /= G2_G[ok_G]
            v_G[~ok_G] = pi / omega**2
            return v_G
        return f

    wstc = WignerSeitzTruncatedCoulomb(cell_cv, bz.size_c)
    return lambda pw: wstc.get_potential_new(pw)


def ibz2bz(ibzwfs: PWFDIBZWaveFunctions,
           setups: Setups,
           relpos_ac: np.ndarray,
           grid: UGDesc,
           plan,  # FFT-plan
           log: Logger | None = None,
           forces: bool = False,
           xp=None,
           cache: dict | None = None) -> tuple[list[Psit], int]:
    """Compute BZ from IBZ and distribute."""
    log = log or Logger(None, ibzwfs.comm)
    nocc_s = ibzwfs.highest_occupied_bands()
    nocc = int(np.max(nocc_s))

    nspins = ibzwfs.nspins
    ibz = ibzwfs.ibz
    log(ibz)
    log('Occupied bands:', nocc)

    log('Transforming wave functions from IBZ to BZ: ', end='')
    t1 = time()
    nbzk = len(ibz.bz)
    comm = ibzwfs.comm
    xp = getattr(ibzwfs, 'xp', np) if xp is None else xp
    if xp is not np and not GPU_AWARE_MPI and not isinstance(comm, CuPyMPI):
        comm = CuPyMPI(comm)
    symmetries = ibzwfs.ibz.symmetries

    if cache is not None:
        geom_sig = (
            relpos_ac.tobytes(),
            grid.cell_cv.tobytes(),
            tuple(id(s) for s in setups),
        )
        if cache.get('_geom_sig') != geom_sig:
            cache.clear()
            cache['_geom_sig'] = geom_sig

    route_key = None
    cached_route = None
    if cache is not None and nocc > 0:
        route_key = (
            'route', nbzk, nspins, comm.size,
            tuple((w.k, w.spin, tuple(np.round(w.psit_nX.desc.kpt_c, 12)))
                  for w in ibzwfs))
        entry = cache.get(route_key)
        if entry is not None and entry[0]() is ibzwfs:
            cached_route = (entry[1], entry[2])

    if cached_route is not None:
        rank_Ks, kpt_Kc = cached_route
    else:
        rank_Ks = np.zeros((nbzk, nspins), int)
        kpt_Kc = np.zeros((nbzk, 3))

    phase_cache = (
        cache.setdefault('t_phase', {}) if cache is not None else None)
    psit_KsnG = {}
    for wfs1 in ibzwfs:
        wfs = wfs1.collect_bands_and_domain(0, nocc)
        if wfs is None:
            continue
        for K, k in enumerate(ibz.bz2ibz_K):
            if k != wfs.k:
                continue
            if cached_route is None:
                rank_Ks[K, wfs.spin] = comm.rank
            s = ibz.s_K[K]
            U_cc = symmetries.rotation_scc[s]
            t_c = symmetries.translation_sc[s]
            complex_conjugate = ibz.time_reversal_K[K]
            assert isinstance(wfs, PWFDWaveFunctions)
            psit1_nG = wfs.psit_nX
            assert isinstance(psit1_nG, PWArray)
            psit2_nG = psit1_nG.transform(U_cc, complex_conjugate)
            if np.any(t_c != 0.0):
                pkey = (K, s, psit2_nG.desc.myshape[0], id(psit2_nG.xp))
                phase_xp = (phase_cache.get(pkey)
                            if phase_cache is not None else None)
                if phase_xp is None:
                    t_rot = np.linalg.solve(U_cc.T, t_c)
                    phase_G = np.exp(
                        2j * pi * (
                            (psit2_nG.desc.indices_cG.T + psit2_nG.desc.kpt_c)
                            @ t_rot))
                    phase_xp = psit2_nG.xp.asarray(phase_G)
                    if phase_cache is not None:
                        phase_cache[pkey] = phase_xp
                psit2_nG.data *= phase_xp
            if psit2_nG.xp is not xp:
                psit2_nG = psit2_nG.to_xp(xp)
            if cached_route is None:
                if wfs.spin == 0:
                    kpt_Kc[K] = psit2_nG.desc.kpt_c
                dk_c = psit2_nG.desc.kpt_c - ibz.bz.kpt_Kc[K]
                assert abs(dk_c - dk_c.round()).max() < 1e-8
            psit_KsnG[(K, wfs.spin)] = psit2_nG
    if cached_route is None:
        comm.sum(rank_Ks)
        comm.sum(kpt_Kc)
        if cache is not None and route_key is not None:
            cache[route_key] = (weakref.ref(ibzwfs), rank_Ks, kpt_Kc)
    t2 = time()
    log(f'{t2 - t1:.3f} seconds')

    nocc_total = nocc * nbzk
    blocksize = (nocc_total + comm.size - 1) // comm.size
    blocks = []
    for rank in range(comm.size):
        Ka, na = divmod(rank * blocksize, nocc)
        Kb, nb = divmod((rank + 1) * blocksize, nocc)
        for K in range(Ka, min(Kb, nbzk)):
            blocks.append((rank, K, (na, nocc)))
            na = 0
        if nb > na and Kb < nbzk:
            blocks.append((rank, Kb, (na, nb)))

    log('Distributing wave functions and iFFT-ing to real space: ', end='')
    t1 = time()
    requests = []
    for rank, KK, (na, nb) in blocks:
        if rank == comm.rank:
            continue
        for spin in range(nspins):
            psit_nG = psit_KsnG.get((KK, spin))
            if psit_nG is not None:
                tag = (KK * nspins + spin) % 32767
                requests.append(
                    comm.send(psit_nG.data[na:nb], rank,
                              block=False, tag=tag))

    occ_skn = ibzwfs.get_all_occs(broadcast=True)

    pw = ibzwfs._wfs_u[0].psit_nX.desc.new(comm=None)
    delta_key = ('delta_xp', id(xp), len(setups))
    delta_xp = cache.get(delta_key) if cache is not None else None
    if delta_xp is None:
        delta_xp = [
            (xp.asarray(np.ascontiguousarray(
                setup.Delta_iiL.transpose(1, 0, 2).reshape(
                    (setup.Delta_iiL.shape[0], -1)))),
             setup.Delta_iiL.shape[0], setup.Delta_iiL.shape[2])
            for setup in setups]
        if cache is not None:
            cache[delta_key] = delta_xp

    pt_cache = cache.setdefault('bz_pt', {}) if cache is not None else None
    mypsits = []
    for rank, K, (na, nb) in blocks:
        if rank != comm.rank:
            continue
        pt_aiG = None
        for spin in range(nspins):
            if rank_Ks[K, spin] == rank:
                psit_nG = psit_KsnG[(K, spin)][na:nb]
            else:
                psit_nG = pw.new(kpt=kpt_Kc[K]).empty(nb - na, xp=xp)
                tag = (K * nspins + spin) % 32767
                comm.receive(psit_nG.data, rank_Ks[K, spin],
                             tag=tag)
            if psit_nG.xp is not xp:
                psit_nG = psit_nG.to_xp(xp)
            if pt_aiG is None:
                if pt_cache is not None:
                    pt_key = (
                        K, tuple(np.round(psit_nG.desc.kpt_c, 12)),
                        float(psit_nG.desc.ecut), psit_nG.desc.dtype, id(xp))
                    pt_aiG = pt_cache.get(pt_key)
                    if pt_aiG is None:
                        pt_aiG = psit_nG.desc.atom_centered_functions(
                            [setup.pt_j for setup in setups],
                            relpos_ac, xp=xp)
                        pt_cache[pt_key] = pt_aiG
                else:
                    pt_aiG = psit_nG.desc.atom_centered_functions(
                        [setup.pt_j for setup in setups],
                        relpos_ac, xp=xp)
            P_ani = pt_aiG.integrate(psit_nG)
            psit_nR = psit_nG.ifft(grid=grid, plan=plan, periodic=False)
            Q_aniL = {
                a: (P_ani[a].conj() @ delta_xp[a][0]).reshape(
                    (P_ani[a].shape[0], delta_xp[a][1], delta_xp[a][2]))
                for a in range(len(setups))}
            k = ibz.bz2ibz_K[K]
            f_n = occ_skn[spin, k, na:nb]
            psit = Psit(psit_nR, P_ani, f_n, psit_nG.desc.kpt_c, Q_aniL, spin,
                        k_bz=K)
            if forces:
                psit.dP_anvi = pt_aiG.derivative(psit_nG)
            mypsits.append(psit)

    comm.waitall(requests)

    t2 = time()
    log(f'{t2 - t1:.3f} seconds')

    return mypsits, nocc


class PWHybridHamiltonian(PWHamiltonian):
    band_local = False

    def __init__(self,
                 grid: UGDesc,
                 pw: PWDesc,
                 xc,
                 setups: Setups,
                 relpos_ac,
                 log,
                 bz,
                 kpt_comm,
                 band_comm,
                 comm,
                 xp=np):
        super().__init__(grid, pw.dtype, xp=xp,
                         blocksize=(1 if xp is np else None))
        self.pw = pw
        self.exx_fraction = xc.exx_fraction
        self.xc = xc
        self.kpt_comm = kpt_comm
        self.band_comm = band_comm
        self.comm = comm
        self.log = log
        self.delta_aiiL = [setup.Delta_iiL for setup in setups]
        self.relpos_ac = relpos_ac
        self.setups = setups
        self.nbzk = len(bz)
        self.real = np.issubdtype(pw.dtype, np.floating)
        self.zaxpy = get_blas_funcs('axpy', dtype=complex)

        # Stuff for PAW core-core, core-valence and valence-valence correctios:
        self.exx_cc = sum(setup.ExxC for setup in setups) * self.exx_fraction
        self.VC_aii = [unpack_hermitian(setup.X_p * self.exx_fraction)
                       for setup in setups]
        self.delta_aiiL = [setup.Delta_iiL for setup in setups]
        self.VV_app = [setup.M_pp * self.exx_fraction for setup in setups]

        # Globally distributed wave functions:
        self.mypsits: list[Psit] = []

        # Cached potential for gamma-point calculation:
        self.coulomb = truncated_coulomb(
            grid.cell_cv, bz, xc.exx_omega, xc.exx_yukawa)

        self.nupdates = 0
        self.devc = np.nan
        self.devv = np.nan
        self.evv = np.nan
        self.dekin = np.nan

        self._batch_plan = None
        self._ghat_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ghat_tiled_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._ghat_cache_bytes = 0
        self._ghat_cache_maxbytes = 128 * 1024 * 1024
        self._serial_atom_layout = AtomArraysLayout(
            [setup.ni for setup in setups],
            AtomDistribution.from_number_of_atoms(len(setups), serial_comm),
            dtype=pw.dtype, xp=xp)
        self._ace_ops: dict[tuple[tuple[float, ...], int], tuple] = {}
        self._ace_keys: set[tuple[tuple[float, ...], int]] = set()
        self._ace_ibzwfs_ref: weakref.ref | None = None
        self._ace_has_occs = False
        self._ace_enabled = True
        self._ace_snapshot_bytes = 0
        self._ace_snapshot_maxbytes = 32 * 1024 * 1024
        self._lg_data: dict[
            tuple[float, ...], tuple[dict[int, int], list]] = {}
        self._pw_sym_cache: dict[tuple, tuple] = {}
        self._coulomb_xp_cache: dict[tuple, object] = {}
        self._pw_indices_cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._pw_indices_cache_bytes = 0
        self._pw_indices_cache_maxbytes = 64 * 1024 * 1024
        self._species_paw_cache: dict[tuple, list] = {}
        self._ibz2bz_cache: dict = {}

    def _ensure_xp(self, xp) -> None:
        if xp is not np and not GPU_AWARE_MPI:
            if not isinstance(self.comm, CuPyMPI):
                self.comm = CuPyMPI(self.comm)
            if not isinstance(self.kpt_comm, CuPyMPI):
                self.kpt_comm = CuPyMPI(self.kpt_comm)
            if not isinstance(self.band_comm, CuPyMPI):
                self.band_comm = CuPyMPI(self.band_comm)
        if xp is self._xp:
            return
        self._xp = xp
        self._plan = None
        self._batch_plan = None
        self._ghat_cache.clear()
        self._ghat_tiled_cache.clear()
        self._ghat_cache_bytes = 0
        self._ace_ops.clear()
        self._ace_snapshot_bytes = 0
        self._pw_sym_cache.clear()
        self._coulomb_xp_cache.clear()
        self._pw_indices_cache.clear()
        self._pw_indices_cache_bytes = 0
        self._species_paw_cache.clear()
        self._ibz2bz_cache.clear()
        self._serial_atom_layout = AtomArraysLayout(
            [setup.ni for setup in self.setups],
            AtomDistribution.from_number_of_atoms(
                len(self.setups), serial_comm),
            dtype=self.pw.dtype, xp=xp)
        if xp is np:
            self.blocksize = 1
        else:
            bytes_per_grid = max(
                1,
                int(np.prod(self.grid.size_c)) *
                np.dtype(self.pw.dtype).itemsize)
            gpu_fft_budget = min(
                1024 * 1024**2,
                max(256 * 1024**2, _gpu_free_vram_bytes(xp) // 16))
            self.blocksize = max(1, min(16, gpu_fft_budget // bytes_per_grid))

    def _get_batch_plan(self):
        if self._batch_plan is None:
            s0, s1, s2 = (int(n) for n in self.grid_local.size_c)
            q_n2 = (s2 // 2 + 1) if self.real else s2
            bytes_per_grid_q = max(1, s0 * s1 * q_n2 * 16)
            if self._xp is np:
                fft_budget = 32 * 1024**2
            else:
                fft_budget = min(
                    64 * 1024**2,
                    max(16 * 1024**2, _gpu_free_vram_bytes(self._xp) // 16))
            batch_b = max(1, min(64, fft_budget // bytes_per_grid_q))
            if batch_b == 1:
                self._batch_plan = self.plan
            else:
                self._batch_plan = self.grid_local.fft_plans(
                    xp=self._xp, blocksize=batch_b)
        return self._batch_plan

    def _get_coulomb_xp(self, pw: PWDesc):
        if self._xp is np:
            return self.coulomb(pw)
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype)
        v_xp = self._coulomb_xp_cache.get(key)
        if v_xp is None:
            v_xp = self._xp.asarray(self.coulomb(pw))
            if len(self._coulomb_xp_cache) > 256:
                self._coulomb_xp_cache.clear()
            self._coulomb_xp_cache[key] = v_xp
        return v_xp

    def _get_pw_indices(self, pw: PWDesc, grid_shape: tuple[int, ...], xp):
        dev_id = (int(xp.cuda.Device().id)
                  if (xp is not np and not cupy_is_fake
                      and hasattr(xp, 'cuda')) else 0)
        key = (
            np.asarray(pw.kpt_c, dtype=np.float64).tobytes(),
            np.asarray(pw.cell_cv, dtype=np.float64).tobytes(),
            float(pw.ecut),
            tuple(int(n) for n in grid_shape),
            pw.dtype,
            int(pw.comm.rank),
            int(pw.comm.size),
            xp is np,
            id(xp),
            dev_id,
        )
        cached = self._pw_indices_cache.get(key)
        if cached is not None:
            self._pw_indices_cache.move_to_end(key)
            return cached[0], cached[1]
        Q_G = pw.indices(grid_shape, gpu=(xp is not np))
        if xp is not np and not cupy_is_fake:
            Q_G_i32 = xp.ascontiguousarray(Q_G, dtype=np.int32)
        else:
            Q_G_i32 = None
        entry_bytes = int(getattr(Q_G, 'nbytes', 0)) + (
            int(getattr(Q_G_i32, 'nbytes', 0)) if Q_G_i32 is not None else 0)
        if entry_bytes <= self._pw_indices_cache_maxbytes:
            while (self._pw_indices_cache
                   and (self._pw_indices_cache_bytes + entry_bytes
                        > self._pw_indices_cache_maxbytes
                        or len(self._pw_indices_cache) >= 256)):
                _old_k, old_v = self._pw_indices_cache.popitem(last=False)
                self._pw_indices_cache_bytes -= old_v[2]
            self._pw_indices_cache[key] = (Q_G, Q_G_i32, entry_bytes)
            self._pw_indices_cache_bytes += entry_bytes
        return Q_G, Q_G_i32

    def _get_ghat(self, pw: PWDesc):
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype)
        cached = self._ghat_cache.get(key)
        if cached is not None:
            self._ghat_cache.move_to_end(key)
            return cached
        cached = self._ghat_tiled_cache.get(key)
        if cached is not None:
            self._ghat_tiled_cache.move_to_end(key)
            return cached
        ghat_aLG = self.setups.create_compensation_charges(
            pw, self.relpos_ac, xp=self._xp)
        ghat_aLG._lazy_init()
        nG = pw.myshape[0]
        nI = ghat_aLG._lfc.nI
        itemsize = np.dtype(float if self.real else complex).itemsize
        entry_bytes = int(nG) * int(nI) * itemsize
        if entry_bytes <= self._ghat_cache_maxbytes:
            ghat_GA = ghat_aLG._lfc.expand(cc=not self.real)
            entry_bytes = int(ghat_GA.nbytes)
            cached = (ghat_aLG, ghat_GA)
            if entry_bytes <= self._ghat_cache_maxbytes:
                self._ghat_cache[key] = cached
                self._ghat_cache_bytes += entry_bytes
                while (self._ghat_cache and
                       self._ghat_cache_bytes > self._ghat_cache_maxbytes):
                    _, (_, old_GA) = self._ghat_cache.popitem(last=False)
                    self._ghat_cache_bytes = max(
                        0, self._ghat_cache_bytes - int(old_GA.nbytes))
                return cached
        tile_bytes = 32 * 1024 * 1024
        row_bytes = max(1, int(nI) * itemsize * (2 if self.real else 1))
        ghat_aLG._lfc.blocksize = max(1, tile_bytes // row_bytes)
        cached = (ghat_aLG, None)
        self._ghat_tiled_cache[key] = cached
        while len(self._ghat_tiled_cache) > 16:
            self._ghat_tiled_cache.popitem(last=False)
        return cached

    def _get_pw_sym_map(self, pw: PWDesc, s_idx: int, U_cc: np.ndarray,
                        t_c: np.ndarray, complex_conjugate: bool, xp):
        key = (tuple(np.round(pw.kpt_c, 12)), float(pw.ecut), pw.dtype,
               s_idx, complex_conjugate)
        cached = self._pw_sym_cache.get(key)
        if cached is None:
            cached = _compute_pw_sym_map(pw, U_cc, t_c, complex_conjugate, xp)
            self._pw_sym_cache[key] = cached
        return cached

    def _is_littlegroup_subspace_closed(self,
                                        pw: PWDesc,
                                        psit_all_data,
                                        stab_ops: list,
                                        xp) -> bool:
        if len(stab_ops) <= 1 or psit_all_data.shape[0] == 0:
            return True
        is_real = np.issubdtype(pw.dtype, np.floating)
        if is_real:
            p_f = psit_all_data.view(float)
            M_pw = 2.0 * (p_f @ p_f.T) - p_f[:, :1] @ p_f[:, :1].T
            M_diag_np = np.asarray(as_np(xp.diag(M_pw)), dtype=float)
        else:
            M_pw = psit_all_data.conj() @ psit_all_data.T
            M_diag_np = np.real(as_np(xp.diag(M_pw)))
        try:
            M_pw_inv = xp.linalg.inv(M_pw)
        except Exception:
            return False
        if not bool(as_np(xp.isfinite(M_pw_inv).all())):
            return False
        M_diag_safe = np.maximum(M_diag_np, 1e-12)
        eye3 = np.eye(3, dtype=int)
        for s_idx, U_cc, t_c, complex_conjugate in stab_ops:
            if ((U_cc == eye3).all() and not complex_conjugate and
                    not np.any(t_c != 0.0)):
                continue
            G1_G2_xp, outside_xp, phase_G_xp = self._get_pw_sym_map(
                pw, s_idx, U_cc, t_c, complex_conjugate, xp)
            psit_rot = _apply_pw_sym_array(
                psit_all_data, G1_G2_xp, outside_xp, phase_G_xp,
                is_real, complex_conjugate)
            if is_real:
                pr_f = psit_rot.view(float)
                O_mn = 2.0 * (pr_f @ p_f.T) - pr_f[:, :1] @ p_f[:, :1].T
                proj_norm2 = as_np(((O_mn @ M_pw_inv) * O_mn).sum(axis=1))
            else:
                O_mn = psit_rot.conj() @ psit_all_data.T
                proj_norm2 = np.real(
                    as_np(((O_mn @ M_pw_inv) * O_mn.conj()).sum(axis=1)))
            if (not np.all(np.isfinite(proj_norm2)) or
                    float(np.max(
                        np.abs(M_diag_np - proj_norm2) / M_diag_safe))
                    > 1e-3):
                return False
        return True

    def _symmetrize_W_littlegroup(self,
                                  pw: PWDesc,
                                  psit_all_data,
                                  W_all_data,
                                  stab_ops: list,
                                  xp):
        """Symmetrize W = V_x |psit> over the little-group stabilizer."""
        if len(stab_ops) <= 1 or psit_all_data.shape[0] == 0:
            return W_all_data
        is_real = np.issubdtype(pw.dtype, np.floating)
        if is_real:
            p_f = psit_all_data.view(float)
            M_pw = 2.0 * (p_f @ p_f.T) - p_f[:, :1] @ p_f[:, :1].T
            M_diag_np = np.asarray(as_np(xp.diag(M_pw)), dtype=float)
        else:
            M_pw = psit_all_data.conj() @ psit_all_data.T
            M_diag_np = np.real(as_np(xp.diag(M_pw)))
        try:
            M_pw_inv = xp.linalg.inv(M_pw)
        except Exception:
            return W_all_data
        if not bool(as_np(xp.isfinite(M_pw_inv).all())):
            return W_all_data
        M_pw_inv_conj = M_pw_inv if is_real else M_pw_inv.conj()
        M_diag_safe = np.maximum(M_diag_np, 1e-12)

        W_acc = xp.zeros_like(W_all_data)
        eye3 = np.eye(3, dtype=int)
        for s_idx, U_cc, t_c, complex_conjugate in stab_ops:
            if ((U_cc == eye3).all() and not complex_conjugate and
                    not np.any(t_c != 0.0)):
                W_acc += W_all_data
                continue
            G1_G2_xp, outside_xp, phase_G_xp = self._get_pw_sym_map(
                pw, s_idx, U_cc, t_c, complex_conjugate, xp)
            psit_rot = _apply_pw_sym_array(
                psit_all_data, G1_G2_xp, outside_xp, phase_G_xp,
                is_real, complex_conjugate)
            W_rot = _apply_pw_sym_array(
                W_all_data, G1_G2_xp, outside_xp, phase_G_xp,
                is_real, complex_conjugate)
            if is_real:
                pr_f = psit_rot.view(float)
                O_mn = 2.0 * (pr_f @ p_f.T) - pr_f[:, :1] @ p_f[:, :1].T
                C_eff = M_pw_inv @ O_mn
                proj_norm2 = as_np(((O_mn @ M_pw_inv) * O_mn).sum(axis=1))
            else:
                O_mn = psit_rot.conj() @ psit_all_data.T
                C_eff = (M_pw_inv_conj @ O_mn
                         if complex_conjugate else M_pw_inv @ O_mn)
                proj_norm2 = np.real(
                    as_np(((O_mn @ M_pw_inv) * O_mn.conj()).sum(axis=1)))
            if (not bool(as_np(xp.isfinite(C_eff).all())) or
                    not np.all(np.isfinite(proj_norm2)) or
                    float(np.max(
                        np.abs(M_diag_np - proj_norm2) / M_diag_safe))
                    > 1e-3):
                return W_all_data
            if is_real:
                _xp_mmm(xp, 1.0, xp.ascontiguousarray(C_eff.T), 'N',
                        W_rot.view(float), 'N', 1.0, W_acc.view(float))
            else:
                _xp_mmm(xp, 1.0, xp.ascontiguousarray(C_eff.T), 'N',
                        W_rot, 'N', 1.0, W_acc)
        W_acc *= (1.0 / len(stab_ops))
        return W_acc

    def update_wave_functions(self,
                              ibzwfs: PWFDIBZWaveFunctions,
                              forces=False) -> None:
        """Compute BZ from IBZ and distribute over the entire world!"""
        self._ensure_xp(getattr(ibzwfs, 'xp', np))
        self.mypsits, _ = ibz2bz(
            ibzwfs, self.setups, self.relpos_ac, self.grid_local,
            self._get_batch_plan(),
            self.log if self.nupdates == 0 else None, forces,
            xp=self._xp, cache=self._ibz2bz_cache)
        self._lg_data = build_little_group_data(ibzwfs.ibz)
        self._ace_ops.clear()
        self._ace_snapshot_bytes = 0
        self._ace_keys.clear()
        self._ace_ibzwfs_ref = None
        self._ace_enabled = not forces
        self._ace_has_occs = bool(ibzwfs.has_occs)
        if self._ace_has_occs and not forces:
            self._ace_ibzwfs_ref = weakref.ref(ibzwfs)
            for wfs in ibzwfs:
                kkey = tuple(np.round(wfs.psit_nX.desc.kpt_c, 12))
                self._ace_keys.add((kkey, wfs.spin))
        self.devc = 0.0
        self.devv = 0.0
        self.evv = 0.0
        self.dekin = 0.0
        self.nupdates += 1

    def hybrid_energy_contributions(self) -> tuple[float, float, float, float]:
        devc = self.comm.sum_scalar(self.devc)
        devv = self.comm.sum_scalar(self.devv)
        dekin = -devc - 2 * devv
        energies = (self.exx_cc,
                    devc,
                    devv + self.evv,
                    dekin + self.dekin)
        self.devc = np.nan
        self.devv = np.nan
        self.evv = np.nan
        self.dekin = np.nan
        return energies

    def move(self, relpos_av: np.ndarray) -> None:
        self.relpos_ac = relpos_av
        self._ghat_cache.clear()
        self._ghat_tiled_cache.clear()
        self._ghat_cache_bytes = 0
        self._ace_ops.clear()
        self._ace_snapshot_bytes = 0
        self._ace_keys.clear()
        self._ace_ibzwfs_ref = None
        self._ibz2bz_cache.clear()

    @staticmethod
    def _unpack_gathered_bands(all_arr, counts, total_c: int, my_nG: int,
                               dtype, xp):
        if total_c == 0:
            return xp.empty((0, my_nG), dtype=dtype)
        out = xp.empty((total_c, my_nG), dtype=dtype)
        pos = 0
        for r, c in enumerate(counts):
            if c > 0:
                out[pos:pos + c] = all_arr[r, :c]
                pos += c
        return out

    def _gather_band_single(self, psit_nG: PWArray, n_ace: int) -> PWArray:
        bcomm = psit_nG.comm
        if bcomm.size == 1:
            return psit_nG
        xp = psit_nG.xp
        dims0 = psit_nG.dims[0]
        mydims0 = (dims0 + bcomm.size - 1) // bcomm.size
        counts = []
        for r in range(bcomm.size):
            d1 = min(r * mydims0, dims0)
            d2 = min((r + 1) * mydims0, dims0)
            counts.append(max(0, min(d2, n_ace) - d1))
        max_c = max(counts)
        my_c = counts[bcomm.rank]
        my_nG = psit_nG.myshape[0]
        s_psi = xp.zeros((max_c, my_nG), dtype=psit_nG.data.dtype)
        if my_c > 0:
            s_psi[:my_c] = psit_nG.data[:my_c]
        all_psi = xp.empty((bcomm.size, max_c, my_nG),
                           dtype=psit_nG.data.dtype)
        bcomm.all_gather(s_psi, all_psi)
        psi_data = self._unpack_gathered_bands(
            all_psi, counts, sum(counts), my_nG, psit_nG.data.dtype, xp)
        return psit_nG.desc.from_data(psi_data)

    def _gather_band_pair(self, psit_nG: PWArray, W_nG: PWArray, n_ace: int):
        bcomm = psit_nG.comm
        if bcomm.size == 1:
            return psit_nG, W_nG
        xp = psit_nG.xp
        dims0 = psit_nG.dims[0]
        mydims0 = (dims0 + bcomm.size - 1) // bcomm.size
        counts = []
        for r in range(bcomm.size):
            d1 = min(r * mydims0, dims0)
            d2 = min((r + 1) * mydims0, dims0)
            counts.append(max(0, min(d2, n_ace) - d1))
        max_c = max(counts)
        my_c = counts[bcomm.rank]
        my_nG = psit_nG.myshape[0]
        s_psi = xp.zeros((max_c, my_nG), dtype=psit_nG.data.dtype)
        s_W = xp.zeros((max_c, my_nG), dtype=W_nG.data.dtype)
        if my_c > 0:
            s_psi[:my_c] = psit_nG.data[:my_c]
            s_W[:my_c] = W_nG.data[:my_c]
        all_psi = xp.empty((bcomm.size, max_c, my_nG),
                           dtype=psit_nG.data.dtype)
        all_W = xp.empty((bcomm.size, max_c, my_nG),
                         dtype=W_nG.data.dtype)
        bcomm.all_gather(s_psi, all_psi)
        bcomm.all_gather(s_W, all_W)
        total_c = sum(counts)
        psi_data = self._unpack_gathered_bands(
            all_psi, counts, total_c, my_nG, psit_nG.data.dtype, xp)
        W_data = self._unpack_gathered_bands(
            all_W, counts, total_c, my_nG, W_nG.data.dtype, xp)
        return psit_nG.desc.from_data(psi_data), W_nG.desc.from_data(W_data)

    def _build_ace_op(self,
                      psit_nG: PWArray,
                      W_nG: PWArray,
                      n_ace: int,
                      D_aii,
                      gathered_pair: tuple[PWArray, PWArray] | None = None,
                      nspins: int = 2) -> tuple:
        """Build ACE operator from exact V_EXX |psit> via Hermitian eigh."""
        xp = psit_nG.xp
        domain_comm = psit_nG.desc.comm
        if gathered_pair is not None:
            psit_ace, W_ace = gathered_pair
        else:
            psit_ace, W_ace = self._gather_band_pair(psit_nG, W_nG, n_ace)

        M_mm = psit_ace.matrix_elements(W_ace, cc=False, domain_sum=True)
        M = 0.5 * (M_mm.data + M_mm.data.T.conj())
        real_dtype = np.empty(0, dtype=M.dtype).real.dtype
        if domain_comm.rank == 0:
            evals, Q = xp.linalg.eigh(M)
        else:
            evals = xp.empty(n_ace, dtype=real_dtype)
            Q = xp.empty((n_ace, n_ace), dtype=M.dtype)
        if domain_comm.size > 1:
            domain_comm.broadcast(evals, 0)
            domain_comm.broadcast(Q, 0)

        evals_np = as_np(evals)
        max_abs = float(np.max(np.abs(evals_np))) if evals_np.size else 0.0
        tol = max(1e-12 * max_abs, 1e-14)
        keep_np = np.abs(evals_np) > tol
        if not bool(np.any(keep_np)):
            U_kG = psit_ace.desc.empty(0, xp=xp)
            sign_k = xp.empty(0, dtype=np.float64)
        else:
            evals_k_np = evals_np[keep_np]
            Q_k = Q if bool(np.all(keep_np)) else Q[:, xp.asarray(keep_np)]
            sign_k = xp.asarray(np.sign(evals_k_np), dtype=np.float64)
            inv_sqrt = xp.asarray(
                1.0 / np.sqrt(np.abs(evals_k_np)), dtype=Q_k.dtype)
            C_nk = xp.ascontiguousarray(Q_k * inv_sqrt[None, :])
            is_real = np.issubdtype(psit_nG.desc.dtype, np.floating)
            U_kG = psit_ace.desc.empty(len(sign_k), xp=xp)
            if U_kG.myshape[0] > 0:
                if is_real:
                    _xp_mmm(xp, 1.0, xp.ascontiguousarray(C_nk.T), 'N',
                            W_ace.data.view(float), 'N',
                            0.0, U_kG.data.view(float))
                else:
                    _xp_mmm(xp, 1.0, xp.ascontiguousarray(C_nk.T), 'N',
                            W_ace.data, 'N', 0.0, U_kG.data)

        D_spin_data = D_aii.data if isinstance(D_aii, AtomArrays) else D_aii
        snap_bytes = int(getattr(D_spin_data, 'nbytes', 0))
        if (xp is not np and not isinstance(D_spin_data, np.ndarray)
                and self._ace_snapshot_bytes + snap_bytes
                <= self._ace_snapshot_maxbytes):
            d_ref = D_spin_data.copy()
            d_ref_on_dev = True
            self._ace_snapshot_bytes += snap_bytes
        else:
            d_ref = as_np(D_spin_data).copy()
            d_ref_on_dev = False
        meta = (float(psit_nG.desc.ecut), psit_nG.desc.dtype,
                psit_nG.desc.comm.size, int(nspins), d_ref, d_ref_on_dev)
        return (U_kG, sign_k, meta)

    @staticmethod
    def _ace_density_matches(d_cur, nspins: int,
                             d_ref, d_ref_on_dev: bool, xp) -> bool:
        if d_cur.shape != d_ref.shape:
            return False
        if d_cur.size == 0:
            return True
        scale = 0.5 if nspins == 1 else 1.0
        raw_tol = 1e-13 / scale
        if (d_ref_on_dev and xp is not np
                and not isinstance(d_cur, np.ndarray)):
            max_diff = float(xp.max(xp.abs(d_cur - d_ref)))
            if np.isfinite(max_diff):
                if max_diff <= 0.5 * raw_tol:
                    return True
                if max_diff > 2.0 * raw_tol:
                    return False
            cur_np = as_np(d_cur)
            ref_np = as_np(d_ref)
        else:
            cur_np = as_np(d_cur)
            ref_np = as_np(d_ref) if d_ref_on_dev else d_ref
        if scale != 1.0:
            return bool(np.allclose(
                cur_np * scale, ref_np * scale, atol=1e-13, rtol=0.0))
        return bool(np.allclose(cur_np, ref_np, atol=1e-13, rtol=0.0))

    def _apply_ace(self,
                   ace_op: tuple,
                   psit2_nG: PWArray,
                   Htpsit2_nG: PWArray) -> None:
        U_kG, sign_k, _ = ace_op
        if len(sign_k) == 0 or psit2_nG.mydims[0] == 0:
            return
        xp = psit2_nG.xp
        phi_local = psit2_nG.desc.from_data(psit2_nG.data)
        X_km = U_kG.matrix_elements(phi_local, cc=False, domain_sum=True)
        X_km.data *= sign_k[:, None]
        X_mk = xp.ascontiguousarray(X_km.data.T)
        if U_kG.myshape[0] == 0:
            return
        is_real = np.issubdtype(psit2_nG.desc.dtype, np.floating)
        if is_real:
            _xp_mmm(xp, 1.0, X_mk, 'N', U_kG.data.view(float), 'N',
                    1.0, Htpsit2_nG.data.view(float))
        else:
            _xp_mmm(xp, 1.0, X_mk, 'N', U_kG.data, 'N',
                    1.0, Htpsit2_nG.data)

    def apply_orbital_dependent(self,
                                ibzwfs: IBZWaveFunctions,
                                D_asii: AtomArrays,
                                psit2_nG: XArray,
                                spin: int,
                                Htpsit2_nG: XArray | None = None,
                                calculate_energy: bool = False,
                                F_av: np.ndarray | None = None) -> None:
        from gpaw.hybrids.paw import pawexxvv

        assert isinstance(psit2_nG, PWArray)
        assert Htpsit2_nG is None or isinstance(Htpsit2_nG, PWArray)
        assert isinstance(ibzwfs, PWFDIBZWaveFunctions)
        self._ensure_xp(psit2_nG.xp)
        xp = self._xp

        if D_asii.layout.atomdist.comm.size != ibzwfs.atomdist.comm.size:
            D_asii = D_asii.redist(
                ibzwfs.atomdist, serial_comm, ibzwfs.kpt_band_comm)

        D_spin = D_asii[:, spin]
        kkey = tuple(np.round(psit2_nG.desc.kpt_c, 12))
        ace_key = (kkey, spin)
        ace_op = self._ace_ops.get(ace_key)
        ace_active = (
            self._ace_enabled and
            self._ace_has_occs and
            'update_wave_functions' not in self.__dict__ and
            self._ace_ibzwfs_ref is not None and
            self._ace_ibzwfs_ref() is ibzwfs)

        # Early collective ACE hit check before assembling per-atom PAW
        # exact-exchange blocks (skipped entirely on ACE hits):
        if not calculate_energy and F_av is None and Htpsit2_nG is not None:
            can_use_ace = (
                ace_active and
                ace_op is not None and
                psit2_nG.desc.ecut == ace_op[2][0] and
                psit2_nG.desc.dtype == ace_op[2][1] and
                psit2_nG.desc.comm.size == ace_op[2][2] and
                ibzwfs.nspins == ace_op[2][3] and
                self._ace_density_matches(
                    D_spin.data, ibzwfs.nspins,
                    ace_op[2][4], ace_op[2][5], xp))
            if self.comm.size > 1:
                can_use_ace = bool(self.comm.min_scalar(int(can_use_ace)))
            if can_use_ace:
                assert ace_op is not None
                self._apply_ace(ace_op, psit2_nG, Htpsit2_nG)
                return

        if F_av is not None:
            F1_av = np.zeros_like(F_av)
        else:
            F1_av = None

        # Find projectors and k-point weight for psit2_nG:
        for u, wfs in enumerate(ibzwfs):
            if wfs.spin != spin:
                continue
            if np.allclose(wfs.psit_nX.desc.kpt_c, psit2_nG.desc.kpt_c):
                pt_aiG = wfs.pt_aiX
                assert isinstance(pt_aiG, PWAtomCenteredFunctions)
                kweight = wfs.weight
                break
        else:  # no break
            assert False, f'k-point not found: {psit2_nG.desc.kpt_c}'

        D_aii = D_spin.copy()
        if ibzwfs.nspins == 1:
            D_aii.data *= 0.5

        # PAW-corrections:
        V_aii = D_aii.new()
        for a, D_ii in D_aii.items():
            D_ii_cpu = as_np(D_ii)
            VV_ii = pawexxvv(self.VV_app[a], D_ii_cpu)
            VC_ii = self.VC_aii[a]
            V_ii = -VC_ii - 2 * VV_ii
            V_aii[a] = xp.asarray(V_ii)
            if not calculate_energy:
                continue
            if wfs.k > 0 or self.band_comm.rank > 0:
                # Doesn't depend on k
                continue
            if wfs.weight == 0.0:
                # zero-padding
                continue
            ec = float((D_ii_cpu * VC_ii).sum())
            ev = float((D_ii_cpu * VV_ii).sum())
            self.devv -= ev * ibzwfs.spin_degeneracy
            self.devc -= ec * ibzwfs.spin_degeneracy

        should_build_ace = (
            F1_av is None and
            Htpsit2_nG is not None and
            ace_op is None and
            ace_active and
            ace_key in self._ace_keys and
            psit2_nG.dims == wfs.psit_nX.dims and
            psit2_nG.desc.comm.size == wfs.psit_nX.desc.comm.size)

        lg_entry = self._lg_data.get(kkey)
        use_lg = (
            F1_av is None and
            lg_entry is not None and
            'update_wave_functions' not in self.__dict__ and
            psit2_nG.dims == wfs.psit_nX.dims and
            (should_build_ace or
             (calculate_energy and Htpsit2_nG is None)))
        if use_lg and len(lg_entry[1]) > 1:
            xp = self._xp
            stab_ops = lg_entry[1]
            psit_check = self._gather_band_single(psit2_nG, psit2_nG.dims[0])
            domain_comm = psit2_nG.desc.comm
            if domain_comm.size == 1:
                ok = self._is_littlegroup_subspace_closed(
                    psit_check.desc, psit_check.data, stab_ops, xp)
            else:
                psit_full = psit_check.gather()
                if domain_comm.rank == 0:
                    assert psit_full is not None
                    ok = self._is_littlegroup_subspace_closed(
                        psit_full.desc, psit_full.data, stab_ops, xp)
                else:
                    ok = False
                flag = np.array([1 if ok else 0], dtype=int)
                domain_comm.broadcast(flag, 0)
                ok = bool(flag[0])
            if not ok:
                use_lg = False

        n_my = psit2_nG.mydims[0]
        if len(wfs.myocc_n) == n_my:
            f_n = wfs.myocc_n
        elif len(wfs.occ_n) == n_my:
            f_n = wfs.occ_n
        else:
            f_n = np.zeros(n_my, dtype=np.float64)
            n_copy = min(n_my, len(wfs.myocc_n))
            f_n[:n_copy] = wfs.myocc_n[:n_copy]

        evv, ace_payload = self._apply1(
            spin, D_aii, pt_aiG,
            psit2_nG, Htpsit2_nG,
            kweight, f_n, V_aii,
            calculate_energy, F1_av,
            return_exx=should_build_ace,
            use_little_group=use_lg)

        if should_build_ace and ace_payload is not None:
            W_nG, gathered_pair = ace_payload
            old_ace = self._ace_ops.get(ace_key)
            if old_ace is not None and old_ace[2][5]:
                self._ace_snapshot_bytes = max(
                    0, self._ace_snapshot_bytes - int(old_ace[2][4].nbytes))
            self._ace_ops[ace_key] = self._build_ace_op(
                psit2_nG, W_nG, psit2_nG.dims[0], D_spin.data,
                gathered_pair=gathered_pair, nspins=ibzwfs.nspins)

        evv *= 0.5 * ibzwfs.spin_degeneracy
        if calculate_energy:
            self.evv += evv
            self.dekin -= 2 * evv

        if F1_av is not None:
            assert F_av is not None
            F_av += ibzwfs.spin_degeneracy * F1_av

    def force_contribution(self,
                           ibzwfs: PWFDIBZWaveFunctions,
                           D_asii: AtomArrays) -> np.ndarray:
        from gpaw.hybrids.paw import pawexxvv

        self.update_wave_functions(ibzwfs, forces=True)

        F_av = np.zeros((len(D_asii), 3))
        spin_degeneracy = 2 // D_asii.dims[0]

        V_asii = D_asii.new()
        for a, D_sii in D_asii.items():
            for spin, D_ii in enumerate(D_sii):
                if spin_degeneracy == 2:
                    D_ii = 0.5 * D_ii
                VV_ii = pawexxvv(self.VV_app[a], as_np(D_ii))
                VC_ii = self.VC_aii[a]
                V_ii = -VC_ii - 2 * VV_ii
                V_asii[a][spin] = self._xp.asarray(V_ii)

        V_asii = V_asii.gather(broadcast=True)
        for a, V_sii in V_asii.items():
            V_sii_cpu = as_np(V_sii)
            for psit in self.mypsits:
                dP_anvi = psit.dP_anvi
                assert dP_anvi is not None
                force_v = np.einsum(
                    'ni, nvi, n -> v',
                    as_np(psit.P_ani[a]) @ V_sii_cpu[psit.spin],
                    as_np(dP_anvi[a]).conj(),
                    psit.f_n).real
                F_av[a] += 2 * spin_degeneracy / self.nbzk * force_v

        for wfs in ibzwfs.zero_padded_iter():
            self.apply_orbital_dependent(
                ibzwfs, D_asii, wfs.psit_nX, wfs.spin,
                calculate_energy=False, F_av=F_av)

        self.comm.sum(F_av)
        return D_asii.layout.xp.asarray(F_av)

    def _apply1(self,
                spin: int,
                D_aii,
                pt_aiG: PWAtomCenteredFunctions,
                psit_nG: PWArray,
                Htpsit_nG: PWArray | None,
                kweight: float,
                f_n: np.ndarray,
                V_aii,
                calculate_energy: bool,
                F1_av=None,
                return_exx: bool = False,
                use_little_group: bool = False):
        comm = self.comm
        band_comm = self.band_comm
        domain_comm = psit_nG.desc.comm
        xp = psit_nG.xp

        P_ani = pt_aiG.integrate(psit_nG)

        V0_ani = P_ani.new()

        for a, D_ii in D_aii.items():
            V0_ani[a] = P_ani[a] @ V_aii[a]

        W_out_nG = None
        e = 0.0
        need_f2 = calculate_energy or F1_av is not None
        for krank in range(self.kpt_comm.size):
            for brank in range(band_comm.size):
                rank = (brank + krank * band_comm.size) * domain_comm.size
                if comm.size == 1:
                    psit2_nG = psit_nG[:]
                    P2_ani = AtomArrays(P_ani.layout,
                                        dims=(len(P_ani.data),),
                                        data=P_ani.data)
                    n_loc = len(psit2_nG)
                    if need_f2:
                        f2_n = np.zeros(n_loc, dtype=np.float64)
                        nc = min(n_loc, len(f_n))
                        f2_n[:nc] = f_n[:nc]
                    else:
                        f2_n = np.empty(0, dtype=np.float64)
                    s = spin
                    w = kweight
                    use_lg = use_little_group
                else:
                    meta = np.empty(8, dtype=np.float64)
                    psit2_nG = None
                    P2_ani = None
                    if krank == self.kpt_comm.rank and brank == band_comm.rank:
                        psit_g = psit_nG.gather()
                        P_g = P_ani.gather()
                        if psit_g is not None:
                            psit2_nG = psit_g[:]
                            P2_ani = AtomArrays(
                                P_g.layout,
                                dims=(len(P_g.data),),
                                data=xp.ascontiguousarray(P_g.data))
                            kpt_c = psit2_nG.desc.kpt_c
                            meta[0] = float(len(psit2_nG))
                            meta[1:4] = kpt_c
                            meta[4] = float(spin)
                            meta[5] = float(kweight)
                            meta[6] = float(psit2_nG.desc.ecut)
                            meta[7] = 1.0 if use_little_group else 0.0
                    comm.broadcast(meta, rank)
                    n_loc = int(round(meta[0]))
                    kpt_c = meta[1:4]
                    s = int(round(meta[4]))
                    w = float(meta[5])
                    ecut = float(meta[6])
                    use_lg = bool(meta[7] > 0.5)
                    if comm.rank != rank:
                        pw_b = psit_nG.desc.new(
                            ecut=ecut, kpt=kpt_c, comm=serial_comm)
                        psit2_nG = pw_b.empty(n_loc, xp=xp)
                        P2_ani = self._serial_atom_layout.empty(n_loc)
                        f2_n = (np.empty(n_loc, dtype=np.float64)
                                if need_f2 else np.empty(0, dtype=np.float64))
                    else:
                        if need_f2:
                            f2_n = np.zeros(n_loc, dtype=np.float64)
                            nc = min(n_loc, len(f_n))
                            f2_n[:nc] = np.asarray(f_n[:nc], dtype=np.float64)
                        else:
                            f2_n = np.empty(0, dtype=np.float64)
                    assert psit2_nG is not None and P2_ani is not None
                    if n_loc > 0:
                        comm.broadcast(psit2_nG.data, rank)
                        comm.broadcast(P2_ani.data, rank)
                        if need_f2:
                            comm.broadcast(f2_n, rank)

                orbit_weights = None
                if use_lg:
                    kkey = tuple(np.round(psit2_nG.desc.kpt_c, 12))
                    lg_entry = self._lg_data.get(kkey)
                    if lg_entry is not None:
                        orbit_weights = lg_entry[0]

                need_potential = Htpsit_nG is not None or F1_av is not None
                V_nG = psit2_nG.new()
                V_nG.data[:] = 0.0
                V_ani = P2_ani.new()
                V_ani.data[:] = 0.0
                e += self._apply2(psit2_nG, P2_ani, s, V_nG, V_ani, f2_n,
                                  calculate_energy, w, F1_av,
                                  need_potential=need_potential,
                                  orbit_weights=orbit_weights,
                                  reduce_energy=False) * w
                if Htpsit_nG is None:
                    continue
                if comm.size > 1:
                    comm.sum(V_nG.data, root=rank)
                    comm.sum(V_ani.data, root=rank)
                if krank == self.kpt_comm.rank:
                    if brank == band_comm.rank:
                        V2_nG = Htpsit_nG.new()
                        V2_nG.scatter_from(V_nG)
                        V2_ani = V0_ani.new()
                        V2_ani.scatter_from(V_ani)
                        V2_ani.data += V0_ani.data
                        if return_exx:
                            W_out_nG = V2_nG.copy()
                            pt_aiG.add_to(W_out_nG, V2_ani)
                        else:
                            Htpsit_nG.data += V2_nG.data
                            pt_aiG.add_to(Htpsit_nG, V2_ani)

        if calculate_energy:
            e = comm.sum_scalar(e)

        if return_exx and W_out_nG is not None:
            assert Htpsit_nG is not None
            n_ace = psit_nG.dims[0]
            kkey = tuple(np.round(psit_nG.desc.kpt_c, 12))
            lg_entry = self._lg_data.get(kkey) if use_little_group else None
            gathered_pair = None
            if lg_entry is not None and len(lg_entry[1]) > 1:
                stab_ops = lg_entry[1]
                psit_ace, W_ace = self._gather_band_pair(
                    psit_nG, W_out_nG, n_ace)
                if domain_comm.size == 1:
                    W_sym = self._symmetrize_W_littlegroup(
                        psit_ace.desc, psit_ace.data, W_ace.data,
                        stab_ops, xp)
                    W_ace = W_ace.desc.from_data(W_sym)
                else:
                    psit_full = psit_ace.gather()
                    W_full = W_ace.gather()
                    if domain_comm.rank == 0:
                        assert psit_full is not None and W_full is not None
                        W_sym = self._symmetrize_W_littlegroup(
                            psit_full.desc, psit_full.data, W_full.data,
                            stab_ops, xp)
                        W_full = W_full.desc.from_data(W_sym)
                    W_ace.scatter_from(W_full)
                if band_comm.size == 1:
                    W_out_nG.data[:] = W_ace.data
                else:
                    mydims0 = (n_ace + band_comm.size - 1) // band_comm.size
                    b1 = min(band_comm.rank * mydims0, n_ace)
                    b2 = min((band_comm.rank + 1) * mydims0, n_ace)
                    if b2 > b1:
                        W_out_nG.data[:] = W_ace.data[b1:b2]
                gathered_pair = (psit_ace, W_ace)
            Htpsit_nG.data += W_out_nG.data
            return e, (W_out_nG, gathered_pair)
        return e, None

    def _apply2(self,
                psit2_nG: PWArray,
                P2_ani: AtomArrays,
                spin: int,
                Htpsit2_nG,
                V2_ani,
                f2_n: np.ndarray,
                calculate_energy: bool,
                w: float,
                F1_av=None,
                need_potential: bool = True,
                orbit_weights: dict[int, int] | None = None,
                reduce_energy: bool = True) -> float:
        xp = psit2_nG.xp
        batch_plan = self._get_batch_plan()
        ut2_nR = self.grid_local.empty(len(psit2_nG), xp=xp)
        psit2_nG.ifft(out=ut2_nR, plan=batch_plan, periodic=False)

        e = 0.0
        e_dev = (xp.zeros((), dtype=np.float64)
                 if (calculate_energy and xp is not np) else None)
        f2_n_xp = (xp.asarray(f2_n, dtype=float)
                   if calculate_energy else None)
        pw2 = psit2_nG.desc
        use_r_acc = bool(
            need_potential and F1_av is None and len(psit2_nG) > 0)
        acc_nR = None
        for psit1 in self.mypsits:
            if psit1.spin == spin and np.any(np.abs(psit1.f_n) > 0.0):
                if orbit_weights is not None:
                    w_k1 = orbit_weights.get(psit1.k_bz, 0)
                    if w_k1 == 0:
                        continue
                else:
                    w_k1 = 1
                if use_r_acc and acc_nR is None:
                    acc_nR = xp.zeros_like(ut2_nR.data)
                pw = pw2.new(kpt=pw2.kpt_c - psit1.kpt_c)
                v_G = self._get_coulomb_xp(pw)
                e += self._apply3(
                    pw, v_G, psit1, ut2_nR, P2_ani, Htpsit2_nG, V2_ani, f2_n,
                    calculate_energy, F1_av, w,
                    need_potential=need_potential,
                    weight_k1=float(w_k1),
                    acc_nR=acc_nR,
                    f2_n_xp=f2_n_xp,
                    e_dev=e_dev)

        if acc_nR is not None:
            B = batch_plan.blocksize or 1
            has_bs = batch_plan.blocksize is not None
            tmp_R = batch_plan.tmp_R
            tmp_Q = batch_plan.tmp_Q
            Q2_G, Q2_G_i32 = self._get_pw_indices(pw2, tmp_Q.shape[-3:], xp)
            gpu_kernels = _get_hybrid_gpu_kernels(xp)
            N2 = len(ut2_nR)
            NG2 = Htpsit2_nG.data.shape[-1]
            NQ = int(np.prod(tmp_Q.shape[-3:]))
            use_gpu_gather_add = (
                gpu_kernels is not None and Q2_G_i32 is not None and NG2 > 0
                and Htpsit2_nG.data.dtype == np.complex128
                and tmp_Q.dtype == np.complex128
                and Htpsit2_nG.data.flags.c_contiguous
                and tmp_Q.flags.c_contiguous)
            for b1 in range(0, N2, B):
                b2 = min(b1 + B, N2)
                ny = b2 - b1
                tmp_yR = tmp_R[:ny] if has_bs else tmp_R[np.newaxis]
                tmp_yQ = tmp_Q[:ny] if has_bs else tmp_Q[np.newaxis]
                tmp_yR[:] = acc_nR[b1:b2]
                batch_plan.fft(ny if has_bs else None)
                if use_gpu_gather_add:
                    grid = ((NG2 + 255) // 256, ny)
                    gpu_kernels['gather_add_pw_c128'](
                        grid, (256,),
                        (Htpsit2_nG.data[b1:b2], tmp_yQ, Q2_G_i32,
                         1.0, ny, NG2, NQ))
                else:
                    Htpsit2_nG.data[b1:b2] += (
                        tmp_yQ.reshape((ny, -1))[:, Q2_G])

        if not calculate_energy:
            return 0.0
        if e_dev is not None:
            e += float(e_dev)
        e *= -self.exx_fraction / self.nbzk
        return self.comm.sum_scalar(e) if reduce_energy else e

    def _get_species_paw_groups(self, P2_ani, Q_anL, Q1_aniL, xp):
        atoms = tuple(Q1_aniL.keys())
        if not atoms:
            return []
        key = (
            tuple(P2_ani.layout.myindices),
            tuple(Q_anL.layout.myindices),
            atoms,
            xp is np,
        )
        groups = self._species_paw_cache.get(key)
        if groups is not None:
            return groups

        p_slices = {a: (i1, i2) for a, i1, i2 in P2_ani.layout.myindices}
        q_slices = {a: (i1, i2) for a, i1, i2 in Q_anL.layout.myindices}
        by_shape: dict[tuple[int, int], list[int]] = {}
        for a in atoms:
            shape_iL = (int(Q1_aniL[a].shape[1]), int(Q1_aniL[a].shape[2]))
            by_shape.setdefault(shape_iL, []).append(a)

        groups = []
        for (ni, nL), atoms_g in by_shape.items():
            S = len(atoms_g)
            p_ranges = [p_slices[a] for a in atoms_g]
            q_ranges = [q_slices[a] for a in atoms_g]
            p_contig = all(
                p_ranges[k][1] == p_ranges[k + 1][0] for k in range(S - 1))
            q_contig = all(
                q_ranges[k][1] == q_ranges[k + 1][0] for k in range(S - 1))
            p_slice = (slice(p_ranges[0][0], p_ranges[-1][1])
                       if p_contig else None)
            q_slice = (slice(q_ranges[0][0], q_ranges[-1][1])
                       if q_contig else None)
            p_cols = (None if p_contig else xp.asarray(
                [c for i1, i2 in p_ranges for c in range(i1, i2)], dtype=int))
            q_cols = (None if q_contig else xp.asarray(
                [c for i1, i2 in q_ranges for c in range(i1, i2)], dtype=int))
            atoms_idx = (np.asarray(atoms_g, dtype=int) if xp is np
                         else xp.asarray(atoms_g, dtype=int))
            groups.append((
                atoms_g, atoms_idx,
                S, ni, nL,
                p_contig, p_slice, p_cols,
                q_contig, q_slice, q_cols))
        if len(self._species_paw_cache) > 16:
            self._species_paw_cache.clear()
        self._species_paw_cache[key] = groups
        return groups

    def _apply3(self,
                pw: PWDesc,
                v_G,
                psit1: Psit,
                ut2_nR: UGArray,
                P2_ani: AtomArrays,
                Htpsit2_nG: PWArray,
                V2_ani,
                f2_n: np.ndarray,
                calculate_energy: bool,
                F1_av: np.ndarray | None,
                w: float,
                need_potential: bool = True,
                weight_k1: float = 1.0,
                acc_nR=None,
                f2_n_xp=None,
                e_dev=None) -> float:
        xp = ut2_nR.xp
        v_G_xp = xp.asarray(v_G) if (xp is not np and isinstance(
            v_G, np.ndarray)) else v_G
        ut1_nR = psit1.ut_nR
        Q1_aniL = psit1.Q_aniL
        f1_n = psit1.f_n
        N2 = len(ut2_nR)
        if N2 == 0:
            return 0.0
        active_n1 = [n1 for n1, f1 in enumerate(f1_n) if float(f1) != 0.0]
        if not active_n1:
            return 0.0

        ghat_aLG, ghat_GA = self._get_ghat(pw)
        Q_anL = ghat_aLG.layout.empty(N2)
        rhot2_nG = pw.empty(N2, xp=xp)
        batch_plan = self._get_batch_plan()
        has_bs = batch_plan.blocksize is not None
        B = batch_plan.blocksize or 1
        tmp_Q = batch_plan.tmp_Q
        tmp_R = batch_plan.tmp_R
        grid_shape = tmp_Q.shape[-3:]
        r_shape = tmp_R.shape[-3:]
        n0_r, n1_r, n2_r = int(r_shape[0]), int(r_shape[1]), int(r_shape[2])
        n01_r = n0_r * n1_r
        eikR_a = ghat_aLG._lfc.eikR_a
        pw2 = Htpsit2_nG.desc
        NR = n01_r * n2_r
        NQ = int(np.prod(grid_shape))
        NG = pw.myshape[0]
        gpu_kernels = _get_hybrid_gpu_kernels(xp)
        f2_is_np = isinstance(f2_n, np.ndarray)
        if calculate_energy and NG > 0 and f2_n_xp is None:
            f2_n_xp = xp.asarray(f2_n, dtype=float)
        Q_G, Q_G_i32 = self._get_pw_indices(pw, grid_shape, xp)
        if acc_nR is not None:
            Q2_G, Q2_G_i32 = None, None
        else:
            Q2_G, Q2_G_i32 = self._get_pw_indices(pw2, grid_shape, xp)

        # Support FFT last-axis padded views for real Gamma-point tmp_R
        # (where tmp_R.flags.c_contiguous is False due to rfftn padding).
        itemsize_r = tmp_R.dtype.itemsize
        tmp_r_padded_ok = (
            tmp_R.ndim >= 3
            and tmp_R.strides[-1] == itemsize_r
            and tmp_R.strides[-2] % itemsize_r == 0
            and tmp_R.strides[-2] // itemsize_r >= n2_r
            and tmp_R.strides[-3] == n1_r * tmp_R.strides[-2]
            and (not has_bs or (tmp_R.ndim == 4
                                and tmp_R.strides[0] % itemsize_r == 0)))
        tmp_r_ldz = (tmp_R.strides[-2] // itemsize_r) if tmp_r_padded_ok else 0
        tmp_r_bstride = (
            (tmp_R.strides[0] // itemsize_r) if has_bs else 0
        ) if tmp_r_padded_ok else 0
        tmp_r_layout_ok = (tmp_r_padded_ok if self.real
                           else bool(tmp_R.flags.c_contiguous))

        # Determine whether fused GPU RawModule kernels can run on this tile:
        use_gpu_pair = (
            gpu_kernels is not None and NR > 0
            and ut2_nR.data.flags.c_contiguous
            and ut1_nR.data.flags.c_contiguous
            and tmp_r_layout_ok
            and tmp_R.dtype == ut2_nR.data.dtype == ut1_nR.data.dtype
            and tmp_R.dtype == (np.float64 if self.real else np.complex128))
        use_gpu_gather = (
            gpu_kernels is not None and Q_G_i32 is not None and NG > 0
            and rhot2_nG.data.dtype == np.complex128
            and tmp_Q.dtype == np.complex128
            and v_G_xp.dtype == np.float64
            and rhot2_nG.data.flags.c_contiguous
            and tmp_Q.flags.c_contiguous
            and v_G_xp.flags.c_contiguous)
        use_gpu_acc = (
            acc_nR is not None and gpu_kernels is not None and NR > 0
            and acc_nR.flags.c_contiguous and tmp_r_layout_ok
            and ut1_nR.data.flags.c_contiguous
            and acc_nR.dtype == tmp_R.dtype == ut1_nR.data.dtype
            and acc_nR.dtype == (np.float64 if self.real else np.complex128))
        NG2 = Htpsit2_nG.data.shape[-1]
        use_gpu_gather_pw2 = (
            acc_nR is None and gpu_kernels is not None
            and Q2_G_i32 is not None and NG2 > 0
            and Htpsit2_nG.data.dtype == np.complex128
            and tmp_Q.dtype == np.complex128
            and Htpsit2_nG.data.flags.c_contiguous
            and tmp_Q.flags.c_contiguous)

        # Use species-batched PAW for medium/large cells; direct loop avoids
        # kernel/buffer overhead on small cells (< _SPECIES_PAW_MIN_ATOMS).
        N1_act = len(active_n1)
        use_species_paw = len(Q1_aniL) >= _SPECIES_PAW_MIN_ATOMS
        q_dtype = Q_anL.data.dtype
        q_is_real = bool(np.issubdtype(q_dtype, np.floating))
        bwd_paw = bool(need_potential and F1_av is None)

        if use_species_paw:
            eikR_xp = (eikR_a
                       if (xp is np or not isinstance(eikR_a, np.ndarray))
                       else xp.asarray(eikR_a))
            species_groups = self._get_species_paw_groups(
                P2_ani, Q_anL, Q1_aniL, xp)

            prepared_species = []
            total_q_cols = 0
            total_q1_elems = 0
            for (atoms_g, atoms_idx, S, ni, nL,
                 p_contig, p_slice, p_cols,
                 q_contig, q_slice, q_cols) in species_groups:
                total_q_cols += S * nL
                total_q1_elems += S * ni * nL
                p_mat = (P2_ani.data[:, p_slice]
                         if p_contig else P2_ani.data[:, p_cols])
                P2_g = xp.ascontiguousarray(
                    xp.moveaxis(p_mat.reshape((N2, S, ni)), 0, 1))
                if xp is not np and P2_g.dtype != q_dtype:
                    P2_g = P2_g.astype(q_dtype)

                eikR_g = eikR_xp[atoms_idx]
                eikR_conj = eikR_g.real if q_is_real else eikR_g.conj()
                if eikR_conj.dtype != q_dtype:
                    eikR_conj = eikR_conj.astype(q_dtype)

                V2_g = (xp.zeros((S, N2, ni), dtype=V2_ani.data.dtype)
                        if bwd_paw else None)
                prepared_species.append((
                    atoms_g, S, ni, nL,
                    p_contig, p_slice, p_cols,
                    q_contig, q_slice, q_cols,
                    P2_g, eikR_conj, V2_g))

            # Chunk active occupied bands to bound PAW workspace (<= 32 MiB)
            itemsize = np.dtype(q_dtype).itemsize
            bytes_per_n1 = max(
                1, max(N2 * total_q_cols, total_q1_elems) * itemsize)
            B1 = max(1, min(N1_act, (32 * 1024 * 1024) // bytes_per_n1))
        else:
            eikR_host = as_np(eikR_a)
            q_slices_direct = {
                a: (i1, i2) for a, i1, i2 in Q_anL.layout.myindices}
            direct_atoms = []
            for a, Q1_niL in Q1_aniL.items():
                Q1_xp, Q1_H_xp = _get_direct_q1_cached(psit1, a, Q1_niL, xp)
                phase = (float(eikR_host[a].real) if q_is_real
                         else complex(eikR_host[a]))
                phase_conj = phase if q_is_real else phase.conjugate()
                q_i1, q_i2 = q_slices_direct[a]
                direct_atoms.append(
                    (a, Q1_xp, Q1_H_xp, phase, phase_conj, q_i1, q_i2))
            B1 = N1_act

        # 2D (source x target) pair FFT batching when multiple source bands
        # fit together with all N2 target bands within the FFT & memory budget:
        nL_tot = int(Q_anL.data.shape[1])
        m1_2d = 1
        if (has_bs and B >= 2 and F1_av is None and N1_act >= 2
                and N2 <= B // 2
                and (acc_nR is not None or not need_potential)):
            pair_bytes = max(
                1, NG * 16 + nL_tot * np.dtype(q_dtype).itemsize)
            tile_mem_budget = (32 * 1024**2) if xp is np else (64 * 1024**2)
            m1_mem_cap = max(1, tile_mem_budget // max(1, N2 * pair_bytes))
            m1_2d = min(B1, N1_act, B // N2, m1_mem_cap)
        use_2d_tile = m1_2d >= 2

        tile_max = (m1_2d * N2) if use_2d_tile else min(B, N2)
        if use_gpu_gather and calculate_energy:
            e_nchunks = max(1, min(32, (NG + 255) // 256))
            e_partial_buf = xp.empty((tile_max, e_nchunks), dtype=np.float64)
            tmp_yG_buf = None
        else:
            e_nchunks = 0
            e_partial_buf = None
            tmp_yG_buf = (xp.empty((tile_max, NG), complex)
                          if (calculate_energy and NG > 0 and xp is not np)
                          else None)

        if xp is np:
            a_yG_buf = (np.empty((tile_max, NG), complex)
                        if NG > 0 else None)
            ut1_work_buf = np.empty_like(ut1_nR.data[0])
        else:
            a_yG_buf = None
            ut1_work_buf = None

        if use_2d_tile:
            Q_tile_buf = xp.empty((m1_2d, N2, nL_tot), dtype=q_dtype)
            rhot_tile_buf = xp.empty((m1_2d, N2, NG), dtype=np.complex128)
            do_energy_all_n2 = not (
                not calculate_energy or NG == 0
                or (f2_is_np and not np.any(f2_n)))
        else:
            Q_tile_buf = None
            rhot_tile_buf = None
            do_energy_all_n2 = False

        e = 0.0
        owns_e_dev = (e_dev is None and calculate_energy
                      and xp is not np and NG > 0)
        if owns_e_dev:
            e_dev = xp.zeros((), dtype=np.float64)
        weight_dv = float(weight_k1) * pw.dv
        inv_NR = 1.0 / NR
        exx_k1_nbzk = float(self.exx_fraction * weight_k1 / self.nbzk)
        for c0 in range(0, N1_act, B1):
            c1 = min(c0 + B1, N1_act)
            nc = c1 - c0
            fwd_chunks = []
            bwd_chunks = []
            if use_species_paw:
                sub_n1 = active_n1[c0:c1]
                sub_contig = (sub_n1[-1] - sub_n1[0] + 1 == nc)
                sub_np = (slice(sub_n1[0], sub_n1[-1] + 1)
                          if sub_contig else np.asarray(sub_n1, dtype=int))
                sub_xp = (sub_np if (sub_contig or xp is np)
                          else xp.asarray(sub_np))
                for (atoms_g, S, ni, nL,
                     p_contig, p_slice, p_cols,
                     q_contig, q_slice, q_cols,
                     P2_g, eikR_conj, V2_g) in prepared_species:
                    Q1_fwd_4d = _get_species_q1_fwd_4d(
                        psit1, atoms_g, S, ni, nL,
                        sub_n1, sub_np, sub_xp, eikR_conj, xp, q_dtype)
                    Q1_fwd = Q1_fwd_4d.reshape((S, ni, nc * nL))
                    Q_fwd = (P2_g @ Q1_fwd).reshape((S, N2, nc, nL))
                    Q_fwd_flat = xp.ascontiguousarray(
                        xp.moveaxis(Q_fwd, (0, 2), (2, 0))
                    ).reshape((nc, N2, S * nL))
                    fwd_chunks.append((q_contig, q_slice, q_cols, Q_fwd_flat))
                    if bwd_paw:
                        bwd_chunks.append((
                            S, ni, nL, q_contig, q_slice, q_cols,
                            Q1_fwd_4d, V2_g,
                            xp.empty((nc, N2, S * nL), dtype=q_dtype)))

            if use_2d_tile:
                assert Q_tile_buf is not None and rhot_tile_buf is not None
                for s0 in range(0, nc, m1_2d):
                    s1 = min(s0 + m1_2d, nc)
                    m1 = s1 - s0
                    M = m1 * N2
                    tile_n1 = active_n1[c0 + s0:c0 + s1]
                    tile_contig = (tile_n1[-1] - tile_n1[0] + 1 == m1)
                    tile_idx_np = (
                        slice(tile_n1[0], tile_n1[-1] + 1)
                        if tile_contig else np.asarray(tile_n1, dtype=int))
                    tile_idx_xp = (
                        tile_idx_np if (tile_contig or xp is np)
                        else xp.asarray(tile_idx_np))

                    Q_tile_3d = Q_tile_buf[:m1]
                    Q_tile_2d = Q_tile_3d.reshape((M, nL_tot))
                    rhot_tile_3d = rhot_tile_buf[:m1]
                    rhot_tile_2d = rhot_tile_3d.reshape((M, NG))

                    if use_species_paw:
                        for (q_contig, q_slice, q_cols,
                             Q_fwd_flat) in fwd_chunks:
                            if q_contig:
                                Q_tile_3d[:, :, q_slice] = Q_fwd_flat[s0:s1]
                            else:
                                Q_tile_3d[:, :, q_cols] = Q_fwd_flat[s0:s1]
                    else:
                        for (a, Q1_xp, _Q1_H_xp, _phase, phase_conj,
                             q_i1, q_i2) in direct_atoms:
                            ni_a = int(Q1_xp.shape[1])
                            nL_a = q_i2 - q_i1
                            if ni_a > 0 and nL_a > 0:
                                q1_sub = Q1_xp[tile_idx_xp]
                                q1_mat = xp.ascontiguousarray(
                                    xp.moveaxis(q1_sub, 0, 1)
                                ).reshape((ni_a, m1 * nL_a))
                                q_out = (P2_ani[a] @ q1_mat).reshape(
                                    (N2, m1, nL_a))
                                Q_tile_3d[:, :, q_i1:q_i2] = (
                                    xp.moveaxis(q_out, 0, 1) * phase_conj)

                    _ghat_forward(ghat_aLG, ghat_GA, Q_tile_2d, rhot_tile_2d,
                                  pw.dv, self.real, xp, beta=0.0)

                    ut1_tile = ut1_nR.data[tile_idx_xp]
                    if not ut1_tile.flags.c_contiguous:
                        ut1_tile = xp.ascontiguousarray(ut1_tile)

                    tmp_mR = tmp_R[:M]
                    tmp_mQ = tmp_Q[:M]
                    if use_gpu_pair:
                        grid_r = ((NR + 255) // 256, M)
                        if self.real:
                            gpu_kernels['pair_mul_2d_f64'](
                                grid_r, (256,),
                                (ut2_nR.data, ut1_tile, tmp_mR,
                                 np.int64(m1), np.int64(N2),
                                 np.int64(n01_r), np.int64(n2_r),
                                 np.int64(tmp_r_ldz),
                                 np.int64(tmp_r_bstride)))
                        else:
                            gpu_kernels['pair_mul_2d_conj_c128'](
                                grid_r, (256,),
                                (ut2_nR.data, ut1_tile, tmp_mR,
                                 np.int64(m1), np.int64(N2), np.int64(NR)))
                    elif xp is np:
                        for s_i in range(m1):
                            u1_s = ut1_tile[s_i]
                            u1_c = (u1_s if self.real
                                    else np.conj(u1_s, out=ut1_work_buf))
                            np.multiply(
                                ut2_nR.data, u1_c,
                                out=tmp_mR[s_i * N2:(s_i + 1) * N2])
                    else:
                        for s_i in range(m1):
                            u1_s = ut1_tile[s_i]
                            u1_c = u1_s if self.real else u1_s.conj()
                            sl = slice(s_i * N2, (s_i + 1) * N2)
                            tmp_mR[sl] = ut2_nR.data
                            tmp_mR[sl] *= u1_c

                    batch_plan.fft(M)

                    f1_tile_np = np.asarray(
                        [float(f1_n[idx]) for idx in tile_n1],
                        dtype=np.float64)
                    if use_gpu_gather:
                        if not do_energy_all_n2:
                            grid_g = ((NG + 255) // 256, M)
                            gpu_kernels['gather_add_coulomb_c128'](
                                grid_g, (256,),
                                (rhot_tile_2d, tmp_mQ, Q_G_i32, v_G_xp,
                                 np.float64(inv_NR), np.int64(M),
                                 np.int64(NG), np.int64(NQ)))
                        else:
                            assert (e_partial_buf is not None
                                    and f2_n_xp is not None)
                            ep = e_partial_buf[:M]
                            gpu_kernels['gather_add_coulomb_energy_c128'](
                                (e_nchunks, M), (256,),
                                (rhot_tile_2d, tmp_mQ, Q_G_i32, v_G_xp, ep,
                                 np.float64(inv_NR), np.int64(M),
                                 np.int64(NG), np.int64(NQ),
                                 np.int64(1 if self.real else 0)))
                            e12_y = (ep[:, 0] if e_nchunks == 1
                                     else ep.sum(axis=1))
                            scale_e_xp = xp.asarray(
                                f1_tile_np * weight_dv, dtype=np.float64)
                            e_tile = (
                                (e12_y.reshape((m1, N2)) @ f2_n_xp)
                                @ scale_e_xp)
                            if e_dev is None:
                                e += float(e_tile)
                            else:
                                e_dev += e_tile
                    elif xp is np and a_yG_buf is not None:
                        a_yG = a_yG_buf[:M]
                        np.take(tmp_mQ.reshape((M, -1)), Q_G, axis=1,
                                out=a_yG)
                        a_yG *= inv_NR
                        rhot_tile_2d += a_yG
                        if not do_energy_all_n2:
                            rhot_tile_2d *= v_G_xp
                        else:
                            assert f2_n_xp is not None
                            np.multiply(rhot_tile_2d, v_G_xp, out=a_yG)
                            e12_y = (
                                rhot_tile_2d.view(float).reshape(
                                    (M, 1, 2 * NG))
                                @ a_yG.view(float).reshape((M, 2 * NG, 1))
                            )[:, 0, 0]
                            if self.real:
                                e12_y *= 2.0
                                e12_y -= (
                                    rhot_tile_2d[:, 0] * a_yG[:, 0]).real
                            rhot_tile_2d[:] = a_yG
                            e_s = e12_y.reshape((m1, N2)) @ f2_n_xp
                            e += float(e_s @ (f1_tile_np * weight_dv))
                    else:
                        a_yG = tmp_mQ.reshape((M, -1))[:, Q_G]
                        rhot_tile_2d += inv_NR * a_yG
                        if not do_energy_all_n2:
                            rhot_tile_2d *= v_G_xp
                        else:
                            assert (tmp_yG_buf is not None
                                    and f2_n_xp is not None)
                            tmp_yG = tmp_yG_buf[:M]
                            tmp_yG[:] = rhot_tile_2d
                            rhot_tile_2d *= v_G_xp
                            e12_y = (
                                tmp_yG.view(float).reshape((M, 1, 2 * NG))
                                @ rhot_tile_2d.view(float).reshape(
                                    (M, 2 * NG, 1))
                            )[:, 0, 0]
                            if self.real:
                                e12_y *= 2.0
                                e12_y -= (
                                    tmp_yG[:, 0] * rhot_tile_2d[:, 0]).real
                            scale_e_xp = xp.asarray(
                                f1_tile_np * weight_dv, dtype=np.float64)
                            e_tile = (
                                (e12_y.reshape((m1, N2)) @ f2_n_xp)
                                @ scale_e_xp)
                            if e_dev is None:
                                e += float(e_tile)
                            else:
                                e_dev += e_tile

                    if not need_potential:
                        continue

                    _ghat_backward(ghat_aLG, ghat_GA, rhot_tile_2d, Q_tile_2d,
                                   self.real, xp)

                    x_tile_np = exx_k1_nbzk * f1_tile_np
                    scales_x_np = (-1.0 / NR) * x_tile_np

                    assert acc_nR is not None
                    batch_plan.ifft_sphere(rhot_tile_2d, pw)
                    if use_gpu_acc:
                        scales_x_xp = xp.asarray(
                            scales_x_np, dtype=np.float64)
                        grid_r = ((NR + 255) // 256, N2)
                        if self.real:
                            gpu_kernels['mul_acc_2d_f64'](
                                grid_r, (256,),
                                (acc_nR, tmp_mR, ut1_tile, scales_x_xp,
                                 np.int64(m1), np.int64(N2),
                                 np.int64(n01_r), np.int64(n2_r),
                                 np.int64(tmp_r_ldz),
                                 np.int64(tmp_r_bstride)))
                        else:
                            gpu_kernels['mul_acc_2d_c128'](
                                grid_r, (256,),
                                (acc_nR, tmp_mR, ut1_tile, scales_x_xp,
                                 np.int64(m1), np.int64(N2), np.int64(NR)))
                    elif xp is np:
                        for s_i in range(m1):
                            u1_sc = np.multiply(
                                ut1_tile[s_i], float(scales_x_np[s_i]),
                                out=ut1_work_buf)
                            sl = slice(s_i * N2, (s_i + 1) * N2)
                            tmp_mR[sl] *= u1_sc
                            acc_nR += tmp_mR[sl]
                    else:
                        for s_i in range(m1):
                            u1_sc = float(scales_x_np[s_i]) * ut1_tile[s_i]
                            sl = slice(s_i * N2, (s_i + 1) * N2)
                            tmp_mR[sl] *= u1_sc
                            acc_nR += tmp_mR[sl]

                    if use_species_paw:
                        x_tile_xp = (
                            x_tile_np if xp is np
                            else xp.asarray(x_tile_np, dtype=np.float64))
                        for (_S, _ni, _nL, q_contig, q_slice, q_cols,
                             _Q1_eff_g, _V2_g, Q_bwd_chunk_g) in bwd_chunks:
                            q_part = (Q_tile_3d[:, :, q_slice]
                                      if q_contig
                                      else Q_tile_3d[:, :, q_cols])
                            Q_bwd_chunk_g[s0:s1] = (
                                x_tile_xp[:, None, None] * q_part)
                    else:
                        for (a, _Q1_xp, Q1_H_xp, phase, _phase_conj,
                             q_i1, q_i2) in direct_atoms:
                            ni_a = int(Q1_H_xp.shape[2])
                            nL_a = q_i2 - q_i1
                            if ni_a > 0 and nL_a > 0:
                                w_s = x_tile_np * phase
                                w_s_xp = (
                                    w_s if xp is np
                                    else xp.asarray(w_s, dtype=q_dtype))
                                q_w = (Q_tile_3d[:, :, q_i1:q_i2]
                                       * w_s_xp[:, None, None])
                                q_mat = xp.ascontiguousarray(
                                    xp.moveaxis(q_w, 0, 1)
                                ).reshape((N2, m1 * nL_a))
                                q1h_mat = xp.ascontiguousarray(
                                    Q1_H_xp[tile_idx_xp]
                                ).reshape((m1 * nL_a, ni_a))
                                V2_ani[a] -= q_mat @ q1h_mat
            else:
                for slot, act_pos in enumerate(range(c0, c1)):
                    n1 = active_n1[act_pos]
                    ut1_R = ut1_nR.data[n1]
                    f1 = f1_n[n1]
                    if use_species_paw:
                        for (q_contig, q_slice, q_cols,
                             Q_fwd_flat) in fwd_chunks:
                            if q_contig:
                                Q_anL.data[:, q_slice] = Q_fwd_flat[slot]
                            else:
                                Q_anL.data[:, q_cols] = Q_fwd_flat[slot]
                    else:
                        for (a, Q1_xp, _Q1_H_xp, _phase, phase_conj,
                             _qi1, _qi2) in direct_atoms:
                            Q_anL[a] = (P2_ani[a] @ Q1_xp[n1]) * phase_conj
                    _ghat_forward(ghat_aLG, ghat_GA, Q_anL.data, rhot2_nG.data,
                                  pw.dv, self.real, xp, beta=0.0)
                    if not use_gpu_pair:
                        if xp is np:
                            ut1_conj = (ut1_R if self.real
                                        else np.conj(ut1_R, out=ut1_work_buf))
                        else:
                            ut1_conj = ut1_R if self.real else ut1_R.conj()
                    scale_e = float(f1) * weight_dv
                    for b1 in range(0, N2, B):
                        b2 = min(b1 + B, N2)
                        ny = b2 - b1
                        tmp_yR = tmp_R[:ny] if has_bs else tmp_R[np.newaxis]
                        tmp_yQ = tmp_Q[:ny] if has_bs else tmp_Q[np.newaxis]
                        if use_gpu_pair:
                            grid_r = ((NR + 255) // 256, ny)
                            tmp_arg = tmp_R[:ny] if has_bs else tmp_R
                            if self.real:
                                gpu_kernels['pair_mul_f64'](
                                    grid_r, (256,),
                                    (ut2_nR.data[b1:b2], ut1_R, tmp_arg,
                                     np.int64(ny), np.int64(n01_r),
                                     np.int64(n2_r), np.int64(tmp_r_ldz),
                                     np.int64(tmp_r_bstride)))
                            else:
                                gpu_kernels['pair_mul_conj_c128'](
                                    grid_r, (256,),
                                    (ut2_nR.data[b1:b2], ut1_R, tmp_arg,
                                     np.int64(ny), np.int64(NR)))
                        elif xp is np:
                            np.multiply(
                                ut2_nR.data[b1:b2], ut1_conj, out=tmp_yR)
                        else:
                            tmp_yR[:] = ut2_nR.data[b1:b2]
                            tmp_yR *= ut1_conj
                        batch_plan.fft(ny if has_bs else None)
                        rhot_yG = rhot2_nG.data[b1:b2]
                        do_energy = not (
                            not calculate_energy or NG == 0 or
                            (f2_is_np and not np.any(f2_n[b1:b2])))
                        if use_gpu_gather:
                            tmp_q_arg = tmp_Q[:ny] if has_bs else tmp_Q
                            if not do_energy:
                                grid_g = ((NG + 255) // 256, ny)
                                gpu_kernels['gather_add_coulomb_c128'](
                                    grid_g, (256,),
                                    (rhot_yG, tmp_q_arg, Q_G_i32, v_G_xp,
                                     np.float64(inv_NR), np.int64(ny),
                                     np.int64(NG), np.int64(NQ)))
                            else:
                                assert (e_partial_buf is not None
                                        and f2_n_xp is not None)
                                ep = e_partial_buf[:ny]
                                gpu_kernels['gather_add_coulomb_energy_c128'](
                                    (e_nchunks, ny), (256,),
                                    (rhot_yG, tmp_q_arg, Q_G_i32, v_G_xp, ep,
                                     np.float64(inv_NR), np.int64(ny),
                                     np.int64(NG), np.int64(NQ),
                                     np.int64(1 if self.real else 0)))
                                e12_y = (ep[:, 0] if e_nchunks == 1
                                         else ep.sum(axis=1))
                                e_tile = e12_y @ f2_n_xp[b1:b2]
                                if e_dev is None:
                                    e += float(e_tile) * scale_e
                                else:
                                    e_dev += e_tile * scale_e
                        elif xp is np and a_yG_buf is not None:
                            a_yG = a_yG_buf[:ny]
                            np.take(tmp_yQ.reshape((ny, -1)), Q_G, axis=1,
                                    out=a_yG)
                            a_yG *= inv_NR
                            rhot_yG += a_yG
                            if not do_energy:
                                rhot_yG *= v_G_xp
                            else:
                                assert f2_n_xp is not None
                                np.multiply(rhot_yG, v_G_xp, out=a_yG)
                                e12_y = (
                                    rhot_yG.view(float).reshape(
                                        (ny, 1, 2 * NG))
                                    @ a_yG.view(float).reshape(
                                        (ny, 2 * NG, 1))
                                )[:, 0, 0]
                                if self.real:
                                    e12_y *= 2.0
                                    e12_y -= (
                                        rhot_yG[:, 0] * a_yG[:, 0]).real
                                rhot_yG[:] = a_yG
                                e_tile = e12_y @ f2_n_xp[b1:b2]
                                e += float(e_tile) * scale_e
                        else:
                            a_yG = tmp_yQ.reshape((ny, -1))[:, Q_G]
                            rhot_yG += inv_NR * a_yG
                            if not do_energy:
                                rhot_yG *= v_G_xp
                            else:
                                assert (tmp_yG_buf is not None
                                        and f2_n_xp is not None)
                                tmp_yG = tmp_yG_buf[:ny]
                                tmp_yG[:] = rhot_yG
                                rhot_yG *= v_G_xp
                                e12_y = (
                                    tmp_yG.view(float).reshape(
                                        (ny, 1, 2 * NG))
                                    @ rhot_yG.view(float).reshape(
                                        (ny, 2 * NG, 1))
                                )[:, 0, 0]
                                if self.real:
                                    e12_y *= 2.0
                                    e12_y -= (
                                        tmp_yG[:, 0] * rhot_yG[:, 0]).real
                                e_tile = e12_y @ f2_n_xp[b1:b2]
                                if e_dev is None:
                                    e += float(e_tile) * scale_e
                                else:
                                    e_dev += e_tile * scale_e
                    if not need_potential:
                        continue
                    if F1_av is not None:
                        forces(ghat_aLG, rhot2_nG, P2_ani,
                               Q_anL,
                               f1, f2_n, self.nbzk, self.delta_aiiL,
                               psit1.dP_anvi,
                               n1, eikR_a, F1_av, w, self.exx_fraction)
                        continue
                    _ghat_backward(ghat_aLG, ghat_GA, rhot2_nG.data,
                                   Q_anL.data, self.real, xp)
                    x = float(self.exx_fraction * f1 * weight_k1 / self.nbzk)
                    scale_x = float(-x / NR)
                    if acc_nR is not None:
                        if not use_gpu_acc:
                            if xp is np:
                                ut1_scaled = np.multiply(
                                    ut1_R, scale_x, out=ut1_work_buf)
                            else:
                                ut1_scaled = scale_x * ut1_R
                        for b1 in range(0, N2, B):
                            b2 = min(b1 + B, N2)
                            ny = b2 - b1
                            tmp_yR = (tmp_R[:ny] if has_bs
                                      else tmp_R[np.newaxis])
                            batch_plan.ifft_sphere(
                                rhot2_nG.data[b1:b2]
                                if has_bs else rhot2_nG.data[b1],
                                pw)
                            if use_gpu_acc:
                                grid_r = ((NR + 255) // 256, ny)
                                tmp_arg = tmp_R[:ny] if has_bs else tmp_R
                                if self.real:
                                    gpu_kernels['mul_acc_f64'](
                                        grid_r, (256,),
                                        (acc_nR[b1:b2], tmp_arg, ut1_R,
                                         np.float64(scale_x), np.int64(ny),
                                         np.int64(n01_r), np.int64(n2_r),
                                         np.int64(tmp_r_ldz),
                                         np.int64(tmp_r_bstride)))
                                else:
                                    gpu_kernels['mul_acc_c128'](
                                        grid_r, (256,),
                                        (acc_nR[b1:b2], tmp_arg, ut1_R,
                                         np.float64(scale_x), np.int64(ny),
                                         np.int64(NR)))
                            else:
                                tmp_yR *= ut1_scaled
                                acc_nR[b1:b2] += tmp_yR
                    else:
                        for b1 in range(0, N2, B):
                            b2 = min(b1 + B, N2)
                            ny = b2 - b1
                            tmp_yR = (tmp_R[:ny] if has_bs
                                      else tmp_R[np.newaxis])
                            tmp_yQ = (tmp_Q[:ny] if has_bs
                                      else tmp_Q[np.newaxis])
                            batch_plan.ifft_sphere(
                                rhot2_nG.data[b1:b2]
                                if has_bs else rhot2_nG.data[b1],
                                pw)
                            tmp_yR *= ut1_R
                            batch_plan.fft(ny if has_bs else None)
                            if use_gpu_gather_pw2:
                                grid_g2 = ((NG2 + 255) // 256, ny)
                                tmp_q_arg = tmp_Q[:ny] if has_bs else tmp_Q
                                gpu_kernels['gather_add_pw_c128'](
                                    grid_g2, (256,),
                                    (Htpsit2_nG.data[b1:b2], tmp_q_arg,
                                     Q2_G_i32, np.float64(scale_x),
                                     np.int64(ny), np.int64(NG2),
                                     np.int64(NQ)))
                            else:
                                v2_yG = tmp_yQ.reshape((ny, -1))[:, Q2_G]
                                Htpsit2_nG.data[b1:b2] += scale_x * v2_yG
                    if use_species_paw:
                        for (_S, _ni, _nL, q_contig, q_slice, q_cols,
                             _Q1_eff_g, _V2_g, Q_bwd_chunk_g) in bwd_chunks:
                            q_part = (Q_anL.data[:, q_slice]
                                      if q_contig else Q_anL.data[:, q_cols])
                            Q_bwd_chunk_g[slot] = x * q_part
                    else:
                        for (a, _Q1_xp, Q1_H_xp, phase, _phase_conj,
                             _qi1, _qi2) in direct_atoms:
                            V2_ani[a] -= (x * phase) * (Q_anL[a] @ Q1_H_xp[n1])

            if use_species_paw and bwd_paw:
                for (S, ni, nL, _qc, _qs, _qcols,
                     Q1_fwd_4d, V2_g, Q_bwd_chunk_g) in bwd_chunks:
                    Q_bwd_mat = xp.ascontiguousarray(
                        xp.moveaxis(
                            Q_bwd_chunk_g.reshape((nc, N2, S, nL)),
                            (0, 2), (2, 0))
                    ).reshape((S, N2, nc * nL))
                    Q1_bwd_mat = xp.ascontiguousarray(
                        xp.moveaxis(Q1_fwd_4d, 1, 3)
                    ).conj().reshape((S, nc * nL, ni))
                    V2_g -= Q_bwd_mat @ Q1_bwd_mat

        if use_species_paw and bwd_paw:
            for (_atoms_g, S, ni, _nL,
                 p_contig, p_slice, p_cols,
                 _qc, _qs, _qcols,
                 _P2_g, _eikR_conj, V2_g) in prepared_species:
                v_add = xp.ascontiguousarray(
                    xp.moveaxis(V2_g, 0, 1)).reshape((N2, S * ni))
                if p_contig:
                    V2_ani.data[:, p_slice] += v_add
                else:
                    V2_ani.data[:, p_cols] += v_add
        if owns_e_dev and e_dev is not None:
            e = float(e_dev)
        return e


def forces(ghat_aLG, vrhot2_nG, P2_ani, Q2_anL, f1, f2_n, nbzk, delta_aiiL,
           dP_anvi, n1, eikR_a, F_av, w, exx_fraction):
    f12_n = f1 * f2_n
    w *= 1 / nbzk * exx_fraction * 4
    for a, F_nvL in ghat_aLG.derivative(vrhot2_nG).items():
        F_av[a] -= 0.25 * w * np.einsum(
            'n, nL, nvL -> v',
            f12_n,
            (as_np(Q2_anL[a]) * as_np(eikR_a[a])).conj(),
            as_np(F_nvL)).real
    for a, F_nL in ghat_aLG.integrate(vrhot2_nG).items():
        F_iin = delta_aiiL[a] @ as_np(F_nL).T
        F_av[a] -= 0.5 * w * np.einsum(
            'ijn, vi, nj, n -> v',
            F_iin,
            as_np(dP_anvi[a][n1]),
            as_np(P2_ani[a]).conj(),
            f12_n).real


def non_self_consistent_hybrid_xc_energy(
    dft: DFT,
    xc: str,
    *,
    log: str | Path | IO[str] | Logger | None = '-') -> np.ndarray:
    """
    The returned energy contributions are (in eV):

    1. DFT total free energy (not extrapolated to zero smearing)
    2. minus DFT XC energy
    3. Hybrid semi-local XC energy
    4. EXX core-core energy
    5. EXX valence-core energy
    6. EXX valence-valence energy
    """
    if not isinstance(log, Logger):
        log = Logger(log, comm=dft.comm)

    ibzwfs = dft.ibzwfs

    exx = create_functional({'name': xc, 'backend': 'pw'},
                            dft.pot_calc.fine_grid)

    hybham = PWHybridHamiltonian(
        dft.density.grid,
        next(iter(ibzwfs)).psit_nX.desc,
        exx,
        dft.setups,
        dft.relpos_ac,
        log,
        ibzwfs.ibz.bz,
        ibzwfs.kpt_comm,
        ibzwfs.band_comm,
        dft.comm)

    ibzwfs.make_sure_wfs_are_read_from_gpw_file()

    assert isinstance(ibzwfs, PWFDIBZWaveFunctions)
    hybham.update_wave_functions(ibzwfs)

    edft = dft.energies.total_extrapolated
    exc = dft.energies._energies['xc']
    log(f'DFT energy: {edft * Ha} eV')
    log(f'minus DFT-XC energy: {-exc * Ha} eV')

    log('Semi-local contribution:', end=' ', flush=True)
    t1 = time()
    semilocal_energy = _semilocal_xc_energy(dft, xc)
    t2 = time()
    log(f'{semilocal_energy * Ha:.3f} eV ({t2 - t1:.3f} seconds)')

    log('Calculating EXX contributions:', end=' ', flush=True)
    for wfs in ibzwfs.zero_padded_iter():
        hybham.apply_orbital_dependent(
            ibzwfs,
            dft.density.D_asii,
            wfs.psit_nX,
            spin=wfs.spin,
            calculate_energy=True)
    t3 = time()
    log(f'{t3 - t2:.3f} seconds')

    ecc, evc, evv, _ = hybham.hybrid_energy_contributions()
    log(f'Core-core contribution:       {ecc * Ha:12.3f}')
    log(f'Valence-core contribution:    {evc * Ha:12.3f}')
    log(f'Valence-valence contribution: {evv * Ha:12.3f}', flush=True)

    return np.array(
        [dft.energies.total_extrapolated,
         -dft.energies._energies['xc'],
         semilocal_energy,
         ecc,
         evc,
         evv]) * Ha


def _semilocal_xc_energy(dft: DFT,
                         xc: str) -> float:
    from gpaw.hybrids import parse_name
    semilocal_xc_name, exx_fraction, exx_omega, yukawa = parse_name(xc)
    fine_grid = dft.pot_calc.fine_grid
    xp = dft.density.nt_sR.xp
    slxc = create_functional(semilocal_xc_name, fine_grid, xp=xp)
    nt_sr = dft.density.nt_sR.interpolate(grid=fine_grid)
    taut_sr = None
    if slxc.type == 'MGGA':
        taut_sR = dft.density.taut_sR
        if taut_sR is None:
            taut_sR = dft.density.nt_sR.new()
            dft.ibzwfs.add_to_ked(taut_sR)
            taut_sR.data[:dft.density.ndensities] += dft.density.tauct_R.data
            symmetries = dft.ibzwfs.ibz.symmetries
            taut_sR.symmetrize(symmetries.rotation_scc,
                               symmetries.translation_sc)
        taut_sr = taut_sR.interpolate(grid=fine_grid)
    energy = 0.0
    for a, D_sii in dft.density.D_asii.items():
        D_sp = np.array([pack_density(as_np(D_ii).real) for D_ii in D_sii])
        energy += slxc.calculate_paw_correction(dft.setups[a], D_sp)
    energy = dft.density.comm.sum_scalar(energy)
    energy += slxc.calculate(nt_sr, taut_sr)[0]
    return energy
