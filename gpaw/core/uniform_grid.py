from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from functools import cached_property
from math import pi
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.fft as scipy_fft

import gpaw.fftw as fftw
from gpaw.core.arrays import XArray
from gpaw.core.atom_centered_functions import UGAtomCenteredFunctions
from gpaw.core.domain import Domain
from gpaw.fd_operators import Gradient
from gpaw.gpu import as_np, as_xp, cupy_is_fake, is_hip
from gpaw.gpu.mpi import CuPyMPI
from gpaw.mpi import MPIComm, serial_comm
from gpaw.new import zips
from gpaw.new.c import add_to_density, add_to_density_gpu, symmetrize_ft
from gpaw.old.grid_descriptor import GridDescriptor
from gpaw.typing import (Array1D, Array2D, Array3D, Array4D, ArrayLike1D,
                         ArrayLike2D, Vector)

if TYPE_CHECKING:
    import plotly.graph_objects as go


_eikr_cache: OrderedDict[tuple, Array3D] = OrderedDict()
_EIKR_CACHE_MAXSIZE = 32
_ug_fft_route_cache: OrderedDict[tuple, tuple] = OrderedDict()
_ug_fft_adj_route_cache: OrderedDict[tuple, tuple] = OrderedDict()
_UG_FFT_ROUTE_CACHE_MAXSIZE = 64


def _slab_bounds(N: int, P: int, decomp0=None) -> list[tuple[int, int]]:
    if decomp0 is not None:
        return [(int(decomp0[r]), int(decomp0[r + 1])) for r in range(P)]
    return [(r * N // P, (r + 1) * N // P) for r in range(P)]


def _ug_alltoallv(comm, xp, sbuf, scnt, sdispl, rbuf, rcnt, rdispl):
    if xp is not np and cupy_is_fake and not isinstance(comm, CuPyMPI):
        comm.alltoallv(sbuf._data, scnt, sdispl, rbuf._data, rcnt, rdispl)
        return
    comm.alltoallv(sbuf, scnt, sdispl, rbuf, rcnt, rdispl)


def _get_fft_mod(xp):
    if xp is np:
        return scipy_fft
    from gpaw.gpu import cupyx
    return cupyx.scipy.fft


def _local_rfft2(arr, xp, is_real: bool):
    if arr.shape[-3] == 0:
        N0, B, N1, N2 = arr.shape
        Q2 = N2 // 2 + 1 if is_real else N2
        cdtype = (np.complex64 if arr.dtype in (np.float32, np.complex64)
                  else np.complex128)
        return xp.empty((N0, B, N1, Q2), dtype=cdtype)
    fmod = _get_fft_mod(xp)
    if is_real:
        if xp is not np and is_hip:
            return fmod.fftn(arr, axes=(-2, -1))[..., :arr.shape[-1] // 2 + 1]
        return fmod.rfftn(arr, axes=(-2, -1))
    return fmod.fftn(arr, axes=(-2, -1))


def _local_irfft2(arr, shape2: tuple[int, int], xp, is_real: bool):
    if arr.shape[-3] == 0:
        N0, B, _, _ = arr.shape
        rdtype = ((np.float32 if arr.dtype == np.complex64 else np.float64)
                  if is_real else arr.dtype)
        return xp.empty((N0, B, shape2[0], shape2[1]), dtype=rdtype)
    fmod = _get_fft_mod(xp)
    if is_real:
        if xp is not np and is_hip:
            N1, N2 = shape2
            full = xp.empty(arr.shape[:-1] + (N2,), dtype=arr.dtype)
            full[..., :arr.shape[-1]] = arr
            if N2 > 2:
                n_neg = N2 - arr.shape[-1]
                if n_neg > 0:
                    inv1 = (-xp.arange(N1)) % N1
                    inv2 = xp.arange(n_neg, 0, -1)
                    full[..., arr.shape[-1]:] = (
                        arr[..., inv1[:, None], inv2[None, :]].conj())
            return fmod.ifftn(full, axes=(-2, -1)).real * (N1 * N2)
        return fmod.irfftn(arr, shape2, norm='forward', axes=(-2, -1))
    return fmod.ifftn(arr, shape2, norm='forward', axes=(-2, -1))


def _local_fft1(arr, axis: int, xp):
    if arr.shape[0] == 0:
        return arr.copy()
    return _get_fft_mod(xp).fftn(arr, axes=(axis,))


def _local_ifft1(arr, axis: int, xp):
    if arr.shape[0] == 0:
        return arr.copy()
    return _get_fft_mod(xp).ifftn(
        arr, (arr.shape[axis],), norm='forward', axes=(axis,))


def _box_to_xslab(box_bR, ug: UGDesc, xbounds: list[tuple[int, int]], xp):
    """Redistribute (B, nx, ny, nz) boxes to (B, mx_me, N1, N2) X-slabs."""
    comm = ug.comm
    P = comm.size
    B = box_bR.shape[0]
    N1, N2 = int(ug.size_c[1]), int(ug.size_c[2])
    sx_me, ex_me = xbounds[comm.rank]
    mx_me = ex_me - sx_me
    if (ug.parsize_c[1] == 1 and ug.parsize_c[2] == 1 and
            xbounds == _slab_bounds(int(ug.size_c[0]), P, ug.decomp_cp[0])):
        return xp.ascontiguousarray(box_bR)

    bx0_me, bx1_me = int(ug.start_c[0]), int(ug.end_c[0])
    ny_me, nz_me = int(ug.mysize_c[1]), int(ug.mysize_c[2])
    box_xB = xp.ascontiguousarray(xp.moveaxis(box_bR, 1, 0))

    scnt = np.zeros(P, int)
    sdispl = np.zeros(P, int)
    rcnt = np.zeros(P, int)
    rdispl = np.zeros(P, int)
    send_chunks = []
    soff = 0
    for r in range(P):
        sx_r, ex_r = xbounds[r]
        ix0 = max(bx0_me, sx_r)
        ix1 = min(bx1_me, ex_r)
        if ix1 > ix0 and ny_me > 0 and nz_me > 0:
            chunk = box_xB[ix0 - bx0_me:ix1 - bx0_me]
            cnt = int(chunk.size)
            send_chunks.append((soff, soff + cnt, chunk))
        else:
            cnt = 0
        scnt[r] = cnt
        sdispl[r] = soff
        soff += cnt
    sbuf = xp.empty(soff, box_bR.dtype)
    for s0, s1, chunk in send_chunks:
        sbuf[s0:s1] = chunk.ravel()

    recv_slices = []
    roff = 0
    for q in range(P):
        px, py, pz = np.unravel_index(q, ug.parsize_c)
        qx0, qx1 = int(ug.decomp_cp[0][px]), int(ug.decomp_cp[0][px + 1])
        qy0, qy1 = int(ug.decomp_cp[1][py]), int(ug.decomp_cp[1][py + 1])
        qz0, qz1 = int(ug.decomp_cp[2][pz]), int(ug.decomp_cp[2][pz + 1])
        ix0 = max(qx0, sx_me)
        ix1 = min(qx1, ex_me)
        if ix1 > ix0 and qy1 > qy0 and qz1 > qz0:
            cnt = (ix1 - ix0) * B * (qy1 - qy0) * (qz1 - qz0)
            recv_slices.append((roff, roff + cnt,
                                ix0 - sx_me, ix1 - sx_me,
                                qy0, qy1, qz0, qz1))
        else:
            cnt = 0
        rcnt[q] = cnt
        rdispl[q] = roff
        roff += cnt

    rbuf = xp.empty(roff, box_bR.dtype)
    _ug_alltoallv(comm, xp, sbuf, scnt, sdispl, rbuf, rcnt, rdispl)

    slab_xB = xp.empty((mx_me, B, N1, N2), box_bR.dtype)
    for r0, r1, lx0, lx1, ly0, ly1, lz0, lz1 in recv_slices:
        slab_xB[lx0:lx1, :, ly0:ly1, lz0:lz1] = rbuf[r0:r1].reshape(
            (lx1 - lx0, B, ly1 - ly0, lz1 - lz0))
    return xp.ascontiguousarray(xp.moveaxis(slab_xB, 1, 0))


def _xslab_to_box(slab_bR, ug: UGDesc, xbounds: list[tuple[int, int]], xp):
    """Redistribute (B, mx_me, N1, N2) X-slabs back to (B, nx, ny, nz)."""
    comm = ug.comm
    P = comm.size
    B = slab_bR.shape[0]
    sx_me, ex_me = xbounds[comm.rank]
    if (ug.parsize_c[1] == 1 and ug.parsize_c[2] == 1 and
            xbounds == _slab_bounds(int(ug.size_c[0]), P, ug.decomp_cp[0])):
        return slab_bR

    bx0_me, bx1_me = int(ug.start_c[0]), int(ug.end_c[0])
    ny_me, nz_me = int(ug.mysize_c[1]), int(ug.mysize_c[2])
    slab_xB = xp.moveaxis(slab_bR, 1, 0)

    scnt = np.zeros(P, int)
    sdispl = np.zeros(P, int)
    rcnt = np.zeros(P, int)
    rdispl = np.zeros(P, int)
    send_chunks = []
    soff = 0
    for q in range(P):
        px, py, pz = np.unravel_index(q, ug.parsize_c)
        qx0, qx1 = int(ug.decomp_cp[0][px]), int(ug.decomp_cp[0][px + 1])
        qy0, qy1 = int(ug.decomp_cp[1][py]), int(ug.decomp_cp[1][py + 1])
        qz0, qz1 = int(ug.decomp_cp[2][pz]), int(ug.decomp_cp[2][pz + 1])
        ix0 = max(qx0, sx_me)
        ix1 = min(qx1, ex_me)
        if ix1 > ix0 and qy1 > qy0 and qz1 > qz0:
            chunk = xp.ascontiguousarray(
                slab_xB[ix0 - sx_me:ix1 - sx_me, :, qy0:qy1, qz0:qz1])
            cnt = int(chunk.size)
            send_chunks.append((soff, soff + cnt, chunk))
        else:
            cnt = 0
        scnt[q] = cnt
        sdispl[q] = soff
        soff += cnt
    sbuf = xp.empty(soff, slab_bR.dtype)
    for s0, s1, chunk in send_chunks:
        sbuf[s0:s1] = chunk.ravel()

    recv_slices = []
    roff = 0
    for r in range(P):
        sx_r, ex_r = xbounds[r]
        ix0 = max(bx0_me, sx_r)
        ix1 = min(bx1_me, ex_r)
        if ix1 > ix0 and ny_me > 0 and nz_me > 0:
            cnt = (ix1 - ix0) * B * ny_me * nz_me
            recv_slices.append((roff, roff + cnt, ix0 - bx0_me, ix1 - bx0_me))
        else:
            cnt = 0
        rcnt[r] = cnt
        rdispl[r] = roff
        roff += cnt

    rbuf = xp.empty(roff, slab_bR.dtype)
    _ug_alltoallv(comm, xp, sbuf, scnt, sdispl, rbuf, rcnt, rdispl)

    box_xB = xp.empty((bx1_me - bx0_me, B, ny_me, nz_me), slab_bR.dtype)
    for r0, r1, lx0, lx1 in recv_slices:
        box_xB[lx0:lx1] = rbuf[r0:r1].reshape((lx1 - lx0, B, ny_me, nz_me))
    return xp.ascontiguousarray(xp.moveaxis(box_xB, 1, 0))


def _xslab_to_yslab(xslab_b, comm, xbounds, ybounds, N0: int, xp):
    """Transpose (B, mx_me, N1, Q2) X-slab -> (my_me, B, N0, Q2) Y-slab."""
    B, mx_me, N1, Q2 = xslab_b.shape
    sy_me, ey_me = ybounds[comm.rank]
    my_me = ey_me - sy_me

    sbuf = xp.ascontiguousarray(xp.moveaxis(xslab_b, 2, 0))
    scnt = np.array(
        [(ey_q - sy_q) * B * mx_me * Q2 for sy_q, ey_q in ybounds], int)
    sdispl = np.array([sy_q * B * mx_me * Q2 for sy_q, _ in ybounds], int)

    rcnt = np.array(
        [my_me * B * (ex_r - sx_r) * Q2 for sx_r, ex_r in xbounds], int)
    rdispl = np.array([my_me * B * sx_r * Q2 for sx_r, _ in xbounds], int)

    rbuf = xp.empty(my_me * B * N0 * Q2, xslab_b.dtype)
    _ug_alltoallv(comm, xp, sbuf, scnt, sdispl, rbuf, rcnt, rdispl)

    yslab = xp.empty((my_me, B, N0, Q2), xslab_b.dtype)
    for r, (sx_r, ex_r) in enumerate(xbounds):
        mx_r = ex_r - sx_r
        if mx_r > 0 and my_me > 0:
            chunk = rbuf[rdispl[r]:rdispl[r] + rcnt[r]].reshape(
                (my_me, B, mx_r, Q2))
            yslab[:, :, sx_r:ex_r, :] = chunk
    return yslab


def _yslab_to_xslab(yslab, comm, xbounds, ybounds, N1: int, xp):
    """Transpose (my_me, B, N0, Q2) Y-slab -> (B, mx_me, N1, Q2) X-slab."""
    my_me, B, N0, Q2 = yslab.shape
    sx_me, ex_me = xbounds[comm.rank]
    mx_me = ex_me - sx_me

    sbuf = xp.ascontiguousarray(xp.moveaxis(yslab, 2, 0))
    scnt = np.array(
        [(ex_r - sx_r) * my_me * B * Q2 for sx_r, ex_r in xbounds], int)
    sdispl = np.array([sx_r * my_me * B * Q2 for sx_r, _ in xbounds], int)

    rcnt = np.array(
        [(ey_q - sy_q) * B * mx_me * Q2 for sy_q, ey_q in ybounds], int)
    rdispl = np.array([sy_q * B * mx_me * Q2 for sy_q, _ in ybounds], int)

    rbuf = xp.empty(N1 * B * mx_me * Q2, yslab.dtype)
    _ug_alltoallv(comm, xp, sbuf, scnt, sdispl, rbuf, rcnt, rdispl)

    xslab_t = xp.empty((mx_me, N1, B, Q2), yslab.dtype)
    for q, (sy_q, ey_q) in enumerate(ybounds):
        my_q = ey_q - sy_q
        if my_q > 0 and mx_me > 0:
            chunk = rbuf[rdispl[q]:rdispl[q] + rcnt[q]].reshape(
                (mx_me, my_q, B, Q2))
            xslab_t[:, sy_q:ey_q, :, :] = chunk
    return xp.ascontiguousarray(xp.moveaxis(xslab_t, 2, 0))


def _get_ug_fft_route(size_c: tuple[int, int, int],
                      ybounds: list[tuple[int, int]], pw):
    N0, N1, N2 = size_c
    is_real = np.issubdtype(pw.dtype, np.floating)
    Q2 = N2 // 2 + 1 if is_real else N2
    P = pw.comm.size
    key = (size_c, tuple(ybounds), pw.shape[0], pw.maxmysize, pw.comm.rank,
           P, float(pw.ecut), tuple(float(k) for k in pw.kpt_c),
           tuple(np.asarray(pw.cell_cv, dtype=float).ravel()), pw.dtype)
    cached = _ug_fft_route_cache.get(key)
    if cached is not None:
        _ug_fft_route_cache.move_to_end(key)
        return cached

    # Validate grid size identically to serial pw.cut(tmp_Q):
    pw.indices((N0, N1, Q2))

    ng = pw.shape[0]
    g_all = np.arange(ng)
    i0 = pw.indices_cG[0] % N0
    i1 = pw.indices_cG[1] % N1
    i2 = pw.indices_cG[2] % Q2
    y_ends = np.array([ey for _, ey in ybounds], dtype=int)
    owner_y = np.searchsorted(y_ends, i1, side='right')

    r = pw.comm.rank
    sy_r = ybounds[r][0]
    g_mine = g_all[owner_y == r]
    dest_rank = g_mine // pw.maxmysize
    order = np.argsort(dest_rank, kind='stable')
    g_send = g_mine[order]
    send_x = i0[g_send]
    send_y = i1[g_send] - sy_r
    send_z = i2[g_send]
    scnt = np.bincount(dest_rank[order], minlength=P).astype(int)
    sdispl = np.zeros(P, int)
    sdispl[1:] = np.cumsum(scnt[:-1])

    g_local = np.arange(pw.ng1, pw.ng2)
    src_rank = owner_y[g_local]
    recv_local_idx = np.argsort(src_rank, kind='stable')
    rcnt = np.bincount(src_rank, minlength=P).astype(int)
    rdispl = np.zeros(P, int)
    rdispl[1:] = np.cumsum(rcnt[:-1])

    route = (send_y, send_x, send_z, scnt, sdispl,
             recv_local_idx, rcnt, rdispl)
    _ug_fft_route_cache[key] = route
    if len(_ug_fft_route_cache) > _UG_FFT_ROUTE_CACHE_MAXSIZE:
        _ug_fft_route_cache.popitem(last=False)
    return route


def _get_ug_fft_adjoint_route(size_c: tuple[int, int, int],
                              ybounds: list[tuple[int, int]], pw):
    """Build exact sparse PW-to-Y-slab route (including Gamma z=0 mirrors)."""
    N0, N1, N2 = size_c
    is_real = np.issubdtype(pw.dtype, np.floating)
    Q2 = N2 // 2 + 1 if is_real else N2
    P = pw.comm.size
    key = (size_c, tuple(ybounds), pw.shape[0], pw.maxmysize, pw.comm.rank,
           P, float(pw.ecut), tuple(float(k) for k in pw.kpt_c),
           tuple(np.asarray(pw.cell_cv, dtype=float).ravel()), pw.dtype)
    cached = _ug_fft_adj_route_cache.get(key)
    if cached is not None:
        _ug_fft_adj_route_cache.move_to_end(key)
        return cached

    pw.indices((N0, N1, Q2))
    ng = pw.shape[0]
    g_all = np.arange(ng, dtype=int)
    i0 = (pw.indices_cG[0] % N0).astype(int)
    i1 = (pw.indices_cG[1] % N1).astype(int)
    i2 = (pw.indices_cG[2] % Q2).astype(int)

    g_list = [g_all]
    x_list = [i0]
    y_list = [i1]
    z_list = [i2]
    c_list = [np.zeros(ng, dtype=bool)]

    if is_real:
        hx = N0 // 2 - 1
        hy = N1 // 2 - 1
        z0 = (i2 == 0)
        if hy > 0:
            m_a = z0 & (i0 == 0) & (i1 >= 1) & (i1 <= hy)
            if m_a.any():
                g_list.append(g_all[m_a])
                x_list.append(np.zeros(int(m_a.sum()), dtype=int))
                y_list.append(N1 - i1[m_a])
                z_list.append(np.zeros(int(m_a.sum()), dtype=int))
                c_list.append(np.ones(int(m_a.sum()), dtype=bool))
        if hx > 0:
            m_b = z0 & (i1 == 0) & (i0 >= 1) & (i0 <= hx)
            if m_b.any():
                g_list.append(g_all[m_b])
                x_list.append(N0 - i0[m_b])
                y_list.append(np.zeros(int(m_b.sum()), dtype=int))
                z_list.append(np.zeros(int(m_b.sum()), dtype=int))
                c_list.append(np.ones(int(m_b.sum()), dtype=bool))
        if hx > 0 and hy > 0:
            m_c = (z0 & (i1 >= 1) & (i1 <= hy) &
                   (((i0 >= 1) & (i0 <= hx)) |
                    ((i0 >= N0 - hx) & (i0 <= N0 - 1))))
            if m_c.any():
                g_list.append(g_all[m_c])
                x_list.append(N0 - i0[m_c])
                y_list.append(N1 - i1[m_c])
                z_list.append(np.zeros(int(m_c.sum()), dtype=int))
                c_list.append(np.ones(int(m_c.sum()), dtype=bool))

    g_ext = np.concatenate(g_list)
    x_ext = np.concatenate(x_list)
    y_ext = np.concatenate(y_list)
    z_ext = np.concatenate(z_list)
    c_ext = np.concatenate(c_list)

    y_ends = np.array([ey for _, ey in ybounds], dtype=int)
    dst_owner = np.searchsorted(y_ends, y_ext, side='right')
    src_owner = g_ext // pw.maxmysize

    r = pw.comm.rank
    sy_r = ybounds[r][0]

    mine_s = (src_owner == r)
    g_s = g_ext[mine_s] - pw.ng1
    c_s = c_ext[mine_s]
    d_s = dst_owner[mine_s]
    ord_s = np.argsort(d_s, kind='stable')
    send_local_g = g_s[ord_s]
    send_conj = c_s[ord_s]
    scnt = np.bincount(d_s[ord_s], minlength=P).astype(int)
    sdispl = np.zeros(P, int)
    sdispl[1:] = np.cumsum(scnt[:-1])

    mine_r = (dst_owner == r)
    s_r = src_owner[mine_r]
    ord_r = np.argsort(s_r, kind='stable')
    recv_y = y_ext[mine_r][ord_r] - sy_r
    recv_x = x_ext[mine_r][ord_r]
    recv_z = z_ext[mine_r][ord_r]
    rcnt = np.bincount(s_r[ord_r], minlength=P).astype(int)
    rdispl = np.zeros(P, int)
    rdispl[1:] = np.cumsum(rcnt[:-1])

    route = (send_local_g, send_conj, scnt, sdispl,
             recv_y, recv_x, recv_z, rcnt, rdispl)
    _ug_fft_adj_route_cache[key] = route
    if len(_ug_fft_adj_route_cache) > _UG_FFT_ROUTE_CACHE_MAXSIZE:
        _ug_fft_adj_route_cache.popitem(last=False)
    return route


def _pw_to_ug_distributed(pw_arr, out_ug: UGArray,
                          periodic: bool = False) -> UGArray:
    """Distributed inverse FFT from distributed PWArray to distributed UGArray
    without rank-0 gather/scatter serialization."""
    pw = pw_arr.desc
    ug = out_ug.desc
    comm = ug.comm
    xp = pw_arr.xp
    assert comm.size == pw.comm.size and comm.size > 1
    assert pw_arr.dims == () and out_ug.dims == ()
    N0, N1, N2 = (int(x) for x in ug.size_c)
    is_real = np.issubdtype(pw.dtype, np.floating)
    Q2 = N2 // 2 + 1 if is_real else N2
    P = comm.size

    xbounds = _slab_bounds(
        N0, P,
        ug.decomp_cp[0]
        if (ug.parsize_c[1] == 1 and ug.parsize_c[2] == 1)
        else None)
    ybounds = _slab_bounds(N1, P)

    (send_local_g, send_conj, scnt, sdispl,
     recv_y, recv_x, recv_z, rcnt, rdispl) = _get_ug_fft_adjoint_route(
        (N0, N1, N2), ybounds, pw)

    if len(send_local_g) > 0:
        sbuf = xp.ascontiguousarray(pw_arr.data[xp.asarray(send_local_g)])
        if send_conj.any():
            cmask = xp.asarray(send_conj)
            sbuf[cmask] = sbuf[cmask].conj()
    else:
        sbuf = xp.empty(0, pw_arr.data.dtype)

    n_recv = int(rcnt.sum())
    rbuf = xp.empty(n_recv, pw_arr.data.dtype)
    _ug_alltoallv(comm, xp, sbuf, scnt, sdispl, rbuf, rcnt, rdispl)

    my_me = ybounds[comm.rank][1] - ybounds[comm.rank][0]
    yslab_k = xp.zeros((my_me, 1, N0, Q2), dtype=pw_arr.data.dtype)
    if n_recv > 0:
        yslab_k[xp.asarray(recv_y), 0,
                xp.asarray(recv_x), xp.asarray(recv_z)] = rbuf

    yslab_x = _local_ifft1(yslab_k, axis=2, xp=xp)
    xslab_q = _yslab_to_xslab(yslab_x, comm, xbounds, ybounds, N1, xp)
    xslab = _local_irfft2(xslab_q, (N1, N2), xp, is_real)
    out_ug.data[:] = _xslab_to_box(xslab, ug, xbounds, xp)[0]
    if not periodic and ug.kpt_c.any():
        out_ug.multiply_by_eikr()
    return out_ug


class UGDesc(Domain['UGArray']):
    def __init__(self,
                 *,
                 cell: ArrayLike1D | ArrayLike2D,  # bohr
                 size: ArrayLike1D,
                 pbc=(True, True, True),
                 zerobc=(False, False, False),
                 kpt: Vector | None = None,  # in units of reciprocal cell
                 comm: MPIComm = serial_comm,
                 decomp: Sequence[Sequence[int]] | None = None,
                 dtype=None):
        """Description of 3D uniform grid.

        parameters
        ----------
        cell:
            Unit cell given as three floats (orthorhombic grid), six floats
            (three lengths and the angles in degrees) or a 3x3 matrix
            (units: bohr).
        size:
            Number of grid points along axes.
        pbc:
            Periodic boundary conditions flag(s).
        zerobc:
            Zero-boundary conditions flag(s).  Skip first grid-point
            (assumed to be zero).
        comm:
            Communicator for domain-decomposition.
        kpt:
            K-point for Block-boundary conditions specified in units of the
            reciprocal cell.
        decomp:
            Decomposition of the domain.
        dtype:
            Data-type (float or complex).
        """
        self.size_c = np.array(size, int)
        if isinstance(zerobc, int):
            zerobc = (zerobc,) * 3
        self.zerobc_c = np.array(zerobc, bool)

        if decomp is None:
            gd = GridDescriptor(size, pbc_c=~self.zerobc_c, comm=comm)
            decomp = gd.n_cp
        self.decomp_cp = [np.asarray(d) for d in decomp]

        self.parsize_c = np.array([len(d_p) - 1 for d_p in self.decomp_cp])
        self.mypos_c = np.unravel_index(comm.rank, self.parsize_c)

        self.start_c = np.array([d_p[p]
                                 for d_p, p
                                 in zips(self.decomp_cp, self.mypos_c)])
        self.end_c = np.array([d_p[p + 1]
                               for d_p, p
                               in zips(self.decomp_cp, self.mypos_c)])
        self.mysize_c = self.end_c - self.start_c

        super().__init__(cell, pbc, kpt, comm, dtype)
        self.myshape = tuple(self.mysize_c)

        self.dv = self.volume / self.size_c.prod()

        self.itemsize = 8 if self.dtype == float else 16

        if (self.zerobc_c & self.pbc_c).any():
            raise ValueError('Bad boundary conditions')
        self._eikr_local_cache: dict[tuple, Array3D] = {}

    @property
    def size(self):
        """Size of uniform grid."""
        return self.size_c.copy()

    def global_shape(self) -> tuple[int, ...]:
        """Actual size of uniform grid."""
        return tuple(self.size_c - self.zerobc_c)

    def __repr__(self):
        if self.zerobc_c.any():
            zbc = f'zerobc={self.zerobc_c.astype(int).tolist()}, '
        else:
            zbc = ''
        return super().__repr__().replace(
            'Domain(',
            f'UGDesc(size={self.size_c.tolist()}, ' +
            zbc)

    def _short_string(self, global_shape):
        return f'Uniform wave function grid shape: {global_shape}'

    @cached_property
    def phase_factor_cd(self):
        """Phase factor for block-boundary conditions."""
        delta_d = np.array([-1, 1])
        disp_cd = np.empty((3, 2))
        for pos, pbc, size, disp_d in zips(self.mypos_c, self.pbc_c,
                                           self.parsize_c, disp_cd):
            disp_d[:] = -((pos + delta_d) // size)
        return np.exp(2j * np.pi *
                      disp_cd *
                      self.kpt_c[:, np.newaxis])

    def new(self,
            *,
            kpt=None,
            dtype=None,
            comm: MPIComm | Literal['inherit'] | None = 'inherit',
            size=None,
            pbc=None,
            zerobc=None,
            decomp=None,
            _lazy=False) -> UGDesc:
        """Create new uniform grid description."""
        reuse_decomp = (decomp is None and comm == 'inherit' and
                        size is None and pbc is None and zerobc is None)
        if reuse_decomp:
            decomp = self.decomp_cp
        comm = self.comm if comm == 'inherit' else comm
        return UGDesc(cell=self.cell_cv,
                      size=self.size_c if size is None else size,
                      pbc=self.pbc_c if pbc is None else pbc,
                      zerobc=self.zerobc_c if zerobc is None else zerobc,
                      kpt=(self.kpt_c if self.kpt_c.any() else None)
                      if kpt is None else kpt,
                      comm=comm or serial_comm,
                      decomp=decomp,
                      dtype=self.dtype if dtype is None else dtype)

    def empty(self,
              dims: int | tuple[int, ...] = (),
              comm: MPIComm = serial_comm,
              xp=np) -> UGArray:
        """Create new UGArray object.

        parameters
        ----------
        dims:
            Extra dimensions.
        comm:
            Distribute dimensions along this communicator.
        """
        return UGArray(self, dims, comm, xp=xp)

    def from_data(self, data: np.ndarray) -> UGArray:
        return UGArray(self, data.shape[:-3], data=data)

    def blocks(self, data: np.ndarray):
        """Yield views of blocks of data."""
        s0, s1, s2 = self.parsize_c
        d0_p, d1_p, d2_p = (d_p - d_p[0] for d_p in self.decomp_cp)
        for p0 in range(s0):
            b0, e0 = d0_p[p0:p0 + 2]
            for p1 in range(s1):
                b1, e1 = d1_p[p1:p1 + 2]
                for p2 in range(s2):
                    b2, e2 = d2_p[p2:p2 + 2]
                    yield data[..., b0:e0, b1:e1, b2:e2]

    def xyz(self) -> Array4D:
        """Create array of (x, y, z) coordinates."""
        indices_Rc = np.indices(self.mysize_c).transpose((1, 2, 3, 0))
        indices_Rc += self.start_c
        return indices_Rc @ (self.cell_cv.T / self.size_c).T

    def atom_centered_functions(self,
                                functions,
                                positions,
                                *,
                                qspiral_v=None,
                                atomdist=None,
                                integrals=None,
                                save_memory=True,
                                cut=False,
                                xp=None):
        """Create UGAtomCenteredFunctions object."""
        assert qspiral_v is None
        return UGAtomCenteredFunctions(functions,
                                       positions,
                                       self,
                                       atomdist=atomdist,
                                       integrals=integrals,
                                       cut=cut,
                                       xp=xp)

    def transformer(self, other: UGDesc, stencil_range=3, xp=np):
        """Create transformer from one grid to another.

        (for interpolation and restriction).
        """
        from gpaw.transformers import Transformer

        t = Transformer(self._gd, other._gd, nn=stencil_range, xp=xp)
        apply = t.apply
        t_dtype = getattr(t, 'dtype', None)

        def transform(functions, out=None):
            if out is None:
                out = other.empty(functions.dims, functions.comm, xp=xp)
            if (functions.dims
                    and functions.data.flags.c_contiguous
                    and out.data.flags.c_contiguous):
                in_4d = functions.data.reshape(
                    (-1,) + functions.data.shape[-3:])
                out_4d = out.data.reshape((-1,) + out.data.shape[-3:])
                if (in_4d.shape[0] > 0
                        and (t_dtype is None
                             or (in_4d.dtype == t_dtype
                                 and out_4d.dtype == t_dtype))):
                    if xp is not np and not cupy_is_fake:
                        pad = 2 * stencil_range
                        padded_points = max(
                            int(np.prod(np.asarray(self._gd.n_c) + pad)),
                            int(np.prod(np.asarray(other._gd.n_c) + pad)))
                        B = max(
                            1,
                            min(in_4d.shape[0],
                                (256 * 1024**2) // max(
                                    1, 17 * padded_points *
                                    in_4d.dtype.itemsize)))
                        if self._gd.comm.size > 1:
                            B = int(self._gd.comm.min_scalar(B))
                        for b0 in range(0, in_4d.shape[0], B):
                            b1 = min(b0 + B, in_4d.shape[0])
                            apply(in_4d[b0:b1], out_4d[b0:b1])
                    else:
                        apply(in_4d, out_4d)
                    return out
            if not functions.dims:
                pairs = [(functions.data, out.data)]
            else:
                pairs = [(functions.data[idx], out.data[idx])
                         for idx in np.ndindex(functions.mydims)]
            for inp, outp in pairs:
                if t_dtype is None or (inp.flags.c_contiguous
                                       and outp.flags.c_contiguous
                                       and inp.dtype == t_dtype
                                       and outp.dtype == t_dtype):
                    apply(inp, outp)
                else:
                    if (np.iscomplexobj(inp)
                            and not np.iscomplexobj(
                                np.empty(0, dtype=t_dtype))):
                        raise TypeError(
                            f'Transformer with dtype={t_dtype} cannot '
                            f'transform complex array of dtype={inp.dtype}')
                    inp_c = (inp if inp.dtype == t_dtype
                             else inp.astype(t_dtype))
                    if not inp_c.flags.c_contiguous:
                        inp_c = xp.ascontiguousarray(inp_c)
                    if outp.flags.c_contiguous and outp.dtype == t_dtype:
                        apply(inp_c, outp)
                    else:
                        tmp_out = xp.empty(outp.shape, dtype=t_dtype)
                        apply(inp_c, tmp_out)
                        outp[:] = tmp_out
            return out

        return transform

    def eikr(self, kpt_c: Vector | None = None, xp=np) -> Array3D:
        """Plane wave.

        :::
               _ _
              ik.r
             e

        Parameters
        ----------
        kpt_c:
            k-point in units of the reciprocal cell.  Defaults to the
            UGDesc objects own k-point.
        """
        if kpt_c is None:
            kpt_c = self.kpt_c
        kpt_key = tuple(float(x) for x in kpt_c)
        local_key = (kpt_key, xp is np)
        arr = self._eikr_local_cache.get(local_key)
        if arr is not None:
            return arr

        global_key = (
            tuple(int(s) for s in self.size_c),
            tuple(int(s) for s in self.start_c),
            tuple(int(s) for s in self.end_c),
            kpt_key,
            xp is np,
            cupy_is_fake)
        arr = _eikr_cache.get(global_key)
        if arr is None:
            e0 = np.exp((2j * pi * kpt_c[0] / self.size_c[0]) *
                        np.arange(self.start_c[0], self.end_c[0]))
            e1 = np.exp((2j * pi * kpt_c[1] / self.size_c[1]) *
                        np.arange(self.start_c[1], self.end_c[1]))
            e2 = np.exp((2j * pi * kpt_c[2] / self.size_c[2]) *
                        np.arange(self.start_c[2], self.end_c[2]))
            arr = as_xp(e0[:, None, None] * e1[None, :, None] *
                        e2[None, None, :], xp)
            _eikr_cache[global_key] = arr
            if len(_eikr_cache) > _EIKR_CACHE_MAXSIZE:
                _eikr_cache.popitem(last=False)
        else:
            _eikr_cache.move_to_end(global_key)
        self._eikr_local_cache[local_key] = arr
        return arr

    @property
    def _gd(self):
        # Make sure gd can be pickled (in serial):
        comm = self.comm if self.comm.size > 1 else serial_comm

        return GridDescriptor(self.size_c,
                              cell_cv=self.cell_cv,
                              pbc_c=~self.zerobc_c,
                              comm=comm,
                              parsize_c=[len(d_p) - 1
                                         for d_p in self.decomp_cp])

    @classmethod
    def from_cell_and_grid_spacing(cls,
                                   cell: ArrayLike1D | ArrayLike2D,
                                   grid_spacing: float,
                                   pbc=(True, True, True),
                                   kpt: Vector | None = None,
                                   comm: MPIComm = serial_comm,
                                   dtype=None) -> UGDesc:
        """Create UGDesc from grid-spacing."""
        domain: Domain = Domain(cell, pbc, kpt, comm, dtype)
        return domain.uniform_grid_with_grid_spacing(grid_spacing)

    def fft_plans(self,
                  flags: int = fftw.MEASURE,
                  xp=np,
                  dtype=None,
                  blocksize: int | None = None) -> fftw.FFTPlans:
        """Create FFTW-plans."""
        if dtype is None:
            dtype = self.dtype
        if self.comm.rank == 0:
            return fftw.create_plans(self.size_c, dtype, flags, xp=xp,
                                     blocksize=blocksize)
        else:
            return fftw.create_plans([0, 0, 0], dtype, xp=xp,
                                     blocksize=blocksize)

    def ranks_from_fractional_positions(self,
                                        relpos_ac: Array2D) -> Array1D:
        rank_ac = np.floor(relpos_ac * self.parsize_c).astype(int)
        if (rank_ac < 0).any() or (rank_ac >= self.parsize_c).any():
            raise ValueError('Positions outside cell!')
        return np.ravel_multi_index(rank_ac.T, self.parsize_c)  # type: ignore

    def ekin_max(self) -> float:
        """Maximum value of ekin so that all 0.5 * G^2 < ekin.

        In 1D, this will be 0.5*(pi/h)^2 where h is the grid-spacing.
        """
        # Height of reciprocal cell (squared):
        b2_c = np.pi**2 / (self.cell_cv**2).sum(1)
        return 0.5 * (self.size_c**2 * b2_c).min()

    def gradient_operator(self,
                          v: int,
                          *,
                          scale=1.0,
                          n=1,
                          xp=np):
        return Gradient(self._gd, v,
                        scale=scale, n=n, dtype=self.dtype, xp=xp)


class UGArray(XArray[UGDesc]):
    def __init__(self,
                 grid: UGDesc,
                 dims: int | tuple[int, ...] = (),
                 comm: MPIComm = serial_comm,
                 data: np.ndarray | None = None,
                 xp=None):
        """Object for storing function(s) on a uniform grid.

        parameters
        ----------
        grid:
            Description of uniform grid.
        dims:
            Extra dimensions.
        comm:
            Distribute dimensions along this communicator.
        data:
            Data array for storage.
        """
        XArray. __init__(self, dims, grid.myshape,
                         comm, grid.comm, data, grid.dv,
                         grid.dtype, xp)
        self.desc = grid

    def __repr__(self):
        txt = f'UGArray(grid={self.desc}, dims={self.dims}'
        if self.comm.size > 1:
            txt += f', comm={self.comm.rank}/{self.comm.size}'
        if self.xp is not np:
            txt += ', xp=cp'
        return txt + ')'

    def new(self, data=None, zeroed=False, dims=None):
        """Create new UniforGridFunctions object of same kind.

        Parameters
        ----------
        data:
            Array to use for storage.
        zeroed:
            If True, set data to zero.
        dims:
            Extra dimensions (bands, spin, etc.), required if
            data does not fit the full array.
        """
        if dims:
            assert data is not None
        else:
            dims = self.dims
        if data is None:
            data = self.xp.empty_like(self.data)

        f_xR = UGArray(self.desc, dims, self.comm, data)
        if zeroed:
            f_xR.data[:] = 0.0
        return f_xR

    def __getitem__(self, index):
        if self.xp is not np:
            if isinstance(index, np.ndarray):
                index = self.xp.asarray(index)
            elif isinstance(index, tuple):
                index = tuple(
                    self.xp.asarray(i) if isinstance(i, np.ndarray) else i
                    for i in index)
        data = self.data[index]
        return UGArray(data=data,
                       dims=data.shape[:-3],
                       grid=self.desc)

    def __imul__(self,
                 other: float | np.ndarray | UGArray
                 ) -> UGArray:
        if isinstance(other, float):
            self.data *= other
            return self
        if isinstance(other, UGArray):
            other = other.data
        assert other.shape[-3:] == self.data.shape[-3:]
        self.data *= other
        return self

    def __mul__(self,
                other: float | np.ndarray | UGArray
                ) -> UGArray:
        result = self.new(data=self.data.copy())
        result *= other
        return result

    def _arrays(self):
        return self.data.reshape((-1,) + self.data.shape[-3:])

    def xy(self, *axes: int | None) -> tuple[Array1D, Array1D]:
        """Extract x, y values along line.

        Useful for plotting::

          x, y = grid.xy(0, ..., 0)
          plt.plot(x, y)
        """
        assert len(axes) == 3 + len(self.dims)
        index = tuple([slice(0, None) if axis is None else axis
                       for axis in axes])
        y = self.data[index]  # type: ignore
        c = axes[-3:].index(...)
        grid = self.desc
        dx = (grid.cell_cv[c]**2).sum()**0.5 / grid.size_c[c]
        x = np.arange(grid.start_c[c], grid.end_c[c]) * dx
        return x, as_np(y)

    def to_complex(self) -> UGArray:
        """Return a copy with dtype=complex."""
        c = self.desc.new(dtype=complex).empty()
        c.data[:] = self.data
        return c

    def scatter_from(self, data: np.ndarray | UGArray | None = None) -> None:
        """Scatter data from rank-0 to all ranks."""
        if isinstance(data, UGArray):
            data = data.data

        comm = self.desc.comm
        if comm.size == 1:
            self.data[:] = data
            return

        if comm.rank != 0:
            comm.receive(self.data, 0, 42)
            return

        requests = []
        assert isinstance(data, self.xp.ndarray)
        for rank, block in enumerate(self.desc.blocks(data)):
            if rank != 0:
                block = block.copy()
                request = comm.send(block, rank, 42, False)
                # Remember to store a reference to the
                # send buffer (block) so that is isn't
                # deallocated:
                requests.append((request, block))
            else:
                self.data[:] = block

        for request, _ in requests:
            comm.wait(request)

    def gather(self, out=None, broadcast=False):
        """Gather data from all ranks to rank-0."""
        assert out is None
        comm = self.desc.comm
        if comm.size == 1:
            return self

        if broadcast or comm.rank == 0:
            grid = self.desc.new(comm=serial_comm)
            out = grid.empty(self.dims, comm=self.comm, xp=self.xp)

        if comm.rank != 0:
            # There can be several sends before the corresponding receives
            # are posted, so use synchronous send here
            comm.ssend(self.data, 0, 301)
            if broadcast:
                comm.broadcast(out.data, 0)
                return out
            return

        # Put the subdomains from the slaves into the big array
        # for the whole domain:
        for rank, block in enumerate(self.desc.blocks(out.data)):
            if rank != 0:
                buf = self.xp.empty_like(block)
                comm.receive(buf, rank, 301)
                block[:] = buf
            else:
                block[:] = self.data

        if broadcast:
            comm.broadcast(out.data, 0)

        return out

    def fft(self, plan=None, pw=None, out=None):
        r"""Do FFT.

        Returns:
            PWArray with values
        :::
                          _ _
           _    1  / _  -iG.r   _
         C(G) = -- |dr e      f(r),
                Ω  /

        where `C(\bG)` are the plane wave coefficients and Ω is the cell
        volume.

        Parameters
        ----------
        plan:
            Plan for FFT.
        pw:
            Target PW description.
        out:
            Target PWArray object.
        """
        assert not self.desc.zerobc_c.any()
        if plan:
            assert plan.xp is self.xp
        if out is None:
            assert pw is not None
            out = pw.empty(dims=self.dims, xp=self.xp)
        else:
            pw = out.desc
        assert self.desc.comm.size == pw.comm.size
        if pw.dtype != self.desc.dtype:
            raise TypeError(
                f'Type mismatch: {self.desc.dtype} -> {pw.dtype}')
        if self.desc.comm.size > 1:
            xp = self.xp
            comm = self.desc.comm
            P = comm.size
            N0, N1, N2 = (int(x) for x in self.desc.size_c)
            is_real = np.issubdtype(self.desc.dtype, np.floating)
            in_flat = self._arrays()
            out_flat = out._arrays()
            B = len(in_flat)
            if B == 0:
                return out
            xbounds = _slab_bounds(
                N0, P,
                self.desc.decomp_cp[0]
                if (self.desc.parsize_c[1] == 1 and
                    self.desc.parsize_c[2] == 1)
                else None)
            ybounds = _slab_bounds(N1, P)

            xslab = _box_to_xslab(in_flat, self.desc, xbounds, xp)
            xslab_q = _local_rfft2(xslab, xp, is_real)
            yslab = _xslab_to_yslab(xslab_q, comm, xbounds, ybounds, N0, xp)
            yslab_q = _local_fft1(yslab, axis=2, xp=xp)

            (send_y, send_x, send_z, scnt, sdispl,
             recv_local_idx, rcnt, rdispl) = _get_ug_fft_route(
                (N0, N1, N2), ybounds, pw)

            if len(send_y) > 0:
                sy_idx = xp.asarray(send_y)
                sx_idx = xp.asarray(send_x)
                sz_idx = xp.asarray(send_z)
                sbuf = xp.ascontiguousarray(yslab_q[sy_idx, :, sx_idx, sz_idx])
            else:
                sbuf = xp.empty((0, B), yslab_q.dtype)
            n_recv = int(rcnt.sum())
            rbuf = xp.empty((n_recv, B), yslab_q.dtype)
            _ug_alltoallv(comm, xp, sbuf, scnt * B, sdispl * B,
                          rbuf, rcnt * B, rdispl * B)
            if n_recv > 0:
                out_flat[:, xp.asarray(recv_local_idx)] = (
                    rbuf.T * (1.0 / (N0 * N1 * N2)))
            return out

        if self.desc.comm.rank == 0:
            plan = plan or self.desc.fft_plans(xp=self.xp)
            for i, o in zip(self.flat(), out.flat()):
                coefs = plan.fft_sphere(i.data, pw)
                o.scatter_from(coefs)
        else:
            for o in out.flat():
                o.scatter_from(None)

        return out

    def norm2(self,
              kind: str = 'normal',
              weights: np.ndarray | None = None,
              skip_sum=False):
        """Calculate integral over cell of absolute value squared.

        :::

         /   _  2 _
         ||a(r)| dr
         /
        """
        if not kind == 'normal':
            raise NotImplementedError

        xp = self.xp
        arrays_xR = self._arrays()
        n = len(arrays_xR)
        if n == 0:
            result = xp.zeros(self.mydims, dtype=float)
            if not skip_sum:
                self.desc.comm.sum(result)
            return result
        a_xR = arrays_xR.reshape((n, -1))
        if np.issubdtype(a_xR.dtype, np.complexfloating):
            if a_xR.flags.c_contiguous:
                fdt = np.float32 if a_xR.dtype == np.complex64 else np.float64
                a_f = a_xR.view(fdt)
                norm_x = xp.einsum('nr, nr -> n', a_f, a_f)
            else:
                norm_x = ((a_xR.real * a_xR.real).sum(axis=1) +
                          (a_xR.imag * a_xR.imag).sum(axis=1))
        else:
            if a_xR.flags.c_contiguous:
                norm_x = xp.einsum('nr, nr -> n', a_xR, a_xR)
            else:
                norm_x = (a_xR * a_xR).sum(axis=1)
        result = (norm_x * float(self.desc.dv)).reshape(self.mydims)
        if not skip_sum:
            self.desc.comm.sum(result)
        return result

    def integrate(self, other=None, skip_sum=False):
        """Integral of self or self times cc(other)."""
        if other is not None:
            assert self.desc.dtype == other.desc.dtype
            a_xR = self._arrays()
            b_yR = other._arrays()
            a_xR = a_xR.reshape((len(a_xR), -1))
            b_yR = b_yR.reshape((len(b_yR), -1))
            result = (a_xR @ b_yR.T.conj()).reshape(self.dims + other.dims)
        else:
            # Make sure we have an array and not a scalar!
            result = self.xp.asarray(self.data.sum(axis=(-3, -2, -1)))

        if not skip_sum:
            self.desc.comm.sum(result)
        if result.ndim == 0:
            result = result.item()  # convert to scalar
        return result * self.desc.dv

    def to_pbc_grid(self):
        """Convert to UniformGrid with ``pbc=(True, True, True)``."""
        if not self.desc.zerobc_c.any():
            return self
        grid = self.desc.new(zerobc=False)
        new = grid.empty(self.dims, xp=self.xp)
        new.data[:] = 0.0
        *_, i, j, k = self.data.shape
        new.data[..., -i:, -j:, -k:] = self.data
        return new

    def from_pbc_grid(self, pbc_array):
        """Undo ``to_pbc_grid``."""
        *_, i, j, k = self.data.shape
        self.data[:] = pbc_array.data[..., -i:, -j:, -k:]

    def multiply_by_eikr(self, kpt_c: Vector | None = None) -> None:
        """Multiply by `exp(ik.r)`."""
        if kpt_c is None:
            kpt_c = self.desc.kpt_c
        else:
            kpt_c = np.asarray(kpt_c)
        if kpt_c.any():
            self.data *= self.desc.eikr(kpt_c, xp=self.xp)

    def interpolate(self,
                    *,
                    plan1: fftw.FFTPlans | None = None,
                    plan2: fftw.FFTPlans | None = None,
                    grid: UGDesc | None = None,
                    out: UGArray | None = None,
                    pw_out=None) -> UGArray:
        """Interpolate to finer grid.

        Parameters
        ----------
        plan1:
            Plan for FFT (course grid).
        plan2:
            Plan for inverse FFT (fine grid).
        grid:
            Target grid.
        out:
            Target UGArray object.
        """
        if out is None:
            if grid is None:
                raise ValueError('Please specify "grid" or "out".')
            out = grid.empty(self.dims, xp=self.xp)

        if out.desc.zerobc_c.any() or self.desc.zerobc_c.any():
            raise ValueError('Grids must have zerobc=False!')

        size1_c = self.desc.size_c
        size2_c = out.desc.size_c
        if (size2_c <= size1_c).any():
            raise ValueError('Too few points in target grid!')

        if self.desc.comm.size > 1:
            assert out.desc.comm.size == self.desc.comm.size
            xp = self.xp
            comm = self.desc.comm
            P = comm.size
            N0, N1, N2 = (int(x) for x in size1_c)
            M0, M1, M2 = (int(x) for x in size2_c)
            is_real = np.issubdtype(self.desc.dtype, np.floating)
            e0, e1, e2 = (int(x) for x in (1 - size1_c % 2))
            h0, h1, h2 = (int(x) for x in (size1_c // 2))
            Q2_N = N2 // 2 + 1 if is_real else N2
            Q2_M = M2 // 2 + 1 if is_real else M2

            in_arr = self
            kpt_c = self.desc.kpt_c
            if kpt_c.any():
                in_arr = self.copy()
                in_arr.data *= self.desc.eikr(-kpt_c, xp=xp)
            in_flat = in_arr._arrays()
            out_flat = out._arrays()
            B = len(in_flat)
            if B == 0:
                return out

            xbounds1 = _slab_bounds(
                N0, P,
                self.desc.decomp_cp[0]
                if (self.desc.parsize_c[1] == 1 and
                    self.desc.parsize_c[2] == 1)
                else None)
            xbounds2 = _slab_bounds(
                M0, P,
                out.desc.decomp_cp[0]
                if (out.desc.parsize_c[1] == 1 and
                    out.desc.parsize_c[2] == 1)
                else None)
            ybounds = _slab_bounds(N1, P)

            # Chunk along band axis B to cap fine-grid scratch RAM (~32 MiB):
            itemsize = np.dtype(
                np.complex64 if self.desc.dtype in (np.float32, np.complex64)
                else np.complex128).itemsize
            bytes_per_band = max(1, (M0 * M1 * Q2_M // max(1, P)) * itemsize)
            chunk_b = max(1, min(B, (32 * 1024**2) // bytes_per_band))
            has_plan1 = bool(comm.sum_scalar(int(plan1 is not None)))

            for b0 in range(0, B, chunk_b):
                b1 = min(b0 + chunk_b, B)
                nb = b1 - b0
                # 1) Coarse box -> X-slab -> 2D FFT along (y, z)
                xslab1 = _box_to_xslab(
                    in_flat[b0:b1], self.desc, xbounds1, xp)
                xslab1_q = _local_rfft2(xslab1, xp, is_real)
                # 2) X-slab -> Y-slab (coarse data) -> 1D FFT along x
                yslab1_q = _xslab_to_yslab(
                    xslab1_q, comm, xbounds1, ybounds, N0, xp)
                yslab1_k = _local_fft1(yslab1_q, axis=2, xp=xp)

                # Backward-compatibility with callers (e.g. PW pot_calc) that
                # inspect plan1.tmp_Q on rank 0 after interpolate(plan1=...).
                my_me = yslab1_k.shape[0]
                if pw_out is not None:
                    (send_y, send_x, send_z, scnt, sdispl,
                     recv_local_idx, rcnt, rdispl) = _get_ug_fft_route(
                        (N0, N1, N2), ybounds, pw_out.desc)
                    if len(send_y) > 0:
                        sbuf_pw = xp.ascontiguousarray(
                            yslab1_k[xp.asarray(send_y), :,
                                     xp.asarray(send_x), xp.asarray(send_z)])
                    else:
                        sbuf_pw = xp.empty((0, nb), yslab1_k.dtype)
                    n_recv_pw = int(rcnt.sum())
                    rbuf_pw = xp.empty((n_recv_pw, nb), yslab1_k.dtype)
                    _ug_alltoallv(comm, xp, sbuf_pw, scnt * nb, sdispl * nb,
                                  rbuf_pw, rcnt * nb, rdispl * nb)
                    if n_recv_pw > 0:
                        inv_n = 1.0 / (N0 * N1 * N2)
                        pw_flat = pw_out._arrays()
                        pw_flat[b0:b1, xp.asarray(recv_local_idx)] += (
                            rbuf_pw.T * inv_n)
                elif has_plan1 and b1 == B:
                    sbuf_p = xp.ascontiguousarray(yslab1_k[:, -1, :, :])
                    scnt_p = np.zeros(P, int)
                    scnt_p[0] = my_me * N0 * Q2_N
                    sdispl_p = np.zeros(P, int)
                    if comm.rank == 0:
                        rcnt_p = np.array(
                            [(ey_q - sy_q) * N0 * Q2_N
                             for sy_q, ey_q in ybounds], int)
                        rdispl_p = np.array(
                            [sy_q * N0 * Q2_N for sy_q, _ in ybounds], int)
                        rbuf_p = xp.empty(N1 * N0 * Q2_N, yslab1_k.dtype)
                    else:
                        rcnt_p = np.zeros(P, int)
                        rdispl_p = np.zeros(P, int)
                        rbuf_p = xp.empty(0, yslab1_k.dtype)
                    _ug_alltoallv(comm, xp, sbuf_p, scnt_p, sdispl_p,
                                  rbuf_p, rcnt_p, rdispl_p)
                    if (comm.rank == 0 and plan1 is not None and
                            plan1.tmp_Q.size > 0):
                        q3 = xp.ascontiguousarray(
                            xp.moveaxis(rbuf_p.reshape((N1, N0, Q2_N)), 0, 1))
                        if plan1.tmp_Q.ndim == 3:
                            plan1.tmp_Q[:] = q3
                        else:
                            plan1.tmp_Q[0] = q3

                # 3) Zero-pad / Nyquist-split along x (N0 -> M0) on Y-slab
                yslab2_k = xp.zeros(
                    (my_me, nb, M0, Q2_N), dtype=yslab1_k.dtype)
                yslab2_k[:, :, :h0 + 1, :] = yslab1_k[:, :, :h0 + 1, :]
                if h0 > 0:
                    yslab2_k[:, :, M0 - h0:M0, :] = (
                        yslab1_k[:, :, N0 - h0:N0, :])
                if e0:
                    yslab2_k[:, :, h0, :] *= 0.5
                    yslab2_k[:, :, M0 - h0, :] *= 0.5

                # 4) 1D IFFT along x -> Y-slab -> X-slab (mx2, N1, Q2_N)
                yslab2_x = _local_ifft1(yslab2_k, axis=2, xp=xp)
                xslab2_yzq = _yslab_to_xslab(
                    yslab2_x, comm, xbounds2, ybounds, N1, xp)

                # 5) Zero-pad / Nyquist-split along (y, z) on fine X-slab
                mx2_me = xslab2_yzq.shape[1]
                xslab2_fq = xp.zeros(
                    (nb, mx2_me, M1, Q2_M), dtype=xslab2_yzq.dtype)
                s1_list = [(slice(0, h1 + 1), slice(0, h1 + 1))]
                if h1 > 0:
                    s1_list.append((slice(M1 - h1, M1), slice(N1 - h1, N1)))
                s2_list = [(slice(0, h2 + 1), slice(0, h2 + 1))]
                if not is_real and h2 > 0:
                    s2_list.append((slice(M2 - h2, M2), slice(N2 - h2, N2)))
                for b1s, a1s in s1_list:
                    for b2s, a2s in s2_list:
                        xslab2_fq[:, :, b1s, b2s] = xslab2_yzq[:, :, a1s, a2s]
                if e1:
                    xslab2_fq[:, :, h1, :] *= 0.5
                    xslab2_fq[:, :, M1 - h1, :] *= 0.5
                if is_real:
                    if e2:
                        xslab2_fq[:, :, :, h2] *= 0.5
                else:
                    if e2:
                        xslab2_fq[:, :, :, h2] *= 0.5
                        xslab2_fq[:, :, :, M2 - h2] *= 0.5

                # 6) 2D IFFT along (y, z) -> fine X-slab -> fine box
                xslab2 = _local_irfft2(xslab2_fq, (M1, M2), xp, is_real)
                out_flat[b0:b1] = _xslab_to_box(xslab2, out.desc, xbounds2, xp)
            out_flat *= (1.0 / (N0 * N1 * N2))
            out.multiply_by_eikr()
            return out

        plan1 = plan1 or self.desc.fft_plans(xp=self.xp)
        plan2 = plan2 or out.desc.fft_plans(xp=self.xp)

        if self.dims:
            for input, output in zips(self.flat(), out.flat()):
                input.interpolate(plan1=plan1, plan2=plan2, out=output)
            return out

        plan1.tmp_R[:] = self.data
        kpt_c = self.desc.kpt_c
        if kpt_c.any():
            plan1.tmp_R *= self.desc.eikr(-kpt_c, xp=self.xp)
        plan1.fft()

        a_Q = plan1.tmp_Q
        b_Q = plan2.tmp_Q

        is_real = np.issubdtype(self.desc.dtype, np.floating)
        e0, e1, e2 = 1 - size1_c % 2  # even or odd size
        h0, h1, h2 = size1_c // 2
        N0, N1, N2 = (int(x) for x in size1_c)
        M0, M1, M2 = (int(x) for x in size2_c)
        h0, h1, h2 = int(h0), int(h1), int(h2)
        e0, e1, e2 = int(e0), int(e1), int(e2)

        s0_list = [(slice(0, h0 + 1), slice(0, h0 + 1))]
        if h0 > 0:
            s0_list.append((slice(M0 - h0, M0), slice(N0 - h0, N0)))
        s1_list = [(slice(0, h1 + 1), slice(0, h1 + 1))]
        if h1 > 0:
            s1_list.append((slice(M1 - h1, M1), slice(N1 - h1, N1)))
        s2_list = [(slice(0, h2 + 1), slice(0, h2 + 1))]
        if not is_real and h2 > 0:
            s2_list.append((slice(M2 - h2, M2), slice(N2 - h2, N2)))

        b_Q[:] = 0.0
        for b0s, a0s in s0_list:
            for b1s, a1s in s1_list:
                for b2s, a2s in s2_list:
                    b_Q[b0s, b1s, b2s] = a_Q[a0s, a1s, a2s]

        if e0:
            b_Q[h0] *= 0.5
            b_Q[M0 - h0] *= 0.5
        if e1:
            b_Q[:, h1] *= 0.5
            b_Q[:, M1 - h1] *= 0.5
        if is_real:
            if e2:
                b_Q[:, :, h2] *= 0.5
        else:
            if e2:
                b_Q[:, :, h2] *= 0.5
                b_Q[:, :, M2 - h2] *= 0.5

        plan2.ifft()
        out.data[:] = plan2.tmp_R
        out.data *= (1.0 / self.data.size)
        out.multiply_by_eikr()
        return out

    def fft_restrict(self,
                     plan1: fftw.FFTPlans | None = None,
                     plan2: fftw.FFTPlans | None = None,
                     grid: UGDesc | None = None,
                     out: UGArray | None = None) -> UGArray:
        """Restrict to coarser grid.

        Parameters
        ----------
        plan1:
            Plan for FFT.
        plan2:
            Plan for inverse FFT.
        grid:
            Target grid.
        out:
            Target UGArray object.
        """
        if out is None:
            if grid is None:
                raise ValueError('Please specify "grid" or "out".')
            out = grid.empty(self.dims, xp=self.xp)
        if grid is None:
            grid = out.desc

        if out.desc.zerobc_c.any() or self.desc.zerobc_c.any():
            raise ValueError('Grids must have zerobc=False!')

        if (grid.size_c == self.desc.size_c).all():
            out.data[:] = self.data
            return out

        if self.desc.comm.size > 1:
            assert out.desc.comm.size == self.desc.comm.size
            xp = self.xp
            comm = self.desc.comm
            P = comm.size
            size1_c = self.desc.size_c
            size2_c = out.desc.size_c
            M0, M1, M2 = (int(x) for x in size1_c)
            N0, N1, N2 = (int(x) for x in size2_c)
            is_real = np.issubdtype(self.desc.dtype, np.floating)
            e0, e1, e2 = (int(x) for x in (1 - size2_c % 2))
            h0, h1, h2 = (int(x) for x in (size2_c // 2))
            Q2_N = N2 // 2 + 1 if is_real else N2

            in_flat = self._arrays()
            out_flat = out._arrays()
            B = len(in_flat)
            if B == 0:
                return out

            xbounds1 = _slab_bounds(
                M0, P,
                self.desc.decomp_cp[0]
                if (self.desc.parsize_c[1] == 1 and
                    self.desc.parsize_c[2] == 1)
                else None)
            xbounds2 = _slab_bounds(
                N0, P,
                out.desc.decomp_cp[0]
                if (out.desc.parsize_c[1] == 1 and
                    out.desc.parsize_c[2] == 1)
                else None)
            ybounds = _slab_bounds(N1, P)

            # 1) Fine box -> fine X-slab -> 2D FFT along (y, z)
            xslab1 = _box_to_xslab(in_flat, self.desc, xbounds1, xp)
            xslab1_fq = _local_rfft2(xslab1, xp, is_real)

            # 2) Fold Nyquist and restrict (y, z) on X-slab before transpose
            if e1:
                xslab1_fq[:, :, M1 - h1, :] += xslab1_fq[:, :, h1, :]
                xslab1_fq[:, :, M1 - h1, :] *= 0.5
            if not is_real and e2:
                xslab1_fq[:, :, :, M2 - h2] += xslab1_fq[:, :, :, h2]
                xslab1_fq[:, :, :, M2 - h2] *= 0.5

            mx1_me = xslab1_fq.shape[1]
            xslab1_cq = xp.empty((B, mx1_me, N1, Q2_N), dtype=xslab1_fq.dtype)
            r1_list = [(slice(0, h1 + 1 - e1), slice(0, h1 + 1 - e1))]
            if h1 > 0:
                r1_list.append((slice(N1 - h1, N1), slice(M1 - h1, M1)))
            if is_real:
                r2_list = [(slice(0, h2 + 1), slice(0, h2 + 1))]
            else:
                r2_list = [(slice(0, h2 + 1 - e2), slice(0, h2 + 1 - e2))]
                if h2 > 0:
                    r2_list.append((slice(N2 - h2, N2), slice(M2 - h2, M2)))
            for a1s, b1s in r1_list:
                for a2s, b2s in r2_list:
                    xslab1_cq[:, :, a1s, a2s] = xslab1_fq[:, :, b1s, b2s]

            # 3) Transpose -> Y-slab (M0, my_me, Q2_N) -> 1D FFT along x
            yslab1_cq = _xslab_to_yslab(
                xslab1_cq, comm, xbounds1, ybounds, M0, xp)
            yslab1_k = _local_fft1(yslab1_cq, axis=2, xp=xp)

            # 4) Fold Nyquist and restrict x (M0 -> N0) on Y-slab
            if e0:
                yslab1_k[:, :, M0 - h0, :] += yslab1_k[:, :, h0, :]
                yslab1_k[:, :, M0 - h0, :] *= 0.5
            my_me = yslab1_k.shape[0]
            yslab2_k = xp.empty((my_me, B, N0, Q2_N), dtype=yslab1_k.dtype)
            yslab2_k[:, :, :h0 + 1 - e0, :] = yslab1_k[:, :, :h0 + 1 - e0, :]
            if h0 > 0:
                yslab2_k[:, :, N0 - h0:N0, :] = (
                    yslab1_k[:, :, M0 - h0:M0, :])

            # 5) 1D IFFT along x -> coarse X-slab -> 2D IFFT -> coarse box
            yslab2_x = _local_ifft1(yslab2_k, axis=2, xp=xp)
            xslab2_cq = _yslab_to_xslab(
                yslab2_x, comm, xbounds2, ybounds, N1, xp)
            xslab2 = _local_irfft2(xslab2_cq, (N1, N2), xp, is_real)
            out_flat[:] = _xslab_to_box(xslab2, out.desc, xbounds2, xp)
            out_flat *= (1.0 / (M0 * M1 * M2))
            return out

        is_real = np.issubdtype(self.desc.dtype, np.floating)

        size1_c = self.desc.size_c
        size2_c = out.desc.size_c

        plan1 = plan1 or self.desc.fft_plans(xp=self.xp)
        plan2 = plan2 or out.desc.fft_plans(xp=self.xp)

        if self.dims:
            for input, output in zips(self.flat(), out.flat()):
                input.fft_restrict(plan1, plan2, grid, output)
            return out

        plan1.tmp_R[:] = self.data
        a_Q = plan2.tmp_Q
        b_Q = plan1.tmp_Q

        e0, e1, e2 = 1 - size2_c % 2  # even or odd size
        h0, h1, h2 = size2_c // 2
        M0, M1, M2 = (int(x) for x in size1_c)
        N0, N1, N2 = (int(x) for x in size2_c)
        h0, h1, h2 = int(h0), int(h1), int(h2)
        e0, e1, e2 = int(e0), int(e1), int(e2)

        plan1.fft()
        if e0:
            b_Q[M0 - h0] += b_Q[h0]
            b_Q[M0 - h0] *= 0.5
        if e1:
            b_Q[:, M1 - h1] += b_Q[:, h1]
            b_Q[:, M1 - h1] *= 0.5
        if not is_real and e2:
            b_Q[:, :, M2 - h2] += b_Q[:, :, h2]
            b_Q[:, :, M2 - h2] *= 0.5

        r0_list = [(slice(0, h0 + 1 - e0), slice(0, h0 + 1 - e0))]
        if h0 > 0:
            r0_list.append((slice(N0 - h0, N0), slice(M0 - h0, M0)))
        r1_list = [(slice(0, h1 + 1 - e1), slice(0, h1 + 1 - e1))]
        if h1 > 0:
            r1_list.append((slice(N1 - h1, N1), slice(M1 - h1, M1)))
        if is_real:
            r2_list = [(slice(0, h2 + 1), slice(0, h2 + 1))]
        else:
            r2_list = [(slice(0, h2 + 1 - e2), slice(0, h2 + 1 - e2))]
            if h2 > 0:
                r2_list.append((slice(N2 - h2, N2), slice(M2 - h2, M2)))

        for a0s, b0s in r0_list:
            for a1s, b1s in r1_list:
                for a2s, b2s in r2_list:
                    a_Q[a0s, a1s, a2s] = b_Q[b0s, b1s, b2s]

        plan2.ifft()
        out.data[:] = plan2.tmp_R
        out.data *= (1.0 / self.data.size)
        return out

    def abs_square(self,
                   weights: Array1D,
                   out: UGArray | None = None) -> None:
        """Add weighted absolute square of data to output array."""
        assert out is not None

        if self.xp is np:
            for f, psit_R in zips(weights, self.data):
                add_to_density(f, psit_R, out.data)
        elif cupy_is_fake:
            for f, psit_R in zips(weights, self.data):
                add_to_density(f, psit_R._data, out.data._data)  # type: ignore
        else:
            add_to_density_gpu(self.xp.asarray(weights), self.data, out.data)

    def symmetrize(self, rotation_scc, translation_sc):
        """Make data symmetric."""
        if len(rotation_scc) == 1:
            return

        a_xR = self.gather()

        if a_xR is None:
            b_xR = None
        else:
            if self.xp is not np:
                a_xR = a_xR.to_xp(np)
            b_xR = a_xR.new()
            t_sc = (translation_sc * self.desc.size_c).round().astype(int)
            offset_c = np.array(self.desc.zerobc_c, dtype=int)
            for a_R, b_R in zips(a_xR._arrays(), b_xR._arrays()):
                b_R[:] = 0.0
                for r_cc, t_c in zips(rotation_scc, t_sc):
                    symmetrize_ft(a_R, b_R, r_cc, -t_c, offset_c)
            if self.xp is not np:
                b_xR = b_xR.to_xp(self.xp)
        self.scatter_from(b_xR)

        self.data *= 1.0 / len(rotation_scc)

    def randomize(self, seed: int | None = None) -> None:
        """Insert random numbers between -0.5 and 0.5 into data."""
        if seed is None:
            seed = self.comm.rank + self.desc.comm.rank * self.comm.size
        rng = self.xp.random.default_rng(seed)
        a = self.data.view(float)
        rng.random(a.shape, out=a)
        a -= 0.5

    def moment(self):
        """Calculate moment of data."""
        assert self.dims == ()
        ug = self.desc

        index_cr = [np.arange(ug.start_c[c], ug.end_c[c], dtype=float)
                    for c in range(3)]
        for index_r, size in zip(index_cr, ug.size_c):
            if index_r[0] == 0:
                # We have periodic bc's, so index 0 is the same as index
                # size (= last + 1).  Include both points with 0.5 weight:
                index_r[0] = 0.5 * size

        rho_ijk = self.data
        rho_ij = rho_ijk.sum(axis=2)
        rho_ik = rho_ijk.sum(axis=1)
        rho_cr = [rho_ij.sum(axis=1), rho_ij.sum(axis=0), rho_ik.sum(axis=0)]
        if self.xp is not np:
            rho_cr = [rho_r.get() for rho_r in rho_cr]

        d_c = [index_r @ rho_r for index_r, rho_r in zips(index_cr, rho_cr)]
        d_v = (d_c / ug.size_c) @ ug.cell_cv * self.dv
        self.desc.comm.sum(d_v)
        return d_v

    def scaled(self, cell: float, values: float = 1.0) -> UGArray:
        """Create new scaled UGArray object.

        Unit cell axes are multiplied by `cell` and data by `values`.
        """
        grid = self.desc
        grid = UGDesc(cell=grid.cell_cv * cell,
                      size=grid.size_c,
                      pbc=grid.pbc_c,
                      zerobc=grid.zerobc_c,
                      kpt=(grid.kpt_c if grid.kpt_c.any() else None),
                      dtype=grid.dtype,
                      comm=grid.comm)
        return UGArray(grid, self.dims, self.comm, self.data * values)

    def add_ked(self,
                occ_n: Array1D,
                taut_R: UGArray) -> None:
        occ_arr = np.asarray(occ_n, dtype=float)
        mask = np.abs(occ_arr) > 0.0
        if not mask.any():
            return

        xp = self.xp
        idx = np.flatnonzero(mask)
        f_active = occ_arr[idx]
        n_active = len(f_active)
        if idx[-1] - idx[0] + 1 == n_active:
            psit_active = self[int(idx[0]):int(idx[-1]) + 1]
        else:
            psit_active = self.desc.from_data(self.data[xp.asarray(idx)])

        grad_v = [self.desc.gradient_operator(v, n=3, xp=xp)
                  for v in range(3)]
        B = min(n_active, 16)
        tmp_buf = self.desc.empty(B, xp=xp)
        for b0 in range(0, n_active, B):
            b1 = min(b0 + B, n_active)
            ny = b1 - b0
            psit_bR = psit_active[b0:b1]
            tmp_bR = tmp_buf[:ny]
            f_b = f_active[b0:b1]
            for grad in grad_v:
                grad(psit_bR, tmp_bR)
                if xp is np:
                    for f, tmp_R in zip(f_b, tmp_bR.data):
                        add_to_density(0.5 * float(f), tmp_R, taut_R.data)
                elif cupy_is_fake:
                    for f, tmp_R in zip(f_b, tmp_bR.data):
                        add_to_density(0.5 * float(f), tmp_R._data,
                                       taut_R.data._data)
                else:
                    add_to_density_gpu(
                        xp.asarray(0.5 * f_b, dtype=float),
                        tmp_bR.data, taut_R.data)

    def redist(self,
               domain: UGDesc,
               comm1: MPIComm, comm2: MPIComm) -> UGArray:
        a = super().redist(domain, comm1, comm2)
        assert isinstance(a, UGArray)
        return a

    def isosurface(self, show=True, **kwargs) -> go.Isosurface:
        import plotly.graph_objects as go
        values = self.data
        assert values.ndim == 3
        if values.dtype == complex:
            values = abs(values)
        x, y, z = (c.T.flatten() for c in self.desc.xyz().T)
        vmin = values.min()
        vmax = values.max()
        kwargs = {
            'isomin': vmin + (vmax - vmin) * 0.1,
            'isomax': vmax - (vmax - vmin) * 0.1,
            'caps': dict(x_show=False,
                         y_show=False,
                         z_show=False),
            **kwargs}
        surf = go.Isosurface(x=x, y=y, z=z, value=values.flatten(),
                             **kwargs)
        if show:
            go.Figure(data=[surf]).show()
        return surf

    def trace_inner_product(self, other: UGArray) -> float:
        assert self.desc.dtype == other.desc.dtype
        return self.desc.comm.sum_scalar(
            np.vdot(self.data, other.data).real * self.desc.dv)
