#include "gpu/gpu.h"
#include "gpu/gpu-complex.h"
#include "gpu/bmgs.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>
#include <sys/types.h>
#include <sys/time.h>
#include <cassert>
#include <vector>

#undef MYJ_X
#undef NDOUBLE
#undef BLOCK_X
#undef BLOCK_Y

#define BLOCK_X   GPU_DEFAULT_BLOCK_X
#define BLOCK_Y   GPU_DEFAULT_BLOCK_Y

#ifndef GPU_USE_COMPLEX
#define MYJ_X     (MYJ)
#define NDOUBLE   1
#else
#define MYJ_X     (MYJ * NDOUBLE)
#define NDOUBLE   2
#endif

#ifdef MYJ
#define ACACHE_X  (BLOCK_X + 2 * MYJ_X)
#define ACACHE_Y  (BLOCK_Y + 2 * MYJ)

template <bool HAS_VT>
__device__ static inline void FD_kernel_body(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const double *c_coefs0, const double *c_coefs1,
        const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const long3 a_size, const long3 b_size,
        const long vt_stride_x, const long vt_stride_y,
        const int xdiv, const int blocks)
{
    int i2tid = threadIdx.x;
    int i1tid = threadIdx.y;
    int i1, i2;
    int xlen;
    double acache0[MYJ] = {0.0};
    double acache0t[MYJ + 1] = {0.0};
    double *acache12p;

    __shared__ double s_coefs0[MYJ * 2 + 1];
    __shared__ double s_coefs1[MYJ * 2];
    __shared__ double s_coefs2[MYJ * 2];
    __shared__ double acache12[ACACHE_X * ACACHE_Y];
    {
        int xx = gridDim.x / xdiv;
        int yy = gridDim.y / blocks;

        int xind = blockIdx.x / xx;
        i2 = (blockIdx.x - xind * xx) * BLOCK_X + i2tid;

        int blocksi = blockIdx.y / yy;
        i1 = (blockIdx.y - blocksi * yy) * BLOCK_Y + i1tid;

        xlen = (c_n.x + xdiv-1) / xdiv;
        int xstart = xind * xlen;
        if ((c_n.x - xstart) < xlen)
            xlen = c_n.x - xstart;
        if (xlen <= 0)
            return;

        a += a_size.x * (long)blocksi + (long)xstart * a_size.y
           + (long)i1 * a_size.z + i2;
        b += b_size.x * (long)blocksi + (long)xstart * b_size.y
           + (long)i1 * b_size.z + i2;
        if (HAS_VT) {
            vt += (long)xstart * vt_stride_x + (long)i1 * vt_stride_y
                + (i2 / NDOUBLE);
        }
    }

    acache12p = acache12 + ACACHE_X * (i1tid + MYJ) + i2tid + MYJ_X;

    if (i2tid <= MYJ * 2)
        s_coefs0[i2tid] = c_coefs0[i2tid];
    if (i2tid < MYJ * 2) {
        s_coefs1[i2tid] = c_coefs1[i2tid];
        s_coefs2[i2tid] = c_coefs2[i2tid];
    }
    __syncthreads();

    for (int c=0; c < MYJ; c++) {
        if ((i1 < c_n.y) && (i2 < c_n.z))
            acache0[c] = a[(long)(c - MYJ) * (a_size.y)];
    }

    for (int i0=0; i0 < xlen; i0++) {
        if (i1 < c_n.y + MYJ) {
            if (i2 < c_n.z + 2 * MYJ_X)
                acache12p[-MYJ_X] = a[-MYJ_X];
            if ((i2tid < MYJ_X * 2)
                    && (i2 < c_n.z + MYJ_X - BLOCK_X + MYJ_X)) {
                acache12p[BLOCK_X - MYJ_X] = a[BLOCK_X - MYJ_X];
            }
        }
        if (i1tid < MYJ && i2 < c_n.z + MYJ_X) {
            if (i1 < c_n.y + 2 * MYJ)
                acache12p[-ACACHE_X * MYJ] = a[-a_size.z * MYJ];
            if (i1 < c_n.y + MYJ - BLOCK_Y) {
                acache12p[ACACHE_X * BLOCK_Y] = a[a_size.z * BLOCK_Y];
            }
        }
        __syncthreads();

        acache0t[0] = 0.0;

        if ((i1 < c_n.y) && (i2 < c_n.z)) {
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[ACACHE_X * (c - MYJ)] * s_coefs1[c];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[NDOUBLE * c - MYJ_X] * s_coefs2[c];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[NDOUBLE * (c+1)] * s_coefs2[c + MYJ];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[ACACHE_X * (c+1)] * s_coefs1[c + MYJ];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache0[c] * s_coefs0[c];

            acache0t[0] += acache12p[0] * s_coefs0[MYJ];
            if (HAS_VT)
                acache0t[0] += acache12p[0] * vt[0];
            for (int c=0; c < MYJ; c++)
                acache0t[c+1] += acache12p[0] * s_coefs0[c + 1 + MYJ];
            for (int c=0; c < ncoefs; c++)
                acache0t[0] += a[NDOUBLE * c_offsets[c]] * c_coefs[c];
        }

        if (i0 >= MYJ) {
            if ((i1 < c_n.y) && (i2 < c_n.z)) {
                b[0] = acache0t[MYJ];
            }
            b += b_size.y;
        }

        for (int c=0; c < MYJ-1; c++) {
            acache0[c] = acache0[c+1];
        }
        acache0[MYJ-1] = acache12p[0];

        for (int c=MYJ; c > 0; c--) {
            acache0t[c] = acache0t[c-1];
        }
        a += a_size.y;
        if (HAS_VT)
            vt += vt_stride_x;
        __syncthreads();
    }

#pragma unroll
    for (int i0=0; i0 < MYJ; i0++) {
        if ((i1 < c_n.y) && (i2 < c_n.z))
            acache0[0] = a[0];

        if (i0 < 1)
            acache0t[1 - i0] += acache0[0] * s_coefs0[1 + MYJ];
#if MYJ >= 2
        if (i0 < 2)
            acache0t[2 - i0] += acache0[0] * s_coefs0[2 + MYJ];
#endif
#if MYJ >= 3
        if (i0 < 3)
            acache0t[3 - i0] += acache0[0] * s_coefs0[3 + MYJ];
#endif
#if MYJ >= 4
        if (i0 < 4)
            acache0t[4 - i0] += acache0[0] * s_coefs0[4 + MYJ];
#endif
#if MYJ >= 5
        if (i0 < 5)
            acache0t[5 - i0] += acache0[0] * s_coefs0[5 + MYJ];
#endif
        if (i0 + xlen >= MYJ) {
            if ((i1 < c_n.y) && (i2 < c_n.z)) {
                b[0] = acache0t[MYJ - i0];
            }
            b += b_size.y;
        }
        a += a_size.y;
    }
}

__global__ void FD_kernel(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const double *c_coefs0, const double *c_coefs1,
        const double *c_coefs2,
        const double *a, double *b,
        const int3 c_n, const long3 a_size, const long3 b_size,
        const int xdiv, const int blocks)
{
    FD_kernel_body<false>(
            ncoefs, c_coefs, c_offsets, c_coefs0, c_coefs1, c_coefs2,
            a, NULL, b, c_n, a_size, b_size, 0, 0, xdiv, blocks);
}

__global__ void FD_kernel_vt(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const double *c_coefs0, const double *c_coefs1,
        const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const long3 a_size, const long3 b_size,
        const long vt_stride_x, const long vt_stride_y,
        const int xdiv, const int blocks)
{
    FD_kernel_body<true>(
            ncoefs, c_coefs, c_offsets, c_coefs0, c_coefs1, c_coefs2,
            a, vt, b, c_n, a_size, b_size, vt_stride_x, vt_stride_y,
            xdiv, blocks);
}


#ifndef FD_ONLYB_COORDS_DEFINED
#define FD_ONLYB_COORDS_DEFINED
__device__ static inline void fd_onlyb_coords(
        const int3 c_n, const int3 c_jb, const int boundary, const int xdiv,
        int& xstart, int& xlen, int& xmax, int& ymax, int& zmax,
        int& i1, int& i2, int& i1tid, int& i2tid, int& blocksi)
{
    int xx = MAX((c_n.z + BLOCK_X - 1) / BLOCK_X, 1);
    int yy = MAX((c_n.y + BLOCK_Y - 1) / BLOCK_Y, 1);
    int ysiz = c_n.y;
    if ((boundary & GPAW_BOUNDARY_Y0) != 0)
        ysiz -= BLOCK_Y;
    if ((boundary & GPAW_BOUNDARY_Y1) != 0)
        ysiz -= BLOCK_Y;
    int yy2 = MAX((ysiz + BLOCK_Y - 1) / BLOCK_Y, 0);

    int i2bl = 0, i1bl = 0;
    xlen = c_n.x;
    int xind = 0;
    xstart = 0;
    int i2pitch = 0;
    int i1pitch = 0;
    ymax = c_n.y;
    zmax = c_n.z;
    xmax = c_n.x;
    int blockix = blockIdx.x;

    if ((boundary & GPAW_BOUNDARY_X0) != 0) {
        if ((blockix >= 0) && (blockix < xx * yy)) {
            i1bl = blockix / xx;
            i2bl = blockix - i1bl * xx;
            xlen = c_jb.x / 2;
            xstart = 0;
        }
        blockix -= xx * yy;
    }
    if ((boundary & GPAW_BOUNDARY_X1) != 0) {
        if ((blockix >= 0) && (blockix < xx * yy)) {
            i1bl = blockix / xx;
            i2bl = blockix - i1bl * xx;
            xlen = c_jb.x / 2;
            xstart += c_n.x - c_jb.x / 2;
        }
        blockix -= xx * yy;
    }
    if (blockix >= 0) {
        if ((boundary & GPAW_BOUNDARY_Y0) != 0) {
            if ((blockix >= 0) && (blockix < xdiv * xx)) {
                xind = blockix / xx;
                i2bl = blockix - xind * xx;
                i1bl = 0;
                ymax = MIN(BLOCK_Y, ymax);
            }
            blockix -= xdiv * xx;
        }
        if ((boundary & GPAW_BOUNDARY_Y1) != 0) {
            if ((blockix >= 0) && (blockix < xdiv * xx)) {
                xind = blockix / xx;
                i2bl = blockix - xind * xx;
                i1bl = 0;
                i1pitch = MAX(c_n.y - BLOCK_Y, 0);
            }
            blockix -= xdiv * xx;
        }
        if ((boundary & GPAW_BOUNDARY_Z0) != 0) {
            if ((blockix >= 0) && (blockix < xdiv * yy2)) {
                xind = blockix / yy2;
                i2bl = 0;
                zmax = MIN(BLOCK_X, zmax);
                i1bl = blockix - xind * yy2;
                if ((boundary & GPAW_BOUNDARY_Y0) != 0)
                    i1pitch = BLOCK_Y;
                if ((boundary & GPAW_BOUNDARY_Y1) != 0)
                    ymax = MAX(c_n.y - BLOCK_Y, 0);
            }
            blockix -= xdiv * yy2;
        }
        if ((boundary & GPAW_BOUNDARY_Z1) != 0) {
            if ((blockix >= 0) && (blockix < xdiv * yy2)) {
                xind = blockix / yy2;
                i2bl = 0;
                i2pitch = MAX(c_n.z - BLOCK_X, 0);
                i1bl = blockix - xind * yy2;
                if ((boundary & GPAW_BOUNDARY_Y0) != 0)
                    i1pitch = BLOCK_Y;
                if ((boundary & GPAW_BOUNDARY_Y1) != 0)
                    ymax = MAX(c_n.y - BLOCK_Y, 0);
            }
            blockix -= xdiv * yy2;
        }
        if ((boundary & GPAW_BOUNDARY_X0) != 0) {
            xstart += c_jb.x / 2;
            xlen -= c_jb.x / 2;
        }
        if ((boundary & GPAW_BOUNDARY_X1) != 0) {
            xlen -= c_jb.x / 2;
            xmax -= c_jb.x / 2;
        }
        xlen = (xlen + xdiv - 1) / xdiv;
        xstart += xind * xlen;
    }

    i2tid = threadIdx.x;
    i2 = i2pitch + i2bl * BLOCK_X + i2tid;
    blocksi = blockIdx.y;
    i1tid = threadIdx.y;
    i1 = i1pitch + i1bl * BLOCK_Y + i1tid;
}
#endif

template <bool HAS_VT>
__device__ static inline void FD_kernel_onlyb_body(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const double *c_coefs0, const double *c_coefs1,
        const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const int3 c_jb,
        const long vt_stride_x, const long vt_stride_y,
        const int boundary, const int xdiv, const int blocks)
{
    int xstart, xlen, xmax, ymax, zmax, i1, i2, i1tid, i2tid, blocksi;
    fd_onlyb_coords(c_n, c_jb, boundary, xdiv, xstart, xlen, xmax, ymax, zmax,
                    i1, i2, i1tid, i2tid, blocksi);

    __shared__ double s_coefs0[MYJ * 2 + 1];
    __shared__ double s_coefs1[MYJ * 2];
    __shared__ double s_coefs2[MYJ * 2];
    __shared__ double acache12[ACACHE_X * ACACHE_Y];

    double acache0[MYJ] = {0.0};
    double acache0t[MYJ + 1] = {0.0};
    double *acache12p;
    long sizez = (long)c_jb.z + c_n.z;
    long sizeyz = (long)(c_jb.y + c_n.y) * sizez;

    if ((xmax - xstart) < xlen)
        xlen = xmax - xstart;
    if (xlen <= 0)
        return;

    a += ((long)(c_jb.x + c_n.x) * sizeyz) * blocksi;
    b += ((long)c_n.x * c_n.y * c_n.z) * blocksi;

    acache12p = acache12 + ACACHE_X * (i1tid + MYJ * 2 / 2)
              + i2tid + MYJ_X * 2 / 2;

    if (i2tid <= MYJ * 2)
        s_coefs0[i2tid] = c_coefs0[i2tid];
    if (i2tid < MYJ * 2) {
        s_coefs1[i2tid] = c_coefs1[i2tid];
        s_coefs2[i2tid] = c_coefs2[i2tid];
    }
    __syncthreads();

    a += (long)xstart * sizeyz + (long)i1 * sizez + i2;
    b += (long)xstart * c_n.y * c_n.z + (long)i1 * c_n.z + i2;
    if (HAS_VT) {
        vt += (long)xstart * vt_stride_x + (long)i1 * vt_stride_y
            + (i2 / NDOUBLE);
    }
    for (int c=0; c < MYJ; c++) {
        if ((i1 < ymax) && (i2 < zmax))
            acache0[c] = a[(long)(c - MYJ) * sizeyz];
    }

    for (int i0=0; i0 < xlen; i0++) {
        if (i1 < ymax + MYJ) {
            if (i2 < zmax + 2 * MYJ_X)
                acache12p[-MYJ_X] = a[-MYJ_X];
            if ((i2tid < MYJ_X * 2) && (i2 < zmax + MYJ_X - BLOCK_X + MYJ_X))
                acache12p[BLOCK_X - MYJ_X] = a[BLOCK_X - MYJ_X];
        }
        if (i1tid < MYJ && i2 < zmax + MYJ_X) {
            if (i1 < ymax + 2 * MYJ)
                acache12p[-ACACHE_X * MYJ] = a[-sizez * MYJ];
            if (i1 < ymax + MYJ - BLOCK_Y)
                acache12p[ACACHE_X * BLOCK_Y] = a[sizez * BLOCK_Y];
        }
        __syncthreads();

        acache0t[0] = 0.0;

        if ((i1 < ymax) && (i2 < zmax)) {
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[ACACHE_X * (c - MYJ)] * s_coefs1[c];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[NDOUBLE * c - MYJ_X] * s_coefs2[c];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[NDOUBLE * (c+1)] * s_coefs2[c+MYJ];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache12p[ACACHE_X * (c+1)] * s_coefs1[c+MYJ];
            for (int c=0; c < MYJ; c++)
                acache0t[0] += acache0[c] * s_coefs0[c];

            acache0t[0] += acache12p[0] * s_coefs0[MYJ];
            if (HAS_VT)
                acache0t[0] += acache12p[0] * vt[0];
            for (int c=0; c < MYJ; c++)
                acache0t[c+1] += acache12p[0] * s_coefs0[c + 1 + MYJ];
            for (int c=0; c < ncoefs; c++)
                acache0t[0] += a[NDOUBLE * c_offsets[c]] * c_coefs[c];
        }

        if (i0 >= MYJ) {
            if ((i1 < ymax) && (i2 < zmax)) {
                b[0] = acache0t[MYJ];
            }
            b += (long)c_n.y * c_n.z;
        }

        for (int c=0; c < MYJ - 1; c++) {
            acache0[c] = acache0[c+1];
        }
        acache0[MYJ - 1] = acache12p[0];

        for (int c=MYJ; c > 0;c--) {
            acache0t[c] = acache0t[c-1];
        }
        a += sizeyz;
        if (HAS_VT)
            vt += vt_stride_x;
        __syncthreads();
    }
#pragma unroll
    for (int i0=0; i0 < MYJ; i0++) {
        if ((i1 < ymax) && (i2 < zmax))
            acache0[0] = a[0];

        if (i0 < 1)
            acache0t[1 - i0] += acache0[0] * s_coefs0[1 + MYJ];
#if MYJ >= 2
        if (i0 < 2)
            acache0t[2 - i0] += acache0[0] * s_coefs0[2 + MYJ];
#endif
#if MYJ >= 3
        if (i0 < 3)
            acache0t[3 - i0] += acache0[0] * s_coefs0[3 + MYJ];
#endif
#if MYJ >= 4
        if (i0 < 4)
            acache0t[4 - i0] += acache0[0] * s_coefs0[4 + MYJ];
#endif
#if MYJ >= 5
        if (i0 < 5)
            acache0t[5 - i0] += acache0[0] * s_coefs0[5 + MYJ];
#endif
        if (i0 + xlen >= MYJ) {
            if ((i1 < ymax) && (i2 < zmax)) {
                b[0] = acache0t[MYJ - i0];
            }
            b += (long)c_n.y * c_n.z;
        }
        a += sizeyz;
    }
}

__global__ void FD_kernel_onlyb(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const double *c_coefs0, const double *c_coefs1,
        const double *c_coefs2,
        const double *a, double *b,
        const int3 c_n, const int3 c_jb,
        const int boundary, const int xdiv, const int blocks)
{
    FD_kernel_onlyb_body<false>(
            ncoefs, c_coefs, c_offsets, c_coefs0, c_coefs1, c_coefs2,
            a, NULL, b, c_n, c_jb, 0, 0, boundary, xdiv, blocks);
}

__global__ void FD_kernel_onlyb_vt(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const double *c_coefs0, const double *c_coefs1,
        const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const int3 c_jb,
        const long vt_stride_x, const long vt_stride_y,
        const int boundary, const int xdiv, const int blocks)
{
    FD_kernel_onlyb_body<true>(
            ncoefs, c_coefs, c_offsets, c_coefs0, c_coefs1, c_coefs2,
            a, vt, b, c_n, c_jb, vt_stride_x, vt_stride_y,
            boundary, xdiv, blocks);
}


#else

#define MYJ  (2/2)
#  define FD_kernel Zgpu(fd_kernel2)
#  define FD_kernel_vt Zgpu(fd_kernel2_vt)
#  define FD_kernel_body Zgpu(fd_kernel2_body)
#  define FD_kernel_onlyb Zgpu(fd_kernel2_onlyb)
#  define FD_kernel_onlyb_vt Zgpu(fd_kernel2_onlyb_vt)
#  define FD_kernel_onlyb_body Zgpu(fd_kernel2_onlyb_body)
#  include "fd.cpp"
#  undef FD_kernel
#  undef FD_kernel_vt
#  undef FD_kernel_body
#  undef FD_kernel_onlyb
#  undef FD_kernel_onlyb_vt
#  undef FD_kernel_onlyb_body
#  undef MYJ
#define MYJ  (4/2)
#  define FD_kernel Zgpu(fd_kernel4)
#  define FD_kernel_vt Zgpu(fd_kernel4_vt)
#  define FD_kernel_body Zgpu(fd_kernel4_body)
#  define FD_kernel_onlyb Zgpu(fd_kernel4_onlyb)
#  define FD_kernel_onlyb_vt Zgpu(fd_kernel4_onlyb_vt)
#  define FD_kernel_onlyb_body Zgpu(fd_kernel4_onlyb_body)
#  include "fd.cpp"
#  undef FD_kernel
#  undef FD_kernel_vt
#  undef FD_kernel_body
#  undef FD_kernel_onlyb
#  undef FD_kernel_onlyb_vt
#  undef FD_kernel_onlyb_body
#  undef MYJ
#define MYJ  (6/2)
#  define FD_kernel Zgpu(fd_kernel6)
#  define FD_kernel_vt Zgpu(fd_kernel6_vt)
#  define FD_kernel_body Zgpu(fd_kernel6_body)
#  define FD_kernel_onlyb Zgpu(fd_kernel6_onlyb)
#  define FD_kernel_onlyb_vt Zgpu(fd_kernel6_onlyb_vt)
#  define FD_kernel_onlyb_body Zgpu(fd_kernel6_onlyb_body)
#  include "fd.cpp"
#  undef FD_kernel
#  undef FD_kernel_vt
#  undef FD_kernel_body
#  undef FD_kernel_onlyb
#  undef FD_kernel_onlyb_vt
#  undef FD_kernel_onlyb_body
#  undef MYJ
#define MYJ  (8/2)
#  define FD_kernel Zgpu(fd_kernel8)
#  define FD_kernel_vt Zgpu(fd_kernel8_vt)
#  define FD_kernel_body Zgpu(fd_kernel8_body)
#  define FD_kernel_onlyb Zgpu(fd_kernel8_onlyb)
#  define FD_kernel_onlyb_vt Zgpu(fd_kernel8_onlyb_vt)
#  define FD_kernel_onlyb_body Zgpu(fd_kernel8_onlyb_body)
#  include "fd.cpp"
#  undef FD_kernel
#  undef FD_kernel_vt
#  undef FD_kernel_body
#  undef FD_kernel_onlyb
#  undef FD_kernel_onlyb_vt
#  undef FD_kernel_onlyb_body
#  undef MYJ
#define MYJ  (10/2)
#  define FD_kernel Zgpu(fd_kernel10)
#  define FD_kernel_vt Zgpu(fd_kernel10_vt)
#  define FD_kernel_body Zgpu(fd_kernel10_body)
#  define FD_kernel_onlyb Zgpu(fd_kernel10_onlyb)
#  define FD_kernel_onlyb_vt Zgpu(fd_kernel10_onlyb_vt)
#  define FD_kernel_onlyb_body Zgpu(fd_kernel10_onlyb_body)
#  include "fd.cpp"
#  undef FD_kernel
#  undef FD_kernel_vt
#  undef FD_kernel_body
#  undef FD_kernel_onlyb
#  undef FD_kernel_onlyb_vt
#  undef FD_kernel_onlyb_body
#  undef MYJ


template <bool HAS_VT>
__device__ static inline void Zgpu(fd_kernel_general_body)(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const int ncoefs0, const double *c_coefs0,
        const int ncoefs1, const double *c_coefs1,
        const int ncoefs2, const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const long3 a_size, const long3 b_size,
        const long vt_stride_x, const long vt_stride_y,
        const int xdiv, const int blocks)
{
    int i2tid = threadIdx.x;
    int i1tid = threadIdx.y;
    int xx = gridDim.x / xdiv;
    int yy = gridDim.y / blocks;
    int xind = blockIdx.x / xx;
    int i2 = (blockIdx.x - xind * xx) * BLOCK_X + i2tid;
    int blocksi = blockIdx.y / yy;
    int i1 = (blockIdx.y - blocksi * yy) * BLOCK_Y + i1tid;

    int xlen = (c_n.x + xdiv - 1) / xdiv;
    int xstart = xind * xlen;
    if ((c_n.x - xstart) < xlen)
        xlen = c_n.x - xstart;
    if (xlen <= 0 || i1 >= c_n.y || i2 >= c_n.z)
        return;

    a += (long)a_size.x * blocksi + (long)xstart * a_size.y
       + (long)i1 * a_size.z + i2;
    b += (long)b_size.x * blocksi + (long)xstart * b_size.y
       + (long)i1 * b_size.z + i2;
    if (HAS_VT) {
        vt += (long)xstart * vt_stride_x + (long)i1 * vt_stride_y
            + (i2 / NDOUBLE);
    }

    const int half0 = ncoefs0 / 2;
    const int half1 = ncoefs1 / 2;
    const int half2 = ncoefs2 / 2;

    for (int i0 = 0; i0 < xlen; i0++) {
        double sum = 0.0;
        for (int c = 0; c < ncoefs0; c++)
            sum += a[(long)(c - half0) * a_size.y] * c_coefs0[c];
        for (int c = 0; c < ncoefs1; c++) {
            int dy = (c < half1) ? (c - half1) : (c - half1 + 1);
            sum += a[(long)dy * a_size.z] * c_coefs1[c];
        }
        for (int c = 0; c < ncoefs2; c++) {
            int dz = (c < half2) ? (c - half2) : (c - half2 + 1);
            sum += a[(long)dz * NDOUBLE] * c_coefs2[c];
        }
        for (int c = 0; c < ncoefs; c++)
            sum += a[(long)NDOUBLE * c_offsets[c]] * c_coefs[c];
        if (HAS_VT)
            sum += a[0] * vt[0];
        b[0] = sum;
        a += a_size.y;
        b += b_size.y;
        if (HAS_VT)
            vt += vt_stride_x;
    }
}

__global__ void Zgpu(fd_kernel_general)(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const int ncoefs0, const double *c_coefs0,
        const int ncoefs1, const double *c_coefs1,
        const int ncoefs2, const double *c_coefs2,
        const double *a, double *b,
        const int3 c_n, const long3 a_size, const long3 b_size,
        const int xdiv, const int blocks)
{
    Zgpu(fd_kernel_general_body)<false>(
            ncoefs, c_coefs, c_offsets,
            ncoefs0, c_coefs0, ncoefs1, c_coefs1, ncoefs2, c_coefs2,
            a, NULL, b, c_n, a_size, b_size, 0, 0, xdiv, blocks);
}

__global__ void Zgpu(fd_kernel_general_vt)(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const int ncoefs0, const double *c_coefs0,
        const int ncoefs1, const double *c_coefs1,
        const int ncoefs2, const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const long3 a_size, const long3 b_size,
        const long vt_stride_x, const long vt_stride_y,
        const int xdiv, const int blocks)
{
    Zgpu(fd_kernel_general_body)<true>(
            ncoefs, c_coefs, c_offsets,
            ncoefs0, c_coefs0, ncoefs1, c_coefs1, ncoefs2, c_coefs2,
            a, vt, b, c_n, a_size, b_size, vt_stride_x, vt_stride_y,
            xdiv, blocks);
}


template <bool HAS_VT>
__device__ static inline void Zgpu(fd_kernel_general_onlyb_body)(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const int ncoefs0, const double *c_coefs0,
        const int ncoefs1, const double *c_coefs1,
        const int ncoefs2, const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const int3 c_jb,
        const long vt_stride_x, const long vt_stride_y,
        const int boundary, const int xdiv, const int blocks)
{
    int xstart, xlen, xmax, ymax, zmax, i1, i2, i1tid, i2tid, blocksi;
    fd_onlyb_coords(c_n, c_jb, boundary, xdiv, xstart, xlen, xmax, ymax, zmax,
                    i1, i2, i1tid, i2tid, blocksi);
    (void)i1tid;
    (void)i2tid;
    (void)blocks;

    if ((xmax - xstart) < xlen)
        xlen = xmax - xstart;
    if (xlen <= 0 || i1 >= ymax || i2 >= zmax)
        return;

    long sizez = (long)c_jb.z + c_n.z;
    long sizeyz = (long)(c_jb.y + c_n.y) * sizez;
    long out_yz = (long)c_n.y * c_n.z;

    a += ((long)c_jb.x + c_n.x) * sizeyz * blocksi
       + (long)xstart * sizeyz + (long)i1 * sizez + i2;
    b += (long)c_n.x * out_yz * blocksi
       + (long)xstart * out_yz + (long)i1 * c_n.z + i2;
    if (HAS_VT) {
        vt += (long)xstart * vt_stride_x + (long)i1 * vt_stride_y
            + (i2 / NDOUBLE);
    }

    const int half0 = ncoefs0 / 2;
    const int half1 = ncoefs1 / 2;
    const int half2 = ncoefs2 / 2;

    for (int i0 = 0; i0 < xlen; i0++) {
        double sum = 0.0;
        for (int c = 0; c < ncoefs0; c++)
            sum += a[(long)(c - half0) * sizeyz] * c_coefs0[c];
        for (int c = 0; c < ncoefs1; c++) {
            int dy = (c < half1) ? (c - half1) : (c - half1 + 1);
            sum += a[(long)dy * sizez] * c_coefs1[c];
        }
        for (int c = 0; c < ncoefs2; c++) {
            int dz = (c < half2) ? (c - half2) : (c - half2 + 1);
            sum += a[(long)dz * NDOUBLE] * c_coefs2[c];
        }
        for (int c = 0; c < ncoefs; c++)
            sum += a[(long)NDOUBLE * c_offsets[c]] * c_coefs[c];
        if (HAS_VT)
            sum += a[0] * vt[0];
        b[0] = sum;
        a += sizeyz;
        b += out_yz;
        if (HAS_VT)
            vt += vt_stride_x;
    }
}

__global__ void Zgpu(fd_kernel_general_onlyb)(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const int ncoefs0, const double *c_coefs0,
        const int ncoefs1, const double *c_coefs1,
        const int ncoefs2, const double *c_coefs2,
        const double *a, double *b,
        const int3 c_n, const int3 c_jb,
        const int boundary, const int xdiv, const int blocks)
{
    Zgpu(fd_kernel_general_onlyb_body)<false>(
            ncoefs, c_coefs, c_offsets,
            ncoefs0, c_coefs0, ncoefs1, c_coefs1, ncoefs2, c_coefs2,
            a, NULL, b, c_n, c_jb, 0, 0, boundary, xdiv, blocks);
}

__global__ void Zgpu(fd_kernel_general_onlyb_vt)(
        const int ncoefs,
        const double *c_coefs, const long *c_offsets,
        const int ncoefs0, const double *c_coefs0,
        const int ncoefs1, const double *c_coefs1,
        const int ncoefs2, const double *c_coefs2,
        const double *a, const double *vt, double *b,
        const int3 c_n, const int3 c_jb,
        const long vt_stride_x, const long vt_stride_y,
        const int boundary, const int xdiv, const int blocks)
{
    Zgpu(fd_kernel_general_onlyb_body)<true>(
            ncoefs, c_coefs, c_offsets,
            ncoefs0, c_coefs0, ncoefs1, c_coefs1, ncoefs2, c_coefs2,
            a, vt, b, c_n, c_jb, vt_stride_x, vt_stride_y,
            boundary, xdiv, blocks);
}


static void Zgpu(bmgs_fd_gpu_impl)(
        const bmgsstencil_gpu* s_gpu, const Tgpu* adev, const double* vtdev,
        Tgpu* bdev, int boundary, int blocks, gpuStream_t stream)
{
    int3 bjb;
    int3 jb;
    int3 hc_bj;
    int3 hc_n;
    int3 hc_j;
    long *offsets_gpu;

    dim3 dimBlock(BLOCK_X, BLOCK_Y);

    if ((boundary & GPAW_BOUNDARY_SKIP) != 0) {
        if (!bmgs_fd_boundary_test(s_gpu, boundary, NDOUBLE))
            return;
    } else if ((boundary & GPAW_BOUNDARY_ONLY) != 0) {
        if (!bmgs_fd_boundary_test(s_gpu, boundary, NDOUBLE)) {
            boundary &= ~GPAW_BOUNDARY_ONLY;
            boundary |= GPAW_BOUNDARY_NORMAL;
        }
    }
    hc_n.x=s_gpu->n[0];
    hc_n.y=s_gpu->n[1];
    hc_n.z=s_gpu->n[2];
    const long vt_stride_y = (long)s_gpu->n[2];
    const long vt_stride_x = (long)s_gpu->n[1] * vt_stride_y;
    hc_j.x=s_gpu->j[0];
    hc_j.y=s_gpu->j[1];
    hc_j.z=s_gpu->j[2];

    bjb.x=0;
    bjb.y=0;
    bjb.z=0;
    hc_bj.x=0;
    hc_bj.y=0;
    hc_bj.z=0;

    hc_n.z *= NDOUBLE;
    hc_j.x *= NDOUBLE;
    hc_j.y *= NDOUBLE;
    hc_j.z *= NDOUBLE;

    offsets_gpu = s_gpu->offsets_gpu;

    jb.z = hc_j.z;
    jb.y = hc_j.y / (hc_j.z + hc_n.z);
    jb.x = hc_j.x / ((hc_j.z + hc_n.z) * hc_n.y + hc_j.y);
    if ((boundary & GPAW_BOUNDARY_SKIP) != 0) {
        int3 jb1;
        int3 bjb1, bjb2;
        bjb1.x = 0;
        bjb1.y = 0;
        bjb1.z = 0;
        bjb2.x = 0;
        bjb2.y = 0;
        bjb2.z = 0;
        jb1.z = jb.z / 2;
        jb1.x = jb.x / 2;
        jb1.y = jb.y / 2;
        if ((boundary & GPAW_BOUNDARY_X0) != 0) {
            bjb1.x += jb.x / 2;
        }
        if ((boundary & GPAW_BOUNDARY_X1) != 0) {
            bjb2.x += jb.x / 2;
        }
        if ((boundary & GPAW_BOUNDARY_Y0) != 0) {
            bjb1.y += dimBlock.y;
        }
        if ((boundary & GPAW_BOUNDARY_Y1) != 0) {
            bjb2.y += dimBlock.y;
        }
        if ((boundary & GPAW_BOUNDARY_Z0) != 0) {
            bjb1.z += dimBlock.x;
        }
        if ((boundary & GPAW_BOUNDARY_Z1) != 0) {
            bjb2.z += dimBlock.x;
        }
        bjb.x = bjb1.x + bjb2.x;
        bjb.y = bjb1.y + bjb2.y;
        bjb.z = bjb1.z + bjb2.z;

        hc_n.x -= bjb.x;
        hc_n.y -= bjb.y;
        hc_n.z -= bjb.z;

        jb.x += bjb.x;
        jb.y += bjb.y;
        jb.z += bjb.z;
        jb1.x += bjb1.x;
        jb1.y += bjb1.y;
        jb1.z += bjb1.z;

        hc_bj.z = bjb.z;
        hc_bj.y = bjb.y * (hc_bj.z + hc_n.z);
        hc_bj.x = bjb.x * ((hc_bj.z + hc_n.z) * hc_n.y + hc_bj.y);

        hc_j.z = jb.z;
        hc_j.y = jb.y * (hc_j.z + hc_n.z);
        hc_j.x = jb.x * ((hc_j.z + hc_n.z) * hc_n.y + hc_j.y);

        bdev = (Tgpu*) ((double*) bdev + (ptrdiff_t)bjb1.z
             + (ptrdiff_t)bjb1.y * (hc_bj.z + hc_n.z)
             + (ptrdiff_t)bjb1.x * ((hc_bj.z + hc_n.z) * hc_n.y + hc_bj.y));
        if (vtdev != NULL) {
            vtdev += (long)(bjb1.z / NDOUBLE)
                   + (long)bjb1.y * vt_stride_y
                   + (long)bjb1.x * vt_stride_x;
        }
        adev = (Tgpu*) ((double*) adev + jb1.z
             + jb1.y * (hc_j.z + hc_n.z)
             + jb1.x * ((hc_j.z + hc_n.z) * hc_n.y + hc_j.y));
    } else {
        adev = (Tgpu*) ((double*) adev + (hc_j.x + hc_j.y + hc_j.z) / 2);
    }

    if ((hc_n.x <= 0) || (hc_n.y <= 0) || (hc_n.z <= 0))
        return;

    dim3 dimGrid(1,1,1);
    int xdiv = MIN(hc_n.x, MAX((4 + blocks - 1) / blocks, 1));

    if (((boundary & GPAW_BOUNDARY_NORMAL) != 0) ||
            ((boundary & GPAW_BOUNDARY_SKIP) != 0)) {
        dimGrid.x = MAX((hc_n.z + dimBlock.x - 1) / dimBlock.x, 1);
        dimGrid.y = MAX((hc_n.y + dimBlock.y - 1) / dimBlock.y, 1);
        dimGrid.y *= blocks;
        dimGrid.x *= xdiv;
    } else if ((boundary & GPAW_BOUNDARY_ONLY) != 0) {
        int xx = MAX((hc_n.z + dimBlock.x - 1) / dimBlock.x, 1);
        int yy = MAX((hc_n.y + dimBlock.y - 1) / dimBlock.y, 1);
        int ysiz = hc_n.y;
        if ((boundary & GPAW_BOUNDARY_Y0) != 0)
            ysiz -= dimBlock.y;
        if ((boundary & GPAW_BOUNDARY_Y1) != 0)
            ysiz -= dimBlock.y;
        int yy2 = MAX((ysiz + dimBlock.y - 1) / dimBlock.y, 0);
        dimGrid.x = 0;
        if ((boundary & GPAW_BOUNDARY_X0) != 0)
            dimGrid.x += xx * yy;
        if ((boundary & GPAW_BOUNDARY_X1) != 0)
            dimGrid.x += xx * yy;
        if ((boundary & GPAW_BOUNDARY_Y0) != 0)
            dimGrid.x += xdiv * xx;
        if ((boundary & GPAW_BOUNDARY_Y1) != 0)
            dimGrid.x += xdiv * xx;
        if ((boundary & GPAW_BOUNDARY_Z0) != 0)
            dimGrid.x += xdiv * yy2;
        if ((boundary & GPAW_BOUNDARY_Z1) != 0)
            dimGrid.x += xdiv * yy2;
        dimGrid.y = blocks;
    }

    long3 sizea;
    sizea.z = (long)hc_j.z + hc_n.z;
    sizea.y = sizea.z * hc_n.y + hc_j.y;
    sizea.x = sizea.y * hc_n.x + hc_j.x;

    long3 sizeb;
    sizeb.z = (long)hc_bj.z + hc_n.z;
    sizeb.y = sizeb.z * hc_n.y + hc_bj.y;
    sizeb.x = sizeb.y * hc_n.x + hc_bj.x;

    const bool use_fast = (s_gpu->ncoefs1 == s_gpu->ncoefs0 - 1 &&
                           s_gpu->ncoefs2 == s_gpu->ncoefs0 - 1 &&
                           (s_gpu->ncoefs0 == 3 || s_gpu->ncoefs0 == 5 ||
                            s_gpu->ncoefs0 == 7 || s_gpu->ncoefs0 == 9 ||
                            s_gpu->ncoefs0 == 11));

    if (((boundary & GPAW_BOUNDARY_NORMAL) != 0) ||
            ((boundary & GPAW_BOUNDARY_SKIP) != 0)) {
        if (use_fast) {
            if (vtdev != NULL) {
                void (*fd_kernel)(const int ncoefs, const double *c_coefs,
                                  const long *c_offsets, const double *c_coefs0,
                                  const double *c_coefs1, const double *c_coefs2,
                                  const double* a, const double* vt, double* b,
                                  const int3 c_n, const long3 a_size,
                                  const long3 b_size, const long vt_stride_x,
                                  const long vt_stride_y, const int xdiv,
                                  const int blocks);
                switch (s_gpu->ncoefs0) {
                    case 3:
                        fd_kernel = Zgpu(fd_kernel2_vt);
                        break;
                    case 5:
                        fd_kernel = Zgpu(fd_kernel4_vt);
                        break;
                    case 7:
                        fd_kernel = Zgpu(fd_kernel6_vt);
                        break;
                    case 9:
                        fd_kernel = Zgpu(fd_kernel8_vt);
                        break;
                    case 11:
                    default:
                        fd_kernel = Zgpu(fd_kernel10_vt);
                        break;
                }
                gpuLaunchKernel(
                        (*fd_kernel), dimGrid, dimBlock, 0, stream,
                        s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->coefs0_gpu, s_gpu->coefs1_gpu, s_gpu->coefs2_gpu,
                        (double*) adev, vtdev, (double*) bdev, hc_n, sizea,
                        sizeb, vt_stride_x, vt_stride_y, xdiv, blocks);
            } else {
                void (*fd_kernel)(const int ncoefs, const double *c_coefs,
                                  const long *c_offsets, const double *c_coefs0,
                                  const double *c_coefs1, const double *c_coefs2,
                                  const double* a, double* b, const int3 c_n,
                                  const long3 a_size, const long3 b_size,
                                  const int xdiv, const int blocks);
                switch (s_gpu->ncoefs0) {
                    case 3:
                        fd_kernel = Zgpu(fd_kernel2);
                        break;
                    case 5:
                        fd_kernel = Zgpu(fd_kernel4);
                        break;
                    case 7:
                        fd_kernel = Zgpu(fd_kernel6);
                        break;
                    case 9:
                        fd_kernel = Zgpu(fd_kernel8);
                        break;
                    case 11:
                    default:
                        fd_kernel = Zgpu(fd_kernel10);
                        break;
                }
                gpuLaunchKernel(
                        (*fd_kernel), dimGrid, dimBlock, 0, stream,
                        s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->coefs0_gpu, s_gpu->coefs1_gpu, s_gpu->coefs2_gpu,
                        (double*) adev, (double*) bdev, hc_n, sizea, sizeb, xdiv,
                        blocks);
            }
        } else {
            if (vtdev != NULL) {
                gpuLaunchKernel(
                        Zgpu(fd_kernel_general_vt), dimGrid, dimBlock, 0, stream,
                        s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->ncoefs0, s_gpu->coefs0_gpu,
                        s_gpu->ncoefs1, s_gpu->coefs1_gpu,
                        s_gpu->ncoefs2, s_gpu->coefs2_gpu,
                        (double*) adev, vtdev, (double*) bdev, hc_n, sizea,
                        sizeb, vt_stride_x, vt_stride_y, xdiv, blocks);
            } else {
                gpuLaunchKernel(
                        Zgpu(fd_kernel_general), dimGrid, dimBlock, 0, stream,
                        s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->ncoefs0, s_gpu->coefs0_gpu,
                        s_gpu->ncoefs1, s_gpu->coefs1_gpu,
                        s_gpu->ncoefs2, s_gpu->coefs2_gpu,
                        (double*) adev, (double*) bdev, hc_n, sizea, sizeb, xdiv,
                        blocks);
            }
        }
    } else if ((boundary & GPAW_BOUNDARY_ONLY) != 0) {
        if (use_fast) {
            if (vtdev != NULL) {
                void (*fd_kernel)(const int ncoefs, const double *c_coefs,
                                  const long *c_offsets, const double *c_coefs0,
                                  const double *c_coefs1, const double *c_coefs2,
                                  const double *a, const double *vt, double *b,
                                  const int3 c_n, const int3 c_jb,
                                  const long vt_stride_x,
                                  const long vt_stride_y, const int boundary,
                                  const int xdiv, const int blocks);
                switch (s_gpu->ncoefs0) {
                    case 3:
                        fd_kernel = Zgpu(fd_kernel2_onlyb_vt);
                        break;
                    case 5:
                        fd_kernel = Zgpu(fd_kernel4_onlyb_vt);
                        break;
                    case 7:
                        fd_kernel = Zgpu(fd_kernel6_onlyb_vt);
                        break;
                    case 9:
                        fd_kernel = Zgpu(fd_kernel8_onlyb_vt);
                        break;
                    case 11:
                    default:
                        fd_kernel = Zgpu(fd_kernel10_onlyb_vt);
                        break;
                }
                gpuLaunchKernel(
                        (*fd_kernel), dimGrid, dimBlock, 0, stream,
                        s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->coefs0_gpu, s_gpu->coefs1_gpu, s_gpu->coefs2_gpu,
                        (double*) adev, vtdev, (double*) bdev, hc_n, jb,
                        vt_stride_x, vt_stride_y, boundary, xdiv, blocks);
            } else {
                void (*fd_kernel)(const int ncoefs, const double *c_coefs,
                                  const long *c_offsets, const double *c_coefs0,
                                  const double *c_coefs1, const double *c_coefs2,
                                  const double *a, double *b, const int3 c_n,
                                  const int3 c_jb, const int boundary,
                                  const int xdiv, const int blocks);
                switch (s_gpu->ncoefs0) {
                    case 3:
                        fd_kernel = Zgpu(fd_kernel2_onlyb);
                        break;
                    case 5:
                        fd_kernel = Zgpu(fd_kernel4_onlyb);
                        break;
                    case 7:
                        fd_kernel = Zgpu(fd_kernel6_onlyb);
                        break;
                    case 9:
                        fd_kernel = Zgpu(fd_kernel8_onlyb);
                        break;
                    case 11:
                    default:
                        fd_kernel = Zgpu(fd_kernel10_onlyb);
                        break;
                }
                gpuLaunchKernel(
                        (*fd_kernel), dimGrid, dimBlock, 0, stream,
                        s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->coefs0_gpu, s_gpu->coefs1_gpu, s_gpu->coefs2_gpu,
                        (double*) adev, (double*) bdev, hc_n, jb, boundary,
                        xdiv, blocks);
            }
        } else {
            if (vtdev != NULL) {
                gpuLaunchKernel(
                        Zgpu(fd_kernel_general_onlyb_vt), dimGrid, dimBlock, 0,
                        stream, s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->ncoefs0, s_gpu->coefs0_gpu,
                        s_gpu->ncoefs1, s_gpu->coefs1_gpu,
                        s_gpu->ncoefs2, s_gpu->coefs2_gpu,
                        (double*) adev, vtdev, (double*) bdev, hc_n, jb,
                        vt_stride_x, vt_stride_y, boundary, xdiv, blocks);
            } else {
                gpuLaunchKernel(
                        Zgpu(fd_kernel_general_onlyb), dimGrid, dimBlock, 0,
                        stream, s_gpu->ncoefs, s_gpu->coefs_gpu, offsets_gpu,
                        s_gpu->ncoefs0, s_gpu->coefs0_gpu,
                        s_gpu->ncoefs1, s_gpu->coefs1_gpu,
                        s_gpu->ncoefs2, s_gpu->coefs2_gpu,
                        (double*) adev, (double*) bdev, hc_n, jb, boundary,
                        xdiv, blocks);
            }
        }
    }
    gpuCheckLastError();
}

void Zgpu(bmgs_fd_gpu)(
        const bmgsstencil_gpu* s_gpu, const Tgpu* adev, Tgpu* bdev,
        int boundary, int blocks, gpuStream_t stream)
{
    Zgpu(bmgs_fd_gpu_impl)(s_gpu, adev, NULL, bdev, boundary, blocks, stream);
}

void Zgpu(bmgs_fd_vt_gpu)(
        const bmgsstencil_gpu* s_gpu, const Tgpu* adev, const double* vtdev,
        Tgpu* bdev, int boundary, int blocks, gpuStream_t stream)
{
    Zgpu(bmgs_fd_gpu_impl)(s_gpu, adev, vtdev, bdev, boundary, blocks, stream);
}

#ifndef GPU_USE_COMPLEX
#define GPU_USE_COMPLEX
#include "fd.cpp"

int bmgs_fd_boundary_test(const bmgsstencil_gpu* s, int boundary,
                          int ndouble)
{
    int3 jb;
    int3 bjb;
    long3 hc_n;
    long3 hc_j;

    dim3 dimBlock(BLOCK_X, BLOCK_Y);

    hc_n.x = s->n[0];
    hc_n.y = s->n[1];
    hc_n.z = s->n[2] * ndouble;
    hc_j.x = s->j[0] * ndouble;
    hc_j.y = s->j[1] * ndouble;
    hc_j.z = s->j[2] * ndouble;

    jb.z = hc_j.z;
    jb.y = hc_j.y / (hc_j.z + hc_n.z);
    jb.x = hc_j.x / ((hc_j.z + hc_n.z) * hc_n.y + hc_j.y);
    if (jb.y / 2 > (int)dimBlock.y || jb.z / 2 > (int)dimBlock.x)
        return 0;

    int3 bjb1, bjb2;
    bjb1.x=0;
    bjb1.y=0;
    bjb1.z=0;
    bjb2.x=0;
    bjb2.y=0;
    bjb2.z=0;

    if ((boundary & GPAW_BOUNDARY_X0) != 0) {
        bjb1.x += jb.x / 2;
    }
    if ((boundary & GPAW_BOUNDARY_X1) != 0) {
        bjb2.x += jb.x / 2;
    }
    if ((boundary & GPAW_BOUNDARY_Y0) != 0) {
        bjb1.y += dimBlock.y;
    }
    if ((boundary & GPAW_BOUNDARY_Y1) != 0) {
        bjb2.y += dimBlock.y;
    }
    if ((boundary & GPAW_BOUNDARY_Z0) != 0) {
        bjb1.z += dimBlock.x;
    }
    if ((boundary & GPAW_BOUNDARY_Z1) != 0) {
        bjb2.z += dimBlock.x;
    }
    bjb.x = bjb1.x + bjb2.x;
    bjb.y = bjb1.y + bjb2.y;
    bjb.z = bjb1.z + bjb2.z;

    hc_n.x -= bjb.x;
    hc_n.y -= bjb.y;
    hc_n.z -= bjb.z;

    if (hc_n.x < 4 || hc_n.y < 1 || hc_n.z < 1)
        return 0;

    if ((hc_n.y / (dimBlock.y)) * (hc_n.z / (dimBlock.x)) < 20)
        return 0;

    return 1;
}

bmgsstencil_gpu bmgs_stencil_to_gpu(const bmgsstencil* s)
{
    bmgsstencil_gpu s_gpu = {};
    std::vector<long> offsets(s->ncoefs);
    std::vector<double> coefs(s->ncoefs);
    int ncoefs=0, ncoefs0=0, ncoefs1=0, ncoefs2=0;

    int n2 = (s->n[2] + s->j[2]);
    int n1 = s->j[1] + s->n[1] * n2;
    int jb[3];

    jb[2] = s->j[2];
    jb[1] = s->j[1] / n2;
    jb[0] = s->j[0] / n1;

    s_gpu.n[0] = s->n[0];
    s_gpu.n[1] = s->n[1];
    s_gpu.n[2] = s->n[2];
    s_gpu.j[0] = s->j[0];
    s_gpu.j[1] = s->j[1];
    s_gpu.j[2] = s->j[2];

    ncoefs0 = jb[0] + 1;
    ncoefs1 = jb[1];
    ncoefs2 = jb[2];

    std::vector<double> coefs0(ncoefs0, 0.0);
    std::vector<double> coefs1(ncoefs1, 0.0);
    std::vector<double> coefs2(ncoefs2, 0.0);

    for (int i=0; i < s->ncoefs; i++) {
        int offpoint = s->offsets[i] + (s->j[0] + s->j[1] + s->j[2]) / 2;
        int i0 = offpoint / n1;
        int i1 = (offpoint - i0 * n1) / n2;
        int i2 = (offpoint - i0 * n1 - i1 * n2);
        i0 -= jb[0] / 2;
        i1 -= jb[1] / 2;
        i2 -= jb[2] / 2;
        if (i1 == 0 && i2 == 0 && abs(i0) <= jb[0] / 2) {
            int offset = ncoefs0 / 2 + i0;
            coefs0[offset] += s->coefs[i];
        } else if (i0 == 0 && i1 == 0 && abs(i2) <= jb[2] / 2) {
            int offset = i2 > 0 ? ncoefs2 / 2 + i2 - 1 : ncoefs2 / 2 + i2;
            coefs2[offset] += s->coefs[i];
        } else if (i0 == 0 && i2 == 0 && abs(i1) <= jb[1] / 2) {
            int offset = i1 > 0 ? ncoefs1 / 2 + i1 - 1 : ncoefs1 / 2 + i1;
            coefs1[offset] += s->coefs[i];
        } else {
            offsets[ncoefs] = s->offsets[i];
            coefs[ncoefs] = s->coefs[i];
            ncoefs++;
        }
    }
    s_gpu.ncoefs = ncoefs;
    s_gpu.ncoefs0 = ncoefs0;
    s_gpu.ncoefs1 = ncoefs1;
    s_gpu.ncoefs2 = ncoefs2;

    s_gpu.coef_relax = s->coefs[0];

    if (ncoefs > 0) {
        gpuMalloc(&(s_gpu.coefs_gpu), sizeof(double) * ncoefs);
        gpuMemcpy(s_gpu.coefs_gpu, coefs.data(), sizeof(double) * ncoefs,
                  gpuMemcpyHostToDevice);

        gpuMalloc(&(s_gpu.offsets_gpu), sizeof(long) * ncoefs);
        gpuMemcpy(s_gpu.offsets_gpu, offsets.data(), sizeof(long) * ncoefs,
                  gpuMemcpyHostToDevice);
    }
    gpuMalloc(&(s_gpu.coefs0_gpu), sizeof(double) * ncoefs0);
    gpuMemcpy(s_gpu.coefs0_gpu, coefs0.data(), sizeof(double) * ncoefs0,
              gpuMemcpyHostToDevice);

    if (ncoefs1 > 0) {
        gpuMalloc(&(s_gpu.coefs1_gpu), sizeof(double) * ncoefs1);
        gpuMemcpy(s_gpu.coefs1_gpu, coefs1.data(), sizeof(double) * ncoefs1,
                  gpuMemcpyHostToDevice);
    }

    if (ncoefs2 > 0) {
        gpuMalloc(&(s_gpu.coefs2_gpu), sizeof(double) * ncoefs2);
        gpuMemcpy(s_gpu.coefs2_gpu, coefs2.data(), sizeof(double) * ncoefs2,
                  gpuMemcpyHostToDevice);
    }
    return s_gpu;
}

#endif
#endif
