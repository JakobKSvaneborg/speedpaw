/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Please see the accompanying LICENSE file for further information. */

#include "python_utils.h"
#include "libxc_wrapper.h"
#include <xc.h>
#if XC_MAJOR_VERSION >= 7
  #include <xc_funcs.h>
  #include <xc_funcs_removed.h>
#endif
#include "xc/xc_gpaw.h"
#include "extensions.h"
#include "gpaw_utils.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>


bool libxc_has_gpu_support()
{
#ifdef XC_FLAGS_ON_DEVICE
  // Unclear if libxc provides any stable way of checking this!
  // For now, we check if based on default flags (libxc defaults to device functionals if built with GPU support)
  return (xc_func_info_get_default_flags() & XC_FLAGS_ON_DEVICE) != 0;
#endif
  return false;
}

/** Inits the input libxc functional.
 * The macro XC(...) is needed for compatibility with old libxc.
 */
static int initialize_functional(XC(func_type) *functional, int number, int nspin, bool on_device)
{
#ifdef XC_FLAGS_ON_DEVICE
  int flags = on_device ? XC_FLAGS_ON_DEVICE : XC_FLAGS_ON_HOST;
  return XC(func_init_flags)(functional, number, nspin, flags);
#endif
  // Caller should ensure the GPU path is not attempted without supporting libxc build
  assert(!on_device);
  return XC(func_init)(functional, number, nspin);
}

/** Returns the number of internal functionals available (ie. do we have x and c or just xc)
 */
static PyObject* lxcXCFunctional_number_of_functionals(
  lxcXCFunctionalObject *self,
  [[maybe_unused]] PyObject *args)
{
  return PyLong_FromLong(self->functional[1] == NULL ? 1 : 2);
}

static void lxcXCFunctional_dealloc(lxcXCFunctionalObject *self)
{
  for (int i=0; i<2; i++)
    if (self->functional[i] != NULL) xc_func_end(self->functional[i]);

  PyObject_DEL(self);
}

static PyObject*
lxcXCFunctional_is_gga(lxcXCFunctionalObject *self, PyObject *args)
{
  int success = 0; /* assume functional is not GGA */
  // check family of most-complex functional
  if (self->functional[0]->info->family == XC_FAMILY_GGA ||
      self->functional[0]->info->family == XC_FAMILY_HYB_GGA) success = XC_FAMILY_GGA;
  return Py_BuildValue("i", success);
}

static PyObject*
lxcXCFunctional_is_mgga(lxcXCFunctionalObject *self, PyObject *args)
{
  int success = 0; /* assume functional is not MGGA */
  // check family of most-complex functional
  if (self->functional[0]->info->family == XC_FAMILY_MGGA) success = XC_FAMILY_MGGA;
  return Py_BuildValue("i", success);
}

static PyObject*
lxcXCFunctional_needs_laplacian(lxcXCFunctionalObject *self, PyObject *args)
{
  int success = 0; /* assume functional doesn't need laplacian */
  // check family of most-complex functional
  if (self->functional[0]->info->flags & XC_FLAGS_NEEDS_LAPLACIAN) success = XC_FLAGS_NEEDS_LAPLACIAN;
  return Py_BuildValue("i", success);
}

static PyObject*
lxcXCFunctional_vv10(lxcXCFunctionalObject *self, PyObject *args)
{
  int success = 0; /* assume that functional doesn't use (r)VV10 */
  // check if VV10 flag present in correlation functional (could be 0 or 1)
  if (self->functional[0]->info->flags & XC_FLAGS_VV10) {
    success = XC_FLAGS_VV10;
  } else if (self->functional[1] && self->functional[1]->info->flags & XC_FLAGS_VV10) {
    success = XC_FLAGS_VV10;
  }
  return Py_BuildValue("i", success);
}

static PyObject*
lxcXCFunctional_disable_fhc(lxcXCFunctionalObject *self, PyObject *args)
{
  int success = 1; /* assume disable fhc is present */
#if XC_MAJOR_VERSION >= 7
  short j;
  for (j = 0; j < 2; j++) {
    if (self->functional[j] == NULL) continue;
    xc_func_set_fhc_enforcement(self->functional[j], 0);
  }
#else
  /* Feature missing in older versions of Libxc */
  success = 0;
#endif
  return Py_BuildValue("i", success);
}

static PyObject*
lxcXCFunctional_set_omega(lxcXCFunctionalObject *self, PyObject *args)
{
  int success = 0; /* Assume we don't use sfat */
  int i = 0;
#if XC_MAJOR_VERSION >= 4
  double omega = 0.0;
#else
  float omega = 0.0;
#endif
  XC(func_type) *test_functional;

#if XC_MAJOR_VERSION >= 4
  if (!PyArg_ParseTuple(args, "d", &omega)) {
    PyErr_SetString(PyExc_TypeError,
		    "Gamma has to be double");
#else
  if (!PyArg_ParseTuple(args, "f", &omega)) {
    PyErr_SetString(PyExc_TypeError,
		    "Gamma has to be float");
#endif
    return NULL;
  }

  if (self->functional[0]->info->family == XC_FAMILY_HYB_GGA) {
    for (i=0; i<self->functional[0]->n_func_aux; i++) {
      test_functional = self->functional[0]->func_aux[i];
#if XC_MAJOR_VERSION >= 5
      if ((test_functional->info->number == XC_GGA_X_SFAT) ||
	  (test_functional->info->number == XC_GGA_X_SFAT_PBE)) {
	XC(func_set_ext_params)(test_functional, &omega);
#else
      if (test_functional->info->number == XC_GGA_X_SFAT) {
	XC(gga_x_sfat_set_params)(test_functional, -1, omega);
#endif /* XC_MAJOR_VERSION >= 5 */
	success = 1;
      }
    }
  }
  if (!(success)) {
    PyErr_SetString(PyExc_TypeError,
		    "Gamma can only set for range separated functionals");
    return NULL;
  }
  return Py_BuildValue("i", success);
}

// Below are changes made by cpo@slac.stanford.edu for libxc 1.2.0
// which allows passing of arrays of points to libxc routines.

// The fundamental design idea (to try to minimize code-duplication) is that
// all libxc routines have input/output arrays that get processed in
// common ways with three special exceptions: n_sg, e_g, dedn_sg.  The
// struct "xcptrlist" is used to keep track of these pointers.

// Two libxc features prevent us from using a straightforward
// interface:
// 1) libxc calls memset(0) on output arrays, preventing us
//    from adding x/c contributions "in place" without scratch arrays
// 2) for spin-polarized calculations libxc wants spin indices to be
//    dense in memory, whereas GPAW probably loops over grid indices
//    more often, so we want to keep those dense in memory.
// I asked Miguel Marques to remove the memset, and to add a "stride"
// argument to libxc routines to address the above.  He says he will
// consider it in the future.  In the meantime we have to "block"
// over gridpoints using some scratch memory.

// What is supported:
// - combined xc-functional mode
// - separate x,c functionals.
// - separate x,c can have differing complexities (e.g. one GGA, one LDA)
// - "exc_vxc" style routines for LDA/GGA/MGGA both unpolarized/polarized
// - "fxc" style routines for LDA/GGA both unpolarized/polarized
// To support a libxc routine other than exc_vxc/fxc one needs to
// copy a "Calculate" routine and change the pointer list setup, and
// associated libxc function calls.

// number of gridpoints we will "block" over when doing xc calculation
#define BLOCKSIZE 1024

// this is the maximum number of BLOCKSIZE arrays that will be put
// into scratch (depends on the "spinsize" values for the various
// arrays.  currently determined by fxc, which has input spinsizes
// of 2+3 and output spinsizes of 3+6+6 (totalling 20).
#define MAXARRAYS 20
#define LIBXCSCRATCHSIZE (BLOCKSIZE*MAXARRAYS)

struct LibXCThreadScratch {
  double buf[LIBXCSCRATCHSIZE];
  double lapl[2 * BLOCKSIZE];
  double vlapl[2 * BLOCKSIZE];
};
// Zero-initialized POD thread-local storage (no TLS constructor guard overhead;
// lapl stays zeroed across calls as LibXC never modifies it).
static thread_local LibXCThreadScratch g_libxc_tls = {};

// special cases for array behaviors:
// flag to indicate we need to add to existing values for dedn_sg
#define DEDN_SG 1
// flag to indicate we need to apply NMIN cutoff to n_sg
#define N_SG 2
// flag to indicate we need to multiply by density for e_g
#define E_G 4

typedef struct xcptr {
  double *p;
  int special;
  int spinsize;
} xcptr;

#define MAXPTR 10

typedef struct xcptrlist {
  int num;
  xcptr p[MAXPTR];
} xcptrlist;

typedef struct xcinfo {
  int nspin;
  bool spinpolarized;
  ptrdiff_t ng;
} xcinfo;

// Specialized SIMD gather/scatter helpers for spin-polarized packing
static inline void gather2_nmin(const double* GPAW_RESTRICT src,
                                double* GPAW_RESTRICT dst,
                                int np, ptrdiff_t stride)
{
  const double* GPAW_RESTRICT s0 = src;
  const double* GPAW_RESTRICT s1 = src + stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    const double v0 = s0[k];
    const double v1 = s1[k];
    dst[2 * k] = (v0 < NMIN) ? NMIN : v0;
    dst[2 * k + 1] = (v1 < NMIN) ? NMIN : v1;
  }
}

static inline void gather2(const double* GPAW_RESTRICT src,
                           double* GPAW_RESTRICT dst,
                           int np, ptrdiff_t stride)
{
  const double* GPAW_RESTRICT s0 = src;
  const double* GPAW_RESTRICT s1 = src + stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    dst[2 * k] = s0[k];
    dst[2 * k + 1] = s1[k];
  }
}

static inline void gather3(const double* GPAW_RESTRICT src,
                           double* GPAW_RESTRICT dst,
                           int np, ptrdiff_t stride)
{
  const double* GPAW_RESTRICT s0 = src;
  const double* GPAW_RESTRICT s1 = src + stride;
  const double* GPAW_RESTRICT s2 = src + 2 * stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    dst[3 * k] = s0[k];
    dst[3 * k + 1] = s1[k];
    dst[3 * k + 2] = s2[k];
  }
}

static inline void scatter2(const double* GPAW_RESTRICT src,
                            double* GPAW_RESTRICT dst,
                            int np, ptrdiff_t stride)
{
  double* GPAW_RESTRICT d0 = dst;
  double* GPAW_RESTRICT d1 = dst + stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    d0[k] = src[2 * k];
    d1[k] = src[2 * k + 1];
  }
}

static inline void scatter3(const double* GPAW_RESTRICT src,
                            double* GPAW_RESTRICT dst,
                            int np, ptrdiff_t stride)
{
  double* GPAW_RESTRICT d0 = dst;
  double* GPAW_RESTRICT d1 = dst + stride;
  double* GPAW_RESTRICT d2 = dst + 2 * stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    d0[k] = src[3 * k];
    d1[k] = src[3 * k + 1];
    d2[k] = src[3 * k + 2];
  }
}

static inline void scatteradd2(const double* GPAW_RESTRICT src,
                               double* GPAW_RESTRICT dst,
                               int np, ptrdiff_t stride)
{
  double* GPAW_RESTRICT d0 = dst;
  double* GPAW_RESTRICT d1 = dst + stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    d0[k] += src[2 * k];
    d1[k] += src[2 * k + 1];
  }
}

static inline void scatteradd3(const double* GPAW_RESTRICT src,
                               double* GPAW_RESTRICT dst,
                               int np, ptrdiff_t stride)
{
  double* GPAW_RESTRICT d0 = dst;
  double* GPAW_RESTRICT d1 = dst + stride;
  double* GPAW_RESTRICT d2 = dst + 2 * stride;
#ifdef _OPENMP
#pragma omp simd
#endif
  for (int k = 0; k < np; k++) {
    d0[k] += src[3 * k];
    d1[k] += src[3 * k + 1];
    d2[k] += src[3 * k + 2];
  }
}

// these 3 functions make the spin index closest in memory ("gather") or the
// farthest apart in memory ("scatter").  "scatteradd" adds to previous results.

static void gather(const double* src, double* dst, int np, ptrdiff_t stride, int nspins) {
  if (nspins == 2) {
    gather2(src, dst, np, stride);
    return;
  }
  if (nspins == 3) {
    gather3(src, dst, np, stride);
    return;
  }
  const double *dstend = dst + (ptrdiff_t)np * nspins;
  const double *srcend = src + (ptrdiff_t)nspins * stride;
  do {
    const double *s = src;
    do {
      *dst++ = *s; s += stride;
    } while (s < srcend);
    src++; srcend++;
  } while (dst < dstend);
}

static void scatter(const double* src, double* dst, int np, ptrdiff_t stride, int nspins) {
  if (nspins == 2) {
    scatter2(src, dst, np, stride);
    return;
  }
  if (nspins == 3) {
    scatter3(src, dst, np, stride);
    return;
  }
  const double *srcend = src + (ptrdiff_t)np * nspins;
  const double *dstend = dst + (ptrdiff_t)nspins * stride;
  do {
    double *d = dst;
    do {
      *d = *src++; d += stride;
    } while (d < dstend);
    dst++; dstend++;
  } while (src < srcend);
}

static void scatteradd(const double* src, double* dst, int np, ptrdiff_t stride, int nspins) {
  if (nspins == 2) {
    scatteradd2(src, dst, np, stride);
    return;
  }
  if (nspins == 3) {
    scatteradd3(src, dst, np, stride);
    return;
  }
  const double *srcend = src + (ptrdiff_t)np * nspins;
  const double *dstend = dst + (ptrdiff_t)nspins * stride;
  do {
    double *d = dst;
    do {
      *d += *src++; d += stride;
    } while (d < dstend);
    dst++; dstend++;
  } while (src < srcend);
}

// set up the pointers into the scratch area, leaving space for each of the arrays

static void setupblockptrs(const xcinfo *info,
			   const xcptrlist *inlist, const xcptrlist *outlist,
			   double **inblocklist, double **outblocklist,
			   double *scratch_buf,
			   int blocksize) {
  (void)info;
  // set up the block pointers we are going to use in the "scratch" space
  double *next = scratch_buf;
  for (int i=0; i<inlist->num; i++) {
    inblocklist[i] = next;
    next+=blocksize*inlist->p[i].spinsize;
  }
  for (int i=0; i<outlist->num; i++) {
    outblocklist[i] = next;
    next+=blocksize*outlist->p[i].spinsize;
  }
  // check that we fit in the scratch space
  // if we don't, then we need to increase MAXARRAY
  assert((next - scratch_buf) <= LIBXCSCRATCHSIZE);
}

// copy a piece of the full data into the block for processing by libxc

static void data2block(const xcinfo *info,
		       const xcptrlist *inlist, double *inblocklist[],
		       int blocksize) {

  // copy data into the block, taking into account special cases
  for (int i=0; i<inlist->num; i++) {
    const double *ptr = inlist->p[i].p;
    double* block = inblocklist[i];
    if (info->spinpolarized) {
      if (inlist->p[i].special&N_SG) {
        gather2_nmin(ptr, block, blocksize, info->ng);
      } else {
        gather(ptr, block, blocksize, info->ng, inlist->p[i].spinsize);
      }
    } else {
      // don't copy sigma and tau for non-spin-polarized.
      // use input arrays instead to save time. have to
      // copy n_g however, because of the NMIN patch.
      if (inlist->p[i].special&N_SG) {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int k = 0; k < blocksize; k++)
          block[k] = (ptr[k] < NMIN) ? NMIN : ptr[k];
      }
    }
  }
}

// copy the data from the block back into its final resting place

static void block2data(const xcinfo *info, double *outblocklist[], const xcptrlist *outlist,
		       const double *n_sg, int blocksize) {
  for (int i=0; i<outlist->num; i++) {
    double *ptr = outlist->p[i].p; double* block = outblocklist[i];
    if (outlist->p[i].special&E_G) {
      if (info->spinpolarized) {
#ifdef _OPENMP
#pragma omp simd
#endif
	for (int k=0; k<blocksize; k++)
	  ptr[k]=(n_sg[k*2]+n_sg[k*2+1])*block[k];
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
	for (int k=0; k<blocksize; k++) ptr[k]=n_sg[k]*block[k];
      }
    } else if (outlist->p[i].special&DEDN_SG) {
      if (info->spinpolarized) {
	scatteradd(block,ptr,blocksize,info->ng,outlist->p[i].spinsize); // need to add to pre-existing values
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
	for (int k=0; k<blocksize; k++) ptr[k]+=block[k]; // need to add to pre-existing values
      }
    } else {
      if (info->spinpolarized) {
	scatter(block,ptr,blocksize,info->ng,outlist->p[i].spinsize);
      } else {
	memcpy(ptr,block,blocksize*sizeof(double));
      }
    }
  }
}

// copy the data from the block back into its final resting place, but add to previous results

static void block2dataadd(const xcinfo *info, double *outblocklist[], const xcptrlist *outlist,
			  const double *n_sg, int blocksize, int noutcopy) {
  for (int i=0; i<noutcopy; i++) {
    double *ptr = outlist->p[i].p; double* block = outblocklist[i];
    if (outlist->p[i].special&E_G) {
      if (info->spinpolarized) {
#ifdef _OPENMP
#pragma omp simd
#endif
	for (int k=0; k<blocksize; k++)
	  ptr[k]+=(n_sg[k*2]+n_sg[k*2+1])*block[k];
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
	for (int k=0; k<blocksize; k++) ptr[k]+=n_sg[k]*block[k];
      }
    } else {
      if (info->spinpolarized) {
	scatteradd(block,ptr,blocksize,info->ng,outlist->p[i].spinsize);
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
	for (int k=0; k<blocksize; k++) ptr[k]+=block[k];
      }
    }
  }
}

static inline bool libxc_disjoint(const void* a, size_t na,
                                  const void* b, size_t nb)
{
  if (!a || !b || na == 0 || nb == 0)
    return true;
  uintptr_t a_beg = reinterpret_cast<uintptr_t>(a);
  uintptr_t a_end = a_beg + na * sizeof(double);
  uintptr_t b_beg = reinterpret_cast<uintptr_t>(b);
  uintptr_t b_end = b_beg + nb * sizeof(double);
  return (a_end <= b_beg) || (b_end <= a_beg);
}

static inline void eval_libxc_block(
    XC(func_type)* const functional[2],
    bool spinpolarized,
    bool allow_direct,
    ptrdiff_t ng,
    ptrdiff_t off,
    int bs,
    const double* n_base,
    const double* sigma_base,
    const double* tau_base,
    double* e_base,
    double* dedn_base,
    double* dedsigma_base,
    double* dedtau_base,
    LibXCThreadScratch& tls)
{
  const int family0 = functional[0]->info->family;
  const bool need_gga = (family0 == XC_FAMILY_MGGA ||
                         family0 == XC_FAMILY_HYB_GGA ||
                         family0 == XC_FAMILY_GGA);
  const bool need_mgga = (family0 == XC_FAMILY_MGGA);

  // Partition thread-local scratch buffer:
  // n_block[2*bs], sigma_block[3*bs], tau_block[2*bs],
  // e_block[bs], dedn_block[2*bs], dedsigma_block[3*bs], dedtau_block[2*bs]
  double* next = tls.buf;
  double* n_block = next;          next += (size_t)bs * 2;
  double* sigma_block = next;      next += (size_t)bs * 3;
  double* tau_block = next;        next += (size_t)bs * 2;
  double* e_block = next;          next += (size_t)bs;
  double* dedn_block = next;       next += (size_t)bs * 2;
  double* dedsigma_block = next;   next += (size_t)bs * 3;
  double* dedtau_block = next;     next += (size_t)bs * 2;
  assert((next - tls.buf) <= LIBXCSCRATCHSIZE);

  const double* sigma_in = nullptr;
  const double* tau_in = nullptr;
  if (spinpolarized) {
    gather2_nmin(n_base + off, n_block, bs, ng);
    if (need_gga) {
      gather3(sigma_base + off, sigma_block, bs, ng);
      sigma_in = sigma_block;
    }
    if (need_mgga) {
      gather2(tau_base + off, tau_block, bs, ng);
      tau_in = tau_block;
    }
  } else {
    const double* n_in = n_base + off;
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int k = 0; k < bs; k++)
      n_block[k] = (n_in[k] < NMIN) ? NMIN : n_in[k];
    if (need_gga) {
      if (allow_direct) {
        sigma_in = sigma_base + off;
      } else {
        std::memcpy(sigma_block, sigma_base + off, (size_t)bs * sizeof(double));
        sigma_in = sigma_block;
      }
    }
    if (need_mgga) {
      if (allow_direct) {
        tau_in = tau_base + off;
      } else {
        std::memcpy(tau_block, tau_base + off, (size_t)bs * sizeof(double));
        tau_in = tau_block;
      }
    }
  }

  double* e_out = e_base + off;
  double* dedn_out = dedn_base + off;
  double* dedsigma_out = need_gga ? (dedsigma_base + off) : nullptr;
  double* dedtau_out = need_mgga ? (dedtau_base + off) : nullptr;

  for (int i = 0; i < 2; i++) {
    XC(func_type)* func = functional[i];
    if (func == NULL)
      continue;

    const bool direct0 = (i == 0) && allow_direct;
    double* e_dst = direct0 ? e_out : e_block;
    double* dedn_dst = dedn_block;
    double* dedsigma_dst = (direct0 && !spinpolarized) ? dedsigma_out : dedsigma_block;
    double* dedtau_dst = (direct0 && !spinpolarized) ? dedtau_out : dedtau_block;

    int noutcopy = 0;
    switch (func->info->family) {
    case XC_FAMILY_LDA:
      xc_lda_exc_vxc(func, bs, n_block, e_dst, dedn_dst);
      noutcopy = 2;
      break;
    case XC_FAMILY_HYB_GGA:
    case XC_FAMILY_GGA:
      xc_gga_exc_vxc(func, bs, n_block, sigma_in, e_dst,
                     dedn_dst, dedsigma_dst);
      noutcopy = 3;
      break;
    case XC_FAMILY_MGGA:
      xc_mgga_exc_vxc(func, bs, n_block, sigma_in, tls.lapl,
                      tau_in, e_dst, dedn_dst, dedsigma_dst, tls.vlapl,
                      dedtau_dst);
      noutcopy = 4;
      break;
    }

    if (i == 0) {
      if (spinpolarized) {
        if (direct0) {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (int k = 0; k < bs; k++)
            e_out[k] *= (n_block[2 * k] + n_block[2 * k + 1]);
        } else {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (int k = 0; k < bs; k++)
            e_out[k] = (n_block[2 * k] + n_block[2 * k + 1]) * e_block[k];
        }
        scatteradd2(dedn_block, dedn_out, bs, ng);
        if (need_gga)
          scatter3(dedsigma_block, dedsigma_out, bs, ng);
        if (need_mgga)
          scatter2(dedtau_block, dedtau_out, bs, ng);
      } else {
        if (direct0) {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (int k = 0; k < bs; k++) {
            e_out[k] *= n_block[k];
            dedn_out[k] += dedn_block[k];
          }
        } else {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (int k = 0; k < bs; k++) {
            e_out[k] = n_block[k] * e_block[k];
            dedn_out[k] += dedn_block[k];
          }
          if (need_gga)
            std::memcpy(dedsigma_out, dedsigma_block,
                        (size_t)bs * sizeof(double));
          if (need_mgga)
            std::memcpy(dedtau_out, dedtau_block, (size_t)bs * sizeof(double));
        }
      }
    } else {
      if (spinpolarized) {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int k = 0; k < bs; k++)
          e_out[k] += (n_block[2 * k] + n_block[2 * k + 1]) * e_block[k];
        scatteradd2(dedn_block, dedn_out, bs, ng);
        if (noutcopy >= 3)
          scatteradd3(dedsigma_block, dedsigma_out, bs, ng);
        if (noutcopy >= 4)
          scatteradd2(dedtau_block, dedtau_out, bs, ng);
      } else {
#ifdef _OPENMP
#pragma omp simd
#endif
        for (int k = 0; k < bs; k++) {
          e_out[k] += n_block[k] * e_block[k];
          dedn_out[k] += dedn_block[k];
        }
        if (noutcopy >= 3) {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (int k = 0; k < bs; k++)
            dedsigma_out[k] += dedsigma_block[k];
        }
        if (noutcopy >= 4) {
#ifdef _OPENMP
#pragma omp simd
#endif
          for (int k = 0; k < bs; k++)
            dedtau_out[k] += dedtau_block[k];
        }
      }
    }
  }
}

static PyObject*
lxcXCFunctional_Calculate(lxcXCFunctionalObject *self, PyObject *args)
{
  PyArrayObject* py_n_sg = NULL;
  PyArrayObject* py_sigma_xg = NULL;
  PyArrayObject* py_e_g = NULL;
  PyArrayObject* py_dedn_sg = NULL;
  PyArrayObject* py_dedsigma_xg = NULL;
  PyArrayObject* py_tau_sg = NULL;
  PyArrayObject* py_dedtau_sg = NULL;

  if (!PyArg_ParseTuple(args, "OOO|OOOO", &py_e_g,
			&py_n_sg, &py_dedn_sg,
			&py_sigma_xg, &py_dedsigma_xg,
			&py_tau_sg, &py_dedtau_sg))
    return NULL;

  const bool spinpolarized = (self->nspin == 2);
  const ptrdiff_t ng = (ptrdiff_t)PyArray_DIMS(py_e_g)[0];
  if (ng <= 0)
    Py_RETURN_NONE;

  const int family0 = self->functional[0]->info->family;
  const bool need_gga = (family0 == XC_FAMILY_MGGA ||
                         family0 == XC_FAMILY_HYB_GGA ||
                         family0 == XC_FAMILY_GGA);
  const bool need_mgga = (family0 == XC_FAMILY_MGGA);

  const double* n_base = DOUBLEP(py_n_sg);
  const double* sigma_base = need_gga ? DOUBLEP(py_sigma_xg) : nullptr;
  const double* tau_base = need_mgga ? DOUBLEP(py_tau_sg) : nullptr;
  double* e_base = DOUBLEP(py_e_g);
  double* dedn_base = DOUBLEP(py_dedn_sg);
  double* dedsigma_base = need_gga ? DOUBLEP(py_dedsigma_xg) : nullptr;
  double* dedtau_base = need_mgga ? DOUBLEP(py_dedtau_sg) : nullptr;

  const size_t len_e = (size_t)ng;
  const size_t len_s = (size_t)self->nspin * (size_t)ng;
  const size_t len_sig = (size_t)(spinpolarized ? 3 : 1) * (size_t)ng;
  const bool no_alias =
      libxc_disjoint(e_base, len_e, n_base, len_s) &&
      libxc_disjoint(e_base, len_e, sigma_base, len_sig) &&
      libxc_disjoint(e_base, len_e, tau_base, len_s) &&
      libxc_disjoint(e_base, len_e, dedn_base, len_s) &&
      libxc_disjoint(e_base, len_e, dedsigma_base, len_sig) &&
      libxc_disjoint(e_base, len_e, dedtau_base, len_s) &&
      libxc_disjoint(dedn_base, len_s, n_base, len_s) &&
      libxc_disjoint(dedn_base, len_s, sigma_base, len_sig) &&
      libxc_disjoint(dedn_base, len_s, tau_base, len_s) &&
      libxc_disjoint(dedn_base, len_s, dedsigma_base, len_sig) &&
      libxc_disjoint(dedn_base, len_s, dedtau_base, len_s) &&
      libxc_disjoint(dedsigma_base, len_sig, n_base, len_s) &&
      libxc_disjoint(dedsigma_base, len_sig, sigma_base, len_sig) &&
      libxc_disjoint(dedsigma_base, len_sig, tau_base, len_s) &&
      libxc_disjoint(dedsigma_base, len_sig, dedtau_base, len_s) &&
      libxc_disjoint(dedtau_base, len_s, n_base, len_s) &&
      libxc_disjoint(dedtau_base, len_s, sigma_base, len_sig) &&
      libxc_disjoint(dedtau_base, len_s, tau_base, len_s);

  const ptrdiff_t nblocks = (ng + BLOCKSIZE - 1) / BLOCKSIZE;
  int nthreads = 1;
#ifdef _OPENMP
  if (no_alias && !self->on_device && nblocks >= 2) {
    int max_t = omp_get_max_threads();
    if (max_t > 1) {
      int cap = (nblocks < 64) ? (int)nblocks : 64;
      nthreads = std::min(max_t, cap);
    }
  }
#endif

  if (nthreads <= 1) {
    LibXCThreadScratch& tls = g_libxc_tls;
    for (ptrdiff_t b = 0; b < nblocks; b++) {
      const ptrdiff_t off = b * BLOCKSIZE;
      const int bs = (int)std::min<ptrdiff_t>(BLOCKSIZE, ng - off);
      eval_libxc_block(self->functional, spinpolarized, no_alias, ng, off, bs,
                       n_base, sigma_base, tau_base,
                       e_base, dedn_base, dedsigma_base, dedtau_base, tls);
    }
  } else {
    #pragma omp parallel num_threads(nthreads)
    {
      LibXCThreadScratch& tls = g_libxc_tls;
      #pragma omp for schedule(static)
      for (ptrdiff_t b = 0; b < nblocks; b++) {
        const ptrdiff_t off = b * BLOCKSIZE;
        const int bs = (int)std::min<ptrdiff_t>(BLOCKSIZE, ng - off);
        eval_libxc_block(self->functional, spinpolarized, true, ng, off, bs,
                         n_base, sigma_base, tau_base,
                         e_base, dedn_base, dedsigma_base, dedtau_base, tls);
      }
    }
  }

  Py_RETURN_NONE;
}

static PyObject*
lxcXCFunctional_CalculateFXC(lxcXCFunctionalObject *self, PyObject *args)
{
  PyArrayObject* py_n_sg=NULL;
  PyArrayObject* py_v2rho2_xg=NULL;
  PyArrayObject* py_sigma_xg=NULL;
  PyArrayObject* py_v2rhosigma_yg=NULL;
  PyArrayObject* py_v2sigma2_yg=NULL;
  if (!PyArg_ParseTuple(args, "OO|OOO", &py_n_sg, &py_v2rho2_xg,
			&py_sigma_xg, &py_v2rhosigma_yg, &py_v2sigma2_yg))
    return NULL;

  xcinfo info;
  info.nspin = self->nspin;
  info.spinpolarized = (info.nspin==2);
  info.ng = (info.spinpolarized) ? PyArray_DIMS(py_n_sg)[0]/2 : PyArray_DIMS(py_n_sg)[0];

  xcptrlist inlist,outlist;
  inlist.num=0;
  outlist.num=0;

  int blocksize = BLOCKSIZE;
  int remaining = info.ng;

  // setup pointers using most complex functional
  switch(self->functional[0]->info->family)
    {
    case XC_FAMILY_MGGA:
      // not supported
      assert(self->functional[0]->info->family != XC_FAMILY_MGGA);
      // don't break here since MGGA also needs GGA ptrs
    case XC_FAMILY_HYB_GGA:
    case XC_FAMILY_GGA:
      inlist.p[1].p = DOUBLEP(py_sigma_xg);
      inlist.p[1].special = 0;
      inlist.p[1].spinsize = 3;
      inlist.num++;
      outlist.p[1].p = DOUBLEP(py_v2rhosigma_yg);
      outlist.p[1].special = 0;
      outlist.p[1].spinsize = 6;
      outlist.p[2].p = DOUBLEP(py_v2sigma2_yg);
      outlist.p[2].special = 0;
      outlist.p[2].spinsize = 6;
      outlist.num+=2;
      // don't break here since GGA also needs LDA ptrs
    case XC_FAMILY_LDA:
      inlist.p[0].p = DOUBLEP(py_n_sg);
      inlist.p[0].special = N_SG;
      inlist.p[0].spinsize = 2;
      inlist.num += 1;
      outlist.p[0].p = DOUBLEP(py_v2rho2_xg);
      outlist.p[0].special = 0;
      outlist.p[0].spinsize = 3;
      outlist.num++;
    }

  assert(inlist.num < MAXPTR);
  assert(outlist.num < MAXPTR);

  double *inblock[MAXPTR];
  double *outblock[MAXPTR];
  setupblockptrs(&info, &inlist, &outlist, &inblock[0], &outblock[0],
                 g_libxc_tls.buf, blocksize);
  if (remaining <= 0)
    Py_RETURN_NONE;

  do {
    blocksize = blocksize<remaining ? blocksize : remaining;
    data2block(&info, &inlist, inblock, blocksize);
    double *n_sg = inblock[0];
    double *sigma_xg;
    if (info.spinpolarized) {
      sigma_xg = inblock[1];
    } else {
      sigma_xg = inlist.p[1].p;
    }
    double *v2rho2 = outblock[0];
    double *v2rhosigma = outblock[1];
    double *v2sigma2 = outblock[2];
    for (int i=0; i<2; i++) {
      if (self->functional[i] == NULL) continue;
      XC(func_type) *func = self->functional[i];
      int noutcopy=0;
      switch(func->info->family)
	{
	case XC_FAMILY_LDA:
	  xc_lda_fxc(func, blocksize, n_sg, v2rho2);
	  noutcopy = 1; // potentially decrease the size for block2dataadd if second functional less complex.
	  break;
	case XC_FAMILY_HYB_GGA:
	case XC_FAMILY_GGA:
	  xc_gga_fxc(func, blocksize, n_sg, sigma_xg,
		     v2rho2, v2rhosigma, v2sigma2);
	  noutcopy = 3; // potentially decrease the size for block2dataadd if second functional less complex.
	  break;
	case XC_FAMILY_MGGA:
	  // not supported by GPAW yet, so crash
	  assert (func->info->family!=XC_FAMILY_MGGA);
	  break;
	}
      // if we have more than 1 functional, add results
      // canonical example: adding "x" results to "c"
      if (i==0)
	block2data(&info, &outblock[0], &outlist, n_sg, blocksize);
      else
	block2dataadd(&info, &outblock[0], &outlist, n_sg, blocksize, noutcopy);
    }

    for (int i=0; i<inlist.num; i++) inlist.p[i].p+=blocksize;
    for (int i=0; i<outlist.num; i++) outlist.p[i].p+=blocksize;

    remaining -= blocksize;
  } while (remaining>0);

  Py_RETURN_NONE;
}


static PyObject*
lxcXCFunctional_tb09(lxcXCFunctionalObject *self, PyObject *args)
{
    double c;
    PyArrayObject* n_g;
    PyArrayObject* sigma_g;
    PyArrayObject* lapl_g;
    PyArrayObject* tau_g;
    PyArrayObject* v_g;
    PyArrayObject* vx_g;  // for vsigma, vtau, vlapl
    if (!PyArg_ParseTuple(args, "dOOOOOO",
			  &c, &n_g, &sigma_g, &lapl_g, &tau_g, &v_g, &vx_g))
	return NULL;
#if XC_MAJOR_VERSION >= 4
    xc_func_set_ext_params(self->functional[0], &c);
#else
    xc_mgga_x_tb09_set_params(self->functional[0], c);
#endif
    xc_mgga_vxc(self->functional[0], PyArray_DIM(n_g, 0),
      (const double*) PyArray_DATA(n_g),
      (const double*) PyArray_DATA(sigma_g),
      (const double*) PyArray_DATA(lapl_g),
      (const double*) PyArray_DATA(tau_g),
      (double*) PyArray_DATA(v_g),
      (double*) PyArray_DATA(vx_g),
      (double*) PyArray_DATA(vx_g),
      (double*) PyArray_DATA(vx_g)
    );

    Py_RETURN_NONE;
}

static PyMethodDef lxcXCFunctional_Methods[] = {
  {"is_gga",
   (PyCFunction)lxcXCFunctional_is_gga, METH_VARARGS, 0},
  {"is_mgga",
   (PyCFunction)lxcXCFunctional_is_mgga, METH_VARARGS, 0},
  {"needs_laplacian",
   (PyCFunction)lxcXCFunctional_needs_laplacian, METH_VARARGS, 0},
  {"vv10",
   (PyCFunction)lxcXCFunctional_vv10, METH_VARARGS, 0},
  {"disable_fhc",
   (PyCFunction)lxcXCFunctional_disable_fhc, METH_VARARGS, 0},
  {"set_omega",
   (PyCFunction)lxcXCFunctional_set_omega, METH_VARARGS, 0},
   {"number_of_functionals",
   (PyCFunction)lxcXCFunctional_number_of_functionals, METH_NOARGS, 0},
  {"calculate",
   (PyCFunction)lxcXCFunctional_Calculate, METH_VARARGS, 0},
  {"calculate_fxc_spinpaired",
   (PyCFunction)lxcXCFunctional_CalculateFXC, METH_VARARGS, 0},
  {"tb09",
   (PyCFunction)lxcXCFunctional_tb09, METH_VARARGS, 0},
  {NULL, NULL, 0, NULL}
};


PyTypeObject lxcXCFunctionalType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "lxcXCFunctional",
    sizeof(lxcXCFunctionalObject),
    0,
    (destructor)lxcXCFunctional_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    "LibXCFunctional object",
    0, 0, 0, 0, 0, 0,
    lxcXCFunctional_Methods
};


PyObject * NewlxcXCFunctionalObject(PyObject *obj, PyObject *args)
{
  int xc, x, c; /* functionals identifier number */
  int nspin; /* XC_UNPOLARIZED or XC_POLARIZED  */
  int on_device = 0;

  if (!PyArg_ParseTuple(args, "iiii|p", &xc, &x, &c, &nspin, &on_device)) {
    return NULL;
  }

  if ((bool)on_device && !libxc_has_gpu_support())
  {
      PyErr_SetString(PyExc_RuntimeError, "Requires Libxc built with GPU support");
      return NULL;
  }

  /* checking if the numbers xc x c are valid is done at python level */

  lxcXCFunctionalObject *self = PyObject_NEW(lxcXCFunctionalObject,
					     &lxcXCFunctionalType);

  if (self == NULL){
    return NULL;
  }

  self->on_device = (bool)on_device;

  assert(nspin==XC_UNPOLARIZED || nspin==XC_POLARIZED);
  self->nspin = nspin; /* must be common to x and c, so declared redundantly */

  int number,family,familyx,familyc;

  if (xc != -1) {
    xc_family_from_id(xc,&family,&number);
    assert (family != XC_FAMILY_UNKNOWN);
    initialize_functional(&self->xc_functional, xc, nspin, self->on_device);
    self->functional[0]=&self->xc_functional;
    self->functional[1]=NULL;
  } else {
    assert (x!=-1 || c!=-1);

    if (x!=-1) {
      xc_family_from_id(x,&familyx,&number);
      assert (familyx != XC_FAMILY_UNKNOWN);
      initialize_functional(&self->x_functional, x, nspin, self->on_device);
    }
    if (c!=-1) {
      xc_family_from_id(c,&familyc,&number);
      assert (familyc != XC_FAMILY_UNKNOWN);
      initialize_functional(&self->c_functional, c, nspin, self->on_device);
    }

    if (x!=-1 && c!=-1) {
      /* put most complex functional first */
      /* important for later loops over functionals */
      if (familyx == XC_FAMILY_MGGA) {
	self->functional[0]=&self->x_functional;
	self->functional[1]=&self->c_functional;
      } else if (familyc == XC_FAMILY_MGGA) {
	self->functional[0]=&self->c_functional;
	self->functional[1]=&self->x_functional;
      } else if (familyx == XC_FAMILY_GGA || familyx == XC_FAMILY_HYB_GGA) {
	self->functional[0]=&self->x_functional;
	self->functional[1]=&self->c_functional;
      } else {
	// either c is GGA, or both are LDA (so don't care)
      self->functional[0]=&self->c_functional;
      self->functional[1]=&self->x_functional;
      }
    } else if (x!=-1) {
      self->functional[0]=&self->x_functional;
      self->functional[1]=NULL;
    } else if (c!=-1) {
      self->functional[0]=&self->c_functional;
      self->functional[1]=NULL;
    }
  }

  return (PyObject*)self;
}

PyObject * lxcXCFuncNum(PyObject *obj, PyObject *args)
{
  char *funcname;
  if (!PyArg_ParseTuple(args, "s", &funcname)) {
    return NULL;
  }

  int num = XC(functional_get_number)(funcname);
  if (num != -1)
    return Py_BuildValue("i",num);
  else
    Py_RETURN_NONE;
}
