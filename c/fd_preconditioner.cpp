/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Copyright (C) 2005-2020  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information.

 Pure C implementation of preconditioner                           */


#include "python_utils.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#include "extensions.h"
#include "gpaw_utils.h"
#include "operators.h"
#include "transformers.h"
#include "threading.h"

#include <cstdlib>
#include <cstring>  // for memcpy
#include <cassert>

#define DIMS_SAME(a, b) (PyArray_NDIM(a) == PyArray_NDIM(b) && \
                         memcmp(PyArray_DIMS(a), \
                                PyArray_DIMS(b), \
                                PyArray_NDIM(a) * sizeof(PyArray_DIMS(a)[0])) == 0)

/*
 * Implements the computational part of the preconditioner in C.
 * Component-wise operations on complex arrays are performed on the underlying
 * real/imaginary double streams of length 2 * size, enabling uniform SIMD
 * vectorization and fused passes across fine and coarse grids.
 */

PyObject *fd_precond(PyObject *self, PyObject *args)
{
    PyArrayObject *d0, *q0, *r1, *d1, *q1, *r2, *d2, *q2;
    PyArrayObject *residuals;
    PyObject *nresiduals_obj, *phases_obj = Py_None;
    TransformerObject *rest0, *rest1, *intp1, *intp2;
    OperatorObject *kin0, *kin1, *kin2;
    double step;
    size_t size0, size1, size2;  /* Grid sizes on different levels */
    int nin;

    if (PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOOOd|O",
                &rest0, &rest1, &intp1, &intp2, &kin0, &kin1, &kin2,
                &d0, &q0, &r1, &d1, &q1, &r2, &d2, &q2,
                &residuals, &nresiduals_obj, &step, &phases_obj) == 0)
        return NULL;

    if (!PyArray_Check((PyObject*)residuals) ||
        !PyArray_Check((PyObject*)d0) || !PyArray_Check((PyObject*)q0) ||
        !PyArray_Check((PyObject*)r1) || !PyArray_Check((PyObject*)d1) ||
        !PyArray_Check((PyObject*)q1) || !PyArray_Check((PyObject*)r2) ||
        !PyArray_Check((PyObject*)d2) || !PyArray_Check((PyObject*)q2)) {
        PyErr_SetString(PyExc_TypeError, "All array arguments must be numpy arrays.");
        return NULL;
    }

    const int ndouble = kin0->bc->ndouble;
    if (rest0->bc->ndouble != ndouble || rest1->bc->ndouble != ndouble ||
        intp1->bc->ndouble != ndouble || intp2->bc->ndouble != ndouble ||
        kin1->bc->ndouble != ndouble || kin2->bc->ndouble != ndouble) {
        PyErr_SetString(PyExc_ValueError,
                        "Inconsistent real/complex precision across operators.");
        return NULL;
    }
    const int expected_type = (ndouble == 1) ? NPY_DOUBLE : NPY_CDOUBLE;

    if (!PyArray_ISCARRAY_RO(residuals) ||
        !PyArray_ISCARRAY(d0) || !PyArray_ISCARRAY(q0) ||
        !PyArray_ISCARRAY(r1) || !PyArray_ISCARRAY(d1) ||
        !PyArray_ISCARRAY(q1) || !PyArray_ISCARRAY(r2) ||
        !PyArray_ISCARRAY(d2) || !PyArray_ISCARRAY(q2)) {
        PyErr_SetString(PyExc_TypeError,
                        "residuals and work arrays must be C-contiguous.");
        return NULL;
    }
    if (PyArray_TYPE(residuals) != expected_type ||
        PyArray_TYPE(d0) != expected_type || PyArray_TYPE(q0) != expected_type ||
        PyArray_TYPE(r1) != expected_type || PyArray_TYPE(d1) != expected_type ||
        PyArray_TYPE(q1) != expected_type || PyArray_TYPE(r2) != expected_type ||
        PyArray_TYPE(d2) != expected_type || PyArray_TYPE(q2) != expected_type) {
        PyErr_SetString(PyExc_TypeError,
                        "residuals and work arrays must match operator dtype.");
        return NULL;
    }
    if (PyArray_DATA(d0) == PyArray_DATA(residuals)) {
        PyErr_SetString(PyExc_ValueError,
                        "Output d0 must not alias residuals.");
        return NULL;
    }

    /* Resolve the number of input grids. Array residuals can contain
     * either a single or multiple grids. */
    nin = 1;
    if (PyArray_NDIM(residuals) == 4)
        nin = (int)PyArray_DIMS(residuals)[0];
    else if (PyArray_NDIM(residuals) != 3) {
        PyErr_SetString(PyExc_TypeError, "Bad array dimension.");
        return NULL;
    }
    assert(nin >= 0);

    if (PyArray_NDIM(d0) != 4 || PyArray_NDIM(q0) != 4 ||
        PyArray_NDIM(r1) != 4 || PyArray_NDIM(d1) != 4 || PyArray_NDIM(q1) != 4 ||
        PyArray_NDIM(r2) != 4 || PyArray_NDIM(d2) != 4 || PyArray_NDIM(q2) != 4) {
        PyErr_SetString(PyExc_TypeError,
                "Work arrays do not have 4 dimensions.");
        return NULL;
    }

    /* Calculate the size of a single grid on every level of coarseness. */
    size0 = (size_t)PyArray_DIMS(d0)[1] * PyArray_DIMS(d0)[2] * PyArray_DIMS(d0)[3];
    size1 = (size_t)PyArray_DIMS(d1)[1] * PyArray_DIMS(d1)[2] * PyArray_DIMS(d1)[3];
    size2 = (size_t)PyArray_DIMS(d2)[1] * PyArray_DIMS(d2)[2] * PyArray_DIMS(d2)[3];

    PyArrayObject* nresiduals = NULL;
    if (nresiduals_obj != NULL && nresiduals_obj != Py_None) {
        if (!PyArray_Check(nresiduals_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "nresiduals must be a numpy array or None.");
            return NULL;
        }
        nresiduals = (PyArrayObject*)nresiduals_obj;
        if (!PyArray_ISCARRAY_RO(nresiduals) ||
            PyArray_TYPE(nresiduals) != expected_type) {
            PyErr_SetString(PyExc_TypeError,
                            "nresiduals must be contiguous and match operator dtype.");
            return NULL;
        }
        if (!DIMS_SAME(residuals, nresiduals)) {
            PyErr_SetString(PyExc_TypeError,
              "Arrays residuals and nresiduals do not have the same shape.");
            return NULL;
        }
    }

    if (!DIMS_SAME(d0, q0)) {
        PyErr_SetString(PyExc_TypeError,
          "Arrays d0 and q0 do not have the same shape.");
        return NULL;
    }
    if (!DIMS_SAME(d1, r1) || !DIMS_SAME(d1, q1)) {
        PyErr_SetString(PyExc_TypeError,
          "Arrays d1, q1, r1 do not have the same shape.");
        return NULL;
    }
    if (!DIMS_SAME(d2, r2) || !DIMS_SAME(d2, q2)) {
        PyErr_SetString(PyExc_TypeError,
          "Arrays d2, q2, r2 do not have the same shape.");
        return NULL;
    }
    if ((PyArray_NDIM(residuals) == 3 &&
            memcmp(PyArray_DIMS(residuals), PyArray_DIMS(d0) + 1,
              3 * sizeof(PyArray_DIMS(d0)[0])) != 0) &&
            !DIMS_SAME(residuals, d0)) {
        PyErr_SetString(PyExc_TypeError,
          "Input grid shape does not match with arrays d0 and q0.");
        return NULL;
    }
    if (nin != PyArray_DIMS(d0)[0] ||
            nin != PyArray_DIMS(d1)[0] ||
            nin != PyArray_DIMS(d2)[0]) {
        PyErr_SetString(PyExc_TypeError,
          "Number of input grids does not match with work arrays.");
        return NULL;
    }

    bool real = (ndouble == 1);

    const double_complex* ph = NULL;
    if (!real) {
        if (phases_obj == NULL || phases_obj == Py_None ||
            !PyArray_Check(phases_obj)) {
            PyErr_SetString(PyExc_TypeError,
                            "phases must be a numpy array for complex inputs.");
            return NULL;
        }
        PyArrayObject* ph_arr = (PyArrayObject*)phases_obj;
        if (PyArray_TYPE(ph_arr) != NPY_CDOUBLE ||
            !PyArray_ISCARRAY_RO(ph_arr) ||
            PyArray_SIZE(ph_arr) != 6) {
            PyErr_SetString(PyExc_ValueError,
                            "phases must be a contiguous complex128 array of size 6.");
            return NULL;
        }
        ph = COMPLEXP(ph_arr);
    }

    if (nin == 0)
        Py_RETURN_NONE;

    // Chunk size must depend only on domain-invariant inputs across MPI ranks.
    int chunksize = (nin >= 4) ? 4 : ((nin > 0) ? nin : 1);

    int max_threads = 1;
#ifdef _OPENMP
    max_threads = omp_get_max_threads();
#endif
    bc_ensure_threads(rest0->bc, max_threads);
    bc_ensure_threads(rest1->bc, max_threads);
    bc_ensure_threads(intp1->bc, max_threads);
    bc_ensure_threads(intp2->bc, max_threads);
    bc_ensure_threads(kin0->bc, max_threads);
    bc_ensure_threads(kin1->bc, max_threads);
    bc_ensure_threads(kin2->bc, max_threads);

    const size_t nd = real ? 1 : 2;
    const size_t n0 = size0 * nd;
    const size_t n1 = size1 * nd;
    const size_t n2 = size2 * nd;

    const double* const res_base = DOUBLEP(residuals);
    const double* const nres_base = nresiduals ? DOUBLEP(nresiduals) : NULL;
    double* const d0_base = DOUBLEP(d0);
    double* const q0_base = DOUBLEP(q0);
    double* const r1_base = DOUBLEP(r1);
    double* const d1_base = DOUBLEP(d1);
    double* const q1_base = DOUBLEP(q1);
    double* const r2_base = DOUBLEP(r2);
    double* const d2_base = DOUBLEP(d2);
    double* const q2_base = DOUBLEP(q2);

    const double step4 = 4.0 * step;
    const double step16 = 16.0 * step;

    #pragma omp parallel
    {
        int nthreads, thread_id;
        int start, end;

#ifdef _OPENMP
        nthreads = omp_get_num_threads();
        thread_id = omp_get_thread_num();
#else
        nthreads = 1;
        thread_id = 0;
#endif

        /* Partition the grids among threads. */
        SHARE_WORK(nin, nthreads, thread_id, &start, &end);

        for (int b0 = start; b0 < end; b0 += chunksize) {
            int b1 = (b0 + chunksize < end) ? (b0 + chunksize) : end;
            int nb = b1 - b0;
            const size_t off0 = (size_t)b0 * n0;
            const size_t off1 = (size_t)b0 * n1;
            const size_t off2 = (size_t)b0 * n2;
            const size_t len0 = (size_t)nb * n0;
            const size_t len1 = (size_t)nb * n1;
            const size_t len2 = (size_t)nb * n2;

            const double* GPAW_RESTRICT resp = res_base + off0;
            double* GPAW_RESTRICT d0p = d0_base + off0;
            double* GPAW_RESTRICT q0p = q0_base + off0;
            double* GPAW_RESTRICT r1p = r1_base + off1;
            double* GPAW_RESTRICT d1p = d1_base + off1;
            double* GPAW_RESTRICT q1p = q1_base + off1;
            double* GPAW_RESTRICT r2p = r2_base + off2;
            double* GPAW_RESTRICT d2p = d2_base + off2;
            double* GPAW_RESTRICT q2p = q2_base + off2;

            /* Restrict (-residuals) -> r1. If nresiduals is omitted (None),
             * restrict residuals directly and negate on the 8x smaller grid r1. */
            if (nres_base) {
                transapply_worker(rest0, nb, b0, b1, thread_id, nthreads,
                                  nres_base, r1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++)
                    d1p[i] = step4 * r1p[i];
            } else {
                transapply_worker(rest0, nb, b0, b1, thread_id, nthreads,
                                  res_base, r1_base, real, ph);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (size_t i = 0; i < len1; i++) {
                    double v = -r1p[i];
                    r1p[i] = v;
                    d1p[i] = step4 * v;
                }
            }

            /* Apply d1 --kin1--> q1. */
            apply_worker(kin1, nb, b0, b1, thread_id, nthreads,
                         d1_base, q1_base, real, ph);

            /* q1 -= r1 */
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t i = 0; i < len1; i++)
                q1p[i] -= r1p[i];

            /* Restrict q1 -> r2. */
            transapply_worker(rest1, nb, b0, b1, thread_id, nthreads,
                              q1_base, r2_base, real, ph);

            /* d2 <- 16 * step * r2 */
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t i = 0; i < len2; i++)
                d2p[i] = step16 * r2p[i];

            /* Apply d2 --kin2--> q2. */
            apply_worker(kin2, nb, b0, b1, thread_id, nthreads,
                         d2_base, q2_base, real, ph);

            /* q2 -= r2; d2 -= 16 * step * q2 (fused, q2 is dead afterwards). */
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t i = 0; i < len2; i++)
                d2p[i] -= step16 * (q2p[i] - r2p[i]);

            /* Interpolate d2 -> q1. */
            transapply_worker(intp2, nb, b0, b1, thread_id, nthreads,
                              d2_base, q1_base, real, ph);

            /* d1 -= q1 */
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t i = 0; i < len1; i++)
                d1p[i] -= q1p[i];

            /* Apply d1 --kin1--> q1. */
            apply_worker(kin1, nb, b0, b1, thread_id, nthreads,
                         d1_base, q1_base, real, ph);

            /* q1 -= r1; d1 -= 4 * step * q1; d1 = -d1 (fused, q1 is dead). */
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t i = 0; i < len1; i++)
                d1p[i] = step4 * (q1p[i] - r1p[i]) - d1p[i];

            /* Interpolate d1 -> d0. */
            transapply_worker(intp1, nb, b0, b1, thread_id, nthreads,
                              d1_base, d0_base, real, ph);

            /* Apply d0 --kin0--> q0. */
            apply_worker(kin0, nb, b0, b1, thread_id, nthreads,
                         d0_base, q0_base, real, ph);

            /* q0 -= residuals; d0 -= step * q0; d0 = -d0 (fused, q0 is dead). */
#ifdef _OPENMP
#pragma omp simd
#endif
            for (size_t i = 0; i < len0; i++)
                d0p[i] = step * (q0p[i] - resp[i]) - d0p[i];
        }
    }

    /* The return value is in d0. The calling code handles it. */

    Py_RETURN_NONE;
}