/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2009  CAMd
 *  Copyright (C) 2007       CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */


#ifndef GPAW_WITHOUT_BLAS

#include "python_utils.h"
#include "gpaw_utils.h"
#include "extensions.h"
#include <cstddef>

/* Python wrappers for some BLAS functions. The following calls Fortran functions
directly, without using cblas.h wrappers, so we must forward declare them and ensure
they don't get name mangled. */

#ifdef GPAW_NO_UNDERSCORE_BLAS
#  define dsyrk_  dsyrk
#  define zherk_  zherk
#  define dsyr2k_ dsyr2k
#  define zher2k_ zher2k
#  define dgemm_  dgemm
#  define zgemm_  zgemm
#endif

CLINKAGE_BEGIN

void dsyrk_(const char* uplo, const char* trans, int *n, int *k,
            double *alpha, double *a, int *lda, double *beta,
            double *c, int *ldc);
void zherk_(const char* uplo, const char* trans, int *n, int *k,
            double *alpha, void *a, int *lda,
            double *beta,
            void *c, int *ldc);
void dsyr2k_(const char* uplo, const char* trans, int *n, int *k,
             double *alpha, double *a, int *lda,
             double *b, int *ldb, double *beta,
             double *c, int *ldc);
void zher2k_(const char* uplo, const char* trans, int *n, int *k,
             void *alpha, void *a, int *lda,
             void *b, int *ldb, double *beta,
             void *c, int *ldc);
void dgemm_(const char* transa, const char* transb, int *m, int * n,
            int *k, double *alpha, double *a, int *lda,
            double *b, int *ldb, double *beta,
            double *c, int *ldc);
void zgemm_(const char* transa, const char* transb, int *m, int * n,
            int *k, void *alpha, void *a, int *lda,
            void *b, int *ldb, void *beta,
            void *c, int *ldc);

CLINKAGE_END

PyObject* mmm(PyObject *self, PyObject *args)
{
    Py_complex alpha;
    PyArrayObject* M1;
    char* trans1;
    PyArrayObject* M2;
    char* trans2;
    Py_complex beta;
    PyArrayObject* M3;

    if (!PyArg_ParseTuple(args, "DOsOsDO",
                          &alpha, &M1, &trans1, &M2, &trans2, &beta, &M3))
        return NULL;

    if (!PyArray_Check(M1) || !PyArray_Check(M2) || !PyArray_Check(M3)) {
        PyErr_SetString(PyExc_TypeError, "mmm arguments must be NumPy arrays.");
        return NULL;
    }
    if (PyArray_NDIM(M1) != 2 || PyArray_NDIM(M2) != 2 ||
        PyArray_NDIM(M3) != 2) {
        PyErr_SetString(PyExc_ValueError, "mmm requires 2D arrays.");
        return NULL;
    }
    if (!PyArray_ISWRITEABLE(M3)) {
        PyErr_SetString(PyExc_ValueError, "mmm output array M3 is read-only.");
        return NULL;
    }

    int t1 = PyArray_TYPE(M1);
    int t2 = PyArray_TYPE(M2);
    int t3 = PyArray_TYPE(M3);
    if (t1 != t2 || t1 != t3 || (t1 != NPY_DOUBLE && t1 != NPY_CDOUBLE)) {
        PyErr_SetString(
            PyExc_TypeError,
            "mmm requires matching float64 or complex128 array dtypes.");
        return NULL;
    }

    double* a = (double*) PyArray_DATA(M2);
    double* b = (double*) PyArray_DATA(M1);
    double* c = (double*) PyArray_DATA(M3);

    int bytes = PyArray_ITEMSIZE(M3);
    if ((PyArray_DIM(M1, 0) > 0 && PyArray_DIM(M1, 1) > 1 &&
         PyArray_STRIDE(M1, 1) != bytes) ||
        (PyArray_DIM(M2, 0) > 0 && PyArray_DIM(M2, 1) > 1 &&
         PyArray_STRIDE(M2, 1) != bytes) ||
        (PyArray_DIM(M3, 0) > 0 && PyArray_DIM(M3, 1) > 1 &&
         PyArray_STRIDE(M3, 1) != bytes)) {
        PyErr_SetString(PyExc_ValueError,
                        "mmm requires C-contiguous inner dimensions.");
        return NULL;
    }

    int m = PyArray_DIM(M3, 1);
    int n = PyArray_DIM(M3, 0);
    int lda = PyArray_STRIDE(M2, 0) / bytes;
    int ldb = PyArray_STRIDE(M1, 0) / bytes;
    int ldc = MAX(MAX(1, m), PyArray_STRIDE(M3, 0) / bytes);

    int k;
    int m2_other;
    if (*trans2 == 'N' || *trans2 == 'n') {
        k = PyArray_DIM(M2, 0);
        m2_other = PyArray_DIM(M2, 1);
        lda = MAX(MAX(1, m), lda);
    }
    else {
        k = PyArray_DIM(M2, 1);
        m2_other = PyArray_DIM(M2, 0);
        lda = MAX(MAX(1, k), lda);
    }

    int k1, n1;
    if (*trans1 == 'N' || *trans1 == 'n') {
        n1 = PyArray_DIM(M1, 0);
        k1 = PyArray_DIM(M1, 1);
        ldb = MAX(MAX(1, k), ldb);
    }
    else {
        k1 = PyArray_DIM(M1, 0);
        n1 = PyArray_DIM(M1, 1);
        ldb = MAX(MAX(1, n), ldb);
    }

    if (m != m2_other || k != k1 || n != n1) {
        PyErr_SetString(PyExc_ValueError, "mmm matrix dimension mismatch.");
        return NULL;
    }
    if (m == 0 || n == 0)
        Py_RETURN_NONE;

    if (bytes == 8)
        dgemm_(trans2, trans1, &m, &n, &k,
               &(alpha.real), a, &lda, b, &ldb, &(beta.real), c, &ldc);
    else
        zgemm_(trans2, trans1, &m, &n, &k,
               &alpha, a, &lda, b, &ldb, &beta, c, &ldc);

    Py_RETURN_NONE;
}


PyObject* rk(PyObject *self, PyObject *args)
{
    double alpha;
    PyArrayObject* a;
    double beta;
    PyArrayObject* c;
    char t = 'c';
    char* trans = &t;
    if (!PyArg_ParseTuple(args, "dOdO|s", &alpha, &a, &beta, &c, &trans))
        return NULL;

    int n = PyArray_DIMS(c)[0];

    int k, lda;

    if (*trans == 'c') {
        k = PyArray_DIMS(a)[1];
        for (int d = 2; d < PyArray_NDIM(a); d++)
            k *= PyArray_DIMS(a)[d];
        lda = MAX(k, 1);
    }
    else {
        k = PyArray_DIMS(a)[0];
        lda = MAX(n, 1);
    }

    int ldc = MAX(MAX(1, n), PyArray_STRIDES(c)[0] / PyArray_ITEMSIZE(c));
    if (PyArray_DESCR(a)->type_num == NPY_DOUBLE)
        dsyrk_("u", trans, &n, &k,
               &alpha, DOUBLEP(a), &lda, &beta,
               DOUBLEP(c), &ldc);
    else
        zherk_("u", trans, &n, &k,
               &alpha, (void*)COMPLEXP(a), &lda, &beta,
               (void*)COMPLEXP(c), &ldc);
    Py_RETURN_NONE;
}


PyObject* r2k(PyObject *self, PyObject *args)
{
    Py_complex alpha;
    PyArrayObject* a;
    PyArrayObject* b;
    double beta;
    PyArrayObject* c;
    char t = 'c';
    char* trans = &t;

    if (!PyArg_ParseTuple(args, "DOOdO|s", &alpha, &a, &b, &beta, &c, &trans))
        return NULL;

    int n = PyArray_DIMS(c)[0];
    int k, lda;
    if (*trans == 'c') {
        k = PyArray_DIMS(a)[1];
        lda = MAX(1, PyArray_STRIDES(a)[0] / PyArray_ITEMSIZE(a));
    } else {
        k = PyArray_DIMS(a)[0];
        lda = MAX(n, 1);
    }
  int ldc = MAX(1, PyArray_STRIDES(c)[0] / PyArray_ITEMSIZE(c));

  if (PyArray_DESCR(a)->type_num == NPY_DOUBLE)
    dsyr2k_("u", trans, &n, &k,
            (double*)(&alpha), DOUBLEP(a), &lda,
            DOUBLEP(b), &lda, &beta,
            DOUBLEP(c), &ldc);
  else
    zher2k_("u", trans, &n, &k,
            (void*)(&alpha), (void*)COMPLEXP(a), &lda,
            (void*)COMPLEXP(b), &lda, &beta,
            (void*)COMPLEXP(c), &ldc);

  Py_RETURN_NONE;
}

#endif
