/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Copyright (C) 2005       CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

#ifndef H_EXTENSIONS
#define H_EXTENSIONS

#include "gpaw_complex.h"
#include <stdlib.h>
#include <stdbool.h>
#include <assert.h>

/* If strict ANSI, then some useful macros are not defined */
#if defined(__STRICT_ANSI__) && !defined(__DARWIN_UNIX03)
# define M_PI           3.14159265358979323846  /* pi */
#endif

static inline void* gpaw_malloc(size_t n)
{
  void* p = malloc(n);
  assert(p != NULL);
  return p;
}

#ifdef GPAW_BGP
#define GPAW_MALLOC(T, n) (T*)(gpaw_malloc((n) * sizeof(T)))
#else
#ifdef GPAW_AIX
#define GPAW_MALLOC(T, n) (T*)(malloc((n) * sizeof(T)))
#else
#define GPAW_MALLOC(T, n) (T*)(gpaw_malloc((n) * sizeof(T)))
#endif
#endif
#define MIN(x, y) ((x) < (y) ? (x) : (y))
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define INTP(a) ((int*)PyArray_DATA(a))
#define LONGP(a) ((long*)PyArray_DATA(a))
#define DOUBLEP(a) ((double*)PyArray_DATA(a))
#define COMPLEXP(a) ((double_complex*)PyArray_DATA(a))

#ifdef Py_PYTHON_H
bool bind_paw_xc_extras(PyObject* m);
#endif

#endif //H_EXTENSIONS
