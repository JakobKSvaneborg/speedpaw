/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2008  CAMd
 *  Copyright (C) 2005-2020  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

//*** Double buffering code based on original code by             ***//
//*** Mads R. B. Kristensen - madsbk@diku.dk                      ***//

#include "python_utils.h"
#include "extensions.h"
#include "bc.h"
#include "mympi.h"

#ifdef _OPENMP
#include <omp.h>
#endif
#include "threading.h"
#include "operators.h"

#ifdef GPAW_ASYNC
  #define GPAW_ASYNC3 3
  #define GPAW_ASYNC2 2
#else
  #define GPAW_ASYNC3 1
  #define GPAW_ASYNC2 1
#endif

#ifdef GPAW_GPU
#include "gpu/gpu.h"
PyObject* Operator_relax_gpu(OperatorObject *self, PyObject *args);
PyObject* Operator_apply_gpu(OperatorObject *self, PyObject *args);
#endif

#include <stdlib.h>

void bmgs_fd_vt(const bmgsstencil* s, const double* a, const double* vt,
                double* b);
void bmgs_fd_vtz(const bmgsstencil* s, const double_complex* a, const double* vt,
                 double_complex* b);

static inline void eval_fd_stencil(const bmgsstencil* stencil,
                                   const double* buf_m,
                                   const double* vt,
                                   double* out_m,
                                   bool real)
{
  if (real) {
    if (vt)
      bmgs_fd_vt(stencil, buf_m, vt, out_m);
    else
      bmgs_fd(stencil, buf_m, out_m);
  } else {
    if (vt)
      bmgs_fd_vtz(stencil, (const double_complex*)buf_m, vt,
                  (double_complex*)out_m);
    else
      bmgs_fdz(stencil, (const double_complex*)buf_m,
               (double_complex*)out_m);
  }
}

static void Operator_dealloc(OperatorObject *self)
{

#ifdef GPAW_GPU
  if (self->use_gpu) {
    operator_dealloc_gpu(0);
    bc_dealloc_gpu(0);
  }
#endif
  bc_free(self->bc);
  PyObject_DEL(self);
}


static PyObject * Operator_relax(OperatorObject *self,
                                 PyObject *args)
{
  int relax_method;
  PyArrayObject* func;
  PyArrayObject* source;
  int nrelax;
  double w = 1.0;
  if (!PyArg_ParseTuple(args, "iOOi|d", &relax_method, &func, &source,
                        &nrelax, &w))
    return NULL;

  boundary_conditions* bc = self->bc;

  double* fun = DOUBLEP(func);
  const double* src = DOUBLEP(source);
  const double_complex* ph;

  const int* size2 = bc->size2;
  size_t ng2 = (size_t)size2[0] * size2[1] * size2[2] * bc->ndouble;
  bc_ensure_threads(bc, 1);
  double* buf = NULL;
  double* sendbuf = NULL;
  double* recvbuf = NULL;
  bc_get_buffers(bc, 0, (size_t)bc->maxsend, (size_t)bc->maxrecv, ng2, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  ph = 0;

  for (int n = 0; n < nrelax; n++ )
    {
      for (int i = 0; i < 3; i++)
        {
          bc_unpack1(bc, fun, buf, i,
               self->recvreq, self->sendreq,
               recvbuf, sendbuf, ph + 2 * i, 0, 1);
          bc_unpack2(bc, buf, i,
               self->recvreq, self->sendreq, recvbuf, 1);
        }
      bmgs_relax(relax_method, &self->stencil, buf, fun, src, w);
    }
  Py_RETURN_NONE;
}


// The actual computation routine for simple finite difference operation
// Separating this routine helps using the same code in
// C-preconditioner
static void apply_worker_impl(OperatorObject *self, int chunksize, int start,
                              int end, int thread_id, int nthreads,
                              const double* in, double* out,
                              bool real, const double_complex* ph,
                              const double* vt)
{
  if (start >= end)
    return;
  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * size2[0] * size2[1] * size2[2];

  MPI_Request recvreq[2];
  MPI_Request sendreq[2];

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize,
                 (size_t)bc->maxrecv * chunksize,
                 (size_t)ng2 * chunksize, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  const double* my_in;
  double* my_out;

  for (int n = start; n < end; n += chunksize)
    {
      if (n + chunksize >= end && chunksize > 1)
        chunksize = end - n;
      my_in = in + (ptrdiff_t)n * ng;
      my_out = out + (ptrdiff_t)n * ng;
      for (int i = 0; i < 3; i++)
        {
          bc_unpack1(bc, my_in, buf, i,
                     recvreq, sendreq,
                     recvbuf, sendbuf, ph + 2 * i,
                     thread_id, chunksize);
          bc_unpack2(bc, buf, i, recvreq, sendreq, recvbuf, chunksize);
        }
      for (int m = 0; m < chunksize; m++)
        eval_fd_stencil(&self->stencil, buf + (ptrdiff_t)m * ng2, vt,
                        my_out + (ptrdiff_t)m * ng, real);
    }
}

void apply_worker(OperatorObject *self, int chunksize, int start,
                  int end, int thread_id, int nthreads,
                  const double* in, double* out,
                  bool real, const double_complex* ph)
{
  apply_worker_impl(self, chunksize, start, end, thread_id, nthreads,
                    in, out, real, ph, NULL);
}

// Double buffering async worker for central difference stencils
// based on original code by Mads R. B. Kristensen - madsbk@diku.dk
static void apply_worker_cfd_impl(OperatorObject *self, int chunksize, int chunkinc,
                                  int start, int end, int thread_id, int nthreads,
                                  const double* in, double* out,
                                  bool real, const double_complex* ph,
                                  const double* vt)
{
  if (start >= end)
    return;
  boundary_conditions* bc = self->bc;
  const int* size1 = bc->size1;
  const int* size2 = bc->size2;
  ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * size2[0] * size2[1] * size2[2];

  MPI_Request recvreq[2 * GPAW_ASYNC3 * GPAW_ASYNC2];
  MPI_Request sendreq[2 * GPAW_ASYNC3 * GPAW_ASYNC2];

  if ((end - start) < chunksize)
    chunksize = end - start;

  double* sendbuf = NULL;
  double* recvbuf = NULL;
  double* buf = NULL;
  bc_get_buffers(bc, thread_id,
                 (size_t)bc->maxsend * chunksize * GPAW_ASYNC3 * GPAW_ASYNC2,
                 (size_t)bc->maxrecv * chunksize * GPAW_ASYNC3 * GPAW_ASYNC2,
                 (size_t)ng2 * chunksize * GPAW_ASYNC2, 0,
                 &sendbuf, &recvbuf, &buf, NULL);

  int chunk = chunkinc;
  if (chunk > chunksize)
    chunk = chunksize;

  const ptrdiff_t cs_ng2 = ng2 * (ptrdiff_t)chunksize;
  const ptrdiff_t cs_maxrecv = bc->maxrecv * (ptrdiff_t)chunksize;
  const ptrdiff_t cs_maxsend = bc->maxsend * (ptrdiff_t)chunksize;

  int odd = 0;
  const double* my_in = in + (ptrdiff_t)start * ng;
  double* my_out;
  for (int i = 0; i < 3; i++)
    bc_unpack1(bc, my_in, buf + (ptrdiff_t)odd * cs_ng2, i,
               recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
               recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2,
               sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
               ph + 2 * i, thread_id, chunk);
  odd = odd ^ 1;
  int last_chunk = chunk;
  for (int n = start+chunk; n < end; n += chunk)
    {
      last_chunk += chunkinc;
      if (last_chunk > chunksize)
        last_chunk = chunksize;

      if (n + last_chunk >= end && last_chunk > 1)
        last_chunk = end - n;
      my_in = in + (ptrdiff_t)n * ng;
      my_out = out + (ptrdiff_t)(n - chunk) * ng;
      for (int i = 0; i < 3; i++)
        {
          bc_unpack1(bc, my_in, buf + (ptrdiff_t)odd * cs_ng2, i,
                     recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                     recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2,
                     sendbuf + (ptrdiff_t)odd * cs_maxsend + (ptrdiff_t)i * cs_maxsend * GPAW_ASYNC2,
                     ph + 2 * i, thread_id, last_chunk);
        }
      odd = odd ^ 1;
      for (int i = 0; i < 3; i++)
        {
          bc_unpack2(bc, buf + (ptrdiff_t)odd * cs_ng2, i,
                     recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                     recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2, chunk);
        }
      for (int m = 0; m < chunk; m++)
        eval_fd_stencil(&self->stencil,
                        buf + (ptrdiff_t)m * ng2 + (ptrdiff_t)odd * cs_ng2,
                        vt, my_out + (ptrdiff_t)m * ng, real);
      chunk = last_chunk;
    }

  odd = odd ^ 1;
  my_out = out + (ptrdiff_t)(end - last_chunk) * ng;
  for (int i = 0; i < 3; i++)
    {
      bc_unpack2(bc, buf + (ptrdiff_t)odd * cs_ng2, i,
                 recvreq + odd * 2 + i * 4, sendreq + odd * 2 + i * 4,
                 recvbuf + (ptrdiff_t)odd * cs_maxrecv + (ptrdiff_t)i * cs_maxrecv * GPAW_ASYNC2, last_chunk);
    }
  for (int m = 0; m < last_chunk; m++)
    eval_fd_stencil(&self->stencil,
                    buf + (ptrdiff_t)m * ng2 + (ptrdiff_t)odd * cs_ng2,
                    vt, my_out + (ptrdiff_t)m * ng, real);
}

static PyObject * Operator_apply(OperatorObject *self,
                                 PyObject *args)
{
  PyArrayObject* input;
  PyArrayObject* output;
  PyObject* phases_obj = Py_None;
  PyObject* vt_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OO|OO", &input, &output, &phases_obj, &vt_obj))
    return NULL;

  if (!PyArray_Check((PyObject*)input) || !PyArray_Check((PyObject*)output)) {
    PyErr_SetString(PyExc_TypeError,
                    "input and output must be numpy arrays.");
    return NULL;
  }

  boundary_conditions* bc = self->bc;
  const int expected_type = (bc->ndouble == 1) ? NPY_DOUBLE : NPY_CDOUBLE;

  if (!PyArray_ISCARRAY_RO(input) || !PyArray_ISCARRAY(output)) {
    PyErr_SetString(PyExc_TypeError,
                    "input and output must be contiguous arrays.");
    return NULL;
  }
  if (PyArray_TYPE(input) != expected_type ||
      PyArray_TYPE(output) != expected_type) {
    PyErr_SetString(PyExc_TypeError,
                    "input/output dtype does not match operator precision.");
    return NULL;
  }

  const int ndim = PyArray_NDIM(input);
  if ((ndim != 3 && ndim != 4) || PyArray_NDIM(output) != ndim) {
    PyErr_SetString(PyExc_ValueError,
                    "input and output must be matching 3D or 4D arrays.");
    return NULL;
  }
  for (int d = 0; d < ndim; d++) {
    if (PyArray_DIM(input, d) != PyArray_DIM(output, d)) {
      PyErr_SetString(PyExc_ValueError,
                      "input and output shapes do not match.");
      return NULL;
    }
  }
  const int g_off = ndim - 3;
  if (PyArray_DIM(input, g_off + 0) != bc->size1[0] ||
      PyArray_DIM(input, g_off + 1) != bc->size1[1] ||
      PyArray_DIM(input, g_off + 2) != bc->size1[2]) {
    PyErr_SetString(PyExc_ValueError,
                    "input/output grid shape does not match operator grid.");
    return NULL;
  }

  int nin = (ndim == 4) ? (int)PyArray_DIM(input, 0) : 1;
  bool real = (bc->ndouble == 1);

  const double* in = DOUBLEP(input);
  double* out = DOUBLEP(output);
  const double_complex* ph;

  if (real)
    ph = 0;
  else {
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

  const double* vt = NULL;
  if (vt_obj != NULL && vt_obj != Py_None) {
    if (!PyArray_Check(vt_obj)) {
      PyErr_SetString(PyExc_TypeError, "vt must be a numpy array.");
      return NULL;
    }
    PyArrayObject* vt_arr = (PyArrayObject*)vt_obj;
    const npy_intp expected =
        (npy_intp)bc->size1[0] * bc->size1[1] * bc->size1[2];
    if (PyArray_DESCR(vt_arr)->type_num != NPY_DOUBLE ||
        !PyArray_IS_C_CONTIGUOUS(vt_arr) ||
        PyArray_SIZE(vt_arr) != expected) {
      PyErr_SetString(PyExc_ValueError,
                      "vt must be a contiguous float64 grid array.");
      return NULL;
    }
    vt = DOUBLEP(vt_arr);
  }

  if (nin <= 0)
    Py_RETURN_NONE;

  // Chunk size must depend only on domain-invariant inputs so all MPI domain
  // ranks agree on message sizes and tag counts.
#ifdef GPAW_ASYNC
  const size_t buf_mult = (bc->cfd == 0) ? 1 : (size_t)GPAW_ASYNC2;
#else
  const size_t buf_mult = 1;
#endif
  constexpr size_t MAX_BYTES_PER_THREAD = 64ULL * 1024ULL * 1024ULL;
  int chunksize = bc_compute_chunksize(bc, nin, real, buf_mult,
                                       MAX_BYTES_PER_THREAD);

  int chunkinc = chunksize;
  if (getenv("GPAW_CHUNK_INC") != NULL)
    chunkinc = atoi(getenv("GPAW_CHUNK_INC"));
  if (chunkinc < 1)
    chunkinc = 1;

  int max_threads = 1;
#ifdef _OPENMP
  max_threads = omp_get_max_threads();
#endif
  bc_ensure_threads(bc, max_threads);

#ifdef _OPENMP
  #pragma omp parallel
#endif
{
  int thread_id = 0;
  int nthreads = 1;
  int start, end;
#ifdef _OPENMP
  thread_id = omp_get_thread_num();
  nthreads = omp_get_num_threads();
#endif
  SHARE_WORK(nin, nthreads, thread_id, &start, &end);

#ifndef GPAW_ASYNC
  if (1)
#else
  if (bc->cfd == 0)
#endif
    {
      apply_worker_impl(self, chunksize, start, end, thread_id, nthreads,
                        in, out, real, ph, vt);
    }
  else
    {
      apply_worker_cfd_impl(self, chunksize, chunkinc, start, end,
                            thread_id, nthreads, in, out, real, ph, vt);
    }
}
  Py_RETURN_NONE;
}


static PyObject * Operator_get_diagonal_element(OperatorObject *self,
                                              PyObject *args)
{
  if (!PyArg_ParseTuple(args, ""))
    return NULL;

  const bmgsstencil* s = &self->stencil;
  double d = 0.0;
  for (int n = 0; n < s->ncoefs; n++)
    if (s->offsets[n] == 0)
      d = s->coefs[n];

  return Py_BuildValue("d", d);
}

static PyObject * Operator_get_async_sizes(OperatorObject *self, PyObject *args)
{
  if (!PyArg_ParseTuple(args, ""))
    return NULL;

#ifdef GPAW_ASYNC
  return Py_BuildValue("(iii)", 1, GPAW_ASYNC2, GPAW_ASYNC3);
#else
  return Py_BuildValue("(iii)", 0, GPAW_ASYNC2, GPAW_ASYNC3);
#endif
}

static PyMethodDef Operator_Methods[] = {
    {"apply",
     (PyCFunction)Operator_apply, METH_VARARGS, NULL},
    {"relax",
     (PyCFunction)Operator_relax, METH_VARARGS, NULL},
#ifdef GPAW_GPU
    {"apply_gpu",
     (PyCFunction)Operator_apply_gpu, METH_VARARGS, NULL},
    {"relax_gpu",
     (PyCFunction)Operator_relax_gpu, METH_VARARGS, NULL},
#endif
    {"get_diagonal_element",
     (PyCFunction)Operator_get_diagonal_element, METH_VARARGS, NULL},
    {"get_async_sizes",
     (PyCFunction)Operator_get_async_sizes, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}

};


PyTypeObject OperatorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "Operator",
    sizeof(OperatorObject),
    0,
    (destructor)Operator_dealloc,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    "FD-operator object",
    0, 0, 0, 0, 0, 0,
    Operator_Methods
};

PyObject * NewOperatorObject(PyObject *obj, PyObject *args)
{
  PyArrayObject* coefs;
  PyArrayObject* offsets;
  PyArrayObject* size;
  int range;
  PyArrayObject* neighbors;
  int real;
  PyObject* comm_obj;
  int cfd;
  int use_gpu = 0;

  if (!PyArg_ParseTuple(args, "OOOiOiOi|i",
                        &coefs, &offsets, &size, &range, &neighbors,
                        &real, &comm_obj, &cfd, &use_gpu))
    return NULL;

  OperatorObject *self = PyObject_NEW(OperatorObject, &OperatorType);
  if (self == NULL)
    return NULL;

  self->stencil = bmgs_stencil(PyArray_DIMS(coefs)[0], DOUBLEP(coefs),
                               LONGP(offsets), range, LONGP(size));

  const long (*nb)[2] = (const long (*)[2])LONGP(neighbors);
  const long padding[3][2] = {{range, range},
                             {range, range},
                             {range, range}};

  MPI_Comm comm = MPI_COMM_NULL;
  if (comm_obj != Py_None)
    comm = *((MPI_Comm*) PyLong_AsVoidPtr(comm_obj));

  self->bc = bc_init(LONGP(size), padding, padding, nb, comm, real, cfd);
#ifdef GPAW_GPU
  self->use_gpu = use_gpu;
  if (self->use_gpu) {
    operator_init_gpu(self);
  }
#endif
  return (PyObject*)self;
}
