/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2009  CAMd
 *  Copyright (C) 2005-2009  CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

#ifdef PARALLEL

#include "python_utils.h"
#include "extensions.h"

#include <mpi.h>
#include "mympi.h"

#include <stdint.h>
#include <structmember.h>
#ifdef __bgp__
#include <mpix.h>
#endif

// Wrappers to support GPU_AWARE_MPI
#ifdef GPAW_GPU_AWARE_MPI
#define GPAW_ARRAY_ALLOW_CUPY
#endif
#include "array.h"

#ifdef GPAW_MPI2
#ifndef GPAW_MPI_INPLACE
#error "Deprecated: Define or undefine GPAW_MPI_INPLACE, instead of using GPAW_MPI2."
#endif
#endif

#ifdef GPAW_GPU
  #include "gpu/gpu_interface.h"
#endif

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <cassert>
#include <cstdio>
#include <mutex>
#include <unordered_map>

static const size_t GPAW_MPI_MAX_CHUNK = (size_t)1 << 30; // 1 GiB (< INT_MAX)

static std::unordered_map<MPIObject*, MPI_Comm> g_coll_comms;
static std::mutex g_coll_comm_mutex;

static MPI_Comm get_coll_comm(MPIObject* self)
{
    std::lock_guard<std::mutex> lock(g_coll_comm_mutex);
    auto it = g_coll_comms.find(self);
    if (it != g_coll_comms.end())
        return it->second;
    MPI_Comm dup_comm = MPI_COMM_NULL;
    if (MPI_Comm_dup(self->comm, &dup_comm) == MPI_SUCCESS) {
        g_coll_comms[self] = dup_comm;
        return dup_comm;
    }
    return self->comm;
}

static inline size_t gpaw_mpi_nbytes(PyObject* a)
{
    return (size_t)Array_NBYTES(a);
}

static void gpaw_local_copy(PyObject* dst_obj, char* dst,
                            PyObject* src_obj, const char* src, size_t nbytes)
{
    if (nbytes == 0 || dst == src)
        return;
#if defined(GPAW_GPU) && defined(GPAW_GPU_AWARE_MPI)
    if (!PyArray_Check(dst_obj) || !PyArray_Check(src_obj)) {
        gpaw_gpu_memcpy(dst, src, nbytes,
                        !PyArray_Check(dst_obj), !PyArray_Check(src_obj));
        return;
    }
#else
    (void)dst_obj;
    (void)src_obj;
#endif
    memmove(dst, src, nbytes);
}

static void synchronize_if_gpu(PyObject* a)
{
#if defined(GPAW_GPU) && defined(GPAW_GPU_AWARE_MPI)
    if (!PyArray_Check(a))
    {
      gpaw_device_synchronize();
    }
#endif
}

// Check that a processor number is valid
#define CHK_PROC(n) if (n < 0 || n >= self->size) {\
    PyErr_SetString(PyExc_ValueError, "Invalid processor number.");     \
    return NULL; } else

// Check that a processor number is valid or is -1
#define CHK_PROC_DEF(n) if (n < -1 || n >= self->size) {\
    PyErr_SetString(PyExc_ValueError, "Invalid processor number.");     \
    return NULL; } else

// Check that a processor number is valid and is not this processor
#define CHK_OTHER_PROC(n) if (n < 0 || n >= self->size || n == self->rank) { \
    PyErr_SetString(PyExc_ValueError, "Invalid processor number.");     \
    return NULL; } else

// MPI request object, so we can store a reference to the buffer,
// preventing its early deallocation.
typedef struct {
  PyObject_HEAD
  MPI_Request rq;
  MPI_Request *rqs;
  int nrqs;
  PyObject *buffer;
  int status;
} GPAW_MPI_Request;

static PyObject *mpi_request_wait(GPAW_MPI_Request *self, PyObject *noargs)
{

  if (self->status == 0)
    {
      // Calling wait multiple times is allowed but meaningless (as in the MPI standard)
      Py_RETURN_NONE;
    }
  int ret;
  if (self->nrqs > 1)
    {
      ret = MPI_Waitall(self->nrqs, self->rqs, MPI_STATUSES_IGNORE);
    }
  else
    {
      ret = MPI_Wait(&(self->rq), MPI_STATUS_IGNORE);
    }
  if (ret != MPI_SUCCESS)
    {
      PyErr_SetString(PyExc_RuntimeError, "MPI_Wait error occurred.");
      return NULL;
    }
  if (self->rqs != NULL)
    {
      free(self->rqs);
      self->rqs = NULL;
    }
  self->rq = MPI_REQUEST_NULL;
  self->nrqs = 1;
  Py_DECREF(self->buffer);
  self->status = 0;

  Py_RETURN_NONE;
}

static PyObject *mpi_request_test(GPAW_MPI_Request *self, PyObject *noargs)
{

  if (self->status == 0)
    {
      Py_RETURN_TRUE;  // Already completed
    }
  int flag = 0;
  int ret;
  if (self->nrqs > 1)
    {
      ret = MPI_Testall(self->nrqs, self->rqs, &flag, MPI_STATUSES_IGNORE);
    }
  else
    {
      ret = MPI_Test(&(self->rq), &flag, MPI_STATUS_IGNORE); // Can this change the Python string?
    }
  if (ret != MPI_SUCCESS)
    {
      PyErr_SetString(PyExc_RuntimeError, "MPI_Test error occurred.");
      return NULL;
    }
  if (flag)
    {
      if (self->rqs != NULL)
        {
          free(self->rqs);
          self->rqs = NULL;
        }
      self->rq = MPI_REQUEST_NULL;
      self->nrqs = 1;
      Py_DECREF(self->buffer);
      self->status = 0;
      Py_RETURN_TRUE;
    }
  else
    {
      Py_RETURN_FALSE;
    }
}

static void mpi_request_dealloc(GPAW_MPI_Request *self)
{
  if (self->status)
    {
      PyObject *none = mpi_request_wait(self, NULL);
      Py_XDECREF(none);
    }
  if (self->rqs != NULL)
    {
      free(self->rqs);
      self->rqs = NULL;
    }
  PyObject_Del(self);
}

static PyMemberDef mpi_request_members[] = {
    {"status", T_INT, offsetof(GPAW_MPI_Request, status), READONLY,
	"status of the request, non-zero if communication is pending."},
    {NULL}
};

static PyMethodDef mpi_request_methods[] = {
    {"wait", (PyCFunction) mpi_request_wait, METH_NOARGS,
	"Wait for the communication to complete."
    },
    {"test", (PyCFunction) mpi_request_test, METH_NOARGS,
	"Test if the communication has completed."
    },
    {NULL}
};

PyTypeObject GPAW_MPI_Request_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    "MPI_Request",             /*tp_name*/
    sizeof(GPAW_MPI_Request),             /*tp_basicsize*/
    0,                         /*tp_itemsize*/
    (destructor)mpi_request_dealloc, /*tp_dealloc*/
    0,                         /*tp_print*/
    0,                         /*tp_getattr*/
    0,                         /*tp_setattr*/
    0,                         /*tp_compare*/
    0,                         /*tp_repr*/
    0,                         /*tp_as_number*/
    0,                         /*tp_as_sequence*/
    0,                         /*tp_as_mapping*/
    0,                         /*tp_hash */
    0,                         /*tp_call*/
    0,                         /*tp_str*/
    0,                         /*tp_getattro*/
    0,                         /*tp_setattro*/
    0,                         /*tp_as_buffer*/
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, /*tp_flags*/
    "MPI request object",           /* tp_doc */
    0,                   /* tp_traverse */
    0,                   /* tp_clear */
    0,                   /* tp_richcompare */
    0,                   /* tp_weaklistoffset */
    0,                   /* tp_iter */
    0,                   /* tp_iternext */
    mpi_request_methods,             /* tp_methods */
    mpi_request_members,
    0,                         /* tp_getset */
    0,                         /* tp_base */
    0,                         /* tp_dict */
    0,                         /* tp_descr_get */
    0,                         /* tp_descr_set */
    0,                         /* tp_dictoffset */
    0,      /* tp_init */
    0,                         /* tp_alloc */
    0,                 /* tp_new */
};

static GPAW_MPI_Request *NewMPIRequest(void)
{
  GPAW_MPI_Request *self;

  self = PyObject_NEW(GPAW_MPI_Request, &GPAW_MPI_Request_type);
  if (self == NULL) return NULL;
  self->rq = MPI_REQUEST_NULL;
  self->rqs = NULL;
  self->nrqs = 1;
  self->buffer = NULL;
  self->status = 1;  // Active

  return self;
}


static void mpi_ensure_finalized(void)
{
    int already_finalized = 1;
    int ierr = MPI_SUCCESS;

    MPI_Finalized(&already_finalized);
    if (!already_finalized)
    {
	ierr = MPI_Finalize();
    }
    if (ierr != MPI_SUCCESS)
	PyErr_SetString(PyExc_RuntimeError, "MPI_Finalize error occurred");
}


// MPI initialization
static void mpi_ensure_initialized(void)
{
    int already_initialized = 1;
    int ierr = MPI_SUCCESS;

    // Check whether MPI is already initialized
    MPI_Initialized(&already_initialized);
    if (!already_initialized)
    {
        // if not, let's initialize it
        int use_threads = 0;
#ifdef GPAW_GPU
        use_threads = 1;
#endif
#ifdef _OPENMP
        use_threads = 1;
#endif

        if (!use_threads) {
            ierr = MPI_Init(NULL, NULL);
            if (ierr == MPI_SUCCESS)
            {
                // No problem: register finalization when at Python exit
                Py_AtExit(*mpi_ensure_finalized);
            }
            else
            {
                // We have a problem: raise an exception
                char err[MPI_MAX_ERROR_STRING];
                int resultlen;
                MPI_Error_string(ierr, err, &resultlen);
                PyErr_SetString(PyExc_RuntimeError, err);
            }
        } else {
            int granted;
            ierr = MPI_Init_thread(NULL, NULL, MPI_THREAD_MULTIPLE, &granted);
            if (ierr == MPI_SUCCESS && granted == MPI_THREAD_MULTIPLE)
            {
                // No problem: register finalization when at Python exit
                Py_AtExit(*mpi_ensure_finalized);
            }
            else if (granted != MPI_THREAD_MULTIPLE)
            {
                // We have a problem: raise an exception
                char err[MPI_MAX_ERROR_STRING] = "MPI_THREAD_MULTIPLE is not supported";
                PyErr_SetString(PyExc_RuntimeError, err);
            }
            else
            {
                // We have a problem: raise an exception
                char err[MPI_MAX_ERROR_STRING];
                int resultlen;
                MPI_Error_string(ierr, err, &resultlen);
                PyErr_SetString(PyExc_RuntimeError, err);
            }
        }
    }
}


static void mpi_dealloc(MPIObject *obj)
{
    MPI_Comm coll_comm = MPI_COMM_NULL;
    {
        std::lock_guard<std::mutex> lock(g_coll_comm_mutex);
        auto it = g_coll_comms.find(obj);
        if (it != g_coll_comms.end()) {
            coll_comm = it->second;
            g_coll_comms.erase(it);
        }
    }
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
        if (coll_comm != MPI_COMM_NULL)
            MPI_Comm_free(&coll_comm);
        if (obj->comm != MPI_COMM_WORLD && obj->comm != MPI_COMM_NULL)
            MPI_Comm_free(&(obj->comm));
    }
    Py_XDECREF(obj->parent);
    free(obj->members);
    PyObject_DEL(obj);
}

static PyObject * mpi_sendreceive(MPIObject *self, PyObject *args,
				  PyObject *kwargs)
{
    PyObject* a;
    PyObject* b;
    int dest, src;
    int sendtag = 123;
    int recvtag = 123;

    // Some scary code below, explanation:
    // Before Python 3.13 the PyArg macro below takes kwlist as char** instead of const char**.
    // Meanwhile if we compile this as C++, string literals must be const char* type.
    // We must then cast away constness when passing kwlist to Python, which _should_
    // be OK since Python doesn't actually modify the strings. Python 3.13 removes the need for this by making the argument const.
    // The following casts with (char**) instead of const_cast for C-compatibility.

    static const char *kwlist[] = {"a", "dest", "b", "src", "sendtag", "recvtag", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OiOi|ii:sendreceive",
          (char**)kwlist, &a, &dest, &b, &src, &sendtag, &recvtag))
    {
      return NULL;
    }

    CHK_ARRAY(a);
    CHK_OTHER_PROC(dest);
    CHK_ARRAY(b);
    CHK_OTHER_PROC(src);
    size_t nsend = gpaw_mpi_nbytes(a);
    size_t nrecv = gpaw_mpi_nbytes(b);
    synchronize_if_gpu(a);
    synchronize_if_gpu(b);
    int ret = MPI_SUCCESS;
    if (nsend <= (size_t)INT_MAX && nrecv <= (size_t)INT_MAX) {
        ret = MPI_Sendrecv(Array_BYTES(a), (int)nsend, MPI_BYTE, dest, sendtag,
                           Array_BYTES(b), (int)nrecv, MPI_BYTE, src, recvtag,
                           self->comm, MPI_STATUS_IGNORE);
    } else {
        int n_s = (nsend <= (size_t)INT_MAX)
            ? 1 : (int)((nsend + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK);
        int n_r = (nrecv <= (size_t)INT_MAX)
            ? 1 : (int)((nrecv + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK);
        MPI_Request *rqs = GPAW_MALLOC(MPI_Request, n_s + n_r);
        int idx = 0;
        char *rbuf = Array_BYTES(b);
        if (nrecv <= (size_t)INT_MAX) {
            ret = MPI_Irecv(rbuf, (int)nrecv, MPI_BYTE, src, recvtag, self->comm, &rqs[idx++]);
        } else {
            for (size_t off = 0; off < nrecv && ret == MPI_SUCCESS; off += GPAW_MPI_MAX_CHUNK) {
                int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, nrecv - off);
                ret = MPI_Irecv(rbuf + off, chunk, MPI_BYTE, src, recvtag, self->comm, &rqs[idx++]);
            }
        }
        char *sbuf = Array_BYTES(a);
        if (nsend <= (size_t)INT_MAX && ret == MPI_SUCCESS) {
            ret = MPI_Isend(sbuf, (int)nsend, MPI_BYTE, dest, sendtag, self->comm, &rqs[idx++]);
        } else {
            for (size_t off = 0; off < nsend && ret == MPI_SUCCESS; off += GPAW_MPI_MAX_CHUNK) {
                int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, nsend - off);
                ret = MPI_Isend(sbuf + off, chunk, MPI_BYTE, dest, sendtag, self->comm, &rqs[idx++]);
            }
        }
        if (ret == MPI_SUCCESS) {
            ret = MPI_Waitall(idx, rqs, MPI_STATUSES_IGNORE);
        } else {
            for (int k = 0; k < idx; k++) {
                if (rqs[k] != MPI_REQUEST_NULL) {
                    MPI_Cancel(&rqs[k]);
                    MPI_Wait(&rqs[k], MPI_STATUS_IGNORE);
                }
            }
        }
        free(rqs);
    }
    if (ret != MPI_SUCCESS) {
	PyErr_SetString(PyExc_RuntimeError, "MPI_Sendrecv error occurred.");
	return NULL;
    }
    Py_RETURN_NONE;
}


static PyObject * mpi_receive(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  PyObject* a;
  int src;
  int tag = 123;
  int block = 1;

  // Scary code, see comment in mpi_sendreceive
  static const char *kwlist[] = {"a", "src", "tag", "block", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Oi|ii:receive", (char**)kwlist,
				   &a, &src, &tag, &block))
  {
    return NULL;
  }

  CHK_ARRAY(a);
  CHK_OTHER_PROC(src);
  size_t n = gpaw_mpi_nbytes(a);
  char *buf = Array_BYTES(a);
  if (block)
    {
      synchronize_if_gpu(a);
      int ret = MPI_SUCCESS;
      if (n <= (size_t)INT_MAX)
        {
          ret = MPI_Recv(buf, (int)n, MPI_BYTE, src, tag, self->comm,
                         MPI_STATUS_IGNORE);
        }
      else
        {
          for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
            {
              int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
              ret = MPI_Recv(buf + off, chunk, MPI_BYTE, src, tag, self->comm,
                             MPI_STATUS_IGNORE);
              if (ret != MPI_SUCCESS)
                break;
            }
        }
      if (ret != MPI_SUCCESS)
	{
	  PyErr_SetString(PyExc_RuntimeError, "MPI_Recv error occurred.");
	  return NULL;
	}
      Py_RETURN_NONE;
    }
  else
    {
      GPAW_MPI_Request *req = NewMPIRequest();
      if (req == NULL) return NULL;
      req->buffer = (PyObject*)a;
      Py_INCREF(req->buffer);
      synchronize_if_gpu(a);
      int ret = MPI_SUCCESS;
      if (n <= (size_t)INT_MAX)
        {
          ret = MPI_Irecv(buf, (int)n, MPI_BYTE, src, tag, self->comm,
                          &(req->rq));
        }
      else
        {
          int nrqs = (int)((n + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK);
          req->rqs = GPAW_MALLOC(MPI_Request, nrqs);
          req->nrqs = nrqs;
          int idx = 0;
          for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
            {
              int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
              ret = MPI_Irecv(buf + off, chunk, MPI_BYTE, src, tag, self->comm,
                              &(req->rqs[idx]));
              if (ret != MPI_SUCCESS)
                break;
              idx++;
            }
          if (ret != MPI_SUCCESS)
            {
              for (int k = 0; k < idx; k++) {
                if (req->rqs[k] != MPI_REQUEST_NULL) {
                  MPI_Cancel(&(req->rqs[k]));
                  MPI_Wait(&(req->rqs[k]), MPI_STATUS_IGNORE);
                }
              }
            }
        }
      if (ret != MPI_SUCCESS)
	{
          Py_CLEAR(req->buffer);
          req->status = 0;
          Py_DECREF(req);
	  PyErr_SetString(PyExc_RuntimeError, "MPI_Irecv error occurred.");
	  return NULL;
	}
      return (PyObject *) req;
    }
}

static PyObject * mpi_send(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  PyObject* a;
  int dest;
  int tag = 123;
  int block = 1;

  // Scary code, see comment in mpi_sendreceive
  static const char *kwlist[] = {"a", "dest", "tag", "block", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Oi|ii:send", (char**)kwlist,
				   &a, &dest, &tag, &block))
  {
    return NULL;
  }

  CHK_ARRAY(a);
  CHK_OTHER_PROC(dest);
  size_t n = gpaw_mpi_nbytes(a);
  char *buf = Array_BYTES(a);
  if (block)
    {
      synchronize_if_gpu(a);
      int ret = MPI_SUCCESS;
      if (n <= (size_t)INT_MAX)
        {
          ret = MPI_Send(buf, (int)n, MPI_BYTE, dest, tag, self->comm);
        }
      else
        {
          for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
            {
              int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
              ret = MPI_Send(buf + off, chunk, MPI_BYTE, dest, tag, self->comm);
              if (ret != MPI_SUCCESS)
                break;
            }
        }
      if (ret != MPI_SUCCESS)
	{
	  PyErr_SetString(PyExc_RuntimeError, "MPI_Send error occurred.");
	  return NULL;
	}
      Py_RETURN_NONE;
    }
  else
    {
      GPAW_MPI_Request *req = NewMPIRequest();
      if (req == NULL) return NULL;
      req->buffer = (PyObject*)a;
      Py_INCREF(a);
      synchronize_if_gpu(a);
      int ret = MPI_SUCCESS;
      if (n <= (size_t)INT_MAX)
        {
          ret = MPI_Isend(buf, (int)n, MPI_BYTE, dest, tag, self->comm,
                          &(req->rq));
        }
      else
        {
          int nrqs = (int)((n + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK);
          req->rqs = GPAW_MALLOC(MPI_Request, nrqs);
          req->nrqs = nrqs;
          int idx = 0;
          for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
            {
              int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
              ret = MPI_Isend(buf + off, chunk, MPI_BYTE, dest, tag, self->comm,
                              &(req->rqs[idx]));
              if (ret != MPI_SUCCESS)
                break;
              idx++;
            }
          if (ret != MPI_SUCCESS)
            {
              for (int k = 0; k < idx; k++) {
                if (req->rqs[k] != MPI_REQUEST_NULL) {
                  MPI_Cancel(&(req->rqs[k]));
                  MPI_Wait(&(req->rqs[k]), MPI_STATUS_IGNORE);
                }
              }
            }
        }
      if (ret != MPI_SUCCESS)
	{
          Py_CLEAR(req->buffer);
          req->status = 0;
          Py_DECREF(req);
	  PyErr_SetString(PyExc_RuntimeError, "MPI_Isend error occurred.");
	  return NULL;
	}
      return (PyObject *)req;
    }
}


static PyObject * mpi_ssend(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  PyObject* a;
  int dest;
  int tag = 123;

  // Scary code, see comment in mpi_sendreceive
  static const char *kwlist[] = {"a", "dest", "tag", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Oi|i:send", (char**)kwlist,
				   &a, &dest, &tag))
  {
    return NULL;
  }

  CHK_ARRAY_RO(a);
  CHK_OTHER_PROC(dest);
  size_t n = gpaw_mpi_nbytes(a);
  char *buf = Array_BYTES(a);
  synchronize_if_gpu(a);
  int ret = MPI_SUCCESS;
  if (n <= (size_t)INT_MAX)
    {
      ret = MPI_Ssend(buf, (int)n, MPI_BYTE, dest, tag, self->comm);
    }
  else
    {
      for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
        {
          int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
          ret = MPI_Ssend(buf + off, chunk, MPI_BYTE, dest, tag, self->comm);
          if (ret != MPI_SUCCESS)
            break;
        }
    }
  if (ret != MPI_SUCCESS)
    {
      PyErr_SetString(PyExc_RuntimeError, "MPI_Ssend error occurred.");
      return NULL;
    }
  Py_RETURN_NONE;
}


static PyObject * mpi_name(MPIObject *self, PyObject* Py_UNUSED(noargs))
{
  char name[MPI_MAX_PROCESSOR_NAME];
  int resultlen;
  MPI_Get_processor_name(name, &resultlen);
  return Py_BuildValue("s#", name, (Py_ssize_t)resultlen);
}


static PyObject * mpi_abort(MPIObject *self, PyObject *args)
{
  int errcode;
  if (!PyArg_ParseTuple(args, "i:abort", &errcode))
    return NULL;
  MPI_Abort(self->comm, errcode);
  Py_RETURN_NONE;
}

static PyObject * mpi_barrier(MPIObject *self, PyObject* noargs)
{
  MPI_Barrier(self->comm);
  Py_RETURN_NONE;
}

static PyObject * mpi_test(MPIObject *self, PyObject *args)
{
  GPAW_MPI_Request* s;
  if (!PyArg_ParseTuple(args, "O!:wait", &GPAW_MPI_Request_type, &s))
	return NULL;
  return mpi_request_test(s, NULL);
}

static PyObject * mpi_testall(MPIObject *self, PyObject *requests)
{
  int n;   // Number of request objects
  int total_rqs = 0;
  MPI_Request *rqs = NULL;
  int flag = 0;
  if (!PySequence_Check(requests))
    {
      PyErr_SetString(PyExc_TypeError, "mpi.testall: argument must be a sequence");
      return NULL;
    }
  // Extract the request objects
  n = (int)PySequence_Size(requests);
  assert(n >= 0);  // This cannot fail.
  for (int i = 0; i < n; i++)
    {
      PyObject *o = PySequence_GetItem(requests, i);
      if (o == NULL)
	return NULL;
      if (Py_TYPE(o) != &GPAW_MPI_Request_type)
	{
	  Py_DECREF(o);
	  PyErr_SetString(PyExc_TypeError, "mpi.testall: argument must be a sequence of MPI requests");
	  return NULL;
	}
      GPAW_MPI_Request *s = (GPAW_MPI_Request *)o;
      total_rqs += s->status ? s->nrqs : 1;
      Py_DECREF(o);
    }
  if (total_rqs == 0)
    {
      return Py_BuildValue("i", 1);
    }
  rqs = GPAW_MALLOC(MPI_Request, total_rqs);
  assert(rqs != NULL);
  int idx = 0;
  for (int i = 0; i < n; i++)
    {
      PyObject *o = PySequence_GetItem(requests, i);
      GPAW_MPI_Request *s = (GPAW_MPI_Request *)o;
      if (!s->status)
        {
          rqs[idx++] = MPI_REQUEST_NULL;
        }
      else if (s->nrqs > 1)
        {
          for (int k = 0; k < s->nrqs; k++)
            rqs[idx++] = s->rqs[k];
        }
      else
        {
          rqs[idx++] = s->rq;
        }
      Py_DECREF(o);
    }
  // Do the actual test.
  int ret = MPI_Testall(total_rqs, rqs, &flag, MPI_STATUSES_IGNORE);
  if (ret != MPI_SUCCESS)
    {
      free(rqs);
      // We do not dare to release the buffers now!
      PyErr_SetString(PyExc_RuntimeError, "MPI_Testall error occurred.");
      return NULL;
    }
  // Unlike MPI_Test, if flag outcome is non-zero, MPI_Testall will deallocate
  // all requests which were allocated by nonblocking communication calls, so
  // we must free these buffers. Otherwise, none of the requests are modified.
  if (flag != 0)
    {
      // Release the buffers used by the MPI communication
      for (int i = 0; i < n; i++)
      {
	GPAW_MPI_Request *o = (GPAW_MPI_Request *) PySequence_GetItem(requests, i);
	if (o->status)
	{
	  assert(o->buffer != NULL);
	  Py_DECREF(o->buffer);
	}
        if (o->rqs != NULL)
        {
          free(o->rqs);
          o->rqs = NULL;
        }
        o->rq = MPI_REQUEST_NULL;
        o->nrqs = 1;
	o->status = 0;
	Py_DECREF(o);
      }
    }
  // Release internal data and return.
  free(rqs);
  return Py_BuildValue("i", flag);
}

static PyObject * mpi_wait(MPIObject *self, PyObject *args)
{
  GPAW_MPI_Request* s;
  if (!PyArg_ParseTuple(args, "O!:wait", &GPAW_MPI_Request_type, &s))
    return NULL;
  return mpi_request_wait(s, NULL);
}

static PyObject * mpi_waitall(MPIObject *self, PyObject *requests)
{
  int n;   // Number of request objects
  int total_rqs = 0;
  MPI_Request *rqs = NULL;
  if (!PySequence_Check(requests))
    {
      PyErr_SetString(PyExc_TypeError, "mpi.waitall: argument must be a sequence");
      return NULL;
    }
  // Extract the request objects
  n = (int)PySequence_Size(requests);
  assert(n >= 0);  // This cannot fail.
  for (int i = 0; i < n; i++)
    {
      PyObject *o = PySequence_GetItem(requests, i);
      if (o == NULL)
	return NULL;
      if (Py_TYPE(o) != &GPAW_MPI_Request_type)
	{
	  Py_DECREF(o);
	  PyErr_SetString(PyExc_TypeError, "mpi.waitall: argument must be a sequence of MPI requests");
	  return NULL;
	}
      GPAW_MPI_Request *s = (GPAW_MPI_Request *)o;
      total_rqs += s->status ? s->nrqs : 1;
      Py_DECREF(o);
    }
  if (total_rqs == 0)
    {
      Py_RETURN_NONE;
    }
  rqs = GPAW_MALLOC(MPI_Request, total_rqs);
  int idx = 0;
  for (int i = 0; i < n; i++)
    {
      PyObject *o = PySequence_GetItem(requests, i);
      GPAW_MPI_Request *s = (GPAW_MPI_Request *)o;
      if (!s->status)
        {
          rqs[idx++] = MPI_REQUEST_NULL;
        }
      else if (s->nrqs > 1)
        {
          for (int k = 0; k < s->nrqs; k++)
            rqs[idx++] = s->rqs[k];
        }
      else
        {
          rqs[idx++] = s->rq;
        }
      Py_DECREF(o);
    }
  int ret = MPI_Waitall(total_rqs, rqs, MPI_STATUSES_IGNORE);
  if (ret != MPI_SUCCESS)
    {
      free(rqs);
      // We do not dare to release the buffers now!
      PyErr_SetString(PyExc_RuntimeError, "MPI_Waitall error occurred.");
      return NULL;
    }
  // Release the buffers used by the MPI communication
  for (int i = 0; i < n; i++)
   {
     GPAW_MPI_Request *o = (GPAW_MPI_Request *) PySequence_GetItem(requests, i);
     if (o->status)
     {
       assert(o->buffer != NULL);
       Py_DECREF(o->buffer);
     }
     if (o->rqs != NULL)
     {
       free(o->rqs);
       o->rqs = NULL;
     }
     o->rq = MPI_REQUEST_NULL;
     o->nrqs = 1;
     o->status = 0;
     Py_DECREF(o);
   }
  // Release internal data and return.
  free(rqs);
  Py_RETURN_NONE;
}


static MPI_Datatype get_mpi_datatype(PyObject *a)
{
  int n = Array_ITEMSIZE(a);
  if (Array_ISCOMPLEX(a))
    n = n / 2;
  int array_type = Array_TYPE(a);
  switch(array_type)
    {
      // Floating point numbers including complex numbers
    case NPY_DOUBLE:
    case NPY_CDOUBLE:
      assert(sizeof(double) == n);
      return MPI_DOUBLE;
    case NPY_FLOAT:
    case NPY_CFLOAT:
      assert(sizeof(float) == n);
      return MPI_FLOAT;
    case NPY_LONGDOUBLE:
    case NPY_CLONGDOUBLE:
       assert(sizeof(long double) == n);
      return MPI_LONG_DOUBLE;
      // Signed integer types
    case NPY_BYTE:
      assert(sizeof(char) == n);
      return MPI_CHAR;
    case NPY_SHORT:
      assert(sizeof(short) == n);
      return MPI_SHORT;
    case NPY_INT:
      assert(sizeof(int) == n);
      return MPI_INT;
    case NPY_LONG:
      assert(sizeof(long) == n);
      return MPI_LONG;
      // Unsigned integer types
    case NPY_BOOL:
    case NPY_UBYTE:
      assert(sizeof(unsigned char) == n);
      return MPI_UNSIGNED_CHAR;
    case NPY_USHORT:
      assert(sizeof(unsigned short) == n);
      return MPI_UNSIGNED_SHORT;
    case NPY_UINT:
      assert(sizeof(unsigned) == n);
      return MPI_UNSIGNED;
    case NPY_ULONG:
      assert(sizeof(unsigned long) == n);
      return MPI_UNSIGNED_LONG;
    }

  // If we reach this point none of the cases worked out.
  PyErr_SetString(PyExc_ValueError, "Cannot communicate data of this type.");
  return 0;
}

static PyObject * mpi_reduce(MPIObject *self, PyObject *args, PyObject *kwargs,
			     MPI_Op operation, int allowcomplex)
{
#ifdef GPAW_MPI_DEBUG
  MPI_Barrier(self->comm);
#endif
  PyObject* obj;
  int root = -1;

  // Scary code, see comment in mpi_sendreceive
  static const char *kwlist[] = {"a", "root", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|i:reduce", (char**)kwlist,
				   &obj, &root))
  {
    return NULL;
  }

  CHK_PROC_DEF(root);
  if (PyFloat_Check(obj))
    {
      double din = PyFloat_AS_DOUBLE(obj);
      double dout;
      if (root == -1)
	MPI_Allreduce(&din, &dout, 1, MPI_DOUBLE, operation, self->comm);
      else
	MPI_Reduce(&din, &dout, 1, MPI_DOUBLE, operation, root, self->comm);
      return PyFloat_FromDouble(dout);
    }
  if (PyLong_Check(obj))
    {
      long din = PyLong_AS_LONG(obj);
      long dout;
      if (root == -1)
	MPI_Allreduce(&din, &dout, 1, MPI_LONG, operation, self->comm);
      else
	MPI_Reduce(&din, &dout, 1, MPI_LONG, operation, root, self->comm);
      return PyLong_FromLong(dout);
    }
  else if (PyComplex_Check(obj) && allowcomplex)
    {
      double din[2];
      double dout[2];
      din[0] = PyComplex_RealAsDouble(obj);
      din[1] = PyComplex_ImagAsDouble(obj);
      if (root == -1)
	MPI_Allreduce(&din, &dout, 2, MPI_DOUBLE, operation, self->comm);
      else
	MPI_Reduce(&din, &dout, 2, MPI_DOUBLE, operation, root, self->comm);
      return PyComplex_FromDoubles(dout[0], dout[1]);
    }
  else if (PyComplex_Check(obj))
    {
      PyErr_SetString(PyExc_ValueError,
		      "Operation not allowed on complex numbers");
      return NULL;
    }
  else   // It should be an array
    {
      MPI_Datatype datatype;
      PyObject* aobj = obj;
      CHK_ARRAY(aobj);
      datatype = get_mpi_datatype(aobj);
      if (datatype == 0)
	return NULL;
      size_t elemsize = (size_t)Array_ITEMSIZE(aobj);
      size_t total_bytes = gpaw_mpi_nbytes(aobj);
      size_t n = elemsize > 0 ? total_bytes / elemsize : 0;
      if (Array_ISCOMPLEX(aobj))
	{
	  if (allowcomplex)
	    {
	      n *= 2;
	      elemsize /= 2;
	    }
	  else
	    {
	      PyErr_SetString(PyExc_ValueError,
			      "Operation not allowed on complex numbers");
	      return NULL;
	    }
	}
      if (n == 0)
        Py_RETURN_NONE;
      char *ptr = Array_BYTES(aobj);
      size_t max_elems = (elemsize > 0)
        ? std::max((size_t)1, GPAW_MPI_MAX_CHUNK / elemsize)
        : (size_t)INT_MAX;
      if (root == -1)
	{
          synchronize_if_gpu(aobj);
#ifdef GPAW_MPI_INPLACE
          if (n <= (size_t)INT_MAX)
            {
	      MPI_Allreduce(MPI_IN_PLACE, ptr, (int)n, datatype,
			    operation, self->comm);
            }
          else
            {
              for (size_t off = 0; off < n; off += max_elems)
                {
                  int chunk = (int)std::min(max_elems, n - off);
                  MPI_Allreduce(MPI_IN_PLACE, ptr + off * elemsize, chunk,
                                datatype, operation, self->comm);
                }
            }
#else
          if (!PyArray_Check(aobj))
          {
              PyErr_SetString(PyExc_RuntimeError,
                              "With define GPAW_MPI_INPLACE not set, only NumPy arrays may be MPI allreduced.");
              return NULL;
          }
          size_t buf_elems = std::min(n, max_elems);
	  char* b = GPAW_MALLOC(char, buf_elems * elemsize);
          for (size_t off = 0; off < n; off += max_elems)
            {
              int chunk = (int)std::min(max_elems, n - off);
              MPI_Allreduce(ptr + off * elemsize, b, chunk, datatype,
                            operation, self->comm);
              memcpy(ptr + off * elemsize, b, (size_t)chunk * elemsize);
            }
          free(b);
#endif
	}
      else
	{
	  int rank;
	  MPI_Comm_rank(self->comm, &rank);
	  char* b = 0;
	  if (rank == root)
	    {
              synchronize_if_gpu(aobj);
#ifdef GPAW_MPI_INPLACE
              if (n <= (size_t)INT_MAX)
                {
	          MPI_Reduce(MPI_IN_PLACE, ptr, (int)n,
			     datatype, operation, root, self->comm);
                }
              else
                {
                  for (size_t off = 0; off < n; off += max_elems)
                    {
                      int chunk = (int)std::min(max_elems, n - off);
                      MPI_Reduce(MPI_IN_PLACE, ptr + off * elemsize, chunk,
                                 datatype, operation, root, self->comm);
                    }
                }
#else
      	      if (!PyArray_Check(aobj))
              {
                  PyErr_SetString(PyExc_RuntimeError,
                                  "With define GPAW_MPI_INPLACE not set, only NumPy arrays may be MPI allreduced.");
                  return NULL;
              }
              size_t buf_elems = std::min(n, max_elems);
              b = GPAW_MALLOC(char, buf_elems * elemsize);
              for (size_t off = 0; off < n; off += max_elems)
                {
                  int chunk = (int)std::min(max_elems, n - off);
                  MPI_Reduce(ptr + off * elemsize, b, chunk, datatype,
                             operation, root, self->comm);
                  memcpy(ptr + off * elemsize, b, (size_t)chunk * elemsize);
                }
	      free(b);
#endif
	    }
	  else
	    {
              synchronize_if_gpu(aobj);
              if (n <= (size_t)INT_MAX)
                {
	          MPI_Reduce(ptr, b, (int)n, datatype,
			     operation, root, self->comm);
                }
              else
                {
                  for (size_t off = 0; off < n; off += max_elems)
                    {
                      int chunk = (int)std::min(max_elems, n - off);
                      MPI_Reduce(ptr + off * elemsize, b, chunk, datatype,
                                 operation, root, self->comm);
                    }
                }
	    }
	}
      Py_RETURN_NONE;
    }
}

static PyObject * mpi_reduce_scalar(MPIObject *self, PyObject *args, PyObject *kwargs,
                                    MPI_Op operation, int allowcomplex)
{
#ifdef GPAW_MPI_DEBUG
  MPI_Barrier(self->comm);
#endif
  PyObject* obj;
  int root = -1;

  // Scary code, see comment in mpi_sendreceive
  static const char *kwlist[] = {"a", "root", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|i:reduce", (char**)kwlist,
				   &obj, &root))
  {
    return NULL;
  }

  CHK_PROC_DEF(root);
  if (PyFloat_Check(obj))
    {
      double din = PyFloat_AS_DOUBLE(obj);
      double dout;
      if (root == -1)
	MPI_Allreduce(&din, &dout, 1, MPI_DOUBLE, operation, self->comm);
      else
	MPI_Reduce(&din, &dout, 1, MPI_DOUBLE, operation, root, self->comm);
      return PyFloat_FromDouble(dout);
    }
  if (PyLong_Check(obj))
    {
      long din = PyLong_AS_LONG(obj);
      long dout;
      if (root == -1)
	MPI_Allreduce(&din, &dout, 1, MPI_LONG, operation, self->comm);
      else
	MPI_Reduce(&din, &dout, 1, MPI_LONG, operation, root, self->comm);
      return PyLong_FromLong(dout);
    }
  else if (PyComplex_Check(obj) && allowcomplex)
    {
      double din[2];
      double dout[2];
      din[0] = PyComplex_RealAsDouble(obj);
      din[1] = PyComplex_ImagAsDouble(obj);
      if (root == -1)
	MPI_Allreduce(&din, &dout, 2, MPI_DOUBLE, operation, self->comm);
      else
	MPI_Reduce(&din, &dout, 2, MPI_DOUBLE, operation, root, self->comm);
      return PyComplex_FromDoubles(dout[0], dout[1]);
    }
  else if (PyComplex_Check(obj))
    {
      PyErr_SetString(PyExc_ValueError,
		      "Operation not allowed on complex numbers");
      return NULL;
    }
  else   // It should be an array
    {
       PyErr_SetString(PyExc_ValueError,
           "Operation not allowed for this datatype for mpi_sum_scalar.");
	      return NULL;
    }
}

static PyObject * mpi_sum(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  return mpi_reduce(self, args, kwargs, MPI_SUM, 1);
}

static PyObject * mpi_sum_scalar(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  return mpi_reduce_scalar(self, args, kwargs, MPI_SUM, 1);
}

static PyObject * mpi_product(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  // No complex numbers as that would give separate products of
  // real and imaginary parts.
  return mpi_reduce(self, args, kwargs,  MPI_PROD, 0);
}

static PyObject * mpi_max(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  return mpi_reduce(self, args,  kwargs, MPI_MAX, 0);
}

static PyObject * mpi_max_scalar(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  return mpi_reduce_scalar(self, args,  kwargs, MPI_MAX, 0);
}

static PyObject * mpi_min(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  return mpi_reduce(self, args,  kwargs, MPI_MIN, 0);
}

static PyObject * mpi_min_scalar(MPIObject *self, PyObject *args, PyObject *kwargs)
{
  return mpi_reduce_scalar(self, args,  kwargs, MPI_MIN, 0);
}

static PyObject * mpi_scatter(MPIObject *self, PyObject *args)
{
  PyObject* sendobj;
  PyObject* recvobj;
  int root;
  if (!PyArg_ParseTuple(args, "OOi:scatter", &sendobj, &recvobj, &root))
    return NULL;
  CHK_ARRAY(recvobj);
  CHK_PROC(root);
  char* source = 0;
  if (self->rank == root) {
    CHK_ARRAY(sendobj);
    CHK_ARRAYS(recvobj, sendobj, self->size); // size(send) = size(recv)*Ncpu
    source = Array_BYTES(sendobj);
    synchronize_if_gpu(sendobj);
  }
  size_t n = gpaw_mpi_nbytes(recvobj);
  char *recvbuf = Array_BYTES(recvobj);
  synchronize_if_gpu(recvobj);
  if (n <= (size_t)INT_MAX && n * (size_t)self->size <= (size_t)INT_MAX) {
    MPI_Scatter(source, (int)n, MPI_BYTE, recvbuf,
                (int)n, MPI_BYTE, root, self->comm);
  } else {
    MPI_Comm coll_comm = get_coll_comm(self);
    if (self->rank == root) {
      gpaw_local_copy(recvobj, recvbuf, sendobj, source + (size_t)root * n, n);
      size_t nchunks = (n + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK;
      if (nchunks > 0 && self->size > 1) {
        MPI_Request *rqs = GPAW_MALLOC(MPI_Request, (size_t)(self->size - 1) * nchunks);
        int idx = 0;
        for (int r = 0; r < self->size; r++) {
          if (r == root) continue;
          char *sptr = source + (size_t)r * n;
          for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK) {
            int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
            MPI_Isend(sptr + off, chunk, MPI_BYTE, r, 7701, coll_comm, &rqs[idx++]);
          }
        }
        MPI_Waitall(idx, rqs, MPI_STATUSES_IGNORE);
        free(rqs);
      }
    } else {
      for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK) {
        int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
        MPI_Recv(recvbuf + off, chunk, MPI_BYTE, root, 7701, coll_comm, MPI_STATUS_IGNORE);
      }
    }
  }
  Py_RETURN_NONE;
}



static PyObject * mpi_allgather(MPIObject *self, PyObject *args)
{
  PyObject* a;
  PyObject* b;
  if (!PyArg_ParseTuple(args, "OO:allgather", &a, &b))
    return NULL;
  CHK_ARRAY(a);
  CHK_ARRAY(b);
  CHK_ARRAYS(a, b, self->size);
  size_t n = gpaw_mpi_nbytes(a);
  char *abuf = Array_BYTES(a);
  char *bbuf = Array_BYTES(b);
  // What about endianness????
  synchronize_if_gpu(a);
  synchronize_if_gpu(b);
  if (n <= (size_t)INT_MAX && n * (size_t)self->size <= (size_t)INT_MAX) {
    MPI_Allgather(abuf, (int)n, MPI_BYTE, bbuf, (int)n,
                  MPI_BYTE, self->comm);
  } else {
    gpaw_local_copy(b, bbuf + (size_t)self->rank * n, a, abuf, n);
    for (int r = 0; r < self->size; r++) {
      char *ptr = bbuf + (size_t)r * n;
      for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK) {
        int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
        MPI_Bcast(ptr + off, chunk, MPI_BYTE, r, self->comm);
      }
    }
  }
  Py_RETURN_NONE;
}

static PyObject * mpi_gather(MPIObject *self, PyObject *args)
{
  PyObject* a;
  int root;
  PyObject* b = 0;
  if (!PyArg_ParseTuple(args, "Oi|O", &a, &root, &b))
    return NULL;
  CHK_ARRAY(a);
  CHK_PROC(root);
  if (root == self->rank)
    {
      CHK_ARRAY(b);
      CHK_ARRAYS(a, b, self->size);
    }
  else if ((PyObject*)b != Py_None && b != NULL)
    {
      fprintf(stderr, "******** Root=%d\n", root);
      PyErr_SetString(PyExc_ValueError,
		      "mpi_gather: b array should not be given on non-root processors.");
      return NULL;
    }
  size_t n = gpaw_mpi_nbytes(a);
  char *abuf = Array_BYTES(a);
  synchronize_if_gpu(a);
  if (self->rank == root)
    synchronize_if_gpu(b);
  if (n <= (size_t)INT_MAX && n * (size_t)self->size <= (size_t)INT_MAX)
    {
      if (root != self->rank)
        MPI_Gather(abuf, (int)n, MPI_BYTE, 0, (int)n, MPI_BYTE, root, self->comm);
      else
        MPI_Gather(abuf, (int)n, MPI_BYTE, Array_BYTES(b), (int)n, MPI_BYTE, root, self->comm);
    }
  else
    {
      MPI_Comm coll_comm = get_coll_comm(self);
      if (self->rank == root)
        {
          char *bbuf = Array_BYTES(b);
          gpaw_local_copy(b, bbuf + (size_t)root * n, a, abuf, n);
          size_t nchunks = (n + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK;
          if (nchunks > 0 && self->size > 1)
            {
              MPI_Request *rqs = GPAW_MALLOC(MPI_Request, (size_t)(self->size - 1) * nchunks);
              int idx = 0;
              for (int r = 0; r < self->size; r++)
                {
                  if (r == root) continue;
                  char *rptr = bbuf + (size_t)r * n;
                  for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
                    {
                      int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
                      MPI_Irecv(rptr + off, chunk, MPI_BYTE, r, 7702, coll_comm, &rqs[idx++]);
                    }
                }
              MPI_Waitall(idx, rqs, MPI_STATUSES_IGNORE);
              free(rqs);
            }
        }
      else
        {
          for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
            {
              int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
              MPI_Send(abuf + off, chunk, MPI_BYTE, root, 7702, coll_comm);
            }
        }
    }
  Py_RETURN_NONE;
}

static PyObject * mpi_broadcast(MPIObject *self, PyObject *args)
{
#ifdef GPAW_MPI_DEBUG
  MPI_Barrier(self->comm);
#endif
  PyObject* buf;
  int root;
  if (!PyArg_ParseTuple(args, "Oi:broadcast", &buf, &root))
    return NULL;
  if (root == self->rank)
      CHK_ARRAY_RO(buf);
  else
      CHK_ARRAY(buf);

  CHK_PROC(root);
  size_t n = gpaw_mpi_nbytes(buf);
  char *ptr = Array_BYTES(buf);
  synchronize_if_gpu(buf);
  if (n <= (size_t)INT_MAX)
    {
      MPI_Bcast(ptr, (int)n, MPI_BYTE, root, self->comm);
    }
  else
    {
      for (size_t off = 0; off < n; off += GPAW_MPI_MAX_CHUNK)
        {
          int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, n - off);
          MPI_Bcast(ptr + off, chunk, MPI_BYTE, root, self->comm);
        }
    }
  Py_RETURN_NONE;
}

static PyObject *mpi_compare(MPIObject *self, PyObject *args)
{
  MPIObject* other;
  int result;
  const char* pyresult;
  if (!PyArg_ParseTuple(args, "O", &other))
    return NULL;

  MPI_Comm_compare(self->comm, other->comm, &result);
  if(result == MPI_IDENT) pyresult = "ident";
  else if (result == MPI_CONGRUENT) pyresult = "congruent";
  else if (result == MPI_SIMILAR) pyresult = "similar";
  else if (result == MPI_UNEQUAL) pyresult = "unequal";
  else return NULL;
  return Py_BuildValue("s", pyresult);
}

static PyObject *mpi_translate_ranks(MPIObject *self, PyObject *args)
{
  PyObject* myranks_anytype; // Conversion to numpy array below
  MPIObject* other;

  if (!PyArg_ParseTuple(args, "OO", &other, &myranks_anytype))
    return NULL;

  // XXXXXX This uses NPY_LONG and NPY_INT.  On some computers the
  // returned array is int32 while np.array(..., dtype=int) returns
  // int64.  This should very probably be changed so it always
  // corresponds to the default int of numpy.

  // This handling of arrays of ranks is taken from the MPICommunicator
  // creation method.  See that method for explanation of casting, datatypes
  // etc.
  PyArrayObject *myranks_long = (PyArrayObject*)PyArray_ContiguousFromAny(
					    myranks_anytype, NPY_LONG, 1, 1);
  if(myranks_long == NULL)
    return NULL;

  int nranks = PyArray_DIM(myranks_long, 0);

  PyArrayObject *myranks;
  myranks = (PyArrayObject*)PyArray_Cast(myranks_long, NPY_INT);

  npy_intp rankshape[1];
  rankshape[0] = PyArray_SIZE(myranks);
  PyArrayObject* other_ranks = (PyArrayObject*)PyArray_SimpleNew(1, rankshape,
								 NPY_INT);

  MPI_Group mygroup, othergroup;
  MPI_Comm_group(self->comm, &mygroup);
  MPI_Comm_group(other->comm, &othergroup);

  int* rankdata = (int*)PyArray_BYTES(myranks);
  int* otherrankdata = (int*)PyArray_BYTES(other_ranks);
  MPI_Group_translate_ranks(mygroup, nranks, rankdata, othergroup,
			    otherrankdata);

  // Return something with a definite value to Python.
  for(int i=0; i < nranks; i++) {
      if(otherrankdata[i] == MPI_UNDEFINED) {
	  otherrankdata[i] = -1;
      }
  }
  PyObject* other_ranks_anytype = PyArray_Cast(other_ranks,
      PyArray_TYPE((PyArrayObject*)myranks_anytype));

  Py_DECREF(myranks_long);
  Py_DECREF(myranks);
  Py_DECREF(other_ranks);
  return (PyObject*)other_ranks_anytype;
}

static inline long long read_cnt_elem(PyObject* arr, int i)
{
  switch (Array_TYPE(arr)) {
    case NPY_BYTE:
      return (long long)((const npy_byte*)Array_DATA(arr))[i];
    case NPY_UBYTE:
      return (long long)((const npy_ubyte*)Array_DATA(arr))[i];
    case NPY_SHORT:
      return (long long)((const npy_short*)Array_DATA(arr))[i];
    case NPY_USHORT:
      return (long long)((const npy_ushort*)Array_DATA(arr))[i];
    case NPY_INT:
      return (long long)((const npy_int*)Array_DATA(arr))[i];
    case NPY_UINT:
      return (long long)((const npy_uint*)Array_DATA(arr))[i];
    case NPY_LONG:
      return (long long)((const npy_long*)Array_DATA(arr))[i];
    case NPY_ULONG: {
      npy_ulong v = ((const npy_ulong*)Array_DATA(arr))[i];
      return (v > (npy_ulong)LLONG_MAX) ? -1LL : (long long)v;
    }
    case NPY_LONGLONG:
      return (long long)((const npy_longlong*)Array_DATA(arr))[i];
    case NPY_ULONGLONG: {
      npy_ulonglong v = ((const npy_ulonglong*)Array_DATA(arr))[i];
      return (v > (npy_ulonglong)LLONG_MAX) ? -1LL : (long long)v;
    }
    default:
      return -1LL;
  }
}

static bool chk_alltoallv_idx_array(PyObject* obj, int min_len, const char* name)
{
  if (!PyArray_Check(obj)) {
    PyErr_Format(PyExc_TypeError, "alltoallv: %s must be a host NumPy array.", name);
    return false;
  }
  PyArrayObject* arr = (PyArrayObject*)obj;
  if (!PyArray_ISCARRAY_RO(arr) || !PyArray_ISINTEGER(arr)) {
    PyErr_Format(PyExc_TypeError, "alltoallv: %s must be a contiguous integer array.", name);
    return false;
  }
  if (PyArray_SIZE(arr) < (npy_intp)min_len) {
    PyErr_Format(PyExc_ValueError, "alltoallv: %s length < communicator size.", name);
    return false;
  }
  return true;
}

static PyObject * mpi_alltoallv(MPIObject *self, PyObject *args)
{
  PyObject* send_obj;
  PyObject* send_cnts;
  PyObject* send_displs;
  PyObject* recv_obj;
  PyObject* recv_cnts;
  PyObject* recv_displs;
  int fast_32bit = 0;

  if (!PyArg_ParseTuple(args, "OOOOOO|i:alltoallv", &send_obj, &send_cnts,
                        &send_displs, &recv_obj,
                        &recv_cnts, &recv_displs, &fast_32bit))
    return NULL;
  CHK_ARRAY(send_obj);
  CHK_ARRAY(recv_obj);
  if (!chk_alltoallv_idx_array(send_cnts, self->size, "send_cnts") ||
      !chk_alltoallv_idx_array(send_displs, self->size, "send_displs") ||
      !chk_alltoallv_idx_array(recv_cnts, self->size, "recv_cnts") ||
      !chk_alltoallv_idx_array(recv_displs, self->size, "recv_displs"))
    return NULL;

  size_t elem_size = (size_t)Array_ITEMSIZE(send_obj);
  if (elem_size != (size_t)Array_ITEMSIZE(recv_obj) || elem_size == 0) {
    PyErr_SetString(PyExc_ValueError, "alltoallv: mismatched send/recv item sizes.");
    return NULL;
  }
  size_t send_nbytes = gpaw_mpi_nbytes(send_obj);
  size_t recv_nbytes = gpaw_mpi_nbytes(recv_obj);

  int local_mode = 0; // 0: MPI_BYTE, 1: unused (reserved), 2: 64-bit chunked P2P
  if (send_nbytes > (size_t)INT_MAX || recv_nbytes > (size_t)INT_MAX)
    local_mode = 2;

  bool has_send = false;
  bool has_recv = false;

  for (int i = 0; i < self->size; i++) {
    long long sc = read_cnt_elem(send_cnts, i);
    long long sd = read_cnt_elem(send_displs, i);
    long long rc = read_cnt_elem(recv_cnts, i);
    long long rd = read_cnt_elem(recv_displs, i);
    if (sc < 0 || sd < 0 || rc < 0 || rd < 0) {
      PyErr_SetString(PyExc_ValueError, "alltoallv: negative count or displacement.");
      return NULL;
    }
    if ((size_t)sc > SIZE_MAX / elem_size || (size_t)sd > SIZE_MAX / elem_size ||
        (size_t)rc > SIZE_MAX / elem_size || (size_t)rd > SIZE_MAX / elem_size) {
      PyErr_SetString(PyExc_OverflowError, "alltoallv: byte offset overflow.");
      return NULL;
    }
    size_t sb = (size_t)sc * elem_size;
    size_t sd_b = (sc > 0) ? ((size_t)sd * elem_size) : 0;
    size_t rb = (size_t)rc * elem_size;
    size_t rd_b = (rc > 0) ? ((size_t)rd * elem_size) : 0;
    if ((sc > 0 && (sd_b > send_nbytes || sb > send_nbytes - sd_b)) ||
        (rc > 0 && (rd_b > recv_nbytes || rb > recv_nbytes - rd_b))) {
      PyErr_SetString(PyExc_ValueError, "alltoallv: slice exceeds buffer bounds.");
      return NULL;
    }
    if (sc > 0) {
      has_send = true;
      if (sc > (long long)INT_MAX || sd > (long long)INT_MAX ||
          sd + sc > (long long)INT_MAX ||
          sb > (size_t)INT_MAX || sd_b > (size_t)INT_MAX ||
          sd_b + sb > (size_t)INT_MAX) {
        local_mode = 2;
      }
    }
    if (rc > 0) {
      has_recv = true;
      if (rc > (long long)INT_MAX || rd > (long long)INT_MAX ||
          rd + rc > (long long)INT_MAX ||
          rb > (size_t)INT_MAX || rd_b > (size_t)INT_MAX ||
          rd_b + rb > (size_t)INT_MAX) {
        local_mode = 2;
      }
    }
  }

  if (self->size == 1) {
    size_t sb0 = (size_t)read_cnt_elem(send_cnts, 0) * elem_size;
    size_t rb0 = (size_t)read_cnt_elem(recv_cnts, 0) * elem_size;
    if (sb0 != rb0) {
      PyErr_SetString(PyExc_ValueError, "alltoallv: mismatched send/recv counts for size-1 comm.");
      return NULL;
    }
    if (sb0 > 0) {
      synchronize_if_gpu(send_obj);
      synchronize_if_gpu(recv_obj);
      size_t sd_b = (size_t)read_cnt_elem(send_displs, 0) * elem_size;
      size_t rd_b = (size_t)read_cnt_elem(recv_displs, 0) * elem_size;
      gpaw_local_copy(recv_obj, Array_BYTES(recv_obj) + rd_b,
                      send_obj, Array_BYTES(send_obj) + sd_b,
                      sb0);
    }
    Py_RETURN_NONE;
  }

  // Collective contract: when fast_32bit=1 is requested, all ranks in
  // self->comm must agree that local counts and offsets fit in 32-bit INT_MAX.
  int global_mode = local_mode;
  if (fast_32bit) {
    if (local_mode != 0) {
      PyErr_SetString(PyExc_ValueError,
                      "alltoallv: fast_32bit requested but counts/bytes exceed 32-bit INT_MAX.");
      return NULL;
    }
    global_mode = 0;
  } else {
    MPI_Allreduce(&local_mode, &global_mode, 1, MPI_INT, MPI_MAX, self->comm);
  }

  synchronize_if_gpu(send_obj);
  synchronize_if_gpu(recv_obj);

  char dummy_s = 0;
  char dummy_r = 0;
  char *sbuf = has_send ? Array_BYTES(send_obj) : &dummy_s;
  char *rbuf = has_recv ? Array_BYTES(recv_obj) : &dummy_r;

  // Guard against aliased/overlapping send and receive buffers in the same
  // memory space (UB in MPI_Alltoallv). Compare integer addresses to avoid
  // relational pointer UB on unrelated allocations.
  char *tmp_sbuf = NULL;
  if (has_send && has_recv &&
      PyArray_Check(send_obj) == PyArray_Check(recv_obj)) {
    uintptr_t s_beg = (uintptr_t)sbuf;
    uintptr_t s_end = s_beg + send_nbytes;
    uintptr_t r_beg = (uintptr_t)rbuf;
    uintptr_t r_end = r_beg + recv_nbytes;
    if (s_beg < r_end && r_beg < s_end) {
      if (!PyArray_Check(send_obj) || !PyArray_Check(recv_obj)) {
        PyErr_SetString(PyExc_ValueError,
                        "alltoallv: overlapping send and recv device buffers are not supported.");
        return NULL;
      }
      tmp_sbuf = (char*)malloc(send_nbytes);
      if (tmp_sbuf == NULL) {
        return PyErr_NoMemory();
      }
      memcpy(tmp_sbuf, sbuf, send_nbytes);
      sbuf = tmp_sbuf;
    }
  }

  int mpi_ret = MPI_SUCCESS;
  if (global_mode < 2) {
    static const int STACK_MAX = 256;
    int s_cnts_stack[STACK_MAX];
    int s_displs_stack[STACK_MAX];
    int r_cnts_stack[STACK_MAX];
    int r_displs_stack[STACK_MAX];

    int *s_cnts = (self->size <= STACK_MAX) ? s_cnts_stack : GPAW_MALLOC(int, self->size);
    int *s_displs = (self->size <= STACK_MAX) ? s_displs_stack : GPAW_MALLOC(int, self->size);
    int *r_cnts = (self->size <= STACK_MAX) ? r_cnts_stack : GPAW_MALLOC(int, self->size);
    int *r_displs = (self->size <= STACK_MAX) ? r_displs_stack : GPAW_MALLOC(int, self->size);

    size_t scale = (global_mode == 0) ? elem_size : 1;
    for (int i = 0; i < self->size; i++) {
      long long sc = read_cnt_elem(send_cnts, i);
      long long rc = read_cnt_elem(recv_cnts, i);
      s_cnts[i] = (int)(sc * (long long)scale);
      s_displs[i] = (sc > 0) ? (int)(read_cnt_elem(send_displs, i) * (long long)scale) : 0;
      r_cnts[i] = (int)(rc * (long long)scale);
      r_displs[i] = (rc > 0) ? (int)(read_cnt_elem(recv_displs, i) * (long long)scale) : 0;
    }

    if (global_mode == 0) {
      mpi_ret = MPI_Alltoallv(sbuf, s_cnts, s_displs, MPI_BYTE,
                              rbuf, r_cnts, r_displs, MPI_BYTE,
                              self->comm);
    } else {
      MPI_Datatype elem_type;
      MPI_Type_contiguous((int)elem_size, MPI_BYTE, &elem_type);
      MPI_Type_commit(&elem_type);
      mpi_ret = MPI_Alltoallv(sbuf, s_cnts, s_displs, elem_type,
                              rbuf, r_cnts, r_displs, elem_type,
                              self->comm);
      MPI_Type_free(&elem_type);
    }

    if (self->size > STACK_MAX) {
      free(s_cnts);
      free(s_displs);
      free(r_cnts);
      free(r_displs);
    }
  } else {
    MPI_Comm coll_comm = get_coll_comm(self);
    size_t total_rqs = 0;
    for (int i = 0; i < self->size; i++) {
      if (i == self->rank) continue;
      size_t sb = (size_t)read_cnt_elem(send_cnts, i) * elem_size;
      size_t rb = (size_t)read_cnt_elem(recv_cnts, i) * elem_size;
      if (sb > 0) total_rqs += (sb + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK;
      if (rb > 0) total_rqs += (rb + GPAW_MPI_MAX_CHUNK - 1) / GPAW_MPI_MAX_CHUNK;
    }
    size_t self_bytes = (size_t)read_cnt_elem(send_cnts, self->rank) * elem_size;
    if (self_bytes > 0) {
      size_t sd_b = (size_t)read_cnt_elem(send_displs, self->rank) * elem_size;
      size_t rd_b = (size_t)read_cnt_elem(recv_displs, self->rank) * elem_size;
      gpaw_local_copy(recv_obj, rbuf + rd_b, send_obj, sbuf + sd_b, self_bytes);
    }
    if (total_rqs > 0) {
      MPI_Request *rqs = GPAW_MALLOC(MPI_Request, total_rqs);
      int idx = 0;
      for (int i = 0; i < self->size; i++) {
        if (i == self->rank) continue;
        size_t rb = (size_t)read_cnt_elem(recv_cnts, i) * elem_size;
        size_t rd_b = (rb > 0) ? ((size_t)read_cnt_elem(recv_displs, i) * elem_size) : 0;
        for (size_t off = 0; off < rb; off += GPAW_MPI_MAX_CHUNK) {
          int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, rb - off);
          MPI_Irecv(rbuf + rd_b + off, chunk, MPI_BYTE, i, 7703, coll_comm, &rqs[idx++]);
        }
      }
      for (int i = 0; i < self->size; i++) {
        if (i == self->rank) continue;
        size_t sb = (size_t)read_cnt_elem(send_cnts, i) * elem_size;
        size_t sd_b = (sb > 0) ? ((size_t)read_cnt_elem(send_displs, i) * elem_size) : 0;
        for (size_t off = 0; off < sb; off += GPAW_MPI_MAX_CHUNK) {
          int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, sb - off);
          MPI_Isend(sbuf + sd_b + off, chunk, MPI_BYTE, i, 7703, coll_comm, &rqs[idx++]);
        }
      }
      mpi_ret = MPI_Waitall(idx, rqs, MPI_STATUSES_IGNORE);
      free(rqs);
    }
  }

  if (tmp_sbuf != NULL) {
    free(tmp_sbuf);
  }
  if (mpi_ret != MPI_SUCCESS) {
    PyErr_Format(PyExc_RuntimeError, "alltoallv: MPI call failed with code %d.", mpi_ret);
    return NULL;
  }

  Py_RETURN_NONE;
}

static PyObject * mpi_ialltoallv(MPIObject *self, PyObject *args)
{
  PyObject* send_obj;
  PyObject* send_cnts;
  PyObject* send_displs;
  PyObject* recv_obj;
  PyObject* recv_cnts;
  PyObject* recv_displs;
  int fast_32bit = 0;

  if (!PyArg_ParseTuple(args, "OOOOOO|i:ialltoallv", &send_obj, &send_cnts,
                        &send_displs, &recv_obj,
                        &recv_cnts, &recv_displs, &fast_32bit))
    return NULL;
  CHK_ARRAY(send_obj);
  CHK_ARRAY(recv_obj);
  if (!chk_alltoallv_idx_array(send_cnts, self->size, "send_cnts") ||
      !chk_alltoallv_idx_array(send_displs, self->size, "send_displs") ||
      !chk_alltoallv_idx_array(recv_cnts, self->size, "recv_cnts") ||
      !chk_alltoallv_idx_array(recv_displs, self->size, "recv_displs"))
    return NULL;

  size_t elem_size = (size_t)Array_ITEMSIZE(send_obj);
  if (elem_size != (size_t)Array_ITEMSIZE(recv_obj) || elem_size == 0) {
    PyErr_SetString(PyExc_ValueError, "ialltoallv: mismatched send/recv item sizes.");
    return NULL;
  }
  size_t send_nbytes = gpaw_mpi_nbytes(send_obj);
  size_t recv_nbytes = gpaw_mpi_nbytes(recv_obj);

  int local_mode = 0;
  if (send_nbytes > (size_t)INT_MAX || recv_nbytes > (size_t)INT_MAX)
    local_mode = 2;

  bool has_send = false;
  bool has_recv = false;

  for (int i = 0; i < self->size; i++) {
    long long sc = read_cnt_elem(send_cnts, i);
    long long sd = read_cnt_elem(send_displs, i);
    long long rc = read_cnt_elem(recv_cnts, i);
    long long rd = read_cnt_elem(recv_displs, i);
    if (sc < 0 || sd < 0 || rc < 0 || rd < 0) {
      PyErr_SetString(PyExc_ValueError, "ialltoallv: negative count or displacement.");
      return NULL;
    }
    if ((size_t)sc > SIZE_MAX / elem_size || (size_t)sd > SIZE_MAX / elem_size ||
        (size_t)rc > SIZE_MAX / elem_size || (size_t)rd > SIZE_MAX / elem_size) {
      PyErr_SetString(PyExc_OverflowError, "ialltoallv: byte offset overflow.");
      return NULL;
    }
    size_t sb = (size_t)sc * elem_size;
    size_t sd_b = (sc > 0) ? ((size_t)sd * elem_size) : 0;
    size_t rb = (size_t)rc * elem_size;
    size_t rd_b = (rc > 0) ? ((size_t)rd * elem_size) : 0;
    if ((sc > 0 && (sd_b > send_nbytes || sb > send_nbytes - sd_b)) ||
        (rc > 0 && (rd_b > recv_nbytes || rb > recv_nbytes - rd_b))) {
      PyErr_SetString(PyExc_ValueError, "ialltoallv: slice exceeds buffer bounds.");
      return NULL;
    }
    if (sc > 0) {
      has_send = true;
      if (sc > (long long)INT_MAX || sd > (long long)INT_MAX ||
          sd + sc > (long long)INT_MAX ||
          sb > (size_t)INT_MAX || sd_b > (size_t)INT_MAX ||
          sd_b + sb > (size_t)INT_MAX) {
        local_mode = 2;
      }
    }
    if (rc > 0) {
      has_recv = true;
      if (rc > (long long)INT_MAX || rd > (long long)INT_MAX ||
          rd + rc > (long long)INT_MAX ||
          rb > (size_t)INT_MAX || rd_b > (size_t)INT_MAX ||
          rd_b + rb > (size_t)INT_MAX) {
        local_mode = 2;
      }
    }
  }

  auto make_done_request = []() -> PyObject* {
    GPAW_MPI_Request* req = PyObject_NEW(GPAW_MPI_Request, &GPAW_MPI_Request_type);
    if (req == NULL)
      return NULL;
    req->rq = MPI_REQUEST_NULL;
    req->rqs = NULL;
    req->nrqs = 1;
    req->buffer = NULL;
    req->status = 0;
    return (PyObject*)req;
  };

  if (self->size == 1) {
    PyObject* done = mpi_alltoallv(self, args);
    if (done == NULL)
      return NULL;
    Py_DECREF(done);
    return make_done_request();
  }

  int global_mode = local_mode;
  if (fast_32bit) {
    if (local_mode != 0) {
      PyErr_SetString(PyExc_ValueError,
                      "ialltoallv: fast_32bit requested but counts/bytes exceed 32-bit INT_MAX.");
      return NULL;
    }
    global_mode = 0;
  } else {
    MPI_Allreduce(&local_mode, &global_mode, 1, MPI_INT, MPI_MAX, self->comm);
  }

  if (global_mode != 0) {
    PyObject* done = mpi_alltoallv(self, args);
    if (done == NULL)
      return NULL;
    Py_DECREF(done);
    return make_done_request();
  }

  synchronize_if_gpu(send_obj);
  synchronize_if_gpu(recv_obj);

  // Guard rank-locally against aliased/overlapping send and receive buffers
  // WITHOUT diverging from collective MPI_Ialltoallv across ranks.
  PyObject* send_keep = send_obj;
  bool send_keep_owned = false;
  if (has_send && has_recv &&
      PyArray_Check(send_obj) == PyArray_Check(recv_obj)) {
    uintptr_t s_beg = (uintptr_t)Array_BYTES(send_obj);
    uintptr_t s_end = s_beg + send_nbytes;
    uintptr_t r_beg = (uintptr_t)Array_BYTES(recv_obj);
    uintptr_t r_end = r_beg + recv_nbytes;
    if (s_beg < r_end && r_beg < s_end) {
      if (!PyArray_Check(send_obj) || !PyArray_Check(recv_obj)) {
        PyErr_SetString(
            PyExc_ValueError,
            "ialltoallv: overlapping send and recv device buffers are not supported.");
        return NULL;
      }
      send_keep = PyArray_NewCopy((PyArrayObject*)send_obj, NPY_CORDER);
      if (send_keep == NULL) {
        return NULL;
      }
      send_keep_owned = true;
    }
  }

  npy_intp meta_len = (npy_intp)(4 * self->size + 4);
  PyArrayObject* meta_arr = (PyArrayObject*)PyArray_SimpleNew(1, &meta_len, NPY_INT);
  if (meta_arr == NULL) {
    if (send_keep_owned)
      Py_DECREF(send_keep);
    return NULL;
  }
  int* meta = (int*)PyArray_DATA(meta_arr);
  int* s_cnts = meta;
  int* s_displs = meta + self->size;
  int* r_cnts = meta + 2 * self->size;
  int* r_displs = meta + 3 * self->size;
  char* dummy_s = (char*)(meta + 4 * self->size);
  char* dummy_r = (char*)(meta + 4 * self->size + 2);
  meta[4 * self->size] = 0;
  meta[4 * self->size + 1] = 0;
  meta[4 * self->size + 2] = 0;
  meta[4 * self->size + 3] = 0;

  for (int i = 0; i < self->size; i++) {
    long long sc = read_cnt_elem(send_cnts, i);
    long long rc = read_cnt_elem(recv_cnts, i);
    s_cnts[i] = (int)(sc * (long long)elem_size);
    s_displs[i] = (sc > 0) ? (int)(read_cnt_elem(send_displs, i) * (long long)elem_size) : 0;
    r_cnts[i] = (int)(rc * (long long)elem_size);
    r_displs[i] = (rc > 0) ? (int)(read_cnt_elem(recv_displs, i) * (long long)elem_size) : 0;
  }

  char* sbuf = has_send ? Array_BYTES(send_keep) : dummy_s;
  char* rbuf = has_recv ? Array_BYTES(recv_obj) : dummy_r;

  GPAW_MPI_Request* req = PyObject_NEW(GPAW_MPI_Request, &GPAW_MPI_Request_type);
  if (req == NULL) {
    Py_DECREF(meta_arr);
    if (send_keep_owned)
      Py_DECREF(send_keep);
    return NULL;
  }
  PyObject* keep_alive = PyTuple_New(3);
  if (keep_alive == NULL) {
    Py_DECREF(meta_arr);
    if (send_keep_owned)
      Py_DECREF(send_keep);
    PyObject_Del(req);
    return NULL;
  }
  if (!send_keep_owned)
    Py_INCREF(send_keep);
  Py_INCREF(recv_obj);
  PyTuple_SET_ITEM(keep_alive, 0, send_keep);
  PyTuple_SET_ITEM(keep_alive, 1, recv_obj);
  PyTuple_SET_ITEM(keep_alive, 2, (PyObject*)meta_arr);

  req->rq = MPI_REQUEST_NULL;
  req->rqs = NULL;
  req->nrqs = 1;
  req->buffer = keep_alive;
  req->status = 0;

  int mpi_ret = MPI_Ialltoallv(sbuf, s_cnts, s_displs, MPI_BYTE,
                               rbuf, r_cnts, r_displs, MPI_BYTE,
                               self->comm, &(req->rq));
  if (mpi_ret != MPI_SUCCESS) {
    Py_DECREF(keep_alive);
    req->buffer = NULL;
    PyObject_Del(req);
    PyErr_Format(PyExc_RuntimeError, "ialltoallv: MPI_Ialltoallv failed with code %d.", mpi_ret);
    return NULL;
  }
  req->status = 1;
  return (PyObject*)req;
}

static PyObject * get_members(MPIObject *self, PyObject *args)
{
  PyArrayObject *ranks;
  npy_intp ranks_dims[1] = {self->size};
  ranks = (PyArrayObject *) PyArray_SimpleNew(1, ranks_dims, NPY_INT);
  if (ranks == NULL)
    return NULL;
  memcpy(INTP(ranks), self->members, self->size*sizeof(int));
  PyObject* values = Py_BuildValue("O", ranks);
  Py_DECREF(ranks);
  return values;
}

// See the documentation for corresponding function in debug wrapper
// for the purpose of this function (gpaw/mpi/__init__.py)
static PyObject * get_c_object(MPIObject *self, PyObject *args)
{
  return PyLong_FromVoidPtr(&self->comm);
}

// Forward declaration of MPI_Communicator because it needs MPIType
// that needs MPI_getattr that needs MPI_Methods that need
// MPI_Communicator that need ...
static PyObject * MPICommunicator(MPIObject *self, PyObject *args);

static PyMethodDef mpi_methods[] = {
    {"sendreceive",          (PyCFunction)mpi_sendreceive,
     METH_VARARGS|METH_KEYWORDS,
     "sendreceive(a, dest, b, src, desttag=123, srctag=123) sends an array a to dest and receives an array b from src."},
    {"receive",          (PyCFunction)mpi_receive,
     METH_VARARGS|METH_KEYWORDS,
     "receive(a, src, tag=123, block=1) receives array a from src."},
    {"send",             (PyCFunction)mpi_send,
     METH_VARARGS|METH_KEYWORDS,
     "send(a, dest, tag=123, block=1) sends array a to dest."},
    {"ssend",             (PyCFunction)mpi_ssend,
     METH_VARARGS|METH_KEYWORDS,
     "ssend(a, dest, tag=123) synchronously sends array a to dest."},
    {"abort",            (PyCFunction)mpi_abort,        METH_VARARGS,
     "abort(errcode) aborts all MPI tasks."},
    {"name",             (PyCFunction)mpi_name,         METH_NOARGS,
     "name() returns the name of the processor node."},
    {"barrier",          (PyCFunction)mpi_barrier,      METH_NOARGS,
     "barrier() synchronizes all MPI tasks"},
    {"test",             (PyCFunction)mpi_test,         METH_VARARGS,
     "test(request) tests if a nonblocking communication is complete."},
    {"testall",          (PyCFunction)mpi_testall,      METH_O,
     "testall(list_of_rqs) tests if multiple nonblocking communications are complete."},
    {"wait",             (PyCFunction)mpi_wait,         METH_VARARGS,
     "wait(request) waits for a nonblocking communication to complete."},
    {"waitall",          (PyCFunction)mpi_waitall,      METH_O,
     "waitall(list_of_rqs) waits for multiple nonblocking communications to complete."},
    {"sum",              (PyCFunction)mpi_sum,
     METH_VARARGS|METH_KEYWORDS,
     "sum(a, root=-1) sums arrays, result on all tasks unless root is given."},
    {"sum_scalar",       (PyCFunction)mpi_sum_scalar,
     METH_VARARGS|METH_KEYWORDS,
     "sum_scalar(a, root=-1) sums numbers, result on all tasks unless root is given. Returns the sum."},
    {"product",          (PyCFunction)mpi_product,
     METH_VARARGS|METH_KEYWORDS,
     "product(a, root=-1) multiplies arrays, result on all tasks unless root is given."},
    {"max",              (PyCFunction)mpi_max,
     METH_VARARGS|METH_KEYWORDS,
     "max(a, root=-1) maximum of arrays, result on all tasks unless root is given."},
    {"max_scalar",       (PyCFunction)mpi_max_scalar,
     METH_VARARGS|METH_KEYWORDS,
     "max_sclar(a, root=-1) maximum of scalars, result on all tasks unless root is given. Returns the value."},
    {"min",              (PyCFunction)mpi_min,
     METH_VARARGS|METH_KEYWORDS,
     "min(a, root=-1) minimum of arrays, result on all tasks unless root is given."},
    {"min_scalar",       (PyCFunction)mpi_min_scalar,
     METH_VARARGS|METH_KEYWORDS,
     "min_scalar(a, root=-1) minimum of scalars, result on all tasks unless root is given. Returns the value."},
    {"scatter",          (PyCFunction)mpi_scatter,      METH_VARARGS,
     "scatter(src, target, root) distributes array from root task."},
    {"gather",           (PyCFunction)mpi_gather,       METH_VARARGS,
     "gather(src, root, target=None) gathers data from all tasks on root task."},
    {"all_gather",       (PyCFunction)mpi_allgather,    METH_VARARGS,
     "all_gather(src, target) gathers data from all tasks on all tasks."},
    {"alltoallv",       (PyCFunction)mpi_alltoallv,    METH_VARARGS,
     "alltoallv(sbuf, scnt, sdispl, rbuf, ...) send data from all tasks to all tasks."},
    {"ialltoallv",      (PyCFunction)mpi_ialltoallv,   METH_VARARGS,
     "ialltoallv(sbuf, scnt, sdispl, rbuf, ...) non-blocking alltoallv returning an MPI_Request."},
    {"broadcast",        (PyCFunction)mpi_broadcast,    METH_VARARGS,
     "broadcast(buffer, root) Broadcast data in-place from root task."},
    {"compare",          (PyCFunction)mpi_compare,      METH_VARARGS,
     "compare two communicators for identity using MPI_Comm_compare."},
    {"translate_ranks",  (PyCFunction)mpi_translate_ranks, METH_VARARGS,
     "figure out correspondence between ranks on two communicators."},
    {"get_members",      (PyCFunction)get_members,      METH_VARARGS, 0},
    {"get_c_object",     (PyCFunction)get_c_object,     METH_VARARGS, 0},
    {"new_communicator", (PyCFunction)MPICommunicator,  METH_VARARGS,
     "new_communicator(ranks) creates a new communicator."},
    {0, 0, 0, 0}
};

static PyMemberDef mpi_members[] = {
  {"size", T_INT, offsetof(MPIObject, size), 0, "Number of processors"},
  {"rank", T_INT, offsetof(MPIObject, rank), 0, "Number of this processor"},
  {"parent", T_OBJECT_EX, offsetof(MPIObject, parent), 0, "Parent communicator"},
  {0, 0, 0, 0, 0}  /* Sentinel */
};

// __new__
static PyObject *NewMPIObject(PyTypeObject* type, PyObject *args,
			      PyObject *kwds)
{
    static char *kwlist[] = {NULL};
    MPIObject* self;

    if (! PyArg_ParseTupleAndKeywords(args, kwds, "", kwlist))
	return NULL;

    self = (MPIObject *) type->tp_alloc(type, 0);
    if (self == NULL)
	return NULL;

    mpi_ensure_initialized();

    MPI_Comm_size(MPI_COMM_WORLD, &(self->size));
    MPI_Comm_rank(MPI_COMM_WORLD, &(self->rank));
    self->comm = MPI_COMM_WORLD;
    Py_INCREF(Py_None);
    self->parent = Py_None;
    self->members = (int*) malloc(self->size*sizeof(int));
    if (self->members == NULL)
	return NULL;
    for (int i=0; i<self->size; i++)
	self->members[i] = i;

    return (PyObject *) self;
}

// __init__ does nothing.
static int InitMPIObject(MPIObject* self, PyObject *args, PyObject *kwds)
{
  static char *kwlist[] = {NULL};

  if (! PyArg_ParseTupleAndKeywords(args, kwds, "", kwlist))
    return -1;

  return 0;
}


PyTypeObject MPIType = {
  PyVarObject_HEAD_INIT(NULL, 0)
  "MPI",                     /*tp_name*/
  sizeof(MPIObject),         /*tp_basicsize*/
  0,                         /*tp_itemsize*/
  (destructor)mpi_dealloc,   /*tp_dealloc*/
  0,                         /*tp_print*/
  0,                         /*tp_getattr*/
  0,                         /*tp_setattr*/
  0,                         /*tp_compare*/
  0,                         /*tp_repr*/
  0,                         /*tp_as_number*/
  0,                         /*tp_as_sequence*/
  0,                         /*tp_as_mapping*/
  0,                         /*tp_hash*/
  0,                         /*tp_call*/
  0,                         /*tp_str*/
  0,                         /*tp_getattro*/
  0,                         /*tp_setattro*/
  0,                         /*tp_as_buffer*/
  Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, /*tp_flags*/
  "MPI object",              /*tp_doc*/
  0,                         /*tp_traverse*/
  0,                         /*tp_clear*/
  0,                         /*tp_richcompare*/
  0,                         /*tp_weaklistoffset*/
  0,                         /*tp_iter*/
  0,                         /*tp_iternext*/
  mpi_methods,               /*tp_methods*/
  mpi_members,               /*tp_members*/
  0,                         /*tp_getset*/
  0,                         /*tp_base*/
  0,                         /*tp_dict*/
  0,                         /*tp_descr_get*/
  0,                         /*tp_descr_set*/
  0,                         /*tp_dictoffset*/
  (initproc)InitMPIObject,   /*tp_init*/
  0,                         /*tp_alloc*/
  NewMPIObject,              /*tp_new*/
};


static PyObject * MPICommunicator(MPIObject *self, PyObject *args)
{
  PyObject* orig_ranks;
  if (!PyArg_ParseTuple(args, "O", &orig_ranks))
    return NULL;
  // NB: int32 is NPY_LONG on 32-bit Linux and NPY_INT on 64-bit Linux!
  // First convert to NumPy array of NPY_LONG, then cast to NPY_INT, to
  // allow both 32 and 64 bit integers in the argument (except 64 on 32).
  PyArrayObject *ranks = (PyArrayObject*)PyArray_ContiguousFromAny(
					    orig_ranks, NPY_LONG, 1, 1);
  if (ranks == NULL)
    return NULL;
  PyArrayObject *iranks;
  int n = PyArray_DIM(ranks, 0);
  iranks = (PyArrayObject*)PyArray_Cast((PyArrayObject*) ranks, NPY_INT);
  Py_DECREF(ranks);
  if (iranks == NULL)
    return NULL;
  // Check that all ranks make sense
  for (int i = 0; i < n; i++)
    {
      int *x = (int*)PyArray_GETPTR1(iranks, i);
      if (*x < 0 || *x >= self->size)
	{
	  Py_DECREF(iranks);
	  PyErr_SetString(PyExc_ValueError, "invalid rank");
	  return NULL;
	}
      for (int j = 0; j < i; j++)
	{
	  int *y = (int*)PyArray_GETPTR1(iranks, j);
	  if (*y == *x)
	    {
	      Py_DECREF(iranks);
	      PyErr_SetString(PyExc_ValueError, "duplicate rank");
	      return NULL;
	    }
	}
    }
  MPI_Group group;
  MPI_Comm_group(self->comm, &group);
  MPI_Group newgroup;
  MPI_Group_incl(group, n, (int *) PyArray_BYTES(iranks), &newgroup);
  MPI_Comm comm;
  MPI_Comm_create(self->comm, newgroup, &comm); // has a memory leak!
#ifdef GPAW_MPI_DEBUG
  if (comm != MPI_COMM_NULL)
    {
      // Default Errhandler is MPI_ERRORS_ARE_FATAL
      MPI_Errhandler_set(comm, MPI_ERRORS_RETURN);
#ifdef __bgp__
      int result;
      int rank;
      MPI_Comm_rank(comm, &rank);
      MPIX_Get_property(comm, MPIDO_RECT_COMM, &result);
      if (rank == 0) {
	if(result) fprintf(stderr, "Get_property: comm is rectangular. \n");
      }
#endif
    }
#endif // GPAW_MPI_DEBUG
  MPI_Group_free(&newgroup);
  MPI_Group_free(&group);
  if (comm == MPI_COMM_NULL)
    {
      Py_DECREF(iranks);
      Py_RETURN_NONE;
    }
  else
    {
      MPIObject *obj = PyObject_NEW(MPIObject, &MPIType);
      if (obj == NULL)
	return NULL;
      MPI_Comm_size(comm, &(obj->size));
      MPI_Comm_rank(comm, &(obj->rank));
      obj->comm = comm;
      if (obj->parent == Py_None)
	Py_DECREF(obj->parent);
      obj->members = (int*) malloc(obj->size*sizeof(int));
      if (obj->members == NULL)
	return NULL;
      memcpy(obj->members, (int *) PyArray_BYTES(iranks), obj->size*sizeof(int));
      Py_DECREF(iranks);

      // Make sure that MPI_COMM_WORLD is kept alive till the end (we
      // don't want MPI_Finalize to be called before MPI_Comm_free):
      Py_INCREF(self);
      obj->parent = (PyObject*)self;
      return (PyObject*)obj;
    }
}


PyObject* globally_broadcast_bytes(PyObject *self, PyObject *args)
{
    PyObject *pybytes;
    if(!PyArg_ParseTuple(args, "O", &pybytes)){
        return NULL;
    }

    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
        if (!PyBytes_Check(pybytes)) {
            PyErr_SetString(PyExc_TypeError, "globally_broadcast_bytes requires a bytes object on rank 0.");
            return NULL;
        }
        return PyBytes_FromStringAndSize(
            PyBytes_AS_STRING(pybytes), PyBytes_GET_SIZE(pybytes));
    }

    MPI_Comm comm = MPI_COMM_WORLD;
    int rank;
    MPI_Comm_rank(comm, &rank);

    long size = -1;
    if(rank == 0) {
        if (PyBytes_Check(pybytes)) {
            Py_ssize_t psz = PyBytes_GET_SIZE(pybytes);
            if (psz >= 0 && psz <= LONG_MAX)
                size = (long)psz;
        }
    }
    MPI_Bcast(&size, 1, MPI_LONG, 0, comm);
    if (size < 0) {
        PyErr_SetString(PyExc_TypeError, "globally_broadcast_bytes requires a bytes object on rank 0.");
        return NULL;
    }
    if (size == 0) {
        return PyBytes_FromStringAndSize("", 0);
    }

    char *dst = (char *)malloc((size_t)size);
    int alloc_ok = (dst != NULL) ? 1 : 0;
    int all_ok = 0;
    MPI_Allreduce(&alloc_ok, &all_ok, 1, MPI_INT, MPI_MIN, comm);
    if (!all_ok) {
        free(dst);
        return PyErr_NoMemory();
    }
    if(rank == 0) {
        const char *src = PyBytes_AsString(pybytes);
        memcpy(dst, src, (size_t)size);
    }
    size_t usize = (size_t)size;
    if (usize <= (size_t)INT_MAX) {
        MPI_Bcast(dst, (int)usize, MPI_BYTE, 0, comm);
    } else {
        for (size_t off = 0; off < usize; off += GPAW_MPI_MAX_CHUNK) {
            int chunk = (int)std::min(GPAW_MPI_MAX_CHUNK, usize - off);
            MPI_Bcast(dst + off, chunk, MPI_BYTE, 0, comm);
        }
    }

    PyObject *value = PyBytes_FromStringAndSize(dst, size);
    free(dst);
    return value;
}

#endif // PARALLEL
