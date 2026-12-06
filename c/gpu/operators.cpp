#include "python_utils.h"
#include "extensions.h"
#include "operators.h"
#include "bmgs.h"
#include "gpu.h"
#include <cstddef>
#include <stdlib.h>
#include <pthread.h>
#include <mpi.h>

#define OPERATOR_NSTREAMS (2)

static gpuStream_t operator_stream[OPERATOR_NSTREAMS];
static gpuEvent_t operator_event[3];
static int operator_streams = 0;
static gpuStream_t operator_last_stream = 0;
static int operator_has_last = 0;

static double *operator_buf_gpu = NULL;
static size_t operator_buf_size = 0;
static int operator_init_count = 0;

/*
 * Increment reference count to register a new operator object
 * and copy the stencil to the GPU.
 */
void operator_init_gpu(OperatorObject *self)
{
    self->stencil_gpu = bmgs_stencil_to_gpu(&(self->stencil));
    operator_init_count++;
}

/*
 * Ensure buffer is allocated and is big enough. Reallocate only if
 * size has increased.
 *
 * Create also GPU streams and events if not already created.
 */
void operator_alloc_buffers(OperatorObject *self, int blocks)
{
    const boundary_conditions* bc = self->bc;
    const int* size2 = bc->size2;
    size_t ng2 = (size_t)bc->ndouble * size2[0] * size2[1] * size2[2] * blocks;

    if (ng2 > operator_buf_size) {
        if (operator_has_last)
            gpuEventSynchronize(operator_event[2]);
        gpuFree(operator_buf_gpu);
        gpuCheckLastError();
        gpuMalloc(&operator_buf_gpu, sizeof(double) * ng2);
        operator_buf_size = ng2;
    }
    if (!operator_streams) {
        for (int i=0; i < OPERATOR_NSTREAMS; i++) {
            gpuStreamCreate(&(operator_stream[i]));
        }
        for (int i=0; i < 3; i++) {
            gpuEventCreateWithFlags(
                    &operator_event[i],
                    gpuEventDefault|gpuEventDisableTiming);
        }
        operator_streams = OPERATOR_NSTREAMS;
    }
}

/*
 * Reset reference count and unset buffer.
 */
void operator_init_buffers_gpu()
{
    operator_buf_gpu = NULL;
    operator_buf_size = 0;
    operator_init_count = 0;
    operator_streams = 0;
    operator_last_stream = 0;
    operator_has_last = 0;
}

/*
 * Deallocate buffer and destroy GPU streams and events,
 * or decrease reference count
 *
 * arguments:
 *   (int) force -- if true, force deallocation etc.
 */
void operator_dealloc_gpu(int force)
{
    if (force) {
        operator_init_count = 1;
    }
    if (operator_init_count == 1) {
        if (operator_has_last) {
            gpuEventSynchronize(operator_event[2]);
        }
        if (operator_streams) {
            for (int i=0; i < OPERATOR_NSTREAMS; i++) {
                gpuStreamSynchronize(operator_stream[i]);
                gpuStreamDestroy(operator_stream[i]);
            }
            for (int i=0; i < 3; i++) {
                gpuEventDestroy(operator_event[i]);
            }
        }
        gpuFree(operator_buf_gpu);
        operator_init_buffers_gpu();
        return;
    }
    if (operator_init_count > 0) {
        operator_init_count--;
    }
}

/*
 * Run the relax algorithm (see Operator_relax() in ../operators.c)
 * on the GPU.
 */
static void _operator_relax_gpu(OperatorObject* self, int relax_method,
                                double *fun, const double *src,
                                int nrelax, double w,
                                gpuStream_t caller_stream)
{
    boundary_conditions* bc = self->bc;

    MPI_Request recvreq[3][2];
    MPI_Request sendreq[3][2];

    const double_complex *ph;
    ph = 0;

    int blocks = 1;
    operator_alloc_buffers(self, blocks);
    if (operator_has_last && operator_last_stream != caller_stream)
        gpuStreamWaitEvent(caller_stream, operator_event[2], 0);

    int boundary = 0;
    if (bc->sendproc[0][0] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_X0;
    if (bc->sendproc[0][1] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_X1;
    if (bc->sendproc[1][0] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Y0;
    if (bc->sendproc[1][1] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Y1;
    if (bc->sendproc[2][0] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Z0;
    if (bc->sendproc[2][1] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Z1;

    int gpu_overlap = bmgs_fd_boundary_test(&self->stencil_gpu, boundary,
                                            bc->ndouble);
    size_t nsendrecvs = 0;
    for (int i=0; i < 3; i++) {
        for (int j=0; j < 2; j++) {
            nsendrecvs += (size_t)MAX(bc->nsend[i][j], bc->nrecv[i][j])
                        * blocks * sizeof(double);
        }
    }
    gpu_overlap &= (nsendrecvs > GPU_OVERLAP_SIZE);
    if (gpu_overlap)
        gpuEventRecord(operator_event[1], caller_stream);

    for (int n=0; n < nrelax; n++ ) {
        if (gpu_overlap) {
            gpuStreamWaitEvent(operator_stream[0], operator_event[1], 0);
            bc_unpack_paste_gpu(bc, fun, operator_buf_gpu, recvreq,
                                operator_stream[0], 1);
            gpuEventRecord(operator_event[0], operator_stream[0]);

            bmgs_relax_gpu(relax_method, &self->stencil_gpu,
                           operator_buf_gpu, fun, src, w,
                           boundary|GPAW_BOUNDARY_SKIP,
                           operator_stream[0]);
            gpuStreamWaitEvent(operator_stream[1], operator_event[0], 0);
            for (int i=0; i < 3; i++) {
                bc_unpack_gpu_async(bc, operator_buf_gpu, i,
                                    recvreq, sendreq[i], ph + 2 * i,
                                    operator_stream[1], 1);
            }
            bmgs_relax_gpu(relax_method, &self->stencil_gpu,
                           operator_buf_gpu, fun, src, w,
                           boundary|GPAW_BOUNDARY_ONLY,
                           operator_stream[1]);
            gpuEventRecord(operator_event[1], operator_stream[1]);
        } else {
            bc_unpack_paste_gpu(bc, fun, operator_buf_gpu, recvreq,
                                caller_stream, 1);
            for (int i=0; i < 3; i++) {
                bc_unpack_gpu(bc, operator_buf_gpu, i,
                              recvreq, sendreq[i], ph + 2 * i, caller_stream, 1);
            }
            bmgs_relax_gpu(relax_method, &self->stencil_gpu,
                           operator_buf_gpu, fun, src, w,
                           GPAW_BOUNDARY_NORMAL, caller_stream);
        }
    }

    if (gpu_overlap) {
        gpuEventRecord(operator_event[0], operator_stream[0]);
        gpuStreamWaitEvent(caller_stream, operator_event[0], 0);
        gpuStreamWaitEvent(caller_stream, operator_event[1], 0);
    }
    gpuEventRecord(operator_event[2], caller_stream);
    operator_last_stream = caller_stream;
    operator_has_last = 1;
}

/*
 * Python interface for the GPU version of the relax algorithm
 * (similar to Operator_relax() for CPUs).
 *
 * arguments:
 *   relax_method -- relaxation method (int)
 *   func_gpu     -- pointer to device memory (GPUArray.gpudata)
 *   source_gpu   -- pointer to device memory (GPUArray.gpudata)
 *   nrelax       -- number of iterations (int)
 *   w            -- weight (float)
 *   stream       -- optional GPU stream pointer (defaults to 0)
 */
PyObject* Operator_relax_gpu(OperatorObject* self, PyObject* args)
{
    int relax_method;
    void *func_gpu;
    void *source_gpu;
    double w = 1.0;
    int nrelax;
    PyObject* stream_obj = Py_None;

    if (!PyArg_ParseTuple(args, "inni|dO", &relax_method, &func_gpu,
                          &source_gpu, &nrelax, &w, &stream_obj))
        return NULL;

    gpuStream_t caller_stream = 0;
    if (stream_obj != NULL && stream_obj != Py_None) {
        caller_stream = (gpuStream_t) PyLong_AsVoidPtr(stream_obj);
        if (PyErr_Occurred())
            return NULL;
    }

    double *fun = (double*) func_gpu;
    const double *src = (double*) source_gpu;

    _operator_relax_gpu(self, relax_method, fun, src, nrelax, w,
                        caller_stream);

    if (PyErr_Occurred())
        return NULL;
    else
        Py_RETURN_NONE;
}

/*
 * Run the FD algorithm (see apply_worker() in ../operators.c)
 * on the GPU.
 */
static void _operator_apply_gpu(OperatorObject *self,
                                const double *in, const double *vt,
                                double *out, int nin, int blocks, bool real,
                                const double_complex *ph,
                                gpuStream_t caller_stream)
{
    boundary_conditions* bc = self->bc;
    const int *size1 = bc->size1;
    ptrdiff_t ng = (ptrdiff_t)bc->ndouble * size1[0] * size1[1] * size1[2];

    MPI_Request recvreq[3][2];
    MPI_Request sendreq[3][2];

    operator_alloc_buffers(self, blocks);
    if (operator_has_last && operator_last_stream != caller_stream)
        gpuStreamWaitEvent(caller_stream, operator_event[2], 0);

    int boundary = 0;
    if (bc->sendproc[0][0] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_X0;
    if (bc->sendproc[0][1] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_X1;
    if (bc->sendproc[1][0] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Y0;
    if (bc->sendproc[1][1] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Y1;
    if (bc->sendproc[2][0] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Z0;
    if (bc->sendproc[2][1] != DO_NOTHING)
        boundary |= GPAW_BOUNDARY_Z1;

    int gpu_overlap = bmgs_fd_boundary_test(&self->stencil_gpu, boundary,
                                            bc->ndouble);
    size_t nsendrecvs = 0;
    for (int i=0; i < 3; i++) {
        for (int j=0; j < 2; j++) {
            nsendrecvs += (size_t)MAX(bc->nsend[i][j], bc->nrecv[i][j])
                        * blocks * sizeof(double);
        }
    }
    gpu_overlap &= (nsendrecvs > GPU_OVERLAP_SIZE);
    if  (gpu_overlap)
        gpuEventRecord(operator_event[1], caller_stream);

    for (int n=0; n < nin; n += blocks) {
        const double *in2 = in + (ptrdiff_t)n * ng;
        double *out2 = out + (ptrdiff_t)n * ng;
        int myblocks = MIN(blocks, nin - n);
        if (gpu_overlap) {
            gpuStreamWaitEvent(operator_stream[0], operator_event[1], 0);
            bc_unpack_paste_gpu(bc, in2, operator_buf_gpu, recvreq,
                                operator_stream[0], myblocks);
            gpuEventRecord(operator_event[0], operator_stream[0]);

            if (real) {
                if (vt != NULL) {
                    bmgs_fd_vt_gpu(&self->stencil_gpu, operator_buf_gpu, vt,
                                   out2, boundary | GPAW_BOUNDARY_SKIP,
                                   myblocks, operator_stream[0]);
                } else {
                    bmgs_fd_gpu(&self->stencil_gpu, operator_buf_gpu, out2,
                                boundary | GPAW_BOUNDARY_SKIP, myblocks,
                                operator_stream[0]);
                }
            } else {
                if (vt != NULL) {
                    bmgs_fd_vt_gpuz(
                        &self->stencil_gpu,
                        (const gpuDoubleComplex*) operator_buf_gpu,
                        vt, (gpuDoubleComplex*) out2,
                        boundary | GPAW_BOUNDARY_SKIP, myblocks,
                        operator_stream[0]);
                } else {
                    bmgs_fd_gpuz(
                        &self->stencil_gpu,
                        (const gpuDoubleComplex*) operator_buf_gpu,
                        (gpuDoubleComplex*) out2,
                        boundary | GPAW_BOUNDARY_SKIP, myblocks,
                        operator_stream[0]);
                }
            }
            gpuStreamWaitEvent(operator_stream[1], operator_event[0], 0);
            for (int i=0; i < 3; i++) {
                bc_unpack_gpu_async(bc, operator_buf_gpu, i,
                                    recvreq, sendreq[i], ph + 2 * i,
                                    operator_stream[1], myblocks);
            }
            if (real) {
                if (vt != NULL) {
                    bmgs_fd_vt_gpu(&self->stencil_gpu, operator_buf_gpu, vt,
                                   out2, boundary | GPAW_BOUNDARY_ONLY,
                                   myblocks, operator_stream[1]);
                } else {
                    bmgs_fd_gpu(&self->stencil_gpu, operator_buf_gpu, out2,
                                boundary | GPAW_BOUNDARY_ONLY, myblocks,
                                operator_stream[1]);
                }
            } else {
                if (vt != NULL) {
                    bmgs_fd_vt_gpuz(
                        &self->stencil_gpu,
                        (const gpuDoubleComplex*) operator_buf_gpu,
                        vt, (gpuDoubleComplex*) out2,
                        boundary | GPAW_BOUNDARY_ONLY, myblocks,
                        operator_stream[1]);
                } else {
                    bmgs_fd_gpuz(
                        &self->stencil_gpu,
                        (const gpuDoubleComplex*) operator_buf_gpu,
                        (gpuDoubleComplex*) out2,
                        boundary | GPAW_BOUNDARY_ONLY, myblocks,
                        operator_stream[1]);
                }
            }
            gpuEventRecord(operator_event[1], operator_stream[1]);
        } else {
            bc_unpack_paste_gpu(bc, in2, operator_buf_gpu, recvreq,
                                caller_stream, myblocks);
            for (int i=0; i < 3; i++) {
                bc_unpack_gpu(bc, operator_buf_gpu, i,
                              recvreq, sendreq[i], ph + 2 * i,
                              caller_stream, myblocks);
            }
            if (real) {
                if (vt != NULL) {
                    bmgs_fd_vt_gpu(&self->stencil_gpu, operator_buf_gpu, vt,
                                   out2, GPAW_BOUNDARY_NORMAL, myblocks,
                                   caller_stream);
                } else {
                    bmgs_fd_gpu(&self->stencil_gpu, operator_buf_gpu, out2,
                                GPAW_BOUNDARY_NORMAL, myblocks, caller_stream);
                }
            } else {
                if (vt != NULL) {
                    bmgs_fd_vt_gpuz(
                        &self->stencil_gpu,
                        (const gpuDoubleComplex*) (operator_buf_gpu),
                        vt, (gpuDoubleComplex*) out2,
                        GPAW_BOUNDARY_NORMAL, myblocks, caller_stream);
                } else {
                    bmgs_fd_gpuz(
                        &self->stencil_gpu,
                        (const gpuDoubleComplex*) (operator_buf_gpu),
                        (gpuDoubleComplex*) out2,
                        GPAW_BOUNDARY_NORMAL, myblocks, caller_stream);
                }
            }
        }
    }

    if (gpu_overlap) {
        gpuEventRecord(operator_event[0], operator_stream[0]);
        gpuStreamWaitEvent(caller_stream, operator_event[0], 0);
        gpuStreamWaitEvent(caller_stream, operator_event[1], 0);
    }
    gpuEventRecord(operator_event[2], caller_stream);
    operator_last_stream = caller_stream;
    operator_has_last = 1;
}

/*
 * Python interface for the GPU version of the FD algorithm
 * (similar to Operator_apply() for CPUs).
 *
 * arguments:
 *   input_gpu  -- pointer to device memory (GPUArray.gpudata)
 *   output_gpu -- pointer to device memory (GPUArray.gpudata)
 *   shape      -- shape of the array (tuple)
 *   type       -- datatype of array elements
 *   phases     -- phase (complex) (ignored if type is NPY_DOUBLE)
 *   vt_gpu     -- optional device pointer to real double local potential
 *   stream     -- optional GPU stream pointer (defaults to 0 / legacy stream)
 */
PyObject * Operator_apply_gpu(OperatorObject* self, PyObject* args)
{
    PyObject* phases_obj = Py_None;
    PyObject* vt_obj = Py_None;
    PyObject* stream_obj = Py_None;
    void *input_gpu;
    void *output_gpu;
    PyObject *shape;
    PyArray_Descr *type;

    if (!PyArg_ParseTuple(args, "nnOO|OOO", &input_gpu, &output_gpu, &shape,
                          &type, &phases_obj, &vt_obj, &stream_obj))
        return NULL;

    boundary_conditions* bc = self->bc;
    const int expected_type = (bc->ndouble == 1) ? NPY_DOUBLE : NPY_CDOUBLE;

    if (!PyArray_DescrCheck((PyObject*)type)) {
        PyErr_SetString(PyExc_TypeError, "type must be a numpy dtype.");
        return NULL;
    }
    if (type->type_num != expected_type) {
        PyErr_SetString(PyExc_ValueError,
                        "input/output dtype does not match operator precision.");
        return NULL;
    }

    if (!PyTuple_Check(shape)) {
        PyErr_SetString(PyExc_TypeError, "shape must be a tuple.");
        return NULL;
    }
    Py_ssize_t ndim = PyTuple_Size(shape);
    if (ndim != 3 && ndim != 4) {
        PyErr_SetString(PyExc_ValueError,
                        "shape must be a 3D or 4D tuple.");
        return NULL;
    }
    Py_ssize_t g_off = ndim - 3;
    for (int d = 0; d < 3; d++) {
        Py_ssize_t dim = PyLong_AsSsize_t(PyTuple_GetItem(shape, g_off + d));
        if (PyErr_Occurred())
            return NULL;
        if (dim != bc->size1[d]) {
            PyErr_SetString(
                PyExc_ValueError,
                "input/output grid shape does not match operator grid.");
            return NULL;
        }
    }
    int nin = 1;
    if (ndim == 4) {
        Py_ssize_t dim0 = PyLong_AsSsize_t(PyTuple_GetItem(shape, 0));
        if (PyErr_Occurred())
            return NULL;
        if (dim0 < 0) {
            PyErr_SetString(PyExc_ValueError, "negative band count in shape.");
            return NULL;
        }
        nin = (int)dim0;
    }

    const double *in = (double*) input_gpu;
    double *out = (double*) output_gpu;

    bool real = (bc->ndouble == 1);

    const double_complex *ph;
    if (real)
        ph = 0;
    else {
        if (!phases_obj || phases_obj == Py_None ||
            !PyArray_Check(phases_obj)) {
            PyErr_SetString(
                PyExc_ValueError,
                "phases must be a contiguous complex128 array of size >= 6.");
            return NULL;
        }
        PyArrayObject* phases = (PyArrayObject*)phases_obj;
        if (PyArray_TYPE(phases) != NPY_CDOUBLE ||
            !PyArray_ISCARRAY_RO(phases) ||
            PyArray_SIZE(phases) < 6) {
            PyErr_SetString(
                PyExc_ValueError,
                "phases must be a contiguous complex128 array of size >= 6.");
            return NULL;
        }
        ph = COMPLEXP(phases);
    }

    const double *vt = NULL;
    if (vt_obj != NULL && vt_obj != Py_None) {
        vt = (const double*) PyLong_AsVoidPtr(vt_obj);
        if (PyErr_Occurred())
            return NULL;
    }

    gpuStream_t caller_stream = 0;
    if (stream_obj != NULL && stream_obj != Py_None) {
        caller_stream = (gpuStream_t) PyLong_AsVoidPtr(stream_obj);
        if (PyErr_Occurred())
            return NULL;
    }

    if (nin == 0)
        Py_RETURN_NONE;

    int mpi_size = 1;
    if ((bc->maxsend || bc->maxrecv) && bc->comm != MPI_COMM_NULL) {
        MPI_Comm_size(bc->comm, &mpi_size);
    }
    int blocks = MAX(1, MIN(nin, MIN((GPU_BLOCKS_MIN) * mpi_size,
                                     (GPU_BLOCKS_MAX) / bc->ndouble)));

    _operator_apply_gpu(self, in, vt, out, nin, blocks, real, ph,
                        caller_stream);

    if (PyErr_Occurred())
        return NULL;
    else
        Py_RETURN_NONE;
}
