#include "python_utils.h" // include first just to be on safe side, in case something else includes it later
#include "extensions.h"
#include "bc.h"
#include "bmgs.h"
#include "gpu.h"
#include <mpi.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <time.h>

#define BC_NSLOTS (2)

static int bc_init_count = 0;

static gpuStream_t bc_recv_stream;
static int bc_streams = 0;
static int bc_slot_events_init = 0;
static gpuEvent_t bc_sendcpy_event[3][2];
static gpuEvent_t bc_recv_event[3][2];
static gpuEvent_t bc_paste_ready_event[BC_NSLOTS];
static gpuEvent_t bc_recv_async_done_event[BC_NSLOTS];
static gpuEvent_t bc_recv_sync_done_event[BC_NSLOTS];
static gpuStream_t bc_paste_stream[BC_NSLOTS] = {0, 0};
static int bc_recv_async_in_use[BC_NSLOTS] = {0, 0};
static int bc_recv_sync_in_use[BC_NSLOTS] = {0, 0};
static int bc_sync_waited_paste[BC_NSLOTS] = {0, 0};
static int bc_cur_slot = 0;

static int bc_recv_done[3][2];

static double *bc_rbuff[BC_NSLOTS][3][2];
static double *bc_sbuff[BC_NSLOTS][3][2];
static double *bc_rbuffs[BC_NSLOTS] = {NULL, NULL};
static double *bc_sbuffs[BC_NSLOTS] = {NULL, NULL};
static double *bc_rbuff_gpu[BC_NSLOTS][3][2];
static double *bc_sbuff_gpu[BC_NSLOTS][3][2];
static double *bc_rbuffs_gpu[BC_NSLOTS] = {NULL, NULL};
static double *bc_sbuffs_gpu[BC_NSLOTS] = {NULL, NULL};
static size_t bc_rbuffs_size = 0;
static size_t bc_sbuffs_size = 0;
static size_t bc_rbuffs_max = 0;
static size_t bc_sbuffs_max = 0;

#ifdef NDEBUG
#  define check_mpi(s) (s)
#else
#  define check_mpi(s) (assert((s) == MPI_SUCCESS))
#endif

static inline void _sync_slot(int s)
{
    if (bc_recv_async_in_use[s]) {
        gpuEventSynchronize(bc_recv_async_done_event[s]);
        bc_recv_async_in_use[s] = 0;
    }
    if (bc_recv_sync_in_use[s]) {
        gpuEventSynchronize(bc_recv_sync_done_event[s]);
        bc_recv_sync_in_use[s] = 0;
    }
}

static inline void _sync_all_slots()
{
    for (int s = 0; s < BC_NSLOTS; s++) {
        _sync_slot(s);
    }
}

void bc_init_gpu(boundary_conditions* bc)
{
    size_t nsends = 0;
    size_t nrecvs = 0;

    for (int i = 0; i < 3; i++) {
        for (int d = 0; d < 2; d++) {
            nsends += NEXTPITCHDIV((size_t)bc->nsend[i][d]);
            nrecvs += NEXTPITCHDIV((size_t)bc->nrecv[i][d]);
        }
    }
    bc_sbuffs_max = MAX(nsends, bc_sbuffs_max);
    bc_rbuffs_max = MAX(nrecvs, bc_rbuffs_max);

    bc_init_count++;
}

void bc_init_buffers_gpu()
{
    for (int s = 0; s < BC_NSLOTS; s++) {
#ifndef GPAW_GPU_AWARE_MPI
        bc_rbuffs[s] = NULL;
        bc_sbuffs[s] = NULL;
#endif
        bc_rbuffs_gpu[s] = NULL;
        bc_sbuffs_gpu[s] = NULL;
        bc_paste_stream[s] = 0;
        bc_recv_async_in_use[s] = 0;
        bc_recv_sync_in_use[s] = 0;
        bc_sync_waited_paste[s] = 0;
    }
#ifndef GPAW_GPU_AWARE_MPI
    bc_streams = 0;
#endif
    bc_slot_events_init = 0;
    bc_cur_slot = 0;
    bc_rbuffs_size = 0;
    bc_sbuffs_size = 0;
    bc_rbuffs_max = 0;
    bc_sbuffs_max = 0;
    bc_init_count = 0;
}

static inline void _reallocate_buffer_host(double **buffer, const size_t size)
{
    gpuFreeHost(*buffer);
    gpuCheckLastError();
    *buffer = NULL;
    if (size > 0) {
        gpuHostAlloc(buffer, sizeof(double) * size);
    }
}

static inline void _reallocate_buffer_device(double **buffer, const size_t size)
{
    gpuFree(*buffer);
    gpuCheckLastError();
    *buffer = NULL;
    if (size > 0) {
        gpuMalloc(buffer, sizeof(double) * size);
    }
}

static inline void _create_stream_events()
{
    if (!bc_slot_events_init) {
        for (int s = 0; s < BC_NSLOTS; s++) {
            gpuEventCreateWithFlags(&bc_paste_ready_event[s],
                                    gpuEventDefault | gpuEventDisableTiming);
            gpuEventCreateWithFlags(&bc_recv_sync_done_event[s],
                                    gpuEventDefault | gpuEventDisableTiming);
            bc_paste_stream[s] = 0;
            bc_recv_async_in_use[s] = 0;
            bc_recv_sync_in_use[s] = 0;
        }
        bc_slot_events_init = 1;
    }
#ifndef GPAW_GPU_AWARE_MPI
    if (!bc_streams) {
        gpuStreamCreate(&bc_recv_stream);
        bc_streams = 1;
        for (int d = 0; d < 3; d++) {
            for (int i = 0; i < 2; i++) {
                gpuEventCreateWithFlags(
                    &bc_sendcpy_event[d][i],
                    gpuEventDefault | gpuEventDisableTiming);
                gpuEventCreateWithFlags(
                    &bc_recv_event[d][i],
                    gpuEventDefault | gpuEventDisableTiming);
            }
        }
        for (int s = 0; s < BC_NSLOTS; s++) {
            gpuEventCreateWithFlags(
                &bc_recv_async_done_event[s],
                gpuEventDefault | gpuEventDisableTiming);
        }
    }
#endif
}

static void _allocate_buffers(const boundary_conditions* bc, int blocks)
{
    size_t nsends = 0;
    size_t nrecvs = 0;
    const size_t nblocks = (blocks > 0) ? (size_t)blocks : 0;

    for (int i = 0; i < 3; i++) {
        for (int d = 0; d < 2; d++) {
            nsends += NEXTPITCHDIV((size_t)bc->nsend[i][d] * nblocks);
            nrecvs += NEXTPITCHDIV((size_t)bc->nrecv[i][d] * nblocks);
        }
    }

    _create_stream_events();

    bc_sbuffs_max = MAX(nsends, bc_sbuffs_max);
    if (bc_sbuffs_max > bc_sbuffs_size) {
        _sync_all_slots();
        for (int s = 0; s < BC_NSLOTS; s++) {
#ifndef GPAW_GPU_AWARE_MPI
            _reallocate_buffer_host(&bc_sbuffs[s], bc_sbuffs_max);
#endif
            _reallocate_buffer_device(&bc_sbuffs_gpu[s], bc_sbuffs_max);
        }
        bc_sbuffs_size = bc_sbuffs_max;
    }

    bc_rbuffs_max = MAX(nrecvs, bc_rbuffs_max);
    if (bc_rbuffs_max > bc_rbuffs_size) {
        _sync_all_slots();
        for (int s = 0; s < BC_NSLOTS; s++) {
#ifndef GPAW_GPU_AWARE_MPI
            _reallocate_buffer_host(&bc_rbuffs[s], bc_rbuffs_max);
#endif
            _reallocate_buffer_device(&bc_rbuffs_gpu[s], bc_rbuffs_max);
        }
        bc_rbuffs_size = bc_rbuffs_max;
    }
}

void bc_dealloc_gpu(int force)
{
    if (force)
        bc_init_count = 1;

    if (bc_init_count == 1) {
        _sync_all_slots();
#ifndef GPAW_GPU_AWARE_MPI
        if (bc_streams) {
            gpuStreamSynchronize(bc_recv_stream);
            gpuStreamDestroy(bc_recv_stream);
            for (int d = 0; d < 3; d++) {
                for (int i = 0; i < 2; i++) {
                    gpuEventDestroy(bc_sendcpy_event[d][i]);
                    gpuEventDestroy(bc_recv_event[d][i]);
                }
            }
            for (int s = 0; s < BC_NSLOTS; s++) {
                gpuEventDestroy(bc_recv_async_done_event[s]);
            }
        }
        for (int s = 0; s < BC_NSLOTS; s++) {
            gpuFreeHost(bc_sbuffs[s]);
            gpuFreeHost(bc_rbuffs[s]);
        }
#endif
        if (bc_slot_events_init) {
            for (int s = 0; s < BC_NSLOTS; s++) {
                gpuEventDestroy(bc_paste_ready_event[s]);
                gpuEventDestroy(bc_recv_sync_done_event[s]);
            }
        }
        for (int s = 0; s < BC_NSLOTS; s++) {
            gpuFree(bc_sbuffs_gpu[s]);
            gpuFree(bc_rbuffs_gpu[s]);
        }
        bc_init_buffers_gpu();
        return;
    }
    if (bc_init_count > 0)
        bc_init_count--;
}

static inline void _check_msg_size(boundary_conditions* bc, int nin)
{
    const size_t nblocks = (nin > 0) ? (size_t)nin : 0;

    for (int i = 0; i < 3; i++) {
        size_t maxrecv = (size_t)MAX(bc->nrecv[i][0], bc->nrecv[i][1])
            * nblocks * sizeof(double);
        size_t maxsend = (size_t)MAX(bc->nsend[i][0], bc->nsend[i][1])
            * nblocks * sizeof(double);

        bc->gpu_rjoin[i] = 0;
        if (bc->recvproc[i][0] >= 0 && bc->recvproc[i][1] >= 0) {
            if (maxrecv < (size_t)GPU_RJOIN_SIZE)
                bc->gpu_rjoin[i] = 1;
            else if ((maxrecv < (size_t)GPU_RJOIN_SAME_SIZE) &&
                     (bc->recvproc[i][0] == bc->recvproc[i][1]))
                bc->gpu_rjoin[i] = 1;
        }
        bc->gpu_sjoin[i] = 0;
        if (bc->sendproc[i][0] >= 0 && bc->sendproc[i][1] >= 0) {
            if (maxsend < (size_t)GPU_SJOIN_SIZE)
                bc->gpu_sjoin[i] = 1;
            else if ((maxsend < (size_t)GPU_SJOIN_SAME_SIZE) &&
                     (bc->sendproc[i][0] == bc->sendproc[i][1]))
                bc->gpu_sjoin[i] = 1;
        }

        if (MAX(maxsend, maxrecv) < (size_t)GPU_ASYNC_SIZE)
            bc->gpu_async[i] = 0;
        else
            bc->gpu_async[i] = 1;
    }
}

static inline void _prepare_buffers_host(boundary_conditions* bc, int nin,
                                         int slot)
{
    size_t recvp = 0;
    size_t sendp = 0;
    const size_t nblocks = (nin > 0) ? (size_t)nin : 0;
    for (int i = 0; i < 3; i++) {
        size_t ns0 = (size_t)bc->nsend[i][0] * nblocks;
        size_t ns1 = (size_t)bc->nsend[i][1] * nblocks;
        bc_sbuff[slot][i][0] = bc_sbuffs[slot] + sendp;
        if (!bc->gpu_async[i] || bc->gpu_sjoin[i]) {
            bc_sbuff[slot][i][1] = bc_sbuffs[slot] + sendp + ns0;
            sendp += NEXTPITCHDIV(ns0 + ns1);
        } else {
            sendp += NEXTPITCHDIV(ns0);
            bc_sbuff[slot][i][1] = bc_sbuffs[slot] + sendp;
            sendp += NEXTPITCHDIV(ns1);
        }

        size_t nr0 = (size_t)bc->nrecv[i][0] * nblocks;
        size_t nr1 = (size_t)bc->nrecv[i][1] * nblocks;
        bc_rbuff[slot][i][0] = bc_rbuffs[slot] + recvp;
        if (!bc->gpu_async[i] || bc->gpu_rjoin[i]) {
            bc_rbuff[slot][i][1] = bc_rbuffs[slot] + recvp + nr0;
            recvp += NEXTPITCHDIV(nr0 + nr1);
        } else {
            recvp += NEXTPITCHDIV(nr0);
            bc_rbuff[slot][i][1] = bc_rbuffs[slot] + recvp;
            recvp += NEXTPITCHDIV(nr1);
        }
    }
}

static inline void _prepare_buffers_gpu(boundary_conditions* bc, int nin,
                                        int slot)
{
    size_t recvp = 0;
    size_t sendp = 0;
    const size_t nblocks = (nin > 0) ? (size_t)nin : 0;
    for (int i = 0; i < 3; i++) {
        size_t ns0 = (size_t)bc->nsend[i][0] * nblocks;
        size_t ns1 = (size_t)bc->nsend[i][1] * nblocks;
        bc_sbuff_gpu[slot][i][0] = bc_sbuffs_gpu[slot] + sendp;
        if (!bc->gpu_async[i] || bc->gpu_sjoin[i]) {
            bc_sbuff_gpu[slot][i][1] = bc_sbuffs_gpu[slot] + sendp + ns0;
            sendp += NEXTPITCHDIV(ns0 + ns1);
        } else {
            sendp += NEXTPITCHDIV(ns0);
            bc_sbuff_gpu[slot][i][1] = bc_sbuffs_gpu[slot] + sendp;
            sendp += NEXTPITCHDIV(ns1);
        }

        size_t nr0 = (size_t)bc->nrecv[i][0] * nblocks;
        size_t nr1 = (size_t)bc->nrecv[i][1] * nblocks;
        bc_rbuff_gpu[slot][i][0] = bc_rbuffs_gpu[slot] + recvp;
        if (!bc->gpu_async[i] || bc->gpu_rjoin[i]) {
            bc_rbuff_gpu[slot][i][1] = bc_rbuffs_gpu[slot] + recvp + nr0;
            recvp += NEXTPITCHDIV(nr0 + nr1);
        } else {
            recvp += NEXTPITCHDIV(nr0);
            bc_rbuff_gpu[slot][i][1] = bc_rbuffs_gpu[slot] + recvp;
            recvp += NEXTPITCHDIV(nr1);
        }
    }
}

void bc_unpack_paste_gpu(boundary_conditions* bc,
        const double* aa1, double* aa2,
        MPI_Request recvreq[3][2],
        gpuStream_t kernel_stream, int nin)
{
    bool real = (bc->ndouble == 1);

    _allocate_buffers(bc, nin);

    // Ping-pong to the next buffer slot and wait for any in-flight GPU DMA or
    // paste consuming this slot before host MPI_Irecv writes into it.
    bc_cur_slot = (bc_cur_slot + 1) % BC_NSLOTS;
    const int s = bc_cur_slot;
    _sync_slot(s);

    // Copy data from a1 to central part of a2 and zero boundaries:
    if (real)
        bmgs_paste_zero_gpu(aa1, bc->size1, aa2,
                bc->size2, bc->sendstart[0][0], nin, kernel_stream);
    else
        bmgs_paste_zero_gpuz((const gpuDoubleComplex*)(aa1),
                bc->size1, (gpuDoubleComplex*) aa2,
                bc->size2, bc->sendstart[0][0], nin,
                kernel_stream);

    // Ensure subsequent halo pastes on bc_recv_stream (or another stream) wait
    // for bmgs_paste_zero_gpu to finish zeroing aa2 before writing halo faces.
    gpuEventRecord(bc_paste_ready_event[s], kernel_stream);
    bc_paste_stream[s] = kernel_stream;
    bc_sync_waited_paste[s] = 0;
#ifndef GPAW_GPU_AWARE_MPI
    gpuStreamWaitEvent(bc_recv_stream, bc_paste_ready_event[s], 0);
    _check_msg_size(bc, nin);
    _prepare_buffers_host(bc, nin, s);
#else
    for (int i = 0; i < 3; i++) {
        bc->gpu_rjoin[i] = 0;
        bc->gpu_sjoin[i] = 0;
        bc->gpu_async[i] = 0;
    }
#endif
    _prepare_buffers_gpu(bc, nin, s);

    for (int i = 0; i < 3; i++) {
        for (int d = 0; d < 2; d++) {
            int p = bc->recvproc[i][d];
            if (p >= 0) {
#ifndef GPAW_GPU_AWARE_MPI
                MPI_Irecv(bc_rbuff[s][i][d], (int)(bc->nrecv[i][d] * nin),
                        MPI_DOUBLE, p, d + 1000 * i, bc->comm, &recvreq[i][d]);
#else
                MPI_Irecv(bc_rbuff_gpu[s][i][d], (int)(bc->nrecv[i][d] * nin),
                        MPI_DOUBLE, p, d + 1000 * i, bc->comm, &recvreq[i][d]);
#endif
                bc_recv_done[i][d] = 0;
            } else {
                bc_recv_done[i][d] = 1;
            }
        }
    }
}

void bc_unpack_gpu_sync(const boundary_conditions* bc,
        double* aa2, int i,
        MPI_Request recvreq[3][2],
        MPI_Request sendreq[2],
        const double_complex phases[2],
        gpuStream_t kernel_stream, int nin)
{
    bool real = (bc->ndouble == 1);
    const int s = bc_cur_slot;
#ifndef GPAW_GPU_AWARE_MPI
    const size_t nblocks = (nin > 0) ? (size_t)nin : 0;
#endif
    _allocate_buffers(bc, nin);

    if (kernel_stream != bc_paste_stream[s] && !bc_sync_waited_paste[s]) {
        gpuStreamWaitEvent(kernel_stream, bc_paste_ready_event[s], 0);
        bc_sync_waited_paste[s] = 1;
    }

#ifdef PARALLEL
    for (int d = 0; d < 2; d++) {
        if (bc->sendproc[i][d] >= 0) {
            const int* start = bc->sendstart[i][d];
            const int* size = bc->sendsize[i][d];
            if (real)
                bmgs_cut_gpu(aa2, bc->size2, start,
                             bc_sbuff_gpu[s][i][d],
                             size, nin, kernel_stream);
            else {
                gpuDoubleComplex phase = {creal(phases[d]), cimag(phases[d])};
                bmgs_cut_gpuz((gpuDoubleComplex*)(aa2), bc->size2, start,
                              (gpuDoubleComplex*)(bc_sbuff_gpu[s][i][d]),
                              size, phase, nin, kernel_stream);
            }
        }
    }

    if (bc->sendproc[i][0] >= 0 || bc->sendproc[i][1] >= 0) {
#ifndef GPAW_GPU_AWARE_MPI
        if (!bc->gpu_async[i] || bc->gpu_sjoin[i]) {
            size_t nsend_tot =
                ((size_t)bc->nsend[i][0] + (size_t)bc->nsend[i][1]) * nblocks;
            if (nsend_tot > 0) {
                gpuMemcpyAsync(bc_sbuff[s][i][0], bc_sbuff_gpu[s][i][0],
                               sizeof(double) * nsend_tot,
                               gpuMemcpyDeviceToHost, kernel_stream);
            }
        } else {
            for (int d = 0; d < 2; d++) {
                if (bc->sendproc[i][d] >= 0) {
                    size_t nsend_d = (size_t)bc->nsend[i][d] * nblocks;
                    if (nsend_d > 0) {
                        gpuMemcpyAsync(bc_sbuff[s][i][d],
                                       bc_sbuff_gpu[s][i][d],
                                       sizeof(double) * nsend_d,
                                       gpuMemcpyDeviceToHost, kernel_stream);
                    }
                }
            }
        }
#endif
        gpuStreamSynchronize(kernel_stream);
    }

    // Start sending:
    for (int d = 0; d < 2; d++) {
        sendreq[d] = MPI_REQUEST_NULL;
        int p = bc->sendproc[i][d];
        if (p >= 0) {
#ifndef GPAW_GPU_AWARE_MPI
            check_mpi(MPI_Isend(bc_sbuff[s][i][d], (int)(bc->nsend[i][d] * nin),
                                MPI_DOUBLE, p, 1 - d + 1000 * i, bc->comm,
                                &sendreq[d]));
#else
            check_mpi(MPI_Isend(bc_sbuff_gpu[s][i][d],
                                (int)(bc->nsend[i][d] * nin),
                                MPI_DOUBLE, p, 1 - d + 1000 * i, bc->comm,
                                &sendreq[d]));
#endif
        }
    }
#endif

    // Copy data for periodic boundary conditions:
    for (int d = 0; d < 2; d++) {
        if (bc->sendproc[i][d] == COPY_DATA) {
            if (real) {
                bmgs_translate_gpu(aa2, bc->size2, bc->sendsize[i][d],
                        bc->sendstart[i][d], bc->recvstart[i][1 - d],
                        nin, kernel_stream);
            } else {
                gpuDoubleComplex phase = {creal(phases[d]), cimag(phases[d])};
                bmgs_translate_gpuz((gpuDoubleComplex*)(aa2),
                        bc->size2, bc->sendsize[i][d],
                        bc->sendstart[i][d], bc->recvstart[i][1 - d],
                        phase, nin, kernel_stream);
            }
        }
    }

#ifdef PARALLEL
    for (int d = 0; d < 2; d++) {
        if (!bc_recv_done[i][d]) {
            check_mpi(MPI_Wait(&recvreq[i][d], MPI_STATUS_IGNORE));
        }
    }
    if (!bc_recv_done[i][0] || !bc_recv_done[i][1]) {
#ifndef GPAW_GPU_AWARE_MPI
        if (!bc->gpu_async[i] || bc->gpu_rjoin[i]) {
            size_t nrecv_tot =
                ((size_t)bc->nrecv[i][0] + (size_t)bc->nrecv[i][1]) * nblocks;
            if (nrecv_tot > 0) {
                gpuMemcpyAsync(bc_rbuff_gpu[s][i][0], bc_rbuff[s][i][0],
                               sizeof(double) * nrecv_tot,
                               gpuMemcpyHostToDevice, kernel_stream);
            }
        } else {
            for (int d = 0; d < 2; d++) {
                if (!bc_recv_done[i][d]) {
                    size_t nrecv_d = (size_t)bc->nrecv[i][d] * nblocks;
                    if (nrecv_d > 0) {
                        gpuMemcpyAsync(bc_rbuff_gpu[s][i][d],
                                       bc_rbuff[s][i][d],
                                       sizeof(double) * nrecv_d,
                                       gpuMemcpyHostToDevice, kernel_stream);
                    }
                }
            }
        }
#endif
        bc_recv_done[i][0] = 1;
        bc_recv_done[i][1] = 1;
    }
    bool pasted = false;
    for (int d = 0; d < 2; d++) {
        if (bc->recvproc[i][d] >= 0) {
            if (real)
                bmgs_paste_gpu(bc_rbuff_gpu[s][i][d], bc->recvsize[i][d],
                        aa2, bc->size2, bc->recvstart[i][d], nin,
                        kernel_stream);
            else
                bmgs_paste_gpuz(
                        (const gpuDoubleComplex*)(bc_rbuff_gpu[s][i][d]),
                        bc->recvsize[i][d],
                        (gpuDoubleComplex*)(aa2),
                        bc->size2, bc->recvstart[i][d], nin,
                        kernel_stream);
            pasted = true;
        }
    }
    if (pasted) {
        gpuEventRecord(bc_recv_sync_done_event[s], kernel_stream);
        bc_recv_sync_in_use[s] = 1;
    }
    // This does not work on the ibm with gcc!  We do a blocking send instead.
    for (int d = 0; d < 2; d++)
        if (bc->sendproc[i][d] >= 0)
            check_mpi(MPI_Wait(&sendreq[d], MPI_STATUS_IGNORE));
#endif
}

#ifndef GPAW_GPU_AWARE_MPI
static inline void _bc_unpack_gpu_async(const boundary_conditions* bc,
        double* aa2, int i,
        MPI_Request recvreq[3][2],
        MPI_Request sendreq[2],
        const double_complex phases[2],
        gpuStream_t kernel_stream,
        int nin)
{
    bool real = (bc->ndouble == 1);
    const int s = bc_cur_slot;
#ifndef GPAW_GPU_AWARE_MPI
    const size_t nblocks = (nin > 0) ? (size_t)nin : 0;
#endif
    _allocate_buffers(bc, nin);

    if (kernel_stream != bc_paste_stream[s] && !bc_sync_waited_paste[s]) {
        gpuStreamWaitEvent(kernel_stream, bc_paste_ready_event[s], 0);
        bc_sync_waited_paste[s] = 1;
    }

#ifdef PARALLEL
    // Prepare send-buffers
    int send_done[2] = {0, 0};

    if (bc->sendproc[i][0] >= 0 || bc->sendproc[i][1] >= 0) {
        for (int d = 0; d < 2; d++) {
            sendreq[d] = MPI_REQUEST_NULL;
            if (bc->sendproc[i][d] >= 0) {
                const int* start = bc->sendstart[i][d];
                const int* size = bc->sendsize[i][d];
                if (real)
                    bmgs_cut_gpu(aa2, bc->size2, start,
                                 bc_sbuff_gpu[s][i][d],
                                 size, nin, kernel_stream);
                else {
                    gpuDoubleComplex phase = {creal(phases[d]),
                                             cimag(phases[d])};
                    bmgs_cut_gpuz((gpuDoubleComplex*)(aa2), bc->size2, start,
                                  (gpuDoubleComplex*)(bc_sbuff_gpu[s][i][d]),
                                  size, phase, nin, kernel_stream);
                }
                if (!bc->gpu_sjoin[i]) {
                    gpuMemcpyAsync(bc_sbuff[s][i][d],
                                   bc_sbuff_gpu[s][i][d],
                                   sizeof(double) * (size_t)bc->nsend[i][d]
                                       * nblocks,
                                   gpuMemcpyDeviceToHost,
                                   kernel_stream);
                    gpuEventRecord(bc_sendcpy_event[i][d], kernel_stream);
                }
            }
        }
        if (bc->gpu_sjoin[i]) {
            gpuMemcpyAsync(bc_sbuff[s][i][0],
                           bc_sbuff_gpu[s][i][0],
                           sizeof(double)
                               * ((size_t)bc->nsend[i][0]
                                  + (size_t)bc->nsend[i][1])
                               * nblocks,
                           gpuMemcpyDeviceToHost,
                           kernel_stream);
            gpuEventRecord(bc_sendcpy_event[i][0], kernel_stream);
        }
    }
    for (int d = 0; d < 2; d++)
        if (!(bc->sendproc[i][d] >= 0))
            send_done[d] = 1;

    int dd = 0;
    if (send_done[dd])
        dd = 1;

    int loopc = MIN(2, 3 - i);

    int ddd[2] = {0, 0};
    for (int ii = 0; ii < loopc; ii++) {
        ddd[ii] = 1;
        if (bc_recv_done[ii + i][ddd[ii]])
            ddd[ii] = 1 - ddd[ii];
    }

    do {
        if (!send_done[dd] &&
                gpuEventQuery(bc_sendcpy_event[i][dd]) == gpuSuccess) {
            MPI_Isend(bc_sbuff[s][i][dd],
                    (int)(bc->nsend[i][dd] * nin), MPI_DOUBLE,
                    bc->sendproc[i][dd],
                    1 - dd + 1000 * i, bc->comm,
                    &sendreq[dd]);
            send_done[dd] = 1;
            dd = 1;
            if (bc->gpu_sjoin[i]) {
                MPI_Isend(bc_sbuff[s][i][dd],
                        (int)(bc->nsend[i][dd] * nin), MPI_DOUBLE,
                        bc->sendproc[i][dd],
                        1 - dd + 1000 * i, bc->comm,
                        &sendreq[dd]);
                send_done[dd] = 1;
            }
            loopc = 1;
        }
        for (int i2 = 0; i2 < loopc; i2++) {
            int i3 = i2 + i;
            if (i == 0 && i2 == 1 &&
                    bc_recv_done[i3][0] && bc_recv_done[i3][1]) {
                i3 = 2;
            }
            if (!bc->gpu_async[i3])
                continue;

            if (i2 == 0 && bc->gpu_rjoin[i3] &&
                    !bc_recv_done[i3][0] && !bc_recv_done[i3][1]) {
                int status;
                MPI_Testall(2, recvreq[i3], &status, MPI_STATUSES_IGNORE);
                if (status) {
                    gpuMemcpyAsync(bc_rbuff_gpu[s][i3][0], bc_rbuff[s][i3][0],
                                   sizeof(double)
                                       * ((size_t)bc->nrecv[i3][0]
                                          + (size_t)bc->nrecv[i3][1])
                                       * nblocks,
                                   gpuMemcpyHostToDevice,
                                   bc_recv_stream);
                    for (int d = 0; d < 2; d++) {
                        if (!bc_recv_done[i3][d]) {
                            if (real)
                                bmgs_paste_gpu(bc_rbuff_gpu[s][i3][d],
                                        bc->recvsize[i3][d], aa2, bc->size2,
                                        bc->recvstart[i3][d], nin,
                                        bc_recv_stream);
                            else
                                bmgs_paste_gpuz(
                                        (const gpuDoubleComplex*)(bc_rbuff_gpu[s][i3][d]),
                                        bc->recvsize[i3][d],
                                        (gpuDoubleComplex*)(aa2),
                                        bc->size2, bc->recvstart[i3][d], nin,
                                        bc_recv_stream);
                            gpuEventRecord(bc_recv_event[i3][d],
                                    bc_recv_stream);
                            bc_recv_done[i3][d] = 1;
                        }
                    }
                    gpuEventRecord(bc_recv_async_done_event[s],
                                   bc_recv_stream);
                    bc_recv_async_in_use[s] = 1;
                }
            } else if (!bc_recv_done[i3][ddd[i2]]) {
                int status;
                MPI_Test(&recvreq[i3][ddd[i2]], &status, MPI_STATUS_IGNORE);
                if (status) {
                    gpuMemcpyAsync(bc_rbuff_gpu[s][i3][ddd[i2]],
                                   bc_rbuff[s][i3][ddd[i2]],
                                   sizeof(double)
                                       * (size_t)bc->nrecv[i3][ddd[i2]]
                                       * nblocks,
                                   gpuMemcpyHostToDevice,
                                   bc_recv_stream);
                    if (real)
                        bmgs_paste_gpu(bc_rbuff_gpu[s][i3][ddd[i2]],
                                bc->recvsize[i3][ddd[i2]],
                                aa2, bc->size2, bc->recvstart[i3][ddd[i2]],
                                nin, bc_recv_stream);
                    else
                        bmgs_paste_gpuz(
                                (const gpuDoubleComplex*)(bc_rbuff_gpu[s][i3][ddd[i2]]),
                                bc->recvsize[i3][ddd[i2]],
                                (gpuDoubleComplex*)(aa2),
                                bc->size2, bc->recvstart[i3][ddd[i2]], nin,
                                bc_recv_stream);
                    gpuEventRecord(bc_recv_event[i3][ddd[i2]], bc_recv_stream);
                    gpuEventRecord(bc_recv_async_done_event[s],
                                   bc_recv_stream);
                    bc_recv_async_in_use[s] = 1;
                    bc_recv_done[i3][ddd[i2]] = 1;
                }
            }
            if (!bc_recv_done[i3][1 - ddd[i2]])
                ddd[i2] = 1 - ddd[i2];
        }
    } while (!bc_recv_done[i][0] || !bc_recv_done[i][1]
            || !send_done[0] || !send_done[1]);
#endif

    // Copy data for periodic boundary conditions:
    for (int d = 0; d < 2; d++) {
        if (bc->sendproc[i][d] == COPY_DATA) {
            if (real) {
                bmgs_translate_gpu(aa2, bc->size2, bc->sendsize[i][d],
                        bc->sendstart[i][d], bc->recvstart[i][1 - d],
                        nin, kernel_stream);
            } else {
                gpuDoubleComplex phase = {creal(phases[d]), cimag(phases[d])};
                bmgs_translate_gpuz((gpuDoubleComplex*)(aa2),
                        bc->size2, bc->sendsize[i][d],
                        bc->sendstart[i][d], bc->recvstart[i][1 - d],
                        phase, nin, kernel_stream);
            }
        }
    }
#ifdef PARALLEL
    // This does not work on the ibm with gcc!  We do a blocking send instead.
    for (int d = 0; d < 2; d++) {
        if (bc->sendproc[i][d] >= 0)
            check_mpi(MPI_Wait(&sendreq[d], MPI_STATUS_IGNORE));
    }
    for (int d = 0; d < 2; d++) {
        if (bc->recvproc[i][d] >= 0)
            gpuStreamWaitEvent(kernel_stream, bc_recv_event[i][d], 0);
    }
#endif
}
#endif

void bc_unpack_gpu_async(const boundary_conditions* bc,
        double* aa2, int i,
        MPI_Request recvreq[3][2],
        MPI_Request sendreq[2],
        const double_complex phases[2],
        gpuStream_t kernel_stream,
        int nin)
{
#ifndef GPAW_GPU_AWARE_MPI
    if (bc->gpu_async[i]) {
        _bc_unpack_gpu_async(bc, aa2, i, recvreq, sendreq, phases,
                             kernel_stream, nin);
    } else {
        bc_unpack_gpu_sync(bc, aa2, i, recvreq, sendreq, phases,
                           kernel_stream, nin);
    }
#else
    bc_unpack_gpu_sync(bc, aa2, i, recvreq, sendreq, phases,
                       kernel_stream, nin);
#endif
}

void bc_unpack_gpu(const boundary_conditions* bc,
        double* aa2, int i,
        MPI_Request recvreq[3][2],
        MPI_Request sendreq[2],
        const double_complex phases[2],
        gpuStream_t kernel_stream,
        int nin)
{
#ifndef GPAW_GPU_AWARE_MPI
    if (!bc->gpu_async[i]) {
        bc_unpack_gpu_sync(bc, aa2, i, recvreq, sendreq,
                phases, kernel_stream, nin);
    } else {
        bc_unpack_gpu_async(bc, aa2, i, recvreq, sendreq,
                phases, kernel_stream, nin);
    }
#else
    bc_unpack_gpu_sync(bc, aa2, i, recvreq, sendreq,
            phases, kernel_stream, nin);
#endif
}
