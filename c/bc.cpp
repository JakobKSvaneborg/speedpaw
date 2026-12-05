/*  Copyright (C) 2003-2007  CAMP
 *  Copyright (C) 2007-2009  CAMd
 *  Copyright (C) 2005       CSC - IT Center for Science Ltd.
 *  Please see the accompanying LICENSE file for further information. */

// Copyright (C) 2003  CAMP
// Please see the accompanying LICENSE file for further information.

#include "extensions.h"
#include "gpaw_utils.h"
#include "bc.h"
#include <string.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <type_traits>

#ifdef PARALLEL
  #include <mpi.h>
#endif
#ifdef _OPENMP
  #include <omp.h>
#endif

boundary_conditions* bc_init(const long size1[3],
           const long padding[3][2],
           const long npadding[3][2],
           const long neighbors[3][2],
           MPI_Comm comm, bool real, bool cfd)
{
  boundary_conditions* bc = GPAW_MALLOC(boundary_conditions, 1);

  for (int i = 0; i < 3; i++)
    {
      bc->size1[i] = size1[i];
      bc->size2[i] = size1[i] + padding[i][0] + padding[i][1];
      bc->padding[i] = padding[i][0];
    }

  bc->comm = comm;
  bc->ndouble = (real ? 1 : 2);
  bc->cfd = cfd;

  int rank = 0;
  if (comm != MPI_COMM_NULL)
    MPI_Comm_rank(comm, &rank);

  int start[3];
  int size[3];
  for (int i = 0; i < 3; i++)
    {
      start[i] = padding[i][0];
      size[i] = size1[i];
    }

  for (int i = 0; i < 3; i++)
    {
      ptrdiff_t n = bc->ndouble;
      for (int j = 0; j < 3; j++)
      if (j != i)
        n *= size[j];

      for (int d = 0; d < 2; d++)
        {
          int ds = npadding[i][d];
          int dr = padding[i][d];
          for (int j = 0; j < 3; j++)
            {
              bc->sendstart[i][d][j] = start[j];
              bc->sendsize[i][d][j] = size[j];
              bc->recvstart[i][d][j] = start[j];
              bc->recvsize[i][d][j] = size[j];
            }
          if (d == 0)
            {
              bc->sendstart[i][d][i] = dr;
              bc->recvstart[i][d][i] = 0;
            }
          else
            {
              bc->sendstart[i][d][i] = padding[i][0] + size1[i] - ds;
              bc->recvstart[i][d][i] = padding[i][0] + size1[i];
            }
          bc->sendsize[i][d][i] = ds;
          bc->recvsize[i][d][i] = dr;

          bc->sendproc[i][d] = DO_NOTHING;
          bc->recvproc[i][d] = DO_NOTHING;
          bc->nsend[i][d] = 0;
          bc->nrecv[i][d] = 0;

          int p = neighbors[i][d];
          if (p == rank)
            {
              if (ds > 0)
                bc->sendproc[i][d] = COPY_DATA;
              if (dr > 0)
                bc->recvproc[i][d] = COPY_DATA;
            }
          else if (p >= 0)
            {
              // Communication required:
              if (ds > 0)
                {
                  bc->sendproc[i][d] = p;
                  bc->nsend[i][d] = n * ds;
                }
                    if (dr > 0)
                {
                  bc->recvproc[i][d] = p;
                  bc->nrecv[i][d] = n * dr;
                }
            }
        }

      if (cfd == 0)
        {
          start[i] = 0;
          size[i] = bc->size2[i];
        }
      // If the two neighboring processors along the
      // i'th axis are the same, then we join the two communications
      // into one:
#ifndef GPAW_GPU
      bc->rjoin[i] = ((bc->recvproc[i][0] == bc->recvproc[i][1]) &&
          bc->recvproc[i][0] >= 0);
      bc->sjoin[i] = ((bc->sendproc[i][0] == bc->sendproc[i][1]) &&
          bc->sendproc[i][0] >= 0);
#else
      bc->rjoin[i] = 0;
      bc->sjoin[i] = 0;
#endif
    }

  bc->maxsend = 0;
  bc->maxrecv = 0;
  for (int i = 0; i < 3; i++)
    {
      ptrdiff_t n = bc->nsend[i][0] + bc->nsend[i][1];
      if (n > bc->maxsend)
        bc->maxsend = n;
      n = bc->nrecv[i][0] + bc->nrecv[i][1];
      if (n > bc->maxrecv)
        bc->maxrecv = n;
    }

  ptrdiff_t local_ng2 =
      (ptrdiff_t)bc->ndouble * bc->size2[0] * bc->size2[1] * bc->size2[2];
  bc->global_maxsend = bc->maxsend;
  bc->global_max_ng2 = local_ng2;
  bc->thread_bufs = NULL;
  bc->nthread_bufs = 1;
  int my_threads = 1;
#ifdef _OPENMP
  my_threads = omp_get_max_threads();
#endif
#ifdef PARALLEL
  if (comm != MPI_COMM_NULL)
    {
      int provided = MPI_THREAD_SINGLE;
      MPI_Query_thread(&provided);
      long long in_vals[4] = {
          (long long)bc->maxsend,
          (long long)local_ng2,
          (long long)my_threads,
          -(long long)my_threads
      };
      long long out_vals[4] = {0, 0, 0, 0};
      MPI_Allreduce(in_vals, out_vals, 4, MPI_LONG_LONG, MPI_MAX, comm);
      bc->global_maxsend = (ptrdiff_t)out_vals[0];
      bc->global_max_ng2 = (ptrdiff_t)out_vals[1];
      int global_max_threads = (int)out_vals[2];
      int global_min_threads = (int)(-out_vals[3]);
      if (bc->global_maxsend == 0) {
        bc->nthread_bufs = my_threads;
      } else if (provided < MPI_THREAD_MULTIPLE) {
        bc->nthread_bufs = 1;
      } else if (global_min_threads != global_max_threads) {
        bc->nthread_bufs = (global_min_threads > 0) ? global_min_threads : 1;
      } else {
        bc->nthread_bufs = (my_threads > 0) ? my_threads : 1;
      }
    }
  else
    {
      bc->nthread_bufs = my_threads;
    }
#else
  bc->nthread_bufs = my_threads;
#endif

#ifdef GPAW_GPU
  bc_init_gpu(bc);
#endif
  return bc;
}


struct ThreadBufArena {
  bc_thread_bufs tb = {};
  ~ThreadBufArena() {
    free(tb.sendbuf);
    free(tb.recvbuf);
    free(tb.buf);
    free(tb.buf2);
  }
};

static thread_local ThreadBufArena g_tls_arena;

static inline double* ensure_arena_buf(double** ptr, size_t* cap,
                                       size_t req, bool zero_init,
                                       size_t max_retain_doubles)
{
  if (req > *cap || (*cap > max_retain_doubles && req * 2 < *cap)) {
    size_t alloc_n = req > 0 ? req : 1;
    double* p = zero_init
        ? (double*)calloc(alloc_n, sizeof(double))
        : (double*)malloc(alloc_n * sizeof(double));
    assert(p != NULL);
    free(*ptr);
    *ptr = p;
    *cap = alloc_n;
  }
  return *ptr;
}


void bc_free(boundary_conditions* bc)
{
  if (!bc)
    return;
  if (bc->thread_bufs) {
    for (int i = 0; i < bc->nthread_bufs; i++) {
      free(bc->thread_bufs[i].sendbuf);
      free(bc->thread_bufs[i].recvbuf);
      free(bc->thread_bufs[i].buf);
      free(bc->thread_bufs[i].buf2);
    }
    free(bc->thread_bufs);
  }
  free(bc);
}


int bc_safe_threads(const boundary_conditions* bc, int nthreads)
{
#ifdef _OPENMP
  if (nthreads < 1)
    nthreads = 1;
  if (bc && bc->global_maxsend > 0) {
    if (omp_get_dynamic() || bc->nthread_bufs <= 0)
      return 1;
    // All ranks must enter halo exchange with the exact globally-agreed thread count.
    return bc->nthread_bufs;
  }
  return nthreads;
#else
  (void)bc;
  (void)nthreads;
  return 1;
#endif
}


void bc_get_buffers(boundary_conditions* bc, int thread_id,
                    size_t nsend, size_t nrecv, size_t nbuf, size_t nbuf2,
                    double** sendbuf, double** recvbuf,
                    double** buf, double** buf2)
{
  (void)bc;
  (void)thread_id;
  bc_thread_bufs* tb = &g_tls_arena.tb;
  constexpr size_t MAX_ARENA_DOUBLES =
      (64ULL * 1024ULL * 1024ULL) / sizeof(double);
  constexpr size_t MAX_PER_BUF_DOUBLES = MAX_ARENA_DOUBLES / 4;

  if (sendbuf)
    *sendbuf = ensure_arena_buf(&tb->sendbuf, &tb->sendbuf_cap, nsend, false,
                                MAX_PER_BUF_DOUBLES);
  if (recvbuf)
    *recvbuf = ensure_arena_buf(&tb->recvbuf, &tb->recvbuf_cap, nrecv, false,
                                MAX_PER_BUF_DOUBLES);
  if (buf)
    *buf = ensure_arena_buf(&tb->buf, &tb->buf_cap, nbuf, true,
                            MAX_PER_BUF_DOUBLES);
  if (buf2)
    *buf2 = ensure_arena_buf(&tb->buf2, &tb->buf2_cap, nbuf2, false,
                             MAX_PER_BUF_DOUBLES);

  size_t total_cap =
      tb->sendbuf_cap + tb->recvbuf_cap + tb->buf_cap + tb->buf2_cap;
  if (total_cap > MAX_ARENA_DOUBLES) {
    auto trim_unused = [&](double** ptr, size_t* cap, bool zero_init) {
      if (*cap > MAX_PER_BUF_DOUBLES) {
        double* p = zero_init
            ? (double*)calloc(1, sizeof(double))
            : (double*)malloc(sizeof(double));
        if (p != NULL) {
          free(*ptr);
          *ptr = p;
          *cap = 1;
        }
      }
    };
    if (!sendbuf)
      trim_unused(&tb->sendbuf, &tb->sendbuf_cap, false);
    if (!recvbuf)
      trim_unused(&tb->recvbuf, &tb->recvbuf_cap, false);
    if (!buf)
      trim_unused(&tb->buf, &tb->buf_cap, true);
    if (!buf2)
      trim_unused(&tb->buf2, &tb->buf2_cap, false);
  }
}


int bc_compute_chunksize(const boundary_conditions* bc, int nin, bool real,
                         size_t buf_mult, size_t max_bytes_per_thread)
{
  if (nin <= 0)
    return 1;
  int chunksize = (nin >= 4) ? 4 : nin;
  const char* env_msg = getenv("GPAW_MPI_OPTIMAL_MSG_SIZE");
  if (env_msg != NULL) {
    int opt_msg_size = atoi(env_msg);
    if (bc->global_maxsend > 0 && opt_msg_size > 0) {
      ptrdiff_t denom = (bc->global_maxsend / 2) * (2 - (int)real) *
                        (ptrdiff_t)sizeof(double);
      if (denom > 0) {
        ptrdiff_t cs = ((ptrdiff_t)opt_msg_size * 1024) / denom;
        chunksize = (cs > 0) ? (cs > nin ? nin : (int)cs) : 1;
      }
    }
  }
  if (max_bytes_per_thread > 0 && bc->global_max_ng2 > 0) {
    size_t bytes_per_band =
        (size_t)bc->global_max_ng2 * buf_mult * sizeof(double);
    if (bytes_per_band > 0) {
      size_t max_chunk = max_bytes_per_thread / bytes_per_band;
      int cap = (max_chunk > 0) ? (int)max_chunk : 1;
      if (chunksize > cap)
        chunksize = cap;
    }
  }
  if (chunksize < 1)
    chunksize = 1;
  if (chunksize > nin)
    chunksize = nin;
  return chunksize;
}


template <typename T>
static inline void box_paste(const T* a, const int sizea[3],
                             T* b, const int sizeb[3], const int startb[3])
{
  b += (ptrdiff_t)startb[2] +
       ((ptrdiff_t)startb[1] + (ptrdiff_t)startb[0] * sizeb[1]) * sizeb[2];
  for (int i0 = 0; i0 < sizea[0]; i0++) {
    for (int i1 = 0; i1 < sizea[1]; i1++) {
      memcpy(b, a, (size_t)sizea[2] * sizeof(T));
      a += sizea[2];
      b += sizeb[2];
    }
    b += (ptrdiff_t)sizeb[2] * (sizeb[1] - sizea[1]);
  }
}

template <typename T>
static inline void box_zero(T* a, const int n[3], const int c[3], const int s[3])
{
  a += (ptrdiff_t)c[2] +
       ((ptrdiff_t)c[1] + (ptrdiff_t)c[0] * n[1]) * n[2];
  for (int i0 = 0; i0 < s[0]; i0++) {
    for (int i1 = 0; i1 < s[1]; i1++) {
      std::fill_n(a, s[2], T{});
      a += n[2];
    }
    a += (ptrdiff_t)n[2] * (n[1] - s[1]);
  }
}

template <typename T>
static inline void box_cut(const T* a, const int n[3], const int c[3],
                           T* b, const int m[3])
{
  a += (ptrdiff_t)c[2] +
       ((ptrdiff_t)c[1] + (ptrdiff_t)c[0] * n[1]) * n[2];
  for (int i0 = 0; i0 < m[0]; i0++) {
    for (int i1 = 0; i1 < m[1]; i1++) {
      memcpy(b, a, (size_t)m[2] * sizeof(T));
      a += n[2];
      b += m[2];
    }
    a += (ptrdiff_t)n[2] * (n[1] - m[1]);
  }
}

template <typename TC>
static inline void box_cutm(const TC* a, const int sizea[3], const int start[3],
                            TC* b, const int sizeb[3], TC p)
{
  a += (ptrdiff_t)start[2] +
       ((ptrdiff_t)start[1] + (ptrdiff_t)start[0] * sizea[1]) * sizea[2];
  for (int i0 = 0; i0 < sizeb[0]; i0++) {
    for (int i1 = 0; i1 < sizeb[1]; i1++) {
      for (int i2 = 0; i2 < sizeb[2]; i2++)
        b[i2] = p * a[i2];
      a += sizea[2];
      b += sizeb[2];
    }
    a += (ptrdiff_t)sizea[2] * (sizea[1] - sizeb[1]);
  }
}

template <typename T>
static inline void box_translate(T* a, const int sizea[3], const int size[3],
                                 const int start1[3], const int start2[3])
{
  const T* GPAW_RESTRICT s = a + (ptrdiff_t)start1[2] +
      ((ptrdiff_t)start1[1] + (ptrdiff_t)start1[0] * sizea[1]) * sizea[2];
  T* GPAW_RESTRICT d = a + (ptrdiff_t)start2[2] +
      ((ptrdiff_t)start2[1] + (ptrdiff_t)start2[0] * sizea[1]) * sizea[2];
  for (int i0 = 0; i0 < size[0]; i0++) {
    for (int i1 = 0; i1 < size[1]; i1++) {
      memcpy(d, s, (size_t)size[2] * sizeof(T));
      s += sizea[2];
      d += sizea[2];
    }
    s += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
    d += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
  }
}

template <typename TC>
static inline void box_translatem(TC* a, const int sizea[3], const int size[3],
                                  const int start1[3], const int start2[3],
                                  TC phase)
{
  const TC* GPAW_RESTRICT s = a + (ptrdiff_t)start1[2] +
      ((ptrdiff_t)start1[1] + (ptrdiff_t)start1[0] * sizea[1]) * sizea[2];
  TC* GPAW_RESTRICT d = a + (ptrdiff_t)start2[2] +
      ((ptrdiff_t)start2[1] + (ptrdiff_t)start2[0] * sizea[1]) * sizea[2];
  for (int i0 = 0; i0 < size[0]; i0++) {
    for (int i1 = 0; i1 < size[1]; i1++) {
      for (int i2 = 0; i2 < size[2]; i2++)
        d[i2] = phase * s[i2];
      s += sizea[2];
      d += sizea[2];
    }
    s += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
    d += (ptrdiff_t)sizea[2] * (sizea[1] - size[1]);
  }
}


template <typename TReal, typename TComplex>
static void bc_unpack1_impl(const boundary_conditions* bc,
                            const TReal* aa1, TReal* aa2, int i,
                            MPI_Request recvreq[2],
                            MPI_Request sendreq[2],
                            TReal* rbuff, TReal* sbuff,
                            const TComplex phases[2], int thd, int nin)
{
  ptrdiff_t ng = (ptrdiff_t)bc->ndouble * bc->size1[0] * bc->size1[1] * bc->size1[2];
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * bc->size2[0] * bc->size2[1] * bc->size2[2];
  bool real = (bc->ndouble == 1);
  if (i == 0) {
    for (int m = 0; m < nin; m++) {
      if (real)
        box_paste(aa1 + (ptrdiff_t)m * ng, bc->size1,
                  aa2 + (ptrdiff_t)m * ng2, bc->size2, bc->sendstart[0][0]);
      else
        box_paste((const TComplex*)(aa1 + (ptrdiff_t)m * ng), bc->size1,
                  (TComplex*)(aa2 + (ptrdiff_t)m * ng2),
                  bc->size2, bc->sendstart[0][0]);
    }
  }

  for (int d = 0; d < 2; d++)
    if (bc->recvproc[i][d] == DO_NOTHING && bc->recvsize[i][d][i] > 0)
      for (int m = 0; m < nin; m++) {
        if (real)
          box_zero(aa2 + (ptrdiff_t)m * ng2, bc->size2,
                   bc->recvstart[i][d], bc->recvsize[i][d]);
        else
          box_zero((TComplex*)(aa2 + (ptrdiff_t)m * ng2), bc->size2,
                   bc->recvstart[i][d], bc->recvsize[i][d]);
      }

#ifdef PARALLEL
  const MPI_Datatype mpi_t =
      std::is_same_v<TReal, float> ? MPI_FLOAT : MPI_DOUBLE;
  for (int d = 0; d < 2; d++) {
    int p = bc->recvproc[i][d];
    if (p >= 0) {
      if (bc->rjoin[i]) {
        if (d == 0)
          MPI_Irecv(rbuff,
                    (int)((bc->nrecv[i][0] + bc->nrecv[i][1]) * nin),
                    mpi_t, p, 10 * thd + 1000 * i + 100000,
                    bc->comm, &recvreq[0]);
      } else {
        MPI_Irecv(rbuff, (int)(bc->nrecv[i][d] * nin), mpi_t, p,
                  d + 10 * thd + 1000 * i, bc->comm, &recvreq[d]);
        rbuff += (ptrdiff_t)bc->nrecv[i][d] * nin;
      }
    }
  }

  TReal* sbuf = sbuff;
  TReal* sbuf0 = sbuff;
  for (int d = 0; d < 2; d++) {
    sendreq[d] = 0;
    int p = bc->sendproc[i][d];
    if (p >= 0) {
      const int* start = bc->sendstart[i][d];
      const int* size = bc->sendsize[i][d];

      for (int m = 0; m < nin; m++)
        if (real)
          box_cut(aa2 + (ptrdiff_t)m * ng2, bc->size2, start,
                  sbuf + (ptrdiff_t)m * bc->nsend[i][d], size);
        else
          box_cutm((const TComplex*)(aa2 + (ptrdiff_t)m * ng2),
                   bc->size2, start,
                   (TComplex*)(sbuf + (ptrdiff_t)m * bc->nsend[i][d]),
                   size, phases[d]);

      if (bc->sjoin[i]) {
        if (d == 1) {
          MPI_Isend(sbuf0,
                    (int)((bc->nsend[i][0] + bc->nsend[i][1]) * nin),
                    mpi_t, p, 10 * thd + 1000 * i + 100000,
                    bc->comm, &sendreq[0]);
        }
      } else {
        MPI_Isend(sbuf, (int)(bc->nsend[i][d] * nin), mpi_t, p,
                  1 - d + 10 * thd + 1000 * i, bc->comm, &sendreq[d]);
      }
      sbuf += (ptrdiff_t)bc->nsend[i][d] * nin;
    }
  }
#else
  (void)recvreq;
  (void)sendreq;
  (void)rbuff;
  (void)sbuff;
  (void)thd;
#endif

  for (int m = 0; m < nin; m++) {
    for (int d = 0; d < 2; d++)
      if (bc->sendproc[i][d] == COPY_DATA) {
        if (real)
          box_translate(aa2 + (ptrdiff_t)m * ng2, bc->size2, bc->sendsize[i][d],
                        bc->sendstart[i][d], bc->recvstart[i][1 - d]);
        else
          box_translatem((TComplex*)(aa2 + (ptrdiff_t)m * ng2), bc->size2,
                         bc->sendsize[i][d], bc->sendstart[i][d],
                         bc->recvstart[i][1 - d], phases[d]);
      }
  }
}


template <typename TReal, typename TComplex>
static void bc_unpack2_impl(const boundary_conditions* bc,
                            TReal* a2, int i,
                            MPI_Request recvreq[2],
                            MPI_Request sendreq[2],
                            TReal* rbuf, int nin)
{
#ifdef PARALLEL
  ptrdiff_t ng2 = (ptrdiff_t)bc->ndouble * bc->size2[0] * bc->size2[1] * bc->size2[2];
  bool real = (bc->ndouble == 1);

  TReal* rbuf0 = rbuf;
  for (int d = 0; d < 2; d++)
    if (bc->recvproc[i][d] >= 0) {
      if (bc->rjoin[i]) {
        if (d == 0) {
          MPI_Wait(&recvreq[0], MPI_STATUS_IGNORE);
          rbuf += (ptrdiff_t)bc->nrecv[i][1] * nin;
        } else {
          rbuf = rbuf0;
        }
      } else {
        MPI_Wait(&recvreq[d], MPI_STATUS_IGNORE);
      }

      for (int m = 0; m < nin; m++)
        if (real)
          box_paste(rbuf + (ptrdiff_t)m * bc->nrecv[i][d], bc->recvsize[i][d],
                    a2 + (ptrdiff_t)m * ng2, bc->size2, bc->recvstart[i][d]);
        else
          box_paste((const TComplex*)(rbuf + (ptrdiff_t)m * bc->nrecv[i][d]),
                    bc->recvsize[i][d],
                    (TComplex*)(a2 + (ptrdiff_t)m * ng2),
                    bc->size2, bc->recvstart[i][d]);
      rbuf += (ptrdiff_t)bc->nrecv[i][d] * nin;
    }

  for (int d = 0; d < 2; d++)
    if (sendreq[d] != 0)
      MPI_Wait(&sendreq[d], MPI_STATUS_IGNORE);
#else
  (void)bc;
  (void)a2;
  (void)i;
  (void)recvreq;
  (void)sendreq;
  (void)rbuf;
  (void)nin;
#endif
}


void bc_unpack1(const boundary_conditions* bc,
                const double* aa1, double* aa2, int i,
                MPI_Request recvreq[2],
                MPI_Request sendreq[2],
                double* rbuff, double* sbuff,
                const double_complex phases[2], int thd, int nin)
{
  bc_unpack1_impl<double, double_complex>(
      bc, aa1, aa2, i, recvreq, sendreq, rbuff, sbuff, phases, thd, nin);
}


void bc_unpack2(const boundary_conditions* bc,
                double* a2, int i,
                MPI_Request recvreq[2],
                MPI_Request sendreq[2],
                double* rbuf, int nin)
{
  bc_unpack2_impl<double, double_complex>(
      bc, a2, i, recvreq, sendreq, rbuf, nin);
}


void bc_unpack1_f(const boundary_conditions* bc,
                  const float* input, float* output, int i,
                  MPI_Request recvreq[2],
                  MPI_Request sendreq[2],
                  float* rbuf, float* sbuf,
                  const float_complex phases[2], int thd, int nin)
{
  bc_unpack1_impl<float, float_complex>(
      bc, input, output, i, recvreq, sendreq, rbuf, sbuf, phases, thd, nin);
}


void bc_unpack2_f(const boundary_conditions* bc,
                  float* a2, int i,
                  MPI_Request recvreq[2],
                  MPI_Request sendreq[2],
                  float* rbuf, int nin)
{
  bc_unpack2_impl<float, float_complex>(
      bc, a2, i, recvreq, sendreq, rbuf, nin);
}
