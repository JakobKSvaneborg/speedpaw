#include "python_utils.h"
#include "gpaw_complex.h"
#include "gpu/lfc_gpu.h"
#include "gpu/gpu.h"
#include "gpu/gpu-complex.h"

#include <stdio.h>
#include <malloc.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <sys/types.h>
#include <sys/time.h>
#include <cassert>
#include <cstddef>
#include <new>
#include <unordered_map>
#include <vector>

#ifndef GPU_USE_COMPLEX

#define INLINE inline
static INLINE void* gpaw_malloc(size_t n)
{
    void *p = malloc(n);
    assert(p != NULL);
    return p;
}
#define GPAW_MALLOC(T, n) (T*)(gpaw_malloc((size_t)(n) * sizeof(T)))

#define BLOCK_Y 16

#endif

#include "lfc-reduce.cpp"


__global__ void Zgpu(add_kernel)(Tgpu *a_G, const Tgpu *c_M, int *G_B1,
                                 int *G_B2, LFVolume_gpu **volume_i,
                                 int *A_gm_i, int *ni, int nimax, int na_G,
                                 int nM, gpuDoubleComplex *phase_i,
                                 int max_k, int q, int nB_gpu)
{
    (void)nimax;
    (void)phase_i;
    (void)max_k;
#ifndef GPU_USE_COMPLEX
    (void)q;
#endif
    int B = blockIdx.x * blockDim.y + threadIdx.y;
    if (B >= nB_gpu)
        return;
    ptrdiff_t x = blockIdx.y;

    int nii, Gb, Ga, nG;
    LFVolume_gpu* v;
    double* A_gm;
    const Tgpu* c_Mt;
    int nm;
    int len;

    nii = ni[B];
    Ga = G_B1[B];
    Gb = G_B2[B];
    nG = Gb - Ga;
    a_G += (ptrdiff_t)Ga + (ptrdiff_t)na_G * x;
    c_M += (ptrdiff_t)nM * x;
    for (int G = threadIdx.x; G < nG; G += blockDim.x) {
        Tgpu av = MAKED(0);
        for (int i=0; i < nii; i++) {
            Tgpu avv;
            v = volume_i[B + i * nB_gpu];
            A_gm = v->A_gm + A_gm_i[B + i * nB_gpu] + G;
            nm = v->nm;
            len = v->len_A_gm;
            c_Mt = c_M + v->M;

            avv = MULTD(c_Mt[0], A_gm[0]);
            for (int m=1; m < nm; m += 2) {
                A_gm += len;
                IADD(avv, MULTD(c_Mt[m], A_gm[0]));
                A_gm += len;
                IADD(avv, MULTD(c_Mt[m+1], A_gm[0]));
            }
#ifdef GPU_USE_COMPLEX
            avv = MULTT(avv, gpuConj(v->phase_k[q]));
#endif
            IADD(av, avv);
        }
        IADD(a_G[G] , av);
    }
}

#ifndef GPU_USE_COMPLEX
#define GPU_USE_COMPLEX
#include "lfc.cpp"


void lfc_dealloc_gpu(LFCObject *self)
{
    if (self->use_gpu) {
        if (self->nW > 0 && self->volume_W_gpu_host != NULL) {
            LFVolume_gpu* base = &self->volume_W_gpu_host[0];
            gpuFree(base->A_gm);
            gpuFree(base->GB1);
            gpuFree(base->nGBcum);
            gpuFree(base->phase_k);
        }
        free(self->volume_W_gpu_host);
        self->volume_W_gpu_host = NULL;
        gpuFree(self->volume_W_gpu);
        gpuFree(self->G_B1_gpu);
        gpuFree(self->G_B2_gpu);
        gpuFree(self->volume_i_gpu);
        gpuFree(self->A_gm_i_gpu);
        gpuFree(self->volume_WMi_gpu);
        gpuFree(self->WMi_gpu);
        gpuFree(self->ni_gpu);
        gpuFree(self->phase_i_gpu);
        self->volume_W_gpu = NULL;
        self->G_B1_gpu = NULL;
        self->G_B2_gpu = NULL;
        self->volume_i_gpu = NULL;
        self->A_gm_i_gpu = NULL;
        self->volume_WMi_gpu = NULL;
        self->WMi_gpu = NULL;
        self->ni_gpu = NULL;
        self->phase_i_gpu = NULL;
        gpuCheckLastError();
    }
}

PyObject * NewLFCObject_gpu(LFCObject *self, PyObject *args)
{
    PyObject* A_Wgm_obj;
    const PyArrayObject* M_W_obj;
    const PyArrayObject* G_B_obj;
    const PyArrayObject* W_B_obj;
    double dv;
    PyArrayObject* phase_kW_obj;
    int use_gpu = 1;

    if (!PyArg_ParseTuple(args, "OOOOdO|i",
                          &A_Wgm_obj, &M_W_obj, &G_B_obj, &W_B_obj, &dv,
                          &phase_kW_obj, &use_gpu))
        return NULL;

    if (!use_gpu)
        return (PyObject*) self;

    self->volume_W_gpu = NULL;
    self->volume_W_gpu_host = NULL;
    self->nB_gpu = 0;
    self->G_B1_gpu = NULL;
    self->G_B2_gpu = NULL;
    self->max_len_A_gm = 0;
    self->max_nG = 0;
    self->phase_i_gpu = NULL;
    self->max_k = 0;
    self->volume_i_gpu = NULL;
    self->A_gm_i_gpu = NULL;
    self->ni_gpu = NULL;
    self->Mcount = 0;
    self->volume_WMi_gpu = NULL;
    self->WMi_gpu = NULL;
    self->WMimax = 0;
    self->use_gpu = true;

    int nimax = self->nimax;
    int max_k = 0;
    if (self->bloch_boundary_conditions) {
        max_k = (int)PyArray_DIMS(phase_kW_obj)[0];
    }
    self->max_k = max_k;

    if (self->nW <= 0) {
        if (PyErr_Occurred())
            return NULL;
        return (PyObject*) self;
    }

    double* A_gm_arena = NULL;
    int* GB1_arena = NULL;
    int* nGBcum_arena = NULL;
    gpuDoubleComplex* phase_k_arena = NULL;

    auto cleanup = [&]() {
        if (A_gm_arena != NULL) {
            gpuFree(A_gm_arena);
            A_gm_arena = NULL;
        }
        if (GB1_arena != NULL) {
            gpuFree(GB1_arena);
            GB1_arena = NULL;
        }
        if (nGBcum_arena != NULL) {
            gpuFree(nGBcum_arena);
            nGBcum_arena = NULL;
        }
        if (phase_k_arena != NULL) {
            gpuFree(phase_k_arena);
            phase_k_arena = NULL;
        }
        if (self->volume_W_gpu_host != NULL) {
            free(self->volume_W_gpu_host);
            self->volume_W_gpu_host = NULL;
        }
        if (self->volume_W_gpu != NULL) {
            gpuFree(self->volume_W_gpu);
            self->volume_W_gpu = NULL;
        }
        if (self->G_B1_gpu != NULL) {
            gpuFree(self->G_B1_gpu);
            self->G_B1_gpu = NULL;
        }
        if (self->G_B2_gpu != NULL) {
            gpuFree(self->G_B2_gpu);
            self->G_B2_gpu = NULL;
        }
        if (self->volume_i_gpu != NULL) {
            gpuFree(self->volume_i_gpu);
            self->volume_i_gpu = NULL;
        }
        if (self->A_gm_i_gpu != NULL) {
            gpuFree(self->A_gm_i_gpu);
            self->A_gm_i_gpu = NULL;
        }
        if (self->volume_WMi_gpu != NULL) {
            gpuFree(self->volume_WMi_gpu);
            self->volume_WMi_gpu = NULL;
        }
        if (self->WMi_gpu != NULL) {
            gpuFree(self->WMi_gpu);
            self->WMi_gpu = NULL;
        }
        if (self->ni_gpu != NULL) {
            gpuFree(self->ni_gpu);
            self->ni_gpu = NULL;
        }
        if (self->phase_i_gpu != NULL) {
            gpuFree(self->phase_i_gpu);
            self->phase_i_gpu = NULL;
        }
        self->nB_gpu = 0;
        self->Mcount = 0;
        self->WMimax = 0;
        self->max_len_A_gm = 0;
        self->max_nG = 0;
        self->max_k = 0;
        self->use_gpu = false;
    };

#define LFC_GPU_CHECK(call) \
    do { \
        if ((call) != gpuSuccess) { \
            cleanup(); \
            return NULL; \
        } \
    } while (0)

    try {
        LFVolume_gpu* volume_W_gpu =
            (LFVolume_gpu*)calloc((size_t)self->nW, sizeof(LFVolume_gpu));
        if (volume_W_gpu == NULL) {
            cleanup();
            return PyErr_NoMemory();
        }
        self->volume_W_gpu_host = volume_W_gpu;

        // Pack all real spline volumes into a single contiguous GPU arena using
        // a byte-bounded host staging buffer and direct out-of-place transpose.
        std::vector<size_t> A_off((size_t)self->nW, 0);
        size_t total_A_gm = 0;
        for (int W = 0; W < self->nW; W++) {
            A_off[W] = total_A_gm;
            total_A_gm += (size_t)self->ngm_W[W];
        }

        if (total_A_gm > 0) {
            LFC_GPU_CHECK(gpuMalloc(&A_gm_arena, sizeof(double) * total_A_gm));
            constexpr size_t MAX_STAGE_DOUBLES =
                (16ULL * 1024ULL * 1024ULL) / sizeof(double);
            std::vector<double> stage_A_gm;
            int W = 0;
            while (W < self->nW) {
                size_t chunk_start = A_off[W];
                size_t chunk_elems = 0;
                int W_end = W;
                while (W_end < self->nW) {
                    size_t elems = (size_t)self->ngm_W[W_end];
                    if (chunk_elems > 0 && chunk_elems + elems > MAX_STAGE_DOUBLES)
                        break;
                    chunk_elems += elems;
                    W_end++;
                }
                if (chunk_elems > 0) {
                    stage_A_gm.resize(chunk_elems);
                    for (int w = W; w < W_end; w++) {
                        PyArrayObject* A_gm_obj =
                            (PyArrayObject*)PyList_GetItem(A_Wgm_obj, w);
                        const int ng = (int)PyArray_DIMS(A_gm_obj)[0];
                        const int nm = (int)PyArray_DIMS(A_gm_obj)[1];
                        const double* src = self->volume_W[w].A_gm;
                        double* dst =
                            stage_A_gm.data() + (A_off[w] - chunk_start);
                        if (nm == 1) {
                            memcpy(dst, src, (size_t)ng * sizeof(double));
                        } else {
                            for (int g = 0; g < ng; g++) {
                                const double* srow = src + (size_t)g * nm;
                                for (int m = 0; m < nm; m++) {
                                    dst[(size_t)m * ng + g] = srow[m];
                                }
                            }
                        }
                    }
                    LFC_GPU_CHECK(gpuMemcpy(
                        A_gm_arena + chunk_start, stage_A_gm.data(),
                        sizeof(double) * chunk_elems, gpuMemcpyHostToDevice));
                }
                W = W_end;
            }
        }

        for (int W = 0; W < self->nW; W++) {
            LFVolume_gpu* v_gpu = &volume_W_gpu[W];
            LFVolume* v = &self->volume_W[W];
            v_gpu->A_gm = A_gm_arena ? (A_gm_arena + A_off[W]) : NULL;
            v_gpu->nm = v->nm;
            v_gpu->M = v->M;
            v_gpu->W = v->W;
            v_gpu->len_A_gm = 0;
            v_gpu->nB = 0;
            v_gpu->GB1 = NULL;
            v_gpu->nGBcum = NULL;
            v_gpu->phase_k = NULL;
        }

        LFC_GPU_CHECK(gpuMalloc(
            &(self->volume_W_gpu), sizeof(LFVolume_gpu) * (size_t)self->nW));

        int* i_W = self->i_W;
        std::vector<LFVolume_gpu*> volume_i((size_t)nimax, nullptr);
        std::vector<std::vector<int>> GB1_vecs((size_t)self->nW);
        std::vector<std::vector<int>> nGBcum_vecs((size_t)self->nW);
        std::vector<int> last_GB2((size_t)self->nW, -1);

        std::vector<LFVolume_gpu*> volume_i_row(
            (size_t)self->nB * (size_t)nimax, nullptr);
        std::vector<int> A_gm_i_row((size_t)self->nB * (size_t)nimax, 0);
        std::vector<int> ni_host((size_t)self->nB, 0);
        std::vector<int> G_B1_host((size_t)self->nB, 0);
        std::vector<int> G_B2_host((size_t)self->nB, 0);

        int Ga = 0;
        int ni = 0;
        int nB_gpu = 0;

        for (int B = 0; B < self->nB; B++) {
            int Gb = self->G_B[B];
            int nG = Gb - Ga;

            if ((nG > 0) && (ni > 0)) {
                for (int i = 0; i < ni; i++) {
                    LFVolume_gpu* v = volume_i[i];
                    int W_idx = (int)(v - volume_W_gpu);
                    volume_i_row[(size_t)nB_gpu * nimax + i] =
                        self->volume_W_gpu + W_idx;
                    A_gm_i_row[(size_t)nB_gpu * nimax + i] = v->len_A_gm;
                    v->len_A_gm += nG;
                    if ((v->nB > 0) && (last_GB2[W_idx] == Ga)) {
                        last_GB2[W_idx] = Gb;
                        nGBcum_vecs[W_idx].back() += nG;
                    } else {
                        GB1_vecs[W_idx].push_back(Ga);
                        last_GB2[W_idx] = Gb;
                        if (v->nB == 0)
                            nGBcum_vecs[W_idx].push_back(0);
                        nGBcum_vecs[W_idx].push_back(
                            nG + nGBcum_vecs[W_idx].back());
                        v->nB++;
                    }
                }
                self->max_nG = MAX(self->max_nG, nG);
                G_B1_host[nB_gpu] = Ga;
                G_B2_host[nB_gpu] = Gb;
                ni_host[nB_gpu] = ni;
                nB_gpu++;
            }
            int Wnew = self->W_B[B];
            if (Wnew >= 0) {
                /* Entering new sphere: */
                volume_i[ni] = &volume_W_gpu[Wnew];
                i_W[Wnew] = ni;
                ni++;
            } else {
                /* Leaving sphere: */
                int Wold = -1 - Wnew;
                int iold = i_W[Wold];
                volume_W_gpu[Wold].len_A_gm = volume_i[iold]->len_A_gm;
                ni--;
                volume_i[iold] = volume_i[ni];
                int Wlast = volume_i[iold]->W;
                i_W[Wlast] = iold;
            }
            Ga = Gb;
        }

        // Pack per-volume GB1, nGBcum, and phase_k into contiguous GPU arenas.
        std::vector<size_t> GB1_off((size_t)self->nW, 0);
        std::vector<size_t> nGBcum_off((size_t)self->nW, 0);
        size_t total_GB1 = 0;
        size_t total_nGBcum = 0;
        for (int W = 0; W < self->nW; W++) {
            LFVolume_gpu* v = &volume_W_gpu[W];
            self->max_len_A_gm = MAX(self->max_len_A_gm, v->len_A_gm);
            if (nGBcum_vecs[W].empty())
                nGBcum_vecs[W].push_back(0);
            GB1_off[W] = total_GB1;
            total_GB1 += (size_t)v->nB;
            nGBcum_off[W] = total_nGBcum;
            total_nGBcum += (size_t)(v->nB + 1);
        }

        if (total_GB1 > 0) {
            std::vector<int> host_GB1(total_GB1);
            for (int W = 0; W < self->nW; W++) {
                if (!GB1_vecs[W].empty()) {
                    memcpy(host_GB1.data() + GB1_off[W], GB1_vecs[W].data(),
                           GB1_vecs[W].size() * sizeof(int));
                }
            }
            LFC_GPU_CHECK(gpuMalloc(&GB1_arena, sizeof(int) * total_GB1));
            LFC_GPU_CHECK(gpuMemcpy(GB1_arena, host_GB1.data(),
                                    sizeof(int) * total_GB1,
                                    gpuMemcpyHostToDevice));
        }

        if (total_nGBcum > 0) {
            std::vector<int> host_nGBcum(total_nGBcum);
            for (int W = 0; W < self->nW; W++) {
                memcpy(host_nGBcum.data() + nGBcum_off[W],
                       nGBcum_vecs[W].data(),
                       nGBcum_vecs[W].size() * sizeof(int));
            }
            LFC_GPU_CHECK(gpuMalloc(
                &nGBcum_arena, sizeof(int) * total_nGBcum));
            LFC_GPU_CHECK(gpuMemcpy(nGBcum_arena, host_nGBcum.data(),
                                    sizeof(int) * total_nGBcum,
                                    gpuMemcpyHostToDevice));
        }

        if (self->bloch_boundary_conditions && max_k > 0) {
            size_t total_phase_k = (size_t)self->nW * (size_t)max_k;
            std::vector<gpuDoubleComplex> host_phase_k(total_phase_k);
            for (int W = 0; W < self->nW; W++) {
                for (int q = 0; q < max_k; q++) {
                    double_complex ph =
                        self->phase_kW[(size_t)self->nW * q + W];
                    host_phase_k[(size_t)W * max_k + q].x = creal(ph);
                    host_phase_k[(size_t)W * max_k + q].y = cimag(ph);
                }
            }
            LFC_GPU_CHECK(gpuMalloc(
                &phase_k_arena, sizeof(gpuDoubleComplex) * total_phase_k));
            LFC_GPU_CHECK(gpuMemcpy(phase_k_arena, host_phase_k.data(),
                                    sizeof(gpuDoubleComplex) * total_phase_k,
                                    gpuMemcpyHostToDevice));
        }

        for (int W = 0; W < self->nW; W++) {
            LFVolume_gpu* v = &volume_W_gpu[W];
            v->GB1 = GB1_arena ? (GB1_arena + GB1_off[W]) : NULL;
            v->nGBcum = nGBcum_arena ? (nGBcum_arena + nGBcum_off[W]) : NULL;
            v->phase_k = phase_k_arena
                ? (phase_k_arena + (size_t)W * (size_t)max_k) : NULL;
        }

        // Linear-space grouping of volumes by projector offset M (preserves
        // first-seen M ordering without an O(nW^2) temporary matrix).
        std::unordered_map<int, int> M_to_group;
        M_to_group.reserve((size_t)self->nW * 2);
        std::vector<std::vector<int>> groups;
        groups.reserve((size_t)self->nW);
        int WMimax = 0;
        for (int W = 0; W < self->nW; W++) {
            int M = volume_W_gpu[W].M;
            auto it = M_to_group.find(M);
            int grp;
            if (it == M_to_group.end()) {
                grp = (int)groups.size();
                M_to_group.emplace(M, grp);
                groups.emplace_back();
            } else {
                grp = it->second;
            }
            groups[grp].push_back(W);
            if ((int)groups[grp].size() > WMimax)
                WMimax = (int)groups[grp].size();
        }
        self->Mcount = (int)groups.size();
        self->WMimax = WMimax;

        if (self->Mcount > 0) {
            std::vector<int> WMi_host((size_t)self->Mcount);
            std::vector<int> volume_WMi_host(
                (size_t)self->Mcount * (size_t)WMimax, 0);
            for (int g = 0; g < self->Mcount; g++) {
                WMi_host[g] = (int)groups[g].size();
                for (int j = 0; j < WMi_host[g]; j++) {
                    volume_WMi_host[(size_t)g * WMimax + j] = groups[g][j];
                }
            }
            LFC_GPU_CHECK(gpuMalloc(
                &(self->WMi_gpu), sizeof(int) * (size_t)self->Mcount));
            LFC_GPU_CHECK(gpuMemcpy(
                self->WMi_gpu, WMi_host.data(),
                sizeof(int) * (size_t)self->Mcount, gpuMemcpyHostToDevice));

            LFC_GPU_CHECK(gpuMalloc(
                &(self->volume_WMi_gpu),
                sizeof(int) * (size_t)self->Mcount * (size_t)WMimax));
            LFC_GPU_CHECK(gpuMemcpy(
                self->volume_WMi_gpu, volume_WMi_host.data(),
                sizeof(int) * (size_t)self->Mcount * (size_t)WMimax,
                gpuMemcpyHostToDevice));
        }

        self->nB_gpu = nB_gpu;
        if (nB_gpu > 0) {
            LFC_GPU_CHECK(gpuMalloc(
                &(self->G_B1_gpu), sizeof(int) * (size_t)nB_gpu));
            LFC_GPU_CHECK(gpuMemcpy(
                self->G_B1_gpu, G_B1_host.data(),
                sizeof(int) * (size_t)nB_gpu, gpuMemcpyHostToDevice));

            LFC_GPU_CHECK(gpuMalloc(
                &(self->G_B2_gpu), sizeof(int) * (size_t)nB_gpu));
            LFC_GPU_CHECK(gpuMemcpy(
                self->G_B2_gpu, G_B2_host.data(),
                sizeof(int) * (size_t)nB_gpu, gpuMemcpyHostToDevice));

            LFC_GPU_CHECK(gpuMalloc(
                &(self->ni_gpu), sizeof(int) * (size_t)nB_gpu));
            LFC_GPU_CHECK(gpuMemcpy(
                self->ni_gpu, ni_host.data(),
                sizeof(int) * (size_t)nB_gpu, gpuMemcpyHostToDevice));

            if (nimax > 0) {
                size_t total_bi = (size_t)nB_gpu * (size_t)nimax;
                std::vector<LFVolume_gpu*> volume_i_col(total_bi, nullptr);
                std::vector<int> A_gm_i_col(total_bi, 0);
                for (int b = 0; b < nB_gpu; b++) {
                    const int nii = ni_host[b];
                    for (int i = 0; i < nii; i++) {
                        volume_i_col[(size_t)i * nB_gpu + b] =
                            volume_i_row[(size_t)b * nimax + i];
                        A_gm_i_col[(size_t)i * nB_gpu + b] =
                            A_gm_i_row[(size_t)b * nimax + i];
                    }
                }
                LFC_GPU_CHECK(gpuMalloc(
                    &(self->volume_i_gpu), sizeof(LFVolume_gpu*) * total_bi));
                LFC_GPU_CHECK(gpuMemcpy(
                    self->volume_i_gpu, volume_i_col.data(),
                    sizeof(LFVolume_gpu*) * total_bi, gpuMemcpyHostToDevice));

                LFC_GPU_CHECK(gpuMalloc(
                    &(self->A_gm_i_gpu), sizeof(int) * total_bi));
                LFC_GPU_CHECK(gpuMemcpy(
                    self->A_gm_i_gpu, A_gm_i_col.data(),
                    sizeof(int) * total_bi, gpuMemcpyHostToDevice));
            }
        }

        LFC_GPU_CHECK(gpuMemcpy(
            self->volume_W_gpu, volume_W_gpu,
            sizeof(LFVolume_gpu) * (size_t)self->nW, gpuMemcpyHostToDevice));
        gpuCheckLastError();
    } catch (const std::bad_alloc&) {
        cleanup();
        PyErr_NoMemory();
        return NULL;
    }

#undef LFC_GPU_CHECK

    if (PyErr_Occurred()) {
        cleanup();
        return NULL;
    }
    return (PyObject*) self;
}


void parse_shape_xG(PyObject* shape, int* nx, int* nG)
{
    int nd = PyTuple_Size(shape);

    *nx = 1;
    for (int i = 0; i < nd-3; i++) {
        *nx *= (int) PyLong_AsLong(PyTuple_GetItem(shape, i));
    }
    *nG = 1;
    for (int i = nd-3; i < nd; i++)
        *nG *= (int) PyLong_AsLong(PyTuple_GetItem(shape, i));
}


PyObject* integrate_gpu(LFCObject *lfc, PyObject *args)
{
    void *a_xG_gpu;
    void *c_xM_gpu;
    PyObject *shape, *c_shape;
    int q;

    assert(lfc->use_gpu);

    if (!PyArg_ParseTuple(args, "nOnOi", &a_xG_gpu, &shape, &c_xM_gpu,
                          &c_shape, &q))
        return NULL;

    int nx, nG;
    parse_shape_xG(shape, &nx, &nG);

    int c_nd = PyTuple_Size(c_shape);
    int nM = (int) PyLong_AsLong(PyTuple_GetItem(c_shape, c_nd - 1));

    if (nM > 0 && nx > 0 && lfc->Mcount > 0 && lfc->max_len_A_gm > 0) {
        if (!lfc->bloch_boundary_conditions) {
            const double* a_G = (const double*) a_xG_gpu;
            double* c_M = (double*) c_xM_gpu;

            lfc_reducemap(lfc, a_G, nG, c_M, nM, nx, q);
            gpuCheckLastError();
        } else {
            if (q < 0 || q >= lfc->max_k) {
                PyErr_Format(PyExc_IndexError,
                             "LFC GPU k-point index q=%d out of range [0, %d)",
                             q, lfc->max_k);
                return NULL;
            }
            const gpuDoubleComplex* a_G = (const gpuDoubleComplex*) a_xG_gpu;
            gpuDoubleComplex* c_M = (gpuDoubleComplex*) c_xM_gpu;

            lfc_reducemapz(lfc, a_G, nG, c_M, nM, nx, q);
            gpuCheckLastError();
        }
    }
    if (PyErr_Occurred())
        return NULL;
    else
        Py_RETURN_NONE;
}

PyObject* add_gpu(LFCObject *lfc, PyObject *args)
{
    void *a_xG_gpu;
    void *c_xM_gpu;
    PyObject *shape, *c_shape;
    int q;

    assert(lfc->use_gpu);

    if (!PyArg_ParseTuple(args, "nOnOi", &c_xM_gpu, &c_shape, &a_xG_gpu,
                &shape, &q))
        return NULL;

    int nx, nG;
    parse_shape_xG(shape, &nx, &nG);

    int c_nd = PyTuple_Size(c_shape);
    int nM = (int) PyLong_AsLong(PyTuple_GetItem(c_shape, c_nd - 1));

    if (nM > 0 && nx > 0 && lfc->nB_gpu > 0) {
        if (!lfc->bloch_boundary_conditions) {
            double* a_G = (double*) a_xG_gpu;
            const double* c_M = (const double*) c_xM_gpu;
            int blockx = MIN(MAX(1, lfc->max_nG), 64);
            int gridx = (lfc->nB_gpu + BLOCK_Y - 1) / BLOCK_Y;
            dim3 dimBlock(blockx, BLOCK_Y);
            dim3 dimGrid(gridx, nx);

            gpuLaunchKernel(
                    add_kernel, dimGrid, dimBlock, 0, 0,
                    a_G, c_M, lfc->G_B1_gpu, lfc->G_B2_gpu,
                    lfc->volume_i_gpu, lfc->A_gm_i_gpu, lfc->ni_gpu,
                    lfc->nimax, nG, nM, lfc->phase_i_gpu, lfc->max_k, q,
                    lfc->nB_gpu);
            gpuCheckLastError();
        } else {
            if (q < 0 || q >= lfc->max_k) {
                PyErr_Format(PyExc_IndexError,
                             "LFC GPU k-point index q=%d out of range [0, %d)",
                             q, lfc->max_k);
                return NULL;
            }
            gpuDoubleComplex* a_G = (gpuDoubleComplex*) a_xG_gpu;
            const gpuDoubleComplex* c_M = (const gpuDoubleComplex*) c_xM_gpu;

            int blockx = MIN(MAX(1, lfc->max_nG), 64);
            int gridx = (lfc->nB_gpu + BLOCK_Y - 1) / BLOCK_Y;
            dim3 dimBlock(blockx, BLOCK_Y);
            dim3 dimGrid(gridx, nx);

            gpuLaunchKernel(
                    add_kernelz, dimGrid, dimBlock, 0, 0,
                    a_G, c_M, lfc->G_B1_gpu, lfc->G_B2_gpu,
                    lfc->volume_i_gpu, lfc->A_gm_i_gpu, lfc->ni_gpu,
                    lfc->nimax, nG, nM, lfc->phase_i_gpu, lfc->max_k, q,
                    lfc->nB_gpu);
            gpuCheckLastError();
        }
    }
    if (PyErr_Occurred())
        return NULL;
    else
        Py_RETURN_NONE;
}

#endif
