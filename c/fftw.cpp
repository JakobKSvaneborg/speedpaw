#ifdef GPAW_WITH_FFTW
#include "python_utils.h"
#include <fftw3.h>

#include "gpaw_complex.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#define assert_compatible_dtype(arr, ctype) \
    assert(PyArray_ITEMSIZE(arr) == sizeof(ctype));


/* Create plan and return the plan handle as Python integer */
PyObject * FFTWPlan(PyObject *self, PyObject *args)
{
    PyArrayObject* in_obj;
    PyArrayObject* out_obj;
    int sign;
    unsigned int flags;
    if (!PyArg_ParseTuple(args, "OOiI", &in_obj, &out_obj, &sign, &flags))
    {
        return NULL;
    }

    assert(PyArray_Check(in_obj));
    assert(PyArray_Check(out_obj));

    fftw_plan plan;

    const int ndim = PyArray_NDIM(in_obj);
    int dims_in[3];
    int dims_out[3];
    int offset = ndim - 3;

    void *indata = PyArray_DATA(in_obj);
    void *outdata = PyArray_DATA(out_obj);

    for(int i=offset; i < ndim; i++) {
        dims_in[i - offset] = (int)PyArray_DIMS(in_obj)[i];
        dims_out[i - offset] = (int)PyArray_DIMS(out_obj)[i];
    }

    int howmany = 1;
    int idist = 0;
    int odist = 0;
    int istride = 1;
    int ostride = 1;
    if (ndim != 3) {
        howmany = (int)PyArray_DIMS(in_obj)[0];
        idist = (int)(PyArray_STRIDES(in_obj)[0] / PyArray_ITEMSIZE(in_obj));
        odist = (int)(PyArray_STRIDES(out_obj)[0] / PyArray_ITEMSIZE(out_obj));
    }


    // NB: For real FFT the real array won't have flags.c_contiguous set, because of how
    // Numpy interprets the padding + slicing. Not sure if this is a good thing?
    // In any case we only assert contiguity of the complex array here.

    if (PyArray_DESCR(in_obj)->type_num == NPY_DOUBLE)
    {
        assert_compatible_dtype(in_obj, double);
        assert_compatible_dtype(out_obj, double_complex);

        assert(PyArray_IS_C_CONTIGUOUS(out_obj));

        plan = fftw_plan_many_dft_r2c(3, dims_in, howmany,
                                      (double *)indata, NULL,
                                      istride, idist,
                                      (fftw_complex *)outdata, NULL,
                                      ostride, odist,
                                      flags);
    }
    else if (PyArray_DESCR(out_obj)->type_num == NPY_DOUBLE)
    {
        assert_compatible_dtype(in_obj, double_complex);
        assert_compatible_dtype(out_obj, double);

        assert(PyArray_IS_C_CONTIGUOUS(in_obj));

        plan = fftw_plan_many_dft_c2r(3, dims_out, howmany,
                                      (fftw_complex *)indata, NULL,
                                      istride, idist,
                                      (double *)outdata, NULL,
                                      ostride, odist,
                                      flags);
    }
    else
    {
        assert_compatible_dtype(in_obj, double_complex);
        assert_compatible_dtype(out_obj, double_complex);

        assert(PyArray_IS_C_CONTIGUOUS(in_obj));
        assert(PyArray_IS_C_CONTIGUOUS(out_obj));

        plan = fftw_plan_many_dft(3, dims_out, howmany,
                                  (fftw_complex *)indata, NULL,
                                  istride, idist,
                                  (fftw_complex *)outdata, NULL,
                                  ostride, odist,
                                  sign, flags);
    }

    return PyLong_FromVoidPtr((void*)plan);
}


static inline bool chk_np_array_ro(PyArrayObject* arr, int expected_typenum)
{
    return arr != NULL && PyArray_Check(arr) &&
           PyArray_ISCARRAY_RO(arr) &&
           PyArray_TYPE(arr) == expected_typenum;
}

static inline bool chk_np_array_rw(PyArrayObject* arr, int expected_typenum)
{
    return arr != NULL && PyArray_Check(arr) &&
           PyArray_ISCARRAY(arr) &&
           PyArray_TYPE(arr) == expected_typenum;
}

static inline void pw_insert_and_fixup(
    int nG,
    int nQ,
    const double_complex* __restrict c_G,
    const npy_int32* __restrict Q_G,
    double_complex* __restrict tmp_Q,
    bool is_real,
    int N0,
    int N1,
    int N2_Q)
{
    int Q1 = 0;
    for (int G = 0; G < nG; G++) {
        const int Q2 = Q_G[G];
        for (; Q1 < Q2; Q1++)
            tmp_Q[Q1] = double_complex(0.0, 0.0);
        tmp_Q[Q1++] = c_G[G];
    }
    for (; Q1 < nQ; Q1++)
        tmp_Q[Q1] = double_complex(0.0, 0.0);

    if (is_real) {
        const int hx = N0 / 2 - 1;
        const int hy = N1 / 2 - 1;
        const int stride_i = N1 * N2_Q;
        if (hy > 0) {
            for (int j = 1; j <= hy; j++) {
                tmp_Q[(N1 - j) * N2_Q] = std::conj(tmp_Q[j * N2_Q]);
            }
        }
        if (hx > 0) {
            for (int i = 1; i <= hx; i++) {
                tmp_Q[(N0 - i) * stride_i] = std::conj(tmp_Q[i * stride_i]);
            }
        }
        if (hx > 0 && hy > 0) {
            for (int i = 1; i <= hx; i++) {
                double_complex* row_pos = tmp_Q + i * stride_i;
                double_complex* row_neg = tmp_Q + (N0 - i) * stride_i;
                for (int j = 1; j <= hy; j++) {
                    row_pos[(N1 - j) * N2_Q] = std::conj(row_neg[j * N2_Q]);
                    row_neg[(N1 - j) * N2_Q] = std::conj(row_pos[j * N2_Q]);
                }
            }
        }
    }
}

static PyObject* fftw_pw_apply_local_potential(PyObject* args)
{
    PyObject* ifft_plan_obj;
    PyObject* fft_plan_obj;
    PyArrayObject* psit_bG_obj;
    PyArrayObject* out_bG_obj;
    PyArrayObject* Q_G_obj;
    PyArrayObject* ekin_G_obj;
    PyArrayObject* vt_R_obj;
    PyArrayObject* tmp_Q_obj;
    int is_real;
    int is_batched;

    if (!PyArg_ParseTuple(args, "OOOOOOOOii",
                          &ifft_plan_obj, &fft_plan_obj,
                          &psit_bG_obj, &out_bG_obj,
                          &Q_G_obj, &ekin_G_obj,
                          &vt_R_obj, &tmp_Q_obj,
                          &is_real, &is_batched)) {
        return NULL;
    }

    if (!chk_np_array_ro(psit_bG_obj, NPY_CDOUBLE) ||
        !chk_np_array_rw(out_bG_obj, NPY_CDOUBLE) ||
        !chk_np_array_ro(Q_G_obj, NPY_INT32) ||
        !chk_np_array_ro(ekin_G_obj, NPY_DOUBLE) ||
        !chk_np_array_rw(tmp_Q_obj, NPY_CDOUBLE) ||
        vt_R_obj == NULL || !PyArray_Check(vt_R_obj) ||
        !PyArray_ISCARRAY_RO(vt_R_obj) ||
        (PyArray_TYPE(vt_R_obj) != NPY_DOUBLE &&
         PyArray_TYPE(vt_R_obj) != NPY_CDOUBLE)) {
        PyErr_SetString(PyExc_TypeError,
                        "Invalid array type or contiguity for fused PW apply.");
        return NULL;
    }

    const int psit_ndim = PyArray_NDIM(psit_bG_obj);
    if ((psit_ndim != 1 && psit_ndim != 2) ||
        PyArray_NDIM(out_bG_obj) != psit_ndim ||
        PyArray_NDIM(vt_R_obj) != 3 ||
        PyArray_NDIM(tmp_Q_obj) < 3) {
        PyErr_SetString(PyExc_ValueError, "Unexpected array dimensions.");
        return NULL;
    }

    const int nbands = (psit_ndim == 1) ? 1 : (int)PyArray_DIM(psit_bG_obj, 0);
    const int nG = (psit_ndim == 1) ? (int)PyArray_DIM(psit_bG_obj, 0)
                                    : (int)PyArray_DIM(psit_bG_obj, 1);
    const int out_nbands = (psit_ndim == 1) ? 1 : (int)PyArray_DIM(out_bG_obj, 0);
    const int out_nG = (psit_ndim == 1) ? (int)PyArray_DIM(out_bG_obj, 0)
                                        : (int)PyArray_DIM(out_bG_obj, 1);
    if (nbands != out_nbands || nG != out_nG ||
        PyArray_SIZE(Q_G_obj) != nG ||
        PyArray_SIZE(ekin_G_obj) != nG) {
        PyErr_SetString(PyExc_ValueError, "Mismatched PW array sizes.");
        return NULL;
    }
    if (nbands == 0) {
        Py_RETURN_NONE;
    }

    const int N0 = (int)PyArray_DIM(vt_R_obj, 0);
    const int N1 = (int)PyArray_DIM(vt_R_obj, 1);
    const int N2 = (int)PyArray_DIM(vt_R_obj, 2);
    const int q_off = PyArray_NDIM(tmp_Q_obj) - 3;
    const int Q0 = (int)PyArray_DIM(tmp_Q_obj, q_off + 0);
    const int Q1 = (int)PyArray_DIM(tmp_Q_obj, q_off + 1);
    const int N2_Q = (int)PyArray_DIM(tmp_Q_obj, q_off + 2);
    if (Q0 != N0 || Q1 != N1 || N2_Q != (is_real ? (N2 / 2 + 1) : N2)) {
        PyErr_SetString(PyExc_ValueError, "Mismatched grid shapes.");
        return NULL;
    }
    if (is_batched && (PyArray_NDIM(tmp_Q_obj) < 4 || nbands > PyArray_DIM(tmp_Q_obj, 0))) {
        PyErr_SetString(PyExc_ValueError, "Batch exceeds tmp_Q capacity.");
        return NULL;
    }

    fftw_plan ifft_plan = (fftw_plan)PyLong_AsVoidPtr(ifft_plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    fftw_plan fft_plan = (fftw_plan)PyLong_AsVoidPtr(fft_plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (ifft_plan == NULL || fft_plan == NULL) {
        PyErr_SetString(PyExc_ValueError, "NULL FFTW plan.");
        return NULL;
    }

    const double_complex* psit_base = (const double_complex*)PyArray_DATA(psit_bG_obj);
    double_complex* out_base = (double_complex*)PyArray_DATA(out_bG_obj);
    const npy_int32* Q_G = (const npy_int32*)PyArray_DATA(Q_G_obj);
    const double* ekin_G = (const double*)PyArray_DATA(ekin_G_obj);
    double_complex* tmp_Q_base = (double_complex*)PyArray_DATA(tmp_Q_obj);

    const bool vt_is_real = (PyArray_TYPE(vt_R_obj) == NPY_DOUBLE);
    if (is_real && !vt_is_real) {
        PyErr_SetString(PyExc_TypeError,
                        "Complex vt_R is incompatible with real wavefunctions.");
        return NULL;
    }
    const double* vt_real = vt_is_real ? (const double*)PyArray_DATA(vt_R_obj) : NULL;
    const double_complex* vt_cplx = vt_is_real ? NULL : (const double_complex*)PyArray_DATA(vt_R_obj);

    const int nQ_1band = N0 * N1 * N2_Q;
    const int nrows_2d = N0 * N1;
    const int row_stride = 2 * N2_Q;
    const size_t nR = (size_t)N0 * N1 * N2;
    const double scale = 1.0 / (double)nR;

    auto mul_vt = [&](double_complex* band_Q) {
        if (is_real) {
            double* r_ptr = (double*)band_Q;
            if (vt_is_real) {
                for (int row = 0; row < nrows_2d; row++) {
                    double* __restrict r = r_ptr + (size_t)row * row_stride;
                    const double* __restrict v = vt_real + (size_t)row * N2;
                    for (int k = 0; k < N2; k++)
                        r[k] *= v[k];
                }
            }
        } else {
            if (vt_is_real) {
                for (size_t i = 0; i < nR; i++)
                    band_Q[i] *= vt_real[i];
            } else {
                for (size_t i = 0; i < nR; i++)
                    band_Q[i] *= vt_cplx[i];
            }
        }
    };

    if (!is_batched) {
        for (int b = 0; b < nbands; b++) {
            const double_complex* psit_G = psit_base + (size_t)b * nG;
            double_complex* out_G = out_base + (size_t)b * nG;
            pw_insert_and_fixup(nG, nQ_1band, psit_G, Q_G, tmp_Q_base,
                                is_real != 0, N0, N1, N2_Q);
            fftw_execute(ifft_plan);
            mul_vt(tmp_Q_base);
            fftw_execute(fft_plan);
            for (int g = 0; g < nG; g++) {
                out_G[g] = psit_G[g] * ekin_G[g] + scale * tmp_Q_base[Q_G[g]];
            }
        }
    } else {
        for (int b = 0; b < nbands; b++) {
            pw_insert_and_fixup(nG, nQ_1band,
                                psit_base + (size_t)b * nG,
                                Q_G,
                                tmp_Q_base + (size_t)b * nQ_1band,
                                is_real != 0, N0, N1, N2_Q);
        }
        fftw_execute(ifft_plan);
        for (int b = 0; b < nbands; b++) {
            mul_vt(tmp_Q_base + (size_t)b * nQ_1band);
        }
        fftw_execute(fft_plan);
        for (int b = 0; b < nbands; b++) {
            const double_complex* psit_G = psit_base + (size_t)b * nG;
            double_complex* out_G = out_base + (size_t)b * nG;
            const double_complex* band_Q = tmp_Q_base + (size_t)b * nQ_1band;
            for (int g = 0; g < nG; g++) {
                out_G[g] = psit_G[g] * ekin_G[g] + scale * band_Q[Q_G[g]];
            }
        }
    }

    Py_RETURN_NONE;
}

struct PrunedPWApplyPlan {
    int N0 = 0;
    int N1 = 0;
    int N2 = 0;
    int N2_Q = 0;
    int nG = 0;
    bool is_real = false;

    int n_pencils = 0;
    int pencil_stride = 0;
    int kz1_off = 0;
    int n_kz1 = 0;
    int kz2_off = 0;
    int n_kz2 = 0;

    std::vector<int32_t> pencil_slab_off;
    std::vector<int32_t> g_pencil_off;
    std::vector<int32_t> mirror_src_g;
    std::vector<int32_t> mirror_dst_off;

    double_complex* pencils = nullptr;
    double_complex* slab = nullptr;
    double* real_slab = nullptr;

    fftw_plan x_ifft = nullptr;
    fftw_plan x_fft = nullptr;
    fftw_plan y_ifft_1 = nullptr;
    fftw_plan y_fft_1 = nullptr;
    fftw_plan y_ifft_2 = nullptr;
    fftw_plan y_fft_2 = nullptr;
    fftw_plan z_ifft = nullptr;
    fftw_plan z_fft = nullptr;

    ~PrunedPWApplyPlan() {
        if (x_ifft) fftw_destroy_plan(x_ifft);
        if (x_fft) fftw_destroy_plan(x_fft);
        if (y_ifft_1) fftw_destroy_plan(y_ifft_1);
        if (y_fft_1) fftw_destroy_plan(y_fft_1);
        if (y_ifft_2) fftw_destroy_plan(y_ifft_2);
        if (y_fft_2) fftw_destroy_plan(y_fft_2);
        if (z_ifft) fftw_destroy_plan(z_ifft);
        if (z_fft) fftw_destroy_plan(z_fft);
        if (pencils) fftw_free(pencils);
        if (slab) fftw_free(slab);
        if (real_slab) fftw_free(real_slab);
    }
};

static inline void pruned_pw_apply_band(
    const PrunedPWApplyPlan* plan,
    const double_complex* __restrict psit_G,
    double_complex* __restrict out_G,
    const double* __restrict ekin_G,
    const double* __restrict vt_real,
    const double_complex* __restrict vt_cplx,
    double_complex* __restrict pencils,
    double_complex* __restrict slab,
    double* __restrict real_slab)
{
    const int N0 = plan->N0;
    const int N1 = plan->N1;
    const int N2 = plan->N2;
    const int N2_Q = plan->N2_Q;
    const int nG = plan->nG;
    const int n_pencils = plan->n_pencils;
    const int pencil_stride = plan->pencil_stride;
    const size_t n12_q = (size_t)N1 * N2_Q;
    const size_t n12_r = (size_t)N1 * N2;
    const double scale = 1.0 / (double)((size_t)N0 * n12_r);
    const int32_t* __restrict g_off = plan->g_pencil_off.data();
    const int32_t* __restrict p_slab = plan->pencil_slab_off.data();

    // 1. Zero active pencil buffer and scatter PW coefficients (+ Gamma mirrors)
    std::memset(pencils, 0, sizeof(double_complex) * (size_t)N0 * pencil_stride);
    for (int g = 0; g < nG; g++) {
        pencils[g_off[g]] = psit_G[g];
    }
    const int n_mirrors = (int)plan->mirror_src_g.size();
    if (n_mirrors > 0) {
        const int32_t* __restrict m_src = plan->mirror_src_g.data();
        const int32_t* __restrict m_dst = plan->mirror_dst_off.data();
        for (int m = 0; m < n_mirrors; m++) {
            pencils[m_dst[m]] = std::conj(psit_G[m_src[m]]);
        }
    }

    // 2. Inverse 1D FFT along x over active (ky, kz) pencils only
    fftw_execute_dft(plan->x_ifft,
                     reinterpret_cast<fftw_complex*>(pencils),
                     reinterpret_cast<fftw_complex*>(pencils));

    // 3. Fused L2-resident x-slab loop: y-IFFT -> z-IFFT -> mul vt -> z-FFT -> y-FFT
    const bool is_real = plan->is_real;
    const bool vt_is_real = (vt_real != nullptr);
    const int kz1_off = plan->kz1_off;
    const int kz2_off = plan->kz2_off;
    const bool has_y1 = (plan->y_ifft_1 != nullptr);
    const bool has_y2 = (plan->y_ifft_2 != nullptr);

    for (int x = 0; x < N0; x++) {
        double_complex* __restrict px = pencils + (size_t)x * pencil_stride;
        std::memset(slab, 0, sizeof(double_complex) * n12_q);
        for (int p = 0; p < n_pencils; p++) {
            slab[p_slab[p]] = px[p];
        }

        if (has_y1) {
            fftw_execute_dft(plan->y_ifft_1,
                             reinterpret_cast<fftw_complex*>(slab + kz1_off),
                             reinterpret_cast<fftw_complex*>(slab + kz1_off));
        }
        if (has_y2) {
            fftw_execute_dft(plan->y_ifft_2,
                             reinterpret_cast<fftw_complex*>(slab + kz2_off),
                             reinterpret_cast<fftw_complex*>(slab + kz2_off));
        }

        if (is_real) {
            fftw_execute_dft_c2r(plan->z_ifft,
                                 reinterpret_cast<fftw_complex*>(slab),
                                 real_slab);
            const double* __restrict vx = vt_real + (size_t)x * n12_r;
            for (size_t k = 0; k < n12_r; k++) {
                real_slab[k] *= vx[k];
            }
            fftw_execute_dft_r2c(plan->z_fft,
                                 real_slab,
                                 reinterpret_cast<fftw_complex*>(slab));
        } else {
            fftw_execute_dft(plan->z_ifft,
                             reinterpret_cast<fftw_complex*>(slab),
                             reinterpret_cast<fftw_complex*>(slab));
            if (vt_is_real) {
                const double* __restrict vx = vt_real + (size_t)x * n12_r;
                for (size_t k = 0; k < n12_r; k++) {
                    slab[k] *= vx[k];
                }
            } else {
                const double_complex* __restrict vx = vt_cplx + (size_t)x * n12_r;
                for (size_t k = 0; k < n12_r; k++) {
                    slab[k] *= vx[k];
                }
            }
            fftw_execute_dft(plan->z_fft,
                             reinterpret_cast<fftw_complex*>(slab),
                             reinterpret_cast<fftw_complex*>(slab));
        }

        if (has_y1) {
            fftw_execute_dft(plan->y_fft_1,
                             reinterpret_cast<fftw_complex*>(slab + kz1_off),
                             reinterpret_cast<fftw_complex*>(slab + kz1_off));
        }
        if (has_y2) {
            fftw_execute_dft(plan->y_fft_2,
                             reinterpret_cast<fftw_complex*>(slab + kz2_off),
                             reinterpret_cast<fftw_complex*>(slab + kz2_off));
        }

        for (int p = 0; p < n_pencils; p++) {
            px[p] = slab[p_slab[p]];
        }
    }

    // 4. Forward 1D FFT along x over active (ky, kz) pencils only
    fftw_execute_dft(plan->x_fft,
                     reinterpret_cast<fftw_complex*>(pencils),
                     reinterpret_cast<fftw_complex*>(pencils));

    // 5. Extract PW output and add kinetic term (safe when out_G == psit_G)
    for (int g = 0; g < nG; g++) {
        out_G[g] = psit_G[g] * ekin_G[g] + scale * pencils[g_off[g]];
    }
}

PyObject* FFTWPrunedPWPlan(PyObject* self, PyObject* args)
{
    PyArrayObject* Q_G_obj;
    int N0, N1, N2, is_real;
    unsigned int flags;
    if (!PyArg_ParseTuple(args, "OiiiiI",
                          &Q_G_obj, &N0, &N1, &N2, &is_real, &flags)) {
        return NULL;
    }
    if (!chk_np_array_ro(Q_G_obj, NPY_INT32) || PyArray_NDIM(Q_G_obj) != 1) {
        PyErr_SetString(PyExc_TypeError, "Q_G must be a contiguous 1D int32 array.");
        return NULL;
    }
    const int nG = (int)PyArray_SIZE(Q_G_obj);
    const int N2_Q = is_real ? (N2 / 2 + 1) : N2;
    if (N0 < 4 || N1 < 4 || N2 < 4 || nG <= 0) {
        return PyLong_FromLong(0);
    }
    const size_t nR = (size_t)N0 * N1 * N2;
    if (nR < 4096) {
        return PyLong_FromLong(0);
    }
    const int nQ = N0 * N1 * N2_Q;
    const npy_int32* Q_G = (const npy_int32*)PyArray_DATA(Q_G_obj);

    std::vector<int32_t> pencil_map((size_t)N1 * N2_Q, -1);
    int prev_q = -1;
    for (int g = 0; g < nG; g++) {
        const int q = (int)Q_G[g];
        if (q < 0 || q >= nQ || q <= prev_q) {
            return PyLong_FromLong(0);
        }
        prev_q = q;
        const int i2 = q % N2_Q;
        const int i1 = (q / N2_Q) % N1;
        pencil_map[(size_t)i1 * N2_Q + i2] = 1;
    }

    struct MirrorTmp {
        int src_g;
        int ti0;
        int ti1;
    };
    std::vector<MirrorTmp> mirror_tmp;
    if (is_real) {
        const int hx = N0 / 2 - 1;
        const int hy = N1 / 2 - 1;
        std::vector<int> z0_g((size_t)N0 * N1, -1);
        for (int g = 0; g < nG; g++) {
            const int q = (int)Q_G[g];
            if ((q % N2_Q) == 0) {
                const int t = q / N2_Q;
                const int i1 = t % N1;
                const int i0 = t / N1;
                z0_g[(size_t)i0 * N1 + i1] = g;
            }
        }
        auto add_mirror = [&](int si0, int si1, int ti0, int ti1) -> bool {
            const int sg = z0_g[(size_t)si0 * N1 + si1];
            const int tg = z0_g[(size_t)ti0 * N1 + ti1];
            if (tg >= 0) {
                return false;
            }
            if (sg >= 0) {
                pencil_map[(size_t)ti1 * N2_Q + 0] = 1;
                mirror_tmp.push_back({sg, ti0, ti1});
            }
            return true;
        };
        if (hy > 0) {
            for (int j = 1; j <= hy; j++) {
                if (!add_mirror(0, j, 0, N1 - j))
                    return PyLong_FromLong(0);
            }
        }
        if (hx > 0) {
            for (int i = 1; i <= hx; i++) {
                if (!add_mirror(i, 0, N0 - i, 0))
                    return PyLong_FromLong(0);
            }
        }
        if (hx > 0 && hy > 0) {
            for (int i = 1; i <= hx; i++) {
                for (int j = 1; j <= hy; j++) {
                    if (!add_mirror(N0 - i, j, i, N1 - j))
                        return PyLong_FromLong(0);
                    if (!add_mirror(i, j, N0 - i, N1 - j))
                        return PyLong_FromLong(0);
                }
            }
        }
    }

    std::vector<int32_t> pencil_slab_off;
    std::vector<unsigned char> kz_active(N2_Q, 0);
    int n_pencils = 0;
    for (int i1 = 0; i1 < N1; i1++) {
        for (int i2 = 0; i2 < N2_Q; i2++) {
            const size_t idx = (size_t)i1 * N2_Q + i2;
            if (pencil_map[idx] >= 0) {
                pencil_map[idx] = n_pencils++;
                pencil_slab_off.push_back((int32_t)idx);
                kz_active[i2] = 1;
            }
        }
    }
    if (n_pencils <= 0) {
        return PyLong_FromLong(0);
    }

    int kz1_off = 0, n_kz1 = 0, kz2_off = 0, n_kz2 = 0;
    if (is_real) {
        int last_kz = -1;
        for (int k = 0; k < N2_Q; k++) {
            if (kz_active[k]) last_kz = k;
        }
        kz1_off = 0;
        n_kz1 = last_kz + 1;
    } else {
        int first_a = -1, last_a = -1;
        for (int k = 0; k < N2; k++) {
            if (kz_active[k]) {
                if (first_a < 0) first_a = k;
                last_a = k;
            }
        }
        int best_single = (first_a >= 0) ? (last_a - first_a + 1) : 0;

        // Find largest contiguous inactive gap inside [0, N2)
        int max_gap = 0, gap_s = 0, gap_e = 0;
        int cur_s = -1;
        for (int k = 0; k < N2; k++) {
            if (!kz_active[k]) {
                if (cur_s < 0) cur_s = k;
            } else if (cur_s >= 0) {
                if (k - cur_s > max_gap) {
                    max_gap = k - cur_s;
                    gap_s = cur_s;
                    gap_e = k;
                }
                cur_s = -1;
            }
        }
        if (cur_s >= 0 && (N2 - cur_s) > max_gap) {
            max_gap = N2 - cur_s;
            gap_s = cur_s;
            gap_e = N2;
        }
        int best_wrap = N2 - max_gap;
        if (best_single <= best_wrap) {
            kz1_off = first_a;
            n_kz1 = best_single;
        } else {
            if (gap_s > 0) {
                kz1_off = 0;
                n_kz1 = gap_s;
            }
            if (gap_e < N2) {
                if (n_kz1 == 0) {
                    kz1_off = gap_e;
                    n_kz1 = N2 - gap_e;
                } else {
                    kz2_off = gap_e;
                    n_kz2 = N2 - gap_e;
                }
            }
        }
    }

    // Profitability & memory bound check
    const double full_work = is_real
        ? (2.0 * (double)N0 * N1 * N2_Q + 0.5 * (double)N0 * N1 * N2)
        : (3.0 * (double)N0 * N1 * N2);
    const double pruned_work =
        (double)n_pencils * N0 +
        (double)N0 * (n_kz1 + n_kz2) * N1 +
        (is_real ? 0.5 : 1.0) * (double)N0 * N1 * N2;
    if (pruned_work >= 0.95 * full_work) {
        return PyLong_FromLong(0);
    }

    // Avoid power-of-2 row stride cache-set conflicts
    const int pencil_stride = ((n_pencils % 16) == 0) ? (n_pencils + 1) : n_pencils;
    const size_t pencils_bytes = sizeof(double_complex) * (size_t)N0 * pencil_stride;
    const size_t slab_bytes = sizeof(double_complex) * (size_t)N1 * N2_Q +
                              (is_real ? sizeof(double) * (size_t)N1 * N2 : 0);
    if (pencils_bytes > (size_t)64 * 1024 * 1024 ||
        slab_bytes > (size_t)16 * 1024 * 1024) {
        return PyLong_FromLong(0);
    }

    PrunedPWApplyPlan* plan = new PrunedPWApplyPlan();
    plan->N0 = N0;
    plan->N1 = N1;
    plan->N2 = N2;
    plan->N2_Q = N2_Q;
    plan->nG = nG;
    plan->is_real = (is_real != 0);
    plan->n_pencils = n_pencils;
    plan->pencil_stride = pencil_stride;
    plan->kz1_off = kz1_off;
    plan->n_kz1 = n_kz1;
    plan->kz2_off = kz2_off;
    plan->n_kz2 = n_kz2;
    plan->pencil_slab_off = std::move(pencil_slab_off);

    plan->g_pencil_off.resize(nG);
    for (int g = 0; g < nG; g++) {
        const int q = (int)Q_G[g];
        const int i2 = q % N2_Q;
        const int t = q / N2_Q;
        const int i1 = t % N1;
        const int i0 = t / N1;
        const int p = pencil_map[(size_t)i1 * N2_Q + i2];
        plan->g_pencil_off[g] = i0 * pencil_stride + p;
    }

    plan->mirror_src_g.reserve(mirror_tmp.size());
    plan->mirror_dst_off.reserve(mirror_tmp.size());
    for (const auto& m : mirror_tmp) {
        const int p = pencil_map[(size_t)m.ti1 * N2_Q + 0];
        plan->mirror_src_g.push_back(m.src_g);
        plan->mirror_dst_off.push_back(m.ti0 * pencil_stride + p);
    }

    plan->pencils = reinterpret_cast<double_complex*>(
        fftw_alloc_complex((size_t)N0 * pencil_stride));
    plan->slab = reinterpret_cast<double_complex*>(
        fftw_alloc_complex((size_t)N1 * N2_Q));
    if (is_real) {
        plan->real_slab = fftw_alloc_real((size_t)N1 * N2);
    }
    if (!plan->pencils || !plan->slab || (is_real && !plan->real_slab)) {
        delete plan;
        return PyErr_NoMemory();
    }

    const unsigned int y1_flags = flags | ((kz1_off % 4 != 0) ? FFTW_UNALIGNED : 0u);
    const unsigned int y2_flags = flags | ((kz2_off % 4 != 0) ? FFTW_UNALIGNED : 0u);

    plan->x_ifft = fftw_plan_many_dft(
        1, &N0, n_pencils,
        reinterpret_cast<fftw_complex*>(plan->pencils), NULL, pencil_stride, 1,
        reinterpret_cast<fftw_complex*>(plan->pencils), NULL, pencil_stride, 1,
        FFTW_BACKWARD, flags);
    plan->x_fft = fftw_plan_many_dft(
        1, &N0, n_pencils,
        reinterpret_cast<fftw_complex*>(plan->pencils), NULL, pencil_stride, 1,
        reinterpret_cast<fftw_complex*>(plan->pencils), NULL, pencil_stride, 1,
        FFTW_FORWARD, flags);

    if (n_kz1 > 0) {
        plan->y_ifft_1 = fftw_plan_many_dft(
            1, &N1, n_kz1,
            reinterpret_cast<fftw_complex*>(plan->slab + kz1_off), NULL, N2_Q, 1,
            reinterpret_cast<fftw_complex*>(plan->slab + kz1_off), NULL, N2_Q, 1,
            FFTW_BACKWARD, y1_flags);
        plan->y_fft_1 = fftw_plan_many_dft(
            1, &N1, n_kz1,
            reinterpret_cast<fftw_complex*>(plan->slab + kz1_off), NULL, N2_Q, 1,
            reinterpret_cast<fftw_complex*>(plan->slab + kz1_off), NULL, N2_Q, 1,
            FFTW_FORWARD, y1_flags);
    }
    if (n_kz2 > 0) {
        plan->y_ifft_2 = fftw_plan_many_dft(
            1, &N1, n_kz2,
            reinterpret_cast<fftw_complex*>(plan->slab + kz2_off), NULL, N2_Q, 1,
            reinterpret_cast<fftw_complex*>(plan->slab + kz2_off), NULL, N2_Q, 1,
            FFTW_BACKWARD, y2_flags);
        plan->y_fft_2 = fftw_plan_many_dft(
            1, &N1, n_kz2,
            reinterpret_cast<fftw_complex*>(plan->slab + kz2_off), NULL, N2_Q, 1,
            reinterpret_cast<fftw_complex*>(plan->slab + kz2_off), NULL, N2_Q, 1,
            FFTW_FORWARD, y2_flags);
    }

    if (is_real) {
        plan->z_ifft = fftw_plan_many_dft_c2r(
            1, &N2, N1,
            reinterpret_cast<fftw_complex*>(plan->slab), NULL, 1, N2_Q,
            plan->real_slab, NULL, 1, N2,
            flags);
        plan->z_fft = fftw_plan_many_dft_r2c(
            1, &N2, N1,
            plan->real_slab, NULL, 1, N2,
            reinterpret_cast<fftw_complex*>(plan->slab), NULL, 1, N2_Q,
            flags);
    } else {
        plan->z_ifft = fftw_plan_many_dft(
            1, &N2, N1,
            reinterpret_cast<fftw_complex*>(plan->slab), NULL, 1, N2,
            reinterpret_cast<fftw_complex*>(plan->slab), NULL, 1, N2,
            FFTW_BACKWARD, flags);
        plan->z_fft = fftw_plan_many_dft(
            1, &N2, N1,
            reinterpret_cast<fftw_complex*>(plan->slab), NULL, 1, N2,
            reinterpret_cast<fftw_complex*>(plan->slab), NULL, 1, N2,
            FFTW_FORWARD, flags);
    }

    if (!plan->x_ifft || !plan->x_fft || !plan->z_ifft || !plan->z_fft ||
        (n_kz1 > 0 && (!plan->y_ifft_1 || !plan->y_fft_1)) ||
        (n_kz2 > 0 && (!plan->y_ifft_2 || !plan->y_fft_2))) {
        delete plan;
        return PyLong_FromLong(0);
    }

    return PyLong_FromVoidPtr((void*)plan);
}

PyObject* FFTWPrunedPWApply(PyObject* self, PyObject* args)
{
    PyObject* plan_obj;
    PyArrayObject* psit_bG_obj;
    PyArrayObject* out_bG_obj;
    PyArrayObject* ekin_G_obj;
    PyArrayObject* vt_R_obj;

    if (!PyArg_ParseTuple(args, "OOOOO",
                          &plan_obj, &psit_bG_obj, &out_bG_obj,
                          &ekin_G_obj, &vt_R_obj)) {
        return NULL;
    }

    PrunedPWApplyPlan* plan = (PrunedPWApplyPlan*)PyLong_AsVoidPtr(plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (plan == NULL) {
        PyErr_SetString(PyExc_ValueError, "NULL PrunedPWApplyPlan.");
        return NULL;
    }

    if (!chk_np_array_ro(psit_bG_obj, NPY_CDOUBLE) ||
        !chk_np_array_rw(out_bG_obj, NPY_CDOUBLE) ||
        !chk_np_array_ro(ekin_G_obj, NPY_DOUBLE) ||
        vt_R_obj == NULL || !PyArray_Check(vt_R_obj) ||
        !PyArray_ISCARRAY_RO(vt_R_obj) ||
        (PyArray_TYPE(vt_R_obj) != NPY_DOUBLE &&
         PyArray_TYPE(vt_R_obj) != NPY_CDOUBLE)) {
        PyErr_SetString(PyExc_TypeError,
                        "Invalid array type or contiguity for pruned PW apply.");
        return NULL;
    }

    const int psit_ndim = PyArray_NDIM(psit_bG_obj);
    if ((psit_ndim != 1 && psit_ndim != 2) ||
        PyArray_NDIM(out_bG_obj) != psit_ndim ||
        PyArray_NDIM(vt_R_obj) != 3) {
        PyErr_SetString(PyExc_ValueError, "Unexpected array dimensions.");
        return NULL;
    }

    const int nbands = (psit_ndim == 1) ? 1 : (int)PyArray_DIM(psit_bG_obj, 0);
    const int nG = (psit_ndim == 1) ? (int)PyArray_DIM(psit_bG_obj, 0)
                                    : (int)PyArray_DIM(psit_bG_obj, 1);
    const int out_nbands = (psit_ndim == 1) ? 1 : (int)PyArray_DIM(out_bG_obj, 0);
    const int out_nG = (psit_ndim == 1) ? (int)PyArray_DIM(out_bG_obj, 0)
                                        : (int)PyArray_DIM(out_bG_obj, 1);
    if (nbands != out_nbands || nG != out_nG ||
        nG != plan->nG || PyArray_SIZE(ekin_G_obj) != nG ||
        (int)PyArray_DIM(vt_R_obj, 0) != plan->N0 ||
        (int)PyArray_DIM(vt_R_obj, 1) != plan->N1 ||
        (int)PyArray_DIM(vt_R_obj, 2) != plan->N2) {
        PyErr_SetString(PyExc_ValueError, "Mismatched pruned PW apply shapes.");
        return NULL;
    }
    if (nbands == 0) {
        Py_RETURN_NONE;
    }

    const bool vt_is_real = (PyArray_TYPE(vt_R_obj) == NPY_DOUBLE);
    if (plan->is_real && !vt_is_real) {
        PyErr_SetString(PyExc_TypeError,
                        "Complex vt_R is incompatible with real wavefunctions.");
        return NULL;
    }

    const double_complex* psit_base = (const double_complex*)PyArray_DATA(psit_bG_obj);
    double_complex* out_base = (double_complex*)PyArray_DATA(out_bG_obj);
    const double* ekin_G = (const double*)PyArray_DATA(ekin_G_obj);
    const double* vt_real = vt_is_real ? (const double*)PyArray_DATA(vt_R_obj) : nullptr;
    const double_complex* vt_cplx = vt_is_real ? nullptr : (const double_complex*)PyArray_DATA(vt_R_obj);

#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    if (nbands > 1 && max_threads > 1) {
        const int nthreads = std::min(nbands, max_threads);
        bool alloc_ok = true;
        #pragma omp parallel num_threads(nthreads) reduction(&&:alloc_ok)
        {
            const int tid = omp_get_thread_num();
            double_complex* t_pencils = (tid == 0)
                ? plan->pencils
                : reinterpret_cast<double_complex*>(
                      fftw_alloc_complex((size_t)plan->N0 * plan->pencil_stride));
            double_complex* t_slab = (tid == 0)
                ? plan->slab
                : reinterpret_cast<double_complex*>(
                      fftw_alloc_complex((size_t)plan->N1 * plan->N2_Q));
            double* t_real = (!plan->is_real)
                ? nullptr
                : ((tid == 0)
                       ? plan->real_slab
                       : fftw_alloc_real((size_t)plan->N1 * plan->N2));
            bool ok = (t_pencils != nullptr && t_slab != nullptr &&
                       (!plan->is_real || t_real != nullptr));
            alloc_ok = ok;
            #pragma omp for schedule(static)
            for (int b = 0; b < nbands; b++) {
                if (ok) {
                    pruned_pw_apply_band(
                        plan,
                        psit_base + (size_t)b * nG,
                        out_base + (size_t)b * nG,
                        ekin_G, vt_real, vt_cplx,
                        t_pencils, t_slab, t_real);
                }
            }
            if (tid != 0) {
                if (t_pencils) fftw_free(t_pencils);
                if (t_slab) fftw_free(t_slab);
                if (t_real) fftw_free(t_real);
            }
        }
        if (!alloc_ok) {
            return PyErr_NoMemory();
        }
        Py_RETURN_NONE;
    }
#endif

    for (int b = 0; b < nbands; b++) {
        pruned_pw_apply_band(
            plan,
            psit_base + (size_t)b * nG,
            out_base + (size_t)b * nG,
            ekin_G, vt_real, vt_cplx,
            plan->pencils, plan->slab, plan->real_slab);
    }

    Py_RETURN_NONE;
}

PyObject* FFTWPrunedPWDestroy(PyObject* self, PyObject* args)
{
    PyObject* plan_obj;
    if (!PyArg_ParseTuple(args, "O", &plan_obj)) {
        return NULL;
    }
    PrunedPWApplyPlan* plan = (PrunedPWApplyPlan*)PyLong_AsVoidPtr(plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    delete plan;
    Py_RETURN_NONE;
}

static PyObject* fftw_pw_abs_square(PyObject* args)
{
    PyObject* ifft_plan_obj;
    PyArrayObject* a_bG_obj;
    PyArrayObject* Q_G_obj;
    PyArrayObject* weights_obj;
    PyArrayObject* tmp_Q_obj;
    PyArrayObject* out_R_obj;
    int is_real;
    int is_batched;

    if (!PyArg_ParseTuple(args, "OOOOOOii",
                          &ifft_plan_obj,
                          &a_bG_obj, &Q_G_obj, &weights_obj,
                          &tmp_Q_obj, &out_R_obj,
                          &is_real, &is_batched)) {
        return NULL;
    }

    if (!chk_np_array_ro(a_bG_obj, NPY_CDOUBLE) ||
        !chk_np_array_ro(Q_G_obj, NPY_INT32) ||
        !chk_np_array_ro(weights_obj, NPY_DOUBLE) ||
        !chk_np_array_rw(tmp_Q_obj, NPY_CDOUBLE) ||
        !chk_np_array_rw(out_R_obj, NPY_DOUBLE)) {
        PyErr_SetString(PyExc_TypeError,
                        "Invalid array type or contiguity for fused PW abs_square.");
        return NULL;
    }

    const int a_ndim = PyArray_NDIM(a_bG_obj);
    if ((a_ndim != 1 && a_ndim != 2) ||
        PyArray_NDIM(out_R_obj) != 3 ||
        PyArray_NDIM(tmp_Q_obj) < 3) {
        PyErr_SetString(PyExc_ValueError, "Unexpected array dimensions.");
        return NULL;
    }

    const int nbands = (a_ndim == 1) ? 1 : (int)PyArray_DIM(a_bG_obj, 0);
    const int nG = (a_ndim == 1) ? (int)PyArray_DIM(a_bG_obj, 0)
                                 : (int)PyArray_DIM(a_bG_obj, 1);
    if (PyArray_SIZE(Q_G_obj) != nG || PyArray_SIZE(weights_obj) != nbands) {
        PyErr_SetString(PyExc_ValueError, "Mismatched PW abs_square sizes.");
        return NULL;
    }
    if (nbands == 0) {
        Py_RETURN_NONE;
    }

    const int N0 = (int)PyArray_DIM(out_R_obj, 0);
    const int N1 = (int)PyArray_DIM(out_R_obj, 1);
    const int N2 = (int)PyArray_DIM(out_R_obj, 2);
    const int q_off = PyArray_NDIM(tmp_Q_obj) - 3;
    const int Q0 = (int)PyArray_DIM(tmp_Q_obj, q_off + 0);
    const int Q1 = (int)PyArray_DIM(tmp_Q_obj, q_off + 1);
    const int N2_Q = (int)PyArray_DIM(tmp_Q_obj, q_off + 2);
    if (Q0 != N0 || Q1 != N1 || N2_Q != (is_real ? (N2 / 2 + 1) : N2)) {
        PyErr_SetString(PyExc_ValueError, "Mismatched grid shapes.");
        return NULL;
    }
    if (is_batched && (PyArray_NDIM(tmp_Q_obj) < 4 || nbands > PyArray_DIM(tmp_Q_obj, 0))) {
        PyErr_SetString(PyExc_ValueError, "Batch exceeds tmp_Q capacity.");
        return NULL;
    }

    fftw_plan ifft_plan = (fftw_plan)PyLong_AsVoidPtr(ifft_plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (ifft_plan == NULL) {
        PyErr_SetString(PyExc_ValueError, "NULL FFTW plan.");
        return NULL;
    }

    const double_complex* a_base = (const double_complex*)PyArray_DATA(a_bG_obj);
    const npy_int32* Q_G = (const npy_int32*)PyArray_DATA(Q_G_obj);
    const double* weights = (const double*)PyArray_DATA(weights_obj);
    double_complex* tmp_Q_base = (double_complex*)PyArray_DATA(tmp_Q_obj);
    double* out_R = (double*)PyArray_DATA(out_R_obj);

    const int nQ_1band = N0 * N1 * N2_Q;
    const int nrows_2d = N0 * N1;
    const int row_stride = 2 * N2_Q;
    const size_t nR = (size_t)N0 * N1 * N2;

    auto accum_density = [&](const double_complex* band_Q, double w) {
        if (is_real) {
            const double* r_ptr = (const double*)band_Q;
            for (int row = 0; row < nrows_2d; row++) {
                const double* __restrict r = r_ptr + (size_t)row * row_stride;
                double* __restrict o = out_R + (size_t)row * N2;
                for (int k = 0; k < N2; k++)
                    o[k] += w * r[k] * r[k];
            }
        } else {
            for (size_t i = 0; i < nR; i++) {
                const double re = band_Q[i].real();
                const double im = band_Q[i].imag();
                out_R[i] += w * (re * re + im * im);
            }
        }
    };

    if (!is_batched) {
        for (int b = 0; b < nbands; b++) {
            const double w = weights[b];
            if (w == 0.0)
                continue;
            pw_insert_and_fixup(nG, nQ_1band,
                                a_base + (size_t)b * nG,
                                Q_G, tmp_Q_base,
                                is_real != 0, N0, N1, N2_Q);
            fftw_execute(ifft_plan);
            accum_density(tmp_Q_base, w);
        }
    } else {
        for (int b = 0; b < nbands; b++) {
            pw_insert_and_fixup(nG, nQ_1band,
                                a_base + (size_t)b * nG,
                                Q_G,
                                tmp_Q_base + (size_t)b * nQ_1band,
                                is_real != 0, N0, N1, N2_Q);
        }
        fftw_execute(ifft_plan);
        for (int b = 0; b < nbands; b++) {
            const double w = weights[b];
            if (w == 0.0)
                continue;
            accum_density(tmp_Q_base + (size_t)b * nQ_1band, w);
        }
    }

    Py_RETURN_NONE;
}


PyObject * FFTWExecute(PyObject *self, PyObject *args)
{
    const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    if (nargs == 10) {
        return fftw_pw_apply_local_potential(args);
    }
    if (nargs == 8) {
        return fftw_pw_abs_square(args);
    }

    PyObject* plan_obj;
    if (!PyArg_ParseTuple(args, "O", &plan_obj))
    {
        return NULL;
    }

    fftw_plan plan = (fftw_plan)PyLong_AsVoidPtr(plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (plan == NULL) {
        PyErr_SetString(PyExc_ValueError, "NULL FFTW plan.");
        return NULL;
    }
    fftw_execute(plan);
    Py_RETURN_NONE;
}


PyObject * FFTWDestroy(PyObject *self, PyObject *args)
{
    PyObject* plan_obj;
    if (!PyArg_ParseTuple(args, "O", &plan_obj))
    {
        return NULL;
    }

    fftw_plan plan = (fftw_plan)PyLong_AsVoidPtr(plan_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (plan != NULL) {
        fftw_destroy_plan(plan);
    }
    Py_RETURN_NONE;
}


PyObject * FFTWExportWisdom(PyObject *self, PyObject *args)
{
    if (!PyArg_ParseTuple(args, "")) {
        return NULL;
    }
    char* wisdom = fftw_export_wisdom_to_string();
    if (wisdom == NULL) {
        return PyUnicode_FromString("");
    }
    PyObject* res = PyUnicode_FromString(wisdom);
    std::free(wisdom);
    return res;
}


PyObject * FFTWImportWisdom(PyObject *self, PyObject *args)
{
    const char* wisdom;
    if (!PyArg_ParseTuple(args, "s", &wisdom)) {
        return NULL;
    }
    int ok = fftw_import_wisdom_from_string(wisdom);
    if (ok) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

#endif // GPAW_WITH_FFTW
