#ifdef GPAW_WITH_FFTW
#include "python_utils.h"
#include <fftw3.h>

#include "gpaw_complex.h"
#include <cassert>
#include <cstddef>
#include <cstdlib>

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
