/*  Copyright (C) 2010-2011 CAMd
 *  Please see the accompanying LICENSE file for further information. */

#include "python_utils.h"
#include "array.h"
#include "extensions.h"
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <cassert>
#include <vector>


PyObject* GG_shuffle(PyObject *self, PyObject *args)
{
    PyArrayObject* G_G_obj;
    int sign;
    PyArrayObject* A_GG_obj;
    PyArrayObject* B_GG_obj;

    // def GG_shuffle(G_G:int32 array, sign:int, A_GG:complex128 array, B_GG:complex128 array)
    if (!PyArg_ParseTuple(args, "OiOO",
                          &G_G_obj, &sign, &A_GG_obj, &B_GG_obj))
        return NULL;

    CHK_ARRAY(G_G_obj);
    // A_GG can be non-contiguous
    assert(PyArray_Check(A_GG_obj));
    CHK_ARRAY(B_GG_obj);

    int nG = PyArray_DIMS(G_G_obj)[0];
    // Check dimensions
    if ((nG != PyArray_DIMS(B_GG_obj)[0]) ||
        (nG != PyArray_DIMS(B_GG_obj)[1]) ||
        (nG != PyArray_DIMS(A_GG_obj)[0]) ||
        (nG != PyArray_DIMS(A_GG_obj)[1]))
     {
         PyErr_SetString(PyExc_TypeError, "Unmatched dimensions at GG_shuffle.");
         return NULL;
     }

    // Check input types
    if ((PyArray_TYPE(B_GG_obj) != NPY_COMPLEX128) ||
        (PyArray_TYPE(A_GG_obj) != NPY_COMPLEX128))
    {
         PyErr_SetString(PyExc_TypeError, "Expected complex arrays.");
         return NULL;
    }

    if (PyArray_TYPE(G_G_obj) != NPY_INT)
    {
         PyErr_SetString(PyExc_TypeError, "G_G expected to be an 32 bit integer array.");
         return NULL;
    }

    if (!PyArray_IS_C_CONTIGUOUS(B_GG_obj))
    {
        PyErr_SetString(PyExc_TypeError, "B_GG need to be c-contiguous.");
        return NULL;
    }

    if (!((sign == 1) || (sign == -1)))
    {
        PyErr_SetString(PyExc_TypeError, "Sign must be 1 or -1.");
        return NULL;
    }

    if (nG == 0)
        Py_RETURN_NONE;

    const npy_int32* G_G = (const npy_int32*)PyArray_DATA(G_G_obj);
    const npy_intp stride0 = PyArray_STRIDES(A_GG_obj)[0];
    const npy_intp stride1 = PyArray_STRIDES(A_GG_obj)[1];

    double_complex* A_GG = (double_complex*)PyArray_DATA(A_GG_obj);
    double_complex* B_GG = (double_complex*)PyArray_DATA(B_GG_obj);

    // Fast path: non-transposed and unit-element inner stride in A_GG
    if (sign == 1 && stride1 == (npy_intp)sizeof(double_complex))
    {
        for (int G0 = 0; G0 < nG; G0++)
        {
            const double_complex* A_row = (const double_complex*)(
                (const char*)A_GG + (npy_intp)G_G[G0] * stride0);
            double_complex* B_row = B_GG + (npy_intp)G0 * nG;
            for (int G1 = 0; G1 < nG; G1++)
            {
                B_row[G1] += A_row[G_G[G1]];
            }
        }
        Py_RETURN_NONE;
    }

    constexpr int STACK_BUF_LIMIT = 4096;
    npy_intp G0_stack[STACK_BUF_LIMIT];
    npy_intp G1_stack[STACK_BUF_LIMIT];
    std::vector<npy_intp> G0_vec, G1_vec;
    npy_intp* G0_G = G0_stack;
    npy_intp* G1_G = G1_stack;
    if (nG > STACK_BUF_LIMIT)
    {
        G0_vec.resize(nG);
        G1_vec.resize(nG);
        G0_G = G0_vec.data();
        G1_G = G1_vec.data();
    }

    if (sign == 1)
    {
        for (int G = 0; G < nG; G++)
        {
            G0_G[G] = (npy_intp)G_G[G] * stride0;
            G1_G[G] = (npy_intp)G_G[G] * stride1;
        }
        for (int G0 = 0; G0 < nG; G0++)
        {
            const char* A_row = (const char*)A_GG + G0_G[G0];
            double_complex* B_row = B_GG + (npy_intp)G0 * nG;
            for (int G1 = 0; G1 < nG; G1++)
            {
                B_row[G1] += *(const double_complex*)(A_row + G1_G[G1]);
            }
        }
    }
    else  // Transpose: block (G0, G1) to reduce cache/TLB misses
    {
        for (int G = 0; G < nG; G++)
        {
            G0_G[G] = (npy_intp)G_G[G] * stride1;
            G1_G[G] = (npy_intp)G_G[G] * stride0;
        }
        constexpr int TILE = 32;
        for (int G0_b = 0; G0_b < nG; G0_b += TILE)
        {
            const int G0_e = (G0_b + TILE <= nG) ? (G0_b + TILE) : nG;
            for (int G1_b = 0; G1_b < nG; G1_b += TILE)
            {
                const int G1_e = (G1_b + TILE <= nG) ? (G1_b + TILE) : nG;
                for (int G0 = G0_b; G0 < G0_e; G0++)
                {
                    const char* A_base = (const char*)A_GG + G0_G[G0];
                    double_complex* B_row = B_GG + (npy_intp)G0 * nG;
                    for (int G1 = G1_b; G1 < G1_e; G1++)
                    {
                        B_row[G1] += *(const double_complex*)(A_base + G1_G[G1]);
                    }
                }
            }
        }
    }

    Py_RETURN_NONE;
}

//
// Apply symmetry operation op_cc to a and add result to b:
//
//     =T_       _
//   b(U g) += a(g),
//
// where:
//
//   =                         _T
//   U     = op_cc[c1, c2] and g = (g0, g1, g2).
//    c1,c2
//
PyObject* symmetrize(PyObject *self, PyObject *args)
{
    PyArrayObject* a_g_obj;
    PyArrayObject* b_g_obj;
    PyArrayObject* op_cc_obj;
    PyArrayObject* offset_c_obj;

    if (!PyArg_ParseTuple(args, "OOOO",
                          &a_g_obj, &b_g_obj, &op_cc_obj, &offset_c_obj))
        return NULL;

    CHK_ARRAY(a_g_obj);
    CHK_ARRAY(b_g_obj);
    CHK_ARRAY(op_cc_obj);
    CHK_ARRAY(offset_c_obj);

    const long* C = (const long*)PyArray_DATA(op_cc_obj);
    const long* o_c = (const long*)PyArray_DATA(offset_c_obj);
    int ng0 = PyArray_DIMS(a_g_obj)[0];
    int ng1 = PyArray_DIMS(a_g_obj)[1];
    int ng2 = PyArray_DIMS(a_g_obj)[2];
    int Ng0 = ng0 + o_c[0];
    int Ng1 = ng1 + o_c[1];
    int Ng2 = ng2 + o_c[2];

    const double* a_g = (const double*)PyArray_DATA(a_g_obj);
    double* b_g = (double*)PyArray_DATA(b_g_obj);
    for (int g0 = o_c[0]; g0 < Ng0; g0++)
        for (int g1 = o_c[1]; g1 < Ng1; g1++)
            for (int g2 = o_c[2]; g2 < Ng2; g2++) {
                int p0 = ((C[0] * g0 + C[3] * g1 + C[6] * g2) %
                          Ng0 + Ng0) % Ng0;
                int p1 = ((C[1] * g0 + C[4] * g1 + C[7] * g2) %
                          Ng1 + Ng1) % Ng1;
                int p2 = ((C[2] * g0 + C[5] * g1 + C[8] * g2) %
                          Ng2 + Ng2) % Ng2;
                b_g[((p0 - o_c[0]) * ng1 +
                     (p1 - o_c[1])) * ng2 +
                    p2 - o_c[2]] += *a_g++;
            }

    Py_RETURN_NONE;
}


static inline int wrap_mod(long x, int N)
{
    int r = (int)(x % N);
    return (r < 0) ? (r + N) : r;
}

PyObject* symmetrize_ft(PyObject *self, PyObject *args)
{
    PyArrayObject* a_g_obj;
    PyArrayObject* b_g_obj;
    PyArrayObject* op_cc_obj;
    PyArrayObject* t_c_obj;
    PyArrayObject* offset_c_obj;

    if (!PyArg_ParseTuple(args, "OOOOO",
                          &a_g_obj, &b_g_obj, &op_cc_obj, &t_c_obj,
                          &offset_c_obj))
        return NULL;

    CHK_ARRAY(a_g_obj);
    CHK_ARRAY(b_g_obj);
    CHK_ARRAY(op_cc_obj);
    CHK_ARRAY(t_c_obj);
    CHK_ARRAY(offset_c_obj);

    const long* t_c = (const long*)PyArray_DATA(t_c_obj);
    const long* C = (const long*)PyArray_DATA(op_cc_obj);
    const long* o_c = (const long*)PyArray_DATA(offset_c_obj);

    const int ng0 = PyArray_DIMS(a_g_obj)[0];
    const int ng1 = PyArray_DIMS(a_g_obj)[1];
    const int ng2 = PyArray_DIMS(a_g_obj)[2];
    if (ng0 <= 0 || ng1 <= 0 || ng2 <= 0)
        Py_RETURN_NONE;

    const long o0 = o_c[0];
    const long o1 = o_c[1];
    const long o2 = o_c[2];
    const int Ng0 = ng0 + (int)o0;
    const int Ng1 = ng1 + (int)o1;
    const int Ng2 = ng2 + (int)o2;

    const double* a_g = (const double*)PyArray_DATA(a_g_obj);
    double* b_g = (double*)PyArray_DATA(b_g_obj);

    // Fast path: identity rotation with zero translation
    if (C[0] == 1 && C[1] == 0 && C[2] == 0 &&
        C[3] == 0 && C[4] == 1 && C[5] == 0 &&
        C[6] == 0 && C[7] == 0 && C[8] == 1 &&
        t_c[0] == 0 && t_c[1] == 0 && t_c[2] == 0) {
        const long n = (long)ng0 * ng1 * ng2;
        for (long i = 0; i < n; i++)
            b_g[i] += a_g[i];
        Py_RETURN_NONE;
    }

    // Check if A = C^T is unimodular and grid-compatible with o_c == 0
    // so we can invert p = (A g - t) mod N -> g = (A^{-1} (p + t)) mod N
    // and write sequentially to b_g.
    if (o0 == 0 && o1 == 0 && o2 == 0) {
        const long A00 = C[0], A01 = C[3], A02 = C[6];
        const long A10 = C[1], A11 = C[4], A12 = C[7];
        const long A20 = C[2], A21 = C[5], A22 = C[8];
        const long det = (A00 * (A11 * A22 - A12 * A21) -
                          A01 * (A10 * A22 - A12 * A20) +
                          A02 * (A10 * A21 - A11 * A20));
        if (det == 1 || det == -1) {
            const long M[3][3] = {
                {(A11 * A22 - A12 * A21) * det,
                 (A02 * A21 - A01 * A22) * det,
                 (A01 * A12 - A02 * A11) * det},
                {(A12 * A20 - A10 * A22) * det,
                 (A00 * A22 - A02 * A20) * det,
                 (A02 * A10 - A00 * A12) * det},
                {(A10 * A21 - A11 * A20) * det,
                 (A01 * A20 - A00 * A21) * det,
                 (A00 * A11 - A01 * A10) * det}
            };
            const int Ng[3] = {ng0, ng1, ng2};
            bool grid_compat = true;
            for (int i = 0; i < 3 && grid_compat; i++) {
                for (int j = 0; j < 3; j++) {
                    if ((M[i][j] * Ng[j]) % Ng[i] != 0) {
                        grid_compat = false;
                        break;
                    }
                }
            }
            if (grid_compat) {
                const int d00 = wrap_mod(M[0][0], ng0);
                const int d01 = wrap_mod(M[0][1], ng0);
                const int d02 = wrap_mod(M[0][2], ng0);
                const int d10 = wrap_mod(M[1][0], ng1);
                const int d11 = wrap_mod(M[1][1], ng1);
                const int d12 = wrap_mod(M[1][2], ng1);
                const int d20 = wrap_mod(M[2][0], ng2);
                const int d21 = wrap_mod(M[2][1], ng2);
                const int d22 = wrap_mod(M[2][2], ng2);

                int q0_p0 = wrap_mod(M[0][0] * t_c[0] + M[0][1] * t_c[1] + M[0][2] * t_c[2], ng0);
                int q1_p0 = wrap_mod(M[1][0] * t_c[0] + M[1][1] * t_c[1] + M[1][2] * t_c[2], ng1);
                int q2_p0 = wrap_mod(M[2][0] * t_c[0] + M[2][1] * t_c[1] + M[2][2] * t_c[2], ng2);

                long idx = 0;
                for (int p0 = 0; p0 < ng0; p0++) {
                    int q0_p1 = q0_p0, q1_p1 = q1_p0, q2_p1 = q2_p0;
                    for (int p1 = 0; p1 < ng1; p1++) {
                        int q0 = q0_p1, q1 = q1_p1, q2 = q2_p1;
                        if (d02 == 0 && d12 == 0) {
                            const double* a_row = a_g + ((long)q0 * ng1 + q1) * ng2;
                            double* b_row = b_g + idx;
                            if (d22 == 1) {
                                const int first = ng2 - q2;
                                for (int p2 = 0; p2 < first; p2++)
                                    b_row[p2] += a_row[q2 + p2];
                                for (int p2 = first; p2 < ng2; p2++)
                                    b_row[p2] += a_row[p2 - first];
                            } else {
                                for (int p2 = 0; p2 < ng2; p2++) {
                                    b_row[p2] += a_row[q2];
                                    q2 += d22;
                                    if (q2 >= ng2) q2 -= ng2;
                                }
                            }
                            idx += ng2;
                        } else {
                            for (int p2 = 0; p2 < ng2; p2++) {
                                b_g[idx++] += a_g[((long)q0 * ng1 + q1) * ng2 + q2];
                                q0 += d02; if (q0 >= ng0) q0 -= ng0;
                                q1 += d12; if (q1 >= ng1) q1 -= ng1;
                                q2 += d22; if (q2 >= ng2) q2 -= ng2;
                            }
                        }
                        q0_p1 += d01; if (q0_p1 >= ng0) q0_p1 -= ng0;
                        q1_p1 += d11; if (q1_p1 >= ng1) q1_p1 -= ng1;
                        q2_p1 += d21; if (q2_p1 >= ng2) q2_p1 -= ng2;
                    }
                    q0_p0 += d00; if (q0_p0 >= ng0) q0_p0 -= ng0;
                    q1_p0 += d10; if (q1_p0 >= ng1) q1_p0 -= ng1;
                    q2_p0 += d20; if (q2_p0 >= ng2) q2_p0 -= ng2;
                }
                Py_RETURN_NONE;
            }
        }
    }

    // General forward path with incremental modular arithmetic (no inner % ops)
    const int d00 = wrap_mod(C[0], Ng0);
    const int d01 = wrap_mod(C[3], Ng0);
    const int d02 = wrap_mod(C[6], Ng0);
    const int d10 = wrap_mod(C[1], Ng1);
    const int d11 = wrap_mod(C[4], Ng1);
    const int d12 = wrap_mod(C[7], Ng1);
    const int d20 = wrap_mod(C[2], Ng2);
    const int d21 = wrap_mod(C[5], Ng2);
    const int d22 = wrap_mod(C[8], Ng2);

    int p0_g0 = wrap_mod(C[0] * o0 + C[3] * o1 + C[6] * o2 - t_c[0], Ng0);
    int p1_g0 = wrap_mod(C[1] * o0 + C[4] * o1 + C[7] * o2 - t_c[1], Ng1);
    int p2_g0 = wrap_mod(C[2] * o0 + C[5] * o1 + C[8] * o2 - t_c[2], Ng2);

    for (int g0 = 0; g0 < ng0; g0++) {
        int p0_g1 = p0_g0, p1_g1 = p1_g0, p2_g1 = p2_g0;
        for (int g1 = 0; g1 < ng1; g1++) {
            int p0 = p0_g1, p1 = p1_g1, p2 = p2_g1;
            for (int g2 = 0; g2 < ng2; g2++) {
                b_g[((long)(p0 - o0) * ng1 +
                     (p1 - o1)) * ng2 +
                    (p2 - o2)] += *a_g++;
                p0 += d02; if (p0 >= Ng0) p0 -= Ng0;
                p1 += d12; if (p1 >= Ng1) p1 -= Ng1;
                p2 += d22; if (p2 >= Ng2) p2 -= Ng2;
            }
            p0_g1 += d01; if (p0_g1 >= Ng0) p0_g1 -= Ng0;
            p1_g1 += d11; if (p1_g1 >= Ng1) p1_g1 -= Ng1;
            p2_g1 += d21; if (p2_g1 >= Ng2) p2_g1 -= Ng2;
        }
        p0_g0 += d00; if (p0_g0 >= Ng0) p0_g0 -= Ng0;
        p1_g0 += d10; if (p1_g0 >= Ng1) p1_g0 -= Ng1;
        p2_g0 += d20; if (p2_g0 >= Ng2) p2_g0 -= Ng2;
    }

    Py_RETURN_NONE;
}

PyObject* symmetrize_wavefunction(PyObject *self, PyObject *args)
{
    PyArrayObject* a_g_obj;
    PyArrayObject* b_g_obj;
    PyArrayObject* op_cc_obj;
    PyArrayObject* kpt0_obj;
    PyArrayObject* kpt1_obj;

    if (!PyArg_ParseTuple(args, "OOOOO", &a_g_obj, &b_g_obj, &op_cc_obj, &kpt0_obj, &kpt1_obj))
        return NULL;

    CHK_ARRAY(a_g_obj);
    CHK_ARRAY(b_g_obj);
    CHK_ARRAY(op_cc_obj);
    CHK_ARRAY(kpt0_obj);
    CHK_ARRAY(kpt1_obj);

    const long* C = (const long*)PyArray_DATA(op_cc_obj);
    const double* kpt0 = (const double*) PyArray_DATA(kpt0_obj);
    const double* kpt1 = (const double*) PyArray_DATA(kpt1_obj);
    int ng0 = PyArray_DIMS(a_g_obj)[0];
    int ng1 = PyArray_DIMS(a_g_obj)[1];
    int ng2 = PyArray_DIMS(a_g_obj)[2];

    const double_complex* a_g = (const double_complex*)PyArray_DATA(a_g_obj);
    double_complex* b_g = (double_complex*)PyArray_DATA(b_g_obj);

    for (int g0 = 0; g0 < ng0; g0++)
        for (int g1 = 0; g1 < ng1; g1++)
            for (int g2 = 0; g2 < ng2; g2++) {
              int p0 = ((C[0] * g0 + C[3] * g1 + C[6] * g2) % ng0 + ng0) % ng0;
              int p1 = ((C[1] * g0 + C[4] * g1 + C[7] * g2) % ng1 + ng1) % ng1;
              int p2 = ((C[2] * g0 + C[5] * g1 + C[8] * g2) % ng2 + ng2) % ng2;

              double_complex phase = cexp(I * 2. * M_PI *
                                          (kpt1[0]/ng0*p0 +
                                           kpt1[1]/ng1*p1 +
                                           kpt1[2]/ng2*p2 -
                                           kpt0[0]/ng0*g0 -
                                           kpt0[1]/ng1*g1 -
                                           kpt0[2]/ng2*g2));
              b_g[(p0 * ng1 + p1) * ng2 + p2] += (*a_g * phase);
              a_g++;
            }

    Py_RETURN_NONE;
}

PyObject* symmetrize_return_index(PyObject *self, PyObject *args)
{
    PyArrayObject* a_g_obj;
    PyArrayObject* b_g_obj;
    PyArrayObject* op_cc_obj;
    PyArrayObject* kpt0_obj;
    PyArrayObject* kpt1_obj;

    if (!PyArg_ParseTuple(args, "OOOOO", &a_g_obj, &b_g_obj, &op_cc_obj, &kpt0_obj, &kpt1_obj))
        return NULL;

    CHK_ARRAY(a_g_obj);
    CHK_ARRAY(b_g_obj);
    CHK_ARRAY(op_cc_obj);
    CHK_ARRAY(kpt0_obj);
    CHK_ARRAY(kpt1_obj);

    const long* C = (const long*)PyArray_DATA(op_cc_obj);
    const double* kpt0 = (const double*) PyArray_DATA(kpt0_obj);
    const double* kpt1 = (const double*) PyArray_DATA(kpt1_obj);

    int ng0 = PyArray_DIMS(a_g_obj)[0];
    int ng1 = PyArray_DIMS(a_g_obj)[1];
    int ng2 = PyArray_DIMS(a_g_obj)[2];

    unsigned long* a_g = (unsigned long*)PyArray_DATA(a_g_obj);
    double_complex* b_g = (double_complex*)PyArray_DATA(b_g_obj);

    for (int g0 = 0; g0 < ng0; g0++)
        for (int g1 = 0; g1 < ng1; g1++)
            for (int g2 = 0; g2 < ng2; g2++) {
              int p0 = ((C[0] * g0 + C[3] * g1 + C[6] * g2) % ng0 + ng0) % ng0;
              int p1 = ((C[1] * g0 + C[4] * g1 + C[7] * g2) % ng1 + ng1) % ng1;
              int p2 = ((C[2] * g0 + C[5] * g1 + C[8] * g2) % ng2 + ng2) % ng2;

              double_complex phase = cexp(I * 2. * M_PI *
                                          (kpt1[0]/ng0*p0 +
                                           kpt1[1]/ng1*p1 +
                                           kpt1[2]/ng2*p2 -
                                           kpt0[0]/ng0*g0 -
                                           kpt0[1]/ng1*g1 -
                                           kpt0[2]/ng2*g2));
              *a_g++ = (p0 * ng1 + p1) * ng2 + p2;
              *b_g++ = phase;
            }

    Py_RETURN_NONE;
}

PyObject* symmetrize_with_index(PyObject *self, PyObject *args)
{
    PyArrayObject* a_g_obj;
    PyArrayObject* b_g_obj;
    PyArrayObject* index_g_obj;
    PyArrayObject* phase_g_obj;

    if (!PyArg_ParseTuple(args, "OOOO", &a_g_obj, &b_g_obj, &index_g_obj, &phase_g_obj))
        return NULL;

    CHK_ARRAY(a_g_obj);
    CHK_ARRAY(b_g_obj);
    CHK_ARRAY(index_g_obj);
    CHK_ARRAY(phase_g_obj);

    int ng0 = PyArray_DIMS(a_g_obj)[0];
    int ng1 = PyArray_DIMS(a_g_obj)[1];
    int ng2 = PyArray_DIMS(a_g_obj)[2];

    const unsigned long* index_g = (const unsigned long*)PyArray_DATA(index_g_obj);
    const double_complex* phase_g = (const double_complex*)PyArray_DATA(phase_g_obj);
    const double_complex* a_g = (const double_complex*)PyArray_DATA(a_g_obj);
    double_complex* b_g = (double_complex*)PyArray_DATA(b_g_obj);


    for (int g0 = 0; g0 < ng0; g0++)
        for (int g1 = 0; g1 < ng1; g1++)
            for (int g2 = 0; g2 < ng2; g2++) {
              b_g[*index_g] += (*a_g * *phase_g);
              a_g++;
              phase_g++;
              index_g++;
            }

    Py_RETURN_NONE;
}

PyObject* map_k_points(PyObject *self, PyObject *args)
{
    PyArrayObject* bzk_kc_obj;
    PyArrayObject* U_scc_obj;
    double tol;
    PyArrayObject* bz2bz_ks_obj;
    int ka, kb;

    if (!PyArg_ParseTuple(args, "OOdOii", &bzk_kc_obj, &U_scc_obj,
                           &tol, &bz2bz_ks_obj, &ka, &kb))
        return NULL;

    CHK_ARRAY(bzk_kc_obj);
    CHK_ARRAY(U_scc_obj);
    CHK_ARRAY(bz2bz_ks_obj);

    const long* U_scc = (const long*)PyArray_DATA(U_scc_obj);
    const double* bzk_kc = (const double*)PyArray_DATA(bzk_kc_obj);
    long* bz2bz_ks = (long*)PyArray_DATA(bz2bz_ks_obj);

    int nbzkpts = PyArray_DIMS(bzk_kc_obj)[0];
    int nsym = PyArray_DIMS(U_scc_obj)[0];

    for (int k1 = ka; k1 < kb; k1++) {
        const double* q = bzk_kc + k1 * 3;
         for (int s = 0; s < nsym; s++) {
             const long* U = U_scc + s * 9;
             double q0 = U[0] * q[0] + U[1] * q[1] + U[2] * q[2];
             double q1 = U[3] * q[0] + U[4] * q[1] + U[5] * q[2];
             double q2 = U[6] * q[0] + U[7] * q[1] + U[8] * q[2];
             for (int k2 = 0; k2 < nbzkpts; k2++) {
                 double p0 = q0 - bzk_kc[k2 * 3];
                 if (fabs(p0 - round(p0)) > tol)
                     continue;
                 double p1 = q1 - bzk_kc[k2 * 3 + 1];
                 if (fabs(p1 - round(p1)) > tol)
                     continue;
                 double p2 = q2 - bzk_kc[k2 * 3 + 2];
                 if (fabs(p2 - round(p2)) > tol)
                     continue;
                 bz2bz_ks[k1 * nsym + s] = k2;
                 break;
             }
         }
    }
    Py_RETURN_NONE;
}
