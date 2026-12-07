#include "python_utils.h"
#include "extensions.h"
#include <cstddef>

#define TETRA_SWAP(arr, a, b) do { \
    if ((arr)[a] > (arr)[b]) { \
        double _t = (arr)[a]; \
        (arr)[a] = (arr)[b]; \
        (arr)[b] = _t; \
    } \
} while (0)

PyObject* tetrahedron_weight(PyObject *self, PyObject *args)
{
  PyArrayObject* epsilon_k;
  int K;
  PyArrayObject* allsimplices_sk;
  PyArrayObject* simplices_s;
  PyArrayObject* Win_w;
  PyArrayObject* omega_w;
  PyArrayObject* vol_s;

  if (!PyArg_ParseTuple(args, "OOiOOOO",
                        &epsilon_k, &allsimplices_sk, &K,
                        &simplices_s, &Win_w, &omega_w,
                        &vol_s))
    return NULL;

  int nsimplex = PyArray_DIMS(simplices_s)[0];
  int nw = PyArray_DIMS(omega_w)[0];
  double* e_k = (double*)PyArray_DATA(epsilon_k);
  double* o_w = (double*)PyArray_DATA(omega_w);
  double* W_w = (double*)PyArray_DATA(Win_w);
  long* s_s = (long*)PyArray_DATA(simplices_s);
  int* alls_sk = (int*)PyArray_DATA(allsimplices_sk);
  double* v_s = (double*)PyArray_DATA(vol_s);

  double et_k[4];
  double ek = e_k[K];

  for (int s = 0; s < nsimplex; s++) {
    int relk = 0;
    const int* simp = alls_sk + s_s[s] * 4;
    for (int k = 0; k < 4; k++) {
      double val = e_k[simp[k]];
      et_k[k] = val;
      if (val < ek) {
        relk += 1;
      }
    }

    // 4-element sorting network (5 comparisons)
    TETRA_SWAP(et_k, 0, 1);
    TETRA_SWAP(et_k, 2, 3);
    TETRA_SWAP(et_k, 0, 2);
    TETRA_SWAP(et_k, 1, 3);
    TETRA_SWAP(et_k, 1, 2);

    double delta = et_k[3] - et_k[0];
    if (delta == 0.0) {
      continue;
    }

    double inv_30 = 1.0 / delta;
    double inv_10 = (et_k[1] != et_k[0]) ? 1.0 / (et_k[1] - et_k[0]) : 0.0;
    double inv_20 = (et_k[2] != et_k[0]) ? 1.0 / (et_k[2] - et_k[0]) : 0.0;
    double inv_21 = (et_k[2] != et_k[1]) ? 1.0 / (et_k[2] - et_k[1]) : 0.0;
    double inv_31 = (et_k[3] != et_k[1]) ? 1.0 / (et_k[3] - et_k[1]) : 0.0;
    double inv_32 = (et_k[3] != et_k[2]) ? 1.0 / (et_k[3] - et_k[2]) : 0.0;
    double vol = v_s[s];

    for (int w = 0; w < nw; w++) {
      double omega = o_w[w];
      if (omega < et_k[0] || omega > et_k[3]) {
        continue;
      }

      double gw = 0.0;
      double Iw = 0.0;

      if (et_k[1] != et_k[0] && omega <= et_k[1]) {
        double f10 = (omega - et_k[0]) * inv_10;
        double f20 = (omega - et_k[0]) * inv_20;
        double f30 = (omega - et_k[0]) * inv_30;
        gw = 3.0 * f20 * f30 * inv_10;
        switch (relk) {
        case 0:
          Iw = ((1.0 - f10) + (1.0 - f20) + (1.0 - f30)) / 3.0;
          break;
        case 1:
          Iw = f10 / 3.0;
          break;
        case 2:
          Iw = f20 / 3.0;
          break;
        case 3:
          Iw = f30 / 3.0;
          break;
        }
      }
      else if (et_k[1] != et_k[2] && et_k[1] < omega && omega < et_k[2]) {
        double f20 = (omega - et_k[0]) * inv_20;
        double f21 = (omega - et_k[1]) * inv_21;
        double f30 = (omega - et_k[0]) * inv_30;
        double f31 = (omega - et_k[1]) * inv_31;
        double f02 = 1.0 - f20;
        double f03 = 1.0 - f30;
        double f12 = 1.0 - f21;
        double f13 = 1.0 - f31;
        gw = 3.0 * inv_30 * (f12 * f20 + f21 * f13);
        double inv_gw_delta = inv_30 / gw;
        switch (relk) {
        case 0:
          Iw = f03 / 3.0 + f02 * f20 * f12 * inv_gw_delta;
          break;
        case 1:
          Iw = f12 / 3.0 + f13 * f13 * f21 * inv_gw_delta;
          break;
        case 2:
          Iw = f21 / 3.0 + f20 * f20 * f12 * inv_gw_delta;
          break;
        case 3:
          Iw = f30 / 3.0 + f31 * f13 * f21 * inv_gw_delta;
          break;
        }
      }
      else if (et_k[2] != et_k[3] && et_k[2] <= omega) {
        double f30 = (omega - et_k[0]) * inv_30;
        double f31 = (omega - et_k[1]) * inv_31;
        double f32 = (omega - et_k[2]) * inv_32;
        double f03 = 1.0 - f30;
        double f13 = 1.0 - f31;
        double f23 = 1.0 - f32;
        gw = 3.0 * f03 * f13 * inv_32;
        switch (relk) {
        case 0:
          Iw = f03 / 3.0;
          break;
        case 1:
          Iw = f13 / 3.0;
          break;
        case 2:
          Iw = f23 / 3.0;
          break;
        case 3:
          Iw = (f30 + f31 + f32) / 3.0;
          break;
        }
      }
      else {
        continue;
      }
      W_w[w] += vol * Iw * gw;
    }
  }
  Py_RETURN_NONE;
}
