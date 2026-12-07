#pragma once

#include "gpu/splines/radial_spline_gpu.cuh"
#include "splines/splines_common.hpp"
#include <vector>
#include <cstddef>
#include <cmath>

class SplinePool;

/* Device cubic-spline view exposing exact value and first derivative. */
struct LFCGpuDerivSpline
{
    const gpaw::SplineCoeffs<double>* GPAW_RESTRICT coeffs = nullptr;
    double x_end = 0.0;
    double dx = 1.0;
    size_t num_bins = 0;

    __device__ inline void evaluate_and_deriv(double x, double& val, double& dfdr) const
    {
        if (x >= x_end)
        {
            val = 0.0;
            dfdr = 0.0;
            return;
        }
        x = (x < 0.0) ? 0.0 : x;
        const size_t bin_idx = static_cast<size_t>(floor(x / dx));
        if (bin_idx >= num_bins)
        {
            val = 0.0;
            dfdr = 0.0;
            return;
        }
        const gpaw::SplineCoeffs<double>& c = coeffs[bin_idx];
        const double u = x - static_cast<double>(bin_idx) * dx;
        val = c.a + u * (c.b + u * (c.c + u * c.d));
        dfdr = c.b + u * (2.0 * c.c + 3.0 * u * c.d);
    }
};

/* Holds and owns splines allocated in GPU memory. RAII. */
class SplinePoolGpu
{
public:
    using dtype = double;
    using GpuSpline = gpaw::TRadialSplineGpu<dtype>;

    // Must be constructed from a CPU-side spline pool
    SplinePoolGpu(const SplinePool& cpu_pool);
    ~SplinePoolGpu();

    size_t num_splines() const { return num; }

    // Returns a device pointer to array holding the splines
    const GpuSpline* get_device_splines() const { return d_splines; }
    const LFCGpuDerivSpline* get_device_deriv_splines() const { return d_deriv_splines; }
    double get_cutoff(size_t i) const { return h_cutoffs[i]; }

private:
    size_t num = 0;
    GpuSpline* d_splines = nullptr;
    LFCGpuDerivSpline* d_deriv_splines = nullptr;

    // Host-side copies of the GpuSpline structs, used both as a staging buffer and for doing cleanup in the destructor
    std::vector<GpuSpline> h_splines;
    std::vector<LFCGpuDerivSpline> h_deriv_splines;
    std::vector<gpaw::SplineCoeffs<double>*> h_deriv_coeffs;
    std::vector<double> h_cutoffs;
};
