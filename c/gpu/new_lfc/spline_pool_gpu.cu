#include "spline_pool_gpu.cuh"
#include "new_lfc/lfc_builder.hpp"
#include "gpu/cpp/gpu_core.hpp"
#include <stdexcept>
#include <cstddef>

SplinePoolGpu::SplinePoolGpu(const SplinePool& cpu_pool)
    : num(cpu_pool.num_splines()), h_splines(cpu_pool.num_splines()),
      h_deriv_splines(cpu_pool.num_splines()),
      h_deriv_coeffs(cpu_pool.num_splines(), nullptr),
      h_cutoffs(cpu_pool.num_splines())
{
    if (num_splines() <= 0)
    {
        throw std::runtime_error("Empty spline pool on CPU side, can't copy to GPU");
    }

    for (size_t i = 0; i < num; ++i)
    {
        const auto& sp = cpu_pool.get_spline(i);
        h_splines[i] = GpuSpline::from_cpu(sp);
        h_cutoffs[i] = sp.get_x_end();

        const auto& h_coeffs = sp.get_coefficients();
        gpaw::SplineCoeffs<double>* d_coeffs =
            gpaw::gpu::Tmalloc<gpaw::SplineCoeffs<double>>(h_coeffs.size());
        gpaw::gpu::Tmemcpy(d_coeffs, h_coeffs.data(), h_coeffs.size(), gpuMemcpyHostToDevice);
        h_deriv_coeffs[i] = d_coeffs;
        h_deriv_splines[i].coeffs = d_coeffs;
        h_deriv_splines[i].x_end = sp.get_x_end();
        h_deriv_splines[i].dx = sp.get_dx();
        h_deriv_splines[i].num_bins = sp.get_num_bins();
    }

    d_splines = gpaw::gpu::Tmalloc<GpuSpline>(num);
    gpaw::gpu::Tmemcpy(d_splines, h_splines.data(), num, gpuMemcpyHostToDevice);

    d_deriv_splines = gpaw::gpu::Tmalloc<LFCGpuDerivSpline>(num);
    gpaw::gpu::Tmemcpy(d_deriv_splines, h_deriv_splines.data(), num, gpuMemcpyHostToDevice);
}

SplinePoolGpu::~SplinePoolGpu()
{
    for (size_t i = 0; i < num_splines(); i++)
    {
        h_splines[i].free();
        if (h_deriv_coeffs[i])
        {
            gpaw::gpu::Tfree(h_deriv_coeffs[i]);
            h_deriv_coeffs[i] = nullptr;
        }
    }

    if (d_splines)
    {
        gpaw::gpu::Tfree(d_splines);
    }
    if (d_deriv_splines)
    {
        gpaw::gpu::Tfree(d_deriv_splines);
    }
}
