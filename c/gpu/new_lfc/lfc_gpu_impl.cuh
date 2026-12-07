#pragma once

// Templated implementations for LFC GPU kernels. This is intended to be included only from lfc_gpu.cu

#include "lfc_gpu.cuh"
#include "lfc_gpu_kernels.cuh"
#include "spline_pool_gpu.cuh"
#include "gpu/cpp/gpu_core.hpp"

namespace lfc_gpu_impl
{

template<typename T>
static void launch_add_to_density(
    const LFCGpu& lfc,
    gpaw::PyDeviceArray& nt_sG,
    const gpaw::PyDeviceArray& f_sM)
{
    AddToDensityArrays<T> arrays;
    arrays.nt_sG = static_cast<T*>(nt_sG.data_ptr);
    arrays.f_sM = static_cast<const T*>(f_sM.data_ptr);
    arrays.num_spins = static_cast<int32_t>(nt_sG.shape[0]);
    arrays.f_sM_first_stride = f_sM.strides[0];

    // FIXME will break if blocks are too large.
    // TODO should have some generic kernel_traits struct with constexpr block size etc
    const dim3 threads(lfc.block_data.block_shape.x,
                        lfc.block_data.block_shape.y,
                        lfc.block_data.block_shape.z);
    const dim3 blocks(lfc.block_data.num_blocks);

    gpaw::launch_kernel(add_to_density_kernel<T>, blocks, threads, 0, nullptr,
        arrays,
        lfc.spline_pool->get_device_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_construct_density(
    const LFCGpu& lfc,
    gpaw::PyDeviceArray& nt_G,
    const gpaw::PyDeviceArray& rho_MM,
    int64_t mu_start,
    int64_t mu_end
)
{
    ConstructDensityArrays<T> inputs;
    inputs.nt_G = static_cast<T*>(nt_G.data_ptr);
    inputs.rho_MM = static_cast<T*>(rho_MM.data_ptr);
    inputs.ncols = rho_MM.shape[1];
    inputs.mu_start = mu_start;
    inputs.mu_end = mu_end;

    const dim3 threads(lfc.block_data.block_shape.x,
                        lfc.block_data.block_shape.y,
                        lfc.block_data.block_shape.z);
    const dim3 blocks(lfc.block_data.num_blocks);

    gpaw::launch_kernel(construct_density_kernel<T>, blocks, threads, 0, nullptr,
        inputs,
        lfc.spline_pool->get_device_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_calculate_potential_matrix_phi_pairs(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& vt_G,
    gpaw::PyDeviceArray& out_V_MN,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream = 0)
{
    if (lfc.phi_pair_data.num_pairs == 0 || mu_end <= mu_start)
    {
        return;
    }

    CalculatePotentialMatrixArrays<T> inputs;
    inputs.vt_G = static_cast<const T*>(vt_G.data_ptr);
    inputs.V_MN = static_cast<T*>(out_V_MN.data_ptr);
    inputs.mu_start = mu_start;
    inputs.mu_end = mu_end;

    const dim3 threads(lfc.block_data.block_shape.x,
                        lfc.block_data.block_shape.y,
                        lfc.block_data.block_shape.z);
    // FIXME narrowing int64_t -> uint conversion. Same happens in other kernel launches
    const dim3 blocks(static_cast<unsigned int>(lfc.phi_pair_data.num_pairs));
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    if (vt_G.ndim() == 3)
    {
        inputs.ncols = out_V_MN.shape[1];
        inputs.ncomp = 1;
        inputs.vt_cstride = vt_G.shape[0] * vt_G.shape[1] * vt_G.shape[2];
        inputs.V_cstride = out_V_MN.shape[0] * out_V_MN.shape[1];
        gpaw::launch_kernel(calculate_potential_matrix_phi_pairs_kernel<T>, blocks, threads,
            0, gpu_stream,
            inputs,
            lfc.spline_pool->get_device_splines(),
            lfc.grid, lfc.phi_data, lfc.block_data, lfc.phi_pair_data);
    }
    else
    {
        inputs.ncols = out_V_MN.shape[2];
        inputs.ncomp = static_cast<int32_t>(vt_G.shape[0]);
        if (inputs.ncomp <= 0)
        {
            return;
        }
        inputs.vt_cstride = vt_G.shape[1] * vt_G.shape[2] * vt_G.shape[3];
        inputs.V_cstride = out_V_MN.shape[1] * out_V_MN.shape[2];
        gpaw::launch_kernel(calculate_potential_matrix_phi_pairs_multi_kernel<T>, blocks, threads,
            0, gpu_stream,
            inputs,
            lfc.spline_pool->get_device_splines(),
            lfc.grid, lfc.phi_data, lfc.block_data, lfc.phi_pair_data);
    }
}

template<typename T>
static void launch_calculate_potential_matrix(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& vt_G,
    gpaw::PyDeviceArray& out_V_MN,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream = 0)
{
    CalculatePotentialMatrixArrays<T> arrays;
    arrays.vt_G = static_cast<const T*>(vt_G.data_ptr);
    arrays.V_MN = static_cast<T*>(out_V_MN.data_ptr);
    arrays.mu_start = mu_start;
    arrays.mu_end = mu_end;
    arrays.ncols = out_V_MN.shape[1];

    const dim3 threads(lfc.block_data.block_shape.x,
                        lfc.block_data.block_shape.y,
                        lfc.block_data.block_shape.z);
    const dim3 blocks(lfc.block_data.num_blocks);
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    gpaw::launch_kernel(calculate_potential_matrix_kernel<T>, blocks, threads, 0, gpu_stream,
        arrays,
        lfc.spline_pool->get_device_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_calculate_potential_matrices_phi_pairs(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& vt_G,
    gpaw::PyDeviceArray& out_V_xMN,
    const gpaw::PyDeviceArray& x_i,
    const gpaw::PyDeviceArray& x_map,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream = 0)
{
    if (lfc.phi_pair_data.num_pairs == 0 || mu_end <= mu_start)
    {
        return;
    }

    CalculatePotentialMatricesArrays<T> inputs;
    inputs.vt_G = static_cast<const T*>(vt_G.data_ptr);
    inputs.V_xMN = static_cast<T*>(out_V_xMN.data_ptr);
    inputs.x_i = x_i.data<const int32_t>();
    inputs.n_x_map = (x_map.ndim() == 1) ? x_map.shape[0] : 0;
    inputs.x_map = (inputs.n_x_map > 0) ? x_map.data<const int32_t>() : nullptr;
    inputs.mu_start = mu_start;
    inputs.mu_end = mu_end;

    const dim3 threads(lfc.block_data.block_shape.x,
                       lfc.block_data.block_shape.y,
                       lfc.block_data.block_shape.z);
    const dim3 blocks(static_cast<unsigned int>(lfc.phi_pair_data.num_pairs));
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    if (vt_G.ndim() == 3)
    {
        inputs.ncomp = 1;
        inputs.n_x_out = out_V_xMN.shape[0];
        inputs.ncols = out_V_xMN.shape[2];
        inputs.xstride = out_V_xMN.shape[1] * out_V_xMN.shape[2];
        inputs.vt_cstride = vt_G.shape[0] * vt_G.shape[1] * vt_G.shape[2];
        inputs.V_cstride = inputs.n_x_out * inputs.xstride;
        if (inputs.n_x_out <= 0)
        {
            return;
        }
        gpaw::launch_kernel(calculate_potential_matrices_phi_pairs_kernel<T>, blocks, threads,
            0, gpu_stream,
            inputs,
            lfc.spline_pool->get_device_splines(),
            lfc.grid, lfc.phi_data, lfc.block_data, lfc.phi_pair_data);
    }
    else
    {
        inputs.ncomp = static_cast<int32_t>(vt_G.shape[0]);
        inputs.n_x_out = out_V_xMN.shape[1];
        inputs.ncols = out_V_xMN.shape[3];
        inputs.xstride = out_V_xMN.shape[2] * out_V_xMN.shape[3];
        inputs.vt_cstride = vt_G.shape[1] * vt_G.shape[2] * vt_G.shape[3];
        inputs.V_cstride = inputs.n_x_out * inputs.xstride;
        if (inputs.ncomp <= 0 || inputs.n_x_out <= 0)
        {
            return;
        }
        gpaw::launch_kernel(calculate_potential_matrices_phi_pairs_multi_kernel<T>, blocks, threads,
            0, gpu_stream,
            inputs,
            lfc.spline_pool->get_device_splines(),
            lfc.grid, lfc.phi_data, lfc.block_data, lfc.phi_pair_data);
    }
}

template<typename T>
static void launch_construct_density_x(
    const LFCGpu& lfc,
    gpaw::PyDeviceArray& nt_cG,
    const gpaw::PyDeviceArray& rho_cxMM,
    const gpaw::PyDeviceArray& x_i,
    const gpaw::PyDeviceArray& x_map,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream = 0)
{
    if (lfc.block_data.num_blocks == 0 || mu_end <= mu_start)
    {
        return;
    }

    ConstructDensityXArrays<T> inputs;
    inputs.nt_cG = static_cast<T*>(nt_cG.data_ptr);
    inputs.rho_cxMM = static_cast<const T*>(rho_cxMM.data_ptr);
    inputs.x_i = x_i.data<const int32_t>();
    inputs.n_x_map = (x_map.ndim() == 1) ? x_map.shape[0] : 0;
    inputs.x_map = (inputs.n_x_map > 0) ? x_map.data<const int32_t>() : nullptr;
    inputs.mu_start = mu_start;
    inputs.mu_end = mu_end;

    if (rho_cxMM.ndim() == 3)
    {
        inputs.ncomp = 1;
        inputs.n_x_out = rho_cxMM.shape[0];
        inputs.ncols = rho_cxMM.shape[2];
        inputs.xstride = rho_cxMM.shape[1] * rho_cxMM.shape[2];
        inputs.rho_cstride = inputs.n_x_out * inputs.xstride;
        inputs.nt_cstride = nt_cG.shape[0] * nt_cG.shape[1] * nt_cG.shape[2];
    }
    else
    {
        inputs.ncomp = static_cast<int32_t>(rho_cxMM.shape[0]);
        inputs.n_x_out = rho_cxMM.shape[1];
        inputs.ncols = rho_cxMM.shape[3];
        inputs.xstride = rho_cxMM.shape[2] * rho_cxMM.shape[3];
        inputs.rho_cstride = inputs.n_x_out * inputs.xstride;
        inputs.nt_cstride = nt_cG.shape[1] * nt_cG.shape[2] * nt_cG.shape[3];
    }
    if (inputs.ncomp <= 0 || inputs.n_x_out <= 0)
    {
        return;
    }

    const dim3 threads(lfc.block_data.block_shape.x,
                       lfc.block_data.block_shape.y,
                       lfc.block_data.block_shape.z);
    const dim3 blocks(static_cast<unsigned int>(lfc.block_data.num_blocks));
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    gpaw::launch_kernel(construct_density_x_kernel<T>, blocks, threads, 0, gpu_stream,
        inputs,
        lfc.spline_pool->get_device_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_calculate_force_contribution(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& vt_G,
    const gpaw::PyDeviceArray& rhoT_MM,
    gpaw::PyDeviceArray& out_F_vM,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream)
{
    if (lfc.block_data.num_blocks == 0 || mu_end <= mu_start)
    {
        return;
    }

    CalculateForceArrays<T> inputs;
    inputs.vt_G = static_cast<const T*>(vt_G.data_ptr);
    inputs.rhoT_MM = static_cast<const T*>(rhoT_MM.data_ptr);
    inputs.F_vM = static_cast<T*>(out_F_vM.data_ptr);
    inputs.mu_start = mu_start;
    inputs.mu_end = mu_end;
    inputs.ncols = rhoT_MM.shape[1];
    inputs.f_stride = out_F_vM.shape[1];

    const dim3 threads(lfc.block_data.block_shape.x,
                       lfc.block_data.block_shape.y,
                       lfc.block_data.block_shape.z);
    const dim3 blocks(static_cast<unsigned int>(lfc.block_data.num_blocks));
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    gpaw::launch_kernel(calculate_force_contribution_kernel<T>, blocks, threads, 0, gpu_stream,
        inputs,
        lfc.spline_pool->get_device_splines(),
        lfc.spline_pool->get_device_deriv_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_calculate_force_contribution_x(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& vt_cG,
    const gpaw::PyDeviceArray& rho_pos_cxMM,
    const gpaw::PyDeviceArray& rho_neg_cxMM,
    gpaw::PyDeviceArray& out_F_vM,
    const gpaw::PyDeviceArray& x_i,
    const gpaw::PyDeviceArray& x_map,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream)
{
    if (lfc.block_data.num_blocks == 0 || mu_end <= mu_start)
    {
        return;
    }

    CalculateForceXArrays<T> inputs;
    inputs.vt_cG = static_cast<const T*>(vt_cG.data_ptr);
    inputs.rho_pos_cxMM = static_cast<const T*>(rho_pos_cxMM.data_ptr);
    inputs.rho_neg_cxMM = static_cast<const T*>(rho_neg_cxMM.data_ptr);
    inputs.F_vM = static_cast<T*>(out_F_vM.data_ptr);
    inputs.x_i = x_i.data<const int32_t>();
    inputs.n_x_map = (x_map.ndim() == 1) ? x_map.shape[0] : 0;
    inputs.x_map = (inputs.n_x_map > 0) ? x_map.data<const int32_t>() : nullptr;
    inputs.mu_start = mu_start;
    inputs.mu_end = mu_end;
    inputs.f_stride = out_F_vM.shape[1];

    if (vt_cG.ndim() == 3)
    {
        inputs.ncomp = 1;
        inputs.n_x_out = rho_pos_cxMM.shape[0];
        inputs.ncols = rho_pos_cxMM.shape[2];
        inputs.xstride = rho_pos_cxMM.shape[1] * rho_pos_cxMM.shape[2];
        inputs.rho_cstride = inputs.n_x_out * inputs.xstride;
        inputs.vt_cstride = vt_cG.shape[0] * vt_cG.shape[1] * vt_cG.shape[2];
    }
    else
    {
        inputs.ncomp = static_cast<int32_t>(vt_cG.shape[0]);
        inputs.n_x_out = rho_pos_cxMM.shape[1];
        inputs.ncols = rho_pos_cxMM.shape[3];
        inputs.xstride = rho_pos_cxMM.shape[2] * rho_pos_cxMM.shape[3];
        inputs.rho_cstride = inputs.n_x_out * inputs.xstride;
        inputs.vt_cstride = vt_cG.shape[1] * vt_cG.shape[2] * vt_cG.shape[3];
    }
    if (inputs.ncomp <= 0 || inputs.n_x_out <= 0)
    {
        return;
    }

    const dim3 threads(lfc.block_data.block_shape.x,
                       lfc.block_data.block_shape.y,
                       lfc.block_data.block_shape.z);
    const dim3 blocks(static_cast<unsigned int>(lfc.block_data.num_blocks));
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    gpaw::launch_kernel(calculate_force_contribution_x_kernel<T>, blocks, threads, 0, gpu_stream,
        inputs,
        lfc.spline_pool->get_device_splines(),
        lfc.spline_pool->get_device_deriv_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_lcao_to_grid_real(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& C_nM,
    gpaw::PyDeviceArray& psit_nG,
    std::uintptr_t stream)
{
    const int64_t nbands = C_nM.shape[0];
    if (lfc.block_data.num_blocks == 0 || nbands <= 0)
    {
        return;
    }

    LcaoToGridRealArrays<T> inputs;
    inputs.C_nM = static_cast<const T*>(C_nM.data_ptr);
    inputs.psit_nG = static_cast<T*>(psit_nG.data_ptr);
    inputs.nbands = nbands;
    inputs.ncols = C_nM.shape[1];
    inputs.ngrid = psit_nG.shape[1] * psit_nG.shape[2] * psit_nG.shape[3];

    constexpr int32_t BT = 8;
    const int64_t num_tiles = (nbands + BT - 1) / BT;
    const unsigned int grid_y = static_cast<unsigned int>(
        (num_tiles < 65535) ? num_tiles : 65535);

    const dim3 threads(lfc.block_data.block_shape.x,
                       lfc.block_data.block_shape.y,
                       lfc.block_data.block_shape.z);
    const dim3 blocks(static_cast<unsigned int>(lfc.block_data.num_blocks), grid_y);
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    gpaw::launch_kernel(lcao_to_grid_real_kernel<T, BT>, blocks, threads, 0, gpu_stream,
        inputs,
        lfc.spline_pool->get_device_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

template<typename T>
static void launch_lcao_to_grid_complex(
    const LFCGpu& lfc,
    const gpaw::PyDeviceArray& C_nM,
    gpaw::PyDeviceArray& psit_nG,
    const gpaw::PyDeviceArray* conjphase_i,
    std::uintptr_t stream)
{
    const int64_t nbands = C_nM.shape[0];
    if (lfc.block_data.num_blocks == 0 || nbands <= 0)
    {
        return;
    }

    LcaoToGridComplexArrays<T> inputs;
    inputs.C_nM = static_cast<const T*>(C_nM.data_ptr);
    inputs.psit_nG = static_cast<T*>(psit_nG.data_ptr);
    inputs.conjphase_i = (conjphase_i != nullptr && conjphase_i->shape[0] > 0)
        ? static_cast<const T*>(conjphase_i->data_ptr)
        : nullptr;
    inputs.nbands = nbands;
    inputs.ncols = C_nM.shape[1];
    inputs.ngrid = psit_nG.shape[1] * psit_nG.shape[2] * psit_nG.shape[3];

    constexpr int32_t BT = 4;
    const int64_t num_tiles = (nbands + BT - 1) / BT;
    const unsigned int grid_y = static_cast<unsigned int>(
        (num_tiles < 65535) ? num_tiles : 65535);

    const dim3 threads(lfc.block_data.block_shape.x,
                       lfc.block_data.block_shape.y,
                       lfc.block_data.block_shape.z);
    const dim3 blocks(static_cast<unsigned int>(lfc.block_data.num_blocks), grid_y);
    gpuStream_t gpu_stream = reinterpret_cast<gpuStream_t>(stream);

    gpaw::launch_kernel(lcao_to_grid_complex_kernel<T, BT>, blocks, threads, 0, gpu_stream,
        inputs,
        lfc.spline_pool->get_device_splines(),
        lfc.grid, lfc.phi_data, lfc.block_data);
}

};
