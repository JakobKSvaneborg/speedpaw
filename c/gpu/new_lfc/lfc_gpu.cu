#include "device_arrays/device_array.hpp"
#include "lfc_gpu_impl.cuh"
#include "lfc_gpu.cuh"
#include <complex>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;

LFCGpu::~LFCGpu()
{
    namespace gpu = gpaw::gpu;

    // Free PhiDataGpu
    gpu::Tfree(phi_data.spline_idx_i);
    gpu::Tfree(phi_data.first_mu_i);
    gpu::Tfree(phi_data.l_i);
    gpu::Tfree(phi_data.position_iv);
    gpu::Tfree(phi_data.rcut_sq_i);

    // Free BlockDataGpu
    gpu::Tfree(block_data.all_blocks_phi_idx_j);
    gpu::Tfree(block_data.start_j);
    gpu::Tfree(block_data.block_start_bc);

    // Free PhiPairDataGpu
    gpu::Tfree(phi_pair_data.block_idx_p);
    gpu::Tfree(phi_pair_data.phi_idx_r_p);
    gpu::Tfree(phi_pair_data.phi_idx_s_p);
}

void LFCGpu::construct_density(gpaw::PyDeviceArray &nt_G, const gpaw::PyDeviceArray &rho_MM, int64_t mu_start, int64_t mu_end) const
{
    if (!nt_G.c_contiguous || nt_G.ndim() != 3)
    {
        throw std::invalid_argument("nt_G must be 3D and C-contiguous");
    }
    if (!rho_MM.c_contiguous || rho_MM.ndim() != 2)
    {
        throw std::invalid_argument("rho_MM must be 2D and C-contiguous");
    }
    if (!nt_G.dtype.is(rho_MM.dtype))
    {
        throw std::invalid_argument("dtype mismatch: nt_G and rho_MM must have same dtype");
    }

    const py::dtype dtype = nt_G.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_construct_density<float>(*this, nt_G, rho_MM, mu_start, mu_end); break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_construct_density<double>(*this, nt_G, rho_MM, mu_start, mu_end); break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }

}

void LFCGpu::add_to_density(gpaw::PyDeviceArray &nt_sG, const gpaw::PyDeviceArray &f_sM) const
{
    if (!nt_sG.c_contiguous || nt_sG.ndim() != 4)
    {
        throw std::invalid_argument("nt_sG must be 4D and C-contiguous");
    }
    if (!f_sM.c_contiguous || f_sM.ndim() != 2)
    {
        throw std::invalid_argument("f_sM must be 2D and C-contiguous");
    }
    if (!nt_sG.dtype.is(f_sM.dtype))
    {
        throw std::invalid_argument("dtype mismatch: nt_sG and f_sM must have same dtype");
    }
    if (nt_sG.shape[0] != f_sM.shape[0])
    {
        throw std::invalid_argument("Shape mismatch: nt_sG and f_sM first dimensions must match");
    }

    const py::dtype dtype = nt_sG.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_add_to_density<float>(*this, nt_sG, f_sM); break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_add_to_density<double>(*this, nt_sG, f_sM); break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}

void LFCGpu::calculate_potential_matrix(const gpaw::PyDeviceArray& vt_G, gpaw::PyDeviceArray& out_V_MN,
                                        int64_t mu_start, int64_t mu_end,
                                        std::uintptr_t stream) const
{
    if (!vt_G.c_contiguous || (vt_G.ndim() != 3 && vt_G.ndim() != 4))
    {
        throw std::invalid_argument("vt_G must be 3D or 4D and C-contiguous");
    }
    const int exp_v_ndim = (vt_G.ndim() == 4) ? 3 : 2;
    if (!out_V_MN.c_contiguous || out_V_MN.ndim() != exp_v_ndim)
    {
        throw std::invalid_argument("out_V_MN must be 2D (3D for multi-field) and C-contiguous");
    }
    if (vt_G.ndim() == 4 && vt_G.shape[0] != out_V_MN.shape[0])
    {
        throw std::invalid_argument("Shape mismatch: 4D vt_G and 3D out_V_MN ncomp must match");
    }
    if (!vt_G.dtype.is(out_V_MN.dtype))
    {
        throw std::invalid_argument("dtype mismatch: vt_G and out_V_MN must have same dtype");
    }
    const int64_t nx = static_cast<int64_t>(grid.end_c.x - grid.start_c.x);
    const int64_t ny = static_cast<int64_t>(grid.end_c.y - grid.start_c.y);
    const int64_t nz = static_cast<int64_t>(grid.end_c.z - grid.start_c.z);
    const int sd_off = (vt_G.ndim() == 4) ? 1 : 0;
    if (vt_G.shape[sd_off] != nx || vt_G.shape[sd_off + 1] != ny || vt_G.shape[sd_off + 2] != nz)
    {
        throw std::invalid_argument("vt_G grid shape does not match LFCGpu grid");
    }
    if (mu_start < 0 || mu_end < mu_start)
    {
        throw std::invalid_argument("Invalid mu_start / mu_end range");
    }
    const int64_t mu_loc = mu_end - mu_start;
    if (out_V_MN.shape[sd_off] < mu_loc || (mu_loc > 0 && out_V_MN.shape[sd_off + 1] < phi_data.max_mu))
    {
        throw std::invalid_argument("out_V_MN orbital dimensions too small");
    }

    const py::dtype dtype = vt_G.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_calculate_potential_matrix_phi_pairs<float>(*this, vt_G, out_V_MN, mu_start, mu_end, stream); break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_calculate_potential_matrix_phi_pairs<double>(*this, vt_G, out_V_MN, mu_start, mu_end, stream); break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}

void LFCGpu::calculate_potential_matrices(
    const gpaw::PyDeviceArray& vt_G,
    gpaw::PyDeviceArray& out_V_xMN,
    const gpaw::PyDeviceArray& x_i,
    const gpaw::PyDeviceArray& x_map,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream) const
{
    if (!vt_G.c_contiguous || (vt_G.ndim() != 3 && vt_G.ndim() != 4))
    {
        throw std::invalid_argument("vt_G must be 3D or 4D and C-contiguous");
    }
    if (!out_V_xMN.c_contiguous || out_V_xMN.ndim() != vt_G.ndim())
    {
        throw std::invalid_argument("out_V_xMN must be C-contiguous with matching ndim (3D or 4D)");
    }
    if (vt_G.ndim() == 4 && vt_G.shape[0] != out_V_xMN.shape[0])
    {
        throw std::invalid_argument("Shape mismatch: 4D vt_G and out_V_xMN ncomp must match");
    }
    if (!x_i.c_contiguous || x_i.ndim() != 1 || x_i.shape[0] < phi_data.num_phi)
    {
        throw std::invalid_argument("x_i must be 1D C-contiguous int32 with length >= num_phi");
    }
    if (!x_map.c_contiguous || x_map.ndim() != 1)
    {
        throw std::invalid_argument("x_map must be 1D C-contiguous int32");
    }
    if (!vt_G.dtype.is(out_V_xMN.dtype))
    {
        throw std::invalid_argument("dtype mismatch: vt_G and out_V_xMN must have same dtype");
    }
    const int64_t nx = static_cast<int64_t>(grid.end_c.x - grid.start_c.x);
    const int64_t ny = static_cast<int64_t>(grid.end_c.y - grid.start_c.y);
    const int64_t nz = static_cast<int64_t>(grid.end_c.z - grid.start_c.z);
    const int sd_off = (vt_G.ndim() == 4) ? 1 : 0;
    if (vt_G.shape[sd_off] != nx || vt_G.shape[sd_off + 1] != ny || vt_G.shape[sd_off + 2] != nz)
    {
        throw std::invalid_argument("vt_G grid shape does not match LFCGpu grid");
    }
    if (mu_start < 0 || mu_end < mu_start)
    {
        throw std::invalid_argument("Invalid mu_start / mu_end range");
    }
    const int64_t mu_loc = mu_end - mu_start;
    if (out_V_xMN.shape[sd_off + 1] < mu_loc)
    {
        throw std::invalid_argument("out_V_xMN orbital row dimension is smaller than mu_end - mu_start");
    }
    if (mu_loc > 0 && out_V_xMN.shape[sd_off + 2] < phi_data.max_mu)
    {
        throw std::invalid_argument("out_V_xMN orbital column dimension is smaller than max_mu");
    }

    const py::dtype dtype = vt_G.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_calculate_potential_matrices_phi_pairs<float>(
            *this, vt_G, out_V_xMN, x_i, x_map, mu_start, mu_end, stream);
        break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_calculate_potential_matrices_phi_pairs<double>(
            *this, vt_G, out_V_xMN, x_i, x_map, mu_start, mu_end, stream);
        break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}

void LFCGpu::construct_density_x(
    gpaw::PyDeviceArray& nt_cG,
    const gpaw::PyDeviceArray& rho_cxMM,
    const gpaw::PyDeviceArray& x_i,
    const gpaw::PyDeviceArray& x_map,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream) const
{
    if (!nt_cG.c_contiguous || (nt_cG.ndim() != 3 && nt_cG.ndim() != 4))
    {
        throw std::invalid_argument("nt_cG must be 3D or 4D and C-contiguous");
    }
    if (!rho_cxMM.c_contiguous || rho_cxMM.ndim() != nt_cG.ndim())
    {
        throw std::invalid_argument("rho_cxMM must be C-contiguous with matching ndim (3D or 4D)");
    }
    if (nt_cG.ndim() == 4 && nt_cG.shape[0] != rho_cxMM.shape[0])
    {
        throw std::invalid_argument("Shape mismatch: 4D nt_cG and rho_cxMM ncomp must match");
    }
    if (!x_i.c_contiguous || x_i.ndim() != 1 || x_i.shape[0] < phi_data.num_phi)
    {
        throw std::invalid_argument("x_i must be 1D C-contiguous int32 with length >= num_phi");
    }
    if (!x_map.c_contiguous || x_map.ndim() != 1)
    {
        throw std::invalid_argument("x_map must be 1D C-contiguous int32");
    }
    if (!nt_cG.dtype.is(rho_cxMM.dtype))
    {
        throw std::invalid_argument("dtype mismatch: nt_cG and rho_cxMM must have same dtype");
    }
    const int64_t nx = static_cast<int64_t>(grid.end_c.x - grid.start_c.x);
    const int64_t ny = static_cast<int64_t>(grid.end_c.y - grid.start_c.y);
    const int64_t nz = static_cast<int64_t>(grid.end_c.z - grid.start_c.z);
    const int sd_off = (nt_cG.ndim() == 4) ? 1 : 0;
    if (nt_cG.shape[sd_off] != nx || nt_cG.shape[sd_off + 1] != ny ||
        nt_cG.shape[sd_off + 2] != nz)
    {
        throw std::invalid_argument("nt_cG grid shape does not match LFCGpu grid");
    }
    if (mu_start < 0 || mu_end < mu_start)
    {
        throw std::invalid_argument("Invalid mu_start / mu_end range");
    }
    const int64_t mu_loc = mu_end - mu_start;
    const int row_dim = rho_cxMM.ndim() - 2;
    if (rho_cxMM.shape[row_dim] < mu_loc)
    {
        throw std::invalid_argument("rho_cxMM orbital row dimension is smaller than mu_end - mu_start");
    }
    if (mu_loc > 0 && rho_cxMM.shape[row_dim + 1] < phi_data.max_mu)
    {
        throw std::invalid_argument("rho_cxMM orbital column dimension is smaller than max_mu");
    }

    const py::dtype dtype = nt_cG.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_construct_density_x<float>(
            *this, nt_cG, rho_cxMM, x_i, x_map, mu_start, mu_end, stream);
        break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_construct_density_x<double>(
            *this, nt_cG, rho_cxMM, x_i, x_map, mu_start, mu_end, stream);
        break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}

void LFCGpu::calculate_force_contribution(
    const gpaw::PyDeviceArray& vt_G,
    const gpaw::PyDeviceArray& rhoT_MM,
    gpaw::PyDeviceArray& out_F_vM,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream) const
{
    if (!vt_G.c_contiguous || vt_G.ndim() != 3)
    {
        throw std::invalid_argument("vt_G must be 3D and C-contiguous");
    }
    if (!rhoT_MM.c_contiguous || rhoT_MM.ndim() != 2)
    {
        throw std::invalid_argument("rhoT_MM must be 2D and C-contiguous");
    }
    if (!out_F_vM.c_contiguous || out_F_vM.ndim() != 2 || out_F_vM.shape[0] != 3)
    {
        throw std::invalid_argument("out_F_vM must be 2D (3, Mloc) and C-contiguous");
    }
    if (!vt_G.dtype.is(rhoT_MM.dtype) || !vt_G.dtype.is(out_F_vM.dtype))
    {
        throw std::invalid_argument("dtype mismatch in calculate_force_contribution");
    }
    const int64_t nx = static_cast<int64_t>(grid.end_c.x - grid.start_c.x);
    const int64_t ny = static_cast<int64_t>(grid.end_c.y - grid.start_c.y);
    const int64_t nz = static_cast<int64_t>(grid.end_c.z - grid.start_c.z);
    if (vt_G.shape[0] != nx || vt_G.shape[1] != ny || vt_G.shape[2] != nz)
    {
        throw std::invalid_argument("vt_G grid shape does not match LFCGpu grid");
    }
    if (mu_start < 0 || mu_end < mu_start)
    {
        throw std::invalid_argument("Invalid mu_start / mu_end range");
    }
    const int64_t mu_loc = mu_end - mu_start;
    if (rhoT_MM.shape[0] < mu_loc || out_F_vM.shape[1] < mu_loc)
    {
        throw std::invalid_argument("rhoT_MM / out_F_vM orbital dimension smaller than mu_end - mu_start");
    }
    if (mu_loc > 0 && rhoT_MM.shape[1] < phi_data.max_mu)
    {
        throw std::invalid_argument("rhoT_MM column dimension smaller than max_mu");
    }
    if (spline_pool->get_device_deriv_splines() == nullptr)
    {
        throw std::runtime_error("Device derivative splines are not initialized");
    }
    const int64_t threads_per_block =
        static_cast<int64_t>(block_data.block_shape.x) *
        static_cast<int64_t>(block_data.block_shape.y) *
        static_cast<int64_t>(block_data.block_shape.z);
#ifdef GPAW_CUDA
    constexpr int64_t warp_sz = 32;
#else
    constexpr int64_t warp_sz = 64;
#endif
    if (threads_per_block <= 0 ||
        (threads_per_block % warp_sz) != 0 ||
        (threads_per_block / warp_sz) > kernel_utils::MAX_WARPS_PER_BLOCK)
    {
        throw std::invalid_argument(
            "LFCGpu block_shape must be a non-empty multiple of warpSize for force reduction");
    }

    const py::dtype dtype = vt_G.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_calculate_force_contribution<float>(
            *this, vt_G, rhoT_MM, out_F_vM, mu_start, mu_end, stream);
        break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_calculate_force_contribution<double>(
            *this, vt_G, rhoT_MM, out_F_vM, mu_start, mu_end, stream);
        break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}

void LFCGpu::calculate_force_contribution_x(
    const gpaw::PyDeviceArray& vt_cG,
    const gpaw::PyDeviceArray& rho_pos_cxMM,
    const gpaw::PyDeviceArray& rho_neg_cxMM,
    gpaw::PyDeviceArray& out_F_vM,
    const gpaw::PyDeviceArray& x_i,
    const gpaw::PyDeviceArray& x_map,
    int64_t mu_start,
    int64_t mu_end,
    std::uintptr_t stream) const
{
    if (!vt_cG.c_contiguous || (vt_cG.ndim() != 3 && vt_cG.ndim() != 4))
    {
        throw std::invalid_argument("vt_cG must be 3D or 4D and C-contiguous");
    }
    if (!rho_pos_cxMM.c_contiguous || !rho_neg_cxMM.c_contiguous ||
        rho_pos_cxMM.ndim() != vt_cG.ndim() || rho_neg_cxMM.ndim() != vt_cG.ndim())
    {
        throw std::invalid_argument("rho_pos_cxMM and rho_neg_cxMM must be C-contiguous with matching ndim");
    }
    if (!out_F_vM.c_contiguous || out_F_vM.ndim() != 2 || out_F_vM.shape[0] != 3)
    {
        throw std::invalid_argument("out_F_vM must be 2D (3, Mloc) and C-contiguous");
    }
    if (!x_i.c_contiguous || x_i.ndim() != 1 || x_i.shape[0] < phi_data.num_phi)
    {
        throw std::invalid_argument("x_i must be 1D C-contiguous int32 with length >= num_phi");
    }
    if (!x_map.c_contiguous || x_map.ndim() != 1)
    {
        throw std::invalid_argument("x_map must be 1D C-contiguous int32");
    }
    if (!vt_cG.dtype.is(rho_pos_cxMM.dtype) || !vt_cG.dtype.is(rho_neg_cxMM.dtype) ||
        !vt_cG.dtype.is(out_F_vM.dtype))
    {
        throw std::invalid_argument("dtype mismatch in calculate_force_contribution_x");
    }
    const int sd_off = (vt_cG.ndim() == 4) ? 1 : 0;
    if (vt_cG.ndim() == 4 &&
        (vt_cG.shape[0] != rho_pos_cxMM.shape[0] || vt_cG.shape[0] != rho_neg_cxMM.shape[0]))
    {
        throw std::invalid_argument("ncomp mismatch in calculate_force_contribution_x");
    }
    const int64_t nx = static_cast<int64_t>(grid.end_c.x - grid.start_c.x);
    const int64_t ny = static_cast<int64_t>(grid.end_c.y - grid.start_c.y);
    const int64_t nz = static_cast<int64_t>(grid.end_c.z - grid.start_c.z);
    if (vt_cG.shape[sd_off] != nx || vt_cG.shape[sd_off + 1] != ny || vt_cG.shape[sd_off + 2] != nz)
    {
        throw std::invalid_argument("vt_cG grid shape does not match LFCGpu grid");
    }
    if (mu_start < 0 || mu_end < mu_start)
    {
        throw std::invalid_argument("Invalid mu_start / mu_end range");
    }
    const int64_t mu_loc = mu_end - mu_start;
    if (rho_pos_cxMM.shape[sd_off] != rho_neg_cxMM.shape[sd_off] ||
        rho_pos_cxMM.shape[sd_off + 1] != rho_neg_cxMM.shape[sd_off + 1] ||
        rho_pos_cxMM.shape[sd_off + 2] != rho_neg_cxMM.shape[sd_off + 2] ||
        rho_pos_cxMM.shape[sd_off + 1] < mu_loc ||
        out_F_vM.shape[1] < mu_loc ||
        (mu_loc > 0 && rho_pos_cxMM.shape[sd_off + 2] < phi_data.max_mu))
    {
        throw std::invalid_argument("Invalid rho / out_F_vM dimensions in calculate_force_contribution_x");
    }
    if (spline_pool->get_device_deriv_splines() == nullptr)
    {
        throw std::runtime_error("Device derivative splines are not initialized");
    }
    const int64_t threads_per_block =
        static_cast<int64_t>(block_data.block_shape.x) *
        static_cast<int64_t>(block_data.block_shape.y) *
        static_cast<int64_t>(block_data.block_shape.z);
#ifdef GPAW_CUDA
    constexpr int64_t warp_sz = 32;
#else
    constexpr int64_t warp_sz = 64;
#endif
    if (threads_per_block <= 0 ||
        (threads_per_block % warp_sz) != 0 ||
        (threads_per_block / warp_sz) > kernel_utils::MAX_WARPS_PER_BLOCK)
    {
        throw std::invalid_argument(
            "LFCGpu block_shape must be a non-empty multiple of warpSize for force reduction");
    }

    const py::dtype dtype = vt_cG.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        lfc_gpu_impl::launch_calculate_force_contribution_x<float>(
            *this, vt_cG, rho_pos_cxMM, rho_neg_cxMM, out_F_vM,
            x_i, x_map, mu_start, mu_end, stream);
        break;
    case py::dtype::num_of<double>():
        lfc_gpu_impl::launch_calculate_force_contribution_x<double>(
            *this, vt_cG, rho_pos_cxMM, rho_neg_cxMM, out_F_vM,
            x_i, x_map, mu_start, mu_end, stream);
        break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}

void LFCGpu::lcao_to_grid(
    const gpaw::PyDeviceArray& C_nM,
    gpaw::PyDeviceArray& psit_nG,
    const gpaw::PyDeviceArray* conjphase_i,
    std::uintptr_t stream) const
{
    if (!C_nM.c_contiguous || C_nM.ndim() != 2)
    {
        throw std::invalid_argument("C_nM must be 2D and C-contiguous");
    }
    if (!psit_nG.c_contiguous || psit_nG.ndim() != 4)
    {
        throw std::invalid_argument("psit_nG must be 4D and C-contiguous");
    }
    if (!C_nM.dtype.is(psit_nG.dtype))
    {
        throw std::invalid_argument("dtype mismatch: C_nM and psit_nG must have same dtype");
    }
    if (C_nM.shape[0] != psit_nG.shape[0])
    {
        throw std::invalid_argument("Batch size mismatch between C_nM and psit_nG");
    }
    const int64_t nx = static_cast<int64_t>(grid.end_c.x - grid.start_c.x);
    const int64_t ny = static_cast<int64_t>(grid.end_c.y - grid.start_c.y);
    const int64_t nz = static_cast<int64_t>(grid.end_c.z - grid.start_c.z);
    if (psit_nG.shape[1] != nx || psit_nG.shape[2] != ny || psit_nG.shape[3] != nz)
    {
        throw std::invalid_argument("psit_nG grid shape does not match LFCGpu grid");
    }
    if (C_nM.shape[0] > 0 && C_nM.shape[1] < phi_data.max_mu)
    {
        throw std::invalid_argument("C_nM orbital dimension smaller than max_mu");
    }
    if (conjphase_i != nullptr)
    {
        if (!conjphase_i->c_contiguous || conjphase_i->ndim() != 1)
        {
            throw std::invalid_argument("conjphase_i must be 1D and C-contiguous");
        }
        if (conjphase_i->shape[0] < phi_data.num_phi)
        {
            throw std::invalid_argument("conjphase_i length smaller than num_phi");
        }
        if (!conjphase_i->dtype.is(C_nM.dtype))
        {
            throw std::invalid_argument("conjphase_i dtype must match C_nM dtype");
        }
    }

    const py::dtype dtype = C_nM.dtype;
    switch (dtype.normalized_num())
    {
    case py::dtype::num_of<float>():
        if (conjphase_i != nullptr)
        {
            throw std::invalid_argument("Real lcao_to_grid does not accept complex phases");
        }
        lfc_gpu_impl::launch_lcao_to_grid_real<float>(*this, C_nM, psit_nG, stream);
        break;
    case py::dtype::num_of<double>():
        if (conjphase_i != nullptr)
        {
            throw std::invalid_argument("Real lcao_to_grid does not accept complex phases");
        }
        lfc_gpu_impl::launch_lcao_to_grid_real<double>(*this, C_nM, psit_nG, stream);
        break;
    case py::dtype::num_of<std::complex<float>>():
        lfc_gpu_impl::launch_lcao_to_grid_complex<float>(*this, C_nM, psit_nG, conjphase_i, stream);
        break;
    case py::dtype::num_of<std::complex<double>>():
        lfc_gpu_impl::launch_lcao_to_grid_complex<double>(*this, C_nM, psit_nG, conjphase_i, stream);
        break;
    default:
        throw std::runtime_error("Unsupported dtype");
    }
}
