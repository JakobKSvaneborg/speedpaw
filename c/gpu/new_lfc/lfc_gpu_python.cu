#include <pybind11/pybind11.h>
#include "device_arrays/pybind_cupy_type_caster.hpp"

#include "lfc_gpu.cuh"
#include "lfc_builder_gpu.hpp"
#include "new_lfc/lfc_builder.hpp"
#include "spline_pool_gpu.cuh"
#include "lfc_gpu_python.hpp"
#include <cstdint>
#include <memory>
#include <utility>


namespace py = pybind11;

void bind_lfc_gpu(py::module_ m, py::class_<LFCBuilder> builder_cls)
{
    py::class_<LFCGpu> cls(m, "LFCGpu");
    cls.doc() = "Control object for GPU-LFC calculations (new LFC). No Python constructor: must be constructed using LFCBuilder";

    cls.def("add_to_density", &LFCGpu::add_to_density,
        py::arg("nt_sG"), py::arg("f_sM"));
    cls.def("construct_density", &LFCGpu::construct_density,
        py::arg("nt_G"), py::arg("rho_MM"), py::arg("mu_start"), py::arg("mu_end"));
    cls.def("calculate_potential_matrix", &LFCGpu::calculate_potential_matrix,
        py::arg("vt_G"), py::arg("out_V_MN"), py::arg("mu_start"), py::arg("mu_end"),
        py::arg("stream") = 0);
    cls.def("calculate_potential_matrices", &LFCGpu::calculate_potential_matrices,
        py::arg("vt_G"), py::arg("out_V_xMN"), py::arg("x_i"), py::arg("x_map"),
        py::arg("mu_start"), py::arg("mu_end"), py::arg("stream") = 0);
    cls.def("construct_density_x", &LFCGpu::construct_density_x,
        py::arg("nt_cG"), py::arg("rho_cxMM"), py::arg("x_i"), py::arg("x_map"),
        py::arg("mu_start"), py::arg("mu_end"), py::arg("stream") = 0);
    cls.def("calculate_force_contribution", &LFCGpu::calculate_force_contribution,
        py::arg("vt_G"), py::arg("rhoT_MM"), py::arg("out_F_vM"),
        py::arg("mu_start"), py::arg("mu_end"), py::arg("stream") = 0);
    cls.def("calculate_force_contribution_x", &LFCGpu::calculate_force_contribution_x,
        py::arg("vt_cG"), py::arg("rho_pos_cxMM"), py::arg("rho_neg_cxMM"),
        py::arg("out_F_vM"), py::arg("x_i"), py::arg("x_map"),
        py::arg("mu_start"), py::arg("mu_end"), py::arg("stream") = 0);
    cls.def("lcao_to_grid",
        [](const LFCGpu& self,
           const gpaw::PyDeviceArray& C_nM,
           gpaw::PyDeviceArray& psit_nG,
           py::object conjphase_obj,
           std::uintptr_t stream)
        {
            if (conjphase_obj.is_none())
            {
                self.lcao_to_grid(C_nM, psit_nG, nullptr, stream);
            }
            else
            {
                gpaw::PyDeviceArray conjphase(conjphase_obj);
                self.lcao_to_grid(C_nM, psit_nG, &conjphase, stream);
            }
        },
        py::arg("C_nM"), py::arg("psit_nG"),
        py::arg("conjphase_i") = py::none(),
        py::arg("stream") = 0);


    // Bind build helper
    builder_cls.def("build_gpu", [](LFCBuilder& self, std::shared_ptr<const SplinePoolGpu> spline_pool)
    {
        return LFCBuilderGpu::build(std::move(self), std::move(spline_pool));
    }, "Builds GPU-side LFC object");
}

void bind_gpu_spline_pool(pybind11::module_ m)
{
    // Expose so that we can keep reference to the pool alive on Python side.
    // Also expose construction from CPU-side pool.
    py::class_<SplinePoolGpu, py::smart_holder> cls(m, "SplinePoolGpu");
    cls.doc() = "C++ side object that holds GPU splines.";

    cls.def(py::init<const SplinePool&>(), py::arg("spline_pool_cpu"), "Construct from SplinePoolCpu");
}
