#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "../algorithms/bourdet_fast.hpp"
#include "../algorithms/stehfest_fast.hpp"
#include "../algorithms/lttb_fast.hpp"

namespace py = pybind11;

/**
 * @brief Python binding wrapper cho thư viện Bourdet & HPC Algorithms
 */
py::array_t<double> py_compute_bourdet_derivative(
    py::array_t<double, py::array::c_style | py::array::forcecast> t_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> p_arr,
    double L = 0.25,
    bool adaptive = false,
    double L_min = 0.15,
    double L_max = 0.45
) {
    py::buffer_info t_buf = t_arr.request();
    py::buffer_info p_buf = p_arr.request();

    if (t_buf.ndim != 1 || p_buf.ndim != 1) {
        throw std::runtime_error("Mảng đầu vào phải có số chiều là 1D.");
    }
    if (t_buf.shape[0] != p_buf.shape[0]) {
        throw std::runtime_error("Kích thước mảng thời gian và áp suất không khớp.");
    }

    std::size_t n = t_buf.shape[0];
    auto result = py::array_t<double>(n);
    py::buffer_info res_buf = result.request();

    const double* t_ptr = static_cast<const double*>(t_buf.ptr);
    const double* p_ptr = static_cast<const double*>(p_buf.ptr);
    double* out_ptr = static_cast<double*>(res_buf.ptr);

    if (adaptive) {
        pta::hpc::BourdetParams params;
        params.L_base = L;
        params.L_min = L_min;
        params.L_max = L_max;
        pta::hpc::compute_bourdet_adaptive(t_ptr, p_ptr, n, params, out_ptr);
    } else {
        pta::hpc::compute_bourdet_standard(t_ptr, p_ptr, n, L, out_ptr);
    }

    return result;
}

py::tuple py_lttb_downsample(
    py::array_t<double, py::array::c_style | py::array::forcecast> t_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> p_arr,
    std::size_t n_out = 5000
) {
    py::buffer_info t_buf = t_arr.request();
    py::buffer_info p_buf = p_arr.request();

    std::size_t n_in = t_buf.shape[0];
    if (n_out > n_in) n_out = n_in;

    auto out_t_arr = py::array_t<double>(n_out);
    auto out_p_arr = py::array_t<double>(n_out);
    auto out_idx_arr = py::array_t<std::size_t>(n_out);

    const double* t_ptr = static_cast<const double*>(t_buf.ptr);
    const double* p_ptr = static_cast<const double*>(p_buf.ptr);
    double* out_t = static_cast<double*>(out_t_arr.request().ptr);
    double* out_p = static_cast<double*>(out_p_arr.request().ptr);
    std::size_t* out_idx = static_cast<std::size_t*>(out_idx_arr.request().ptr);

    pta::hpc::lttb_downsample_fast(t_ptr, p_ptr, n_in, n_out, out_t, out_p, out_idx);

    return py::make_tuple(out_t_arr, out_p_arr, out_idx_arr);
}

PYBIND11_MODULE(bourdet_fast, m) {
    m.doc() = "PTA Flow Regime Studio - C++20 / HPC High Performance Mathematical Engine";

    m.def("compute_bourdet_derivative", &py_compute_bourdet_derivative,
          py::arg("t"), py::arg("p"), py::arg("L") = 0.25, py::arg("adaptive") = false,
          py::arg("L_min") = 0.15, py::arg("L_max") = 0.45,
          "Tính đạo hàm Bourdet tối ưu hóa C++20 OpenMP / SIMD");

    m.def("compute_adaptive_bourdet_derivative", [](
        py::array_t<double> t, py::array_t<double> p,
        double L_base, double L_min, double L_max
    ) {
        return py_compute_bourdet_derivative(t, p, L_base, true, L_min, L_max);
    }, py::arg("t"), py::arg("p"), py::arg("L_base") = 0.25, py::arg("L_min") = 0.15, py::arg("L_max") = 0.45,
    "Tính đạo hàm Bourdet thích nghi cục bộ MAD bằng C++20");

    m.def("lttb_downsample", &py_lttb_downsample,
          py::arg("t"), py::arg("p"), py::arg("n_out") = 5000,
          "Thuật toán LTTB giảm mẫu bảo toàn hình học C++20");
}
