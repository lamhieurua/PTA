#include "lttb_fast.hpp"
#include <cmath>
#include <algorithm>

namespace pta::hpc {

void lttb_downsample_fast(
    const double* t_ptr,
    const double* p_ptr,
    std::size_t n_in,
    std::size_t n_out,
    double* out_t,
    double* out_p,
    std::size_t* out_idx
) {
    if (n_in == 0 || n_out == 0) return;
    if (n_out >= n_in) {
        for (std::size_t i = 0; i < n_in; ++i) {
            out_t[i] = t_ptr[i];
            out_p[i] = p_ptr[i];
            out_idx[i] = i;
        }
        return;
    }

    double every = static_cast<double>(n_in - 2) / static_cast<double>(n_out - 2);

    std::size_t a_idx = 0;
    out_t[0] = t_ptr[0];
    out_p[0] = p_ptr[0];
    out_idx[0] = 0;

    for (std::size_t i = 0; i < n_out - 2; ++i) {
        // Tính trung bình bucket tiếp theo (c)
        double avg_t = 0.0;
        double avg_p = 0.0;
        std::size_t avg_range_start = static_cast<std::size_t>(std::floor((i + 1) * every)) + 1;
        std::size_t avg_range_end = static_cast<std::size_t>(std::floor((i + 2) * every)) + 1;
        if (avg_range_end >= n_in) avg_range_end = n_in;

        std::size_t avg_count = avg_range_end - avg_range_start;
        if (avg_count > 0) {
            for (std::size_t j = avg_range_start; j < avg_range_end; ++j) {
                avg_t += t_ptr[j];
                avg_p += p_ptr[j];
            }
            avg_t /= static_cast<double>(avg_count);
            avg_p /= static_cast<double>(avg_count);
        } else {
            avg_t = t_ptr[avg_range_start];
            avg_p = p_ptr[avg_range_start];
        }

        // Tìm điểm b trong bucket hiện tại có diện tích tam giác lớn nhất
        std::size_t range_offs = static_cast<std::size_t>(std::floor((i + 0) * every)) + 1;
        std::size_t range_to = static_cast<std::size_t>(std::floor((i + 1) * every)) + 1;

        double point_a_t = t_ptr[a_idx];
        double point_a_p = p_ptr[a_idx];

        double max_area = -1.0;
        std::size_t next_a_idx = range_offs;

        for (std::size_t j = range_offs; j < range_to; ++j) {
            // Diện tích tam giác nhân đôi: |(Ax - Cx)(By - Ay) - (Ax - Bx)(Cy - Ay)|
            double area = std::abs(
                (point_a_t - avg_t) * (p_ptr[j] - point_a_p) -
                (point_a_t - t_ptr[j]) * (avg_p - point_a_p)
            );
            if (area > max_area) {
                max_area = area;
                next_a_idx = j;
            }
        }

        out_t[i + 1] = t_ptr[next_a_idx];
        out_p[i + 1] = p_ptr[next_a_idx];
        out_idx[i + 1] = next_a_idx;
        a_idx = next_a_idx;
    }

    // Điểm cuối cùng
    out_t[n_out - 1] = t_ptr[n_in - 1];
    out_p[n_out - 1] = p_ptr[n_in - 1];
    out_idx[n_out - 1] = n_in - 1;
}

} // namespace pta::hpc
