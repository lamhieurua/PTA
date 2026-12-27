#pragma once
#ifndef LTTB_FAST_HPP
#define LTTB_FAST_HPP

#include <vector>
#include <cstddef>

namespace pta::hpc {

/**
 * @brief Thuật toán LTTB (Largest Triangle Three Buckets) giảm mẫu chuỗi thời gian áp suất.
 * Bảo toàn hình thái, cực trị và độ dốc Bourdet.
 * 
 * @param t_ptr Mảng thời gian t (đơn điệu tăng)
 * @param p_ptr Mảng áp suất p
 * @param n_in Số lượng điểm đầu vào
 * @param n_out Số lượng điểm đầu ra mong muốn
 * @param out_t Mảng thời gian sau giảm mẫu (kích thước n_out)
 * @param out_p Mảng áp suất sau giảm mẫu (kích thước n_out)
 * @param out_idx Mảng chỉ số gốc của các điểm được chọn
 */
void lttb_downsample_fast(
    const double* t_ptr,
    const double* p_ptr,
    std::size_t n_in,
    std::size_t n_out,
    double* out_t,
    double* out_p,
    std::size_t* out_idx
);

} // namespace pta::hpc

#endif // LTTB_FAST_HPP
