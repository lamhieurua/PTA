#pragma once
#ifndef BOURDET_FAST_HPP
#define BOURDET_FAST_HPP

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstddef>

namespace pta::hpc {

/**
 * @brief Cấu trúc tham số cho thuật toán đạo hàm Bourdet thích nghi cục bộ.
 */
struct BourdetParams {
    double L_base = 0.25;
    double L_min = 0.15;
    double L_max = 0.45;
    double eps = 1e-12;
    double floor_val = 1e-6;
};

/**
 * @brief Tính đạo hàm Bourdet log-log tiêu chuẩn (khoảng cách logarit cố định L).
 * 
 * @param t_ptr Con trỏ mảng thời gian t (t > 0, đơn điệu tăng)
 * @param p_ptr Con trỏ mảng áp suất p
 * @param n Số lượng điểm
 * @param L Hệ số khoảng cách logarit
 * @param out_ptr Con trỏ mảng kết quả đạo hàm dp_dlnt
 */
void compute_bourdet_standard(
    const double* t_ptr,
    const double* p_ptr,
    std::size_t n,
    double L,
    double* out_ptr
);

/**
 * @brief Tính đạo hàm Bourdet với cửa sổ làm mượt thích nghi cục bộ (Adaptive MAD Window).
 * Tối ưu hóa song song OpenMP và SIMD AVX2/AVX-512.
 * 
 * @param t_ptr Con trỏ mảng thời gian t
 * @param p_ptr Con trỏ mảng áp suất p
 * @param n Số lượng điểm
 * @param params Tham số cửa sổ thích nghi
 * @param out_ptr Con trỏ mảng kết quả đạo hàm
 */
void compute_bourdet_adaptive(
    const double* t_ptr,
    const double* p_ptr,
    std::size_t n,
    const BourdetParams& params,
    double* out_ptr
);

} // namespace pta::hpc

#endif // BOURDET_FAST_HPP
