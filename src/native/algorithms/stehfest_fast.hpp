#pragma once
#ifndef STEHFEST_FAST_HPP
#define STEHFEST_FAST_HPP

#include <vector>
#include <functional>
#include <cmath>
#include <cstddef>

namespace pta::hpc {

/**
 * @brief Hằng số trọng số Stehfest constexpr tính toán sẵn cho N=8, N=12, N=16.
 */
struct StehfestWeights {
    static constexpr int MAX_N = 16;
    
    // Bảng hệ số cho N=8
    static constexpr double V8[8] = {
        0.13333333333333333,
        -16.0,
        245.33333333333334,
        -1301.3333333333333,
        3456.0,
        -4864.0,
        3498.6666666666665,
        -1024.0
    };

    // Bảng hệ số cho N=12
    static constexpr double V12[12] = {
        -0.016666666666666666,
        16.02,
        -1249.6,
        27556.266666666666,
        -263884.8,
        1329766.4,
        -3897173.3333333335,
        6912000.0,
        -7602073.6,
        5061632.0,
        -1907712.0,
        314572.8
    };
};

/**
 * @brief Nghịch đảo Laplace bằng thuật toán Gaver-Stehfest bậc cao.
 * 
 * @param t_val Thời gian t > 0
 * @param laplace_func Con trỏ hàm f(s) trong miền Laplace
 * @param N Bậc Stehfest (8, 12, hoặc 16, chẵn)
 * @return double Giá trị nghịch đảo f(t)
 */
double stehfest_inversion_point(
    double t_val,
    const std::function<double(double)>& laplace_func,
    int N = 8
);

/**
 * @brief Nghịch đảo Laplace trên toàn bộ mảng thời gian vector hóa.
 */
void stehfest_inversion_array(
    const double* t_ptr,
    std::size_t n,
    const std::function<double(double)>& laplace_func,
    int N,
    double* out_ptr
);

} // namespace pta::hpc

#endif // STEHFEST_FAST_HPP
