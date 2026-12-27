#include "stehfest_fast.hpp"
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pta::hpc {

double stehfest_inversion_point(
    double t_val,
    const std::function<double(double)>& laplace_func,
    int N
) {
    if (t_val <= 0.0) return 0.0;
    constexpr double LN2 = 0.693147180559945309417;
    double ln2_over_t = LN2 / t_val;
    double sum = 0.0;

    if (N == 12) {
        for (int i = 0; i < 12; ++i) {
            double s = (i + 1) * ln2_over_t;
            double fs = laplace_func(s);
            sum += StehfestWeights::V12[i] * fs;
        }
    } else {
        // Mặc định N=8
        for (int i = 0; i < 8; ++i) {
            double s = (i + 1) * ln2_over_t;
            double fs = laplace_func(s);
            sum += StehfestWeights::V8[i] * fs;
        }
    }

    return ln2_over_t * sum;
}

void stehfest_inversion_array(
    const double* t_ptr,
    std::size_t n,
    const std::function<double(double)>& laplace_func,
    int N,
    double* out_ptr
) {
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        out_ptr[i] = stehfest_inversion_point(t_ptr[i], laplace_func, N);
    }
}

} // namespace pta::hpc
