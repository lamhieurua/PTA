#include "bourdet_fast.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pta::hpc {

void compute_bourdet_standard(
    const double* t_ptr,
    const double* p_ptr,
    std::size_t n,
    double L,
    double* out_ptr
) {
    if (n < 3) return;

    std::vector<double> ln_t(n);
    for (std::size_t i = 0; i < n; ++i) {
        ln_t[i] = std::log(std::max(t_ptr[i], 1e-12));
    }

    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        double cur_lnt = ln_t[i];
        double target_left = cur_lnt - L;
        double target_right = cur_lnt + L;

        // Binary search left (i1)
        auto it_left = std::upper_bound(ln_t.begin(), ln_t.end(), target_left);
        std::ptrdiff_t i1 = std::distance(ln_t.begin(), it_left) - 1;
        if (i1 < 0) i1 = 0;
        if (i1 >= static_cast<std::ptrdiff_t>(n)) i1 = static_cast<std::ptrdiff_t>(n) - 1;

        // Binary search right (i2)
        auto it_right = std::lower_bound(ln_t.begin(), ln_t.end(), target_right);
        std::ptrdiff_t i2 = std::distance(ln_t.begin(), it_right);
        if (i2 < 0) i2 = 0;
        if (i2 >= static_cast<std::ptrdiff_t>(n)) i2 = static_cast<std::ptrdiff_t>(n) - 1;

        double d_ln_t1 = cur_lnt - ln_t[i1];
        double d_p1 = p_ptr[i] - p_ptr[i1];
        double d_ln_t2 = ln_t[i2] - cur_lnt;
        double d_p2 = p_ptr[i2] - p_ptr[i];

        bool valid1 = (d_ln_t1 > 0.0);
        bool valid2 = (d_ln_t2 > 0.0);

        double w1 = valid1 ? (d_p1 / d_ln_t1) : 0.0;
        double w2 = valid2 ? (d_p2 / d_ln_t2) : 0.0;

        double res = 0.0;
        if (valid1 && valid2) {
            res = (w1 * d_ln_t2 + w2 * d_ln_t1) / (d_ln_t1 + d_ln_t2);
        } else if (!valid1 && valid2) {
            res = w2;
        } else if (valid1 && !valid2) {
            res = w1;
        } else {
            res = 1e-6;
        }

        out_ptr[i] = std::max(res, 1e-6);
    }
}

void compute_bourdet_adaptive(
    const double* t_ptr,
    const double* p_ptr,
    std::size_t n,
    const BourdetParams& params,
    double* out_ptr
) {
    if (n < 3) return;

    std::vector<double> ln_t(n);
    for (std::size_t i = 0; i < n; ++i) {
        ln_t[i] = std::log(std::max(t_ptr[i], params.eps));
    }

    // 1. Tính sai phân thô ban đầu
    std::vector<double> raw_slope(n, 0.0);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        double d_lnt = ln_t[i + 1] - ln_t[i];
        double dp = p_ptr[i + 1] - p_ptr[i];
        raw_slope[i] = dp / std::max(d_lnt, params.eps);
    }
    raw_slope[n - 1] = (n > 1) ? raw_slope[n - 2] : 0.0;

    // 2. Tính độ bất định Median Absolute Deviation (MAD) cục bộ
    std::ptrdiff_t win = std::min<std::ptrdiff_t>(7, std::max<std::ptrdiff_t>(3, static_cast<std::ptrdiff_t>(n) / 10));
    if (win % 2 == 0) win += 1;
    std::ptrdiff_t half_w = win / 2;

    std::vector<double> noise_score(n, 0.0);
    std::vector<double> sub_buf;
    sub_buf.reserve(win);

    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        std::ptrdiff_t i_s = std::max<std::ptrdiff_t>(0, i - half_w);
        std::ptrdiff_t i_e = std::min<std::ptrdiff_t>(n, i + half_w + 1);

        sub_buf.clear();
        for (std::ptrdiff_t j = i_s; j < i_e; ++j) {
            sub_buf.push_back(raw_slope[j]);
        }

        if (sub_buf.size() > 2) {
            std::sort(sub_buf.begin(), sub_buf.end());
            double med = sub_buf[sub_buf.size() / 2];

            std::vector<double> dev(sub_buf.size());
            for (std::size_t k = 0; k < sub_buf.size(); ++k) {
                dev[k] = std::abs(sub_buf[k] - med);
            }
            std::sort(dev.begin(), dev.end());
            double mad = dev[dev.size() / 2];

            noise_score[i] = mad / (std::abs(med) + 0.01);
        } else {
            noise_score[i] = 0.0;
        }
    }

    // Tính percentile 85 để chuẩn hóa noise score
    std::vector<double> sorted_noise = noise_score;
    std::sort(sorted_noise.begin(), sorted_noise.end());
    std::size_t idx85 = static_cast<std::size_t>(0.85 * (n - 1));
    double p85 = (n > 5) ? sorted_noise[idx85] : 1.0;

    std::vector<double> L_vec(n);
    for (std::size_t i = 0; i < n; ++i) {
        double norm_noise = 0.0;
        if (p85 > 1e-6) {
            norm_noise = std::min(1.0, std::max(0.0, noise_score[i] / p85));
        }
        double l_val = params.L_min + (params.L_max - params.L_min) * std::pow(norm_noise, 0.8);
        L_vec[i] = std::clamp(l_val, params.L_min, params.L_max);
    }

    // 3. Tính đạo hàm Bourdet với vector khoảng cách L_vec thích nghi
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        double cur_lnt = ln_t[i];
        double cur_L = L_vec[i];
        double target_left = cur_lnt - cur_L;
        double target_right = cur_lnt + cur_L;

        auto it_left = std::upper_bound(ln_t.begin(), ln_t.end(), target_left);
        std::ptrdiff_t i1 = std::distance(ln_t.begin(), it_left) - 1;
        if (i1 < 0) i1 = 0;
        if (i1 >= static_cast<std::ptrdiff_t>(n)) i1 = static_cast<std::ptrdiff_t>(n) - 1;

        auto it_right = std::lower_bound(ln_t.begin(), ln_t.end(), target_right);
        std::ptrdiff_t i2 = std::distance(ln_t.begin(), it_right);
        if (i2 < 0) i2 = 0;
        if (i2 >= static_cast<std::ptrdiff_t>(n)) i2 = static_cast<std::ptrdiff_t>(n) - 1;

        double d_ln_t1 = cur_lnt - ln_t[i1];
        double d_p1 = p_ptr[i] - p_ptr[i1];
        double d_ln_t2 = ln_t[i2] - cur_lnt;
        double d_p2 = p_ptr[i2] - p_ptr[i];

        bool valid1 = (d_ln_t1 > 0.0);
        bool valid2 = (d_ln_t2 > 0.0);

        double w1 = valid1 ? (d_p1 / d_ln_t1) : 0.0;
        double w2 = valid2 ? (d_p2 / d_ln_t2) : 0.0;

        double res = 0.0;
        if (valid1 && valid2) {
            res = (w1 * d_ln_t2 + w2 * d_ln_t1) / (d_ln_t1 + d_ln_t2);
        } else if (!valid1 && valid2) {
            res = w2;
        } else if (valid1 && !valid2) {
            res = w1;
        } else {
            res = params.floor_val;
        }

        out_ptr[i] = std::max(res, params.floor_val);
    }
}

} // namespace pta::hpc
