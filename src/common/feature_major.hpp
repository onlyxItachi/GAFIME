#ifndef GAFIME_FEATURE_MAJOR_HPP
#define GAFIME_FEATURE_MAJOR_HPP

#include "covariance_policy.hpp"
#include <cstddef>

namespace gafime_gpu_abi {

// Host-only pack after the ABI has checked sizes. Inputs are row-major,
// destinations are disjoint and preallocated. Parallelism here is across
// columns only. Each column keeps the original ascending addition order.
template <typename Accumulation, bool LegacyHip = false, typename Storage, typename Mean>
inline bool build_feature_major_host(
    const Storage* source,
    std::size_t rows,
    std::size_t cols,
    Storage* resident,
    Mean* means,
    int* exponents
) {
    static_assert(!LegacyHip || (std::is_same_v<Storage, float> &&
        std::is_same_v<Accumulation, double> && std::is_same_v<Mean, float>));
    // ABI 1.0 on HIP specifically multiplies by a rounded reciprocal.
    // CUDA 1.0 and all typed routes divide. Mixed narrows the stored mean
    // on CUDA, while HIP retains it in the accumulation type.
    auto mean = [rows](Accumulation sum) -> Mean {
        if constexpr (LegacyHip) {
            const double inv_rows = 1.0 / static_cast<double>(rows);
            return static_cast<Mean>(sum * inv_rows);
        } else {
            return static_cast<Mean>(sum / static_cast<Accumulation>(rows));
        }
    };

    constexpr std::size_t width = 8;
    bool finite = true;
    std::size_t first = 0;
    for (; cols - first >= width; first += width) {
        FiniteMagnitude<Storage> magnitudes[width]{};
        Accumulation sums[width]{};
        Storage* dest[width];
        for (std::size_t c = 0; c < width; ++c)
            dest[c] = resident + (first + c) * rows;

        for (std::size_t row = 0; row < rows; ++row) {
            const Storage* input = source + row * cols + first;
            for (std::size_t c = 0; c < width; ++c) {
                const Storage value = input[c];
                sums[c] += static_cast<Accumulation>(value);
                magnitudes[c].observe(value);
                dest[c][row] = value;
            }
        }
        for (std::size_t c = 0; c < width; ++c) {
            means[first + c] = mean(sums[c]);
            exponents[first + c] = magnitudes[c].exponent();
            finite = finite && magnitudes[c].all_finite;
        }
    }
    for (std::size_t c = first; c < cols; ++c) {
        FiniteMagnitude<Storage> magnitude;
        Accumulation sum{};
        for (std::size_t row = 0; row < rows; ++row) {
            const Storage value = source[row * cols + c];
            sum += static_cast<Accumulation>(value);
            magnitude.observe(value);
            resident[c * rows + row] = value;
        }
        means[c] = mean(sum);
        exponents[c] = magnitude.exponent();
        finite = finite && magnitude.all_finite;
    }
    return finite;
}

}  // namespace gafime_gpu_abi
#endif
