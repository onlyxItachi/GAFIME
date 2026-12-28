#ifndef GAFIME_COVARIANCE_POLICY_HPP
#define GAFIME_COVARIANCE_POLICY_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace gafime_gpu_abi {

// Check the actual x dimension before narrowing to dim3. Packed covariance
// uses one block per group of candidates, unpacked one per candidate.
constexpr bool cuda_grid_x_fits(uint64_t blocks) {
    return blocks != 0 && blocks <= INT32_MAX;
}

constexpr bool hip_grid_x_fits(uint64_t blocks, uint32_t threads) {
    // HSA counts work-items, including unused lanes in the final block.
    return blocks != 0 && threads != 0 && blocks <= UINT32_MAX / threads;
}

// One lane per item. Zero means no representable nonempty launch. Bound
// both factors to 32 bits before multiplying, then check the rounded grid.
constexpr uint64_t item_blocks(uint64_t rows, uint64_t width, uint32_t threads) {
    if (rows == 0 || rows > UINT32_MAX || width == 0 || width > UINT32_MAX || threads == 0) {
        return 0;
    }
    return 1 + (rows * width - 1) / threads;
}

constexpr uint32_t cuda_item_blocks(uint64_t rows, uint64_t width, uint32_t threads) {
    const uint64_t blocks = item_blocks(rows, width, threads);
    return cuda_grid_x_fits(blocks) ? static_cast<uint32_t>(blocks) : 0;
}

constexpr uint32_t hip_item_blocks(uint64_t rows, uint64_t width, uint32_t threads) {
    const uint64_t blocks = item_blocks(rows, width, threads);
    return hip_grid_x_fits(blocks, threads) ? static_cast<uint32_t>(blocks) : 0;
}

constexpr int kZeroMagnitudeExponent = std::numeric_limits<int>::min() / 4;
constexpr int kCovarianceSafeExponent = 120;

// The exponent is structural metadata. For positive finite magnitudes,
// ilogb is monotone, so one evaluation at the maximum gives exactly the
// old maximum of all exponents. Keep scanning after a nonfinite value:
// finiteness and the largest *finite* exponent are independent facts.
template <typename T>
struct FiniteMagnitude {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    T maximum{};
    bool all_finite = true;

    void observe(T value) {
        if (std::isfinite(value)) {
            maximum = std::max(maximum, std::fabs(value));
        } else {
            all_finite = false;
        }
    }

    int exponent() const {
        return maximum == T{} ? kZeroMagnitudeExponent : std::ilogb(maximum);
    }
};

template <typename T>
inline FiniteMagnitude<T> finite_magnitude(const T* values, uint64_t count) {
    FiniteMagnitude<T> result;
    for (uint64_t i = 0; i < count; ++i) {
        result.observe(values[i]);
    }
    return result;
}

inline int ceil_log2(uint64_t value) {
    int exponent = 0;
    uint64_t covered = 1;
    while (covered < value && exponent < 63) {
        covered <<= 1;
        ++exponent;
    }
    return exponent;
}

inline int interaction_abs_exponent(
    const int* feature_abs_exponents,
    const uint32_t* combo,
    uint32_t arity
) {
    if (arity == 1) {
        return feature_abs_exponents[combo[0]];
    }
    int64_t exponent = 0;
    for (uint32_t idx = 0; idx < arity; ++idx) {
        const int feature_exponent = feature_abs_exponents[combo[idx]];
        if (feature_exponent == kZeroMagnitudeExponent) {
            return kZeroMagnitudeExponent;
        }
        // A centered value is bounded by twice the raw absolute maximum.
        exponent += static_cast<int64_t>(feature_exponent) + 1;
    }
    return static_cast<int>(std::clamp<int64_t>(
        exponent,
        std::numeric_limits<int>::min(),
        std::numeric_limits<int>::max()
    ));
}

inline bool covariance_requires_scaled_path(
    uint64_t rows,
    int feature_exponent,
    int target_exponent
) {
    if (rows == 0 || feature_exponent == kZeroMagnitudeExponent ||
        target_exponent == kZeroMagnitudeExponent) {
        return false;
    }
    const int64_t row_exponent = ceil_log2(rows);
    const int64_t feature_variance_exponent =
        2 * static_cast<int64_t>(feature_exponent) + row_exponent + 2;
    const int64_t target_variance_exponent =
        2 * static_cast<int64_t>(target_exponent) + row_exponent + 2;
    const int64_t denominator_product_exponent =
        feature_variance_exponent + target_variance_exponent;
    const int64_t safe = kCovarianceSafeExponent;
    return feature_variance_exponent > safe || target_variance_exponent > safe ||
        denominator_product_exponent > safe || feature_variance_exponent < -safe ||
        target_variance_exponent < -safe || denominator_product_exponent < -safe ||
        static_cast<int64_t>(feature_exponent) + row_exponent > safe ||
        static_cast<int64_t>(target_exponent) + row_exponent > safe;
}

}  // namespace gafime_gpu_abi

#endif  // GAFIME_COVARIANCE_POLICY_HPP
