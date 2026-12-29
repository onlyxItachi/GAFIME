#include "../../../src/common/covariance_policy.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace {

// Launch limits are block counts. Exercise both covariance grids without
// allocating inputs or submitting an invalid launch to a device.
using gafime_gpu_abi::cuda_grid_x_fits;
using gafime_gpu_abi::hip_grid_x_fits;
static_assert(!cuda_grid_x_fits(0) && cuda_grid_x_fits(1));
static_assert(cuda_grid_x_fits(2'147'483'647) && !cuda_grid_x_fits(2'147'483'648ULL));
static_assert(!cuda_grid_x_fits(4'294'967'297ULL) && !cuda_grid_x_fits(UINT64_MAX));
static_assert(!hip_grid_x_fits(0, 256) && !hip_grid_x_fits(1, 0));
static_assert(hip_grid_x_fits(1, 256) && hip_grid_x_fits(16'777'215, 256));
static_assert(!hip_grid_x_fits(16'777'216, 256) && !hip_grid_x_fits(UINT64_MAX, 256));
// 4,294,967,264 candidates fill the last admissible packed HIP grid.
// One more candidate would round up to exactly 2^32 work-items.
static_assert(hip_grid_x_fits(134'217'727, 32) && !hip_grid_x_fits(134'217'728, 32));
static_assert(cuda_grid_x_fits(134'217'728));
static_assert(!hip_grid_x_fits(4'294'967'297ULL, 32));

// Selected metrics and materialization map one item to each lane. Reject
// overflow before forming the product, even when it would wrap to two.
using gafime_gpu_abi::hip_item_blocks;
static_assert(hip_item_blocks(0, 1, 256) == 0 && hip_item_blocks(1, 0, 256) == 0);
static_assert(hip_item_blocks(1, 1, 0) == 0 && hip_item_blocks(1, 257, 256) == 2);
static_assert(hip_item_blocks(4'294'967'040ULL, 1, 256) == 16'777'215);
static_assert(hip_item_blocks(4'294'967'041ULL, 1, 256) == 0);
static_assert(hip_item_blocks(256, 16'777'215, 256) == 16'777'215);
static_assert(hip_item_blocks(256, 16'777'216, 256) == 0);
static_assert(hip_item_blocks(UINT32_MAX, UINT32_MAX, 256) == 0);
static_assert(hip_item_blocks(UINT64_MAX / 2 + 2, 2, 256) == 0);
static_assert(hip_item_blocks(1, (1ULL << 32) + 1, 256) == 0);
static_assert(hip_item_blocks(2, UINT64_MAX / 2 + 2, 256) == 0);
using gafime_gpu_abi::cuda_item_blocks;
static_assert(cuda_item_blocks(0, 1, 256) == 0 && cuda_item_blocks(1, 0, 256) == 0);
static_assert(cuda_item_blocks(1, 1, 0) == 0 && cuda_item_blocks(1, 257, 256) == 2);
static_assert(cuda_item_blocks(INT32_MAX, 256, 256) == INT32_MAX);
static_assert(cuda_item_blocks(1ULL << 31, 256, 256) == 0);
static_assert(cuda_item_blocks(1ULL << 31, 512, 256) == 0);
static_assert(cuda_item_blocks(1, (1ULL << 32) + 1, 256) == 0);
static_assert(cuda_item_blocks(UINT64_MAX / 2 + 2, 2, 256) == 0);

// Check both launcher access patterns at every prefix. The old scan kept
// inspecting finite magnitudes even after it saw a nonfinite value.
template <typename T>
bool check(const char* label, const std::vector<T>& values) {
    gafime_gpu_abi::FiniteMagnitude<T> running;
    int exponent = gafime_gpu_abi::kZeroMagnitudeExponent;
    bool finite = true;
    for (std::size_t i = 0; i <= values.size(); ++i) {
        if (i != 0) {
            const T value = values[i - 1];
            running.observe(value);
            if (!std::isfinite(value)) {
                finite = false;
            } else if (value != T{0}) {
                exponent = std::max(exponent, std::ilogb(std::fabs(value)));
            }
        }
        const auto batch = gafime_gpu_abi::finite_magnitude(values.data(), i);
        if (running.all_finite != finite || running.exponent() != exponent ||
            batch.all_finite != finite || batch.exponent() != exponent) {
            std::fprintf(stderr,
                "%s (%zu-byte, prefix %zu): expected finite/exponent %d/%d, "
                "running %d/%d, batch %d/%d\n",
                label, sizeof(T), i, finite, exponent, running.all_finite,
                running.exponent(), batch.all_finite, batch.exponent());
            return false;
        }
    }
    return true;
}

template <typename T>
bool check_target_facts() {
    using Word = std::conditional_t<std::is_same_v<T, float>, std::uint32_t, std::uint64_t>;
    constexpr Word sign = Word{1} << (std::numeric_limits<Word>::digits - 1);
    // Set input bits directly. The expected equality must not depend on
    // floating comparisons or arithmetic under a flush-to-zero mode.
    constexpr T minus_zero = std::bit_cast<T>(sign);
    constexpr T tiny = std::bit_cast<T>(Word{1});
    constexpr T minus_tiny = std::bit_cast<T>(sign | Word{1});
    constexpr T next = std::bit_cast<T>(std::bit_cast<Word>(T{1}) + Word{1});
    constexpr T inf = std::numeric_limits<T>::infinity();
    constexpr T nan = std::numeric_limits<T>::quiet_NaN();
    const auto verify = [](const char* label, const std::vector<T>& y, bool constant) {
        const auto full = gafime_gpu_abi::finite_magnitude(y.data(), y.size());
        for (const bool legacy : {false, true}) {
            const auto facts = gafime_gpu_abi::precision_target_facts(y.data(), y.size(), legacy);
            const auto& m = facts.magnitude;
            if (facts.constant_mi_target != (constant && !legacy) ||
                m.all_finite != full.all_finite || m.exponent() != full.exponent() ||
                std::bit_cast<Word>(m.maximum) != std::bit_cast<Word>(full.maximum)) {
                std::fprintf(stderr, "%s (%zu-byte, %zu rows, legacy=%d): target facts mismatch\n",
                             label, sizeof(T), y.size(), legacy);
                return false;
            }
        }
        return true;
    };

    // One prefix member, then 4 KiB comparison blocks. Include exact
    // boundaries, partial tails and both signs of a nonzero subnormal.
    constexpr std::size_t block = 4096 / sizeof(T);
    if (!verify("empty", {}, false)) return false;
    for (std::size_t n = 2; n <= 5; ++n) {
        std::vector<T> y(n, T{1});
        y[1] = next;
        if (!verify("short target", y, false)) return false;
    }
    for (const std::size_t n : {std::size_t{1}, std::size_t{2}, block - 1, block,
                                block + 1, block + 2, 2 * block + 1, 2 * block + 3}) {
        for (const T value : {T{1}, T{-3.25}, tiny, minus_tiny}) {
            if (!verify("constant", std::vector<T>(n, value), true)) return false;
        }
        std::vector<T> zeros(n, minus_zero);
        for (std::size_t i = 1; i < n; i += 2) zeros[i] = T{0};
        if (!verify("signed zeros", zeros, true)) return false;
    }

    constexpr std::size_t rows = 5 * block + 3;
    for (const std::size_t i : {std::size_t{0}, std::size_t{1}, block, block + 1, rows / 2,
                                2 * block + 1, rows - 2, rows - 1}) {
        std::vector<T> y(rows, T{1});
        y[i] = next;
        if (!verify("one ULP", y, false)) return false;
        std::fill(y.begin(), y.end(), minus_zero);
        y[i] = tiny;
        if (!verify("zero vs subnormal", y, false)) return false;
        std::fill(y.begin(), y.end(), tiny);
        y[i] = minus_tiny;
        if (!verify("subnormal sign", y, false)) return false;
    }

    // This entire second block is internally constant, but differs from
    // both its neighbors. The cheap probes all see the original value.
    std::vector<T> y(rows, T{1});
    std::fill_n(y.begin() + block + 1, block, -T{1});
    if (!verify("adjacent block link", y, false)) return false;
    for (const T bad : {inf, -inf, nan}) {
        if (!verify("constant nonfinite", std::vector<T>(rows, bad), false)) return false;
        y.assign(rows, T{1});
        y[block + 1] = bad;
        y[rows - 2] = -std::numeric_limits<T>::max();
        if (!verify("finite maximum after nonfinite", y, false)) return false;
    }
    y.assign(2 * block + 3, T{-8});
    y[y.size() - 2] = T{1};
    y.back() = T{0};
    return verify("maximum in skipped prefix", y, false);
}

template <typename T>
bool check_scaling() {
    const auto exponent = [](T value) {
        return gafime_gpu_abi::finite_magnitude(&value, 1).exponent();
    };
    const int target = exponent(T{1});
    const auto scaled = [target](int feature) {
        return gafime_gpu_abi::covariance_requires_scaled_path(256, feature, target);
    };
    // With 256 rows and target exponent 0 the denominator reaches +120 at
    // feature exponent 50 and feature variance reaches -120 at -65.
    if (scaled(exponent(T{0x1p50})) || !scaled(exponent(T{-0x1p51})) ||
        scaled(exponent(T{-0x1p-65})) || !scaled(exponent(T{0x1p-66}))) return false;

    const std::uint32_t combo[] = {0, 1};
    int features[] = {exponent(T{0x1p24}), exponent(T{-0x1p24})};
    const auto pair = [&] {
        return gafime_gpu_abi::interaction_abs_exponent(features, combo, 2);
    };
    if (pair() != 50 || scaled(pair())) return false;
    features[0] = exponent(T{0x1p25});
    if (pair() != 51 || !scaled(pair())) return false;
    features[1] = exponent(-T{0});
    return pair() == gafime_gpu_abi::kZeroMagnitudeExponent && !scaled(pair());
}

template <typename T>
bool test() {
    using Limits = std::numeric_limits<T>;
    static_assert(Limits::is_iec559 && Limits::radix == 2);
    constexpr int smallest = Limits::min_exponent - Limits::digits;
    // Probe the active FP environment so flush-to-zero cannot turn both
    // implementations' subnormal cases into matching tests of zero.
    volatile T normal = Limits::min();
    const T tiny = std::scalbn(normal, 1 - Limits::digits);
    const T below_normal = std::nextafter(Limits::min(), T{0});
    const T inf = Limits::infinity();
    const T nan = Limits::quiet_NaN();
    if (tiny == T{0} || tiny != Limits::denorm_min() || std::ilogb(tiny) != smallest ||
        below_normal == T{0} || std::ilogb(below_normal) != Limits::min_exponent - 2 ||
        std::isfinite(inf) || std::isfinite(nan)) {
        std::fprintf(stderr, "Expected IEEE subnormals and nonfinites (%zu-byte)\n", sizeof(T));
        return false;
    }
    if (!check<T>("empty", {}) ||
        !check<T>("extremes", {T{0}, -T{0}, -tiny, below_normal, -Limits::min(),
                               std::nextafter(T{1}, T{0}), T{1}, -Limits::max(), tiny}) ||
        !check<T>("NaN", {nan, T{0}, -tiny, Limits::max(), -nan}) ||
        !check<T>("+inf", {T{1}, inf, -T{8}, T{0}}) ||
        !check<T>("-inf", {-inf, inf, nan, -T{0}})) return false;

    // Fixed draw order and mapping across standard library implementations.
    std::mt19937 random(0xc0ffeeu);
    constexpr int powers = Limits::max_exponent - smallest;
    for (std::size_t n = 1; n <= 129; ++n) {
        std::vector<T> values(n);
        for (T& value : values) {
            const T mantissa = T{1} + static_cast<T>(random() % 256) / T{256};
            const T signed_value = random() % 2 ? mantissa : -mantissa;
            value = std::scalbn(signed_value, smallest + static_cast<int>(random() % powers));
        }
        if (n % 3 == 0) values[n / 2] = nan;
        if (!check("random", values)) return false;
    }
    if (check_scaling<T>()) return true;
    std::fprintf(stderr, "Unexpected covariance scaling boundary (%zu-byte)\n", sizeof(T));
    return false;
}

}  // namespace

int main() {
    return check_target_facts<float>() && check_target_facts<double>() &&
           test<float>() && test<double>() ? 0 : 1;
}
