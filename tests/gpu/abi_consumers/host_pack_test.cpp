// Exact host pack oracle. The old HIP pass visited rows before columns.
// The old CUDA pass visited one complete column at a time. Both accumulated
// each column in increasing row order. Test the legacy scale separately.
#include "../../../src/common/feature_major.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using std::size_t;

template <typename T>
bool identical(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <typename Storage, typename Sum, typename Mean, bool LegacyHip = false>
bool check(size_t rows, size_t cols, bool missing) {
    using Limits = std::numeric_limits<Storage>;
    const Storage values[]{0, -Storage{0}, 1, -1, 3, -7, 19,
        Limits::denorm_min(), -Limits::min(), 0x1p24f, 1, -0x1p24f};
    std::vector<Storage> x(rows * cols);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = values[(i / cols + 7 * (i % cols)) % 12];
    if (missing) {
        x.front() = -Limits::infinity();
        x.back() = Limits::quiet_NaN();
    }
    if (rows > 2) x[cols] = Limits::max();

    std::vector<Storage> stored(x.size());
    std::vector<Mean> means(cols);
    std::vector<int> exponents(cols);
    const bool finite = gafime_gpu_abi::build_feature_major_host<Sum, LegacyHip>(
        x.data(), rows, cols, stored.data(), means.data(), exponents.data());
    if (finite == missing) return false;

    std::vector<Sum> sums(cols, Sum{});
    std::vector<int> old(cols, gafime_gpu_abi::kZeroMagnitudeExponent);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t c = 0; c < cols; ++c) {
            const auto v = x[i * cols + c];
            if (!identical(stored[c * rows + i], v)) return false;
            sums[c] += static_cast<Sum>(v);
            if (v != 0 && std::isfinite(v))
                old[c] = std::max(old[c], std::ilogb(std::fabs(v)));
        }
    }
    if (old != exponents) return false;
    for (size_t c = 0; c < cols; ++c) {
        const Sum divisor = static_cast<Sum>(rows);
        const Mean expected = static_cast<Mean>(LegacyHip
            ? sums[c] * (Sum{1} / divisor) : sums[c] / divisor);
        if (!identical(means[c], expected) &&
            !(std::isnan(means[c]) && std::isnan(expected))) return false;
    }
    return true;
}
}  // namespace

int main() {
    for (unsigned n : {1, 2, 3, 7, 11, 32, 129, 1025}) {
        for (unsigned d : {1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 256}) {
            for (bool missing : {false, true}) {
                if (!check<float, float, float>(n, d, missing) ||
                    !check<float, double, float>(n, d, missing) ||
                    !check<float, double, float, true>(n, d, missing) ||
                    !check<float, double, double>(n, d, missing) ||
                    !check<double, double, double>(n, d, missing)) {
                    std::fprintf(stderr, "pack mismatch n=%u d=%u missing=%d\n", n, d, int(missing));
                    return 1;
                }
            }
        }
    }
    return 0;
}
