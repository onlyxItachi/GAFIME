// Standalone signed-byte CUDA experiment. Return raw H for the existing
// nonbinary decision kernel. No scoring, centering or replay policy here.
#pragma once

#include <cuda_runtime.h>
#include "s61_cut.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gafime_s61::sparse {

constexpr int row_bits = 18;
constexpr int max_rows = 1 << row_bits;

// Bits 0..17 hold the row. Bits 18..26 hold (x - mode) + 255 in [0,510].
// Both -255 and +255 round-trip without narrowing a difference to int8.
struct Entry {
    std::uint32_t bits;
};

struct Layout {
    int n, width;
    int offset[9];
    std::int8_t mode[8];
};

struct Packed {
    Layout layout;
    std::vector<Entry> entries;
};

// Feature-major X only. The same packing may serve multiple targets.
inline Packed pack(const std::vector<std::int8_t>& x, int n, const std::vector<Axis>& axes) {
    const int width = static_cast<int>(axes.size());
    if (n < 3 || n > max_rows || width < 1 || width > 8 ||
        x.size() != static_cast<std::size_t>(width * n)) {
        throw std::invalid_argument("sparse signed feature shape");
    }
    Packed result{};
    Layout& layout = result.layout;
    layout.n = n;
    layout.width = width;
    for (int f = 0; f < width; ++f) {
        const Axis& a = axes[f];
        check(a.mode >= -128 && a.mode <= 127 && a.mode_count > 0 && a.mode_count <= n,
              "sparse axis");
        layout.mode[f] = static_cast<std::int8_t>(a.mode);
        layout.offset[f + 1] = layout.offset[f] + (n - a.mode_count);
    }

    // At most width*n <= 2^21 entries, strictly increasing rows per feature.
    // Buffer requires nonzero storage. An all-constant family has a single
    // unused slot outside every range, with all logical offsets still zero.
    result.entries.reserve(std::max(1, layout.offset[width]));
    for (int f = 0; f < width; ++f) {
        const auto* column = x.data() + f * n;
        for (int i = 0; i < n; ++i) {
            const int delta = int(column[i]) - int(layout.mode[f]);
            if (delta != 0) {
                const auto code = static_cast<std::uint32_t>(delta + 255);
                result.entries.push_back({(code << row_bits) | static_cast<std::uint32_t>(i)});
            }
        }
        check(result.entries.size() == static_cast<std::size_t>(layout.offset[f + 1]),
              "sparse column support");
    }
    if (result.entries.empty()) result.entries.push_back({0});
    return result;
}

// Launch <<<draws, 256>>> with the matching, unmodified pack() output.
// z[draws][n] contains signed bytes from validated bijections of Y. This is
// what permits one total_y = sum(Y) for all draws. The caller owns shape,
// allocation and launch checks and supplies distinct out[draws][width].
// A warp indexes the same offsets and mode. Keep the read-only layout in
// the launch parameters instead of copying it onto every thread's stack.
__global__ void dots(const Entry* entries, const std::int8_t* z,
                     const __grid_constant__ Layout layout, int draws,
                     std::int64_t total_y, std::uint32_t active, std::int64_t* out) {
    static_assert(sizeof(int) == 4, "requires 32-bit CUDA int");
    const int n = layout.n, width = layout.width;
    if (n < 3 || n > max_rows || width < 1 || width > 8 || draws < 1 || draws > 25 ||
        total_y < -128 * n || total_y > 127 * n ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != static_cast<unsigned>(draws) || gridDim.y != 1 || gridDim.z != 1) {
        return;
    }
    const int f = static_cast<int>(threadIdx.x / 32);
    if (f >= width || !(active & (1u << f))) return;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int draw = static_cast<int>(blockIdx.x);
    const int begin = layout.offset[f], end = layout.offset[f + 1];
    const std::int64_t base = total_y * layout.mode[f];
    if (begin == end) {
        if (lane == 0) out[draw * width + f] = base;
        return;  // Warp-uniform. Constant columns need no target loads.
    }

    // Each lane sees <= 8192 terms of magnitude <= 255*128, so every
    // prefix fits in int32. The full correction can exceed 2^32.
    const auto* target = z + draw * n;
    int partial = 0;
    for (int k = begin + lane; k < end; k += 32) {
        const std::uint32_t bits = entries[k].bits;
        const int row = static_cast<int>(bits & (max_rows - 1));
        const int delta = static_cast<int>(bits >> row_bits) - 255;
        partial += delta * int(target[row]);
    }
    // Widen before the first shuffle, including inactive rows' zero terms.
    // |T| < 2^33 and |base| <= 2^32. By bijection H = base + T = sum(x*z)
    // has magnitude <= 2^32 even when the two terms nearly cancel.
    long long sum = static_cast<long long>(partial);
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        const long long peer = __shfl_down_sync(0xffffffffU, sum, step);
        if (lane < step) sum += peer;
    }
    if (lane == 0) out[draw * width + f] = base + sum;
}

}  // namespace gafime_s61::sparse
