#include "cuda_mi_fold96.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

namespace {

using gafime_cuda_v1::fold96::Walk;
using gafime_cuda_v1::fold96::walk;
constexpr uint32_t bins = 96;
constexpr uint32_t threads = 256;
constexpr auto limit = std::numeric_limits<uint32_t>::max();

void require(bool value, const char* why) {
    if (!value) {
        std::fprintf(stderr, "%s\n", why);
        std::exit(EXIT_FAILURE);
    }
}

// Treat every cell as a distinct, non-associative term. Keep each ordered
// multiply-accumulate stream intact, then remove only empty (positive zero)
// branches of the two descending CUDA shuffle trees. Equality of the full
// tree then also covers any common pattern of empty cells in these columns.
using Warp = std::array<std::string, 32>;

std::string root(Warp& lanes) {
    for (unsigned step = 16; step != 0; step >>= 1) {
        for (unsigned i = 0; i < step; ++i) {
            const auto& right = lanes[i + step];
            if (lanes[i].empty()) {
                lanes[i] = right;
            } else if (!right.empty()) {
                lanes[i] = "(" + lanes[i] + "+" + right + ")";
            }
        }
    }
    return lanes[0];
}

std::string trace(bool fold, bool middle, bool swap_order) {
    Warp roots{};
    for (unsigned w = 0; w < threads / 32; ++w) {
        Warp streams{};
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t tid = 32 * w + lane;
            const Walk p = fold
                ? walk(tid, threads, 300, middle ? 288 : 192, 96, middle ? 96 : 0, 96)
                : Walk{tid, threads};
            if (fold) {
                require(p.stride == 8 * bins && p.first <= bins * bins, "eligible traversal");
            }
            for (auto index = p.first; index < bins * bins; index += p.stride) {
                const auto y = index % bins;
                if (y == 0 || y == 95 || (middle && y == 48)) {
                    streams[lane] += "[" + std::to_string(index) + "]";
                }
            }
        }
        if (swap_order && !w) streams[8].swap(streams[16]);
        roots[w] = root(streams);
    }
    return root(roots);
}

}  // namespace

int main() {
    for (bool middle : {false, true}) {
        require(trace(false, middle, false) == trace(true, middle, false), "ordered term tree");
    }
    require(trace(false, true, false) != trace(true, true, true), "swapped streams control");
    for (uint32_t i = 0; i < threads; ++i) {
        const auto fallback = [i](Walk p) {
            require(p.first == i && p.stride == threads, "must use ordinary traversal");
        };
        if (i < 128) {
            const auto p = walk(i, 128, 3, 3, 1, 1, 1);
            require(p.first == i && p.stride == 128, "128-thread fallback");
        }
        fallback(walk(i, threads, 4, 4, 1, 1, 1));
        fallback(walk(i, threads, 4, 4, 2, 2, 0));
        fallback(walk(i, threads, 4, 4, 0, 3, 1));
        fallback(walk(i, threads, uint64_t{1} + limit, 4, 2, 1, 1));
        fallback(walk(i, threads, limit, 1, limit, 1, 1));
        require(walk(i, threads, limit, limit, limit - 1, 0, 1).stride == 8 * bins,
                "exact 32-bit boundary");
    }
}
