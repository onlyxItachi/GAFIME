#include "mi96_sparse_walk.hpp"
#ifdef GAFIME_TEST_MI96_MASK
#include "mi96_mask_walk.hpp"
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>

namespace {

using gafime_mi96::Walk;
using gafime_mi96::Layout;
using gafime_mi96::walk;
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
// multiply-accumulate stream intact. Remove only empty (+0) branches of
// the backend's tree. Equality of these complete trees covers any common
// pattern of empty cells in the admitted columns.
using Block = std::array<std::string, threads>;

std::string root(Block& lanes, unsigned begin, unsigned size) {
    for (unsigned step = size / 2; step != 0; step >>= 1) {
        for (unsigned i = begin; i < begin + step; ++i) {
            const auto& right = lanes[i + step];
            if (lanes[i].empty()) {
                lanes[i] = right;
            } else if (!right.empty()) {
                lanes[i] = "(" + lanes[i] + "+" + right + ")";
            }
        }
    }
    return lanes[begin];
}

template <Layout layout>
std::string reduce(Block& streams, bool corrupt) {
    if constexpr (layout == Layout::CudaFold) {
        if (corrupt) streams[8].swap(streams[16]);
        Block roots{};
        for (unsigned w = 0; w < threads / 32; ++w) {
            roots[w] = root(streams, w * 32, 32);
        }
        return root(roots, 0, 32);
    } else {
        if (corrupt) {
            if constexpr (layout == Layout::HipFold) {
                streams[2].swap(streams[3]);
            } else {
                streams[16].swap(streams[31]);
            }
        }
        return root(streams, 0, threads);
    }
}

template <Layout layout>
std::string trace(bool use_plan, bool middle, bool corrupt = false) {
    Block streams{};
    for (uint32_t tid = 0; tid < threads; ++tid) {
        const Walk p = use_plan
            ? walk<layout>(tid, threads, 300, middle ? 288 : 192, 96, middle ? 96 : 0, 96)
            : Walk{tid, threads};
        if (use_plan) {
            require(p.stride == 8 * bins && p.first <= bins * bins, "eligible traversal");
        }
        for (auto index = p.first; index < bins * bins; index += p.stride) {
            const auto y = index % bins;
            if (y == 0 || y == 95 || (middle && y == 48)) {
                streams[tid] += "[" + std::to_string(index) + "]";
            }
        }
    }
    return reduce<layout>(streams, corrupt);
}

#ifdef GAFIME_TEST_MI96_MASK
using gafime_mi96::Support;
using gafime_mi96::masked_walk;

// Enumerate occupied bins as a host model of the three ballots. Exercise
// three planes of one residue as well as collisions between different lanes.
template <Layout layout>
void check_mask(std::initializer_list<uint32_t> columns, bool eligible, bool corrupt = false) {
    std::array<uint32_t, 3> mask{};
    std::array<bool, bins> present{};
    for (auto y : columns) {
        require(y < bins, "bad fixture");
        present[y] = true;
        mask[y / 32] |= uint32_t{1} << (y % 32);
    }
    const Support support{mask[0], mask[1], mask[2]};
    Block original{};
    Block compact{};
    for (uint32_t i = 0; i < bins * bins; ++i) {
        if (present[i % bins]) original[i % threads] += "[" + std::to_string(i) + "]";
    }
    for (uint32_t tid = 0; tid < threads; ++tid) {
        const Walk p = masked_walk<layout>(tid, threads, limit, support);
        if (!eligible) {
            require(p.first == tid && p.stride == threads, "unsupported mask");
            continue;
        }
        require(p.first <= bins * bins && (p.stride == 256 || p.stride == 768), "range");
        if (tid >= 32) require(p.first == bins * bins, "idle group");
        for (auto i = p.first; i < bins * bins; i += p.stride) {
            if (present[i % bins]) compact[tid] += "[" + std::to_string(i) + "]";
        }
    }
    if (eligible) {
        if (corrupt) {
            // These are the two interior residues. Exchanging them changes
            // the order even though all the same cells are visited.
            if constexpr (layout == Layout::CudaFold) compact[8].swap(compact[16]);
            else compact[1].swap(compact[2]);
        }
        require((reduce<layout>(original, false) == reduce<layout>(compact, false)) != corrupt,
                "ordered mask terms");
    }
}

template <Layout layout>
void masks() {
    for (uint32_t y = 0; y < bins; ++y) check_mask<layout>({0, y, 95}, true);
    check_mask<layout>({0, 32, 64, 95}, true);
    check_mask<layout>({0, 1, 2, 32, 95}, true);
    check_mask<layout>({0, 1, 2, 32, 95}, true, true);
    check_mask<layout>({0, 1, 30, 31, 32, 33, 62, 63, 64, 65, 94, 95}, true);
    check_mask<layout>({0, 2, 4, 95}, false);
    check_mask<layout>({0, 1, 35, 95}, false);
    check_mask<layout>({0, 31, 63}, false);
    check_mask<layout>({32, 64, 95}, false);
    check_mask<layout>({}, false);
    for (uint32_t i = 0; i < threads; ++i) {
        const Support endpoints{1, 0, 0x80000000u};
        const auto wide = masked_walk<layout>(i, threads, uint64_t{1} + limit, endpoints);
        require(wide.first == i && wide.stride == threads, "mask count limit");
        if (i < 128) {
            const auto half = masked_walk<layout>(i, 128, 2, endpoints);
            require(half.first == i && half.stride == 128, "mask width");
        }
    }
}
#endif

template <Layout layout>
void check() {
    for (bool middle : {false, true}) {
        require(trace<layout>(false, middle) == trace<layout>(true, middle), "ordered term tree");
    }
    require(trace<layout>(false, true) != trace<layout>(true, true, true), "swapped streams control");
    for (uint32_t i = 0; i < threads; ++i) {
        const auto fallback = [i](Walk p) {
            require(p.first == i && p.stride == threads, "must use ordinary traversal");
        };
        if (i < 128) {
            const auto p = walk<layout>(i, 128, 3, 3, 1, 1, 1);
            require(p.first == i && p.stride == 128, "128-thread fallback");
        }
        fallback(walk<layout>(i, threads, 4, 4, 1, 1, 1));
        fallback(walk<layout>(i, threads, 4, 4, 2, 2, 0));
        fallback(walk<layout>(i, threads, 4, 4, 0, 3, 1));
        fallback(walk<layout>(i, threads, uint64_t{1} + limit, 4, 2, 1, 1));
        fallback(walk<layout>(i, threads, limit, 1, limit, 1, 1));
        require(walk<layout>(i, threads, limit, limit, limit - 1, 0, 1).stride == 8 * bins,
                "exact 32-bit boundary");
    }
}

}  // namespace

int main() {
#ifdef GAFIME_TEST_MI96_MASK
    masks<Layout::CudaFold>();
    masks<Layout::HipFold>();
#endif
    check<Layout::CudaFold>();
    check<Layout::HipSkip>();
    check<Layout::HipFold>();
    require(trace<Layout::HipFold>(false, true) != trace<Layout::CudaFold>(false, true),
            "CUDA and HIP term trees must remain distinct");
}
