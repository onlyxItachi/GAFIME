#pragma once

#include <cstdint>

// Local experiment for the mixed fixed-96 MI score only. No admission or
// dispatch decision survives a kernel invocation, including graph replays.
namespace gafime_mi96 {

enum class Layout { CudaFold, HipSkip, HipFold };

struct Walk {
    uint32_t first;
    uint32_t stride;
};

template <Layout layout>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr Walk walk(uint32_t thread, uint32_t threads, uint64_t rows, uint64_t valid,
                    uint32_t low, uint32_t middle, uint32_t high) {
    // The marginals cover exactly the finite pairs counted by the joint bins.
    // Widen before adding. Prove every other target column is empty on this
    // candidate, regardless of other candidates, invalid pairs or permutations.
    if (threads != 256u || rows > 0xffffffffull || low == 0 || high == 0 ||
        static_cast<uint64_t>(low) + middle + high != valid) {
        return {thread, threads};
    }
    // 96*x + y = 32*w + lane (mod 256). In warp w, lanes 0, 31, 16
    // own y = 0, 95, 48 and start at x = 3*w + {0,2,5} (mod 8).
    // Here w is a 32-thread address group. It does not depend on HIP wave size.
    uint32_t group;
    uint32_t column;
    if constexpr (layout == Layout::CudaFold) {
        // Move to w, w+8, w+16 of warp zero. The descending shuffle distances
        // 16 then 8 add middle before high. Distances 4,2,1 reduce warp roots.
        group = thread & 7u;
        column = thread >> 3;
    } else if constexpr (layout == Layout::HipFold) {
        // HIP instead reduces the 256 MI leaves at descending LDS strides.
        // Encode low, middle and high as 0,2,3 in group w. Steps 16,8,4
        // now combine the same groups as 128,64,32, then 2,1 add middle
        // before high. Even empty threads still participate in all barriers.
        group = thread >> 2;
        const uint32_t slot = thread & 3u;
        column = slot == 0u ? 0u : slot == 3u ? 1u : slot == 2u ? 2u : 3u;
    } else {
        // Control for skipping empty cells without moving any stream.
        group = thread >> 5;
        const uint32_t slot = thread & 31u;
        column = slot == 0u ? 0u : slot == 31u ? 1u : slot == 16u ? 2u : 3u;
    }
    const uint32_t offset = column == 0u ? 0u : (column == 1u ? 2u : 5u);
    const uint32_t y = column == 0u ? 0u : (column == 1u ? 95u : 48u);
    const uint32_t x = (3u * group + offset) & 7u;
    return {group < 8u && column < 3u ? 96u * x + y : 96u * 96u, 96u * 8u};
}

}  // namespace gafime_mi96
