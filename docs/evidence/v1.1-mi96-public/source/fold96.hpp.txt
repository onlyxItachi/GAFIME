#pragma once

#include <cstdint>

// Local experiment for the mixed fixed-96 CUDA MI score only. No admission or
// dispatch decision survives a kernel invocation, including graph replays.
namespace gafime_cuda_v1::fold96 {

struct Walk {
    uint32_t first;
    uint32_t stride;
};

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr Walk walk(uint32_t thread, uint32_t threads, uint64_t rows, uint32_t valid,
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
    // Move the ordered streams to lanes w, w+8, w+16 of warp zero.
    // warp_reduce_sum must use descending distances 16,8,4,2,1. This
    // adds the original 16 before 31, then reduces the eight warp roots
    // in their original tree. All lanes still participate in every shuffle.
    const uint32_t offset = thread < 8u ? 0u : (thread < 16u ? 2u : 5u);
    const uint32_t y = thread < 8u ? 0u : (thread < 16u ? 95u : 48u);
    const uint32_t x = (3u * (thread & 7u) + offset) & 7u;
    return {thread < 24u ? 96u * x + y : 96u * 96u, 96u * 8u};
}

}  // namespace gafime_cuda_v1::fold96
