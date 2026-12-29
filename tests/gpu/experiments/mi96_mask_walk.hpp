#pragma once

#include "mi96_sparse_walk.hpp"

namespace gafime_mi96 {

// Bit r of plane q records occupancy of the *paired* target bin 32*q+r.
// For 96 columns and stride 256 each thread visits only one residue r.
struct Support {
    uint32_t low;
    uint32_t middle;
    uint32_t high;
};

template <Layout layout>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline Walk masked_walk(uint32_t thread, uint32_t threads, uint64_t rows, Support occupied) {
    static_assert(layout == Layout::CudaFold || layout == Layout::HipFold);
    const uint32_t residues = occupied.low | occupied.middle | occupied.high;
    const uint32_t even = residues & 0x55555554u;  // Except lane zero.
    const uint32_t odd = residues & 0x2aaaaaaau;   // Except lane 31.
    if (threads != 256u || rows > 0xffffffffull || !(occupied.low & 1u) ||
        !(occupied.high & 0x80000000u) || (even & (even - 1u)) || (odd & (odd - 1u))) {
        return {thread, threads};
    }
    constexpr Walk empty{96u * 96u, 96u * 8u};
    if (thread >= 32u) return empty;

    // Descending reduction strides leave parity until last. With at most
    // two residues of each parity the contracted subtree, in order, is
    // (0 + even) + (odd + 31). In CUDA this precedes the group reduction.
    // In HIP's full LDS tree it follows the group reduction.
    constexpr bool cuda = layout == Layout::CudaFold;
    const uint32_t group = cuda ? thread & 7u : thread >> 2;
    const uint32_t slot = cuda ? thread >> 3 : thread & 3u;
    const uint32_t bit = slot == 0u ? 1u : slot == 3u ? 0x80000000u : slot == 1u ? odd : even;
    if (bit == 0u) return empty;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint32_t r = static_cast<uint32_t>(__ffs(static_cast<int>(bit)) - 1);
#else
    uint32_t r = 0;
    while ((bit >> r) != 1u) ++r;
#endif
    const uint32_t planes = ((occupied.low & bit) ? 1u : 0u)
                          | ((occupied.middle & bit) ? 2u : 0u)
                          | ((occupied.high & bit) ? 4u : 0u);
    // Different columns can be interleaved in one original accumulation.
    // Keep it intact, including the order of occupied terms.
    if (planes & (planes - 1u)) return {32u * group + r, 256u};
    const uint32_t q = planes >> 1;
    const uint32_t x = (3u * (group + 8u - q)) & 7u;
    return {96u * x + 32u * q + r, 96u * 8u};
}

}  // namespace gafime_mi96
