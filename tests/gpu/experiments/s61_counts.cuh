// Standalone CUDA experiment. No centering, thresholding or p-value logic.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace gafime_s61 {

// Preserve the 32 packed bits while selecting the signed dp4a overload.
// Both uint32_t -> int conversions are in range, including 0x80000000.
__device__ __forceinline__ int signed_word(std::uint32_t word) {
    return word <= 0x7fffffffU ? static_cast<int>(word) : -1 - static_cast<int>(~word);
}

// Launch <<<draws, 256>>>. The caller checks allocation sizes, shape, device
// and launch errors. x and z are contiguous [width][words], [draws][words]
// respectively. Row zero starts at the low bit, and unused high bits of each
// final word must be zero. out is a distinct [draws][width] buffer.
// Modes 0 and 1 return H = sum(x*z) for signed bytes. Mode 2 returns only
// the size of the intersection of two binary high-level indicator sets.
template <int Mode>
__global__ void dots(const std::uint32_t* x, const std::uint32_t* z,
                     int n, int width, int draws, std::int64_t* out) {
    static_assert(Mode >= 0 && Mode <= 2, "unknown count mode");
    static_assert(sizeof(int) == 4, "requires 32-bit CUDA int");
    if (n < 3 || n > 262144 || width < 1 || width > 8 || draws < 1 ||
        blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != static_cast<unsigned>(draws) || gridDim.y != 1 || gridDim.z != 1) {
        return;  // Invalid shapes produce no output. Never consume an unwritten cell.
    }
    const int feature = static_cast<int>(threadIdx.x / 32);
    if (feature >= width) return;  // Warp-uniform, even for width == 1.
    const int lane = static_cast<int>(threadIdx.x % 32);
    constexpr int rows_per_word = Mode == 2 ? 32 : 4;
    const int words = (n + rows_per_word - 1) / rows_per_word;
    const std::uint64_t draw = blockIdx.x;
    const auto* a = x + feature * words;
    const auto* b = z + draw * words;

    // At most 2,048 four-byte words per lane. Even -128 * -128 repeated
    // throughout gives 2^27 absolute mass per lane. The indicator path has
    // at most 256 words and 8,192 set bits per lane. No cancellation needed.
    int partial = 0;
    for (int i = lane; i < words; i += 32) {
        const std::uint32_t u = a[i], v = b[i];
        if constexpr (Mode == 0) {
#pragma unroll
            for (int shift = 0; shift < 32; shift += 8) {
                // Widen each byte to signed int without relying on plain char.
                const int ax = static_cast<int>(((u >> shift) & 255U) ^ 128U) - 128;
                const int bz = static_cast<int>(((v >> shift) & 255U) ^ 128U) - 128;
                partial += ax * bz;
            }
        } else if constexpr (Mode == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
            static_assert(Mode != 1, "signed dp4a requires sm_61 or newer");
#else
            partial = __dp4a(signed_word(u), signed_word(v), partial);
#endif
        } else {
            partial += __popc(u & v);
        }
    }

    // H may reach 2^32. Widen *before* the first shuffle. Lanes with no
    // words contribute zero and stay active in every full-warp collective.
    long long sum = static_cast<long long>(partial);
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        const long long peer = __shfl_down_sync(0xffffffffU, sum, step);
        if (lane < step) sum += peer;
    }
    if (lane == 0) out[draw * width + feature] = static_cast<std::int64_t>(sum);
}

}  // namespace gafime_s61
