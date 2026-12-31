#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx1150__)
#error "Local packed MI96 requires gfx1150"
#endif
// ROCm 10.2 does not define a static wavefront size macro. This
// wave32-only builtin is unavailable to a -mwavefrontsize64 image.
static_assert(__builtin_amdgcn_is_invocable(__builtin_amdgcn_ballot_w32),
              "Local packed MI96 requires wave32");
#endif

// Experimental gfx1150 wave32 device helper. The launcher admits only
// 1 <= rows < 2^25, 256x1x1 blocks and mixed (float, double, double) MI96.
// Each block owns one candidate. Exactly one add per retained input row.
// No device fallback, truncation, sentinel score or dynamic allocation.
namespace gafime_rocm_v1::packed_mi {

template <std::uint32_t Arity>
struct Mixed96 {
    static_assert(Arity == 1 || Arity == 2);
    using U = std::uint32_t;
    static constexpr U bins = 96, threads = 256;
    static constexpr bool packed = true;

    U hist_x[bins], hist_y[bins];
    U joint[bins * bins / 2];  // range planes, then packed counts, then tree
    U tape[threads], events;   // 512 tokens, then 96 endpoints + 128 payload words

    // Default (non-wave) extrema path. Signed-zero ties take the right
    // operand, as in precision_min/max. The last five references point
    // to distinct shared scalars outside this object. Call clear next.
    __device__ __forceinline__ void range(
        float lx, float hx, float ly, float hy, std::uint64_t count,
        float& min_x, float& max_x, float& min_y, float& max_y,
        std::uint64_t& valid_count
    ) {
        const U t = threadIdx.x;
        joint[t] = __float_as_uint(lx);
        joint[256 + t] = __float_as_uint(hx);
        joint[512 + t] = __float_as_uint(ly);
        joint[768 + t] = __float_as_uint(hy);
        joint[1024 + t] = static_cast<U>(count);
        __syncthreads();
        for (U d = 128; d; d >>= 1) {
            if (t < d) {
                choose<false>(t, d);
                choose<true>(256 + t, d);
                choose<false>(512 + t, d);
                choose<true>(768 + t, d);
                joint[1024 + t] += joint[1024 + t + d];
            }
            __syncthreads();
        }
        // Only thread zero clears these five slots in clear().
        if (t == 0) {
            min_x = __uint_as_float(joint[0]);
            max_x = __uint_as_float(joint[256]);
            min_y = __uint_as_float(joint[512]);
            max_y = __uint_as_float(joint[768]);
            valid_count = joint[1024];
        }
    }

    __device__ __forceinline__ void clear() {
        const U t = threadIdx.x;
        if (t < bins) hist_x[t] = hist_y[t] = 0;
        for (U i = t; i < bins * bins / 2; i += threads) joint[i] = 0;
        tape[t] = 0;
        if (t == 0) events = 0;
        __syncthreads(); // Also publishes the preceding extrema and valid_count.
    }

    // The production bin mapper guarantees x,y in [0,96).
    __device__ __forceinline__ void add(U x, U y) {
        const U key = (x * bins + y) >> 1;
        const U step = (y & 1u) ? 65536u : 1u;
        const U old = atomicAdd(&joint[key], step);
        const U k = step == 1u && (old & 65535u) == 65535u;
        const U l = old > 0xffffffffu - step;
        if (k | l) {
            // Total events <= floor((n + floor(n/65536))/65536) <= 512.
            // Both bits can be set on the same insertion.
            const U i = atomicAdd(&events, 1u);
            const U token = (key << 2) | (l << 1) | k;
            atomicOr(&tape[i >> 1], token << (16u * (i & 1u)));

            // Correct the deferred raw half sums modulo 2^32.
            atomicAdd(&hist_x[x], 65535u * k + (l << 16));
            if (k) atomicAdd(&hist_y[y & ~1u], 65536u);
            atomicAdd(&hist_y[y | 1u], (l << 16) - k);
        }
    }

    __device__ __forceinline__ void finish() {
        __syncthreads(); // No more sample updates.
        const U t = threadIdx.x;
        if (events) group_tokens(t, events);

        // Six waves cover all X rows, two half-wave reductions per wave.
        // Each remaining active thread owns a distinct pair of Y columns.
        if (t < 192u) {
            const U lane = t & 15u;
#pragma unroll 1
            for (U x = t >> 4; x < bins; x += 12u) {
                U sum = 0;
#pragma unroll
                for (U i = 0; i < 48; i += 16) {
                    const U w = joint[x * 48 + lane + i];
                    sum += (w & 65535u) + (w >> 16);
                }
#pragma unroll
                for (U d = 8; d; d >>= 1) sum += __shfl_down(sum, d, 16);
                if (lane == 0) hist_x[x] += sum;
            }
        } else if (t < 240u) {
            const U col = t - 192;
            U even = 0, odd = 0;
#pragma unroll 4
            for (U x = 0; x < bins; ++x) {
                const U w = joint[x * 48 + col];
                even += w & 65535u;
                odd += w >> 16;
            }
            hist_y[2 * col] += even;
            hist_y[2 * col + 1] += odd;
        }
        __syncthreads(); // Publishes both the grouped tokens and the marginals.
    }

    // idx = 96*x+y, in the original per-thread evaluation order.
    __device__ __forceinline__ U cell(U idx) const {
        const U key = idx >> 1;
        const U w = joint[key];
        U k = 0, l = 0;
        if (events) {
            const U g = key >> 4;
            const U first = g ? end_of(g - 1u) : 0u;
            const U last = end_of(g);
            if (first != last) {
                // Up to 128 words even if all 512 events hit one group.
#pragma unroll 1
                for (U q = first >> 2; q < ((last + 3u) >> 2); ++q) {
                    const U four = tape[96 + q];
#pragma unroll
                    for (U i = 0; i < 4; ++i) {
                        const U pos = 4 * q + i;
                        const U item = (four >> (8 * i)) & 255u;
                        if (first <= pos && pos < last && (item >> 2) == (key & 15u)) {
                            k += item & 1u;
                            l += (item >> 1) & 1u;
                        }
                    }
                }
            }
        }
        return (idx & 1u) ? (w >> 16) + (l << 16) - k
                          : (w & 65535u) + (k << 16);
    }

    // Preserve the dense 128→1 reduction order. All lanes call once with their local values. Only
    // thread zero consumes the final result. No joint loads after this.
    __device__ __forceinline__ void fold(double& sum, U& active_x, U& active_y) {
        const U t = threadIdx.x;
        U axes = active_x | (active_y << 16);
        __syncthreads(); // Last count read precedes all tree stores.
#pragma unroll
        for (U d = 128; d >= 32; d >>= 1) {
            // Right children at each stage have unique, disjoint slots.
            if (t >= d && t < 2 * d) {
                const auto bits = __builtin_bit_cast(std::uint64_t, sum);
                joint[t] = static_cast<U>(bits);
                joint[256 + t] = static_cast<U>(bits >> 32);
                joint[512 + t] = axes;
            }
            __syncthreads();
            if (t < d) {
                const U s = t + d;
                const auto bits = std::uint64_t{joint[s]} | (std::uint64_t{joint[256 + s]} << 32);
                sum += __builtin_bit_cast(double, bits);
                axes += joint[512 + s];
            }
        }
        if (t < 32) {
#pragma unroll
            for (U d = 16; d; d >>= 1) {
                const double right = __shfl_down(sum, d, 32);
                const U other = __shfl_down(axes, d, 32);
                if (t < d) {
                    sum += right;
                    axes += other;
                }
            }
        }
        active_x = axes & 65535u;
        active_y = axes >> 16;
    }

private:
    template <bool Maximum>
    __device__ __forceinline__ void choose(U i, U d) {
        const float left = __uint_as_float(joint[i]);
        const float right = __uint_as_float(joint[i + d]);
        const bool keep_left = Maximum ? left > right : left < right;
        joint[i] = __float_as_uint(keep_left ? left : right);
    }

    // Three 10-bit fields fit each X row. No group can exceed 512.
    __device__ __forceinline__ U claim(U code) {
        const U g = code >> 6;
        const U shift = 10u * (g % 3u);
        return (atomicAdd(&tape[g / 3u], 1u << shift) >> shift) & 1023u;
    }

    __device__ __forceinline__ static U row_total(U v) {
        return (v & 1023u) + ((v >> 10) & 1023u) + (v >> 20);
    }

    __device__ __forceinline__ static U endpoints(U v, U base) {
        const U a = base + (v & 1023u);
        const U b = a + ((v >> 10) & 1023u);
        const U c = b + (v >> 20);
        return a | (b << 10) | (c << 20);
    }

    __device__ __forceinline__ U end_of(U g) const {
        return (tape[g / 3u] >> (10u * (g % 3u))) & 1023u;
    }

    __device__ __forceinline__ void scatter(U code, U rank) {
        const U g = code >> 6;
        const U pos = (g ? end_of(g - 1u) : 0u) + rank;
        atomicOr(&tape[96 + (pos >> 2)], (code & 63u) << (8u * (pos & 3u)));
    }

    __device__ __forceinline__ void group_tokens(U t, U n) {
        // Thread t alone consumes and resets word t. Finish all resets
        // before using these same words for counts and packed bytes.
        const U pair = tape[t];
        tape[t] = 0;
        __syncthreads();
        const U lo = pair & 65535u, hi = pair >> 16;
        const U r0 = 2 * t < n ? claim(lo) : 0u;
        const U r1 = 2 * t + 1 < n ? claim(hi) : 0u;
        __syncthreads();
        if (t < 32) {
            // One full wave, three rows per lane. All offsets inclusive.
            const U x = 3 * t;
            const U a = tape[x], b = tape[x + 1], c = tape[x + 2];
            const U local = row_total(a) + row_total(b) + row_total(c);
            U sum = local;
#pragma unroll
            for (U d = 1; d < 32; d <<= 1) {
                const U prev = __shfl_up(sum, d, 32);
                if (t >= d) sum += prev;
            }
            const U first = endpoints(a, sum - local);
            const U second = endpoints(b, first >> 20);
            tape[x] = first;
            tape[x + 1] = second;
            tape[x + 2] = endpoints(c, second >> 20);
        }
        __syncthreads();
        if (2 * t < n) scatter(lo, r0);
        if (2 * t + 1 < n) scatter(hi, r1);
        // No reader until finish()'s closing barrier.
    }
};

static_assert(sizeof(Mixed96<1>) == 20228 && sizeof(Mixed96<2>) == 20228);

} // namespace gafime_rocm_v1::packed_mi
