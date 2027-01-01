// Standalone bounded experiment. Include after precision_kernels.cu and device.cuh.
// No profile, ABI or production significance route selects this arithmetic.
#pragma once

namespace s106 {
namespace radix = s104::device_detail;
namespace pk = gafime_cuda_v1::precision_kernel;
using U = uint32_t;
using I = long long;
using Word = unsigned long long;
using Big = unsigned __int128;
constexpr U capacity = 4096, items = capacity / radix::threads;
static_assert(radix::threads == 256 && radix::warp == 32 && items == 16);
static_assert(sizeof(U) == 4 && sizeof(I) == 8 && sizeof(Big) == 16);

struct Moments {
    I a, b, c;
};

struct Estimate {
    Moments m;
    U bits, path;
};

struct Checks {
    Word scaled, w;
    U naive, cast, forced;
};

// For C != 0 the exact magnitude is in (2^-35,1]. Three separate
// round-to-nearest operations bound the error below four binary64 units
// in the binade of w. Only a float midpoint can require an exact test.
__device__ __forceinline__ double approximate(Moments m) {
    const double product = __dmul_rn(__ll2double_rn(m.a), __ll2double_rn(m.b));
    return __ddiv_rn(__ll2double_rn(m.c), __dsqrt_rn(product));
}

template<class T>
__device__ __forceinline__ U above(T left, T right, U lower) {
    return left > right || (left == right && (lower & 1u));
}

// q and q+1 denote adjacent significands, with q+1 possibly 2^24.
// Compare to (2q+1)*2^(e-24), carrying directly in the positive word.
// All arguments are from complete populations in [128,4096].
template<bool EqualNorms>
__device__ __forceinline__ U midpoint(Moments m, Word bits) {
    const U exp = static_cast<U>(bits >> 52) & 2047u;
    if (exp < 1023 - 35 || exp > 1023) return UINT32_MAX;
    const U shift = 1023 + 24 - exp;
    const U fraction = static_cast<U>(bits >> 29) & 0x7fffffu;
    const U odd = (1u << 24) + 2 * fraction + 1;
    const U lower = ((exp - (1023 - 127)) << 23) | fraction;
    const U sign = static_cast<U>(bits >> 32) & 0x80000000u;
    const Word magnitude = static_cast<Word>(m.c < 0 ? -m.c : m.c);
    U step;
    if constexpr (EqualNorms) {
        // Equal positive norms permit a linear comparison. Left < 2^61.
        step = above(magnitude << shift, static_cast<Word>(m.a) * odd, lower);
    } else {
        // Shift <= 118. C^2 * 2^(2*(24-e)) < 2^121 and RHS < 2^119.
        const Big left = (Big(magnitude) * magnitude) << (2 * shift);
        const Big right = Big(m.a) * Big(m.b) * odd * odd;
        step = above(left, right, lower);
    }
    return sign | (lower + step);
}

__device__ __forceinline__ Estimate certify(Moments m) {
    if (m.c == 0) return {m, 0, 0};
    const double w = approximate(m);
    const Word bits = static_cast<Word>(__double_as_longlong(w));
    constexpr U half = 1u << 28;
    const U residue = static_cast<U>(bits) & (2 * half - 1);
    if (residue < half - 8 || residue > half + 8)
        return {m, __float_as_uint(__double2float_rn(w)), 1};
    if (m.a == m.b) return {m, midpoint<true>(m, bits), 2};
    return {m, midpoint<false>(m, bits), 3};
}

__device__ __forceinline__ Moments warp_sum(Moments m) {
    return {pk::warp_reduce_sum(m.a), pk::warp_reduce_sum(m.b), pk::warp_reduce_sum(m.c)};
}

// Exactly one 256-thread block per finite unary. Keep all stripes padded
// to 4096 even for small tests. Only the true population enters the sums.
template<class S>
__global__ void centered(const S* features, const uint64_t* y_ranks, const U* ids,
                         U n, uint16_t* ranks, Estimate* estimates) {
    __shared__ radix::Shared<S, double, items> work;
    __shared__ Moments partial[radix::warps];
    const U t = threadIdx.x, candidate = blockIdx.x;
    const S* x = features + ids[candidate] * n;
    radix::sort_column(work, x, n);
    const int center = static_cast<int>(n - 1);
    int a = 0, b = 0, c = 0;
    U varying = 0;
    for (U row = t; row < n; row += radix::threads) {
        const U r = radix::sorted_rank<capacity>(work.keys, radix::ordered_key(x[row]), varying);
        ranks[candidate * n + row] = static_cast<uint16_t>(r);
        const int dx = static_cast<int>(r) - center;
        const int dy = static_cast<int>(y_ranks[row]) - center;
        // At most 16 products of magnitude <= 4095^2 per lane.
        a += dx * dx;
        b += dy * dy;
        c += dx * dy;
    }
    const Moments subtotal = warp_sum({a, b, c});
    if (t % radix::warp == 0) partial[t / radix::warp] = subtotal;
    __syncthreads();
    if (t < radix::warp) {
        const Moments sum = warp_sum(t < radix::warps ? partial[t] : Moments{});
        if (t == 0) estimates[candidate] = certify(sum);
    }
}

// Separate launch. Exercise the full squared midpoint comparison on every
// nonzero dot, even when the other kernel took the cast or linear shortcut.
__global__ void controls(const Estimate* estimates, U n, U count, Checks* checks) {
    const U i = threadIdx.x;
    if (i >= count) return;
    const Moments m = estimates[i].m;
    const double scale = n * 0.25;
    const double scaled = pk::finalize_correlation<double, double>(
        scale * m.a, scale * m.b, scale * m.c);
    const float naive = pk::finalize_correlation<float, float>(
        __ll2float_rn(m.a), __ll2float_rn(m.b), __ll2float_rn(m.c));
    const double w = m.c == 0 ? 0.0 : approximate(m);
    const Word bits = static_cast<Word>(__double_as_longlong(w));
    checks[i] = {
        static_cast<Word>(__double_as_longlong(scaled)), bits, __float_as_uint(naive),
        __float_as_uint(__double2float_rn(w)), m.c == 0 ? 0u : midpoint<false>(m, bits)
    };
}
}  // namespace s106
