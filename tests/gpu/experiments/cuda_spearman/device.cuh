// Standalone CUDA research. Include after the pinned precision_kernels.cu.
// The caller establishes complete finite unaries and current doubled Y ranks.
#pragma once

namespace s104 {

enum class Arm { scan, radix };

namespace device_detail {
namespace pk = gafime_cuda_v1::precision_kernel;
using U = uint32_t;
constexpr U threads = 256, warp = 32, warps = threads / warp, full = 0xffffffffu;
static_assert(threads == pk::kThreads && warp == pk::kCudaWarpSize);
static_assert(sizeof(float) == 4 && sizeof(double) == 8);

template<class S>
using Key = std::conditional_t<sizeof(S) == 4, U, uint64_t>;

// Monotone on finite IEEE storage words. Both zero signs form one tie
// group. All-ones compares above even the largest finite positive key.
template<class S>
__device__ __forceinline__ Key<S> ordered_key(S x) {
    using K = Key<S>;
    constexpr K sign = K{1} << (8 * sizeof(K) - 1);
    K bits;
    if constexpr (std::is_same_v<S, float>) bits = __float_as_uint(x);
    else bits = static_cast<K>(__double_as_longlong(x));
    if ((bits & ~sign) == 0) bits = 0;
    return (bits & sign) ? ~bits : bits ^ sign;
}

template<class T>
struct Reduction {
    T x[threads], y[threads], xx[threads], yy[threads], xy[threads];
    uint64_t count[threads];
    U varying[threads];
};

// Every run of 32 consecutive input positions uses one counter per digit.
// Pad every 32 counters so different digits rarely alias one shared bank.
__device__ __forceinline__ U slot(U i) { return i + (i >> 5); }

template<U Items>
struct Histogram {
    static constexpr U groups = warps * Items;
    static constexpr U bins = 16 * groups;
    U count[bins + bins / warp];
    U warp_sum[warps];
};

template<class S, class T, U Items>
union Shared {
    Histogram<Items> hist;
    Key<S> keys[threads * Items];
    S values[threads * Items];
    Reduction<T> sums;
};

__device__ __forceinline__ U inclusive(U x, U lane) {
#pragma unroll
    for (U offset = 1; offset < warp; offset <<= 1) {
        const U previous = __shfl_up_sync(full, x, offset);
        if (lane >= offset) x += previous;
    }
    return x;
}

// Exclusive scan in digit-major, then original warp-group order.
// Each thread owns a contiguous part. No atomic ordering is involved.
template<U Items>
__device__ __forceinline__ void prefix(Histogram<Items>& h) {
    using H = Histogram<Items>;
    constexpr U span = H::bins / threads;
    static_assert(span * threads == H::bins && span >= 1);
    const U t = threadIdx.x, lane = t % warp, w = t / warp;
    U before[span], total = 0;
#pragma unroll
    for (U j = 0; j < span; ++j) {
        before[j] = total;
        total += h.count[slot(t * span + j)];
    }
    const U local = inclusive(total, lane);
    if (lane == warp - 1) h.warp_sum[w] = local;
    __syncthreads();
    const U cumulative = inclusive(lane < warps ? h.warp_sum[lane] : 0u, lane);
    const U prior = __shfl_sync(full, cumulative, w) - h.warp_sum[w];
    const U base = prior + local - total;
#pragma unroll
    for (U j = 0; j < span; ++j) h.count[slot(t * span + j)] = base + before[j];
    __syncthreads();
}

__device__ __forceinline__ U same_digit(U digit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __match_any_sync(full, digit);
#else
    U mask = full;
#pragma unroll
    for (U bit = 1; bit < 16; bit <<= 1) {
        const U ones = __ballot_sync(full, (digit & bit) != 0);
        mask &= (digit & bit) ? ones : ~ones;
    }
    return mask;
#endif
}

// Stable four-bit LSD sort of keys alone. The register stripes are in
// input order by (item, warp, lane). A barrier separates every reuse of
// the histogram as the key exchange and of the exchange as the histogram.
template<class S, class T, U Items>
__device__ __forceinline__ void sort_column(Shared<S, T, Items>& work, const S* x, U n) {
    using H = Histogram<Items>;
    using K = Key<S>;
    constexpr U bits = 8 * sizeof(K);
    const U t = threadIdx.x, lane = t % warp, w = t / warp;
    K keys[Items];
#pragma unroll
    for (U j = 0; j < Items; ++j) {
        const U i = j * threads + t;
        keys[j] = i < n ? ordered_key(x[i]) : ~K{0};
    }
#pragma unroll 1
    for (U shift = 0; shift < bits; shift += 4) {
        U where[Items];
#pragma unroll
        for (U i = t; i < H::bins; i += threads) work.hist.count[slot(i)] = 0;
        __syncthreads();
#pragma unroll
        for (U j = 0; j < Items; ++j) {
            const U digit = static_cast<U>(keys[j] >> shift) & 15u;
            const U peers = same_digit(digit);
            const U preceding = __popc(peers & ((1u << lane) - 1u));
            const U index = slot(digit * H::groups + j * warps + w);
            if (preceding == 0) work.hist.count[index] = __popc(peers);
            where[j] = (index << 5) | preceding;
        }
        __syncthreads();
        prefix(work.hist);
#pragma unroll
        for (U j = 0; j < Items; ++j)
            where[j] = work.hist.count[where[j] >> 5] + (where[j] & 31u);
        __syncthreads();
#pragma unroll
        for (U j = 0; j < Items; ++j) work.keys[where[j]] = keys[j];
        __syncthreads();
        if (shift + 4 == bits) break;
#pragma unroll
        for (U j = 0; j < Items; ++j) keys[j] = work.keys[j * threads + t];
        __syncthreads();
    }
}

// The original key is present. Thus the number of strictly smaller keys
// and the last index <= key both lie in [0, N-1]. Their sum is twice the
// zero-based average rank. Padded keys cannot participate in a tie.
template<U N, class K>
__device__ __forceinline__ U sorted_rank(const K* sorted, K key, U& varying) {
    static_assert(N && !(N & (N - 1)));
    U first = 0, last = 0;
#pragma unroll
    for (U step = N / 2; step != 0; step >>= 1) {
        if (sorted[first + step - 1] < key) first += step;
        if (sorted[last + step] <= key) last += step;
    }
    varying |= first != 0 ? 1u : 0u;
    return first + last;
}

// Stronger quadratic control. Stage X once, use short bounded counters,
// and omit redundant checks of the complete paired population and Y.
template<class S>
__device__ __forceinline__ U scan_rank(const S* values, U n, S value, U& varying) {
    U less = 0, equal = 0;
    for (U i = 0; i < n; ++i) {
        less += values[i] < value;
        equal += values[i] == value;
    }
    varying |= less != 0 ? 1u : 0u;
    return 2u * less + equal - 1u;
}

template<GafimePrecisionProfile P, Arm A, U Items, bool Audit>
__global__ void score(const pk::StorageFor<P>* features, const uint64_t* y_ranks,
                      const U* combos, U n, uint64_t offset, U metrics, U metric,
                      pk::ResultFor<P>* out, uint16_t* audit) {
    using S = pk::StorageFor<P>;
    using T = pk::AccumulationFor<P>;
    using R = pk::ResultFor<P>;
    using Space = Shared<S, T, Items>;
    constexpr U capacity = Items * threads;
    static_assert(capacity <= 4096 && sizeof(Space) <= 32768);
    __shared__ Space work;
    const uint64_t c = blockIdx.x;
    const U t = threadIdx.x;
    const S* x = features + static_cast<uint64_t>(combos[offset + c]) * n;
    if constexpr (A == Arm::radix) {
        sort_column(work, x, n);
    } else {
        for (U row = t; row < n; row += threads) work.values[row] = x[row];
        __syncthreads();
    }

    // Preserve precision_kernels.cu:1191-1289 row ownership, conversion,
    // arithmetic order, exact spread witness, reduction and finalizer.
    T sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
    U varying = 0;
    uint64_t count = 0;
    for (U row = t; row < n; row += threads) {
        U rx;
        if constexpr (A == Arm::radix)
            rx = sorted_rank<capacity>(work.keys, ordered_key(x[row]), varying);
        else
            rx = scan_rank(work.values, n, work.values[row], varying);
        if constexpr (Audit) audit[c * n + row] = static_cast<uint16_t>(rx);
        const uint64_t ry = y_ranks[row];
        varying |= ry != n - 1 ? 2u : 0u;
        const T rank_x = static_cast<T>(static_cast<uint64_t>(rx)) * static_cast<T>(0.5);
        const T rank_y = static_cast<T>(ry) * static_cast<T>(0.5);
        sx += rank_x;
        sy += rank_y;
        sxx += rank_x * rank_x;
        syy += rank_y * rank_y;
        sxy += rank_x * rank_y;
        ++count;
    }
    __syncthreads();
    work.sums.x[t] = sx;
    work.sums.y[t] = sy;
    work.sums.xx[t] = sxx;
    work.sums.yy[t] = syy;
    work.sums.xy[t] = sxy;
    work.sums.count[t] = count;
    work.sums.varying[t] = varying;
    __syncthreads();
    auto& r = work.sums;
    for (U stride = threads / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            r.x[t] += r.x[t + stride];
            r.y[t] += r.y[t + stride];
            r.xx[t] += r.xx[t + stride];
            r.yy[t] += r.yy[t + stride];
            r.xy[t] += r.xy[t + stride];
            r.varying[t] |= r.varying[t + stride];
            r.count[t] += r.count[t + stride];
        }
        __syncthreads();
    }
    if (t == 0) {
        R result = static_cast<R>(0);
        if (r.count[0] > 1) {
            const T m = static_cast<T>(r.count[0]);
            const T covariance = m * r.xy[0] - r.x[0] * r.y[0];
            const T variance_x = m * r.xx[0] - r.x[0] * r.x[0];
            const T variance_y = m * r.yy[0] - r.y[0] * r.y[0];
            if (r.varying[0] == 3u || !pk::device_isfinite(variance_x) ||
                !pk::device_isfinite(variance_y) || !pk::device_isfinite(covariance))
                result = pk::finalize_correlation<T, R>(variance_x, variance_y, covariance);
        }
        out[c * metrics + metric] = result;
    }
}

template<GafimePrecisionProfile P, Arm A, U Items>
cudaError_t submit(const void* x, const uint64_t* ranks, const U* ids, U n,
                   uint64_t offset, U count, U metrics, U metric, void* out,
                   cudaStream_t stream, uint16_t* audit) {
    const auto* features = static_cast<const pk::StorageFor<P>*>(x);
    auto* scores = static_cast<pk::ResultFor<P>*>(out);
    if (audit)
        score<P, A, Items, true><<<count, threads, 0, stream>>>(
            features, ranks, ids, n, offset, metrics, metric, scores, audit);
    else
        score<P, A, Items, false><<<count, threads, 0, stream>>>(
            features, ranks, ids, n, offset, metrics, metric, scores, nullptr);
    return cudaGetLastError();
}
}  // namespace device_detail

// This is a fixture helper, not an ABI entry. As in the native kernel set,
// the caller owns descriptor, column, buffer extent and lifetime validation.
// The optional diagnostic output has combo_count * n entries in row order
// within each descriptor. The ordinary instantiation has no audit stores.
template<GafimePrecisionProfile P, Arm A>
cudaError_t launch(const void* features, const uint64_t* target_ranks_twice,
                   const uint32_t* combos, uint64_t n, uint64_t descriptor_offset,
                   uint64_t combo_count, uint32_t metric_count, uint32_t metric_index,
                   void* metric_values, const gafime_cuda_v1::CudaKernelLaunchPolicy& policy,
                   cudaStream_t stream, uint16_t* rank_audit = nullptr) {
    static_assert(A == Arm::scan || A == Arm::radix);
    if (policy.threads_per_block != device_detail::threads || combo_count == 0 ||
        !gafime_gpu_abi::cuda_grid_x_fits(combo_count)) return cudaErrorInvalidConfiguration;
    if (features == nullptr || target_ranks_twice == nullptr || combos == nullptr ||
        metric_values == nullptr || n < 128 || n > 4096 || metric_index >= metric_count ||
        descriptor_offset > UINT64_MAX - combo_count) return cudaErrorInvalidValue;
    const auto run = [&]<uint32_t Items>() {
        return device_detail::submit<P, A, Items>(
            features, target_ranks_twice, combos, static_cast<uint32_t>(n),
            descriptor_offset, static_cast<uint32_t>(combo_count), metric_count,
            metric_index, metric_values, stream, rank_audit);
    };
    if (n <= 512) return run.template operator()<2>();
    if (n <= 1024) return run.template operator()<4>();
    if (n <= 2048) return run.template operator()<8>();
    return run.template operator()<16>();
}
}  // namespace s104
