// This TU owns the ordinary production kernels too. Do not link them twice.
// The finalizer include is extracted verbatim from this checkout before build.
#include "../../../src/cuda/precision_kernels.cu"
#include "cuda_mi_draw_bank.hpp"

namespace mi_bank {
namespace native = gafime_cuda_v1::precision_kernel;
namespace {

constexpr unsigned block = 128;
constexpr unsigned warps = threads / 32;
constexpr unsigned tile = 1024;
constexpr unsigned stripe_rows = 8192;
static_assert(threads == gafime_cuda_v1::kMiThreadsPerBlock && warps == 8);
static_assert(stripe_rows < 65536 && block == 4 * 32);
static_assert(max_rows <= UINT32_MAX && bins <= UINT8_MAX);

// A complete finite unary population and a bijective draw leave X unchanged.
// This is exactly the mixed kernel's binary32 placement, including Inf/NaN
// coordinates when the range subtraction or reciprocal overflows.
__device__ unsigned place(float x, Range range) {
    return native::fixed_mi_bin(x, range.lo, range.scale, bins);
}

__global__ void find_ranges(Geometry g, Buffers b) {
    const auto c = blockIdx.x;
    const float* x = b.x + size_t(b.features[c]) * g.rows;
    __shared__ float minima[warps], maxima[warps];
    const unsigned i = threadIdx.x;
    float lo = INFINITY, hi = -INFINITY;
    for (unsigned t = i; t < g.rows; t += threads) {
        const float value = x[t];
        if (value < lo) lo = value;
        if (value > hi) hi = value;
    }
    lo = native::warp_reduce_min(lo);
    hi = native::warp_reduce_max(hi);
    if (i % 32 == 0) {
        minima[i/32] = lo;
        maxima[i/32] = hi;
    }
    __syncthreads();
    if (i < 32) {
        lo = native::warp_reduce_min(i < warps ? minima[i] : INFINITY);
        hi = native::warp_reduce_max(i < warps ? maxima[i] : -INFINITY);
        // A single occupied X bin makes the ordinary correction return +0.
        if (i == 0) b.ranges[c] = {lo, hi > lo ? float(bins) / (hi - lo) : 0.f};
    }
}

template<bool Marginal>
__global__ void make_tags(Geometry g, Buffers b) {
    const auto c = blockIdx.y;
    const auto i = threadIdx.x;
    const float* x = b.x + size_t(b.features[c]) * g.rows;
    const auto range = b.ranges[c];
    __shared__ unsigned counts[bins];
    if constexpr (Marginal) {
        if (i < bins) counts[i] = 0;
        __syncthreads();
    }
    const unsigned first = blockIdx.x * stripe_rows;
    const unsigned limit = min(first + stripe_rows, g.rows);
    for (unsigned t = first + i; t < limit; t += block) {
        const auto tag = place(x[t], range);
        b.tags[size_t(c) * g.rows + t] = static_cast<uint8_t>(tag);
        if constexpr (Marginal) atomicAdd(counts + tag, 1u);
    }
    if constexpr (Marginal) {
        __syncthreads();
        if (i < bins && counts[i]) atomicAdd(b.counts + c * bins + i, counts[i]);
    }
}

__global__ void pack_y(Geometry g, Buffers b) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned draw = blockIdx.y;
    const auto* y = static_cast<const uint8_t*>(b.y) + size_t(draw) * g.rows;
    const unsigned bits = __ballot_sync(0xffffffffu, row < g.rows && y[row] != 0);
    if (row < g.rows && row % 32 == 0) b.words[draw * g.words() + row/32] = bits;
}

// One block per (draw, column, row tile). Full and stripe controls follow
// cuda_compact_bmma_mi.cuh. The former issues raw count increments, while
// the latter packs two disjoint 16-bit counters in each of four warp banks.
template<Arm A>
__global__ void count(Geometry g, Buffers b) {
    constexpr bool indexed = A == Arm::Gather;
    constexpr bool stripe = A == Arm::Stripe;
    constexpr bool single = A == Arm::Margin || indexed;
    constexpr bool tagged = single || A == Arm::Labels;
    constexpr unsigned length = stripe ? stripe_rows : tile;
    constexpr unsigned fields = single ? bins : 2 * bins;
    constexpr unsigned shared_size = stripe ? 4 * bins : fields;
    __shared__ unsigned counts[shared_size];
    const unsigned i = threadIdx.x, c = blockIdx.y, d = blockIdx.z;
    const unsigned first = blockIdx.x * length;
    const unsigned end = min(first + length, indexed ? g.minority() : g.rows);
    const unsigned column = b.features[c];
    for (unsigned k = i; k < shared_size; k += block) counts[k] = 0;
    __syncthreads();
    for (unsigned j = first + i; j < end; j += block) {
        unsigned row = j, side = 0;
        if constexpr (indexed) {
            row = static_cast<const uint32_t*>(b.y)[d * g.minority() + j];
        } else {
            side = (b.words[d * g.words() + row/32] >> (row % 32)) & 1u;
            if constexpr (single) {
                if (side != g.side()) continue;
            }
        }
        unsigned tag;
        if constexpr (tagged) tag = b.tags[size_t(c) * g.rows + row];
        else tag = place(b.x[size_t(column) * g.rows + row], b.ranges[c]);
        if constexpr (single) atomicAdd(counts + tag, 1u);
        else if constexpr (stripe) atomicAdd(counts + (i/32) * bins + tag, 1u << (16 * side));
        else atomicAdd(counts + 2 * tag + side, 1u);
    }
    __syncthreads();
    unsigned* dst = b.joint + (d * g.width + c) * fields;
    if constexpr (stripe) {
        // At most 8192 rows, even after merging all four packed words.
        if (i < bins) {
            unsigned value = 0;
            for (unsigned w = 0; w < 4; ++w) value += counts[w * bins + i];
            if (value & 65535u) atomicAdd(dst + 2*i, value & 65535u);
            if (value >> 16) atomicAdd(dst + 2*i+1, value >> 16);
        }
    } else {
        for (unsigned k = i; k < fields; k += block) {
            if (counts[k]) atomicAdd(dst + k, counts[k]);
        }
    }
}

// The original 96x96 finalizer still traverses nominal cells in the same
// per-thread order. Materialize only two possible nonzero columns. For
// one-column counting the other column is exactly hist_x - minority.
template<bool Single>
struct Joint {
    const unsigned* cells;
    const unsigned* totals;
    unsigned minority;

    __device__ unsigned operator[](unsigned index) const {
        const auto x = index/bins, y = index%bins;
        if (y != 0 && y != bins-1) return 0;
        const unsigned side = y != 0;
        if constexpr (Single) return side == minority ? cells[x] : totals[x] - cells[x];
        return cells[2*x + side];
    }
};

template<bool Single>
__global__ void finish(Geometry g, Buffers b) {
    using Accumulation = double;
    using Result = double;
    using native::device_log;
    using native::warp_reduce_sum;
    constexpr unsigned effective_bins = bins;
    constexpr unsigned metric_count = 1, metric_index = 0;
    const unsigned combo_row = blockIdx.x;
    const unsigned c = combo_row % g.width;
    const unsigned valid_count = g.rows;
    const unsigned warp_count_total = warps;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto* metric_values = b.scores;
    __shared__ unsigned hist_x[bins], hist_y[bins];
    __shared__ double warp_mi[warps];
    __shared__ unsigned warp_active_x[warps], warp_active_y[warps];
    const unsigned* cells = b.joint + combo_row * (Single ? bins : 2 * bins);
    if (threadIdx.x < bins) {
        const unsigned i = threadIdx.x;
        if constexpr (Single) hist_x[i] = b.counts[c*bins+i];
        else hist_x[i] = cells[2*i] + cells[2*i+1];
        hist_y[i] = i == 0 ? g.rows - g.ones : i == bins-1 ? g.ones : 0;
    }
    __syncthreads();
    const Joint<Single> joint{cells, hist_x, g.side()};
#include "cuda_mi_draw_finalize.inc"
}

// For this exact experiment each occupied cell is at x*96 + {0,95}.
// With 256 threads the corresponding native lane is 0 or 31, and its
// warp w satisfies w = (3*x + {0,2}) mod 8. Invert 3 modulo 8 to visit
// precisely that lane's twelve possible terms, in their original order.
// The fixed-width launch never sees missing pairs or extra Y bins.
template<bool Fold>
__global__ void finish_binary(Geometry g, Buffers b) {
    static_assert(bins == 96 && threads == 256 && warps == 8);
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x / 32;
    const unsigned owner = Fold ? lane % warps : warp;
    const unsigned side = Fold ? lane / warps : unsigned(lane == 31);
    const double total = static_cast<double>(g.rows);
    const unsigned* counts = b.counts + row % g.width * bins;
    const unsigned* cells = b.joint + row * bins;
    double value = 0.0;
    unsigned active = 0;

    if (Fold ? lane < 2 * warps : (lane == 0 || lane == 31)) {
        const unsigned y = side ? g.ones : g.rows - g.ones;
        const unsigned start = (3 * owner + 2 * side) % warps;
        #pragma unroll 1
        for (unsigned x = start; x < bins; x += warps) {
            const unsigned x_total = counts[x];
            if (side == 0 && x_total != 0) ++active;
            const unsigned count = side == g.side() ? cells[x] : x_total - cells[x];
            if (count == 0) continue;
            // Same operands and accumulator dependency as the pinned finalizer.
            const double pxy = static_cast<double>(count) / total;
            const double px = static_cast<double>(x_total) / total;
            const double py = static_cast<double>(y) / total;
            value += pxy * native::device_log(pxy / (px * py));
        }
    }
    if constexpr (Fold) {
        // Native lane 0 meets 31 on the final offset-1 add. All other
        // operands of that warp tree were zero. Recreate its eight roots.
        const double other = __shfl_down_sync(0xffffffffu, value, warps);
        value = lane < warps ? value + other : 0.0;
    } else {
        __shared__ double roots[warps];
        __shared__ unsigned populations[warps];
        value = native::warp_reduce_sum(value);
        // Only lane 0 counted X, once per row of this joint histogram.
        if (lane == 0) {
            roots[warp] = value;
            populations[warp] = active;
        }
        __syncthreads();
        if (warp != 0) return;
        value = lane < warps ? roots[lane] : 0.0;
        active = lane < warps ? populations[lane] : 0;
    }
    const double information = native::warp_reduce_sum(value);
    const unsigned active_x = native::warp_reduce_sum(active);
    if (lane == 0) {
        // Both Y bins are occupied. X has at least one finite observation.
        const double correction = static_cast<double>(active_x - 1) / (2.0 * total);
        const double corrected = information > correction ? information - correction : 0.0;
        const double scale = active_x > 1 ? native::device_log(2.0) : 0.0;
        b.scores[row] = scale > 0.0 ? corrected / scale : 0.0;
    }
}

}  // namespace

cudaError_t prepare(Arm arm, Geometry g, Buffers b) {
    if (!g.eligible() || !compact(arm)) return cudaErrorInvalidValue;
    find_ranges<<<g.width, threads>>>(g, b);
    auto status = cudaGetLastError();
    if (status != cudaSuccess || !labels(arm)) return status;
    const dim3 grid((g.rows + stripe_rows - 1)/stripe_rows, g.width);
    if (margin(arm)) {
        status = cudaMemsetAsync(b.counts, 0, g.marginals() * sizeof(unsigned), nullptr);
        if (status != cudaSuccess) return status;
        make_tags<true><<<grid, block>>>(g, b);
    } else {
        make_tags<false><<<grid, block>>>(g, b);
    }
    return cudaGetLastError();
}

cudaError_t score(Arm arm, Geometry g, Buffers b) {
    if (!g.eligible() || !compact(arm)) return cudaErrorInvalidValue;
    auto status = cudaMemsetAsync(b.joint, 0, g.table(arm) * sizeof(unsigned), nullptr);
    if (status != cudaSuccess) return status;
    if (!gather(arm) && !host_mask(arm)) {
        pack_y<<<dim3((g.rows+block-1)/block, g.draws), block>>>(g, b);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    const unsigned len = gather(arm) ? g.minority() : g.rows;
    const unsigned span = arm == Arm::Stripe ? stripe_rows : tile;
    const dim3 grid((len + span - 1)/span, g.width, g.draws);
    switch (arm) {
        case Arm::Scalar: count<Arm::Scalar><<<grid, block>>>(g, b); break;
        case Arm::Stripe: count<Arm::Stripe><<<grid, block>>>(g, b); break;
        case Arm::Labels: count<Arm::Labels><<<grid, block>>>(g, b); break;
        case Arm::Select4:
        case Arm::Select8:
        case Arm::Inv4:
        case Arm::Inv8:
        case Arm::Skip:
        case Arm::Fold:
        case Arm::Mask:
        case Arm::Margin: count<Arm::Margin><<<grid, block>>>(g, b); break;
        case Arm::Emit:
        case Arm::EmitFold:
        case Arm::Gather:
        case Arm::Resident: count<Arm::Gather><<<grid, block>>>(g, b); break;
        default: return cudaErrorInvalidValue;
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (arm == Arm::Skip) finish_binary<false><<<g.scores(), threads>>>(g, b);
    else if (folded(arm)) finish_binary<true><<<g.scores(), 32>>>(g, b);
    else if (margin(arm)) finish<true><<<g.scores(), threads>>>(g, b);
    else finish<false><<<g.scores(), threads>>>(g, b);
    return cudaGetLastError();
}

}  // namespace mi_bank
