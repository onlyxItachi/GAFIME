// The native mixed kernel and all controls share one translation unit.
#include "../../../src/cuda/precision_kernels.cu"
#include "cuda_mi_tags.hpp"

namespace tag_study {
namespace native = gafime_cuda_v1::precision_kernel;
constexpr unsigned warps = threads / 32;
constexpr unsigned cells = bins * bins;
constexpr unsigned char invalid = 255;
static_assert(threads == gafime_cuda_v1::kMiThreadsPerBlock && warps == 8);
static_assert(max_rows * (max_count + max_draws) < (1u << 26));

struct Axis {
    unsigned n, first_lo, first_hi, hist[bins];
};
struct Data {
    const float *x, *means, *targets;
    const unsigned* combos;
    unsigned char* tags;
    Axis* axes;
    double* scores;
    Audit* audit;
};

// Disjoint axis tags and witnesses for exactly one immutable case. The
// target bank stores the actual post-gather values, including repetitions.
template<bool marginal>
__global__ void prepare(Shape g, Data p) {
    const unsigned a = blockIdx.x;
    const bool feature = a < g.count;
    const unsigned i = threadIdx.x, lane = i % 32, warp = i / 32;
    const auto value = [=](unsigned r) {
        return feature
            ? native::kernel_interaction_value<0>(
                  p.x, p.means, r, g.rows, p.combos + a * g.arity, g.arity)
            : p.targets[(a - g.count) * g.rows + r];
    };
    __shared__ float lo[warps], hi[warps];
    __shared__ unsigned count[warps], hist[bins], first_lo, first_hi;
    float low = INFINITY, high = -INFINITY;
    unsigned n = 0;
    for (unsigned r = i; r < g.rows; r += threads) {
        const float v = value(r);
        if (native::device_isfinite(v)) {
            if (v < low) low = v;
            if (v > high) high = v;
            ++n;
        }
    }
    low = native::warp_reduce_min(low);
    high = native::warp_reduce_max(high);
    n = native::warp_reduce_sum(n);
    if (!lane) {
        lo[warp] = low;
        hi[warp] = high;
        count[warp] = n;
    }
    if constexpr (marginal) {
        if (i < bins) hist[i] = 0;
    }
    if (!i) first_lo = first_hi = g.rows;
    __syncthreads();
    if (!warp) {
        low = native::warp_reduce_min(i < warps ? lo[i] : INFINITY);
        high = native::warp_reduce_max(i < warps ? hi[i] : -INFINITY);
        n = native::warp_reduce_sum(i < warps ? count[i] : 0u);
        if (!lane) {
            lo[0] = low;
            hi[0] = high;
            count[0] = n;
        }
    }
    __syncthreads();
    const bool varying = count[0] > 1 && hi[0] > lo[0];
    const float scale = varying ? static_cast<float>(bins) / (hi[0] - lo[0]) : 0.f;
    unsigned left = g.rows, right = g.rows;
    for (unsigned r = i; r < g.rows; r += threads) {
        const float v = value(r);
        unsigned char tag = invalid;
        if (native::device_isfinite(v)) {
            tag = varying ? native::fixed_mi_bin(v, lo[0], scale, bins) : 0u;
            if (v == lo[0] && left == g.rows) left = r;
            if (v == hi[0] && right == g.rows) right = r;
            if constexpr (marginal) atomicAdd(&hist[tag], 1u);
        }
        p.tags[a * g.rows + r] = tag;
    }
    left = native::warp_reduce_min(left);
    right = native::warp_reduce_min(right);
    if (!lane) {
        atomicMin(&first_lo, left);
        atomicMin(&first_hi, right);
    }
    __syncthreads();
    Axis& axis = p.axes[a];
    if constexpr (marginal) {
        if (i < bins) axis.hist[i] = hist[i];
    }
    if (!i) {
        axis.n = count[0];
        axis.first_lo = first_lo;
        axis.first_hi = first_hi;
    }
}

__device__ __forceinline__ Route choose(
    unsigned n, const Axis& x, const Axis& y, const unsigned char* xt, const unsigned char* yt
) {
    if (x.n < 2 || y.n < 2 || x.first_lo == x.first_hi || y.first_lo == y.first_hi)
        return Route::Degenerate;
    if (x.n == n && y.n == n) return Route::Complete;
    // Equality of the two *paired* ranges follows from preservation of
    // four actual rows. Presence in the endpoint bins would not suffice.
    if (yt[x.first_lo] != invalid && yt[x.first_hi] != invalid &&
        xt[y.first_lo] != invalid && xt[y.first_hi] != invalid)
        return Route::Witness;
    return Route::Fallback;
}

// Each block sees one candidate, one actual target. Changing grid.y
// only batches independent draws. The raw clone and the fast paths use
// the same logical bin map, lane order and corrected reduction as native.
template<bool use_tags, bool recount, bool inspect>
__global__ void scores(Shape g, Data p) {
    using namespace gafime_cuda_v1::precision_kernel;
    using Storage = float;
    using Accumulation = double;
    using Result = double;
    constexpr unsigned effective_bins = bins, kBinsStorage = bins, StaticArity = 0;
    constexpr unsigned metric_count = 1, metric_index = 0;
    constexpr unsigned warp_count_total = warps;
    const unsigned i = threadIdx.x, warp = i / 32, lane = i % 32;
    const std::uint64_t combo_row = blockIdx.x, n_samples = g.rows;
    const unsigned draw = blockIdx.y, arity = g.arity;
    const float *features = p.x, *column_means = p.means;
    const float* target = p.targets + draw * g.rows;
    const unsigned* combo = p.combos + combo_row * arity;
    double* metric_values = p.scores + draw * g.count;
    Audit* audit = nullptr;
    if constexpr (inspect) audit = p.audit + draw * g.count;
    Route route = Route::Raw;
#include "cuda_mi_tag_declare.inc"
    if constexpr (use_tags) {
        const unsigned index = g.count + draw;
        const Axis& x = p.axes[combo_row];
        const Axis& y = p.axes[index];
        const unsigned char* xt = p.tags + combo_row * g.rows;
        const unsigned char* yt = p.tags + index * g.rows;
        route = choose(g.rows, x, y, xt, yt);
        if (route == Route::Degenerate && !inspect) {
            if (i == 0) metric_values[combo_row] = 0.;
            return;
        }
        if (route == Route::Complete || route == Route::Witness) {
            // A full opposite mask certifies that no rows of this
            // marginal have been removed. Otherwise recount in pairs.
            const bool use_x = !recount && y.n == g.rows;
            const bool use_y = !recount && x.n == g.rows;
            if (i < bins) {
                hist_x[i] = use_x ? x.hist[i] : 0u;
                hist_y[i] = use_y ? y.hist[i] : 0u;
            }
            for (unsigned j = i; j < cells; j += threads) joint[j] = 0;
            __syncthreads();
            const bool masked = route == Route::Witness;
            unsigned paired = 0;
            for (unsigned r = i; r < g.rows; r += threads) {
                const unsigned bx = xt[r], by = yt[r];
                if (masked && (bx == invalid || by == invalid)) continue;
                if (!use_x) atomicAdd(&hist_x[bx], 1u);
                if (!use_y) atomicAdd(&hist_y[by], 1u);
                atomicAdd(&joint[bx * bins + by], 1u);
                ++paired;
            }
            if (masked) {
                paired = warp_reduce_sum(paired);
                if (!lane) warp_count[warp] = paired;
                __syncthreads();
                if (!warp) {
                    paired = warp_reduce_sum(i < warps ? warp_count[i] : 0u);
                    if (!lane) valid_count = paired;
                }
            } else if (!i) valid_count = g.rows;
            __syncthreads();
        }
    }
    if (!use_tags || route == Route::Fallback || route == Route::Degenerate) {
        // In inspection mode even provably constant axes take this
        // branch for an independent paired-count observation.
#include "cuda_mi_tag_raw.inc"
    }
    if constexpr (inspect) {
        if (!i) {
            unsigned nx = 0, ny = 0;
            for (unsigned j = 0; j < bins; ++j) {
                nx += hist_x[j] != 0;
                ny += hist_y[j] != 0;
            }
            std::uint64_t hash = basis;
            for (unsigned j = 0; j < cells; ++j) hash = (hash ^ joint[j]) * prime;
            audit[combo_row] = {unsigned(route), valid_count, nx, ny, hash};
        }
    }
#include "cuda_mi_tag_finalize.inc"
}

}  // namespace tag_study
