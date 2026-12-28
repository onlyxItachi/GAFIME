#include <metal_stdlib>

using namespace metal;

constant uint GAFIME_METRIC_PEARSON = 1;
constant uint GAFIME_METRIC_SPEARMAN = 2;
constant uint GAFIME_METRIC_MUTUAL_INFO = 3;
constant uint GAFIME_METRIC_R2 = 4;
constant uint GAFIME_INTERACTION_DIAGNOSTIC_FLAG_SOURCE_NONFINITE = 0x1u;
constant uint GAFIME_PRECISION_FP32 = 1;

// Metal has no fp64, so the reductions below accumulate in fp32. Parity
// tolerances account for backend-specific precision and reduction order. The
// mutual-information joint histogram lives in threadgroup memory; 48*48 uint =
// 9216 B fits the Apple
// ~32 KB threadgroup limit, so adaptive templates above 48 bins are clamped to
// 48 on Metal. MI and Spearman use fixed-width threadgroup reductions.
constant uint kMetalMaxMiBins = 48;
constant uint kMetalReduceWidth = 64;
constant uint kInvalidIndex = 0xffffffffu;

static inline float nonfinite_metric() {
    return as_type<float>(0x7fc00000u);
}

static inline float finalize_correlation(float variance_x, float variance_y, float covariance) {
    if (!isfinite(variance_x) || !isfinite(variance_y) || !isfinite(covariance)) {
        return nonfinite_metric();
    }
    if (variance_x == 0.0f || variance_y == 0.0f) {
        return 0.0f;
    }
    if (variance_x < 0.0f || variance_y < 0.0f) {
        return nonfinite_metric();
    }
    const float denom = sqrt(variance_x * variance_y);
    if (!isfinite(denom) || denom <= 0.0f) {
        return nonfinite_metric();
    }
    const float correlation = covariance / denom;
    return isfinite(correlation) ? clamp(correlation, -1.0f, 1.0f) : nonfinite_metric();
}

static inline float finalize_r2(float pearson) {
    return isfinite(pearson) ? clamp(pearson * pearson, 0.0f, 1.0f) : nonfinite_metric();
}

static inline uint fixed_mi_bin(
    float value,
    float minimum,
    float inverse_span,
    uint bins
) {
    const float scaled = (value - minimum) * inverse_span;
    if (isnan(scaled) || scaled <= 0.0f) {
        return 0;
    }
    const uint max_bin = bins - 1;
    if (!isfinite(scaled) || scaled >= static_cast<float>(max_bin)) {
        return max_bin;
    }
    return static_cast<uint>(scaled);
}

struct MetalChunk {
    uint arity;
    uint mi_bins;
    uint scaled_covariance;
    uint reserved;
    ulong descriptor_offset;
    ulong combo_count;
    ulong global_row_offset;
};

// Map a global candidate row to its chunk; returns the chunk index or -1.
static inline int locate_candidate_index(
    device const MetalChunk* chunks,
    uint chunk_count,
    ulong candidate,
    thread ulong& local_row
) {
    for (uint idx = 0; idx < chunk_count; ++idx) {
        const MetalChunk chunk = chunks[idx];
        if (candidate >= chunk.global_row_offset &&
            candidate < chunk.global_row_offset + chunk.combo_count) {
            local_row = candidate - chunk.global_row_offset;
            return static_cast<int>(idx);
        }
    }
    return -1;
}

struct MetalLaunchInfo {
    ulong rows;
    uint cols;
    uint metric_count;
    uint chunk_count;
    uint precision_profile;
};

struct MetalRankInfo {
    ulong row_count;
    uint metric_count;
    uint primary_metric_index;
    uint top_k;
    uint partial_block_count;
};

struct MetalInteractionDiagnosticInfo {
    ulong rows;
    uint max_arity;
    uint combo_count;
};

static inline float centered_feature(
    device const float* features,
    device const float* column_means,
    ulong row,
    ulong rows,
    uint col
) {
    return features[static_cast<ulong>(col) * rows + row] - column_means[col];
}

static inline float interaction_value(
    device const float* features,
    device const float* column_means,
    ulong row,
    ulong rows,
    device const uint* combo,
    uint arity
) {
    switch (arity) {
    case 1:
        return features[static_cast<ulong>(combo[0]) * rows + row];
    case 2:
        return centered_feature(features, column_means, row, rows, combo[0]) *
            centered_feature(features, column_means, row, rows, combo[1]);
    case 3:
        return centered_feature(features, column_means, row, rows, combo[0]) *
            centered_feature(features, column_means, row, rows, combo[1]) *
            centered_feature(features, column_means, row, rows, combo[2]);
    case 4:
        return centered_feature(features, column_means, row, rows, combo[0]) *
            centered_feature(features, column_means, row, rows, combo[1]) *
            centered_feature(features, column_means, row, rows, combo[2]) *
            centered_feature(features, column_means, row, rows, combo[3]);
    case 5:
        return centered_feature(features, column_means, row, rows, combo[0]) *
            centered_feature(features, column_means, row, rows, combo[1]) *
            centered_feature(features, column_means, row, rows, combo[2]) *
            centered_feature(features, column_means, row, rows, combo[3]) *
            centered_feature(features, column_means, row, rows, combo[4]);
    default:
        break;
    }
    float value = 1.0f;
    for (uint idx = 0; idx < arity; ++idx) {
        const uint col = combo[idx];
        value *= features[static_cast<ulong>(col) * rows + row] - column_means[col];
    }
    return value;
}

// This scans only diagnostic combos that the host-side exponent envelope cannot
// prove finite. Keep the centered subtraction and left-to-right multiplication
// order aligned with interaction_value above: diagnostic counts describe the
// same fp32 materialization used by scoring, not a widened approximation.
kernel void gafime_interaction_diagnostics(
    device const float* features [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* column_means [[buffer(2)]],
    device const uint* combo_indices [[buffer(3)]],
    device ulong* overflow_row_counts [[buffer(4)]],
    device uint* flags [[buffer(5)]],
    constant MetalInteractionDiagnosticInfo& info [[buffer(6)]],
    uint candidate [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    if (candidate >= info.combo_count) {
        return;
    }

    device const uint* combo =
        combo_indices + static_cast<ulong>(candidate) * info.max_arity;
    uint arity = 0;
    while (arity < info.max_arity && combo[arity] != kInvalidIndex) {
        ++arity;
    }

    ulong local_overflow_count = 0;
    uint local_source_nonfinite = 0;
    for (ulong row = lane; row < info.rows; row += lane_count) {
        bool source_nonfinite = !isfinite(target[row]);
        bool finite_feature_inputs = true;
        for (uint idx = 0; idx < arity; ++idx) {
            const uint col = combo[idx];
            const float raw = features[static_cast<ulong>(col) * info.rows + row];
            const float mean = column_means[col];
            if (!isfinite(raw) || !isfinite(mean)) {
                source_nonfinite = true;
                finite_feature_inputs = false;
                break;
            }
        }
        if (source_nonfinite) {
            local_source_nonfinite = 1;
        }
        if (!finite_feature_inputs || arity <= 1) {
            continue;
        }

        bool overflowed = false;
        float product = 0.0f;
        for (uint idx = 0; idx < arity; ++idx) {
            const uint col = combo[idx];
            const float centered =
                features[static_cast<ulong>(col) * info.rows + row] - column_means[col];
            if (!isfinite(centered)) {
                overflowed = true;
                break;
            }
            if (idx == 0) {
                product = centered;
            } else {
                product *= centered;
                if (!isfinite(product)) {
                    overflowed = true;
                    break;
                }
            }
        }
        if (overflowed) {
            ++local_overflow_count;
        }
    }

    threadgroup ulong overflow_counts[kMetalReduceWidth];
    threadgroup uint source_nonfinite_flags[kMetalReduceWidth];
    overflow_counts[lane] = local_overflow_count;
    source_nonfinite_flags[lane] = local_source_nonfinite;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            overflow_counts[lane] += overflow_counts[lane + stride];
            source_nonfinite_flags[lane] |= source_nonfinite_flags[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        overflow_row_counts[candidate] = overflow_counts[0];
        flags[candidate] = source_nonfinite_flags[0] == 0
            ? 0u
            : GAFIME_INTERACTION_DIAGNOSTIC_FLAG_SOURCE_NONFINITE;
    }
}

kernel void gafime_score_continuous(
    device const float* features [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* column_means [[buffer(2)]],
    device const uint* combo_indices [[buffer(3)]],
    device const uint* metric_ids [[buffer(4)]],
    device const MetalChunk* chunks [[buffer(5)]],
    device float* metric_values [[buffer(6)]],
    constant MetalLaunchInfo& info [[buffer(7)]],
    uint candidate [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    const ulong global_row = static_cast<ulong>(candidate);
    device const MetalChunk* selected = nullptr;
    ulong local_row = 0;
    for (uint chunk_idx = 0; chunk_idx < info.chunk_count; ++chunk_idx) {
        const MetalChunk chunk = chunks[chunk_idx];
        if (global_row >= chunk.global_row_offset &&
            global_row < chunk.global_row_offset + chunk.combo_count) {
            selected = chunks + chunk_idx;
            local_row = global_row - chunk.global_row_offset;
            break;
        }
    }
    if (selected == nullptr) {
        return;
    }

    device const uint* combo =
        combo_indices + selected->descriptor_offset + local_row * selected->arity;

    threadgroup float s_sx[kMetalReduceWidth];
    threadgroup float s_sy[kMetalReduceWidth];
    threadgroup ulong s_n[kMetalReduceWidth];
    threadgroup float s_sxx[kMetalReduceWidth];
    threadgroup float s_syy[kMetalReduceWidth];
    threadgroup float s_sxy[kMetalReduceWidth];
    threadgroup uint4 paired_bits[kMetalReduceWidth];
    threadgroup float mean_x;
    threadgroup float mean_y;
    threadgroup float scale_x;
    threadgroup float scale_y;

    const bool scaled_covariance = selected->scaled_covariance != 0;
    // The ABI 1.1 fp32 oracle sums short vectors in row order. Keep the legacy
    // ABI 1.0 route unchanged, and retain the parallel reduction for larger
    // workloads where serialization would compromise the throughput lane.
    const bool core_ordered_fp32_mean =
        info.precision_profile == GAFIME_PRECISION_FP32 &&
        info.rows <= static_cast<ulong>(4u * kMetalReduceWidth);
    float local_sx = 0.0f;
    float local_sy = 0.0f;
    ulong local_count = 0;
    if (scaled_covariance) {
        for (ulong row = lane; row < info.rows; row += lane_count) {
            const float x = interaction_value(
                features, column_means, row, info.rows, combo, selected->arity);
            const float y = target[row];
            if (isfinite(x) && isfinite(y)) {
                local_sx = max(local_sx, fabs(x));
                local_sy = max(local_sy, fabs(y));
                ++local_count;
            }
        }

        s_sx[lane] = local_sx;
        s_sy[lane] = local_sy;
        s_n[lane] = local_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                s_sx[lane] = max(s_sx[lane], s_sx[lane + stride]);
                s_sy[lane] = max(s_sy[lane], s_sy[lane + stride]);
                s_n[lane] += s_n[lane + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            scale_x = s_sx[0];
            scale_y = s_sy[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (core_ordered_fp32_mean) {
            if (lane == 0) {
                local_sx = 0.0f;
                local_sy = 0.0f;
                local_count = 0;
                for (ulong row = 0; row < info.rows; ++row) {
                    const float x = interaction_value(
                        features, column_means, row, info.rows, combo, selected->arity);
                    const float y = target[row];
                    if (isfinite(x) && isfinite(y)) {
                        local_sx += scale_x > 0.0f ? x / scale_x : 0.0f;
                        local_sy += scale_y > 0.0f ? y / scale_y : 0.0f;
                        ++local_count;
                    }
                }
                s_sx[0] = local_sx;
                s_sy[0] = local_sy;
                s_n[0] = local_count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            local_sx = 0.0f;
            local_sy = 0.0f;
            for (ulong row = lane; row < info.rows; row += lane_count) {
                const float x = interaction_value(
                    features, column_means, row, info.rows, combo, selected->arity);
                const float y = target[row];
                if (isfinite(x) && isfinite(y)) {
                    local_sx += scale_x > 0.0f ? x / scale_x : 0.0f;
                    local_sy += scale_y > 0.0f ? y / scale_y : 0.0f;
                }
            }

            s_sx[lane] = local_sx;
            s_sy[lane] = local_sy;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    s_sx[lane] += s_sx[lane + stride];
                    s_sy[lane] += s_sy[lane + stride];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        if (core_ordered_fp32_mean) {
            if (lane == 0) {
                for (ulong row = 0; row < info.rows; ++row) {
                    const float x = interaction_value(
                        features, column_means, row, info.rows, combo, selected->arity);
                    const float y = target[row];
                    if (isfinite(x) && isfinite(y)) {
                        local_sx += x;
                        local_sy += y;
                        ++local_count;
                    }
                }
                s_sx[0] = local_sx;
                s_sy[0] = local_sy;
                s_n[0] = local_count;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (ulong row = lane; row < info.rows; row += lane_count) {
                const float x = interaction_value(
                    features, column_means, row, info.rows, combo, selected->arity);
                const float y = target[row];
                if (isfinite(x) && isfinite(y)) {
                    local_sx += x;
                    local_sy += y;
                    ++local_count;
                }
            }

            s_sx[lane] = local_sx;
            s_sy[lane] = local_sy;
            s_n[lane] = local_count;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
                if (lane < stride) {
                    s_sx[lane] += s_sx[lane + stride];
                    s_sy[lane] += s_sy[lane + stride];
                    s_n[lane] += s_n[lane + stride];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (lane == 0) {
        if (s_n[0] > 0) {
            const float count = static_cast<float>(s_n[0]);
            mean_x = s_sx[0] / count;
            mean_y = s_sy[0] / count;
        } else {
            mean_x = 0.0f;
            mean_y = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sxx = 0.0f;
    float local_syy = 0.0f;
    float local_sxy = 0.0f;
    uint4 local_bits = uint4(0u);
    for (ulong row = lane; row < info.rows; row += lane_count) {
        const float x = interaction_value(features, column_means, row, info.rows, combo, selected->arity);
        const float y = target[row];
        if (isfinite(x) && isfinite(y)) {
            // A rounded mean can differ from every copy of a constant.
            // Record which bits occur as ones and as zeros on the paired
            // population, before scaling. Only signed zero has two finite
            // representations of the same value.
            const uint bx = as_type<uint>(x);
            const uint by = as_type<uint>(y);
            const uint2 bits = uint2(bx == 0x80000000u ? 0u : bx,
                                     by == 0x80000000u ? 0u : by);
            local_bits |= uint4(bits, ~bits);
            const float covariance_x = scaled_covariance && scale_x > 0.0f ? x / scale_x : x;
            const float covariance_y = scaled_covariance && scale_y > 0.0f ? y / scale_y : y;
            const float dx = covariance_x - mean_x;
            const float dy = covariance_y - mean_y;
            local_sxx += dx * dx;
            local_syy += dy * dy;
            local_sxy += dx * dy;
        }
    }

    s_sxx[lane] = local_sxx;
    s_syy[lane] = local_syy;
    s_sxy[lane] = local_sxy;
    paired_bits[lane] = local_bits;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            s_sxx[lane] += s_sxx[lane + stride];
            s_syy[lane] += s_syy[lane + stride];
            s_sxy[lane] += s_sxy[lane + stride];
            paired_bits[lane] |= paired_bits[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        const uint4 seen = paired_bits[0];
        const bool both_vary = all((seen.xy & seen.zw) != uint2(0u));
        float pearson = 0.0f;
        if (both_vary || !isfinite(s_sxx[0]) || !isfinite(s_syy[0]) || !isfinite(s_sxy[0])) {
            pearson = finalize_correlation(s_sxx[0], s_syy[0], s_sxy[0]);
        }

        for (uint metric_idx = 0; metric_idx < info.metric_count; ++metric_idx) {
            const uint metric_id = metric_ids[metric_idx];
            float out = 0.0f;
            if (metric_id == GAFIME_METRIC_PEARSON) {
                out = pearson;
            } else if (metric_id == GAFIME_METRIC_R2) {
                out = finalize_r2(pearson);
            }
            metric_values[global_row * info.metric_count + metric_idx] = out;
        }
    }
}

// The launch protocol preserves metric order and permits repeated IDs.
// Keep the missing-metric exit uniform, then let lane zero publish the
// single reduction result to every matching column in this candidate row.
static inline uint first_metric_column(
    device const uint* metric_ids, uint metric_count, uint metric_id
) {
    for (uint m = 0; m < metric_count; ++m) {
        if (metric_ids[m] == metric_id) return m;
    }
    return metric_count;
}

static inline void write_metric_columns(
    device float* metric_values, device const uint* metric_ids,
    uint metric_count, uint candidate, uint first, float value
) {
    const ulong base = static_cast<ulong>(candidate) * metric_count;
    metric_values[base + first] = value;
    for (uint m = first + 1; m < metric_count; ++m) {
        if (metric_ids[m] == metric_ids[first]) metric_values[base + m] = value;
    }
}

// Fixed-bin mutual information, one threadgroup per candidate. Mirrors the CUDA
// score_mutual_info_chunk_kernel algorithm (min/max scan -> equal-width binning
// -> joint histogram -> bias-corrected, normalized MI). fp32 accumulation and a
// <= kMetalMaxMiBins bin clamp are the Metal-specific tolerances (see header).
kernel void gafime_score_mutual_info(
    device const float* features [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* column_means [[buffer(2)]],
    device const uint* combo_indices [[buffer(3)]],
    device const uint* metric_ids [[buffer(4)]],
    device const MetalChunk* chunks [[buffer(5)]],
    device float* metric_values [[buffer(6)]],
    constant MetalLaunchInfo& info [[buffer(7)]],
    uint candidate [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    const uint first = first_metric_column(metric_ids, info.metric_count, GAFIME_METRIC_MUTUAL_INFO);
    if (first == info.metric_count) {
        return;
    }
    ulong local_row = 0;
    const int ci = locate_candidate_index(chunks, info.chunk_count, static_cast<ulong>(candidate), local_row);
    if (ci < 0) {
        return;
    }
    const MetalChunk chunk = chunks[ci];
    const uint arity = chunk.arity;
    device const uint* combo = combo_indices + chunk.descriptor_offset + local_row * arity;
    uint bins = chunk.mi_bins;
    bins = bins < 2 ? 2 : (bins > kMetalMaxMiBins ? kMetalMaxMiBins : bins);

    threadgroup atomic_uint hist_x[kMetalMaxMiBins];
    threadgroup atomic_uint hist_y[kMetalMaxMiBins];
    threadgroup atomic_uint joint[kMetalMaxMiBins * kMetalMaxMiBins];
    threadgroup float s_float0[kMetalReduceWidth];
    threadgroup float s_float1[kMetalReduceWidth];
    threadgroup float s_float2[kMetalReduceWidth];
    threadgroup float s_float3[kMetalReduceWidth];
    threadgroup uint s_uint0[kMetalReduceWidth];

    for (uint i = lane; i < bins; i += lane_count) {
        atomic_store_explicit(&hist_x[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist_y[i], 0u, memory_order_relaxed);
    }
    for (uint i = lane; i < bins * bins; i += lane_count) {
        atomic_store_explicit(&joint[i], 0u, memory_order_relaxed);
    }
    float local_min_x = INFINITY;
    float local_max_x = -INFINITY;
    float local_min_y = INFINITY;
    float local_max_y = -INFINITY;
    uint local_valid = 0;
    for (ulong row = lane; row < info.rows; row += lane_count) {
        const float x = interaction_value(features, column_means, row, info.rows, combo, arity);
        const float y = target[row];
        if (isfinite(x) && isfinite(y)) {
            local_min_x = min(local_min_x, x);
            local_max_x = max(local_max_x, x);
            local_min_y = min(local_min_y, y);
            local_max_y = max(local_max_y, y);
            ++local_valid;
        }
    }
    s_float0[lane] = local_min_x;
    s_float1[lane] = local_max_x;
    s_float2[lane] = local_min_y;
    s_float3[lane] = local_max_y;
    s_uint0[lane] = local_valid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            s_float0[lane] = min(s_float0[lane], s_float0[lane + stride]);
            s_float1[lane] = max(s_float1[lane], s_float1[lane + stride]);
            s_float2[lane] = min(s_float2[lane], s_float2[lane + stride]);
            s_float3[lane] = max(s_float3[lane], s_float3[lane + stride]);
            s_uint0[lane] += s_uint0[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float min_x = s_float0[0];
    const float max_x = s_float1[0];
    const float min_y = s_float2[0];
    const float max_y = s_float3[0];
    const uint valid = s_uint0[0];

    if (valid <= 1 || max_x <= min_x || max_y <= min_y) {
        if (lane == 0) {
            write_metric_columns(metric_values, metric_ids, info.metric_count, candidate, first, 0.0f);
        }
        return;
    }

    const float inv_x = static_cast<float>(bins) / (max_x - min_x);
    const float inv_y = static_cast<float>(bins) / (max_y - min_y);
    for (ulong row = lane; row < info.rows; row += lane_count) {
        const float x = interaction_value(features, column_means, row, info.rows, combo, arity);
        const float y = target[row];
        if (!isfinite(x) || !isfinite(y)) {
            continue;
        }
        const uint xb = fixed_mi_bin(x, min_x, inv_x, bins);
        const uint yb = fixed_mi_bin(y, min_y, inv_y, bins);
        atomic_fetch_add_explicit(&hist_x[xb], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist_y[yb], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&joint[xb * bins + yb], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0) {
        // Histogram construction remains parallel and count-exact. Finalize in
        // the same row-major bin order as Core/CUDA/ROCm so the fp32 score has a
        // deterministic, backend-comparable reduction order.
        const float total = static_cast<float>(valid);
        float mi = 0.0f;
        uint active_x = 0;
        uint active_y = 0;
        for (uint xb = 0; xb < bins; ++xb) {
            const uint hx = atomic_load_explicit(&hist_x[xb], memory_order_relaxed);
            if (hx == 0) {
                continue;
            }
            ++active_x;
            const float px = static_cast<float>(hx) / total;
            for (uint yb = 0; yb < bins; ++yb) {
                const uint count = atomic_load_explicit(
                    &joint[xb * bins + yb], memory_order_relaxed);
                const uint hy = atomic_load_explicit(&hist_y[yb], memory_order_relaxed);
                if (count == 0 || hy == 0) {
                    continue;
                }
                const float py = static_cast<float>(hy) / total;
                const float pxy = static_cast<float>(count) / total;
                mi += pxy * log(pxy / (px * py));
            }
        }
        for (uint yb = 0; yb < bins; ++yb) {
            if (atomic_load_explicit(&hist_y[yb], memory_order_relaxed) != 0) {
                ++active_y;
            }
        }
        const float correction = active_x > 0 && active_y > 0
            ? static_cast<float>((active_x - 1) * (active_y - 1)) / (2.0f * total)
            : 0.0f;
        const float corrected = max(0.0f, mi - correction);
        const uint normalizer_bins = min(active_x, active_y);
        const float normalizer = normalizer_bins > 1 ? log(static_cast<float>(normalizer_bins)) : 0.0f;
        write_metric_columns(metric_values, metric_ids, info.metric_count, candidate, first,
            normalizer > 0.0f ? corrected / normalizer : 0.0f);
    }
}

// The finite-unary path reuses these exact count-based target ranks across a
// batch. It deliberately does not sort: ties retain the same average-rank
// calculation as the pairwise fallback.
kernel void gafime_build_spearman_target_ranks(
    device const float* target [[buffer(0)]],
    device uint* target_ranks_twice [[buffer(1)]],
    constant MetalLaunchInfo& info [[buffer(2)]],
    uint row [[thread_position_in_grid]]
) {
    if (static_cast<ulong>(row) >= info.rows) {
        return;
    }
    const float yi = target[row];
    if (!isfinite(yi)) {
        target_ranks_twice[row] = 0;
        return;
    }
    uint less_y = 0;
    uint eq_y = 0;
    for (ulong j = 0; j < info.rows; ++j) {
        const float yj = target[j];
        if (!isfinite(yj)) {
            continue;
        }
        if (yj < yi) {
            ++less_y;
        } else if (yj == yi) {
            ++eq_y;
        }
    }
    target_ranks_twice[row] = less_y * 2 + eq_y - 1;
}

// Spearman = Pearson on average-tie ranks, one threadgroup per candidate. Ranks
// are counted (rank_i = #less + 0.5*(#equal - 1)) to match the CPU/CUDA rankdata
// exactly; the pearson-of-ranks is reduced across lanes. The finite-unary path
// reuses target ranks; every other shape retains the O(n^2) pairwise fallback.
// fp32 accumulation is the Metal tolerance (see header).
kernel void gafime_score_spearman(
    device const float* features [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* column_means [[buffer(2)]],
    device const uint* combo_indices [[buffer(3)]],
    device const uint* metric_ids [[buffer(4)]],
    device const MetalChunk* chunks [[buffer(5)]],
    device float* metric_values [[buffer(6)]],
    constant MetalLaunchInfo& info [[buffer(7)]],
    device const uint* target_ranks_twice [[buffer(8)]],
    constant uint& use_cached_target_ranks [[buffer(9)]],
    uint candidate [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    const uint first = first_metric_column(metric_ids, info.metric_count, GAFIME_METRIC_SPEARMAN);
    if (first == info.metric_count) {
        return;
    }
    ulong local_row = 0;
    const int ci = locate_candidate_index(chunks, info.chunk_count, static_cast<ulong>(candidate), local_row);
    if (ci < 0) {
        return;
    }
    const MetalChunk chunk = chunks[ci];
    const uint arity = chunk.arity;
    device const uint* combo = combo_indices + chunk.descriptor_offset + local_row * arity;
    const bool use_cached_target_ranks_for_candidate =
        use_cached_target_ranks != 0 && arity == 1;

    float l_srx = 0.0f, l_sry = 0.0f, l_srxx = 0.0f, l_sryy = 0.0f, l_srxy = 0.0f;
    ulong l_n = 0;
    // Among paired finite rows a nonconstant axis has at least one
    // strictly positive less-count. Record that fact before any rank sums
    // round. Raw second moments can leave a false variance on a constant.
    uint local_varying = 0;
    for (ulong i = lane; i < info.rows; i += lane_count) {
        const float xi = interaction_value(features, column_means, i, info.rows, combo, arity);
        const float yi = target[i];
        if (!isfinite(xi) || !isfinite(yi)) {
            continue;
        }
        uint less_x = 0;
        uint eq_x = 0;
        uint less_y = 0;
        uint eq_y = 0;
        if (use_cached_target_ranks_for_candidate) {
            for (ulong j = 0; j < info.rows; ++j) {
                const float xj = interaction_value(features, column_means, j, info.rows, combo, arity);
                if (!isfinite(xj)) {
                    continue;
                }
                if (xj < xi) {
                    ++less_x;
                } else if (xj == xi) {
                    ++eq_x;
                }
            }
        } else {
            for (ulong j = 0; j < info.rows; ++j) {
                const float xj = interaction_value(features, column_means, j, info.rows, combo, arity);
                const float yj = target[j];
                if (!isfinite(xj) || !isfinite(yj)) {
                    continue;
                }
                if (xj < xi) {
                    ++less_x;
                } else if (xj == xi) {
                    ++eq_x;
                }
                if (yj < yi) {
                    ++less_y;
                } else if (yj == yi) {
                    ++eq_y;
                }
            }
        }
        const uint rx_twice = less_x * 2 + eq_x - 1;
        const uint ry_twice = use_cached_target_ranks_for_candidate
            ? target_ranks_twice[i]
            : less_y * 2 + eq_y - 1;
        local_varying |= less_x != 0 ? 1u : 0u;
        const bool y_varies = use_cached_target_ranks_for_candidate
            ? static_cast<ulong>(ry_twice) != info.rows - 1
            : less_y != 0;
        local_varying |= y_varies ? 2u : 0u;
        const float rx = static_cast<float>(rx_twice) * 0.5f;
        const float ry = static_cast<float>(ry_twice) * 0.5f;
        l_srx += rx;
        l_sry += ry;
        l_srxx += rx * rx;
        l_sryy += ry * ry;
        l_srxy += rx * ry;
        ++l_n;
    }

    threadgroup float s_srx[kMetalReduceWidth];
    threadgroup float s_sry[kMetalReduceWidth];
    threadgroup float s_srxx[kMetalReduceWidth];
    threadgroup float s_sryy[kMetalReduceWidth];
    threadgroup float s_srxy[kMetalReduceWidth];
    threadgroup ulong s_n[kMetalReduceWidth];
    threadgroup uint varying_axes[kMetalReduceWidth];
    varying_axes[lane] = local_varying;
    s_srx[lane] = l_srx;
    s_sry[lane] = l_sry;
    s_srxx[lane] = l_srxx;
    s_sryy[lane] = l_sryy;
    s_srxy[lane] = l_srxy;
    s_n[lane] = l_n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            s_srx[lane] += s_srx[lane + stride];
            s_sry[lane] += s_sry[lane + stride];
            s_srxx[lane] += s_srxx[lane + stride];
            s_sryy[lane] += s_sryy[lane + stride];
            s_srxy[lane] += s_srxy[lane + stride];
            varying_axes[lane] |= varying_axes[lane + stride];
            s_n[lane] += s_n[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        const float n = static_cast<float>(s_n[0]);
        float out = 0.0f;
        if (n > 1.0f) {
            const float cov = n * s_srxy[0] - s_srx[0] * s_sry[0];
            const float vx = n * s_srxx[0] - s_srx[0] * s_srx[0];
            const float vy = n * s_sryy[0] - s_sry[0] * s_sry[0];
            // Preserve any arithmetic failure seen by the ordinary finalizer.
            if (varying_axes[0] == 3u || !isfinite(vx) || !isfinite(vy) || !isfinite(cov)) {
                out = finalize_correlation(vx, vy, cov);
            }
        }
        write_metric_columns(metric_values, metric_ids, info.metric_count, candidate, first, out);
    }
}

static inline bool candidate_better_desc(
    float candidate_score,
    uint candidate_index,
    float best_score,
    uint best_index
) {
    if (!isfinite(candidate_score)) {
        return false;
    }
    if (best_index == kInvalidIndex) {
        return true;
    }
    if (candidate_score > best_score) {
        return true;
    }
    if (candidate_score < best_score) {
        return false;
    }
    return candidate_index < best_index;
}

static inline bool candidate_better_asc(
    float candidate_score,
    uint candidate_index,
    float best_score,
    uint best_index
) {
    if (!isfinite(candidate_score)) {
        return false;
    }
    if (best_index == kInvalidIndex) {
        return true;
    }
    if (candidate_score < best_score) {
        return true;
    }
    if (candidate_score > best_score) {
        return false;
    }
    return candidate_index < best_index;
}

kernel void gafime_select_topk_partials_desc(
    device const float* metric_values [[buffer(0)]],
    device float* partial_scores [[buffer(1)]],
    device uint* partial_indices [[buffer(2)]],
    constant MetalRankInfo& rank [[buffer(3)]],
    uint partial_block [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    threadgroup float best_scores[kMetalReduceWidth];
    threadgroup uint best_indices[kMetalReduceWidth];
    threadgroup float previous_score;
    threadgroup uint previous_index;

    const ulong block_base = static_cast<ulong>(partial_block) * rank.top_k;
    const ulong stride = static_cast<ulong>(rank.partial_block_count) * lane_count;
    const ulong start = static_cast<ulong>(partial_block) * lane_count + lane;
    for (uint out_rank = 0; out_rank < rank.top_k; ++out_rank) {
        float local_score = -INFINITY;
        uint local_index = kInvalidIndex;
        for (ulong row = start; row < rank.row_count; row += stride) {
            const uint row_index = static_cast<uint>(row);
            const float score = metric_values[row * rank.metric_count + rank.primary_metric_index];
            if (out_rank != 0 && !candidate_better_desc(
                    previous_score,
                    previous_index,
                    score,
                    row_index)) {
                continue;
            }
            if (candidate_better_desc(score, row_index, local_score, local_index)) {
                local_score = score;
                local_index = row_index;
            }
        }

        best_scores[lane] = local_score;
        best_indices[lane] = local_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                const float score = best_scores[lane + stride];
                const uint index = best_indices[lane + stride];
                if (candidate_better_desc(score, index, best_scores[lane], best_indices[lane])) {
                    best_scores[lane] = score;
                    best_indices[lane] = index;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            partial_scores[block_base + out_rank] = best_scores[0];
            partial_indices[block_base + out_rank] = best_indices[0];
            previous_score = best_scores[0];
            previous_index = best_indices[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gafime_select_topk_partials_asc(
    device const float* metric_values [[buffer(0)]],
    device float* partial_scores [[buffer(1)]],
    device uint* partial_indices [[buffer(2)]],
    constant MetalRankInfo& rank [[buffer(3)]],
    uint partial_block [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    threadgroup float best_scores[kMetalReduceWidth];
    threadgroup uint best_indices[kMetalReduceWidth];
    threadgroup float previous_score;
    threadgroup uint previous_index;

    const ulong block_base = static_cast<ulong>(partial_block) * rank.top_k;
    const ulong stride = static_cast<ulong>(rank.partial_block_count) * lane_count;
    const ulong start = static_cast<ulong>(partial_block) * lane_count + lane;
    for (uint out_rank = 0; out_rank < rank.top_k; ++out_rank) {
        float local_score = INFINITY;
        uint local_index = kInvalidIndex;
        for (ulong row = start; row < rank.row_count; row += stride) {
            const uint row_index = static_cast<uint>(row);
            const float score = metric_values[row * rank.metric_count + rank.primary_metric_index];
            if (out_rank != 0 && !candidate_better_asc(
                    previous_score,
                    previous_index,
                    score,
                    row_index)) {
                continue;
            }
            if (candidate_better_asc(score, row_index, local_score, local_index)) {
                local_score = score;
                local_index = row_index;
            }
        }

        best_scores[lane] = local_score;
        best_indices[lane] = local_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                const float score = best_scores[lane + stride];
                const uint index = best_indices[lane + stride];
                if (candidate_better_asc(score, index, best_scores[lane], best_indices[lane])) {
                    best_scores[lane] = score;
                    best_indices[lane] = index;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            partial_scores[block_base + out_rank] = best_scores[0];
            partial_indices[block_base + out_rank] = best_indices[0];
            previous_score = best_scores[0];
            previous_index = best_indices[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gafime_merge_topk_partials_desc(
    device const float* partial_scores [[buffer(0)]],
    device const uint* partial_indices [[buffer(1)]],
    device uint* selected_indices [[buffer(2)]],
    constant MetalRankInfo& rank [[buffer(3)]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    threadgroup float best_scores[kMetalReduceWidth];
    threadgroup uint best_indices[kMetalReduceWidth];
    threadgroup float previous_score;
    threadgroup uint previous_index;

    const ulong partial_count = static_cast<ulong>(rank.partial_block_count) * rank.top_k;
    for (uint out_rank = 0; out_rank < rank.top_k; ++out_rank) {
        float local_score = -INFINITY;
        uint local_index = kInvalidIndex;
        for (ulong item = lane; item < partial_count; item += lane_count) {
            const uint candidate_index = partial_indices[item];
            if (candidate_index == kInvalidIndex) {
                continue;
            }
            const float score = partial_scores[item];
            if (out_rank != 0 && !candidate_better_desc(
                    previous_score,
                    previous_index,
                    score,
                    candidate_index)) {
                continue;
            }
            if (candidate_better_desc(score, candidate_index, local_score, local_index)) {
                local_score = score;
                local_index = candidate_index;
            }
        }

        best_scores[lane] = local_score;
        best_indices[lane] = local_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                const float score = best_scores[lane + stride];
                const uint index = best_indices[lane + stride];
                if (candidate_better_desc(score, index, best_scores[lane], best_indices[lane])) {
                    best_scores[lane] = score;
                    best_indices[lane] = index;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            selected_indices[out_rank] = best_indices[0];
            previous_score = best_scores[0];
            previous_index = best_indices[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gafime_merge_topk_partials_asc(
    device const float* partial_scores [[buffer(0)]],
    device const uint* partial_indices [[buffer(1)]],
    device uint* selected_indices [[buffer(2)]],
    constant MetalRankInfo& rank [[buffer(3)]],
    uint lane [[thread_position_in_threadgroup]],
    uint lane_count [[threads_per_threadgroup]]
) {
    threadgroup float best_scores[kMetalReduceWidth];
    threadgroup uint best_indices[kMetalReduceWidth];
    threadgroup float previous_score;
    threadgroup uint previous_index;

    const ulong partial_count = static_cast<ulong>(rank.partial_block_count) * rank.top_k;
    for (uint out_rank = 0; out_rank < rank.top_k; ++out_rank) {
        float local_score = INFINITY;
        uint local_index = kInvalidIndex;
        for (ulong item = lane; item < partial_count; item += lane_count) {
            const uint candidate_index = partial_indices[item];
            if (candidate_index == kInvalidIndex) {
                continue;
            }
            const float score = partial_scores[item];
            if (out_rank != 0 && !candidate_better_asc(
                    previous_score,
                    previous_index,
                    score,
                    candidate_index)) {
                continue;
            }
            if (candidate_better_asc(score, candidate_index, local_score, local_index)) {
                local_score = score;
                local_index = candidate_index;
            }
        }

        best_scores[lane] = local_score;
        best_indices[lane] = local_index;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = lane_count / 2; stride > 0; stride >>= 1) {
            if (lane < stride) {
                const float score = best_scores[lane + stride];
                const uint index = best_indices[lane + stride];
                if (candidate_better_asc(score, index, best_scores[lane], best_indices[lane])) {
                    best_scores[lane] = score;
                    best_indices[lane] = index;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) {
            selected_indices[out_rank] = best_indices[0];
            previous_score = best_scores[0];
            previous_index = best_indices[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void gafime_copy_selected_metric_rows(
    device const float* metric_values [[buffer(0)]],
    device const uint* selected_indices [[buffer(1)]],
    device float* selected_metric_values [[buffer(2)]],
    constant MetalRankInfo& rank [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = static_cast<ulong>(rank.top_k) * rank.metric_count;
    const ulong idx = static_cast<ulong>(gid);
    if (idx >= total) {
        return;
    }
    const ulong selected_row = idx / rank.metric_count;
    const uint metric_idx = static_cast<uint>(idx - selected_row * rank.metric_count);
    const uint source_row = selected_indices[selected_row];
    if (source_row == kInvalidIndex || source_row >= rank.row_count) {
        selected_metric_values[idx] = 0.0f;
        return;
    }
    selected_metric_values[idx] =
        metric_values[static_cast<ulong>(source_row) * rank.metric_count + metric_idx];
}
