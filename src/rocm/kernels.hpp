#ifndef GAFIME_ROCM_KERNELS_HPP
#define GAFIME_ROCM_KERNELS_HPP

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

#include "precision.hpp"

#ifdef GAFIME_ROCM_LOCAL_PACKED_MI
#if GAFIME_ROCM_LOCAL_PACKED_MI != 1
#error "Omit GAFIME_ROCM_LOCAL_PACKED_MI for dense MI or use 1 for the local fixture"
#endif
#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__linux__)
#error "The local packed MI96 fixture requires a Linux host"
#endif
#if defined(GAFIME_ROCM_LOCAL_RECIPE_APPLY) || defined(GAFIME_ROCM_LOCAL_RECIPE_PEARSON)
#error "Local recipe payloads cannot be combined with packed MI96"
#endif
#endif

namespace gafime_rocm_v1 {

constexpr int kThreadsPerBlock = 256;
constexpr uint32_t kShortCovarianceThreads = 32;
constexpr int kMiThreadsPerBlock = kThreadsPerBlock;
constexpr int kTopKThreadsPerBlock = kThreadsPerBlock;
constexpr uint32_t kTopKMaxPartialBlocks = 4096;
constexpr uint32_t kTemplateMaxArity = 5;
constexpr uint32_t kMaxMutualInfoBins = 96;
constexpr uint64_t kSpearmanTargetRankCacheMinSamples = 128;
constexpr uint64_t kSpearmanTargetRankCacheMaxSamples = 4096;
constexpr uint64_t kSpearmanTargetRankCacheMinUnaryCandidates = 2;

// The direct lane links kernels without the launcher. It needs the product's
// grid cap and whether a single block already writes the final indices.
#define GAFIME_ROCM_HAS_DIRECT_TOPK 1
constexpr uint32_t topk_partial_block_count(uint64_t row_count, uint64_t top_k) {
    if (row_count == 0 || top_k == 0) {
        return 0;
    }
    const uint64_t target_blocks = 1 + (row_count - 1) / kTopKThreadsPerBlock;
    const uint64_t storage_blocks = 1 + (row_count - 1) / top_k;
    return static_cast<uint32_t>(std::min<uint64_t>(
        std::min(target_blocks, storage_blocks),
        kTopKMaxPartialBlocks
    ));
}

// The direct benchmark links this header without the product launcher.
// Earlier split kernels had the same signature but different short grids.
#define GAFIME_ROCM_HAS_PACKED_COVARIANCE_POLICY 2
constexpr bool use_packed_covariance(uint64_t n_samples, uint64_t combo_count, bool fp32) {
    // Single-precision row walks can retain scalar loads for up to
    // one wave of output, with independent blocks on different CUs.
    const uint32_t limit = fp32 ? kShortCovarianceThreads : 6u;
    return n_samples <= static_cast<uint64_t>(kThreadsPerBlock) && combo_count > limit;
}

// Only ABI 1.0 allocates and accounts for these FP32 moments. It
// refreshes them for finite, unscaled unary covariance. ABI 1.1
// computes paired moments in place, including for complete columns.
template <typename AccumT>
struct PrecisionTargetStatsDevice {
    AccumT mean_y;
    AccumT syy;
    uint32_t finite;
    uint32_t reserved;
};

template <typename AccumT>
struct PrecisionUnaryFeatureStatsDevice {
    AccumT mean_x;
    AccumT sxx;
    uint32_t finite;
    uint32_t reserved;
};

// Keep the internal legacy names bound to their actual FP32 layout.
using TargetStatsDevice = PrecisionTargetStatsDevice<float>;
using UnaryFeatureStatsDevice = PrecisionUnaryFeatureStatsDevice<float>;

// Precision-profile kernels are the single device implementation for the
// ABI-1.1 routes and the ABI-1.0 adapters.  The legacy adapters bind only the
// float storage/accumulation specialisations, so a legacy pointer is never
// reinterpreted as a double pointer.  The host selects each instantiation once
// and stores the resulting function table on the precision matrix.
namespace kernel::precision_kernel {

// Pair filtering precedes binning. A finite pair still counts when the
// inverse span overflows in pointwise precision (fp32 for mixed). Keep the
// same endpoints as Core, including NaN from zero times infinity at the min.
template <typename StorageT>
__device__ __forceinline__ uint32_t precision_fixed_mi_bin(
    StorageT value,
    StorageT minimum,
    StorageT inverse_span,
    uint32_t bins
) {
    const StorageT scaled = (value - minimum) * inverse_span;
    if (!(scaled > static_cast<StorageT>(0))) {
        return 0;
    }
    const uint32_t max_bin = bins - 1;
    if (scaled >= static_cast<StorageT>(max_bin)) {
        return max_bin;  // Includes positive infinity, before the integer cast.
    }
    return static_cast<uint32_t>(scaled);
}

template <typename StorageT, typename AccumT>
__global__ void target_stats_kernel(
    const StorageT* target,
    uint64_t n_samples,
    PrecisionTargetStatsDevice<AccumT>* target_stats
);

template <typename StorageT, typename AccumT>
__global__ void unary_feature_stats_kernel(
    const StorageT* features,
    uint64_t n_samples,
    uint32_t n_features,
    PrecisionUnaryFeatureStatsDevice<AccumT>* feature_stats
);

template <typename StorageT, typename AccumT, typename ResultT>
__global__ void score_continuous_unary_all_finite_chunk_kernel(
    const StorageT* features,
    const StorageT* target,
    const PrecisionTargetStatsDevice<AccumT>* target_stats,
    const PrecisionUnaryFeatureStatsDevice<AccumT>* feature_stats,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    const uint32_t* metric_ids,
    uint32_t metric_count,
    ResultT* metric_values
);

template <typename StorageT, typename AccumT>
__global__ void interaction_diagnostics_kernel(
    const StorageT* features,
    const StorageT* target,
    const AccumT* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t max_arity,
    uint64_t* overflow_row_counts,
    uint32_t* flags
);

template <typename StorageT, typename AccumT, typename ResultT, uint32_t Arity,
          bool Scaled, bool Packed>
__global__ void score_continuous_chunk_kernel_static(
    const StorageT* features,
    const StorageT* target,
    const AccumT* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    const uint32_t* metric_ids,
    uint32_t metric_count,
    ResultT* metric_values
);

template <typename StorageT, typename AccumT, typename ResultT, uint32_t Arity, uint32_t Bins>
__global__ void score_mutual_info_chunk_kernel_static(
    const StorageT* features,
    const StorageT* target,
    const AccumT* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    ResultT* metric_values
);

#ifdef GAFIME_ROCM_LOCAL_PACKED_MI
template <uint32_t Arity>
__global__ void score_mi_packed_96(
    const float* features,
    const float* target,
    const double* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    double* metric_values
);
#endif

template <typename StorageT, typename AccumT, typename ResultT, uint32_t Arity,
          typename MeanT = AccumT>
__global__ void score_spearman_chunk_kernel_static(
    const StorageT* features,
    const StorageT* target,
    const MeanT* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    ResultT* metric_values
);

// Narrow shared primitives used by the ABI-1.0 adapter and canonical ABI-1.1
// unary Spearman cache. They are templates so each current route can reuse
// the mechanism without creating another complete scoring engine.
template <typename StorageT, typename RankT>
__global__ void build_spearman_target_ranks_kernel(
    const StorageT* target,
    uint64_t n_samples,
    RankT* target_ranks
);

template <typename StorageT, typename AccumT, typename ResultT>
__global__ void score_spearman_unary_cached_target_ranks_kernel(
    const StorageT* features,
    const StorageT* target,
    const AccumT* target_ranks,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    ResultT* metric_values
);

template <typename ResultT, bool Descending>
__global__ void select_topk_partials_kernel_static(
    const ResultT* metric_values,
    uint64_t row_count,
    uint32_t metric_count,
    uint32_t primary_metric_index,
    uint32_t top_k,
    ResultT* partial_scores,
    uint32_t* partial_indices
);

template <typename ResultT, bool Descending>
__global__ void merge_topk_partials_kernel_static(
    const ResultT* partial_scores,
    const uint32_t* partial_indices,
    uint64_t partial_count,
    uint32_t top_k,
    uint32_t* selected_indices
);

template <typename ResultT>
__global__ void copy_selected_rows_kernel(
    const ResultT* metric_values,
    const uint32_t* selected_indices,
    uint64_t selected_count,
    uint32_t metric_count,
    ResultT* selected_metric_values
);

}  // namespace kernel::precision_kernel

// Frozen ABI 1.0 accepted arbitrary runtime arities.  Keep only one compact
// float compatibility kernel per scoring family for arity values above the
// ABI-1.1 template ceiling; the normal ABI-1.0 arities are dispatched through
// the shared precision specialisations above.  These declarations are private
// launch targets, not exported host ABI symbols.
namespace kernel::legacy_compat {

__global__ void score_continuous_chunk_kernel(
    const float* features,
    const float* target,
    const float* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t n_features,
    uint32_t arity,
    uint32_t scaled_covariance,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    const uint32_t* metric_ids,
    uint32_t metric_count,
    float* metric_values
);

__global__ void score_mutual_info_chunk_kernel(
    const float* features,
    const float* target,
    const float* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t n_features,
    uint32_t arity,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    uint32_t bins,
    float* metric_values
);

__global__ void score_spearman_chunk_kernel(
    const float* features,
    const float* target,
    const float* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t n_features,
    uint32_t arity,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    float* metric_values
);

}  // namespace kernel::legacy_compat

hipError_t launch_continuous_chunk(
    const float* features,
    const float* target,
    const float* column_means,
    const TargetStatsDevice* target_stats,
    const UnaryFeatureStatsDevice* feature_stats,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t n_features,
    uint32_t arity,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t features_are_finite,
    uint32_t target_is_finite,
    uint32_t scaled_covariance,
    const uint32_t* metric_ids,
    uint32_t metric_count,
    float* metric_values,
    hipStream_t stream
);

hipError_t launch_mutual_info_chunk(
    const float* features,
    const float* target,
    const float* column_means,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t n_features,
    uint32_t arity,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    uint32_t bins,
    float* metric_values,
    hipStream_t stream
);

hipError_t launch_spearman_chunk(
    const float* features,
    const float* target,
    const float* column_means,
    const double* target_ranks,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint32_t n_features,
    uint32_t arity,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    float* metric_values,
    hipStream_t stream
);

// Generic ABI-1.1 route-typed variants.  These wrappers keep the public
// operation generic while selecting the concrete device specialization once
// per profile at the host dispatch boundary.
template <typename StorageT, typename RankT>
hipError_t launch_precision_spearman_target_ranks(
    const StorageT* target,
    uint64_t n_samples,
    RankT* target_ranks,
    hipStream_t stream
);

template <typename StorageT, typename AccumT, typename ResultT>
hipError_t launch_precision_spearman_unary_cached_target_ranks(
    const StorageT* features,
    const StorageT* target,
    const AccumT* target_ranks,
    const uint32_t* combo_indices,
    uint64_t n_samples,
    uint64_t descriptor_offset,
    uint64_t combo_count,
    uint32_t metric_count,
    uint32_t metric_index,
    ResultT* metric_values,
    hipStream_t stream
);

hipError_t launch_select_topk(
    const float* metric_values,
    uint64_t row_count,
    uint32_t metric_count,
    uint32_t primary_metric_index,
    uint32_t top_k,
    uint32_t descending,
    uint32_t* selected_indices,
    float* partial_scores,
    uint32_t* partial_indices,
    uint32_t partial_blocks,
    hipStream_t stream
);

hipError_t launch_copy_selected_metric_rows(
    const float* metric_values,
    const uint32_t* selected_indices,
    uint64_t selected_count,
    uint32_t metric_count,
    float* selected_metric_values,
    hipStream_t stream
);

}  // namespace gafime_rocm_v1

#endif  // GAFIME_ROCM_KERNELS_HPP
