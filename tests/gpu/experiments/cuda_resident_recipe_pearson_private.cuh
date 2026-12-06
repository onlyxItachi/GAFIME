#pragma once

#include "cuda_resident_recipe_pearson.h"
#include "precision_kernels.cuh"
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
#include "cuda_recipe_target_cache_private.hpp"
#endif

namespace recipe_experiment {

GafimeLocalRecipeResultV1 score_cuda_resident_pearson(
    const void* features, const void* target, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& request, void* output,
    const gafime_cuda_v1::CudaPrecisionKernelSet& kernels,
    const gafime_cuda_v1::CudaKernelLaunchPolicy& launch_policy
#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
    , CudaRecipeTargetCache& cache, uint64_t target_generation
#endif
) noexcept;

}  // namespace recipe_experiment
