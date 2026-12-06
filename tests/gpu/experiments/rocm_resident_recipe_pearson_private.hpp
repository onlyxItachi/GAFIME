#pragma once

#include <hip/hip_runtime.h>

#include "cuda_resident_recipe_pearson.h"

namespace recipe_experiment {

using HipPearsonLaunch = hipError_t (*)(
    const void* signal, const void* target, uint32_t rows, const uint32_t* ids,
    void* result, hipStream_t stream
);

GafimeLocalRecipeResultV1 score_hip_resident_pearson(
    const void* features, const void* target, uint32_t rows, uint32_t cols,
    const GafimeLocalRecipeRequestV1& request, void* output,
    size_t result_bytes, HipPearsonLaunch launch
) noexcept;

}  // namespace recipe_experiment
