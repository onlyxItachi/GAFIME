#pragma once

#include <cstdint>

#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
#include <variant>
#endif

namespace recipe_experiment {

template <typename T>
struct ShiftedTargetStats {
    T scale;
    T mean;
    T variance;
};

#ifdef GAFIME_CUDA_LOCAL_RECIPE_PEARSON_TARGET_CACHE
struct CudaRecipeTargetCache {
    uint64_t generation = 0;
    std::variant<std::monostate, ShiftedTargetStats<float>, ShiftedTargetStats<double>> stats;

    void invalidate() noexcept {
        generation = 0;
        stats = std::monostate{};
    }
};
#endif

}  // namespace recipe_experiment
