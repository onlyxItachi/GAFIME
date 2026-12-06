#ifndef GAFIME_CUDA_RESIDENT_RECIPE_APPLY_H
#define GAFIME_CUDA_RESIDENT_RECIPE_APPLY_H

#include "gafime_gpu_abi.hpp"

#ifdef __cplusplus
extern "C" {
#endif

#define GAFIME_LOCAL_RECIPE_APPLY_V1 1u
#define GAFIME_LOCAL_RECIPE_MAX_TERMS 5u
#define GAFIME_LOCAL_RECIPE_CENTERED 0x1u
#define GAFIME_LOCAL_RECIPE_NO_ROW UINT32_MAX

/* IDs follow device_recipe_pointwise.cuh. This private V1 layout is fixed. */
typedef struct GafimeLocalRecipeTermV1 {
    uint32_t column;
    uint32_t transform;
    uint32_t flags;
    uint32_t reserved;
    double parameter;
    double fitted_mean;
} GafimeLocalRecipeTermV1;

typedef struct GafimeLocalRecipeRequestV1 {
    uint32_t version;
    uint32_t struct_size;
    uint32_t profile;
    uint32_t term_count;
    GafimeLocalRecipeTermV1 terms[GAFIME_LOCAL_RECIPE_MAX_TERMS];
    uint32_t combiners[GAFIME_LOCAL_RECIPE_MAX_TERMS - 1u];
    uint32_t output_transform;
    uint32_t reserved;
    double output_parameter;
} GafimeLocalRecipeRequestV1;

/* Success with a real invalid_row rejects that recipe and writes no output. */
typedef struct GafimeLocalRecipeResultV1 {
    int32_t status;
    uint32_t invalid_row;
} GafimeLocalRecipeResultV1;

typedef GafimeLocalRecipeResultV1 (*GafimeLocalRecipeApplyFnV1)(
    GafimeGpuMatrix matrix,
    const GafimeLocalRecipeRequestV1* request,
    const GafimeMutableBufferView* output
);

typedef struct GafimeLocalRecipeApiV1 {
    uint32_t version;
    uint32_t struct_size;
    uint32_t profile_mask;
    uint32_t reserved;
    GafimeLocalRecipeApplyFnV1 apply;
} GafimeLocalRecipeApiV1;

typedef const GafimeLocalRecipeApiV1* (*GafimeLocalRecipeQueryFnV1)(
    uint32_t version, uint32_t api_size
);

/* Optional source-build symbol. Its static table is borrowed from the DSO. */
GAFIME_GPU_API const GafimeLocalRecipeApiV1* gafime_gpu_query_recipe_apply_v1(
    uint32_t version, uint32_t api_size
);

#ifdef __cplusplus
}  // extern "C"

namespace recipe_experiment {

GafimeLocalRecipeResultV1 apply_cuda_resident(
    const void* device_features, uint32_t rows, uint32_t columns,
    const GafimeLocalRecipeRequestV1& request, void* host_output
) noexcept;

}  // namespace recipe_experiment
#endif

#endif
