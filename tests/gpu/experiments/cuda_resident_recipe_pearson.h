#ifndef GAFIME_CUDA_RESIDENT_RECIPE_PEARSON_H
#define GAFIME_CUDA_RESIDENT_RECIPE_PEARSON_H

#include "cuda_resident_recipe_apply.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GAFIME_LOCAL_RECIPE_PEARSON_V1 1u

/* Same fitted request and status as apply; output is one profile-typed score. */
typedef struct GafimeLocalRecipePearsonApiV1 {
    uint32_t version;
    uint32_t struct_size;
    uint32_t profile_mask;
    uint32_t reserved;
    GafimeLocalRecipeApplyFnV1 score;
} GafimeLocalRecipePearsonApiV1;

typedef const GafimeLocalRecipePearsonApiV1* (*GafimeLocalRecipePearsonQueryFnV1)(
    uint32_t version, uint32_t api_size
);

GAFIME_GPU_API const GafimeLocalRecipePearsonApiV1* gafime_gpu_query_recipe_pearson_v1(
    uint32_t version, uint32_t api_size
);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif
