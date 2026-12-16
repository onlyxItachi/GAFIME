#ifndef GAFIME_CUDA_RESIDENT_RECIPE_DEVICE_EXPORT_H
#define GAFIME_CUDA_RESIDENT_RECIPE_DEVICE_EXPORT_H

#include "cuda_resident_recipe_apply.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GAFIME_LOCAL_CUDA_RECIPE_DEVICE_EXPORT_V1 1u

/* The standalone mutable allocation contains length elements of binary32.
 * The producer has completed all writes before returning. The trusted bridge
 * takes the owner once; data stays valid until the owner is released. */
typedef struct GafimeLocalCudaRecipeDeviceViewV1 {
    void* owner;
    void* data;
    uint64_t length;
    uint32_t device_id;
    uint32_t reserved;
} GafimeLocalCudaRecipeDeviceViewV1;

typedef GafimeLocalRecipeResultV1 (*GafimeLocalCudaRecipeExportFnV1)(
    GafimeGpuMatrix matrix,
    const GafimeLocalRecipeRequestV1* request,
    GafimeLocalCudaRecipeDeviceViewV1* output
);

/* Consumes the owner. The consumer must have ended use of the allocation.
 * Release selects the allocation's device and can synchronize in cudaFree. */
typedef int32_t (*GafimeLocalCudaRecipeReleaseFnV1)(void* owner);

typedef struct GafimeLocalCudaRecipeExportApiV1 {
    uint32_t version;
    uint32_t struct_size;
    uint32_t view_size;
    uint32_t profile_mask;
    GafimeLocalCudaRecipeExportFnV1 materialize;
    GafimeLocalCudaRecipeReleaseFnV1 release;
} GafimeLocalCudaRecipeExportApiV1;

typedef const GafimeLocalCudaRecipeExportApiV1* (*GafimeLocalCudaRecipeExportQueryFnV1)(
    uint32_t version, uint32_t api_size
);

GAFIME_GPU_API const GafimeLocalCudaRecipeExportApiV1* gafime_gpu_query_recipe_device_export_v1(
    uint32_t version, uint32_t api_size
);

/* The typed export table is negotiated separately so the FP32 table and
 * its reserved word remain compatible with earlier experimental clients.
 * Signal elements use the pointwise dtype, including binary32 for mixed. */
#define GAFIME_LOCAL_CUDA_RECIPE_DEVICE_EXPORT_V2 2u

typedef struct GafimeLocalCudaRecipeDeviceViewV2 {
    void* owner;
    void* data;
    uint64_t length;
    uint32_t device_id;
    uint32_t dtype;
} GafimeLocalCudaRecipeDeviceViewV2;

typedef GafimeLocalRecipeResultV1 (*GafimeLocalCudaRecipeExportFnV2)(
    GafimeGpuMatrix matrix,
    const GafimeLocalRecipeRequestV1* request,
    GafimeLocalCudaRecipeDeviceViewV2* output
);

typedef struct GafimeLocalCudaRecipeExportApiV2 {
    uint32_t version;
    uint32_t struct_size;
    uint32_t view_size;
    uint32_t profile_mask;
    GafimeLocalCudaRecipeExportFnV2 materialize;
    GafimeLocalCudaRecipeReleaseFnV1 release;
} GafimeLocalCudaRecipeExportApiV2;

typedef const GafimeLocalCudaRecipeExportApiV2* (*GafimeLocalCudaRecipeExportQueryFnV2)(
    uint32_t version, uint32_t api_size
);

GAFIME_GPU_API const GafimeLocalCudaRecipeExportApiV2* gafime_gpu_query_recipe_device_export_v2(
    uint32_t version, uint32_t api_size
);

#ifdef __cplusplus
}

namespace recipe_experiment {
GafimeLocalRecipeResultV1 export_cuda_recipe_signal(
    const void* device_features, uint32_t rows, uint32_t columns,
    const GafimeLocalRecipeRequestV1& request, void*& device_output
) noexcept;
}
#endif

#endif
