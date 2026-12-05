#pragma once

#include "cuda_resident_recipe_apply.h"
#include "gpu_abi_impl.hpp"

#include <cstring>

namespace recipe_experiment {

inline int snapshot_local_request(
    const GafimeLocalRecipeRequestV1* source, uint32_t profile,
    GafimeLocalRecipeRequestV1& snapshot
) {
    if (source == nullptr || !gafime_gpu_abi::naturally_aligned(source)) {
        return GAFIME_STATUS_INVALID_ARGUMENT;
    }
    uint32_t header[2]{};
    std::memcpy(header, source, sizeof(header));
    if (header[0] != GAFIME_LOCAL_RECIPE_APPLY_V1 || header[1] != sizeof(snapshot)) {
        return GAFIME_STATUS_ABI_MISMATCH;
    }
    std::memcpy(&snapshot, source, sizeof(snapshot));
    return snapshot.profile == profile ? GAFIME_STATUS_OK : GAFIME_STATUS_INVALID_ARGUMENT;
}

inline int validate_local_request(
    const GafimeLocalRecipeRequestV1* source, uint32_t profile, uint64_t rows,
    const GafimeMutableBufferView* output, GafimeLocalRecipeRequestV1& snapshot,
    void*& destination
) {
    const int request_status = snapshot_local_request(source, profile, snapshot);
    if (request_status != GAFIME_STATUS_OK) return request_status;
    const auto dtype = profile == GAFIME_PRECISION_FP64 ? GAFIME_DTYPE_F64 : GAFIME_DTYPE_F32;
    const int status = gafime_gpu_abi::validate_mutable_buffer(output, dtype, rows);
    if (status == GAFIME_STATUS_OK) destination = output->data;
    return status;
}

GafimeLocalRecipeResultV1 apply_hip_resident(
    const void* device_features, uint32_t rows, uint32_t columns,
    const GafimeLocalRecipeRequestV1& request, void* host_output
) noexcept;

}  // namespace recipe_experiment
