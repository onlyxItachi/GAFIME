// Opt-in physical Linux/HIP ABI 1.1 test. Compile with the matching HIP
// headers, src/common, libamdhip64 and the exact test payload. The first
// request needs a 64 MiB descriptor vector plus resident descriptors and
// 128 MiB of device score storage. Never submit the oversized Spearman
// grid to an implementation without the HIP grid guard.
#include "precision_abi_smoke_adapter.hpp"
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using namespace gafime_precision_smoke;

constexpr uint32_t rows = 128;

int exercise(GafimeGpuMatrix matrix, const std::vector<uint32_t>& combos) {
    float x[rows], replacement[rows];
    for (uint32_t i = 0; i < rows; ++i) {
        x[i] = i % 2 ? 1.0f : -1.0f;
        replacement[i] = -x[i];
    }
    if (matrix_upload_f32(matrix, x, x, rows, 1) != GAFIME_STATUS_OK) return 1;

    // At 2^24 unary descriptors the short covariance grid fits. The
    // following per-candidate Spearman launch would require 2^32 lanes.
    const uint32_t metrics[] = {GAFIME_METRIC_PEARSON, GAFIME_METRIC_SPEARMAN};
    GafimeArityChunk chunk{};
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.arity = 1;
    chunk.combo_count = chunk.descriptor_count = combos.size();
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_ROCM;
    base.max_arity = base.family_count = base.chunk_count = base.n_features = 1;
    base.n_samples = rows;
    base.combo_indices = {combos.data(), combos.size()};
    base.metric_ids = {metrics, 2};
    base.chunks = &chunk;
    base.rank.primary_metric = GAFIME_METRIC_PEARSON;
    base.rank.descending = base.rank.top_k = 1;
    GafimePrecisionLaunchProtocol protocol{};
    protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
    protocol.profile = GAFIME_PRECISION_FP32;
    protocol.base = &base;

    GafimeResultTable result{};
    uint32_t combo = UINT32_MAX, rank = 0, family = 0, flags = 0;
    uint64_t id = UINT64_MAX;
    float scores[2] = {3.0f, 7.0f};
    result.abi_version = GAFIME_ABI_VERSION;
    result.max_arity = result.capacity = 1;
    result.metric_count = 2;
    result.combo_indices = &combo;
    result.metric_values = scores;
    result.ranks = &rank;
    result.families = &family;
    result.candidate_ids = &id;
    result.row_flags = &flags;
    if (hipDeviceSynchronize() != hipSuccess) return 1;
    const int status = execute_f32(matrix, &protocol, &result);
    const hipError_t completion = hipStreamQuery(nullptr);
    std::printf("partial status=%d completion=%s\n", status, hipGetErrorName(completion));
    if (completion != hipSuccess) {
        // A failing control must never race the live reader with an update.
        const auto drained = hipDeviceSynchronize();
        return drained == hipSuccess && completion == hipErrorNotReady &&
                status == GAFIME_STATUS_DEVICE_ERROR ? 2 : 1;
    }
    if (status != GAFIME_STATUS_DEVICE_ERROR || result.row_count != 0 ||
        scores[0] != 3.0f || scores[1] != 7.0f || combo != UINT32_MAX || id != UINT64_MAX) {
        return 1;
    }

    if (matrix_update_target_f32(matrix, replacement, rows) != GAFIME_STATUS_OK) return 1;
    chunk.combo_count = chunk.descriptor_count = base.combo_indices.len = 1;
    const int retry = execute_f32(matrix, &protocol, &result);
    std::printf("retry status=%d rows=%llu Pearson=%g Spearman=%g\n", retry,
        static_cast<unsigned long long>(result.row_count), scores[0], scores[1]);
    return retry == GAFIME_STATUS_OK && result.row_count == 1 && combo == 0 &&
        scores[0] == -1.0f && scores[1] == -1.0f ? 0 : 1;
}
}  // namespace

int main() {
    if (hipSetDevice(0) != hipSuccess) return 1;
    const std::vector<uint32_t> combos(1u << 24, 0);
    GafimePrecisionMatrixDesc desc{};
    desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
    desc.profile = GAFIME_PRECISION_FP32;
    desc.dtype = GAFIME_DTYPE_F32;
    desc.layout = GAFIME_MATRIX_ROW_MAJOR;
    desc.rows = rows;
    desc.cols = desc.row_stride = 1;
    desc.bytes = sizeof(float) * rows;
    GafimeGpuMatrix matrix{};
    if (matrix_alloc(0, &desc, &matrix) != GAFIME_STATUS_OK) return 1;
    const int result = exercise(matrix, combos);
    return matrix_free(matrix) == GAFIME_STATUS_OK ? result : 1;
}
