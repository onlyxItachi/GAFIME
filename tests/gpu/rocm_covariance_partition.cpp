// Exercise the actual HIP payload. The descriptor arrays and their generation
// stay fixed while the caller changes only how the launch reads those arrays.
#include "precision_abi_smoke_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace gafime_precision_smoke;

constexpr uint32_t kCols = 3;
constexpr uint32_t kDevice = 0;

int exercise(bool legacy, bool graph, bool pairs, uint32_t first_width) {
    // A, B and A*B are balanced, pairwise orthogonal sign vectors. Column
    // 1 must always be scaled: its unscaled square overflows binary32.
    const uint32_t rows = pairs ? 512 : 8;
    std::vector<float> features(rows * kCols), target(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        const float a = (i & 1u) ? 1.0f : -1.0f;
        const float b = (i & 2u) ? 1.0f : -1.0f;
        features[i * kCols] = a;
        features[i * kCols + 1] = 0x1p66f * b;
        features[i * kCols + 2] = -a;
        target[i] = pairs ? a * b : b;
    }

    GafimeGpuMatrix matrix = nullptr;
    int status;
    if (legacy) {
        GafimeMatrixDesc desc{};
        desc.abi_version = GAFIME_ABI_VERSION;
        desc.dtype = GAFIME_DTYPE_F32;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = rows;
        desc.cols = desc.row_stride = kCols;
        desc.bytes = features.size() * sizeof(float);
        status = gafime_gpu_matrix_alloc(kDevice, &desc, &matrix);
    } else {
        GafimePrecisionMatrixDesc desc{};
        desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
        desc.profile = GAFIME_PRECISION_FP32;
        desc.dtype = GAFIME_DTYPE_F32;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = rows;
        desc.cols = desc.row_stride = kCols;
        desc.bytes = features.size() * sizeof(float);
        status = matrix_alloc(kDevice, &desc, &matrix);
    }
    if (status != GAFIME_STATUS_OK) {
        std::fprintf(stderr, "matrix allocation failed (%d)\n", status);
        return 1;
    }
    auto upload = [&] {
        return legacy
            ? gafime_gpu_matrix_upload(matrix, features.data(), target.data(), rows, kCols)
            : matrix_upload_f32(matrix, features.data(), target.data(), rows, kCols);
    };
    auto update = [&](uint32_t count) {
        return legacy
            ? gafime_gpu_matrix_update_target(matrix, target.data(), count)
            : matrix_update_target_f32(matrix, target.data(), count);
    };
    status = upload();

    const uint32_t combos[] = {0, 1, 2};
    const uint32_t metrics[] = {GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2};
    GafimeArityChunk chunks[2]{};
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_ROCM;
    base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL |
        (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
    base.max_arity = pairs ? 2 : 1;
    base.n_samples = rows;
    base.n_features = kCols;
    base.family_count = 1;
    base.combo_indices = {combos, kCols};
    base.metric_ids = {metrics, 2};
    base.chunks = chunks;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 117;
    GafimePrecisionLaunchProtocol typed{};
    typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
    typed.profile = GAFIME_PRECISION_FP32;
    typed.base = &base;

    auto check = [&](uint32_t width, float direction, bool malformed = false) {
        // Split [0 | 1,2] or [0,1 | 2] into unary chunks or a unary and
        // a pair. The latter keeps even the two candidate counts fixed.
        base.chunk_count = width == kCols ? 1 : 2;
        for (uint32_t j = 0; j < base.chunk_count; ++j) {
            auto& chunk = chunks[j];
            const uint32_t span = j == 0 ? width : kCols - width;
            chunk.local_chunk_id = j;
            chunk.family = GAFIME_FAMILY_CONTINUOUS;
            chunk.arity = pairs ? span : 1;
            chunk.combo_count = chunk.descriptor_count = pairs ? 1 : span;
            chunk.descriptor_offset = j == 0 || malformed ? 0 : width;
            chunk.combo_row_offset = j == 0 ? 0 : chunks[0].combo_count;
        }
        uint32_t indices[6]{}, ranks[3]{}, families[3]{}, flags[3]{};
        uint64_t ids[3]{};
        float values[6];
        for (auto& value : values) value = 2.0f;
        GafimeResultTable out{};
        out.abi_version = GAFIME_ABI_VERSION;
        out.max_arity = base.max_arity;
        out.metric_count = 2;
        out.capacity = 3;
        out.combo_indices = indices;
        out.metric_values = values;
        out.ranks = ranks;
        out.families = families;
        out.candidate_ids = ids;
        out.row_flags = flags;
        const int rc = legacy ? gafime_gpu_execute(matrix, &base, &out)
                              : execute_f32(matrix, &typed, &out);
        if (malformed) return rc == GAFIME_STATUS_INVALID_ARGUMENT;
        if (rc != GAFIME_STATUS_OK || out.row_count != (pairs ? 2u : 3u) ||
            ((out.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0) != graph) {
            std::fprintf(stderr, "execute rc=%d rows=%llu flags=%u\n",
                rc, static_cast<unsigned long long>(out.row_count), out.flags);
            return false;
        }
        // Only the descriptor containing B correlates with the target.
        const uint32_t hit = pairs ? 2 - width : 1;
        for (uint32_t row = 0; row < out.row_count; ++row) {
            const float expected = row != hit ? 0.0f :
                (pairs && width == 1 ? -direction : direction);
            const uint32_t start = pairs && row == 1 ? width : row;
            if (ids[row] != row || indices[row * base.max_arity] != start ||
                (pairs && indices[2 * row + 1] != (row == hit ? start + 1 : UINT32_MAX)) ||
                values[2 * row] != expected ||
                values[2 * row + 1] != expected * expected) {
                std::fprintf(stderr, "split=%u row=%u r=%g r2=%g expected r=%g\n",
                    width, row, values[2 * row], values[2 * row + 1], expected);
                return false;
            }
        }
        return true;
    };

    // Warm each layout. Validation must precede reuse, including on a hit.
    const uint32_t other = kCols - first_width;
    bool ok = status == GAFIME_STATUS_OK &&
        check(first_width, 1) && check(first_width, 1) &&
        check(other, 1, true) && check(other, 1) && check(other, 1) &&
        check(first_width, 1);
    if (ok && !pairs) {
        // Also shrink and then grow the chunk array at one generation.
        ok = check(kCols, 1) && check(other, 1);
    }
    if (ok) {
        // Only the target changes. Both chunks now require scaling.
        for (auto& value : target) value *= -0x1p66f;
        status = update(rows);
        ok = status == GAFIME_STATUS_OK && check(first_width, -1) && check(other, -1);
    }
    if (ok && !pairs && first_width == 1) {
        // Re-upload with a masked target. The following finite replacement
        // must have the new feature moments ready on the ABI 1.0 unary path.
        for (uint32_t i = 0; i < rows; ++i) {
            const float b = (i & 2u) ? 1.0f : -1.0f;
            features[i * kCols + 1] = 4.0f * b;
            target[i] = i < 4 ? std::numeric_limits<float>::quiet_NaN() : b;
        }
        status = upload();
        ok = status == GAFIME_STATUS_OK && check(kCols, 1);
        for (uint32_t i = 0; i < rows; ++i) target[i] = (i & 2u) ? -0.5f : 0.5f;
        if (ok) {
            status = update(rows);
            ok = status == GAFIME_STATUS_OK && check(kCols, -1) && check(kCols, -1);
        }
        // A rejected target must leave the last valid scores intact. Halve
        // the feature amplitude too, so stale feature moments would give 0.5.
        for (float& value : target) value *= -0.5f;
        if (ok) {
            status = update(rows - 1);
            ok = status == GAFIME_STATUS_INVALID_ARGUMENT && check(kCols, -1);
        }
        if (ok) {
            for (uint32_t i = 0; i < rows; ++i) features[i * kCols + 1] *= 0.5f;
            status = upload();
            ok = status == GAFIME_STATUS_OK && check(kCols, 1) && check(kCols, 1);
        }
    }
    if (legacy) {
        gafime_gpu_matrix_free(matrix);
    } else if (matrix_free(matrix) != GAFIME_STATUS_OK) {
        ok = false;
    }
    if (!ok) {
        std::fprintf(stderr, "ROCm ABI 1.%d graph=%d pairs=%d first=%u mutation rc=%d\n",
            !legacy, graph, pairs, first_width, status);
    }
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    GafimeGpuDeviceInfo device{};
    if (gafime_gpu_device_info(kDevice, &device) != GAFIME_STATUS_OK ||
        device.backend_kind != GAFIME_BACKEND_ROCM || device.device_id != kDevice ||
        (device.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) == 0) {
        std::fprintf(stderr, "ROCm device 0 with generation-aware descriptors required\n");
        return 1;
    }
    std::printf("device=%u %s wave=%u driver=%u runtime=%u\n", device.device_id,
        device.name, device.warp_size, device.driver_version, device.runtime_version);
    int failed = 0;
    for (bool legacy : {false, true}) {
        for (bool graph : {false, true}) {
            for (bool pairs : {false, true}) {
                for (uint32_t width : {1u, 2u}) {
                    failed += exercise(legacy, graph, pairs, width);
                }
            }
        }
    }
    std::printf("ROCm covariance repartitions: %d of 16 failed\n", failed);
    return failed == 0 ? 0 : 1;
}
