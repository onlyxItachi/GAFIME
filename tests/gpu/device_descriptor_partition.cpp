// Exercise the linked device payload. The descriptor arrays and their generation
// stay fixed while the caller changes only how the launch reads those arrays.
#include "precision_abi_smoke_adapter.hpp"
#ifdef GAFIME_TEST_CUDA_PARTITION
#include <cuda_runtime_api.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

using namespace gafime_precision_smoke;

constexpr uint32_t kCols = 3;
constexpr uint32_t kDevice = 0;
constexpr uint32_t kBackend = GAFIME_PARTITION_BACKEND;
static_assert(kBackend == GAFIME_BACKEND_METAL || kBackend == GAFIME_BACKEND_ROCM ||
              kBackend == GAFIME_BACKEND_CUDA);
constexpr bool kMetal = kBackend == GAFIME_BACKEND_METAL;
constexpr const char* kName = kMetal ? "Metal" : (kBackend == GAFIME_BACKEND_CUDA ? "CUDA" : "ROCm");

int allocate(bool legacy, uint32_t rows, uint32_t cols, GafimeGpuMatrix* matrix,
             uint32_t profile = GAFIME_PRECISION_FP32) {
    if (legacy) {
        GafimeMatrixDesc desc{};
        desc.abi_version = GAFIME_ABI_VERSION;
        desc.dtype = GAFIME_DTYPE_F32;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = rows;
        desc.cols = desc.row_stride = cols;
        desc.bytes = sizeof(float) * rows * cols;
        return gafime_gpu_matrix_alloc(kDevice, &desc, matrix);
    }
    GafimePrecisionMatrixDesc desc{};
    desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
    desc.profile = profile;
    desc.dtype = GAFIME_DTYPE_F32;
    desc.layout = GAFIME_MATRIX_ROW_MAJOR;
    desc.rows = rows;
    desc.cols = desc.row_stride = cols;
    desc.bytes = sizeof(float) * rows * cols;
    return matrix_alloc(kDevice, &desc, matrix);
}

bool release(bool legacy, GafimeGpuMatrix matrix) {
    if (!legacy) return matrix_free(matrix) == GAFIME_STATUS_OK;
    gafime_gpu_matrix_free(matrix);
    return true;
}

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
    int status = allocate(legacy, rows, kCols, &matrix);
    if (status != GAFIME_STATUS_OK) {
        std::fprintf(stderr, "matrix allocation failed (%d)\n", status);
        return 1;
    }
    auto upload = [&](uint32_t count) {
        return legacy
            ? gafime_gpu_matrix_upload(matrix, features.data(), target.data(), count, kCols)
            : matrix_upload_f32(matrix, features.data(), target.data(), count, kCols);
    };
    auto update = [&](uint32_t count) {
        return legacy
            ? gafime_gpu_matrix_update_target(matrix, target.data(), count)
            : matrix_update_target_f32(matrix, target.data(), count);
    };
    // The typed ROCm smoke checks this on all three storage profiles.
    if ((legacy || kMetal) && !graph && !pairs && first_width == 1) {
        status = update(rows);
        if (status != GAFIME_STATUS_INVALID_ARGUMENT) {
            std::fprintf(stderr, "%s ABI 1.%d target before upload rc=%d\n",
                kName, !legacy, status);
            release(legacy, matrix);
            return 1;
        }
    }
    status = upload(rows);

    const uint32_t combos[] = {0, 1, 2};
    const uint32_t metrics[] = {GAFIME_METRIC_PEARSON, GAFIME_METRIC_R2};
    GafimeArityChunk chunks[2]{};
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = kBackend;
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
        status = upload(rows);
        ok = status == GAFIME_STATUS_OK && check(kCols, 1);
        for (uint32_t i = 0; i < rows; ++i) target[i] = (i & 2u) ? -0.5f : 0.5f;
        if (ok) {
            status = update(rows);
            ok = status == GAFIME_STATUS_OK && check(kCols, -1) && check(kCols, -1);
        }
        // Both wrong-length requests must fail validation without changing
        // the last valid scores. Require the exact status to catch transfer errors.
        for (float& value : target) value *= -0.5f;
        if (ok) {
            status = update(rows - 1);
            ok = status == GAFIME_STATUS_INVALID_ARGUMENT && check(kCols, -1);
        }
        if (ok) {
            // Replacing B by A would erase the only nonzero correlation.
            for (uint32_t i = 0; i < rows; ++i)
                features[i * kCols + 1] = features[i * kCols];
            status = upload(rows - 1);
            ok = status == GAFIME_STATUS_INVALID_ARGUMENT && check(kCols, -1);
        }
        if (ok) {
            // A full overwrite must succeed. Halve the previous amplitude
            // so stale feature moments would give 0.5.
            for (uint32_t i = 0; i < rows; ++i)
                features[i * kCols + 1] = (i & 2u) ? 2.0f : -2.0f;
            status = upload(rows);
            ok = status == GAFIME_STATUS_OK && check(kCols, 1) && check(kCols, 1);
        }
    }
    if (!release(legacy, matrix)) ok = false;
    if (!ok) {
        std::fprintf(stderr, "%s ABI 1.%d graph=%d pairs=%d first=%u mutation rc=%d\n",
            kName, !legacy, graph, pairs, first_width, status);
    }
    return ok ? 0 : 1;
}

enum class ShortCase { ScaledUnary, MaskedUnary, MaskedPair, BinnedUnary };

template <bool Mixed = false, uint32_t split = Mixed ? 6u : 32u>
int short_covariance_partition(bool legacy, bool graph, ShortCase mode) {
    // The split counts candidates in a chunk, independent of sample count.
    // HIP mixed uses float storage with double results.
    constexpr uint32_t columns = 2 * split + 1, paired = 128, rows = paired + 1;
    constexpr uint32_t profile = Mixed ? GAFIME_PRECISION_MIXED : GAFIME_PRECISION_FP32;
    using Score = std::conditional_t<Mixed, double, float>;
    using Table = std::conditional_t<Mixed, GafimeResultTableF64, GafimeResultTable>;
    const bool pairs = mode == ShortCase::MaskedPair;
    const bool masked = mode == ShortCase::MaskedUnary || pairs;
    const bool binned = mode == ShortCase::BinnedUnary;
    const uint32_t arity = pairs ? 2u : 1u;
    const uint32_t stride = pairs ? columns + 1 : columns;
    constexpr float missing = std::numeric_limits<float>::quiet_NaN();
    float features[rows * (columns + 1)]{}, target[rows]{}, expected[columns]{};
    uint32_t combos[2 * columns]{};
    for (uint32_t j = 0; j < columns; ++j) {
        combos[j * arity] = columns - 1 - j;
        if (pairs) combos[j * arity + 1] = columns;
    }
    if (binned) {
        // Four equiprobable levels leave both chunks unscaled. The missing
        // last target bypasses the complete-input unary Pearson cache.
        target[paired] = missing;
        for (uint32_t i = 0; i < paired; ++i) {
            target[i] = static_cast<float>(i % 4);
            for (uint32_t j = 0; j < columns; ++j) {
                expected[j] = (j & 1u) ? -1.0f : 1.0f;
                features[i * stride + j] = expected[j] * target[i];
            }
        }
    } else if (masked) {
        // Seven paired rows. Opposite copies at missing targets give every
        // left operand mean zero. The last column has marginal mean two,
        // so its paired factor is -1 (zero under incorrect paired centering,
        // +1 without centering). Means include all rows, so pair features
        // must stay finite, even at a missing target. Only the unary case
        // can additionally mask a finite target with missing features.
        for (auto& value : target) value = missing;
        if (pairs) {
            for (uint32_t i = 14; i < rows; ++i) features[i * stride + columns] = 2.0f;
        } else {
            target[14] = -2.0f;
            for (uint32_t j = 0; j < columns; ++j) features[14 * stride + j] = missing;
        }
        for (uint32_t i = 0; i < 14; i += 2) {
            target[i] = i == 12 ? std::nextafter(0.1f, 1.0f) : 0.1f;
            for (uint32_t j = 0; j < columns; ++j) {
                const float direction = 1.0f - static_cast<float>(j % 3);
                const float x = direction == 0.0f ? 0.1f : direction * target[i];
                features[i * stride + j] = x;
                features[(i + 1) * stride + j] = -x;
                expected[j] = pairs ? -direction : direction;
            }
            if (pairs) {
                features[i * stride + columns] = 1.0f;
                features[(i + 1) * stride + columns] = 3.0f;
            }
        }
    } else {
        // Last target row forces generic unary covariance on both ABIs.
        // Flip f balanced sign pairs for r = 1 - 4*f/128. Cycle through
        // the 65 exact signed scores. The descriptor crossing the split
        // has nonzero covariance for both 32 and 128.
        target[paired] = missing;
        for (uint32_t i = 0; i < paired; ++i) {
            target[i] = (i & 1u) ? 1.0f : -1.0f;
            for (uint32_t j = 0; j < columns; ++j) {
                // The middle column changes chunks. Its square overflows
                // without scaling, exposing stale per-chunk modes.
                const uint32_t flips = (j + 1) % (paired / 2 + 1);
                const float amplitude = j == split ? 0x1p66f : 1.0f;
                features[i * stride + j] = amplitude * (i < 2 * flips ? -target[i] : target[i]);
                expected[j] = 1.0f - static_cast<float>(flips) / 32.0f;
            }
        }
    }
    GafimeGpuMatrix matrix = nullptr;
    int status = allocate(legacy, rows, stride, &matrix, profile);
    if (status != GAFIME_STATUS_OK) {
        std::fprintf(stderr, "%s short partition allocation rc=%d\n", kName, status);
        return 1;
    }
    status = legacy ? gafime_gpu_matrix_upload(matrix, features, target, rows, stride)
                    : matrix_upload_f32(matrix, features, target, rows, stride);

    const uint32_t metrics[] = {GAFIME_METRIC_PEARSON,
        static_cast<uint32_t>(binned ? GAFIME_METRIC_MUTUAL_INFO : GAFIME_METRIC_R2)};
    GafimeShapeHint hints[2]{};
    GafimeArityChunk chunks[2]{};
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = kBackend;
    base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL |
        (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
    if (binned) {
        // Fixed hints per chunk. Replaying the previous graph would still
        // score every descriptor, but use the wrong bins for each row
        // crossing the split. Only the partition changes between calls.
        base.flags |= GAFIME_LAUNCH_FLAG_MI_APPROX;
        hints[0].vendor_hint = 2;
        hints[1].vendor_hint = 4;
        chunks[1].shape_hint_index = 1;
        base.shape_hints = hints;
        base.shape_hint_count = 2;
    }
    base.max_arity = arity;
    base.family_count = 1;
    base.n_samples = rows;
    base.n_features = stride;
    base.combo_indices = {combos, columns * arity};
    base.metric_ids = {metrics, 2};
    base.chunks = chunks;
    base.chunk_count = 2;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 119;
    GafimePrecisionLaunchProtocol typed{};
    typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
    typed.profile = profile;
    typed.base = &base;

    uint64_t expected_peak = 0;
    auto check = [&](uint32_t width, float sign = 1.0f) {
        for (uint32_t j = 0; j < 2; ++j) {
            auto& chunk = chunks[j];
            chunk.local_chunk_id = j;
            chunk.family = GAFIME_FAMILY_CONTINUOUS;
            chunk.arity = arity;
            chunk.combo_count = chunk.descriptor_count = j == 0 ? width : columns - width;
            chunk.combo_row_offset = j == 0 ? 0 : width;
            chunk.descriptor_offset = chunk.combo_row_offset * arity;
        }
        uint64_t peak = 0;
        status = legacy ? gafime_gpu_execution_memory_peak(matrix, &base, &peak)
                        : execution_memory_peak(matrix, &typed, &peak);
        if (expected_peak == 0) expected_peak = peak;
        if (status != GAFIME_STATUS_OK || peak == 0 || peak != expected_peak) {
            std::fprintf(stderr, "split=%u peak=%llu expected=%llu\n", width,
                static_cast<unsigned long long>(peak), static_cast<unsigned long long>(expected_peak));
            return false;
        }
        uint32_t indices[2 * columns]{}, ranks[columns]{}, families[columns]{}, flags[columns]{};
        uint64_t ids[columns]{};
        Score values[2 * columns];
        // An unwritten score must not pass the constant-target check.
        for (auto& value : values) value = missing;
        Table out{};
        out.abi_version = Mixed ? GAFIME_PRECISION_ABI_VERSION : GAFIME_ABI_VERSION;
        out.max_arity = arity;
        out.metric_count = 2;
        out.capacity = columns;
        out.combo_indices = indices;
        out.metric_values = values;
        out.ranks = ranks;
        out.families = families;
        out.candidate_ids = ids;
        out.row_flags = flags;
        if constexpr (Mixed) {
            status = execute_f64(matrix, &typed, &out);
        } else {
            status = legacy ? gafime_gpu_execute(matrix, &base, &out)
                            : execute_f32(matrix, &typed, &out);
        }
        if (status != GAFIME_STATUS_OK || out.row_count != columns ||
            ((out.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0) != graph) {
            std::fprintf(stderr, "split=%u rows=%llu flags=%u\n", width,
                static_cast<unsigned long long>(out.row_count), out.flags);
            return false;
        }
        for (uint32_t row = 0; row < columns; ++row) {
            const uint32_t start = row * arity;
            const float r = sign * expected[combos[start]];
            const Score second = values[2 * row + 1];
            double expected_second = r * r;
            if (binned) {
                // X = +/-Y gives a bijection of B equal bins. Correct and
                // normalize log(B) over the 128 paired rows. The two scores
                // differ by >0.019, well beyond log rounding in either profile.
                const double bins = row < width ? 2.0 : 4.0;
                expected_second = 1 - (bins - 1) * (bins - 1) / (2 * paired * std::log(bins));
            }
            const bool second_ok = binned
                ? std::abs(second - expected_second) <= (Mixed ? 1e-12 : 5e-6)
                : second == expected_second;
            if (ids[row] != row || indices[start] != combos[start] ||
                (pairs && indices[start + 1] != columns) ||
                families[row] != GAFIME_FAMILY_CONTINUOUS ||
                (r == 0.0f && (std::signbit(values[2 * row]) || std::signbit(second))) ||
                values[2 * row] != r || !second_ok) {
                std::fprintf(stderr, "split=%u row=%u column=%u r=%g %s=%g expected %g %g\n",
                    width, row, indices[start], values[2 * row], binned ? "MI" : "r2",
                    second, r, expected_second);
                return false;
            }
        }
        return true;
    };
    // Same generation, buffers and descriptor count. Swap adjacent
    // widths (6/7, 32/33 or 128/129). Also move a single descriptor
    // across the other 64 or 256 on FP32.
    auto replay = [&](uint32_t width, float sign) {
        return check(width, sign) && check(width, sign);
    };
    bool ok = status == GAFIME_STATUS_OK &&
        replay(split, 1) && replay(split + 1, 1) && check(split);
    if constexpr (!Mixed) {
        ok = ok && replay(1, 1) && replay(columns - 1, 1) && check(split);
    }
    auto update = [&] {
        status = legacy ? gafime_gpu_matrix_update_target(matrix, target, rows)
                        : matrix_update_target_f32(matrix, target, rows);
        return status == GAFIME_STATUS_OK;
    };
    if (ok && masked) {
        // Leave no variation among the paired target values.
        target[12] = 0.1f;
        ok = update() && replay(split, 0);
        target[12] = std::nextafter(0.1f, 1.0f);
    }
    if (ok && !binned) {
        // Replay the opposite partition with a large negative target, then
        // restore the original target without replacing the descriptors.
        for (auto& value : target) value *= -0x1p70f;
        ok = update() && replay(split + 1, -1);
        for (auto& value : target) value *= -0x1p-70f;
        ok = ok && update() && replay(split, 1);
    }
    if (!release(legacy, matrix)) ok = false;
    if (!ok) {
        std::fprintf(stderr, "%s ABI 1.%d graph=%d masked=%d arity=%u split=%u short partition rc=%d\n",
            kName, !legacy, graph, masked, arity, split, status);
    }
    return ok ? 0 : 1;
}

int metal_mi_hints(bool legacy) {
    // X == Y, each of the 64 levels equally frequent. Vary only the hint
    // index, leaving every uploaded array and every buffer size unchanged.
    constexpr uint32_t rows = 1024;
    std::vector<float> data(rows);
    for (uint32_t i = 0; i < rows; ++i) data[i] = static_cast<float>(i % 64);
    GafimeGpuMatrix matrix = nullptr;
    if (allocate(legacy, rows, 1, &matrix) != GAFIME_STATUS_OK) return 1;
    const int upload = legacy
        ? gafime_gpu_matrix_upload(matrix, data.data(), data.data(), rows, 1)
        : matrix_upload_f32(matrix, data.data(), data.data(), rows, 1);

    const uint32_t combo = 0, metric = GAFIME_METRIC_MUTUAL_INFO;
    GafimeShapeHint hints[4]{};
    hints[0].vendor_hint = 2;
    hints[1].vendor_hint = 4;
    hints[2].vendor_hint = 48;
    hints[3].vendor_hint = 96;
    GafimeArityChunk chunk{};
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.arity = chunk.combo_count = chunk.descriptor_count = 1;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_METAL;
    base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
    base.n_samples = rows;
    base.max_arity = base.n_features = base.family_count = base.chunk_count = 1;
    base.combo_indices = {&combo, 1};
    base.metric_ids = {&metric, 1};
    base.chunks = &chunk;
    base.shape_hints = hints;
    base.shape_hint_count = 4;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 118;
    GafimePrecisionLaunchProtocol typed{};
    typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
    typed.profile = GAFIME_PRECISION_FP32;
    typed.base = &base;

    uint64_t cold_peak = 0;
    bool ok = upload == GAFIME_STATUS_OK;
    for (uint32_t index : {0u, 1u, 1u, 3u, 2u, 0u}) {
        if (!ok) break;
        chunk.shape_hint_index = index;
        uint64_t peak = 0;
        const int admission = legacy ? gafime_gpu_execution_memory_peak(matrix, &base, &peak)
                                     : execution_memory_peak(matrix, &typed, &peak);
        if (cold_peak == 0) cold_peak = peak;
        if (admission != GAFIME_STATUS_OK || peak == 0 || peak != cold_peak) {
            std::fprintf(stderr, "Metal MI peak changed at hint %u\n", hints[index].vendor_hint);
            ok = false;
            break;
        }
        uint32_t feature = UINT32_MAX, rank = 0, family = 0, flags = 0;
        uint64_t id = UINT64_MAX;
        float value = -1;
        GafimeResultTable out{};
        out.abi_version = GAFIME_ABI_VERSION;
        out.capacity = out.max_arity = out.metric_count = 1;
        out.combo_indices = &feature;
        out.metric_values = &value;
        out.ranks = &rank;
        out.families = &family;
        out.candidate_ids = &id;
        out.row_flags = &flags;
        const int rc = legacy ? gafime_gpu_execute(matrix, &base, &out)
                              : execute_f32(matrix, &typed, &out);
        // Perfect dependence gives MI = H(X). At the 48-bin Metal cap,
        // 16 bins each contain two levels and 32 contain one level.
        const double bins = index < 2 ? hints[index].vendor_hint : 48;
        const double entropy = bins == 48 ? std::log(64.) - 0.5 * std::log(2.) : std::log(bins);
        const double correction = (bins - 1) * (bins - 1) / (2 * rows);
        const double expected = (entropy - correction) / std::log(bins);
        ok = rc == GAFIME_STATUS_OK && out.row_count == 1 && feature == 0 && id == 0 &&
            std::isfinite(value) && std::abs(value - expected) <= 5e-6;
        if (!ok) {
            std::fprintf(stderr, "Metal ABI 1.%d hint=%u rc=%d MI=%g expected=%g\n",
                !legacy, hints[index].vendor_hint, rc, value, expected);
        }
    }
    if (!release(legacy, matrix)) ok = false;
    return ok ? 0 : 1;
}

}  // namespace

int main() {
#ifdef GAFIME_TEST_CUDA_PARTITION
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && count == 0)) {
        std::fprintf(stderr, "CUDA device unavailable, cannot execute partition replay\n");
        return 77;
    }
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(status));
        return 1;
    }
#endif
    GafimeGpuDeviceInfo device{};
    if (gafime_gpu_device_info(kDevice, &device) != GAFIME_STATUS_OK ||
        device.backend_kind != kBackend || device.device_id != kDevice ||
        (device.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) == 0) {
        std::fprintf(stderr, "%s device 0 with generation-aware descriptors required\n", kName);
        return 1;
    }
    std::printf("device=%u %s wave=%u driver=%u runtime=%u\n", device.device_id,
        device.name, device.warp_size, device.driver_version, device.runtime_version);
    int failed = 0, cases = 0;
    for (bool legacy : {false, true}) {
        if (kMetal) {
            failed += metal_mi_hints(legacy);
            ++cases;
        } else {
            failed += short_covariance_partition(legacy, true, ShortCase::BinnedUnary);
            ++cases;
            if (kBackend == GAFIME_BACKEND_CUDA) {
                // Move descriptor 128 between two chunks on one graph-enabled
                // matrix. The MI hint makes stale partition reuse observable
                // even when all covariance scores would still be correct.
                for (auto mode : {ShortCase::ScaledUnary, ShortCase::MaskedPair,
                                  ShortCase::BinnedUnary}) {
                    failed += short_covariance_partition<false, 128>(legacy, true, mode);
                    ++cases;
                }
            }
            if (kBackend == GAFIME_BACKEND_ROCM && !legacy) {
                failed += short_covariance_partition<true>(false, true, ShortCase::BinnedUnary);
                ++cases;
            }
        }
        for (bool graph : {false, true}) {
            if (kMetal && graph) continue;  // Metal does not implement graph replay.
            if (!kMetal) {
                for (auto mode : {ShortCase::ScaledUnary, ShortCase::MaskedUnary,
                                  ShortCase::MaskedPair}) {
                    failed += short_covariance_partition(legacy, graph, mode);
                    ++cases;
                }
                if (kBackend == GAFIME_BACKEND_ROCM && !legacy) {
                    failed += short_covariance_partition<true>(false, graph, ShortCase::MaskedPair);
                    ++cases;
                }
            }
            for (bool pairs : {false, true}) {
                for (uint32_t width : {1u, 2u}) {
                    failed += exercise(legacy, graph, pairs, width);
                    ++cases;
                }
            }
        }
    }
    std::printf("%s descriptor changes: %d of %d failed\n", kName, failed, cases);
    return failed == 0 ? 0 : 1;
}
