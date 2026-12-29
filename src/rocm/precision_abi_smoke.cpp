#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

#include "../common/precision_abi_smoke_adapter.hpp"

namespace {

using namespace gafime_precision_smoke;

constexpr uint64_t kRows = 4;
constexpr uint32_t kCols = 2;
constexpr uint32_t kMetricCount = 4;
constexpr uint32_t kCandidateCount = 2;

int require_status(int status, const char* label, int expected = GAFIME_STATUS_OK) {
    if (status != expected) {
        std::fprintf(stderr, "%s returned %d, expected %d\n", label, status, expected);
        return 1;
    }
    return 0;
}

int require_true(bool condition, const char* label) {
    if (!condition) {
        std::fprintf(stderr, "%s failed\n", label);
        return 1;
    }
    return 0;
}

struct ProtocolFixture {
    uint32_t combos[kCandidateCount] = {0u, 1u};
    uint32_t metrics[kMetricCount] = {
        GAFIME_METRIC_PEARSON,
        GAFIME_METRIC_SPEARMAN,
        GAFIME_METRIC_MUTUAL_INFO,
        GAFIME_METRIC_R2,
    };
    GafimeShapeHint hint{};
    GafimeArityChunk chunk{};
    GafimeLaunchProtocol base{};

    ProtocolFixture() {
        hint.vendor_hint = 2;
        chunk.arity = 1;
        chunk.family = GAFIME_FAMILY_CONTINUOUS;
        chunk.shape_hint_index = 0;
        chunk.combo_count = kCandidateCount;
        chunk.descriptor_count = kCandidateCount;
        chunk.local_chunk_id = 0;
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = GAFIME_BACKEND_ROCM;
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        base.max_arity = 1;
        base.n_samples = kRows;
        base.n_features = kCols;
        base.family_count = 1;
        base.combo_indices = {combos, kCandidateCount};
        base.metric_ids = {metrics, kMetricCount};
        base.chunks = &chunk;
        base.chunk_count = 1;
        base.shape_hints = &hint;
        base.shape_hint_count = 1;
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 919;
    }

    GafimePrecisionLaunchProtocol precision(uint32_t profile) const {
        GafimePrecisionLaunchProtocol protocol{};
        protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
        protocol.profile = profile;
        protocol.base = &base;
        return protocol;
    }
};

struct ResultF32 {
    uint32_t combos[kCandidateCount]{};
    float values[kCandidateCount * kMetricCount]{};
    uint32_t ranks[kCandidateCount]{};
    uint32_t families[kCandidateCount]{};
    uint64_t ids[kCandidateCount]{};
    uint32_t flags[kCandidateCount]{};
    GafimeResultTable table{};

    ResultF32() {
        table.abi_version = GAFIME_ABI_VERSION;
        table.max_arity = 1;
        table.metric_count = kMetricCount;
        table.capacity = kCandidateCount;
        table.combo_indices = combos;
        table.metric_values = values;
        table.ranks = ranks;
        table.families = families;
        table.candidate_ids = ids;
        table.row_flags = flags;
    }
};

struct ResultF64 {
    uint32_t combos[kCandidateCount]{};
    double values[kCandidateCount * kMetricCount]{};
    uint32_t ranks[kCandidateCount]{};
    uint32_t families[kCandidateCount]{};
    uint64_t ids[kCandidateCount]{};
    uint32_t flags[kCandidateCount]{};
    GafimeResultTableF64 table{};

    ResultF64() {
        table.abi_version = GAFIME_PRECISION_ABI_VERSION;
        table.max_arity = 1;
        table.metric_count = kMetricCount;
        table.capacity = kCandidateCount;
        table.combo_indices = combos;
        table.metric_values = values;
        table.ranks = ranks;
        table.families = families;
        table.candidate_ids = ids;
        table.row_flags = flags;
    }
};

GafimePrecisionMatrixDesc matrix_desc(uint32_t profile, uint32_t dtype) {
    GafimePrecisionMatrixDesc desc{};
    desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
    desc.profile = profile;
    desc.dtype = dtype;
    desc.layout = GAFIME_MATRIX_ROW_MAJOR;
    desc.rows = kRows;
    desc.cols = kCols;
    desc.row_stride = kCols;
    desc.bytes = kRows * kCols * (dtype == GAFIME_DTYPE_F32 ? sizeof(float) : sizeof(double));
    return desc;
}

int check_empty_matrix(GafimeGpuMatrix matrix, uint32_t profile,
                       const void* features, const void* target) {
    const auto dtype = route_for_profile(profile).storage_dtype;
    // A correctly typed, full-length target cannot initialize the features.
    // Invalid upload arguments must not publish a valid generation either.
    return require_status(matrix_update_target(matrix, dtype, target, kRows),
                          "target_before_upload", GAFIME_STATUS_INVALID_ARGUMENT) ||
        require_status(matrix_upload(matrix, dtype, features, target, kRows - 1, kCols),
                       "short_initial_upload", GAFIME_STATUS_INVALID_ARGUMENT) ||
        require_status(matrix_update_target(matrix, dtype, target, kRows),
                       "target_after_rejected_upload", GAFIME_STATUS_INVALID_ARGUMENT);
}

int run_centering_rounding(bool legacy) {
    // Compare the *linked* legacy and mixed routes. The first column's
    // double sum times the rounded reciprocal gives lo after narrowing.
    // Division followed by narrowing gives hi. Only rows 0 and 2 have a
    // finite target. Their centered products are 72*scale and 72*mean,
    // so a one-ULP change flips a Spearman tie into a strict order.
    constexpr uint64_t rows = 49;
    constexpr float lo = 0x1.800002p+0f, hi = 0x1.800004p+0f;
    float x[rows * kCols] = {73.5f, 0, 0x1.26p-17f, 0, 0, -72, 0, 72};
    float y[rows];
    for (auto& v : y) v = std::numeric_limits<float>::quiet_NaN();
    y[0] = 1;
    y[2] = -1;
    GafimeGpuMatrix matrix = nullptr;
    int status;
    if (legacy) {
        const GafimeMatrixDesc desc{GAFIME_ABI_VERSION, GAFIME_DTYPE_F32,
            GAFIME_MATRIX_ROW_MAJOR, 0, rows, kCols, kCols, sizeof(x)};
        status = gafime_gpu_matrix_alloc(0, &desc, &matrix);
    } else {
        auto desc = matrix_desc(GAFIME_PRECISION_MIXED, GAFIME_DTYPE_F32);
        desc.rows = rows;
        desc.bytes = sizeof(x);
        status = matrix_alloc(0, &desc, &matrix);
    }
    if (require_status(status, "centering_alloc")) return 1;

    ProtocolFixture fixture;
    fixture.base.n_samples = rows;
    fixture.base.max_arity = fixture.chunk.arity = 2;
    fixture.chunk.combo_count = fixture.chunk.descriptor_count = 1;
    fixture.base.metric_ids.len = 1;
    fixture.metrics[0] = GAFIME_METRIC_SPEARMAN;
    const auto protocol = fixture.precision(GAFIME_PRECISION_MIXED);
    auto check = [&](float scale, double expected) {
        x[1] = scale;
        x[3] = -scale;
        status = legacy ? gafime_gpu_matrix_upload(matrix, x, y, rows, kCols)
                        : matrix_upload_f32(matrix, x, y, rows, kCols);
        if (require_status(status, "centering_upload")) return false;
        ResultF32 narrow;
        ResultF64 wide;
        // Each fixture has two descriptor slots, now one pair.
        narrow.table.max_arity = wide.table.max_arity = 2;
        narrow.table.capacity = wide.table.capacity = 1;
        narrow.table.metric_count = wide.table.metric_count = 1;
        narrow.values[0] = 2;
        wide.values[0] = 2;
        status = legacy ? gafime_gpu_execute(matrix, &fixture.base, &narrow.table)
                        : execute_f64(matrix, &protocol, &wide.table);
        if (require_status(status, "centering_execute")) return false;
        const double score = legacy ? narrow.values[0] : wide.values[0];
        if ((legacy ? narrow.table.row_count : wide.table.row_count) == 1 &&
            score == expected) return true;
        std::fprintf(stderr, "centering ABI 1.%d scale=%a score=%g expected=%g\n",
            !legacy, static_cast<double>(scale), score, expected);
        return false;
    };
    const bool ok = check(lo, legacy ? 0 : -1) && check(hi, legacy ? 1 : 0);
    if (legacy) gafime_gpu_matrix_free(matrix);
    else if (require_status(matrix_free(matrix), "centering_free")) return 1;
    return !ok;
}

int run_fp32_and_mixed(
    uint32_t profile,
    const float* features,
    const float* target,
    ProtocolFixture* fixture,
    ResultF32* fp32_result,
    ResultF64* f64_result,
    uint64_t* peak_out
) {
    GafimeGpuMatrix matrix = nullptr;
    const auto desc = matrix_desc(profile, GAFIME_DTYPE_F32);
    int failed = require_status(
        matrix_alloc(0, &desc, &matrix), "precision_f32_matrix_alloc");
    if (!failed) failed = check_empty_matrix(matrix, profile, features, target);
    if (!failed) {
        failed = require_status(
            matrix_upload_f32(matrix, features, target, kRows, kCols),
            "precision_f32_matrix_upload");
    }
    const GafimePrecisionLaunchProtocol protocol = fixture->precision(profile);
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_execute")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_execute");
    }
    if (!failed) {
        failed = require_status(
            execution_memory_peak(matrix, &protocol, peak_out),
            "precision_f32_memory_peak");
    }
    // Same descriptor generation and pointer, now captured/replayed.  It must
    // stay matrix-local even though fp32/mixed/fp64 use the same generation.
    fixture->base.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_graph")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_graph");
    }
    fixture->base.flags &= ~GAFIME_LAUNCH_FLAG_GRAPH;
    if (!failed) {
        const uint32_t flags = profile == GAFIME_PRECISION_FP32
            ? fp32_result->table.flags
            : f64_result->table.flags;
        failed = require_true(
            (flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0,
            "precision_graph_replay_profile_local");
    }
    // ROCm significance is orchestrated by Rust using target replacement and
    // device execution/ranking.  The payload intentionally has no compact
    // native permutation ABI, so validate the supported primitive and restore
    // the baseline resident target before returning.
    if (!failed) {
        const float replacement[kRows] = {3.0f, 2.0f, 1.0f, 0.0f};
        failed = require_status(
            matrix_update_target_f32(matrix, replacement, kRows),
            "precision_f32_target_replacement");
    }
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_replacement_execute")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_replacement_execute");
    }
    if (!failed) {
        failed = require_status(
            matrix_update_target_f32(matrix, target, kRows),
            "precision_f32_target_restore");
    }
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_restored_execute")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_restored_execute");
    }
    // The high target requires scaled covariance in fp32 (its square would
    // overflow), while target replacement below returns the same descriptors
    // to the unscaled path. Both routes must remain finite and profile-typed.
    const float covariance_features[kRows * kCols] = {
        -3.0f, 0.0f,
        -1.0f, 1.0f,
        1.0f, 2.0f,
        3.0f, 3.0f,
    };
    const float scaled_target[kRows] = {-3.0e30f, -1.0e30f, 1.0e30f, 3.0e30f};
    const float unscaled_target[kRows] = {-3.0f, -1.0f, 1.0f, 3.0f};
    if (!failed) {
        failed = require_status(
            matrix_upload_f32(
                matrix, covariance_features, scaled_target, kRows, kCols),
            "precision_f32_scaled_covariance_upload");
    }
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_scaled_covariance_execute")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_scaled_covariance_execute");
    }
    if (!failed) {
        const double pearson = profile == GAFIME_PRECISION_FP32
            ? static_cast<double>(fp32_result->values[0]) : f64_result->values[0];
        failed = require_true(
            std::isfinite(pearson) && pearson > 0.99,
            "precision_f32_scaled_covariance_finite");
    }
    if (!failed) {
        failed = require_status(
            matrix_update_target_f32(matrix, unscaled_target, kRows),
            "precision_f32_covariance_mode_replacement");
    }
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_unscaled_covariance_execute")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_unscaled_covariance_execute");
    }
    if (!failed) {
        const double pearson = profile == GAFIME_PRECISION_FP32
            ? static_cast<double>(fp32_result->values[0]) : f64_result->values[0];
        failed = require_true(
            std::isfinite(pearson) && pearson > 0.99,
            "precision_f32_unscaled_covariance_finite");
    }
    if (!failed) {
        failed = require_status(
            matrix_upload_f32(matrix, features, target, kRows, kCols),
            "precision_f32_baseline_restore");
    }
    if (!failed) {
        failed = profile == GAFIME_PRECISION_FP32
            ? require_status(execute_f32(matrix, &protocol, &fp32_result->table),
                             "precision_fp32_baseline_restore_execute")
            : require_status(execute_f64(matrix, &protocol, &f64_result->table),
                             "precision_mixed_baseline_restore_execute");
    }
    matrix_free(matrix);
    return failed;
}

int run_fp64(
    const double* features,
    const double* target,
    ProtocolFixture* fixture,
    ResultF64* result,
    uint64_t* peak_out
) {
    GafimeGpuMatrix matrix = nullptr;
    const auto desc = matrix_desc(GAFIME_PRECISION_FP64, GAFIME_DTYPE_F64);
    int failed = require_status(
        matrix_alloc(0, &desc, &matrix), "precision_fp64_matrix_alloc");
    if (!failed) failed = check_empty_matrix(matrix, GAFIME_PRECISION_FP64, features, target);
    if (!failed) {
        failed = require_status(
            matrix_upload_f64(matrix, features, target, kRows, kCols),
            "precision_fp64_matrix_upload");
    }
    GafimePrecisionLaunchProtocol protocol = fixture->precision(GAFIME_PRECISION_FP64);
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table), "precision_fp64_execute");
    }
    if (!failed) {
        failed = require_status(
            execution_memory_peak(matrix, &protocol, peak_out),
            "precision_fp64_memory_peak");
    }
    if (!failed) {
        failed = require_true(
            std::fabs(result->values[0]) > 0.99,
            "fp64_preserves_values_that_collapse_to_fp32");
    }
    // Diagnostics share their public ABI-1.0 batch shape, but must dispatch
    // from an ABI-1.1 precision matrix without reinterpreting the f64 storage
    // as a legacy float matrix.
    if (!failed) {
        uint32_t diagnostic_combo[] = {0u};
        uint64_t overflow_rows[] = {UINT64_C(99)};
        uint32_t diagnostic_flags[] = {UINT32_MAX};
        GafimeInteractionDiagnosticBatch diagnostics{};
        diagnostics.abi_version = GAFIME_ABI_VERSION;
        diagnostics.max_arity = 1;
        diagnostics.row_count = 1;
        diagnostics.combo_indices = diagnostic_combo;
        diagnostics.combo_index_count = 1;
        diagnostics.overflow_row_counts = overflow_rows;
        diagnostics.flags = diagnostic_flags;
        failed = require_status(
            interaction_diagnostics(matrix, &diagnostics),
            "precision_fp64_interaction_diagnostics");
        if (!failed) {
            failed = require_true(
                overflow_rows[0] == 0 && diagnostic_flags[0] == 0,
                "precision_fp64_interaction_diagnostics_values");
        }
    }
    // Route the same resident numeric family through the non-continuous
    // descriptors too; planning stays integer and output family identity is
    // preserved by the precision result writer.
    fixture->chunk.family = GAFIME_FAMILY_TIME_SERIES;
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table), "precision_time_series_execute");
    }
    if (!failed) {
        failed = require_true(
            result->families[0] == GAFIME_FAMILY_TIME_SERIES,
            "precision_time_series_family_identity");
    }
    fixture->chunk.family = GAFIME_FAMILY_DECISION_PATH;
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table), "precision_decision_path_execute");
    }
    if (!failed) {
        failed = require_true(
            result->families[0] == GAFIME_FAMILY_DECISION_PATH,
            "precision_decision_path_family_identity");
    }
    fixture->chunk.family = GAFIME_FAMILY_CONTINUOUS;
    if (!failed) {
        const double replacement[kRows] = {3.0, 2.0, 1.0, 0.0};
        failed = require_status(
            matrix_update_target_f64(matrix, replacement, kRows),
            "precision_fp64_target_replacement");
    }
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table),
            "precision_fp64_replacement_execute");
    }
    if (!failed) {
        failed = require_status(
            matrix_update_target_f64(matrix, target, kRows),
            "precision_fp64_target_restore");
    }
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table),
            "precision_fp64_restored_execute");
    }
    const double covariance_features[kRows * kCols] = {
        -3.0, 0.0,
        -1.0, 1.0,
        1.0, 2.0,
        3.0, 3.0,
    };
    const double scaled_target[kRows] = {-3.0e200, -1.0e200, 1.0e200, 3.0e200};
    const double unscaled_target[kRows] = {-3.0, -1.0, 1.0, 3.0};
    if (!failed) {
        failed = require_status(
            matrix_upload_f64(
                matrix, covariance_features, scaled_target, kRows, kCols),
            "precision_fp64_scaled_covariance_upload");
    }
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table),
            "precision_fp64_scaled_covariance_execute");
    }
    if (!failed) {
        failed = require_true(
            std::isfinite(result->values[0]) && result->values[0] > 0.99,
            "precision_fp64_scaled_covariance_finite");
    }
    if (!failed) {
        failed = require_status(
            matrix_update_target_f64(matrix, unscaled_target, kRows),
            "precision_fp64_covariance_mode_replacement");
    }
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table),
            "precision_fp64_unscaled_covariance_execute");
    }
    if (!failed) {
        failed = require_true(
            std::isfinite(result->values[0]) && result->values[0] > 0.99,
            "precision_fp64_unscaled_covariance_finite");
    }
    if (!failed) {
        failed = require_status(
            matrix_upload_f64(matrix, features, target, kRows, kCols),
            "precision_fp64_baseline_restore");
    }
    if (!failed) {
        failed = require_status(
            execute_f64(matrix, &protocol, &result->table),
            "precision_fp64_baseline_restore_execute");
    }
    matrix_free(matrix);
    return failed;
}

// At the first 8-bin shape all samples are normal or zero. The inverse
// span overflows in StorageT, including fp32 storage on the mixed route.
// Swapping the tiny span to y also moves the signal to a different column.
template <typename StorageT, typename ScoreT>
int run_fixed_mi_overflow(uint32_t profile) {
    constexpr uint64_t rows = 512;
    constexpr StorageT m = std::numeric_limits<StorageT>::min();
    const auto route = route_for_profile(profile);
    std::vector<StorageT> x(rows * kCols), y(rows), replacement(rows);
    for (uint64_t i = 0; i < rows; ++i) {
        y[i] = static_cast<StorageT>(i % 2);
        x[i * kCols] = m * (1 + y[i]);
        x[i * kCols + 1] = static_cast<StorageT>((i / 2) % 2);
        replacement[i] = m * (1 + x[i * kCols + 1]);
    }

    ProtocolFixture fixture;
    fixture.hint.vendor_hint = 8;
    fixture.base.n_samples = rows;
    fixture.base.flags |= GAFIME_LAUNCH_FLAG_MI_APPROX;
    fixture.metrics[0] = GAFIME_METRIC_MUTUAL_INFO;
    fixture.base.metric_ids.len = 1;
    const auto protocol = fixture.precision(profile);
    auto desc = matrix_desc(profile, route.storage_dtype);
    desc.rows = rows;
    desc.bytes = x.size() * sizeof(StorageT);
    GafimeGpuMatrix matrix = nullptr;
    if (require_status(matrix_alloc(0, &desc, &matrix), "mi_overflow_alloc")) {
        return 1;
    }
    int failed = require_status(
        matrix_upload(matrix, route.storage_dtype, x.data(), y.data(), rows, kCols),
        "mi_overflow_upload");
    auto check = [&](uint32_t signal, bool graph) {
        if (failed) return;
        std::conditional_t<std::is_same_v<ScoreT, float>, ResultF32, ResultF64> result;
        result.table.metric_count = 1;
        failed = require_status(
            execute(matrix, &protocol, &result.table, route.result_dtype), "mi_overflow_execute");
        if (failed) return;
        // Two joint cells of 256 each versus four independent cells of 128.
        const double expected = 1.0 - 1.0 / (2 * rows * std::log(2.0));
        failed = require_true(
            result.table.row_count == 2 && result.combos[0] == 0 && result.combos[1] == 1 &&
            ((result.table.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0) == graph &&
            std::abs(result.values[signal] - expected) <= 8 * std::numeric_limits<ScoreT>::epsilon() &&
            result.values[1 - signal] == 0,
            "mi_overflow_score");
        if (failed) {
            std::fprintf(stderr, "profile=%u signal=%u graph=%d scores=%.17g,%.17g\n",
                         profile, signal, int(graph), result.values[0], result.values[1]);
        }
    };
    check(0, false);
    fixture.base.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
    check(0, true);
    check(0, true);
    if (!failed) {
        failed = require_status(
            matrix_update_target(matrix, route.storage_dtype, replacement.data(), rows),
            "mi_overflow_update");
    }
    check(1, true);
    fixture.base.flags &= ~GAFIME_LAUNCH_FLAG_GRAPH;
    check(1, false);
    return require_status(matrix_free(matrix), "mi_overflow_free") || failed;
}

// MI lanes surround Spearman without a covariance pass to pre-zero them.
// The second signal has no paired rows. Exercise replacement and graph
// reuse at the same caller address, including a one-ULP minority class.
template <typename StorageT, typename ScoreT>
int run_constant_mi(uint32_t profile) {
    const auto route = route_for_profile(profile);
    const auto desc = matrix_desc(profile, route.storage_dtype);
    const auto nan = std::numeric_limits<StorageT>::quiet_NaN();
    // Hide the minority from first, midpoint and last target probes.
    const StorageT x[kRows * kCols] = {0, nan, 1, nan, 0, nan, 0, nan};
    StorageT y[kRows] = {-3, -3, -3, -3};
    ProtocolFixture fixture;
    fixture.metrics[0] = fixture.metrics[3] = GAFIME_METRIC_MUTUAL_INFO;
    fixture.base.flags |= GAFIME_LAUNCH_FLAG_MI_APPROX;
    const auto protocol = fixture.precision(profile);

    GafimeGpuMatrix matrix = nullptr;
    if (require_status(matrix_alloc(0, &desc, &matrix), "constant_mi_alloc")) return 1;
    int failed = require_status(
        matrix_upload(matrix, route.storage_dtype, x, y, kRows, kCols), "constant_mi_upload");
    auto check = [&](bool constant) {
        // The variable case has two joint cells with counts 3 and 1.
        const double expected =
            (-0.75 * std::log(0.75) - 0.25 * std::log(0.25) - 1.0 / (2 * kRows)) / std::log(2.0);
        const double tolerance = std::is_same_v<ScoreT, float> ? 2e-6 : 5e-13;
        for (unsigned pass = 0; !failed && pass < 3; ++pass) {
            if (pass == 0) fixture.base.flags &= ~GAFIME_LAUNCH_FLAG_GRAPH;
            else fixture.base.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
            std::conditional_t<std::is_same_v<ScoreT, float>, ResultF32, ResultF64> result;
            for (auto& v : result.values) v = -9;
            failed = require_status(
                execute(matrix, &protocol, &result.table, route.result_dtype), "constant_mi_execute");
            if (failed) return;
            failed = require_true(
                result.table.row_count == kCandidateCount && result.combos[0] == 0 &&
                result.combos[1] == 1 &&
                ((result.table.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0) == (pass != 0),
                "constant_mi_shape");
            for (uint32_t i = 0; !failed && i < kCandidateCount * kMetricCount; ++i) {
                const auto value = result.values[i];
                const bool zero = constant || i >= kMetricCount;
                failed = require_true(
                    zero ? value == 0 && !std::signbit(value)
                         : std::abs(value - (i == 1 ? 1.0 : expected)) < tolerance,
                    "constant_mi_lane");
            }
        }
    };
    auto update = [&]() {
        if (!failed) failed = require_status(
            matrix_update_target(matrix, route.storage_dtype, y, kRows), "constant_mi_update");
    };
    check(true);
    for (auto& v : y) v = 1;
    y[1] = std::nextafter(StorageT{1}, StorageT{2});
    update();
    check(false);
    for (uint64_t i = 0; i < kRows; ++i) y[i] = i % 2 == 0 ? StorageT{0} : -StorageT{0};
    update();
    check(true);
    y[1] = 1;
    if (!failed) failed = require_status(
        matrix_update_target(matrix, route.storage_dtype, y, kRows - 1),
        "constant_mi_reject", GAFIME_STATUS_INVALID_ARGUMENT);
    check(true);
    update();
    check(false);
    return require_status(matrix_free(matrix), "constant_mi_free") || failed;
}

constexpr uint64_t kCacheRows = 128;
constexpr uint32_t kCacheCols = 2;
constexpr uint32_t kCacheCandidates = 2;

struct SpearmanCacheProtocolFixture {
    uint32_t combos[kCacheCandidates] = {0u, 1u};
    uint32_t metrics[1] = {GAFIME_METRIC_SPEARMAN};
    GafimeArityChunk chunk{};
    GafimeLaunchProtocol base{};

    SpearmanCacheProtocolFixture() {
        chunk.arity = 1;
        chunk.family = GAFIME_FAMILY_CONTINUOUS;
        chunk.combo_row_offset = 0;
        chunk.combo_count = kCacheCandidates;
        chunk.local_chunk_id = 0;
        chunk.descriptor_offset = 0;
        chunk.descriptor_count = kCacheCandidates;
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = GAFIME_BACKEND_ROCM;
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        base.max_arity = 1;
        base.n_samples = kCacheRows;
        base.n_features = kCacheCols;
        base.family_count = 1;
        base.combo_indices = {combos, kCacheCandidates};
        base.metric_ids = {metrics, 1};
        base.chunks = &chunk;
        base.chunk_count = 1;
    }

    GafimePrecisionLaunchProtocol precision(uint32_t profile) const {
        GafimePrecisionLaunchProtocol protocol{};
        protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
        protocol.profile = profile;
        protocol.base = &base;
        return protocol;
    }
};

template <typename Scalar>
struct SpearmanCacheResult;

template <>
struct SpearmanCacheResult<float> {
    float values[kCacheCandidates]{};
    uint32_t combos[kCacheCandidates]{};
    uint32_t ranks[kCacheCandidates]{};
    uint32_t families[kCacheCandidates]{};
    uint64_t ids[kCacheCandidates]{};
    uint32_t flags[kCacheCandidates]{};
    GafimeResultTable table{};

    SpearmanCacheResult() {
        table.abi_version = GAFIME_ABI_VERSION;
        table.max_arity = 1;
        table.metric_count = 1;
        table.capacity = kCacheCandidates;
        table.combo_indices = combos;
        table.metric_values = values;
        table.ranks = ranks;
        table.families = families;
        table.candidate_ids = ids;
        table.row_flags = flags;
    }
};

template <>
struct SpearmanCacheResult<double> {
    double values[kCacheCandidates]{};
    uint32_t combos[kCacheCandidates]{};
    uint32_t ranks[kCacheCandidates]{};
    uint32_t families[kCacheCandidates]{};
    uint64_t ids[kCacheCandidates]{};
    uint32_t flags[kCacheCandidates]{};
    GafimeResultTableF64 table{};

    SpearmanCacheResult() {
        table.abi_version = GAFIME_PRECISION_ABI_VERSION;
        table.max_arity = 1;
        table.metric_count = 1;
        table.capacity = kCacheCandidates;
        table.combo_indices = combos;
        table.metric_values = values;
        table.ranks = ranks;
        table.families = families;
        table.candidate_ids = ids;
        table.row_flags = flags;
    }
};

template <typename StorageT, typename ResultT>
int run_spearman_cache_profile(uint32_t profile) {
    std::vector<StorageT> features(kCacheRows * kCacheCols);
    std::vector<StorageT> target(kCacheRows);
    std::vector<StorageT> replacement(kCacheRows);
    for (uint64_t row = 0; row < kCacheRows; ++row) {
        features[row * kCacheCols] = static_cast<StorageT>(row);
        features[row * kCacheCols + 1] = static_cast<StorageT>(kCacheRows - row);
        target[row] = static_cast<StorageT>(row);
        replacement[row] = static_cast<StorageT>(kCacheRows - row);
    }

    SpearmanCacheProtocolFixture fixture;
    SpearmanCacheResult<ResultT> result;
    GafimeGpuMatrix matrix = nullptr;
    GafimePrecisionMatrixDesc desc = matrix_desc(
        profile,
        std::is_same_v<StorageT, float> ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64);
    desc.rows = kCacheRows;
    desc.cols = kCacheCols;
    desc.row_stride = kCacheCols;
    desc.bytes = kCacheRows * kCacheCols *
        (std::is_same_v<StorageT, float> ? sizeof(float) : sizeof(double));
    int failed = require_status(matrix_alloc(0, &desc, &matrix), "spearman_cache_matrix_alloc");
    if (!failed) {
        if constexpr (std::is_same_v<StorageT, float>) {
            failed = require_status(
                matrix_upload_f32(
                    matrix, features.data(), target.data(), kCacheRows, kCacheCols),
                "spearman_cache_f32_upload");
        } else {
            failed = require_status(
                matrix_upload_f64(
                    matrix, features.data(), target.data(), kCacheRows, kCacheCols),
                "spearman_cache_f64_upload");
        }
    }
    const auto protocol = fixture.precision(profile);
    auto execute = [&]() {
        if constexpr (std::is_same_v<ResultT, float>) {
            return require_status(
                execute_f32(matrix, &protocol, &result.table), "spearman_cache_f32_execute");
        } else {
            return require_status(
                execute_f64(matrix, &protocol, &result.table), "spearman_cache_f64_execute");
        }
    };
    if (!failed) {
        failed = execute();
    }
    if (!failed) {
        failed = require_true(
            result.table.row_count == kCacheCandidates &&
                result.values[0] > static_cast<ResultT>(0.99) &&
                result.values[1] < static_cast<ResultT>(-0.99),
            "spearman_cache_initial_values");
    }
    const ResultT initial_first = result.values[0];
    const ResultT initial_second = result.values[1];
    if (!failed) {
        failed = execute();
    }
    if (!failed) {
        failed = require_true(
            result.values[0] == initial_first && result.values[1] == initial_second,
            "spearman_cache_replay_values");
    }
    fixture.base.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
    if (!failed) {
        failed = execute();
    }
    fixture.base.flags &= ~GAFIME_LAUNCH_FLAG_GRAPH;
    if (!failed) {
        failed = require_true(
            (result.table.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0,
            "spearman_cache_graph_replay");
    }
    if (!failed) {
        if constexpr (std::is_same_v<StorageT, float>) {
            failed = require_status(
                matrix_update_target_f32(matrix, replacement.data(), kCacheRows),
                "spearman_cache_f32_target_replace");
        } else {
            failed = require_status(
                matrix_update_target_f64(matrix, replacement.data(), kCacheRows),
                "spearman_cache_f64_target_replace");
        }
    }
    if (!failed) {
        failed = execute();
    }
    if (!failed) {
        failed = require_true(
            result.values[0] < static_cast<ResultT>(-0.99) &&
                result.values[1] > static_cast<ResultT>(0.99),
            "spearman_cache_rebuilt_values");
    }
    matrix_free(matrix);
    return failed;
}

int run_spearman_target_rank_cache_lifecycle() {
    int failed = run_spearman_cache_profile<float, float>(GAFIME_PRECISION_FP32);
    if (!failed) {
        failed = run_spearman_cache_profile<float, double>(GAFIME_PRECISION_MIXED);
    }
    if (!failed) {
        failed = run_spearman_cache_profile<double, double>(GAFIME_PRECISION_FP64);
    }
    return failed;
}

}  // namespace

int main() {
    GafimeNumericRoute routes[3]{};
    uint32_t route_count = 0;
    int failed = require_status(
        gafime_gpu_numeric_routes_v2(
            0,
            GAFIME_PRECISION_ABI_VERSION,
            sizeof(GafimeNumericRoute),
            routes,
            3,
            &route_count),
        "numeric_routes");
    if (!failed) {
        failed = require_true(
            route_count == 3 && routes[0].route_id == GAFIME_NUMERIC_ROUTE_FP32 &&
                routes[0].storage_dtype == GAFIME_DTYPE_F32 &&
                routes[0].result_dtype == GAFIME_DTYPE_F32 &&
                routes[1].route_id == GAFIME_NUMERIC_ROUTE_MIXED &&
                routes[1].storage_dtype == GAFIME_DTYPE_F32 &&
                routes[1].reduction_dtype == GAFIME_DTYPE_F64 &&
                routes[1].result_dtype == GAFIME_DTYPE_F64 &&
                routes[2].route_id == GAFIME_NUMERIC_ROUTE_FP64 &&
                routes[2].storage_dtype == GAFIME_DTYPE_F64 &&
                routes[2].pointwise_dtype == GAFIME_DTYPE_F64 &&
                routes[2].result_dtype == GAFIME_DTYPE_F64,
            "numeric_route_matrix");
    }

    constexpr double epsilon = 0x1p-30;
    const double features_f64[] = {
        1.0 + 0.0 * epsilon, 3.0,
        1.0 + 1.0 * epsilon, 2.0,
        1.0 + 2.0 * epsilon, 1.0,
        1.0 + 3.0 * epsilon, 0.0,
    };
    const double target_f64[] = {0.0, 1.0, 2.0, 3.0};
    float features_f32[kRows * kCols]{};
    float target_f32[kRows]{};
    for (uint64_t index = 0; index < kRows * kCols; ++index) {
        features_f32[index] = static_cast<float>(features_f64[index]);
    }
    for (uint64_t index = 0; index < kRows; ++index) {
        target_f32[index] = static_cast<float>(target_f64[index]);
    }

    ProtocolFixture fixture;
    ResultF32 fp32_result;
    ResultF64 mixed_result;
    ResultF64 fp64_result;
    uint64_t fp32_peak = 0;
    uint64_t mixed_peak = 0;
    uint64_t fp64_peak = 0;
    if (!failed) {
        failed = run_fp32_and_mixed(
            GAFIME_PRECISION_FP32, features_f32, target_f32, &fixture,
            &fp32_result, &mixed_result, &fp32_peak);
    }
    if (!failed) {
        failed = run_fp32_and_mixed(
            GAFIME_PRECISION_MIXED, features_f32, target_f32, &fixture,
            &fp32_result, &mixed_result, &mixed_peak);
    }
    if (!failed) {
        failed = run_fp64(features_f64, target_f64, &fixture, &fp64_result, &fp64_peak);
    }
    if (!failed) {
        failed = require_true(
            std::fabs(fp32_result.values[0]) < 0.1f &&
            std::fabs(mixed_result.values[0]) < 0.1 &&
            std::fabs(fp64_result.values[0]) > 0.99,
            "profile_storage_separation");
    }
    if (!failed) {
        failed = require_true(
            fp32_peak < mixed_peak && mixed_peak < fp64_peak,
            "profile_typed_memory_peak_separation");
    }
    if (!failed) {
        // A fresh typed 4x2 handle has no optional rank cache, ranking
        // scratch or legacy moments. The first unranked call reserves
        // exactly one set of descriptors and one result table.
        constexpr auto peak = [](uint64_t storage, uint64_t result) {
            return kRows * (kCols + 1) * storage
                + (kCols + kCandidateCount * kMetricCount) * result
                + (kCandidateCount + kMetricCount) * sizeof(uint32_t);
        };
        failed = require_true(
            fp32_peak == peak(sizeof(float), sizeof(float)) &&
            mixed_peak == peak(sizeof(float), sizeof(double)) &&
            fp64_peak == peak(sizeof(double), sizeof(double)),
            "profile_storage_and_execution_peak");
    }
    if (!failed) failed = run_centering_rounding(true);
    if (!failed) failed = run_centering_rounding(false);
    if (!failed) failed = run_spearman_target_rank_cache_lifecycle();
    if (!failed) {
        failed = run_fixed_mi_overflow<float, float>(GAFIME_PRECISION_FP32);
    }
    if (!failed) {
        failed = run_fixed_mi_overflow<float, double>(GAFIME_PRECISION_MIXED);
    }
    if (!failed) {
        failed = run_fixed_mi_overflow<double, double>(GAFIME_PRECISION_FP64);
    }
    if (!failed) failed = run_constant_mi<float, float>(GAFIME_PRECISION_FP32);
    if (!failed) failed = run_constant_mi<float, double>(GAFIME_PRECISION_MIXED);
    if (!failed) failed = run_constant_mi<double, double>(GAFIME_PRECISION_FP64);
    return failed;
}
