// NVCC-owned host-only test of the actual launcher helpers; no CUDA calls.
#include "../../src/cuda/precision_launcher.cu"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

// These checks must execute in Release/RelWithDebInfo builds too.
#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "%s:%d: %s failed\\n", __FILE__, __LINE__, #condition); \
    std::exit(1); \
} } while (false)

// The observed scorer can run under a pending schedule. Both calls
// capture score kernels only, so target_copy alone cannot separate them.
static void check_observed_rank_marker(bool legacy) {
    constexpr uint32_t rows = 512;
    uint32_t combos[]{0, 1}, metric = GAFIME_METRIC_SPEARMAN;
    GafimeArityChunk chunk{};
    chunk.arity = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.descriptor_count = chunk.combo_count = 2;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_CUDA;
    base.flags = GAFIME_LAUNCH_FLAG_GRAPH | GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
    base.n_samples = rows;
    base.n_features = 2;
    base.family_count = base.max_arity = base.chunk_count = 1;
    base.combo_indices = {combos, 2};
    base.metric_ids = {&metric, 1};
    base.chunks = &chunk;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 7;
    GafimePrecisionLaunchProtocol protocol{};
    protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
    protocol.profile = legacy ? GAFIME_PRECISION_FP32 : GAFIME_PRECISION_MIXED;
    protocol.base = &base;

    // Record the actual dispatch argument. Correct cached and direct
    // kernels have the same scores, which cannot detect a stale capture.
    struct Submission {
        const uint64_t* ranks;
        unsigned calls;
    } seen{};
    gafime_cuda_v1::CudaPrecisionKernelSet kernels{};
    kernels.result_bytes = sizeof(double);
    kernels.spearman = [](const void*, const void*, const void*, const uint64_t* ranks,
                          const uint32_t*, uint64_t, uint32_t, uint64_t, uint64_t,
                          uint32_t, uint32_t, void* output,
                          const gafime_cuda_v1::CudaKernelLaunchPolicy&, cudaStream_t) {
        auto& record = *static_cast<Submission*>(output);
        record.ranks = ranks;
        ++record.calls;
        return cudaSuccess;
    };
    if (legacy) {
        kernels.legacy_spearman = kernels.spearman;
        kernels.spearman = nullptr;
        kernels.result_bytes = sizeof(float);
    }
    PrecisionCudaMatrix matrix{};
    matrix.profile = legacy ? GAFIME_PRECISION_FP32 : GAFIME_PRECISION_MIXED;
    matrix.legacy_abi10 = legacy;
    matrix.kernels = &kernels;
    matrix.rows = rows;
    matrix.cols = 2;
    matrix.features_are_finite = matrix.target_is_finite = true;
    uint64_t ranks[rows]{};
    matrix.spearman_target_ranks_twice = ranks;
    matrix.spearman_target_ranks_ready = true;
    matrix.combo_indices = combos;
    matrix.metric_ids = &metric;
    matrix.metric_values = &seen;
    matrix.descriptor_profile = protocol.profile;
    matrix.descriptor_generation = 7;
    matrix.descriptor_combo_len = 2;
    matrix.descriptor_metric_id_len = 1;
    refresh_covariance_layout(&matrix, &base);

    for (uint32_t marker : {0u, 1u, 0u}) {
        base.permutations.permutation_count = marker;
        CHECK(validate_precision_protocol(&protocol, &matrix) == GAFIME_STATUS_OK);
        CHECK(descriptors_resident(&matrix, &protocol));
        CHECK(graph_requested(&base));
        CHECK(!graph_shape_matches(&matrix, &protocol, 2, false));
        seen = {};
        CHECK(launch_precision_score_kernels(&matrix, &base, nullptr) == GAFIME_STATUS_OK);
        CHECK(seen.calls == 1 && seen.ranks == (marker == 0 ? ranks : nullptr));
        CHECK(store_graph_shape(&matrix, &protocol, 2, false) == GAFIME_STATUS_OK);
        // Opaque identity only. No runtime graph exists in this host test.
        matrix.graph_exec = reinterpret_cast<cudaGraphExec_t>(&matrix);
        matrix.graph_valid = true;
        CHECK(graph_shape_matches(&matrix, &protocol, 2, false));
    }
}

// A correct +0 alone cannot distinguish the two kernels. Observe the
// launcher directly, for both score-only and target-copy graph identities.
static void check_constant_mi_dispatch(bool legacy) {
    constexpr uint32_t rows = 1031;
    uint32_t combo = 0, metric = GAFIME_METRIC_MUTUAL_INFO;
    GafimeArityChunk chunk{};
    chunk.arity = chunk.descriptor_count = chunk.combo_count = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    GafimeLaunchProtocol base{};
    base.flags = GAFIME_LAUNCH_FLAG_GRAPH | GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
    base.n_samples = rows;
    base.n_features = base.family_count = base.max_arity = base.chunk_count = 1;
    base.combo_indices = {&combo, 1};
    base.metric_ids = {&metric, 1};
    base.chunks = &chunk;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 5;
    GafimePrecisionLaunchProtocol protocol{};
    protocol.profile = legacy ? GAFIME_PRECISION_FP32 : GAFIME_PRECISION_MIXED;
    protocol.base = &base;
    using Policy = gafime_cuda_v1::CudaKernelLaunchPolicy;
    unsigned calls[2]{};
    gafime_cuda_v1::CudaPrecisionKernelSet kernels{};
    kernels.result_bytes = legacy ? sizeof(float) : sizeof(double);
    kernels.mutual_info = [](const void*, const void*, const void*, const uint32_t*,
                             uint64_t, uint32_t, uint64_t, uint64_t, uint32_t, uint32_t,
                             uint32_t, void* out, const Policy&, cudaStream_t) {
        ++static_cast<unsigned*>(out)[0];
        return cudaSuccess;
    };
    kernels.fill_constant_mi = [](uint64_t, uint32_t, uint32_t, void* out,
                                  const Policy&, cudaStream_t) {
        ++static_cast<unsigned*>(out)[1];
        return cudaSuccess;
    };
    PrecisionCudaMatrix matrix{};
    matrix.profile = legacy ? GAFIME_PRECISION_FP32 : GAFIME_PRECISION_MIXED;
    matrix.legacy_abi10 = legacy;
    matrix.rows = rows;
    matrix.cols = 1;
    matrix.kernels = &kernels;
    matrix.combo_indices = &combo;
    matrix.metric_ids = &metric;
    matrix.metric_values = calls;
    matrix.descriptor_generation = 5;
    matrix.spearman_target_ranks_ready = true;
    float input[rows]{}, draw[rows]{};
    matrix.permutation_target_host = draw;
    input[rows - 2] = -0.0f;
    const auto submit = [&](bool constant, bool finite, float next) {
        const auto& saved = stage_precision_target(&matrix, input);
        CHECK(!matrix.content_valid && !matrix.constant_mi_target && !matrix.graph_valid);
        CHECK(!matrix.spearman_target_ranks_ready && matrix.descriptor_generation == 0);
        input[rows - 2] = next;  // Must not change what was staged.
        publish_precision_target(&matrix, saved);
        CHECK(matrix.target_is_finite == finite && matrix.constant_mi_target == constant);
        refresh_covariance_layout(&matrix, &base);
        for (bool copy : {false, true}) {
            base.permutations.permutation_count = copy ? 1 : 0;
            if (copy) begin_precision_target_mutation(&matrix);
            calls[0] = calls[1] = 0;
            CHECK(launch_precision_score_kernels(&matrix, &base, nullptr) == GAFIME_STATUS_OK);
            CHECK(calls[0] == unsigned(!constant) && calls[1] == unsigned(constant));
            CHECK(store_graph_shape(&matrix, &protocol, 1, copy) == GAFIME_STATUS_OK);
            matrix.graph_exec = reinterpret_cast<cudaGraphExec_t>(&matrix);
            matrix.graph_valid = true;
            CHECK(graph_shape_matches(&matrix, &protocol, 1, copy));
            matrix.constant_mi_target = !constant;
            CHECK(!graph_shape_matches(&matrix, &protocol, 1, copy));
            matrix.constant_mi_target = constant;
            matrix.graph_exec = nullptr;  // Never send our sentinel to CUDA.
        }
    };
    submit(!legacy, true, std::numeric_limits<float>::denorm_min());
    submit(false, true, std::numeric_limits<float>::infinity());
    submit(false, false, 0.0f);
}

static void check_offset_layout() {
    constexpr unsigned rows = 65;
    uint64_t order[rows];
    float target[rows];
    PrecisionCudaMatrix matrix{};
    matrix.rows = rows;
    matrix.permutation_target_host = target;
    matrix.target_host_f32.resize(rows, 1);
    matrix.target_host_f32[63] = std::numeric_limits<float>::infinity();
    matrix.target_host_f32[64] = std::ldexp(1.0f, 100);
    matrix.target_abs_exponent = 100;
    matrix.target_is_finite = false;
    matrix.feature_abs_exponents = {0, 0};
    uint32_t combos[]{0, 0, 1}, metric = GAFIME_METRIC_PEARSON;
    GafimeArityChunk chunks[2]{};
    chunks[0].arity = 1;
    chunks[1].arity = 2;
    chunks[0].combo_count = chunks[1].combo_count = 1;
    chunks[1].descriptor_offset = 1;
    GafimeLaunchProtocol base{};
    base.combo_indices = {combos, 3};
    base.metric_ids = {&metric, 1};
    base.chunks = chunks;
    base.chunk_count = 2;
    base.permutations.permutation_count = 1;
    const OffsetScratch generated(rows, &base);
    CHECK(generated.seen.empty() && generated.modes.empty());
    base.permutations.target_offsets = {order, rows};
    metric = GAFIME_METRIC_MUTUAL_INFO;
    const OffsetScratch histogram(rows, &base);
    CHECK(histogram.seen.empty() && histogram.modes.empty());
    metric = GAFIME_METRIC_PEARSON;
    OffsetScratch scratch(rows, &base);
    CHECK(scratch.seen.size() == 2 && scratch.modes.size() == 2);
    refresh_covariance_layout(&matrix, &base);
    CHECK(matrix.covariance_modes == std::vector<uint8_t>({1, 1}));
    const auto* original = matrix.covariance_modes.data();
    for (uint64_t i = 0; i < rows; ++i) order[i] = i;
    const auto gather = [&] { return fill_permutation_target<float>(&matrix, &base, 0, scratch); };
    CHECK(gather() == GAFIME_STATUS_OK && !scratch.repeated);
    order[63] = order[64] = 0;
    CHECK(gather() == GAFIME_STATUS_OK && scratch.repeated);
    {
        ScopedGatherLayout layout(&matrix, &base, scratch, target);
        CHECK(matrix.target_is_finite);
        CHECK(matrix.covariance_modes == std::vector<uint8_t>({0, 0}));
    }
    CHECK(!matrix.target_is_finite && matrix.covariance_modes.data() == original);
    CHECK(matrix.covariance_modes == std::vector<uint8_t>({1, 1}));
    order[64] = UINT64_MAX;
    CHECK(gather() == GAFIME_STATUS_INVALID_ARGUMENT);  // After a duplicate.
    order[63] = order[64] = 64;
    CHECK(gather() == GAFIME_STATUS_OK && scratch.repeated);
    std::swap(order[0], order[64]);
    order[63] = 63;
    CHECK(gather() == GAFIME_STATUS_OK && !scratch.repeated);
}

int main() {
    check_observed_rank_marker(false);
    check_observed_rank_marker(true);
    check_constant_mi_dispatch(false);
    check_constant_mi_dispatch(true);
    check_offset_layout();
    PrecisionCudaMatrix matrix{};
    matrix.rows = 4;
    matrix.cols = 2;
    matrix.feature_abs_exponents = {0, 120};
    matrix.target_abs_exponent = 0;
    uint32_t combos[] = {0, 1, 1, 1};
    uint32_t metric = GAFIME_METRIC_PEARSON;
    GafimeArityChunk chunks[2]{};
    chunks[0].arity = chunks[1].arity = 1;
    chunks[0].family = chunks[1].family = GAFIME_FAMILY_CONTINUOUS;
    chunks[0].combo_count = 4;
    GafimeLaunchProtocol base{};
    base.combo_indices = {combos, 4};
    base.metric_ids = {&metric, 1};
    base.chunks = chunks;
    base.chunk_count = 1;
    base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL | GAFIME_LAUNCH_FLAG_GRAPH;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 123;
    GafimePrecisionLaunchProtocol protocol{};
    protocol.profile = GAFIME_PRECISION_FP32;
    protocol.base = &base;
    matrix.descriptor_profile = protocol.profile;
    matrix.descriptor_generation = 123;
    matrix.descriptor_combo_len = 4;
    matrix.descriptor_metric_id_len = 1;
    CHECK(descriptors_resident(&matrix, &protocol));
    refresh_covariance_layout(&matrix, &base);
    CHECK(matrix.covariance_modes.size() == 1);
    const auto* same_storage = matrix.covariance_modes.data();
    refresh_covariance_layout(&matrix, &base);
    CHECK(matrix.covariance_modes.data() == same_storage);

    base.chunk_count = 2;
    chunks[0].combo_count = 1;
    chunks[1].descriptor_offset = 1;
    chunks[1].combo_count = 3;
    CHECK(descriptors_resident(&matrix, &protocol));
    CHECK(!covariance_layout_matches(&matrix, &base));
    // Fail closed even if an internal caller bypasses acquisition/refresh.
    CHECK(!graph_shape_matches(&matrix, &protocol, 4, false));
    CHECK(store_graph_shape(&matrix, &protocol, 4, false) == GAFIME_STATUS_DEVICE_ERROR);
    CHECK(launch_precision_score_kernels(&matrix, &base, nullptr) == GAFIME_STATUS_DEVICE_ERROR);
    refresh_covariance_layout(&matrix, &base);
    CHECK(matrix.covariance_modes == covariance_modes_for_protocol(&matrix, &base));
    const auto first_partition = matrix.covariance_modes;
    CHECK(first_partition[0] != first_partition[1]);

    chunks[0].combo_count = 3;
    chunks[1].descriptor_offset = 3;
    chunks[1].combo_count = 1;
    CHECK(!covariance_layout_matches(&matrix, &base));
    refresh_covariance_layout(&matrix, &base);
    CHECK(matrix.covariance_modes == covariance_modes_for_protocol(&matrix, &base));
    CHECK(matrix.covariance_modes != first_partition);
    chunks[0].family = GAFIME_FAMILY_TIME_SERIES;
    CHECK(covariance_layout_matches(&matrix, &base));

    // Both scoring and permutation graph bookkeeping share this guarded sink.
    CHECK(store_graph_shape(&matrix, &protocol, 4, false) == GAFIME_STATUS_OK);
    CHECK(store_graph_shape(&matrix, &protocol, 4, true) == GAFIME_STATUS_OK);
    CHECK(matrix.graph_chunk_shapes.size() == 2);
    // Opaque identity sentinel. Never pass it to the runtime.
    matrix.graph_exec = reinterpret_cast<cudaGraphExec_t>(&matrix);
    matrix.graph_valid = true;
    CHECK(graph_shape_matches(&matrix, &protocol, 4, true));
    matrix.target_is_finite = true;
    CHECK(!graph_shape_matches(&matrix, &protocol, 4, true));
    matrix.target_is_finite = false;
    CHECK(graph_shape_matches(&matrix, &protocol, 4, true));
    CHECK(!graph_shape_matches(&matrix, &protocol, 4, false));
    GafimeShapeHint hint{};
    base.shape_hints = &hint;
    base.shape_hint_count = 1;
    hint.vendor_hint = 64;
    CHECK(!graph_shape_matches(&matrix, &protocol, 4, true));
    hint.vendor_hint = 96;
    CHECK(graph_shape_matches(&matrix, &protocol, 4, true));
    chunks[1].metric_mask = 1;
    CHECK(!graph_shape_matches(&matrix, &protocol, 4, true));
    chunks[1].metric_mask = 0;
    ++base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT];
    metric = GAFIME_METRIC_MUTUAL_INFO;
    CHECK(!graph_shape_matches(&matrix, &protocol, 4, true));
    matrix.graph_exec = nullptr;
    matrix.graph_valid = false;
    invalidate_precision_descriptors(&matrix);
    CHECK(matrix.covariance_chunks.empty() && matrix.covariance_modes.empty());
    CHECK(!descriptors_resident(&matrix, &protocol));
    // A restore can copy the saved target back while refreshing its statistics
    // still fails. Leave the matrix and its derived graph ineligible.
    gafime_cuda_v1::CudaPrecisionKernelSet kernels{};
    kernels.target_stats = [](const void*, uint64_t, void*,
                             const gafime_cuda_v1::CudaKernelLaunchPolicy&, cudaStream_t) {
        return cudaErrorInvalidValue;
    };
    matrix.kernels = &kernels;
    matrix.content_valid = true;
    matrix.graph_valid = true;
    matrix.spearman_target_ranks_ready = true;
    begin_precision_target_mutation(&matrix);
    CHECK(finish_permutation_target_restore(&matrix) == GAFIME_STATUS_DEVICE_ERROR);
    CHECK(!matrix.content_valid && !matrix.graph_valid && !matrix.spearman_target_ranks_ready);
    std::puts("CUDA host descriptor-state controls passed (no CUDA calls)");
}
