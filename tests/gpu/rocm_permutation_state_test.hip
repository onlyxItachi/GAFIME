// Drive the real ABI 1.1 entry and permutation loop. All matrix operations
// use this test's dispatch table. No physical device is needed.
#include "../../src/rocm/launcher.hip"
#include "../../src/common/precision_abi_smoke_adapter.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #condition); \
    std::exit(1); \
} } while (false)

namespace {

constexpr int ok = GAFIME_STATUS_OK;
constexpr int score_error = GAFIME_STATUS_OUT_OF_MEMORY;
constexpr int restore_error = GAFIME_STATUS_DEVICE_ERROR;

constexpr bool outcome(int score, int restore, int expected, bool valid) {
    bool content = true;
    return precision_finish_permutation(score, restore, content) == expected && content == valid;
}

static_assert(outcome(ok, ok, ok, true));
static_assert(outcome(score_error, ok, score_error, true));
static_assert(outcome(ok, restore_error, restore_error, false));
static_assert(outcome(score_error, restore_error, score_error, false));

struct Probe : PrecisionHipMatrix {
    int score_status;
    int restore_status;
    unsigned updates;
    unsigned scores;
    unsigned reject_draw;
    bool partial_update;
};

int upload(PrecisionHipMatrix* m, const void*, const void* values, uint64_t rows, uint32_t cols) {
    CHECK(rows == 2 && cols == 1);
    const auto* y = static_cast<const float*>(values);
    m->target_host_f32.assign(y, y + rows);
    m->content_valid = true;
    return ok;
}

int update(PrecisionHipMatrix* m, const void* values, uint64_t rows) {
    auto& p = *static_cast<Probe*>(m);
    if (require_valid_matrix_content(m) != ok) return GAFIME_STATUS_INVALID_ARGUMENT;
    CHECK(rows == 2);
    const auto* y = static_cast<const float*>(values);
    ++p.updates;
    if (y[0] == 7 && y[1] == 2) {
        if (p.updates == p.reject_draw) {
            if (p.partial_update) m->content_valid = false;
            return score_error;
        }
    } else {
        CHECK(y[0] == 2 && y[1] == 7);
        // Simulate a device-selection failure before any content change.
        if (p.restore_status != ok) return p.restore_status;
    }
    m->target_host_f32.assign(y, y + rows);
    return ok;
}

int score(PrecisionHipMatrix* m, const GafimeLaunchProtocol*, PrecisionResultSink* sink) {
    auto& p = *static_cast<Probe*>(m);
    CHECK(++p.scores == 1 && p.updates == 1);
    CHECK(m->target_host_f32[0] == 7 && m->target_host_f32[1] == 2);
    if (p.score_status != ok) return p.score_status;
    *sink->row_count = 1;
    *static_cast<float*>(sink->metric_values) = -0.5f;
    return ok;
}

}  // namespace

int main() {
    using namespace gafime_precision_smoke;
    PrecisionDispatchTable dispatch{};
    dispatch.profile = GAFIME_PRECISION_FP32;
    dispatch.storage_dtype = dispatch.result_dtype = GAFIME_DTYPE_F32;
    dispatch.storage_bytes = dispatch.accumulator_bytes = dispatch.result_bytes = sizeof(float);
    dispatch.upload = upload;
    dispatch.update_target = update;
    dispatch.execute = score;
    Probe p{};
    p.magic = kPrecisionHipMatrixMagic;
    p.dispatch = &dispatch;
    p.profile = dispatch.profile;
    p.rows = 2;
    p.cols = 1;
    PrecisionHipMatrix* matrix = &p;
    const float x[]{0, 1}, y[]{2, 7};
    const auto features = const_view(GAFIME_DTYPE_F32, x, 2);
    const auto target = const_view(GAFIME_DTYPE_F32, y, 2);
    const auto route = route_for_profile(p.profile);
    const auto reload = [&] {
        CHECK(gafime_gpu_matrix_upload_v2(matrix, &route, &features, &target, 2, 1) == ok);
        CHECK(require_valid_matrix_content(matrix) == ok);
    };

    const uint32_t column = 0, metric = GAFIME_METRIC_PEARSON;
    const uint64_t offsets[]{1, 0}, candidate = 0;
    GafimeArityChunk chunk{};
    chunk.arity = chunk.combo_count = chunk.descriptor_count = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_ROCM;
    base.n_samples = 2;
    base.n_features = base.max_arity = base.family_count = base.chunk_count = 1;
    base.chunks = &chunk;
    base.combo_indices = {&column, 1};
    base.metric_ids = {&metric, 1};
    base.permutations.permutation_count = 1;
    base.permutations.target_offsets = {offsets, 2};
    GafimePrecisionLaunchProtocol typed{};
    typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
    typed.profile = p.profile;
    typed.base = &base;
    const float observed = 0.5f;
    float value = -1;
    GafimePermutationSignificanceTable out{};
    out.abi_version = GAFIME_ABI_VERSION;
    out.metric_count = out.row_count = 1;
    out.candidate_ids = &candidate;
    out.observed_metric_values = &observed;
    out.p_values = &value;
    const auto call = [&] { return permutation_pvalues_f32(matrix, &typed, &out); };
    const auto check_invalid = [&] {
        CHECK(require_valid_matrix_content(matrix) == GAFIME_STATUS_INVALID_ARGUMENT);
        const auto before = p.updates;
        auto valid = base;
        valid.permutations.permutation_count = 1;
        valid.permutations.target_offsets = {offsets, 2};
        auto check_protocol = typed;
        check_protocol.base = &valid;
        uint64_t peak = 123;
        CHECK(permutation_memory_peak(matrix, &check_protocol, 1, &peak) ==
              GAFIME_STATUS_INVALID_ARGUMENT);
        CHECK(peak == 0);
        CHECK(gafime_gpu_matrix_update_target_v2(matrix, &route, &target, 2) ==
              GAFIME_STATUS_INVALID_ARGUMENT);
        CHECK(permutation_pvalues_f32(matrix, &check_protocol, &out) ==
              GAFIME_STATUS_INVALID_ARGUMENT);
        CHECK(p.updates == before && value == -1);
    };
    const auto run = [&](int scoring, int restoring, int expected) {
        p.updates = p.scores = 0;
        p.score_status = scoring;
        p.restore_status = restoring;
        value = -1;
        CHECK(call() == expected && p.updates == 2 && p.scores == 1);
        CHECK(value == (expected == ok ? 1.0f : -1.0f));
        if (restoring == ok) {
            CHECK(require_valid_matrix_content(matrix) == ok);
            CHECK(p.target_host_f32[0] == 2 && p.target_host_f32[1] == 7);
        } else {
            check_invalid();
            CHECK(p.updates == 2 && p.scores == 1 && value == -1);
        }
    };
    reload();
    uint64_t peak = 0;
    CHECK(permutation_memory_peak(matrix, &typed, 1, &peak) == ok && peak != 0);
    run(score_error, ok, score_error);
    run(ok, restore_error, restore_error);
    reload();
    run(score_error, restore_error, score_error);
    reload();
    run(ok, ok, ok);

    // No draw installed. A needless restore could invalidate a healthy
    // matrix if the device is temporarily unavailable.
    constexpr uint64_t invalid[]{1, 2};
    base.permutations.target_offsets = {invalid, 2};
    p.restore_status = restore_error;
    p.updates = p.scores = 0;
    value = -1;
    CHECK(call() == GAFIME_STATUS_INVALID_ARGUMENT);
    CHECK(p.updates == 0 && p.scores == 0 && value == -1);
    CHECK(require_valid_matrix_content(matrix) == ok);
    base.permutations.target_offsets = {offsets, 2};
    p.reject_draw = 1;
    for (bool partial : {false, true}) {
        p.updates = 0;
        p.partial_update = partial;
        CHECK(call() == score_error && p.updates == 1 && p.scores == 0 && value == -1);
        CHECK(p.content_valid == !partial);
        if (partial) check_invalid();
        CHECK(p.target_host_f32[0] == 2 && p.target_host_f32[1] == 7);
    }
    reload();
    // A later rejected update must still restore the first installed draw.
    constexpr uint64_t two_draws[]{1, 0, 1, 0};
    base.permutations.permutation_count = 2;
    base.permutations.target_offsets = {two_draws, 4};
    p.reject_draw = 2;
    p.partial_update = false;
    for (int restoring : {ok, restore_error}) {
        p.updates = p.scores = 0;
        p.restore_status = restoring;
        CHECK(call() == score_error && p.updates == 3 && p.scores == 1 && value == -1);
        CHECK(p.content_valid == (restoring == ok));
        if (restoring == ok) CHECK(p.target_host_f32[0] == 2 && p.target_host_f32[1] == 7);
        else check_invalid();
    }
    reload();
    // A partial second copy already invalidated the target. Even a healthy
    // device cannot restore it through a target-only update. Keep the first
    // error and require a complete upload before reuse.
    p.partial_update = true;
    p.restore_status = ok;
    p.updates = p.scores = 0;
    CHECK(call() == score_error && p.updates == 2 && p.scores == 1 && value == -1);
    check_invalid();
    reload();
    p.partial_update = false;
    // Native implicit seed 4 swaps these two rows on both draws. Restarting
    // from the first draw instead of the original would deliver [2, 7] on
    // the second update, so the injected [7, 2] rejection would never fire.
    base.permutations.target_offsets = {};
    base.permutations.seed = 4;
    p.updates = p.scores = 0;
    CHECK(call() == score_error && p.updates == 3 && p.scores == 1 && value == -1);
    CHECK(require_valid_matrix_content(matrix) == ok);
    CHECK(p.target_host_f32[0] == 2 && p.target_host_f32[1] == 7);
    p.reject_draw = 0;
    constexpr uint64_t bad_tail[]{1, 0, 1, 2};
    base.permutations.target_offsets = {bad_tail, 4};
    run(ok, ok, GAFIME_STATUS_INVALID_ARGUMENT);
    run(ok, restore_error, GAFIME_STATUS_INVALID_ARGUMENT);
    reload();
    base.permutations.permutation_count = 1;
    base.permutations.target_offsets = {offsets, 2};
    run(ok, ok, ok);
    std::puts("ROCm host permutation restoration controls passed");
}
