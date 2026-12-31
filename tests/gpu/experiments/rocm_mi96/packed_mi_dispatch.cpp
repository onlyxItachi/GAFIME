// Standalone resident ABI probe. The companion GDB trace distinguishes capture from replay.
#include "precision_abi_smoke_adapter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace gafime_precision_smoke;
using Hint = std::optional<uint32_t>;  // nullopt omits the entire hint array
constexpr uint32_t n = 8 * 16385, cols = 4;
constexpr uint32_t metrics[]{GAFIME_METRIC_MUTUAL_INFO, GAFIME_METRIC_MUTUAL_INFO};
constexpr uint32_t indices[]{0, 3, 0, 1, 0, 1, 2};  // A, D, AB, ABC
constexpr uint32_t pad = UINT32_MAX;
constexpr uint32_t padded[]{0, pad, pad, 3, pad, pad, 0, 1, pad, 0, 1, 2};

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void check(int rc, const char* what) {
    if (rc != GAFIME_STATUS_OK) std::fprintf(stderr, "status %d\n", rc);
    require(rc == GAFIME_STATUS_OK, what);
}

template<class T, bool legacy = false>
struct Owner {
    static constexpr bool mixed = std::is_same_v<T, double>;
    using Scores = std::array<T, 8>;
    GafimeGpuMatrix matrix{};
    GafimeArityChunk chunks[3]{};
    GafimeShapeHint hint{};
    GafimeLaunchProtocol base{};
    GafimePrecisionLaunchProtocol typed{};

    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() { if (matrix) release(); }

    int release() {
        int rc = GAFIME_STATUS_OK;
        if constexpr (legacy) gafime_gpu_matrix_free(matrix);
        else rc = matrix_free(matrix);
        matrix = nullptr;
        return rc;
    }

    void open(const float* x, const float* target) {
        std::conditional_t<legacy, GafimeMatrixDesc, GafimePrecisionMatrixDesc> desc{};
        desc.abi_version = legacy ? GAFIME_ABI_VERSION : GAFIME_PRECISION_ABI_VERSION;
        desc.dtype = GAFIME_DTYPE_F32;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = n;
        desc.cols = desc.row_stride = cols;
        desc.bytes = n * cols * sizeof(float);
        if constexpr (legacy) {
            check(gafime_gpu_matrix_alloc(0, &desc, &matrix), "legacy alloc");
            check(gafime_gpu_matrix_upload(matrix, x, target, n, cols), "legacy upload");
        } else {
            typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
            typed.profile = desc.profile = mixed ? GAFIME_PRECISION_MIXED : GAFIME_PRECISION_FP32;
            typed.base = &base;
            check(matrix_alloc(0, &desc, &matrix), "typed alloc");
            check(matrix_upload_f32(matrix, x, target, n, cols), "typed upload");
        }
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = GAFIME_BACKEND_ROCM;
        base.max_arity = base.chunk_count = 3;
        base.family_count = 1;
        base.n_samples = n;
        base.n_features = cols;
        base.chunks = chunks;
        base.combo_indices = {indices, 7};
        base.metric_ids = {metrics, 2};
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 93;
        for (uint32_t i = 0; i < 3; ++i) {
            auto& c = chunks[i];
            c.arity = i + 1;
            c.family = GAFIME_FAMILY_CONTINUOUS;
            c.local_chunk_id = i;
            c.combo_count = c.descriptor_count = i == 0 ? 2 : 1;
            c.combo_row_offset = i == 0 ? 0 : i + 1;
            c.descriptor_offset = 2 * i;
        }
    }

    Scores score(const char* label, bool graph, uint32_t match, Hint raw) {
        // An engaged zero is a present hint. Poison the unused backing slot for null.
        hint.vendor_hint = raw.value_or(64u);
        base.shape_hint_count = raw.has_value() ? 1u : 0u;
        base.shape_hints = raw.has_value() ? &hint : nullptr;
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL | GAFIME_LAUNCH_FLAG_MI_APPROX |
            (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
        Scores scores;
        scores.fill(-99);
        uint32_t combo[12], ranks[4], families[4], flags[4];
        uint64_t ids[4];
        std::fill_n(combo, 12, 99u);
        for (uint32_t i = 0; i < 4; ++i) ids[i] = ranks[i] = families[i] = flags[i] = 99;
        std::conditional_t<mixed, GafimeResultTableF64, GafimeResultTable> out{};
        out.abi_version = mixed ? GAFIME_PRECISION_ABI_VERSION : GAFIME_ABI_VERSION;
        out.max_arity = 3;
        out.metric_count = 2;
        out.capacity = 4;
        out.combo_indices = combo;
        out.ranks = ranks;
        out.families = families;
        out.row_flags = flags;
        out.candidate_ids = ids;
        out.metric_values = scores.data();
        if constexpr (legacy) check(gafime_gpu_execute(matrix, &base, &out), "legacy score");
        else if constexpr (mixed) check(execute_f64(matrix, &typed, &out), "mixed score");
        else check(execute_f32(matrix, &typed, &out), "fp32 score");
        require(out.row_count == 4 && out.flags == (graph ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u),
                "rows or graph flag");
        require(std::equal(combo, combo + 12, padded), "combo rows");
        const double unit = 1 / (n * std::log(2.0));
        for (uint32_t i = 0; i < 4; ++i) {
            require(ids[i] == i && ranks[i] == i && families[i] == GAFIME_FAMILY_CONTINUOUS &&
                    flags[i] == 0, "metadata");
            const double want = i == match ? 1 - unit / 2 :
                i == 1 && raw.value_or(96u) != 64u && match != 3 ? 0.5 - unit : 0;
            require(scores[2*i] == scores[2*i+1] &&
                    std::abs(scores[2*i] - want) <= (mixed ? 2e-13 : 2e-6), "MI oracle");
        }
        std::printf("%s", label);
        using Word = std::conditional_t<mixed, uint64_t, uint32_t>;
        for (T value : scores) std::printf(" %016" PRIx64, uint64_t(std::bit_cast<Word>(value)));
        std::puts("");
        return scores;
    }

    static void same(const Scores& a, const Scores& b) {
        require(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0, "score bits");
    }
    Scores trio(const char* name, Hint raw, uint32_t match) {
        std::printf("CASE %s\n", name);
        const auto eager = score("EAGER", false, match, raw);
        same(eager, score("CAPTURE", true, match, raw));
        same(eager, score("REPLAY", true, match, raw));
        return eager;
    }
};
}  // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    GafimeGpuDeviceInfo d{};
    GafimeGpuGraphCapability g{};
    check(gafime_gpu_device_info(0, &d), "device");
    check(gafime_gpu_graph_capability(0, &g), "graphs");
    require(d.backend_kind == GAFIME_BACKEND_ROCM && d.reserved[1] == 1150 && d.warp_size == 32 &&
        (d.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) &&
        g.backend_kind == GAFIME_BACKEND_ROCM && g.graph_mode == GAFIME_GRAPH_STREAM_CAPTURE,
        "requires gfx1150 wave32, descriptor generation and stream capture");
    std::printf("DEVICE gfx%" PRIu64 " wave=%u driver=%u runtime=%u\n",
                d.reserved[1], d.warp_size, d.driver_version, d.runtime_version);
    std::vector<float> x(n * cols), a(n), ab(n), abc(n);
    // Balanced independent signs. Both matching joint cells reach 65,540.
    // D reveals A when B is negative at 96 bins. At 64 bins it encodes B alone.
    for (uint32_t i = 0; i < n; ++i) {
        float* row = x.data() + i * cols;
        for (unsigned j = 0; j < 3; ++j) row[j] = i & (1u << j) ? 1.f : -1.f;
        row[3] = row[1] > 0 ? 1.f : row[0] > 0 ? 1.f / 80 : 0.f;
        a[i] = row[0];
        ab[i] = row[0] * row[1];
        abc[i] = ab[i] * row[2];
    }
    Owner<double> m;
    m.open(x.data(), a.data());
    const auto initial = m.trio("mixed.A96", 96, 0);
    // Overwrite resident scores without changing the graph or its descriptors.
    // A no-op launch would leave D at zero instead of restoring its MI96 bits.
    const auto recover = [&](const char* label, Hint raw) {
        const auto overwrite = m.score("OVERWRITE", false, 0, 64);
        require(overwrite[2] == 0 && initial[2] > 0, "missing bin contrast");
        m.same(initial, m.score(label, true, 0, raw));
    };
    recover("RECOVER", 96);
    const auto dense = m.trio("mixed.A64", 64, 0);
    m.same(initial, m.trio("mixed.A96_again", 96, 0));
    check(matrix_update_target_f32(m.matrix, ab.data(), n), "target AB");
    m.trio("mixed.AB96", 96, 2);
    check(matrix_update_target_f32(m.matrix, abc.data(), n), "target ABC");
    m.trio("mixed.ABC96", 96, 3);
    check(matrix_update_target_f32(m.matrix, a.data(), n), "restore A");
    m.same(initial, m.trio("mixed.restore96", 96, 0));
    // Replay the explicit MI96 graph under all three equivalent requests.
    recover("RECOVER_NULL", std::nullopt);
    recover("RECOVER_ZERO", 0);
    recover("RECOVER_95", 95);
    // Force fresh captures with the alternate spellings, then replay as explicit 96.
    m.same(dense, m.trio("mixed.before_null64", 64, 0));
    m.same(initial, m.trio("mixed.null", std::nullopt, 0));
    recover("RECOVER", 96);
    m.same(dense, m.trio("mixed.before_zero64", 64, 0));
    m.same(initial, m.trio("mixed.zero", 0, 0));
    recover("RECOVER", 96);
    m.same(dense, m.trio("mixed.before_unknown64", 64, 0));
    m.same(initial, m.trio("mixed.unknown95", 95, 0));
    recover("RECOVER", 96);
    check(m.release(), "mixed free");
    Owner<float> fp32;
    fp32.open(x.data(), a.data());
    const auto fp32_initial = fp32.trio("fp32.A96", 96, 0);
    fp32.trio("fp32.A64", 64, 0);
    fp32.same(fp32_initial, fp32.trio("fp32.null", std::nullopt, 0));
    check(fp32.release(), "fp32 free");
    Owner<float, true> legacy;
    legacy.open(x.data(), a.data());
    legacy.trio("legacy.A96", 96, 0);
    check(legacy.release(), "legacy free");
    std::puts("DONE");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "failed: %s\n", e.what());
    return 1;
}
