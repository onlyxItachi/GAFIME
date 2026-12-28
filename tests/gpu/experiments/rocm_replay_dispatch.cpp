// Standalone Linux/HIP ABI probe. Pair with rocm_replay_dispatch.py for
// host launch and graph assertions. The result flag alone cannot prove reuse.
#include "precision_abi_smoke_adapter.hpp"

#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace gafime_precision_smoke;

constexpr uint32_t n = 512, cols = 2;
constexpr uint32_t p = GAFIME_METRIC_PEARSON, s = GAFIME_METRIC_SPEARMAN;
constexpr uint32_t m = GAFIME_METRIC_MUTUAL_INFO, r = GAFIME_METRIC_R2;
constexpr uint32_t indices[]{0, 1}, pearson[]{p}, rank_only[]{s};
constexpr uint32_t four[]{p, r, m, s}, six[]{p, r, m, s, m, s}, tail[]{p, r, m, s, s, s};

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void check(int rc, const char* operation, int expected = GAFIME_STATUS_OK) {
    if (rc != expected) {
        std::fprintf(stderr, "status %d expected %d\n", rc, expected);
        throw std::runtime_error(operation);
    }
}

struct Data {
    float features[n * cols], original[n], replacement[n];
    uint64_t offsets[3 * n];

    Data() {
        // Each 4x4 Cartesian product repeats 32 times. Target -A has a
        // perfect negative tie with A and is independent of B.
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t a = i % 4, b = (i / 4) % 4;
            features[2 * i] = 2.0f * a - 3.0f;
            features[2 * i + 1] = 2.0f * b - 3.0f;
            original[i] = -features[2 * i];
            replacement[i] = features[2 * i + 1];
            // Bijections yielding an independent axis, -A and -B.
            offsets[i] = i - a + (a + b) % 4;
            offsets[n + i] = i;
            offsets[2 * n + i] = i - a - 4 * b + 4 * a + b;
        }
    }
};

template <class T>
struct Probe {
    static constexpr bool legacy = std::is_same_v<T, float>;
    using Values = std::array<T, 12>;
    GafimeGpuMatrix matrix{};
    GafimeLaunchProtocol base{};
    GafimePrecisionLaunchProtocol typed{};
    GafimeArityChunk chunk{};
    GafimeShapeHint hint{};
    bool changed = false;

    Probe() = default;
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;
    ~Probe() { if (matrix) release(); }

    int release() {
        if constexpr (legacy) {
            gafime_gpu_matrix_free(matrix);
            return GAFIME_STATUS_OK;
        } else {
            return matrix_free(matrix);
        }
    }

    void open(const Data& data) {
        std::conditional_t<legacy, GafimeMatrixDesc, GafimePrecisionMatrixDesc> desc{};
        desc.abi_version = legacy ? GAFIME_ABI_VERSION : GAFIME_PRECISION_ABI_VERSION;
        desc.dtype = GAFIME_DTYPE_F32;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = n;
        desc.cols = desc.row_stride = cols;
        desc.bytes = sizeof(data.features);
        if constexpr (legacy) {
            check(gafime_gpu_matrix_alloc(0, &desc, &matrix), "legacy alloc");
            check(gafime_gpu_matrix_upload(matrix, data.features, data.original, n, cols), "legacy upload");
        } else {
            desc.profile = GAFIME_PRECISION_MIXED;
            check(matrix_alloc(0, &desc, &matrix), "mixed alloc");
            check(matrix_upload_f32(matrix, data.features, data.original, n, cols), "mixed upload");
        }
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = GAFIME_BACKEND_ROCM;
        base.max_arity = base.family_count = base.chunk_count = base.shape_hint_count = 1;
        base.n_samples = n;
        base.n_features = cols;
        base.chunks = &chunk;
        base.shape_hints = &hint;
        chunk.arity = 1;
        chunk.family = GAFIME_FAMILY_CONTINUOUS;
        typed.abi_version = GAFIME_PRECISION_ABI_VERSION;
        typed.profile = GAFIME_PRECISION_MIXED;
        typed.base = &base;
    }

    void select(const char* name, std::span<const uint32_t> metrics, uint32_t width = cols,
                uint32_t bins = 4) {
        std::printf("CASE %s.%s\n", legacy ? "legacy" : "mixed", name);
        if (metrics.data() != base.metric_ids.ptr || metrics.size() != base.metric_ids.len ||
            width != base.combo_indices.len) {
            ++base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT];
        }
        base.metric_ids = {metrics.data(), metrics.size()};
        base.combo_indices = {indices, width};
        chunk.combo_count = chunk.descriptor_count = width;
        hint.vendor_hint = bins;
    }

    static void same(const Values& a, const Values& b) {
        require(std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0, "bit mismatch");
    }

    static void print(const char* tag, const Values& a, size_t count) {
        using Word = std::conditional_t<legacy, uint32_t, uint64_t>;
        std::printf("%s", tag);
        for (size_t i = 0; i < count; ++i) {
            std::printf(" %016" PRIx64, uint64_t(std::bit_cast<Word>(a[i])));
        }
        std::puts("");
    }

    void flags(bool graph) {
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL | GAFIME_LAUNCH_FLAG_MI_APPROX |
            (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
    }

    Values score(bool graph) {
        flags(graph);
        Values a;
        a.fill(-99);
        uint32_t combo[cols], ranks[cols], families[cols], row_flags[cols];
        uint64_t ids[cols];
        for (uint32_t i = 0; i < cols; ++i) {
            ids[i] = UINT64_MAX;
            combo[i] = ranks[i] = families[i] = row_flags[i] = UINT32_MAX;
        }
        std::conditional_t<legacy, GafimeResultTable, GafimeResultTableF64> out{};
        out.abi_version = legacy ? GAFIME_ABI_VERSION : GAFIME_PRECISION_ABI_VERSION;
        out.max_arity = 1;
        out.metric_count = static_cast<uint32_t>(base.metric_ids.len);
        out.capacity = chunk.combo_count;
        out.combo_indices = combo;
        out.ranks = ranks;
        out.families = families;
        out.row_flags = row_flags;
        out.candidate_ids = ids;
        out.metric_values = a.data();
        if constexpr (legacy) check(gafime_gpu_execute(matrix, &base, &out), "legacy score");
        else check(execute_f64(matrix, &typed, &out), "mixed score");
        require(out.row_count == chunk.combo_count &&
            out.flags == (graph ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u), "rows or graph flag");
        const double bins = hint.vendor_hint;
        const double mi = 1 - (bins - 1) * (bins - 1) / (2 * n * std::log(bins));
        for (uint32_t i = 0; i < out.row_count; ++i) {
            require(combo[i] == i && ranks[i] == i && families[i] == chunk.family &&
                row_flags[i] == 0 && ids[i] == i, "result metadata");
            for (uint32_t j = 0; j < out.metric_count; ++j) {
                const auto id = base.metric_ids.ptr[j];
                const double expected = i != uint32_t(changed) ? 0 :
                    id == m ? mi : id == r || changed ? 1 : -1;
                const double tolerance = id == m ? (legacy ? 2e-6 : 2e-13) : 0;
                require(std::abs(a[i * out.metric_count + j] - expected) <= tolerance, "score");
            }
        }
        print(graph ? "GRAPH" : "EAGER", a, out.row_count * out.metric_count);
        return a;
    }

    Values trio(const char* name, std::span<const uint32_t> metrics, uint32_t bins = 4) {
        select(name, metrics, cols, bins);
        const auto values = score(false);
        same(values, score(true));
        same(values, score(true));
        return values;
    }

    void update(const Data& data, bool replace) {
        const float* y = replace ? data.replacement : data.original;
        if constexpr (legacy) check(gafime_gpu_matrix_update_target(matrix, y, n), "legacy update");
        else check(matrix_update_target_f32(matrix, y, n), "mixed update");
        changed = replace;
    }

    Values draws(Data& data, const Values& observed, bool graph, bool bad) {
        select(bad ? "reject" : graph ? "draw_graph" : "draw_eager", six);
        flags(graph);
        base.permutations.permutation_count = 3;
        base.permutations.target_offsets = {data.offsets, 3 * n};
        if (bad) data.offsets[2 * n - 1] = n;
        Values values;
        values.fill(-99);
        const uint64_t ids[]{0, 1};
        GafimePermutationSignificanceTableF64 out{};
        out.abi_version = GAFIME_PRECISION_ABI_VERSION;
        out.metric_count = 6;
        out.row_count = cols;
        out.candidate_ids = ids;
        out.observed_metric_values = observed.data();
        out.p_values = values.data();
        check(permutation_pvalues_f64(matrix, &typed, &out), "draws",
            bad ? GAFIME_STATUS_INVALID_ARGUMENT : GAFIME_STATUS_OK);
        base.permutations = {};
        data.offsets[2 * n - 1] = n - 1;
        // Both perfect draws tie the first row in magnitude. Only the
        // second candidate attains the maximum on the last draw.
        for (size_t i = 0; i < values.size(); ++i) {
            require(values[i] == (bad ? -99 : i < 6 ? 0.75 : 1.0), "maxT or unpublished output");
        }
        print(bad ? "UNTOUCHED" : "PVALUES", values, values.size());
        return values;
    }

    void run(Data& data) {
        open(data);
        if constexpr (legacy) {
            // Pre-grow buffers so the two-candidate warmup leaves the
            // one-candidate graph and its kernel arguments resident.
            select("prime", pearson);
            score(false);
            select("cold", rank_only, 1);
            const auto cold = score(true);
            select("warm", rank_only);
            score(false);
            select("single", rank_only, 1);
            same(cold, score(false));
            select("replay", rank_only, 1);
            same(cold, score(true));
        }
        const auto observed = trio("six", six);
        trio("tail", tail);             // Only slot five changes.
        trio("bins", tail, 2);          // Same immutable descriptor generation.
        trio("inline", four);
        update(data, true);
        trio("replacement", six);
        update(data, false);
        same(observed, trio("restore", six));
        if constexpr (!legacy) {
            const auto eager = draws(data, observed, false, false);
            same(observed, trio("after_eager", six));
            same(eager, draws(data, observed, true, false));
            same(observed, trio("after_graph", six));
            draws(data, observed, true, true);
            same(observed, trio("recover", six));
        }
        const int rc = release();
        matrix = nullptr;
        check(rc, "free");
    }
};
}  // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    GafimeGpuDeviceInfo device{};
    GafimeGpuGraphCapability graphs{};
    check(gafime_gpu_device_info(0, &device), "device");
    check(gafime_gpu_graph_capability(0, &graphs), "graphs");
    require(device.backend_kind == GAFIME_BACKEND_ROCM &&
        (device.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) &&
        graphs.backend_kind == GAFIME_BACKEND_ROCM && graphs.graph_mode == GAFIME_GRAPH_STREAM_CAPTURE,
        "requires ROCm with descriptor generation and graph capture");
    std::printf("DEVICE gfx%" PRIu64 " wave=%u driver=%u runtime=%u\n",
        device.reserved[1], device.warp_size, device.driver_version, device.runtime_version);
    Data data;
    Probe<float>{}.run(data);
    Probe<double>{}.run(data);
    std::puts("DONE");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "failed: %s\n", error.what());
    return 1;
}
