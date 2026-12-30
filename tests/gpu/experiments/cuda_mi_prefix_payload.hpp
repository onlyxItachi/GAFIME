// Linux, single-owner laboratory. Load one trusted CMake DSO per fresh process.
// Its digest must be verified by the launcher before and after this process.
// Uses only public ABI records. Link with -ldl. See time_matrix_ingest.cpp.
#pragma once

#include "cuda_mi_tags.hpp"
#include "../../../src/common/gafime_gpu_abi.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tag_study::prefix {
namespace detail {

using Values = std::vector<double>;
using Ids = std::vector<uint64_t>;
using Counts = std::vector<uint32_t>;
constexpr uint32_t abi = GAFIME_PRECISION_ABI_VERSION;
constexpr uint32_t host = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;
static_assert(bins == 96 && threads == 256 && sizeof(float) == 4 && sizeof(double) == 8);

inline void need(bool test, const char* why) {
    if (!test) throw std::runtime_error(why);
}
inline void ok(int status, const char* operation) {
    if (status != GAFIME_STATUS_OK)
        throw std::runtime_error(std::string(operation) + " status " + std::to_string(status));
}
inline void same(const Values& a, const Values& b, const char* why) {
    need(a.size() == b.size() && !a.empty() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0, why);
}
inline GafimeConstBufferView input(const float* data, size_t n) {
    return {abi, sizeof(GafimeConstBufferView), GAFIME_DTYPE_F32, host,
            data, n, n * sizeof(float), sizeof(float), {}};
}
inline GafimeMutableBufferView output(Values& v) {
    return {abi, sizeof(GafimeMutableBufferView), GAFIME_DTYPE_F64, host,
            v.data(), v.size(), v.size() * sizeof(double), sizeof(double), {}};
}

struct Module {
    void* handle;
    explicit Module(const std::string& path) : handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        need(handle != nullptr, "CUDA payload load");
    }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() { if (handle) (void)dlclose(handle); }
    template<class Fn>
    Fn load(const char* name, const std::string& path) const {
        void* sym = dlsym(handle, name);
        Dl_info where{};
        need(sym && dladdr(sym, &where) && where.dli_fname &&
             std::filesystem::equivalent(path, where.dli_fname), name);
        return reinterpret_cast<Fn>(sym);
    }
};

struct Api {
    Module module;
    GafimeNumericRoute route{};
    GafimeGpuDeviceInfo device{};
    // Bind all ten generic operations, even those unused by this experiment.
#define TG31_BIND(name) decltype(&gafime_gpu_##name) name = \
    module.load<decltype(&gafime_gpu_##name)>("gafime_gpu_" #name, owner)
    const std::string owner;
    TG31_BIND(device_info);
    TG31_BIND(graph_capability);
    TG31_BIND(numeric_routes_v2);
    TG31_BIND(matrix_alloc_v2);
    TG31_BIND(matrix_upload_v2);
    TG31_BIND(matrix_update_target_v2);
    TG31_BIND(execute_v2);
    TG31_BIND(execution_memory_peak_v2);
    TG31_BIND(permutation_memory_peak_v2);
    TG31_BIND(permutation_pvalues_v2);
    TG31_BIND(interaction_diagnostics_v2);
    TG31_BIND(matrix_free_v2);
#undef TG31_BIND

    explicit Api(const std::string& path) : module(path), owner(path) {
        ok(device_info(0, &device), "device info");
        constexpr unsigned flags = GAFIME_GPU_DEVICE_FLAG_IMMUTABLE_PROTOCOL |
                                   GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION;
        need(device.abi_version == GAFIME_ABI_VERSION && device.backend_kind == GAFIME_BACKEND_CUDA &&
             device.device_id == 0 && (device.flags & flags) == flags && device.warp_size == 32 &&
             device.compute_major == 8 && device.compute_minor == 9, "CUDA SM89 descriptor policy");
        GafimeGpuGraphCapability graph{};
        ok(graph_capability(0, &graph), "graph capability");
        need(graph.abi_version == GAFIME_ABI_VERSION && graph.backend_kind == GAFIME_BACKEND_CUDA &&
             graph.graph_mode == GAFIME_GRAPH_STREAM_CAPTURE, "CUDA capture unavailable");

        std::array<GafimeNumericRoute, 3> routes{};
        uint32_t n = 0;
        ok(numeric_routes_v2(0, abi, sizeof(route), nullptr, 0, &n), "route count");
        need(n == routes.size(), "expected three numeric routes");
        ok(numeric_routes_v2(0, abi, sizeof(route), routes.data(), routes.size(), &n), "routes");
        need(n == routes.size(), "incomplete routes");
        for (const auto& r : routes) {
            if (r.profile != GAFIME_PRECISION_MIXED) continue;
            need(!route.route_id && r.abi_version == abi && r.struct_size == sizeof(r) &&
                 r.route_id == GAFIME_NUMERIC_ROUTE_MIXED && r.storage_dtype == GAFIME_DTYPE_F32 &&
                 r.pointwise_dtype == GAFIME_DTYPE_F32 && r.reduction_dtype == GAFIME_DTYPE_F64 &&
                 r.result_dtype == GAFIME_DTYPE_F64 && r.overflow_policy == GAFIME_OVERFLOW_IEEE &&
                 !(r.flags & GAFIME_ABI_REQUIRED_FLAG_MASK), "unexpected mixed route");
            route = r;
        }
        need(route.route_id != 0, "missing mixed route");
    }
};

struct Matrix {
    std::shared_ptr<Api> api;
    GafimeGpuMatrix handle{};
    explicit Matrix(std::shared_ptr<Api> p) : api(std::move(p)) { need(bool(api), "closed DSO"); }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;
    ~Matrix() { if (handle) (void)api->matrix_free_v2(handle); }
    void close() {
        if (handle) ok(api->matrix_free_v2(std::exchange(handle, nullptr)), "matrix free");
        api.reset();
    }
};

// Check a host index-vector/gather producer independently by shuffling the
// original binary32 words directly. Preserve NaN payloads and signs of zero.
inline Shape validate(const Case& data, uint64_t seed) {
    const Shape g = data.shape;
    need(g.rows >= 2 && g.rows <= max_rows && g.cols && g.cols <= max_cols &&
         g.arity && g.arity <= max_arity && g.arity <= g.cols && g.count && g.count <= max_count &&
         g.draws >= 2 && g.draws <= max_draws, "unsupported fixture");
    need(data.x.size() == size_t(g.rows) * g.cols && data.means.size() == g.cols &&
         data.combos.size() == size_t(g.count) * g.arity &&
         data.targets.size() == size_t(g.draws) * g.rows, "fixture lengths");
    for (unsigned c : data.combos) need(c < g.cols, "descriptor outside matrix");
    Counts words(g.rows);
    for (uint64_t d = 0; d + 1 < g.draws; ++d) {
        std::memcpy(words.data(), data.targets.data(), g.rows * sizeof(float));
        uint64_t state = seed ^ (d * 0xD1B54A32D192ED03ull) ^ 0xA5A5A5A59E3779B9ull;
        for (unsigned end = g.rows; end > 1; --end) {
            auto z = (state += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            std::swap(words[end - 1], words[(z ^ (z >> 31)) % end]);
        }
        need(std::memcmp(words.data(), data.targets.data() + (d + 1) * g.rows,
                         g.rows * sizeof(float)) == 0, "wrong no-offset target bank");
    }
    return g;
}

} // namespace detail

class Library {
    friend class Resident;
    std::shared_ptr<detail::Api> api;
public:
    const std::string sha;  // external wrapper receipt, not an in-process hash
    Library(const std::string& path, std::string digest) : sha(std::move(digest)) {
        detail::need(sha.size() == 64 && sha.find_first_not_of("0123456789abcdef") ==
                     std::string::npos && path.find('\0') == std::string::npos &&
                     std::filesystem::path(path).is_absolute() && std::filesystem::is_regular_file(path),
                     "expected absolute trusted DSO path and SHA-256");
        api = std::make_shared<detail::Api>(path);
    }
    Library(const Library&) = delete;
    void close() {
        if (!api) return;
        detail::need(api.use_count() == 1, "resident matrices still open");
        detail::need(dlclose(std::exchange(api->module.handle, nullptr)) == 0, "payload close");
        api.reset();
    }
};

// One materialized family. All protocol pointees belong to this object.
// r.scores contains D null rows in draw-major order, neither observations
// nor the private contents of the production significance implementation.
class Resident {
    using Values = detail::Values;
    using Ids = detail::Ids;
    using Counts = detail::Counts;
    using Clock = std::chrono::steady_clock;
    const Shape g;
    const unsigned draws;
    const Counts combos;
    const uint32_t metric = GAFIME_METRIC_MUTUAL_INFO;
    GafimeArityChunk chunk{};
    GafimeShapeHint hint{};
    GafimeLaunchProtocol base{};
    detail::Matrix matrix;
    Ids selected;
    Values obs, nulls, tops, levels, corrected;
    Counts counts;
    uint64_t peak = 0;

    GafimeNumericLaunchProtocol plan(const GafimeLaunchProtocol& b) const {
        detail::need(matrix.handle != nullptr, "closed matrix");
        return {detail::abi, sizeof(GafimeNumericLaunchProtocol), matrix.api->route, &b, {}};
    }

    Values execute() const {
        using namespace detail;
        const auto protocol = plan(base);
        Values out(g.count, std::numeric_limits<double>::quiet_NaN());
        Counts cols(combos.size(), UINT32_MAX), ranks(g.count, UINT32_MAX);
        Counts families = ranks, flags = ranks;
        Ids rows(g.count, UINT64_MAX);
        GafimeNumericResultTable table{};
        table.abi_version = abi;
        table.struct_size = sizeof(table);
        table.max_arity = g.arity;
        table.metric_count = 1;
        table.capacity = g.count;
        table.combo_indices = cols.data();
        table.metric_values = output(out);
        table.ranks = ranks.data();
        table.families = families.data();
        table.candidate_ids = rows.data();
        table.row_flags = flags.data();
        ok(matrix.api->execute_v2(matrix.handle, &protocol, &table), "MI96 execute");
        need(table.row_count == g.count && !table.flags && cols == combos, "observed family");
        for (unsigned i = 0; i < g.count; ++i) {
            need(rows[i] == i && ranks[i] == i && !flags[i] &&
                 families[i] == GAFIME_FAMILY_CONTINUOUS, "result metadata");
            need(std::isfinite(out[i]) && out[i] >= 0. && out[i] <= 1., "MI96 score");
        }
        return out;
    }

    void observe(const Case& data) {
        using namespace detail;
        GafimeNumericMatrixDesc desc{};
        desc.abi_version = abi;
        desc.struct_size = sizeof(desc);
        desc.route = matrix.api->route;
        desc.layout = GAFIME_MATRIX_ROW_MAJOR;
        desc.rows = g.rows;
        desc.cols = desc.row_stride = g.cols;
        desc.bytes = data.x.size() * sizeof(float);
        std::vector<float> row_major(data.x.size());
        for (unsigned c = 0; c < g.cols; ++c) {
            double sum = 0.;
            for (unsigned i = 0; i < g.rows; ++i) {
                const float x = data.x[c * g.rows + i];
                row_major[i * g.cols + c] = x;
                sum += x;
            }
            const auto mean = static_cast<float>(sum / g.rows);
            need(std::bit_cast<uint32_t>(mean) == std::bit_cast<uint32_t>(data.means[c]) ||
                 (std::isnan(mean) && std::isnan(data.means[c])), "mixed column mean");
        }
        const auto x = input(row_major.data(), row_major.size());
        const auto y = input(data.targets.data(), g.rows);
        const auto& api = *matrix.api;
        ok(api.matrix_alloc_v2(0, &desc, &matrix.handle), "allocate");
        need(matrix.handle != nullptr, "null allocation");
        ok(api.matrix_upload_v2(matrix.handle, &desc.route, &x, &y, g.rows, g.cols), "upload");
        obs = execute();
        for (auto i : selected) levels.push_back(obs[i]);
        nulls.reserve(size_t(draws) * g.count);
        for (unsigned d = 1; d <= draws; ++d) {
            const auto v = input(data.targets.data() + d * g.rows, g.rows);
            ok(api.matrix_update_target_v2(matrix.handle, &desc.route, &v, g.rows), "replace target");
            const auto row = execute();
            tops.push_back(*std::max_element(row.begin(), row.end()));
            nulls.insert(nulls.end(), row.begin(), row.end());
        }
        ok(api.matrix_update_target_v2(matrix.handle, &desc.route, &y, g.rows), "restore target");
        restore_check();
    }

    Values expected(unsigned d, Counts& totals) const {
        Values result;
        for (size_t i = 0; i < levels.size(); ++i) {
            totals[i] += tops[d - 1] >= levels[i];
            result.push_back(double(totals[i] + 1) / double(d + 1));
        }
        return result;
    }

    // Only a synchronous public call enters the timer. An explicit schedule
    // is reachable solely from the separate rejection control below.
    Values call(bool graph, unsigned d, const Values& want, uint64_t* ns = nullptr,
                GafimeSliceU64 offsets = {}) const {
        using namespace detail;
        auto b = base;
        b.permutations.permutation_count = d;
        b.permutations.target_offsets = offsets;
        if (graph) b.flags |= GAFIME_LAUNCH_FLAG_GRAPH;
        const auto protocol = plan(b);
        Values out(selected.size(), std::numeric_limits<double>::quiet_NaN());
        GafimeNumericSignificanceTable table{};
        table.abi_version = abi;
        table.struct_size = sizeof(table);
        table.metric_count = 1;
        table.row_count = selected.size();
        table.candidate_ids = selected.data();
        table.observed_metric_values = {abi, sizeof(GafimeConstBufferView), GAFIME_DTYPE_F64,
            host, levels.data(), levels.size(), levels.size() * sizeof(double), sizeof(double), {}};
        table.p_values = output(out);
        const auto permute = matrix.api->permutation_pvalues_v2;
        const auto handle = matrix.handle;
        const auto start = ns ? Clock::now() : Clock::time_point{};
        const int rc = permute(handle, &protocol, &table);
        if (ns) {
            const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            need(dt.count() > 0, "invalid public wall time");
            *ns = uint64_t(dt.count());
        }
        ok(rc, "permutation p-values");
        need(!table.flags && table.row_count == selected.size() && table.metric_count == 1,
             "significance metadata");
        same(out, want, "ABI p-values differ from inclusive score replay");
        return out;
    }

public:
    const Ids& ids = selected;
    const Values& observed = obs;
    const Values& thresholds = levels;
    const Values& scores = nulls;
    const Values& maxima = tops;
    const Counts& hits = counts;
    const Values& p = corrected;
    const uint64_t& forecast = peak;

    Resident(Library& lib, const Case& data, uint64_t seed = 201, Ids selection = {})
        : g(detail::validate(data, seed)), draws(g.draws - 1), combos(data.combos),
          matrix(lib.api), selected(std::move(selection)) {
        using namespace detail;
        if (selected.empty()) {
            selected.resize(g.count);
            std::iota(selected.begin(), selected.end(), uint64_t{0});
        }
        need(selected.size() <= g.count, "oversize selection");
        Counts seen(g.count);
        for (auto i : selected) need(i < g.count && !seen[i]++, "invalid or repeated selection");
        chunk.arity = g.arity;
        chunk.family = GAFIME_FAMILY_CONTINUOUS;
        chunk.combo_count = chunk.descriptor_count = g.count;
        hint.vendor_hint = bins;
        base.abi_version = GAFIME_ABI_VERSION;
        base.backend_kind = GAFIME_BACKEND_CUDA;
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 1;
        base.max_arity = g.arity;
        base.n_samples = g.rows;
        base.n_features = g.cols;
        base.family_count = base.chunk_count = base.shape_hint_count = 1;
        base.combo_indices = {combos.data(), combos.size()};
        base.metric_ids = {&metric, 1};
        base.chunks = &chunk;
        base.shape_hints = &hint;
        base.permutations.seed = seed;
        observe(data);

        auto b = base;
        b.permutations.permutation_count = draws;
        const auto protocol = plan(b);
        ok(matrix.api->permutation_memory_peak_v2(matrix.handle, &protocol, selected.size(), &peak),
           "permutation memory forecast");
        need(peak && peak != UINT64_MAX, "invalid forecast");
        counts.resize(selected.size());
        for (unsigned d = 1; d <= draws; ++d) corrected = expected(d, counts);
        corrected = call(false, draws, corrected);
        restore_check();
        call(true, draws, corrected);
        restore_check();
    }
    Resident(const Resident&) = delete;
    void close() { matrix.close(); }

    // This tests observable restoration. No access to private resident bytes.
    void restore_check() const { detail::same(execute(), obs, "restored observation"); }

    void gate() const {
        Counts running(selected.size());
        for (unsigned d = 1; d <= draws; ++d) {
            const auto want = expected(d, running);
            for (bool graph : {false, true}) {
                call(graph, d, want);
                restore_check();
            }
        }
        detail::need(running == counts, "prefix hit totals");
    }

    // For the historical hidden tie only. The private candidate must decline
    // explicit offsets. The ordinary ABI accepts the repeated all-zero gather.
    void repeated_control() const {
        using namespace detail;
        need(draws == 3 && selected == Ids{0} && g.count >= 2 && levels[0] > .9 &&
             nulls[0] < levels[0] && nulls[1] == levels[0] && tops[0] == levels[0] && counts[0] == 1 &&
             corrected[0] == .5, "missing hidden-competitor tie");
        const Ids offsets(size_t(draws) * g.rows, 0);
        for (bool graph : {false, true}) {
            call(graph, draws, Values{.25}, nullptr, {offsets.data(), offsets.size()});
            restore_check();
        }
    }

    // The graph request is warmed. Significance has no graph-replay status bit.
    uint64_t run(bool graph) const {
        uint64_t ns = 0;
        call(graph, draws, corrected, &ns);
        return ns;
    }
};

} // namespace tag_study::prefix
