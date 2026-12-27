// Isolated Linux ABI 1.1 probe. From the source root:
// g++ -std=c++20 -O2 -Isrc/common tests/gpu/experiments/time_matrix_ingest.cpp -ldl -lcrypto -o /tmp/ingest
// /tmp/ingest cuda /absolute/libgafime_cuda_v1.so [--shape tall32] [--profile mixed] [--reverse] [--cycle]
// Use one fresh process per DSO. Compare input and score tags within a device
// and profile. Each *_ns pair is [through ABI return, through extra fence]
// from the same steady-clock start. Loading, discovery, setup, checks,
// input/output hashes, peak query and teardown are outside these samples.
// Every case allocates a fresh matrix. Only ordinal 0 is first in process.
// Default (schema 1) times isolated uploads, updates and a direct score.
// --cycle (schema 2) follows each successful transfer immediately with the
// full materialized Pearson table. The clock and extra fence bracket both
// operations together. First upload includes first score. First update uses
// the alternate target. One more upload and one original-target replacement
// prime their respective warm batches. Timed updates alternate starting on
// the alternate target. Verify all output bytes after each timed cycle.
// Discard all rows if the process fails.
#include "gafime_gpu_abi.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <openssl/evp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
static_assert(std::endian::native == std::endian::little);
constexpr uint32_t abi = GAFIME_PRECISION_ABI_VERSION;
constexpr uint32_t host = GAFIME_BUFFER_FLAG_HOST | GAFIME_BUFFER_FLAG_CONTIGUOUS;
constexpr uint32_t family = GAFIME_FAMILY_CONTINUOUS, metric = GAFIME_METRIC_PEARSON;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
void check(int status, const char* name) {
    if (status) throw std::runtime_error(std::string(name) + " status " + std::to_string(status));
}

struct Sha256 {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(), EVP_MD_CTX_free};
    Sha256() {
        require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "SHA init");
    }
    void add(const void* data, size_t bytes) {
        require(EVP_DigestUpdate(ctx.get(), data, bytes) == 1, "SHA update");
    }
    template<class T> void add(const std::vector<T>& v) { add(v.data(), v.size() * sizeof(T)); }
    std::string finish() {
        unsigned char bytes[32];
        require(EVP_DigestFinal_ex(ctx.get(), bytes, nullptr) == 1, "SHA final");
        std::string hex;
        for (unsigned b : bytes) {
            hex += "0123456789abcdef"[b >> 4];
            hex += "0123456789abcdef"[b & 15];
        }
        return hex;
    }
};

std::string file_hash(const char* path) {
    std::ifstream file(path, std::ios::binary);
    require(file.is_open(), "cannot read binary");
    Sha256 hash;
    char buf[65536];
    while (file.read(buf, sizeof(buf)) || file.gcount()) hash.add(buf, file.gcount());
    require(file.eof() && !file.bad(), "incomplete binary");
    return hash.finish();
}

struct Library {
    void* handle;
    explicit Library(const char* path) : handle(path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr) {
        if (path && !handle) throw std::runtime_error(dlerror());
    }
    Library(const Library&) = delete;
    ~Library() { if (handle) dlclose(handle); }
    template<class T> T symbol(const char* name, const char* owner = nullptr) const {
        void* p = dlsym(handle, name);
        require(p, name);
        Dl_info info{};
        if (owner) require(dladdr(p, &info) && info.dli_fname &&
                           std::filesystem::equivalent(info.dli_fname, owner), "wrong DSO");
        return reinterpret_cast<T>(p);
    }
};

template<class T>
constexpr uint32_t dtype = std::is_same_v<T, float> ? GAFIME_DTYPE_F32 : GAFIME_DTYPE_F64;

template<class T>
GafimeConstBufferView input(const std::vector<T>& v) {
    return {abi, sizeof(GafimeConstBufferView), dtype<T>, host, v.data(), v.size(),
            v.size() * sizeof(T), sizeof(T), {}};
}

struct Sample {
    int64_t call, fenced;
    friend std::ostream& operator<<(std::ostream& out, Sample s) {
        return out << '[' << s.call << ',' << s.fenced << ']';
    }
};

struct Api {
    const char* path;
    const std::string payload, probe;
    const bool cuda;
    // CUDA may link the runtime statically. Fence its current driver context.
    // For HIP use the runtime dependency of this exact DSO.
    const Library driver, lib;
    int (*sync)() = cuda ? driver.symbol<int(*)()>("cuCtxSynchronize")
                         : lib.symbol<int(*)()>("hipDeviceSynchronize");
    int (*current)(int*) = cuda ? driver.symbol<int(*)(int*)>("cuCtxGetDevice")
                                : lib.symbol<int(*)(int*)>("hipGetDevice");
#define LOAD(name) decltype(&gafime_gpu_##name) name = \
    lib.symbol<decltype(&gafime_gpu_##name)>("gafime_gpu_" #name, path)
    LOAD(device_info);
    LOAD(numeric_routes_v2);
    LOAD(matrix_alloc_v2);
    LOAD(matrix_upload_v2);
    LOAD(matrix_update_target_v2);
    LOAD(execute_v2);
    LOAD(execution_memory_peak_v2);
    LOAD(permutation_memory_peak_v2);
    LOAD(permutation_pvalues_v2);
    LOAD(interaction_diagnostics_v2);
    LOAD(matrix_free_v2);
#undef LOAD
    GafimeGpuDeviceInfo device{};
    std::array<GafimeNumericRoute, 3> routes{};

    Api(const char* file, bool use_cuda)
        : path(file), payload(file_hash(path)), probe(file_hash("/proc/self/exe")), cuda(use_cuda),
          driver(cuda ? "libcuda.so.1" : nullptr), lib(file) {
        check(device_info(0, &device), "device info");
        require(device.abi_version == GAFIME_ABI_VERSION && device.device_id == 0 &&
                device.backend_kind == (cuda ? GAFIME_BACKEND_CUDA : GAFIME_BACKEND_ROCM),
                "backend mismatch");
        uint32_t count = 0;
        check(numeric_routes_v2(0, abi, sizeof(routes[0]), routes.data(), routes.size(), &count),
              "numeric routes");
        require(count == routes.size(), "expected three routes");
    }

    template<class X, class R>
    GafimeNumericRoute select() const {
        constexpr auto profile = std::is_same_v<R, float> ? GAFIME_PRECISION_FP32 :
            std::is_same_v<X, float> ? GAFIME_PRECISION_MIXED : GAFIME_PRECISION_FP64;
        constexpr uint32_t id = sizeof(R) == 4 ? GAFIME_NUMERIC_ROUTE_FP32 :
            sizeof(X) == 4 ? GAFIME_NUMERIC_ROUTE_MIXED : GAFIME_NUMERIC_ROUTE_FP64;
        for (const auto& r : routes) {
            if (r.abi_version == abi && r.struct_size == sizeof(r) && r.profile == profile &&
                r.route_id == id && r.storage_dtype == dtype<X> && r.pointwise_dtype == dtype<X> &&
                r.reduction_dtype == dtype<R> && r.result_dtype == dtype<R> &&
                r.overflow_policy == GAFIME_OVERFLOW_IEEE && !(r.flags & GAFIME_ABI_REQUIRED_FLAG_MASK))
                return r;
        }
        throw std::runtime_error("missing numeric route");
    }

    Sample measure(const char* name, auto operation) const {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        const int status = operation();
        const auto returned = Clock::now();
        const int fence = sync();
        const auto end = Clock::now();
        check(status, name);
        check(fence, "device fence");
        int id = -1;
        check(current(&id), "current device");
        require(id == 0 && end >= returned && returned > begin, "device or clock mismatch");
        using namespace std::chrono;
        return {duration_cast<nanoseconds>(returned - begin).count(),
                duration_cast<nanoseconds>(end - begin).count()};
    }
};

struct Shape { std::string_view name; uint32_t n, d; };
constexpr Shape shapes[] = {
    {"short", 257, 256}, {"dense", 4096, 256}, {"tall32", 65537, 32},
    {"tall33", 65537, 33}, {"one", 1048579, 1}, {"edges", 4097, 8},
    {"nonfinite", 1025, 7}, {"scale", 1025, 1}
};

template<class X>
void fill(Shape shape, std::vector<X>& x, std::vector<X>& y, std::vector<X>& alt) {
    const auto [name, n, d] = shape;
    for (uint32_t i = 0; i < n; ++i) {
        // Match each tall32 row to the first 32 columns of tall33.
        uint32_t state = 0x91ab237u + i * 0x9e3779b9u;
        X* row = x.data() + size_t(i) * d;
        for (uint32_t j = 0; j < d; ++j) {
            state = state * 1664525u + 1013904223u;
            row[j] = X(int(state >> 19) - 4096) / X(512);
        }
        y[i] = row[0];
        alt[i] = -y[i];
        if (name == "edges") {
            row[2] = X(7);
            row[3] = alt[i] = i % 2 ? -X(0) : X(0);
            row[4] = i % 2 ? std::numeric_limits<X>::denorm_min() : -std::numeric_limits<X>::denorm_min();
            row[5] = i % 2 ? std::nextafter(std::numeric_limits<X>::min(), X(0)) : X(0);
        } else if (name == "scale") {
            // Refresh the target from ordinary to scaled covariance and back.
            alt[i] = std::ldexp(-y[i], sizeof(X) == 4 ? 96 : 640);
        }
    }
    if (name == "nonfinite") {
        const X inf = std::numeric_limits<X>::infinity();
        x[2] = -inf;
        x[size_t(n / 2) * d + 4] = y[0] = std::numeric_limits<X>::quiet_NaN();
        x.back() = y.back() = inf;
        // alt is still fully finite, with opposite correlation.
    }
}

template<class X, class R>
void run(const Api& api, Shape shape, unsigned ordinal, bool reverse, bool cycle) {
    const auto [name, n, d] = shape;
    const auto route = api.select<X, R>();
    const char* profile = sizeof(R) == 4 ? "fp32" : sizeof(X) == 4 ? "mixed" : "fp64";
    std::cerr << "case=" << name << " profile=" << profile << '\n';
    std::vector<X> x(size_t(n) * d), y(n), alt(n);
    fill(shape, x, y, alt);
    Sha256 inputs;
    inputs.add(x);
    inputs.add(y);
    inputs.add(alt);
    const auto f = input(x), t = input(y), changed = input(alt);
    GafimeNumericMatrixDesc desc{abi, sizeof(desc), route, GAFIME_MATRIX_ROW_MAJOR, 0,
                                 n, d, d, f.byte_length, {}};
    GafimeGpuMatrix raw = nullptr;
    const Sample allocation = api.measure("alloc", [&] { return api.matrix_alloc_v2(0, &desc, &raw); });
    require(raw, "null matrix");
    std::unique_ptr<void, decltype(api.matrix_free_v2)> handle(raw, api.matrix_free_v2);
    auto upload = [&] { return api.matrix_upload_v2(raw, &route, &f, &t, n, d); };
    auto replace = [&](const GafimeConstBufferView& target) {
        return api.matrix_update_target_v2(raw, &route, &target, n);
    };
    Sample first{}, ordinary{}, first_update{}, ignored{};
    std::array<Sample, 5> uploads, updates;
    if (!cycle) {
        first = api.measure("upload", upload);
        api.measure("upload", upload);
        for (auto& timing : uploads) timing = api.measure("upload", upload);
    }

    // All unary descriptors, plus a centered pair to exercise stored means.
    const uint32_t arity = d > 1 ? 2 : 1, count = d + (d > 1), mask = 1u << (metric - 1);
    std::vector<uint32_t> indices(d);
    std::iota(indices.begin(), indices.end(), 0u);
    if (d > 1) indices.insert(indices.end(), {0, 1});
    const GafimeArityChunk chunks[] = {
        {1, family, mask, 0, 0, d, 0, 0, 0, d},
        {2, family, mask, 0, d, 1, 1, 0, d, 1}
    };
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = api.device.backend_kind;
    base.n_samples = n;
    base.n_features = d;
    base.max_arity = base.chunk_count = arity;
    base.family_count = 1;
    base.chunks = chunks;
    base.combo_indices = {indices.data(), indices.size()};
    base.metric_ids = {&metric, 1};
    base.rank = {0, metric, 1, 0, {}};
    GafimeNumericLaunchProtocol protocol{abi, sizeof(protocol), route, &base, {}};
    uint64_t peak = 0;
    auto observe_peak = [&] {
        uint64_t bytes = 0;
        check(api.execution_memory_peak_v2(raw, &protocol, &bytes), "execution peak");
        require(bytes && bytes < (256ull << 20), "invalid execution peak");
        peak = std::max(peak, bytes);
    };
    std::vector<uint32_t> combos(count * arity), ranks(count), families(count), flags(count);
    std::vector<uint64_t> ids(count);
    std::vector<R> values(count);
    std::vector<R> original_scores, changed_scores;
    GafimeMutableBufferView out{abi, sizeof(out), dtype<R>, host, values.data(), count,
                                count * sizeof(R), sizeof(R), {}};
    auto score = [&](double expected, Sample& elapsed,
                     const GafimeConstBufferView* replacement = nullptr) {
        if (!cycle) observe_peak();
        // Force every result slot to be written, including repeated scores.
        for (auto* v : {&combos, &ranks, &families, &flags}) std::fill(v->begin(), v->end(), 777);
        std::fill(ids.begin(), ids.end(), 777);
        std::fill(values.begin(), values.end(), std::numeric_limits<R>::quiet_NaN());
        GafimeNumericResultTable result{abi, sizeof(result), arity, 1, 0, 0, count, 0,
            combos.data(), out, ranks.data(), families.data(), ids.data(), flags.data(), {}};
        elapsed = api.measure(cycle ? "transfer and score" : "score", [&] {
            if (cycle) {
                const int status = replacement ? replace(*replacement) : upload();
                if (status) return status;
            }
            return api.execute_v2(raw, &protocol, &result);
        });
        if (cycle) observe_peak();
        require(result.row_count == count && !result.flags, "wrong result table");
        for (uint32_t i = 0; i < count; ++i) {
            require(ids[i] == i && ranks[i] == i && families[i] == family && !flags[i] &&
                    combos[i * arity] == (i < d ? i : 0u) &&
                    (arity == 1 || combos[2 * i + 1] == (i < d ? UINT32_MAX : 1u)), "wrong descriptor");
            require(std::abs(values[i]) <= R(1.00001), "invalid Pearson");
            if (expected == 0 || (name == "edges" && (i == 2 || i == 3)))
                require(values[i] == 0, "constant Pearson");
        }
        require(std::abs(values[0] - expected) <= (sizeof(R) == 4 ? 1e-5 : 1e-12), "target mismatch");
        if (cycle) {
            auto& reference = replacement == &changed ? changed_scores : original_scores;
            if (reference.empty()) reference = values;
            else require(std::memcmp(values.data(), reference.data(), count * sizeof(R)) == 0,
                         "score bytes changed");
        }
        Sha256 hash;
        hash.add(combos);
        hash.add(ranks);
        hash.add(families);
        hash.add(ids);
        hash.add(flags);
        hash.add(values);
        return hash.finish();
    };
    const double alternate = name == "edges" ? 0 : -1;
    const auto before = score(1, cycle ? first : ordinary);
    std::string after, restored;
    if (cycle) {
        require(score(1, ignored) == before, "upload warmup mismatch");
        for (auto& timing : uploads) require(score(1, timing) == before, "upload cycle mismatch");
        after = score(alternate, first_update, &changed);
        require(score(1, ignored, &t) == before, "update warmup mismatch");
        for (size_t i = 0; i < updates.size(); ++i) {
            const bool original = i % 2 != 0;
            const auto hash = score(original ? 1 : alternate, updates[i], original ? &t : &changed);
            require(hash == (original ? before : after), "update cycle mismatch");
        }
        restored = score(1, ignored, &t);
    } else {
        auto update = [&](const GafimeConstBufferView& target) {
            return api.measure("update", [&] { return replace(target); });
        };
        update(changed);
        update(t);
        for (size_t i = 0; i < updates.size(); ++i) updates[i] = update(i % 2 ? t : changed);
        after = score(alternate, ignored);
        update(t);
        restored = score(1, ignored);
    }
    require(before == restored && before != after, "target round trip");
    check(api.matrix_free_v2(handle.release()), "free");
    check(api.sync(), "free fence");

    const auto& device = api.device;
    std::cout << "{\"schema\":" << (cycle ? 2 : 1) << ",\"backend\":\"" << (api.cuda ? "cuda" : "rocm")
              << "\",\"payload_sha256\":\"" << api.payload << "\",\"probe_sha256\":\"" << api.probe
              << "\",\"device\":0,\"arch\":" << device.reserved[0] << ",\"gfx\":"
              << (api.cuda ? 0 : device.reserved[1]) << ",\"driver\":" << device.driver_version
              << ",\"runtime\":" << device.runtime_version << ",\"device_flags\":" << device.flags
              << ",\"ordinal\":" << ordinal << ",\"reverse\":" << (reverse ? "true" : "false")
              << ",\"shape\":\"" << name << "\",\"rows\":" << n << ",\"cols\":" << d
              << ",\"profile\":\"" << profile << "\",\"route\":" << route.route_id
              << ",\"input_sha256\":\"" << inputs.finish() << "\",\"score_sha256\":\"" << before
              << "\",\"changed_sha256\":\"" << after << "\",\"restored_sha256\":\"" << restored
              << "\",\"execution_peak_bytes\":" << peak << ",\"alloc_ns\":" << allocation;
    if (cycle) {
        std::cout << ",\"first_upload_score_ns\":" << first
                  << ",\"first_update_score_ns\":" << first_update << ",\"warm_upload_score_ns\":[";
    } else {
        std::cout << ",\"first_upload_ns\":" << first << ",\"score_ns\":" << ordinary
                  << ",\"warm_upload_ns\":[";
    }
    for (size_t i = 0; i < uploads.size(); ++i) std::cout << (i ? "," : "") << uploads[i];
    std::cout << (cycle ? "],\"warm_update_score_ns\":[" : "],\"warm_update_ns\":[");
    for (size_t i = 0; i < updates.size(); ++i) std::cout << (i ? "," : "") << updates[i];
    std::cout << "]}" << std::endl;
    require(std::cout.good(), "JSON write");
}
}  // namespace

int main(int argc, char** argv) try {
    constexpr auto usage = "ingest {cuda|rocm} /absolute/payload.so [--shape NAME] "
                           "[--profile fp32|mixed|fp64] [--reverse] [--cycle]";
    require(argc >= 3 && argv[2][0] == '/', usage);
    const std::string_view backend = argv[1];
    require(backend == "cuda" || backend == "rocm", usage);
    std::string_view filter, precision;
    bool reverse = false, cycle = false;
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--reverse" && !reverse) reverse = true;
        else if (arg == "--cycle" && !cycle) cycle = true;
        else if (arg == "--shape" && filter.empty() && i + 1 < argc && argv[i + 1][0]) filter = argv[++i];
        else if (arg == "--profile" && precision.empty() && i + 1 < argc && argv[i + 1][0])
            precision = argv[++i];
        else throw std::runtime_error(usage);
    }
    using Case = void(*)(const Api&, Shape, unsigned, bool, bool);
    constexpr std::pair<std::string_view, Case> profiles[] = {
        {"fp32", run<float, float>}, {"mixed", run<float, double>}, {"fp64", run<double, double>}
    };
    std::vector<std::pair<Shape, Case>> cases;
    for (auto shape : shapes) {
        if (!filter.empty() && filter != shape.name) continue;
        for (auto [name, fn] : profiles) {
            if (precision.empty() || precision == name) cases.emplace_back(shape, fn);
        }
    }
    require(!cases.empty(), "unknown shape or profile");
    if (reverse) std::reverse(cases.begin(), cases.end());
    const Api api(argv[2], backend == "cuda");
    unsigned ordinal = 0;
    for (const auto& [shape, fn] : cases) fn(api, shape, ordinal++, reverse, cycle);
    require(file_hash(api.path) == api.payload, "payload changed during run");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
