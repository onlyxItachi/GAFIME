// Linux host-only build. One linked ROCm DSO per fresh process.
#include "precision_abi_smoke_adapter.hpp"

#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace gafime_precision_smoke;
using Clock = std::chrono::steady_clock;
using Values = std::array<double, 8>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void check(int status, const char* what) {
    if (status != GAFIME_STATUS_OK) {
        std::fprintf(stderr, "status %d\n", status);
        throw std::runtime_error(what);
    }
}

struct Owner {
    GafimeGpuMatrix handle{};
    ~Owner() { if (handle) (void)gafime_gpu_matrix_free_v2(handle); }
};

void run(unsigned pair, unsigned index, unsigned n, unsigned width, uint32_t metric) {
    std::vector<float> x(n * width), y(n);
    std::vector<uint64_t> offsets(3 * n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned a = i % 4, b = (i / 4) % 4;
        // Four-level A, block-shifted B columns, and B itself last (if present).
        x[i * width] = 2.f * a - 3.f;
        y[i] = -x[i * width];
        for (unsigned c = 1; c < width; ++c) {
            const unsigned shift = (i / 16) * (width - 1 - c) / 2;
            x[i * width + c] = 2.f * ((b + shift) % 4) - 3.f;
        }
        // Three bijections: independent of every column, -A, then -B.
        offsets[i] = i - a + (a + b) % 4;
        offsets[n + i] = i;
        offsets[2 * n + i] = i - a - 4 * b + 4 * a + b;
    }

    Owner owner;
    GafimeNumericMatrixDesc desc{};
    desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
    desc.struct_size = sizeof(desc);
    desc.route = route_for_profile(GAFIME_PRECISION_MIXED);
    desc.layout = GAFIME_MATRIX_ROW_MAJOR;
    desc.rows = n;
    desc.cols = desc.row_stride = width;
    desc.bytes = x.size() * sizeof(float);
    check(gafime_gpu_matrix_alloc_v2(0, &desc, &owner.handle), "allocate");
    const auto features = const_view(GAFIME_DTYPE_F32, x.data(), x.size());
    const auto target = const_view(GAFIME_DTYPE_F32, y.data(), y.size());
    check(gafime_gpu_matrix_upload_v2(owner.handle, &desc.route, &features, &target, n, width),
        "upload");

    constexpr uint32_t columns[]{0, 1, 2, 3, 4, 5, 6, 7};
    GafimeArityChunk chunk{};
    chunk.arity = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.combo_count = chunk.descriptor_count = width;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_ROCM;
    base.max_arity = base.family_count = base.chunk_count = 1;
    base.n_samples = n;
    base.n_features = width;
    base.chunks = &chunk;
    base.metric_ids = {&metric, 1};
    base.combo_indices = {columns, width};
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 1;
    GafimeNumericLaunchProtocol protocol{};
    protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
    protocol.struct_size = sizeof(protocol);
    protocol.route = desc.route;
    protocol.base = &base;

    std::array<uint64_t, 8> ids{};
    const auto score = [&] {
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL;
        base.permutations = {};
        std::array<uint32_t, 8> combo, ranks, families, flags;
        combo.fill(UINT32_MAX);
        ranks.fill(UINT32_MAX);
        families.fill(UINT32_MAX);
        flags.fill(UINT32_MAX);
        ids.fill(UINT64_MAX);
        Values values;
        values.fill(-99.);
        GafimeNumericResultTable table{};
        table.abi_version = GAFIME_PRECISION_ABI_VERSION;
        table.struct_size = sizeof(table);
        table.max_arity = table.metric_count = 1;
        table.capacity = width;
        table.combo_indices = combo.data();
        table.ranks = ranks.data();
        table.families = families.data();
        table.candidate_ids = ids.data();
        table.row_flags = flags.data();
        table.metric_values = mutable_view(GAFIME_DTYPE_F64, values.data(), width);
        check(gafime_gpu_execute_v2(owner.handle, &protocol, &table), "score");
        require(table.row_count == width && !table.flags, "result shape");
        for (unsigned c = 0; c < width; ++c) {
            require(ids[c] == c && ranks[c] == c && combo[c] == c &&
                families[c] == chunk.family && flags[c] == 0, "descriptor");
            require(values[c] == (c ? 0. : -1.), "observed tie");
        }
        return values;
    };
    const Values observed = score();
    base.permutations.permutation_count = 3;
    base.permutations.target_offsets = {offsets.data(), offsets.size()};
    Values p;
    GafimeNumericSignificanceTable table{};
    table.abi_version = GAFIME_PRECISION_ABI_VERSION;
    table.struct_size = sizeof(table);
    table.metric_count = 1;
    table.row_count = width;
    table.candidate_ids = ids.data();
    table.observed_metric_values = const_view(GAFIME_DTYPE_F64, observed.data(), width);
    table.p_values = mutable_view(GAFIME_DTYPE_F64, p.data(), width);

    // One first call for each graph request, then four pairs with both orders.
    const char* order = (index + pair) % 2 ? "GEGEEGEGGE" : "EGEGGEGEEG";
    std::array<int64_t, 10> times{};
    for (unsigned j = 0; j < times.size(); ++j) {
        p.fill(-99.);
        base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL |
            (order[j] == 'G' ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
        const auto start = Clock::now();
        const int rc = gafime_gpu_permutation_pvalues_v2(owner.handle, &protocol, &table);
        const auto stop = Clock::now();
        check(rc, "permutation");
        times[j] = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
        require(times[j] > 0, "clock");
        for (unsigned c = 0; c < width; ++c) {
            // Only a multi-column family has a winner on the final draw.
            require(p[c] == (c ? 1. : width == 1 ? .5 : .75), "inclusive maxT");
        }
    }
    const Values restored = score();
    require(!std::memcmp(observed.data(), restored.data(), width * sizeof(double)), "restoration");
    const int rc = gafime_gpu_matrix_free_v2(owner.handle);
    owner.handle = nullptr;
    check(rc, "free");

    std::printf("{\"n\":%u,\"width\":%u,\"metric\":%u,\"order\":\"%s\",\"ns\":[",
        n, width, metric, order);
    for (unsigned i = 0; i < times.size(); ++i) std::printf("%s%" PRId64, i ? "," : "", times[i]);
    std::printf("],\"observed\":[");
    for (unsigned i = 0; i < width; ++i) std::printf("%s\"%a\"", i ? "," : "", observed[i]);
    std::printf("],\"p\":[");
    for (unsigned i = 0; i < width; ++i) std::printf("%s\"%a\"", i ? "," : "", p[i]);
    std::puts("]}");
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3 || std::strlen(argv[2]) != 1 || *argv[2] < '1' || *argv[2] > '6') return 2;
    const unsigned pair = unsigned(*argv[2] - '0');
    Dl_info info{};
    void* symbol = dlsym(RTLD_DEFAULT, "gafime_gpu_permutation_pvalues_v2");
    require(symbol && dladdr(symbol, &info) && info.dli_fname &&
        std::filesystem::equivalent(info.dli_fname, argv[1]), "wrong ROCm library");
    GafimeGpuDeviceInfo device{};
    GafimeGpuGraphCapability graph{};
    check(gafime_gpu_device_info(0, &device), "device");
    check(gafime_gpu_graph_capability(0, &graph), "graph capability");
    require(device.backend_kind == GAFIME_BACKEND_ROCM &&
        (device.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) &&
        graph.backend_kind == GAFIME_BACKEND_ROCM && graph.graph_mode == GAFIME_GRAPH_STREAM_CAPTURE,
        "requires ROCm with generation and graph capture");
    std::printf("{\"pair\":%u,\"gfx\":%" PRIu64 ",\"wave\":%u,\"driver\":%u,\"runtime\":%u}\n",
        pair, device.reserved[1], device.warp_size, device.driver_version, device.runtime_version);
    constexpr unsigned rows[]{128, 512, 2048, 4096}, widths[]{1, 2, 8};
    for (unsigned i = 0; i < 14; ++i) {
        const unsigned j = ((pair <= 3 ? i : 13 - i) + 5 * ((pair - 1) % 3)) % 14;
        if (j < 12) run(pair, j, rows[j / 3], widths[j % 3], GAFIME_METRIC_SPEARMAN);
        else run(pair, j, j == 12 ? 512 : 4096, j == 12 ? 2 : 8, GAFIME_METRIC_PEARSON);
    }
    std::puts("{\"complete\":true}");
    require(std::fflush(stdout) == 0 && !std::ferror(stdout), "stdout");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "failed: %s\n", error.what());
    return 1;
}
