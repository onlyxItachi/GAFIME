// Opt-in physical Linux/HIP ABI 1.1 test. Compile with the matching HIP
// headers, src/common, libamdhip64 and the exact test payload. The probe
// needs a 64 MiB descriptor vector plus resident descriptors and
// up to 128 MiB of device scores. Never submit the oversized Spearman
// grid to an implementation without the HIP grid guard.
//
// From the repo root with HIP and LIB pointing to the ROCm prefix and the
// matching payload directory (e.g. CMAKE_HIP_ARCHITECTURES=gfx1150):
/*
    g++ -std=c++20 -O2 -Wall -Wextra -D__HIP_PLATFORM_AMD__ -I src/common \
        -isystem "$HIP/include" tests/gpu/experiments/rocm_partial_grid.cpp \
        -L"$LIB" -lgafime_rocm_v1 -L"$HIP/lib" -lamdhip64 -o check
    export LD_LIBRARY_PATH="$LIB:$HIP/lib:$LD_LIBRARY_PATH"
    ./check           # eager top-1, exit 2 detects the undrained control
    ./check --graph   # all rows, allow an extra 512 MiB sink + 64 MiB staging
*/
#include "precision_abi_smoke_adapter.hpp"
#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {
using namespace gafime_precision_smoke;

constexpr uint32_t rows = 128;

int graph_recovery(
    GafimeGpuMatrix matrix, const GafimePrecisionLaunchProtocol& protocol,
    GafimeLaunchProtocol& base, GafimeArityChunk& chunk, const float* replacement
) try {
    GafimeGpuGraphCapability capability{};
    GafimeGpuDeviceInfo device{};
    if (gafime_gpu_graph_capability(0, &capability) != GAFIME_STATUS_OK ||
        capability.backend_kind != GAFIME_BACKEND_ROCM ||
        capability.graph_mode != GAFIME_GRAPH_STREAM_CAPTURE ||
        gafime_gpu_device_info(0, &device) != GAFIME_STATUS_OK ||
        device.backend_kind != GAFIME_BACKEND_ROCM || device.device_id != 0) {
        std::fprintf(stderr, "ROCm graph capture on device 0 required\n");
        return 1;
    }
    std::printf("graph device=%s gfx%llu wave=%u driver=%u runtime=%u\n", device.name,
        static_cast<unsigned long long>(device.reserved[1]), device.warp_size,
        device.driver_version, device.runtime_version);

    // HIP graph dispatch requires all rows (top_k=0) and no permutations.
    // Provide a valid full-size two-metric sink even on the rejected request.
    base.flags = GAFIME_LAUNCH_FLAG_GRAPH;
    base.rank.top_k = 0;
    constexpr size_t large = 1u << 24;
    if (base.combo_indices.len != large) return 1;
    std::vector<uint32_t> indices(large), ranks(large), families(large), flags(large);
    std::vector<uint64_t> ids(large);
    std::vector<float> scores(2 * large);
    GafimeResultTable out{};
    out.abi_version = GAFIME_ABI_VERSION;
    out.max_arity = 1;
    out.combo_indices = indices.data();
    out.ranks = ranks.data();
    out.families = families.data();
    out.candidate_ids = ids.data();
    out.row_flags = flags.data();
    out.metric_values = scores.data();

    const auto prepare = [&](size_t count, uint32_t width) {
        chunk.combo_count = chunk.descriptor_count = base.combo_indices.len = count;
        base.metric_ids.len = out.metric_count = width;
        out.capacity = count;
        out.row_count = out.flags = 0;
        for (size_t i = 0; i < count; ++i) {
            indices[i] = UINT32_MAX;
            ranks[i] = UINT32_MAX - 1;
            families[i] = UINT32_MAX - 2;
            flags[i] = UINT32_MAX - 3;
            ids[i] = UINT64_MAX;
            scores[2 * i] = 3.0f;
            scores[2 * i + 1] = 7.0f;
        }
    };
    const auto success = [&](const char* stage, size_t count, uint32_t width,
                             float pearson, float spearman) {
        prepare(count, width);
        const int status = execute_f32(matrix, &protocol, &out);
        std::printf("%s status=%d rows=%llu flags=%u first=%g last=%g\n", stage, status,
            static_cast<unsigned long long>(out.row_count), out.flags,
            scores[0], scores[count * width - 1]);
        if (status != GAFIME_STATUS_OK || out.row_count != count ||
            out.flags != GAFIME_RESULT_FLAG_GRAPH_REPLAYED) return false;
        for (size_t i = 0; i < count; ++i) {
            if (indices[i] != 0 || ranks[i] != i || families[i] != GAFIME_FAMILY_CONTINUOUS ||
                flags[i] != 0 || ids[i] != i || scores[i * width] != pearson ||
                (width == 2 && scores[i * width + 1] != spearman)) {
                std::fprintf(stderr, "%s incorrect row %zu\n", stage, i);
                return false;
            }
        }
        return true;
    };

    // For these 128 samples the packed Pearson launch has 2^19 blocks of 32.
    // Adding Spearman attempts 2^24 blocks of 256, rejected by the host guard
    // while the preceding legal covariance launch is being captured.
    if (!success("graph covariance", large, 1, 1.0f, 0.0f)) return 1;
    prepare(large, 2);
    if (hipDeviceSynchronize() != hipSuccess) return 1;
    const int status = execute_f32(matrix, &protocol, &out);
    // The default stream query cannot see the private nonblocking capture
    // stream. Establish device idle before mutation, without claiming that
    // this observes the private stream state at the instant of return.
    // The standalone rocm_graph_control also observes hipErrorNotReady
    // here after a discarded capture with no graph launch. Only the eager
    // probe below actually dispatches to the stream being queried.
    const auto completion = hipStreamQuery(nullptr);
    const auto query_status = hipGetLastError();
    const auto drained = hipDeviceSynchronize();
    std::printf("graph partial status=%d default=%s sync=%s rows=%llu flags=%u\n",
        status, hipGetErrorName(completion), hipGetErrorName(drained),
        static_cast<unsigned long long>(out.row_count), out.flags);
    if (status != GAFIME_STATUS_DEVICE_ERROR ||
        (completion != hipSuccess && completion != hipErrorNotReady) ||
        (query_status != hipSuccess && query_status != completion) ||
        drained != hipSuccess || out.row_count != 0 || out.flags != 0) return 1;
    for (size_t i = 0; i < large; ++i) {
        if (indices[i] != UINT32_MAX || ranks[i] != UINT32_MAX - 1 ||
            families[i] != UINT32_MAX - 2 || flags[i] != UINT32_MAX - 3 ||
            ids[i] != UINT64_MAX || scores[2 * i] != 3.0f || scores[2 * i + 1] != 7.0f) {
            std::fprintf(stderr, "graph rejection wrote row %zu\n", i);
            return 1;
        }
    }

    // 33 complete unary candidates keep packed covariance and allow cached
    // Spearman target ranks. Reset every output, including the graph flag.
    // The public flag covers initial and repeated graph launches alike.
    // It cannot distinguish a cache hit from another capture.
    if (matrix_update_target_f32(matrix, replacement, rows) != GAFIME_STATUS_OK ||
        !success("graph retry", 33, 2, -1.0f, -1.0f) ||
        !success("graph repeat", 33, 2, -1.0f, -1.0f)) return 1;

    // Distinguish stale ranks and swapped columns. Per balanced period,
    // sum(y)=40, sum(y*y)=328 and sum(x*y)=4, so Pearson is 4/sqrt(1024).
    // The sorted positions for x=+1 (0,1,6,7) and x=-1 (2,3,4,5) both
    // sum to 14. Repeating each level equally preserves zero rank covariance.
    constexpr float period[] = {2, 0, 3, 1, 5, 9, 8, 12};
    float changed[rows];
    for (uint32_t i = 0; i < rows; ++i) changed[i] = period[i % 8];
    return matrix_update_target_f32(matrix, changed, rows) == GAFIME_STATUS_OK &&
        success("graph changed", 33, 2, 0.125f, 0.0f) &&
        success("graph changed repeat", 33, 2, 0.125f, 0.0f) ? 0 : 1;
} catch (const std::bad_alloc&) {
    std::fprintf(stderr, "graph result allocation failed\n");
    return 1;
}

int exercise(GafimeGpuMatrix matrix, const std::vector<uint32_t>& combos, bool graph) {
    float x[rows], y[rows], replacement[rows];
    for (uint32_t i = 0; i < rows; ++i) {
        x[i] = i % 2 ? 1.0f : -1.0f;
        y[i] = x[i];
        replacement[i] = -x[i];
    }
    // Keep the finite pairs balanced and explicitly exclude a complete
    // unary fast path even if the precision launcher starts using one.
    y[0] = y[1] = std::numeric_limits<float>::quiet_NaN();
    if (matrix_upload_f32(matrix, x, y, rows, 1) != GAFIME_STATUS_OK) return 1;

    // At 2^24 unary descriptors the short covariance grid fits. The
    // following per-candidate Spearman launch would require 2^32 lanes.
    const uint32_t metrics[] = {GAFIME_METRIC_PEARSON, GAFIME_METRIC_SPEARMAN};
    GafimeArityChunk chunk{};
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.arity = 1;
    chunk.combo_count = chunk.descriptor_count = combos.size();
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_ROCM;
    base.max_arity = base.family_count = base.chunk_count = base.n_features = 1;
    base.n_samples = rows;
    base.combo_indices = {combos.data(), combos.size()};
    base.metric_ids = {metrics, 2};
    base.chunks = &chunk;
    base.rank.primary_metric = GAFIME_METRIC_PEARSON;
    base.rank.descending = base.rank.top_k = 1;
    GafimePrecisionLaunchProtocol protocol{};
    protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
    protocol.profile = GAFIME_PRECISION_FP32;
    protocol.base = &base;
    if (graph) return graph_recovery(matrix, protocol, base, chunk, replacement);

    GafimeResultTable result{};
    uint32_t combo = UINT32_MAX, rank = 0, family = 0, flags = 0;
    uint64_t id = UINT64_MAX;
    float scores[2] = {3.0f, 7.0f};
    result.abi_version = GAFIME_ABI_VERSION;
    result.max_arity = result.capacity = 1;
    result.metric_count = 2;
    result.combo_indices = &combo;
    result.metric_values = scores;
    result.ranks = &rank;
    result.families = &family;
    result.candidate_ids = &id;
    result.row_flags = &flags;
    // First prove that this descriptor count reaches a real covariance
    // result. A front-door rejection of both calls must fail the probe.
    base.metric_ids.len = result.metric_count = 1;
    const int positive = execute_f32(matrix, &protocol, &result);
    std::printf("covariance status=%d rows=%llu Pearson=%g\n", positive,
        static_cast<unsigned long long>(result.row_count), scores[0]);
    if (positive != GAFIME_STATUS_OK || result.row_count != 1 ||
        combo != 0 || scores[0] != 1.0f || scores[1] != 7.0f) return 1;
    base.metric_ids.len = result.metric_count = 2;
    result.row_count = 0;
    scores[0] = 3.0f;
    combo = UINT32_MAX;
    id = UINT64_MAX;
    if (hipDeviceSynchronize() != hipSuccess) return 1;
    const int status = execute_f32(matrix, &protocol, &result);
    const hipError_t completion = hipStreamQuery(nullptr);
    std::printf("partial status=%d completion=%s\n", status, hipGetErrorName(completion));
    if (completion != hipSuccess) {
        // A failing control must never race the live reader with an update.
        const auto drained = hipDeviceSynchronize();
        return drained == hipSuccess && completion == hipErrorNotReady &&
                status == GAFIME_STATUS_DEVICE_ERROR ? 2 : 1;
    }
    if (status != GAFIME_STATUS_DEVICE_ERROR || result.row_count != 0 ||
        scores[0] != 3.0f || scores[1] != 7.0f || combo != UINT32_MAX || id != UINT64_MAX) {
        return 1;
    }

    if (matrix_update_target_f32(matrix, replacement, rows) != GAFIME_STATUS_OK) return 1;
    chunk.combo_count = chunk.descriptor_count = base.combo_indices.len = 1;
    const int retry = execute_f32(matrix, &protocol, &result);
    std::printf("retry status=%d rows=%llu Pearson=%g Spearman=%g\n", retry,
        static_cast<unsigned long long>(result.row_count), scores[0], scores[1]);
    return retry == GAFIME_STATUS_OK && result.row_count == 1 && combo == 0 &&
        scores[0] == -1.0f && scores[1] == -1.0f ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    const bool graph = argc == 2 && std::strcmp(argv[1], "--graph") == 0;
    if (argc != 1 && !graph) {
        std::fprintf(stderr, "usage: %s [--graph]\n", argv[0]);
        return 1;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;
    const std::vector<uint32_t> combos(1u << 24, 0);
    GafimePrecisionMatrixDesc desc{};
    desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
    desc.profile = GAFIME_PRECISION_FP32;
    desc.dtype = GAFIME_DTYPE_F32;
    desc.layout = GAFIME_MATRIX_ROW_MAJOR;
    desc.rows = rows;
    desc.cols = desc.row_stride = 1;
    desc.bytes = sizeof(float) * rows;
    GafimeGpuMatrix matrix{};
    if (matrix_alloc(0, &desc, &matrix) != GAFIME_STATUS_OK) return 1;
    const int result = exercise(matrix, combos, graph);
    return matrix_free(matrix) == GAFIME_STATUS_OK ? result : 1;
}
