// Public mixed ABI 1.1 observed scoring, not a significance call.
// See cuda_observed_marker.py for the kernel-level replay check.
#include "precision_abi_smoke_adapter.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {
using namespace gafime_precision_smoke;
constexpr uint32_t rows = 512, cols = 2;

bool exercise(GafimeGpuMatrix matrix) {
    // Two balanced independent axes. Negating the first reverses its two
    // tie groups. All raw rank moments are exact in the mixed reduction.
    float x[rows * cols], y[rows];
    for (uint32_t i = 0; i < rows; ++i) {
        x[2 * i] = (i & 1) ? 1.0f : -1.0f;
        x[2 * i + 1] = (i & 2) ? 1.0f : -1.0f;
        y[i] = -x[2 * i];
    }
    if (matrix_upload_f32(matrix, x, y, rows, cols) != GAFIME_STATUS_OK) return false;

    const uint32_t combos[]{0, 1}, metric = GAFIME_METRIC_SPEARMAN;
    GafimeArityChunk chunk{};
    chunk.arity = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.descriptor_count = chunk.combo_count = cols;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_CUDA;
    base.n_samples = rows;
    base.n_features = cols;
    base.family_count = base.max_arity = base.chunk_count = 1;
    base.combo_indices = {combos, cols};
    base.metric_ids = {&metric, 1};
    base.chunks = &chunk;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = 7;
    GafimePrecisionLaunchProtocol protocol{};
    protocol.abi_version = GAFIME_PRECISION_ABI_VERSION;
    protocol.profile = GAFIME_PRECISION_MIXED;
    protocol.base = &base;

    for (uint32_t marker : {0u, 1u, 0u}) {
        base.permutations.permutation_count = marker;
        for (bool graph : {false, true, true}) {
            base.flags = GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL |
                (graph ? GAFIME_LAUNCH_FLAG_GRAPH : 0u);
            double values[cols]{9, 9};
            uint64_t ids[cols]{9, 9};
            uint32_t indices[cols]{9, 9}, ranks[cols]{9, 9};
            uint32_t families[cols]{9, 9}, flags[cols]{9, 9};
            GafimeResultTableF64 result{};
            result.abi_version = GAFIME_PRECISION_ABI_VERSION;
            result.max_arity = result.metric_count = 1;
            result.capacity = cols;
            result.combo_indices = indices;
            result.metric_values = values;
            result.ranks = ranks;
            result.families = families;
            result.candidate_ids = ids;
            result.row_flags = flags;
            const int status = execute_f64(matrix, &protocol, &result);
            if (status != GAFIME_STATUS_OK || result.row_count != cols ||
                result.flags != (graph ? GAFIME_RESULT_FLAG_GRAPH_REPLAYED : 0u)) {
                std::fprintf(stderr, "marker=%u graph=%d status=%d rows=%llu flags=%u\n",
                             marker, graph, status, static_cast<unsigned long long>(result.row_count),
                             result.flags);
                return false;
            }
            for (uint32_t i = 0; i < cols; ++i) {
                const double expected = i == 0 ? -1.0 : 0.0;
                if (indices[i] != i || ranks[i] != i || ids[i] != i ||
                    families[i] != chunk.family || flags[i] != 0 ||
                    std::bit_cast<uint64_t>(values[i]) != std::bit_cast<uint64_t>(expected)) {
                    std::fprintf(stderr, "marker=%u graph=%d invalid row=%u score=%a expected=%a\n",
                                 marker, graph, i, values[i], expected);
                    return false;
                }
            }
            std::printf("observed marker=%u graph=%u scores=%a,%a\n", marker,
                        result.flags, values[0], values[1]);
        }
    }
    return true;
}
}  // namespace

int main() {
    GafimeGpuDeviceInfo device{};
    GafimeGpuGraphCapability graph{};
    if (gafime_gpu_device_info(0, &device) != GAFIME_STATUS_OK ||
        device.backend_kind != GAFIME_BACKEND_CUDA ||
        !(device.flags & GAFIME_GPU_DEVICE_FLAG_DESCRIPTOR_GENERATION) ||
        gafime_gpu_graph_capability(0, &graph) != GAFIME_STATUS_OK ||
        graph.graph_mode != GAFIME_GRAPH_STREAM_CAPTURE) return 1;
    GafimePrecisionMatrixDesc desc{};
    desc.abi_version = GAFIME_PRECISION_ABI_VERSION;
    desc.profile = GAFIME_PRECISION_MIXED;
    desc.dtype = GAFIME_DTYPE_F32;
    desc.layout = GAFIME_MATRIX_ROW_MAJOR;
    desc.rows = rows;
    desc.row_stride = desc.cols = cols;
    desc.bytes = rows * cols * sizeof(float);
    GafimeGpuMatrix matrix{};
    if (matrix_alloc(0, &desc, &matrix) != GAFIME_STATUS_OK) return 1;
    const bool ok = exercise(matrix);
    return matrix_free(matrix) == GAFIME_STATUS_OK && ok ? 0 : 1;
}
