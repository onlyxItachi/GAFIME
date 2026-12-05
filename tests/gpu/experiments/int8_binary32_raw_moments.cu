// Standalone exact-grid moments with CUDA Graph replay and native ABI control.
#include "int8_sliced_dot_kernels.cuh"

#include "precision_abi_smoke_adapter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

using namespace int8_dot_experiment;

constexpr Shape kShape{517, 3, 2};
constexpr unsigned kFraction = 34;
static_assert(kPlanes<kFraction> == 5);

struct VectorMoments {
    long long sum;
    Wide squared_sum;
};

struct Moments {
    double covariance_sum;
    double variance_x_sum;
    double variance_y_sum;
    double pearson;
};

__global__ void row_moments(const float* input, Shape shape, const unsigned* invalid,
                             VectorMoments* partials) {
    if (*invalid != 0) return;
    const unsigned vectors = shape.candidates + shape.targets;
    const unsigned vector = blockIdx.x % vectors;
    const unsigned row = (blockIdx.x / vectors) * kChunk + threadIdx.x;
    const long long fixed = row < shape.rows
        ? __double2ll_rn(static_cast<double>(input[vector * shape.rows + row]) * 0x1p34) : 0;

    __shared__ VectorMoments local[kChunk];
    local[threadIdx.x] = {fixed, Wide(fixed) * fixed};
    __syncthreads();
    for (unsigned stride = kChunk / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            local[threadIdx.x].sum += local[threadIdx.x + stride].sum;
            local[threadIdx.x].squared_sum += local[threadIdx.x + stride].squared_sum;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = local[0];
}

__global__ void merge_row_moments(const VectorMoments* partials, unsigned chunks, unsigned vectors,
                                   const unsigned* invalid, VectorMoments* moments) {
    const unsigned vector = blockIdx.x * blockDim.x + threadIdx.x;
    if (vector >= vectors || *invalid != 0) return;
    VectorMoments result{};
    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
        const auto& partial = partials[chunk * vectors + vector];
        result.sum += partial.sum;
        result.squared_sum += partial.squared_sum;
    }
    moments[vector] = result;
}

__global__ void finalize_moments(const Wide* dots, const VectorMoments* vector_moments,
                                 Shape shape, unsigned chunks, const unsigned* invalid,
                                 Moments* output) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned cells = shape.candidates * shape.targets;
    if (cell >= cells) return;
    if (*invalid != 0) {
        // Always overwrite a previous graph result before making rejection observable.
        output[cell] = {NAN, NAN, NAN, NAN};
        return;
    }

    Wide dot = 0;
    for (unsigned chunk = 0; chunk < chunks; ++chunk) dot += dots[chunk * cells + cell];
    const auto x = vector_moments[cell / shape.targets];
    const auto y = vector_moments[shape.candidates + cell % shape.targets];
    const Wide rows = shape.rows;
    const Wide cov = rows * dot - Wide(x.sum) * y.sum;
    const Wide var_x = rows * x.squared_sum - Wide(x.sum) * x.sum;
    const Wide var_y = rows * y.squared_sum - Wide(y.sum) * y.sum;

    const double covariance = static_cast<double>(cov);
    const double xx = static_cast<double>(var_x);
    const double yy = static_cast<double>(var_y);
    const double scale = 0x1p-68 / shape.rows;
    const double pearson = var_x == 0 || var_y == 0 ? 0.0
        : fmax(-1.0, fmin(1.0, covariance / sqrt(xx * yy)));
    output[cell] = {covariance * scale, xx * scale, yy * scale, pearson};
}

class GraphStream {
  public:
    GraphStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~GraphStream() {
        static_cast<void>(cudaStreamSynchronize(stream));
        if (exec != nullptr) static_cast<void>(cudaGraphExecDestroy(exec));
        if (graph != nullptr) static_cast<void>(cudaGraphDestroy(graph));
        static_cast<void>(cudaStreamDestroy(stream));
    }
    GraphStream(const GraphStream&) = delete;
    GraphStream& operator=(const GraphStream&) = delete;

    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

struct RunResult {
    bool valid = false;
    std::array<Moments, kShape.candidates * kShape.targets> cells{};
};

class MomentRunner {
  public:
    RunResult execute(const std::vector<float>& input, bool graph) {
        checked_shape(kShape, input.size());
        if (graph && stream_.exec == nullptr) capture();
        CUDA_CHECK(cudaMemcpyAsync(input_.get(), input.data(), input_.bytes(),
                                   cudaMemcpyHostToDevice, stream_.stream));
        try {
            if (graph) CUDA_CHECK(cudaGraphLaunch(stream_.exec, stream_.stream));
            else enqueue();
            CUDA_CHECK(cudaStreamSynchronize(stream_.stream));
        } catch (...) {
            static_cast<void>(cudaStreamSynchronize(stream_.stream));
            throw;
        }
        RunResult result;
        unsigned invalid = 0;
        CUDA_CHECK(cudaMemcpy(&invalid, invalid_.get(), sizeof(invalid), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(result.cells.data(), output_.get(), output_.bytes(),
                              cudaMemcpyDeviceToHost));
        result.valid = invalid == 0;
        return result;
    }

  private:
    static constexpr unsigned kChunks = div_ceil(kShape.rows, kChunk);
    static constexpr unsigned kVectors = kShape.candidates + kShape.targets;
    static constexpr unsigned kCells = kShape.candidates * kShape.targets;
    static constexpr unsigned kStride = kChunks * kChunk / 4;

    void enqueue() {
        const auto stream = stream_.stream;
        CUDA_CHECK(cudaMemsetAsync(invalid_.get(), 0, invalid_.bytes(), stream));
        split_inputs<kFraction><<<div_ceil(kVectors * kStride, kThreads), kThreads, 0, stream>>>(
            input_.get(), kShape.rows, kVectors, kStride, false, invalid_.get(), packed_.get());
        CUDA_CHECK(cudaGetLastError());

        constexpr unsigned tasks =
            kChunks * div_ceil(kShape.candidates, 16) * div_ceil(kShape.targets, 8);
        mma_partials<kPlanes<kFraction>, true><<<
            div_ceil(tasks, kThreads / kWarp), kThreads, 0, stream>>>(
            packed_.get(), kShape, kStride, tasks, invalid_.get(), dot_partials_.get());
        CUDA_CHECK(cudaGetLastError());

        row_moments<<<kChunks * kVectors, kChunk, 0, stream>>>(
            input_.get(), kShape, invalid_.get(), row_partials_.get());
        CUDA_CHECK(cudaGetLastError());
        merge_row_moments<<<div_ceil(kVectors, kThreads), kThreads, 0, stream>>>(
            row_partials_.get(), kChunks, kVectors, invalid_.get(), row_totals_.get());
        CUDA_CHECK(cudaGetLastError());
        finalize_moments<<<div_ceil(kCells, kThreads), kThreads, 0, stream>>>(
            dot_partials_.get(), row_totals_.get(), kShape, kChunks, invalid_.get(), output_.get());
        CUDA_CHECK(cudaGetLastError());
    }

    void capture() {
        CUDA_CHECK(cudaStreamBeginCapture(stream_.stream, cudaStreamCaptureModeThreadLocal));
        try {
            enqueue();
        } catch (...) {
            static_cast<void>(cudaStreamEndCapture(stream_.stream, &stream_.graph));
            throw;
        }
        CUDA_CHECK(cudaStreamEndCapture(stream_.stream, &stream_.graph));
        CUDA_CHECK(cudaGraphInstantiate(&stream_.exec, stream_.graph, 0));
    }

    DeviceBuffer<float> input_{kShape.rows * kVectors};
    DeviceBuffer<std::uint32_t> packed_{kPlanes<kFraction> * kVectors * kStride};
    DeviceBuffer<Wide> dot_partials_{kChunks * kCells};
    DeviceBuffer<VectorMoments> row_partials_{kChunks * kVectors};
    DeviceBuffer<VectorMoments> row_totals_{kVectors};
    DeviceBuffer<unsigned> invalid_{1};
    DeviceBuffer<Moments> output_{kCells};
    GraphStream stream_;
};

void require(bool condition, const char* operation) {
    if (!condition) throw std::runtime_error(operation);
}

void native_check(int status, const char* operation) {
    if (status != GAFIME_STATUS_OK) {
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
    }
}

std::vector<float> raw_inputs(bool nearly_constant) {
    std::vector<float> input(kShape.rows * kShape.vectors());
    for (unsigned row = 0; row < kShape.rows; ++row) {
        const unsigned trend = (row % 101) * 43;
        float x = static_cast<float>(3100 + trend) / 10'000.0F;
        float y = static_cast<float>(3100 + trend + (row % 7) * 11) / 10'000.0F;
        if (nearly_constant) {
            x = 0.5F + static_cast<float>(static_cast<int>(row % 7) - 3) * 0x1p-24F;
            y = 0.7F - static_cast<float>(static_cast<int>(row % 7) - 3) * 0x1p-24F;
        }
        input[row] = x;
        input[kShape.rows + row] = -x;
        input[2 * kShape.rows + row] = 0.3F;
        input[3 * kShape.rows + row] = y;
        input[4 * kShape.rows + row] = 0.7F;
    }
    return input;
}

Moments reference(const float* x, const float* y) {
    long double mean_x = 0;
    long double mean_y = 0;
    for (unsigned row = 0; row < kShape.rows; ++row) {
        mean_x += x[row];
        mean_y += y[row];
    }
    mean_x /= kShape.rows;
    mean_y /= kShape.rows;
    long double xy = 0;
    long double xx = 0;
    long double yy = 0;
    for (unsigned row = 0; row < kShape.rows; ++row) {
        const long double dx = x[row] - mean_x;
        const long double dy = y[row] - mean_y;
        xy += dx * dy;
        xx += dx * dx;
        yy += dy * dy;
    }
    const long double r = xx == 0 || yy == 0 ? 0 : xy / std::sqrt(xx * yy);
    return {static_cast<double>(xy), static_cast<double>(xx),
            static_cast<double>(yy), static_cast<double>(r)};
}

using Scores = std::array<double, kShape.candidates>;

class NativeMatrix {
  public:
    explicit NativeMatrix(const GafimeNumericMatrixDesc& desc) {
        native_check(gafime_gpu_matrix_alloc_v2(0, &desc, &handle), "native allocation");
    }
    ~NativeMatrix() { static_cast<void>(gafime_gpu_matrix_free_v2(handle)); }
    NativeMatrix(const NativeMatrix&) = delete;
    NativeMatrix& operator=(const NativeMatrix&) = delete;

    GafimeGpuMatrix handle = nullptr;
};

Scores native_pearson(const std::vector<float>& raw, unsigned target_index, bool graph) {
    using namespace gafime_precision_smoke;
    const auto route = route_for_profile(GAFIME_PRECISION_MIXED);
    std::vector<float> features(kShape.rows * kShape.candidates);
    for (unsigned row = 0; row < kShape.rows; ++row) {
        for (unsigned col = 0; col < kShape.candidates; ++col) {
            features[row * kShape.candidates + col] = raw[col * kShape.rows + row];
        }
    }
    const auto* target = raw.data() + (kShape.candidates + target_index) * kShape.rows;
    const GafimeNumericMatrixDesc desc{
        GAFIME_PRECISION_ABI_VERSION, sizeof(GafimeNumericMatrixDesc), route,
        GAFIME_MATRIX_ROW_MAJOR, 0, kShape.rows, kShape.candidates, kShape.candidates,
        features.size() * sizeof(float), {}
    };
    NativeMatrix matrix(desc);
    const auto x = const_view(GAFIME_DTYPE_F32, features.data(), features.size());
    const auto y = const_view(GAFIME_DTYPE_F32, target, kShape.rows);
    native_check(gafime_gpu_matrix_upload_v2(matrix.handle, &route, &x, &y,
                                             kShape.rows, kShape.candidates),
                 "native upload");

    const uint32_t columns[kShape.candidates] = {0, 1, 2};
    const uint32_t metric = GAFIME_METRIC_PEARSON;
    GafimeArityChunk chunk{};
    chunk.arity = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.combo_count = kShape.candidates;
    chunk.descriptor_count = kShape.candidates;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_CUDA;
    base.flags = graph ? GAFIME_LAUNCH_FLAG_GRAPH | GAFIME_LAUNCH_FLAG_IMMUTABLE_PROTOCOL : 0U;
    base.reserved[GAFIME_LAUNCH_PROTOCOL_DESCRIPTOR_GENERATION_SLOT] = graph ? 1 : 0;
    base.max_arity = 1;
    base.n_samples = kShape.rows;
    base.n_features = kShape.candidates;
    base.family_count = 1;
    base.combo_indices = {columns, kShape.candidates};
    base.metric_ids = {&metric, 1};
    base.chunks = &chunk;
    base.chunk_count = 1;
    const GafimeNumericLaunchProtocol protocol{
        GAFIME_PRECISION_ABI_VERSION, sizeof(GafimeNumericLaunchProtocol), route, &base, {}
    };

    uint32_t results_cols[kShape.candidates]{};
    uint32_t ranks[kShape.candidates]{};
    uint32_t families[kShape.candidates]{};
    uint64_t ids[kShape.candidates]{};
    uint32_t row_flags[kShape.candidates]{};
    Scores scores{};
    GafimeNumericResultTable results{};
    results.abi_version = GAFIME_PRECISION_ABI_VERSION;
    results.struct_size = sizeof(results);
    results.max_arity = 1;
    results.metric_count = 1;
    results.capacity = kShape.candidates;
    results.combo_indices = results_cols;
    results.metric_values = mutable_view(GAFIME_DTYPE_F64, scores.data(), scores.size());
    results.ranks = ranks;
    results.families = families;
    results.candidate_ids = ids;
    results.row_flags = row_flags;

    for (unsigned replay = 0; replay < (graph ? 2U : 1U); ++replay) {
        native_check(gafime_gpu_execute_v2(matrix.handle, &protocol, &results), "native Pearson");
        require(results.row_count == kShape.candidates, "unexpected native result count");
        require(((results.flags & GAFIME_RESULT_FLAG_GRAPH_REPLAYED) != 0) == graph,
                "native graph replay flag did not match the requested boundary");
    }
    Scores ordered{};
    bool present[kShape.candidates]{};
    for (unsigned i = 0; i < kShape.candidates; ++i) {
        const unsigned column = results_cols[i];
        require(column < kShape.candidates && !present[column], "unexpected native candidate");
        present[column] = true;
        ordered[column] = scores[i];
    }
    return ordered;
}

void check_sum(double actual, double expected) {
    if (expected == 0) {
        require(actual == 0 && !std::signbit(actual), "positive-zero centered moment not preserved");
    } else {
        require(std::isfinite(actual) && std::abs(actual - expected) <= 5e-12 * std::abs(expected),
                "centered sum exceeds wide-reference bound");
    }
}

bool same_bits(double x, double y) {
    return std::bit_cast<uint64_t>(x) == std::bit_cast<uint64_t>(y);
}

void compare_valid(MomentRunner& runner, const std::vector<float>& input, bool nearly_constant) {
    const auto graph = runner.execute(input, true);
    const auto plain = runner.execute(input, false);
    require(plain.valid && graph.valid, "eligible raw fixture was rejected");
    double max_native_delta = 0;
    for (unsigned target = 0; target < kShape.targets; ++target) {
        const auto native_plain = native_pearson(input, target, false);
        const auto native_graph = native_pearson(input, target, true);
        for (unsigned col = 0; col < kShape.candidates; ++col) {
            const auto& x = plain.cells[col * kShape.targets + target];
            const auto& y = graph.cells[col * kShape.targets + target];
            const auto oracle = reference(input.data() + col * kShape.rows,
                input.data() + (kShape.candidates + target) * kShape.rows);
            require(same_bits(x.covariance_sum, y.covariance_sum) &&
                        same_bits(x.variance_x_sum, y.variance_x_sum) &&
                        same_bits(x.variance_y_sum, y.variance_y_sum) && same_bits(x.pearson, y.pearson),
                    "raw graph and direct moments differ");
            check_sum(x.covariance_sum, oracle.covariance_sum);
            check_sum(x.variance_x_sum, oracle.variance_x_sum);
            check_sum(x.variance_y_sum, oracle.variance_y_sum);
            check_sum(x.pearson, oracle.pearson);
            for (const double score : {native_plain[col], native_graph[col]}) {
                require(std::isfinite(score) && std::abs(score - x.pearson) <= 2e-12,
                        "native mixed Pearson exceeded comparison tolerance");
                max_native_delta = std::max(max_native_delta, std::abs(score - x.pearson));
            }
        }
    }
    const auto positive = nearly_constant ? graph.cells[kShape.targets] : graph.cells[0];
    const auto negative = nearly_constant ? graph.cells[0] : graph.cells[kShape.targets];
    require(positive.covariance_sum > 0 && negative.covariance_sum < 0,
            "signed fixture lost covariance coverage");
    std::printf("%s,%u,%u,%u,%.9e,pass\n", nearly_constant ? "nearly-constant" : "decimal",
                kShape.rows, kShape.candidates, kShape.targets, max_native_delta);
}

void check_rejected_replay(MomentRunner& runner) {
    auto input = raw_inputs(false);
    input[0] = 0.000001F;  // In range but off the exact Q34 grid.
    const auto rejected = runner.execute(input, true);
    require(!rejected.valid, "raw graph admitted an off-grid operand");
    for (const auto& cell : rejected.cells) {
        require(std::isnan(cell.covariance_sum) && std::isnan(cell.variance_x_sum) &&
                    std::isnan(cell.variance_y_sum) && std::isnan(cell.pearson),
                "rejected graph replay exposed stale result data");
    }

    const auto native = native_pearson(input, 0, false);
    for (unsigned col = 0; col < kShape.candidates; ++col) {
        const auto oracle = reference(input.data() + col * kShape.rows,
                                      input.data() + kShape.candidates * kShape.rows);
        require(std::isfinite(native[col]) && std::abs(native[col] - oracle.pearson) <= 2e-12,
                "separate native fallback did not score the original input");
    }
    std::puts("rejected-capture-and-separate-native-fallback,pass");
}

}  // namespace

int main() {
    try {
        require(has_int8_mma(), "raw moments require an Ampere-or-newer device and image");
        MomentRunner runner;
        compare_valid(runner, raw_inputs(false), false);
        check_rejected_replay(runner);
        compare_valid(runner, raw_inputs(true), true);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
