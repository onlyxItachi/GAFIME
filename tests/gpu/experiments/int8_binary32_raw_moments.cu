// Standalone exact-grid moments with CUDA Graph replay and native ABI control.
#include "int8_sliced_dot_kernels.cuh"

#include "precision_abi_smoke_adapter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {

using namespace int8_dot_experiment;

constexpr Shape kShape{517, 3, 2};
constexpr unsigned kFraction = 34;
constexpr unsigned kExtended = 41;
static_assert(kPlanes<kFraction> == 5 && kPlanes<kExtended> == 6);
// For Q41 the vector sum has magnitude at most 2^58. The largest centered
// numerator is bounded by 2 n^2 2^82 <= 2^117, even before cancellation.
static_assert(kMaxRows <= (1U << 17) && kExtended <= 41);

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

template <unsigned Threads>
__device__ VectorMoments reduce_vector_block(VectorMoments value) {
    __shared__ VectorMoments local[Threads];
    local[threadIdx.x] = value;
    __syncthreads();
    for (unsigned stride = Threads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            local[threadIdx.x].sum += local[threadIdx.x + stride].sum;
            local[threadIdx.x].squared_sum += local[threadIdx.x + stride].squared_sum;
        }
        __syncthreads();
    }
    return local[0];
}

constexpr unsigned kWordRows = 4;
constexpr unsigned kWordsPerChunk = kChunk / kWordRows;

// A power-of-two envelope per vector extends Q34 to heterogeneous units.
// Positive finite IEEE binary32 bit patterns sort in magnitude order.
// Reserve a whole block per slab, then one atomic max per warp.
__global__ void vector_peaks(const float* input, unsigned rows, unsigned* peaks) {
    unsigned peak = 0;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += blockDim.x * gridDim.x) {
        peak = max(peak, __float_as_uint(input[blockIdx.y * rows + row]) & 0x7fffffffU);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        peak = max(peak, __shfl_down_sync(0xffffffffU, peak, offset));
    }
    if (threadIdx.x % kWarp == 0) atomicMax(peaks + blockIdx.y, peak);
}

// Return e with 2^(e-1) < peak <= 2^e, including subnormal input.
// A nonfinite vector fails fixed_input during packing, before any MMA.
__device__ int envelope(unsigned bits) {
    if (bits == 0 || bits >= 0x7f800000U) return 0;
    int exponent;
    const float significand = frexpf(__uint_as_float(bits), &exponent);
    return exponent - (significand == 0.5F);
}

// Each block owns one vector chunk. The threads write the same packed words
// as split_inputs and retain the already decoded integers for row statistics.
template <unsigned Fraction>
__global__ void pack_and_reduce_rows(const float* input, Shape shape, unsigned stride,
    unsigned* invalid, std::uint32_t* packed, VectorMoments* partials, const unsigned* peaks) {
    const unsigned vectors = shape.candidates + shape.targets;
    const unsigned vector = blockIdx.x % vectors;
    const unsigned word = (blockIdx.x / vectors) * kWordsPerChunk + threadIdx.x;
    const unsigned first = word * kWordRows;
    std::uint32_t digits[kPlanes<Fraction>]{};
    VectorMoments value{};
    const int shift = peaks ? envelope(peaks[vector]) : 0;
    bool rejected = false;
    for (unsigned byte = 0; byte < kWordRows && first + byte < shape.rows; ++byte) {
        long long fixed = 0;
        const double raw = input[vector * shape.rows + first + byte];
        const double scaled = peaks ? ldexp(raw, -shift) : raw;
        if (!fixed_input<Fraction>(scaled, false, fixed)) {
            rejected = true;
            continue;
        }
        pack_fixed(fixed, byte, digits);
        value.sum += fixed;
        value.squared_sum += Wide(fixed) * fixed;
    }
    if (rejected) atomicOr(invalid, 1U);
#pragma unroll
    for (unsigned plane = 0; plane < kPlanes<Fraction>; ++plane) {
        packed[(plane * vectors + vector) * stride + word] = digits[plane];
    }
    const auto reduced = reduce_vector_block<kWordsPerChunk>(value);
    if (threadIdx.x == 0) partials[blockIdx.x] = reduced;
}

__global__ void row_moments(const float* input, Shape shape, const unsigned* invalid,
                             VectorMoments* partials) {
    if (*invalid != 0) return;
    const unsigned vectors = shape.candidates + shape.targets;
    const unsigned vector = blockIdx.x % vectors;
    const unsigned row = (blockIdx.x / vectors) * kChunk + threadIdx.x;
    const long long fixed = row < shape.rows
        ? __double2ll_rn(static_cast<double>(input[vector * shape.rows + row]) * 0x1p34) : 0;

    const auto reduced = reduce_vector_block<kChunk>({fixed, Wide(fixed) * fixed});
    if (threadIdx.x == 0) partials[blockIdx.x] = reduced;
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

template <unsigned Fraction>
__global__ void finalize_moments(const Wide* dots, const VectorMoments* vector_moments,
                                 Shape shape, unsigned chunks, const unsigned* invalid,
                                 Moments* output, const unsigned* peaks) {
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
    constexpr double unit = 1.0 / (1ULL << Fraction);
    const double scale = (unit * unit) / shape.rows;
    const double pearson = var_x == 0 || var_y == 0 ? 0.0
        : fmax(-1.0, fmin(1.0, covariance / sqrt(xx * yy)));
    const int ex = peaks ? envelope(peaks[cell / shape.targets]) : 0;
    const int ey = peaks ? envelope(peaks[shape.candidates + cell % shape.targets]) : 0;
    output[cell] = {ldexp(covariance * scale, ex + ey), ldexp(xx * scale, 2 * ex),
                    ldexp(yy * scale, 2 * ey), pearson};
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

template <unsigned Cells>
struct RunResult {
    bool valid = false;
    std::array<Moments, Cells> cells{};
};

class GraphEvent {
  public:
    GraphEvent() { CUDA_CHECK(cudaEventCreate(&event)); }
    ~GraphEvent() { static_cast<void>(cudaEventDestroy(event)); }
    GraphEvent(const GraphEvent&) = delete;
    GraphEvent& operator=(const GraphEvent&) = delete;

    cudaEvent_t event = nullptr;
};

struct GraphTiming {
    float device_ms;
    double wall_ms;
};

template <unsigned Rows, unsigned Candidates, unsigned Targets, unsigned Fraction = kFraction>
class MomentRunner {
    static_assert(Fraction == kFraction || Fraction == kExtended);
    static constexpr Shape kWorkShape{Rows, Candidates, Targets};
    static constexpr unsigned kChunks = div_ceil(Rows, kChunk);
    static constexpr unsigned kVectors = Candidates + Targets;
    static constexpr unsigned kCells = Candidates * Targets;
    static constexpr unsigned kStride = kChunks * kWordsPerChunk;
    static_assert(Rows > 0 && Rows <= kMaxRows && Candidates > 0 && Candidates <= kMaxCandidates &&
                  Targets > 0 && Targets <= kMaxTargets);

  public:
    explicit MomentRunner(bool fused, bool scaled = false) : fused_(fused), peaks_(scaled ? kVectors : 0) {
        if (Fraction == kExtended && !scaled) throw std::invalid_argument("Q41 requires scaling");
        if (scaled && !fused) throw std::invalid_argument("scaling requires fused packing");
    }

    RunResult<kCells> execute(const std::vector<float>& input, bool graph) {
        checked_shape(kWorkShape, input.size());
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
        RunResult<kCells> result;
        unsigned invalid = 0;
        CUDA_CHECK(cudaMemcpy(&invalid, invalid_.get(), sizeof(invalid), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(result.cells.data(), output_.get(), output_.bytes(),
                              cudaMemcpyDeviceToHost));
        result.valid = invalid == 0;
        return result;
    }

    GraphTiming time_replay(const GraphEvent& start, const GraphEvent& stop, unsigned iterations) {
        if (stream_.exec == nullptr || iterations == 0) throw std::logic_error("graph is not ready");
        const auto wall = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(start.event, stream_.stream));
        for (unsigned i = 0; i < iterations; ++i) {
            CUDA_CHECK(cudaGraphLaunch(stream_.exec, stream_.stream));
        }
        CUDA_CHECK(cudaEventRecord(stop.event, stream_.stream));
        CUDA_CHECK(cudaEventSynchronize(stop.event));
        const auto elapsed = std::chrono::steady_clock::now() - wall;
        float device_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&device_ms, start.event, stop.event));
        return {device_ms / iterations, std::chrono::duration<double, std::milli>(elapsed).count() / iterations};
    }

    std::size_t scratch_bytes() const {
        return packed_.bytes() + dot_partials_.bytes() + row_partials_.bytes() + row_totals_.bytes() +
               invalid_.bytes() + peaks_.bytes();
    }

  private:
    void enqueue() {
        const auto stream = stream_.stream;
        CUDA_CHECK(cudaMemsetAsync(invalid_.get(), 0, invalid_.bytes(), stream));
        if (peaks_.get()) {
            CUDA_CHECK(cudaMemsetAsync(peaks_.get(), 0, peaks_.bytes(), stream));
            vector_peaks<<<dim3(kChunks, kVectors), kChunk, 0, stream>>>(input_.get(), Rows, peaks_.get());
            CUDA_CHECK(cudaGetLastError());
        }
        if (fused_) {
            pack_and_reduce_rows<Fraction><<<kChunks * kVectors, kWordsPerChunk, 0, stream>>>(
                input_.get(), kWorkShape, kStride, invalid_.get(), packed_.get(), row_partials_.get(), peaks_.get());
        } else {
            split_inputs<kFraction><<<div_ceil(kVectors * kStride, kThreads), kThreads, 0, stream>>>(
                input_.get(), Rows, kVectors, kStride, false, invalid_.get(), packed_.get());
        }
        CUDA_CHECK(cudaGetLastError());

        constexpr unsigned tasks = kChunks * div_ceil(Candidates, 16) * div_ceil(Targets, 8);
        mma_partials<kPlanes<Fraction>, true><<<
            div_ceil(tasks, kThreads / kWarp), kThreads, 0, stream>>>(
            packed_.get(), kWorkShape, kStride, tasks, invalid_.get(), dot_partials_.get());
        CUDA_CHECK(cudaGetLastError());

        if (!fused_) {
            row_moments<<<kChunks * kVectors, kChunk, 0, stream>>>(
                input_.get(), kWorkShape, invalid_.get(), row_partials_.get());
            CUDA_CHECK(cudaGetLastError());
        }
        merge_row_moments<<<div_ceil(kVectors, kThreads), kThreads, 0, stream>>>(
            row_partials_.get(), kChunks, kVectors, invalid_.get(), row_totals_.get());
        CUDA_CHECK(cudaGetLastError());
        finalize_moments<Fraction><<<div_ceil(kCells, kThreads), kThreads, 0, stream>>>(
            dot_partials_.get(), row_totals_.get(), kWorkShape, kChunks, invalid_.get(), output_.get(), peaks_.get());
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

    bool fused_;
    DeviceBuffer<unsigned> peaks_;
    DeviceBuffer<float> input_{Rows * kVectors};
    DeviceBuffer<std::uint32_t> packed_{kPlanes<Fraction> * kVectors * kStride};
    DeviceBuffer<Wide> dot_partials_{kChunks * kCells};
    DeviceBuffer<VectorMoments> row_partials_{kChunks * kVectors};
    DeviceBuffer<VectorMoments> row_totals_{kVectors};
    DeviceBuffer<unsigned> invalid_{1};
    DeviceBuffer<Moments> output_{kCells};
    GraphStream stream_;
};

using FixtureRunner = MomentRunner<kShape.rows, kShape.candidates, kShape.targets>;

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

Moments reference(const float* x, const float* y, unsigned rows = kShape.rows) {
    long double mean_x = 0;
    long double mean_y = 0;
    for (unsigned row = 0; row < rows; ++row) {
        mean_x += x[row];
        mean_y += y[row];
    }
    mean_x /= rows;
    mean_y /= rows;
    long double xy = 0;
    long double xx = 0;
    long double yy = 0;
    for (unsigned row = 0; row < rows; ++row) {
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

void require_same(const Moments& x, const Moments& y) {
    require(same_bits(x.covariance_sum, y.covariance_sum) && same_bits(x.variance_x_sum, y.variance_x_sum) &&
                same_bits(x.variance_y_sum, y.variance_y_sum) && same_bits(x.pearson, y.pearson),
            "raw moments differ across experiment routes");
}

void compare_valid(FixtureRunner& separate, FixtureRunner& fused,
                   const std::vector<float>& input, bool nearly_constant) {
    const auto graph = separate.execute(input, true);
    const auto fused_graph = fused.execute(input, true);
    const auto plain = separate.execute(input, false);
    const auto fused_plain = fused.execute(input, false);
    require(plain.valid && graph.valid && fused_graph.valid && fused_plain.valid,
            "eligible raw fixture was rejected");
    double max_native_delta = 0;
    for (unsigned target = 0; target < kShape.targets; ++target) {
        const auto native_plain = native_pearson(input, target, false);
        const auto native_graph = native_pearson(input, target, true);
        for (unsigned col = 0; col < kShape.candidates; ++col) {
            const unsigned cell = col * kShape.targets + target;
            const auto& x = plain.cells[cell];
            const auto oracle = reference(input.data() + col * kShape.rows,
                input.data() + (kShape.candidates + target) * kShape.rows);
            require_same(x, graph.cells[cell]);
            require_same(x, fused_graph.cells[cell]);
            require_same(x, fused_plain.cells[cell]);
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

void check_rejected_replay(FixtureRunner& separate, FixtureRunner& fused) {
    auto input = raw_inputs(false);
    input[0] = 0.000001F;  // In range but off the exact Q34 grid.
    for (const auto& rejected : {separate.execute(input, true), fused.execute(input, true)}) {
        require(!rejected.valid, "raw graph admitted an off-grid operand");
        for (const auto& cell : rejected.cells) {
            require(std::isnan(cell.covariance_sum) && std::isnan(cell.variance_x_sum) &&
                        std::isnan(cell.variance_y_sum) && std::isnan(cell.pearson),
                    "rejected graph replay exposed stale result data");
        }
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

using ExtendedRunner = MomentRunner<kShape.rows, kShape.candidates, kShape.targets, kExtended>;

void check_scales() {
    ExtendedRunner extended(true, true);
    FixtureRunner scaled(true, true);
    FixtureRunner fixed(true);
    // Reuse a single captured graph across all changes of magnitude and sign.
    for (const auto& exponents : {std::array{90, -108, 15, -77, 104},
                                  std::array{-149, 127, 0, -149, 0},
                                  std::array{0, 0, 0, 0, 0}}) {
        auto input = raw_inputs(false);
        for (unsigned i = 0; i < input.size(); ++i) {
            const int power = exponents[i / kShape.rows];
            input[i] = power == -149 ? std::ldexp(static_cast<float>(i % 7), power)
                                     : std::ldexp(input[i], power);
        }
        const auto graph = scaled.execute(input, true);
        const auto direct = scaled.execute(input, false);
        const auto wide = extended.execute(input, true);
        require(graph.valid && direct.valid && wide.valid, "scaled fixture rejected");
        if (exponents[0] != 0) require(!fixed.execute(input, true).valid, "fixed control admitted");
        for (unsigned col = 0; col < kShape.candidates; ++col) {
            for (unsigned j = 0; j < kShape.targets; ++j) {
                const unsigned cell = col * kShape.targets + j;
                const auto& x = graph.cells[cell];
                const auto expected = reference(input.data() + col * kShape.rows,
                    input.data() + (kShape.candidates + j) * kShape.rows);
                require_same(x, direct.cells[cell]);
                require_same(x, wide.cells[cell]);
                check_sum(x.covariance_sum, expected.covariance_sum);
                check_sum(x.variance_x_sum, expected.variance_x_sum);
                check_sum(x.variance_y_sum, expected.variance_y_sum);
                check_sum(x.pearson, expected.pearson);
            }
        }
        // Include a within-vector span that cannot be represented by Q34.
        for (float bad : {NAN, INFINITY, -INFINITY, 0x1p-120F}) {
            auto invalid = input;
            invalid[0] = bad;
            invalid[1] = 1.0F;
            const auto rejected = scaled.execute(invalid, true);
            require(!rejected.valid, "invalid vector accepted");
            for (auto& cell : rejected.cells) {
                require(std::isnan(cell.covariance_sum) && std::isnan(cell.variance_x_sum) &&
                        std::isnan(cell.variance_y_sum) && std::isnan(cell.pearson),
                        "stale scaled output");
            }
        }
    }
    auto zeros = raw_inputs(true);
    std::fill_n(zeros.begin(), kShape.rows, -0.0F);
    const auto final = scaled.execute(zeros, true);
    require(final.valid, "zero vector rejected after invalid graph replay");
    check_sum(final.cells[0].variance_x_sum, 0);
    check_sum(final.cells[0].pearson, 0);
    std::puts("scaled-exact-grid-replay,pass");
}

// Place the two tiny products before opposing unit products. A left-to-right
// floating dot loses the residual. Both input sums vanish, so covariance and
// variances have independent closed forms. The target reaches binary32's
// minimum subnormal at the Q41 boundary.
void check_extended() {
    FixtureRunner scaled(true, true);
    ExtendedRunner extended(true, true);
    constexpr unsigned n = kShape.rows;
    // Decimal-derived values above 1/4 have at most 25 fractional bits.
    // Attenuate alternating rows to require up to 41, retaining both signs.
    auto dense = raw_inputs(false);
    for (unsigned i = 0; i < dense.size(); ++i) {
        if ((i % n) % 2 == 0) dense[i] *= 0x1p-16F;
    }
    require(!scaled.execute(dense, true).valid, "Q34 admitted dense Q41 fixture");
    const auto replay = extended.execute(dense, true);
    const auto plain = extended.execute(dense, false);
    require(replay.valid && plain.valid, "Q41 rejected dense fixture");
    for (unsigned i = 0; i < replay.cells.size(); ++i) {
        const auto& cell = replay.cells[i];
        require_same(cell, plain.cells[i]);
        const auto expected = reference(dense.data() + (i / kShape.targets) * n,
            dense.data() + (kShape.candidates + i % kShape.targets) * n);
        check_sum(cell.covariance_sum, expected.covariance_sum);
        check_sum(cell.variance_x_sum, expected.variance_x_sum);
        check_sum(cell.variance_y_sum, expected.variance_y_sum);
        check_sum(cell.pearson, expected.pearson);
    }
    for (int bits : {35, 38, 41}) {
        const float a = std::ldexp(1.0F, 125);
        const float b = std::ldexp(1.0F, -108);
        const float u = std::ldexp(a, -bits);
        const float v = std::ldexp(b, -bits);
        std::vector<float> input(n * kShape.vectors(), 0.0F);
        const std::array x{u, -u, a, -a, 0.0F, 0.0F};
        const std::array y{v, -v, b, b, -b, -b};
        for (unsigned row = 0; row < x.size(); ++row) {
            input[row] = x[row];
            input[n + row] = -x[row];
            input[3 * n + row] = y[row];
            input[4 * n + row] = -y[row];
        }
        require(!scaled.execute(input, true).valid, "Q34 admitted finer grid");
        const auto graph = extended.execute(input, true);
        const auto direct = extended.execute(input, false);
        require(graph.valid && direct.valid, "Q41 rejected exact input");
        const double xy = 2.0 * u * v;
        const double xx = 2.0 * a * a + 2.0 * u * u;
        const double yy = 4.0 * b * b + 2.0 * v * v;
        for (unsigned i = 0; i < graph.cells.size(); ++i) {
            const int sign = i >= 4 ? 0 : (i == 1 || i == 2 ? -1 : 1);
            const auto& cell = graph.cells[i];
            require_same(cell, direct.cells[i]);
            check_sum(cell.covariance_sum, sign * xy);
            check_sum(cell.variance_x_sum, sign ? xx : 0.0);
            check_sum(cell.variance_y_sum, yy);
            check_sum(cell.pearson, sign * xy / std::sqrt(xx * yy));
        }
        // Change the last target's peak and step just beyond its grid.
        // A single off-grid row must invalidate the entire result.
        std::fill_n(input.begin() + 4 * n, n, a);
        input.back() = 0x1p84F;
        require(extended.execute(input, true).valid, "Q41 target boundary rejected");
        for (float bad : {0x1p83F, 0x1p-149F, NAN, INFINITY, -INFINITY}) {
            input.back() = bad;
            const auto rejected = extended.execute(input, true);
            require(!rejected.valid, "Q41 admitted invalid target");
            for (const auto& cell : rejected.cells) {
                require(std::isnan(cell.covariance_sum) && std::isnan(cell.variance_x_sum) &&
                            std::isnan(cell.variance_y_sum) && std::isnan(cell.pearson),
                        "stale Q41 result after rejection");
            }
        }
    }
    std::vector<float> zeros(n * kShape.vectors(), -0.0F);
    const auto restored = extended.execute(zeros, true);
    require(restored.valid, "Q41 did not recover after invalid target");
    for (const auto& cell : restored.cells) require_same(cell, Moments{});

    // Exercise both the largest vector sum and cancellation of two
    // products near 2^116. One row differs by one binary32 step below unity.
    MomentRunner<kMaxRows, 1, 1, kExtended> large(true, true);
    std::vector<float> edge(2 * kMaxRows, 1.0F);
    std::fill_n(edge.begin() + kMaxRows, kMaxRows, -1.0F);
    edge[0] = 1.0F - 0x1p-24F;
    const auto constant = large.execute(edge, true);
    require(constant.valid, "Q41 constant edge rejected");
    const double variance = 0x1p-48 * (kMaxRows - 1) / kMaxRows;
    require_same(constant.cells[0], {0.0, variance, 0.0, 0.0});
    edge[kMaxRows] = -edge[0];
    const auto opposite = large.execute(edge, true);
    require(opposite.valid, "Q41 cancellation edge rejected");
    require_same(opposite.cells[0], {-variance, variance, variance, -1.0});
    std::puts("scaled-Q41-cancellation-and-rejection,pass");
}

std::vector<float> benchmark_input(unsigned rows, unsigned vectors) {
    std::vector<float> input(rows * vectors);
    uint32_t bits = 201;
    for (auto& value : input) {
        bits = bits * 1'664'525U + 1'013'904'223U;
        const auto units = 5 + ((bits >> 1) % 9'995);
        const float magnitude = static_cast<float>(units) / 10'000.0F;
        value = (bits >> 31) == 0 ? magnitude : -magnitude;
    }
    return input;
}

template <unsigned Targets, unsigned Fraction = kFraction>
void bench(bool fused_first, bool compare_scale) {
    constexpr unsigned rows = 65'539;
    constexpr unsigned candidates = 32;
    constexpr unsigned trials = 8;
    constexpr unsigned repetitions = 8;
    const auto input = benchmark_input(rows, candidates + Targets);
    constexpr bool wide = Fraction == kExtended;
    MomentRunner<rows, candidates, Targets, Fraction> separate(compare_scale, compare_scale);
    MomentRunner<rows, candidates, Targets> fused(true, wide);
    const auto x = separate.execute(input, true);
    const auto y = fused.execute(input, true);
    require(x.valid && y.valid, "graph rejected benchmark input");
    for (unsigned cell = 0; cell < x.cells.size(); ++cell) require_same(x.cells[cell], y.cells[cell]);
    const auto oracle = reference(input.data(), input.data() + (candidates + Targets - 1) * rows, rows);
    check_sum(y.cells[Targets - 1].covariance_sum, oracle.covariance_sum);
    check_sum(y.cells[Targets - 1].variance_x_sum, oracle.variance_x_sum);
    check_sum(y.cells[Targets - 1].variance_y_sum, oracle.variance_y_sum);
    check_sum(y.cells[Targets - 1].pearson, oracle.pearson);

    GraphEvent start;
    GraphEvent stop;
    for (unsigned trial = 0; trial < trials; ++trial) {
        const bool fused_first_this_trial = fused_first != (trial % 2 != 0);
        for (unsigned position = 0; position < 2; ++position) {
            const bool measure_fused = fused_first_this_trial != (position != 0);
            const auto timing = measure_fused ? fused.time_replay(start, stop, repetitions)
                                              : separate.time_replay(start, stop, repetitions);
            const auto* route = wide ? (measure_fused ? "scaled" : "scaled-Q41")
                                     : (measure_fused ? "fused" : (compare_scale ? "scaled" : "separate"));
            const auto scratch = measure_fused ? fused.scratch_bytes() : separate.scratch_bytes();
            std::printf("%u,%u,%u,%u,%s,%u,%zu,%.9f,%.9f\n", rows, candidates, Targets, trial,
                route, position, scratch,
                timing.device_ms, timing.wall_ms);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(has_int8_mma(), "raw moments require an Ampere-or-newer device and image");
        if (argc == 2 && (std::string_view(argv[1]) == "bench-wide-first" ||
                         std::string_view(argv[1]) == "bench-wide-last")) {
            const bool narrow_first = std::string_view(argv[1]) == "bench-wide-last";
            std::puts("rows,candidates,targets,trial,route,position,scratch_bytes,device_ms,wall_ms");
            bench<1, kExtended>(narrow_first, true);
            bench<16, kExtended>(!narrow_first, true);
        } else if (argc == 2 && (std::string_view(argv[1]) == "bench-separate-first" ||
                         std::string_view(argv[1]) == "bench-fused-first" ||
                         std::string_view(argv[1]) == "bench-scaled-first" ||
                         std::string_view(argv[1]) == "bench-scaled-last")) {
            const auto mode = std::string_view(argv[1]);
            const bool fused_first = mode == "bench-fused-first" || mode == "bench-scaled-last";
            const bool compare_scale = mode.starts_with("bench-scaled");
            std::puts("rows,candidates,targets,trial,route,position,scratch_bytes,device_ms,wall_ms");
            bench<1>(fused_first, compare_scale);
            bench<16>(!fused_first, compare_scale);
        } else {
            require(argc == 1, "expected bench-{separate-first,fused-first,scaled-first,"
                               "scaled-last,wide-first,wide-last}");
            FixtureRunner separate(false);
            FixtureRunner fused(true);
            compare_valid(separate, fused, raw_inputs(false), false);
            check_rejected_replay(separate, fused);
            check_scales();
            check_extended();
            compare_valid(separate, fused, raw_inputs(true), true);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
