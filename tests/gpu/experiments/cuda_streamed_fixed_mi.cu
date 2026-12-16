// Standalone row-sharded fixed-bin CUDA MI experiment.
#include <cuda_runtime.h>

#include "precision_abi_smoke_adapter.hpp"
#ifdef GAFIME_STREAMED_MI_TIMING
#include "precision_kernels.cuh"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

constexpr unsigned kThreads = 128;
constexpr unsigned kScoreThreads = 256;
constexpr unsigned kWarp = 32;
constexpr unsigned kMaxShards = 64;
constexpr unsigned kMaxRows = 1U << 24;
constexpr unsigned kMaxCandidates = 32;
constexpr size_t kMaxInputValues = 1U << 26;
constexpr size_t kMaxPartialBytes = 32U << 20;

struct Shape {
    unsigned rows, candidates, shards;
};

void require(bool condition, const char* operation) {
    if (!condition) throw std::runtime_error(operation);
}

void checked(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceArray {
  public:
    explicit DeviceArray(size_t count) : bytes_(sizeof(T) * count) {
        checked(cudaMalloc(reinterpret_cast<void**>(&data_), bytes_), "allocate");
    }
    ~DeviceArray() { static_cast<void>(cudaFree(data_)); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    T* get() { return data_; }
    const T* get() const { return data_; }
    size_t bytes() const { return bytes_; }

  private:
    T* data_ = nullptr;
    size_t bytes_;
};

class Stream {
  public:
    Stream() { checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream"); }
    ~Stream() {
        static_cast<void>(cudaStreamSynchronize(stream));
        static_cast<void>(cudaStreamDestroy(stream));
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t stream = nullptr;
};

template <typename Storage>
struct Range {
    Storage min_x, max_x, min_y, max_y;
    uint32_t count;
};

template <typename Storage>
__device__ Range<Storage> empty_range() {
    return {Storage(INFINITY), Storage(-INFINITY), Storage(INFINITY), Storage(-INFINITY), 0};
}

template <typename Storage>
__device__ Range<Storage> union_ranges(Range<Storage> a, const Range<Storage>& b) {
    return {a.min_x < b.min_x ? a.min_x : b.min_x, a.max_x > b.max_x ? a.max_x : b.max_x,
            a.min_y < b.min_y ? a.min_y : b.min_y, a.max_y > b.max_y ? a.max_y : b.max_y,
            a.count + b.count};
}

template <typename Storage>
__device__ Range<Storage> block_range(Range<Storage> range) {
    __shared__ Range<Storage> lanes[kThreads];
    lanes[threadIdx.x] = range;
    __syncthreads();
    for (unsigned width = kThreads / 2; width > 0; width /= 2) {
        if (threadIdx.x < width) {
            lanes[threadIdx.x] = union_ranges(lanes[threadIdx.x], lanes[threadIdx.x + width]);
        }
        __syncthreads();
    }
    return lanes[0];
}

template <typename Storage>
__device__ Storage mi_value(const Storage* x, unsigned rows, unsigned row) {
    return x[size_t(blockIdx.y) * rows + row];
}

#ifdef GAFIME_STREAMED_MI_TIMING
// A pair is evaluated twice from the original resident columns, just as in
// the native comparator. Keep the subtraction and product in storage width.
struct CenteredPairs {
    const float* columns;
    const float* means;
    const uint32_t* indices;
};

__device__ float mi_value(CenteredPairs x, unsigned rows, unsigned row) {
    const uint32_t a = x.indices[2 * blockIdx.y];
    const uint32_t b = x.indices[2 * blockIdx.y + 1];
    return (x.columns[size_t(a) * rows + row] - x.means[a]) *
           (x.columns[size_t(b) * rows + row] - x.means[b]);
}
#endif

template <typename Storage, typename X>
__global__ void shard_ranges(X x, const Storage* y, unsigned rows,
                              Range<Storage>* partials) {
    auto range = empty_range<Storage>();
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        const Storage vx = mi_value(x, rows, row), vy = y[row];
        if (isfinite(vx) && isfinite(vy)) {
            range = union_ranges(range, Range<Storage>{vx, vx, vy, vy, 1});
        }
    }
    range = block_range(range);
    if (threadIdx.x == 0) partials[blockIdx.y * gridDim.x + blockIdx.x] = range;
}

template <typename Storage>
__global__ void global_ranges(const Range<Storage>* partials, unsigned shards, Range<Storage>* global) {
    auto range = empty_range<Storage>();
    if (threadIdx.x < shards) range = partials[blockIdx.x * shards + threadIdx.x];
    range = block_range(range);
    if (threadIdx.x == 0) global[blockIdx.x] = range;
}

template <typename Storage>
__device__ bool admits_histogram(const Range<Storage>& range) {
    return range.count > 1 && range.min_x < range.max_x && range.min_y < range.max_y;
}

// Match the native storage-width mapping, including a collapsed inverse span
// and NaN from the range-overflow or smallest-subnormal boundary.
template <unsigned Bins, typename Storage>
__device__ unsigned fixed_bin(Storage value, Storage minimum, Storage inverse_span) {
    const Storage scaled = (value - minimum) * inverse_span;
    if (isnan(scaled) || scaled <= Storage(0)) return 0;
    if (!isfinite(scaled) || scaled >= Storage(Bins - 1)) return Bins - 1;
    return static_cast<unsigned>(scaled);
}

enum class Counter { direct, match, first };

template <unsigned Bins, Counter Method, typename Storage, typename X>
__global__ void shard_histograms(X x, const Storage* y, unsigned rows,
                                  const Range<Storage>* global, uint32_t* partials) {
    __shared__ uint32_t joint[Bins * Bins];
    for (unsigned cell = threadIdx.x; cell < Bins * Bins; cell += blockDim.x) joint[cell] = 0;
    __syncthreads();

    // Every shard shares these global boundaries for both dimensions.
    const auto range = global[blockIdx.y];
    if (admits_histogram(range)) {
        unsigned first = Bins * Bins, repeats = 0;
        const Storage ix = Storage(Bins) / (range.max_x - range.min_x);
        const Storage iy = Storage(Bins) / (range.max_y - range.min_y);
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
             row += gridDim.x * blockDim.x) {
            const Storage vx = mi_value(x, rows, row), vy = y[row];
            if (isfinite(vx) && isfinite(vy)) {
                const auto bx = fixed_bin<Bins>(vx, range.min_x, ix);
                const auto by = fixed_bin<Bins>(vy, range.min_y, iy);
                const unsigned key = bx * Bins + by;
                if constexpr (Method == Counter::match) {
                    // Only finite pairs reach this instruction. Active subgroups
                    // may be smaller than a warp (tail, missing rows or divergence).
                    // Each subgroup contributes each participating lane once.
                    const unsigned peers = __match_any_sync(__activemask(), key);
                    if ((threadIdx.x % kWarp) == static_cast<unsigned>(__ffs(peers) - 1)) {
                        atomicAdd(&joint[key], static_cast<unsigned>(__popc(peers)));
                    }
                } else if constexpr (Method == Counter::first) {
                    // Cache the first valid key of this thread's strided
                    // subsequence. Other keys still increment directly.
                    if (first == Bins * Bins) first = key;
                    if (key == first) ++repeats;
                    else atomicAdd(&joint[key], 1U);
                } else {
                    atomicAdd(&joint[key], 1U);
                }
            }
        }
        if constexpr (Method == Counter::first) {
            if (repeats) atomicAdd(&joint[first], repeats);
        }
    }
    __syncthreads();
    for (unsigned cell = threadIdx.x; cell < Bins * Bins; cell += blockDim.x) {
        partials[(blockIdx.y * gridDim.x + blockIdx.x) * Bins * Bins + cell] = joint[cell];
    }
}

template <unsigned Bins>
__global__ void merge_histograms(const uint32_t* partials, unsigned shards, uint64_t* joint) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= Bins * Bins) return;
    uint64_t count = 0;
    partials += blockIdx.y * shards * Bins * Bins;
    for (unsigned shard = 0; shard < shards; ++shard) count += partials[shard * Bins * Bins + cell];
    joint[blockIdx.y * Bins * Bins + cell] = count;
}

template <typename T>
__device__ T estimator_log(T value) {
    if constexpr (std::is_same_v<T, float>) return logf(value);
    else return log(value);
}

template <typename T>
__device__ T sum_warp(T value) {
    for (unsigned step = kWarp / 2; step > 0; step /= 2) {
        value += __shfl_down_sync(0xffffffff, value, step);
    }
    return value;
}

// Preserve the native serial order at 4 bins and the native 256-lane
// reduction order on this fixture's CUDA architecture at 96 bins.
template <unsigned Bins, typename Storage, typename Result>
__global__ void finalize(const uint64_t* joint, const Range<Storage>* global, Result* result) {
    joint += blockIdx.x * Bins * Bins;
    global += blockIdx.x;
    result += blockIdx.x;
    if (!admits_histogram(*global)) {
        if (threadIdx.x == 0) *result = Result(0);
        return;
    }
    __shared__ uint64_t nx[Bins], ny[Bins];
    for (unsigned bin = threadIdx.x; bin < Bins; bin += blockDim.x) {
        uint64_t row_count = 0, col_count = 0;
        for (unsigned other = 0; other < Bins; ++other) {
            row_count += joint[bin * Bins + other];
            col_count += joint[other * Bins + bin];
        }
        nx[bin] = row_count;
        ny[bin] = col_count;
    }
    __syncthreads();

    const Result n = static_cast<Result>(global->count);
    Result mi = 0;
    for (unsigned cell = threadIdx.x; cell < Bins * Bins; cell += blockDim.x) {
        const auto count = joint[cell];
        if (count == 0) continue;
        const Result p = static_cast<Result>(count) / n;
        const Result px = static_cast<Result>(nx[cell / Bins]) / n;
        const Result py = static_cast<Result>(ny[cell % Bins]) / n;
        mi += p * estimator_log(p / (px * py));
    }
    if constexpr (Bins > 4) {
        __shared__ Result warps[kScoreThreads / kWarp];
        mi = sum_warp(mi);
        if (threadIdx.x % kWarp == 0) warps[threadIdx.x / kWarp] = mi;
        __syncthreads();
        if (threadIdx.x < kWarp) {
            mi = sum_warp(threadIdx.x < kScoreThreads / kWarp ? warps[threadIdx.x] : Result(0));
        }
    }
    if (threadIdx.x != 0) return;
    unsigned active_x = 0, active_y = 0;
    for (unsigned i = 0; i < Bins; ++i) {
        active_x += nx[i] != 0;
        active_y += ny[i] != 0;
    }
    *result = Result(0);
    const unsigned active = active_x < active_y ? active_x : active_y;
    if (active > 1) {
        const Result corrected = mi - (Result(active_x - 1) * Result(active_y - 1)) / (Result(2) * n);
        if (corrected > 0) *result = corrected / estimator_log(Result(active));
    }
}

template <unsigned Bins, typename Storage, typename Result>
struct Measurements {
    std::array<uint64_t, Bins * Bins> joint{};
    Range<Storage> range{};
    Result score{};
};

template <unsigned Bins, typename Storage, typename Result>
class StreamedScore {
  public:
    explicit StreamedScore(Shape shape) : shape_(admitted(shape)) {}

    template <Counter Method = Counter::direct, typename X>
    void enqueue(X x, const Storage* y, Result* score, cudaStream_t stream, unsigned trial_shards = 0) {
        const unsigned rows = shape_.rows, candidates = shape_.candidates;
        const unsigned shards = trial_shards ? trial_shards : shape_.shards;
        require(shards <= shape_.shards, "trial exceeds reserved workspace");
        const dim3 shard_grid(shards, candidates);
        shard_ranges<<<shard_grid, kThreads, 0, stream>>>(x, y, rows, partial_ranges_.get());
        checked(cudaGetLastError(), "ranges");
        global_ranges<<<candidates, kThreads, 0, stream>>>(partial_ranges_.get(), shards, range_.get());
        checked(cudaGetLastError(), "global ranges");
        shard_histograms<Bins, Method><<<shard_grid, kThreads, 0, stream>>>(
            x, y, rows, range_.get(), partial_histograms_.get());
        checked(cudaGetLastError(), "histograms");
        const dim3 merge_grid((Bins * Bins + kThreads - 1) / kThreads, candidates);
        merge_histograms<Bins><<<merge_grid, kThreads, 0, stream>>>(partial_histograms_.get(), shards,
                                                                   joint_.get());
        checked(cudaGetLastError(), "global histograms");
        finalize<Bins><<<candidates, Bins <= 4 ? 1 : kScoreThreads, 0, stream>>>(joint_.get(),
                                                                            range_.get(), score);
        checked(cudaGetLastError(), "global estimator");
    }

    void read_pair(unsigned candidate, Measurements<Bins, Storage, Result>& result) {
        require(candidate < shape_.candidates, "candidate result is outside the experiment shape");
        checked(cudaMemcpy(result.joint.data(), joint_.get() + candidate * Bins * Bins,
            result.joint.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost), "read joint");
        checked(cudaMemcpy(&result.range, range_.get() + candidate, sizeof(result.range),
                           cudaMemcpyDeviceToHost), "read range");
    }

    size_t scratch_bytes() const {
        return partial_ranges_.bytes() + range_.bytes() + partial_histograms_.bytes() + joint_.bytes();
    }

  private:
    static Shape admitted(Shape shape) {
        static_assert(Bins == 4 || Bins == 64 || Bins == 96);
        constexpr unsigned max_candidates = Bins == 64 ? 276 : kMaxCandidates;
        require(shape.rows > 0 && shape.rows <= kMaxRows &&
                    shape.candidates > 0 && shape.candidates <= max_candidates &&
                    shape.shards > 0 && shape.shards <= kMaxShards &&
                    size_t(shape.rows) * shape.candidates <= kMaxInputValues &&
                    size_t(shape.shards) * shape.candidates * Bins * Bins * sizeof(uint32_t)
                        <= kMaxPartialBytes,
                "unsupported experimental shape");
        if constexpr (Bins == 64) {
            const size_t bytes = size_t(shape.candidates) *
                ((shape.shards + 1) * sizeof(Range<Storage>) +
                 Bins * Bins * (shape.shards * sizeof(uint32_t) + sizeof(uint64_t)));
            require(bytes <= kMaxPartialBytes, "64-bin experiment exceeds total workspace cap");
        }
        return shape;
    }

    Shape shape_;
    DeviceArray<Range<Storage>> partial_ranges_{shape_.candidates * shape_.shards};
    DeviceArray<Range<Storage>> range_{shape_.candidates};
    DeviceArray<uint32_t> partial_histograms_{shape_.candidates * shape_.shards * Bins * Bins};
    DeviceArray<uint64_t> joint_{shape_.candidates * Bins * Bins};
};

template <unsigned Bins, typename Storage, typename Result>
Measurements<Bins, Storage, Result> execute(
    const std::vector<Storage>& x, const std::vector<Storage>& y, unsigned shards
) {
    require(x.size() == y.size() && x.size() <= kMaxRows, "unsupported experimental input");
    const auto rows = static_cast<unsigned>(x.size());
    StreamedScore<Bins, Storage, Result> pipeline({rows, 1, shards});
    DeviceArray<Storage> device_x(rows), device_y(rows);
    DeviceArray<Result> score(1);
    Stream stream;
    checked(cudaMemcpyAsync(device_x.get(), x.data(), device_x.bytes(), cudaMemcpyHostToDevice,
                            stream.stream), "copy feature");
    checked(cudaMemcpyAsync(device_y.get(), y.data(), device_y.bytes(), cudaMemcpyHostToDevice,
                            stream.stream), "copy target");

    pipeline.enqueue(device_x.get(), device_y.get(), score.get(), stream.stream);
    checked(cudaStreamSynchronize(stream.stream), "finish CUDA MI");

    Measurements<Bins, Storage, Result> result;
    pipeline.read_pair(0, result);
    checked(cudaMemcpy(&result.score, score.get(), score.bytes(), cudaMemcpyDeviceToHost),
            "read score");
    return result;
}

template <unsigned Bins, typename T>
std::array<uint64_t, Bins * Bins> host_histogram(const std::vector<T>& x,
    const std::vector<T>& y, Range<T>& range, uint64_t* distinct_warp_cells = nullptr) {
    range = {T(INFINITY), T(-INFINITY), T(INFINITY), T(-INFINITY), 0};
    for (size_t row = 0; row < x.size(); ++row) {
        if (!std::isfinite(x[row]) || !std::isfinite(y[row])) continue;
        range.min_x = std::min(range.min_x, x[row]);
        range.max_x = std::max(range.max_x, x[row]);
        range.min_y = std::min(range.min_y, y[row]);
        range.max_y = std::max(range.max_y, y[row]);
        ++range.count;
    }
    std::array<uint64_t, Bins * Bins> joint{};
    if (range.count < 2 || range.max_x == range.min_x || range.max_y == range.min_y) return joint;
    const auto index = [](T value, T lo, T hi) {
        const T scaled = (value - lo) * (T(Bins) / (hi - lo));
        return !(scaled > T(0)) ? 0U : static_cast<unsigned>(std::min(T(Bins - 1), scaled));
    };
    // A shard iterates aligned 128-row blocks. Count one update per distinct
    // cell in each aligned warp, a lower bound if a warp executes in subgroups.
    std::array<unsigned, Bins * Bins> last_warp{};
    for (size_t row = 0; row < x.size(); ++row) {
        if (!std::isfinite(x[row]) || !std::isfinite(y[row])) continue;
        const unsigned key = Bins * index(x[row], range.min_x, range.max_x) +
            index(y[row], range.min_y, range.max_y);
        ++joint[key];
        const unsigned warp = static_cast<unsigned>(row / kWarp) + 1;
        if (distinct_warp_cells && last_warp[key] != warp) {
            last_warp[key] = warp;
            ++*distinct_warp_cells;
        }
    }
    return joint;
}

class NativeMatrix {
  public:
    explicit NativeMatrix(const GafimeNumericMatrixDesc& desc) {
        require(gafime_gpu_matrix_alloc_v2(0, &desc, &handle) == GAFIME_STATUS_OK, "native alloc");
    }
    ~NativeMatrix() { static_cast<void>(gafime_gpu_matrix_free_v2(handle)); }
    NativeMatrix(const NativeMatrix&) = delete;
    NativeMatrix& operator=(const NativeMatrix&) = delete;
    GafimeGpuMatrix handle = nullptr;
};

template <unsigned Bins, typename Storage, typename Result>
Result native_score(const std::vector<Storage>& x, const std::vector<Storage>& y, unsigned profile) {
    using namespace gafime_precision_smoke;
    const auto route = route_for_profile(profile);
    GafimeNumericMatrixDesc desc{GAFIME_PRECISION_ABI_VERSION, sizeof(desc), route,
        GAFIME_MATRIX_ROW_MAJOR, 0, x.size(), 1, 1, x.size() * sizeof(Storage), {}};
    NativeMatrix matrix(desc);
    const auto x_view = const_view(route.storage_dtype, x.data(), x.size());
    const auto y_view = const_view(route.storage_dtype, y.data(), y.size());
    require(gafime_gpu_matrix_upload_v2(matrix.handle, &route, &x_view, &y_view, x.size(), 1)
                == GAFIME_STATUS_OK, "native upload");

    const std::array<uint32_t, 1> col{0}, metric{GAFIME_METRIC_MUTUAL_INFO};
    GafimeShapeHint hint{};
    hint.vendor_hint = Bins;
    GafimeArityChunk chunk{};
    chunk.arity = 1;
    chunk.family = GAFIME_FAMILY_CONTINUOUS;
    chunk.combo_count = 1;
    chunk.descriptor_count = 1;
    GafimeLaunchProtocol base{};
    base.abi_version = GAFIME_ABI_VERSION;
    base.backend_kind = GAFIME_BACKEND_CUDA;
    base.max_arity = 1;
    base.n_samples = x.size();
    base.n_features = 1;
    base.family_count = 1;
    base.combo_indices = {col.data(), 1};
    base.metric_ids = {metric.data(), 1};
    base.chunks = &chunk;
    base.chunk_count = 1;
    base.shape_hints = &hint;
    base.shape_hint_count = 1;
    const GafimeNumericLaunchProtocol protocol{
        GAFIME_PRECISION_ABI_VERSION, sizeof(GafimeNumericLaunchProtocol), route, &base, {}
    };
    Result score = std::numeric_limits<Result>::quiet_NaN();
    uint32_t column = 1, rank = 0, family = 0, flags = 0;
    uint64_t candidate_id = 0;
    GafimeNumericResultTable results{};
    results.abi_version = GAFIME_PRECISION_ABI_VERSION;
    results.struct_size = sizeof(results);
    results.max_arity = 1;
    results.metric_count = 1;
    results.capacity = 1;
    results.combo_indices = &column;
    results.metric_values = mutable_view(route.result_dtype, &score, 1);
    results.ranks = &rank;
    results.families = &family;
    results.candidate_ids = &candidate_id;
    results.row_flags = &flags;
    require(gafime_gpu_execute_v2(matrix.handle, &protocol, &results) == GAFIME_STATUS_OK,
            "native fixed MI");
    require(results.row_count == 1 && column == 0 && std::isfinite(score), "invalid native result");
    return score;
}

template <unsigned Bins, typename Storage, typename Result>
void check(const char* fixture, const std::vector<Storage>& x, const std::vector<Storage>& y,
           unsigned profile) {
    Range<Storage> range{};
    const auto expected = host_histogram<Bins>(x, y, range);
    const auto native = native_score<Bins, Storage, Result>(x, y, profile);
    constexpr Result tolerance = std::is_same_v<Result, float> ? Result(2e-6) : Result(2e-13);
    Result reference = -1;
    for (const auto shards : {1U, 3U, kMaxShards}) {
        const auto output = execute<Bins, Storage, Result>(x, y, shards);
        const auto& actual = output.range;
        require(actual.count == range.count && actual.min_x == range.min_x && actual.max_x == range.max_x &&
                    actual.min_y == range.min_y && actual.max_y == range.max_y, "pair-global range/count mismatch");
        require(output.joint == expected, "histogram differs from exact host counts");
        if (!std::isfinite(output.score) || std::abs(output.score - native) > tolerance) {
            std::fprintf(stderr, "%s,profile=%u,bins=%u,shards=%u,streamed=%.17g,native=%.17g\n",
                fixture, profile, Bins, shards, double(output.score), double(native));
            throw std::runtime_error("score differs from native estimator");
        }
        if (shards == 1) reference = output.score;
        else require(output.score == reference, "score changed across shard counts");
    }
    std::printf("%s,%u,%u,%zu,%u,%.9g,%.9g,pass\n", fixture, profile, Bins, x.size(),
                range.count, double(reference), double(native));
}

template <unsigned Bins, typename Storage, typename Result>
void check_profile(unsigned profile) {
    constexpr unsigned rows = 131'083;
    std::vector<Storage> x(rows), y(rows);
    for (unsigned row = 0; row < rows; ++row) {
        x[row] = Storage(row % 97) / Storage(96);
        y[row] = (row % 11 == 0) ? Storage(row % 23) / Storage(22) : x[row];
    }
    x[3] = std::nextafter(Storage(0.5), Storage(0));
    x[5] = std::nextafter(Storage(0.5), Storage(1));
    x[8] = std::numeric_limits<Storage>::quiet_NaN();
    y[14] = std::numeric_limits<Storage>::infinity();
    x[22] = -std::numeric_limits<Storage>::infinity();
    y[22] = Storage(50);  // A non-overlapping finite value must not widen the range.
    check<Bins, Storage, Result>("admitted", x, y, profile);

    std::fill(x.begin(), x.end(), Storage(7));
    check<Bins, Storage, Result>("constant", x, y, profile);

    x.assign({Storage(0), Storage(INFINITY), Storage(4)});
    y.assign({Storage(NAN), Storage(0), Storage(4)});
    check<Bins, Storage, Result>("single-finite-pair", x, y, profile);

    x.assign({Storage(NAN), Storage(INFINITY), Storage(4)});
    y.assign({Storage(0), Storage(0), Storage(NAN)});
    check<Bins, Storage, Result>("no-finite-pairs", x, y, profile);

    x.assign({Storage(0), std::numeric_limits<Storage>::denorm_min(), Storage(0), Storage(1)});
    y.assign({Storage(0), Storage(1), Storage(0), Storage(NAN)});
    check<Bins, Storage, Result>("subnormal-span", x, y, profile);

    const auto max = std::numeric_limits<Storage>::max();
    x.assign({-max, max, -max, max});
    y.assign({Storage(0), Storage(1), Storage(0), Storage(1)});
    check<Bins, Storage, Result>("wide-span", x, y, profile);
}

#ifdef GAFIME_COMPACT_BMMA_EXPERIMENT
#include "cuda_compact_bmma_mi.cuh"
#endif

#ifdef GAFIME_STREAMED_MI_TIMING
class Event {
  public:
    Event() { checked(cudaEventCreate(&event), "create timing event"); }
    ~Event() { static_cast<void>(cudaEventDestroy(event)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t event = nullptr;
};

#include "cuda_mi_grid_probe.cuh"

void timed_shape(Shape shape, bool streamed_first) {
    constexpr unsigned bins = 96;
    constexpr unsigned iterations = 4;
    constexpr unsigned samples = 4;
    const auto [rows, candidates, shards] = shape;
    int device = 0;
    cudaDeviceProp info{};
    checked(cudaGetDevice(&device), "active device");
    checked(cudaGetDeviceProperties(&info, device), "device properties");
    const auto policy = gafime_cuda_v1::cuda_kernel_launch_policy_for_device(info.major,
                                                                              info.maxThreadsPerBlock);
    require(policy.threads_per_block == kScoreThreads, "timing geometry needs the native 256-lane scorer");
    const auto* set = gafime_cuda_v1::cuda_precision_kernel_set(GAFIME_PRECISION_MIXED);
    require(set != nullptr && set->mutual_info != nullptr && set->storage_bytes == sizeof(float) &&
                set->result_bytes == sizeof(double), "missing native mixed route");

    StreamedScore<bins, float, double> pipeline(shape);
    std::vector<float> resident(size_t(rows) * candidates), target(rows);
    uint32_t bits = 201;
    const auto next = [&bits]() {
        bits = bits * 1'664'525U + 1'013'904'223U;
        return static_cast<float>((bits >> 8) % 10'001) / 10'000.0F;
    };
    for (auto& value : resident) value = next();
    for (unsigned row = 0; row < rows; ++row) target[row] = (row % 11 == 0) ? next() : resident[row];
    std::vector<uint32_t> cols(candidates);
    for (unsigned i = 0; i < candidates; ++i) cols[i] = i;
    DeviceArray<float> x(resident.size()), y(rows);
    DeviceArray<uint32_t> device_cols(candidates);
    DeviceArray<double> streamed_scores(candidates), native_scores(candidates);
    Stream stream;
    const auto upload = [&](void* destination, const void* host, size_t bytes) {
        checked(cudaMemcpyAsync(destination, host, bytes, cudaMemcpyHostToDevice, stream.stream),
                "upload benchmark inputs");
    };
    upload(x.get(), resident.data(), x.bytes());
    upload(y.get(), target.data(), y.bytes());
    upload(device_cols.get(), cols.data(), device_cols.bytes());

    const auto launch = [&](bool streamed) {
        if (streamed) pipeline.enqueue(x.get(), y.get(), streamed_scores.get(), stream.stream);
        else checked(set->mutual_info(x.get(), y.get(), nullptr, device_cols.get(), rows, 1, 0, candidates,
                         1, 0, bins, native_scores.get(), policy, stream.stream), "native timed kernel");
    };
    launch(false);
    launch(true);
    checked(cudaStreamSynchronize(stream.stream), "warmup");
    std::vector<double> native(candidates), streamed(candidates);
    checked(cudaMemcpy(native.data(), native_scores.get(), native_scores.bytes(), cudaMemcpyDeviceToHost),
            "native result check");
    checked(cudaMemcpy(streamed.data(), streamed_scores.get(), streamed_scores.bytes(), cudaMemcpyDeviceToHost),
            "streamed result check");
    for (unsigned col = 0; col < candidates; ++col) {
        require(std::isfinite(native[col]) && std::isfinite(streamed[col]) &&
                    std::abs(native[col] - streamed[col]) <= 2e-13, "timing shape has mismatched native scores");
    }
    require(native[0] > 0.5, "timing fixture lost its strong signal");
    for (const unsigned col : {0U, candidates - 1}) {
        const auto first = resident.begin() + size_t(col) * rows;
        const std::vector<float> sample(first, first + rows);
        Range<float> expected_range{};
        const auto expected_joint = host_histogram<bins>(sample, target, expected_range);
        Measurements<bins, float, double> checked_pair;
        pipeline.read_pair(col, checked_pair);
        require(checked_pair.range.count == expected_range.count && checked_pair.joint == expected_joint,
                "timing shape has an incorrect joint histogram");
    }

    Event start, stop;
    for (unsigned trial = 0; trial < samples; ++trial) {
        const bool first = streamed_first != (trial % 2 != 0);
        for (unsigned position = 0; position < 2; ++position) {
            const bool run_streamed = first != (position != 0);
            const auto wall_start = std::chrono::steady_clock::now();
            checked(cudaEventRecord(start.event, stream.stream), "start timing");
            for (unsigned rep = 0; rep < iterations; ++rep) launch(run_streamed);
            checked(cudaEventRecord(stop.event, stream.stream), "end timing");
            checked(cudaEventSynchronize(stop.event), "finish timing");
            const auto wall_stop = std::chrono::steady_clock::now();
            float ms = 0;
            checked(cudaEventElapsedTime(&ms, start.event, stop.event), "event duration");
            const double wall_ms = std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();
            std::printf("%u,%u,%u,%u,%u,%s,%u,%zu,%.9f,%.9f\n", rows, candidates, shards,
                bins, trial, run_streamed ? "sharded" : "native", position,
                run_streamed ? pipeline.scratch_bytes() : size_t(0), ms / iterations, wall_ms / iterations);
        }
    }
}

void benchmark(bool streamed_first) {
    std::puts("rows,candidates,shards,bins,sample,route,position,device_global_scratch_bytes,event_ms,wall_ms");
    for (const unsigned rows : {131'083U, 1'048'583U}) {
        timed_shape({rows, 1, 64}, streamed_first);
        timed_shape({rows, 32, 4}, !streamed_first);
    }
}
#ifdef GAFIME_COMPACT_BMMA_EXPERIMENT

void benchmark_compact(bool reverse) {
    static constexpr Shape shape{1'048'583, 8, 4};
    constexpr unsigned samples = 6;
    constexpr unsigned iterations = 4;
    using Storage = float;
    using Result = double;
    const auto x = make_mi_features<Storage>(shape);
    const auto y = make_mi_target(shape, x);
    CompactFeatures<Storage> features(shape, x.size());
    CompactTarget<Storage> target(shape.rows);
    CompactMi<Storage, Result> compact(shape);
    DeviceArray<Result> output(shape.candidates);
    DeviceArray<uint32_t> columns(shape.candidates);
    std::array<uint32_t, shape.candidates> host_columns{};
    Stream stream;

    for (unsigned col = 0; col < shape.candidates; ++col) host_columns[col] = col;
    features.acquire(x, stream.stream);
    target.acquire(y, stream.stream);
    checked(cudaMemcpyAsync(columns.get(), host_columns.data(), columns.bytes(),
        cudaMemcpyHostToDevice, stream.stream), "upload native column descriptor");
    checked(cudaStreamSynchronize(stream.stream), "finish common input upload");
    const auto prep_start = std::chrono::steady_clock::now();
    require(target.prepare(stream.stream) && compact.can_score(features, target) && compact.bmma_available(),
            "timing inputs or physical image do not support compact BMMA");
    const auto prep_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - prep_start).count();

    int device = 0;
    cudaDeviceProp info{};
    checked(cudaGetDevice(&device), "benchmark device");
    checked(cudaGetDeviceProperties(&info, device), "benchmark device properties");
    const auto policy = gafime_cuda_v1::cuda_kernel_launch_policy_for_device(info.major, info.maxThreadsPerBlock);
    require(policy.threads_per_block == kScoreThreads, "benchmark requires a 256-lane native MI finalizer");
    const auto* kernels = gafime_cuda_v1::cuda_precision_kernel_set(GAFIME_PRECISION_MIXED);
    require(kernels != nullptr && kernels->mutual_info != nullptr &&
                kernels->storage_bytes == sizeof(Storage) && kernels->result_bytes == sizeof(Result),
            "native mixed MI scorer unavailable");

    const std::array<const char*, 3> routes{"native", "scalar_compact", "binary_compact"};
    const auto launch = [&](unsigned route) {
        if (route == 0) {
            checked(kernels->mutual_info(features.values(), target.values(), nullptr, columns.get(),
                shape.rows, 1, 0, shape.candidates, 1, 0, kCompactBins, output.get(), policy, stream.stream),
                "ordinary native MI");
        } else {
            compact.enqueue(route == 1 ? CompactMode::scalar : CompactMode::binary,
                            features, target, output.get(), stream.stream);
        }
    };
    using Joint = std::array<uint64_t, kCompactBins * kCompactBins>;
    std::vector<Joint> expected_counts(shape.candidates);
    std::array<Result, shape.candidates> references{};
    for (unsigned col = 0; col < shape.candidates; ++col) {
        const auto begin = x.begin() + size_t(col) * shape.rows;
        const std::vector<Storage> signal(begin, begin + shape.rows);
        Range<Storage> range{};
        expected_counts[col] = host_histogram<kCompactBins>(signal, y, range);
        references[col] = native_score<kCompactBins, Storage, Result>(signal, y, GAFIME_PRECISION_MIXED);
    }
    for (unsigned route = 0; route < routes.size(); ++route) {
        launch(route);
        checked(cudaStreamSynchronize(stream.stream), "complete comparison warmup");
        std::array<Result, shape.candidates> scores{};
        checked(cudaMemcpy(scores.data(), output.get(), output.bytes(), cudaMemcpyDeviceToHost),
                "comparison score precheck");
        if (route == 0) require(scores[0] > 0.7, "benchmark lost the strong binary-target signal");
        for (unsigned col = 0; col < shape.candidates; ++col) {
            require(std::isfinite(scores[col]) && std::abs(scores[col] - references[col]) <= 2e-13,
                    "timing shape differs from native ABI score");
            if (route != 0) {
                Joint actual{};
                compact.read_joint(col, actual);
                require(actual == expected_counts[col], "timing shape differs from the exact global histogram");
            }
        }
    }

    Event start, stop;
    std::puts("rows,candidates,bins,sample,position,route,event_ms,wall_ms,target_prep_ms,mask_bytes,scratch_bytes");
    for (unsigned sample = 0; sample < samples; ++sample) {
        for (unsigned pos = 0; pos < routes.size(); ++pos) {
            const unsigned rotated = (sample + pos) % routes.size();
            const unsigned route = reverse ? routes.size() - 1 - rotated : rotated;
            const auto wall = std::chrono::steady_clock::now();
            checked(cudaEventRecord(start.event, stream.stream), "start compact score interval");
            for (unsigned i = 0; i < iterations; ++i) launch(route);
            checked(cudaEventRecord(stop.event, stream.stream), "end compact score interval");
            checked(cudaEventSynchronize(stop.event), "finish compact score interval");
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wall).count();
            float event_ms = 0;
            checked(cudaEventElapsedTime(&event_ms, start.event, stop.event), "compact score event duration");
            std::printf("%u,%u,%u,%u,%u,%s,%.9f,%.9f,%.9f,%zu,%zu\n",
                shape.rows, shape.candidates, kCompactBins, sample, pos, routes[route],
                event_ms / iterations, wall_ms / iterations, route == 0 ? 0.0 : prep_ms,
                route == 0 ? size_t(0) : target.mask_bytes(), route == 0 ? size_t(0) : compact.scratch_bytes());
        }
    }
}

#include "cuda_compact_mi_ablation.cuh"
#endif
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
#ifdef GAFIME_COMPACT_BMMA_EXPERIMENT
        if (argc == 2 && std::string_view(argv[1]) == "check-compact") {
            compact_correctness();
            return 0;
        }
#endif
#ifdef GAFIME_STREAMED_MI_TIMING
#ifdef GAFIME_COMPACT_BMMA_EXPERIMENT
        if (argc == 2 && (std::string_view(argv[1]) == "bench-compact-ablation-forward" ||
                         std::string_view(argv[1]) == "bench-compact-ablation-reverse")) {
            benchmark_compact_ablation(std::string_view(argv[1]) == "bench-compact-ablation-reverse");
            return 0;
        }
        if (argc == 2 && (std::string_view(argv[1]) == "bench-compact-native-first" ||
                         std::string_view(argv[1]) == "bench-compact-binary-first")) {
            benchmark_compact(std::string_view(argv[1]) == "bench-compact-binary-first");
            return 0;
        }
#endif
        if (argc == 2 && (std::string_view(argv[1]) == "bench-grid-forward" ||
                          std::string_view(argv[1]) == "bench-grid-reverse" ||
                          std::string_view(argv[1]) == "check-grid" ||
                          std::string_view(argv[1]) == "bench-match-forward" ||
                          std::string_view(argv[1]) == "bench-match-reverse" ||
                          std::string_view(argv[1]) == "profile-match" ||
                          std::string_view(argv[1]) == "check-match")) {
            benchmark_grid(std::string_view(argv[1]));
            return 0;
        }
        if (argc == 2 && (std::string_view(argv[1]) == "bench-native-first" ||
                         std::string_view(argv[1]) == "bench-sharded-first")) {
            benchmark(std::string_view(argv[1]) == "bench-sharded-first");
            return 0;
        }
#else
        (void)argv;
#endif
        require(argc == 1, "unknown standalone MI command");
        check_profile<4, float, float>(GAFIME_PRECISION_FP32);
        check_profile<4, float, double>(GAFIME_PRECISION_MIXED);
        check_profile<4, double, double>(GAFIME_PRECISION_FP64);
        check_profile<96, float, float>(GAFIME_PRECISION_FP32);
        check_profile<96, float, double>(GAFIME_PRECISION_MIXED);
        check_profile<96, double, double>(GAFIME_PRECISION_FP64);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
