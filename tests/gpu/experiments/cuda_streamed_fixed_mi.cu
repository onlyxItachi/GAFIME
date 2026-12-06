// Standalone row-sharded fixed-bin CUDA MI experiment.
#include <cuda_runtime.h>

#include "precision_abi_smoke_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr unsigned kThreads = 128;
constexpr unsigned kScoreThreads = 256;
constexpr unsigned kWarp = 32;
constexpr unsigned kMaxShards = 64;
constexpr unsigned kMaxRows = 1U << 24;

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
__global__ void shard_ranges(const Storage* x, const Storage* y, unsigned rows,
                              Range<Storage>* partials) {
    auto range = empty_range<Storage>();
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        const Storage vx = x[row], vy = y[row];
        if (isfinite(vx) && isfinite(vy)) {
            range = union_ranges(range, Range<Storage>{vx, vx, vy, vy, 1});
        }
    }
    range = block_range(range);
    if (threadIdx.x == 0) partials[blockIdx.x] = range;
}

template <typename Storage>
__global__ void global_ranges(const Range<Storage>* partials, unsigned shards, Range<Storage>* global) {
    auto range = empty_range<Storage>();
    if (threadIdx.x < shards) range = partials[threadIdx.x];
    range = block_range(range);
    if (threadIdx.x == 0) *global = range;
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

template <unsigned Bins, typename Storage>
__global__ void shard_histograms(const Storage* x, const Storage* y, unsigned rows,
                                  const Range<Storage>* global, uint32_t* partials) {
    __shared__ uint32_t joint[Bins * Bins];
    for (unsigned cell = threadIdx.x; cell < Bins * Bins; cell += blockDim.x) joint[cell] = 0;
    __syncthreads();

    // Every shard shares these global boundaries for both dimensions.
    const auto range = *global;
    if (admits_histogram(range)) {
        const Storage ix = Storage(Bins) / (range.max_x - range.min_x);
        const Storage iy = Storage(Bins) / (range.max_y - range.min_y);
        for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
             row += gridDim.x * blockDim.x) {
            const Storage vx = x[row], vy = y[row];
            if (isfinite(vx) && isfinite(vy)) {
                const auto bx = fixed_bin<Bins>(vx, range.min_x, ix);
                const auto by = fixed_bin<Bins>(vy, range.min_y, iy);
                atomicAdd(&joint[bx * Bins + by], 1U);
            }
        }
    }
    __syncthreads();
    for (unsigned cell = threadIdx.x; cell < Bins * Bins; cell += blockDim.x) {
        partials[blockIdx.x * Bins * Bins + cell] = joint[cell];
    }
}

template <unsigned Bins>
__global__ void merge_histograms(const uint32_t* partials, unsigned shards, uint64_t* joint) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= Bins * Bins) return;
    uint64_t count = 0;
    for (unsigned shard = 0; shard < shards; ++shard) count += partials[shard * Bins * Bins + cell];
    joint[cell] = count;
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
Measurements<Bins, Storage, Result> execute(
    const std::vector<Storage>& x, const std::vector<Storage>& y, unsigned shards
) {
    static_assert(Bins == 4 || Bins == 96);
    require(!x.empty() && x.size() == y.size() && x.size() <= kMaxRows &&
                shards > 0 && shards <= kMaxShards,
            "unsupported experimental shape");
    const auto rows = static_cast<unsigned>(x.size());
    DeviceArray<Storage> device_x(rows), device_y(rows);
    DeviceArray<Range<Storage>> partial_ranges(shards), range(1);
    DeviceArray<uint32_t> partial_histograms(shards * Bins * Bins);
    DeviceArray<uint64_t> joint(Bins * Bins);
    DeviceArray<Result> score(1);
    Stream stream;
    checked(cudaMemcpyAsync(device_x.get(), x.data(), device_x.bytes(), cudaMemcpyHostToDevice,
                            stream.stream), "copy feature");
    checked(cudaMemcpyAsync(device_y.get(), y.data(), device_y.bytes(), cudaMemcpyHostToDevice,
                            stream.stream), "copy target");

    shard_ranges<<<shards, kThreads, 0, stream.stream>>>(device_x.get(), device_y.get(), rows,
                                                         partial_ranges.get());
    checked(cudaGetLastError(), "ranges");
    global_ranges<<<1, kThreads, 0, stream.stream>>>(partial_ranges.get(), shards, range.get());
    checked(cudaGetLastError(), "global range");
    shard_histograms<Bins><<<shards, kThreads, 0, stream.stream>>>(device_x.get(), device_y.get(),
        rows, range.get(), partial_histograms.get());
    checked(cudaGetLastError(), "histograms");
    merge_histograms<Bins><<<(Bins * Bins + kThreads - 1) / kThreads, kThreads, 0, stream.stream>>>(
        partial_histograms.get(), shards, joint.get());
    checked(cudaGetLastError(), "global histogram");
    finalize<Bins><<<1, Bins <= 4 ? 1 : kScoreThreads, 0, stream.stream>>>(
        joint.get(), range.get(), score.get());
    checked(cudaGetLastError(), "global estimator");
    checked(cudaStreamSynchronize(stream.stream), "finish CUDA MI");

    Measurements<Bins, Storage, Result> result;
    checked(cudaMemcpy(result.joint.data(), joint.get(), joint.bytes(), cudaMemcpyDeviceToHost),
            "read joint");
    checked(cudaMemcpy(&result.range, range.get(), range.bytes(), cudaMemcpyDeviceToHost),
            "read ranges");
    checked(cudaMemcpy(&result.score, score.get(), score.bytes(), cudaMemcpyDeviceToHost),
            "read score");
    return result;
}

template <unsigned Bins, typename T>
std::array<uint64_t, Bins * Bins> host_histogram(const std::vector<T>& x,
    const std::vector<T>& y, Range<T>& range) {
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
    for (size_t row = 0; row < x.size(); ++row) {
        if (!std::isfinite(x[row]) || !std::isfinite(y[row])) continue;
        ++joint[Bins * index(x[row], range.min_x, range.max_x) +
            index(y[row], range.min_y, range.max_y)];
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

    const uint32_t col = 0, metric = GAFIME_METRIC_MUTUAL_INFO;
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
    base.combo_indices = {&col, 1};
    base.metric_ids = {&metric, 1};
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

}  // namespace

int main() {
    try {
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
