// Standalone experiment for the dot-product stage of centered statistics (#128).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr unsigned kRowsPerChunk = 256;
constexpr unsigned kThreads = 128;
constexpr unsigned kWarpSize = 32;
constexpr unsigned kMaxRows = 1U << 18;
constexpr unsigned kMaxCandidates = 64;
constexpr unsigned kMaxTargets = 16;

struct Shape {
    unsigned rows;
    unsigned candidates;
    unsigned targets;
    bool exact;
};

enum class Route { scalar, dmma };

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

#define CUDA_CHECK(call) cuda_check((call), #call)

template <typename T>
class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }

  private:
    T* data_ = nullptr;
};

class Event {
  public:
    Event() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const { return event_; }

  private:
    cudaEvent_t event_{};
};

__host__ __device__ constexpr unsigned div_ceil(unsigned value, unsigned divisor) {
    return (value + divisor - 1) / divisor;
}

__global__ void dmma_image_version(unsigned* version) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *version = __CUDA_ARCH__;
#else
    *version = 0;
#endif
}

__global__ void scalar_partials(const double* x, const double* y, Shape shape, unsigned tasks,
                                double* partials) {
    const unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= tasks) return;
    const unsigned cells = shape.candidates * shape.targets;
    const unsigned chunk = task / cells;
    const unsigned cell = task % cells;
    const auto* candidate = x + (cell / shape.targets) * shape.rows;
    const auto* target = y + (cell % shape.targets) * shape.rows;
    const unsigned start = chunk * kRowsPerChunk;
    const unsigned end = min(start + kRowsPerChunk, shape.rows);
    double sum = 0;
    for (unsigned row = start; row < end; ++row) {
        sum = __fma_rn(candidate[row], target[row], sum);
    }
    partials[task] = sum;
}

__global__ void dmma_partials(const double* x, const double* y, Shape shape, unsigned tasks,
                              double* partials) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned kTile = 8;
    constexpr unsigned kDepth = 4;
    const unsigned task = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    if (task >= tasks) return;  // The entire warp has the same task.
    const unsigned lane = threadIdx.x % kWarpSize;
    const unsigned group = lane / 4;
    const unsigned member = lane % 4;
    const unsigned target_tiles = div_ceil(shape.targets, kTile);
    const unsigned tiles_per_chunk = div_ceil(shape.candidates, kTile) * target_tiles;
    const unsigned tile = task % tiles_per_chunk;
    const unsigned chunk = task / tiles_per_chunk;
    const unsigned x_index = (tile / target_tiles) * kTile + group;
    const unsigned y_base = (tile % target_tiles) * kTile;
    const unsigned y_index = y_base + group;
    const unsigned start = chunk * kRowsPerChunk;
    const unsigned end = min(start + kRowsPerChunk, shape.rows);

    double sum0 = 0;
    double sum1 = 0;
    for (unsigned row = start; row < end; row += kDepth) {
        const unsigned sample = row + member;
        const double a = x_index < shape.candidates && sample < end
            ? x[x_index * shape.rows + sample] : 0.0;
        const double b = y_index < shape.targets && sample < end
            ? y[y_index * shape.rows + sample] : 0.0;
        asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
            "{%0, %1}, {%2}, {%3}, {%0, %1};"
            : "+d"(sum0), "+d"(sum1) : "d"(a), "d"(b));
    }

    if (x_index < shape.candidates) {
        const unsigned y_column = y_base + 2 * member;
        const unsigned offset = (chunk * shape.candidates + x_index) * shape.targets;
        if (y_column < shape.targets) partials[offset + y_column] = sum0;
        if (y_column + 1 < shape.targets) partials[offset + y_column + 1] = sum1;
    }
#else
    // The host selects scalar for a lower-architecture image.
    (void)x;
    (void)y;
    (void)shape;
    (void)tasks;
    (void)partials;
#endif
}

__global__ void merge_partials(const double* partials, unsigned chunks, unsigned cells,
                               double* output) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    double sum = 0;
    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
        sum += partials[chunk * cells + cell];
    }
    output[cell] = sum;
}

void validate(const Shape& s) {
    if (s.rows == 0 || s.rows > kMaxRows || s.candidates == 0 ||
        s.candidates > kMaxCandidates || s.targets == 0 || s.targets > kMaxTargets) {
        throw std::invalid_argument("centered dot fixture exceeds experiment bounds");
    }
}

std::vector<double> centered_inputs(unsigned count, const Shape& s, std::mt19937& random) {
    std::vector<double> inputs(count * s.rows);
    for (unsigned v = 0; v < count; ++v) {
        for (unsigned row = 0; row + 1 < s.rows; row += 2) {
            const double value = s.exact ? static_cast<int>(random() % 65U) - 32
                                        : (static_cast<int>(random() % 257U) - 128) / 97.0;
            inputs[v * s.rows + row] = value;
            inputs[v * s.rows + row + 1] = -value;
        }
    }
    // Antisymmetric pairs and the initial zero at an odd last row give exact means.
    return inputs;
}

long double verify(const Shape& s, const std::vector<double>& x, const std::vector<double>& y,
                   const std::vector<double>& actual) {
    long double max_scaled = 0;
    for (unsigned candidate = 0; candidate < s.candidates; ++candidate) {
        for (unsigned target = 0; target < s.targets; ++target) {
            long double sum = 0;
            long double magnitude = 0;
            for (unsigned row = 0; row < s.rows; ++row) {
                const long double product = static_cast<long double>(x[candidate * s.rows + row])
                    * static_cast<long double>(y[target * s.rows + row]);
                sum += product;
                magnitude += std::abs(product);
            }
            const double result = actual[candidate * s.targets + target];
            const long double scaled = std::abs(result - sum) / std::max(1.0L, magnitude);
            const long double allowance = s.exact ? 0.0L : 8.0L
                * (kRowsPerChunk + div_ceil(s.rows, kRowsPerChunk))
                * std::numeric_limits<double>::epsilon();
            if (!std::isfinite(result) || scaled > allowance) {
                throw std::runtime_error("centered dot disagreed with the CPU oracle");
            }
            max_scaled = std::max(max_scaled, scaled);
        }
    }
    return max_scaled;
}

void run_case(const Shape& s, Route route, bool bench) {
    validate(s);
    std::mt19937 random{128U};
    const auto x = centered_inputs(s.candidates, s, random);
    const auto y = centered_inputs(s.targets, s, random);
    const unsigned chunks = div_ceil(s.rows, kRowsPerChunk);
    const unsigned cells = s.candidates * s.targets;
    DeviceBuffer<double> dx(x.size());
    DeviceBuffer<double> dy(y.size());
    DeviceBuffer<double> partials(chunks * cells);
    DeviceBuffer<double> output(cells);
    CUDA_CHECK(cudaMemcpy(dx.get(), x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy.get(), y.data(), y.size() * sizeof(double), cudaMemcpyHostToDevice));

    const auto launch = [&] {
        if (route == Route::dmma) {
            const unsigned tasks = chunks * div_ceil(s.candidates, 8) * div_ceil(s.targets, 8);
            dmma_partials<<<div_ceil(tasks, kThreads / kWarpSize), kThreads>>>(
                dx.get(), dy.get(), s, tasks, partials.get());
        } else {
            const unsigned tasks = chunks * cells;
            scalar_partials<<<div_ceil(tasks, kThreads), kThreads>>>(
                dx.get(), dy.get(), s, tasks, partials.get());
        }
        CUDA_CHECK(cudaGetLastError());
        merge_partials<<<div_ceil(cells, kThreads), kThreads>>>(
            partials.get(), chunks, cells, output.get());
        CUDA_CHECK(cudaGetLastError());
    };
    launch();
    std::vector<double> actual(cells);
    CUDA_CHECK(cudaMemcpy(actual.data(), output.get(), cells * sizeof(double),
                          cudaMemcpyDeviceToHost));
    const auto error = verify(s, x, y, actual);
    std::printf("%s,%u,%u,%u,%s,%zu,%.6Le,pass",
                route == Route::dmma ? "fp64-mma" : "scalar-fma",
                s.rows, s.candidates, s.targets, s.exact ? "exact" : "moderate",
                chunks * cells * sizeof(double), error);
    if (bench) {
        Event start;
        Event end;
        constexpr unsigned kRepeats = 4;
        for (unsigned sample = 0; sample < 5; ++sample) {
            CUDA_CHECK(cudaEventRecord(start.get()));
            for (unsigned repeat = 0; repeat < kRepeats; ++repeat) launch();
            CUDA_CHECK(cudaEventRecord(end.get()));
            CUDA_CHECK(cudaEventSynchronize(end.get()));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), end.get()));
            std::printf(",%.6f", static_cast<double>(ms) / kRepeats);
        }
    }
    std::printf("\n");
}

#include "cuda_mma_pearson.cuh"
#include "cuda_mma_permutation.cuh"

int run(int argc, char** argv) {
    const std::string_view mode = argc == 3 ? argv[1] : "";
    const bool permutation = mode == "permutation" || mode == "bench-permutation" ||
                             mode == "permutation-ties";
    const bool pearson = mode == "pearson" || mode == "bench-pearson";
    if (!permutation && !pearson && mode != "check" && mode != "bench") {
        throw std::invalid_argument(
            "usage: fp64_mma_centered_dot {check|bench|pearson|bench-pearson|"
            "permutation|bench-permutation|permutation-ties} {auto|scalar-fma|fp64-mma}");
    }
    const bool bench = mode == "bench";
    const std::string_view requested = argv[2];
    if (requested != "auto" && requested != "scalar-fma" && requested != "fp64-mma") {
        throw std::invalid_argument("unknown centered dot route");
    }
    if (std::numeric_limits<long double>::digits <= std::numeric_limits<double>::digits) {
        throw std::runtime_error("this experiment requires a wider long-double CPU oracle");
    }

    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    unsigned image = 0;
    if (requested != "scalar-fma" && prop.major >= 8) {
        DeviceBuffer<unsigned> probe(1);
        dmma_image_version<<<1, 1>>>(probe.get());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&image, probe.get(), sizeof(image), cudaMemcpyDeviceToHost));
    }
    const bool can_dispatch_dmma = prop.major >= 8 && image >= 800;
    if (requested == "fp64-mma" && !can_dispatch_dmma) {
        throw std::runtime_error("fp64-mma requires a capable device and loaded CUDA image");
    }
    const Route route = requested != "scalar-fma" && can_dispatch_dmma ? Route::dmma : Route::scalar;
    int driver = 0;
    int runtime = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    std::printf("device=%s,sm=%d%d,image_dmma_arch=%u,driver_api=%d,runtime=%d,requested=%s\n",
                prop.name, prop.major, prop.minor, image, driver, runtime, argv[2]);
    if (permutation) {
        check_count_threshold();
        std::puts("rows,candidates,permutations,route,trial,position,max_abs_error,bank_ms,device_ms,wall_ms,oracle_hits,actual_hits");
        bool matches = true;
        const bool mma = route == Route::dmma;
        if (mode == "permutation-ties") {
            // Power-of-two chunk boundaries and the ragged Pearson control.
            for (const unsigned n : {255U, 256U, 257U, 511U, 512U, 513U, 517U, 1023U, 1024U, 1025U}) {
                matches &= permutation_case({n, 3, 16, true}, mma, false);
            }
        } else if (mode == "permutation") {
            matches = permutation_case({517, 11, 9, false}, mma, false);
        } else {
            for (const unsigned targets : {8U, 16U}) {
                matches &= permutation_case({65539, 32, targets, false}, mma, true);
            }
        }
        if (!matches) throw std::runtime_error("score tolerance did not preserve exact maxT decisions");
        return 0;
    }
    if (pearson) {
        const bool timing = std::string_view(argv[1]) == "bench-pearson";
        std::puts("input_bits,rows,candidates,targets,route,trial,position,scratch_bytes,max_abs_error,device_ms,wall_ms");
        for (const unsigned targets : {1U, 8U, 16U}) {
            Shape shape = timing ? Shape{65539, 32, targets, false} : Shape{517, 11, targets, false};
            pearson_case<float>(shape, route == Route::dmma, timing);
            pearson_case<double>(shape, route == Route::dmma, timing);
        }
        return 0;
    }
    std::printf("actual_route,rows,candidates,targets,fixture,partial_bytes,max_scaled_error,oracle");
    if (bench) std::printf(",sample_1_ms,sample_2_ms,sample_3_ms,sample_4_ms,sample_5_ms");
    std::printf("\n");

    if (bench) {
        for (const Shape& shape : {Shape{65539, 32, 1, false}, Shape{65539, 32, 8, false}}) {
            run_case(shape, route, true);
        }
    } else {
        for (const Shape& shape : {Shape{7, 1, 1, true},
                                  Shape{259, 7, 5, true},
                                  Shape{515, 11, 9, false},
                                  Shape{1024, 16, 7, true},
                                  Shape{1025, 17, 8, false}}) {
            run_case(shape, route, false);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
