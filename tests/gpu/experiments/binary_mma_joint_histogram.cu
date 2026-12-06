// Standalone, opt-in experiment for #128. The inputs are already quantized.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Bin = std::uint8_t;
using Count = unsigned long long;  // CUDA atomicAdd overload.
static_assert(sizeof(Count) == 8);

constexpr Bin kExcluded = 255;
constexpr unsigned kMaxBins = 96;
constexpr unsigned kMaxRows = 1U << 24;
constexpr unsigned kRowsPerBlock = 1024;
constexpr unsigned kBlockThreads = 128;
constexpr unsigned kWarpSize = 32;
constexpr unsigned kWordsPerBlock = kRowsPerBlock / kWarpSize;

enum class Route { scalar, bmma };

const char* route_name(Route route) {
    return route == Route::bmma ? "binary-mma" : "scalar-shared";
}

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

constexpr std::size_t shared_bytes(Route route, unsigned bins) {
    return route == Route::bmma ? 2 * bins * kWordsPerBlock * sizeof(unsigned)
                                : bins * bins * sizeof(unsigned);
}

// A separately compiled compute_75 image can be JITed on a newer device
// without adding the BMMA path. Inspect the loaded image as well as the device.
__global__ void image_supports_bmma(unsigned* supported) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *supported = 1;
#else
    *supported = 0;
#endif
}

__global__ void scalar_joint(const Bin* x, const Bin* y, unsigned rows, unsigned bins,
                             Count* output) {
    extern __shared__ unsigned histogram[];
    for (unsigned i = threadIdx.x; i < bins * bins; i += blockDim.x) {
        histogram[i] = 0;
    }
    __syncthreads();

    const unsigned start = blockIdx.x * kRowsPerBlock;
    const unsigned end = min(start + kRowsPerBlock, rows);
    for (unsigned i = start + threadIdx.x; i < end; i += blockDim.x) {
        if (x[i] < bins && y[i] < bins) {
            atomicAdd(&histogram[x[i] * bins + y[i]], 1U);
        }
    }
    __syncthreads();

    for (unsigned i = threadIdx.x; i < bins * bins; i += blockDim.x) {
        if (histogram[i] != 0) {
            atomicAdd(&output[i], static_cast<Count>(histogram[i]));
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ void pack_word(unsigned* words, unsigned word_index, unsigned lane, unsigned bins,
                          unsigned bin) {
    const unsigned members = __match_any_sync(0xffffffffU, bin);
    // One lane writes each present bin for this word. Absent bins stay zero.
    if (bin < bins && lane == static_cast<unsigned>(__ffs(members) - 1)) {
        words[bin * kWordsPerBlock + word_index] = members;
    }
}
#endif

__global__ void bmma_joint(const Bin* x, const Bin* y, unsigned rows, unsigned bins,
                           Count* output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ unsigned packed[];
    unsigned* x_words = packed;
    unsigned* y_words = packed + bins * kWordsPerBlock;
    for (unsigned i = threadIdx.x; i < 2 * bins * kWordsPerBlock; i += blockDim.x) {
        packed[i] = 0;
    }
    __syncthreads();

    const unsigned lane = threadIdx.x % kWarpSize;
    const unsigned warp = threadIdx.x / kWarpSize;
    const unsigned start = blockIdx.x * kRowsPerBlock;
    const unsigned tile_rows = min(kRowsPerBlock, rows - start);
    const unsigned active_words = div_ceil(tile_rows, kWarpSize);
    for (unsigned word = warp; word < active_words; word += kBlockThreads / kWarpSize) {
        const unsigned i = word * kWarpSize + lane;
        const unsigned x_bin = i < tile_rows ? x[start + i] : kExcluded;
        const unsigned y_bin = i < tile_rows ? y[start + i] : kExcluded;
        pack_word(x_words, word, lane, bins, x_bin);
        pack_word(y_words, word, lane, bins, y_bin);
    }
    __syncthreads();

    // PTX fragment layout: a lane group owns an A bin and a B bin.
    // Its four members each load a 32-row word and own two output columns.
    constexpr unsigned kMatrixBins = 8;
    constexpr unsigned kWordsPerMatrix = 4;
    const unsigned group = lane / 4;
    const unsigned member = lane % 4;
    const unsigned tiles = div_ceil(bins, kMatrixBins);
    for (unsigned tile = warp; tile < tiles * tiles; tile += kBlockThreads / kWarpSize) {
        const unsigned x_bin = (tile / tiles) * kMatrixBins + group;
        const unsigned y_base = (tile % tiles) * kMatrixBins;
        const unsigned y_bin = y_base + group;
        int count0 = 0;
        int count1 = 0;
        for (unsigned word = 0; word < active_words; word += kWordsPerMatrix) {
            const unsigned a = x_bin < bins
                ? x_words[x_bin * kWordsPerBlock + word + member] : 0U;
            const unsigned b = y_bin < bins
                ? y_words[y_bin * kWordsPerBlock + word + member] : 0U;
            asm("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
                "{%0, %1}, {%2}, {%3}, {%0, %1};"
                : "+r"(count0), "+r"(count1)
                : "r"(a), "r"(b));
        }
        const unsigned col = y_base + 2 * member;
        if (x_bin < bins && col < bins && count0 != 0) {
            atomicAdd(&output[x_bin * bins + col], static_cast<Count>(count0));
        }
        if (x_bin < bins && col + 1 < bins && count1 != 0) {
            atomicAdd(&output[x_bin * bins + col + 1], static_cast<Count>(count1));
        }
    }
#else
    // A lower-architecture image is selected only for scalar execution.
    (void)x;
    (void)y;
    (void)rows;
    (void)bins;
    (void)output;
#endif
}

Route select(std::string_view requested, const cudaDeviceProp& prop, bool image_has_bmma,
             unsigned bins) {
    const bool supported = prop.major >= 8 && image_has_bmma
        && shared_bytes(Route::bmma, bins) <= prop.sharedMemPerBlock;
    if (requested == "binary-mma" && !supported) {
        throw std::runtime_error("binary-mma requires a capable device, CUDA image and block scratch");
    }
    const Route result = requested != "scalar-shared" && supported ? Route::bmma : Route::scalar;
    if (shared_bytes(result, bins) > prop.sharedMemPerBlock) {
        throw std::runtime_error("device block scratch cannot fit the requested histogram");
    }
    return result;
}

void validate(const std::vector<Bin>& x, const std::vector<Bin>& y, unsigned bins) {
    if (bins < 2 || bins > kMaxBins || x.empty() || x.size() > kMaxRows || x.size() != y.size()) {
        throw std::invalid_argument("expected equal nonempty inputs and 2 to 96 bins");
    }
    const auto bad_bin = [bins](Bin bin) { return bin >= bins && bin != kExcluded; };
    if (std::any_of(x.begin(), x.end(), bad_bin) || std::any_of(y.begin(), y.end(), bad_bin)) {
        throw std::invalid_argument("bin exceeds the histogram domain");
    }
}

std::vector<Count> cpu_joint(const std::vector<Bin>& x, const std::vector<Bin>& y, unsigned bins) {
    std::vector<Count> counts(bins * bins);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (x[i] != kExcluded && y[i] != kExcluded) {
            ++counts[static_cast<unsigned>(x[i]) * bins + y[i]];
        }
    }
    return counts;
}

enum class Pattern { uniform, constant, skewed, excluded };

const char* pattern_name(Pattern pattern) {
    switch (pattern) {
        case Pattern::uniform: return "uniform";
        case Pattern::constant: return "constant";
        case Pattern::skewed: return "skewed";
        case Pattern::excluded: return "excluded";
    }
    throw std::logic_error("unknown pattern");
}

struct Shape {
    unsigned rows;
    unsigned bins;
    Pattern pattern;
};

void run_case(const Shape& shape, Route route, bool bench) {
    const auto [rows, bins, pattern] = shape;
    std::vector<Bin> x(rows);
    std::vector<Bin> y(rows);
    std::mt19937 random{128U};
    for (unsigned i = 0; i < rows; ++i) {
        x[i] = static_cast<Bin>(random() % bins);
        y[i] = static_cast<Bin>(random() % bins);
        if (pattern == Pattern::constant || (pattern == Pattern::skewed && i % 16 != 0)) {
            x[i] = static_cast<Bin>(bins - 1);
            y[i] = 0;
        }
        if (pattern == Pattern::excluded) {
            if (i % 5 == 0) x[i] = kExcluded;
            if (i % 7 == 0) y[i] = kExcluded;
        }
    }
    validate(x, y, bins);
    const auto oracle = cpu_joint(x, y, bins);

    const unsigned blocks = div_ceil(rows, kRowsPerBlock);
    DeviceBuffer<Bin> dx(rows);
    DeviceBuffer<Bin> dy(rows);
    DeviceBuffer<Count> output(bins * bins);
    CUDA_CHECK(cudaMemcpy(dx.get(), x.data(), rows * sizeof(Bin), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy.get(), y.data(), rows * sizeof(Bin), cudaMemcpyHostToDevice));
    const auto launch = [&] {
        CUDA_CHECK(cudaMemsetAsync(output.get(), 0, oracle.size() * sizeof(Count)));
        if (route == Route::bmma) {
            bmma_joint<<<blocks, kBlockThreads, shared_bytes(route, bins)>>>(
                dx.get(), dy.get(), rows, bins, output.get());
        } else {
            scalar_joint<<<blocks, kBlockThreads, shared_bytes(route, bins)>>>(
                dx.get(), dy.get(), rows, bins, output.get());
        }
        CUDA_CHECK(cudaGetLastError());
    };

    launch();
    std::vector<Count> actual(oracle.size());
    CUDA_CHECK(cudaMemcpy(actual.data(), output.get(), actual.size() * sizeof(Count),
                          cudaMemcpyDeviceToHost));
    if (actual != oracle) {
        throw std::runtime_error("joint histogram differed from the independent CPU oracle");
    }

    std::printf("%s,%u,%u,%s,%zu,pass", route_name(route), rows, bins, pattern_name(pattern),
                shared_bytes(route, bins));
    if (bench) {
        Event start;
        Event finish;
        constexpr unsigned kRepeats = 8;
        for (unsigned sample = 0; sample < 5; ++sample) {
            CUDA_CHECK(cudaEventRecord(start.get()));
            for (unsigned repeat = 0; repeat < kRepeats; ++repeat) {
                launch();
            }
            CUDA_CHECK(cudaEventRecord(finish.get()));
            CUDA_CHECK(cudaEventSynchronize(finish.get()));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), finish.get()));
            std::printf(",%.6f", static_cast<double>(ms) / kRepeats);
        }
    }
    std::printf("\n");
}

int run(int argc, char** argv) {
    if (argc != 3 || (std::string_view(argv[1]) != "check" && std::string_view(argv[1]) != "bench")) {
        throw std::invalid_argument("usage: binary_mma_joint_histogram {check|bench} "
                                    "{auto|scalar-shared|binary-mma}");
    }
    const bool bench = std::string_view(argv[1]) == "bench";
    const std::string_view requested = argv[2];
    if (requested != "auto" && requested != "scalar-shared" && requested != "binary-mma") {
        throw std::invalid_argument("unknown joint histogram route");
    }

    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    bool image_has_bmma = false;
    if (requested != "scalar-shared" && prop.major >= 8) {
        DeviceBuffer<unsigned> probe(1);
        image_supports_bmma<<<1, 1>>>(probe.get());
        CUDA_CHECK(cudaGetLastError());
        unsigned supported = 0;
        CUDA_CHECK(cudaMemcpy(&supported, probe.get(), sizeof(supported), cudaMemcpyDeviceToHost));
        image_has_bmma = supported == 1;
    }
    int driver = 0;
    int runtime = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    std::printf("device=%s,sm=%d%d,driver_api=%d,runtime=%d,requested=%s\n",
                prop.name, prop.major, prop.minor, driver, runtime, argv[2]);
    std::printf("actual_route,rows,bins,pattern,block_scratch_bytes,cpu_oracle");
    if (bench) std::printf(",sample_1_ms,sample_2_ms,sample_3_ms,sample_4_ms,sample_5_ms");
    std::printf("\n");

    if (bench) {
        for (const Shape& shape : {Shape{(1U << 20) + 3, 8, Pattern::uniform},
                                  Shape{(1U << 20) + 3, 96, Pattern::uniform},
                                  Shape{(1U << 20) + 3, 96, Pattern::skewed}}) {
            run_case(shape, select(requested, prop, image_has_bmma, shape.bins), true);
        }
    } else {
        for (const Shape& shape : {Shape{1, 2, Pattern::excluded},
                                  Shape{31, 7, Pattern::uniform},
                                  Shape{127, 8, Pattern::uniform},
                                  Shape{129, 9, Pattern::uniform},
                                  Shape{1023, 17, Pattern::excluded},
                                  Shape{1024, 96, Pattern::constant},
                                  Shape{1025, 96, Pattern::uniform},
                                  Shape{8193, 96, Pattern::skewed}}) {
            run_case(shape, select(requested, prop, image_has_bmma, shape.bins), false);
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
