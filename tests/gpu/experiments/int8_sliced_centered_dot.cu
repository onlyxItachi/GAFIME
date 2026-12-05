// Standalone fixed-point Tensor Core experiment for centered statistics (#128).
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using Wide = __int128;
constexpr unsigned kDigitBits = 7;
constexpr unsigned kDigitMax = (1U << kDigitBits) - 1;
constexpr unsigned kChunk = 256;
constexpr unsigned kThreads = 128;
constexpr unsigned kWarp = 32;
constexpr unsigned kMaxRows = 1U << 17;
constexpr unsigned kMaxCandidates = 64;
constexpr unsigned kMaxTargets = 16;
static_assert(kChunk * kDigitMax * kDigitMax * 7 < (1U << 25));
static_assert(sizeof(Wide) == 16);
static_assert(std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits);

struct Shape {
    unsigned rows;
    unsigned candidates;
    unsigned targets;

    unsigned cells() const { return candidates * targets; }
    unsigned vectors() const { return candidates + targets; }
};

enum class Mode { scalar, grid24, grid34, grid48, rounded48, automatic };
enum class Fixture { grid24, grid48, rounded48 };
enum class Path { scalar, int8, rejected };

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call)

template <typename T>
class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count != 0) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), bytes()));
    }
    ~DeviceBuffer() { if (data_ != nullptr) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

  private:
    T* data_ = nullptr;
    std::size_t count_;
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

__host__ __device__ constexpr unsigned div_ceil(unsigned size, unsigned divisor) {
    return (size + divisor - 1) / divisor;
}

Shape checked_shape(Shape shape, std::size_t input_count) {
    if (shape.rows == 0 || shape.rows > kMaxRows || shape.candidates == 0 ||
        shape.candidates > kMaxCandidates || shape.targets == 0 ||
        shape.targets > kMaxTargets) {
        throw std::invalid_argument("centered dot shape exceeds experiment bounds");
    }
    if (input_count != shape.rows * shape.vectors()) {
        throw std::invalid_argument("centered dot input does not match its shape");
    }
    return shape;
}

__global__ void image_supports_int8(bool* supported) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    *supported = true;
#else
    *supported = false;
#endif
}

bool has_int8_mma() {
    int device = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    if (properties.major < 8) return false;
    DeviceBuffer<bool> flag(1);
    image_supports_int8<<<1, 1>>>(flag.get());
    CUDA_CHECK(cudaGetLastError());
    bool supported = false;
    CUDA_CHECK(cudaMemcpy(&supported, flag.get(), sizeof(supported), cudaMemcpyDeviceToHost));
    return supported;
}

template <unsigned Fraction>
constexpr unsigned kPlanes = div_ceil(Fraction + 1, kDigitBits);

// Layout is [digit plane][vector][word]. Each word holds four successive
// rows, low byte first. All planes of every padded row are written as zeros.
template <unsigned Fraction, typename Storage>
__global__ void split_inputs(const Storage* source, unsigned rows, unsigned vectors,
                             unsigned stride, bool round, unsigned* invalid,
                             std::uint32_t* packed) {
    const unsigned word = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned plane_size = vectors * stride;
    if (word >= plane_size) return;
    const unsigned vector = word / stride;
    const unsigned first = 4 * (word % stride);
    std::uint32_t digits[kPlanes<Fraction>]{};
    bool rejected = false;
    for (unsigned byte = 0; byte < 4 && first + byte < rows; ++byte) {
        const double value = static_cast<double>(source[vector * rows + first + byte]);
        if (!(fabs(value) <= 1.0)) {  // Also rejects NaN and either infinity.
            rejected = true;
            continue;
        }
        const double scaled = value * static_cast<double>(1ULL << Fraction);
        const long long fixed = __double2ll_rn(scaled);
        if (!round && static_cast<double>(fixed) != scaled) {
            rejected = true;
            continue;
        }
        const auto magnitude = static_cast<unsigned long long>(fixed < 0 ? -fixed : fixed);
#pragma unroll
        for (unsigned plane = 0; plane < kPlanes<Fraction>; ++plane) {
            const int digit = static_cast<int>((magnitude >> (kDigitBits * plane)) & kDigitMax);
            const auto bits = static_cast<std::uint8_t>(fixed < 0 ? -digit : digit);
            digits[plane] |= static_cast<std::uint32_t>(bits) << (8 * byte);
        }
    }
    if (rejected) atomicOr(invalid, 1U);
#pragma unroll
    for (unsigned plane = 0; plane < kPlanes<Fraction>; ++plane) {
        packed[plane * plane_size + word] = digits[plane];
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ std::uint32_t read_word(const std::uint32_t* plane, unsigned vector,
                                   unsigned limit, unsigned stride, unsigned word) {
    return vector < limit ? plane[vector * stride + word] : 0U;
}
#endif

template <unsigned Planes>
__global__ void mma_partials(const std::uint32_t* packed, Shape shape, unsigned stride,
                             unsigned tasks, Wide* partials) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned kTileCandidates = 16;
    constexpr unsigned kTileTargets = 8;
    constexpr unsigned kDepth = 32;
    constexpr unsigned kDiagonals = 2 * Planes - 1;
    const unsigned task = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
    if (task >= tasks) return;  // All lanes agree on the tile.
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned group = lane / 4;
    const unsigned member = lane % 4;
    const unsigned target_tiles = div_ceil(shape.targets, kTileTargets);
    const unsigned tiles = div_ceil(shape.candidates, kTileCandidates) * target_tiles;
    const unsigned chunk = task / tiles;
    const unsigned tile = task % tiles;
    const unsigned x_row = (tile / target_tiles) * kTileCandidates + group;
    const unsigned y_base = (tile % target_tiles) * kTileTargets;
    const unsigned y_column = y_base + group;
    const unsigned plane_size = (shape.candidates + shape.targets) * stride;
    int diagonal[kDiagonals][4]{};

    for (unsigned row = 0; row < kChunk; row += kDepth) {
        // PTX m16n8k32, signed byte operands, A row-major and B column-major.
        const unsigned word = (chunk * kChunk + row) / 4 + member;
        std::uint32_t a[Planes][4];
        std::uint32_t b[Planes][2];
#pragma unroll
        for (unsigned plane = 0; plane < Planes; ++plane) {
            const auto* left = packed + plane_size * plane;
            const auto* right = left + shape.candidates * stride;
            a[plane][0] = read_word(left, x_row, shape.candidates, stride, word);
            a[plane][1] = read_word(left, x_row + 8, shape.candidates, stride, word);
            a[plane][2] = read_word(left, x_row, shape.candidates, stride, word + 4);
            a[plane][3] = read_word(left, x_row + 8, shape.candidates, stride, word + 4);
            b[plane][0] = read_word(right, y_column, shape.targets, stride, word);
            b[plane][1] = read_word(right, y_column, shape.targets, stride, word + 4);
        }
#pragma unroll
        for (unsigned i = 0; i < Planes; ++i) {
#pragma unroll
            for (unsigned j = 0; j < Planes; ++j) {
                auto& d = diagonal[i + j];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),
                      "r"(b[j][0]), "r"(b[j][1]));
            }
        }
    }
#pragma unroll
    for (unsigned cell = 0; cell < 4; ++cell) {
        const unsigned x_index = x_row + (cell >= 2 ? 8 : 0);
        const unsigned y_index = y_base + 2 * member + cell % 2;
        if (x_index < shape.candidates && y_index < shape.targets) {
            Wide result = 0;
#pragma unroll
            for (unsigned d = kDiagonals; d > 0; --d) {
                result = result * (1U << kDigitBits) + diagonal[d - 1][cell];
            }
            partials[(chunk * shape.candidates + x_index) * shape.targets + y_index] = result;
        }
    }
#else
    // Explicit requests are checked against both device and loaded image.
    (void)packed;
    (void)shape;
    (void)stride;
    (void)tasks;
    (void)partials;
#endif
}

template <typename Storage, typename Result>
__global__ void scalar_partials(const Storage* input, Shape shape, unsigned tasks,
                                Result* partials) {
    const unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= tasks) return;
    const unsigned cells = shape.candidates * shape.targets;
    const unsigned cell = task % cells;
    const auto* x = input + (cell / shape.targets) * shape.rows;
    const auto* y = input + (shape.candidates + cell % shape.targets) * shape.rows;
    const unsigned start = (task / cells) * kChunk;
    Result sum = 0;
    for (unsigned row = start; row < min(start + kChunk, shape.rows); ++row) {
        if constexpr (std::is_same_v<Result, float>) {
            sum = __fmaf_rn(x[row], y[row], sum);
        } else {
            sum = __fma_rn(x[row], y[row], sum);
        }
    }
    partials[task] = sum;
}

template <typename T, typename Result>
__global__ void merge(const T* partials, unsigned chunks, unsigned cells, Result scale,
                      Result* output) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    T sum = 0;
    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
        sum += partials[chunk * cells + cell];
    }
    output[cell] = static_cast<Result>(sum) * scale;
}

template <typename Storage, typename Result = double>
class Execution {
  public:
    Execution(Shape shape, const std::vector<Storage>& input, Mode mode, bool int8_supported)
        : shape_(checked_shape(shape, input.size())), mode_(mode),
          chunks_(div_ceil(shape_.rows, kChunk)),
          stride_(chunks_ * kChunk / 4),
          use_int8_(mode != Mode::scalar && int8_supported),
          planes_(std::is_same_v<Storage, float> ? kPlanes<34>
                  : mode == Mode::grid24 ? kPlanes<24> : kPlanes<48>),
          input_(input.size()),
          packed_(use_int8_ ? planes_ * shape.vectors() * stride_ : 0),
          invalid_(use_int8_ ? 1 : 0),
          wide_(use_int8_ ? chunks_ * shape.cells() : 0),
          scalar_(mode == Mode::scalar || mode == Mode::automatic ? chunks_ * shape.cells() : 0),
          output_(shape.cells()) {
        CUDA_CHECK(cudaMemcpy(input_.get(), input.data(), input_.bytes(), cudaMemcpyHostToDevice));
    }

    Path launch() {
        if (mode_ != Mode::scalar) {
            if (use_int8_ && launch_int8_for_storage()) {
                return Path::int8;
            }
            if (mode_ != Mode::automatic) return Path::rejected;
        }
        scalar_partials<<<div_ceil(chunks_ * shape_.cells(), kThreads), kThreads>>>(
            input_.get(), shape_, chunks_ * shape_.cells(), scalar_.get());
        CUDA_CHECK(cudaGetLastError());
        merge<<<div_ceil(shape_.cells(), kThreads), kThreads>>>(
            scalar_.get(), chunks_, shape_.cells(), Result(1), output_.get());
        CUDA_CHECK(cudaGetLastError());
        return Path::scalar;
    }

    std::vector<Result> read() {
        std::vector<Result> result(shape_.cells());
        CUDA_CHECK(cudaMemcpy(result.data(), output_.get(), output_.bytes(), cudaMemcpyDeviceToHost));
        return result;
    }

    std::size_t scratch_bytes() const {
        return packed_.bytes() + invalid_.bytes() + wide_.bytes() + scalar_.bytes();
    }

  private:
    bool launch_int8_for_storage() {
        if constexpr (std::is_same_v<Storage, float>) {
            return launch_int8<34>();
        } else {
            return mode_ == Mode::grid24 ? launch_int8<24>() : launch_int8<48>();
        }
    }

    template <unsigned Fraction>
    bool launch_int8() {
        CUDA_CHECK(cudaMemset(invalid_.get(), 0, invalid_.bytes()));
        split_inputs<Fraction><<<div_ceil(shape_.vectors() * stride_, kThreads), kThreads>>>(
            input_.get(), shape_.rows, shape_.vectors(), stride_, mode_ == Mode::rounded48,
            invalid_.get(), packed_.get());
        CUDA_CHECK(cudaGetLastError());
        unsigned invalid = 0;
        CUDA_CHECK(cudaMemcpy(&invalid, invalid_.get(), sizeof(invalid), cudaMemcpyDeviceToHost));
        if (invalid != 0) return false;

        const unsigned tasks = chunks_ * div_ceil(shape_.candidates, 16)
            * div_ceil(shape_.targets, 8);
        mma_partials<kPlanes<Fraction>><<<div_ceil(tasks, kThreads / kWarp), kThreads>>>(
            packed_.get(), shape_, stride_, tasks, wide_.get());
        CUDA_CHECK(cudaGetLastError());
        merge<<<div_ceil(shape_.cells(), kThreads), kThreads>>>(
            wide_.get(), chunks_, shape_.cells(), static_cast<Result>(std::ldexp(1.0, -2 * int(Fraction))),
            output_.get());
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    Shape shape_;
    Mode mode_;
    unsigned chunks_;
    unsigned stride_;
    bool use_int8_;
    unsigned planes_;
    DeviceBuffer<Storage> input_;
    DeviceBuffer<std::uint32_t> packed_;
    DeviceBuffer<unsigned> invalid_;
    DeviceBuffer<Wide> wide_;
    DeviceBuffer<Result> scalar_;
    DeviceBuffer<Result> output_;
};

unsigned fraction(Fixture fixture) {
    return fixture == Fixture::grid24 ? 24 : 48;
}

std::vector<double> centered_inputs(Shape shape, Fixture fixture) {
    std::mt19937 random(128);
    std::vector<double> input(shape.rows * shape.vectors());
    const unsigned bits = fixture == Fixture::rounded48 ? 53 : fraction(fixture);
    for (unsigned vector = 0; vector < shape.vectors(); ++vector) {
        for (unsigned row = 0; row + 1 < shape.rows; row += 2) {
            const auto high = static_cast<std::uint64_t>(random());
            const auto low = static_cast<std::uint64_t>(random());
            const auto magnitude = ((high << 32) | low) & ((1ULL << bits) - 1);
            double value = std::ldexp(static_cast<double>(magnitude), -int(bits));
            if (row == 0) value = 1.0;
            if (row == 2) value = std::ldexp(1.0, -int(bits));
            if ((random() & 1U) != 0) value = -value;
            if (shape.rows == kMaxRows) {
                // Full-magnitude same-sign, opposite-sign and cancelling dots.
                value = vector % 4 == 3 ? -1.0 : 1.0;
                if (vector % 2 != 0 && row % 4 != 0) value = -value;
            }
            // Adjacent antisymmetric pairs and any odd tail zero sum to zero.
            input[vector * shape.rows + row] = value;
            input[vector * shape.rows + row + 1] = -value;
        }
    }
    return input;
}

template <typename T>
auto bits(T value) {
    using Bits = std::conditional_t<sizeof(T) == sizeof(float), std::uint32_t, std::uint64_t>;
    return std::bit_cast<Bits>(value);
}

struct Errors {
    long double absolute = 0;
    long double normalized = 0;
};

template <typename Storage, typename Result>
Errors verify(Shape shape, unsigned fractional_bits, bool round_inputs, Path path,
              const std::vector<Storage>& input, const std::vector<Result>& output) {
    Errors errors;
    const int frac = static_cast<int>(fractional_bits);
    constexpr auto epsilon = std::numeric_limits<Result>::epsilon();
    constexpr auto reference_epsilon = std::numeric_limits<long double>::epsilon();
    const unsigned steps = kChunk + div_ceil(shape.rows, kChunk);
    for (unsigned i = 0; i < shape.candidates; ++i) {
        for (unsigned j = 0; j < shape.targets; ++j) {
            Wide fixed_sum = 0;
            long double reference = 0;
            long double magnitude = 0;
            for (unsigned r = 0; r < shape.rows; ++r) {
                const double x = input[i * shape.rows + r];
                const double y = input[(shape.candidates + j) * shape.rows + r];
                const long double term = static_cast<long double>(x) * y;
                reference += term;
                magnitude += std::abs(term);
                if (path == Path::int8) {
                    const Wide x_fixed = std::llrint(std::ldexp(x, frac));
                    const Wide y_fixed = std::llrint(std::ldexp(y, frac));
                    fixed_sum += x_fixed * y_fixed;
                }
            }
            const Result result = output[i * shape.targets + j];
            if (path == Path::int8 &&
                bits(result) != bits(std::ldexp(static_cast<Result>(fixed_sum), -2 * frac))) {
                throw std::runtime_error("MMA disagrees with the exact direct integer dot");
            }
            const long double error = std::abs(result - reference);
            const auto scale = std::max(1.0L, magnitude);
            const auto oracle_budget = 4 * (shape.rows + 1) * reference_epsilon * scale;
            const auto quantization = round_inputs
                ? std::ldexp(static_cast<long double>(shape.rows), -frac) : 0.0L;
            const auto budget = path == Path::int8
                ? quantization + epsilon * (scale + quantization) + oracle_budget
                : 4 * steps * epsilon * scale + oracle_budget;
            if (!std::isfinite(result) || error > budget) {
                throw std::runtime_error("dot exceeds floating oracle error allowance");
            }
            errors.absolute = std::max(errors.absolute, error);
            errors.normalized = std::max(errors.normalized, error / scale);
        }
    }
    return errors;
}

template <typename Run>
void report(Shape shape, Run& run, Path path, const Errors& errors, bool bench) {
    std::printf("%s,%u,%u,%u,%zu,%.9Le,%.9Le", path == Path::int8 ? "int8" : "scalar",
                shape.rows, shape.candidates, shape.targets, run.scratch_bytes(),
                errors.absolute, errors.normalized);
    if (bench) {
        constexpr int kRepeats = 4;
        Event start;
        Event end;
        for (int sample = 0; sample < 5; ++sample) {
            const auto wall_start = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaEventRecord(start.get()));
            for (int repeat = 0; repeat < kRepeats; ++repeat) {
                if (run.launch() != path) throw std::runtime_error("unstable dispatch");
            }
            CUDA_CHECK(cudaEventRecord(end.get()));
            CUDA_CHECK(cudaEventSynchronize(end.get()));
            const auto wall = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wall_start).count();
            float event_ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&event_ms, start.get(), end.get()));
            std::printf(",%.6f,%.6f", event_ms / kRepeats, wall / kRepeats);
        }
    }
    std::puts(",pass");
}

void run_case(Shape shape, Fixture fixture, Mode mode, bool int8_supported, bool bench) {
    const auto input = centered_inputs(shape, fixture);
    Execution run(shape, input, mode, int8_supported);
    const Path path = run.launch();
    const Path expected = mode == Mode::scalar || !int8_supported ? Path::scalar : Path::int8;
    if (path != expected) throw std::runtime_error("unexpected fixture dispatch");
    report(shape, run, path,
           verify(shape, fraction(fixture), fixture == Fixture::rounded48, path, input, run.read()),
           bench);
}

void check_rejection_and_fallback(Mode mode, bool int8_supported) {
    if (mode == Mode::scalar || (!int8_supported && mode != Mode::automatic)) return;
    constexpr Shape shape{4, 1, 1};
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double invalid_inputs[] = {nan, inf, -inf, std::nextafter(1.0, inf),
                                     std::ldexp(3.0, -49),
                                     std::numeric_limits<double>::denorm_min()};
    for (const double invalid : invalid_inputs) {
        const bool in_rounding_domain = std::abs(invalid) <= 1.0;
        const std::vector<double> input{invalid, -invalid, 0.0, -0.0, 1.0, -1.0, 0.0, -0.0};
        Execution run(shape, input, mode, int8_supported);
        const Path result = run.launch();
        if (mode == Mode::automatic) {
            Execution baseline(shape, input, Mode::scalar, int8_supported);
            baseline.launch();
            if (result != Path::scalar) throw std::runtime_error("expected scalar fallback");
            const double actual = run.read()[0];
            const double expected = baseline.read()[0];
            if (!(std::isnan(actual) && std::isnan(expected)) && bits(actual) != bits(expected)) {
                throw std::runtime_error("scalar fallback changed the input or result");
            }
        } else if (mode == Mode::rounded48 && in_rounding_domain) {
            if (result != Path::int8) throw std::runtime_error("expected bounded rounding");
            verify(shape, 48, true, result, input, run.read());
        } else if (result != Path::rejected) {
            throw std::runtime_error("explicit MMA request accepted an ineligible input");
        }
    }
    std::puts("input-disposition,pass");
}

void check_final_rounding(Mode mode, bool int8_supported) {
    if (!int8_supported || mode == Mode::grid24 || mode == Mode::scalar) return;
    constexpr Shape shape{6, 1, 1};
    struct Case {
        double midpoint;
        double low_term;
        double rounded;
    };
    // The middle pair contributes 2^-53 or 3 * 2^-53. The last pair can
    // perturb that exact midpoint by only 2^-95 in either direction.
    const Case cases[] = {{0x1p-28, 0, 1.0}, {0x1p-28, -0x1p-48, 1.0},
                          {0x1p-28, 0x1p-48, std::nextafter(1.0, 2.0)},
                          {0x1.8p-27, 0, 1.0 + 0x1p-51}};
    for (const auto& item : cases) {
        for (const double sign : {1.0, -1.0}) {
            const std::vector<double> input{
                1.0, -1.0, 0x1p-26, -0x1p-26, 0x1p-48, -0x1p-48,
                sign * 0.5, -sign * 0.5, sign * item.midpoint, -sign * item.midpoint,
                sign * item.low_term, -sign * item.low_term};
            Execution run(shape, input, mode, int8_supported);
            if (run.launch() != Path::int8 || bits(run.read()[0]) != bits(sign * item.rounded)) {
                throw std::runtime_error("exact reconstruction did not round to nearest/even");
            }
        }
    }
    std::puts("final-round-to-nearest-even,pass");
}

std::vector<float> decimal_inputs(Shape shape) {
    std::mt19937 random(128);
    std::vector<float> input(shape.rows * shape.vectors());
    for (unsigned vector = 0; vector < shape.vectors(); ++vector) {
        for (unsigned row = 0; row + 1 < shape.rows; row += 2) {
            const auto numerator = 5U + random() % 9995U;
            float value = row == 0 ? 0.1F : static_cast<float>(numerator) / 10'000.0F;
            if ((random() & 1U) != 0) value = -value;
            input[vector * shape.rows + row] = value;
            input[vector * shape.rows + row + 1] = -value;
        }
    }
    return input;
}

template <typename Result>
void run_decimal_case(Shape shape, Mode mode, bool int8_supported, bool bench) {
    const auto input = decimal_inputs(shape);
    Execution<float, Result> run(shape, input, mode, int8_supported);
    const Path path = run.launch();
    const Path expected = mode == Mode::scalar || !int8_supported ? Path::scalar : Path::int8;
    if (path != expected) throw std::runtime_error("unexpected binary32 fixture dispatch");
    report(shape, run, path, verify(shape, 34, false, path, input, run.read()), bench);
}

template <typename Result>
void check_binary32_cancellation(Mode mode, bool int8_supported) {
    constexpr Shape shape{257, 1, 1};
    std::vector<float> input(2 * shape.rows);
    for (unsigned row = 0; row + 1 < shape.rows; row += 2) {
        input[row] = 0.1F;
        input[row + 1] = -0.1F;
        const float y = row == 0 ? std::nextafter(0.3F, 1.0F) : row % 4 == 0 ? 0.3F : -0.3F;
        input[shape.rows + row] = y;
        input[shape.rows + row + 1] = -y;
    }
    Execution<float, Result> run(shape, input, mode, int8_supported);
    const Path path = run.launch();
    if (path == Path::rejected) throw std::runtime_error("decimal cancellation fixture rejected");
    const auto actual = run.read();
    const auto errors = verify(shape, 34, false, path, input, actual);
    const long double perturbation = 2.0L * input[0] *
        (static_cast<long double>(input[shape.rows]) - 0.3F);
    if (path == Path::int8 && bits(actual[0]) != bits(static_cast<Result>(perturbation))) {
        throw std::runtime_error("reconstruction lost the signed decimal perturbation");
    }
    std::printf("near-cancellation,%.10Le,%.10Le,%.10Le,pass\n",
                perturbation, static_cast<long double>(actual[0]), errors.normalized);
}

template <typename Result>
void check_binary32_rejection_and_fallback(Mode mode, bool int8_supported) {
    if (mode == Mode::scalar) return;
    constexpr Shape shape{4, 1, 1};
    const float inf = std::numeric_limits<float>::infinity();
    const float values[] = {std::numeric_limits<float>::quiet_NaN(), inf, -inf,
                            std::nextafter(1.0F, inf), 0.000001F,
                            std::numeric_limits<float>::denorm_min()};
    for (const float invalid : values) {
        const std::vector<float> input{invalid, -invalid, 0.0F, -0.0F, 1.0F, -1.0F, 0.0F, -0.0F};
        Execution<float, Result> run(shape, input, mode, int8_supported);
        const Path result = run.launch();
        if (mode == Mode::automatic) {
            Execution<float, Result> scalar(shape, input, Mode::scalar, int8_supported);
            scalar.launch();
            if (result != Path::scalar) throw std::runtime_error("expected typed scalar fallback");
            const Result expected = scalar.read()[0];
            const Result actual = run.read()[0];
            if (!(std::isnan(actual) && std::isnan(expected)) && bits(actual) != bits(expected)) {
                throw std::runtime_error("typed fallback changed the input or result");
            }
        } else if (result != Path::rejected) {
            throw std::runtime_error("explicit exact Q34 accepted an ineligible input");
        }
    }
    std::puts("binary32-admission,pass");
}

void check_binary32_rounding(Mode mode, bool int8_supported) {
    if (mode == Mode::scalar || !int8_supported) return;
    constexpr Shape shape{6, 1, 1};
    for (const float sign : {1.0F, -1.0F}) {
        for (const float low : {0.0F, -0x1p-34F, 0x1p-34F}) {
            const std::vector<float> input{
                1.0F, -1.0F, 0x1p-12F, -0x1p-12F, 0x1p-34F, -0x1p-34F,
                sign * 0.5F, -sign * 0.5F, sign * 0x1p-13F, -sign * 0x1p-13F,
                sign * low, -sign * low};
            Execution<float, float> run(shape, input, mode, int8_supported);
            const float magnitude = low > 0 ? std::nextafter(1.0F, 2.0F) : 1.0F;
            if (run.launch() != Path::int8 || bits(run.read()[0]) != bits(sign * magnitude)) {
                throw std::runtime_error("Q34 score did not round directly to binary32");
            }
        }
    }
    std::puts("binary32-final-round-to-nearest-even,pass");
}

template <typename Result>
void run_binary32(std::string_view mode_name, bool bench) {
    const Mode mode = mode_name == "scalar-fma" ? Mode::scalar
        : mode_name == "int8-grid34" ? Mode::grid34
        : mode_name == "auto-grid34" ? Mode::automatic
        : throw std::invalid_argument("unknown binary32 route");
    const bool int8_supported = has_int8_mma();
    if (mode == Mode::grid34 && !int8_supported) {
        throw std::runtime_error("explicit INT8 MMA requires an Ampere-or-newer device and image");
    }
    const double q24 = std::ldexp(static_cast<double>(0.1F), 24);
    if (q24 == std::trunc(q24)) throw std::logic_error("decimal fixture must be off the Q24 grid");
    if (bench) {
        for (const unsigned targets : {1U, 8U, 16U}) {
            run_decimal_case<Result>({65'539, 32, targets}, mode, int8_supported, true);
        }
    } else {
        for (const Shape shape : {Shape{1, 1, 1}, Shape{33, 17, 9}, Shape{257, 33, 9},
                                  Shape{kMaxRows, 2, 2}}) {
            run_decimal_case<Result>(shape, mode, int8_supported, false);
        }
        check_binary32_cancellation<Result>(mode, int8_supported);
        check_binary32_rejection_and_fallback<Result>(mode, int8_supported);
        if constexpr (std::is_same_v<Result, float>) check_binary32_rounding(mode, int8_supported);
    }
}

Mode parse_mode(std::string_view value) {
    if (value == "scalar-fma") return Mode::scalar;
    if (value == "int8-grid24") return Mode::grid24;
    if (value == "int8-grid48") return Mode::grid48;
    if (value == "int8-rounded48") return Mode::rounded48;
    if (value == "auto-grid48") return Mode::automatic;
    throw std::invalid_argument("unknown execution mode");
}

Fixture parse_fixture(std::string_view value) {
    if (value == "grid24") return Fixture::grid24;
    if (value == "grid48") return Fixture::grid48;
    if (value == "rounded48") return Fixture::rounded48;
    throw std::invalid_argument("unknown benchmark fixture");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view command = argc >= 2 ? argv[1] : "";
        if (std::fegetround() != FE_TONEAREST) {
            throw std::invalid_argument("the experiment requires round-to-nearest/even");
        }
        if (argc == 4 && (command == "check-binary32" || command == "bench-binary32")) {
            const std::string_view profile = argv[2];
            const bool bench = command == "bench-binary32";
            if (profile == "fp32") run_binary32<float>(argv[3], bench);
            else if (profile == "mixed") run_binary32<double>(argv[3], bench);
            else throw std::invalid_argument("select fp32 or mixed for binary32 inputs");
            return 0;
        }
        const bool check = argc == 3 && std::string_view(argv[1]) == "check";
        const bool bench = argc == 4 && std::string_view(argv[1]) == "bench";
        if (!check && !bench) {
            throw std::invalid_argument(
                "use check MODE, bench FIXTURE MODE, or {check,bench}-binary32 PROFILE MODE");
        }
        const Mode mode = parse_mode(argv[bench ? 3 : 2]);
        const Fixture expected_fixture = mode == Mode::grid24 ? Fixture::grid24
            : mode == Mode::rounded48 ? Fixture::rounded48 : Fixture::grid48;
        const Fixture fixture = check ? expected_fixture : parse_fixture(argv[2]);
        if (mode != Mode::scalar && fixture != expected_fixture) {
            throw std::invalid_argument("select the same grid for the benchmark fixture and mode");
        }
        const bool int8_supported = has_int8_mma();
        if (!int8_supported && mode != Mode::scalar && mode != Mode::automatic) {
            throw std::runtime_error("explicit INT8 MMA requires an Ampere-or-newer device and image");
        }
        if (check) {
            constexpr Shape shapes[] = {{1, 1, 1}, {33, 17, 9}, {257, 33, 9},
                                        {1'027, 18, 10}, {kMaxRows, 2, 2}};
            for (const auto shape : shapes) run_case(shape, fixture, mode, int8_supported, false);
            check_rejection_and_fallback(mode, int8_supported);
            check_final_rounding(mode, int8_supported);
        } else {
            for (const unsigned targets : {1U, 8U, 16U}) {
                run_case({65'539, 32, targets}, fixture, mode, int8_supported, true);
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
