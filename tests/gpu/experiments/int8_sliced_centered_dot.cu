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

enum class Mode { scalar, grid24, grid48, rounded48, automatic };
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
template <unsigned Fraction>
__global__ void split_inputs(const double* source, unsigned rows, unsigned vectors,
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
        const double value = source[vector * rows + first + byte];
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

__global__ void scalar_partials(const double* input, Shape shape, unsigned tasks,
                                double* partials) {
    const unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= tasks) return;
    const unsigned cells = shape.candidates * shape.targets;
    const unsigned cell = task % cells;
    const auto* x = input + (cell / shape.targets) * shape.rows;
    const auto* y = input + (shape.candidates + cell % shape.targets) * shape.rows;
    const unsigned start = (task / cells) * kChunk;
    double sum = 0;
    for (unsigned row = start; row < min(start + kChunk, shape.rows); ++row) {
        sum = __fma_rn(x[row], y[row], sum);
    }
    partials[task] = sum;
}

template <typename T>
__global__ void merge(const T* partials, unsigned chunks, unsigned cells, double scale,
                      double* output) {
    const unsigned cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    T sum = 0;
    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
        sum += partials[chunk * cells + cell];
    }
    output[cell] = static_cast<double>(sum) * scale;
}

class Execution {
  public:
    Execution(Shape shape, const std::vector<double>& input, Mode mode, bool int8_supported)
        : shape_(checked_shape(shape, input.size())), mode_(mode),
          chunks_(div_ceil(shape_.rows, kChunk)),
          stride_(chunks_ * kChunk / 4),
          use_int8_(mode != Mode::scalar && int8_supported),
          planes_(mode == Mode::grid24 ? kPlanes<24> : kPlanes<48>),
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
            if (use_int8_ && (mode_ == Mode::grid24 ? launch_int8<24>() : launch_int8<48>())) {
                return Path::int8;
            }
            if (mode_ != Mode::automatic) return Path::rejected;
        }
        scalar_partials<<<div_ceil(chunks_ * shape_.cells(), kThreads), kThreads>>>(
            input_.get(), shape_, chunks_ * shape_.cells(), scalar_.get());
        CUDA_CHECK(cudaGetLastError());
        merge<<<div_ceil(shape_.cells(), kThreads), kThreads>>>(
            scalar_.get(), chunks_, shape_.cells(), 1.0, output_.get());
        CUDA_CHECK(cudaGetLastError());
        return Path::scalar;
    }

    std::vector<double> read() {
        std::vector<double> result(shape_.cells());
        CUDA_CHECK(cudaMemcpy(result.data(), output_.get(), output_.bytes(), cudaMemcpyDeviceToHost));
        return result;
    }

    std::size_t scratch_bytes() const {
        return packed_.bytes() + invalid_.bytes() + wide_.bytes() + scalar_.bytes();
    }

  private:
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
            wide_.get(), chunks_, shape_.cells(), std::ldexp(1.0, -2 * int(Fraction)),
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
    DeviceBuffer<double> input_;
    DeviceBuffer<std::uint32_t> packed_;
    DeviceBuffer<unsigned> invalid_;
    DeviceBuffer<Wide> wide_;
    DeviceBuffer<double> scalar_;
    DeviceBuffer<double> output_;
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

std::uint64_t bits(double value) {
    return std::bit_cast<std::uint64_t>(value);
}

struct Errors {
    long double absolute = 0;
    long double normalized = 0;
};

Errors verify(Shape shape, Fixture fixture, Path path, const std::vector<double>& input,
              const std::vector<double>& output) {
    Errors errors;
    const int frac = static_cast<int>(fraction(fixture));
    constexpr auto epsilon = std::numeric_limits<double>::epsilon();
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
            const double result = output[i * shape.targets + j];
            if (path == Path::int8 &&
                bits(result) != bits(std::ldexp(static_cast<double>(fixed_sum), -2 * frac))) {
                throw std::runtime_error("MMA disagrees with the exact direct integer dot");
            }
            const long double error = std::abs(result - reference);
            const auto scale = std::max(1.0L, magnitude);
            const auto oracle_budget = 4 * (shape.rows + 1) * reference_epsilon * scale;
            const auto quantization = fixture == Fixture::rounded48
                ? std::ldexp(static_cast<long double>(shape.rows), -48) : 0.0L;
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

void run_case(Shape shape, Fixture fixture, Mode mode, bool int8_supported, bool bench) {
    const auto input = centered_inputs(shape, fixture);
    Execution run(shape, input, mode, int8_supported);
    const Path path = run.launch();
    const Path expected = mode == Mode::scalar || !int8_supported ? Path::scalar : Path::int8;
    if (path != expected) throw std::runtime_error("unexpected fixture dispatch");
    const auto errors = verify(shape, fixture, path, input, run.read());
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
            verify(shape, Fixture::rounded48, result, input, run.read());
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
        const bool check = argc == 3 && std::string_view(argv[1]) == "check";
        const bool bench = argc == 4 && std::string_view(argv[1]) == "bench";
        if ((!check && !bench) || std::fegetround() != FE_TONEAREST) {
            throw std::invalid_argument(
                "use check MODE or bench FIXTURE MODE with round-to-nearest/even");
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
