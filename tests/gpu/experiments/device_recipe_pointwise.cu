// CUDA and HIP entry point for the standalone fitted-recipe experiment.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GPU(name) hip##name
using DeviceProperties = hipDeviceProp_t;
#else
#include <cuda_runtime.h>
#define GPU(name) cuda##name
using DeviceProperties = cudaDeviceProp;
#endif

#include "device_recipe_pointwise.cuh"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <string>
#include <string_view>

namespace {

using namespace recipe_experiment;

constexpr std::uint32_t kRows = 517;
constexpr std::uint32_t kColumns = 9;

void check(GPU(Error_t) value, const char* operation) {
    if (value != GPU(Success)) {
        throw std::runtime_error(std::string(operation) + ": " + GPU(GetErrorString)(value));
    }
}
#define GPU_CHECK(expr) check((expr), #expr)

class Stream {
  public:
    Stream() { GPU_CHECK(GPU(StreamCreateWithFlags)(&value_, GPU(StreamNonBlocking))); }
    ~Stream() {
        // Keep queued work and copies inside the lifetime of every buffer.
        (void)GPU(StreamSynchronize)(value_);
        (void)GPU(StreamDestroy)(value_);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    GPU(Stream_t) get() const { return value_; }

  private:
    GPU(Stream_t) value_{};
};

template <typename T>
class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t count) {
        GPU_CHECK(GPU(Malloc)(reinterpret_cast<void**>(&data_), count * sizeof(T)));
    }
    ~DeviceBuffer() { (void)GPU(Free)(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return data_; }

  private:
    T* data_ = nullptr;
};

struct Fixture {
    std::string_view name;
    Declaration recipe;
};

Term input(std::uint32_t column, Transform op = Transform::identity, double parameter = 0,
           std::optional<double> mean = std::nullopt) {
    return {column, {op, parameter}, mean};
}

std::vector<Fixture> fixtures() {
    using enum Transform;
    using enum Combiner;
    return {
        {"identity", {{input(0, identity)}, {}, {}}},
        {"log", {{input(1, log)}, {}, {}}},
        {"exp", {{input(0, exp)}, {}, {}}},
        {"sqrt", {{input(1, sqrt)}, {}, {}}},
        {"tanh", {{input(0, tanh)}, {}, {}}},
        {"sigmoid", {{input(0, sigmoid)}, {}, {}}},
        {"square", {{input(0, square)}, {}, {}}},
        {"negate", {{input(0, negate)}, {}, {}}},
        {"abs", {{input(0, abs)}, {}, {}}},
        {"inverse", {{input(1, inverse)}, {}, {}}},
        {"cube", {{input(0, cube)}, {}, {}}},
        {"relu", {{input(0, relu)}, {}, {}}},
        {"leaky_relu", {{input(0, leaky_relu, 0.2)}, {}, {}}},
        {"gelu_tanh", {{input(0, gelu_tanh)}, {}, {}}},
        {"silu", {{input(0, silu)}, {}, {}}},
        {"softplus", {{input(0, softplus)}, {}, {}}},
        {"multiply", {{input(0), input(1)}, {multiply}, {}}},
        {"add", {{input(0), input(1)}, {add}, {}}},
        {"subtract", {{input(0), input(1)}, {subtract}, {}}},
        {"divide", {{input(0), input(1)}, {divide}, {}}},
        {"maximum", {{input(4), input(5)}, {maximum}, {}}},
        {"minimum", {{input(4), input(5)}, {minimum}, {}}},
        {"composition", {{input(1, log), input(2, sqrt), input(0, identity, 0, 0.5)},
                         {multiply, subtract}, {softplus}}},
        {"five_terms", {{input(1), input(2), input(0), input(1), input(2)},
                        {subtract, multiply, add, divide}, {}}},
        {"width", {{input(6), input(1), input(6)}, {add, subtract}, {}}},
        {"invalid_log", {{input(3, log)}, {}, {}}},
        {"invalid_sqrt", {{input(3, sqrt)}, {}, {}}},
        {"invalid_divide", {{input(2), input(3)}, {divide}, {}}},
        {"invalid_overflow", {{input(7, square)}, {}, {}}},
        {"invalid_output", {{input(1), input(2)}, {subtract}, {log}}},
        {"invalid_inverse", {{input(3, inverse)}, {}, {}}},
        {"invalid_combiner", {{input(7), input(7)}, {multiply}, {}}},
        {"invalid_nonfinite", {{input(8)}, {}, {}}},
        {"signed_zero", {{input(4, relu)}, {}, {}}},
        {"tail", {{input(1, sqrt)}, {}, {inverse}}},
    };
}

template <typename T>
std::vector<T> resident_input() {
    std::vector<T> result(kRows * kColumns);
    for (std::uint32_t row = 0; row < kRows; ++row) {
        T x = T(static_cast<int>(row % 17) - 8) * T(0.25);
        if (x == T(0)) x = -T(0);
        if (row == 0) x = T(-10);
        if (row == 1) x = T(10);
        if (row == 2) x = -std::numeric_limits<T>::denorm_min();
        result[row] = x;
        result[kRows + row] = T(row % 13 + 1) * T(0.125);
        result[2 * kRows + row] = T(row % 7 + 1) * T(0.25);
        result[3 * kRows + row] = row == 17 || row == 300 ? T(-1)
            : row == 3 || row == 512 ? -T(0) : T(1);
        result[4 * kRows + row] = -T(0);
        result[5 * kRows + row] = T(0);
        result[6 * kRows + row] = T(100'000'000);
        result[7 * kRows + row] = row == 257 || row == 516 ? std::numeric_limits<T>::max() : T(1);
        result[8 * kRows + row] = row == 258 ? std::numeric_limits<T>::quiet_NaN()
            : row == 513 ? std::numeric_limits<T>::infinity() : T(1);
    }
    return result;
}

// This same-stream consumer reads only signals marked valid by the kernel.
template <typename T>
__global__ void first_values(const T* signals, const std::uint32_t* first_invalid,
                             std::uint32_t rows, T* out) {
    const std::uint32_t candidate = threadIdx.x;
    out[candidate] = first_invalid[candidate] == kNoRow
        ? signals[static_cast<std::size_t>(candidate) * rows] : T(-7);
}

template <typename Call>
void must_reject(Call call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::logic_error("accepted an invalid materialization request");
}

void check_bounds() {
    validate_shape(kMaxValues, 1, 1);
    must_reject([] { validate_shape(kMaxValues + 1, 1, 1); });
    must_reject([] { validate_shape(0, 1, 1); });
    must_reject([] { validate_shape(1, 0, 1); });
    must_reject([] { validate_shape(1, kMaxColumns + 1, 1); });
    must_reject([] { validate_shape(1, 1, 0); });
    must_reject([] { validate_shape(1, 1, kMaxCandidates + 1); });
    must_reject([] { validate_shape(kMaxValues, 2, 1); });
    must_reject([] { validate_shape(kMaxCandidateRows, 1, 2); });
    must_reject([] { lower<double>({{}, {}, {}}, kColumns); });
    must_reject([] { lower<double>({{input(kColumns)}, {}, {}}, kColumns); });
    must_reject([] { lower<double>({{input(0), input(1)}, {}, {}}, kColumns); });
    must_reject([] { lower<double>({{input(0)}, {}, {static_cast<Transform>(255)}}, kColumns); });
    must_reject([] { lower<double>({{input(0, Transform::relu, 0.5)}, {}, {}}, kColumns); });
    must_reject([] { lower<float>({{input(0, Transform::identity, 0, 0.1)}, {}, {}}, kColumns); });
    must_reject([] {
        lower<double>({{input(0), input(1)}, {static_cast<Combiner>(255)}, {}}, kColumns);
    });
}

template <typename T>
bool same_bits(T expected, T actual) {
    using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    return std::bit_cast<Bits>(expected) == std::bit_cast<Bits>(actual);
}

template <typename T>
void verify_fixture(std::string_view profile) {
    const auto recipes = fixtures();
    validate_shape(kRows, kColumns, recipes.size());
    std::vector<Descriptor<T>> descriptors;
    descriptors.reserve(recipes.size());
    for (const auto& fixture : recipes) descriptors.push_back(lower<T>(fixture.recipe, kColumns));

    const auto resident = resident_input<T>();
    DeviceBuffer<T> matrix(resident.size());
    DeviceBuffer<Descriptor<T>> device_recipes(kBatch);
    DeviceBuffer<T> device_signals(kBatch * kRows);
    DeviceBuffer<T> device_first(kBatch);
    DeviceBuffer<std::uint32_t> device_invalid(kBatch);
    std::vector<T> values(kBatch * kRows);
    std::vector<T> first(kBatch);
    std::vector<std::uint32_t> invalid(kBatch);
    Stream stream;
    GPU_CHECK(GPU(MemcpyAsync)(matrix.get(), resident.data(), resident.size() * sizeof(T),
                               GPU(MemcpyHostToDevice), stream.get()));

    for (std::size_t offset = 0; offset < recipes.size(); offset += kBatch) {
        const auto count = static_cast<std::uint32_t>(
            std::min<std::size_t>(kBatch, recipes.size() - offset));
        GPU_CHECK(GPU(MemcpyAsync)(device_recipes.get(), descriptors.data() + offset,
                                   count * sizeof(Descriptor<T>), GPU(MemcpyHostToDevice),
                                   stream.get()));
        GPU_CHECK(GPU(MemsetAsync)(device_invalid.get(), 0xff, count * sizeof(std::uint32_t),
                                  stream.get()));
        const dim3 grid((kRows + kBlock - 1) / kBlock, count);
        materialize<<<grid, kBlock, 0, stream.get()>>>(
            matrix.get(), kRows, device_recipes.get(), device_signals.get(), device_invalid.get());
        GPU_CHECK(GPU(GetLastError)());
        first_values<<<1, count, 0, stream.get()>>>(
            device_signals.get(), device_invalid.get(), kRows, device_first.get());
        GPU_CHECK(GPU(GetLastError)());

        // Read back only in the test harness, after the same-stream consumer.
        GPU_CHECK(GPU(MemcpyAsync)(values.data(), device_signals.get(), count * kRows * sizeof(T),
                                   GPU(MemcpyDeviceToHost), stream.get()));
        GPU_CHECK(GPU(MemcpyAsync)(first.data(), device_first.get(), count * sizeof(T),
                                   GPU(MemcpyDeviceToHost), stream.get()));
        GPU_CHECK(GPU(MemcpyAsync)(invalid.data(), device_invalid.get(),
                                   count * sizeof(std::uint32_t),
                                   GPU(MemcpyDeviceToHost), stream.get()));
        GPU_CHECK(GPU(StreamSynchronize)(stream.get()));
        for (std::uint32_t recipe = 0; recipe < count; ++recipe) {
            const auto name = recipes[offset + recipe].name;
            const auto start = recipe * kRows;
            std::printf("%.*s,%.*s,", int(profile.size()), profile.data(),
                        int(name.size()), name.data());
            if (invalid[recipe] == kNoRow) {
                if (!same_bits(values[start], first[recipe])) {
                    throw std::runtime_error("same-stream valid signal read disagreed");
                }
                for (std::uint32_t row = 0; row < kRows; ++row) {
                    std::printf(",%a", static_cast<double>(values[start + row]));
                }
            } else {
                if (invalid[recipe] >= kRows || first[recipe] != T(-7)) {
                    throw std::runtime_error("invalid signal was published or status is out of range");
                }
                std::printf("%u", invalid[recipe]);
            }
            std::putchar('\n');
        }
    }
}

}  // namespace

int main() {
    try {
        int device = 0;
        DeviceProperties properties{};
        GPU_CHECK(GPU(GetDevice)(&device));
        GPU_CHECK(GPU(GetDeviceProperties)(&properties, device));
#if defined(__HIPCC__)
        std::fprintf(stderr, "HIP device %s (%s)\n", properties.name, properties.gcnArchName);
#else
        std::fprintf(stderr, "CUDA device %s (sm_%d%d)\n", properties.name,
                     properties.major, properties.minor);
#endif
        check_bounds();
        verify_fixture<float>("fp32");
        verify_fixture<float>("mixed");
        verify_fixture<double>("fp64");
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
