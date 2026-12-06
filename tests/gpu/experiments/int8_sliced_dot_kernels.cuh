// Shared device layout for the standalone INT8 dot and raw-moment experiments.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace int8_dot_experiment {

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

template <unsigned Fraction, typename Storage>
__device__ bool fixed_input(Storage input, bool round, long long& output) {
    const double value = static_cast<double>(input);
    if (!(fabs(value) <= 1.0)) return false;
    const double scaled = value * static_cast<double>(1ULL << Fraction);
    output = __double2ll_rn(scaled);
    return round || static_cast<double>(output) == scaled;
}

template <unsigned Planes>
__device__ void pack_fixed(long long fixed, unsigned byte, std::uint32_t (&digits)[Planes]) {
    const auto magnitude = static_cast<unsigned long long>(fixed < 0 ? -fixed : fixed);
#pragma unroll
    for (unsigned plane = 0; plane < Planes; ++plane) {
        const int digit = static_cast<int>((magnitude >> (kDigitBits * plane)) & kDigitMax);
        const auto bits = static_cast<std::uint8_t>(fixed < 0 ? -digit : digit);
        digits[plane] |= static_cast<std::uint32_t>(bits) << (8 * byte);
    }
}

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
        long long fixed = 0;
        if (!fixed_input<Fraction>(source[vector * rows + first + byte], round, fixed)) {
            rejected = true;
            continue;
        }
        pack_fixed(fixed, byte, digits);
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

template <unsigned Planes, bool CheckAdmission = false>
__global__ void mma_partials(const std::uint32_t* packed, Shape shape, unsigned stride,
                             unsigned tasks, const unsigned* invalid, Wide* partials) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned kTileCandidates = 16;
    constexpr unsigned kTileTargets = 8;
    constexpr unsigned kDepth = 32;
    constexpr unsigned kDiagonals = 2 * Planes - 1;
    if constexpr (CheckAdmission) {
        if (*invalid != 0) return;  // The earlier stream operation set one flag for every lane.
    } else {
        (void)invalid;
    }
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
    (void)invalid;
    (void)partials;
#endif
}

}  // namespace int8_dot_experiment
