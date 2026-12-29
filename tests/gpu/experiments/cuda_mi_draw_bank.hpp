#pragma once

// Standalone fixed-unary mixed maxT trial only. No payload defines or ABI hooks.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace mi_bank {

constexpr unsigned bins = 96;
constexpr unsigned threads = 256;
constexpr unsigned max_rows = 262147;
constexpr unsigned max_features = 48;
constexpr unsigned max_draws = 15;

enum class Arm {
    Abi, Graph, Native, Scalar, Stripe, Labels, Margin, Mask, Gather, Resident, Skip, Fold,
    Inv4, Inv8, Emit, EmitFold, Select4, Select8
};
constexpr bool emit(Arm a) { return a == Arm::Emit || a == Arm::EmitFold; }
constexpr bool select_bits(Arm a) { return a == Arm::Select4 || a == Arm::Select8; }
constexpr bool interleaved(Arm a) { return a == Arm::Inv4 || a == Arm::Inv8 || select_bits(a); }
constexpr bool gather(Arm a) { return a == Arm::Gather || a == Arm::Resident || emit(a); }
constexpr bool folded(Arm a) { return a == Arm::Fold || interleaved(a) || a == Arm::EmitFold; }
constexpr bool host_mask(Arm a) {
    return a == Arm::Mask || a == Arm::Skip || a == Arm::Fold || interleaved(a);
}
constexpr bool margin(Arm a) { return a == Arm::Margin || host_mask(a) || gather(a); }
constexpr bool labels(Arm a) { return a == Arm::Labels || margin(a); }
constexpr bool compact(Arm a) { return a >= Arm::Scalar; }

struct Geometry {
    unsigned rows, width, draws;
    unsigned ones;

    __host__ __device__ unsigned minority() const { return ones > rows / 2 ? rows - ones : ones; }
    __host__ __device__ unsigned side() const { return ones > rows / 2 ? 0u : 1u; }
    __host__ __device__ unsigned words() const { return (rows + 31) / 32; }
    size_t xsize() const { return size_t(rows) * width; }
    size_t ysize() const { return size_t(rows) * draws; }
    size_t scores() const { return size_t(draws) * width; }
    size_t marginals() const { return size_t(width) * bins; }
    size_t table(Arm a) const { return scores() * bins * (margin(a) ? 1 : 2); }
    size_t transfer(Arm a) const {
        if (host_mask(a)) return size_t(words()) * draws * sizeof(uint32_t);
        if (gather(a)) return size_t(minority()) * draws * sizeof(uint32_t);
        return ysize() * (compact(a) ? 1 : sizeof(float));
    }
    bool eligible() const {
        return rows >= 2 && rows <= max_rows && width && width <= max_features &&
            draws && draws <= max_draws && ones && ones < rows;
    }
};

struct Range { float lo, scale; };

struct Buffers {
    const float* x;                // immutable resident feature-major upload
    const uint32_t* features;      // actual descriptor order
    const void* y;                 // device draw bytes or minority row IDs
    Range* ranges;                 // width
    uint8_t* tags;                 // width * rows
    unsigned* counts;              // width * bins
    unsigned* words;               // draws * ceil(rows / 32)
    unsigned* joint;               // draws * width * bins * (1 or 2)
    double* scores;                // draws * width
};

// Sole submitter is the serial, shape-checked experiment driver.
cudaError_t prepare(Arm arm, Geometry g, Buffers b);
cudaError_t score(Arm arm, Geometry g, Buffers b);

}  // namespace mi_bank
