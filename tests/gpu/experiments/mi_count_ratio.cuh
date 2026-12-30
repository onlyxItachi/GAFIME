#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Experiment only. The MI caller has reduced the finite-pair count, rejected
// degenerate ranges, and excluded empty cells. All three cell probabilities
// have integer operands 0 < count <= valid_count <= UINT32_MAX.
namespace gafime_cuda_v1::experiment {

template <typename Accumulation>
struct CountProbability;

template <>
struct CountProbability<float> {
    float total;

    __device__ explicit CountProbability(float n) : total(n) {}

    __device__ __forceinline__ float operator()(uint32_t count) const {
        return static_cast<float>(count) / total;
    }
};

template <>
struct CountProbability<double> {
    double total;
    double reciprocal;

    __device__ __forceinline__ explicit CountProbability(double n)
        : total(n) {
        reciprocal = __ddiv_rn(1.0, n);
    }

    __device__ __forceinline__ double operator()(uint32_t count) const {
        // The residual requires a *single* rounding. See mi_count_ratio.md
        // for the rounding-breakpoint proof and the 5/6 counterexample.
        const double c = static_cast<double>(count);
        const double estimate = __dmul_rn(c, reciprocal);
        const double residual = __fma_rn(-estimate, total, c);
        return __fma_rn(residual, reciprocal, estimate);
    }
};

}  // namespace gafime_cuda_v1::experiment
