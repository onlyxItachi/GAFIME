// Local CUDA arithmetic probe. Build with the repository's strict division
// mode. No host division or floating-point reference is used by the oracle.
#include "mi_count_ratio.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

struct Sample {
    uint32_t count;
    uint32_t total;
};

struct Bits {
    uint64_t direct;
    uint64_t corrected;
    uint64_t bare;
    uint64_t split;
};

__global__ void compare(const Sample* rows, Bits* output, uint32_t size) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const auto row = rows[i];
    const double c = static_cast<double>(row.count);
    const double n = static_cast<double>(row.total);
    const gafime_cuda_v1::experiment::CountProbability<double> probability(n);
    const double q = __dmul_rn(c, probability.reciprocal);
    const double split = __dsub_rn(c, __dmul_rn(q, n));
    output[i] = {
        static_cast<uint64_t>(__double_as_longlong(c / n)),
        static_cast<uint64_t>(__double_as_longlong(probability(row.count))),
        static_cast<uint64_t>(__double_as_longlong(q)),
        static_cast<uint64_t>(__double_as_longlong(__fma_rn(split, probability.reciprocal, q))),
    };
}

// Normalize c/n to [1,2) and emit the 52 fractional bits by long division.
// The remainder is always below n before doubling. A carry out of bit 51
// adds one to the biased exponent and rounds correctly to the next binade.
uint64_t oracle(Sample row) {
    uint64_t remainder = row.count;
    const uint64_t n = row.total;
    if (!remainder || remainder > n) std::abort();
    uint64_t exponent = 1023;
    while (remainder < n) {
        --exponent;
        remainder *= 2;
    }
    remainder -= n;
    uint64_t fraction = 0;
    for (unsigned j = 0; j < 52; ++j) {
        fraction *= 2;
        remainder *= 2;
        if (remainder >= n) {
            remainder -= n;
            ++fraction;
        }
    }
    if (2 * remainder > n || (2 * remainder == n && (fraction & 1))) ++fraction;
    return (exponent << 52) + fraction;
}

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}

void run(const std::vector<Sample>& rows) {
    std::vector<Bits> result(rows.size());
    Sample* input = nullptr;
    Bits* output = nullptr;
    check(cudaMalloc(&input, rows.size() * sizeof(Sample)));
    check(cudaMalloc(&output, rows.size() * sizeof(Bits)));
    check(cudaMemcpy(input, rows.data(), rows.size() * sizeof(Sample), cudaMemcpyHostToDevice));
    const auto size = static_cast<uint32_t>(rows.size());
    compare<<<(size + 255) / 256, 256>>>(input, output, size);
    check(cudaGetLastError());
    check(cudaMemcpy(result.data(), output, rows.size() * sizeof(Bits), cudaMemcpyDeviceToHost));
    check(cudaFree(output));
    check(cudaFree(input));

    uint32_t bare = 0;
    uint32_t split = 0;
    for (uint32_t i = 0; i < size; ++i) {
        const uint64_t expected = oracle(rows[i]);
        const auto got = result[i];
        if (got.corrected != expected || got.direct != expected) {
            std::fprintf(stderr, "ratio %u/%u expected %llx, direct %llx, corrected %llx\n",
                rows[i].count, rows[i].total, static_cast<unsigned long long>(expected),
                static_cast<unsigned long long>(got.direct),
                static_cast<unsigned long long>(got.corrected));
            std::exit(1);
        }
        bare += got.bare != expected;
        split += got.split != expected;
    }
    // These two failures must remain visible, even if a future optimizer
    // recognizes a partial quotient and tries to contract the split residual.
    if (result[0].bare == result[0].direct || result[1].split == result[1].direct) {
        std::fprintf(stderr, "missing reciprocal or split-residual counterexample\n");
        std::exit(1);
    }
    std::printf("checked,%u,bare_disagreements,%u,split_disagreements,%u\n", size, bare, split);
}

}  // namespace

int main() {
    cudaDeviceProp device{};
    int index = 0;
    check(cudaGetDevice(&index));
    check(cudaGetDeviceProperties(&device, index));
    std::printf("device,%s,sm_%d%d\n", device.name, device.major, device.minor);

    // Near-midpoint probes on both sides, including ratios with almost
    // full-width denominators, followed by exhaustive small populations.
    std::vector<Sample> rows{
        {3, 5}, {5, 6}, {55028, 65533}, {57914, 65529},
        {3862929160u, 4294967283u}, {3112554356u, 4294967247u},
        {1, UINT32_MAX}, {UINT32_MAX - 1, UINT32_MAX}, {UINT32_MAX, UINT32_MAX},
    };
    for (uint32_t n = 1; n <= 1024; ++n)
        for (uint32_t c = 1; c <= n; ++c) rows.push_back({c, n});
    for (unsigned b = 1; b <= 32; ++b) {
        for (int change = -1; change <= 1; ++change) {
            const int64_t n = (int64_t{1} << b) + change;
            if (n > UINT32_MAX) continue;
            for (int64_t c = n; c; c >>= 1) {
                rows.push_back({static_cast<uint32_t>(c), static_cast<uint32_t>(n)});
                if (c > 1) rows.push_back({static_cast<uint32_t>(c - 1), static_cast<uint32_t>(n)});
                if (c < n) rows.push_back({static_cast<uint32_t>(c + 1), static_cast<uint32_t>(n)});
            }
        }
    }
    uint32_t state = 201;
    auto next = [&]() {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    for (uint32_t i = 0; i < 262144; ++i) {
        const uint32_t n = next() | 1u;
        rows.push_back({next() % n + 1, n});
    }
    run(rows);
}
