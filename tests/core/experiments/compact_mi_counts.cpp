// Isolated Linux x86-64 experiment. Compile without -march=native.
// Pre-binned finite input with exactly two occupied target bins.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace {
using Byte = std::uint8_t;
constexpr unsigned capacity = 96;
using Counts = std::array<std::uint32_t, 2 * capacity>;

struct Input {
    unsigned bins;
    std::vector<Byte> x, y;
};

Counts scalar(const Input& input) {
    Counts out{};
    for (std::size_t r = 0; r < input.x.size(); ++r)
        ++out[2 * input.x[r] + input.y[r]];
    return out;
}

// Split independent updates to reduce repeated dependencies on hot cells.
Counts striped(const Input& input) {
    std::array<Counts, 4> local{};
    for (std::size_t r = 0; r < input.x.size(); ++r)
        ++local[r % 4][2 * input.x[r] + input.y[r]];
    for (unsigned b = 0; b < 2 * input.bins; ++b)
        for (unsigned lane = 1; lane < local.size(); ++lane)
            local[0][b] += local[lane][b];
    return local[0];
}

// Each bit represents one actual row. Materialize masks only in registers.
// Intersect with the second target class and recover the first by subtraction.
__attribute__((target("avx512f,avx512bw,popcnt")))
Counts masks(const Input& input) {
    Counts out{};
    std::size_t r = 0;
    for (; r + 64 <= input.x.size(); r += 64) {
        const auto x = _mm512_loadu_si512(input.x.data() + r);
        const auto y = _mm512_loadu_si512(input.y.data() + r);
        const auto second = _mm512_cmpeq_epi8_mask(y, _mm512_set1_epi8(1));
        for (unsigned bin = 0; bin < input.bins; ++bin) {
            const auto hits = _mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8(static_cast<char>(bin)));
            const unsigned ones = std::popcount(hits & second);
            out[2 * bin] += std::popcount(hits) - ones;
            out[2 * bin + 1] += ones;
        }
    }
    for (; r < input.x.size(); ++r) ++out[2 * input.x[r] + input.y[r]];
    return out;
}

using Kernel = Counts (*)(const Input&);
struct Arm {
    const char* name;
    Kernel run;
};

Input fixture(unsigned rows, unsigned bins, bool skew) {
    if (rows > (1u << 24) || bins < 2 || bins > capacity)
        throw std::invalid_argument("outside count domain");
    Input in{bins, std::vector<Byte>(rows), std::vector<Byte>(rows)};
    std::uint32_t seed = 201;
    for (unsigned i = 0; i < rows; ++i) {
        seed = seed * 1664525U + 1013904223U;
        in.x[i] = skew && i % 32 ? 0 : (seed >> 8) % bins;
        in.y[i] = (seed >> 31) ^ (i % 29 == 0);
    }
    return in;
}

Counts reference(const Input& in) {
    std::array<std::uint64_t, capacity> totals{}, ones{};
    for (std::size_t row = 0; row < in.x.size(); ++row) {
        ++totals.at(in.x[row]);
        ones.at(in.x[row]) += in.y[row];
    }
    Counts result{};
    for (unsigned j = 0; j < capacity; ++j) {
        result[2 * j] = totals[j] - ones[j];
        result[2 * j + 1] = ones[j];
    }
    return result;
}
} // namespace

int main() {
    const bool vector = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
                     && __builtin_cpu_supports("popcnt");
    std::vector<Arm> arms{{"scalar", scalar}, {"striped", striped}};
    if (vector) arms.push_back({"masks", masks});
    std::fprintf(stderr, "masks=%d amx_tile_cpu_flag=%d amx_int8_cpu_flag=%d\n", vector,
        !!__builtin_cpu_supports("amx-tile"), !!__builtin_cpu_supports("amx-int8"));
    std::puts("bins,rows,skew,trial,position,route,ns");
    for (unsigned bins : {2u, 4u, 8u, 16u, 32u, 64u, 96u}) {
        for (bool skew : {false, true}) {
            for (auto rows : {0u, 1u, 63u, 64u, 65u, 8195u, 1048583u}) {
                const auto input = fixture(rows, bins, skew);
                const auto expected = reference(input);
                for (const auto& arm : arms) {
                    if (arm.run(input) != expected) throw std::runtime_error("joint mismatch");
                }
                if (rows != 1048583) continue;
                for (unsigned trial = 0; trial < 12; ++trial) {
                    for (unsigned i = 0; i < arms.size(); ++i) {
                        const auto& arm = arms[(trial + i) % arms.size()];
                        using Clock = std::chrono::steady_clock;
                        const auto start = Clock::now();
                        const auto result = arm.run(input);
                        const auto end = Clock::now();
                        if (result != expected) throw std::runtime_error("timed count mismatch");
                        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start);
                        std::printf("%u,%u,%d,%u,%u,%s,%lld\n", bins, rows, skew, trial, i, arm.name,
                                    static_cast<long long>(ns.count()));
                    }
                }
            }
        }
    }
}
