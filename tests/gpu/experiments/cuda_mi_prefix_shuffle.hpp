// TG32. Only for the closed mixed MI96 fixtures and implicit ABI 1.1 schedule.
// Source is the immutable observation. Destination is a separate draw-major bank.
#pragma once
#include "cuda_mi_draw_remainder.hpp"
#include "cuda_mi_prefix_cases.hpp"

namespace tag_study::prefix::shuffle {
using Word = std::uint64_t;
using Producer = void (*)(float*, const float*, unsigned, unsigned);
static_assert(sizeof(float) == sizeof(std::uint32_t) && seed == 201);

// Both reads precede either store. Even for a self-swap no memcpy overlaps.
// Avoid float evaluation and aliasing through an integer pointer.
inline void exchange_words(float* a, float* b) {
    std::uint32_t x, y;
    std::memcpy(&x, a, sizeof(x));
    std::memcpy(&y, b, sizeof(y));
    std::memcpy(a, &y, sizeof(y));
    std::memcpy(b, &x, sizeof(x));
}

// Keep the linked non-audit specializations identifiable for disassembly.
template<unsigned L, bool Reciprocal, bool Audit>
[[gnu::noinline]] void group(float* bank, const float* y, unsigned rows, unsigned first) {
    std::array<Word, L> state;
    std::array<float*, L> out;
    mi_draw::each_draw<L>([&](auto i) {
        const Word d = first + i;
        state[i] = seed ^ (d * 0xD1B54A32D192ED03ull) ^ 0xA5A5A5A59E3779B9ull;
        out[i] = bank + d * rows;
        std::memcpy(out[i], y, rows * sizeof(float));
    });
    for (unsigned end = rows; end > 1; --end) {
        const Word m = Reciprocal ? UINT64_MAX / end : 0;
        mi_draw::each_draw<L>([&](auto i) {
            const Word x = tag_cases::step(state[i]);
            const Word j = Reciprocal ? mi_draw::reduce_draw<true>(x, end, m) : x % end;
            if constexpr (Audit) {
                // Random-access oracle for this global (draw, step). The low
                // byte 0x70 already includes seed 201 XOR 0xb9.
                Word ref = (0xA5A5A5A59E377970ull ^ (Word(first + i) * 0xD1B54A32D192ED03ull))
                         + Word(rows - end) * 0x9E3779B97F4A7C15ull;
                const Word sample = tag_cases::step(ref);
                if (x != sample || j != sample % end || state[i] != ref)
                    throw std::logic_error("shuffle index or stream");
            }
            exchange_words(out[i] + end - 1, out[i] + j);
        });
    }
    if constexpr (Audit) {
        mi_draw::each_draw<L>([&](auto i) {
            const Word initial = 0xA5A5A5A59E377970ull ^ (Word(first + i) * 0xD1B54A32D192ED03ull);
            if (state[i] != Word(initial + Word(rows - 1) * 0x9E3779B97F4A7C15ull))
                throw std::logic_error("shuffle terminal state");
        });
    }
}

template<unsigned L, bool Reciprocal, bool Audit>
void interleave(float* bank, const float* y, unsigned rows, unsigned draws) {
    static_assert(L == 2 || L == 4);
    unsigned d = 0;
    if constexpr (L == 4) {
        for (; d + 4 <= draws; d += 4) group<4, Reciprocal, Audit>(bank, y, rows, d);
    }
    for (; d + 2 <= draws; d += 2) group<2, Reciprocal, Audit>(bank, y, rows, d);
    if (d < draws) group<1, Reciprocal, Audit>(bank, y, rows, d);
}

inline void swap(float* dst, const float* y, unsigned rows, unsigned draws) {
    build_nulls(dst, y, rows, draws, true);
}

constexpr std::array<const char*, 4> names{"lean_swap", "mod4", "select2", "select4"};
template<bool Audit>
constexpr std::array<Producer, 4> generators{
    swap, interleave<4, false, Audit>, interleave<2, true, Audit>, interleave<4, true, Audit>
};

// The unchanged scalar swap is the baseline. Its outputs and the three
// instrumented interleavings must all agree byte-for-byte with the gather.
inline void audit(const float* y, const float* expected, unsigned rows, unsigned draws) {
    if (rows < 2 || rows > max_rows || !draws || draws >= max_draws)
        throw std::logic_error("shuffle bounds");
    std::vector<float> bank(std::size_t(rows) * draws);
    for (auto generate : generators<true>) {
        for (std::size_t i = 0; i < bank.size(); ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, expected+i, sizeof(bits));
            bits = ~bits;
            std::memcpy(bank.data()+i, &bits, sizeof(bits));
        }
        generate(bank.data(), y, rows, draws);
        if (std::memcmp(bank.data(), expected, bank.size() * sizeof(float)))
            throw std::logic_error("audited bank");
    }
}

// Every source word is unique. Exercise 4+2+1 and all special representations
// without passing this synthetic vector to any scoring route.
inline void representation_control() {
    constexpr unsigned n = 67, draws = 7;
    std::array<std::uint32_t, n> words{
        0, 0x80000000u, 1, 0x80000001u, 0x7f800000u, 0xff800000u,
        0x7fc01234u, 0xffc05678u, 0x7f800001u, 0x00800000u
    };
    for (unsigned i = 10; i < n; ++i) words[i] = 0x3f800000u | i;
    std::array<float, n> y;
    std::array<float, n * draws> expected, actual;
    std::memcpy(y.data(), words.data(), n * sizeof(float));
    build_nulls(expected.data(), y.data(), n, draws, false);
    audit(y.data(), expected.data(), n, draws);
    for (auto generate : generators<false>) {
        std::memset(actual.data(), 0xff, actual.size() * sizeof(float));
        generate(actual.data(), y.data(), n, draws);
        if (std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)))
            throw std::logic_error("scalar or interleaved word representation");
    }
}
}  // namespace tag_study::prefix::shuffle
