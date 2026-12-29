// Host fixtures for the standalone mixed MI96 tag study. No timed allocation,
// shuffle or random generation. Each target array starts with the observation.
#pragma once

#include "cuda_mi_tags.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tag_study {
namespace tag_cases {

enum class Data { Binary, Dense, Ternary, Skew, Masked };
struct Spec {
    const char* name;
    Shape shape;
    Data data;
};

constexpr auto timings() {
    // 81,287,588 candidate-row positions per sweep including observations.
    // The three 32,771-row cases share the unmodified source, first two
    // indices of each candidate and the original target permutation maps.
    return std::array{
        Spec{"u_tiny",      {   257, 12, 1,  12,  3}, Data::Binary},
        Spec{"u_dense",     { 16391, 40, 1,  40,  9}, Data::Dense},
        Spec{"pair_dense",  { 32771, 24, 2,  48,  9}, Data::Dense},
        Spec{"five_dense",  { 32771, 24, 5,  48,  9}, Data::Dense},
        Spec{"five_tall",   {131083, 16, 5,   8, 13}, Data::Ternary},
        Spec{"five_wide",   {  8197, 64, 5, 240,  5}, Data::Dense},
        Spec{"pair_skew",   { 65537, 16, 2,  16,  9}, Data::Skew},
        Spec{"pair_masked", { 32771, 24, 2,  48,  9}, Data::Masked},
    };
}

inline void check_shape(Shape g) {
    if (g.rows < 2 || g.rows > max_rows || !g.cols || g.cols > max_cols ||
        !g.arity || g.arity > max_arity || g.arity > g.cols ||
        !g.count || g.count > max_count || g.draws < 2 || g.draws > max_draws) {
        throw std::logic_error("MI tag fixture shape");
    }
}

inline Case finish(Case data) {
    const auto g = data.shape;
    check_shape(g);
    if (data.x.size() != g.cols * g.rows || data.targets.size() != g.draws * g.rows ||
        data.combos.size() != g.arity * g.count ||
        std::any_of(data.combos.begin(), data.combos.end(),
                    [g](unsigned col) { return col >= g.cols; })) {
        throw std::logic_error("MI tag fixture layout");
    }
    // As in build_feature_major_host<double>, accumulate every storage
    // word in row order, divide by all rows, then round the mean to float.
    // Finite pairing takes place after the centered interaction is formed.
    for (unsigned col = 0; col < g.cols; ++col) {
        double sum = 0;
        for (unsigned row = 0; row < g.rows; ++row) sum += data.x[col * g.rows + row];
        data.means.push_back(static_cast<float>(sum / g.rows));
    }
    return data;
}

// ABI 1.1 CUDA mix_permutation_seed and descending Fisher–Yates, as at
// 47d8367fb7ab196069b044b3be6578aa2d7974b8. Swap target values directly
// instead of gathering through a shuffled index vector. Seed is 201.
// The unsigned additions and multiplications wrap modulo 2^64.
inline std::uint64_t step(std::uint64_t& state) {
    auto z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline Case generated(Spec spec) {
    const auto g = spec.shape;
    check_shape(g);
    Case data{spec.name, g, {}, {}, {}, {}};
    // Feature-major dyadics in [-1,1), or sparse binary indicators.
    // Keep input, target and shuffle streams independent.
    std::uint64_t xs = 12345, ys = 67890;
    const auto value = [](std::uint64_t word) {
        return static_cast<float>(static_cast<int>(word >> 48) - 32768) * 0x1p-15f;
    };
    data.x.resize(g.cols * g.rows);
    for (unsigned col = 0; col < g.cols; ++col) {
        for (unsigned r = 0; r < g.rows; ++r) {
            const auto w = step(xs);
            float x = spec.data == Data::Skew ? float((w & 15u) == 0) : value(w);
            // Finite operands, zero-sum spikes, overflowing pair, finite centers.
            if (spec.data == Data::Masked && r < 2) x = r == 0 ? 0x1p90f : -0x1p90f;
            data.x[col * g.rows + r] = x;
        }
    }
    data.targets.resize(g.draws * g.rows);
    for (unsigned r = 0; r < g.rows; ++r) {
        const auto w = step(ys);
        float y = value(w);
        switch (spec.data) {
        case Data::Binary: y = float(r % 2); break;
        case Data::Ternary: y = (w & 7u) == 0 ? 96.f : ((w & 3u) == 1 ? 47.f : 0.f); break;
        case Data::Skew: y = float((w & 127u) == 0); break;
        case Data::Masked:
            if (r % 17 == 3) y = std::numeric_limits<float>::quiet_NaN();
            break;
        case Data::Dense: break;
        }
        data.targets[r] = y;
    }
    for (unsigned d = 1; d < g.draws; ++d) {
        auto* dst = data.targets.data() + g.rows * d;
        std::copy_n(data.targets.data(), g.rows, dst);
        std::uint64_t state = 201ull ^ (d - 1) * 0xD1B54A32D192ED03ull ^ 0xA5A5A5A59E3779B9ull;
        for (unsigned n = g.rows; n > 1; --n) {
            const unsigned j = static_cast<unsigned>(step(state) % n);
            std::swap(dst[n - 1], dst[j]);
        }
    }
    if (g.arity == 1) {
        for (unsigned i = 0; i < g.count; ++i) data.combos.push_back(i);
    } else {
        // Enumerate unique sorted prefixes by gap. Reserve three columns
        // of suffix space even in paired controls so prefix IDs agree.
        if (g.cols < 5) throw std::logic_error("MI tag prefix width");
        const unsigned end = g.cols - 3;
        for (unsigned gap = 1; gap < end && data.combos.size() < g.count * g.arity; ++gap) {
            for (unsigned a = 0; a + gap < end && data.combos.size() < g.count * g.arity; ++a) {
                data.combos.push_back(a);
                for (unsigned i = 0; i < g.arity - 1; ++i) data.combos.push_back(a + gap + i);
            }
        }
    }
    return finish(std::move(data));
}

using Map = std::vector<unsigned>;
inline Case gathered(const std::string& name, unsigned arity,
                     std::initializer_list<std::vector<float>> columns,
                     std::vector<unsigned> combos, const std::vector<float>& observed,
                     const std::vector<Map>& maps) {
    if (observed.size() > max_rows || columns.size() > max_cols || maps.size() >= max_draws ||
        !arity || combos.size() > max_count * max_arity || combos.size() % arity != 0) {
        throw std::logic_error("MI tag gather dimensions");
    }
    Shape g{static_cast<unsigned>(observed.size()), static_cast<unsigned>(columns.size()), arity,
            static_cast<unsigned>(combos.size() / arity), static_cast<unsigned>(maps.size() + 1)};
    check_shape(g);
    Case data{name, g, {}, {}, observed, std::move(combos)};
    for (const auto& column : columns) {
        if (column.size() != g.rows) throw std::logic_error("MI tag column length");
        data.x.insert(data.x.end(), column.begin(), column.end());
    }
    for (const auto& indices : maps) {
        if (indices.size() != g.rows) throw std::logic_error("MI tag gather length");
        for (const auto index : indices) data.targets.push_back(observed.at(index));
    }
    return finish(std::move(data));
}
}  // namespace tag_cases

inline std::vector<std::string> case_names(bool timed) {
    if (!timed) {
        return {"stale_range", "stale_decision", "stale_margin", "mask_unary", "mask_pair",
                "span", "ties", "third", "fourth", "ordered_overflow"};
    }
    std::vector<std::string> names;
    for (const auto& spec : tag_cases::timings()) names.emplace_back(spec.name);
    return names;
}

inline Case make_case(const std::string& name) {
    using tag_cases::gathered;
    using tag_cases::Map;
    for (const auto& spec : tag_cases::timings()) {
        if (name == spec.name) return tag_cases::generated(spec);
    }
    // For every witness n counts only jointly finite rows. Mixed uses
    // binary32 placement and binary64 probabilities. The correction is
    // (kx-1)(ky-1)/(2n), followed by a zero floor and division by
    // ln(min(kx,ky)) when both occupied counts exceed one (else +0).
    if (name == "stale_range") {
        // First two draws drop the maximum. Both axes are now balanced
        // binaries, so MI = 1 - 1/(12 ln(2)). Old Y labels give zero.
        return gathered(name, 1, {{0,1,0,1,0,1}}, {0}, {0,1,1000,0,1,1000},
                        {{0,1,0,1,0,1}, {0,1,0,1,0,1}, {1,1,1,1,1,1}, {5,4,3,2,1,0}});
    }
    if (name == "stale_decision") {
        // Observed Y counts 5:1 produce positive MI below that of every
        // 3:3 null. Corrected p=(20+1)/21. Stale Y labels give (0+1)/21.
        return gathered(name, 1, {{0,1,0,1,0,1}}, {0}, {0,1,0,1,0,1000},
                        std::vector<Map>(20, Map{0,1,0,1,0,1}));
    }
    if (name == "stale_margin") {
        // Same extrema, different multiplicities. First null has three,
        // one and two joint hits. Its Y probabilities must be 4/6 and 2/6.
        return gathered(name, 1, {{0,0,0,1,1,1}}, {0}, {0,0,0,1,1,1},
                        {{0,0,0,0,3,3}, {3,3,3,3,3,0}, {5,4,3,2,1,0}});
    }
    const float q = std::numeric_limits<float>::quiet_NaN();
    const float h = 0x1p90f;
    // Y's minimum and maximum are initially at rows 2 and 4. The
    // first swap puts the minimum on an invalid X, the second puts
    // the missing Y on the maximum X. Include repeated and empty draws.
    const std::vector<float> y{2,4,0,3,9,q,5,6};
    const std::vector<Map> maps{{2,1,0,3,4,5,6,7}, {0,1,2,3,5,4,6,7},
                                {2,2,2,2,4,4,4,4}, {5,5,5,5,5,5,5,5},
                                {0,1,2,3,4,5,6,7}};
    if (name == "mask_unary") {
        return gathered(name, 1,
                        {{q,q,-9,-4,-1,-3,-4,-3}, {q,q,q,q,q,q,q,q},
                         {0,1,2,3,4,5,6,7}, {q,q,q,q,1,2,q,q}},
                        {0,1,2,3}, y, maps);
    }
    if (name == "mask_pair") {
        // First product is [+Inf,+Inf,-9,-4,-1,-3,-4,-3]. Both
        // independent ranges survive the observation with n=5, hence
        // a correction denominator of 10. The next draws lose witnesses.
        return gathered(name, 2,
                        {{h,-h,-3,-2,-1,1,2,3}, {h,-h,3,2,1,-3,-2,-1},
                         {1,-1,1,-1,1,-1,1,-1}, {2,2,2,2,2,2,2,2}},
                        {0,1,0,2,1,3}, y, maps);
    }
    if (name == "span") {
        // Wide finite span -> +Inf, inverse zero and both endpoints bin 0.
        // Tiny span -> inverse +Inf, high endpoint bin 95. Neither the
        // bin index nor the number of occupied bins proves an extremum.
        const float hi = std::numeric_limits<float>::max();
        const float lo = std::numeric_limits<float>::min();
        return gathered(name, 1,
                        {{-hi,hi,-hi,hi,-hi,hi}, {lo,2*lo,lo,2*lo,lo,2*lo},
                         {-0.f,0.f,-0.f,0.f,-0.f,0.f}},
                        {0,1,2}, {-hi,hi,lo,2*lo,-0.f,0.f},
                        {{2,3,2,3,2,3}, {2,2,2,2,2,2}, {4,5,4,5,4,5}});
    }
    if (name == "ties") {
        // Same binary partition with different raw values. Swapping both
        // classes and repeating the observation must count every >= tie.
        return gathered(name, 1, {{1,1,2,2}, {-2,-2,4,4}}, {0,1}, {3,3,4,4},
                        {{2,3,0,1}, {0,1,2,3}, {0,1,2,3}});
    }
    if (name == "third" || name == "fourth") {
        const unsigned k = name == "third" ? 3u : 4u;
        return tag_cases::generated({name.c_str(), {257,8,k,8,4}, tag_cases::Data::Dense});
    }
    if (name == "ordered_overflow") {
        // Columns 1 and 3 agree. Multiplying the first two factors
        // overflows at rows 0 and 1 only for the first descriptor.
        const float tiny = 0x1p-90f;
        return gathered(name, 5,
                        {{h,-h,-3,-2,-1,1,2,3}, {h,-h,3,2,1,-3,-2,-1},
                         {tiny,-tiny,-1,1,-1,1,-1,1}, {h,-h,3,2,1,-3,-2,-1},
                         {1,-1,1,-1,1,-1,1,-1}, {1,-1,-1,1,1,-1,-1,1}},
                        {0,1,2,4,5, 0,2,3,4,5}, y, maps);
    }
    throw std::invalid_argument("unknown MI tag case");
}

}  // namespace tag_study
