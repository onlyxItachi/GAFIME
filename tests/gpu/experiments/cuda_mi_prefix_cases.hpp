// Deterministic, closed input set for the CUDA null-bank comparison.
// 'draws' in Case includes the original target. Private launches exclude it.
#pragma once
#include "cuda_mi_tag_cases.hpp"
#include <bit>
#include <cstring>
#include <numeric>

namespace tag_study::prefix {
constexpr std::uint64_t seed = 201;

inline void build_nulls(float* bank, const float* y, unsigned n, unsigned draws, bool direct) {
    for (unsigned d = 0; d < draws; ++d) {
        auto* to = bank + d * n;
        std::uint64_t state = seed ^ (d * 0xD1B54A32D192ED03ull) ^ 0xA5A5A5A59E3779B9ull;
        if (direct) {
            std::memcpy(to, y, n * sizeof(float));
            for (unsigned end = n; end > 1; --end) {
                const auto j = tag_cases::step(state) % end;
                if (j == end - 1) continue;
                // Keep object representations, including zero signs, intact.
                unsigned char tmp[sizeof(float)];
                std::memcpy(tmp, to + end - 1, sizeof(tmp));
                std::memcpy(to + end - 1, to + j, sizeof(tmp));
                std::memcpy(to + j, tmp, sizeof(tmp));
            }
        } else {
            // Match the per-draw u64 allocation + gather in the measured DSO.
            std::vector<std::uint64_t> order(n);
            std::iota(order.begin(), order.end(), std::uint64_t{0});
            for (std::uint64_t end = n; end > 1; --end)
                std::swap(order[end-1], order[tag_cases::step(state) % end]);
            for (unsigned r = 0; r < n; ++r)
                std::memcpy(to + r, y + order[r], sizeof(float));
        }
    }
}

// Match the row-major generator and signed zeros in cuda_mi_draw_abi.hpp
// (Spread and Hidden only). The first hidden null ties X0 via omitted X1.
inline Case balanced(const std::string& name, unsigned width, unsigned draws, bool tie) {
    const unsigned n = tie ? 8192 : 81923;
    const Shape g{n, width, 1, width, draws + 1};
    tag_cases::check_shape(g);
    if (tie && width != 3 && width != 1) throw std::logic_error("hidden width");
    Case data{name, g, {}, {}, {}, {}};
    data.x.resize(n * width);
    data.targets.resize(n * g.draws);
    data.combos.resize(width);
    std::iota(data.combos.begin(), data.combos.end(), 0u);
    unsigned balance = 0;
    for (unsigned i = 0; i < n; ++i) {
        balance += (n + 1) / 2;
        data.targets[i] = balance >= n ? 1.f : ((i >> 1) & 1u ? -0.f : 0.f);
        if (balance >= n) balance -= n;
    }
    build_nulls(data.targets.data() + n, data.targets.data(), n, draws, false);
    std::uint64_t rng = seed ^ 0x367cd4a62a91c413ull;
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned c = 0; c < width; ++c)
            data.x[c * n + i] = float(tag_cases::step(rng) >> 57);
        data.x[i] = data.targets[i];
        if (tie && width == 3) {
            data.x[n + i] = data.targets[n + i];
            data.x[2 * n + i] = 0;
        }
    }
    return tag_cases::finish(std::move(data));
}

constexpr std::array<const char*, 8> panels{
    "short", "balanced", "five_tall", "pair_skew", "pair_dense",
    "five_dense", "five_wide", "pair_masked"
};

// All 96 bins are occupied. Each indicator pair squares to one with zero
// fitted mean. Thus the first product equals Y and the second, if present,
// equals the first null. Reporting only X0 cannot shrink the null family.
inline Case planted(const std::string& name, bool hidden) {
    constexpr unsigned n = 96 * 864;
    const Shape g{n, 6, 5, hidden ? 2u : 1u, 21};
    tag_cases::check_shape(g);
    Case data{name, g, {}, {}, {}, {0,1,2,3,4}};
    if (hidden) data.combos.insert(data.combos.end(), {1,2,3,4,5});
    data.x.resize(g.cols * n);
    data.targets.resize(g.draws * n);
    for (unsigned i = 0; i < n; ++i) {
        data.x[i] = data.targets[i] = float(2*int(i%96) - 95);
        data.x[n+i] = data.x[2*n+i] = (i & 1) ? 1.f : -1.f;
        data.x[3*n+i] = data.x[4*n+i] = (i & 8) ? 1.f : -1.f;
    }
    build_nulls(data.targets.data()+n, data.targets.data(), n, g.draws-1, false);
    std::copy_n(data.targets.data()+n, n, data.x.data()+5*n);
    return tag_cases::finish(std::move(data));
}

inline Case fixture(const std::string& name) {
    if (name == "tie") return balanced(name, 3, 3, true);
    if (name == "alone") return balanced(name, 1, 20, true);
    if (name == "hidden") return balanced(name, 3, 20, true);
    if (name == "five_alone" || name == "five_hidden") return planted(name, name == "five_hidden");
    if (name == "short") return balanced(name, 8, 3, false);
    if (name == "balanced") return balanced(name, 48, 15, false);
    for (auto spec : tag_cases::timings()) {
        if (spec.name != name) continue;
        // Keep the tall and adverse wide TG30 controls. Move the remaining
        // cells above the planner's 96-bin row floor and match dense prefixes.
        if (name != "five_tall" && name != "five_wide") spec.shape.rows = 81923;
        auto data = tag_cases::generated(spec);
        const auto n = spec.shape.rows;
        std::vector<float> reordered(n * (spec.shape.draws - 1));
        build_nulls(reordered.data(), data.targets.data(), n, spec.shape.draws - 1, false);
        if (std::memcmp(data.targets.data() + n, reordered.data(), reordered.size()*sizeof(float)))
            throw std::logic_error("index gather differs from direct value swaps");
        return data;
    }
    throw std::logic_error("unknown fixture");
}
}  // namespace tag_study::prefix
