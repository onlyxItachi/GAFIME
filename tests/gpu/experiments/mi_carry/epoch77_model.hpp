#ifndef GAFIME_TEST_MI_CARRY_EPOCH77_MODEL_HPP
#define GAFIME_TEST_MI_CARRY_EPOCH77_MODEL_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace epoch77 {
using U = std::uint32_t;
using Count = std::uint64_t;
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559);

struct Table {
    std::vector<U> x, y, joint;
    explicit Table(U b) : x(b), y(b), joint(b*b) {}
    void recover(U b) {
        // Exact integer sums. Each axis reads b*b cells and writes b bins.
        for (U i = 0; i < b; ++i)
            for (U j = 0; j < b; ++j) x[i] += joint[i*b+j];
        for (U j = 0; j < b; ++j)
            for (U i = 0; i < b; ++i) y[j] += joint[i*b+j];
    }
    bool operator==(const Table& t) const {
        return x == t.x && y == t.y && joint == t.joint;
    }
};

constexpr U warp_width = 32;
constexpr U invalid = UINT32_MAX;
using Tile = std::array<U, warp_width>;

static void check_that(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

// A site is one logical atomic operation in a warp round with at least one
// enabled lane. Distinct finalizers are distinct sites, even in one round.
struct Cost {
    Count sites = 0, lanes = 0;
    void charge(U width) {
        sites += width != 0;
        lanes += width;
    }
    Cost operator+(const Cost& rhs) const {
        return {sites + rhs.sites, lanes + rhs.lanes};
    }
};

// Only a strict majority of all 32 positions can win. Missing
// positions participate in the count but are never eligible.
static U elect(const Tile& keys) {
    for (U k : keys)
        if (k != invalid && std::count(keys.begin(), keys.end(), k) > 16)
            return k;
    return invalid;
}

static U checked_hot_sum(const Tile& counts) {
    const Count total = std::accumulate(counts.begin(), counts.end(), Count{0});
    if (total > UINT32_MAX) throw std::overflow_error("hot count beyond typed MI domain");
    return U(total);
}

template<class T>
U bin(T value, T low, T inverse, U b) {
    const T scaled = (value - low) * inverse;
    if (!(scaled > 0)) return 0;
    return scaled >= T(b-1) ? b-1 : U(scaled);
}

static void unit_checks() {
    Tile mass{};
    mass.fill(1u << 27);
    --mass.back();
    check_that(checked_hot_sum(mass) == UINT32_MAX, "limit sum");
    ++mass.back();
    bool refused = false;
    try { (void)checked_hot_sum(mass); }
    catch (const std::overflow_error&) { refused = true; }
    check_that(refused, "unrepresentable sum");

    Tile tie{};
    std::fill(tie.begin()+16, tie.end(), 1u);
    check_that(elect(tie) == invalid, "16/16 split cannot elect");
    tie.fill(invalid);
    std::fill(tie.begin(), tie.begin()+15, 9215u);
    check_that(elect(tie) == invalid, "invalid majority");
    tie[15] = tie[16] = 9215u;
    check_that(elect(tie) == 9215u, "17/32 highest valid key");
}
} // namespace epoch77

#endif
