#include "mi96_joint_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using gafime_mi96::JointLayout;
using gafime_mi96::joint_offset;
using gafime_mi96::typed_joint_offset;
using std::uint32_t;
constexpr uint32_t bins = 96, cells = bins * bins, threads = 256;
static_assert(typed_joint_offset<JointLayout::Mix, 96, float, double, double>(96, 1) == 98);
static_assert(typed_joint_offset<JointLayout::Xor, 96, float, double, double>(96, 1) == 97);
static_assert(typed_joint_offset<JointLayout::Linear, 96, float, double, double>(96, 1) == 96);
static_assert(typed_joint_offset<JointLayout::Mix, 96, double, double, double>(96, 1) == 96);
static_assert(typed_joint_offset<JointLayout::Mix, 96, float, float, float>(96, 1) == 96);
static_assert(typed_joint_offset<JointLayout::Mix, 64, float, double, double>(64, 1) == 64);
static_assert(typed_joint_offset<JointLayout::Mix, 0, float, double, double>(96, 1) == 96);
using Table = std::array<uint32_t, cells>;
using Columns = std::array<bool, bins>;

// Fixed reference values, also used as inputs to the adverse scatter.
constexpr std::array<uint32_t, 32> mixed{
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    5, 7, 1, 3, 13, 15, 9, 11, 21, 23, 17, 19, 29, 31, 25, 27};

void require(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", why);
        std::exit(EXIT_FAILURE);
    }
}

template <JointLayout L>
void check_streams(const Table& owner, const Columns& occupied) {
    Table reference{}, physical{};
    // Include empty cells inside populated columns and multiple updates per word.
    for (uint32_t y = 0; y < bins; ++y) {
        if (!occupied[y]) continue;
        for (uint32_t x = 0; x < bins; ++x) {
            const uint32_t i = bins * x + y;
            reference[i] = (17 * x + y) % 7;
            for (uint32_t n = 0; n < reference[i]; ++n) ++physical[joint_offset<L>(i, x)];
        }
    }
    for (uint32_t i = 0; i < cells; ++i) {
        require(physical[i] == reference[owner[i]], "wrong joint count");
    }

    // Compare each original leaf's ordered (logical cell, count) sequence.
    // A lone column in a residue can step by eight X bins. Multiple columns
    // in one residue must stay interleaved in the original 256-thread walk.
    for (uint32_t tid = 0; tid < threads; ++tid) {
        uint32_t live = 0, column = 0;
        for (uint32_t y = tid % 32; y < bins; y += 32) {
            if (occupied[y]) {
                ++live;
                column = y;
            }
        }
        const uint32_t x0 = (3 * (tid / 32 + 8 - column / 32)) % 8;
        const uint32_t first = live == 1 ? bins * x0 + column : tid;
        const uint32_t step = live == 1 ? 8 * bins : threads;
        uint32_t next = tid;
        for (uint32_t i = first; i < cells; i += step) {
            const uint32_t p = joint_offset<L>(i, i / bins);
            if (!physical[p]) continue;
            while (next < cells && !reference[next]) next += threads;
            require(next < cells && owner[p] == next && physical[p] == reference[next],
                    "joint stream changed order or value");
            next += threads;
        }
        for (; next < cells; next += threads) require(!reference[next], "missing joint term");
    }
}

template <JointLayout L>
void check_layout() {
    Table owner{};
    owner.fill(cells);
    for (uint32_t i = 0; i < cells; ++i) {
        const uint32_t x = i / bins;
        const uint32_t u = x % 32;
        const uint32_t mask = L == JointLayout::Linear ? 0 : L == JointLayout::Xor ? u : mixed[u];
        const uint32_t p = joint_offset<L>(i, x);
        require(p < cells && p / 32 == i / 32 && p == (i ^ mask), "unexpected joint address");
        require(owner[p] == cells && joint_offset<L>(p, x) == i, "joint layout is not bijective");
        owner[p] = i;
    }
    Columns columns{};
    columns[0] = columns[48] = columns[95] = true;
    check_streams<L>(owner, columns);
    columns[32] = columns[64] = columns[1] = true;
    check_streams<L>(owner, columns);
    columns.fill(true);
    check_streams<L>(owner, columns);
}

struct Pressure {
    uint32_t banks, max_words_per_bank, max_updates_per_word;
    bool operator==(const Pressure&) const = default;
};

// Toy word-address model only. A shared address and distinct words in one
// bank are different phenomena. Neither count predicts a hardware latency.
template <JointLayout L>
Pressure scatter(auto x, auto y) {
    Table updates{};
    std::array<uint32_t, 32> words{};
    Pressure result{};
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t p = joint_offset<L>(bins * x(lane) + y(lane), x(lane));
        auto& count = updates[p];
        auto& distinct = words[p % 32];
        if (++count == 1) {
            if (++distinct == 1) ++result.banks;
        }
        result.max_words_per_bank = std::max(result.max_words_per_bank, distinct);
        result.max_updates_per_word = std::max(result.max_updates_per_word, count);
    }
    return result;
}

void check_banks() {
    using enum JointLayout;
    constexpr Pressure spread{32, 1, 1}, collapse{1, 32, 1}, shared{1, 1, 32};
    const auto check = [](auto x, auto y, Pressure linear, Pressure simple, Pressure mix) {
        require(scatter<Linear>(x, y) == linear, "linear bank model");
        require(scatter<Xor>(x, y) == simple, "xor bank model");
        require(scatter<Mix>(x, y) == mix, "mix bank model");
    };
    const auto constant = [](uint32_t) { return 95u; };
    const auto lane = [](uint32_t i) { return i; };
    check(lane, constant, collapse, spread, spread);
    check(lane, lane, spread, collapse, spread);
    check(lane, [](uint32_t i) { return mixed[i]; }, spread, spread, collapse);
    check(constant, constant, shared, shared, shared);
    check(constant, lane, spread, spread, spread);
}

}  // namespace

int main() {
    check_layout<JointLayout::Linear>();
    check_layout<JointLayout::Xor>();
    check_layout<JointLayout::Mix>();
    check_banks();
}
