// Shared host-side oracle checks and plan for the standalone decision probes.
#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#if __cplusplus < 201703L || defined(__FAST_MATH__)
#error "Requires C++17 or later and precise floating-point operations"
#endif

namespace {
using Word = unsigned long long;
using Clock = std::chrono::steady_clock;
constexpr unsigned kRows = 1024, kWidth = 32, kDraws = 20, kGroups = 2;
static_assert(sizeof(unsigned) == 4 && sizeof(Word) == 8 && sizeof(double) == 8);
static_assert(std::numeric_limits<double>::is_iec559 && kDraws < 32);
static_assert(kRows == 32 * 32 && kRows * kRows < 0x7fffffffU);

struct Case {
    unsigned width, draws;
    Word observed;
    unsigned cuts[kGroups], masks[kGroups];
};
#include "pearson_groups_fixture.cuh"

static_assert(sizeof(kX) == kWidth * 32 * sizeof(unsigned));
static_assert(sizeof(kY) == kDraws * 32 * sizeof(unsigned));
static_assert(sizeof(kScores) == kWidth * kDraws * sizeof(Word));
constexpr unsigned kCasesCount = sizeof(kCases) / sizeof(Case);
static_assert(kCasesCount == 13);

enum Arm : unsigned { Cell, Group, Cut };

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

double real(Word bits) {
    double v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

Word word(double v) {
    Word bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

unsigned population(unsigned value) {
    unsigned n = 0;
    while (value) {
        value &= value - 1;
        ++n;
    }
    return n;
}

struct Supports {
    unsigned x[kGroups], y;
};

Supports validate() {
    require(std::fegetround() == FE_TONEAREST, "host rounding");
    const auto ones = [](const unsigned* data) {
        unsigned k = 0;
        for (unsigned i = 0; i < 32; ++i) k += population(data[i]);
        return k;
    };
    Supports s{{ones(kX), ones(kX + 32)}, ones(kY)};
    require(s.x[0] == 128 && s.x[1] == 448 && s.y == 256, "support");
    for (unsigned i = 0; i < kWidth; ++i) {
        require(ones(kX + i * 32) == s.x[i % kGroups], "feature class");
    }
    for (unsigned j = 0; j < kDraws; ++j) {
        require(ones(kY + j * 32) == s.y, "draw support");
    }
    for (const Case& c : kCases) {
        require(c.width >= kGroups && c.width <= kWidth && c.draws && c.draws <= kDraws,
                "case shape");
        require(std::abs(real(c.observed)) <= 1., "finite observation magnitude");
    }
    return s;
}

struct Plan {
    unsigned width, center[kGroups], cuts[kGroups];
    double norm[kGroups], q;
};

Plan prepare(Arm arm, const Supports& s, const Case& c) {
    Plan p{};
    p.width = c.width;
    const double q = std::abs(real(c.observed));
    p.q = arm == Cut ? std::numeric_limits<double>::quiet_NaN() : q;
    const double sy = s.y * (kRows - s.y) / double(kRows);
    for (unsigned g = 0; g < kGroups; ++g) {
        p.center[g] = s.x[g] * s.y;
        const double sx = s.x[g] * (kRows - s.x[g]) / double(kRows);
        const double d = std::sqrt(sx * sy);
        const double scale = kRows * d;
        if (arm == Cut) {
            // scale <= 2^18 here. B-1 is below the exact quotient midpoint
            // by much more than the product rounding error. B+1 is above
            // q*scale. Probe only B with the original rounded division.
            const unsigned b = static_cast<unsigned>(q * scale);
            p.cuts[g] = b + unsigned(double(b) / scale < q);
            p.norm[g] = std::numeric_limits<double>::quiet_NaN();
        } else {
            p.norm[g] = arm == Cell ? d : scale;
        }
    }
    return p;
}

struct Result {
    unsigned hit[kDraws * kGroups];
};
struct Answer {
    unsigned masks[kGroups], count;
    Word p;
};

Answer answer(const Case& c, const Result& result) {
    Answer out{};
    for (unsigned j = 0; j < kDraws; ++j) {
        for (unsigned g = 0; g < kGroups; ++g) {
            const unsigned hit = result.hit[j * kGroups + g];
            if (j < c.draws) {
                require(hit <= 1, "unwritten decision");
                out.masks[g] |= hit << j;
            } else {
                require(hit == ~0U, "draw tail overwritten");
            }
        }
    }
    out.count = population(out.masks[0] | out.masks[1]);
    out.p = word(double(out.count + 1) / double(c.draws + 1));
    return out;
}

void compare(const Case& c, Arm arm, const Plan& plan, const Answer& out) {
    for (unsigned g = 0; g < kGroups; ++g) {
        require(arm != Cut || plan.cuts[g] == c.cuts[g], "cut mismatch");
        require(out.masks[g] == c.masks[g], "decision mismatch");
    }
}
}  // namespace
