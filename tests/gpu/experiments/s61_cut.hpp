// Research only: finite signed bytes, exact bijections, cached unscaled FP64
// moments, FE_TONEAREST. See signed-pearson.md. Never substitute ideal norms.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gafime_s61 {
using I = std::int64_t;
using U = std::uint64_t;
using Wide = unsigned __int128;
constexpr I limit = I{1} << 51;

inline void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Axis {
    I total = 0, ss = 0, high_count = 0;
    int low = 127, high = -128;
    int mode = 0, mode_count = 0;
    bool binary = true;
    std::array<int, 256> counts{};
};

inline Axis axis(const std::int8_t* v, int n) {
    Axis a;
    auto& counts = a.counts;
    for (int i = 0; i < n; ++i) {
        int x = v[i];
        ++counts[x + 128];
        a.total += x;
        a.ss += x * x;
        a.low = std::min(a.low, x);
        a.high = std::max(a.high, x);
    }
    // The first maximum breaks ties toward the smaller signed byte.
    const auto* peak = std::max_element(counts.begin(), counts.end());
    a.mode = static_cast<int>(peak - counts.begin()) - 128;
    a.mode_count = *peak;
    a.high_count = counts[a.high + 128];
    a.binary = a.high == a.low || a.high_count + counts[a.low + 128] == n;
    return a;
}

struct Bound {
    unsigned shift;
    U weight;
};

inline Bound bound(const Axis& a, int n) {
    const I g = std::gcd(a.total, I{n});
    I scale = n / g;
    if (scale & (scale - 1)) return {0, 0};
    const I w = scale * a.ss - (a.total / g) * a.total;
    check(0 <= w && w <= (I{1} << 50), "variance bound");
    unsigned shift = 0;
    while (scale > 1) { scale >>= 1; ++shift; }
    return {shift, U(w)};
}

// For every bijection J=|2^s H - n p_x p_y| is an integer, where
// p_x,p_y are reduced mean numerators. Hence J=K*2^s/n with no remainder.
// Convert the per-draw mass test into one inclusive, per-pair K cutoff.
inline I certified_through(Bound x, Bound y, int n) {
    if (!x.weight || !y.weight) return -1;
    const unsigned s = x.shift + y.shift;  // <= 36
    const Wide p = Wide(x.weight) * y.weight;
    if (p <= (Wide(1) << (106 - s))) return limit;
    if (p > (Wide(1) << (108 - s))) return -1;
    const Wide mass2 = p << s;  // <= 2^108 only after the two guards
    U lo = U{1} << 53, hi = U{1} << 54;
    while (lo < hi) {
        const U mid = lo + (hi - lo) / 2;
        if (Wide(mid) * mid < mass2) lo = mid + 1;
        else hi = mid;
    }
    // lo = ceil(sqrt(mass2)) > 2^53. Thus J_max < 2^53.
    const U max_j = (U{1} << 54) - lo;
    return I(std::min(Wide(limit), (Wide(max_j) * n) >> s));
}

struct Cut {
    I lo, hi, exact;
};

// k < lo is a miss. k >= hi is a hit. Within the ambiguous band, the
// stored exact threshold is usable only if k <= certified_through.
inline Cut make_cut(int n, double d, double q) {
    check(std::isfinite(q) && q >= 0 && std::isfinite(d) &&
          (d == 0 || (d >= 0.25 && d <= 8.0 * 128 * 128 * n)), "cut domain");
    if (q == 0) return {0, 0, 0};
    if (q > 1 || d == 0) return {limit + 1, limit + 1, limit + 1};
    I lo = 0, hi = limit + 1;
    if (q >= 0x1p-500) {
        const I g = (n + 127) / 128;
        const I b = I(std::ceil((q * d) * n));
        lo = std::clamp(b - g, I{0}, limit + 1);
        hi = std::clamp(b + g, I{0}, limit + 1);
    }
    // The rounded composed division is monotone for positive n,d.
    // Search only the undecided interval. hi is a valid miss sentinel.
    I left = lo, right = hi;
    while (left < right) {
        const I mid = left + (right - left) / 2;
        if ((double(mid) / n) / d >= q) right = mid;
        else left = mid + 1;
    }
    return {lo, hi, left};
}
}  // namespace gafime_s61
