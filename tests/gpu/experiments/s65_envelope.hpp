// Universal decisions for one observed magnitude against one descriptor.
// Applies only to the bounded signed-byte, bijective, FP64 experiment.
#pragma once

#include "s61_cut.hpp"

namespace gafime_s61 {
enum class Verdict : int { pending, miss, hit };

struct Envelope {
    // Positive magnitudes of the smallest and largest signed nH - sumX sumY.
    // Each endpoint is attained and every signed value differs by a
    // multiple of period. Some integers on either progression can be gaps.
    I negative, positive, period;
};

inline int spacing(const Axis& a) {
    int g = 0;
    for (int v = a.low + 1; v <= a.high && g != 1; ++v)
        if (a.counts[v + 128]) g = std::gcd(g, v - a.low);
    return g;
}

// Merge the two filled histograms. Swapping two crossed assignments
// increases H by (x2-x1)(y2-y1) for x2>=x1 and y2>=y1. Opposite orders
// therefore minimize H and equal orders maximize H. No row sort is needed.
inline I endpoint(const Axis& x, const Axis& y, int n, bool reverse) {
    I h = 0;
    int i = -1, j = reverse ? 256 : -1;
    int a = 0, b = 0;
    while (n) {
        while (!a) {
            ++i;
            check(i < 256, "feature histogram");
            a = x.counts[i];
        }
        while (!b) {
            j += reverse ? -1 : 1;
            check(j >= 0 && j < 256, "target histogram");
            b = y.counts[j];
        }
        const int m = std::min(a, b);
        check(m > 0 && m <= n, "histogram count");
        // Aggregate absolute value at most n*128*128 <= 2^32.
        h += I(m) * (i - 128) * (j - 128);
        n -= m;
        a -= m;
        b -= m;
    }
    return h;
}

inline Envelope envelope(const Axis& x, const Axis& y, int n) {
    const I step = I(n) * spacing(x) * spacing(y);
    if (step == 0) return {0, 0, 1};
    // x=c+g*u and y=d+h*v imply nH-AB=gh(n*sum(u*v)-sum(u)*sum(v)).
    // sum(u),sum(v) are invariant. Zero is the expected signed value
    // over all permutations, so the extrema must straddle zero.
    const I ab = x.total * y.total;
    const I neg = ab - I(n) * endpoint(x, y, n, true);
    const I pos = I(n) * endpoint(x, y, n, false) - ab;
    check(neg > 0 && neg <= limit && pos > 0 && pos <= limit &&
          (neg + pos) % step == 0, "covariance extrema");
    return {neg, pos, step};
}

inline Verdict classify(const Envelope& e, Cut c, I cap) {
    // The signed-count decision misses below M and requires replay in
    // [max(lo,cap+1),hi). All remaining magnitudes hit. A replay interval
    // can separate two hit intervals, including at the exact-mass cutoff.
    const I m = std::max(c.lo, std::min(c.exact, cap + 1));
    if (std::max(e.negative, e.positive) < m) return Verdict::miss;
    const I a = std::max(c.lo, cap + 1);
    for (I end : {e.negative, e.positive}) {
        // Walk neither rows nor draws. The progression ends at end and
        // begins at end % period. The first term >=a is a+(end-a)%period.
        if (end % e.period < m) return Verdict::pending;
        if (a <= end && a + (end - a) % e.period < c.hi) return Verdict::pending;
    }
    return Verdict::hit;
}
}  // namespace gafime_s61
