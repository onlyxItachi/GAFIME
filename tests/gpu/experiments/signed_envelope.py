"""Independent integer enclosure and permutation controls for signed counts.

The Python audit constructs signed endpoints from centered integer values
and partitions each progression at every decision boundary. The CUDA host
uses raw integer products and a direct interval test. Run this file alone
for exhaustive small controls and two wide counterexamples.
"""

import itertools as it
import json
import math
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from typing import NamedTuple


LIMIT = 1 << 51
TINY = 2.0**-500
OPEN, MISS, HIT = 0, 1, 2


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Pair(NamedTuple):
    n: int
    step: int
    neg: int   # absolute value of the most negative signed numerator
    pos: int   # largest positive numerator
    cap: int

    @property
    def lower(self):
        return min(self.neg % self.step, self.pos % self.step)

    @property
    def upper(self):
        return max(self.neg, self.pos)


def pair(x, y):
    """Histogram endpoints and a superset of attainable signed numerators."""
    n = sum(x.values())
    require(n == sum(y.values()) and 3 <= n <= 2**18, "pair size")

    def axis(counts):
        require(counts and all(type(a) is int and -128 <= a <= 127 and
                               type(m) is int and m > 0 for a, m in counts.items()), "axis")
        avg = F(sum(a * m for a, m in counts.items()), n)
        scale = avg.denominator
        mass = sum(m * (a * scale - avg.numerator)**2 for a, m in counts.items())
        origin = min(counts)
        gap = math.gcd(*(a - origin for a in counts))
        return avg, scale, mass, gap

    ax, sx, mx, gx = axis(x)
    ay, sy, my, gy = axis(y)
    scale = sx * sy
    cap = -1
    # Work directly with the two integer squared norms and unbounded isqrt.
    if mx * my and (scale & (scale - 1)) == 0:
        ceil_mass = math.isqrt(mx * my - 1) + 1
        if ceil_mass <= 2**53:
            cap = LIMIT
        elif ceil_mass <= 2**54:
            cap = min(LIMIT, (2**54 - ceil_mass) * n // scale)

    def signed(reverse):
        # Sum the centered integer products in blocks, descending Y for min.
        ys = iter(sorted(y.items(), reverse=reverse))
        left = 0
        total = 0
        for a, count in sorted(x.items()):
            while count:
                if not left:
                    b, left = next(ys)
                take = min(count, left)
                total += take * (a * sx - ax.numerator) * (b * sy - ay.numerator)
                count -= take
                left -= take
        value, rem = divmod(total * n, scale)
        require(not rem, "integer centered endpoint")
        return value

    result = Pair(n, n * (gx * gy or 1), -signed(True), signed(False), cap)
    require(min(result.neg, result.pos) >= 0 and result.upper <= LIMIT and
            (result.neg + result.pos) % result.step == 0, "endpoint range")
    return result


def midpoint(v):
    """Boundary for RN(z) >= v and whether equality is accepted."""
    m = (F(math.nextafter(v, 0.0)) + F(v)) / 2
    return m, float(m) == v


@lru_cache(maxsize=8192)
def cut(n, d, q):
    """Invert both binary64 divisions by exact midpoint arithmetic."""
    require(math.isfinite(q) and q >= 0 and (d == 0 or .25 <= d <= 8 * 128**2 * n),
            "cut domain")
    if not q:
        return 0, 0, 0
    if q > 1 or not d:
        return (LIMIT + 1,) * 3
    lo, hi = 0, LIMIT + 1
    if q >= TINY:
        b, g = math.ceil((q * d) * n), math.ceil(F(n, 128))
        lo, hi = min(LIMIT + 1, max(0, b - g)), min(LIMIT + 1, b + g)
    m, inclusive = midpoint(q)
    edge = m * F(d)
    first = float(edge)
    if F(first) < edge or (F(first) == edge and not inclusive):
        first = math.nextafter(first, math.inf)
    m, inclusive = midpoint(first)
    exact = math.ceil(n * m) if inclusive else math.floor(n * m) + 1
    return lo, hi, min(hi, max(lo, exact))


def state(k, cuts, cap):
    lo, hi, exact = cuts
    if k < lo:
        return MISS
    if k >= hi:
        return HIT
    if k > cap:
        return OPEN
    return HIT if k >= exact else MISS


def envelope(p, cuts):
    # Partition at every integer decision boundary.  In each interval and
    # on each sign, step down from its actual extremum to the last residue
    # below the right edge.  Gaps between attainable permutations can only
    # enlarge this superset, hence a mixed result must be left unresolved.
    edges = sorted({0, *cuts, p.cap + 1, LIMIT + 1})
    states = set()
    for a, b in it.pairwise(edges):
        for end in (p.neg, p.pos):
            last = min(end, b - 1)
            k = last - (last - end) % p.step
            if k >= a:
                states.add(state(k, cuts, p.cap))
    require(states, "empty lattice")
    return next(iter(states)) if len(states) == 1 else OPEN


def compact(p, cuts):
    """A separate O(1) all-miss/all-hit test, including cap inside the band."""
    lo, hi, exact = cuts
    m = max(lo, min(exact, p.cap + 1))
    if p.upper < m:
        return MISS
    if p.lower < m:
        return OPEN
    a, b = max(lo, p.cap + 1), min(hi, p.upper + 1)
    if any(a + (res - a) % p.step < b for res in (p.lower, -p.lower)):
        return OPEN
    return HIT


def small_dot(x, y):
    # For n <= 16 there is only one product per lane in either geometry.
    v = [a * b for a, b in zip(x, y, strict=True)] + [0.0] * (16 - len(x))
    for stride in (8, 4, 2, 1):
        v = [v[i] + v[i + stride] for i in range(stride)]
    return v[0]


def small():
    stats = Counter()
    for n in (3, 4):
        xs = it.combinations_with_replacement((-4, 0, 4), n)
        ys = it.combinations_with_replacement((-3, 0, 2), n)
        for x, y in it.product(xs, ys):
            stats["pairs"] += 1
            p = pair(Counter(x), Counter(y))
            a, b = sum(x) / n, sum(y) / n
            cx, cy = [v - a for v in x], [v - b for v in y]
            d = math.sqrt(small_dot(cx, cx) * small_dot(cy, cy))
            draws = []
            for z in sorted(set(it.permutations(y))):
                signed = sum((x[i] - x[j]) * (z[i] - z[j])
                             for i, j in it.combinations(range(n), 2))
                dot = small_dot(cx, [v - b for v in z])
                score = min(1.0, abs(dot / d)) if d else 0.0
                draws.append((signed, score))
            require(min(k for k, _ in draws) == -p.neg and
                    max(k for k, _ in draws) == p.pos, "brute endpoints")
            require(all(abs(k) >= p.lower and (k - p.pos) % p.step == 0
                        for k, _ in draws), "brute residue")
            levels = {0., math.ulp(0.), math.nextafter(TINY, 0.), TINY, .125, .5, 1.,
                      math.nextafter(1., math.inf)}
            for _, score in draws:
                levels.update((math.nextafter(score, 0.), score, math.nextafter(score, math.inf)))
            for q in sorted(levels):
                c = cut(n, d, q)
                flag = envelope(p, c)
                require(flag == compact(p, c), "compact rule")
                stats[("open", "miss", "hit")[flag]] += 1
                for signed, score in draws:
                    s = state(abs(signed), c, p.cap)
                    want = HIT if score >= q else MISS
                    require(not flag or flag == s, "envelope disagrees with S61")
                    require(not s or s == want, "S61 disagrees with full small dot")
                    stats["comparisons"] += 1
    gap = pair({0: 2, 1: 1}, {0: 1, 1: 1, 4: 1})
    require(gap.lower == 1 and {abs(3 * v - 5) for v in (0, 1, 4)} == {2, 5, 7},
            "unattained lower")
    return stats


def hidden():
    """The same K can lie on both sides of a native inclusive threshold."""
    def centered(i):
        return [float(j == i) - 1 / 9 for j in range(9)]

    p = pair({0: 8, 1: 1}, {0: 8, 1: 1})
    xs = [centered(0), centered(7)]
    yy = small_dot(xs[0], xs[0])
    ds = [math.sqrt(small_dot(x, x) * yy) for x in xs]
    for d in ds:
        c = cut(9, d, .125)
        require(state(1, c, p.cap) == envelope(p, c) == compact(p, c) == OPEN,
                "one-hot ambiguity")
    for i in (1, 2, 3, 4, 5, 6, 8):
        scores = [abs(small_dot(x, centered(i)) / d) for x, d in zip(xs, ds)]
        if min(scores) < .125 <= max(scores):
            return dict(target_one=i, k=1, scores=[s.hex() for s in scores], replay=[0, 1])
    raise ValueError("expected the hidden one-hot winner")


def wide():
    """Symbolic controls.  No 131072-element axis or device work is needed."""
    n = 1 << 17
    output = []
    for ones, expected in ((442, OPEN), (441, HIT)):
        h = {-8: 8188, -1: 449 - ones, 0: 114246, 1: ones, 8: 8189}
        p = pair(h, h)
        a = sum(m * v for v, m in h.items())
        require(p.lower == p.cap == a * a - n and p.upper == 2**37 - p.lower,
                "wide cap")
        # Sxx is exact.  Each lane has <=1024 terms, each scaled square
        # < 2**41.  Every tree sum combines an even number of odd squares
        # and lies below 2**54.  D still uses rounded multiplication/sqrt.
        s = p.upper / n
        d = math.sqrt(s * s)
        q = (p.lower / n) / d
        c = cut(n, d, q)
        # Align one or two +1 entries and place all other nonzeros on zeros.
        require(h[0] > n // 2 and h[1] >= 2, "disjoint remaining support")
        ks = [abs(n * dot - a * a) for dot in (1, 2)]
        require(state(ks[0], c, p.cap) == state(p.upper, c, p.cap) == HIT
                and state(ks[1], c, p.cap) == expected, "nonconvex decision")
        require(envelope(p, c) == compact(p, c) == expected, "nonconvex envelope")
        output.append(dict(ones=ones, k=ks, cap=p.cap, cuts=c, d=d.hex(), q=q.hex(),
                           envelope=expected))
    return output


def _wide(name, ones):
    n = 1 << 17
    negatives = 449 - ones
    left = 8188 + negatives
    right = left + 114246
    x = ((-8.,) * 8188 + (-1.,) * negatives + (0.,) * 114246
         + (1.,) * ones + (8.,) * 8189)

    # Swap every nonzero except the first two +1 entries with distinct
    # zeros. One more transposition leaves just a single +1 aligned.
    # The two tuples share their index objects. Identity needs no list.
    order = list(range(n))
    zero = left
    for i in it.chain(range(left), range(right + 2, n)):
        order[i], order[zero] = order[zero], order[i]
        zero += 1
    two = tuple(order)
    order[right + 1], order[zero] = order[zero], order[right + 1]
    orders = (tuple(order), two, range(n))

    # Here (n*x - total)^2 is odd and < 2^41. Lane prefixes have <=1024
    # terms, then every tree sum is even and < 2^54 in these scaled units.
    # Thus cached Sxx = Syy = s exactly. Keep the native product and sqrt.
    total = 8 + ones - negatives
    low = total * total - n
    s = (n * 1048577 - total * total) / n
    q = (low / n) / math.sqrt(s * s)
    return name, [x], x, orders, [(0, q)]


def lattice_controls():
    # H = 1, 2, 1048577. The H=2 draw alone needs native replay for
    # 442 ones. For 441 ones it lies above the ambiguous interval.
    yield _wide("lattice-open", 442)
    yield _wide("lattice-hit", 441)

    # Power-of-two scaling and opposite column signs preserve the n=9
    # one-hot magnitudes. Every possible target position occurs once.
    # At some disjoint positions both K are 8192, but only the unreported
    # descriptor reaches 1/8. Keep two distinct thresholds on ID zero.
    xs = [[64.] + [0.] * 8, [0.] * 7 + [-64., 0.]]
    y = [-128.] + [0.] * 8
    orders = []
    for i in range(9):
        order = list(range(9))
        order[0], order[i] = order[i], order[0]
        orders.append(tuple(order))
    reports = [(0, -0.125), (0, -math.nextafter(0.125, math.inf))]
    yield "lattice-hidden", xs, y, orders, reports


def outcomes(xs, y, trial):
    dy = Counter(map(int, y))
    pairs = [pair(Counter(map(int, x)), dy) for x in xs]
    ds = [float.fromhex(v) for v in trial["denominators"]]
    rows = []
    live = 0
    for obs in trial["observed"]:
        q = abs(float.fromhex(obs))
        cuts = [cut(len(y), d, q) for d in ds]
        row = [envelope(p, c) for p, c in zip(pairs, cuts, strict=True)]
        for draw in trial["draws"]:
            for i, value in enumerate(row):
                if value != OPEN:
                    # Full replay may stop refining a row after any hit.
                    # Check the pair even if it follows a settled winner.
                    observed = state(draw["K"][i], cuts[i], pairs[i].cap)
                    require(value == observed, "universal flag")
                    score = abs(float.fromhex(draw["scores"][i]))
                    require((value == HIT) == (score >= q), "universal score")
        rows.append(row)
        if HIT not in row:
            live |= sum(1 << i for i, value in enumerate(row) if value == OPEN)
    return rows, live


if __name__ == "__main__":
    print(json.dumps(dict(small=small(), hidden=hidden(), wide=wide()), allow_nan=False))
