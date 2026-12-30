"""Offline binary64 Pearson maxT model. See docs/evidence/v1.1-pearson-inverse-cut.md."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

REFERENCE = Path(__file__).with_name("permutation_pearson_oracle.py")
SHA256 = "646b54f7c1e5a09fb62f33c8207950e04cb5ef2627fec6fa9e389af0953d01a7"

# n, target ones, feature ones. All indices are zero-based.
CASES = {
    "ideal_tie": (
        32,
        set(range(8)),
        [set(range(4)), {0, 1, *range(8, 17), 20, 27, 29}],
    ),
    "false_miss": (32, {0}, [{2, 3, 4, 5, 6, 7, 11}]),
    "false_hit": (64, set(range(6)), [set(range(28)), {6, 7, 8, 9, 10, 22, 27, 28}]),
}


def reference(path=REFERENCE):
    """Bind the exact seed mixer and ideal reference before executing local code."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected permutation_pearson_oracle.py source")
    namespace = {"__name__": "permutation_pearson_oracle"}
    exec(compile(data, str(path), "exec"), namespace)
    return namespace


def inverse_cut(q, d, *, residual=False):
    """First binary64 c >= 0 with RN(c/d) >= q, restricted to finite division."""
    if not (
        type(q) is float
        and type(d) is float
        and 2**-500 <= q <= 1
        and 2**-500 <= d <= 2**500
    ):
        raise ValueError("outside inverse-cut domain")
    exact = Fraction(q) * Fraction(d)
    p = q * d
    if p > exact:  # Emulate a positive round-down multiply.
        p = math.nextafter(p, 0.0)
    if residual:
        if min(q, d) < 2**-450:
            raise ValueError("outside exact residual domain")
        # One FMA on hosts that provide it. Otherwise model the single rounding.
        r = math.fma(q, d, -p) if hasattr(math, "fma") else float(exact - p)
        bound = (q - math.nextafter(q, 0.0)) * 0.5 * d
        hit = r < bound
    else:
        hit = p / d >= q
    return p if hit else math.nextafter(p, math.inf)


def _rows(n):
    if type(n) is not int or not (32 <= n <= 65536 and n & (n - 1) == 0):
        raise ValueError("expected a power of two in [32,65536]")


def denominator(n, kx, ky):
    """The zero sentinel denotes a certified constant axis only."""
    _rows(n)
    if not all(type(k) is int and 0 <= k <= n for k in (kx, ky)):
        raise ValueError("invalid support")
    sx, sy = kx * (n - kx) / n, ky * (n - ky) / n
    return math.sqrt(sx * sy)


def integer_cut(n, d, observed, *, residual=False):
    """Compare |n*h-kx*ky| against this inclusive threshold for binary inputs."""
    _rows(n)
    if (
        type(observed) is not float
        or type(d) is not float
        or not (d == 0 or 0.5 <= d <= n / 4)
    ):
        raise ValueError("expected a binary64 observation and binary-axis denominator")
    q = abs(observed)
    if not math.isfinite(q) or not q:
        return 0
    if q > 1 or d == 0:
        return n * n + 1
    return math.ceil(n * inverse_cut(q, d, residual=residual))


def replay(ref, name, draws=20):
    """Compare every candidate at every threshold before taking the family OR."""
    if type(draws) is not int or not 1 <= draws <= 25:
        raise ValueError("invalid draw count")
    n, y, xs = CASES[name]
    orders = [ref["cuda_order"](n, i) for i in range(draws)]
    ds = [denominator(n, len(x), len(y)) for x in xs]

    def vector(s):
        return [float(i in s) for i in range(n)]

    def numerators(z):
        return [n * len(x & z) - len(x) * len(y) for x in xs]

    def scores(nums):
        return [
            max(-1.0, min(1.0, (a / n) / d)) if d else 0.0
            for a, d in zip(nums, ds, strict=True)
        ]

    def squared(nums):
        vy = len(y) * (n - len(y))
        return [
            Fraction(a * a, len(x) * (n - len(x)) * vy or 1)
            for x, a in zip(xs, nums, strict=True)
        ]

    obs = scores(numerators(y))
    nulls = [numerators({i for i, j in enumerate(order) if j in y}) for order in orders]
    null_scores = [scores(nums) for nums in nulls]
    cuts = [[integer_cut(n, d, score) for d in ds] for score in obs]
    native, rn_product, ties = [], [], []
    for score, row in zip(obs, cuts, strict=True):
        q = abs(score)
        direct, naive, equal = [], [], []
        for nums, values in zip(nulls, null_scores, strict=True):
            hits = [abs(v) >= q for v in values]
            if hits != [abs(a) >= t for a, t in zip(nums, row, strict=True)]:
                raise AssertionError("inverse decision mismatch")
            direct.append(any(hits))
            naive.append(
                any(abs(a) / n >= q * d for a, d in zip(nums, ds, strict=True))
            )
            equal.append(max(map(abs, values)) == q)
        native.append(direct)
        rn_product.append(naive)
        ties.append(sum(equal))

    ideal = ref["ideal_hits"]([vector(x) for x in xs], vector(y), orders)
    thresholds = squared(numerators(y))
    maxima = [max(squared(row)) for row in nulls]
    exact = [[best >= q for best in maxima] for q in thresholds]
    if ideal != list(map(sum, exact)):
        raise AssertionError("exact counts disagree with the integer-moment reference")

    def bits(rows):
        return ["".join(str(int(b)) for b in row) for row in rows]

    counts = {
        "native_and_cut": list(map(sum, native)),
        "ideal": ideal,
        "rn_product": list(map(sum, rn_product)),
    }
    return {
        "order_sha256": hashlib.sha256(b"".join(map(bytes, orders))).hexdigest(),
        "denominator": [d.hex() for d in ds],
        "observed": [v.hex() for v in obs],
        "first_null": [v.hex() for v in null_scores[0]],
        "signed_nulls": [[v.hex() for v in row] for row in null_scores],
        "integer_cuts": cuts,
        "native_ties": ties,
        "ideal_ties": [maxima.count(q) for q in thresholds],
        "native_bits": bits(native),
        "ideal_bits": bits(exact),
        "rn_product_bits": bits(rn_product),
        "hits": counts,
        "p_f64": {
            k: [((v + 1) / (draws + 1)).hex() for v in vs] for k, vs in counts.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    source = reference(parser.parse_args().reference)
    print(json.dumps({name: replay(source, name) for name in CASES}, indent=2))
