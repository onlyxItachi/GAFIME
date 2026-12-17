"""Exhaustive n=9 counterexample with independent rational binary64 rounding."""

import math
from fractions import Fraction as Q
from functools import partial
from itertools import combinations

from replay_pearson_routes import core, rocm


def exponent(value):
    e = value.numerator.bit_length() - value.denominator.bit_length()
    return e - int(value < Q(2) ** e)


def rn(value):
    """Round normal rational values to 53 bits, nearest with ties to even."""
    if value == 0:
        return Q(0)
    e = exponent(abs(value))
    if not -1022 <= e <= 1022:
        raise ArithmeticError("unexpected exponent")
    unit = Q(2) ** (e - 52)
    return round(value / unit) * unit


def root(value):
    """Round sqrt(value) using the exact squared midpoint."""
    unit = Q(2) ** (exponent(value) // 2 - 52)
    scaled = value / (unit * unit)
    floor = math.isqrt(scaled.numerator // scaled.denominator)
    delta = 4 * scaled - (2 * floor + 1) ** 2
    return (floor + int(delta > 0 or (delta == 0 and floor % 2))) * unit


def rational_dot(a, b, mode):
    products = [x * y for x, y in zip(a, b, strict=True)]
    if mode == "core":
        lanes = [rn(v) for v in products[:8]]
        for half in (4, 2, 1):
            lanes = [rn(lanes[i] + lanes[i + half]) for i in range(half)]
        return rn(lanes[0] + rn(products[8]))
    total = Q(0)
    for value in products:
        total = rn(total + (value if mode == "rocm" else rn(value)))
    return total


def verify(mode):
    dot = {"core": core, "rocm": rocm, "split": partial(rocm, fused=False)}[mode]
    x = [rn(Q(i == 0) - rn(Q(1, 9))) for i in range(9)]
    xx = rational_dot(x, x, mode)
    fx = list(map(float, x))
    retained = 0
    for subset in combinations(range(9), 3):
        y = [rn(Q(i in subset) - rn(Q(1, 3))) for i in range(9)]
        yy, xy = rational_dot(y, y, mode), rational_dot(x, y, mode)
        r = abs(rn(xy / root(rn(xx * yy))))
        fy = list(map(float, y))
        score = abs(dot(fx, fy) / math.sqrt(dot(fx, fx) * dot(fy, fy)))
        if r != score:
            raise ArithmeticError((mode, subset, r, score.hex()))
        if subset == (0, 1, 2):
            threshold = r
        retained += r >= threshold
    if retained != {"core": 28, "rocm": 1, "split": 27}[mode]:
        raise ArithmeticError("unexpected retained count")
    return retained


def test_exact_nine_row_rounding():
    for mode in ("core", "rocm", "split"):
        verify(mode)
