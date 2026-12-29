"""Offline reduction-tree model for SW1 mixed static MI96. No CUDA emulation."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import math
import struct


def require(ok, label):
    if not ok:
        raise ValueError(label)


def column_streams(arm, allowed):
    """Each token is the exact cell whose probability and log are multiplied."""
    result = []
    for t in range(256):
        w, lane = divmod(t, 32)
        seq = ()
        if arm == "native":
            seq = tuple(q for q in range(t, 9216, 256) if q % 96 in allowed)
        elif arm == "spread":
            # The two 16-lane groups compute 12 operands each. Padding is unused.
            def from_lane(src):
                s = src >> 4
                x = ((3 * w + 2 * s) & 7) + 8 * (src & 15)
                return 96 * x + 95 * s if x < 96 else None

            gathered = tuple(from_lane(i + (lane >> 4) * 16) for i in range(12))
            require(None not in gathered, "active shuffle source")
            if lane in (0, 31):
                seq = gathered
        else:
            if arm in ("skip", "skip3"):
                active = lane in ((0, 31) if arm == "skip" else (0, 16, 31))
                y, extra = {31: (95, 2), 16: (48, 5)}.get(lane, (0, 0))
            elif arm in ("fold", "fold3", "swap"):
                active = t < (16 if arm == "fold" else 24)
                w = lane & 7
                bands = [(0, 0), (95, 2), (48, 5)]
                if arm == "swap":
                    bands[1:] = reversed(bands[1:])
                y, extra = bands[min(2, lane // 8)]
            else:
                raise ValueError("arm")
            if active:
                first = 96 * ((3 * w + extra) & 7) + y
                seq = tuple(range(first, 9216, 768))
        result.append(seq)
    return result


def warp(values, add):
    require(len(values) == 32, "warp")
    for k in (16, 8, 4, 2, 1):
        values = [add(values[i], values[i + k]) for i in range(k)]
    return values[0]


def block(values, zero, add):
    require(len(values) == 256, "block")
    roots = [warp(values[i : i + 32], add) for i in range(0, 256, 32)]
    return warp(roots + [zero] * 24, add)


def tree(arm, allowed):
    # Retain the ordered multiply-add stream as one leaf, removing only structural zeros.
    streams = column_streams(arm, allowed)
    require(
        sorted(q for s in streams for q in s)
        == [96 * x + y for x in range(96) for y in allowed],
        "coverage",
    )
    return block(streams, (), lambda a, b: ("+", a, b) if a and b else a or b)


def f32(value):
    try:
        return struct.unpack(">f", struct.pack(">f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def place(pairs):
    # Tiny, exactly representable fixtures only. All ordinary prechecks precede the gate.
    valid = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
    h = [0] * 96
    if len(valid) < 2 or any(min(col) == max(col) for col in zip(*valid)):
        return h
    targets = [y for _, y in valid]
    lo, hi = min(targets), max(targets)
    scale = f32(96 / f32(hi - lo))
    for y in targets:
        u = f32(f32(y - lo) * scale)
        h[0 if not u > 0 else 95 if u >= 95 else int(u)] += 1
    return h


def eligible(h, three, rows=None, threads=256, bins=96, profile=2):
    n = sum(h)
    if rows is None:
        rows = n
    return (
        n <= rows <= 2**32 - 1
        and threads == 256
        and bins == 96
        and profile == 2
        and h[0] > 0
        and h[95] > 0
        and h[0] + h[95] + (h[48] if three else 0) == n
    )


def gates():
    checked = 0
    for lo, mid, hi, other in product(range(4), repeat=4):
        for y in range(96):
            h = [0] * 96
            h[0], h[48], h[95] = lo, mid, hi
            h[y] += other
            support = {i for i, v in enumerate(h) if v}
            for three in (False, True):
                want = {0, 95} <= support <= ({0, 48, 95} if three else {0, 95})
                require(eligible(h, three) == want, "support gate")
                checked += 1
    full = [2**32 - 2] + [0] * 94 + [1]
    for three in (False, True):
        require(eligible(full, three), "upper boundary")
        for edit in (
            dict(rows=2**32),
            dict(threads=128),
            dict(bins=64),
            dict(bins=0),
            dict(profile=1),
            dict(profile=3),
        ):
            require(not eligible(full, three, **edit), "fallback")
    fmax = float.fromhex("0x1.fffffep+127")
    denorm = 2.0**-149
    cases = [
        ([(0, -0.0), (1, 0.0), (2, 1.0), (3, 2**-10)], (True, True)),
        ([(0, 0), (1, 1), (2, 0.5)], (False, True)),
        ([(0, 0), (1, 1), (2, 47 / 96)], (False, False)),
        ([(0, 0), (1, 1), (2, 49 / 96)], (False, False)),
        ([(0, 0), (1, 1), (math.inf, 0.5)], (True, True)),
        ([(0, 0), (1, 0), (math.nan, 1)], (False, False)),
        ([(0, -fmax), (1, fmax)], (False, False)),
        ([(0, 0), (1, denorm)], (True, True)),
        ([(0, math.inf), (1, 0)], (False, False)),
    ]
    for pairs, flags in cases:
        h = place([(f32(x), f32(y)) for x, y in pairs])
        require(
            tuple(eligible(h, t, len(pairs)) for t in (False, True)) == flags,
            "paired-row gate",
        )
    return checked


def ln(value):
    # Same rounded binary64 operands for both alternatives, no host libm dependency.
    with localcontext() as ctx:
        ctx.prec = 100
        return float(Decimal(value).ln())


def witness(cells, arm, fused=True):
    total = sum(cells.values())
    xs = {x: sum(v for (r, _), v in cells.items() if x == r) for x, _ in cells}
    ys = {y: sum(v for (_, s), v in cells.items() if y == s) for _, y in cells}
    lanes = []
    for seq in column_streams(arm, sorted(ys)):
        v = 0.0
        for q in seq:
            x, y = divmod(q, 96)
            h = cells.get((x, y), 0)
            if h:
                p = h / total
                t = ln(p / ((xs[x] / total) * (ys[y] / total)))
                v = (
                    float(Fraction(p) * Fraction(t) + Fraction(v))
                    if fused
                    else v + p * t
                )
        lanes.append(v)
    mi = block(lanes, 0.0, lambda a, b: a + b)
    correction = (len(xs) - 1) * (len(ys) - 1) / (2 * total)
    return max(0.0, mi - correction) / ln(min(len(xs), len(ys)))


def check():
    for cols, arms in (
        ((0, 95), ("skip", "fold", "spread")),
        ((0, 48, 95), ("skip3", "fold3")),
    ):
        base = tree("native", cols)
        for arm in arms:
            require(base == tree(arm, cols), arm + " order")
    require(
        tree("native", (0, 48, 95)) != tree("swap", (0, 48, 95)), "swap sensitivity"
    )
    # The coordinates can be realized with raw X=x, replacing 95 by 96,
    # and raw Y in {0, 0.5, 1}. Each altered schedule changes a normalized score.
    triple = {(0, 0): 49460, (2, 95): 21904, (5, 48): 7101, (95, 95): 9993}
    binary = {(0, 0): 8681, (8, 0): 76675, (95, 95): 33742}
    a = witness(triple, "native")
    b = witness(binary, "native")
    require(a == witness(triple, "fold3") == witness(triple, "skip3"), "triple")
    require(b == witness(binary, "fold") == witness(binary, "spread"), "binary")
    swap = witness(triple, "swap")
    early = witness(binary, "spread", False)
    require(
        [x.hex() for x in (a, swap, b, early)]
        == [
            "0x1.a140d985bc2dcp-1",
            "0x1.a140d985bc2ddp-1",
            "0x1.b84697c92cf3ap-1",
            "0x1.b84697c92cf39p-1",
        ],
        "one-ULP controls",
    )
    # A changed tie would alter an inclusive threshold in these synthetic controls.
    for observed, altered in ((b, early), (swap, a)):
        counts = [
            sum(x >= observed for x in (0.0, score)) for score in (observed, altered)
        ]
        require(counts == [1, 0], "tie witnesses")
    return gates()


if __name__ == "__main__":
    print("PASS", check(), "support checks, five schedule trees, two one-ULP witnesses")
