"""Independent row-index generator. No GAFIME implementation headers or binary imports."""
from pathlib import Path
import sys

MASK = (1 << 64) - 1
STEP = 0x9E3779B97F4A7C15
SEEDS = (0xBEED239A2865DE74, 0xBEED239A2865DE1B)
DIM = 129
TRIALS = 7


def mix(state):
    value = (state + STEP) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def order(n, legacy, d):
    seed = SEEDS[legacy]
    state = seed ^ ((d * 0xD1B54A32D192ED03) & MASK)
    if legacy:
        state = mix(state ^ ((0xA5A5A5A5 * STEP) & MASK))
    else:
        state ^= 0xA5A5A5A59E3779B9
    rows = list(range(n))
    for hi in range(n - 1, 0, -1):
        j = mix(state) % (hi + 1)
        state = (state + STEP) & MASK
        rows[j], rows[hi] = rows[hi], rows[j]
    if sorted(rows) != list(range(n)):
        raise ValueError("non-bijection")
    return rows


def feature(i, j):
    # 64 plus and 65 minus per column, alternating observed association signs.
    if i >= 126:
        return 1 if i == 126 or i == 127 else -1
    cutoff = 31 + (2 + j) * (-1 if j % 2 else 1) * (1 if i < 63 else -1)
    return 1 if (i * (1, 2, 4, 5, 8, 10, 11, 13)[j] + 17*j) % 63 < cutoff else -1


def target(i):
    return 1 if i < 63 else -1 if i < 126 else 0


def dots(indices):
    return [sum(feature(i, j) * target(y) for i, y in enumerate(indices))
            for j in range(8)]


def validate_design():
    if dots(range(DIM)) != [8,-12,16,-20,24,-28,32,-36]:
        raise ValueError("observation design")
    if any(sum(feature(i,j) for i in range(DIM)) != -1 for j in range(8)):
        raise ValueError("column balance")
    maxima = [[max(map(abs, dots(order(DIM, legacy, d)))) for d in range(TRIALS)]
              for legacy in (False, True)]
    if maxima != [[14,18,14,18,14,26,22], [18,26,30,18,18,22,10]]:
        raise ValueError("expected distinct mix schedules")
    return maxima


def generate():
    validate_design()
    lines = ["#pragma once", "#include <cstdint>", "namespace draws {"]
    lines.append("constexpr uint64_t seed[2] = {" + ",".join(hex(x) + "ULL" for x in SEEDS) + "};")
    for n, count in ((128, 3), (129, TRIALS)):
        lines.append(f"constexpr uint64_t index{n}[2][{n * count}] = {{")
        for legacy in (False, True):
            entries = [i for d in range(count) for i in order(n, legacy, d)]
            lines.append("{" + ",".join(map(str, entries)) + "},")
        lines.append("};")
    return "\n".join([*lines,"}",""])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: draws.py OUTPUT.hpp")
    with Path(sys.argv[1]).open("x") as out:
        out.write(generate())
