"""Offline integer oracle for the isolated center106 CSV, Python 3.11+.

Replay the original stock words and compare decisions two ways. Ranking
and the one-draw example here are inferences, not device selection calls.
Only the kit's input generator and descriptor order are shared. The oracle
never uses device moments, binary64 estimates or path flags as inputs.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, groupby
import json
import lzma
from math import isqrt
from operator import mul
from pathlib import Path
import re
import runpy
import sys


ONE = 1 << 96
PROFILES = ("fp32", "mixed", "fp64")
PRIOR = {
    "full": "92d9c398717f905a80043280ae24ca187b0d5693771bea6cd5df505f5cb1e6d3",
    "smoke": "a8e849df8ada8a4004ab2410cbb2cec66b8ab4b0fb5be7acab8eacca30ea0c49",
}
COLUMNS = "kind profile n target index xid A B C native scaled naive w cast cert forced path".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rounded_root(num, den, p):
    """Nearest p-bit sqrt(num/den), in exact multiples of 2^-96.

    All binary64 quotients considered here are zero or at least 2^-36
    because the norms are below 2^35 and the n scaling cancels. Binary32
    raw witness quotients are zero or above 2^-48. Check that the grid
    leaves enough significant bits for both bracketing endpoints.
    Compute a floor on the grid, discard bits to find its lower neighbor,
    then compare the true squared ratio with the squared endpoint midpoint.
    Do not round the floor. The original ratio decides even arbitrarily
    close to a midpoint.
    """
    if not num:
        return 0
    full = num << 192
    truncated = isqrt(full // den)
    shift = truncated.bit_length() - p
    require(shift >= 0, "insufficient fixed-point resolution")
    floor = truncated >> shift
    delta = (full << 2) - den * (((2 * floor + 1) << shift) ** 2)
    return (floor + int(delta > 0 or (not delta and floor & 1))) << shift


def word(units, p):
    if not units:
        return 0
    units_abs = abs(units)
    k = units_abs.bit_length() - p
    require(k >= 0 and units_abs == (units_abs >> k) << k, "nonrepresentable endpoint")
    bias, sign = (127, 31) if p == 24 else (1023, 63)
    exponent = units_abs.bit_length() - 1 - 96
    return ((units < 0) << sign) | (((exponent + bias - 1) << (p - 1)) + (units_abs >> k))


def rn(x, p=24):
    """Nearest p-bit integer result, ties to even."""
    step = 1 << max(0, abs(x).bit_length() - p)
    q, r = divmod(x, step)
    return step * (q + int(2 * r > step or (2 * r == step and q & 1)))


def finalize(a, b, c, p, clip=True):
    if not a or not b:
        return 0
    require(min(a, b) > 0, "negative variance")
    denom = rounded_root(rn(a * b, p), 1, p)
    mag = rounded_root((c * ONE) ** 2, denom ** 2, p)
    if clip:
        mag = min(mag, ONE)
    return -mag if c < 0 else mag


def native32(x, y):
    # For the new witnesses only. Reconstruct raw quarter-unit moments
    # with 256 lane-local fused products and the observed n*sum contraction.
    n = len(x)

    def moment(a, b):
        lane = [0] * 256
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            lane[i % 256] = rn(lane[i % 256] + (u + n - 1) * (v + n - 1))
        while len(lane) > 1:
            h = len(lane) // 2
            lane = [rn(s + t) for s, t in zip(lane[:h], lane[h:])]
        return rn(n * lane[0] - rn((n * (n - 1)) ** 2))

    if not any(x) or not any(y):
        return 0
    return word(finalize(moment(x, x), moment(y, y), moment(x, y), 24), 24)


def controls(a, b, c, n):
    scaled = word(finalize(n * a, n * b, n * c, 53), 53)
    naive = word(finalize(rn(a), rn(b), rn(c), 24), 24)
    wide = finalize(a, b, c, 53, clip=False)
    w = word(wide, 53)
    cast = rounded_root(wide * wide, ONE * ONE, 24)
    exact = rounded_root(c * c, a * b or 1, 24)
    path = 0 if not c else 1
    if c and abs((w % (1 << 29)) - (1 << 28)) <= 8:
        path = 2 if a == b else 3
    require(path >= 2 or cast == exact, "missed double rounding")
    return scaled, naive, w, word(-cast if c < 0 else cast, 24), word(-exact if c < 0 else exact, 24), path


def centered(values):
    """Doubled midranks centered at n-1. Check against the tie loss identity."""
    n = len(values)
    offset, energy, lookup = 0, n ** 3 - n, {}
    for key, group in groupby(sorted(values)):
        count = sum(1 for _ in group)
        lookup[key] = 2 * offset + count - n
        offset += count
        energy -= count ** 3 - count
    d = [lookup[x] for x in values]
    require(sum(d) == 0 and 3 * sum(map(mul, d, d)) == energy, "rank norm")
    return d


def recorded(kit, mode):
    v = kit / "verify.py"
    require(sha256(v.read_bytes()).hexdigest() ==
            "6ac810bb87d643d6154b6a95c03901ebdd9f5c02a11a479c43bcd2ad11fc70a0", "input generator")
    inputs = runpy.run_path(str(v))
    data = (kit.parents[3] / "docs/evidence/v1.1-cuda-spearman" / (mode + ".csv.xz")).read_bytes()
    require(sha256(data).hexdigest() == PRIOR[mode], "original score archive")
    rows = csv.reader(lzma.decompress(data).decode("ascii").splitlines(), strict=True)
    require(next(rows)[:3] == ["spearman104", "1", mode], "prior header")
    sizes, targets = inputs["MODES"][mode]
    for n in sizes:
        tables = {f: [centered(inputs["values"](n, j, f)) for j in range(15)] for f in (True, False)}
        for target in targets:
            for profile in PROFILES:
                require(next(rows)[:4] == ["case", profile, str(n), str(target)], "prior case")
                direct = next(rows)[2:]
                for _ in range(5):
                    require(next(rows)[2:] == direct, "prior score arms")
                x = tables[profile != "fp64"]
                yield "kit", profile, target, inputs["ORDER"], x, x[target], [int(w, 16) for w in direct]
    require(next(rows) == ["PASS"] and next(rows, None) is None, "prior footer")


def witnesses():
    def blocks(sizes):
        ties = [j for j, t in enumerate(sizes) for _ in range(t)]
        return ties + list(range(len(sizes), len(sizes) + 4096 - len(ties)))

    def swap(x, *pairs):
        y = x.copy()
        for i, j in pairs:
            y[i], y[j] = y[j], y[i]
        return y

    def binary(ones, overlap):
        return [int(i < overlap or 990 <= i < 990 + ones - overlap) for i in range(1980)]

    yield "binary", binary(990, 680), binary(396, 346), binary(990, 990)
    for name, head in (("p", [1, 24, 1797, 126, 22, 10, 5, 4]), ("m", [1, 44, 917, 82, 25, 11, 5, 4])):
        for i, tail in enumerate(([3], [2, 2, 2], [2, 2])):
            x = blocks(head + tail)
            y = swap(x, (0, 1))
            yield name + str(i), x, y, y
    head = [955, 112, 28, 11, 5, 2, 2, 2]
    y = swap(blocks(head + [2, 2]), (1121, 1143), (1144, 1148), (1149, 1151))
    first = blocks(head + [3, 1])
    second = swap(first, (1149, 1150))
    second[1152:1155] = [second[1152]] * 3
    yield "unequal", first, second, y
    y = list(range(1024))
    yield "adjacent", swap(y, (0, 1)), y, y
    y = [i % 2 for i in range(128)]
    yield "ortho", [(i // 2) % 2 for i in range(128)], y, y
    # Boundary of the eight-ulp band, approached from both sides.
    for i, pairs in enumerate((92, 131, 757, 796)):
        x = blocks([1, 24, 1797, 126, 20, 10, 5, 4] + [2] * pairs)
        y = swap(x, (0, 1))
        yield "edge" + str(i), x, y, y
    # Permute six base-four digits independently. Introducing two ties
    # leaves |C| = 1 with the largest shift in the squared comparison.
    x = list(range(4096))
    y = [sum(4 ** k * (2, 0, 3, 1)[i // 4 ** k % 4] for k in range(6)) for i in x]
    x[1], y[3] = x[0], y[1]
    yield "deep", x, x[:4] + [4] * 4 + x[8:], y


def frames(kit, mode):
    if mode in PRIOR:
        yield from recorded(kit, mode)
    for kind, first, second, target in witnesses():
        x = [centered(col) for col in (first, second)]
        x += [[-v for v in col] for col in x]
        y = centered(target)
        for profile in PROFILES:
            stock = [native32(col, y) for col in x] if profile == "fp32" else None
            yield kind, profile, 0, range(4), x, y, stock


def compare(stats, label, exact, scores):
    # Compare all pairs. Stable descending order keeps the first slot on ties.
    rows = range(len(exact))
    observed = stats.setdefault(label, Counter(split=0, merged=0, reversed=0))
    for i, j in combinations(rows, 2):
        a = (exact[i] > exact[j]) - (exact[i] < exact[j])
        b = (scores[i] > scores[j]) - (scores[i] < scores[j])
        observed["pairs"] += 1
        observed["exact_ties"] += a == 0
        if a != b:
            observed["split" if not a else "merged" if not b else "reversed"] += 1
    ref = sorted(rows, key=exact.__getitem__, reverse=True)
    got = sorted(rows, key=scores.__getitem__, reverse=True)
    observed["changed_order"] += got != ref
    observed["changed_winner"] += got[0] != ref[0]


def signed(bits, width):
    # Signed-magnitude words in a single IEEE format compare by magnitude.
    sign = 1 << (width - 1)
    return -(bits - sign) if bits & sign else bits


def frame(rows, stats, kind, profile, target, order, columns, y, stock):
    n, b = len(y), sum(map(mul, y, y))
    exact, scores = [], {"native": [], "naive": [], "cast": [], "cert": []}
    counts = stats.setdefault("counts", Counter())
    for index, xid in enumerate(order):
        x = columns[xid]
        a, c = sum(map(mul, x, x)), sum(map(mul, x, y))
        require(c * c <= a * b and max(a, b) <= (n ** 3 - n) // 3, "moment bounds")
        scaled, naive, w, cast, cert, path = controls(a, b, c, n)
        if kind.startswith("edge") and index % 2 == 0:
            delta = (w & ((1 << 63) - 1)) - 0x3feffffff0000000
            require(delta == (9, 8, -8, -9)[int(kind[-1])], "band edge")
        if kind == "unequal":
            require((w & ((1 << 63) - 1)) == 0x3fefffffd0000000 and path == 3, "double midpoint")
            require((cert & 0x7fffffff) == 0x3f7fffff - index % 2, "unequal norm rounding")
        if kind == "deep":
            require(c == (-1 if index < 2 else 1) and a == b - 20 * (index % 2)
                    and (w >> 52) % 2048 == 1023 - 35, "maximal shift")
        single = profile == "fp32"
        native = stock[index] if stock else scaled
        require(single or scaled == native, "scaled control changed a stock word")
        expected = [kind, profile, n, target, index, xid, a, b, c,
                    f"{native:08x}" if single else f"{native:016x}", f"{scaled:016x}",
                    f"{naive:08x}", f"{w:016x}", f"{cast:08x}", f"{cert:08x}", f"{cert:08x}", path]
        row = next(rows, [])
        require(len(row) == len(expected), (expected[:6], "column count", len(row)))
        for field, actual, ref in zip(COLUMNS, row, expected, strict=True):
            require(actual == str(ref), (expected[:6], field, "got", actual, "expected", ref))

        exact.append(Fraction(c * abs(c), a * b or 1))
        scores["native"].append(signed(native, 32 if single else 64))
        for name, bits in (("naive", naive), ("cast", cast), ("cert", cert)):
            scores[name].append(signed(bits, 32))
        counts["scores"] += 1
        counts[("zero", "fast", "linear", "squared")[path]] += 1
        counts["native_sign_flips"] += scores["native"][-1] * c < 0
        counts["native_zero_to_nonzero"] += c == 0 and bool(scores["native"][-1])
        counts["native_nonzero_to_zero"] += c != 0 and not scores["native"][-1]
        counts["native_not_nearest"] += native != (cert if single else word(
            (-1 if c < 0 else 1) * rounded_root(c * c, a * b or 1, 53), 53))
        counts["naive_not_nearest"] += naive != cert
        counts["cast_not_nearest"] += cast != cert
        counts["scaled_differs_from_w"] += scaled != w
    for name, values in scores.items():
        compare(stats, name + "_signed", exact, values)
        compare(stats, name + "_absolute", list(map(abs, exact)), list(map(abs, values)))
    if kind == "adjacent":
        require(exact[0] < exact[1] == 1 and scores["cert"][:2] == [0x3f800000] * 2, "adjacent tie")
        # A perfect observed feature and a single adjacent-swap null draw.
        # Compare the squared magnitudes, or the displayed magnitudes.
        def inclusive(pair):
            return str(Fraction(1 + (abs(pair[0]) >= abs(pair[1])), 2))

        stats["one_draw_inferred_p"] = {k: inclusive(v) for k, v in (("exact", exact), *scores.items())}


def check(rows, kit, mode):
    header = next(rows, [])
    require(len(header) == 6 and header[:3] == ["center106", "1", mode]
            and re.fullmatch(r"sm[1-9][0-9]{1,2}", header[3])
            and all(re.fullmatch(r"[1-9][0-9]{3,5}", k) for k in header[4:]), "header")
    report = {"header": header, "witness": {}}
    if mode in PRIOR:
        report.update(kit={}, original_sha256=PRIOR[mode])
    for kind, profile, target, order, x, y, stock in frames(kit, mode):
        group = report["kit" if kind == "kit" else "witness"]
        frame(rows, group.setdefault(profile, {}), kind, profile, target, order, x, y, stock)
    require(next(rows, []) == ["PASS"] and next(rows, None) is None, "terminal PASS or trailing data")
    for group in ("kit", "witness"):
        for stats in report.get(group, {}).values():
            expected = 60 if group == "witness" else 2352 if mode == "full" else 64
            require(stats["counts"]["scores"] == expected, "score coverage")
            for label in ("cert_signed", "cert_absolute"):
                require(not (stats[label]["split"] or stats[label]["reversed"]), "non-monotone rounding")
    return report


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("path", type=Path)
    args.add_argument("--mode", choices=("full", "smoke", "witness"), default="full")
    args.add_argument("--kit", type=Path, default=Path(__file__).resolve().parent)
    opt = args.parse_args()
    try:
        opener = lzma.open if opt.path.suffix == ".xz" else open
        with opener(opt.path, "rt", encoding="ascii", newline="") as stream:
            result = check(csv.reader(stream, strict=True), opt.kit.resolve(), opt.mode)
        print(json.dumps(result, sort_keys=True))
    except (OSError, EOFError, lzma.LZMAError, ValueError, csv.Error) as exc:
        sys.exit(f"FAIL: {exc}")
