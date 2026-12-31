"""Independent, offline oracle for spearman104 v1. Run python3 -IBS verify.py FILE.csv[.xz].

Validate raw words, fingerprints and the arithmetic of the probe. Separately
report deviations from exact Spearman, including decisions. No tolerance.
The CSV carries host fingerprints, not device rank arrays or binary provenance.
"""
import csv
import itertools
import json
import lzma
import math
import re
import struct
import sys
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from operator import mul


ORDER = (7, 3, 10, 1, 0, 5, 2, 6, 9, 8, 4, 11, 12, 13, 14, 7)
SIZES = (128, 129, 131, 255, 256, 257, 511, 512, 513, 997, 1023,
         1024, 1025, 1537, 2047, 2048, 2049, 3073, 4093, 4095, 4096)
MODES = {"full": (SIZES, (0, 2, 4, 7, 8, 12, 13)),
         "smoke": ((131, 513, 1025, 2049), (12,)),
         "panel": ((128, 256, 512, 1024, 2048, 4096), (8,))}
ARMS = ("direct", "cached", "scan", "radix", "scanAudit", "radixAudit")
PROFILES = ("fp32", "mixed", "fp64")
MASK = (1 << 64) - 1


def mix(z):
    z = (z + 0x9e3779b97f4a7c15) & MASK
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
    return z ^ (z >> 31)


def word(x, single):
    return int.from_bytes(struct.pack(">f" if single else ">d", x), "big")


def real(bits, single):
    return struct.unpack(">f" if single else ">d", bits.to_bytes(4 if single else 8, "big"))[0]


def values(n, col, single):
    max_word = 0x7f7fffff if single else 0x7fefffffffffffff
    mask = max_word | (1 << (31 if single else 63))
    tiny, large = real(1, single), real(max_word, single)
    extremes = (-large, -tiny, -0., 0., tiny, large, 1., -1.)
    one = word(1., single)

    def value(i):
        if col in (6, 7, 8, 13):
            r = mix(n * 65537 + (col << 32) + i)
        match col:
            case 0: return -0. if i % 2 else 0.
            case 1: return real(word(.1, single), single)
            case 2: return i
            case 3: return n - i - 1
            case 4: return int(i != 0)
            case 5: return int(i == n - 1)
            case 6: return r % 7 - 3
            case 7: return r % 65537 - 32768
            case 8: return extremes[r % 8]
            case 9: return real(word(1 + (i % 3 - 1) * 2.**-29, single), single)
            case 10: return -tiny if i < n // 2 else tiny
            case 11: return -large if i % 2 else 0.
            case 12: return int(i >= 2) if n == 131 else (i // 31) % 11 - 4
            case 13: return real(r & mask, single)
            case 14: return real(one + i, single)
            case _: raise ValueError("invalid column")

    return list(map(value, range(n)))


def ranks(n, col, single):
    data = values(n, col, single)
    counts = Counter(data)  # numeric equality combines both zero signs
    before, mid = 0, {}
    for v in sorted(counts):
        mid[v] = 2 * before + counts[v] - 1
        before += counts[v]
    return [mid[v] for v in data]


def fingerprint(r):
    h = 14695981039346656037
    for x in r:
        h = ((h ^ x) * 1099511628211) & MASK
    return f"{h:016x}"


def rn(x, p=24):
    """Round an integer to p significant bits, ties to even. Negative x is allowed."""
    k = abs(x).bit_length() - p
    if k <= 0:
        return x
    return ((x + (1 << (k - 1)) - 1 + ((x >> k) & 1)) >> k) << k


def root(a, b, p):
    """Correctly rounded sqrt(a / b) for this probe's normal range, or zero."""
    if a == 0:
        return 0.
    e = (a.bit_length() - b.bit_length()) // 2
    if a << max(-2 * e, 0) < b << max(2 * e, 0):
        e -= 1
    shift = p - 1 - e
    a <<= max(0, 2 * shift)
    b <<= max(0, -2 * shift)
    q = math.isqrt(a // b)
    d = 4 * a - b * (2 * q + 1)**2
    return math.ldexp(q + (d > 0 or (d == 0 and q % 2)), -shift)


def finalize(c, xx, yy, p):
    # All three arguments are in quarter units, which cancel exactly.
    if not xx or not yy:
        return 0.
    if xx < 0 or yy < 0:
        return math.nan
    a, b = root(rn(xx * yy, p), 1, p).as_integer_ratio()
    return math.copysign(min(1., root((c * b)**2, a * a, p)), c)


def moments(x, y):
    """Integer model of binary32 local dot products and 256-lane tree.

    Marginals in doubled units always equal n(n-1) < 2^24. Test both local
    MACs and all three choices for contraction of n*sum_xy - sum_x*sum_y.
    """
    n = len(x)
    separate, fused = [0] * 256, [0] * 256
    for i, v in enumerate(map(mul, x, y)):
        t = i % 256
        separate[t] = rn(separate[t] + rn(v))
        fused[t] = rn(fused[t] + v)
    out = {}
    for mode, lane in (("mul_add", separate), ("fma", fused)):
        for step in (128, 64, 32, 16, 8, 4, 2, 1):
            for i in range(step):
                lane[i] = rn(lane[i] + lane[i + step])
        a, b = n * lane[0], (n * (n - 1))**2
        out[mode + "/separate"] = rn(rn(a) - rn(b))
        out[mode + "/fuse_n"] = rn(a - rn(b))
        out[mode + "/fuse_marginals"] = rn(rn(a) - b)
    return out


class Inputs:
    def __init__(self, n, single):
        self.n = n
        self.r = [ranks(n, j, single) for j in range(15)]
        self.xr = fingerprint(itertools.chain.from_iterable(self.r[j] for j in ORDER))
        self.yr = [fingerprint(v) for v in self.r]
        self.center = [[a - (n - 1) for a in v] for v in self.r]
        self.norm = [sum(map(mul, v, v)) for v in self.center]
        self.cache = {}

    def raw32(self, i, j):
        key = min(i, j), max(i, j)
        if key not in self.cache:
            self.cache[key] = moments(self.r[i], self.r[j])
        return self.cache[key]

    def replay(self, x, y, c, single):
        n = self.n
        if not single:
            # Before variance multiplication all raw products and sums
            # are exact: even n²(2n-2)² < 2^50 quarter units. In these
            # units each uncentered difference equals n * centered dot.
            z = finalize(n * c, n * self.norm[x], n * self.norm[y], 53)
            return {"binary64": word(z, False)}
        xx, yy, xy = self.raw32(x, x), self.raw32(y, y), self.raw32(x, y)
        return {m: word(finalize(xy[m], xx[m], yy[m], 24), True) for m in xy}


def decisions(stats, key, exact, scores, n, y):
    # Exact order is preserved by sign(rho) * rho². Absolute order uses rho².
    # Tied candidates prefer the earlier descriptor slot, as in candidate_better.
    d = stats[key]
    rows = range(len(scores))
    for i, j in itertools.combinations(rows, 2):
        a = (exact[i] > exact[j]) - (exact[i] < exact[j])
        b = (scores[i] > scores[j]) - (scores[i] < scores[j])
        d["pairs"] += 1
        d["exact_ties"] += a == 0
        d["observed_ties"] += b == 0
        if a != b:
            kind = "split" if not a else "merged" if not b else "reversed"
            d[kind] += 1
            stats["first"].setdefault(key + "_" + kind,
                dict(n=n, y=y, slots=[i, j], scores=[scores[i], scores[j]], expected_cmp=a))
    expected = sorted(rows, key=exact.__getitem__, reverse=True)
    observed = sorted(rows, key=scores.__getitem__, reverse=True)
    d["changed_order"] += expected != observed
    d["changed_winner"] += expected[0] != observed[0]
    if expected[0] != observed[0]:
        stats["first"].setdefault(key + "_winner",
            dict(n=n, y=y, expected=expected[0], observed=observed[0]))


def analyze(stats, inputs, y, profile, words):
    n, single = inputs.n, profile == "fp32"
    exact, scores = [], [real(w, single) for w in words]
    stats["cases"] += 1
    for slot, (x, z, bits) in enumerate(zip(ORDER, scores, words, strict=True)):
        c = sum(map(mul, inputs.center[x], inputs.center[y]))
        v = inputs.norm[x] * inputs.norm[y]
        point = dict(n=n, y=y, slot=slot, x=x, score=z)
        if not -1 <= z <= 1 or (not v and bits):
            raise ValueError(f"{profile} expected finite [-1,1] and +0 for constants: {point} {bits:016x}")
        if v:
            models = inputs.replay(x, y, c, single)
            stats["model_mismatches"].update({k: int(w != bits) for k, w in models.items()})
            if bits not in models.values():
                stats["unexplained"] += 1
                stats["first"].setdefault("unexplained", dict(**point, bits=f"{bits:016x}",
                    models={k: f"{w:016x}" for k, w in models.items()}))
        else:
            stats["constant_axes"] += 1
        exact.append(Fraction(c * abs(c), v or 1))
        nearest = math.copysign(root(c * c, v or 1, 24 if single else 53), c)
        ref = Decimal(c) / Decimal(v or 1).sqrt()
        err = abs(Decimal(z) - ref)
        stats["scores"] += 1
        stats["not_nearest"] += bits != word(nearest, single)
        for flag, event in (("zero_lost", not c and z != 0),
                            ("false_zero", c != 0 and z == 0), ("sign_flip", z * c < 0),
                            ("unit_lost", v != 0 and v == c * c and abs(z) != 1),
                            ("false_unit", v != c * c and abs(z) == 1)):
            if event:
                stats["events"][flag] += 1
                stats["first"].setdefault(flag, dict(**point, reference=str(ref)))
        if err > stats["max_error"]:
            stats["max_error"] = err
            stats["worst"] = dict(**point, reference=str(ref), nearest=nearest, dot=c, norm_product=v)
    decisions(stats, "signed", exact, scores, n, y)
    decisions(stats, "absolute", list(map(abs, exact)), list(map(abs, scores)), n, y)


def verify(rows):
    header = next(rows, [])
    if (len(header) != 11 or header[:2] != ["spearman104", "1"] or header[2] not in MODES
            or not header[3].strip() or header[7:9] != ["32", "256"]
            or not all(k.isdecimal() for k in header[4:])
            or not all(int(header[i]) for i in (4, 6, 9, 10))):
        raise ValueError("invalid spearman104 v1 score header")
    sizes, targets = MODES[header[2]]
    report = {p: dict(cases=0, scores=0, constant_axes=0, max_error=Decimal(0), not_nearest=0,
                      first={}, unexplained=0, model_mismatches=Counter(), events=Counter(),
                      signed=Counter(split=0, merged=0, reversed=0),
                      absolute=Counter(split=0, merged=0, reversed=0)) for p in PROFILES}
    for n in sizes:
        f32, f64 = Inputs(n, True), Inputs(n, False)
        for y, profile in itertools.product(targets, PROFILES):
            data = f64 if profile == "fp64" else f32
            case = ["case", profile, str(n), str(y), data.xr, data.yr[y]]
            actual = next(rows, [])
            if actual != case:
                raise ValueError(f"case or rank fingerprint: expected {case}, read {actual}")
            for arm in ARMS:
                row = next(rows, [])
                if (len(row) != 18 or row[:2] != ["scores", arm]
                        or not all(re.fullmatch("[0-9a-f]{16}", s) for s in row[2:])):
                    raise ValueError(f"{case} malformed or missing scores for {arm}")
                values = [int(s, 16) for s in row[2:]]
                if profile == "fp32" and max(values) >> 32:
                    raise ValueError(f"{case} {arm} not zero extended")
                if arm == "direct":
                    direct = values
                if values != direct or values[0] != values[-1]:
                    raise ValueError(f"{case} {arm} changed score words or duplicate descriptor")
            analyze(report[profile], data, y, profile, direct)
    if next(rows, []) != ["PASS"] or next(rows, None) is not None:
        raise ValueError("missing terminal PASS or trailing rows")
    for s in report.values():
        s["max_error"] = str(s["max_error"])
        s["consistent_models"] = [k for k, misses in s["model_mismatches"].items() if not misses]
    return dict(header=header, profiles=report, score_words=6 * sum(s["scores"] for s in report.values()),
                checks_ok=all(s["consistent_models"] for s in report.values()))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -IBS verify.py FILE.csv[.xz]")
    try:
        path = sys.argv[1]
        opener = lzma.open if path.endswith(".xz") else open
        with opener(path, "rt", encoding="ascii", newline="") as f, localcontext() as ctx:
            ctx.prec = 70
            result = verify(csv.reader(f, strict=True))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        sys.exit(0 if result["checks_ok"] else 1)
    except (OSError, EOFError, lzma.LZMAError, ValueError, csv.Error) as exc:
        sys.exit(f"FAIL: {exc}")
