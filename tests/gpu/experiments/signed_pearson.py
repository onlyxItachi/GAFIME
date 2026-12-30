"""Offline signed-integer filter for the unscaled CUDA ABI 1.1 FP64 unary null.

See signed-pearson.md for the numerical hypotheses. Inputs are trusted in-memory
fixtures, not executable descriptors or requests to the installed backend.
"""

import math
from fractions import Fraction as Q
from typing import NamedTuple

from replay_pearson_routes import fma, tree_dot

MAX_N = 1 << 18
M = 128
PARTIAL = 1 << 16
TINY = 2.0**-500


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _vector(items, low, high, name):
    _require(type(items) in (list, tuple) and low <= len(items) <= high, name)
    return tuple(items)


class _Axis(NamedTuple):
    values: tuple
    total: int
    centered: tuple
    squares: float
    dyadic: tuple[int, int] | None


def _axis(values, n, dot):
    values = _vector(values, n, n, "axis length")
    _require(
        all(type(v) is float and -128 <= v <= 127 and v.is_integer() for v in values),
        "exact signed INT8 values in FP64 storage required",
    )
    codes = tuple(map(int, values))
    total = sum(codes)  # Exact even in every native FP64 lane and partial.
    mean = total / n
    centered = tuple(v - mean for v in values)
    squares = dot(centered, centered)
    _require((squares == 0) == (min(codes) == max(codes)), "constant sentinel")
    return _Axis(codes, total, centered, squares, _dyadic_axis(codes, total))


def _dyadic_axis(codes, total):
    """Return (shift, weight) with normalized sum of squares 2**shift * weight."""
    n = len(codes)
    factor = math.gcd(total, n)
    scale = n // factor
    if scale & (scale - 1):
        return None
    # The reduced mean is p / scale. Bound the centered squares without
    # first forming n copies of the scaled centered integer.
    p = total // factor
    weight = scale * sum(q * q for q in codes) - p * total
    _require(0 <= weight <= 2**50, "scaled variance")
    return scale.bit_length() - 1, weight


def _dot_bound(x, y):
    # Store the squared mass bound factored. Expanding it can exceed u128.
    if x is None or y is None:
        return None
    sx, wx = x
    sy, wy = y
    return (sx + sy, wx * wy) if wx and wy else None


def _exact_dot(bound):
    return bound is not None and bound[1] <= 1 << (106 - bound[0])


def _exact_draw(bound, k, n):
    if bound is None:
        return False
    shift, product = bound
    # k is the absolute centered numerator. Widen before shifting.
    j, remainder = divmod(k << shift, n)
    if remainder or j > 1 << 53:
        return False
    # Each sign's mass is at most (sqrt(product << shift) + j) / 2.
    return product <= ((1 << 54) - j) ** 2 >> shift


def _refine(rows, thresholds, eligible, bounds, k, n, ds):
    """Resolve ambiguous dyadic dots before forming the native replay union."""
    values = {}
    checked = {}
    refined = []
    for row, q in zip(rows, thresholds, strict=True):
        if "1" in row or "?" not in row:
            refined.append(row)
            continue
        result = list(row)
        for i, flag in enumerate(row):
            if flag != "?":
                continue
            if i not in checked:
                checked[i] = eligible[i] or _exact_draw(bounds[i], k[i], n)
            if checked[i]:
                if i not in values:
                    # K/n equals the governing absolute dot exactly in this
                    # domain. Use *its* rounded D, not the ideal statistic.
                    values[i] = (k[i] / n) / ds[i]
                result[i] = str(int(min(values[i], 1.0) >= q))
                if result[i] == "1":
                    break
        refined.append("".join(result))
    return refined, values


def _raw_dot(x, y):
    # Simulate exact i32 tiles and an i64 merge without relying on cancellation.
    total = 0
    for start in range(0, len(x), PARTIAL):
        part = sum(x[i] * y[i] for i in range(start, min(start + PARTIAL, len(x))))
        _require(abs(part) <= 1 << 30, "partial overflow")
        total += part
    return total


def _cut(n, denominator, q):
    # A finite constant has a validated zero denominator and a +0 result.
    if q <= 0:
        return True
    if q > 1 or denominator == 0:
        return False
    if q < TINY:
        return None  # Outside the proof, send to the original reduction.
    t = (q * denominator) * n
    b = math.ceil(t)
    guard = (n + 127) // 128
    return b - guard, b + guard, t


def _classify(k, cut):
    if type(cut) is tuple:
        lo, hi, _ = cut
        return "1" if k >= hi else "0" if k < lo else "?"
    return "?" if cut is None else str(int(cut))


def _resolve(rows, thresholds, replay):
    # Each string contains *all* competitors for one reported threshold.
    missing = {
        i for row in rows if "1" not in row for i, flag in enumerate(row) if flag == "?"
    }
    scores = {i: abs(replay(i)) for i in sorted(missing)}
    hits = [
        "1" in row or any(scores[i] >= q for i, flag in enumerate(row) if flag == "?")
        for row, q in zip(rows, thresholds, strict=True)
    ]
    return hits, list(scores)


def error_bound(n, threads):
    """Rational audit budget, scaled to integer K units before clamping."""
    _require(type(n) is int and 3 <= n <= MAX_N, "row count")
    _require(type(threads) is int and threads in (128, 256), "geometry")
    depth = (n + threads - 1) // threads + threads.bit_length()
    u = Q(1, 2**53)
    gamma = depth * u / (1 - depth * u)
    centering = 12 * u
    covariance = 4 * gamma
    division = 4 * (1 + gamma) * u
    threshold = 8 * ((1 + u) ** 2 - 1)
    return (centering + covariance + division + threshold) * (M * n) ** 2


def replay(
    columns,
    target,
    orders,
    *,
    reports=None,
    threads=256,
    fused=True,
    audit=True,
    refine=True,
):
    """Model a complete fixed family. Reports are (descriptor ID, FP64 or None).

    None uses that descriptor's modeled original observation. Duplicate IDs
    retain their own supplied values. Orders must be full bijections. Repeated
    draws count separately. Audit additionally scores *every* null cell.
    refine=False disables the exact dyadic shortcut for ablation.
    """
    columns = _vector(columns, 1, 8, "family")
    target = _vector(target, 3, MAX_N, "rows")
    orders = _vector(orders, 1, 25, "draw count")
    n, width = len(target), len(columns)
    _require(n * width * len(orders) <= 2**22, "CPU replay budget")
    _require(
        type(fused) is bool and type(audit) is bool and type(refine) is bool,
        "model flags",
    )
    budget = error_bound(n, threads)
    _require(budget < Q(n, 128), "guard proof")
    if reports is None:
        reports = [(i, None) for i in range(width)]
    reports = [
        _vector(pair, 2, 2, "report pair")
        for pair in _vector(reports, 1, width, "reports")
    ]
    for i, value in reports:
        _require(type(i) is int and 0 <= i < width, "descriptor id")
        _require(value is None or type(value) is float, "FP64 observation")

    op = fma if fused else lambda a, b, c: a * b + c

    def dot(a, b):
        return tree_dot(a, b, threads, op)

    xs = [_axis(col, n, dot) for col in columns]
    y = _axis(target, n, dot)
    ds = [math.sqrt(x.squares * y.squares) for x in xs]
    _require(all(d == 0 or 0.25 <= d <= 8 * M * M * n for d in ds), "denominator")

    def raw(i, residuals):
        return dot(xs[i].centered, residuals) / ds[i] if ds[i] else 0.0

    def clip(score):
        return max(-1.0, min(1.0, score))

    original = [clip(raw(i, y.centered)) for i in range(width)]
    observed = [original[i] if value is None else value for i, value in reports]
    qs = [abs(v) if math.isfinite(v) else -math.inf for v in observed]
    cuts = [[_cut(n, d, q) for d in ds] for q in qs]
    bounds = [_dot_bound(x.dyadic, y.dyadic) for x in xs]
    eligible = [_exact_dot(bound) for bound in bounds]
    draws = []
    for permutation in orders:
        _require(
            type(permutation) in (tuple, list, range) and len(permutation) == n, "order"
        )
        permutation = tuple(permutation) if type(permutation) is list else permutation
        seen = bytearray(n)
        for j in permutation:
            _require(type(j) is int and 0 <= j < n and not seen[j], "bijection")
            seen[j] = 1
        z = tuple(y.values[j] for j in permutation)
        h = [_raw_dot(x.values, z) for x in xs]
        k = [abs(n * h[i] - x.total * y.total) for i, x in enumerate(xs)]
        _require(max(k) <= 2**51, "integer range")
        rows = [
            "".join(_classify(k[i], cut) for i, cut in enumerate(row)) for row in cuts
        ]
        refined, exact = (
            _refine(rows, qs, eligible, bounds, k, n, ds) if refine else (rows, {})
        )
        residuals = (
            tuple(y.centered[j] for j in permutation)
            if audit or any("?" in row and "1" not in row for row in refined)
            else ()
        )
        hits, retries = _resolve(refined, qs, lambda i: clip(raw(i, residuals)))
        record = dict(
            H=h,
            K=k,
            states=rows,
            refined=refined,
            exact=sorted(exact),
            draw_exact=sorted(i for i in exact if not eligible[i]),
            replay=retries,
            hits=hits,
        )
        if audit:
            full = [raw(i, residuals) for i in range(width)]
            strengths = [abs(clip(v)) for v in full]
            _require([max(strengths) >= q for q in qs] == hits, "maxT decision")
            record["scores"] = [clip(v).hex() for v in full]
            for i, x in enumerate(xs):
                if eligible[i] or i in exact:
                    _require(Q(k[i], n) == Q(k[i] / n), "exact dot representable")
                    _require(
                        k[i] / n == abs(dot(x.centered, residuals)), "exact native dot"
                    )
                if i in exact:
                    _require(exact[i] == abs(full[i]), "threshold shortcut")
                # Independent centered integer calculation checks H reconstruction.
                centered = sum(
                    (n * a - x.total) * (n * b - y.total)
                    for a, b in zip(x.values, z, strict=True)
                )
                _require(abs(centered) == n * k[i], "moment identity")
                err = abs(n * Q(ds[i]) * Q(abs(full[i])) - k[i])
                for row, final, q, limits in zip(rows, refined, qs, cuts, strict=True):
                    expected = strengths[i] >= q
                    _require(row[i] in ("?", str(int(expected))), "false certificate")
                    _require(final[i] in ("?", str(int(expected))), "false refinement")
                    if type(limits[i]) is tuple:
                        terr = abs(Q(limits[i][2]) - n * Q(q) * Q(ds[i]))
                        _require(err + terr <= budget, "rounding envelope")
        draws.append(record)
    counts = [sum(draw["hits"][i] for draw in draws) for i in range(len(qs))]
    return dict(
        n=n,
        threads=threads,
        fused=fused,
        audit=audit,
        eligible=eligible,
        refine=refine,
        exact_scores=sum(len(draw["exact"]) for draw in draws),
        draw_exact_scores=sum(len(draw["draw_exact"]) for draw in draws),
        guard=(n + 127) // 128,
        ids=[i for i, _ in reports],
        observed=[v.hex() for v in observed],
        denominators=[d.hex() for d in ds],
        counts=counts,
        p=[((c + 1) / (len(orders) + 1)).hex() for c in counts],
        ambiguous_pairs=sum(row.count("?") for draw in draws for row in draw["states"]),
        replay_draws=sum(bool(draw["replay"]) for draw in draws),
        replay_scores=sum(len(draw["replay"]) for draw in draws),
        draws=draws,
    )
