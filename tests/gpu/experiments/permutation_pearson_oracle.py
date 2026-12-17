"""Offline fixed-family Pearson maxT references. No engine or device dependency."""

from fractions import Fraction
from math import gcd, inf, isfinite

# Limit big-integer reference work separately from the analytic width formulas.
MAX_ROWS = 2048
MAX_FAMILY = 8
MAX_NULLS = 25


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def order(n, index, *, cuda_native):
    """Seed 201. CUDA ABI 1.1 without offsets or Rust fixed-family scheduling."""
    _check(type(n) is int and 3 <= n <= MAX_ROWS, "row count")
    _check(type(index) is int and 0 <= index < MAX_NULLS, "null index")
    mask = 2**64 - 1
    step = 0x9E3779B97F4A7C15

    def mix(v):
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        return v ^ (v >> 31)

    state = 201 ^ (index * 0xD1B54A32D192ED03 & mask)
    if cuda_native:
        state ^= 0xA5A5A5A59E3779B9
    else:
        state = mix(((state ^ ((0xA5A5A5A5 * step) & mask)) + step) & mask)
    order = list(range(n))
    for size in range(n, 1, -1):
        state = (state + step) & mask
        j = mix(state) % size
        order[size - 1], order[j] = order[j], order[size - 1]
    return order


def cuda_order(n, index):
    return order(n, index, cuda_native=True)


def lattice(column):
    """Encode actual stored doubles by a positive affine map to integer codes."""
    _check(3 <= len(column) <= MAX_ROWS, "column length")
    _check(all(type(x) is float and isfinite(x) for x in column), "finite FP64 only")
    ratios = [x.as_integer_ratio() for x in column]
    scale = max(d for _, d in ratios)  # All denominators are powers of two.
    values = [m * (scale // d) for m, d in ratios]
    offset = min(values)
    shifted = [v - offset for v in values]
    step = gcd(*shifted) or 1
    return [v // step for v in shifted]


def unsigned_bits(n, dx, dy):
    """Sufficient widths for raw moment terms and final unsigned cross-products."""
    _check(type(n) is int and 3 <= n <= 2**18, "row count")
    _check(all(type(d) is int and 1 <= d < 2**2099 for d in (dx, dy)), "span")
    b = n * n // 4
    raw = (n * max(dx, dy)) ** 2
    return raw.bit_length(), (b**3 * dx**4 * dy**2).bit_length()


def ideal_hits(columns, target, orders):
    """Exact arithmetic on stored inputs. Each order must be a full bijection."""
    n = len(target)
    _check(3 <= n <= MAX_ROWS and 1 <= len(columns) <= MAX_FAMILY, "shape")
    _check(all(len(x) == n for x in columns), "ragged inputs")
    _check(1 <= len(orders) <= MAX_NULLS, "null count")
    y = lattice(target)
    sy = sum(y)
    moments = []
    for column in columns:
        x = lattice(column)
        sx = sum(x)
        vx = n * sum(t * t for t in x) - sx * sx
        moments.append((x, sx, vx))

    def strengths(z):
        # The common target variance cancels for a bijection. If it is zero
        # all covariances vanish. A constant feature also has zero strength.
        for x, sx, vx in moments:
            xy = sum(a * b for a, b in zip(x, z, strict=True))
            yield Fraction((n * xy - sx * sy) ** 2, vx or 1)

    observed = list(strengths(y))
    hits = [0] * len(observed)
    identity = list(range(n))
    for order in orders:
        _check(len(order) == n and all(type(i) is int for i in order), "offsets")
        _check(sorted(order) == identity, "not a bijection")
        best = max(strengths([y[i] for i in order]))
        for i, threshold in enumerate(observed):
            hits[i] += best >= threshold
    return hits


def binary_interval(n, p, k, h, denominator, threads):
    """Enclose the unscaled unary FP64 strength for a binary contingency table.

    p, k count ones in X and Y. h counts shared ones for this permutation.
    Supply the exact binary64 denominator used by the governing kernel, including
    its recorded rounding, with cached observed statistics for this route.
    This certificate covers the lane/tree reductions, not MMA instructions.
    """
    _check(all(type(t) is int for t in (n, p, k, h, threads)), "integer counts")
    _check(3 <= n <= 2**18 and 0 < p < n and 0 < k < n, "binary support")
    _check(max(0, p + k - n) <= h <= min(p, k), "infeasible intersection")
    _check(threads in (128, 256), "thread geometry")
    _check(type(denominator) is float and 0.25 <= denominator <= n, "denominator")
    mx, my = p / n, k / n
    x0, x1 = Fraction(-mx), Fraction(1.0 - mx)
    y0, y1 = Fraction(-my), Fraction(1.0 - my)
    products = (x0 * y0, x1 * y0, x0 * y1, x1 * y1)
    counts = (n - p - k + h, p - h, k - h, h)
    terms = [count * v for count, v in zip(counts, products, strict=True)]
    mass, value = sum(map(abs, terms)), abs(sum(terms))
    # All products are dyadic. If even the absolute sum fits in 53 bits
    # on their common lattice, every subset sum is exactly representable.
    step_inverse = max(v.denominator for v in products)
    if mass * step_inverse <= 2**53:
        rounded = min(1.0, float(value) / denominator)
        return rounded, rounded

    # One product, at most ceil(n/T) local adds, log2(T) tree adds,
    # one division. This also bounds contraction of local multiply-adds.
    depth = (n + threads - 1) // threads + (threads.bit_length() - 1) + 2
    error = Fraction(depth, 2**53 - depth) * mass
    scale = Fraction(denominator)

    def clip(x):
        return max(0, min(1, x / scale))

    return clip(value - error), clip(value + error)


def _strength(score):
    _check(type(score) is float, "FP64 score required")
    return abs(score) if isfinite(score) else -inf


def public_hits(observed, intervals, replay):
    """Resolve one null against caller-provided FP64 observations.

    Supply one proven strength interval for EVERY candidate, or None for unknown.
    replay(i) must return the governing signed null score, with unchanged inputs,
    geometry, cached statistics and arithmetic. Replay the full null in practice
    if individual scores cannot be reproduced under those conditions.
    """
    _check(1 <= len(observed) <= len(intervals) <= 64, "family size")
    thresholds = [_strength(v) for v in observed]
    bounds = [(-inf, 1) if pair is None else pair for pair in intervals]
    for lo, hi in bounds:
        _check(
            (lo == -inf or lo >= 0) and (hi == -inf or hi >= 0) and lo <= hi <= 1,
            "invalid interval",
        )
    lower = max(lo for lo, _ in bounds)
    for i in sorted(range(len(bounds)), key=lambda j: bounds[j][1], reverse=True):
        lo, hi = bounds[i]
        if not any(lower < q <= hi for q in thresholds):
            break
        value = _strength(replay(i))
        _check(lo <= value <= hi, "replayed score outside certificate")
        lower = max(lower, value)
    return [lower >= q for q in thresholds]
