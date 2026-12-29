"""Independent arithmetic and typed target reconstruction for the CM1 CUDA comparison."""

from hashlib import sha256
from itertools import combinations
import json
import math
import random
import struct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return sha256(b).hexdigest()


def proof(x):
    return sha(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


MI = "mutual_info"


def targets(name, c, alternate=False):
    """Construct exact little-endian target bytes, including the ULP witness."""
    n = c["rows"]
    if c["name"] != "constant":
        return None
    fp64 = c["profile"] == "fp64"
    fmt = "<Q" if fp64 else "<I"
    z = 1 << (63 if fp64 else 31)
    value = 0xC00A000000000000 if fp64 else 0xC0500000

    def word(v):
        return struct.pack(fmt, v)

    if name.startswith("zero-"):
        return (word(0) + word(z)) * (n // 2) + word(0) * (n % 2)
    if name.startswith("gate-signed-"):
        return word(0) * (n - 17) + word(z) + word(0) * 16
    if name.startswith("gate-subnormal-"):
        return word(1) * n
    if alternate or name == "last" or name.startswith(("gate-ulp-", "late-ulp-")):
        i = n - 1 if "last" in name else n - 17
        return word(value) * i + word(value - 1) + word(value) * (n - i - 1)
    return word(value) * n


def check_result(name, c, rec, t, alternate):
    n = c["rows"]
    flat = c["name"] == "constant" and not (
        alternate or name == "last" or name.startswith(("gate-ulp-", "late-ulp-"))
    )
    refs = rec["oracle"]
    facts = rec["facts"]
    expected = sorted(
        combo
        for k in range(1, c["arity"] + 1)
        for combo in combinations(range(c["cols"]), k)
    )
    m = len(expected)
    bins = max(
        k
        for k in (2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
        if k <= c["cap"] and 8 * k * k <= n
    )
    require(
        refs["bins"] == bins
        and len(refs["values"]) == m
        and [tuple(r[0]) for r in refs["samples"]] == expected,
        "bin or reference coverage",
    )
    require(
        facts["finite"] and facts["constant"] is flat and facts["candidates"] == m,
        "target class",
    )
    y = targets(name, c, alternate)
    if y is not None:
        require(sha(y) == rec["inputs"][1], "target bytes")
        w = len(y) // n
        for key, i in (("first", 0), ("middle", n // 2), ("last", n - 1)):
            require(
                facts[key] == int.from_bytes(y[w * i : w * (i + 1)], "little"),
                "target probe",
            )
        neg = (
            n // 2 if name.startswith("zero-") else int(name.startswith("gate-signed-"))
        )
        require(
            facts["negative_zero"] == neg and facts["different"] == int(not flat),
            "target support",
        )
        if not flat:
            require(
                facts["first_difference"] == n - (1 if "last" in name else 17),
                "ULP position",
            )
    else:
        require(facts["different"] > n // 4, "ordinary control")
    missing = 2 * n + (n + 1) // 2 + 1 if name.startswith("gate-invalid-") else 0
    require(facts["nonfinite_x"] == missing, "invalid X count")
    combos = [tuple(row) for row in t["combos"]]
    ids = t["candidate_ids"]
    # All the multi-arity fixtures are flat. Shuffling the complete stable
    # unary order once must yield the actual generated higher-order family.
    columns = list(range(c["cols"]))
    ordered = [(i,) for i in columns]
    random.Random(c["seed"]).shuffle(columns)
    for k in range(2, c["arity"] + 1):
        ordered.extend(tuple(sorted(p)) for p in combinations(columns, k))
    require(combos == ordered and ids == list(range(m)), "candidate identity")
    for combo, n_valid, flag in refs["samples"]:
        count = {0: 0, 1: 0, 2: n // 2, 3: n - 1}.get(combo[0], n) if missing else n
        require(n_valid == count, "filter count")
        # Historical two-bin oracle diagnostic. Never infer actual kernel dispatch from this.
        require(
            not flag
            or (
                bins in (64, 96)
                and c["profile"] == "mixed"
                and count > 1
                and len(combo) <= 2
            ),
            "diagnostic scope",
        )
    require(
        sum(row[2] for row in refs["samples"]) == refs["eligible"], "diagnostic count"
    )
    require(t["metadata"] and len(t["metadata"]) == 64, "missing metadata witness")
    scores = t["scores"]
    metrics = c["metrics"]
    width = len(metrics)
    scalar = "f" if c["profile"] == "fp32" else "d"
    require(
        len(scores) == m and all(len(row) == width for row in scores), "score shape"
    )
    raw = [v for row in scores for v in row]
    require(
        all(math.isfinite(v) for v in raw)
        and sha(struct.pack(f"<{len(raw)}{scalar}", *raw)) == t["raw"],
        "score bytes",
    )
    truth = dict(zip(expected, refs["values"], strict=True))
    bound = 2e-6 if scalar == "f" else 5e-13
    error = 0.0
    weights = []
    for row, combo in zip(scores, combos, strict=True):
        lanes = [v for k, v in zip(metrics, row, strict=True) if k == MI]
        require(len({struct.pack("<" + scalar, x) for x in lanes}) == 1, "duplicate MI")
        if flat:
            require(
                truth[combo] == 0 and lanes[0] == 0 and math.copysign(1, lanes[0]) > 0,
                "positive zero",
            )
        elif y is not None and combo == (0,):
            # Perfect binary indicator and one singleton. In nats the
            # occupied-marginal bias correction is 1/(2*n), then normalize.
            exact = ((n - 1) * math.log1p(1 / (n - 1)) + math.log(n) - 0.5) / (
                n * math.log(2)
            )
            require(
                lanes[0] > 0
                and abs(lanes[0] - exact) <= bound
                and abs(truth[combo] - exact) < 1e-13,
                "single rare class",
            )
        error = max(error, abs(lanes[0] - truth[combo]))
        weights.append(
            max(
                abs(v) if k in ("pearson", "spearman") else v
                for k, v in zip(metrics, row, strict=True)
            )
        )
    require(error == t["error"] and error <= bound, "reference error")
    require(
        t["ranks"] == sorted(range(m), key=lambda i: (-weights[i], ids[i], i)), "rank"
    )
    require(
        not t["stability"] and len(t["pvalues"]) == (m if c["draws"] else 0),
        "evidence shape",
    )
    require(t["decision"]["signal_detected"] is (not c["draws"]), "reported decision")
    for p in t["pvalues"]:
        values = struct.unpack(f"<{width}{scalar}", bytes.fromhex(p))
        require(
            all(v * (c["draws"] + 1) in range(1, c["draws"] + 2) for v in values),
            "p-value grid",
        )
        require(
            all(
                v == 1.0
                for k, v in zip(metrics, values, strict=True)
                if flat and k == MI
            ),
            "flat MI tie",
        )


def verify(p):
    name, c = p["name"], p["case"]
    check_result(name, c, p, p["result"], False)
    if name.startswith(("update-", "cycle-")):
        other = p["replacement"]
        alt = p["result"]["alternate"]
        require(
            other["inputs"][0] == p["inputs"][0]
            and other["inputs"][1] != p["inputs"][1]
            and alt["raw"] != p["result"]["raw"],
            "weak update",
        )
        check_result(name, c, other, alt, True)
    elif "replacement" in p or "alternate" in p["result"]:
        raise ValueError("unexpected replacement")


def regenerate(p):
    """Optional NumPy byte reconstruction. No accelerator or installed engine."""
    import numpy as np

    name, c = p["name"], p["case"]
    n, k = c["rows"], c["cols"]
    f = np.dtype("<f8" if c["profile"] == "fp64" else "<f4")
    rng = np.random.default_rng([201, n, k])
    y = rng.integers(0, 2, n, dtype=np.int16).astype(f)
    x = rng.integers(0, 128, (n, k), dtype=np.int16).astype(f)
    x += y[:, None] * 48
    if c["name"] == "constant":
        y = np.frombuffer(targets(name, c), dtype=f)
        if "ulp" in name or name in ("last", "update-large"):
            x[:, 0] = 0
            x[-1 if "last" in name else -17, 0] = 1
        if name.startswith("gate-invalid-"):
            x[:, 0] = np.nan
            x[:, 1] = np.inf
            x[::2, 2] = np.nan
            x[1, 3] = -np.inf
    else:
        if c["name"] == "dense":
            y = x[:, 0] + rng.normal(size=n).astype(f) * 8
        y[y == 0] = -0.0
    require([sha(x), sha(y)] == p["inputs"], "input regeneration " + name)
    if "replacement" in p:
        alt = targets(name, c, True)
        if alt is None:
            alt = np.roll(y, 7)
        require(
            [sha(x), sha(alt)] == p["replacement"]["inputs"],
            "replacement regeneration " + name,
        )

        if c["arity"] == 1:
            histogram(x, np.frombuffer(alt, dtype=f), p["replacement"]["oracle"])
    if c["arity"] == 1:
        histogram(x, y, p["oracle"])


def histogram(x, y, ref):
    """Recompute unary references in the storage domain via H(X)+H(Y)-H(X,Y)."""
    import numpy as np

    def entropy(counts):
        return -math.fsum(float(w) * math.log(float(w)) for w in counts[counts > 0] / n)

    bins = ref["bins"]

    def slots(a):
        lo, hi = a.min(), a.max()
        scale = a.dtype.type(bins) / (hi - lo)
        return np.clip(((a - lo) * scale).astype(np.int64), 0, bins - 1)

    for i, declared in enumerate(ref["values"]):
        valid = np.isfinite(x[:, i]) & np.isfinite(y)
        n = int(valid.sum())
        require(
            [i] == ref["samples"][i][0] and n == ref["samples"][i][1], "finite pairs"
        )
        score = 0.0
        if n > 1 and np.ptp(y[valid]) > 0 and np.ptp(x[:, i][valid]) > 0:
            left, right = slots(x[:, i][valid]), slots(y[valid])
            joint = np.bincount(right * bins + left, minlength=bins * bins).reshape(
                bins, bins
            )
            a, b = joint.sum(axis=0), joint.sum(axis=1)
            u, v = np.count_nonzero(a), np.count_nonzero(b)
            if min(u, v) > 1:
                correction = (u - 1) * (v - 1) / (2 * n)
                score = max(0.0, entropy(a) + entropy(b) - entropy(joint) - correction)
                score /= math.log(min(u, v))
        require(abs(score - declared) < 5e-13, "entropy reference")


def shuffled_bits(draw, host=False):
    """Generate row-index permutations directly from SplitMix word numbers."""
    n, seed = 8192, 201
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15

    def mix(v):
        a = v & mask
        b = ((a ^ (a >> 30)) * 0xBF58476D1CE4E5B9) & mask
        c = ((b ^ (b >> 27)) * 0x94D049BB133111EB) & mask
        return c ^ (c >> 31)

    base = seed ^ (draw * 0xD1B54A32D192ED03)
    initial = (
        mix((base ^ (0xA5A5A5A5 * step)) + step) if host else base ^ 0xA5A5A5A59E3779B9
    )
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        j = mix(initial + (n - i) * step) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return [k % 2 for k in order]


def tie_control(record):
    """Recover the hidden tie without a GPU, archived runner or recorded scores."""
    n = 8192
    y = [j % 2 for j in range(n)]
    draws = [shuffled_bits(j) for j in range(3)]

    def target_hash(bits):
        return sha(b"".join(struct.pack("<f", 1.0 if b else -0.0) for b in bits))

    x = b"".join(struct.pack("<fff", a, b, 0) for a, b in zip(y, draws[0], strict=True))
    t = record["tie"]
    require(record["hashes"] == [sha(x), target_hash(y)], "hidden candidate bytes")
    require(
        t["schedule"] == "cuda-static-v2"
        and t["draw_hashes"] == [target_hash(bits) for bits in draws]
        and t["host_first"] == target_hash(shuffled_bits(0, host=True))
        and t["host_first"] != t["draw_hashes"][0],
        "draw stream",
    )

    # Each nonconstant column is balanced, so a single overlap determines
    # all four joint cells. The constant column contributes zero.
    def score(u, v):
        hits = sum(a & b for a, b in zip(u, v, strict=True))
        cells = [hits, n // 2 - hits] * 2
        mi = math.fsum(k * math.log(4 * k / n) for k in cells if k) / n
        return max(0.0, mi - 0.5 / n) / math.log(2.0)

    def values(q):
        return [score(y, q), score(draws[0], q), 0.0]

    observed = values(y)
    nulls = [max(values(q)) for q in draws]
    scores = record["results"][0]
    actual = [row[0] for row in scores["scores"]]
    require(
        all(abs(v - a) < 5e-13 for v, a in zip(actual, observed, strict=True))
        and all(
            abs(v - a) < 5e-13 for v, a in zip(t["draw_maxima"], nulls, strict=True)
        )
        and t["counts"] == 1
        and t["draw_maxima"][0] == t["observed"] == actual[0] > 0.9
        and max(t["draw_maxima"][1:]) < t["observed"],
        "maxT tie",
    )
    tails = [(1 + sum(v >= obs for v in nulls)) / 4 for obs in observed]
    require(
        tails == [0.5, 1.0, 1.0]
        and scores["pvalues"]
        == [struct.pack("<d", tails[i]).hex() for i in scores["ranks"]]
        and scores["decision"]["signal_detected"] is False,
        "maxT decision",
    )


def controls(cases, inputs):
    require(cases["bad_caps"] == ["ValueError"] * 3, "one-bin rejection")
    for profile, obj in zip(
        ("fp32", "mixed", "fp64", "tie"), cases["suite"], strict=True
    ):
        tie = profile == "tie"
        c = obj["case"]
        n = 8192 if tie else 8193
        require(
            c
            == dict(
                name="tie" if tie else "reject",
                profile="mixed" if tie else profile,
                rows=n,
                cols=3,
                arity=1,
                cap=96,
                graph=False,
                metrics=[MI],
                repeats=1,
                draws=3 if tie else 0,
                seed=201,
            ),
            "control case",
        )
        m = 1 if tie else 5
        require(
            len(obj["refs"]) == len(obj["results"]) == len(obj["hashes"]) - 1 == m
            and obj["transitions"]
            == [[g, i] for g in (False, True) for i in (0, 0, *range(1, m), 0)],
            "control schedule",
        )
        for idx, (ref, out) in enumerate(zip(obj["refs"], obj["results"], strict=True)):
            vals = [x[0] for x in out["scores"]]
            fmt = "f" if profile == "fp32" else "d"
            error = max(abs(x - v) for x, v in zip(vals, ref["values"], strict=True))
            valid = 0 if idx in (1, 3) else n
            require(
                out["candidate_ids"] == [0, 1, 2]
                and out["combos"] == [[0], [1], [2]]
                and all(len(x) == 1 for x in out["scores"])
                and sha(struct.pack("<3" + fmt, *vals)) == out["raw"]
                and ref["bins"] == 32
                and [q[1] for q in ref["samples"]] == [valid] * 3
                and error == out["error"]
                and error <= (2e-6 if fmt == "f" else 5e-13)
                and out["ranks"] == sorted(range(3), key=lambda i: (-vals[i], i)),
                "control score",
            )
            if idx:
                require(
                    all(v == 0 and math.copysign(1, v) > 0 for v in vals),
                    "restored flat lane",
                )
            else:
                require(max(vals) > 0, "weak initial control")
        if tie:
            tie_control(obj)
        elif inputs:
            import numpy as np

            f = np.dtype("<f8" if profile == "fp64" else "<f4")
            rng = np.random.default_rng([201, n, 3])
            y = rng.integers(0, 2, n, dtype=np.int16).astype(f)
            x = rng.integers(0, 128, (n, 3), dtype=np.int16).astype(f)
            x += y[:, None] * 48
            y[y == 0] = -0.0
            ys = [y, *(np.full_like(y, k) for k in (np.nan, 1, np.inf, 0))]
            require(obj["hashes"] == [sha(x), *map(sha, ys)], "rejected sequence bytes")
            for q, ref in zip(ys, obj["refs"], strict=True):
                histogram(x, q, ref)
