"""Independent arithmetic and typed target reconstruction for the ROCm comparison."""

from hashlib import sha256
from itertools import combinations
import json
import math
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
    if alternate or name in ("last", "late") or name.startswith("gate-ulp-"):
        i = n - 1 if "last" in name else n - 17
        return word(value) * i + word(value - 1) + word(value) * (n - i - 1)
    return word(value) * n


def check_result(name, c, rec, t, alternate):
    n = c["rows"]
    flat = c["name"] == "constant" and not (
        alternate or name in ("last", "late") or name.startswith("gate-ulp-")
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
    require(
        sorted(combos) == expected and len(set(ids)) == len(ids) == m,
        "candidate identity",
    )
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
    if name.startswith("update-"):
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
        if "ulp" in name or name in ("last", "late", "update-last", "update-large"):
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
