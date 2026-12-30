"""Paired Core zero-factor study. Source identities come from the external arm manifest."""

from hashlib import sha256
from itertools import combinations
import json
from math import comb
from random import Random

OPS = {
    "guard.py": "879188503a374490c1c6cc4c0afa38daabf221c376e699df51b955b59efe57af",
    "lean29wheel.py": "659d664b9233b63015aec82504dc9ab0d3b139a469e6780a4b608b0178e66729",
    "revision-build.sh": "8fcedf1c35e2e611c276c070d6fb42b3d3ac6fe1109a96928af6fb3c59f9673d",
    "borrow-live/driver.py": "0179eaf57f8684905cc36ce82d37d3580fe4368b59b558ea696d8348faff3ec5",
}
HELPERS = {
    "binding.py": "4686de162c9a390e62fd179e10d369bd7bbd8a6eac2d69fba400bacd1b95398f",
    "time_draw_axes.py": "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f",
    "time_core_statistics.py": "705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd",
}
THREADS = dict.fromkeys(
    (
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "MKL_NUM_THREADS",
        "GAFIME_V1_ANALYZE_CACHE_SIZE",
    ),
    "1",
)
GUARD = dict(device="cpu", peak=0.008, mem=1.85, seconds=85)
R, M, P = "spearman", "mutual_info", "pearson"
METRICS = {
    "raw": [P, "r2"],
    "joint": [R, M],
    "fixed": [M],
    "rank": [R],
    "duplicate": [R, M, R, M],
    "all": [P, R, M, "r2"],
}
CLOCKS = ("compile", "first", "warm", "update", "next", "close")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return sha256(raw).hexdigest()


def packed(obj):
    return (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()


def stamp(obj):
    return sha(packed(obj))


def spec(name, metric="joint", profile="mixed", shape="zero", n=4096, draws=9, arity=3):
    width = {"seed": 3, "decimal": 2}.get(shape, 5)
    arity = min(arity, width)
    family = sum(comb(width, k) for k in range(1, arity + 1))
    zero = {
        "seed": [2],
        "decimal": [1] if profile == "mixed" else [],
        "dense": [],
        "tiny": [],
        "ties": [],
        "empty": [4],
    }.get(shape, [3, 4])
    return dict(
        name=name,
        metric=metric,
        profile=profile,
        shape=shape,
        n=n,
        draws=draws,
        columns=width,
        arity=arity,
        family=family,
        zero=zero,
        bins=4 if shape == "seed" else 96,
        p_limit=(2 if shape == "seed" else 1) / (draws + 1),
        std_limit=1.0 if shape == "seed" else 0.1,
        bootstrap=4 if shape == "seed" else 1,
        seed=381 if shape == "seed" else 201,
    )


MAIN = [
    spec("raw-mixed", "raw"),
    spec("raw-dense", "raw", shape="dense"),
    spec("raw-fp32", "raw", "fp32"),
    spec("joint"),
    spec("joint-dense", shape="dense"),
    spec("rank-fp32", "rank", "fp32", n=8192, draws=7),
    spec("tiny", shape="tiny"),
    spec("fixed-stripe", "fixed", n=16386, draws=5),
]
CHECK = [
    spec("pair-slot", arity=2, n=512),
    spec("ties", shape="ties", n=258),
    spec("draw-zero", draws=0, n=256),
    spec("draw-one", draws=1, n=256),
    spec("duplicate", "duplicate", n=256),
    spec("empty", shape="empty", n=128),
    spec("masked", shape="masked", n=128),
    spec("overflow", shape="overflow", n=128),
    spec("raw-fp64", "raw", "fp64", n=128),
    spec("full", "all", n=128),
]
for profile in ("fp32", "mixed", "fp64"):
    CHECK.extend(
        (
            spec("seed-" + profile, "joint", profile, "seed", 8, 33),
            spec("decimal-" + profile, "rank", profile, "decimal", 10, 5),
        )
    )
SPECS = {s["name"]: s for s in MAIN + CHECK}
require(len(SPECS) == 24 and len(MAIN) == 8, "case inventory")


def descriptors(s, unary_strength):
    # Width never reaches the cap. Thus planning RNG starts with the
    # higher-order position shuffle, after the stable Core ID tiebreak.
    ids = range(s["columns"])
    ordered = sorted(ids, key=lambda i: (-unary_strength[i], i))
    Random(s["seed"]).shuffle(ordered)
    out = [(i,) for i in ids]
    for k in range(2, s["arity"] + 1):
        out.extend(combinations(ordered, k))
    require(len(out) == s["family"], "descriptor count")
    return out


def model(s):
    """Source opportunity counts. No hit, allocation or timing telemetry."""
    metrics = METRICS[s["metric"]]
    rank = R in metrics
    labels = M in metrics and s["metric"] != "fixed"
    width = s["columns"]
    order_bytes = s["n"] * ((4 if s["profile"] == "fp32" else 8) * int(rank) + int(labels))
    batch = min(32, s["draws"])
    keys = width * (width - 1)
    # Deliberately overcharge a source slot, 1 KiB per header and 4 KiB
    # of metadata. Every request with ranks/labels and >=2 complete draws
    # can fit all directions on this small model if allocation succeeds.
    charge = (width + 1 + keys) * (1024 + order_bytes) + batch * order_bytes + 4096
    require(charge <= 16 * 1024**2 and width + 1 + keys <= 4096, "pair budget")
    reserve = order_bytes > 0 and batch > 1 and s["shape"] != "masked"
    eligible = s["profile"] == "mixed" or all(m in (R, M) for m in metrics)
    resident = draw = empty = protected = 0
    for c in descriptors(s, [0] * width):
        if len(c) < 2:
            continue
        if s["shape"] == "empty" and 3 in c:
            empty += 1
        elif eligible and set(c).intersection(s["zero"]):
            resident += 1
            if reserve and rank and len(c) == 2:
                protected += 1
            else:
                draw += 1
    return dict(
        resident=resident,
        draw=draw if s["draws"] else 0,
        empty=empty,
        protected=protected,
        directed_slots=keys if reserve else 0,
        charge_bound=charge,
    )


def phases():
    result = []

    def add(kind, order, cases):
        result.append(
            dict(index=len(result), kind=kind, order=order, cases=[s["name"] for s in cases])
        )

    add("check", "AB", MAIN)
    add("check", "BA", CHECK)
    for order, r in zip(
        "AB BA XY BA AB BA AB YX AB BA".split(), [0, 2, 0, 4, 6, 0, 2, 4, 4, 6], strict=True
    ):
        add("time", order, MAIN[r:] + MAIN[:r])
    return result


PLAN = dict(
    version="z32-pilot-v1",
    cpu=2,
    threads=THREADS,
    guard=GUARD,
    metrics=METRICS,
    specs=SPECS,
    modeled={k: model(s) for k, s in SPECS.items()},
    phases=phases(),
    warm_repeats=3,
    clocks=CLOCKS,
    clocks_unit=["wall_ns", "process_ns"],
    fixture_seed=201,
    ops=OPS,
    helpers=HELPERS,
    primary="raw-mixed",
)
