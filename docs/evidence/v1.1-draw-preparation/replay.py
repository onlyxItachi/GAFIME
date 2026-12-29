"""Validate preserved CPU shuffle evidence or compare a fresh set of logs."""

import argparse
import hashlib
import json
import lzma
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "000b9f4ea5e93c5d18542afb7ff5d000f405ea9e"
GPU_GATE = "bb43c2b0fe907a8dfb30acaa49ef112f92c43808bb48b524e39a71d23233fbd5"
GPU_BUILD = "8d4e91afd93abd386f468487f407b5807436932e75190017742c6f844ecda098"
U = (1 << 64) - 1
SEED = 0x239BD143563F1C23
METHODS = (
    "native byte mask gather post mod1 mod2 mod4 mod8 inv1 inv2 inv4 inv8 "
    "spill early rows4 cold4 warm4 cold8 warm8"
).split()
N = len(METHODS)
SIX = [
    ("short", 81923, 8, 3, 40961, 201),
    ("narrow", 131077, 8, 15, 65538, 201),
    ("wide", 131077, 48, 3, 65538, 201),
    ("balanced", 81923, 48, 15, 40961, 201),
    ("sparse", 81923, 48, 15, 320, 201),
    ("skew", 81923, 48, 15, 76803, 201),
]
TIMED = SIX + [("word8", 65536, 8, 8, 32768, U), ("one8", 65537, 8, 8, 1, U)]
CONTROLS = [
    ("tie", 8192, 3, 3, 4096, 201),
    ("edge", 8193, 8, 3, 4097, (1 << 40) + 201),
    ("one", 73729, 4, 3, 1, 201),
    ("inverse", 73729, 4, 3, 73728, 201),
]
BOUNDS = [
    2,
    3,
    7,
    8,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    95,
    96,
    97,
    127,
    128,
    129,
    255,
    256,
    257,
    1023,
    1024,
    1025,
    8191,
    8192,
    8193,
    65535,
    65536,
    65537,
    131071,
    131072,
    131073,
    262147,
]
GATE = (
    CONTROLS
    + [
        (
            "bound",
            n,
            3,
            1 + (7 * i) % 15,
            (1, n - 1, n // 2)[i % 3],
            (0, U, 1, 1 << 63, U - 1, 201)[i % 6],
        )
        for i, n in enumerate(BOUNDS)
    ]
    + TIMED
)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def physical(raw):
    require(sha(raw) == GPU_GATE, "physical correctness receipt changed")
    _, *cases, end = [json.loads(line) for line in raw.splitlines()]
    require(end["complete"] and end["mode"] == "check", "gate completion")
    result = {}
    for spec, case in zip(CONTROLS + SIX, cases, strict=True):
        fields = ("case", "rows", "width", "draws", "ones", "seed")
        require(tuple(case[k] for k in fields) == spec, "changed GPU fixture")
        fnv = case["input_fnv64"]
        result[spec[0]] = [fnv[1], fnv[3]]
    return result


def order(seed, n):
    values = list(range(n))
    for remaining in range(n, 1, -1):
        seed = (seed + 0x9E3779B97F4A7C15) & U
        z = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & U
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & U
        j = (z ^ (z >> 31)) % remaining
        values[j], values[remaining - 1] = values[remaining - 1], values[j]
    return seed, values


def schedule(launch, ordinal):
    seed, arms = order(SEED ^ ((launch + 1) << 32) ^ ordinal, N)
    _, rounds = order(seed, N)
    square = []
    for shift in rounds:
        r = [
            arms[(shift + offset) % N]
            for offset in (
                0,
                1,
                19,
                2,
                18,
                3,
                17,
                4,
                16,
                5,
                15,
                6,
                14,
                7,
                13,
                8,
                12,
                9,
                11,
                10,
            )
        ]
        square.append(r[::-1] if launch % 2 else r)
    require(
        all(len(set(col)) == N for col in zip(*square, strict=True))
        and len({(x, y) for r in square for x, y in zip(r, r[1:])}) == N * (N - 1),
        "position or predecessor balance",
    )
    return arms, rounds, square


def validate(raw, launch, original, gate=None):
    header, *rows, end = [json.loads(line) for line in raw.splitlines()]
    require(header["launch"] == launch and header["methods"] == METHODS, "method order")
    if launch == -1:
        require(header["proof"] == [4588095, 2129380, 45828], "reciprocal probe counts")
        specs = GATE
    else:
        require(launch in range(4) and gate and header["proof"] == [0, 0, 0], "launch")
        specs = [TIMED[i] for i in order(SEED ^ (launch + 1), len(TIMED))[1]]
    require(end == {"complete": True, "cases": len(specs)}, "missing completion")
    rows_by_name = {}
    for i, (spec, r) in enumerate(zip(specs, rows, strict=True)):
        name, n, _, draws, ones, _ = spec
        require(
            tuple(r[key] for key in ("name", "n", "w", "d", "ones", "seed")) == spec,
            "shape",
        )
        require(
            0 <= r["skipped"] <= (n - min(ones, n - ones)) * draws, "remaining rows"
        )
        fnv = r["fnv"]
        require(
            len(fnv) == 6 and all(re.fullmatch("[0-9a-f]{16}", word) for word in fnv),
            "bank fingerprint",
        )
        if name in original:
            require(fnv[:2] == original[name], "changed signed-zero input or GPU bank")
        if gate:
            require(
                fnv == gate[name]["fnv"] and r["skipped"] == gate[name]["skipped"],
                "gate parity",
            )
        arms, rounds, _ = schedule(launch, i)
        require(r["arms"] == arms and r["rounds"] == rounds, "order")
        require(
            len(r["usage"]) == 4 and all(type(x) is int and x >= 0 for x in r["usage"]),
            "usage",
        )
        require(
            len(r["prepare"]) == 3
            and all(type(x) is int and x > 0 for x in r["prepare"]),
            "preparation",
        )
        require(len(r["ns"]) == (0 if launch < 0 else N * N), "missing samples")
        for sample in r["ns"]:
            require(
                len(sample) == 2 and all(type(t) is int and t > 0 for t in sample),
                "sample",
            )
        rows_by_name[(name, n) if name == "bound" else name] = r
    return rows_by_name


def show(records):
    grouped = {name: [] for name, *_ in TIMED}
    for launch, cases in records:
        for i, (name, row) in enumerate(cases.items()):
            _, _, square = schedule(launch, i)
            runs = [[] for _ in METHODS]
            for a, (wall, cpu) in zip(
                [x for r in square for x in r], row["ns"], strict=True
            ):
                runs[a].append((wall, cpu))
            grouped[name].append((row, runs))
    med = statistics.median
    for name, series in grouped.items():
        sample_count = len(series) * N * N
        delayed = sum(
            w - c > max(50000, w * 0.05)
            for _, runs in series
            for run in runs
            for w, c in run
        )
        prep = med(t for row, _ in series for t in row["prepare"]) / 1000
        print(
            f"{name} table_fill_us={prep:.2f} delayed={delayed}/{sample_count}",
            "context(vol,invol,minflt,majflt)=",
            [row["usage"] for row, _ in series],
        )
        print("arm wall_us cpu_us reference ref_over_arm_per_launch")
        for a, method in enumerate(METHODS):
            b = (
                3
                if method in ("gather", "spill", "early", "rows4")
                else 0
                if a < 2
                else 2
            )
            wall = med(w for _, runs in series for w, _ in runs[a]) / 1000
            cpu = med(c for _, runs in series for _, c in runs[a]) / 1000
            ratios = [
                med(x[0] / y[0] for x, y in zip(runs[b], runs[a], strict=True))
                for _, runs in series
            ]
            print(
                f"{method:7} {wall:9.2f} {cpu:9.2f} {METHODS[b]:7}",
                " ".join(f"{r:.3f}" for r in ratios),
            )


XZ = "b9bfdeb1cbab82dc98bf3e0b140489052f5987c1ae3b5a70d04265ce75ed83c3"


def sealed():
    data = (HERE / "runs.json.xz").read_bytes()
    require(sha(data) == XZ, "changed archive")
    obj = json.loads(lzma.decompress(data, memlimit=32 << 20))
    identity = obj["identity"]
    require(
        identity["source"] == BASE
        and identity["gpu"] == GPU_GATE
        and identity["gpu_build"] == GPU_BUILD,
        "source",
    )
    for name in ("draw.cpp", "bench.inc", "rng.inc", "host.inc"):
        if name == "host.inc":
            blob = (HERE / "host.inc.xz").read_bytes()
            require(
                sha(blob)
                == "b021a9b7cb1b8d5c0696b3ffb382f8fef922a374cbda2d6565fa7aaff5546356",
                "header",
            )
            payload = lzma.decompress(blob, memlimit=32 << 20)
        else:
            payload = (HERE / name).read_bytes()
        require(sha(payload) == identity["inputs"][name], name)
    original = physical(obj["gpu_gate"].encode("ascii"))
    records = obj["runs"]
    require(len(records) == 5, "gate and four processes")
    for i, record in enumerate(records):
        expected = None if i == 0 else obj["original_gzip_sha256"]["gate"]
        require(
            sha(record["raw"].encode("ascii")) == record["raw_sha256"]
            and record["gate"] == expected,
            "raw binding",
        )
    return original, [r["raw"] for r in records]


def review(logs, original, baseline=None):
    require(len(logs) == 5, "number of logs")
    gate = validate(logs[0], -1, original)
    if baseline is not None:
        for key, row in gate.items():
            require(
                row["fnv"] == baseline[key]["fnv"]
                and row["skipped"] == baseline[key]["skipped"],
                "fresh oracle mismatch",
            )
    records = [(i, validate(raw, i, original, gate)) for i, raw in enumerate(logs[1:])]
    return gate, records


def mutation_checks(logs, original):
    # Break the semantic checks in memory, without relying on the XZ digest.
    for index, field, change in [
        (0, "proof", lambda v: [1, 0, 0]),
        (1, "fnv", lambda v: v[:-1] + ["0" * 16]),
        (1, "arms", lambda v: v[::-1]),
        (1, "ns", lambda v: v[:-1]),
        (1, "ns", lambda v: v[:-1] + [[v[-1][0], 0]]),
    ]:
        rows = [json.loads(line) for line in logs[1].splitlines()]
        rows[index][field] = change(rows[index][field])
        bad = [*logs]
        bad[1] = "\n".join(json.dumps(r) for r in rows)
        try:
            review(bad, original)
        except ValueError:
            continue
        raise ValueError(f"accepted broken {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    original, logs = sealed()
    gate, records = review(logs, original)
    if args.test:
        mutation_checks(logs, original)
        print("rejected five damaged records")
    if args.fresh:
        names = ["check", *[f"bench-{i}" for i in range(4)]]
        fresh = [(args.fresh / f"{n}.jsonl").read_text(encoding="ascii") for n in names]
        _, records = review(fresh, original, gate)
    print(
        "fresh (user-provided)" if args.fresh else "recorded",
        len(gate),
        "cases",
        N,
        "arms",
        len(records),
        "launches",
    )
    show(records)


if __name__ == "__main__":
    main()
