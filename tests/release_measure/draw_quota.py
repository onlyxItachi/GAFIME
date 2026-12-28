"""Single-case Core draw order calibration, isolated from the archived runner.

From the wheel receipt directory, run one guarded process per arm and case.
Set RAYON_NUM_THREADS to --workers, OPENBLAS_NUM_THREADS, POLARS_MAX_THREADS
and GAFIME_V1_ANALYZE_CACHE_SIZE to 1, then use e.g.
taskset -c 2,3 env/bin/python -IB "$SCRIPT" run "$SHA" dist/*.whl \
    --rows 186407 --metrics joint --workers 2 --round 1
Use RX XR XR RX for rounds 1..4 of each case. Check all eight receipts with
python3 -IB "$SCRIPT" compare 1R 1X 2X 2R 3X 3R 4R 4X
Use I in place of R throughout for the integrated build. X is the older
whole-window reserve. X/trial above 1 favors the worker-sized reserve.
Quotas assume allocation succeeds. They exclude scratch and measure no hits.
The original eligible field describes a whole target window only.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
import sys
from time import time_ns

HERE = Path(__file__).resolve()
AXES = HERE.with_name("time_draw_axes.py")
VERIFY = HERE.with_name("compare_draw_axes.py")
SCRIPTS = dict(
    runner="8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f",
    helper="705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd",
)
VERIFIER = "99804c8ac1c2b1c675c2f13d1de0a00d5e4f987e037872e7730f48dd0b8d3d59"
# Exact source, wheel, extension. The launch receipt must also name this wheel.
BUILDS = {
    "X": (
        "ec23252c4e2c38845075dd9abfd6692d15dbe162",
        "27816097e79aaee06638270561fbc3ef8cdf2a54ee0da4445d1bb98f9ec8a580",
        "77d07688ce47dae71f8139ee561e7df837e08c4eb63a3d329324fbbb8c66035f",
    ),
    "R": (
        "736450288cf07c6c9ebb2ae879ae515f0447adc2",
        "2cb7d620054ceb0b0b400571ef04cb0475b4bd2026290f6ed9a044f4d108c6ce",
        "f4beb90189efe080fc937af5b732b2aa822fdcdfd5fb03388dc6ee3147dd395e",
    ),
    "I": (
        "a1865700e3764b4a909a60dc12b3c063e67747c7",
        "4fdd142bbc7558a2224ec7da759548f349ace9a0a8aaf22bdd13a619134a7b3a",
        "dfdbc1725c46afb2cb3c1e86df032541065772ba37d8586881d83d40a2fd53ca",
    ),
}
ROWS = (186301, 186407, 186408, 200000, 350115)
METRICS = {"rank": ["spearman"], "joint": ["spearman", "mutual_info"]}
LIMIT = 16 * 1024 * 1024


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verifier():
    require(digest(VERIFY) == VERIFIER, "verifier hash")
    tools = runpy.run_path(str(VERIFY))
    require(tools["SCRIPTS"] == SCRIPTS, "historical scripts")
    return tools["unpack"]


def quota(rows, label, workers, arm):
    # x86-64 rustc 1.100.1 layout, docs/evidence/v1.1-draw-columns/layout.txt.
    axis = rows * (9 if label == "joint" else 8)
    reserve = 25 if arm == "X" else 2 * workers
    columns = max(0, min(6, (LIMIT - 24 - reserve * axis) // (axis + 80)))
    table = 24 + columns * (axis + 80) if columns else 0
    targets = min(25, (LIMIT - table) // axis)
    return dict(columns=columns, targets=targets, retained_bytes=table + targets * axis)


def validate(record, arm, number, unpack):
    r = record.copy()
    info = r.pop("scale")
    profile, shape, label, n, draws, bootstrap = r["case"]
    require(
        n in ROWS
        and label in METRICS
        and (n != 186301 or label == "joint")
        and (profile, shape, draws, bootstrap) == ("mixed", "fixed", 25, 1)
        and list(r["metrics"]) == METRICS[label]
        and r["family"] == 6
        and r["counters"] == [150, 6, 6]
        and len(r["ns"]) == 3
        and r["axis_bytes"] == n * (8 + (label == "joint"))
        and r["eligible"] is False,
        "workload",
    )
    require(
        tuple(r[k] for k in ("source", "wheel", "extension")) == BUILDS[arm]
        and r["cpu"] == [2, 3]
        and r["rayon"] in ("1", "2")
        and r["cache_size"] == "1"
        and r["reverse"] is (number % 2 == 0)
        and info["round"] == number
        and info["launcher"] == digest(HERE)
        and info["verifier"] == VERIFIER
        and info["quota"] == quota(n, label, int(r["rayon"]), arm),
        "identity or quota",
    )
    data, times = unpack(r)
    observed_ns = sum(r["ns"]) + sum(
        t for field, t in times.items() if field.endswith("_ns") and field != "warm_ns"
    )
    require(0 < observed_ns <= info["stop"] - info["start"], "measurement envelope")
    oracle = r["oracle"]
    width = len(METRICS[label])
    require(
        oracle["checked"] == 6 * width
        and re.fullmatch("[0-9a-f]{64}", oracle["maxima"])
        and len(oracle["counts"]) == 6
        and all(
            len(row) == width and all(type(v) is int and 0 <= v <= 25 for v in row)
            for row in oracle["counts"]
        )
        and all(r["output"][i] != r["replaced"][i] for i in (0, 1)),
        "oracle or replacement",
    )
    return data, times


def worker(a):
    require(
        sys.flags.isolated
        and sys.platform == "linux"
        and sorted(os.sched_getaffinity(0)) == [2, 3]
        and os.getenv("RAYON_NUM_THREADS") == str(a.workers)
        and all(
            os.getenv(k) == "1"
            for k in (
                "OPENBLAS_NUM_THREADS",
                "POLARS_MAX_THREADS",
                "GAFIME_V1_ANALYZE_CACHE_SIZE",
            )
        )
        and not os.getenv("GAFIME_V1_BOUNDARY_MODULE"),
        "isolated worker settings",
    )
    arm = next(k for k, v in BUILDS.items() if a.source == v[0])
    receipt = a.wheel.parent.parent / "receipt"
    lines = receipt.read_text().splitlines()
    require(
        lines[0] == a.source
        and lines[2].split() == [BUILDS[arm][1], "dist/" + a.wheel.name]
        and digest(a.wheel) == BUILDS[arm][1],
        "build receipt",
    )
    unpack = verifier()
    axes = runpy.run_path(str(AXES))
    tools, env = axes["identity"](a)
    require(
        tuple(env[k] for k in ("source", "wheel", "extension")) == BUILDS[arm],
        "installed payload",
    )
    start = time_ns()
    result = axes["measure"](a, tools, "mixed", "fixed", a.metrics)
    stop = time_ns()
    require(sorted(os.sched_getaffinity(0)) == env["cpu"], "affinity drift")
    info = dict(
        launcher=digest(HERE),
        verifier=VERIFIER,
        round=a.round,
        start=start,
        stop=stop,
        quota=quota(a.rows, a.metrics, a.workers, arm),
    )
    record = dict(**env, **result, scale=info)
    validate(record, arm, a.round, unpack)
    return record


def compare(records):
    unpack = verifier()
    trial = "I" if records[0]["source"] == BUILDS["I"][0] else "R"
    order = [
        (i, arm)
        for i in range(1, 5)
        for arm in (trial + "X" if i in (1, 4) else "X" + trial)
    ]
    clocks = {"X": [], trial: []}
    reference = None
    last = 0
    pids = set()
    for r, (number, arm) in zip(records, order, strict=True):
        data, times = validate(r, arm, number, unpack)
        scale = r["scale"]
        require(
            type(r["pid"]) is int
            and r["pid"] > 0
            and r["pid"] not in pids
            and last <= scale["start"] < scale["stop"],
            "worker overlap or reuse",
        )
        last = scale["stop"]
        pids.add(r["pid"])
        if reference is None:
            reference = data
        require(data == reference, "case, output, oracle or environment drift")
        clocks[arm].append(times)
    x, t = clocks.values()
    ratios = [a["warm_ns"] / b["warm_ns"] for a, b in zip(x, t, strict=True)]
    return dict(
        case=reference["case"],
        rayon=reference["rayon"],
        trial=trial,
        quotas={
            arm: quota(
                reference["case"][3], reference["case"][2], int(reference["rayon"]), arm
            )
            for arm in clocks
        },
        medians={
            k: {key: median(v[key] for v in c) for key in c[0]}
            for k, c in clocks.items()
        },
        paired_warm=ratios,
        median_ratio=median(ratios),
        wins=sum(v > 1 for v in ratios),
    )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("run", allow_abbrev=False)
    w.add_argument("source", choices=[v[0] for v in BUILDS.values()])
    w.add_argument("wheel", type=Path)
    w.add_argument("--rows", type=int, choices=ROWS, required=True)
    w.add_argument("--metrics", choices=METRICS, required=True)
    w.add_argument("--workers", type=int, choices=(1, 2), required=True)
    w.add_argument("--round", type=int, choices=(1, 2, 3, 4), required=True)
    w.set_defaults(draws=25, bootstrap=1, repeats=3, resident=False)
    sub.add_parser("compare").add_argument("files", type=Path, nargs=8)
    a = p.parse_args(argv)
    if a.command == "run":
        if a.rows == 186301 and a.metrics != "joint":
            w.error("186301 is the joint control")
        a.reverse = a.round % 2 == 0
    return a


if __name__ == "__main__":
    args = parse()
    result = (
        worker(args)
        if args.command == "run"
        else compare([json.loads(f.read_bytes()) for f in args.files])
    )
    print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
