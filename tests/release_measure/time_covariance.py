"""Ordinary resident CUDA/ROCm Pearson and R² through one installed Core.

Set GAFIME_CUDA_V1_LIB or GAFIME_ROCM_V1_LIB per fresh Linux process. Supply
full source IDs from the matching build receipts. Alternate four pairs on
one backend, omitting old everywhere for a two-way run.

  1 old off on    2 on off old    3 off on old    4 old on off
  python -I -B /abs/time_covariance.py run cuda off 1 CORE_SHA FILE.whl DSO_SHA > 1-off.json
  python -I -B /abs/time_covariance.py compare /abs/receipts/*.json

Use --launch-grid before either subcommand for the separate fixed geometry
trial. Run all six arm orders in GRID_ORDER. Here old, off and on are one,
32 per group, and 32 except at most six candidates in a chunk.

Each wall sample (ns) ends at synchronous public API return. Compilation
includes unary screening after a device probe. Plain analyze reuses that
table and scores the higher arities. First includes cold diagnostics.
Warm samples include result handling. Hashing and ranking are untimed.
Summaries use the median within each process, then paired ratios. A ratio
above one favors the denominator. These are not kernel-only timings.
"""

import argparse
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter_ns, time_ns
from zipfile import ZipFile

import numpy as np

CORE = "e1d712fe0156b28891c3ec46bd08e4421da6ecf7"
OLD = "4a8003d15ba2f322f4b6778e3d7954564ef391ac"
OFF = "2395c46330d30dbf4ac7d9275808764f54334778"
ORDER = ("old off on", "on off old", "off on old", "old on off")
PROFILES = ("fp32", "mixed", "fp64")
SAMPLES = {"compile": 1, "first": 1, "warm": 7, "close": 1}
# Rows, columns, maximum arity. Exhaustive families include every lower arity.
CASES = {
    "serial_pairs": (127, 32, 2),
    "serial_triples": (256, 16, 3),
    "generic_pairs": (32771, 24, 2),
    "generic_triples": (8195, 16, 3),
    "masked": (16387, 20, 2),
    "pair_mask": (8192, 12, 2),
    "scaled_serial": (256, 16, 3),
    "scaled_generic": (8195, 16, 3),
}


GRID_SOURCES = {
    "old": "06a186ce77ef8ae37bd7e1e958219bc0521c0140",
    "off": "46a06c1ddce14f279c522b14cf0376d2a3890e3d",
    "on": "145f9eea875f6584a7917aa3720d0f634495bc5c",
}
GRID_ORDER = (
    "old off on",
    "on off old",
    "off on old",
    "old on off",
    "on old off",
    "off old on",
)
GRID_CASES = {
    "one": (256, 2, 2),
    "triad": (256, 3, 2),
    "four": (256, 4, 2),
    "five": (256, 5, 2),
    "six": (256, 6, 2),
    "low_four": (32, 4, 2),
    "mid_four": (128, 4, 2),
    "near_four": (233, 4, 2),
    "near_five": (233, 5, 2),
    "combo_multi": (239, 4, 3),
    "six_generic": (257, 4, 2),
    "tiny_rows": (16, 3, 2),
    "tail": (255, 7, 2),
    "block": (256, 16, 2),
    "serial_pairs": CASES["serial_pairs"],
    "serial_triples": CASES["serial_triples"],
    "short_wide": (8, 64, 2),
    "wide": (256, 64, 2),
    "scaled_serial": CASES["scaled_serial"],
    "over": (257, 32, 2),
    "generic_pairs": CASES["generic_pairs"],
}


def digest(data):
    return sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(case, profile, shape, *, seed=201):
    rows, cols, _ = shape
    dtype = np.float64 if profile == "fp64" else np.float32
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 129, (rows, cols)).astype(dtype) / 64
    y = rng.integers(-128, 129, rows).astype(dtype) / 64 + x[:, 0] * x[:, 1] / 4
    if case.startswith("scaled"):
        # Same triples, target exponent large enough to force the scaled chunk.
        y *= dtype(2**65)
    elif case == "masked":
        y[::64] = np.nan  # No valid pair in lane zero at either CUDA block width.
        y[5::53] = np.inf
    elif case == "pair_mask":
        # Balanced signs give exact zero means. Only (0,1) overflows on the
        # first 16 rows. Outside those rows and a disjoint target mask, r=1.
        i = np.arange(rows)
        x[:, 0], x[:, 1] = 2 * (i & 1) - 1, (i & 2) - 1
        y = x[:, 0] * x[:, 1]
        x[:16, :2] *= dtype(2.0**513 if profile == "fp64" else 2.0**65)
        y[:16] *= -64
        y[16::64] = np.nan
    return x, y


def proof(report, backend, profile, case, family):
    table = report.interactions
    raw, shape = table.metric_snapshot()
    native = table.native_handle
    require(
        report.backend.is_gpu
        and report.backend.selected_backend == backend
        and report.backend.effective_precision == profile
        and not native.graph_replayed
        and native.metric_ids == [1, 4]
        and shape == (len(family), 2)
        and raw.format == ("f" if profile == "fp32" else "d")
        and not report.permutations
        and not report.stability,
        "unexpected placement, precision or report",
    )
    scores = np.asarray(raw).reshape(shape)
    ids = [native.candidate_id(i) for i in range(len(family))]
    combos = [native.combo(i) for i in range(len(family))]
    normalized = [tuple(sorted(c)) for c in combos]
    diagnostics = native.interaction_diagnostics
    require(
        len(set(ids)) == len(family) and set(normalized) == family, "incomplete family"
    )
    require(
        np.isfinite(scores).all() and len(diagnostics) == len(family),
        "bad score or diagnostics",
    )
    if case == "masked":
        require(all(d == (0, True) for d in diagnostics), "wrong target mask")
    if case == "pair_mask":
        row = normalized.index((0, 1))
        require(
            diagnostics[row] == (16, True) and scores[row].min() > 0.999,
            "wrong paired rows",
        )
    ranks = native.ranked_indices()
    require(len(ranks) == len(family), "rankable row missing")
    metadata = [ids, combos, diagnostics, ranks, vars(report.decision), report.warnings]
    return [digest(raw), digest(json.dumps(metadata, allow_nan=False).encode())]


def check_mappings(native, payload):
    # Same executable-mapping check as the installed CUDA shuffle runner.
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "x" in fields[1]:
            path = Path(fields[5])
            if path in (native, payload) or path.name.startswith(
                ("libgafime_", "gafime_py.")
            ):
                dev = os.makedev(*(int(v, 16) for v in fields[3].split(":")))
                mapped.add((path, dev, int(fields[4])))
    expected = {(p, p.stat().st_dev, p.stat().st_ino) for p in (native, payload)}
    require(mapped == expected, "unexpected executable mappings")


def measure(backend, profile, case, native, payload, shape):
    from gafime import ComputeBudget, EngineConfig, compile

    x, y = inputs(case, profile, shape)
    _, cols, arity = shape
    family = {c for k in range(1, arity + 1) for c in combinations(range(cols), k)}
    cfg = EngineConfig(
        backend=backend,
        precision=profile,
        metric_names=("pearson", "r2"),
        num_repeats=1,
        permutation_tests=0,
        random_seed=201,
        budget=ComputeBudget(
            max_comb_size=arity,
            max_combinations_per_k=len(family),
            top_features_for_higher_k=cols,
            keep_in_vram=False,
        ),
    )
    ns = {k: [] for k in SAMPLES}

    def timed(key, fn, *args, **kwargs):
        start = perf_counter_ns()
        result = fn(*args, **kwargs)
        ns[key].append(perf_counter_ns() - start)
        return result

    handle = timed("compile", compile, x, y, config=cfg)
    try:
        reports = [timed("first", handle.analyze)]
        check_mappings(native, payload)
        # Keep reports alive so neither validation nor finalizers interrupt the warm batch.
        reports.extend(timed("warm", handle.analyze) for _ in range(SAMPLES["warm"]))
        proofs = [proof(r, backend, profile, case, family) for r in reports]
        require(
            all(p == proofs[0] for p in proofs), f"{profile}/{case} changed on replay"
        )
    finally:
        timed("close", handle.close)
    return dict(ns=ns, proof=[digest(x), digest(y), *proofs[0]])


def source(arm, commit, grid):
    if grid:
        require(GRID_SOURCES[arm] == commit, "unexpected launch grid source")
        return
    expected = {"off": OFF, "old": OLD}.get(arm)
    require(re.fullmatch("[0-9a-f]{40}", commit), "expected full payload commit")
    require(
        commit == expected if expected else commit not in (OLD, OFF), "incorrect arm"
    )


def run(args):
    require(not args.launch_grid or args.backend == "rocm", "split trial is HIP only")
    from gafime import gafime_py

    start = time_ns()
    source(args.arm, args.payload, args.launch_grid)
    shapes = GRID_CASES if args.launch_grid else CASES
    affinity = sorted(os.sched_getaffinity(0))
    native = Path(gafime_py.__file__).resolve()
    payload = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]).resolve(
        strict=True
    )
    require(sys.flags.isolated and sys.version_info[:2] == (3, 15), "use CP315 -I")
    require(
        args.core == CORE and native.is_relative_to(Path(sys.prefix).resolve()),
        "wrong Core",
    )
    with ZipFile(args.wheel) as archive:
        require(
            archive.read(f"gafime/{native.name}") == native.read_bytes(),
            "wrong extension",
        )
        for name in archive.namelist():
            if name.startswith("gafime/") and name.endswith(".py"):
                require(
                    archive.read(name) == (native.parent.parent / name).read_bytes(),
                    name,
                )
    artifact = dict(source=args.payload, sha256=digest(payload.read_bytes()))
    runtime = gafime_py.runtime_capabilities(
        backend=args.backend, device_id=0, precision=args.profiles[0], probe=True
    )["runtime"]
    require(Path(runtime["library_path"]).resolve() == payload, "wrong payload")
    env = (
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "RAYON_NUM_THREADS",
        "POLARS_MAX_THREADS",
    )
    common = dict(
        core=CORE,
        wheel=digest(args.wheel.read_bytes()),
        extension=digest(native.read_bytes()),
        runner=digest(Path(__file__).read_bytes()),
        python=sys.version,
        numpy=np.__version__,
        backend=args.backend,
        profiles=args.profiles,
        device=runtime["device"],
        shapes=shapes,
        cpus=sorted(os.sched_getaffinity(0)),
        env={k: os.getenv(k) for k in env},
    )
    cases = {
        f"{p}/{c}": measure(args.backend, p, c, native, payload, shape)
        for p in args.profiles
        for c, shape in shapes.items()
    }
    require(
        affinity == common["cpus"] == sorted(os.sched_getaffinity(0)),
        "CPU affinity drift",
    )
    require(artifact["sha256"] == digest(payload.read_bytes()), "payload changed")
    return dict(
        common=common,
        artifact=artifact,
        arm=args.arm,
        pair=args.pair,
        cases=cases,
        pid=os.getpid(),
        start_ns=start,
        end_ns=time_ns(),
    )


def compare(records, grid=False):
    shapes = GRID_CASES if grid else CASES
    groups = GRID_ORDER if grid else ORDER
    records.sort(key=lambda r: r["start_ns"])
    arms = ("old", "off", "on") if grid or len(records) == 12 else ("off", "on")
    order = [
        (i, a) for i, group in enumerate(groups, 1) for a in group.split() if a in arms
    ]
    require([(r["pair"], r["arm"]) for r in records] == order, "wrong process order")
    require(len({r["pid"] for r in records}) == len(order), "need fresh processes")
    first = records[0]
    require(
        first["common"]["shapes"] == {k: list(v) for k, v in shapes.items()},
        "unexpected grid",
    )
    profiles = first["common"]["profiles"]
    require(
        first["common"]["core"] == CORE and profiles and set(profiles) <= set(PROFILES),
        "unknown Core or precision",
    )
    names = [f"{p}/{c}" for p in profiles for c in shapes]
    last, artifacts = 0, {}
    for r in records:
        require(
            last < r["start_ns"] < r["end_ns"] and r["common"] == first["common"],
            "drift",
        )
        last = r["end_ns"]
        arm, artifact = r["arm"], r["artifact"]
        source(arm, artifact["source"], grid)
        require(artifacts.setdefault(arm, artifact) == artifact, "payload drift")
        require(list(r["cases"]) == names, "missing or reordered case")
        for name, case in r["cases"].items():
            require(
                case["proof"] == first["cases"][name]["proof"], f"{name} parity failed"
            )
            for phase, n in SAMPLES.items():
                ns = case["ns"][phase]
                require(
                    len(ns) == n and all(type(v) is int and v > 0 for v in ns),
                    "bad sample",
                )
    require(
        len({a["sha256"] for a in artifacts.values()}) == len(arms),
        "duplicate payloads",
    )
    summary = {}
    for name in names:
        summary[name] = {}
        for phase in SAMPLES:
            times = {a: [] for a in arms}
            for r in records:
                times[r["arm"]].append(median(r["cases"][name]["ns"][phase]))
            result = dict(wall_ns=times)
            for a, b in combinations(arms, 2):
                ratios = [x / y for x, y in zip(times[a], times[b], strict=True)]
                result[f"{a}/{b}"] = dict(pairs=ratios, median=median(ratios))
            summary[name][phase] = result
    return dict(common=first["common"], artifacts=artifacts, cases=summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--launch-grid", action="store_true")
    modes = cli.add_subparsers(dest="mode", required=True)
    one = modes.add_parser("run")
    one.add_argument("backend", choices=("cuda", "rocm"))
    one.add_argument("arm", choices=("old", "off", "on"))
    one.add_argument("pair", type=int, choices=range(1, 7))
    one.add_argument("core")
    one.add_argument("wheel", type=Path)
    one.add_argument("payload")
    one.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    modes.add_parser("compare").add_argument("files", nargs="+", type=Path)
    args = cli.parse_args()
    if args.mode == "run":
        require(args.launch_grid or args.pair <= 4, "unexpected round")
        require(len(set(args.profiles)) == len(args.profiles), "duplicate profile")
        result = run(args)
    else:
        result = compare(
            [json.loads(p.read_bytes()) for p in args.files], args.launch_grid
        )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
