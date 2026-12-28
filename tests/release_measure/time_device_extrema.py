"""Installed adaptive GPU maxT, with a separate same-device full-draw oracle.

Outside the checkout, set GAFIME_CUDA_V1_LIB or GAFIME_ROCM_V1_LIB. Use
the same Linux host, payload, visible device 0, affinity and script for both
installed wheels. Pass full commit IDs from the external build receipts.
In separate processes run off/on, on/off, off/on, on/off for pairs 1..4.
Use --single-only to start the single-metric control cold in its own
process and collect 15 replays without heating the GPU on preceding draws.

  python -I -B /abs/time_device_extrema.py run cuda off 1 SHA FILE.whl DSO_SHA > 1off.json
  python -I -B /abs/time_device_extrema.py compare /abs/one-backend/*.json

Each ns sample is [wall, process CPU] through synchronous public API return.
Only the first case can include process-cold GPU startup. Timings exclude
verification, lazy interaction traversal and the reference draws. RSS is for
the whole process, including verification. Compare process medians within
pairs. Ratios above one favor on. This measures no kernel in isolation.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter_ns, process_time_ns, time_ns
from zipfile import ZipFile

import numpy as np

METRICS = ("pearson", "spearman", "mutual_info", "r2")
# Rows, columns, retained unary features, maximum arity, metrics.
CASES = {
    "tiny_ties": (48, 6, 4, 3, METRICS),
    "all": (384, 32, 12, 2, METRICS),
    "single": (384, 32, 12, 2, ("spearman",)),
    "mi_cov": (2048, 48, 16, 2, ("pearson", "mutual_info", "r2")),
}
PHASES = (
    "compile",
    "first",
    "warm",
    "update",
    "changed",
    "restore",
    "restored",
    "close",
)
SEED, DRAWS, TESTED, REPEATS = 41, 5, 8, 3


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())


def installed(wheel):
    from gafime import gafime_py

    native = Path(gafime_py.__file__).resolve()
    if not sys.flags.isolated or not native.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("use python -I with an installed wheel")
    with ZipFile(wheel) as archive:
        if archive.read(f"gafime/{native.name}") != native.read_bytes():
            raise RuntimeError("extension differs from wheel")
        for name in archive.namelist():
            if name.startswith("gafime/") and name.endswith(".py"):
                if archive.read(name) != (native.parent.parent / name).read_bytes():
                    raise RuntimeError(f"installed {name} differs from wheel")
    return native


def check_mappings(native, payload):
    # Require the actual executable mappings, including file identity. A
    # library selected via another path cannot pass just by sharing a name.
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or "x" not in parts[1]:
            continue
        path = Path(parts[5])
        if path in (native, payload) or path.name.startswith(
            ("libgafime_", "gafime_py.")
        ):
            dev = os.makedev(*(int(part, 16) for part in parts[3].split(":")))
            mapped.add((path, dev, int(parts[4])))
    if mapped != {(p, p.stat().st_dev, p.stat().st_ino) for p in (native, payload)}:
        raise RuntimeError("expected only the supplied payload and installed extension")


def inputs(name, precision):
    n, width, *_ = CASES[name]
    dtype = np.float64 if precision == "fp64" else np.float32
    if name == "tiny_ties":
        a, b, c, d = (
            np.where(np.arange(n) & bit, 1, -1).astype(dtype) for bit in (1, 2, 4, 8)
        )
        x = np.column_stack((a, b, c, c, d, -d))
        return x, -c + a / 2 + b / 4 + d / 8, d - b / 2 + a / 4
    x = (
        np.random.default_rng(29).integers(-128, 129, size=(n, width)).astype(dtype)
        / 64
    )
    return x, -2 * x[:, 0] + x[:, 1] * x[:, 2], x[:, 3] - x[:, 4] * x[:, 5]


def shuffled(target, draw):
    # Independent SplitMix64 stream and Fisher-Yates, as in test_v1_significance.
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15

    def next_word(state):
        state = (state + step) & mask
        v = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        return state, v ^ (v >> 31)

    _, state = next_word(SEED ^ (0xA5A5A5A5 * step) ^ (draw * 0xD1B54A32D192ED03))
    result = target.copy()
    for i in range(len(result) - 1, 0, -1):
        state, word = next_word(state)
        j = word % (i + 1)
        result[i], result[j] = result[j], result[i]
    return result


def table(report, cfg, count):
    values, shape = report.interactions.metric_snapshot()
    if (
        report.backend.selected_backend != cfg.backend
        or not report.backend.is_gpu
        or report.backend.effective_precision != cfg.precision
        or shape != (count, len(cfg.metric_names))
        or values.format != ("f" if cfg.precision == "fp32" else "d")
    ):
        raise RuntimeError("wrong execution placement, profile or family size")
    ids = [(r.candidate_id, r.combo) for r in report.interactions]
    if (
        len(set(ids)) != count
        or max(len(combo) for _, combo in ids) != cfg.budget.max_comb_size
    ):
        raise RuntimeError("incomplete adaptive search")
    return fingerprint((ids, digest(values))), ids, np.asarray(values).reshape(shape)


def extreme(values, metrics):
    result = np.where(np.isfinite(values), values, -np.inf)
    for i, metric in enumerate(metrics):
        if metric in ("pearson", "spearman"):
            result[:, i] = np.where(
                np.isfinite(values[:, i]), abs(values[:, i]), -np.inf
            )
    return result


def expected(ids, values, maxima, metrics, threshold):
    observed = extreme(values, metrics)
    # Full sort on the direct observed report, including the candidate-ID tie break.
    order = sorted(
        (i for i in range(len(ids)) if np.isfinite(observed[i]).any()),
        key=lambda i: (-max(observed[i]), int(ids[i][0].split(":")[-1]), i),
    )[:TESTED]
    hits = (np.asarray(maxima)[:, None, :] >= observed[order]).sum(axis=0)
    p = (hits + 1).astype(values.dtype) / values.dtype.type(DRAWS + 1)
    tested = [(ids[i], row.tolist()) for i, row in zip(order, p)]
    return tested, bool((p <= values.dtype.type(threshold)).any())


def oracle(x, y, cfg, count, ties):
    from gafime import compile

    metrics = cfg.metric_names
    hashes, maxima, families = [], [], set()
    higher_wins = np.zeros(len(metrics), dtype=int)
    handle = compile(x, y, config=replace(cfg, permutation_tests=0))
    try:
        key, ids, values = table(handle.analyze(), cfg, count)
        if ties and (values[2, 0] >= -0.8 or not np.array_equal(values[2], values[3])):
            raise RuntimeError("missing signed duplicate control")
        for draw in range(DRAWS):
            handle.update_target(shuffled(y, draw))
            proof, candidates, scores = table(handle.analyze(), cfg, count)
            hashes.append(proof)
            families.add(
                frozenset(i for _, combo in candidates if len(combo) > 1 for i in combo)
            )
            strengths = extreme(scores, metrics)
            unary = np.array([len(combo) == 1 for _, combo in candidates])
            higher_wins += strengths[~unary].max(axis=0) > strengths[unary].max(axis=0)
            maxima.append(strengths.max(axis=0))
    finally:
        handle.close()
    if x.shape[1] > 6 and len(families) < 2:
        raise RuntimeError("no variation in the adaptive null families")

    tested, signal = expected(ids, values, maxima, metrics, cfg.permutation_p_threshold)
    return dict(
        report=fingerprint((key, tested, signal)),
        full_draws=fingerprint(hashes),
        distinct_families=len(families),
        higher_wins=higher_wins.tolist(),
    )


def measure(name, args, native, payload):
    from gafime import ComputeBudget, EngineConfig, compile

    n, width, top, arity, metrics = CASES[name]
    count = width + sum(math.comb(top, k) for k in range(2, arity + 1))
    x, y, other = inputs(name, args.precision)
    cfg = EngineConfig(
        backend=args.backend,
        precision=args.precision,
        metric_names=metrics,
        permutation_tests=DRAWS,
        num_repeats=1,
        random_seed=SEED,
        significance_top_n=TESTED,
        permutation_p_threshold=0.2,
        mi_approximate=True,
        budget=ComputeBudget(
            max_comb_size=arity,
            top_features_for_higher_k=top,
            max_combinations_per_k=256,
            keep_in_vram=False,
        ),
    )
    ns = {phase: [] for phase in PHASES}

    def timed(phase, fn, *args, **kwargs):
        cpu = process_time_ns()
        start = perf_counter_ns()
        result = fn(*args, **kwargs)
        elapsed = perf_counter_ns() - start
        ns[phase].append([elapsed, process_time_ns() - cpu])
        return result

    def analyze(phase):
        report = timed(phase, handle.analyze)
        key, _, _ = table(report, cfg, count)
        tested = [
            ((r.candidate_id, r.combo), [float(r.p_values[m]) for m in metrics])
            for r in report.permutations
        ]
        return fingerprint((key, tested, report.decision.signal_detected))

    handle = timed("compile", compile, x, y, config=cfg)
    try:
        first = analyze("first")
        check_mappings(native, payload)
        for _ in range(15 if args.single_only else REPEATS):
            if analyze("warm") != first:
                raise RuntimeError(f"{name}: warm replay changed")
        timed("update", handle.update_target, other)
        changed = analyze("changed")
        timed("restore", handle.update_target, y)
        if changed == first or analyze("restored") != first:
            raise RuntimeError(f"{name}: update or restoration failed")
    finally:
        timed("close", handle.close)
    original = oracle(x, y, cfg, count, name == "tiny_ties")
    alternate = oracle(x, other, cfg, count, False)
    if first != original["report"] or changed != alternate["report"]:
        raise RuntimeError(
            f"{name}: original or changed report disagrees with full-draw maxT"
        )
    proof = dict(
        rows=n,
        columns=width,
        retained=top,
        arity=arity,
        candidates=count,
        metrics=metrics,
        inputs=digest(x.tobytes() + y.tobytes() + other.tobytes()),
        original=original,
        alternate=alternate,
    )
    return dict(proof=proof, ns=ns)


def run(args):
    import resource

    start = time_ns()
    payload = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]).resolve(
        strict=True
    )
    native = installed(args.wheel)
    artifact = dict(
        source=args.source,
        wheel=digest(args.wheel.read_bytes()),
        native=digest(native.read_bytes()),
    )
    env = (
        "RAYON_NUM_THREADS",
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
    )
    common = dict(
        backend=args.backend,
        precision=args.precision,
        payload_source=args.payload_source,
        payload=digest(payload.read_bytes()),
        runner=digest(Path(__file__).read_bytes()),
        python=sys.version.split()[0],
        numpy=np.__version__,
        kernel=os.uname().release,
        cpus=sorted(os.sched_getaffinity(0)),
        env={k: os.environ.get(k) for k in env},
        seed=SEED,
        draws=DRAWS,
        tested=TESTED,
        single_only=args.single_only,
    )
    names = ("single",) if args.single_only else tuple(CASES)
    cases = {name: measure(name, args, native, payload) for name in names}
    if digest(payload.read_bytes()) != common["payload"]:
        raise RuntimeError("payload changed during measurement")
    return dict(
        common=common,
        artifact=artifact,
        arm=args.arm,
        pair=args.pair,
        cases=cases,
        pid=os.getpid(),
        start_ns=start,
        end_ns=time_ns(),
        process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def compare(records):
    ordered = sorted(records, key=lambda r: r["start_ns"])
    order = [
        (p, arm)
        for p in range(1, 5)
        for arm in (("off", "on") if p % 2 else ("on", "off"))
    ]
    if [(r["pair"], r["arm"]) for r in ordered] != order or len(
        {r["pid"] for r in ordered}
    ) != 8:
        raise ValueError("expected four fresh off/on, on/off, off/on, on/off pairs")
    common, artifacts, proof = ordered[0]["common"], {}, {}
    if type(common.get("single_only")) is not bool:
        raise ValueError("missing or invalid single_only flag")
    names = ("single",) if common["single_only"] else tuple(CASES)
    repeats = 15 if common["single_only"] else REPEATS
    last = 0
    for r in ordered:
        if (
            not last < r["start_ns"] < r["end_ns"]
            or r["common"] != common
            or r["common"]["single_only"] is not common["single_only"]
        ):
            raise ValueError("overlapping processes or mismatched configuration")
        last = r["end_ns"]
        if artifacts.setdefault(r["arm"], r["artifact"]) != r["artifact"]:
            raise ValueError("artifact changed within one arm")
        if tuple(r["cases"]) != names:
            raise ValueError("case order mismatch")
        for name, case in r["cases"].items():
            if proof.setdefault(name, case["proof"]) != case["proof"]:
                raise ValueError(f"{name}: input or result mismatch")
            for phase in PHASES:
                samples = case["ns"][phase]
                if len(samples) != (repeats if phase == "warm" else 1) or any(
                    type(w) is not int or w <= 0 or type(c) is not int or c < 0
                    for w, c in samples
                ):
                    raise ValueError("missing or invalid timings")
    if any(
        artifacts["off"][k] == artifacts["on"][k] for k in ("source", "wheel", "native")
    ):
        raise ValueError("expected distinct sources, wheels and installed extensions")
    pairs = {(r["pair"], r["arm"]): r["cases"] for r in ordered}

    def wall(p, arm, name, phase):
        return median(w for w, _ in pairs[p, arm][name]["ns"][phase])

    ratios = {}
    for name in names:
        ratios[name] = {}
        for phase in PHASES:
            values = [
                wall(p, "off", name, phase) / wall(p, "on", name, phase)
                for p in range(1, 5)
            ]
            ratios[name][phase] = dict(pairs=values, median=median(values))
    return dict(
        common=common, artifacts=artifacts, proof=proof, off_over_on_wall=ratios
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    runner = modes.add_parser("run")
    runner.add_argument("backend", choices=("cuda", "rocm"))
    runner.add_argument("arm", choices=("off", "on"))
    runner.add_argument("pair", type=int, choices=range(1, 5))
    runner.add_argument("source")
    runner.add_argument("wheel", type=Path)
    runner.add_argument("payload_source")
    runner.add_argument(
        "--precision", choices=("fp32", "mixed", "fp64"), default="mixed"
    )
    runner.add_argument("--single-only", action="store_true")
    modes.add_parser("compare").add_argument("files", nargs=8, type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        result = compare([json.loads(path.read_bytes()) for path in args.files])
    else:
        if not all(
            re.fullmatch("[0-9a-f]{40}", s) for s in (args.source, args.payload_source)
        ):
            parser.error(
                "supply full commits from the wheel and payload build receipts"
            )
        result = run(args)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
