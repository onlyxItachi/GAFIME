"""Measure installed Core maxT and verify all null draws outside the clocks.

Run with python -I from outside the checkout. Use this same runner for both
wheels, alternating fresh processes. Each line is one complete case. RSS is
the process high water mark in KiB on Linux, including prior cases. Use one
case per process to compare memory. The source argument comes from the build
receipt. The script verifies installed bytes and records the supplied identity.

Compare matching cases by inputs, output, replaced, counters and oracle before
comparing medians. The warm samples follow a first call and one warmup. The
optional resident clock includes acquisition and content hashing. Its first
call can encounter earlier cases in the same process. Counters refer to the
public metric and candidate-table counters. Eligibility models draw order
storage on the candidate branch. Neither measures internal order hits.

For a short check use --rows 128 --shape fixed screen missing partial overflow
--metrics rank mi joint --draws 1 --repeats 1 --resident. To exercise the
joint budget boundary, compare --precision mixed --shape fixed --metrics joint
--draws 32 at --rows 58254 and --rows 58255 in separate processes.

Use --bootstrap 1 for overflow with --metrics all. The public stability API
rejects nonfinite bootstrap summaries. For expected covariance failures the
oracle records NaN coordinates in the observed table and the rows corresponding
to the checked counts. The raw table digest still covers every score byte.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import re
import resource
import runpy
from statistics import median
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py


HELPER = "705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd"
RANK, MI = "spearman", "mutual_info"
METRICS = {
    "rank": (RANK,),
    "mi": (MI,),
    "joint": (RANK, MI),
    "all": (MI, RANK, "pearson", "r2"),
    "fixed-mi": (MI,),
    "fixed-joint": (RANK, MI),
    "pearson": ("pearson",),
}
SHAPES = ("fixed", "screen", "ties", "missing", "partial", "overflow")
SEED = 201


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity(args):
    require(sys.flags.isolated and sys.platform == "linux", "use Linux python -I")
    require(not os.getenv("GAFIME_V1_BOUNDARY_MODULE"), "unexpected boundary override")
    native = Path(gafime_py.__file__).resolve()
    require(native.is_relative_to(Path(sys.prefix).resolve()), "wrong environment")
    helper = Path(__file__).resolve().with_name("time_core_statistics.py")
    require(sha256(helper.read_bytes()).hexdigest() == HELPER, "unexpected helper")
    tools = runpy.run_path(str(helper))
    digest = tools["digest"]
    with ZipFile(args.wheel) as wheel:
        names = {
            p for p in wheel.namelist() if p.startswith("gafime/") and p.endswith(".py")
        }
        require("gafime/__init__.py" in names, "missing package")
        for name in names | {f"gafime/{native.name}"}:
            installed = (native.parent.parent / name).resolve(strict=True)
            require(installed.is_relative_to(native.parent), "unexpected package path")
            require(
                installed.read_bytes() == wheel.read(name), f"wheel mismatch {name}"
            )
    return tools, dict(
        source=args.source,
        wheel=digest(args.wheel.read_bytes()),
        extension=digest(native.read_bytes()),
        runner=digest(Path(__file__).read_bytes()),
        helper=HELPER,
        cpu=sorted(os.sched_getaffinity(0)),
        pid=os.getpid(),
        python=sys.version.split()[0],
        numpy=np.__version__,
        reverse=args.reverse,
        rayon=os.getenv("RAYON_NUM_THREADS"),
        cache_size=os.getenv("GAFIME_V1_ANALYZE_CACHE_SIZE"),
    )


def shuffled(y, index):
    # Independent copy of the public seeded Fisher-Yates schedule.
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15

    def next_word(state):
        state = (state + step) & mask
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return state, z ^ (z >> 31)

    _, state = next_word(SEED ^ (0xA5A5A5A5 * step) ^ (index * 0xD1B54A32D192ED03))
    values = y.copy()
    for i in range(len(values) - 1, 0, -1):
        state, word = next_word(state)
        j = word % (i + 1)
        values[i], values[j] = values[j], values[i]
    return values


def fixture(rows, profile, shape):
    rng = np.random.default_rng(SEED)
    dtype = np.float64 if profile == "fp64" else np.float32
    width = 4 if shape == "overflow" else 6
    x = rng.standard_normal((rows, width)).astype(dtype)
    y = (rng.standard_normal(rows) + x[:, 0] * x[:, 1] / 4).astype(dtype)
    if shape == "ties":
        x = rng.integers(-3, 4, (rows, width)).astype(dtype)
        y = rng.integers(-5, 6, rows).astype(dtype)
        y[::11], y[1::11] = -0.0, 0.0
    elif shape == "missing":
        y[::31], y[1::43] = np.nan, np.inf
    elif shape == "partial":
        # Unary-only. Some candidates have complete populations, others
        # omit one row, crossing the four-bin cutoff at 128 rows.
        x[0, 1], x[1, 3] = np.inf, np.nan
    elif shape == "overflow":
        # Opposite extremes cancel before summing subsequent rows. The pair
        # overflows only on these two rows. All four features reach screening.
        huge = dtype(2.0 ** (515 if profile == "fp64" else 68))
        x[0, :2], x[1, :2] = huge, -huge
    return x, y


def snapshot(report, config, width, shape):
    raw, dims = report.interactions.metric_snapshot()
    require(
        report.backend.selected_backend == "core"
        and not report.backend.is_gpu
        and report.backend.effective_precision == config.precision
        and dims == (width, len(config.metric_names))
        and raw.format == ("f" if config.precision == "fp32" else "d"),
        "unexpected execution scope",
    )
    table = np.asarray(raw).reshape(dims)
    if shape != "overflow":
        require(np.isfinite(table).all(), "nonfinite score")
        return table

    # All four columns survive screening, but their order can change per draw.
    # One extreme column overflows the covariance in its own reduction width.
    # Two overflow the pointwise product instead, so those rows are filtered.
    # Mixed widens the moments, preserving every remaining covariance.
    rows = list(report.interactions)
    combos = [tuple(sorted(row.combo)) for row in rows]
    family = {c for k in (1, 2) for c in itertools.combinations(range(4), k)}
    require(len(rows) == width and set(combos) == family, "wrong overflow family")
    expected_nan = np.zeros_like(table, dtype=bool)
    for i, (row, combo) in enumerate(zip(rows, combos)):
        require(set(row.metrics) == set(config.metric_names), "wrong metric fields")
        require(
            row.precision_diagnostics_available
            and not row.source_nonfinite
            and row.interaction_overflow_rows == (2 if combo == (0, 1) else 0),
            "wrong overflow diagnosis",
        )
        if config.precision != "mixed" and len({0, 1}.intersection(combo)) == 1:
            expected_nan[i] = [m in ("pearson", "r2") for m in config.metric_names]
    public = [[row.metrics[m] for m in config.metric_names] for row in rows]
    require(
        not np.isinf(table).any()
        and np.array_equal(np.isnan(table), expected_nan)
        and np.array_equal(table, public, equal_nan=True),
        "wrong overflow score classification",
    )
    return table


def report_key(report, table, tools):
    if np.isnan(table).any():
        # Only validated interaction NaNs get a JSON tag. The pinned helper
        # still rejects nonfinite p-values, stability or other report fields.
        rows = [
            replace(
                row,
                metrics={
                    m: "NaN" if np.isnan(v) else v for m, v in row.metrics.items()
                },
            )
            for row in report.interactions
        ]
        report = replace(report, interactions=rows)
    return tools["report_key"](report)


def verify_draws(config, x, y, observed, width, shape, digest):
    # A separate no-significance handle re-screens against every shuffled y.
    # Reduce all its candidates, including those absent from the observed plan.
    if config.permutation_tests == 0:
        return None
    metrics = config.metric_names
    signed = [m in ("pearson", RANK) for m in metrics]

    def strengths(report):
        table = snapshot(report, config, width, shape)
        values = np.where(signed, np.abs(table), table)
        values[~np.isfinite(table)] = -np.inf
        return values

    scores = strengths(observed)
    # The public significance shortlist omits all-nonfinite rows. A retained
    # nonfinite metric has strength -inf, so every draw counts against it.
    selected = np.flatnonzero(np.isfinite(scores).any(axis=1)).tolist()
    control = GafimeEngine(replace(config, permutation_tests=0, num_repeats=1))
    handle = control.compile(x, y)
    maxima = []
    try:
        for i in range(config.permutation_tests):
            handle.update_target(shuffled(y, i))
            maxima.append(strengths(handle.analyze()).max(axis=0))
    finally:
        handle.close()
    maxima = np.asarray(maxima)
    counts = (maxima[:, None, :] >= scores[selected]).sum(axis=0)
    expected = (counts + 1).astype(scores.dtype) / scores.dtype.type(len(maxima) + 1)
    ids = [row.candidate_id for row in observed.interactions]
    require(len(set(ids)) == width, "duplicate candidate")
    by_id = {ids[i]: k for k, i in enumerate(selected)}
    require(
        len(observed.permutations) == len(selected)
        and {p.candidate_id for p in observed.permutations} == set(by_id),
        "wrong permutation shortlist",
    )
    for row in observed.permutations:
        k = by_id[row.candidate_id]
        i = selected[k]
        require(row.combo == observed.interactions[i].combo, "wrong candidate")
        require(set(row.p_values) == set(metrics), "wrong permutation fields")
        for j, name in enumerate(metrics):
            require(
                row.p_values[name] == float(expected[k, j]), f"maxT mismatch {i} {name}"
            )
    passed = expected <= scores.dtype.type(config.permutation_p_threshold)
    if config.num_repeats > 1:
        # For a joint decision the reported stability and recomputed p-value
        # must pass on the same cell. This does not reconstruct bootstrap draws.
        stable = {r.candidate_id: r for r in observed.stability}
        require(
            len(observed.stability) == len(selected) and stable.keys() == by_id.keys(),
            "wrong stability shortlist",
        )
        limit = scores.dtype.type(config.stability_std_threshold)
        for k, i in enumerate(selected):
            row = stable[ids[i]]
            require(row.combo == observed.interactions[i].combo, "wrong stability row")
            for j, name in enumerate(metrics):
                passed[k, j] &= (
                    np.isfinite(scores[i, j])
                    and scores[i, j] != 0
                    and row.metrics_mean[name] != 0
                    and row.metrics_std[name] <= limit
                )
    require(
        observed.decision.signal_detected == bool(passed.any()),
        "wrong permutation decision",
    )
    oracle = dict(
        maxima=digest(maxima.data), counts=counts.tolist(), checked=expected.size
    )
    if not np.isfinite(scores).all():
        oracle.update(
            nan_scores=np.argwhere(~np.isfinite(scores)).tolist(),
            selected_rows=selected,
        )
    return oracle


def measure(args, tools, profile, shape, label):
    digest = tools["digest"]
    metrics = METRICS[label]
    x, y = fixture(args.rows, profile, shape)
    screen = shape not in ("fixed", "partial")
    width = x.shape[1] + (6 if screen else 0)
    config = EngineConfig(
        backend="core",
        precision=profile,
        metric_names=metrics,
        permutation_tests=args.draws,
        num_repeats=args.bootstrap,
        significance_top_n=width,
        random_seed=SEED,
        mi_bins=96,
        mi_approximate=label.startswith("fixed-"),
        budget=ComputeBudget(
            max_comb_size=2 if screen else 1,
            max_combinations_per_k=6,
            top_features_for_higher_k=4,
            keep_in_vram=False,
        ),
    )
    case = [profile, shape, label, args.rows, args.draws, args.bootstrap]

    def key(report):
        table = snapshot(report, config, width, shape)
        selected = int(np.isfinite(table).any(axis=1).sum())
        require(
            len(report.permutations) == (selected if args.draws else 0)
            and len(report.stability) == (selected if args.bootstrap > 1 else 0),
            "missing or unexpected significance",
        )
        return [
            digest(table.data),
            report_key(report, table, tools),
            digest(json.dumps(report.warnings, allow_nan=False).encode()),
        ]

    engine = GafimeEngine(config)
    inputs = [digest(x.data), digest(y.data)]
    start = perf_counter_ns()
    eager = engine.analyze(x, y)
    eager_ns = perf_counter_ns() - start
    expected = key(eager)
    start = perf_counter_ns()
    handle = engine.compile(x, y)
    compile_ns = perf_counter_ns() - start
    other = np.ascontiguousarray(y[::-1])
    try:
        result = tools["measure"](case, handle.analyze, key, args.repeats)
        require(result["output"] == expected, "compiled/eager mismatch")
        result["counters"] = [
            handle.continuous_metric_cache_hits,
            handle.continuous_metric_cache_builds,
            handle.candidate_table_cache_hits,
        ]
        start = perf_counter_ns()
        handle.update_target(other)
        result["replace_ns"] = perf_counter_ns() - start
        start = perf_counter_ns()
        changed = handle.analyze()
        result["after_replace_ns"] = perf_counter_ns() - start
        result["replaced"] = key(changed)
        require(
            result["replaced"] == key(engine.analyze(x, other)), "wrong replacement"
        )
        handle.update_target(y)
        require(key(handle.analyze()) == expected, "wrong restored target")
    finally:
        handle.close()

    if args.resident:
        cached = GafimeEngine(
            replace(config, budget=replace(config.budget, keep_in_vram=True))
        )
        mutable = y.copy()
        resident = tools["measure"](
            case, lambda: cached.analyze(x, mutable), key, args.repeats
        )
        require(resident["output"] == expected, "resident mismatch")
        mutable[:] = other
        start = perf_counter_ns()
        changed = cached.analyze(x, mutable)
        resident["after_mutation_ns"] = perf_counter_ns() - start
        require(key(changed) == result["replaced"], "resident mutation mismatch")
        mutable[:] = y
        require(
            key(cached.analyze(x, mutable)) == expected, "resident restore mismatch"
        )
        result["resident"] = resident

    # The eligibility bound is a source calculation, not a hit counter.
    rank_bytes = (4 if profile == "fp32" else 8) if RANK in metrics else 0
    label_bytes = int(MI in metrics and not config.mi_approximate)
    axis_bytes = (rank_bytes + label_bytes) * args.rows
    slots = min(args.draws, 32)
    require(inputs == [digest(x.data), digest(y.data)], "inputs mutated")
    return dict(
        **result,
        warm_median_ns=median(result["ns"]),
        inputs=inputs,
        metrics=metrics,
        family=width,
        eager_ns=eager_ns,
        compile_ns=compile_ns,
        axis_bytes=axis_bytes,
        eligible=0 < slots * axis_bytes <= 16 * 1024 * 1024 and shape != "missing",
        oracle=verify_draws(config, x, y, eager, width, shape, digest),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="commit SHA recorded at wheel build")
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--precision", choices=("fp32", "mixed", "fp64"), nargs="+", default=["mixed"]
    )
    parser.add_argument("--rows", type=int, default=1025)
    parser.add_argument(
        "--shape", choices=SHAPES, nargs="+", default=["fixed", "screen", "missing"]
    )
    parser.add_argument(
        "--metrics",
        choices=METRICS,
        nargs="+",
        default=["rank", "mi", "joint", "fixed-mi", "pearson"],
    )
    parser.add_argument(
        "--draws", type=int, choices=(0, 1, 3, 7, 15, 31, 32, 33), default=3
    )
    parser.add_argument("--bootstrap", type=int, choices=(1, 3), default=1)
    parser.add_argument("--repeats", type=int, choices=(1, 3, 5, 7), default=3)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--resident", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.source) or not 64 <= args.rows <= 131079:
        parser.error("expected a full commit identity and 64..131079 rows")
    if args.resident and int(os.getenv("GAFIME_V1_ANALYZE_CACHE_SIZE", "1")) < 1:
        parser.error("resident control requires enabled cache")
    for values in (args.precision, args.shape, args.metrics):
        if len(set(values)) != len(values):
            parser.error("duplicate cases")
    tools, provenance = identity(args)
    cases = list(itertools.product(args.precision, args.shape, args.metrics))
    for case in reversed(cases) if args.reverse else cases:
        result = measure(args, tools, *case)
        require(sorted(os.sched_getaffinity(0)) == provenance["cpu"], "affinity drift")
        print(json.dumps(dict(**provenance, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
