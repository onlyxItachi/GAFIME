"""Time installed Core report return and top_k in separate clocks.

Use the same script and affinity in fresh alternating wheel processes. The
selection clocks stop at API return, including Python result construction.
A native ranked_indices call includes making its Python list. No clock
includes checking the result or traversing the lazy interaction rows.

--cutoffs adds K=63, 64, 65 and population minus one to the historical
1, 50, half and full controls. Use --reverse in both processes of a
reversed pair to reverse workload, query and API order. Compare cells by
shape, precision, metric, direction and K, independently of traversal.
"""

import argparse
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

SHAPES = ("pairs", "ties", "increasing")
PROFILES = ("fp32", "mixed", "fp64")


def digest(data):
    return sha256(data).hexdigest()


def inputs(shape, width, precision):
    # Keep the same number of candidate rows across shapes. Increasing
    # unary correlations exercise repeated replacement at the cutoff.
    dtype = np.float64 if precision == "fp64" else np.float32
    target = np.tile([-1, -1, 1, 1], 4).astype(dtype)
    if shape == "increasing":
        count = width * (width + 1) // 2
        other = np.tile([-1, 1, -1, 1], 4)
        weights = np.arange(1, count + 1) / count
        features = other[:, None] + target[:, None] * weights
    elif shape == "ties":
        features = np.tile(target[:, None], (1, width))
    else:
        features = np.random.default_rng(203).integers(
            -128, 129, size=(len(target), width)
        )
    return features.astype(dtype), target


def reference(scores, ids, metric_index, descending):
    # Independent full sort of the public score snapshot. Widen only for
    # comparison after the chosen result precision has rounded each score.
    keys = []
    for row, (p, r2) in enumerate(scores.tolist()):
        metrics = (abs(p), r2) if metric_index is None else ((p, r2)[metric_index],)
        score = max((x for x in metrics if math.isfinite(x)), default=None)
        if score is not None:
            keys.append((-score if descending else score, ids[row], row))
    return tuple(row for _, _, row in sorted(keys))


def times(call, key, expected, repeats):
    elapsed = []
    for i in range(repeats + 1):
        start = perf_counter_ns()
        result = call()
        ns = perf_counter_ns() - start
        if key(result) != expected:
            raise RuntimeError(
                "report changed or selected indices disagree with full sort"
            )
        del result
        if i:
            elapsed.append(ns)
    return elapsed


def measure(shape, precision, width, repeats, *, cutoffs=False, reverse=False):
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

    features, target = inputs(shape, width, precision)
    count = width * (width + 1) // 2
    metrics = ("pearson", "r2")
    engine = GafimeEngine(
        EngineConfig(
            backend="core",
            precision=precision,
            metric_names=metrics,
            permutation_tests=0,
            num_repeats=1,
            random_seed=201,
            budget=ComputeBudget(
                max_comb_size=1 if shape == "increasing" else 2,
                max_combinations_per_k=count,
                top_features_for_higher_k=width,
            ),
        )
    )
    start = perf_counter_ns()
    handle = engine.compile(features, target)
    compile_ns = perf_counter_ns() - start
    try:
        start = perf_counter_ns()
        report = handle.analyze()
        first_ns = perf_counter_ns() - start

        def snapshot(result):
            buf, dimensions = result.interactions.metric_snapshot()
            if (
                result.backend.selected_backend != "core"
                or result.backend.effective_precision != precision
                or dimensions != (count, len(metrics))
                or buf.format != ("f" if precision == "fp32" else "d")
            ):
                raise RuntimeError("unexpected report route, shape or precision")
            return buf

        score_hash = digest(snapshot(report))
        del report
        analyze_ns = times(
            handle.analyze, lambda r: digest(snapshot(r)), score_hash, repeats
        )
        report = handle.analyze()
        scores = snapshot(report)
        if digest(scores) != score_hash:
            raise RuntimeError("selection report changed")
        view = report.interactions
        native = view.native_handle
        ids = tuple(native.candidate_id(i) for i in range(count))
        if ids != tuple(range(count)):
            raise RuntimeError("unexpected candidate identity or source order")
        table = np.asarray(scores).reshape(count, len(metrics))
        if shape == "increasing" and not np.all(np.diff(table[:, 0]) > 0):
            raise RuntimeError("expected strictly increasing unary scores")
        if shape == "ties" and not (
            np.all(table[:width] == 1) and np.all(table[width:] == 0)
        ):
            raise RuntimeError("expected two disjoint runs of tied scores")
        limits = (1, 50, count // 2, count)
        if cutoffs:
            limits = (1, 50, 63, 64, 65, count // 2, count - 1, count)
        queries = ((None, True), (0, False))
        if reverse:
            limits, queries = limits[::-1], queries[::-1]
        selection = []
        for metric_index, descending in queries:
            metric = None if metric_index is None else metrics[metric_index]
            order = reference(table, ids, metric_index, descending)
            if (
                view.ranked(metric_name=metric, descending=descending).native_indices
                != order
            ):
                raise RuntimeError("unbounded ranking disagrees with full sort")
            for k in limits:
                prefix = order[:k]
                public = partial(
                    view.top_k, k, metric_name=metric, descending=descending
                )
                raw = partial(
                    native.ranked_indices,
                    metric_index=metric_index,
                    descending=descending,
                    limit=k,
                )
                clocks = (
                    ("public_ns", public, lambda v: v.native_indices),
                    ("native_ns", raw, tuple),
                )
                samples = {
                    name: times(call, key, prefix, repeats)
                    for name, call, key in (clocks[::-1] if reverse else clocks)
                }
                selection.append(
                    dict(
                        k=k,
                        metric=metric,
                        descending=descending,
                        indices=digest(np.asarray(prefix, dtype="<u8").tobytes()),
                        **samples,
                    )
                )
        return dict(
            shape=shape,
            precision=precision,
            width=width,
            candidates=count,
            inputs=digest(features.tobytes() + target.tobytes()),
            scores=score_hash,
            compile_ns=compile_ns,
            first_ns=first_ns,
            analyze_ns=analyze_ns,
            selection=selection,
        )
    finally:
        handle.close()


def main():
    from gafime import gafime_py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="full source commit for this installed wheel")
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--precision", nargs="+", choices=PROFILES, default=["mixed"])
    parser.add_argument("--shape", nargs="+", choices=SHAPES, default=SHAPES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cutoffs", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.source) or args.repeats < 1:
        parser.error("need a full commit identity and positive repeats")
    if not 16 <= args.width <= 512:
        parser.error(
            "use width 16..512 for distinct limits and a bounded quadratic baseline"
        )
    native = Path(gafime_py.__file__).resolve()
    if not native.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("expected an installed module")
    with ZipFile(args.wheel) as wheel:
        if native.read_bytes() != wheel.read(f"gafime/{native.name}"):
            raise RuntimeError("wheel extension mismatch")
    identity = dict(
        source=args.source,
        wheel=digest(args.wheel.read_bytes()),
        extension=digest(native.read_bytes()),
        runner=digest(Path(__file__).read_bytes()),
        python=sys.version.split()[0],
        numpy=np.__version__,
        cpu=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        rayon=os.environ.get("RAYON_NUM_THREADS"),
        cutoffs=args.cutoffs,
        reverse=args.reverse,
    )
    workloads = [(p, s) for p in args.precision for s in args.shape]
    for precision, shape in reversed(workloads) if args.reverse else workloads:
        result = measure(
            shape,
            precision,
            args.width,
            args.repeats,
            cutoffs=args.cutoffs,
            reverse=args.reverse,
        )
        print(json.dumps(dict(**identity, **result)), flush=True)


if __name__ == "__main__":
    main()
