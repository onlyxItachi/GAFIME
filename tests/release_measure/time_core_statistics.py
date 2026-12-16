"""Installed Core rank and MI comparison. Emit repeat times and output identities.

Use the same script for every isolated wheel. Alternate fresh process order.
Each analysis clock ends at public return, excluding validation and lazy
report traversal. Record setup, first analysis and replacement separately.
"""

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py
from gafime.recipes import FeatureRecipe, FeatureTerm, compile_recipes, score_recipes

PROFILES = ("fp32", "mixed", "fp64")
SHAPES = ("scrambled", "ties", "skew", "sorted", "square", "constant")
MI = "mutual_info"
RHO = "spearman"
PAIRS = ((MI,), (RHO,), (RHO, MI))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(n, shape):
    i = np.arange(n, dtype=np.int64)
    x = ((i * 17389) % 65537 - 32768) / 256
    if shape == "ties":
        x = ((i * 7) % 17 - 8) / 8
    elif shape == "skew":
        x = np.where(i % 31 == 0, x, np.where(i % 2 == 0, 0.0, -0.0))
    elif shape == "sorted":
        x.sort()
    elif shape == "constant":
        x.fill(1.0)
    signal = x * x if shape == "square" else x
    y = signal + (i * 103 % 257) / 1024
    return x[:, None], y


def measure(case, call, key, repeats):
    # Drop measurement-owned references between calls. An ordinary handle
    # may still dispose of its previous report while replacing it.
    first = perf_counter_ns()
    result = call()
    first_ns = perf_counter_ns() - first
    reference = key(result)
    del result
    times = []
    for step in range(repeats + 1):
        start = perf_counter_ns()
        result = call()
        elapsed = perf_counter_ns() - start
        if key(result) != reference:
            raise RuntimeError(f"unstable result {case}")
        del result
        if step:
            times.append(elapsed)
    return dict(case=case, output=reference, first_ns=first_ns, ns=times)


def recipe_key(scores, *, precision, metrics):
    (score,) = scores
    if (
        score.invalid_row is not None
        or score.fitted is None
        or score.fitted.precision != precision
        or tuple(k for k, _ in score.scores) != metrics
        or not all(math.isfinite(v) for _, v in score.scores)
    ):
        raise RuntimeError("invalid recipe")
    return [[k, v.hex()] for k, v in score.scores]


def report_key(report):
    if report.backend.selected_backend != "core":
        raise RuntimeError("backend mismatch")
    # Include order, diagnostics, stable candidate IDs, bootstrap and maxT.
    fields = [
        list(report.interactions),
        list(report.stability),
        list(report.permutations),
        report.decision,
        report.backend.effective_precision,
    ]
    return digest(json.dumps(fields, default=vars, allow_nan=False).encode())


def run(n, precision, args, identity):
    for shape in SHAPES:
        if args.focus and shape != args.focus:
            continue
        x, y = inputs(n, shape)
        recipe = FeatureRecipe(
            (FeatureTerm("x", "square" if shape == "square" else "identity"),)
        )
        for metrics in PAIRS:
            spec = dict(precision=precision, metrics=metrics, mi_bins=96)
            case = ["recipe", n, shape, precision, list(metrics)]
            start = perf_counter_ns()
            compiled = compile_recipes(x, y, ["x"], [recipe], **spec)
            compile_ns = perf_counter_ns() - start
            with compiled as handle:
                key = partial(recipe_key, precision=precision, metrics=metrics)
                result = measure(case, handle.analyze, key, args.repeats)
                replaced = np.ascontiguousarray(y[::-1])
                result["compile_ns"] = compile_ns
                start = perf_counter_ns()
                handle.replace_target(replaced)
                result["replace_ns"] = perf_counter_ns() - start
                start = perf_counter_ns()
                changed = handle.analyze()
                result["after_replace_ns"] = perf_counter_ns() - start
                result["replaced"] = key(changed)
                if result["replaced"] != key(
                    score_recipes(x, replaced, ["x"], [recipe], **spec)
                ):
                    raise RuntimeError("target replacement mismatch")
                handle.replace_target(y)
                if key(handle.analyze()) != result["output"]:
                    raise RuntimeError("target restore mismatch")
            print(json.dumps(dict(**identity, **result)), flush=True)
    if args.focus:
        return
    # Six surfaced candidates, including centered pairs. Fixed-size resampling
    # coverage is separate from the full-row, no-resample comparison.
    x, y = inputs(n, "scrambled")
    features = np.column_stack([x, inputs(n, "ties")[0], inputs(n, "skew")[0]])
    for approximate in (False, True):
        for resample in (False, True) if n <= 8192 else (False,):
            cfg = EngineConfig(
                backend="core",
                precision=precision,
                metric_names=(MI, RHO, "pearson", "r2"),
                permutation_tests=5 if resample else 0,
                num_repeats=3 if resample else 1,
                random_seed=201,
                significance_top_n=6,
                mi_approximate=approximate,
                budget=ComputeBudget(
                    max_comb_size=2,
                    max_combinations_per_k=3,
                    top_features_for_higher_k=3,
                ),
            )
            engine = GafimeEngine(cfg)
            expected = engine.analyze(features, y)
            if (
                len(expected.interactions) != 6
                or expected.backend.effective_precision != precision
            ):
                raise RuntimeError("ordinary scope mismatch")
            if resample and (
                len(expected.stability) != 6 or len(expected.permutations) != 6
            ):
                raise RuntimeError("missing resamples")
            case = [
                "ordinary",
                n,
                "approx" if approximate else "adaptive",
                precision,
                resample,
            ]
            start = perf_counter_ns()
            handle = engine.compile(features, y)
            compile_ns = perf_counter_ns() - start
            try:
                result = measure(case, handle.analyze, report_key, args.repeats)
                result["compile_ns"] = compile_ns
                if result["output"] != report_key(expected):
                    raise RuntimeError("compiled vs eager mismatch")
            finally:
                handle.close()
            print(json.dumps(dict(**identity, **result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="source commit from the wheel build receipt")
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[1025, 8191, 131079])
    parser.add_argument("--precision", choices=PROFILES, nargs="+", default=PROFILES)
    parser.add_argument("--focus", choices=SHAPES)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.source) or args.repeats < 1:
        parser.error("need full commit identity and positive repeats")
    native = Path(gafime_py.__file__).resolve()
    if not native.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("expected an installed module")
    with ZipFile(args.wheel) as wheel:
        if native.read_bytes() != wheel.read(f"gafime/{native.name}"):
            raise RuntimeError("wheel extension mismatch")
    identity = dict(
        source=args.source,
        extension=digest(native.read_bytes()),
        wheel=digest(args.wheel.read_bytes()),
        runner=digest(Path(__file__).read_bytes()),
        cpu=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        rayon=os.environ.get("RAYON_NUM_THREADS"),
        numpy=np.__version__,
        python=sys.version.split()[0],
    )
    for n in args.rows:
        for precision in args.precision:
            run(n, precision, args, identity)


if __name__ == "__main__":
    main()
