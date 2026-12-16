"""One installed Linux Core significance measurement per fresh process.

Run this script outside the importable checkout using the wheel environment's
python -I. RSS is the whole process high water mark, including input generation,
report hashing, compilation and repeated analyses. It is not allocator usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
from time import perf_counter_ns

import numpy as np

from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(args):
    if sys.platform != "linux" or not re.fullmatch("[0-9a-f]{40}", args.source):
        raise ValueError(
            "requires Linux and the full source revision of the installed wheel"
        )
    native = Path(gafime_py.__file__).resolve()
    if not native.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("expected a wheel installed in this interpreter's environment")
    n = args.rows
    if not 8 <= n <= 1 << 20:
        raise ValueError("fixture row count out of range")
    rng = np.random.default_rng(201)
    d = args.columns
    if n * d > 1 << 22:
        raise ValueError("fixture exceeds element limit")
    k = args.arity
    if k > 1 and d != 8:
        raise ValueError("interaction fixture uses exactly eight features")
    if args.binary:
        x = rng.integers(0, 2, (n, d), dtype=np.uint8).astype(np.float64)
        y = rng.integers(0, 2, n, dtype=np.uint8).astype(np.float64)
        x[:, 0] = y
        x[:, 1] = 1 - y
        x[:, 2] = 0
        x[0, 2] = -0.0
        # A nontrivial maximum for each permutation is still required.
        if args.binary == "interior":
            x[-1, -1] = 0.5
    else:
        x = rng.standard_normal((n, d))
        y = rng.standard_normal(n) + 0.125 * x[:, 0]
    width = sum(math.comb(d, i) for i in range(1, k + 1))
    selected = min(width, args.top)
    engine = GafimeEngine(
        EngineConfig(
            backend="core",
            precision=args.precision,
            metric_names=("pearson",),
            num_repeats=args.bootstrap,
            permutation_tests=args.permutations,
            significance_top_n=selected,
            random_seed=201,
            budget=ComputeBudget(
                max_comb_size=k,
                max_combinations_per_k=max(d, math.comb(d, k)),
                top_features_for_higher_k=d,
            ),
        )
    )

    def key(report):
        if (
            report.backend.selected_backend != "core"
            or report.backend.effective_precision != args.precision
            or len(report.interactions) != width
            or len(report.permutations) != (selected if args.permutations else 0)
            or len(report.stability) != (selected if args.bootstrap > 1 else 0)
        ):
            raise RuntimeError("incorrect execution scope")
        values = [
            list(report.interactions),
            list(report.permutations),
            list(report.stability),
            report.decision,
        ]
        return digest(
            json.dumps(values, default=vars, allow_nan=False, sort_keys=True).encode()
        )

    entry = dict(
        **vars(args),
        runner=digest(Path(__file__).read_bytes()),
        native=digest(native.read_bytes()),
        cpu=sorted(os.sched_getaffinity(0)),
        rayon=os.environ.get("RAYON_NUM_THREADS"),
        python=sys.version.split()[0],
        numpy=np.__version__,
        x=digest(x.data),
        y=digest(y.data),
        family=width,
        selected=selected,
    )
    entry["initial_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = perf_counter_ns()
    eager = engine.analyze(x, y)
    entry["eager_ns"] = perf_counter_ns() - start
    entry["output"] = key(eager)
    del eager
    entry["eager_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = perf_counter_ns()
    handle = engine.compile(x, y)
    entry["compile_ns"] = perf_counter_ns() - start
    timings = []
    try:
        for _ in range(2 + args.samples):
            start = perf_counter_ns()
            report = handle.analyze()
            timings.append(perf_counter_ns() - start)
            if key(report) != entry["output"]:
                raise RuntimeError("compiled/eager report divergence")
            del report
    finally:
        handle.close()
    entry["first_ns"], entry["warmup_ns"], *entry["ns"] = timings
    entry["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(entry))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--rows", type=int, default=131079)
    parser.add_argument("--columns", type=int, choices=(4, 8, 32, 64, 128), default=8)
    parser.add_argument("--arity", type=int, choices=(1, 3), default=3)
    parser.add_argument("--binary", choices=("bits", "interior"))
    parser.add_argument(
        "--precision", choices=("fp32", "mixed", "fp64"), default="fp64"
    )
    parser.add_argument(
        "--permutations", type=int, choices=(0, 1, 3, 7, 15, 31), default=1
    )
    parser.add_argument("--bootstrap", type=int, choices=(1, 3), default=1)
    parser.add_argument("--top", type=int, choices=(3, 8, 48, 80), default=80)
    parser.add_argument("--samples", type=int, choices=(1, 3, 5, 9), default=3)
    run(parser.parse_args())
