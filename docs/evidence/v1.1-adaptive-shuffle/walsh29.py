"""Compare installed adaptive-screening wheels with the same script and affinity.

Each clock ends at public return. Outside the clocks an integer Pearson oracle
recomputes the observed family and every adaptive maxT null. Alternate fresh
wheel processes. The zero and single permutation cells are controls.
"""

import argparse
from hashlib import sha256
from itertools import combinations, islice
import json
import os
from pathlib import Path
import random
import re
import sys
from time import perf_counter_ns, process_time_ns
import resource
from zipfile import ZipFile

import numpy as np


SEED = (1 << 32) + 7
LIMIT, TOP, SELECTED = 32, 10, 8
PROFILES = ("fp32", "mixed", "fp64")


def digest(data):
    return sha256(data).hexdigest()


def permuted(target, index):
    # Public maxT target schedule, independent of CPython planning draws.
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15

    def mix(state):
        state = (state + step) & mask
        v = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        return state, v ^ (v >> 31)

    _, state = mix(SEED ^ (0xA5A5A5A5 * step) ^ (index * 0xD1B54A32D192ED03))
    y = list(target)
    for i in range(len(y) - 1, 0, -1):
        state, value = mix(state)
        j = value % (i + 1)
        y[i], y[j] = y[j], y[i]
    return y


def workload(width, permutations, backend):
    # Distinct nonzero Walsh columns are balanced signs. A pair is another
    # nonzero column by XOR. Every correlation is an exact integer / 64,
    # with tied unary scores resolved by feature ID on Core.
    signs = np.array(
        [[1 - 2 * ((i & j).bit_count() % 2) for j in range(64)] for i in range(64)],
        dtype=np.int32,
    )
    planner = random.Random(SEED)
    unary = list(range(width))
    if width > LIMIT:
        planner.shuffle(unary)
        del unary[LIMIT:]
    after_unary = planner.getstate()
    # With this input seed and 31 nulls, freezing the observed shortlist
    # or skipping unary draws changes the leading p-value at width 32768.
    rng = random.Random(6)
    codes = np.arange(width) % 63 + 1
    codes[unary] = rng.sample(range(1, 64), LIMIT)
    target = [1, -1] * 32
    rng.shuffle(target)

    def family(y):
        scores = signs.T @ y
        # Core breaks tied strengths by feature, GPU routes keep unary order.
        best = sorted(
            unary, key=lambda i: (-abs(scores[codes[i]]), i if backend == "core" else 0)
        )[:TOP]
        planner.setstate(after_unary)
        planner.shuffle(best)
        result = [((i,), int(scores[codes[i]])) for i in unary]
        for i, j in islice(combinations(best, 2), LIMIT):
            result.append(((i, j), int(scores[codes[i] ^ codes[j]])))
        return result

    nulls = [
        max(abs(score) for _, score in family(permuted(target, i)))
        for i in range(permutations)
    ]
    return signs[:, codes], target, family(target), nulls


def expected(observed, nulls, precision):
    rows = [
        (f"interaction:{i}", combo, score / 64)
        for i, (combo, score) in enumerate(observed)
    ]
    tested = []
    if nulls:
        for i in sorted(range(len(rows)), key=lambda j: -abs(rows[j][2]))[:SELECTED]:
            count = sum(maximum >= abs(observed[i][1]) for maximum in nulls)
            p = (count + 1) / (len(nulls) + 1)
            tested.append(
                (*rows[i][:2], float(np.float32(p)) if precision == "fp32" else p)
            )
    return rows, tested


def measure(inputs, precision, permutations, repeats, backend):
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

    raw, y, observed, maxima = inputs
    dtype = np.float64 if precision == "fp64" else np.float32
    x, y = np.ascontiguousarray(raw, dtype=dtype), np.asarray(y, dtype=dtype)
    nulls = maxima[:permutations]
    oracle = expected(observed, nulls, precision)
    engine = GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            random_seed=SEED,
            metric_names=("pearson",),
            permutation_tests=permutations,
            significance_top_n=SELECTED,
            num_repeats=1,
            budget=ComputeBudget(
                max_comb_size=2,
                max_combinations_per_k=LIMIT,
                top_features_for_higher_k=TOP,
            ),
        )
    )
    start = perf_counter_ns()
    handle = engine.compile(x, y)
    compile_ns = perf_counter_ns() - start
    elapsed, cpu_ns = [], []
    try:
        for _ in range(2 + repeats):
            cpu_start = process_time_ns()
            start = perf_counter_ns()
            result = handle.analyze()
            elapsed.append(perf_counter_ns() - start)
            cpu_ns.append(process_time_ns() - cpu_start)
            if (
                result.backend.selected_backend != backend
                or result.backend.effective_precision != precision
            ):
                raise RuntimeError("unexpected execution route")
            rows = [
                (r.candidate_id, r.combo, r.metrics["pearson"])
                for r in result.interactions
            ]
            tested = [
                (r.candidate_id, r.combo, r.p_values["pearson"])
                for r in result.permutations
            ]
            if (rows, tested) != oracle:
                for name, actual, want in (
                    ("observed", rows, oracle[0]),
                    ("tested", tested, oracle[1]),
                ):
                    if actual != want:
                        raise RuntimeError(
                            (
                                name,
                                len(actual),
                                len(want),
                                next(
                                    ((a, b) for a, b in zip(actual, want) if a != b),
                                    "length",
                                ),
                            )
                        )
            del result
    finally:
        handle.close()
    return dict(
        width=x.shape[1],
        rows=len(y),
        precision=precision,
        permutations=permutations,
        seed=SEED,
        limit=LIMIT,
        top=TOP,
        candidates=len(observed),
        tested=len(oracle[1]),
        inputs=digest(x.tobytes() + y.tobytes()),
        output=digest(json.dumps(oracle).encode()),
        oracle_maxima_times_64=nulls,
        compile_ns=compile_ns,
        cpu_ns=cpu_ns,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        first_ns=elapsed[0],
        warmup_ns=elapsed[1],
        analyze_ns=elapsed[2:],
    )


def main():
    from gafime import gafime_py

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("core", "cuda", "rocm"), required=True)
    parser.add_argument("source", help="full commit from the wheel build receipt")
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--width", type=int, nargs="+", default=[32, 1024, 32768])
    parser.add_argument("--permutations", type=int, nargs="+", default=[0, 1, 31])
    parser.add_argument("--precision", choices=PROFILES, nargs="+", default=["mixed"])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.source) or args.repeats < 1:
        parser.error("need full commit identity and positive repeats")
    if not LIMIT <= min(args.width) <= max(args.width) <= 65536:
        parser.error("fixture requires 32..65536 features")
    if not 0 <= min(args.permutations) <= max(args.permutations) <= 4095:
        parser.error("fixture requires 0..4095 permutations")
    native = Path(gafime_py.__file__).resolve()
    if not native.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("expected an installed module")
    with ZipFile(args.wheel) as wheel:
        if native.read_bytes() != wheel.read(f"gafime/{native.name}"):
            raise RuntimeError("wheel extension mismatch")
    identity = dict(
        source=args.source,
        backend=args.backend,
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
    for width in args.width:
        inputs = workload(width, max(args.permutations), args.backend)
        for precision in args.precision:
            for p in args.permutations:
                result = measure(inputs, precision, p, args.repeats, args.backend)
                maps = Path("/proc/self/maps").read_text().splitlines()
                if not any(s.endswith(" " + str(native)) for s in maps):
                    raise RuntimeError("missing extension")
                if args.backend != "core":
                    lib = Path(
                        os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]
                    ).resolve(strict=True)
                    if not any(s.endswith(" " + str(lib)) for s in maps):
                        raise RuntimeError("missing payload")
                    result["payload"] = digest(lib.read_bytes())
                print(json.dumps(dict(**identity, **result)), flush=True)


if __name__ == "__main__":
    main()
