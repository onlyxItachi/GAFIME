"""Observe the installed Linux FP64 Pearson permutation path on a fixed family.

No tolerance and no alternative estimator. The model and comparison run offline.
The prefix sweep recovers one decision bit per null using public outputs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine, gafime_py

SHAPES = (9, 15, 20, 255, 256, 257, 511, 512, 513, 517, 1023, 1024, 1025)
SWEEP = (9, 20, 511, 517)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identities(backend):
    prefix = Path(sys.prefix).resolve()
    core = Path(gafime_py.__file__).resolve()
    if not core.is_relative_to(prefix):
        raise RuntimeError("use an installed wheel")
    result = {core.name: sha(core)}
    if backend != "core":
        filename = f"libgafime_{backend}.so"
        paths = {
            Path(row.split(maxsplit=5)[5]).resolve()
            for row in Path("/proc/self/maps").read_text().splitlines()
            if row.endswith("/" + filename)
        }
        if len(paths) != 1 or not next(iter(paths)).is_relative_to(prefix):
            raise RuntimeError("expected exactly one installed backend library")
        result[filename] = sha(paths.pop())
    return result


def engine(backend, draws):
    return GafimeEngine(
        EngineConfig(
            backend=backend,
            precision="fp64",
            metric_names=("pearson",),
            permutation_tests=draws,
            num_repeats=1,
            random_seed=201,
            significance_top_n=3,
            budget=ComputeBudget(
                max_comb_size=1,
                max_combinations_per_k=3,
                top_features_for_higher_k=0,
                keep_in_vram=False,
            ),
        )
    )


def measure(report, backend, draws):
    if (
        report.backend.selected_backend != backend
        or report.backend.effective_precision != "fp64"
    ):
        raise RuntimeError("route mismatch")
    obs = {r.combo: r.metrics["pearson"] for r in report.interactions}
    p = {r.combo: r.p_values["pearson"] for r in report.permutations}
    if len(report.interactions) != 3 or len(report.permutations) != 3:
        raise RuntimeError("incomplete family")
    score = obs[1,]
    if obs[0,] != 0 or score != -obs[2,] or score <= 0:
        raise RuntimeError("sign control failed")
    value = p[1,]
    hits = round(value * (draws + 1)) - 1
    if (
        p[0,] != 1
        or p[2,] != value
        or not 0 <= hits <= draws
        or value != (hits + 1) / (draws + 1)
    ):
        raise RuntimeError(f"unexpected hit encoding {p} at {draws}")
    if report.decision.signal_detected != (value <= 0.05):
        raise RuntimeError("threshold control failed")
    return dict(
        r=score.hex(), hits=hits, p=value.hex(), signal=report.decision.signal_detected
    )


def check(x, y, backend, draws, sweep):
    api = engine(backend, draws)
    baseline = measure(api.analyze(x, y), backend, draws)
    changed = None
    graphs = (False,) if backend == "core" else (False, True)
    for graph in graphs:
        handle = api.compile(x, y, flags=CompileFlags(graph=graph))
        try:
            for target in (None, None, np.roll(y, -1), y):
                if target is not None:
                    handle.update_target(target)
                observed = measure(handle.analyze(), backend, draws)
                if handle.graph_replayed != graph:
                    raise RuntimeError("graph replay mismatch")
                if target is not None and target is not y:
                    if changed is None:
                        changed = measure(api.analyze(x, target), backend, draws)
                    expected = changed
                else:
                    expected = baseline
                if expected != observed:
                    raise RuntimeError(f"replay mismatch {graph} {expected} {observed}")
        finally:
            handle.close()
    # A cyclic shift keeps feature 1 aligned with a one, preserving the
    # exact contingency table while perturbing the floating-point reduction.
    result = dict(
        rows=len(y), draws=draws, graphs=graphs, observed=baseline, rotated=changed
    )
    if sweep:
        flags = []
        last = 0
        for count in range(1, draws + 1):
            data = measure(engine(backend, count).analyze(x, y), backend, count)
            diff = data["hits"] - last
            if diff not in (0, 1) or data["r"] != baseline["r"]:
                raise RuntimeError("inconsistent fixed-family prefix")
            flags.append(str(diff))
            last = data["hits"]
        if last != baseline["hits"]:
            raise RuntimeError("prefix changed total")
        result["prefix"] = "".join(flags)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="source SHA in wheel build receipt")
    parser.add_argument("backend", choices=["core", "cuda", "rocm"])
    parser.add_argument(
        "--sweep",
        action="store_true",
        required=True,
        help="recover all prefix decisions",
    )
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.source):
        parser.error("provide a full commit identity")
    records = []
    for n in SHAPES:
        i = np.arange(n)
        x = np.column_stack([np.full(n, 5.0), (i == 0) * 1.0, (i == 0) * -1.0])
        y = (i < n // 3) * 1.0
        records.append(check(x, y, args.backend, 15, False))
        if n in SWEEP:
            records.append(check(x, y, args.backend, 25, args.sweep))
    print(
        json.dumps(
            dict(
                source=args.source,
                backend=args.backend,
                libraries=identities(args.backend),
                runner=sha(Path(__file__)),
                python=sys.version.split()[0],
                numpy=np.__version__,
                records=records,
            )
        )
    )


if __name__ == "__main__":
    main()
