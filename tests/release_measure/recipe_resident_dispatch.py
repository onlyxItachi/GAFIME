"""Time installed Core replay and compiled scoring. Run each wheel separately."""

import argparse
import hashlib
import json
import os
import platform
from time import perf_counter_ns

import numpy as np

from gafime import EngineConfig, GafimeEngine
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe, compile_recipes


def measure(call, repeat):
    expected = call()
    assert expected == call()
    times = []
    for _ in range(repeat):
        start = perf_counter_ns()
        actual = call()
        times.append(perf_counter_ns() - start)
        if actual != expected:
            raise ValueError("inconsistent replay")
    payload = expected if isinstance(expected, bytes) else repr(expected).encode()
    return dict(sha256=hashlib.sha256(payload).hexdigest(), ns=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=131072)
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    if not 8 <= args.rows <= 10_000_000 or not 1 <= args.repeat <= 100:
        parser.error("invalid row or repetition count")
    x = np.arange(args.rows, dtype=np.float64)
    X = ((x % 1024 - 511) / 128).reshape(-1, 1)
    target = x % 87 - 43
    for profile in ("fp32", "mixed", "fp64"):
        config = EngineConfig(
            backend="core", precision=profile, metric_names=("pearson",)
        )
        artifact = GafimeEngine(config).compile(X, target, ["x"])
        try:
            for op in ("square", "softplus", "negate"):
                recipe = FeatureRecipe((FeatureTerm("x", op),))
                fitted = FittedRecipe(recipe, (None,), precision=profile)
                with compile_recipes(
                    X, target, ["x"], [recipe], metrics=("pearson",), precision=profile
                ) as compiled:
                    item = {
                        "rows": args.rows,
                        "profile": profile,
                        "op": op,
                        "python": platform.python_version(),
                        "affinity": sorted(os.sched_getaffinity(0)),
                        "replay": measure(
                            lambda: fitted.apply_to_compiled(artifact), args.repeat
                        ),
                        "scoring": measure(compiled.analyze, args.repeat),
                    }
                    print(json.dumps(item), flush=True)
        finally:
            artifact.close()


if __name__ == "__main__":
    main()
