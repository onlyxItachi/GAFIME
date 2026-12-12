"""Run one Linux compile_discovery workload in a fresh installed process."""

import argparse
from hashlib import sha256
import json
import resource
from time import perf_counter_ns

import numpy as np
import polars as pl

from gafime import ComputeBudget, EngineConfig
from gafime.recipes import FeatureRecipe, FeatureTerm, compile_discovery


def measure(rows, precision):
    x = np.arange(rows) % 16 - 8
    table = pl.DataFrame({"x": x, "z": (x + 9) % 7, "t": x * x})
    recipes = [
        FeatureRecipe((FeatureTerm("x", "leaky_relu", parameter=i / 64),))
        for i in range(1, 46)
    ]
    recipes.extend(
        [
            FeatureRecipe((FeatureTerm("x", "sqrt"),)),
            FeatureRecipe(
                (FeatureTerm("x", center=True), FeatureTerm("z")), ("multiply",)
            ),
            FeatureRecipe((FeatureTerm("x", "square"),)),
        ]
    )
    config = EngineConfig(
        backend="core",
        precision=precision,
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(max_comb_size=1),
    )
    budget = rows * len(recipes) * (8 if precision == "fp64" else 4)
    times = []
    expected = None
    for _ in range(5):
        start = perf_counter_ns()
        selected = compile_discovery(
            [table],
            "t",
            ["x", "z"],
            recipes,
            config=config,
            projection_bytes=budget,
            input_format="paired_arrow",
        )
        times.append(perf_counter_ns() - start)
        with selected:
            report = selected.artifact.analyze()
            if (
                selected.rejected != ((45, 0),)
                or len(report.interactions) != 47
                or report.interactions.top_k(1, "pearson")[0].combo != (46,)
            ):
                raise RuntimeError("unexpected declaration identity or ranking")
            result = [
                selected.declaration_indices,
                selected.rejected,
                [fit.to_json() for fit in selected.fitted],
                [
                    (record.combo, record.metrics["pearson"].hex())
                    for record in report.interactions
                ],
            ]
            actual = sha256(json.dumps(result).encode()).hexdigest()
            if expected is not None and actual != expected:
                raise RuntimeError("unstable discovery result")
            expected = actual
    return {
        "rows": rows,
        "precision": precision,
        "projection_bytes": budget,
        "first_ns": times[0],
        "warm_ns": times[1:],
        "control_sha256": expected,
        "process_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("fp32", "mixed", "fp64"))
    parser.add_argument("rows", type=int, choices=(257, 131079))
    args = parser.parse_args()
    print(json.dumps(measure(args.rows, args.precision)))
