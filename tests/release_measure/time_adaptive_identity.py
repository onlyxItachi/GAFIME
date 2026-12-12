"""Measure repeated installed Core recipe MI including Python score return."""

import json
from time import perf_counter_ns

import numpy as np

from gafime.recipes import FeatureRecipe, FeatureTerm, compile_recipes


def main():
    rows = 131_079
    i = np.arange(rows, dtype=np.float64)
    y = ((i * 103) % 257) / 64
    for profile in ("fp32", "mixed", "fp64"):
        for shape, x, op in (
            ("continuous", ((i * 71) % 65537) / 256, "identity"),
            ("ties", (i % 17) / 8, "identity"),
            ("constant", np.ones(rows), "identity"),
            ("transform", (i % 17) / 8, "square"),
        ):
            r = FeatureRecipe((FeatureTerm("x", op),))
            with compile_recipes(
                x.reshape(-1, 1),
                y,
                ["x"],
                [r],
                precision=profile,
                metrics=("mutual_info",),
                mi_bins=96,
            ) as handle:
                times = []
                expected = handle.analyze()
                for _ in range(7):
                    start = perf_counter_ns()
                    actual = handle.analyze()
                    times.append(perf_counter_ns() - start)
                    if actual != expected:
                        raise RuntimeError("unstable returned recipe")
                score = expected[0].scores[0][1]
                print(
                    json.dumps(
                        dict(
                            profile=profile,
                            shape=shape,
                            rows=rows,
                            ns=times,
                            score=score.hex(),
                        )
                    )
                )


if __name__ == "__main__":
    main()
