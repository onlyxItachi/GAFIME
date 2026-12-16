"""Untimed installed adaptive MI controls for target generation changes."""

import json
import numpy as np
from gafime.recipes import FeatureRecipe, FeatureTerm, compile_recipes


def main():
    index = np.arange(131_079, dtype=np.float64)
    for profile in ("fp32", "mixed", "fp64"):
        for bins in (17, 65537):
            x = ((index * 71) % bins) / 256
            with compile_recipes(
                x.reshape(-1, 1),
                x,
                ["x"],
                [FeatureRecipe((FeatureTerm("x"),))],
                precision=profile,
                metrics=("mutual_info",),
                mi_bins=96,
            ) as compiled:
                dependence = compiled.analyze()[0].scores[0][1]
                compiled.replace_target(np.ones_like(x))
                constant = compiled.analyze()[0].scores[0][1]
                compiled.replace_target(x)
                restored = compiled.analyze()[0].scores[0][1]
                if not (
                    dependence > 0
                    and constant.hex() == (0.0).hex()
                    and restored.hex() == dependence.hex()
                ):
                    raise RuntimeError("invalid MI across target generations")
                print(
                    json.dumps(
                        [
                            profile,
                            bins,
                            dependence.hex(),
                            constant.hex(),
                            restored.hex(),
                        ]
                    )
                )


if __name__ == "__main__":
    main()
