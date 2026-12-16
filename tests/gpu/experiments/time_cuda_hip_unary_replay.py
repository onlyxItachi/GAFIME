"""Time a complete synchronous fitted replay with an explicitly selected DSO."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from gafime import EngineConfig, GafimeEngine
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cuda", "rocm"])
    args = parser.parse_args()
    backend = args.backend
    library = Path(os.environ[f"GAFIME_{backend.upper()}_V1_LIB"])
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    for rows in (65_539, 4_194_307):
        indices = np.arange(rows, dtype=np.int32)
        x = ((indices * 73) % 4093 - 2046).astype(np.float32) / 256
        target = (indices % 31).astype(np.float32)
        for precision in ("fp32", "mixed", "fp64"):
            cfg = EngineConfig(
                backend=backend,
                precision=precision,
                metric_names=("pearson",),
                permutation_tests=0,
                num_repeats=1,
            )
            artifact = GafimeEngine(cfg).compile(x.reshape(-1, 1), target, ["x"])
            try:
                if artifact.native_handle.selected_backend != backend:
                    raise RuntimeError("backend mismatch")
                for op in ("square", "softplus"):
                    recipe = FeatureRecipe((FeatureTerm("x", op, center=True),))
                    fitted = FittedRecipe(recipe, (0.125,), precision=precision)
                    apply = fitted.apply_to_compiled
                    reference = apply(artifact)
                    if len(reference) != rows * (8 if precision == "fp64" else 4):
                        raise ValueError("unexpected output width")
                    timings = []
                    for step in range(13):
                        start = perf_counter_ns()
                        value = apply(artifact)
                        elapsed = perf_counter_ns() - start
                        if value != reference:
                            raise ValueError("inconsistent resident replay bytes")
                        del value
                        if step:
                            timings.append(elapsed)
                    result = dict(
                        backend=backend,
                        payload=digest,
                        rows=rows,
                        precision=precision,
                        op=op,
                        ns=timings,
                        sha256=hashlib.sha256(reference).hexdigest(),
                    )
                    print(json.dumps(result), flush=True)
            finally:
                artifact.close()


if __name__ == "__main__":
    main()
