"""Independent score oracle for partial and complete short covariance blocks."""

from itertools import combinations
import math
import os

import numpy as np
import pytest


def _orthogonal_candidates(rows, dtype):
    # Seven independent signs on every complete group of 128 rows. Each
    # unary and pair product is centered, unit variance and orthogonal to
    # the others. Pad with zeros excluded by the target's finite mask.
    valid = rows // 128 * 128
    x = np.zeros((rows, 7), dtype=dtype)
    x[:valid] = np.where(np.arange(valid)[:, None] & (1 << np.arange(7)), -1, 1)
    keys = [key for k in (1, 2) for key in combinations(range(7), k)]
    # The peak is exactly 512, so even the scaled route has dyadic inputs.
    weights = dict(zip(keys, [*range(1, 28), 134], strict=True))
    y = sum(weight * x[:, key].prod(axis=1) for key, weight in weights.items())
    y[valid:] = np.nan
    norm = math.sqrt(sum(weight**2 for weight in weights.values()))
    return x, y, {key: weight / norm for key, weight in weights.items()}


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize(
    ("rows", "pairs", "graph"),
    [
        (129, 7, False),
        (256, 8, False),
        (256, 9, True),
        (255, 16, False),
        (256, 17, True),
        (257, 17, False),  # Block-wide reduction just past the cutoff.
    ],
)
def test_short_covariance_lane_ownership(backend, precision, rows, pairs, graph):
    if not os.environ.get(f"GAFIME_{backend.upper()}_V1_LIB"):
        pytest.skip(f"{backend} payload unavailable")
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine

    x, y, expected = _orthogonal_candidates(
        rows, np.float64 if precision == "fp64" else np.float32
    )
    # Pair descriptors force the generic route even on fully finite inputs.
    # Graph requests place them after the seven unary descriptors.
    budget = ComputeBudget(
        max_comb_size=2, max_combinations_per_k=pairs, top_features_for_higher_k=7
    )
    engine = GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            budget=budget,
            metric_names=("pearson", "r2"),
            random_seed=201,
            permutation_tests=0,
            num_repeats=1,
        )
    )
    handle = engine.compile(x, y, flags=CompileFlags(graph=graph))

    def check(sign):
        report = handle.analyze()
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        actual = {}
        for item in report.interactions:
            key = tuple(sorted(item.combo))
            assert key not in actual
            score = sign * expected[key]
            actual[key] = item.metrics["pearson"], item.metrics["r2"]
            tolerance = 1e-6 if precision == "fp32" else 1e-12
            assert actual[key] == pytest.approx((score, score**2), rel=tolerance)
        assert sum(len(key) == 1 for key in actual) == 7
        assert len(actual) == 7 + pairs
        return actual

    try:
        original = check(1)
        assert check(1) == original
        handle.update_target(np.ldexp(-y, 600 if precision == "fp64" else 64))
        assert check(-1).keys() == original.keys()
        handle.update_target(y)
        assert check(1) == original
    finally:
        handle.close()
