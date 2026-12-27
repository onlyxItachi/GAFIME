"""Independent score oracle for partial and complete short covariance blocks."""

from itertools import combinations
import math
import os

import numpy as np
import pytest


def _orthogonal_candidates(rows, pairs, dtype):
    # Walsh signs multiply by XOR of their masks. All unary and pair masks
    # are distinct and nonzero, so the columns and products are orthogonal.
    # The four extra masks give 66 pairs in a period of just 256 rows.
    if pairs == 1:
        masks = [1, 2]
        coefficients = [1, 2, 5]
    elif pairs <= 6:
        # Keeping seven unary descriptors would raise the per-arity budget
        # to seven and miss the last unpacked HIP pair chunk.
        masks = [1, 2, 4, 8]
        coefficients = [*range(1, 10), 19]
    elif pairs <= 21:
        masks = [1 << bit for bit in range(7)]
        coefficients = [*range(1, 28), 134]
    else:
        masks = [1 << bit for bit in range(8)] + [0x0F, 0x33, 0x55, 0x96]
        coefficients = [*range(14, 91), 92]
    period = 1 << max(masks).bit_length()
    valid = rows // period * period
    assert valid > 0
    x = np.zeros((rows, len(masks)), dtype=dtype)
    for column, mask in enumerate(masks):
        x[:valid, column] = [(-1) ** (row & mask).bit_count() for row in range(valid)]
    keys = [key for k in (1, 2) for key in combinations(range(len(masks)), k)]
    # All weights differ and sum to a power of two. The peak occurs at
    # row zero, so the scaled route still receives exact dyadic inputs.
    weights = dict(zip(keys, coefficients, strict=True))
    y = sum(weight * x[:, key].prod(axis=1) for key, weight in weights.items())
    y[valid:] = np.nan
    norm = math.sqrt(sum(weight**2 for weight in weights.values()))
    return x, y, {key: weight / norm for key, weight in weights.items()}


@pytest.mark.parametrize(
    ("rows", "pairs"),
    [
        (8, 1),
        (129, 7),
        (256, 6),
        (256, 7),
        (256, 38),
        (256, 39),
        (257, 6),
        (257, 7),
        (257, 65),
    ],
)
def test_short_covariance_oracle(rows, pairs):
    x, y, expected = _orthogonal_candidates(rows, pairs, np.float32)
    columns = x.shape[1]
    assert min(math.comb(columns, 2), max(columns, pairs)) == pairs
    valid = np.isfinite(y)
    candidates = np.stack([x[valid][:, key].prod(axis=1) for key in expected])
    np.testing.assert_array_equal(candidates.sum(axis=1), 0)
    np.testing.assert_array_equal(
        candidates @ candidates.T, valid.sum() * np.eye(len(expected))
    )
    assert len(set(expected.values())) == len(expected)
    assert math.frexp(float(y[valid].max()))[0] == 0.5
    for values, score in zip(candidates, expected.values(), strict=True):
        assert np.corrcoef(values, y[valid])[0, 1] == pytest.approx(score, abs=1e-14)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize(
    ("rows", "pairs", "graph"),
    [
        (8, 1, True),
        (256, 1, False),
        (256, 6, False),
        (256, 6, True),
        (256, 7, False),
        (256, 7, True),
        (129, 7, False),
        (256, 8, False),
        (256, 9, True),
        (255, 16, False),
        (256, 17, True),
        (256, 31, True),
        (256, 32, False),
        (256, 33, True),
        (256, 38, True),  # A six-lane tail remains part of a packed chunk.
        (256, 39, True),
        (256, 63, False),
        (256, 64, True),
        (256, 65, False),
        # One missing target leaves 256 pairs of finite values. The row
        # cutoff still uses the entire input and requires a block reduction.
        (257, 6, True),
        (257, 7, True),
        (257, 17, False),
        (257, 65, True),
    ],
)
def test_short_covariance_lane_ownership(backend, precision, rows, pairs, graph):
    if not os.environ.get(f"GAFIME_{backend.upper()}_V1_LIB"):
        pytest.skip(f"{backend} payload unavailable")
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine

    x, y, expected = _orthogonal_candidates(
        rows, pairs, np.float64 if precision == "fp64" else np.float32
    )
    # Pair descriptors force the generic route even on fully finite inputs.
    # Graph requests place them after the unary descriptors.
    columns = x.shape[1]
    budget = ComputeBudget(
        max_comb_size=2,
        max_combinations_per_k=max(columns, pairs),
        top_features_for_higher_k=columns,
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
        assert handle.graph_replayed is graph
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
        assert sum(len(key) == 1 for key in actual) == columns
        assert len(actual) == columns + pairs
        return actual

    try:
        original = check(1)
        assert check(1) == original
        handle.update_target(np.ldexp(-y, 600 if precision == "fp64" else 64))
        assert not handle.graph_replayed
        assert check(-1).keys() == original.keys()
        handle.update_target(y)
        assert not handle.graph_replayed
        assert check(1) == original
    finally:
        handle.close()
