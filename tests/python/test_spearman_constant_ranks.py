"""Spearman has zero spread when either axis is tied on all paired rows."""

import os

import numpy as np
import pytest

pytest.importorskip("gafime.gafime_py")
from gafime import ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402


def engine(backend, precision):
    if backend != "core" and not os.environ.get(f"GAFIME_{backend.upper()}_V1_LIB"):
        pytest.skip(f"{backend} payload not configured")
    return GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            metric_names=("spearman",),
            permutation_tests=0,
            num_repeats=1,
            budget=ComputeBudget(
                max_comb_size=1,
                max_combinations_per_k=4,
                top_features_for_higher_k=0,
            ),
        )
    )


def scores(report, backend, precision):
    assert report.backend.selected_backend == backend
    assert report.backend.effective_precision == precision
    values = {r.combo: r.metrics["spearman"] for r in report.interactions}
    assert len(values) == 3
    return [values[i,] for i in range(3)]


@pytest.mark.parametrize(
    ("backend", "precision"),
    [
        (backend, precision)
        for backend in ("core", "cuda", "rocm")
        for precision in ("fp32", "mixed", "fp64")
    ]
    + [("metal", "fp32")],
)
def test_zero_rank_spread_survives_raw_moment_cancellation(backend, precision):
    # At these lengths, (sum rank)^2 for the constant vector is exactly
    # one above its rounded representation. A fused multiply-subtract can
    # manufacture a positive variance, and a perfect spurious correlation.
    api = engine(backend, precision)
    n = 131 if precision == "fp32" else 16_387
    dtype = np.float64 if precision == "fp64" else np.float32
    total = n * (n - 1) // 2
    reduction = np.float32 if precision == "fp32" else np.float64
    assert total**2 - int(reduction(total**2)) == 1
    y = np.arange(n, dtype=dtype) % 2
    x = np.column_stack((np.ones_like(y), y, -y))
    constant = np.ones_like(y)
    handle = api.compile(x, constant)
    try:
        assert scores(handle.analyze(), backend, precision) == [0.0] * 3
        handle.update_target(y)
        zero, same, opposite = scores(handle.analyze(), backend, precision)
        assert zero == 0.0
        # A varying axis with many ties must still enter ordinary scoring.
        assert same > 0.99 and opposite < -0.99
        handle.update_target(constant)
        assert scores(handle.analyze(), backend, precision) == [0.0] * 3
    finally:
        handle.close()


@pytest.mark.parametrize("backend", ["core", "cuda", "rocm", "metal"])
def test_spread_uses_the_candidate_specific_paired_population(backend):
    api = engine(backend, "fp32")
    # X varies only at a row dropped by Y. In the next analysis, Y varies
    # only at a row dropped separately by columns 0 and 1. Column 2 retains
    # variation. Signed zeros share one rank.
    y = np.arange(132, dtype=np.float32) % 2
    x = np.column_stack((np.copysign(np.zeros_like(y), y - 0.5), y, -y))
    x[-1, 0] = 1.0
    y[-1] = np.nan
    zero, same, opposite = scores(api.analyze(x, y), backend, "fp32")
    assert zero == 0.0
    assert same > 0.99 and opposite < -0.99
    y[:] = 0.0
    y[-1] = 1.0
    x[-1, :2] = np.nan
    x[:, 2] = y
    first, second, same = scores(api.analyze(x, y), backend, "fp32")
    assert first == second == 0.0
    assert same > 0.99
