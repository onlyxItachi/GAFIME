"""A rounded mean can differ from every element of a constant vector."""

import os

import numpy as np
import pytest

pytest.importorskip("gafime.gafime_py")
from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402


ROUTES = [
    (backend, profile)
    for backend in ("core", "cuda", "rocm")
    for profile in ("fp32", "mixed", "fp64")
] + [("metal", "fp32")]


def engine(backend, precision, *, arity=1, draws=0):
    if backend != "core" and not os.environ.get(f"GAFIME_{backend.upper()}_V1_LIB"):
        pytest.skip(f"{backend} payload unavailable")
    return GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            metric_names=("pearson", "r2"),
            random_seed=201,
            permutation_tests=draws,
            significance_top_n=6,
            num_repeats=1,
            budget=ComputeBudget(
                max_comb_size=arity,
                max_combinations_per_k=6,
                top_features_for_higher_k=3 if arity > 1 else 0,
            ),
        )
    )


def scores(report, backend, precision):
    assert report.backend.selected_backend == backend
    assert report.backend.effective_precision == precision
    return {
        tuple(sorted(item.combo)): tuple(
            item.metrics[metric] for metric in ("pearson", "r2")
        )
        for item in report.interactions
    }


def zero(pair):
    assert pair == (0.0, 0.0)
    assert not any(np.signbit(pair))


@pytest.mark.parametrize(("backend", "precision"), ROUTES)
def test_constant_covariance_rejects_mean_residue_after_replacement(backend, precision):
    api = engine(backend, precision)
    dtype = np.float64 if precision == "fp64" else np.float32
    for n in (7, 257, 8193):
        flat = np.full(n, 0.1, dtype=dtype)
        varying = flat.copy()
        varying[-1] = np.nextafter(varying[-1], dtype(1))
        x = np.column_stack((flat, varying, -varying))
        flags = CompileFlags(graph=n == 8193 and backend in ("cuda", "rocm"))
        h = api.compile(x, flat, flags=flags)
        try:
            original = scores(h.analyze(), backend, precision)
            assert len(original) == 3
            for score in original.values():
                zero(score)
            h.update_target(varying)
            changed = scores(h.analyze(), backend, precision)
            zero(changed[0,])
            # A single one-ULP difference must survive any spread guard.
            assert changed[1,][0] > 0.99 and changed[2,][0] < -0.99
            h.update_target(flat)
            assert scores(h.analyze(), backend, precision) == original
        finally:
            h.close()


@pytest.mark.parametrize(("backend", "precision"), ROUTES)
def test_spread_is_over_exactly_the_rows_finite_on_both_axes(backend, precision):
    api = engine(backend, precision)
    dtype = np.float64 if precision == "fp64" else np.float32
    # All of lane zero can be missing. Each axis can vary only outside the
    # paired population. Invalid entries occur in different source columns.
    for n in (9, 515):
        y = np.full(n, 0.1, dtype=dtype)
        y[0::64] = np.nan
        y[1] = 2.0
        x = np.full((n, 4), 1.1, dtype=dtype)
        x[0::64, 0] = 3.0
        x[1, 1] = np.inf
        x[3, 1] = -2.0
        x[:, 2] = y
        x[::2, 3] = -0.0
        x[1::2, 3] = 0.0
        result = scores(api.analyze(x, y), backend, precision)
        zero(result[0,])
        zero(result[1,])
        zero(result[3,])
        assert result[2,][0] > 0.99


@pytest.mark.parametrize(("backend", "precision"), ROUTES)
def test_constant_materialized_product_and_scaled_target(backend, precision):
    api = engine(backend, precision, arity=2)
    dtype = np.float64 if precision == "fp64" else np.float32
    # Both means are exactly zero. Every pair product is the same 0.1.
    sign = np.tile(np.array([-1, 1], dtype=dtype), 259)
    x = np.column_stack((sign, sign * dtype(0.1)))
    result = scores(api.analyze(x, sign), backend, precision)
    zero(result[0, 1])
    assert result[0,][0] > 0.99 and result[1,][0] > 0.99
    target = np.full_like(sign, np.finfo(dtype).max / dtype(8))
    scaled = scores(api.analyze(x, target), backend, precision)
    assert len(scaled) == 3
    for score in scaled.values():
        zero(score)
