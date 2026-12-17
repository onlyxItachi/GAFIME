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

            def execute():
                report = h.analyze()
                if flags.graph:
                    assert report.interactions.native_handle.graph_replayed
                return scores(report, backend, precision)

            original = execute()
            assert len(original) == 3
            for score in original.values():
                zero(score)
            h.update_target(varying)
            changed = execute()
            assert execute() == changed
            zero(changed[0,])
            # A single one-ULP difference must survive any spread guard.
            assert changed[1,][0] > 0.99 and changed[2,][0] < -0.99
            h.update_target(flat)
            restored = execute()
            assert restored == original
            for score in restored.values():
                zero(score)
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
def test_constant_population_keeps_exact_maxt_ties(backend, precision):
    api = engine(backend, precision, draws=3)
    dtype = np.float64 if precision == "fp64" else np.float32
    for n in (7, 8193):
        y = np.full(n, 0.1, dtype=dtype)
        x = np.broadcast_to(np.array([0.1, -0.1, 1.1], dtype=dtype), (n, 3)).copy()
        report = api.analyze(x, y)
        observed = scores(report, backend, precision)
        assert len(observed) == 3
        for score in observed.values():
            zero(score)
        assert [item.combo for item in report.permutations] == [(0,), (1,), (2,)]
        for item in report.permutations:
            assert dict(item.p_values) == {"pearson": 1.0, "r2": 1.0}
        assert not report.decision.signal_detected


@pytest.mark.parametrize(("backend", "precision"), ROUTES)
def test_zero_and_one_finite_pairs(backend, precision):
    api = engine(backend, precision)
    dtype = np.float64 if precision == "fp64" else np.float32
    for n in (11, 517):
        y = np.arange(n, dtype=dtype)
        y[::2] = np.nan
        x = np.column_stack((y, y, y))
        x[::2, :2] = 1.0
        x[1::2, :2] = np.nan
        x[-2, 1] = 0.1
        result = scores(api.analyze(x, y), backend, precision)
        zero(result[0,])
        zero(result[1,])
        assert result[2,][0] > 0.99


@pytest.mark.parametrize("backend", ["core", "cuda", "rocm", "metal"])
def test_zero_axis_cannot_hide_opposite_fp32_overflow(backend):
    api = engine(backend, "fp32")
    # The zero axis selects unscaled execution. The other variance
    # overflows even though both inputs and their means are finite.
    for n in (14, 518):
        y = np.zeros(n, dtype=np.float32)
        huge = np.tile(np.array([-1e20, 1e20], dtype=np.float32), n // 2)
        x = np.column_stack((huge, np.arange(n, dtype=np.float32)))
        result = scores(api.analyze(x, y), backend, "fp32")
        assert np.isnan(result[0,]).all()
        zero(result[1,])
        swapped = scores(api.analyze(np.zeros_like(x), huge), backend, "fp32")
        assert len(swapped) == 2
        for score in swapped.values():
            assert np.isnan(score).all()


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
    for length in (14, sign.size):
        target = np.full(length, np.finfo(dtype).max / dtype(8), dtype=dtype)
        scaled = scores(api.analyze(x[:length], target), backend, precision)
        assert len(scaled) == 3
        for score in scaled.values():
            zero(score)
