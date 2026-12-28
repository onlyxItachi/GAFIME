"""Independent score oracle for partial and complete short covariance blocks."""

from itertools import combinations
import math
import os

import numpy as np
import pytest


def _require_payload(backend):
    # In required mode let the explicit backend resolve an installed wheel
    # even when no path was exported. Discovery and runtime errors must fail.
    if os.environ.get("GAFIME_REQUIRE_SHORT_COVARIANCE") == "1":
        return
    if not os.environ.get(f"GAFIME_{backend.upper()}_V1_LIB"):
        pytest.skip(f"{backend} payload unavailable")


def _replace_and_check(handle, target, check, sign, graph):
    handle.update_target(target)
    assert not handle.graph_replayed
    scores = check(sign)
    if graph:
        # The flag confirms execution, not whether a graph was recaptured.
        assert check(sign) == scores
    return scores


def _orthogonal_candidates(rows, width, dtype, max_arity):
    # Walsh signs multiply by XOR of their masks. All unary and pair masks
    # are distinct and nonzero, so the columns and products are orthogonal.
    # The four extra masks give 66 pairs in a period of just 256 rows.
    if max_arity > 2:
        # Eight signs give 56, 70 and 56 choices at arities 3, 4 and 5.
        # Cap the descriptor count independently of the number of signs.
        # The oracle includes products outside the requested arity cap.
        assert width in (6, 7, 32, 33)
        masks = [1 << bit for bit in range(min(8, width))]
        size = 1 << len(masks)
        coefficients = [*range(1, size - 1), 3 * size // 2 - 1]
    elif width == 1:
        masks = [1, 2]
        coefficients = [1, 2, 5]
    elif width <= 6:
        # Keeping seven unary descriptors would raise the per-arity budget
        # and miss the last unpacked HIP mixed/FP64 pair chunk.
        masks = [1, 2, 4, 8]
        coefficients = [*range(1, 10), 19]
    elif width <= 21:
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
    arities = range(1, len(masks) + 1) if max_arity > 2 else (1, 2)
    keys = [key for k in arities for key in combinations(range(len(masks)), k)]
    if max_arity > 2 and len(masks) == 8:
        # Assign weights by Walsh mask. The transform of the mask number
        # and the extra 128 on mask 255 are both multiples of 128, keeping
        # the serial FP32 sum of squares exact despite the larger weights.
        keys.sort(key=lambda key: sum(masks[i] for i in key))
    # All weights differ and sum to a power of two. The peak occurs at
    # row zero, so the scaled route still receives exact dyadic inputs.
    weights = dict(zip(keys, coefficients, strict=True))
    y = sum(weight * x[:, key].prod(axis=1) for key, weight in weights.items())
    y[valid:] = np.nan
    norm = math.sqrt(sum(weight**2 for weight in weights.values()))
    return x, y, {key: weight / norm for key, weight in weights.items()}


@pytest.mark.parametrize(
    ("rows", "width", "max_arity"),
    [
        (8, 1, 2),
        (129, 7, 2),
        (256, 6, 2),
        (256, 7, 2),
        (256, 38, 2),
        (256, 39, 2),
        (257, 6, 2),
        (257, 7, 2),
        (257, 65, 2),
        (65, 6, 5),
        (129, 7, 5),
        (256, 32, 5),
        (256, 33, 5),
    ],
)
def test_short_covariance_oracle(rows, width, max_arity):
    x, y, expected = _orthogonal_candidates(rows, width, np.float32, max_arity)
    columns = x.shape[1]
    assert min(math.comb(columns, max_arity), max(columns, width)) == width
    valid = np.isfinite(y)
    if max_arity > 2:
        assert all(math.comb(columns, k) >= width for k in (3, 4, 5))
        assert np.add.accumulate(y[valid] ** 2)[-1] == np.sum(
            y[valid] ** 2, dtype=np.float64
        )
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
    ("rows", "width", "graph", "max_arity"),
    [
        (8, 1, False, 2),
        (8, 1, True, 2),
        (256, 1, False, 2),
        (256, 6, False, 2),
        (256, 6, True, 2),
        (256, 7, False, 2),
        (256, 7, True, 2),
        (129, 7, False, 2),
        (256, 8, False, 2),
        (256, 9, True, 2),
        (255, 16, False, 2),
        (256, 17, True, 2),
        # The pair chunk alone sets the width. CUDA and HIP FP32 pack
        # above 32, so 33 leaves a single lane in the second block.
        (256, 31, True, 2),
        (256, 32, False, 2),
        (256, 32, True, 2),
        (256, 33, False, 2),
        (256, 33, True, 2),
        (256, 38, True, 2),  # A six-lane tail remains part of a packed chunk.
        (256, 39, True, 2),
        (256, 63, False, 2),
        (256, 64, True, 2),
        (256, 65, False, 2),
        # One missing target leaves 256 pairs of finite values. The row
        # cutoff still uses the entire input and requires a block reduction.
        (257, 6, True, 2),
        (257, 7, True, 2),
        (257, 17, False, 2),
        (257, 32, True, 2),
        (257, 33, True, 2),
        (257, 65, True, 2),
        # At each arity through five, six and seven candidates straddle
        # the HIP mixed/FP64 threshold. ABI 1.1 caps arity at five.
        (65, 6, False, 5),
        (65, 6, True, 5),
        (129, 7, False, 5),
        (129, 7, True, 5),
        # Eight unary and 28 pair descriptors. The three higher arities
        # each reach the requested width on both sides of the cutoff.
        (256, 32, True, 5),
        (256, 33, False, 5),
    ],
)
def test_short_covariance_lane_ownership(
    backend, precision, rows, width, graph, max_arity
):
    _require_payload(backend)
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine

    x, y, expected = _orthogonal_candidates(
        rows, width, np.float64 if precision == "fp64" else np.float32, max_arity
    )
    # Pair descriptors force the generic route even on fully finite inputs.
    # Graph requests place them after the unary descriptors.
    columns = x.shape[1]
    # Keep the graph replay control separate from permutation target swaps.
    draws = 3 if rows == 8 and not graph else 0
    budget = ComputeBudget(
        max_comb_size=max_arity,
        max_combinations_per_k=max(columns, width),
        top_features_for_higher_k=columns,
    )
    engine = GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            budget=budget,
            metric_names=("pearson", "r2"),
            random_seed=201,
            permutation_tests=draws,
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
        for arity in range(1, max_arity + 1):
            count = min(math.comb(columns, arity), budget.max_combinations_per_k)
            assert sum(len(key) == arity for key in actual) == count
        assert all(len(key) <= max_arity for key in actual)
        if draws:
            # Seed 201 gives maximum absolute dot products 40, 12, 24
            # against observed 8, 16, 40. All norms agree across draws.
            # The first null ties the pair, even after signed rescaling.
            p = {(0,): 1.0, (1,): 0.75, (0, 1): 0.5}
            assert len(report.permutations) == len(p)
            assert {
                tuple(sorted(item.combo)): item.p_values for item in report.permutations
            } == {key: {"pearson": value, "r2": value} for key, value in p.items()}
        return actual

    try:
        original = check(1)
        assert check(1) == original
        scaled = np.ldexp(-y, 600 if precision == "fp64" else 64)
        assert (
            _replace_and_check(handle, scaled, check, -1, graph).keys()
            == original.keys()
        )
        assert _replace_and_check(handle, y, check, 1, graph) == original
    finally:
        handle.close()


def _masked_spread_inputs(rows, columns, dtype):
    # Seven copies of 0.1 leave a mean residue in serial fp32 and fp64.
    # Both axes also vary outside the intersection of their finite rows.
    flat = np.full(rows, np.nan, dtype=dtype)
    flat[:8] = 0.1
    flat[9] = -2
    # Put the sole variation in the second stripe of the 257-row control.
    tip = 6 if rows == 10 else 256
    flat[tip], flat[6] = flat[6], flat[tip]
    varying = flat.copy()
    varying[tip] = np.nextafter(flat[tip], dtype(1))
    directions = np.resize([1, 0, -1], columns)
    directions[-2] = 0  # A constant next to the last active lane.
    if directions[-1] == 0:
        directions[-1] = -1
    x = np.repeat(flat[:, None], columns, axis=1)
    x[tip, directions != 0] = varying[tip]
    x[:, directions < 0] *= -1
    # Neighboring lanes keep different rows, including different anchors.
    x[0, ::2] = np.nan
    x[7, 1::2] = np.nan
    x[8] = 3
    x[9] = np.nan
    return x, flat, varying, directions


_MASKED_SHAPES = [(10, 6), (10, 7), (10, 32), (10, 33), (257, 7)]


@pytest.mark.parametrize(("rows", "columns"), _MASKED_SHAPES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_masked_spread_fixture(rows, columns, dtype):
    x, flat, varying, directions = _masked_spread_inputs(rows, columns, dtype)
    paired = np.isfinite(x) & np.isfinite(varying[:, None])
    assert (paired.sum(axis=0) == 7).all() and not paired[8:10].any()
    assert (paired[0] != paired[7]).all()
    assert np.isfinite(x[8]).all() and np.isfinite(flat[9])
    assert np.add.accumulate(flat[paired[:, 0]])[-1] / dtype(7) != flat[0]
    assert directions[-1] != 0
    for column, direction in enumerate(directions):
        mask = paired[:, column]
        assert np.ptp(flat[mask]) == 0
        assert np.ptp(varying[mask]) == np.spacing(flat[0])
        expected = flat[mask] if direction == 0 else direction * varying[mask]
        np.testing.assert_array_equal(x[mask, column], expected)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize(("rows", "columns"), _MASKED_SHAPES)
@pytest.mark.parametrize("graph", [False, True])
def test_short_covariance_masked_spread(backend, precision, rows, columns, graph):
    _require_payload(backend)
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine

    dtype = np.float64 if precision == "fp64" else np.float32
    x, flat, varying, directions = _masked_spread_inputs(rows, columns, dtype)
    engine = GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            budget=ComputeBudget(
                max_comb_size=1,
                max_combinations_per_k=columns,
                top_features_for_higher_k=0,
            ),
            metric_names=("pearson", "r2"),
            random_seed=201,
            permutation_tests=0,
            num_repeats=1,
        )
    )
    # Missing rows force generic covariance even for a unary candidate.
    handle = engine.compile(x, varying, flags=CompileFlags(graph=graph))

    def check(sign):
        report = handle.analyze()
        assert handle.graph_replayed is graph
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        actual = {}
        for item in report.interactions:
            (column,) = item.combo
            assert column not in actual
            pair = item.metrics["pearson"], item.metrics["r2"]
            actual[column] = pair
            expected = sign * directions[column]
            if expected == 0:
                assert pair == (0.0, 0.0) and not np.signbit(pair).any()
            else:
                # On the paired rows the two varying axes agree up to sign
                # and a power of two, including in the scaled scorer.
                tolerance = 1e-6 if precision == "fp32" else 1e-12
                assert pair == pytest.approx((expected, 1.0), rel=tolerance)
        assert set(actual) == set(range(columns))
        return actual

    try:
        original = check(1)
        assert check(1) == original
        _replace_and_check(handle, flat, check, 0, graph)
        scaled = np.ldexp(-varying, 600 if precision == "fp64" else 64)
        _replace_and_check(handle, scaled, check, -1, graph)
        assert _replace_and_check(handle, varying, check, 1, graph) == original
    finally:
        handle.close()
