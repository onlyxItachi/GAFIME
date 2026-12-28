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
        (257, 33, 5),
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
        # The pair chunk alone sets the width. Its 33rd candidate crosses
        # the HIP FP32 and CUDA mixed/FP64 cutoffs regardless of unary count.
        (256, 31, True, 2),
        (256, 32, False, 2),
        (256, 32, True, 2),
        (256, 33, False, 2),
        (256, 33, True, 2),
        (256, 38, True, 2),  # A six-lane HIP tail stays in its packed chunk.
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
        # each reach the requested width on both sides of 32/33.
        (256, 32, True, 5),
        (256, 33, False, 5),
        (257, 33, True, 5),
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
    # Adaptive search re-screens each null. The fixed-family graph and
    # permutation controls below exercise a separate significance path.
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


# Seed 201, fixed-family draws 0..2. Each pair gives the new positions
# of rows n-1 and 0 under the CUDA ABI 1.1 or Rust Fisher-Yates schedule.
# Only these rows carry nonzero target values.
_NULL_POSITIONS = {
    ("cuda", 33): ((28, 25), (29, 12), (1, 27)),
    ("rocm", 33): ((30, 15), (11, 21), (29, 7)),
    ("cuda", 256): ((154, 50), (202, 221), (241, 52)),
    ("rocm", 256): ((88, 128), (53, 125), (111, 53)),
    ("cuda", 257): ((206, 26), (191, 248), (122, 5)),
    ("rocm", 257): ((120, 249), (173, 60), (123, 104)),
}


# The Walsh construction above supplies at most 66 distinct pairs.
# Sparse unary axes let the two hidden null winners sit at the far end
# of a wider generic chunk. Vary row count independently of width.
_CUDA_FP32_MAX_T = [
    (256, 128, True),
    (256, 129, True),
    (256, 129, False),
    (256, 256, True),
    (256, 257, True),
    (257, 129, True),
]

# First widths using 8, 16 and 32 threads for each accumulation type.
# The first null winner occupies the only live lane in the last block.
# Split eager and graph coverage across the two double-accumulation profiles.
_CUDA_WIDE_MAX_T = [
    (precision, columns, graph)
    for precision, widths, graph in (
        ("fp32", (513, 1025, 2049), True),
        ("mixed", (129, 257, 513), False),
        ("fp64", (129, 257, 513), True),
    )
    for columns in widths
]


def _max_t_inputs(backend, rows, columns, dtype):
    positions = ((rows - 1, 0), *_NULL_POSITIONS[backend, rows])
    targets = np.zeros((4, rows), dtype=dtype)
    for target, pair in zip(targets, positions, strict=True):
        target[list(pair)] = (1, -1)
    spare = np.flatnonzero(~targets.any(axis=0))
    x = np.zeros((rows, columns), dtype=dtype)
    x[:, 0], x[:, 1] = targets[0], -targets[0]
    x[[rows - 1, spare[0]], 2] = (1, -1)
    for j, (i, k) in enumerate(combinations(spare[1:-1], 2), start=3):
        if j == columns - 2:
            break
        x[[i, k], j] = (1, -1)
    # Only these two unreported candidates reach a nonzero null score.
    x[[positions[2][1], spare[0]], -2] = (1, -1)
    x[:, -1] = -targets[1]
    # Drop a zero pair in every column to force generic CUDA covariance.
    x[spare[-1]] = np.nan
    return x, targets


def test_short_covariance_max_t_oracle():
    shapes = {(backend, rows, 33) for backend, rows in _NULL_POSITIONS}
    shapes.update(("cuda", rows, columns) for rows, columns, _ in _CUDA_FP32_MAX_T)
    shapes.update(("cuda", 256, columns) for _, columns, _ in _CUDA_WIDE_MAX_T)
    for backend, rows, columns in sorted(shapes):
        expected = np.zeros((4, columns))
        expected[0, :3] = (1, -1, 0.5)
        expected[1, -1], expected[2, -2] = -1, -0.5
        x, targets = _max_t_inputs(backend, rows, columns, np.float32)
        valid = np.isfinite(x[:, 0])
        assert valid.sum() == rows - 1 and not np.isfinite(x[~valid]).any()
        # Every paired vector has mean zero and squared norm two.
        axes = np.vstack((x[valid].T, targets[:, valid]))
        assert (axes.sum(axis=1) == 0).all() and ((axes**2).sum(axis=1) == 2).all()
        np.testing.assert_array_equal(targets[:, valid] @ x[valid] / 2, expected)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize(
    ("rows", "graph"), [(33, True), (256, False), (256, True), (257, True)]
)
def test_short_covariance_max_t(backend, precision, rows, graph):
    _check_short_covariance_max_t(backend, precision, rows, 33, graph)


@pytest.mark.parametrize(("rows", "columns", "graph"), _CUDA_FP32_MAX_T)
def test_short_covariance_cuda_fp32_max_t_cutoff(rows, columns, graph):
    _check_short_covariance_max_t("cuda", "fp32", rows, columns, graph)


@pytest.mark.parametrize(("precision", "columns", "graph"), _CUDA_WIDE_MAX_T)
def test_short_covariance_cuda_wide_max_t_tail(precision, columns, graph):
    _check_short_covariance_max_t("cuda", precision, 256, columns, graph)


def _check_short_covariance_max_t(backend, precision, rows, columns, graph):
    _require_payload(backend)
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine

    x, targets = _max_t_inputs(
        backend, rows, columns, np.float64 if precision == "fp64" else np.float32
    )
    budget = ComputeBudget(
        max_comb_size=1, max_combinations_per_k=columns, top_features_for_higher_k=0
    )

    def compile_for(draws):
        config = EngineConfig(
            backend=backend,
            precision=precision,
            budget=budget,
            metric_names=("pearson", "r2"),
            random_seed=201,
            permutation_tests=draws,
            significance_top_n=3,
            num_repeats=1,
        )
        return GafimeEngine(config).compile(
            x, targets[0], flags=CompileFlags(graph=graph)
        )

    def read(handle, draws):
        report = handle.analyze()
        assert handle.graph_replayed is graph
        assert report.interactions.native_handle.graph_replayed is graph
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        assert report.config.permutation_tests == draws
        assert len(report.permutations) == (3 if draws else 0)
        scores = {}
        for row in report.interactions:
            (j,) = row.combo
            assert j not in scores and row.source_nonfinite
            assert (
                row.precision_diagnostics_available
                and row.interaction_overflow_rows == 0
            )
            scores[j] = (row.metrics["pearson"], row.metrics["r2"])
        # With no truncation the planner emits the unary descriptors in order.
        assert list(scores) == list(range(columns))
        return scores, {p.combo: p.p_values for p in report.permutations}

    # The graph flag confirms observed scoring. CUDA can also graph its
    # fixed null loop. ROCm uses Rust-orchestrated ranked calls for maxT.
    handle = compile_for(3)
    try:
        observed, public = read(handle, 3)
        assert read(handle, 3) == (observed, public)  # Original target restored.
    finally:
        handle.close()
    assert {j: s for j, s in observed.items() if s != (0, 0)} == {
        0: (1, 1),
        1: (-1, 1),
        2: (0.5, 0.25),
    }

    # Reconstruct each null via the public target replacement path. Check
    # signed raw equalities before testing the inclusive family-wise count.
    handle = compile_for(0)
    nulls = []
    try:
        assert read(handle, 0) == (observed, {})
        for target in targets[1:]:
            handle.update_target(target)
            values, p = read(handle, 0)
            assert not p
            nulls.append({j: s for j, s in values.items() if s != (0, 0)})
        handle.update_target(targets[0])
        assert read(handle, 0) == (observed, {})
    finally:
        handle.close()
    assert nulls == [
        {columns - 1: observed[1]},
        {columns - 2: (-observed[2][0], observed[2][1])},
        {},
    ]
    assert public == {
        (0,): {"pearson": 0.5, "r2": 0.5},
        (1,): {"pearson": 0.5, "r2": 0.5},
        (2,): {"pearson": 0.75, "r2": 0.75},
    }


def _masked_spread_inputs(rows, columns, dtype):
    # Seven copies of 0.1 leave a mean residue in serial fp32 and fp64.
    # Both axes also vary outside the intersection of their finite rows.
    flat = np.full(rows, np.nan, dtype=dtype)
    flat[:8] = 0.1
    flat[9] = -2
    # At 257 rows the sole variation falls in the second stripe.
    tip = 6 if rows == 10 else rows - 1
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


_MASKED_SHAPES = [(10, 6), (10, 7), (10, 32), (10, 33), (256, 33), (257, 7), (257, 33)]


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
