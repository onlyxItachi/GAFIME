"""P-A: native permutation-test + stability significance, end to end.

Requires the built native boundary (`gafime.gafime_py`); skips cleanly otherwise.
Self-paths to the wheel source (`python/`) so it exercises the shipped package,
not the legacy `./gafime/` at the repo root. Determinism comes from a fixed data
seed plus the native seeded permutation stream (`random_seed`), so the stochastic
assertions are reproducible.
"""

from __future__ import annotations

import random
import os
import sys
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest

# Resolve the v1 wheel source (python/), not the legacy ./gafime/ at the repo root.
_PYTHON_SRC = Path(__file__).resolve().parents[2] / "python"
if (
    os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1"
    and str(_PYTHON_SRC) not in sys.path
):
    sys.path.insert(0, str(_PYTHON_SRC))

# The significance path is native; skip when the wheel is not built.
pytest.importorskip("gafime.gafime_py")

from gafime import ComputeBudget, EngineConfig, GafimeEngine, compile as gafime_compile  # noqa: E402


def _dataset(target_fn, *, n=160, seed=0):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        f0 = rng.gauss(0.0, 1.0)
        f1 = rng.gauss(0.0, 1.0)
        f2 = rng.gauss(0.0, 1.0)
        X.append([f0, f1, f2])
        y.append(target_fn(f0, f1, f2, rng))
    return X, y


def _config():
    return EngineConfig(
        metric_names=("pearson", "r2"),
        permutation_tests=50,
        num_repeats=5,
        random_seed=7,
        budget=ComputeBudget(max_comb_size=2, max_combinations_per_k=100),
    )


_U64_MASK = (1 << 64) - 1


def _splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & _U64_MASK
    value = state
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return state, value ^ (value >> 31)


def _permutation_target(target, base_seed, permutation_index):
    state = (
        base_seed
        ^ ((0xA5A5A5A5 * 0x9E3779B97F4A7C15) & _U64_MASK)
        ^ ((permutation_index * 0xD1B54A32D192ED03) & _U64_MASK)
    )
    _, seed = _splitmix64(state)
    shuffled = list(target)
    state = seed
    for index in range(len(shuffled) - 1, 0, -1):
        state, value = _splitmix64(state)
        other = value % (index + 1)
        shuffled[index], shuffled[other] = shuffled[other], shuffled[index]
    return shuffled


def _extremeness(metric, value):
    if not np.isfinite(value):
        return float("-inf")
    return abs(value) if metric in {"pearson", "spearman"} else value


def _binary_spearman(n, a, b, overlap, lane):
    # For a binary column with 'a' ones, centered midranks are -a/2 and
    # (n-a)/2. These three sums of quarter-integers are exact at n <= 64.
    # Preserve the public lane for the product, square root and division.
    xx = lane(n * a * (n - a) / 4)
    yy = lane(n * b * (n - b) / 4)
    xy = lane(n * (n * overlap - a * b) / 4)
    return xy / np.sqrt(xx * yy)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_core_spearman_signed_null_tie_changes_decision_on_target_update(precision):
    storage = np.float64 if precision == "fp64" else np.float32
    lane = np.float32 if precision == "fp32" else np.float64
    x = np.zeros((64, 2), dtype=storage)
    x[[0, 1, 2, 58], 0] = 1
    x[[0, 1, 52, 58], 1] = -1
    before = np.zeros(64, dtype=storage)
    after = before.copy()
    before[[0, 1]] = 1
    after[[1, 58]] = 1
    config = EngineConfig(
        backend="core",
        precision=precision,
        metric_names=("spearman",),
        permutation_tests=25,
        num_repeats=1,
        random_seed=7,
        significance_top_n=2,
        budget=ComputeBudget(max_comb_size=1, keep_in_vram=False),
    )

    def scores(report):
        assert report.backend.selected_backend == "core"
        assert report.backend.effective_precision == precision
        assert [r.combo for r in report.interactions] == [(0,), (1,)]
        raw, dims = report.interactions.metric_snapshot()
        assert dims == (2, 1)
        assert raw.format == ("f" if precision == "fp32" else "d")
        assert tuple(raw) == tuple(r.metrics["spearman"] for r in report.interactions)
        return tuple(raw)

    # Both targets give the same observed signed scores. Each digit below
    # records one shuffled intersection size, in draw order, per column.
    # Draw zero moves {0,1} to {52,58}. Only the negative column ties.
    magnitude = float(_binary_spearman(64, 4, 2, 2, lane))
    control = replace(config, permutation_tests=0)
    replay = gafime_compile(x, before, config=control)
    try:
        for target, positive, negative, ties in (
            (before, "1100101001000001100000000", "2100101100000001100000000", [0]),
            (after, "1100000000100000110000001", "1100010100100000000000001", []),
        ):
            hits = []
            for draw, (a, b) in enumerate(zip(positive, negative, strict=True)):
                shuffled = _permutation_target(target, 7, draw)
                overlaps = [
                    sum(shuffled[j] for j in np.flatnonzero(col)) for col in x.T
                ]
                assert overlaps == [int(a), int(b)]
                expected = (
                    float(_binary_spearman(64, 4, 2, int(a), lane)),
                    -float(_binary_spearman(64, 4, 2, int(b), lane)),
                )
                replay.update_target(shuffled)
                assert scores(replay.analyze()) == expected
                if max(map(abs, expected)) >= magnitude:
                    hits.append(draw)
            assert len(positive) == config.permutation_tests
            assert hits == ties
    finally:
        replay.close()

    # The second candidate must still contribute to maxT when hidden.
    for top in (1, 2):
        handle = gafime_compile(
            x, before, config=replace(config, significance_top_n=top)
        )
        try:
            first = handle.analyze()
            handle.update_target(after)
            changed = handle.analyze()
            repeated = handle.analyze()
            handle.update_target(before)
            restored = handle.analyze()
        finally:
            handle.close()
        for report, hits in ((first, 1), (changed, 0), (repeated, 0), (restored, 1)):
            assert scores(report) == (magnitude, -magnitude)
            native = report.interactions.native_handle
            assert native.significance_rows() == list(range(top))
            assert [p.combo for p in report.permutations] == [(i,) for i in range(top)]
            assert [p.candidate_id for p in report.permutations] == [
                f"interaction:{i}" for i in range(top)
            ]
            p = float(lane(1 + hits) / lane(26))
            assert [r.p_values for r in report.permutations] == [{"spearman": p}] * top
            assert report.decision.signal_detected is (hits == 0)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_short_screen_does_not_change_when_requesting_empty_arities(precision):
    cols = 8192
    column = np.arange(cols)
    row = np.arange(17)
    x = ((row[:, None] * (column % 7 + 1) + column) % 23).astype(np.float64)
    y = ((row * row + 2) % 11).astype(np.float64)

    def analyze(limit):
        config = EngineConfig(
            backend="core",
            precision=precision,
            metric_names=("pearson",),
            permutation_tests=3,
            num_repeats=1,
            random_seed=7,
            significance_top_n=3,
            budget=ComputeBudget(
                max_comb_size=limit,
                max_feature_candidate=None,
                max_combinations_per_k=2,
                top_features_for_higher_k=2,
            ),
        )
        report = GafimeEngine(config).analyze(x, y)
        assert sorted(len(r.combo) for r in report.interactions) == [1, 1, 2]
        assert len(report.permutations) == 3
        return (
            [(r.combo, r.candidate_id, r.metrics) for r in report.interactions],
            [(r.combo, r.candidate_id, r.p_values) for r in report.permutations],
        )

    assert analyze(2) == analyze(cols)


def test_strong_signal_is_detected_with_low_pvalue_and_stability():
    X, y = _dataset(lambda a, b, c, rng: 3.0 * a + 0.01 * rng.gauss(0.0, 1.0))
    report = GafimeEngine(_config()).analyze(X, y, feature_names=["f0", "f1", "f2"])

    assert len(report.permutations) > 0, "permutation results must be populated"
    assert len(report.stability) > 0, "stability results must be populated"
    assert report.decision.signal_detected is True

    # Every candidate carries a per-metric p-value dict and a stability std dict.
    for perm, stab in zip(report.permutations, report.stability):
        assert set(perm.p_values) == {"pearson", "r2"}
        assert set(stab.metrics_std) == {"pearson", "r2"}

    # The driving feature reaches the permutation floor 1/(50+1) ~= 0.0196.
    best_pearson_p = min(perm.p_values["pearson"] for perm in report.permutations)
    assert best_pearson_p <= 0.05, f"strong-signal p={best_pearson_p}"


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
def test_significance_selects_65_rows_across_tied_signed_scores(precision):
    # All 96 rows are eligible. The first 32 picks have Pearson +/-1,
    # then the cutoff splits the 64 exactly orthogonal columns by ID.
    target = np.tile([-1.0, -1.0, 1.0, 1.0], 4)
    orthogonal = np.tile([-1.0, 1.0, -1.0, 1.0], 4)
    strong = np.arange(96) % 3 == 1
    features = np.where(strong, target[:, None], orthogonal[:, None])
    features[:, 1::2] *= -1
    config = EngineConfig(
        backend="core",
        precision=precision,
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=1,
        random_seed=7,
        significance_top_n=65,
        budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=96),
    )
    report = GafimeEngine(config).analyze(features, target)
    native = report.interactions.native_handle
    expected = sorted(range(96), key=lambda i: (i % 3 != 1, i))
    assert native.ranked_indices() == expected
    assert native.significance_rows() == expected[:65]
    assert [row.combo for row in report.permutations] == [(i,) for i in expected[:65]]
    # None of the seeded shuffles attains |r|=1. All attain |r|>=0.
    expected_p = [0.25] * 32 + [1.0] * 33
    assert [row.p_values["pearson"] for row in report.permutations] == expected_p


@pytest.mark.parametrize(
    ("precision", "typecode"),
    [("fp32", "f"), ("mixed", "d"), ("fp64", "d")],
)
def test_native_significance_vectors_preserve_public_result_dtype(precision, typecode):
    X, y = _dataset(lambda a, b, c, rng: a + 0.1 * b, n=32)
    config = replace(
        _config(),
        precision=precision,
        permutation_tests=3,
        num_repeats=2,
    )
    report = GafimeEngine(config).analyze(X, y, feature_names=["f0", "f1", "f2"])
    native = report.interactions.native_handle

    for getter_name in (
        "significance_pvalues",
        "significance_means",
        "significance_stds",
    ):
        rows = getattr(native, getter_name)()
        assert rows
        assert all(row.typecode == typecode for row in rows)


def test_pure_noise_is_not_detected_under_family_wise_maxt():
    X, y = _dataset(lambda a, b, c, rng: rng.gauss(0.0, 1.0))
    report = GafimeEngine(_config()).analyze(X, y, feature_names=["f0", "f1", "f2"])

    # Permutation/stability still computed and reported...
    assert len(report.permutations) > 0
    # ...but the family-wise (maxT) correction must reject noise: searching many
    # candidates must not manufacture a significant hit.
    assert report.decision.signal_detected is False, report.decision.message


def test_permutation_tests_zero_skips_significance_but_still_analyzes():
    cfg = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=8),
    )
    X, y = _dataset(lambda a, b, c, rng: 3.0 * a, n=32)
    report = GafimeEngine(cfg).analyze(X, y, feature_names=["f0", "f1", "f2"])

    assert len(report.interactions) > 0
    assert list(report.permutations) == []
    assert list(report.stability) == []
    # Decision still resolves (interactions-based) without significance.
    assert report.decision is not None


def test_significance_report_cap_is_independent_of_higher_order_feature_cap():
    cfg = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=1,
        significance_top_n=3,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=8,
            top_features_for_higher_k=1,
        ),
    )
    X, y = _dataset(lambda a, b, c, rng: 2.0 * a + b, n=48)

    report = GafimeEngine(cfg).analyze(X, y, feature_names=["f0", "f1", "f2"])

    assert [item.combo for item in report.interactions] == [(0,), (1,), (2,)]
    assert len(report.permutations) == 3


def test_adaptive_maxt_rescreens_higher_order_shortlist_per_permutation():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(32, 18)).astype(np.float32)
    y = rng.normal(size=32).astype(np.float32)
    cfg = EngineConfig(
        backend="cpu",
        metric_names=("pearson",),
        permutation_tests=199,
        num_repeats=1,
        random_seed=7,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=5_000,
            top_features_for_higher_k=5,
        ),
    )

    report = GafimeEngine(cfg).analyze(X, y)
    unary_shortlist = sorted(
        (item for item in report.interactions if len(item.combo) == 1),
        key=lambda item: abs(item.metrics["pearson"]),
        reverse=True,
    )[:5]
    candidate = next(item for item in report.interactions if item.combo == (0, 3))
    permutation = next(item for item in report.permutations if item.combo == (0, 3))

    assert [item.combo[0] for item in unary_shortlist] == [0, 14, 3, 12, 1]
    assert candidate.metrics["pearson"] == pytest.approx(0.524196982, abs=1e-7)
    assert permutation.p_values["pearson"] == pytest.approx(0.060, abs=1e-7)
    assert permutation.p_values["pearson"] > cfg.permutation_p_threshold


@pytest.mark.parametrize(
    "precision, scale, overflow",
    [
        ("fp32", 1e20, True),
        ("fp64", 1e200, True),
        ("mixed", 1e20, False),
        ("fp32", 8.0, False),
        ("fp64", 8.0, False),
    ],
)
def test_adaptive_maxt_nonfinite_screening_matches_direct_target_replay(
    precision, scale, overflow
):
    # Independent signs A and B. With seed 7 the first shuffle of A is
    # exactly A*B. The wide column has finite inputs even when its variance
    # overflows the accumulation type. Preserve its raw result in the report.
    a = [1, 1, -1, -1]
    b = [1, -1, 1, -1]
    target = _permutation_target(a, 7, 0)
    assert target == [left * right for left, right in zip(a, b)]
    x = [[scale * left, left, right] for left, right in zip(a, b)]
    config = EngineConfig(
        backend="core",
        precision=precision,
        metric_names=("pearson",),
        num_repeats=1,
        random_seed=7,
        permutation_tests=1,
        significance_top_n=4,
        permutation_p_threshold=0.5,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=3,
            top_features_for_higher_k=2,
            keep_in_vram=False,
        ),
    )
    engine = GafimeEngine(config)

    def check(report, replay):
        assert report.backend.effective_precision == precision
        scores = {r.combo: r.metrics["pearson"] for r in report.interactions}
        (pair,) = (c for c in scores if len(c) == 2)
        assert len(scores) == 4
        # No unary RNG draws are needed with three columns and a cap
        # of three. The selected pair retains its seeded feature order.
        expected = [1, 2] if overflow else [0, 1]
        random.Random(7).shuffle(expected)
        assert pair == tuple(expected)
        if overflow:
            assert np.isnan(scores[(0,)])
            assert all(r.combo != (0,) for r in report.permutations)
        else:
            assert scores[(0,)] == scores[(1,)]
        assert scores[(1,)] == (0.0 if replay else 1.0)
        assert scores[(2,)] == 0.0
        assert scores[pair] == float(replay and overflow)
        if replay:
            return max(_extremeness("pearson", v) for v in scores.values())
        assert report.decision.signal_detected is (not overflow)
        return next(
            r.p_values["pearson"] for r in report.permutations if r.combo == (1,)
        )

    p = check(engine.analyze(x, a), False)
    maximum = check(engine.analyze(x, target), True)
    assert p == (1 + int(maximum >= 1.0)) / 2
    handle = engine.compile(x, a)
    try:
        assert check(handle.analyze(), False) == p
        handle.update_target(target)
        assert check(handle.analyze(), True) == maximum
        handle.update_target(a)
        assert check(handle.analyze(), False) == p
    finally:
        handle.close()


_MAXT_PROFILES = [
    (backend, precision)
    for backend in ("core", "cuda", "rocm", "metal")
    for precision in ("fp32", "mixed", "fp64")
    if backend != "metal" or precision == "fp32"
]


@pytest.mark.parametrize("backend,precision", _MAXT_PROFILES)
@pytest.mark.parametrize("temporal", [False, True], ids=["ordinary", "lag"])
def test_adaptive_maxt_hidden_negative_pair_changes_on_target_update(
    backend, precision, temporal
):
    payload = f"GAFIME_{backend.upper()}_V1_LIB"
    if backend != "core" and not os.environ.get(payload):
        pytest.skip(f"{payload} is not configured")

    # A wins the observation. The one draw B changes the two strongest
    # unary columns from A,D to C,D. All three columns have zero mean,
    # so their newly admitted product C*D = -4*B ties +1 in magnitude.
    # With a lag, keeping the observed lag(A) would displace D on B
    # (|r| = 1/2 > 1/3). Re-screening selects lag(C), with |r| < 1/3.
    a = [-1, 1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1]
    c = [4, 4, -1, -1, 2, -1, -1, -1, 1, -4, -4, 2]
    d = [-1, -1, -4, -4, 2, 4, 4, 4, -4, -1, -1, 2]
    b = _permutation_target(a, 7, 0)
    assert sum(a) == sum(c) == sum(d) == 0
    assert [x * y for x, y in zip(c, d, strict=True)] == [-4 * y for y in b]
    config = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson",),
        enable_time_series_functions=temporal,
        time_series_lags=(4,),
        time_series_windows=(),
        random_seed=7,
        num_repeats=1,
        permutation_tests=1,
        permutation_p_threshold=0.5,
        significance_top_n=1,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=4,
            top_features_for_higher_k=2,
            top_k_features_for_time_series=1,
            max_time_series_candidates=1,
            keep_in_vram=False,
        ),
    )
    handle = gafime_compile(list(zip(a, c, d, strict=True)), a, config=config)
    try:
        observed = handle.analyze()
        handle.update_target(b)
        changed = handle.analyze()
        with pytest.raises(ValueError, match="target length"):
            handle.update_target(a[:-1])
        repeated = handle.analyze()
    finally:
        handle.close()

    # B's own shuffle has maximum |r| = 1/3 (A), so the new observed
    # pair at -1 has no exceedance. A stale target would leave p=1.
    for report, pair, winner, score, expected in (
        (observed, (0, 2), (0,), 1.0, 1.0),
        (changed, (1, 2), (1, 2), -1.0, 0.5),
        (repeated, (1, 2), (1, 2), -1.0, 0.5),
    ):
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        if temporal:
            assert report.feature_names[-1] == f"f{pair[0]}_lag4"
        rows = {
            tuple(sorted(r.combo)): r.metrics["pearson"] for r in report.interactions
        }
        assert [key for key in rows if len(key) == 2] == [pair]
        assert rows[winner] == score
        (tested,) = report.permutations
        assert tuple(sorted(tested.combo)) == winner
        assert tested.p_values["pearson"] == expected
        assert report.decision.signal_detected is (expected == 0.5)


@pytest.mark.parametrize("backend,precision", _MAXT_PROFILES)
@pytest.mark.parametrize("top_k", [1, 2])
def test_decision_path_maxt_replays_source_screening(backend, precision, top_k):
    payload = f"GAFIME_{backend.upper()}_V1_LIB"
    if backend != "core" and not os.environ.get(payload):
        pytest.skip(f"{payload} is not configured")

    # The only draw has zero gain on A. B's linear strength is 3/sqrt(10),
    # but its zero split perfectly separates this target. A frozen top-1
    # shortlist misses that path; the top-2 control admits both sources.
    a = [1, 1, -1, -1]
    b = [1, -2, -1, 2]
    draw = _permutation_target(a, 7, 0)
    assert draw == [1, -1, -1, 1]
    # Column 2 would win the null source screen if the original candidate
    # prefix were lost. It must instead be occupied by the generated path.
    x = [list(row) for row in zip(a, b, draw)]
    config = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson",),
        enable_decision_path_functions=True,
        decision_path_top_k_features=top_k,
        decision_path_max_depth=1,
        decision_path_rounds=1,
        decision_path_max_paths=1,
        decision_path_min_leaf=2,
        random_seed=7,
        permutation_tests=1,
        permutation_p_threshold=0.5,
        significance_top_n=1,
        num_repeats=1,
        budget=ComputeBudget(
            max_comb_size=1,
            max_combinations_per_k=64,
            max_feature_candidate=2,
            keep_in_vram=False,
        ),
    )

    def scores(report, source):
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        rows = {r.combo: r for r in report.interactions}
        assert set(rows) == {(0,), (1,), (2,)}
        assert tuple(rows[2,].params["features"]) == (source,)
        values = [rows[i,].metrics["pearson"] for i in range(3)]
        assert values[0] == (1.0 if source == 0 else 0.0)
        assert 0.0 < abs(values[1]) < 1.0
        assert abs(values[2]) == 1.0
        return values

    replay = scores(
        GafimeEngine(replace(config, permutation_tests=0)).analyze(x, draw), 1
    )

    def check(report):
        observed = scores(report, 0)
        (tested,) = report.permutations
        assert tested.combo == (0,)
        expected = (1 + int(max(map(abs, replay)) >= abs(observed[0]))) / 2
        assert tested.p_values["pearson"] == expected == 1.0
        assert report.decision.signal_detected is False

    engine = GafimeEngine(config)
    check(engine.analyze(x, a))
    handle = engine.compile(x, a)
    try:
        check(handle.analyze())
        handle.update_target(draw)
        assert scores(handle.analyze(), 1) == replay
        handle.update_target(a)
        check(handle.analyze())
    finally:
        handle.close()


@pytest.mark.parametrize("backend,precision", _MAXT_PROFILES)
@pytest.mark.parametrize("capped", [False, True], ids=["all-sources", "wide-seed-tie"])
def test_decision_path_maxt_reorders_full_shortlist(backend, precision, capped):
    payload = f"GAFIME_{backend.upper()}_V1_LIB"
    if backend != "core" and not os.environ.get(payload):
        pytest.skip(f"{payload} is not configured")

    y = [1] * 4 + [-1] * 4
    if capped:
        a = [-2, 1, 3, 2, 0, -3, -4, -1]
        b = [-3, -1, -4, 1, -2, 0, 3, 2]
        seed = 2**80 + 24
        # Planning uses all Python integer words. The separate significance
        # stream folds these three words [24, 0, 65536] into a u64.
        draw = _permutation_target(y, 9_808_502_227_315_041_851, 0)
        assert draw == [1, 1, -1, 1, 1, -1, -1, -1]
        pool, expanded = list(range(3)), list(range(4))
        random.Random(seed).shuffle(pool)
        random.Random(seed).shuffle(expanded)
        assert pool[:2] == [1, 0] and expanded[:2] == [3, 0]
        columns = [a, b, [0] * 8]
    else:
        a = [2, 0, -3, 3, 1, -4, -2, -1]
        b = [-2, 2, 0, 1, 3, -3, -1, -4]
        seed = 2**32 + 7
        draw = _permutation_target(y, seed, 0)
        assert draw == [-1, -1, -1, 1, -1, 1, 1, 1]
        columns = [a, b]
    path = len(columns)
    x = [list(row) for row in zip(*columns, draw)]  # Exclude a perfect null source.
    config = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson",),
        enable_decision_path_functions=True,
        decision_path_top_k_features=2,
        decision_path_max_depth=1,
        decision_path_rounds=1,
        decision_path_max_paths=1,
        decision_path_max_bins=0,
        decision_path_min_leaf=4,
        random_seed=seed,
        permutation_tests=1,
        permutation_p_threshold=0.5,
        significance_top_n=1,
        num_repeats=1,
        budget=ComputeBudget(
            max_comb_size=2,
            max_feature_candidate=path,
            max_combinations_per_k=2 if capped else 64,
            top_features_for_higher_k=2 if capped else 3,
            keep_in_vram=False,
        ),
    )

    # Both columns permute -4..3, so their Pearson denominators agree.
    # The only allowed split has gain 1/4 on either column for both
    # targets. CART chooses the first in descending source strength.
    def strength(column, target):
        return abs(sum(v * t for v, t in zip(column, target)))

    for target in (y, draw):
        for col in (a, b):
            assert strength([int(v < 0) for v in col], target) == 2
    assert strength(a, y) > strength(b, y)
    if capped:
        assert strength(a, draw) == strength(b, draw)
        # Core inserts by feature ID. GPU ties retain the sampled order.
        draw_source = 0 if backend == "core" else 1
    else:
        assert strength(a, draw) < strength(b, draw)
        draw_source = 1

    def scores(report, source):
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        rows = {tuple(sorted(r.combo)): r for r in report.interactions}
        assert len(rows) == len(report.interactions)
        assert set(rows) == (
            {(0,), (3,), (0, 3)}
            if capped
            else {(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)}
        )
        assert tuple(rows[path,].params["features"]) == (source,)
        return {k: abs(r.metrics["pearson"]) for k, r in rows.items()}

    observed = GafimeEngine(config).analyze(x, y)
    replay = GafimeEngine(replace(config, permutation_tests=0)).analyze(x, draw)
    original, fresh = scores(observed, 0), scores(replay, draw_source)
    (tested,) = observed.permutations
    winner = (0,) if capped else (1, path)
    assert tuple(sorted(tested.combo)) == winner
    assert original[winner] == max(original.values())
    # Exact squared correlations from integer-centered products. Keeping
    # source A first gives a null maximum squared of 1/4 (capped) or
    # 25/84 (uncapped), both below the observed winner.
    assert original[winner] ** 2 == pytest.approx(3 / 7 if capped else 1 / 3)
    if draw_source == 0:
        assert max(fresh.values()) == fresh[path,]
        assert fresh[path,] ** 2 == pytest.approx(1 / 4)
    else:
        assert max(fresh.values()) == fresh[0, path]
        assert fresh[0, path] ** 2 == pytest.approx(9 / 17 if capped else 12 / 25)
    expected = (1 + int(max(fresh.values()) >= original[winner])) / 2
    assert tested.p_values["pearson"] == expected
    assert observed.decision.signal_detected is (expected == 0.5)


@pytest.mark.parametrize("family", ["decision_path", "time_series"])
@pytest.mark.parametrize(
    "budget,prefix,winner",
    [
        (ComputeBudget(max_feature_candidate=-1), 1024, 3),
        (ComputeBudget(max_feature_candidate=-1, max_comb_size=1), 1025, 1024),
        (ComputeBudget(max_feature_candidate=3), 3, 1),
        (ComputeBudget(max_feature_candidate=2**32 + 3), 1025, 1024),
        (ComputeBudget(max_feature_candidate=None), 1025, 1024),
    ],
)
def test_generated_source_screen_preserves_caller_prefix(
    family, budget, prefix, winner
):
    # The best source changes at both prefix boundaries. Forcing a unary
    # screen must not count as an explicit arity limit from the caller.
    x = np.zeros((4, 1025), dtype=np.float32)
    y = np.array([1, 1, -1, -1], dtype=np.float32)
    x[:, 1] = [1, 0, 0, 0]
    x[:, 3] = [1, 2, -1, -2]
    x[:, 1024] = y
    names = [f"col{i}" for i in range(x.shape[1])]
    config = EngineConfig(
        backend="core",
        metric_names=("pearson",),
        enable_decision_path_functions=family == "decision_path",
        decision_path_top_k_features=1,
        decision_path_max_depth=1,
        decision_path_rounds=1,
        decision_path_max_paths=1,
        decision_path_min_leaf=1,
        enable_time_series_functions=family == "time_series",
        time_series_lags=(1,),
        time_series_windows=(),
        random_seed=7,
        permutation_tests=1,
        significance_top_n=1,
        num_repeats=1,
        budget=budget,
    )
    engine = GafimeEngine(config)
    report = engine.analyze(x, y, feature_names=names)
    assert report.feature_names[:prefix] == names[:prefix]
    if family == "decision_path":
        expected = (
            f"decision_path discovered 1 conjunction path(s) from {prefix} features."
        )
        path = next(row for row in report.interactions if row.combo == (prefix,))
        assert tuple(path.params["features"]) == (winner,)
    else:
        expected = f"time_series expanded {prefix} base features to {len(report.feature_names)}."
        assert report.feature_names[prefix] == f"{names[winner]}_lag1"
    assert expected in report.warnings
    handle = engine.compile(x, y, feature_names=names)
    try:
        assert handle.feature_names == report.feature_names
        assert handle.analyze().feature_names == report.feature_names
        assert expected in handle.warnings
        if family == "decision_path":
            # A constant response has no positive-gain splits.
            handle.update_target(np.ones_like(y))
            empty = handle.analyze()
            assert empty.feature_names == names[:prefix]
            no_paths = f"decision_path discovered 0 conjunction path(s) from {prefix} features."
            assert no_paths in empty.warnings
            assert expected in report.warnings
            handle.update_target(y)
            assert expected in handle.analyze().warnings
    finally:
        handle.close()


def test_adaptive_maxt_replay_respects_effective_candidate_feature_count():
    rng = np.random.default_rng(73)
    X = rng.normal(size=(64, 100)).astype(np.float32)
    y = (
        0.8 * X[:, 0]
        - 0.55 * X[:, 3]
        + 0.65 * X[:, 1] * X[:, 7]
        + rng.normal(scale=0.35, size=64)
    ).astype(np.float32)
    permutations = 17
    seed = 37
    budget = ComputeBudget(
        max_comb_size=2,
        max_combinations_per_k=50,
        top_features_for_higher_k=20,
        max_feature_candidate=20,
    )
    tested_config = EngineConfig(
        backend="cpu",
        metric_names=("pearson",),
        permutation_tests=permutations,
        num_repeats=1,
        random_seed=seed,
        significance_top_n=50,
        budget=budget,
    )

    tested_artifact = gafime_compile(X, y, config=tested_config)
    try:
        observed_report = tested_artifact.analyze()
    finally:
        tested_artifact.close()

    replay_config = EngineConfig(
        backend="cpu",
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        random_seed=seed,
        budget=budget,
    )
    replay_artifact = gafime_compile(X, y, config=replay_config)
    null_maxima = []
    try:
        for permutation_index in range(permutations):
            replay_artifact.update_target(
                _permutation_target(y, seed, permutation_index)
            )
            replay_report = replay_artifact.analyze()
            null_maxima.append(
                max(
                    _extremeness("pearson", item.metrics["pearson"])
                    for item in replay_report.interactions
                )
            )
    finally:
        replay_artifact.close()

    observed_by_combo = {
        item.combo: item.metrics["pearson"] for item in observed_report.interactions
    }
    assert len(observed_report.permutations) == 50
    assert all(
        feature < 20 for item in observed_report.interactions for feature in item.combo
    )
    for item in observed_report.permutations:
        observed = _extremeness("pearson", observed_by_combo[item.combo])
        exceedances = sum(maximum >= observed for maximum in null_maxima)
        expected = (exceedances + 1) / (permutations + 1)
        assert item.p_values["pearson"] == pytest.approx(expected, abs=1.0e-7)


def test_cuda_adaptive_maxt_uses_device_shortlist_and_restores_target():
    if not os.environ.get("GAFIME_CUDA_V1_LIB"):
        pytest.skip("GAFIME_CUDA_V1_LIB is not configured")

    rng = random.Random(16)
    X = [[float(rng.randrange(11)) for _ in range(8)] for _ in range(64)]
    y = [float(rng.randrange(11)) for _ in range(64)]
    cfg = EngineConfig(
        backend="cuda",
        metric_names=("mutual_info",),
        permutation_tests=3,
        num_repeats=1,
        random_seed=17,
        mi_bins=16,
        mi_approximate=True,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=100,
            top_features_for_higher_k=2,
            keep_in_vram=False,
        ),
    )

    artifact = gafime_compile(X, y, config=cfg)
    try:
        first = artifact.analyze()
        second = artifact.analyze()
    finally:
        artifact.close()

    first_higher = [item.combo for item in first.interactions if len(item.combo) > 1]
    second_higher = [item.combo for item in second.interactions if len(item.combo) > 1]
    assert first_higher == [(7, 5)]
    assert second_higher == first_higher
    assert [item.p_values for item in second.permutations] == [
        item.p_values for item in first.permutations
    ]


_GPU_MAXT_PROFILES = [
    (backend, precision)
    for backend in ("cuda", "rocm", "metal")
    for precision in ("fp32", "mixed", "fp64")
    if backend != "metal" or precision == "fp32"
]


@pytest.mark.parametrize(
    ("backend", "precision"),
    [("core", p) for p in ("fp32", "mixed", "fp64")] + _GPU_MAXT_PROFILES,
)
def test_generated_lag_host_bootstrap_preserves_paired_draws(backend, precision):
    if backend != "core" and not os.environ.get(f"GAFIME_{backend.upper()}_V1_LIB"):
        pytest.skip(f"{backend} payload unavailable")
    # The GPU routes also bootstrap on the host. Generate a single lag,
    # then sample the already expanded columns with their original target.
    config = EngineConfig(
        backend=backend,
        precision=precision,
        enable_time_series_functions=True,
        time_series_lags=(1,),
        time_series_windows=(),
        metric_names=("spearman",),
        permutation_tests=0,
        num_repeats=3,
        random_seed=7,
        significance_top_n=2,
        budget=ComputeBudget(
            max_comb_size=1, max_time_series_candidates=1, keep_in_vram=False
        ),
    )
    x = [[float(i % 7 < 3)] for i in range(64)]
    y = [float(1 <= i % 7 <= 4) for i in range(64)]
    report = GafimeEngine(config).analyze(x, y, feature_names=["x"])
    assert report.backend.selected_backend == backend
    assert report.backend.effective_precision == precision
    assert report.feature_names == ["x", "x_lag1"]
    assert not report.permutations
    assert len(report.stability) == 2
    lane = np.float32 if precision == "fp32" else np.float64
    for column, family in enumerate(("interaction", "time_series")):
        result = next(r for r in report.stability if r.combo == (column,))
        assert result.candidate_id == f"{family}:{column}"
        sizes, samples = [], []
        for repeat in range(3):
            _, state = _splitmix64(
                7
                ^ ((0xB00757A9 ^ column) * 0x9E3779B97F4A7C15)
                ^ (repeat * 0xD1B54A32D192ED03)
            )
            pairs = []
            for _ in range(64):
                state, word = _splitmix64(state)
                i = word % 64
                # Lag row zero is missing. It still consumes its draw.
                if i >= column:
                    pairs.append((x[i - column][0], y[i]))
            sizes.append(len(pairs))
            samples.append(
                _binary_spearman(
                    len(pairs),
                    sum(a for a, _ in pairs),
                    sum(b for _, b in pairs),
                    sum(a * b for a, b in pairs),
                    lane,
                )
            )
        assert sizes == ([64, 63, 62] if column else [64, 64, 64])
        mean = (samples[0] + samples[1] + samples[2]) / lane(3)
        a, b, c = (s - mean for s in samples)
        std = np.sqrt((a * a + b * b + c * c) / lane(3))
        assert result.metrics_mean == {"spearman": float(mean)}
        assert result.metrics_std == {"spearman": float(std)}


@pytest.mark.parametrize(("backend", "precision"), _GPU_MAXT_PROFILES)
@pytest.mark.parametrize(
    ("arity", "columns", "screen"), [(1, 72, 0), (2, 12, 11), (2, 12, 12)]
)
def test_device_bootstrap_reuses_observed_permutation_rows(
    backend, precision, arity, columns, screen
):
    payload_env = f"GAFIME_{backend.upper()}_V1_LIB"
    if not os.environ.get(payload_env):
        pytest.skip(f"{payload_env} is not configured")

    # Only unary dispatches to the fixed path. Screening all 12 columns
    # still uses the adaptive protocol. Duplicate columns create ties.
    rng = random.Random(83)
    X = [[float(rng.randrange(11)) for _ in range(columns - 1)] for _ in range(48)]
    for row in X:
        row.append(row[0])
    y = [row[3] - row[8] + 0.25 * row[2] for row in X]
    cfg = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson", "r2"),
        permutation_tests=3,
        num_repeats=3,
        random_seed=201,
        significance_top_n=65,
        budget=ComputeBudget(
            max_comb_size=arity,
            max_combinations_per_k=100,
            top_features_for_higher_k=screen,
            keep_in_vram=False,
        ),
    )
    combined = GafimeEngine(cfg).analyze(X, y)
    nulls = GafimeEngine(replace(cfg, num_repeats=1)).analyze(X, y)
    stability = GafimeEngine(replace(cfg, permutation_tests=0)).analyze(X, y)
    assert len(combined.permutations) == len(combined.stability) == 65
    assert len({item.candidate_id for item in combined.permutations}) == 65
    if arity == 1:
        # Identical features 0 and 71 are tied at ranks 64 and 65.
        assert [item.combo for item in combined.permutations][-2:] == [(0,), (71,)]
    assert list(combined.permutations) == list(nulls.permutations)
    assert list(combined.stability) == list(stability.stability)
    for perm, stable in zip(combined.permutations, combined.stability, strict=True):
        assert (perm.candidate_id, perm.combo) == (stable.candidate_id, stable.combo)


@pytest.mark.parametrize(("backend", "precision"), _GPU_MAXT_PROFILES)
def test_gpu_adaptive_maxt_matches_exhaustive_same_device_oracle(backend, precision):
    payload_env = f"GAFIME_{backend.upper()}_V1_LIB"
    if not os.environ.get(payload_env):
        pytest.skip(f"{payload_env} is not configured")

    rng = random.Random(29)
    X = []
    y = []
    for row_index in range(48):
        row = [rng.uniform(-1.5, 1.5) for _ in range(6)]
        X.append(row)
        y.append(
            -2.4 * row[0]
            + 1.1 * row[1] * row[2]
            - 0.7 * row[2] * row[3] * row[4]
            + 0.03 * ((row_index % 7) - 3)
        )

    _assert_device_maxt_matches_full_draws(backend, precision, X, y)


@pytest.mark.parametrize(("backend", "precision"), _GPU_MAXT_PROFILES)
def test_device_extrema_preserve_scaled_pairs_and_ties(backend, precision):
    payload_env = f"GAFIME_{backend.upper()}_V1_LIB"
    if not os.environ.get(payload_env):
        pytest.skip(f"{payload_env} is not configured")

    # Each input is finite. The two centered high columns overflow on
    # multiplication in the pointwise dtype. Other pairs stay finite.
    scale = 2.0 ** (520 if precision == "fp64" else 70)
    X, y = [], []
    for i in range(128):
        a, b, c = (1.0 if i & bit else -1.0 for bit in (1, 2, 4))
        X.append([scale * a, scale * b, c, -c, 0.0, -0.0])
        y.append(-a + 0.25 * b + 0.125 * c)
    observed = _assert_device_maxt_matches_full_draws(backend, precision, X, y)
    assert any(set(combo) == {0, 1} for combo in observed)


def _assert_device_maxt_matches_full_draws(backend, precision, X, y):
    metrics = ("pearson", "spearman", "mutual_info", "r2")
    permutations = 5
    seed = 41
    budget = ComputeBudget(
        max_comb_size=3,
        max_combinations_per_k=100,
        top_features_for_higher_k=4,
        keep_in_vram=False,
    )
    tested_config = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=metrics,
        permutation_tests=permutations,
        num_repeats=1,
        random_seed=seed,
        significance_top_n=12,
        mi_bins=8,
        mi_approximate=True,
        budget=budget,
    )
    tested_artifact = gafime_compile(X, y, config=tested_config)
    try:
        observed_report = tested_artifact.analyze()
        replay_report = tested_artifact.analyze()
    finally:
        tested_artifact.close()

    observed_by_combo = {
        item.combo: item.metrics for item in observed_report.interactions
    }
    assert observed_report.backend.selected_backend == backend
    assert observed_report.backend.effective_precision == precision
    assert len(observed_report.permutations) == tested_config.significance_top_n
    assert any(len(combo) == 3 for combo in observed_by_combo)
    assert observed_by_combo[(0,)]["pearson"] < -0.8

    oracle_config = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=metrics,
        permutation_tests=0,
        num_repeats=1,
        random_seed=seed,
        mi_bins=8,
        mi_approximate=True,
        budget=budget,
    )
    oracle_artifact = gafime_compile(X, y, config=oracle_config)
    null_maxima = []
    try:
        for permutation_index in range(permutations):
            oracle_artifact.update_target(
                _permutation_target(y, seed, permutation_index)
            )
            null_report = oracle_artifact.analyze()
            null_maxima.append(
                {
                    metric: max(
                        _extremeness(metric, item.metrics[metric])
                        for item in null_report.interactions
                    )
                    for metric in metrics
                }
            )
    finally:
        oracle_artifact.close()

    scalar = np.float32 if precision == "fp32" else float
    for item in observed_report.permutations:
        observed_metrics = observed_by_combo[item.combo]
        for metric in metrics:
            observed = _extremeness(metric, observed_metrics[metric])
            exceedances = sum(maximum[metric] >= observed for maximum in null_maxima)
            # Widen only after typed division. A NumPy scalar comparison
            # could otherwise silently round the reported Python float.
            expected = float(scalar(exceedances + 1) / scalar(permutations + 1))
            assert float(item.p_values[metric]) == expected

    assert [(item.combo, item.p_values) for item in replay_report.permutations] == [
        (item.combo, item.p_values) for item in observed_report.permutations
    ]
    return observed_by_combo


@pytest.mark.parametrize(("backend", "precision"), _GPU_MAXT_PROFILES)
@pytest.mark.parametrize("repeats", [1, 3])
def test_gpu_maxt_replaces_and_restores_the_owned_target(backend, precision, repeats):
    payload_env = f"GAFIME_{backend.upper()}_V1_LIB"
    if not os.environ.get(payload_env):
        pytest.skip(f"{payload_env} is not configured")

    # A and B are balanced binary columns. Shuffling A once gives B, so
    # the maxT null ties the perfect observed score exactly. After replacing
    # A with B, its shuffle misses both columns and their centered product.
    # A stale host target would still give p=1 instead of 1/2.
    seed = 41
    a = np.tile([-1.0, 1.0], 32)
    b = np.array(_permutation_target(a, seed, 0))
    draw = _permutation_target(b, seed, 0)
    features = np.column_stack((a, b))
    assert max(abs(np.corrcoef(x, draw)[0, 1]) for x in (a, b, a * b)) < 0.9
    config = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson",),
        permutation_tests=1,
        num_repeats=repeats,
        random_seed=seed,
        significance_top_n=3,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=2,
            top_features_for_higher_k=2,
            keep_in_vram=False,
        ),
    )
    supplied = a.copy()
    handle = gafime_compile(features, supplied, config=config)
    try:
        supplied[:] = b
        first = handle.analyze()
        handle.update_target(supplied)
        supplied[:] = a
        changed = handle.analyze()
        repeated = handle.analyze()
        handle.update_target(supplied)
        restored = handle.analyze()
    finally:
        handle.close()

    for report, combo, expected in (
        (first, (0,), 1.0),
        (changed, (1,), 0.5),
        (repeated, (1,), 0.5),
        (restored, (0,), 1.0),
    ):
        assert report.backend.selected_backend == backend
        assert report.backend.effective_precision == precision
        assert len(report.permutations) == 3
        assert report.permutations[0].combo == combo
        assert report.permutations[0].p_values["pearson"] == expected
        assert len(report.stability) == (3 if repeats > 1 else 0)
    for before, after in ((first, restored), (changed, repeated)):
        assert list(before.interactions) == list(after.interactions)
        assert list(before.permutations) == list(after.permutations)
        assert list(before.stability) == list(after.stability)
    if repeats > 1:
        control = GafimeEngine(replace(config, permutation_tests=0)).analyze(
            features, b
        )
        assert list(changed.stability) == list(control.stability)


@pytest.mark.parametrize(("backend", "precision"), _GPU_MAXT_PROFILES)
def test_gpu_static_maxt_preserves_observed_metrics_and_resident_target(
    backend, precision
):
    payload_env = f"GAFIME_{backend.upper()}_V1_LIB"
    if not os.environ.get(payload_env):
        pytest.skip(f"{payload_env} is not configured")

    X, y = _dataset(lambda a, b, c, rng: 2.0 * a - b, n=32, seed=13)
    budget = ComputeBudget(
        max_comb_size=1,
        max_combinations_per_k=8,
        top_features_for_higher_k=1,
        keep_in_vram=False,
    )
    baseline = GafimeEngine(
        EngineConfig(
            backend=backend,
            precision=precision,
            metric_names=("pearson", "mutual_info"),
            permutation_tests=0,
            num_repeats=1,
            random_seed=19,
            mi_approximate=True,
            budget=budget,
        )
    ).analyze(X, y)
    cfg = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("pearson", "mutual_info"),
        permutation_tests=3,
        num_repeats=1,
        random_seed=19,
        mi_approximate=True,
        budget=budget,
    )

    artifact = gafime_compile(X, y, config=cfg)
    try:
        first = artifact.analyze()
        second = artifact.analyze()
    finally:
        artifact.close()

    baseline_metrics = [item.metrics for item in baseline.interactions]
    assert [item.metrics for item in first.interactions] == baseline_metrics
    assert [item.metrics for item in second.interactions] == baseline_metrics
    assert [item.p_values for item in second.permutations] == [
        item.p_values for item in first.permutations
    ]
    assert all(
        0.0 < value <= 1.0
        for item in first.permutations
        for value in item.p_values.values()
    )
