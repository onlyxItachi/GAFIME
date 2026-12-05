"""Validate the supported ordered target statistics lifecycle and numeric handoff."""

import inspect
import math
import struct

import pytest


@pytest.fixture
def encoder_type():
    pytest.importorskip("gafime.gafime_py")
    from gafime.subfunctions import OTSEncoder

    return OTSEncoder


@pytest.mark.parametrize("n_permutations", [0, 1, 5])
def test_training_encoding_is_seeded_and_omits_each_rows_target(
    encoder_type, n_permutations
):
    ids = [9, 3, 9, 3, 8, 9, 3]
    targets = [-3.0, 4.0, 7.0, -2.0, 31.0, 1.0, 16.0]
    settings = {
        "prior": 0.25,
        "prior_weight": 2.5,
        "seed": 137,
        "n_permutations": n_permutations,
    }
    baseline = encoder_type(**settings).fit_transform(ids, targets)
    assert isinstance(baseline, list)
    assert baseline == encoder_type(**settings).fit_transform(ids, targets)
    assert len(baseline) == len(ids)
    assert baseline[4] == 0.25
    for changed_row in range(len(ids)):
        changed = targets.copy()
        changed[changed_row] += 1000.0
        updated = encoder_type(**settings).fit_transform(ids, changed)
        assert updated[changed_row] == baseline[changed_row]
        assert all(
            actual == previous
            for row, (actual, previous) in enumerate(zip(updated, baseline))
            if ids[row] != ids[changed_row]
        )


def test_inference_uses_only_fitted_training_totals_and_reset_restores_prior(
    encoder_type,
):
    encoder = encoder_type(prior=0.25, prior_weight=2.0)
    ids = [2**32 - 1, 17, 2**32 - 1]
    assert encoder.transform(ids) == [0.25, 0.25, 0.25]
    assert not encoder.is_fitted()
    assert encoder.n_categories() == 0
    assert encoder.get_prior() == 0.25

    encoder.fit(ids, [1.0, 8.0, 3.0])
    assert encoder.is_fitted()
    assert encoder.n_categories() == 2
    assert encoder.transform([17, 42, 2**32 - 1, 17]) == pytest.approx(
        [8.5 / 3.0, 0.25, 4.5 / 4.0, 8.5 / 3.0]
    )
    assert encoder.transform([]) == []

    encoder.fit_transform([42], [4.0])
    assert encoder.transform([17, 42]) == [0.25, 1.5]
    assert encoder.n_categories() == 1
    assert encoder.fit_transform([], []) == []
    assert encoder.is_fitted()
    assert encoder.n_categories() == 0
    encoder.reset()
    assert not encoder.is_fitted()
    assert encoder.transform([17, 42]) == [0.25, 0.25]


@pytest.mark.parametrize("fit_method", ["fit", "fit_transform"])
def test_malformed_refit_leaves_previous_fit_intact(encoder_type, fit_method):
    encoder = encoder_type()
    encoder.fit([12], [6.0])
    previous = encoder.transform([12, 13])
    fit = getattr(encoder, fit_method)
    with pytest.raises(ValueError, match="same length"):
        fit([13], [])
    for target in [math.nan, math.inf, -math.inf, 1e100]:
        with pytest.raises(ValueError, match="target at row 1 must be finite"):
            fit([17, 18], [4.0, target])
    with pytest.raises((OverflowError, TypeError)):
        fit([None], [2.0])
    with pytest.raises((OverflowError, TypeError)):
        fit([-1], [2.0])
    assert encoder.is_fitted()
    assert encoder.n_categories() == 1
    assert encoder.transform([12, 13]) == previous


@pytest.mark.parametrize(
    ("kwargs", "problem"),
    [
        ({"prior": math.nan}, "prior must be finite"),
        ({"prior_weight": math.inf}, "prior_weight must be finite and positive"),
        ({"prior_weight": 0.0}, "prior_weight must be finite and positive"),
        ({"prior_weight": -1.0}, "prior_weight must be finite and positive"),
        ({"max_ordered_updates": 0}, "max_ordered_updates must be positive"),
    ],
)
def test_invalid_smoothing_parameters_are_rejected(encoder_type, kwargs, problem):
    with pytest.raises(ValueError, match=problem):
        encoder_type(**kwargs)


def test_f32_extreme_targets_and_weights_produce_finite_encodings(encoder_type):
    largest_f32 = float.fromhex("0x1.fffffep+127")
    encoder = encoder_type(
        prior=largest_f32, prior_weight=largest_f32, n_permutations=6
    )
    assert encoder.fit_transform([0, 0, 0], [largest_f32] * 3) == [largest_f32] * 3
    assert encoder.transform([0, 3]) == [largest_f32] * 2


def test_refitting_with_larger_work_does_not_leave_partial_state(encoder_type):
    import struct

    permutations = (1 << (8 * struct.calcsize("P"))) - 1
    encoder = encoder_type(n_permutations=permutations)
    encoder.fit([17], [2.0])
    old = encoder.transform([17, 37])
    with pytest.raises(ValueError, match="row/permutation count overflows"):
        encoder.fit_transform([37, 37], [2.0, 3.0])
    assert encoder.transform([17, 37]) == old


def test_default_and_caller_ordered_work_budgets_are_enforced(encoder_type):
    limit = inspect.signature(encoder_type).parameters["max_ordered_updates"]
    assert limit.kind is inspect.Parameter.KEYWORD_ONLY
    assert limit.default == 100_000_000
    default = encoder_type(n_permutations=60_000_000)
    with pytest.raises(ValueError, match="exceeding max_ordered_updates=100000000"):
        default.fit_transform([37, 37], [2.0, 3.0])
    assert not default.is_fitted()

    limited = encoder_type(n_permutations=3, max_ordered_updates=6)
    limited.fit_transform([17, 17], [2.0, 4.0])
    previous = limited.transform([17, 37])
    with pytest.raises(ValueError, match="needs 9 row updates"):
        limited.fit_transform([37, 37, 37], [2.0, 3.0, 4.0])
    assert limited.transform([17, 37]) == previous
    assert limited.fit_transform([37, 38, 39], [2.0, 3.0, 4.0]) == [0.5] * 3


def test_encoded_feature_uses_the_ordinary_numeric_core_boundary(encoder_type):
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

    encoder = encoder_type(prior=0.5, n_permutations=1)
    train_ids = [0, 0, 1, 1]
    train_targets = [0.0, 0.0, 1.0, 1.0]
    encoded = encoder.fit_transform(train_ids, train_targets)
    engine = GafimeEngine(
        EngineConfig(
            backend="cpu",
            precision="fp64",
            metric_names=("pearson",),
            num_repeats=1,
            permutation_tests=0,
            budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=1),
        )
    )
    train = engine.analyze([[value] for value in encoded], train_targets, ["category"])
    assert train.interactions[0].metrics["pearson"] == pytest.approx(math.sqrt(0.5))

    inference = encoder.transform([0, 1, 0, 1])
    report = engine.analyze(
        [[value] for value in inference], [0.0, 1.0, 0.0, 1.0], ["category"]
    )
    assert report.interactions[0].metrics["pearson"] == pytest.approx(1.0)


def test_fitted_state_has_deterministic_versioned_inference_bytes(encoder_type):
    encoder = encoder_type(prior=0.25, prior_weight=2.0, seed=137, n_permutations=5)
    largest_id = 2**32 - 1
    encoder.fit_transform([largest_id, 17, largest_id], [1.0, 8.0, 3.0])
    expected = struct.pack("<8sffQ", b"GAFOTS\x00\x01", 0.25, 2.0, 2)
    expected += struct.pack("<IQd", 17, 1, 8.0)
    expected += struct.pack("<IQd", largest_id, 2, 4.0)
    assert encoder.export_fitted_state() == expected
    reversed_fit = encoder_type(prior=0.25, prior_weight=2.0)
    reversed_fit.fit([17, largest_id, largest_id], [8.0, 3.0, 1.0])
    assert reversed_fit.export_fitted_state() == expected

    restored = encoder_type.from_fitted_state(expected)
    assert restored.is_fitted()
    assert restored.n_categories() == 2
    assert restored.export_fitted_state() == expected
    category_ids = [largest_id, 17, 99]
    assert restored.transform(category_ids) == encoder.transform(category_ids)


def test_fitted_state_preserves_empty_fit_and_extreme_f32_values(encoder_type):
    largest_f32 = float.fromhex("0x1.fffffep+127")
    encoder = encoder_type(prior=largest_f32, prior_weight=largest_f32)
    with pytest.raises(ValueError, match="unfitted"):
        encoder.export_fitted_state()
    encoder.fit([], [])
    empty = encoder_type.from_fitted_state(encoder.export_fitted_state())
    assert empty.is_fitted() and empty.n_categories() == 0
    assert empty.transform([99]) == [largest_f32]
    encoder.fit([1, 1, 1], [largest_f32] * 3)
    restored = encoder_type.from_fitted_state(encoder.export_fitted_state())
    assert restored.transform([99, 1]) == [largest_f32, largest_f32]
    restored.reset()
    with pytest.raises(ValueError, match="unfitted"):
        restored.export_fitted_state()


@pytest.mark.parametrize(
    ("offset", "replacement", "message"),
    (
        (7, b"\x02", "version"),
        (16, struct.pack("<Q", (1 << 64) - 1), "byte length"),
        (44, struct.pack("<I", 7), "strictly ordered"),
        (28, struct.pack("<Q", 0), "counts must be positive"),
        (28, struct.pack("<Q", (1 << (8 * struct.calcsize("P"))) - 1), "total count"),
        (36, struct.pack("<d", math.nan), "must be finite"),
        (36, struct.pack("<d", 1e200), "must be finite"),
        (12, struct.pack("<f", 0.0), "prior_weight must be"),
    ),
)
def test_invalid_fitted_state_rejected_without_affecting_exporter(
    encoder_type, offset, replacement, message
):
    encoder = encoder_type()
    encoder.fit([7, 8], [-2.5, 8.0])
    original = encoder.export_fitted_state()
    changed = original[:offset] + replacement + original[offset + len(replacement) :]
    with pytest.raises(ValueError, match=message):
        encoder_type.from_fitted_state(changed)
    assert encoder.export_fitted_state() == original
    assert encoder_type.from_fitted_state(original).transform(
        [7, 8]
    ) == encoder.transform([7, 8])


def test_fitted_state_rejects_truncated_records_and_mutable_input(encoder_type):
    encoder = encoder_type()
    encoder.fit([4], [1])
    state = encoder.export_fitted_state()
    with pytest.raises(ValueError, match="truncated header"):
        encoder_type.from_fitted_state(state[:23])
    for changed in (state[:-1], state + b"\x00"):
        with pytest.raises(ValueError, match="byte length"):
            encoder_type.from_fitted_state(changed)
    with pytest.raises(TypeError):
        encoder_type.from_fitted_state(bytearray(state))


def test_reloaded_inference_state_refits_using_fresh_training_settings(encoder_type):
    encoder = encoder_type(prior=0.25, prior_weight=2.0, seed=97)
    encoder.fit([7, 7], [3.0, 9.0])
    state = encoder.export_fitted_state()
    settings = {"seed": 29, "n_permutations": 2, "max_ordered_updates": 4}
    restored = encoder_type.from_fitted_state(state, **settings)
    previous = restored.transform([7, 8])
    with pytest.raises(ValueError, match="exceeding max_ordered_updates=4"):
        restored.fit_transform([8, 8, 8], [2.0, 5.0, 17.0])
    assert restored.transform([7, 8]) == previous
    fresh = encoder_type(prior=0.25, prior_weight=2.0, **settings)
    expected = fresh.fit_transform([8, 8], [2.0, 5.0])
    assert restored.fit_transform([8, 8], [2.0, 5.0]) == expected
    assert restored.export_fitted_state() == fresh.export_fitted_state()
    assert restored.transform([7]) == [0.25]


def test_reloaded_fitted_state_feeds_a_polars_file_workflow(encoder_type, tmp_path):
    pl = pytest.importorskip("polars")
    from gafime import ComputeBudget, EngineConfig, dataload

    encoder = encoder_type()
    encoder.fit([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0])
    restored = encoder_type.from_fitted_state(encoder.export_fitted_state())
    application_ids = pl.Series([0, 1, 0, 1], dtype=pl.UInt32)
    path = tmp_path / "restored-category.ipc"
    pl.DataFrame(
        {"encoded": restored.transform(application_ids), "target": [0.0, 1.0, 0.0, 1.0]}
    ).write_ipc(path)
    report = dataload(
        path,
        "target",
        config=EngineConfig(
            backend="core",
            precision="fp64",
            metric_names=("pearson",),
            num_repeats=1,
            permutation_tests=0,
            budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=1),
        ),
    )
    assert report.interactions[0].metrics["pearson"] == pytest.approx(1.0)
