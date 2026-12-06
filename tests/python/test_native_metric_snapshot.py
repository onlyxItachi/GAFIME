from array import array

import pytest

from gafime import ComputeBudget, EngineConfig, GafimeEngine


@pytest.fixture
def installed_native():
    import os

    if os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") == "1":
        from gafime import gafime_py

        return gafime_py
    return pytest.importorskip("gafime.gafime_py")


def _engine(precision):
    return GafimeEngine(
        EngineConfig(
            backend="core",
            precision=precision,
            budget=ComputeBudget(max_comb_size=2, max_combinations_per_k=8),
            metric_names=("r2", "pearson"),
            permutation_tests=0,
            num_repeats=1,
        )
    )


FEATURES = [[float(i), float(i % 5), float((i * i) % 7)] for i in range(16)]
TARGET = [row[0] for row in FEATURES]
NAMES = ["a", "b", "c"]


@pytest.mark.parametrize(
    ("precision", "format_code"), [("fp32", "f"), ("mixed", "d"), ("fp64", "d")]
)
def test_snapshot_matches_flat_native_scores_and_owns_its_data(
    installed_native, precision, format_code
):
    report = _engine(precision).analyze(FEATURES, TARGET, NAMES)
    sequence = report.interactions
    expected = array(
        format_code,
        [
            item.metrics[name]
            for item in sequence
            for name in report.config.metric_names
        ],
    )
    values, shape = sequence.metric_snapshot()
    assert isinstance(values, memoryview)
    assert shape == (len(sequence), 2)
    assert values.format == format_code
    assert values.itemsize == expected.itemsize
    assert values.ndim == 1 and values.c_contiguous and not values.readonly
    assert values.tobytes() == expected.tobytes()
    assert isinstance(values.obj, bytearray)

    values[0] = -128.25
    second, second_shape = sequence.metric_snapshot()
    assert second.tobytes() == expected.tobytes()
    assert second_shape == shape
    with pytest.raises(ValueError, match="full native interaction view"):
        sequence.ranked(limit=1).metric_snapshot()
    with pytest.raises(ValueError, match="full native interaction view"):
        sequence.ranked().metric_snapshot()


def test_numpy_snapshot_shares_only_detached_storage_after_compiled_close(
    installed_native,
):
    np = pytest.importorskip("numpy")
    from gafime.compile import compile as gafime_compile

    config = _engine("mixed").config
    artifact = gafime_compile(FEATURES, TARGET, NAMES, config=config)
    try:
        report = artifact.analyze()
        values, shape = report.interactions.metric_snapshot()
        array_view = np.asarray(values).reshape(shape)
        assert np.shares_memory(array_view, np.frombuffer(values, dtype=np.float64))
        expected = array_view.copy()
        artifact.update_target([row[1] for row in FEATURES])
        after, _ = artifact.analyze().interactions.metric_snapshot()
        assert after.tobytes() != values.tobytes()
    finally:
        artifact.close()
    del artifact, report, values
    np.testing.assert_array_equal(array_view, expected)
    array_view[0, 0] = 125.25
    assert array_view[0, 0] == 125.25
