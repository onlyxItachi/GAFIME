"""Verify the one-copy NumPy adapter on the normal cached-analysis path."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from gafime import ComputeBudget, EngineConfig, GafimeEngine, v1_adapter


@pytest.fixture
def boundary():
    return pytest.importorskip("gafime.gafime_py")


def _engine(profile, *, cached):
    return GafimeEngine(
        EngineConfig(
            backend="cpu",
            precision=profile,
            metric_names=("pearson", "r2"),
            random_seed=19,
            num_repeats=1,
            permutation_tests=0,
            budget=ComputeBudget(
                keep_in_vram=cached, max_comb_size=2, max_combinations_per_k=2
            ),
        )
    )


def _scores(report):
    return {record.candidate_id: dict(record.metrics) for record in report.interactions}


def _arrays(dtype):
    X = np.asarray(
        [[0, 0], [1, -2], [2, 3], [3, 1], [4, 5], [5, 0], [6, -2], [7, 2]],
        dtype=dtype,
    )
    y = np.asarray([0, -1, 3, 4, 1, 0, -3, 4], dtype=dtype)
    return X, y


@pytest.mark.parametrize("profile", ["fp32", "mixed", "fp64"])
def test_native_numpy_snapshot_and_target_only_cache_reuse(
    boundary, monkeypatch, profile
):
    X, y = _arrays(np.float64 if profile == "fp64" else np.float32)
    names = [f"native_numpy_{profile}", "control"]
    oracle = _engine(profile, cached=False)
    engine = _engine(profile, cached=True)
    fallback = v1_adapter._coerce_row_major_f32_for_cache
    compile_acquired = boundary._compile_acquired_continuous
    target_refresh = v1_adapter.NativeCompiledGafime._update_target_from_acquired
    calls = []

    def count_compile(config, acquired):
        calls.append("compile")
        return compile_acquired(config, acquired)

    def count_update(artifact, acquired):
        calls.append("target")
        return target_refresh(artifact, acquired)

    def check_fallback(*args, **kwargs):
        assert not kwargs.get("include_digests", False)
        return fallback(*args, **kwargs)

    monkeypatch.setattr(boundary, "_compile_acquired_continuous", count_compile)
    monkeypatch.setattr(
        v1_adapter.NativeCompiledGafime, "_update_target_from_acquired", count_update
    )
    monkeypatch.setattr(v1_adapter, "_coerce_row_major_f32_for_cache", check_fallback)

    initial = _scores(engine.analyze(X, y, names))
    assert initial == _scores(oracle.analyze(X, y, names))
    assert initial == _scores(engine.analyze(X.copy(), y.copy(), names))
    y *= -1
    updated = _scores(engine.analyze(X, y, names))
    assert updated == _scores(oracle.analyze(X, y, names))
    assert updated != initial
    X[1, 1] = 20
    assert _scores(engine.analyze(X, y, names)) == _scores(oracle.analyze(X, y, names))
    assert calls == ["compile", "target", "compile"]


def test_read_only_numpy_view_captures_stable_cache_bytes(boundary, monkeypatch):
    X, y = _arrays(np.float32)
    view = X.view()
    view.setflags(write=False)
    names = ["read_only_alias", "control"]
    engine, oracle = _engine("fp32", cached=True), _engine("fp32", cached=False)
    old_X, old_y = X.copy(), y.copy()
    expected = _scores(oracle.analyze(old_X, old_y, names))
    acquire = boundary._acquire_contiguous_float_buffers

    def acquire_then_mutate(config, matrix, target):
        owned = acquire(config, matrix, target)
        matrix.base[4, 0] = -100
        target[4] = 70
        return owned

    monkeypatch.setattr(
        boundary, "_acquire_contiguous_float_buffers", acquire_then_mutate
    )
    assert _scores(engine.analyze(view, y, names)) == expected
    monkeypatch.setattr(boundary, "_acquire_contiguous_float_buffers", acquire)
    assert _scores(engine.analyze(old_X, old_y, names)) == expected
    assert _scores(engine.analyze(view, y, names)) == _scores(
        oracle.analyze(X, y, names)
    )
    references = [weakref.ref(source) for source in (X, y, view)]
    del X, y, view
    gc.collect()
    assert all(ref() is None for ref in references)


@pytest.mark.parametrize(
    "variant", ["strided", "byteswapped", "width", "unaligned", "gil-disabled"]
)
def test_ordinary_numpy_snapshot_remains_available(boundary, monkeypatch, variant):
    X, y = _arrays(np.float32)
    names = [f"numpy_compat_{variant}", "control"]
    expected = _scores(_engine("fp32", cached=False).analyze(X, y, names))

    if variant == "strided":
        padded = np.empty((len(X), 2 * X.shape[1]), dtype=X.dtype)
        padded[:, ::2] = X
        X = padded[:, ::2]
        assert X.flags.aligned and not X.flags.c_contiguous
    elif variant == "byteswapped":
        X, y = (array.astype(array.dtype.newbyteorder("S")) for array in (X, y))
        assert not X.dtype.isnative and not y.dtype.isnative
    elif variant == "width":
        X = X.astype(np.float64)
    elif variant == "unaligned":
        data = bytearray(1 + y.nbytes)
        unaligned = np.ndarray(y.shape, dtype=y.dtype, buffer=data, offset=1)
        unaligned[:] = y
        y = unaligned
        assert y.flags.c_contiguous and not y.flags.aligned
    else:
        monkeypatch.setattr(
            v1_adapter.sys, "_is_gil_enabled", lambda: False, raising=False
        )

    def unexpected_native(*args):
        pytest.fail("unsupported input reached native contiguous acquisition")

    monkeypatch.setattr(
        boundary, "_acquire_contiguous_float_buffers", unexpected_native
    )
    report = _engine("fp32", cached=True).analyze(X, y, names)
    assert _scores(report) == expected


@pytest.mark.parametrize(("profile", "format_code"), [("mixed", "f"), ("fp64", "d")])
def test_typed_native_boundary_checks_metadata_itself(boundary, profile, format_code):
    X, y = _arrays(np.dtype(format_code))
    payload = v1_adapter._config_payload(_engine(profile, cached=True).config)
    acquire = boundary._acquire_contiguous_float_buffers
    with pytest.raises(ValueError, match="match the X rows"):
        acquire(payload, X, y[:-1])
    with pytest.raises(ValueError, match="C-contiguous"):
        acquire(payload, X[::-1], y)
    different_width = np.float64 if profile == "mixed" else np.float32
    with pytest.raises(BufferError, match="not compatible"):
        acquire(payload, X, y.astype(different_width))
    with pytest.raises(BufferError, match="native byte order|not compatible"):
        acquire(payload, X, y.astype(y.dtype.newbyteorder("S")))

    plain = acquire(payload, X, y)
    native_format = f"@{format_code}"
    prefix_X = memoryview(X).cast("B").cast(native_format, shape=X.shape)
    prefix_y = memoryview(y).cast("B").cast(native_format)
    prefixed = acquire(payload, prefix_X, prefix_y)
    assert prefixed.feature_digest == plain.feature_digest
    assert prefixed.target_digest == plain.target_digest


def test_custom_boundary_keeps_established_numpy_byte_transport(boundary, monkeypatch):
    X, y = _arrays(np.float32)
    names = ["custom_boundary_numpy", "control"]
    expected = _scores(_engine("fp32", cached=False).analyze(X, y, names))
    calls = []

    def compile_buffers(config, features, target, *, rows, cols):
        calls.append((features, target))
        return boundary.compile_continuous_buffers(
            config, features, target, rows=rows, cols=cols
        )

    custom = SimpleNamespace(
        BOUNDARY_NAME="numpy-byte-compat",
        compile_continuous=boundary.compile_continuous,
        compile_continuous_buffers=compile_buffers,
    )
    monkeypatch.setattr(v1_adapter, "_load_boundary_for_backend", lambda _: custom)
    assert _scores(_engine("fp32", cached=True).analyze(X, y, names)) == expected
    assert calls == [(X.tobytes(), y.tobytes())]
