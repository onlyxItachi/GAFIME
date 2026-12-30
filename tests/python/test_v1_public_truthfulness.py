from __future__ import annotations

import importlib
import os
from array import array
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

_PYTHON_SRC = Path(__file__).resolve().parents[2] / "python"
_INSTALLED_PACKAGE_MODE = os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") == "1"
if not _INSTALLED_PACKAGE_MODE and str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402
from gafime.errors import V1UnsupportedError  # noqa: E402
from gafime.v1_adapter import (  # noqa: E402
    _significance_from_native,
    analyze_arrow_with_v1_boundary,
)
from gafime import v1_adapter  # noqa: E402


class _Series:
    def __init__(self, values):
        self._values = list(values)

    def __len__(self):
        return len(self._values)

    def __getitem__(self, index):
        return self._values[index]

    def null_count(self):
        return sum(value is None for value in self._values)


class _Frame:
    def __init__(self, rows, columns):
        self._rows = [tuple(row) for row in rows]
        self.columns = list(columns)
        self.width = len(self.columns)
        self.dtypes = ["Float32"] * self.width

    def iter_rows(self):
        return iter(self._rows)

    def get_columns(self):
        return [
            _Series(row[index] for row in self._rows) for index in range(self.width)
        ]


class _ArrowSeries:
    def __init__(self, values):
        self._values = list(values)
        self.null_count = sum(value is None for value in self._values)


class _ArrowTargetFrame:
    def __init__(self, values):
        self.num_columns = 1
        self.dtypes = ["Float32"]
        self._column = _ArrowSeries(values)

    def column(self, index):
        assert index == 0
        return self._column


class _NativeReport:
    backend_name = "v1-rust-cpu"
    device = "cpu"
    is_gpu = False

    def __init__(
        self,
        *,
        metric_count=1,
        significance=False,
        pvalue=0.01,
        std=0.01,
        device="cpu",
        graph_replayed=False,
    ):
        self.metric_count = metric_count
        self.significance = significance
        self.pvalue = pvalue
        self.std = std
        self.device = device
        self.is_gpu = device != "cpu"
        self.backend_name = f"v1-{device}-cabi" if self.is_gpu else "v1-rust-cpu"
        self.graph_replayed = graph_replayed
        self.pvalue_calls = 0
        self.mean_calls = 0
        self.std_calls = 0

    def __len__(self):
        return 1

    def combo(self, index):
        assert index == 0
        return [0]

    def metric_values(self, index):
        assert index == 0
        return [1.0] * self.metric_count

    def candidate_id(self, index):
        assert index == 0
        return 7

    def ranked_indices(self, *, metric_index=None, descending=True, limit=None):
        return [0]

    def has_significance(self):
        return self.significance

    def significance_rows(self):
        return [0]

    def significance_pvalues(self):
        self.pvalue_calls += 1
        return [[self.pvalue] * self.metric_count]

    def significance_means(self):
        self.mean_calls += 1
        return [[1.0] * self.metric_count]

    def significance_stds(self):
        self.std_calls += 1
        return [[self.std] * self.metric_count]


class _NativeArtifact:
    def __init__(self, config, *, honor_graph=True):
        self.config = config
        self.device = str(config["backend"]).replace("core", "cpu")
        self.is_gpu = self.device in {"cuda", "rocm", "hip", "metal"}
        self.backend_name = f"v1-{self.device}-cabi" if self.is_gpu else "v1-rust-cpu"
        requested = bool(config.get("compile_flags", {}).get("graph", False))
        self.graph_requested = requested and honor_graph
        self.closed = False
        self.updated_targets = []

    def analyze(self):
        return _NativeReport(
            metric_count=len(self.config["metric_names"]),
            significance=(
                int(self.config["permutation_tests"]) > 0
                or int(self.config["num_repeats"]) > 1
            ),
            device=self.device,
            graph_replayed=self.graph_requested,
        )

    def close(self):
        self.closed = True

    def update_target(self, target):
        self.updated_targets.append(list(target))


def _boundary(*, honor_graph=True):
    configured_calls = []
    raw_arrow_calls = []
    artifacts = []

    def compile_continuous(config, features, target, *, rows, cols):
        configured_calls.append(
            {
                "config": config,
                "features": list(features),
                "target": list(target),
                "rows": rows,
                "cols": cols,
            }
        )
        artifact = _NativeArtifact(config, honor_graph=honor_graph)
        artifacts.append(artifact)
        return artifact

    def analyze_continuous_arrow(
        feature_frame,
        target_frame,
        *,
        precision,
        max_arity,
        max_combinations_per_k,
        metric_ids,
        random_seed,
    ):
        raw_arrow_calls.append(
            {
                "precision": precision,
                "max_arity": max_arity,
                "max_combinations_per_k": max_combinations_per_k,
                "metric_ids": metric_ids,
                "random_seed": random_seed,
            }
        )
        return _NativeReport(metric_count=len(metric_ids))

    return SimpleNamespace(
        BOUNDARY_NAME="fake-gafime-py",
        compile_continuous=compile_continuous,
        analyze_continuous_arrow=analyze_continuous_arrow,
        configured_calls=configured_calls,
        raw_arrow_calls=raw_arrow_calls,
        artifacts=artifacts,
    )


def _frames(*, target=(1.0, 2.0, 3.0)):
    features = _Frame([(1.0,), (2.0,), (3.0,)], ["x"])
    target_frame = _Frame([(value,) for value in target], ["y"])
    return features, target_frame


def test_arrow_routes_full_config_through_normal_boundary(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, target = _frames()
    config = EngineConfig(
        backend="cuda",
        metric_names=("pearson",),
        permutation_tests=7,
        num_repeats=1,
        mi_bins=24,
        budget=ComputeBudget(max_comb_size=1, keep_in_vram=False),
    )

    report = analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert boundary.raw_arrow_calls == []
    assert len(boundary.configured_calls) == 1
    payload = boundary.configured_calls[0]["config"]
    assert payload["backend"] == "cuda"
    assert payload["permutation_tests"] == 7
    assert payload["mi_bins"] == 24
    assert len(report.permutations) == 1
    assert len(report.stability) == 0
    assert report.backend.device == "cuda"


def test_arrow_cpu_shortcut_is_used_only_for_compatible_config(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, target = _frames()
    config = EngineConfig(
        backend="cpu",
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
    )

    report = analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert len(boundary.raw_arrow_calls) == 1
    assert boundary.configured_calls == []
    assert boundary.raw_arrow_calls[0]["random_seed"] == 7
    assert report.backend.device == "cpu"


@pytest.mark.parametrize(
    "columns,max_arity,max_combinations,cap_warnings",
    [
        (
            16,
            3,
            4,
            [
                "Unary combinations capped by max_combinations_per_k.",
                "k=2 combinations capped by max_combinations_per_k.",
                "k=3 combinations capped by max_combinations_per_k.",
            ],
        ),
        (3, 3, 64, []),
        (
            2,
            3,
            64,
            ["max_comb_size exceeds feature count; will cap to n_features."],
        ),
    ],
)
@pytest.mark.parametrize("overflow", [False, True])
def test_arrow_shortcut_preserves_cap_and_overflow_warnings(
    monkeypatch, columns, max_arity, max_combinations, cap_warnings, overflow
):
    boundary = _boundary()
    raw_analyze = boundary.analyze_continuous_arrow

    def analyze_with_diagnostics(*args, **kwargs):
        native_report = raw_analyze(*args, **kwargs)
        if overflow:
            native_report.interaction_diagnostics_available = True
            native_report.interaction_overflow_candidate_count = 1
            native_report.interaction_overflow_max_rows = 2
            native_report.rows = 3
        return native_report

    monkeypatch.setattr(boundary, "analyze_continuous_arrow", analyze_with_diagnostics)
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    names = [f"x{index}" for index in range(columns)]
    features = _Frame([(float(row),) * columns for row in range(3)], names)
    target = _Frame([(1.0,), (2.0,), (3.0,)], ["y"])
    config = EngineConfig(
        backend="cpu",
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(
            max_comb_size=max_arity, max_combinations_per_k=max_combinations
        ),
    )

    report = analyze_arrow_with_v1_boundary(config, features, target, names)

    expected_warnings = list(cap_warnings)
    if overflow:
        expected_warnings.append(
            "Finite-input mixed interaction materialization overflowed for "
            "1 surfaced candidate(s); the worst candidate lost 2 of 3 sample rows. "
            "Scores cannot recover those values; inspect "
            "InteractionResult.interaction_overflow_rows."
        )
    assert report.warnings == expected_warnings
    assert len(boundary.raw_arrow_calls) == 1
    assert boundary.configured_calls == []
    assert report.decision.signal_detected is True
    assert report.decision.message == "v1 continuous Arrow ingest path executed."


@pytest.mark.parametrize("seed", [7, 123, (1 << 129) + 123, -((1 << 129) + 123)])
def test_arrow_shortcut_preserves_python_integer_seed(monkeypatch, seed):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, target = _frames()
    config = EngineConfig(
        backend="cpu", permutation_tests=0, num_repeats=1, random_seed=seed
    )

    analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert boundary.raw_arrow_calls[0]["random_seed"] == seed


def test_arrow_shortcut_none_seed_uses_fresh_entropy_each_time(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    seeds = [(1 << 200) + 7, (1 << 200) + 123]
    entropy = iter(seeds)
    monkeypatch.setattr(v1_adapter, "_fresh_random_seed", lambda: next(entropy))
    features, target = _frames()
    config = EngineConfig(
        backend="cpu", permutation_tests=0, num_repeats=1, random_seed=None
    )

    for _ in seeds:
        analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert [call["random_seed"] for call in boundary.raw_arrow_calls] == seeds


@pytest.mark.parametrize("mismatch", ["features", "target", "unknown"])
def test_arrow_shortcut_requires_matching_source_dtype(monkeypatch, mismatch):
    # Assert dispatch, not a resident-cache hit from an earlier fake boundary.
    monkeypatch.setenv("GAFIME_V1_ANALYZE_CACHE_SIZE", "0")
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, target = _frames()
    if mismatch == "unknown":
        del features.dtypes
    else:
        frame = features if mismatch == "features" else target
        frame.dtypes = ["Float64"]
    config = EngineConfig(backend="cpu", permutation_tests=0, num_repeats=1)

    analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert boundary.raw_arrow_calls == []
    assert len(boundary.configured_calls) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"stability_std_threshold": 0.2},
        {"stability_std_threshold": -0.1},
        {"stability_std_threshold": float("nan")},
        {"stability_std_threshold": float("inf")},
        {"permutation_p_threshold": 2.0},
        {"permutation_p_threshold": -0.1},
        {"permutation_p_threshold": float("nan")},
        {"permutation_p_threshold": float("inf")},
        {"significance_top_n": 25},
        {"significance_top_n": 0},
        {"significance_top_n": -1},
        {"significance_top_n": 1 << 32},
        {"mi_bins": 24},
        {"mi_bins": 1},
        {"mi_bins": -1},
        {"mi_bins": 1 << 32},
        {"budget": ComputeBudget(max_comb_size=-1)},
        {"budget": ComputeBudget(max_comb_size=0)},
        {"budget": ComputeBudget(max_comb_size=1 << 32)},
        {"budget": ComputeBudget(max_combinations_per_k=-1)},
        {"budget": ComputeBudget(max_combinations_per_k=0)},
        {"budget": ComputeBudget(max_combinations_per_k=1 << 64)},
    ],
)
def test_arrow_shortcut_defers_omitted_fields_and_counts_to_configured_boundary(
    monkeypatch, changes
):
    monkeypatch.setenv("GAFIME_V1_ANALYZE_CACHE_SIZE", "0")
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, target = _frames()
    # No MI or significance work: universal config validation still applies.
    config = EngineConfig(
        backend="cpu", metric_names=("pearson",), permutation_tests=0,
        num_repeats=1, **changes,
    )

    analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert boundary.raw_arrow_calls == []
    assert len(boundary.configured_calls) == 1
    payload = boundary.configured_calls[0]["config"]
    expected = v1_adapter._config_payload(config)
    assert {key: payload[key] for key in expected} == expected


@pytest.mark.parametrize("field", ["max_comb_size", "max_combinations_per_k"])
@pytest.mark.parametrize("value", [None, True, 1.5, "2", float("inf")])
def test_arrow_shortcut_does_not_normalize_unusual_count_types(field, value):
    config = EngineConfig(
        backend="cpu", permutation_tests=0, num_repeats=1,
        budget=ComputeBudget(**{field: value}),
    )

    assert not v1_adapter._raw_arrow_config_supported(config)


@pytest.mark.parametrize(
    "max_arity,max_combinations", [(1, 1), (2, 5000), ((1 << 32) - 1, (1 << 64) - 1)]
)
def test_arrow_shortcut_accepts_representable_positive_counts(max_arity, max_combinations):
    config = EngineConfig(
        backend="cpu", permutation_tests=0, num_repeats=1,
        budget=ComputeBudget(
            max_comb_size=max_arity, max_combinations_per_k=max_combinations,
        ),
    )

    assert v1_adapter._raw_arrow_config_supported(config)


@pytest.mark.parametrize(
    "config",
    [
        EngineConfig(
            backend="CPU", metric_names=("pearson",), permutation_tests=0, num_repeats=1
        ),
        EngineConfig(
            backend="cpu",
            metric_names=("pearson",),
            permutation_tests=-1,
            num_repeats=1,
        ),
        EngineConfig(
            backend="cpu", metric_names=("pearson",), permutation_tests=0, num_repeats=0
        ),
    ],
)
def test_arrow_shortcut_does_not_normalize_config_semantics(monkeypatch, config):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, target = _frames()

    analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert boundary.raw_arrow_calls == []
    assert len(boundary.configured_calls) == 1
    payload = boundary.configured_calls[0]["config"]
    assert payload["backend"] == config.backend
    assert payload["permutation_tests"] == config.permutation_tests
    assert payload["num_repeats"] == config.num_repeats


def test_arrow_target_validation_supports_property_protocol(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features, _ = _frames()
    target = _ArrowTargetFrame([1.0, 2.0, 3.0])
    config = EngineConfig(backend="cpu", permutation_tests=0, num_repeats=1)

    report = analyze_arrow_with_v1_boundary(config, features, target, ["x"])

    assert len(boundary.raw_arrow_calls) == 1
    assert report.backend.device == "cpu"


@pytest.mark.parametrize(
    "target_frame, message",
    [
        (_Frame([(1.0, 2.0)], ["y", "extra"]), "exactly one column"),
        (_Frame([(1.0,), (None,)], ["y"]), "must not contain null"),
    ],
)
def test_arrow_rejects_invalid_target_before_native_call(
    monkeypatch, target_frame, message
):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    features = _Frame([(1.0,), (2.0,)], ["x"])
    config = EngineConfig(backend="cpu", permutation_tests=0, num_repeats=1)

    with pytest.raises(ValueError, match=message):
        analyze_arrow_with_v1_boundary(config, features, target_frame, ["x"])

    assert boundary.raw_arrow_calls == []
    assert boundary.configured_calls == []


@pytest.mark.parametrize(
    "target_data, message",
    [
        ({"y": [1.0, 2.0], "extra": [3.0, 4.0]}, "exactly one column"),
        ({"y": [1.0, None]}, "null target values"),
    ],
)
def test_native_arrow_boundary_rejects_invalid_target(target_data, message):
    if _INSTALLED_PACKAGE_MODE:
        import polars as pl
        import gafime.gafime_py as boundary
    else:
        pl = pytest.importorskip("polars")
        boundary = pytest.importorskip("gafime.gafime_py")
    features = pl.DataFrame({"x": [1.0, 2.0]}).cast(pl.Float32).rechunk()
    target = pl.DataFrame(target_data).cast(pl.Float32).rechunk()

    with pytest.raises(ValueError, match=message):
        boundary.analyze_continuous_arrow(
            features,
            target,
            max_arity=1,
            max_combinations_per_k=2,
            metric_ids=[1],
        )


def test_removed_plan_flag_and_projection_rejected(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    config = EngineConfig(backend="cpu", permutation_tests=0, num_repeats=1)

    with pytest.raises(TypeError, match="plan"):
        CompileFlags(plan=False)
    with pytest.raises(TypeError):
        CompileFlags(True)
    with pytest.raises(TypeError):
        v1_adapter.NativeCompiledGafime(config, [], object(), "custom", False)

    class LegacyFlags:
        plan = True

    with pytest.raises(TypeError, match="plan.*removed"):
        GafimeEngine(config).compile(
            [[1.0], [2.0]], [1.0, 2.0], ["x"], flags=LegacyFlags()
        )
    artifact = GafimeEngine(config).compile([[1.0], [2.0]], [1.0, 2.0], ["x"])
    try:
        with pytest.raises(AttributeError):
            _ = artifact.scenario_plan
        assert boundary.configured_calls[0]["config"]["compile_flags"] == {
            "graph": False,
            "export": False,
        }
    finally:
        artifact.close()


@pytest.mark.parametrize("module", ["gafime.compile.scenario", "gafime.compile.exports"])
def test_removed_compiled_compatibility_modules_are_not_importable(module):
    with pytest.raises(ModuleNotFoundError, match=module.replace(".", r"\.")):
        importlib.import_module(module)


@pytest.mark.parametrize("backend_name", ["cpu", "metal"])
def test_graph_request_rejects_unsupported_backend(monkeypatch, backend_name):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    precision = "fp32" if backend_name == "metal" else "mixed"
    config = EngineConfig(
        backend=backend_name,
        precision=precision,
        permutation_tests=0,
        num_repeats=1,
    )

    with pytest.raises(V1UnsupportedError, match="graph=True.*unsupported"):
        GafimeEngine(config).compile(
            [[1.0], [2.0]], [1.0, 2.0], ["x"], flags=CompileFlags(graph=True)
        )

    assert boundary.configured_calls == []


def test_graph_request_requires_native_activation_and_replay(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    config = EngineConfig(backend="cuda", permutation_tests=0, num_repeats=1)

    artifact = GafimeEngine(config).compile(
        [[1.0], [2.0]], [1.0, 2.0], ["x"], flags=CompileFlags(graph=True)
    )
    assert artifact.graph_requested is True
    assert artifact.graph_replayed is False
    artifact.analyze()
    assert artifact.graph_replayed is True
    assert boundary.configured_calls[0]["config"]["compile_flags"]["graph"] is True

    no_graph_boundary = _boundary(honor_graph=False)
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: no_graph_boundary)
    with pytest.raises(V1UnsupportedError, match="does not expose activated graph"):
        GafimeEngine(config).compile(
            [[1.0], [2.0]], [1.0, 2.0], ["x"], flags=CompileFlags(graph=True)
        )
    assert no_graph_boundary.artifacts[0].closed is True


def test_graph_replay_state_resets_before_each_execution(monkeypatch):
    boundary = _boundary()
    monkeypatch.setattr(v1_adapter, "_load_boundary", lambda: boundary)
    config = EngineConfig(backend="cuda", permutation_tests=0, num_repeats=1)
    artifact = GafimeEngine(config).compile(
        [[1.0], [2.0]], [1.0, 2.0], ["x"], flags=CompileFlags(graph=True)
    )

    artifact.analyze()
    assert artifact.graph_replayed is True
    artifact.update_target([2.0, 1.0])
    assert artifact.graph_replayed is False

    artifact.native_handle.analyze = lambda: _NativeReport(
        metric_count=1,
        device="cuda",
        graph_replayed=False,
    )
    with pytest.raises(V1UnsupportedError, match="did not confirm graph replay"):
        artifact.analyze()
    assert artifact.graph_replayed is False


def test_permutation_only_reports_and_gates_only_permutation():
    native = _NativeReport(significance=True, pvalue=0.01, std=9.0)
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=9,
        num_repeats=1,
    )

    stability, permutations, decision = _significance_from_native(native, ["x"], config)

    assert stability == []
    assert len(permutations) == 1
    assert decision.signal_detected is True
    assert "permutation" in decision.message
    assert "stability" not in decision.message
    assert native.pvalue_calls == 1
    assert native.mean_calls == native.std_calls == 0


def test_stability_only_reports_and_gates_only_stability():
    native = _NativeReport(significance=True, pvalue=9.0, std=0.01)
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=3,
    )

    stability, permutations, decision = _significance_from_native(native, ["x"], config)

    assert len(stability) == 1
    assert permutations == []
    assert decision.signal_detected is True
    assert "stability" in decision.message
    assert "permutation" not in decision.message
    assert native.pvalue_calls == 0
    assert native.mean_calls == native.std_calls == 1


@pytest.mark.parametrize(
    ("precision", "expected_signal"),
    [("fp32", True), ("mixed", False), ("fp64", False)],
)
def test_significance_threshold_comparison_uses_profile_result_lane(
    precision, expected_signal
):
    rounded_boundary = array("f", (0.05,))[0]
    assert rounded_boundary > 0.05
    native = _NativeReport(
        significance=True,
        pvalue=rounded_boundary,
        std=rounded_boundary,
    )
    config = EngineConfig(
        precision=precision,
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=2,
        permutation_p_threshold=0.05,
        stability_std_threshold=0.05,
    )

    _stability, _permutations, decision = _significance_from_native(
        native, ["x"], config
    )

    assert decision.signal_detected is expected_signal


@pytest.mark.parametrize(("observed", "mean"), [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
def test_stability_only_zero_effect_does_not_detect_signal(observed, mean):
    native = _NativeReport(significance=True, std=0.0)
    native.metric_values = lambda _index: [observed]
    native.significance_means = lambda: [[mean]]
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=3,
    )

    stability, permutations, decision = _significance_from_native(native, ["x"], config)

    assert len(stability) == 1
    assert permutations == []
    assert decision.signal_detected is False
    assert "non-zero observed/mean effects" in decision.message


def test_lazy_views_and_significance_share_one_isolated_name_snapshot():
    class Label(str):
        def __str__(self):
            conversions.append(self)
            return super().__str__()

    conversions = []
    native = _NativeReport(significance=True)
    native.combo = lambda index: [0, 2]
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=2,
        enable_time_series_functions=True,
    )
    source = [Label("base"), Label("unused"), Label("base")]
    report = v1_adapter._diagnostic_from_native_report(
        config, native, source, [], generated_feature_start=2
    )
    assert conversions == source
    source[0] = "changed"
    assert report.feature_names[0] == "base"
    report.feature_names.clear()
    view = report.interactions
    ranked = view.top_k(1)
    assert ranked._feature_names is view._feature_names
    for row in (view[0], ranked[0], report.stability[0], report.permutations[0]):
        assert row.expression == "base*base"
        assert row.candidate_id == "time_series:7"
    assert len(conversions) == 3
    refreshed = v1_adapter._diagnostic_from_native_report(
        config, native, source, [], generated_feature_start=2
    )
    assert refreshed.interactions[0].expression == "changed*base"
    assert view[0].expression == "base*base"


@pytest.mark.parametrize("replacement", [[], ["replaced"]])
def test_compiled_report_freezes_column_references_before_formatting(replacement):
    class Alias(str):
        def __str__(self):
            names[1:] = replacement
            return super().__str__()

    names = [Alias("first"), "original"]
    native = _NativeReport(significance=True)
    native.combo = lambda index: [1]
    config = EngineConfig(metric_names=("pearson",), permutation_tests=3, num_repeats=2)
    handle = _NativeArtifact({"backend": "core"})
    handle.analyze = lambda: native
    compiled = v1_adapter.NativeCompiledGafime(config, names, handle, "custom")
    report = compiled.analyze()
    compiled.close()
    assert names[1:] == replacement
    assert report.feature_names == ["first", "original"]
    view = report.interactions
    for row in (view[0], view.top_k(1)[0], report.stability[0], report.permutations[0]):
        assert row.expression == "original"


def test_generated_start_is_resolved_once_for_rows_and_significance():
    class Boundary:
        reads = 0

        def __index__(self):
            self.reads += 1
            if self.reads > 1:
                raise AssertionError("re-read caller boundary")
            return 2

    start = Boundary()
    native = _NativeReport(significance=True)
    native.combo = lambda index: [0, 2]
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=2,
        enable_time_series_functions=True,
    )
    report = v1_adapter._diagnostic_from_native_report(
        config, native, ["a", "b", "lag"], [], generated_feature_start=start
    )
    view = report.interactions
    for row in (view[0], view.top_k(1)[0], report.stability[0], report.permutations[0]):
        assert row.candidate_id == "time_series:7"
    assert start.reads == 1


def test_snapshot_resolves_generated_aliases_in_every_report_reader():
    class MutableName:
        text = "path"

        def __str__(self):
            return self.text

    class Label(str):
        def __str__(self):
            return self

    native = _NativeReport(significance=True)
    native.combo = lambda index: [-1]
    native.decision_path_params = lambda feature: {"column": feature}
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=2,
        enable_decision_path_functions=True,
    )
    name = MutableName()
    report = v1_adapter._diagnostic_from_native_report(
        config, native, [0, Label("raw"), name], [], generated_feature_start=2
    )
    name.text = "changed"
    assert report.feature_names == ["0", "raw", "path"]
    assert all(type(value) is str for value in report.feature_names)
    for row in (report.interactions[0], report.stability[0], report.permutations[0]):
        assert row.combo == (2,)
        assert row.candidate_id == "decision_path:7"
        assert row.params["column"] == 2
        assert row.expression == "path"


@pytest.mark.parametrize("bad", [1, -2, 0.25])
def test_native_significance_rejects_invalid_feature_indices(bad):
    native = _NativeReport(significance=True)
    native.combo = lambda index: [0, bad]
    config = EngineConfig(metric_names=("pearson",), permutation_tests=3)
    with pytest.raises((TypeError, IndexError)):
        v1_adapter._diagnostic_from_native_report(config, native, ["x"], [])


def test_significance_identity_matches_generated_interaction_family():
    native = _NativeReport(significance=True, pvalue=0.01, std=0.01)
    native.combo = lambda index: [1]
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=2,
        enable_time_series_functions=True,
    )

    stability, permutations, _decision = _significance_from_native(
        native,
        ["base", "base_lag1"],
        config,
        generated_feature_start=1,
    )

    assert stability[0].family == permutations[0].family == "time_series"
    assert stability[0].candidate_id == permutations[0].candidate_id == "time_series:7"
    assert stability[0].expression == permutations[0].expression == "base_lag1"


def test_significance_family_ignores_generated_looking_base_name():
    native = _NativeReport(significance=True, pvalue=0.01, std=0.01)
    native.combo = lambda index: [0]
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=2,
        enable_decision_path_functions=True,
    )

    stability, permutations, _decision = _significance_from_native(
        native,
        ["path[raw]", "path[generated]"],
        config,
        generated_feature_start=1,
    )

    assert stability[0].family == permutations[0].family == "interaction"
    assert stability[0].candidate_id == permutations[0].candidate_id == "interaction:7"


def test_requested_significance_cannot_fall_back_to_interaction_success():
    native = _NativeReport(significance=False)
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=1,
    )

    with pytest.raises(V1UnsupportedError, match="requested permutation"):
        _significance_from_native(native, ["x"], config)


def test_requested_significance_requires_exact_row_shape():
    native = _NativeReport(significance=True)
    native.significance_pvalues = lambda: []
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=1,
    )

    with pytest.raises(V1UnsupportedError, match="row count 0.*row count 1"):
        _significance_from_native(native, ["x"], config)


@pytest.mark.parametrize("pvalue", [float("nan"), -0.1, 1.1])
def test_permutation_reporting_rejects_invalid_pvalues(pvalue):
    native = _NativeReport(significance=True, pvalue=pvalue)
    config = EngineConfig(
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=1,
    )

    with pytest.raises(V1UnsupportedError, match=r"p-values in \[0, 1\]"):
        _significance_from_native(native, ["x"], config)
