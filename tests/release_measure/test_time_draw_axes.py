"""Host-only maxT checks using synthetic reports and no installed payload."""

from dataclasses import dataclass, replace
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest


@dataclass(frozen=True)
class Budget:
    max_comb_size: int = 2
    top_features_for_higher_k: int = 50
    max_combinations_per_k: int = 5000
    keep_in_vram: bool = True


@dataclass
class Config:
    precision: str
    metric_names: tuple
    permutation_tests: int = 33
    num_repeats: int = 1
    permutation_p_threshold: float = 2 / 34
    stability_std_threshold: float = 0.1
    random_seed: int = 201
    budget: Budget = Budget()
    significance_top_n: int = 50
    mi_bins: int = 96
    mi_approximate: bool = False


@dataclass
class Row:
    combo: tuple
    candidate_id: str
    metrics: dict
    interaction_overflow_rows: int
    precision_diagnostics_available: bool = True
    source_nonfinite: bool = False


class Interactions(list):
    def metric_snapshot(self):
        table = np.array([list(row.metrics.values()) for row in self], dtype=self.dtype)
        return memoryview(table.ravel()), table.shape


@dataclass
class Report:
    backend: NS
    interactions: Interactions
    permutations: list
    stability: list
    decision: NS


def report(config, draw=None):
    rows = Interactions()
    rows.dtype = np.float32 if config.precision == "fp32" else np.float64
    permutations = []
    # Exactly one tied draw. Remaining draws are strictly weaker.
    value = 0.5 if draw in (None, 0) else 0.25
    p = float(rows.dtype(2) / rows.dtype(34))
    combos = [(0,), (1,), (2,), (3,), (1, 0), (2, 0), (0, 3), (1, 2), (3, 1), (2, 3)]
    for i, combo in enumerate(combos):
        failed = config.precision != "mixed" and i in (0, 1, 5, 6, 7, 8)
        scores, pvalues = {}, {}
        for name in config.metric_names:
            invalid = failed and name in ("pearson", "r2")
            signed = draw is not None and name in ("pearson", "spearman")
            score = value**2 if name == "r2" else -value if signed else value
            scores[name] = float("nan") if invalid else score
            pvalues[name] = 1.0 if invalid else p
        row = Row(combo, f"interaction:{i}", scores, 2 if i == 4 else 0)
        rows.append(row)
        if draw is None and not (failed and config.metric_names == ("pearson",)):
            permutations.insert(
                0, NS(candidate_id=row.candidate_id, combo=combo, p_values=pvalues)
            )
    if draw is not None:
        rows.reverse()
    backend = NS(
        selected_backend="core", is_gpu=False, effective_precision=config.precision
    )
    return Report(backend, rows, permutations, [], NS(signal_detected=True))


@pytest.fixture
def runner(monkeypatch):
    class Control:
        def __init__(self, config):
            assert config.permutation_tests == 0 and config.num_repeats == 1
            self.config = config
            self.draw = -1

        def compile(self, x, y):
            return self

        def update_target(self, y):
            self.draw += 1

        def analyze(self):
            return report(self.config, self.draw)

        def close(self):
            pass

    # This fixture exercises report semantics without a Linux worker.
    # Keep RSS unavailable even on Linux so accidental sampling fails.
    monkeypatch.setitem(sys.modules, "resource", NS())
    monkeypatch.setitem(
        sys.modules,
        "gafime",
        NS(
            GafimeEngine=Control,
            EngineConfig=Config,
            ComputeBudget=Budget,
            gafime_py=None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "gafime.recipes",
        NS(
            FeatureRecipe=None,
            FeatureTerm=None,
            compile_recipes=None,
            score_recipes=None,
        ),
    )
    path = Path(__file__).with_name("time_draw_axes.py")
    spec = importlib.util.spec_from_file_location("axes", path)
    axes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(axes)
    axes.tools = runpy.run_path(str(path.with_name("time_core_statistics.py")))
    return axes


def verify(runner, config, observed):
    x, y = runner.fixture(128, config.precision, "overflow")
    return runner.verify_draws(
        config, x, y, observed, 10, "overflow", runner.tools["digest"]
    )


@pytest.mark.parametrize("profile", ["fp32", "fp64", "mixed"])
@pytest.mark.parametrize("label", ["pearson", "all"])
def test_overflow_classification_and_public_counts(runner, profile, label):
    config = Config(profile, runner.METRICS[label])
    observed = report(config)
    table = runner.snapshot(observed, config, 10, "overflow")
    key = runner.report_key(observed, table, runner.tools)
    oracle = verify(runner, config, observed)
    json.dumps([key, oracle], allow_nan=False)
    if profile == "mixed":
        assert key == runner.tools["report_key"](observed)
        assert "nan_scores" not in oracle
        assert oracle["counts"] == [[1] * len(config.metric_names)] * 10
    else:
        # The original report remains unchanged. The finite-only helper
        # should still reject it unless the validated cells are tagged.
        with pytest.raises(ValueError):
            runner.tools["report_key"](observed)
        if label == "pearson":
            assert oracle["selected_rows"] == [2, 3, 4, 9]
            assert oracle["counts"] == [[1]] * 4
            assert len(oracle["nan_scores"]) == 6
        else:
            assert oracle["selected_rows"] == list(range(10))
            assert len(oracle["nan_scores"]) == 12
            assert oracle["counts"][0] == [1, 1, 33, 33]
            assert oracle["counts"][4] == [1, 1, 1, 1]
    assert oracle["checked"] == len(observed.permutations) * len(config.metric_names)


def test_rejects_unexpected_nonfinites_and_missing_failures(runner):
    config = Config("fp64", runner.METRICS["all"])
    observed = report(config)
    with pytest.raises(RuntimeError, match="nonfinite"):
        runner.snapshot(observed, config, 10, "screen")
    for i, name, value in (
        (0, "pearson", 0.0),
        (0, "r2", np.inf),
        (0, "spearman", np.nan),
        (4, "pearson", np.nan),
        (3, "mutual_info", -np.inf),
    ):
        observed = report(config)
        observed.interactions[i].metrics[name] = value
        with pytest.raises(RuntimeError, match="classification"):
            runner.snapshot(observed, config, 10, "overflow")
    observed = report(config)
    observed.interactions[4].interaction_overflow_rows = 0
    with pytest.raises(RuntimeError, match="diagnosis"):
        runner.snapshot(observed, config, 10, "overflow")
    observed = report(config)
    table = runner.snapshot(observed, config, 10, "overflow")
    observed.permutations[0].p_values["pearson"] = np.nan
    with pytest.raises(ValueError):
        runner.report_key(observed, table, runner.tools)


def test_rejects_wrong_shortlist_values_and_decision(runner):
    config = Config("fp32", runner.METRICS["all"])
    observed = report(config)
    observed.permutations[-1].p_values["pearson"] = 0.0
    with pytest.raises(RuntimeError, match="maxT mismatch"):
        verify(runner, config, observed)
    observed = report(config)
    observed.decision.signal_detected = False
    with pytest.raises(RuntimeError, match="decision"):
        verify(runner, config, observed)
    config = Config("fp32", runner.METRICS["pearson"])
    observed = report(config)
    observed.permutations[0].candidate_id = "interaction:0"
    with pytest.raises(RuntimeError, match="shortlist"):
        verify(runner, config, observed)


def test_joint_decision_uses_selected_stability_rows(runner):
    config = Config("fp32", ("pearson",), num_repeats=3)
    observed = report(config)
    observed.stability = [
        NS(
            candidate_id=p.candidate_id,
            combo=p.combo,
            metrics_mean={"pearson": 0.5},
            metrics_std={"pearson": 0.2},
        )
        for p in reversed(observed.permutations)
    ]
    observed.decision.signal_detected = False
    verify(runner, config, observed)
    observed.stability[0].metrics_std["pearson"] = float(np.float32(0.1))
    with pytest.raises(RuntimeError, match="decision"):
        verify(runner, config, observed)


@pytest.mark.parametrize(
    "shape, family",
    [
        ("signal-default", 21),
        ("signal-fixed", 6),
        ("signal-screen", 12),
        ("signal-masked", 12),
        ("screen", 12),
        ("partial", 6),
        ("overflow", 10),
    ],
)
def test_case_settings_and_inputs(runner, shape, family):
    defaults = ("pearson", "spearman", "mutual_info", "r2")
    runner.EngineConfig = lambda backend, **kwargs: Config(
        "mixed",
        defaults,
        permutation_tests=25,
        num_repeats=3,
        permutation_p_threshold=0.05,
        **{"random_seed": 7, **kwargs},
    )
    x, y = runner.fixture(1025, "mixed", shape)
    args = NS(draws=25, bootstrap=3)
    config, width = runner.settings(args, "mixed", shape, "default", x.shape[1])
    assert config.metric_names == defaults and family == width
    if shape in runner.SIGNALS:
        assert config.budget.keep_in_vram and config.random_seed == 7
        assert config.significance_top_n == 50
        assert x.dtype == y.dtype == np.float32
        assert np.corrcoef(x[:, 0], y)[0, 1] < -0.95
        masks = (~np.isfinite(x)).sum(axis=0).tolist()
        assert masks == ([0, 61, 0, 34, 0, 24] if shape == "signal-masked" else [0] * 6)
    else:
        assert not config.budget.keep_in_vram and config.random_seed == 201
        assert config.significance_top_n == width


def test_lookup_and_snapshot_independence(runner):
    config = Config("fp32", ("pearson",), random_seed=7)
    rows = Interactions(
        [Row((i,), f"interaction:{10 + i}", {"pearson": -1.0}, 0) for i in range(2)]
    )
    rows.dtype = np.float32
    rows.native_handle = NS(
        metric_ids=[1],
        candidate_id=lambda i: 10 + i,
        combo=lambda i: [i],
        metric_values=lambda i: [-1.0],
        significance_rows=lambda: [1, 0],
    )
    backend = NS(selected_backend="core", is_gpu=False, effective_precision="fp32")
    p = float(np.float32(2 / 34))
    perms = [
        NS(candidate_id=row.candidate_id, p_values={"pearson": p}, combo=row.combo)
        for row in reversed(rows)
    ]
    observed = Report(backend, rows, perms, [], NS(signal_detected=True))
    x = np.zeros((5, 2), np.float32)
    table = runner.snapshot(observed, config, 2, "signal-fixed")
    details = runner.check_signal(config, observed, x, table)
    assert details["p_values"] == [details["p_limit"]] == [p]
    assert details["metric_ids"] == [1] and details["anchor"] == "interaction:10"
    rows.native_handle.metric_ids = [2]
    with pytest.raises(RuntimeError, match="metric IDs"):
        runner.check_signal(config, observed, x, table)
    rows.native_handle.metric_ids = [1]
    rows.native_handle.combo = lambda i: [i + 1]
    with pytest.raises(RuntimeError, match="lookup"):
        runner.check_signal(config, observed, x, table)
    rows.native_handle.combo = lambda i: [i]
    rows.metric_snapshot = lambda: (memoryview(table.ravel()), table.shape)
    with pytest.raises(RuntimeError, match="aliased"):
        runner.check_signal(config, observed, x, table)


@pytest.mark.parametrize("profile", ["fp32", "mixed", "fp64"])
def test_paired_replay_uses_id_row_order_and_original_means(runner, profile):
    # Seed 7, native candidate 11. Repeats must draw the *same* indices on
    # both sides, including the missing row.
    indices = [[1, 3, 4, 0, 2], [0, 4, 1, 0, 0], [2, 1, 3, 0, 1]]
    storage = np.float64 if profile == "fp64" else np.float32
    scalar = np.float32 if profile == "fp32" else np.float64
    x = np.array([[0, 1], [2, 2], [3, 3], [1, 0], [4, 4]], dtype=storage)
    y = np.array([1, 2, np.nan, 4, 5], dtype=storage)
    config = Config(
        profile, ("spearman",), permutation_tests=0, num_repeats=3, random_seed=7
    )
    calls = []
    backend = NS(selected_backend="core", is_gpu=False, effective_precision=profile)

    class Unary:
        def __init__(self, cfg):
            assert cfg.num_repeats == 1 and not cfg.permutation_tests
            assert cfg.budget.max_comb_size == 1 and not cfg.budget.keep_in_vram

        def analyze(self, signal, target):
            idx = indices[len(calls) % 3]
            assert signal.dtype == target.dtype == storage
            np.testing.assert_array_equal(target, y[idx])
            np.testing.assert_array_equal(signal[:, 0], np.array([2, 0, 1, 2, 4])[idx])
            scores = [0.25, 0.5, 0.75]
            rows = Interactions(
                [Row((0,), "interaction:0", {"spearman": scores[len(calls) % 3]}, 0)]
            )
            calls.append(True)
            rows.dtype = scalar
            return Report(backend, rows, [], [], NS(signal_detected=True))

    runner.GafimeEngine = Unary
    rows = Interactions([Row((0, 1), "interaction:11", {"spearman": 0.5}, 0)])
    rows.dtype = scalar
    rows.native_handle = NS(candidate_id=lambda i: 11)
    std = float(np.sqrt(scalar(0.125) / scalar(3)))
    stable = NS(
        candidate_id="interaction:11",
        combo=(0, 1),
        metrics_mean={"spearman": 0.5},
        metrics_std={"spearman": std},
    )
    observed = Report(backend, rows, [], [stable], NS(signal_detected=False))

    def replay(cfg):
        return runner.verify_draws(
            cfg, x, y, observed, 1, "signal-screen", runner.tools["digest"]
        )

    assert replay(config)["bootstrap"]["checked"] == len(calls) == 3
    with pytest.raises(RuntimeError, match="decision"):
        replay(replace(config, stability_std_threshold=std))
    stable.metrics_std["spearman"] = 0.0
    with pytest.raises(RuntimeError, match="paired bootstrap mismatch"):
        replay(config)
