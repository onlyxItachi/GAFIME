"""Host-only maxT checks using synthetic reports and no installed payload."""

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest


@dataclass
class Config:
    precision: str
    metric_names: tuple
    permutation_tests: int = 33
    num_repeats: int = 1
    permutation_p_threshold: float = 2 / 34
    stability_std_threshold: float = 0.1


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

    # Load the real pinned report helper, but never import a native module.
    monkeypatch.setitem(
        sys.modules,
        "gafime",
        NS(
            GafimeEngine=Control,
            EngineConfig=Config,
            ComputeBudget=None,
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
