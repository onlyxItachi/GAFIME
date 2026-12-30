"""Generated-source ownership, target replacement and seeded replay.

The default lane is Core. GAFIME_GENERATED_TEST_BACKEND explicitly requests
one installed backend. An unavailable requested backend must fail the test.
"""

from __future__ import annotations

import gc
import importlib
import math
import os
import random
import struct
import sys
import weakref
from array import array
from dataclasses import asdict, replace
from pathlib import Path

import pytest

_INSTALLED = os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") == "1"
if _INSTALLED:
    importlib.import_module("gafime.gafime_py")
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    pytest.importorskip("gafime.gafime_py")

from gafime import ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402
from gafime import v1_adapter as adapter  # noqa: E402

_BACKEND = os.environ.get("GAFIME_GENERATED_TEST_BACKEND", "core")
_PROFILES = ("fp32",) if _BACKEND == "metal" else ("fp32", "mixed", "fp64")
_NAMES = ("f0", "f1", "f2", "f3")


def _capped(width, seed):
    # Both capped unary plans start a Python-compatible shuffle from seed.
    order = list(range(width))
    random.Random(seed).shuffle(order)
    return set(order[:2])


def _seed_for(pair, *, low_word=None):
    # The expanded cap must expose the generated feature for inspection.
    # Hold the low 64 bits fixed across reseeds to catch seed truncation.
    for i in range(1, 1025):
        seed = i if low_word is None else low_word + (i << 80)
        if _capped(4, seed) == pair and 4 in _capped(5, seed):
            return seed
    pytest.fail(f"no deterministic capped fixture for {pair}")


def _fixture():
    # Balanced binary factors make the Pearson ordering exactly the ordering
    # of coefficients. Switching y changes the winner within either shortlist.
    x = [[float((i >> j) & 1) for j in range(4)] for i in range(64)]
    y = [4 * a + b + 2 * c + 0.5 * d for a, b, c, d in x]
    z = [a + 8 * b + 0.5 * c + 3 * d for a, b, c, d in x]
    return x, y, z


def _config(family, precision):
    assert _BACKEND in {"core", "cuda", "rocm", "metal"}
    return EngineConfig(
        backend=_BACKEND,
        precision=precision,
        random_seed=None,
        metric_names=("pearson",),
        permutation_tests=3,
        num_repeats=3,
        permutation_p_threshold=0.25,
        stability_std_threshold=0.125,
        significance_top_n=2,
        enable_decision_path_functions=family == "decision_path",
        decision_path_max_depth=1,
        decision_path_rounds=1,
        decision_path_max_paths=1,
        decision_path_min_leaf=4,
        decision_path_top_k_features=1,
        enable_time_series_functions=family == "time_series",
        time_series_lags=(1,),
        time_series_windows=(),
        budget=ComputeBudget(
            max_comb_size=1,
            max_combinations_per_k=2,
            top_k_features_for_time_series=1,
            max_time_series_candidates=1,
            keep_in_vram=False,
        ),
    )


def _compile_arrow(engine, x, y, owners):
    pa = pytest.importorskip("pyarrow")
    arrays = {}
    buffers = []
    for name, values in zip((*_NAMES, "y"), (*zip(*x), y)):
        data = array("d", values)
        owners.append(weakref.ref(data))
        buffers.append(data)
        column = pa.Array.from_buffers(
            pa.float64(), len(data), [None, pa.py_buffer(data)]
        )
        assert column.buffers()[1].address == data.buffer_info()[0]
        arrays[name] = column
    table = pa.table(arrays)
    batches = (table.slice(0, 7), table.slice(7, 19).to_reader(), table.slice(26))
    artifact = engine.compile_arrow_batches(
        iter(batches), feature_names=_NAMES, target="y"
    )
    # Poison the actual source buffers before losing all their strong references.
    for data in buffers:
        for i in range(len(data)):
            data[i] = -37.0
    return artifact


def _words(value):
    # Python float widening preserves every finite source word, including -0.
    if isinstance(value, float):
        return struct.pack("<d", value)
    if isinstance(value, array):
        return value.typecode, value.tobytes()
    if isinstance(value, dict):
        return {key: _words(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_words(item) for item in value)
    return value


def _snapshot(report):
    return {
        "names": tuple(report.feature_names),
        "warnings": tuple(report.warnings),
        "backend": report.backend.selected_backend,
        "precision": report.backend.effective_precision,
        "interactions": [_words(asdict(row)) for row in report.interactions],
        "stability": [_words(asdict(row)) for row in report.stability],
        "permutations": [_words(asdict(row)) for row in report.permutations],
        "decision": asdict(report.decision),
    }


def _check_report(report, family, precision, seed, winner):
    assert report.backend.selected_backend == _BACKEND
    assert report.backend.effective_precision == precision
    assert tuple(report.feature_names[:4]) == _NAMES
    assert len(report.feature_names) == 5
    rows = {row.combo: row for row in report.interactions}
    assert set(rows) == {(j,) for j in _capped(5, seed)}
    generated = rows[(4,)]
    assert generated.family == family
    if family == "decision_path":
        path = generated.params
        assert tuple(path["features"]) == (winner,)
        assert path["candidate_id"] == generated.candidate_id
        assert path["support"] == 32
        assert path["gain"] > 0
        native = report.interactions.native_handle.decision_path_params(4)
        assert native["thresholds"].typecode == ("d" if precision == "fp64" else "f")
        assert _words(native["thresholds"]) == _words(path["thresholds"])
    else:
        assert report.feature_names[4] == f"f{winner}_lag1"

    # Require actual significance for both candidates and rederive the decision.
    assert len(report.interactions) == 2
    assert len(report.stability) == len(report.permutations) == 2
    assert {r.combo for r in report.stability} == set(rows)
    passes = []
    for stability, permutation in zip(report.stability, report.permutations):
        row = rows[stability.combo]
        assert row.combo == permutation.combo
        assert row.candidate_id == stability.candidate_id == permutation.candidate_id
        assert _words(row.params) == _words(stability.params)
        assert _words(row.params) == _words(permutation.params)
        p = permutation.p_values["pearson"]
        assert p in (0.25, 0.5, 0.75, 1.0)
        observed = row.metrics["pearson"]
        assert math.isfinite(observed)
        passes.append(
            p <= 0.25
            and observed != 0.0
            and stability.metrics_mean["pearson"] != 0.0
            and stability.metrics_std["pearson"] <= 0.125
        )
    assert report.decision.signal_detected == any(passes)


def _committed(artifact):
    # Calling the wrapper's analyze() first would rediscover the expansion,
    # potentially repairing stale state after a replacement or rejection.
    return adapter._diagnostic_from_native_report(
        artifact.config,
        artifact.native_handle.analyze(),
        artifact.feature_names,
        artifact.warnings,
        generated_feature_start=artifact.native_handle.generated_feature_start,
    )


@pytest.mark.parametrize("precision", _PROFILES)
@pytest.mark.parametrize(
    "family,arrow",
    [("decision_path", False), ("decision_path", True), ("time_series", True)],
    ids=["paths", "arrow-paths", "arrow-lags"],
)
def test_generated_source_target_lifecycle(monkeypatch, family, arrow, precision):
    x, y, z = _fixture()
    left = _seed_for({0, 1})
    right = _seed_for({2, 3}, low_word=left)
    config = _config(family, precision)
    engine = GafimeEngine(config)
    # Compile, analyze twice, then analyze once per reseed. Updates, rejections
    # and fixed-seed fresh compiles must not consume any additional entropy.
    seeds = iter([left, left, right, right, left, left])
    monkeypatch.setattr(adapter, "_fresh_random_seed", lambda: next(seeds))
    owners = []
    artifact = (
        _compile_arrow(engine, x, y, owners) if arrow else engine.compile(x, y, _NAMES)
    )

    def compare(target, seed, winner, *, reseed):
        actual = artifact.analyze() if reseed else _committed(artifact)
        _check_report(actual, family, precision, seed, winner)
        fresh = GafimeEngine(replace(config, random_seed=seed)).compile(x, target, _NAMES)
        try:
            assert artifact.feature_names == fresh.feature_names
            assert artifact.warnings == fresh.warnings
            assert _snapshot(actual) == _snapshot(fresh.analyze())
        finally:
            fresh.close()
        return actual

    try:
        if arrow:
            gc.collect()
            assert len(owners) == 5 and all(ref() is None for ref in owners)
        initial = compare(y, left, 0, reseed=False)
        original = _snapshot(initial)
        assert _snapshot(compare(y, left, 0, reseed=True)) == original
        compare(y, right, 2, reseed=True)
        replacement = list(z)
        assert artifact.update_target(replacement) is artifact
        replacement[:] = [0.0] * len(z)
        updated = compare(z, right, 3, reseed=False)
        saved = _snapshot(updated)
        prior = compare(z, right, 3, reseed=True)
        assert _snapshot(prior) == saved
        with pytest.raises(ValueError, match="target length must match"):
            artifact.update_target(y[:-1])
        assert _snapshot(prior) == saved
        assert _snapshot(compare(z, right, 3, reseed=False)) == saved
        compare(z, left, 1, reseed=True)
        assert artifact.update_target(y) is artifact
        assert _snapshot(compare(y, left, 0, reseed=False)) == original
        assert _snapshot(compare(y, left, 0, reseed=True)) == original
        assert next(seeds, None) is None
    finally:
        artifact.close()
    assert _snapshot(initial) == original
    assert _snapshot(updated) == saved


@pytest.mark.parametrize("precision", _PROFILES)
def test_decision_path_wide_seed_combined_significance_lifecycle(precision):
    # The capped case in test_decision_path_maxt_reorders_full_shortlist.
    # The last input column is the perfect null source. Only the first three
    # columns are eligible, so position three must instead hold a learned path.
    y = [1] * 4 + [-1] * 4
    draw = [1, 1, -1, 1, 1, -1, -1, -1]
    a = [-2, 1, 3, 2, 0, -3, -4, -1]
    b = [-3, -1, -4, 1, -2, 0, 3, 2]
    x = list(zip(a, b, [0] * 8, draw, strict=True))
    base = _config("decision_path", precision)
    config = replace(
        base,
        random_seed=2**80 + 24,
        decision_path_top_k_features=2,
        decision_path_max_bins=0,
        significance_top_n=1,
        permutation_tests=1,
        num_repeats=3,
        permutation_p_threshold=0.5,
        budget=replace(
            base.budget,
            max_comb_size=2,
            max_feature_candidate=3,
            top_features_for_higher_k=2,
        ),
    )
    nulls = GafimeEngine(replace(config, num_repeats=1))
    bootstrap = GafimeEngine(replace(config, permutation_tests=0))
    artifact = GafimeEngine(config).compile(x, y, _NAMES)

    def check(target, source, winner):
        combined = artifact.analyze()
        perm = nulls.analyze(x, target, _NAMES)
        stable = bootstrap.analyze(x, target, _NAMES)
        assert not perm.stability and not stable.permutations
        for report in (combined, perm, stable):
            assert report.backend.selected_backend == _BACKEND
            assert report.backend.effective_precision == precision
        rows = {tuple(sorted(row.combo)): row for row in combined.interactions}
        assert len(combined.interactions) == 3
        assert set(rows) == {(0,), (3,), (0, 3)}
        assert tuple(rows[(3,)].params["features"]) == (source,)
        (p,) = combined.permutations
        (s,) = combined.stability
        assert p.candidate_id == s.candidate_id == rows[winner].candidate_id
        assert p.combo == s.combo == rows[winner].combo
        snapshot = _snapshot(combined)
        p_only, s_only = _snapshot(perm), _snapshot(stable)
        assert snapshot["interactions"] == p_only["interactions"]
        assert snapshot["interactions"] == s_only["interactions"]
        assert snapshot["permutations"] == p_only["permutations"]
        assert snapshot["stability"] == s_only["stability"]
        # With just one tested candidate and metric, the two thresholds
        # must pass on that same row. Bootstrap spread can change with y.
        assert combined.decision.signal_detected == (
            perm.decision.signal_detected and stable.decision.signal_detected
        )
        return snapshot, p.p_values["pearson"]

    try:
        original, pvalue = check(y, 0, (0,))
        # On the first draw the two unary strengths tie. Core prefers ID 0,
        # devices retain the sampled order [1, 0]. The squared maximum moves
        # from 1/4 to 9/17 across routes, straddling the observed 3/7.
        core = _BACKEND == "core"
        assert pvalue == (0.5 if core else 1.0)
        assert artifact.update_target(draw) is artifact
        changed, _ = check(draw, 0 if core else 1, (3,) if core else (0, 3))
        with pytest.raises(ValueError, match="target length must match"):
            artifact.update_target(y[:-1])
        assert _snapshot(artifact.analyze()) == changed
        assert artifact.update_target(y) is artifact
        assert _snapshot(artifact.analyze()) == original
    finally:
        artifact.close()
