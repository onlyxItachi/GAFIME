"""Metal backend is wired into the v1 Python boundary.

On non-Apple CI/dev boxes this should fail at the explicit payload environment
variable, not at backend parsing or a Python fallback.
"""

from __future__ import annotations

from array import array
from dataclasses import replace
import os
import sys
from pathlib import Path
import math

import pytest

_PYTHON_SRC = Path(__file__).resolve().parents[2] / "python"
if (
    not os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE")
    and str(_PYTHON_SRC) not in sys.path
):
    sys.path.insert(0, str(_PYTHON_SRC))

pytest.importorskip("gafime.gafime_py")

from gafime import ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402


@pytest.mark.parametrize(
    "metric_names",
    [
        ("pearson", "r2"),
        ("mutual_info",),
        ("spearman",),
        ("pearson", "mutual_info", "spearman"),
    ],
)
def test_metal_backend_is_wired_and_reaches_library_load(metric_names):
    cfg = EngineConfig(
        backend="metal",
        precision="fp32",
        metric_names=metric_names,
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=8),
        mi_bins=16,
    )
    if os.environ.get("GAFIME_METAL_V1_LIB"):
        report = GafimeEngine(cfg).analyze(
            [[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [4.0, 0.0]],
            [1.0, 2.0, 3.0, 4.0],
            ["a", "b"],
        )
        assert report.backend is not None
        assert report.backend.name == "v1-metal-cabi"
        assert report.backend.is_gpu
        assert report.interactions
        for item in report.interactions:
            assert set(item.metrics) == set(metric_names)
            assert all(math.isfinite(value) for value in item.metrics.values())
        return

    with pytest.raises(Exception) as excinfo:
        GafimeEngine(cfg).analyze([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0], ["a"])
    message = str(excinfo.value)
    # MI/Spearman are now part of the Metal metric surface, so every metric set
    # must reach the payload/library-load boundary rather than being rejected as
    # an unsupported metric earlier in the Rust layer.
    assert "GAFIME_METAL_V1_LIB" in message
    assert "not wired" not in message.lower()
    assert "unsupported" not in message.lower()


@pytest.mark.parametrize(
    "metrics",
    [
        ("spearman", "mutual_info", "spearman", "mutual_info"),
        ("mutual_info", "pearson", "mutual_info", "r2"),
        ("r2", "spearman", "spearman", "pearson"),
    ],
)
def test_metal_repeated_metric_columns_and_maxt(metrics):
    if not os.environ.get("GAFIME_METAL_V1_LIB"):
        pytest.skip("Metal payload not configured")
    # Complete unary inputs at the target-rank cache threshold. Replacing
    # y masks one row, switches the signal and requires paired ranks.
    x = [[float(i), float((37 * i) % 128), 0.0] for i in range(128)]
    y = [row[0] for row in x]
    other = [row[1] for row in x]
    other[3] = float("nan")
    config = EngineConfig(
        backend="metal",
        precision="fp32",
        metric_names=metrics,
        permutation_tests=3,
        permutation_p_threshold=0.25,
        significance_top_n=3,
        num_repeats=1,
        random_seed=19,
        mi_approximate=True,
        mi_bins=8,
        budget=ComputeBudget(
            max_comb_size=1, max_combinations_per_k=3, keep_in_vram=False
        ),
    )
    unique = tuple(dict.fromkeys(metrics))

    def check(report, target, signal):
        fresh = GafimeEngine(replace(config, metric_names=unique)).analyze(x, target)
        for result in (report, fresh):
            assert result.backend.selected_backend == "metal" and result.backend.is_gpu
            assert result.backend.effective_precision == "fp32"
            assert len(result.permutations) == 3
        raw, shape = report.interactions.metric_snapshot()
        reference, ref_shape = fresh.interactions.metric_snapshot()
        assert shape == (3, len(metrics)) and ref_shape == (3, len(unique))
        assert raw.format == reference.format == "f"
        expected = array(
            "f",
            (
                reference[row * len(unique) + unique.index(name)]
                for row in range(3)
                for name in metrics
            ),
        )
        assert raw.tobytes() == expected.tobytes()
        native = report.interactions.native_handle
        control = fresh.interactions.native_handle
        assert native.significance_rows() == control.significance_rows()
        p_rows = native.significance_pvalues()
        assert len(p_rows) == 3
        for scores, ref in zip(p_rows, control.significance_pvalues(), strict=True):
            assert scores.typecode == ref.typecode == "f" and len(ref) == len(unique)
            expected_p = array("f", (ref[unique.index(name)] for name in metrics))
            assert scores.tobytes() == expected_p.tobytes()
        # A name-keyed dictionary exposes the last copy. Check both that
        # projection and significance against a separate, unique-ID plan.
        assert list(report.interactions) == list(fresh.interactions)
        assert list(report.permutations) == list(fresh.permutations)
        assert report.decision == fresh.decision
        values = {row.combo: row.metrics for row in report.interactions}
        pvalues = {row.combo: row.p_values for row in report.permutations}
        for name in set(metrics) & {"spearman", "mutual_info"}:
            assert values[signal,][name] > 0.5 and pvalues[signal,][name] == 0.25
            assert values[2,][name] == 0.0 and pvalues[2,][name] == 1.0
        return raw.tobytes()

    handle = GafimeEngine(config).compile(x, y)
    try:
        first = check(handle.analyze(), y, 0)
        handle.update_target(other)
        assert check(handle.analyze(), other, 1) != first
        handle.update_target(y)
        assert check(handle.analyze(), y, 0) == first
    finally:
        handle.close()


def test_auto_selects_metal_when_it_is_the_configured_gpu_payload():
    if not os.environ.get("GAFIME_METAL_V1_LIB"):
        pytest.skip("Metal payload not configured")
    if os.environ.get("GAFIME_CUDA_V1_LIB") or os.environ.get("GAFIME_ROCM_V1_LIB"):
        pytest.skip(
            "auto ranking should be tested with only the Metal payload configured"
        )

    report = GafimeEngine(
        EngineConfig(
            backend="auto",
            precision="fp32",
            metric_names=("pearson", "r2"),
            permutation_tests=0,
            num_repeats=1,
            budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=8),
        )
    ).analyze(
        [[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [4.0, 0.0]],
        [1.0, 2.0, 3.0, 4.0],
        ["a", "b"],
    )
    assert report.backend is not None
    assert report.backend.name == "v1-metal-cabi"


def test_metal_zero_prefix_still_diagnoses_later_centered_overflow():
    if not os.environ.get("GAFIME_METAL_V1_LIB"):
        pytest.skip("Metal payload not configured")
    report = GafimeEngine(
        EngineConfig(
            backend="metal",
            precision="fp32",
            metric_names=("pearson",),
            permutation_tests=0,
            num_repeats=1,
            budget=ComputeBudget(
                max_comb_size=2,
                max_combinations_per_k=8,
                top_features_for_higher_k=2,
            ),
        )
    ).analyze(
        [
            [0.0, float.fromhex("0x1.fffffep+127")],
            [0.0, -float.fromhex("0x1.fffffep+127")],
            [0.0, -float.fromhex("0x1.fffffep+127")],
        ],
        [0.0, 0.0, 0.0],
        ["zero", "extreme"],
    )
    pair = next(item for item in report.interactions if len(item.combo) == 2)
    assert pair.interaction_overflow_rows == 1
    assert pair.source_nonfinite is False
    assert pair.precision_diagnostics_available is True


@pytest.mark.parametrize(
    ("backend", "payload_env"),
    [
        ("core", None),
        ("cuda", "GAFIME_CUDA_V1_LIB"),
        ("rocm", "GAFIME_ROCM_V1_LIB"),
        ("metal", "GAFIME_METAL_V1_LIB"),
    ],
)
def test_native_backend_consumes_ots_arrow_column(tmp_path, backend, payload_env):
    if payload_env is not None and not os.environ.get(payload_env):
        pytest.skip(f"actual {backend} payload is not configured")

    import polars as pl

    from gafime import dataload
    from gafime.subfunctions import OTSEncoder

    encoder = OTSEncoder(prior=0.0, prior_weight=1.0)
    encoder.fit([10, 10, 20, 20], [0.0, 3.0, 3.0, 6.0])
    ids = [20, 10, 80, 20, 80, 10, 10, 20]
    source = pl.DataFrame({"id": pl.Series(ids, dtype=pl.UInt32)})
    result = encoder.transform_arrow_batch(source, category="id")
    values = [3.0, 1.0, 0.0, 3.0, 0.0, 1.0, 1.0, 3.0]
    targets = [2.0, 9.0, -1.0, 6.0, 2.0, 1.0, 4.0, 10.0]
    encoded = pl.Series(result).rename("encoded")
    assert encoded.dtype == pl.Float32
    assert encoded.to_list() == values

    path = tmp_path / "ots-holdout.ipc"
    pl.DataFrame([encoded, pl.Series("target", targets, dtype=pl.Float32)]).write_ipc(
        path
    )
    config = EngineConfig(
        backend=backend,
        precision="fp32",
        metric_names=("pearson", "r2"),
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=1),
    )
    report = dataload(path, "target", ["encoded"], config=config)
    assert report.backend is not None
    assert report.backend.selected_backend == backend
    assert report.backend.effective_precision == "fp32"
    assert report.backend.is_gpu == (backend != "core")
    assert len(report.interactions) == 1
    row = report.interactions[0]
    assert row.feature_names == ("encoded",)

    center_x = math.fsum(values) / len(values)
    center_y = math.fsum(targets) / len(targets)
    dx = [value - center_x for value in values]
    dy = [value - center_y for value in targets]
    expected = math.fsum(x * y for x, y in zip(dx, dy, strict=True)) / math.sqrt(
        math.fsum(x * x for x in dx) * math.fsum(y * y for y in dy)
    )
    assert row.metrics == pytest.approx(
        {"pearson": expected, "r2": expected**2}, rel=0.0, abs=5e-5
    )
