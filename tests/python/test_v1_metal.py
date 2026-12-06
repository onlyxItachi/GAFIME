"""Metal backend is wired into the v1 Python boundary.

On non-Apple CI/dev boxes this should fail at the explicit payload environment
variable, not at backend parsing or a Python fallback.
"""

from __future__ import annotations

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
