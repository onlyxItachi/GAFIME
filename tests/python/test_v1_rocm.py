"""P-E: ROCm backend is wired into the v1 Python boundary.

`backend="rocm"` must reach the native ROCm payload loader (not be rejected as an
unsupported backend). When the payload is present it executes on the AMD GPU
(covered by the hardware e2e / gpu-sys parity test); when absent it must fail on
the MISSING LIBRARY, which is the CI-observable proof that ROCm is first-class.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest

_PYTHON_SRC = Path(__file__).resolve().parents[2] / "python"
if (
    os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") != "1"
    and str(_PYTHON_SRC) not in sys.path
):
    sys.path.insert(0, str(_PYTHON_SRC))

pytest.importorskip("gafime.gafime_py")

from gafime import ComputeBudget, EngineConfig, GafimeEngine  # noqa: E402


def test_rocm_backend_is_wired_and_reaches_library_load():
    if os.environ.get("GAFIME_ROCM_V1_LIB"):
        pytest.skip("ROCm payload present; execution covered by the hardware e2e")
    cfg = EngineConfig(
        backend="rocm",
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=8),
    )
    with pytest.raises(Exception) as excinfo:
        GafimeEngine(cfg).analyze([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0], ["a"])
    message = str(excinfo.value)
    # Reached the payload loader -> ROCm is wired (not rejected as unsupported).
    assert "GAFIME_ROCM_V1_LIB" in message
    assert "not wired" not in message.lower()


def test_hip_alias_maps_to_rocm():
    if os.environ.get("GAFIME_ROCM_V1_LIB"):
        pytest.skip("ROCm payload present; execution covered by the hardware e2e")
    cfg = EngineConfig(
        backend="hip",
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        budget=ComputeBudget(max_comb_size=1, max_combinations_per_k=8),
    )
    with pytest.raises(Exception) as excinfo:
        GafimeEngine(cfg).analyze([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0], ["a"])
    assert "GAFIME_ROCM_V1_LIB" in str(excinfo.value)


@pytest.mark.parametrize("backend", ["core", "rocm"])
@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("bins", [4, 8])
def test_fixed_mi_overflow_at_storage_precision(backend, precision, bins):
    if backend == "rocm" and not os.environ.get("GAFIME_ROCM_V1_LIB"):
        pytest.skip("GAFIME_ROCM_V1_LIB is not configured")
    rows = 512
    m = math.ldexp(1.0, -1022 if precision == "fp64" else -126)
    largest = (
        sys.float_info.max if precision == "fp64" else float.fromhex("0x1.fffffep127")
    )
    y = [float(i % 2) for i in range(rows)]
    # The three-level feature has span 2m. At four bins its middle level is
    # distinct. At eight the inverse overflows and both positive deltas map
    # to the last bin. Widening mixed pointwise arithmetic would hide this.
    features = [
        [
            m * (1 + bit),
            m * (1 + 4 * bit),
            m * (1 + bit * (1 + (i // 2) % 2)),
            largest if bit else -largest,
        ]
        for i, bit in enumerate(y)
    ]
    cfg = EngineConfig(
        backend=backend,
        precision=precision,
        metric_names=("mutual_info",),
        mi_bins=bins,
        mi_approximate=True,
        num_repeats=1,
        permutation_tests=0,
        budget=ComputeBudget(max_comb_size=1),
    )
    report = GafimeEngine(cfg).analyze(features, y)
    assert report.backend.selected_backend == backend
    assert report.backend.effective_precision == precision
    scores = {item.combo: item.metrics["mutual_info"] for item in report.interactions}
    # Balanced binary target. Each nonconstant histogram determines its
    # target exactly. Only the active-bin correction changes with level count.
    correction = 1 / (2 * rows * math.log(2))
    tol = 1e-6 if precision == "fp32" else 2e-15
    assert scores[(0,)] == pytest.approx(1 - correction, abs=tol)
    assert scores[(1,)] == pytest.approx(1 - correction, abs=tol)
    assert scores[(2,)] == pytest.approx(
        1 - (2 if bins == 4 else 1) * correction, abs=tol
    )
    # Overflow in the span itself gives zero scale and 0 or NaN coordinates.
    assert scores[(3,)] == 0.0

    # Neither an unmatched predictor extreme nor an unmatched target extreme
    # changes the finite population. Extrema and the denominator must both
    # use the retained pairs. The 512 retained rows still select the same bin
    # template, even though there are 514 input rows.
    filtered = GafimeEngine(cfg).analyze(
        [*features, [largest] * 4, [math.nan] * 4],
        [*y, math.nan, largest],
    )
    assert filtered.backend.selected_backend == backend
    assert filtered.backend.effective_precision == precision
    retained = {
        item.combo: item.metrics["mutual_info"] for item in filtered.interactions
    }
    assert retained == scores
