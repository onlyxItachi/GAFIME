"""Tests for verified release pins, staging plans, schemas, and statistics."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.heterogeneous_characterization import (  # noqa: E402
    orchestrator,
    release_pins,
    schemas,
    staging,
    stats,
)


def test_driver_imports_do_not_preload_gafime_or_numpy() -> None:
    """Critical invariant: orchestrator and driver modules must stay stdlib-only."""
    import subprocess

    code = (
        "import sys; "
        "import tests.heterogeneous_characterization.orchestrator; "
        "import tests.heterogeneous_characterization.experiments; "
        "import tests.heterogeneous_characterization.telemetry; "
        "assert 'gafime' not in sys.modules; "
        "assert 'numpy' not in sys.modules"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_release_pins_match_pre_colab_checkpoint_verbatim() -> None:
    checkpoint_dir = REPO_ROOT / "docs" / "evidence" / "v1.0.0-pre-colab"
    report = release_pins.verify_pins_against_checkpoint(checkpoint_dir)
    assert report["status"] == "verified"
    assert report["checked_wheel_pins"] == 15
    assert report["total_sha256sums_entries"] == 44


def test_campaign_config_and_manifest_validate_cleanly() -> None:
    cfg = orchestrator.load_campaign_config()
    assert schemas.validate_campaign_config(cfg) == []

    manifest_path = REPO_ROOT / "docs" / "evidence" / "v1.0.0-colab" / "EVIDENCE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert schemas.validate_evidence_manifest(manifest) == []
    assert manifest["execution_started"] is True
    assert manifest["status"] == "partially_executed"
    slots = {a["slot_id"]: a for a in manifest["target_allocations"]}
    assert slots["colab_t4"]["status"] == "passed"
    assert slots["colab_l4"]["status"] == "passed"
    assert slots["colab_a100"]["status"] == "passed"
    assert slots["colab_blackwell_g4"]["status"] == "passed"
    assert slots["colab_h100"]["status"] == "not_executed"

    # Verify manifest artifact hashes match current files on disk.
    for key in ("campaign_config", "qualification_notebook", "kernel_profiling_notebook"):
        entry = manifest["artifacts"][key]
        actual = release_pins.sha256_file(REPO_ROOT / entry["path"])
        assert actual == entry["sha256"], f"Hash drift for {key}"


def test_schema_rejects_profiled_perf_claims_and_fabricated_unavailable() -> None:
    bad_record = {
        "schema": schemas.EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": "bad_prof_claim",
        "track": "kernel_characterization",
        "execution_class": "profiled_ncu",
        "status": "passed",
        "recorded_utc": schemas.utc_now_iso(),
        "allocation_id": "test_alloc",
        "platform_class": "colab_cuda",
        "variant": "v1.0.0-frozen",
        "backend": "cuda",
        "workload": {},
        "provenance": {},
        "timing": {"eligible_for_performance_claims": True},
    }
    errors = schemas.validate_experiment_record(bad_record)
    assert any("eligible_for_performance_claims" in e for e in errors)

    bad_skip = dict(bad_record, execution_class="unprofiled_timing", status="skipped", timing={})
    errors_skip = schemas.validate_experiment_record(bad_skip)
    assert any("status_reason" in e for e in errors_skip)

    with pytest.raises(ValueError):
        schemas.ObservedMetric(value=42.0, unit="W", status="unavailable", reason="missing")

    with pytest.raises(ValueError):
        schemas.MemoryArchitectureDescriptor(
            hardware_memory_architecture="discrete_vram",
            actual_allocation_mode="device_local_cudaMalloc",
            physical_zero_copy=True,
        ).validate()


def test_stats_bootstrap_determinism_and_gafime_regression_verdicts() -> None:
    samples = [100.0, 101.0, 99.5, 100.5, 102.0, 98.5, 100.2, 101.1, 99.8, 100.4]
    s1 = stats.summarize_samples(samples, bootstrap_resamples=500, seed=123)
    s2 = stats.summarize_samples(samples, bootstrap_resamples=500, seed=123)
    assert s1 == s2
    assert s1["raw_samples"] == samples
    assert s1["median_ci95_low"] <= s1["median"] <= s1["median_ci95_high"]

    # Clean speedup / no regression
    clean = stats.compare_latency_distributions([100.0] * 10, [95.0] * 10, bootstrap_resamples=300)
    assert clean["verdict"] == "clean"
    assert clean["speedup"] > 1.0

    # Investigate band (>1% and <=3% regression)
    inv = stats.compare_latency_distributions([100.0] * 10, [102.0] * 10, bootstrap_resamples=300)
    assert inv["verdict"] == "investigate_regression"

    # Blocking regression (>3%)
    blk = stats.compare_latency_distributions([100.0] * 10, [105.0] * 10, bootstrap_resamples=300)
    assert blk["verdict"] == "blocking_regression"

    # Overlapping CI around +1% boundary -> inconclusive
    inc = stats.compare_latency_distributions(
        [97.0, 99.0, 100.0, 101.0, 103.0] * 2,
        [98.0, 100.5, 101.0, 102.0, 104.5] * 2,
        bootstrap_resamples=400,
    )
    assert inc["verdict"] == "inconclusive"


def test_trapezoidal_energy_and_unavailable_handling() -> None:
    res = stats.trapezoidal_energy_joules([(0.0, 100.0), (1.0, 200.0), (2.0, 200.0)], 0.0, 2.0)
    assert res["status"] == "measured"
    assert res["energy_joules"] == pytest.approx(350.0, rel=1e-6)
    assert res["avg_watts"] == pytest.approx(175.0, rel=1e-6)

    missing = stats.trapezoidal_energy_joules([], 0.0, 2.0)
    assert missing["status"] == "unavailable"
    assert missing["energy_joules"] is None
    assert missing["avg_watts"] is None


def test_staging_plan_and_ldd_parser(tmp_path: Path) -> None:
    layout = staging.StagingLayout.from_root(tmp_path / "scratch")
    for py_tag in ("cp310", "cp311", "cp312", "cp313", "cp314"):
        core_pin, cuda_pin = release_pins.legacy_wheel_pair_for_cpython_tag(py_tag)
        assert py_tag in core_pin.filename
        assert py_tag in cuda_pin.filename
        assert len(core_pin.sha256) == 64
        assert len(cuda_pin.sha256) == 64

    plan = staging.plan_staging_commands(layout, cpython_tag="cp314", include_cuda=True, include_v047_legacy=True)
    step_ids = [s["step_id"] for s in plan]
    assert "checkout_frozen_sha" in step_ids
    assert "verify_bundle_provenance" in step_ids
    assert "download_v047_wheels" in step_ids
    assert "optional_cudart_13_3_29_fallback" in step_ids
    dl_step = next(s for s in plan if s["step_id"] == "download_v047_wheels")
    assert "gafime-0.4.7-1-cp314-cp314-manylinux_2_28_x86_64.whl" in dl_step["expected_wheels"]
    assert "gafime_cuda-0.4.7-cp314-cp314-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" in dl_step["expected_wheels"]

    sample_ldd = """
        linux-vdso.so.1 (0x00007fff12345000)
        libcudart.so.13 => /usr/local/cuda-13.3/lib64/libcudart.so.13 (0x00007f1234560000)
        libstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x00007f1234000000)
        libmissing.so => not found
    """
    parsed = staging.parse_ldd_output(sample_ldd)
    assert parsed["libcudart_so_13"] == "/usr/local/cuda-13.3/lib64/libcudart.so.13"
    assert parsed["missing"] == ["libmissing.so"]
    assert parsed["all_resolved"] is False
