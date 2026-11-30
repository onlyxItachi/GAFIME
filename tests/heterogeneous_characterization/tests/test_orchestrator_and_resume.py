"""Tests for orchestrator planning, checkpoint resume, failure handling, and multi-platform merge."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.heterogeneous_characterization import (  # noqa: E402
    experiments,
    orchestrator,
    release_gates,
    schemas,
    staging,
    workloads,
)


def test_offline_dry_run_covers_all_target_hardware_tiers() -> None:
    report = orchestrator.run_offline_dry_run(repo_root=REPO_ROOT)
    assert report["status"] == "passed"
    plans = report["simulated_profile_plans"]
    assert set(plans.keys()) >= {
        "nvidia_t4",
        "nvidia_l4",
        "nvidia_a100_80gb",
        "nvidia_h100_sxm",
        "nvidia_rtx_pro_6000_blackwell_g4",
        "colab_cpu_core",
    }
    # T4 safely skips high-VRAM Blackwell workloads; Blackwell G4 gets the 96GB-exclusive 48M x 128 workload!
    assert plans["nvidia_t4"]["blackwell_flagship_steps"] == []
    assert any(
        "blackwell_g4_96gb_exclusive_48m_x128" in sid
        for sid in plans["nvidia_rtx_pro_6000_blackwell_g4"]["blackwell_flagship_steps"]
    )
    assert not any(
        "blackwell_g4_96gb_exclusive_48m_x128" in sid
        for sid in plans["nvidia_h100_sxm"]["blackwell_flagship_steps"]
    )
    assert plans["colab_cpu_core"]["has_gpu"] is False
    assert report["cpython_tag"] == "cp314"
    # Verify v0.4.7 A/B and real_world_discovery_and_baselines are both planned under Python 3.14!
    for prof_key, p in plans.items():
        assert "v047_legacy_comparison" in p["tracks_covered"], f"v0.4.7 missing on {prof_key}"
        assert "real_world_discovery_and_baselines" in p["tracks_covered"], f"real-world missing on {prof_key}"
        assert "generated_families" in p["tracks_covered"], f"generated_families missing on {prof_key}"
        assert p["real_world_steps_count"] >= 20
        assert p["generated_families_steps_count"] >= 11

    # Heavyweight 2M decision_path & time_series workloads run ONLY on A100 / H100 / Blackwell G4!
    for light_prof in ("nvidia_t4", "nvidia_l4", "colab_cpu_core"):
        assert plans[light_prof]["generated_families_heavy_steps"] == [], f"heavy step leaked to {light_prof}"
    for heavy_prof in ("nvidia_a100_80gb", "nvidia_h100_sxm", "nvidia_rtx_pro_6000_blackwell_g4"):
        heavy_ids = set(plans[heavy_prof]["generated_families_heavy_steps"])
        assert "gen_decision_path__dp_heavy_2m_x64__cuda__mixed" in heavy_ids
        assert "gen_time_series__ts_heavy_2m_x64__cuda__mixed" in heavy_ids


def test_real_world_baseline_and_cv_plan_separation(tmp_path: Path) -> None:
    cfg = orchestrator.load_campaign_config()
    inv = orchestrator.build_simulated_allocation_inventory("nvidia_h100_sxm", cfg, cpython_tag="cp314")
    layout = staging.StagingLayout.from_root(tmp_path / "scratch")
    plan = orchestrator.build_execution_plan(
        inventory=inv,
        layout=layout,
        config=cfg,
        tracks=["real_world_discovery_and_baselines"],
        repo_root=REPO_ROOT,
    )
    step_ids = {s["experiment_id"] for s in plan["steps"]}
    assert "real_baseline__real_sklearn_covtype_581k_x54__sklearn_poly_r_regression__fp64" in step_ids
    assert "real_baseline__real_sklearn_covtype_581k_x54__gafime_cuda_compiled__mixed" in step_ids
    assert "real_baseline__real_sklearn_covtype_581k_x54__gafime_cuda_compiled__fp64" in step_ids
    assert "real_baseline__real_sklearn_california_housing__gafime_selector__mixed" in step_ids
    assert "real_cv__real_openml_higgs_23512__cuda__mixed" in step_ids
    cv_steps = [s for s in plan["steps"] if s["experiment_id"].startswith("real_cv__")]
    assert len(cv_steps) == 5
    assert all(s["execution_class"] == "predictive_validation" for s in cv_steps)


def test_checkpoint_requires_valid_nonempty_evidence_and_checks_resume_artifact(tmp_path: Path) -> None:
    layout = staging.StagingLayout.from_root(tmp_path / "scratch")
    missing_out = layout.out_dir / "records" / "missing.json"
    bad_json_out = layout.out_dir / "records" / "bad.json"
    perf13_fail_out = layout.out_dir / "perf13.json"
    stdout_log_out = layout.out_dir / "smoke.log"

    plan = {
        "allocation_id": "test_evidence_integrity",
        "steps": [
            {
                "experiment_id": "step_missing_file",
                "track": "execution_and_scaling",
                "execution_class": "unprofiled_timing",
                "cmd": ["fake"],
                "expected_output_path": str(missing_out),
            },
            {
                "experiment_id": "step_bad_json",
                "track": "execution_and_scaling",
                "execution_class": "unprofiled_timing",
                "cmd": ["fake"],
                "expected_output_path": str(bad_json_out),
            },
            {
                "experiment_id": "step_perf13_claim_failure",
                "track": "mandatory_stable_qualification",
                "execution_class": "unprofiled_timing",
                "cmd": ["fake"],
                "expected_output_path": str(perf13_fail_out),
            },
            {
                "experiment_id": "step_stdout_captured",
                "track": "mandatory_stable_qualification",
                "execution_class": "smoke_gate",
                "cmd": ["fake"],
                "expected_output_path": str(stdout_log_out),
                "capture_stdout_to_output": True,
            },
        ],
    }

    call_idx = {"n": 0}

    def fake_runner(cmd, *, env, timeout_s):
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 1:
            bad_json_out.write_text("{not valid json", encoding="utf-8")
        elif idx == 2:
            perf13_fail_out.write_text(
                json.dumps({"valid_for_e2e_performance_claims": False, "claim_failures": ["order_drift"]}),
                encoding="utf-8",
            )
        return {"returncode": 0, "timed_out": False, "elapsed_seconds": 0.05, "stdout": "SMOKE PASS\n", "stderr": ""}

    res = orchestrator.execute_plan_resumable(plan, layout=layout, runner_fn=fake_runner)
    store = orchestrator.CheckpointStore(layout.out_dir / "checkpoint_state.json", "test_evidence_integrity")
    assert store.state["experiments"]["step_missing_file"]["status"] == "failed"
    assert store.state["experiments"]["step_bad_json"]["status"] == "failed"
    assert store.state["experiments"]["step_perf13_claim_failure"]["status"] == "inconclusive"
    assert store.state["experiments"]["step_stdout_captured"]["status"] == "passed"
    assert store.is_completed("step_stdout_captured") is True
    # Deleting the evidence file must invalidate checkpoint completion on resume!
    stdout_log_out.unlink()
    assert store.is_completed("step_stdout_captured") is False


def test_preflight_memory_check_guards_transient_blackwell_allocations() -> None:
    wl_48m = next(
        w for w in workloads.build_v1_characterization_workloads()
        if w.workload_id == "blackwell_g4_96gb_exclusive_48m_x128"
    )
    # On a 96 GiB VRAM / 160 GiB free-host-RAM G4 VM (calibrated against T4 empirical ~4.0x VmHWM host staging):
    # fp32 (24 GiB logical -> ~102.5 GiB required host, ~30.5 GiB required VRAM) fits!
    ok_fp32 = experiments.preflight_memory_check(
        wl_48m,
        precision="fp32",
        backend="cuda",
        available_host_bytes=160 * (1024**3),
        available_vram_bytes=94 * (1024**3),
    )
    assert ok_fp32["ok"] is True

    # fp64 (48 GiB logical -> ~204.5 GiB required host with 4.25x transient staging) MUST skip safely!
    skip_fp64 = experiments.preflight_memory_check(
        wl_48m,
        precision="fp64",
        backend="cuda",
        available_host_bytes=160 * (1024**3),
        available_vram_bytes=94 * (1024**3),
    )
    assert skip_fp64["ok"] is False
    assert "preflight_memory_guard_exceeded" in skip_fp64["reason"]
    assert "available_host_ram" in skip_fp64["reason"]


def test_resumable_runner_preserves_worker_skipped_status(tmp_path: Path) -> None:
    layout = staging.StagingLayout.from_root(tmp_path / "scratch")
    out_file = layout.out_dir / "records" / "step_skip.json"
    plan = {
        "allocation_id": "test_skip_alloc",
        "steps": [
            {
                "experiment_id": "step_skip",
                "track": "real_world_discovery_and_baselines",
                "execution_class": "unprofiled_timing",
                "cmd": ["fake"],
                "expected_output_path": str(out_file),
                "timeout_s": 10.0,
            }
        ],
    }

    def fake_runner(cmd, *, env, timeout_s):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(
                {
                    "schema": schemas.EXPERIMENT_RECORD_SCHEMA,
                    "experiment_id": "step_skip",
                    "track": "real_world_discovery_and_baselines",
                    "execution_class": "unprofiled_timing",
                    "status": "skipped",
                    "status_reason": "sklearn_dense_materialization_exceeds_safe_ram_guard",
                    "recorded_utc": schemas.utc_now_iso(),
                    "allocation_id": "test_skip_alloc",
                    "platform_class": "colab_cuda",
                    "variant": "sklearn_poly_r_regression",
                    "backend": "sklearn_cpu",
                    "workload": {},
                    "provenance": {},
                }
            ),
            encoding="utf-8",
        )
        return {"returncode": 0, "timed_out": False, "elapsed_seconds": 0.05, "stdout": "", "stderr": ""}

    res = orchestrator.execute_plan_resumable(plan, layout=layout, runner_fn=fake_runner)
    assert res["checkpoint_summary"]["status_counts"] == {"skipped": 1}


def test_v047_ab_command_generation_rotates_worker_order_and_restricts_metrics(tmp_path: Path) -> None:
    cmds = release_gates.build_v047_ab_commands(
        v047_python=tmp_path / "v047/bin/python",
        v1_python=tmp_path / "v1/bin/python",
        source_root=tmp_path / "src",
        fixtures_dir=tmp_path / "fixtures",
        out_dir=tmp_path / "out",
        backends=("cuda",),
        workers_per_variant=3,
    )
    assert cmds[0].gate_id == "v047_ab_prepare_fixtures"
    friedman_workers = [
        c.gate_id
        for c in cmds
        if c.gate_id.startswith("v047_ab__cuda__sklearn_friedman1_32768x24__")
    ]
    # 3 variants x 3 workers = 9 worker invocations, with distinct first variant per round!
    assert len(friedman_workers) == 9
    round_starts = [friedman_workers[0], friedman_workers[3], friedman_workers[6]]
    assert len({s.split("__")[3] for s in round_starts}) == 3
    for c in cmds:
        if "worker" in c.cmd:
            idx = c.cmd.index("--metrics")
            assert c.cmd[idx + 1 : idx + 3] == ["pearson", "r2"]


def test_checkpoint_resume_failure_handling_and_drive_sync(tmp_path: Path) -> None:
    layout = staging.StagingLayout.from_root(tmp_path / "scratch")
    drive_dir = tmp_path / "drive" / "alloc_test"
    plan = {
        "allocation_id": "test_alloc_01",
        "steps": [
            {
                "experiment_id": "step_1_pass",
                "track": "execution_and_scaling",
                "execution_class": "unprofiled_timing",
                "cmd": ["echo", "ok"],
                "timeout_s": 30.0,
            },
            {
                "experiment_id": "step_2_flaky",
                "track": "execution_and_scaling",
                "execution_class": "unprofiled_timing",
                "cmd": ["echo", "flaky"],
                "timeout_s": 30.0,
            },
            {
                "experiment_id": "step_3_ncu_denied",
                "track": "kernel_characterization",
                "execution_class": "profiled_ncu",
                "cmd": ["ncu"],
                "timeout_s": 30.0,
            },
        ],
    }

    calls_wave1: list[str] = []

    def fake_runner_wave1(cmd, *, env, timeout_s):
        calls_wave1.append(" ".join(cmd))
        if cmd == ["echo", "ok"]:
            return {"returncode": 0, "timed_out": False, "elapsed_seconds": 0.2, "stdout": "ok", "stderr": ""}
        if cmd == ["echo", "flaky"]:
            return {"returncode": 1, "timed_out": False, "elapsed_seconds": 0.1, "stdout": "", "stderr": "transient error"}
        return {
            "returncode": 1,
            "timed_out": False,
            "elapsed_seconds": 0.1,
            "stdout": "",
            "stderr": "ERR_NVGPUCTRPERM permission denied",
        }

    r1 = orchestrator.execute_plan_resumable(
        plan, layout=layout, drive_allocation_dir=drive_dir, runner_fn=fake_runner_wave1
    )
    assert r1["executed_count"] == 3
    assert r1["checkpoint_summary"]["status_counts"] == {"passed": 1, "failed": 1, "unsupported": 1}
    assert (drive_dir / "DRIVE_SYNC_RECEIPT.json").is_file()

    # Simulate fresh ephemeral scratch VM restoring checkpoint from Drive!
    layout_wave2 = staging.StagingLayout.from_root(tmp_path / "scratch_new_vm")
    calls_wave2: list[str] = []

    def fake_runner_wave2(cmd, *, env, timeout_s):
        calls_wave2.append(" ".join(cmd))
        return {"returncode": 0, "timed_out": False, "elapsed_seconds": 0.2, "stdout": "recovered", "stderr": ""}

    r2 = orchestrator.execute_plan_resumable(
        plan,
        layout=layout_wave2,
        drive_allocation_dir=drive_dir,
        only_ids=["step_1_pass", "step_2_flaky"],
        runner_fn=fake_runner_wave2,
    )
    # step_1_pass was already passed -> skipped automatically; only step_2_flaky ran!
    assert r2["resumed_skipped_ids"] == ["step_1_pass"]
    assert r2["executed_ids"] == ["step_2_flaky"]
    assert calls_wave2 == ["echo flaky"]


def test_merge_allocations_combines_colab_cuda_cpu_rocm_uma_and_metal(tmp_path: Path) -> None:
    specs = [
        ("colab_g4", "colab_cuda", "discrete_vram", "device_local_cudaMalloc"),
        ("colab_cpu", "colab_cpu", "host_system_ram", "host_system_ram"),
        ("local_rocm", "local_rocm_uma", "hardware_uma", "managed_hipMallocManaged"),
        ("local_metal", "local_metal_uma", "hardware_uma", "shared_uma_mtlStorageModeShared"),
    ]
    dirs: list[Path] = []
    for name, pclass, hwa, alloc_mode in specs:
        adir = tmp_path / name
        (adir / "records").mkdir(parents=True)
        (adir / "allocation_inventory.json").write_text(
            json.dumps({"allocation_id": name, "platform_class": pclass}),
            encoding="utf-8",
        )
        rec = {
            "schema": schemas.EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": f"scale__{name}",
            "track": "execution_and_scaling",
            "execution_class": "unprofiled_timing",
            "status": "passed",
            "recorded_utc": schemas.utc_now_iso(),
            "allocation_id": name,
            "platform_class": pclass,
            "variant": "v1.0.0-frozen",
            "backend": "cuda" if "cuda" in pclass else "core",
            "workload": {"workload_id": "scale_rows_32k_x32"},
            "provenance": {},
            "memory_architecture": {
                "hardware_memory_architecture": hwa,
                "actual_allocation_mode": alloc_mode,
            },
        }
        (adir / "records" / f"{rec['experiment_id']}.json").write_text(
            json.dumps(rec), encoding="utf-8"
        )
        dirs.append(adir)

    merged_out = tmp_path / "merged.json"
    merged = orchestrator.merge_allocation_bundles(dirs, merged_out)
    assert merged["validation_error_count"] == 0
    assert merged["allocation_count"] == 4
    assert merged["record_count"] == 4
    assert merged["records_by_memory_architecture"] == {
        "discrete_vram": 1,
        "hardware_uma": 2,
        "host_system_ram": 1,
    }


def test_allowed_cpu_thread_counts_never_oversubscribes() -> None:
    assert workloads.allowed_cpu_thread_counts(1) == [1]
    assert workloads.allowed_cpu_thread_counts(2) == [1, 2]
    assert workloads.allowed_cpu_thread_counts(6) == [1, 2, 4, 6]
    assert workloads.allowed_cpu_thread_counts(12) == [1, 2, 4, 8, 12]


def test_decision_path_label_parser_and_numpy_materializer() -> None:
    from tests.heterogeneous_characterization import experiments

    names = ["Elevation", "f1_slope", "soil_type_10"]
    terms = experiments._parse_decision_path_label(
        "path[Elevation>2500.5000 & f1_slope<=-0.2500 & soil_type_10>0.5]", names
    )
    assert terms == [(0, ">", 2500.5), (1, "<=", -0.25), (2, ">", 0.5)]

    try:
        import numpy as np
    except ImportError:
        return

    X = np.array(
        [
            [2600.0, -0.5, 1.0],
            [2600.0, 0.1, 1.0],
            [2400.0, -0.5, 1.0],
            [2600.0, float("nan"), 1.0],
        ],
        dtype=np.float32,
    )
    out = experiments._materialize_decision_path_numpy(X, terms)
    assert out[0] == 1.0
    assert out[1] == 0.0
    assert out[2] == 0.0
    assert np.isnan(out[3])


def test_generated_family_synthetic_generators_and_numpy_ts_baseline() -> None:
    from tests.heterogeneous_characterization import experiments

    try:
        import numpy as np
    except ImportError:
        return

    X_dp, y_dp, names_dp, sha_dp = experiments._generate_synthetic_dataset(
        2048, 12, precision="mixed", seed=7, kind="synthetic_regime_conjunctions"
    )
    assert X_dp.shape == (2048, 12) and y_dp.shape == (2048,) and len(names_dp) == 12 and len(sha_dp) == 64

    X_ts, y_ts, names_ts, sha_ts = experiments._generate_synthetic_dataset(
        2048, 12, precision="mixed", seed=7, kind="synthetic_multivariate_timeseries"
    )
    assert X_ts.shape == (2048, 12) and y_ts.shape == (2048,) and len(names_ts) == 12 and len(sha_ts) == 64
    res = experiments._manual_numpy_time_series_baseline(
        X_ts,
        y_ts,
        lags=(1, 2, 4, 8),
        windows=(4, 8, 16),
        top_k_features=6,
        max_candidates=128,
    )
    assert res["generated_features"] > 20
    assert res["best_abs_pearson"] > 0.35
    assert np.isfinite(res["elapsed_ms"]) and res["elapsed_ms"] >= 0.0
