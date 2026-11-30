"""Resumable, checkpointed, multi-track GAFIME heterogeneous benchmark orchestrator.

Key properties:
- Standard-library-only driver (never imports ``gafime`` or ``numpy``).
- Executes every benchmark or release gate in an isolated owned subprocess
  (``start_new_session=True`` + ``GAFIME_BENCH_OWNER`` + Linux ``pidfd`` cleanup).
- Persists incremental checkpoint state atomically on local ephemeral scratch
  after every single experiment and flushes verified copies out-of-band to
  Google Drive OUTSIDE timed regions.
- Resumes cleanly from interrupted sessions and supports re-running individual
  experiment IDs without repeating already-passed experiments.
- Keeps mandatory Stable qualification, legacy v0.4.7 A/B, architectural
  scaling/memory characterization, and profiler-instrumented runs strictly
  separate.
- Merges allocations across Colab NVIDIA GPUs, Colab CPU, local CPU, AMD ROCm
  UMA, and Apple Metal into a single schema-validated cross-platform bundle.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .drive_sync import (
    build_workstation_gdrive_stage_commands,
    restore_checkpoint_from_drive,
    sync_directory_tree,
)
from .hardware import (
    GPU_ROOFLINE_CATALOG,
    classify_memory_architecture,
    detect_allocation_inventory,
)
from .process_safety import (
    atomic_write_bytes,
    atomic_write_json,
    build_isolated_python_env,
    new_owner_marker,
    run_owned_subprocess,
    scan_for_forbidden_leaks,
)
from .release_gates import (
    build_mandatory_stable_gate_commands,
    build_perf14_ingest_commands,
    build_v047_ab_commands,
    write_uncollected_native_evidence_manifest,
)
from .release_pins import (
    DEFAULT_TARGET_CPYTHON_TAG,
    LEGACY_V047_LINUX_X86_64_WHEELS,
    RELEASE_V1_0_0,
    verify_pins_against_checkpoint,
)
from .schemas import (
    CHECKPOINT_STATE_SCHEMA,
    EXPERIMENT_RECORD_SCHEMA,
    VALID_STATUSES,
    utc_now_iso,
    validate_campaign_config,
    validate_evidence_manifest,
    validate_experiment_record,
)
from .staging import StagingLayout, plan_staging_commands
from .telemetry import build_ncu_command, build_nsys_command
from .workloads import (
    allowed_cpu_thread_counts,
    build_v1_characterization_workloads,
    select_workloads_for_allocation,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "v1_0_0_campaign.json"


@dataclass
class PlannedStep:
    """Single executable unit in the resumable campaign DAG."""

    experiment_id: str
    track: str
    execution_class: str
    description: str
    cmd: List[str]
    expected_output_path: str | None = None
    capture_stdout_to_output: bool = False
    requires_gpu: bool = False
    timeout_s: float = 1800.0
    extra_env: Dict[str, str] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    shuffle_group: str | None = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_campaign_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load and strictly validate a campaign configuration JSON file."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    errors = validate_campaign_config(cfg)
    if errors:
        raise ValueError("Invalid campaign config:\n- " + "\n- ".join(errors))
    return cfg


def build_simulated_allocation_inventory(
    profile_key: str,
    config: Mapping[str, Any],
    *,
    cpython_tag: str = DEFAULT_TARGET_CPYTHON_TAG,
) -> Dict[str, Any]:
    """Construct a synthetic allocation inventory for offline planning & dry-run tests."""
    profiles = config["hardware_profiles"]
    if profile_key not in profiles:
        raise ValueError(
            f"Unknown profile {profile_key!r}; expected one of: {', '.join(sorted(profiles))}"
        )
    prof = profiles[profile_key]
    platform_class = prof["platform_class"]
    has_gpu = prof["max_vram_tier_gb"] > 0 and platform_class not in {"colab_cpu", "local_cpu"}
    ref = GPU_ROOFLINE_CATALOG.get(profile_key)

    primary_gpu = None
    if has_gpu:
        primary_gpu = {
            "index": 0,
            "name": prof["display_name"],
            "uuid": f"SIMULATED-{profile_key}",
            "driver_version": "simulated",
            "compute_cap": prof["compute_capability"],
            "memory_total_mib": int(prof["max_vram_tier_gb"] * 1024),
            "memory_used_mib": 0,
            "memory_free_mib": int(prof["max_vram_tier_gb"] * 1024),
            "matched_roofline_profile": ref.profile_key if ref else None,
            "roofline_reference": asdict(ref) if ref else None,
        }

    mem_arch = classify_memory_architecture(
        platform_class=platform_class,
        gpu_info=primary_gpu,
        integrated_flag=(prof["memory_architecture"] == "hardware_uma"),
    )

    cpu_count = 12 if prof["max_vram_tier_gb"] >= 40 else (4 if has_gpu else 2)
    return {
        "schema": "gafime.heterogeneous-allocation.v1",
        "captured_utc": utc_now_iso(),
        "allocation_id": f"simulated__{profile_key}",
        "platform_class": platform_class,
        "is_colab_runtime": platform_class.startswith("colab_"),
        "simulated": True,
        "python": {
            "version": (
                f"3.{cpython_tag[3:]}.0-simulated"
                if cpython_tag.startswith("cp3") and cpython_tag[3:].isdigit()
                else cpython_tag
            ),
            "implementation": "cpython",
            "cpython_tag": cpython_tag,
        },
        "cpu": {
            "architecture": "x86_64",
            "cpu_model": "Simulated x86_64 Host CPU",
            "logical_cpu_count": cpu_count,
            "allowed_cpu_count": cpu_count,
            "allowed_cpu_ids": list(range(cpu_count)),
            "ram_total_gib": float(prof["assumed_host_ram_floor_gb"]),
            "expected_gafime_core_simd_isa": "avx2",
        },
        "gpus": [primary_gpu] if primary_gpu else [],
        "primary_gpu": primary_gpu,
        "memory_architecture": mem_arch.to_dict(),
        "profiler_capabilities": {
            "tools": {
                "ncu": {"available": has_gpu, "path": "/usr/local/cuda/bin/ncu" if has_gpu else None},
                "nsys": {"available": has_gpu, "path": "/usr/local/cuda/bin/nsys" if has_gpu else None},
                "nvidia-smi": {"available": has_gpu, "path": "/usr/bin/nvidia-smi" if has_gpu else None},
            },
            "ncu_counter_permission_hint": "likely_permitted_verify_at_runtime" if has_gpu else "tool_missing",
        },
    }


def _shuffle_independent_groups(
    steps: List[PlannedStep], *, seed: int
) -> List[PlannedStep]:
    """Deterministically shuffle steps within each independent ``shuffle_group`` while preserving order."""
    rng = random.Random(seed)
    group_indices: Dict[str, List[int]] = {}
    for idx, step in enumerate(steps):
        if step.shuffle_group:
            group_indices.setdefault(step.shuffle_group, []).append(idx)

    result = list(steps)
    for group_name in sorted(group_indices):
        indices = group_indices[group_name]
        items = [result[i] for i in indices]
        rng.shuffle(items)
        for pos, item in zip(indices, items):
            result[pos] = item
    return result


def build_execution_plan(
    *,
    inventory: Mapping[str, Any],
    layout: StagingLayout,
    config: Mapping[str, Any],
    tracks: Sequence[str] | None = None,
    cuda_so_path: Path | None = None,
    include_perf14: bool = False,
    shuffle_seed: int | None = None,
    repo_root: Path | None = None,
    cu_per_hour: float | None = None,
) -> Dict[str, Any]:
    """Build the complete, hardware-adaptive, resumable campaign execution plan."""
    stat_cfg = config["statistical_policy"]
    cpython_tag = str(inventory["python"]["cpython_tag"])
    primary_gpu = inventory.get("primary_gpu")
    has_gpu = primary_gpu is not None and inventory.get("platform_class") in {
        "colab_cuda",
        "local_cuda",
    }
    vram_gb = (
        float(primary_gpu["memory_total_mib"]) / 1024.0
        if (primary_gpu and primary_gpu.get("memory_total_mib"))
        else 0.0
    )
    host_ram_gb = float(inventory["cpu"].get("ram_total_gib") or 0.0)
    allowed_cpus = int(inventory["cpu"].get("allowed_cpu_count") or 1)
    allocation_id = str(inventory["allocation_id"])
    platform_class = str(inventory["platform_class"])

    selected_tracks = set(tracks) if tracks else {
        "mandatory_stable_qualification",
        "v047_legacy_comparison",
        "v1_only_capabilities",
        "execution_and_scaling",
        "memory_architecture",
        "kernel_characterization",
        "real_world_discovery_and_baselines",
        "generated_families",
    }

    steps: List[PlannedStep] = []
    skipped_items: List[Dict[str, Any]] = []
    framework_root = str(repo_root or Path(__file__).resolve().parents[2])

    # Track 1: Mandatory Stable Qualification (exact tests/release_measure harnesses)
    if "mandatory_stable_qualification" in selected_tracks:
        gate_cmds = build_mandatory_stable_gate_commands(
            v1_python=layout.v1_python,
            source_root=layout.source_dir,
            bundle_dir=layout.bundle_dir,
            out_dir=layout.out_dir,
            cpython_tag=cpython_tag,
            cuda_so_path=cuda_so_path,
            has_gpu=has_gpu,
            split_perf13_by_backend=True,
            perf13_order_repetitions=int(stat_cfg["canonical_perf13_order_repetitions"]),
            cold_repetitions=int(stat_cfg["canonical_cold_repetitions"]),
        )
        for gc in gate_cmds:
            if gc.track not in selected_tracks:
                continue
            steps.append(
                PlannedStep(
                    experiment_id=gc.gate_id,
                    track=gc.track,
                    execution_class=gc.execution_class,
                    description=gc.description,
                    cmd=gc.cmd,
                    expected_output_path=gc.expected_output_path,
                    capture_stdout_to_output=gc.capture_stdout_to_output,
                    requires_gpu=gc.requires_gpu,
                    timeout_s=gc.timeout_s,
                    notes=gc.notes,
                )
            )
        if include_perf14:
            for gc in build_perf14_ingest_commands(
                v1_python=layout.v1_python,
                source_root=layout.source_dir,
                bundle_dir=layout.bundle_dir,
                out_dir=layout.out_dir,
                cpython_tag=cpython_tag,
                source_sha=RELEASE_V1_0_0.frozen_source_sha,
            ):
                steps.append(
                    PlannedStep(
                        experiment_id=gc.gate_id,
                        track=gc.track,
                        execution_class=gc.execution_class,
                        description=gc.description,
                        cmd=gc.cmd,
                        expected_output_path=gc.expected_output_path,
                        requires_gpu=gc.requires_gpu,
                        timeout_s=gc.timeout_s,
                    )
                )

    # Track 2: Controlled Published v0.4.7 vs Frozen v1.0.0 A/B (cp310..cp314 canonical pins)
    if "v047_legacy_comparison" in selected_tracks:
        if cpython_tag in LEGACY_V047_LINUX_X86_64_WHEELS:
            ab_backends = ("cuda", "core") if has_gpu else ("core",)
            for gc in build_v047_ab_commands(
                v047_python=layout.v047_python,
                v1_python=layout.v1_python,
                source_root=layout.source_dir,
                fixtures_dir=layout.fixtures_dir,
                out_dir=layout.out_dir,
                backends=ab_backends,
                workers_per_variant=int(stat_cfg["v047_ab_workers_per_variant"]),
                repeats_per_worker=int(stat_cfg["v047_ab_repeats_per_worker"]),
            ):
                steps.append(
                    PlannedStep(
                        experiment_id=gc.gate_id,
                        track=gc.track,
                        execution_class=gc.execution_class,
                        description=gc.description,
                        cmd=gc.cmd,
                        expected_output_path=gc.expected_output_path,
                        requires_gpu=gc.requires_gpu,
                        timeout_s=gc.timeout_s,
                    )
                )
        else:
            skipped_items.append(
                {
                    "experiment_id": "v047_legacy_comparison_suite",
                    "track": "v047_legacy_comparison",
                    "status": "skipped",
                    "reason": (
                        f"canonical_v047_wheels_pinned_for_"
                        f"{'_'.join(sorted(LEGACY_V047_LINUX_X86_64_WHEELS))}_"
                        f"but_runtime_is_{cpython_tag}"
                    ),
                }
            )

    # Track 3: Extended Execution, Scaling, Blackwell 96 GB, Memory & Numerical Oracle
    ext_tracks = selected_tracks & {
        "execution_and_scaling",
        "v1_only_capabilities",
        "memory_architecture",
    }
    if ext_tracks:
        all_wl = build_v1_characterization_workloads()
        eligible_wl, wl_skipped = select_workloads_for_allocation(
            all_wl,
            has_gpu=has_gpu,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            tracks=sorted(ext_tracks),
        )
        skipped_items.extend(wl_skipped)

        primary_backend = "cuda" if has_gpu else "core"
        records_dir = layout.out_dir / "records"
        cu_flags = ["--cu-per-hour", str(cu_per_hour)] if cu_per_hour else []

        for wl in eligible_wl:
            if wl.category == "numerical_oracle":
                exp_id = f"oracle__{wl.workload_id}"
                out_path = str(records_dir / f"{exp_id}.json")
                steps.append(
                    PlannedStep(
                        experiment_id=exp_id,
                        track=wl.track,
                        execution_class="correctness_only",
                        description=wl.description,
                        cmd=[
                            str(layout.v1_python),
                            "-m",
                            "tests.heterogeneous_characterization.experiments",
                            "--mode",
                            "numerical_oracle",
                            "--workload-id",
                            wl.workload_id,
                            "--oracle-backends",
                            "core,cuda" if has_gpu else "core",
                            "--experiment-id",
                            exp_id,
                            "--allocation-id",
                            allocation_id,
                            "--platform-class",
                            platform_class,
                            "--output",
                            out_path,
                        ],
                        expected_output_path=out_path,
                        requires_gpu=has_gpu,
                        extra_env={"PYTHONPATH": framework_root},
                    )
                )
                continue

            if wl.category == "cpu_thread_scaling":
                for threads in allowed_cpu_thread_counts(allowed_cpus):
                    for prec in wl.precisions:
                        exp_id = f"cpu_threads__{wl.workload_id}__t{threads}__{prec}"
                        out_path = str(records_dir / f"{exp_id}.json")
                        steps.append(
                            PlannedStep(
                                experiment_id=exp_id,
                                track=wl.track,
                                execution_class="unprofiled_timing",
                                description=f"Core thread scaling ({threads} Rayon threads, {prec}) on {wl.workload_id}.",
                                cmd=[
                                    str(layout.v1_python),
                                    "-m",
                                    "tests.heterogeneous_characterization.experiments",
                                    "--mode",
                                    "scaling",
                                    "--workload-id",
                                    wl.workload_id,
                                    "--backend",
                                    "core",
                                    "--precision",
                                    prec,
                                    "--warmups",
                                    str(int(stat_cfg["scaling_warmups"])),
                                    "--repetitions",
                                    str(int(stat_cfg["scaling_repetitions"])),
                                    "--experiment-id",
                                    exp_id,
                                    "--allocation-id",
                                    allocation_id,
                                    "--platform-class",
                                    platform_class,
                                    *cu_flags,
                                    "--output",
                                    out_path,
                                ],
                                expected_output_path=out_path,
                                requires_gpu=False,
                                extra_env={
                                    "PYTHONPATH": framework_root,
                                    "RAYON_NUM_THREADS": str(threads),
                                },
                                shuffle_group="cpu_thread_scaling",
                            )
                        )
                continue

            if wl.category == "residency_and_cache_lifecycle":
                for prec in wl.precisions:
                    exp_id = f"memory_lifecycle__{primary_backend}__{prec}"
                    out_path = str(records_dir / f"{exp_id}.json")
                    steps.append(
                        PlannedStep(
                            experiment_id=exp_id,
                            track="memory_architecture",
                            execution_class="unprofiled_timing",
                            description=f"Residency, LRU miss/hit/eviction, and compiled close() lifecycle [{primary_backend}, {prec}].",
                            cmd=[
                                str(layout.v1_python),
                                "-m",
                                "tests.heterogeneous_characterization.experiments",
                                "--mode",
                                "residency_lifecycle",
                                "--workload-id",
                                wl.workload_id,
                                "--backend",
                                primary_backend,
                                "--precision",
                                prec,
                                "--experiment-id",
                                exp_id,
                                "--allocation-id",
                                allocation_id,
                                "--platform-class",
                                platform_class,
                                "--output",
                                out_path,
                            ],
                            expected_output_path=out_path,
                            requires_gpu=has_gpu,
                            extra_env={"PYTHONPATH": framework_root},
                            shuffle_group="memory_lifecycle",
                        )
                    )
                continue

            if wl.category == "cuda_graph_replay":
                for prec in wl.precisions:
                    exp_id = f"cuda_graph__{wl.workload_id}__{prec}"
                    out_path = str(records_dir / f"{exp_id}.json")
                    steps.append(
                        PlannedStep(
                            experiment_id=exp_id,
                            track="v1_only_capabilities",
                            execution_class="unprofiled_timing",
                            description=f"CUDA Graph capture vs interleaved replay [{prec}] with maxT permutations.",
                            cmd=[
                                str(layout.v1_python),
                                "-m",
                                "tests.heterogeneous_characterization.experiments",
                                "--mode",
                                "cuda_graph",
                                "--workload-id",
                                wl.workload_id,
                                "--backend",
                                "cuda",
                                "--precision",
                                prec,
                                "--repetitions",
                                "10",
                                "--experiment-id",
                                exp_id,
                                "--allocation-id",
                                allocation_id,
                                "--platform-class",
                                platform_class,
                                "--output",
                                out_path,
                            ],
                            expected_output_path=out_path,
                            requires_gpu=True,
                            extra_env={"PYTHONPATH": framework_root},
                            shuffle_group="cuda_graph",
                        )
                    )
                continue

            # Standard scaling / v1-only capability workloads
            is_large_matrix = (wl.rows * wl.features) >= 250_000_000
            wl_warmups = int(
                stat_cfg.get("large_matrix_warmups", 3)
                if is_large_matrix
                else stat_cfg["scaling_warmups"]
            )
            wl_reps = int(
                stat_cfg.get("large_matrix_repetitions", 9)
                if is_large_matrix
                else stat_cfg["scaling_repetitions"]
            )
            for prec in wl.precisions:
                exp_id = f"scale__{wl.workload_id}__{primary_backend}__{prec}"
                out_path = str(records_dir / f"{exp_id}.json")
                steps.append(
                    PlannedStep(
                        experiment_id=exp_id,
                        track=wl.track,
                        execution_class="unprofiled_timing",
                        description=f"{wl.description} [{primary_backend}, {prec}]",
                        cmd=[
                            str(layout.v1_python),
                            "-m",
                            "tests.heterogeneous_characterization.experiments",
                            "--mode",
                            "scaling",
                            "--workload-id",
                            wl.workload_id,
                            "--backend",
                            primary_backend,
                            "--precision",
                            prec,
                            "--warmups",
                            str(wl_warmups),
                            "--repetitions",
                            str(wl_reps),
                            "--experiment-id",
                            exp_id,
                            "--allocation-id",
                            allocation_id,
                            "--platform-class",
                            platform_class,
                            *(["--sample-gpu-telemetry"] if has_gpu else []),
                            *cu_flags,
                            "--output",
                            out_path,
                        ],
                        expected_output_path=out_path,
                        requires_gpu=wl.requires_gpu or has_gpu,
                        extra_env={"PYTHONPATH": framework_root},
                        shuffle_group=wl.category,
                    )
                )

    # Track 3b: Real-World Tabular Datasets (sklearn manual CPU baselines + leakage-safe CV)
    if "real_world_discovery_and_baselines" in selected_tracks:
        real_all = build_v1_characterization_workloads()
        real_eligible, real_skipped = select_workloads_for_allocation(
            real_all,
            has_gpu=has_gpu,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            tracks=["real_world_discovery_and_baselines"],
        )
        skipped_items.extend(real_skipped)
        records_dir = layout.out_dir / "records"
        ds_cache_dir = layout.fixtures_dir / "real_datasets"
        primary_backend = "cuda" if has_gpu else "core"

        for wl in real_eligible:
            baseline_lanes: List[tuple[str, str]] = [
                ("sklearn_poly_r_regression", "fp64"),
                ("gafime_core_oneshot", "mixed"),
                ("gafime_core_compiled", "mixed"),
                ("gafime_core_compiled", "fp64"),
            ]
            if has_gpu:
                baseline_lanes.extend(
                    [
                        ("gafime_cuda_oneshot", "mixed"),
                        ("gafime_cuda_compiled", "mixed"),
                        ("gafime_cuda_compiled", "fp64"),
                    ]
                )
            if wl.workload_id == "real_sklearn_california_housing":
                baseline_lanes.append(("gafime_selector", "mixed"))

            for tool, prec in baseline_lanes:
                exp_id = f"real_baseline__{wl.workload_id}__{tool}__{prec}"
                out_path = str(records_dir / f"{exp_id}.json")
                steps.append(
                    PlannedStep(
                        experiment_id=exp_id,
                        track="real_world_discovery_and_baselines",
                        execution_class="unprofiled_timing",
                        description=(
                            f"Fresh-process workflow-level real-world baseline [{tool}, {prec}] "
                            f"on {wl.workload_id} (not an apples-to-apples kernel speedup)."
                        ),
                        cmd=[
                            str(layout.v1_python),
                            "-m",
                            "tests.heterogeneous_characterization.experiments",
                            "--mode",
                            "sklearn_baseline",
                            "--workload-id",
                            wl.workload_id,
                            "--baseline-tool",
                            tool,
                            "--backend",
                            "cuda" if "cuda" in tool else "core",
                            "--precision",
                            prec,
                            "--warmups",
                            "2",
                            "--repetitions",
                            "7",
                            "--dataset-cache-dir",
                            str(ds_cache_dir),
                            "--experiment-id",
                            exp_id,
                            "--allocation-id",
                            allocation_id,
                            "--platform-class",
                            platform_class,
                            "--output",
                            out_path,
                        ],
                        expected_output_path=out_path,
                        requires_gpu=("cuda" in tool),
                        extra_env={"PYTHONPATH": framework_root},
                        shuffle_group=f"real_baseline__{wl.workload_id}",
                        notes=(
                            "Workflow-level baseline across non-equivalent centering/materialization "
                            "semantics; includes both mixed and fp64 GAFIME compiled lanes."
                        ),
                    )
                )

            cv_exp_id = f"real_cv__{wl.workload_id}__{primary_backend}__mixed"
            cv_out_path = str(records_dir / f"{cv_exp_id}.json")
            steps.append(
                PlannedStep(
                    experiment_id=cv_exp_id,
                    track="real_world_discovery_and_baselines",
                    execution_class="predictive_validation",
                    description=f"Leakage-safe 5-fold CV (raw vs sklearn vs GAFIME) on {wl.workload_id}.",
                    cmd=[
                        str(layout.v1_python),
                        "-m",
                        "tests.heterogeneous_characterization.experiments",
                        "--mode",
                        "real_world_discovery_cv",
                        "--workload-id",
                        wl.workload_id,
                        "--backend",
                        primary_backend,
                        "--precision",
                        "mixed",
                        "--top-k",
                        "16",
                        "--cv-folds",
                        "5",
                        "--cv-max-rows",
                        str(wl.cv_max_rows),
                        "--dataset-cache-dir",
                        str(ds_cache_dir),
                        "--experiment-id",
                        cv_exp_id,
                        "--allocation-id",
                        allocation_id,
                        "--platform-class",
                        platform_class,
                        "--output",
                        cv_out_path,
                    ],
                    expected_output_path=cv_out_path,
                    requires_gpu=has_gpu,
                    extra_env={"PYTHONPATH": framework_root},
                    notes="Bounded downstream predictive validation; strictly separate from kernel throughput claims.",
                )
            )

    # Track 3c: Native Generated Families (Track E — decision_path / GBDT & time_series)
    if "generated_families" in selected_tracks:
        gf_all = build_v1_characterization_workloads()
        gf_eligible, gf_skipped = select_workloads_for_allocation(
            gf_all,
            has_gpu=has_gpu,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            tracks=["generated_families"],
        )
        skipped_items.extend(gf_skipped)
        records_dir = layout.out_dir / "records"
        ds_cache_dir = layout.fixtures_dir / "real_datasets"
        primary_backend = "cuda" if has_gpu else "core"
        cu_flags = ["--cu-per-hour", str(cu_per_hour)] if cu_per_hour else []

        for wl in gf_eligible:
            mode = "time_series" if wl.category == "time_series_benchmark" else "decision_path"
            is_heavy = wl.rows >= 1_000_000
            warmups = 2 if is_heavy else 3
            reps = 5 if is_heavy else 9
            for prec in wl.precisions:
                exp_id = f"gen_{mode}__{wl.workload_id}__{primary_backend}__{prec}"
                out_path = str(records_dir / f"{exp_id}.json")
                cmd = [
                    str(layout.v1_python),
                    "-m",
                    "tests.heterogeneous_characterization.experiments",
                    "--mode",
                    mode,
                    "--workload-id",
                    wl.workload_id,
                    "--backend",
                    primary_backend,
                    "--precision",
                    prec,
                    "--warmups",
                    str(warmups),
                    "--repetitions",
                    str(reps),
                    "--dataset-cache-dir",
                    str(ds_cache_dir),
                    "--experiment-id",
                    exp_id,
                    "--allocation-id",
                    allocation_id,
                    "--platform-class",
                    platform_class,
                    *cu_flags,
                    "--output",
                    out_path,
                ]
                if has_gpu:
                    cmd.append("--sample-gpu-telemetry")
                steps.append(
                    PlannedStep(
                        experiment_id=exp_id,
                        track="generated_families",
                        execution_class="unprofiled_timing",
                        description=f"Native {mode} ({primary_backend}, {prec}) on {wl.workload_id}.",
                        cmd=cmd,
                        expected_output_path=out_path,
                        requires_gpu=wl.requires_gpu or has_gpu,
                        extra_env={"PYTHONPATH": framework_root},
                        shuffle_group=f"generated_{mode}",
                        timeout_s=1800.0 if is_heavy else 900.0,
                    )
                )

    # Track 4: Strictly Isolated Kernel Profiling (nsys + ncu; never mixed with unprofiled timing!)
    if "kernel_characterization" in selected_tracks and has_gpu:
        prof_dir = layout.out_dir / "profiling"
        # 4a. Paired v0.4.7 vs v1.0.0 kernel-evolution profiling on identical Friedman fixture (cp310..cp314)
        if cpython_tag in LEGACY_V047_LINUX_X86_64_WHEELS:
            perf08_script = str(layout.source_dir / "tests/release_measure/perf_08_v047_distribution_ab.py")
            friedman_npz = str(layout.fixtures_dir / "sklearn_friedman1_32768x24.npz")
            steps.append(
                PlannedStep(
                    experiment_id="prof_prepare__ab_friedman",
                    track="kernel_characterization",
                    execution_class="correctness_only",
                    description="Ensure shared Friedman .npz fixture is prepared before isolated v0.4.7/v1.0.0 profiling.",
                    cmd=[
                        str(layout.v047_python),
                        perf08_script,
                        "prepare",
                        "--output-dir",
                        str(layout.fixtures_dir),
                    ],
                    expected_output_path=friedman_npz,
                    requires_gpu=False,
                    timeout_s=300.0,
                )
            )
            for variant_label, py_bin, extra_flags in (
                ("v047", layout.v047_python, []),
                ("v100_nocache", layout.v1_python, ["--cache-size", "0"]),
                ("v100_compiled", layout.v1_python, ["--include-compiled"]),
            ):
                paired_cmd = [
                    str(py_bin),
                    perf08_script,
                    "worker",
                    "--dataset",
                    friedman_npz,
                    "--backend",
                    "cuda",
                    "--metrics",
                    "pearson",
                    "r2",
                    "--input-format",
                    "numpy",
                    "--max-arity",
                    "3",
                    "--repeats",
                    "2",
                    *extra_flags,
                    "--output",
                    str(prof_dir / f"profile_target_ab_{variant_label}.json"),
                ]
                steps.append(
                    PlannedStep(
                        experiment_id=f"prof_nsys__ab_friedman__{variant_label}",
                        track="kernel_characterization",
                        execution_class="profiled_nsys",
                        description=f"Isolated Nsight Systems H2D/D2H/sync/launch profile for {variant_label} on Friedman 32Kx24.",
                        cmd=build_nsys_command(
                            paired_cmd, output_prefix=prof_dir / f"nsys_ab_friedman_{variant_label}"
                        ),
                        expected_output_path=str(prof_dir / f"nsys_ab_friedman_{variant_label}.nsys-rep"),
                        requires_gpu=True,
                    )
                )
                steps.append(
                    PlannedStep(
                        experiment_id=f"prof_ncu__ab_friedman__{variant_label}",
                        track="kernel_characterization",
                        execution_class="profiled_ncu",
                        description=f"Isolated Nsight Compute kernel evolution Roofline profile for {variant_label} on Friedman 32Kx24.",
                        cmd=build_ncu_command(
                            paired_cmd,
                            output_rep=prof_dir / f"ncu_ab_friedman_{variant_label}.ncu-rep",
                            launch_count=20,
                        ),
                        expected_output_path=str(prof_dir / f"ncu_ab_friedman_{variant_label}.ncu-rep"),
                        requires_gpu=True,
                    )
                )

        # 4b. v1.0.0 multi-precision (fp32/mixed/fp64) continuous, MI, Spearman, and CUDA Graph profiles
        for prec in ("fp32", "mixed", "fp64"):
            target_worker = [
                str(layout.v1_python),
                "-m",
                "tests.heterogeneous_characterization.experiments",
                "--mode",
                "scaling",
                "--workload-id",
                "scale_rows_256k_x32",
                "--backend",
                "cuda",
                "--precision",
                prec,
                "--warmups",
                "1",
                "--repetitions",
                "2",
                "--output",
                str(prof_dir / f"profile_target_v1_{prec}.json"),
            ]
            steps.append(
                PlannedStep(
                    experiment_id=f"prof_nsys__v1_256k_x32__{prec}",
                    track="kernel_characterization",
                    execution_class="profiled_nsys",
                    description=f"Isolated Nsight Systems timeline & H2D/D2H/sync capture for v1.0.0 [{prec}].",
                    cmd=build_nsys_command(
                        target_worker, output_prefix=prof_dir / f"nsys_v1_256k_x32_{prec}"
                    ),
                    expected_output_path=str(prof_dir / f"nsys_v1_256k_x32_{prec}.nsys-rep"),
                    requires_gpu=True,
                    extra_env={"PYTHONPATH": framework_root},
                )
            )
            steps.append(
                PlannedStep(
                    experiment_id=f"prof_ncu__v1_256k_x32__{prec}",
                    track="kernel_characterization",
                    execution_class="profiled_ncu",
                    description=f"Isolated Nsight Compute Roofline & microarchitecture capture for v1.0.0 [{prec}].",
                    cmd=build_ncu_command(
                        target_worker,
                        output_rep=prof_dir / f"ncu_v1_256k_x32_{prec}.ncu-rep",
                        launch_count=15,
                    ),
                    expected_output_path=str(prof_dir / f"ncu_v1_256k_x32_{prec}.ncu-rep"),
                    requires_gpu=True,
                    extra_env={"PYTHONPATH": framework_root},
                )
            )

        for v1_wl, mode_name, tag in (
            ("v1_only_gpu_mi_64k_x32", "scaling", "mi_64k_x32"),
            ("v1_only_gpu_spearman_cached_4k_x32", "scaling", "spearman_cached_4k_x32"),
            ("v1_only_cuda_graph_and_permutations", "cuda_graph", "cuda_graph_maxt"),
        ):
            v1_target = [
                str(layout.v1_python),
                "-m",
                "tests.heterogeneous_characterization.experiments",
                "--mode",
                mode_name,
                "--workload-id",
                v1_wl,
                "--backend",
                "cuda",
                "--precision",
                "mixed",
                "--warmups",
                "1",
                "--repetitions",
                "2",
                "--output",
                str(prof_dir / f"profile_target_v1_{tag}.json"),
            ]
            if mode_name == "cuda_graph":
                steps.append(
                    PlannedStep(
                        experiment_id=f"prof_nsys__v1_{tag}__mixed",
                        track="kernel_characterization",
                        execution_class="profiled_nsys",
                        description=f"Isolated Nsight Systems CUDA Graph capture & replay verification [{tag}].",
                        cmd=build_nsys_command(
                            v1_target, output_prefix=prof_dir / f"nsys_v1_{tag}_mixed"
                        ),
                        expected_output_path=str(prof_dir / f"nsys_v1_{tag}_mixed.nsys-rep"),
                        requires_gpu=True,
                        extra_env={"PYTHONPATH": framework_root},
                    )
                )
            else:
                steps.append(
                    PlannedStep(
                        experiment_id=f"prof_ncu__v1_{tag}__mixed",
                        track="kernel_characterization",
                        execution_class="profiled_ncu",
                        description=f"Isolated Nsight Compute profile for v1-only native GPU kernel [{tag}, mixed].",
                        cmd=build_ncu_command(
                            v1_target,
                            output_rep=prof_dir / f"ncu_v1_{tag}_mixed.ncu-rep",
                            launch_count=15,
                        ),
                        expected_output_path=str(prof_dir / f"ncu_v1_{tag}_mixed.ncu-rep"),
                        requires_gpu=True,
                        extra_env={"PYTHONPATH": framework_root},
                    )
                )

    if shuffle_seed is not None:
        steps = _shuffle_independent_groups(steps, seed=shuffle_seed)

    return {
        "schema": "gafime.heterogeneous-execution-plan.v1",
        "generated_utc": utc_now_iso(),
        "allocation_id": allocation_id,
        "platform_class": platform_class,
        "has_gpu": has_gpu,
        "vram_gb": round(vram_gb, 3),
        "host_ram_gb": round(host_ram_gb, 3),
        "allowed_cpus": allowed_cpus,
        "selected_tracks": sorted(selected_tracks),
        "shuffle_seed": shuffle_seed,
        "step_count": len(steps),
        "skipped_count": len(skipped_items),
        "steps": [s.to_dict() for s in steps],
        "skipped": skipped_items,
    }


class CheckpointStore:
    """Atomic, resumable per-allocation campaign state store."""

    def __init__(self, state_path: Path, allocation_id: str) -> None:
        self.path = Path(state_path)
        self.allocation_id = allocation_id
        self.state = self._load_or_init()

    def _load_or_init(self) -> Dict[str, Any]:
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema") == CHECKPOINT_STATE_SCHEMA:
                return data
        return {
            "schema": CHECKPOINT_STATE_SCHEMA,
            "allocation_id": self.allocation_id,
            "created_utc": utc_now_iso(),
            "updated_utc": utc_now_iso(),
            "experiments": {},
        }

    def is_completed(self, experiment_id: str) -> bool:
        entry = self.state["experiments"].get(experiment_id)
        if not isinstance(entry, dict) or entry.get("status") != "passed":
            return False
        out_path = entry.get("output_path")
        if out_path:
            p = Path(str(out_path))
            if not p.is_file() or p.stat().st_size == 0:
                return False
        return True

    def record_outcome(
        self,
        experiment_id: str,
        *,
        track: str,
        execution_class: str,
        status: str,
        status_reason: str = "",
        elapsed_seconds: float = 0.0,
        output_path: str | None = None,
        returncode: int | None = None,
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid experiment status: {status!r}")
        self.state["experiments"][experiment_id] = {
            "experiment_id": experiment_id,
            "track": track,
            "execution_class": execution_class,
            "status": status,
            "status_reason": status_reason,
            "elapsed_seconds": round(float(elapsed_seconds), 4),
            "output_path": output_path,
            "returncode": returncode,
            "updated_utc": utc_now_iso(),
        }
        self.state["updated_utc"] = utc_now_iso()
        atomic_write_json(self.path, self.state)

    def summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for item in self.state["experiments"].values():
            st = str(item.get("status", "unknown"))
            counts[st] = counts.get(st, 0) + 1
        return {
            "allocation_id": self.allocation_id,
            "total_recorded": len(self.state["experiments"]),
            "status_counts": counts,
            "updated_utc": self.state.get("updated_utc"),
        }


def verify_step_expected_output(step: Mapping[str, Any]) -> tuple[str, str]:
    """Validate that a zero-exit step actually produced valid, non-empty evidence."""
    out_path_raw = step.get("expected_output_path")
    if not out_path_raw:
        return "passed", ""
    out_path = Path(str(out_path_raw))
    if not out_path.is_file():
        return "failed", f"expected_output_missing: {out_path}"
    if out_path.stat().st_size == 0:
        return "failed", f"expected_output_empty: {out_path}"

    if out_path.suffix.lower() == ".json":
        try:
            obj = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return "failed", f"expected_output_invalid_json: {type(exc).__name__}: {exc}"
        if isinstance(obj, dict):
            if obj.get("schema") == EXPERIMENT_RECORD_SCHEMA:
                errs = validate_experiment_record(obj)
                if errs:
                    return "failed", f"experiment_record_schema_invalid: {'; '.join(errs[:4])}"
                return str(obj["status"]), str(obj.get("status_reason", ""))
            raw_status = str(obj.get("status", "")).lower()
            if raw_status in {"failed", "fail", "error"}:
                return "failed", f"output_json_reported_status_{raw_status}"
            if obj.get("ok") is False:
                return "failed", "output_json_reported_ok_false"
            claim_failures = obj.get("claim_failures")
            if isinstance(claim_failures, list) and claim_failures:
                return (
                    "inconclusive",
                    f"claim_failures_present: {', '.join(str(x) for x in claim_failures[:5])}",
                )
    return "passed", ""


def execute_plan_resumable(
    plan: Mapping[str, Any],
    *,
    layout: StagingLayout,
    drive_allocation_dir: Path | None = None,
    only_ids: Sequence[str] | None = None,
    force_rerun_ids: Sequence[str] | None = None,
    runner_fn=run_owned_subprocess,
) -> Dict[str, Any]:
    """Execute planned steps on local scratch with per-step checkpointing and Drive flush."""
    allocation_id = str(plan["allocation_id"])
    layout.out_dir.mkdir(parents=True, exist_ok=True)
    if drive_allocation_dir is not None:
        restore_checkpoint_from_drive(drive_allocation_dir, layout.out_dir)

    write_uncollected_native_evidence_manifest(layout.out_dir / "native-evidence.json")
    store = CheckpointStore(layout.out_dir / "checkpoint_state.json", allocation_id)
    only_set = set(only_ids) if only_ids else None
    force_set = set(force_rerun_ids) if force_rerun_ids else set()

    executed_now: List[str] = []
    resumed_skipped: List[str] = []
    owner_marker = new_owner_marker()

    for step in plan["steps"]:
        exp_id = str(step["experiment_id"])
        if only_set is not None and exp_id not in only_set:
            continue
        if store.is_completed(exp_id) and exp_id not in force_set:
            resumed_skipped.append(exp_id)
            continue

        expected_out = step.get("expected_output_path")
        if expected_out:
            Path(str(expected_out)).parent.mkdir(parents=True, exist_ok=True)

        env = build_isolated_python_env(
            layout.scratch_root,
            extra_env=step.get("extra_env") or {},
            owner_marker=owner_marker,
        )
        res = runner_fn(
            step["cmd"],
            env=env,
            timeout_s=float(step.get("timeout_s", 1800.0)),
        )

        # Persist raw logs per experiment inside local scratch.
        log_dir = layout.out_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stdout_text = res.get("stdout", "")
        stderr_text = res.get("stderr", "")
        (log_dir / f"{exp_id}.stdout.log").write_text(stdout_text, encoding="utf-8")
        (log_dir / f"{exp_id}.stderr.log").write_text(stderr_text, encoding="utf-8")

        if res.get("timed_out"):
            status = "failed"
            reason = f"subprocess_timed_out_after_{step.get('timeout_s')}s"
        elif res.get("returncode") == 0:
            if step.get("capture_stdout_to_output") and expected_out and stdout_text.strip():
                atomic_write_bytes(Path(str(expected_out)), stdout_text.encode("utf-8"))
            status, reason = verify_step_expected_output(step)
        else:
            stderr_snip = stderr_text.strip().splitlines()
            if "ERR_NVGPUCTRPERM" in stderr_text + stdout_text:
                status = "unsupported"
                reason = "ERR_NVGPUCTRPERM_gpu_counters_restricted"
            else:
                status = "failed"
                reason = stderr_snip[-1][:200] if stderr_snip else f"exit_code_{res.get('returncode')}"

        store.record_outcome(
            exp_id,
            track=str(step["track"]),
            execution_class=str(step["execution_class"]),
            status=status,
            status_reason=reason,
            elapsed_seconds=float(res.get("elapsed_seconds", 0.0)),
            output_path=step.get("expected_output_path"),
            returncode=res.get("returncode"),
        )
        executed_now.append(exp_id)

        # Out-of-band Drive checkpoint sync AFTER timed execution ends.
        if drive_allocation_dir is not None:
            sync_directory_tree(layout.out_dir, drive_allocation_dir)

    return {
        "allocation_id": allocation_id,
        "executed_count": len(executed_now),
        "resumed_skipped_count": len(resumed_skipped),
        "executed_ids": executed_now,
        "resumed_skipped_ids": resumed_skipped,
        "checkpoint_summary": store.summary(),
    }


def merge_allocation_bundles(
    allocation_dirs: Sequence[Path],
    output_path: Path,
) -> Dict[str, Any]:
    """Merge Colab CUDA/CPU, local CPU, AMD ROCm UMA, and Apple Metal allocation bundles."""
    merged_allocations: List[Dict[str, Any]] = []
    merged_records: List[Dict[str, Any]] = []
    validation_errors: Dict[str, List[str]] = {}

    for alloc_dir in allocation_dirs:
        root = Path(alloc_dir)
        inv_path = root / "allocation_inventory.json"
        if inv_path.is_file():
            merged_allocations.append(json.loads(inv_path.read_text(encoding="utf-8")))
        records_dir = root / "records"
        if records_dir.is_dir():
            for rec_file in sorted(records_dir.glob("*.json")):
                rec = json.loads(rec_file.read_text(encoding="utf-8"))
                errs = validate_experiment_record(rec)
                if errs:
                    validation_errors[str(rec_file)] = errs
                else:
                    merged_records.append(rec)

    by_platform: Dict[str, int] = {}
    by_mem_arch: Dict[str, int] = {}
    for rec in merged_records:
        pc = str(rec.get("platform_class", "unknown"))
        by_platform[pc] = by_platform.get(pc, 0) + 1
        ma = str((rec.get("memory_architecture") or {}).get("hardware_memory_architecture", "unknown"))
        by_mem_arch[ma] = by_mem_arch.get(ma, 0) + 1

    bundle = {
        "schema": "gafime.heterogeneous-merged-results.v1",
        "merged_utc": utc_now_iso(),
        "allocation_count": len(merged_allocations),
        "record_count": len(merged_records),
        "records_by_platform_class": by_platform,
        "records_by_memory_architecture": by_mem_arch,
        "validation_error_count": len(validation_errors),
        "validation_errors": validation_errors,
        "allocations": merged_allocations,
        "records": merged_records,
    }
    atomic_write_json(output_path, bundle)
    return bundle


def verify_evidence_directory(
    evidence_dir: Path,
    *,
    manifest_path: Path | None = None,
) -> Dict[str, Any]:
    """Audit an evidence tree for schema conformance and zero secret/path leaks."""
    root = Path(evidence_dir)
    leak_violations: Dict[str, List[str]] = {}
    schema_violations: Dict[str, List[str]] = {}
    scanned_files = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".md", ".txt", ".csv"}:
            continue
        scanned_files += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        leaks = scan_for_forbidden_leaks(text)
        if leaks:
            leak_violations[path.relative_to(root).as_posix()] = leaks
        if path.suffix.lower() == ".json":
            try:
                obj = json.loads(text)
            except ValueError as exc:
                schema_violations[path.relative_to(root).as_posix()] = [f"invalid_json: {exc}"]
                continue
            if isinstance(obj, dict):
                schema = obj.get("schema")
                if schema == EXPERIMENT_RECORD_SCHEMA:
                    errs = validate_experiment_record(obj)
                    if errs:
                        schema_violations[path.relative_to(root).as_posix()] = errs
                elif schema == "gafime.heterogeneous-evidence-manifest.v1":
                    errs = validate_evidence_manifest(obj)
                    if errs:
                        schema_violations[path.relative_to(root).as_posix()] = errs

    if manifest_path is not None and Path(manifest_path).is_file():
        m_obj = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        m_errs = validate_evidence_manifest(m_obj)
        if m_errs:
            schema_violations[str(manifest_path)] = m_errs

    ok = not leak_violations and not schema_violations
    return {
        "status": "passed" if ok else "failed",
        "scanned_files": scanned_files,
        "leak_violations": leak_violations,
        "schema_violations": schema_violations,
    }


def run_offline_dry_run(
    *,
    repo_root: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    cpython_tag: str = DEFAULT_TARGET_CPYTHON_TAG,
    profiles: Sequence[str] = (
        "nvidia_t4",
        "nvidia_l4",
        "nvidia_a100_80gb",
        "nvidia_h100_sxm",
        "nvidia_rtx_pro_6000_blackwell_g4",
        "colab_cpu_core",
    ),
) -> Dict[str, Any]:
    """Run complete offline readiness check with zero benchmark execution and zero Colab allocation."""
    cfg = load_campaign_config(config_path)
    checkpoint_dir = Path(repo_root) / "docs" / "evidence" / "v1.0.0-pre-colab"
    pin_report = verify_pins_against_checkpoint(checkpoint_dir)
    layout = StagingLayout.from_root(Path(cfg["local_scratch_root"]))
    staging_steps = plan_staging_commands(
        layout, cpython_tag=cpython_tag, include_cuda=True, include_v047_legacy=True
    )
    drive_cmds = build_workstation_gdrive_stage_commands(drive_root_name=cfg["drive_root_relative"])

    profile_plans: Dict[str, Any] = {}
    for prof_key in profiles:
        inv = build_simulated_allocation_inventory(prof_key, cfg, cpython_tag=cpython_tag)
        plan = build_execution_plan(
            inventory=inv,
            layout=layout,
            config=cfg,
            shuffle_seed=int(cfg["statistical_policy"]["bootstrap_seed"]),
            repo_root=repo_root,
        )
        profile_plans[prof_key] = {
            "platform_class": plan["platform_class"],
            "has_gpu": plan["has_gpu"],
            "vram_gb": plan["vram_gb"],
            "cpython_tag": cpython_tag,
            "step_count": plan["step_count"],
            "skipped_count": plan["skipped_count"],
            "tracks_covered": sorted({s["track"] for s in plan["steps"]}),
            "blackwell_flagship_steps": [
                s["experiment_id"]
                for s in plan["steps"]
                if "blackwell_" in s["experiment_id"]
            ],
            "real_world_steps_count": sum(
                1 for s in plan["steps"] if s["track"] == "real_world_discovery_and_baselines"
            ),
            "generated_families_steps_count": sum(
                1 for s in plan["steps"] if s["track"] == "generated_families"
            ),
            "generated_families_heavy_steps": [
                s["experiment_id"]
                for s in plan["steps"]
                if s["track"] == "generated_families" and "_heavy_" in s["experiment_id"]
            ],
        }

    return {
        "status": "passed",
        "mode": "offline_dry_run_no_execution",
        "cpython_tag": cpython_tag,
        "checked_utc": utc_now_iso(),
        "checkpoint_pin_verification": pin_report,
        "staging_step_count": len(staging_steps),
        "drive_stage_command_count": len(drive_cmds),
        "simulated_profile_plans": profile_plans,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GAFIME heterogeneous benchmark & characterization orchestrator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dry = sub.add_parser("dry-run", help="Offline readiness check without running benchmarks.")
    p_dry.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    p_dry.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p_dry.add_argument("--cpython-tag", default=DEFAULT_TARGET_CPYTHON_TAG)

    p_plan = sub.add_parser("plan", help="Generate execution plan for current or simulated hardware.")
    p_plan.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p_plan.add_argument("--scratch-root", type=Path, default=Path("/content/gafime-scratch"))
    p_plan.add_argument("--simulate-profile", default=None)
    p_plan.add_argument("--cpython-tag", default=DEFAULT_TARGET_CPYTHON_TAG)
    p_plan.add_argument("--tracks", default=None, help="Comma-separated track filter.")
    p_plan.add_argument("--shuffle-seed", type=int, default=20261129)
    p_plan.add_argument("--output", type=Path, default=None)

    p_verify = sub.add_parser("verify-evidence", help="Audit evidence directory for schema & secret leaks.")
    p_verify.add_argument("--evidence-dir", type=Path, required=True)
    p_verify.add_argument("--manifest", type=Path, default=None)

    p_merge = sub.add_parser("merge-allocations", help="Merge multi-platform allocation bundles.")
    p_merge.add_argument("--inputs", nargs="+", type=Path, required=True)
    p_merge.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "dry-run":
        report = run_offline_dry_run(
            repo_root=args.repo_root,
            config_path=args.config,
            cpython_tag=args.cpython_tag,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "plan":
        cfg = load_campaign_config(args.config)
        inv = (
            build_simulated_allocation_inventory(
                args.simulate_profile, cfg, cpython_tag=args.cpython_tag
            )
            if args.simulate_profile
            else detect_allocation_inventory()
        )
        tracks = [t.strip() for t in args.tracks.split(",") if t.strip()] if args.tracks else None
        plan = build_execution_plan(
            inventory=inv,
            layout=StagingLayout.from_root(args.scratch_root),
            config=cfg,
            tracks=tracks,
            shuffle_seed=args.shuffle_seed,
        )
        if args.output:
            atomic_write_json(args.output, plan)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.command == "verify-evidence":
        report = verify_evidence_directory(args.evidence_dir, manifest_path=args.manifest)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "passed" else 1
    if args.command == "merge-allocations":
        report = merge_allocation_bundles(args.inputs, args.output)
        print(json.dumps({"status": "ok", "record_count": report["record_count"]}, indent=2))
        return 0 if report["validation_error_count"] == 0 else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
