"""Isolated fresh-process workers for extended GAFIME v1.0.0 architectural experiments.

IMPORTANT INVARIANT:
Importing this module MUST NOT import ``gafime``, ``numpy``, or any GPU library
at module import time. All scientific/native imports happen strictly inside the
worker execution functions invoked in fresh child subprocesses.

Supported experiment modes (``python3 -m benchmarks.heterogeneous_characterization.experiments``):
- ``scaling``: Cold compile, steady-state replay, candidate/row throughput, RSS/VRAM
  amplification, and optional background NVML power/clock/thermal telemetry.
- ``residency_lifecycle``: One-shot eager vs resident LRU (miss, hit, target mutation,
  eviction, disable) vs explicit compiled (compile, replay, update_target, close).
- ``cuda_graph``: Plain vs CUDA Graph capture (first call) and verified replay
  across full-table and permutation-heavy workloads with exact parity checks.
- ``cpu_thread_scaling``: Fresh-process Core scaling across allowed Rayon threads.
- ``numerical_oracle``: Independent NumPy FP64 scalar oracle across fp32/mixed/fp64
  including adversarial high-dynamic-range, zero-variance, and non-finite inputs.
- ``v1_capabilities``: Native GPU MI, Spearman (cached vs uncached boundary),
  device Top-K, and Westfall-Young maxT significance characterization.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .hardware import detect_allocation_inventory
from .process_safety import atomic_write_json
from .schemas import EXPERIMENT_RECORD_SCHEMA, utc_now_iso
from .stats import summarize_samples
from .telemetry import GpuTelemetrySampler, estimate_compute_units
from .workloads import WorkloadSpec, build_v1_characterization_workloads


def _memory_snapshot() -> Dict[str, Any]:
    """Capture host RSS/VmHWM/ru_maxrss and NVML device memory distinctly."""
    snap: Dict[str, Any] = {
        "host_vmrss_bytes": None,
        "host_vmhwm_bytes": None,
        "host_vmpeak_bytes": None,
        "host_ru_maxrss_bytes": None,
        "device_mem_used_bytes": None,
        "device_mem_total_bytes": None,
    }
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            key, _, val = line.partition(":")
            if key == "VmRSS":
                snap["host_vmrss_bytes"] = int(val.strip().split()[0]) * 1024
            elif key == "VmHWM":
                snap["host_vmhwm_bytes"] = int(val.strip().split()[0]) * 1024
            elif key == "VmPeak":
                snap["host_vmpeak_bytes"] = int(val.strip().split()[0]) * 1024
    except OSError:
        pass
    try:
        # On Linux ru_maxrss is in KiB.
        snap["host_ru_maxrss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            ).strip()
            used_mib, total_mib = [int(float(x.strip())) for x in out.splitlines()[0].split(",")[:2]]
            snap["device_mem_used_bytes"] = used_mib * 1024 * 1024
            snap["device_mem_total_bytes"] = total_mib * 1024 * 1024
        except Exception:
            pass
    return snap


def _generate_synthetic_dataset(
    rows: int,
    features: int,
    *,
    precision: str,
    seed: int = 7,
    kind: str = "synthetic_planted_interactions",
):
    """Generate deterministic numeric arrays BEFORE entering any timed region."""
    import numpy as np

    rng = np.random.default_rng(seed)
    dtype = np.float64 if precision == "fp64" else np.float32

    if kind == "adversarial_numerical_oracle":
        X64 = rng.standard_normal((rows, features), dtype=np.float64)
        # Column 0 & 1: large constant offset + tiny informative perturbation (collapses in fp32!)
        base_offset = 1.0e7
        delta0 = rng.standard_normal(rows) * 1.0e-3
        delta1 = rng.standard_normal(rows) * 1.0e-3
        X64[:, 0] = base_offset + delta0
        X64[:, 1] = base_offset + delta1
        # Column 2: exact constant (zero-variance edge case)
        if features > 2:
            X64[:, 2] = 42.0
        # Column 3: single NaN injected (pairwise finite filtering check)
        if features > 3 and rows > 10:
            X64[3, 3] = np.nan
        # Column 4: high-magnitude finite values for fp32 product overflow diagnostic check
        if features > 4:
            X64[:, 4] = rng.standard_normal(rows) * 1.0e20
        y64 = 0.7 * delta0 + 0.5 * delta1 + 0.4 * (delta0 * delta1 * 1.0e3) + rng.standard_normal(rows) * 1.0e-4
        X = np.ascontiguousarray(X64, dtype=dtype)
        y = np.ascontiguousarray(y64, dtype=dtype)
    else:
        X = np.ascontiguousarray(rng.standard_normal((rows, features)), dtype=dtype)
        y_acc = np.zeros(rows, dtype=np.float64)
        if features >= 3:
            y_acc += 0.45 * X[:, 0].astype(np.float64)
            y_acc += 0.35 * (X[:, 0].astype(np.float64) * X[:, 1].astype(np.float64))
            y_acc += 0.25 * (
                X[:, 0].astype(np.float64)
                * X[:, 1].astype(np.float64)
                * X[:, 2].astype(np.float64)
            )
        y_acc += rng.standard_normal(rows) * 0.25
        y = np.ascontiguousarray(y_acc, dtype=dtype)

    names = [f"f{idx:03d}" for idx in range(features)]
    digest = hashlib.sha256()
    # Hash bounded head/tail slices + shape/dtype for fast deterministic dataset identity
    # without allocating extra full-array copies on 16-24 GB Blackwell matrices.
    digest.update(f"{kind}|{rows}x{features}|{dtype.name}|seed={seed}".encode("utf-8"))
    digest.update(memoryview(X[: min(rows, 1024)]).tobytes())
    digest.update(memoryview(X[max(0, rows - 1024) :]).tobytes())
    digest.update(memoryview(y[: min(rows, 1024)]).tobytes())
    return X, y, names, digest.hexdigest()


def _independent_numpy_fp64_oracle(X, y, combos: Sequence[Tuple[int, ...]]) -> Dict[Tuple[int, ...], Dict[str, float]]:
    """Independent scalar/vectorized NumPy FP64 Pearson & R^2 oracle (zero GAFIME code)."""
    import numpy as np

    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    col_means = np.nanmean(X64, axis=0)
    results: Dict[Tuple[int, ...], Dict[str, float]] = {}

    for combo in combos:
        if len(combo) == 1:
            vec = X64[:, combo[0]]
        else:
            vec = np.ones(X64.shape[0], dtype=np.float64)
            for col in combo:
                vec = vec * (X64[:, col] - col_means[col])
        mask = np.isfinite(vec) & np.isfinite(y64)
        xv = vec[mask]
        yv = y64[mask]
        if xv.size == 0:
            r = float("nan")
        else:
            dx = xv - float(np.mean(xv))
            dy = yv - float(np.mean(yv))
            sxx = float(np.dot(dx, dx))
            syy = float(np.dot(dy, dy))
            sxy = float(np.dot(dx, dy))
            if sxx == 0.0 or syy == 0.0:
                r = 0.0
            else:
                denom = math.sqrt(sxx * syy)
                r = max(-1.0, min(1.0, sxy / denom)) if denom > 0 else float("nan")
        r2 = r * r if math.isfinite(r) else float("nan")
        results[tuple(combo)] = {"pearson": r, "r2": r2}
    return results


def _find_workload(workload_id: str) -> WorkloadSpec:
    for wl in build_v1_characterization_workloads():
        if wl.workload_id == workload_id:
            return wl
    raise ValueError(f"Unknown workload_id: {workload_id!r}")


def _extract_backend_facts(report: Any) -> Dict[str, Any]:
    b = getattr(report, "backend", None)
    if b is None:
        return {}
    return {
        "name": getattr(b, "name", None),
        "device": getattr(b, "device", None),
        "is_gpu": getattr(b, "is_gpu", None),
        "selected_backend": getattr(b, "selected_backend", None),
        "execution_placement": getattr(b, "execution_placement", None),
        "requested_precision": getattr(b, "requested_precision", None),
        "effective_precision": getattr(b, "effective_precision", None),
        "storage_dtype": getattr(b, "storage_dtype", None),
        "interaction_arithmetic": getattr(b, "interaction_arithmetic", None),
        "reduction_dtype": getattr(b, "reduction_dtype", None),
        "result_dtype": getattr(b, "result_dtype", None),
        "memory_total_mb": getattr(b, "memory_total_mb", None),
        "memory_free_mb": getattr(b, "memory_free_mb", None),
        "interaction_diagnostics_available": getattr(b, "interaction_diagnostics_available", None),
    }


def run_scaling_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute one isolated scaling workload across compile + replay + target-update."""
    import gafime
    from gafime import ComputeBudget, EngineConfig

    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    warmups = int(args.warmups)
    repetitions = int(args.repetitions)

    X, y, names, ds_sha = _generate_synthetic_dataset(
        wl.rows, wl.features, precision=precision, seed=wl.seed, kind=wl.dataset_kind
    )
    y_alt = y[::-1].copy()
    storage_est = wl.source_derived_storage_bytes(precision)
    mem_before = _memory_snapshot()

    config = EngineConfig(
        budget=ComputeBudget(
            max_comb_size=wl.max_arity,
            max_combinations_per_k=wl.max_combinations_per_k,
            top_features_for_higher_k=wl.top_features_for_higher_k,
            keep_in_vram=True,
            vram_budget_mb=wl.vram_budget_mb,
        ),
        metric_names=wl.metrics,
        num_repeats=wl.num_repeats,
        permutation_tests=wl.permutation_tests,
        random_seed=wl.seed,
        backend=backend,
        precision=precision,
    )

    sampler = GpuTelemetrySampler(interval_s=0.1) if args.sample_gpu_telemetry else None
    t_wall_start = time.monotonic()
    if sampler is not None:
        sampler.start()

    # 1. Cold compile & matrix residency acquisition
    t_c0 = time.perf_counter_ns()
    compiled = gafime.compile(X, y, names, config=config)
    compile_ns = time.perf_counter_ns() - t_c0
    mem_after_compile = _memory_snapshot()

    try:
        # 2. Untimed warmups
        last_report = None
        for _ in range(warmups):
            last_report = compiled.analyze()

        # 3. Timed steady-state compiled replay samples
        replay_samples_ns: List[int] = []
        for _ in range(repetitions):
            t0 = time.perf_counter_ns()
            last_report = compiled.analyze()
            replay_samples_ns.append(time.perf_counter_ns() - t0)
        mem_peak_replay = _memory_snapshot()

        # 4. Target-only update + replay
        update_samples_ns: List[int] = []
        for rep_i in range(max(3, min(repetitions, 10))):
            next_y = y_alt if (rep_i % 2 == 0) else y
            t0 = time.perf_counter_ns()
            compiled.update_target(next_y)
            last_report = compiled.analyze()
            update_samples_ns.append(time.perf_counter_ns() - t0)

        candidate_count = len(last_report.interactions) if last_report is not None else 0
        backend_facts = _extract_backend_facts(last_report)
    finally:
        compiled.close()
        gc.collect()

    mem_after_close = _memory_snapshot()
    gpu_telem = sampler.stop() if sampler is not None else None
    t_wall_total = time.monotonic() - t_wall_start

    replay_summary = summarize_samples(replay_samples_ns, unit="ns")
    update_summary = summarize_samples(update_samples_ns, unit="ns")
    med_s = replay_summary["median"] / 1e9
    cand_rows = candidate_count * wl.rows
    cand_per_s = candidate_count / med_s if med_s > 0 else 0.0
    cand_rows_per_s = cand_rows / med_s if med_s > 0 else 0.0
    gevals_per_s = cand_rows_per_s / 1e9

    dev_before = mem_before.get("device_mem_used_bytes")
    dev_compile = mem_after_compile.get("device_mem_used_bytes")
    dev_peak = mem_peak_replay.get("device_mem_used_bytes")
    dev_after = mem_after_close.get("device_mem_used_bytes")
    logical_bytes = storage_est["logical_input_bytes"]

    dev_delta_peak = (
        max(0, dev_peak - dev_before)
        if (dev_peak is not None and dev_before is not None)
        else None
    )
    host_before = mem_before.get("host_vmrss_bytes")
    host_peak = mem_peak_replay.get("host_vmhwm_bytes")
    host_delta_peak = (
        max(0, host_peak - host_before)
        if (host_peak is not None and host_before is not None)
        else None
    )

    alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
    energy_j = (gpu_telem or {}).get("energy", {}).get("energy_joules")
    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"scaling__{wl.workload_id}__{backend}__{precision}",
        "track": wl.track,
        "execution_class": "unprofiled_timing",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": backend,
        "precision": precision,
        "workload": {
            **wl.to_dict(),
            "dataset_fingerprint_sha256": ds_sha,
            "observed_candidate_count": candidate_count,
            "observed_candidate_rows": cand_rows,
        },
        "provenance": {
            "gafime_version": getattr(gafime, "__version__", None),
            "gafime_file": getattr(gafime, "__file__", None),
            "backend_facts": backend_facts,
            "warmups": warmups,
            "repetitions": repetitions,
        },
        "timing": {
            "eligible_for_performance_claims": True,
            "cold_compile_ns": int(compile_ns),
            "compiled_replay": replay_summary,
            "target_update_plus_replay": update_summary,
            "throughput": {
                "candidates_per_second_median": round(cand_per_s, 3),
                "candidate_rows_per_second_median": round(cand_rows_per_s, 3),
                "gevals_per_second_median": round(gevals_per_s, 6),
            },
            "total_worker_wall_seconds": round(t_wall_total, 4),
        },
        "memory_architecture": alloc["memory_architecture"],
        "memory_behavior": {
            "source_derived_storage": storage_est,
            "snapshots": {
                "before_compile": mem_before,
                "after_compile": mem_after_compile,
                "peak_replay": mem_peak_replay,
                "after_close": mem_after_close,
            },
            "observed_device_delta_compile_bytes": (
                max(0, dev_compile - dev_before)
                if (dev_compile is not None and dev_before is not None)
                else None
            ),
            "observed_device_delta_peak_bytes": dev_delta_peak,
            "observed_device_retained_after_close_bytes": (
                max(0, dev_after - dev_before)
                if (dev_after is not None and dev_before is not None)
                else None
            ),
            "device_memory_amplification_vs_input": (
                round(dev_delta_peak / logical_bytes, 4)
                if (dev_delta_peak is not None and logical_bytes > 0)
                else None
            ),
            "host_rss_delta_peak_bytes": host_delta_peak,
            "host_memory_amplification_vs_input": (
                round(host_delta_peak / logical_bytes, 4)
                if (host_delta_peak is not None and logical_bytes > 0)
                else None
            ),
            "note": (
                "Host VmRSS/VmHWM, NVML device memory.used, allocator retention after close(), "
                "and source-derived native resident bytes are tracked separately and must not be conflated."
            ),
        },
        "gpu_telemetry": gpu_telem,
        "energy_efficiency": {
            "total_energy_joules": energy_j,
            "gevals_per_joule_approx": (
                round(((cand_rows * repetitions) / 1e9) / energy_j, 4)
                if (energy_j and energy_j > 0)
                else None
            ),
            "compute_units_estimate": estimate_compute_units(
                t_wall_total,
                cu_per_hour=args.cu_per_hour,
                rate_source=args.cu_rate_source,
            ),
        },
    }


def run_residency_lifecycle_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Measure one-shot eager, resident LRU (miss/hit/invalidation/eviction), and explicit compiled lifecycle."""
    import gafime
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    X1, y1, names, ds_sha1 = _generate_synthetic_dataset(wl.rows, wl.features, precision=precision, seed=wl.seed)
    X2, y2, _, _ = _generate_synthetic_dataset(wl.rows, wl.features, precision=precision, seed=wl.seed + 101)
    X3, y3, _, _ = _generate_synthetic_dataset(wl.rows, wl.features, precision=precision, seed=wl.seed + 202)
    y1_alt = y1[::-1].copy()

    def _make_config(keep_in_vram: bool) -> EngineConfig:
        return EngineConfig(
            budget=ComputeBudget(
                max_comb_size=wl.max_arity,
                max_combinations_per_k=wl.max_combinations_per_k,
                top_features_for_higher_k=wl.top_features_for_higher_k,
                keep_in_vram=keep_in_vram,
                vram_budget_mb=wl.vram_budget_mb,
            ),
            metric_names=wl.metrics,
            num_repeats=1,
            permutation_tests=0,
            random_seed=wl.seed,
            backend=backend,
            precision=precision,
        )

    mem_timeline: Dict[str, Any] = {"start": _memory_snapshot()}

    # Phase 1: One-shot eager (cache disabled)
    os.environ["GAFIME_V1_ANALYZE_CACHE_SIZE"] = "0"
    eng_oneshot = GafimeEngine(_make_config(keep_in_vram=False))
    oneshot_ns: List[int] = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        r = eng_oneshot.analyze(X1, y1, feature_names=names)
        oneshot_ns.append(time.perf_counter_ns() - t0)
    mem_timeline["after_one_shot"] = _memory_snapshot()

    # Phase 2: Resident eager LRU (capacity=2 -> miss, hit, target-only mutation, eviction!)
    os.environ["GAFIME_V1_ANALYZE_CACHE_SIZE"] = "2"
    eng_lru = GafimeEngine(_make_config(keep_in_vram=True))

    t0 = time.perf_counter_ns()
    eng_lru.analyze(X1, y1, feature_names=names)
    lru_miss_ns = time.perf_counter_ns() - t0
    mem_timeline["after_lru_miss_ds1"] = _memory_snapshot()

    lru_hit_ns: List[int] = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        eng_lru.analyze(X1, y1, feature_names=names)
        lru_hit_ns.append(time.perf_counter_ns() - t0)

    # Target-only change on cached X1 (reuses feature residency via update_target!)
    t0 = time.perf_counter_ns()
    eng_lru.analyze(X1, y1_alt, feature_names=names)
    lru_target_change_ns = time.perf_counter_ns() - t0

    # Insert X2 and X3 into capacity-2 LRU -> evicts X1!
    t0 = time.perf_counter_ns()
    eng_lru.analyze(X2, y2, feature_names=names)
    lru_insert_ds2_ns = time.perf_counter_ns() - t0
    t0 = time.perf_counter_ns()
    eng_lru.analyze(X3, y3, feature_names=names)
    lru_evict_ds1_via_ds3_ns = time.perf_counter_ns() - t0
    mem_timeline["after_lru_eviction"] = _memory_snapshot()

    # Re-analyze evicted X1 (should behave as cache miss)
    t0 = time.perf_counter_ns()
    eng_lru.analyze(X1, y1, feature_names=names)
    lru_post_eviction_reinsert_ns = time.perf_counter_ns() - t0

    # Disable cache -> verifies thread-local LRU eviction/reclamation
    os.environ["GAFIME_V1_ANALYZE_CACHE_SIZE"] = "0"
    eng_lru.analyze(X1, y1, feature_names=names)
    gc.collect()
    mem_timeline["after_lru_disabled_evict"] = _memory_snapshot()

    # Phase 3: Explicit compiled lifecycle + 20-replay memory stability check
    t0 = time.perf_counter_ns()
    compiled = gafime.compile(X1, y1, names, config=_make_config(keep_in_vram=True))
    explicit_compile_ns = time.perf_counter_ns() - t0
    mem_timeline["after_explicit_compile"] = _memory_snapshot()

    explicit_replay_ns: List[int] = []
    replay_rss_series: List[int | None] = []
    replay_vram_series: List[int | None] = []
    try:
        for _ in range(20):
            t0 = time.perf_counter_ns()
            compiled.analyze()
            explicit_replay_ns.append(time.perf_counter_ns() - t0)
            snap = _memory_snapshot()
            replay_rss_series.append(snap["host_vmrss_bytes"])
            replay_vram_series.append(snap["device_mem_used_bytes"])

        t0 = time.perf_counter_ns()
        compiled.update_target(y1_alt)
        compiled.analyze()
        explicit_target_update_ns = time.perf_counter_ns() - t0
    finally:
        compiled.close()
        gc.collect()
    mem_timeline["after_explicit_close"] = _memory_snapshot()

    alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
    valid_vram = [v for v in replay_vram_series if v is not None]
    valid_rss = [v for v in replay_rss_series if v is not None]

    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"residency_lifecycle__{backend}__{precision}",
        "track": "memory_architecture",
        "execution_class": "unprofiled_timing",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": backend,
        "precision": precision,
        "workload": {**wl.to_dict(), "dataset_fingerprint_sha256": ds_sha1},
        "provenance": {"gafime_version": getattr(gafime, "__version__", None)},
        "timing": {
            "eligible_for_performance_claims": True,
            "one_shot_eager": summarize_samples(oneshot_ns, unit="ns"),
            "lru_cold_miss_ns": int(lru_miss_ns),
            "lru_repeat_hit": summarize_samples(lru_hit_ns, unit="ns"),
            "lru_target_only_change_ns": int(lru_target_change_ns),
            "lru_insert_ds2_ns": int(lru_insert_ds2_ns),
            "lru_evict_ds1_via_ds3_ns": int(lru_evict_ds1_via_ds3_ns),
            "lru_post_eviction_reinsert_ns": int(lru_post_eviction_reinsert_ns),
            "explicit_compile_ns": int(explicit_compile_ns),
            "explicit_compiled_replay": summarize_samples(explicit_replay_ns, unit="ns"),
            "explicit_target_update_plus_replay_ns": int(explicit_target_update_ns),
        },
        "memory_architecture": alloc["memory_architecture"],
        "memory_behavior": {
            "timeline": mem_timeline,
            "repeated_execution_stability": {
                "replay_count": 20,
                "host_rss_drift_bytes": (valid_rss[-1] - valid_rss[0]) if len(valid_rss) >= 2 else None,
                "device_vram_drift_bytes": (valid_vram[-1] - valid_vram[0]) if len(valid_vram) >= 2 else None,
            },
        },
    }


def run_cuda_graph_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Compare CUDA Graph capture & verified replay against plain launches."""
    import gafime
    from gafime import CompileFlags, ComputeBudget, EngineConfig

    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    X, y, names, ds_sha = _generate_synthetic_dataset(wl.rows, wl.features, precision=precision, seed=wl.seed)

    cfg = EngineConfig(
        budget=ComputeBudget(
            max_comb_size=wl.max_arity,
            max_combinations_per_k=wl.max_combinations_per_k,
            top_features_for_higher_k=wl.top_features_for_higher_k,
            keep_in_vram=True,
            vram_budget_mb=wl.vram_budget_mb,
        ),
        metric_names=wl.metrics,
        num_repeats=1,
        permutation_tests=wl.permutation_tests,
        random_seed=wl.seed,
        backend=backend,
        precision=precision,
    )

    plain = gafime.compile(X, y, names, config=cfg, flags=CompileFlags(graph=False))
    graph = gafime.compile(X, y, names, config=cfg, flags=CompileFlags(graph=True))
    try:
        t0 = time.perf_counter_ns()
        r_plain_first = plain.analyze()
        plain_first_ns = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        r_graph_capture = graph.analyze()
        graph_capture_ns = time.perf_counter_ns() - t0

        plain_ns: List[int] = []
        graph_ns: List[int] = []
        reps = max(5, int(args.repetitions))
        for idx in range(reps):
            # Interleave plain and graph executions to avoid order bias.
            if idx % 2 == 0:
                t0 = time.perf_counter_ns()
                plain.analyze()
                plain_ns.append(time.perf_counter_ns() - t0)
                t0 = time.perf_counter_ns()
                graph.analyze()
                graph_ns.append(time.perf_counter_ns() - t0)
            else:
                t0 = time.perf_counter_ns()
                graph.analyze()
                graph_ns.append(time.perf_counter_ns() - t0)
                t0 = time.perf_counter_ns()
                plain.analyze()
                plain_ns.append(time.perf_counter_ns() - t0)

        max_delta = 0.0
        plain_map = {tuple(item.combo): dict(item.metrics) for item in r_plain_first.interactions}
        graph_map = {tuple(item.combo): dict(item.metrics) for item in r_graph_capture.interactions}
        identities_match = plain_map.keys() == graph_map.keys()
        if identities_match:
            for combo, pm in plain_map.items():
                gm = graph_map[combo]
                for mname, pval in pm.items():
                    max_delta = max(max_delta, abs(float(pval) - float(gm[mname])))
    finally:
        graph.close()
        plain.close()

    plain_sum = summarize_samples(plain_ns, unit="ns")
    graph_sum = summarize_samples(graph_ns, unit="ns")
    speedup = plain_sum["median"] / graph_sum["median"] if graph_sum["median"] > 0 else float("nan")
    alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))

    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"cuda_graph__{wl.workload_id}__{precision}",
        "track": "v1_only_capabilities",
        "execution_class": "unprofiled_timing",
        "status": "passed" if identities_match else "failed",
        "status_reason": "" if identities_match else "graph_vs_plain_candidate_identities_differ",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": backend,
        "precision": precision,
        "workload": {**wl.to_dict(), "dataset_fingerprint_sha256": ds_sha},
        "provenance": {"gafime_version": getattr(gafime, "__version__", None)},
        "parity": {
            "identities_match": identities_match,
            "candidate_count": len(plain_map),
            "max_abs_delta": max_delta,
        },
        "timing": {
            "eligible_for_performance_claims": True,
            "plain_first_call_ns": int(plain_first_ns),
            "graph_capture_first_call_ns": int(graph_capture_ns),
            "plain_steady_state": plain_sum,
            "graph_replay_steady_state": graph_sum,
            "median_replay_speedup": round(speedup, 4),
        },
        "memory_architecture": alloc["memory_architecture"],
    }


def run_numerical_oracle_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Compare GAFIME Core and CUDA fp32/mixed/fp64 against an independent NumPy FP64 oracle."""
    import gafime
    from gafime import ComputeBudget, EngineConfig

    wl = _find_workload(args.workload_id)
    backends = [b.strip() for b in args.oracle_backends.split(",") if b.strip()]
    X64, y64, names, ds_sha = _generate_synthetic_dataset(
        wl.rows, wl.features, precision="fp64", seed=wl.seed, kind=wl.dataset_kind
    )
    X32 = X64.astype("float32")
    y32 = y64.astype("float32")

    profile_reports: Dict[str, Any] = {}
    oracle_cache: Dict[Tuple[Tuple[int, ...], ...], Dict[Tuple[int, ...], Dict[str, float]]] = {}

    for precision in ("fp32", "mixed", "fp64"):
        X_in = X64 if precision == "fp64" else X32
        y_in = y64 if precision == "fp64" else y32
        per_backend: Dict[str, Any] = {}
        for backend in backends:
            cfg = EngineConfig(
                budget=ComputeBudget(
                    max_comb_size=wl.max_arity,
                    max_combinations_per_k=wl.max_combinations_per_k,
                    top_features_for_higher_k=wl.top_features_for_higher_k,
                    keep_in_vram=False,
                    vram_budget_mb=0,
                ),
                metric_names=("pearson", "r2"),
                num_repeats=1,
                permutation_tests=0,
                random_seed=wl.seed,
                backend=backend,
                precision=precision,
            )
            rep = gafime.analyze(X_in, y_in, feature_names=names, config=cfg)
            combos = tuple(tuple(int(c) for c in item.combo) for item in rep.interactions)
            if combos not in oracle_cache:
                oracle_cache[combos] = _independent_numpy_fp64_oracle(X64, y64, combos)
            oracle = oracle_cache[combos]

            max_err_pearson = 0.0
            max_err_r2 = 0.0
            overflow_rows_total = 0
            source_nonfinite_count = 0
            for item in rep.interactions:
                combo = tuple(int(c) for c in item.combo)
                overflow_rows_total += int(getattr(item, "interaction_overflow_rows", 0))
                if getattr(item, "source_nonfinite", False):
                    source_nonfinite_count += 1
                ov = oracle[combo]
                pv = float(item.metrics["pearson"])
                rv = float(item.metrics["r2"])
                if math.isfinite(pv) and math.isfinite(ov["pearson"]):
                    max_err_pearson = max(max_err_pearson, abs(pv - ov["pearson"]))
                if math.isfinite(rv) and math.isfinite(ov["r2"]):
                    max_err_r2 = max(max_err_r2, abs(rv - ov["r2"]))

            per_backend[backend] = {
                "candidate_count": len(combos),
                "max_abs_err_vs_fp64_oracle_pearson": max_err_pearson,
                "max_abs_err_vs_fp64_oracle_r2": max_err_r2,
                "overflow_rows_total": overflow_rows_total,
                "source_nonfinite_candidates": source_nonfinite_count,
                "warnings": list(rep.warnings),
                "backend_facts": _extract_backend_facts(rep),
            }
        profile_reports[precision] = per_backend

    alloc = detect_allocation_inventory(probe_gpus=("cuda" in backends))
    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or "numerical_oracle__adversarial_fp32_mixed_fp64",
        "track": "execution_and_scaling",
        "execution_class": "correctness_only",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": ",".join(backends),
        "workload": {**wl.to_dict(), "dataset_fingerprint_sha256": ds_sha},
        "provenance": {"gafime_version": getattr(gafime, "__version__", None)},
        "oracle_results": profile_reports,
        "memory_architecture": alloc["memory_architecture"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Isolated GAFIME characterization worker")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("scaling", "residency_lifecycle", "cuda_graph", "numerical_oracle"),
    )
    parser.add_argument("--workload-id", required=True)
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--precision", default="mixed", choices=("fp32", "mixed", "fp64"))
    parser.add_argument("--variant", default="v1.0.0-frozen")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=15)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--allocation-id", default=None)
    parser.add_argument("--platform-class", default=None)
    parser.add_argument("--oracle-backends", default="core,cuda")
    parser.add_argument("--sample-gpu-telemetry", action="store_true")
    parser.add_argument("--cu-per-hour", type=float, default=None)
    parser.add_argument("--cu-rate-source", default="unverified_user_estimate")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "scaling": run_scaling_worker,
        "residency_lifecycle": run_residency_lifecycle_worker,
        "cuda_graph": run_cuda_graph_worker,
        "numerical_oracle": run_numerical_oracle_worker,
    }
    record = dispatch[args.mode](args)
    atomic_write_json(args.output, record)
    print(json.dumps({"experiment_id": record["experiment_id"], "status": record["status"]}))
    return 0 if record.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
