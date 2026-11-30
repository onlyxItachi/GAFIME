"""Isolated fresh-process workers for extended GAFIME v1.0.0 architectural experiments.

IMPORTANT INVARIANT:
Importing this module MUST NOT import ``gafime``, ``numpy``, or any GPU library
at module import time. All scientific/native imports happen strictly inside the
worker execution functions invoked in fresh child subprocesses.

Supported experiment modes (``python3 -m tests.heterogeneous_characterization.experiments``):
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
- ``sklearn_baseline``: Fresh-process real-world tabular speed and peak-RSS
  comparison between manual ``scikit-learn`` (``PolynomialFeatures`` +
  ``r_regression``), ``GafimeEngine`` (Core/CUDA, one-shot/compiled), and
  ``GafimeSelector``.
- ``real_world_discovery_cv``: Leakage-safe 5-fold cross-validation on real
  ``scikit-learn`` and OpenML tabular datasets comparing raw baseline vs
  fold-local manual ``sklearn`` vs fold-local GAFIME interaction discovery.
- ``decision_path``: Native GAFIME v1.0.0 ``decision_path`` (GBDT-style
  conjunction discovery + GPU scoring) with leakage-safe holdout comparison
  against ``HistGradientBoostingRegressor`` and ``Ridge``.
- ``time_series``: Native GAFIME v1.0.0 ``time_series`` temporal expansion
  (Lag/Delta/Velocity/Acceleration/Rolling) + GPU scoring vs vectorized NumPy
  CPU baseline.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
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
    elif kind == "synthetic_regime_conjunctions":
        X = np.ascontiguousarray(rng.standard_normal((rows, features), dtype=dtype), dtype=dtype)
        y_acc = np.zeros(rows, dtype=np.float64)
        if features >= 7:
            x0 = X[:, 0].astype(np.float64)
            x1 = X[:, 1].astype(np.float64)
            x2 = X[:, 2].astype(np.float64)
            x3 = X[:, 3].astype(np.float64)
            x4 = X[:, 4].astype(np.float64)
            x5 = X[:, 5].astype(np.float64)
            x6 = X[:, 6].astype(np.float64)
            r1 = ((x0 > 0.30) & (x1 <= -0.20)).astype(np.float64)
            r2 = ((x2 > 0.40) & (x3 > 0.30) & (x4 <= 0.10)).astype(np.float64)
            r3 = ((x5 <= -0.40) & (x6 > 0.25)).astype(np.float64)
            y_acc += 3.5 * r1 - 4.0 * r2 + 2.5 * r3 + 0.25 * x0
        y_acc += rng.standard_normal(rows) * 0.35
        y = np.ascontiguousarray(y_acc, dtype=dtype)
    elif kind == "synthetic_multivariate_timeseries":
        eps = rng.standard_normal((rows, features), dtype=np.float64)
        X64 = np.empty((rows, features), dtype=np.float64)
        # Stationary AR(1) processes with periodic modulation on leading channels
        t_grid = np.arange(rows, dtype=np.float64)
        X64[0] = eps[0]
        # Vectorized exponential smoothing / AR(1) via bounded impulse convolution for speed on 2M rows
        k_len = 16
        weights = np.power(0.75, np.arange(k_len, dtype=np.float64))
        for col in range(min(features, 8)):
            conv = np.convolve(eps[:, col], weights, mode="full")[:rows]
            if col < 4:
                conv += 0.6 * np.sin(2.0 * math.pi * t_grid / (32.0 * (col + 1)))
            X64[:, col] = conv
        if features > 8:
            X64[:, 8:] = eps[:, 8:]
        y_acc = np.zeros(rows, dtype=np.float64)
        if features >= 4:
            # Planted lag-4, delta/velocity-8, and rolling-16 mean/energy signals
            lag4 = np.zeros(rows, dtype=np.float64)
            lag4[4:] = X64[:-4, 0]
            delta8 = np.zeros(rows, dtype=np.float64)
            delta8[8:] = X64[8:, 1] - X64[:-8, 1]
            csum = np.cumsum(np.insert(X64[:, 2], 0, 0.0))
            roll16 = np.zeros(rows, dtype=np.float64)
            if rows >= 16:
                roll16[15:] = (csum[16:] - csum[:-16]) / 16.0
            y_acc += 1.2 * lag4 + 0.9 * delta8 + 1.1 * roll16 + 0.4 * (lag4 * X64[:, 3])
        y_acc += rng.standard_normal(rows) * 0.30
        X = np.ascontiguousarray(X64, dtype=dtype)
        y = np.ascontiguousarray(y_acc, dtype=dtype)
    else:
        X = np.ascontiguousarray(rng.standard_normal((rows, features), dtype=dtype), dtype=dtype)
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
    digest.update(f"{kind}|{rows}x{features}|{X.dtype.name}|seed={seed}".encode("utf-8"))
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


def _gpu_free_bytes() -> int | None:
    """Query live free GPU device memory in bytes via ``nvidia-smi`` if available."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
        free_mib = int(float(out.splitlines()[0].strip()))
        return free_mib * 1024 * 1024
    except Exception:
        return None


def preflight_memory_check(
    wl: WorkloadSpec,
    *,
    precision: str,
    backend: str,
    host_multiplier: float = 4.25,
    vram_multiplier: float = 1.25,
    headroom_bytes: int = 512 * 1024 * 1024,
    available_host_bytes: int | None = None,
    available_vram_bytes: int | None = None,
) -> Dict[str, Any]:
    """Verify live available host RAM and free GPU VRAM before allocating large matrices.

    Explicitly accounts for transient allocation/staging overhead (input array,
    columnar staging/transpose buffers, target copies, CUDA context, and native
    resident storage) so multi-GB Blackwell workloads never OOM-kill a Colab VM.
    """
    storage_est = wl.source_derived_storage_bytes(precision)
    logical_bytes = int(storage_est["logical_input_bytes"])
    native_bytes = int(storage_est["estimated_native_resident_bytes"])
    required_host = int(logical_bytes * host_multiplier) + int(headroom_bytes)
    required_vram = (
        int(native_bytes * vram_multiplier) + int(headroom_bytes)
        if backend == "cuda"
        else 0
    )

    avail_host = _mem_available_bytes() if available_host_bytes is None else int(available_host_bytes)
    avail_vram = (
        (_gpu_free_bytes() if available_vram_bytes is None else int(available_vram_bytes))
        if backend == "cuda"
        else None
    )

    reasons: List[str] = []
    if avail_host is not None and avail_host < required_host:
        reasons.append(
            f"available_host_ram={avail_host / (1024**3):.2f}GiB < "
            f"required_with_transient_staging={required_host / (1024**3):.2f}GiB "
            f"(logical_input={logical_bytes / (1024**3):.2f}GiB x {host_multiplier} + headroom)"
        )
    if backend == "cuda" and avail_vram is not None and avail_vram < required_vram:
        reasons.append(
            f"available_gpu_vram={avail_vram / (1024**3):.2f}GiB < "
            f"required_with_transient_vram={required_vram / (1024**3):.2f}GiB "
            f"(native_resident={native_bytes / (1024**3):.2f}GiB x {vram_multiplier} + headroom)"
        )

    return {
        "ok": len(reasons) == 0,
        "reason": "preflight_memory_guard_exceeded: " + "; ".join(reasons) if reasons else "",
        "precision": precision,
        "backend": backend,
        "logical_input_bytes": logical_bytes,
        "estimated_native_resident_bytes": native_bytes,
        "host_multiplier": host_multiplier,
        "vram_multiplier": vram_multiplier,
        "headroom_bytes": headroom_bytes,
        "required_host_bytes": required_host,
        "available_host_bytes": avail_host,
        "required_vram_bytes": required_vram,
        "available_vram_bytes": avail_vram,
    }


def run_scaling_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute one isolated scaling workload across compile + replay + target-update."""
    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    warmups = int(args.warmups)
    repetitions = int(args.repetitions)

    # Pre-flight live available RAM/VRAM + transient staging headroom check BEFORE allocating X.
    pf = preflight_memory_check(wl, precision=precision, backend=backend)
    if not pf["ok"]:
        alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
        return {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"scaling__{wl.workload_id}__{backend}__{precision}",
            "track": wl.track,
            "execution_class": "unprofiled_timing",
            "status": "skipped",
            "status_reason": pf["reason"],
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": args.variant,
            "backend": backend,
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"preflight_guard": "triggered_before_allocation"},
            "preflight_memory_check": pf,
            "memory_architecture": alloc["memory_architecture"],
        }

    import gafime
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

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
        update_cap = 5 if (wl.rows * wl.features) >= 250_000_000 else 10
        for rep_i in range(max(3, min(repetitions, update_cap))):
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
        "preflight_memory_check": pf,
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
    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    pf = preflight_memory_check(
        wl, precision=precision, backend=backend, host_multiplier=5.25, vram_multiplier=2.25
    )
    if not pf["ok"]:
        alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
        return {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"residency_lifecycle__{backend}__{precision}",
            "track": "memory_architecture",
            "execution_class": "unprofiled_timing",
            "status": "skipped",
            "status_reason": pf["reason"],
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": args.variant,
            "backend": backend,
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"preflight_guard": "triggered_before_allocation"},
            "preflight_memory_check": pf,
            "memory_architecture": alloc["memory_architecture"],
        }

    import gafime
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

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
        "preflight_memory_check": pf,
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
    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    pf = preflight_memory_check(
        wl, precision=precision, backend=backend, host_multiplier=4.25, vram_multiplier=2.25
    )
    if not pf["ok"]:
        alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
        return {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"cuda_graph__{wl.workload_id}__{precision}",
            "track": "v1_only_capabilities",
            "execution_class": "unprofiled_timing",
            "status": "skipped",
            "status_reason": pf["reason"],
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": args.variant,
            "backend": backend,
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"preflight_guard": "triggered_before_allocation"},
            "preflight_memory_check": pf,
            "memory_architecture": alloc["memory_architecture"],
        }

    import gafime
    from gafime import CompileFlags, ComputeBudget, EngineConfig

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
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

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
            rep = GafimeEngine(cfg).analyze(X_in, y_in, feature_names=names)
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


class DatasetUnavailableError(RuntimeError):
    """Raised when an external real-world dataset cannot be fetched or loaded."""


def _mem_available_bytes() -> int | None:
    """Return Linux ``MemAvailable`` in bytes if readable."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _dataset_fingerprint(X, y, tag: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"{tag}|{X.shape}|{X.dtype.name}|{y.dtype.name}".encode("utf-8"))
    rows = X.shape[0]
    digest.update(memoryview(X[: min(rows, 1024)]).tobytes())
    digest.update(memoryview(X[max(0, rows - 1024) :]).tobytes())
    digest.update(memoryview(y[: min(rows, 1024)]).tobytes())
    return digest.hexdigest()


def _load_real_world_dataset(
    wl: WorkloadSpec,
    *,
    cache_dir: Path | None = None,
) -> Tuple[Any, Any, List[str], Dict[str, Any]]:
    """Load and cache a real tabular dataset (sklearn or OpenML) before timed regions."""
    import numpy as np

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path = cache_dir / f"{wl.workload_id}.npz"
        meta_path = cache_dir / f"{wl.workload_id}.meta.json"
        if npz_path.is_file() and meta_path.is_file():
            loaded = np.load(npz_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            X = np.ascontiguousarray(loaded["X"], dtype=np.float64)
            y = np.ascontiguousarray(loaded["y"], dtype=np.float64)
            return X, y, list(meta["feature_names"]), meta

    try:
        from sklearn import datasets as sk_datasets
    except Exception as exc:
        raise DatasetUnavailableError(f"scikit-learn unavailable: {exc}") from exc

    data_home = str(cache_dir / "sklearn_home") if cache_dir is not None else None
    try:
        if wl.dataset_kind == "real_sklearn_california_housing":
            bunch = sk_datasets.fetch_california_housing(data_home=data_home)
            X = np.asarray(bunch.data, dtype=np.float64)
            y = np.asarray(bunch.target, dtype=np.float64)
            feature_names = [str(n) for n in bunch.feature_names]
            source_detail = "sklearn.datasets.fetch_california_housing"
        elif wl.dataset_kind == "real_sklearn_covtype":
            bunch = sk_datasets.fetch_covtype(data_home=data_home)
            X = np.asarray(bunch.data, dtype=np.float64)
            raw_y = np.asarray(bunch.target)
            # Binarize on dominant class 2 (~48.8% positive) for balanced binary analysis.
            y = (raw_y == 2).astype(np.float64)
            feature_names = [f"cov_{i:02d}" for i in range(X.shape[1])]
            source_detail = "sklearn.datasets.fetch_covtype (binary target: class==2)"
        elif wl.dataset_kind == "real_openml" and wl.openml_data_id is not None:
            bunch = sk_datasets.fetch_openml(
                data_id=int(wl.openml_data_id),
                as_frame=False,
                parser="liac-arff",
                data_home=data_home,
            )
            raw_X = bunch.data
            if hasattr(raw_X, "toarray"):
                raw_X = raw_X.toarray()
            X = np.asarray(raw_X, dtype=np.float64)
            raw_y = np.asarray(bunch.target)
            if wl.task_type == "binary_classification":
                uniq = sorted({str(v) for v in raw_y})
                pos_label = uniq[-1]
                y = np.asarray([1.0 if str(v) == pos_label else 0.0 for v in raw_y], dtype=np.float64)
            else:
                y = np.asarray(raw_y, dtype=np.float64)
            raw_names = getattr(bunch, "feature_names", None)
            if raw_names and len(raw_names) == X.shape[1]:
                feature_names = [str(n) for n in raw_names]
            else:
                feature_names = [f"x{i:03d}" for i in range(X.shape[1])]
            source_detail = f"sklearn.datasets.fetch_openml(data_id={wl.openml_data_id})"
        else:
            raise DatasetUnavailableError(f"Unsupported real dataset_kind={wl.dataset_kind!r}")
    except DatasetUnavailableError:
        raise
    except Exception as exc:
        raise DatasetUnavailableError(
            f"Failed to fetch real dataset {wl.workload_id} ({wl.dataset_source}): "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    # Drop any rows with non-finite targets (keeps raw feature NaNs intact for fold-local CV imputation).
    finite_y = np.isfinite(y)
    X = np.ascontiguousarray(X[finite_y], dtype=np.float64)
    y = np.ascontiguousarray(y[finite_y], dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 50 or X.shape[1] < 2:
        raise DatasetUnavailableError(f"Invalid dataset shape after filtering: {X.shape}")

    meta = {
        "workload_id": wl.workload_id,
        "dataset_source": wl.dataset_source,
        "source_detail": source_detail,
        "task_type": wl.task_type,
        "rows": int(X.shape[0]),
        "features": int(X.shape[1]),
        "feature_names": feature_names,
        "nan_feature_entries": int(np.isnan(X).sum()),
        "dataset_fingerprint_sha256": _dataset_fingerprint(X, y, wl.workload_id),
    }
    if cache_dir is not None:
        np.savez(cache_dir / f"{wl.workload_id}.npz", X=X, y=y)
        atomic_write_json(cache_dir / f"{wl.workload_id}.meta.json", meta)
    return X, y, feature_names, meta


def _impute_medians_for_timing_baseline(X):
    """Impute non-finite feature values with column medians prior to timed baseline runs."""
    import numpy as np

    bad_mask = ~np.isfinite(X)
    bad_count = int(bad_mask.sum())
    if bad_count == 0:
        return X, 0
    X_clean = X.copy()
    for col in range(X_clean.shape[1]):
        col_bad = bad_mask[:, col]
        if np.any(col_bad):
            finite_vals = X_clean[~col_bad, col]
            fill = float(np.median(finite_vals)) if finite_vals.size > 0 else 0.0
            X_clean[col_bad, col] = fill
    return X_clean, bad_count


def run_sklearn_baseline_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Fresh-process speed & peak-RSS comparison on real tabular datasets.

    Each tool runs in its own isolated child process so Linux ``VmHWM`` and
    ``ru_maxrss`` capture uncontaminated per-tool peak memory.
    """
    import numpy as np

    wl = _find_workload(args.workload_id)
    tool = str(args.baseline_tool)
    precision = str(args.precision)
    warmups = max(0, int(args.warmups))
    repetitions = max(1, int(args.repetitions))
    alloc = detect_allocation_inventory(probe_gpus=("cuda" in tool))

    def _skipped_record(reason: str, extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"real_baseline__{wl.workload_id}__{tool}__{precision}",
            "track": "real_world_discovery_and_baselines",
            "execution_class": "unprofiled_timing",
            "status": "skipped",
            "status_reason": reason,
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": tool,
            "backend": "cuda" if "cuda" in tool else ("sklearn_cpu" if tool.startswith("sklearn") else "core"),
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"baseline_tool": tool},
            "memory_architecture": alloc["memory_architecture"],
        }
        if extra:
            rec.update(extra)
        return rec

    try:
        X64, y64, names, ds_meta = _load_real_world_dataset(wl, cache_dir=args.dataset_cache_dir)
    except DatasetUnavailableError as exc:
        return _skipped_record(str(exc))

    X64, imputed_count = _impute_medians_for_timing_baseline(X64)
    dtype = np.float64 if (precision == "fp64" or tool == "sklearn_poly_r_regression") else np.float32
    X = np.ascontiguousarray(X64, dtype=dtype)
    y = np.ascontiguousarray(y64, dtype=dtype)
    n_rows, n_feats = int(X.shape[0]), int(X.shape[1])
    total_candidates = n_feats + (n_feats * (n_feats - 1)) // 2
    estimated_sklearn_dense_bytes = n_rows * total_candidates * int(X.dtype.itemsize)
    logical_input_bytes = int(X.nbytes + y.nbytes)
    mem_before = _memory_snapshot()

    top_pairs: List[Dict[str, Any]] = []
    cold_ns: int | None = None
    samples_ns: List[int] = []
    tool_provenance: Dict[str, Any] = {"baseline_tool": tool, "imputed_nonfinite_entries": imputed_count}

    if tool == "sklearn_poly_r_regression":
        from sklearn.feature_selection import r_regression
        from sklearn.preprocessing import PolynomialFeatures
        import sklearn

        tool_provenance["sklearn_version"] = getattr(sklearn, "__version__", None)
        mem_avail = _mem_available_bytes()
        if mem_avail is not None and estimated_sklearn_dense_bytes > int(mem_avail * 0.55):
            return _skipped_record(
                f"sklearn_dense_materialization_exceeds_safe_ram_guard "
                f"(required={estimated_sklearn_dense_bytes} bytes > 55% of MemAvailable={mem_avail} bytes)",
                extra={
                    "dataset_meta": ds_meta,
                    "memory_behavior": {
                        "logical_input_bytes": logical_input_bytes,
                        "estimated_sklearn_dense_matrix_bytes": estimated_sklearn_dense_bytes,
                        "host_mem_available_bytes": mem_avail,
                    },
                },
            )

        pair_indices = [(i, j) for i in range(n_feats) for j in range(i + 1, n_feats)]
        poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)

        def _run_sklearn_once():
            X_poly = poly.fit_transform(X)
            r_vals = r_regression(X_poly, y, center=True)
            r2_vals = r_vals * r_vals
            return r_vals, r2_vals

        last_r = None
        for _ in range(min(warmups, 2)):
            last_r, _ = _run_sklearn_once()
        sk_reps = min(repetitions, 5 if estimated_sklearn_dense_bytes > 256 * 1024 * 1024 else repetitions)
        for _ in range(sk_reps):
            t0 = time.perf_counter_ns()
            last_r, _ = _run_sklearn_once()
            samples_ns.append(time.perf_counter_ns() - t0)

        if last_r is not None:
            pair_scores = [
                (abs(float(last_r[n_feats + idx])), float(last_r[n_feats + idx]), pair)
                for idx, pair in enumerate(pair_indices)
                if math.isfinite(float(last_r[n_feats + idx]))
            ]
            pair_scores.sort(key=lambda item: item[0], reverse=True)
            top_pairs = [
                {
                    "combo": list(pair),
                    "feature_names": [names[pair[0]], names[pair[1]]],
                    "pearson": round(r_signed, 6),
                    "abs_pearson": round(r_abs, 6),
                }
                for r_abs, r_signed, pair in pair_scores[:10]
            ]
    else:
        import gafime
        from gafime import ComputeBudget, EngineConfig, GafimeEngine, GafimeSelector

        tool_provenance["gafime_version"] = getattr(gafime, "__version__", None)
        backend = "cuda" if "cuda" in tool else "core"
        cfg = EngineConfig(
            budget=ComputeBudget(
                max_comb_size=2,
                max_combinations_per_k=max(wl.max_combinations_per_k, total_candidates),
                top_features_for_higher_k=n_feats,
                keep_in_vram=("compiled" in tool),
                vram_budget_mb=0,
            ),
            metric_names=("pearson", "r2"),
            num_repeats=1,
            permutation_tests=0,
            random_seed=wl.seed,
            backend=backend,
            precision=precision,
        )

        if tool == "gafime_selector":
            if n_rows > 50_000:
                return _skipped_record(
                    f"gafime_selector_skipped_above_50k_rows (rows={n_rows}; GafimeSelector materializes Python row lists)",
                    extra={"dataset_meta": ds_meta},
                )
            sel = GafimeSelector(k=10, backend=backend, metric="pearson", precision=precision)
            for _ in range(min(warmups, 1)):
                sel.fit(X, y)
            for _ in range(min(repetitions, 5)):
                t0 = time.perf_counter_ns()
                sel.fit(X, y)
                samples_ns.append(time.perf_counter_ns() - t0)
            top_pairs = [
                {"combo": list(pair), "feature_names": [names[pair[0]], names[pair[1]]]}
                for pair in sel.top_interactions_[:10]
            ]
        elif tool.endswith("_oneshot"):
            os.environ["GAFIME_V1_ANALYZE_CACHE_SIZE"] = "0"
            eng = GafimeEngine(cfg)
            last_report = None
            for _ in range(min(warmups, 2)):
                last_report = eng.analyze(X, y, feature_names=names)
            for _ in range(repetitions):
                t0 = time.perf_counter_ns()
                last_report = eng.analyze(X, y, feature_names=names)
                samples_ns.append(time.perf_counter_ns() - t0)
            tool_provenance["backend_facts"] = _extract_backend_facts(last_report)
            if last_report is not None:
                ranked_pairs = [
                    it for it in last_report.interactions.ranked(metric_name="pearson") if len(it.combo) == 2
                ]
                top_pairs = [
                    {
                        "combo": list(it.combo),
                        "feature_names": [names[it.combo[0]], names[it.combo[1]]],
                        "pearson": round(float(it.metrics["pearson"]), 6),
                        "abs_pearson": round(abs(float(it.metrics["pearson"])), 6),
                    }
                    for it in ranked_pairs[:10]
                ]
        elif tool.endswith("_compiled"):
            t_c0 = time.perf_counter_ns()
            compiled = gafime.compile(X, y, names, config=cfg)
            cold_ns = time.perf_counter_ns() - t_c0
            last_report = None
            try:
                for _ in range(warmups):
                    last_report = compiled.analyze()
                for _ in range(repetitions):
                    t0 = time.perf_counter_ns()
                    last_report = compiled.analyze()
                    samples_ns.append(time.perf_counter_ns() - t0)
                tool_provenance["backend_facts"] = _extract_backend_facts(last_report)
                if last_report is not None:
                    ranked_pairs = [
                        it for it in last_report.interactions.ranked(metric_name="pearson") if len(it.combo) == 2
                    ]
                    top_pairs = [
                        {
                            "combo": list(it.combo),
                            "feature_names": [names[it.combo[0]], names[it.combo[1]]],
                            "pearson": round(float(it.metrics["pearson"]), 6),
                            "abs_pearson": round(abs(float(it.metrics["pearson"])), 6),
                        }
                        for it in ranked_pairs[:10]
                    ]
            finally:
                compiled.close()
                gc.collect()
        else:
            raise ValueError(f"Unsupported baseline_tool: {tool!r}")

    mem_peak = _memory_snapshot()
    summary = summarize_samples(samples_ns, unit="ns")
    med_s = summary["median"] / 1e9
    cand_rows = n_rows * total_candidates
    host_before = mem_before.get("host_vmrss_bytes")
    host_peak = mem_peak.get("host_vmhwm_bytes")
    host_delta = max(0, host_peak - host_before) if (host_peak is not None and host_before is not None) else None

    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"real_baseline__{wl.workload_id}__{tool}__{precision}",
        "track": "real_world_discovery_and_baselines",
        "execution_class": "unprofiled_timing",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": tool,
        "backend": "cuda" if "cuda" in tool else ("sklearn_cpu" if tool.startswith("sklearn") else "core"),
        "precision": precision,
        "workload": {
            **wl.to_dict(),
            "observed_rows": n_rows,
            "observed_features": n_feats,
            "observed_candidate_count": total_candidates,
            "dataset_meta": ds_meta,
        },
        "provenance": tool_provenance,
        "timing": {
            "eligible_for_performance_claims": True,
            "cold_compile_ns": int(cold_ns) if cold_ns is not None else None,
            "steady_state": summary,
            "throughput": {
                "candidates_per_second_median": round(total_candidates / med_s, 3) if med_s > 0 else 0.0,
                "candidate_rows_per_second_median": round(cand_rows / med_s, 3) if med_s > 0 else 0.0,
                "gevals_per_second_median": round((cand_rows / med_s) / 1e9, 6) if med_s > 0 else 0.0,
            },
        },
        "top_discovered_pairs": top_pairs,
        "comparison_class": "workflow_level_non_equivalent_baseline",
        "comparable_as_kernel_speedup": False,
        "semantic_and_precision_differences": {
            "sklearn_product_semantics": "uncentered_x_i_times_x_j_with_dense_materialization",
            "gafime_product_semantics": "centered_(x_i-mu_i)_times_(x_j-mu_j)_fused_non_materializing",
            "tool_input_dtype": X.dtype.name,
            "gafime_precision_profile": None if tool.startswith("sklearn") else precision,
            "direct_kernel_speedup_claim_allowed": False,
            "interpretation_rule": (
                "Treat sklearn PolynomialFeatures+r_regression vs GAFIME solely as a "
                "workflow-level end-to-end latency and peak-memory baseline across "
                "non-equivalent centering semantics and/or storage precisions; NEVER "
                "interpret the ratio as a direct apples-to-apples kernel speedup."
            ),
        },
        "comparison_notes": (
            "Workflow-level baseline only (NOT a direct equivalent kernel speedup): "
            "sklearn PolynomialFeatures computes uncentered float64 products x_i*x_j and "
            "materializes a dense (rows x candidates) matrix, whereas GAFIME computes "
            "centered products (x_i - mu_i)*(x_j - mu_j) in fused non-materializing kernels. "
            "Both mixed and fp64 GAFIME compiled lanes are recorded separately; peak RSS is "
            "measured in isolated fresh subprocesses per tool."
        ),
        "memory_architecture": alloc["memory_architecture"],
        "memory_behavior": {
            "logical_input_bytes": logical_input_bytes,
            "estimated_sklearn_dense_matrix_bytes": estimated_sklearn_dense_bytes,
            "snapshots": {"before": mem_before, "peak": mem_peak},
            "host_rss_delta_peak_bytes": host_delta,
            "host_memory_amplification_vs_input": (
                round(host_delta / logical_input_bytes, 4)
                if (host_delta is not None and logical_input_bytes > 0)
                else None
            ),
        },
    }


def run_real_world_discovery_cv_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Leakage-safe 5-fold CV comparing raw baseline vs fold-local sklearn vs fold-local GAFIME.

    Strictly obeys GAFIME's ``benchmark-vs-manual`` and ``dp_08_leakage_safety``
    methodology: imputation, scaling, interaction ranking, and centering means
    are fit EXCLUSIVELY on each training fold before transforming the test fold.
    """
    import numpy as np

    wl = _find_workload(args.workload_id)
    backend = str(args.backend)
    precision = str(args.precision)
    top_k = max(1, int(args.top_k))
    cv_folds = max(2, int(args.cv_folds))
    seed = 20261129
    alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))

    def _skipped_cv(reason: str) -> Dict[str, Any]:
        return {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"real_cv__{wl.workload_id}__{backend}__{precision}",
            "track": "real_world_discovery_and_baselines",
            "execution_class": "predictive_validation",
            "status": "skipped",
            "status_reason": reason,
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": args.variant,
            "backend": backend,
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"cv_folds": cv_folds, "top_k": top_k},
            "memory_architecture": alloc["memory_architecture"],
        }

    try:
        X_full, y_full, names, ds_meta = _load_real_world_dataset(wl, cache_dir=args.dataset_cache_dir)
    except DatasetUnavailableError as exc:
        return _skipped_cv(str(exc))

    import gafime
    from gafime import ComputeBudget, EngineConfig, GafimeEngine
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.feature_selection import r_regression
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    max_rows = int(args.cv_max_rows or wl.cv_max_rows)
    full_rows = int(X_full.shape[0])
    if full_rows > max_rows:
        if wl.task_type == "binary_classification":
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed)
            sub_idx, _ = next(splitter.split(X_full, y_full.astype(int)))
        else:
            rng = np.random.default_rng(seed)
            sub_idx = rng.choice(full_rows, size=max_rows, replace=False)
        X_cv = np.ascontiguousarray(X_full[sub_idx], dtype=np.float64)
        y_cv = np.ascontiguousarray(y_full[sub_idx], dtype=np.float64)
    else:
        X_cv, y_cv = X_full, y_full

    n_rows, n_feats = int(X_cv.shape[0]), int(X_cv.shape[1])
    total_pairs = (n_feats * (n_feats - 1)) // 2
    k_eff = min(top_k, total_pairs)

    if wl.task_type == "binary_classification":
        kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        split_iter = list(kf.split(X_cv, y_cv.astype(int)))
        models_spec = (
            ("linear_logreg", lambda: LogisticRegression(max_iter=300, random_state=seed)),
            ("tree_hgb", lambda: HistGradientBoostingClassifier(max_iter=100, random_state=seed)),
        )
        primary_metric = "roc_auc"
        secondary_metric = "accuracy"
    else:
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        split_iter = list(kf.split(X_cv))
        models_spec = (
            ("linear_ridge", lambda: Ridge(alpha=1.0)),
            ("tree_hgb", lambda: HistGradientBoostingRegressor(max_iter=100, random_state=seed)),
        )
        primary_metric = "r2"
        secondary_metric = "rmse"

    def _eval_model(model_fn, Xtr, ytr, Xte, yte) -> Dict[str, float]:
        if wl.task_type == "binary_classification":
            m = model_fn().fit(Xtr, ytr.astype(int))
            proba = m.predict_proba(Xte)[:, 1]
            pred = (proba >= 0.5).astype(int)
            return {
                "roc_auc": float(roc_auc_score(yte.astype(int), proba)),
                "accuracy": float(accuracy_score(yte.astype(int), pred)),
            }
        m = model_fn().fit(Xtr, ytr)
        pred = m.predict(Xte)
        return {
            "r2": float(r2_score(yte, pred)),
            "rmse": float(math.sqrt(mean_squared_error(yte, pred))),
        }

    cfg = EngineConfig(
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=max(2_000, n_feats + total_pairs),
            top_features_for_higher_k=n_feats,
            keep_in_vram=False,
            vram_budget_mb=0,
        ),
        metric_names=("pearson",),
        num_repeats=1,
        permutation_tests=0,
        random_seed=seed,
        backend=backend,
        precision=precision,
    )
    eng = GafimeEngine(cfg)
    pair_indices = [(i, j) for i in range(n_feats) for j in range(i + 1, n_feats)]
    est_fold_poly_bytes = int(n_rows * (cv_folds - 1) / cv_folds) * (n_feats + total_pairs) * 8
    mem_avail = _mem_available_bytes()
    run_sklearn_fold_miner = mem_avail is None or est_fold_poly_bytes <= int(mem_avail * 0.45)

    fold_records: List[Dict[str, Any]] = []
    gafime_mine_ns: List[int] = []
    sklearn_mine_ns: List[int] = []
    per_model_scores: Dict[str, Dict[str, List[float]]] = {
        mname: {
            "raw_baseline_primary": [],
            "gafime_top_k_primary": [],
            "sklearn_top_k_primary": [],
            "raw_baseline_secondary": [],
            "gafime_top_k_secondary": [],
            "sklearn_top_k_secondary": [],
        }
        for mname, _ in models_spec
    }

    for fold_idx, (tr_idx, te_idx) in enumerate(split_iter):
        # Strictly fold-local preprocessing (zero leakage).
        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        Xtr = scl.fit_transform(imp.fit_transform(X_cv[tr_idx]))
        Xte = scl.transform(imp.transform(X_cv[te_idx]))
        ytr = y_cv[tr_idx]
        yte = y_cv[te_idx]

        # 1. Fold-local GAFIME discovery
        Xtr_in = np.ascontiguousarray(Xtr, dtype=np.float64 if precision == "fp64" else np.float32)
        ytr_in = np.ascontiguousarray(ytr, dtype=np.float64 if precision == "fp64" else np.float32)
        t0 = time.perf_counter_ns()
        rep = eng.analyze(Xtr_in, ytr_in, feature_names=names)
        g_ns = time.perf_counter_ns() - t0
        gafime_mine_ns.append(g_ns)

        ranked_g = [it for it in rep.interactions.ranked(metric_name="pearson") if len(it.combo) == 2]
        g_pairs = [tuple(int(c) for c in it.combo) for it in ranked_g[:k_eff]]
        # Materialize centered interaction columns using TRAIN means only.
        tr_means = Xtr.mean(axis=0)
        g_tr_cols = np.column_stack([(Xtr[:, i] - tr_means[i]) * (Xtr[:, j] - tr_means[j]) for i, j in g_pairs])
        g_te_cols = np.column_stack([(Xte[:, i] - tr_means[i]) * (Xte[:, j] - tr_means[j]) for i, j in g_pairs])
        Xtr_g = np.hstack([Xtr, g_tr_cols])
        Xte_g = np.hstack([Xte, g_te_cols])

        # 2. Fold-local manual sklearn discovery (if inside RAM guard)
        s_ns: int | None = None
        s_pairs: List[Tuple[int, int]] = []
        Xtr_s = None
        Xte_s = None
        if run_sklearn_fold_miner:
            poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
            t0 = time.perf_counter_ns()
            Xtr_poly = poly.fit_transform(Xtr)
            r_vals = r_regression(Xtr_poly, ytr, center=True)
            s_ns = time.perf_counter_ns() - t0
            sklearn_mine_ns.append(s_ns)
            scored = [
                (abs(float(r_vals[n_feats + idx])), pair)
                for idx, pair in enumerate(pair_indices)
                if math.isfinite(float(r_vals[n_feats + idx]))
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            s_pairs = [pair for _, pair in scored[:k_eff]]
            if s_pairs:
                s_tr_cols = np.column_stack([Xtr[:, i] * Xtr[:, j] for i, j in s_pairs])
                s_te_cols = np.column_stack([Xte[:, i] * Xte[:, j] for i, j in s_pairs])
                Xtr_s = np.hstack([Xtr, s_tr_cols])
                Xte_s = np.hstack([Xte, s_te_cols])

        fold_entry: Dict[str, Any] = {
            "fold": fold_idx,
            "train_rows": int(len(tr_idx)),
            "test_rows": int(len(te_idx)),
            "gafime_discovery_ns": int(g_ns),
            "sklearn_discovery_ns": int(s_ns) if s_ns is not None else None,
            "gafime_top_pairs": [[names[i], names[j]] for i, j in g_pairs[:5]],
            "sklearn_top_pairs": [[names[i], names[j]] for i, j in s_pairs[:5]],
            "models": {},
        }
        for mname, model_fn in models_spec:
            raw_res = _eval_model(model_fn, Xtr, ytr, Xte, yte)
            gaf_res = _eval_model(model_fn, Xtr_g, ytr, Xte_g, yte)
            per_model_scores[mname]["raw_baseline_primary"].append(raw_res[primary_metric])
            per_model_scores[mname]["raw_baseline_secondary"].append(raw_res[secondary_metric])
            per_model_scores[mname]["gafime_top_k_primary"].append(gaf_res[primary_metric])
            per_model_scores[mname]["gafime_top_k_secondary"].append(gaf_res[secondary_metric])
            sk_res = None
            if Xtr_s is not None and Xte_s is not None:
                sk_res = _eval_model(model_fn, Xtr_s, ytr, Xte_s, yte)
                per_model_scores[mname]["sklearn_top_k_primary"].append(sk_res[primary_metric])
                per_model_scores[mname]["sklearn_top_k_secondary"].append(sk_res[secondary_metric])
            fold_entry["models"][mname] = {
                "raw_baseline": raw_res,
                "gafime_top_k": gaf_res,
                "sklearn_top_k": sk_res,
            }
        fold_records.append(fold_entry)

    def _mean_std(vals: Sequence[float]) -> Dict[str, float | None]:
        if not vals:
            return {"mean": None, "std": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std(ddof=1) if arr.size > 1 else 0.0), 6)}

    model_summaries: Dict[str, Any] = {}
    for mname, buckets in per_model_scores.items():
        raw_p = _mean_std(buckets["raw_baseline_primary"])
        gaf_p = _mean_std(buckets["gafime_top_k_primary"])
        sk_p = _mean_std(buckets["sklearn_top_k_primary"])
        model_summaries[mname] = {
            "primary_metric": primary_metric,
            "secondary_metric": secondary_metric,
            "raw_baseline_primary": raw_p,
            "gafime_top_k_primary": gaf_p,
            "sklearn_top_k_primary": sk_p,
            "gafime_vs_raw_lift_mean": (
                round(float(gaf_p["mean"] - raw_p["mean"]), 6)
                if (gaf_p["mean"] is not None and raw_p["mean"] is not None)
                else None
            ),
            "sklearn_vs_raw_lift_mean": (
                round(float(sk_p["mean"] - raw_p["mean"]), 6)
                if (sk_p["mean"] is not None and raw_p["mean"] is not None)
                else None
            ),
            "raw_baseline_secondary": _mean_std(buckets["raw_baseline_secondary"]),
            "gafime_top_k_secondary": _mean_std(buckets["gafime_top_k_secondary"]),
            "sklearn_top_k_secondary": _mean_std(buckets["sklearn_top_k_secondary"]),
        }

    caps_dict = None
    try:
        caps = gafime.backend_capabilities()
        caps_dict = {
            "core_available": getattr(caps, "core_available", None),
            "cuda_available": getattr(caps, "cuda_available", None),
            "rocm_available": getattr(caps, "rocm_available", None),
            "metal_available": getattr(caps, "metal_available", None),
        }
    except Exception:
        caps_dict = None

    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"real_cv__{wl.workload_id}__{backend}__{precision}",
        "track": "real_world_discovery_and_baselines",
        "execution_class": "predictive_validation",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": backend,
        "precision": precision,
        "claim_scope": "bounded_downstream_predictive_validation_not_kernel_throughput_proof",
        "workload": {
            **wl.to_dict(),
            "full_dataset_rows": full_rows,
            "cv_evaluated_rows": n_rows,
            "observed_features": n_feats,
            "dataset_meta": ds_meta,
        },
        "provenance": {
            "gafime_version": getattr(gafime, "__version__", None),
            "backend_capabilities": caps_dict,
            "cv_folds": cv_folds,
            "top_k_interactions": k_eff,
            "seed": seed,
            "preprocessing": "fold_local_median_imputer_plus_standard_scaler_zero_leakage",
            "sklearn_fold_miner_ran": run_sklearn_fold_miner,
        },
        "discovery_timing": {
            "gafime_fold_discovery": summarize_samples(gafime_mine_ns, unit="ns"),
            "sklearn_fold_discovery": (
                summarize_samples(sklearn_mine_ns, unit="ns") if sklearn_mine_ns else None
            ),
        },
        "predictive_summary": model_summaries,
        "folds": fold_records,
        "memory_architecture": alloc["memory_architecture"],
    }


def _manual_numpy_time_series_baseline(
    X,
    y,
    *,
    lags: Sequence[int],
    windows: Sequence[int],
    top_k_features: int,
    max_candidates: int,
) -> Dict[str, Any]:
    """Fair vectorized NumPy CPU baseline expanding Lag/Delta/Velocity/Acceleration/Rolling + Pearson."""
    import numpy as np

    t0 = time.perf_counter_ns()
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    rows, cols = X64.shape
    dy = y64 - float(np.mean(y64))
    syy = float(np.dot(dy, dy))
    # Screen base features by unary |Pearson| matching GAFIME's top_k_features_for_time_series
    unary_scores = []
    for c in range(cols):
        dx = X64[:, c] - float(np.mean(X64[:, c]))
        denom = math.sqrt(max(0.0, float(np.dot(dx, dx)) * syy))
        r = abs(float(np.dot(dx, dy)) / denom) if denom > 0 else 0.0
        unary_scores.append((r, c))
    unary_scores.sort(reverse=True)
    selected = [c for _, c in unary_scores[: min(cols, int(top_k_features))]]

    def _score_col(arr) -> float:
        m = np.isfinite(arr)
        if not np.any(m):
            return 0.0
        xv = arr[m]
        yv = y64[m]
        dx = xv - float(np.mean(xv))
        dyv = yv - float(np.mean(yv))
        denom = math.sqrt(max(0.0, float(np.dot(dx, dx)) * float(np.dot(dyv, dyv))))
        return float(np.dot(dx, dyv)) / denom if denom > 0 else 0.0

    generated = 0
    best_abs_r = 0.0
    for c in selected:
        col = X64[:, c]
        for lag in lags:
            k = int(lag)
            if k <= 0 or k >= rows:
                continue
            for kind in ("lag", "delta", "vel", "acc"):
                if generated >= max_candidates:
                    break
                if kind == "acc" and 2 * k >= rows:
                    continue
                buf = np.full(rows, np.nan, dtype=np.float64)
                if kind == "lag":
                    buf[k:] = col[:-k]
                elif kind == "delta":
                    buf[k:] = col[k:] - col[:-k]
                elif kind == "vel":
                    buf[k:] = (col[k:] - col[:-k]) / float(k)
                else:
                    buf[2 * k :] = (col[2 * k :] - 2.0 * col[k:-k] + col[: -2 * k]) / float(k * k)
                best_abs_r = max(best_abs_r, abs(_score_col(buf)))
                generated += 1
        csum = np.cumsum(np.insert(col, 0, 0.0))
        csum2 = np.cumsum(np.insert(col * col, 0, 0.0))
        for w in windows:
            wi = int(w)
            if wi <= 1 or wi > rows:
                continue
            for kind in ("mean", "std", "sum"):
                if generated >= max_candidates:
                    break
                buf = np.full(rows, np.nan, dtype=np.float64)
                wsum = csum[wi:] - csum[:-wi]
                if kind == "sum":
                    buf[wi - 1 :] = wsum
                elif kind == "mean":
                    buf[wi - 1 :] = wsum / float(wi)
                else:
                    wmean = wsum / float(wi)
                    wsum2 = csum2[wi:] - csum2[:-wi]
                    buf[wi - 1 :] = np.sqrt(np.maximum(0.0, wsum2 / float(wi) - wmean * wmean))
                best_abs_r = max(best_abs_r, abs(_score_col(buf)))
                generated += 1
        if generated >= max_candidates:
            break

    elapsed_ns = time.perf_counter_ns() - t0
    return {
        "baseline_tool": "manual_numpy_cpu_timeseries_expand_and_pearson",
        "generated_features": generated,
        "best_abs_pearson": round(best_abs_r, 6),
        "elapsed_ns": int(elapsed_ns),
        "elapsed_ms": round(elapsed_ns / 1e6, 3),
        "memory_snapshot": _memory_snapshot(),
    }


_DP_TERM_RE = re.compile(
    r"^(?P<name>.+?)(?P<op><=|>)(?P<threshold>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$"
)


def _parse_decision_path_label(
    label: str, feature_names: Sequence[str]
) -> List[Tuple[int, str, float]]:
    """Parse native v1.0.0 ``path[f0>0.3000 & f1<=-0.2000]`` into (col_idx, op, threshold)."""
    if not label.startswith("path[") or not label.endswith("]"):
        raise ValueError(f"Not a decision_path label: {label!r}")
    name_to_idx = {str(name): idx for idx, name in enumerate(feature_names)}
    body = label[len("path[") : -1]
    terms: List[Tuple[int, str, float]] = []
    for raw_term in body.split(" & "):
        m = _DP_TERM_RE.match(raw_term.strip())
        if m is None:
            raise ValueError(f"Cannot parse decision_path predicate {raw_term!r} from {label!r}")
        fname = m.group("name")
        if fname not in name_to_idx:
            raise ValueError(f"Feature {fname!r} from {label!r} not in feature_names")
        terms.append((name_to_idx[fname], m.group("op"), float(m.group("threshold"))))
    if not terms:
        raise ValueError(f"Empty decision_path label: {label!r}")
    return terms


def _materialize_decision_path_numpy(X, terms: Sequence[Tuple[int, str, float]]):
    """Vectorized NumPy evaluation of a parsed decision_path conjunction (float32 0/1/NaN)."""
    import numpy as np

    rows = X.shape[0]
    active = np.ones(rows, dtype=bool)
    undetermined = np.zeros(rows, dtype=bool)
    for col_idx, op, threshold in terms:
        col = np.asarray(X[:, col_idx], dtype=np.float64)
        is_nan = np.isnan(col)
        undetermined |= is_nan
        if op == "<=":
            cond = (col <= threshold) | is_nan
        else:
            cond = (col > threshold) | is_nan
        active &= cond
    out = active.astype(np.float32)
    out[active & undetermined] = np.float32(np.nan)
    return out


def run_decision_path_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Benchmark native GAFIME v1.0.0 decision_path (GBDT-style conjunctions) + GPU scoring & GBDT baseline."""
    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    expanded_wl = WorkloadSpec(
        workload_id=wl.workload_id,
        track=wl.track,
        category=wl.category,
        description=wl.description,
        rows=wl.rows,
        features=wl.features + wl.decision_path_max_paths,
        max_arity=wl.max_arity,
        max_combinations_per_k=wl.max_combinations_per_k,
        top_features_for_higher_k=wl.top_features_for_higher_k,
        metrics=wl.metrics,
        precisions=(precision,),
        min_vram_gb=wl.min_vram_gb,
        min_host_ram_gb=wl.min_host_ram_gb,
    )
    pf = preflight_memory_check(
        expanded_wl, precision=precision, backend=backend, host_multiplier=4.25, vram_multiplier=2.5
    )
    if not pf["ok"]:
        alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
        return {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"decision_path__{wl.workload_id}__{backend}__{precision}",
            "track": wl.track,
            "execution_class": "unprofiled_timing",
            "status": "skipped",
            "status_reason": pf["reason"],
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": args.variant,
            "backend": backend,
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"preflight_guard": "triggered_before_allocation"},
            "preflight_memory_check": pf,
            "memory_architecture": alloc["memory_architecture"],
        }

    import numpy as np
    import gafime
    from gafime import ComputeBudget, EngineConfig

    dtype = np.float64 if precision == "fp64" else np.float32
    ds_meta: Dict[str, Any] = {}
    if wl.dataset_kind.startswith("real_"):
        try:
            X64, y64, names, ds_meta = _load_real_world_dataset(wl, cache_dir=args.dataset_cache_dir)
        except DatasetUnavailableError as exc:
            alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
            return {
                "schema": EXPERIMENT_RECORD_SCHEMA,
                "experiment_id": args.experiment_id or f"decision_path__{wl.workload_id}__{backend}__{precision}",
                "track": wl.track,
                "execution_class": "unprofiled_timing",
                "status": "skipped",
                "status_reason": str(exc),
                "recorded_utc": utc_now_iso(),
                "allocation_id": args.allocation_id or alloc["allocation_id"],
                "platform_class": args.platform_class or alloc["platform_class"],
                "variant": args.variant,
                "backend": backend,
                "precision": precision,
                "workload": wl.to_dict(),
                "provenance": {"dataset_fetch_error": str(exc)},
                "memory_architecture": alloc["memory_architecture"],
            }
        X64, _ = _impute_medians_for_timing_baseline(X64)
        if X64.shape[0] > wl.rows:
            idx = np.linspace(0, X64.shape[0] - 1, wl.rows, dtype=np.int64)
            X64 = X64[idx]
            y64 = y64[idx]
        X = np.ascontiguousarray(X64, dtype=dtype)
        y = np.ascontiguousarray(y64, dtype=dtype)
        ds_sha = ds_meta.get("dataset_fingerprint_sha256", "")
    else:
        X, y, names, ds_sha = _generate_synthetic_dataset(
            wl.rows, wl.features, precision=precision, seed=wl.seed, kind=wl.dataset_kind
        )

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
        permutation_tests=0,
        random_seed=wl.seed,
        mi_bins=96,
        backend=backend,
        precision=precision,
        enable_decision_path_functions=True,
        decision_path_max_depth=wl.decision_path_max_depth,
        decision_path_rounds=wl.decision_path_rounds,
        decision_path_max_paths=wl.decision_path_max_paths,
        decision_path_max_bins=wl.decision_path_max_bins,
        decision_path_min_leaf=wl.decision_path_min_leaf,
        decision_path_learning_rate=wl.decision_path_learning_rate,
        decision_path_top_k_features=min(wl.decision_path_top_k_features, X.shape[1]),
    )

    mem_before = _memory_snapshot()
    sampler = None
    if args.sample_gpu_telemetry and backend == "cuda":
        sampler = GpuTelemetrySampler(interval_s=0.1)
        sampler.start()

    compiled = None
    gpu_telem = None
    try:
        t_c0 = time.perf_counter_ns()
        compiled = gafime.compile(X, y, feature_names=names, config=cfg)
        compile_ns = time.perf_counter_ns() - t_c0

        warmups = max(1, int(args.warmups))
        reps = max(3, int(args.repetitions))
        last_report = None
        for _ in range(warmups):
            last_report = compiled.analyze()
        analyze_ns: List[int] = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            last_report = compiled.analyze()
            analyze_ns.append(time.perf_counter_ns() - t0)
        mem_peak = _memory_snapshot()
    finally:
        if compiled is not None:
            compiled.close()
        if sampler is not None:
            gpu_telem = sampler.stop()

    assert last_report is not None
    primary_metric = wl.metrics[0]
    base_unary = [
        item for item in last_report.interactions
        if item.family == "interaction" and len(item.combo) == 1
    ]
    dp_items = [
        item for item in last_report.interactions
        if item.family == "decision_path" and len(item.combo) == 1
    ]
    dp_items_sorted = sorted(
        dp_items,
        key=lambda it: abs(float(it.metrics.get(primary_metric, 0.0))),
        reverse=True,
    )
    best_base_score = max(
        (abs(float(it.metrics.get(primary_metric, 0.0))) for it in base_unary),
        default=0.0,
    )
    best_dp_score = (
        abs(float(dp_items_sorted[0].metrics.get(primary_metric, 0.0)))
        if dp_items_sorted
        else 0.0
    )
    top_paths = []
    for it in dp_items_sorted[:8]:
        label = str(it.feature_names[0]) if it.feature_names else ""
        try:
            depth = len(_parse_decision_path_label(label, names))
        except ValueError:
            depth = None
        entry: Dict[str, Any] = {
            "label": label,
            "depth": depth,
            "metrics": {k: round(float(v), 6) for k, v in it.metrics.items()},
        }
        if it.params:
            entry["gain"] = float(it.params.get("gain", 0.0))
            entry["support"] = int(it.params.get("support", 0))
            entry["round_id"] = int(it.params.get("round_id", 0))
        top_paths.append(entry)

    # Controlled GBDT & Ridge holdout benchmark on <= 120K rows at mixed precision
    gbdt_comparison: Dict[str, Any] | None = None
    if precision == "mixed" and X.shape[0] <= 120_000:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
            from sklearn.linear_model import Ridge
            from sklearn.metrics import r2_score, root_mean_squared_error
            from sklearn.preprocessing import StandardScaler

            rng_split = np.random.default_rng(wl.seed)
            perm = rng_split.permutation(X.shape[0])
            split_at = int(X.shape[0] * 0.8)
            tr_idx, te_idx = perm[:split_at], perm[split_at:]
            X_tr, y_tr = np.ascontiguousarray(X[tr_idx]), np.ascontiguousarray(y[tr_idx])
            X_te, y_te = np.ascontiguousarray(X[te_idx]), np.ascontiguousarray(y[te_idx])

            # Leakage-safe decision_path discovery strictly on X_tr
            t_dp_tr = time.perf_counter_ns()
            tr_rep = gafime.GafimeEngine(cfg).analyze(X_tr, y_tr, feature_names=names)
            dp_fit_tr_ns = time.perf_counter_ns() - t_dp_tr
            tr_dp = [
                it for it in tr_rep.interactions
                if it.family == "decision_path" and len(it.combo) == 1
            ]
            tr_dp.sort(key=lambda it: abs(float(it.metrics.get(primary_metric, 0.0))), reverse=True)
            parsed_paths: List[List[Tuple[int, str, float]]] = []
            seen_labels: set[str] = set()
            for it in tr_dp:
                if len(parsed_paths) >= 24:
                    break
                label = str(it.feature_names[0]) if it.feature_names else ""
                if not label or label in seen_labels:
                    continue
                try:
                    terms = _parse_decision_path_label(label, names)
                except ValueError:
                    continue
                seen_labels.add(label)
                parsed_paths.append(terms)
            if parsed_paths:
                P_tr = np.column_stack([_materialize_decision_path_numpy(X_tr, t) for t in parsed_paths])
                P_te = np.column_stack([_materialize_decision_path_numpy(X_te, t) for t in parsed_paths])
                X_tr_enr = np.hstack([X_tr, P_tr])
                X_te_enr = np.hstack([X_te, P_te])
            else:
                X_tr_enr, X_te_enr = X_tr, X_te

            # HistGBDT timing & holdout accuracy: raw vs raw + GAFIME decision_paths
            t_g0 = time.perf_counter_ns()
            gbdt_raw = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=31, random_state=wl.seed)
            gbdt_raw.fit(X_tr, y_tr)
            gbdt_raw_fit_ns = time.perf_counter_ns() - t_g0
            pred_gr = gbdt_raw.predict(X_te)

            t_g1 = time.perf_counter_ns()
            gbdt_enr = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=31, random_state=wl.seed)
            gbdt_enr.fit(X_tr_enr, y_tr)
            gbdt_enr_fit_ns = time.perf_counter_ns() - t_g1
            pred_ge = gbdt_enr.predict(X_te_enr)

            sc_r = StandardScaler()
            ridge_raw = Ridge(alpha=10.0).fit(sc_r.fit_transform(X_tr), y_tr)
            pred_rr = ridge_raw.predict(sc_r.transform(X_te))
            sc_e = StandardScaler()
            ridge_enr = Ridge(alpha=10.0).fit(sc_e.fit_transform(X_tr_enr), y_tr)
            pred_re = ridge_enr.predict(sc_e.transform(X_te_enr))

            gbdt_comparison = {
                "train_rows": int(X_tr.shape[0]),
                "holdout_rows": int(X_te.shape[0]),
                "n_paths_appended": len(parsed_paths),
                "gafime_dp_train_discover_ms": round(dp_fit_tr_ns / 1e6, 3),
                "sklearn_hist_gbdt_raw_fit_ms": round(gbdt_raw_fit_ns / 1e6, 3),
                "sklearn_hist_gbdt_enriched_fit_ms": round(gbdt_enr_fit_ns / 1e6, 3),
                "ridge_raw_rmse": round(float(root_mean_squared_error(y_te, pred_rr)), 5),
                "ridge_enriched_rmse": round(float(root_mean_squared_error(y_te, pred_re)), 5),
                "ridge_raw_r2": round(float(r2_score(y_te, pred_rr)), 5),
                "ridge_enriched_r2": round(float(r2_score(y_te, pred_re)), 5),
                "hist_gbdt_raw_rmse": round(float(root_mean_squared_error(y_te, pred_gr)), 5),
                "hist_gbdt_enriched_rmse": round(float(root_mean_squared_error(y_te, pred_ge)), 5),
                "hist_gbdt_raw_r2": round(float(r2_score(y_te, pred_gr)), 5),
                "hist_gbdt_enriched_r2": round(float(r2_score(y_te, pred_ge)), 5),
            }
        except Exception as exc:
            gbdt_comparison = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}

    analyze_summary = summarize_samples(analyze_ns, unit="ns")
    n_cands = len(last_report.interactions)
    med_s = analyze_summary["median"] / 1e9 if analyze_summary["median"] > 0 else float("nan")
    gevals_s = (X.shape[0] * n_cands) / med_s / 1e9 if med_s > 0 else float("nan")
    alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))

    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"decision_path__{wl.workload_id}__{backend}__{precision}",
        "track": wl.track,
        "execution_class": "unprofiled_timing",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": backend,
        "precision": precision,
        "workload": {**wl.to_dict(), "dataset_fingerprint_sha256": ds_sha, "dataset_meta": ds_meta},
        "provenance": {
            "gafime_version": getattr(gafime, "__version__", None),
            "backend_facts": _extract_backend_facts(last_report),
            "warnings": list(last_report.warnings),
        },
        "decision_path_summary": {
            "base_features": int(X.shape[1]),
            "expanded_features": len(last_report.feature_names),
            "discovered_paths": len(dp_items),
            "total_scored_candidates": n_cands,
            "primary_metric": primary_metric,
            "best_base_unary_score": round(best_base_score, 6),
            "best_decision_path_score": round(best_dp_score, 6),
            "top_discovered_paths": top_paths,
        },
        "gbdt_comparison": gbdt_comparison,
        "timing": {
            "eligible_for_performance_claims": True,
            "compile_discover_and_upload_ns": int(compile_ns),
            "compile_discover_and_upload_ms": round(compile_ns / 1e6, 3),
            "steady_state_analyze": analyze_summary,
            "median_gevals_per_s": round(gevals_s, 4) if math.isfinite(gevals_s) else None,
        },
        "memory": {
            "before": mem_before,
            "peak_after_analyze": mem_peak,
        },
        "gpu_telemetry": gpu_telem,
        "memory_architecture": alloc["memory_architecture"],
    }


def run_time_series_worker(args: argparse.Namespace) -> Dict[str, Any]:
    """Benchmark native GAFIME v1.0.0 time_series expansion + GPU scoring vs manual NumPy CPU baseline."""
    wl = _find_workload(args.workload_id)
    precision = args.precision
    backend = args.backend
    est_ts_cols = min(
        wl.max_time_series_candidates,
        wl.top_k_features_for_time_series * (4 * len(wl.time_series_lags) + 3 * len(wl.time_series_windows)),
    )
    expanded_wl = WorkloadSpec(
        workload_id=wl.workload_id,
        track=wl.track,
        category=wl.category,
        description=wl.description,
        rows=wl.rows,
        features=wl.features + est_ts_cols,
        max_arity=wl.max_arity,
        max_combinations_per_k=wl.max_combinations_per_k,
        top_features_for_higher_k=wl.top_features_for_higher_k,
        metrics=wl.metrics,
        precisions=(precision,),
        min_vram_gb=wl.min_vram_gb,
        min_host_ram_gb=wl.min_host_ram_gb,
    )
    pf = preflight_memory_check(
        expanded_wl, precision=precision, backend=backend, host_multiplier=4.25, vram_multiplier=2.5
    )
    if not pf["ok"]:
        alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))
        return {
            "schema": EXPERIMENT_RECORD_SCHEMA,
            "experiment_id": args.experiment_id or f"time_series__{wl.workload_id}__{backend}__{precision}",
            "track": wl.track,
            "execution_class": "unprofiled_timing",
            "status": "skipped",
            "status_reason": pf["reason"],
            "recorded_utc": utc_now_iso(),
            "allocation_id": args.allocation_id or alloc["allocation_id"],
            "platform_class": args.platform_class or alloc["platform_class"],
            "variant": args.variant,
            "backend": backend,
            "precision": precision,
            "workload": wl.to_dict(),
            "provenance": {"preflight_guard": "triggered_before_allocation"},
            "preflight_memory_check": pf,
            "memory_architecture": alloc["memory_architecture"],
        }

    import gafime
    from gafime import ComputeBudget, EngineConfig

    X, y, names, ds_sha = _generate_synthetic_dataset(
        wl.rows, wl.features, precision=precision, seed=wl.seed, kind=wl.dataset_kind
    )

    cfg = EngineConfig(
        budget=ComputeBudget(
            max_comb_size=wl.max_arity,
            max_combinations_per_k=wl.max_combinations_per_k,
            top_features_for_higher_k=wl.top_features_for_higher_k,
            keep_in_vram=True,
            vram_budget_mb=wl.vram_budget_mb,
            max_time_series_candidates=wl.max_time_series_candidates,
            top_k_features_for_time_series=min(wl.top_k_features_for_time_series, X.shape[1]),
        ),
        metric_names=wl.metrics,
        num_repeats=1,
        permutation_tests=0,
        random_seed=wl.seed,
        mi_bins=96,
        backend=backend,
        precision=precision,
        enable_time_series_functions=True,
        time_series_lags=wl.time_series_lags,
        time_series_windows=wl.time_series_windows,
    )

    mem_before = _memory_snapshot()
    sampler = None
    if args.sample_gpu_telemetry and backend == "cuda":
        sampler = GpuTelemetrySampler(interval_s=0.1)
        sampler.start()

    compiled = None
    gpu_telem = None
    try:
        t_c0 = time.perf_counter_ns()
        compiled = gafime.compile(X, y, feature_names=names, config=cfg)
        compile_ns = time.perf_counter_ns() - t_c0

        warmups = max(1, int(args.warmups))
        reps = max(3, int(args.repetitions))
        last_report = None
        for _ in range(warmups):
            last_report = compiled.analyze()
        analyze_ns: List[int] = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            last_report = compiled.analyze()
            analyze_ns.append(time.perf_counter_ns() - t0)
        mem_peak = _memory_snapshot()
    finally:
        if compiled is not None:
            compiled.close()
        if sampler is not None:
            gpu_telem = sampler.stop()

    assert last_report is not None
    primary_metric = wl.metrics[0]
    ts_items = [it for it in last_report.interactions if it.family == "time_series"]
    ts_ranked = sorted(
        ts_items,
        key=lambda it: abs(float(it.metrics.get(primary_metric, 0.0))),
        reverse=True,
    )
    top_ts = [
        {
            "arity": len(it.combo),
            "feature_names": list(it.feature_names),
            "metrics": {k: round(float(v), 6) for k, v in it.metrics.items()},
        }
        for it in ts_ranked[:10]
    ]

    manual_baseline = None
    if precision == "mixed" and X.shape[0] <= 262_144:
        manual_baseline = _manual_numpy_time_series_baseline(
            X,
            y,
            lags=wl.time_series_lags,
            windows=wl.time_series_windows,
            top_k_features=min(wl.top_k_features_for_time_series, X.shape[1]),
            max_candidates=wl.max_time_series_candidates,
        )

    analyze_summary = summarize_samples(analyze_ns, unit="ns")
    n_cands = len(last_report.interactions)
    med_s = analyze_summary["median"] / 1e9 if analyze_summary["median"] > 0 else float("nan")
    gevals_s = (X.shape[0] * n_cands) / med_s / 1e9 if med_s > 0 else float("nan")
    alloc = detect_allocation_inventory(probe_gpus=(backend == "cuda"))

    return {
        "schema": EXPERIMENT_RECORD_SCHEMA,
        "experiment_id": args.experiment_id or f"time_series__{wl.workload_id}__{backend}__{precision}",
        "track": wl.track,
        "execution_class": "unprofiled_timing",
        "status": "passed",
        "recorded_utc": utc_now_iso(),
        "allocation_id": args.allocation_id or alloc["allocation_id"],
        "platform_class": args.platform_class or alloc["platform_class"],
        "variant": args.variant,
        "backend": backend,
        "precision": precision,
        "workload": {**wl.to_dict(), "dataset_fingerprint_sha256": ds_sha},
        "provenance": {
            "gafime_version": getattr(gafime, "__version__", None),
            "backend_facts": _extract_backend_facts(last_report),
            "warnings": list(last_report.warnings),
        },
        "time_series_summary": {
            "base_features": int(X.shape[1]),
            "expanded_features": len(last_report.feature_names),
            "generated_ts_columns": max(0, len(last_report.feature_names) - int(X.shape[1])),
            "total_scored_candidates": n_cands,
            "time_series_family_candidates": len(ts_items),
            "primary_metric": primary_metric,
            "top_time_series_candidates": top_ts,
        },
        "manual_cpu_baseline": manual_baseline,
        "timing": {
            "eligible_for_performance_claims": True,
            "compile_expand_and_upload_ns": int(compile_ns),
            "compile_expand_and_upload_ms": round(compile_ns / 1e6, 3),
            "steady_state_analyze": analyze_summary,
            "median_gevals_per_s": round(gevals_s, 4) if math.isfinite(gevals_s) else None,
        },
        "memory": {
            "before": mem_before,
            "peak_after_analyze": mem_peak,
        },
        "gpu_telemetry": gpu_telem,
        "memory_architecture": alloc["memory_architecture"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Isolated GAFIME characterization worker")
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "scaling",
            "residency_lifecycle",
            "cuda_graph",
            "numerical_oracle",
            "sklearn_baseline",
            "real_world_discovery_cv",
            "decision_path",
            "time_series",
        ),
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
    parser.add_argument(
        "--baseline-tool",
        default="sklearn_poly_r_regression",
        choices=(
            "sklearn_poly_r_regression",
            "gafime_core_oneshot",
            "gafime_core_compiled",
            "gafime_cuda_oneshot",
            "gafime_cuda_compiled",
            "gafime_selector",
        ),
    )
    parser.add_argument("--dataset-cache-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-max-rows", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "scaling": run_scaling_worker,
        "residency_lifecycle": run_residency_lifecycle_worker,
        "cuda_graph": run_cuda_graph_worker,
        "numerical_oracle": run_numerical_oracle_worker,
        "sklearn_baseline": run_sklearn_baseline_worker,
        "real_world_discovery_cv": run_real_world_discovery_cv_worker,
        "decision_path": run_decision_path_worker,
        "time_series": run_time_series_worker,
    }
    record = dispatch[args.mode](args)
    atomic_write_json(args.output, record)
    print(json.dumps({"experiment_id": record["experiment_id"], "status": record["status"]}))
    return 0 if record.get("status") in {"passed", "skipped", "unsupported"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
