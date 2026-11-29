"""Kernel-level telemetry, NVML/nvidia-smi power sampling, Nsight parsers, and Roofline math.

Core scientific principles enforced here:
1. Profiler-instrumented executions (``ncu``, ``nsys``, CUPTI) are ALWAYS kept
   strictly separate from unprofiled latency/throughput measurements.
2. Runtime counter permissions and tool availability are verified dynamically;
   any inaccessible metric is recorded as ``{"status": "unavailable", "reason": ...}``
   and NEVER invented.
3. Roofline compute ceilings match the kernel's ACTUAL executed precision and
   instruction pipes (non-tensor FP32 vector ALU vs non-tensor FP64 ALU),
   never Tensor Core peaks.
4. Kernel comparisons between ``v0.4.7`` and ``v1.0.0`` map equivalent
   mathematical operations and execution paths rather than raw function names.
"""

from __future__ import annotations

import csv
import io
import math
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .hardware import GpuRooflineReference
from .schemas import (
    KERNEL_TELEMETRY_SCHEMA,
    measured_metric,
    unavailable_metric,
    utc_now_iso,
)
from .stats import trapezoidal_energy_joules


# Source-verified kernel mapping between v0.4.7 (tag v0.4.7) and v1.0.0
# (frozen commit 06d82a4082e96f0821abe0e323ea91f4c7ee6744).
V047_TO_V100_KERNEL_EQUIVALENCE: List[Dict[str, Any]] = [
    {
        "operation_class": "continuous_unary_pearson_r2",
        "math_operation": "Unary feature-target Pearson correlation and R^2",
        "v047_path": {
            "execution_target": "CUDA",
            "kernels": ["gafime_global_continuous_kernel"],
            "precision_lanes": ["fp32_uncentered_1pass"],
            "memory_pattern": "Per-call cudaMalloc/cudaMemcpy/cudaFree; 1-pass uncentered sums; atomicAdd reduction; Python chunking (max 1024 combos/launch); host finalization.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": [
                "target_stats_kernel",
                "unary_feature_stats_kernel",
                "continuous_unary_kernel",
            ],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Resident VRAM matrix; cached target & unary feature stats; 1-pass centered covariance per unary block; zero global intermediate materialization; optional CUDA Graph replay.",
        },
        "comparison_notes": "Equivalent mathematical result for finite inputs; v1.0.0 eliminates per-call allocation/H2D and uses centered variance.",
    },
    {
        "operation_class": "continuous_higher_order_pearson_r2",
        "math_operation": "Arity 2..5 centered-product feature interaction Pearson & R^2",
        "v047_path": {
            "execution_target": "CUDA",
            "kernels": ["gafime_global_continuous_kernel", "gafime_batched_kernel"],
            "precision_lanes": ["fp32_uncentered_1pass"],
            "memory_pattern": "Fused 1-pass uncentered accumulation with grid-stride + atomicAdd; up to 1024 candidates/chunk; per-call matrix upload.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": ["continuous_kernel", "continuous_serial_kernel"],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Resident VRAM matrix; 1 block per candidate (128 threads pre-Ampere / 256 threads Ampere+); 3-pass numerically stable centered (+ optional abs-max scaled) reduction; zero global interaction materialization.",
        },
        "comparison_notes": "Key architectural tradeoff to profile: v0.4.7 1-pass uncentered vs v1.0.0 3-pass centered/scaled stability + resident reuse.",
    },
    {
        "operation_class": "mutual_information_scoring",
        "math_operation": "Feature & interaction Mutual Information (equal-width histogram / adaptive bins)",
        "v047_path": {
            "execution_target": "CPU_fallback_only",
            "kernels": ["python_cpu_metrics._complete_continuous_report_metrics"],
            "precision_lanes": ["cpu_python_c_extension"],
            "memory_pattern": "No native CUDA MI kernel; executed on CPU after CUDA Pearson/R2.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": ["mutual_info_kernel"],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Native shared-memory histogram + warp reductions on resident GPU matrix; skips covariance sweep when MI-only.",
        },
        "comparison_notes": "v1-only native GPU capability; report separately from v0.4.7 Pearson/R2 equivalent lane.",
    },
    {
        "operation_class": "spearman_rank_correlation",
        "math_operation": "Spearman rank correlation with average-tie handling",
        "v047_path": {
            "execution_target": "CPU_fallback_only",
            "kernels": ["python_cpu_metrics._complete_continuous_report_metrics"],
            "precision_lanes": ["cpu_python_c_extension"],
            "memory_pattern": "No native CUDA Spearman kernel; executed on CPU.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": ["build_target_ranks_kernel", "spearman_kernel"],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Cached unary target ranks for rows in 128..4096; O(candidates * rows^2) feature rank scan.",
        },
        "comparison_notes": "v1-only native GPU capability; row scaling explicitly bounded due to O(C*N^2).",
    },
    {
        "operation_class": "device_topk_and_selected_gather",
        "math_operation": "Top-K candidate ranking and selected-row transfer reduction",
        "v047_path": {
            "execution_target": "Host_Python",
            "kernels": ["host_python_sort_all_candidates"],
            "precision_lanes": ["fp32"],
            "memory_pattern": "All candidate raw 12-float stats transferred D2H and sorted on host.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": [
                "select_topk_partials_kernel",
                "merge_topk_partials_kernel",
                "copy_selected_rows_kernel",
            ],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Two-stage device Top-K + compact selected-row gather reducing D2H payload.",
        },
        "comparison_notes": "v1-only device selection pipeline; reduces PCIe D2H traffic on high-candidate sweeps.",
    },
    {
        "operation_class": "permutation_significance_maxt",
        "math_operation": "Permutation significance testing",
        "v047_path": {
            "execution_target": "Host_Python_candidate_wise",
            "kernels": ["python_validation.permutation"],
            "precision_lanes": ["fp32"],
            "memory_pattern": "Candidate-wise permutation tests driven from Python with shared RNG.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": [
                "selected_metric_max_kernel",
                "accumulate_exceedances_kernel",
            ],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Family-wise Westfall-Young maxT on GPU with cudaHostAlloc pinned target staging + CUDA Graph async H2D + replay.",
        },
        "comparison_notes": "Different statistical procedure (candidate-wise vs family-wise maxT); benchmarked as v1 capability.",
    },
    {
        "operation_class": "interaction_overflow_diagnostics",
        "math_operation": "Post-selection finite-input pointwise overflow detection",
        "v047_path": {
            "execution_target": "Absent",
            "kernels": [],
            "precision_lanes": [],
            "memory_pattern": "Not implemented in v0.4.7.",
        },
        "v100_path": {
            "execution_target": "CUDA",
            "kernels": ["interaction_diagnostics_kernel"],
            "precision_lanes": ["fp32", "mixed", "fp64"],
            "memory_pattern": "Skipped completely when upload exponent prefix bound proves safety; exact post-selection scan only on unsafe surfaced candidates.",
        },
        "comparison_notes": "Zero-cost on ordinary finite inputs; verifies zero false-positive overhead.",
    },
    {
        "operation_class": "discrete_functions_removed",
        "math_operation": "Removed v0.4.7 discrete function kernels",
        "v047_path": {
            "execution_target": "CUDA",
            "kernels": [
                "gafime_discrete_soft_batch_kernel",
                "gafime_discrete_selection_batch_kernel",
                "gafime_discrete_selection_adaptive_kernel",
            ],
            "precision_lanes": ["fp32"],
            "memory_pattern": "Per-call discrete batch kernels.",
        },
        "v100_path": {
            "execution_target": "Removed_in_v1",
            "kernels": [],
            "precision_lanes": [],
            "memory_pattern": "Intentionally removed before v1.0.0; replaced by decision-path family.",
        },
        "comparison_notes": "Excluded from v0.4.7 vs v1.0.0 comparison by contract.",
    },
]


# Targeted Nsight Compute metrics for Roofline, cache, occupancy, stalls, and launch config.
NCU_ROOFLINE_METRICS: Tuple[str, ...] = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__occupancy_limit_registers",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    "launch__grid_size",
    "launch__block_size",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
)


def build_ncu_command(
    target_cmd: Sequence[str],
    *,
    output_rep: Path | None = None,
    metrics: Sequence[str] = NCU_ROOFLINE_METRICS,
    kernel_regex: str | None = None,
    launch_skip: int = 0,
    launch_count: int = 20,
    csv_output: bool = True,
) -> List[str]:
    """Build an isolated Nsight Compute (``ncu``) command for kernel characterization."""
    cmd: List[str] = ["ncu", "--target-processes", "all", "--replay-mode", "kernel"]
    if metrics:
        cmd.extend(["--metrics", ",".join(metrics)])
    else:
        cmd.extend(["--set", "full"])
    if kernel_regex:
        cmd.extend(["--kernel-name", f"regex:{kernel_regex}"])
    if launch_skip > 0:
        cmd.extend(["--launch-skip", str(int(launch_skip))])
    if launch_count > 0:
        cmd.extend(["--launch-count", str(int(launch_count))])
    if output_rep is not None:
        cmd.extend(["--export", str(output_rep), "--force-overwrite"])
    if csv_output:
        cmd.extend(["--csv", "--page", "raw"])
    cmd.extend(list(target_cmd))
    return cmd


def build_nsys_command(
    target_cmd: Sequence[str],
    *,
    output_prefix: Path,
    trace_domains: Sequence[str] = ("cuda", "nvtx", "osrt"),
    capture_cuda_memory_usage: bool = True,
) -> List[str]:
    """Build an isolated Nsight Systems (``nsys profile``) command."""
    cmd: List[str] = [
        "nsys",
        "profile",
        "--force-overwrite=true",
        "--stats=true",
        f"--trace={','.join(trace_domains)}",
        f"--output={output_prefix}",
    ]
    if capture_cuda_memory_usage:
        cmd.append("--cuda-memory-usage=true")
    cmd.extend(list(target_cmd))
    return cmd


def _parse_numeric_str(raw: str) -> float | None:
    cleaned = raw.strip().replace(",", "").replace("%", "")
    if not cleaned or cleaned.lower() in {"n/a", "nan", "none", "-"}:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _duration_to_seconds(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in {"s", "sec", "second", "seconds"}:
        return value
    if u in {"ms", "msecond", "millisecond", "milliseconds"}:
        return value * 1e-3
    if u in {"us", "usecond", "microsecond", "microseconds", "µs"}:
        return value * 1e-6
    if u in {"ns", "nsecond", "nanosecond", "nanoseconds"}:
        return value * 1e-9
    return value * 1e-9


def _bytes_with_unit(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in {"byte", "bytes", "b", ""}:
        return value
    if u in {"kbyte", "kb", "kilobyte", "kib"}:
        return value * 1e3
    if u in {"mbyte", "mb", "megabyte", "mib"}:
        return value * 1e6
    if u in {"gbyte", "gb", "gigabyte", "gib"}:
        return value * 1e9
    return value


def parse_ncu_raw_csv(csv_text: str) -> Dict[str, Any]:
    """Parse ``ncu --csv --page raw`` (or details CSV) output into per-kernel telemetry.

    Handles both Nsight Compute's two-row header format (column names + units row)
    and single-row CSV exports, plus explicit permission-denied detection.
    """
    if "ERR_NVGPUCTRPERM" in csv_text or "permission to access NVIDIA GPU Performance Counters" in csv_text:
        return {
            "status": "unavailable",
            "reason": "ERR_NVGPUCTRPERM_gpu_performance_counters_restricted",
            "kernels": [],
        }

    lines = [
        line
        for line in csv_text.splitlines()
        if line.strip() and not line.lstrip().startswith("==")
    ]
    if not lines:
        return {"status": "unavailable", "reason": "empty_ncu_csv_output", "kernels": []}

    # Find the header line containing "Kernel Name"
    header_idx = None
    for idx, line in enumerate(lines):
        if '"Kernel Name"' in line or "Kernel Name," in line:
            header_idx = idx
            break
    if header_idx is None:
        return {
            "status": "unavailable",
            "reason": "no_ncu_csv_header_found",
            "kernels": [],
        }

    reader = list(csv.reader(io.StringIO("\n".join(lines[header_idx:]))))
    if len(reader) < 2:
        return {"status": "unavailable", "reason": "no_kernel_rows_in_ncu_csv", "kernels": []}

    headers = [h.strip() for h in reader[0]]
    units_by_col: Dict[str, str] = {}
    data_start = 1

    # Detect Nsight Compute's optional units row directly below the header.
    second_row = reader[1]
    if second_row and not _parse_numeric_str(second_row[0]) and any(
        cell.strip().lower() in {"ns", "us", "ms", "usecond", "nsecond", "byte", "kbyte", "mbyte", "%", "inst"}
        for cell in second_row
    ):
        for col_name, unit_cell in zip(headers, second_row):
            units_by_col[col_name] = unit_cell.strip()
        data_start = 2

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in reader[data_start:]:
        if len(row) < len(headers):
            continue
        row_map = dict(zip(headers, row))
        kernel_name = (row_map.get("Kernel Name") or "").strip()
        if not kernel_name:
            continue

        dur_raw = _parse_numeric_str(row_map.get("gpu__time_duration.sum", ""))
        dur_unit = units_by_col.get("gpu__time_duration.sum", "ns")
        dur_s = _duration_to_seconds(dur_raw, dur_unit) if dur_raw is not None else None

        dram_r_raw = _parse_numeric_str(row_map.get("dram__bytes_read.sum", ""))
        dram_w_raw = _parse_numeric_str(row_map.get("dram__bytes_write.sum", ""))
        dram_r = (
            _bytes_with_unit(dram_r_raw, units_by_col.get("dram__bytes_read.sum", "byte"))
            if dram_r_raw is not None
            else None
        )
        dram_w = (
            _bytes_with_unit(dram_w_raw, units_by_col.get("dram__bytes_write.sum", "byte"))
            if dram_w_raw is not None
            else None
        )
        dram_total = (dram_r + dram_w) if (dram_r is not None and dram_w is not None) else None

        fadd = _parse_numeric_str(row_map.get("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", "")) or 0.0
        fmul = _parse_numeric_str(row_map.get("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", "")) or 0.0
        ffma = _parse_numeric_str(row_map.get("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", "")) or 0.0
        dadd = _parse_numeric_str(row_map.get("smsp__sass_thread_inst_executed_op_dadd_pred_on.sum", "")) or 0.0
        dmul = _parse_numeric_str(row_map.get("smsp__sass_thread_inst_executed_op_dmul_pred_on.sum", "")) or 0.0
        dfma = _parse_numeric_str(row_map.get("smsp__sass_thread_inst_executed_op_dfma_pred_on.sum", "")) or 0.0

        fp32_flops = fadd + fmul + 2.0 * ffma
        fp64_flops = dadd + dmul + 2.0 * dfma
        total_flops = fp32_flops + fp64_flops

        achieved_bw_gb_s = (
            (dram_total / dur_s) / 1e9 if (dram_total is not None and dur_s and dur_s > 0) else None
        )
        achieved_gflops = (total_flops / dur_s) / 1e9 if (total_flops > 0 and dur_s and dur_s > 0) else None
        arith_intensity = (
            total_flops / dram_total if (total_flops > 0 and dram_total and dram_total > 0) else None
        )

        stalls = {}
        for stall_key, short_name in (
            ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio", "long_scoreboard"),
            ("smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio", "short_scoreboard"),
            ("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio", "barrier"),
            ("smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio", "math_pipe_throttle"),
            ("smsp__average_warps_issue_stalled_wait_per_issue_active.ratio", "wait"),
            ("smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio", "not_selected"),
        ):
            val = _parse_numeric_str(row_map.get(stall_key, ""))
            if val is not None:
                stalls[short_name] = val

        local_ld = _parse_numeric_str(row_map.get("l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum", ""))
        local_st = _parse_numeric_str(row_map.get("l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum", ""))

        entry = {
            "kernel_name": kernel_name,
            "duration_seconds": dur_s,
            "dram_bytes_read": dram_r,
            "dram_bytes_write": dram_w,
            "dram_bytes_total": dram_total,
            "achieved_dram_bw_gb_s": achieved_bw_gb_s,
            "dram_pct_of_peak": _parse_numeric_str(
                row_map.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", "")
            ),
            "sm_throughput_pct": _parse_numeric_str(
                row_map.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", "")
            ),
            "achieved_occupancy_pct": _parse_numeric_str(
                row_map.get("sm__warps_active.avg.pct_of_peak_sustained_active", "")
            ),
            "registers_per_thread": _parse_numeric_str(
                row_map.get("launch__registers_per_thread", "")
            ),
            "shared_mem_static_bytes": _parse_numeric_str(
                row_map.get("launch__shared_mem_per_block_static", "")
            ),
            "shared_mem_dynamic_bytes": _parse_numeric_str(
                row_map.get("launch__shared_mem_per_block_dynamic", "")
            ),
            "grid_size": row_map.get("Grid Size") or row_map.get("launch__grid_size"),
            "block_size": row_map.get("Block Size") or row_map.get("launch__block_size"),
            "l1_hit_rate_pct": _parse_numeric_str(row_map.get("l1tex__t_sector_hit_rate.pct", "")),
            "l2_hit_rate_pct": _parse_numeric_str(row_map.get("lts__t_sector_hit_rate.pct", "")),
            "local_spill_load_bytes": local_ld,
            "local_spill_store_bytes": local_st,
            "fp32_flops": fp32_flops,
            "fp64_flops": fp64_flops,
            "total_flops": total_flops,
            "achieved_gflops": achieved_gflops,
            "arithmetic_intensity_flop_per_byte": arith_intensity,
            "dominant_fp_lane": (
                "fp64" if fp64_flops > fp32_flops else ("fp32" if fp32_flops > 0 else "none")
            ),
            "warp_stalls": stalls,
        }
        grouped.setdefault(kernel_name, []).append(entry)

    summaries: List[Dict[str, Any]] = []
    for kname, launches in grouped.items():
        durs = [e["duration_seconds"] for e in launches if e["duration_seconds"] is not None]
        bws = [e["achieved_dram_bw_gb_s"] for e in launches if e["achieved_dram_bw_gb_s"] is not None]
        gflops = [e["achieved_gflops"] for e in launches if e["achieved_gflops"] is not None]
        ais = [
            e["arithmetic_intensity_flop_per_byte"]
            for e in launches
            if e["arithmetic_intensity_flop_per_byte"] is not None
        ]
        summaries.append(
            {
                "kernel_name": kname,
                "invocation_count": len(launches),
                "total_duration_seconds": sum(durs) if durs else None,
                "mean_duration_us": (sum(durs) / len(durs)) * 1e6 if durs else None,
                "mean_dram_bw_gb_s": (sum(bws) / len(bws)) if bws else None,
                "mean_gflops": (sum(gflops) / len(gflops)) if gflops else None,
                "mean_arithmetic_intensity": (sum(ais) / len(ais)) if ais else None,
                "launches": launches,
            }
        )

    return {
        "schema": KERNEL_TELEMETRY_SCHEMA,
        "status": "measured" if summaries else "unavailable",
        "reason": "" if summaries else "no_matching_kernel_rows",
        "captured_utc": utc_now_iso(),
        "kernel_count": len(summaries),
        "kernels": summaries,
    }


def parse_nsys_stats_csv_sections(stats_text: str) -> Dict[str, Any]:
    """Parse ``nsys stats --format csv`` output covering CUDA API, kernels, memcpy, and UVM."""
    sections: Dict[str, List[Dict[str, str]]] = {}
    current_name: str | None = None
    buffer: List[str] = []

    def _flush() -> None:
        if current_name and buffer:
            rows = list(csv.DictReader(io.StringIO("\n".join(buffer))))
            sections[current_name] = rows

    for raw_line in stats_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_sec = re.match(r"^(?:\[|==+\s*)([A-Za-z0-9_.\-/ ]+?)(?:\]|\s*==+)$", line)
        if m_sec and "," not in line:
            _flush()
            current_name = m_sec.group(1).strip().lower().replace(" ", "_")
            buffer = []
            continue
        if current_name is None:
            current_name = "default"
        buffer.append(line)
    _flush()

    transfer_summary: Dict[str, Dict[str, Any]] = {}
    sync_summary: Dict[str, Dict[str, Any]] = {}
    uvm_summary: List[Dict[str, str]] = []
    kernel_summary: List[Dict[str, str]] = []

    for sec_name, rows in sections.items():
        if "mem_time" in sec_name or "memcpy" in sec_name or "gpu_mem" in sec_name:
            for r in rows:
                op = (r.get("Operation") or r.get("Name") or "unknown").strip()
                transfer_summary[op] = {
                    "count": _parse_numeric_str(r.get("Count") or r.get("Instances") or ""),
                    "total_time_ns": _parse_numeric_str(r.get("Total Time (ns)") or ""),
                    "avg_ns": _parse_numeric_str(r.get("Avg (ns)") or ""),
                    "total_mb": _parse_numeric_str(r.get("Total (MB)") or ""),
                }
        elif "cuda_api" in sec_name or "api_sum" in sec_name:
            for r in rows:
                api_name = (r.get("Name") or "").strip()
                if any(
                    tok in api_name
                    for tok in (
                        "Synchronize",
                        "Graph",
                        "Launch",
                        "Malloc",
                        "Free",
                        "Memcpy",
                    )
                ):
                    sync_summary[api_name] = {
                        "num_calls": _parse_numeric_str(r.get("Num Calls") or r.get("Calls") or ""),
                        "total_time_ns": _parse_numeric_str(r.get("Total Time (ns)") or ""),
                        "avg_ns": _parse_numeric_str(r.get("Avg (ns)") or ""),
                    }
        elif "um_" in sec_name or "uvm" in sec_name or "unified" in sec_name:
            uvm_summary.extend(rows)
        elif "kern" in sec_name:
            kernel_summary.extend(rows)

    return {
        "status": "measured" if sections else "unavailable",
        "reason": "" if sections else "no_nsys_csv_sections_found",
        "sections_parsed": sorted(sections.keys()),
        "transfers": transfer_summary,
        "cuda_api_hotspots": sync_summary,
        "uvm_events": uvm_summary,
        "kernels": kernel_summary,
    }


def compute_roofline_point(
    *,
    kernel_entry: Mapping[str, Any],
    gpu_ref: GpuRooflineReference,
    precision_profile: str,
    measured_sm_clock_mhz: float | None = None,
) -> Dict[str, Any]:
    """Compute an instruction-accurate Roofline point for one profiled kernel launch.

    Selects FP32 vector ALU ceiling vs FP64 ALU ceiling strictly based on the
    kernel's executed FP instruction mix (or declared profile when instructions
    are single-lane). Never applies Tensor Core peaks to GAFIME kernels and
    never invents values when NCU counters are unavailable.
    """
    ceilings = gpu_ref.clock_scaled_ceilings(measured_sm_clock_mhz)
    ai = kernel_entry.get("arithmetic_intensity_flop_per_byte")
    achieved_gflops = kernel_entry.get("achieved_gflops")
    achieved_bw = kernel_entry.get("achieved_dram_bw_gb_s")

    if ai is None or achieved_gflops is None or achieved_bw is None:
        return {
            "kernel_name": kernel_entry.get("kernel_name"),
            "precision_profile": precision_profile,
            "status": "unavailable",
            "reason": "missing_ncu_flops_or_dram_bytes_counters",
            "ceilings": ceilings,
        }

    dominant_lane = kernel_entry.get("dominant_fp_lane")
    if dominant_lane == "fp64" or (dominant_lane == "none" and precision_profile == "fp64"):
        selected_pipe = "fp64_vector_alu"
        compute_ceiling_gflops = ceilings["fp64_vector_peak_tflops"] * 1e3
        ridge_point = ceilings["ridge_point_fp64_flop_per_byte"]
    else:
        selected_pipe = "fp32_vector_alu"
        compute_ceiling_gflops = ceilings["fp32_vector_peak_tflops"] * 1e3
        ridge_point = ceilings["ridge_point_fp32_flop_per_byte"]

    bw_ceiling_gb_s = ceilings["dram_bandwidth_peak_gb_s"]
    bw_bound_gflops = float(ai) * bw_ceiling_gb_s
    attainable_gflops = min(compute_ceiling_gflops, bw_bound_gflops)

    return {
        "kernel_name": kernel_entry.get("kernel_name"),
        "precision_profile": precision_profile,
        "status": "derived",
        "selected_compute_pipe": selected_pipe,
        "ceiling_source": ceilings["ceiling_source"],
        "arithmetic_intensity_flop_per_byte": round(float(ai), 6),
        "ridge_point_flop_per_byte": ridge_point,
        "achieved_gflops": round(float(achieved_gflops), 4),
        "achieved_dram_bw_gb_s": round(float(achieved_bw), 4),
        "compute_ceiling_gflops": round(compute_ceiling_gflops, 3),
        "dram_bw_ceiling_gb_s": bw_ceiling_gb_s,
        "attainable_roofline_gflops": round(attainable_gflops, 3),
        "pct_of_compute_ceiling": round((float(achieved_gflops) / compute_ceiling_gflops) * 100.0, 2)
        if compute_ceiling_gflops > 0
        else None,
        "pct_of_dram_bw_ceiling": round((float(achieved_bw) / bw_ceiling_gb_s) * 100.0, 2)
        if bw_ceiling_gb_s > 0
        else None,
        "pct_of_attainable_roofline": round((float(achieved_gflops) / attainable_gflops) * 100.0, 2)
        if attainable_gflops > 0
        else None,
        "fp32_flops": kernel_entry.get("fp32_flops"),
        "fp64_flops": kernel_entry.get("fp64_flops"),
        "dram_bytes_total": kernel_entry.get("dram_bytes_total"),
        "note": (
            "Objective roofline coordinates derived from measured counters; "
            "mixed-profile kernels execute both fp32 pointwise and fp64 reduction "
            "instructions, so inspect fp32_flops vs fp64_flops directly."
        ),
    }


def estimate_compute_units(
    wall_seconds: float,
    *,
    cu_per_hour: float | None,
    rate_source: str = "unverified_user_estimate",
) -> Dict[str, Any]:
    """Return explicitly labeled Compute Unit cost estimate (never claimed as billing truth)."""
    if cu_per_hour is None or cu_per_hour <= 0 or wall_seconds < 0:
        return unavailable_metric(
            "compute_units",
            reason="cu_per_hour_rate_not_provided",
            source=rate_source,
        )
    estimated_cu = (float(wall_seconds) / 3600.0) * float(cu_per_hour)
    return {
        "value": round(estimated_cu, 6),
        "unit": "compute_units",
        "status": "estimated",
        "source": rate_source,
        "assumed_cu_per_hour": float(cu_per_hour),
        "wall_seconds": round(float(wall_seconds), 4),
    }


def parse_gpu_telemetry_sample_line(line: str) -> Dict[str, float | None]:
    """Parse one CSV line from ``nvidia-smi`` dynamic telemetry polling."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 7:
        raise ValueError(f"Expected 7 telemetry columns, got {len(parts)}: {line!r}")
    return {
        "power_draw_w": _parse_numeric_str(parts[0]),
        "clock_sm_mhz": _parse_numeric_str(parts[1]),
        "clock_mem_mhz": _parse_numeric_str(parts[2]),
        "temp_c": _parse_numeric_str(parts[3]),
        "util_gpu_pct": _parse_numeric_str(parts[4]),
        "util_mem_pct": _parse_numeric_str(parts[5]),
        "mem_used_mib": _parse_numeric_str(parts[6]),
    }


class GpuTelemetrySampler:
    """Lightweight background NVIDIA telemetry poller for energy, clocks, thermals, and VRAM."""

    QUERY = (
        "power.draw,clocks.current.sm,clocks.current.memory,"
        "temperature.gpu,utilization.gpu,utilization.memory,memory.used"
    )

    def __init__(
        self,
        *,
        interval_s: float = 0.15,
        reader_fn: Callable[[], Dict[str, float | None]] | None = None,
    ) -> None:
        self.interval_s = max(0.02, float(interval_s))
        self._reader_fn = reader_fn or self._default_nvidia_smi_reader
        self._samples: List[Tuple[float, Dict[str, float | None]]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._errors: List[str] = []
        self._t_start: float | None = None
        self._t_end: float | None = None

    def _default_nvidia_smi_reader(self) -> Dict[str, float | None]:
        if not shutil.which("nvidia-smi"):
            raise RuntimeError("nvidia-smi_not_found")
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        ).strip()
        return parse_gpu_telemetry_sample_line(out.splitlines()[0])

    def _poll_once(self) -> bool:
        try:
            sample = self._reader_fn()
            self._samples.append((time.monotonic(), sample))
            return True
        except Exception as exc:
            self._errors.append(f"{type(exc).__name__}: {exc}")
            return False

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self._poll_once():
                break
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._samples.clear()
        self._errors.clear()
        self._stop.clear()
        self._t_start = time.monotonic()
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._t_end = time.monotonic()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._poll_once()
        return self.summarize()

    def summarize(self) -> Dict[str, Any]:
        t0 = self._t_start or 0.0
        t1 = self._t_end or (t0 + 1e-6)
        if t1 <= t0:
            t1 = t0 + 1e-6

        power_pts = [
            (ts, float(s["power_draw_w"]))
            for ts, s in self._samples
            if s.get("power_draw_w") is not None
        ]
        energy = trapezoidal_energy_joules(power_pts, t0, t1)

        def _series_summary(key: str, unit: str) -> Dict[str, Any]:
            vals = [float(s[key]) for _, s in self._samples if s.get(key) is not None]
            if not vals:
                return unavailable_metric(
                    unit,
                    reason=self._errors[0] if self._errors else f"{key}_not_reported",
                    source="nvidia-smi",
                )
            return {
                "status": "measured",
                "unit": unit,
                "source": "nvidia-smi",
                "count": len(vals),
                "min": round(min(vals), 3),
                "mean": round(sum(vals) / len(vals), 3),
                "max": round(max(vals), 3),
            }

        return {
            "sample_count": len(self._samples),
            "window_seconds": round(t1 - t0, 4),
            "energy": energy,
            "clock_sm_mhz": _series_summary("clock_sm_mhz", "MHz"),
            "clock_mem_mhz": _series_summary("clock_mem_mhz", "MHz"),
            "temp_c": _series_summary("temp_c", "C"),
            "util_gpu_pct": _series_summary("util_gpu_pct", "%"),
            "util_mem_pct": _series_summary("util_mem_pct", "%"),
            "mem_used_mib": _series_summary("mem_used_mib", "MiB"),
            "errors": self._errors[:5],
        }
