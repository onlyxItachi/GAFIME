"""Exact wrappers and command builders for GAFIME's mandatory release harnesses.

Strict governance rule:
- Reuses ``tests/release_measure/`` scripts directly from the detached frozen
  source checkout (``06d82a4082e96f0821abe0e323ea91f4c7ee6744``).
- Preserves ALL existing validation rules, numerical tolerances, claim gates,
  and profile-order controls without weakening or rewriting them.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from .process_safety import atomic_write_json
from .release_pins import wheel_pair_for_cpython_tag


PERF08_DATASETS: Tuple[str, ...] = (
    "sklearn_friedman1_32768x24.npz",
    "openml_cpu_act_197.npz",
    "openml_house_16h_574.npz",
)


@dataclass(frozen=True)
class GateCommand:
    """One reproducible invocation of an official GAFIME release harness."""

    gate_id: str
    track: str
    execution_class: str
    description: str
    cmd: List[str]
    expected_output_path: str | None = None
    capture_stdout_to_output: bool = False
    requires_gpu: bool = False
    timeout_s: float = 1800.0
    notes: str = ""


def write_uncollected_native_evidence_manifest(path: Path) -> Path:
    """Write the exact canonical E2E-only ``native-evidence.json`` accepted by ``perf_13``."""
    atomic_write_json(
        path,
        {
            "schema": "gafime.precision-profile-native-evidence.v1",
            "status": "not_collected",
            "arithmetic_claims_valid": False,
            "artifacts": [],
        },
    )
    return path


def build_mandatory_stable_gate_commands(
    *,
    v1_python: Path,
    source_root: Path,
    bundle_dir: Path,
    out_dir: Path,
    cpython_tag: str = "cp312",
    cuda_so_path: Path | None = None,
    has_gpu: bool = True,
    split_perf13_by_backend: bool = True,
    perf13_order_repetitions: int = 5,
    cold_repetitions: int = 30,
) -> List[GateCommand]:
    """Build the exact mandatory Stable qualification commands from ``colab.md``."""
    suite = Path(source_root) / "tests" / "release_measure"
    core_pin, cuda_pin = wheel_pair_for_cpython_tag(cpython_tag, backend="cuda")
    core_whl = Path(bundle_dir) / core_pin.filename
    cuda_whl = Path(bundle_dir) / cuda_pin.filename
    native_evidence = Path(out_dir) / "native-evidence.json"
    py = str(v1_python)

    gates: List[GateCommand] = [
        GateCommand(
            gate_id="gate_installed_wheel_smoke",
            track="mandatory_stable_qualification",
            execution_class="smoke_gate",
            description="Official installed Core wheel smoke (PyO3, Arrow ingest, fp32/mixed/fp64, parity).",
            cmd=[py, str(suite / "installed_wheel_smoke.py"), "--source-root", str(source_root)],
            expected_output_path=str(Path(out_dir) / "core-smoke.log"),
            capture_stdout_to_output=True,
            requires_gpu=False,
            timeout_s=300.0,
        ),
    ]

    if has_gpu:
        gates.extend(
            [
                GateCommand(
                    gate_id="gate_installed_payload_smoke_cuda",
                    track="mandatory_stable_qualification",
                    execution_class="smoke_gate",
                    description="Official installed CUDA payload smoke with physical execution of fp32/mixed/fp64.",
                    cmd=[
                        py,
                        str(suite / "installed_payload_smoke.py"),
                        "--backend",
                        "cuda",
                        "--source-root",
                        str(source_root),
                        "--execute-profiles",
                    ],
                    expected_output_path=str(Path(out_dir) / "cuda-smoke.log"),
                    capture_stdout_to_output=True,
                    requires_gpu=True,
                    timeout_s=300.0,
                ),
                GateCommand(
                    gate_id="gate_precision_01_core_cuda_parity",
                    track="mandatory_stable_qualification",
                    execution_class="correctness_only",
                    description="Official 18-comparison Core vs CUDA numerical parity across fp32, mixed, fp64.",
                    cmd=[
                        py,
                        str(suite / "precision_01_end_to_end_profiles.py"),
                        "--backend",
                        "core",
                        "--backend",
                        "cuda",
                    ],
                    expected_output_path=str(Path(out_dir) / "precision-core-cuda.json"),
                    capture_stdout_to_output=True,
                    requires_gpu=True,
                    timeout_s=600.0,
                ),
                GateCommand(
                    gate_id="gate_cold_lifecycle_cuda",
                    track="mandatory_stable_qualification",
                    execution_class="unprofiled_timing",
                    description="Official 30-repetition fresh-process canonical ABI cold lifecycle on CUDA.",
                    cmd=[
                        py,
                        str(suite / "cold_lifecycle.py"),
                        "--backend",
                        "cuda",
                        "--payload",
                        str(cuda_so_path or "<RESOLVED_LIBGAFIME_CUDA_SO>"),
                        "--wheel",
                        str(cuda_whl),
                        "--source-root",
                        str(source_root),
                        "--profile",
                        "fp32,mixed,fp64",
                        "--repetitions",
                        str(int(cold_repetitions)),
                        "--output",
                        str(Path(out_dir) / "cuda-cold.json"),
                    ],
                    expected_output_path=str(Path(out_dir) / "cuda-cold.json"),
                    requires_gpu=True,
                    timeout_s=1800.0,
                ),
                GateCommand(
                    gate_id="gate_graph_01_replay_parity_cuda",
                    track="mandatory_stable_qualification",
                    execution_class="correctness_only",
                    description="Official CUDA Graph capture/replay numerical & diagnostics parity gate.",
                    cmd=[py, str(suite / "graph_01_replay_parity.py")],
                    expected_output_path=str(Path(out_dir) / "graph-01-parity.log"),
                    capture_stdout_to_output=True,
                    requires_gpu=True,
                    timeout_s=300.0,
                ),
                GateCommand(
                    gate_id="gate_gpu_static_kernel_report_cuda",
                    track="kernel_characterization",
                    execution_class="static_binary_inspection",
                    description="Static SASS/cubin inspection of frozen libgafime_cuda.so (registers, spills, precision routes, top-k).",
                    cmd=[
                        py,
                        str(suite / "gpu_static_kernel_report.py"),
                        "--cuda-lib",
                        str(cuda_so_path or "<RESOLVED_LIBGAFIME_CUDA_SO>"),
                        "--require-template-matrix",
                        "--require-precision-profiles",
                        "--require-topk-split",
                        "--require-no-spills",
                    ],
                    expected_output_path=str(Path(out_dir) / "gpu-static-kernel-report.log"),
                    capture_stdout_to_output=True,
                    requires_gpu=False,
                    timeout_s=300.0,
                ),
            ]
        )

    # perf_13_precision_profiles: split per backend by default (per colab.md guidance)
    # so a long Core+CUDA combined matrix does not outlast a Colab allocation.
    if split_perf13_by_backend:
        if has_gpu:
            gates.append(
                GateCommand(
                    gate_id="gate_perf_13_cuda_public",
                    track="mandatory_stable_qualification",
                    execution_class="unprofiled_timing",
                    description="Official perf_13 public end-to-end precision profile timing on CUDA (all 6 profile orders).",
                    cmd=[
                        py,
                        str(suite / "perf_13_precision_profiles.py"),
                        "--source-root",
                        f"current={source_root}",
                        "--wheel",
                        f"current={core_whl}",
                        "--wheel",
                        f"current={cuda_whl}",
                        "--native-evidence",
                        str(native_evidence),
                        "--backend",
                        "cuda",
                        "--profile",
                        "fp32,mixed,fp64",
                        "--order-repetitions",
                        str(int(perf13_order_repetitions)),
                        "--workload",
                        "release",
                        "--input-policy",
                        "common-f64,native",
                        "--output",
                        str(Path(out_dir) / "cuda-public-perf13.json"),
                    ],
                    expected_output_path=str(Path(out_dir) / "cuda-public-perf13.json"),
                    requires_gpu=True,
                    timeout_s=3600.0,
                )
            )
        gates.append(
            GateCommand(
                gate_id="gate_perf_13_core_public",
                track="mandatory_stable_qualification",
                execution_class="unprofiled_timing",
                description="Official perf_13 public end-to-end precision profile timing on Core (supplemental on Colab CPU).",
                cmd=[
                    py,
                    str(suite / "perf_13_precision_profiles.py"),
                    "--source-root",
                    f"current={source_root}",
                    "--wheel",
                    f"current={core_whl}",
                    *(["--wheel", f"current={cuda_whl}"] if has_gpu else []),
                    "--native-evidence",
                    str(native_evidence),
                    "--backend",
                    "core",
                    "--profile",
                    "fp32,mixed,fp64",
                    "--order-repetitions",
                    str(int(perf13_order_repetitions)),
                    "--workload",
                    "release",
                    "--input-policy",
                    "common-f64,native",
                    "--output",
                    str(Path(out_dir) / "core-public-perf13.json"),
                ],
                expected_output_path=str(Path(out_dir) / "core-public-perf13.json"),
                requires_gpu=False,
                timeout_s=3600.0,
                notes="Generic Colab CPU results are supplemental and do not replace formal gafime-core-stable runner qualification.",
            )
        )
    else:
        gates.append(
            GateCommand(
                gate_id="gate_perf_13_core_cuda_public",
                track="mandatory_stable_qualification",
                execution_class="unprofiled_timing",
                description="Combined Core+CUDA perf_13 public precision profile suite.",
                cmd=[
                    py,
                    str(suite / "perf_13_precision_profiles.py"),
                    "--source-root",
                    f"current={source_root}",
                    "--wheel",
                    f"current={core_whl}",
                    *(["--wheel", f"current={cuda_whl}"] if has_gpu else []),
                    "--native-evidence",
                    str(native_evidence),
                    "--backend",
                    "core",
                    *(["--backend", "cuda"] if has_gpu else []),
                    "--profile",
                    "fp32,mixed,fp64",
                    "--order-repetitions",
                    str(int(perf13_order_repetitions)),
                    "--workload",
                    "release",
                    "--input-policy",
                    "common-f64,native",
                    "--output",
                    str(Path(out_dir) / "core-cuda-public-perf13.json"),
                ],
                expected_output_path=str(Path(out_dir) / "core-cuda-public-perf13.json"),
                requires_gpu=has_gpu,
                timeout_s=5400.0,
            )
        )

    return gates


def build_perf14_ingest_commands(
    *,
    v1_python: Path,
    source_root: Path,
    bundle_dir: Path,
    out_dir: Path,
    cpython_tag: str = "cp312",
    source_sha: str = "06d82a4082e96f0821abe0e323ea91f4c7ee6744",
) -> List[GateCommand]:
    """Build official ``perf_14`` public file-ingestion, parser-control, and budget commands."""
    suite = Path(source_root) / "tests" / "release_measure"
    core_pin, _ = wheel_pair_for_cpython_tag(cpython_tag, backend="cuda")
    core_whl = Path(bundle_dir) / core_pin.filename
    ingest_dir = Path(out_dir) / "perf14"
    py = str(v1_python)

    return [
        GateCommand(
            gate_id="gate_perf_14_public_ingest",
            track="mandatory_stable_qualification",
            execution_class="unprofiled_timing",
            description="Official perf_14 CSV/Parquet/IPC public ingestion latency and fresh-process RSS gate.",
            cmd=[
                py,
                str(suite / "perf_14_public_ingest.py"),
                "--python",
                f"candidate={py}",
                "--wheel",
                f"candidate={core_whl}",
                "--expected-version",
                "candidate=1.0.0",
                "--source-sha",
                f"candidate={source_sha}",
                "--shape",
                "100000x20",
                "--shape",
                "100000x100",
                "--format",
                "csv,parquet,ipc",
                "--precision",
                "fp32,mixed,fp64",
                "--workflow",
                "light",
                "--cache-state",
                "miss,hit,disabled,target-change",
                "--repeats",
                "3",
                "--output",
                str(ingest_dir / "public"),
            ],
            expected_output_path=str(ingest_dir / "public" / "report.json"),
            requires_gpu=False,
            timeout_s=1800.0,
        ),
        GateCommand(
            gate_id="gate_perf_14_parser_control",
            track="mandatory_stable_qualification",
            execution_class="unprofiled_timing",
            description="Independent Polars parser/projection floor control matched to perf_14 fixtures.",
            cmd=[
                py,
                str(suite / "perf_14_parser_control.py"),
                "--public-report",
                str(ingest_dir / "public" / "report.json"),
                "--output",
                str(ingest_dir / "parser"),
                "--repeats",
                "3",
            ],
            expected_output_path=str(ingest_dir / "parser" / "report.json"),
            requires_gpu=False,
            timeout_s=900.0,
        ),
        GateCommand(
            gate_id="gate_perf_14_ingest_budget",
            track="mandatory_stable_qualification",
            execution_class="correctness_only",
            description="Evaluate reviewed ingest_cost_budget.json against authenticated perf_14 receipts.",
            cmd=[
                py,
                str(suite / "perf_14_ingest_budget.py"),
                "--report",
                str(ingest_dir / "public" / "report.json"),
                "--parser-report",
                str(ingest_dir / "parser" / "report.json"),
                "--budget",
                str(suite / "ingest_cost_budget.json"),
                "--variant",
                "candidate",
                "--output",
                str(ingest_dir / "cost-verdict.json"),
            ],
            expected_output_path=str(ingest_dir / "cost-verdict.json"),
            requires_gpu=False,
            timeout_s=120.0,
        ),
    ]


def build_v047_ab_commands(
    *,
    v047_python: Path,
    v1_python: Path,
    source_root: Path,
    fixtures_dir: Path,
    out_dir: Path,
    backends: Sequence[str] = ("cuda", "core"),
    workers_per_variant: int = 3,
    repeats_per_worker: int = 5,
    input_format: str = "lists",
) -> List[GateCommand]:
    """Build exact rotated-order A/B + B/A ``perf_08_v047_distribution_ab.py`` commands.

    Preserves ``colab.md`` rules:
    - Equivalent comparison restricted strictly to ``pearson`` and ``r2``.
    - 3 fresh workers per variant with rotated process order across blocks.
    - Separate cache-disabled (``--cache-size 0``) and compiled candidate lanes.
    - Aggregates all workers per variant, then compares baseline vs candidate.
    """
    script = str(Path(source_root) / "tests" / "release_measure" / "perf_08_v047_distribution_ab.py")
    ab_dir = Path(out_dir) / "v047_ab"

    cmds: List[GateCommand] = [
        GateCommand(
            gate_id="v047_ab_prepare_fixtures",
            track="v047_legacy_comparison",
            execution_class="correctness_only",
            description="Prepare shared OpenML/Friedman .npz fixtures before timed A/B workers start.",
            cmd=[str(v047_python), script, "prepare", "--output-dir", str(fixtures_dir)],
            expected_output_path=str(Path(fixtures_dir) / "manifest.json"),
            requires_gpu=False,
            timeout_s=300.0,
        )
    ]

    for backend in backends:
        needs_gpu = backend in {"cuda", "rocm", "metal"}
        for ds_filename in PERF08_DATASETS:
            ds_stem = Path(ds_filename).stem
            ds_path = str(Path(fixtures_dir) / ds_filename)
            v047_jsons: List[str] = []
            v1_cache_on_jsons: List[str] = []
            v1_cache_off_jsons: List[str] = []

            for w_idx in range(workers_per_variant):
                # Rotate variant order across worker rounds to detect drift / thermal bias.
                variants_in_round = [
                    ("v047", v047_python, [], v047_jsons),
                    ("v1_compiled", v1_python, ["--include-compiled"], v1_cache_on_jsons),
                    (
                        "v1_nocache",
                        v1_python,
                        ["--cache-size", "0", "--include-compiled"],
                        v1_cache_off_jsons,
                    ),
                ]
                rotation = w_idx % len(variants_in_round)
                ordered = variants_in_round[rotation:] + variants_in_round[:rotation]
                for v_name, py_bin, extra_flags, collector in ordered:
                    worker_out = str(ab_dir / backend / ds_stem / f"{v_name}_w{w_idx}.json")
                    collector.append(worker_out)
                    cmds.append(
                        GateCommand(
                            gate_id=f"v047_ab__{backend}__{ds_stem}__{v_name}__w{w_idx}",
                            track="v047_legacy_comparison",
                            execution_class="unprofiled_timing",
                            description=(
                                f"Fresh worker {w_idx} ({v_name}) on {ds_stem} [{backend}, "
                                f"input={input_format}, pearson+r2, arity<=3]."
                            ),
                            cmd=[
                                str(py_bin),
                                script,
                                "worker",
                                "--dataset",
                                ds_path,
                                "--backend",
                                backend,
                                "--metrics",
                                "pearson",
                                "r2",
                                "--input-format",
                                input_format,
                                "--max-arity",
                                "3",
                                "--repeats",
                                str(int(repeats_per_worker)),
                                *extra_flags,
                                "--output",
                                worker_out,
                            ],
                            expected_output_path=worker_out,
                            requires_gpu=needs_gpu,
                            timeout_s=600.0,
                        )
                    )

            for agg_name, inputs in (
                ("v047", v047_jsons),
                ("v1_compiled", v1_cache_on_jsons),
                ("v1_nocache", v1_cache_off_jsons),
            ):
                agg_out = str(ab_dir / backend / ds_stem / f"aggregate_{agg_name}.json")
                cmds.append(
                    GateCommand(
                        gate_id=f"v047_ab_agg__{backend}__{ds_stem}__{agg_name}",
                        track="v047_legacy_comparison",
                        execution_class="correctness_only",
                        description=f"Aggregate {workers_per_variant} workers for {agg_name} on {ds_stem} [{backend}].",
                        cmd=[str(v1_python), script, "aggregate", "--inputs", *inputs, "--output", agg_out],
                        expected_output_path=agg_out,
                        requires_gpu=False,
                        timeout_s=60.0,
                    )
                )

            for cand_name in ("v1_compiled", "v1_nocache"):
                cmp_out = str(ab_dir / backend / ds_stem / f"compare_v047_vs_{cand_name}.json")
                cmds.append(
                    GateCommand(
                        gate_id=f"v047_ab_cmp__{backend}__{ds_stem}__v047_vs_{cand_name}",
                        track="v047_legacy_comparison",
                        execution_class="correctness_only",
                        description=f"Compare v0.4.7 baseline vs {cand_name} on {ds_stem} [{backend}].",
                        cmd=[
                            str(v1_python),
                            script,
                            "compare",
                            "--baseline",
                            str(ab_dir / backend / ds_stem / "aggregate_v047.json"),
                            "--candidate",
                            str(ab_dir / backend / ds_stem / f"aggregate_{cand_name}.json"),
                            "--output",
                            cmp_out,
                        ],
                        expected_output_path=cmp_out,
                        requires_gpu=False,
                        timeout_s=60.0,
                    )
                )

    return cmds


def inspect_perf13_claim_flags(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract and audit mandatory ``perf_13`` claim-validity booleans."""
    return {
        "valid_for_e2e_performance_claims": bool(
            report.get("valid_for_e2e_performance_claims", False)
        ),
        "valid_for_comparative_performance_claims": bool(
            report.get("valid_for_comparative_performance_claims", False)
        ),
        "valid_for_arithmetic_claims": bool(
            report.get("valid_for_arithmetic_claims", False)
        ),
        "claim_failures": list(report.get("claim_failures") or []),
    }
