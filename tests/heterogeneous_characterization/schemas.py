"""Canonical JSON schemas and strict validators for heterogeneous GAFIME evidence.

Schemas are deliberately platform-neutral so evidence collected across:
- Google Colab NVIDIA GPUs (T4, L4, A100, H100, RTX PRO 6000 Blackwell G4)
- Google Colab CPU/Core allocations
- Local physical CPU/Core workstations
- Local AMD Radeon UMA / discrete ROCm hosts
- Apple Silicon Metal UMA hosts

can be validated, stored, merged, and independently audited by downstream tools
(including Linux Codex CLI) without loss of provenance or conflating disparate
memory architectures or measurement boundaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Sequence


ALLOCATION_SCHEMA = "gafime.heterogeneous-allocation.v1"
EXPERIMENT_RECORD_SCHEMA = "gafime.heterogeneous-experiment-record.v1"
KERNEL_TELEMETRY_SCHEMA = "gafime.heterogeneous-kernel-telemetry.v1"
MEMORY_BEHAVIOR_SCHEMA = "gafime.heterogeneous-memory-behavior.v1"
EVIDENCE_MANIFEST_SCHEMA = "gafime.heterogeneous-evidence-manifest.v1"
CHECKPOINT_STATE_SCHEMA = "gafime.heterogeneous-checkpoint-state.v1"

VALID_STATUSES = frozenset(
    {
        "passed",
        "failed",
        "skipped",
        "unsupported",
        "inconclusive",
        "pending",
        "not_executed",
    }
)

VALID_CAMPAIGN_TRACKS = frozenset(
    {
        "mandatory_stable_qualification",
        "v047_legacy_comparison",
        "v1_only_capabilities",
        "execution_and_scaling",
        "memory_architecture",
        "kernel_characterization",
        "real_world_discovery_and_baselines",
        "generated_families",
        "dl_method_deferred",
    }
)

VALID_EXECUTION_CLASSES = frozenset(
    {
        "unprofiled_timing",
        "profiled_ncu",
        "profiled_nsys",
        "profiled_cupti",
        "static_binary_inspection",
        "correctness_only",
        "predictive_validation",
        "smoke_gate",
    }
)

VALID_HARDWARE_MEMORY_ARCHITECTURES = frozenset(
    {
        "discrete_vram",
        "hardware_uma",
        "host_system_ram",
        "unknown",
    }
)

VALID_ALLOCATION_MODES = frozenset(
    {
        "device_local_cudaMalloc",
        "device_local_hipMalloc",
        "managed_hipMallocManaged",
        "managed_cudaMallocManaged",
        "host_pinned_cudaHostAlloc",
        "host_mapped_zero_copy",
        "shared_uma_mtlStorageModeShared",
        "managed_mtlStorageModeManaged",
        "private_mtlStorageModePrivate",
        "host_system_ram",
        "unknown",
    }
)

VALID_BACKEND_PLATFORMS = frozenset(
    {
        "colab_cuda",
        "colab_cpu",
        "local_cpu",
        "local_cuda",
        "local_rocm_uma",
        "local_rocm_discrete",
        "local_metal_uma",
    }
)

VALID_METRIC_OBSERVATION_STATUSES = frozenset(
    {
        "measured",
        "derived",
        "estimated",
        "unavailable",
        "not_applicable",
    }
)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with explicit timezone offset."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ObservedMetric:
    """Self-describing metric value that never fabricates unavailable telemetry."""

    value: float | int | str | bool | None
    unit: str
    status: str = "measured"
    source: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_METRIC_OBSERVATION_STATUSES:
            raise ValueError(f"Invalid metric status {self.status!r}")
        if self.status == "unavailable" and self.value is not None:
            raise ValueError("Unavailable metric must have value=None")
        if self.status == "unavailable" and not self.reason:
            raise ValueError("Unavailable metric must record a non-empty reason")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def unavailable_metric(unit: str, reason: str, *, source: str = "") -> Dict[str, Any]:
    """Build a canonical unavailable metric entry."""
    return ObservedMetric(
        value=None,
        unit=unit,
        status="unavailable",
        source=source,
        reason=reason,
    ).to_dict()


def measured_metric(
    value: float | int | str | bool,
    unit: str,
    *,
    source: str,
    status: str = "measured",
) -> Dict[str, Any]:
    """Build a canonical measured/derived/estimated metric entry."""
    return ObservedMetric(
        value=value,
        unit=unit,
        status=status,
        source=source,
    ).to_dict()


@dataclass
class MemoryArchitectureDescriptor:
    """Explicit separation between hardware UMA, CUDA UVA, Managed Memory, and Discrete VRAM.

    Never conflate CUDA Unified Virtual Addressing (``unifiedAddressing == 1``)
    or CUDA Managed Memory (``cudaMallocManaged``) with physical hardware UMA
    (e.g., Apple Silicon unified LPDDR or AMD APU integrated memory).
    """

    hardware_memory_architecture: str
    actual_allocation_mode: str
    secondary_allocation_modes: List[str] = field(default_factory=list)
    physical_zero_copy: bool = False
    cuda_uva_supported: bool | None = None
    cuda_managed_memory_capable: bool | None = None
    cuda_concurrent_managed_access: bool | None = None
    gafime_device_flags_raw: int | None = None
    gafime_device_flags_notes: str = ""

    def validate(self) -> None:
        if self.hardware_memory_architecture not in VALID_HARDWARE_MEMORY_ARCHITECTURES:
            raise ValueError(
                f"Invalid hardware_memory_architecture: {self.hardware_memory_architecture!r}"
            )
        if self.actual_allocation_mode not in VALID_ALLOCATION_MODES:
            raise ValueError(f"Invalid actual_allocation_mode: {self.actual_allocation_mode!r}")
        if self.hardware_memory_architecture == "discrete_vram" and self.physical_zero_copy:
            raise ValueError(
                "Discrete VRAM allocations must not claim physical hardware zero-copy "
                "unless explicitly using mapped host memory."
            )

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)


def validate_experiment_record(record: Mapping[str, Any]) -> List[str]:
    """Validate one experiment record and return a list of schema violation strings."""
    errors: List[str] = []
    required_top = (
        "schema",
        "experiment_id",
        "track",
        "execution_class",
        "status",
        "recorded_utc",
        "allocation_id",
        "platform_class",
        "variant",
        "backend",
        "workload",
        "provenance",
    )
    for key in required_top:
        if key not in record:
            errors.append(f"missing required key: {key}")

    if record.get("schema") != EXPERIMENT_RECORD_SCHEMA:
        errors.append(f"unexpected schema: {record.get('schema')!r}")
    if record.get("track") not in VALID_CAMPAIGN_TRACKS:
        errors.append(f"invalid track: {record.get('track')!r}")
    if record.get("execution_class") not in VALID_EXECUTION_CLASSES:
        errors.append(f"invalid execution_class: {record.get('execution_class')!r}")
    if record.get("status") not in VALID_STATUSES:
        errors.append(f"invalid status: {record.get('status')!r}")
    if record.get("platform_class") not in VALID_BACKEND_PLATFORMS:
        errors.append(f"invalid platform_class: {record.get('platform_class')!r}")

    # Enforce strict separation between profiler-instrumented runs and clean timing runs.
    exec_cls = record.get("execution_class")
    timing = record.get("timing")
    if isinstance(timing, Mapping):
        claims_clean_perf = bool(timing.get("eligible_for_performance_claims", False))
        if exec_cls in {"profiled_ncu", "profiled_nsys", "profiled_cupti"} and claims_clean_perf:
            errors.append(
                "profiled execution_class cannot set timing.eligible_for_performance_claims=True"
            )

    # Enforce explicit reason on non-passing outcomes.
    if record.get("status") in {"failed", "skipped", "unsupported", "inconclusive"}:
        if not str(record.get("status_reason", "")).strip():
            errors.append(
                f"status={record.get('status')!r} requires a non-empty status_reason"
            )

    # Validate nested memory architecture block if present.
    mem_arch = record.get("memory_architecture")
    if isinstance(mem_arch, Mapping):
        hwa = mem_arch.get("hardware_memory_architecture")
        mode = mem_arch.get("actual_allocation_mode")
        if hwa not in VALID_HARDWARE_MEMORY_ARCHITECTURES:
            errors.append(f"invalid memory_architecture.hardware_memory_architecture: {hwa!r}")
        if mode not in VALID_ALLOCATION_MODES:
            errors.append(f"invalid memory_architecture.actual_allocation_mode: {mode!r}")

    return errors


def validate_evidence_manifest(manifest: Mapping[str, Any]) -> List[str]:
    """Validate a top-level ``EVIDENCE_MANIFEST.json`` document."""
    errors: List[str] = []
    required = (
        "schema",
        "campaign_id",
        "status",
        "execution_started",
        "release_coordinates",
        "tracks",
        "target_allocations",
        "storage_architecture",
        "artifacts",
    )
    for key in required:
        if key not in manifest:
            errors.append(f"missing required manifest key: {key}")

    if manifest.get("schema") != EVIDENCE_MANIFEST_SCHEMA:
        errors.append(f"unexpected manifest schema: {manifest.get('schema')!r}")

    coords = manifest.get("release_coordinates")
    if isinstance(coords, Mapping):
        for field_name in (
            "repository",
            "release_branch",
            "frozen_source_sha",
            "frozen_source_tree",
            "pre_colab_checkpoint_sha",
            "official_build_run_id",
            "frozen_bundle_artifact_id",
            "frozen_bundle_zip_sha256",
        ):
            if field_name not in coords:
                errors.append(f"missing release_coordinates.{field_name}")
    else:
        errors.append("release_coordinates must be an object")

    allocations = manifest.get("target_allocations")
    if not isinstance(allocations, Sequence) or isinstance(allocations, (str, bytes)):
        errors.append("target_allocations must be a list")
    else:
        seen_ids: set[str] = set()
        for idx, alloc in enumerate(allocations):
            if not isinstance(alloc, Mapping):
                errors.append(f"target_allocations[{idx}] must be an object")
                continue
            aid = alloc.get("slot_id")
            if not aid or aid in seen_ids:
                errors.append(f"invalid or duplicate slot_id at target_allocations[{idx}]: {aid!r}")
            else:
                seen_ids.add(str(aid))
            if alloc.get("platform_class") not in VALID_BACKEND_PLATFORMS:
                errors.append(
                    f"invalid platform_class in slot {aid!r}: {alloc.get('platform_class')!r}"
                )
            if alloc.get("status") not in VALID_STATUSES:
                errors.append(f"invalid status in slot {aid!r}: {alloc.get('status')!r}")

    return errors


def validate_campaign_config(config: Mapping[str, Any]) -> List[str]:
    """Validate the canonical campaign configuration JSON."""
    errors: List[str] = []
    for key in (
        "schema",
        "campaign_id",
        "release_version",
        "drive_root_relative",
        "local_scratch_root",
        "hardware_profiles",
        "tracks",
        "statistical_policy",
    ):
        if key not in config:
            errors.append(f"missing config key: {key}")

    profiles = config.get("hardware_profiles")
    if not isinstance(profiles, Mapping) or not profiles:
        errors.append("hardware_profiles must be a non-empty mapping")
    else:
        for name, prof in profiles.items():
            if not isinstance(prof, Mapping):
                errors.append(f"hardware_profiles.{name} must be an object")
                continue
            for pkey in ("platform_class", "memory_architecture", "max_vram_tier_gb"):
                if pkey not in prof:
                    errors.append(f"hardware_profiles.{name} missing {pkey}")
            if prof.get("platform_class") not in VALID_BACKEND_PLATFORMS:
                errors.append(
                    f"hardware_profiles.{name} invalid platform_class: {prof.get('platform_class')!r}"
                )
            if prof.get("memory_architecture") not in VALID_HARDWARE_MEMORY_ARCHITECTURES:
                errors.append(
                    f"hardware_profiles.{name} invalid memory_architecture: "
                    f"{prof.get('memory_architecture')!r}"
                )

    stat_policy = config.get("statistical_policy")
    if isinstance(stat_policy, Mapping):
        if int(stat_policy.get("regression_investigate_pct", 0)) != 1:
            errors.append("statistical_policy.regression_investigate_pct must be 1 (GAFIME contract)")
        if int(stat_policy.get("regression_blocking_pct", 0)) != 3:
            errors.append("statistical_policy.regression_blocking_pct must be 3 (GAFIME contract)")
    else:
        errors.append("statistical_policy must be an object")

    return errors
