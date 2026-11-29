"""Dynamic hardware inventory, memory-architecture classification, and Roofline specs.

Critical invariants:
1. Never assume two Colab allocations with the same GPU name have identical host
   CPU, RAM, driver, CUDA runtime, or hardware counter permissions. Always probe
   dynamically at allocation start.
2. Strictly distinguish physical hardware UMA (Apple Silicon unified LPDDR, AMD
   APU integrated memory) from discrete VRAM GPUs that merely support CUDA UVA
   (``unifiedAddressing == 1``) or CUDA Managed Memory (``managedMemory == 1``).
3. Roofline compute ceilings MUST match the kernel's actual executed precision
   and instruction pipes (non-tensor FP32 vector ALU vs non-tensor FP64 ALU),
   NEVER misleading Tensor Core FP16/FP8/FP4 peaks for GAFIME's scalar/vector
   reduction kernels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .schemas import (
    ALLOCATION_SCHEMA,
    MemoryArchitectureDescriptor,
    utc_now_iso,
)


@dataclass(frozen=True)
class GpuRooflineReference:
    """Reference non-tensor ALU & DRAM bandwidth ceilings for Roofline analysis.

    All compute peaks here are strictly **non-tensor CUDA/Stream-Core FMA peaks**
    (2 FLOPs/cycle per FMA lane) matching GAFIME's actual ``precision_kernels.cu``
    and ``v0.4.7`` CUDA instructions. Tensor Core peaks are explicitly excluded
    from GAFIME v1.0.0 ceilings because GAFIME does not execute WMMA/WGMMA/TCGEN05.
    """

    profile_key: str
    display_name: str
    vendor: str
    architecture: str
    compute_capability: str
    memory_architecture: str
    memory_type: str
    nominal_vram_gb: float
    nominal_dram_bw_gb_s: float
    sm_count: int
    fp32_fma_per_sm_per_clock: int
    fp64_fma_per_sm_per_clock: int
    nominal_boost_clock_mhz: float
    nominal_fp32_tflops: float
    nominal_fp64_tflops: float
    fp64_to_fp32_ratio: str
    tdp_watts: float | None = None
    notes: str = ""

    def clock_scaled_ceilings(self, measured_sm_clock_mhz: float | None) -> Dict[str, Any]:
        """Compute FP32 & FP64 ceilings from measured SM clock when available."""
        if measured_sm_clock_mhz is not None and measured_sm_clock_mhz > 0:
            clock_hz = measured_sm_clock_mhz * 1e6
            fp32_tflops = (self.sm_count * self.fp32_fma_per_sm_per_clock * 2.0 * clock_hz) / 1e12
            fp64_tflops = (self.sm_count * self.fp64_fma_per_sm_per_clock * 2.0 * clock_hz) / 1e12
            return {
                "ceiling_source": "measured_sm_clock_x_arch_alu_width",
                "clock_mhz_used": measured_sm_clock_mhz,
                "fp32_vector_peak_tflops": round(fp32_tflops, 4),
                "fp64_vector_peak_tflops": round(fp64_tflops, 4),
                "dram_bandwidth_peak_gb_s": self.nominal_dram_bw_gb_s,
                "ridge_point_fp32_flop_per_byte": round(
                    (fp32_tflops * 1e3) / self.nominal_dram_bw_gb_s, 3
                ),
                "ridge_point_fp64_flop_per_byte": round(
                    (fp64_tflops * 1e3) / self.nominal_dram_bw_gb_s, 3
                ),
            }
        return {
            "ceiling_source": "nominal_architecture_spec",
            "clock_mhz_used": self.nominal_boost_clock_mhz,
            "fp32_vector_peak_tflops": self.nominal_fp32_tflops,
            "fp64_vector_peak_tflops": self.nominal_fp64_tflops,
            "dram_bandwidth_peak_gb_s": self.nominal_dram_bw_gb_s,
            "ridge_point_fp32_flop_per_byte": round(
                (self.nominal_fp32_tflops * 1e3) / self.nominal_dram_bw_gb_s, 3
            ),
            "ridge_point_fp64_flop_per_byte": round(
                (self.nominal_fp64_tflops * 1e3) / self.nominal_dram_bw_gb_s, 3
            ),
        }


# Verified non-tensor hardware reference catalog for target Colab + local devices.
GPU_ROOFLINE_CATALOG: Mapping[str, GpuRooflineReference] = {
    "nvidia_t4": GpuRooflineReference(
        profile_key="nvidia_t4",
        display_name="NVIDIA Tesla T4",
        vendor="nvidia",
        architecture="Turing",
        compute_capability="7.5",
        memory_architecture="discrete_vram",
        memory_type="GDDR6",
        nominal_vram_gb=16.0,
        nominal_dram_bw_gb_s=320.0,
        sm_count=40,
        fp32_fma_per_sm_per_clock=64,
        fp64_fma_per_sm_per_clock=2,
        nominal_boost_clock_mhz=1590.0,
        nominal_fp32_tflops=8.14,
        nominal_fp64_tflops=0.254,
        fp64_to_fp32_ratio="1:32",
        tdp_watts=70.0,
        notes="Pre-Ampere launch policy uses 128 threads/block in GAFIME v1.0.0; 1:32 FP64 pipe.",
    ),
    "nvidia_l4": GpuRooflineReference(
        profile_key="nvidia_l4",
        display_name="NVIDIA L4",
        vendor="nvidia",
        architecture="Ada Lovelace",
        compute_capability="8.9",
        memory_architecture="discrete_vram",
        memory_type="GDDR6 ECC",
        nominal_vram_gb=24.0,
        nominal_dram_bw_gb_s=300.0,
        sm_count=58,
        fp32_fma_per_sm_per_clock=128,
        fp64_fma_per_sm_per_clock=2,
        nominal_boost_clock_mhz=2040.0,
        nominal_fp32_tflops=30.29,
        nominal_fp64_tflops=0.473,
        fp64_to_fp32_ratio="1:64",
        tdp_watts=72.0,
        notes="Large 48 MiB L2 cache relative to 300 GB/s GDDR6; 1:64 FP64 pipe strongly shapes mixed/fp64 roofline.",
    ),
    "nvidia_a100_40gb": GpuRooflineReference(
        profile_key="nvidia_a100_40gb",
        display_name="NVIDIA A100-SXM4-40GB",
        vendor="nvidia",
        architecture="Ampere",
        compute_capability="8.0",
        memory_architecture="discrete_vram",
        memory_type="HBM2e",
        nominal_vram_gb=40.0,
        nominal_dram_bw_gb_s=1555.0,
        sm_count=108,
        fp32_fma_per_sm_per_clock=64,
        fp64_fma_per_sm_per_clock=32,
        nominal_boost_clock_mhz=1410.0,
        nominal_fp32_tflops=19.49,
        nominal_fp64_tflops=9.746,
        fp64_to_fp32_ratio="1:2",
        tdp_watts=400.0,
        notes="Full-rate 1:2 datacenter FP64 ALU + HBM2e bandwidth.",
    ),
    "nvidia_a100_80gb": GpuRooflineReference(
        profile_key="nvidia_a100_80gb",
        display_name="NVIDIA A100-SXM4-80GB",
        vendor="nvidia",
        architecture="Ampere",
        compute_capability="8.0",
        memory_architecture="discrete_vram",
        memory_type="HBM2e",
        nominal_vram_gb=80.0,
        nominal_dram_bw_gb_s=2039.0,
        sm_count=108,
        fp32_fma_per_sm_per_clock=64,
        fp64_fma_per_sm_per_clock=32,
        nominal_boost_clock_mhz=1410.0,
        nominal_fp32_tflops=19.49,
        nominal_fp64_tflops=9.746,
        fp64_to_fp32_ratio="1:2",
        tdp_watts=400.0,
        notes="Full-rate 1:2 datacenter FP64 ALU + 2 TB/s HBM2e.",
    ),
    "nvidia_h100_sxm": GpuRooflineReference(
        profile_key="nvidia_h100_sxm",
        display_name="NVIDIA H100 80GB HBM3",
        vendor="nvidia",
        architecture="Hopper",
        compute_capability="9.0",
        memory_architecture="discrete_vram",
        memory_type="HBM3",
        nominal_vram_gb=80.0,
        nominal_dram_bw_gb_s=3350.0,
        sm_count=132,
        fp32_fma_per_sm_per_clock=128,
        fp64_fma_per_sm_per_clock=64,
        nominal_boost_clock_mhz=1980.0,
        nominal_fp32_tflops=66.9,
        nominal_fp64_tflops=33.45,
        fp64_to_fp32_ratio="1:2",
        tdp_watts=700.0,
        notes="Full-rate 1:2 Hopper FP64 ALU + 3.35 TB/s HBM3; high SM count (132) tests small-grid launch saturation.",
    ),
    "nvidia_h100_pcie": GpuRooflineReference(
        profile_key="nvidia_h100_pcie",
        display_name="NVIDIA H100 PCIe",
        vendor="nvidia",
        architecture="Hopper",
        compute_capability="9.0",
        memory_architecture="discrete_vram",
        memory_type="HBM2e",
        nominal_vram_gb=80.0,
        nominal_dram_bw_gb_s=2000.0,
        sm_count=114,
        fp32_fma_per_sm_per_clock=128,
        fp64_fma_per_sm_per_clock=64,
        nominal_boost_clock_mhz=1755.0,
        nominal_fp32_tflops=51.2,
        nominal_fp64_tflops=25.6,
        fp64_to_fp32_ratio="1:2",
        tdp_watts=350.0,
        notes="PCIe Hopper variant with 114 SMs and 2.0 TB/s HBM2e.",
    ),
    "nvidia_rtx_pro_6000_blackwell_g4": GpuRooflineReference(
        profile_key="nvidia_rtx_pro_6000_blackwell_g4",
        display_name="NVIDIA RTX PRO 6000 Blackwell (G4)",
        vendor="nvidia",
        architecture="Blackwell Workstation (GB202)",
        compute_capability="12.0",
        memory_architecture="discrete_vram",
        memory_type="GDDR7 ECC",
        nominal_vram_gb=96.0,
        nominal_dram_bw_gb_s=1792.0,
        sm_count=188,
        fp32_fma_per_sm_per_clock=128,
        fp64_fma_per_sm_per_clock=2,
        nominal_boost_clock_mhz=2617.0,
        nominal_fp32_tflops=125.95,
        nominal_fp64_tflops=1.968,
        fp64_to_fp32_ratio="1:64",
        tdp_watts=600.0,
        notes="Colab G4 flagship (sm_120, 96 GB GDDR7 ECC, 188 SMs); massive FP32 vector peak + 1:64 FP64 ALU ratio.",
    ),
    "amd_radeon_890m_uma": GpuRooflineReference(
        profile_key="amd_radeon_890m_uma",
        display_name="AMD Radeon 890M (gfx1150 UMA)",
        vendor="amd",
        architecture="RDNA 3.5",
        compute_capability="gfx1150",
        memory_architecture="hardware_uma",
        memory_type="Unified LPDDR5X",
        nominal_vram_gb=32.0,
        nominal_dram_bw_gb_s=128.0,
        sm_count=16,
        fp32_fma_per_sm_per_clock=128,
        fp64_fma_per_sm_per_clock=4,
        nominal_boost_clock_mhz=2900.0,
        nominal_fp32_tflops=11.88,
        nominal_fp64_tflops=0.371,
        fp64_to_fp32_ratio="1:32",
        notes="Local physical hardware UMA reference slot for cross-platform ROCm merge.",
    ),
}


def match_gpu_roofline_reference(
    gpu_name: str,
    *,
    vram_mib: int | None = None,
    compute_cap: str | None = None,
) -> Optional[GpuRooflineReference]:
    """Match a detected GPU name/VRAM/compute-cap string to its Roofline reference."""
    low = (gpu_name or "").lower()
    if "rtx pro 6000" in low or ("blackwell" in low and (compute_cap or "").startswith("12.")):
        return GPU_ROOFLINE_CATALOG["nvidia_rtx_pro_6000_blackwell_g4"]
    if "h100" in low:
        if "pcie" in low:
            return GPU_ROOFLINE_CATALOG["nvidia_h100_pcie"]
        return GPU_ROOFLINE_CATALOG["nvidia_h100_sxm"]
    if "a100" in low:
        if vram_mib is not None and vram_mib >= 60_000:
            return GPU_ROOFLINE_CATALOG["nvidia_a100_80gb"]
        return GPU_ROOFLINE_CATALOG["nvidia_a100_40gb"]
    if "tesla t4" in low or re.search(r"\bt4\b", low):
        return GPU_ROOFLINE_CATALOG["nvidia_t4"]
    if re.search(r"\bl4\b", low) and "l40" not in low:
        return GPU_ROOFLINE_CATALOG["nvidia_l4"]
    if "890m" in low or "gfx1150" in low:
        return GPU_ROOFLINE_CATALOG["amd_radeon_890m_uma"]
    return None


def _run_cmd_text(cmd: List[str], *, timeout_s: float = 5.0) -> str | None:
    try:
        out = subprocess.check_output(
            cmd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
        )
        return out.strip()
    except Exception:
        return None


def detect_cpu_inventory() -> Dict[str, Any]:
    """Probe actual host CPU model, affinity mask, SIMD ISA flags, and memory."""
    cpu_model = platform.processor() or "unknown"
    isa_flags: List[str] = []
    physical_cores: int | None = None
    mem_total_bytes: int | None = None
    mem_available_bytes: int | None = None
    thp_enabled: str | None = None
    governor: str | None = None

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        m_model = re.search(r"^model name\s*:\s*(.+)$", text, re.MULTILINE)
        if m_model:
            cpu_model = m_model.group(1).strip()
        m_flags = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", text, re.MULTILINE)
        if m_flags:
            raw_flags = set(m_flags.group(1).split())
            isa_flags = sorted(
                flag
                for flag in (
                    "sse4_2",
                    "avx",
                    "avx2",
                    "fma",
                    "avx512f",
                    "avx512dq",
                    "avx512vl",
                    "avx512bw",
                    "asimd",
                    "neon",
                )
                if flag in raw_flags
            )
        core_pairs: set[Tuple[str, str]] = set()
        phys_id = "0"
        for line in text.splitlines():
            if line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_pairs.add((phys_id, line.split(":", 1)[1].strip()))
        if core_pairs:
            physical_cores = len(core_pairs)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_bytes = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                mem_available_bytes = int(line.split()[1]) * 1024

    thp_path = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if thp_path.is_file():
        try:
            thp_enabled = thp_path.read_text(encoding="utf-8").strip()
        except OSError:
            pass

    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.is_file():
        try:
            governor = gov_path.read_text(encoding="utf-8").strip()
        except OSError:
            pass

    allowed_cpus: List[int]
    if hasattr(os, "sched_getaffinity"):
        allowed_cpus = sorted(os.sched_getaffinity(0))
    else:
        allowed_cpus = list(range(os.cpu_count() or 1))

    if "avx512f" in isa_flags:
        expected_core_simd = "avx512"
    elif "avx2" in isa_flags:
        expected_core_simd = "avx2"
    elif "sse4_2" in isa_flags:
        expected_core_simd = "sse4.2"
    elif platform.machine().lower() in {"arm64", "aarch64"}:
        expected_core_simd = "neon"
    else:
        expected_core_simd = "scalar"

    return {
        "architecture": platform.machine(),
        "os_platform": platform.platform(),
        "kernel_release": platform.release(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count() or 1,
        "physical_core_count": physical_cores,
        "allowed_cpu_count": len(allowed_cpus),
        "allowed_cpu_ids": allowed_cpus,
        "simd_flags": isa_flags,
        "expected_gafime_core_simd_isa": expected_core_simd,
        "ram_total_bytes": mem_total_bytes,
        "ram_total_gib": round(mem_total_bytes / (1024**3), 3) if mem_total_bytes else None,
        "ram_available_bytes": mem_available_bytes,
        "transparent_hugepage": thp_enabled,
        "cpu_governor": governor,
    }


def parse_nvidia_smi_csv(csv_line: str) -> Dict[str, Any]:
    """Parse one CSV line from our structured ``nvidia-smi`` query."""
    fields = [part.strip() for part in csv_line.split(",")]
    if len(fields) < 12:
        raise ValueError(f"Expected >=12 nvidia-smi CSV fields, got {len(fields)}: {csv_line!r}")

    def _opt_float(raw: str) -> float | None:
        if not raw or raw.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    def _opt_int(raw: str) -> int | None:
        val = _opt_float(raw)
        return int(round(val)) if val is not None else None

    return {
        "index": _opt_int(fields[0]),
        "name": fields[1],
        "uuid": fields[2],
        "driver_version": fields[3],
        "compute_cap": fields[4],
        "memory_total_mib": _opt_int(fields[5]),
        "memory_used_mib": _opt_int(fields[6]),
        "memory_free_mib": _opt_int(fields[7]),
        "clocks_max_sm_mhz": _opt_float(fields[8]),
        "clocks_max_mem_mhz": _opt_float(fields[9]),
        "power_limit_w": _opt_float(fields[10]),
        "temperature_c": _opt_float(fields[11]),
        "pcie_link_gen_current": _opt_int(fields[12]) if len(fields) > 12 else None,
        "pcie_link_width_current": _opt_int(fields[13]) if len(fields) > 13 else None,
    }


def detect_nvidia_gpus() -> List[Dict[str, Any]]:
    """Query live NVIDIA GPUs via ``nvidia-smi`` (zero CUDA context creation)."""
    if not shutil.which("nvidia-smi"):
        return []
    query = (
        "index,name,uuid,driver_version,compute_cap,"
        "memory.total,memory.used,memory.free,"
        "clocks.max.sm,clocks.max.memory,power.limit,temperature.gpu,"
        "pcie.link.gen.current,pcie.link.width.current"
    )
    out = _run_cmd_text(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        timeout_s=8.0,
    )
    if not out:
        return []
    gpus: List[Dict[str, Any]] = []
    for line in out.splitlines():
        clean = line.strip()
        if not clean:
            continue
        parsed = parse_nvidia_smi_csv(clean)
        ref = match_gpu_roofline_reference(
            parsed["name"],
            vram_mib=parsed["memory_total_mib"],
            compute_cap=parsed["compute_cap"],
        )
        parsed["matched_roofline_profile"] = ref.profile_key if ref else None
        parsed["roofline_reference"] = asdict(ref) if ref else None
        gpus.append(parsed)
    return gpus


def classify_memory_architecture(
    *,
    platform_class: str,
    gpu_info: Mapping[str, Any] | None = None,
    integrated_flag: bool | None = None,
) -> MemoryArchitectureDescriptor:
    """Classify physical memory architecture and GAFIME's actual allocation mode.

    Explicitly separates physical hardware UMA from CUDA Unified Virtual
    Addressing (UVA) so discrete NVIDIA GPUs are never misclassified as UMA
    despite ``precision_launcher.cu`` setting ``GAFIME_GPU_DEVICE_FLAG_UNIFIED_MEMORY``
    whenever ``props.unifiedAddressing != 0``.
    """
    if platform_class in {"colab_cpu", "local_cpu"}:
        return MemoryArchitectureDescriptor(
            hardware_memory_architecture="host_system_ram",
            actual_allocation_mode="host_system_ram",
            physical_zero_copy=False,
            gafime_device_flags_notes="Rust Core backend allocates column-major CpuPrecisionMatrix in host RAM.",
        )
    if platform_class == "local_metal_uma":
        return MemoryArchitectureDescriptor(
            hardware_memory_architecture="hardware_uma",
            actual_allocation_mode="shared_uma_mtlStorageModeShared",
            secondary_allocation_modes=["private_mtlStorageModePrivate"],
            physical_zero_copy=True,
            gafime_device_flags_notes=(
                "Apple Silicon Metal uses MTLResourceStorageModeShared on unified memory "
                "(private buffers only for internal Top-K partials)."
            ),
        )
    if platform_class == "local_rocm_uma":
        return MemoryArchitectureDescriptor(
            hardware_memory_architecture="hardware_uma",
            actual_allocation_mode="managed_hipMallocManaged",
            physical_zero_copy=False,
            gafime_device_flags_notes=(
                "ROCm integrated APU path sets INTEGRATED|UNIFIED_MEMORY and allocates via hipMallocManaged."
            ),
        )
    if platform_class == "local_rocm_discrete":
        return MemoryArchitectureDescriptor(
            hardware_memory_architecture="discrete_vram",
            actual_allocation_mode="device_local_hipMalloc",
            physical_zero_copy=False,
            gafime_device_flags_notes="ROCm discrete GPU path uses device-local hipMalloc.",
        )

    is_integrated = bool(integrated_flag) if integrated_flag is not None else False
    return MemoryArchitectureDescriptor(
        hardware_memory_architecture="hardware_uma" if is_integrated else "discrete_vram",
        actual_allocation_mode="device_local_cudaMalloc",
        secondary_allocation_modes=["host_pinned_cudaHostAlloc"],
        physical_zero_copy=False,
        cuda_uva_supported=True if gpu_info is not None else None,
        cuda_managed_memory_capable=True if gpu_info is not None else None,
        gafime_device_flags_notes=(
            "GAFIME CUDA v1.0.0 precision_launcher.cu uses explicit cudaMalloc + cudaMemcpy H2D/D2H "
            "and cudaHostAlloc pinned staging for permutation targets (no cudaMallocManaged). "
            "Note: precision_cuda_device_flags sets GAFIME_GPU_DEVICE_FLAG_UNIFIED_MEMORY whenever "
            "props.unifiedAddressing != 0 (CUDA UVA), which must NOT be confused with hardware UMA."
        ),
    )


def detect_profiler_capabilities() -> Dict[str, Any]:
    """Probe runtime availability of NVIDIA/Linux profiling tools and counter permissions."""
    tools: Dict[str, Dict[str, Any]] = {}
    for binary in ("nvidia-smi", "ncu", "nsys", "cuobjdump", "nvcc", "ldd", "taskset", "perf"):
        path = shutil.which(binary)
        version_line = None
        if path:
            if binary in {"ncu", "nsys", "cuobjdump", "nvcc"}:
                raw = _run_cmd_text([path, "--version"], timeout_s=5.0)
                if raw:
                    version_line = raw.splitlines()[-1].strip()
            elif binary == "nvidia-smi":
                raw = _run_cmd_text([path, "--version"], timeout_s=5.0)
                if raw:
                    version_line = " | ".join(line.strip() for line in raw.splitlines()[:3] if line.strip())
        tools[binary] = {
            "available": bool(path),
            "path": path,
            "version": version_line,
        }

    # Check NVIDIA kernel module profiling permission (RmProfilingAdminOnly) when readable.
    rm_prof_admin_only: int | None = None
    nvidia_params = Path("/proc/driver/nvidia/params")
    if nvidia_params.is_file():
        try:
            text = nvidia_params.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"RmProfilingAdminOnly\s*:\s*(\d+)", text)
            if m:
                rm_prof_admin_only = int(m.group(1))
        except OSError:
            pass

    perf_paranoid: int | None = None
    paranoid_path = Path("/proc/sys/kernel/perf_event_paranoid")
    if paranoid_path.is_file():
        try:
            perf_paranoid = int(paranoid_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pass

    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    ncu_counter_permission = "unknown"
    if not tools["ncu"]["available"]:
        ncu_counter_permission = "tool_missing"
    elif rm_prof_admin_only == 0 or is_root:
        ncu_counter_permission = "likely_permitted_verify_at_runtime"
    elif rm_prof_admin_only == 1:
        ncu_counter_permission = "restricted_non_admin"

    return {
        "tools": tools,
        "is_root": is_root,
        "rm_profiling_admin_only": rm_prof_admin_only,
        "perf_event_paranoid": perf_paranoid,
        "ncu_counter_permission_hint": ncu_counter_permission,
    }


def detect_allocation_inventory(
    *,
    platform_class_override: str | None = None,
    allocation_label: str | None = None,
    probe_gpus: bool = True,
) -> Dict[str, Any]:
    """Capture a complete, dynamic, reproducible hardware & runtime inventory."""
    cpu = detect_cpu_inventory()
    gpus = detect_nvidia_gpus() if probe_gpus else []
    is_colab = "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()

    if platform_class_override:
        platform_class = platform_class_override
    elif gpus:
        platform_class = "colab_cuda" if is_colab else "local_cuda"
    else:
        platform_class = "colab_cpu" if is_colab else "local_cpu"

    primary_gpu = gpus[0] if gpus else None
    mem_arch = classify_memory_architecture(
        platform_class=platform_class,
        gpu_info=primary_gpu,
    )
    profilers = detect_profiler_capabilities()

    gpu_slug = "cpu"
    if primary_gpu:
        matched = primary_gpu.get("matched_roofline_profile")
        if matched:
            gpu_slug = matched
        else:
            gpu_slug = re.sub(r"[^a-z0-9]+", "_", primary_gpu["name"].lower()).strip("_")

    fingerprint_src = "|".join(
        [
            platform_class,
            gpu_slug,
            str(primary_gpu.get("driver_version") if primary_gpu else "none"),
            str(cpu["cpu_model"]),
            str(cpu["allowed_cpu_count"]),
            str(cpu["ram_total_gib"]),
            f"cp{sys.version_info.major}{sys.version_info.minor}",
        ]
    )
    short_hash = hashlib.sha256(fingerprint_src.encode("utf-8")).hexdigest()[:8]
    allocation_id = allocation_label or f"{platform_class}__{gpu_slug}__{short_hash}"

    return {
        "schema": ALLOCATION_SCHEMA,
        "captured_utc": utc_now_iso(),
        "allocation_id": allocation_id,
        "platform_class": platform_class,
        "is_colab_runtime": is_colab,
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
        "python": {
            "version": sys.version.split()[0],
            "implementation": sys.implementation.name,
            "cpython_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
        },
        "cpu": cpu,
        "gpus": gpus,
        "primary_gpu": primary_gpu,
        "memory_architecture": mem_arch.to_dict(),
        "profiler_capabilities": profilers,
    }
