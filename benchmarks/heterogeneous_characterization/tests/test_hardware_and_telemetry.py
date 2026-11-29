"""Tests for hardware detection, UMA vs discrete taxonomy, telemetry parsers, and Roofline."""

from __future__ import annotations

from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.heterogeneous_characterization import (  # noqa: E402
    hardware,
    telemetry,
)


SYNTHETIC_NCU_FP32_CSV = """==PROF== Connected to process 12345
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","gpu__time_duration.sum","dram__bytes_read.sum","dram__bytes_write.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed","sm__throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active","launch__registers_per_thread","launch__shared_mem_per_block_static","launch__shared_mem_per_block_dynamic","l1tex__t_sector_hit_rate.pct","lts__t_sector_hit_rate.pct","l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum","l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum","smsp__sass_thread_inst_executed_op_fadd_pred_on.sum","smsp__sass_thread_inst_executed_op_fmul_pred_on.sum","smsp__sass_thread_inst_executed_op_ffma_pred_on.sum","smsp__sass_thread_inst_executed_op_dadd_pred_on.sum","smsp__sass_thread_inst_executed_op_dmul_pred_on.sum","smsp__sass_thread_inst_executed_op_dfma_pred_on.sum","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio","smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
"","","","","","","","","","us","mbyte","mbyte","%","%","%","register/thread","byte","byte","%","%","byte","byte","inst","inst","inst","inst","inst","inst","",""
"0","12345","python","colab","continuous_kernel<float,float,float>","1","7","(256, 1, 1)","(528, 1, 1)","500.0","400.0","2.0","72.5","28.4","64.2","38","10240","0","41.2","82.7","0","0","100000000","100000000","400000000","0","0","0","0.42","0.11"
"""

SYNTHETIC_NCU_FP64_CSV = """"ID","Kernel Name","gpu__time_duration.sum","dram__bytes_read.sum","dram__bytes_write.sum","smsp__sass_thread_inst_executed_op_fadd_pred_on.sum","smsp__sass_thread_inst_executed_op_fmul_pred_on.sum","smsp__sass_thread_inst_executed_op_ffma_pred_on.sum","smsp__sass_thread_inst_executed_op_dadd_pred_on.sum","smsp__sass_thread_inst_executed_op_dmul_pred_on.sum","smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"
"","","ms","mbyte","mbyte","inst","inst","inst","inst","inst","inst"
"0","continuous_kernel<double,double,double>","2.0","800.0","4.0","0","0","0","200000000","200000000","800000000"
"""

SYNTHETIC_NSYS_STATS_CSV = """
[cuda_gpu_mem_time_sum]
Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Total (MB),Operation
85.2,12500000,4,3125000,3100000,3000000,3300000,100000,256.0,[CUDA memcpy HtoD]
14.8,2170000,4,542500,540000,500000,600000,20000,1.2,[CUDA memcpy DtoH]

[cuda_api_sum]
Time (%),Total Time (ns),Num Calls,Avg (ns),Name
62.0,15000000,20,750000,cudaStreamSynchronize
12.0,2900000,20,145000,cudaGraphLaunch
5.0,1200000,2,600000,cudaMalloc

[um_cpu_page_faults_summary]
Count,Operation
0,CPU Page Fault
"""


def test_hardware_matching_and_uma_vs_discrete_separation() -> None:
    g4_line = "0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, GPU-abc, 580.65.06, 12.0, 98304, 1200, 97104, 2617, 14001, 600.0, 38, 5, 16"
    parsed = hardware.parse_nvidia_smi_csv(g4_line)
    assert parsed["compute_cap"] == "12.0"
    assert parsed["memory_total_mib"] == 98304

    ref_g4 = hardware.match_gpu_roofline_reference(
        parsed["name"], vram_mib=parsed["memory_total_mib"], compute_cap=parsed["compute_cap"]
    )
    assert ref_g4 is not None
    assert ref_g4.profile_key == "nvidia_rtx_pro_6000_blackwell_g4"
    assert ref_g4.fp64_to_fp32_ratio == "1:64"

    ref_h100 = hardware.match_gpu_roofline_reference("NVIDIA H100 80GB HBM3", vram_mib=81920, compute_cap="9.0")
    assert ref_h100 is not None
    assert ref_h100.fp64_to_fp32_ratio == "1:2"

    # Discrete CUDA must NEVER be labeled hardware_uma even though CUDA UVA is supported.
    cuda_mem = hardware.classify_memory_architecture(platform_class="colab_cuda", gpu_info=parsed)
    assert cuda_mem.hardware_memory_architecture == "discrete_vram"
    assert cuda_mem.cuda_uva_supported is True
    assert cuda_mem.physical_zero_copy is False
    assert cuda_mem.actual_allocation_mode == "device_local_cudaMalloc"

    # Apple Metal and AMD APU ROCm are true hardware UMA.
    metal_mem = hardware.classify_memory_architecture(platform_class="local_metal_uma")
    assert metal_mem.hardware_memory_architecture == "hardware_uma"
    assert metal_mem.physical_zero_copy is True

    rocm_uma = hardware.classify_memory_architecture(platform_class="local_rocm_uma")
    assert rocm_uma.hardware_memory_architecture == "hardware_uma"
    assert rocm_uma.actual_allocation_mode == "managed_hipMallocManaged"


def test_ncu_parser_and_instruction_accurate_roofline() -> None:
    parsed_fp32 = telemetry.parse_ncu_raw_csv(SYNTHETIC_NCU_FP32_CSV)
    assert parsed_fp32["status"] == "measured"
    assert parsed_fp32["kernel_count"] == 1
    launch = parsed_fp32["kernels"][0]["launches"][0]
    assert launch["fp32_flops"] == pytest.approx(1.0e9)  # 1e8 + 1e8 + 2*4e8
    assert launch["dram_bytes_total"] == pytest.approx(402e6)
    assert launch["achieved_dram_bw_gb_s"] == pytest.approx(804.0, rel=1e-4)
    assert launch["achieved_gflops"] == pytest.approx(2000.0, rel=1e-4)
    assert launch["l2_hit_rate_pct"] == pytest.approx(82.7)
    assert launch["warp_stalls"]["long_scoreboard"] == pytest.approx(0.42)

    g4_ref = hardware.GPU_ROOFLINE_CATALOG["nvidia_rtx_pro_6000_blackwell_g4"]
    pt_fp32 = telemetry.compute_roofline_point(
        kernel_entry=launch, gpu_ref=g4_ref, precision_profile="fp32"
    )
    assert pt_fp32["selected_compute_pipe"] == "fp32_vector_alu"
    assert pt_fp32["compute_ceiling_gflops"] == pytest.approx(g4_ref.nominal_fp32_tflops * 1e3, rel=1e-3)

    # FP64 kernel must select the 1:64 FP64 ALU ceiling on Blackwell G4 vs 1:2 on H100!
    parsed_fp64 = telemetry.parse_ncu_raw_csv(SYNTHETIC_NCU_FP64_CSV)
    launch64 = parsed_fp64["kernels"][0]["launches"][0]
    assert launch64["dominant_fp_lane"] == "fp64"
    pt_g4_64 = telemetry.compute_roofline_point(
        kernel_entry=launch64, gpu_ref=g4_ref, precision_profile="fp64"
    )
    h100_ref = hardware.GPU_ROOFLINE_CATALOG["nvidia_h100_sxm"]
    pt_h100_64 = telemetry.compute_roofline_point(
        kernel_entry=launch64, gpu_ref=h100_ref, precision_profile="fp64"
    )
    assert pt_g4_64["selected_compute_pipe"] == "fp64_vector_alu"
    assert pt_h100_64["selected_compute_pipe"] == "fp64_vector_alu"
    assert pt_h100_64["compute_ceiling_gflops"] > pt_g4_64["compute_ceiling_gflops"] * 10.0


def test_ncu_permission_denied_records_unavailable_never_fabricates() -> None:
    err_out = "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters."
    parsed = telemetry.parse_ncu_raw_csv(err_out)
    assert parsed["status"] == "unavailable"
    assert "ERR_NVGPUCTRPERM" in parsed["reason"]
    assert parsed["kernels"] == []


def test_nsys_csv_parser_and_telemetry_sampler() -> None:
    nsys = telemetry.parse_nsys_stats_csv_sections(SYNTHETIC_NSYS_STATS_CSV)
    assert nsys["status"] == "measured"
    assert "[CUDA memcpy HtoD]" in nsys["transfers"]
    assert nsys["transfers"]["[CUDA memcpy HtoD]"]["total_mb"] == pytest.approx(256.0)
    assert "cudaGraphLaunch" in nsys["cuda_api_hotspots"]
    assert len(nsys["uvm_events"]) == 1

    # Mock working GPU telemetry sampler
    readings = iter(
        [
            {"power_draw_w": 120.0, "clock_sm_mhz": 2400.0, "clock_mem_mhz": 14000.0, "temp_c": 52.0, "util_gpu_pct": 88.0, "util_mem_pct": 60.0, "mem_used_mib": 4096.0},
            {"power_draw_w": 180.0, "clock_sm_mhz": 2500.0, "clock_mem_mhz": 14000.0, "temp_c": 56.0, "util_gpu_pct": 95.0, "util_mem_pct": 72.0, "mem_used_mib": 8192.0},
        ]
    )
    sampler = telemetry.GpuTelemetrySampler(interval_s=0.05, reader_fn=lambda: next(readings))
    sampler.start()
    summary = sampler.stop()
    assert summary["energy"]["status"] == "measured"
    assert summary["mem_used_mib"]["max"] == pytest.approx(8192.0)

    # Mock failing GPU telemetry sampler must return unavailable, never fallback watts!
    def _boom():
        raise RuntimeError("nvml_unavailable")

    fail_sampler = telemetry.GpuTelemetrySampler(interval_s=0.05, reader_fn=_boom)
    fail_sampler.start()
    fail_summary = fail_sampler.stop()
    assert fail_summary["energy"]["status"] == "unavailable"
    assert fail_summary["energy"]["avg_watts"] is None
    assert fail_summary["clock_sm_mhz"]["status"] == "unavailable"
