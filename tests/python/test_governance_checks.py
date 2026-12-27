from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest


CHECKS = Path(__file__).resolve().parents[1] / "release_measure"


def _load_check(name):
    spec = importlib.util.spec_from_file_location(name, CHECKS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protected_workflow_accepts_reordered_branches_and_rejects_path_filters(
    tmp_path,
):
    policy = _load_check("contract_00_policy_files")
    workflow = tmp_path / "example.yml"
    triggers = """on:
  workflow_dispatch:
  push:
    branches:
      - 'release/v*'
      - main
  pull_request:
    branches:
      - 'release/v*'
      - main
"""
    workflow.write_text(triggers, encoding="utf-8")
    policy._validate_protected_branch_triggers(workflow)

    workflow.write_text(triggers + "    paths:\n      - 'docs/**'\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="without path or activity filters"):
        policy._validate_protected_branch_triggers(workflow)

    workflow.write_text(
        triggers.replace("      - 'release/v*'\n", ""), encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="must cover"):
        policy._validate_protected_branch_triggers(workflow)


@pytest.mark.parametrize("check_layout", [False, True])
def test_private_layout_is_opt_in_and_runtime_checks_remain_active(
    monkeypatch, check_layout
):
    gate = _load_check("v1_architecture_gate")
    runtime_checks = (
        "check_native_abi_exports",
        "check_native_validation_coverage",
        "check_native_numerical_build_flags",
        "check_native_benchmark_provenance",
        "check_runtime_surface",
        "check_report_scale_view",
        "check_compiled_surface_without_projection",
    )
    layout_checks = (
        "check_packaging",
        "check_v1_python_source_layout",
        "check_native_kernel_structure",
        "check_core_production_benchmark_architecture",
        "check_native_abi_and_reduce_scale_structure",
        "check_pyo3_compact_report_and_cuda_surface",
    )
    for name in (*runtime_checks, *layout_checks, "run_cargo"):
        monkeypatch.setattr(gate, name, Mock())

    args = ["v1_architecture_gate.py", "--skip-cargo"]
    if check_layout:
        args.append("--check-current-layout")
    monkeypatch.setattr(sys, "argv", args)
    gate.main()

    for name in runtime_checks:
        getattr(gate, name).assert_called_once_with()
    for name in layout_checks:
        check = getattr(gate, name)
        if check_layout:
            check.assert_called_once_with()
        else:
            check.assert_not_called()
    gate.run_cargo.assert_not_called()


def test_metal_default_fast_math_must_be_disabled_on_compile_command(
    monkeypatch, tmp_path
):
    gate = _load_check("v1_architecture_gate")
    real_metal = gate.ROOT / "src" / "metal" / "CMakeLists.txt"
    metal = real_metal.read_text(encoding="utf-8")
    for backend in ("cuda", "rocm", "metal"):
        cmake = tmp_path / "src" / backend / "CMakeLists.txt"
        cmake.parent.mkdir(parents=True)
        cmake.write_text(metal if backend == "metal" else "", encoding="utf-8")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    gate.check_native_numerical_build_flags()

    metal_cmake = tmp_path / "src" / "metal" / "CMakeLists.txt"
    without_compile_flag = metal.replace("-fno-fast-math", "# -fno-fast-math")
    without_compile_flag = without_compile_flag.replace(
        "-sdk macosx metallib", "-sdk macosx metallib -fno-fast-math"
    )
    metal_cmake.write_text(without_compile_flag, encoding="utf-8")
    with pytest.raises(AssertionError, match="Metal shader compilation"):
        gate.check_native_numerical_build_flags()


def test_short_covariance_checks_both_launch_and_lane_ownership():
    gate = _load_check("v1_architecture_gate")
    sources = [
        (gate.ROOT / path).read_text(encoding="utf-8")
        for path in (
            "src/cuda/precision_kernels.cu",
            "src/rocm/kernels.hip",
            "src/rocm/launcher.hip",
            "src/rocm/kernels.hpp",
            "tests/gpu/rocm_native_direct_lane.hip",
        )
    ]
    gate._check_short_covariance_topology(*sources)

    def reject(file_index, function, before, after):
        changed = sources.copy()
        source = changed[file_index]
        body = (
            gate._brace_balanced_named_function_body(source, function)
            if function
            else source
        )
        assert before in body
        changed[file_index] = source.replace(body, body.replace(before, after, 1), 1)
        with pytest.raises(AssertionError):
            gate._check_short_covariance_topology(*changed)

    cuda = "continuous_serial_kernel"
    hip = "score_continuous_chunk_kernel_static"
    for index, function in ((0, cuda), (1, hip)):
        reject(index, function, "combo_row >= combo_count", "combo_row > combo_count")
        reject(index, function, "combo_row * metric_count", "blockIdx.x * metric_count")
        reject(index, function, "descriptor_offset + combo_row", "combo_row")
        reject(index, function, "row = 0; row < n_samples", "row = 1; row < n_samples")
    reject(0, cuda, "++serial_count;", "if (threadIdx.x != 0) return; ++serial_count;")
    reject(1, hip, "++serial_count;", "__syncthreads(); ++serial_count;")
    reject(1, hip, "combo_row = Packed", "combo_row = Scaled")
    reject(1, hip, "Packed || n_samples <=", "Packed && n_samples <=")
    reject(1, hip, "Packed || n_samples <=", "Packed || n_samples <")
    reject(1, hip, "if constexpr (!Packed)", "if constexpr (Packed)")
    reject(1, hip, "if (threadIdx.x != 0) return;", "")
    reject(1, hip, "if (threadIdx.x != 0)", "if (threadIdx.x == 0)")
    reject(
        1, hip, "uint64_t local_count", "if (threadIdx.x) return; uint64_t local_count"
    )
    reject(1, None, "bool Scaled, bool Packed", "bool Packed, bool Scaled")
    reject(1, hip, "row += blockDim.x", "++row")
    reject(1, hip, ": blockIdx.x;", ": threadIdx.x;")
    cuda_launch = "launch_continuous_erased"
    reject(0, cuda_launch, "blocks, threads,", "blocks, 1,")
    reject(0, cuda_launch, "threads = 32;", "threads = 8;")
    reject(0, cuda_launch, "scaled != 0u", "scaled == 0u")
    launch = "launch_precision_continuous_static"
    policy = "use_packed_covariance"
    reject(0, cuda_launch, "n_samples <=", "n_samples <")
    reject(2, launch, "(n_samples, combo_count)", "(combo_count, n_samples)")
    reject(
        3,
        None,
        "use_packed_covariance(uint64_t n_samples, uint64_t combo_count)",
        "use_packed_covariance(uint64_t combo_count, uint64_t n_samples)",
    )
    reject(3, policy, "n_samples <=", "n_samples <")
    reject(3, policy, "&& combo_count > 6", "|| combo_count > 6")
    reject(3, policy, "combo_count > 6", "combo_count >= 6")
    reject(3, policy, "combo_count > 6", "combo_count > 7")
    reject(3, policy, "combo_count > 6", "combo_count % 32 > 6")
    for index, function in ((0, cuda_launch), (2, launch)):
        reject(
            index,
            function,
            " + (combo_count % threads != 0)",
            " /* + (combo_count % threads != 0) */",
        )
    reject(2, launch, "dim3(threads)", "dim3(kThreadsPerBlock)")
    reject(2, launch, "dim3(kThreadsPerBlock)", "dim3(kShortCovarianceThreads)")
    reject(2, launch, "Scaled, true>", "Scaled, false>")
    reject(2, launch, "Scaled, false>", "false, Scaled>")
    reject(3, None, "kShortCovarianceThreads = 32;", "kShortCovarianceThreads = 8;")
    reject(3, None, "kThreadsPerBlock = 256;", "kThreadsPerBlock = 32;")
    direct = "launch_continuous_static"
    reject(4, direct, "(rows, candidates)", "(candidates, rows)")
    reject(4, direct, "candidates <= 6", "candidates < 6")
    reject(4, direct, "return hipErrorNotSupported;", "return hipSuccess;")
    reject(4, direct, " + (candidates % threads != 0)", "")
    reject(4, direct, "Arity, false, true>", "Arity, false, false>")
    reject(4, direct, "Arity, false, false>", "Arity, false, true>")
    reject(4, direct, "dim3(threads)", "dim3(kThreadsPerBlock)")
    reject(4, direct, "dim3(kThreadsPerBlock)", "dim3(kShortCovarianceThreads)")
