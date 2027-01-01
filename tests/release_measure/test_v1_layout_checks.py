"""Negative controls for the opt-in v1 implementation layout diagnostics."""

import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "v1_architecture_gate", Path(__file__).with_name("v1_architecture_gate.py")
)
assert spec and spec.loader
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def test_fixed_mi_follows_bounds_and_count_across_helpers():
    source = (
        gate.ROOT / "crates/gafime-cpu/src/kernels/precision/fixed_mi_stripes.rs"
    ).read_text()
    gate._check_fixed_mi_stripes(source)
    gate._check_fixed_mi_stripes(
        source.replace("finite_pair_bounds(\n        x,", "finite_pair_bounds(x,")
    )

    def reject(function, before, after):
        body = gate._rust_named_function_body(source, function)
        assert before in body
        changed = source.replace(body, body.replace(before, after, 1), 1)
        with pytest.raises(AssertionError):
            gate._check_fixed_mi_stripes(changed)

    reject("finite_pair_bounds", "finite(a) && finite(b)", "finite(a) || finite(b)")
    reject("wide_joint", "count(x, y, scratch);", "")
    reject("wide_joint", "merge_joint(&mut joint, &scratch.joint);", "")
    reject("merge_joint", ".checked_add(", ".wrapping_add(")
    resize = "resize_fixed_histograms(hist_x, hist_y, joint, bins);"
    clear = "clear_fixed_histograms(hist_x, hist_y, joint);"
    for dtype in ("f32", "f64"):
        bounds = f"bounds_{dtype}(x, y, known)"
        count = f"count_{dtype}"
        reject(f"bounds_{dtype}", "finite_pair_bounds(", "other_bounds(")
        reject(f"fill_{dtype}", bounds, f"bounds_{dtype}(y, x, known)")
        reject(f"fill_{dtype}", f"{count}(", "unrelated(")
        reject(f"wide_{dtype}", "wide_joint(", f"{bounds}; wide_joint(")
        gate._check_fixed_mi_stripes(source.replace("&bounds);", "&bounds,\n);"))
        reject(count, resize, "")
        reject(count, clear, f"/* outer /* inner */ {clear} */")
        reject(count, clear, f'let _ = r#"{clear}"#;')
        reject(count, "y.chunks(stripe_rows)", "y.chunks(1)")
        reject(count, "y.chunks(stripe_rows)) {", f"y.chunks(stripe_rows)) {{ {clear}")
        body = gate._rust_named_function_body(source, count)
        misplaced = body.replace(clear, "").replace(
            "y.chunks(stripe_rows)) {", f"y.chunks(stripe_rows)) {{ {clear}"
        )
        with pytest.raises(AssertionError, match="out-of-order"):
            gate._check_fixed_mi_stripes(source.replace(body, misplaced))
    reject("count_f32", "accumulate_fixed_bin_histogram2d(", "fixed_bin_histogram2d(")
    reject("count_f64", "joint[i * bins + j] += 1;", "joint[j * bins + i] += 1;")
    reject("count_f64", "hist_y[j] += 1;", "hist_y[i] += 1;")
    reject("dense_unary_f32", "fixed_bins_use_avx2", "other_mapper")
    reject("fill_f32", "known.is_some()", "true")
    reject("fill_f32", "count_dense_f32(", "count_f32(")
    reject("count_dense_f32", "None,", "Some((hist_x, hist_y)),")
    reject("count_dense_f32", "joint.fill(0);", "")
    reject("count_dense_f32", "y.chunks(stripe_rows)", "y.chunks(1)")
    recover = "recover_marginals(joint, hist_x, hist_y);"
    reject("count_dense_f32", "}\n    " + recover, recover + "\n    }")
    reject("count_dense_f32", recover, f"{recover} {recover}")
    for operation in ("y.fill(0);", "*col += cell;", "*row = sum;"):
        reject("recover_marginals", operation, "")


def test_metal_checks_storage_and_refreshes_the_current_partition():
    source = (gate.ROOT / "src/metal/launcher.mm").read_text()
    gate._check_metal_descriptor_reuse(source)

    def reject(function, before, after):
        body = gate._brace_balanced_named_function_body(source, function)
        assert before in body
        changed = source.replace(body, body.replace(before, after, 1), 1)
        with pytest.raises(AssertionError):
            gate._check_metal_descriptor_reuse(changed)

    reject(
        "metal_descriptor_storage_resident",
        "descriptor_generation ==",
        "descriptor_generation !=",
    )
    reject("metal_protocol_descriptors_cacheable", "descriptor_generation != 0", "true")
    reject("metal_protocol_descriptors_cacheable", "PROTOCOL) != 0", "PROTOCOL) == 0")
    reject(
        "metal_execution_peak_device_bytes",
        "if (!metal_descriptor_storage_resident",
        "if (metal_descriptor_storage_resident",
    )
    reject(
        "metal_descriptor_storage_resident",
        "descriptor_profile ==",
        "descriptor_profile !=",
    )
    reject("metal_execute_shared", "if (storage_resident)", "if (!storage_resident)")
    refresh = "metal_refresh_chunk_layout(matrix, protocol, chunk_bytes)"
    reject("metal_execute_shared", refresh, f"true /* {refresh} */")
    reject("metal_execute_shared", "length:chunk_bytes", "length:combo_bytes")
    reject(
        "metal_execution_peak_device_bytes",
        "if (!metal_descriptor_storage_resident",
        f"{refresh}; if (!metal_descriptor_storage_resident",
    )
    reject("metal_refresh_chunk_layout", "saved.mi_bins ==", "saved.mi_bins !=")
    reject("metal_refresh_chunk_layout", "chunk.arity &&", "chunk.arity ||")
    reject("metal_refresh_chunk_layout", "saved.combo_count ==", "saved.combo_count !=")
    reject(
        "metal_refresh_chunk_layout",
        "std::memcpy(slot, &refreshed",
        "std::memcpy(slot, &saved",
    )


def test_metal_install_is_checked_in_the_job_that_executes_it():
    workflow = (
        gate.ROOT / ".github/workflows/native_platform_validation.yml"
    ).read_text()
    gate._check_metal_wheel_install(workflow)
    workflow = workflow.replace("\\\n", " ")
    command = next(
        line.strip()
        for line in workflow.splitlines()
        if "pip install" in line and "wheelhouse/gafime-*.whl" in line
    )
    reordered = "python -m pip install " + " ".join(reversed(command.split()[4:]))
    gate._check_metal_wheel_install(workflow.replace(command, reordered))
    wrapped = command.replace(" numpy", " \\\n            numpy")
    gate._check_metal_wheel_install(workflow.replace(command, wrapped))
    gate._check_metal_wheel_install(
        workflow.replace(
            "  metal_macos:", "  metal_macos:\n  # host qualification"
        ).replace("cd /tmp", 'cd "$RUNNER_TEMP"')
    )
    for broken in (
        "# " + command,
        "echo " + command,
        command.replace(" numpy", ""),
        command.replace("--only-binary=polars,polars-runtime-32", ""),
        command.replace("wheelhouse/gafime-*.whl", "."),
        command.replace("install", "install --dry-run"),
    ):
        with pytest.raises(AssertionError):
            gate._check_metal_wheel_install(workflow.replace(command, broken))
    # Later jobs still have a real pip check. They cannot satisfy Metal.
    for before, after in [
        ("python -m pip check", ""),
        (
            "python -m pip check",
            "python -m pip check\n          python -m pip install .",
        ),
        ("cd /tmp", "cd ."),
        ("cd /tmp", "cd /tmp\n          )"),
        ("cd /tmp", "cd /tmp\n            pip install ."),
        ("cd /tmp", "cd /tmp\n            python3 -m pip install ."),
        ("--backend metal", "--backend core"),
    ]:
        assert before in workflow
        with pytest.raises(AssertionError):
            gate._check_metal_wheel_install(workflow.replace(before, after, 1))


def test_short_covariance_checks_both_launch_and_lane_ownership():
    sources = [
        (gate.ROOT / path).read_text(encoding="utf-8")
        for path in (
            "src/cuda/precision_kernels.cu",
            "src/rocm/kernels.hip",
            "src/rocm/launcher.hip",
            "src/rocm/kernels.hpp",
            "tests/gpu/rocm_native_direct_lane.hip",
            "src/common/covariance_policy.hpp",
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
    reject(0, cuda_launch, "AccumulationFor<Profile>", "StorageFor<Profile>")
    reject(0, cuda_launch, "blocks, threads,", "blocks, 1,")
    reject(0, None, "kCudaWarpSize = 32;", "kCudaWarpSize = 16;")
    reject(0, cuda_launch, "threads = 1;", "threads = 32;")
    reject(
        0, cuda_launch, "combo_count > target_blocks", "combo_count >= target_blocks"
    )
    reject(0, cuda_launch, "128u : 32u", "32u : 128u")
    reject(0, cuda_launch, "<Accumulation, float>", "<Storage, float>")
    reject(0, cuda_launch, "threads *= 2;", "threads *= 4;")
    reject(0, cuda_launch, "scaled != 0u", "scaled == 0u")
    launch = "launch_precision_continuous_static"
    policy = "use_packed_covariance"
    reject(0, None, "kThreads = gafime_cuda_v1::kThreadsPerBlock;", "kThreads = 128;")
    reject(
        0,
        cuda_launch,
        "descriptor_offset,\n                combo_count,",
        "descriptor_offset, combo_count + 1,",
    )
    reject(0, cuda_launch, "n_samples <=", "n_samples <")
    reject(2, launch, "(n_samples, combo_count,", "(combo_count, n_samples,")
    reject(2, launch, "is_same_v<AccumT,", "is_same_v<StorageT,")
    reject(
        3,
        None,
        "use_packed_covariance(uint64_t n_samples, uint64_t combo_count,",
        "use_packed_covariance(uint64_t combo_count, uint64_t n_samples,",
    )
    reject(3, policy, "n_samples <=", "n_samples <")
    reject(3, policy, "&& combo_count > limit", "|| combo_count > limit")
    reject(3, policy, "combo_count > limit", "combo_count >= limit")
    reject(3, policy, "combo_count > limit", "combo_count % 32 > limit")
    reject(3, policy, "fp32 ?", "!fp32 ?")
    reject(3, policy, "kShortCovarianceThreads : 6u", "6u : 6u")
    reject(3, policy, ": 6u", ": 7u")
    for index, function in ((0, cuda_launch), (2, launch)):
        reject(
            index,
            function,
            " + (combo_count % threads != 0)",
            " /* + (combo_count % threads != 0) */",
        )
    reject(5, "cuda_grid_x_fits", "blocks <= INT32_MAX", "blocks <= UINT32_MAX")
    reject(5, "hip_grid_x_fits", "blocks <= UINT32_MAX", "blocks < UINT32_MAX")
    reject(5, "hip_grid_x_fits", " / threads", "")
    reject(5, "hip_grid_x_fits", "threads != 0 && ", "")
    for helper in ("cuda_grid_x_fits", "hip_grid_x_fits"):
        reject(5, None, f"{helper}(uint64_t blocks", f"{helper}(uint32_t blocks")
        reject(5, helper, "blocks != 0 && ", "")
    reject(0, cuda_launch, "cuda_grid_x_fits(blocks)", "cuda_grid_x_fits(combo_count)")
    for function, count in (
        (cuda_launch, "combo_count"),
        ("launch_feature_stats_erased", "n_features"),
        ("launch_continuous_unary_erased", "combo_count"),
    ):
        reject(0, function, f"cuda_grid_x_fits({count})", "cuda_grid_x_fits(1)")
    for index, function, count in (
        (2, launch, "combo_count"),
        (4, "launch_continuous_static", "candidates"),
    ):
        reject(
            index,
            function,
            "hip_grid_x_fits(blocks, threads)",
            f"hip_grid_x_fits({count}, threads)",
        )
        reject(index, function, f"hip_grid_x_fits({count},", "hip_grid_x_fits(1,")
    for function in (
        "launch_precision_unary_feature_stats",
        "launch_precision_continuous_unary_all_finite",
        "launch_continuous_chunk",
    ):
        reject(2, function, ", kThreadsPerBlock))", ", 1))")
    reject(2, launch, "dim3(threads)", "dim3(kThreadsPerBlock)")
    reject(2, launch, "dim3(kThreadsPerBlock)", "dim3(kShortCovarianceThreads)")
    reject(2, launch, "Scaled, true>", "Scaled, false>")
    reject(2, launch, "Scaled, false>", "false, Scaled>")
    reject(3, None, "kShortCovarianceThreads = 32;", "kShortCovarianceThreads = 8;")
    reject(3, None, "kThreadsPerBlock = 256;", "kThreadsPerBlock = 32;")
    direct = "launch_continuous_static"
    reject(4, direct, "GAFIME_ROCM_AMBIGUOUS_SHORT_GRID", "OTHER_GRID")
    reject(4, direct, "is_same_v<AccumT,", "is_same_v<StorageT,")
    reject(4, direct, "(rows, candidates,", "(candidates, rows,")
    reject(4, direct, "GAFIME_ROCM_HAS_PACKED_COVARIANCE_POLICY >= 2", "1")
    reject(4, direct, "(rows, candidates)", "(candidates, rows)")
    reject(4, direct, "candidates <= 6", "candidates < 6")
    reject(4, direct, "return hipErrorNotSupported;", "return hipSuccess;")
    reject(4, direct, " + (candidates % threads != 0)", "")
    reject(4, direct, "Arity, false, true>", "Arity, false, false>")
    reject(4, direct, "Arity, false, false>", "Arity, false, true>")
    reject(4, direct, "dim3(threads)", "dim3(kThreadsPerBlock)")
    reject(4, direct, "dim3(kThreadsPerBlock)", "dim3(kShortCovarianceThreads)")


def test_other_hip_grids_are_checked_before_launch():
    product = (gate.ROOT / "src/rocm/launcher.hip").read_text()
    direct = (gate.ROOT / "tests/gpu/rocm_native_direct_lane.hip").read_text()

    def prefix(source, function):
        body = gate._brace_balanced_named_function_body(source, function)
        before, launch, _ = body.partition("hipLaunchKernelGGL(")
        assert launch
        return " ".join(before.replace("{", " ").replace("}", " ").split())

    def guard(args):
        return f"if (!gafime_gpu_abi::hip_grid_x_fits({args})) return hipErrorInvalidValue;"

    for name, threads in (
        ("launch_precision_interaction_diagnostics", "kThreadsPerBlock"),
        ("launch_precision_mutual_info_static", "kMiThreadsPerBlock"),
        ("launch_mutual_info_chunk", "kMiThreadsPerBlock"),
        ("launch_precision_spearman_static", "kThreadsPerBlock"),
        ("launch_precision_spearman_unary_cached_target_ranks", "kThreadsPerBlock"),
        ("launch_spearman_chunk", "kThreadsPerBlock"),
    ):
        assert guard(f"combo_count, {threads}") in prefix(product, name)
    for name, args in (
        ("launch_mutual_info_static", "candidates, kMiThreadsPerBlock"),
        ("launch_spearman_static", "candidates, kThreadsPerBlock"),
        ("launch_topk_static", "partial_blocks, kTopKThreadsPerBlock"),
    ):
        assert guard(args) in prefix(direct, name)
    for source, name, args in (
        (
            product,
            "launch_precision_copy_selected_metric_rows",
            "selected_count, metric_count, kCopyThreads",
        ),
        (direct, "launch_selected_rows", "selected_count, 1, 256"),
        (direct, "launch_materialize", "rows, candidates, kThreadsPerBlock"),
        (direct, "target_ranks", "rows, 1, kThreadsPerBlock"),
    ):
        assert (
            f"blocks = gafime_gpu_abi::hip_item_blocks({args}); "
            "if (blocks == 0) return hipErrorInvalidValue;"
        ) in prefix(source, name)


def test_hip_mi_keeps_both_count_paths_on_the_shared_estimator():
    source = (gate.ROOT / "src/rocm/kernels.hip").read_text()
    gate._check_rocm_mi_topology(source)

    def reject(name, token):
        body = gate._brace_balanced_named_function_body(source, name)
        assert token in body and source.count(body) == 1
        changed = source.replace(body, body.replace(token, "wrong(", 1))
        with pytest.raises(AssertionError):
            gate._check_rocm_mi_topology(changed)

    reject("mi_wave_range", "precision_wave_reduce_min(")
    for kernel in ("score_mutual_info_chunk_kernel_static", "score_mi_packed_96"):
        reject(kernel, "mi_wave_range(")
        reject(kernel, "precision_fixed_mi_bin<StorageT>(")
        reject(kernel, "mi_add(local_mi,")
    reject("score_mutual_info_chunk_kernel_static", "atomicAdd(&hist_x")
    reject("score_mi_packed_96", "counts.fold(local_mi,")


def test_hip_topk_preserves_the_first_launch_error():
    # hipGetLastError consumes the status. Query it exactly once between
    # partial selection and merge in each direction, including the harness.
    for path, name, branches in (
        ("src/rocm/launcher.hip", "launch_precision_select_topk", 2),
        ("tests/gpu/rocm_native_direct_lane.hip", "launch_topk_static", 1),
    ):
        source = (gate.ROOT / path).read_text()
        body = gate._brace_balanced_named_function_body(source, name)
        assert body.rstrip().endswith("return hipGetLastError();")
        partials = body.split("select_topk_partials_kernel_static<")[1:]
        assert len(partials) == branches
        for partial in partials:
            check, merge, _ = partial.partition("merge_topk_partials_kernel_static<")
            assert merge and check.count("hipGetLastError()") == 1
            assert (
                "const hipError_t status = hipGetLastError(); "
                "if (status != hipSuccess) return status;"
            ) in " ".join(check.split())
