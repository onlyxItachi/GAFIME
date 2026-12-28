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
