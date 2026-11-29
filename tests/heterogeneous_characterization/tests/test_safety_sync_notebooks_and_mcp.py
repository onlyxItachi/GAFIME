"""Tests for process safety, leak sanitizer, Drive sync verification, notebooks, and Colab MCP."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.heterogeneous_characterization import (  # noqa: E402
    build_colab_notebooks,
    colab_mcp_entry,
    drive_sync,
    orchestrator,
    process_safety,
)


def test_leak_sanitizer_blocks_tokens_cookies_paths_and_emails() -> None:
    dirty_samples = [
        "path=/home/alice/GAFIME",
        "win=/mnt/c/Users/alice/docs",
        "token=ghp_1234567890abcdef1234567890",
        "https://colab.research.google.com/drive/abc?token=secret12345",
        "Authorization: Bearer abcdef1234567890",
        "Cookie: session=xyz123",
        "contact=someone@gmail.com",
    ]
    for sample in dirty_samples:
        findings = process_safety.scan_for_forbidden_leaks(sample)
        assert findings, f"Sanitizer failed to catch: {sample!r}"

    clean = '{"status": "passed", "scratch": "/content/gafime-scratch", "repo": "onlyxItachi/GAFIME"}'
    assert process_safety.scan_for_forbidden_leaks(clean) == []


def test_owned_subprocess_timeout_triggers_pidfd_cleanup(tmp_path: Path) -> None:
    env = process_safety.build_isolated_python_env(tmp_path)
    res = process_safety.run_owned_subprocess(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=env,
        timeout_s=0.3,
    )
    assert res["timed_out"] is True
    assert res["cleanup"]["supported"] is True
    assert res["cleanup"]["verified_stopped"] is True
    assert res["cleanup"]["remaining_observed_pids"] == []


def test_drive_sync_verifies_sha256_and_skips_venvs(tmp_path: Path) -> None:
    local = tmp_path / "local"
    drive = tmp_path / "drive"
    (local / "records").mkdir(parents=True)
    (local / "v1-venv").mkdir(parents=True)
    (local / "records" / "r1.json").write_text('{"ok": true}\n', encoding="utf-8")
    (local / "v1-venv" / "ignored.bin").write_bytes(b"should_not_sync")
    (local / "records" / "partial.tmp").write_text("temp", encoding="utf-8")

    receipt = drive_sync.sync_directory_tree(local, drive)
    assert receipt["file_count"] == 1
    assert (drive / "records" / "r1.json").is_file()
    assert not (drive / "v1-venv").exists()
    assert not (drive / "records" / "partial.tmp").exists()
    assert (drive / "DRIVE_SYNC_RECEIPT.json").is_file()

    cmds = drive_sync.build_workstation_gdrive_stage_commands()
    assert cmds[0]["namespace"] == "readonly"
    assert any(c["step"].startswith("upload_notebook_") for c in cmds)


def test_generated_colab_notebooks_match_byte_for_byte_and_pass_audit(tmp_path: Path) -> None:
    results = build_colab_notebooks.build_all_notebooks(check_only=True)
    assert len(results) == 2

    # Verify JSON metadata presets (G4, H100, A100, L4, T4, CPU) + strict no-fallback GPU guard.
    for preset_name, expected in build_colab_notebooks.COLAB_RUNTIME_PRESETS.items():
        emitted = build_colab_notebooks.emit_preset_notebooks(
            preset=preset_name, output_dir=tmp_path / preset_name, python_version="3.14"
        )
        assert len(emitted) == 2
        import json as _json

        qual_nb = _json.loads(emitted[0][0].read_text(encoding="utf-8"))
        assert qual_nb["metadata"]["language_info"]["version"] == "3.14"
        if expected["gpuType"]:
            assert qual_nb["metadata"]["accelerator"] == "GPU"
            assert qual_nb["metadata"]["colab"]["gpuType"] == expected["gpuType"]
        else:
            assert "accelerator" not in qual_nb["metadata"]
            assert "gpuType" not in qual_nb["metadata"]["colab"]
        if expected["machine_shape"] == "hm":
            assert qual_nb["metadata"]["colab"]["machine_shape"] == "hm"
        cell1_src = "".join(qual_nb["cells"][1]["source"])
        assert f'REQUIRE_GPU_PATTERN = "{expected["expected_gpu_pattern"]}"' in cell1_src
        assert "GPU_MISMATCH_NO_FALLBACK" in cell1_src

    # Verify strict GAFIME AGENT.md repository layout compliance (no top-level benchmarks/ dir).
    assert not (REPO_ROOT / "benchmarks").exists()

    audit = orchestrator.verify_evidence_directory(
        REPO_ROOT / "docs" / "evidence" / "v1.0.0-colab",
        manifest_path=REPO_ROOT / "docs" / "evidence" / "v1.0.0-colab" / "EVIDENCE_MANIFEST.json",
    )
    assert audit["status"] == "passed", audit


def test_colab_mcp_entry_self_test_passes_offline() -> None:
    script = REPO_ROOT / "tests" / "heterogeneous_characterization" / "colab_mcp_entry.py"
    res = subprocess.run(
        [sys.executable, str(script), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert colab_mcp_entry.normalize_notebook_path("drive/test123") == "/drive/test123"
