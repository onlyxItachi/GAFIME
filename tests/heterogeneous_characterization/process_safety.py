"""Process ownership, pidfd cleanup, atomic persistence, and secret-leak redaction.

Adapted from the operational safety discipline proven in prior Colab automation:
- Subprocesses spawned by this framework run in their own session
  (``start_new_session=True``) tagged with an unguessable per-run environment
  marker (``GAFIME_BENCH_OWNER``).
- Cleanup pins owned descendants via Linux ``os.pidfd_open`` with before/after
  ``/proc/<pid>/stat`` and ``/proc/<pid>/environ`` identity verification to
  eliminate PID-reuse TOCTOU races. Blind ``pkill`` or process-name hunting is
  strictly prohibited.
- C1 cache preservation: never auto-delete arbitrary cache or ``/tmp`` folders
  unless unbroken per-run ownership is proven.
- Evidence sanitizer blocks credentials, browser cookies, Colab proxy tokens,
  signed private URLs, personal emails, and host home paths before commit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import subprocess
import time
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


OWNER_ENV = "GAFIME_BENCH_OWNER"

# Patterns that must never appear in committed notebooks, compact GitHub
# evidence, or handoff artifacts.
FORBIDDEN_LITERAL_PATTERNS: Tuple[str, ...] = (
    "/home/",
    "/mnt/c/",
    "/Users/",
    "C:\\Users",
    "C:/Users",
    "ghp_",
    "gho_",
    "ghs_",
    "github_pat_",
    "AIza",
    "ya29.",
    "@gmail.com",
    "colab-proxy-token",
    "authuser=",
)

FORBIDDEN_REGEX_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "colab_ws_or_proxy_token_url",
        re.compile(
            r"https?://[^\s\"']*(?:colab\.research\.google\.com|prod\.r\.colab\.dev)[^\s\"']*[#?&](?:token|auth|session|proxy|ws_token|access_token)=[^\s\"']+",
            re.IGNORECASE,
        ),
    ),
    (
        "signed_private_url",
        re.compile(
            r"https?://[^\s\"']*[?&](?:X-Amz-Signature|X-Goog-Signature|Signature|sig)=[A-Za-z0-9%._-]{16,}",
            re.IGNORECASE,
        ),
    ),
    (
        "bearer_or_api_key_header",
        re.compile(r"Authorization\s*:\s*Bearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
    ),
    (
        "cookie_header",
        re.compile(r"(?:^|\n)\s*(?:Set-Cookie|Cookie)\s*:\s*\S+", re.IGNORECASE),
    ),
    (
        "owner_env_leak",
        re.compile(r"GAFIME_BENCH_OWNER=[A-Za-z0-9_\-]{12,}"),
    ),
)


def new_owner_marker() -> str:
    """Generate an unguessable per-run ownership marker."""
    return secrets.token_urlsafe(32)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes atomically via sibling temp file and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically."""
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    """Serialize ``obj`` deterministically as UTF-8 JSON and atomically replace ``path``."""
    payload = json.dumps(obj, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    atomic_write_text(path, payload)


def scan_for_forbidden_leaks(text: str) -> List[str]:
    """Return a list of forbidden leak findings in ``text`` (empty list means clean)."""
    findings: List[str] = []
    for literal in FORBIDDEN_LITERAL_PATTERNS:
        if literal in text:
            findings.append(f"forbidden_literal:{literal}")
    for label, pattern in FORBIDDEN_REGEX_PATTERNS:
        if pattern.search(text):
            findings.append(f"forbidden_regex:{label}")
    return findings


def assert_no_forbidden_leaks(text: str, *, context: str = "artifact") -> None:
    """Raise ``ValueError`` if ``text`` contains credentials, tokens, or host paths."""
    findings = scan_for_forbidden_leaks(text)
    if findings:
        raise ValueError(
            f"Leak sanitizer rejected {context}: {', '.join(findings)}"
        )


def redact_sensitive_text(text: str) -> str:
    """Best-effort redaction for raw diagnostic logs before committing compact excerpts."""
    redacted = text
    for label, pattern in FORBIDDEN_REGEX_PATTERNS:
        redacted = pattern.sub(f"<REDACTED:{label}>", redacted)
    redacted = re.sub(r"/(?:home|Users)/[^/\s\"']+", "<REDACTED_HOME>", redacted)
    redacted = re.sub(r"/mnt/[a-zA-Z]/Users/[^/\s\"']+", "<REDACTED_WIN_HOME>", redacted)
    redacted = re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", "<REDACTED_WIN_HOME>", redacted)
    return redacted


def build_isolated_python_env(
    scratch_root: Path,
    *,
    base_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    owner_marker: str | None = None,
    preserve_ld_library_path: bool = True,
) -> Dict[str, str]:
    """Construct a clean, reproducible subprocess environment for isolated workers."""
    src = dict(os.environ if base_env is None else base_env)
    for var in (
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "PIP_EXTRA_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "UV_INDEX",
        "UV_DEFAULT_INDEX",
        "UV_INDEX_URL",
        "GAFIME_CUDA_V1_LIB",
        "GAFIME_ROCM_V1_LIB",
        "GAFIME_METAL_V1_LIB",
        "GAFIME_METAL_V1_METALLIB",
        "GAFIME_CUDA_RT_V1_LIB",
        "GAFIME_V1_BOUNDARY_MODULE",
        "RAYON_NUM_THREADS",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        src.pop(var, None)
    if not preserve_ld_library_path:
        src.pop("LD_LIBRARY_PATH", None)

    scratch = Path(scratch_root)
    tmp_dir = scratch / "tmp"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    src.update(
        {
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_INDEX_URL": "https://pypi.org/simple",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "DO_NOT_TRACK": "1",
            "TMPDIR": str(tmp_dir),
        }
    )
    if owner_marker:
        src[OWNER_ENV] = owner_marker
    if extra_env:
        src.update({str(k): str(v) for k, v in extra_env.items()})
    return src


def _proc_identity(entry: Path) -> Tuple[str, str, int, int]:
    """Read ``(state, starttime, pgrp, sid)`` from ``/proc/<pid>/stat``."""
    fields = (entry / "stat").read_text(encoding="utf-8").rpartition(")")[2].split()
    return fields[0], fields[19], int(fields[2]), int(fields[3])


def _owned_pidfds(
    session_id: int, marker: str, *, proc_root: Path = Path("/proc")
) -> Tuple[Dict[int, int], bool]:
    """Pin owned live descendant PIDs via ``os.pidfd_open`` with before/after TOCTOU verification."""
    handles: Dict[int, int] = {}
    complete = True
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return handles, False

    expected = f"{OWNER_ENV}={marker}".encode("utf-8")
    for entry in entries:
        if not entry.name.isdecimal():
            continue
        fd: int | None = None
        try:
            before = _proc_identity(entry)
            # Dead/zombie tasks (Z/X) have already released their mm_struct and
            # cannot be read via /proc/<pid>/environ; they are no longer running.
            if before[0] in {"Z", "X"}:
                continue
            if session_id not in before[2:]:
                continue
            environ_bytes = (entry / "environ").read_bytes().split(b"\0")
            if expected not in environ_bytes:
                continue
            fd = os.pidfd_open(int(entry.name), 0)
            after = _proc_identity(entry)
            if after[0] in {"Z", "X"}:
                os.close(fd)
                continue
            after_env = (entry / "environ").read_bytes().split(b"\0")
            if before[1:] != after[1:] or expected not in after_env:
                os.close(fd)
                continue
            handles[fd] = int(entry.name)
        except (FileNotFoundError, ProcessLookupError):
            if fd is not None:
                os.close(fd)
        except (OSError, ValueError, IndexError):
            complete = False
            if fd is not None:
                os.close(fd)
    return handles, complete


def _wait_pidfds(handles: Iterable[int], timeout_s: float) -> bool:
    """Wait until all pinned pidfds exit or ``timeout_s`` expires."""
    pending = set(handles)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            ready, _, _ = select.select(list(pending), [], [], remaining)
        except (OSError, ValueError):
            return False
        pending.difference_update(ready)
    return True


def stop_owned_descendants(
    session_id: int,
    marker: str,
    *,
    term_timeout_s: float = 15.0,
    kill_timeout_s: float = 5.0,
    proc_root: Path = Path("/proc"),
) -> Dict[str, Any]:
    """Gracefully terminate and verify teardown of owned descendants without blind ``pkill``."""
    if (
        not hasattr(os, "pidfd_open")
        or not hasattr(signal, "pidfd_send_signal")
        or not proc_root.is_dir()
    ):
        return {
            "supported": False,
            "scan_complete": False,
            "signalled_pids": [],
            "remaining_observed_pids": [],
            "verified_stopped": False,
        }

    complete = True
    signalled: set[int] = set()
    for sig, wait_s in (
        (signal.SIGTERM, term_timeout_s),
        (signal.SIGKILL, kill_timeout_s),
    ):
        handles, scanned = _owned_pidfds(session_id, marker, proc_root=proc_root)
        complete = complete and scanned
        try:
            for fd, pid in handles.items():
                try:
                    signal.pidfd_send_signal(fd, sig)
                    signalled.add(pid)
                except ProcessLookupError:
                    pass
                except OSError:
                    complete = False
            if handles:
                _wait_pidfds(handles, wait_s)
        finally:
            for fd in handles:
                os.close(fd)

    remaining, scanned = _owned_pidfds(session_id, marker, proc_root=proc_root)
    try:
        return {
            "supported": True,
            "scan_complete": bool(complete and scanned),
            "signalled_pids": sorted(signalled),
            "remaining_observed_pids": sorted(remaining.values()),
            "verified_stopped": bool(complete and scanned and not remaining),
        }
    finally:
        for fd in remaining:
            os.close(fd)


def run_owned_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path | None = None,
    timeout_s: float = 600.0,
    max_stream_bytes: int = 16 * 1024 * 1024,
) -> Dict[str, Any]:
    """Run a single isolated subprocess in its own session with bounded output and pidfd teardown."""
    marker = env.get(OWNER_ENV) or new_owner_marker()
    run_env = dict(env)
    run_env[OWNER_ENV] = marker

    t0 = time.monotonic()
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    session_id = proc.pid
    timed_out = False
    try:
        stdout_b, stderr_b = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        stop_report = stop_owned_descendants(
            session_id, marker, term_timeout_s=5.0, kill_timeout_s=3.0
        )
        try:
            stdout_b, stderr_b = proc.communicate(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout_b, stderr_b = proc.communicate()
    else:
        stop_report = stop_owned_descendants(
            session_id, marker, term_timeout_s=2.0, kill_timeout_s=1.0
        )

    elapsed_s = time.monotonic() - t0
    stdout_truncated = len(stdout_b) > max_stream_bytes
    stderr_truncated = len(stderr_b) > max_stream_bytes
    stdout_text = stdout_b[:max_stream_bytes].decode("utf-8", errors="replace")
    stderr_text = stderr_b[:max_stream_bytes].decode("utf-8", errors="replace")

    return {
        "pid": session_id,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_seconds": elapsed_s,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
        "cleanup": stop_report,
    }
