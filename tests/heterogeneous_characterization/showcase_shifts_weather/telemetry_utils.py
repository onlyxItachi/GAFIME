"""GIL-immune 1Hz OS-subprocess nvidia-smi telemetry collector and /proc memory reader."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List


def read_proc_memory_mib() -> Dict[str, float]:
    out = {"rss_mib": 0.0, "hwm_mib": 0.0}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["rss_mib"] = round(int(line.split()[1]) / 1024.0, 2)
                elif line.startswith("VmHWM:"):
                    out["hwm_mib"] = round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return out


class GpuTelemetrySampler:
    """Spawn an independent ``nvidia-smi -l <sec>`` process immune to Python GIL stalls."""

    FIELDS = (
        "timestamp",
        "power.draw",
        "temperature.gpu",
        "clocks.sm",
        "clocks.mem",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "pstate",
    )

    def __init__(self, interval_s: float = 1.0, csv_path: str | Path | None = None) -> None:
        self.interval_s = max(1, int(round(interval_s)))
        self.csv_path = (
            Path(csv_path)
            if csv_path is not None
            else Path(f"/tmp/gafime_gpu_tel_{os.getpid()}_{time.monotonic_ns()}.csv")
        )
        self._own_tmp = csv_path is None
        self._proc: subprocess.Popen | None = None
        self._fh = None
        self._t0 = 0.0
        self._t1 = 0.0

    def __enter__(self) -> "GpuTelemetrySampler":
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic()
        self._fh = open(self.csv_path, "w", encoding="utf-8")
        cmd = [
            "nvidia-smi",
            f"--query-gpu={','.join(self.FIELDS)}",
            "--format=csv,noheader,nounits",
            "-l",
            str(self.interval_s),
        ]
        self._proc = subprocess.Popen(cmd, stdout=self._fh, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._t1 = time.monotonic()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    def summary(self) -> Dict[str, Any]:
        dur = max(1e-6, self._t1 - self._t0)
        samples: List[Dict[str, Any]] = []
        if self.csv_path.exists():

            def _parse(val: str) -> float | None:
                try:
                    return float(val.strip())
                except ValueError:
                    return None

            with open(self.csv_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = [p.strip() for p in line.strip().split(",")]
                    if len(parts) < 10:
                        continue
                    samples.append(
                        {
                            "timestamp": parts[0],
                            "power_w": _parse(parts[1]),
                            "temp_c": _parse(parts[2]),
                            "sm_clock_mhz": _parse(parts[3]),
                            "mem_clock_mhz": _parse(parts[4]),
                            "gpu_util_pct": _parse(parts[5]),
                            "mem_util_pct": _parse(parts[6]),
                            "vram_used_mib": _parse(parts[7]),
                            "vram_total_mib": _parse(parts[8]),
                            "pstate": parts[9],
                        }
                    )
        if self._own_tmp and self.csv_path.exists():
            try:
                self.csv_path.unlink()
            except OSError:
                pass

        if not samples:
            return {
                "sampler_mode": "os_subprocess_1hz_gil_free",
                "duration_s": round(dur, 4),
                "n_samples": 0,
                "proc_mem": read_proc_memory_mib(),
            }

        def _stats(key: str) -> Dict[str, float] | None:
            vals = [s[key] for s in samples if s.get(key) is not None]
            if not vals:
                return None
            s_vals = sorted(vals)
            return {
                "mean": round(sum(vals) / len(vals), 2),
                "max": round(max(vals), 2),
                "min": round(min(vals), 2),
                "p50": round(s_vals[len(s_vals) // 2], 2),
            }

        p_vals = [s["power_w"] for s in samples if s.get("power_w") is not None]
        mean_p = sum(p_vals) / len(p_vals) if p_vals else 0.0
        energy_j = mean_p * dur
        return {
            "sampler_mode": "os_subprocess_1hz_gil_free",
            "duration_s": round(dur, 4),
            "n_samples": len(samples),
            "energy_joules": round(energy_j, 2),
            "energy_wh": round(energy_j / 3600.0, 5),
            "power_w": _stats("power_w"),
            "temp_c": _stats("temp_c"),
            "sm_clock_mhz": _stats("sm_clock_mhz"),
            "mem_clock_mhz": _stats("mem_clock_mhz"),
            "gpu_util_pct": _stats("gpu_util_pct"),
            "mem_util_pct": _stats("mem_util_pct"),
            "vram_used_mib": _stats("vram_used_mib"),
            "proc_mem": read_proc_memory_mib(),
        }
