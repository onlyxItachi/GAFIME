"""Statistical summaries, bootstrap confidence intervals, and GAFIME regression verdicts.

Implements deterministic, standard-library-only statistical summaries matching
GAFIME's release measurement contract:
- Preserve every raw sample alongside summary statistics (never silently drop
  outliers or rescale recorded samples).
- Deterministic seeded percentile bootstrap CIs for medians and paired ratios.
- GAFIME regression classification policy:
  - Upper 95% CI bound <= +1.0% regression -> ``clean``
  - Lower 95% CI bound >  +3.0% regression -> ``blocking_regression``
  - Lower 95% CI bound >  +1.0% regression -> ``investigate_regression``
  - Otherwise (interval overlaps the +1.0% boundary) -> ``inconclusive``
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Dict, List, Sequence


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile on an already-sorted non-empty sequence."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty sequence")
    if q <= 0.0:
        return float(sorted_values[0])
    if q >= 1.0:
        return float(sorted_values[-1])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize_samples(
    samples: Sequence[float],
    *,
    unit: str = "ns",
    bootstrap_resamples: int = 2000,
    seed: int = 20261129,
) -> Dict[str, Any]:
    """Compute robust summary statistics and deterministic 95% bootstrap CI of the median."""
    clean = [float(x) for x in samples]
    if not clean:
        raise ValueError("At least one sample is required")
    if not all(math.isfinite(x) for x in clean):
        raise ValueError("All timing samples must be finite")

    ordered = sorted(clean)
    n = len(ordered)
    median = float(statistics.median(ordered))
    mean = float(statistics.fmean(ordered))
    stdev = float(statistics.stdev(ordered)) if n >= 2 else 0.0
    abs_devs = sorted(abs(x - median) for x in ordered)
    mad = float(statistics.median(abs_devs))
    p05 = _percentile(ordered, 0.05)
    p25 = _percentile(ordered, 0.25)
    p75 = _percentile(ordered, 0.75)
    p95 = _percentile(ordered, 0.95)
    iqr = p75 - p25

    if n == 1 or bootstrap_resamples <= 0:
        ci_low = median
        ci_high = median
    else:
        rng = random.Random(seed)
        boot_medians: List[float] = []
        for _ in range(bootstrap_resamples):
            draw = [ordered[rng.randrange(n)] for _ in range(n)]
            boot_medians.append(float(statistics.median(draw)))
        boot_medians.sort()
        ci_low = _percentile(boot_medians, 0.025)
        ci_high = _percentile(boot_medians, 0.975)

    return {
        "unit": unit,
        "count": n,
        "min": ordered[0],
        "p05": p05,
        "p25": p25,
        "median": median,
        "mean": mean,
        "p75": p75,
        "p95": p95,
        "max": ordered[-1],
        "stdev": stdev,
        "iqr": iqr,
        "mad": mad,
        "median_ci95_low": ci_low,
        "median_ci95_high": ci_high,
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(seed),
        "raw_samples": clean,
    }


def compare_latency_distributions(
    baseline_samples: Sequence[float],
    candidate_samples: Sequence[float],
    *,
    bootstrap_resamples: int = 5000,
    seed: int = 20261129,
    investigate_pct: float = 1.0,
    blocking_pct: float = 3.0,
) -> Dict[str, Any]:
    """Compare baseline vs candidate latency distributions (lower latency is better).

    Computes:
    - ``speedup = median(baseline) / median(candidate)`` (>1.0 means candidate is faster)
    - ``delta_pct = ((median(candidate) / median(baseline)) - 1.0) * 100``
      (positive means candidate is slower / regressed; negative means faster)
    - Bootstrap 95% CI on ``delta_pct`` and ``speedup``.
    - Verdict under GAFIME's 1% / 3% release policy.
    """
    base = [float(x) for x in baseline_samples]
    cand = [float(x) for x in candidate_samples]
    if not base or not cand:
        raise ValueError("Both baseline and candidate sample sequences must be non-empty")
    if any(not math.isfinite(x) or x <= 0.0 for x in base + cand):
        raise ValueError("Latency samples must be positive finite numbers")

    base_med = float(statistics.median(base))
    cand_med = float(statistics.median(cand))
    ratio = cand_med / base_med
    speedup = base_med / cand_med
    delta_pct = (ratio - 1.0) * 100.0

    rng = random.Random(seed)
    n_b, n_c = len(base), len(cand)
    deltas: List[float] = []
    speedups: List[float] = []
    for _ in range(max(1, int(bootstrap_resamples))):
        b_draw = [base[rng.randrange(n_b)] for _ in range(n_b)]
        c_draw = [cand[rng.randrange(n_c)] for _ in range(n_c)]
        bm = float(statistics.median(b_draw))
        cm = float(statistics.median(c_draw))
        deltas.append(((cm / bm) - 1.0) * 100.0)
        speedups.append(bm / cm)
    deltas.sort()
    speedups.sort()

    delta_ci_low = _percentile(deltas, 0.025)
    delta_ci_high = _percentile(deltas, 0.975)
    speedup_ci_low = _percentile(speedups, 0.025)
    speedup_ci_high = _percentile(speedups, 0.975)

    if delta_ci_low > blocking_pct:
        verdict = "blocking_regression"
    elif delta_ci_low > investigate_pct:
        verdict = "investigate_regression"
    elif delta_ci_high <= investigate_pct:
        verdict = "clean"
    else:
        verdict = "inconclusive"

    return {
        "baseline_median": base_med,
        "candidate_median": cand_med,
        "speedup": speedup,
        "speedup_ci95_low": speedup_ci_low,
        "speedup_ci95_high": speedup_ci_high,
        "delta_pct": delta_pct,
        "delta_pct_ci95_low": delta_ci_low,
        "delta_pct_ci95_high": delta_ci_high,
        "verdict": verdict,
        "thresholds": {
            "investigate_pct": investigate_pct,
            "blocking_pct": blocking_pct,
        },
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_seed": int(seed),
    }


def trapezoidal_energy_joules(
    power_samples_w: Sequence[tuple[float, float]],
    window_start_s: float,
    window_end_s: float,
) -> Dict[str, Any]:
    """Integrate timestamped power samples (seconds, watts) over ``[window_start_s, window_end_s]``.

    Never fabricates a fallback wattage when samples are missing.
    """
    wall_s = window_end_s - window_start_s
    if wall_s <= 0.0:
        raise ValueError(f"Non-positive timing window: {wall_s}")
    valid = [
        (float(ts), float(pw))
        for ts, pw in power_samples_w
        if math.isfinite(ts) and math.isfinite(pw) and pw >= 0.0
    ]
    if not valid:
        return {
            "status": "unavailable",
            "reason": "no_power_samples_collected",
            "energy_joules": None,
            "avg_watts": None,
            "peak_watts": None,
            "min_watts": None,
            "sample_count": 0,
            "window_seconds": wall_s,
        }

    valid.sort(key=lambda item: item[0])
    in_window = [(ts, pw) for ts, pw in valid if window_start_s <= ts <= window_end_s]
    before = [pw for ts, pw in valid if ts < window_start_s]
    after = [pw for ts, pw in valid if ts > window_end_s]

    boundary_start_w = before[-1] if before else valid[0][1]
    boundary_end_w = after[0] if after else valid[-1][1]
    points = sorted(
        [(window_start_s, boundary_start_w), *in_window, (window_end_s, boundary_end_w)],
        key=lambda item: item[0],
    )

    energy_j = 0.0
    for idx in range(len(points) - 1):
        t0, p0 = points[idx]
        t1, p1 = points[idx + 1]
        dt = max(t1 - t0, 0.0)
        energy_j += 0.5 * (p0 + p1) * dt

    watts_list = [pw for _, pw in points]
    return {
        "status": "measured",
        "energy_joules": energy_j,
        "avg_watts": energy_j / wall_s,
        "peak_watts": max(watts_list),
        "min_watts": min(watts_list),
        "sample_count": len(valid),
        "in_window_sample_count": len(in_window),
        "window_seconds": wall_s,
    }
