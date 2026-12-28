"""Installed Core fixed-MI maxT witness. No timing or native builds.

From a clean campaign wheel directory run

    env/bin/python -IB /checkout/tests/release_measure/check_unary_facts.py

Compare the JSON "checks" field across builds. The adjacent build receipt
binds source, tree, wheel and extension. The public controls use the same
metric kernels, so also check their scores against independent integer
tables. All significance comparisons are exact, including positive ties.
"""

from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

from gafime import ComputeBudget, EngineConfig, GafimeEngine

DRIVER = runpy.run_path(str(Path(__file__).with_name("time_draw_axes.py")))
require = DRIVER["require"]
ROWS, SEED, DRAWS = 47, 7, 20


def fixture(dtype):
    # In the first complete 47-row arrangements each feature has 13 highs,
    # the target has 11 and their intersections are 7 and 1.
    x = np.zeros((ROWS, 2), dtype=dtype)
    x[::2] = -0.0
    x[:13, 0] = x[13:26, 1] = 1
    tie = np.zeros(ROWS, dtype=dtype)
    tie[::2] = -0.0
    tie[2:9] = tie[13] = tie[39:42] = 1
    changed = np.full(ROWS, 4, dtype=dtype)
    changed[:7] = changed[13] = changed[26:29] = 8
    tiny = tie.copy()
    tiny[tie > 0] = np.finfo(dtype).smallest_subnormal
    yield x, {"tie": tie, "changed": changed, "tiny": tiny}

    # When the missing row reaches 34, the second column's maximum falls
    # from 4 to 1. Keeping [0,4] would put all valid rows in the low bin.
    masked = x.copy()
    masked[34, 1] = 4
    missing = tie.copy()
    missing[46] = np.nan
    yield masked, {"outlier": tie, "missing": missing}

    # Shorter than an AVX2 vector. Both ranges have the minimum positive
    # span in the input type, including mixed mode's binary32 storage.
    short = np.zeros((7, 2), dtype=dtype)
    short[::2] = -0.0
    short[:3, 0] = short[3:6, 1] = np.finfo(dtype).smallest_subnormal
    yield short, {"scalar": short[:, 0].copy()}


def reference(column, target):
    # For these two-bin fixtures the upper bin is precisely the paired
    # maximum, even when level 1 is present below the midpoint of [0,4].
    # With a subnormal span the reciprocal overflows. The kernel clamps
    # 0 * inf (NaN) to bin 0 and a positive infinity to bin 1.
    valid = np.isfinite(target)
    col, y = column[valid], target[valid]
    high_x, high_y = col == col.max(), y == y.max()
    n, a, b, h = (
        len(y),
        int(high_x.sum()),
        int(high_y.sum()),
        int((high_x & high_y).sum()),
    )
    table = (n - a - b + h, b - h, a - h, h)
    mi = sum(
        c / n * math.log(c * n / (rx * cy))
        for c, rx, cy in zip(table, (n - a, n - a, a, a), (n - b, b, n - b, b))
        if c
    )
    return table, max(0.0, mi - 0.5 / n) / math.log(2)


def explicit(config, x, y, name):
    # Rebuild every null with significance disabled.
    plain = replace(config, permutation_tests=0)
    replay = GafimeEngine(plain).compile(x, y)
    tables, rows = [], []
    try:
        for draw in range(-1, DRAWS):
            target = y if draw < 0 else DRIVER["shuffled"](y, draw, SEED)
            if draw >= 0:
                replay.update_target(target)
            result = replay.analyze()
            require(not result.permutations, "unexpected null significance")
            values = DRIVER["snapshot"](result, plain, 2, "fixed")[:, 0]
            expected, scores = zip(*(reference(col, target) for col in x.T))
            tolerance = 3e-7 if config.precision == "fp32" else 2e-15
            require(np.allclose(values, scores, rtol=0, atol=tolerance), "counted MI")
            if name == "missing":
                require(bool(np.isnan(target[34])) == (draw == 9), "moving mask")
            rows.append(values.copy())
            tables.append(expected)
    finally:
        replay.close()

    observed = rows[0]
    maxima = np.max(rows[1:], axis=1)
    hits = np.flatnonzero(maxima >= observed[0]).tolist()
    positive, expected_hits, second_count = {
        "tie": (10, [9], 4),
        "changed": (13, [], 7),
        "tiny": (10, [9], 4),
        "outlier": (8, [], 20),
        "missing": (8, [9], 20),
        "scalar": (14, [], 4),
    }[name]
    require(
        np.count_nonzero(maxima) == positive and hits == expected_hits, "null schedule"
    )
    if hits:
        # Draw 9, counted from zero, has the same positive table only in
        # the hidden second feature. Dropping it changes 2/21 to 1/21.
        require(
            tables[10][1] == tables[0][0] and rows[10][1] == observed[0] > rows[10][0],
            "positive tie",
        )
    counts = (maxima[:, None] >= observed).sum(axis=0)
    require(counts[1] == second_count, "second-column exceedances")
    p = (counts + 1).astype(observed.dtype) / observed.dtype.type(DRAWS + 1)
    return dict(
        observed=observed.tolist(),
        maxima=maxima.tolist(),
        hits=hits,
        p=p.tolist(),
        score_bytes=sha256(np.stack(rows).data).hexdigest(),
    )


def verify_report(result, trial, expected):
    top = trial.significance_top_n
    scores = DRIVER["snapshot"](result, trial, 2, "fixed")
    require(scores[:, 0].tolist() == expected["observed"], "observed scores")
    require(
        result.interactions.native_handle.significance_rows() == list(range(top)),
        "selection",
    )
    require(
        [(r.combo, r.candidate_id, r.p_values) for r in result.permutations]
        == [
            ((j,), f"interaction:{j}", {"mutual_info": expected["p"][j]})
            for j in range(top)
        ],
        "maxT p-values",
    )
    detected = min(expected["p"][:top]) <= trial.permutation_p_threshold
    require(
        result.decision.signal_detected is detected
        and detected == (not expected["hits"]),
        "decision",
    )


def check(profile):
    config = EngineConfig(
        backend="core",
        precision=profile,
        metric_names=("mutual_info",),
        mi_approximate=True,
        mi_bins=2,
        random_seed=SEED,
        permutation_tests=DRAWS,
        num_repeats=1,
        permutation_p_threshold=0.05,
        significance_top_n=2,
        budget=ComputeBudget(max_comb_size=1, keep_in_vram=False),
    )
    checks = {}
    for x, targets in fixture(np.float64 if profile == "fp64" else np.float32):
        for name, y in targets.items():
            checks[name] = explicit(config, x, y, name)
        first = next(iter(targets))
        for top in (1, 2):
            trial = replace(config, significance_top_n=top)
            plan = GafimeEngine(trial).compile(x, targets[first])
            try:
                for step, name in enumerate([*targets, first]):
                    if step:
                        plan.update_target(targets[name])
                    for _ in range(2):
                        verify_report(plan.analyze(), trial, checks[name])
            finally:
                plan.close()
    require(checks["tie"] == checks["tiny"], "tiny span")
    require(checks["changed"]["observed"] == checks["tie"]["observed"], "replacement")
    return checks


def main():
    root = Path(sys.prefix).resolve().parent
    receipt = (root / "receipt").read_text().splitlines()
    digest, wheel = receipt[2].split()
    _, info = DRIVER["identity"](
        SimpleNamespace(source=receipt[0], wheel=root / wheel, reverse=False)
    )
    require(
        info["wheel"] == digest and info["extension"] == receipt[12], "installation"
    )
    info.update(
        tree=receipt[1], witness=sha256(Path(__file__).read_bytes()).hexdigest()
    )
    checks = {profile: check(profile) for profile in ("mixed", "fp32", "fp64")}
    print(json.dumps(dict(identity=info, checks=checks), allow_nan=False))


if __name__ == "__main__":
    main()
