"""Compare installed Core wheels. Save stdout and stderr separately for each run."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import sys


HERE = Path(__file__).resolve()
HELPERS = {
    "inst69.py": "e7e5ddd0444d61f3901a955e9a054304d71897aa412da36ac39ff34d85a07c74",
    "inst72.py": "d43c1177e81055da9d674fb49fb396fcae1bfe5b6c9d8dc093504d35e6fd1b4f",
}
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--source", required=True)
ap.add_argument("--wheel", type=Path, required=True)
ap.add_argument("--sha256", required=True)
ap.add_argument("--workers", type=int, required=True, choices=(1, 2))
ap.add_argument("--helper", type=Path, default=HERE.parents[1] / "v1.1-observed-target-ranks")
args = ap.parse_args()
if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
        and sys.implementation.name == "cpython" and sys.byteorder == "little"):
    raise SystemExit("Run little-endian CPython -IB with assertions enabled")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


assert re.fullmatch("[0-9a-f]{40}", args.source) and not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
assert args.wheel.is_absolute() and args.wheel.suffix == ".whl"
wheel = sha(args.wheel)
assert wheel == args.sha256.lower()
for name, pin in HELPERS.items():
    assert sha(args.helper / name) == pin
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
    os.environ[key] = "1"
os.environ["RAYON_NUM_THREADS"] = str(args.workers)

import numpy as np
import gafime
from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py, recipes
from gafime.recipes import FeatureRecipe as R, FeatureTerm as T
from gafime.subfunctions import core_mutual_info

# Both historical helpers set Rayon to one at import. Restore the request
# before any compilation or scoring. Their command-line blocks do not run.
h, fits = (runpy.run_path(str(args.helper / name)) for name in HELPERS)
os.environ["RAYON_NUM_THREADS"] = str(args.workers)
native = Path(gafime_py.__file__).resolve(strict=True)
assert native.suffix == ".so" and native.parent == Path(gafime.__file__).resolve().parent
assert Path(recipes.__file__).resolve() == native.parent / "recipes.py"
h["installation"](args.wheel)
print(json.dumps(dict(source=args.source, wheel=wheel, native=sha(native), driver=sha(HERE),
                      helpers=HELPERS, workers_requested=args.workers, machine=os.uname().machine,
                      python=sys.version.split()[0], numpy=np.__version__, polars=version("polars")),
                 sort_keys=True), file=sys.stderr)
MI, RHO = h["MI"], h["RHO"]
digest, signature = h["digest"], h["signature"]


def fitted(profile):
    # Include rejected rows between valid fits, shared terms and an identity.
    # inst72 also checks every individual eager fit, replayed values, saved
    # means, failed replacements, stale pulls, ownership and three pull sizes.
    _, x, ys, batch, _ = next(f for f in fits["fixtures"](profile, 128) if f[0] == "reverse")
    bit = T("bit")
    extra = [(R((T("domain"),), output="exp"), 17),
             (R((bit, bit), ("subtract",), "square"), np.zeros_like(ys[0]))]
    out = {name: fits["run"](x, ys, extra + batch, profile, metrics)
           for name, metrics in (("mi", (MI,)), ("joint", (RHO, MI)), ("rank", (RHO,)))}
    # Exactly representable input, but the square overflows in binary32.
    # A subsequent finite transformation must get its own fit and row set.
    wide = x.astype(np.float64)
    wide[23, 0] = 2.**80
    square = wide[:, 0]**2 if profile == "fp64" else 23
    cases = [(R((T("x", "square"),)), square), (R((T("x", "negate"),)), -wide[:, 0])]
    out["storage"] = fits["run"](wide, ys, cases, profile, (MI, RHO))
    if profile != "fp64":
        wide[23, 0] = 2.**140
        family = [r for r, _ in cases]

        def score(x):
            return recipes.score_recipes(x, ys[0], fits["NAMES"], family,
                                         precision=profile, metrics=(MI, RHO))

        out["range"] = fits["rejected"](ValueError, "outside fp32 range", score, wide)
    return out


def independent_mi(x, y, fixed):
    # 128 original rows select four bins. Only adaptive MI changes to
    # two after deletion. Occupied labels alone determine the correction.
    n = len(x)
    if min(len(set(x)), len(set(y))) < 2:
        return 0.

    def labels(v):
        if fixed:
            scale = v.dtype.type(4) / (v.max() - v.min())
            return np.clip((v - v.min()) * scale, 0, 3).astype(int)
        bins = 4 if n == 128 else 2
        if len(set(v)) <= bins:
            return v
        a = np.sort(v)
        mid = a.searchsorted(v, "left") + a.searchsorted(v, "right") - 1
        return mid * bins // (2*n)

    a, b = labels(x), labels(y)
    u, v = Counter(a), Counter(b)
    if min(len(u), len(v)) < 2:
        return 0.
    raw = math.fsum(c * math.log(c*n / (u[i]*v[j])) for (i, j), c in Counter(zip(a, b)).items())
    value = max(0., (raw - (len(u)-1)*(len(v)-1)/2) / n)
    return value / math.log(min(len(u), len(v))) if fixed else value


def check(report, x, y):
    cfg, view = report.config, report.interactions
    lane = np.float32 if cfg.precision == "fp32" else np.float64
    assert report.backend.interaction_arithmetic == report.backend.storage_dtype == x.dtype.name
    assert len(x) == len(y) == 128 and x.dtype == y.dtype
    rows = list(view)
    width = x.shape[1]
    unary = rows[:width]
    assert [r.combo for r in unary] == [(j,) for j in range(width)]
    strength = lambda r: max(map(abs, r.metrics.values()))
    if cfg.enable_time_series_functions:
        source = max(unary, key=strength).combo[0]
        assert report.feature_names[-1] == f"f{source}_lag1"
        x = np.column_stack((x, np.r_[x.dtype.type(np.nan), x[:-1, source]]))
    # Full uncapped pool, stable strength ties then the seeded descriptor
    # shuffle. The order of the first two factors affects prefix overflow.
    k = x.shape[1]
    order = sorted(range(k), key=lambda j: -strength(rows[j]))
    random.Random(cfg.random_seed).shuffle(order)
    expected = [(j,) for j in range(k)]
    for arity in range(2, cfg.budget.max_comb_size + 1):
        expected.extend(combinations(order, arity))
    assert [r.combo for r in rows] == expected
    assert len({r.candidate_id for r in rows}) == len(rows)
    for metric in (None, *dict.fromkeys(cfg.metric_names)):
        key = strength if metric is None else lambda r: r.metrics[metric]
        ranked = sorted(rows, key=key, reverse=True)
        assert list(view.ranked(metric)) == ranked and list(view.top_k(2, metric)) == ranked[:2]
    with np.errstate(invalid="ignore", over="ignore"):
        means = (np.add.accumulate(x, axis=0, dtype=lane)[-1] / lane(len(x))).astype(x.dtype)
        populations = []
        for row in rows:
            c = row.combo
            z = x[:, c[0]]
            if len(c) > 1:
                z = np.ones_like(y)
                for j in c:
                    z *= x[:, j] - means[j]
            bad = not np.isfinite(means[list(c)]).all()
            overflow = 0 if bad else int((~np.isfinite(z)).sum())
            paired = np.isfinite(z) & np.isfinite(y)
            assert row.precision_diagnostics_available
            assert row.source_nonfinite == (bad or not np.isfinite(y).all())
            assert row.interaction_overflow_rows == overflow
            assert row.interaction_overflow_ratio == float(lane(overflow/len(y)))
            populations.append([int(paired.sum()), overflow])
            if RHO in row.metrics:
                assert row.metrics[RHO] == float(h["rho"](z, y, lane))
            if MI in row.metrics:
                score = row.metrics[MI]
                actual = core_mutual_info(z.tobytes(), y.tobytes(), rows=len(y), precision=cfg.precision,
                                          mi_bins=cfg.mi_bins, mi_approximate=cfg.mi_approximate)
                ref = independent_mi(z[paired], y[paired], cfg.mi_approximate)
                assert score == actual and abs(score-ref) <= (2e-6 if lane is np.float32 else 4e-15), (
                    c, score, actual, ref)
    return populations


def temporal(report, x, y):
    cfg = report.config
    lane = np.float32 if cfg.precision == "fp32" else np.float64
    null = replace(cfg, permutation_tests=0)
    draws, maxima = [], []
    for i in range(cfg.permutation_tests):
        words = h["stream"](cfg.random_seed, 0xA5A5A5A5, i)
        shuffled = y.copy()
        for j in range(len(y)-1, 0, -1):
            k = next(words) % (j+1)
            shuffled[j], shuffled[k] = shuffled[k], shuffled[j]
        draw = GafimeEngine(null).analyze(x, shuffled)
        check(draw, x, shuffled)
        draws.append([draw.feature_names[-1], signature(draw, null)])
        maxima.append({m: max(abs(r.metrics[m]) for r in draw.interactions) for m in cfg.metric_names})
    assert any(label != report.feature_names[-1] for label, _ in draws)
    selected = report.interactions.top_k(cfg.significance_top_n)
    for row, p in zip(selected, report.permutations, strict=True):
        assert p.candidate_id == row.candidate_id and p.combo == row.combo
        for m, score in row.metrics.items():
            hits = sum(d[m] >= abs(score) for d in maxima)
            assert p.p_values[m] == float(lane(1+hits) / lane(1+len(maxima)))
    return draws


def run(cfg, x, targets):
    def inputs():
        return digest([cfg, *(v.tobytes().hex() for v in (x, *targets))])

    frozen = inputs()
    cold = replace(cfg, budget=replace(cfg.budget, keep_in_vram=False))
    eager, cached = GafimeEngine(cold), GafimeEngine(cfg)
    outputs, kept, draws = [], [], []
    for y in targets:
        report = eager.analyze(x, y)
        outputs.append(signature(report, cold))
        kept.append(check(report, x, y))
        if cfg.permutation_tests:
            draws.append(temporal(report, x, y))
    assert outputs[0] != outputs[1]
    for t in (0, *range(len(targets)), 0):
        assert signature(cached.analyze(x, targets[t]), cfg) == outputs[t]
    with closing(cached.compile(x, targets[0])) as model:
        first = model.analyze()
        assert signature(first, cfg) == signature(model.analyze(), cfg) == outputs[0]
        fits["rejected"](ValueError, "target length", model.update_target, targets[0][:-1])
        assert signature(model.analyze(), cfg) == outputs[0]
        for t in (*range(1, len(targets)), 0):
            update = targets[t].copy()
            model.update_target(update)
            update.fill(np.nan)
            assert signature(model.analyze(), cfg) == outputs[t]
    assert signature(first, cfg) == outputs[0] and inputs() == frozen
    return dict(inputs=frozen, outputs=outputs, populations=kept, draws=draws)


def cases(profile):
    f = np.float64 if profile == "fp64" else np.float32
    cfg = EngineConfig(backend="core", precision=profile, budget=ComputeBudget(max_comb_size=3),
                       metric_names=(MI, RHO, MI), random_seed=201, permutation_tests=0, num_repeats=1)
    i = np.arange(128) // 2
    sign = np.tile(np.array([1., -1.], dtype=f), 64)
    z = (i % 7).astype(f) * sign
    z[:2] = 7 * sign[:2]
    a, b = ((i*3+5) % 11 - 5).astype(f)*sign, ((i*7+2) % 13 - 6).astype(f)*sign
    x = np.column_stack((z, a, b))
    mask = z.copy()
    mask[11] = np.nan
    targets = (z, mask, z*z, np.ones_like(z))
    yield "complete", cfg, x, targets
    yield "mi", replace(cfg, metric_names=(MI,)), x, targets[:2]
    yield "rank", replace(cfg, metric_names=(RHO,)), x, targets[:2]
    bad = x.copy()
    bad[8, 1] = np.inf
    yield "masks", cfg, bad, targets[:2]
    fixed = replace(cfg, metric_names=(RHO, MI), mi_approximate=True)
    yield "fixed", fixed, x, targets[:2]
    # Exactly zero centers. Moving the two maxima to disjoint row pairs
    # preserves the inconclusive bound but eliminates real overflow.
    big = f(2.**(600 if profile == "fp64" else 80))
    high = z.copy()
    high[:2] = big * sign[:2]
    loose = np.column_stack((high, z, z/big))
    loose[2:4, 1] = big * sign[2:4]
    yield "loose", cfg, loose, targets[:2]
    aligned = np.column_stack((high, high, z/big))
    yield "fixed_overflow", fixed, aligned, targets[:2]
    # Three monotone views tie on both adaptive scores. Choose permutations
    # for (big * big) * tiny and (big * tiny) * big, respectively.
    for name, order in (("overflow", [0, 1, 2]), ("reordered", [0, 2, 1])):
        for seed in range(64):
            sequence = [0, 1, 2]
            random.Random(seed).shuffle(sequence)
            if sequence == order:
                break
        assert sequence == order
        yield name, replace(cfg, random_seed=seed), aligned, targets[:2]
    budget = ComputeBudget(max_comb_size=2, top_k_features_for_time_series=1,
                           max_time_series_candidates=1)
    ts = replace(cfg, budget=budget, enable_time_series_functions=True, time_series_lags=(1,),
                 time_series_windows=(), permutation_tests=9, significance_top_n=3, metric_names=(MI, RHO))
    yield "temporal", ts, x, (z*a, b)


output = {}
for profile in ("fp32", "mixed", "fp64"):
    panel = output[profile] = {"fitted": fitted(profile)}
    for name, cfg, x, targets in cases(profile):
        try:
            panel[name] = run(cfg, x, targets)
        except Exception as exc:
            raise AssertionError((profile, name)) from exc
    for name, n in (("overflow", 2), ("reordered", 0), ("loose", 0)):
        full, missing = panel[name]["populations"]
        assert full[-1] == [128-n, n] and missing[-1] == [127-n, n]
        assert sum(r[1] for r in full[3:6]) == (0 if name == "loose" else 2)
print(json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")))
