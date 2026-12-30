"""Run python -IB inst69.py [--wheel PATH] per installation, then cmp stdout.

One compact JSON document. No timing, source checkout, or private scoring API.
--wheel additionally verifies installed Python and extension bytes before use.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
from zipfile import ZipFile

if not (__debug__ and sys.flags.isolated and sys.implementation.name == "cpython"):
    raise SystemExit("Run with CPython -IB and assertions enabled")
assert not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
    os.environ[key] = "1"

import numpy as np
from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py
from gafime.subfunctions import core_mutual_info

RHO, MI = "spearman", "mutual_info"


def installation(wheel):
    native = Path(gafime_py.__file__).resolve(strict=True)
    package = native.parent
    assert package.name == "gafime" and package.is_relative_to(Path(sys.prefix).resolve())
    if wheel:
        with ZipFile(wheel) as archive:
            files = {p.relative_to(package.parent).as_posix() for p in package.rglob("*.py")}
            names = archive.namelist()
            assert len(names) == len(set(names))
            assert files == {p for p in names if p.startswith("gafime/") and p.endswith(".py")}
            for name in files | {"gafime/" + native.name}:
                assert archive.read(name) == (package.parent / name).read_bytes(), name


def digest(value):
    data = json.dumps(value, default=vars, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def rho(x, y, scalar):
    # Paired deletion precedes both rankings. In doubled units the centered
    # rank is (# lower) - (# higher). The absolute moment sums are bounded by
    # n(n²-1)/3 < 2^24 here, hence even binary32 regrouping is exact.
    def centered(v):
        a = np.sort(v)
        return a.searchsorted(v, "left") + a.searchsorted(v, "right") - len(v)

    assert len(x) == len(y) <= 257
    paired = np.isfinite(x) & np.isfinite(y)
    u, v = centered(x[paired]), centered(y[paired])
    xx, yy, xy = (scalar(t / 4) for t in (u @ u, v @ v, u @ v))
    if not xx or not yy:
        return scalar(0)
    return scalar(max(-1, min(1, xy / np.sqrt(xx * yy))))


def stream(seed, domain, index):
    # SplitMix64, with independent streams for each shuffle or candidate/repeat.
    mask, step = (1 << 64) - 1, 0x9E3779B97F4A7C15

    def mix(z):
        z &= mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    state = mix((seed ^ (domain * step) ^ (index * 0xD1B54A32D192ED03)) + step)
    while True:
        state = (state + step) & mask
        yield mix(state)


def signals(x, cfg, scalar):
    result = {(i,): col for i, col in enumerate(x.T)}
    if cfg.budget.max_comb_size == 2:
        # Materialize the centered product once, before any resampling.
        with np.errstate(over="ignore", invalid="ignore"):
            means = (np.add.accumulate(x, axis=0, dtype=scalar)[-1] / scalar(len(x))).astype(x.dtype)
            z = x - means
            for a, b in combinations(range(x.shape[1]), 2):
                result[a, b] = z[:, a] * z[:, b]
    return result


def family(columns, target, cfg, scalar):
    scores = {c: rho(x, target, scalar) for c, x in columns.items() if len(c) == 1}
    if cfg.budget.max_comb_size == 2:
        order = sorted(range(len(scores)), key=lambda i: (-abs(scores[i,]), i))
        # All joint metric fixtures retain every feature. Only the pure
        # Spearman fixture reduces the pool, separately on every draw.
        retained = order[:cfg.budget.top_features_for_higher_k]
        assert len(retained) == len(order) or cfg.metric_names == (RHO,)
        for pair in combinations(sorted(retained), 2):
            scores[pair] = rho(columns[pair], target, scalar)
    return scores


def identity(row):
    kind, number = row.candidate_id.split(":")
    assert kind == "interaction"
    return int(number)


def verify(report, x, y):
    cfg, view = report.config, report.interactions
    scalar = np.float32 if cfg.precision == "fp32" else np.float64
    columns = signals(x, cfg, scalar)
    scores = family(columns, y, cfg, scalar)
    rows = list(view)
    assert len(rows) == len(scores) == len(set(map(identity, rows)))
    assert sorted(tuple(sorted(r.combo)) for r in rows) == sorted(scores)
    for row in rows:
        combo = tuple(sorted(row.combo))
        signal = columns[combo]
        assert row.metrics[RHO] == float(scores[combo]), (combo, row.metrics, scores[combo])
        if MI in cfg.metric_names:
            # Same estimator, independent materialization and public entry point.
            mi = core_mutual_info(signal.tobytes(), y.tobytes(), rows=len(y),
                                  precision=cfg.precision, mi_bins=cfg.mi_bins,
                                  mi_approximate=cfg.mi_approximate)
            assert row.metrics[MI] == mi, (combo, row.metrics, mi)
            if combo == (3,) and np.array_equal(signal, y):
                # Balanced binary identity gives two occupied diagonal cells.
                assert np.bincount(y.astype(int)).tolist() == [64, 64]
                exact = math.log(2) - 1 / (2 * len(y))
                if cfg.mi_approximate:
                    exact /= math.log(2)
                assert abs(mi - exact) <= (2e-7 if scalar is np.float32 else 1e-15)
        assert row.precision_diagnostics_available
        source_bad = not (np.isfinite(x[:, combo]).all() and np.isfinite(y).all())
        assert row.source_nonfinite == source_bad
        if not source_bad:
            assert row.interaction_overflow_rows == int((~np.isfinite(signal)).sum())

    def strength(row):
        return max(abs(v) if m in ("pearson", RHO) else v for m, v in row.metrics.items())

    selected = sorted(rows, key=lambda r: (-strength(r), identity(r)))[:cfg.significance_top_n]
    for metric in (None, RHO):
        for desc in (False, True):
            def key(r):
                score = strength(r) if metric is None else r.metrics[metric]
                return (-score if desc else score, identity(r))
            order = sorted(rows, key=key)
            assert list(view.ranked(metric, descending=desc)) == order
            assert list(view.top_k(2, metric, descending=desc)) == order[:2]

    p, s = list(report.permutations), list(report.stability)
    for group, enabled in ((p, cfg.permutation_tests > 0), (s, cfg.num_repeats > 1)):
        assert [(identity(r), r.combo) for r in group] == (
            [(identity(r), r.combo) for r in selected] if enabled else [])
    maxima = []
    for draw in range(cfg.permutation_tests):
        words = stream(cfg.random_seed, 0xA5A5A5A5, draw)
        shuffled = y.copy()
        for i in range(len(y) - 1, 0, -1):
            j = next(words) % (i + 1)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        maxima.append(max(map(abs, family(columns, shuffled, cfg, scalar).values())))

    passed = False
    for i, row in enumerate(selected):
        combo = tuple(sorted(row.combo))
        if p:
            hits = sum(int(m >= abs(scores[combo])) for m in maxima)
            want = scalar(hits + 1) / scalar(len(maxima) + 1)
            assert p[i].p_values[RHO] == float(want), (combo, p[i], hits)
        if s:
            samples = []
            for repeat in range(cfg.num_repeats):
                words = stream(cfg.random_seed, 0xB00757A9 ^ identity(row), repeat)
                idx = [next(words) % len(y) for _ in range(len(y))]
                samples.append(rho(columns[combo][idx], y[idx], scalar))
            mean = sum(samples, scalar(0)) / scalar(len(samples))
            std = np.sqrt(sum(((v - mean) * (v - mean) for v in samples), scalar(0))
                          / scalar(len(samples)))
            assert s[i].metrics_mean[RHO] == float(mean), (combo, s[i], samples)
            assert s[i].metrics_std[RHO] == float(std), (combo, s[i], samples)
        for m, value in row.metrics.items():
            significant = not p or p[i].p_values[m] <= float(scalar(cfg.permutation_p_threshold))
            stable = not s or (
                value != 0 and s[i].metrics_mean[m] != 0
                and s[i].metrics_std[m] <= float(scalar(cfg.stability_std_threshold))
            )
            passed |= significant and stable
    assert report.decision.signal_detected == passed
    return [len(rows), len(p), len(s), passed]


def signature(report, cfg):
    b = report.backend
    assert report.config == cfg and b.selected_backend == "core" and not b.is_gpu
    assert b.requested_precision == b.effective_precision == cfg.precision
    assert b.storage_dtype == ("float64" if cfg.precision == "fp64" else "float32")
    assert b.result_dtype == b.reduction_dtype == ("float32" if cfg.precision == "fp32" else "float64")
    values, shape = report.interactions.metric_snapshot()
    assert shape == (len(report.interactions), len(cfg.metric_names))
    assert values.format == ("f" if cfg.precision == "fp32" else "d")
    rows = list(report.interactions)
    public = np.array([[r.metrics[m] for m in cfg.metric_names] for r in rows], dtype=b.result_dtype)
    assert np.isfinite(public).all() and values.tobytes() == public.tobytes()
    return digest([b, report.feature_names, rows, values.hex(), list(report.permutations),
                   list(report.stability), report.warnings, report.decision])


def run(case, cfg, x, a, b):
    names = [case + str(i) for i in range(x.shape[1])]
    cold = replace(cfg, budget=replace(cfg.budget, keep_in_vram=False))
    eager = GafimeEngine(cold)
    expected, checks = [], []
    for target in (a, b):
        report = eager.analyze(x, target, names)
        expected.append(signature(report, cold))
        checks.append(verify(report, x, target))
    assert expected[0] != expected[1]

    engine = GafimeEngine(cfg)
    for i in (0, 0, 1, 1, 0):
        assert signature(engine.analyze(x, (a, b)[i], names), cfg) == expected[i]
    artifact = engine.compile(x, a, names)
    try:
        first = artifact.analyze()
        assert signature(first, cfg) == signature(artifact.analyze(), cfg) == expected[0]
        try:
            artifact.update_target(a[:-1])
        except ValueError as exc:
            assert "target length" in str(exc), exc
        else:
            raise AssertionError("short target accepted")
        assert signature(artifact.analyze(), cfg) == expected[0]
        for i in (1, 1, 0):
            artifact.update_target((a, b)[i].copy())
            assert signature(artifact.analyze(), cfg) == expected[i]
    finally:
        artifact.close()
    assert signature(first, cfg) == expected[0]
    inputs = digest([cfg, *(v.tobytes().hex() for v in (x, a, b))])
    return dict(inputs=inputs, outputs=expected, checks=checks)


def cases(profile):
    dtype = np.dtype("<f8" if profile == "fp64" else "<f4")
    base = EngineConfig(backend="core", precision=profile)
    direct = replace(base, budget=ComputeBudget(max_comb_size=1), metric_names=(RHO,),
                     permutation_tests=0, num_repeats=1, significance_top_n=2, random_seed=201)
    i = np.arange(257)
    unique = np.column_stack([(i * k) % 257 for k in (1, 3, 19, 59, 111, 197)]).astype(dtype)
    a, b = unique[:, 2].copy(), -unique[:, 3]
    yield "single", direct, unique[:, :1].copy(), a, b
    yield "complete", direct, unique, a, b
    yield "stability", replace(direct, num_repeats=5), unique, a, b

    i = np.arange(128)
    a = ((i * 7) % 11 - 5).astype(dtype)
    a[::11], a[1::11] = -0.0, 0.0
    b = ((i * 37) % 17 - 8).astype(dtype)
    x = np.column_stack([a, -a, b, i % 2, (i * 13) % 31, np.ones_like(i)]).astype(dtype)
    repeated = replace(direct, metric_names=(RHO, RHO), permutation_tests=7, num_repeats=3)
    yield "repeated", repeated, x, a, b
    yield "defaults", base, x, a, b
    screen = replace(direct, budget=ComputeBudget(top_features_for_higher_k=4),
                     permutation_tests=11, num_repeats=3, significance_top_n=8)
    yield "screen", screen, x, a, b
    extreme = x.copy()
    huge = dtype.type(2.0 ** (515 if profile == "fp64" else 68))
    extreme[0, :2], extreme[1, :2] = huge, -huge
    yield "overflow", replace(screen, budget=ComputeBudget()), extreme, a, b
    masked, missing = x.copy(), b.copy()
    masked[0, 0], masked[5, 2], masked[1, 4] = np.nan, np.inf, -np.inf
    missing[::19], missing[1::23] = np.inf, np.nan
    yield "filtered", repeated, masked, a, missing
    for name, fixed in (("fixed", True), ("adaptive", False)):
        joint = replace(repeated, metric_names=(RHO, MI, RHO), mi_approximate=fixed)
        yield name, joint, x, a, x[:, 3].copy()
        yield name + "_filtered", joint, masked, a, missing

    # With only one significance row the hidden competitor still contributes.
    hidden = replace(direct, permutation_tests=20, significance_top_n=1)
    y = (np.arange(16) >= 4).astype(dtype)
    for case, lows in (("wide", [0, 1, 3, 4, 5, 6, 7]), ("narrow", [0, 9])):
        pair = np.ones((16, 2), dtype=dtype)
        pair[lows, 0], pair[[0, 2], 1] = 0, 0
        yield case, hidden, pair, y, np.roll(y, 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path)
    installation(parser.parse_args().wheel)
    output = {}
    for profile in ("fp32", "mixed", "fp64"):
        output[profile] = {}
        for case, cfg, x, a, b in cases(profile):
            try:
                output[profile][case] = run(case, cfg, x, a, b)
            except Exception as exc:
                raise AssertionError((profile, case)) from exc
    print(json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")))
