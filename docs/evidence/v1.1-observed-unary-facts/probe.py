"""Installed Core unary differential. Compare stdout and retain stderr receipts."""

import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import runpy
import struct
import sys

HERE = Path(__file__).resolve()
HELPER = "e7e5ddd0444d61f3901a955e9a054304d71897aa412da36ac39ff34d85a07c74"
SOURCES = ("bf74e52c6c3e7a858a4e00a9b0668ddef036266a", "7de1fb7998be47b293eb717a0f56fc46b7976037")
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--source", required=True, choices=SOURCES)
ap.add_argument("--workers", required=True, type=int, choices=(1, 2))
ap.add_argument("--wheel", required=True, type=Path)
ap.add_argument("--sha256", required=True)
ap.add_argument("--helper", type=Path, default=HERE.parents[1] /
                "v1.1-observed-target-ranks/inst69.py")
args = ap.parse_args()
if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
        and sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 15)
        and sys.platform == "linux" and os.uname().machine == "x86_64"
        and sys.byteorder == "little" and sys.maxsize == 2**63 - 1):
    raise SystemExit("Use x86-64 Linux CPython 3.15 -IB with assertions enabled")


def sha(data):
    return sha256(data).hexdigest()


assert args.wheel.is_absolute() and args.wheel.suffix == ".whl"
wheel = sha(args.wheel.read_bytes())
assert wheel == args.sha256.lower() and sha(args.helper.read_bytes()) == HELPER
assert not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
    os.environ[key] = "1"
os.environ["RAYON_NUM_THREADS"] = str(args.workers)

import numpy as np
import gafime
from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py
from gafime.recipes import FeatureRecipe, FeatureTerm, compile_discovery
from gafime.subfunctions import core_mutual_info

# inst69 sets Rayon to one during import. Load Core first and restore the
# requested setting before any scoring or compilation.
h = runpy.run_path(str(args.helper))
os.environ["RAYON_NUM_THREADS"] = str(args.workers)
native = Path(gafime_py.__file__).resolve(strict=True)
assert native.suffix == ".so" and native.parent == Path(gafime.__file__).resolve().parent
h["installation"](args.wheel)
print(json.dumps(dict(source=args.source, wheel=wheel, native=sha(native.read_bytes()),
                      helper=HELPER, driver=sha(HERE.read_bytes()), workers_requested=args.workers,
                      python=sys.version.split()[0], numpy=np.__version__, polars=version("polars"),
                      machine=os.uname().machine), sort_keys=True), file=sys.stderr)
RHO, MI, P, R2 = h["RHO"], h["MI"], "pearson", "r2"
digest = h["digest"]


def cases(cfg):
    # Supply binary64 inputs even for narrow ingest. Only the storage
    # precision determines whether the last distinction survives.
    a = np.tile([-1., 1.], 64)
    masked = -a
    masked[:2] = np.nan, -np.inf
    partial = np.full_like(a, .1)
    partial[::3], partial[1::5] = np.nan, np.inf
    empty = np.full_like(a, np.nan)
    empty[::3], empty[1::3] = np.inf, -np.inf
    single = np.full_like(a, np.nan)
    single[0] = .1
    rare = np.ones_like(a)
    rare[0] = -1
    step = np.finfo(np.float64 if cfg.precision == "fp64" else np.float32).smallest_subnormal
    x = np.column_stack((empty, partial, a * 0., np.full_like(a, .1), single, rare,
                         a, -a, np.where(a < 0, -0., float(step)), 1 + a * 2.**-27))
    yield "adaptive", cfg, x, (a, masked, empty)
    yield "fixed", replace(cfg, metric_names=(MI, RHO, MI), mi_approximate=True), x, (a, masked)
    yield "raw", replace(cfg, metric_names=(R2, RHO, P, MI)), x, (a, masked)
    draws = replace(cfg, metric_names=(RHO, RHO), permutation_tests=20, num_repeats=5,
                    significance_top_n=x.shape[1])
    yield "draws", draws, x, (a, masked)

    # Retain one observation while a hidden competitor affects maxT.
    for name, _, pair, y, z in h["cases"](cfg.precision):
        if name == "wide":
            pool = np.column_stack((pair, partial[:16], empty[:16]))
            yield "hidden", replace(draws, significance_top_n=1), pool, (y, z)

    # One partial column discards both large Y values. The two complete
    # constants retain the overflowing variance in raw FP32 and FP64.
    huge = 2.**(515 if cfg.precision == "fp64" else 68)
    x = np.column_stack((np.full(4, .1), a[:4] * 0., [np.nan, np.inf, .1, .1], empty[:4]))
    yield "variance", replace(cfg, metric_names=(R2, RHO, P, R2)), x, (
        np.array([huge, -huge, 0., 1.]), a[:4])


def capture(report, cfg, width):
    b, view, names = report.backend, report.interactions, cfg.metric_names
    assert report.config == cfg and b.selected_backend == "core" and not b.is_gpu
    assert b.requested_precision == b.effective_precision == cfg.precision
    assert b.storage_dtype == b.interaction_arithmetic == (
        "float64" if cfg.precision == "fp64" else "float32")
    assert b.result_dtype == b.reduction_dtype == ("float32" if cfg.precision == "fp32" else "float64")
    data, shape = view.metric_snapshot()
    assert shape == (width, len(names)) and data.format == np.dtype(b.result_dtype).char
    rows = list(view)
    assert len(rows) == width
    for j, r in enumerate(rows):
        assert r.combo == (j,) and r.candidate_id == f"interaction:{j}"
        assert tuple(r.metrics) == tuple(dict.fromkeys(names))
    public = np.array([[r.metrics[m] for m in names] for r in rows], dtype=b.result_dtype)
    assert public.tobytes() == data.tobytes()
    # Encode even the Python presentations of NaN, preserving signs and
    # payloads. The unprojected snapshot also retains every duplicate lane.
    encoded = [replace(r, metrics={m: struct.pack(">d", v).hex() for m, v in r.metrics.items()})
               for r in rows]
    return dict(metrics=sha(data.tobytes()), report=digest([
        b, report.feature_names, encoded, list(report.permutations), list(report.stability),
        report.warnings, report.decision]))


def ranks(view):
    rows = list(view)
    for metric in (None, *rows[0].metrics):
        def value(r):
            if metric is not None:
                return r.metrics[metric]
            return max((abs(v) if m in (P, RHO) else v for m, v in r.metrics.items()
                        if math.isfinite(v)), default=math.nan)

        eligible = [r for r in rows if math.isfinite(value(r))]
        for desc in (True, False):
            order = sorted(eligible, key=lambda r: (-value(r) if desc else value(r), r.combo))
            assert [r.combo for r in view.ranked(metric, descending=desc)] == [r.combo for r in order]
            top = view.top_k(2, metric, descending=desc)
            assert [r.combo for r in top] == [r.combo for r in order[:2]]


def oracle(name, report, x, y, t):
    cfg = report.config
    lane = np.float32 if cfg.precision == "fp32" else np.float64
    ranks(report.interactions)
    if cfg.permutation_tests:
        h["verify"](report, x, y)
    else:
        assert not report.permutations and not report.stability
    kept = []
    for j, r in enumerate(report.interactions):
        z, scores = x[:, j], r.metrics
        good = np.isfinite(z) & np.isfinite(y)
        kept.append(int(good.sum()))
        assert r.precision_diagnostics_available and r.source_nonfinite == (not good.all())
        assert r.interaction_overflow_rows == r.interaction_overflow_ratio == 0
        rho = h["rho"](z, y, lane)
        assert scores[RHO] == float(rho)
        if MI in scores:
            expected = core_mutual_info(z.tobytes(), y.tobytes(), rows=len(y),
                                        precision=cfg.precision, mi_bins=cfg.mi_bins,
                                        mi_approximate=cfg.mi_approximate)
            assert scores[MI] == expected
            if t == 0 and j == 6:
                diagonal = math.log(2) - 1/256
                if cfg.mi_approximate:
                    diagonal /= math.log(2)
                assert abs(expected - diagonal) <= (2e-7 if lane is np.float32 else 1e-15)
        failed = name == "variance" and t == 0 and j < 2 and cfg.precision != "mixed"
        constant = len(set(z[good])) < 2 or len(set(y[good])) < 2
        for metric, score in scores.items():
            if failed and metric in (P, R2):
                assert math.isnan(score)
            elif constant:
                assert lane(score).tobytes() == lane(0).tobytes(), (j, metric, score)
            else:
                assert math.isfinite(score)
        if P in scores and not failed:
            assert scores[R2] == float(lane(scores[P]) * lane(scores[P]))
        if x.shape[1] == 10 and t == 0 and j >= 6:
            assert rho == (1, -1, 1, int(cfg.precision == "fp64"))[j-6]
    return kept


def run(name, cfg, x, targets):
    def inputs():
        return [sha(v.tobytes()) for v in (x, *targets)]

    frozen = inputs()
    cold = replace(cfg, budget=replace(cfg.budget, keep_in_vram=False))
    eager, cached = GafimeEngine(cold), GafimeEngine(cfg)
    dtype = np.float64 if cfg.precision == "fp64" else np.float32
    width = x.shape[1]
    keys, kept = [], []
    for t, y in enumerate(targets):
        report = eager.analyze(x, y)
        keys.append(capture(report, cold, width))
        kept.append(oracle(name, report, x.astype(dtype), y.astype(dtype), t))
    for t in (0, *range(len(targets)), 0):
        assert capture(cached.analyze(x, targets[t]), cfg, width) == keys[t]
    with closing(cached.compile(x, targets[0])) as model:
        first = model.analyze()
        assert capture(first, cfg, width) == capture(model.analyze(), cfg, width) == keys[0]
        try:
            model.update_target(targets[0][:-1])
        except ValueError as exc:
            assert "target length" in str(exc)
        else:
            raise AssertionError("short target accepted")
        assert capture(model.analyze(), cfg, width) == keys[0]
        for t in (*range(1, len(targets)), 0):
            model.update_target(targets[t].copy())
            assert capture(model.analyze(), cfg, width) == keys[t]
    assert capture(first, cfg, width) == keys[0] and inputs() == frozen
    return dict(config=digest(cfg), inputs=frozen, shape=x.shape, kept=kept, outputs=keys)


def projections(cfg):
    # Identity can retain the original column layout. Centered square turns
    # a varying column into another constant on a fresh fitted projection.
    cfg = replace(cfg, metric_names=(MI, RHO))
    f = np.float64 if cfg.precision == "fp64" else np.float32
    a = np.tile(np.array([-1, 1], dtype=f), 64)
    x = np.column_stack((np.full_like(a, .1), a * f(0), a + f(3)))
    names = ("flat", "zeros", "wave")
    family = [FeatureRecipe((FeatureTerm(n),)) for n in names]
    out = {}
    for mode in ("identity", "fitted"):
        projected = x.copy()
        if mode == "fitted":
            family[1] = FeatureRecipe((FeatureTerm("wave", "square", center=True),))
            projected[:, 1] = 1
        with compile_discovery(x, a, names, family, config=cfg) as session:
            assert session.projection_backend == "core" and not session.rejected
            assert session.declaration_indices == (0, 1, 2)
            for fit, col in zip(session.fitted, projected.T, strict=True):
                assert np.asarray(fit.apply(x, names), dtype=f).tobytes() == col.tobytes()
            model = session.artifact
            keys = []
            for t, y in enumerate((a, -a, a)):
                if t:
                    model.update_target(y)
                report = model.analyze()
                h["verify"](report, projected, y)
                keys.append(h["signature"](report, cfg))
                assert h["signature"](model.analyze(), cfg) == keys[-1]
            assert keys[0] == keys[2] != keys[1]
            out[mode] = dict(fitted=digest([fit.to_json() for fit in session.fitted]), outputs=keys)
    return out


def long_constant(cfg):
    # Synthetic length controls above the earlier 2**21 bound. The
    # 8,301,324 case shares only the row count of the weather training set.
    mixed = cfg.precision == "mixed"
    rows = 8_301_324 if mixed else (1 << 21) + 1
    lane = np.float64 if cfg.precision == "fp64" else np.float32
    names = (P, R2, MI, RHO) if mixed else (MI, RHO)
    cfg = replace(cfg, metric_names=names)
    x = np.full((rows, 1), (1 << 24) - 1, dtype=lane)
    y = np.ones(rows, dtype=lane)
    y[:rows // 2] = -1
    xhash = sha(memoryview(x).cast("B"))
    outputs, targets = [], []
    with closing(GafimeEngine(cfg).compile(x, y)) as model:
        for masked in (False, True):
            if masked:
                # The caller must not mutate the live input buffers.
                y = y.copy()
                y[37] = np.nan
                model.update_target(y)
            targets.append(sha(memoryview(y).cast("B")))
            report = model.analyze()
            outputs.append(capture(report, cfg, 1))
            row, = report.interactions
            assert row.precision_diagnostics_available and row.source_nonfinite == masked
            assert row.interaction_overflow_rows == 0
            assert all(struct.pack(">d", v) == bytes(8) for v in row.metrics.values())
            assert targets[-1] == sha(memoryview(y).cast("B"))
    assert sha(memoryview(x).cast("B")) == xhash
    return dict(inputs=[xhash, *targets], config=digest(cfg), rows=rows, outputs=outputs)


output = {}
for profile in ("fp32", "mixed", "fp64"):
    base = EngineConfig(backend="core", precision=profile, budget=ComputeBudget(max_comb_size=1),
                        metric_names=(RHO, MI, RHO), random_seed=201, permutation_tests=0,
                        num_repeats=1, mi_bins=96)
    output[profile] = {}
    for name, cfg, x, targets in cases(base):
        try:
            output[profile][name] = run(name, cfg, x, targets)
        except Exception as exc:
            raise AssertionError((profile, name)) from exc
    output[profile]["projection"] = projections(base)
    output[profile]["long"] = long_constant(base)
print(json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")))
