"""Installed mixed-mask Core comparison. Keep stderr receipts and cmp stdout."""
import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve()
HELPER = "e7e5ddd0444d61f3901a955e9a054304d71897aa412da36ac39ff34d85a07c74"
PROFILES = ("fp32", "mixed", "fp64")
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--wheel", required=True, type=Path)
ap.add_argument("--sha256")
ap.add_argument("--source", default="unspecified", help="caller-provided build reference")
ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
ap.add_argument("--profile", choices=PROFILES)
ap.add_argument("--helper", type=Path, default=HERE.parents[1] /
                "v1.1-observed-target-ranks/inst69.py")
args = ap.parse_args()
if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
        and sys.implementation.name == "cpython" and sys.platform == "linux"
        and sys.maxsize == 2**63 - 1 and sys.byteorder == "little"):
    raise SystemExit("Use 64-bit little-endian Linux CPython -IB with assertions enabled")
assert not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
    os.environ[key] = "1"
os.environ["RAYON_NUM_THREADS"] = str(args.workers)


def sha(b):
    return sha256(b).hexdigest()


wheel = sha(args.wheel.read_bytes())
assert not args.sha256 or wheel == args.sha256.lower()
assert sha(args.helper.read_bytes()) == HELPER

# Load all native imports under the requested environment. inst69 sets Rayon
# to one at module scope but does no scoring on import. Restore it immediately.
import numpy as np
import gafime
from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py
from gafime.subfunctions import core_mutual_info

h = runpy.run_path(str(args.helper))
os.environ["RAYON_NUM_THREADS"] = str(args.workers)
native = Path(gafime_py.__file__).resolve()
assert native.parent == Path(gafime.__file__).resolve().parent and native.suffix == ".so"
h["installation"](args.wheel)
print(json.dumps(dict(wheel=wheel, source=args.source, native=sha(native.read_bytes()),
                      driver=sha(HERE.read_bytes()), helper=HELPER, numpy=np.__version__,
                      python=sys.version.split()[0], machine=os.uname().machine,
                      workers_requested=args.workers), sort_keys=True), file=sys.stderr)
RHO, MI = h["RHO"], h["MI"]


def cases(profile):
    f = np.float64 if profile == "fp64" else np.float32
    cfg = EngineConfig(backend="core", precision=profile, metric_names=(RHO,),
                       budget=ComputeBudget(max_comb_size=1), random_seed=201,
                       permutation_tests=0, num_repeats=1, significance_top_n=4, mi_bins=96)
    # Equal-length disjoint populations. The very first two columns require
    # opposite Y ranks. The next two retain ALL finite Y in the same order.
    u = np.arange(64, dtype=f) - f(31.5)
    u[31:33] = -0.0, 0.0
    y = np.full(193, np.nan, dtype=f)
    y[:64], y[64:128], y[128:130] = u, u[::-1], [np.inf, -np.inf]
    x = np.full((len(y), 8), np.nan, dtype=f)
    x[:64, 0], x[64:128, 1], x[:, 2] = u, u, y
    x[:, 3] = np.where(np.isfinite(y), -y, 0)
    x[:, 4], x[1, 5], x[:, 7] = 1, -1, 2
    x[::3, 7] = 2.0 + 2.0**-27  # distinct values in fp64 storage only
    yield "opposite", cfg, x, (y, -y)
    yield "reversed", replace(cfg, metric_names=(RHO, RHO), num_repeats=3, permutation_tests=3), \
        x[:, ::-1].copy(), (y, -y)
    yield "single", cfg, x[:, 2:3].copy(), (y, -y)
    sparse = np.full_like(y, np.nan)
    singleton = sparse.copy()
    singleton[17] = 1
    yield "limits", cfg, x, (sparse, singleton, np.arange(len(y), dtype=f), y)

    # Balanced diagonal and independent 2x2 joint counts on the 128 kept
    # rows. Switch axes, then switch targets back on the very same handle.
    i = np.arange(len(y))
    a, b = (i % 2).astype(f), (i // 2 % 2).astype(f)
    binary = np.column_stack((a, b, 1-a, np.zeros_like(a)))
    binary[128::2, 0] = np.nan
    a[128:], b[128:] = np.nan, np.inf
    for name, fixed, metrics in (("fixed", True, (RHO, MI, RHO)),
                                 ("joint", False, (MI, RHO)), ("labels", False, (MI,))):
        yield name, replace(cfg, metric_names=metrics, mi_approximate=fixed), binary, (a, b)

    # Exactly two overflowing pairs. All means are exactly zero. Each
    # target hides one overflow population and exposes the other.
    v = np.r_[np.arange(-63, 0), np.arange(1, 64)].astype(f)
    x = np.zeros((130, 4), dtype=f)
    x[4:] = np.column_stack([np.roll(v, k) for k in (0, 9, 23, 45)])
    huge = f(2.0**(515 if profile == "fp64" else 68))
    x[0, :2], x[1, :2], x[2, 2:], x[3, 2:] = huge, -huge, huge, -huge
    a = (x[:, 0].copy())
    a[:4], a[4:] = [8000, -8000, 6000, -6000], x[4:, 0] * x[4:, 1]
    b = a.copy()
    a[:2], b[2:4] = [np.nan, np.inf], [-np.inf, np.nan]
    yield "crossed", replace(cfg, budget=ComputeBudget(max_comb_size=2)), x, (a, b)

    i = np.arange(16387)
    x = np.column_stack([(i * (2*j+1) + j) % 137 - 68 for j in range(24)]).astype(f)
    a, b = x[:, 0].copy(), -x[:, 1]
    a[::19], a[1::23], a[4::71] = np.nan, np.inf, -np.inf
    b[2::17], b[6::43] = np.nan, -np.inf
    x[::19, 3:10], x[1::23, 10:14], x[2::17, 14:19] = np.nan, np.inf, -np.inf
    yield "wide", cfg, x, (a, b)


def oracle(name, cfg, report, x, y, t):
    lane = np.float32 if cfg.precision == "fp32" else np.float64
    signals = h["signals"](x, cfg, lane)
    rows = {tuple(sorted(r.combo)): r for r in report.interactions}
    assert len(rows) == len(report.interactions) and rows.keys() == signals.keys()
    if cfg.permutation_tests:
        h["verify"](report, x, y)
    mask = np.isfinite(y)
    sizes = []
    for combo, row in rows.items():
        z = signals[combo]
        keep = np.isfinite(z) & mask
        sizes.append(int(keep.sum()))
        assert row.precision_diagnostics_available
        assert row.source_nonfinite == (not mask.all() or not np.isfinite(x[:, combo]).all())
        overflow = 2 if combo in ((0, 1), (2, 3)) else 0
        assert row.interaction_overflow_rows == overflow
        if overflow:
            assert (~np.isfinite(z)).sum() == 2
            assert sizes[-1] == 128 - 2 * int(combo != ((0, 1), (2, 3))[t])
        if RHO in cfg.metric_names:
            if name == "wide":
                # An independent invocation on one already-paired column
                # cannot borrow the original multi-candidate target ranks.
                isolated = GafimeEngine(cfg).analyze(z[keep, None], y[keep])
                want = isolated.interactions[0].metrics[RHO]
            else:
                want = h["rho"](z, y, lane)
            assert lane(row.metrics[RHO]).tobytes() == lane(want).tobytes(), (name, combo, t, want)
        if MI in cfg.metric_names:
            actual = row.metrics[MI]
            assert actual == core_mutual_info(z.tobytes(), y.tobytes(), rows=len(y),
                                              precision=cfg.precision, mi_bins=96,
                                              mi_approximate=cfg.mi_approximate)
            diagonal = combo[0] in ((0, 2) if t == 0 else (1,))
            exact = math.log(2) - 1/256 if diagonal else 0
            if cfg.mi_approximate:
                exact /= math.log(2)
            assert abs(actual - exact) <= (2e-7 if lane is np.float32 else 1e-15), (name, combo, t)
    if name == "opposite":
        scores = [rows[i,].metrics[RHO] for i in range(4)]
        assert scores == [(-1)**t * s for s in (1, -1, 1, -1)]
    return sizes


def run(name, cfg, x, targets):
    def inputs():
        return [sha(a.tobytes()) for a in (x, *targets)]

    frozen = inputs()
    cold = replace(cfg, budget=replace(cfg.budget, keep_in_vram=False))
    eager, cached = GafimeEngine(cold), GafimeEngine(cfg)
    keys, sizes, bits = [], [], []
    for t, y in enumerate(targets):
        report = eager.analyze(x, y)
        keys.append(h["signature"](report, cold))
        bits.append(sha(report.interactions.metric_snapshot()[0].tobytes()))
        sizes.append(oracle(name, cold, report, x, y, t))
        assert h["signature"](cached.analyze(x, y), cfg) == keys[t]
    assert len(set(bits)) > 1, name
    with closing(cached.compile(x, targets[0])) as model:
        first = model.analyze()
        assert h["signature"](first, cfg) == h["signature"](model.analyze(), cfg) == keys[0]
        try:
            model.update_target(targets[0][:-1])
        except ValueError as exc:
            assert "target length" in str(exc)
        else:
            raise AssertionError("invalid target accepted")
        assert h["signature"](model.analyze(), cfg) == keys[0]
        for i in (*range(1, len(targets)), 0):
            model.update_target(targets[i].copy())
            assert h["signature"](model.analyze(), cfg) == keys[i]
    assert h["signature"](first, cfg) == keys[0] and inputs() == frozen
    return dict(config=h["digest"](cfg), shape=list(x.shape), inputs=frozen, kept=sizes,
                metrics=bits, reports=keys)


out = {}
for profile in ((args.profile,) if args.profile else PROFILES):
    out[profile] = {name: run(name, cfg, x, targets)
                    for name, cfg, x, targets in cases(profile)}
print(json.dumps(out, sort_keys=True, allow_nan=False, separators=(",", ":")))
