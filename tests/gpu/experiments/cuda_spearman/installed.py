"""Compare installed CUDA Spearman reports. One CPython 3.15 -IB process per arm and group."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve()
HELPER = "9fd1c3f0dce220489a24bccb164aef6893fb5c44bc6bd45e72e8149620dfc541"
RHO = "spearman"
GROUPS = ("short", "ordinary", "generated", "controls")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                       default=vars) + "\n").encode()


def oracle(col, y):
    """Independent centered doubled midranks after candidate-specific paired deletion."""
    keep = np.isfinite(col) & np.isfinite(y)
    n = int(keep.sum())

    def centered(x):
        a = x[keep]
        b = np.sort(a)
        return b.searchsorted(a, "left") + b.searchsorted(a, "right") - n

    u, v = centered(col), centered(y)
    # Exact integer moments. Convert to the native unnormalized covariance
    # scale before rounding the product, square root and quotient to binary64.
    xx, yy, xy = (n * int(t) / 4 for t in (u @ u, v @ v, u @ v))
    score = max(-1., min(1., xy / math.sqrt(xx * yy))) if xx and yy else 0.
    return score, n


def snapshot(report, cfg, x, y, names, graph):
    b, view = report.backend, report.interactions
    lanes = cfg.metric_names
    require(report.config == cfg and b.selected_backend == "cuda" and b.is_gpu and
            b.requested_precision == b.effective_precision == cfg.precision, "route")
    require(b.storage_dtype == b.interaction_arithmetic == str(x.dtype) and
            b.reduction_dtype == b.result_dtype == b.metric_accumulators[RHO] ==
            ("float32" if cfg.precision == "fp32" else "float64"), "precision")
    require(view.native_handle.graph_replayed is graph and list(report.feature_names) == names,
            "graph or public feature names")
    raw, shape = view.metric_snapshot()
    rows = list(view)
    require(shape == (x.shape[1], len(lanes)) and len(rows) == x.shape[1] and
            raw.format == np.dtype(b.result_dtype).char, "snapshot shape or dtype")
    public = np.asarray([[r.metrics[m] for m in lanes] for r in rows], dtype=b.result_dtype)
    require(public.tobytes() == raw.tobytes() and np.isfinite(public).all(), "snapshot slots")
    kept = []
    for i, r in enumerate(rows):
        family = "time_series" if cfg.enable_time_series_functions and i == len(names)-1 else "interaction"
        require(r.combo == (i,) and r.feature_names == (names[i],) and r.family == family and
                r.candidate_id == f"{family}:{i}" and tuple(r.metrics) == tuple(dict.fromkeys(lanes)),
                "descriptor identity")
        ref, n = oracle(x[:, i], y)
        kept.append(n)
        require(r.precision_diagnostics_available and r.source_nonfinite == (n < len(y)) and
                r.interaction_overflow_rows == r.interaction_overflow_ratio == 0, "diagnostics")
        require(ref.hex() == r.metrics[RHO].hex(), (i, "Spearman", ref.hex(), r.metrics[RHO].hex()))

    orders = {}
    for metric in (None, RHO):
        def strength(i):
            m = rows[i].metrics
            return m[metric] if metric else max(abs(v) for v in m.values())

        for desc in (True, False):
            idx = sorted(range(len(rows)), key=lambda i: (-strength(i) if desc else strength(i), i))
            ids = [rows[i].candidate_id for i in idx]
            require([r.candidate_id for r in view.ranked(metric, descending=desc)] == ids and
                    [r.candidate_id for r in view.top_k(2, metric, descending=desc)] == ids[:2],
                    "signed or absolute tie order")
            orders[f"{metric}/{desc}"] = idx
    require(not report.stability, "unexpected bootstrap")
    ps = list(report.permutations)
    if cfg.permutation_tests:
        # Balanced opposite binary columns and a singleton target. Every
        # possible shuffle has the same nonzero absolute maximum.
        require(len(ps) == 2 and [p.combo for p in ps] == [(0,), (1,)] and
                all(p.p_values == {RHO: 1.} for p in ps) and not report.decision.signal_detected
                and rows[0].metrics[RHO] == -rows[1].metrics[RHO] != 0., "inclusive maxT tie")
    else:
        require(not ps, "unexpected permutations")
    return dict(words=raw.hex(), shape=shape, names=names, kept=kept, orders=orders,
                identities=[r.candidate_id for r in rows], rows_sha256=digest(encode(rows)),
                permutations=ps, decision=report.decision, warnings=report.warnings,
                backend=asdict(b))


def config(p="mixed", metrics=(RHO,)):
    return api.EngineConfig(backend="cuda", precision=p, metric_names=metrics,
                            random_seed=7, permutation_tests=0, num_repeats=1,
                            budget=api.ComputeBudget(max_comb_size=1, top_features_for_higher_k=0))


def exercise(label, cfg, x, targets, *, projected=None, recipes=None, short=False):
    from gafime.recipes import compile_discovery

    names = [f"f{i}" for i in range(x.shape[1])]
    storage = np.float64 if cfg.precision == "fp64" else np.float32
    engine = api.GafimeEngine(cfg)
    inputs = [digest(v.tobytes()) for v in (x, *targets)]
    results, runs = {}, {}
    sequence = (0, 0) if short else (0, 0, 1, 1, 0)

    def capture(report, k, graph, route):
        y = targets[k].astype(storage)
        xx, labels = x.astype(storage), names
        if projected is not None:
            xx = projected
            labels = [f"recipe[{i}]" for i in range(xx.shape[1])]
        if cfg.enable_time_series_functions:
            # Target k is exactly source k. The other source is not monotone in it.
            require(np.array_equal(y, xx[:, k]) and abs(oracle(xx[:, 1-k], y)[0]) < 1,
                    "ambiguous temporal selection")
            xx = np.column_stack((xx, np.r_[storage(np.nan), xx[:-1, k]]))
            labels = names + [names[k] + "_lag1"]
        rec = snapshot(report, cfg, xx, y, labels, graph)
        require(encode(results.setdefault(k, rec)) == encode(rec), (label, route, k, "replay"))
        runs.setdefault(route, []).append(k)

    if not short and recipes is None:
        for k in sequence:
            capture(engine.analyze(x, targets[k], names), k, False, "eager")
    for graph in ((False,) if short else (False, True)):
        flags = api.CompileFlags(graph=graph)
        scope = (closing(engine.compile(x, targets[0], names, flags=flags)) if recipes is None
                 else compile_discovery(x, targets[0], names, recipes, config=cfg, flags=flags))
        with scope as handle:
            model = handle
            if recipes is not None:
                require(handle.projection_backend == "core" and not handle.rejected and
                        handle.declaration_indices == tuple(range(len(recipes))), "projection")
                for fit, want in zip(handle.fitted, projected.T, strict=True):
                    require(np.asarray(fit.apply(x, names), dtype=storage).tobytes() == want.tobytes(),
                            "fitted replay")
                model = handle.artifact
            require(model.graph_requested is graph, "compile flags")
            previous = 0
            for step, k in enumerate(sequence):
                if previous != k:
                    model.update_target(targets[k].copy())
                    require(not model.graph_replayed, "stale graph marker")
                report = model.analyze()
                require(model.graph_replayed is graph, "model graph marker")
                capture(report, k, graph, "graph" if graph else "compiled")
                if step == 0:
                    first = report
                previous = k
        capture(first, 0, graph, "retained_graph" if graph else "retained_plain")
    require(inputs == [digest(v.tobytes()) for v in (x, *targets)], "input mutation")
    if not short:
        require(results[0]["words"] != results[1]["words"], (label, "uninformative target update"))
    return dict(label=label, cfg=cfg, shape=x.shape, inputs=inputs, source_dtype=str(x.dtype),
                runs=runs, reports=list(results.values()))


def ordinary(n, short=False, p="mixed", width=None, slots=False):
    i = np.arange(n)
    a, b = (i * 37) % 103, (i // 31) % 13
    tiny = float(np.finfo(np.float32).smallest_subnormal)
    x = np.column_stack((a, b, -a, a, np.where(i % 2, -0., 0.),
                         (i % 3 - 1) * tiny, 1. + (i % 3 - 1) * 2.**-29,
                         (i == n - 1), i, n - 1 - i)).astype(np.float64)
    x = x[:, :width].copy()
    metrics = ("r2", RHO, "pearson", RHO) if slots else (RHO,)
    return exercise(f"{p}-{n}x{x.shape[1]}", config(p, metrics), x,
                    (a.astype(float), b.astype(float)), short=short)


def cases(group):
    if group == "short":
        yield ordinary(1025, short=True, width=4)
    elif group == "ordinary":
        yield ordinary(1025)
        yield ordinary(1537, slots=True)
        yield ordinary(2048)
    elif group == "generated":
        from gafime.recipes import FeatureRecipe as Recipe, FeatureTerm as Term
        i = np.arange(1025)
        x = np.column_stack((i, (i * 53) % len(i))).astype(np.float32)
        cfg = config()
        ts = replace(cfg, enable_time_series_functions=True, time_series_lags=(1,),
                     time_series_windows=(), budget=replace(cfg.budget,
                     top_k_features_for_time_series=1, max_time_series_candidates=1))
        yield exercise("temporal", ts, x, (x[:, 0].copy(), x[:, 1].copy()))
        i = np.arange(1536)
        x = np.column_stack((i % 16 - 8, 2 * (i % 2) - 1)).astype(np.float32)
        a, b = x.T
        recipes = (Recipe((Term("f0"),)), Recipe((Term("f0", "square", center=True),)),
                   Recipe((Term("f1", "square"),)), Recipe((Term("f0"), Term("f1")), ("multiply",)))
        z = np.column_stack((a, (a + np.float32(.5))**2, b*b, a*b))
        yield exercise("core-projection", cfg, x, (a.copy(), z[:, 1].copy()),
                       projected=z, recipes=recipes)
    else:
        yield ordinary(1024, width=2)
        yield ordinary(2049, width=2)
        yield ordinary(1537, width=1)
        yield ordinary(1537, p="fp64")
        i = np.arange(1536)
        a = (i % 2).astype(np.float32)
        x = np.column_stack((a, 1-a))
        cfg = config()
        # Every null draw ties both observed absolute scores. Strict '>'
        # would give p=1/4 and reverse the inclusive threshold decision.
        draws = replace(cfg, permutation_tests=3, significance_top_n=2, permutation_p_threshold=.25)
        yield exercise("scheduled", draws, x, ((i == 0).astype("f"), (i == 1).astype("f")))
        y = i.astype("f")
        y[0] = np.nan
        yield exercise("target-mask", cfg, x, (a, y))
        x = np.column_stack((a, a, np.zeros_like(a)))
        x[1, 1] = np.inf
        yield exercise("feature-mask", cfg, x, (a, 1-a))
        # The FP32 negative control has only identity and constant cases.
        a = (np.arange(2048) % 2).astype("f")
        yield exercise("fp32", config("fp32"), np.column_stack((a, a)), (a, a * 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--wheel-sha256", required=True)
    parser.add_argument("--payload-sha256", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expect", type=Path, help="exact stock stdout, including trailing newline")
    parser.add_argument("--helper", type=Path, default=HERE.parents[1] / "check_hidden_spearman.py")
    args = parser.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.implementation.name == "cpython"
            and sys.version_info[:2] == (3, 15) and sys.platform == "linux" and
            os.uname().machine == "x86_64" and sys.byteorder == "little", "use Linux x86-64 CPython 3.15 -IB")
    require(not os.getenv("GAFIME_V1_BOUNDARY_MODULE"), "boundary override")
    path = Path(os.environ["GAFIME_CUDA_V1_LIB"])
    require(path.is_absolute() and args.wheel.is_absolute() and args.wheel.suffix == ".whl"
            and not args.receipt.exists(), "absolute library and wheel, fresh receipt")
    lib = path.resolve(strict=True)
    require(digest(args.helper.read_bytes()) == HELPER and
            digest(lib.read_bytes()) == args.payload_sha256 and
            digest(args.wheel.read_bytes()) == args.wheel_sha256, "helper, wheel or payload hash")
    helper = runpy.run_path(str(args.helper))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
        os.environ[key] = "1"
    global np, api
    import numpy as np
    import gafime as api
    from gafime import gafime_py
    ext = Path(gafime_py.__file__).resolve(strict=True)
    require(ext.suffix == ".so" and ext.parent == Path(api.__file__).resolve(strict=True).parent,
            "Core extension")
    core = helper["wheel_record"](args.wheel, ext, "gafime")
    require(core["wheel_sha256"] == args.wheel_sha256, "wheel changed")
    rt = gafime_py.runtime_capabilities(backend="cuda", device_id=0, precision="mixed", probe=True)["runtime"]
    dev = rt["device"]
    require(Path(rt["library_path"]).resolve(strict=True) == lib and rt["backend"] == "cuda" and
            rt["graph"]["supported"] and "mixed" in rt["significance"]["permutation_profiles"] and
            (dev["device_id"], dev["compute_major"], dev["compute_minor"], dev["warp_size"]) ==
            (0, 8, 9, 32), "CUDA runtime")
    expected = {lib: args.payload_sha256, ext: core["binary_sha256"]}
    helper["mapped"](expected, Path("/proc/self/maps").read_text().splitlines())
    data = encode(dict(schema=1, group=args.group, cases=list(cases(args.group))))
    helper["mapped"](expected, Path("/proc/self/maps").read_text().splitlines())
    if args.expect is not None:
        require(args.expect.read_bytes() == data, "stock stdout mismatch")
    receipt = dict(schema=1, group=args.group, stdout_sha256=digest(data), compared=args.expect is not None,
                   driver_sha256=digest(HERE.read_bytes()), helper_sha256=HELPER,
                   wheel_sha256=args.wheel_sha256, extension_sha256=core["binary_sha256"],
                   payload_sha256=args.payload_sha256, device=dev, graph=rt["graph"],
                   python=sys.version.split()[0], numpy=np.__version__)
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
    with args.receipt.open("xb") as out:
        out.write(encode(receipt))


if __name__ == "__main__":
    main()
