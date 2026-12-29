"""Installed-wheel selected membership and statistics check. No package checkout imports."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import comb
import os
from pathlib import Path
import resource
import runpy
import time
from types import SimpleNamespace

import numpy as np
from gafime import ComputeBudget, EngineConfig, GafimeEngine


def sha(b):
    return hashlib.sha256(b).hexdigest()


def req(x, msg):
    if not x:
        raise RuntimeError(msg)


def dumps(obj):
    return json.dumps(
        obj, default=vars, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def timed(fn):
    c = time.process_time_ns()
    w = time.perf_counter_ns()
    r = fn()
    return r, [time.perf_counter_ns() - w, time.process_time_ns() - c]


def shot(report, cfg, total):
    vals, dim = report.interactions.metric_snapshot()
    req(
        report.backend.selected_backend == cfg.backend
        and report.backend.effective_precision == cfg.precision,
        "execution",
    )
    req(
        dim == (total, len(cfg.metric_names)) and len(report.interactions) == total,
        "width",
    )
    req(
        vals.format == ("f" if cfg.precision == "fp32" else "d")
        and np.isfinite(np.asarray(vals)).all(),
        "score precision",
    )
    native = report.interactions.native_handle
    selected = list(native.significance_rows())
    bootstrap = cfg.num_repeats > 1
    show = bootstrap or cfg.permutation_tests > 0
    count = min(total, cfg.significance_top_n) if show else 0
    req(
        len(selected) == len(set(selected)) == count,
        ("selection", len(selected), count),
    )
    surf = []
    for i in selected:
        row = report.interactions[i]
        req(
            row.candidate_id == f"interaction:{native.candidate_id(i)}"
            and tuple(native.combo(i)) == row.combo,
            "id",
        )
        req(
            [row.metrics[m] for m in cfg.metric_names]
            == np.asarray(vals).reshape(dim)[i].tolist(),
            "score delivery",
        )
        surf.append(row)
    for active, rows in [
        (bootstrap, report.stability),
        (cfg.permutation_tests > 0, report.permutations),
    ]:
        req(
            [r.candidate_id for r in rows]
            == ([r.candidate_id for r in surf] if active else []),
            "statistical ids",
        )
        if active:
            req(
                [r.combo for r in rows] == [r.combo for r in surf], "statistical combos"
            )
    return {
        "metric": sha(vals),
        "ids": sha(dumps(selected)),
        "selected": sha(dumps(surf)),
        "perms": sha(dumps(list(report.permutations))),
        "stable": sha(dumps(list(report.stability))),
        "decision": sha(dumps(report.decision)),
        "paired": sum(len(r.combo) > 1 for r in surf),
        "count": count,
        "id_is_index": sum(native.candidate_id(i) == i for i in selected),
        "farthest": max(selected, default=-1),
    }


def verify(report, cfg, x, y, names):
    n = report.interactions.native_handle
    nums = list(n.significance_rows())
    ids = [n.candidate_id(i) for i in nums]
    scalar = np.float32 if cfg.precision == "fp32" else np.float64
    means = (np.add.accumulate(x, axis=0, dtype=scalar)[-1] / scalar(len(x))).astype(
        x.dtype
    )
    control = GafimeEngine(
        replace(
            cfg,
            permutation_tests=0,
            num_repeats=1,
            budget=replace(cfg.budget, max_comb_size=1, keep_in_vram=False),
        )
    )
    samples = np.empty(
        (len(nums), cfg.num_repeats, len(cfg.metric_names)), dtype=scalar
    )
    for j, idx in enumerate(nums):
        combo = tuple(n.combo(idx))
        if len(combo) == 1:
            signal = x[:, combo[0]]
        else:
            signal = np.ones(len(x), dtype=x.dtype)
            for feature in combo:
                signal *= x[:, feature] - means[feature]
        for repeat in range(cfg.num_repeats):
            stream = names["words"](cfg.random_seed, 0xB00757A9 ^ ids[j], repeat)
            ix = np.fromiter(
                (next(stream) % len(y) for _ in range(len(y))), np.intp, len(y)
            )
            one = control.analyze(signal[ix, None], y[ix])
            samples[j, repeat] = names["snapshot"](one, cfg, 1, "signal")[0]
        values = samples[j]
        avg = sum(values, start=np.zeros(len(cfg.metric_names), dtype=scalar)) / scalar(
            len(values)
        )
        delta = values - avg
        std = np.sqrt(
            sum(delta * delta, start=np.zeros_like(avg)) / scalar(len(values))
        )
        s = report.stability[j]
        req(
            tuple(s.metrics_mean) == tuple(s.metrics_std) == cfg.metric_names, "metrics"
        )
        req(
            list(s.metrics_mean.values()) == avg.tolist()
            and list(s.metrics_std.values()) == std.tolist(),
            ("paired stats", combo, ids[j], s, avg, std),
        )
    return {"samples": sha(samples.data), "checked": samples.size}


def run(runner, h, w, case, num, seed, nwarm, backend):
    req(
        sha(runner.read_bytes())
        == "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f",
        "runner",
    )
    names = runpy.run_path(str(runner))
    _, ident = names["identity"](
        SimpleNamespace(source=h, wheel=Path(w), reverse=False)
    )
    ident.pop("pid")
    ident.update(worker=sha(Path(__file__).read_bytes()))
    rows, cols, kind, p, k, cap, top, reps = (
        int(i) if i.isdigit() else i for i in case.split(":")
    )
    req(0 < rows * cols < 8_000_000 and 1 <= k <= 4 and 0 < cap <= 650000, "bounds")
    rng = np.random.default_rng(seed)
    dtype = np.float64 if kind == "fp64" else np.float32
    x = rng.integers(-16, 17, size=(rows, cols)).astype(dtype) / dtype(8)
    y = (x[:, -2] * x[:, -1] + x[:, 0] * dtype(0.25)).copy()
    alt = np.ascontiguousarray(y[::-1])
    cfg = EngineConfig(
        backend=backend,
        precision=kind,
        metric_names=("pearson",),
        significance_top_n=num,
        random_seed=seed,
        permutation_tests=p,
        num_repeats=reps,
        budget=ComputeBudget(
            max_comb_size=k,
            max_combinations_per_k=cap,
            top_features_for_higher_k=top,
            keep_in_vram=True,
        ),
    )
    total = min(cols, cap) + sum(
        min(comb(min(cols, cap, top), a), cap) for a in range(2, k + 1)
    )
    req(total <= 660000, "candidate budget")
    engine = GafimeEngine(cfg)

    def result(fn):
        rep, d = timed(fn)
        return shot(rep, cfg, total), d

    eager, eager_ns = result(lambda: engine.analyze(x, y))
    handle, compile_ns = timed(lambda: engine.compile(x, y))
    try:
        seen = []
        for _ in range(nwarm + 2):
            snap, d = result(handle.analyze)
            req(snap == eager, "wrong report")
            seen.append(d)
        hits = [
            handle.continuous_metric_cache_hits,
            handle.continuous_metric_cache_builds,
            handle.candidate_table_cache_hits,
        ]
        _, swap = timed(lambda: handle.update_target(alt))
        change, changed = result(handle.analyze)
        req(
            change["metric"] != snap["metric"]
            and result(lambda: GafimeEngine(cfg).analyze(x, alt))[0] == change,
            "swap",
        )
        handle.update_target(y)
        rep, rest = timed(handle.analyze)
        req(shot(rep, cfg, total) == snap, "restore")
        check = (
            verify(rep, cfg, x, y, names) if backend == "core" and reps > 1 else None
        )
    finally:
        handle.close()
    req(sorted(os.sched_getaffinity(0)) == ident["cpu"], "placement")
    return dict(
        **ident,
        case=case,
        backend=backend,
        config=vars(cfg),
        family=total,
        features=sha(x.data),
        target=sha(y.data),
        changed_target=sha(alt.data),
        eager=eager,
        changed=change,
        counters=hits,
        oracle=check,
        eager_ns=eager_ns,
        compile_ns=compile_ns,
        first=seen[0],
        warmup=seen[1],
        warm=seen[2:],
        update=swap,
        after=changed,
        restore=rest,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runner",
        type=Path,
        help="pinned time_draw_axes.py alongside time_core_statistics.py",
    )
    parser.add_argument(
        "source",
        choices=(
            "0903766cf05b465201cc86d8b914c45bbd500b30",
            "d915d6720baeddb0cc4d01feb71232fcf633cd7e",
        ),
    )
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "case",
        choices=(
            "16:1025:mixed:0:2:600000:1025:3",
            "16:1024:mixed:0:2:600000:1024:3",
            "65:50:mixed:3:2:5000:50:3",
            "65:50:mixed:0:2:5000:50:3",
            "32:256:mixed:0:2:50000:256:3",
            "16:1025:fp32:0:2:600000:1025:3",
            "16:1025:fp64:0:2:600000:1025:3",
            "65:10:mixed:25:2:5000:50:3",
            "128:257:fp32:3:2:64:4:3",
            "128:257:fp64:3:3:64:4:3",
            "128:257:mixed:7:4:64:4:3",
            "16:1025:mixed:0:2:600000:1025:1",
            "32:1025:mixed:7:1:5000:4:3",
        ),
    )
    parser.add_argument("seed", type=int, choices=(201, 1201, 7))
    args = parser.parse_args()
    print(
        dumps(
            run(
                args.runner,
                args.source,
                args.wheel,
                args.case,
                50,
                args.seed,
                7,
                "core",
            )
        ).decode()
    )
