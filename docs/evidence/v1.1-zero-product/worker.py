"""One isolated, installed Core worker. No timers run in the proof phases."""

from argparse import Namespace
from dataclasses import asdict, replace
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter_ns, process_time_ns, time_ns

T = Path(__file__).resolve().parent
PROTO = runpy.run_path(str(T / "protocol.py"))
METRICS = PROTO["METRICS"]
P = PROTO["P"]
R = PROTO["R"]
require = PROTO["require"]
model = PROTO["model"]
descriptors = PROTO["descriptors"]
stamp = PROTO["stamp"]
sha = PROTO["sha"]
packed = PROTO["packed"]
HELPERS = PROTO["HELPERS"]
THREADS = PROTO["THREADS"]
CLOCKS = PROTO["CLOCKS"]
SPECS = PROTO["SPECS"]
PLAN = PROTO["PLAN"]


def centered(s, x):
    scalar = np.float32 if s["profile"] == "fp32" else np.float64
    sums = np.add.accumulate(x, axis=0, dtype=scalar)[-1]
    return x - (sums / scalar(len(x))).astype(x.dtype)


def data(s):
    n, shape = s["n"], s["shape"]
    typ = np.float64 if s["profile"] == "fp64" else np.float32
    signs = np.where(np.arange(n) % 2, -1, 1).astype(typ)
    if shape == "decimal":
        x = np.column_stack((signs, np.full(n, 0.1, dtype=typ)))
        y = signs.copy()
    elif shape == "seed":
        x = np.column_stack(
            (signs, np.array([1, 1, -1, -1] * 2, dtype=typ), np.full(n, 3, dtype=typ))
        )
        y = signs.copy()
    else:
        rng = np.random.default_rng(PLAN["fixture_seed"])
        x = rng.integers(-31, 32, size=(n, 5)).astype(typ)
        y = x[:, 0] * x[:, 1] + rng.integers(-3, 4, n).astype(typ)
        if shape == "ties":
            x[:, 3:] = signs[:, None]
        elif shape == "tiny":
            x[:, 4] = signs * np.finfo(typ).smallest_subnormal
        elif shape != "dense":
            x[:, 3] = np.nan if shape == "empty" else 3
            x[:, 4] = signs * typ(0)
            if shape == "masked":
                y[::17] = np.nan
            if shape == "overflow":
                x[0, :2], x[1, :2] = 2.0**68, -(2.0**68)
                x[:, 2] = signs
    z = centered(s, x)
    require(
        x.shape == (n, s["columns"]) and x.flags.c_contiguous and y.flags.c_contiguous,
        "fixture dimensions",
    )
    require(np.flatnonzero((z == 0).all(axis=0)).tolist() == s["zero"], "stored centered zeros")
    if shape == "tiny":
        require(
            (np.abs(z[:, 4]) == np.finfo(typ).smallest_subnormal).all() and z[0, 4] != 0,
            "nonzero subnormal",
        )
    if shape == "ties":
        require((z[:, 3] * z[:, 4] == 1).all(), "nonzero constant product")
    cfg = EngineConfig(
        backend="core",
        precision=s["profile"],
        metric_names=tuple(METRICS[s["metric"]]),
        mi_approximate=s["metric"] == "fixed",
        mi_bins=s["bins"],
        random_seed=s["seed"],
        significance_top_n=s["family"],
        permutation_tests=s["draws"],
        num_repeats=s["bootstrap"],
        permutation_p_threshold=s["p_limit"],
        stability_std_threshold=s["std_limit"],
        budget=ComputeBudget(
            max_feature_candidate=None,
            max_comb_size=s["arity"],
            max_combinations_per_k=11,
            top_features_for_higher_k=s["columns"],
            keep_in_vram=False,
        ),
    )
    return x, y, cfg


def strengths(t, metrics):
    return np.where([m in (P, R) for m in metrics], np.abs(t), t)


def read(report, s, cfg):
    metrics = cfg.metric_names
    scores = AX["snapshot"](report, cfg, s["family"], "signal")
    rows = list(report.interactions)
    native = report.interactions.native_handle
    require([AX["METRIC_IDS"][m] for m in metrics] == list(native.metric_ids), "metric order")
    expected = descriptors(s, strengths(scores[: s["columns"]], metrics).max(axis=1))
    for i, (r, c) in enumerate(zip(rows, expected, strict=True)):
        require(
            r.candidate_id == f"interaction:{i}"
            and native.candidate_id(i) == i
            and r.combo == c == tuple(native.combo(i)),
            f"descriptor {s['name']} {i} {r.combo} {c}",
        )
        require(
            tuple(r.metrics) == tuple(dict.fromkeys(metrics))
            and np.asarray([r.metrics[m] for m in metrics], dtype=scores.dtype).tobytes()
            == scores[i].tobytes()
            == native.metric_values(i).tobytes(),
            "score lanes",
        )
        masked = s["shape"] == "masked" or (s["shape"] == "empty" and 3 in c)
        over = 0
        if s["shape"] == "overflow" and {0, 1}.issubset(c):
            # The first two rows overflow iff both large columns are
            # encountered before either centered zero in descriptor order.
            stop = max(c.index(0), c.index(1))
            over = 0 if set(c[:stop]).intersection(s["zero"]) else 2
        require(
            r.precision_diagnostics_available
            and r.source_nonfinite == masked
            and r.interaction_overflow_rows == over,
            "precision diagnostics",
        )
        if len(c) > 1 and (
            set(c).intersection(s["zero"])
            or (s["shape"] == "empty" and 3 in c)
            or (s["shape"] == "ties" and set(c) == {3, 4})
        ):
            require(scores[i].tobytes() == bytes(scores[i].nbytes), "ordinary positive zero")
    return rows, scores, stamp([expected, sha(scores.data)])


def proof(report, s, cfg):
    rows, table, projected = read(report, s, cfg)
    native = report.interactions.native_handle
    metrics = cfg.metric_names
    index = list(native.significance_rows())
    strength = strengths(table, metrics).max(axis=1)
    ranking = sorted(range(len(rows)), key=lambda i: (-strength[i], i))
    require(index == (ranking if s["draws"] else []), "significance order")
    require(report.config == cfg and len(report.feature_names) == s["columns"], "request drift")
    require(list(report.interactions.ranked()) == [rows[i] for i in ranking], "public rank order")
    require(
        len(report.permutations) == len(index)
        and len(report.stability) == (len(index) if s["bootstrap"] > 1 else 0),
        "significance extent",
    )
    results = [index]
    for vectors, records, field in (
        (native.significance_pvalues(), report.permutations, "p_values"),
        (native.significance_means(), report.stability, "metrics_mean"),
        (native.significance_stds(), report.stability, "metrics_std"),
    ):
        require(len(vectors) == len(index), "native significance extent")
        results.append([sha(v.tobytes()) for v in vectors])
        if records:
            for i, a, r in zip(index, vectors, records, strict=True):
                mapping = getattr(r, field)
                require(
                    rows[i].combo == r.combo
                    and rows[i].candidate_id == r.candidate_id
                    and tuple(mapping) == tuple(dict.fromkeys(metrics))
                    and np.isfinite(a).all()
                    and np.asarray([mapping[m] for m in metrics], dtype=table.dtype).tobytes()
                    == a.tobytes(),
                    "native significance lanes",
                )
    return dict(
        projected=projected,
        report=stamp(
            [
                AX["report_key"](report, table, TOOLS),
                asdict(report.config),
                list(report.feature_names),
                asdict(report.backend),
            ]
        ),
        warnings=stamp(report.warnings),
        p=stamp(results),
        decision=report.decision.signal_detected,
    )


def duplicate_control(s, cfg, report, x, y):
    # Native arrays retain duplicate lanes. Public dictionaries collapse names.
    unique = tuple(dict.fromkeys(cfg.metric_names))
    other = GafimeEngine(replace(cfg, metric_names=unique)).analyze(x, y)
    idx = [unique.index(m) for m in cfg.metric_names]
    a, b = report.interactions.native_handle, other.interactions.native_handle
    rows = AX["snapshot"](report, cfg, s["family"], "signal")
    expected = AX["snapshot"](other, other.config, s["family"], "signal")
    require(
        rows.tobytes() == expected[:, idx].tobytes()
        and list(a.significance_rows()) == list(b.significance_rows())
        and list(report.interactions) == list(other.interactions)
        and list(report.permutations) == list(other.permutations)
        and report.decision == other.decision,
        "duplicate metric projection",
    )
    for one, two in zip(a.significance_pvalues(), b.significance_pvalues(), strict=True):
        require(
            np.asarray(one).tobytes() == np.asarray(two)[idx].tobytes(),
            "duplicate significance bits",
        )


def bootstrap(s, no, rows, x, y, report):
    # Independently replay the original product, then paired resampling.
    single = GafimeEngine(replace(no, budget=replace(no.budget, max_comb_size=1)))
    z = centered(s, x)
    scalar = np.float32 if s["profile"] == "fp32" else np.float64
    stable = {r.candidate_id: r for r in report.stability}
    samples = np.empty((len(rows), s["bootstrap"], len(no.metric_names)), dtype=scalar)
    passed = np.empty((len(rows), len(no.metric_names)), dtype=bool)
    for i, r in enumerate(rows):
        signal = x[:, r.combo[0]]
        if len(r.combo) > 1:
            signal = np.ones(len(y), dtype=x.dtype)
            for j in r.combo:
                signal *= z[:, j]
        for repeat in range(s["bootstrap"]):
            stream = AX["words"](s["seed"], 0xB00757A9 ^ i, repeat)
            idx = np.fromiter((next(stream) % len(y) for _ in y), np.intp, len(y))
            scored = single.analyze(signal[idx, None], y[idx])
            samples[i, repeat] = AX["snapshot"](scored, no, 1, "signal")[0]
        v = samples[i]
        mean = sum(v, start=np.zeros(len(no.metric_names), dtype=scalar)) / scalar(len(v))
        delta = v - mean
        std = np.sqrt(sum(delta * delta, start=np.zeros_like(mean)) / scalar(len(v)))
        ref = stable[r.candidate_id]
        require(
            list(ref.metrics_mean.values()) == mean.tolist()
            and list(ref.metrics_std.values()) == std.tolist(),
            "bootstrap paired replay",
        )
        passed[i] = (mean != 0) & (std <= scalar(no.stability_std_threshold))
    return passed, sha(samples.data)


def oracle(s, cfg, observed, x, y):
    if s["metric"] == "duplicate":
        duplicate_control(s, cfg, observed, x, y)
    metrics = cfg.metric_names
    rows, table, _ = read(observed, s, cfg)
    raw = strengths(table, metrics)
    no = replace(cfg, permutation_tests=0, num_repeats=1)
    handle = GafimeEngine(no).compile(x, y)
    trace, directed, maxima, winners = [], [], [], []
    decimal = None
    if s["name"] == "rank-fp32":
        r = np.float32((s["n"] - 1) / 2)
        require(
            np.add.accumulate(np.full(s["n"], r, dtype=np.float32))[-1] / np.float32(s["n"]) != r,
            "missing tied-rank rounding witness",
        )
    if s["shape"] == "decimal":
        decimal = float(table[-1, 0])
        require(decimal == dict(fp32=-1, mixed=0, fp64=1)[s["profile"]], "ordinary 0.1 rank")
    try:
        for draw in range(s["draws"]):
            target = AX["shuffled"](y, draw, s["seed"])
            handle.update_target(target)
            cells, scores, key = read(handle.analyze(), s, no)
            trace.append([sha(target.data), key])
            strength = strengths(scores, metrics)
            maxima.append(strength.max(axis=0))
            if s["shape"] == "seed":
                winners.extend(
                    [draw, sorted(cells[i].combo)] for i in np.flatnonzero(strength[:, 0] >= 1)
                )
            group = []
            for r in cells:
                if len(r.combo) != 2:
                    continue
                a, b = r.combo
                code = a * (s["columns"] - 1) + b - int(b > a)
                group.append(
                    -1 - code if r.source_nonfinite or r.interaction_overflow_rows else code
                )
            directed.append(group)
    finally:
        handle.close()
    sample_hash = None
    maxima_hash = None
    hits = []
    if s["draws"]:
        maxima = np.asarray(maxima)
        maxima_hash = sha(maxima.data)
        counts = (maxima[:, None, :] >= raw).sum(axis=0)
        hits = counts.tolist()
        expected = (counts + 1).astype(raw.dtype) / raw.dtype.type(s["draws"] + 1)
        byid = {r.candidate_id: i for i, r in enumerate(rows)}
        for row in observed.permutations:
            i = byid[row.candidate_id]
            require([row.p_values[m] for m in metrics] == expected[i].tolist(), "inclusive maxT")
        passed = expected <= raw.dtype.type(cfg.permutation_p_threshold)
        if s["shape"] == "seed":
            require(
                winners == [[32, [0, 1]]] and table[0, 0] == 1 and hits[0][0] == 1,
                "seed 381 witness",
            )
            require(
                all(hits[i] == [33, 33] for i, r in enumerate(rows) if 2 in r.combo), "zero hits"
            )
            stable, sample_hash = bootstrap(s, no, rows, x, y, observed)
            passed &= stable & (table != 0)
            require(passed[0, 0], "seed 381 equality decision")
        require(observed.decision.signal_detected == bool(passed.any()), "same-cell decision")
    else:
        require(not observed.permutations and observed.decision.signal_detected, "plain result")
    return dict(
        draws=len(trace),
        combos=[list(r.combo) for r in rows],
        directed=directed,
        trace=stamp(trace),
        maxima=maxima_hash,
        hits=hits,
        checked=raw.size if s["draws"] else 0,
        capacity=model(s),
        bootstrap=sample_hash,
        decimal=decimal,
        winners=winners,
    )


def measure(s, check):
    x, y, cfg = data(s)
    other = np.ascontiguousarray(y[::-1])
    hashes = [sha(z.data) for z in (x, y, other)]
    engine = GafimeEngine(cfg)
    ns = {} if check else {k: [] for k in CLOCKS}

    def call(phase, fn, *args):
        if check:
            return fn(*args)
        cpu = process_time_ns()
        t = perf_counter_ns()
        result = fn(*args)
        elapsed = perf_counter_ns() - t
        ns[phase].append([elapsed, process_time_ns() - cpu])
        return result

    def key(report):
        return proof(report, s, cfg)

    handle = call("compile", engine.compile, x, y)
    try:
        initial = call("first", handle.analyze)
        original = key(initial)
        if not check:
            del initial
            require(key(handle.analyze()) == original, "discard warmup")
            for _ in range(PLAN["warm_repeats"]):
                require(key(call("warm", handle.analyze)) == original, "warm report")
        counts = [
            handle.continuous_metric_cache_hits,
            handle.continuous_metric_cache_builds,
            handle.candidate_table_cache_hits,
        ]
        call("update", handle.update_target, other)
        changed = key(call("next", handle.analyze))
        handle.update_target(y)
        require(key(handle.analyze()) == original, "restore")
    finally:
        call("close", handle.close)
    if check:
        require(
            key(initial) == original
            and key(engine.analyze(x, y)) == original
            and key(engine.analyze(x, other)) == changed,
            "fresh or retained report mismatch",
        )
        evidence = oracle(s, cfg, initial, x, y)
    else:
        evidence = None
    require(hashes == [sha(z.data) for z in (x, y, other)], "input mutation")
    return dict(
        name=s["name"],
        proof=dict(inputs=hashes, original=original, changed=changed, counters=counts),
        oracle=evidence,
        ns=ns,
    )


def main():
    global AX, TOOLS, np, GafimeEngine, EngineConfig, ComputeBudget
    start = time_ns()
    ix, role, source, file = sys.argv[1:]
    stage = PLAN["phases"][int(ix)]
    wheel = Path(file)
    require(
        sys.flags.isolated
        and sys.version_info[:2] == (3, 15)
        and sys.implementation.name == "cpython"
        and Path(sys.prefix).resolve() == wheel.parents[1] / "env"
        and Path.cwd() == wheel.parents[1],
        "installed CPython",
    )
    require(
        role in stage["order"]
        and all(os.getenv(k) == v for k, v in THREADS.items())
        and sorted(os.sched_getaffinity(0)) == [2]
        and os.getpriority(os.PRIO_PROCESS, 0) >= 12,
        "process controls",
    )
    for name, h in HELPERS.items():
        require(sha((T / "helpers" / name).read_bytes()) == h, "helper drift")
    import numpy as np
    from gafime import GafimeEngine, EngineConfig, ComputeBudget

    AX = runpy.run_path(str(T / "helpers/time_draw_axes.py"))
    binder = runpy.run_path(str(T / "helpers/binding.py"))
    native = binder["installed"](wheel)
    args = Namespace(source=source, wheel=wheel, reverse=False)
    TOOLS, identity = AX["identity"](args)
    binder["check_mappings"](native, None)
    cases = [measure(SPECS[name], stage["kind"] == "check") for name in stage["cases"]]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    binder["check_mappings"](native, None)
    require(
        AX["identity"](args)[1] == identity and binder["installed"](wheel) == native,
        "identity drift",
    )
    del identity["reverse"]
    common = dict(
        threads={k: os.getenv(k) for k in THREADS},
        kernel=os.uname().release,
        python=sys.version,
        model=next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().strip().split("\n\n")[2].splitlines()
            if s.startswith("model name")
        ),
        runner=sha(Path(__file__).read_bytes()),
        protocol=sha((T / "protocol.py").read_bytes()),
    )
    sys.stdout.buffer.write(
        packed(
            dict(
                phase=stage["index"],
                role=role,
                common=common,
                identity=identity,
                cases=cases,
                peak_kib=peak,
                start_ns=start,
                end_ns=time_ns(),
            )
        )
    )


if __name__ == "__main__":
    main()
