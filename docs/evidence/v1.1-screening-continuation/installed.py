"""Screening replay, installed wheels on Linux CPython 3.15 -IB. No timings.

Run record in each wheel's own env, then compare the two JSON files offline.
The integer Walsh witness extends docs/evidence/v1.1-adaptive-shuffle/walsh29.py.
"""

import argparse
import hashlib
from itertools import combinations, islice
import json
import os
from pathlib import Path
import random
import re
import struct
import sys
from zipfile import ZipFile

SEED, SELECTED, THRESHOLD = 2**32 + 7, 8, 22 / 32
PROFILES = ("fp32", "mixed", "fp64")
# (width, unary and pair cap, retained rank count, permutation tests).
SMALL = (
    (32, 32, 10, 0),
    (33, 32, 1, 0),
    (33, 32, 2, 1),
    (33, 32, 33, 3),
    (32768, 32, 10, 1),
    (32768, 32, 10, 31),
)
# Generated GPU replay can retain cap+top <= 16384 schedule words.
# Core reuses positions over a supplied pool. Its observed plan is tested too.
SEAMS = ((16381, 16380, 4, 2), (16381, 16380, 5, 2))
# Beyond the combined cap + top bound, the star of 8191 pairs plus
# two more depends strongly on the leading feature after the shuffle.
STAR = (8194, 8193, 8192, 2)
PARTS = {
    "small": SMALL,
    "seams": SEAMS,
    "star": (STAR,),
    "all": SMALL + SEAMS + (STAR,),
}
SIGNS = [sum(((i & j).bit_count() % 2) << i for i in range(64)) for j in range(64)]
RUNNER = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def encode(x):
    return json.dumps(
        x, default=vars, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def permuted(y, index):
    mask, step = 2**64 - 1, 0x9E3779B97F4A7C15

    def mix(z):
        z = (z + step) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    state = mix(SEED ^ (0xA5A5A5A5 * step) ^ (index * 0xD1B54A32D192ED03))
    target = list(y)
    for end in range(64, 1, -1):
        j = mix(state) % end
        state = (state + step) & mask
        target[end - 1], target[j] = target[j], target[end - 1]
    return target


def workload(cell, backend, profile):
    width, cap, top, draws = cell
    planner = random.Random(SEED)
    unary = list(range(width))
    if width > cap:
        planner.shuffle(unary)
        del unary[cap:]
    after = planner.getstate()
    rng = random.Random(6)
    codes = [i % 63 + 1 for i in range(width)]
    for i, code in zip(unary[:32], rng.sample(range(1, 64), 32), strict=True):
        codes[i] = code
    if cell == STAR:
        pool = [codes[i] for i in unary[:6]]
        for j, i in enumerate(unary):
            codes[i] = pool[j % 6]
    y = [1, -1] * 32
    rng.shuffle(y)

    def family(t, reset=False, previous_draws=0):
        # Every feature and target is balanced. Equal codes produce a constant
        # pair with zero score, matching the zero dot product of Walsh code 0.
        bits = sum((v < 0) << i for i, v in enumerate(t))
        scores = [64 - 2 * (bits ^ m).bit_count() for m in SIGNS]
        best = sorted(
            unary, key=lambda i: (-abs(scores[codes[i]]), i if backend == "core" else 0)
        )[:top]
        order = random.Random(SEED)
        if not reset:
            order.setstate(after)
        for _ in range(previous_draws):
            order.shuffle(list(range(len(best))))
        order.shuffle(best)
        rows = [((i,), scores[codes[i]]) for i in unary]
        rows.extend(
            ((i, j), scores[codes[i] ^ codes[j]])
            for i, j in islice(combinations(best, 2), cap)
        )
        return rows

    def oracle(target):
        observed = family(target)
        ranked = sorted(range(len(observed)), key=lambda i: -abs(observed[i][1]))

        def maxima(reset):
            return [
                max(abs(s) for _, s in family(permuted(target, d), reset))
                for d in range(draws)
            ]

        nulls = maxima(False)
        tested = []
        for i in ranked[:SELECTED] if draws else ():
            combo, score = observed[i]
            p = (1 + sum(v >= abs(score) for v in nulls)) / (draws + 1)
            if profile == "fp32":
                p = struct.unpack("<f", struct.pack("<f", p))[0]
            tested.append((f"interaction:{i}", combo, p))
        reset_p = None
        if draws == 31 and target == y:
            reset_p = (1 + sum(v >= abs(observed[14][1]) for v in maxima(True))) / 32
            expected = (23 if backend == "core" else 22) / 32
            assert (
                "interaction:14",
                (10861,),
                expected,
            ) in tested and reset_p == 21 / 32
        if cell == STAR:
            leader = (7159, 65) if backend == "core" else (884, 7394)
            assert ranked[0] == 16385 and observed[16385] == (leader, 20)
            assert nulls == ([20, 12] if backend == "core" else [16, 8])
            assert maxima(True) == [20, 20]
            reset_p = 1.0
            if backend != "core":
                stale = [
                    max(
                        abs(s) for _, s in family(permuted(target, d), previous_draws=d)
                    )
                    for d in range(draws)
                ]
                assert stale == [16, 20]
        return observed, ranked, tested, nulls, reset_p

    dtype = np.float64 if profile == "fp64" else np.float32
    signs = np.array(
        [[1 - 2 * ((i & j).bit_count() % 2) for j in range(64)] for i in range(64)],
        dtype=dtype,
    )
    x = np.ascontiguousarray(signs[:, codes])
    ys = [y, permuted(y, 32)] if cell == SMALL[3] else [y]
    return x, [(np.asarray(t, dtype=dtype), oracle(t)) for t in ys]


def snapshot(report, config, truth, graph):
    observed, ranked, tested, nulls, reset = truth
    b = report.backend
    assert b.selected_backend == config.backend and b.is_gpu == (
        config.backend != "core"
    )
    assert b.requested_precision == b.effective_precision == config.precision
    assert (
        b.storage_dtype
        == b.interaction_arithmetic
        == ("float64" if config.precision == "fp64" else "float32")
    )
    assert (
        b.reduction_dtype
        == b.result_dtype
        == ("float32" if config.precision == "fp32" else "float64")
    )
    native = report.interactions.native_handle
    raw, shape = report.interactions.metric_snapshot()
    n = len(observed)
    assert shape == (n, 1) and raw.format == (
        "f" if config.precision == "fp32" else "d"
    )
    assert native.metric_ids == [1] and native.graph_replayed is graph
    assert (
        b.interaction_diagnostics_available
        and native.interaction_diagnostics == [(0, False)] * n
    )
    for i, ((combo, score), value) in enumerate(zip(observed, raw, strict=True)):
        assert native.candidate_id(i) == i and tuple(native.combo(i)) == combo, (
            "identity",
            i,
            combo,
        )
        assert value == score / 64, ("score", i, value, score)
    assert native.ranked_indices() == ranked
    assert native.significance_rows() == ranked[: len(tested)]
    actual = [
        (r.candidate_id, tuple(r.combo), r.p_values["pearson"])
        for r in report.permutations
    ]
    assert actual == tested and not report.stability, (actual, tested)
    assert report.decision.signal_detected == (
        not tested or any(p <= THRESHOLD for _, _, p in tested)
    )
    facts = {k: v for k, v in vars(b).items() if not k.startswith("memory_")}
    return dict(
        rows=n,
        scores=hashlib.sha256(raw).hexdigest(),
        order=digest([observed, ranked]),
        permutation=actual,
        decision=report.decision,
        warnings=report.warnings,
        backend=facts,
        oracle_maxima_x64=nulls,
        reset_counterexample=reset,
    )


def exercise(cell, profile, backend, graph):
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine

    x, targets = workload(cell, backend, profile)
    _, cap, top, draws = cell
    cfg = EngineConfig(
        backend=backend,
        precision=profile,
        random_seed=SEED,
        metric_names=("pearson",),
        permutation_tests=draws,
        num_repeats=1,
        significance_top_n=SELECTED,
        permutation_p_threshold=THRESHOLD,
        budget=ComputeBudget(
            max_comb_size=2,
            max_combinations_per_k=cap,
            top_features_for_higher_k=top,
            keep_in_vram=False,
        ),
    )
    engine = GafimeEngine(cfg)

    def inputs():
        return [hashlib.sha256(a).hexdigest() for a in [x] + [t for t, _ in targets]]

    before = inputs()
    eager = [snapshot(engine.analyze(x, t), cfg, ref, False) for t, ref in targets]
    lifecycle = [0] if len(targets) == 1 else [0, 0, 1, 1, 0]
    for enabled in (False, True) if graph else (False,):
        h = engine.compile(x, targets[0][0], flags=CompileFlags(graph=enabled))
        try:
            assert h.graph_requested is enabled
            previous = 0
            for pos in lifecycle:
                t, ref = targets[pos]
                if pos != previous:
                    h.update_target(t)
                    assert not h.graph_replayed
                assert snapshot(h.analyze(), cfg, ref, enabled) == eager[pos]
                assert h.graph_replayed is enabled
                previous = pos
        finally:
            h.close()
    assert inputs() == before
    if len(targets) == 2:
        assert eager[0]["order"] != eager[1]["order"]
    return dict(
        cell=cell, profile=profile, inputs=before, eager=eager, compiled=lifecycle
    )


def installation(source, tree, wheel):
    import gafime
    from gafime import gafime_py

    env = Path(sys.prefix).resolve()
    native = Path(gafime_py.__file__).resolve(strict=True)
    assert (
        native.is_relative_to(env)
        and native.parent == Path(gafime.__file__).resolve().parent
    )
    assert re.fullmatch("[0-9a-f]{40}", source) and re.fullmatch("[0-9a-f]{40}", tree)
    # Source and tree come from the builder. Check the actual installed bytes here.
    with ZipFile(wheel) as z:
        files = [
            p.relative_to(native.parent.parent).as_posix()
            for p in native.parent.rglob("*.py")
        ]
        assert set(files) == {
            n for n in z.namelist() if n.startswith("gafime/") and n.endswith(".py")
        }
        for path in files + ["gafime/" + native.name]:
            assert z.read(path) == (native.parent.parent / path).read_bytes(), path
    return native, dict(
        source=source, tree=tree, wheel=checksum(wheel), native=checksum(native)
    )


def compare(args):
    a, b = [json.loads(path.read_bytes()) for path in (args.old, args.new)]
    for r in (a, b):
        assert r["runner"] == RUNNER and r["digest"] == digest(r["cases"])
        assert [(tuple(c["cell"]), c["profile"]) for c in r["cases"]] == [
            (cell, profile) for cell in PARTS[r["part"]] for profile in r["profiles"]
        ]
    left, right = a.pop("build"), b.pop("build")
    assert all(left[k] != right[k] for k in ("source", "tree", "wheel", "native"))
    assert encode(a) == encode(b), (
        "mismatched results, runner, payload or configuration"
    )
    return dict(
        old=left,
        new=right,
        backend=a["backend"],
        graph=a["graph"],
        cells=len(a["cases"]),
        digest=a["digest"],
        profiles=a["profiles"],
        part=a["part"],
    )


def record(args):
    global np
    assert sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 15)
    assert (
        sys.platform == "linux"
        and sys.byteorder == "little"
        and sys.maxsize == 2**63 - 1
    )
    assert not os.getenv("LD_PRELOAD") and not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
    assert not args.graph or args.backend != "core", "graph requires CUDA or ROCm"
    assert len(args.profiles) == len(set(args.profiles))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[var] = "1"
    os.environ["GAFIME_V1_ANALYZE_CACHE_SIZE"] = "0"
    threads = os.environ.setdefault("RAYON_NUM_THREADS", "1")
    assert threads in ("1", "2")
    import numpy as np

    native, build = installation(args.source, args.tree, args.wheel)
    libraries, payload = [native], None
    if args.backend != "core":
        lib = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]).resolve(
            strict=True
        )
        libraries.append(lib)
        payload = checksum(lib)
    cases = [
        exercise(cell, p, args.backend, args.graph)
        for cell in PARTS[args.part]
        for p in args.profiles
    ]
    maps = Path("/proc/self/maps").read_text().splitlines()
    for lib in libraries:
        st = lib.stat()
        assert any(
            path == str(lib)
            and "x" in flags
            and int(ino) == st.st_ino
            and os.makedev(*(int(v, 16) for v in dev.split(":"))) == st.st_dev
            for _, flags, _, dev, ino, *paths in (
                line.split(maxsplit=5) for line in maps
            )
            for path in paths
        ), lib
    return dict(
        schema="screen92-1",
        runner=RUNNER,
        build=build,
        payload=payload,
        backend=args.backend,
        graph=args.graph,
        part=args.part,
        profiles=args.profiles,
        seed=SEED,
        threshold=THRESHOLD,
        rows=64,
        metric="pearson",
        rayon=threads,
        python=sys.version.split()[0],
        numpy=np.__version__,
        cases=cases,
        digest=digest(cases),
    )


if __name__ == "__main__":
    if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise SystemExit("Use -IB with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    run = modes.add_parser("record")
    run.add_argument("--source", required=True)
    run.add_argument("--tree", required=True)
    run.add_argument("--wheel", type=Path, required=True)
    run.add_argument("--backend", choices=("core", "cuda", "rocm"), default="core")
    run.add_argument("--part", choices=PARTS, default="all")
    run.add_argument("--profiles", choices=PROFILES, nargs="+", default=PROFILES)
    run.add_argument(
        "--graph", action="store_true", help="also require compiled graph replay"
    )
    run.set_defaults(action=record)
    diff = modes.add_parser("compare")
    diff.add_argument("old", type=Path)
    diff.add_argument("new", type=Path)
    diff.set_defaults(action=compare)
    opts = cli.parse_args()
    print(encode(opts.action(opts)))
