"""Two idle-separated workers alternating batches of installed warm analyses.

Supply backend, full Core commit, wheel, then two (full DSO commit, path)
pairs. Use the same revision twice as a control. Run outside the source
tree on Linux with python -I -B. Each worker retains its own resident data
and GPU context. Compile and exercise exactly once before the first batch.
Only one is allowed to execute at a time. Timing starts inside that worker,
after two warm-up replays, and stops at report return. Neither IPC nor
result verification is timed. Report durations are wall nanoseconds.

The caller must establish the build-to-commit association independently.
"""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
import runpy
import subprocess
import sys
from time import perf_counter_ns, time_ns
from zipfile import ZipFile

RUNNER = Path(__file__).resolve()
COMMON = RUNNER.with_name("time_covariance.py")
REPLICATION = {
    "pair9": (253, 9, 2),
    "pair12": (192, 12, 2),
    "pair15": (97, 15, 2),
    "pair17": (224, 17, 2),
    "pair22": (240, 22, 2),
    "pair24": (255, 24, 2),
    "pair27": (128, 27, 2),
    "pair32": (232, 32, 2),
    "pair33": (256, 33, 2),
    "pair46": (209, 46, 2),
    "triple11": (254, 11, 3),
    "scaled_triple13": (211, 13, 3),
    "quad11": (251, 11, 4),
    "fifth9": (255, 9, 5),
    "after256": (258, 19, 2),
}
HELD_OUT = {
    "n63": (63, 8, 2),
    "n194": (194, 7, 2),
    "n252": (252, 5, 2),
    "n255": (255, 8, 2),
    "n256": (256, 8, 2),
    "n257": (257, 8, 2),
    "scaled_n253": (253, 6, 3),
    "n239": (239, 5, 4),
    "past": (256, 9, 2),
    "side": (255, 23, 2),
}
SHAPES = {
    "replicate": tuple(REPLICATION),
    "held": tuple(HELD_OUT),
    "tiny": ("one", "four", "five", "six", "tail", "block", "combo_multi"),
    "width": (
        "low_four",
        "tiny_rows",
        "serial_pairs",
        "short_wide",
        "wide",
        "serial_triples",
        "scaled_serial",
    ),
    "long": (
        "six_generic",
        "over",
        "generic_pairs",
        "generic_triples",
        "pair_mask",
        "masked",
    ),
}
PROFILES = ("fp32", "mixed", "fp64")
SAMPLES = 7
WARMUP = 2


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def order(pair, seed):
    # AB BA BA AB (or the reverse) balances linear drift within one cell.
    return (0, 1) if ((0, 1, 1, 0)[pair % 4] ^ (seed & 1)) == 0 else (1, 0)


def jobs(suite, seed):
    cells = [(p, c) for p in PROFILES for c in SHAPES[suite]]
    random.Random(seed).shuffle(cells)
    return cells


def emit(obj):
    print(json.dumps(obj, allow_nan=False, separators=(",", ":")), flush=True)


def execute(backend, wheel):
    import numpy as np
    from gafime import ComputeBudget, EngineConfig, compile, gafime_py

    f = runpy.run_path(str(COMMON))
    shapes = f["GRID_CASES"] | f["CASES"] | HELD_OUT | REPLICATION
    native = Path(gafime_py.__file__).resolve(strict=True)
    check(native.is_relative_to(Path(sys.prefix).resolve()), "foreign Core")
    with ZipFile(wheel) as z:
        check(z.read(f"gafime/{native.name}") == native.read_bytes(), "wrong extension")
        for name in z.namelist():
            if name.startswith("gafime/") and name.endswith(".py"):
                check(z.read(name) == (native.parent.parent / name).read_bytes(), name)
    payload = Path(os.environ[f"GAFIME_{backend.upper()}_V1_LIB"]).resolve(strict=True)
    runtime = gafime_py.runtime_capabilities(
        backend=backend, device_id=0, precision="mixed", probe=True
    )["runtime"]
    check(Path(runtime["library_path"]).resolve() == payload, "wrong payload")
    f["check_mappings"](native, payload)
    common = dict(
        device=runtime["device"],
        wheel=digest(wheel),
        extension=digest(native),
        python=sys.version,
        numpy=np.__version__,
        cpus=sorted(os.sched_getaffinity(0)),
        runner=digest(RUNNER),
        common=digest(COMMON),
        env={
            k: os.getenv(k)
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "RAYON_NUM_THREADS",
                "POLARS_MAX_THREADS",
            )
        },
    )
    initial = digest(payload)
    emit(dict(common=common, pid=os.getpid(), payload=initial))
    for request in sys.stdin:
        profile, case = json.loads(request)
        shape = shapes[case]
        x, y = f["inputs"](
            case, profile, shape, seed=1201 if case in REPLICATION else 201
        )
        _, cols, arity = shape
        family = {c for k in range(1, arity + 1) for c in combinations(range(cols), k)}
        cfg = EngineConfig(
            backend=backend,
            precision=profile,
            metric_names=("pearson", "r2"),
            num_repeats=1,
            permutation_tests=0,
            random_seed=201,
            budget=ComputeBudget(
                max_comb_size=arity,
                max_combinations_per_k=len(family),
                top_features_for_higher_k=cols,
                keep_in_vram=False,
            ),
        )

        def proof(r):
            return f["proof"](r, backend, profile, case, family)

        h = compile(x, y, config=cfg)
        try:
            control = proof(h.analyze())
            emit([shape, f["digest"](x), f["digest"](y), *control])
            for cmd in sys.stdin:
                if cmd == "close\n":
                    break
                check(cmd == "go\n", "unexpected request")
                for _ in range(WARMUP):
                    h.analyze()
                runs = []
                start = time_ns()
                for _ in range(SAMPLES):
                    t = perf_counter_ns()
                    report = h.analyze()
                    elapsed = perf_counter_ns() - t
                    runs.append((report, elapsed))
                stop = time_ns()
                check(
                    all(proof(r) == control for r, _ in runs), "score or metadata drift"
                )
                emit([start, stop, [ns for _, ns in runs]])
                del runs, report
        finally:
            h.close()
        emit("closed")
    f["check_mappings"](native, payload)
    check(
        initial == digest(payload)
        and common["cpus"] == sorted(os.sched_getaffinity(0)),
        "runtime drift",
    )


def ask(p, value):
    p.stdin.write(value + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline())


def measure(args):
    payloads = [args.left, args.right]
    refs = [args.a, args.b]
    for sha in (args.core, *refs):
        check(re.fullmatch("[0-9a-f]{40}", sha), "need full source hashes")
    result = dict(
        backend=args.backend,
        core=args.core,
        suite=args.suite,
        seed=args.seed,
        rounds=args.rounds,
        arms=refs,
        workers=[],
        cells=[],
    )
    with ExitStack() as stack:
        workers = []
        for path in payloads:
            env = {
                **os.environ,
                f"GAFIME_{args.backend.upper()}_V1_LIB": str(path.resolve(strict=True)),
            }
            p = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        str(RUNNER),
                        "_worker",
                        args.backend,
                        str(args.wheel),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )
            workers.append(p)
            info = json.loads(p.stdout.readline())
            check(info["payload"] == digest(path), "wrong payload receipt")
            result["workers"].append(info)
        left, right = result["workers"]
        check(
            left["common"] == right["common"] and left["pid"] != right["pid"],
            "worker mismatch",
        )
        for index, (profile, case) in enumerate(jobs(args.suite, args.seed)):
            a, b = [ask(w, json.dumps([profile, case])) for w in workers]
            check(a == b, f"parity {profile}/{case}")
            samples = []
            for pair in range(args.rounds):
                for side in order(pair, index + args.seed):
                    samples.append([side, *ask(workers[side], "go")])
            for w in workers:
                check(ask(w, "close") == "closed", "close")
            result["cells"].append([profile, case, a, samples])
        for w in workers:
            w.stdin.close()
            check(w.wait() == 0, "worker failure")
    emit(result)


def main():
    check(sys.flags.isolated and sys.platform == "linux", "use isolated Linux")
    if sys.argv[1:2] == ["_worker"]:
        execute(sys.argv[2], Path(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "rocm"))
    parser.add_argument("core")
    parser.add_argument("wheel", type=Path)
    parser.add_argument("a")
    parser.add_argument("left", type=Path)
    parser.add_argument("b")
    parser.add_argument("right", type=Path)
    parser.add_argument("--suite", choices=SHAPES, required=True)
    parser.add_argument("--rounds", type=int, choices=(4, 8, 12), default=4)
    parser.add_argument("--seed", type=int, default=201)
    measure(parser.parse_args())


if __name__ == "__main__":
    main()
