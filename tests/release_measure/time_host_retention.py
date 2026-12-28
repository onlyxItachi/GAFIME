"""Measure one installed GPU maxT lifecycle per process on Linux.

The memory question is about host residency after compile, while the handle
and caller's input are alive. smaps_rollup measures whole-process RSS outside
the clocks. It cannot attribute memory to the allocator, device or matrix.
Compare fresh alternating workers with the same payload and launch settings.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter_ns, time_ns
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve()
COMMON = HERE.with_name("time_covariance.py")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(buf):
    return sha256(buf).hexdigest()


def proof(value):
    return digest(json.dumps(value, allow_nan=False, sort_keys=True).encode())


def rss():
    fields = Path("/proc/self/smaps_rollup").read_text().splitlines()
    (item,) = [line for line in fields if line.startswith("Rss:")]
    _, value, unit = item.split()
    check(unit == "kB", "RSS unit")
    return int(value)


def measure(args):
    import gafime.gafime_py as native
    from gafime import ComputeBudget, EngineConfig, compile

    module = Path(native.__file__).resolve(strict=True)
    prefix = Path(sys.prefix).resolve()
    check(module.is_relative_to(prefix), "foreign native module")
    (wheel,) = (prefix.parent / "dist").glob("*.whl")
    source, tree, expected, *_ = (prefix.parent / "receipt").read_text().splitlines()
    wheel_id = digest(wheel.read_bytes())
    check(
        expected.split() == [wheel_id, "dist/" + wheel.name] and source == args.source,
        "wheel receipt",
    )
    with ZipFile(wheel) as archive:
        for file in archive.namelist():
            if file.startswith("gafime/") and file.endswith((".py", ".so")):
                check(
                    archive.read(file) == (module.parents[1] / file).read_bytes(), file
                )
        check("gafime/" + module.name in archive.namelist(), "missing extension")
    device = native.runtime_capabilities(
        backend=args.backend, device_id=0, precision=args.precision, probe=True
    )["runtime"]
    lib = Path(os.environ[f"GAFIME_{args.backend.upper()}_V1_LIB"]).resolve(strict=True)
    check(Path(device["library_path"]).resolve() == lib, "wrong payload")
    mapped = runpy.run_path(str(COMMON))["check_mappings"]
    mapped(module, lib)
    payload = digest(lib.read_bytes())
    # Fixed CUDA can conduct permutations on device. Adaptive runs need a
    # host target. Bootstrap of either kind additionally needs feature rows.
    bootstrap = args.case in ("bootstrap", "join")
    fixed = args.case == "fixed"
    n, w = (129, 64) if args.case == "join" else (131079, 64)
    tested = 520 if args.case == "join" else 6
    screen = 0 if fixed else 32 if args.case == "join" else 4
    expected_rows = w + screen * (screen - 1) // 2
    dtype = np.float64 if args.precision == "fp64" else np.float32
    x = (
        np.random.default_rng(1201)
        .integers(-64, 65, (n, w), dtype=np.int16)
        .astype(dtype)
    )
    x /= dtype(32)
    y = x[:, 0] + x[:, 1] * x[:, 2]
    z = x[:, 3] - x[:, 4] * x[:, 5]
    ids = [digest(v) for v in (x, y, z)]
    cfg = EngineConfig(
        backend=args.backend,
        precision=args.precision,
        metric_names=("pearson", "r2"),
        permutation_tests=3,
        num_repeats=3 if bootstrap else 1,
        significance_top_n=tested,
        random_seed=201,
        budget=ComputeBudget(
            max_comb_size=1 if fixed else 2,
            max_combinations_per_k=600,
            top_features_for_higher_k=screen,
            keep_in_vram=False,
        ),
    )
    times = {}
    memory = {}
    start = time_ns()

    def call(key, func, *a, **kw):
        t = perf_counter_ns()
        out = func(*a, **kw)
        times[key] = perf_counter_ns() - t
        return out

    def analyze(key):
        report = call(key, handle.analyze)
        raw, shape = report.interactions.metric_snapshot()
        check(
            report.backend.selected_backend == args.backend
            and report.backend.is_gpu
            and report.backend.effective_precision == args.precision,
            "execution fallback",
        )
        check(
            shape == (expected_rows, 2)
            and raw.format == ("f" if args.precision == "fp32" else "d"),
            "result shape or precision",
        )
        check(
            len(report.permutations) == tested
            and len(report.stability) == (tested if bootstrap else 0),
            "tested count",
        )
        order = [(r.candidate_id, r.combo) for r in report.interactions]
        check(len(set(order)) == expected_rows, "duplicate candidate")
        tested_ids = [(r.candidate_id, r.combo) for r in report.permutations]
        check(
            len(set(tested_ids)) == tested and set(tested_ids).issubset(order),
            "tested rows",
        )
        if bootstrap:
            check(
                tested_ids == [(r.candidate_id, r.combo) for r in report.stability],
                "permutation and bootstrap join",
            )
        return proof(
            [
                digest(raw),
                order,
                report.interactions.native_handle.ranked_indices(),
                asdict(report.decision),
                report.warnings,
                [asdict(r) for r in report.permutations],
                [asdict(r) for r in report.stability],
            ]
        )

    memory["before"] = rss()
    handle = call("compile", compile, x, y, config=cfg)
    try:
        memory["compiled"] = rss()
        first = analyze("first")
        memory["first"] = rss()
        check(all([analyze(f"warm{i}") == first for i in range(3)]), "unstable replay")
        call("update", handle.update_target, z)
        changed = analyze("changed")
        check(changed != first, "unchanged after update")
        call("restore", handle.update_target, y)
        check(analyze("restored") == first, "failed restore")
        memory["restored"] = rss()
    finally:
        call("close", handle.close)
    memory["closed"] = rss()
    stop = time_ns()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mapped(module, lib)
    check(
        ids == [digest(v) for v in (x, y, z)] and digest(lib.read_bytes()) == payload,
        "mutation",
    )
    return dict(
        source=source,
        tree=tree,
        wheel=wheel_id,
        extension=digest(module.read_bytes()),
        start=start,
        stop=stop,
        wall_ns=times,
        rss_kib=memory,
        peak_kib=peak,
        block=args.block,
        arm=args.arm,
        work=dict(
            case=args.case,
            rows=n,
            cols=w,
            x_bytes=x.nbytes,
            y_bytes=y.nbytes,
            screen=screen,
            tested=tested,
            permutations=3,
            repeats=cfg.num_repeats,
            inputs=ids,
            original=first,
            changed=changed,
            backend=args.backend,
            precision=args.precision,
            payload=payload,
            payload_revision=args.payload_revision,
            device=device["device"],
            cpu=sorted(os.sched_getaffinity(0)),
            runner=digest(HERE.read_bytes()),
            common=digest(COMMON.read_bytes()),
            python=sys.version,
            numpy=np.__version__,
            rayon=os.environ.get("RAYON_NUM_THREADS"),
            polars=os.environ.get("POLARS_MAX_THREADS"),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["cuda", "rocm"])
    p.add_argument("precision", choices=["fp32", "mixed", "fp64"])
    p.add_argument("case", choices=["adaptive", "fixed", "bootstrap", "join"])
    p.add_argument("block", type=int, choices=range(1, 5))
    p.add_argument("arm", choices=["before", "after"])
    p.add_argument("source")
    p.add_argument("payload_revision")
    args = p.parse_args()
    check(sys.platform == "linux" and sys.flags.isolated, "run with python -I on Linux")
    print(json.dumps(measure(args), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
