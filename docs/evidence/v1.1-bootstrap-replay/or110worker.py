"""Installed compiled Core report. CPython -IB <file> <wheel> <warm|check> <forward|reverse> <cpu>."""

from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from zipfile import ZipFile

import numpy as np
import gafime
from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py

if not (__debug__ and sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit("use -IB")
RUNNER = sha256(Path(__file__).read_bytes()).hexdigest()


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, default=vars, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def installation(wheel):
    native = Path(gafime_py.__file__).resolve(strict=True)
    package = native.parent
    assert (
        package == Path(gafime.__file__).resolve().parent and package.name == "gafime"
    )
    assert package.is_relative_to(Path(sys.prefix).resolve()) and native.suffix == ".so"
    wheel_bytes = wheel.read_bytes()
    with ZipFile(BytesIO(wheel_bytes)) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        files = {
            p.relative_to(package.parent).as_posix() for p in package.rglob("*.py")
        }
        assert files == {
            p for p in names if p.startswith("gafime/") and p.endswith(".py")
        }
        hashes = {}
        for name in sorted(files | {"gafime/" + native.name}):
            data = (package.parent / name).read_bytes()
            assert archive.read(name) == data, (
                "Installed file differs from supplied wheel"
            )
            hashes[name] = sha256(data).hexdigest()
    native_hash = hashes.pop("gafime/" + native.name)
    env = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        gafime=gafime.__version__,
        machine=os.uname().machine,
        python_files=digest(hashes),
    )
    return dict(
        wheel=sha256(wheel_bytes).hexdigest(),
        native=native_hash,
        runner=RUNNER,
        environment=env,
        rayon_request=int(os.environ["RAYON_NUM_THREADS"]),
    )


# order, profile, population, number of columns, bootstrap repeats, metrics
CASES = [
    ("mixed-rank", "mixed", 8191, 8, 17, ("spearman",)),
    ("fp64-rank", "fp64", 8191, 8, 17, ("spearman",)),
    ("fp32-rank", "fp32", 8191, 8, 17, ("spearman",)),
    ("short", "mixed", 8191, 8, 3, ("spearman",)),
    ("long", "mixed", 8191, 8, 33, ("spearman",)),
    ("unique", "mixed", 8191, 8, 17, ("spearman",)),
    ("masked", "mixed", 8191, 8, 17, ("spearman",)),
    ("sparse", "mixed", 8191, 8, 17, ("spearman",)),
    ("wide", "mixed", 65537, 4, 7, ("spearman",)),
    ("small", "mixed", 257, 4, 17, ("spearman",)),
    ("control", "mixed", 8191, 8, 1, ("spearman",)),
    ("mixed-p", "mixed", 8191, 8, 17, ("pearson",)),
]


def snapshot(report, cfg, profile, w):
    back = report.backend
    assert report.config == cfg and back.selected_backend == "core" and not back.is_gpu
    assert back.requested_precision == back.effective_precision == profile
    assert back.storage_dtype == ("float64" if profile == "fp64" else "float32")
    assert (
        back.result_dtype
        == back.reduction_dtype
        == ("float32" if profile == "fp32" else "float64")
    )
    rows = list(report.interactions)
    stats = list(report.stability)
    assert {tuple(row.combo) for row in rows} == {(j,) for j in range(w)}
    assert len(rows) == w and len(stats) == (w if cfg.num_repeats > 1 else 0)
    assert not report.permutations
    raw, shape = report.interactions.metric_snapshot()
    assert shape == (w, len(cfg.metric_names))
    assert raw.format == ("f" if profile == "fp32" else "d")
    assert all(math.isfinite(v) for r in rows for v in r.metrics.values())
    if stats:
        assert {tuple(r.combo) for r in stats} == {(j,) for j in range(w)}
        assert all(math.isfinite(v) for r in stats for v in r.metrics_std.values())
        assert any(v > 0 for r in stats for v in r.metrics_std.values())
    return digest(
        [
            back,
            report.feature_names,
            rows,
            stats,
            report.warnings,
            report.decision,
            sha256(raw.tobytes()).hexdigest(),
        ]
    )


def run(case, timed):
    key, profile, n, w, repeats, metrics = case
    dt = np.float64 if profile == "fp64" else np.float32
    i = np.arange(n, dtype=np.int64)
    x = np.column_stack(
        [(((11 + 2 * j) * i + i // (j + 2) + 31 * j) % 127 - 63) / 16 for j in range(w)]
    ).astype(dt)
    y = (((31 * i + i // 11) % 157 - 78) / 32).astype(dt)
    if key == "unique":
        x = np.column_stack(
            [(((37 + 13 * j) * i + 31 * j) % n - n // 2) / 16 for j in range(w)]
        ).astype(dt)
        y = (((57 * i + 31) % n - n // 2) / 32).astype(dt)
        assert all(len(np.unique(a)) == n for a in (*x.T, y))
    if key == "sparse":
        y[i % 4 != 2] = np.nan
        for j in range(w):
            x[i % 7 == j % 7, j] = np.nan
    if key == "masked":
        y[9::67] = np.nan
        for j in range(w):
            x[(23 + j) :: 89, j] = np.nan
    cfg = EngineConfig(
        backend="core",
        precision=profile,
        metric_names=metrics,
        random_seed=201,
        budget=ComputeBudget(max_comb_size=1, keep_in_vram=False),
        permutation_tests=0,
        num_repeats=repeats,
        significance_top_n=w,
    )
    data = [sha256(a.tobytes()).hexdigest() for a in (x, y)]
    eng = GafimeEngine(cfg)
    art = eng.compile(x, y, [f"x{j}" for j in range(w)])
    try:
        expected = None
        readings = []
        clock = time.clock_gettime_ns
        wall = time.CLOCK_MONOTONIC_RAW
        cpu = time.CLOCK_PROCESS_CPUTIME_ID
        for j in range(8 if timed else 2):
            if timed:
                c0 = clock(cpu)
                w0 = clock(wall)
            report = art.analyze()
            if timed:
                delta = clock(wall) - w0
                usage = clock(cpu) - c0
                assert min(delta, usage) > 0
                readings.append([delta, usage])
            got = snapshot(report, cfg, profile, w)
            if expected is None:
                expected = got
            assert got == expected
            del report
    finally:
        art.close()
    return dict(
        case=case, data=data, config=digest(cfg), report=expected, readings=readings
    )


def main():
    wheel, mode, direction, processor = sys.argv[1:]
    assert mode in ("warm", "check") and direction in ("forward", "reverse")
    assert os.sched_getaffinity(0) == {int(processor)}
    receipt = installation(Path(wheel))
    assert receipt["rayon_request"] == 1
    cases = CASES[:: 1 if direction == "forward" else -1]
    records = {c[0]: run(c, mode == "warm") for c in cases}
    assert all(
        os.sched_getaffinity(int(t.name)) == {int(processor)}
        for t in Path("/proc/self/task").iterdir()
    )
    print(
        json.dumps(
            dict(
                mode=mode,
                direction=direction,
                processor=int(processor),
                receipt=receipt,
                results=records,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
