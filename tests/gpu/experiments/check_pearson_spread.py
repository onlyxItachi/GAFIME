"""Replay a bounded constant-axis covariance sweep on an installed Linux build.

Run each payload in a separate process. Standard output retains even failing
cells as exact hexadecimal pairs. A mismatch exits 1 after the complete sweep.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

LENGTHS = (
    3,
    7,
    11,
    17,
    31,
    63,
    99,
    127,
    255,
    256,
    257,
    511,
    512,
    513,
    1025,
    2049,
    4097,
    8193,
    8199,
    16387,
    65537,
)
METRICS = ("pearson", "r2")


def replay(backend):
    import numpy as np
    from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py

    extension = Path(gafime_py.__file__).resolve(strict=True)
    if not extension.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("expected the installed wheel")
    print("engine", sha256(extension.read_bytes()).hexdigest(), file=sys.stderr)
    payload = None
    if backend != "core":
        payload = Path(os.environ[f"GAFIME_{backend.upper()}_V1_LIB"]).resolve(
            strict=True
        )
        print("payload", sha256(payload.read_bytes()).hexdigest(), file=sys.stderr)
    failures = 0
    print("backend,profile,rows,target,column,pearson,r2")
    for profile in ("fp32", "mixed", "fp64"):
        dtype = np.float64 if profile == "fp64" else np.float32
        engine = GafimeEngine(
            EngineConfig(
                backend=backend,
                precision=profile,
                metric_names=METRICS,
                random_seed=201,
                permutation_tests=0,
                num_repeats=1,
                budget=ComputeBudget(
                    max_comb_size=1,
                    max_combinations_per_k=5,
                    top_features_for_higher_k=0,
                    keep_in_vram=False,
                ),
            )
        )
        before = failures
        for n in LENGTHS:
            x = np.tile(np.array([0.1, 1.1, -7.7, 1], dtype=dtype), (n, 1))
            x[:, 3] = np.arange(n) % 3
            flat = x[:, 0].copy()
            masked = flat.copy()
            masked[n // 3] = np.nan
            handle = engine.compile(x, flat)
            try:
                for mode, target in (
                    ("flat", None),
                    ("vary", x[:, 3].copy()),
                    ("masked", masked),
                ):
                    if target is not None:
                        handle.update_target(target)
                    report = handle.analyze()
                    if (
                        report.backend.selected_backend != backend
                        or report.backend.effective_precision != profile
                    ):
                        raise RuntimeError("unexpected route")
                    rows = {r.combo: r.metrics for r in report.interactions}
                    if len(report.interactions) != 4 or set(rows) != {
                        (i,) for i in range(4)
                    }:
                        raise RuntimeError("unexpected family")
                    for i in range(4):
                        pair = tuple(float(rows[i,][k]).hex() for k in METRICS)
                        expected = 1.0 if mode == "vary" and i == 3 else 0.0
                        failures += pair != (expected.hex(),) * 2
                        print(backend, profile, n, mode, i, *pair, sep=",")
            finally:
                handle.close()
        print(profile, failures - before, "mismatched pairs", file=sys.stderr)
    if payload:
        paths = {
            Path(line.split(maxsplit=5)[-1].strip()).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if line.rstrip().endswith("/" + payload.name)
        }
        if paths != {payload}:
            raise RuntimeError("unexpected resident payload")
    return int(failures != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("core", "cuda", "rocm"))
    sys.exit(replay(parser.parse_args().backend))
