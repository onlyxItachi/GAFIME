"""Replay the paired-rank cancellation probe with an installed Linux wheel.

One process per backend and payload. Keep exact hexadecimal scores for
comparison, including both signs of zero. See the recorded CPU and GPU rows
in docs/evidence/v1.1-statistical-decisions.md.
"""

import argparse
import hashlib
import math
import os
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def windows():
    for precision in ("fp32", "mixed", "fp64"):
        if precision == "fp32":
            sizes = (
                129,
                131,
                135,
                171,
                183,
                257,
                513,
                1024,
                1025,
                2003,
                4096,
                4097,
                8193,
            )
        else:
            sizes = (8193, 16384, 16387, 16389)
        for n in sizes:
            yield precision, n


def replay(backend):
    import numpy as np
    from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py

    extension = Path(gafime_py.__file__).resolve(strict=True)
    if not extension.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("use the installed wheel")
    payload = None
    if backend != "core":
        payload = Path(os.environ[f"GAFIME_{backend.upper()}_V1_LIB"]).resolve(
            strict=True
        )
    print("engine", digest(extension), file=sys.stderr)
    if payload:
        print("payload", digest(payload), file=sys.stderr)
    mismatches = 0
    for profile, n in windows():
        engine = GafimeEngine(
            EngineConfig(
                backend=backend,
                precision=profile,
                metric_names=("spearman",),
                permutation_tests=0,
                num_repeats=1,
                budget=ComputeBudget(
                    max_comb_size=1,
                    max_combinations_per_k=3,
                    keep_in_vram=False,
                    top_features_for_higher_k=0,
                ),
            )
        )
        x = np.ones((n, 3), dtype=np.float64 if profile == "fp64" else np.float32)
        x[0, 1] = 0
        x[:2, 2] = 0
        for target in (0, 2):
            report = engine.analyze(x, x[:, target].copy())
            if (
                report.backend.selected_backend != backend
                or report.backend.effective_precision != profile
            ):
                raise RuntimeError("unexpected route")
            if payload:
                paths = {
                    Path(line.split(maxsplit=5)[-1].strip()).resolve()
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if line.rstrip().endswith("/" + payload.name)
                }
                if paths != {payload}:
                    raise RuntimeError("unexpected resident payload")
            values = {r.combo: r.metrics["spearman"] for r in report.interactions}
            if set(values) != {(0,), (1,), (2,)} or len(report.interactions) != 3:
                raise RuntimeError("unexpected candidate table")
            scores = [values[(i,)] for i in range(3)]
            expected = (
                [0.0, math.sqrt((n - 2) / (2 * (n - 1))), 1.0] if target else [0.0] * 3
            )
            mismatches += sum(
                ref == 0 and v.hex() != (0.0).hex() for v, ref in zip(scores, expected)
            )
            print(backend, profile, n, target, *(v.hex() for v in scores), sep=",")
    print("constant-axis differences", mismatches, file=sys.stderr)
    return int(mismatches != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("core", "cuda", "rocm"))
    sys.exit(replay(parser.parse_args().backend))
