"""Exercise installed paired and ordered typed draws. No campaign clocks."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
        and os.environ.get("RAYON_NUM_THREADS") == "1"):
    raise SystemExit("Use -IB and one Rayon worker")

from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py
import numpy as np

rows, repeats = 67, 4
print("LIBRARY", sha256(Path(gafime_py.__file__).read_bytes()).hexdigest(), flush=True)
for profile in ("fp32", "mixed", "fp64"):
    for route, metrics in (("pair", ("pearson", "spearman")), ("order", ("spearman",))):
        engine = GafimeEngine(EngineConfig(
            precision=profile, backend="core", random_seed=201,
            budget=ComputeBudget(max_comb_size=1, keep_in_vram=False),
            metric_names=metrics, permutation_tests=0, num_repeats=repeats,
        ))
        dtype = np.float64 if profile == "fp64" else np.float32
        i = np.arange(rows)
        x = (i * 47 % 19).astype(dtype)[:, None]
        y = (i * 51 % 37).astype(dtype)
        print("BEGIN", route, profile, flush=True)
        report = engine.analyze(x, y)
        assert len(report.interactions) == len(report.stability) == 1
        item, = report.stability
        assert item.metrics_std["spearman"] > 0
        data = json.dumps([item.candidate_id, item.metrics_mean, item.metrics_std],
                          allow_nan=False, sort_keys=True)
        print("RESULT", route, profile, sha256(data.encode()).hexdigest(), flush=True)
print("DONE", flush=True)
