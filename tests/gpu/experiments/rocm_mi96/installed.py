"""Equal-work AMD installed check. Run one isolated process per payload."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import sys


def need(value, reason):
    if not value:
        raise RuntimeError(str(reason))


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False, default=vars)


def mapped(path):
    st = path.stat()
    for line in Path("/proc/self/maps").read_text().splitlines():
        _, flags, _, dev, inode, *names = line.split(maxsplit=5)
        if names == [str(path)] and "x" in flags and int(inode) == st.st_ino:
            if os.makedev(*(int(x, 16) for x in dev.split(":"))) == st.st_dev:
                return
    raise RuntimeError(f"unmapped payload {path.name}")


def inputs(n, pattern, dtype):
    import numpy as np

    # Each column consists of exact opposite pairs (plus zero for odd lengths).
    # Centering and arity <= 3 products are exact even in float32.
    rng = np.random.default_rng(892)
    v = rng.integers(-48, 49, size=(n // 2, 4), dtype=np.int32)
    if pattern == "skew":
        v[7:] = 0
        v[0, :] = 48
        v[1, :] = 1
    elif pattern == "tied":
        v[:, 3] = v[:, 0]
    x = np.zeros((n, 4), dtype=dtype)
    x[0:2 * len(v):2] = v
    x[1::2] = -v
    need(np.all(x.sum(axis=0, dtype=np.float64) == 0), "centering")
    return x, x[:, 0].copy(), x[:, 1] * x[:, 2]


def independent(x, y, requested):
    import numpy as np

    bins = max(b for b in (2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
               if b <= requested and (b == 2 or 8 * b * b <= y.size))

    def axis(col):
        lo, hi = col.min(), col.max()
        if hi == lo:
            return np.zeros(col.size, dtype=np.int64)
        z = (col - lo) * (col.dtype.type(bins) / (hi - lo))
        return np.clip(z, 0, bins - 1).astype(np.int64)

    tab = np.bincount(axis(x)*bins + axis(y), minlength=bins*bins).reshape(bins, bins)
    a, b = tab.sum(axis=1).tolist(), tab.sum(axis=0).tolist()
    n = y.size
    need(sum(a) == sum(b) == n, "global counts")
    cells = [(i, j, int(tab[i, j])) for i, j in zip(*tab.nonzero(), strict=True)]
    info = math.fsum(w * math.log((w*n) / (a[i]*b[j])) for i, j, w in cells)
    ax = sum(v != 0 for v in a)
    ay = sum(v != 0 for v in b)
    m = min(ax, ay)
    value = max(0.0, info - (ax-1)*(ay-1)/2) / (n * math.log(m)) if m > 1 else 0.0
    return dict(value=value, axes=[ax, ay], bins=bins, counts=digest(tab.astype("<u4").tobytes()),
                nonzero=len(cells), largest=int(tab.max()))


def grid():
    for p in ("fp32", "mixed", "fp64"):
        for n, pattern in ((73727, "tied"), (73728, "uniform"), (262149, "skew")):
            yield p, n, pattern, 96, 0, 1
    for n in (131071, 131072, 131073, 196613):
        yield "mixed", n, "skew", 96, 0, 1
    for b in (2, 4, 8, 12, 16, 24, 32, 48, 64):
        yield "mixed", 73749, "uniform", b, 0, 1
    yield "mixed", 73728, "tied", 96, 5, 3
    yield "mixed", 131077, "uniform", 96, 5, 1


def exercise(precision, n, pattern, bins, draws, repeats):
    from gafime import CompileFlags, ComputeBudget, EngineConfig, GafimeEngine
    import numpy as np

    x, y, z = inputs(n, pattern, np.float64 if precision == "fp64" else np.float32)

    def sources():
        return [digest(a) for a in (x, y, z)]

    before = sources()
    metrics = ("pearson", "mutual_info")
    cfg = EngineConfig(backend="rocm", precision=precision, metric_names=metrics,
                       mi_bins=bins, mi_approximate=True, random_seed=201, num_repeats=repeats,
                       permutation_tests=draws, significance_top_n=3, permutation_p_threshold=0.25,
                       budget=ComputeBudget(max_comb_size=3, top_features_for_higher_k=4,
                                            max_combinations_per_k=8, keep_in_vram=False))
    engine = GafimeEngine(cfg)

    def snapshot(report, graph):
        b = report.backend
        need(report.config == cfg and b.is_gpu and b.effective_precision == precision, "config")
        r = report.interactions
        raw, shape = r.metric_snapshot()
        size = 4 if precision == "fp32" else 8
        need(shape == (14, 2) and raw.itemsize == size, (shape, size))
        need(r.native_handle.graph_replayed is graph, "graph path")
        rows = list(r)
        ordered = list(r.ranked())
        values = np.asarray([[row.metrics[m] for m in metrics] for row in rows], dtype=b.result_dtype)
        need(values.tobytes() == raw.tobytes(), "native values")
        need(list(r.top_k(3)) == ordered[:3], "ranking")
        need(all(v.candidate_id == f"interaction:{i}" for i, v in enumerate(rows)), "identities")
        need(len({tuple(sorted(v.combo)) for v in rows}) == 14, "full families")
        need(bool(report.permutations) == bool(draws) and
             bool(report.stability) == (repeats > 1), "statistics")
        return dict(values=raw.hex(), ids=[v.candidate_id for v in ordered],
                    combos=[list(v.combo) for v in rows], diagnostic=r.native_handle.interaction_diagnostics,
                    permutations=[asdict(v) for v in report.permutations],
                    stability=[asdict(v) for v in report.stability], decision=report.decision,
                    warnings=report.warnings)

    result = []
    for target in (y, z):
        report = engine.analyze(x, target)
        first = snapshot(report, False)
        refs = []
        for v in report.interactions:
            signal = np.prod(x[:, v.combo], axis=1, dtype=x.dtype)
            ref = independent(signal, target, bins)
            delta = abs(v.metrics["mutual_info"] - ref["value"])
            need(delta <= (3e-7 if precision == "fp32" else 2e-15), (n, v.combo, ref, delta))
            refs.append(dict(ref, delta=delta))
        result.append(dict(snapshot=first, reference=refs))
    for graph in (False, True):
        h = engine.compile(x, y, flags=CompileFlags(graph=graph))
        try:
            prev = 0
            need(h.graph_requested is graph, "graph request")
            saved = []
            for k in (0, 0, 1, 1, 0):
                if prev != k:
                    h.update_target((y, z)[k])
                    need(not h.graph_replayed, "stale graph")
                report = h.analyze()
                need(h.graph_replayed is graph, "graph replay")
                need(encode(snapshot(report, graph)) == encode(result[k]["snapshot"]), "replay")
                saved.append((report, k))
                prev = k
        finally:
            h.close()
        for report, k in saved:
            need(encode(snapshot(report, graph)) == encode(result[k]["snapshot"]), "retained result")
    need(before == sources(), "input mutation")
    return dict(config=[precision, n, pattern, bins, draws, repeats], inputs=before, evidence=result)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode and not os.getenv("LD_PRELOAD")
         and not os.getenv("GAFIME_V1_BOUNDARY_MODULE") and not os.getenv("HSA_OVERRIDE_GFX_VERSION"),
         "isolation")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "RAYON_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[key] = "1"
    os.environ["GAFIME_V1_ANALYZE_CACHE_SIZE"] = "0"
    lib = Path(os.environ["GAFIME_ROCM_V1_LIB"]).resolve(strict=True)
    from gafime import gafime_py
    import numpy as np

    native = Path(gafime_py.__file__).resolve(strict=True)
    need(native.is_relative_to(Path(sys.prefix).resolve()), "wheel")
    rt = gafime_py.runtime_capabilities(backend="rocm", device_id=0, precision="mixed", probe=True)["runtime"]
    need(Path(rt["library_path"]).resolve(strict=True) == lib and rt["graph"]["supported"], "capabilities")
    cases = list(grid())
    i, j = map(int, sys.argv[1:3]) if len(sys.argv) > 1 else (0, len(cases))
    need(0 <= i < j <= len(cases), "case range")
    reports = []
    for args in cases[i:j]:
        print(args, file=sys.stderr, flush=True)
        reports.append(exercise(*args))
    for path in (native, lib):
        mapped(path)
    print(encode(dict(native=digest(native.read_bytes()), lib=digest(lib.read_bytes()),
                      runner=digest(Path(__file__).read_bytes()), python=sys.version.split()[0],
                      numpy=np.__version__, cases=reports)))


if __name__ == "__main__":
    main()
