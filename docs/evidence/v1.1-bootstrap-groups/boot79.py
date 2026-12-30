"""Installed Core bootstrap comparison. Use isolated CPython -IB. See boot79.md."""

import argparse
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode):
    raise SystemExit("Use -IB with assertions enabled")

RHO = "spearman"
PROFILES = ("fp32", "mixed", "fp64")
PARTS = ("all", "small", "wide")
SMALL = {"short", "ties", "two", "threshold", "duplicates", "multi", "overflow", "masked"}
WIDE = {"wide0", "wide3"}
EXPECTED = {"all": SMALL | WIDE, "small": SMALL, "wide": WIDE}
RUNNER = sha256(Path(__file__).read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, default=vars, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def compare(files):
    assert len(files) >= 2, "Supply at least two JSON records"
    records = [json.loads(Path(f).read_bytes()) for f in files]
    results = records[0]["results"]
    assert results["profile"] in PROFILES and results["part"] in PARTS
    assert set(results["cases"]) == EXPECTED[results["part"]]
    assert all(c[t]["varying"] for c in results["cases"].values() for t in ("a", "b"))
    builds, workers, cells = {}, set(), set()
    for record in records:
        receipt = record["receipt"]
        assert receipt["runner"] == RUNNER
        assert receipt["environment"] == records[0]["receipt"]["environment"]
        assert record["results_sha256"] == digest(record["results"])
        assert record["results"] == results, "Profile, part, inputs or public results differ"
        w, native, threads = receipt["wheel"], receipt["native"], receipt["rayon_request"]
        assert threads in (1, 2)
        assert len(w) == len(native) == 64
        assert builds.setdefault(w, native) == native
        assert (w, threads) not in cells, "Repeated wheel and worker request"
        cells.add((w, threads))
        workers.add(threads)
    assert len(cells) == len(builds) * len(workers), "Unbalanced wheel and worker panel"
    assert len(set(builds.values())) == len(builds), "Distinct wheels contain identical extensions"
    print(encode(dict(matched=len(files), profile=results["profile"], part=results["part"],
                      cases=len(results["cases"]), results_sha256=digest(results),
                      native_builds=len(builds), workers=sorted(workers))))


if sys.argv[1:2] == ["compare"]:
    compare(sys.argv[2:])
    raise SystemExit(0)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--wheel", type=Path, required=True)
parser.add_argument("--profile", choices=PROFILES, required=True)
parser.add_argument("--part", choices=PARTS, default="all")
args = parser.parse_args()
assert sys.implementation.name == "cpython" and sys.platform == "linux"
assert sys.maxsize == (1 << 63) - 1 and sys.byteorder == "little"
assert not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
assert os.environ.get("RAYON_NUM_THREADS") in ("1", "2")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
    os.environ[var] = "1"

import numpy as np
import gafime
from gafime import ComputeBudget, EngineConfig, GafimeEngine, gafime_py

STORAGE = np.float64 if args.profile == "fp64" else np.float32
REDUCE = np.float32 if args.profile == "fp32" else np.float64


def installation(wheel):
    native = Path(gafime_py.__file__).resolve(strict=True)
    package = native.parent
    assert package == Path(gafime.__file__).resolve().parent and package.name == "gafime"
    assert package.is_relative_to(Path(sys.prefix).resolve()) and native.suffix == ".so"
    wheel_bytes = wheel.read_bytes()
    with ZipFile(BytesIO(wheel_bytes)) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        files = {p.relative_to(package.parent).as_posix() for p in package.rglob("*.py")}
        assert files == {p for p in names if p.startswith("gafime/") and p.endswith(".py")}
        hashes = {}
        for name in sorted(files | {"gafime/" + native.name}):
            data = (package.parent / name).read_bytes()
            assert archive.read(name) == data, "Installed file differs from supplied wheel"
            hashes[name] = sha256(data).hexdigest()
    native_hash = hashes.pop("gafime/" + native.name)
    env = dict(python=sys.version.split()[0], numpy=np.__version__, gafime=gafime.__version__,
               machine=os.uname().machine, python_files=digest(hashes))
    return dict(wheel=sha256(wheel_bytes).hexdigest(), native=native_hash, runner=RUNNER,
                environment=env, rayon_request=int(os.environ["RAYON_NUM_THREADS"]))


def stream(seed, domain, index):
    # Independent integer replay of the documented SplitMix64 schedule.
    mask, step = (1 << 64) - 1, 0x9E3779B97F4A7C15

    def mix(z):
        z &= mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    state = mix((seed ^ (domain * step) ^ (index * 0xD1B54A32D192ED03)) + step)
    while True:
        state = (state + step) & mask
        yield mix(state)


def rho(x, y):
    # Sort the sampled values directly. Twice the centered rank is the
    # number below minus the number above, including ties across ±0.
    assert len(x) == len(y) <= 257
    keep = np.isfinite(x) & np.isfinite(y)

    def centered(v):
        v = v[keep]
        ordered = np.sort(v)
        return ordered.searchsorted(v, "left") + ordered.searchsorted(v, "right") - len(v)

    u, v = centered(x), centered(y)
    # n*(n²-1)/3 < 2**24 for these fixtures, even fp32 moments are exact.
    xx, yy, xy = (REDUCE(t / 4) for t in (u @ u, v @ v, u @ v))
    if not xx or not yy:
        return REDUCE(0)
    return REDUCE(max(-1, min(1, xy / np.sqrt(xx * yy))))


def identity(row):
    family, number = row.candidate_id.split(":")
    assert family == "interaction"
    return int(number)


def oracle(x, y, cfg, rows, stability, permutations):
    # Form interactions once in descriptor order and in the storage lane.
    with np.errstate(over="ignore", invalid="ignore"):
        center = (np.add.accumulate(x, axis=0, dtype=REDUCE)[-1] / REDUCE(len(x))).astype(STORAGE)
        z = x - center
        signals = {}
        for row in rows:
            a, *tail = row.combo
            signal = z[:, a] if tail else x[:, a]
            for b in tail:
                signal = signal * z[:, b]
            signals[identity(row)] = signal
            assert row.metrics[RHO] == float(rho(signal, y))
    maxima = []
    for draw in range(cfg.permutation_tests):
        rng = stream(cfg.random_seed, 0xA5A5A5A5, draw)
        shuffled = y.copy()
        for i in range(len(y) - 1, 0, -1):
            j = next(rng) % (i + 1)
            shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        maxima.append(max(abs(rho(signal, shuffled)) for signal in signals.values()))
    for row in permutations:
        observed = abs(rho(signals[identity(row)], y))
        hits = sum(int(m >= observed) for m in maxima)
        assert row.p_values[RHO] == float(REDUCE(1 + hits) / REDUCE(1 + len(maxima)))
    samples = []
    for row in stability:
        draws = []
        for repeat in range(cfg.num_repeats):
            rng = stream(cfg.random_seed, 0xB00757A9 ^ identity(row), repeat)
            idx = [next(rng) % len(y) for _ in y]
            draws.append(rho(signals[identity(row)][idx], y[idx]))
        total = REDUCE(0)
        for value in draws:
            total += value
        mean = total / REDUCE(len(draws))
        squared = REDUCE(0)
        for value in draws:
            squared += (value - mean) * (value - mean)
        std = np.sqrt(squared / REDUCE(len(draws)))
        assert (row.metrics_mean[RHO], row.metrics_std[RHO]) == (float(mean), float(std)), identity(row)
        samples.append(draws)
    return sha256(np.asarray(samples, dtype=REDUCE).tobytes()).hexdigest()


def snapshot(report, cfg, x, y, check=False):
    backend = report.backend
    assert report.config == cfg and backend.selected_backend == "core" and not backend.is_gpu
    assert backend.requested_precision == backend.effective_precision == args.profile
    assert backend.storage_dtype == np.dtype(STORAGE).name
    assert backend.reduction_dtype == backend.result_dtype == np.dtype(REDUCE).name
    rows = list(report.interactions)
    s, p = list(report.stability), list(report.permutations)
    family = {c for k in range(1, cfg.budget.max_comb_size + 1)
              for c in combinations(range(x.shape[1]), k)}
    assert {tuple(sorted(r.combo)) for r in rows} == family
    assert len(family) == len(rows) == len(set(map(identity, rows)))
    names = cfg.metric_names
    raw, shape = report.interactions.metric_snapshot()
    assert shape == (len(rows), len(names)) and raw.format == ("f" if REDUCE is np.float32 else "d")

    def words(group, *fields):
        table = np.asarray([[[getattr(r, f)[m] for m in names] for f in fields] for r in group],
                           dtype=REDUCE)
        assert np.isfinite(table).all()
        return table.tobytes()

    observed = words(rows, "metrics")
    assert observed == raw.tobytes()

    def key(row):
        strength = max(abs(v) if m in (RHO, "pearson") else v for m, v in row.metrics.items())
        return -strength, identity(row)

    selected = sorted(rows, key=key)[:cfg.significance_top_n]
    for group, enabled in ((s, cfg.num_repeats > 1), (p, cfg.permutation_tests > 0)):
        assert [(identity(r), r.combo) for r in group] == (
            [(identity(r), r.combo) for r in selected] if enabled else [])
    assert s and any(r.metrics_std[RHO] > 0 for r in s)
    passed = any(
        (not p or p[i].p_values[m] <= float(REDUCE(cfg.permutation_p_threshold)))
        and row.metrics[m] != 0 and s[i].metrics_mean[m] != 0
        and s[i].metrics_std[m] <= float(REDUCE(cfg.stability_std_threshold))
        for i, row in enumerate(selected) for m in names
    )
    assert report.decision.signal_detected == passed
    record = dict(
        rows=len(rows), ids=list(map(identity, s)), permutation_rows=len(p),
        varying=sum(int(r.metrics_std[RHO] > 0) for r in s), passed=passed,
        observed=sha256(observed).hexdigest(), stability=words(s, "metrics_mean", "metrics_std").hex(),
        permutations=words(p, "p_values").hex(),
        public=digest([backend, report.feature_names, rows, p, s, report.warnings, report.decision]),
    )
    if check:
        return record, oracle(x, y, cfg, rows, s, p)
    return record


def run(name, cfg, x, a, b):
    small = len(x) <= 257
    names = [f"c{i}" for i in range(x.shape[1])]
    cold = replace(cfg, budget=replace(cfg.budget, keep_in_vram=False))
    eager = GafimeEngine(cold)
    results = dict(shape=list(x.shape), repeats=cfg.num_repeats, draws=cfg.permutation_tests,
                   metrics=cfg.metric_names, config=digest(cfg),
                   inputs=[sha256(t.tobytes()).hexdigest() for t in (x, a, b)])
    for label, target in (("a", a), ("b", b)):
        report = eager.analyze(x, target, names)
        if small:
            results[label], results[label + "_reference"] = snapshot(report, cold, x, target, True)
        else:
            results[label] = snapshot(report, cold, x, target)
            assert len(report.stability) == 50 and len(report.interactions) == 92
            assert any(len(r.combo) == 3 for r in report.stability)
        if name == "ties":
            twins = {tuple(r.combo): r for r in report.stability}
            one, two = twins[(0,)], twins[(1,)]
            assert identity(one) != identity(two) and one.metrics_mean[RHO] != two.metrics_mean[RHO]
        if name == "overflow":
            product = next(r for r in report.interactions if set(r.combo) == {0, 1})
            assert product.precision_diagnostics_available and not product.source_nonfinite
            assert product.interaction_overflow_rows == 2
        if name == "threshold" and label == "a":
            limit = REDUCE(report.stability[0].metrics_std[RHO])
            results["cut"] = limit.tobytes().hex()
            for t, passed in ((limit, True), (np.nextafter(limit, REDUCE(0)), False)):
                bound = replace(cold, stability_std_threshold=float(t))
                adjusted = GafimeEngine(bound).analyze(x, a, names)
                same = snapshot(adjusted, bound, x, a)
                assert same["passed"] == passed and same["stability"] == results["a"]["stability"]
    assert results["a"]["stability"] != results["b"]["stability"]
    if small:
        assert set(results["a"]["ids"]) == set(results["b"]["ids"])
    engine = GafimeEngine(cfg)
    if small:
        for label, target in (("a", a), ("a", a), ("b", b), ("a", a)):
            assert snapshot(engine.analyze(x, target, names), cfg, x, target) == results[label]
    artifact = engine.compile(x, a, names)
    try:
        first = artifact.analyze()
        assert snapshot(first, cfg, x, a) == snapshot(artifact.analyze(), cfg, x, a) == results["a"]
        if small:
            try:
                artifact.update_target(a[:-1])
            except ValueError as exc:
                assert "target length" in str(exc)
            else:
                raise AssertionError("Short target accepted")
            assert snapshot(artifact.analyze(), cfg, x, a) == results["a"]
        artifact.update_target(b.copy())
        assert snapshot(artifact.analyze(), cfg, x, b) == results["b"]
        if small:
            artifact.update_target(a.copy())
            assert snapshot(artifact.analyze(), cfg, x, a) == results["a"]
    finally:
        artifact.close()
    assert snapshot(first, cfg, x, a) == results["a"]
    assert results["inputs"] == [sha256(t.tobytes()).hexdigest() for t in (x, a, b)]
    return results


def cases():
    base = EngineConfig(backend="core", precision=args.profile, metric_names=(RHO,),
                        budget=ComputeBudget(max_comb_size=1), random_seed=201,
                        permutation_tests=0, num_repeats=3, significance_top_n=50)
    if args.part != "wide":
        for n, repeats in ((63, 3), (64, 3), (65, 2)):
            i = np.arange(n)
            col = (i % 7 - 3).astype(STORAGE)
            col[3::14] = -0.0
            x = np.column_stack([col, col, -col, i % 2, np.ones(n)]).astype(STORAGE)
            a, b = ((i * j % k).astype(STORAGE) for j, k in ((13, 17), (11, 29)))
            yield {63: "short", 64: "ties", 65: "two"}[n], replace(base, num_repeats=repeats), x, a, b
        i = np.arange(127)
        x = (i % 17).astype(STORAGE)[:, None]
        yield "threshold", replace(base, num_repeats=9), x, (x[:, 0] + i % 9).astype(STORAGE), (
            -x[:, 0] + (3 * i) % 7).astype(STORAGE)
        i = np.arange(128)
        x = np.column_stack([i % 9, i % 7, i % 11, i % 2, i % 13]).astype(STORAGE)
        a, b = ((i * j % k).astype(STORAGE) for j, k in ((7, 31), (37, 41)))
        joint = replace(base, num_repeats=5, permutation_tests=5, permutation_p_threshold=0.5)
        yield "duplicates", replace(joint, metric_names=(RHO, RHO)), x, a, b
        yield "multi", replace(joint, metric_names=EngineConfig().metric_names), x, a, b
        huge = 2.0 ** (515 if STORAGE is np.float64 else 68)
        x[0, :2], x[1, :2] = huge, -huge
        yield "overflow", replace(joint, budget=ComputeBudget(max_comb_size=2)), x, a, b
        i = np.arange(257)
        x = np.column_stack([i % 17, i % 2, i % 11, i % 5, i % 7]).astype(STORAGE)
        x[::2, 0], x[::3, 1], x[::4, 2] = np.nan, np.inf, -np.inf
        x[:, 3] = np.nan
        x[1, 4] = np.nextafter(STORAGE(1), STORAGE(2))
        a, b = ((i * j % k).astype(STORAGE) for j, k in ((19, 47), (7, 23)))
        a[::5], b[::3] = np.inf, np.nan
        yield "masked", joint, x, a, b
    if args.part != "small":
        rng = np.random.default_rng(201)
        x = rng.standard_normal((16_387, 8)).astype(STORAGE)
        a = (rng.standard_normal(len(x)) + 0.125 * x[:, 0]).astype(STORAGE)
        b = (rng.standard_normal(len(x)) - 0.25 * x[:, 2]).astype(STORAGE)
        budget = ComputeBudget(max_comb_size=3, max_combinations_per_k=56, top_features_for_higher_k=8)
        for draws in (0, 3):
            yield f"wide{draws}", replace(base, budget=budget, num_repeats=9,
                                         permutation_tests=draws), x, a, b


receipt = installation(args.wheel)
panel = {}
for name, cfg, x, a, b in cases():
    try:
        panel[name] = run(name, cfg, x, a, b)
    except Exception as exc:
        raise AssertionError((args.profile, name)) from exc
assert set(panel) == EXPECTED[args.part]
if "wide0" in panel:
    for label in ("a", "b"):
        for field in ("observed", "ids", "stability"):
            assert panel["wide0"][label][field] == panel["wide3"][label][field]
results = dict(profile=args.profile, part=args.part, cases=panel)
print(encode(dict(receipt=receipt, results=results, results_sha256=digest(results))))
