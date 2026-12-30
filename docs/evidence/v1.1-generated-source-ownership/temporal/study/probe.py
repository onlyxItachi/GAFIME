"""Installed Core temporal ownership probe. The oracle uses only the stdlib."""

import ctypes as ct
import hashlib
import json
import math
import os
import random
import resource
import struct
import sys
from array import array
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

N, WIDTH, PREFIX, CAP = 8192, 65, 17, 9
CASES = {"screen": (2, 3), "top0": (0, 3), "limit0": (2, 0)}
PROFILES = ("mixed", "fp64")
THREADS = dict.fromkeys(
    ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
     "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "NUMEXPR_NUM_THREADS"), "1"
)
REJECTION = "target length must match the compiled matrix rows"
REPORTS = {
    "first": (0, 0), "warm1": (0, 0), "warm2": (0, 0),
    "changed": (1, 0), "rollback": (1, 0), "reseeded": (1, 1),
    "restored": (0, 1), "reset_result": (0, 0),
}
PHASES = (
    "compile", "first", "warm1", "warm2", "update", "changed", "reject",
    "rollback", "reseed", "reseeded", "restore", "restored", "reset",
    "reset_result", "close",
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def order(width, seed):
    cols = list(range(width))
    random.Random(seed).shuffle(cols)
    return cols[:CAP]


@lru_cache(None)
def design():
    # Both source columns must survive the raw and expanded caps for each
    # seed. Pick odd Walsh masks to avoid a nearly constant step signal.
    choices = []
    for seed in range(201, 1201):
        raw, expanded = order(PREFIX, seed), order(PREFIX + 3, seed)
        common = set(raw).intersection(expanded, range(2, PREFIX, 2))
        generated = set(expanded).difference(range(PREFIX))
        if len(common) >= 2 and len(generated) >= 2:
            for prior, candidates, gen in choices:
                shared = sorted(common.intersection(candidates))
                if (len(shared) >= 2 and len(gen | generated) == 3
                        and raw != order(PREFIX, prior) and expanded != order(PREFIX + 3, prior)):
                    return (prior, seed), shared[:2]
            choices.append((seed, common, generated))
    raise ValueError("fixture design")


def sign(i, j):
    return 1 if ((i // 4) & (j + 1)).bit_count() % 2 else -1


@lru_cache(None)
def column(j):
    return [sign(i, j) for i in range(N)]


def inputs(profile):
    storage = "d" if profile == "fp64" else "f"
    block = array(storage, (sign(i, j) for i in range(512) for j in range(WIDTH)))
    a, b = design()[1]
    return block * (N // 512), array(storage, column(a)), array(storage, (-x for x in column(b)))


def shuffled(y, seed, draw):
    step, mod = 0x9E3779B97F4A7C15, 1 << 64

    def word(key, k):
        x = (key + k * step) % mod
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) % mod
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) % mod
        return x ^ (x >> 31)

    start = word(seed ^ (step * 0xA5A5A5A5) ^ (draw * 0xD1B54A32D192ED03), 1)
    z = list(y)
    for i in range(N - 1, 0, -1):
        j = word(start, N - i) % (i + 1)
        z[i], z[j] = z[j], z[i]
    return z


def correlation(x, y):
    # Integer sums and products up to the final normalization.
    n, sx, sy = len(x), sum(x), sum(y)
    xx = n * sum(a * a for a in x) - sx * sx
    yy = n * sum(b * b for b in y) - sy * sy
    xy = n * sum(a * b for a, b in zip(x, y, strict=True)) - sx * sy
    return xy / math.sqrt(xx * yy)


def scores(j, y):
    x = column(j)
    delta = [u - v for u, v in zip(x[1:], x[:-1], strict=True)]
    return correlation(x, y), correlation(x[:-1], y[1:]), correlation(delta, y[1:])


@lru_cache(None)
def oracle(target, seed_index, generated):
    seeds, sources = design()
    src, seed = sources[target], seeds[seed_index]
    y = [(-1 if target else 1) * v for v in column(src)]
    ids = order(PREFIX + 3 * generated, seed)
    raw, lag, delta = scores(src, y)
    expected = [raw if j == src else 0.0 if j < PREFIX else lag if j == PREFIX else delta
                for j in ids]
    need(src in ids and all(v == 0 or abs(v) > .20 for v in expected), "separation")
    # Bound every shuffled family, even if a different source wins a tie.
    bounds(target, seed_index)
    return ids, expected


@lru_cache(None)
def bounds(target, seed_index):
    seed, src = design()[0][seed_index], design()[1][target]
    y = [(-1 if target else 1) * v for v in column(src)]
    result = []
    for draw in range(3):
        z = shuffled(y, seed, draw)
        high = max(abs(v) for j in range(PREFIX) for v in scores(j, z))
        need(high < .10, "insufficient null separation")
        result.append(high.hex())
    return result


def labels(src, generated):
    names = [f"f{j}" for j in range(PREFIX)]
    if generated:
        names += [f"f{src}_{suffix}1" for suffix in ("lag", "delta", "velocity")]
    return names


def config(profile, case, draws):
    top, limit = CASES[case]
    return dict(
        backend="core", precision=profile, metric_names=["pearson"], num_repeats=1,
        permutation_tests=draws, significance_top_n=CAP, random_seed=design()[0][0],
        budget=dict(max_comb_size=1, max_feature_candidate=PREFIX,
                    max_combinations_per_k=CAP, top_k_features_for_time_series=top,
                    max_time_series_candidates=limit, keep_in_vram=False),
    )


def cases():
    for profile in PROFILES:
        for case in CASES:
            for draws in ((0, 1, 3) if case == "screen" else (0, 3)):
                yield f"{profile}/{case}/p{draws}", profile, case, draws


def validate_report(row, profile, generated, draws, target, seed_index):
    ids, expected = oracle(target, seed_index, generated)
    names = labels(design()[1][target], generated)
    need(row["names"] == names and row["combos"] == [[j] for j in ids]
         and row["candidate_ids"] == list(range(CAP)), "changed identities")
    need(row["diagnostics"] == [[0, j >= PREFIX] for j in ids], "diagnostics")
    values = struct.unpack(f"<{CAP}d", bytes.fromhex(row["scores"]))
    for j, actual, want in zip(ids, values, expected, strict=True):
        need(actual == want if j < PREFIX else abs(actual - want) <= 2e-12,
             f"independent Pearson {profile}/{j} {actual} != {want}")
    ranked = sorted(range(CAP), key=lambda i: (-abs(values[i]), i))
    selected = ranked if draws else []
    need(row["ranked"] == ranked and row["selected"] == selected, "rank or significance")
    ps = [1 / (1 + draws) if expected[i] else 1.0 for i in selected]
    need(row["p"] == [struct.pack("<d", x).hex() for x in ps], "inclusive maxT")
    need(row["means"] == [struct.pack("<d", values[i]).hex() for i in selected]
         and row["stds"] == ["00" * 8] * len(selected), "statistics")


def expected_count(phase, screened, draws, original):
    screen = 2 * int(screened)
    if phase == "compile":
        return 1 + screen
    if phase in ("reseed", "reset"):
        return screen
    if phase in ("update", "restore"):
        return screen + int(original)
    if phase in REPORTS:
        return draws * (screen + int(original))
    return 0


def validate(worker, original, instrumented):
    need(0 < worker["peak_kib"] < 400 * 1024, "worker peak")
    need(set(worker["cases"]) == {name for name, *_ in cases()}, "missing cases")
    common = {}
    for name, profile, case, draws in cases():
        trial = worker["cases"][name]
        generated = case == "screen"
        expected_size = N * WIDTH * (8 if profile == "fp64" else 4)
        need(trial["size"] == expected_size and trial["cfg"] == config(profile, case, draws)
             and trial["rejection"] == REJECTION and trial["closed"], "case scope")
        need(trial["inputs"] == [sha(a) for a in inputs(profile)], "input identity")
        refs = trial["reports"]
        need(set(refs) == set(REPORTS), "report inventory")
        by_state = {}
        for phase, key in REPORTS.items():
            report = refs[phase]
            validate_report(report, profile, generated, draws, *key)
            observed = {k: v for k, v in report.items() if k not in ("selected", "p", "means", "stds")}
            need(common.setdefault((profile, generated, key), observed) == observed,
                 "draw count or disabled-generation control changed observed rows")
            need(by_state.setdefault(key, report) == report, f"{name}/{phase} drift")
        need(len({sha(packed(r)) for r in by_state.values()}) == 4, "unchanged state")
        need(trial["held"] == refs["first"], "old report mutated")
        traces = trial["traces"]
        need(set(traces) == (set(PHASES) if instrumented else set()), "trace inventory")
        for phase, vector in traces.items():
            want = expected_count(phase, generated, draws, original)
            need(len(vector) == 6 and all(type(n) is int and n >= 0 for n in vector)
                 and vector[3:] == [0, 0, 0] and sum(vector[:3]) == want,
                 f"{name}/{phase} requests {vector}, expected {want}")
        need(trial["controls"] == ([[0, 0, 0, 1, 1, 1]] * 2 if instrumented else []),
             "calibration")


def mappings(native, observer):
    expected = {p for p in (native, observer) if p}
    seen = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or "x" not in parts[1]:
            continue
        path = Path(parts[5])
        if path not in expected and not path.name.startswith(("gafime_py.", "libgafime_")):
            continue
        stat = path.stat()
        need(path in expected and path not in seen and int(parts[4]) == stat.st_ino
             and os.makedev(*(int(v, 16) for v in parts[3].split(":"))) == stat.st_dev,
             "unexpected or ambiguous native mapping")
        seen[path] = tuple(int(v, 16) for v in parts[0].split("-"))
    need(set(seen) == expected, "missing mappings")
    return seen[native]


def installed(wheel, native):
    need(native.is_relative_to(Path(sys.prefix).resolve()), "installed extension required")
    with ZipFile(wheel) as z:
        names = z.namelist()
        modules = sorted(k for k in names if k.startswith("gafime/") and k.endswith(".py"))
        need(len(names) == len(set(names)) and "gafime/__init__.py" in modules
             and {p.relative_to(native.parent.parent).as_posix()
                  for p in native.parent.rglob("*.py")} == set(modules), "package inventory")
        for k in modules + ["gafime/" + native.name]:
            need((native.parent.parent / k).read_bytes() == z.read(k), "installed byte drift")
        return dict(wheel=sha(wheel.read_bytes()), extension=sha(native.read_bytes()),
                    package=sha(packed([[k, sha(z.read(k))] for k in modules])))


class Counter:
    def __init__(self, span):
        self.span = span
        api = ct.CDLL(None)
        size, ptr = ct.c_ulong, ct.c_void_p
        self.out = (size * 6)()
        self.begin = api.ts_begin
        self.end = api.ts_end
        self.begin.argtypes = (size, size, size)
        self.end.argtypes = (ct.POINTER(size),)
        self.begin.restype = self.end.restype = ct.c_int
        for name, args in (("malloc", [size]), ("calloc", [size, size]),
                           ("realloc", [ptr, size]), ("free", [ptr])):
            fn = getattr(api, name)
            fn.restype = None if name == "free" else ptr
            fn.argtypes = args
            setattr(self, name, fn)

    def measure(self, log, key, n, fn, *args):
        need(self.begin(n, *self.span) == 1, "counter already running")
        try:
            return fn(*args)
        finally:
            need(self.end(self.out) == 1, "inactive counter")
            log[key] = list(self.out)

    def control(self, n):
        def exercise():
            for size in (n - 1, n, n + 1):
                p = self.malloc(size)
                need(p, "control malloc")
                self.free(p)
                p = self.calloc(8, size // 8) if size == n else self.calloc(1, size)
                need(p, "control calloc")
                self.free(p)
                p = self.malloc(64)
                need(p, "control origin")
                q = self.realloc(p, size)
                if not q:
                    self.free(p)
                    raise MemoryError("control realloc")
                self.free(q)

        trace = {}
        self.measure(trace, "control", n, exercise)
        need(trace["control"] == [0, 0, 0, 1, 1, 1], "observer calibration")
        return trace["control"]


def observe(report, names, profile):
    values, shape = report.metric_snapshot()
    need(report.selected_backend == "core" and report.execution_placement == "gafime_cpu"
         and not report.graph_replayed and not report.is_gpu and report.precision == profile
         and (report.rows, report.cols, report.max_arity) == (N, len(names), 1)
         and report.metric_ids == [1] and shape == (CAP, 1)
         and values.format == "d" and report.interaction_diagnostics_available, "native report")

    def vectors(rows):
        need(all(v.typecode == "d" and len(v) == 1 for v in rows), "wrong lane")
        return [v.tobytes().hex() for v in rows]

    return dict(names=names, scores=bytes(values).hex(),
                combos=[report.combo(i) for i in range(CAP)],
                candidate_ids=[report.candidate_id(i) for i in range(CAP)],
                diagnostics=[list(pair) for pair in report.interaction_diagnostics],
                ranked=report.ranked_indices(), selected=report.significance_rows(),
                p=vectors(report.significance_pvalues()), means=vectors(report.significance_means()),
                stds=vectors(report.significance_stds()))


def collect(native, profile, case, draws, counter):
    cfg = config(profile, case, draws)
    x, y, b = inputs(profile)
    pristine = [sha(a) for a in (x, y, b)]
    saved_y = y.tobytes()
    n = x.itemsize * len(x)
    traces, reports, controls = {}, {}, []
    if counter:
        controls.append(counter.control(n))

    def call(key, fn, *args):
        if counter:
            return counter.measure(traces, key, n, fn, *args)
        return fn(*args)

    def checkpoint(key):
        report = call(key, handle.analyze)
        generated = case == "screen"
        need(handle.generated_feature_start == (PREFIX if generated else None)
             and not handle.closed, "generated boundary")
        reports[key] = observe(report, handle.feature_names, profile)
        return report

    handle, names = call("compile", native.compile_time_series, cfg, memoryview(x),
                         memoryview(y), N, WIDTH, [f"f{j}" for j in range(WIDTH)], [1], [], True)
    try:
        need(handle.feature_names == names and pristine == [sha(a) for a in (x, y, b)],
             "ingestion changed inputs")
        first = checkpoint("first")
        # Poison the original caller buffers after acquisition. Their contents
        # must never be re-read for a draw, replacement or reseed.
        x[:] = array(x.typecode, [0]) * len(x)
        y[:] = array(y.typecode, [0]) * N
        checkpoint("warm1")
        checkpoint("warm2")
        call("update", handle.update_target, memoryview(b))
        need(sha(b) == pristine[2], "caller target changed")
        b[:] = array(b.typecode, [0]) * N
        checkpoint("changed")
        try:
            call("reject", handle.update_target, memoryview(y)[:-1])
        except ValueError as exc:
            rejection = str(exc)
            need(rejection == REJECTION, "wrong rejection")
        else:
            raise ValueError("short target accepted")
        checkpoint("rollback")
        call("reseed", handle.reseed, design()[0][1])
        checkpoint("reseeded")
        call("restore", handle.update_target_buffer, saved_y)
        checkpoint("restored")
        call("reset", handle.reseed, design()[0][0])
        checkpoint("reset_result")
    finally:
        call("close", handle.close)
    held = observe(first, names, profile)
    if counter:
        controls.append(counter.control(n))
    return dict(size=n, cfg=cfg, inputs=pristine, traces=traces, controls=controls,
                reports=reports, held=held, rejection=rejection, closed=handle.closed)


def worker(wheel, expected_observer):
    from gafime import gafime_py

    need(sys.platform == "linux" and sys.byteorder == "little" and sys.flags.isolated
         and sys.flags.dont_write_bytecode and not os.getenv("LD_AUDIT")
         and not any(k.startswith("GAFIME_") for k in os.environ)
         and all(os.getenv(k) == v for k, v in THREADS.items()), "worker controls")
    native = Path(gafime_py.__file__).resolve(strict=True)
    artifact = installed(wheel, native)
    observer = Path(os.environ["LD_PRELOAD"]) if os.getenv("LD_PRELOAD") else None
    object_sha = sha(observer.read_bytes()) if observer else "-"
    need(object_sha == expected_observer, "observer mismatch")
    span = mappings(native, observer)
    counter = Counter(span) if observer else None
    data = {name: collect(gafime_py, p, c, d, counter) for name, p, c, d in cases()}
    need(mappings(native, observer) == span and installed(wheel, native) == artifact,
         "installed mapping or bytes changed")
    record = dict(artifact=artifact, observer=object_sha, cases=data, pid=os.getpid(),
                  environment=dict(cpu=sorted(os.sched_getaffinity(0)), nice=os.nice(0),
                                   python=sys.version, kernel=os.uname().release,
                                   interpreter=sha(Path(sys.executable).read_bytes()),
                                   libc=os.confstr("CS_GNU_LIBC_VERSION"), threads=THREADS),
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    sys.stdout.buffer.write(packed(record))


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
