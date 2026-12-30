"""Count Core rank calls in two private source exports, without wall clocks.

    python3 -IBS rank72.py /path/to/git/repo /path/to/new-output-dir

Needs the pinned Git objects, tar, and pre-cached locked Cargo dependencies.
Run under your workstation guard. Both builds are serial, offline, default
dev profile with debug symbols off. No workspace file or Git ref is changed.
The observations concern instrumented typed execution after handle validation.
They do not measure installed performance. The rank counters exclude priming.

Each raw TSV row contains profile, pool size, case, ranked, count vector,
participating rank workers, peak simultaneous rank_axis scopes, and output.
The output arrays hold metric bits, padded descriptor words, candidate IDs,
ranks, families, and flags. Schedule-dependent worker data is kept separately
from the comparison of every deterministic result. For explicit recipe
rows, ranked is na. Each output item is [0, first invalid row] or [1, score
word after widening the native result to f64].
"""
from hashlib import sha256
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

PINS = {
    "A": ("0dfc05a12a89968cda309d9f53a78fc9b157a749", "77676a65556dc3d1718b6b586194df5d9d123951",
          "b387db63218ca4c4fa89a95bf4d36f8abce7aca59a60e61593ac3b26369d6ea5"),
    "B": ("760fb82c707f14ad2377d44b64a2afb2be55d102", "23b4d0cb705550f876dd48e56547fee681e57fb8",
          "064a4e52becec557668f28fa4f6ddff1cf78cf9a35b082575a5c9d2297df28b5"),
}
CASES = ("complete", "filtered", "bad-y", "single", "fixed", "adaptive",
         "warm", "labels", "plain", "replaced")
RECIPES = ("serial", "groups", "pulls")
PROFILES = ("Fp32", "Mixed", "Fp64")
COUNTS = ("full_x", "full_y", "filtered_x", "filtered_y", "adaptive_sorts")


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def digest(data):
    return sha256(data).hexdigest()


def insert_once(source, anchor, replacement):
    require(source.count(anchor) == 1, anchor)
    return source.replace(anchor, replacement)


def build(repo, arm, work, probe):
    rev, tree, kernel_sha = PINS[arm]
    git = ["git", "--no-replace-objects", "-C", repo]
    refs = sp.check_output(git + ["rev-parse", rev + "^{commit}", rev + "^{tree}"], text=True)
    require(refs.split() == [rev, tree], refs)
    archive = sp.check_output(git + ["archive", "--format=tar", rev, "Cargo.toml", "Cargo.lock", "crates"])
    sp.run(["tar", "xf", "-", "-C", work], input=archive, check=True)
    cpu = work / "crates/gafime-cpu"
    path = cpu / "src/kernels/precision.rs"
    raw = path.read_bytes()
    require(digest(raw) == kernel_sha, (arm, "unmodified kernel"))
    before = "    let x_ranks = rank_axis::<_, R>(x, &mut order);"
    fn = "fn rank_axis<T: PartialOrd, R: RankValue>(values: &[T], order: &mut Vec<usize>) -> Vec<R> {"
    adaptive = "    sort_finite_indices(values, &mut order);"
    text = insert_once(raw.decode(), before, "    crate::r69inspect::bind(x, y);\n" + before)
    text = insert_once(text, fn, fn + "\n    let _rank_scope = crate::r69inspect::enter(values);")
    text = insert_once(text, adaptive, "    crate::r69inspect::adaptive_sort();\n" + adaptive)
    path.write_bytes(text.encode())
    (cpu / "src/r69inspect.rs").write_bytes(probe)
    with (cpu / "src/lib.rs").open("ab") as stream:
        stream.write(b"\npub mod r69inspect;\n")
    (cpu / "examples").mkdir(exist_ok=True)
    (cpu / "examples/r69inspect.rs").write_bytes(b"fn main() { gafime_cpu::r69inspect::run(); }\n")
    env = dict(os.environ, TMPDIR=str(work), CARGO_TARGET_DIR=str(work / "target"),
               CARGO_INCREMENTAL="0", CARGO_NET_OFFLINE="true", CARGO_PROFILE_DEV_DEBUG="0")
    for key in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        env.pop(key, None)
    command = ["cargo", "build", "-j1", "--quiet", "--locked", "--offline",
               "--message-format=json-render-diagnostics", "-p", "gafime-cpu", "--example", "r69inspect"]
    messages = sp.check_output(command, cwd=work, env=env).splitlines()
    binary, = [Path(m["executable"]) for m in map(json.loads, messages)
               if m.get("executable") and m["target"]["name"] == "r69inspect"]
    require(binary.resolve().is_relative_to(work / "target"), "unexpected binary")
    trace = sp.check_output([binary], cwd=work, env=env)
    return trace, dict(commit=rev, tree=tree, kernel_sha256=kernel_sha,
                       patched_kernel_sha256=digest(path.read_bytes()), command=command,
                       binary_sha256=digest(binary.read_bytes()), trace_sha256=digest(trace))


def expected(arm, case):
    if case in RECIPES:
        return [8, 8 if arm == "A" else (3 if case == "pulls" else 1), 0, 0, 0]
    if case == "adaptive":
        return [0, 0, 0, 0, 24]  # 23 feature sorts and one compatible adaptive target
    if case == "plain":
        return [0] * 5
    filtered = {"filtered": 3, "bad-y": 23}.get(case, 0)
    n = (1 if case == "single" else 23) - filtered
    y = 0 if case == "warm" else n
    if arm == "B" and case in ("complete", "filtered", "fixed", "replaced", "labels"):
        y = 1
    return [n, y, filtered, filtered, 0]


def check(arm, trace):
    results = {}
    overlaps = 0
    keys = [(t, p, name, batch)
            for t, p in product(("1", "2"), PROFILES)
            for name in RECIPES + CASES
            for batch in (("na",) if name in RECIPES else ("false", "true"))]
    lines = trace.decode("ascii").splitlines()
    require(len(lines) == len(keys), (arm, len(lines)))
    descriptors = [[i, 2**32 - 1] for i in range(8)] + list(combinations(range(6), 2))
    for key, line in zip(keys, lines):
        threads, profile, case, mode = key
        p, t, name, ranked, counts, workers, peak, output = line.split("\t")
        require((t, p, name, ranked) == key, (arm, key))
        calls = json.loads(counts)
        require(calls == expected(arm, case), (arm, key, calls))
        low, high = (1, int(threads)) if sum(calls[:4]) else (0, 0)
        require(low <= int(peak) <= int(workers) <= high, (arm, key, workers, peak))
        overlaps += int(peak) > 1
        if case in RECIPES:
            rows = json.loads(output)
            require([item[0] for item in rows] == [0] + [1] * 8 + [0], key)
            require(rows[0][1] == 0 and rows[-1][1] < 1025, key)
            require(rows[1] == rows[5] and rows[2] == rows[3] == rows[6] == rows[7], key)
            results[key] = rows
            require(rows == results["1", profile, "serial", "na"], ("group mismatch", key))
            continue
        bits, combos, ids, ranks, families, flags = json.loads(output)
        size = 1 if case == "single" else (5 if mode == "true" else 23)
        width = {"fixed": 2, "adaptive": 4, "plain": 2}.get(case, 1)
        require(len(bits) == size * width and ranks == list(range(size))
                and families == [1] * size and flags == [0] * size, key)
        if mode == "false":
            require(ids == list(range(size)), key)
        else:
            all_bits = results[threads, profile, case, "false"][0]
            code, nbytes = (">f", 4) if profile == "Fp32" else (">d", 8)
            scores = [struct.unpack(code, b.to_bytes(nbytes, "big"))[0] for b in all_bits[::width]]
            finite = [i for i, v in enumerate(scores) if math.isfinite(v)]
            require(ids == sorted(finite, key=lambda i: (-scores[i], i))[:size], key)
            require(bits == [v for i in ids for v in all_bits[i*width:(i+1)*width]], key)
        require(combos == ([0] if case == "single" else [v for i in ids for v in descriptors[i]]), key)
        results[key] = json.loads(output)
        require(results[key] == results["1", profile, case, mode], ("pool mismatch", key))
    return results, overlaps


def main(repo, output):
    os.umask(0o077)
    probe = Path(__file__).with_suffix(".rs").read_bytes()
    require(digest(probe) == "74e733f55b4ed0392396c02f0b5e43c6f95dfa0e0a3f5cd59ba28913578beb9c", "probe")
    require(not output.is_relative_to(repo), "place receipts outside the checkout")
    output.mkdir()
    report = dict(rustc=sp.check_output(["rustc", "-Vv"], text=True),
                  runner_sha256=digest(Path(__file__).read_bytes()), probe_sha256=digest(probe),
                  count_order=COUNTS)
    tables = {}
    for arm in PINS:
        with tempfile.TemporaryDirectory(dir=output, prefix="export-") as tmp:
            trace, info = build(repo, arm, Path(tmp), probe)
        (output / (arm + ".tsv")).write_bytes(trace)
        tables[arm], info["overlapping_cases"] = check(arm, trace)
        info["calls_per_case"] = {name: expected(arm, name) for name in RECIPES + CASES}
        report[arm] = info
    require(tables["A"] == tables["B"], "output mismatch between revisions")
    report["matched_calls"] = len(tables["A"])
    report["result_sha256"] = digest(json.dumps(list(tables["A"].values()), separators=(",", ":")).encode())
    text = json.dumps(report, indent=2, sort_keys=True)
    (output / "report.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: rank72.py REPO NEW_OUTPUT_DIR")
    main(*(Path(s).resolve() for s in sys.argv[1:]))
