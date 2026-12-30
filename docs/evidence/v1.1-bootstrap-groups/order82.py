"""Count native bootstrap work in three instrumented, disposable Rust source exports.

Run python3 -IBS order82.py /path/to/repository /new/output from the directory
containing order82.rs. Requires the pinned Git commits, Rust, tar and the cached
locked Cargo dependencies. Releases no wheel, makes no checkout changes and
does not measure time. Output TSV columns are requested threads, precision,
case, rows, candidates, repeats, participating worker count, counters in COUNTS
order, then candidate-major [mean bits, deviation bits] for all requested metrics.
The counts distinguish sorting less from doing less of every kind of work.
"""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

PINS = {
    "A": ("e2132d1d7c197d48f9017f6396bd430ffd94e506", "5b86b57f507b941582e47a5315e2be6965e893dc"),
    "B": ("e9b392d36407fc01a7f101bd1cc2870497fbde41", "71a2e7028ae30bcb92547df5c1e674e7913ebd78"),
    "C": ("9acfa7defba05fc1f56be765c1cb3a4441497574", "86b75671684e690b3f9c13b25de21cf9d986d8ad"),
}
PROBE_SHA = "417954d4eb7ca8022b2b370bbb9d0a30103e2f702f6f49e9536f0d92e0a1a7fc"
COUNTS = ("draw_sorts", "draw_sorted_rows", "source_sorts", "source_sorted_rows",
          "random_passes", "random_rows", "prefix_passes", "prefix_groups")
PROFILES = ("Fp32", "Mixed", "Fp64")
CASES = {
    "short": (63, 2, 3), "edge": (64, 3, 3), "two": (65, 4, 2),
    "composite": (257, 4, 5), "ties": (2048, 50, 9), "dense": (8191, 9, 7),
    "mask": (4099, 15, 5), "flat-x": (4099, 2, 3), "flat-y": (4099, 2, 3),
    "narrow": (4099, 2, 3), "disjoint": (4096, 2, 3), "sparse": (16384, 6, 5),
    "needle": (16384, 4, 3), "empty": (524288, 1, 3), "above": (524289, 1, 3),
}
MASK = (1 << 64) - 1
STEP = 0x9E3779B97F4A7C15


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def splitmix(x):
    z = (x + STEP) & MASK
    z = ((z ^ z >> 30) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ z >> 27) * 0x94D049BB133111EB) & MASK
    return z ^ z >> 31


@lru_cache(maxsize=None)
def draw_counts(n, j, r, rows):
    keep = set(rows)
    if not keep or len(keep) == n:
        return [len(keep)] * r
    domain = 0xB00757A9 ^ (MASK - 593 * j)
    result = []
    for repeat in range(r):
        seed = splitmix(201 ^ domain * STEP ^ repeat * 0xD1B54A32D192ED03)
        result.append(sum(splitmix(seed + t * STEP) % n in keep for t in range(n)))
    return result


@lru_cache(maxsize=None)
def expected(arm, profile, case):
    n, k, r = CASES[case]
    classic = arm == "A" or case in ("short", "two", "above", "composite")
    ordered_target = False
    a = [0] * len(COUNTS)
    for j in range(k):
        if case in ("empty", "above", "disjoint"):
            rows = ()
        elif case == "sparse":
            rows = tuple(i for i in range(n) if (i + j) % 31 == 0)
        elif case == "needle":
            rows = (11, 42)
        elif case == "mask":
            rows = tuple(i for i in range(n) if i % 5 != 1 and not (j % 3 == 1 and i % 7 == 2))
        else:
            rows = range(n)
        masses = draw_counts(n, j, r, rows)
        if classic:
            a[0] += 2 * sum(bool(m) for m in masses)
            a[1] += 2 * sum(masses)
            a[4] += r
            continue
        if not rows or case in ("flat-x", "flat-y") or (case == "mask" and j % 3 == 2):
            continue
        if case == "narrow" and profile != "Fp64":
            continue
        share = case not in ("sparse", "needle") and (case != "mask" or j % 3 == 0)
        axes = 1 if share and ordered_target else 2
        ordered_target |= share
        groups = len({(i * 19 + j * 13) % 103 for i in rows})
        if case == "dense":
            groups = len(rows)
        elif case == "narrow":
            groups = 13
        a[2] += axes
        a[3] += axes * len(rows)
        expanded = sum(m > 1 for m in masses)
        a[4] += (r + expanded if arm == "B" else r)
        prefixes = r if arm == "B" else expanded
        a[6] += 2 * prefixes
        a[7] += prefixes * (groups + len(rows))  # finite Y is a permutation
    a[5] = a[4] * n
    return a


def instrument(cpu, arm, probe):
    def append(file, anchor, text):
        path = cpu / "src" / file
        s = path.read_text()
        require(s.count(anchor) == 1, anchor)
        path.write_text(s.replace(anchor, anchor + "\n    " + text))

    append("kernels/precision.rs",
           "fn rank_axis<T: PartialOrd, R: RankValue>(values: &[T], order: &mut Vec<usize>) -> Vec<R> {",
           "crate::significance::order82::count(0, values.len());")
    append("significance.rs", "    prepare_bootstrap_buffer(sampled_target, rows)?;",
           "order82::count(2, rows);")
    if arm in ("B", "C"):
        file = "significance/bootstrap_order.rs"
        append(file, "        self.by_row.resize(values.len(), MISSING);",
               "super::order82::count(1, order.len());")
    if arm == "C":
        append(file, "        right.reset(y)?;",
               "super::order82::count(2, x.by_row.len());")
        append(file, "    fn finish(&mut self) {",
               "super::order82::count(3, self.counts.len());")
    if arm == "B":
        append(file, "fn paired(x: &Labels, y: &Labels, seed: u64, mut visit: impl FnMut(usize, usize)) {",
               "super::order82::count(2, x.by_row.len());")
        append(file, "    fn prefix(&mut self) -> OrchestratorResult<usize> {",
               "super::order82::count(3, self.counts.len());")
    (cpu / "src/significance").mkdir(exist_ok=True)
    (cpu / "src/significance/order82.rs").write_bytes(probe)
    with (cpu / "src/significance.rs").open("ab") as stream:
        stream.write(b"\npub mod order82;\n")
    (cpu / "examples").mkdir(exist_ok=True)
    (cpu / "examples/order82.rs").write_text("fn main() { gafime_cpu::significance::order82::run(); }\n")


def digest(data):
    return sha256(data).hexdigest()


def build(repo, arm, work, probe):
    rev, tree = PINS[arm]
    git = ["git", "--no-replace-objects", "-C", repo]
    refs = sp.check_output(git + ["rev-parse", rev + "^{commit}", rev + "^{tree}"], text=True)
    require(refs.split() == [rev, tree], refs)
    archive = sp.check_output(git + ["archive", "--format=tar", rev, "Cargo.toml", "Cargo.lock", "crates"])
    sp.run(["tar", "xf", "-", "-C", work], input=archive, check=True)
    cpu = work / "crates/gafime-cpu"
    path = cpu / "src/kernels/precision.rs"
    raw = path.read_bytes()
    kernel_sha = digest(raw)
    instrument(cpu, arm, probe)
    env = dict(os.environ, TMPDIR=str(work), CARGO_TARGET_DIR=str(work / "target"),
               CARGO_INCREMENTAL="0", CARGO_NET_OFFLINE="true", CARGO_PROFILE_DEV_DEBUG="0")
    for key in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        env.pop(key, None)
    command = ["cargo", "build", "-j1", "--quiet", "--locked", "--offline",
               "--message-format=json-render-diagnostics", "-p", "gafime-cpu", "--example", "order82"]
    messages = sp.check_output(command, cwd=work, env=env).splitlines()
    binary, = [Path(m["executable"]) for m in map(json.loads, messages)
               if m.get("executable") and m["target"]["name"] == "order82"]
    require(binary.resolve().is_relative_to(work / "target"), "unexpected binary")
    trace = sp.check_output([binary], cwd=work, env=env)
    names = ["significance.rs", "kernels/precision.rs", "significance/order82.rs"]
    if arm in ("B", "C"):
        names.append("significance/bootstrap_order.rs")
    hashes = {name: digest((cpu / "src" / name).read_bytes()) for name in names}
    return trace, dict(commit=rev, tree=tree, kernel_sha256=kernel_sha,
                       instrumented_sha256=hashes, command=command,
                       binary_sha256=digest(binary.read_bytes()), trace_sha256=digest(trace))


def check(arm, trace):
    cells, active = {}, {}
    for line in trace.decode().splitlines():
        t, profile, case, n, k, r, workers, counts, bits = line.split("\t")
        key = (int(t), profile, case)
        require(key not in cells and CASES[case] == tuple(map(int, (n, k, r))), key)
        counters, values = json.loads(counts), json.loads(bits)
        want = expected(arm, profile, case)
        require(counters == want, (arm, key, counters, want))
        require(int(bool(any(want))) <= int(workers) <= int(t), key)
        require(len(values) == (4 if case == "composite" else 2) * int(k), key)
        exp_mask = 0x7f800000 if profile == "Fp32" else 0x7ff0000000000000
        require(all(type(i) is int and 0 <= i < (1 << (32 if profile == "Fp32" else 64))
                    and i & exp_mask != exp_mask for i in values), key)
        if case in ("disjoint", "flat-x", "flat-y", "empty", "above") or (
                case == "narrow" and profile != "Fp64"):
            require(not any(values), ("positive zero", key))
        if case == "mask":
            require(all(values[i:i + 2] == [0, 0] for i in range(4, len(values), 6)), key)
        cells[key] = values
        active[key] = int(workers)
    require(set(cells) == set(product([1, 2], PROFILES, CASES)), "missing cases")
    require(all(cells[1, p, c] == cells[2, p, c] for p, c in product(PROFILES, CASES)), "pools")
    return cells, sum(v == 2 for v in active.values())


def main(repo, output):
    os.umask(0o077)
    probe = Path(__file__).with_suffix(".rs").read_bytes()
    require(digest(probe) == PROBE_SHA, "probe")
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
        tables[arm], info["two_participant_cases"] = check(arm, trace)
        info["counts"] = {p: {c: expected(arm, p, c) for c in CASES} for p in PROFILES}
        report[arm] = info
    require(tables["A"] == tables["B"] == tables["C"], "output mismatch between revisions")
    values = [tables["A"][k] for k in sorted(tables["A"])]
    report["matched_calls"] = len(values)
    report["matched_words"] = sum(map(len, values))
    report["result_sha256"] = digest(json.dumps(values, separators=(",", ":")).encode())
    (output / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(report["matched_calls"], report["matched_words"], report["result_sha256"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: order82.py REPO NEW_OUTPUT_DIR")
    main(*(Path(s).resolve() for s in sys.argv[1:]))
