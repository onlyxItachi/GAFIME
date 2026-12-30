"""Pinned single-worker Rust heap census. Build, run and compare are separate."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys

PINS = {
    "A": ("e2132d1d7c197d48f9017f6396bd430ffd94e506", "5b86b57f507b941582e47a5315e2be6965e893dc"),
    "C": ("9acfa7defba05fc1f56be765c1cb3a4441497574", "86b75671684e690b3f9c13b25de21cf9d986d8ad"),
}
PROBE = "ac753a96329d0bd4d6a5b544f131ba3bdb558e9bd379b75424954699f69f7f54"
PROFILES = ("Fp32", "Mixed", "Fp64")
CASES = {
    "short": (63, 2, 3), "edge": (64, 3, 3), "two": (65, 4, 2),
    "composite": (257, 4, 5), "ties": (2048, 50, 9), "dense": (8191, 9, 7),
    "mask": (4099, 15, 5), "flat-x": (4099, 2, 3), "flat-y": (4099, 2, 3),
    "narrow": (4099, 2, 3), "disjoint": (4096, 2, 3), "sparse": (16384, 6, 5),
    "needle": (16384, 4, 3), "oversample": (4099, 1, 3),
    "mix-ds": (16384, 8, 3), "mix-sd": (16384, 8, 3),
    "cap-needle": (524288, 1, 3), "cap-full": (524288, 1, 3),
    "cap-pair": (524288, 4, 3), "above-full": (524289, 1, 3),
    "empty": (524288, 1, 3), "above": (524289, 1, 3),
}
ROLES = {
    10: "draw_x", 11: "draw_y", 12: "paired_x", 13: "paired_y",
    14: "sort_order", 15: "draw_rank_x", 16: "draw_rank_y",
    17: "order_count_x", 18: "count_y", 19: "map_x", 20: "shared_y",
    21: "masked_y", 22: "slot_x", 23: "slot_y", 24: "sample_vectors",
    25: "repeats", 26: "metric_scores", 30: "summaries", 31: "means", 32: "stds",
}
ROW = {name for op, name in ROLES.items() if op <= 23}
OUTPUT = {"summaries", "means", "stds"}
RUNNER = sha256(Path(__file__).read_bytes()).hexdigest()


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def digest(data):
    return sha256(data).hexdigest()


def save(path, value):
    with path.open("xb") as dest:
        dest.write(encode(value) + b"\n")


def instrument(work, arm, probe):
    cpu = work / "crates/gafime-cpu"
    src = cpu / "src"
    sig = src / "significance.rs"
    kernel = src / "kernels/precision.rs"
    order = src / "significance/bootstrap_order.rs"
    paths = [sig, kernel] + ([order] if arm == "C" else [])
    before = {str(p.relative_to(cpu)): digest(p.read_bytes()) for p in paths}
    safe, example = probe.split(b"// === EXAMPLE ===\n")
    module = src / "significance/bytes82.rs"
    main = cpu / "examples/bytes82.rs"
    for file, data in ((module, safe), (main, example)):
        file.parent.mkdir(exist_ok=True)
        with file.open("xb") as f:
            f.write(data)
    with sig.open("a") as f:
        f.write("\npub mod bytes82;\n")

    def insert(file, marker, lines, *, count=1, first=False):
        text = file.read_text()
        require(text.count(marker) == count, (file.name, marker, "pin changed"))
        lines = lines.replace("@", "crate::significance::bytes82::")
        replacement = lines + "\n" + marker if first else marker + "\n" + lines
        file.write_text(text.replace(marker, replacement))

    insert(sig, "                prepare_bootstrap_samples(&mut scratch.samples, metrics.len(), repeats)?;",
           "@candidate(candidate);", count=3, first=True)
    insert(sig, "    prepare_bootstrap_buffer(sampled_target, rows)?;",
           "@vector(10, sampled_signal); @vector(11, sampled_target);")
    insert(sig, "    for metric_samples in samples {", "@vector(24, samples);", first=True)
    insert(sig, "        prepare_bootstrap_buffer(metric_samples, repeats)?;", "@vector(25, metric_samples);")
    insert(kernel, "    out.reserve(metrics.len());", "@vector(26, out);")
    insert(kernel, "        if filtered.0.is_empty() {",
           "@vector(12, &filtered.0); @vector(13, &filtered.1);", first=True)
    insert(kernel, "    let x_ranks = rank_axis::<_, R>(x, &mut order);",
           "@vector(14, &order); @vector(15, &x_ranks);")
    insert(kernel, "    R::rank_correlation(&x_ranks, &y_ranks)",
           "if let Cow::Owned(v) = &y_ranks { @vector(16, v); }", first=True)
    if arm == "C":
        insert(order, "                prepare_bootstrap_samples(samples, 1, repeats)?;",
               "@candidate(candidate);", first=True)
        insert(order, "        prepare_bootstrap_buffer(rows, signal.len())?;", "@vector(17, rows);")
        insert(order, "        let hint = (2 * rows.len()).min(signal.len());",
               "@event(7, 0, 0, rows.len(), hint);")
        insert(order, "        prepare_bootstrap_buffer(&mut self.right.ranks, hint)?;",
               "@vector(22, &self.left.ranks); @vector(23, &self.right.ranks);")
        insert(order, "        self.x.build(signal, rows)?;", "@vector(19, &self.x.by_row);")
        insert(order, "                y.build(target, rows)?;", "@vector(20, &y.by_row);")
        insert(order, "            masked.build(target, rows)?;", "@vector(21, &masked.by_row);")
        insert(order, "        right.reset(y)?;",
               "@vector(17, &left.counts); @vector(18, &right.counts);")
        insert(order, "        if left.ranks.len() <= 1 {",
               "@vector(22, &left.ranks); @vector(23, &right.ranks);\n"
               "@event(8, 0, 0, left.ranks.len(), left.ranks.capacity());", first=True)
    after = {str(p.relative_to(cpu)): digest(p.read_bytes()) for p in paths + [module, main]}
    return before, after


def environment(work):
    env = dict(os.environ, TMPDIR=str(work), CARGO_TARGET_DIR=str(work / "target"),
               CARGO_INCREMENTAL="0", CARGO_NET_OFFLINE="true", CARGO_BUILD_JOBS="1",
               RAYON_NUM_THREADS="1", GIT_NO_LAZY_FETCH="1")
    for key in list(env):
        if key.startswith("CARGO_PROFILE_") or key in (
                "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"):
            del env[key]
    return env


def build(arm, repo, work):
    rev, tree = PINS[arm]
    require(not work.is_relative_to(repo), "use a fresh directory outside the repository")
    probe = Path(__file__).with_suffix(".rs").read_bytes()
    require(digest(probe) == PROBE, "wrong Rust probe")
    work.mkdir()
    env = environment(work)
    git = ["git", "--no-replace-objects", "--no-optional-locks", "-C", str(repo)]
    refs = sp.check_output(git + ["rev-parse", "--show-toplevel", rev+"^{commit}", rev+"^{tree}"],
                           text=True, env=env).splitlines()
    require(refs == [str(repo), rev, tree], "repository, commit or tree mismatch")
    archive = sp.check_output(git + ["archive", "--format=tar", rev, "Cargo.toml", "Cargo.lock",
                                     "crates"], env=env)
    sp.run(["tar", "xf", "-"], input=archive, check=True, cwd=work, env=env)
    before, after = instrument(work, arm, probe)
    command = ["cargo", "build", "-j1", "--locked", "--offline", "--release", "--quiet",
               "--message-format=json-render-diagnostics", "-p", "gafime-cpu", "--example", "bytes82"]
    versions = {cmd: sp.check_output([cmd, "-Vv"], env=env, cwd=work, text=True)
                for cmd in ("rustc", "cargo")}
    messages = sp.check_output(command, cwd=work, env=env).splitlines()
    binary, = [Path(m["executable"]) for m in map(json.loads, messages)
               if m.get("executable") and m["target"]["name"] == "bytes82"]
    require(binary.resolve().is_relative_to(work / "target"), "unexpected binary")
    info = dict(arm=arm, commit=rev, tree=tree, runner=RUNNER, probe=PROBE, versions=versions,
                lock=digest((work/"Cargo.lock").read_bytes()), before=before, after=after,
                binary=str(binary.relative_to(work)), executable=digest(binary.read_bytes()),
                command=command)
    save(work / "build82.json", info)
    print(arm, rev, info["executable"], digest(encode(info)))



def anonymize(raw, key):
    """Replace addresses with allocation ordinals, keeping an ordinal through realloc."""
    ids, events = {}, []
    next_id = 1
    for op, p, q, size, extra in raw:
        if op in (1, 2):
            require(p and not q and p not in ids, (key, "failed or duplicate allocation"))
            ident = ids[p] = next_id
            next_id += 1
        elif op in (5, 6, 7, 8):
            require(not p and not q, (key, "bad marker"))
            ident = 0
        else:
            require(p in ids, (key, "out-of-window reference"))
            ident = ids[p]
            if op in (3, 4):
                del ids[p]
            if op == 3:
                require(q and q not in ids, (key, "failed resize"))
                ids[q] = ident
            else:
                require(not q and (op == 4 or op in ROLES), (key, "unknown operation"))
        events.append([op, ident, size, extra])
    require(not ids, (key, "leaked allocation"))
    return events


def census(events, arm, profile, case):
    n, k, repeats = CASES[case]
    key = (arm, profile, case)
    t = 8 if profile == "Fp64" else 4
    r = 4 if profile == "Fp32" else 8
    ordered = arm == "C" and 64 <= n <= 524288 and repeats >= 3 and case != "composite"
    roles = {}
    for op, ident, size, extra in events:
        require(all(type(x) is int and x >= 0 for x in (op, ident, size, extra)), key)
        if op in ROLES:
            require(roles.setdefault(ident, ROLES[op]) == ROLES[op], (key, "retyped allocation"))

    live, totals, requests, resizes = {}, Counter(), Counter(), Counter()
    current = Counter()
    peak = row_peak = scratch_peak = 0
    at_peak, at_row_peak = {}, {}
    returned = None
    candidates, hints, draws = [], [], []
    next_id = 1
    for op, ident, size, extra in events:
        role = roles.get(ident, "other")
        if op in (5, 6, 7, 8):
            require(ident == 0 and returned is None, key)
            if op == 5:
                require(extra == 0 and len(draws) == repeats * len(hints), key)
                candidates.append(size)
            elif op == 6:
                require(size == extra == 0, key)
                results = Counter(roles.get(i) for i in live)
                require(results == Counter(summaries=1, means=k, stds=k), (key, "return set"))
                returned = sum(live.values())
            elif op == 7:
                require(ordered and candidates and 2 <= size <= n and extra == min(n, 2*size), key)
                require(not hints or hints[-1][0] != candidates[-1], key)
                hints.append([candidates[-1], size, extra])
            else:
                require(hints and hints[-1][0] == candidates[-1], key)
                require(size <= extra <= n and extra >= hints[-1][2], key)
                for slot in ("slot_x", "slot_y"):
                    require(current[slot] == r * extra, (key, slot, "rank capacity"))
                draws.append([candidates[-1], size, extra])
            continue
        if op in ROLES:
            require(ident in live and live[ident] == size >= extra, (key, role, "vector size"))
            require((role in OUTPUT) == (returned is not None), (key, role, "scope"))
            continue
        require(op in (1, 2, 3, 4) and size > 0, key)
        if op in (1, 2):
            require(ident == next_id, key)
            next_id += 1
        else:
            require(ident in live and live.pop(ident) == size, (key, role, "wrong old size"))
            current[role] -= size
        if op == 3:
            require(extra > 0, key)
            resizes[role] += 1
            size = extra
        else:
            require(extra == 0, key)
        if op == 4:
            continue
        require(returned is None, (key, "late allocation"))
        live[ident] = size
        totals[role] += size
        requests[role] += 1
        current[role] += size
        total = sum(current.values())
        rows = sum(current[x] for x in ROW)
        scratch_peak = max(scratch_peak, rows - current["shared_y"])
        if total > peak:
            peak, at_peak = total, dict(+current)
        if rows > row_peak:
            row_peak, at_row_peak = rows, {x: current[x] for x in ROW if current[x]}

    require(not live and not (+current) and returned and peak >= row_peak > 0, key)
    require(sorted(candidates) == list(range(k)) and len(draws) == repeats * len(hints), key)
    require((totals["draw_x"] > 0) == (totals["draw_y"] > 0) == (not ordered), key)
    require((totals["order_count_x"] > 0) == ordered, key)
    if ordered:
        stopped = case in ("flat-x", "flat-y", "disjoint", "empty") or (
            case == "narrow" and profile != "Fp64")
        expected = [] if stopped else [i for i in candidates if case != "mask" or i % 3 != 2]
        require([h[0] for h in hints] == expected, (key, "active candidates"))
        shared = bool(expected) and case not in ("needle", "sparse", "cap-needle", "oversample")
        masked = case in ("needle", "sparse", "cap-needle", "oversample", "mix-ds", "mix-sd",
                          "mask", "cap-pair")
        require(totals["shared_y"] == 4*n*shared, (key, "shared target"))
        require(bool(totals["masked_y"]) == masked, (key, "masked target"))
        require(scratch_peak <= (16 + 2*r)*n and row_peak <= (20 + 2*r)*n, (key, "row budget"))
        if stopped:
            require(row_peak == 4*n, (key, "constant or absent pairs"))
        if case == "cap-needle":
            require(hints == [[0, 2, 4]] and row_peak == 12*n + 8 + 2*r*max(d[2] for d in draws), key)
        if case == "oversample":
            require(hints == [[0, 2, 4]] and draws[0][1] > 4, key)
            require(resizes["slot_x"] == resizes["slot_y"] > 0, (key, "missing rank growth"))
        if case == "cap-pair":
            require("shared_y" in at_row_peak and "masked_y" in at_row_peak, (key, "no overlap"))
    elif case in ("empty", "above"):
        require(row_peak == 4*t*n, (key, "empty filtered vectors"))
    if case in ("cap-full", "above-full"):
        expected = (16 if ordered else 2*t + 8) + 2*r
        require(row_peak == expected*n, (key, "full vectors", row_peak, expected*n))
    return dict(peak=peak, returned=returned, requested=sum(totals.values()), requests=sum(requests.values()),
                reallocs=sum(resizes.values()), row_peak=row_peak, scratch_peak=scratch_peak,
                row_requested=sum(totals[x] for x in ROW), row_requests=sum(requests[x] for x in ROW),
                at_peak=at_peak, at_row_peak=at_row_peak, role_requested=dict(totals),
                role_requests=dict(requests), role_resizes=dict(resizes), candidate_order=candidates,
                hints=hints, draws=draws)



def checked_case(events, values, arm, profile, case):
    _, k, _ = CASES[case]
    key = arm, profile, case
    require(len(values) == k * (4 if case == "composite" else 2), key)
    width, exp = (32, 0x7f800000) if profile == "Fp32" else (64, 0x7ff0000000000000)
    require(all(type(x) is int and 0 <= x < (1 << width) and (x & exp) != exp for x in values), key)
    if case in ("disjoint", "flat-x", "flat-y", "empty", "above") or (
            case == "narrow" and profile != "Fp64"):
        require(not any(values), (key, "expected positive zero"))
    if case == "mask":
        require(all(values[i:i+2] == [0, 0] for i in range(4, len(values), 6)), key)
    if case in ("dense", "cap-full", "above-full", "oversample"):
        require(any(values), (key, "inactive result"))
    return dict(events=events, values=values, stats=census(events, arm, profile, case))


def manifest(work):
    info = json.loads((work / "build82.json").read_bytes())
    require(PINS[info["arm"]] == (info["commit"], info["tree"]), "wrong revision")
    require((info["probe"], info["runner"]) == (PROBE, RUNNER), "runner or probe changed")
    return info


def trace_file(work, profile):
    return work / f"trace82-{profile}.json"


def run(work, profiles):
    info = manifest(work)
    arm = info["arm"]
    binary = (work / info["binary"]).resolve()
    require(binary.is_relative_to(work / "target") and digest(binary.read_bytes()) == info["executable"],
            "executable changed")
    require(all(not trace_file(work, p).exists() for p in profiles), "requested trace already exists")
    traces = {p: {} for p in profiles}
    arg = "all" if profiles == PROFILES else profiles[0]
    raw = sp.check_output([str(binary), arg], cwd=work, env=environment(work))
    for line in raw.splitlines():
        p, case, n, k, repeats, words, data = line.decode("ascii").split("\t")
        key = arm, p, case
        require(p in traces and case in CASES and case not in traces[p], "unexpected case")
        require(CASES[case] == tuple(map(int, (n, k, repeats))), key)
        events = anonymize(json.loads(data), key)
        traces[p][case] = checked_case(events, json.loads(words), *key)
    require(all(set(cases) == set(CASES) for cases in traces.values()), "missing case")
    for p, cases in traces.items():
        report = dict(arm=arm, profile=p, build=digest(encode(info)), cases=cases)
        path = trace_file(work, p)
        save(path, report)
        print(arm, p, len(cases), sum(len(c["values"]) for c in cases.values()), digest(path.read_bytes()))


def replay(work, info, p):
    raw = trace_file(work, p).read_bytes()
    report = json.loads(raw)
    require((report["arm"], report["profile"], report["build"]) ==
            (info["arm"], p, digest(encode(info))), "inconsistent trace")
    cases = report["cases"]
    require(set(cases) == set(CASES), "incomplete trace")
    for case, cell in cases.items():
        require(cell == checked_case(cell["events"], cell["values"], info["arm"], p, case),
                (info["arm"], p, case, "replay mismatch"))
    return cases, digest(raw)


def compare(a, c, profiles, output):
    first, last = manifest(a), manifest(c)
    require((first["arm"], last["arm"]) == ("A", "C"), "expected A then C")
    for name in ("versions", "command", "lock"):
        require(first[name] == last[name], ("mismatched build", name))
    summary = dict(A=first, C=last, traces={}, cells={})
    bits = {}
    for p in profiles:
        aa, a_hash = replay(a, first, p)
        cc, c_hash = replay(c, last, p)
        summary["traces"][p] = dict(A=a_hash, C=c_hash)
        cells = summary["cells"][p] = {}
        for case in CASES:
            require(aa[case]["values"] == cc[case]["values"], (p, case, "summary bits differ"))
            bits[p + "/" + case] = aa[case]["values"]
            cells[case] = dict(A=aa[case]["stats"], C=cc[case]["stats"], shape=CASES[case])
    summary.update(matched_calls=len(bits), matched_words=sum(map(len, bits.values())),
                   result_sha256=digest(encode(bits)))
    if output:
        save(output, summary)
    fields = ("peak", "returned", "requests", "requested", "reallocs", "row_peak", "row_requested",
              "scratch_peak")
    print("profile", "case", *(x + "_" + arm for x in fields for arm in ("A", "C")), sep="\t")
    for p in profiles:
        for case, cell in summary["cells"][p].items():
            print(p, case, *(cell[arm][x] for x in fields for arm in ("A", "C")), sep="\t")
    print("matched_calls", len(bits), "matched_words", summary["matched_words"],
          "result_sha256", summary["result_sha256"], file=sys.stderr)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    b = modes.add_parser("build")
    b.add_argument("arm", choices=PINS)
    b.add_argument("repo", type=Path)
    b.add_argument("work", type=Path)
    r = modes.add_parser("run")
    r.add_argument("work", type=Path)
    c = modes.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("c", type=Path)
    c.add_argument("--output", type=Path)
    for sub in (r, c):
        sub.add_argument("--profile", choices=(*PROFILES, "all"), default="all")
    args = parser.parse_args()
    if args.mode == "build":
        build(args.arm, args.repo.resolve(), args.work.resolve())
        return
    profiles = PROFILES if args.profile == "all" else (args.profile,)
    if args.mode == "run":
        run(args.work.resolve(), profiles)
    else:
        compare(args.a.resolve(), args.c.resolve(), profiles, args.output)


if __name__ == "__main__":
    main()
