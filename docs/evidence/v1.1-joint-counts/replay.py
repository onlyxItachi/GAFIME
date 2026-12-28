"""Replay recorded fixed-width MI timings. No archived code runs."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from difflib import unified_diff
from functools import lru_cache
from hashlib import sha1, sha256
import json
import lzma
from pathlib import Path
from statistics import median
import struct

ARCHIVE = "494928870e9c094234895e14aed5ff22a3e50a2335642373aab382f0a39d921d"
MANIFEST = "b21562c98bb3fa6680d52b1d9afa13bbae7ddaa10d6133ab494de42bba95e4cc"
SOURCE = "643df649080eee62635798d4a78779ce35b0520c"
TREE = "345d2fa4f4c4688616d6884bc308f4b400e2cc16"
INPUTS = {
    "precision": "crates/gafime-cpu/src/kernels/precision.rs",
    "stripes": "crates/gafime-cpu/src/kernels/precision/fixed_mi_stripes.rs",
    "simd": "crates/gafime-cpu/src/simd/histogram.rs",
    "combos": "crates/gafime-orchestrator/src/plan/combos.rs",
}
STEPS = ("build", "check", "1", "2", "3", "4")
OMITTED = {"run.sh", "joint-lab-a.plan", "probe", "probe.s"}
ORDERS = ("012", "120", "201", "210", "102", "021")
HEADER = (
    "process,ordinal,path,profile,rows,bins,pattern,density_ok,pairs,occupied,"
    "peak_cell,scratch_capacity,answer,trial,calls,order,A_ns,B_ns,C_ns"
)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(text):
    return sha256(text.encode()).hexdigest()


def load():
    raw = Path(__file__).with_name("raw.json.xz").read_bytes()
    check(sha256(raw).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(raw))


def generate(files):
    """Use inclusive historical lines, independently of the captured extractor."""

    def lines(tag, first, last):
        content = files[f"main_{tag}.rs"].splitlines(keepends=True)
        return "".join(content[first - 1 : last])

    def precision(first, last):
        return lines("precision", first, last)

    total = precision(1485, 1490)
    check(total == precision(1561, 1566), "joint total loops")
    common = (
        "#![allow(dead_code)]\n"
        + lines("combos", 11, 12)
        + precision(57, 67)
        + precision(979, 982).removeprefix("pub(super) ")
        + precision(1159, 1273)
        + precision(1408, 1611)
        + precision(1677, 1687)
        + "fn original_total(joint:&[u32], rows:&[u32], cols:&[u32])->u32 {\n"
        + total
        + '    total\n}\n\nmod base;\nmod joint;\ninclude!("study.rs");\n'
    )
    stripes = lines("stripes", 1, 4) + "\n" + lines("stripes", 7, 249)
    stripes = stripes.replace("crate::simd::", "super::simd::").replace(
        "pub(super) fn ", "pub(crate) fn "
    )
    base = (
        "use super::{FixedMiScratch, fixed_pair_ranges_f32, fixed_pair_ranges_f64, fixed_bin_f64,\n"
        "    resize_fixed_histograms, clear_fixed_histograms, wide_counts};\n"
        "#[allow(unused_variables)]\nmod simd {\n"
        + lines("simd", 1, 333)
        + "}\npub(super) mod fixed_mi_stripes {\n"
        + stripes
        + "}\n"
    )
    for ty, first, last in (("f32", 1014, 1058), ("f64", 1121, 1158)):
        # Pass the previously looked-up bounds directly and expose the leaf.
        base += "pub(super) " + precision(first, first + 5)
        base += f"    ranges: Option<[({ty},{ty});2]>,\n) -> bool {{\n"
        base += precision(first + 9, last).replace("crate::simd::", "simd::")

    before = base.splitlines(keepends=True)
    xy = ["hist_x[x_bin] += 1;", "hist_y[y_bin] += 1;"]
    removed = {243, 244, 319, 320, 507, 508, 663, 664}
    check(
        [before[i - 1].strip() for i in sorted(removed)]
        == xy * 2 + ["hist_x[i] += 1;", "hist_y[j] += 1;"] + xy,
        "marginal increments",
    )
    after = [line for i, line in enumerate(before, 1) if i not in removed]
    return {
        "generated.rs": common,
        "base.rs": base,
        "joint.rs": "".join(after),
        "counts.diff": "".join(unified_diff(before, after, "base.rs", "joint.rs")),
    }


def verify(data, against=None, source=None, logs=None):
    files = data["files"].copy()
    check(sha(files["required"]) == MANIFEST, "build manifest")
    pins = {
        name: h for h, name in (s.split("  ") for s in files["required"].splitlines())
    }
    names = set(pins) - OMITTED
    names.add("required")
    identity = [SOURCE, TREE]
    for tag, path in INPUTS.items():
        raw = files[f"main_{tag}.rs"].encode()
        blob = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False)
        identity.append(f"100644 blob {blob.hexdigest()}\t{path}")
        if source:
            check((source / path).read_bytes() == raw, "source " + path)
    check(files["source"].splitlines() == identity, "source identity")
    generated = generate(files)
    check(not files.keys() & generated.keys(), "duplicate generated files")
    files.update(generated)
    for name, digest in pins.items():
        if name not in OMITTED:
            check(sha(files[name]) == digest, name)
        if against:
            check(
                sha256((against / name).read_bytes()).hexdigest() == digest,
                "original " + name,
            )

    previous = None
    for step, guard in zip(STEPS, data["guards"], strict=True):
        start, finish = (datetime.fromisoformat(guard[k]) for k in ("start", "finish"))
        check(
            guard["step"] == step
            and guard["rc"] == 0
            and guard["reason"] is None
            and start.tzinfo == finish.tzinfo == timezone.utc
            and (previous is None or previous <= start)
            and 0 < guard["elapsed"] <= 80
            and abs(guard["elapsed"] - (finish - start).total_seconds()) <= 1.001,
            "guard stamp",
        )
        previous = finish
        if logs:
            raw = (logs / f"joint-lab-a-{step}.log").read_bytes()
            check(sha256(raw).hexdigest() == guard["sha256"], "guard log")
        if step == "build":
            expected = [MANIFEST + "  required", *files["counts.diff"].splitlines()]
        else:
            path = f"process{step}.csv"
            names.update((path, path + ".sha256"))
            receipt = sha(files[path]) + "  " + path
            expected = files[path].splitlines() if step == "check" else []
            expected.append(receipt)
            check(files[path + ".sha256"] == receipt + "\n", "CSV digest")
        check(guard["output"] == expected, "guard output")
    check(set(files) == names, "file inventory")
    if against:
        for name in names:
            check(
                (against / name).read_bytes() == files[name].encode(), "capture " + name
            )
    return files


def grid():
    jobs = []
    focus = (("counts", "integer"), ("labels", "mixed"), ("known", "mixed"))
    for b in (2, 8, 16, 24, 32, 48, 64, 96):
        for pattern in ("broad", "yhot", "bothhot"):
            jobs.extend((*route, 131077, b, pattern) for route in focus)
    for n in (127, 1025, 8193, 32771, 73727, 73728, 1048583):
        for pattern in ("broad", "bothhot"):
            jobs.extend((*route, n, 96, pattern) for route in focus)
    shapes = (
        (512, 8),
        (2049, 16),
        (16383, 32),
        (16384, 32),
        (16385, 32),
        (32771, 64),
        (73728, 96),
        (131077, 96),
        (1048583, 96),
    )
    for profile in ("fp32", "mixed", "fp64"):
        for n, b in shapes:
            for pattern in ("broad", "bothhot"):
                jobs.extend(
                    (path, profile, n, b, pattern) for path in ("known", "scan")
                )
            if n in (16384, 16385, 131077):
                jobs.extend(("scan", profile, n, b, p) for p in ("holes", "thin"))
        for pattern in ("xhot", "yhot", "binary", "diagonal"):
            jobs.append(("known", profile, 131077, 96, pattern))
    return list(dict.fromkeys(jobs))


@lru_cache(maxsize=64)
def retained(n, pattern):
    if pattern not in ("holes", "thin"):
        return n
    return 2 + sum(
        (pattern == "holes" or i % 128 == 0) and i % 17 != 3 and i % 1021 not in (7, 13)
        for i in range(2, n)
    )


def controls(key, fields, populations, answers):
    path, profile, n, b, pattern = key
    pairs, occupied, peak, capacity = map(int, fields[:4])
    check(pairs == retained(n, pattern), "retained pairs")
    check(
        0 < occupied <= b * b
        and 0 < peak <= pairs
        and peak + occupied - 1 <= pairs <= peak * occupied,
        "occupancy",
    )
    # Recorded Vec capacities on this compiler. Two u32 lanes reserve at least four.
    scratch = 4 * (2 * max(4, b) + b * b)
    if path == "scan" and n <= 16384:
        scratch += 2 * n * (8 if profile == "fp64" else 4)
    check(capacity == scratch, "scratch capacity")
    counts = pairs, occupied, peak
    fixture = profile == "fp64", n, b, pattern
    check(populations.setdefault(fixture, counts) == counts, "paired population")
    word = fields[4]
    bits = int(word, 16)
    check(len(word) == 16 and word == f"{bits:016x}" and bits >= 0, "answer word")
    if path == "counts":
        check(bits == pairs, "integer total")
    else:
        fp32 = profile == "fp32"
        check(not fp32 or bits < 2**32, "fp32 width")
        (value,) = struct.unpack(
            ">f" if fp32 else ">d", bytes.fromhex(word[8:] if fp32 else word)
        )
        check(0 <= value <= 1 and (pattern != "thin" or bits == 0), "normalized score")
        check(
            answers.setdefault((profile, n, b, pattern), word) == word, "score parity"
        )
    return pairs, occupied, peak, capacity, word


def trials(files, guards):
    jobs = grid()
    routes = 10 * (17 * 13 * 5 + 15 * 10 * 3)
    check(
        len(jobs) == 245
        and files["processcheck.csv"]
        == (
            f"verified,routes={routes},tables=3,arms=3,wide_groups=7|8191,overflow_total=u32max\n"
            f"grid,{len(jobs)},6,3\n"
        ),
        "native preflight",
    )
    populations, answers, info = {}, {}, {}
    samples = defaultdict(list)
    for p, guard in zip(range(1, 5), guards[2:], strict=True):
        offset = 0 if p < 3 else len(jobs) // 2
        schedule = jobs[offset:] + jobs[:offset]
        if p % 2 == 0:
            schedule.reverse()
        lines = files[f"process{p}.csv"].splitlines()
        check(len(lines) == 1 + 6 * len(jobs) and lines[0] == HEADER, "CSV shape")
        elapsed = 0
        for i, line in enumerate(lines[1:]):
            ordinal, trial = divmod(i, 6)
            key = schedule[ordinal]
            path, profile, n, b, pattern = key
            calls = max(1, min(256, 131072 // (n + b * b)))
            fields = line.split(",")
            check(
                len(fields) == 19
                and fields[:8]
                == [
                    str(p),
                    str(ordinal),
                    path,
                    profile,
                    str(n),
                    str(b),
                    pattern,
                    str(n >= 8 * b * b).lower(),
                ],
                "case order or density",
            )
            order = ORDERS[(p + ordinal + trial) % 6]
            check(fields[13:16] == [str(trial), str(calls), order], "trial schedule")
            facts = controls(key, fields[8:13], populations, answers)
            check(info.setdefault(key, facts) == facts, "replicate")
            ns = tuple(map(int, fields[16:]))
            check(min(ns) > 0, "nonpositive clock")
            elapsed += sum(ns)
            samples[key, p].append(tuple(t / calls for t in ns))
        check(elapsed <= (guard["elapsed"] + 0.001) * 1e9, "guard clock")
    return [
        summarize(key, info[key], [samples[key, p] for p in range(1, 5)])
        for key in jobs
    ]


def summarize(key, facts, processes):
    path, profile, n, b, pattern = key
    pairs, occupied, peak, capacity, word = facts
    medians = [tuple(map(median, zip(*rows))) for rows in processes]
    ratios = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        values = [median(t[i] / t[j] for t in rows) for rows in processes]
        ratios["ABC"[i] + "/" + "ABC"[j]] = dict(
            by_process=values,
            median=median(values),
            wins=sum(v > 1 for v in values),
            trial_wins=sum(t[i] > t[j] for rows in processes for t in rows),
        )
    return dict(
        path=path,
        profile=profile,
        rows=n,
        bins=b,
        pattern=pattern,
        pairs=pairs,
        occupied=occupied,
        peak_cell=peak,
        scratch_bytes=capacity,
        answer=word,
        meets_bound=pairs >= max(512, 8 * b * b),
        median_us=[median(values) / 1000 for values in zip(*medians)],
        ratios=ratios,
    )


def overview(cells):
    groups = defaultdict(list)
    for cell in cells:
        group = cell["path"]
        if group in ("known", "scan"):
            group = "fp64" if cell["profile"] == "fp64" else "fp32+mixed"
        groups[group, cell["meets_bound"]].append(cell["ratios"])
    summary = []
    for (group, meets), rows in sorted(groups.items()):
        comparisons = {}
        for pair in ("A/B", "A/C", "B/C"):
            ratios = [r[pair]["median"] for r in rows]
            comparisons[pair] = dict(
                median=median(ratios),
                minimum=min(ratios),
                favor_denominator_all_four=sum(r[pair]["wins"] == 4 for r in rows),
                below_one=sum(r < 1 for r in ratios),
                trial_wins=sum(r[pair]["trial_wins"] for r in rows),
            )
        summary.append(
            dict(
                group=group, meets_bound=meets, cases=len(rows), comparisons=comparisons
            )
        )
    return summary


def replay(data, against=None, source=None, logs=None, extract=None, cells=False):
    files = verify(data, against, source, logs)
    rows = trials(files, data["guards"])
    report = dict(
        source=SOURCE,
        tree=TREE,
        cases=len(rows),
        triples=24 * len(rows),
        intervals=72 * len(rows),
        summary=overview(rows),
    )
    if cells:
        report["cells"] = rows
    if extract:
        extract.mkdir()
        for name, text in files.items():
            with (extract / name).open("xb") as stream:
                stream.write(text.encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="check four historical source files"
    )
    parser.add_argument(
        "--against", type=Path, help="check complete original build and measurements"
    )
    parser.add_argument("--logs", type=Path, help="compare original guard log digests")
    parser.add_argument(
        "--extract", type=Path, help="restore text files to a new directory"
    )
    parser.add_argument(
        "--cells", action="store_true", help="include per-case statistics"
    )
    print(
        json.dumps(
            replay(load(), **vars(parser.parse_args())), indent=2, allow_nan=False
        )
    )
