"""Check a recorded compact midrank experiment offline, without running Rust."""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
import lzma
from math import sqrt
from pathlib import Path
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
ARCHIVE = "b02e765af11459378fea1dacbe4abac217ec10855f2df93a026eb3da095d0903"
SOURCES = {
    # Source, tree and SHA-256 of the original build manifest ("required").
    "D1": (
        "b6cbe06598c8c51c79945ab65699a7bff8030f80",
        "e24e819b678a6630a6bb6f964ee062a2b6ed2351",
        "1703fcf98abddf29af001fd7b26b0fe376ccdaf3b9a2b6cd293fe67089113cf5",
    ),
    "D3": (
        "5884a7b621b497990ef4325939469c7072ec5a5f",
        "3e0521d32a93367bef954282c8a08dd2e9e5b517",
        "2b03996d0e3026ebfb9b17c82d90c3e3d3dbc77f5bad9f1903faedd3fbf79d7e",
    ),
}
ARMS = "Typed Heap Scratch Tile1024 Auto4 Auto8 Avx2 Avx512".split()
ORDER = [0, 1, 7, 2, 6, 3, 5, 4]
PROCESSES = range(1, 9)
HEADER = (
    "process,position,case,n,pattern,mode,isa,round,slot,arm,window,cycles,"
    "calls,ns,ns_per_call,first_xx,first_yy,first_xy,first_r,digest"
)
CONTROL = "verified=376 arms=8 isa=Avx512 moments=n,xx,yy,xy,score\n"
CASES = [
    (31, "pairs", "Hot"),
    (257, "shuffle", "Hot"),
    (1023, "opposed", "Hot"),
    (1024, "opposed", "Hot"),
    (1025, "opposed", "Hot"),
    (4097, "shuffle", "Hot"),
    (16387, "skew", "Hot"),
    (65537, "shuffle", "Hot"),
    (131072, "unique", "Hot"),
    (186407, "shuffle", "Hot"),
    (186408, "shuffle", "Hot"),
    (262147, "opposed", "Hot"),
    (300078, "unique", "Hot"),
    (300079, "pairs", "Hot"),
    (300079, "skew", "Hot"),
    (300079, "constant_x", "Hot"),
    (65537, "shuffle", "Targets"),
    (186408, "shuffle", "Targets"),
    (300079, "shuffle", "Targets"),
    (186408, "shuffle", "Pairs"),
]
MASK = (1 << 64) - 1


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(text):
    return sha256(text.encode()).hexdigest()


def load():
    raw = (HERE / "raw.json.xz").read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE, "archive SHA-256")
    return json.loads(lzma.decompress(raw))


def study(files):
    marker = "mod covariance_f64 {\n"
    require(files["scan.rs"].count(marker) == 1, "source overlay")
    return files["scan.rs"].replace(marker, marker + files["simd/covariance_f64.rs"])


def inputs(run, version, against=None, source=None):
    commit, tree, manifest = SOURCES[version]
    files = run["files"]
    require(files["source"] == f"{commit}\n{tree}\n", "source identity")
    require(digest(files["required"]) == manifest, "manifest SHA-256")
    entries = {
        name: sha for sha, name in map(str.split, files["required"].splitlines())
    }
    names = set(entries) - {"study.rs", "scan", "scan.s"}
    names.update(("required", "controls.txt"))
    if version == "D3":
        names.add("controls.txt.sha256")
        for p in PROCESSES:
            names.update((f"process{p}.csv", f"process{p}.csv.sha256"))
    require(set(files) == names, "file inventory")
    for name, sha in entries.items():
        if name not in ("scan", "scan.s"):
            value = study(files) if name == "study.rs" else files[name]
            require(digest(value) == sha, name)
        if source and name.startswith("simd/"):
            original = source / "crates/gafime-cpu/src" / name
            require(sha256(original.read_bytes()).hexdigest() == sha, name)
        if against:
            require(sha256((against / name).read_bytes()).hexdigest() == sha, name)
    if against:
        for name, value in files.items():
            require((against / name).read_bytes() == value.encode(), name)
    return dict(source=commit, tree=tree, manifest=manifest, files=entries)


def assembly(blocks, against=None):
    listing = (against / "scan.s").read_text().splitlines(True) if against else None
    for arm, name, narrow, wide in [
        ("Auto4", "compact_medium", "%xmm", "%ymm"),
        ("Auto8", "compact_wide", "%ymm", "%zmm"),
    ]:
        block = blocks[arm]
        lo, hi = block["loop_lines"]
        first, last = block["function_lines"]
        lines = block["loop"].splitlines()
        require(
            block["symbol"].endswith(name)
            and first < lo < hi < last
            and len(lines) == hi - lo + 1
            and lines[-1].split() == ["jne", lines[0].rstrip(":")],
            "assembly boundaries",
        )
        for op, count in (("vcvtdq2pd", 2), ("vmulpd", 6), ("vaddpd", 6)):
            selected = [s for s in lines if s.split()[0] == op]
            require(len(selected) == count and all(wide in s for s in selected), op)
            if op == "vcvtdq2pd":
                require(all(narrow in s for s in selected), "signed widening")
        if listing:
            require("".join(listing[lo - 1 : hi]) == block["loop"], "assembly excerpt")
            fn = "".join(listing[first - 1 : last])
            require(digest(fn) == block["function_sha256"], "function SHA-256")


def receipts(run, version):
    files, jobs = run["files"], run["receipts"]
    success = version == "D3"
    modes = ["build", "check"]
    if success:
        modes += [str(p) for p in PROCESSES] + ["report"]
    require(set(modes) == set(jobs), "guard inventory")
    limits = {}
    previous = None
    for mode in modes:
        job = jobs[mode]
        guard = job["guard"]
        failure = not success and mode == "check"
        start, end = [datetime.fromisoformat(guard[k]) for k in ("start", "finish")]
        require(
            job["name"] == f"scan-limb-a{3 if success else 2}-{mode}"
            and guard["rc"] == (101 if failure else 0)
            and guard["reason"] is None
            and 0 < guard["elapsed"] < guard["seconds"] == 103
            and start <= end
            and (not previous or previous <= start),
            "guard or order",
        )
        previous = end
        if mode == "build":
            require(job["output"] == SOURCES[version][2] + "  required\n", "build")
        elif failure:
            msg = job["output"]
            require(
                not files["controls.txt"]
                and "Auto4 rows 0..1 of 2" in msg
                and f"left: {[0, word(0.25), 0, 0]}" in msg
                and f"right: {[word(0.25)] * 3 + [word(1.0)]}" in msg,
                "D1 failed prefix",
            )
        elif mode != "report":
            a, b, output = job["output"].split("\n", 2)
            t, u = map(datetime.fromisoformat, (a, b))
            # The guard logs whole seconds and the inner clock prints nanoseconds.
            require(start <= t < u and u.replace(microsecond=0) <= end, "UTC interval")
            name = "controls.txt" if mode == "check" else f"process{mode}.csv"
            proof = f"{digest(files[name])}  {name}\n"
            require(proof == files[name + ".sha256"], name + " SHA-256")
            if mode == "check":
                require(
                    files[name] == CONTROL and output == CONTROL + proof, "D3 controls"
                )
            else:
                require(output == proof, "process log")
                limits[int(mode)] = round((u - t).total_seconds() * 1e9) + 1000
    return limits


def check_logs(archive, logs, budget):
    jobs = {
        job["name"]: job
        for version in SOURCES
        for job in archive[version]["receipts"].values()
    }
    for name, job in jobs.items():
        log = (logs / (name + ".log")).read_bytes()
        require(sha256(log).hexdigest() == job["log_sha256"], "original log")
    remaining = {(name, event) for name in jobs for event in ("start", "finish")}
    with budget.open("rb") as stream:
        for line in stream:
            if b"scan-limb-a" not in line:
                continue
            raw = json.loads(line)
            name, event = raw["name"], raw["event"]
            if name not in jobs:
                continue
            guard = jobs[name]["guard"]
            require(
                (name, event) in remaining
                and raw["ts"] == guard[event]
                and sha256(line).hexdigest() == guard[event + "_line_sha256"],
                "original guard record",
            )
            fields = (
                {"peak": "disk_gib", "mem": "ram_gib"}
                if event == "start"
                else {k: k for k in ("reason", "elapsed", "rc")}
            )
            require(
                all(raw[k] == guard[v] for k, v in fields.items()), "guard projection"
            )
            remaining.remove((name, event))
    require(not remaining, "missing guard records")


def word(value):
    return int.from_bytes(struct.pack(">d", value), "big")


def moments(xx, yy, xy):
    require(
        0 <= xx <= 2**53 and 0 <= yy <= 2**53 and xy * xy <= xx * yy, "integer mass"
    )
    x, y, cross = xx / 4, yy / 4, xy / 4
    r = cross / sqrt(x * y) if x and y else 0.0
    return (word(x), word(y), word(cross), word(max(-1.0, min(1.0, r))))


def rotate(x, k):
    return ((x << k) | (x >> (64 - k))) & MASK


def checksum(pairs, cycles):
    state = 0
    for _ in range(cycles):
        for xx, yy, xy, score in pairs:
            state = (
                ((rotate(state, 7) + xx) & MASK)
                ^ rotate(yy, 19)
                ^ rotate(xy, 37)
                ^ rotate(score, 53)
            )
    return state


def shape(n, mode):
    size = {"Hot": 0, "Targets": 8, "Pairs": 12}[mode] * n
    window = ((32 << 20) + size - 1) // size if size else 1
    cycles = ((1 << 20) + n * window - 1) // (n * window)
    return window, cycles, cycles * window


def check_reference(case, bits):
    n, pattern, mode = CASES[case]
    window, cycles, _ = shape(n, mode)

    # Exact doubled centered norm, subtracting one lost norm per tie block.
    def square(n):
        return n * (n * n - 1) // 3

    xx = yy = square(n)
    if pattern == "constant_x":
        xx = 0
    if pattern == "skew":
        high = (n + 31) // 32
        xx, yy = n * (n - 1), n * high * (n - high)
    if pattern in ("shuffle", "pairs", "opposed"):
        k = 7 if pattern == "shuffle" else 2
        yy -= (n // k) * square(k) + square(n % k)
    xy = struct.unpack(">d", bytes.fromhex(bits[2]))[0] * 4
    require(xy.is_integer() and abs(xy) <= 2**53, "cross moment")
    if pattern not in ("shuffle", "skew"):
        require(
            xy == (0 if not xx else -yy if pattern == "opposed" else yy),
            "known covariance",
        )
    first = moments(xx, yy, int(xy))
    require(tuple(f"{v:016x}" for v in first) == bits[:4], "moment or score bits")
    if window == 1:
        require(f"{checksum([first], cycles):016x}" == bits[4], "hot checksum")


def trials(files, limits):
    times = defaultdict(list)
    refs = {}
    for p in PROCESSES:
        header, *rows = files[f"process{p}.csv"].splitlines()
        require(header == HEADER and len(rows) == 64 * len(CASES), "CSV shape")
        elapsed = 0
        for index, line in enumerate(rows):
            pos, j = divmod(index, 64)
            rnd, slot = divmod(j, 8)
            case = ((pos if p <= 4 else 19 - pos) + 5 * ((p - 1) % 4)) % 20
            arm = ARMS[(ORDER[slot] + rnd + p - 1 + case) % 8]
            n, pattern, mode = CASES[case]
            window, cycles, calls = shape(n, mode)
            fields = line.split(",")
            prefix = (
                p,
                pos,
                case,
                n,
                pattern,
                mode,
                "Avx512",
                rnd,
                slot,
                arm,
                window,
                cycles,
                calls,
            )
            require(
                len(fields) == 20 and fields[:13] == list(map(str, prefix)),
                "schedule or workload",
            )
            ns = int(fields[13])
            require(
                ns > 0 and fields[14] == f"{ns / calls:.6f}", "clock or ns per call"
            )
            bits = tuple(fields[15:])
            require(
                bits == refs.setdefault(case, bits)
                and all(len(x) == 16 and f"{int(x, 16):016x}" == x for x in bits),
                "inconsistent moments or checksum",
            )
            times[case, arm, p].append(ns / calls)
            elapsed += ns
        require(elapsed <= limits[p], "process envelope")
    for case, bits in refs.items():
        check_reference(case, bits)
    return times, refs


def axis(n, pattern, is_x, index):
    """Regenerate doubled centered ranks from tie sizes and xorshift64 swaps."""
    if pattern == "skew":
        high = 1 if is_x else (n + 31) // 32
        values = [-high] * (n - high) + [n - high] * high
    elif is_x and pattern == "constant_x":
        values = [0] * n
    elif not is_x and pattern in ("pairs", "opposed", "shuffle"):
        width = 7 if pattern == "shuffle" else 2
        values = []
        for start in range(0, n, width):
            stop = min(start + width, n)
            values.extend([start + stop - n] * (stop - start))
        if pattern == "opposed":
            values.reverse()
    else:
        values = list(range(1 - n, n, 2))
    if pattern in ("shuffle", "skew"):
        state = (201 if is_x else 997) + 19993 * index
        for i in range(n - 1, 0, -1):
            state ^= (state << 13) & MASK
            state ^= state >> 7
            state ^= (state << 17) & MASK
            j = state % (i + 1)
            values[i], values[j] = values[j], values[i]
    return values


def regenerate(case, bits):
    n, pattern, mode = CASES[case]
    window, cycles, _ = shape(n, mode)
    expected = []
    for i in range(window):
        if i == 0 or mode == "Pairs":
            x = axis(n, pattern, True, i)
            xx = sum(a * a for a in x)
        y = axis(n, pattern, False, i)
        yy = sum(b * b for b in y)
        xy = sum(a * b for a, b in zip(x, y, strict=True))
        expected.append(moments(xx, yy, xy))
    words = (*expected[0], checksum(expected, cycles))
    require(tuple(f"{w:016x}" for w in words) == bits, f"fixture {case}")


def summarize(times):
    report = [
        "Rows pattern mode | median of process medians in ns per call",
        " " * 24 + " ".join(f"{a:>11}" for a in ARMS),
    ]
    results = []
    for case, (n, pattern, mode) in enumerate(CASES):
        med = {a: [median(times[case, a, p]) for p in PROCESSES] for a in ARMS}
        label = f"{n} {pattern} {mode}"
        summary = {a: median(med[a]) for a in ARMS}
        report.append(f"{label:24} " + " ".join(f"{summary[a]:11.2f}" for a in ARMS))
        compare = {}
        for arm in ARMS[2:]:
            cols = []
            for base in ("Heap", "Typed"):
                ratios = [u / v for u, v in zip(med[base], med[arm], strict=True)]
                key = f"{base}/{arm}"
                wins = sum(x > 1 for x in ratios)
                compare[key] = dict(median=median(ratios), wins=wins, ratios=ratios)
                cols.append(f"{key} {median(ratios):.3f} ({wins}/8)")
            report.append(f"  {arm:9} " + " ".join(cols))
        results.append(
            dict(
                case=case,
                n=n,
                pattern=pattern,
                mode=mode,
                median_ns=summary,
                process_ns=med,
                paired=compare,
            )
        )
    return results, "\n".join(report) + "\n"


def replay(
    archive, against=None, failed_against=None, source=None, regenerate_cases=()
):
    d1, d3 = archive["D1"], archive["D3"]
    failed = inputs(d1, "D1", failed_against)
    measured = inputs(d3, "D3", against, source)
    require(d1["files"]["scan.rs"] == d3["files"]["scan.rs"], "harness drift")
    assembly(archive["assembly"], against)
    receipts(d1, "D1")
    times, refs = trials(d3["files"], receipts(d3, "D3"))
    for case in regenerate_cases:
        regenerate(case, refs[case])
    cases, report = summarize(times)
    require(report == d3["receipts"]["report"]["output"], "original timing report")
    return dict(
        D1_failed=failed,
        D3=measured,
        controls=CONTROL.strip(),
        regenerated=list(regenerate_cases),
        spans=sum(map(len, times.values())),
        assembly=archive["assembly"],
        cases=cases,
    )


def extract(archive, dest):
    dest.mkdir()
    for version in SOURCES:
        run = archive[version]
        root = dest / version
        for name, value in {**run["files"], "study.rs": study(run["files"])}.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value.encode())
        (root / "receipts.json").write_text(
            json.dumps(run["receipts"], indent=2) + "\n", encoding="utf-8"
        )
    (dest / "assembly.json").write_text(
        json.dumps(archive["assembly"], indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--against", type=Path, help="original D3 run, including binary and listing"
    )
    parser.add_argument(
        "--failed-against", type=Path, help="original D1 control directory"
    )
    parser.add_argument(
        "--source", type=Path, help="D3 checkout with the three recorded SIMD files"
    )
    parser.add_argument(
        "--extract",
        type=Path,
        help="recover text inputs and records in a new directory",
    )
    parser.add_argument(
        "--logs",
        type=Path,
        nargs=2,
        metavar=("DIR", "JSONL"),
        help="compare original logs and their shared budget stream",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--regenerate",
        action="store_true",
        help="regenerate all timed rank fixtures (slower)",
    )
    group.add_argument(
        "--case", type=int, choices=range(len(CASES)), help="regenerate one timed case"
    )
    args = parser.parse_args()
    data = load()
    regen = (
        range(len(CASES))
        if args.regenerate
        else ([] if args.case is None else [args.case])
    )
    result = replay(data, args.against, args.failed_against, args.source, regen)
    if args.logs:
        check_logs(data, *args.logs)
    if args.extract:
        extract(data, args.extract)
    print(json.dumps(result, allow_nan=False, indent=2))
