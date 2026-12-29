"""Verify and summarize the historical Core midrank leaf without running it."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import lzma
from pathlib import Path
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
ARCHIVE = "d1a300f512646f9494708854ba9415823390e3573cab09a37b1e2e6e5a5c9ecb"
MANIFEST = "964964e70a09569686b689272603b9ed42eb21c92688d8e259311668223272df"
SOURCE = "f9c25ab03158b3b3de1d225d85559046f2612afc"
TREE = "fec71583aaf4e53c98ce46d2009e3c6f968b9382"
HEADER = "isa,rows,constant,bits,block,position,arm,calls,ns"
ARMS = ("ordinary", "midrank")
CASES = [
    (n, constant)
    for n in (257, 4096, 65537, 186408, 350115, 1048577, 4194305)
    for constant in ([False, True] if n in (4096, 350115) else [False])
]
EVENTS = ("cycles", "instructions", "branches", "branch-misses")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load():
    raw = (HERE / "raw.json.xz").read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE, "archive SHA-256")
    return json.loads(lzma.decompress(raw))


def verify(archive, against=None, source=None):
    files = archive["files"]
    manifest = files["manifest"]
    require(sha256(manifest.encode()).hexdigest() == MANIFEST, "manifest SHA-256")
    names = set(files) - {"manifest"}
    require(len(names) == 38, "record count")
    for line in manifest.splitlines():
        digest, name = line.split()
        if name not in ("reduce", "reduce.s"):
            require(
                name in names and sha256(files[name].encode()).hexdigest() == digest,
                name,
            )
        if against is not None:
            require(sha256((against / name).read_bytes()).hexdigest() == digest, name)
    if against is not None:
        require(
            (against / "manifest").read_bytes() == manifest.encode(),
            "external manifest",
        )
    lines = files["source"].splitlines()
    require(
        lines[:2] == [SOURCE, TREE] and len(archive["inputs"]) == 4, "source identity"
    )
    for line in lines[2:6]:
        digest, name = line.split()
        require(sha256(archive["inputs"][name].encode()).hexdigest() == digest, name)
        if source is not None:
            require(sha256((source / name).read_bytes()).hexdigest() == digest, name)
    require(archive["guard"]["rc"] == 0, "guard failed")


def timing(line, key, block, position, arm, calls, scores):
    n, constant = key
    fields = line.split(",")
    require(len(fields) == 9, "CSV fields")
    bits = fields[3]
    score = struct.unpack(">d", bytes.fromhex(bits))[0]
    require(
        bits == scores.setdefault(key, bits)
        and -1 <= score <= 1
        and (bits == "0" * 16) == constant,
        "score bits",
    )
    ns = int(fields[-1])
    expected = f"Avx512,{n},{str(constant).lower()},{bits},{block},{position},{arm},{calls},{ns}"
    require(line == expected and ns > 0, "trial order, context or clock")
    return ns


def paired(files, scores):
    cases = defaultdict(list)
    for process in range(1, 4):
        lines = files[f"block{process}.csv"].splitlines()
        require(lines[0] == HEADER and len(lines) == 217, "paired stream")
        rows = iter(lines[1:])
        for key in CASES:
            calls = max(2, 4194304 // key[0])
            for block in range(12):
                first = int(block % 4 in (1, 2))
                a, b = [
                    timing(next(rows), key, block, i, ARMS[first ^ i], calls, scores)
                    for i in (0, 1)
                ]
                old, new = (b, a) if first else (a, b)
                cases[key].append((old, new, old / new, first, process, block))

    result = []
    for key, rows in cases.items():
        n, constant = key
        old, new, ratios, *_ = zip(*rows)
        scale = max(2, 4194304 // n) * 1000
        result.append(
            dict(
                n=n,
                constant=constant,
                bits=scores[key],
                pairs=len(rows),
                ordinary_us=median(old) / scale,
                midrank_us=median(new) / scale,
                paired_ratio=median(ratios),
                ratio_range=[min(ratios), max(ratios)],
                by_first={
                    arm: median(r[2] for r in rows if r[3] == i)
                    for i, arm in enumerate(ARMS)
                },
                by_process=[
                    median(r[2] for r in rows if r[4] == p) for p in range(1, 4)
                ],
                losses_or_ties=[
                    dict(
                        process=p,
                        block=b,
                        ratio=r,
                        ordinary_us=a / scale,
                        midrank_us=h / scale,
                    )
                    for a, h, r, _, p, b in rows
                    if h >= a
                ],
            )
        )
    return result


def counters(files, scores, stdout):
    log = [files["perf-version"].strip()] + [f"217 block{i}.csv" for i in range(1, 4)]
    results = []
    for n in (65537, 350115):
        calls = 134217728 // n
        measures = {a: defaultdict(list) for a in ARMS}
        for i, which in enumerate((0, 1, 1, 0, 1, 0, 0, 1), 1):
            arm = ARMS[which]
            stem = f"ctr-{n}-{i}-{arm}"
            header, line = files[stem + ".csv"].splitlines()
            require(header == HEADER, "counter CSV")
            ns = timing(line, (n, False), 0, 0, arm, calls, scores)
            stat = files[stem + ".stat"].splitlines()
            require(
                len(stat) == 6 and stat[0].startswith("# started on ") and not stat[1],
                "perf header",
            )
            log.append(stat[3])
            m = measures[arm]
            times = set()
            for event, row in zip(EVENTS, stat[2:], strict=True):
                count, _, _, elapsed, *_ = row.split(",")
                require(
                    row == f"{count},,{event}:u,{elapsed},100.00,," and int(count) > 0,
                    "perf event",
                )
                times.add(int(elapsed))
                m[event].append(int(count) / (n * calls))
            require(len(times) == 1 and min(times) >= ns, "counter window")
            m["trial_us"].append(ns / (1000 * calls))
            m["trial_fraction"].append(ns / min(times))
            m["miss_percent"].append(100 * m["branch-misses"][-1] / m["branches"][-1])
        result = {
            arm: {k: median(v) for k, v in m.items()} for arm, m in measures.items()
        }
        for field in ("cycles", "trial_us"):
            a, b = [measures[k][field] for k in ARMS]
            result[f"paired_{field}_ratio"] = median(
                x / y for x, y in zip(a, b, strict=True)
            )
        results.append(dict(n=n, calls=calls, **result))
    log.append(f"{MANIFEST}  manifest")
    require(stdout == "\n".join(log) + "\n", "wrapper output or counter order")
    return results


def replay(archive, against=None, source=None):
    verify(archive, against, source)
    scores = {}
    blocks = paired(archive["files"], scores)
    perf = counters(archive["files"], scores, archive["wrapper_stdout"])
    return dict(
        source=SOURCE,
        tree=TREE,
        manifest=MANIFEST,
        guard=archive["guard"],
        isa="Avx512",
        paired=blocks,
        process_counters_per_timed_row=perf,
    )


def extract(archive, dest):
    dest.mkdir()
    for category in ("inputs", "files"):
        for name, text in archive[category].items():
            path = dest / category / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
    (dest / "wrapper.stdout").write_bytes(archive["wrapper_stdout"].encode())
    (dest / "guard.json").write_bytes(
        json.dumps(archive["guard"], sort_keys=True).encode()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--against", type=Path, help="original records including binary and listing"
    )
    parser.add_argument(
        "--source", type=Path, help="checkout containing the four original source files"
    )
    parser.add_argument(
        "--extract", type=Path, help="recover inputs and records in a new directory"
    )
    args = parser.parse_args()
    archive = load()
    report = replay(archive, args.against, args.source)
    if args.extract:
        extract(archive, args.extract)
    print(json.dumps(report, allow_nan=False, indent=2))
