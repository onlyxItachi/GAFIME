"""Offline replay of all accepted TG31 mixed MI96 blocks. Python 3.11+."""

import argparse
import csv
import hashlib
import io
import json
import lzma
import math
import re
import struct
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
HEAD = "e0a11b09e734c4e360b31c0bcb60ba694f5737f9"
TREE = "ace21b4c15d5e37ed2fed120929ada19efc9975b"
PAYLOAD = "4749185335e6c4c42d72e940a3028f11a61ddccd"
DSO = "45fc45ec8b5d72f04cfff9367deb87eacb86c8d5801c2af8015d9533448854ac"
BUILD = "4ee7ffa2a818acc4434929ef231ca578ab56f36299b798e0eba9db391d52301d"
CHECK = "79d8193a12e094ec3d51e3f10667851309e87907524b3bd2f63ca76702592f25"
PROTOCOL = "2e8091263fd78b19595b4abd2bf7910e5471804dfd6a7d78ab13f8fc893524da"
INDEX = "de5923711e91b6150a31b63473b080ea3cb9697a304bd756f0db1e7c9bee6b2c"

# Rows, source columns, arity, competing candidates, null draws.
SHAPES = {
    "tie": [8192, 3, 1, 3, 3],
    "alone": [8192, 1, 1, 1, 20],
    "hidden": [8192, 3, 1, 3, 20],
    "five_alone": [82944, 6, 5, 1, 20],
    "five_hidden": [82944, 6, 5, 2, 20],
    "short": [81923, 8, 1, 8, 3],
    "balanced": [81923, 48, 1, 48, 15],
    "five_tall": [131083, 16, 5, 8, 12],
    "pair_skew": [81923, 16, 2, 16, 8],
    "pair_dense": [81923, 24, 2, 48, 8],
    "five_dense": [81923, 24, 5, 48, 8],
    "five_wide": [8197, 64, 5, 240, 4],
    "pair_masked": [81923, 24, 2, 48, 8],
}
PANELS = tuple(SHAPES)[5:]
ARMS = ("eager", "graph", "native", "grid", "recount", "lean", "grid_swap", "lean_swap")
PAIRS = (
    ("eager", "lean_swap"),
    ("graph", "lean_swap"),
    ("eager", "native"),
    ("native", "grid"),
    ("grid", "recount"),
    ("recount", "lean"),
    ("grid", "grid_swap"),
    ("lean", "lean_swap"),
    ("grid_swap", "lean_swap"),
)
GPU = {
    "cuda": "NVIDIA GeForce RTX 4060 Laptop GPU",
    "device": 0,
    "sm": 89,
    "multiprocessors": 24,
    "driver": 13050,
    "runtime": 13050,
    "toolkit": 13050,
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, limit=524288):
    need(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= limit, path
    )
    return path.read_bytes()


def unpack(blob, size):
    need(0 < size <= 524288, "stream length")
    reader = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    data = reader.decompress(blob, max_length=size + 1)
    need(reader.eof and not reader.unused_data and len(data) == size, "XZ framing")
    return data


def unique(items):
    result = dict(items)
    need(len(result) == len(items), "duplicate JSON key")
    return result


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def records(data, mode):
    need(data.endswith(b"\n"), "incomplete driver output")
    device, lib, *rows = (
        json.loads(line, object_pairs_hook=unique) for line in data.splitlines()
    )
    need(
        same(device, GPU) and same(lib, {"dso": DSO, "mode": mode}), "device or payload"
    )
    return rows


def bits(v):
    return int.from_bytes(struct.pack(">d", v), "big")


def fp(w):
    need(type(w) is int and 0 <= w <= bits(1.0), "noncanonical MI or probability")
    return struct.unpack(">d", w.to_bytes(8, "big"))[0]


def controls(raw):
    need(digest(raw) == CHECK, "gate identity")
    result = {}
    for name, c in zip(SHAPES, records(raw, "check"), strict=True):
        need(
            c["fixture"] == name and c["seed"] == 201 and c["shape"] == SHAPES[name],
            name,
        )
        n, cols, k, width, draws = c["shape"]
        selected = (
            [0] if name in ("tie", "hidden", "five_hidden") else list(range(width))
        )
        need(same(c["ids"], selected), "reported candidates")
        observed = c.pop("observed")
        nulls = c.pop("nulls")
        maxima = c.pop("maxima")
        need(len(observed) == width and len(nulls) == width * draws, "word counts")
        for w in observed + nulls:
            fp(w)
        # All scores here are finite nonnegative binary64. Their unsigned
        # encodings give the same inclusive order as the numerical scores.
        want = [max(nulls[j : j + width]) for j in range(0, len(nulls), width)]
        need(same(maxima, want), "full competing family")
        hits = [sum(m >= observed[i] for m in want) for i in selected]
        corrected = [bits((h + 1) / (draws + 1)) for h in hits]
        need(
            same(c["hits"], hits) and same(c["corrected"], corrected), "maxT correction"
        )
        value = 14695981039346656037
        for byte in struct.pack(f"<{len(nulls)}Q", *nulls):
            value = ((value ^ byte) * 1099511628211) % (1 << 64)
        need(len(c["fnv"]) == 5 and value == c["fnv"][4], "ordered score digest")
        need(0 <= c.pop("max_abs_host") <= 2e-13, "global histogram reference")
        need(0 <= c.pop("joint_fnv") < 1 << 64, "instrumented count digest")
        if name in ("tie", "hidden", "five_hidden"):
            need(
                nulls[0] < observed[0] == nulls[1] == want[0] and hits == [1],
                "hidden tie",
            )
            need(
                all(v < observed[0] for v in nulls[::width]),
                "reported-only counterexample",
            )
        if draws == 20:
            need((fp(corrected[0]) < 0.05) == name.endswith("alone"), "alpha witness")
            need(fp(observed[0]) > 0.9, "planted score")
        s = len(selected)
        labels = (n + 396) * (width + draws)
        private = 4 * (n * cols + cols + n * draws + width * k + 1 + s)
        private += 8 * (s + width * draws + draws) + labels
        need(
            c["pinned_bytes"] == 4 * n * draws and c["label_bytes"] == labels,
            "bank sizing",
        )
        need(
            c["private_device_bytes"] == private and 0 < c["dso_forecast"] < 2**64 - 1,
            "memory",
        )
        result[name] = c
    return result


def sequence(b):
    shifted = PANELS[b - b % 2 :] + PANELS[: b - b % 2]
    return shifted[::-1] if b % 2 else shifted


def worker(raw, b, gate):
    (row,) = records(raw, "bench")
    samples = row.pop("samples")
    need(
        same(row, dict(gate, launch=b)),
        "worker input, score, decision or workspace drift",
    )
    order = (0, 1, 7, 2, 6, 3, 5, 4)
    if b % 2:
        order = order[::-1]
    want = [ARMS[(j + r + b * 3) % 8] for r in range(8) for j in order]
    values = {arm: [] for arm in ARMS}
    for expected, sample in zip(want, samples, strict=True):
        arm, request, shuffle = sample
        need(arm == expected, "Williams order")
        need(
            type(request) is type(shuffle) is int and 0 <= shuffle < request < 2**63,
            "clock",
        )
        need((shuffle == 0) == (arm in ARMS[:2]), "shuffle coverage")
        values[arm].append((request, shuffle))
    return values


def csv_bytes(rows):
    f = io.StringIO()
    csv.writer(f, lineterminator="\n").writerows(rows)
    return f.getvalue().encode()


def tables(gates, samples, points):
    md = [
        "# TG31 · Fixed-family mixed MI96 permutation requests",
        "",
        "All times in ns. For each worker, take eight readings per arm. Compare "
        "worker medians in pairs, then summarize eight ratios per panel. A ratio "
        "above 1 favors the right-hand arm. Signs follow blocks 0–7 in numerical "
        "order. + means above 1, - below, = equal. Ranges include all workers.",
        "",
        "The primary comparison is eager/lean_swap on synchronous requests. ABI "
        "shuffle time is unavailable. Private shuffle time is inside the request. "
        "Graph was requested with no replay confirmation. Arms differ in workspace, "
        "transfers, validation and synchronization. No isolated speedup or statistical "
        "power inference follows from the ratios.",
        "",
        "## Scope and resource controls",
        "",
        "The DSO forecast is a device allocation query. Private bytes include "
        "labels on every arm, even when unused. They exclude audit and runtime "
        "overheads. Pinned bytes cover the private null bank only. Host index "
        "generation needs another 8 × rows bytes per draw, released between draws.",
        "",
        "| Panel | Rows | Arity | Competitors | Draws | DSO forecast | Private device | Labels | Pinned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in PANELS:
        c = gates[name]
        n, _, k, width, draws = c["shape"]
        md.append(
            f"| {name} | {n} | {k} | {width} | {draws} | {c['dso_forecast']} | "
            f"{c['private_device_bytes']} | {c['label_bytes']} | {c['pinned_bytes']} |"
        )
    md += [
        "",
        "The 96-bin ABI hint is fixed. The ordinary adaptive planner would choose "
        "32 bins for five_wide and the 8,192-row controls. Larger panels reach "
        "the 73,728-row floor for 96 bins. With at most 15 timed draws, even "
        "zero hits give a corrected p-value above 0.05.",
        "",
        "Untimed controls report candidate 0 only. At both arity 1 and arity 5, "
        "adding a hidden competitor tied on draw 0 changes 0/20 to 1/20 hits "
        "and 1/21 to 2/21 corrected probability. The three-draw control gives "
        "2/4. Restricting the null maximum to the reported row would miss each tie.",
    ]
    absolute = [
        [
            "panel",
            "block",
            "clock",
            "arm",
            "median_ns",
            "min_ns",
            "max_ns",
            "min_row",
            "max_row",
        ]
    ]
    ratios = [
        [
            "panel",
            "block",
            "clock",
            "left",
            "right",
            "left_ns",
            "right_ns",
            "ratio",
            "delta_ns",
            "sign",
        ]
    ]
    for j, title in enumerate(("Host request", "Nested host shuffle")):
        arms = ARMS[2:] if j else ARMS
        label = "shuffle" if j else "request"
        md += [
            "",
            f"## {title}",
            "",
            "Median of worker medians. See absolute.csv for individual ranges.",
            "",
            "| Panel | " + " | ".join(arms) + " |",
            "| --- |" + " ---: |" * len(arms),
        ]
        rows = []
        for name in PANELS:
            series = {}
            for arm in arms:
                series[arm] = []
                for b in range(8):
                    seq = [v[j] for v in samples[b, name][arm]]
                    series[arm].append(median(seq))
                    absolute.append(
                        [
                            name,
                            b,
                            label,
                            arm,
                            median(seq),
                            min(seq),
                            max(seq),
                            seq.index(min(seq)),
                            seq.index(max(seq)),
                        ]
                    )
            times = [f"{median(series[a]):.2f}" for a in arms]
            md.append(f"| {name} | " + " | ".join(times) + " |")
            for left, right in PAIRS:
                if left not in arms or right not in arms:
                    continue
                pairs = list(zip(series[left], series[right], strict=True))
                values = [x / y for x, y in pairs]
                signs = "".join(
                    "+" if x > y else "-" if x < y else "=" for x, y in pairs
                )
                for b, (x, y) in enumerate(pairs):
                    ratios.append(
                        [
                            name,
                            b,
                            label,
                            left,
                            right,
                            x,
                            y,
                            f"{x / y:.10f}",
                            x - y,
                            signs[b],
                        ]
                    )
                rows.append(
                    f"| {name} | {left}/{right} | {median(values):.6f} | "
                    f"{min(values):.6f} | {max(values):.6f} | {signs.count('+')}/8 | "
                    f"`{signs}` |"
                )
        md += [
            "",
            "| Panel | Ratio | Median | Min | Max | >1 | Signs |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
            *rows,
        ]

    # Preserve individual very short and long intervals independent of medians.
    md += [
        "",
        "## Individual request extremes",
        "",
        "| Panel | Min ns | Block / row / arm | Max ns | Block / row / arm |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for name in PANELS:
        events = [
            (req, b, r, arm)
            for b in range(8)
            for arm in ARMS
            for r, (req, _) in enumerate(samples[b, name][arm])
        ]
        pieces = [f"{v} | {b} / {r} / {a}" for v, b, r, a in (min(events), max(events))]
        md.append(f"| {name} | " + " | ".join(pieces) + " |")
    md += [
        "",
        "## Exterior GPU snapshots",
        "",
        "The clock and power data cover 64 before/after pairs. These samples "
        "cannot measure energy, in-kernel activity or isolation. Entry gates "
        "apply to the guarded block. Utilization can rise within that block.",
        "",
        "| Quantity | Min | Median | Max |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, title in enumerate(
        (
            "Power W",
            "SM MHz",
            "Memory MHz",
            "Utilization %",
            "Temperature °C",
            "Used MiB",
        ),
        2,
    ):
        values = [point[i] for point in points]
        md.append(
            f"| {title} | {min(values):g} | {median(values):g} | {max(values):g} |"
        )
    return {
        "absolute.csv": csv_bytes(absolute),
        "ratios.csv": csv_bytes(ratios),
        "TIMINGS.md": ("\n".join(md) + "\n").encode(),
    }


def capture(files):
    gates = controls(files["check.jsonl"])
    meta = json.loads(files["provenance.json"], object_pairs_hook=unique)
    need(
        [meta[k] for k in ("source", "tree", "dso_source", "dso_sha256")]
        == [HEAD, TREE, PAYLOAD, DSO],
        "identity",
    )
    need(
        digest(files["protocol.md"]) == PROTOCOL
        and digest(files["build.sha256"]) == BUILD,
        "protocol",
    )
    manifest = {
        k: v
        for v, k in (x.split() for x in files["build.sha256"].decode().splitlines())
    }
    need(
        manifest["identity"] == digest(f"{HEAD}\n{TREE}\n".encode()), "source identity"
    )
    need(manifest["sources"] == digest(files["sources.sha256"]), "input identities")
    resources = unpack(files["resources.txt.xz"], meta["resource_bytes"])
    need(manifest["resources"] == digest(resources), "resource bytes")
    stream = unpack(files["workers.jsonl.xz"], meta["raw_bytes"])
    need(digest(stream) == meta["raw_sha256"], "worker stream")
    samples = {}
    cursor = 0
    points, spans = [], []
    codes = set()
    for b, block in enumerate(meta["blocks"]):
        code = block["code"]
        need(
            block["block"] == b and block["rc"] == 0 and code not in codes,
            "block identity",
        )
        codes.add(code)
        previous = ""
        for name, index in zip(sequence(b), block["workers"], strict=True):
            need(index["panel"] == name and index["offset"] == cursor, "wrong worker")
            size = index["bytes"]
            need(0 < size < 16384 and cursor + size <= len(stream), "worker length")
            raw = stream[cursor : cursor + size]
            cursor += size
            need(digest(raw) == index["sha256"], "worker identity")
            samples[b, name] = worker(raw, b, gates[name])
            before, after = index["before"], index["after"]
            for point in (before, after):
                stamp, state, watts, sm, mem, util, temp, used = point
                need(
                    re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z", stamp),
                    "UTC",
                )
                need(
                    previous < stamp and re.fullmatch(r"P\d+", state), "snapshot order"
                )
                need(all(math.isfinite(x) for x in point[2:]), "nonfinite telemetry")
                need(
                    min(watts, sm, mem, used) >= 0 and 0 <= util <= 100,
                    "snapshot range",
                )
                previous = stamp
                points.append(point)
            spans.append((before[0], after[0]))
    need(cursor == len(stream) and len(codes) == 8 and len(samples) == 64, "coverage")
    spans.sort()
    need(all(x[1] < y[0] for x, y in zip(spans, spans[1:])), "overlap")
    return tables(gates, samples, points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="also check tracked inputs at the measured Git root"
    )
    args = parser.parse_args()
    required = {
        ".gitattributes",
        "build.sha256",
        "sources.sha256",
        "resources.txt.xz",
        "check.jsonl",
        "protocol.md",
        "provenance.json",
        "workers.jsonl.xz",
        "TIMINGS.md",
        "absolute.csv",
        "ratios.csv",
        "replay.py",
    }
    files = {}
    for line in read(ROOT / "SHA256SUMS").decode().splitlines():
        sha, name = line.split("  ")
        need(name in required | {"README.md"} and name not in files, "manifest entry")
        files[name] = read(ROOT / name)
        need(digest(files[name]) == sha, name)
    need(
        required <= files.keys() and digest(files["provenance.json"]) == INDEX, "index"
    )
    if args.source:
        for line in files["sources.sha256"].decode().splitlines():
            sha, name = line.split("  ")
            need(digest(read(args.source / name).replace(b"\r\n", b"\n")) == sha, name)
    for name, expected in capture(files).items():
        need(files[name] == expected, name)
    print(
        "PASS 13 controls, 64 workers, 4096 readings, 128 exterior snapshots, all paired tables"
    )


if __name__ == "__main__":
    main()
