"""Offline replay of TG32 mixed MI96 target shuffles. Python 3.11+."""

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
HEAD = "738d5d4bf4b2bb3bccbe3b137c2edca3c211ebe1"
TREE = "fba5c302c95832649781826562c62c68b9b530d7"
PAYLOAD = "4749185335e6c4c42d72e940a3028f11a61ddccd"
DSO = "45fc45ec8b5d72f04cfff9367deb87eacb86c8d5801c2af8015d9533448854ac"
BUILD = "57641302a0e8b537a559af875efc4da1621f9795e7977c2a62fe0ec8ac8b4571"
CHECK = "fc91b211bf115f123b25eb91417b9c28d0ee4bd5c854b7a27ef6662621296e07"
TG31 = "79d8193a12e094ec3d51e3f10667851309e87907524b3bd2f63ca76702592f25"
PROTOCOL = "479cc74bb59f0afd589a35de7cda25e2877b30514f9dc91d878fd1aeadc0da31"
INDEX = "4c3033ed79ceca8a31a4a1be8b7ae4f4d3ee7e0192a7a953395314b306d1897d"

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
ARMS = ("lean_swap", "mod4", "select2", "select4")
PAIRS = (
    ("lean_swap", "select4"),
    ("lean_swap", "mod4"),
    ("mod4", "select4"),
    ("lean_swap", "select2"),
    ("select2", "select4"),
)
CODES = (
    "tg32xb0",
    "tg32xb1",
    "tg32xb2",
    "tg32xb3",
    "tg32xb4",
    "tg32xc5",
    "tg32xc6",
    "tg32xc7",
)
FINAL = "79481ebb9b16c1abdad6597d285a90a7a4e4ab31232e534fb2b501ce534c7242"
BLOBS = {
    "host-isa": "e0546f5018347ec3b93f94656449578bbfd119dd3246672b0c04d7bc67473e91",
    "host-isa-tail": "9054dba87e5866b1b920efba396808ff154d2c929a6808086c4c724c4f7a7d08",
    "resources": "c71523e0befa91d97971c937cf9b69e009443d11d7d92c5c4c12ba0cea7f74ee",
}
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
        same(device, GPU) and same(lib, {"dso": DSO, "mode": mode, "study": "TG32"}),
        "device or payload",
    )
    return rows


def bits(v):
    return int.from_bytes(struct.pack(">d", v), "big")


def fp(w):
    need(type(w) is int and 0 <= w <= bits(1.0), "noncanonical MI or probability")
    return struct.unpack(">d", w.to_bytes(8, "big"))[0]


def controls(raw):
    need(digest(raw) == CHECK, "gate identity")
    need(digest(raw.replace(b',"study":"TG32"', b"", 1)) == TG31, "TG31 parity")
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
        if name in PANELS:
            need(
                (not any(observed + nulls)) == (name in ("five_wide", "five_dense")),
                "cost controls",
            )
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
    # The second square reverses column traversal. Each row includes all arms.
    order = (0, 1, 3, 2)
    want = [
        ARMS[(j + row + 3 * b) % 4]
        for row in range(8)
        for j in (order[::-1] if (b + row // 4) % 2 else order)
    ]
    values = {arm: [] for arm in ARMS}
    for expected, sample in zip(want, samples, strict=True):
        arm, request, shuffle = sample
        need(arm == expected, "Williams order")
        need(
            type(request) is type(shuffle) is int and 0 < shuffle < request < 2**63,
            "clock",
        )
        values[arm].append((request, shuffle, request - shuffle))
    return values


def csv_bytes(rows):
    f = io.StringIO()
    csv.writer(f, lineterminator="\n").writerows(rows)
    return f.getvalue().encode()


def original(samples, blocks):
    # Recreate the original validator output in fixture order, including its
    # exact spacing and floating-point representations of integral medians.
    lines = []
    for b in blocks:
        for name in PANELS:
            values = {
                arm: [median(v[j] for v in readings) for j in (0, 1)]
                for arm, readings in samples[b, name].items()
            }
            lines.append(
                json.dumps(
                    {
                        "worker": f"bench-{b}-{name}.jsonl",
                        "median_ns_request_shuffle": values,
                    }
                )
            )
    lines.append(f"PASS TG32 decision controls and {len(blocks)}/8 declared blocks")
    return ("\n".join(lines) + "\n").encode()


def assembly(blobs):
    md = [
        "## Linked host instructions",
        "",
        "Static mnemonic counts per complete non-audit symbol in the two Intel-syntax objdump excerpts. "
        "Conditional jumps include loop control. The reciprocal group functions use cmovae for correction. "
        "A dispatcher calls its group functions separately. These counts do not measure dynamic execution.",
        "",
        "| Symbol | Address | div | mul | imul | cmovae | Conditional jumps | jmp |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    seen = set()
    for key in ("host-isa-tail", "host-isa"):
        for addr, label, body in re.findall(
            r"^([0-9a-f]+) <([^\n]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)",
            blobs[key].decode(),
            re.M | re.S,
        ):
            if "shuffle::" not in label:
                continue
            name = label.split("shuffle::")[1].split("(")[0]
            if name != "swap" and not name.endswith(", false>"):
                continue
            ops = [
                line.split("\t")[2].split()[0]
                for line in body.splitlines()
                if line.count("\t") == 2
            ]
            counts = [ops.count(op) for op in ("div", "mul", "imul", "cmovae")]
            jumps = sum(x.startswith("j") and x != "jmp" for x in ops)
            need(name not in seen and ops, "ISA symbol")
            seen.add(name)
            md.append(
                f"| `{name}` | {int(addr, 16):#x} | "
                + " | ".join(map(str, (*counts, jumps, ops.count("jmp"))))
                + " |"
            )
    need(len(seen) == 10, "linked ISA coverage")
    return md


def spread(seq, places):
    return f"{median(seq):.{places}f} [{min(seq):.{places}f}, {max(seq):.{places}f}]"


def tables(gates, samples, points, blobs):
    md = [
        "# TG32 · Fixed-family mixed MI96 target shuffles",
        "",
        "All intervals are in ns. Each arm contributes eight samples per worker. "
        "The shuffle clock is nested inside the synchronous request. "
        "For each sample, subtract shuffle from request before computing any medians. "
        "The resulting remainder includes other work and timing noise.",
        "",
        "Use the worker medians to form eight within-worker ratios A/B and differences A−B per panel. "
        "Positive differences and ratios above one favor B. Signs follow blocks 0–7 in order. "
        "The primary comparison is lean_swap/select4 on five_tall requests. "
        "Intervals and ratios show the median [minimum, maximum] across all eight workers. "
        "The row numbers in absolute.csv are zero-based within an arm.",
        "",
        "## Scope and memory in bytes",
        "",
        "The DSO forecast is a query. Private device bytes include labels, excluding audit and runtime overhead. "
        "Pinned bytes cover the draw bank. The five_dense and five_wide families have zero observed and null scores. "
        "Only untimed controls with 20 draws can cross the corrected 0.05 threshold.",
        "",
        "| Panel | Rows | Columns | Arity | Competitors | Draws | DSO forecast | Private device | Labels | Pinned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in PANELS:
        c = gates[name]
        md.append(
            f"| {name} | "
            + " | ".join(map(str, c["shape"]))
            + f" | {c['dso_forecast']} | {c['private_device_bytes']} | {c['label_bytes']} | {c['pinned_bytes']} |"
        )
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
    for j, label in enumerate(("request", "shuffle", "remainder")):
        md.extend(
            [
                "",
                f"## {label.title()}",
                "",
                "| Panel | " + " | ".join(ARMS) + " |",
                "| --- |" + " ---: |" * 4,
            ]
        )
        comparisons = []
        for name in PANELS:
            series = {}
            for arm in ARMS:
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
            md.append(
                f"| {name} | " + " | ".join(spread(series[a], 2) for a in ARMS) + " |"
            )
            for left, right in PAIRS:
                pairs = list(zip(series[left], series[right], strict=True))
                values = [x / y for x, y in pairs]
                deltas = [x - y for x, y in pairs]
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
                comparisons.append(
                    f"| {name} | {left}/{right} | {spread(values, 6)} | {spread(deltas, 2)} | {signs.count('+')}/8 | `{signs}` |"
                )
        md.extend(
            [
                "",
                "| Panel | Arms A/B | A/B | A−B (ns) | B wins | Signs |",
                "| --- | --- | ---: | ---: | ---: | --- |",
                *comparisons,
            ]
        )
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
            for r, (req, _, _) in enumerate(samples[b, name][arm])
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
    md.extend(["", *assembly(blobs)])
    return {
        "absolute.csv": csv_bytes(absolute),
        "ratios.csv": csv_bytes(ratios),
        "TIMINGS.md": ("\n".join(md) + "\n").encode(),
    }


def replay_blocks(blocks, stream, gates, expected):
    cursor, previous = 0, ""
    samples, points = {}, []
    for b, (block, code) in enumerate(zip(blocks, expected, strict=True)):
        need(
            (block["block"], block["rc"], block["code"]) == (b, 0, code),
            "block identity",
        )
        for name, index in zip(sequence(b), block["workers"], strict=True):
            need(
                index["panel"] == name and index["offset"] == cursor,
                "launch order or boundary",
            )
            size = index["bytes"]
            need(0 < size < 16384 and cursor + size <= len(stream), "worker length")
            raw = stream[cursor : cursor + size]
            cursor += size
            need(digest(raw) == index["sha256"], "worker identity")
            samples[b, name] = worker(raw, b, gates[name])
            for point in (index["before"], index["after"]):
                stamp, state, watts, sm, mem, util, temp, used = point
                need(
                    re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z", stamp),
                    "UTC",
                )
                need(
                    previous < stamp
                    and block["utc_start"][:19] <= stamp[:19] <= block["utc_end"][:19],
                    "snapshot order",
                )
                need(
                    re.fullmatch(r"P\d+", state)
                    and all(math.isfinite(x) for x in point[2:]),
                    "telemetry",
                )
                need(
                    min(watts, sm, mem, used) >= 0 and 0 <= util <= 100,
                    "snapshot range",
                )
                previous = stamp
                points.append(point)
        need(
            digest(original(samples, [b])) == block["validated_sha256"],
            "per-block checker report",
        )
    need(cursor == len(stream), "trailing worker data")
    return samples, points


def manifest(data):
    result = {}
    for line in data.decode().splitlines():
        sha, key = line.split("  ")
        need(re.fullmatch("[0-9a-f]{64}", sha) and key not in result, "manifest entry")
        result[key] = sha
    return result


def capture(files, index_sha=INDEX):
    need(digest(files["provenance.json"]) == index_sha, "capture index")
    gates = controls(files["check.jsonl"])
    meta = json.loads(files["provenance.json"], object_pairs_hook=unique)
    need(
        [
            meta[k]
            for k in (
                "source",
                "tree",
                "dso_source",
                "dso_sha256",
                "build_manifest_sha256",
                "check_sha256",
                "validator_sha256",
                "tg31_sha256",
            )
        ]
        == [HEAD, TREE, PAYLOAD, DSO, BUILD, CHECK, FINAL, TG31],
        "identity",
    )
    need(
        digest(files["protocol.md"]) == PROTOCOL
        and digest(files["build.sha256"]) == BUILD,
        "protocol or build",
    )
    build = manifest(files["build.sha256"])
    need(
        build["identity"] == digest(f"{HEAD}\n{TREE}\n".encode())
        and build["sources"] == digest(files["sources.sha256"]),
        "sources",
    )
    for name, sha in manifest(files["sources.sha256"]).items():
        if name.startswith("tests/"):
            need(build["input/" + name] == sha, "build vs sources")
    need(
        build["resources"] == BLOBS["resources"]
        and digest(files["memcheck.log.txt"]) == meta["memcheck_sha256"],
        "build controls",
    )
    blobs = {}
    for name, sha in BLOBS.items():
        blobs[name] = unpack(files[name + ".txt.xz"], meta["sizes"][name])
        need(digest(blobs[name]) == sha, name)
    blocks = meta["blocks"]
    pilot, abort = meta["pilot"], meta["abort"]
    need(
        (abort["block"], abort["code"], abort["rc"], abort["workers"])
        == (5, "tg32xb5", 1, []),
        "aborted block",
    )
    need(
        abort["gpu_entry"].split(", ")[5] == "35 %" and abort["gpu_exit"] is None,
        "aborted entry status",
    )
    last = ""
    for block in [pilot, *blocks[:5], abort, *blocks[5:]]:
        need(
            block["wrapper"] == ("tg32time.sh" if block is pilot else "tg32timeB.sh"),
            "guard revision",
        )
        need(last < block["utc_start"] <= block["utc_end"], "block chronology")
        need(
            block["guard_clients"] == [0, 0]
            and all(0 <= v <= 17 for v in block["guard_start_util_pct"]),
            "guard snapshots",
        )
        last = block["utc_end"]

    def stream(key):
        data = unpack(files[key + ".jsonl.xz"], meta["sizes"][key])
        need(digest(data) == meta[key + "_sha256"], key)
        return data

    replay_blocks([pilot], stream("pilot"), gates, ["tg32xa0"])
    samples, points = replay_blocks(blocks, stream("workers"), gates, CODES)
    need(digest(original(samples, range(8))) == FINAL, "historical eight-block report")
    return tables(gates, samples, points, blobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="also compare tracked inputs at the measured checkout",
    )
    args = parser.parse_args()
    required = {
        ".gitattributes",
        "build.sha256",
        "sources.sha256",
        "check.jsonl",
        "protocol.md",
        "provenance.json",
        "workers.jsonl.xz",
        "pilot.jsonl.xz",
        "memcheck.log.txt",
        "TIMINGS.md",
        "absolute.csv",
        "ratios.csv",
        "replay.py",
        *(s + ".txt.xz" for s in BLOBS),
    }
    if (ROOT / "README.md").exists():
        required.add("README.md")
    members = {p.name for p in ROOT.iterdir() if p.name != "__pycache__"}
    need(members == required | {"SHA256SUMS"}, "unexpected packet member")
    ledger = manifest(read(ROOT / "SHA256SUMS"))
    need(ledger.keys() == required, "incomplete or unexpected manifest")
    files = {k: read(ROOT / k) for k in required}
    for k, data in files.items():
        need(digest(data) == ledger[k], k)
    for name, expected in capture(files).items():
        need(files[name] == expected, name)
    if args.source:
        for name, sha in manifest(files["sources.sha256"]).items():
            need(digest(read(args.source / name).replace(b"\r\n", b"\n")) == sha, name)
    print(
        "PASS TG32 - 13 controls, 64 measured workers, 2048 clock pairs, 128 snapshots, 120 contrasts, 10 linked symbols. Excluded pilot and aborted entry verified separately."
    )


if __name__ == "__main__":
    main()
