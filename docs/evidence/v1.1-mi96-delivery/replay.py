"""Replay TG33 from archived receipts and JSONL using Python 3.10+.

The SHA-256 index binds this publication's data. It cannot attest independent
execution. Pass --source with a checkout of the measured revision to compare
the recorded source subset. Pass --json for the original validator report.
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import lzma
from pathlib import Path
import re
import runpy
import shlex
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
INDEX = "2d40d07de4ebbfec20ea3fdb8dc0fffe93c87908e77e2391657063d60ed9a474"
HEAD = "1a1fcf8a1579f45c7d3f6d2c8b95ebb5b13a667e"
TREE = "345eccafa3f3e9128181edcbdc6dac7d1cf17b6f"
PAYLOAD = "4749185335e6c4c42d72e940a3028f11a61ddccd"
LIB_TREE = "ccd610602379f5d57150b4e68170fce4ff5ae95a"
DSO = "45fc45ec8b5d72f04cfff9367deb87eacb86c8d5801c2af8015d9533448854ac"
DSO_MANIFEST = "4a2a89f2152c9fc4d1b0033c94160f762987e89d0ee2a414dc77644d2d2c5fb8"
BUILD = "d875629f40640e86bc92326c260faaae8f8b2594aa99877a1f73da590c8a4a8c"
TAG = "b228cb6ee69b31a673315c920d6b2a69beba65cddd7c7586dc62a45cbcabda75"
CHECK = "c1f04f0c8ecba08039ffab6830e369992360470beef6ff2633678a4b4d0f3720"
MEM = "be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db"
WRAPPER = "9c7ea39aee2c71a631c231771fa2dad1c6abcc13ba8098ccd2517cdb943aa691"
CONTROLS = {
    "tg33-protocolB.md": "4d6afb4bac7b0181a2d8ca197f9271547761c5fe4473fa9e0251aecc3b2bd480",
    "quietRam30.py": "10272dd3ef3be1d7c25d5946f90287839f122c6118f89e0841fea03da7d5de91",
    "guard.py": "879188503a374490c1c6cc4c0afa38daabf221c376e699df51b955b59efe57af",
}
HELPERS = {
    "cuda_mi_prefix_delivery.py": "533d18c4b083af7f791870cf656b3f5ee654053a70fd1af6b60788286932ec82",
    "check_cuda_mi_prefix_delivery.py": "2d4882f84c99ef186ba1e388042c8bcecf6e0ba68df3445e19c2a100d0d00ab2",
}
GPU = "NVIDIA GeForce RTX 4060 Laptop GPU, 8.9, 620.70.10, "
LIB_OK = "libgafime_cuda_v1.so: OK"
PANELS = ("five_hidden", "hidden", "five_tall", "five_wide")
POINT = re.compile(r"(P\d+), (\d+\.\d+) W, (\d+) MHz, (\d+) MHz, (\d+) %, (\d+\.\d+), (\d+) MiB")
DEVICE = re.compile(re.escape(GPU) + r"P\d+, \d+\.\d+ W, (\d+) %, \d+\.\d+, \d+ MiB")
GENERATED = {"absolute.csv", "ratios.csv", "exterior.csv", "TIMINGS.md"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, limit=1 << 20):
    need(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit, path)
    return path.read_bytes()


def manifest(data):
    out = {}
    for row in data.decode("ascii").splitlines():
        sha, key = row.split("  ")
        need(
            re.fullmatch("[a-f0-9]{64}", sha)
            and re.fullmatch(r"[\w./-]+", key)
            and ".." not in key
            and not key.startswith("/")
            and key not in out,
            key,
        )
        out[key] = sha
    return out


def unpack(data, limit=256 << 10):
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    result = dec.decompress(data, max_length=limit + 1)
    need(dec.eof and not dec.unused_data and 0 < len(result) <= limit, "XZ member")
    return result


def helpers(folder):
    for name, sha in HELPERS.items():
        need(digest(read(folder / name)) == sha, name)
    # Reuse the in-memory file adapter. The synthetic tests have a separate main.
    tool = runpy.run_path(str(folder / "check_cuda_mi_prefix_delivery.py"))
    return tool["v"], tool["Folder"]


def sequence(block):
    i = block // 2
    order = PANELS[i:] + PANELS[:i]
    return order[::-1] if block % 2 else order


def guarded(entry, name, previous="", rc=0):
    start, end = entry["start"], entry["finish"]
    need(
        start["name"] == end["name"] == name
        and start["event"] == "start"
        and end["event"] == "finish"
        and end["reason"] is None
        and end["rc"] == rc,
        name,
    )
    need(
        start["compute"] == end["compute"] == []
        and start["free"] - start["peak"] > start["soft"]
        and start["ram"] >= start["mem"] + 3
        and float(start["psi"].split("=")[1]) < 2,
        "guard admission",
    )
    elapsed = (
        dt.datetime.fromisoformat(end["ts"]) - dt.datetime.fromisoformat(start["ts"])
    ).total_seconds()
    need(
        previous <= start["ts"] <= end["ts"]
        and end["elapsed"] > 0
        and abs(elapsed - end["elapsed"]) <= 1.001,
        "guard chronology",
    )
    need(
        digest(entry["plan"].encode()) == entry["plan_sha256"]
        and re.fullmatch("[a-f0-9]{64}", entry["log_sha256"]),
        "receipt link",
    )
    return end["ts"]


def identity(meta, files):
    build = manifest(files["build.sha256"])
    need(
        digest(files["build.sha256"]) == BUILD
        and build["tag"] == TAG
        and build["identity"] == digest(f"{HEAD}\n{TREE}\n".encode())
        and build["sources"] == digest(files["sources.sha256"]),
        "build",
    )
    sources = manifest(files["sources.sha256"])
    for key, sha in sources.items():
        if key.startswith("tests/"):
            need(build["input/" + key] == sha, key)
    need(
        (
            meta["build_manifest_sha256"],
            meta["tag_sha256"],
            meta["dso_sha256"],
            meta["dso_manifest_sha256"],
        )
        == (BUILD, TAG, DSO, DSO_MANIFEST),
        "build metadata",
    )
    need(
        meta["guard_sha256"]["tg33timeB.sh"] == WRAPPER
        and all(meta["guard_sha256"][name] == sha for name, sha in CONTROLS.items()),
        "guard identity",
    )
    need(
        digest(files["dso.sha256"]) == DSO_MANIFEST
        and manifest(files["dso.sha256"])["libgafime_cuda_v1.so"] == DSO
        and (meta["source"], meta["tree"], meta["dso_source"], meta["dso_tree"])
        == (HEAD, TREE, PAYLOAD, LIB_TREE),
        "runtime",
    )
    need(
        digest(files["protocol.md"]) == CONTROLS["tg33-protocolB.md"]
        and digest(files["check.jsonl"]) == meta["memcheck_stream_sha256"] == CHECK
        and digest(files["memcheck.log.txt"]) == MEM,
        "gates",
    )
    need(digest(unpack(files["resources.txt.xz"])) == build["resources"], "CUDA resources")
    stamp = ""
    for entry, code in zip(
        meta["qualification"], ("tag33a", "tag33aqcheck", "tag33aqmemcheck"), strict=True
    ):
        stamp = guarded(entry, code, stamp)
        lines = entry["stdout"]
        if code == "tag33a":
            need(
                lines[:2] == [HEAD, TREE]
                and lines[-1] == "BUILT " + HEAD
                and TAG + "  tag" in lines
                and BUILD + "  build.sha256" in lines
                and meta["compile_command"] == shlex.split(lines[14])
                and lines[12:14]
                == [meta["compiler_sha256"][name] + "  " + name for name in ("nvcc", "g++")]
                and "Cuda compilation tools, release 13.5, V13.5.37" in lines
                and "g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0" in lines,
                "compiler",
            )
        else:
            mode = code.removeprefix("tag33aq")
            need(
                lines[-1] == f"{HEAD} tag33a {mode} PASS"
                and lines.count(LIB_OK) == 2
                and CHECK + "  " + mode + ".jsonl" in lines
                and DEVICE.fullmatch(lines[0])
                and DEVICE.fullmatch(lines[-3]),
                mode,
            )
            if mode == "memcheck":
                need(
                    MEM + "  memcheck.log" in lines
                    and all(
                        s in lines for s in files["memcheck.log.txt"].decode().splitlines()[1:]
                    ),
                    "memcheck result",
                )
    return stamp


def disposition(entry):
    # A failed preflight had no worker directory. A post-worker swapout
    # rejection reached the final counter line but has no completion line.
    code = entry["start"]["name"]
    need(re.fullmatch("tg33x[a-z0-9]+", code), "run label")
    key = entry["finish"]["rc"], len(entry["stdout"])
    kinds = {(0, 32): "admitted", (1, 7): "preflight", (1, 31): "swapout"}
    need(key in kinds, "unknown attempt termination")
    if code == "tg33xa4":
        # The original failed attempt is fixed independently of any replacement.
        fields = ("plan", "plan_sha256", "log_sha256", "start", "stdout", "finish")
        frozen = {key: entry[key] for key in fields}
        canonical = json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
        need(
            digest(canonical) == "d318d3a79af8a81ddfe786d67c1a69e7ea32237aef53e0cfe31b16b38eb0f126"
            and entry["log_sha256"]
            == "75d88506ae6827a01a4d67d6efc0f1660f7190a77175ecbb818b297326d35147"
            and kinds[key] == "swapout",
            "frozen tg33xa4 exclusion",
        )
    return kinds[key]


def rejected_file(code):
    return f"excluded-{code}.jsonl.xz"


def exterior(entry, block, previous, stream, folder, snapshots, header):
    code = entry["start"]["name"]
    kind = disposition(entry)
    need(entry["disposition"] == kind, "attempt disposition")
    stamp = guarded(entry, code, previous[0], int(kind != "admitted"))
    plan = f"{code} cuda .003 2.8 88 bash ops/tg33timeB.sh tag33a {HEAD} {BUILD} {block} {WRAPPER} {code}"
    need(
        shlex.split(entry["plan"]) == plan.split()
        and entry["start"]["peak"] == 0.003
        and entry["start"]["mem"] == 2.8,
        "launch plan",
    )
    lines = entry["stdout"]
    need(
        DEVICE.fullmatch(lines[0])
        and lines[1:4] == [LIB_OK, "check.jsonl: OK", "ops/tg33timeB.sh: OK"]
        and lines[4:7] == [f"{sha}  ops/{name}" for name, sha in CONTROLS.items()],
        "wrapper controls",
    )
    if kind == "preflight":
        return stamp, previous[1]
    need(DEVICE.fullmatch(lines[28]) and lines[29] == LIB_OK, "exit controls")
    before = re.fullmatch(r"before swap ([0-9]+)", lines[7])
    after = re.fullmatch(r"after swap ([0-9]+)", lines[30])
    need(before and after, "pswpout record")
    swap = before[1]
    if kind == "swapout":
        need(int(after[1]) > int(swap), "expected a positive pswpout increase")
    else:
        need(
            after[1] == swap and lines[31] == f"DELIVERY bench {HEAD} {code} {block} complete",
            "pswpout or block completion",
        )
    last = previous[1]
    for j, panel in enumerate(sequence(block)):
        i = 8 + 5 * j
        leaf = f"bench-{block}-{panel}.jsonl"
        raw = b"".join(stream.readline(16385) for _ in range(3))
        need(
            0 < len(raw) <= 16384
            and raw.startswith(header)
            and raw.count(b"\n") == 3
            and raw.endswith(b"\n")
            and lines[i + 4] == digest(raw) + "  " + leaf,
            "worker order or identity",
        )
        # Never decode, summarize or pass excluded samples to the validator.
        if kind == "admitted":
            folder[leaf] = raw
        for side, k in (("before", i), ("after", i + 2)):
            utc = lines[k]
            point = POINT.fullmatch(lines[k + 1])
            need(
                re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z", utc)
                and entry["start"]["ts"][:19] <= utc[:19] <= stamp[:19]
                and last < utc
                and point
                and int(point[5]) <= 100,
                "worker snapshot",
            )
            dt.datetime.fromisoformat(utc[:19])
            if kind == "admitted":
                snapshots.append(
                    [code, block, j, panel, digest(raw), side, utc, *point.groups(), swap]
                )
            last = utc
    return stamp, last


def analyze(meta, files, tools, complete=True):
    v, Folder = tools
    previous = identity(meta, files), ""
    header = b"".join(files["check.jsonl"].splitlines(keepends=True)[:2])
    header = header.replace(b'"mode":"check"', b'"mode":"bench"')
    control = v.gate(Folder(files) / "check.jsonl")
    need(control[1]["dso"] == DSO and v.SOURCE == HEAD, "native gate link")
    wire = unpack(files["workers.jsonl.xz"])
    need(digest(wire) == meta["workers_sha256"], "worker stream")
    stream = io.BytesIO(wire)
    blocks, snapshots, labels, excluded_files = [], [], set(), set()
    worker_hashes = set()
    for entry in meta["attempts"]:
        label = entry["start"]["name"]
        need(label not in labels and len(blocks) < 8, "duplicate or extra attempt")
        labels.add(label)
        b = len(blocks)
        kind = disposition(entry)
        admitted = kind == "admitted"
        source = stream
        if kind == "swapout":
            name = rejected_file(label)
            excluded_files.add(name)
            data = unpack(files[name], 65536)
            need(digest(data) == entry["excluded_workers_sha256"], "excluded stream")
            source = io.BytesIO(data)
        else:
            need("excluded_workers_sha256" not in entry, "unexpected exclusion digest")
        folder = Folder() if admitted else None
        previous = exterior(entry, b, previous, source, folder, snapshots, header)
        if kind != "preflight":
            # A replacement must carry its own four receipts. Fail before
            # decoding any study samples if an excluded worker reappears.
            for j in range(4):
                sha = entry["stdout"][12 + 5 * j][:64]
                need(sha not in worker_hashes, "duplicate worker across attempts")
                worker_hashes.add(sha)
        if admitted:
            blocks.append((b, folder))
        elif kind == "swapout":
            need(not source.read(), "trailing excluded data")
    need({k for k in files if k.startswith("excluded-")} == excluded_files, "excluded file set")
    need(len(blocks) <= 4 or "tg33xa4" in labels, "missing historical rejection")
    need(not stream.read() and len(snapshots) == 8 * len(blocks), "trailing data")
    if not complete:
        for item in blocks:
            v.analyze(control, [item])
        return len(blocks)
    need(len(blocks) == 8, "a complete study is required")
    report = v.analyze(control, blocks)
    need(len(report["workers"]) == 32 and len(report["summaries"]) == 72, "study size")
    return report, snapshots, (v.canonical(report) + "\n").encode()


def csv_bytes(rows):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue().encode()


def spread(s, digits=5):
    a, b, c = (s[k] for k in ("median", "min", "max"))
    return f"{a:.{digits}f} [{b:.{digits}f}, {c:.{digits}f}]"


def tables(report, snapshots):
    exterior_rows = [
        [
            "id",
            "block",
            "position",
            "panel",
            "worker_sha256",
            "side",
            "utc",
            "pstate",
            "power_W",
            "sm_MHz",
            "memory_MHz",
            "utilization_pct",
            "temperature_C",
            "used_MiB",
            "block_pswpout",
        ],
        *snapshots,
    ]
    absolute = [
        ["block", "panel", "order", "target", "clock", "arm", "n", "median_us", "min_us", "max_us"]
    ]
    ratios = [
        [
            "block",
            "panel",
            "order",
            "target",
            "clock",
            "left",
            "right",
            "left_us",
            "right_us",
            "ratio",
            "delta_us",
            "sign",
        ]
    ]
    cells = {}
    for worker in report["workers"]:
        b, panel = worker["block"], worker["panel"]
        for key, stats in worker["absolute_us"].items():
            arm, state, clock = key.split(".")
            absolute.append(
                [
                    b,
                    panel,
                    worker["order"],
                    state,
                    clock,
                    arm,
                    6,
                    stats["median"],
                    stats["min"],
                    stats["max"],
                ]
            )
            cells[b, panel, state, clock, arm] = stats["median"]
    md = [
        "# TG33 paired requests",
        "",
        "Each worker contributes one median of six samples per arm and target. "
        "Brackets give the minimum and maximum across worker medians or matched "
        "worker contrasts. All durations are in µs. AB groups even blocks and "
        "BA groups odd blocks. Each worker alternates targets throughout.",
        "",
        "Request is the full warm host interval. Shuffle is nested inside it. "
        "Remainder subtracts shuffle within each sample before taking medians. "
        "It includes host work. The primary comparison is copy / mapped on "
        "five_hidden requests for A and B separately.",
        "",
        "For L/R the difference is L − R. The sign string follows increasing "
        "block number. A plus means R was faster, a minus means L was faster "
        "and an equals sign means a tie. Preserve small or order-sensitive "
        "differences as inconclusive.",
        "",
        "## Storage by fixture",
        "",
        "| Panel | Pinned bytes | Private device bytes | DSO forecast A | DSO forecast B |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, panel in report["gates"].items():
        a, b = (s["dso_forecast"] for s in panel["states"])
        md.append(
            f"| {name} | {panel['pinned_bytes']} | {panel['private_device_bytes']} | {a} | {b} |"
        )
    md.extend(
        [
            "",
            "The scopes differ. These values do not measure peak physical use. "
            "The five_alone fixture is a gate control only.",
        ]
    )
    for clock in ("request", "shuffle", "remainder"):
        md.extend(
            [
                "",
                "## " + clock.title(),
                "",
                "| Panel | Target | Order | Device | Copy | Mapped |",
                "| --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        pairs = [
            "",
            "| Panel | Target | Order | L/R | Ratio | Difference | R wins | Signs |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
        for row in report["summaries"]:
            if row["clock"] != clock:
                continue
            panel, state, order = (row[k] for k in ("panel", "target", "order"))
            prefix = f"| {panel} | {state} | {order} | "
            md.append(
                prefix
                + " | ".join(
                    spread(row["absolute_us"][arm]) for arm in ("device", "copy", "mapped")
                )
                + " |"
            )
            for pair, data in row["pairs"].items():
                signs = data["signs"]
                pairs.append(
                    prefix + f"{pair} | {spread(data['ratio'], 7)} | "
                    f"{spread(data['delta_us'])} | {data['right_wins']}/{len(signs)} | "
                    + f"`{signs}` |"
                )
                if order != "all":
                    continue
                left, right = pair.split("/")
                for b in row["blocks"]:
                    values = [cells[b, panel, state, clock, arm] for arm in (left, right)]
                    ratios.append(
                        [
                            b,
                            panel,
                            "BA" if b % 2 else "AB",
                            state,
                            clock,
                            left,
                            right,
                            *values,
                            data["ratios_by_block"][b],
                            data["deltas_us_by_block"][b],
                            signs[b],
                        ]
                    )
        md.extend(pairs)
    md.extend(
        [
            "",
            "## Exterior samples",
            "",
            "Each of 32 processes has a before and after sample. These bracket the worker "
            "and wrapper checks, including setup. The separate entry utilization and empty "
            "compute-client checks were silent. Completion records their success. "
            "Snapshots cannot establish isolation, continuous clocks or energy use.",
            "",
            "| Quantity | Min | Median | Max |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for i, name in enumerate(
        ("Power W", "SM MHz", "Memory MHz", "GPU use %", "Temperature °C", "Used MiB"), 8
    ):
        vals = [float(x[i]) for x in snapshots]
        md.append(f"| {name} | {min(vals):g} | {median(vals):g} | {max(vals):g} |")
    need(len(absolute) == 577 and len(ratios) == 577, "table sizes")
    return {
        "TIMINGS.md": ("\n".join(md) + "\n").encode(),
        "absolute.csv": csv_bytes(absolute),
        "ratios.csv": csv_bytes(ratios),
        "exterior.csv": csv_bytes(exterior_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    expected = {
        ".gitattributes",
        "build.sha256",
        "sources.sha256",
        "dso.sha256",
        "protocol.md",
        "check.jsonl",
        "memcheck.log.txt",
        "resources.txt.xz",
        "provenance.json",
        "workers.jsonl.xz",
        "replay.py",
        *HELPERS,
        *GENERATED,
    }
    for name in ("README.md", "SUPPLEMENT.md", "supplement.json"):
        if (ROOT / name).exists():
            expected.add(name)
    names = {p.name for p in ROOT.iterdir() if p.name != "__pycache__"}
    expected.update(
        name for name in names if re.fullmatch(r"excluded-tg33x[a-z0-9]+\.jsonl\.xz", name)
    )
    ledger = manifest(read(ROOT / "SHA256SUMS"))
    need(names == expected | {"SHA256SUMS"} and ledger.keys() == expected, "manifest coverage")
    files = {name: read(ROOT / name) for name in expected}
    for name, data in files.items():
        need(digest(data) == ledger[name], name)
    need(digest(files["provenance.json"]) == INDEX, "capture index")
    meta = json.loads(files["provenance.json"])
    if args.source:
        for key, sha in manifest(files["sources.sha256"]).items():
            need(digest(read(args.source / key).replace(b"\r\n", b"\n")) == sha, key)
    report, snapshots, encoded = analyze(meta, files, helpers(ROOT))
    need(digest(encoded) == meta["validator_sha256"], "full validator report")
    for name, data in tables(report, snapshots).items():
        need(files[name] == data, name)
    if args.json:
        sys.stdout.buffer.write(encoded)
    print(
        "PASS TG33 gate, 8 blocks, 32 workers, 1152 request/shuffle pairs, "
        "64 snapshots, 72 summaries, 216 paired contrasts",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
