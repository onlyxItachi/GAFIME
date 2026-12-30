"""Verify the pinned J43 installed Core witness and display its recorded results.

Read-only unless --export is given. Export recreates the original files,
including gzip streams, in a new private directory. No bundled code runs.
"""

import argparse
import base64
from contextlib import ExitStack
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
from statistics import median
import zlib


PIN = "766d37bb2b40326a46e4e2d4ef835f1fee45192cfa218ce2e0942be05f14941c"
TAG = "j43a1"
HEADER = {
    "format": "J43-installed-1",
    "tag": TAG,
    "manifest": "4f026a4f0e85d8d3df12ab17b212722c95832039847bc55ac1aae80e16964c6c",
    "arms": "85342598212a7b83e18dd134e60c0b742618d0b3b4ac2a934504da3aeb20ff91",
    "summary": "8fdff6ae487268d6e68a2fdf60c9d9351f6d14cd8f16f699fdf591b279670a3c",
    "ledger": "96b015af78d948a4092e3588671966a316879d2fda437582ebc7f08a67486895",
}
SOURCES = (
    "README.md", "analysis.py", "bundle.py", "hidden.py", "monitor.py",
    "plan.json", "protocol.py", "study.py", "worker.py", "helpers/fixture.py",
    "helpers/time_core_statistics.py", "helpers/time_draw_axes.py",
)
CONTROLS = (1, 6, 11, 16)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def inventory():
    # All names are local constants. No input strings become output paths.
    names = {"MANIFEST.sha256", *SOURCES, f"{TAG}/arms.json", f"{TAG}/summary.json"}
    for i in range(22):
        names.update((f"{TAG}/event-{i:07d}.json", f"{TAG}/guard/{i:07d}.json.gz"))
    for i in range(17):
        roles = "XY" if i in CONTROLS else "AD"
        for attempt in range(1, 1 + {0: 3, 9: 2, 12: 2}.get(i, 1)):
            prefix = f"{TAG}/phase-{i:02d}-{attempt}"
            names.add(f"{prefix}/block.json")
            names.update(f"{prefix}/{role}.json.gz" for role in roles)
    return sorted(names)


def read_packet(path):
    check(path.is_file() and not path.is_symlink(), "expected a regular packet")
    with path.open("rb") as f:
        compressed = f.read(364001)
    check(len(compressed) == 364000 and sha(compressed) == PIN, "packet SHA-256")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    data = decoder.decompress(compressed, max_length=1 << 20)
    check(decoder.eof and not decoder.unused_data, "XZ stream or size")
    record = json.loads(data)
    files, digests = record.pop("files"), record.pop("hashes")
    names = inventory()
    check(record == HEADER and sorted(files) == sorted(digests) == names, "inventory")
    items, streams = {}, {}
    total = 0
    for name in names:
        text = files[name]
        raw = base64.b64decode(text, validate=True) if name.endswith(".gz") else text.encode()
        check(len(raw) <= 1 << 17 and sha(raw) == digests[name], "member digest or size")
        items[name] = raw
        if name.endswith(".gz"):
            stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw = stream.decompress(raw, 1 << 16)
            check(stream.eof and not stream.unused_data and not stream.unconsumed_tail,
                  "gzip stream or size")
            streams[name] = raw
        total += len(raw)
        check(total <= 2 << 20, "decoded total")
    manifest = "".join(f"{digests[n]}  {n}\n" for n in SOURCES).encode()
    check(manifest == items["MANIFEST.sha256"] and sha(manifest) == HEADER["manifest"],
          "source manifest")
    check(digests[f"{TAG}/arms.json"] == HEADER["arms"]
          and digests[f"{TAG}/summary.json"] == HEADER["summary"], "sealed records")
    summary = json.loads(items[f"{TAG}/summary.json"])
    check(summary["arms"] == HEADER["arms"] and summary["ledger"] == HEADER["ledger"]
          and summary["control_indices"] == list(CONTROLS), "summary binding")
    return items, summary, verify_chain(items, streams, summary)


def verify_chain(items, streams, summary):
    previous = HEADER["arms"]
    controls = []
    check(len(summary["events"]) == 22, "event count")
    for number, event in enumerate(summary["events"]):
        row = items[f"{TAG}/event-{number:07d}.json"]
        log = f"{TAG}/guard/{number:07d}.json.gz"
        guard = json.loads(streams[log])
        check(json.loads(row) == event and event["previous"] == previous
              and sha(items[log]) == event["guard_log"] and guard["sequence"] == number
              and all(guard[k] == event[k] for k in ("action", "previous", "arms", "attempt", "index")),
              "event or pressure record")
        previous = sha(row)
        if event["action"] == "preflight":
            continue
        i = event["index"]
        prefix = f"{TAG}/phase-{i:02d}-{event['attempt']}"
        block = items[f"{prefix}/block.json"]
        check(sha(block) == guard["block"] == event["block"], "block digest")
        values = []
        for worker in json.loads(block)["workers"]:
            raw = streams[f"{prefix}/{worker['role']}.json.gz"]
            check(sha(raw) == worker["digest"], "worker digest")
            if i in CONTROLS and event["action"] == "accept":
                case, = (c for c in json.loads(raw)["cases"] if c["name"] == "m73727")
                values.append(case["ns"]["update"][0][0])
        if values:
            controls.append(100 * (max(values) - min(values)) / min(values))
    check(previous == HEADER["ledger"] and len(controls) == 4, "ledger or controls")
    return controls


def describe(items, summary, controls):
    print("Packet SHA-256", PIN, "files", len(items))
    for label in ("manifest", "arms", "summary", "ledger"):
        print(label, HEADER[label])
    actions = [e["action"] for e in summary["events"]]
    print("Accepted blocks", actions.count("accept"), "including untimed smoke,",
          actions.count("reject"), "pressure rejections,", actions.count("preflight"),
          "preflight refusals")
    decision = summary["decision"]
    print("Recorded paired median savings in percent. Positive favors D over A.")
    print("case         warm   update     next   update+next")
    for case in json.loads(items["plan.json"])["timed"]:
        fields = summary["cases"][case]["AD"]
        print(f"{case:<9}", *(f"{fields[k]['wall']['saved_pct']:8.2f}"
                               for k in ("warm", "update", "next", "update_next")))
    primary = summary["cases"]["m131079"]["AD"]["warm"]
    print("Primary m131079 warm met", decision["primary_met"],
          "wins", primary["wall"]["wins"], "of 12, CPU saving",
          f"{primary['cpu']['saved_pct']:.2f}%, A/A spread {decision['baseline_spread_pct']:.2f}%")
    print("Primary sensitivity counts out of 12, zero sibling ticks",
          decision["zero_sibling"]["n"], "zero page-ins", decision["zero_pagein"]["n"],
          "no involuntary switches", primary["wall"]["no_involuntary_n"])
    for case, arm, field in decision["adverse"]:
        row = summary["cases"][case][arm][field]
        print("Adverse", case, arm, field, "losses", row["wall"]["losses"], "of 12,",
              f"wall saving {row['wall']['saved_pct']:.2f}%, CPU saving {row['cpu']['saved_pct']:.2f}%")
    for case, arm, field, saving in decision["losses_ge_10pct"]:
        print("At least 10% slower", case, arm, field, f"{-saving:.2f}%")
    print(f"Additional descriptive m73727 update A/A spread from four raw pairs {median(controls):.2f}%")


def export(items, dest):
    # Pin directories by descriptor. New files use exclusive creation without
    # execute permission. Refuse a pre-existing export root or a symlink.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        def directory(path, parent=None):
            fd = os.open(path, flags, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        parent = directory(dest.parent)
        os.mkdir(dest.name, 0o700, dir_fd=parent)
        dirs = {Path("."): directory(dest.name, parent)}
        for name in inventory():
            path = Path(name)
            for part in reversed(path.parents):
                if part not in dirs:
                    base = dirs[part.parent]
                    os.mkdir(part.name, 0o700, dir_fd=base)
                    dirs[part] = directory(part.name, base)
            fd = os.open(path.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                         0o600, dir_fd=dirs[path.parent])
            with os.fdopen(fd, "wb") as output:
                output.write(items[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", nargs="?", type=Path,
                        default=Path(__file__).resolve().with_name("witness.json.xz"))
    parser.add_argument("--export", type=Path, help="fresh directory under an existing POSIX parent")
    args = parser.parse_args()
    try:
        items, summary, controls = read_packet(args.packet)
        describe(items, summary, controls)
        if args.export is not None:
            if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
                parser.error("export needs POSIX directory descriptors")
            export(items, args.export)
            print("Exported", len(items), "files. Review the sources before offline replay.")
    except (OSError, ValueError, lzma.LZMAError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
