"""Offline audit of the twelve-arm CUDA binary MI trial. CPU only."""

import argparse
import contextlib
from hashlib import sha256
import io
import json
import lzma
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PACKET = "915c9982aea82b3ffd2704de8d371e5304e365fc56a235d4246a75c2f3e3683f"
PARENT = "c867292dcb0ac3def9eaee2069145345f88dd17b9369f069891c376736f1e1a0"
REV = "c27d9611ec8f1e777377b9599e0464df6c372c5a"
TREE = "9f1f3281e0bfcbaac4946a4ec9469849e019d998"
BUILD = "d278613e89f0ddb480b8b1717a6313b0d641584dfc77849d77f163e5c50b98cc"
ORACLE = "8e41068dda07acfbe99c04eb5082d30f675714d9dfe1b842c766c147e74cb65a"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def pinned(path, digest, lf=False):
    with path.open("rb") as f:
        code = f.read(64 * 1024)
    require(
        sha(code.replace(b"\r\n", b"\n") if lf else code) == digest, "verifier source"
    )
    return SimpleNamespace(**runpy.run_path(str(path)))


def capsule(shared):
    with (HERE / "evidence.json.xz").open("rb") as f:
        blob = f.read(250 * 1024)
    require(sha(blob) == PACKET, "capsule digest")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 * 1024**2)
    data = decoder.decompress(blob, max_length=2 * 1024**2)
    require(decoder.eof and not decoder.unused_data, "capsule length")
    result = shared.load(data)
    require(
        type(result) is dict and all(type(s) is str for s in result.values()),
        "capsule fields",
    )
    return {k: v.encode() for k, v in result.items()}


def combine(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return left, right


def warp(lanes):
    require(len(lanes) == 32, "warp length")
    for offset in (16, 8, 4, 2, 1):
        lanes = [combine(lanes[i], lanes[i + offset]) for i in range(offset)]
    return lanes[0]


def streams():
    # A stream is the ordered tuple of possible (x, y) contributions.
    return [
        tuple(
            (x, y)
            for idx in range(t, 96 * 96, 256)
            for x, y in [divmod(idx, 96)]
            if y in (0, 95)
        )
        or None
        for t in range(256)
    ]


def tree_check(all_lanes):
    require(len(all_lanes) == 256, "thread count")
    left = []
    right = []
    for w in range(8):
        for side, store in enumerate((left, right)):
            start = (3 * w + 2 * side) % 8
            store.append(tuple((x, 95 * side) for x in range(start, 96, 8)))
    roots = [warp(all_lanes[i : i + 32]) for i in range(0, 256, 32)]
    require(
        all(
            all_lanes[32 * w : 32 * w + 32] == [left[w]] + [None] * 30 + [right[w]]
            for w in range(8)
        ),
        "warp contributions",
    )
    # One 32-thread fold warp adds side one at distance 8, zeros all
    # but its first eight lanes, then repeats the native block reduction.
    lanes = left + right + [None] * 16
    folded = [combine(lanes[w], lanes[w + 8]) for w in range(8)] + [None] * 24
    require(warp(roots + [None] * 24) == warp(folded), "block tree")
    require(
        sorted(x for lane in left for x, _ in lane) == list(range(96)),
        "active X owners",
    )


def source_check(shared, api, orig, raw):
    require(sha(raw["build.json"]) == BUILD, "build pin")
    build = shared.load(raw["build.json"])
    require(build["source"] == REV and build["tree"] == TREE, "build identity")
    base, _, pin = shared.TRIALS["final"]
    data = orig[base[:10] + "/build.json"]
    require(sha(data) == pin, "parent build")
    old = shared.load(data)
    paths = build["inputs"]
    require(
        set(paths) == set(old["inputs"])
        and {k for k in paths if old["inputs"][k] != paths[k]}
        == {
            shared.ROOT + k
            for k in (
                "bank.cu",
                "bank.hpp",
                "bank.md",
                "bank.py",
                "device.cu",
                "workspace.hpp",
            )
        },
        "fixture changes",
    )
    require(
        set(build) == set(old)
        and {k for k in build if build[k] != old[k]}
        == {"source", "tree", "binary", "inputs"},
        "matched compiler configuration",
    )
    files = {}
    used = set()
    for name in shared.FIXTURE:
        pin = paths[name]
        if name == shared.ROOT + "bank.py":
            blob = (HERE / "oracle.py").read_bytes()
        elif old["inputs"][name] == pin:
            blob = orig["source/" + pin]
        else:
            key = "source/" + pin
            used.add(key)
            blob = raw[key]
        require(sha(blob) == pin, "fixture hash")
        files[name] = blob
    require(
        api.ARMS
        == [
            "abi",
            "graph",
            "native",
            "scalar",
            "stripe",
            "labels",
            "margin",
            "mask",
            "gather",
            "resident",
            "skip",
            "fold",
        ],
        "arm order",
    )
    return build, files, used


def proof_matches(before, after):
    require(
        before["device"] == after["device"][:10]
        and after["device"][10:] == [after["device"][7]] * 2,
        "equivalent device bytes",
    )
    require(
        before.keys() == after.keys()
        and all(
            before[k] == after[k] for k in before if k not in ("prepack_ns", "device")
        ),
        "historical control mismatch",
    )


def verify(shared, api, orig, raw):
    tree_check(streams())
    b, files, used = source_check(shared, api, orig, raw)
    used.add("build.json")
    stop = 0

    def get(k):
        used.add(k)
        return raw[k]

    def trace(job):
        nonlocal stop
        start, end, lines = shared.guard(get("guard/" + job + ".log"), job)
        require(stop <= start, "trial chronology")
        stop = end
        return lines

    build_log = trace("cm29bank4-build")
    require(
        "\n".join(build_log[:-1]) == b["nvcc"]
        and build_log[-1].split() == [REV, TREE, b["binary"], BUILD],
        "build trace",
    )
    gate = get("check.jsonl")
    cases = shared.validate_trace(
        api,
        trace("cm29bank4-gate"),
        shared.load(get("check.json")),
        gate,
        "check",
        (),
        BUILD,
    )
    # Compare controls and byte counts only. No cross-revision timing ratio.
    old = orig[shared.TRIALS["final"][0][:10] + "/check.jsonl"]
    for before, after in zip(old.splitlines()[1:-1], cases, strict=True):
        proof_matches(shared.load(before), after)
    batches = {}
    times = []
    for g, i in shared.SCHEDULE:
        label = f"bench-{g}-{i}"
        data = batches[label] = get(label + ".jsonl")
        log = trace(f"cm29bank4r-b-{g}-{i}")
        meta = shared.load(get(label + ".json"))
        times += shared.validate_trace(api, log, meta, data, "bench", (g, i), BUILD)
    require(sum(len(row["ns"]) for row in times) == 3456, "timing inventory")
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        api.verify(
            shared.Receipt(gate),
            [shared.Receipt(batches[k]) for k in sorted(batches)],
            4,
        )
    require(buf.getvalue().encode() == get("report4.txt"), "combined report")
    require(used == raw.keys(), "unverified entry")
    return b, files, shared.summaries(api, times)


def git_check(shared, root, build):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", root, *args], env=env
        )

    parent = shared.TRIALS["final"][0]
    require(
        git("show", "-s", "--format=%H %T %P", REV).decode().split()
        == [REV, TREE, parent],
        "git identity",
    )
    require(
        set(
            git("diff", "--no-ext-diff", "--name-only", shared.BASE, REV)
            .decode()
            .splitlines()
        )
        == shared.FIXTURE,
        "git scope",
    )
    for name, pin in build["inputs"].items():
        require(
            sha(git("cat-file", "blob", REV + ":" + name)) == pin, "Git source bytes"
        )


def tables(api, results):
    out = [
        "# Mask-relative CUDA timings",
        "",
        "All ratios are paired within this 12-arm trial. The [study](README.md) defines the timing boundary. Higher than one favors the row over mask. Each time is the median of four launch medians in µs. Each launch ratio is the median of twelve same-round ratios. A blank component indicates unavailable timing. Device bytes cover additional route payload.",
        "",
        "| Case | Arm | Wall µs | Admission µs | Shuffle µs | Remainder µs | Mask/arm | Launch 0 | 1 | 2 | 3 | Device bytes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in api.TIMED:
        for arm in api.ARMS:
            cells = [name, arm]
            rows = [trial["arms"][arm] for trial in results[name]]
            for p in ["wall_ns", "admission_ns", "shuffle_ns", "remainder_ns"]:
                cells.append(
                    ""
                    if rows[0][p] is None
                    else f"{median(r[p] for r in rows) / 1e3:.1f}"
                )
            ratios = [r["ratio"]["mask"] for r in rows]
            cells.extend(f"{v:.4f}" for v in [median(ratios), *ratios])
            cells.append(str(rows[0]["bytes"]))
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def setup(folder):
    shared = pinned(folder / "replay.py", PARENT, lf=True)
    api = pinned(HERE / "oracle.py", ORACLE)
    return shared, api, shared.capsule(), capsule(shared)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--shared", type=Path, default=HERE.parent, help="Path to the ten-arm packet"
    )
    cli.add_argument(
        "--git", type=Path, help="Verify source revision in a trusted clone"
    )
    cli.add_argument(
        "--native-root",
        type=Path,
        help="Check production sources matching the original build",
    )
    cli.add_argument(
        "--extract",
        type=Path,
        help="Create private directory with exact historical fixture source",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--raw",
        action="store_true",
        help="Exact execution, build and guard records keyed by filename",
    )
    mode.add_argument(
        "--tables", action="store_true", help="Regenerate all timing tables"
    )
    mode.add_argument(
        "--json",
        action="store_true",
        help="Verified per-launch medians and paired ratios",
    )
    args = cli.parse_args()
    shared, api, orig, raw = setup(args.shared)
    b, files, results = verify(shared, api, orig, raw)
    if args.git:
        git_check(shared, args.git, b)
    if args.native_root:
        files.update(shared.native_files(args.native_root.resolve(strict=True), b))
    if args.extract:
        shared.extract(args.extract, files)
    if args.tables:
        print(tables(api, results))
    elif args.raw:
        print(
            json.dumps(
                {k: v.decode() for k, v in raw.items() if not k.startswith("source/")},
                sort_keys=True,
            )
        )
    elif args.json:
        print(json.dumps(results, allow_nan=False, sort_keys=True))
    else:
        print(
            "PASS CUDA two-column receipts, 10 controls, 4 launches, 12 arms, 6 shapes, 3456 intervals"
        )
        print(
            "Verified reduction topology and historical receipts only. No CUDA execution."
        )


if __name__ == "__main__":
    main()
