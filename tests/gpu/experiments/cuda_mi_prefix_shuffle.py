"""Check TG32 against the fixed TG31 gate and validate named four-arm workers."""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from statistics import median

TG31 = "79d8193a12e094ec3d51e3f10667851309e87907524b3bd2f63ca76702592f25"
ARMS = ("lean_swap", "mod4", "select2", "select4")
ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate field")
    return d


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def records(file, length):
    require(
        file.is_file() and not file.is_symlink() and file.stat().st_size < 262144, file
    )
    pieces = file.read_bytes().splitlines(keepends=True)
    require(len(pieces) == length and all(p.endswith(b"\n") for p in pieces), file)
    return pieces


def gate(file):
    lines = records(file, 15)
    meta = json.loads(lines[1], object_pairs_hook=unique)
    require(meta["study"] == "TG32" and meta["mode"] == "check", "study identity")
    # Only the study label may differ from the historical hardware control.
    lines[1] = lines[1].replace(b',"study":"TG32"', b"", 1)
    require(hashlib.sha256(b"".join(lines)).hexdigest() == TG31, "TG31 parity")
    panels = {}
    for index, line in enumerate(lines[2:]):
        item = json.loads(line, object_pairs_hook=unique)
        width, draws = item["shape"][-2:]
        obs, scores = item.pop("observed"), item.pop("nulls")
        # Canonical nonnegative binary64 score words have integer sort order.
        maxima = [max(scores[i : i + width]) for i in range(0, len(scores), width)]
        require(maxima == item.pop("maxima") and len(maxima) == draws, "maxT")
        hits = [sum(v >= obs[i] for v in maxima) for i in item["ids"]]
        words = [
            int.from_bytes(struct.pack(">d", (h + 1) / (draws + 1)), "big")
            for h in hits
        ]
        require(item["corrected"] == words and item["hits"] == hits, "inclusive p")
        item.pop("joint_fnv")
        item.pop("max_abs_host")
        if index >= 5:
            panels[item["fixture"]] = item
    return lines[0], dict(meta, mode="bench"), panels


def worker(file, device, meta, panel, launch):
    first, second, body = records(file, 3)
    require(
        first == device and same(json.loads(second, object_pairs_hook=unique), meta),
        file,
    )
    entry = json.loads(body, object_pairs_hook=unique)
    samples = entry.pop("samples")
    require(
        same(entry, dict(panel, launch=launch)),
        "input, family, memory or decision drift",
    )
    # Reverse traversal in this square adds two modulo four. Two full
    # squares use opposite directions. The first row starts at launch % 4.
    expected = [
        ARMS[a] for i in range(8) for a in ROWS[(launch + i + 2 * (i // 4)) % 4]
    ]
    timings = {arm: [] for arm in ARMS}
    for name, sample in zip(expected, samples, strict=True):
        arm, request, shuffle = sample
        require(arm == name, "Williams order")
        require(
            type(request) is type(shuffle) is int and 0 < shuffle < request < 2**63,
            "clock",
        )
        timings[arm].append((request, shuffle))
    return {
        arm: [median(values) for values in zip(*pairs, strict=True)]
        for arm, pairs in timings.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", type=Path)
    parser.add_argument(
        "--block", nargs=2, metavar=("INDEX", "DIRECTORY"), action="append"
    )
    args = parser.parse_args()
    device, meta, panels = gate(args.check)
    seen = set()
    for label, path in args.block or ():
        require(
            label in tuple(map(str, range(8))) and label not in seen,
            "duplicate or invalid block",
        )
        seen.add(label)
        files = {f"bench-{label}-{name}.jsonl": row for name, row in panels.items()}
        folder = Path(path)
        require(
            {f.name for f in folder.glob("*.jsonl")} == files.keys(),
            "partial or mixed block",
        )
        for leaf, row in files.items():
            values = worker(folder / leaf, device, meta, row, int(label))
            print(json.dumps({"worker": leaf, "median_ns_request_shuffle": values}))
    print(f"PASS TG32 decision controls and {len(seen)}/8 declared blocks")


if __name__ == "__main__":
    main()
