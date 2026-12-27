"""Replay the frozen host packing and typed ABI transfer receipts (no device needed)."""

import csv
import hashlib
import io
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[3] / "docs/evidence/v1.1-ordered-upload"
LAYOUTS = ("column", "w4", "w8", "w16", "tile16x32", "tile32x64")
SHAPES = dict(
    short=(257, 256),
    dense=(4096, 256),
    tall32=(65537, 32),
    tall33=(65537, 33),
    one=(1048579, 1),
    edges=(4097, 8),
    nonfinite=(1025, 7),
    scale=(1025, 1),
)
PROFILES = ("fp32", "mixed", "fp64")
FIELDS = (
    "first_upload_score_ns",
    "warm_upload_score_ns",
    "first_update_score_ns",
    "warm_update_score_ns",
)


def check(ok, context):
    if not ok:
        raise ValueError(f"invalid measurement: {context}")


def digest(raw, expected):
    check(hashlib.sha256(raw).hexdigest() == expected, expected)


def summarize_host(root, receipts):
    for compiler in ("gcc", "clang"):
        cells = defaultdict(lambda: defaultdict(list))
        for reverse in (0, 1):
            raw = (root / f"{compiler}-{reverse + 1}.csv").read_bytes()
            digest(raw, receipts[compiler]["runs"][reverse])
            seen = set()
            for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
                key = tuple(row[f] for f in ("profile", "rows", "cols", "nonfinite"))
                r, j, ns = map(int, (row["cycle"], row["position"], row["ns"]))
                check(
                    (key, r, j) not in seen and 0 <= r < 6 and 0 <= j < 6 and ns > 0,
                    row,
                )
                seen.add((key, r, j))
                check(
                    row["layout"] == LAYOUTS[(r + (5 - j if reverse else j)) % 6], row
                )
                cells[key][row["layout"]].append(ns)
            check(len(seen) == 972 and len(cells) == 27, compiler)
        for layout in LAYOUTS:
            ratios = [median(x["column"]) / median(x[layout]) for x in cells.values()]
            print(
                compiler,
                layout,
                f"{median(ratios):.3f}x",
                sum(r > 1 for r in ratios),
                "/27",
            )


def read_cycles(root, manifest, group, devices):
    # Compare complete row identities across rounds and arms. The only
    # expected peak difference is the removed legacy-only moment storage.
    runs = [p for p in manifest["processes"] if p["group"] == group]
    lines = (root / f"{group}.jsonl").read_bytes().splitlines(keepends=True)
    check(len(lines) == 24 * len(runs) == 192 * len(devices), group)
    cases = list(itertools.product(SHAPES, PROFILES))
    common = {}
    timings = defaultdict(lambda: [[], []])
    for b in devices:
        order = [(p["round"], p["source"]) for p in runs if p["backend"] == b]
        check(
            order == [(1, 0), (1, 1), (2, 1), (2, 0), (3, 0), (3, 1), (4, 1), (4, 0)], b
        )
    for i, p in enumerate(runs):
        b, arm = p["backend"], p["source"]
        source = manifest["payloads"][group][b][arm]
        batch = lines[i * 24 : (i + 1) * 24]
        digest(b"".join(batch), p["digest"])
        reverse = p["round"] > 2
        for j, line in enumerate(batch):
            v = json.loads(line)
            key = (b, v["shape"], v["profile"])
            check(v["schema"] == 2 and v["backend"] == b and v["device"] == 0, key)
            check(v.pop("ordinal") == j and v.pop("reverse") is reverse, key)
            check(key[1:] == cases[23 - j if reverse else j], key)
            check((v["rows"], v["cols"]) == SHAPES[key[1]], key)
            check(v["route"] == PROFILES.index(key[2]) + 1, key)
            check(v["probe_sha256"] == manifest["probe"], key)
            check(v.pop("payload_sha256") == source["library"], key)
            check(v["score_sha256"] == v["restored_sha256"] != v["changed_sha256"], key)
            for field in (*FIELDS, "alloc_ns"):
                times = v.pop(field)
                samples = times if field.startswith("warm") else [times]
                check(len(samples) == (5 if field.startswith("warm") else 1), key)
                check(all(0 < returned <= fenced for returned, fenced in samples), key)
                timings[key, field][arm].append(median(x[1] for x in samples) / 1000)
            if group in ("ordered", "combined") and b == "rocm" and arm == 1:
                v["execution_peak_bytes"] += (v["cols"] + 1) * (
                    16 if key[2] == "fp32" else 24
                )
            check(common.setdefault(key, v) == v, key)
    return timings


def main(root):
    manifest = json.loads((root / "receipts.json").read_bytes())
    summarize_host(root, manifest["host"])
    for group, devices in [
        ("ordered", ("cuda", "rocm")),
        ("managed", ("rocm",)),
        ("combined", ("rocm",)),
    ]:
        values = read_cycles(root, manifest, group, devices)
        for device, field in itertools.product(devices, FIELDS):
            ratios = []
            for (key, name), arms in values.items():
                if device == key[0] and field == name:
                    old, new = map(median, arms)
                    ratios.append(old / new)
                    print(group, *key, field, f"{old:.3f} -> {new:.3f} us")
            check(len(ratios) == 24, field)
            print(
                "TOTAL",
                group,
                device,
                field,
                f"{median(ratios):.3f}x",
                sum(x > 1 for x in ratios),
                "/24",
                f"{min(ratios):.3f}..{max(ratios):.3f}",
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA)
