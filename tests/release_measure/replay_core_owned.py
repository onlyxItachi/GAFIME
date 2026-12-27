"""Replay allocation, finiteness and installed target comparisons without GAFIME."""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import re
import sys

ROOT = Path(__file__).resolve().parents[2] / "docs/evidence"
EVIDENCE = ROOT / "v1.1-core-owned"
RECEIPT_SHA256 = "69fba9bdf12bf6c562901f33880e6f6cdadbe6ca9d01849417126e4f70b15e5d"
NATIVE = ("ec0d4321", "3af181de", "08f8a2bc", "d17f57df", "0d469e1c")
WHEELS = ("60745af8", "7f54f2d1", "b16ec65a")
PROFILES = ("Fp32", "Mixed", "Fp64")
HEIGHTS = (1025, 8191, 131079)


def schedule():
    for i, order in enumerate(
        ("AB", "BA", "AB", "BA", "ABC", "CBA", "BCA", "ACB", "CAB", "BAC"), 1
    ):
        for a in order:
            yield "owned", i, NATIVE[ord(a) - ord("A")]
    for i in range(1, 7):
        for source in NATIVE[3:] if i % 2 else NATIVE[3:][::-1]:
            yield "target", i, source
    for i, order in enumerate(permutations(WHEELS), 1):
        for source in order:
            yield "installed", i, source


def owned(source):
    for p in PROFILES:
        for n in HEIGHTS:
            for cols, spare in ((1, 0), (1, n), (3, 0)):
                adopted = source != NATIVE[0] and (cols, spare) == (1, 0)
                for i in range(9):
                    yield (p, n, cols, spare), i, (p, n, cols, spare, i, adopted)


def targets():
    for p in PROFILES:
        for n in (1, 7, 255, 256, 257, *HEIGHTS, 524291):
            for case, row in (
                ("finite", -1),
                ("head_nan", 0),
                ("before256_posinf", 255),
                ("at256_nan", 256),
                ("at8192_posinf", 8192),
                ("tail_neginf", n - 1),
            ):
                if row >= n:
                    continue
                for i in range(9):
                    for pos in range(2):
                        strict = (i + pos) % 2 == 1
                        accepted = row == -1 or not strict
                        marked = row != -1 and accepted
                        fields = p, n, case, row, i, pos, strict, accepted, marked
                        yield (p, n, case, strict), i, fields


def replay_native(run):
    """Reconstruct each original data line. Each digest binds times and outcomes."""
    kind, _, source = run["id"]
    layout = kind == "owned"
    schema = owned(source) if layout else targets()
    raw = []
    groups = defaultdict(list)
    for (key, trial, fields), values in zip(schema, run["ns"], strict=True):
        if len(values) != (2 if layout else 1) or any(
            type(v) is not int or v < 0 for v in values
        ):
            raise ValueError("bad native sample")
        tokens = (
            str(x).lower() if isinstance(x, bool) else str(x)
            for x in (kind, *fields, *values)
        )
        raw.append("\t".join(tokens) + "\n")
        if trial:
            groups[key].append(values)
    return "".join(raw), {
        k: tuple(map(median, zip(*v, strict=True))) for k, v in groups.items()
    }


def replay_installed(run, reference):
    shapes = [
        r
        for r in reference["cases"]
        if r["case"][0] == "recipe" and r["case"][2] == "scrambled"
    ]
    if len(shapes) != 27:
        raise ValueError("bad reference")
    lines = []
    groups = {}
    for spec, ns in zip(shapes, run["ns"], strict=True):
        if len(ns) != 6 or any(type(n) is not int or n <= 0 for n in ns):
            raise ValueError("bad installed sample")
        data = dict(
            source=run["source"],
            extension=run["binary"],
            wheel=run["wheel"],
            **reference["common"],
            case=spec["case"],
            output=spec["output"],
            first_ns=ns[0],
            ns=ns[1:3],
            compile_ns=ns[3],
            replace_ns=ns[4],
            after_replace_ns=ns[5],
            replaced=spec["replaced"],
        )
        lines.append(json.dumps(data) + "\n")
        _, n, _, p, metrics = spec["case"]
        groups[p, n, "+".join(metrics)] = (ns[3], ns[4], ns[0], median(ns[1:3]), ns[5])
    return "".join(lines), groups


def load(path=EVIDENCE / "streams.jsonl", emit=None):
    return replay(path.read_bytes(), emit)


def replay(payload, emit=None):
    # Check the container as well as the reconstructed streams. The latter
    # bind the data lines, but don't include e.g. the native executable ID.
    digest = sha256(payload).hexdigest()
    reference = json.loads(
        (ROOT / "v1.1-core-order/receipts.json").read_text(encoding="utf-8")
    )
    builds = {}
    results = {}
    selected = None
    previous = None
    for index, (key, run) in enumerate(
        zip(schedule(), map(json.loads, payload.splitlines()), strict=True), 1
    ):
        kind, _, rev = key
        build = run["source"], run["tree"], run["binary"], run.get("wheel")
        if (
            tuple(run["id"]) != key
            or not build[0].startswith(rev)
            or any(not re.fullmatch("[a-f0-9]{40}", s) for s in build[:2])
            or not re.fullmatch("[a-f0-9]{64}", run["binary"])
            or (kind == "installed") != ("wheel" in run)
            or builds.setdefault(rev, build) != build
        ):
            raise ValueError(f"unexpected run or source at {index}")
        start = datetime.fromisoformat(run["start"])
        end = datetime.fromisoformat(run["end"])
        if start > end or (previous and start < previous) or run["rc"] != 0:
            raise ValueError(f"unsuccessful run {index}")
        previous = end
        if kind == "installed":
            raw, values = replay_installed(run, reference)
        else:
            raw, values = replay_native(run)
        if sha256(raw.encode()).hexdigest() != run["sha256"]:
            raise ValueError(f"replay mismatch at {key}")
        if emit == index:
            selected = raw
        results[key] = values
    if digest != RECEIPT_SHA256:
        raise ValueError("unexpected study envelope")
    if emit is not None:
        if selected is None:
            raise ValueError("unknown measurement stream")
        sys.stdout.buffer.write(selected.encode("utf-8"))
    return results


def comparisons(data):
    for name, kind, trials, builds, phases in (
        ("pilot", "owned", range(1, 5), NATIVE[:2], ("setup", "update")),
        ("column", "owned", range(5, 11), NATIVE[:2], ("setup", "update")),
        ("scan", "owned", range(5, 11), NATIVE[1:3], ("setup", "update")),
        ("both", "owned", range(5, 11), NATIVE[:3:2], ("setup", "update")),
        ("isolated", "target", range(1, 7), NATIVE[3:], ("update",)),
        (
            "public",
            "installed",
            range(1, 7),
            WHEELS,
            ("compile", "replace", "first", "warm", "after"),
        ),
    ):
        for key in data[kind, trials.start, builds[0]]:
            for i, phase in enumerate(phases):
                times = [
                    median(data[kind, t, source][key][i] for t in trials)
                    for source in builds
                ]
                yield name, phase, key, times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=int, help="one original TSV or JSONL data stream, 1-based"
    )
    args = parser.parse_args()
    measurements = load(emit=args.raw)
    if args.raw is None:
        print("study phase cell and process medians (nanoseconds, in source order)")
        for label, step, case, values in comparisons(measurements):
            print(label, step, *case, *values)
