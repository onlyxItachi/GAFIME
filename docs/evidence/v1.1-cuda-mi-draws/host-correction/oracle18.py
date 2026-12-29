"""Extract the native MI tail, then independently audit this opt-in trial's JSONL."""

import argparse
import hashlib
import json
import math
import re
import statistics
import struct
from pathlib import Path

BINS = 96
ARMS = (
    "abi graph native scalar stripe labels margin mask gather resident skip fold "
    "inv4 inv8 emit emit_fold select4 select8"
).split()
CASES = {
    "tie": (8192, 3, 3, 4096),
    "edge": (8193, 8, 3, 4097),
    "one": (73729, 4, 3, 1),
    "inverse": (73729, 4, 3, 73728),
    "short": (81923, 8, 3, 40961),
    "narrow": (131077, 8, 15, 65538),
    "wide": (131077, 48, 3, 65538),
    "balanced": (81923, 48, 15, 40961),
    "sparse": (81923, 48, 15, 320),
    "skew": (81923, 48, 15, 76803),
}
TIMED = list(CASES)[4:]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def finalizer():
    kernel = Path(__file__).resolve().parents[3] / "src/cuda/precision_kernels.cu"
    data = kernel.read_bytes()
    start = data.index(
        b"    const Accumulation total = static_cast<Accumulation>(valid_count);",
        data.index(b"__global__ void mutual_info_kernel("),
    )
    stop = data.index(b"\n}\n\ntemplate <typename Storage>", start)
    code = data[start:stop] + b"\n"
    for payload, expected in (
        (data, "be2d9ada7b4edb72ef67d1b18582c547784104a5c0f42a55aaac20ec95543541"),
        (code, "5150a34b0a5685f679ec23ac6e731bc094483045e8454bc81d0e03d1950786b9"),
    ):
        require(
            hashlib.sha256(payload).hexdigest() == expected, "review changed kernel"
        )
    return code


def bank_fingerprint(rows, draws, ones, seed):
    # Small controls only. Independent signed-zero float bank in ABI 1.1 order.
    mask = (1 << 64) - 1
    y = [
        1.0 if (i + 1) * ones // rows > i * ones // rows else (-0.0 if i & 2 else 0.0)
        for i in range(rows)
    ]
    h = 14695981039346656037
    for d in range(draws):
        values = list(y)
        state = seed ^ (d * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9
        for n in range(rows, 1, -1):
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            j = (z ^ (z >> 31)) % n
            values[n - 1], values[j] = values[j], values[n - 1]
        for byte in struct.pack(f"<{rows}f", *values):
            h = ((h ^ byte) * 1099511628211) & mask
    return f"{h:016x}"


def check_memory(row):
    n, w, d, ones = CASES[row["case"]]
    selected = len(row["p"])
    tags = n * w
    hist = 4 * BINS * w
    ranges = 8 * w
    words = 4 * ((n + 31) // 32) * d
    ids = 4 * min(ones, n - ones) * d
    bank = n * d
    common = 8 * (w + 1) * d + 12 * selected
    all_pinned = 5 * bank + words + ids
    all_device = common + all_pinned + ranges + 2 * (tags + hist + hist * d)
    two = common + bank + words + ranges + 2 * hist * d
    single = common + hist * d + hist + tags
    device = [
        0,
        0,
        common + 4 * bank,
        two,
        two,
        two + tags,
        single + ranges + bank + words,
        single + ranges + words,
        single + ranges + ids,
        single + ids,
        single + ranges + words,
        single + ranges + words,
        single + ranges + words,
        single + ranges + words,
        single + ranges + ids,
        single + ranges + ids,
        single + ranges + words,
        single + ranges + words,
    ]
    require(row["prefix_pool"] == 9 * n, "host prefix capacity")
    require(row["all_device"] == all_device and row["all_pinned"] == all_pinned, "pool")
    require(row["abi_forecast"] >= 4 * n * (w + 1), "ABI forecast")
    require(device == row["device"], "route workspace")


def checked_values(values, count):
    require(len(values) == count, "score count")
    result = []
    for word in values:
        require(re.fullmatch("[0-9a-f]{16}", word) is not None, "score bits")
        value = struct.unpack(">d", bytes.fromhex(word))[0]
        require(0 <= value <= 1 and math.copysign(1.0, value) == 1.0, "score domain")
        result.append(value)
    return result


def verify_case(row, name, launch):
    n, w, d, ones = CASES[name]
    seed = (1 << 40) + 201 if name == "edge" else 201
    require(
        row["case"] == name and row["launch"] == launch and row["seed"] == seed, "case"
    )
    require(
        tuple(row[k] for k in ("rows", "width", "draws", "ones")) == CASES[name],
        "shape",
    )
    fingerprints = row["input_fnv64"]
    require(
        len(fingerprints) == 7
        and all(re.fullmatch("[0-9a-f]{16}", h) for h in fingerprints),
        "fingerprints",
    )
    if name in {"tie", "edge"}:
        require(fingerprints[3] == bank_fingerprint(n, d, ones, seed), "shuffle bits")
    selected = 1 if name == "tie" else w
    observed = checked_values(row["observed"], w)
    scores = checked_values(row["null"], w * d)
    maxima = [max(scores[t : t + w]) for t in range(0, w * d, w)]
    require(maxima == checked_values(row["maxima"], d), "full null maximum")
    hits = [sum(v >= x for v in maxima) for x in observed[:selected]]
    p = [(h + 1) / (d + 1) for h in hits]
    require(
        row["hits"] == hits and p == checked_values(row["p"], selected),
        "inclusive maxT",
    )
    if name == "tie":
        require(
            scores[0] < observed[0] == scores[1] and hits == [1] and p == [0.5], "tie"
        )
    require(
        0 <= row["max_error"] <= 2e-13 and row["prepack_ns"] > 0, "host oracle or timer"
    )
    check_memory(row)
    timings = row["ns"]
    if launch < 0:
        require(timings == [], "check-only run")
        return
    k = len(ARMS)
    require(k % 2 == 0 and len(timings) == k * k, "missing timing")
    offsets = [0]
    for low in range(1, k // 2):
        offsets.extend((low, k - low))
    offsets.append(k // 2)
    neighbors = set()
    for i, sample in enumerate(timings):
        require(len(sample) == 5 and all(type(t) is int for t in sample), "sample")
        turn, arm, total, scan, build = sample
        index = (i % k) if launch % 2 == 0 else (k - 1 - i % k)
        offset = offsets[index]
        require(turn == i // k and arm == (turn + 3 * launch + offset) % k, "order")
        if i % k:
            neighbors.add((timings[i - 1][1], arm))
        require(0 <= scan and 0 <= build and scan + build < total, "timing")
        require(scan == build == 0 if arm < 2 else min(scan, build) > 0, "timing scope")
    require(
        neighbors == {(a, b) for a in range(k) for b in range(k) if a != b},
        "unbalanced neighbors",
    )


def summarize(row):
    k = len(ARMS)
    groups = [[s for s in row["ns"] if s[1] == a] for a in range(k)]
    print(
        f"{row['case']} launch {row['launch']} prepack_us={row['prepack_ns'] / 1e3:.1f}"
    )
    print(
        "arm median_us admission_us shuffle_us remainder_us paired_abi/arm paired_native/arm device_B"
    )
    for a, samples in enumerate(groups):

        def med(index):
            return statistics.median(s[index] for s in samples) / 1e3

        def ratio(reference):
            return statistics.median(
                x[2] / y[2] for x, y in zip(groups[reference], samples, strict=True)
            )

        if a >= 2:
            rest = statistics.median(t - scan - mix for _, _, t, scan, mix in samples)
            parts = f"{med(3):.1f} {med(4):.1f} {rest / 1e3:.1f}"
        else:
            parts = "- - -"
        print(
            f"{ARMS[a]} {med(2):.1f} {parts} {ratio(0):.3f} {ratio(2):.3f} {row['device'][a]}"
        )


def read(path):
    require(path.stat().st_size < 1_000_000, "unexpected receipt length")
    lines = [json.loads(s) for s in path.read_text(encoding="ascii").splitlines()]
    device, *cases, end = lines
    require(
        device["arms"] == ARMS
        and device["sm"] == 89
        and device["warp"] == 32
        and device["sms"] > 0
        and device["device"]
        and device["headers"] == 13050
        and device["runtime"] == 13050
        and device["driver_api"] > 0,
        "device",
    )
    require(end["complete"] is True, "incomplete")
    return device, cases, end


def check_binary_lanes():
    """All 192 possibly occupied cells must reach their original owner in order."""
    require(BINS == 96, "fixed geometry")
    for thread in range(256):
        native = [
            divmod(index, BINS)
            for index in range(thread, BINS * BINS, 256)
            if index % BINS in (0, BINS - 1)
        ]
        warp, lane = divmod(thread, 32)
        active = []
        if lane in (0, 31):
            side = int(lane == 31)
            first = (3 * warp + 2 * side) % 8
            active = [(x, side * (BINS - 1)) for x in range(first, BINS, 8)]
        require(native == active, "binary lane sequence")


def verify(gate, benches, launches):
    check_binary_lanes()
    device, rows, end = read(gate)
    require(end == {"complete": True, "mode": "check", "group": 0, "launch": 0}, "gate")
    for name, row in zip(CASES, rows, strict=True):
        verify_case(row, name, -1)
    by_name = {row["case"]: row for row in rows}
    seen = set()
    timed = []
    for path in benches:
        info, rows, end = read(path)
        require(device == info and end["mode"] == "bench", "configuration mismatch")
        g, launch = end["group"], end["launch"]
        require(
            g in range(3) and launch in range(4) and (g, launch) not in seen,
            "duplicate or unknown run",
        )
        seen.add((g, launch))
        names = TIMED[2 * g : 2 * g + 2]
        if launch % 2:
            names.reverse()
        for name, row in zip(names, rows, strict=True):
            verify_case(row, name, launch)
            baseline = by_name[name]
            require(
                row.keys() == baseline.keys()
                and all(
                    row[key] == baseline[key]
                    for key in row
                    if key not in {"ns", "prepack_ns", "launch"}
                ),
                "gate mismatch",
            )
            timed.append(row)
    if launches is not None:
        require(
            seen == {(g, i) for g in range(3) for i in range(launches)}, "missing batch"
        )
    for row in timed:
        summarize(row)
    print(f"validated {len(CASES)} controls and {len(seen)} two-shape batches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    emit = commands.add_parser("emit")
    emit.add_argument("directory", type=Path)
    audit = commands.add_parser("verify")
    audit.add_argument("gate", type=Path)
    audit.add_argument("benches", type=Path, nargs="*")
    audit.add_argument("--launches", type=int, choices=(2, 4))
    args = parser.parse_args()
    if args.mode == "emit":
        code = finalizer()
        with (args.directory / "cuda_mi_draw_finalize.inc").open("xb") as dst:
            dst.write(code)
    else:
        verify(args.gate, args.benches, args.launches)


if __name__ == "__main__":
    main()
