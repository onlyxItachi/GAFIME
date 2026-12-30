"""Validate the TG33 gate and emit JSON timing summaries for complete worker sets.

Python 3.10+. The gate is pinned to the original SM89 payload and host records.
Files establish the declared schedule. Use separate launch records to verify
process order, binary hashes, resource guards and the sanitizer runs.
A single block gives six-sample summaries by arm and state. A full study
pairs worker medians in block order. AB and BA mean A-first and B-first.
For L/R the difference is L minus R. A plus sign means R ran faster.
The receipt pins the reported joint fingerprints. Rebuilding histograms
or observing the native per-prefix checks needs the separate native gate.
"""

import argparse
import hashlib
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median

SOURCE = "1a1fcf8a1579f45c7d3f6d2c8b95ebb5b13a667e"
CHECK = "c1f04f0c8ecba08039ffab6830e369992360470beef6ff2633678a4b4d0f3720"
SHAPES = {
    "five_alone": [82944, 6, 5, 1, 20],
    "five_hidden": [82944, 6, 5, 2, 20],
    "hidden": [8192, 3, 1, 3, 20],
    "five_tall": [131083, 16, 5, 8, 12],
    "five_wide": [8197, 64, 5, 240, 4],
}
PANELS = tuple(SHAPES)[1:]
ARMS = ("device", "copy", "mapped")
ORDERS = ("012", "120", "201", "021", "102", "210")
CLOCKS = ("request", "shuffle", "remainder")
PAIRS = (("copy", "mapped"), ("device", "copy"), ("device", "mapped"))
AUDIT = {"observed", "nulls", "maxima", "max_abs_host", "joint_fnv"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate field")
    return obj


def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def read(path, length):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 262144, path)
    data = path.read_bytes()
    lines = data.split(b"\n")
    require(len(lines) == length + 1 and not lines[-1] and b"\r" not in data, path)
    records = [json.loads(line.decode("ascii"), object_pairs_hook=unique) for line in lines[:-1]]
    require(all(type(r) is dict for r in records), path)
    return records, hashlib.sha256(data).hexdigest()


def value(word):
    require(type(word) is int and 0 <= word < 2**64, "binary64 word")
    x = struct.unpack("<d", word.to_bytes(8, "little"))[0]
    require(0 <= x <= 1 and math.isfinite(x), "MI domain")
    return x


def score_fnv(words):
    h = 14695981039346656037
    for byte in struct.pack(f"<{len(words)}Q", *words):
        h = ((h ^ byte) * 1099511628211) % (1 << 64)
    return h


def hits(maxima, thresholds):
    return [sum(x >= value(t) for x in maxima) for t in thresholds]


def decisions(panel, shape):
    rows, cols, arity, width, draws = shape
    name = panel["fixture"]
    ids = [0] if draws == 20 else list(range(width))
    require(panel["shape"] == shape and panel["seed"] == 201 and panel["ids"] == ids, name)
    # One bank plus two 22-double packets. Device axes have 99 u32 words each.
    device = 4 * (rows * (cols + draws) + cols + arity * width + 1 + len(ids))
    device += 8 * (len(ids) + width * draws + draws) + (rows + 396) * (width + draws)
    require(panel["private_device_bytes"] == device, "device allocation")
    require(panel["pinned_bytes"] == 4 * rows * draws + 352, "pinned allocation")
    a, b = panel["states"]
    require(a["target_fnv"] != b["target_fnv"] and a["joint_fnv"] != b["joint_fnv"], name)
    require(a["dso_forecast"] == b["dso_forecast"] > 0, "DSO forecast")
    for state in (a, b):
        obs, scores = state["observed"], state["nulls"]
        require(len(obs) == width and len(scores) == width * draws, "score shape")
        require(0 <= state["max_abs_host"] <= 2e-13, "independent histogram error")
        require(score_fnv(scores) == state["scores_fnv"], "null score digest")
        for word in obs:
            value(word)
        thresholds = [obs[i] for i in ids]
        require(thresholds == state["thresholds"], "selected thresholds")
        maxima = [max(scores[i : i + width], key=value) for i in range(0, len(scores), width)]
        require(maxima == state["maxima"], "full-family maximum words")
        counts = hits(list(map(value, maxima)), thresholds)
        words = [int.from_bytes(struct.pack("<d", (c + 1) / (draws + 1)), "little") for c in counts]
        require(counts == state["hits"] and words == state["corrected"], "inclusive correction")
    if draws == 20:
        hidden = name != "five_alone"
        t = a["thresholds"][0]
        require(value(t) > 0.9 and a["hits"] == [int(hidden)], "A alpha control")
        if hidden:
            require(
                value(a["nulls"][0]) < value(t) and a["nulls"][1] == t == a["maxima"][0],
                "omitted competitor must tie",
            )
        require(b["thresholds"] == [0] and b["hits"] == [20], "B zero control")
        for state, old in ((a, b), (b, a)):
            wrong = hits(list(map(value, state["maxima"])), old["thresholds"])
            require(wrong != state["hits"], "stale threshold must change the answer")
    if name == "five_wide":
        require(not any(a["observed"] + a["nulls"]), "wide cost control")


def gate(path):
    (device, meta, *panels), digest = read(path, 7)
    require(device["device"] == 0 and device["sm"] == 89, "device")
    require(meta["study"] == "TG33" and meta["mode"] == "check", "gate identity")
    require([panel["fixture"] for panel in panels] == list(SHAPES), "gate order")
    for panel in panels:
        decisions(panel, SHAPES[panel["fixture"]])
    for alone, hidden in zip(panels[0]["states"], panels[1]["states"], strict=True):
        require(
            alone["thresholds"] == hidden["thresholds"]
            and alone["target_fnv"] == hidden["target_fnv"]
            and alone["nulls"] == hidden["nulls"][::2],
            "changed visible competitor",
        )
    # The native gate also binds X, fitted means, descriptors, target banks,
    # joint fingerprints, external DSO identity and all hardware metadata.
    require(digest == CHECK, "expected the original TG33 check.jsonl")
    return device, meta, {p["fixture"]: p for p in panels}


def schedule(block):
    for row in ORDERS:
        for digit in row:
            for state in (block % 2, 1 - block % 2):
                yield ARMS[(int(digit) + block // 2) % 3], state


def worker(records, control, block, name):
    device, meta, panels = control
    gpu, payload, body = records
    require(canonical([gpu, payload]) == canonical([device, dict(meta, mode="bench")]), "identity")
    panel = panels[name]
    states = [{k: v for k, v in s.items() if k not in AUDIT} for s in panel["states"]]
    expected = dict(panel, states=states, launch=block)
    require(
        canonical({k: v for k, v in body.items() if k != "samples"}) == canonical(expected),
        "panel, input, memory or decision drift",
    )
    samples = body["samples"]
    require(type(samples) is list and len(samples) == 36, "worker length")
    clocks = {(arm, state, clock): [] for arm in ARMS for state in (0, 1) for clock in CLOCKS}
    for expected_pair, sample in zip(schedule(block), samples, strict=True):
        require(type(sample) is list and len(sample) == 4, "sample shape")
        arm, state, request, shuffle = sample
        require(type(state) is int and (arm, state) == expected_pair, "arm or target order")
        require(type(request) is type(shuffle) is int and 0 < shuffle < request < 2**63, "clock")
        # Subtract before finding the median. Keep half-nanoseconds exact.
        for clock, ns in zip(CLOCKS, (request, shuffle, request - shuffle), strict=True):
            clocks[arm, state, clock].append(ns)
    require(all(len(series) == 6 for series in clocks.values()), "cell count")
    return clocks


def block_data(directory, control, block):
    require(directory.is_dir() and not directory.is_symlink(), directory)
    offset = block // 2
    panels = PANELS[offset:] + PANELS[:offset]
    if block % 2:
        panels = panels[::-1]
    files = {f"bench-{block}-{p}.jsonl": p for p in panels}
    require(
        {p.name for p in directory.glob("*.jsonl")} == files.keys(), "incomplete or mixed block"
    )
    for leaf, panel in files.items():
        records, digest = read(directory / leaf, 3)
        yield panel, digest, worker(records, control, block, panel)


def summary(series):
    return dict(median=float(median(series)), min=float(min(series)), max=float(max(series)))


def study(times):
    for panel in PANELS:
        for state, target in enumerate("AB"):
            for clock in CLOCKS:
                for order, ids in (
                    ("all", range(8)),
                    ("AB", range(0, 8, 2)),
                    ("BA", range(1, 8, 2)),
                ):
                    by_arm = {
                        arm: [times[b, panel, arm, state, clock] for b in ids] for arm in ARMS
                    }
                    pairs = {}
                    for left, right in PAIRS:
                        xy = list(zip(by_arm[left], by_arm[right], strict=True))
                        ratios = [x / y for x, y in xy]
                        deltas = [x - y for x, y in xy]
                        signs = "".join("+" if d > 0 else "-" if d < 0 else "=" for d in deltas)
                        pairs[f"{left}/{right}"] = dict(
                            primary=(
                                panel == "five_hidden"
                                and clock == "request"
                                and order == "all"
                                and (left, right) == PAIRS[0]
                            ),
                            ratio=summary(ratios),
                            delta_us=summary(deltas),
                            signs=signs,
                            ratios_by_block=list(map(float, ratios)),
                            deltas_us_by_block=list(map(float, deltas)),
                            right_wins=signs.count("+"),
                            ties=signs.count("="),
                            left_wins=signs.count("-"),
                        )
                    yield dict(
                        panel=panel,
                        target=target,
                        clock=clock,
                        order=order,
                        blocks=list(ids),
                        absolute_us={k: summary(v) for k, v in by_arm.items()},
                        pairs=pairs,
                    )


def analyze(control, blocks):
    device, meta, panels = control
    labels = [b for b, _ in blocks]
    require(
        not labels or (len(labels) == 1 and labels[0] in range(8)) or labels == list(range(8)),
        "expected one block or blocks 0 through 7",
    )
    times, workers = {}, []
    for b, folder in blocks:
        for panel, digest, clocks in block_data(folder, control, b):
            cells = {}
            for (arm, state, clock), ns in clocks.items():
                us = [Fraction(n, 1000) for n in ns]
                times[b, panel, arm, state, clock] = median(us)
                cells[f"{arm}.{'AB'[state]}.{clock}"] = summary(us)
            workers.append(
                dict(
                    block=b,
                    panel=panel,
                    order="BA" if b % 2 else "AB",
                    sha256=digest,
                    absolute_us=cells,
                )
            )
    gates = {}
    for name, p in panels.items():
        states = [
            {k: val for k, val in s.items() if k not in ("observed", "nulls", "maxima")}
            for s in p["states"]
        ]
        gates[name] = dict(
            shape=p["shape"],
            ids=p["ids"],
            states=states,
            pinned_bytes=p["pinned_bytes"],
            private_device_bytes=p["private_device_bytes"],
        )
    return dict(
        source=SOURCE,
        check_sha256=CHECK,
        device=device,
        payload=meta,
        gates=gates,
        workers=workers,
        summaries=list(study(times)) if len(workers) == 32 else [],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--block", nargs=2, metavar=("INDEX", "DIR"))
    choice.add_argument("--study", nargs=8, type=Path, metavar="DIR")
    args = parser.parse_args()
    control = gate(args.check)
    blocks = []
    if args.block:
        label, folder = args.block
        require(label in tuple(map(str, range(8))), "block must be 0 through 7")
        blocks = [(int(label), Path(folder))]
    if args.study:
        blocks = list(enumerate(args.study))
    report = analyze(control, blocks)
    print(canonical(report))
    print(
        f"PASS TG33 gate, {len(blocks)}/8 blocks, {len(report['workers'])} workers, "
        f"{len(report['summaries'])} summaries",
        file=sys.stderr,
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, OverflowError, struct.error) as error:
        sys.exit(f"TG33 verification failed: {error}")
