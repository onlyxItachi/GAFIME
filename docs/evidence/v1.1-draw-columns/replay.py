"""Recover the installed Core unary-order comparison. Standard library only."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
RECEIPT = "e3b34d356dbc795f5db29560c29b065a9d10d37b02d832c68b56ee9e91685b14"
SWAPS = runpy.run_path(str(HERE.parent / "v1.1-draw-swaps/replay.py"))
read, require, checked = (SWAPS[k] for k in ("read", "require", "checked"))
LIMITS = SWAPS["LIMITS"]
OWNER, SLOT = 24, 80  # Bytes in the recorded x86-64 layout probe.
RANK, MI = "spearman", "mutual_info"
METRICS = dict(
    default=["pearson", RANK, MI, "r2"],
    rank=[RANK],
    mi=[MI],
    joint=[RANK, MI],
    pearson=["pearson"],
)


def load():
    meta = json.loads(read(HERE / "receipt.json", RECEIPT))
    require(meta["swaps_receipt"] == SWAPS["RECEIPT"], "prior study")
    prev, historical, *_ = SWAPS["load"]()
    for name in ("env", "driver_source"):
        require(meta[name] == prev[name], name)
    require(meta["arms"]["S"] == prev["arms"]["S"], "control identity")

    def lines(name):
        return read(HERE / name, meta["sha256"][name]).decode("ascii").splitlines()

    probe = lines("layout.txt")
    # Probe stdout contains its source, source digest and compiler version.
    marker = next(
        i for i, line in enumerate(probe) if line.endswith("  unary-layout.rs")
    )
    checked(
        ("\n".join(probe[1:marker]) + "\n").encode(),
        probe[marker].split()[0],
        "layout source",
    )
    require(
        probe[marker + 1 : -2] == prev["toolchain"][1:8]
        and probe[-2] == f"{OWNER} {SLOT}",
        "layout",
    )
    cells = list(map(json.loads, lines("cases.jsonl")))
    for c in historical:
        if c["case"] in meta["shared"]:
            del c["group"]
            cells.append(c)
    return (
        meta,
        prev,
        cells,
        list(csv.DictReader(lines("workers.csv"))),
        list(csv.DictReader(lines("samples.csv"))),
    )


def schedule(meta):
    for stage, spec in meta["stages"].items():
        for i, order in enumerate(spec["order"], 1):
            for group in order.split():
                for arm in "SX" if i in (1, 4, 5) else "XS":
                    yield stage, f"{group}-{i}{arm}", spec["groups"][group]


def workload(flags):
    opts = dict(t.strip().partition(" ")[::2] for t in flags.split("--")[1:])
    keys = product(*(opts[k].split() for k in ("precision", "shape", "metrics")))
    size = tuple(int(opts[k]) for k in ("rows", "draws", "bootstrap"))
    return [k + size for k in keys], int(opts["repeats"]), "resident" in opts


def eligibility(c):
    """Separate the driver's target-window flag from the X source bound."""
    profile, shape, label, rows, draws, _ = c["case"]
    metrics = METRICS[label.removeprefix("fixed-")]
    require(c["metrics"] == metrics, "metric schedule")
    width = (4 if profile == "fp32" else 8) if RANK in metrics else 0
    width += int(MI in metrics and not label.startswith("fixed-"))
    policy, slots = SWAPS["capacity"](rows, draws, width)
    axis = rows * width
    complete = shape != "missing"
    whole = policy == "whole" and complete
    require(c["axis_bytes"] == axis and c["eligible"] is whole, "target flag")
    usable = []
    if whole and draws > 1:
        spare = LIMITS["LIMIT"] - slots * axis
        n = min(6, max(0, spare - OWNER) // (axis + SLOT))
        usable = [i for i in range(n) if shape != "signal-masked" or i % 2 == 0]
    return dict(
        metrics=metrics,
        family=c["family"],
        window_policy=policy,
        window_slots=slots,
        target_eligible=whole,
        usable_columns=usable,
    )


def check(c):
    _, shape, _, rows, draws, bootstrap = c["case"]
    family = 21 if shape == "signal-default" else 6 if shape.endswith("fixed") else 12
    require(
        c["family"] == family
        and c["counters"] == ([family * draws, family, family] if draws else [0, 0, 0]),
        "family counters",
    )
    oracle = c["oracle"]
    if draws:
        counts = oracle["counts"]
        width = len(c["metrics"])
        require(
            oracle["checked"] == family * width
            and len(counts) == family
            and all(
                len(row) == width
                and all(type(x) is int and 0 <= x <= draws for x in row)
                for row in counts
            ),
            "maxT counts",
        )
        require(("bootstrap" in oracle) == (bootstrap > 1), "bootstrap checks")
    else:
        require(oracle is None, "unexpected oracle")
    # Bias correction can floor fixed-width MI at zero. These records
    # prove equality even under reversal and cannot test target sensitivity.
    size = 4 if c["case"][0] == "fp32" else 8
    if c["case"][2] == "fixed-mi" and rows in (16391, 65537):
        require(
            oracle["maxima"] == sha256(bytes(draws * size)).hexdigest(), "zero null"
        )
    if c["case"][2] == "fixed-mi" and rows == 65537:
        require(
            c["output"] == c["replaced"]
            and c["output"][0] == sha256(bytes(family * size)).hexdigest()
            and oracle["counts"] == [[draws]] * family,
            "degenerate MI control",
        )
    else:
        require(
            all(c["output"][j] != c["replaced"][j] for j in (0, 1)), "target change"
        )
    if shape.startswith("signal-"):
        sig = c["signal"]
        missing = [0] * 6
        if shape == "signal-masked":
            for col, start, step in [(1, 0, 17), (3, 1, 31), (5, 3, 43)]:
                missing[col] = len(range(start, rows, step))

        def scalar(x):
            return (
                struct.unpack("f", struct.pack("f", x))[0]
                if c["case"][0] == "fp32"
                else x
            )

        require(
            sig["missing"] == missing
            and sig["metric_ids"] == [1, 2, 3, 4]
            and sig["anchor"] == "interaction:0"
            and sig["scores"][0] < -0.95
            and sig["p_limit"] == scalar(0.05)
            and sig["std_limit"] == scalar(0.1)
            and sig["p_values"] == ([scalar(1 / (draws + 1))] * 4 if draws else [])
            and sig["detected"] is (draws != 1),
            "signal decision",
        )
    return eligibility(c)


def reconstruct(meta, prev, w, c, sample, repeats, resident):
    worker = w["worker"]
    require(
        sample["worker"] == worker and sample["case"] == "/".join(c["case"][:3]),
        "sample order",
    )
    nums = {
        k: int(v)
        for k, v in sample.items()
        if k not in ("worker", "case", "ns", "resident_ns") and v
    }
    ns = list(map(int, sample["ns"].split()))
    require(
        len(ns) == repeats and bool(sample["resident_ns"]) == resident,
        "timing schedule",
    )
    require(nums["peak_kib"] <= int(w["maxrss_kib"]), "process RSS")
    r = dict(
        meta["arms"][worker[-1]],
        **meta["env"],
        pid=int(w["pid"]),
        reverse=int(worker[-2]) % 2 == 0,
        ns=ns,
        warm_median_ns=median(ns),
    )
    r.update(c)
    del r["tree"]
    if worker.startswith("par-"):
        r.update(cpu=[2, 3, 4, 5], rayon="4")
    if "signal" not in c:
        del r["openblas"], r["polars"]
    if resident:
        r["resident"] = dict(
            case=c["case"],
            output=c["output"],
            first_ns=nums.pop("resident_first_ns"),
            ns=list(map(int, sample["resident_ns"].split())),
            after_mutation_ns=nums.pop("after_mutation_ns"),
        )
    r.update(nums)
    record = {k: r[k] for k in prev["fields"] if k in r}
    require(record == r, "record fields")
    _, times = SWAPS["unpack"](record)
    if "signal" in c:
        return LIMITS["encode"](record), times
    return (json.dumps(record, allow_nan=False) + "\n").encode(), times


def wrapper(w, resources, basename, clock, guard, samples):
    def snapshot(tag):
        def val(k):
            return w[f"{tag}_{k}"]

        return dict(
            ts=val("ts"),
            free=float(val("free")),
            soft=140.518,
            hard=93.679,
            ram=float(val("ram")),
            swap=float(val("swap")),
            load=float(val("load")),
            psi=val("psi"),
            amd_busy=val("amd_busy"),
            cuda=val("cuda"),
            compute=[],
            name="column-" + w["worker"],
        )

    peak, mem, deadline = map(float, resources)
    before = dict(snapshot("before"), event="start", peak=peak, mem=mem)
    after = dict(
        snapshot("after"),
        event="finish",
        elapsed=float(w["elapsed"]),
        minram=float(w["minram"]),
        mindisk=float(w["mindisk"]),
        reason=None,
        rc=int(w["rc"]),
    )
    require(
        before["ts"][:19]
        <= w["start_utc"][:19]
        <= w["finish_utc"][:19]
        <= after["ts"][:19]
        and before["free"] - peak > before["soft"]
        and before["ram"] - mem >= 3
        and float(before["psi"].split("=")[1]) < 2
        and 0 < after["elapsed"] < deadline
        and after["rc"] == 0,
        "guard",
    )
    events = [before, *(x for x in samples if x["name"] == before["name"]), after]
    require(
        after["minram"] == min(x["ram"] for x in events)
        and after["mindisk"] == min(x["free"] for x in events)
        and all(
            x["event"] == "sample"
            and x["ram"] >= 2
            and x["swap"] <= before["swap"] + 1
            and x["free"] > before["soft"]
            for x in events[1:-1]
        ),
        "guard samples",
    )
    guard.extend((json.dumps(x) + "\n").encode() for x in events)
    lines = [
        repr(before),
        "$CHECKOUT/tests/release_measure/time_draw_axes.py: OK",
        f"dist/{basename}: OK",
        w["start_utc"],
        w["finish_utc"],
        clock.decode().strip(),
        repr(after),
    ]
    return ("\n".join(lines) + "\n").encode()


def summarize(group, case, values, single, eligibility):
    result = dict(group=group, case=case, **eligibility)
    for k in values[1, "S"]:
        if not single and k.endswith("_kib"):
            continue
        n = len(values) // 2
        a, b = ([values[i, arm][k] for i in range(1, n + 1)] for arm in "SX")
        ratios = [x / y for x, y in zip(a, b)]
        item = dict(
            S=median(a),
            X=median(b),
            ratio=median(a) / median(b),
            paired=ratios,
            paired_median=median(ratios),
            wins=sum(r > 1 for r in ratios),
        )
        if k == "warm_ns":
            item["omit_round"] = [
                median(a[:i] + a[i + 1 :]) / median(b[:i] + b[i + 1 :])
                for i in range(n)
            ]
        result[k] = item
    return result


def recover(meta, prev, cells, workers, samples):
    require(len({w["pid"] for w in workers}) == len(workers), "worker identity")
    cases = {tuple(c["case"]): c for c in cells}
    require(len(cases) == len(cells), "duplicate proof")
    proofs = {key: check(c) for key, c in cases.items()}
    files, clocks, logs, groups, values = {}, {}, {}, {}, {}
    cursor = iter(samples)
    guard = []
    last = ""
    # One plan ran entirely between a matched pair from another. Validate
    # each plan in order, but recover hashes over the real launch order.
    plans = {name: (stage, flags) for stage, name, flags in schedule(meta)}
    require(set(plans) == {w["worker"] for w in workers}, "schedule")
    for stage in meta["stages"]:
        planned = [name for name, (tag, _) in plans.items() if tag == stage]
        require(
            planned == [w["worker"] for w in workers if w["worker"] in planned],
            "schedule",
        )
    for w in workers:
        name = w["worker"]
        stage, flags = plans[name]
        require(name not in files and int(w["pid"]) > 0, "schedule")
        require(last < w["start_utc"] < w["finish_utc"], "chronology")
        last = w["finish_utc"]
        group, code = name.split("-")
        keys, repeats, resident = workload(flags)
        groups[group] = keys
        chunks = []
        for key in keys[::-1] if int(code[0]) % 2 == 0 else keys:
            chunk, times = reconstruct(
                meta, prev, w, cases[key], next(cursor), repeats, resident
            )
            chunks.append(chunk)
            values.setdefault((group, key), {})[int(code[0]), code[1]] = times
        files[name] = checked(b"".join(chunks), w["sha256"], name)
        clocks[name] = (" ".join(w[k] for k in LIMITS["PROCESS"]) + "\n").encode()
        logs[name] = wrapper(
            w,
            meta["stages"][stage]["resources"],
            prev["wheel_basename"],
            clocks[name],
            guard,
            meta["guard_samples"],
        )
    require(
        next(cursor, None) is None and {key for _, key in values} == set(cases),
        "coverage",
    )
    for name, streams in (("workers", files), ("time", clocks), ("portable", logs)):
        checked(b"".join(streams.values()), meta["sha256"][name], name)
    budget = checked(b"".join(guard), meta["sha256"]["budget"], "budget")
    report = [
        summarize(g, k, values[g, k], len(keys) == 1, proofs[k])
        for g, keys in groups.items()
        for k in keys
    ]
    return files, clocks, logs, budget, report


def table_row(r):
    w = r["warm_ns"]
    case = " ".join(r["case"][:3]).replace("signal-", "")
    ratios = " | ".join(
        f"{r[k]['ratio']:.3f}" for k in ("eager_ns", "first_ns", "after_replace_ns")
    )
    return (
        f"| {r['group']} | {case} | {len(r['usable_columns'])} | "
        f"{w['S'] / 1e6:.4f} | {w['X'] / 1e6:.4f} | {w['ratio']:.3f} | "
        f"{w['paired_median']:.3f} | {w['wins']}/{len(w['paired'])} | {ratios} |"
    )


def streams(files, clocks, logs):
    for name, blob in files.items():
        group, stem = name.split("-")
        yield f"draw-columns/{group}/{stem}.jsonl", blob
        yield f"draw-columns/{group}/{stem}.time", clocks[name]
        yield f"column-{name}.log", logs[name]


def compare(root, meta, files, clocks, logs):
    require(
        len(list((root / "draw-columns").glob("*/*.jsonl"))) == len(files)
        and len(list((root / "draw-columns").glob("*/*.time"))) == len(clocks),
        "stream count",
    )
    raw = sha256()
    for path, blob in streams(files, clocks, logs):
        incoming = (root / path).read_bytes()
        if path.endswith(".log"):
            raw.update(incoming)
            if incoming != blob:
                line = incoming.splitlines()[1]
                incoming = incoming.replace(
                    line.split(b"/tests/release_measure/")[0], b"$CHECKOUT"
                )
        require(incoming == blob, path)
    require(
        raw.hexdigest() in {meta["sha256"][k] for k in ("logs", "portable")},
        "guard log digest",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original-checkout",
        help="supply the historical driver checkout prefix for exact local wrapper restoration",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--budget", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--schedule", action="store_true")
    mode.add_argument("--check-raw", type=Path)
    mode.add_argument("--restore", type=Path)
    args = parser.parse_args()
    if args.original_checkout and not args.restore:
        parser.error("--original-checkout requires --restore")
    data = load()
    files, clocks, logs, budget, report = recover(*data)
    if args.original_checkout:
        logs = {
            name: log.replace(b"$CHECKOUT", args.original_checkout.encode())
            for name, log in logs.items()
        }
        checked(
            b"".join(logs.values()), data[0]["sha256"]["logs"], "original wrapper logs"
        )
    if args.budget:
        import sys

        sys.stdout.buffer.write(budget)
    elif args.summary:
        print(json.dumps(report, indent=2))
    elif args.schedule:
        plans = {name: (stage, flags) for stage, name, flags in schedule(data[0])}
        for w in data[3]:
            name = w["worker"]
            stage, flags = plans[name]
            reverse = "--reverse " if int(name[-2]) % 2 == 0 else ""
            print(stage, name, 4 if name.startswith("par-") else 2, reverse + flags)
    elif args.restore or args.check_raw:
        if args.restore:
            args.restore.mkdir()
            for rel, blob in streams(files, clocks, logs):
                path = args.restore / rel
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as out:
                    out.write(blob)
        compare(args.restore or args.check_raw, data[0], files, clocks, logs)
        print(f"{len(files)} workers, time files and wrapper logs verified")
    else:
        for r in report:
            print(table_row(r))


if __name__ == "__main__":
    main()
