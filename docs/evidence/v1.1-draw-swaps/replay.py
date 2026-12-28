"""Replay the installed Core target-order comparison with the standard library."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
import struct
from statistics import median

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "v1.1-draw-limits"
MEASURE = HERE.parents[2] / "tests/release_measure"
RECEIPT = "e98886eb132fb487e2ac31f10988f55d2802d1212b389ab47e56259504a7f880"
LIMITS = runpy.run_path(str(PREVIOUS / "replay.py"))
capacity, checked = LIMITS["capacity"], LIMITS["checked"]
VERIFY = runpy.run_path(str(MEASURE / "compare_draw_axes.py"))
require, unpack = VERIFY["require"], VERIFY["unpack"]


def read(path, digest):
    # Match the original Linux LF bytes on autocrlf checkouts.
    return checked(path.read_text(encoding="utf-8").encode(), digest, path.name)


def load():
    meta = json.loads(read(HERE / "receipt.json", RECEIPT))
    sums = meta["sha256"]
    read(MEASURE / "compare_draw_axes.py", sums["verifier"])
    for key, path in (
        ("runner", "time_draw_axes.py"),
        ("helper", "time_core_statistics.py"),
    ):
        script = read(MEASURE / path, meta["env"][key])
        # This private copy of the verifier otherwise hashes platform line endings.
        VERIFY["SCRIPTS"][key] = sha256(script).hexdigest()

    def lines(name):
        return read(HERE / name, sums[name]).decode("ascii").splitlines()

    cells = list(map(json.loads, lines("cases.jsonl")))
    for line in read(PREVIOUS / "cases.jsonl", sums["shared"]).splitlines():
        c = json.loads(line)
        if c["group"] in meta["shared"]:
            c["group"] = meta["shared"][c["group"]]
            cells.append(c)
    return (
        meta,
        cells,
        list(csv.DictReader(lines("workers.csv"))),
        list(csv.DictReader(lines("samples.csv"))),
    )


def schedule(meta):
    for i, order in enumerate(meta["order"], 1):
        for group in order.split():
            g = meta["groups"][group]
            flags = (
                ("--reverse " if i % 2 == 0 else "")
                + f"--precision {g['precision']} --rows {g['rows']} --shape {g['shape']} "
                + f"--metrics {g['metrics']} --draws {g['draws']} --bootstrap 1 --repeats 3"
                + (" --resident" if group == "replace" else "")
            )
            for arm in "LS" if i in (1, 4) else "SL":
                yield f"{group}-{i}{arm}", flags


def check_cell(c):
    profile, shape, metric, rows, draws, _ = c["case"]
    family = 6 if shape.endswith("fixed") else 12
    width = len(c["metrics"])
    size = (4 if profile == "fp32" else 8) if "spearman" in c["metrics"] else 0
    size += int("mutual_info" in c["metrics"] and metric != "fixed-joint")
    policy, _ = capacity(rows, draws, size)
    require(
        c["axis_bytes"] == rows * size and c["eligible"] is (policy == "whole"),
        "historical capacity",
    )
    require(
        c["family"] == family
        and c["counters"] == ([family * draws, family, family] if draws else [0, 0, 0]),
        "family counters",
    )
    require(
        all(c["output"][i] != c["replaced"][i] for i in (0, 1)), "target fingerprints"
    )
    oracle = c["oracle"]
    if draws:
        counts = oracle["counts"]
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
    else:
        require(oracle is None, "unexpected oracle")
    if shape.startswith("signal-"):
        signal = c["signal"]
        require(
            signal["metric_ids"] == [1, 2, 3, 4]
            and signal["detected"] is True
            and signal["anchor"] == "interaction:0"
            and signal["scores"][0] < -0.95,
            "planted signal",
        )
        p = 1 / (draws + 1)
        if profile == "fp32":
            p = struct.unpack("f", struct.pack("f", p))[0]
        require(
            signal["p_values"] == ([p] * 4 if draws else [])
            and (not draws or p <= signal["p_limit"]),
            "anchor probabilities",
        )


def reconstruct(meta, w, c, sample):
    name = w["worker"]
    require(
        sample["worker"] == name and sample["case"] == "/".join(c["case"][:3]),
        "sample order",
    )
    numbers = {
        k: int(v) for k, v in sample.items() if k not in ("worker", "case") and v
    }
    ns = [numbers.pop(k) for k in ("ns1", "ns2", "ns3")]
    require(numbers["peak_kib"] <= int(w["maxrss_kib"]), "process RSS")
    r = dict(
        meta["arms"][name[-1]],
        **meta["env"],
        pid=int(w["pid"]),
        reverse=int(name[-2]) % 2 == 0,
        ns=ns,
        warm_median_ns=median(ns),
    )
    r.update(c)
    del r["tree"], r["group"]
    if "signal" not in c:
        del r["openblas"], r["polars"]
    if name.startswith("replace-"):
        r["resident"] = dict(
            case=c["case"],
            output=c["output"],
            first_ns=numbers.pop("resident_first_ns"),
            ns=[numbers.pop(k) for k in ("r1", "r2", "r3")],
            after_mutation_ns=numbers.pop("after_mutation_ns"),
        )
    r.update(numbers)
    record = {k: r[k] for k in meta["fields"] if k in r}
    require(record == r, "record fields")
    _, times = unpack(record)
    separators = (",", ":") if "signal" in c else None
    return (
        json.dumps(record, allow_nan=False, separators=separators) + "\n"
    ).encode(), times


def summary(c, times, single):
    rows = c["case"][3]
    policy, slots = capacity(rows, c["case"][4], c["axis_bytes"] // rows)
    result = dict(group=c["group"], case=c["case"], policy=policy, slots=slots)
    for key in times[1, "L"]:
        if key.endswith("_kib") and not single:
            continue
        lease, swaps = ([times[i, a][key] for i in range(1, 5)] for a in "LS")
        ratios = [x / y for x, y in zip(lease, swaps)]
        result[key] = dict(
            L=median(lease),
            S=median(swaps),
            ratio=median(lease) / median(swaps),
            paired=ratios,
            paired_median=median(ratios),
            wins=sum(x > y for x, y in zip(lease, swaps)),
        )
        if key == "warm_ns":
            result[key]["omit_round"] = [
                median(lease[:i] + lease[i + 1 :]) / median(swaps[:i] + swaps[i + 1 :])
                for i in range(4)
            ]
    return result


def recover(meta, cells, workers, samples):
    require(len(workers) == len({w["pid"] for w in workers}) == 72, "worker count")
    require(
        [w["worker"] for w in workers] == [k for k, _ in schedule(meta)], "schedule"
    )
    cases = {tuple(c["case"]): c for c in cells}
    require(len(cases) == len(cells) == 30 and len(samples) == 240, "coverage")
    groups = {}
    for group, spec in meta["groups"].items():
        axes = (spec[k].split() for k in ("precision", "shape", "metrics"))
        groups[group] = [
            (*key, spec["rows"], spec["draws"], 1) for key in product(*axes)
        ]
        for case in groups[group]:
            require(cases[case]["group"] == group, "case group")
            check_cell(cases[case])

    cursor = iter(samples)
    values = {case: {} for case in cases}
    files, clocks = {}, {}
    previous = ""
    for w in workers:
        worker = w["worker"]
        group, arm = worker.split("-")
        require(w["rc"] == "0" and int(w["pid"]) > 0, "worker status")
        require(previous < w["start_utc"] < w["finish_utc"], "chronology")
        previous = w["finish_utc"]
        clocks[worker] = (" ".join(w[k] for k in LIMITS["PROCESS"]) + "\n").encode()
        chunks = []
        keys = groups[group]
        for key in keys[::-1] if int(arm[0]) % 2 == 0 else keys:
            chunk, times = reconstruct(meta, w, cases[key], next(cursor))
            chunks.append(chunk)
            values[key][int(arm[0]), arm[1]] = times
        files[worker] = checked(b"".join(chunks), w["sha256"], worker)
    for key, streams in (("chronological", files), ("time", clocks)):
        checked(b"".join(streams.values()), meta["sha256"][key], key)
    report = [
        summary(cases[key], values[key], len(keys) == 1)
        for keys in groups.values()
        for key in keys
    ]
    return files, clocks, report


def table_row(report):
    w = report["warm_ns"]
    case = " ".join(report["case"][:3]).replace("signal-", "")
    ratios = " | ".join(
        f"{report[k]['ratio']:.3f}"
        for k in ("eager_ns", "first_ns", "after_replace_ns")
    )
    return (
        f"| {report['group']} | {case} | {w['L'] / 1e6:.4f} | {w['S'] / 1e6:.4f} | "
        f"{w['ratio']:.3f} | {w['wins']}/4 | {ratios} |"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--schedule", action="store_true")
    mode.add_argument("--check-raw", type=Path)
    mode.add_argument("--restore", type=Path)
    args = parser.parse_args()
    data = load()
    files, clocks, reports = recover(*data)
    if args.summary:
        print(json.dumps(reports, indent=2))
    elif args.schedule:
        for name, flags in schedule(data[0]):
            print(name, flags)
    elif args.restore or args.check_raw:
        root = args.restore or args.check_raw
        if args.restore:
            root.mkdir()
        for ext, streams in (("jsonl", files), ("time", clocks)):
            require(
                args.restore or len(list(root.glob(f"*/*.{ext}"))) == len(streams),
                f"{ext} coverage",
            )
            for worker, content in streams.items():
                group, stem = worker.split("-")
                path = root / group / f"{stem}.{ext}"
                if args.restore:
                    path.parent.mkdir(exist_ok=True)
                    with path.open("xb") as dest:
                        dest.write(content)
                else:
                    require(path.read_bytes() == content, f"{worker}.{ext}")
        print("72 workers and 72 time records verified")
    else:
        for r in reports:
            print(table_row(r))


if __name__ == "__main__":
    main()
