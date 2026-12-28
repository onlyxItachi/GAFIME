"""Reconstruct and independently aggregate the archived Core draw measurements."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import sys

HERE = Path(__file__).resolve().parent
RECEIPT = "1f6b0a52258847fb19a2a90d58e5ff725522c72a3a6402dbba090eb1bffc1888"
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
# Each group lists the forward order, even when the worker ran in reverse.
# Profile, rows, permutations, bootstrap repeats, timing samples, shape/metrics.
GROUPS = {
    "sm": ("mixed", 1025, 25, 3, 3, ("default", "screen", "fixed", "masked")),
    "no": ("mixed", 1025, 0, 3, 3, ("screen", "fixed")),
    "ctl": ("fp32", 1025, 25, 1, 3, ("fixed-mi", "pearson")),
    "lg": ("mixed", 16387, 25, 3, 3, ("default",)),
    "lo": ("mixed", 74565, 25, 1, 1, ("fixed",)),
    "hi": ("mixed", 74566, 25, 1, 1, ("fixed",)),
}
ARMS = "ABCD"
METRICS = ["pearson", "spearman", "mutual_info", "r2"]

PROCESS = "wall_s user_s system_s maxrss_kib involuntary voluntary".split()
CLOCKS = "eager_ns compile_ns first_ns replace_ns after_replace_ns".split()
RESIDENT = (
    "resident_first_ns resident_ns1 resident_ns2 resident_ns3 after_mutation_ns".split()
)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def encode(record):
    return (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode()


def checked(data, digest, name):
    require(sha256(data).hexdigest() == digest, f"SHA-256 mismatch for {name}")
    return data


def load(directory=HERE):
    # Normalize checkout line endings to the original Linux capture.
    def read(path):
        return path.read_text(encoding="utf-8").encode()

    meta = json.loads(checked(read(directory / "receipt.json"), RECEIPT, "receipt"))
    digests = meta["sha256"]
    for name, digest in meta["scripts"].items():
        checked(read(HERE.parents[2] / "tests/release_measure" / name), digest, name)

    def table(name):
        data = checked(read(directory / name), digests[name], name)
        return list(csv.DictReader(io.StringIO(data.decode("ascii")), strict=True))

    cases = checked(read(directory / "cases.jsonl"), digests["cases.jsonl"], "cases")
    rows = [json.loads(line) for line in cases.splitlines()]
    require(b"".join(map(encode, rows)) == cases, "noncanonical cases")
    return meta, rows, table("workers.csv"), table("samples.csv")


def schedule():
    blocks = [(g, i) for g in ("sm", "no", "ctl", "lg") for i in range(4)]
    for i, bands in enumerate((("lo", "hi"), ("hi", "lo"), ("hi", "lo"), ("lo", "hi"))):
        blocks.extend((g, i) for g in bands)
    return [f"{g}-{i + 1}{arm}" for g, i in blocks for arm in ORDER[i]]


def check_cases(meta, rows):
    require(meta["fixture_seed"] == 201, "wrong input seed")
    env = meta["env"]
    require(
        env["runner"] == meta["scripts"]["time_draw_axes.py"]
        and env["helper"] == meta["scripts"]["time_core_statistics.py"]
        and env["cpu"] == [2, 3]
        and env["rayon"] == "2"
        and env["cache_size"] == env["openblas"] == env["polars"] == "1",
        "worker environment",
    )
    require(list(meta["arms"]) == list(ARMS), "missing arm")
    for key in ("source", "tree", "wheel", "extension"):
        values = {a[key] for a in meta["arms"].values()}
        size = 40 if key in ("source", "tree") else 64
        require(
            len(values) == 4
            and all(re.fullmatch("[0-9a-f]{%d}" % size, v) for v in values),
            key,
        )
    require(len(rows) == sum(len(g[-1]) for g in GROUPS.values()), "case coverage")
    cells = {g: [] for g in GROUPS}
    it = iter(rows)
    for group, (profile, n, draws, bootstrap, _, labels) in GROUPS.items():
        for label in labels:
            item = next(it)
            shape, metric = ("fixed", label) if group == "ctl" else (label, "default")
            case = [profile, "signal-" + shape, metric, n, draws, bootstrap]
            require(item["group"] == group and item["case"] == case, "case order")
            cells[group].append(item)
            ids = {"fixed-mi": [3], "pearson": [1], "default": [1, 2, 3, 4]}[metric]
            family = {"default": 21, "fixed": 6, "screen": 12, "masked": 12}[shape]
            width = len(ids)
            payload = n * 9 if metric == "default" else 0
            eligible = 0 < payload * min(draws, 32) <= 16 * 1024**2
            require(
                item["axis_bytes"] == payload and item["eligible"] is eligible,
                "axis budget",
            )
            require(
                item["family"] == family
                and item["counters"] == [draws * family, family, family],
                "counters",
            )
            for key, length in (("inputs", 2), ("output", 3), ("replaced", 3)):
                require(
                    len(item[key]) == length
                    and all(re.fullmatch("[0-9a-f]{64}", v) for v in item[key]),
                    key,
                )
            require(item["replaced"][:2] != item["output"][:2], "unchanged replacement")
            sig = item["signal"]
            budget = sig["budget"]
            require(
                budget["max_comb_size"] == (1 if shape == "fixed" else 2)
                and budget["max_combinations_per_k"] == 5000
                and budget["top_features_for_higher_k"]
                == (4 if shape in ("screen", "masked") else 50)
                and budget["keep_in_vram"] is True,
                "family budget",
            )
            require(
                item["metrics"] == [METRICS[j - 1] for j in ids]
                and sig["metric_ids"] == ids,
                "metric order",
            )
            require(
                sig["seed"] == 7
                and sig["mi_bins"] == 96
                and sig["top_n"] == 50
                and sig["fixed_mi"] is (metric == "fixed-mi"),
                "signal settings",
            )
            require(
                sig["missing"]
                == ([0, 61, 0, 34, 0, 24] if shape == "masked" else [0] * 6),
                "missing rows",
            )
            require(
                sig["anchor"] == "interaction:0"
                and len(sig["scores"]) == width
                and all(math.isfinite(v) for v in sig["scores"])
                and (1 not in ids or sig["scores"][0] < -0.95),
                "anchor",
            )
            require(sig["detected"] is True, "decision")

            def lane(v):
                return (
                    struct.unpack("!f", struct.pack("!f", v))[0]
                    if profile == "fp32"
                    else v
                )

            require(
                (sig["p_limit"], sig["std_limit"]) == (lane(0.05), lane(0.1)),
                "thresholds",
            )
            oracle = item["oracle"]
            expected = {"maxima", "counts", "checked"} if draws else set()
            if bootstrap > 1:
                expected.add("bootstrap")
            require(set(oracle) == expected, "oracle fields")
            if draws:
                counts = oracle["counts"]
                require(
                    len(counts) == family
                    and all(
                        len(row) == width
                        and all(type(k) is int and 0 <= k <= draws for k in row)
                        for row in counts
                    ),
                    "maxT counts",
                )
                require(
                    oracle["checked"] == family * width
                    and re.fullmatch("[0-9a-f]{64}", oracle["maxima"]),
                    "maxT coverage",
                )
                require(counts[0] == [0] * width, "anchor counts")
            require(
                sig["p_values"] == ([lane(1 / (1 + draws))] * width if draws else []),
                "anchor p-values",
            )
            if bootstrap > 1:
                boot = oracle["bootstrap"]
                require(
                    boot["checked"] == bootstrap * family * width
                    and re.fullmatch("[0-9a-f]{64}", boot["samples"]),
                    "bootstrap coverage",
                )
    return cells


def original(meta, worker, cell, row):
    name = worker["worker"]
    group, key = name.split("-")
    count = GROUPS[group][4]
    require(
        row["worker"] == name and row["case"] == "/".join(cell["case"][1:3]),
        "sample order",
    )
    expected = [*CLOCKS, "pre_oracle_kib", "peak_kib", "ns1"]
    if count == 3:
        expected.extend(["ns2", "ns3", *RESIDENT])
    fields = {
        k: int(v) for k, v in row.items() if k not in ("worker", "case") and v != ""
    }
    require(set(fields) == set(expected) and min(fields.values()) > 0, "timing fields")
    require(
        fields["pre_oracle_kib"] <= fields["peak_kib"] <= int(worker["maxrss_kib"]),
        "RSS",
    )
    samples = [fields[f"ns{i + 1}"] for i in range(count)]
    arm = meta["arms"][key[1]]
    env = meta["env"]
    fields.update(cell, **env, **arm)
    fields.update(
        pid=int(worker["pid"]),
        reverse=int(key[0]) % 2 == 0,
        ns=samples,
        warm_median_ns=median(samples),
    )
    if count == 3:
        fields["resident"] = dict(
            case=cell["case"],
            output=cell["output"],
            first_ns=fields["resident_first_ns"],
            ns=[fields[f"resident_ns{i}"] for i in (1, 2, 3)],
            after_mutation_ns=fields["after_mutation_ns"],
        )
    return {k: fields[k] for k in meta["field_order"] if k != "resident" or count == 3}


def process_clocks(record, single_case):
    timings = {k: record[k] for k in CLOCKS}
    timings["warm_ns"] = median(record["ns"])
    if single_case:
        timings["peak_kib"] = record["peak_kib"]
        timings["pre_oracle_kib"] = record["pre_oracle_kib"]
    if "resident" in record:
        r = record["resident"]
        timings.update(
            resident_ns=median(r["ns"]),
            resident_first_ns=r["first_ns"],
            after_mutation_ns=r["after_mutation_ns"],
        )
    return timings


def summarize(meta, group, cells, records, rounds):
    # Recompute both historical outputs without calling compare_draw_axes.
    results = []
    for cell in cells:
        by_arm = {arm: [] for arm in ARMS}
        for i in rounds:
            for arm in ARMS:
                worker = records[f"{group}-{i}{arm}"]
                (record,) = (r for r in worker if r["case"] == cell["case"])
                by_arm[arm].append(process_clocks(record, len(worker) == 1))
        signal = cell["signal"]
        result = dict(
            case=cell["case"],
            family=cell["family"],
            eligible=cell["eligible"],
            repeats=GROUPS[group][4],
            signal={
                k: signal[k]
                for k in (
                    "metric_ids",
                    "anchor",
                    "p_values",
                    "p_limit",
                    "std_limit",
                    "detected",
                )
            },
        )
        for key in by_arm["A"][0]:
            samples = {a: [row[key] for row in by_arm[a]] for a in ARMS}
            medians = {a: median(values) for a, values in samples.items()}
            result[key] = list(medians.values())
            if key in ("warm_ns", "resident_ns"):
                pairs = {}
                for a, b in ("AB", "AC", "BD", "CD", "AD"):
                    wins = sum(
                        bv < av for av, bv in zip(samples[a], samples[b], strict=True)
                    )
                    pairs[f"{a}/{b}"] = [round(medians[a] / medians[b], 5), wins]
                result[key.removesuffix("_ns") + "_comparisons"] = pairs
        results.append(result)
    env = meta["env"]
    ids = {
        a: {k: build[k] for k in ("source", "wheel", "extension")}
        for a, build in meta["arms"].items()
    }
    return dict(
        rounds=rounds,
        arms=ids,
        env={k: env[k] for k in ("cpu", "python", "numpy", "rayon", "cache_size")},
        runner=env["runner"],
        helper=env["helper"],
        results=results,
    )


def recover(meta, rows, workers, samples):
    cells = check_cases(meta, rows)
    require([r["worker"] for r in workers] == schedule(), "worker schedule")
    require(len(samples) == 16 * len(rows), "sample count")
    require(len({int(w["pid"]) for w in workers}) == len(workers), "repeated PID")
    records, files, times, summaries = {}, {}, {}, {}
    it = iter(samples)
    previous = None
    for w in workers:
        name = w["worker"]
        group, key = name.split("-")
        require(w["rc"] == "0" and int(w["pid"]) > 0, "unsuccessful worker")
        start, finish = (
            datetime.fromisoformat(w[k]) for k in ("start_utc", "finish_utc")
        )
        require(
            (previous is None or previous <= start) and start < finish,
            "launch chronology",
        )
        previous = finish
        require(
            all(
                math.isfinite(float(w[k])) and float(w[k]) >= 0
                for k in PROCESS + ["load1", "guard_s", "min_available_gib"]
            ),
            "invalid process clocks",
        )
        times[name] = (" ".join(w[k] for k in PROCESS) + "\n").encode()
        ordered = cells[group][::-1] if int(key[0]) % 2 == 0 else cells[group]
        body = [original(meta, w, c, next(it)) for c in ordered]
        records[name] = body
        files[name] = checked(b"".join(map(encode, body)), w["sha256"], name)
    for mode, streams in (("chronological", files), ("time", times)):
        checked(b"".join(streams.values()), meta["sha256"][mode], mode)
    for group in GROUPS:
        for tag, rounds in (("first", [1]), ("all", [1, 2, 3, 4])):
            report = summarize(meta, group, cells[group], records, rounds)
            checked(
                encode(report), meta["summaries"][group][tag], f"{group}/{tag}.json"
            )
            summaries[group, tag] = report
    return files, times, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--worker",
        choices=schedule(),
        metavar="GROUP-ROUNDARM",
        help="one original JSONL file, e.g. sm-2C",
    )
    mode.add_argument(
        "--time",
        choices=schedule(),
        metavar="GROUP-ROUNDARM",
        help="the corresponding process time line",
    )
    mode.add_argument("--summary", choices=GROUPS, help="recover all.json")
    mode.add_argument("--first", choices=GROUPS, help="recover first.json")
    mode.add_argument(
        "--chronological", action="store_true", help="all JSONL files in launch order"
    )
    args = parser.parse_args()
    files, times, reports = recover(*load())
    if args.worker:
        sys.stdout.buffer.write(files[args.worker])
    elif args.time:
        sys.stdout.buffer.write(times[args.time])
    elif args.summary or args.first:
        sys.stdout.buffer.write(
            encode(
                reports[args.summary or args.first, "all" if args.summary else "first"]
            )
        )
    elif args.chronological:
        sys.stdout.buffer.write(b"".join(files.values()))
    else:
        print("Group, case, warm ms in A B C D order, A/D ratio and D wins")
        for group in GROUPS:
            for r in reports[group, "all"]["results"]:
                print(
                    group,
                    *r["case"][1:3],
                    *[f"{t / 1e6:.3f}" for t in r["warm_ns"]],
                    *r["warm_comparisons"]["A/D"],
                )


if __name__ == "__main__":
    main()
