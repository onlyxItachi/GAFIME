"""Verify the two-arm Core draw limit archive and recover the installed records."""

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
import sys

HERE = Path(__file__).resolve().parent
RECEIPT = "52f76a45a888ac3e3ba6e13520e9855b76b7d86629714b93fc95ad379e20be1a"
LIMIT = 16 * 1024**2
# Rows, permutation tests, metric schedule, forward case order.
GROUPS = {
    "below": (74565, 25, "default", "fixed"),
    "above": (74566, 25, "default", "fixed"),
    "large": (131079, 25, "default", "fixed"),
    "small": (1025, 25, "default", "screen fixed masked"),
    "none": (1025, 0, "default", "screen fixed"),
    "partial": (74566, 25, "default", "masked"),
    "boundary": (65537, 32, "rank", "fixed"),
    "roll": (65537, 33, "rank", "fixed"),
}
# Keep the actual shuffle independent of any future changes in Python random.
ORDER = (
    "partial large above roll below none boundary small",
    "roll none below above small partial boundary large",
    "below partial roll small above boundary none large",
    "none roll boundary partial below small above large",
)
CLOCKS = "eager_ns compile_ns first_ns replace_ns after_replace_ns".split()
SAMPLES = CLOCKS + "ns1 ns2 ns3 pre_oracle_kib peak_kib".split()
PROCESS = "wall_s user_s system_s maxrss_kib involuntary voluntary".split()
METRICS = ["pearson", "spearman", "mutual_info", "r2"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(row):
    return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()


def checked(data, digest, name):
    require(sha256(data).hexdigest() == digest, f"SHA-256 mismatch for {name}")
    return data


def load():
    # Restore the Linux LF stream on platforms with autocrlf.
    def read(path):
        return path.read_text(encoding="utf-8").encode()

    meta = json.loads(checked(read(HERE / "receipt.json"), RECEIPT, "receipt"))
    for key, filename in (
        ("runner", "time_draw_axes.py"),
        ("helper", "time_core_statistics.py"),
    ):
        checked(
            read(HERE.parents[2] / "tests/release_measure" / filename),
            meta["env"][key],
            filename,
        )

    def data(name):
        return checked(read(HERE / name), meta["sha256"][name], name)

    def table(name):
        return list(
            csv.DictReader(io.StringIO(data(name).decode("ascii")), strict=True)
        )

    raw = data("cases.jsonl")
    cases = [json.loads(line) for line in raw.splitlines()]
    require(b"".join(map(encode, cases)) == raw, "case encoding")
    return meta, cases, table("workers.csv"), table("samples.csv")


def schedule():
    for i, ordered in enumerate(ORDER, 1):
        for group in ordered.split():
            rows, draws, metric, shapes = GROUPS[group]
            flags = (
                ("--reverse " if i % 2 == 0 else "")
                + f"--precision mixed --rows {rows} --shape "
                + " ".join("signal-" + s for s in shapes.split())
                + f" --metrics {metric} --draws {draws} --bootstrap 1 --repeats 3"
            )
            for arm in "DL" if i in (1, 4) else "LD":
                yield f"{group}-{i}{arm}", flags


def capacity(rows, draws, width):
    window = min(draws, 32)
    if rows <= 1 or not width or not window:
        return "off", 0
    slots = min(window, LIMIT // (rows * width))
    return ("whole" if slots == window else "leased" if slots else "local"), slots


def check_cases(meta, cases):
    require(meta["fixture_seed"] == 201 and meta["order_seed"] == 741, "seeds")
    env = meta["env"]
    require(
        env["cpu"] == [2, 3]
        and env["rayon"] == "2"
        and env["cache_size"] == env["polars"] == env["openblas"] == "1",
        "environment",
    )
    require(list(meta["arms"]) == ["D", "L"], "arm order")
    for field in ("source", "tree", "wheel", "extension"):
        ids = {arm[field] for arm in meta["arms"].values()}
        size = 40 if field in ("source", "tree") else 64
        require(
            len(ids) == 2 and all(re.fullmatch("[0-9a-f]{%d}" % size, v) for v in ids),
            field,
        )
    require(
        len(cases) == sum(len(g[3].split()) for g in GROUPS.values()), "case coverage"
    )
    grouped = {group: [] for group in GROUPS}
    items = iter(cases)
    for group, (rows, draws, metric, shapes) in GROUPS.items():
        ids = [2] if metric == "rank" else [1, 2, 3, 4]
        width = len(ids)
        axis = 8 if metric == "rank" else 9
        for shape in shapes.split():
            cell = next(items)
            grouped[group].append(cell)
            case = ["mixed", "signal-" + shape, metric, rows, draws, 1]
            require(cell["group"] == group and cell["case"] == case, "case order")
            policy, _ = capacity(rows, draws, axis)
            require(
                cell["axis_bytes"] == rows * axis
                and cell["eligible"] is (policy == "whole"),
                "historical eligibility",
            )
            family = 6 if shape == "fixed" else 12
            require(
                cell["family"] == family
                and cell["counters"]
                == ([draws * family, family, family] if draws else [0] * 3),
                "cache counters",
            )
            for key, count in (("inputs", 2), ("output", 3), ("replaced", 3)):
                require(
                    len(cell[key]) == count
                    and all(re.fullmatch("[0-9a-f]{64}", v) for v in cell[key]),
                    key,
                )
            require(
                all(a != b for a, b in zip(cell["output"][:2], cell["replaced"][:2])),
                "unchanged target result",
            )
            require(
                cell["output"][2] == cell["replaced"][2] == sha256(b"[]").hexdigest(),
                "warnings",
            )
            sig = cell["signal"]
            require(
                sig["metric_ids"] == ids
                and cell["metrics"] == [METRICS[i - 1] for i in ids],
                "metrics",
            )
            require(
                sig["seed"] == 7
                and sig["mi_bins"] == 96
                and sig["top_n"] == 50
                and sig["fixed_mi"] is False,
                "signal settings",
            )
            b = sig["budget"]
            require(
                b["max_comb_size"] == (1 if family == 6 else 2)
                and b["top_features_for_higher_k"] == (50 if family == 6 else 4)
                and b["max_combinations_per_k"] == 5000
                and b["keep_in_vram"] is True,
                "family budget",
            )
            missing = [0] * 6
            if shape == "masked":
                for col, start, step in ((1, 0, 17), (3, 1, 31), (5, 3, 43)):
                    missing[col] = len(range(start, rows, step))
            require(sig["missing"] == missing, "mask")
            require(
                sig["anchor"] == "interaction:0"
                and len(sig["scores"]) == width
                and all(math.isfinite(s) for s in sig["scores"])
                and sig["scores"][ids.index(2)] < -0.95,
                "planted signal",
            )
            require(
                sig["detected"] is True
                and (sig["p_limit"], sig["std_limit"]) == (0.05, 0.1),
                "decision",
            )
            require(
                sig["p_values"] == ([1 / (draws + 1)] * width if draws else []),
                "anchor probabilities",
            )
            oracle = cell["oracle"]
            if not draws:
                require(oracle is None, "unexpected maxT")
                continue
            require(
                set(oracle) == {"counts", "checked", "maxima"}
                and oracle["checked"] == width * family
                and re.fullmatch("[0-9a-f]{64}", oracle["maxima"]),
                "maxT coverage",
            )
            counts = oracle["counts"]
            require(
                len(counts) == family
                and all(
                    len(row) == width
                    and all(type(v) is int and 0 <= v <= draws for v in row)
                    for row in counts
                ),
                "maxT counts",
            )
            require(
                counts[0] == [0] * width
                and any(v == draws for row in counts for v in row),
                "maxT contrast",
            )
    return grouped


def reconstruct(meta, worker, cell, sample):
    name = worker["worker"]
    require(
        sample["worker"] == name and sample["shape"] == cell["case"][1], "sample order"
    )
    require(
        set(sample) == {"worker", "shape", *SAMPLES}
        and all(sample[k].isdecimal() and int(sample[k]) > 0 for k in SAMPLES),
        "timing fields",
    )
    times = {k: int(sample[k]) for k in SAMPLES}
    require(
        times["pre_oracle_kib"] <= times["peak_kib"] <= int(worker["maxrss_kib"]),
        "RSS bounds",
    )
    ns = [times.pop(k) for k in ("ns1", "ns2", "ns3")]
    result = dict(
        pid=int(worker["pid"]),
        reverse=int(name[-2]) % 2 == 0,
        ns=ns,
        warm_median_ns=median(ns),
    )
    for part in (meta["arms"][name[-1]], meta["env"], cell, times):
        for key, value in part.items():
            if key not in ("tree", "group"):
                require(key not in result, "duplicated field")
                result[key] = value
    order = meta["field_order"]
    require(set(order) == result.keys() and len(order) == len(result), "worker fields")
    return {k: result[k] for k in order}


def recover(meta, cases, workers, samples):
    groups = check_cases(meta, cases)
    require(
        [w["worker"] for w in workers] == [name for name, _ in schedule()],
        "worker schedule",
    )
    require(len({int(w["pid"]) for w in workers}) == len(workers), "duplicate pid")
    require(len(samples) == 8 * len(cases), "sample count")
    it = iter(samples)
    previous = None
    files, clocks, records = {}, {}, {}
    for w in workers:
        name = w["worker"]
        require(w["rc"] == "0" and int(w["pid"]) > 0, "worker status")
        start, end = (datetime.fromisoformat(w[k]) for k in ("start_utc", "finish_utc"))
        require((previous is None or previous <= start) and start < end, "chronology")
        previous = end
        require(
            all(
                math.isfinite(float(w[k])) and float(w[k]) >= 0
                for k in PROCESS + ["guard_s", "load1", "min_available_gib"]
            ),
            "process clocks",
        )
        clocks[name] = (" ".join(w[k] for k in PROCESS) + "\n").encode()
        cells = groups[name.split("-")[0]]
        if int(name[-2]) % 2 == 0:
            cells = cells[::-1]
        lines = [reconstruct(meta, w, c, next(it)) for c in cells]
        files[name] = checked(b"".join(map(encode, lines)), w["sha256"], name)
        for r in lines:
            records[name, r["case"][1]] = r
    for key, streams in (("chronological", files), ("time", clocks)):
        checked(b"".join(streams.values()), meta["sha256"][key], key)
    return files, clocks, [summary(c, records) for c in cases]


def summary(cell, records):
    group = cell["group"]
    _, shape, metric, n, draws, _ = cell["case"]
    policy, slots = capacity(n, draws, 8 if metric == "rank" else 9)
    result = dict(
        group=group,
        case=cell["case"],
        eligible=cell["eligible"],
        policy=policy,
        slots=slots,
        order_payload_bound_bytes=slots * cell["axis_bytes"],
    )
    # RSS is cumulative within a worker. Compare only single-case workers.
    keys = [*CLOCKS, "warm_median_ns"]
    if len(GROUPS[group][3].split()) == 1:
        keys += ["pre_oracle_kib", "peak_kib"]
    for k in keys:
        baseline, candidate = (
            [records[f"{group}-{i}{arm}", shape][k] for i in range(1, 5)]
            for arm in "DL"
        )
        result[k] = dict(
            D=median(baseline),
            L=median(candidate),
            ratio=median(baseline) / median(candidate),
            wins=sum(y < x for x, y in zip(baseline, candidate)),
            paired=[x / y for x, y in zip(baseline, candidate)],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    names = [name for name, _ in schedule()]
    mode.add_argument("--worker", choices=names, metavar="GROUP-ROUNDARM")
    mode.add_argument("--time", choices=names, metavar="GROUP-ROUNDARM")
    mode.add_argument("--chronological", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--schedule", action="store_true")
    mode.add_argument("--check-raw", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    files, clocks, report = recover(*load())
    if args.worker or args.time:
        sys.stdout.buffer.write(
            files[args.worker] if args.worker else clocks[args.time]
        )
    elif args.chronological:
        sys.stdout.buffer.write(b"".join(files.values()))
    elif args.summary:
        print(json.dumps(report, indent=2))
    elif args.schedule:
        for name, flags in schedule():
            print(name, flags)
    elif args.check_raw:
        for ext, streams in (("jsonl", files), ("time", clocks)):
            expected = {
                args.check_raw / group / f"{key}.{ext}": data
                for name, data in streams.items()
                for group, key in [name.split("-")]
            }
            require(
                set(args.check_raw.glob(f"*/*.{ext}")) == set(expected),
                f"{ext} coverage",
            )
            for path, data in expected.items():
                require(path.read_bytes() == data, f"changed {path.name}")
        print("64 matching JSONL and time files each")
    else:
        print("Group shape policy slots D_ms L_ms D/L L_wins")
        for r in report:
            warm = r["warm_median_ns"]
            print(
                r["group"],
                r["case"][1],
                r["policy"],
                r["slots"],
                f"{warm['D'] / 1e6:.4f}",
                f"{warm['L'] / 1e6:.4f}",
                f"{warm['ratio']:.3f}",
                warm["wins"],
            )


if __name__ == "__main__":
    main()
