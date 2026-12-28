"""Check one installed workload across four arms before comparing clocks.

Supply a fresh JSONL file per process in execution order. For a single round
use --round N and four files. For all rounds pass the sixteen files in order
ABDC BCAD CDBA DACB, with --reverse on workers in rounds 2 and 4. These
orders balance first-order carryover. File order and supplied source need
independent launch/build receipts. The hashes bind content across rounds.

The four-element arrays use A baseline, B draw order reuse, C paired gather,
D joined. Each clock is a median of process values. For warm and resident
each process contributes the median of its own post-warmup samples. A/B
above one means B was faster. The second number counts paired process wins
for B. Only single-case files yield process RSS comparisons.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

HEADS = {
    "A": "4c087046a780a9cc8c4ed417f79b52405a7aa1dd",
    "B": "63700aa2de155191008710ef87e6bd0c5e382725",
    "C": "88868ac3d7164b135e37c30b08d87c779715e468",
    "D": "b0e93b0f828b80d5da6d8c0abec17a94beb4632d",
}
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
SCRIPTS = {
    key: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    for key, name in (
        ("runner", "time_draw_axes.py"),
        ("helper", "time_core_statistics.py"),
    )
}
CLOCKS = ("eager_ns", "compile_ns", "first_ns", "replace_ns", "after_replace_ns")
ENV = ("cpu", "python", "numpy", "rayon", "cache_size")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def samples(values):
    require(
        len(values) in (1, 3, 5, 7) and all(type(v) is int and v > 0 for v in values),
        "invalid samples",
    )
    return median(values)


def unpack(record):
    # Everything except the process identity and clocks must match across
    # arms and rounds, including the full oracle and public output digests.
    data = record.copy()
    for key in ("pid", "source", "extension", "wheel", "reverse"):
        del data[key]
    for key, digest in SCRIPTS.items():
        require(data[key] == digest, f"unexpected {key}")
    for key, length in (("inputs", 2), ("output", 3), ("replaced", 3)):
        require(
            len(data[key]) == length
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in data[key]),
            key,
        )
    times = {key: data.pop(key) for key in CLOCKS}
    raw = data.pop("ns")
    data["repeats"] = len(raw)
    times["warm_ns"] = samples(raw)
    require(times["warm_ns"] == data.pop("warm_median_ns"), "wrong median")
    times["peak_kib"] = data.pop("peak_kib")
    if data["case"][1].startswith("signal-"):
        times["pre_oracle_kib"] = data.pop("pre_oracle_kib")
        require(times["pre_oracle_kib"] <= times["peak_kib"], "invalid high water mark")
        signal = data["signal"]
        draws, repeats = data["case"][-2:]
        cells = data["family"] * len(data["metrics"])
        if draws:
            require(data["oracle"]["checked"] == cells, "missing maxT checks")
        if repeats > 1:
            require(
                data["oracle"]["bootstrap"]["checked"] == cells * repeats,
                "missing bootstrap checks",
            )
        require(isinstance(signal["detected"], bool), "missing decision")
    if "resident" in data:
        item = data.pop("resident")
        require(
            item["case"] == data["case"]
            and item["output"] == data["output"]
            and len(item["ns"]) == len(raw),
            "resident mismatch",
        )
        times["resident_ns"] = samples(item["ns"])
        times["resident_first_ns"] = item["first_ns"]
        times["after_mutation_ns"] = item["after_mutation_ns"]
        data["resident"] = True
    require(all(type(v) is int and v > 0 for v in times.values()), "invalid timing")
    return data, times


def compare(streams, rounds):
    require(rounds in ([1], [2], [3], [4], [1, 2, 3, 4]), "invalid rounds")
    require(len(streams) == len(rounds) * 4, "expected four files per round")
    arms, reference, values = {}, {}, {}
    environment = {}
    pids = set()
    for stream, (number, arm) in zip(
        streams, ((n, a) for n in rounds for a in ORDER[n - 1])
    ):
        records = [json.loads(line) for line in stream.splitlines()]
        require(records, "empty worker")
        first = records[0]
        pid = first["pid"]
        require(type(pid) is int and pid > 0 and pid not in pids, "repeated worker")
        pids.add(pid)
        if number % 2 == 0:
            records.reverse()
        cases = [tuple(record["case"]) for record in records]
        require(len(set(cases)) == len(cases), "duplicate case")
        require(
            not reference or cases == list(reference), "case order or coverage changed"
        )
        for case, record in zip(cases, records):
            for key in ENV:
                require(
                    record[key] == environment.setdefault(key, record[key]),
                    f"{key} changed",
                )
            identity = {k: record[k] for k in ("source", "wheel", "extension")}
            require(
                record["pid"] == pid
                and record["reverse"] is (number % 2 == 0)
                and identity["source"] == HEADS[arm]
                and identity == arms.setdefault(arm, identity),
                f"wrong worker or identity for round {number} arm {arm}",
            )
            data, clocks = unpack(record)
            expected = reference.setdefault(case, data)
            for key in expected.keys() | data.keys():
                require(
                    key in expected and key in data and expected[key] == data[key],
                    f"{case}: {key} mismatch",
                )
            values.setdefault(case, {k: [] for k in HEADS})[arm].append(clocks)
    for key in ("wheel", "extension"):
        hashes = {identity[key] for identity in arms.values()}
        require(
            len(hashes) == 4 and all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes),
            f"invalid or repeated {key}",
        )

    results = []
    for case, workers in values.items():
        record = reference[case]
        result = {key: record[key] for key in ("case", "family", "eligible", "repeats")}
        if "signal" in record:
            result["signal"] = {
                key: record["signal"][key]
                for key in (
                    "metric_ids",
                    "anchor",
                    "p_values",
                    "p_limit",
                    "std_limit",
                    "detected",
                )
            }
        for key in workers["A"][0]:
            if key.endswith("_kib") and len(values) != 1:
                continue
            times = {a: [r[key] for r in runs] for a, runs in workers.items()}
            medians = {a: median(ns) for a, ns in times.items()}
            result[key] = list(medians.values())
            if key in ("warm_ns", "resident_ns"):
                result[key[:-3] + "_comparisons"] = {
                    f"{a}/{b}": [
                        round(medians[a] / medians[b], 5),
                        sum(x > y for x, y in zip(times[a], times[b])),
                    ]
                    for a, b in ("AB", "AC", "BD", "CD", "AD")
                }
        results.append(result)
    return dict(
        rounds=rounds,
        arms={k: arms[k] for k in HEADS},
        env=environment,
        **SCRIPTS,
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rounds = [args.round] if args.round else [1, 2, 3, 4]
    result = compare([p.read_text(encoding="utf-8") for p in args.files], rounds)
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
