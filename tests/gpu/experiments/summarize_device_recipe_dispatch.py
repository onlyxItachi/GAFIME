"""Validate complete dispatch CSV traces and summarize matched launch batches."""

from __future__ import annotations

import argparse
import csv
from itertools import permutations, product
from math import isfinite
from pathlib import Path
from statistics import median

ARMS = ("original", "shape", "fixed")
ORDERS = tuple(permutations(ARMS)) * 2
CELLS = tuple(product((65_539, 4_194_307), (32, 64), ("square", "softplus")))
HEADER = [
    "bits",
    "operation",
    "rows",
    "launches",
    "round",
    "arm",
    "event_us_per_launch",
]


def load(path: Path) -> dict[tuple[int, int, str], list[dict[str, float]]]:
    with path.open(newline="", encoding="ascii") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path} has no dispatch header")
        cells = {}
        for key in CELLS:
            rows, bits, operator = key
            count = 128 if rows == 65_539 else 8
            cells[key] = []
            for index, order in enumerate(ORDERS):
                samples = {}
                for arm in order:
                    expected = [
                        str(bits),
                        operator,
                        str(rows),
                        str(count),
                        str(index),
                        arm,
                    ]
                    row = next(reader, [])
                    if row[:-1] != expected:
                        raise ValueError(f"{path} expected {expected}, got {row}")
                    duration = float(row[-1])
                    if not isfinite(duration) or duration <= 0:
                        raise ValueError(f"{path} invalid duration {duration}")
                    samples[arm] = duration
                cells[key].append(samples)
        if next(reader, None) is not None:
            raise ValueError(f"{path} contains extra measurements")
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    if len({path.resolve() for path in args.traces}) != len(args.traces):
        parser.error("each trace may be supplied only once")
    # The documented file convention separates architectures. Runtime identity
    # and successful validation still require the corresponding process logs.
    if len({path.stem.partition("-run")[0] for path in args.traces}) > 1:
        parser.error("summarize one <target>-runN.csv series at a time")
    runs = [load(path) for path in args.traces]
    print(
        "| Rows | Bits | Op | Original µs | Shape µs | Fixed µs | O/S | S/F | O/F | O/F by run |"
    )
    print("|---:|---:|:---|---:|---:|---:|---:|---:|---:|:---|")
    for key in CELLS:
        rows, bits, op = key
        samples = [sample for run in runs for sample in run[key]]
        times = [median(s[arm] for s in samples) for arm in ARMS]
        ratios = [
            median(s[left] / s[right] for s in samples)
            for left, right in (
                ("original", "shape"),
                ("shape", "fixed"),
                ("original", "fixed"),
            )
        ]
        by_run = [median(s["original"] / s["fixed"] for s in run[key]) for run in runs]
        values = " | ".join(
            [*(f"{x:.2f}" for x in times), *(f"{x:.3f}" for x in ratios)]
        )
        per_run = ", ".join(f"{x:.3f}" for x in by_run)
        print(f"| {rows:,} | {bits} | {op} | {values} | {per_run} |")


if __name__ == "__main__":
    main()
