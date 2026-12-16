"""Check balanced compact MI ablations and report matched medians in µs."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

ROUTES = ("scalar", "bmma", "xor_bmma", "xor_popc", "striped", "grouped")
SHAPES = ((1048583, 8, 4), (131083, 1, 64), (1048583, 8, 64))


def summarize(path: Path) -> None:
    n = len(ROUTES)
    expected = set(
        product(
            ("forward", "reverse"),
            ("uniform", "skew"),
            SHAPES,
            ("count", "score", "reuse"),
            range(n),
            range(n),
        )
    )
    samples = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for i, row in enumerate(csv.DictReader(source), 2):
            shape = tuple(int(row[k]) for k in ("rows", "candidates", "shards"))
            sample, pos = int(row["sample"]), int(row["position"])
            key = (row["process"], row["input"], shape, row["scope"], sample, pos)
            if key not in expected:
                raise ValueError(f"unexpected or duplicate sample on line {i}")
            expected.remove(key)
            rotated = (sample + pos) % n
            index = rotated if key[0] == "forward" else n - 1 - rotated
            if row["route"] != ROUTES[index] or row["iterations"] != "8":
                raise ValueError(f"unexpected timing order or batch on line {i}")
            for field in ("event_ms", "wall_ms"):
                value = float(row[field])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"invalid timing on line {i}")
                samples[field, key[1:4], index].append(value * 1000)
    if expected:
        raise ValueError(f"{len(expected)} samples missing")

    print("time,distribution,rows,candidates,shards,scope," + ",".join(ROUTES))
    for field, inputs, shape, scope in product(
        ("wall_ms", "event_ms"),
        ("uniform", "skew"),
        SHAPES,
        ("count", "score", "reuse"),
    ):
        medians = [
            median(samples[field, (inputs, shape, scope), route]) for route in range(n)
        ]
        print(
            field.replace("_ms", "_us"),
            inputs,
            *shape,
            scope,
            *(f"{value:.3f}" for value in medians),
            sep=",",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    summarize(parser.parse_args().samples)
