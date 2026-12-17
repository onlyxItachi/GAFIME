"""CPU replay of archived warp counts. Pass the historical tie CSV as the only input."""

import csv
import hashlib
import math
import sys
from pathlib import Path

from test_permutation_pearson_oracle import CASES, fma, one_hot_case, probe, tree_dot


def model(n, threads=256, op=fma, refresh=False):
    k = n // 3
    x = [float(i == 0) - 1 / n for i in range(n)]
    y = [float(i < k) - k / n for i in range(n)]

    def dot(a, b):
        return tree_dot(a, b, threads, op)

    xx, yy = dot(x, x), dot(y, y)
    threshold = dot(x, y) / math.sqrt(xx * yy)
    hits, diagnostic = 0, {}
    for j in range(15):
        order = probe.cuda_order(n, j)
        z = [y[i] for i in order]
        den = math.sqrt(xx * (dot(z, z) if refresh else yy))
        score = abs(dot(x, z) / den)
        hits += score >= threshold
        if order[0] < k:
            diagnostic[j] = (score - threshold) / math.ulp(threshold)
    if n == 517 and threads == 256 and op is fma and not refresh:
        print(
            "517 threshold", threshold.hex(), "tie indices and ulp deltas", diagnostic
        )
    return hits


def compare(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "deafc5598110b26d6672dcebcabda3a8517a9b54483073c039b7c6007521c581":
        raise ValueError("Unexpected historical input")
    with path.open(newline="") as stream:
        history = {(int(r["rows"]), r["route"]): r for r in csv.DictReader(stream)}
    if set(history) != {(n, route) for n, *_ in CASES for route in ("warp", "dmma")}:
        raise ValueError("Unexpected historical shape")
    print(
        "n ideal recorded_warp recorded_dmma model_256_fma model_256_split",
        "model_128_fma model_256_refresh replay_nulls replay_cells",
    )
    replayed = cells = 0
    for n, *_ in CASES:
        exact, warp, cached, count, calls = one_hot_case(n)
        recorded = []
        for route in ("warp", "dmma"):
            row = history[n, route]
            hits = list(map(int, row["actual_hits"].split("|")))
            if row["oracle_hits"] != f"15|{exact}|{exact}" or hits != [
                15,
                hits[1],
                hits[1],
            ]:
                raise ValueError("Disagreement with independent ideal counts or sign")
            recorded.append(hits[1])
        if warp != recorded[0] or model(n) != cached:
            raise ValueError("Modeled count mismatch")
        print(
            n,
            exact,
            *recorded,
            cached,
            model(n, op=lambda a, b, c: a * b + c),
            model(n, 128),
            model(n, refresh=True),
            count,
            calls,
        )
        replayed += count
        cells += calls
    print(
        "Totals",
        150 - replayed,
        "certified nulls,",
        replayed,
        "replayed nulls,",
        cells,
        "replayed cells",
    )
    print(
        "Additional control n=15, ideal / cached / refreshed",
        one_hot_case(15)[0],
        model(15),
        model(15, refresh=True),
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
