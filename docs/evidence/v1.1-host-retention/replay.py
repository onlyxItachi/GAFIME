"""Recover the 96 original worker lines and report paired host RSS savings in KiB."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
IDENTITIES = "4db43d2511af2f3a37ea9d525a5ba7c6f7540ab02d5c3100263f13da26c1d738"
RSS = ("before", "compiled", "first", "restored", "closed")
CALLS = "compile first warm0 warm1 warm2 update changed restore restored close".split()
ARMS = ("before", "after")
BLOCKS = range(1, 5)
CELLS = [
    (backend, precision, case)
    for backend in ("cuda", "rocm")
    for case in ("adaptive", "fixed", "bootstrap", "join")
    for precision in (("fp32", "mixed", "fp64") if case == "adaptive" else ("mixed",))
]


def check(ok, what):
    if not ok:
        raise ValueError(what)


def checked(path, digest):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == digest, path.name)
    return data


def check_cases(meta, check_inputs):
    before, after = (meta["builds"][arm] for arm in ARMS)
    for field in ("source", "tree", "wheel", "extension"):
        check(before[field] != after[field], field)
    check(len(meta["cases"]) == len(CELLS), "case count")
    inputs = {}
    for backend, precision, case in CELLS:
        key = "/".join((backend, precision, case))
        work = meta["cases"][key]
        n = 129 if case == "join" else 131079
        size = 8 if precision == "fp64" else 4
        expected = dict(
            backend=backend,
            precision=precision,
            case=case,
            rows=n,
            cols=64,
            x_bytes=n * 64 * size,
            y_bytes=n * size,
            permutations=3,
            screen={"fixed": 0, "join": 32}.get(case, 4),
            tested=520 if case == "join" else 6,
            repeats=3 if case in ("bootstrap", "join") else 1,
        )
        check(expected.items() <= work.items(), key)
        check(work["original"] != work["changed"], "target update")
        check(inputs.setdefault((n, size), work["inputs"]) == work["inputs"], "inputs")
    if check_inputs:
        for (n, size), digests in inputs.items():
            check(input_hashes(n, size) == digests, "generated inputs")


def input_hashes(n, size):
    import numpy as np

    # Preserve the single seeded draw. Convert in slices to bound host memory.
    raw = np.random.default_rng(1201).integers(-64, 65, (n, 64), dtype=np.int16)
    hashes = [sha256() for _ in range(3)]
    for i in range(0, n, 1024):
        x = raw[i : i + 1024].astype(f"<f{size}")
        x /= 32
        for h, v in zip(
            hashes,
            (x, x[:, 0] + x[:, 1] * x[:, 2], x[:, 3] - x[:, 4] * x[:, 5]),
            strict=True,
        ):
            h.update(v)
    return [h.hexdigest() for h in hashes]


def restore(meta, pairs, workers):
    """Re-expand common work fields in original key order, checking each line."""
    check(len(pairs) == 48 and len(workers) == 96, "record count")
    pending = {(cell, block) for cell in CELLS for block in BLOCKS}
    plans = [[], []]
    lines = []
    values = {}
    previous = 0
    for i, pair in enumerate(pairs):
        cell = backend, precision, case = (
            pair["backend"],
            pair["precision"],
            pair["case"],
        )
        block = int(pair["block"])
        check((cell, block) in pending and pair["rc"] == "0", pair["name"])
        pending.remove((cell, block))
        limits = ".027 2.53 103" if i < 4 else ".071 3.14 124"
        plans[int(i >= 4)].append(
            f"{pair['name']} {backend} {limits} bash ops/host-pair.sh {backend} {block} {precision} {case}\n"
        )
        begin, end = (
            int(datetime.fromisoformat(pair[k]).timestamp())
            for k in ("start_utc", "finish_utc")
        )
        order = ARMS if block in (1, 4) else ARMS[::-1]
        for j, arm in enumerate(order):
            row = workers[2 * i + j]
            check(
                all(
                    row[k] == pair[k] for k in ("backend", "precision", "case", "block")
                )
                and row["arm"] == arm,
                "worker order",
            )
            start, stop = int(row["start"]), int(row["stop"])
            check(
                previous < start < stop
                and begin <= start // 10**9 <= stop // 10**9 <= end,
                "worker window",
            )
            previous = stop
            wall = {k: int(row["ns_" + k]) for k in CALLS}
            rss = {k: int(row["rss_" + k]) for k in RSS}
            peak = int(row["peak_kib"])
            check(
                min(*wall.values(), *rss.values(), peak) > 0
                and sum(wall.values()) <= stop - start,
                "counters",
            )
            work = (
                meta["cases"]["/".join(cell)]
                | meta["devices"][backend]
                | meta["common"]
            )
            record = dict(
                **meta["builds"][arm],
                start=start,
                stop=stop,
                wall_ns=wall,
                rss_kib=rss,
                peak_kib=peak,
                block=block,
                arm=arm,
                work=work,
            )
            line = (
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
            check(sha256(line).hexdigest() == row["sha256"], "worker digest")
            lines.append(line)
            values[cell, block, arm] = rss
    for name, plan in zip(("host-trial.plan", "host-control.plan"), plans, strict=True):
        check(sha256("".join(plan).encode()).hexdigest() == meta["helpers"][name], name)
    raw = b"".join(lines)
    check(sha256(raw).hexdigest() == meta["raw_sha256"], "worker stream")
    return raw, values


def read(root=HERE, check_inputs=False):
    meta = json.loads(checked(root / "identities.json", IDENTITIES))
    check_cases(meta, check_inputs)
    pairs, workers = (
        list(
            csv.DictReader(
                checked(root / name, meta["files"][name]).decode().splitlines()
            )
        )
        for name in ("pairs.csv", "workers.csv")
    )
    return restore(meta, pairs, workers)


def savings(values, cell, block):
    before, after = (values[cell, block, arm] for arm in ARMS)
    return tuple(
        (before[k] - before["before"]) - (after[k] - after["before"]) for k in RSS[1:]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    output = p.add_mutually_exclusive_group()
    output.add_argument(
        "--raw", action="store_true", help="write original JSONL to stdout"
    )
    output.add_argument(
        "--pairs", action="store_true", help="show all blocks instead of medians"
    )
    p.add_argument(
        "--check-inputs",
        action="store_true",
        help="also regenerate seeded inputs with NumPy",
    )
    args = p.parse_args()
    raw, values = read(check_inputs=args.check_inputs)
    if args.raw:
        sys.stdout.buffer.write(raw)
        return
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("backend", "precision", "case", "block", *RSS[1:]))
    for cell in CELLS:
        data = [savings(values, cell, b) for b in BLOCKS]
        if args.pairs:
            for block, row in enumerate(data, 1):
                out.writerow((*cell, block, *row))
        else:
            out.writerow((*cell, "median", *map(median, zip(*data, strict=True))))


if __name__ == "__main__":
    main()
