"""Validate L34 raw worker traces. Only a complete roster can produce tables."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from contextlib import ExitStack
from fractions import Fraction
from itertools import product
from pathlib import Path

SOURCE = "d1d002acba3160bf5b366dfc3b8ef3b157fd7a23"
ORACLE_SHA = "6bd7c99eab8c0a596c8d396e9a85f79addc03f495e008e99ddb51044e3520642"
ROWS = (2049, 8197, 32771, 49157, 65536, 65537, 81923, 98317, 131072, 131083)
ARMS = ("l1_a1", "l1_a2", "l1_a4", "l2_a2", "l2_a4", "l4_a4", "select2", "select4")
ORDER = (0, 1, 7, 2, 6, 3, 5, 4)
STRATA = tuple(product((2, 6), ("gcc", "clang"), (512, 2048)))
LAUNCHES = range(8)
ROSTER = {
    f"{cpu}-{compiler}-{tile}-{launch}.jsonl": (cpu, compiler, tile, launch)
    for cpu, compiler, tile in STRATA for launch in LAUNCHES
}
PAIRS = ((3, 4), (4, 5), (3, 5), (0, 1), (1, 2), (0, 2), (6, 7))
CLOCKS = ("wall", "thread")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def encoded(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("ascii")


def lines(path, count):
    require(path.is_file() and not path.is_symlink(), f"expected regular file {path}")
    with path.open("rb") as stream:
        data = stream.read(65537)
    parts = data.split(b"\n")
    require(len(data) <= 65536 and len(parts) == count + 1 and parts[-1] == b"",
            f"{path.name}: size or record count")
    return parts[:-1], hashlib.sha256(data).hexdigest()


def uint(x):
    return type(x) is int and 0 <= x < 2**64


def oracle():
    rows, digest = lines(Path(__file__).with_name("words.json"), 1)
    require(digest == ORACLE_SHA, "unexpected word oracle digest")
    doc = json.loads(rows[0])
    require(type(doc) is dict and type(doc.get("words")) is list, "word oracle schema")
    words = doc["words"]
    require(rows[0] == encoded(dict(source=SOURCE, words=words)) and len(words) == len(ROWS),
            "word oracle source or length")
    for n, row in zip(ROWS, words):
        require(type(row) is list and len(row) == 3 and all(map(uint, row)) and row[0] == n,
                f"oracle order or integer at {n}")
    return {n: (x, y) for n, x, y in words}, digest


def worker(path, key, words):
    cpu, _, tile, launch = key
    rows, digest = lines(path, 11)
    header = dict(study="L34", launch=launch, cpu=cpu, tile=tile, reverse_copy=launch % 2, arms=ARMS)
    require(rows[0] == encoded(header), f"{path.name}: header")
    order = ROWS[5:] + ROWS[:5] if launch >= 4 else ROWS
    if launch % 4 >= 2:
        order = order[::-1]
    panels = {}
    for n, line in zip(order, rows[1:]):
        label = f"{path.name} rows={n}"
        doc = json.loads(line)
        require(type(doc) is dict and type(doc.get("samples")) is list, f"{label}: samples")
        samples = doc["samples"]
        x, y = words[n]
        expected = dict(rows=n, draws=4, input_fnv=x, result_fnv=y, samples=samples)
        require(len(samples) == 64 and line == encoded(expected), f"{label}: schema, order or FNV")
        for i, sample in enumerate(samples):
            arm = (ORDER[i % 8] + i // 8 + launch) % 8
            require(type(sample) is list and len(sample) == 3 and all(map(uint, sample))
                    and sample[0] == arm and min(sample[1:]) > 0,
                    f"{label}: Williams order or clock at sample {i}")
        panels[n] = samples
    return digest, panels


def med(values):
    v = sorted(values)
    return (Fraction(v[(len(v)-1)//2]) + v[len(v)//2]) / 2


def span(values):
    return min(values), med(values), max(values)


def label(i, j):
    return f"{ARMS[i]}/{ARMS[j]}"


def comparison(ratios):
    # Signs and decisions use the exact fractions, prior to display rounding.
    signs = "".join("+" if r > 1 else "-" if r < 1 else "=" for r in ratios)
    return (*span(ratios), med(ratios[::2]), med(ratios[1::2]),
            signs.count("+"), signs.count("-"), signs.count("="), signs, *ratios)


def table(stack, out, name, fields):
    if name.endswith(".gz"):
        raw = stack.enter_context((out / name).open("xb"))
        compressed = gzip.GzipFile(filename="", mode="wb", compresslevel=3, fileobj=raw, mtime=0)
        f = stack.enter_context(io.TextIOWrapper(compressed, encoding="ascii", newline=""))
    else:
        f = stack.enter_context((out / name).open("x", encoding="ascii", newline=""))
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(fields.split())

    def emit(*items):
        require(len(items) == len(fields.split()), f"{name}: table width")
        writer.writerow(format(float(x), ".12g") if isinstance(x, Fraction) else x for x in items)

    return emit


def tables(out, corpus):
    out.mkdir(mode=0o700, exist_ok=False)
    group = "cpu compiler tile"
    clocks = "min median max"
    direction = "forward reverse above_one below_one tied signs " + " ".join(f"r{i}" for i in LAUNCHES)
    with ExitStack() as stack:
        worker_file = table(stack, out, "workers.csv", f"{group} launch file sha256")
        raw = table(stack, out, "clocks.csv.gz",
                    f"{group} launch rows round position arm wall_ns thread_ns wall_minus_thread_ns")
        absolute = table(stack, out, "absolute.csv",
                         f"{group} rows tail_steps arm clock {clocks} sample_min sample_max gap_min gap_max")
        pairs = table(stack, out, "pairs.csv",
                      f"{group} rows clock arms same_tasks a_ns b_ns delta_min delta_ns delta_max {clocks} {direction}")
        shifts = table(stack, out, "shifts.csv",
                       f"{group} clock arms numerator_rows denominator_rows {clocks} {direction}")
        for name, key in ROSTER.items():
            worker_file(*key, name, corpus[key][0])
        for s in STRATA:
            cells = {}
            for n in ROWS:
                by_arm = [[[] for _ in LAUNCHES] for _ in ARMS]
                for k in LAUNCHES:
                    for idx, (arm, wall, cpu) in enumerate(corpus[s + (k,)][1][n]):
                        by_arm[arm][k].append((wall, cpu))
                        raw(*s, k, n, idx//8, idx%8, ARMS[arm], wall, cpu, wall-cpu)
                for c, clock in enumerate(CLOCKS):
                    times = []
                    for arm, records in enumerate(by_arm):
                        centers = [med(x[c] for x in run) for run in records]
                        times.append(centers)
                        values = [x[c] for run in records for x in run]
                        gaps = [x-y for run in records for x, y in run]
                        absolute(*s, n, (n-1) % s[2], ARMS[arm], clock, *span(centers),
                                 min(values), max(values), min(gaps), max(gaps))
                    for i, j in PAIRS:
                        a, b = times[i], times[j]
                        ratios = [x/y for x, y in zip(a, b)]
                        cells[n, clock, i, j] = ratios
                        same = n == 2049 and s[2] == 2048 and (i, j) in ((3,4), (0,1), (1,2), (0,2))
                        pairs(*s, n, clock, label(i, j), int(same), med(a), med(b),
                              *span([x-y for x, y in zip(a, b)]), *comparison(ratios))
            for clock in CLOCKS:
                for i, j in PAIRS:
                    for hi, lo in ((131083, 8197), (65537, 65536), (131083, 131072)):
                        shift = [x/y for x, y in zip(cells[hi, clock, i, j], cells[lo, clock, i, j])]
                        shifts(*s, clock, label(i, j), hi, lo, *comparison(shift))
                        if (i, j, lo, clock) == (3, 4, 8197, "wall"):
                            short = med(cells[lo, clock, i, j])
                            tall = med(cells[hi, clock, i, j])
                            print(*s, label(i, j), f"short={float(short):.6f} tall={float(tall):.6f}",
                                  f"paired-shift={float(med(shift)):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--worker", metavar="NAME", help="one canonical worker basename")
    mode.add_argument("--block", type=int, choices=LAUNCHES, help="launch number for all strata")
    parser.add_argument("--tile", type=int, choices=(512, 2048), help="narrow --block to one tile")
    parser.add_argument("--out", type=Path, help="new summary directory for full roster only")
    args = parser.parse_args()
    full = args.worker is None and args.block is None
    require(args.tile is None or args.block is not None, "--tile requires --block")
    require(args.out is None or full, "--out requires the complete roster")
    require(args.worker is None or args.worker in ROSTER, "invalid worker basename")
    root = args.directory
    require(root.is_dir() and not root.is_symlink(), "expected plain worker directory")
    words, checksum = oracle()
    names = {
        name for name, (_, _, tile, k) in ROSTER.items()
        if (args.worker is None or name == args.worker)
        and (args.block is None or k == args.block)
        and (args.tile is None or tile == args.tile)
    }
    have = {p.name for p in root.iterdir()}
    require(not (have - ROSTER.keys()), f"unexpected files: {sorted(have - ROSTER.keys())[:3]}")
    require(not (names-have), f"missing workers: {sorted(names-have)[:4]}")
    corpus = {}
    seen = {}
    for name in sorted(names):
        key = ROSTER[name]
        digest, records = worker(root / name, key, words)
        require(digest not in seen, f"identical worker bytes: {name} and {seen.get(digest)}")
        seen[digest] = name
        corpus[key] = digest, records
    gaps = [(wall-cpu, key, n, idx, ARMS[a]) for key, (_, records) in corpus.items()
            for n, samples in records.items() for idx, (a, wall, cpu) in enumerate(samples)]
    print("word oracle SHA256", checksum)
    print("wall minus thread ns, worker, rows, sample, arm", min(gaps), max(gaps))
    if args.out is not None:
        tables(args.out, corpus)
    print("L34", "full" if full else "subset", len(corpus), "workers", len(gaps), "samples PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, TypeError, ValueError, RecursionError) as error:
        raise SystemExit(f"L34 invalid: {error}") from error
