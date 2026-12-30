"""Strict offline reader for the L36 direct-lane control. No launches."""

import argparse
import csv
import hashlib
import json
import re
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median

ARMS = ("select4", "control4", "direct4", "select2")
PAIRS = ((0, 2), (1, 2), (0, 1), (3, 0), (3, 1), (3, 2))
ORDER = (0, 0, 1, 3, 2)
MASK = (1 << 64) - 1
# L34 independent logical-word oracle, reproduced below with integer arithmetic.
WORDS = {
    8197: (12105444138115330463, 3018151983213003027),
    131083: (8512327016150837592, 16425199211733050811),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def oracle(n):
    def digest(values, h=14695981039346656037):
        for x in values:
            h = ((h ^ x) * 1099511628211) & MASK
        return h

    source = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x7F800000,
        0xFF800000,
        0x7FC01234,
        0xFFC05678,
        0x7F800001,
        0x00800000,
    ]
    source.extend(0x3F800000 | i for i in range(len(source), n))
    h = 14695981039346656037
    for d in range(4):
        initial = 201 ^ (d * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9
        out = source.copy()
        for i in range(n - 1, 0, -1):
            x = (initial + (n - i) * 0x9E3779B97F4A7C15) & MASK
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
            j = (x ^ (x >> 31)) % (i + 1)
            out[i], out[j] = out[j], out[i]
        h = digest(out, h)
    return digest(source), h


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("ascii")


def clocks(pair):
    return (
        isinstance(pair, list)
        and len(pair) == 2
        # A single window must fit the study's entire 110 s worker lease.
        # This also keeps the integer sums used by median exactly representable.
        and all(type(x) is int and 0 < x <= 110_000_000_000 for x in pair)
    )


def worker(path):
    key = re.fullmatch(r"(0|[1-9][0-9]{0,3})-(gcc|clang)-([0-7])\.jsonl", path.name)
    require(key and not path.is_symlink() and path.is_file(), f"worker path {path}")
    cpu, compiler, launch = int(key[1]), key[2], int(key[3])
    require(cpu < 1024, "logical CPU outside Linux cpu_set_t")
    with path.open("rb") as stream:
        raw = stream.read(16385)
    lines = raw.split(b"\n")
    require(len(raw) <= 16384 and len(lines) == 4 and not lines[-1], "record count")
    header = dict(study="L36", compiler=compiler, launch=launch, cpu=cpu, arms=ARMS)
    require(lines[0] == encode(header), f"header {path.name}")
    rows = list(WORDS)
    if (launch ^ (launch >> 2)) & 1:
        rows.reverse()
    panels = {}
    for n, line in zip(rows, lines[1:3], strict=True):
        doc = json.loads(line)
        where = f"{path.name} N={n}"
        require(isinstance(doc, dict), where)
        empty, samples = doc.get("empty"), doc.get("samples")
        require(
            isinstance(empty, list) and len(empty) == 8 and all(map(clocks, empty)),
            where,
        )
        require(isinstance(samples, list) and len(samples) == 80, where)
        x, y = WORDS[n]
        expected = dict(
            rows=n, draws=4, input_fnv=x, result_fnv=y, empty=empty, samples=samples
        )
        require(line == encode(expected), f"schema or word mismatch {where}")
        measured = [[] for _ in ARMS]
        for i, sample in enumerate(samples):
            row, pos = divmod(i, 5)
            arm = (launch + row + row // 4 + ORDER[pos]) % 4
            require(
                isinstance(sample, list)
                and len(sample) == 3
                and type(sample[0]) is int
                and sample[0] == arm
                and clocks(sample[1:]),
                f"order or clock {where} sample {i}",
            )
            if pos:
                measured[arm].append(sample[1:])
        require(all(len(a) == 16 for a in measured), "arm balance")
        panels[n] = measured, empty
    return hashlib.sha256(raw).hexdigest(), panels


def comparisons(panels, clock):
    # One pair per fresh worker. Never treat the 16 windows as 16 workers.
    times = [
        [median(s[clock] for s in arm) for arm in measured] for measured, _ in panels
    ]
    # Window times are bounded integer nanoseconds. Their even-count median
    # is an integer or half-integer. Compare exact ratios before formatting.
    aa = max(Fraction(max(t[:2])) / Fraction(min(t[:2])) for t in times)
    pre, post = [
        max(median(s[clock] for s in empty[i : i + 4]) for _, empty in panels)
        for i in (0, 4)
    ]
    gaps = [w - c for measured, _ in panels for arm in measured for w, c in arm]
    for a, b in PAIRS:
        ratios = [Fraction(t[a]) / Fraction(t[b]) for t in times]
        delta = [t[a] - t[b] for t in times]
        signs = "".join("+" if d > 0 else "-" if d < 0 else "=" for d in delta)
        clear = min(ratios) > aa and min(delta) > max(pre, post)
        reverse = max(ratios) < 1 / aa and max(delta) < -max(pre, post)
        yield [
            ARMS[a] + "/" + ARMS[b],
            median(t[a] for t in times),
            median(t[b] for t in times),
            min(delta),
            median(delta),
            max(delta),
            float(min(ratios)),
            float(median(ratios)),
            float(max(ratios)),
            signs,
            float(aa),
            pre,
            post,
            min(gaps),
            max(gaps),
            int(clear),
            int(reverse),
            *map(float, ratios),
        ]


def summary(root, cpus):
    require(not root.is_symlink() and root.is_dir() and len(set(cpus)) == 2, "roster")
    names = {
        f"{cpu}-{cc}-{j}.jsonl"
        for cpu in cpus
        for cc in ("gcc", "clang")
        for j in range(8)
    }
    require({p.name for p in root.iterdir()} == names, "missing or extra workers")
    rows = []
    for cpu in cpus:
        for cc in ("gcc", "clang"):
            runs = [worker(root / f"{cpu}-{cc}-{j}.jsonl")[1] for j in range(8)]
            for n in WORDS:
                panels = [run[n] for run in runs]
                for i, clock in enumerate(("wall", "thread")):
                    for result in comparisons(panels, i):
                        rows.append([cpu, cc, n, clock, *result])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "cpu compiler rows clock pair a_ns b_ns delta_lo_ns delta_ns delta_hi_ns "
        "ratio_lo ratio ratio_hi signs aa_limit pre_ns post_ns gap_lo_ns gap_hi_ns "
        "clear_gain reverse_gain r0 r1 r2 r3 r4 r5 r6 r7".split()
    )
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--oracle", action="store_true")
    mode.add_argument("--worker", type=Path)
    mode.add_argument("--directory", type=Path)
    parser.add_argument("--cpus", type=int, nargs=2, default=[2, 6])
    args = parser.parse_args()
    if args.oracle:
        for n, expected in WORDS.items():
            require(oracle(n) == expected, f"independent words N={n}")
        print("PASS L36 independent words")
    elif args.worker:
        print(worker(args.worker)[0], args.worker.name)
    else:
        summary(args.directory, args.cpus)


if __name__ == "__main__":
    main()
