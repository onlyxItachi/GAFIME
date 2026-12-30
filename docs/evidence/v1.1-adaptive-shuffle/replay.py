"""Check the recorded Walsh study and reconstruct its integer oracles offline."""

import argparse
from datetime import datetime
from functools import cache
from hashlib import sha256
from itertools import combinations, islice, product
import json
import lzma
from pathlib import Path
import random
from statistics import median
import struct


ROOT = Path(__file__).resolve().parent
ARCHIVE = "553e9782f347bc50b4728ae33a601b5face8987fe1a8949472dc534e45f772f2"
PROVENANCE = "b48d2ed1ea49fd0bdf2dc1bcfff0cda33fa88031aa909dedd9ca3099a5b2d8a5"
PAYLOAD = "e8e86d1fd21045164ecdcd6cd80114b42b457f1b47aaca93bfb94035a5d82621"
WORKER = "d968fced41295975dd0b137180c31ed6b62a6cb621a14c5ea158cf9727a5e27b"
SEED = 2**32 + 7
ORDER = ("AB", "BA", "BA", "AB", "BA", "AB", "AB", "BA")
# Widths, precision lanes, permutation counts, warm repeats.
MATRIX = {
    "first": ((33, 32768), ("mixed",), (0, 3, 31), 1),
    "verify": ((32, 33, 1024, 32768), ("fp32", "mixed", "fp64"), (0, 1, 31, 33), 1),
    "wide": ((32, 1024, 32768, 65536), ("mixed",), (0, 1, 33), 7),
    "timed": ((32, 32768), ("mixed",), (0, 1, 33), 7),
}
TIMED = (("wide", "core"), ("timed", "cuda"), ("timed", "rocm"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(
        obj, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def load(path=ROOT / "records.json.xz"):
    with path.open("rb") as f:
        packed = f.read((1 << 20) + 1)
    require(sha256(packed).hexdigest() == ARCHIVE, "archive digest")
    require(
        sha256((ROOT / "walsh29.py").read_bytes()).hexdigest() == WORKER,
        "worker digest",
    )
    payload = lzma.decompress(packed)
    data = json.loads(payload)
    require(canonical(data) + b"\n" == payload, "noncanonical capture")
    return data


# A set bit encodes a negative sign. Products become XORs and the dot
# product of two 64-row sign columns is 64 minus twice their distance.
SIGNS = tuple(
    sum(((code & i).bit_count() % 2) << i for i in range(64)) for code in range(64)
)


def mask(y):
    return sum((s < 0) << i for i, s in enumerate(y))


def permute(y, index):
    step = 0x9E3779B97F4A7C15
    bound = (1 << 64) - 1

    def word(n):
        n &= bound
        n = ((n ^ (n >> 30)) * 0xBF58476D1CE4E5B9) & bound
        n = ((n ^ (n >> 27)) * 0x94D049BB133111EB) & bound
        return n ^ (n >> 31)

    state = word((SEED ^ (0xA5A5A5A5 * step) ^ (index * 0xD1B54A32D192ED03)) + step)
    draw = list(y)
    for i in range(63, 0, -1):
        j = word(state + (64 - i) * step) % (i + 1)
        draw[i], draw[j] = draw[j], draw[i]
    return mask(draw)


@cache
def inputs(width):
    planner = random.Random(SEED)
    pool = list(range(width))
    if width > 32:
        planner.shuffle(pool)
    unary = pool[:32]
    data = random.Random(6)
    codes = dict(zip(unary, data.sample(range(1, 64), 32), strict=True))
    y = [1, -1] * 32
    data.shuffle(y)
    return codes, y, planner.getstate()


@cache
def input_hash(width, format_code):
    # Digest one row at a time. Only 32 columns override the 63-column motif.
    codes, y, _ = inputs(width)
    h = sha256()
    size = struct.calcsize("<" + format_code)
    for i in range(64):
        signs = [1 - 2 * ((m >> i) & 1) for m in SIGNS]
        motif = struct.pack("<63" + format_code, *signs[1:])
        row = bytearray((motif * ((width + 62) // 63))[: width * size])
        for feature, code in codes.items():
            struct.pack_into("<" + format_code, row, feature * size, signs[code])
        h.update(row)
    h.update(struct.pack("<64" + format_code, *y))
    return h.hexdigest()


@cache
def study(width, core, variant="recorded"):
    codes, y, state = inputs(width)
    rng = random.Random(SEED)
    if variant != "reset":
        rng.setstate(state)
    positions = list(range(10))
    rng.shuffle(positions)
    features = {f: SIGNS[c] for f, c in codes.items()}
    order = sorted(features) if core else list(features)

    def family(t):
        def score(x):
            return 64 - 2 * (x ^ t).bit_count()

        rows = [((i,), score(m)) for i, m in features.items()]
        rank = mask(y) if variant == "frozen" else t
        best = sorted(
            order, key=lambda i: -abs(64 - 2 * (features[i] ^ rank).bit_count())
        )
        chosen = [best[p] for p in positions]
        for i, j in islice(combinations(chosen, 2), 32):
            rows.append(((i, j), score(features[i] ^ features[j])))
        return rows

    maxima = [max(abs(v) for _, v in family(permute(y, i))) for i in range(33)]
    return family(mask(y)), maxima


def oracle(width, core, precision, p, variant="recorded"):
    observed, maxima = study(width, core, variant)
    rows = [
        (f"interaction:{i}", combo, score / 64)
        for i, (combo, score) in enumerate(observed)
    ]
    tested = []
    if p:
        for name, combo, score in sorted(rows, key=lambda row: -abs(row[2]))[:8]:
            hits = sum(v >= 64 * abs(score) for v in maxima[:p])
            value = (1 + hits) / (1 + p)
            if precision == "fp32":
                value = struct.unpack("<f", struct.pack("<f", value))[0]
            tested.append((name, combo, value))
    return (rows, tested), maxima[:p]


def check_row(row, arm, backend, prov, repeats):
    wheel = prov["arms"][arm]
    expected = {k: wheel[k] for k in ("source", "wheel", "extension")}
    expected.update(
        backend=backend,
        runner=WORKER,
        cpu=[2, 3],
        rayon="2",
        numpy="2.5.5",
        python="3.15.3",
        rows=64,
        seed=SEED,
        limit=32,
        top=10,
        candidates=64,
        tested=8 if row["permutations"] else 0,
    )
    if backend != "core":
        expected["payload"] = prov["native"][backend]["payload"]
    require(
        all(row.get(k) == v for k, v in expected.items())
        and ("payload" in row) == (backend != "core"),
        "identity or configuration",
    )
    require(
        len(row["analyze_ns"]) == repeats and len(row["cpu_ns"]) == 2 + repeats,
        "repeat count",
    )
    costs = [
        row["compile_ns"],
        row["first_ns"],
        row["warmup_ns"],
        row["rss"],
        *row["analyze_ns"],
        *row["cpu_ns"],
    ]
    require(all(type(x) is int and x > 0 for x in costs), "clock or RSS")
    width, precision = row["width"], row["precision"]
    require(
        row["inputs"] == input_hash(width, "d" if precision == "fp64" else "f"),
        "fixture digest",
    )
    report, maxima = oracle(width, backend == "core", precision, row["permutations"])
    require(row["oracle_maxima_times_64"] == maxima, "adaptive maxima")
    require(
        row["output"] == sha256(json.dumps(report).encode()).hexdigest(),
        "report oracle",
    )


def collect(data):
    prov = data["provenance"]
    require(
        data["schema"] == 1 and sha256(canonical(prov)).hexdigest() == PROVENANCE,
        "provenance",
    )
    schedule = list(product(("first", "verify"), ("core", "cuda", "rocm"), (0,)))
    schedule.extend((m, b, i) for i in range(0, 8, 2) for m, b in TIMED)
    require(
        [(g["mode"], g["backend"], g["first"]) for g in data["groups"]] == schedule,
        "phase order",
    )
    timed = {}
    previous = 0
    files = set()
    for group in data["groups"]:
        mode, b, first = group["mode"], group["backend"], group["first"]
        *axes, repeats = MATRIX[mode]
        iterations = 2 if (mode, b) in TIMED else 1
        slots = [f"{i}{a}" for i in range(first, first + iterations) for a in ORDER[i]]
        require([r["slot"] for r in group["runs"]] == slots, "pair order")
        require(group["exit_code"] == 0 and group["elapsed"] > 0, "phase failure")
        lo = int(datetime.fromisoformat(group["start"]).timestamp()) * 10**9
        hi = (int(datetime.fromisoformat(group["finish"]).timestamp()) + 1) * 10**9
        for run in group["runs"]:
            require(
                max(previous, lo) <= run["begin_ns"] < run["end_ns"] < hi,
                "process order",
            )
            previous = run["end_ns"]
            h = sha256(run["stdout"].encode()).hexdigest()
            require(h == run["sha256"] and h not in files, "worker receipt")
            files.add(h)
            i, arm = run["slot"]
            step = -1 if int(i) % 2 else 1
            cells = list(product(*(values[::step] for values in axes)))
            rows = [json.loads(line) for line in run["stdout"].splitlines()]
            require(
                [(r["width"], r["precision"], r["permutations"]) for r in rows]
                == cells,
                "cell order",
            )
            for row in rows:
                check_row(row, arm, b, prov, repeats)
                if (mode, b) in TIMED:
                    key = b, row["width"], row["permutations"]
                    timed.setdefault(key, {})[run["slot"]] = row
    require(sha256(canonical(data) + b"\n").hexdigest() == PAYLOAD, "capture digest")
    return timed


def paired(rows, measure):
    a, b = ([measure(rows[f"{i}{arm}"]) for i in range(8)] for arm in "AB")
    ratios = [x / y for x, y in zip(a, b, strict=True)]
    return {
        "A": median(a),
        "B": median(b),
        "paired_A_over_B": median(ratios),
        "paired_B_minus_A": median(y - x for x, y in zip(a, b, strict=True)),
        "B_lower": sum(x > 1 for x in ratios),
        "by_order": {
            o: median(v for i, v in enumerate(ratios) if ORDER[i] == o)
            for o in ("AB", "BA")
        },
    }


def verify(data):
    data_rows = collect(data)
    results = []
    for mode, backend in TIMED:
        widths, _, counts, _ = MATRIX[mode]
        for width, p in product(widths, counts):
            rows = data_rows[backend, width, p]
            cells = {
                key: paired(rows, lambda r: r[key])
                for key in ("compile_ns", "first_ns", "warmup_ns", "rss")
            }
            results.append(
                dict(
                    backend=backend,
                    width=width,
                    p=p,
                    **cells,
                    warm_ns=paired(rows, lambda r: median(r["analyze_ns"])),
                    warm_cpu_ns=paired(rows, lambda r: median(r["cpu_ns"][2:])),
                )
            )
    return results


def table(results):
    for r in results:
        warm = r["warm_ns"]
        yield (
            f"| {r['backend']} | {r['width']:,} | {r['p']} | {warm['A'] / 1e6:.4f} | {warm['B'] / 1e6:.4f} "
            f"| {warm['paired_A_over_B']:.3f} | {warm['B_lower']}/8 | {r['warm_cpu_ns']['paired_A_over_B']:.3f} "
            f"| {r['first_ns']['paired_A_over_B']:.3f} | {r['compile_ns']['paired_A_over_B']:.3f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="all primary timings, order splits and cumulative RSS",
    )
    args = parser.parse_args()
    report = verify(load())
    print(json.dumps(report, indent=2) if args.json else "\n".join(table(report)))
