"""Check PM34 PMU JSONL from a successful process, or summarize an explicit roster."""

import argparse
import csv
import hashlib
import io
import json
import re
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

SOURCE = "84df92806cc81010165c57ceee1a79dccafaf747"
BASE = "d1d002acba3160bf5b366dfc3b8ef3b157fd7a23"
ORACLE = "6bd7c99eab8c0a596c8d396e9a85f79addc03f495e008e99ddb51044e3520642"
ROWS = (2049, 8197, 32771, 49157, 65536, 65537, 81923, 98317, 131072, 131083)
ARMS = ("l1_a1", "l1_a2", "l1_a4", "l2_a2", "l2_a4", "l4_a4", "select2", "select4")
WIDTH = (1, 1, 1, 2, 2, 4)
ORDER = (0, 1, 7, 2, 6, 3, 5, 4)
PAIRS = ((3, 4), (4, 5), (3, 5), (0, 1), (1, 2), (0, 2), (6, 7))
CLOCKS = ("wall_ns", "thread_ns", "enabled_ns", "running_ns")
COMMON = (("cycles", 0, 0), ("instructions", 0, 1))
EXTRA = {
    "portable": (),
    "freq": (("ref_cycles", 0, 9),),
    "branch": (("branches", 0, 4), ("branch_misses", 0, 5)),
    "div": (("ex_div_count", 4, 0xD4), ("ex_div_busy", 4, 0xD3)),
    "l2": (("l2_cache_req_stat.dc_access_in_l2", 4, 0xF864),
           ("l2_cache_req_stat.ls_rd_blk_c", 4, 0x0864)),
    "tlb": (("ls_l1_d_tlb_miss.all", 4, 0xFF45), ("ls_l1_d_tlb_miss.all_l2_miss", 4, 0xF045)),
    "fill": (("ls_dmnd_fills_from_sys.all", 4, 0xFF43),
             ("ls_dmnd_fills_from_sys.local_l2", 4, 0x0143)),
}
ROSTER = "group cpu compiler tile launch file sha256".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, limit):
    require(path.is_file() and not path.is_symlink(), f"expected regular file {path}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    require(0 < len(data) <= limit, f"{path.name}: invalid size")
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def oracle():
    raw = read(Path(__file__).with_name("words.json"), 1024)
    require(sha(raw) == ORACLE, "unexpected independent oracle")
    doc = json.loads(raw)
    words = {n: (x, y) for n, x, y in doc["words"]}
    require(doc["source"] == BASE and tuple(words) == ROWS, "oracle identity")
    return words


def encoded(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False).encode("ascii")


def check_key(key):
    group, cpu, compiler, tile, launch = key
    require(group in EXTRA and 0 <= cpu < 1024 and compiler in (None, "gcc", "clang")
            and tile in (512, 2048) and launch in range(8), f"invalid worker key {key}")


def worker(data, key, words):
    check_key(key)
    group, cpu, _, tile, launch = key
    events = COMMON + EXTRA[group]
    lines = data.split(b"\n")
    require(len(lines) == 12 and lines[-1] == b"", "expected 11 LF-terminated records")
    header = dict(study="L34-pmu-1", group=group, events=events, launch=launch, cpu=cpu,
                  tile=tile, reverse_copy=launch % 2, arms=ARMS)
    require(lines[0] == encoded(header), "header, event identity or worker key")
    order = ROWS[5:] + ROWS[:5] if launch >= 4 else ROWS
    if launch & 2:
        order = order[::-1]
    panels = {}
    totals = [0] * (4 + len(events))
    for n, line in zip(order, lines[1:-1], strict=True):
        doc = json.loads(line)
        require(type(doc) is dict, f"{n}: panel")
        empty, samples = doc.get("empty"), doc.get("samples")
        require(type(empty) is list and len(empty) == 8 and type(samples) is list
                and len(samples) == 64, f"{n}: missing empty windows or samples")
        x, y = words[n]
        expected = dict(rows=n, draws=4, input_fnv=x, result_fnv=y, empty=empty, samples=samples)
        require(line == encoded(expected), f"{n}: panel schema, order or FNV")
        arms = [[] for _ in ARMS]
        for offset, windows in enumerate((empty, samples)):
            for i, row in enumerate(windows):
                label = f"{n}: {'sample' if offset else 'empty'} {i}"
                require(type(row) is list and len(row) == offset + 4 + len(events)
                        and all(type(v) is int and 0 <= v < 2**64 for v in row), label)
                values = row[offset:]
                require(min(values[:6]) > 0 and values[2] == values[3],
                        f"{label}: clocks, PMU scheduling, cycles or instructions")
                for j, v in enumerate(values):
                    totals[j] += v
                if offset:
                    arm = (launch + i // 8 + ORDER[i % 8]) % 8
                    require(row[0] == arm, f"{label}: arm or Williams order")
                    arms[arm].append(values)
        panels[n] = empty, arms
    # Omitted warmups cannot reduce cumulative clock or counter readings.
    require(max(totals) < 2**64, "interval sum exceeds cumulative uint64")
    return panels


def diagnostics(group, panels):
    out = {}
    for name, windows in (
        ("empty", [v for e, _ in panels.values() for v in e]),
        ("samples", [v for _, a in panels.values() for run in a for v in run]),
    ):
        clocks = {field: [v[i] for v in windows] for i, field in enumerate(CLOCKS)}
        clocks["wall_minus_thread_ns"] = [v[0] - v[1] for v in windows]
        out[name] = dict(count=len(windows), ranges={k: [min(v), max(v)] for k, v in clocks.items()})
        out[name]["silent"] = [
            event for i, (event, _, _) in enumerate(EXTRA[group], 6) if all(v[i] == 0 for v in windows)
        ]
    if group == "div":
        diffs = [v[6] - 4 * (n - 1) // width for n, (_, arms) in panels.items()
                 for i, width in enumerate(WIDTH) for v in arms[i]]
        out["staged_divides"] = dict(count=len(diffs), exact=diffs.count(0),
                                     delta_range=[min(diffs), max(diffs)])
    return out


def load_roster(data, directory, words):
    records = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    require(next(records, []) == ROSTER, "roster columns")
    corpus, bodies = {}, set()
    for row in records:
        require(len(row) == len(ROSTER), "roster row width")
        group, cpu, compiler, tile, launch, file, digest = row
        require(all(re.fullmatch(r"0|[1-9][0-9]*", x) for x in (cpu, tile, launch)),
                "noncanonical numeric key")
        key = (group, int(cpu), compiler, int(tile), int(launch))
        check_key(key)
        require(key not in corpus, f"duplicate worker key {key}")
        raw = read(directory / file, 192 * 1024)
        require(digest == sha(raw), f"{key}: worker SHA256")
        body = sha(raw.partition(b"\n")[2])
        require(body not in bodies, f"{key}: repeated worker payload")
        bodies.add(body)
        corpus[key] = digest, worker(raw, key, words)
    require(corpus, "empty roster")
    for stratum in {key[:-1] for key in corpus}:
        require(all((*stratum, k) in corpus for k in range(8)), f"incomplete stratum {stratum}")
    return corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    one = modes.add_parser("worker", help="check one successful process")
    one.add_argument("file", type=Path)
    one.add_argument("--group", required=True, choices=EXTRA)
    one.add_argument("--cpu", required=True, type=int)
    one.add_argument("--compiler", choices=("gcc", "clang"))
    one.add_argument("--tile", "--k", required=True, type=int, choices=(512, 2048))
    one.add_argument("--launch", required=True, type=int, choices=range(8))
    one.add_argument("--sha256")
    many = modes.add_parser("roster", help="require eight launches per listed stratum")
    many.add_argument("file", type=Path)
    many.add_argument("--out", type=Path, help="new tables directory")
    args = parser.parse_args()
    words = oracle()
    result = dict(source=SOURCE, oracle_sha256=ORACLE)
    if args.mode == "worker":
        raw = read(args.file, 192 * 1024)
        require(args.sha256 is None or args.sha256 == sha(raw), "worker SHA256")
        key = args.group, args.cpu, args.compiler, args.tile, args.launch
        panels = worker(raw, key, words)
        result.update(key=key, sha256=sha(raw), **diagnostics(args.group, panels))
    else:
        raw = read(args.file, 1024 * 1024)
        corpus = load_roster(raw, args.file.parent, words)
        if args.out:
            tables(args.out, corpus)
        result.update(roster_sha256=sha(raw), workers=len(corpus), strata=len(corpus) // 8)
    print(json.dumps(dict(status="PASS", **result), separators=(",", ":")))


def med(xs):
    if None in xs:
        return None
    values = sorted(xs)
    return (Fraction(values[(len(xs) - 1) // 2]) + values[len(xs) // 2]) / 2


def span(xs):
    return (None,) * 3 if None in xs else (min(xs), med(xs), max(xs))


def ratio(a, b):
    return Fraction(a, b) if a is not None and b else None


def comparison(xs):
    signs = "".join("?" if x is None else "+" if x > 1 else "-" if x < 1 else "=" for x in xs)
    return (*span(xs), med(xs[::2]), med(xs[1::2]), signs, *xs)


def table(stack, directory, name, columns):
    f = stack.enter_context((directory / name).open("x", encoding="ascii", newline=""))
    writer = csv.writer(f, lineterminator="\n")
    fields = ("group cpu compiler tile " + columns).split()
    writer.writerow(fields)

    def emit(*row):
        require(len(fields) == len(row), f"{name}: table width")
        writer.writerow(format(float(x), ".12g") if isinstance(x, Fraction) else x for x in row)

    return emit


def series(run, index):
    if index == len(run[0]):  # Only the freq group adds this derived field.
        return [ratio(v[4], v[6]) for v in run]
    return [v[index] for v in run]


def tables(directory, corpus):
    directory.mkdir(mode=0o700, exist_ok=False)
    summary = "min_ratio median_ratio max_ratio forward reverse signs " + " ".join(
        f"ratio_{k}" for k in range(8)
    )
    with ExitStack() as stack:
        workers = table(stack, directory, "workers.csv", "launch sha256")
        absolute = table(stack, directory, "arms.csv",
                         "launch rows arm field min median max median_per_swap zeros")
        controls = table(stack, directory, "empty.csv",
                         "launch rows field first pre_min pre_median pre_max post_min post_median "
                         "post_max shortest_arm shortest_median empty_median_over_shortest")
        divides = table(stack, directory, "divides.csv",
                        "launch rows arm predicted exact " + " ".join(f"delta_{i}" for i in range(8)))
        paired = table(stack, directory, "pairs.csv",
                       "rows field arms same_tasks median_a median_b min_delta median_delta "
                       "max_delta " + " ".join(f"delta_{k}" for k in range(8)) + " " + summary)
        shifts = table(stack, directory, "shifts.csv", "tall short field arms " + summary)
        for s in sorted({key[:-1] for key in corpus}):
            fields = CLOCKS + tuple(e[0] for e in COMMON + EXTRA[s[0]])
            if s[0] == "freq":
                fields += ("cycles_per_ref_cycle",)
            cells = {}
            for k in range(8):
                digest, panels = corpus[(*s, k)]
                workers(*s, k, digest)
                for n, (empty, arms) in panels.items():
                    swaps = 4 * (n - 1)
                    if s[0] == "div":
                        for a, width in enumerate(WIDTH):
                            expected = swaps // width
                            diffs = [v[6] - expected for v in arms[a]]
                            divides(*s, k, n, ARMS[a], expected, diffs.count(0), *diffs)
                    shortest = min(range(8), key=lambda a: med([v[0] for v in arms[a]]))
                    for j, field in enumerate(fields):
                        for a, run in enumerate(arms):
                            xs = series(run, j)
                            lo, center, hi = span(xs)
                            cells[n, field, a, k] = center
                            per_swap = ratio(center, swaps) if 4 <= j < len(run[0]) else None
                            absolute(*s, k, n, ARMS[a], field, lo, center, hi, per_swap, xs.count(0))
                        es = series(empty, j)
                        ref = cells[n, field, shortest, k]
                        controls(*s, k, n, field, es[0], *span(es[:4]), *span(es[4:]),
                                 ARMS[shortest], ref, ratio(med(es), ref))
            for field in fields:
                for i, j in PAIRS:
                    name = f"{ARMS[i]}/{ARMS[j]}"
                    ratios = {}
                    for n in ROWS:
                        a = [cells[n, field, i, k] for k in range(8)]
                        b = [cells[n, field, j, k] for k in range(8)]
                        ratios[n] = [ratio(x, y) for x, y in zip(a, b)]
                        diffs = [x - y if None not in (x, y) else None for x, y in zip(a, b)]
                        same = n == 2049 and s[3] == 2048 and j < 6 and WIDTH[i] == WIDTH[j]
                        paired(*s, n, field, name, int(same), med(a), med(b),
                               *span(diffs), *diffs, *comparison(ratios[n]))
                    for hi, lo in ((131083, 8197), (65537, 65536), (131083, 131072)):
                        shift = [ratio(x, y) for x, y in zip(ratios[hi], ratios[lo])]
                        shifts(*s, hi, lo, field, name, *comparison(shift))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, csv.Error, RecursionError) as error:
        raise SystemExit(f"PM34 invalid: {error}") from error
