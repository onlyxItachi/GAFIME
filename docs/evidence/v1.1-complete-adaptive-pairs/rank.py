"""Untimed adaptive pair counts. Use --build REPO NEW_DIRECTORY or --check [ARCHIVE]."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
import lzma
import math
import os
from pathlib import Path
import struct
import subprocess as sp
import tempfile

HERE = Path(__file__).resolve().parent
PINS = {
    "A": ("7de1fb7998be47b293eb717a0f56fc46b7976037", "8fd509e1800fc89a93a3d9ca1e92b72838d04656",
          "f35da450a71eb99ade34378c4c5070711dd4911683ca99806ae0041d26d964e1"),
    "B": ("a2a39144d0b7de1aa372eeb6bf30a247e585058f", "1ba24d59a98030afa00a1b621979c13ab888ceac", "3abf72349f44dc1d82eb54c888403090d6a59badf13d8149d31f52c9299cd80f"),
}
PATCHED = {
    "A": "d979bafb6b2108ba8940785ba8399040630a3a4b7fba13c5fbfacd5df607e6e5",
    "B": "f5f93091c52d45fbb743415d594b10228284e202c284411ad0963d22debde787",
}
COUNTERS = ("full_x", "full_y", "filtered_x", "filtered_y", "adaptive_sorts", "adaptive_calls",
            "adaptive_gathers", "adaptive_rows", "adaptive_pairs", "other_rows", "other_pairs")
ROWS = 128
RECIPES = ("fit", "warm", "replace")
CASES = ("complete", "bady", "badx", "overflow", "loose", "constant")
MODES = ("mi", "joint", "rank", "fixed")
COMBOS = ((0, 1), (0, 2), (1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(helper):
    path = helper / "rank72.py"
    src = helper / "rank72.rs"
    if (digest(path) != "e8ec35a54f3410fbf78da8882bff2d70cedd331cd287e39d088af6248d1aad21"
            or digest(src) != "74e733f55b4ed0392396c02f0b5e43c6f95dfa0e0a3f5cd59ba28913578beb9c"):
        raise ValueError("rank72 helper")
    spec = spec_from_file_location("rank72", path)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.PINS = PINS
    once = runner.insert_once

    # Extend the last export hook. Tag only adaptive gathers on the executing thread.
    def insert(source, anchor, replacement):
        text = once(source, anchor, replacement)
        if anchor == "    sort_finite_indices(values, &mut order);":
            text = once(text, "filtered = finite_pairs(x, y);",
                        "filtered = crate::r69inspect::compact(|| finite_pairs(x, y));")
            for site, hook in (("    // When MI exits before ordering", "adaptive_call()"),
                               ("        let finite_y = finite(b);", "visit(false)"),
                               ("            out_x.push(a);", "visit(true)")):
                indent = site[:len(site) - len(site.lstrip())]
                text = once(text, site, f"{indent}crate::r69inspect::{hook};\n" + site)
        return text

    runner.insert_once = insert
    original = src.read_text()
    start = original[:original.index("fn fixture(")]
    start = once(start, "{precision::score_precision_continuous_combo, MetricKernel}", "MetricKernel")
    start = once(start, "usize = 1025;", f"usize = {ROWS};")
    start = once(start, "AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5]",
                 "AtomicUsize; 11] = [const { AtomicUsize::new(0) }; 11]")
    inspect = original[original.index("fn inspect("):original.index("fn inspect_recipes(")]
    inspect = once(inspect, 'if case == "single" { 1 } else if ranked { 5 } else { 23 }',
                   "if ranked { 3 } else { 6 }")
    inspect = once(inspect, 'matches!(case, "warm" | "labels" | "adaptive")',
                   'matches!(case.split_once(\'-\').unwrap(), '
                   '("complete" | "badx" | "overflow" | "loose", "mi" | "joint"))')
    inspect = once(inspect, "assert_eq!(stats.rows_written, capacity);",
                   "assert_eq!(stats.rows_written, capacity);\n"
                   "            assert_eq!((stats.launched_chunks, stats.graph_replays), (2, 0));")
    probe = (start + (HERE / "pairs.rs").read_text() + inspect).encode()
    runner.require(runner.digest(probe) == "892d58979af0793658bc28b979f1e28f59cc1d0e6f8748be7903232987036795", "probe")
    return runner, probe


def expected(arm, name, mode):
    recipe = name in RECIPES
    n = 4 if recipe else 2 if name == "badx" else 6
    filtered = {"bady": 6, "overflow": 2}.get(name, 0)
    lost = {"bady": 6, "overflow": 4}.get(name, 0)
    if mode in ("rank", "fixed"):
        # Other visits include fixed MI and any filtered standalone Spearman.
        y = 1 if name == "bady" else filtered
        rows = ROWS * (filtered + (n if mode == "fixed" else 0))
        return [n - filtered, int(n > filtered), filtered, y, 0, 0, 0, 0, 0, rows,
                rows - lost * (1 + (mode == "fixed"))]
    # A nonfinite mean short-circuits four products to the empty scorer.
    empty = 4 if name == "badx" else 0
    gathered = n - int(recipe) if arm == "A" else {"bady": 6, "overflow": 2, "loose": 2}.get(name, 0)
    x = n if mode == "joint" and name == "constant" else 0
    sorts = 0 if name == "constant" else n + filtered + int(n > filtered and name != "warm")
    return [x, x, 0, 0, sorts, n + empty, gathered + empty, ROWS * gathered, ROWS * gathered - lost, 0, 0]


# Independent order-only fixture oracle. Nonempty products have exact zero centers.
# The common positive scale on the third factor leaves ranks and quantiles unchanged.
@cache
def oracle(name, index):
    xs, ys = [], []
    for i in range(ROWS):
        z = (i//2 % 8) * (-1)**i
        if name in RECIPES:
            x = (z*z, -z, z*z, z)[index]
        else:
            combo = COMBOS[index]
            if (name == "bady" and i == 8 or name == "badx" and 1 in combo or
                    name == "overflow" and index in (0, 3) and i//2 == 4):
                continue
            v = [z, z, -z, z]
            if name in ("overflow", "loose"):
                for col, pair in enumerate((4, 4 if name == "overflow" else 5)):
                    if i//2 == pair:
                        v[col] = 10000 * (-1)**i  # finite, larger than every small product
            x = math.prod(v[j] for j in combo)
        xs.append(x)
        ys.append(z*z if name == "replace" else 4 if name == "constant" else z)

    n = len(xs)
    if min(len(set(xs)), len(set(ys))) < 2:
        return 0., 0.

    def order(axis):
        levels = sorted(set(axis))
        bins = 4 if n == ROWS else 2
        mid = {v: axis.count(v) + 2*sum(t < v for t in axis) - 1 for v in levels}
        labels = [levels.index(v) if len(levels) <= bins else mid[v]*bins//(2*n) for v in axis]
        return [mid[v] - (n-1) for v in axis], labels

    (a, u), (b, v) = order(xs), order(ys)
    rho = sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    cx, cy = Counter(u), Counter(v)
    mi = sum(c/n * math.log(c*n/(cx[x]*cy[y])) for (x, y), c in Counter(zip(u, v)).items())
    return max(0., mi - (len(cx)-1)*(len(cy)-1)/(2*n)), rho


def number(word, single):
    return struct.unpack(">f" if single else ">d", word.to_bytes(4 if single else 8, "big"))[0]


def check(runner, probe, data):
    require = runner.require
    require(data["probe"] == runner.digest(probe) and data["driver"] == digest(Path(__file__)), "kit")
    require(tuple(data["counters"]) == COUNTERS, "counter order")
    tables, components = {}, {}
    panel = [(name, mode, "na") for mode, name in product(MODES[:3], RECIPES)]
    panel += list(product(CASES, MODES, ("false", "true")))
    keys = list(product(("1", "2"), runner.PROFILES, panel))
    for arm, pin in PINS.items():
        raw, info = data[arm]
        require(tuple(info[k] for k in ("commit", "tree", "kernel_sha256")) == pin, arm)
        require(info["patched_kernel_sha256"] == PATCHED[arm], (arm, "hooks"))
        require(runner.digest(raw.encode("ascii")) == info["trace_sha256"], arm)
        for key, line in zip(keys, raw.splitlines(), strict=True):
            t, p, (name, mode, ranked) = key
            profile, threads, case, batch, counts, workers, peak, output = line.split("\t")
            require((threads, profile, case, batch) == (t, p, f"{name}-{mode}", ranked), (arm, key))
            calls = json.loads(counts)
            require(calls == expected(arm, name, mode), (arm, key, calls, expected(arm, name, mode)))
            lo, hi = (1, int(t)) if sum(calls[:4]) else (0, 0)
            require(lo <= int(peak) <= int(workers) <= hi, (arm, key, workers, peak))
            k = p, case, ranked
            require(output == tables.setdefault(k, output), (arm, key, "typed table"))
            width = 2 if mode in ("joint", "fixed") else 1
            if ranked == "na":
                rows = json.loads(output)
                require(len(rows) == 6 and rows[0] == [0, 47] and rows[-1] == [0, 23], key)
                words = []
                for i, item in enumerate(rows[1:-1]):
                    means = [0, 0] if i == 2 else [2**64-1]
                    require(item[:-width] == [1, len(means), *means], key)
                    words.append(item[-width:][::-1])  # recipes ask for Spearman first
            else:
                bits, cols, ids, ranks, families, flags = json.loads(output)
                size = 3 if ranked == "true" else 6
                require(len(bits) == width*size and ranks == list(range(size))
                        and families == [1]*size and flags == [0]*size, key)
                if ranked == "false":
                    require(ids == list(range(6)), key)
                    words = [bits[i:i+width] for i in range(0, len(bits), width)]
                    selected = sorted(ids, key=lambda i: (-number(words[i][0], p == "Fp32"), i))[:3]
                    top = [v for i in selected for v in words[i]]
                else:
                    require(ids == selected and bits == top, key)
                require(cols == [v for i in ids for v in (*COMBOS[i], 2**32-1)[:3]], key)
                if ranked == "true":
                    continue
            for i, row in enumerate(words):
                for metric, word in zip({"joint": "mr", "fixed": "fr", "mi": "m", "rank": "r"}[mode],
                                        row, strict=True):
                    c = p, "fit" if name == "warm" else name, i, metric
                    require(word == components.setdefault(c, word), (key, c, "component bits"))
                    score = number(word, p == "Fp32" and ranked != "na")
                    require(math.isfinite(score), (key, c))
                    if metric != "f":
                        ref = oracle(name, i)[metric == "r"]
                        require(abs(score-ref) <= (1e-5 if p == "Fp32" else 1e-12), (key, c, score, ref))
    print("Matched calls per arm", len(keys))
    for name in RECIPES + CASES:
        print(name, "adaptive input rows and retained pairs A then B", *[expected(a, name, "mi")[7:9] for a in PINS])


def build(runner, probe, repo, out):
    runner.require(not out.is_relative_to(repo), "use external scratch")
    runner.require(all(len(r) == len(t) == 40 and len(k) == len(PATCHED[a]) == 64
                       for a, (r, t, k) in PINS.items()), "pin both revisions and hook hashes first")
    out.mkdir()
    data = {"rustc": sp.check_output(["rustc", "-Vv"], text=True), "counters": COUNTERS,
            "probe": runner.digest(probe), "driver": digest(Path(__file__))}
    for arm in PINS:
        with tempfile.TemporaryDirectory(dir=out) as name:
            raw, info = runner.build(repo, arm, Path(name), probe)
        runner.require(info["patched_kernel_sha256"] == PATCHED[arm], (arm, "hooks", info))
        data[arm] = [raw.decode("ascii"), info]
    check(runner, probe, data)
    with lzma.open(out / "native.json.xz", "xb", preset=2) as stream:
        stream.write(json.dumps(data, sort_keys=True).encode())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, help="directory containing rank72.py and rank72.rs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path, nargs="?", const=HERE / "native.json.xz")
    group.add_argument("--build", type=Path, nargs=2, metavar=("REPO", "NEW_DIRECTORY"))
    args = parser.parse_args()
    parent = args.build[0] / "docs/evidence" if args.build else HERE.parent
    kit = setup(args.helper or parent / "v1.1-observed-target-ranks")
    if args.check:
        check(*kit, json.loads(lzma.decompress(args.check.read_bytes())))
    else:
        build(*kit, *(p.resolve() for p in args.build))
