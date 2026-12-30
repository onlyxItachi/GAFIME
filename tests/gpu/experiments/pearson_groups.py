"""Build and verify the isolated n=1024 CUDA Pearson support-group fixture.

Run with --header to write pearson_groups_fixture.cuh to stdout.
Use --check verify FILE or --check bench FILE. The default is CPU-only.
"""

import argparse
import hashlib
import itertools
import json
import math
import struct
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

# Source at b3172e41a7ad5be6a4afd4862ce0d307f7e911ca, normalized LF.
MODEL = "3646c0ef6f69f8817395cda8d162e571418d1af56cc4f16f3f01cd5258844c90"
SCHEDULE = "a13b1ea9a7532866d9351679faac095614d9806bddc869e3bca28d6e2f6a86fe"
N, WIDTH, DRAWS = 1024, 32, 20
K = (128, 448)
ARMS = ("cell", "group", "cut")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def word(v):
    return struct.pack(">d", v).hex()


def pack(columns):
    for x in columns:
        for i in range(0, N, 32):
            yield sum(1 << b for b in range(32) if i + b in x)


def bitmask(seq):
    return sum(int(ok) << i for i, ok in enumerate(seq))


def fixture(path):
    model_file = path / "pearson_inverse_cut.py"
    data = model_file.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == MODEL, "inverse oracle has changed")
    ns = {"__name__": "pearson_inverse_cut", "__file__": str(model_file)}
    exec(compile(data, str(model_file), "exec"), ns)
    model = SimpleNamespace(**ns)
    ref = model.reference(path / "permutation_pearson_oracle.py")
    y = set(range(256))
    xs = [set(range(44)) | set(range(256, 340))]
    for j in range(1, WIDTH):
        xs.append(
            {
                i
                for i in range(N)
                if ((i * (2 * j + 13) + 73 * j + 101) & 1023) < K[j % 2]
            }
        )
    require([len(x) for x in xs] == list(K) * 16, "support classes")
    orders = [ref["cuda_order"](N, i) for i in range(DRAWS)]
    encoded = b"".join(struct.pack("<1024H", *o) for o in orders)
    require(hashlib.sha256(encoded).hexdigest() == SCHEDULE, "ABI 1.1 order words")
    draws = [{i for i, v in enumerate(o) if v in y} for o in orders]
    ds = [model.denominator(N, k, len(y)) for k in K]
    scales = [N * d for d in ds]

    def nums(z):
        return [N * len(x & z) - len(x) * len(y) for x in xs]

    def scores(a):
        return [(v / N) / ds[j % 2] for j, v in enumerate(a)]

    def exact(a):
        return [
            Fraction(v * v, K[j % 2] * (N - K[j % 2]) * 256 * 768)
            for j, v in enumerate(a)
        ]

    obs = nums(y)
    q = scores(obs)[0]
    rows = list(map(nums, draws))
    values = list(map(scores, rows))
    require(
        q.hex() == "0x1.4f2ec413cb52bp-4" and max(map(abs, scores(obs))) == q,
        "top observation",
    )
    lower = math.nextafter(q, 0.0)
    require(
        values[16][5] == lower
        and exact(rows[16])[5] == exact(obs)[0] == Fraction(3, 448),
        "hidden tie",
    )
    require(rows[16][5] == 18432, "hidden covariance")

    # The pinned ideal helper allows eight columns. Wider families use fractions.
    def vec(s):
        return [float(i in s) for i in range(N)]

    require(
        ref["ideal_hits"](list(map(vec, xs[:8])), vec(y), orders) == [1] + [20] * 7,
        "ideal family",
    )
    ideal = {}
    for width, expected in ((8, "0" * 20), (32, "01000000011100000101")):
        native = "".join(str(int(max(map(abs, v[:width])) >= q)) for v in values)
        ideal[width] = bitmask(max(exact(a)[:width]) >= exact(obs)[0] for a in rows)
        require(
            native == expected and ideal[width] == int(expected[::-1], 2) + (1 << 16),
            "decision strings",
        )

    # The first two cases use X0's actual word. Include both directions of
    # ordinary rounded-product error, a repeated request and inactive tails.
    miss = max(map(abs, values[11][:8]))
    hit = math.nextafter(max(map(abs, values[2][:8])), math.inf)
    specs = [
        (8, 20, q),
        (32, 20, q),
        (7, 17, -lower),
        (9, 19, math.nextafter(q, math.inf)),
        (31, 1, -0.0),
        (31, 20, 1.0),
        (8, 16, lower),
        (8, 17, lower),
        (8, 17, q),
        (8, 20, miss),
        (8, 20, hit),
        (32, 20, -q),
        (8, 20, q),
    ]
    cases = []
    for width, draw_count, observed in specs:
        level = abs(observed)
        cuts = [model.integer_cut(N, d, observed) for d in ds]
        masks = []
        for g, s in enumerate(scales):
            b = int(level * s)
            require(cuts[g] == b + (b / s < level), "rounded product correction")
            if level:
                midpoint = (Fraction(level) + Fraction(math.nextafter(level, 0.0))) / 2
                require(
                    cuts[g] == math.floor(midpoint * Fraction(s)) + 1, "rational cutoff"
                )
            # Includes every attainable overlap, whether sampled here or not.
            for h in range(min(K[g], 256) + 1):
                a = abs(N * h - K[g] * 256)
                require(
                    (a >= cuts[g]) == ((a / N) / ds[g] >= level), "attainable overlap"
                )
            masks.append(
                bitmask(
                    max(map(abs, v[g:width:2])) >= level for v in values[:draw_count]
                )
            )
        combined = masks[0] | masks[1]
        count = combined.bit_count()
        naive = bitmask(
            any(abs(a) >= level * scales[j % 2] for j, a in enumerate(row[:width]))
            for row in rows[:draw_count]
        )
        cases.append(
            dict(
                width=width,
                draws=draw_count,
                q=word(observed),
                cuts=cuts,
                masks=masks,
                hits=count,
                p=word((count + 1) / (draw_count + 1)),
                rn_mask=naive,
            )
        )
    require(cases[0]["cuts"] == [12288, 18433], "observed cuts")
    for index, draw, ok in ((9, 11, True), (10, 2, False)):
        c = cases[index]
        require(
            bool((c["masks"][0] | c["masks"][1]) & (1 << draw)) == ok
            and bool(c["rn_mask"] & (1 << draw)) != ok,
            "rounded-product counterexample",
        )
    return xs, draws, values, cases, ideal


def header(xs, draws, values, cases):
    print("// Generated by pearson_groups.py from the SHA-256-bound schedule.")
    for label, vectors in (("X", xs), ("Y", draws)):
        print(f"constexpr unsigned k{label}[] = {{")
        for i, v in enumerate(pack(vectors)):
            print(f"0x{v:08x}u,", end="\n" if i % 8 == 7 else " ")
        print("};")
    print("constexpr unsigned long long kScores[] = {")
    for row in values:
        for j, v in enumerate(row):
            print(f"0x{word(v)}ull,", end="\n" if j % 4 == 3 else " ")
    print("};\nconstexpr Case kCases[] = {")
    for c in cases:
        print(
            "    {%d, %d, 0x%sull, {%d, %d}, {%d, %d}},"
            % (c["width"], c["draws"], c["q"], *c["cuts"], *c["masks"])
        )
    print("};")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate receipt field")
    return obj


def check(records, cases, mode):
    verify = [(i, arm, -1) for i in range(len(cases)) for arm in ARMS]
    bench = [
        (i, arm, r)
        for i in (0, 1)
        for r, order in enumerate(itertools.permutations(ARMS))
        for arm in order
    ]
    require(mode in ("verify", "bench"), "expected verify or bench")
    expected = verify if mode == "verify" else verify + bench
    require(len(records) == len(expected), "incomplete driver mode")
    for row, (i, arm, r) in zip(records, expected, strict=True):
        target = {k: v for k, v in cases[i].items() if k != "rn_mask"}
        require(type(row) is dict, "expected driver object")
        if arm != "cut":
            target["cuts"] = []
        target.update(case=i, arm=arm, round=r)
        if r >= 0:
            for key in ("plan_ns", "request_ns", "batch_ns"):
                v = row.get(key)
                require(type(v) is int and 0 <= v < 2**63, key)
                target[key] = v
            require(
                row["request_ns"] >= row["plan_ns"] and row["batch_ns"] > 0, "clocks"
            )
        require(
            json.dumps(row, sort_keys=True) == json.dumps(target, sort_keys=True),
            "driver receipt",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).parent)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--header", action="store_true")
    mode.add_argument("--check", nargs=2, metavar=("MODE", "FILE"))
    args = parser.parse_args()
    xs, draws, values, cases, ideal = fixture(args.helpers)
    if args.header:
        header(xs, draws, values, cases)
    elif args.check:
        kind, filename = args.check
        with Path(filename).open("rb") as source:
            data = source.read(65537)
        require(
            len(data) <= 65536 and data.endswith(b"\n"),
            "invalid receipt size or ending",
        )
        records = [
            json.loads(line, object_pairs_hook=unique) for line in data.splitlines()
        ]
        check(records, cases, kind)
        print(f"PASS {len(records)} driver records")
    else:
        print(json.dumps(dict(cases=cases, ideal_top_masks=ideal), indent=2))


if __name__ == "__main__":
    main()
