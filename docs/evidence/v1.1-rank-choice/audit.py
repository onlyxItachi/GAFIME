"""Offline replay of the three installed rank-choice witnesses. See README.md."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path

ARCHIVE = Path(__file__).with_name("workers.json.xz")
PIN = "9f00b7862b15eb1311076216201a948b331cdb0286b1039cd997c53e12c4c6de"
N, SEED, SWAP = 524291, 7, [13731, 109852]
PROBE = "30dc2ef91c781345115f19966422ca151c4a12c5"
SCRIPTS = dict(
    probe="core_rank_selection.py",
    runner="time_draw_axes.py",
    helper="time_core_statistics.py",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    data = ARCHIVE.read_bytes()
    require(sha256(data).hexdigest() == PIN, "archive bytes")
    return json.loads(lzma.decompress(data))


def workers(archive):
    require(
        archive["probe"] == PROBE and set(archive["workers"]) == set("QHR"),
        "fixture set",
    )
    runs = {}
    for arm in "QHR":
        rec = archive["workers"][arm]
        raw = rec["raw"].encode()
        require(sha256(raw).hexdigest() == rec["witness_sha256"], "worker bytes")
        run = runs[arm] = json.loads(raw)
        env = run["env"]
        for field in ("source", "wheel", "extension"):
            require(rec[field] == env[field], field)
        require(
            all(env[k] == v for k, v in archive["files"].items()), "driver identity"
        )
        require(
            (env["cpu"], env["rayon"], env["cache_size"]) == ([2, 3], "2", "1"),
            "worker settings",
        )
        require((run["rows"], run["seed"], run["swap"]) == (N, SEED, SWAP), "fixture")
        build, launch = rec["build"], rec["launch"]
        require(
            launch["name"] == f"select-{arm}-1" and build["finish"] <= launch["start"],
            "launch identity",
        )
        for event in (build, launch):
            require(
                event["start"] < event["finish"]
                and event["rc"] == 0
                and event["reason"] is None,
                "guard",
            )
        require([c["precision"] for c in run["cases"]] == ["mixed", "fp64"], "profiles")
    for field in ("pid", "source", "wheel", "extension"):
        require(
            len({r["env"][field] for r in runs.values()}) == 3, "duplicate " + field
        )
    return runs


def untied(n):
    return n * (n * n - 1) // 3


XX, YY = untied(N), untied(N) - (N - 1)
OBS = [XX, YY, YY]
CONTROL = [[YY, YY, YY], [0, YY, 0]]
FOIL = [YY, YY, YY - (4 * 64) ** 2]


def strength(triple):
    xx, yy, xy = triple
    require(
        all(type(x) is int for x in triple) and xx >= 0 and yy > 0 and xy**2 <= xx * yy,
        "moments",
    )
    return Fraction(xy**2, xx * yy) if xx else Fraction(0)


def scores(row):
    values = [float.fromhex(s) for s in row["scores"]]
    require(row["scores"] == [v.hex() for v in values], "binary64 spelling")
    for v, t in zip(values, row["exact"], strict=True):
        # This loose screen catches a swapped column. All ordering below is exact.
        ideal = math.copysign(math.sqrt(strength(t)), t[2])
        require(abs(v) <= 1 and abs(v - ideal) < 2e-10, "geometry")
    require(row["top"] == max(range(len(values)), key=values.__getitem__), "named top")
    return values


def decisions(case, arm):
    selection, test = case["selection"], case["maxT"]
    require(selection["exact"] == [OBS, *CONTROL], "selection moments")
    ideal = list(map(strength, selection["exact"]))
    require(
        ideal[2] < ideal[0] < ideal[1] and selection["ideal_top"] == 1,
        "strict ideal order",
    )
    observed, perfect, constant = scores(selection)
    require(
        perfect == 1 and constant == 0 and (observed == 1) == (arm == "R"),
        "selection split",
    )
    require(
        case["pattern"] == ("ordered" if arm == "R" else "grouped"), "recorded pattern"
    )
    require(
        test["exact"][0] == OBS and test["exact"][1][:2] == [YY, YY], "observed pair"
    )
    require(
        strength(test["exact"][1]) < ideal[0]
        and scores(test)[0] == observed
        and test["top"] == 0,
        "cutoff",
    )
    require([d["draw"] for d in test["draws"]] == list(range(20)), "draw sequence")
    require(len({d["target"] for d in test["draws"]}) == 20, "target hashes")
    hits, exact_hits = [], []
    for j, draw in enumerate(test["draws"]):
        a, b = draw["exact"]
        require(a[:2] == [XX, YY] and b[:2] == [YY, YY], "draw axes")
        values = scores(draw)
        maximum = max(map(abs, values))
        require(maximum.hex() == draw["maximum"], "absolute maximum")
        if j == 0:
            require(
                b == FOIL and strength(a) < ideal[0] < strength(b) < 1,
                "draw zero proof",
            )
            require(
                abs(values[0]) < observed and values[1] == maximum, "hidden maximum"
            )
        if maximum >= abs(observed):
            hits.append(j)
        if max(strength(a), strength(b)) >= ideal[0]:
            exact_hits.append(j)
    require(test["hits"] == hits == ([] if arm == "R" else [0]), "measured hits")
    require(test["ideal_hits"] == exact_hits == [0], "rational hits")
    for p, (count, threshold) in zip(
        test["prefixes"], [(1, 0.5), (20, 0.05)], strict=True
    ):
        require((p["count"], p["threshold"]) == (count, threshold), "prefix")
        require(p["scores"] == test["scores"] and p["top"] == 0, "prefix observation")
        measured = (1 + sum(j < count for j in hits)) / (count + 1)
        exact = Fraction(1 + sum(j < count for j in exact_hits), count + 1)
        require(
            p["p"] == measured.hex() and p["signal"] is (measured <= threshold),
            "public decision",
        )
        require(
            p["ideal_p"] == str(exact) and p["ideal_signal"] is (exact <= threshold),
            "rational decision",
        )


def replay(runs):
    require(untied(300079) <= 2**53 < untied(300080), "consecutive integer bound")
    require(XX * FOIL[2] ** 2 > YY**3, "draw zero strict hit")
    for arm, run in runs.items():
        for i, case in enumerate(run["cases"]):
            decisions(case, arm)
            reference = runs["Q"]["cases"][i]["maxT"]
            require(reference["exact"] == case["maxT"]["exact"], "observed input")
            for a, b in zip(reference["draws"], case["maxT"]["draws"], strict=True):
                require(
                    (a["target"], a["exact"]) == (b["target"], b["exact"]),
                    "draw identity",
                )
        mixed, fp64 = run["cases"]
        require(mixed["selection"] == fp64["selection"], "profile selections")
        require(
            mixed["maxT"]["prefixes"] == fp64["maxT"]["prefixes"], "profile decisions"
        )
        for a, b in zip(mixed["maxT"]["draws"], fp64["maxT"]["draws"], strict=True):
            require(
                a["scores"] == b["scores"] and a["exact"] == b["exact"], "profile draws"
            )
    require(runs["Q"]["cases"] == runs["H"]["cases"], "Q/H parity")
    q, r = (runs[arm]["cases"][0]["maxT"] for arm in "QR")
    pairs = list(zip(q["draws"], r["draws"], strict=True))
    changed = sum(
        x != y for a, b in pairs for x, y in zip(a["scores"], b["scores"], strict=True)
    )
    require(
        changed == 39 and sum(a["maximum"] != b["maximum"] for a, b in pairs) == 19,
        "replayed differences",
    )
    gap = float.fromhex(r["scores"][0]) - float.fromhex(q["scores"][0])
    require(
        gap > 2e-12 and q["draws"][0]["maximum"] == r["draws"][0]["maximum"],
        "threshold change",
    )
    return gap


def regenerate(runs, indices):
    """Rebuild data and both f64 reductions. No import of the measured runner."""
    import numpy as np

    # Independent vectorized SplitMix64 words followed by serial Fisher-Yates.
    def mix(z):
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    y = np.arange(N, dtype=np.int64) // 2

    def shuffle(index):
        step = 0x9E3779B97F4A7C15
        state = SEED ^ (step * 0xA5A5A5A5) ^ (index * 0xD1B54A32D192ED03)
        base = mix(np.array([(state + step) % (1 << 64)], dtype=np.uint64))
        words = mix(base + np.arange(1, N, dtype=np.uint64) * step)
        targets = (words % np.arange(N, 1, -1, dtype=np.uint64)).tolist()
        values = y.tolist()
        for i, j in zip(range(N - 1, 0, -1), targets, strict=True):
            values[i], values[j] = values[j], values[i]
        return np.asarray(values, dtype=np.int64)

    def pair(a):
        # Two copies at positions 2a and 2a+1, except the last singleton.
        return 4 * a + 2 - N - (a == N // 2)

    def moment(products):
        # One integer unit is 1/4. For this N, 16 alternating lanes leave
        # a three-row scalar tail. Certify each lane before substituting its
        # integer sum. The length check below prevents int64 overflow.
        blocks = products[:-3].reshape(-1, 16)
        require(np.abs(blocks).sum(axis=0).max() <= 2**53, "lane bound")
        lanes = blocks.sum(axis=0).astype(np.float64)
        for half in (8, 4, 2, 1):
            lanes = lanes[:half] + lanes[half:]
        grouped = float(lanes[0])
        for val in products[-3:]:
            grouped += float(val)
        ordered = float(np.add.accumulate(products, dtype=np.float64)[-1])
        return int(products.sum()), ordered, grouped

    def finish(a, b, c):
        return max(-1.0, min(1.0, c / math.sqrt(a * b))) if a and b else 0.0

    def compare(x, z, row, column):
        exact, ordered, grouped = zip(
            *(moment(a) for a in (x * x, z * z, x * z)), strict=True
        )
        if list(exact) == OBS:
            a, b, c = ordered
            require(
                ordered == (48039220663441792, 48039220662539392, 48039220663344784),
                "row moments",
            )
            require(
                (c / math.sqrt(a * b)).hex() == "0x1.00000000081b5p+0",
                "row-order saturation",
            )
        for arm in "QHR":
            record = row(runs[arm]["cases"][0])
            require(list(exact) == record["exact"][column], "recreated integer moments")
            value = finish(*(ordered if arm == "R" else grouped))
            require(value.hex() == record["scores"][column], f"{arm} modeled score")

    require(N * (N - 1) ** 2 < 2**63 and N % 16 == 3, "model bounds")
    u, v = 2 * np.arange(N, dtype=np.int64) + 1 - N, pair(y)
    draw0 = shuffle(0)
    require(draw0[SWAP].tolist() == [0, 64], "swap anchors")
    w = pair(draw0)
    w[SWAP] = w[SWAP[::-1]]
    for col, x in enumerate((u, v, np.zeros_like(u))):
        compare(x, v, lambda c: c["selection"], col)
    for col, x in enumerate((u, w)):
        compare(x, v, lambda c: c["maxT"], col)
    for j in sorted({0, *indices}):
        values = draw0 if j == 0 else shuffle(j)
        for case, dtype in zip(runs["Q"]["cases"], ("<f4", "<f8"), strict=True):
            digest = sha256(values.astype(dtype)).hexdigest()
            require(case["maxT"]["draws"][j]["target"] == digest, "draw target")
        z = pair(values)
        for col, x in enumerate((u, w)):
            compare(x, z, lambda c, i=j: c["maxT"]["draws"][i], col)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restore", type=Path, help="new directory for three original witness files"
    )
    parser.add_argument("--check-sources", type=Path, metavar="REPO")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--draw",
        type=int,
        choices=range(20),
        nargs="+",
        help="also regenerate draw 0 and these draws",
    )
    mode.add_argument(
        "--full", action="store_true", help="regenerate all 20 draws with NumPy"
    )
    args = parser.parse_args()
    archive = load()
    if args.check_sources:
        for key, name in SCRIPTS.items():
            path = args.check_sources / "tests" / "release_measure" / name
            require(
                sha256(path.read_bytes()).hexdigest() == archive["files"][key], name
            )
    runs = workers(archive)
    gap = replay(runs)
    if args.full or args.draw:
        indices = list(range(20)) if args.full else args.draw
        regenerate(runs, indices)
        print("Regenerated", len({0, *indices}), "draws plus the observations")
    if args.restore:
        args.restore.mkdir()
        for arm, rec in archive["workers"].items():
            (args.restore / f"{arm}.json").write_bytes(rec["raw"].encode())
    print("Q, H and R verified for mixed and fp64. Observed cutoff gap", gap)
    for arm, run in runs.items():
        case = run["cases"][0]
        print(
            arm,
            "top",
            case["selection"]["top"],
            "hits",
            case["maxT"]["hits"],
            "p",
            [float.fromhex(p["p"]) for p in case["maxT"]["prefixes"]],
        )


if __name__ == "__main__":
    main()
