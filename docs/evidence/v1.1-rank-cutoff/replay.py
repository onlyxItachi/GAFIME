"""Reconcile historical Core rank-cutoff workers without executing any archived code."""

import argparse
import json
import lzma
import math
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

FILE = Path(__file__).with_name("workers.json.xz")
ARCHIVE = "55306d7ff0a11776d9ed97cc57cfb87db244b38af6d85a28815451ee9c5b8680"
SOURCES = {
    "Q": "a1865700e3764b4a909a60dc12b3c063e67747c7",
    "P": "902d7aae39db61e7bac5b13df8a4f98618dc6206",
    "PH": "51529db7509b4986687c4bc6e70589b04a15a4b4",
}
RUNNER = "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f"
HELPER = "705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd"
N = 300080
M = N - 1
X = N * (N * N - 1) // 3
Y = X - N
R = M * (M * M - 1) // 3 - (N - 2)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(blob):
    return sha256(blob).hexdigest()


def load(blob):
    check(digest(blob) == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def guard(item, label):
    check(
        item["name"] == "guard-cold-" + label
        and item["rc"] == 0
        and item["reason"] is None,
        "guard status",
    )
    a, b = map(datetime.fromisoformat, (item["start"], item["finish"]))
    check(a <= b, "guard order")
    return a, b


def reconcile(bundle):
    expected = dict(
        cpu=[2, 3],
        rayon="2",
        cache_size="1",
        reverse=False,
        helper=HELPER,
        runner=RUNNER,
        probe=digest(bundle["scripts"]["guard-cold.py"].encode()),
        python="3.15.3",
        numpy="2.5.5",
    )
    profiles, lines, pids = {}, [], set()
    end, _ = guard(bundle["compare"]["guard"], "compare")
    for arm, src in SOURCES.items():
        build = bundle["builds"][arm]
        check(
            build["source"] == src
            and build["installed"]
            == "INSTALLED WHEEL: PASS version=1.0.0 backend=v1-rust-cpu",
            "build",
        )
        expected.update({k: build[k] for k in ("source", "tree", "wheel", "extension")})
        for profile in ("mixed", "fp64"):
            label = f"{arm}-{profile}"
            entry = bundle["workers"][label]
            check(guard(entry["guard"], label)[1] <= end, "worker time")
            raw = entry["raw"]
            obj = json.loads(raw)
            check(
                raw
                == json.dumps(
                    obj, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                + "\n"
                and digest(raw.encode()) == entry["sha256"],
                "worker bytes",
            )
            lines.append(f"{arm} {profile} {entry['sha256']}")
            pid = obj["env"]["pid"]
            check(
                obj["arm"] == arm
                and obj["profile"] == profile
                and pid > 0
                and pid not in pids
                and obj["env"] == dict(expected, pid=pid),
                "worker identity",
            )
            pids.add(pid)
            data = obj["data"]
            check(data == profiles.setdefault(profile, data), "cross-arm data")
    lines.append(json.dumps(profiles["mixed"]["public"], separators=(",", ":")))
    check(
        len(bundle["workers"]) == 6 and bundle["compare"]["stdout"] == lines,
        "comparison",
    )
    for data in profiles.values():
        rows = data["observed"] + sum(data["draws"], [])
        check(
            len({row["target"] for row in rows}) == 67
            and data["observed"][1] == data["draws"][0][0],
            "target reuse",
        )
        for row in rows:
            row.pop("target")
        data.pop("features")
    check(profiles["mixed"] == profiles["fp64"], "cross-profile data")
    return profiles["mixed"], lines[:-1]


def strength(t):
    a, b, c = t
    return Fraction(c * c, a * b)


def fixed_mi(table, k):
    n = N - k
    check(
        len(table) == 4 and all(type(c) is int and c >= 0 for c in table),
        "joint counts",
    )
    x = [sum(table[:2]), sum(table[2:])]
    y = [sum(table[::2]), sum(table[1::2])]
    check(
        x == [[225060, 75020], [150039, 150040]][k]
        and sorted(y) == [150040 - k, 150040],
        "marginals",
    )
    info = math.fsum(
        (c / n) * math.log((c * n) / (x[i // 2] * y[i % 2]))
        for i, c in enumerate(table)
        if c
    )
    return max(0, info - 0.5 / n) / math.log(2)


def maxima(row):
    scores = row["scores"]
    check([len(v) for v in scores] == [2, 2], "score shape")
    for k, ((a, b, c), table, (r, f)) in enumerate(
        zip(row["moments"], row["joint"], scores, strict=True)
    ):
        check(
            (a, b) == [(X, Y), (R, R)][k] and type(c) is int and c * c <= a * b,
            "doubled moments",
        )
        check((c / math.sqrt(float(a) * float(b))).hex() == r, "rank bits")
        check(abs(fixed_mi(table, k) - float.fromhex(f)) < 5e-15, "fixed MI")
    best = [
        max(abs(float.fromhex(v)) for v in col) for col in zip(*scores, strict=True)
    ]
    check([v.hex() for v in best] == row["maximum"], "metric maxima")
    return best


def decisions(data):
    a, b = data["observed"]
    check(
        R + N - 2 <= 2**53 < X
        and a["moments"][0] == [X, Y, Y]
        and b["moments"][1] == [R, R, 360**2 - R],
        "cutoff geometry",
    )
    # Draw zero, with one member of a +2 tie removed. Dropping that row
    # without reranking leaves sum -2 and shifts M-1 entries by one vs q.
    ss = Y - 4
    qs = (ss + R - (M - 1)) // 2
    stale = Fraction(M * (360**2 - qs) ** 2, R * (M * ss - 4))
    check(
        stale == Fraction(b["stale2"])
        and max(stale, strength(b["moments"][0]))
        < Fraction(Y, X)
        < strength(b["moments"][1]),
        "stale witness",
    )
    check(
        [len(r) for r in data["public"]] == [2, 2]
        and [len(r) for r in data["draws"]] == [33, 33]
        and b == data["draws"][0][0],
        "draw family",
    )
    result = {}
    for j, (obs, rows) in enumerate(zip((a, b), data["draws"], strict=True)):
        maxima(obs)
        best = [maxima(r) for r in rows]
        hits = [0] if j == 0 else []
        cutoff = strength(obs["moments"][j])
        exact = [
            i for i, r in enumerate(rows) if max(map(strength, r["moments"])) >= cutoff
        ]
        wrong = [
            i
            for i, r in enumerate(rows)
            if max(strength(r["moments"][0]), Fraction(r["stale2"])) >= cutoff
        ]
        check(exact == hits and not wrong, "rational rank hits")
        check(sum(v[1] > 0 for v in best) == 17, "nonzero MI")
        values = [[float.fromhex(v) for v in row] for row in obs["scores"]]
        for m in range(2):
            actual = [i for i, v in enumerate(best) if v[m] >= abs(values[j][m])]
            check(actual == hits, "inclusive family hits")
        p = (len(hits) + 1) / 34
        for width, view in enumerate(data["public"], 1):
            top = max(range(2), key=lambda i: max(map(abs, values[i][:width])))
            signed = max(range(2), key=lambda i: values[i][0])
            check(
                top == j
                and signed == 0
                and view[j]
                == dict(
                    scores=[v[:width] for v in obs["scores"]],
                    p=[p.hex()] * width,
                    signal=p <= 0.05,
                    signed=signed,
                    top=top,
                ),
                "public decision",
            )
        result["AB"[j]] = dict(
            top=j, inclusive_hits=hits, stale_rank_hits=wrong, p=p, signal=p <= 0.05
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="optional checkout for helper comparison"
    )
    args = parser.parse_args()
    if args.source:
        root = args.source / "tests/release_measure"
        for name, pin in [
            ("time_draw_axes.py", RUNNER),
            ("time_core_statistics.py", HELPER),
        ]:
            check(digest((root / name).read_bytes()) == pin, "source " + name)
    data, workers = reconcile(load(FILE.read_bytes()))
    print(json.dumps(dict(workers=workers, targets=decisions(data)), indent=2))
