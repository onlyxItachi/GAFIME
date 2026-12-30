"""Rebuild the entire Z32D comparison offline, without wheels or third-party packages."""

import argparse
from datetime import datetime
from hashlib import sha256
from itertools import combinations
import json
import lzma
from pathlib import Path
import random
import runpy
from statistics import median
import struct


ROOT = Path(__file__).resolve().parent
ARCHIVE = "017ca1bb5bafda56bc18187c6390c81a82a5dac5221b21993ebf1111a51d723b"
ARMS = "7a3215c22393e345f40e437577301964e5fc31375ba9f31ddb28f511dde0f8f7"
SUMMARY = "cc886cc6d12f25eb6c44217ef67f430b8175e07b000ed2f2c87c0d75ca36dfa3"
PROTOCOL = "0fa453fae35db73b9c3bfb9e92b5bc03590c52bb701117028db879266e9cb0a5"
WORKER = "c152956ba1cf249a1ee0c17db96e01ff75dcf767b786f3344581e1424f47dc4e"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def wire(value):
    # Historical row, binding and summary hashes include insertion order and LF.
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def stamp(value):
    return digest(wire(value))


require(digest((ROOT / "protocol.py").read_bytes()) == PROTOCOL, "protocol digest")
P = runpy.run_path(str(ROOT / "protocol.py"))
PLAN = P["PLAN"]


def load(path=ROOT / "records.json.xz"):
    require(digest((ROOT / "worker.py").read_bytes()) == WORKER, "worker digest")
    with path.open("rb") as f:
        raw = f.read(131073)
    require(digest(raw) == ARCHIVE, "archive digest")
    payload = lzma.decompress(raw)
    data = json.loads(payload)
    require(wire(data) == payload, "noncanonical capture")
    return data


def seed_witness():
    # Eight balanced signs have two midranks. The magnitude of their rank
    # correlation is the absolute dot product divided by eight. A, B and AB
    # are the only nonconstant signals. Corrected binary MI cannot beat the
    # rank strength at any of the possible distances (0, 2, 4, 6, 8).
    a, b = 0b10101010, 0b11001100
    step = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1

    def mix(k):
        k &= mask
        k = ((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9) & mask
        k = ((k ^ (k >> 27)) * 0x94D049BB133111EB) & mask
        return k ^ (k >> 31)

    hits = []
    directions = []
    for draw in range(33):
        key = 381 ^ (0xA5A5A5A5 * step) ^ (draw * 0xD1B54A32D192ED03)
        stream = mix(key + step)
        y = a
        for i in range(7, 0, -1):
            j = mix(stream + step * (8 - i)) % (i + 1)
            if ((y >> i) ^ (y >> j)) & 1:
                y ^= (1 << i) ^ (1 << j)
        scores = [abs(8 - 2 * (y ^ x).bit_count()) for x in (a, b, a ^ b)]
        for s, combo in zip(scores, ([0], [1], [0, 1]), strict=True):
            if s == 8:
                hits.append([draw, combo])
        ids = sorted(range(3), key=lambda i: -scores[i] if i < 2 else 0)
        random.Random(381).shuffle(ids)
        directions.append([2 * i + j - int(j > i) for i, j in combinations(ids, 2)])
    return hits, directions


def decimal_sign(profile):
    def cast(x, fp32):
        return struct.unpack("<f", struct.pack("<f", x))[0] if fp32 else x

    value = cast(0.1, profile != "fp64")
    total = 0.0
    for _ in range(10):
        total = cast(total + value, profile == "fp32")
    mean = cast(total / 10, profile != "fp64")
    return int(value > mean) - int(value < mean)


def oracle(case, s):
    o = case["oracle"]
    n, w, d = s["family"], s["columns"], s["draws"]
    m = len(PLAN["metrics"][s["metric"]])
    require(o["capacity"] == PLAN["modeled"][s["name"]], "opportunity model")
    require(
        o["checked"] == (m * n if d else 0) and o["draws"] == d == len(o["directed"]),
        "draw coverage",
    )
    groups = o["combos"]
    require(
        len(groups) == n and all(len(c) == 2 for c in groups[w : 2 * w - 1]),
        "descriptor extent",
    )
    order = groups[w] + [c[1] for c in groups[w + 1 : 2 * w - 1]]
    require(
        sorted(order) == list(range(w))
        and groups
        == [[i] for i in range(w)]
        + [list(c) for k in range(2, s["arity"] + 1) for c in combinations(order, k)],
        "descriptor order",
    )
    hits = o["hits"]
    require(
        len(hits) == (n if d else 0)
        and all(
            len(h) == m and all(type(x) is int and 0 <= x <= d for x in h) for h in hits
        ),
        "hit counts",
    )
    for i, h in enumerate(hits):
        c = groups[i]
        if len(c) > 1 and (
            set(c).intersection(s["zero"])
            or (s["shape"] == "empty" and 3 in c)
            or (s["shape"] == "ties" and set(c) == {3, 4})
        ):
            require(h == [d] * m, "zero-product maxT")
    for keys in o["directed"]:
        pairs = set()
        for code in keys:
            require(type(code) is int, "direction code")
            i, j = divmod(code if code >= 0 else -1 - code, w - 1)
            j += int(j >= i)
            pair = tuple(sorted((i, j)))
            filtered = (
                s["shape"] == "masked"
                or (s["shape"] == "empty" and 3 in pair)
                or (s["shape"] == "overflow" and pair == (0, 1))
            )
            require((code < 0) == filtered and pair not in pairs, "directed membership")
            pairs.add(pair)
        require(pairs == set(combinations(range(w), 2)), "pair coverage")
    if s["shape"] == "seed":
        winners, directed = seed_witness()
        require(
            winners == [[32, [0, 1]]] == o["winners"]
            and o["directed"] == directed
            and hits == [[1, 1]] + [[33, 33]] * 6
            and len(o["bootstrap"]) == 64,
            "seed witness",
        )
    if s["shape"] == "decimal":
        require(o["decimal"] == decimal_sign(s["profile"]), "decimal rank")
    passed = not d or s["shape"] == "seed" or any(0 in h for h in hits)
    require(case["proof"]["original"]["decision"] is passed, "threshold decision")


def check_case(item, stage):
    s = PLAN["specs"][item["name"]]
    proof = item["proof"]
    f, d = s["family"], s["draws"]
    require(proof["counters"] == ([f * d, f, f] if d else [0, 0, 0]), "logical work")
    require(proof["changed"] != proof["original"], "target transition")
    ns = item["ns"]
    if stage["kind"] == "check":
        require(ns == {}, "timed proof")
        oracle(item, s)
        return
    require(item["oracle"] is None and tuple(ns) == PLAN["clocks"], "timing extent")
    for k, samples in ns.items():
        require(len(samples) == (3 if k == "warm" else 1), "sample count")
        require(
            all(
                type(w) is int and w > 0 and type(c) is int and c >= 0
                for w, c in samples
            ),
            "clock value",
        )


def timing(pairs, arms):
    summaries = {}
    for case in P["MAIN"]:
        name = case["name"]
        result = {}
        for lane, label in enumerate(("wall", "process")):
            result[label] = {}
            for phase in (*PLAN["clocks"], "compile_first", "update_next"):

                def value(pair, arm):
                    clocks = pair[arm][name]
                    return sum(
                        median(t[lane] for t in clocks[k]) for k in phase.split("_")
                    )

                values = {r: [value(pair, r) for pair in pairs] for r in arms}
                seq = list(zip(*values.values(), strict=True))
                ratios = [a / b if b else None for a, b in seq]
                ok = None not in ratios
                result[label][phase] = dict(
                    median_ns={r: median(v) for r, v in values.items()},
                    range_ns={r: [min(v), max(v)] for r, v in values.items()},
                    paired=median(ratios) if ok else None,
                    envelope=[min(ratios), max(ratios)] if ok else None,
                    paired_delta_ns=median(b - a for a, b in seq),
                    right_faster=sum(a > b for a, b in seq),
                    ties=sum(a == b for a, b in seq),
                    right_slower=sum(a < b for a, b in seq),
                    n=len(seq),
                    ratios=ratios,
                )
        summaries[name] = result
    return summaries


def verify(data):
    require(
        tuple(data) == ("schema", "spec", "guards", "rows") and data["schema"] == 1,
        "schema",
    )
    spec, guards, rows = data["spec"], data["guards"], data["rows"]
    require(stamp(spec) == ARMS, "arm provenance")
    binding = dict(arms_sha256=ARMS, wheels=spec["wheels"])
    require(len(guards) == 12 and len(rows) == 24, "phase inventory")
    proof, files, processes = {}, {}, []
    groups = {"AB": [], "XY": []}
    common = None
    previous = 0
    pids = set()
    for phase, g in zip(PLAN["phases"], guards, strict=True):
        ix = phase["index"]
        require(
            g["index"] == ix
            and g["rc"] == 0
            and 0 < g["elapsed"] <= PLAN["guard"]["seconds"]
            and g["minram"] > PLAN["guard"]["mem"]
            and g["mindisk"] >= g["start"]["soft"],
            "guard outcome",
        )
        lo, hi = [
            int(datetime.fromisoformat(g[k]["ts"]).timestamp())
            for k in ("start", "end")
        ]
        pair, swap = {}, set()
        for role in phase["order"]:
            name = f"{ix:02d}-{role}.json"
            require(name in rows, "missing worker")
            row = rows[name]
            require(
                row["role"] == role
                and row["phase"] == ix
                and row["binding"] == stamp(binding),
                "arm assignment",
            )
            identity = row["identity"]
            pid = identity["pid"]
            arm = spec["wheels"]["B" if role == "B" else "A"]["artifact"]
            helpers = PLAN["helpers"]
            require(
                identity
                == dict(
                    source=arm["source"],
                    wheel=arm["wheel"],
                    extension=arm["native"],
                    runner=helpers["time_draw_axes.py"],
                    helper=helpers["time_core_statistics.py"],
                    cpu=[2],
                    pid=pid,
                    python="3.15.3",
                    numpy="2.5.5",
                    rayon="1",
                    cache_size="1",
                ),
                "worker identity",
            )
            common = common or row["common"]
            require(
                row["common"] == common
                and common["runner"] == WORKER
                and common["protocol"] == PROTOCOL
                and common["threads"] == PLAN["threads"],
                "runtime settings",
            )
            require(
                type(pid) is int
                and pid > 0
                and pid not in pids
                and previous
                < row["spawn_ns"]
                < row["start_ns"]
                < row["end_ns"]
                < row["finish_ns"]
                and lo * 10**9 <= row["spawn_ns"]
                and row["finish_ns"] < (hi + 1) * 10**9,
                "process order",
            )
            previous = row["finish_ns"]
            pids.add(pid)
            swap.update((row["swap_start"], row["swap_end"]))
            require(len(swap) == 1 and row["peak_kib"] > 0, "swap-out or RSS")
            files[name] = stamp(row)
            processes.append(
                dict(
                    file=name,
                    peak_kib=row["peak_kib"],
                    swap_start=row["swap_start"],
                    swap_end=row["swap_end"],
                    elapsed_ns=row["finish_ns"] - row["spawn_ns"],
                )
            )
            require([i["name"] for i in row["cases"]] == phase["cases"], "case order")
            pair[role] = {}
            for item in row["cases"]:
                key = item["name"]
                check_case(item, phase)
                if phase["kind"] == "check":
                    require(proof.setdefault(key, item) == item, "cross-arm proof")
                else:
                    require(item["proof"] == proof[key]["proof"], "timed report")
                    pair[role][key] = item["ns"]
        if phase["kind"] == "time":
            groups["AB" if "B" in pair else "XY"].append(pair)
    require(list(files) == list(rows) and len(proof) == 24, "worker inventory")
    comparison = {k: {"all": timing(v, k)} for k, v in groups.items()}
    for order in ("AB", "BA"):
        selected = [pair for pair in groups["AB"] if "".join(pair) == order]
        require(len(selected) == 4, "order balance")
        comparison["AB"][order + "_order"] = timing(selected, "AB")
    summary = dict(
        spec=spec,
        binding=binding,
        plan=PLAN,
        common=common,
        proof=proof,
        guards=guards,
        files=files,
        processes=processes,
        comparison=comparison,
    )
    require(stamp(summary) == SUMMARY, "sealed summary digest")
    return summary


def table(summary):
    ab = summary["comparison"]["AB"]
    aa = summary["comparison"]["XY"]["all"]
    for name, data in ab["all"].items():
        warm = data["wall"]["warm"]
        a, b = warm["median_ns"].values()
        cpu = data["process"]["warm"]["paired"]
        ab_first, ba_first = (
            ab[o + "_order"][name]["wall"]["warm"]["paired"] for o in ("AB", "BA")
        )
        x, y = aa[name]["wall"]["warm"]["ratios"]
        yield (
            f"| {name} | {a / 1e6:.4f} | {b / 1e6:.4f} | {warm['paired']:.3f} | "
            f"{warm['right_faster']}/8 | {cpu:.3f} | {ab_first:.3f} | {ba_first:.3f} | "
            f"{x:.3f} | {y:.3f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="original summary in compact JSON"
    )
    args = parser.parse_args()
    result = verify(load())
    if args.json:
        import sys

        sys.stdout.buffer.write(wire(result))
    else:
        print("\n".join(table(result)))
