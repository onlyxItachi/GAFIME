"""Verify two installed adaptive-MI panels without executing the captured worker or wheels."""

import argparse
from datetime import datetime, timezone
from hashlib import sha1, sha256
import json
import lzma
import math
from pathlib import Path
import re
from statistics import median
import struct
import sys


ARCHIVE = "e0b46894b46fbda0aa1d4092d104cebba879144922e118edab0c0572ee9b5e92"
PROVENANCE = "e1cd37e6c643dec5ec43e28653aa7977d7a57d12fa9463a3ab120e5cbc1e49a9"
GUARDS = "de16eb1f5126d1e26f9fe74039e1b86ac04ec093578284ffac41e8ecdcb49398"
SEEDS = {"initial": [4109, 10133], "followup": [6113, 27077, 55411, 10789]}
FIRST = {
    "shapes": "n2047 n2048 n2049 n4609 n8192 n18439 n32768 n73727 n73728 n135193 cap17",
    "draws": "fp32 mixed fp64 joint fixed gaussian",
    "controls": "balanced thirdx thirdy narrowx narrowy rect holes16 holes96 rounded",
}
RETEST = "mixed rounded gaussian rect holes16 n135193".split()
CLOCKS = ("compile", "first", "warm", "update", "next", "eager")
BINS = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
WIDTH = 6


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def pin(obj):
    body = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return digest((body + "\n").encode())


def valid(value):
    return bool(re.fullmatch("[a-f0-9]{64}", value))


def load(raw):
    check(digest(raw) == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(raw))


def verify_source(p, roots):
    for arm, root in zip(("J2", "J3"), roots, strict=True):
        for name, expected in p["builds"][arm]["blobs"].items():
            data = (root / name).read_bytes()
            blob = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False)
            check(blob.hexdigest() == expected, f"{arm} source {name}")
        for name, expected in p["helpers"].items():
            check(
                digest((root / "tests/release_measure" / name).read_bytes())
                == expected,
                f"{arm} helper {name}",
            )


def schedule(phase):
    if phase in FIRST:
        keys = FIRST[phase].split()
        for i in range(4):
            cut = len(keys) // 2 if i >= 2 else 0
            seq = keys[cut:] + keys[:cut]
            for k in reversed(seq) if i % 2 else seq:
                arms = ("J2", "J3") if (keys.index(k) + i) % 2 else ("J3", "J2")
                yield k, i + 1, arms
    else:
        w = ("first", "second").index(phase)
        orders = ("ABba", "BAab", "abBA", "baAB")
        labels = dict(A="J2", B="J3", a="J2t", b="J3t")
        for i, cut in enumerate(((0, 3, 1, 4), (2, 5, 4, 1))[w]):
            for k in RETEST[cut:] + RETEST[:cut]:
                seq = orders[3 - i if (RETEST.index(k) + w) % 2 else i]
                yield k, 4 * w + i + 1, tuple(labels[c] for c in seq)


def axis_record(rec, spec, column, changed, score):
    kind = spec["kind"]
    n = spec["n"] - (column + 1 if kind.startswith("holes") else 0)
    bins = max(b for b in BINS if b <= spec["cap"] and 8 * b * b <= n)
    x, y, rx, cy = (rec[k] for k in ("nx", "ny", "rx", "cy"))
    check(
        rec["n"] == n and rec["bins"] == bins and 2 <= min(x, y) <= max(x, y) <= bins,
        "paired rows or template",
    )
    for axis, size, classes in (("x", x, rx), ("y", y, cy)):
        m = rec["marginal_" + axis]
        check(
            m == sorted(set(m))
            and 1 <= classes == len(m) <= size
            and m[0] > 0
            and m[0] * size <= n <= m[-1] * size,
            "marginal populations",
        )
    if kind == "ranks" or kind.startswith("holes"):
        values = sorted({n // bins, (n + bins - 1) // bins})
        check(
            x == y == bins and rec["marginal_x"] == rec["marginal_y"] == values,
            "rank bins",
        )
    if kind in ("thirdx", "thirdy", "balanced", "rect"):
        expect = {
            "thirdx": (64, 64, 3, 1),
            "thirdy": (64, 64, 1, 1 if changed else 3),
            "balanced": (96, 96, 1, 1),
            "rect": (16, 64, 1, 1),
        }
        check((x, y, rx, cy) == expect[kind], "discrete populations")
    if kind in ("narrowx", "narrowy"):
        check((x, y) == ((15, 64) if kind == "narrowx" else (64, 2)), "short axis")
    gate = min(x, y) >= 16 and max(x, y) <= 96 and max(rx, cy) <= 2
    occupied, triples = rec["occupied"], rec["triples"]
    check(
        rec["eligible"] is gate
        and 0 < triples <= occupied <= min(n, x * y)
        and 0 <= rec["model_hits"] <= (occupied - triples if gate else 0)
        and valid(rec["table"]),
        "adaptive gate or reuse",
    )
    check(
        0 <= rec["reference"]
        and abs(rec["reference"] - score) == rec["absolute_delta"],
        "MI diagnostic",
    )


def semantics(r, spec, seed):
    draws = spec["draws"]
    metrics = (["spearman"] if spec["metric"] == "joint" else []) + ["mutual_info"]
    check(
        r["metrics"] == metrics
        and r["seed"] == seed
        and len(r["inputs"]) == 3
        and len(set(r["inputs"])) == 3
        and all(map(valid, r["inputs"])),
        "fixture",
    )
    check(
        r["initial"]["table"] != r["changed"]["table"]
        and r["counters"] == ([42, 6, 6] if draws else [0, 0, 0]),
        "change or counters",
    )
    fmt = "<f" if spec["profile"] == "fp32" else "<d"
    width = len(metrics)
    for target, records, oracle in zip(
        ("initial", "changed"), r["witnesses"], r["oracles"], strict=True
    ):
        out = r[target]
        words = out["words"]
        check(
            out["order"] == list(range(WIDTH))
            and len(words) == WIDTH
            and all(len(row) == width for row in words)
            and valid(out["report"])
            and out["warnings"] == digest(b"[]"),
            "report layout",
        )
        cells = [bytes.fromhex(v) for row in words for v in row]
        check(
            all(len(v) == struct.calcsize(fmt) for v in cells)
            and digest(b"".join(cells)) == out["table"],
            "score bytes",
        )
        scores = [struct.unpack(fmt, v)[0] for v in cells]
        check(
            all(map(math.isfinite, scores)) and min(scores[width - 1 :: width]) >= 0,
            "score range",
        )
        check(
            len(records) == (0 if spec["metric"] == "fixed-mi" else WIDTH),
            "witness count",
        )
        for j, rec in enumerate(records):
            axis_record(rec, spec, j, target == "changed", scores[(j + 1) * width - 1])
        if not draws:
            check(
                oracle is None and out["p"] == [] and out["decision"] is True,
                "no draws",
            )
            continue
        counts = oracle["counts"]
        check(
            oracle["checked"] == WIDTH * width
            and len(counts) == WIDTH
            and valid(oracle["maxima"])
            and all(
                len(row) == width
                and all(type(c) is int and 0 <= c <= draws for c in row)
                for row in counts
            ),
            "maxT counts",
        )
        p = [
            [struct.pack(fmt, (c + 1) / (draws + 1)).hex() for c in row]
            for row in counts
        ]
        check(
            out["p"] == p and out["decision"] is any(0 in row for row in counts),
            "inclusive maxT",
        )


def worker(row, spec, p, panel, previous, ordinal):
    build = p["builds"][row["arm"][:2]]
    cpus = [2] if panel == "followup" and spec["workers"] == 1 else [2, 3]
    identity = dict(
        cpu=cpus,
        numpy="2.5.5",
        python="3.15.3",
        rayon=str(spec["workers"]),
        reverse=False,
        cache_size="1",
        runner=p["helpers"]["time_draw_axes.py"],
        helper=p["helpers"]["time_core_statistics.py"],
        **{k: build[k] for k in ("wheel", "source", "extension")},
    )
    check(
        row["identity"] == identity
        and row["seal"] == p[panel]["manifest"]
        and row["ordinal"] == ordinal,
        "worker identity",
    )
    check(
        previous <= row["started"] < row["finished"]
        and 0 < row["precheck_peak_kib"] <= row["peak_kib"] < 2**20,
        "process order or peak",
    )
    check(set(row["clocks"]) == set(CLOCKS), "clock inventory")
    wall = cpu = 0
    for name, samples in row["clocks"].items():
        check(
            len(samples) == (spec["repeats"] if name == "warm" else 1), "sample count"
        )
        for w, c, involuntary, voluntary in samples:
            check(
                all(type(v) is int and v >= 0 for v in (w, c, involuntary, voluntary))
                and min(w, c) > 0,
                "sample values",
            )
            wall += w
            cpu += c
    check(
        max(wall, cpu / len(cpus)) <= row["finished"] - row["started"], "clock bounds"
    )


def verify(data, inputs=False, source=None):
    p, windows = data["provenance"], data["windows"]
    check(pin(p) == PROVENANCE, "provenance digest")
    if source:
        verify_source(p, source)
    check(pin([w["guard"] for w in windows]) == GUARDS, "guard digest")
    panels = {key: {} for key in SEEDS}
    seen, previous, ordinal = {}, None, 0
    for phase, window in zip((*FIRST, "first", "second"), windows, strict=True):
        panel = "initial" if phase in FIRST else "followup"
        g, rows = window["guard"], window["records"]
        start, finish = (datetime.fromisoformat(g[k]) for k in ("start", "finish"))
        check(
            window["panel"] == panel
            and g["phase"] == phase
            and g["rc"] == 0
            and g["reason"] is None
            and start.tzinfo == finish.tzinfo == timezone.utc
            and (previous is None or previous <= start)
            and 0 < g["seconds"] <= 70
            and abs((finish - start).total_seconds() - g["seconds"]) <= 1,
            "guard or window",
        )
        previous = finish
        jobs = list(schedule(phase))
        check(len(rows) == sum(len(j[2]) for j in jobs), "worker count")
        cursor, end, receipts = iter(rows), 0, []
        for key, rnd, order in jobs:
            spec, seed = p["cases"][key], SEEDS[panel][(rnd - 1) // 2]
            block = {}
            for arm in order:
                entry = next(cursor)
                row = entry["worker"]
                ordinal += 1
                check(
                    (row["key"], row["round"], row["arm"]) == (key, rnd, arm),
                    "schedule",
                )
                check(pin(row) == entry["public"], "worker digest")
                worker(row, spec, p, panel, end, ordinal)
                end = row["finished"]
                receipts.append(f"{entry['original']} {key}-{rnd}-{arm}.json\n")
                result = row["result"]
                semantics(result, spec, seed)
                group = (key, seed)
                if inputs and group not in seen:
                    recheck(spec, result)
                check(
                    seen.setdefault(group, result) == result, "replicate disagreement"
                )
                block[arm] = row
            panels[panel].setdefault(key, []).append(block)
        check(digest("".join(receipts).encode()) == g["output"], "guard receipts")
        # Start dates are truncated to seconds. Worker timestamps are relative to that tick.
        check(
            end <= (g["seconds"] + 1.001) * 1e9
            and end - rows[0]["worker"]["started"] <= (g["seconds"] + 0.001) * 1e9,
            "guard duration",
        )
    check(ordinal == 400 and len(seen) == 76, "capture scope")
    return panels


def fixture(np, spec, seed):
    n, kind = spec["n"], spec["kind"]
    rng = np.random.default_rng([seed, n, 2899])
    dt = np.float64 if spec["profile"] == "fp64" else np.float32
    x = rng.standard_normal((n, WIDTH))
    y = 1.8 * x[:, 0] - 0.7 * x[:, 1] + 0.25 * x[:, 2] ** 2 + rng.standard_normal(n)
    if kind == "gaussian":
        x, y = x.astype(dt), y.astype(dt)
    elif kind == "rounded":
        x = np.floor(24 * np.exp(np.clip(x, -4, 4))).astype(dt)
        y = np.floor(20 * np.exp(np.clip(y / 2, -4, 4))).astype(dt)
    else:
        # Stable independent rank transforms preserve a noisy association.
        # All rank integers are exact under either input width.
        def ranks(v):
            out = np.empty(n, dtype=np.int64)
            out[np.argsort(v, kind="stable")] = np.arange(n)
            return out

        x = np.column_stack([ranks(v) for v in x.T])
        y = ranks(y)
        if kind == "balanced":
            x, y = x // (n // 96), y // (n // 96)
        elif kind in ("thirdx", "thirdy"):
            q = n // 64
            if kind == "thirdx":
                x = x // q - (x == q)
            else:
                other = (y[::-1] // q).astype(dt)
                y = y // q - (y == q)
        elif kind == "rect":
            x //= n // 16
        elif kind == "narrowx":
            x = x * 15 // n
        elif kind == "narrowy":
            y = (y >= n // 5).astype(np.int64)
        elif not kind.startswith("holes"):
            check(kind == "ranks", "fixture key")
        x, y = x.astype(dt), y.astype(dt)
        if kind.startswith("holes"):
            y[5] = np.nan
            for col in range(1, WIDTH):
                x[:col, col] = np.inf if col % 2 else np.nan
    if kind != "thirdy":
        other = y[::-1].copy()
    return tuple(np.ascontiguousarray(a) for a in (x, y, other))


def recheck(spec, r):
    """Regenerate the inputs and independently compact each finite-pair histogram."""
    import numpy as np

    check(
        np.__version__ == "2.5.5" and sys.byteorder == "little",
        "need little-endian NumPy 2.5.5",
    )
    x, y, other = fixture(np, spec, r["seed"])
    check([digest(v.data) for v in (x, y, other)] == r["inputs"], "input hashes")

    def labels(values, bins):
        _, ids, lengths = np.unique(values, return_inverse=True, return_counts=True)
        if len(lengths) <= bins:
            return ids
        last = lengths.cumsum() - 1
        first = last + 1 - lengths
        raw = (first + last) * bins // (2 * len(values))
        return np.searchsorted(np.unique(raw), raw)[ids]

    for target, records in zip((y, other), r["witnesses"], strict=True):
        for feature, rec in zip(x.T, records):
            keep = np.isfinite(target) & np.isfinite(feature)
            bins = rec["bins"]
            a, b = labels(feature[keep], bins), labels(target[keep], bins)
            u, v = np.bincount(a), np.bincount(b)
            joint = np.bincount(a * len(v) + b, minlength=len(u) * len(v)).reshape(
                len(u), len(v)
            )
            check(
                (len(u), len(v)) == (rec["nx"], rec["ny"])
                and int(joint.sum()) == rec["n"]
                and digest(joint.astype("<u4").data) == rec["table"]
                and np.unique(u).tolist() == rec["marginal_x"]
                and np.unique(v).tolist() == rec["marginal_y"],
                "joint reproduction",
            )
            keys, slots, hits = set(), {}, 0
            for i, j in zip(*np.nonzero(joint), strict=True):
                k = int(joint[i, j])
                keys.add((u[i], v[j], k))
                bank = (u[i], v[j], (k - 1) & 63)
                hits += slots.get(bank) == k
                slots[bank] = k
            check(
                len(keys) == rec["triples"]
                and np.count_nonzero(joint) == rec["occupied"]
                and (hits if rec["eligible"] else 0) == rec["model_hits"],
                "tag reproduction",
            )


def contrast(blocks, clock, metric):
    def value(r):
        c = r["clocks"]
        if metric == "compile_first":
            return c["compile"][0][clock] + c["first"][0][clock]
        return median(t[clock] for t in c[metric])

    def change(a, b):
        return [100 * (1 - y / x) for x, y in zip(a, b, strict=True)]

    values = {k: [value(r[k]) for r in blocks] for k in blocks[0]}
    a, b = values["J2"], values["J3"]
    result = dict(ns=values)
    if "J2t" in values:
        at, bt = values["J2t"], values["J3t"]
        result.update(
            primary=change(a, b),
            reverse=change(at, bt),
            J2twins=change(a, at),
            J3twins=change(b, bt),
        )
        a = [(x + y) / 2 for x, y in zip(a, at)]
        b = [(x + y) / 2 for x, y in zip(b, bt)]
    delta = change(a, b)
    result.update(
        j2_ms=median(a) / 1e6,
        j3_ms=median(b) / 1e6,
        rounds=delta,
        saved_pct=median(delta),
        wins=sum(d > 0 for d in delta),
        starts_pct={
            k: median(d for r, d in zip(blocks, delta) if next(iter(r)).startswith(k))
            for k in ("J2", "J3")
        },
        seed_pct={
            blocks[i]["J2"]["result"]["seed"]: median(delta[i : i + 2])
            for i in range(0, len(blocks), 2)
        },
    )
    return result


def summary(blocks):
    clocks = {
        name: {m: contrast(blocks, i, m) for m in (*CLOCKS, "compile_first")}
        for i, name in enumerate(("wall", "cpu"))
    }
    return dict(
        **clocks,
        orders=[list(b) for b in blocks],
        eligible=[
            [
                sum(v["eligible"] for v in records)
                for records in b["J2"]["result"]["witnesses"]
            ]
            for b in blocks[::2]
        ],
    )


def display(panel, cases):
    n = sum(len(v["orders"]) for v in cases.values())
    print(panel, n, "pairs" if panel == "initial" else "quartets")
    print(
        "case         J2 ms   J3 ms   warm% wins   cpu% first%   sum%   next% eager%  J2...% J3...%"
    )
    for key, item in cases.items():
        wall = item["wall"]
        w = wall["warm"]
        print(
            f"{key:<10} {w['j2_ms']:7.3f} {w['j3_ms']:7.3f} {w['saved_pct']:7.2f} {w['wins']:4} "
            f"{item['cpu']['warm']['saved_pct']:6.2f} "
            + " ".join(
                f"{wall[m]['saved_pct']:6.2f}"
                for m in ("first", "compile_first", "next", "eager")
            )
            + f" {w['starts_pct']['J2']:7.2f} {w['starts_pct']['J3']:7.2f}"
        )
    for metric in ("warm", "first", "compile_first", "next", "eager"):
        print(metric, sum(t["wall"][metric]["wins"] for t in cases.values()), "/", n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", action="store_true", help="regenerate with NumPy 2.5.5"
    )
    parser.add_argument("--source", type=Path, nargs=2, metavar=("J2", "J3"))
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--json", action="store_true", help="summary including individual round medians"
    )
    output.add_argument(
        "--method",
        action="store_true",
        help="print the captured worker and follow-up diff",
    )
    args = parser.parse_args()
    data = load(Path(__file__).with_name("records.json.xz").read_bytes())
    panels = verify(data, args.inputs, args.source)
    if args.method:
        for k in ("driver", "followup_diff"):
            print(data["provenance"][k])
        return
    results = {
        label: {k: summary(v) for k, v in cases.items()}
        for label, cases in panels.items()
    }
    if args.json:
        print(json.dumps(results, sort_keys=True, allow_nan=False))
    else:
        for label, cases in results.items():
            display(label, cases)


if __name__ == "__main__":
    main()
