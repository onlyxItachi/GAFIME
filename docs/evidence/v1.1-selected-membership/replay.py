"""Check the captured installed Core study and summarize paired timings offline."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import lzma
from math import comb
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
ARCHIVE = "a126d5e0536d806901c95fe4362cc1fe040663680ef6cdb85d4bd07041c32a0e"
PAYLOAD = "e92cafc549028d3f92517ad860b7b608edc53c58ab1648beecac6aca032adb38"
PROVENANCE = "5e1e6836a4c6bb4ea3c16b2e7cd71f2a866202f67df6081afe413610d8eac847"
PORTABLE = "021d8170983a3bb117e633100931902955bc2b8a69c182e098bdc7c69b624c1f"

# Rows, columns, precision, permutation count, arity, per-arity cap, top, repeats.
CASES = {
    "above": "16:1025:mixed:0:2:600000:1025:3",
    "below": "16:1024:mixed:0:2:600000:1024:3",
    "trivial": "65:50:mixed:3:2:5000:50:3",
    "nodraw": "65:50:mixed:0:2:5000:50:3",
    "medium": "32:256:mixed:0:2:50000:256:3",
    "f32": "16:1025:fp32:0:2:600000:1025:3",
    "f64": "16:1025:fp64:0:2:600000:1025:3",
    "small": "65:10:mixed:25:2:5000:50:3",
    "sample": "128:257:fp32:3:2:64:4:3",
    "leaf": "128:257:fp64:3:3:64:4:3",
    "quatern": "128:257:mixed:7:4:64:4:3",
    "awake": "16:1025:mixed:0:2:600000:1025:1",
    "unary": "32:1025:mixed:7:1:5000:4:3",
}
ORDERS = ("AB", "BA", "BA", "AB") * 2
SEEDS = (201, 201, 1201, 1201, 7, 7, 201, 201)
STAGES = (
    "eager_ns",
    "compile_ns",
    "first",
    "warmup",
    "warm",
    "update",
    "after",
    "restore",
)
EMPTY = sha256(b"[]").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def load(path=ROOT / "records.json.xz"):
    with path.open("rb") as f:
        packed = f.read((1 << 20) + 1)
    # Only the pinned compressed input reaches the decoder.
    require(sha256(packed).hexdigest() == ARCHIVE, "archive digest")
    require(
        sha256((ROOT / "worker.py").read_bytes()).hexdigest() == PORTABLE,
        "worker digest",
    )
    payload = lzma.decompress(packed)
    data = json.loads(payload)
    require(payload == canonical(data) + b"\n", "noncanonical capture")
    return data


def contract(row, label, seed):
    require(row["case"] == CASES[label], "case identity")
    _, cols, profile, p, k, cap, top, reps = (
        int(x) if x.isdigit() else x for x in row["case"].split(":")
    )
    cfg = row["config"]
    for key, expected in {
        "backend": "core",
        "precision": profile,
        "metric_names": ["pearson"],
        "random_seed": seed,
        "permutation_tests": p,
        "significance_top_n": 50,
        "num_repeats": reps,
    }.items():
        require(cfg[key] == expected, f"configuration {key}")
    budget = cfg["budget"]
    require(
        budget["keep_in_vram"] is True
        and budget["max_comb_size"] == k
        and budget["top_features_for_higher_k"] == top
        and budget["max_combinations_per_k"] == cap,
        "budget",
    )
    unary = min(cols, cap)
    total = unary + sum(min(comb(min(unary, top), a), cap) for a in range(2, k + 1))
    selected = min(50, total) if reps > 1 or p else 0
    counters = [total * p, total, selected] if selected else [0, 0, 0]
    require(
        row["family"] == total and row["counters"] == counters, "family or counters"
    )
    for key in ("eager", "changed"):
        s = row[key]
        require(
            s["count"] == s["id_is_index"] == selected
            and 0 <= s["paired"] <= min(selected, total - unary),
            "selection",
        )
        require(
            selected - 1 <= s["farthest"] < total if selected else s["farthest"] == -1,
            "selection range",
        )
        for field, active in (
            ("ids", selected),
            ("selected", selected),
            ("perms", p),
            ("stable", reps > 1),
        ):
            require((s[field] != EMPTY) == bool(active), f"report {field}")
    require(
        row["target"] != row["changed_target"]
        and row["eager"]["metric"] != row["changed"]["metric"],
        "target change",
    )
    oracle = row["oracle"]
    if reps > 1:
        require(
            oracle
            and oracle["checked"] == selected * reps
            and len(oracle["samples"]) == 64,
            "oracle coverage",
        )
    else:
        require(oracle is None, "disabled bootstrap")
    require(len(row["warm"]) == 7, "warm count")
    for point in [row[k] for k in STAGES if k != "warm"] + row["warm"]:
        require(
            len(point) == 2 and all(type(x) is int and x > 0 for x in point), "clock"
        )
    require(type(row["rss"]) is int and row["rss"] > 0, "RSS")


def collect(data):
    require(data["schema"] == 1, "schema")
    prov = data["provenance"]
    require(sha256(canonical(prov)).hexdigest() == PROVENANCE, "provenance")
    schedule = [(label, 0) for label in CASES] + [
        (label, 4) for label in reversed(CASES)
    ]
    require(
        [(g["label"], g["start"]) for g in data["groups"]] == schedule, "phase order"
    )
    rows = {label: {} for label in CASES}
    seen = {}
    hashes = set()
    previous = 0
    for g in data["groups"]:
        label, start = g["label"], g["start"]
        guard = g["guard"]
        finish = guard["finish"]
        require(
            finish["rc"] == 0 and finish["reason"] is None and finish["elapsed"] > 0,
            "guard failure",
        )
        lo = int(datetime.fromisoformat(guard["start"]["ts"]).timestamp()) * 10**9
        hi = (int(datetime.fromisoformat(finish["ts"]).timestamp()) + 1) * 10**9
        expected = [f"{i}{a}" for i in range(start, start + 4) for a in ORDERS[i]]
        require([run["slot"] for run in g["runs"]] == expected, "pair order")
        for run in g["runs"]:
            slot = run["slot"]
            begin, end = run["begin_ns"], run["end_ns"]
            require(max(previous, lo) <= begin < end < hi, "process order")
            previous = end
            require(run["raw_sha256"] not in hashes, "reused capture")
            hashes.add(run["raw_sha256"])
            row = run["row"]
            arm = prov["arms"][slot[1]]
            env = {k: arm[k] for k in ("source", "wheel", "extension")}
            env.update(
                {k: prov["tools"][k] for k in ("python", "numpy", "runner", "helper")}
            )
            env.update(
                backend="core",
                worker=prov["files"]["bmjob30.py"],
                cpu=[2, 3],
                cache_size="1",
                rayon="2",
                reverse=False,
            )
            require(
                all(row.get(k) == v for k, v in env.items()), "source or environment"
            )
            seed = SEEDS[int(slot[0])]
            contract(row, label, seed)
            same = {
                k: row[k]
                for k in (
                    "features",
                    "target",
                    "changed_target",
                    "config",
                    "family",
                    "counters",
                    "oracle",
                    "eager",
                    "changed",
                )
            }
            require(
                same == seen.setdefault((label, seed), same),
                "cross-arm or repeated-seed mismatch",
            )
            rows[label][slot] = row
    require(sha256(canonical(data) + b"\n").hexdigest() == PAYLOAD, "capture digest")
    return rows


def timing(pairs, key, lane):
    def measure(row):
        if key == "warm":
            return median(point[lane] for point in row[key])
        return row[key][lane]

    a, b = zip(*[(measure(x), measure(y)) for x, y in pairs], strict=True)
    ratios = [x / y for x, y in zip(a, b, strict=True)]
    return {
        "A_ns": median(a),
        "B_ns": median(b),
        "paired_A_over_B": median(ratios),
        "B_wins": sum(x > 1 for x in ratios),
        "windows": [median(ratios[:4]), median(ratios[4:])],
        "by_order": {
            label: median(r for r, o in zip(ratios, ORDERS, strict=True) if o == label)
            for label in ("AB", "BA")
        },
    }


def verify(data):
    results = {}
    for label, runs in collect(data).items():
        pairs = [(runs[f"{i}A"], runs[f"{i}B"]) for i in range(8)]
        results[label] = {
            "case": CASES[label],
            "family": runs["0A"]["family"],
            "rss_B_minus_A_KiB": median(b["rss"] - a["rss"] for a, b in pairs),
            **{
                name: {key: timing(pairs, key, i) for key in STAGES}
                for i, name in enumerate(("wall", "cpu"))
            },
        }
    return results


def table(results):
    for label, row in results.items():
        wall = row["wall"]
        w = wall["warm"]
        yield (
            f"| {label} | {row['family']:,} | {w['A_ns'] / 1e6:.3f} | {w['B_ns'] / 1e6:.3f} "
            f"| {w['B_wins']}/8 | {w['paired_A_over_B']:.3f} | {row['cpu']['warm']['paired_A_over_B']:.3f} "
            f"| {wall['eager_ns']['paired_A_over_B']:.3f} | {wall['first']['paired_A_over_B']:.3f} "
            f"| {wall['after']['paired_A_over_B']:.3f} | {row['rss_B_minus_A_KiB']:+,} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="all timing boundaries in ns and paired ratios",
    )
    args = parser.parse_args()
    summary = verify(load())
    print(
        json.dumps(summary, allow_nan=False, indent=2)
        if args.json
        else "\n".join(table(summary))
    )
