"""Offline installed Core order comparisons. Never execute archived drivers."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
from random import Random
import re
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
ARCHIVE = "9b123da2be8e52873d4a561c33f39ab58ed8a4366006af338d4cca1a81e9fc27"
DIRECT = "43d8dd1a3607aeadd1e7c8f9024afd67e90d3340"
PRIOR = "ca66ec0729c47d5481051714bea32b772e83ac4db9a4dc450d7da8bc40faed60"
C = "6c0c11837700bbb753cc9c8e59475f8ccb6d050d"
D = "5884a7b621b497990ef4325939469c7072ec5a5f"
KEYS = {
    # profile, physical rows, Spearman alone or with adaptive/fixed MI
    "seed-in": ("mixed", 233008, "rank"),
    "seed-out": ("mixed", 233009, "rank"),
    "axis-in": ("mixed", 233009, "joint"),
    "axis-out": ("mixed", 233010, "joint"),
    "mean-in": ("fp64", 300079, "rank"),
    "mean-out": ("fp64", 300080, "rank"),
    "last-source": ("mixed", 349513, "fixed-joint"),
    "no-source": ("mixed", 349514, "fixed-joint"),
    "partial": ("mixed", 350115, "joint"),
    "fp32": ("fp32", 233010, "joint"),
    "wide-rank": ("mixed", 233000, "rank"),
    "wide-joint": ("fp64", 215075, "joint"),
}
SPARSE = ("prefix", "tail")
TAIL = [8, 7, 11, 9]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(text):
    return sha256(text.encode()).hexdigest()


def load(blob):
    check(sha256(blob).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def helpers(checkout):
    path = checkout / "docs/evidence/v1.1-midrank-installed/replay.py"
    check(sha256(path.read_bytes()).hexdigest() == PRIOR, "historical verifier")
    prior = runpy.run_path(str(path))
    return prior, *prior["helpers"](checkout)


def controls(data, key, facts, inputs):
    profile, n, label = KEYS.get(key, ("mixed", 256000, "rank"))
    sparse = key in SPARSE
    wide = sparse or key.startswith("wide-")
    shape = "ties12" if wide else ("partial" if key == "partial" else "fixed")
    draws = 9 if key == "partial" else 25
    family = 4 if sparse else (12 if wide else 6)
    metrics = ["spearman"] + ([] if label == "rank" else ["mutual_info"])
    width = (4 if profile == "fp32" else 8) + (label == "joint")
    check(
        data["case"] == [profile, shape, label, n, draws, 1]
        and data["metrics"] == metrics
        and data["family"] == family
        and data["counters"] == [draws * family, family, family]
        and data["axis_bytes"] == n * width
        and data["eligible"] is (n * width * draws <= 2**24)
        and data["output"][0] != data["replaced"][0]
        and "resident" not in data,
        "workload or replacement",
    )
    oracle = data["oracle"]
    check(
        re.fullmatch("[a-f0-9]{64}", oracle["maxima"])
        and oracle["checked"] == family * len(metrics)
        and len(oracle["counts"]) == family
        and all(
            len(c) == len(metrics)
            and all(type(x) is int and 0 <= x <= draws for x in c)
            for c in oracle["counts"]
        ),
        "maxT controls",
    )
    if sparse:
        ids = list(range(12))
        Random(201).shuffle(ids)
        check(
            ids[:4] == TAIL
            and data["selection"]
            == dict(
                fixture="ties12-mirrored-v1",
                physical=12,
                seed=201,
                max_feature_candidate=4 if key == "prefix" else None,
                max_combinations_per_k=4,
                active=list(range(4)) if key == "prefix" else ids[:4],
            ),
            "selection",
        )
    else:
        check("selection" not in data, "unexpected projection")
    if not inputs:
        return
    if not wide:
        return facts["check_inputs"](data)
    import numpy as np

    dtype = np.float64 if profile == "fp64" else np.float32
    rng = np.random.default_rng(201)
    x = rng.integers(-3, 4, (n, 12)).astype(dtype)
    if sparse:
        for src, dst in enumerate(TAIL):
            x[:, dst] = x[:, src]
    y = rng.integers(-5, 6, n).astype(dtype)
    y[::11], y[1::11] = -0.0, 0.0
    check(
        data["inputs"] == [sha256(a.data).hexdigest() for a in (x, y)],
        "ties input bytes",
    )


def worker(entry, scope, build, stamp, pins, label):
    _, layout, _, unpack = scope
    identity, receipt, name = build
    raw, timer = entry["worker"], entry["timer"]
    check(
        entry["public_sha256"] == sha(raw)
        and entry["time_sha256"] == sha(timer)
        and entry["wheel_check"] == name,
        "worker digests",
    )
    obj = json.loads(raw)
    tag, key, i, arm, pin = label
    check(
        (obj["tag"], obj["cell"], obj["round"], obj["who"], obj["fingerprint"]) == label
        and obj["harness"] == layout["QUOTA"]
        and obj["scripts"] == pins
        and obj["driver"] == pins["worker.py"],
        "worker or driver identity",
    )
    r = obj["record"]
    check(
        [r["source"], obj["tree"], r["wheel"], r["extension"]] == identity
        and obj["receipt"] == receipt,
        "installed bytes",
    )
    threads = "1" if key == "partial" else "2"
    check(
        obj["threads"]
        == dict(
            RAYON_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS="1",
            POLARS_MAX_THREADS="1",
            GAFIME_V1_ANALYZE_CACHE_SIZE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        and r["rayon"] == threads
        and r["cpu"] == [2, 3]
        and r["cache_size"] == "1"
        and (r["python"], r["numpy"]) == ("3.15.3", "2.5.5")
        and r["reverse"] is (i % 2 == 0)
        and len(r["ns"]) == 3
        and obj["columns"] == r["family"]
        and obj["fixture"]
        == ("integer-ties12-unary-v1" if r["case"][1] == "ties12" else "stock"),
        "runtime",
    )
    data, cost = unpack(r)
    clock = layout["timing_check"](obj, stamp["start"], stamp["finish"], timer, cost)
    return obj["host_sha256"], r["pid"], data, cost, clock


def verify(bundle, scope, inputs=False, direct=DIRECT):
    if inputs:
        import numpy as np

        check(np.__version__ == "2.5.5", "use recorded NumPy")
    prior, layout, facts, _ = scope
    expected = {
        "PH-C": KEYS,
        "C-D": ("wide-rank", "wide-joint", "mean-in", "mean-out"),
        "PH-D": SPARSE,
    }
    sources = {"PH": prior["PH"][0], "C": C, "D": D}
    if direct:
        check(
            re.fullmatch("[0-9a-f]{40}", direct) and direct not in sources.values(),
            "new direct revision",
        )
        expected["PH-E"] = KEYS
        sources["E"] = direct
    ids = bundle["ids"]
    check(
        ids["PH"] == prior["PH"]
        and {k: v[0] for k, v in ids.items()} == sources
        and set(bundle["builds"]) == set(ids)
        and set(bundle["sweeps"]) == set(expected),
        "sweeps or revisions",
    )
    builds = {
        a: (v, *prior["artifact"](bundle["builds"][a], v)) for a, v in ids.items()
    }
    if direct:
        check(
            bundle["builds"]["E"].get("source_archive_sha256")
            == "db7dbe8ab287d898b1947b065de942f095e032679f767f4c86df1fb9dd8bbc9f",
            "direct source archive",
        )
    refs = {}
    hosts, pids, intervals = set(), set(), []
    report = {}
    for panel, keys in expected.items():
        base, trial = panel.split("-")
        sweep = bundle["sweeps"][panel]
        kind = "sparse-public" if panel == "PH-D" else "compact-public"
        names = ("plan.py", "worker.py", "pair.sh")
        pins = {n: sha(bundle["scripts"][kind][n]) for n in names} | bundle["common"]
        pin = sha("".join(pins[k] for k in names))
        cases = {key: [] for key in keys}
        used, tags = set(), set()
        for plan in sweep["plans"].values():
            previous = 0
            for line in plan.splitlines():
                fields = line.split()
                job, tag, key, i = fields[0], fields[7], fields[8], int(fields[9])
                tags.add(tag)
                check(
                    key in cases
                    and i == len(cases[key]) + 1
                    and i <= 4
                    and job not in used
                    and len(tags) == 1,
                    "round order",
                )
                used.add(job)
                order = (trial, base) if i in (1, 4) else (base, trial)
                arms = {a: ("D" if a == "E" else a) for a in order}
                argv = " ".join(f"{arms[a]} {ids[a][0]}" for a in order)
                pool = 1 if key == "partial" else 2
                check(
                    job == f"spill-{tag}-{key}-{i}"
                    and line
                    == f"{job} cpu .040 3.25 120 bash ops/{kind}/pair.sh {tag} {key} {i} {pool} {argv} {pin}",
                    "schedule",
                )
                pair = sweep["pairs"][job]
                stamp = pair["guard"]
                start, end = stamp["start"], stamp["finish"]
                check(
                    start["event"] == "start"
                    and end["event"] == "finish"
                    and start["name"] == end["name"] == job
                    and end["rc"] == 0
                    and end["reason"] is None
                    and start["peak"] == 0.04
                    and start["mem"] == 3.25
                    and start["free"] - start["peak"] > start["soft"]
                    and start["ram"] - start["mem"] >= 3
                    and set(pair["workers"]) == set(arms.values()),
                    "guard or arms",
                )
                costs = {}
                for arm in order:
                    who = arms[arm]
                    entry = pair["workers"][who]
                    host, pid, data, cost, (begin, finish) = worker(
                        entry, scope, builds[arm], stamp, pins, (tag, key, i, who, pin)
                    )
                    hosts.add(host)
                    check(
                        len(hosts) == 1 and pid not in pids and previous < begin,
                        "process or clock order",
                    )
                    pids.add(pid)
                    if not costs:
                        first = begin
                    else:
                        gap = (begin - previous) / 1e9
                        intervals.append((first, finish))
                    previous = finish
                    if key not in refs:
                        controls(data, key, facts, inputs)
                        refs[key] = data
                    check(data == refs[key], "changed inputs, outputs or maxT")
                    costs[arm] = cost
                check(
                    sum(c["wall_s"] for c in costs.values()) <= end["elapsed"] + 0.04,
                    "pair clocks",
                )
                cases[key].append((costs[base], costs[trial], gap))
        check(
            used == set(sweep["pairs"]) and all(len(p) == 4 for p in cases.values()),
            "panel coverage",
        )
        report[panel] = {}
        for key, pairs in cases.items():
            stats = layout["summary"](pairs)
            ratios = [a["warm_ns"] / b["warm_ns"] for a, b, _ in pairs]
            stats["warm_pairs"] = ratios
            stats["warm_by_first"] = {
                base: median(ratios[1:3]),
                trial: median(ratios[::3]),
            }
            report[panel][key] = stats
    intervals.sort()
    check(
        all(a[1] < b[0] for a, b in zip(intervals, intervals[1:])), "overlapping pairs"
    )

    def comparable(d):
        return d["inputs"], d["output"][0], d["replaced"][0], d["oracle"], d["counters"]

    check(comparable(refs["prefix"]) == comparable(refs["tail"]), "mirrored control")
    return dict(ids=ids, workers=len(pids), cases=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, default=HERE.parents[2])
    p.add_argument(
        "--inputs",
        action="store_true",
        help="regenerate seed 201 fixtures with NumPy 2.5.5",
    )
    args = p.parse_args()
    packet = load((HERE / "workers.json.xz").read_bytes())
    print(
        json.dumps(
            verify(packet, helpers(args.checkout), args.inputs),
            indent=2,
            allow_nan=False,
        )
    )
