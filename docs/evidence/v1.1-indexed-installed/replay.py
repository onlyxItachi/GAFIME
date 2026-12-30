"""Check frozen installed Core sparse-order receipts without executing packed code."""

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
ARCHIVE = "a91ae6c48409f513399c7411310b76116bfeaf0bca35528590c558b91055ba91"
BUILD_DIGEST = "57fee4d9d7ee52eedc4c94ed14cbe8e400d1b2ee9225a8b60e5ff44da3e9dd07"
PRIOR = "ca66ec0729c47d5481051714bea32b772e83ac4db9a4dc450d7da8bc40faed60"
PLANS = {
    "indexed-i2": "bf1659c9ebab4bc383a4c2c52a8bbc649bfbe2e2668314ac7c272f56efc41f8d",
    "indexed-gap": "f0355d12f4dc9d22a0d1457ed33d08dc96071941ee0603a35f08dfbc38c70fba",
}
DRIVERS = "f76f6a1da69fd6ee0cb05a5caeffa93a9342f81164290f9b9c5a93d46c3b96a4"
TARS = {
    "E": "db7dbe8ab287d898b1947b065de942f095e032679f767f4c86df1fb9dd8bbc9f",
    "I": "9ab6e8fb47554a4705ae141a5b08cf9cf34bd01dfb79cee36d62493bf6e669c5",
}
SOURCES = {
    "E": [
        "43d8dd1a3607aeadd1e7c8f9024afd67e90d3340",
        "c845829880f622b646e4df44b190a6d0ab21d3d1",
    ],
    "I": [
        "518041e73d1d7421d1a59a6715404445a31f52d6",
        "3048ccec5581bc92457d42e4b181f6144a28ec21",
    ],
}
ROWS = {
    "prefix": 256000,
    "tail": 256000,
    "dense": 256000,
    "small": 1024,
    "low-prefix": 336000,
    "low-tail": 336000,
    "wide-prefix": 336001,
    "wide-tail": 336001,
}
TAIL = [8, 7, 11, 9]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(text):
    return sha256(text.encode()).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False))


def load(blob):
    check(sha256(blob).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def helpers(checkout):
    path = checkout / "docs/evidence/v1.1-midrank-installed/replay.py"
    check(sha256(path.read_bytes()).hexdigest() == PRIOR, "historical verifier")
    prior = runpy.run_path(str(path))
    layout, _, unpack = prior["helpers"](checkout)
    for name, expected in (
        (
            "time_draw_axes",
            "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f",
        ),
        (
            "time_core_statistics",
            "705e95a10c3e041f3c7fef3c54bb13c95376cf903c6128c1145ca13f9a5f1ddd",
        ),
    ):
        helper = checkout / "tests/release_measure" / (name + ".py")
        check(sha256(helper.read_bytes()).hexdigest() == expected, "measurement helper")
    return prior["artifact"], layout, unpack


def selection(key):
    ids = list(range(12))
    if key.endswith("tail") or key == "small":
        Random(201).shuffle(ids)
        check(ids[:4] == TAIL, "planning seed")
    count = 12 if key == "dense" else 4
    spec = dict(
        fixture="ties12-mirrored-v1",
        physical=12,
        seed=201,
        max_feature_candidate=4 if key.endswith("prefix") else None,
        max_combinations_per_k=count,
        active=ids[:count],
    )
    if "-" in key:
        spec.update(
            fixture="integer-ties12-mirrored-gap-v1",
            radius=2**22 if key.startswith("wide-") else 3,
        )
    return spec


def capacity(key, arm):
    """Model these cold, complete mixed unary cases under successful allocation."""
    n = ROWS[key]
    active = selection(key)["active"]

    def table(ids, index):
        # Reserve two live targets, then maximize covered slots, the optional
        # typed source, typed X slots and finally any extra target leases.
        space = 2**24 - 24 - index - 2 * 8 * n
        count = min(len(ids), space // (4 * n + 80))
        space -= count * (4 * n + 80)
        source = count == len(ids) and space >= 8 * n + 80
        space -= source * (8 * n + 80)
        typed = min(count, space // (4 * n))
        leases = min(25, 2 + (space - typed * 4 * n) // (8 * n))
        charge = (
            24
            + index
            + 80 * (count + source)
            + 4 * n * (count + typed + 2 * source + 2 * leases)
        )
        check(charge <= 2**24, "order budget")
        return dict(
            slot_ids=ids[:count],
            source=source,
            typed=typed,
            compact=count - typed,
            leases=leases,
            index_bytes=index,
            charged_bytes=charge,
        )

    def useful(plan):
        slots = plan["slot_ids"]
        return (
            len(set(active).intersection(slots)),
            plan["source"],
            len(set(active).intersection(slots[: plan["typed"]])),
            plan["leases"],
        )

    plan = table(list(range(12)), 0)
    collect = (
        arm == "I"
        and len(active) < 12
        and (plan["typed"] < 12 or not plan["source"] or plan["leases"] < 25)
    )
    if collect:
        indexed = table(sorted(active), 24 + 4 * len(active))
        if useful(indexed) > useful(plan):
            plan = indexed
    covered, _, typed, _ = useful(plan)
    return dict(
        **plan,
        columns=len(plan["slot_ids"]),
        table_bytes=plan["charged_bytes"] - plan["leases"] * 8 * n,
        unscored_slots=len(plan["slot_ids"]) - covered,
        collected_ids=len(active) if collect else 0,
        active_typed=typed,
        active_compact=covered - typed,
    )


def inputs(n):
    import numpy as np

    check(
        np.__version__ == "2.5.5" and np.little_endian, "recorded NumPy and endianness"
    )
    rng = np.random.default_rng(201)
    bound = 2**22 if n == 336001 else 3
    target = bound if n == 336001 else 5
    x = rng.integers(-bound, bound + 1, (n, 12)).astype(np.float32)
    for src, dst in enumerate(TAIL):
        x[:, dst] = x[:, src]
    y = rng.integers(-target, target + 1, n).astype(np.float32)
    y[::11], y[1::11] = -0.0, 0.0
    return [sha256(a.data).hexdigest() for a in (x, y)]


def controls(key, data):
    n = ROWS[key]
    spec = selection(key)
    check(data["selection"] == spec, "physical selection")
    width = len(spec["active"])
    check(
        data["case"] == ["mixed", "ties12", "rank", n, 25, 1]
        and data["metrics"] == ["spearman"]
        and data["family"] == width
        and data["counters"] == [25 * width, width, width]
        and data["axis_bytes"] == 8 * n
        and data["eligible"] is (25 * 8 * n <= 2**24)
        and data["output"][0] != data["replaced"][0]
        and "resident" not in data,
        "workload, counters or replacement",
    )
    oracle = data["oracle"]
    check(
        re.fullmatch("[a-f0-9]{64}", oracle["maxima"])
        and oracle["checked"] == len(oracle["counts"]) == width
        and all(
            len(row) == 1 and type(row[0]) is int and 0 <= row[0] <= 25
            for row in oracle["counts"]
        ),
        "maxT controls",
    )


def worker(entry, scope, build, stamp, pins, expected):
    _, layout, unpack = scope
    identity, receipt, name = build
    raw, timer = entry["worker"], entry["timer"]
    check(
        entry["public_sha256"] == sha(raw)
        and entry["time_sha256"] == sha(timer)
        and entry["wheel_check"] == name,
        "worker digests",
    )
    obj = json.loads(raw)
    row = obj["record"]
    check(
        (obj["tag"], obj["cell"], obj["round"], obj["who"], obj["fingerprint"])
        == expected
        and obj["harness"] == layout["QUOTA"]
        and obj["scripts"] == pins
        and obj["driver"] == pins["worker.py"],
        "worker or driver identity",
    )
    check(
        [row["source"], obj["tree"], row["wheel"], row["extension"]] == identity
        and obj["receipt"] == receipt,
        "installed bytes",
    )
    check(
        obj["threads"]
        == dict(
            RAYON_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            POLARS_MAX_THREADS="1",
            GAFIME_V1_ANALYZE_CACHE_SIZE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        and (row["rayon"], row["cache_size"], row["cpu"]) == ("2", "1", [2, 3])
        and (row["python"], row["numpy"]) == ("3.15.3", "2.5.5")
        and row["reverse"] is (obj["round"] % 2 == 0)
        and len(row["ns"]) == 3
        and obj["columns"] == row["family"]
        and obj["fixture"] == "integer-ties12-unary-v1",
        "runtime",
    )
    data, cost = unpack(row)
    window = layout["timing_check"](obj, stamp["start"], stamp["finish"], timer, cost)
    check(
        re.fullmatch("[a-f0-9]{64}", obj["host_sha256"])
        and re.fullmatch("[a-f0-9]{64}", entry["original_sha256"]),
        "original evidence",
    )
    cost["compile_first_ns"] = cost["compile_ns"] + cost["first_ns"]
    cost["cpu_s"] = round(cost["user_s"] + cost["sys_s"], 2)
    return obj["host_sha256"], row["pid"], data, cost, window


def schedule(packet):
    scripts, plans = packet["scripts"], packet["plans"]
    check(
        digest(scripts) == DRIVERS and {k: sha(v) for k, v in plans.items()} == PLANS,
        "drivers or schedule",
    )
    names = ["plan.py", "worker.py", "pair.sh"]
    for tag in PLANS:
        gap = tag == "indexed-gap"
        folder = "gap-public" if gap else "indexed-public"
        pins = {name: sha(scripts[f"{folder}/{name}"]) for name in names}
        pins.update(packet["common"])
        items = names + ["batches.py", "guard.py", "env.sh"]
        pin = sha("".join(pins[k] for k in items))
        del pins["env.sh"]
        keys = [k for k in ROWS if ("-" in k) == gap]
        lines = iter(plans[tag].splitlines())
        for rd in range(1, 5):
            order = "IE" if rd in (1, 4) else "EI"
            arms = " ".join(f"{arm} {SOURCES[arm][0]}" for arm in order)
            for key in sorted(keys, key=lambda k: sha(f"rank-v1/{rd}/{k}")):
                name = f"spill-{tag}-{key}-{rd}"
                command = (
                    f"{name} cpu .040 3.25 120 bash ops/{folder}/pair.sh "
                    f"{tag} {key} {rd} 2 {arms} {pin}"
                )
                check(next(lines, None) == command, "schedule")
                yield name, tag, key, rd, order, pins, pin
        check(next(lines, None) is None, "unexpected pair")


def verify(packet, scope, regenerate=False):
    artifact, layout, _ = scope
    builds = packet["builds"]
    check(
        {a: b["source_archive_sha256"] for a, b in builds.items()} == TARS,
        "source archive",
    )
    check(
        set(builds) == set(SOURCES) and digest(builds) == BUILD_DIGEST, "build digest"
    )
    artifacts = {}
    for arm, b in builds.items():
        fields = b["receipt"].splitlines()
        identity = [*SOURCES[arm], fields[2].split()[0], fields[12]]
        artifacts[arm] = (identity, *artifact(b, identity))
    e, i = [builds[k]["receipt"].splitlines() for k in "EI"]
    check(
        e[3:12] == i[3:12] and e[2] != i[2] and e[12] != i[12],
        "toolchain or distinct bytes",
    )
    cases = {key: [] for key in ROWS}
    pids, hosts, used, refs = set(), set(), set(), {}
    previous = 0
    for job, tag, key, i, order, pins, pin in schedule(packet):
        check(job in packet["pairs"], "pair coverage")
        used.add(job)
        pair = packet["pairs"][job]
        stamp = pair["guard"]
        start, end = stamp["start"], stamp["finish"]
        check(
            start["event"] == "start"
            and end["event"] == "finish"
            and start["name"] == end["name"] == job
            and re.fullmatch("[a-f0-9]{64}", stamp["sha256"])
            and 0 < end["elapsed"] <= 120
            and end["rc"] == 0
            and end["reason"] is None
            and start["peak"] == 0.04
            and start["mem"] == 3.25
            and start["free"] - start["peak"] > start["soft"]
            and start["ram"] - start["mem"] >= 3
            and set(pair["workers"]) == set(order),
            "guard or arms",
        )
        costs, log = {}, []
        for arm in order:
            host, pid, data, cost, (begin, finish) = worker(
                pair["workers"][arm],
                scope,
                artifacts[arm],
                stamp,
                pins,
                (tag, key, i, arm, pin),
            )
            entry = pair["workers"][arm]
            prefix = f"$WORK/run/compact-public/{tag}/{key}/{i}/{arm}"
            log.extend(
                [
                    entry["wheel_check"],
                    entry["original_sha256"] + f"  {prefix}.json",
                    entry["time_sha256"] + f"  {prefix}.time",
                ]
            )
            hosts.add(host)
            check(
                len(hosts) == 1
                and pid == f"worker-{len(pids) + 1:02d}"
                and previous < begin,
                "process or clock order",
            )
            pids.add(pid)
            gap = (begin - previous) / 1e9
            previous = finish
            controls(key, data)
            check(
                refs.setdefault(key, data) == data, "changed inputs, reports or oracle"
            )
            costs[arm] = cost
        check(
            sum(c["wall_s"] for c in costs.values()) <= end["elapsed"] + 0.04,
            "pair wall time",
        )
        check(log == stamp["stdout"], "guard file binding")
        cases[key].append((costs["E"], costs["I"], gap))
    check(
        len(pids) == 64
        and used == set(packet["pairs"])
        and all(len(x) == 4 for x in cases.values()),
        "pair coverage",
    )
    for prefix in ("", "low-", "wide-"):
        a, b = refs[prefix + "prefix"], refs[prefix + "tail"]
        check(
            a["inputs"] == b["inputs"]
            and a["oracle"] == b["oracle"]
            and a["counters"] == b["counters"]
            and all(a[k][0] == b[k][0] for k in ("output", "replaced")),
            "mirrored scores or maxT",
        )
    a, d = refs["prefix"], refs["dense"]
    check(a["inputs"] == d["inputs"], "dense input")
    counts = d["oracle"]["counts"]
    check(
        counts[:4] == [counts[i] for i in TAIL]
        and all(
            x[0] <= y[0] for x, y in zip(a["oracle"]["counts"], counts[:4], strict=True)
        ),
        "dense competitors",
    )
    if regenerate:
        for key in ("prefix", "small", "low-prefix", "wide-prefix"):
            check(inputs(ROWS[key]) == refs[key]["inputs"], "input bytes")
    report = {}
    for key, pairs in cases.items():
        stats = layout["summary"](pairs)
        ratios = [e["warm_ns"] / i["warm_ns"] for e, i, _ in pairs]
        stats["warm_pairs"] = ratios
        stats["peak_delta_kib"] = median(
            i["peak_kib"] - e["peak_kib"] for e, i, _ in pairs
        )
        stats["warm_by_first"] = {"E": median(ratios[1:3]), "I": median(ratios[::3])}
        stats["predicted"] = {arm: capacity(key, arm) for arm in "EI"}
        stats["verified"] = {
            k: refs[key][k]
            for k in ("selection", "inputs", "output", "replaced", "oracle", "counters")
        }
        report[key] = stats
    return dict(
        workers=len(pids),
        ids={a: v[0] for a, v in artifacts.items()},
        source_archives={a: b["source_archive_sha256"] for a, b in builds.items()},
        inputs_regenerated=regenerate,
        cases=report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, default=HERE.parents[2])
    p.add_argument("--inputs", action="store_true", help="regenerate with NumPy 2.5.5")
    args = p.parse_args()
    packet = load((HERE / "workers.json.xz").read_bytes())
    report = verify(packet, helpers(args.checkout), args.inputs)
    print(json.dumps(report, indent=2, allow_nan=False))
