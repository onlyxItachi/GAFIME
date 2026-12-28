"""Run one ordered HIP triplet or replay six triplets. See rocm_replay_pace.md."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import time_ns


SOURCES = {
    "A": (
        "aabd148232b8aee71cdeff552d047a0d118a291b",
        "65320f4790700937d05867ae3c11031dc4816b83",
    ),
    "B": (
        "66a87b9bca89317a62e850b7c36544ec7cadda96",
        "8bae8f22e2aa6573a13f8fbbe8af1ac35e250912",
    ),
    "C": (
        "922bff9c8ee3fc5fdd1384331367cf0bee96c56b",
        "c7700963b445d43e8ccbe77e8a009aa4be700970",
    ),
}
ORDER = ("ABC", "BCA", "CAB", "CBA", "ACB", "BAC")
CASES = [(n, w, 2) for n in (128, 512, 2048, 4096) for w in (1, 2, 8)]
CASES += [(512, 2, 1), (4096, 8, 1)]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(arm, pair, worker, library):
    worker, library = worker.resolve(strict=True), library.resolve(strict=True)
    source = (library.parent / "source").read_text().splitlines()
    identity = digest(worker), digest(library)
    check(
        tuple(source[:2]) == SOURCES[arm] and source[-1].split()[0] == identity[1],
        "DSO source receipt",
    )
    paths = [str(library.parent), os.getenv("LD_LIBRARY_PATH", "")]
    env = dict(
        os.environ, LC_ALL="C", LD_LIBRARY_PATH=os.pathsep.join(filter(None, paths))
    )
    check(not env.get("LD_PRELOAD"), "unexpected preload")
    start = time_ns()
    raw = subprocess.check_output([worker, library, str(pair)], env=env, timeout=90)
    end = time_ns()
    check(identity == (digest(worker), digest(library)), "changed executable or DSO")
    return dict(
        arm=arm,
        source=SOURCES[arm][0],
        tree=SOURCES[arm][1],
        worker=identity[0],
        dso=identity[1],
        begin_ns=start,
        end_ns=end,
        stdout=raw.decode("ascii"),
        sha256=sha256(raw).hexdigest(),
    )


def decode(item, pair):
    raw = item["stdout"].encode("ascii")
    check(sha256(raw).hexdigest() == item["sha256"], "stdout digest")
    header, *rows, end = map(json.loads, raw.splitlines())
    check(header.pop("pair") == pair and end == {"complete": True}, "worker completion")
    check(
        all(
            type(header[k]) is int and header[k] > 0
            for k in ("gfx", "wave", "driver", "runtime")
        ),
        "ROCm device",
    )
    order = list(range(14))
    start = (0, 5, 10, 0, 5, 10)[pair - 1]
    order = order[start:] + order[:start]
    if pair > 3:
        order.reverse()
    clocks = {}
    for i, row in zip(order, rows, strict=True):
        n, w, metric = CASES[i]
        shape = row["n"], row["width"], row["metric"]
        check(all(type(k) is int for k in shape) and shape == CASES[i], "case order")
        flags = "GEGEEGEGGE" if (pair + i) % 2 else "EGEGGEGEEG"
        ns = row.pop("ns")
        check(
            row["order"] == flags
            and len(ns) == 10
            and all(type(t) is int and t > 0 for t in ns),
            "clock or graph schedule",
        )
        check(
            list(map(float.fromhex, row["observed"])) == [-1.0] + [0.0] * (w - 1),
            "observed",
        )
        check(
            list(map(float.fromhex, row["p"]))
            == [0.5 if w == 1 else 0.75] + [1.0] * (w - 1),
            "inclusive maxT",
        )
        for flag in "EG":
            first, *warm = [t for f, t in zip(flags, ns) if f == flag]
            clocks[n, w, metric, flag] = first, median(warm)
    return header, rows, clocks


def validate(record, pair):
    check(record["pair"] == pair and len(record["runs"]) == 3, "triplet")
    ctx = record["context"]
    cpus = ctx["cpus"]
    check(
        set(ctx) == {"cpp", "driver_sha256", "cpus", "hsa_affinity"}
        and all(re.fullmatch("[0-9a-f]{64}", ctx[k]) for k in ("cpp", "driver_sha256"))
        and cpus
        and cpus == sorted(set(cpus))
        and all(type(c) is int and c >= 0 for c in cpus)
        and (ctx["hsa_affinity"] is None or isinstance(ctx["hsa_affinity"], str)),
        "process context",
    )
    data = {}
    previous = 0
    for arm, item in zip(ORDER[pair - 1], record["runs"], strict=True):
        check(
            item["arm"] == arm and (item["source"], item["tree"]) == SOURCES[arm],
            "arm or source",
        )
        check(
            all(re.fullmatch("[0-9a-f]{64}", item[k]) for k in ("worker", "dso")),
            "binary identity",
        )
        check(
            type(item["begin_ns"]) is type(item["end_ns"]) is int
            and previous <= item["begin_ns"] < item["end_ns"],
            "launch order",
        )
        previous = item["end_ns"]
        data[arm] = decode(item, pair)
    check(
        data["A"][:2] == data["B"][:2] == data["C"][:2],
        "device, schedule or output drift",
    )
    check(len({item["dso"] for item in record["runs"]}) == 3, "identical payloads")
    return data


def report(records):
    common, pairs, previous = {}, [], 0
    for pair, record in zip(range(1, 7), records, strict=True):
        data = validate(record, pair)
        check(previous <= record["runs"][0]["begin_ns"], "pair chronology")
        previous = record["runs"][-1]["end_ns"]
        context = dict(device=data["A"][0], **record["context"])
        for item in record["runs"]:
            context[item["arm"]] = item["worker"], item["dso"]
        if not common:
            common = context
        check(common == context, "worker, DSO or runtime drift")
        pairs.append(data)
    print(json.dumps(common))
    for arm in "BC":
        contrast(pairs, arm)


def contrast(pairs, arm):
    print(
        f"metric n cols request first_A_us first_{arm}_us warm_A_us warm_{arm}_us A/{arm} {arm}_wins ties paired_ratios"
    )
    for n, w, metric in CASES:
        for flag in "EG":
            key = n, w, metric, flag
            times = [
                median(d[a][2][key][j] for d in pairs) / 1000
                for j in (0, 1)
                for a in ("A", arm)
            ]
            ratios = [d["A"][2][key][1] / d[arm][2][key][1] for d in pairs]
            print(
                "spearman" if metric == 2 else "pearson",
                n,
                w,
                flag,
                *(f"{t:.2f}" for t in times),
                f"{median(ratios):.4f}",
                sum(r > 1 for r in ratios),
                ratios.count(1),
                *(f"{r:.4f}" for r in ratios),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("run")
    worker.add_argument("pair", type=int, choices=range(1, 7))
    worker.add_argument(
        "paths",
        type=Path,
        nargs=6,
        metavar="PATH",
        help="worker A, library A, worker B, library B, worker C, library C",
    )
    commands.add_parser("report").add_argument("pairs", type=Path, nargs=6)
    args = parser.parse_args()
    if args.command == "report":
        report(json.loads(p.read_bytes()) for p in args.pairs)
        return
    src = Path(__file__)
    context = dict(
        cpp=digest(src.with_suffix(".cpp")),
        driver_sha256=digest(src),
        cpus=sorted(os.sched_getaffinity(0)),
        hsa_affinity=os.getenv("HSA_OVERRIDE_CPU_AFFINITY_DEBUG"),
    )
    paths = {"A": args.paths[:2], "B": args.paths[2:4], "C": args.paths[4:]}
    record = dict(pair=args.pair, context=context, runs=[])
    for arm in ORDER[args.pair - 1]:
        record["runs"].append(run(arm, args.pair, *paths[arm]))
    validate(record, args.pair)
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
