"""Reconcile historical Core P and PH wheel measurements. Never run packed code."""

import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
ARCHIVE = "ee5ae84cd8cf1f1cef2dd71573a0aad52794a4c0fe516083dbab74624908260f"
PLAN = "0f5132b347373339abdc2a1e4e1cbc66d29ceb787acb1025bcd4a6a47b82dd85"
LAYOUT = "9aa7d6ec598e69eb6b3da6c6eadef4e3020f12ca96cdfb236467503138b1d783"
PH = [
    "51529db7509b4986687c4bc6e70589b04a15a4b4",
    "bbffd4ca110044cff0eea8c798625625805b0bae",
    "151a380fad3d0039d37f06646adbc77b45e909c698ac0312ea7b239822c0322e",
    "531a6c2f798babf321e1b070f9f452f92b87d094fe171054778354d708180e27",
]
CASES = {
    "short": ("mixed", 4096),
    "short1": ("mixed", 4096),
    "lane32": ("fp32", 4096),
    "float": ("fp64", 65537),
    "joint": ("mixed", 65537),
    "ties12": ("mixed", 65537),
    "ordered": ("mixed", 186407),
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(s):
    return sha256(s.encode()).hexdigest()


def load(blob):
    check(sha256(blob).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def helpers(checkout):
    def checked(name, expected):
        path = checkout / name
        check(
            sha256(path.read_bytes()).hexdigest() == expected,
            "checked-out helper " + name,
        )
        return runpy.run_path(str(path))

    layout = checked("docs/evidence/v1.1-draw-layout/replay.py", LAYOUT)
    facts = checked("docs/evidence/v1.1-unary-facts/replay.py", layout["FACTS"])
    quota = checked("tests/release_measure/draw_quota.py", layout["QUOTA"])
    return layout, facts, quota["verifier"]()


def controls(facts, record, cell, inputs):
    profile, n = CASES[cell]
    wide = cell == "ties12"
    shape = "ties12" if wide else "fixed"
    label = "joint" if cell == "joint" else "rank"
    check(record["case"] == [profile, shape, label, n, 25, 1], "case")
    if not wide:
        facts["controls"](record)
        if inputs:
            facts["check_inputs"](record)
        return
    # The wide fixture has twelve unary features, no pairwise screening.
    oracle = record["oracle"]
    check(
        record["metrics"] == ["spearman"]
        and record["family"] == 12
        and record["counters"] == [300, 12, 12]
        and record["axis_bytes"] == 8 * n
        and record["eligible"] is True,
        "wide family",
    )
    check(
        oracle["checked"] == len(oracle["counts"]) == 12
        and all(
            len(r) == 1 and type(r[0]) is int and 0 <= r[0] <= 25
            for r in oracle["counts"]
        ),
        "wide oracle",
    )
    if inputs:
        import numpy as np

        rng = np.random.default_rng(201)
        x = rng.integers(-3, 4, (n, 12)).astype(np.float32)
        y = rng.integers(-5, 6, n).astype(np.float32)
        y[::11], y[1::11] = -0.0, 0.0
        check(
            record["inputs"] == [sha256(v.data).hexdigest() for v in (x, y)],
            "wide inputs",
        )


def artifact(build, identity):
    text = build["receipt"]
    lines = text.splitlines()
    wheel, name = lines[2].split()
    check(
        [*lines[:2], wheel, lines[12]] == identity
        and lines[13] == "POLARS PACKAGE PROFILE: PASS python=3.15 polars=2.2.0"
        and lines[14].startswith("INSTALLED WHEEL: PASS version=1.0.0 ")
        and lines[14].endswith(" backend=v1-rust-cpu"),
        "wheel identity",
    )
    folder = "$WORK/run/clean/wheel-" + identity[0][:10] + "/"
    log = "\n".join(build["compilation"])
    check(
        folder + name in log
        and all(
            folder + "project/crates/gafime-" + lib + ")" in log
            for lib in ("types", "cpu", "gpu-sys", "orchestrator", "py")
        ),
        "compilation",
    )
    return sha(text), name + ": OK"


def worker(entry, scope, build, arm, key, rd, stamp, pins, pin):
    layout, facts, unpack = scope
    identity, receipt, name = build
    raw, timer = entry["worker"], entry["timer"]
    check(
        entry["public_sha256"] == sha(raw)
        and entry["time_sha256"] == sha(timer)
        and entry["wheel_check"] == name,
        "worker digests",
    )
    obj = json.loads(raw)
    check(
        (obj["tag"], obj["cell"], obj["round"], obj["who"]) == ("h1", key, rd, arm),
        "worker label",
    )
    check(
        obj["harness"] == layout["QUOTA"]
        and obj["scripts"] == pins
        and obj["driver"] == pins["worker.py"]
        and obj["fingerprint"] == pin,
        "driver identity",
    )
    r = obj["record"]
    check(
        [r["source"], obj["tree"], r["wheel"], r["extension"]] == identity
        and obj["receipt"] == receipt,
        "installed bytes",
    )
    workers = "1" if key == "short1" else "2"
    threads = dict(
        RAYON_NUM_THREADS=workers,
        OPENBLAS_NUM_THREADS="1",
        POLARS_MAX_THREADS="1",
        GAFIME_V1_ANALYZE_CACHE_SIZE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    check(
        obj["threads"] == threads
        and r["rayon"] == workers
        and r["cache_size"] == "1"
        and r["cpu"] == [2, 3]
        and (r["python"], r["numpy"]) == ("3.15.3", "2.5.5"),
        "runtime",
    )
    check(
        obj["columns"] == r["family"]
        and obj["fixture"]
        == ("integer-ties12-unary-v1" if key == "ties12" else "stock")
        and r["reverse"] is (rd % 2 == 0)
        and len(r["ns"]) == 3,
        "workload",
    )
    data, cost = unpack(r)
    clock = layout["timing_check"](obj, stamp["start"], stamp["finish"], timer, cost)
    return obj["host_sha256"], r["pid"], data, cost, clock


def verify(bundle, scope, inputs=False):
    layout, facts, _ = scope
    if inputs:
        import numpy as np

        check(np.__version__ == "2.5.5", "recorded NumPy required")
    pins = bundle["pins"]
    names = ("plan.py", "worker.py", "pair.sh")
    check(
        all(sha(bundle["scripts"][n]) == pins[n] for n in names)
        and sha(bundle["plan"]) == PLAN,
        "plan and drivers",
    )
    pin = sha("".join(pins[n] for n in names))
    builds = {
        arm: (v, *artifact(bundle["builds"][arm], v))
        for arm, v in (("P", layout["BUILDS"]["P"]), ("PH", PH))
    }
    cases = {k: [] for k in CASES}
    reference = {}
    hosts, pids, used = set(), set(), set()
    previous = 0
    for line in bundle["plan"].splitlines():
        label, *_, key, rd, pool, a, s, b, t, d = line.split()
        i = int(rd)
        order = ("PH", "P") if i in (1, 4) else ("P", "PH")
        check(
            i == len(cases[key]) + 1
            and d == pin
            and (a, b) == order
            and [s, t] == [builds[k][0][0] for k in order]
            and pool == ("1" if key == "short1" else "2"),
            "schedule",
        )
        pair = bundle["pairs"][label]
        stamp = pair["guard"]
        start, end = stamp["start"], stamp["finish"]
        check(
            start["event"] == "start"
            and end["event"] == "finish"
            and start["name"] == end["name"] == label
            and end["rc"] == 0
            and end["reason"] is None,
            "guard status",
        )
        check(
            start["peak"] == 0.04
            and start["mem"] == 3.25
            and start["free"] - start["peak"] > start["soft"]
            and start["ram"] - start["mem"] >= 3,
            "guard headroom",
        )
        check(set(pair["workers"]) == set(order), "arms")
        used.add(label)
        costs = {}
        for arm in order:
            host, pid, data, cost, (begin, finish) = worker(
                pair["workers"][arm], scope, builds[arm], arm, key, i, stamp, pins, pin
            )
            hosts.add(host)
            check(
                pid not in pids and len(hosts) == 1 and previous < begin,
                "process identity or overlap",
            )
            pids.add(pid)
            gap = (begin - previous) / 1e9
            previous = finish
            if key not in reference:
                controls(facts, data, key, inputs)
                reference[key] = data
            check(data == reference[key], "changed inputs, reports or oracle")
            costs[arm] = cost
        check(
            sum(c["wall_s"] for c in costs.values()) <= end["elapsed"] + 0.04,
            "pair wall time",
        )
        cases[key].append((costs["P"], costs["PH"], gap))
    check(
        len(pids) == 56
        and used == set(bundle["pairs"])
        and all(len(v) == 4 for v in cases.values()),
        "coverage",
    )
    return cases


def summarize(scope, cases):
    report = {}
    for key, pairs in cases.items():
        stats = scope[0]["summary"](pairs)
        ratios = [a["warm_ns"] / b["warm_ns"] for a, b, _ in pairs]
        stats["warm_pairs"] = ratios
        stats["warm_by_first"] = {
            a: median(ratios[k] for k in indices)
            for a, indices in (("P", [1, 2]), ("PH", [0, 3]))
        }
        report[key] = stats
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=HERE.parents[2])
    parser.add_argument(
        "--inputs", action="store_true", help="regenerate hashes with NumPy 2.5.5"
    )
    args = parser.parse_args()
    scope = helpers(args.checkout)
    cases = verify(load((HERE / "workers.json.xz").read_bytes()), scope, args.inputs)
    print(json.dumps(summarize(scope, cases), indent=2, allow_nan=False))
