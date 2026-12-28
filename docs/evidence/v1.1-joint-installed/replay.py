"""Check the recorded CPU fixed-MI pairs. No execution of captured scripts or wheels."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import lzma
from pathlib import Path
import random
import re
from statistics import median
import sys


ARCHIVE = "afa64d88ec11b87f6bd3ab46f2f116a920883512251a60f1d61394a26b64042f"
PROVENANCE = "7d990d978a736b5c693b2d978cddb618bb5cd5c10fb7e253531f01d4e5f566bb"
E = "43d8dd1a3607aeadd1e7c8f9024afd67e90d3340"
J1 = "375010a35af94307e0a72078abb91b21239aa2aa"
J2 = "33bca97818923b6eeef213357bcf24612301e52c"
TRIALS = {"jc1": J1, "jidx1": J2, "jc2": J2}  # Capture order, each with fresh E.
METRICS = {
    "fixed-joint": ["spearman", "mutual_info"],
    "fixed-mi": ["mutual_info"],
    "rank": ["spearman"],
    "mi": ["mutual_info"],
}
CLOCKS = ("eager_ns", "compile_ns", "first_ns", "replace_ns", "after_replace_ns")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(s):
    return sha256(s.encode()).hexdigest()


def pin(obj):
    return digest(
        json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    )


def valid(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def load(blob):
    check(sha256(blob).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def assembly(record):
    """Check the recorded snippets, excluding one detector interval spanning a return."""
    start = int(record["start"], 16)
    check(
        record["symbol"].endswith("24fill_fixed_histogram_f32")
        and 0 < record["bytes"] <= 32768
        and valid(record["objdump_sha256"]),
        "symbol",
    )
    shapes = []
    for loop in record["loops"]:
        lines = [s.split(" ", 2) for s in loop["instructions"]]
        addresses = [int(t[0], 16) for t in lines]
        check(
            addresses == sorted(set(addresses))
            and start <= addresses[0] < addresses[-1] < start + record["bytes"]
            and (loop["first"], loop["last"]) == (hex(addresses[0]), hex(addresses[-1]))
            and lines[-1][1].startswith("j")
            and lines[-1][2] == lines[0][0],
            "back edge",
        )
        ops = [row[1] for row in lines]
        if "ret" in ops:
            check(
                record["source"] == J2 and loop["first"] == "0x1d0348",
                "unexpected return",
            )
            continue
        idx = loop["index"]
        packed = loop["kind"] == "packed"
        suffix, step, load, scale = (
            ("ps", "add " + idx + ",0x10", "XMMWORD", 1)
            if packed
            else ("ss", "inc " + idx, "DWORD", 4)
        )
        check(
            loop["rows_per_step"] == (4 if packed else 1)
            and all(ops.count(op + suffix) >= 2 for op in ("min", "max"))
            and step in [f"{op} {arg}" for _, op, arg in lines]
            and all(
                any(
                    arg.endswith(f",{load} PTR [{base}+{idx}*{scale}]")
                    and op in ("movd", "movdqu")
                    for _, op, arg in lines
                )
                for base in ("rdi", "rdx")
            ),
            "paired bounds",
        )
        shapes.append(loop["kind"])
    expected = ["scalar"] if record["source"] == J1 else ["packed", "scalar"]
    check(shapes == expected and record["shape"] == expected[0], "loop shapes")


def provenance(data):
    builds = data["builds"]
    check(
        set(builds) == {E, J1, J2}
        and [a["source"] for a in data["assembly"]] == [E, J1, J2],
        "sources",
    )
    proofs = {}
    for record in data["assembly"]:
        src = record["source"]
        build = builds[src]
        rec = build["receipt"].splitlines()
        wheel, filename = rec[2].split()
        proof = dict(
            source=src,
            tree=rec[1],
            wheel=wheel,
            extension=rec[12],
            receipt=build["receipt_sha256"],
        )
        check(
            len(rec) == 15
            and rec[0] == src
            and rec[13].startswith("POLARS PACKAGE PROFILE: PASS")
            and rec[14].endswith("backend=v1-rust-cpu")
            and all(record[k] == v for k, v in proof.items()),
            "build binding",
        )
        check(
            valid(build["source_archive_sha256"])
            and sum(
                "$EPHEMERAL/project/crates/gafime-" in x for x in build["compilation"]
            )
            == 5
            and build["compilation"][-1].endswith(f"wheel-{src[:10]}/{filename}"),
            "build log",
        )
        assembly(record)
        proofs[src] = proof
    check(pin(data) == PROVENANCE, "provenance digest")
    return proofs, {k: digest(v) for k, v in data["scripts"].items()}


def cases(diag):
    if diag:
        return {
            f"{m}-{w}": (32769, "mixed", "normal", "screen", m, 7, w)
            for m in ("fixed-joint", "fixed-mi", "rank")
            for w in (1, 2)
        }
    rows = {}

    def add(
        key,
        n,
        p="mixed",
        dist="normal",
        shape="fixed",
        metric="fixed-mi",
        draws=0,
        workers=1,
    ):
        rows[key] = (n, p, dist, shape, metric, draws, workers)

    for n in (511, 512, 16384, 16385, 73727, 73728, 131079):
        add(f"m{n}", n)
    for dist in ("hot", "binary", "holes", "thin"):
        add(dist, 131079, dist=dist)
    for p in ("fp32", "fp64"):
        add(p, 131079, p)
        add(p + "-hot", 131079, p, "hot")
    add("pairs", 131079, shape="screen")
    add("draws", 73728, draws=7, workers=2)
    add("draws-hot", 131079, dist="hot", draws=7, workers=2)
    add("screen", 73728, shape="screen", draws=7, workers=2)
    add("holes-draws", 131079, dist="holes", draws=7, workers=2)
    add("multi", 32769, shape="screen", metric="fixed-joint", draws=7, workers=2)
    add("adaptive", 32769, metric="mi", workers=2)
    return rows


def schedule(tag, cells, scripts):
    diag = tag == "jidx1"
    smoke = {"m131079", "thin", "screen", "m511", "multi"}
    plans = [[]] if diag else [[], []]
    for rnd in range(1, 5):
        keys = list(cells)
        random.Random(357 * rnd).shuffle(keys)
        for key in keys:
            metric, _, w = cells[key][-3:]
            order = (E, TRIALS[tag])
            if (rnd + list(cells).index(key)) % 2:
                order = order[::-1]
            name = f"{'jins' if diag else 'joint'}-{tag}-{key}-{rnd}"
            if diag:
                run = f"joint-inspect/pair.sh {tag} {rnd} {metric} {w}"
                pins = (
                    scripts["joint-inspect/study.py"]
                    + " "
                    + scripts["joint-inspect/pair.sh"]
                )
            else:
                run = f"joint-wheel/pair.sh {tag} {key} {rnd} {w}"
                pins = scripts["joint-wheel/worker.py"]
            command = (
                f"{name} cpu .024 1.4 110 bash ops/{run} {' '.join(order)} {pins}\n"
            )
            part = 0 if diag or (rnd == 1 and key in smoke) else 1
            plans[part].append((command, name, key, rnd, order))
    return plans


def inputs(n, p, dist, seed):
    import numpy as np

    check(
        np.__version__ == "2.5.5" and sys.byteorder == "little",
        "need little-endian NumPy 2.5.5",
    )
    rng = np.random.default_rng([seed, n])
    dtype = np.float64 if p == "fp64" else np.float32
    x = rng.standard_normal((n, 6)).astype(dtype)
    y = (rng.standard_normal(n) + x[:, 0] / 4 + x[:, 1] * x[:, 2] / 3).astype(dtype)
    if dist == "hot":
        y[1:][np.arange(n - 1) % 100 != 0] = 0
    elif dist == "binary":
        x, y = (x > 0).astype(dtype), (y > 0).astype(dtype)
    elif dist == "holes":
        x[::11, 1], x[1::17, 3] = np.nan, np.inf
        y[3::13], y[4::29] = np.nan, -np.inf
    elif dist == "thin":
        y[np.arange(n) % 131 != 0] = np.nan
    return [sha256(a.data).hexdigest() for a in (x, y)]


def result(r, spec, diag, elapsed, timer):
    n, p, dist, shape, label, draws, _ = spec
    metrics = METRICS[label]
    width = 12 if shape == "screen" else 6
    axis = n * (8 if "spearman" in metrics else int(label == "mi"))
    check(
        r["case"] == [p, shape, label, n, draws, 1]
        and r["metrics"] == metrics
        and r["family"] == width
        and r["axis_bytes"] == axis
        and r["eligible"] is (0 < draws * axis <= 16 * 1024**2)
        and r["counters"] == ([draws * width, width, width] if draws else [0] * 3),
        "case",
    )
    for field, length in (("inputs", 2), ("output", 3), ("replaced", 3)):
        check(len(r[field]) == length and all(map(valid, r[field])), "result digests")
    zero = sha256(bytes(width * len(metrics) * (4 if p == "fp32" else 8))).hexdigest()
    check(
        (r["output"][0] == zero)
        == (dist in ("hot", "thin"))
        == (r["output"] == r["replaced"]),
        "zero or replacement",
    )
    oracle = r["oracle"]
    if draws:
        check(
            isinstance(oracle, dict)
            and valid(oracle["maxima"])
            and oracle["checked"] == width * len(metrics)
            and len(oracle["counts"]) == width
            and all(
                len(row) == len(metrics)
                and all(type(x) is int and 0 <= x <= draws for x in row)
                for row in oracle["counts"]
            ),
            "maxT",
        )
    else:
        check(oracle is None, "unexpected maxT")
    check(re.fullmatch(r"(?:\d+\.\d{2} ){3}\d+ \d+ \d+\n", timer), "process timer")
    wall, user, system, rss, _, _ = map(float, timer.split())
    cpu = r.get("cpu_ns", [])
    clocks = [r[k] for k in CLOCKS]
    check(
        len(r["ns"]) == (7 if diag or not draws else 3)
        and ("cpu_ns" in r) == diag
        and len(cpu) == (7 if diag else 0)
        and all(
            type(x) is int and x > 0 for x in [*r["ns"], *cpu, *clocks, r["peak_kib"]]
        )
        and median(r["ns"]) == r["warm_median_ns"],
        "clock series",
    )
    check(
        sum(clocks) + sum(r["ns"]) < elapsed <= (wall + 0.011) * 1e9
        and sum(cpu) <= (user + system + 0.021) * 1e9
        and r["peak_kib"] <= rss,
        "clock bounds",
    )
    return wall, {
        k: v
        for k, v in r.items()
        if k not in ("ns", "peak_kib") and not k.endswith("_ns")
    }


def verify(data, regenerate=False):
    proofs, scripts = provenance(data["provenance"])
    check(set(data["windows"]) == set(TRIALS), "windows")
    hosts, inputs_seen, results, panels = set(), {}, {}, {}
    previous = workers = warm = checked = 0
    for tag, trial in TRIALS.items():
        diag = tag == "jidx1"
        window = data["windows"][tag]
        cells = cases(diag)
        plans = schedule(tag, cells, scripts)
        rows = [row for plan in plans for row in plan]
        check(
            window["plans"] == ["".join(row[0] for row in plan) for plan in plans]
            and len(rows) == len(window["pairs"]),
            "schedule",
        )
        panel = panels[tag] = {key: [] for key in cells}
        for (_, name, key, rnd, order), pair in zip(rows, window["pairs"]):
            spec = cells[key]
            n, p, dist, _, _, _, threads = spec
            seed = 201 if rnd <= 2 else 1379
            guard = pair["guard"]
            a, b = guard["start"], guard["finish"]
            check(
                a["name"] == b["name"] == name
                and valid(guard["sha256"])
                and a["event"] == "start"
                and (a["peak"], a["mem"]) == (0.024, 1.4)
                and a["free"] - a["peak"] > a["soft"]
                and a["ram"] - a["mem"] >= 3
                and b["event"] == "finish"
                and b["rc"] == 0
                and b["reason"] is None
                and 0 < b["elapsed"] <= 110
                and b["minram"] >= 2
                and b["mindisk"] > a["soft"]
                and len(pair["arms"]) == 2,
                "guard or arms",
            )
            start, end = [
                int(datetime.fromisoformat(x["ts"]).timestamp()) * 10**9 for x in (a, b)
            ]
            driver = "joint-wheel/worker.py"
            checks = (
                ("joint-inspect/study.py", "joint-inspect/pair.sh")
                if diag
                else (driver,)
            )
            stdout = [f"$WORK/ops/{x}: OK" for x in checks]
            folder = "ops/joint-inspect/results" if diag else "run/joint-wheel"
            arms, seconds = {}, 0
            for src, entry in zip(order, pair["arms"]):
                workers += 1
                w, proof = entry["worker"], proofs[src]
                check(
                    pin(w) == entry["public_sha256"]
                    and valid(entry["original_sha256"])
                    and digest(entry["timer"]) == entry["time_sha256"],
                    "worker digest",
                )
                prefix = f"$WORK/{folder}/{tag}/{key}/{rnd}/{src[:10]}"
                if not diag:
                    rec = data["provenance"]["builds"][src]["receipt"]
                    stdout.append(rec.splitlines()[2].split()[1] + ": OK")
                stdout.extend(
                    [
                        entry["original_sha256"] + f"  {prefix}.json",
                        entry["time_sha256"] + f"  {prefix}.time",
                    ]
                )
                identity = {k: proof[k] for k in ("source", "wheel", "extension")}
                identity.update(
                    process=workers,
                    cpu=[2, 3],
                    rayon=str(threads),
                    reverse=rnd % 2 == 0,
                    cache_size="1",
                    python="3.15.3",
                    numpy="2.5.5",
                    helper=scripts["time_core_statistics.py"],
                    runner=scripts["time_draw_axes.py"],
                )
                check(
                    w["identity"] == identity
                    and w["machine"] == "x86_64"
                    and valid(w["host_sha256"])
                    and w["round"] == rnd
                    and w["seed"] == seed,
                    "worker identity",
                )
                hosts.add(w["host_sha256"])
                if diag:
                    check(
                        w["proof"] == proof
                        and w["fixture"] == scripts[driver]
                        and w["driver"] == scripts[checks[0]]
                        and w["pair"] == scripts[checks[1]],
                        "diagnostic",
                    )
                else:
                    check(
                        w["worker"] == scripts[driver]
                        and w["key"] == key
                        and w["profile"] == p
                        and w["distribution"] == dist
                        and w["tree"] == proof["tree"]
                        and w["receipt"] == proof["receipt"],
                        "primary",
                    )
                check(
                    max(previous, start) < w["first"] < w["last"] < end + 10**9,
                    "process order",
                )
                previous = w["last"]
                r = arms[src] = w["result"]
                wall, semantic = result(
                    r, spec, diag, w["last"] - w["first"], entry["timer"]
                )
                seconds += wall
                warm += len(r["ns"])
                checked += (r["oracle"] or {}).get("checked", 0)
                fixture = (n, p, dist, seed)
                check(
                    inputs_seen.setdefault(fixture, r["inputs"]) == r["inputs"],
                    "input change",
                )
                check(
                    results.setdefault((*spec[:-1], seed), semantic) == semantic,
                    "semantic mismatch",
                )
            check(
                seconds <= b["elapsed"] + 0.021 and stdout == guard["stdout"],
                "log binding",
            )
            panel[key].append((arms[E], arms[trial]))
    check(
        len(hosts) == 1
        and len(inputs_seen) == 32
        and len(results) == 48
        and (workers, warm, checked) == (400, 2480, 1632),
        "inventory",
    )
    if regenerate:
        for fixture, expected in inputs_seen.items():
            check(inputs(*fixture) == expected, "regenerated fixture")
    return panels


def summary(pairs):
    def values(r):
        d = {k: r[k] for k in CLOCKS}
        d.update(
            warm_ns=median(r["ns"]),
            compile_first_ns=r["compile_ns"] + r["first_ns"],
            peak_kib=r["peak_kib"],
        )
        if "cpu_ns" in r:
            d["cpu_ns"] = median(r["cpu_ns"])
        return d

    rows = [(values(x), values(y)) for x, y in pairs]
    stats = {}
    for field in rows[0][0]:
        base, trial = zip(*[(x[field], y[field]) for x, y in rows])
        changes = [
            y - x if field == "peak_kib" else 100 * (1 - y / x)
            for x, y in zip(base, trial)
        ]
        stats[field] = dict(
            base=base,
            trial=trial,
            rounds=changes,
            change=median(changes),
            lower=sum(x > y for x, y in zip(base, trial)),
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", action="store_true", help="also regenerate inputs with NumPy 2.5.5"
    )
    parser.add_argument(
        "--json", action="store_true", help="all paired components and round medians"
    )
    args = parser.parse_args()
    data = load(Path(__file__).with_name("workers.json.xz").read_bytes())
    panels = verify(data, args.inputs)
    stats = {
        tag: {k: summary(v) for k, v in panel.items()} for tag, panel in panels.items()
    }
    if args.json:
        print(json.dumps(stats, allow_nan=False, indent=2))
        return
    print(
        "400 workers, 2480 warm samples, 1632 maxT cells. Positive % means less time."
    )
    for tag, cases_ in stats.items():
        wins = sum(s["warm_ns"]["lower"] for s in cases_.values())
        print(f"\n{tag}  E vs {TRIALS[tag][:8]}  {wins}/{4 * len(cases_)} warm wins")
        print(
            "cell           E ms   trial ms    warm% wins  compile%  first%  sum%  eager%  update%  next%  KiB delta  CPU%"
        )
        for key, s in cases_.items():
            w = s["warm_ns"]
            print(
                f"{key:13} {median(w['base']) / 1e6:8.4f} {median(w['trial']) / 1e6:8.4f}"
                f" {w['change']:+7.1f}  {w['lower']}/4",
                *(
                    f"{s[k]['change']:+6.1f}"
                    for k in (
                        "compile_ns",
                        "first_ns",
                        "compile_first_ns",
                        "eager_ns",
                        "replace_ns",
                        "after_replace_ns",
                    )
                ),
                f"{s['peak_kib']['change']:+8.0f}",
                f"{s['cpu_ns']['change']:+7.1f}" if "cpu_ns" in s else "",
            )


if __name__ == "__main__":
    main()
