"""Offline checks and paired timings for the installed Q/F unary study."""

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import itertools
import json
import lzma
from pathlib import Path
import runpy
from statistics import median
import struct
import tempfile

HERE = Path(__file__).resolve().parent
ARCHIVE = "b0cd0b0b5a5ac7a3ac74d548245daf2dec05053bdc221bad6fa9a8b28d3d0e37"
STREAMS = "6036d89b75551325063d691ad96b901de873e454d2e189f1bb852b4d8475b8e7"
COMPARE = "99804c8ac1c2b1c675c2f13d1de0a00d5e4f987e037872e7730f48dd0b8d3d59"
ARMS = {
    "Q": (
        "a1865700e3764b4a909a60dc12b3c063e67747c7",
        "da02f5f4d83f9326455574ebe686be05746d91c2",
    ),
    "F": (
        "2151f4b72d6983fba4a859506f81f0c68d1e105f",
        "42d2fca2b172189258dad0f8e0288142f005a0b5",
    ),
}
STAGES = {
    "qp": ("pair", "QFFQ", "small bound tail one large joint screen all ctrl"),
    "sp": ("plant", "FQQFQFFQ", "planted stripe end idle short"),
}
METRICS = ["pearson", "spearman", "mutual_info", "r2"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    packed = (HERE / "raw.json.xz").read_bytes()
    require(sha256(packed).hexdigest() == ARCHIVE, "archive SHA-256")
    return json.loads(lzma.decompress(packed))


def verifier(files):
    # Use the original comparator with its exact sibling files, even if a
    # later checkout changes a driver or converts text to CRLF. The worker
    # and its Linux-only dependencies are never imported.
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("time_draw_axes", "time_core_statistics", "compare_draw_axes"):
            path = Path(tmp) / f"{name}.py"
            path.write_bytes(files[f"tests/release_measure/{path.name}"].encode())
        path = Path(tmp) / "compare_draw_axes.py"
        require(sha256(path.read_bytes()).hexdigest() == COMPARE, "comparator")
        return runpy.run_path(str(path))["unpack"]


def identity(files, arm):
    source, tree = ARMS[arm]
    prefix = f"run/clean/wheel-{source[:10]}"
    receipt = files[f"{prefix}/receipt"].splitlines()
    require(receipt[:2] == [source, tree], "source/tree")
    compilation = files[f"{prefix}/compilation.log"]
    for name in ("types", "orchestrator", "gpu-sys", "cpu", "py"):
        require(f"$WORK/{prefix}/project/crates/gafime-{name})" in compilation, "build")
    wheel, name = receipt[2].split()
    require(f"$WORK/{prefix}/{name}" in compilation, "wheel path")
    return dict(source=source, wheel=wheel, extension=receipt[12]), name


def schedule(files):
    for stage, (plan, first, groups) in STAGES.items():
        expected = {
            (g, n)
            for g in groups.split()
            for n in range(1, len(first) + 1)
            if n <= 4 or g in ("idle", "short")
        }
        lines = files[f"ops/facts-{plan}.plan"].splitlines()
        for left, right in zip(lines[::2], lines[1::2], strict=True):
            g, i = left.split()[7:9]
            n = int(i)
            require((g, n) in expected, "unexpected or duplicate pair")
            expected.remove((g, n))
            arms = "QF" if first[n - 1] == "Q" else "FQ"
            for line, arm in zip((left, right), arms):
                tag, cpu, _, _, _, bash, script, *args = line.split()
                require(
                    (tag, cpu, bash, script)
                    == (
                        f"facts-{stage}-{g}-{n}{arm}",
                        "cpu",
                        "bash",
                        "ops/facts-pair.sh",
                    ),
                    "launch",
                )
                require(
                    args[:5] == [g, i, arm, ARMS[arm][0], "1" if g == "one" else "2"],
                    "job",
                )
            require(left.split()[12:] == right.split()[12:], "paired options")
            flags = " ".join(left.split()[12:])
            opts = dict(t.strip().partition(" ")[::2] for t in flags.split("--")[1:])
            axes = [opts[k].split() for k in ("precision", "shape", "metrics")]
            size = [int(opts[k]) for k in ("rows", "draws", "bootstrap")]
            cases = [[*row, *size] for row in itertools.product(*axes)]
            require(int(opts["repeats"]) == (3 if stage == "qp" else 7), "repeats")
            yield stage, g, n, arms, opts, cases if n % 2 else cases[::-1]
        require(not expected, "missing pairs")


def check_inputs(record):
    """Regenerate the archived fixtures without importing GAFIME."""
    import numpy as np

    profile, shape, _, rows, *_ = record["case"]
    dtype = np.float64 if profile == "fp64" else np.float32
    rng = np.random.default_rng(201)
    x = rng.standard_normal((rows, 6)).astype(dtype)
    if shape.startswith("signal-"):
        y = x[:, 2] / dtype(8) - x[:, 0]
        if shape == "signal-masked":
            for col, offset, stride in ((1, 0, 17), (3, 1, 31), (5, 3, 43)):
                x[offset::stride, col] = np.nan
    else:
        y = (rng.standard_normal(rows) + x[:, 0] * x[:, 1] / 4).astype(dtype)
        if shape == "partial":
            x[0, 1], x[1, 3] = np.inf, np.nan
        if shape == "missing":
            y[::31], y[1::43] = np.nan, np.inf
    require(
        record["inputs"] == [sha256(v.data).hexdigest() for v in (x, y)],
        f"input bytes for {record['case']}",
    )


def controls(record):
    profile, shape, label, rows, draws, _ = record["case"]
    family = {
        "signal-default": 21,
        "signal-masked": 12,
        "screen": 12,
        "missing": 12,
    }.get(shape, 6)
    metrics = {
        "default": METRICS,
        "rank": METRICS[1:2],
        "mi": METRICS[2:3],
        "joint": METRICS[1:3],
        "pearson": METRICS[:1],
    }[label.removeprefix("fixed-")]
    require(
        (record["family"], record["metrics"]) == (family, metrics), "family or metrics"
    )
    require(
        record["counters"] == ([draws * family, family, family] if draws else [0] * 3),
        "counters",
    )
    width = 4 if profile == "fp32" else 8
    axis = rows * (
        width * ("spearman" in metrics)
        + int("mutual_info" in metrics and not label.startswith("fixed-"))
    )
    require(
        record["axis_bytes"] == axis
        and record["eligible"]
        is (0 < axis * min(draws, 32) <= 2**24 and shape != "missing"),
        "order model",
    )
    oracle = record["oracle"]
    if draws:
        counts = oracle["counts"]
        require(
            len(counts) == family
            and oracle["checked"] == family * len(metrics)
            and all(
                len(row) == len(metrics)
                and all(type(c) is int and 0 <= c <= draws for c in row)
                for row in counts
            ),
            "oracle shape",
        )
    else:
        require(oracle is None, "unexpected oracle")

    def zero(n):
        return sha256(bytes(n * width * len(metrics))).hexdigest()

    zeros = dict(
        observed=record["output"][0] == zero(family),
        replaced=record["replaced"][0] == zero(family),
        maxima=oracle["maxima"] == zero(draws) if draws else None,
    )
    if shape.startswith("signal-"):
        sig = record["signal"]
        require(
            record["openblas"] == record["polars"] == "1"
            and sig["seed"] == 7
            and sig["anchor"] == "interaction:0"
            and sig["metric_ids"] == [1 + METRICS.index(m) for m in metrics],
            "signal identity",
        )
        require(
            sig["missing"]
            == ([0, 241, 0, 133, 0, 96] if shape == "signal-masked" else [0] * 6),
            "mask",
        )
        if draws:
            p = 1 / (draws + 1)
            if width == 4:
                p = struct.unpack("f", struct.pack("f", p))[0]
            require(
                sig["detected"] is True
                and counts[0] == [0] * len(metrics)
                and sig["p_values"] == [p] * len(metrics)
                and p <= sig["p_limit"],
                "planted decision",
            )
            if label == "fixed-mi":
                require(
                    zeros == dict(observed=False, replaced=True, maxima=True)
                    and sig["scores"][0] > 0,
                    "planted fixed MI",
                )
        else:
            require(sig["p_values"] == [], "zero draws")
    return zeros


def worker(files, stage, group, n, arm, wheel, prior):
    name = f"facts-{stage}-{group}-{n}{arm}"
    path = f"run/draw-facts/{group}/{n}{arm}"
    log = files[f"run/{name}.log"].splitlines()
    start, finish = map(ast.literal_eval, (log[0], log[-1]))
    require(
        start["name"] == finish["name"] == name
        and start["event"] == "start"
        and finish["event"] == "finish"
        and finish["rc"] == 0
        and finish["reason"] is None,
        "guard",
    )
    require(
        log[1:3]
        == [
            "$WORK/draw-default/tests/release_measure/time_draw_axes.py: OK",
            f"{wheel}: OK",
        ],
        "preflight",
    )
    begin, end = map(datetime.fromisoformat, log[3:5])
    # The guard timestamps are truncated to whole seconds.
    limit = datetime.fromisoformat(finish["ts"]) + timedelta(seconds=1)
    require(
        datetime.fromisoformat(start["ts"]) <= begin < end < limit
        and (not prior or prior <= begin),
        "chronology",
    )
    require(files[path + ".time"] == log[5] + "\n", "time receipt")
    wall, _, _, rss, _, _ = log[5].split()
    require(abs(float(wall) - (end - begin).total_seconds()) < 0.2, "wall time")
    return files[path + ".jsonl"], begin, end, int(rss)


def summary(pairs):
    def stats(key):
        m = [(order, pair["Q"][key], pair["F"][key]) for order, pair in pairs]
        ratios = [q / f for _, q, f in m]
        return dict(
            Q=median(q for _, q, _ in m),
            F=median(f for _, _, f in m),
            ratio=median(ratios),
            wins=sum(x > 1 for x in ratios),
            QF=median(q / f for a, q, f in m if a == "QF"),
            FQ=median(q / f for a, q, f in m if a == "FQ"),
            ratios=ratios,
        )

    return {k: stats(k) for k in pairs[0][1]["Q"] if k.endswith("_ns")}


def replay(files):
    unpack = verifier(files)
    identities = {a: identity(files, a) for a in ARMS}
    joined = sha256()
    pids = set()
    baseline = {}
    clocks = defaultdict(list)
    processes = []
    previous = None
    for stage, g, n, order, opts, cases in schedule(files):
        times = defaultdict(dict)
        peaks = {}
        for arm in order:
            build, wheel = identities[arm]
            stream, begin, end, rss = worker(files, stage, g, n, arm, wheel, previous)
            joined.update(stream.encode())
            if arm == order[1]:
                gap = (begin - previous).total_seconds()
            previous = end
            records = list(map(json.loads, stream.splitlines()))
            require([v["case"] for v in records] == cases, "case order")
            pid = records[0]["pid"]
            require(type(pid) is int and pid > 0 and pid not in pids, "PID")
            pids.add(pid)
            peak = 0
            for r in records:
                env = dict(
                    pid=pid,
                    rayon="1" if g == "one" else "2",
                    python="3.15.3",
                    numpy="2.5.5",
                    cpu=[2, 3],
                    cache_size="1",
                    **build,
                )
                require(
                    all(r[k] == v for k, v in env.items())
                    and r["reverse"] is (n % 2 == 0),
                    "worker identity",
                )
                data, t = unpack(r)
                require(
                    data["repeats"] == int(opts["repeats"])
                    and ("resident" in data) == ("resident" in opts),
                    "sample plan",
                )
                require(
                    peak
                    <= t.get("pre_oracle_kib", t["peak_kib"])
                    <= t["peak_kib"]
                    <= rss,
                    "RSS",
                )
                peak = t["peak_kib"]
                key = (stage, g, *r["case"])
                require(data == baseline.setdefault(key, data), "invariant mismatch")
                times[key][arm] = t
            peaks[arm] = rss
        for key, pair in times.items():
            clocks[key].append((order, pair))
        processes.append(
            dict(
                stage=stage, group=g, round=n, order=order, gap_s=gap, maxrss_kib=peaks
            )
        )
    cells = []
    for key, data in sorted(baseline.items()):
        stage, g, *_ = key
        require(len(clocks[key]) == (8 if g in ("idle", "short") else 4), "coverage")
        cells.append(
            dict(
                stage=stage,
                group=g,
                **data,
                zeros=controls(data),
                clocks=summary(clocks[key]),
            )
        )
    require(
        len(pids) == 128 and len(cells) == 34 and joined.hexdigest() == STREAMS,
        "worker streams",
    )
    return dict(processes=processes, cells=cells)


def restore(files, root):
    root.mkdir()
    for name, text in files.items():
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()), "archive path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--restore", type=Path, help="new directory for raw files")
    cli.add_argument(
        "--json", action="store_true", help="all clock scopes, gaps and process RSS"
    )
    cli.add_argument(
        "--verify-inputs",
        action="store_true",
        help="regenerate input digests with NumPy (recorded version 2.5.5)",
    )
    args = cli.parse_args()
    files = load()
    result = replay(files)
    if args.verify_inputs:
        for cell in result["cells"]:
            check_inputs(cell)
    if args.restore:
        restore(files, args.restore)
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print(
        "stage group profile shape metrics rows Q_ms F_ms Q/F wins pairs QF FQ resident_Q/F"
    )
    for cell in result["cells"]:
        warm = cell["clocks"]["warm_ns"]
        resident = cell["clocks"].get("resident_ns")
        print(
            cell["stage"],
            cell["group"],
            *cell["case"][:4],
            *(f"{warm[a] / 1e6:.4f}" for a in "QF"),
            f"{warm['ratio']:.3f}",
            warm["wins"],
            len(warm["ratios"]),
            f"{warm['QF']:.3f}",
            f"{warm['FQ']:.3f}",
            f"{resident['ratio']:.3f}" if resident else "-",
        )


if __name__ == "__main__":
    main()
