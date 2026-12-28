"""Verify the three HIP maxT policies offline and compute matched process contrasts."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import runpy
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENT = ROOT / "tests/gpu/experiments"
INDEX = "06bdbd5b4e72f1a0b1eb0c061639777992340356e6c61fec4fa5748750563508"


def require(valid, what):
    if not valid:
        raise ValueError(what)


def checked(path, digest, checkout=False):
    data = path.read_bytes()
    if checkout:
        data = data.replace(b"\r\n", b"\n")
    require(sha256(data).hexdigest() == digest, f"digest {path.name}")
    return data


def read():
    meta = json.loads(checked(HERE / "manifest.json", INDEX, True))
    for name, digest in meta["scripts"].items():
        checked(ROOT / name, digest, True)
    files = {k: checked(HERE / k, v, True) for k, v in meta["members"].items()}
    return meta, files


def roles(path, expected):
    # The original sha256sum list used absolute paths. Retain its role order.
    require(
        [line.split()[0] for line in path.read_text().splitlines()]
        == list(expected.values()),
        "ordered input hashes",
    )


def against(root, meta, files):
    # Trusted original layout. No probe or device API runs.
    timing = meta["timing"]
    folder = root / ("pace-" + timing["revision"][:10])
    for k in ("source", "hashes"):
        checked(folder / k, timing[k + "_sha256"])
    roles(folder / "hashes", timing["inputs"])
    for name, digest in meta["ops"].items():
        checked(root.parent / "ops" / name, digest)
    for g in meta["guards"]:
        checked(root / (g["job"] + ".log"), g["log"])
    for name in ("summary", *(f"{i}.json" for i in range(1, 7))):
        require(
            (folder / name).read_bytes()
            == files[name if name != "summary" else "summary.txt"],
            name,
        )
    for arm, entry in meta["arms"].items():
        tag = entry["revision"][:10]
        ledger = root / f"hip-ledger-{tag}-1"
        library = root / f"lib-{tag}-rocm-test"
        for k, v in entry["build"].items():
            checked(library / k, v)
        for k, v in entry["originals"].items():
            checked(ledger / k, v)
        roles(ledger / "inputs", entry["trace_inputs"])
        checked(ledger / "check", entry["trace_inputs"]["check"])
        checked(folder / arm, timing["inputs"]["worker_" + arm])
        checked(library / "libgafime_rocm_v1.so", entry["trace_inputs"]["dso"])
        log = (ledger / "log").read_bytes().splitlines()
        require(
            re.fullmatch(rb"\[Inferior 1 \(process \d+\) exited normally\]", log[-1]),
            "exit",
        )
        start = log.index(files["direct.txt"].splitlines()[0])
        require(not any(s.startswith(b"HIT ") for s in log[:start]), "early hit")
        require(
            b"\n".join(log[start:-1]) + b"\nexited normally\n" == files[arm + ".trace"],
            "trace projection",
        )


def replay(meta, files):
    pace = runpy.run_path(str(EXPERIMENT / "rocm_replay_pace.py"))
    verify = runpy.run_path(str(EXPERIMENT / "rocm_replay_dispatch.py"))["verify"]
    direct = files["direct.txt"].decode().splitlines()
    inputs = meta["timing"]["inputs"]
    for arm, entry in meta["arms"].items():
        require(
            (entry["revision"], entry["tree"]) == pace["SOURCES"][arm]
            and inputs["dso_" + arm] == entry["trace_inputs"]["dso"]
            and entry["originals"]["direct"] == meta["members"]["direct.txt"]
            and entry["originals"]["dispatch.gdb"]
            == meta["members"]["dispatch.gdb.txt"],
            "trace provenance",
        )
        trace = files[arm + ".trace"].decode().splitlines()
        verify(trace, direct, arm == "A", arm == "B")
        for wrong in set("ABC") - {arm}:
            try:
                verify(trace, direct, wrong == "A", wrong == "B")
            except ValueError:
                continue
            raise ValueError(f"{arm} passed as {wrong}")

    records = [json.loads(files[f"{i}.json"]) for i in range(1, 7)]
    # Re-run source, launch order, shape, clock, p-value and context checks.
    require(
        records[0]["context"]["cpp"] == inputs["pace.cpp"]
        and records[0]["context"]["driver_sha256"] == inputs["pace.py"],
        "timing source",
    )
    output = io.StringIO()
    with redirect_stdout(output):
        pace["report"](records)
    require(output.getvalue().encode() == files["summary.txt"], "original summary")
    last = 0
    for g in meta["guards"]:
        start, stop = [
            int(datetime.fromisoformat(g[k]).timestamp()) for k in ("begin", "end")
        ]
        require(
            last <= start <= stop
            and abs(stop - start - g["elapsed"]) < 1.1
            and g["rc"] == 0
            and g["amd_start"] <= 25,
            "guard envelope",
        )
        last = stop
    batches = []
    for i, (g, r) in enumerate(zip(meta["guards"][-6:], records, strict=True), 1):
        start, stop = [
            int(datetime.fromisoformat(g[k]).timestamp()) for k in ("begin", "end")
        ]
        require(
            g["job"] == f"hip3-pace-{i}"
            and start * 10**9 <= r["runs"][0]["begin_ns"]
            and r["runs"][-1]["end_ns"] < (stop + 1) * 10**9,
            "process envelope",
        )
        for run in r["runs"]:
            require(
                all(run[k] == inputs[k + "_" + run["arm"]] for k in ("worker", "dso")),
                "link identity",
            )
        batches.append(pace["validate"](r, i))
    device = batches[0]["A"][0]
    require(
        direct[0]
        == "DEVICE gfx{gfx} wave={wave} driver={driver} runtime={runtime}".format(
            **device
        ),
        "timing and trace context",
    )
    return batches


def report(batches, first):
    groups = defaultdict(list)
    print(
        "first" if first else "warm",
        "metric rows width request A_us B_us C_us A/B A/C B/C B_beats_A C_beats_A C_beats_B",
    )
    for key in sorted(batches[0]["A"][2], key=lambda k: (-k[2], k)):
        n, w, m, flag = key
        times = {a: [d[a][2][key][0 if first else 1] for d in batches] for a in "ABC"}
        pooled = [median(t) / 1000 for t in times.values()]
        ratios = []
        wins = []
        for label in ("AB", "AC", "BC"):
            x, y = label
            r = [a / b for a, b in zip(times[x], times[y], strict=True)]
            ratios.append(median(r))
            wins.append(sum(v > 1 for v in r))
            groups[flag, label].append(r)
            if m == 2 and w > 1:
                groups["short" if n <= 512 else "long", label].append(r)
        print(
            "spearman" if m == 2 else "pearson",
            n,
            w,
            flag,
            *(f"{v:.2f}" for v in pooled),
            *(f"{v:.4f}" for v in ratios),
            *wins,
        )
    print("group baseline/trial cells_won cells pairs_won ties pairs")
    for key, rows in sorted(groups.items()):
        ratios = [x for row in rows for x in row]
        print(
            *key,
            sum(median(r) > 1 for r in rows),
            len(rows),
            sum(x > 1 for x in ratios),
            ratios.count(1),
            len(ratios),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--first",
        action="store_true",
        help="use first call per request on the shared handle",
    )
    parser.add_argument(
        "--against", type=Path, help="verify original private run folder"
    )
    args = parser.parse_args()
    meta, files = read()
    if args.against:
        against(args.against, meta, files)
    report(replay(meta, files), args.first)
