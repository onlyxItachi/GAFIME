"""Recover the installed Core top-K timing streams and compare matched cells."""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from statistics import median
import struct
import sys
from zipfile import ZipFile

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-ranked-selection"
MANIFEST = "8043f2a30086d86f76b27469add4fd683338c94be279dc25210f0c40d13bf0ea"
CAMPAIGNS = {
    "r": ("b16ec65a", "ad54082c", "e51cf24c"),
    "cmp": ("b16ec65a", "e51cf24c", "cb44002f"),
}
WIDTH, N = 160, 12880
CASES = tuple(product(("fp32", "mixed", "fp64"), ("pairs", "ties", "increasing")))
QUERIES = tuple(
    product(((None, True), ("pearson", False)), (1, 50, 63, 64, 65, N // 2, N - 1, N))
)
CLOCKS = ("public_ns", "native_ns")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return sha256(data).hexdigest()


def read(root=ARCHIVE):
    raw = (root / "manifest.json").read_bytes()
    require(digest(raw) == MANIFEST, "manifest digest")
    data = json.loads(raw)
    for name, expected in data["packed_sha256"].items():
        raw = (root / name).read_bytes()
        require(digest(raw) == expected, f"{name} digest")
        data[name] = list(map(json.loads, raw.splitlines()))
    return data


def verify_builds(data, directory):
    """Optional byte checks on the original build archives and installations."""
    for build in data["builds"].values():
        path = directory / "clean" / ("wheel-" + build["source"][:10])
        for file, key in (
            ("receipt", "receipt_sha256"),
            ("compilation.log", "compilation_sha256"),
            (data["wheel_path"], "wheel"),
        ):
            require(digest((path / file).read_bytes()) == build[key], file)
        for file, expected in build["source_sha256"].items():
            require(digest((path / "project" / file).read_bytes()) == expected, file)
        for stage in ("build", "unit", "test"):
            if stage in build:
                verify_log(directory, build[stage])
        installed = path / "env/lib/python3.15/site-packages"
        with ZipFile(path / data["wheel_path"]) as wheel:
            scripts = [
                n
                for n in wheel.namelist()
                if n.startswith("gafime/") and n.endswith(".py")
            ]
            require(len(scripts) == 26, "wheel sources")
            for name in scripts:
                require(
                    wheel.read(name)
                    == (installed / name).read_bytes()
                    == (path / "project/python" / name).read_bytes(),
                    name,
                )
            native = "gafime/gafime_py.cpython-315-x86_64-linux-gnu.so"
            payload = wheel.read(native)
            require(
                digest(payload) == build["extension"]
                and (installed / native).read_bytes() == payload,
                "installed extension",
            )


def verify_log(directory, record):
    log = directory / (record["phase"] + ".log")
    require(digest(log.read_bytes()) == record["log_sha256"], "wrapper log")


def check_ordered_cases(cases):
    """Known prefix orders require no engine or scores from the benchmark."""
    ascending = list(range(N))
    rotated = ascending[WIDTH:] + ascending[:WIDTH]
    for precision, shape in CASES:
        if shape == "pairs":
            continue
        control = cases[f"{precision}/{shape}"]
        if shape == "ties":
            fmt = "<ff" if precision == "fp32" else "<dd"
            scores = struct.pack(fmt, 1, 1) * WIDTH + struct.pack(fmt, 0, 0) * (
                N - WIDTH
            )
            require(digest(scores) == control["scores"], "tied score digest")
        for ((_, descending), k), expected in zip(
            QUERIES, control["indices"], strict=True
        ):
            if shape == "ties":
                order = ascending if descending else rotated
            else:
                order = ascending[::-1] if descending else ascending
            require(
                digest(struct.pack(f"<{k}Q", *order[:k])) == expected, "ordered prefix"
            )


def schedule():
    for campaign, builds in CAMPAIGNS.items():
        for r, order in enumerate(permutations(builds), 1):
            for build in order:
                yield campaign, r, build


def expand(data, arm, reverse, samples):
    """Clock arrays follow execution order. Reference hashes follow forward order."""
    build = data["builds"][arm]
    identity = {k: build[k] for k in ("source", "wheel", "extension")}
    step = -1 if reverse else 1
    for (precision, shape), sample in zip(CASES[::step], samples, strict=True):
        key = f"{precision}/{shape}"
        require(sample["case"] == key, "workload order")
        case = data["cases"][key]
        times = sample["ns"]
        require(
            len(times) == 7 + 10 * len(QUERIES)
            and all(type(t) is int and t > 0 for t in times),
            "clock stream",
        )
        selection = []
        controls = zip(QUERIES[::step], case["indices"][::step], strict=True)
        for j, (((metric, descending), k), indices) in enumerate(controls):
            entry = dict(k=k, metric=metric, descending=descending, indices=indices)
            for clock_index, name in enumerate(CLOCKS[::step]):
                start = 7 + j * 10 + clock_index * 5
                entry[name] = times[start : start + 5]
            selection.append(entry)
        yield dict(
            **identity,
            **data["common"],
            reverse=reverse,
            shape=shape,
            precision=precision,
            width=WIDTH,
            candidates=N,
            inputs=case["inputs"],
            scores=case["scores"],
            compile_ns=times[0],
            first_ns=times[1],
            analyze_ns=times[2:7],
            selection=selection,
        )


def measurements(rows):
    result = defaultdict(dict)
    for row in rows:
        case = f"{row['precision']}/{row['shape']}"
        for name in ("compile_ns", "first_ns"):
            result[name][case] = row[name]
        result["analyze_ns"][case] = median(row["analyze_ns"])
        for q in row["selection"]:
            query = "default-desc" if q["metric"] is None else "pearson-asc"
            for clock in CLOCKS:
                result[clock][f"{case}/{query}/{q['k']}"] = median(q[clock])
    return result


def resources(worker):
    wall, rss, switches, voluntary = [t.split("=")[1] for t in worker["time"].split()]
    start, load1, khz1, end, load2, khz2 = worker["meta"].splitlines()
    stamps = [
        datetime.fromisoformat(t.replace("Z", "+00:00"))
        for t in (worker["start"], start, end, worker["end"])
    ]
    require(stamps == sorted(stamps) and worker["exit"] == 0, "worker interval")
    return dict(
        elapsed_s=float(wall),
        rss_kib=int(rss),
        involuntary=int(switches),
        voluntary=int(voluntary),
        start_khz=int(khz1),
        end_khz=int(khz2),
        start_load=float(load1.split()[0]),
        end_load=float(load2.split()[0]),
    )


def span(items):
    return [min(items), median(items), max(items)]


def compare(left, right, details):
    """Summarize both ratios of medians and same-round ratios, always left/right."""
    clocks = {}
    for clock, cells in left[0].items():
        ratios, paired, rounds, by_cell = [], [], [], {}
        for name in cells:
            a, b = (
                [worker[clock][name] for worker in group] for group in (left, right)
            )
            ratio = median(a) / median(b)
            matched = [u / v for u, v in zip(a, b, strict=True)]
            ratios.append(ratio)
            paired.append(median(matched))
            rounds.extend(matched)
            if details:
                by_cell[name] = dict(left_ns=a, right_ns=b, ratio=ratio, paired=matched)
        clocks[clock] = dict(
            cells=len(cells),
            wins=sum(r > 1 for r in ratios),
            ties=ratios.count(1),
            ratio_of_medians=span(ratios),
            median_of_ratios=span(paired),
            paired_median_wins=sum(r > 1 for r in paired),
            rounds=len(rounds),
            round_wins=sum(r > 1 for r in rounds),
            round_ties=rounds.count(1),
            round_ratios=span(rounds),
        )
        if details:
            clocks[clock]["by_cell"] = by_cell
    return clocks


def replay(data, verify_dir=None, details=False):
    check_ordered_cases(data["cases"])
    if verify_dir is not None:
        verify_builds(data, verify_dir)
    raw, result = {}, {}
    grouped, stats = defaultdict(list), defaultdict(list)
    samples = data["samples.jsonl"]
    require(len(samples) == len(CASES) * len(data["workers.jsonl"]), "sample count")
    previous = ""
    for i, ((campaign, r, arm), w) in enumerate(
        zip(schedule(), data["workers.jsonl"], strict=True)
    ):
        name = f"{campaign}{r}-{arm}"
        phase = f"rank-{'cut' if campaign == 'r' else 'f4'}-r{r}-{arm}"
        require(
            w["name"] == name and w["phase"] == phase and w["start"] >= previous,
            "schedule",
        )
        require(data["builds"][arm]["source"].startswith(arm), "source")
        previous = w["end"]
        block = samples[len(CASES) * i : len(CASES) * (i + 1)]
        require(all(s["name"] == name for s in block), "sample owner")
        rows = list(expand(data, arm, r % 2 == 0, block))
        stream = "".join(json.dumps(row) + "\n" for row in rows)
        for suffix, text in (
            ("jsonl", stream),
            ("meta", w["meta"]),
            ("time", w["time"]),
        ):
            key = f"{name}.{suffix}"
            raw[key] = text.encode()
            require(digest(raw[key]) == w["sha256"][suffix], f"{key} digest")
            if verify_dir is not None:
                original = verify_dir / "clean/core-select-time" / key
                require(raw[key] == original.read_bytes(), key)
        if verify_dir is not None:
            verify_log(verify_dir, w)
        grouped[campaign, arm].append(measurements(rows))
        stats[campaign, arm].append(resources(w))
    for campaign, arms in CAMPAIGNS.items():
        result[campaign] = dict(
            resources={
                arm: {
                    key: span([s[key] for s in stats[campaign, arm]])
                    for key in stats[campaign, arm][0]
                }
                for arm in arms
            },
            comparisons={
                f"{a}/{b}": compare(grouped[campaign, a], grouped[campaign, b], details)
                for a, b in combinations(arms, 2)
            },
        )
    return result, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-dir",
        type=Path,
        help="check original run directory, logs, wheels and installations",
    )
    parser.add_argument(
        "--runner", type=Path, help="verify a copy of time_ranked_selection.py"
    )
    parser.add_argument(
        "--ops-dir", type=Path, help="check the original plans and wrapper scripts"
    )
    view = parser.add_mutually_exclusive_group()
    view.add_argument(
        "--cells",
        action="store_true",
        help="include per-cell process medians and round ratios",
    )
    view.add_argument(
        "--raw", help="emit one verified original by filename instead of the summary"
    )
    args = parser.parse_args()
    data = read()
    if args.ops_dir is not None:
        for script, expected in data["original_scripts_sha256"].items():
            require(digest((args.ops_dir / script).read_bytes()) == expected, script)
    if args.runner is not None:
        require(
            digest(args.runner.read_bytes()) == data["common"]["runner"],
            "runner digest",
        )
    result, raw = replay(data, args.verify_dir, args.cells)
    if args.raw is not None:
        if args.raw not in raw:
            parser.error("unknown raw stream")
        sys.stdout.buffer.write(raw[args.raw])
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
