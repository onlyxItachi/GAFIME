"""Publish planned launch-level summaries from complete cuda_mi_tag_verify.py JSON."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda_mi_tag_verify as v  # noqa: E402

GATE = "6d2d8ae21a03712185fc40f0d5d07fb59d8fa63cb181621c92b53fe2a94b8b95"
PAIRS = "grid/reuse native/grid grid/recount recount/reuse native/reuse".split()


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(1_048_577)
    v.need(len(raw) <= 1_048_576, "oversized report")
    return json.loads(raw.decode("utf8"), object_pairs_hook=v.unique, parse_constant=v.real, parse_float=v.real)


def collect(data, control=None, gate=GATE):
    v.need(data["estimator"] == v.ESTIMATOR and data["check_sha256"] == gate, "wrong estimator or gate")
    v.need([data[k] for k in ("cases", "words", "decisions", "arm_measurements")] == [18, 3308, 493, 2048], "coverage")
    files = data["bench_sha256"]
    v.need(
        set(files) == {f"bench-{k}-{c}.jsonl" for k in range(4) for c in v.TIMED}
        and all(re.fullmatch("[a-f0-9]{64}", h) for h in files.values()),
        "timing digests",
    )
    if control is not None:
        for key in (
            "device",
            "check_sha256",
            "bench_sha256",
            "arm_measurements",
            "words",
            "cases",
            "decisions",
            "max_error",
        ):
            v.need(data[key] == control[key], f"control drift in {key}")
    absolute, ratios = [], []
    v.need(set(data["timings"]) == set(v.TIMED), "case coverage")
    for case in v.TIMED:
        by_mode = data["timings"][case]
        v.need(set(by_mode) == set(v.MODES), case)
        for mode in v.MODES:
            clocks = by_mode[mode]
            v.need(set(clocks) == set(v.METRICS), mode)
            for metric, clock in clocks.items():
                arms = clock["absolute"]
                v.need(set(arms) == set(v.ARMS), metric)
                if control is not None:
                    v.need(arms == control["timings"][case][mode][metric]["absolute"], "absolute control drift")
                for row in arms.values():
                    values = row["launch_medians"]
                    v.need(
                        len(values) == 4
                        and all(
                            type(t) in (float, int) and math.isfinite(t) and 0 <= row["minimum"] <= t <= row["maximum"]
                            for t in values
                        )
                        and row["median"] == median(values),
                        "absolute launch medians",
                    )
                if metric not in ("host_us", "event_us"):
                    continue
                v.need(set(clock["ratios"]) == set(PAIRS), "contrast coverage")
                for pair in PAIRS:
                    x, y = (arms[a]["launch_medians"] for a in pair.split("/"))
                    v.need(min(x + y) > 0, "zero elapsed time")
                    r = [x[k] / y[k] for k in range(4)]
                    summary = [median(r), min(r), max(r), sum(t > 1 for t in r)]
                    expected = dict(
                        zip(
                            ("launch_ratios", "median", "minimum", "maximum", "launches_above_one"),
                            [r, *summary],
                            strict=True,
                        )
                    )
                    v.need(clock["ratios"][pair] == expected, f"{case}/{mode}/{metric}/{pair} inconsistent")
                    ratios.append([case, mode, metric, pair, *r, *summary])
            for k in range(4):
                for arm in v.ARMS:
                    times = [clocks[m]["absolute"][arm]["launch_medians"][k] for m in v.METRICS]
                    absolute.append([case, *v.CASES[case][0], mode, k, arm, 8, *times])
    return absolute, ratios


def table(data):
    yield "# CUDA mixed MI96 launch comparisons\n"
    yield (
        "Host grid/reuse is primary. Times are microseconds per whole candidate-by-draw bank. "
        "Each absolute entry is the median of four launch medians, each based on eight measured calls. "
        "Each ratio entry gives the median [minimum–maximum] and count above one across four launch ratios. "
        "Divide matched arm medians within each launch before summarizing. Above one favors the denominator. "
        "Counts use unrounded values. All launches are retained.\n"
    )
    yield (
        "Resident host time includes submission and event synchronization. Transfer host time adds input upload "
        "and result download. Events exclude both copies. Preparation and score intervals are in "
        "[absolute.csv](absolute.csv), alongside host and total event medians per launch. The two untagged "
        "arms record preparation markers without launching preparation. Separate stage medians need not sum "
        "to the total. [ratios.csv](ratios.csv) preserves every launch ratio.\n"
    )
    yield (
        "Exploratory desktop measurements can share clock state, thermal conditions and graphics activity. "
        "The ranges describe observed launches. They do not establish isolation or statistical significance. "
        "Input construction, decisions and the public workflow are outside this timing boundary.\n"
    )
    for metric, title in (("host_us", "Host time"), ("event_us", "CUDA event time")):
        yield "## " + title + "\n"
        yield "| Case | Mode | " + " | ".join([*v.ARMS, *PAIRS]) + " |"
        yield "| --- | --- |" + " ---: |" * (len(v.ARMS) + len(PAIRS))
        for case in v.TIMED:
            for mode in v.MODES:
                d = data["timings"][case][mode][metric]
                values = [f"{d['absolute'][arm]['median']:.2f}" for arm in v.ARMS]
                for pair in PAIRS:
                    r = d["ratios"][pair]
                    values.append(
                        f"{r['median']:.4f} [{r['minimum']:.4f}–{r['maximum']:.4f}] {r['launches_above_one']}/4"
                    )
                yield "| " + " | ".join([case, mode, *values]) + " |"
        yield ""


def write(data, directory, control=None, gate=GATE):
    absolute, ratios = collect(data, control, gate)
    directory.mkdir()
    for name, head, rows in (
        (
            "absolute",
            ["case", "rows", "columns", "arity", "candidates", "draws", "mode", "launch", "arm", "calls", *v.METRICS],
            absolute,
        ),
        (
            "ratios",
            ["case", "mode", "clock", "contrast", "L0", "L1", "L2", "L3", "median", "minimum", "maximum", "above_one"],
            ratios,
        ),
    ):
        with (directory / f"{name}.csv").open("x", encoding="utf8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows([head, *rows])
    (directory / "TIMINGS.md").write_text("\n".join(table(data)), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("directory", type=Path, help="fresh output directory")
    parser.add_argument("--control", type=Path, help="optional original verifier output for matching absolute fields")
    parser.add_argument("--check-sha256", default=GATE)
    args = parser.parse_args()
    try:
        write(read(args.verified), args.directory, read(args.control) if args.control else None, args.check_sha256)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
