"""Verify and summarize the installed Core ordering study without loading GAFIME."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

EVIDENCE = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-core-order"
BUILDS = dict(A="d8c107bf", B="d3056a2b", C="4fccc08d", D="351f4038", E="3dcda365")
BLOCKS = {"p": ("ABDC", "BCAD", "CDBA", "DACB"), "s": ("AE", "EA", "EA", "AE")}
SERIES = {"p": "ABCD", "s": "AE"}
UNPAIRED = "s1-d8c107bf"
HEADER = "run,case,first_ns,ns1,ns2,ns3,ns4,ns5,compile_ns,replace_ns,after_replace_ns"


def schedule():
    for series, blocks in BLOCKS.items():
        if series == "s":
            yield UNPAIRED
        for index, block in enumerate(blocks, 1):
            for arm in block:
                name = f"{series}{index}-{BUILDS[arm]}"
                yield "s1b-d8c107bf" if name == UNPAIRED else name


def jsonl(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def load(directory=EVIDENCE):
    """Reconstruct in the runner's field order. Verify even the unused baseline."""
    manifest = json.loads((directory / "receipts.json").read_text())
    return read_samples(directory, manifest, list(schedule()))


def read_samples(directory, manifest, expected_runs):
    """Replay a complete time_core_statistics.py series against its own checksums."""
    cases = manifest["cases"]
    if len(cases) != 192 or len({json.dumps(c["case"]) for c in cases}) != 192:
        raise ValueError("expected 192 distinct cases")
    if [r["run"] for r in manifest["runs"]] != expected_runs:
        raise ValueError("unexpected run order")

    records = {}
    previous_finish = ""
    with (directory / "samples.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != HEADER.split(","):
            raise ValueError("unexpected sample columns")
        for run in manifest["runs"]:
            name = run["run"]
            if run["rc"] or not previous_finish <= run["guard_start"] < run["guard_finish"]:
                raise ValueError(f"{name}: check process status and guard times")
            previous_finish = run["guard_finish"]
            revision = name.rsplit("-", 1)[1]
            build = manifest["builds"][revision]
            if not build["source"].startswith(revision):
                raise ValueError(f"{name}: inconsistent revision")
            identity = {k: build[k] for k in ("source", "extension", "wheel")}
            rows = []
            for i, case in enumerate(cases):
                row = next(reader, [])
                if len(row) != 11 or row[:2] != [name, str(i)]:
                    raise ValueError(f"{name}: expected samples for case {i}")
                recipe = case["case"][0] == "recipe"
                times = list(map(int, row[2:] if recipe else row[2:9]))
                if min(times) <= 0 or (not recipe and row[9:] != ["", ""]):
                    raise ValueError(f"{name}: invalid times for case {i}")
                result = dict(
                    **identity,
                    **manifest["common"],
                    case=case["case"],
                    output=case["output"],
                    first_ns=times[0],
                    ns=times[1:6],
                    compile_ns=times[6],
                )
                if recipe:
                    result.update(
                        replace_ns=times[7], after_replace_ns=times[8], replaced=case["replaced"]
                    )
                rows.append(result)
            if sha256(jsonl(rows)).hexdigest() != run["sha256"]:
                raise ValueError(f"{name}: original JSONL hash mismatch")
            records[name] = rows
        if next(reader, None) is not None:
            raise ValueError("trailing samples")
    return manifest, records


def group(case):
    family, n, shape, _, mode = case
    if family == "recipe":
        return n, "+".join(mode)
    return n, shape + ("-resampled" if mode else "")


def process_times(processes, i, phase):
    """Each process contributes one reading, or its median of five warm calls."""
    samples = [run[i][phase] for run in processes]
    return [median(times) for times in samples] if phase == "ns" else samples


def comparisons(records):
    """Keep separate baseline processes for the two campaigns."""
    for series, arms in SERIES.items():
        by_arm = {
            arm: [
                rows
                for key, rows in records.items()
                if key != UNPAIRED and key[0] == series and key.endswith(BUILDS[arm])
            ]
            for arm in arms
        }
        for i, case in enumerate(by_arm["A"][0]):
            for phase in ("ns", "first_ns", "compile_ns", "replace_ns", "after_replace_ns"):
                if phase not in case:
                    continue
                values = {
                    arm: median(process_times(runs, i, phase)) for arm, runs in by_arm.items()
                }
                for arm in arms[1:]:
                    yield series, arm, i, phase, values["A"], values[arm], values["A"] / values[arm]


def summarize(manifest, records):
    print("Verified 25 JSONL hashes. Comparing 24 runs, excluding", UNPAIRED)
    print("series arm wall_s peak_KiB user_s system_s (process medians)")
    for series, arms in SERIES.items():
        for arm in arms:
            times = [
                list(map(float, r["time"].split()))
                for r in manifest["runs"]
                if r["run"] != UNPAIRED and r["run"][0] == series and r["run"].endswith(BUILDS[arm])
            ]
            print(series, arm, *(f"{median(t[j] for t in times):.3f}" for j in (0, 1, 4, 5)))

    phases = {}
    grouped = {}
    for series, arm, i, phase, _, _, ratio in comparisons(records):
        phases.setdefault((series, arm, phase), []).append(ratio)
        if arm in "DE" and phase in ("ns", "first_ns"):
            key = series, arm, *group(manifest["cases"][i]["case"])
            grouped.setdefault(key, {}).setdefault(phase, []).append(ratio)
    print("series arm phase count min median max below_one (A/arm)")
    for key, ratios in sorted(phases.items()):
        print(
            *key,
            len(ratios),
            f"{min(ratios):.3f} {median(ratios):.3f} {max(ratios):.3f}",
            sum(x < 1 for x in ratios),
        )
    print("series arm rows group count warm_min warm_median warm_max first_median (A/arm)")
    for key, groups in sorted(grouped.items()):
        warm = groups["ns"]
        print(
            *key,
            len(warm),
            f"{min(warm):.3f} {median(warm):.3f} {max(warm):.3f}",
            f"{median(groups['first_ns']):.3f}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--jsonl", choices=list(schedule()), help="emit the original bytes for one run"
    )
    options.add_argument("--cells", action="store_true", help="emit per-case comparisons as CSV")
    args = parser.parse_args()
    manifest, records = load()
    if args.jsonl:
        sys.stdout.buffer.write(jsonl(records[args.jsonl]))
    elif args.cells:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["series", "arm", "case", "phase", "base_ns", "arm_ns", "ratio"])
        writer.writerows(comparisons(records))
    else:
        summarize(manifest, records)


if __name__ == "__main__":
    main()
