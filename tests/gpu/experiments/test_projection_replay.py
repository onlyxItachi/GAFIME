"""Recover the projection workers, verify matched pairs and report paired medians.

Run directly for the offline study, or with pytest for host mutation controls.
The historical Linux runner needs NumPy and Python 3.11+ but imports GAFIME
only in its live measurement functions.
"""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
import sys
import unittest

HERE = Path(__file__).resolve()
ARCHIVE = HERE.parents[3] / "docs/evidence/v1.1-projection-fit"
CLOCK = HERE.with_name("time_nonlinear_projection.py")
RUNNER = "ee6be01fda856ee8c607477f4cb2bdd91367d499dac7e09759e5c4cf9e68de88"
CONTROL = "d077d26b74717c8f1a73896b766e44f102b84bea"
# Separate source and file pins per stage. Never pool controls between stages.
STAGES = {
    "v1": (
        "a640d0f22b85708f3fdcde8fe4cda1186bd7b546",
        "4904f8c55d4db174c86ef2ab5713f80b5fccba43565ad96333b45e38946b708e",
    ),
}
SHAPES = (
    "mixed-131079-47-no",
    "mixed-131079-47-yes",
    "mixed-131079-48-no",
    "mixed-131079-4-no",
    "mixed-257-47-no",
    "fp32-131079-47-no",
    "fp64-131079-47-no",
)
CELLS = tuple(f"{backend}-{shape}" for backend in ("cuda", "rocm") for shape in SHAPES)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def read(stage):
    raw = (ARCHIVE / f"{stage}.json").read_bytes()
    require(digest(raw) == STAGES[stage][1], "archive digest")
    return json.loads(raw)


def build(lines):
    source, tree, wheel, *_, native = lines
    return dict(
        source=source,
        tree=tree,
        wheel=wheel.split()[0],
        native=native,
        receipt=digest(("\n".join(lines) + "\n").encode()),
    )


def expand(data, builds, pair, worker):
    """Restore the runner's exact sorted-key JSON, including the trailing LF."""
    cell = data["cells"][pair["cell"]]
    trials = []
    phases = ("first", "warmup", "sample", "sample", "sample")
    for j, (phase, ns) in enumerate(zip(phases, worker["ns"], strict=True)):
        wall, cpu, report_wall, report_cpu = ns
        trials.append(
            dict(
                index=j,
                phase=phase,
                compile=dict(wall_ns=wall, cpu_ns=cpu),
                analyze=dict(wall_ns=report_wall, cpu_ns=report_cpu),
            )
        )
    item = dict(
        **data["common"],
        **cell,
        **builds[worker["arm"]],
        **{k: v for k, v in worker.items() if k not in ("ns", "sha256")},
        payload=data["payloads"][cell["backend"]]["sha256"],
        block=pair["block"],
        planned_order=pair["planned_order"],
        trials=trials,
    )
    raw = (json.dumps(item, sort_keys=True) + "\n").encode()
    require(digest(raw) == worker["sha256"], "worker digest")
    return item, raw


def verify_fixtures(cells, fixture):
    """Regenerate each distinct storage fixture once, one column at a time for output."""
    proofs = {}
    for cell in cells:
        key = (cell["rows"], cell["precision"] == "fp64", cell["keep"])
        if key not in proofs:
            x, y, accepted, _ = fixture(cell["rows"], cell["precision"], cell["keep"])
            projected = sha256()
            for col in accepted:
                projected.update(x[:, col] * x[:, col])
            proofs[key] = digest(x), digest(y), projected.hexdigest()
            del x, y
        require(
            proofs[key] == (cell["x"], cell["y"], cell["projected"]), "fixture bytes"
        )


def replay(data, stage, fixtures=False):
    require(digest(CLOCK.read_bytes()) == data["common"]["runner"] == RUNNER, "runner")
    clock = runpy.run_path(str(CLOCK))
    builds = {arm: build(lines) for arm, lines in data["receipts"].items()}
    require(set(data["cells"]) == set(CELLS), "wrong cells")
    require(data["common"]["samples"] == 3, "sample count")
    for payload in data["payloads"].values():
        require(
            payload["source"] == CONTROL
            and payload["tree"] == builds["control"]["tree"],
            "payload source",
        )
    end = 0
    raw_files = {}
    groups = defaultdict(list)
    for pair in data["pairs"]:
        key = pair["cell"]
        block = pair["block"]
        cell = data["cells"][key]
        suffix = "yes" if cell["centered"] else "no"
        shape = f"{cell['precision']}-{cell['rows']}-{cell['keep']}-{suffix}"
        backend = cell["backend"]
        require(key == f"{backend}-{shape}", "cell identity")
        require(block == len(groups[key]) + 1, "block sequence")
        guard = pair["guard"]
        start = int(datetime.fromisoformat(guard["start"]).timestamp())
        finish = int(datetime.fromisoformat(guard["finish"]).timestamp())
        require(guard["exit"] == 0 and len(pair["workers"]) == 2, "incomplete pair")
        arms = {}
        for position, worker in enumerate(pair["workers"], 1):
            item, raw = expand(data, builds, pair, worker)
            require(item["position"] == position, "worker order")
            require(end < item["start_unix_ns"] < item["end_unix_ns"], "worker overlap")
            end = item["end_unix_ns"]
            # The guard logs UTC seconds, the worker logs integer epoch ns.
            require(
                start <= item["start_unix_ns"] // 10**9 <= end // 10**9 <= finish,
                "outside guard interval",
            )
            arm = item["arm"]
            arms[arm] = item
            raw_files[f"{backend}-{block}-{shape}/{arm}.json"] = raw
        clock["verify_pair"](
            arms["control"],
            arms["change"],
            CONTROL,
            STAGES[stage][0],
            data["payloads"][backend]["sha256"],
        )
        groups[key].append(arms)
    require(all(len(groups[key]) == 4 for key in CELLS), "missing block")
    require(
        digest(b"".join(raw_files.values())) == data["workers_sha256"], "stream order"
    )
    if fixtures:
        verify_fixtures(data["cells"].values(), clock["fixture"])
    return groups, raw_files


def metrics(item):
    result = {"peak_" + k + "_kib": v for k, v in item["peak_kib"].items()}
    for label, trials in (("first", item["trials"][:1]), ("warm", item["trials"][2:])):
        for clock in ("wall_ns", "cpu_ns"):
            compile_times = [t["compile"][clock] for t in trials]
            report_times = [t["analyze"][clock] for t in trials]
            result[f"{label}_compile_{clock}"] = median(compile_times)
            result[f"{label}_analyze_{clock}"] = median(report_times)
            result[f"{label}_both_{clock}"] = median(
                x + y for x, y in zip(compile_times, report_times, strict=True)
            )
    return result


def summarize(pairs):
    control = [metrics(pair["control"]) for pair in pairs]
    change = [metrics(pair["change"]) for pair in pairs]
    out = {}
    for key in control[0]:
        a, b = ([r[key] for r in group] for group in (control, change))
        ratios = [left / right for left, right in zip(a, b, strict=True)]
        out[key] = dict(
            control=a,
            change=b,
            paired=ratios,
            median_paired=median(ratios),
            ratio_of_medians=median(a) / median(b),
            wins=sum(r > 1 for r in ratios),
        )
    return out


def summaries(data, groups, exclude_pilots=False):
    excluded = {
        (pair["cell"], pair["block"])
        for pair in data["pairs"]
        if exclude_pilots and pair["plan"] == "proj-trial.plan"
    }
    return {
        key: summarize(
            [p for p in groups[key] if (key, p["control"]["block"]) not in excluded]
        )
        for key in CELLS
    }


def table(rows):
    print(
        "cell  metric  control  change  med(control/change)  med(control)/med(change)  wins"
    )
    for key, row in rows.items():
        for metric, values in row.items():
            if metric.endswith("wall_ns") or metric == "peak_total_kib":
                unit = 1e6 if metric.endswith("ns") else 1024
                print(
                    key,
                    metric.replace("wall_ns", "ms").replace("kib", "MiB"),
                    f"{median(values['control']) / unit:.3f}",
                    f"{median(values['change']) / unit:.3f}",
                    f"{values['median_paired']:.4f}",
                    f"{values['ratio_of_medians']:.4f}",
                    f"{values['wins']}/{len(values['paired'])}",
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="v1")
    parser.add_argument("--against", type=Path, help="original stage directory")
    parser.add_argument(
        "--fixtures", action="store_true", help="regenerate input and projected hashes"
    )
    parser.add_argument("--exclude-pilots", action="store_true")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--raw", help="relative original worker name")
    output.add_argument(
        "--json", action="store_true", help="include CPU and RSS vectors"
    )
    args = parser.parse_args()
    data = read(args.stage)
    groups, raw = replay(data, args.stage, args.fixtures)
    if args.against:
        actual = {
            f.relative_to(args.against).as_posix()
            for f in args.against.glob("*/*.json")
        }
        require(actual == raw.keys(), "worker inventory")
        for name, content in raw.items():
            require((args.against / name).read_bytes() == content, name)
    if args.raw:
        if args.raw not in raw:
            parser.error("unknown worker name")
        sys.stdout.buffer.write(raw[args.raw])
        return
    rows = summaries(data, groups, args.exclude_pilots)
    if args.json:
        print(json.dumps(rows, allow_nan=False))
    else:
        table(rows)


class ProjectionReplay(unittest.TestCase):
    def test_host_recovery(self):
        for stage in STAGES:
            groups, raw = replay(read(stage), stage)
            self.assertEqual(len(raw), 112)
            self.assertEqual(set(groups), set(CELLS))

    def test_integrity(self):
        for field in ("x", "report", "projected", "fitted"):
            data = read("v1")
            # Both reconstructed arms share this proof. Matching each other
            # cannot excuse drift from the original per-worker bytes.
            data["cells"][CELLS[0]][field] = "0" * 64
            with self.assertRaisesRegex(ValueError, "worker digest"):
                replay(data, "v1")
        for name in (
            "failed guard",
            "order",
            "overlap",
            "missing",
            "time",
            "rss",
            "wheel",
        ):
            data = read("v1")
            first, second = data["pairs"][:2]
            if name == "failed guard":
                first["guard"]["exit"] = 1
            elif name == "order":
                first["workers"].reverse()
            elif name == "overlap":
                data["pairs"][:2] = [second, first]
            elif name == "time":
                first["workers"][0]["ns"][2][0] += 1
            elif name == "rss":
                first["workers"][1]["peak_kib"]["total"] += 1
            elif name == "wheel":
                data["receipts"]["change"][2] = data["receipts"]["control"][2]
            else:
                data["pairs"].pop()
            with self.subTest(name=name), self.assertRaises(ValueError):
                replay(data, "v1")

    def test_paired_statistics(self):
        data = read("v1")
        groups, _ = replay(data, "v1")
        sensitivity = summaries(data, groups, exclude_pilots=True)
        for key, result in sensitivity.items():
            actual = result["warm_compile_wall_ns"]["control"]
            expected = summarize(groups[key])["warm_compile_wall_ns"]["control"]
            start = int(key.endswith("-mixed-131079-47-no"))
            self.assertEqual(actual, expected[start:])
        # The two summaries point in different directions for this cell.
        row = summarize(groups["rocm-mixed-131079-47-no"])["warm_compile_wall_ns"]
        self.assertGreater(row["median_paired"], 1)
        self.assertLess(row["ratio_of_medians"], 1)
        self.assertEqual(row["wins"], 3)


if __name__ == "__main__":
    main()
