"""Verify the installed recipe input study and replay its eight measurement streams."""

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys

# Resolve the recorded helper next to this script, including under python -I.
spec = importlib.util.spec_from_file_location(
    "summarize_core_statistics",
    Path(__file__).resolve().with_name("summarize_core_statistics.py"),
)
if spec is None or spec.loader is None:
    raise ImportError("the Core ordering reader is unavailable")
order = importlib.util.module_from_spec(spec)
spec.loader.exec_module(order)

EVIDENCE = order.EVIDENCE.with_name("v1.1-core-capture")
RECEIPT_SHA256 = "fb06f0981a0ee36444b1822216b454c20eceb0b1afe0ef8beff2320b9f24ddf8"
BASE, CAPTURE = "0d59e790", "abcbaa18"
RUNS = [
    f"capture-r{i}-{rev}"
    for i in range(1, 5)
    for rev in ((BASE, CAPTURE) if i in (1, 4) else (CAPTURE, BASE))
]


def verified_text(path, digest):
    # Restore LF when a checkout requested native line endings.
    text = path.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"checksum mismatch for {path.name}")
    return text


def load(directory=EVIDENCE):
    manifest = json.loads(verified_text(directory / "receipts.json", RECEIPT_SHA256))
    previous = json.loads(
        verified_text(order.EVIDENCE / "receipts.json", manifest["order_sha256"])
    )
    # Only the runner environment and ordered case/output dictionary are shared.
    manifest.update(common=previous["common"], cases=previous["cases"])
    for key in ("wheel", "extension"):
        if manifest["builds"][BASE][key] == manifest["builds"][CAPTURE][key]:
            raise ValueError(f"expected distinct {key} hashes")

    plan = verified_text(directory / "capture4.plan", manifest["plan_sha256"])
    if [line.split()[0] for line in plan.splitlines()] != RUNS:
        raise ValueError("unexpected measurement plan")
    budget = verified_text(directory / "budget.jsonl", manifest["budget_sha256"])
    events = [e for e in map(json.loads, budget.splitlines()) if e["event"] != "sample"]
    for run, start, finish in zip(
        manifest["runs"], events[::2], events[1::2], strict=True
    ):
        name = run["run"]
        if (
            start["name"] != name
            or finish["name"] != name
            or (start["event"], finish["event"]) != ("start", "finish")
        ):
            raise ValueError(f"{name}: incomplete guard log")
        run.update(guard_start=start["ts"], guard_finish=finish["ts"], rc=finish["rc"])
        if finish["reason"] or run["meta"][-1] != f"{run['sha256']}  {name}.jsonl":
            raise ValueError(f"{name}: check guard or sidecar")
    return order.read_samples(directory, manifest, RUNS)


def cells(records):
    """Compare process medians by case. Keep pairwise wins as a separate count."""
    groups = [
        [records[f"capture-r{i}-{rev}"] for i in range(1, 5)] for rev in (BASE, CAPTURE)
    ]
    for i, row in enumerate(groups[0][0]):
        family, n = row["case"][:2]
        for phase in ("compile_ns", "replace_ns", "first_ns", "ns", "after_replace_ns"):
            if phase not in row:
                continue
            left, right = (order.process_times(group, i, phase) for group in groups)
            a, b = median(left), median(right)
            wins = sum(x > y for x, y in zip(left, right, strict=True))
            yield family, n, i, phase, a, b, a / b, wins


def summarize(manifest, records):
    print("Verified 8 JSONL hashes. Process medians in seconds and KiB")
    print("source wall_s peak_KiB user_s system_s")
    for rev in (BASE, CAPTURE):
        times = [r["time"].split() for r in manifest["runs"] if r["run"].endswith(rev)]
        print(rev, *(f"{median(float(t[j]) for t in times):.3f}" for j in (0, 1, 4, 5)))

    grouped = {}
    for family, n, _, phase, *values in cells(records):
        for size in ("all", str(n)):
            grouped.setdefault((family, phase, size), []).append(values)
    print("family phase rows cases base_us capture_us ratio slower paired_wins")
    for key, group in grouped.items():
        a, b, ratios, wins = zip(*group, strict=True)
        print(
            *key,
            len(group),
            f"{median(a) / 1000:.3f} {median(b) / 1000:.3f} {median(ratios):.4f}",
            sum(x < 1 for x in ratios),
            sum(wins),
        )


def raw(manifest, records, filename):
    name, suffix = filename.rsplit(".", 1)
    if suffix == "jsonl":
        return order.jsonl(records[name])
    run = manifest["runs"][RUNS.index(name)]
    lines = run["meta"] if suffix == "meta" else [run["time"]]
    return ("\n".join(lines) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--cells", action="store_true", help="emit per-case comparisons as CSV"
    )
    options.add_argument(
        "--raw",
        choices=[f"{name}.{ext}" for name in RUNS for ext in ("jsonl", "time", "meta")],
        metavar="FILE",
        help="emit a JSONL stream or its time or path-redacted meta sidecar",
    )
    args = parser.parse_args()
    manifest, records = load()
    if args.raw:
        sys.stdout.buffer.write(raw(manifest, records, args.raw))
    elif args.cells:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            "family rows case phase base_ns capture_ns ratio paired_wins".split()
        )
        writer.writerows(cells(records))
    else:
        summarize(manifest, records)


if __name__ == "__main__":
    main()
