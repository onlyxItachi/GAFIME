"""Offline checks. No need to execute a binary or the archived study code."""

import csv
from hashlib import sha256
from itertools import product
import json
import lzma
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FAMILIES = ("mixed", "rejected", "identities", "cached", "cap")
PROFILES = ("Fp32", "Mixed", "Fp64")


def digest(data):
    return sha256(data).hexdigest()


def read(name):
    with (HERE / name).open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 30
    return rows


def allocations():
    for x, y, (profile, n, case) in zip(
        read("before.tsv"),
        read("after.tsv"),
        product(PROFILES, (257, 8193), FAMILIES),
        strict=True,
    ):
        width = n * (8 if profile == "Fp64" else 4)
        removed = int(case in {"mixed", "rejected", "cached"})
        assert (x["profile"], x["rows"], x["case"]) == (profile, str(n), case)
        assert int(x["column_bytes"]) == width
        assert x["reallocs"] == "0"
        assert int(x["projections"]) == int(case != "cap")
        assert (
            int(x["columns"])
            == int(x["temporary_frees"])
            == removed + int(case == "cached")
        )
        expected = x.copy()
        for key in ("columns", "temporary_frees", "requests", "requested_bytes"):
            expected[key] = str(
                int(x[key]) - removed * (width if key == "requested_bytes" else 1)
            )
        assert y == expected, (x, y)


def incomplete():
    # Check the preserved trial, including failed starts. Do not compute timings.
    data = (HERE / "incomplete.json.xz").read_bytes()
    assert (
        digest(data)
        == "676fffdc8c64594f5bc3038a0d9093aac89b050f93d3acfb064d6bee799f03bc"
    )
    files = json.loads(lzma.decompress(data))
    sources = ("design.md", "workload.py", "policy.py", "prospect.py", "audit.py")
    seal = {name: digest(files[name].encode()) for name in sources}
    metadata = files["records/study.json"].encode()
    plan = json.loads(metadata)
    assert len(files) == 12 and len(plan["stages"]) == 60
    assert digest(json.dumps(seal, sort_keys=True).encode()) == plan["pin"]
    previous = digest(metadata)
    for i, (stage, attempt, decision) in enumerate(
        (
            (0, 0, "reject"),
            (0, 1, "accept"),
            (1, 0, "preflight"),
            (1, 1, "preflight"),
            (1, 2, "preflight"),
            (1, 3, "reject"),
        )
    ):
        raw = files[f"records/event{i:03}.json"].encode()
        event = json.loads(raw)
        assert event["link"] == previous and event["stage"] == plan["stages"][stage]
        assert (event["index"], event["attempt"], event["verdict"]) == (
            stage,
            attempt,
            decision,
        )
        previous = digest(raw)
    assert (
        previous == "598a43d7c3c34a8d6b34cf93fde553840aed48305855d5f8bd12b99d0ec69d89"
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit("Run python3 -IBS check.py without optimization or arguments")
    allocations()
    assert digest((HERE / "installed.txt").read_bytes()) == (
        "1106abfc1a5bb82e1df54d6f893a632c8b87f170ae58881ba01e595069d3dd95"
    )
    incomplete()
    print(
        "30 allocation pairs, installed reference digest and incomplete trial chain verified"
    )
