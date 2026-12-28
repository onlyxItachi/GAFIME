"""Offline checks of the frozen Linux host RSS receipts. No GPU or wheel needed."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

import pytest


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-host-retention"
REPLAY = runpy.run_path(str(ROOT / "replay.py"))


def test_worker_stream_and_paired_reports():
    raw, _ = REPLAY["read"]()
    assert len(raw) == 187355
    assert (
        sha256(raw).hexdigest()
        == "1af3dc8e1a7b1ef10a21ee23ffed67794bf86ebb80afb9d90098c3942899a9c0"
    )
    workers = [json.loads(line) for line in raw.splitlines()]
    assert len(workers) == 96
    for a, b in zip(workers[::2], workers[1::2], strict=True):
        assert a["work"] == b["work"]
        assert a["work"]["original"] != a["work"]["changed"]
        assert a["block"] == b["block"]
        assert a["stop"] < b["start"]
        assert a["wheel"] != b["wheel"] and a["extension"] != b["extension"]
    # getrusage and smaps_rollup are independent observations.
    low = [r for r in workers if r["peak_kib"] < max(r["rss_kib"].values())]
    assert len(low) == 8
    assert {(r["work"]["backend"], r["work"]["case"]) for r in low} == {
        ("rocm", "join")
    }


def test_paired_differences_include_adverse_controls():
    _, values = REPLAY["read"]()
    readme = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    for cell in REPLAY["CELLS"]:
        pairs = [REPLAY["savings"](values, cell, b) for b in range(1, 5)]
        medians = [median(column) for column in zip(*pairs, strict=True)]
        row = " | ".join((*cell, *(f"{v:g}" for v in medians)))
        assert f"| {row} |" in readme
    # First CUDA mixed adaptive pair has a 108 KiB baseline difference.
    assert REPLAY["savings"](values, ("cuda", "mixed", "adaptive"), 1) == (
        32680,
        32676,
        32676,
        -96,
    )
    assert REPLAY["savings"](values, ("cuda", "mixed", "join"), 3) == (
        -72,
        -88,
        -172,
        -172,
    )


def test_rejects_unmatched_or_edited_worker_records():
    # Check the decoder independently of the outer file pins.
    meta = json.loads((ROOT / "identities.json").read_bytes())
    pairs, workers = (
        list(csv.DictReader((ROOT / name).read_text(encoding="ascii").splitlines()))
        for name in ("pairs.csv", "workers.csv")
    )
    restore = REPLAY["restore"]
    with pytest.raises(ValueError, match="record count"):
        restore(meta, pairs, workers[:-1])
    with pytest.raises(ValueError, match="worker order"):
        restore(meta, pairs, workers[:2][::-1] + workers[2:])
    with pytest.raises(ValueError, match="worker window"):
        restore(
            meta,
            pairs,
            [workers[0], dict(workers[1], start=workers[0]["stop"]), *workers[2:]],
        )
    with pytest.raises(ValueError, match="worker digest"):
        restore(meta, pairs, [*workers[:-1], dict(workers[-1], rss_closed="1234")])
    meta["cases"]["cuda/mixed/adaptive"]["changed"] = "f" * 64
    with pytest.raises(ValueError, match="worker digest"):
        restore(meta, pairs, workers)
