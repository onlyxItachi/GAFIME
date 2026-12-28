"""Check the historical target-order measurements without Core or hardware."""

from hashlib import sha256
import json
from pathlib import Path
import random
import runpy
from statistics import median

import pytest

DATA = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-draw-swaps"
REPLAY = runpy.run_path(str(DATA / "replay.py"))
load, recover = REPLAY["load"], REPLAY["recover"]


def test_original_launch_plan():
    meta, *_ = load()
    rng = random.Random(meta["order_seed"])
    groups = "picked partial top miss off control tied replace big".split()
    plan = []
    commands = iter(REPLAY["schedule"](meta))
    for i, arms in enumerate(("LS", "SL", "SL", "LS"), 1):
        rng.shuffle(groups)
        for group in groups:
            for arm in arms:
                worker, flags = next(commands)
                assert worker == f"{group}-{i}{arm}"
                assert flags.startswith("--reverse ") == (i % 2 == 0)
                assert flags.endswith("--resident") == (group == "replace")
                source = meta["arms"][arm]["source"]
                args = flags.removeprefix("--reverse ")
                # The launch generator always printed a space before optional flags.
                plan.append(
                    f"swaps-{worker} cpu 0.057 2.83 157 bash ops/draw-swaps.sh "
                    f"{group} {i} {arm} {source} {args}"
                    + ("" if group == "replace" else " ")
                    + "\n"
                )
    assert next(commands, None) is None
    digest = sha256("".join(plan).encode()).hexdigest()
    assert digest == meta["local_script_sha256"]["swaps.plan"]


def test_exact_records_and_paired_results():
    meta, cells, workers, samples = load()
    files, clocks, reports = recover(meta, cells, workers, samples)
    assert len(files) == len(clocks) == 72
    assert sum(len(s.splitlines()) for s in files.values()) == 240
    assert sum(c["oracle"]["checked"] for c in cells if c["oracle"]) == 552
    assert sum(c["case"][4] for c in cells) == 532
    reference = {tuple(c["case"]): c for c in cells}
    readme = (DATA / "README.md").read_text(encoding="utf-8").splitlines()
    for report in reports:
        group = report["group"]
        assert REPLAY["table_row"](report) in readme
        assert ("peak_kib" in report) == (group in ("big", "picked", "partial", "top"))
        assert ("resident_ns" in report) == (group == "replace")
        expected = reference[tuple(report["case"])]
        pairs = []
        for i in range(1, 5):
            pair = []
            for arm in "LS":
                records = map(json.loads, files[f"{group}-{i}{arm}"].splitlines())
                r = next(r for r in records if r["case"] == report["case"])
                assert all(r[k] == v for k, v in expected.items() if k != "group")
                assert r["source"] == meta["arms"][arm]["source"]
                pair.append(sorted(r["ns"])[1])
            pairs.append(pair)
        warm = report["warm_ns"]
        assert [warm["L"], warm["S"]] == [median(col) for col in zip(*pairs)]
        assert warm["paired"] == [x / y for x, y in pairs]
        assert warm["wins"] == sum(x > y for x, y in pairs)
        for skip, ratio in enumerate(warm["omit_round"]):
            left, right = zip(*(p for j, p in enumerate(pairs) if j != skip))
            assert ratio == median(left) / median(right)
    active = [r["warm_ns"] for r in reports if r["case"][4] == 25]
    assert len(active) == 10 and all(w["ratio"] > 1 for w in active)
    assert sum(w["wins"] for w in active) == 37
    assert sum(r["warm_ns"]["ratio"] < 1 for r in reports) == 7


def test_corruption_after_loading():
    meta, cells, workers, samples = load()
    with pytest.raises(ValueError, match="schedule"):
        recover(meta, cells, workers[::-1], samples)
    with pytest.raises(ValueError, match="SHA-256"):
        recover(meta, cells, workers, [dict(samples[0], ns1="1"), *samples[1:]])
    tied = next(c for c in cells if c["group"] == "tied")
    tied["replaced"][0] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch for tied-"):
        recover(meta, cells, workers, samples)
    tied["oracle"]["counts"][0][0] = 34
    with pytest.raises(ValueError, match="maxT counts"):
        recover(meta, cells, workers, samples)
