"""Offline provenance, allocation and outcome checks on the X/R evidence."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import random
import runpy
from statistics import median
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-draw-quota"
REPLAY = runpy.run_path(str(HERE / "replay.py"))
load, recover = REPLAY["load"], REPLAY["recover"]


def test_launch_subsets():
    meta, *_ = load()
    plan = meta["plan"]
    rng = random.Random(plan["seed"])
    groups = "signals masked three last edge high one wide eager batches typen levels unfav thresh".split()
    original = []
    valid = []
    for i, arms in enumerate(("RX", "XR", "XR", "RX"), 1):
        rng.shuffle(groups)
        assert plan["order"][i - 1].split() == groups
        for group in groups:
            flags = plan["groups"][group]
            cases, _, _ = REPLAY["COL"]["workload"](flags)
            fits = all(
                64 <= rows <= 131079 and draws in (0, 1, 3, 7, 15, 25, 31, 32, 33)
                for *_, rows, draws, _bootstrap in cases
            )
            assert fits == (group not in REPLAY["EXCLUDED"])
            for arm in arms:
                jobs = 1 if group == "one" else 2
                name = f"{group}-{i}{arm}"
                line = (
                    f"quota-{name} cpu 0.067 3.94 156 bash ops/draw-quota.sh {group} "
                    f"{i} {arm} {meta['arms'][arm]['source']} {jobs} {flags}\n"
                )
                original.append(line)
                if fits:
                    valid.append(line)
    assert len(original) == 112 and len(valid) == 88
    assert original[:16] == valid[:16] and original[16].startswith("quota-thresh-1R ")
    for name, lines in (
        ("quota", original),
        ("quota-88", valid),
        ("quota-remain", valid[16:]),
    ):
        assert (
            sha256("".join(lines).encode()).hexdigest()
            == meta["local_script_sha256"][name + ".plan"]
        )


def test_worker_and_stage_identity():
    data = load()
    files, times, logs, budget, reports = recover(*data)
    assert len(files) == len(times) == len(logs) == 88
    assert len(reports) == 19
    assert len(budget.splitlines()) == 176 + len(data[0]["guard_samples"])
    assert all("thresh" not in name for name in files)
    rows = {}
    for name, blob in files.items():
        group, code = name.split("-")
        assert times[name] in logs[name] and f"quota-{name}".encode() in logs[name]
        for item in map(json.loads, blob.splitlines()):
            assert item["cpu"] == [2, 3] and int(item["rayon"]) == (
                1 if group == "one" else 2
            )
            assert item["reverse"] == (int(code[0]) % 2 == 0)
            for key in ("source", "extension", "wheel"):
                assert item[key] == data[0]["arms"][code[-1]][key]
            rows[group, code, tuple(item["case"])] = item
    assert len(rows) == 152
    assert sum(v["oracle"]["checked"] for v in rows.values()) == 4560
    assert (
        sum(v["oracle"].get("bootstrap", {}).get("checked", 0) for v in rows.values())
        == 6912
    )
    doc = (HERE / "README.md").read_text(encoding="utf8").splitlines()
    for r in reports:
        assert REPLAY["table_row"](r) in doc
        assert ("peak_kib" in r) == (r["group"] not in ("signals", "levels", "typen"))
        assert ("resident_ns" in r) == (r["group"] == "signals")
        pairs = []
        for i in range(1, 5):
            a, b = (rows[r["group"], str(i) + arm, r["case"]] for arm in "XR")
            for name in (
                "inputs",
                "output",
                "replaced",
                "oracle",
                "counters",
                "metrics",
                "family",
            ):
                assert a[name] == b[name]
            pairs.append((sorted(a["ns"])[1], sorted(b["ns"])[1]))
        x, y = zip(*pairs)
        w = r["warm_ns"]
        assert w["X"] == median(x) and w["R"] == median(y)
        assert w["ratio"] == median(x) / median(y)
        assert w["paired"] == [u / v for u, v in pairs]
        assert w["paired_median"] == median(w["paired"])
        for key in ("eager_ns", "first_ns", "after_replace_ns", "replace_ns"):
            a, b = (
                median(
                    rows[r["group"], str(i) + arm, r["case"]][key] for i in range(1, 5)
                )
                for arm in "XR"
            )
            assert r[key]["ratio"] == a / b
        assert w["wins"] == sum(u > v for u, v in pairs)
        for i, ratio in enumerate(w["omit_round"]):
            assert ratio == median(x[:i] + x[i + 1 :]) / median(y[:i] + y[i + 1 :])


def test_capacity_and_blind_spots():
    *_, reps = recover(*load())
    policies = {r["group"]: r["policy"] for r in reps}
    assert sum(r["policy"]["X"] != r["policy"]["R"] for r in reps) == 11
    assert policies["high"]["R"] == policies["one"]["R"]
    assert max(r["policy"]["axis_bytes"] for r in reps) == 1_179_711
    for group, x, y in (
        ("last", (25, 0), (18, 6)),
        ("edge", (24, 0), (18, 6)),
        ("masked", (25, 3), (22, 6)),
        ("high", (14, 0), (8, 6)),
        ("one", (14, 0), (8, 6)),
    ):
        p = policies[group]
        for arm, expected in [("X", x), ("R", y)]:
            assert (p[arm]["targets"], p[arm]["prefix"]) == expected
    assert policies["masked"]["X"]["usable"] == [0, 2]
    assert policies["masked"]["R"]["usable"] == [0, 2, 4]
    assert policies["last"]["eligible"] and not policies["edge"]["eligible"]
    for r in reps:
        q = r["policy"]
        assert q["R"]["prefix"] == (6 if q["axis_bytes"] else 0)
        for arm in ("X", "R"):
            n = q[arm]["prefix"]
            charge = (n + q[arm]["targets"]) * q["axis_bytes"] + (
                24 + 80 * n if n else 0
            )
            assert q[arm]["charged"] == charge <= 2**24
        if r["case"][2] == "fixed-mi":
            assert q["X"]["charged"] == q["R"]["charged"] == 0


def test_analysis_scopes_and_process_memory():
    data = load()
    workers, samples = data[-2:]
    *_, reports = recover(*data)
    doc = (HERE / "README.md").read_text(encoding="utf8").splitlines()
    assert sum(len(s["ns"].split()) for s in samples) == 456
    assert sum(len(s["resident_ns"].split()) for s in samples) == 96
    delayed = {
        a["worker"]
        for a, b in zip(workers[::2], workers[1::2], strict=True)
        if (
            datetime.fromisoformat(b["start_utc"])
            - datetime.fromisoformat(a["finish_utc"])
        ).total_seconds()
        > 1
    }
    assert delayed == {"levels-1R", "last-2X", "levels-3X", "one-3X", "one-4R"}
    changed = [r for r in reports if r["policy"]["X"] != r["policy"]["R"]]
    assert len({r["group"] for r in changed}) == 9
    assert all(min(r["warm_ns"]["omit_round"]) > 1 for r in changed)
    for key, wins in (
        ("warm_ns", 44),
        ("first_ns", 44),
        ("after_replace_ns", 44),
        ("eager_ns", 43),
    ):
        assert sum(r[key]["wins"] for r in changed) == wins
    assert sum(r["warm_ns"]["wins"] for r in reports) == 44 + 19
    assert sum(r["resident_ns"]["wins"] for r in reports if "resident_ns" in r) == 9

    def get_values(records, key, prefix, arm):
        return [
            int(v[key])
            for v in records
            if v["worker"].startswith(prefix) and v["worker"].endswith(arm)
        ]

    isolated = [r for r in reports if "maxrss_kib" in r]
    assert len(isolated) == 8
    for r in isolated:
        assert REPLAY["memory_row"](r) in doc
        for arm in "XR":
            for key in ("pre_oracle_kib", "peak_kib", "maxrss_kib"):
                records = workers if key == "maxrss_kib" else samples
                raw = get_values(records, key, r["group"] + "-", arm)
                assert len(raw) == 4 and median(raw) == r[key][arm]
    costs = [r["peak_kib"] for r in changed if "peak_kib" in r]
    assert len(costs) == 7 and sum(c["wins"] for c in costs) == 1
    increases = [c["R"] - c["X"] for c in costs]
    assert (min(increases), max(increases)) == (804, 6728)


def test_restore_rejection_and_coverage(tmp_path):
    data = load()
    files, times, logs, *_ = recover(*data)
    dest = tmp_path / "portable"
    args = SimpleNamespace(restore=dest, original_checkout=None, check_raw=None)
    REPLAY["raw"](args, data[0], files, times, logs)
    args.restore, args.check_raw = None, dest
    REPLAY["raw"](args, data[0], files, times, logs)
    failed = dest / "draw-quota/thresh"
    assert (failed / "1R.tmp").read_bytes() == b""
    assert not (failed / "1R.jsonl").exists()
    assert b"$CHECKOUT/" in (dest / "quota-thresh-1R.log").read_bytes()
    (failed / "1R.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="unexpected worker files"):
        REPLAY["raw"](args, data[0], files, times, logs)


def test_corruption():
    meta, driver, cases, workers, samples = load()
    with pytest.raises(ValueError, match="schedule"):
        recover(meta, driver, cases, workers[::-1], samples)
    with pytest.raises(ValueError, match="SHA-256"):
        recover(
            meta, driver, cases, workers, [dict(samples[0], ns="1 2 3"), *samples[1:]]
        )
    meta["excluded_attempt"]["tmp"] = "unexpected result"
    with pytest.raises(ValueError, match="excluded CLI attempt"):
        REPLAY["check_exclusion"](meta, driver, workers)
    masked = next(c for c in cases if c["case"][1] == "signal-masked")
    masked["signal"]["missing"][1] = 0
    with pytest.raises(ValueError, match="signal decision"):
        REPLAY["policies"](masked, 2)
    fixed = next(c for c in cases if c["case"][2] == "fixed-mi")
    fixed["oracle"]["counts"][0][0] -= 1
    with pytest.raises(ValueError, match="zero MI"):
        REPLAY["policies"](fixed, 2)
