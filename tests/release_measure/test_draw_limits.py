"""Offline regression controls for the Core draw slot measurements."""

from hashlib import sha256
import json
from pathlib import Path
import random
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/evidence/v1.1-draw-limits"
REPLAY = runpy.run_path(str(DATA / "replay.py"))
load, recover = REPLAY["load"], REPLAY["recover"]


def test_launch_order_flags_and_recorded_plan():
    meta, *_ = load()
    rng = random.Random(meta["order_seed"])
    groups = list(REPLAY["GROUPS"])
    commands = iter(REPLAY["schedule"]())
    plan = []
    for i, arms in enumerate(("DL", "LD", "LD", "DL"), 1):
        rng.shuffle(groups)
        for group in groups:
            for arm in arms:
                name, flags = next(commands)
                assert name == f"{group}-{i}{arm}"
                assert flags.startswith("--reverse ") == (i % 2 == 0)
                source = meta["arms"][arm]["source"]
                plan.append(
                    f"limits-{name} cpu 0.057 2.83 157 bash ops/draw-limits.sh "
                    f"{group} {i} {arm} {source} {flags.removeprefix('--reverse ')}\n"
                )
    assert next(commands, None) is None
    assert sha256("".join(plan).encode()).hexdigest() == meta["sha256"]["plan"]


def test_recover_all_original_bytes_and_recompute_every_summary():
    meta, cases, workers, samples = load()
    files, times, results = recover(meta, cases, workers, samples)
    assert len(files) == len(times) == 64
    assert len(cases) == len(results) == 11
    assert sum(len(b.splitlines()) for b in files.values()) == len(samples) == 88
    assert [json.loads(line)["case"][1] for line in files["small-2L"].splitlines()] == [
        "signal-masked",
        "signal-fixed",
        "signal-screen",
    ]
    assert 8 * sum(cell["case"][4] for cell in cases) == 1920
    assert (
        8 * sum(cell["oracle"]["checked"] for cell in cases if cell["oracle"]) == 2016
    )
    for cell, report in zip(cases, results, strict=True):
        assert report["order_payload_bound_bytes"] <= 16 * 1024**2
        assert ("peak_kib" in report) == (cell["group"] not in ("small", "none"))
        rows = [
            [
                next(
                    rec
                    for rec in map(
                        json.loads, files[f"{cell['group']}-{i}{arm}"].splitlines()
                    )
                    if rec["case"] == cell["case"]
                )
                for arm in "DL"
            ]
            for i in range(1, 5)
        ]
        for row in rows:
            for entry in row:
                assert all(entry[k] == cell[k] for k in cell if k != "group")
        pairs = [[sorted(entry["ns"])[1] for entry in row] for row in rows]
        warm = report["warm_median_ns"]
        medians = [sum(sorted(v)[1:3]) / 2 for v in zip(*pairs)]
        assert [warm["D"], warm["L"]] == medians
        assert warm["wins"] == sum(left > right for left, right in pairs)
        assert warm["ratio"] == medians[0] / medians[1]
        assert warm["paired"] == [left / right for left, right in pairs]
    by_group = {(r["group"], r["case"][1]): r["warm_median_ns"] for r in results}
    assert by_group["above", "signal-fixed"]["wins"] == 4
    assert by_group["below", "signal-fixed"]["wins"] == 1
    assert by_group["none", "signal-screen"]["ratio"] < 1


def test_historical_boundary_identity_and_policy_change():
    meta, cases, *_ = load()
    earlier = DATA.parent / "v1.1-draw-four"
    original = runpy.run_path(str(earlier / "replay.py"))
    old, cells, *_ = original["load"]()
    assert old["arms"]["D"] == meta["arms"]["D"]
    for before, after in (("lo", "below"), ("hi", "above")):
        left = next(c for c in cells if c["group"] == before)
        right = next(c for c in cases if c["group"] == after)
        assert dict(left, group=after) == right
    assert cases[0]["eligible"] is True
    assert cases[1]["eligible"] is False
    assert REPLAY["capacity"](74_566, 25, 9) == ("leased", 24)


@pytest.mark.parametrize(
    "rows,draws,width,mode,slots",
    [
        (1025, 0, 9, "off", 0),
        (1025, 25, 0, "off", 0),
        (1, 25, 9, "off", 0),
        (74_565, 25, 9, "whole", 25),
        (74_566, 25, 9, "leased", 24),
        (131_079, 25, 9, "leased", 14),
        (65_536, 32, 8, "whole", 32),
        (65_537, 32, 8, "leased", 31),
        (65_537, 33, 8, "leased", 31),
        (1 << 21, 25, 8, "leased", 1),
        ((1 << 21) + 1, 25, 8, "local", 0),
    ],
)
def test_slots_at_capacity_edges(rows, draws, width, mode, slots):
    assert REPLAY["capacity"](rows, draws, width) == (mode, slots)


def test_regenerate_input_digests_and_masks():
    np = pytest.importorskip("numpy")
    meta, cases, *_ = load()
    for cell in cases:
        n = cell["case"][3]
        rng = np.random.Generator(np.random.PCG64(meta["fixture_seed"]))
        x = rng.standard_normal((n, 6)).astype(np.float32)
        y = x[:, 2] / np.float32(8) - x[:, 0]
        if cell["case"][1] == "signal-masked":
            x[::17, 1], x[1::31, 3], x[3::43, 5] = np.nan, np.nan, np.nan
        assert np.isnan(x).sum(axis=0).tolist() == cell["signal"]["missing"]
        assert [
            sha256(a.astype("<f4", copy=False).data).hexdigest() for a in (x, y)
        ] == cell["inputs"]


@pytest.mark.parametrize(
    "name",
    [
        "receipt.json",
        "cases.jsonl",
        "workers.csv",
        "samples.csv",
        "time_draw_axes.py",
        "time_core_statistics.py",
    ],
)
def test_changed_file_fails_before_summary(monkeypatch, name):
    read = Path.read_text

    def changed(path, **kwargs):
        return read(path, **kwargs) + (" " if path.name == name else "")

    monkeypatch.setattr(Path, "read_text", changed)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load()


@pytest.mark.parametrize(
    "index,reason", [(1, "case coverage"), (2, "worker schedule"), (3, "sample count")]
)
def test_truncated_or_duplicate_records(index, reason):
    for missing in (True, False):
        archive = load()
        if missing:
            archive[index].pop()
        else:
            archive[index].append(archive[index][-1])
        with pytest.raises(ValueError, match=reason):
            recover(*archive)


@pytest.mark.parametrize(
    "path,wrong,reason",
    [
        ((0, "fixture_seed"), 7, "seeds"),
        ((0, "env", "rayon"), "4", "environment"),
        ((0, "arms", "D", "extension"), "f" * 64, "SHA-256 mismatch for partial-1D"),
        ((1, 0, "case", 4), 32, "case order"),
        ((1, 1, "axis_bytes"), 671085, "eligibility"),
        ((1, 1, "eligible"), True, "eligibility"),
        ((1, 1, "counters", 0), 0, "cache counters"),
        ((1, 1, "metrics", 0), "r2", "metrics"),
        ((1, 1, "signal", "seed"), 201, "signal settings"),
        ((1, 1, "signal", "budget", "max_comb_size"), 2, "family budget"),
        ((1, 1, "signal", "detected"), False, "decision"),
        ((1, 1, "signal", "p_values", 0), 2 / 26, "anchor probabilities"),
        ((1, 1, "oracle", "checked"), 1, "maxT coverage"),
        ((1, 1, "oracle", "counts", 1), [], "maxT counts"),
        ((1, 1, "oracle", "counts", 0, 0), 1, "maxT contrast"),
        ((1, 1, "oracle", "counts", 1, 0), True, "maxT counts"),
        ((1, 6, "oracle"), {}, "unexpected maxT"),
        ((1, 8, "signal", "missing", 1), 0, "mask"),
        ((1, 8, "output", 0), "1" * 64, "SHA-256 mismatch for partial-1D"),
        ((2, 1, "worker"), "partial-1D", "worker schedule"),
        ((2, 0, "rc"), "1", "worker status"),
        ((2, 0, "start_utc"), "2027-12-28T00:00:00+00:00", "chronology"),
        ((2, 0, "user_s"), "nan", "process clocks"),
        ((2, 1, "system_s"), "3.14", "SHA-256 mismatch for time"),
        ((3, 0, "worker"), "partial-1L", "sample order"),
        ((3, 0, "shape"), "signal-fixed", "sample order"),
        ((3, 0, "ns2"), "", "timing fields"),
        ((3, 0, "peak_kib"), "1", "RSS bounds"),
        ((3, -1, "ns3"), "1", "SHA-256 mismatch for large-4L"),
    ],
)
def test_semantic_rejection_after_file_verification(path, wrong, reason):
    data = load()
    obj = data
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = wrong
    with pytest.raises(ValueError, match=reason):
        recover(*data)
