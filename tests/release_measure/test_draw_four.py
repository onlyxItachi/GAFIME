"""Exercise the frozen four-arm measurement archive without loading GAFIME."""

import json
from hashlib import sha256
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/evidence/v1.1-draw-four"
REPLAY = runpy.run_path(str(DATA / "replay.py"))
load, recover = REPLAY["load"], REPLAY["recover"]


def test_all_worker_bytes_reproduce_both_recorded_comparisons():
    meta, cases, workers, samples = load()
    files, times, reports = recover(meta, cases, workers, samples)
    assert len(files) == len(times) == 96
    assert sum(len(f.splitlines()) for f in files.values()) == 176
    assert len(reports) == 12
    assert len(cases) == 11
    assert [r["case"] for r in map(json.loads, files["sm-2B"].splitlines())] == [
        r["case"] for r in cases[:4][::-1]
    ]
    # Only the three single-case groups admit a process RSS comparison.
    for (group, tag), result in reports.items():
        assert result["rounds"] == ([1] if tag == "first" else [1, 2, 3, 4])
        for row in result["results"]:
            assert ("peak_kib" in row) == (group in ("lg", "lo", "hi"))
            assert ("resident_ns" in row) == (group not in ("lo", "hi"))
    assert reports["lo", "all"]["results"][0]["eligible"]
    assert not reports["hi", "all"]["results"][0]["eligible"]
    default = reports["lg", "all"]["results"][0]
    assert default["warm_comparisons"]["A/D"][1] == 4
    adverse = reports["ctl", "all"]["results"][0]
    assert adverse["case"][2] == "fixed-mi"
    assert adverse["warm_ns"][3] > adverse["warm_ns"][0]
    assert adverse["warm_comparisons"]["A/D"][1] == 1


def test_planted_signal_inputs_recreate_both_digests():
    np = pytest.importorskip("numpy")
    meta, cases, _, _ = load()
    for row in cases:
        _, shape, _, n, _, _ = row["case"]
        rng = np.random.Generator(np.random.PCG64(meta["fixture_seed"]))
        x = rng.standard_normal((n, 6)).astype(np.float32)
        y = x[:, 2] / np.float32(8) - x[:, 0]
        if shape == "signal-masked":
            for column, stride, start in ((1, 17, 0), (3, 31, 1), (5, 43, 3)):
                x[start::stride, column] = np.nan
        assert [
            sha256(v.astype("<f4", copy=False).data).hexdigest() for v in (x, y)
        ] == row["inputs"]


@pytest.mark.parametrize(
    "name",
    [
        "receipt.json",
        "cases.jsonl",
        "workers.csv",
        "samples.csv",
        "time_draw_axes.py",
        "time_core_statistics.py",
        "compare_draw_axes.py",
    ],
)
def test_changed_archive_or_replay_source_is_rejected(monkeypatch, name):
    read = Path.read_text

    def changed(path, **kwargs):
        return read(path, **kwargs) + (" " if path.name == name else "")

    monkeypatch.setattr(Path, "read_text", changed)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load()


@pytest.mark.parametrize(
    "path, replacement, reason",
    [
        ((0, "fixture_seed"), 7, "input seed"),
        ((0, "env", "rayon"), "1", "worker environment"),
        ((0, "env", "helper"), "f" * 64, "worker environment"),
        ((0, "arms", "D", "extension"), "0" * 64, "SHA-256 mismatch for sm-1D"),
        ((0, "summaries", "hi", "all"), "f" * 64, "hi/all.json"),
        ((1, 0, "signal", "seed"), 201, "signal settings"),
        ((1, 1, "signal", "budget", "top_features_for_higher_k"), 50, "family budget"),
        ((1, 0, "signal", "scores", 0), 0.99, "anchor"),
        ((1, 0, "signal", "detected"), False, "decision"),
        ((1, 0, "signal", "p_values", 0), 2 / 26, "anchor p-values"),
        ((1, 0, "oracle", "counts", 1, 0), 26, "maxT counts"),
        ((1, 0, "oracle", "counts", 1), [], "maxT counts"),
        ((1, 0, "oracle", "bootstrap", "checked"), 251, "bootstrap coverage"),
        ((1, 3, "signal", "missing", 1), 60, "missing rows"),
        ((1, -1, "eligible"), True, "axis budget"),
        ((1, 1, "output", 0), "1" * 64, "SHA-256 mismatch for sm-1A"),
        ((2, 0, "worker"), "sm-1B", "schedule"),
        ((2, 1, "start_utc"), "2026-12-27T00:00:00+00:00", "chronology"),
        ((2, 3, "rc"), "1", "unsuccessful"),
        ((2, 4, "wall_s"), "NaN", "invalid process clocks"),
        ((2, 5, "user_s"), "1.23", "SHA-256 mismatch for time"),
        ((3, 0, "case"), "signal-screen/default", "sample order"),
        ((3, 1, "ns3"), "", "timing fields"),
        ((3, 2, "resident_ns2"), "0", "timing fields"),
        ((3, -1, "resident_ns1"), "5", "timing fields"),
        ((3, -1, "ns1"), "1", "SHA-256 mismatch for hi-4B"),
    ],
)
def test_rejects_inconsistent_decoded_records(path, replacement, reason):
    # Exercise semantic checks after the immutable on-disk hashes are verified.
    records = load()
    target = records
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement
    with pytest.raises(ValueError, match=reason):
        recover(*records)


@pytest.mark.parametrize(
    "table,reason", [(1, "case coverage"), (2, "schedule"), (3, "sample count")]
)
def test_requires_complete_capture(table, reason):
    records = load()
    records[table].pop()
    with pytest.raises(ValueError, match=reason):
        recover(*records)
