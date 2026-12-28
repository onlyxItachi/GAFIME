"""Offline checks on the installed Core unary facts evidence, no wheel needed."""

import ast
import json
from pathlib import Path
import runpy
from statistics import median

import pytest

REPLAY = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-unary-facts/replay.py"
    )
)


def test_two_stages_include_adverse_and_zero_controls():
    files = REPLAY["load"]()
    report = REPLAY["replay"](files)
    workers = report["processes"]
    assert [p["stage"] for p in workers] == ["qp"] * 36 + ["sp"] * 28
    assert [(p["group"], p["round"]) for p in workers if p["gap_s"] > 1] == [
        ("screen", 4)
    ]
    cells = report["cells"]
    assert sum(len(c["clocks"]["warm_ns"]["ratios"]) for c in cells) == 148
    fixed = [c for c in cells if c["case"][1:3] == ["signal-fixed", "fixed-mi"]]
    assert len(fixed) == 7
    assert all(
        c["zeros"] == dict(observed=False, maxima=True, replaced=True)
        and c["signal"]["detected"]
        for c in fixed
    )
    assert all(all(c["zeros"].values()) for c in cells if c["group"] == "bound")

    # Recompute one unfavorable eight-pair control directly from its raw clocks.
    control = next(c for c in cells if c["group"] == "short")
    ratios = []
    for i in range(1, 9):
        q, f = (json.loads(files[f"run/draw-facts/short/{i}{a}.jsonl"]) for a in "QF")
        ratios.append(median(q["ns"]) / median(f["ns"]))
    warm = control["clocks"]["warm_ns"]
    assert warm["ratios"] == ratios and warm["wins"] == 3
    assert warm["ratio"] == median(ratios) < 1
    assert warm["QF"] == median(ratios[i - 1] for i in (2, 3, 5, 8))
    assert warm["FQ"] == median(ratios[i - 1] for i in (1, 4, 6, 7))


def test_guard_must_cover_the_measurement():
    files = REPLAY["load"]()
    path = "run/facts-qp-large-1F.log"
    rows = files[path].splitlines()
    finish = ast.literal_eval(rows[-1])
    finish["ts"] = ast.literal_eval(rows[0])["ts"]
    rows[-1] = repr(finish)
    files[path] = "\n".join(rows) + "\n"
    with pytest.raises(ValueError, match="chronology"):
        REPLAY["replay"](files)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("median", "wrong median"),
        ("oracle", "invariant mismatch"),
        ("order", "case order"),
        ("arm", "worker identity"),
    ],
)
def test_rejects_inconsistent_worker_before_stream_digest(change, error):
    files = REPLAY["load"]()
    path = "run/draw-facts/large/1F.jsonl"
    rows = list(map(json.loads, files[path].splitlines()))
    if change == "median":
        rows[0]["warm_median_ns"] += 1
    elif change == "oracle":
        rows[0]["oracle"]["counts"][0][0] -= 1
    elif change == "order":
        rows.reverse()
    else:
        rows[0]["source"] = REPLAY["ARMS"]["Q"][0]
    files[path] = "".join(json.dumps(row) + "\n" for row in rows)
    with pytest.raises(ValueError, match=error):
        REPLAY["replay"](files)
