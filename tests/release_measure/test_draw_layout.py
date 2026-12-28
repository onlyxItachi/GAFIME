"""Replay installed Core cold-rank and column trials without a native build."""

import ast
import json
from pathlib import Path
import runpy
from statistics import median

import pytest

REPLAY = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-draw-layout/replay.py"
    )
)


def test_retained_arms_and_adverse_control():
    files = REPLAY["load"]()
    pairs = REPLAY["verify"](files)
    assert {a: sum(k[0] == a for k in pairs) for a in "SOCHP"} == {
        "S": 9,
        "O": 7,
        "C": 14,
        "H": 11,
        "P": 15,
    }
    assert sum(map(len, pairs.values())) == 224
    # Four pairs. This reserve-only control does not gain a column.
    case = "O-mixed-joint-186407-2"
    data = REPLAY["summary"](pairs[case], case)
    ratios = []
    for r in range(1, 5):
        left, right = [
            json.loads(files[f"run/draw-arm/{case}/{r}{a}.json"])["record"]["ns"]
            for a in "FO"
        ]
        ratios.append(median(left) / median(right))
    assert data["warm_ns"][2:] == [median(ratios), 1]
    assert median(ratios) < 1
    assert data["model"]["O"] == data["model"]["F"]
    for key, values in pairs.items():
        if key.startswith("C-"):
            continue
        for model in REPLAY["summary"](values, key)["model"].values():
            assert 0 < model["charged_bytes"] <= 2**24
    assert sum(k.startswith("P-") and "signal-screen" in k for k in pairs) == 1


def test_cold_layout_cuts_at_headers_and_target_lease():
    def model(n):
        return REPLAY["reservation"](f"P-mixed-rank-{n}-2-fixed-25-1", "P")

    assert model(190643)["leases"] == 4
    assert model(190644)["leases"] == 3
    assert model(233008)["source"] is True
    assert model(233009)["source"] is False
    assert model(233009)["leases"] == 3
    assert model(233010)["leases"] == 2
    assert REPLAY["reservation"]("P-mixed-rank-128-2-fixed-1-1", "P")["columns"] == 0


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("pid", "process identity"),
        ("measure", "wrong median"),
        ("wheel", "source and artifact identity"),
        ("signal", "screened signal"),
        ("clock", "outer clocks"),
        ("rc", "failed guard"),
        ("equality", "changed work"),
    ],
)
def test_mutation_even_if_inner_file_hash_is_updated(field, error):
    files = REPLAY["load"]()
    case = "P-mixed-rank-65537-2-signal-screen-33-2"
    path = f"run/axis-arm/{case}/1P.json"
    log = f"run/combo-{case}-1P.log"
    lines = files[log].splitlines()
    payload = json.loads(files[path])
    record = payload["record"]
    if field == "pid":
        record["pid"] = -1
    elif field == "measure":
        record["warm_median_ns"] += 1
    elif field == "wheel":
        record["wheel"] = "0" * 64
    elif field == "signal":
        record["signal"]["detected"] = False
    elif field == "clock":
        payload["clock"][0] = 1
    elif field == "rc":
        lines[-1] = repr({**ast.literal_eval(lines[-1]), "rc": 7})
    else:
        record["output"][0] = "1" * 64
    files[path] = json.dumps(payload)
    lines[2] = REPLAY["sha"](files[path]) + "  $WORK/" + path
    files[log] = "\n".join(lines) + "\n"
    with pytest.raises(ValueError, match=error):
        REPLAY["verify"](files)
