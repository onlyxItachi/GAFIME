"""Tiny CPU checks for the installed Core rank-choice records."""

from pathlib import Path
import runpy

import pytest


audit = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-rank-choice/audit.py")
)


def records():
    return audit["workers"](audit["load"]())


def test_rank_choice_contrary_decisions():
    runs = records()
    assert audit["replay"](runs) > 2e-12
    for arm, run in runs.items():
        for case in run["cases"]:
            ordered = arm == "R"
            assert case["selection"]["top"] == (0 if ordered else 1)
            test = case["maxT"]
            assert test["top"] == 0 and test["draws"][0]["top"] == 1
            assert test["draws"][0]["maximum"] == "0x1.fffffffffd000p-1"
            one, twenty = test["prefixes"]
            assert float.fromhex(one["p"]) == (0.5 if ordered else 1)
            assert float.fromhex(twenty["p"]) == (1 if ordered else 2) / 21
            assert twenty["signal"] is ordered
            assert twenty["ideal_p"] == "2/21" and not twenty["ideal_signal"]


def test_rank_choice_invalid_receipts():
    archive = audit["load"]()
    archive["workers"]["H"]["launch"]["rc"] = 1
    with pytest.raises(ValueError, match="guard"):
        audit["workers"](archive)
    archive = audit["load"]()
    archive["workers"]["Q"]["raw"] += "\n"
    with pytest.raises(ValueError, match="worker bytes"):
        audit["workers"](archive)


def test_rank_choice_invalid_arithmetic():
    runs = records()
    case = runs["R"]["cases"][0]
    test = case["maxT"]
    draw = test["draws"][0]
    draw["exact"][1][2] -= 1
    with pytest.raises(ValueError, match="draw zero proof"):
        audit["decisions"](case, "R")
    draw["exact"][1][2] += 1
    test["prefixes"][0]["signal"] = False
    with pytest.raises(ValueError, match="public decision"):
        audit["decisions"](case, "R")
    test["prefixes"][0]["signal"] = True
    draw = test["draws"][1]
    draw["maximum"] = abs(float.fromhex(draw["scores"][draw["top"]])).hex()
    with pytest.raises(ValueError, match="absolute maximum"):
        audit["decisions"](case, "R")
