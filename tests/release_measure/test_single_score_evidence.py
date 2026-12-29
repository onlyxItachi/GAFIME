"""Probe provenance and failure handling for single-row GPU readback receipts."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

import pytest

HERE = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-single-score"
REPLAY = runpy.run_path(str(HERE / "replay.py"))


def test_single_score_comparison():
    meta, data = REPLAY["load"]()
    native, public = REPLAY["replay"](meta, data)
    report = "\n".join(REPLAY["tables"](native, public))
    assert report in (HERE / "README.md").read_text(encoding="utf-8")
    assert sum(len(x["raw"]) for x in data["batches"].values() if "raw" in x) == 150
    assert len(native) == 2 and len(public) == 6
    wins = 0
    for cases in native.values():
        assert len(cases) == 9
        for (_, _, k), pairs in cases.items():
            if k == 1:
                for order in ("AB", "BA"):
                    ratios = [
                        b / a
                        for (a, b), s in zip(pairs, REPLAY["SEQUENCES"], strict=True)
                        if s == order
                    ]
                    assert len(ratios) == 4 and median(ratios) < 1
                    wins += sum(r < 1 for r in ratios)
    assert wins == 94
    warm = {
        (b, p, case): pairs
        for (b, p), cells in public.items()
        for (case, phase), pairs in cells.items()
        if phase == "warm"
    }
    assert (
        len(warm) == 24
        and sum(b < a for pairs in warm.values() for a, b in pairs) == 147
    )
    assert {
        key for key, pairs in warm.items() if median(1 - b / a for a, b in pairs) < 0
    } == {("cuda", "fp32", "mi_cov"), ("rocm", "fp32", "single")}


def mutate(batch, key, old, new):
    """Keep the outer worker digest consistent and test the content check."""
    raw = batch["raw"][key]
    changed = raw.replace(old, new, 1)
    assert changed != raw

    def hash_of(x):
        return sha256(x.encode()).hexdigest()

    batch["raw"][key] = changed
    batch["log"] = [s.replace(hash_of(raw), hash_of(changed)) for s in batch["log"]]


@pytest.mark.parametrize(
    "defect",
    ["guard", "order", "peak", "tie", "gather", "installed", "proof", "samples"],
)
def test_single_score_rejects_inconsistent_receipt(defect):
    meta, data = REPLAY["load"]()
    batch = data["batches"]["sgd3-0-cuda"]
    if defect == "guard":
        batch["events"][-1]["rc"] = 1
    elif defect == "order":
        batch["log"].reverse()
    elif defect == "peak":
        mutate(batch, "0-1-B.jsonl", '"peak":10296', '"peak":10300')
    elif defect == "tie":
        mutate(batch, "0-1-B.jsonl", '"naive_p":[0.5,1]', '"naive_p":[1,1]')
    elif defect == "gather":
        data["batches"]["sgtrace3-cuda"]["log"][3] = "Q_GATHER 2"
    else:
        batch = data["batches"]["sgv3-complete-cuda-mixed-0"]
        key = "0-on.json"
        r = json.loads(batch["raw"][key])
        case = r["cases"]["tiny_ties"]
        if defect == "installed":
            r["artifact"]["source"] = meta["sources"]["B"]["commit"]
        elif defect == "proof":
            case["proof"]["alternate"]["report"] = "0" * 64
        elif defect == "samples":
            case["ns"]["warm"].pop()
        mutate(batch, key, batch["raw"][key], json.dumps(r) + "\n")
    with pytest.raises(
        ValueError,
        match={
            "guard": "guard result",
            "order": "pair order",
            "peak": "peak drift",
            "tie": "null decisions",
            "gather": "gather stub",
            "installed": "public artifact",
            "proof": "public report",
            "samples": "public samples",
        }[defect],
    ):
        REPLAY["replay"](meta, data)
