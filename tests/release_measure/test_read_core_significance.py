"""Falsification checks for paired installed significance evidence."""

import hashlib
import json
from pathlib import Path

import pytest
from read_core_significance import summary, verify

HERE = Path(__file__).resolve().parent

BASE = "81328d618a68f58d7f35a8ec992751941814e292"
NEXT = "b553a92bf4fa377f2356fb57e191a53cbd2da610"
RUNNER = hashlib.sha256((HERE / "time_core_significance.py").read_bytes()).hexdigest()


@pytest.fixture
def records():
    path = HERE.parents[1] / "docs/evidence/v1.1-core-resampling.jsonl"
    return [json.loads(r) for r in path.read_text().splitlines()]


def test_authoritative_pairs(records):
    assert {r["source"]: r["native"] for r in records} == {
        BASE: "85d4abcbc0f3e3d9d0d854515f35319a27f98b82d122c3b85e31e5a579f3bdea",
        NEXT: "039ca5f91c52b8adca07b354c27c7c747ce64d5d896866c26ab37edab3329c50",
    }
    cells = list(summary(verify(records, BASE, NEXT, RUNNER)))
    assert len(cells) == 7
    assert {cell["pairs"] for cell in cells} == {4}
    assert cells[0]["peak_kib"] == [201204, 114988]


@pytest.mark.parametrize(
    "field,value",
    [
        ("rows", 250),
        ("cpu", [2]),
        ("output", "2" * 64),
        ("source", NEXT),
        ("native", "9" * 64),
        ("initial_kib", 1000000),
        ("first_ns", -1),
        ("ns", [1]),
        ("runner", "3" * 64),
    ],
)
def test_invalid_evidence_fails(records, field, value):
    records[0][field] = value
    with pytest.raises(ValueError):
        verify(records, BASE, NEXT, RUNNER)


def test_reject_unbalanced_pairs(records):
    with pytest.raises(ValueError, match="equally"):
        verify(records[2:], BASE, NEXT, RUNNER)


def test_reject_one_extension_with_two_source_labels(records):
    for r in records:
        r["native"] = records[0]["native"]
    with pytest.raises(ValueError, match="same native extension"):
        verify(records, BASE, NEXT, RUNNER)
