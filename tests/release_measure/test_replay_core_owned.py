"""Tests over recorded bytes. No hardware or installed extension required."""

from collections import Counter
from hashlib import sha256
import json
from io import BytesIO, TextIOWrapper
import sys

import pytest

import replay_core_owned as study


def test_raw_preserves_lf_with_windows_text_stdout(monkeypatch):
    stream = TextIOWrapper(
        BytesIO(), encoding="utf-8", newline="\r\n", write_through=True
    )
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stream)
        study.load(emit=27)
    record = json.loads(
        (study.EVIDENCE / "streams.jsonl").read_bytes().splitlines()[26]
    )
    assert sha256(stream.buffer.getvalue()).hexdigest() == record["sha256"]


def test_distinct_phases_keep_every_control_and_exclude_native_trial_zero(capsys):
    data = study.load(emit=1)
    raw = capsys.readouterr().out
    assert len(data) == 56
    assert len(raw.splitlines()) == 243
    assert raw.splitlines()[0].endswith("false\t4520\t470")
    cases = list(study.comparisons(data))
    assert Counter(c[0] for c in cases) == {
        "pilot": 54,
        "column": 54,
        "scan": 54,
        "both": 54,
        "isolated": 240,
        "public": 135,
    }
    assert ("column", "update", ("Fp64", 131079, 1, 0), [33525, 52100]) in cases
    assert ("scan", "update", ("Fp64", 131079, 1, 0), [52100, 26092.5]) in cases
    assert (
        "isolated",
        "update",
        ("Fp64", 131079, "finite", True),
        [32970, 20967.5],
    ) in cases
    assert (
        "public",
        "replace",
        ("fp64", 131079, "mutual_info"),
        [214855, 222175, 231595],
    ) in cases
    assert (
        sum(a[0] > a[2] for k, p, _, a in cases if k == "public" and p == "replace")
        == 24
    )


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "order",
        "failure",
        "negative",
        "identity",
        "copied",
        "unsigned",
        "warmup",
        "turn",
        "overlap",
    ],
)
def test_replay_rejects_incomplete_or_modified_raw_evidence(case):
    runs = list(
        map(json.loads, (study.EVIDENCE / "streams.jsonl").read_bytes().splitlines())
    )
    if case == "missing":
        runs.pop()
    if case == "order":
        runs[1], runs[0] = runs[0], runs[1]
    if case == "failure":
        runs[2]["rc"] = 1
    if case == "negative":
        runs[26]["ns"][13][0] = -1
    if case == "identity":
        for row in runs:
            if row["id"][2] == study.NATIVE[0]:
                row["binary"] = "a" * 64
    if case == "copied":
        runs[26]["sha256"] = runs[27]["sha256"]
    if case == "unsigned":
        runs[-1]["ns"][0][0] = True
    if case == "warmup":
        runs[0]["ns"][0][0] += 1
    if case == "turn":
        runs[-1]["ns"][3][5] += 1
    if case == "overlap":
        runs[-1]["start"] = runs[0]["start"]
    with pytest.raises(ValueError):
        study.replay(
            b"".join(
                json.dumps(row, separators=(",", ":")).encode() + b"\n" for row in runs
            )
        )


def test_regenerated_outcomes_include_rejections_and_installed_outputs(capsys):
    for index, expected in ((27, "target"), (39, "installed")):
        study.load(emit=index)
        data = capsys.readouterr().out
        record = json.loads(
            (study.EVIDENCE / "streams.jsonl").read_bytes().splitlines()[index - 1]
        )
        assert (
            record["id"][0] == expected
            and record["sha256"] == sha256(data.encode()).hexdigest()
        )
        if expected == "target":
            assert "\ttrue\tfalse\tfalse\t" in data
        else:
            assert len(data.splitlines()) == 27 and all(
                "replaced" in json.loads(r) for r in data.splitlines()
            )
