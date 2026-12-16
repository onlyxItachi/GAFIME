"""Replay the checked-in receipts only. No wheel, hardware or timing run is required."""

from pathlib import Path

import pytest

import summarize_core_statistics as study


def test_comparisons_use_distinct_blocks_and_medians_of_process_medians():
    _, records = study.load()
    assert len(records) == 25
    assert records[study.UNPAIRED][103]["ns"] == [1810, 1670, 1630, 1670, 1630]
    cells = list(study.comparisons(records))
    assert len(cells) == 4 * (192 * 3 + 162 * 2)
    warm = {(arm, i): (a, b, ratio) for _, arm, i, phase, a, b, ratio in cells if phase == "ns"}
    # Case 103 is sensitive both to including the abandoned baseline
    # (1670 instead of 1665) and pooling all 20 samples (1710 instead of 1705).
    assert warm["E", 103] == (1665, 1705, 1665 / 1705)
    assert warm["D", 136][:2] == (5525278, 6346680)
    assert warm["E", 136][:2] == (5371163.5, 1553163)
    assert {i for (arm, i), (_, _, x) in warm.items() if arm == "E" and x < 1} == {37, 81, 103, 125}


@pytest.mark.parametrize("change", ["sample", "order", "truncated", "extra", "unpaired"])
def test_refuses_inconsistent_samples(tmp_path: Path, change: str):
    (tmp_path / "receipts.json").write_bytes((study.EVIDENCE / "receipts.json").read_bytes())
    lines = (study.EVIDENCE / "samples.csv").read_text().splitlines()
    if change == "order":
        lines[1], lines[2] = lines[2], lines[1]
    elif change == "truncated":
        lines.pop()
    elif change == "extra":
        lines.append(lines[-1])
    else:
        i = (
            next(i for i, row in enumerate(lines) if row.startswith(study.UNPAIRED))
            if change == "unpaired"
            else 1
        )
        fields = lines[i].split(",")
        fields[3] = str(int(fields[3]) + 1)
        lines[i] = ",".join(fields)
    (tmp_path / "samples.csv").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        study.load(tmp_path)
