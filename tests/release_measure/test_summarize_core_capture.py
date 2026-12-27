"""Exercise the archived installed recipe measurements without importing GAFIME."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

import summarize_core_capture as study


def test_reconstructs_measurements_and_sidecars():
    manifest, records = study.load()
    assert list(records) == study.RUNS
    sidecars = sha256()
    for run in manifest["runs"]:
        name = run["run"]
        stream = study.raw(manifest, records, name + ".jsonl")
        assert len(stream.splitlines()) == 192
        assert sha256(stream).hexdigest() == run["sha256"]
        for suffix in (".time", ".meta"):
            sidecars.update(study.raw(manifest, records, name + suffix))
    # Original GNU time and meta bytes in process order, removing only the
    # local directory from each meta file's final checksum line.
    assert (
        sidecars.hexdigest()
        == "415bf081b25715bf517b586562682f8a11dc11888c2c06a8cd255e92f76cdede"
    )


def test_pairing_and_phase_boundaries():
    _, records = study.load()
    cells = {(i, phase): values for _, _, i, phase, *values in study.cells(records)}
    assert len(cells) == 192 * 3 + 162 * 2
    assert cells[66, "ns"] == [91140, 98125, 91140 / 98125, 0]
    assert cells[107, "compile_ns"][:2] == [536140, 647934.5]
    assert (107, "replace_ns") not in cells
    assert records["capture-r4-abcbaa18"][0]["replace_ns"] == 72150
    assert cells[0, "replace_ns"] == [25240, 5190, 25240 / 5190, 3]
    assert sum(v[3] for (_, phase), v in cells.items() if phase == "replace_ns") == 647


def test_isolated_reader_preserves_archived_bytes():
    data = subprocess.check_output(
        [sys.executable, "-I", "-B", study.__file__, "--raw", study.RUNS[0] + ".jsonl"]
    )
    assert sha256(data).hexdigest() == study.load()[0]["runs"][0]["sha256"]


@pytest.mark.parametrize(
    "file", ["samples.csv", "capture4.plan", "budget.jsonl", "receipts.json"]
)
def test_rejects_modified_receipt(tmp_path: Path, file: str):
    for path in study.EVIDENCE.iterdir():
        data = path.read_bytes()
        if path.name == file:
            if file == "receipts.json":
                manifest = json.loads(data)
                manifest["builds"][study.CAPTURE]["tree"] = "f" * 40
                data = json.dumps(manifest).encode()
            else:
                data = (
                    data.replace(b"73779,", b"73778,", 1)
                    if file == "samples.csv"
                    else data + b"\n"
                )
        (tmp_path / path.name).write_bytes(data)
    with pytest.raises(ValueError, match="mismatch"):
        study.load(tmp_path)
