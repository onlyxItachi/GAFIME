"""Offline byte and paired-wall checks for the historical adaptive maxT study."""

from hashlib import sha256
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[2] / "docs/evidence/v1.1-device-extrema"


def test_device_extrema_receipts():
    replay = runpy.run_path(str(ROOT / "replay.py"))
    files, groups, reports = replay["read"]()
    assert len(files) == 204
    manifest = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    )
    assert (
        sha256(manifest.encode("ascii")).hexdigest()
        == "cc8f314cd83015a3f71e2d2ae5cc1fcb1917e761b3e90c331e67ca12e99e104f"
    )

    rows = list(replay["table"](groups, reports))
    assert len(rows) == 30
    assert "\n".join(rows) in (ROOT / "README.md").read_text(encoding="utf-8")
    # Keep both adverse single-metric cohorts visible.
    losses = {"multi": 0, "suite": 0, "isolated": 0}
    for (mode, _), cases in reports.items():
        for name, ratios in cases.items():
            key = mode if name == "single" else "multi"
            losses[key] += sum(v < 1 for v in ratios["warm"]["pairs"])
    assert losses == {"multi": 0, "suite": 14, "isolated": 12}
