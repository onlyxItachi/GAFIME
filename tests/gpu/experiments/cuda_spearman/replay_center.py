"""Replay only the captured finite unary centering experiment (Python 3.11+)."""

from hashlib import sha256
import json
import lzma
import runpy
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EVIDENCE = ROOT / "docs/evidence/v1.1-cuda-spearman/center"
METADATA = "bf6bd07b0c5683fee85780f0400d57a3ba9492920aa06ba04c7f047f639db39e"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def main():
    data = (EVIDENCE / "measurement.json").read_bytes().replace(b"\r\n", b"\n")
    require(digest(data) == METADATA, "measurement identity")
    meta = json.loads(data)
    require(meta["schema"] == 1, "schema")
    for name, pin in meta["experiment"].items():
        buf = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        require(digest(buf) == pin, f"fixture source {name}")
    header = (HERE / "device.cuh").read_bytes().replace(b"\r\n", b"\n")
    joint = runpy.run_path(str(HERE / "layout.py"))["apply"](header, "joint")
    require(digest(joint) == meta["joint"], "joint device header")
    # Stock digests describe the archived build. New development may
    # subsequently change the production tree without changing this data.
    for mode, size in (("witness", 180), ("smoke", 372), ("full", 7236)):
        entry = meta["records"][mode]
        path = EVIDENCE / f"{mode}.csv.xz"
        packed = path.read_bytes()
        require(digest(packed) == entry["xz"], "compressed CSV")
        csv = lzma.decompress(packed)
        require(digest(csv) == entry["raw"] and len(csv.splitlines()) == size + 2, "table")
        require(entry["scores"] == size, "score count")
        result = subprocess.check_output(
            [sys.executable, "-IBS", HERE / "check_center.py", path, "--mode", mode]
        ).replace(b"\r\n", b"\n")
        require(digest(result) == entry["replay"], "replayed outcome")
        print(mode, size, digest(result))
    tools = meta["tools"]
    require({x["name"] for x in tools} == {"memcheck", "synccheck", "racecheck"}, "tools")
    for tool in tools:
        require(tool["raw"] == meta["records"]["smoke"]["raw"] and tool["rc"] == 0, "smoke")
        clean = (
            "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
            if tool["name"] == "racecheck"
            else "ERROR SUMMARY: 0 errors"
        )
        require(tool["summary"][-1].strip() == "========= " + clean, "reported summary")


if __name__ == "__main__":
    main()
