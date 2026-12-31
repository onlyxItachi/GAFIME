"""Verify the recorded wheel panel and site-by-site draw traces offline."""
from hashlib import sha256
import json
import lzma
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


here = Path(__file__).resolve().parent
wheels = (
    "74e769140ee528f603bfe5e5b618c16e3708324564330cebc297697866ca88b6",
    "3b994dcde17688535630df5d808c035f98e821ebf893175c93e12b8290468845",
)


def compare(script, files):
    return subprocess.check_output([sys.executable, "-IBS", here / script, "compare", *files])


def verify(out):
    payload = (here / "records.json.xz").read_bytes()
    if sha256(payload).hexdigest() != "3a31d7b56fbd6a3fb28b124cf95517d4af8722e9e8638a4d8c5dc8ed4bccdcc5":
        raise ValueError("unexpected records")
    records = json.loads(lzma.decompress(payload))
    traces = records.pop("traces")
    loops = json.loads((here / "loops.json").read_bytes())
    files = [out / "a.trace", out / "b.trace"]
    for path, events in zip(files, traces, strict=True):
        path.write_text("\n".join(events) + "\n")
    summary = compare("trace.py", files)
    if summary != (here / "results.json").read_bytes():
        raise ValueError("trace reproduction failed")
    for profile in ("fp32", "mixed", "fp64"):
        files = []
        for r in records.pop(profile):
            index = wheels.index(r["receipt"]["wheel"])
            if r["receipt"]["native"] != loops[index]["sha256"]:
                raise ValueError("wheel and trace use different native libraries")
            path = out / f"cell{len(files)}.json"
            path.write_text(json.dumps(r))
            files.append(path)
        report = json.loads(compare("../v1.1-bootstrap-groups/boot79.py", files))
        if (report["profile"], report["part"], report["matched"]) != (profile, "all", 4):
            raise ValueError(report)
        print(profile, report["results_sha256"])
    if records:
        raise ValueError("unexpected additional profiles")


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        verify(Path(d))
