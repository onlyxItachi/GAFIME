"""Recover each census and compare all three Core revisions offline."""
from hashlib import sha256
import json
import lzma
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


here = Path(__file__).resolve().parent
arms = ("c96a", "p97a", "extra")
helpers = here.parents[2] / "tests/release_measure"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def need(value, detail):
    if not value:
        raise ValueError(detail)


def verify(d):
    archive = here / "records.json.xz"
    need(digest(archive) == "fd48642798f59497de350897bad7a868be10bed90f11b872ff4b5a53a94008a0", "archive")
    data = json.loads(lzma.decompress(archive.read_bytes()))
    logs = []
    for arm in arms:
        log = d / f"{arm}.log"
        log.write_bytes(data[arm]["log"].encode())
        logs.append(log)
    proof = d / "mixed.json"
    proof.write_bytes(data["panel"]["mixed"].encode())
    raw = subprocess.check_output(
        [sys.executable, "-IBS", here / "check.py", "--proof", proof, *logs]
    )
    need(raw == data["summary"].encode(), "event reconstruction")
    census = json.loads(raw)
    builds = {}
    for arm in arms:
        commit, tree, wheel = data[arm]["receipt"]
        need((commit, tree) == (census[arm]["commit"], census[arm]["tree"]), arm)
        builds[commit] = (arm, wheel.split()[0])
    need(len(builds) == 3, "distinct source IDs")
    seen, libraries = set(), {}
    for run, profile, workers, r, result in data["cells"]:
        arm, wheel = builds[r["source"]]
        key = (run, profile, workers, arm)
        need(arm in ("c96a", {"97a": "p97a", "98b": "extra"}[run]), key)
        need(key not in seen and profile in ("fp32", "mixed", "fp64") and workers in (1, 2), key)
        seen.add(key)
        need(r["wheel"] == wheel and r["rayon"] == str(workers), key)
        need(libraries.setdefault(arm, r["extension"]) == r["extension"], key)
        need(r["probe"] == digest(here / "proof.py"), key)
        need(r["runner"] == digest(helpers / "time_draw_axes.py"), key)
        need(r["helper"] == digest(helpers / "time_core_statistics.py"), key)
        need(result == sha256(data["panel"][profile].encode()).hexdigest(), key)
    need(len(seen) == 24 and len(set(libraries.values())) == 3, "wheel panel")
    for name in census["extra"]["cases"]:
        print(name, *(census[a]["cases"][name]["totals"]["built"] for a in arms))


if __name__ == "__main__":
    with TemporaryDirectory() as out:
        verify(Path(out))
