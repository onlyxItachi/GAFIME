"""Offline receipt and result checks for the masked-target run.

Run with python3 -IBS verify.py. Fresh runs of probe.py on installed wheels
provide the numerical checks. This script checks the retained comparison.
"""
import hashlib
import json
import lzma
from pathlib import Path
import runpy

here = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name, sha):
    buf = (here / (name + ".json.xz")).read_bytes()
    require(digest(buf) == sha, name)
    return json.loads(lzma.decompress(buf))


def main():
    rank = runpy.run_path(str(here / "rank.py"))
    rank["check"](read("native", "8413dc18181a81f46e295785ea42caee465c7f2ae4e4cdc1db2773c90d87526f"))
    helper = here.parent / "v1.1-observed-target-ranks/inst69.py"
    data = read("installed", "c53bf1fc47427359cfbf40a01a28329dc3704f8c7acbe2a6a70a11ec55eecd90")
    panel = data["panel"]
    expected = digest((json.dumps(panel, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode())
    require(set(panel) == {"fp32", "mixed", "fp64"}, "profiles")
    for group in panel.values():
        require(set(group) == {"opposite", "reversed", "single", "limits", "fixed",
                               "joint", "labels", "crossed", "wide"}, "cases")
        require(group["opposite"]["kept"] == [[64, 64, 128, 128, 128, 1, 0, 128]] * 2, "half populations")
        require(group["wide"]["shape"] == [16387, 24], "wide")
        for name, case in group.items():
            size = 4 if name == "limits" else 2
            require(len(case["inputs"]) == size + 1 and len(set(case["metrics"])) > 1, name)
            require(all(len(case[k]) == size for k in ("reports", "metrics", "kept")), name)
        require(sum(len(x) for case in group.values() for x in case["kept"]) == 158, "populations")
    a = ("c6aa78f7da6732211f6f24f05daf9e87f66be2aa", "32c485ca6e98d34a12f299efb3fd70a93ed63614")
    b = rank["pins"]["B"][:2]
    require(len(data["cells"]) == 4, "cells")
    builds = {}
    for row, (workers, pin) in zip(data["cells"], [(1, a), (1, b), (2, a), (2, b)]):
        r = row["receipt"]
        require(row["sha256"] == expected and r["workers_requested"] == workers, "stdout")
        require((r["source"], row["tree"]) == pin, "source")
        require(r["driver"] == digest((here / "probe.py").read_bytes())
                and r["helper"] == digest(helper.read_bytes()), "installation kit")
        require((r["python"], r["machine"], r["numpy"]) == ("3.15.3", "x86_64", "2.5.5"), "environment")
        build = r["wheel"], r["native"]
        require(builds.setdefault(pin, build) == build, "reused wheel")
    require(all(x != y for x, y in zip(builds[a], builds[b])), "distinct builds")
    print("Matched four installed panels of 60 targets each", expected)


if __name__ == "__main__":
    main()
