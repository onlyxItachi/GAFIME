"""Verify historical installed screening evidence without imports from GAFIME."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct
import sys

ROOT = Path(__file__).resolve().parent
PINS = frozenset(
    {"installed.py", "replay.py", "count.rs", "result.csv", "installed.json"}
)
SLOTS = (("core", "1"), ("core", "2"), ("cuda", "1"), ("rocm", "1"))
SOURCES = (
    "3cee39fc1296963c113774c8704e0c2b18bddf9d",
    "cef60087efee3b669c21c6e8d2897c52d3aba1fa",
)
DSOS = {
    "core": None,
    "cuda": "265453d8d75c7b9f02436e541fc22216e16bf6a37b514b4783e4ae9781d237fc",
    "rocm": "d797056d818c754cfbac4b7fb802ac06477ae26c5a41393d798a5b679ba2a715",
}


def verify():
    # Pin files before importing the runner to reuse its exact encoding.
    lines = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    assert len(lines) == len(PINS) and set(lines) == {
        sha256((ROOT / name).read_bytes()).hexdigest() + "  " + name for name in PINS
    }
    runner = runpy.run_path(str(ROOT / "installed.py"))
    encode = runner["encode"]
    records = json.loads((ROOT / "installed.json").read_bytes())
    assert len(records) == len(SLOTS)
    totals = Counter()
    builds = records[0]["builds"]
    assert [b["source"] for b in builds] == list(SOURCES)
    assert all(
        builds[0][k] != builds[1][k] for k in ("source", "tree", "wheel", "native")
    )
    for row, (backend, threads) in zip(records, SLOTS, strict=True):
        shared = row["shared"]
        assert "build" not in shared and row["builds"] == builds
        # Reconstitute the exact canonical stdout of both runs from common content.
        assert row["stdout_sha256"] == [
            sha256((encode(dict(shared, build=b)) + "\n").encode()).hexdigest()
            for b in builds
        ]
        assert shared["runner"] == runner["RUNNER"]
        assert shared["backend"] == backend and shared["rayon"] == threads
        assert shared["part"] == "all" and shared["payload"] == DSOS[backend]
        assert shared["graph"] is (backend != "core")
        assert tuple(shared["profiles"]) == runner["PROFILES"]
        cases = shared["cases"]
        assert shared["digest"] == runner["digest"](cases)
        assert [(tuple(x["cell"]), x["profile"]) for x in cases] == [
            (c, p) for c in runner["PARTS"]["all"] for p in runner["PROFILES"]
        ]
        for x in cases:
            cell = tuple(x["cell"])
            e = x["eager"]
            assert x["compiled"] == (
                [0, 0, 1, 1, 0] if cell == runner["SMALL"][3] else [0]
            )
            assert len(e) == max(x["compiled"]) + 1
            routes = list(range(len(e))) + x["compiled"] * (1 + shared["graph"])
            for i in routes:
                totals["reports"] += 1
                totals["scores"] += e[i]["rows"]
                totals["p_values"] += len(e[i]["permutation"])
            snap = e[0]
            if cell == runner["STAR"]:
                best = snap["permutation"][0]
                core = backend == "core"
                assert best[:2] == [
                    "interaction:16385",
                    [7159, 65] if core else [884, 7394],
                ]
                assert snap["oracle_maxima_x64"] == ([20, 12] if core else [16, 8])
                expected = (2 if core else 1) / 3
                if x["profile"] == "fp32":
                    expected = struct.unpack("<f", struct.pack("<f", expected))[0]
                assert best[2] == expected and snap["reset_counterexample"] == 1.0
            elif cell[-1] == 31:
                p = (23 if backend == "core" else 22) / 32
                assert ["interaction:14", [10861], p] in snap["permutation"]
                assert snap["reset_counterexample"] == 21 / 32
    assert records[0]["shared"]["digest"] == records[1]["shared"]["digest"]
    return dict(totals)


if __name__ == "__main__":
    if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise SystemExit("Run python -IBS verify.py with assertions enabled")
    print(json.dumps(verify(), sort_keys=True))
