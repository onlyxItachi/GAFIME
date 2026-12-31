"""Offline receipt and result checks for the observed unary run.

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
    helper_dir = here.parent / "v1.1-observed-target-ranks"
    raw = read("native", "81b84de0d0ca5570638beed14320ecdbed5ede6b1cdd5d193b7c7242f26ca411")
    rank["check"](*rank["setup"](helper_dir), raw)
    for key, expected in (("A", (0, 1500, 108, 148032)), ("B", (848, 372, 108, 12336))):
        rows = [json.loads(line.split("\t")[4]) for line in raw[key][0].splitlines()]
        require((sum(row[6].bit_count() for row in rows), sum(sum(row[:4]) for row in rows),
                 sum(row[4] for row in rows), sum(row[8] for row in rows)) == expected, key)
    helper = helper_dir / "inst69.py"
    data = read("installed", "1ed727bcb0ec46109d1a6e970145a36d4067dc4f42e070a534f7aa146b0d6ed6")
    panel = data["panel"]
    expected = digest((json.dumps(panel, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode())
    require(set(panel) == {"fp32", "mixed", "fp64"}, "profiles")
    for profile, group in panel.items():
        require(set(group) == {"adaptive", "draws", "fixed", "hidden", "raw", "variance", "projection", "long"}, "cases")
        require(group["adaptive"]["kept"][-1] == [0] * 10, "all Y missing")
        require(group["variance"]["kept"][0] == [4, 4, 2, 0], "opposite-axis overflow control")
        require(group["hidden"]["shape"] == [16, 4], "omitted competitor")
        require(set(group["projection"]) == {"identity", "fitted"}, "projection")
        for record in group["projection"].values():
            a, b, c = record["outputs"]
            require(a == c != b, "projection target restoration")
        long = group["long"]
        require(long["rows"] == (8_301_324 if profile == "mixed" else (1 << 21) + 1), profile)
        width = 4 if profile == "mixed" else 2
        zeros = digest(bytes(width * (4 if profile == "fp32" else 8)))
        require([o["metrics"] for o in long["outputs"]] == [zeros, zeros], "positive zeros")
        require(long["inputs"][1] != long["inputs"][2], "long masked target")
        total = 0
        for name, case in group.items():
            if name in ("projection", "long"):
                continue
            size = 3 if name == "adaptive" else 2
            require(len(case["inputs"]) == size + 1 and len(case["outputs"]) == size, name)
            require(len(case["kept"]) == size and all(len(row) == case["shape"][1]
                                                      for row in case["kept"]), name)
            total += sum(map(len, case["kept"]))
        require(total == 106, "populations")
    a = ("bf74e52c6c3e7a858a4e00a9b0668ddef036266a", "7050dc2218b753aa73bbe500da4161e840fa8beb")
    b = rank["PINS"]["B"][:2]
    require(len(data["cells"]) == 4, "cells")
    builds = {}
    for row, (workers, pin) in zip(data["cells"], [(1, a), (1, b), (2, a), (2, b)]):
        r = row["receipt"]
        require(row["sha256"] == expected and r["workers_requested"] == workers, "stdout")
        require((r["source"], row["tree"]) == pin, "source")
        require(r["driver"] == digest((here / "probe.py").read_bytes())
                and r["helper"] == digest(helper.read_bytes()), "installation kit")
        require((r["python"], r["machine"], r["numpy"], r["polars"])
                == ("3.15.3", "x86_64", "2.5.5", "2.2.0"), "environment")
        build = r["wheel"], r["native"]
        require(builds.setdefault(pin, build) == build, "reused wheel")
    require(all(x != y for x, y in zip(builds[a], builds[b])), "distinct builds")
    print("Matched four installed panels of 45 targets each and 18 projection reports each", expected)


if __name__ == "__main__":
    main()
