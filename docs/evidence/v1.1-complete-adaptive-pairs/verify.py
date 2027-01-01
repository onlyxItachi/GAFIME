"""Offline receipt and result checks for the complete adaptive pair run.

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
    raw = read("native", "5f3665aa1992a76632be5b62be267e3c4392e29e3400f642393ef82b14e277ec")
    rank["check"](*rank["setup"](helper_dir), raw)
    for key, gather in (("A", (972, 112128, 111888, 1193472)), ("B", (336, 30720, 30480, 325120))):
        counters, payload = [], 0
        for line in raw[key][0].splitlines():
            parts = line.split("\t")
            row = json.loads(parts[4])
            counters.append(row)
            payload += row[8] * (16 if parts[0] == "Fp64" else 8)
        totals = tuple(sum(col) for col in zip(*counters, strict=True))
        require(len(counters) == 342 and totals[:6] == (720, 210, 192, 72, 1080, 1008), key)
        require((*totals[6:9], payload) == gather and totals[9:] == (73728, 73368), key)
    helpers = {name: digest((helper_dir / name).read_bytes()) for name in ("inst69.py", "inst72.py")}
    data = read("installed", "cda437d8122715aa1a4f1acc12308c736b1338929607d86859a1c142b7584892")
    panel = data["panel"]
    expected = digest((json.dumps(panel, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode())
    require(set(panel) == {"fp32", "mixed", "fp64"}, "profiles")
    cases = {"complete", "fixed", "fixed_overflow", "loose", "masks",
             "mi", "overflow", "rank", "reordered", "temporal"}
    for profile, group in panel.items():
        require(set(group) == cases | {"fitted"}, "cases")
        fitted = group["fitted"]
        narrow = profile != "fp64"
        require(set(fitted) == {"joint", "mi", "rank", "storage"} | ({"range"} if narrow else set()), "fit")
        for name in ("joint", "mi", "rank", "storage"):
            checks = [2, int(narrow)] if name == "storage" else [13, 4]
            require(fitted[name]["checks"] == checks and len(fitted[name]["outputs"]) == 4, name)
        populations = 0
        for name in cases:
            case = group[name]
            size = 4 if name == "complete" else 2
            require(len(case["outputs"]) == len(case["populations"]) == size, name)
            require(list(map(len, case["draws"])) == ([9, 9] if name == "temporal" else []), name)
            populations += sum(map(len, case["populations"]))
        require(populations == 160, "population count")
        for name, n in (("overflow", 2), ("reordered", 0), ("loose", 0)):
            full, masked = group[name]["populations"]
            require(full[-1] == [128 - n, n] and masked[-1] == [127 - n, n], name)
            require(sum(pair[1] for pair in full[3:6]) == (0 if name == "loose" else 2), name)
    a, b = (rank["PINS"][key][:2] for key in ("A", "B"))
    require(len(data["cells"]) == 4, "cells")
    builds = {}
    for row, (workers, pin) in zip(data["cells"], [(1, a), (1, b), (2, a), (2, b)]):
        r = row["receipt"]
        require(row["sha256"] == expected and r["workers_requested"] == workers, "stdout")
        require((r["source"], row["tree"]) == pin, "source")
        require(r["driver"] == digest((here / "probe.py").read_bytes())
                and r["helpers"] == helpers, "installation kit")
        require((r["python"], r["machine"], r["numpy"], r["polars"])
                == ("3.15.3", "x86_64", "2.5.5", "2.2.0"), "environment")
        build = r["wheel"], r["native"]
        require(builds.setdefault(pin, build) == build, "reused wheel")
    require(all(x != y for x, y in zip(builds[a], builds[b])), "distinct builds")
    print("Matched four installed panels across all three profiles", expected)


if __name__ == "__main__":
    main()
