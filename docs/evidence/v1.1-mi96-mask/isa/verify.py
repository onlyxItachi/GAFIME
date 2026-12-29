"""Reconcile the captured function digests with the tested public CMake payloads."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RECORD = "6ac851fa92ba655f27dd375a97e8c8202249587f67f34060bb66419d47343ac9"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(name, expected):
    raw = (HERE / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, name)
    return raw


def compare(rows, gate, emit):
    require(len(rows) == 6, "arm count")
    source = gate["source"]
    for backend, subset, prefix, arms, arities, bins in [
        ("cuda", rows[:3], "mi96", ["off", "on", "mask"], [0], [0, 64, 96]),
        ("rocm", rows[3:], "hf96", ["off", "fold", "mask"], range(1, 6), [64, 96]),
    ]:
        keys = {
            f"{t}-{a}-{z}" for t in ["fff", "fdd", "ddd"] for a in arities for z in bins
        }
        expected = {f"fdd-{a}-96" for a in arities}
        for row, arm in zip(subset, arms, strict=True):
            b = gate["builds"][backend][arm]
            require(row["arm"] == f"{prefix}-{source[:10]}-{arm}", "arm")
            require(
                row["source"] == b["source"] == source
                and row["tree"] == b["tree"] == gate["tree"],
                "code",
            )
            require(
                row["build"] == b["manifest"]
                and row["lib"] == b["lib"] == b["files"][f"libgafime_{backend}_v1.so"],
                "payload",
            )
            if backend == "rocm":
                require(
                    row["gpu"]
                    == b["files"][
                        "libgafime_rocm_v1.so.0.hip-amdgcn-amd-amdhsa--gfx1150"
                    ],
                    "device image",
                )
            funcs = row["functions"]
            require(set(funcs) == keys, "coverage")
            for k, f in funcs.items():
                require(
                    re.fullmatch("[0-9a-f]{64}", f["sha256"])
                    and all(type(v) is int and v > 0 for v in f["ops"].values())
                    and 0 < f["instructions"] == sum(f["ops"].values()),
                    "static tally",
                )
                require(
                    bool(
                        re.search(
                            "I"
                            + k.split("-")[0]
                            + "Lj"
                            + k.split("-")[1]
                            + "ELj"
                            + k.split("-")[2]
                            + "E",
                            f["symbol"],
                        )
                    ),
                    "template",
                )
            for older in subset[: arms.index(arm)]:
                changed = {
                    k
                    for k in keys
                    if funcs[k]["sha256"] != older["functions"][k]["sha256"]
                }
                require(changed == expected, "function scope")
            for k in sorted(expected):
                f = funcs[k]
                r = f["resources"]
                if backend == "cuda":
                    require(
                        r["STACK"] == r["LOCAL"] == 0 and r["SHARED"] == 37940,
                        "device memory",
                    )
                    require(
                        f["ops"].get("VOTE", 0) == (3 if arm == "mask" else 0),
                        "ballots",
                    )
                    regs = str(r["REG"])
                else:
                    require(
                        r["wavefront_size"] == 32
                        and r["group_segment_fixed_size"] == 47896
                        and r["vgpr_spill_count"]
                        == r["sgpr_spill_count"]
                        == r["private_segment_fixed_size"]
                        == 0,
                        "LDS or spills",
                    )
                    regs = f"{r['vgpr_count']}/{r['sgpr_count']}"
                emit(backend, arm, k, f["instructions"], regs)


def main():
    raw = gzip.decompress(
        pinned(
            "isa.json.gz",
            "8e38b320c2dc191be39c7ec8c8a64d27b35ee8d2e3ed875209f576d9ceb35aae",
        )
    )
    require(hashlib.sha256(raw).hexdigest() == RECORD, "isa.json")
    rec = json.loads(raw)
    pinned("capture.py.txt", rec["protocol"])
    gate = json.loads(
        gzip.decompress(
            pinned(
                "../mask96g1.json.gz",
                "b5770ad30d44570311b4f30f8190189eada056f6ae45e005a3bb65d7b0599eef",
            )
        )
    )
    compare(rec["rows"], gate, print)


if __name__ == "__main__":
    main()
