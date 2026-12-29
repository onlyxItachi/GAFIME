"""Small rejection controls for the offline resource comparison."""

import copy
import gzip
import json
import runpy
from pathlib import Path

p = Path(__file__).resolve().parent
m = runpy.run_path(str(p / "verify.py"))
x = json.loads(gzip.decompress((p / "isa.json.gz").read_bytes()))
b = json.loads(gzip.decompress((p.parent / "mask96g1.json.gz").read_bytes()))
records = x["rows"]


def try_check(rows):
    m["compare"](rows, b, lambda *_: None)


try_check(records)
for key, field, val in [
    ((0,), "build", records[1]["build"]),
    ((2,), "lib", records[0]["lib"]),
    ((5,), "gpu", records[4]["gpu"]),
    ((1, "functions", "fff-0-64"), "sha256", "1" * 64),
    (
        (2, "functions", "fdd-0-96"),
        "sha256",
        records[1]["functions"]["fdd-0-96"]["sha256"],
    ),
    ((4, "functions", "fdd-4-96"), "instructions", 1),
    ((5, "functions", "fdd-5-96", "resources"), "vgpr_spill_count", 1),
    ((5, "functions", "fdd-1-96", "resources"), "wavefront_size", 64),
]:
    altered = copy.deepcopy(records)
    obj = altered
    for k in key:
        obj = obj[k]
    obj[field] = val
    try:
        try_check(altered)
    except ValueError:
        continue
    raise ValueError(("accepted mutation", key, field))
print("Eight altered records rejected")
