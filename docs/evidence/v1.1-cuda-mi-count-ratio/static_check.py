"""Cross-check standalone and static receipts with the two payload identities."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(HERE / "verify.py"))
pins, require = AUDIT["PINS"], AUDIT["require"]
device = json.loads((HERE / "device.json").read_bytes())
inputs = dict(reversed(entry.split("  ", 1)) for entry in device["inputs"].splitlines())
for name in ("cmd", "compile", "commit"):
    require(sha256(device[name].encode()).hexdigest() == inputs[name], name)
for key in ("source", "tree"):
    require(pins[key] in device["commit"].splitlines(), key)
require(device["receipts"].splitlines() == [
    "device,NVIDIA GeForce RTX 4060 Laptop GPU,sm_89",
    "checked,791511,bare_disagreements,204813,split_disagreements,84553",
], "device probe")
require(device["memlog"].splitlines()[-1] == "========= ERROR SUMMARY: 0 errors", "memcheck")
for arm in ("off", "on"):
    info = device[arm]
    for name in ("source", "tree", "archive"):
        require(info[name] == pins[name], (arm, name))
    require(info["build"] == pins[arm]["build"] and
            info["files"]["libgafime_cuda_v1.so"] == pins[arm]["lib"], arm)
for tool in ("nvcc_sha256", "ptxas_sha256"):
    require(device["off"][tool] == device["on"][tool], tool)
with (HERE / "functions.csv").open() as inp:
    rows = list(csv.DictReader(inp))
require(len(rows) == len({r["symbol"] for r in rows}) == 93, "function census")
census = Counter()
for r in rows:
    is_mi = "mutual_info_kernel" in r["symbol"] and "launch" not in r["symbol"]
    require(is_mi == bool(r["template"]), r["symbol"])
    census["MI"] += int(is_mi)
    for key in ("reg", "shared", "local", "stack"):
        require(int(r["off_" + key]) == int(r["on_" + key]), key)
    for tag in ("off", "on"):
        require(AUDIT["is_digest"](r[tag + "_sha256"]), tag)
    diff = r["off_sha256"] != r["on_sha256"]
    if diff:
        require(is_mi and ", double, double," in r["template"], r["symbol"])
        census["changed"] += 1
    counts = ("static", "rcp64h", "dfma") if is_mi else ("static",)
    for key, delta in zip(counts, (40, 2, 10)):
        require(int(r["off_" + key]) - int(r["on_" + key]) == delta * diff, key)
require(census == {"MI": 33, "changed": 18}, census)
print("Standalone and sanitizer receipts agree with the recorded checks.")
print(len(rows), "linked functions,", census["MI"], "MI,", census["changed"], "changed")
