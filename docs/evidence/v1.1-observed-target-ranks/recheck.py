"""Verify recorded Core ranks and installed comparisons offline, without a build."""
import json
import lzma
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
probe = runpy.run_path(str(root / "rank72.py"))
require, digest = probe["require"], probe["digest"]
raw = (root / "traces.json.xz").read_bytes()
require(digest(raw) == "ef04a5febed665394c2eb9349a24fbcf4700a7f0240de962d96b91c8b5d5d60e", "unexpected archive")
data = json.loads(lzma.decompress(raw))
report = json.loads((root / "report.json").read_bytes())
for name in ("rank72.py", "rank72.rs", "inst69.py", "inst72.py"):
    require(digest((root / name).read_bytes()) == data["runners"][name], name)
require(report["runner_sha256"] == data["runners"]["rank72.py"], "native runner")
require(report["probe_sha256"] == data["runners"]["rank72.rs"], "native hooks")

tables = []
for arm, pin in probe["PINS"].items():
    record = report[arm]
    require(tuple(record[k] for k in ("commit", "tree", "kernel_sha256")) == pin, arm)
    trace = data["native"][arm].encode("ascii")
    require(digest(trace) == record["trace_sha256"], arm)
    outputs, overlap = probe["check"](arm, trace)
    require(overlap == record["overlapping_cases"], (arm, "overlap"))
    require(report["count_order"] == list(probe["COUNTS"]), "counter labels")
    require(record["calls_per_case"] == {
        k: probe["expected"](arm, k) for k in probe["RECIPES"] + probe["CASES"]
    }, "published counts")
    tables.append(outputs)
require(tables[0] == tables[1] and len(tables[0]) == report["matched_calls"] == 138,
        "typed outputs")
payload = json.dumps(list(tables[0].values()), separators=(",", ":")).encode()
require(digest(payload) == report["result_sha256"], "typed output digest")

a, b = data["wheels"]["A"], data["wheels"]["B"]
require(a["commit"] == "7b556406f06b8905f00d3582d712fdaa54910050", "reference wheel")
require(b["commit"] == report["B"]["commit"] and b["tree"] == report["B"]["tree"], "test wheel")
require(a["reports"] == b["reports"], "installed stdout")
for name, width in (("inst69.py", 14), ("inst72.py", 11)):
    panels = json.loads(a["reports"][name])
    require(set(panels) == {"fp32", "mixed", "fp64"}, name)
    require(all(len(panel) == width for panel in panels.values()), name)
    cases = [case for panel in panels.values() for case in panel.values()]
    if name == "inst69.py":
        require(all(len(c["outputs"]) == len(c["checks"]) == 2 for c in cases), name)
        rows = [row for c in cases for row in c["checks"]]
        totals = [sum(x[i] for x in rows) for i in range(3)]
        require(len(rows) == 84 and totals == [642, 306, 306], totals)
    else:
        require(all(len(c["outputs"]) == 4 for c in cases), name)
        totals = [sum(4 * c["checks"][i] for c in cases) for i in range(2)]
        require(totals == [1008, 312], totals)
    print(name, digest(a["reports"][name].encode()), totals)
print("Matched 138 instrumented comparisons and both installed transcripts.")
