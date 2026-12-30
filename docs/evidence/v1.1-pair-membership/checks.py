"""Mutate in-memory copies, including worker edits with repaired inner digests."""

from copy import deepcopy
from pathlib import Path
import runpy

r = runpy.run_path(str(Path(__file__).with_name("replay.py")))
raw, runner = r["archive"]("raw.json.xz"), r["archive"]("runner.json.xz")
s, derived = r["validate"](raw, runner)
# Keep the headline table's wall and CPU columns aligned with the raw workers.
text = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
for case, clocks in derived["comparisons"].items():
    wall, cpu = clocks["wall"]["warm"], clocks["process"]["warm"]
    cells = [
        case,
        str(derived["opportunity_model"][case]["membership_cap"]),
        *(f"{wall['median_ns'][arm] / 1e6:.3f}" for arm in "AB"),
        f"{wall['paired']:.4f}",
        f"{cpu['paired']:.4f}",
        f"{wall['right_faster']}/8",
    ]
    if "| " + " | ".join(cells) + " |" not in text:
        raise RuntimeError("headline table drift " + case)

total = 0


def reject(reason, fn):
    global total
    try:
        fn()
    except ValueError as exc:
        if reason not in str(exc):
            raise
        total += 1
        return
    raise RuntimeError("accepted mutation of " + reason)


def change(obj, path, value):
    *head, key = path.split(".")
    for part in head:
        obj = obj[int(part) if isinstance(obj, list) else part]
    obj[int(key) if isinstance(obj, list) else key] = value


def alter(reason, file, path, value):
    rows = raw.copy()
    summary = deepcopy(s)
    if file:
        key = "rows/" + file + ".json"
        row = r["parse"](raw[key])
        change(row, path, value)
        rows[key] = r["packed"](row)
        summary["files"][file + ".json"] = r["digest"](rows[key])
    else:
        change(summary, path, value)
    rows["summary.json"] = r["packed"](summary)
    reject(reason, lambda: r["review"](rows, runner, summary))


def model(reason, path, value):
    proof = deepcopy(s["proof"])
    change(proof, path, value)
    reject(reason, lambda: r["oracle"](proof, s["plan"]))


reject("summary checksum", lambda: r["validate"](raw | {"summary.json": "{}"}, runner))
reject("identity checksums", lambda: r["validate"](raw | {"arms.json": "{}"}, runner))
reject("raw checksum", lambda: r["validate"](raw | {"rows/02-A.json": "{}"}, runner))
reject("manifest or diff", lambda: r["validate"](raw, runner | {"change.patch": ""}))
reject("measured source", lambda: r["validate"](raw, runner | {"worker.py": ""}))
reject(
    "controller receipt", lambda: r["validate"](raw | {"controller.log": ""}, runner)
)
alter("guard status", None, "guards.1.rc", 1)
alter("guard limits", None, "guards.0.minram", 0)
alter("summary identities", None, "spec.sources.B.0", "0" * 40)
alter("processes or proof", None, "processes.0.peak_kib", 1)
alter("worker chronology", "00-A", "finish_ns", 1)
alter(
    "worker identity",
    "04-X",
    "identity.wheel",
    s["binding"]["wheels"]["B"]["artifact"]["wheel"],
)
alter(
    "worker PID",
    "00-B",
    "identity.pid",
    r["parse"](raw["rows/00-A.json"])["identity"]["pid"],
)
alter("phase identity", "02-A", "role", "X")
alter("case order", "02-B", "cases.0.name", "joint")
alter("validation agreement", "00-B", "cases.0.proof.changed.report", "0" * 64)
alter("timed proof", "02-A", "cases.0.proof.original.projected", "0" * 64)
alter("clock pairs", "02-B", "cases.0.ns.warm", [[1, 1]])
alter("clock pairs", "02-B", "cases.0.ns.next.0.1", False)
alter("comparison", "02-B", "cases.0.ns.first.0.0", 1)
alter("comparison", None, "comparison.AB.BA_order.mi.process.warm.right_faster", 90)
alter("comparison", None, "comparison.XY.all.joint.wall.update.paired", 0)
model("capacity", "last-slot.oracle.capacity.slots", 0)
model("opportunities", "fallback.oracle.opportunities", 345)
model("directed pool", "outside.oracle.directed.0.0", 0)
model("matched IDs", "outside.oracle.trace", "0" * 64)
model("maxT decision", "joint.proof.original.decision", False)
model("mixed-missing-joint", "mixed-missing-joint.oracle.directed.0.0", 0)
model("rank", "rank.oracle.hits.0.0", 26)

model("opportunities", "fallback.oracle.repeat", 344)
model("opportunities", "rank-value.oracle.distinct", 0)
model("directed pool", "prefix.oracle.directed.0.0", 4096)
model("capacity", "fixed.oracle.capacity.order_only", True)
model("capacity", "mi-value.oracle.capacity.stride", 9)
model("capacity", "fallback-fp32.oracle.capacity.stride", 9)
model("capacity", "outside.oracle.capacity.slots", 4096)
model("rank-value", "rank-value.oracle.hits.0.0", 26)

# Pair first. A tie cannot count as a win.
fixture = {
    (i, a, "x", "w"): v
    for i, pair in enumerate([(9, 9), (18, 2)])
    for a, v in zip("AB", pair)
}
check = r["paired"](fixture, "x", "w", "AB", [0, 1])
if check["paired"] != 5 or check["right_faster"] != 1:
    raise RuntimeError("paired estimator")
print(f"PASS {total} rejection tests, strict wins and within-pair estimator")
