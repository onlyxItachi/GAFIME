"""In-memory mutation tests. These do not import or run the archived harness."""

from pathlib import Path
import runpy
from statistics import median

R = runpy.run_path(str(Path(__file__).with_name("replay.py")))
raw = R["read"]("raw.json.xz")
runner = R["read"]("runner.json.xz")
parse, sha, compact = R["parse"], R["sha"], R["compact"]
base, samples = R["validate"](raw, runner)
rejected = 0


def reject(reason, fn):
    global rejected
    try:
        fn()
    except ValueError as exc:
        if reason not in str(exc):
            raise
        rejected += 1
        return
    raise RuntimeError(f"accepted mutation of {reason}")


def change(obj, path, value):
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value


def tamper(reason, name, path, value):
    # Repair inner checksums and exercise the semantic checks directly.
    current = dict(raw)
    receipt = parse(raw["summary.json"])
    if name:
        key = "rows/" + name + ".json"
        row = parse(raw[key])
        change(row, path, value)
        blob = compact(row) + b"\n"
        current[key] = blob.decode()
        receipt["files"][name + ".json"] = sha(blob)
    else:
        change(receipt, path, value)
    current["summary.json"] = compact(receipt).decode() + "\n"
    reject(reason, lambda: R["review"](current, runner, receipt))


reject("duplicate key", lambda: parse('{"a":1,"a":2}'))
reject("summary checksum", lambda: R["validate"](raw | {"summary.json": "{}"}, runner))
reject("binding checksum", lambda: R["validate"](raw | {"binding.json": "{}"}, runner))
reject("raw inventory", lambda: R["validate"](raw | {"extra": "{}"}, runner))
reject(
    "worker checksum",
    lambda: R["validate"](raw | {"rows/00-labels-A.json": "{}"}, runner),
)
reject("harness file", lambda: R["validate"](raw, runner | {"campaign.py": ""}))
reject(
    "module bytes",
    lambda: R["validate"](raw, runner | {"source/B/python/gafime/v1_adapter.py": ""}),
)

tamper("plan", None, ("plan", "roles", "X"), "B")
tamper("guard admission", None, ("guards", 0, "start", "ram"), 1)
tamper("guard resources", None, ("guards", 0, "mindisk"), 1)
tamper("guard identity", None, ("guards", 0, "rc"), 1)
tamper("binding", None, ("binding", "arms", "A", "receipt", "tree"), "0" * 40)
tamper("launcher", "00-labels-A", ("launcher", "sequence"), "BA")
tamper("worker runtime", "00-labels-A", ("common", "cpus"), [1])
tamper("worker chronology", "00-labels-A", ("finish_ns",), 1)
first = parse(raw["rows/00-labels-A.json"])
tamper("process identity", "00-labels-B", ("pid",), first["pid"])
tamper(
    "installed artifact",
    "01-labels-X",
    ("artifact", "wheel"),
    base["binding"]["arms"]["B"]["artifact"]["wheel"],
)
tamper("clock pair", "00-labels-A", ("cases", "limit0", "ns", "held", 0, 1), True)
tamper("clock pair", "00-iteration-A", ("cases", "large", "ns", "batch", 1, 0), -1)
tamper("sample count", "00-limit5-A", ("ns", "warm"), [[2, 3]])
tamper("peak RSS", "00-uncap5-A", ("through_close_peak_kib",), 10**10)
tamper(
    "lane result drift",
    "00-labels-B",
    ("cases", "limit5", "proof", "matched", "oracle", "signal"),
    False,
)
tamper(
    "lane result drift",
    "00-iteration-B",
    ("cases", "large", "proof", "scores"),
    "0" * 64,
)
tamper(
    "lane result drift",
    "00-limit5-B",
    ("proof", "alternate", "full_draws", 1),
    "0" * 64,
)
tamper("recomputed summaries", "00-uncap5-A", ("ns", "cold_compile", 0, 1), 1)
tamper(
    "recomputed summaries",
    None,
    (
        "comparison",
        "AB",
        "labels",
        "BA_order",
        "limit5",
        "wall",
        "public",
        "paired",
        "A_over_B",
        "right_faster",
    ),
    0,
)
tamper(
    "recomputed summaries",
    None,
    (
        "comparison",
        "XY",
        "iteration",
        "all",
        "large",
        "process",
        "batch",
        "median_ns",
        "X",
    ),
    1,
)
tamper(
    "recomputed summaries",
    None,
    ("comparison", "XY", "limit5", "rss_kib", "process_peak_kib", "Y", "maximum"),
    1,
)
for path, value, reason in [
    (("iteration", "proof", "tiny", "combos"), "0" * 64, "descriptor order"),
    (("labels", "proof", "limit5", "names"), "0" * 64, "physical labels"),
    (("limit5", "proof", "original", "signal"), False, "cross-lane full draws"),
]:
    ref = parse(raw["summary.json"])["reference"]
    change(ref, path, value)
    reject(reason, lambda: R["crosscheck"](ref))

# Ensure the estimator is paired and equal times do not count as wins.
fixture = {("X", i): v for i, v in enumerate((10, 40, 15, 10))}
fixture.update({("Y", i): v for i, v in enumerate((10, 20, 10, 5))})
times, ratios, wins = R["paired"](fixture, "XY")
if (
    times != {"X": 12.5, "Y": 10}
    or ratios != [1, 2, 1.5, 2]
    or median(ratios) != 1.75
    or wins != 3
):
    raise RuntimeError("paired estimator")
print(f"PASS baseline, {rejected} in-memory rejections, paired ratios and strict wins")
