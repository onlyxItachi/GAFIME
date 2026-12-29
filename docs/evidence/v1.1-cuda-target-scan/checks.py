"""Exercise evidence rejection using in-memory copies. No archived script runs."""

from copy import deepcopy
from pathlib import Path
import runpy
import struct

R = runpy.run_path(str(Path(__file__).resolve().with_name("replay.py")))
raw = R["load"]("raw.json.xz")
sources = R["load"]("runner.json.xz")
specs = R["design"]()
libs = R["identities"](raw, sources)


def reject(reason, action):
    try:
        action()
    except ValueError as exc:
        R["require"](reason in str(exc), f"wrong rejection for {reason}: {exc}")
        return
    raise RuntimeError("accepted altered " + reason)


def check_phase(reason, edit):
    r = deepcopy(raw["phases"][1])
    edit(r)
    reject(reason, lambda: R["phase"](raw, "ab0", r, libs, specs))


def check_proof(name, reason, edit):
    item = deepcopy(raw["proofs"][name])
    edit(item)
    reject(reason, lambda: R["ORACLE"]["verify"](item))


def tables():
    rows = R["validate"](raw, sources)
    parts = {}
    for name, row in sorted(rows.items()):
        stem, _, lane = name.partition(".")
        if lane in ("first", "compile"):
            group = {"first": "First report", "compile": "Handle construction"}[lane]
        elif stem.startswith("cycle-"):
            group = "Replacement with immediate report"
        elif stem.startswith("update-"):
            group = "Replacement only"
        else:
            group = "Warm report"
        parts.setdefault(group, {})[name] = row

    def ratio(x):
        return f"{x['ratio']:.3f} [{x['low']:.3f}, {x['high']:.3f}]"

    yield "# Ordered CUDA target comparison"
    yield ""
    yield "Each A and B column gives median host wall time in µs. A/B uses paired ratios."
    yield "Values above 1 favor CM1. Wins count launches with A/B above 1, before rounding."
    yield "Brackets give the smallest and largest launch ratios. The two A/A launches used"
    yield "the baseline in both processes. See the [protocol](README.md) for boundaries."
    yield ""
    yield "Setup has one observation per arm and launch. Timing rows use four paired rounds."
    yield "Cycle totals sum adjacent update and analyze calls before aggregation."
    yield ""
    for key in (
        "Warm report",
        "Replacement only",
        "Replacement with immediate report",
        "Handle construction",
        "First report",
    ):
        yield f"## {key}"
        yield ""
        yield "| Case | A (µs) | CM1 (µs) | A/B [range] | Wins | A/A [range] |"
        yield "| --- | ---: | ---: | ---: | ---: | ---: |"
        for name, row in parts[key].items():
            a = row["ab"]
            yield (
                f"| `{name}` | {a['a_us']:.2f} | {a['b_us']:.2f} | {ratio(a)} | "
                f"{a['wins']}/4 | {ratio(row['aa'])} |"
            )
        yield ""


def main():
    expected = "\n".join(tables())
    R["require"](
        expected == Path(__file__).with_name("RESULTS.md").read_text(encoding="utf-8"),
        "rendered tables",
    )
    print("PASS 121 rendered result rows")
    check_phase("mapped library", lambda r: r["workers"][1].update(dso=libs["A"]))
    check_phase("launch plan", lambda r: r.update(gate="0" * 64))
    failed = deepcopy(raw["guards"]["cm1btim-0"])
    failed[-1].update(rc=1)
    reject("guard budget", lambda: R["guard"](failed, raw["phases"][1], "cm1btim-0"))
    reject(
        "source digests",
        lambda: R["identities"](raw, sources | {"fixture.py": "print()"}),
    )
    reject(
        "payload seal",
        lambda: R["identities"](
            dict(
                raw,
                manifest=raw["manifest"]
                | {
                    "arms": dict(
                        raw["manifest"]["arms"],
                        B=raw["manifest"]["arms"]["B"] | {"sha": libs["A"]},
                    )
                },
            ),
            sources,
        ),
    )
    check_phase(
        "block binding", lambda r: r["cells"][0]["blocks"][0].update(proof="0" * 64)
    )
    check_phase("block binding", lambda r: r["cells"][0]["blocks"].reverse())
    check_phase("timer", lambda r: r["cells"][0]["blocks"][0]["ns"].pop())
    check_proof(
        "update-ulp-mixed",
        "target bytes",
        lambda p: p["replacement"].update(inputs=[p["inputs"][0], "0" * 64]),
    )
    check_proof("flat-fp64", "rank", lambda p: p["result"]["ranks"].reverse())

    def negative_zero(p):
        result = p["result"]
        result["scores"][0][0] = -0.0
        values = [v for row in result["scores"] for v in row]
        result["raw"] = R["sha"](struct.pack(f"<{len(values)}f", *values))

    check_proof("flat-fp32", "positive zero", negative_zero)

    def wrong_tie(p):
        row = bytearray.fromhex(p["result"]["pvalues"][0])
        struct.pack_into("<d", row, 8, 0.75)
        p["result"]["pvalues"][0] = row.hex()

    check_proof("joint-3", "flat MI tie", wrong_tie)

    check_proof(
        "pairs24", "candidate identity", lambda p: p["result"]["combos"].reverse()
    )
    check_proof(
        "gate-invalid-mixed",
        "filter count",
        lambda p: p["oracle"]["samples"][0].__setitem__(1, 1),
    )
    check_proof(
        "cycle-dense",
        "weak update",
        lambda p: p["result"]["alternate"].update(raw=p["result"]["raw"]),
    )

    def tie_edit(reason, change):
        q = deepcopy(raw["phases"][0]["controls"]["suite"][-1])
        change(q)
        reject(reason, lambda: R["ORACLE"]["tie_control"](q))

    def host_draw(q):
        q["tie"]["draw_hashes"][0] = q["tie"]["host_first"]

    def strict_tail(q):
        q["results"][0]["pvalues"][0] = struct.pack("<d", 0.25).hex()

    tie_edit("draw stream", host_draw)
    tie_edit("maxT decision", strict_tail)
    tie_edit("maxT tie", lambda q: q["tie"].update(counts=0))

    # Keep duration, shape and order admissible but alter one report lane's median.
    # This must fail reconstruction of the original aggregate table.
    packet = deepcopy(raw)
    for phase in packet["phases"]:
        if phase["phase"] == "ab":
            for cell in phase["cells"]:
                if cell["name"] == "flat-fp32":
                    for block in cell["blocks"]:
                        if phase["layout"][block["worker"]] == "B":
                            block["ns"] = [1] * len(block["ns"])
    reject("original summary bytes", lambda: R["compare"](packet, sources, specs))
    print("PASS 19 independent in-memory rejection cases")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--render"]:
        print("\n".join(tables()), end="")
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("Use checks.py [--render]")
