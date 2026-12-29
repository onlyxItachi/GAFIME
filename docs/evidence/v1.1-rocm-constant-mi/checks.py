"""Exercise evidence rejection using in-memory copies. No archived script runs."""

from copy import deepcopy
from pathlib import Path
import runpy
import struct

R = runpy.run_path(str(Path(__file__).resolve().with_name("replay.py")))
raw = R["load"]("raw.json.xz")
sources = R["load"]("runner.json.xz")
specs = R["design"]()
tag = "hm3a"
libs = R["identities"](tag, raw, sources)


def reject(reason, action):
    try:
        action()
    except ValueError as exc:
        R["require"](reason in str(exc), f"wrong rejection for {reason}: {exc}")
        return
    raise RuntimeError("accepted altered " + reason)


def check_phase(reason, edit):
    r = deepcopy(raw["studies"][tag]["phases"][1])
    edit(r)
    reject(reason, lambda: R["phase"](raw, tag, "ab0", r, libs, specs))


def check_proof(name, reason, edit):
    item = deepcopy(raw["proofs"][name])
    edit(item)
    reject(reason, lambda: R["ORACLE"]["verify"](item))


def verify_tables():
    def ratio(x):
        return f"{x['ratio']:.3f} [{x['low']:.3f}, {x['high']:.3f}]"

    expected = {}
    for study, rows in R["validate"](raw, sources).items():
        for name, row in rows.items():
            a = row["ab"]
            expected[study, name] = [
                f"{a['a_us']:.2f}",
                f"{a['b_us']:.2f}",
                ratio(a),
                f"{a['wins']}/4",
                ratio(row["aa"]),
            ]
    study = None
    for line in (
        Path(__file__).with_name("RESULTS.md").read_text(encoding="utf-8").splitlines()
    ):
        if line.startswith("## HM"):
            study = {"HM2": "hm2b", "HM3": "hm3a"}[line.split()[1]]
        if line.startswith("| " + chr(96)):
            key, *nums = [field.strip() for field in line.split("|")[1:-1]]
            R["require"](
                expected.pop((study, key.strip(chr(96))), None) == nums,
                "rendered table",
            )
    R["require"](not expected, "missing table rows")


def main():
    verify_tables()
    print("PASS 70 rendered result rows")
    check_phase("mapped library", lambda r: r["workers"][1].update(dso=libs["A"]))
    check_phase("launch plan", lambda r: r.update(gate="0" * 64))
    check_phase("guard budget", lambda r: r["guard"][-1].update(rc=1))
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

    # Keep duration, shape and order admissible but alter one report lane's median.
    # This must fail reconstruction of the original aggregate table.
    packet = deepcopy(raw)
    for phase in packet["studies"][tag]["phases"]:
        if phase["phase"] == "ab":
            for cell in phase["cells"]:
                if cell["name"] == "flat-fp32":
                    for block in cell["blocks"]:
                        if phase["layout"][block["worker"]] == "B":
                            block["ns"] = [1] * len(block["ns"])
    reject("original summary bytes", lambda: R["compare"](packet, sources, tag, specs))
    print("PASS 11 independent in-memory rejection cases")


if __name__ == "__main__":
    main()
