"""Exercise rejection on copies of CUDA study data."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as r  # noqa: E402


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cm1", type=Path, default=r.SIBLING)
    s = r.sibling(cli.parse_args().cm1)
    old = s["load"]("raw.json.xz")
    before = s["load"]("runner.json.xz")
    cm, d, runner = map(r.load, ("cm2", "dma", "runner"))
    libs = r.identity(cm, d, runner, s, old, before)
    checked = 0

    def reject(reason, fn, *args):
        nonlocal checked
        try:
            fn(*args)
        except ValueError as e:
            if str(e) != reason:
                raise
            checked += 1
            return
        raise ValueError("accepted " + reason)

    def binding(reason, public=cm, native=d, src=runner):
        reject(reason, r.identity, public, native, src, s, old, before)

    binding("summary digest", cm | {"summary": "obsolete"})
    binding("bridge", cm | {"common": {}})
    binding("harness", src=runner | {"bench.py": ""})
    binding("CM1 fixture parity", cm | {"proofs": cm["proofs"] | {"flat-mixed": {}}})
    binding("CM2 gate identity", cm | {"phases": [cm["phases"][0] | {"receipt": "0" * 64}]})
    for arm, field, label in (
        ("A", "tree", "native payload"),
        ("B", "seal", "DMA bridge"),
        ("C", "sha", "DMA bridge"),
    ):
        m = deepcopy(d["manifest"])
        m[arm][field] = "0" * 64
        binding(label, native=d | {"manifest": m})

    def phase(reason, edit, i=1):
        row = deepcopy(cm["phases"][i])
        edit(row)
        reject(reason, r.phase, row, s["ORDER"][i], s, cm, libs)

    phase("phase", lambda row: row.update(gate=None))
    phase("device", lambda row: row["gpu_after"].update(compute_cap="9.0"))
    phase("mapped library", lambda row: row["workers"][1].update(dso=libs["B"]), 2)  # placebo
    phase("worker controls", lambda row: row["workers"][0].update(controls=None), 0)
    phase("case count", lambda row: row["cells"].pop(), 0)
    phase("cell", lambda row: row["cells"].reverse())
    phase("setup", lambda row: row["cells"][0]["initial"][0].update(first_ns=0))
    phase("clock", lambda row: row["cells"][0]["blocks"][0]["ns"].pop())
    phase("clock", lambda row: row["cells"][0]["blocks"][0]["ns"].__setitem__(0, 0))
    phase("proof binding", lambda row: row["cells"][0]["blocks"].reverse())
    phase("proof binding", lambda row: row["cells"][0]["blocks"][0].update(proof="0" * 64))
    window = deepcopy(cm["guards"]["cm2at-0"])
    window[-1]["rc"] = 1
    reject("guard budget", s["guard"], window, cm["phases"][1], "cm2at-0")

    def native(reason, edit):
        batches = deepcopy(d["batches"])
        edit(batches)
        reject(reason, r.dma.validate, d | {"batches": batches}, runner)

    native("DMA guard capacity", lambda b: b[0]["guard"][0].update(compute=["other"]))
    native("DMA guard order", lambda b: b[1]["guard"][-1].update(reason="stopped"))
    native("DMA process count", lambda b: b[1]["workers"].pop())
    native("DMA probe", lambda b: b[0].update(probe="0" * 64))
    native("DMA process order", lambda b: b[0]["workers"].reverse())
    native("DMA loaded library", lambda b: b[1]["workers"][2].update(library=libs["A"]))
    native("DMA raw digest", lambda b: b[1]["workers"][0].update(sha="0" * 64))

    def mutate(reason, gate, line, col, val):
        def edit(b):
            worker = b[0 if gate else 1]["workers"][0]
            rows = worker["raw"].splitlines()
            fields = rows[line].split()
            fields[col] = val
            rows[line] = " ".join(fields)
            worker["raw"] = "\n".join(rows) + "\n"

        native(reason, edit)

    mutate("DMA expected target", True, 1, 8, "0")
    mutate("DMA constant", True, 2, 7, "80000000")  # require positive zero
    mutate("DMA reuse", True, 4, 7, "3f800000")
    mutate("DMA finite", True, 1, 9, "7fc00000")
    mutate("DMA report shape", True, 0, 5, "1")
    mutate("DMA clock", False, 0, 7, "0")
    mutate("DMA clock", False, 0, 8, "1")
    mutate("DMA schedule", False, 0, 6, "1")
    mutate("DMA schedule", False, 1, 5, "0")
    mutate("DMA post-time words", False, 19, 7, "3f800000")
    # Paired totals need the median of sums, which can differ from the sum of medians.
    sample = r.aggregate("cycle-x", [1, 10, 3, 6, 10, 1, 4, 7, 2, 2, 5, 8])
    r.need(
        sample["forward"] + sample["changed"] == 4 and sample["forward_total"] == 11, "pairing"
    )
    print(f"PASS {checked} rejection cases and adjacent-sample total control")


if __name__ == "__main__":
    main()
