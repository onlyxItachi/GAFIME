"""Focused rejection checks on detached in-memory copies of the receipts."""

from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as r  # noqa: E402
import placement  # noqa: E402

raw, runner, asm = map(r.unpack, r.SEALS)
r.replay(raw, runner, asm)
move = placement.unpack()
placement.study(move, raw, asm)


def trial(label, path, value, target=0):
    data = [raw, runner, asm, move]
    tree = data[target] = deepcopy(data[target])
    for part in path[:-1]:
        tree = tree[part]
    tree[path[-1]] = value
    try:
        if target == 3:
            placement.study(data[3], raw, asm)
        else:
            r.replay(*data[:3])
    except ValueError as exc:
        r.need(str(exc) == label, f"unexpected failure {exc} for {label}")
        return
    raise ValueError(f"accepted {label}")


trial("probe sources", ["probe.cpp"], "", 1)
trial("assembly binding", ["E", "library"], "same", 2)
trial("payload receipt", ["gate", "manifest", "B", "files", "args"], "0" * 64)
trial("placebo", ["gate", "manifest", "F", "tree"], "0" * 40)
trial("gate and blocks", ["runs"], raw["runs"][:-1])
trial("resource guard", ["guard", "hmc29d-1", -1, "rc"], 1)
trial("block order", ["runs", 1, "sequence"], "ABCDEF")
trial("block order", ["runs", 7, "gate"], "0" * 64)
trial("launch window", ["runs", 0, "results", "E", "before", "t"], 0)
trial("missing arm", ["runs", 0, "results"], {})
gate = ["gate", "proof", "A", "lines"]
trial(
    "constant MI sign",
    [*gate, 0],
    "S 3 0 0 0 0 0 1 0 0 0 8000000000000000 8000000000000000 0",
)
trial("graph replay", [*gate, 2], "S 3 0 1 1 0 0 1 0 0 1 0 0 0")
trial("rare class", [*gate, 7], "S 3 1 0 0 1 1 1 1 0 0 0 0 0")
lines = ["runs", 0, "results", "A", "lines"]
trial("case order", [*lines, 0], "T 3 2")
trial("timing", [*lines, 0], "T 3 1" + 61 * " 0")
trial("PMU group", [*lines, 1], "C 3 1 400/7/6 400/7/7")
trial("PMU group", [*lines, 1], "C 3 1 400/7/7 400/8/8")
trial("original run bytes", [*lines, 0], "T 3 1" + 61 * " 90000")
trial("control signatures", ["gate", "signature", "old"], "0" * 64, 3)
trial("layout input", ["build", "variants", "0", "script"], "", 3)
trial("loop placement", ["build", "variants", "48", "residue"], 48, 3)
trial("layout parity", ["proof", "F", "pack_norm"], "0" * 64, 3)
trial("text jump", ["proof", "C", "entry", 1], 2, 3)
trial("external target", ["proof", "D", "displacements", 0, 2], 10, 3)
trial("FP64 layout", ["tails", "A", "loop"], 0, 3)
trial("block order", ["runs", 7, "gate"], r.GATE, 3)
print("PASS 18 cal3 and 8 placement rejection checks")
