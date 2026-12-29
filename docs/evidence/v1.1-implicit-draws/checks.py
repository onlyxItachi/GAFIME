"""Reject semantically altered in-memory receipts after validating the original seals."""

from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
R = runpy.run_path(str(ROOT / "replay.py"))
T = runpy.run_path(str(ROOT / "tables.py"))
need = R["need"]


def reject(expected, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if str(exc) != expected:
            raise
    else:
        raise AssertionError("accepted change in " + expected)


def oracle():
    # Deliberately synthetic statistics only. No substitutions in real receipts.
    need(T["p95"](list(range(1, 21))) == 19, "nearest rank")
    need(T["median"]([1, 2, 4, 5]) == 3, "even median")

    def mock(left=100, right=80, aa=100, cpu=80, spike=False):
        result = {}
        for phase in R["TRIALS"]:
            a, b, c = (aa, 100, 100) if phase.startswith("aa") else (left, right, cpu)
            xs = [[a, a]] * 9
            ys = [[b, c]] * 8 + [[180 if spike and phase.startswith("ab") else b, c]]
            result[phase] = {
                "runs": {"case": [[i % 2, 5000, xs, ys] for i in range(6)]}
            }
        return T["stat"](result, "case")

    need(
        mock()["ratio"] == Fraction(5, 4) and mock()["result"] == "gain",
        "consistent shift",
    )
    need(mock(left=80, right=100, cpu=100)["result"] == "loss", "adverse shift")
    need(mock(aa=130)["result"] == "unclear", "comparator drift")
    need(mock(cpu=120)["result"] == "unclear", "CPU disagreement")
    need(mock(spike=True)["alert"] and not mock()["alert"], "tail screen")


def main():
    records, guards, pin = R["read"]()
    R["verify"](records, guards, pin)
    oracle()
    total = 0
    for be in R["BACKENDS"]:
        a, b = R["FIRST"], R["REPEAT"]
        gate = records[a][be]["gate"]
        bad = deepcopy(gate)
        bad["payloads"][pin["candidate"]]["files"]["build.ninja"] = "0" * 64
        reject("GQ checksum list", R["build"], bad, pin, be)
        total += 1
        name = "complete-mixed"
        cells = [
            (
                a,
                "gate",
                ("proof", "mixedfamily-fp32", "input", 2),
                1,
                "shuffle sequence",
            ),
            (a, "gate", ("proof", "tie-mixed", "input", 0), 1, "tie inputs"),
            (a, "gate", ("proof", "tie-mixed", "selected"), 3, "maxT family"),
            (a, "gate", ("proof", "singleton-fp64", "rejections"), 0, "proof coverage"),
            (a, "gate", ("proof", "tie-fp64", "max", 0), 0, "inclusive corrected maxT"),
            (
                a,
                "gate",
                ("proof", "tie-fp32", "other_p", 0),
                0,
                "inclusive corrected maxT",
            ),
            (
                a,
                "gate",
                ("proof", "narrow-fp32", "p", 2),
                1,
                "inclusive corrected maxT",
            ),
            (a, "ab0", ("arms", 1), pin["baselines"][be], "arm order"),
            (a, "aa0", ("arms", 1), pin["candidate"], "arm order"),
            (a, "ab1", ("build", "elf"), "0" * 64, "build drift"),
            (b, "ab1", ("hardware", "runtime"), 0, "hardware"),
            (b, "ab1", ("source", "tail.py"), "0" * 64, "follow-up protocol"),
            (b, "ab3", ("gate_sha256",), "0" * 64, "gate identity"),
            (b, "aa1", ("schedule", 0, 1, "case", 8), 7, "fixed schedule"),
            (b, "ab1", ("proof", name), "0" * 64, "timed preflight"),
            (b, "ab0", ("runs", name), [], "round count"),
            (b, "ab2", ("runs", name, 1, 0), 2, "paired block"),
            (b, "ab2", ("runs", name, 2, 3), [], "paired block"),
            (b, "ab3", ("runs", name, 2, 3, 1, 0), 0, "clock samples"),
            (b, "ab3", ("runs", name, 3, 2, 1, 1), -1, "clock samples"),
            (b, "aa0", ("runs", name, 3, 1), 1, "paired clock"),
        ]
        for stage, phase, path, value, error in cells:
            altered = deepcopy(records[stage][be][phase])
            obj = altered
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            reject(
                error,
                R["trial"],
                stage,
                be,
                phase,
                altered,
                gate,
                guards[stage][be][phase],
                pin,
            )
            total += 1
        guard = dict(guards[b][be]["aa0"], foreground_compute=2)
        reject(
            "guard boundary",
            R["trial"],
            b,
            be,
            "aa0",
            records[b][be]["aa0"],
            gate,
            guard,
            pin,
        )
        total += 1
    print(
        total,
        "altered records rejected. Synthetic median, order-independent rank and tail controls passed.",
    )


if __name__ == "__main__":
    main()
