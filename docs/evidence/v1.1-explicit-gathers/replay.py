"""Exact, offline maxT decisions for four-row explicit target schedules."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

Y = (-3, -1, 1, 3)
AXES = ((-1, -1, 1, 1), (-1, 1, -1, 1))
DRAWS = ("0123", "0213", "0321", "1122", "2121", "0233", "2222", "0124")
PLANS = {
    "bijections": [1, 2, 0],
    "miss": [3],
    "extra": [5],
    "mixed": [3, 1, 4, 2, 3, 0, 6],
    "reject": [3, 1, 7],
    "recover": [2, 0, 1],
    "repeat": [4, 0, 3],
}
RAW = {
    "before": "bdc0b92ff61741f2321bb6c7d392ca016b018896d2029bcce2eaaf7578876b97",
    "after": "b371980d95ecab4bfec1d3578ed54d5b1bbacc4c3daf02386d2a6c0fe886baa5",
    "control": "18139e618708e63809da7c57e2d2456762e8b5047e7839d436033cd8d1a0623f",
}


def strength(draw, old):
    y = [Y[int(k)] for k in DRAWS[draw]]
    # Both X columns sum to zero and have sum of squares four.
    # Compare |r| via r² with integers. A flat target gives score zero.
    d = 80 if old else 4 * sum(v * v for v in y) - sum(y) ** 2
    return [
        Fraction(sum(a * b for a, b in zip(x, y, strict=True)) ** 2, d) if d else 0
        for x in AXES
    ]


def table(draws, old):
    if 7 in draws:
        return "-99,-99,-99,-99"
    maxima = [max(strength(d, old)) for d in draws]
    values = []
    for score in strength(0, False):
        p = Fraction(1 + sum(m >= score for m in maxima), 1 + len(draws))
        # All counts here are exactly representable as short binary fractions.
        values.extend([f"{float(p):g}"] * 2)
    return ",".join(values)


def verify(arm, payload):
    control = arm == "control"
    profiles = ["fp32", "mixed", "fp64"]
    if not control:
        profiles.insert(0, "legacy")
    header = (
        "backend=3 device=0 driver=71726434 runtime=71726434"
        if control
        else "backend=2 device=0 driver=13050 runtime=13050"
    )
    rows = [header]
    failures = 0
    for profile, mode, (name, draws) in product(profiles, "EG", PLANS.items()):
        expected = table(draws, False)
        actual = table(draws, arm == "before")
        ok = actual == expected
        failures += int(not ok)
        rows.append(
            f"{profile} {mode} {name} rc={-1 if 7 in draws else 0} "
            f"actual={actual} expected={expected} {'PASS' if ok else 'FAIL'}"
        )
    rows.append(f"schedule mismatches={failures}")
    if ("\n".join(rows) + "\n").encode() != payload or sha256(
        payload
    ).hexdigest() != RAW[arm]:
        raise ValueError(f"{arm} schedule or recorded bytes differ")
    return failures, len(rows) - 2


if __name__ == "__main__":
    for arm in RAW:
        data = Path(__file__).with_name(f"{arm}.txt").read_bytes()
        failures, n = verify(arm, data)
        print(f"{arm} mismatches against fresh moments {failures}/{n}")
