"""Offline, in-memory negative controls for host-correction evidence."""

from copy import deepcopy
from pathlib import Path
import runpy


def main():
    here = Path(__file__).resolve().parent
    r = runpy.run_path(str(here / "replay.py"))
    args = r["parser"]().parse_args()
    old, two, _, apis, raw = r["setup"](args)
    before = two.capsule(old)
    api = apis[r["SELECT"]]
    short = old.load(raw["selection/bench-0-0.jsonl"].splitlines()[1])
    tie = old.load(raw["selection/check.jsonl"].splitlines()[1])
    early = old.load(before["check.jsonl"].splitlines()[1])
    record = old.load(raw["selection/select4.asm.json"])
    build = old.load(raw["selection/build.json"])
    binary = build["binary"]
    count = 0

    def reject(message, func, *a):
        nonlocal count
        try:
            func(*a)
        except ValueError as exc:
            if str(exc) != message:
                raise
            count += 1
        else:
            raise AssertionError("accepted " + message)

    api.verify_case(short, "short", 0)
    api.verify_case(tie, "tie", -1)
    r["match"](early, tie)
    reject("two-column parity", r["match"], early, dict(tie, hits=[0]))
    reject("inclusive maxT", api.verify_case, dict(tie, hits=[0]), "tie", -1)
    reject(
        "host prefix capacity",
        api.verify_case,
        dict(short, prefix_pool=8 * short["rows"]),
        "short",
        0,
    )
    wrong = deepcopy(short)
    wrong["device"][16] += 4
    reject("route workspace", api.verify_case, wrong, "short", 0)
    reject(
        "missing timing", api.verify_case, dict(short, ns=short["ns"][:-1]), "short", 0
    )
    wrong = deepcopy(short)
    i, j = [i for i, t in enumerate(wrong["ns"][:18]) if t[1] in (16, 17)]
    wrong["ns"][i], wrong["ns"][j] = wrong["ns"][j], wrong["ns"][i]
    reject("order", api.verify_case, wrong, "short", 0)
    wrong = deepcopy(short)
    wrong["ns"][i][4] = 0
    reject("timing scope", api.verify_case, wrong, "short", 0)
    wrong = deepcopy(short)
    wrong["ns"][j][2] = sum(wrong["ns"][j][3:])
    reject("timing", api.verify_case, wrong, "short", 0)
    reject(
        "build digest",
        r["building"],
        "selection",
        raw["generic/build.json"],
        old,
        build,
    )
    reject(
        "guard status", old.guard, raw["guard/cm29bank5r-b-0-0.log"], "cm29bank5r-b-0-0"
    )
    site = r["correction_sites"]
    site(record, "select4", r["SELECT"], binary)
    reject("symbol binding", site, record, "inv4", r["SELECT"], binary)
    reject("symbol binding", site, record, "select4", r["SELECT"], "0" * 64)
    wrong = deepcopy(record)
    ins = next(t for t in wrong["rows"] if t[1].startswith("cmovae"))
    ins[1] = "jb 1"
    reject("correction opcodes", site, wrong, "select4", r["SELECT"], binary)
    wrong = deepcopy(record)
    wrong["rows"] = [t for t in wrong["rows"] if not t[1].startswith("div ")]
    reject("arithmetic count", site, wrong, "select4", r["SELECT"], binary)
    reject("pair launch count", r["paired"], [], "fold", "select4", 0)
    print(f"PASS {count} host-correction rejections")


if __name__ == "__main__":
    main()
