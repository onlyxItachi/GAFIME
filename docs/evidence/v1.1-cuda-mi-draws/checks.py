"""Targeted rejections against copies in memory. No CUDA or GAFIME imports."""

from copy import deepcopy
from pathlib import Path
import runpy


def reject(reason, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        if str(exc) != reason:
            raise
    else:
        raise AssertionError("accepted " + reason)


def main():
    gate = runpy.run_path(str(Path(__file__).resolve().with_name("replay.py")))
    api = gate["oracle"]()
    records = gate["capsule"]()
    final = gate["TRIALS"]["final"][0][:10] + "/"
    load = gate["load"]
    approved = [load(x) for x in records[final + "check.jsonl"].splitlines()]
    tie = approved[1]
    short = load(records[final + "bench-0-0.jsonl"].splitlines()[1])
    api.verify_case(tie, "tie", -1)
    api.verify_case(short, "short", 0)
    reject("duplicate JSON key", load, b'{"p":1,"p":1}')
    reject("inclusive maxT", api.verify_case, {**tie, "hits": [0]}, "tie", -1)
    reject(
        "inclusive maxT", api.verify_case, {**tie, "p": ["3fd0000000000000"]}, "tie", -1
    )
    reject(
        "score domain", api.verify_case, {**tie, "p": ["8000000000000000"]}, "tie", -1
    )
    maximum = tie["maxima"].copy()
    maximum[0] = tie["null"][0]
    reject("full null maximum", api.verify_case, {**tie, "maxima": maximum}, "tie", -1)
    distorted = deepcopy(tie)
    distorted["input_fnv64"][3] = "0" * 16
    reject("shuffle bits", api.verify_case, distorted, "tie", -1)
    reject("pool", api.verify_case, {**short, "all_pinned": 0}, "short", 0)
    reject(
        "route workspace", api.verify_case, {**short, "device": [0] * 10}, "short", 0
    )
    reject(
        "host oracle or timer",
        api.verify_case,
        {**short, "max_error": 2.01e-13},
        "short",
        0,
    )
    reject(
        "missing timing", api.verify_case, {**short, "ns": short["ns"][:-1]}, "short", 0
    )
    corrupt = deepcopy(short)
    corrupt["ns"][0], corrupt["ns"][1] = corrupt["ns"][1], corrupt["ns"][0]
    reject("order", api.verify_case, corrupt, "short", 0)
    bad = deepcopy(short)
    bad["ns"][0][3] = 1
    reject("timing scope", api.verify_case, bad, "short", 0)
    bad = deepcopy(short)
    bad["ns"][2][2] = bad["ns"][2][3] + bad["ns"][2][4]
    reject("timing", api.verify_case, bad, "short", 0)
    failed = records["guard/cm29bank2-gate.log"]
    reject("guard status", gate["guard"], failed, "cm29bank2-gate")
    job = "cm29bank3-gate"
    log = records["guard/" + job + ".log"]
    reject(
        "resource guard",
        gate["guard"],
        log.replace(b"'compute': []", b"'compute': [1]"),
        job,
    )
    raw = records[final + "check.jsonl"]
    meta = load(records[final + "check.json"])
    lines = gate["guard"](log, job)[2]
    reject(
        "raw receipt",
        gate["validate_trace"],
        api,
        lines,
        meta,
        raw + b" ",
        "check",
        (),
        meta["build"],
    )
    reject(
        "run identity",
        gate["validate_trace"],
        api,
        lines,
        meta,
        raw,
        "check",
        (),
        "0" * 64,
    )
    build = load(records[final + "build.json"])
    reject("fixture hash", gate["fixture"], build, lambda key: records[key] + b"\n")
    print("PASS 18 in-memory rejections")


if __name__ == "__main__":
    main()
