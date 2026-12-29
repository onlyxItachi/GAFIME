"""In-memory rejection tests for the extended topology and 12-arm study."""

import argparse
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
    here = Path(__file__).resolve().parent
    cli = argparse.ArgumentParser()
    cli.add_argument("--shared", type=Path, default=here.parent)
    gate = runpy.run_path(str(here / "replay.py"))
    shared, api, orig, raw = gate["setup"](cli.parse_args().shared)
    baseline = shared.TRIALS["final"][0][:10] + "/check.jsonl"
    original = shared.load(orig[baseline].splitlines()[1])
    tie = shared.load(raw["check.jsonl"].splitlines()[1])
    short = shared.load(raw["bench-0-0.jsonl"].splitlines()[1])
    match = gate["proof_matches"]
    check = gate["tree_check"]
    streams = gate["streams"]()
    check(streams)
    reject("thread count", check, streams[:-1])
    swapped = streams.copy()
    swapped[0], swapped[31] = swapped[31], swapped[0]
    reject("warp contributions", check, swapped)
    reorder = streams.copy()
    reorder[31] = reorder[31][::-1]
    reject("warp contributions", check, reorder)
    match(original, tie)
    wrong = deepcopy(tie)
    wrong["device"][11] += 4
    reject("equivalent device bytes", match, original, wrong)
    wrong = dict(tie, hits=[0])
    reject("historical control mismatch", match, original, wrong)
    api.verify_case(tie, "tie", -1)
    api.verify_case(short, "short", 0)
    reject("inclusive maxT", api.verify_case, wrong, "tie", -1)
    bad = deepcopy(short)
    bad["device"][10] += 4
    reject("route workspace", api.verify_case, bad, "short", 0)
    bad = deepcopy(short)
    i, j = [i for i, t in enumerate(bad["ns"][:12]) if t[1] in (10, 11)]
    bad["ns"][i], bad["ns"][j] = bad["ns"][j], bad["ns"][i]
    reject("order", api.verify_case, bad, "short", 0)
    bad = deepcopy(short)
    bad["ns"][i][4] = 0
    reject("timing scope", api.verify_case, bad, "short", 0)
    bad = deepcopy(short)
    bad["ns"][j][2] = bad["ns"][j][3] + bad["ns"][j][4]
    reject("timing", api.verify_case, bad, "short", 0)
    reject(
        "missing timing", api.verify_case, dict(short, ns=short["ns"][:-1]), "short", 0
    )
    print("PASS 11 two-column in-memory rejections")


if __name__ == "__main__":
    main()
