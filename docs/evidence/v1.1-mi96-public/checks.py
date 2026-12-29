"""Run positive replay and semantic rejection tests on temporary in-memory copies."""

import argparse
from copy import deepcopy
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
r = importlib.import_module("replay")


def require_rejection(action, label):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("accepted " + label)


def hostile(m, a, b):
    # For proof mutations, re-bind the arm summaries so a generic stale
    # checksum cannot accidentally pass for a substantive rejection.
    checks = 0
    for label in (
        "arm",
        "fixture",
        "trigger",
        "replay",
        "order",
        "margin",
        "restore",
        "signed",
        "ABA",
        "p",
        "hidden",
        "gather",
        "tolerance",
        "slot",
        "seed",
    ):
        d = deepcopy(b)
        q = d["proof"]
        if label == "fixture":
            d["plan"][-1][1][0][3] = 29
        if label == "trigger":
            q["device-order"][1]["y"] ^= 1
        if label == "replay":
            q["device-order"][7]["replay"] = 0
        if label == "order":
            for i in (0, 2, 4, 6, 8, 10, 12, 13, 15):
                v = q["device-order"][i]["score"]
                v[1] = v[0]
        if label == "margin":
            q["device-order"][7]["hist"][0][5] += 1
        if label == "restore":
            q["device-order"][-1]["score"][0] ^= 1
        if label == "signed":
            q["aba-47"][0]["y"] = 99776492813744403
        if label == "ABA":
            q["aba-47"][1]["trials"][1]["indices"] ^= 1
        if label == "p":
            q["aba-49"][1]["trials"][1]["p"][3] ^= 1
        if label == "hidden":
            q["tie-1"][1]["trials"][0]["max"][0] -= 1
        if label == "gather":
            q["masked-null"][1]["trials"][1]["indices"] ^= 1
        if label == "tolerance":
            q["balanced"][0]["hist"][0][-1] = 4607182418800017408
        if label == "slot":
            q["slots"][0]["score"][3] ^= 1
        if label == "seed":
            q["masked-null"][1]["order"] ^= 1
        d["observed"] = dict.fromkeys(("off", "on"), r.f.hashobj(q))
        if label == "arm":
            d["observed"]["on"] = "0" * 64
        require_rejection(lambda: r.validate(d, r.LATE), label)
        checks += 1
    for label in (
        "compiler",
        "assembler",
        "recipe",
        "nvcc",
        "payload",
        "helper",
        "revision",
        "generator",
        "flags",
        "metadata",
        "failure",
        "count",
    ):
        manifest, early, late = deepcopy((m, a, b))
        on = late["pins"]["on"]
        if label == "compiler":
            on["nvcc_sha256"] = "0" * 64
        if label == "assembler":
            on["ptxas_sha256"] = "0" * 64
        if label == "recipe":
            on["recipe"].append("-DFAST=ON")
        if label == "nvcc":
            manifest["commands"]["on"]["compile"]["precision_kernels.cu"] += (
                " --use_fast_math"
            )
        if label == "payload":
            on["lib"] = on["files"][r.LIB] = late["pins"]["off"]["lib"]
        if label == "helper":
            manifest["sources"][r.LATE]["files"][r.EXTRA]["sha256"] = "0" * 64
        if label == "revision":
            late["tree"] = early["source"]
        if label == "generator":
            early["payloads"]["fold3"]["inputs"]["generate.py"] = "0" * 64
        if label == "flags":
            early["build"]["flags"].remove("-fno-fast-math")
        if label == "metadata":
            late["device"]["warp"] = 64
        if label == "failure":
            manifest["preflight"]["f96p2"]["reader"]["exit"] = 0
        if label == "count":
            manifest["gates"][r.LATE]["guard"]["process_counts"] = [0, 0]

        def reject():
            r.sources(manifest, early, late)
            r.reconstruct_previous(manifest, late)

        require_rejection(reject, label)
        checks += 1
    old = deepcopy(a)
    old["proof"]["balanced"][0]["x"] ^= 1
    require_rejection(lambda: r.stages(old, b), "cross-stage feature change")
    return checks + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", type=Path)
    parser.add_argument("--sibling", type=Path)
    args = parser.parse_args()
    m, a, b = r.read()
    reports = r.check(m, a, b)
    if args.git:
        r.git(args.git, m)
    if args.sibling:
        r.sibling(args.sibling, m, a)
    for label, report in reports.items():
        print(
            label,
            report["cases"],
            "cases",
            report["proofs"],
            "score snapshots",
            report["oracle_terms"],
            "scalar comparisons",
            report["prefixes"],
            "draw prefixes",
        )
    print("Rejected", hostile(m, a, b), "invalid controls.")
    print(
        "Offline replay passed. Git inputs",
        bool(args.git),
        "scheduling link",
        bool(args.sibling),
    )


if __name__ == "__main__":
    main()
