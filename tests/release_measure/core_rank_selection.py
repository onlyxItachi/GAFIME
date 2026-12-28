"""Installed Core Spearman selection witnesses. No timing or quality claim.

Run python -IB core_rank_selection.py SOURCE WHEEL [--expect ordered|grouped]
or --self-test for the small integer-oracle checks alone. SOURCE is the
build's recorded commit. The sibling driver checks installed wheel bytes.

At 524291 rows compare i, i//2 and a constant against y=i//2. Then replace
the last two columns with one deliberately draw-correlated predictor. This
is an arithmetic stress test, not an effect estimate. Each profile exercises
fresh eager and compiled reports plus an independent no-significance plan.
Exact triples are (xx,yy,xy) on doubled centered ranks. Exact decisions use
integer ratios. Typed decisions use the public scores, including clamping.
The observed pattern is not evidence of which ISA or source path executed.
"""

import argparse
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys

import numpy as np


DRIVER = "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f"
N, SEED, SWAP = 524291, 7, [13731, 109852]
PREFIXES = ((1, 0.5), (20, 0.05))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def paired(y):
    # The last of the original odd-length vector's groups is a singleton.
    n = len(y)
    z = y.astype(np.int64)
    return 4 * z + 1 - (n - 1) - (z == n // 2)


def moments(x, y):
    # All ranks are bounded by n-1 in magnitude, even before cancellation.
    require(len(x) * (len(x) - 1) ** 2 < 2**63, "int64 bound")
    return int(x @ x), int(y @ y), int(x @ y)


def strength(triple):
    xx, yy, xy = triple
    return Fraction(xy * xy, xx * yy)


def geometry(scores, triples):
    # Coarse sanity check only. Neither decision comparison uses a tolerance.
    for value, (a, b, c) in zip(scores, triples, strict=True):
        require(abs(value - c / math.sqrt(a * b)) < 2e-10, "score geometry")


def self_test():
    def counted(v):
        return np.array(
            [sum(2 * (b < a) + int(b == a) for b in v) - len(v) for a in v],
            dtype=np.int64,
        )

    for n in (3, 9, 17):
        i = np.arange(n, dtype=np.int64)
        x, y = 2 * i - (n - 1), i // 2
        xx = n * (n * n - 1) // 3
        yy = xx - 2 * (n // 2)
        require(moments(x, paired(y)) == (xx, yy, yy), "pair geometry")
        for z in (y, np.roll(y[::-1], 2)):
            require(np.array_equal(paired(z), counted(z)), "midranks")
    # Two scores indistinguishable after conversion to float.
    d = 2**55
    require(strength((d, d, d - 1)) < strength((d, d, d)), "exact comparison")
    xx = N * (N * N - 1) // 3
    yy = xx - 2 * (N // 2)
    require(
        strength((xx, yy, yy)) < strength((yy, yy, yy - 256**2)) < 1,
        "strict ideal draw zero hit",
    )


def measure(driver, profile, expect):
    from gafime import ComputeBudget, EngineConfig, GafimeEngine

    dtype = np.float32 if profile == "mixed" else np.float64
    i = np.arange(N, dtype=dtype)
    y = i // 2
    config = EngineConfig(
        backend="core",
        precision=profile,
        metric_names=("spearman",),
        num_repeats=1,
        random_seed=SEED,
        permutation_tests=0,
        significance_top_n=1,
        budget=ComputeBudget(
            max_comb_size=1,
            max_combinations_per_k=3,
            top_features_for_higher_k=0,
            keep_in_vram=False,
        ),
    )

    def read(report, cfg, width):
        table = driver["snapshot"](report, cfg, width, "fixed")
        scores = tuple(float(v) for v in table[:, 0])
        view = report.interactions
        require(
            len(view) == width and list(view.native_handle.metric_ids) == [2], "family"
        )
        for k, row in enumerate(view):
            require(
                row.combo == (k,)
                and row.candidate_id == f"interaction:{k}"
                and row.metrics == {"spearman": scores[k]},
                "candidate",
            )
        # A named top_k is signed. The default ranking and maxT use magnitude.
        for metric, key in (("spearman", float), (None, abs)):
            order = sorted(range(width), key=lambda k: -key(scores[k]))
            for limit in (1, width):
                require(
                    [r.combo[0] for r in view.top_k(limit, metric)] == order[:limit],
                    "top_k",
                )
        require(
            not report.stability
            and len(report.permutations) == bool(cfg.permutation_tests),
            "significance count",
        )
        result = dict(
            scores=[s.hex() for s in scores], top=view.top_k(1, "spearman")[0].combo[0]
        )
        if cfg.permutation_tests:
            row = report.permutations[0]
            require(
                list(view.native_handle.significance_rows()) == [0]
                and row.combo == (0,)
                and row.candidate_id == "interaction:0"
                and set(row.p_values) == {"spearman"},
                "shortlist",
            )
            result.update(
                p=row.p_values["spearman"].hex(), signal=report.decision.signal_detected
            )
        return result

    def fresh(x, cfg):
        eager = read(GafimeEngine(cfg).analyze(x, y), cfg, x.shape[1])
        plan = GafimeEngine(cfg).compile(x, y)
        try:
            compiled = read(plan.analyze(), cfg, x.shape[1])
        finally:
            plan.close()
        require(compiled == eager, "eager vs compiled")
        return eager

    u = 2 * np.arange(N, dtype=np.int64) - (N - 1)
    v = paired(y)
    xx = N * (N * N - 1) // 3
    yy = xx - 2 * (N // 2)
    top_exact = [moments(u, v), moments(v, v), (0, yy, 0)]
    require(
        top_exact[:2] == [(xx, yy, yy), (yy, yy, yy)]
        and strength(top_exact[0]) < strength(top_exact[1]),
        "strict ideal order",
    )
    top = fresh(np.column_stack((i, y, np.zeros_like(y))), config)
    observed, perfect, constant = map(float.fromhex, top["scores"])
    require(perfect == 1 and constant == 0 and 1 - 6e-12 < observed <= 1, "top witness")
    pattern = "ordered" if observed == 1 else "grouped"
    require(
        top["top"] == int(observed < 1) and expect in (None, pattern), "top pattern"
    )

    draw0 = driver["shuffled"](y, 0, SEED)
    require(draw0[SWAP].tolist() == [0, 64], "draw zero anchors")
    foil = draw0.copy()
    foil[SWAP] = foil[SWAP[::-1]]
    w = paired(foil)
    x = np.column_stack((i, foil))
    exact = [top_exact[0], moments(w, v)]
    cutoff = strength(exact[0])
    require(cutoff > strength(exact[1]), "ideal observed winner")
    draws, hits, ideal_hits = [], [], []
    replay = GafimeEngine(config).compile(x, y)
    try:
        reference = read(replay.analyze(), config, 2)
        require(
            reference["scores"][0] == observed.hex() and reference["top"] == 0,
            "observed identity",
        )
        geometry(map(float.fromhex, reference["scores"]), exact)
        for draw in range(PREFIXES[-1][0]):
            shuffled = draw0 if draw == 0 else driver["shuffled"](y, draw, SEED)
            z = paired(shuffled)
            triples = [moments(u, z), moments(w, z)]
            replay.update_target(shuffled)
            score = read(replay.analyze(), config, 2)
            values = list(map(float.fromhex, score["scores"]))
            geometry(values, triples)
            if draw == 0:
                # Swapping two doubled ranks separated by 4*64 loses 256².
                require(
                    triples[1] == (yy, yy, yy - 256**2)
                    and strength(triples[0]) < cutoff < strength(triples[1])
                    and abs(values[0]) < observed
                    and 1 - 2e-12 < values[1] < 1 - 1e-12,
                    "hidden predictor",
                )
            maximum = max(map(abs, values))
            if maximum >= abs(observed):
                hits.append(draw)
            if max(map(strength, triples)) >= cutoff:
                ideal_hits.append(draw)
            draws.append(
                dict(
                    draw=draw,
                    target=sha256(shuffled).hexdigest(),
                    **score,
                    maximum=maximum.hex(),
                    exact=triples,
                )
            )
        replay.update_target(y)
        require(read(replay.analyze(), config, 2) == reference, "restore")
    finally:
        replay.close()
    require(
        ideal_hits == [0]
        and hits == ([] if observed == 1 else [0])
        and draws[0]["top"] == 1,
        "maxT pattern",
    )

    prefixes = []
    for count, threshold in PREFIXES:
        cfg = replace(
            config, permutation_tests=count, permutation_p_threshold=threshold
        )
        report = fresh(x, cfg)
        require(
            report["scores"] == reference["scores"] and report["top"] == 0,
            "schedule changed observed",
        )
        p = (1 + sum(j < count for j in hits)) / (count + 1)
        ideal = Fraction(1 + sum(j < count for j in ideal_hits), count + 1)
        require(
            report["p"] == p.hex() and report["signal"] is (p <= threshold),
            "public maxT replay vs internal result",
        )
        prefixes.append(
            dict(
                count=count,
                threshold=threshold,
                **report,
                ideal_p=str(ideal),
                ideal_signal=ideal <= threshold,
            )
        )
    return dict(
        precision=profile,
        pattern=pattern,
        selection=dict(**top, exact=top_exact, ideal_top=1),
        maxT=dict(
            **reference,
            exact=exact,
            hits=hits,
            ideal_hits=ideal_hits,
            draws=draws,
            prefixes=prefixes,
        ),
    )


def main():
    self_test()
    if sys.argv[1:] == ["--self-test"]:
        print("Integer controls passed")
        return
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("source")
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--precision", choices=("mixed", "fp64"), nargs="+", default=["mixed", "fp64"]
    )
    parser.add_argument("--expect", choices=("ordered", "grouped"))
    args = parser.parse_args()
    require(re.fullmatch("[0-9a-f]{40}", args.source), "source commit")
    require(len(set(args.precision)) == len(args.precision), "duplicate precision")
    path = Path(__file__).resolve().with_name("time_draw_axes.py")
    require(sha256(path.read_bytes()).hexdigest() == DRIVER, "driver identity")
    driver = runpy.run_path(str(path))
    args.reverse = False
    _, env = driver["identity"](args)
    env["probe"] = sha256(Path(__file__).read_bytes()).hexdigest()
    cases = [measure(driver, profile, args.expect) for profile in args.precision]
    if len(cases) == 2:
        require(
            cases[0]["selection"] == cases[1]["selection"]
            and cases[0]["maxT"]["prefixes"] == cases[1]["maxT"]["prefixes"]
            and [r["scores"] for r in cases[0]["maxT"]["draws"]]
            == [r["scores"] for r in cases[1]["maxT"]["draws"]],
            "exactly representable inputs changed across profiles",
        )
    require(sorted(os.sched_getaffinity(0)) == env["cpu"], "affinity drift")
    print(
        json.dumps(
            dict(env=env, rows=N, seed=SEED, swap=SWAP, cases=cases), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
