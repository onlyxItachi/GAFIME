"""Bounded CPU controls for signed_pearson.py. No GPU or installed GAFIME required."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import permutation_pearson_oracle as oracle
import replay_pearson_routes as routes
import signed_pearson as model


# The original proof used PROOF_BASE. At SOURCE only launch_select_topk_erased
# changed in the pinned CUDA files. Neither the unranked scores nor maxT use it.
PROOF_BASE = "18624e9a5aa48257295791962ab651b742b9ec90"
SOURCE = "7b556406f06b8905f00d3582d712fdaa54910050"
RECEIPT = "docs/evidence/v1.1-pearson-ties/main-cuda.json"
MMA_LEDGER = "docs/evidence/v1.1-cuda-permutation-ties.csv"
# Each tuple gives 15-draw hits per nonconstant column in the order
# ideal, warp, DMMA, native CUDA T256. Only the last governs T256 replay.
TIE_HITS = {
    255: (5, 4, 5, 4),
    257: (5, 3, 5, 2),
    513: (6, 6, 0, 6),
    1023: (6, 6, 0, 6),
}
PINS = {
    "src/cuda/precision_launcher.cu": "ce6560e3aaeffff52b5e70b8639a884ba349dae41940da4c6cf55aa9e4d7a75b",
    "src/cuda/precision_kernels.cu": "fa2c1c8de245260b9d3417ac5b8503216cd30c75c73efafb28b3f3dec2ed2d59",
    "src/cuda/kernels.cuh": "46177a39384cd9f00240c61c2cf1db746fdd039675e1e0ec8e073e60ff5fdb7c",
    "src/common/gpu_abi_impl.hpp": "cb859ff3b93fc0bc5978d5295c21c65173ee07b6e1ddd2b03ac40a5d7a362924",
    "tests/gpu/experiments/permutation_pearson_oracle.py": "646b54f7c1e5a09fb62f33c8207950e04cb5ef2627fec6fa9e389af0953d01a7",
    "tests/gpu/experiments/replay_pearson_routes.py": "8b6d89b933c0bfb832d9cddc93dcbd7d56cba91c0cac636446033e249c93045a",
    RECEIPT: "252a7044e065c8342f4f80eaa67c48ce1ee6ea2e5222d9470d31125cbf8eea26",
    MMA_LEDGER: "deafc5598110b26d6672dcebcabda3a8517a9b54483073c039b7c6007521c581",
}


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def provenance(receipt):
    return dict(
        proof_base=PROOF_BASE,
        kernels_lf_sha256=PINS["src/cuda/precision_kernels.cu"],
        archive=receipt["source"],
        archive_lf_sha256=PINS[RECEIPT],
        mma_ledger_lf_sha256=PINS[MMA_LEDGER],
    )


def controls():
    root = Path(oracle.__file__).resolve().parents[3]
    for name, pin in PINS.items():
        check(digest(root / name) == pin, f"unexpected source {name}")
    for module in (routes, oracle):
        check(
            Path(module.__file__).resolve()
            == root / "tests/gpu/experiments" / (module.__name__ + ".py"),
            "reference path",
        )
    check(
        sys.float_info.mant_dig == 53 and sys.float_info.rounds == 1,
        "binary64 RN required",
    )
    for threads in (128, 256):
        # The rational error bound divided by n is nondecreasing up to MAX_N.
        check(model.error_bound(2**18, threads) < Fraction(2**18, 128), "maximum guard")
    # At equality the lower endpoint remains unresolved. The upper endpoint hits.
    limits = model._cut(256, 1.0, 0.5)
    check(
        [model._classify(i, limits) for i in (125, 126, 129, 130)]
        == ["0", "?", "?", "1"],
        "endpoints",
    )
    receipt = json.loads((root / RECEIPT).read_bytes())
    check(
        receipt["source"] == "875ee932b1e4b4e512ac75aa9124225648e81770"
        and receipt["backend"] == "cuda",
        "native archive identity",
    )
    with (root / MMA_LEDGER).open(encoding="ascii", newline="") as stream:
        ledger = {(int(r["rows"]), r["route"]): r for r in csv.DictReader(stream)}
    failures = {
        n for (n, _), row in ledger.items() if row["actual_hits"] != row["oracle_hits"]
    }
    check(failures == set(TIE_HITS), "all historical failure lengths")
    for n, (ideal, warp, dmma, native) in TIE_HITS.items():
        for route, hits in (("warp", warp), ("dmma", dmma)):
            row = ledger[n, route]
            check(
                row["permutations"] == "15"
                and row["oracle_hits"] == f"15|{ideal}|{ideal}"
                and row["actual_hits"] == f"15|{hits}|{hits}",
                f"historical {route} decisions at {n}",
            )
        check(
            archived(receipt, n, 15)["observed"]["hits"] == native,
            f"native CUDA decisions at {n}",
        )
    return receipt


def archived(receipt, n, draws):
    (record,) = [
        r for r in receipt["records"] if r["rows"] == n and r["draws"] == draws
    ]
    return record


def check_archived(receipt, n, draws, observed, p, counts=None):
    """Check a T256 one-hot family directly against the installed CUDA record."""
    record = archived(receipt, n, draws)
    original = record["observed"]
    hits, score = original["hits"], original["r"]
    check(
        observed == [0.0.hex(), score, (-float.fromhex(score)).hex()],
        f"archived signed observations at {n}",
    )
    if counts is not None:
        check(counts == [draws, hits, hits], f"archived hits at {n}")
    # The numeric ABI exposes p only. The corrected values are distinct for
    # all hit counts here, so the exact p word also checks the archived count.
    corrected = ((hits + 1) / (draws + 1)).hex()
    check(
        corrected == original["p"] and p == [1.0.hex(), corrected, corrected],
        f"archived corrected p at {n}",
    )
    return record


def refusals():
    y = [0.0, 1.0, 2.0]
    z = [range(3)]
    for bad in (True, 0, 0.125, 128.0, -129.0, math.inf, math.nan):
        reject([y], [0.0, bad, 1.0], z)
        reject([[0.0, bad, 1.0]], y, z)
    for bad in ([0, 1, 1], [-1, 1, 2], [3, 0, 1], [0, 1, True], range(2)):
        reject([y], y, [bad])
    for bad in ([], [(0, 1)], [(0, None)] * 2, [(True, None)], [(1, None)]):
        reject([y], y, z, reports=bad)
    reject([y, y[:2]], y, z)
    reject([y] * 9, y, z)
    reject([y], y, z * 26)
    reject([y], y, z, threads=64)
    reject([y], y, z, fused=1)
    reject([y], y, z, audit=1)


def reject(*args, **kwargs):
    try:
        model.replay(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("unexpected admission")


def scheduled(xs, y, draws, **kwargs):
    orders = [oracle.cuda_order(len(y), i) for i in range(draws)]
    result = model.replay(xs, y, orders, **kwargs)
    # The ideal comparator is meaningful only for the original observations.
    if "reports" not in kwargs:
        result["ideal_counts"] = oracle.ideal_hits(xs, y, orders)
    return result


def small():
    y = [-128.0, 127.0, -128.0]
    orders = list(itertools.permutations(range(3)))
    a = [127.0, -128.0, 0.0]
    xs = [a, [-128.0] * 3, y]
    tiny = model.replay(xs, y, orders)
    check(tiny["counts"][1] == 6, "constant feature")
    yield "all-six", tiny
    constant = model.replay(xs, [127.0] * 3, orders, reports=[(0, None), (1, 0.5)])
    check(
        constant["counts"] == [6, 0] and not constant["replay_scores"],
        "constant target",
    )
    yield "constant-target", constant

    # Relative to the original Y=e0, both competitors have one positive row.
    y = [1.0] + [0.0] * 8
    xs = [y, [float(i == 7) for i in range(9)]]
    tied = scheduled(xs, y, 2, reports=[(1, None)])
    first, second = tied["draws"]
    check(first["states"] == ["?1"] and not first["replay"], "certain winner")
    check(tied["denominators"][0] != tied["denominators"][1], "denominator distinction")
    check(
        second["K"] == [1, 1] and second["replay"] == [0, 1], "retain both contenders"
    )
    check(
        second["scores"] == ["-0x1.fffffffffffffp-4", "-0x1.0000000000000p-3"],
        "one ULP",
    )
    check(tied["counts"] == [2], "equal K with unequal decisions")
    fast = scheduled(xs, y, 2, reports=[(1, None)], audit=False)
    check(
        [row["replay"] for row in fast["draws"]] == [[], [0, 1]], "selective no-retry"
    )
    check(fast["counts"] == tied["counts"] and not fast["exact_scores"], "non-dyadic")
    yield "same-support", tied

    hidden = scheduled(xs, y, 2, reports=[(0, None)])
    check(
        hidden["counts"] == [1] and hidden["draws"][0]["replay"] == [1], "hidden winner"
    )
    fast = scheduled(xs, y, 2, reports=[(0, None)], audit=False)
    check(
        fast["counts"] == hidden["counts"] and fast["draws"][0]["replay"] == [1],
        "subset",
    )
    yield "hidden-winner", hidden
    twice = [oracle.cuda_order(9, 1)] * 2
    levels = [(1, -math.nextafter(0.125, math.inf)), (1, -0.125)]
    near = model.replay(xs, y, twice, reports=levels)
    check(
        near["counts"] == [0, 2] and near["replay_scores"] == 4,
        "duplicate ID and order",
    )
    fast = model.replay(xs, y, twice, reports=levels, audit=False)
    check(
        fast["counts"] == near["counts"] and fast["replay_scores"] == 4,
        "selective replay",
    )
    yield "adjacent-supplied", near

    for q, expected in (
        (math.nan, 2),
        (-math.inf, 2),
        (-0.0, 2),
        (math.nextafter(1, 2), 0),
        (math.ulp(0.0), 2),
        (model.TINY, 2),
    ):
        control = model.replay(xs, y, twice, reports=[(0, q)])
        check(control["counts"] == [expected], "threshold special case")
        if q == math.ulp(0.0):
            check(control["replay_scores"] == 4, "underflow fallback")

    # Zero dot, nonconstant axes. Zero is an inclusive hit, but neither
    # the smallest subnormal nor the smallest admitted positive cut is.
    for threshold, hit in ((0.0, 1), (math.ulp(0.0), 0), (model.TINY, 0)):
        args = ([[-1.0, 0.0, 1.0]], [1.0, -2.0, 1.0], [range(3)])
        raw = model.replay(*args, reports=[(0, threshold)], refine=False)
        fast = model.replay(*args, reports=[(0, threshold)], audit=False)
        check(raw["counts"] == fast["counts"] == [hit], "threshold at zero")
        check(
            raw["replay_scores"] == 1 - hit and not fast["replay_scores"],
            "zero dot resolution",
        )
        check(fast["exact_scores"] == 1 - hit, "tiny cutoff")

    # A positive subnormal threshold initially leaves every nonconstant
    # unresolved. An exact hit can settle a whole row of the decision table.
    y = [0.0] * 3 + [1.0] * 3
    for name, first, expected in (
        ("settled", y, []),
        ("pending", [-1.0, 0.0, 1.0] * 2, [1]),
    ):
        axes = [first, [1.0, 1.0] + [0.0] * 4]
        args = (axes, y, [range(6)])
        reports = [(0, math.ulp(0.0))]
        trial = model.replay(*args, reports=reports)
        fast = model.replay(*args, reports=reports, audit=False)
        raw = model.replay(*args, reports=reports, refine=False, audit=False)
        check(trial["eligible"] == [True, False], "independent denominator gates")
        check(
            raw["counts"] == fast["counts"] == trial["counts"] == [1],
            "mixed unresolved",
        )
        check(raw["replay_scores"] == 2, "unresolved without refinement")
        for result in (trial, fast):
            draw = result["draws"][0]
            check(
                draw["exact"] == [0] and draw["replay"] == expected, "selective exact"
            )
        yield f"mixed-{name}", trial

    # Test the dimensionless exact-product inequality at and across equality.
    bound = model._dot_bound
    check(model._exact_dot(bound((18, 2**35), (18, 2**35))), "inclusive dot bound")
    excess = bound((18, 2**35 + 1), (18, 2**35))
    check(not model._exact_dot(excess), "unproved dot")
    check(not model._exact_dot(bound(None, (18, 1))), "non-dyadic")
    # J = 2^52 and shift 36 put the per-draw boundary at 9 * 2^68.
    for delta in (0, 1):
        accepted = model._exact_draw((36, 9 * 2**68 + delta), 2**34, 2**18)
        check(accepted == (delta == 0), "per-draw endpoint")

    # Reuse the 32-row ideal_tie support from a8814286 without the inverse-cut model.
    xs = [
        [float(i in support) for i in range(32)]
        for support in (range(4), {0, 1, *range(8, 17), 20, 27, 29})
    ]
    lost = scheduled(xs, [float(i < 8) for i in range(32)], 20)
    check(
        lost["counts"] == [0, 16] and lost["ideal_counts"] == [1, 16], "ideal false hit"
    )
    check(lost["eligible"] == [True, True] and not lost["replay_scores"], "exact dot")
    plain = scheduled(xs, [float(i < 8) for i in range(32)], 20, refine=False)
    check(
        plain["counts"] == lost["counts"] and plain["replay_scores"] > 0,
        "tie refinement",
    )
    yield "ideal-tie", lost


def historical(receipt):
    for n in sorted((15, 517, *TIE_HITS)):
        draws = 25 if n == 517 else 15
        x = [float(i == 0) for i in range(n)]
        y = [float(i < n // 3) for i in range(n)]
        trial = scheduled([[5.0] * n, x, [-v for v in x]], y, draws)
        record = check_archived(
            receipt, n, draws, trial["observed"], trial["p"], trial["counts"]
        )
        if n in TIE_HITS:
            ideal = TIE_HITS[n][0]
            check(trial["ideal_counts"] == [draws, ideal, ideal], f"ideal ties at {n}")
        if n == 517:
            bits = "".join(str(int(draw["hits"][1])) for draw in trial["draws"])
            check(bits == record["prefix"] == "0" * 25, "prefix decisions")
            check(trial["ideal_counts"] == [25, 8, 8], "ideal ties")
            check(
                trial["replay_draws"] == 8 and trial["replay_scores"] == 16,
                "retry accounting",
            )
            check({draw["K"][1] for draw in trial["draws"]} == {172, 345}, "overlap")
        yield f"historical-{n}", trial


def signed():
    n = 521
    x = [float((i * 73 + 19) % 256 - 128) for i in range(n)]
    y = [float((i * 11 + 109) % 256 - 128) for i in range(n)]
    xs = [x, list(reversed(x)), [-128.0] * (n - 1) + [-127.0]]
    for threads, fused in itertools.product((128, 256), (True, False)):
        yield (
            f"signed-{threads}-{fused}",
            scheduled(xs, y, 7, threads=threads, fused=fused),
        )


def cancellation():
    n = 16384
    x = [0.0] * 8193 + [127.0] * 8191
    y = x[4096:] + x[:4096]
    inverse = [(i - 4096) % n for i in range(n)]
    for name, order, level, resolved in (
        ("shifted", range(n), None, True),
        ("realigned", inverse, math.nextafter(1.0, 0.0), False),
    ):
        args = ([x], y, [order])
        reports = [(0, level)]
        trial = model.replay(*args, reports=reports)
        plain = model.replay(*args, reports=reports, audit=False, refine=False)
        fast = model.replay(*args, reports=reports, audit=False)
        check(plain["replay_scores"] == 1, "ambiguous before refinement")
        check(plain["counts"] == fast["counts"] == trial["counts"] == [1], name)
        for result in (trial, fast):
            draw = result["draws"][0]
            check(result["eligible"] == [False], "static mass bound declined")
            check(draw["H"] == [127**2 * (4095 if resolved else 8191)], "overlap")
            check(draw["K"] == [127**2 * (1 if resolved else 2**26 - 1)], "K")
            check(draw["draw_exact"] == ([0] if resolved else []), "draw proof")
            check(draw["replay"] == ([] if resolved else [0]), "draw fallback")
        yield f"mass-{name}", trial


def lane_ties():
    n = 32768
    high = {128 * j for j in range(255)}
    x = [127.0 if i in high else -128.0 for i in range(n)]
    ones = [float(i in high or i in (1, 2)) for i in range(n)]
    y = [255 * bit - 128 for bit in ones]
    mx, my = sum(x) / n, sum(y) / n
    dx, dy = [v - mx for v in x], [v - my for v in y]
    drift = 124 / n**2
    k = 255**2 * 255 * (n - 257)
    for threads in (128, 256):
        trial = model.replay([x], y, [range(n)], threads=threads)
        draw = trial["draws"][0]
        check(draw["K"] == [k] and draw["replay"] == [0], "large J")
        dot = routes.tree_dot(dx, dy, threads)
        check(dot == k / n + (drift if threads == 128 else 0), "lane rounding")
        d = float.fromhex(trial["denominators"][0])
        q = float.fromhex(trial["observed"][0])
        check(q == dot / d and trial["counts"] == [1], "identity inclusion")
        check(((k / n) / d < q) == (threads == 128), "ideal numerator miss")
        yield f"lane-ties-{threads}", trial

    # Lower only the target range. The cross-dot now qualifies, but the
    # signed feature's variance must still retain its native rounding.
    trial = model.replay([x], ones, [range(n)], threads=128)
    xx = 255**2 * 255 * (n - 255) / n
    yy = 257 * (n - 257) / n
    check(routes.tree_dot(dx, dx, 128) == xx - drift, "variance lane rounding")
    d = math.sqrt((xx - drift) * yy)
    check(trial["denominators"] == [d.hex()], "retained norm")
    dot = (k // 255) / n
    q = float.fromhex(trial["observed"][0])
    check(dot / math.sqrt(xx * yy) < q == dot / d, "ideal norm miss")
    check(trial["eligible"] == [True] and trial["counts"] == [1], "exact cross-dot")
    check(trial["exact_scores"] == 1 and not trial["replay_scores"], "exact hit")
    yield "lane-ties-norm", trial


def wide():
    yield from cancellation()
    yield from lane_ties()
    # Reduced mean denominator n on both axes, with a 255-unit range.
    # The wider fixture fails the two-wide bound, yet still qualifies
    # against the binary axis. Never infer disqualification by size alone.
    for n in (8192, 16384):
        low = n // 2 + 1
        wide_axis = [-128.0] * low + [127.0] * (n - low)
        binary = [0.0] * low + [1.0] * (n - low)
        axes = [wide_axis, binary]
        trial = model.replay(axes, wide_axis, [range(n)], reports=[(0, None)])
        check(trial["eligible"] == [n == 8192, True], "product-sensitive eligibility")
        yield f"wide-limit-{n}", trial

    # Synthetic bijections, not ABI seed draws. The two-block case has a tail.
    for n in (65537, 2**18):
        x = [-128.0] * (n - 1) + [-127.0]
        trial = model.replay([x], x, [range(n), range(n - 1, -1, -1)])
        identity = trial["draws"][0]
        check(identity["H"][0] == n * 128**2 - 255, "signed reduction width")
        check(identity["K"] == [n - 1] and trial["counts"] == [1], "near constant")
        if n == 2**18:
            check(identity["H"][0] > 2**31, "must widen partials")
            check(
                trial["eligible"] == [True] and trial["exact_scores"] == 1,
                "large near tie",
            )
            check(not trial["replay_scores"], "large dyadic")
        else:
            check(
                trial["eligible"] == [False] and trial["replay_scores"] >= 1,
                "nondyadic near tie",
            )
        yield f"wide-{n}", trial

    # Both signed raw dots exceed int32 magnitude, with negligible cancellation.
    n = 2**18
    x = [-128.0] * (n // 2) + [127.0] * (n // 2)
    trial = model.replay([x], x, [range(n), range(n - 1, -1, -1)])
    check(all(d["K"] == [(255 * (n // 2)) ** 2] for d in trial["draws"]), "large K")
    check(trial["counts"] == [2], "sign flip at unity")
    yield "wide-opposite", trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace", action="store_true", help="print per-draw audit records"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--smoke", action="store_true", help="only small controls and guard tests"
    )
    group.add_argument(
        "--wide",
        action="store_true",
        help="also exercise the 65536-row tile boundary and cap",
    )
    args = parser.parse_args()
    receipt = controls()
    refusals()
    cases = [small()] if args.smoke else [small(), historical(receipt), signed()]
    if args.wide:
        cases.append(wide())
    print(
        json.dumps(
            dict(
                source=SOURCE,
                **provenance(receipt),
                mode="CPU model",
                oracle=digest(Path(model.__file__)),
                runner=digest(Path(__file__)),
            )
        )
    )
    for name, case in itertools.chain.from_iterable(cases):
        if not args.trace:
            del case["draws"]
        print(json.dumps(dict(case=name, **case), allow_nan=False))
