"""Installed adaptive Core maxT oracle. Compare two installations with cmp on stdout."""
import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
import runpy
import sys

if not (__debug__ and sys.flags.isolated and sys.implementation.name == "cpython"
        and sys.version_info[:2] == (3, 15) and sys.platform == "linux"):
    raise SystemExit("use Linux CPython 3.15 -IB with assertions enabled")
assert not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
BASE = "56998d4822563cb624663863cabf97be9c72c5b3"
AX_SHA = "8604bf5850edc44b1040b868b85dfb54303cb0a69b5533ddf8ff05b395349e6f"
HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1] / "bootstrap96/tests/release_measure"
PROFILES = ("fp32", "mixed", "fp64")
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--wheel", required=True, type=Path)
ap.add_argument("--sha256")
ap.add_argument("--source", default="unspecified", help="caller-supplied build revision")
ap.add_argument("--helpers", type=Path, default=DEFAULT)
ap.add_argument("--profile", choices=PROFILES)
ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
ap.add_argument("--large", action="store_true", help="also test one 16387-row mixed case")
args = ap.parse_args()
if args.large and args.profile not in (None, "mixed"):
    ap.error("--large requires mixed or all profiles")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "POLARS_MAX_THREADS", "GAFIME_V1_ANALYZE_CACHE_SIZE"):
    os.environ[key] = "1"
os.environ["RAYON_NUM_THREADS"] = str(args.workers)


def sha(b):
    return sha256(b).hexdigest()


def stamp(x):
    return sha(json.dumps(x, separators=(",", ":"), allow_nan=False).encode())


helper = args.helpers / "time_draw_axes.py"
assert sha(helper.read_bytes()) == AX_SHA
ax = runpy.run_path(str(helper))
args.reverse = False
tools, receipt = ax["identity"](args)  # also pins time_core_statistics.py and checks installed bytes
if args.sha256:
    assert receipt["wheel"] == args.sha256.lower()
print(json.dumps(dict(receipt, probe=sha(Path(__file__).read_bytes()), base=BASE)), file=sys.stderr)
np, EngineConfig, Budget, Engine = (ax[k] for k in ("np", "EngineConfig", "ComputeBudget", "GafimeEngine"))
RANK = ("spearman",)
JOINT = RANK + ("mutual_info",)
RAW = JOINT + ("pearson",)
LOW, HIGH = list(range(6)), [38, 42, 47, 68, 87, 125]


def pool(seed, width):
    # Public planning stream continues from the capped unary shuffle.
    rng, ids, positions = Random(seed), list(range(width)), list(range(4))
    if width > 6:
        rng.shuffle(ids)
    rng.shuffle(positions)
    return ids[:6], positions


def fixture(name, profile, n, metrics, draws, seed):
    ids, positions = pool(seed, 6 if name == "prefix" else 128)
    if seed == 62:
        assert (ids, positions) == (LOW if name == "prefix" else HIGH, [3, 2, 0, 1])
    shape = {"masked": "signal-masked", "missing": "missing", "ties": "ties"}.get(name, "screen")
    x, y = ax["fixture"](n, profile, shape)
    if name == "overflow":
        # The two nonconstant columns must reach the top four, even on a tie.
        x[:, 2:] = 0
        huge = 2.0 ** (515 if profile == "fp64" else 68)
        x[0, :2], x[1, :2] = huge, -huge
    if name == "hidden":
        # Draw zero has six zero unary strengths. Only the fresh top four
        # contain x and z. Both means are zero and x*z is the shuffled target.
        y[:] = np.tile([-1, 1], n // 2)
        d = ax["shuffled"](y, 0, seed)
        for sign in (-1, 1):
            rows = np.flatnonzero(d == sign)
            rows = rows[np.argsort(y[rows], kind="stable")]
            x[rows, 0] = np.tile([-1, 1], n // 4)
            x[rows, 2:] = np.repeat([-1, 1], n // 4)[:, None]
        x[:, 1] = x[:, 0] * d
    wide = np.zeros((n, 128), dtype=x.dtype)
    wide[:, LOW] = x
    wide[:, (HIGH if name == "prefix" else ids)] = x
    cfg = EngineConfig(
        backend="core", precision=profile, metric_names=metrics, random_seed=seed,
        mi_bins=96, mi_approximate=False, significance_top_n=12,
        permutation_tests=draws, num_repeats=1,
        budget=Budget(max_feature_candidate=6 if name == "prefix" else None,
                      max_comb_size=2, max_combinations_per_k=6,
                      top_features_for_higher_k=4, keep_in_vram=False))
    return wide, y, cfg, ids, positions


def read(report, cfg, ids, positions):
    table = ax["snapshot"](report, cfg, 12, "screen")
    rows = list(report.interactions)
    native = report.interactions.native_handle
    assert list(native.metric_ids) == [ax["METRIC_IDS"][m] for m in cfg.metric_names]
    assert len(rows) == len({r.candidate_id for r in rows}) == 12
    strength = np.where([m in ("pearson", "spearman") for m in cfg.metric_names],
                        np.abs(table), table)
    best = sorted(range(6), key=lambda i: (-strength[i].max(), ids[i]))[:4]
    selected = [ids[best[p]] for p in positions]
    expected = [(i,) for i in ids] + list(combinations(selected, 2))
    assert [tuple(r.combo) for r in rows] == expected, (ids, expected, rows)
    for i, r in enumerate(rows):
        assert r.candidate_id == f"interaction:{native.candidate_id(i)}"
        assert tuple(native.combo(i)) == expected[i] and r.precision_diagnostics_available
        assert [r.metrics[m] for m in cfg.metric_names] == table[i].tolist()
    return rows, table, strength, selected


def slots(n, cfg, columns, index_bytes):
    # Documented x86-64 residual model, assuming successful reservations.
    has_mi = "mutual_info" in cfg.metric_names
    t = n * ((4 if cfg.precision == "fp32" else 8) + int(has_mi))
    s = columns + int(not has_mi)
    left = (16 << 20) - 32 - index_bytes - s * (80 + t) - min(cfg.permutation_tests, 32) * t
    return max(0, min(4096 - s, columns * (columns - 1), left // (80 + t)))


def key(a, b, width):
    assert a != b and 0 <= min(a, b) and max(a, b) < width
    return a * (width - 1) + b - int(b > a)


def check(name, profile, n, metrics, draws, seed=62):
    x, y, cfg, ids, positions = fixture(name, profile, n, metrics, draws, seed)
    inputs = [sha(t.data) for t in (x, y)]
    engine = Engine(cfg)
    with closing(engine.compile(x, y)) as h:
        first = h.analyze()
        rows, table, raw, observed = read(first, cfg, ids, positions)
        report_hash = ax["report_key"](first, table, tools)
        if name == "outside":
            assert tools["report_key"](h.analyze()) == report_hash
            other = y[::-1].copy()
            h.update_target(other)
            changed = tools["report_key"](h.analyze())
            assert tools["report_key"](engine.analyze(x, other)) == changed
            h.update_target(y)
            assert tools["report_key"](h.analyze()) == report_hash
        else:
            changed = None
    assert tools["report_key"](first) == report_hash and not first.stability
    active = sorted(i for i in ids if np.isfinite(x[:, i]).all())
    good_y = bool(np.isfinite(y).all())
    dense = slots(n, cfg, 128, 0) if good_y else 0
    projected = slots(n, cfg, len(active), 24 + 6 * 4) if good_y else 0
    physical, mapped, maxima, trace, codes = [], [], [], [], []
    families = set()
    blocked = unseen = 0
    no = replace(cfg, permutation_tests=0)
    with closing(Engine(no).compile(x, y)) as control:
        for draw in range(draws):
            target = ax["shuffled"](y, draw, seed)
            control.update_target(target)
            result = control.analyze()
            cells, values, scores, selected = read(result, no, ids, positions)
            assert not result.permutations and not result.stability
            families.add(tuple(sorted(selected)))
            unseen += int(bool(set(selected) - set(observed)))
            maxima.append(scores.max(axis=0))
            trace.append([sha(target.data), [ids.index(i) for i in selected], sha(values.tobytes())])
            codes.append([])
            for row in cells[6:]:
                a, b = row.combo
                k = key(a, b, 128)
                overflow = 2 if name == "overflow" and {a, b} == set(ids[:2]) else 0
                assert row.interaction_overflow_rows == overflow
                assert row.source_nonfinite == (not good_y or a not in active or b not in active)
                if overflow or row.source_nonfinite:
                    codes[-1].append(~k)
                    blocked += 1
                    continue
                codes[-1].append(k)
                if k < dense:
                    physical.append(k)
                if key(active.index(a), active.index(b), len(active)) < projected:
                    mapped.append(k)
            if name == "hidden" and draw == 0:
                assert set(observed) == set(ids[2:]) and set(selected) == set(ids[:4])
                assert not scores[:6].any() and maxima[0][0] == 1
                assert any(set(r.combo) == set(ids[:2]) and r.metrics["spearman"] == 1
                           for r in cells[6:])
    maxima = np.asarray(maxima)
    hits = (maxima[:, None, :] >= raw).sum(axis=0)
    expected = (hits + 1).astype(raw.dtype) / raw.dtype.type(draws + 1)
    native = first.interactions.native_handle
    order = sorted(range(12), key=lambda i: (-raw[i].max(), int(native.candidate_id(i))))
    assert order == list(native.significance_rows()) and len(first.permutations) == 12
    for i, p, v in zip(order, first.permutations, native.significance_pvalues(), strict=True):
        assert (p.combo, p.candidate_id) == (rows[i].combo, rows[i].candidate_id)
        assert [p.p_values[m] for m in metrics] == expected[i].tolist()
        assert v.tobytes() == expected[i].tobytes()
    signal = bool((expected <= raw.dtype.type(cfg.permutation_p_threshold)).any())
    assert first.decision.signal_detected == signal
    assert inputs == [sha(t.data) for t in (x, y)]
    assert set(physical) <= set(mapped)
    if name in ("prefix", "outside"):
        assert unseen and len(mapped) == 150 and len(physical) == (150 if name == "prefix" else 0)
        if profile == "mixed":
            assert (dense, len(families), len(set(mapped))) == (1650, 13, 30)
    if name == "missing":
        assert blocked == 6 * draws
    if name == "masked":
        assert blocked and len(active) == 3 and signal
    if name == "overflow":
        assert blocked == draws
    if name == "large":
        assert dense == 0 and projected == 30

    def coverage(seq):
        return [len(seq), len(set(seq)), len(seq) - len(set(seq))]

    normalized = dict(inputs=inputs, scores=sha(table.tobytes()), order=order, trace=stamp(trace),
                      maxima=sha(maxima.tobytes()), hits=hits.tolist(), p=sha(expected.tobytes()),
                      observed=[ids.index(i) for i in observed], decision=signal)
    return dict(n=n, metrics=metrics, draws=draws, seed=seed, ids=ids, positions=positions,
                active=active, report=report_hash, changed=changed, directed=codes,
                families=len(families), hidden_draws=unseen, blocked=blocked,
                dense=[dense, *coverage(physical)], projected=[projected, *coverage(mapped)],
                normalized=normalized)


def panel(profile):
    runs = {name: check(name, profile, 1025, RAW, 25) for name in ("prefix", "outside")}
    assert runs["prefix"]["normalized"] == runs["outside"]["normalized"]
    for case in [("rank", 257, RANK, 33), ("ties", 129, JOINT, 7, 201),
                 ("missing", 129, JOINT, 7), ("masked", 257, RAW, 25),
                 ("overflow", 129, JOINT, 7), ("hidden", 64, RANK, 3)]:
        runs[case[0]] = check(case[0], profile, *case[1:])
    if args.large and profile == "mixed":
        runs["large"] = check("large", profile, 16387, RAW, 25)
    return runs


outputs = {p: panel(p) for p in ((args.profile,) if args.profile else PROFILES)}
print(json.dumps(outputs, sort_keys=True, allow_nan=False, separators=(",", ":")))
