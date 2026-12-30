"""Run python -IB inst72.py --wheel PATH [--sha256 HEX] in each installation.

Compare stdout with cmp. Stderr identifies the wheels. Python uses one
native group. Parallel scratch groups require a separate Rust check.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from zipfile import ZipFile

if not (__debug__ and sys.flags.isolated and sys.implementation.name == "cpython"):
    raise SystemExit("Run CPython -IB with assertions enabled")
assert not os.getenv("GAFIME_V1_BOUNDARY_MODULE")
for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from gafime import gafime_py, recipes
from gafime.recipes import FeatureRecipe as R, FeatureTerm as T

RHO, MI = "spearman", "mutual_info"
NAMES = ("x", "bit", "gate", "one", "domain", "bad")


def installation():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    wheel_hash = sha256(args.wheel.read_bytes()).hexdigest()
    if args.sha256 is not None:
        assert wheel_hash == args.sha256.lower(), wheel_hash
    native = Path(gafime_py.__file__).resolve(strict=True)
    package = native.parent
    assert package.name == "gafime" and package.is_relative_to(Path(sys.prefix).resolve())
    assert Path(recipes.__file__).resolve(strict=True) == package / "recipes.py"
    with ZipFile(args.wheel) as archive:
        files = {p.relative_to(package.parent).as_posix() for p in package.rglob("*.py")}
        files.add("gafime/" + native.name)
        names = archive.namelist()
        assert len(set(names)) == len(names)
        suffixes = (".py", ".so", ".pyd")
        assert files == {p for p in names if p.startswith("gafime/") and p.endswith(suffixes)}
        for p in files:
            assert archive.read(p) == (package.parent / p).read_bytes(), p
    print("verified", wheel_hash, native, file=sys.stderr)


def digest(value):
    text = json.dumps(value, default=vars, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode()).hexdigest()


def axis(v):
    # Twice the zero-based midrank, with both signs of zero tied.
    a = np.sort(v)
    rank = a.searchsorted(v, "left") + a.searchsorted(v, "right") - 1
    # 128 and 257 rows both select four bins at the 96-bin ceiling.
    labels = v if len(set(v)) <= 4 else rank * 4 // (2 * len(v))
    return (rank - (len(v) - 1)) * 0.5, labels


def correlation(x, y, lane):
    # Every centered component is a half-integer. The squared norms in
    # quarter units fit in binary32, bounding absolute cross sums as well.
    xx, yy, xy = (lane(a @ b) for a, b in ((x, x), (y, y), (x, y)))
    assert max(xx, yy) * 4 < 2**24
    return lane(0) if not xx or not yy else lane(max(-1, min(1, xy / np.sqrt(xx * yy))))


def verify(rows, cases, X, y, precision, metrics):
    lane = np.float32 if precision == "fp32" else np.float64
    ry, by = axis(y)
    for row, (recipe, x) in zip(rows, cases, strict=True):
        assert row.recipe == recipe
        if isinstance(x, int):
            assert row.invalid_row == x and row.fitted is None and row.scores == (), row
            continue
        assert row.invalid_row is None and row.fitted.recipe == recipe
        assert row.fitted.precision == precision
        assert row.fitted.means == tuple(3.0 if t.center else None for t in recipe.terms)
        assert np.asarray(row.fitted.apply(X, NAMES), dtype=X.dtype).tobytes() == x.tobytes(), row
        assert tuple(m for m, _ in row.scores) == metrics
        scores = dict(row.scores)
        rx, bx = axis(x)
        if RHO in scores:
            assert scores[RHO] == float(correlation(rx, ry, lane)), row
        if "pearson" in scores:
            # These cases have 128 rows and exact half-integral means.
            assert len(y) == 128
            r = correlation(x - x.mean(), y - y.mean(), lane)
            assert scores["pearson"] == float(r), row
            if "r2" in scores:
                assert scores["r2"] == float(r * r), row
        if MI in scores:
            # Independent corrected MI in nats. Allow rounding of up to
            # sixteen cell contributions. The wheel differential is exact.
            cx, cy, n = Counter(bx), Counter(by), len(y)
            raw = math.fsum(k * math.log(k*n / (cx[a] * cy[b]))
                            for (a, b), k in Counter(zip(bx, by)).items())
            want = max(0, (raw - (len(cx)-1) * (len(cy)-1) / 2) / n)
            assert abs(scores[MI] - want) <= (2e-6 if lane is np.float32 else 4e-15), (row, want)


def rejected(error, message, fn, arg):
    try:
        fn(arg)
    except error as exc:
        assert message in str(exc), exc
        return str(exc)
    raise AssertionError(message)


def run(X, targets, cases, precision, metrics):
    family = tuple(r for r, _ in cases)
    opts = dict(precision=precision, metrics=metrics, mi_bins=96)
    expected, errors = [], []
    for y in targets:
        rows = recipes.score_recipes(X, y, NAMES, family, **opts)
        verify(rows, cases, X, y, precision, metrics)
        serial = tuple(recipes.score_recipes(X, y, NAMES, [r], **opts)[0] for r in family)
        assert digest(rows) == digest(serial)
        expected.append(digest(rows))
    budget = recipes.RecipeAdmission(len(X) * len(family))
    source, target = X.copy(), targets[0].copy()
    with recipes.compile_recipes(source, target, NAMES, family, admission=budget, **opts) as model:
        source.fill(np.nan)
        target.fill(np.inf)
        first = model.analyze()
        pending = model.batches(1)
        errors.append(rejected(ValueError, "target length", model.replace_target, targets[0][:-1]))
        errors.append(rejected(ValueError, "finite target", model.replace_target, target))
        assert digest([v for group in pending for v in group]) == digest(first) == expected[0]
        for i in (1, 2, 3, 0, 0):  # A same-value replacement also advances the generation.
            stale = model.batches(1)
            if len(family) > 1:
                assert next(stale) == model.analyze()[:1]
            assert budget.active_candidate_rows == 0
            update = targets[i].copy()
            model.replace_target(update)
            update.fill(np.nan)
            errors.append(rejected(RuntimeError, "target changed", next, stale))
            assert digest(model.analyze()) == expected[i]
            for limit in (1, 3, 1024):
                chunks = tuple(model.batches(limit))
                assert all(0 < len(c) <= limit for c in chunks)
                assert digest([v for c in chunks for v in c]) == expected[i]
    assert model.closed and digest(first) == expected[0]
    inputs = digest([NAMES, family, opts, *(a.tobytes().hex() for a in (X, *targets))])
    return dict(inputs=inputs, outputs=expected, errors=digest(errors),
                checks=[len(cases), sum(row.invalid_row is not None for row in first)])


def fixtures(profile, n):
    dtype = np.float64 if profile == "fp64" else np.float32
    i = np.arange(n)
    x, bit = ((5*i) % 16 - 8).astype(dtype), (i // 8 % 2).astype(dtype)
    x[8::32] = -0.0
    if n == 257:
        x[2] = 2 + 2**-27  # Distinct from 2 only in binary64 storage.
    wave = np.array([0, 1, 0, -1], dtype=dtype)[i // 16 % 4]
    one = np.ones_like(x)
    domain, bad = one.copy(), one.copy()
    domain[[3, 7, 17]], bad[13] = (-1, -0.0, 1024), np.nan
    X = np.column_stack((x, bit, 3 + wave*128, one, domain, bad))
    targets = (x, bit, one, ((i*37) % n).astype(dtype))
    a, b, g, d = T("x"), T("bit"), T("gate", "tanh", center=True), T("domain")
    direct = [(R((a,)), x), (R((b,)), bit), (R((T("one"),)), one)]
    # tanh of -128, 0 and 128 rounds to the exact wave in both widths.
    transformed = [(R((g,)), wave), (R((g, a), ("add",)), wave+x),
                   (R((a, g), ("subtract",), "negate"), -(x-wave)),
                   (R((g, b), ("multiply",)), wave*bit), (R((T("x", "square"),)), x*x)]
    failures = [(R((T("bad"),)), 13), (R((g, d), ("divide",)), 7), (R((T("domain", "exp"),)), 17)]
    w = T("domain", "log")
    broken = [(R((w,)), 3), (R((w, b), ("divide",)), 0),
              (R((a, w), ("multiply",)), 3), (R((w, w), ("subtract",)), 3)]
    mixed = failures[:1] + direct[:1] + transformed[:2] + failures[1:] + transformed[2:] + direct[1:]
    groups = {"single": direct[:1], "identity": direct, "shared": transformed, "mixed": mixed,
              "reject": broken, "partial": broken + direct[:1]}
    if n == 257:
        yield "tail", X, targets, mixed, (RHO,)
        return
    for name, family in groups.items():
        yield name, X, targets, family, (RHO,)
    yield "continuous", X, targets, mixed, ("pearson", RHO, "r2")
    yield "joint", X, targets, mixed, (MI, "r2", RHO, "pearson")
    yield "reverse", X, targets, mixed[::-1], (RHO, MI)
    yield "control", X, targets, mixed, ("pearson", MI)


if __name__ == "__main__":
    installation()
    output = {}
    for profile in ("fp32", "mixed", "fp64"):
        output[profile] = {}
        for n in (128, 257):
            for name, X, targets, family, metrics in fixtures(profile, n):
                try:
                    output[profile][name] = run(X, targets, family, profile, metrics)
                except Exception as exc:
                    raise AssertionError((profile, name)) from exc
    print(json.dumps(output, sort_keys=True, separators=(",", ":"), allow_nan=False))
