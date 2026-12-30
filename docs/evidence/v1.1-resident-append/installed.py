"""Run with each installed wheel's python -I; compare stdout byte for byte."""
from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
import struct

import numpy as np
import polars as pl
from gafime import ComputeBudget, EngineConfig, GafimeEngine
from gafime.recipes import (
    FeatureRecipe as R, FeatureTerm as T, FittedRecipe,
    compile_discovery, compile_recipes, score_recipes,
)


def exact(x):
    if is_dataclass(x):
        return {f.name: exact(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, dict):
        return {k: exact(v) for k, v in x.items()}
    if isinstance(x, float):
        return {"f64": struct.pack(">d", x).hex()}
    if x is None or isinstance(x, (bool, int, str)):
        return x
    return [exact(v) for v in x]


def digest(x):
    return sha256(json.dumps(exact(x), sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(profile, late):
    cfg = EngineConfig(backend="core", precision=profile, budget=ComputeBudget(max_comb_size=1),
                       num_repeats=3, permutation_tests=5, significance_top_n=2, random_seed=201, mi_bins=16)
    dtype = np.dtype("<f8" if profile == "fp64" else "<f4")
    i = np.arange(65, dtype="float64")
    a, b, c, d = i - 31, 1 + i % 7, 1 + i % 5, i.copy()
    a[31], d[63] = -0., np.nan
    if late:
        c[-1] = 0.
    x, y, y2 = np.column_stack((a, b, c, d)), a * b, b + a**2
    names = ["a", "b", "c", "d"]
    log = T("c", "log")
    family = (
        R((T("a", "sqrt"),)), R((T("a"),)), R((log,)),
        R((T("b", "square"),)), R((log, T("a", "inverse")), ("multiply",)),
        R((T("d"),)), R((T("d", center=True),)), R((T("a", "softplus"),)),
        R((log, T("b")), ("add",)), R((T("b", center=True), log), ("subtract",), "leaky_relu", .25),
        R((T("a", center=True), T("b", "square")), ("multiply",)),
    )
    bad = {0: 0, 4: 31, 5: 63, 6: 0}
    if late:
        bad.update({2: 64, 8: 64, 9: 64})
    ids = tuple(j for j in range(len(family)) if j not in bad)
    opts = dict(metrics=cfg.metric_names, mi_bins=cfg.mi_bins, precision=profile)
    expected = []
    with compile_recipes(x, y, names, family, **opts) as compiled:
        for target in (y, y2):
            if target is y2:
                compiled.replace_target(y2)
            scores = score_recipes(x, target, names, family, **opts)
            assert {j: s.invalid_row for j, s in enumerate(scores) if s.invalid_row is not None} == bad
            assert digest(compiled.analyze()) == digest(scores)
            assert digest([s for part in compiled.batches(3) for s in part]) == digest(scores)
            expected.append(digest(scores))
    fits = [scores[j].fitted.to_json() for j in ids]
    columns = [FittedRecipe.from_json(f).apply(x, names) for f in fits]
    projected = np.column_stack(columns).astype(dtype)
    assert np.signbit(projected[31, 0])
    assert np.array_equal(projected[:, -1], (a - 1) * b**2)
    labels = [f"recipe[{j}]" for j in ids]
    budget = x.shape[0] * len(family) * dtype.itemsize
    for declarations, limit, message in (
        (family, budget - 1, "projection_bytes budget exceeded"),
        ([family[j] for j in bad], budget, "no valid recipes"),
    ):
        try:
            with compile_discovery(x.tolist(), y, names, declarations, config=cfg, projection_bytes=limit):
                raise AssertionError(message)
        except ValueError as error:
            assert message in str(error), error
    table = pl.DataFrame({"a": a, "b": b, "c": c, "d": d, "y": y})
    for route, source, label in (("rows", x, y), ("paired_arrow", table.iter_slices(17), "y")):
        with compile_discovery(source, label, names, family, config=cfg, input_format=route,
                               projection_bytes=budget) as session:
            assert session.declaration_indices == ids and session.rejected == tuple(sorted(bad.items()))
            assert [fit.to_json() for fit in session.fitted] == fits
            art = session.artifact
            reports = []
            for target in (y, y2):
                if target is y2:
                    art.update_target(y2)
                for j, name in enumerate(labels):
                    identity = FittedRecipe(R((T(name),)), (None,), precision=profile)
                    assert identity.apply_to_compiled(art) == projected[:, j].tobytes(), (profile, route, j)
                report = art.analyze()
                assert report.backend.selected_backend == session.projection_backend == "core"
                assert report.backend.effective_precision == profile
                assert len(report.permutations) == len(report.stability) == 2
                oracle = GafimeEngine(cfg).analyze(projected.astype("float64"), target, labels)
                for key in ("feature_names", "interactions", "permutations", "stability", "decision"):
                    assert digest(getattr(report, key)) == digest(getattr(oracle, key)), (profile, route, key)
                ranked = [report.interactions.top_k(2, m) for m in cfg.metric_names]
                reports.append(digest((report, ranked)))
            print(profile, late, route, digest((ids, session.rejected, fits, projected.tobytes().hex(), expected, reports)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    for precision in ("fp32", "mixed", "fp64"):
        for invalid_tail in (False, True):
            verify(precision, invalid_tail)
