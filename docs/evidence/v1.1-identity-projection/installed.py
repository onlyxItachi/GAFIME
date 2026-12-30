"""Run with python -IB in each independently installed Core environment."""

from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
import struct

import numpy as np
import polars as pl
from gafime import ComputeBudget, EngineConfig, GafimeEngine
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe, compile_discovery


def exact(x):
    if is_dataclass(x):
        return {f.name: exact(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, dict):
        return {k: exact(v) for k, v in x.items()}
    if isinstance(x, float):
        return struct.pack(">d", x).hex()
    if x is None or isinstance(x, (bool, int, str)):
        return x
    return [exact(v) for v in x]


def digest(x):
    return sha256(
        json.dumps(exact(x), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def identity(label):
    return FeatureRecipe((FeatureTerm(label),))


def check(precision, route, case):
    n, width = 257, (1 if case == "one" else 11)
    dtype = np.dtype("<f8" if precision == "fp64" else "<f4")
    cols = [f"x{i}" for i in range(width)]
    indices = list(range(width))
    if case == "tail":
        indices[-2:] = reversed(indices[-2:])
    family = [identity(cols[i]) for i in indices]
    row = np.arange(n, dtype="float64")
    x = np.column_stack([row * (i + 1) % (7 + i) - i for i in indices])
    x[0::3, 0] = -0.0
    x[13, 0] = np.nextafter(1.0, 2.0)
    y = (row % 23) ** 2
    initial = y.copy()
    other = np.roll(initial, 9) - row
    bad = ()
    if case == "invalid":
        x[-1, 9] = np.nan
        bad = ((9, n - 1),)
    ids = tuple(i for i in range(width) if not bad or i != 9)
    labels = [f"recipe[{i}]" for i in ids]
    projected = x[:, [indices[i] for i in ids]].astype(dtype)
    config = EngineConfig(
        backend="core",
        precision=precision,
        num_repeats=3,
        budget=ComputeBudget(max_comb_size=1),
        permutation_tests=5,
        significance_top_n=min(len(ids), 2),
        random_seed=201,
        mi_bins=16,
    )

    def open_with(cap):
        if route == "paired_arrow":
            frame = pl.DataFrame({**dict(zip(cols, x.T, strict=True)), "y": y})
            source, target = frame.iter_slices(53), "y"
        else:
            source, target = x, y
        return compile_discovery(
            source,
            target,
            cols,
            family,
            input_format=route,
            config=config,
            projection_bytes=cap,
        )

    cap = n * width * dtype.itemsize
    try:
        with open_with(cap - 1):
            raise AssertionError("underfunded family")
    except ValueError as exc:
        assert "projection_bytes budget exceeded" in str(exc), exc
    with open_with(cap) as session:
        x.fill(17.0)
        y.fill(0.0)
        assert session.projection_backend == "core"
        assert session.declaration_indices == ids and session.rejected == bad
        assert [f.means for f in session.fitted] == [(None,)] * len(ids)
        fit = [f.to_json() for f in session.fitted]
        assert [FittedRecipe.from_json(v).to_json() for v in fit] == fit
        artifact = session.artifact
        reports = []
        for target in (initial, other):
            if target is other:
                artifact.update_target(target.copy())
            for i, name in enumerate(labels):
                read = FittedRecipe(identity(name), (None,), precision=precision)
                assert read.apply_to_compiled(artifact) == projected[:, i].tobytes()
            report = artifact.analyze()
            assert report.backend.selected_backend == "core"
            assert report.backend.effective_precision == precision
            assert len(report.permutations) == len(report.stability) == min(len(ids), 2)
            reference = GafimeEngine(config).analyze(
                projected.astype("float64"), target, labels
            )
            for key in (
                "interactions",
                "feature_names",
                "permutations",
                "stability",
                "decision",
            ):
                assert digest(getattr(report, key)) == digest(
                    getattr(reference, key)
                ), key
            reports.append(digest(report))
        print(
            precision,
            route,
            case,
            digest((ids, bad, projected.tobytes().hex(), fit, reports)),
        )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    for profile in ("fp32", "mixed", "fp64"):
        for acquisition in ("rows", "paired_arrow"):
            for control in ("one", "full", "tail", "invalid"):
                check(profile, acquisition, control)
