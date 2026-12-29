"""Reproduce a hidden Pearson tie on a trusted local CUDA or ROCm payload.

Fixed unaries, FP64, ABI 1.1, seed 201, no explicit gather offsets. This
is a score/decision probe, outside the runtime and the Python scheduler.
"""

from __future__ import annotations

import argparse
import ctypes as C
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
API = HERE.parents[1] / "release_measure" / "cold_lifecycle.py"
REFERENCE = HERE / "permutation_pearson_oracle.py"
api = SimpleNamespace(**runpy.run_path(str(API)))
oracle = SimpleNamespace(**runpy.run_path(str(REFERENCE)))
U, L, D = C.c_uint32, C.c_uint64, C.c_double
ref = C.byref
DRAWS = (1, 19, 20, 25)
SEED = 201


class Significance(C.Structure):
    """GafimeNumericSignificanceTable from src/common/gafime_gpu_abi.hpp."""

    _fields_ = [
        ("abi_version", U),
        ("struct_size", U),
        ("metric_count", U),
        ("flags", U),
        ("row_count", L),
        ("candidate_ids", C.POINTER(L)),
        ("observed", api._ConstView),
        ("p_values", api._MutableView),
        ("reserved", L * 8),
    ]


def require(condition, why):
    if not condition:
        raise ValueError(why)


def ok(result, name):
    require(result == 0, f"{name} returned {result}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fixtures():
    # Zero-based positions of the ones. The other entries are zero.
    return {
        "hidden": (32, [range(4), {0, 1, *range(8, 17), 20, 27, 29}], range(8)),
        "miss": (32, [{2, 3, 4, 5, 6, 7, 11}], {0}),
        "hit": (64, [range(28), {6, 7, 8, 9, 10, 22, 27, 28}], range(6)),
    }


def measure(backend, library):
    api._abi_layout_self_check()
    require(
        C.sizeof(Significance) == 256 and Significance.p_values.offset == 112,
        "unexpected ABI layout",
    )
    payload = C.CDLL(str(library), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    f = api._set_prototypes(payload)
    require(f["abi_surface"] == "numeric-route-v2", "generic ABI required")
    route, status, detail, _ = api._select_route(f, backend, "fp64")
    ok(status, detail)
    require(route and api._route_ok(route, "fp64"), "FP64 unavailable")
    return {
        name: evaluate(backend, f, route, *spec) for name, spec in fixtures().items()
    }


def evaluate(backend, f, route, n, columns, positives):
    def indicators(positions):
        return [float(i in positions) for i in range(n)]

    x = [indicators(col) for col in columns]
    y = indicators(positives)
    width = len(x)
    family = tuple(range(width))
    reports = (family,) if width == 1 else (family, (0,), tuple(reversed(family)))

    orders = [oracle.cuda_order(n, i) for i in range(max(DRAWS))]
    features = (D * (width * n))(*(v for row in zip(*x, strict=True) for v in row))
    target = (D * n)(*y)
    desc = api._MatrixDesc(
        abi_version=api.ABI_VERSION,
        struct_size=C.sizeof(api._MatrixDesc),
        route=route,
        layout=1,
        rows=n,
        cols=width,
        row_stride=width,
        bytes=C.sizeof(features),
    )
    # No clipping, explicit offsets, screening or candidate-dependent
    # permutation schedule. Report subsets keep the full null family.
    combos = (U * width)(*family)
    metrics = (U * 1)(1)
    chunk = api._ArityChunk(
        arity=1, family=1, combo_count=width, descriptor_count=width
    )
    base = api._LaunchProtocol(
        abi_version=1 << 16,
        backend_kind=api.BACKEND_KINDS[backend],
        max_arity=1,
        n_samples=n,
        n_features=width,
        family_count=1,
        combo_indices=api._SliceU32(combos, width),
        metric_ids=api._SliceU32(metrics, 1),
        chunks=C.pointer(chunk),
        chunk_count=1,
        rank=api._RankSpec(0, 1, 1),
    )
    plan = api._NumericLaunch(
        api.ABI_VERSION, C.sizeof(api._NumericLaunch), route, C.pointer(base)
    )
    handle = C.c_void_p()

    def inputs(data):
        return api._const_view(route.storage_dtype, data, len(data))

    def values(data):
        return api._mutable_view(route.result_dtype, data, len(data))

    def scores():
        result = (D * width)(*([math.nan] * width))
        ids = (L * width)(*([width] * width))
        ranks, families, flags, indices = (
            (U * width)(*([width + 1] * width)) for _ in range(4)
        )
        table = api._NumericResult(
            abi_version=api.ABI_VERSION,
            struct_size=C.sizeof(api._NumericResult),
            max_arity=1,
            metric_count=1,
            capacity=width,
            combo_indices=indices,
            metric_values=values(result),
            ranks=ranks,
            families=families,
            candidate_ids=ids,
            row_flags=flags,
        )
        ok(f["execute"](handle, ref(plan), ref(table)), "scores")
        require(
            table.row_count == width
            and not table.flags
            and tuple(ids) == tuple(indices) == tuple(ranks) == family
            and tuple(families) == (1,) * width
            and not any(flags),
            "score metadata",
        )
        require(all(math.isfinite(v) and abs(v) <= 1 for v in result), "score range")
        return tuple(result)

    def significance(count, selected):
        size = len(selected)
        ids = (L * size)(*selected)
        levels = (D * size)(*(observed[i] for i in selected))
        output = (D * size)(*([math.nan] * size))
        table = Significance(
            api.ABI_VERSION,
            C.sizeof(Significance),
            1,
            0,
            size,
            ids,
            inputs(levels),
            values(output),
        )
        base.permutations.permutation_count = count
        base.permutations.seed = SEED
        try:
            ok(f["permutation"](handle, ref(plan), ref(table)), "maxT")
            require(
                not table.flags and table.row_count == size, "significance metadata"
            )
            return list(output)
        finally:
            base.permutations.permutation_count = 0
            base.permutations.seed = 0

    ok(f["alloc"](0, ref(desc), ref(handle)), "alloc")
    try:
        ok(
            f["upload"](
                handle, ref(route), ref(inputs(features)), ref(inputs(target)), n, width
            ),
            "upload",
        )
        observed = scores()
        nulls = []
        for order in orders:
            current = (D * n)(*(y[j] for j in order))
            ok(
                f["update_target"](handle, ref(route), ref(inputs(current)), n),
                "replace",
            )
            nulls.append(scores())
        ok(f["update_target"](handle, ref(route), ref(inputs(target)), n), "restore")

        def words(row):
            return [s.hex() for s in row]

        reference = words(observed)
        require(words(scores()) == reference, "replay restore")
        cases = []
        for count in DRAWS:
            ideal = oracle.ideal_hits(x, y, orders[:count])
            hits = [
                sum(max(map(abs, row)) >= abs(level) for row in nulls[:count])
                for level in observed
            ]
            expected = [(h + 1) / (count + 1) for h in hits]
            results = []
            for selected in reports:
                p = significance(count, selected)
                require(
                    words(p) == words([expected[i] for i in selected]),
                    "maxT vs score replay",
                )
                require(words(scores()) == reference, "significance restoration")
                results.append(dict(ids=selected, p=words(p)))
            cases.append(
                dict(count=count, ideal_hits=ideal, replay_hits=hits, reports=results)
            )
        return dict(observed=reference, nulls=list(map(words, nulls)), cases=cases)
    finally:
        ok(f["free"](handle), "free")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["cuda", "rocm"])
    parser.add_argument("library", type=Path)
    parser.add_argument("expected_sha256")
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    require(
        library.is_file() and digest(library) == args.expected_sha256,
        "payload identity",
    )
    result = measure(args.backend, library)
    require(digest(library) == args.expected_sha256, "payload changed")
    print(
        json.dumps(
            dict(
                schema=2,
                backend=args.backend,
                profile="fp64",
                device=0,
                seed=SEED,
                payload_sha256=args.expected_sha256,
                script_sha256=digest(Path(__file__)),
                api_sha256=digest(API),
                oracle_sha256=digest(REFERENCE),
                fixtures=result,
            ),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
