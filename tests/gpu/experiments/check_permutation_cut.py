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
MODEL = HERE / "pearson_inverse_cut.py"
api = SimpleNamespace(**runpy.run_path(str(API)))
model = SimpleNamespace(**runpy.run_path(str(MODEL)))
oracle = model.reference()
U, L, D = C.c_uint32, C.c_uint64, C.c_double
ref = C.byref
DRAWS = range(1, 26)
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


def selected_ids(width):
    family = tuple(range(width))
    return (family,) if width == 1 else (family, (0,), (1,), tuple(reversed(family)))


def check_record(name, record):
    """Independently predict every signed word, count and reported prefix."""
    theory = model.replay(oracle, name, draws=max(DRAWS))
    require(record["observed"] == theory["observed"], "observed words")
    require(record["nulls"] == theory["signed_nulls"], "null words")
    width = len(theory["observed"])
    for count, case in zip(DRAWS, record["cases"], strict=True):

        def counts(field):
            return [bits[:count].count("1") for bits in theory[field]]

        hits = counts("native_bits")
        require(case["count"] == count, "draw count")
        require(case["ideal_hits"] == counts("ideal_bits"), "ideal reference")
        require(case["replay_hits"] == hits, "integer cut")
        for ids, row in zip(selected_ids(width), case["reports"], strict=True):
            expected = [((hits[i] + 1) / (count + 1)).hex() for i in ids]
            require(tuple(row["ids"]) == ids and row["p"] == expected, "prefix p")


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
    fixtures = {}
    for name, spec in model.CASES.items():
        record = evaluate(backend, f, route, *spec)
        check_record(name, record)
        fixtures[name] = record
    return fixtures


def evaluate(backend, f, route, n, positives, columns):
    def indicators(positions):
        return [float(i in positions) for i in range(n)]

    x = [indicators(col) for col in columns]
    y = indicators(positives)
    width = len(x)
    family = tuple(range(width))
    reports = selected_ids(width)

    orders = [oracle["cuda_order"](n, i) for i in range(max(DRAWS))]
    # Y is also a diagnostic feature excluded from the entire null family.
    # No other permutation of these binary values can score +1 against Y.
    stride = width + 1
    features = (D * (stride * n))(*(v for row in zip(*x, y, strict=True) for v in row))
    target = (D * n)(*y)
    desc = api._MatrixDesc(
        abi_version=api.ABI_VERSION,
        struct_size=C.sizeof(api._MatrixDesc),
        route=route,
        layout=1,
        rows=n,
        cols=stride,
        row_stride=stride,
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
        n_features=stride,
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
    marker = (U * 1)(width)
    diagnostic_chunk = api._ArityChunk(
        arity=1, family=1, combo_count=1, descriptor_count=1
    )
    probe = api._LaunchProtocol.from_buffer_copy(base)
    probe.combo_indices = api._SliceU32(marker, 1)
    probe.chunks = C.pointer(diagnostic_chunk)
    diagnostic = api._NumericLaunch(
        api.ABI_VERSION, C.sizeof(api._NumericLaunch), route, C.pointer(probe)
    )
    handle = C.c_void_p()

    def inputs(data):
        return api._const_view(route.storage_dtype, data, len(data))

    def values(data):
        return api._mutable_view(route.result_dtype, data, len(data))

    def scores(*, sentinel=False):
        coords = (width,) if sentinel else family
        size = len(coords)
        result = (D * size)(*([math.nan] * size))
        ids = (L * size)(*([width] * size))
        ranks, families, flags, indices = (
            (U * size)(*([stride] * size)) for _ in range(4)
        )
        table = api._NumericResult(
            abi_version=api.ABI_VERSION,
            struct_size=C.sizeof(api._NumericResult),
            max_arity=1,
            metric_count=1,
            capacity=size,
            combo_indices=indices,
            metric_values=values(result),
            ranks=ranks,
            families=families,
            candidate_ids=ids,
            row_flags=flags,
        )
        ok(
            f["execute"](handle, ref(diagnostic if sentinel else plan), ref(table)),
            "scores",
        )
        require(
            table.row_count == size
            and not table.flags
            and tuple(ids) == tuple(ranks) == tuple(range(size))
            and tuple(indices) == coords
            and tuple(families) == (1,) * size
            and not any(flags),
            "score metadata",
        )
        require(all(math.isfinite(v) and abs(v) <= 1 for v in result), "score range")
        return tuple(result)

    def check_target():
        require(scores(sentinel=True) == (1.0,), "target sentinel")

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
                handle,
                ref(route),
                ref(inputs(features)),
                ref(inputs(target)),
                n,
                stride,
            ),
            "upload",
        )
        check_target()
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
        check_target()
        require(words(scores()) == reference, "replay restore")
        cases = []
        for count in DRAWS:
            ideal = oracle["ideal_hits"](x, y, orders[:count])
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
                check_target()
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
                schema=3,
                backend=args.backend,
                profile="fp64",
                device=0,
                seed=SEED,
                payload_sha256=args.expected_sha256,
                script_sha256=digest(Path(__file__)),
                api_sha256=digest(API),
                model_sha256=digest(MODEL),
                oracle_sha256=digest(model.REFERENCE),
                fixtures=result,
            ),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
