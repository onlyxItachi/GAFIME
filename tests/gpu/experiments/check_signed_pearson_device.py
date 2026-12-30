"""Check signed-pearson.md against a trusted Linux CUDA numeric ABI payload.

Run with Python 3.11+ from this checkout and supply --backend cuda --library
/absolute/path/to/libgafime_cuda.so --sha256 EXPECTED. Only a complete JSONL
stream ending in the verified footer is evidence. The caller must independently
bind the library digest to its build. The reference revision identifies the
CPU oracle. The source revision identifies the pinned CUDA implementation.

Adapted from a8814286:tests/gpu/experiments/check_permutation_cut.py. Never
refresh Y statistics by uploading shuffled labels. Probe each null magnitude
via adjacent supplied thresholds on an isolated single-column descriptor.
The ABI exposes signed observations and corrected maxT p-values, not signed
null words, cached denominators or permutation graph counters. The integer
filter runs on the CPU only. No timings or accelerated device claims.
"""

import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import check_signed_pearson as controls
from permutation_pearson_oracle import cuda_order
import signed_pearson as model

REFERENCE = "e8592e75a89911975ed4c3986a17844283c7b06b"
HERE = Path(__file__).resolve().parent
API = HERE.parents[1] / "release_measure" / "cold_lifecycle.py"
api = SimpleNamespace(**runpy.run_path(str(API)))
U, L, D = C.c_uint32, C.c_uint64, C.c_double
ref = C.byref
GRAPH = 1
SEED = 201
ARCHIVED_CASES = {
    "historical": (517, 25),
    **{f"historical-{n}": (n, 15) for n in controls.TIE_HITS},
}


class Significance(C.Structure):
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


class DeviceInfo(C.Structure):
    _fields_ = [
        ("abi_version", U),
        ("backend", U),
        ("device", U),
        ("flags", U),
        ("name", C.c_char * 128),
        ("memory", L),
        ("sms", U),
        ("warp", U),
        ("major", U),
        ("minor", U),
        ("driver", U),
        ("runtime", U),
        ("reserved", L * 8),
    ]


def require(condition, why):
    if not condition:
        raise ValueError(why)


def ok(status, where):
    require(status == 0, f"{where} returned {status}")


def words(values):
    return [v.hex() for v in values]


def bind(lib):
    api._abi_layout_self_check()
    require(
        C.sizeof(Significance) == 256
        and Significance.p_values.offset == 112
        and C.sizeof(DeviceInfo) == 240
        and DeviceInfo.major.offset == 160,
        "ABI layout",
    )
    get = lib.gafime_gpu_device_info
    get.argtypes, get.restype = [U, C.POINTER(DeviceInfo)], C.c_int
    info = DeviceInfo()
    ok(get(0, ref(info)), "device info")
    # kernels.cuh selects T=256 on compute major >=8 for an admitted device.
    require(
        info.backend == api.BACKEND_KINDS["cuda"]
        and info.device == 0
        and info.abi_version == 1 << 16
        and info.major >= 8
        and info.reserved[7] >= 256
        and info.warp == 32
        and info.name
        and info.driver
        and info.runtime,
        "expected CUDA T256 device",
    )
    f = api._set_prototypes(lib)
    require(f["abi_surface"] == "numeric-route-v2", "numeric ABI required")
    route, status, detail, _ = api._select_route(f, "cuda", "fp64")
    ok(status, detail)
    require(route and api._route_ok(route, "fp64"), "invalid FP64 route")
    return (
        f,
        route,
        dict(
            ordinal=0,
            name=info.name.decode(),
            compute=[info.major, info.minor],
            driver=info.driver,
            runtime=info.runtime,
            max_threads=info.reserved[7],
        ),
    )


def fixtures():
    # None means use the whole family's original observations in descriptor order.
    y = [1.0] + [0.0] * 8
    x = [y, [float(i == 7) for i in range(9)]]
    orders = [cuda_order(9, j) for j in range(2)]
    yield "hidden", x, y, orders, True, None
    levels = [(1, -math.nextafter(0.125, math.inf)), (1, -0.125)]
    yield "adjacent", x, y, [orders[1]] * 2, False, levels

    for name, (n, draws) in ARCHIVED_CASES.items():
        hot = [float(i == 0) for i in range(n)]
        x = [[5.0] * n, hot, [-v for v in hot]]
        y = [float(i < n // 3) for i in range(n)]
        yield name, x, y, [cuda_order(n, j) for j in range(draws)], True, None

    n = 16384
    x = [0.0] * 8193 + [127.0] * 8191
    y = x[4096:] + x[:4096]
    yield "mass-shifted", [x], y, [range(n)], False, None
    inverse = [(i - 4096) % n for i in range(n)]
    yield "mass-realigned", [x], y, [inverse], False, [(0, math.nextafter(1.0, 0.0))]

    n = 32768
    high = {128 * j for j in range(255)}
    x = [127.0 if i in high else -128.0 for i in range(n)]
    ones = [float(i in high or i in (1, 2)) for i in range(n)]
    for name, y in (("numerator", [255 * v - 128 for v in ones]), ("norm", ones)):
        yield name, [x], y, [range(n)], False, None
        # Two identical adjacent rows give lanes 2j and 2j+1 the same terms
        # as T128 lane j. Folds down through stride 2 duplicate the old tree.
        # Stride 1 doubles each result exactly, preserving the rounded ratio.
        xx, yy = ([v for v in axis for _ in range(2)] for axis in (x, y))
        yield name + "-doubled", [xx], yy, [range(2 * n)], False, None


def control(name, xs, y, orders, reports):
    full = model.replay(xs, y, orders, threads=256)
    trial = full if reports is None else model.replay(xs, y, orders, reports=reports)
    if name == "hidden":
        require(
            trial["counts"] == [1, 2]
            and trial["draws"][0]["replay"] == [1]
            and trial["draws"][1]["replay"] == [0, 1],
            "hidden winner or tied K",
        )
    elif name == "adjacent":
        require(
            trial["counts"] == [0, 2] and trial["ids"] == [1, 1], "adjacent thresholds"
        )
    elif name == "historical":
        require(
            trial["counts"] == [25, 0, 0]
            and trial["observed"][1] == "0x1.fec09d5a5bfc6p-5"
            and trial["replay_scores"] == 16,
            "historical prefix control",
        )
    elif name in ARCHIVED_CASES:
        n, draws = ARCHIVED_CASES[name]
        hits = controls.TIE_HITS[n][-1]
        require(
            len(y) == n and len(orders) == draws and trial["counts"] == [draws, hits, hits],
            f"native T256 model at {n}",
        )
    elif name.startswith("mass-"):
        shifted = name == "mass-shifted"
        require(
            trial["counts"] == [1]
            and trial["draw_exact_scores"] == int(shifted)
            and trial["replay_scores"] == int(not shifted),
            "per-draw control",
        )
    else:
        n = len(y)
        doubled = n == 65536
        d = float.fromhex(full["denominators"][0])
        k = full["draws"][0]["K"][0]
        q = float.fromhex(full["observed"][0])
        if doubled:
            original = model.replay([xs[0][::2]], y[::2], [range(n // 2)], threads=128)
            require(
                original["observed"] == full["observed"]
                and 2 * float.fromhex(original["denominators"][0]) == d
                and 4 * original["draws"][0]["K"][0] == k,
                "paired T128 prediction",
            )
        if name.startswith("norm"):
            # Exact ideal variances in the original 32768-row example.
            xx = 255**2 * 255 * (32768 - 255) / 32768
            yy = 257 * (32768 - 257) / 32768
            d = math.sqrt(xx * yy) * (2 if doubled else 1)
            require(full["exact_scores"] == 1, "cross-dot certificate")
        else:
            require(full["replay_scores"] == 1, "large-dot fallback")
        shortcut = (k / n) / d
        require(shortcut < q if doubled else shortcut == q, "lane drift")
        trial["counterfactual"] = shortcut.hex()
    return full["observed"], trial


def measure(f, route, name, xs, y, orders, implicit, reports, *, receipt):
    reference, trial = control(name, xs, y, orders, reports)
    n, width = len(y), len(xs)
    family = tuple(range(width))
    # A target copy is a restoration sentinel outside all competing families.
    stride = width + 1
    features = (D * (stride * n))(*(v for row in zip(*xs, y, strict=True) for v in row))
    target = (D * n)(*y)
    desc = api._MatrixDesc(
        abi_version=api.ABI_VERSION,
        struct_size=C.sizeof(api._MatrixDesc),
        route=route,
        layout=api.MATRIX_ROW_MAJOR,
        rows=n,
        cols=stride,
        row_stride=stride,
        bytes=C.sizeof(features),
    )
    handle = C.c_void_p()

    def inputs(data):
        return api._const_view(route.storage_dtype, data, len(data))

    def values(data):
        return api._mutable_view(route.result_dtype, data, len(data))

    def plan(coords, graph):
        size = len(coords)
        chunk = api._ArityChunk(
            arity=1, family=1, combo_count=size, descriptor_count=size
        )
        base = api._LaunchProtocol(
            abi_version=1 << 16,
            backend_kind=api.BACKEND_KINDS["cuda"],
            flags=GRAPH if graph else 0,
            max_arity=1,
            n_samples=n,
            n_features=stride,
            family_count=1,
            combo_indices=api._SliceU32((U * size)(*coords), size),
            metric_ids=api._SliceU32((U * 1)(api.METRIC_PEARSON), 1),
            chunks=C.pointer(chunk),
            chunk_count=1,
            rank=api._RankSpec(0, 1, 1),
        )
        return api._NumericLaunch(
            api.ABI_VERSION, C.sizeof(api._NumericLaunch), route, C.pointer(base)
        )

    def scores(coords, graph):
        size = len(coords)
        result = (D * size)(*([math.nan] * size))
        ids = (L * size)(*([stride] * size))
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
        launch = plan(coords, graph)
        ok(f["execute"](handle, ref(launch), ref(table)), "scores")
        require(
            table.row_count == size
            and table.flags == int(graph)
            and tuple(ids) == tuple(ranks) == tuple(range(size))
            and tuple(indices) == coords
            and tuple(families) == (1,) * size
            and not any(flags),
            "score metadata",
        )
        require(all(math.isfinite(v) and abs(v) <= 1 for v in result), "score range")
        return tuple(result)

    def significance(coords, ids, levels, count, offsets, graph):
        size = len(ids)
        require(0 < size == len(levels) <= len(coords), "report width")
        launch = plan(coords, graph)
        schedule = launch.base.contents.permutations
        schedule.seed = SEED
        schedule.permutation_count = count
        if offsets is not None:
            require(len(offsets) == count * n, "offset count")
            schedule.target_offsets = api._SliceU64(offsets, len(offsets))
        keys = (L * size)(*ids)
        thresholds = (D * size)(*levels)
        output = (D * size)(*([math.nan] * size))
        table = Significance(
            api.ABI_VERSION,
            C.sizeof(Significance),
            1,
            0,
            size,
            keys,
            inputs(thresholds),
            values(output),
        )
        ok(f["permutation"](handle, ref(launch), ref(table)), "maxT")
        require(not table.flags and table.row_count == size, "significance metadata")
        return words(output)

    def verify_restored():
        require(words(scores(family, False)) == reference, "family restoration")
        require(scores((width,), False) == (1.0,), "target sentinel")

    def verify(graph):
        observed = scores(family, graph)
        require(words(observed) == reference, "signed observation words")
        verify_restored()
        levels = observed if reports is None else tuple(v for _, v in reports)
        require(words(levels) == trial["observed"], "supplied thresholds")
        rows = []
        counts = [0] * len(levels)
        flat = []
        for count, (order, draw) in enumerate(
            zip(orders, trial["draws"], strict=True), 1
        ):
            offset = (L * n)(*order)
            probes = []
            # Diagnostics have a single descriptor, numbered 0 in that plan.
            # The family-level maxT checks below always keep every competitor.
            for i, word in enumerate(draw["scores"]):
                q = abs(float.fromhex(word))
                brackets = [q, math.nextafter(q, math.inf)]
                pair = [
                    significance((i,), (0,), (v,), 1, offset, graph)[0]
                    for v in brackets
                ]
                require(
                    pair == words((1.0, 0.5)),
                    f"adjacent null {name} draw {count} col {i}",
                )
                probes.append([q.hex(), *pair])
            flat.extend(order)
            bank = (L * len(flat))(*flat)
            counts = [c + hit for c, hit in zip(counts, draw["hits"], strict=True)]
            expected = words((c + 1) / (count + 1) for c in counts)
            reported = significance(family, trial["ids"], levels, count, bank, graph)
            require(reported == expected, f"explicit prefix {name} {count}")
            row = dict(explicit=reported, adjacent=probes)
            if implicit:
                reported = significance(
                    family, trial["ids"], levels, count, None, graph
                )
                require(reported == expected, f"native prefix {name} {count}")
                row["implicit"] = reported
            if name == "hidden":
                subset = significance(family, (0,), (observed[0],), count, None, graph)
                require(subset == expected[:1], "hidden winner")
                row["selected_zero"] = subset
            verify_restored()
            rows.append(row)
        require(rows[-1]["explicit"] == trial["p"], "final p-values")
        if name in ARCHIVED_CASES:
            require(implicit and (n, len(rows)) == ARCHIVED_CASES[name], "archive shape")
            for schedule in ("explicit", "implicit"):
                controls.check_archived(
                    receipt, n, len(rows), words(observed), rows[-1][schedule]
                )
        return dict(observed=words(observed), prefixes=rows)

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
        eager = verify(False)
        graph = verify(True)
        require(graph == eager, "graph decisions")
    finally:
        ok(f["free"](handle), "free")
    return dict(
        case=name,
        rows=n,
        features_sha256=hashlib.sha256(features).hexdigest(),
        target_sha256=hashlib.sha256(target).hexdigest(),
        offsets_sha256=hashlib.sha256(
            (L * (n * len(orders)))(*(i for a in orders for i in a))
        ).hexdigest(),
        cpu=trial,
        eager=eager,
        graph_requested=graph,
    )


def emit(row):
    print(
        json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")),
        flush=True,
    )


def checked_sources():
    receipt = controls.controls()
    require(
        controls.digest(API)
        == "dc1d39259d740601aa8a09488adb9b221ce6b1e5076e93f4f660745ddaf4a053"
        and controls.digest(Path(model.__file__))
        == "76286a8eb34373091028dab5dc949f09fcbb1400dd7e5b8d8eab86321ecb4c1c"
        and controls.digest(Path(controls.__file__))
        == "220c063dfb787d7c96ba0b7d00b34efe1ae3c7ce4806a232402e5faf8081bec2",
        "reference identity",
    )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda",), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    require(args.library.is_absolute(), "absolute library path required")
    path = args.library.resolve(strict=True)
    require(path.is_file() and api._sha256(path) == args.sha256, "payload SHA-256")
    receipt = checked_sources()
    lib = C.CDLL(str(path), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    f, route, device = bind(lib)
    emit(
        dict(
            schema="gafime.signed-pearson.device.v1",
            reference=REFERENCE,
            source=controls.SOURCE,
            **controls.provenance(receipt),
            controls_lf_sha256=controls.digest(Path(controls.__file__)),
            backend=args.backend,
            device=device,
            profile="fp64",
            abi=route.abi_version,
            script_sha256=api._sha256(__file__),
            payload_sha256=args.sha256,
            python=sys.version.split()[0],
            byteorder=sys.byteorder,
            seed=SEED,
            threads_from_launch_policy=256,
            reference_fma=True,
            adjacent_fields=["predicted_magnitude", "p_at_value", "p_at_successor"],
        )
    )
    complete = []
    for spec in fixtures():
        record = measure(f, route, *spec, receipt=receipt)
        emit(record)
        complete.append(record["case"])
    require(set(ARCHIVED_CASES).issubset(complete), "missing archived CUDA control")
    require(
        args.library.resolve(strict=True) == path and api._sha256(path) == args.sha256,
        "payload changed",
    )
    emit(dict(verified=complete, payload_sha256=args.sha256))


if __name__ == "__main__":
    main()
