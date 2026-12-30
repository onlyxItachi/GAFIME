"""Review a pinned selector panel on CPython 3.11+ with the standard library.

    python3 -IBS readsel68.py panel68.json.xz --sha256 DIGEST --table
    python3 -IBS readsel68.py panel68.json.xz --sha256 DIGEST --trace o68cmixeda1
    python3 -IBS readsel68.py panel68.json.xz --sha256 DIGEST --source panel68/probe.py
    python3 -IBS readsel68.py panel68.json.xz --sha256 DIGEST --child o68rmixedb1 graph

Supply the compressed SHA-256 from a separate receipt. Default output is JSON.
The extraction options emit a verified source, original trace, or redacted
child/record with no extra bytes. Acquisition programs are inert text.
Original hashes for the omitted private paths, binaries and logs are lineage
for their custodian. Offline review cannot authenticate those omitted bytes
or establish that collection took place.

Count host launch entries and completed device synchronizations only inside
marked signed k=1 executions. Kernel labels are local to each process. The
separate graph check concerns compiled reports. Signed maxima and threshold
crossings are reconstructed from returned tables. Peak calls are admission
forecasts. There are no latency, physical allocation or release claims.
"""

import argparse
import ast
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path
import re
import struct
import sys


FORMAT = "gafime-selector68-1"
PINS = {
    "panel68/SOURCES.sha256": "37f048770192d3f6aa0076ac80a331fde53f67ed71e47d7b678a4df2b162d85b",
    "split54/worker.py": "9ad5b5bd436f71d788e2a6b5320501237047d897b7ba2f7267f8fecdbe7d56be",
    "split54-observe/verify.py": "548dca30e9ac02115f519a26dc4c2d122dd76b745ff8d66f3e4443c19b349c29",
    "du52-controls/stage.py": "9dc85decc7237fa5711647a79df7c583533f4c40d44b68d83b8b2b9dd9580e86",
}
ORACLE = "fd078009ab4dffdfd778dcf1cf670be1ca2355c73ecd7cd90b0824fdee54e5bc"
FAMILIES = ("decision_path", "time_series")
METRICS = ("pearson", "spearman")
PRECISIONS = ("fp32", "mixed", "fp64")
ARMS = ("ref", "direct")
DEVICES = ("cuda", "rocm")
ROLES = ("plain", "traced", "graph")
ORIGINALS = ("plain.json", "traced.json", "graph.json", "trace.json",
             "plain.log", "traced.log", "graph.log")
MIB = 1 << 20


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def compact(obj, *, sort=False):
    return json.dumps(obj, sort_keys=sort, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return sha(compact(obj, sort=True))


def serialize(role, obj):
    if role == "trace":
        return compact(obj)  # Original field order matters for the raw trace hash.
    if role in ("plain", "traced"):
        return compact(obj, sort=True) + b"\n"
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def roster():
    for device in DEVICES:
        for precision in PRECISIONS:
            for suffix, arm in zip("ab", ARMS, strict=True):
                yield f"o68{device[0]}{precision}{suffix}1", ["default", arm, device, precision]


def payload_name(device, arm):
    return f"{device}/{arm}/libgafime_{device}_v1.so"


def study_pins(sources):
    pins = dict(PINS)
    manifest = sources["panel68/SOURCES.sha256"]
    require(sha(manifest.encode()) == pins["panel68/SOURCES.sha256"], "source manifest")
    for line in manifest.splitlines():
        value, name = line.split("  ")
        pins["panel68/" + name] = value
    require({k: sha(v.encode()) for k, v in sources.items()} == pins, "acquisition sources")
    # Parse six literal declarations only after verifying the stage source.
    keys = {"WHEELS", "SOURCE", "ARCHIVE", "GDB_SHA", "PY_SHA", "PINS"}
    return {n.targets[0].id: ast.literal_eval(n.value)
            for n in ast.parse(sources["panel68/stage.py"]).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in keys}


def build_pins(builds, pins):
    require(set(builds) == {"features.json", *(f"{d}/{a}/files.sha" for d, a in pins["PINS"])},
            "build inventory")
    features = builds["features.json"]
    require(sha(features.encode()) == pins["WHEELS"]["default"][2], "feature receipt")
    config = json.loads(features)
    require(config["profile"] == "default" and config["features"] == config["py_features"] == [],
            "default wheel")
    for (device, arm), (_, lib, checksum, _, _) in pins["PINS"].items():
        text = builds[f"{device}/{arm}/files.sha"]
        require(sha(text.encode()) == checksum, "native build manifest")
        require(f"{lib}  libgafime_{device}_v1.so" in text.splitlines(), "native binary receipt")


def provenance(cell, pins):
    record = cell["record"]
    host, arm, device, _ = record["cell"]
    wheel, ext, features, receipt = pins["WHEELS"][host]
    triple, lib, roster_hash, launch, sync = pins["PINS"][device, arm]
    name = payload_name(device, arm)
    extension = "gafime_py.cpython-315-x86_64-linux-gnu.so"
    expected = dict(source=pins["SOURCE"], archive=pins["ARCHIVE"], wheel=wheel,
                    native=ext, features=features, receipt=receipt, native_name=extension,
                    python=pins["PY_SHA"], gdb=pins["GDB_SHA"], library=lib, payload=triple,
                    build_manifest=roster_hash, path=name, launch=launch, sync=sync)
    require(record["info"] == expected and record["study"] == PINS["panel68/SOURCES.sha256"],
            "source and artifact identity")
    meta = cell["plain"]["provenance"]
    require(meta["accelerator_path"] == name and meta["accelerator_sha256"] == lib
            and meta["native_sha256"] == ext and meta["native_name"] == extension
            and meta["runner_sha256"] == PINS["split54/worker.py"]
            and meta["python_sha256"] == pins["PY_SHA"] and meta["observer"] is False
            and meta["abi"] == "cpython-315" and meta["affinity"] == [2]
            and all(record["env"][k] == v for k, v in meta["environment"].items()),
            "installed worker provenance")
    original = cell["private_sha256"]
    require(set(original) == {*ORIGINALS, "record.json", "guard.log"}
            and all(re.fullmatch("[a-f0-9]{64}", val) for val in original.values()),
            "private receipt inventory")
    require(cell["guard"] == dict(rc=0, reason=None, tag=cell["tag"], record=original["record.json"]),
            "guard acceptance")
    files = {k + ".json": sha(serialize(k, cell[k])) for k in (*ROLES, "trace")}
    require(files == record["files"] and original["trace.json"] == files["trace.json"]
            and cell["record_sha256"] == sha(serialize("record", record)), "portable checksums")


def fp(value):
    return dict(value=value, f64be=struct.pack(">d", value).hex())


def ranking(report, case, fmt, atol):
    rows = report["interactions"]
    obs = case["observed"]
    require([r["combo"] for r in rows] == obs["combos"], "observed candidate order")
    scores = []
    for index, row in enumerate(rows):
        require(row["candidate_id"] == f"{row['family']}:{index}", "observed candidate number")
        pair = tuple(row["metrics"][m]["value"] for m in METRICS)
        require(row["metrics"] == dict(zip(METRICS, map(fp, pair), strict=True))
                and all(abs(x - float(Fraction(obs["scores"][index]))) <= atol for x in pair),
                "observed signed score")
        scores.append(pair)
    binary = b"".join(struct.pack("<" + fmt * 2, *pair) for pair in scores)
    require(report["metric_snapshot"] == dict(format=fmt, shape=[7, 2], le=binary.hex()),
            "observed metric snapshot")
    strength = [max(map(abs, pair)) for pair in scores]
    order = sorted(range(7), key=lambda i: (-strength[i], i))
    top = rows[order[0]]
    perm, = report["permutations"]
    require(report["ranked_ids"] == [rows[i]["candidate_id"] for i in order]
            and all(perm[k] == top[k] for k in ("family", "candidate_id", "combo", "params", "expression")),
            "public ranking including tied IDs")
    threshold = float(Fraction(case["threshold"]))
    require(all(abs(x) == threshold for x in scores[order[0]]), "observed metric cut")
    return threshold, strength.count(threshold) > 1, binary


def descriptor(combos, metric):
    words, chunks, hints = [], bytearray(), bytearray()
    offset = 0
    for i, arity in enumerate(sorted({len(combo) for combo in combos})):
        group = [c for c in combos if len(c) == arity]
        chunks.extend(struct.pack("<IIIIQQIIQQ", arity, 1, 0, i, offset, len(group),
                                  i, 0, len(words), len(group)))
        hints.extend(struct.pack("<8I32x", 256, arity, 2, 1, 0, 0, 90, 2))
        words.extend(k for combo in group for k in combo)
        offset += len(group)
    return dict(combo=words, chunks=chunks.hex(), hints=hints.hex(), arity=max(map(len, combos)),
                ids=[metric] if metric else [1, 2])


def runtime_counts(trace, arm, device):
    selectors, labels, remap = {}, {1: set(), 2: set()}, {}
    scores = fences = launches = 0
    normalized = []
    hip = device == "rocm"
    width = 2 if arm == "ref" else 1
    signed = [(i, e["rank"]) for i, e in enumerate(trace["events"])
              if e["kind"] == "exec" and e["rank"][0]]
    previous = None
    for (i, (k, metric, high, _)), row in zip(signed, trace["runtime"], strict=True):
        calls = row["calls"]
        require(k == 1 and row["event"] == i and all(type(v) is int and 0 <= v <= 64 for v in calls),
                "ranked call labels")
        kernels = [v for v in calls if v]
        score, select = kernels[:2], kernels[2:]
        require(len(score) == 2 and len(select) == len(set(select)) == width
                and select == selectors.setdefault(high, select), "selector multiplicity or identity")
        require(previous == (None if high else score), "high and low score dispatches")
        previous = score if high else None
        labels[metric].update(score)
        before, after = [0] * (hip and high), [0] * (1 + hip)
        require(calls == before + score + [0] + select + after, "score and selector fence order")
        zeros = [[j, 0] for j, val in enumerate(calls) if val == 0]
        require(compact(row["completed"]) == compact(zeros), "missing or failed synchronization")
        scores += len(score)
        launches += len(select)
        fences += len(zeros)
        # Drop exactly the second selector in the reference schedule and
        # relabel remaining opaque kernel IDs by first appearance.
        kept = before + score + [0] + select[:1] + after
        normalized.append([i, [remap.setdefault(v, len(remap) + 1) if v else 0 for v in kept]])
    require(labels[1] and labels[2] and labels[1].isdisjoint(labels[2])
            and set(selectors[0]).isdisjoint(selectors[1])
            and (labels[1] | labels[2]).isdisjoint(selectors[0] + selectors[1]),
            "process-local kernel roles")
    require(len(signed) == 224 and previous is None and scores == 448
            and fences == (784 if hip else 448), "ranked runtime coverage")
    return dict(score_launches=scores, selector_launches=launches, sync_returns=fences,
                normalized=digest(normalized), abi=digest(trace["events"]))


def review_cell(cell, pins):
    provenance(cell, pins)
    plain, traced, graph, trace = (cell[k] for k in (*ROLES, "trace"))
    record = cell["record"]
    _, arm, device, precision = record["cell"]
    ident, reports = plain["identity"], plain["reports"]
    require(plain["schema"] == "split54-v1" and plain["timing"] is None
            and ident["backend"] == device and ident["precision"] == precision
            and ident["reference"] == "378cfb66ef6eb4cd50c93efdcd44cff34ac29d79"
            and ident["columns"] == [[1 - 2 * ((r & k).bit_count() % 2) for r in range(32)]
                                     for k in (5, 9, 17, 23)]
            and ident["targets"] == [[1 if (m >> r) & 1 else -1 for r in range(32)]
                                     for m in (0x2CC2F2D5, 0x9788B9C5)]
            and (ident["seed"], ident["rows"], ident["draws"]) == (7, 32, 7)
            and ident["roles"] == ["first", "repeat", "update", "restore"]
            and ident["target_indices"] == [0, 0, 1, 0] and digest(ident["oracle"]) == ORACLE
            and set(reports) == set(FAMILIES), "fixed rational oracle or lifecycle")
    require(digest(traced) == digest(dict(plain, provenance=dict(plain["provenance"], observer=True)))
            and graph["provenance"] == plain["provenance"] and digest(graph["reports"]) == digest(reports)
            and graph["replayed"] == {f: [True] * 4 for f in FAMILIES}
            and set(graph["rejected"]) == set(FAMILIES)
            and all("target length must match" in s for s in graph["rejected"].values()),
            "plain, marked or graph companion")
    require(trace["markers"] == 16 and trace["gdb"] == "17.1" and len(trace["events"]) == 800,
            "marker coverage")
    fmt = "f" if precision == "fp32" else "d"
    stride = struct.calcsize(fmt)
    atol = 2e-12 if precision == "fp64" else 5e-6
    store = "d" if precision == "fp64" else "f"
    stream = iter(trace["events"])
    controls, signed, maxima, crossings, peaks = [], [], [], [], []
    generations = {}
    count = Counter()
    epoch = 0

    def bits(value):
        return struct.pack("<" + fmt, value).hex()

    def event(kind, owner, cols):
        item = next(stream, None)
        require(item and (item["section"], item["kind"], item["epoch"], item["cols"],
                          item["route"], item["status"]) ==
                (section, kind, owner, cols, PRECISIONS.index(precision) + 1, 0), "ABI dispatch")
        return item

    def upload(cols, target):
        nonlocal epoch
        epoch += 1
        item = event("upload", epoch, cols)
        require(item["target"] == struct.pack("<32" + store, *target).hex(), "uploaded target")
        controls.append([cols, item["target"]])

    def execute(owner, cols, combos, reference, metric=0, high=0):
        peak = event("peak", owner, cols)
        execution = event("exec", owner, cols)
        peaks.append(peak["bytes"])
        desc = dict(descriptor(combos, metric), flags=4, cols=cols,
                    rank=[int(bool(metric)), metric, high, 0])
        generation = execution["g"]
        key = (owner if owner else -1 - section // 4, metric, desc["combo"])
        require(0 < peak["bytes"] <= 6144 * MIB and execution["same_owner"] is True
                and {k: v for k, v in peak.items() if k not in ("kind", "bytes")} ==
                {k: v for k, v in execution.items() if k not in ("kind", "table", "same_owner")}
                and all(execution[k] == v for k, v in desc.items())
                and generation > 0 and generations.setdefault(generation, key) == key,
                "preflight, plan or descriptor generation")
        table = execution["table"]
        if metric:
            fn = max if high else min
            indices = [fn(range(len(reference)), key=reference.__getitem__)]
            count["ranked_candidate_rows"] += len(reference)
            count["ranked_descriptor_words"] += len(desc["combo"])
            count["ranked_ties"] += reference.count(reference[indices[0]]) > 1
        else:
            indices = list(range(len(reference)))
            controls.append([desc, table])
        n = len(indices)
        combos_out = [v for i in indices for v in combos[i] + [0xffffffff] * (desc["arity"] - len(combos[i]))]
        expected = dict(rows=n, capacity=n, width=2, arity=desc["arity"], ids=indices, combo=combos_out,
                        families=[1] * n, ranks=list(range(n)), flags=[0] * n)
        require({k: v for k, v in table.items() if k != "bits"} == expected, "ABI row or tie identity")
        raw = bytes.fromhex(table["bits"])
        require(len(raw) == n * 2 * stride and (not metric or raw[stride:] == bytes(stride)),
                "result width or unused lane")
        pairs = list(struct.iter_unpack("<" + fmt * 2, raw))
        for index, pair in zip(indices, pairs, strict=True):
            for value in pair[:len(desc["ids"])]:
                require(math.isfinite(value) and abs(value - float(reference[index])) <= atol,
                        "rational score comparison")
                if family == "time_series" and len(combos[index]) == 2 and 4 in combos[index]:
                    require(bits(value) == "00" * stride, "invalid lag pair must be positive zero")
        return pairs, indices[0], generation

    for section in range(8):
        family = FAMILIES[section // 4]
        lifecycle = reports[family]
        require(len(lifecycle) == 4 and digest(lifecycle[0]) == digest(lifecycle[1])
                == digest(lifecycle[3]) != digest(lifecycle[2]), "repeat, update and restore")
        report = lifecycle[section % 4]
        backend = report["backend"]
        require(backend["selected_backend"] == backend["execution_placement"] == device
                and backend["requested_precision"] == backend["effective_precision"] == precision
                and backend["is_gpu"] is True, "public placement")
        target = ident["target_indices"][section % 4]
        case = ident["oracle"][family][target]
        threshold, tied, binary = ranking(report, case, fmt, atol)
        count["public_top_ties"] += tied
        obs = case["observed"]
        observed, _, _ = execute(0, 5, obs["combos"][4:], list(map(Fraction, obs["scores"][4:])))
        require(binary[8 * stride:] == b"".join(struct.pack("<" + fmt * 2, *p) for p in observed),
                "observed higher rows")
        hits = [[], []]
        for draw_index, draw in enumerate(case["draws"]):
            combos = draw["combos"]
            ref = list(map(Fraction, draw["scores"]))
            upload(4, draw["target"])
            raw, _, _ = execute(epoch, 4, [[i] for i in range(4)], list(map(Fraction, draw["raw"])))
            require(max(range(4), key=lambda i: max(map(abs, raw[i]))) == draw["winner"],
                    "source screening winner")
            upload(5, draw["target"])
            execute(epoch, 5, combos[:4], ref[:4])
            for col in range(2):
                gens, folded = [], []
                for high in (1, 0):
                    table, winner, generation = execute(epoch, 5, combos, ref, col + 1, high)
                    gens.append(generation)
                    value = table[0][0]
                    signed.append([winner, combos[winner], bits(value)])
                    folded.append(abs(value))
                require(gens[0] == gens[1], "changed signed projection")
                maximum = max(folded)
                maxima.append(bits(maximum))
                count["threshold_equalities"] += maximum == threshold
                count["negative_only"] += folded[0] < threshold <= folded[1]
                if maximum >= threshold:
                    hits[col].append(draw_index)
        require(hits == [case["events"]["full"]] * 2, "inclusive crossings")
        crossings.append(hits[0])
        p = (len(hits[0]) + 1) / 8
        require(report["permutations"][0]["p_values"] == dict.fromkeys(METRICS, fp(p))
                and report["decision"]["signal_detected"] is (p <= 5 / 8), "public decision")
    require(next(stream, None) is None and (epoch, len(peaks), len(signed), len(maxima)) ==
            (112, 344, 224, 112), "ABI coverage")
    require((count["ranked_candidate_rows"], count["ranked_descriptor_words"]) == (1568, 2240)
            and (count["public_top_ties"], count["ranked_ties"], count["threshold_equalities"],
                 count["negative_only"]) == (5, 56, 48, 16), "fixture discriminators")
    runtime = runtime_counts(trace, arm, device)
    expected = dict(uploads=epoch, peak_calls=len(peaks), executions=len(peaks), ranked=len(signed),
                    peak_range=[min(peaks), max(peaks)], ranked_candidate_rows=count["ranked_candidate_rows"],
                    ranked_descriptor_words=count["ranked_descriptor_words"], controls=digest(controls),
                    full_signed=digest(signed), maxima=digest(maxima), crossings=crossings, gdb=trace["gdb"],
                    graph_rejections=graph["rejected"], graph_confirmations=8, plain_equals_traced=True,
                    public=digest(reports), fixture=digest(ident), **runtime)
    require(digest(record["result"]) == digest(expected), "independently recomputed receipt")
    return peaks


def inspect(packet):
    require(set(packet) == {"format", "sources", "builds", "cells"} and packet["format"] == FORMAT,
            "bundle format")
    pins = study_pins(packet["sources"])
    build_pins(packet["builds"], pins)
    cells, groups, peaks = packet["cells"], [], []
    for (tag, identity), cell in zip(roster(), cells, strict=True):
        require(cell["tag"] == tag and cell["record"]["cell"] == identity, "cell roster")
        try:
            peaks.append(review_cell(cell, pins))
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise ValueError(f"{tag} failed review ({exc})") from exc
    for start in range(0, len(cells), 2):
        left, right = cells[start:start + 2]
        ref, direct = left["record"], right["record"]
        _, _, device, profile = ref["cell"]
        require(all(ref[k] == direct[k] for k in ("env", "kernel", "loader", "study")),
                "environment drift")
        a, b = ref["result"], direct["result"]
        require(a["selector_launches"] == 448 and b["selector_launches"] == 224
                and digest(dict(a, selector_launches=224)) == digest(b),
                "paired results or normalized launch schedule")
        require(peaks[start] == peaks[start + 1]
                and compact(left["trace"]["events"]) == compact(right["trace"]["events"]),
                "admission forecasts or ABI bytes differ")
        groups.append(dict(device=device, profile=profile, reference=a["selector_launches"],
                           candidate=b["selector_launches"], unchanged=a["normalized"],
                           scores=a["score_launches"], completed=a["sync_returns"], abi=a["abi"],
                           reports=a["public"], fixture=a["fixture"], graphs=a["graph_confirmations"],
                           ranked=a["ranked"], forecasts=a["peak_calls"], forecast_bytes=a["peak_range"],
                           forecast_sha256=digest(peaks[start]), full_signed=a["full_signed"],
                           maxima=a["maxima"], timing=None,
                           receipts=[c["private_sha256"]["record.json"] for c in (left, right)],
                           traces=[c["private_sha256"]["trace.json"] for c in (left, right)]))
    return dict(format=FORMAT, cells=len(cells), arm_order=ARMS, groups=groups,
                sources=sorted(packet["sources"]), builds=sorted(packet["builds"]),
                wheel_source=pins["SOURCE"], wheel=pins["WHEELS"]["default"][0],
                payload_sources=[pins["PINS"]["cuda", arm][0] for arm in ARMS],
                scope="Host entries within marked signed k=1 executions. Forecasts are preflights.",
                timing=None)


def read_bundle(path, expected):
    require(path.is_file() and path.stat().st_size <= 4 * MIB, "compressed size")
    with path.open("rb") as f:
        data = f.read(4 * MIB + 1)
    require(len(data) <= 4 * MIB and sha(data) == expected, "compressed SHA-256")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 * MIB)
    raw = decoder.decompress(data, max_length=16 * MIB)
    require(decoder.eof and not decoder.unused_data, "expected one bounded XZ stream")
    packet = json.loads(raw)
    require(compact(packet) == raw, "JSON encoding or duplicate keys")
    return packet


def main():
    parser = argparse.ArgumentParser(description="Review a pinned selector panel without GPU dependencies.")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--sha256", required=True, help="expected compressed SHA-256")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--source", metavar="NAME", help="emit one embedded source or build manifest")
    output.add_argument("--trace", metavar="TAG", help="emit a complete original trace")
    output.add_argument("--child", nargs=2, metavar=("TAG", "ROLE"), help="plain, traced, graph or record")
    output.add_argument("--table", action="store_true", help="emit a six-row tab-separated comparison")
    args = parser.parse_args()
    packet = read_bundle(args.bundle, args.sha256)
    result = inspect(packet)
    if args.source is not None:
        files = packet["sources"] | packet["builds"]
        require(args.source in files, "unknown source")
        sys.stdout.buffer.write(files[args.source].encode())
    elif args.trace is not None or args.child:
        tag, role = (args.trace, "trace") if args.child is None else args.child
        cells = {c["tag"]: c for c in packet["cells"]}
        require(tag in cells and role in (*ROLES, "record", "trace"), "unknown tag or role")
        sys.stdout.buffer.write(serialize(role, cells[tag][role]))
    elif args.table:
        print("device\tprofile\tsigned_calls\tref_selectors\tdirect_selectors\tscores\tcompleted_sync"
              "\tforecasts\tmin_bytes\tmax_bytes\tgraphs")
        for row in result["groups"]:
            print(row["device"], row["profile"], row["ranked"], row["reference"], row["candidate"],
                  row["scores"], row["completed"], row["forecasts"], *row["forecast_bytes"],
                  row["graphs"], sep="\t")
    else:
        print(json.dumps(dict(result, sha256=args.sha256), sort_keys=True))


if __name__ == "__main__":
    main()
