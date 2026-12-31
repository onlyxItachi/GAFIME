"""Review a portable signed-maximum experiment bundle with CPython 3.11+ and its standard library.

    python3 -IBS review.py fold76.json.xz --sha256 NEW --against fold62.json.xz OLD
    python3 -IBS review.py fold62.json.xz --sha256 DIGEST --trace f62-r-mixed-a3
    python3 -IBS review.py fold62.json.xz --sha256 DIGEST --source split54/worker.py

Supply the compressed digest from a separately held receipt. The default output
is a JSON summary. The options write one verified item to stdout with no extra
bytes. Embedded acquisition sources are data. Nothing in the archive is run.

The trace bytes retain the original hash. The three child reports use relative
payload names. Their hashes and the portable record hash cover those redacted
copies. Original private hashes preserve lineage for custodians with the
original files. They cannot authenticate omitted paths or logs offline.

The public reports and bounded ABI tables were observed. Full signed winners,
draw maxima and crossing sets are offline reconstructions. Process-local launch
labels count host calls within ranked executions. The separate graph check
concerns the compiled report. Generated null queries clear graph requests.
This study contains no measurements of elapsed time or device allocations.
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


LEGACY_FORMAT = "gafime-fold62-1"
FORMAT = "gafime-fold76-1"
LEGACY_PINS = {
    "fold62/SOURCES.sha256": "783e0e0da3e7938ee67aaada36638e80e73800891fae98289c38235ac8c99751",
    "split54/worker.py": "9ad5b5bd436f71d788e2a6b5320501237047d897b7ba2f7267f8fecdbe7d56be",
    "split54-observe/verify.py": "548dca30e9ac02115f519a26dc4c2d122dd76b745ff8d66f3e4443c19b349c29",
    "du52-controls/stage.py": "9dc85decc7237fa5711647a79df7c583533f4c40d44b68d83b8b2b9dd9580e86",
}
PINS = {
    "fold76/SOURCES.sha256": "619c49e1dfe3e0877e4f0258abf2b4584d29fd25d839a0d40f4011a1b855529a",
    "split54/worker.py": "9ad5b5bd436f71d788e2a6b5320501237047d897b7ba2f7267f8fecdbe7d56be",
    "split54-observe/verify.py": "548dca30e9ac02115f519a26dc4c2d122dd76b745ff8d66f3e4443c19b349c29",
    "du76-payloads/stage.py": "ef8c3f5faa94eec9961a330cf17d63c1c1507ae7d1e8b9ec9f5abccb8516ac3c",
}
ORACLE = "fd078009ab4dffdfd778dcf1cf670be1ca2355c73ecd7cd90b0824fdee54e5bc"
FAMILIES = ("decision_path", "time_series")
METRICS = ("pearson", "spearman")
PRECISIONS = ("fp32", "mixed", "fp64")
ARMS = (("default", "off"), ("default", "on"), ("split", "off"), ("split", "on"))
ROLES = ("plain", "traced", "graph")
TRACE_KEYS = ("events", "runtime")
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


def roster(legacy=False):
    prefix = "f62" if legacy else "f76"
    for device in ("cuda", "rocm"):
        for precision in PRECISIONS:
            for i, (host, replay) in enumerate(ARMS):
                yield f"{prefix}-{device[0]}-{precision}-a{i}", [host, replay, device, precision]


def payload_name(device, replay):
    return f"{device}/{replay}/libgafime_{device}_v1.so"


def study_pins(sources, legacy=False):
    pins = dict(LEGACY_PINS if legacy else PINS)
    prefix, native = ("fold62/", "du52-controls/") if legacy else ("fold76/", "du76-payloads/")
    manifest = sources[prefix + "SOURCES.sha256"]
    seal = pins[prefix + "SOURCES.sha256"]
    require(sha(manifest.encode()) == seal, "source manifest")
    for line in manifest.splitlines():
        value, name = line.split("  ")
        pins[prefix + name] = value
    require({k: sha(v.encode()) for k, v in sources.items()} == pins, "acquisition sources")

    def literals(name, keys):
        # Read only the pinned literal declarations. Never import or evaluate a module.
        return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(sources[name]).body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id in keys}

    return (literals(prefix + "stage.py", {"WHEELS", "SOURCE", "ARCHIVE", "GDB_SHA", "PY_SHA"}),
            literals(native + "stage.py", {"PINS", "SOURCE", "TREE", "ARCHIVE"}), seal, 2 if legacy else 1)


def provenance(cell, pins, plain):
    record = cell["record"]
    host, replay, device, _ = record["cell"]
    wheels, native, seal, _ = pins
    wheel, ext, features, receipt = wheels["WHEELS"][host]
    lib, roster_hash, launch, sync = native["PINS"][device, replay]
    name = payload_name(device, replay)
    extension = "gafime_py.cpython-315-x86_64-linux-gnu.so"
    expected = dict(source=wheels["SOURCE"], archive=wheels["ARCHIVE"], wheel=wheel,
                    native=ext, features=features, receipt=receipt, native_name=extension,
                    python=wheels["PY_SHA"], gdb=wheels["GDB_SHA"], library=lib,
                    payload=[native[k] for k in ("SOURCE", "TREE", "ARCHIVE")],
                    build_manifest=roster_hash, path=name, launch=launch, sync=sync)
    require(record["info"] == expected and record["study"] == seal,
            "source and artifact identity")
    meta = plain["provenance"]
    require(meta["accelerator_path"] == name and meta["accelerator_sha256"] == lib
            and meta["native_sha256"] == ext and meta["native_name"] == extension
            and meta["runner_sha256"] == PINS["split54/worker.py"]
            and meta["python_sha256"] == wheels["PY_SHA"] and meta["observer"] is False
            and meta["abi"] == "cpython-315" and meta["affinity"] == [2]
            and all(record["env"][k] == v for k, v in meta["environment"].items()),
            "installed worker provenance")


def restore(cell, objects, used):
    def resolve(ref):
        used.add(ref)
        return objects[ref]

    children = {}
    for role in ROLES:
        child = dict(cell[role])
        for key in (("reports",) if role == "graph" else ("reports", "identity")):
            child[key] = resolve(child[key])
        children[role] = child
    trace = dict(cell["trace"])
    for key in TRACE_KEYS:
        trace[key] = resolve(trace[key])
    children["trace"] = trace
    record = cell["record"]
    original = cell["private_sha256"]
    require(set(original) == {*ORIGINALS, "record.json", "guard.log"}
            and all(re.fullmatch("[a-f0-9]{64}", val) for val in original.values()),
            "private receipt inventory")
    require(cell["guard"] == dict(rc=0, reason=None, tag=cell["tag"], record=original["record.json"]),
            "guard acceptance")
    files = {k + ".json": sha(serialize(k, v)) for k, v in children.items()}
    require(files == record["files"] and original["trace.json"] == files["trace.json"]
            and cell["record_sha256"] == sha(serialize("record", record)), "portable checksums")
    return (children[k] for k in (*ROLES, "trace"))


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


def runtime_counts(trace, split, replay, hip, width):
    selectors, labels = {}, {1: set(), 2: set()}
    scores = fences = omissions = 0
    normalized = []
    signed = [(i, e["rank"]) for i, e in enumerate(trace["events"])
              if e["kind"] == "exec" and e["rank"][0]]
    for (i, (_, metric, high, _)), row in zip(signed, trace["runtime"], strict=True):
        calls = row["calls"]
        require(row["event"] == i and all(type(v) is int and 0 <= v <= 64 for v in calls),
                "ranked call labels")
        kernels = [v for v in calls if v]
        score, select = kernels[:-width], kernels[-width:]
        omitted = replay and not high
        require(len(score) == (0 if omitted else 2 - int(split))
                and len(set(select)) == width and select == selectors.setdefault(high, select),
                "ranked score or selection launches")
        labels[metric].update(score)
        require(calls == [0] * (hip and high) + score + [0] + select + [0] * (1 + hip),
                "ranked score and selector fence order")
        zeros = [[j, 0] for j, val in enumerate(calls) if val == 0]
        require(row["completed"] == zeros, "missing or failed synchronization")
        scores += len(score)
        fences += len(zeros)
        omissions += int(omitted)
        normalized.append([i, calls if high else calls[len(score):]])
    require(labels[1] and labels[2] and labels[1].isdisjoint(labels[2])
            and set(selectors[0]).isdisjoint(selectors[1])
            and (labels[1] | labels[2]).isdisjoint(selectors[0] + selectors[1]),
            "process-local kernel roles")
    require(len(signed) == 224 and fences == (784 if hip else 448)
            and omissions == (112 if replay else 0), "ranked runtime coverage")
    return dict(score_launches=scores, selector_launches=width * len(signed), sync_returns=fences,
                score_omissions=omissions, normalized=digest(normalized), abi=digest(trace["events"]))


def review_cell(cell, objects, pins, used):
    plain, traced, graph, trace = restore(cell, objects, used)
    record = cell["record"]
    host, toggle, device, precision = record["cell"]
    split = host == "split"
    provenance(cell, pins, plain)
    ident, reports = plain["identity"], plain["reports"]
    require(plain["schema"] == "split54-v1" and plain["timing"] is None
            and ident["backend"] == device and ident["precision"] == precision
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
            unary, _, _ = execute(epoch, 5, combos[:4], ref[:4])
            start = 4 if split else 0
            metric_pairs = []
            for col in range(2):
                pair, gens, folded = [], [], []
                for high, fn in ((1, max), (0, min)):
                    result, local, generation = execute(epoch, 5, combos[start:], ref[start:], col + 1, high)
                    gens.append(generation)
                    value = result[0][0]
                    pair.append((local, value))
                    # Earlier rows win exact ties. Higher-plan IDs are local.
                    choices = [(i, unary[i][col]) for i in range(start)] + [(start + local, value)]
                    winner, score = fn(choices, key=lambda p: p[1])
                    require(winner == fn(range(7), key=ref.__getitem__), "complete signed winner")
                    count["family_ties"] += ref.count(ref[winner]) > 1
                    count["unary_higher_ties"] += winner < 4 and ref[winner] in ref[4:]
                    count["unary_winners"] += winner < 4
                    signed.append([winner, combos[winner], bits(score)])
                    folded.append(abs(score))
                require(gens[0] == gens[1], "changed signed projection")
                metric_pairs.append([(idx, bits(val)) for idx, val in pair])
                maximum = max(folded)
                maxima.append(bits(maximum))
                count["threshold_equalities"] += maximum == threshold
                count["negative_only"] += folded[0] < threshold <= folded[1]
                if maximum >= threshold:
                    hits[col].append(draw_index)
                if split:
                    without_low = max(abs(pair[0][1]), *(abs(row[col]) for row in unary))
                    critical = without_low < threshold <= maximum
                    require(critical == (draw_index in case["events"]["full"]
                                         and draw_index not in case["events"]["without_negative_higher"])
                            and (not critical or pair[1][1] < 0), "higher-only negative witness")
                    count["higher_low_required"] += critical
            count["metric_pairs_identical"] += sum(a == b for a, b in zip(*metric_pairs, strict=True))
        require(hits == [case["events"]["full"]] * 2, "inclusive crossings")
        crossings.append(hits[0])
        p = (len(hits[0]) + 1) / 8
        require(report["permutations"][0]["p_values"] == dict.fromkeys(METRICS, fp(p))
                and report["decision"]["signal_detected"] is (p <= 5 / 8), "public decision")
    require(next(stream, None) is None and (epoch, len(peaks), len(signed), len(maxima)) ==
            (112, 344, 224, 112), "ABI coverage")
    require((count["public_top_ties"], count["family_ties"], count["unary_higher_ties"],
             count["unary_winners"], count["threshold_equalities"], count["negative_only"]) ==
            (5, 56, 24, 174, 48, 16), "fixture discriminators")
    if split:
        require((count["ranked_ties"], count["higher_low_required"], count["metric_pairs_identical"]) ==
                (94, 8, 112), "split discriminators")
    runtime = runtime_counts(trace, split, toggle == "on", device == "rocm", pins[3])
    expected = dict(uploads=epoch, peak_calls=len(peaks), executions=len(peaks), ranked=len(signed),
                    peak_range=[min(peaks), max(peaks)], ranked_candidate_rows=count["ranked_candidate_rows"],
                    ranked_descriptor_words=count["ranked_descriptor_words"], controls=digest(controls),
                    full_signed=digest(signed), maxima=digest(maxima), crossings=crossings, gdb=trace["gdb"],
                    graph_rejections=graph["rejected"], graph_confirmations=8, plain_equals_traced=True,
                    public=digest(reports), fixture=digest(ident), **runtime)
    require(digest(record["result"]) == digest(expected), "independently recomputed receipt")
    return count


def inspect(packet):
    require(set(packet) == {"format", "sources", "objects", "cells"}
            and packet["format"] in (LEGACY_FORMAT, FORMAT),
            "bundle format")
    objects, cells = packet["objects"], packet["cells"]
    legacy = packet["format"] == LEGACY_FORMAT
    pins = study_pins(packet["sources"], legacy)
    require(all(sha(compact(v)) == k for k, v in objects.items()), "object digest")
    used, groups, counts = set(), [], []
    for (tag, identity), cell in zip(roster(legacy), cells, strict=True):
        require(cell["tag"] == tag and cell["record"]["cell"] == identity, "cell roster")
        try:
            counts.append(review_cell(cell, objects, pins, used))
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise ValueError(f"{tag} failed review ({exc})") from exc
    require(used == objects.keys(), "unused evidence objects")
    for start in range(0, len(cells), 4):
        group = cells[start:start + 4]
        records = [c["record"] for c in group]
        results = [r["result"] for r in records]
        for key in ("env", "kernel", "loader", "study"):
            require(all(r[key] == records[0][key] for r in records), "unmatched " + key)
        for key in ("public", "fixture", "full_signed", "maxima", "controls", "crossings",
                    "graph_rejections", "gdb"):
            require(all(r[key] == results[0][key] for r in results), "arm drift in " + key)
        for left, right in ((0, 1), (2, 3)):
            require(group[left]["trace"]["events"] == group[right]["trace"]["events"]
                    and results[left]["normalized"] == results[right]["normalized"]
                    and counts[start + left] == counts[start + right], "native replay drift")
        require([r["score_launches"] for r in results] == [448, 224, 224, 112]
                and [r["ranked_candidate_rows"] for r in results] == [1568, 1568, 672, 672],
                "factorial launch and row counts")
        groups.append(dict(device=records[0]["cell"][2], precision=records[0]["cell"][3],
                           public_sha256=results[0]["public"], full_signed_sha256=results[0]["full_signed"],
                           maxima_sha256=results[0]["maxima"], split_checks=counts[start + 3],
                           score_launches=[r["score_launches"] for r in results],
                           selector_launches_per_cell=results[0]["selector_launches"],
                           sync_returns_per_cell=results[0]["sync_returns"]))
    return dict(format=packet["format"], cells=len(cells), arm_order=ARMS, groups=groups, timing=None,
                crossings=cells[0]["record"]["result"]["crossings"], sources=sorted(packet["sources"]),
                wheel_source=pins[0]["SOURCE"], payload_source=[pins[1]["SOURCE"], pins[1]["TREE"]])


def read_bundle(path, expected):
    require(path.stat().st_size <= 4 * MIB, "compressed size")
    data = path.read_bytes()
    require(sha(data) == expected, "compressed SHA-256")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 * MIB)
    raw = decoder.decompress(data, max_length=16 * MIB)
    require(decoder.eof and not decoder.unused_data, "expected one bounded XZ stream")
    packet = json.loads(raw)
    require(compact(packet) == raw, "JSON encoding or duplicate keys")
    return packet


def compare(new, old):
    require(new["format"] == FORMAT and old["format"] == LEGACY_FORMAT, "panel order")
    for current, earlier in zip(new["cells"], old["cells"], strict=True):
        a, b = current["record"], earlier["record"]
        for field in ("cell", "env", "kernel", "loader"):
            require(a[field] == b[field], "different " + field)
        x, y = a["result"], b["result"]
        require(x.keys() == y.keys(), "different derived fields")
        for field in x.keys() - {"normalized", "selector_launches"}:
            require(x[field] == y[field], current["tag"] + " changed " + field)
        require(x["selector_launches"] == 224 and y["selector_launches"] == 448,
                "unexpected selector change")


def main():
    parser = argparse.ArgumentParser(description="Review a pinned bundle without GPU dependencies.")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--sha256", required=True, help="expected compressed SHA-256")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--source", metavar="NAME", help="print one embedded acquisition text file")
    output.add_argument("--trace", metavar="TAG",
                        help="emit a complete original trace")
    output.add_argument("--against", nargs=2, metavar=("BUNDLE", "SHA256"),
                        help="also verify the earlier panel and check matched outcomes")
    args = parser.parse_args()
    packet = read_bundle(args.bundle, args.sha256)
    result = inspect(packet)
    if args.against is not None:
        earlier, digest = args.against
        old = read_bundle(Path(earlier), digest)
        inspect(old)
        compare(packet, old)
        result["paired"] = dict(earlier_sha256=digest, matches=len(old["cells"]))
    if args.source is not None:
        require(args.source in packet["sources"], "unknown acquisition source")
        sys.stdout.buffer.write(packet["sources"][args.source].encode())
    elif args.trace is not None:
        cell = next((c for c in packet["cells"] if c["tag"] == args.trace), None)
        require(cell is not None, "unknown cell")
        *_, trace = restore(cell, packet["objects"], set())
        sys.stdout.buffer.write(serialize("trace", trace))
    else:
        print(json.dumps(dict(result, sha256=args.sha256), sort_keys=True))


if __name__ == "__main__":
    main()
