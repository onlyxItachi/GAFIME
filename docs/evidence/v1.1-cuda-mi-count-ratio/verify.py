"""Audit the Q84a installed CUDA receipts offline with Python 3.11+.

Run python3 -IBS verify.py --manifest-sha256 DIGEST [installed.jsonl.xz].
Use the independently recorded SHA256 of the ordered sha256sum listing of
the original files. Counts are per arm. This checks the recorded identities
and outputs without importing GAFIME or querying a device. Only the dyadic
boundary histograms are rebuilt. Permutation decisions are checked against
maxima recorded from direct CUDA rescoring with the same library.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path
import re
import struct

PINS = {
    "source": "3cee39fc1296963c113774c8704e0c2b18bddf9d",
    "tree": "2d4b1617458932b7aa0a0cd922bdad6b6eb522fe",
    "archive": "c37cf9caaaaca3a095ae4edaf5699d085c01ea64672e7b0605d2985b04304d5d",
    "python": "0c6cedde244da9ef1eae733fe683e325287efcdb15650481f529b0efd5f950f9",
    "wheel": "99103ec8ec236265e7d932045c3cdf67379630fe0eb6c075556adef7579d5c3f",
    "ext": "1c05cef879f616c66996cc5a2b06d48bd62d8572618a4882036fa2ad8e194d39",
    "features": "050b9285b9073835e8c00bfcd4228eb5559ee1b1111e39978dddbc6ac0a41a68",
    "receipt": "6e6557b56301bf585ed9ae1291d023f4ff95458ffc5d578e32123ddcfb451d3d",
    "off": {
        "build": "c5247c0966bcf3b66de3daa118df8a0b3c8545d0590dc7af47e2204bd80cfbfa",
        "lib": "265453d8d75c7b9f02436e541fc22216e16bf6a37b514b4783e4ae9781d237fc",
    },
    "on": {
        "build": "14fb2361aa9e808771d736a343d1ca4a96e9fff3716e68d2044b92d6e4041fee",
        "lib": "face2c3171806431f97239a53540b11c584ced8a166f1235156c41b96ac5d6c6",
    },
}
RUNNER = "c97bae8979a7d82e68b34a81ab1b13253dd88bb4df0b28584529ab47283783d3"
HELPER = "baa794829ac1116854d4f29175887a6bf3c7a4e28dfa0b03226f73cae66b9ef0"
DEVICE = dict(device_id=0, compute_major=8, compute_minor=9, multiprocessor_count=24)
GRAPH = dict(
    flags=0, max_captured_nodes=64, mode="stream_capture", stable_pointer_flags=1,
    supported=True, supports_device_ranking=True, supports_kernel_param_update=False,
    supports_memcpy_nodes=False,
)
GROUPS = ("basic", "family", "limits")
PROFILES = ("fp32", "fp64", "mixed")
BINS = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
MAX_RECORD = 128 * 1024
MAX_ARCHIVE = 18 * MAX_RECORD


def require(condition, label):
    if not condition:
        raise ValueError(label)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def names(tag):
    require(re.fullmatch("[a-z0-9]{1,64}", tag), "receipt tag")
    return [f"{tag}-{a}-{g}-{p}.json" for a in ("off", "on") for g in GROUPS for p in PROFILES]


def manifest(records):
    listing = "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in records.items())
    return sha256(listing.encode("ascii")).hexdigest()


def unpack(path, tag, digest):
    with path.open("rb") as archive:
        stream = archive.read(MAX_ARCHIVE + 1)
    require(len(stream) <= MAX_ARCHIVE, "compressed size")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    data = decoder.decompress(stream, max_length=MAX_ARCHIVE + 1)
    require(decoder.eof and not decoder.unused_data and decoder.check == lzma.CHECK_CRC64,
            "expected a single complete bounded XZ stream with CRC64")
    records = dict(zip(names(tag), data.splitlines(keepends=True), strict=True))
    require(manifest(records) == digest, "receipt manifest")
    return records


def workload(group, profile):
    """Reconstruct the exact declared case order independently of the runner."""
    def case(rows, width, graph, pattern="uniform", *, arity=1, bins=96, multi=False,
             draws=0, screen=False):
        return dict(rows=rows, width=width, graph=graph, pattern=pattern, arity=arity,
                    bins=bins, multi=multi, draws=draws, screen=screen, precision=profile)

    if group == "basic":
        for bins in BINS:
            for graph in (False, True):
                yield case(73741, 5, graph, bins=bins)
        for graph in (False, True):
            yield case(131079, 6, graph, "skew")
    elif group == "family":
        for graph in (False, True):
            yield case(131079, 4, graph, "masked", arity=2, multi=True)
            yield case(131072, 5, graph, "walsh", arity=5)
            yield case(131072, 4, graph, "constant", draws=3)
            yield case(131079, 4, graph, arity=2, multi=True, draws=3, screen=True)
            yield case(73755, 6, graph, arity=3, draws=3, screen=True)
    elif group == "limits":
        for n in (16, 73727, 73728, 73729, 131071, 131072, 131073):
            for graph in (False, True):
                yield case(n, 9, graph, "boundary", draws=3 if n == 131072 else 0)


def paired_records(records, tag):
    require(list(records) == names(tag), "receipt order")
    for group in GROUPS:
        for profile in PROFILES:
            suffix = f"{group}-{profile}.json"
            left, right = (records[f"{tag}-{arm}-{suffix}"] for arm in ("off", "on"))
            require(len(left) <= MAX_RECORD, suffix)
            record = json.loads(left)
            cases = record.pop("cases")
            header = dict(arm="off", device=DEVICE, graph=GRAPH, group=group, helper=HELPER,
                          pins=PINS, profile=profile, runner=RUNNER, schema="q84a-1")
            require(encode(record) == encode(header), f"{suffix} provenance")
            # Canonical byte equality detects duplicate keys, extra lines and signed zero drift.
            require(encode(dict(header, cases=cases)) + b"\n" == left, f"{suffix} off")
            require(encode(dict(header, cases=cases, arm="on")) + b"\n" == right, f"{suffix} on")
            require(encode([c["config"] for c in cases]) == encode(list(workload(group, profile))),
                    f"{suffix} workload")
            yield cases


def boundary(n, bins, changed, ref):
    """Rebuild a joint table from runs in integer units of 1/256."""
    # Exclusive row stops and the two signals before target replacement.
    runs = [(1, 0, 0), (8, 0, 3), (16, 256, 256)]
    if n != 16:
        runs = [
            (1, 0, 0),
            (64, 0, 3),
            (128, 3, 0),
            (193, 3, 3),
            (259, 3, 128),
            ((n + 259) // 2, 128, 128),
            (n, 256, 256),
        ]
    col = ref["column"]
    # On the 16-row control a prefix length of 63 or more retains the last row.
    end = min(n, (n, 0, 1, 2, 63, 64, 65, 66, n - 1)[col])
    # The replacement omits row zero and inserts 2^20 on the last row.
    pairs = []
    start = 0
    for stop, x, y in runs:
        length = min(stop, end, n - changed) - max(start, changed)
        feature = y if 1 <= col <= 7 else x
        if length > 0:
            pairs.append((length, feature, x if changed else y))
        if changed and stop == n and end == n:
            pairs.append((1, feature, 1 << 28))
        start = stop

    def bucket(axis, value):
        lo = min(row[axis] for row in pairs)
        hi = max(row[axis] for row in pairs)
        return 0 if hi == lo else min(bins - 1, (value - lo) * bins // (hi - lo))

    joint, a, b = Counter(), Counter(), Counter()
    for count, x, y in pairs:
        i, j = bucket(1, x), bucket(2, y)
        joint[i, j] += count
        a[i] += count
        b[j] += count
    buf = bytearray(4 * bins * bins)
    for (i, j), count in joint.items():
        struct.pack_into("<I", buf, 4 * (i * bins + j), count)
    total = sum(joint.values())
    require(ref["n"] == total, "finite population")
    require(ref["active"] == [len(a), len(b), len(joint)], "active cells")
    require(ref["sha"] == sha256(buf).hexdigest(), "boundary histogram")
    m = min(len(a), len(b))
    score = 0.0
    if m > 1:
        info = math.fsum(
            k * math.log(k * total / (a[i] * b[j])) for (i, j), k in joint.items()
        )
        bias = (len(a) - 1) * (len(b) - 1) / 2
        score = max(0.0, info - bias) / (total * math.log(m))
    require(abs(score - ref["score"]) <= 2e-15, "boundary reference")


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def ranking(report, draws, config, counts):
    ids, combos = report["ids"], report["combos"]
    scores = report["scores"]
    n = len(scores)
    require(len(set(ids)) == len(ids) == len(combos) == n, "candidate IDs")
    width = config["width"]
    available = width - int(config["screen"])
    cap = max(8, width)
    chunks = {1: width}
    capped = []
    for k in range(2, config["arity"] + 1):
        size = math.comb(available, k)
        chunks[k] = min(cap, size)
        if size > cap:
            capped.append(f"k={k} combinations capped by max_combinations_per_k.")
    require(Counter(map(len, combos)) == chunks, "bounded candidate counts by arity")
    require(report["warnings"] == capped, "cap warnings")
    require(all(len(c) == len(set(c)) and all(type(i) is int and 0 <= i < width for i in c)
                for c in combos), "candidate columns")
    require(len({tuple(sorted(c)) for c in combos}) == n, "duplicate candidate")
    require(len(report["diagnostics"]) == n, "diagnostics")
    # Multi-metric columns are R2, MI, Pearson. Only Pearson is two-sided.
    strengths = [[v if j != 2 else abs(v) for j, v in enumerate(r)] for r in scores]
    order = sorted(range(n), key=lambda i: (-max(strengths[i]), ids[i], i))
    require(report["order"] == order, "ranking")
    signal = report["decision"]["signal_detected"]
    if not config["draws"]:
        require(draws is None and not report["tested"] and signal, "no draws")
        return
    maxima = draws["maxima"]
    require(len(maxima) == len(draws["draws"]) == config["draws"] == 3, "draws")
    require(all(len(row) == len(scores[0]) and all(math.isfinite(v) and v >= 0 for v in row)
                for row in maxima), "maxima layout")
    require(all(len(pair) == 2 and all(map(is_digest, pair)) for pair in draws["draws"]),
            "draw target and score digests")
    expected = []
    for i in order[:3]:
        values = []
        for j, observed in enumerate(strengths[i]):
            null = [row[j] for row in maxima]
            counts["ties"] += null.count(observed)
            values.append((1 + sum(v >= observed for v in null)) / (len(null) + 1))
        expected.append([f"interaction:{ids[i]}", combos[i], values])
        counts["pvalues"] += len(values)
    require(expected == report["tested"], "inclusive maxT or tested subset")
    require(signal == any(min(t[2]) <= 0.25 for t in expected), "decision")
    counts["draws"] += len(maxima)


def check_target(config, changed, proof, counts, errors):
    profile = config["precision"]
    fp32 = profile == "fp32"
    limit = 3e-7 if fp32 else 2e-15
    report = proof["actual"]
    scores, combos = report["scores"], report["combos"]
    mi = int(config["multi"])
    require(all(len(row) == 1 + 2 * mi for row in scores), "metric width")
    values = [v for row in scores for v in row]
    require(all(map(math.isfinite, values)), "nonfinite score")
    raw = struct.pack(f"<{len(values)}{'f' if fp32 else 'd'}", *values)
    require(report["raw"] == sha256(raw).hexdigest(), "score bytes")
    ranking(report, proof["draws"], config, counts)
    n = config["rows"]
    bins = max(b for b in BINS if b <= config["bins"] and (b == 2 or 8 * b * b <= n))
    refs = proof["reference"]
    columns = sorted(ref["column"] for ref in refs)
    require(columns == list(range(config["width"])), "unary coverage")
    for ref in refs:
        require(ref["bins"] == bins and 0 <= ref["n"] <= n, "bin selection")
        ax, ay, occupied = ref["active"]
        require(is_digest(ref["sha"]) and 0 <= min(ax, ay) <= max(ax, ay) <= bins
                and max(ax, ay) <= occupied <= min(ref["n"], ax * ay), "histogram dimensions")
        require(ref["n"] > 0 or occupied == 0, "empty population")
        if config["pattern"] == "boundary":
            boundary(n, bins, changed, ref)
            counts["boundary"] += 1
        elif config["pattern"] != "masked":
            require(ref["n"] == n, "finite population")
        actual = scores[combos.index([ref["column"]])][mi]
        delta = abs(actual - ref["score"])
        require(delta == ref["delta"] and delta <= limit, "unary MI")
        errors[profile] = max(errors[profile], delta)
    if config["pattern"] == "constant":
        if changed:
            require(report["decision"]["signal_detected"], "restored signal")
        else:
            require(all(row == [0] for row in scores) and proof["draws"]["maxima"] == [[0]] * 3
                    and all(t[2] == [1] for t in report["tested"]), "constant control")
    elif config["pattern"] == "masked" and not changed:
        require(all(d == [0, True] for d in report["diagnostics"]), "paired masks")
        require(all(row[mi] == 0 for combo, row in zip(combos, scores, strict=True) if 1 in combo),
                "insufficient pairs")
    elif config["pattern"] == "walsh":
        planted = {0} if changed else set(range(config["width"]))
        perfect = 1 - 1 / (2 * n * math.log(2))
        for combo, row in zip(combos, scores, strict=True):
            expected = perfect if set(combo) == planted else 0.0
            require(abs(row[mi] - expected) <= limit, "balanced signs")
            counts["walsh_higher"] += len(combo) > 1
    counts.update(reports=1, scores=len(values), mi=len(scores), unary=len(refs))
    counts["warnings"] += len(report["warnings"])


def verify(records, tag):
    counts = Counter()
    errors = dict.fromkeys(PROFILES, 0.0)
    input_hashes = {}
    for cases in paired_records(records, tag):
        twins = {}
        for item in cases:
            config = item["config"]
            graph = config.pop("graph")
            # Seed, storage, distribution and shape determine the inputs. In particular,
            # FP32 and mixed share bytes, as do all ceilings on the same basic input.
            key = (config["precision"] == "fp64", config["pattern"], config["rows"], config["width"])
            inputs = item["inputs"]
            require(len(inputs) == len(set(inputs)) == 3 and all(map(is_digest, inputs)),
                    "feature and target digests")
            require(input_hashes.setdefault(key, inputs) == inputs, "matched inputs")
            first, second = item["proof"]
            require(first["actual"]["raw"] != second["actual"]["raw"], "replacement")
            for changed, proof in enumerate(item["proof"]):
                require(proof["actual"].pop("graph") is graph, "graph marker")
                check_target(config, changed, proof, counts, errors)
            key = encode(config)
            if graph:
                require(twins.pop(key) == encode(item), "graph versus direct")
            else:
                require(key not in twins, "duplicate case")
                twins[key] = encode(item)
            counts.update(cases=1, graph_cases=int(graph))
        require(not twins, "missing graph case")
    expected = Counter(
        cases=138,
        graph_cases=69,
        reports=276,
        scores=2676,
        mi=2268,
        unary=1704,
        boundary=756,
        walsh_higher=264,
        draws=144,
        pvalues=216,
        ties=66,
        warnings=48,
    )
    require(counts == expected, "coverage")
    return dict(source=PINS["source"], tree=PINS["tree"], per_arm=counts,
                max_unary_error=errors, manifest_sha256=manifest(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    archive = Path(__file__).with_name("installed.jsonl.xz")
    parser.add_argument("archive", nargs="?", type=Path, default=archive)
    parser.add_argument("--tag", default="q84")
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    records = unpack(args.archive, args.tag, args.manifest_sha256)
    print(json.dumps(verify(records, args.tag), sort_keys=True))
