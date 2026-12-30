"""Replay tag study stdout from 50ee40acd7410d71f59e7c2e56fc9c4dbc099042.

Pass CHECK.jsonl alone or add --benches DIR with bench-{launch}-{case}.jsonl.
Only emitted data can be replayed. Require external launch receipts for successful
exits, binary and source identity, execution order, device placement and guards.
"""

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import median

# Ordered shapes, CPU route counts, input FNV and CPU joint-hash fold.
# Regression pins from pre-timing check SHA-256
# 6d2d8ae21a03712185fc40f0d5d07fb59d8fa63cb181621c92b53fe2a94b8b95.
# Native words may depend on the compiler or device. Bind each bench to its check.
CASES = {
    "stale_range": ([6, 1, 1, 1, 5], [0, 4, 0, 0, 1], 3765862757898866621, 13860175941904623053),
    "stale_decision": ([6, 1, 1, 1, 21], [0, 21, 0, 0, 0], 14112940171737066301, 8489144069881020802),
    "stale_margin": ([6, 1, 1, 1, 4], [0, 4, 0, 0, 0], 2260575208379970981, 6444663287344628083),
    "mask_unary": ([8, 4, 1, 4, 6], [0, 1, 6, 8, 9], 17056505735747282977, 10655195799470167765),
    "mask_pair": ([8, 4, 2, 3, 6], [0, 1, 6, 3, 8], 14376317005678317092, 2517731129044530911),
    "span": ([6, 3, 1, 3, 4], [0, 4, 0, 0, 8], 3861994320097811878, 15461384147813927047),
    "ties": ([4, 2, 1, 2, 4], [0, 8, 0, 0, 0], 7693610914033991714, 682864248085597597),
    "third": ([257, 8, 3, 8, 4], [0, 32, 0, 0, 0], 15764855394539093239, 7960180722697936117),
    "fourth": ([257, 8, 4, 8, 4], [0, 32, 0, 0, 0], 11038136679719602923, 12713268555227134951),
    "ordered_overflow": ([8, 6, 5, 2, 6], [0, 1, 7, 2, 2], 15432047048957874273, 15739700707845656051),
    "u_tiny": ([257, 12, 1, 12, 3], [0, 36, 0, 0, 0], 674489863186961844, 5582882130211903209),
    "u_dense": ([16391, 40, 1, 40, 9], [0, 360, 0, 0, 0], 8313062229852043977, 3574962503945861229),
    "pair_dense": ([32771, 24, 2, 48, 9], [0, 432, 0, 0, 0], 1827190536686232970, 10876062846856010087),
    "five_dense": ([32771, 24, 5, 48, 9], [0, 432, 0, 0, 0], 8480696528169486338, 5088084465936391125),
    "five_tall": ([131083, 16, 5, 8, 13], [0, 104, 0, 0, 0], 7538571753690600339, 17773775172361640461),
    "five_wide": ([8197, 64, 5, 240, 5], [0, 1200, 0, 0, 0], 10013792512438234853, 795168856430776051),
    "pair_skew": ([65537, 16, 2, 16, 9], [0, 144, 0, 0, 0], 10810199865071247023, 6016986400252928253),
    "pair_masked": ([32771, 24, 2, 48, 9], [0, 0, 373, 59, 0], 7764159191691604190, 7461813080412259791),
}
TIMED = tuple(CASES)[10:]
ARMS = ("native", "grid", "recount", "reuse")
PAIRS = ((1, 3), (0, 1), (1, 2), (2, 3), (0, 3))
MODES = ("resident", "transfer")
METRICS = ("host_us", "event_us", "event_prepare_us", "event_score_us")
ESTIMATOR = "paired-ratio-of-launch-medians-v1"
BASE = "case shape input_fnv scores_fnv "
MASK = 2**64 - 1
EPS = 2e-13


def need(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def real(token):
    x = float(token)
    need(math.isfinite(x), "nonfinite JSON number")
    need(x or not token.lower().split("e")[0].strip("-.0"), "float underflow")
    return x


def load(path, count):
    need(path.is_file() and not path.is_symlink(), f"{path}: require regular file")
    with path.open("rb") as stream:
        raw = stream.read(262145)
    lines = raw.split(b"\n")
    need(len(raw) <= 262144 and len(lines) == count + 1 and not lines[-1], f"{path}: framing")
    rows = [
        json.loads(s.decode("utf8"), object_pairs_hook=unique, parse_constant=real, parse_float=real)
        for s in lines[:-1]
    ]
    return rows, hashlib.sha256(raw).hexdigest()


def fields(obj, keys, where):
    need(type(obj) is dict and obj.keys() == set(keys.split()), f"{where}: fields")


def uint(x):
    return type(x) is int and 0 <= x <= MASK


def vector(obj, size, where):
    need(type(obj) is list and len(obj) == size, f"{where}: vector length")
    return obj


def ints(obj, size, where):
    need(all(map(uint, vector(obj, size, where))), f"{where}: integer vector")
    return obj


def device(row):
    fields(row, "cuda device sm multiprocessors driver runtime toolkit", "CUDA")
    label = row["cuda"]
    need(type(label) is str and label.isprintable() and label.strip(), "CUDA name")
    for key, value in row.items():
        if key != "cuda":
            need(uint(value) and int(key != "device") <= value < 2**31, f"CUDA {key}")
    return row


def core(row, name):
    shape, _, given, _ = CASES[name]
    need(row["case"] == name and ints(row["shape"], 5, name) == shape, f"{name}: case/shape")
    need(uint(row["input_fnv"]) and row["input_fnv"] == given, f"{name}: input")
    need(uint(row["scores_fnv"]), f"{name}: score digest")
    return shape


def fnv(words):
    h = 14695981039346656037
    for w in words:
        h = ((h ^ w) * 1099511628211) & MASK
    return h


def small(x, y=None):
    # Independently specified bin partitions of the tiny paired populations.
    # A character is one occupied bin. Omitted y denotes distinct values.
    n = len(x)
    y = range(n) if y is None else y
    nx, ny, cells = Counter(x), Counter(y), Counter(zip(x, y, strict=True))
    info = sum(m * math.log(n * m / (nx[a] * ny[b])) for (a, b), m in cells.items())
    bias = (len(nx) - 1) * (len(ny) - 1) / 2
    return max(0, info - bias) / (n * math.log(min(len(nx), len(ny))))


def controls(name, scores, n):
    b = small("aaabbb", "000111")
    rare = small("aaabbb", "000001")
    if name == "stale_decision":
        expected = [rare] + [b] * 20
        need(len(set(scores[1:])) == 1 and scores[1] > scores[0] > 0, "stale decision")
    elif name == "stale_range":
        expected = [0, b, b, 0, 0]
        need(scores[1] == scores[2], "repeated gather")
    elif name == "stale_margin":
        expected = [b, small("aaabbb", "000011"), rare, b]
    elif name == "ties":
        expected = [small("aabb", "0011")] * 8
        need(len(set(scores)) == 1, "ties: native words disagree")
    elif name == "span":
        expected = [0] * 4 + [b] + [0] * 7
    elif name in ("third", "fourth", "five_dense", "five_wide"):
        expected = [0] * len(scores)
    elif name in ("mask_unary", "mask_pair", "ordered_overflow"):
        # Draws 0..2 have unique finite targets. Draw 3 repeats two classes.
        # Draw 4 is empty. Draw 5 repeats draw 0.
        split = "00001111"
        a = small("abbcd")
        shared = [a, a, small("abbcc"), small("abcdbd", "001111")]
        zero = [0] * 4
        columns = {
            "mask_unary": [shared, zero, [0, 0, 0, small("abcdefgh", split)], zero],
            "mask_pair": [shared, [small("aabbbbb")] * 3 + [small("aabbbbbb", split)], zero],
            "ordered_overflow": [
                [small("abcde")] * 3 + [small("abcdef", "001111")],
                [0, 0, 0, small("abcccccc", split)],
            ],
        }[name]
        expected = [value for draw in zip(*columns) for value in draw] + [0] * n
        expected += expected[:n]
        need(scores[:n] == scores[-n:], f"{name}: repeat")
    else:
        return
    need(all(abs(a - b) <= (EPS if b else 0) for a, b in zip(scores, expected, strict=True)), f"{name}: control")


def check(path):
    rows, digest = load(path, 19)
    header = device(rows.pop(0))
    records = {}
    for name, row in zip(CASES, rows, strict=True):
        fields(row, BASE + "extra_bytes routes max_error histograms_fnv score_bits exceedances", name)
        size, _, _, n, draws = core(row, name)
        _, routes, _, hist = CASES[name]
        need(ints(row["routes"], 5, name) == routes and sum(routes) == n * draws, f"{name}: routes")
        need(uint(row["histograms_fnv"]) and row["histograms_fnv"] == hist, f"{name}: histogram")
        extra = row["extra_bytes"]
        need(uint(extra) and extra == (size + 4 * (96 + 3)) * (n + draws), f"{name}: workspace")
        err = row["max_error"]
        need(type(err) in (int, float) and 0 <= err <= EPS, f"{name}: CPU error")
        words = ints(row["score_bits"], n * draws, name)
        need(fnv(words) == row["scores_fnv"], f"{name}: native digest")
        scores = [struct.unpack("<d", struct.pack("<Q", w))[0] for w in words]
        need(all(w < 2**63 and 0 <= s <= 1 for w, s in zip(words, scores)), f"{name}: score")
        maxima = [max(scores[k : k + n]) for k in range(n, len(scores), n)]
        hits = [sum(m >= s for m in maxima) for s in scores[:n]]
        need(ints(row["exceedances"], n, name) == hits, f"{name}: inclusive decisions")
        controls(name, scores, n)
        records[name] = row
    need(
        records["mask_unary"]["score_bits"][::4] == records["mask_pair"]["score_bits"][::3],
        "masked product / unary mismatch",
    )
    return header, records, digest


def bench(path, header, record, launch):
    (gpu, row), digest = load(path, 2)
    name = record["case"]
    where = f"{name}/{launch}"
    need(device(gpu) == header, f"{where}: device changed")
    fields(row, BASE + "launch samples", where)
    core(row, name)
    need(uint(row["launch"]) and row["launch"] == launch, f"{where}: launch")
    need(row["scores_fnv"] == record["scores_fnv"], f"{where}: native parity")
    by_mode = {key: [] for key in MODES}
    for k, group in enumerate(vector(row["samples"], 16, where)):
        i, m = divmod(k, 2)
        mode = MODES[(m + launch + i // 4) % 2]
        boundary, *arms = vector(group, 5, where)
        need(mode == boundary, f"{where}: boundary order {k}")
        block = {}
        for j, sample in zip((0, 1, 3, 2), arms):
            arm, host, total, prep, work = vector(sample, 5, where)
            label = f"{where}/{k}/{j}"
            need(arm == ARMS[(j + i + launch) % 4], f"{label}: arm order")
            need(
                all(type(t) in (int, float) and 0 <= t <= MASK for t in sample[1:]) and host > 0 and total > 0,
                f"{label}: duration",
            )
            # cudaEventElapsedTime emits float milliseconds scaled to double microseconds.
            for t in (total, prep, work):
                need(
                    1000 * struct.unpack("<f", struct.pack("<f", t / 1000))[0] == t,
                    f"{label}: CUDA event representation",
                )
            # A consistency screen, allowing event quantization and float rounding.
            need(math.isclose(prep + work, total, rel_tol=2e-6, abs_tol=2), f"{label}: inconsistent CUDA event split")
            block[arm] = sample[1:]
        by_mode[mode].append(block)
    return by_mode, digest


def spread(groups):
    need(all(math.isfinite(v) for group in groups for v in group), "nonfinite summary")
    launches = list(map(median, groups))
    return dict(
        launch_medians=launches, median=median(launches), minimum=min(map(min, groups)), maximum=max(map(max, groups))
    )


def summarize(groups):
    # Each process contributes one ratio, after each arm has its own eight-sweep median.
    out = {}
    for index, metric in enumerate(METRICS):
        absolute = {a: spread([[b[a][index] for b in run] for run in groups]) for a in ARMS}
        out[metric] = {"absolute": absolute}
        if index < 2:
            pairs = out[metric]["ratios"] = {}
            for i, j in PAIRS:
                a, b = ARMS[i], ARMS[j]
                x, y = (absolute[arm]["launch_medians"] for arm in (a, b))
                ratios = [num / den for num, den in zip(x, y, strict=True)]
                need(len(ratios) == 4 and all(math.isfinite(v) and v > 0 for v in ratios), "invalid launch ratio")
                pairs[f"{a}/{b}"] = dict(
                    launch_ratios=ratios,
                    median=median(ratios),
                    minimum=min(ratios),
                    maximum=max(ratios),
                    launches_above_one=sum(v > 1 for v in ratios),
                )
    return out


def verify(path, benches=None):
    header, records, digest = check(path)
    out = dict(
        device=header,
        check_sha256=digest,
        cases=len(records),
        words=sum(len(r["score_bits"]) for r in records.values()),
        decisions=sum(len(r["exceedances"]) for r in records.values()),
        max_error=max(r["max_error"] for r in records.values()),
        scope="Internal arm parity, audits and CPU error rely on successful executable "
        "checks. Hashes alone cannot establish provenance or execution.",
    )
    if benches is None:
        return out
    files = {f"bench-{k}-{case}.jsonl": (case, k) for case in TIMED for k in range(4)}
    remaining = set(files)
    for item in benches.iterdir():
        need(item.name in remaining, f"unexpected bench file {item.name}")
        remaining.remove(item.name)
    need(not remaining, f"missing {sorted(remaining)}")
    digests, samples = {}, {case: [] for case in TIMED}
    for filename, (case, launch) in files.items():
        runs, digests[filename] = bench(benches / filename, header, records[case], launch)
        samples[case].append(runs)
    out.update(
        bench_sha256=digests,
        arm_measurements=32 * 16 * 4,
        estimator=ESTIMATOR,
        method="Take eight-sweep medians separately by arm within each launch and boundary. "
        "Divide matched launch medians. Report median, range and strict >1 count across four ratios. "
        "Above one favors the denominator. Absolute minima and maxima span all 32 calls per arm. "
        "Host grid/reuse is primary. Transfer host includes copies. CUDA events exclude copies. "
        "Exploratory laptop data. No independence, isolation or significance claim.",
    )
    out["timings"] = {
        name: {mode: summarize([r[mode] for r in runs]) for mode in MODES} for name, runs in samples.items()
    }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", type=Path)
    parser.add_argument("--benches", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.check, args.benches), allow_nan=False))
    except (ValueError, OSError, OverflowError, RecursionError) as error:
        parser.error(str(error))
