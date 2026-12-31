"""Recheck the ABI controls offline, including trace completeness and every cut.

The driver measures reported p-values and resident scores. The null
maxima in these logs come from the model. Only the separate bank harness
dumps individual scalar device nulls.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
import math
import runpy
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[3] / "docs/evidence/v1.1-cuda-pearson-packets"
ARMS = ("stock", "split1", "split2", "split4", "fused1", "fused2", "fused4")
MODES = ("all", "census", "cap")
FALLBACK = {"graph", "first-graph", "repeat-then-permute", "explicit", "bad-last-offset"}


def require(ok, where):
    if not ok:
        raise ValueError(where)


def digest(data):
    return sha256(data).hexdigest()


def word(x):
    return struct.pack(">d", x).hex()


def number(w):
    return struct.unpack(">d", bytes.fromhex(w))[0]


def fixtures(mode):
    if mode == "cap":
        for n in (1 << 21, 1 << 20, 1 << 19):
            yield (3, "cap-at", n - 1, 1, 1, 0)
            yield (3, "cap-over", n, 1, 1, 0)
        for p in (2, 3):
            yield (p, "nonfinite", 3, 1, 1, 0)
        for w in (256, 257):
            for p in (2, 3):
                yield (p, "width", 263, w, 5, *reversed(range(w)))
        return
    for case in (("hidden", 9, 2, 2, 0), ("hot15", 15, 3, 15, 2, 0),
                 ("hot517", 517, 3, 25, 2, 1), ("tie", 4, 1, 7, 0),
                 ("miss", 4, 1, 7, 0), ("tail", 521, 7, 9, 5, 0, 4, 2),
                 ("wide", 4099, 32, 9, 30, 0, 29, 2)):
        for p in (2, 3):
            yield (p, *case)
    yield (3, "overflow", 2, 2, 5, 1, 0)


class Stream:
    def __init__(self, raw):
        self.rows = iter(s.split(",") for s in raw.splitlines())
        self.i = 0

    def pop(self, *expected, extra=0):
        self.i += 1
        row = next(self.rows, [])
        require(len(row) == len(expected) + extra and row[:len(expected)] == list(map(str, expected)),
                (self.i, expected[:6], row[:6]))
        return row[len(expected):]

    def end(self):
        require(next(self.rows, None) is None, "unexpected trailing data")


def audit(mode, arm, raw, trace):
    k = 0 if arm == "stock" else int(arm[-1])
    fused = arm.startswith("fused")
    counts = Counter()
    log, route = Stream(raw), Stream(trace)
    log.pop("probe99", 1, "NVIDIA GeForce RTX 4060 Laptop GPU", 8, 9, 24, 13050, 13050)
    if mode != "all":
        log.pop("scope", 100, mode)

    def scratch(tag):
        size = k * (n * storage + 8 * w)
        return 0 if name == "nonfinite" or tag in FALLBACK or size > 2**24 else size

    def peak(tag):
        extra = scratch(tag)
        before = plain if tag in ("cold", "first-graph") else permanent
        log.pop("peak", tag, draws, before, permanent + extra, extra)
        if k:
            for _ in range(2):
                route.pop("packet99_query", k, profile, n, w, draws, r, extra, permanent + extra)
                counts["packet_queries"] += bool(extra)

    def submitted(tag, d, status=0):
        if not k:
            return
        extra = scratch(tag)
        packets = (d + k - 1) // k if extra else 0
        active = 1 + (d - 1) % k if extra else 0
        route.pop("packet99", k, profile, n, w, d, r, packets, active, extra, status)
        combined = fused and bool(extra) and w <= 256
        if fused:
            route.pop("packet101", k, profile, n, w, d, r, int(combined), packets if combined else 0, status)
        if extra:
            counts["admitted"] += 1
            counts["fused"] += combined
            counts["draws"] += d
            counts["scores"] += w * d
            counts["packets"] += packets
            counts["post_launches"] += packets if combined else 2 * d

    def maxima(tag):
        result = list(map(number, log.pop("model-max", tag, draws, extra=draws)))
        require(all((v == -math.inf if name == "overflow" else 0 <= v <= 1)
                    for v in result), "model extrema")
        return result

    def score(tag, expected=None):
        values = log.pop("score", tag, int(tag in ("capture", "replay")), extra=w)
        require(expected is None or values == expected, (tag, "resident changed"))
        counts["scores_checked"] += 1
        return values

    def test(tag, d=None, thresholds=None, model=None, resident=None):
        d = d or draws
        values = origin if resident is None else resident
        if thresholds is None:
            thresholds = [number(values[i]) for i in ids]
        null = base if model is None else model
        cuts = [abs(q) if math.isfinite(q) else -math.inf for q in thresholds]
        hits = [sum(x >= q for x in null[:d]) for q in cuts]
        if tag in ("cut", "ladder"):
            log.pop("counts", d, 0, *hits)
        log.pop("p", tag, d, *(word((h + 1) / (d + 1)) for h in hits))
        submitted(tag, d)
        score(tag, values)
        counts["completed"] += 1
        counts["p_values"] += r
        return hits

    def distribution():
        real = calls = 0
        for d in range(1, draws + 1):
            values = sorted(set(base[:d]))
            cuts = [q for m in values for q in (m, math.nextafter(m, math.inf))]
            hits = []
            for start in range(0, len(cuts), r):
                end = min(start + r, len(cuts))
                q = cuts[start:end] + [cuts[-1]] * (start + r - end)
                log.pop("cut", d, start, end, len(cuts), *map(word, q))
                hits.extend(test("cut", d, q)[:end-start])
                calls += 1
            recovered = [i - j for i, j in zip(hits[::2], hits[1::2])]
            require(sum(recovered) == d and recovered == [base[:d].count(m) for m in values],
                    (name, d, "multiplicity"))
            real += len(cuts)
            counts["prefixes"] += 1
        log.pop("coverage", draws, calls, real, calls * r - real)
        counts["cuts"] += real
        counts["padding"] += calls * r - real
        peak("warm")
        if mode == "cap":
            peak("explicit")
            test("explicit", 1, [base[0]])

    for profile, name, n, w, draws, *ids in fixtures(mode):
        chunks = 1 if w == 1 or name == "hot15" else 2
        log.pop("case", profile, name, n, w, draws, chunks, *ids)
        storage, r = (4 if profile == 2 else 8), len(ids)
        plain = (n * (w + 1) + w) * storage + 32 * (w + 1) + 12 * w + 4
        if n <= 4096:
            plain += 8 * n  # optional target order present on this build
        permanent = plain + 12 * r + 8
        peak("cold")
        origin = score("initial")
        base = maxima("implicit")
        if name == "overflow":
            require(all(math.isnan(number(v)) for v in origin), "nonfinite observations")
            test("supplied-zero", thresholds=[0., math.nan])
        elif mode == "census" or (mode == "cap" and name != "width"):
            distribution()
            continue
        elif name == "hidden":
            require(base == [1., .125], "missing unreported winner")
            test("equal", thresholds=[-.125])
            test("adjacent", thresholds=[-math.nextafter(.125, 1.)])
        elif name == "hot15":
            require(base[6] == math.nextafter(number(origin[1]), 0.), "cached norm")
            test("norm-prefix", 7)
        elif name == "tail":
            peak("first-graph")
            test("first-graph")
        test("implicit")
        if name == "width":
            ladder = []
            for j in range(w):
                v = base[j // 2 % draws]
                if j % 2:
                    v = math.nextafter(v, math.inf)
                ladder.append(-v if j & 2 else v)
            log.pop("threshold", "ladder", draws, *map(word, ladder))
            test("ladder", thresholds=ladder)
        peak("warm")
        peak("explicit")
        test("explicit")
        if name in ("tail", "hot15"):
            test("alias")
            test("repeat-then-permute", model=maxima("repeated"))
            test("after-repeat")
        if name == "tail":
            for count in (1, 2, 3, 4, 5, 7, 8):
                test("prefix", count)
            peak("graph")
            test("graph")
            score("capture", origin)
            score("replay", origin)
            for tag in ("zero-draws", "bad-id", "bad-last-offset"):
                log.pop("reject", tag, -1)
                if tag == "bad-last-offset":
                    submitted(tag, draws, -1)
                score(tag, origin)
            test("recovered")
            replacement = score("replacement")
            require(origin != replacement, "ineffective replacement")
            test("replacement", resident=replacement, model=maxima("replacement"))
            score("restored", origin)
            require(maxima("restored") == base, "restored extrema")
            test("restored")
    log.pop("PASS")
    log.end()
    route.end()
    return counts

def check_builds(data, original):
    objects = data["builds"]
    require(set(objects) == set(ARMS) | {"bank"}, "build set")
    require(len({r["object"] for r in objects.values()}) == 8, "build identity")
    for f in ("probe.cpp", "model.hpp"):
        require(digest((HERE / "driver" / f).read_bytes()) == data["driver"][f], f)
    for f, sha in (("pearson98.cu", "a585ad5f69094c7bffebef258a6fce7869056257e3b1db1f578d4853b77cccbe"),
                   ("control.hpp", "40fbb40c67660b2db7457334dab847066980632827b682cfc2b117a9f1a1fa84")):
        require(digest((HERE / "bank" / f).read_bytes()) == sha, f)
    if original is not None:
        generator = runpy.run_path(str(HERE / "overlay/apply.py"))
        root = original.resolve(strict=True)
        for f, h in objects["stock"]["sources"].items():
            require(digest((root / f).read_bytes()) == h, f)
        for arm in ARMS[1:]:
            raw = generator["render"](root, int(arm[-1]), arm.startswith("fused"))
            require({p: digest(v) for p, v in raw.items()} == objects[arm]["sources"], arm)
        print("Verified exported base files and twelve overlay translation units")


def check_sanitizers(data):
    checks = data["checks"]
    expect = {("bank", "memcheck"), ("split4", "memcheck"),
              *(("fused4", t) for t in ("memcheck", "synccheck", "racecheck"))}
    for row in checks:
        arm, tool = row["arm"], row["tool"]
        expect.remove((arm, tool))
        if arm == "bank":
            raw = lzma.decompress((DOC / "check.csv.xz").read_bytes())
        else:
            raw = data["abi"]["all"][arm]["stdout"].encode()
        require(digest(raw) == row["stdout"], "instrumented stdout")
        conclusion = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                      if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
        require(row["result"].splitlines() == ["========= COMPUTE-SANITIZER", "========= " + conclusion],
                (arm, tool))
    require(not expect, "missing sanitizer run")


def negative_checks(data):
    # Change the measurement after digest verification. Each mutation must
    # fail on the semantic checks, including loss of route and tail evidence.
    n = 0
    for mode, part, kind, field in (
            ("all", "stderr", "packet99_query", -2), ("all", "stderr", "packet99", 8),
            ("all", "stderr", "packet101", -2), ("all", "stdout", "score", -1),
            ("all", "stdout", "reject", -1), ("cap", "stdout", "peak", -2),
            ("census", "stdout", "counts", -1), ("census", "stdout", "cut", -1),
            ("census", "stdout", "p", -1), ("census", "stdout", "coverage", -1)):
        record = data["abi"][mode]["fused4"].copy()
        rows = record[part].splitlines()
        i = next(i for i, row in enumerate(rows) if row.startswith(kind + ","))
        fields = rows[i].split(",")
        old = fields[field]
        fields[field] = old[:-1] + ("1" if old[-1] == "0" else "0")
        rows[i] = ",".join(fields)
        record[part] = "\n".join(rows) + "\n"
        try:
            audit(mode, "fused4", record["stdout"], record["stderr"])
        except ValueError:
            n += 1
        else:
            raise ValueError(f"unexpected acceptance {kind}")
    print("Rejected altered records", n)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, help="optional pristine export for all source and generation checks")
    cli.add_argument("--logs", type=Path, help="fresh runs named ARM/MODE.csv and ARM/MODE.trace")
    args = cli.parse_args()
    buf = (DOC / "reports.json.xz").read_bytes()
    require(digest(buf) == "cefb3623be7bd0b6eccd06766f6c6710375f166cd00b2cfd4c29cebd31ecc58c", "ABI archive")
    data = json.loads(lzma.decompress(buf))
    check_builds(data, args.base)
    check_sanitizers(data)
    for mode in MODES:
        expected = None
        for arm in ARMS:
            saved = data["abi"][mode][arm]
            stdout, trace = saved["stdout"], saved["stderr"]
            result = audit(mode, arm, stdout, trace)
            fixed = [s for s in stdout.splitlines() if not s.startswith("peak,")]
            if expected is None:
                expected = fixed
            require(fixed == expected, (arm, mode, "control mismatch"))
            if args.logs:
                for ext, text in [("csv", stdout), ("trace", trace)]:
                    require((args.logs / arm / f"{mode}.{ext}").read_bytes() == text.encode(),
                            (arm, mode, ext))
            print(mode, arm, json.dumps(result, sort_keys=True))
    negative_checks(data)


if __name__ == "__main__":
    main()
