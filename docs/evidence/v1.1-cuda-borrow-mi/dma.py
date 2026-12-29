"""Check raw native ABI logs without a CUDA runtime. Times are cumulative ns."""

from collections import Counter
from datetime import datetime
from hashlib import sha256
from itertools import product
import math
from statistics import median
import struct

GPU = "NVIDIA GeForce RTX 4060 Laptop GPU"
PROBE = "6f6112e2e0a6c6a03ba2148e6439279656cc39c7c7a3e405b0e3aaba27c9b8f2"
GATE = "705ff409334da1193fdbbda191b0d88bede845f05ae63fc37822ec6b7b225bc9"
SHAPES = list(product((81923, 1048583), (1, 2, 3), (0, 1)))
# Observed std::shuffle outputs in libstdc++ 15, hexadecimal indices into SHAPES.
ORDERS = (
    "7a532614089b 54b9a7362081 25840917b36a 354a6128970b 6147b9035a28 7923851b6a40 "
    "2a4083951b76 1b5a86932740 6b725839104a 8621b430a759 a872349b6051 230ab1946875"
).split()
LAYOUTS = "ABC CBA BCA ACB CAB BAC".split()


def need(truth, label):
    if not truth:
        raise ValueError(label)


def sha(s):
    return sha256(s.encode()).hexdigest()


def bounds(batch, previous):
    g = batch["guard"]
    start, end = g[0], g[-1]
    stamps = [int(datetime.fromisoformat(item["ts"]).timestamp()) for item in g]
    need(
        all(x["name"] == batch["name"] for x in g)
        and [x["event"] for x in g] == ["start"] + ["sample"] * (len(g) - 2) + ["finish"]
        and stamps == sorted(stamps)
        and stamps[0] > previous
        and abs(stamps[-1] - stamps[0] - end["elapsed"]) < 1
        and end["rc"] == 0
        and end["reason"] is None,
        "DMA guard order",
    )
    need(
        start["peak"] >= 0.003
        and start["mem"] >= 1.5
        and start["ram"] - start["mem"] >= 3
        and end["minram"] >= 2
        and start["free"] - start["peak"] > start["soft"]
        and end["mindisk"] > start["soft"]
        and start["compute"] == []
        and start["cuda"] != "unavailable"
        and float(start["psi"].split("=")[1]) < 2
        and all(x["swap"] <= start["swap"] + 1 for x in g),
        "DMA guard capacity",
    )
    for when in ("before", "after"):
        v = batch[when].split(", ")
        need(
            len(v) == 6
            and v[:3] == [GPU, "8.9", "620.70.10"]
            and 0 <= float(v[5].rstrip(" %")) <= 100,
            "DMA GPU",
        )
    return stamps[-1]


def score(line, key, trial, wanted):
    n, p, pin = key
    fields = line.split()
    need(
        len(fields) == 10
        and fields[:1] == ["G"]
        and list(map(int, fields[1:6])) == [p, n, pin, trial, 0],
        "DMA report shape",
    )
    width = 4 if p == 1 else 8
    words = fields[6:]
    need(
        all(
            0 < len(s) <= 2 * width and s[0] != "-" and s == format(int(s, 16), "x")
            for s in words
        ),
        "DMA encoding",
    )
    values = [
        struct.unpack(">f" if p == 1 else ">d", int(s, 16).to_bytes(width, "big"))[0]
        for s in words
    ]
    need(all(map(math.isfinite, values)), "DMA finite")
    if wanted is None:
        need(words[1::2] == ["0", "0"] and values[0] == values[2] == 0, "DMA constant")
    else:
        need(
            values[2 * wanted] > 0.99
            and abs(values[2 * (1 - wanted)]) < 0.20
            and values[2 * wanted + 1] > 0,
            "DMA expected target",
        )
    return words


def gate(lines):
    need(len(lines) == 84, "DMA gate length")
    answers = {}
    for line, (key, j) in zip(lines, product(SHAPES, range(7)), strict=True):
        expected = None if j in (2, 3) else j % 2
        value = score(line, key, j, expected)
        # An immediate host overwrite and both memory kinds must retain the same report.
        need(answers.setdefault((*key[:2], expected), value) == value, "DMA reuse")
    return answers


def timing(lines, i, answers):
    need(len(lines) == 336, "DMA timing length")
    it = iter(lines)
    samples = {}
    for slot in ORDERS[i]:
        key = SHAPES[int(slot, 16)]
        n, p, pin = key
        for step in (0, 1):
            upload = (i + step) % 2
            pairs = []
            for j in range(7 if upload else 19):
                words = next(it).split()
                need(
                    len(words) == 9
                    and words[0] == "T"
                    and list(map(int, words[1:7])) == [p, n, pin, upload, j, (j + i) % 2],
                    "DMA schedule",
                )
                a, b = map(int, words[7:])
                need(0 < a <= b, "DMA clock")
                pairs.append((a, b))
            samples[(*key, upload)] = pairs
            need(
                score(next(it), key, step, i % 2) == answers[n, p, i % 2], "DMA post-time words"
            )
    need(next(it, None) is None and len(samples) == 24, "DMA coverage")
    return samples


def validate(d, runner):
    batches = d["batches"]
    need([b["name"] for b in batches] == ["dma29g", "dma29t", "dma29u"], "DMA batches")
    stop = 0
    blocks = []
    ref = None
    positions = Counter()
    for batch, ids in zip(batches, ([0], range(6), range(6, 12)), strict=True):
        stop = bounds(batch, stop)
        need(
            batch["driver"] == {f: sha(runner["dma/" + f]) for f in ("dma.cpp", "run.sh")}
            and batch["probe"] == PROBE
            and batch["compiler"] == "g++-15 (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
            "DMA probe",
        )
        control = batch is batches[0]
        need(len(batch["workers"]) == 3 * len(ids), "DMA process count")
        workers = iter(batch["workers"])
        for r in ids:
            block = {}
            layout = LAYOUTS[r % 6]
            if not control:
                positions.update(enumerate(layout))
            for idx, arm in enumerate(layout):
                w = next(workers)
                lib = d["manifest"][arm]
                need((w["r"], w["index"], w["arm"]) == (r, idx, arm), "DMA process order")
                need(
                    w["source"] == lib["source"]
                    and w["library"] == lib["sha"]
                    and w["device"] == "GPU sm_89 " + GPU,
                    "DMA loaded library",
                )
                lines = w["raw"].splitlines()
                if control:
                    outputs = gate(lines)
                    need(
                        (ref is None or ref == outputs) and w["sha"] == GATE,
                        "DMA gate equality",
                    )
                    ref = outputs
                else:
                    block[arm] = timing(lines, r, ref)
                need(
                    sha(w["raw"]) == w["sha"]
                    and sha("".join(x + "\n" for x in lines if x.startswith("G ")))
                    == w["gates"],
                    "DMA raw digest",
                )
            if not control:
                blocks.append(block)
    need(
        len(blocks) == 12 and len(positions) == 9 and set(positions.values()) == {4},
        "DMA balance",
    )
    return blocks, stop


def stats(blocks, key, clock):
    runs = []
    for block in blocks:
        a, b, c = (median(pair[clock] for pair in block[arm][key]) / 1000 for arm in "ABC")
        runs.append((a, b, c, a / b, b / c, a / c))
    result = [
        dict(
            value=median(v),
            low=min(v),
            high=max(v),
            wins=sum(q > 1 for q in v),
            halves=[median(v[:6]), median(v[6:])],
        )
        for v in zip(*runs, strict=True)
    ]
    return dict(
        runs=runs,
        summary=dict(zip(("HM3", "CM1", "CM2", "AB", "BC", "AC"), result, strict=True)),
    )


def report(blocks):
    rows = {}
    for clock in (0, 1):
        for n, p, pin in SHAPES:
            for upload in (0, 1):
                profile = ("", "FP32", "mixed", "FP64")[p]
                location = "pinned" if pin else "pageable"
                op = "upload" if upload else "replace"
                end = "sync" if clock else "return"
                rows[f"{end}/{op}/{n}/{profile}/{location}"] = stats(
                    blocks, (n, p, pin, upload), clock
                )
    return rows


def render(rows):
    yield "# CUDA target transfer controls"
    yield ""
    yield "Host µs per complete native call. A = HM3, B = CM1, C = CM2."
    yield "Ratios pair calls within blocks. Above one favors the denominator."
    yield "Ranges span 12 block ratios. The final columns split B/C by six-block round."
    yield "See the [protocol](REPRODUCE.md) for order and clock boundaries."
    for clock, boundary in (
        ("sync", "including synchronization"),
        ("return", "through API return"),
    ):
        for operation, name in (("replace", "Target replacement"), ("upload", "Full upload")):
            yield ""
            yield f"## {name} {boundary}"
            yield ""
            yield "| Rows | Profile | Target | HM3 | CM1 | CM2 | A/B | B/C [range] | C wins vs B | A/C [range] | C wins vs A | B/C 1 | B/C 2 |"
            yield "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            for label, row in rows.items():
                end, op, n, p, mem = label.split("/")
                if end != clock or op != operation:
                    continue
                s = row["summary"]
                t = " | ".join(f"{s[k]['value']:.2f}" for k in ("HM3", "CM1", "CM2"))
                ratios = []
                for k in ("BC", "AC"):
                    r = s[k]
                    ratios.append(
                        f"{r['value']:.3f} [{r['low']:.3f}, {r['high']:.3f}] | {r['wins']}/12"
                    )
                x, y = s["BC"]["halves"]
                yield f"| {int(n):,} | {p} | {mem} | {t} | {s['AB']['value']:.3f} | {ratios[0]} | {ratios[1]} | {x:.3f} | {y:.3f} |"
