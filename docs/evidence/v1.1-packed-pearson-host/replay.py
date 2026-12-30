"""Offline CPU control replay on Python 3.11+. No executable or accelerator needed."""

import argparse
import csv
import hashlib
import io
import json
import lzma
import math
import re
import struct
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RUNS = {
    "primary": ("", "9b397ff69ff5e84dba23796637d37f0a3b15eb014d5f310042de26b198c1c364"),
    "diagnostic": (
        "diagnostic-a/",
        "c13ef67233d51bc6a1dbde9a0e128da6a518bce3f6f37abe2ac69fa80a861970",
    ),
}
ARMS = ("cell", "cut", "direct", "stripe")
STRATA = ((2, "gcc"), (8, "gcc"), (2, "clang"), (8, "clang"))
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def need(test, why):
    if not test:
        raise ValueError(why)


def read(path, limit=1 << 20):
    need(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= limit, path
    )
    return path.read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    out = dict(items)
    need(len(out) == len(items), "duplicate key")
    return out


def expand(data, digest):
    reader = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    raw = reader.decompress(data, max_length=1 << 20)
    need(
        reader.eof and not reader.unused_data and sha(raw) == digest, "compressed bytes"
    )
    return raw


def workers():
    # Reversing one four-arm Williams row adds two modulo four.
    for launch in range(8):
        for j in ORDERS[(launch + 2 * (launch // 4)) % 4]:
            yield launch, *STRATA[j]


def fixture(data):
    text = data.decode()

    def words(label):
        body = text.split(f" k{label}[] = {{")[1].split("};")[0]
        return [int(x, 16) for x in re.findall(r"0x([0-9a-f]+)u", body)]

    def pack(label):
        seq = words(label)
        return [
            sum(v << (32 * k) for k, v in enumerate(seq[i : i + 32]))
            for i in range(0, len(seq), 32)
        ]

    x, y = pack("X"), pack("Y")
    need([a.bit_count() for a in x] == [128, 448] * 16, "column supports")
    need([a.bit_count() for a in y] == [256] * 20, "target supports")
    mask = 2**64 - 1
    for j, target in enumerate(y):
        members = bytearray([1] * 256 + [0] * 768)
        initial = 201 ^ (j * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9
        for i in range(1023, 0, -1):
            z = (initial + (1024 - i) * 0x9E3779B97F4A7C15) & mask
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            k = (z ^ (z >> 31)) % (i + 1)
            members[i], members[k] = members[k], members[i]
        need(sum(b << i for i, b in enumerate(members)) == target, "seed-201 null")

    # Recompute all signed binary64 scores from intersections, with no
    # dependency on the experiment's own checker or precomputed answers.
    scale = [math.sqrt(192 * (k - k * k / 1024)) for k in (128, 448)]
    centered = [
        [(column & target).bit_count() - column.bit_count() // 4 for column in x]
        for target in y
    ]
    scores = [[c / scale[i % 2] for i, c in enumerate(row)] for row in centered]
    encoded = [
        int.from_bytes(struct.pack(">d", v), "big") for row in scores for v in row
    ]
    need(encoded == words("Scores"), "640 signed scores")
    need(
        scores[16][5] == math.nextafter(12 / scale[0], 0.0) and centered[16][5] == 18,
        "hidden tie",
    )
    need(
        Fraction(18**2, 192 * 252) == Fraction(12**2, 192 * 112) == Fraction(3, 448),
        "exact tie",
    )
    cases = re.findall(
        r"\{(\d+), (\d+), 0x([0-9a-f]+)ull, \{(\d+), (\d+)\}, \{(\d+), (\d+)\}\}", text
    )
    need(len(cases) == 13, "cases")
    results = []
    for width, draws, level, t0, t1, m0, m1 in cases:
        width, draws = int(width), int(draws)
        q = abs(struct.unpack(">d", bytes.fromhex(level))[0])
        if len(results) < 2:
            need(
                width == (8, 32)[len(results)] and draws == 20 and q == 12 / scale[0],
                "timed threshold",
            )
        midpoint = (Fraction(q) + Fraction(math.nextafter(q, 0.0))) / 2
        decisions = []
        for g, (t, m) in enumerate(((t0, m0), (t1, m1))):
            # For this fixture positive scaled midpoints are nonintegral.
            boundary = 1024 * midpoint * Fraction(scale[g])
            need(not q or boundary.denominator != 1, "midpoint")
            cutoff = int(boundary) + bool(q)
            need(cutoff == int(t), "integer threshold")
            hits = 0
            for j in range(draws):
                peak = max(map(abs, scores[j][g:width:2]))
                highest = max(map(abs, centered[j][g:width:2]))
                need((peak >= q) == (1024 * highest >= cutoff), "division versus cut")
                hits |= int(peak >= q) << j
            need(hits == int(m), "mask")
            decisions.append(hits)
        count = (decisions[0] | decisions[1]).bit_count()
        results.append((decisions, struct.pack(">d", (count + 1) / (draws + 1)).hex()))
    return results[:2]


def decode(data, launch, truth):
    need(data.endswith(b"\n") and len(data.splitlines()) == 240, "worker lines")
    rows = iter(json.loads(x, object_pairs_hook=unique) for x in data.splitlines())
    result = {}
    for case in (launch % 2, 1 - launch % 2):
        times = {a: [] for a in ARMS}
        plans = {a: [] for a in ARMS}
        layout = []
        masks, p = truth[case]
        for j in range(24):
            common = {"case": case, "round": j}
            entry = next(rows)
            ns = entry.pop("stripe_ns")
            need(
                type(ns) is int
                and 0 < ns < 2**63
                and entry == common
                and all(type(n) is int for n in entry.values()),
                "layout",
            )
            layout.append(ns)
            first = (launch + j + 2 * ((launch + j // 4) % 2)) % 4
            for arm in ORDERS[first]:
                sample = next(rows)
                elapsed = sample.pop("request_ns")
                nested = sample.pop("plan_ns")
                need(
                    type(elapsed) is type(nested) is int
                    and 0 <= nested <= elapsed < 2**63
                    and elapsed > 0,
                    "clock",
                )
                expected = dict(common, arm=ARMS[arm], masks=masks, p=p)
                need(
                    json.dumps(sample, sort_keys=True)
                    == json.dumps(expected, sort_keys=True),
                    "order or decision",
                )
                times[ARMS[arm]].append(elapsed)
                plans[ARMS[arm]].append(nested)
        result[case] = (times, plans, layout)
    return result


def counts(assembly):
    symbols = {}
    group = None
    for line in assembly.decode().splitlines():
        label = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if label:
            name = re.search(
                r"::(scalar<(?:true|false)>|blocked|direct|stripe|request|horizontal|intersections)\(",
                label[1],
            )
            need(name, "symbol")
            group = symbols.setdefault(name[1], [0, 0])
        op = re.search(r"\b(popcnt|vpopcntq)\b", line)
        if op:
            need(group is not None, "unnamed instruction")
            group[op[1] == "vpopcntq"] += 1
    need(
        symbols["scalar<true>"][0]
        and symbols["scalar<false>"][0]
        and symbols["direct"][1]
        and symbols["blocked"][1],
        "ISA sites",
    )
    return symbols


def as_csv(rows):
    f = io.StringIO()
    csv.writer(f, lineterminator="\n").writerows(rows)
    return f.getvalue().encode()


def tables(files):
    manifest = files["build.sha256"]
    meta = json.loads(files["provenance.json"], object_pairs_hook=unique)
    need(
        sha(manifest) == meta["build_sha256"]
        and sha(files["protocol.md"]) == meta["protocol_sha256"],
        "build or protocol",
    )
    build = {k: v for v, k in (s.split("  ") for s in manifest.decode().splitlines())}
    need(sha(files["sources.sha256"]) == build["sources"], "source list")
    commit, tree = meta["commit"], meta["tree"]
    need(sha(f"{commit}\n{tree}\n".encode()) == build["identity"], "identity")
    for line in files["sources.sha256"].decode().splitlines():
        digest, name = line.split("  ")
        need(build[name] == digest, "source hash")
    truth = fixture(
        expand(files["fixture.cuh.xz"], build["pearson_groups_fixture.cuh"])
    )
    raw = expand(files["workers.jsonl.xz"], meta["raw_sha256"])
    clocks = {}
    cursor = 0
    prior = ""
    for (launch, cpu, tool), item in zip(workers(), meta["workers"], strict=True):
        need(
            item["name"] == f"{cpu}-{tool}-{launch}.jsonl" and item["offset"] == cursor,
            "worker order",
        )
        need(prior < item["utc"], "worker timestamps")
        prior = item["utc"]
        chunk = raw[cursor : cursor + item["bytes"]]
        cursor += len(chunk)
        need(
            sha(chunk) == item["sha256"] and len(chunk) == item["bytes"], "worker bytes"
        )
        for case, data in decode(chunk, launch, truth).items():
            clocks[cpu, tool, case, launch] = data
    need(cursor == len(raw) and len(clocks) == 64, "coverage")

    primary = meta["role"] == "primary"
    title = (
        "D • corrected benchmark" if primary else "A • partial clocks, diagnostic only"
    )
    note = (
        "Full request includes the p-value division."
        if primary
        else (
            "**Excluded from every D comparison.** Clang postponed p-value division "
            "(0x3a43) past the stop clock (0x3a0e). Use these numbers only to diagnose the earlier harness."
        )
    )
    lines = [
        f"# {title}",
        "",
        f"Measured commit `{commit}`. {note}",
        "",
        "Each entry is the median of eight worker medians (24 observations apiece), in ns. "
        "The independent layout clock times conversion only.",
        "",
        "| CPU | Compiler | Width | Cell | Cut | Direct | Stripe | Layout |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    stats = [
        [
            "role",
            "cpu",
            "compiler",
            "width",
            "launch",
            "clock",
            "median_ns",
            "min_ns",
            "max_ns",
        ]
    ]
    pairs = [
        [
            "role",
            "cpu",
            "compiler",
            "width",
            "contrast",
            "median",
            "min",
            "max",
            "wins",
            "signs",
            "launch0",
            "launch1",
            "launch2",
            "launch3",
            "launch4",
            "launch5",
            "launch6",
            "launch7",
        ]
    ]
    sections = {
        "cut/stripe": [],
        "cell/cut": [],
        "cut/direct": [],
        "direct/stripe": [],
        "cell/stripe": [],
        "cut/(stripe+layout)": [],
    }
    for cpu, tool in sorted(STRATA):
        for case, width in enumerate([8, 32]):
            base = (meta["role"], cpu, tool, width)
            med = []
            for launch in range(8):
                times, plans, layout = clocks[cpu, tool, case, launch]
                same = {
                    **times,
                    "layout": layout,
                    **{f"{k}_plan": v for k, v in plans.items()},
                }
                m = {k: median(v) for k, v in same.items()}
                for k, v in same.items():
                    stats.append([*base, launch, k, m[k], min(v), max(v)])
                m["(stripe+layout)"] = m["stripe"] + m["layout"]
                med.append(m)
            cells = " | ".join(
                f"{median(r[arm] for r in med):g}" for arm in (*ARMS, "layout")
            )
            lines.append(f"| {cpu} | {tool} | {width} | {cells} |")
            for contrast, rows in sections.items():
                left, right = contrast.split("/")
                values = [r[left] / r[right] for r in med]
                signs = "".join("+" if r > 1 else "-" if r < 1 else "=" for r in values)
                wins = signs.count("+")
                mid, low, high = median(values), min(values), max(values)
                pairs.append([*base, contrast, mid, low, high, wins, signs, *values])
                rows.append(
                    f"| {cpu} | {tool} | {width} | {mid:.3f} | {low:.3f}–{high:.3f} | {wins}/8 | `{signs}` |"
                )
    lines.extend(
        [
            "",
            "Ratios divide worker medians before summarizing. A plus means the denominator takes "
            "less time. Signs follow launch order 0–7. The last ratio adds two independent medians "
            "and estimates a single-use layout cost. It does not time a fused operation.",
        ]
    )
    for contrast, rows in sections.items():
        lines.extend(
            [
                "",
                f"## {contrast}",
                "",
                "| CPU | Compiler | Width | Median | Range | Wins | Signs |",
                "|---:|---|---:|---:|---:|---:|---|",
                *rows,
            ]
        )
    lines.extend(
        [
            "",
            "## Selected disassembly",
            "",
            "Static instruction sites by symbol, including any compiler clones. "
            "`scalar<true>` implements cell, `scalar<false>` cut, `blocked` the stripe request and "
            "`stripe` the layout transform. These are static counts only.",
            "",
            "| Compiler | Symbol | POPCNT | VPOPCNTQ |",
            "|---|---|---:|---:|",
        ]
    )
    for cc in ("gcc", "clang"):
        assembly = expand(files[f"assembly-{cc}.txt.xz"], build[f"assembly-{cc}"])
        for name, (pop, vec) in sorted(counts(assembly).items()):
            lines.append(f"| {cc} | `{name}` | {pop} | {vec} |")
        if primary:
            answer = expand(files[f"answer-{cc}.txt.xz"], meta["answer_sha256"][cc])
            caller = expand(
                files[f"caller-{cc}.txt.xz"],
                {
                    "gcc": "c0bd99c3218ef70a4fd93bd570b2ec10045f007c1d05bf17f3d7b40ff59f004b",
                    "clang": "e63fea3af7884f863870192e03972da487de360318b32bd32bde024949c92707",
                }[cc],
            )

            def at(code, pc, op):
                need(
                    re.search(rf"(?m)^\s*{pc}:\s+.*\b{op}", code.decode()), f"{cc} {pc}"
                )

            clock = r"call.*steady_clock::now\("
            if cc == "gcc":
                # GCC inlined the timed paths. The out-of-line clone runs at warmup.
                path = caller
                layout = ("4e0c", "4e28", "4e2d")
                sites = [
                    ("50a9", "50cd", "50d2", "5116", "512a", "512f"),
                    ("537c", "53a0", "53a5", "53e9", "53fd", "5402"),
                ]
                target, div, ret = "4720", "47e8", "47fc"
            else:
                path = assembly
                layout = ("2d17", "2d26", "2d2b")
                sites = [("4172", "418f", "4194", "41c7", "41d5", "41da")]
                target, div, ret = "45e0", "469f", "46af"
                for pc in ("2ed0", "2ee9", "2f05", "2f35", "2f4e", "2f6a", "2f80"):
                    at(caller, pc, r"call\s+40d0 .*::request\(")
            at(caller, layout[0], clock)
            at(caller, layout[1], r"call.*::stripe\(")
            at(caller, layout[2], clock)
            for begin, prepare, nested, kernel, call, stop in sites:
                at(path, begin, clock)
                at(path, prepare, r"call.*::prepare\(")
                at(path, nested, clock)
                at(path, kernel, r"call\s+(r9|QWORD PTR)")
                at(path, call, rf"call\s+{target} .*::answer\(")
                at(path, stop, clock)
            at(answer, div, r"divsd\b")
            at(answer, ret, r"ret\b")
        elif cc == "clang":
            need(
                re.search(rb"3a0e:.*steady_clock::now\(", assembly)
                and re.search(rb"3a43:.*\bdivsd\b", assembly),
                "partial A",
            )
    return {
        "TIMINGS.md": ("\n".join(lines) + "\n").encode(),
        "absolute.csv": as_csv(stats),
        "ratios.csv": as_csv(pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="D source root")
    parser.add_argument(
        "--diagnostic-source", type=Path, help="optional older A source root"
    )
    args = parser.parse_args()
    ledger = unique(
        [
            tuple(line.split("  ")[::-1])
            for line in read(ROOT / "SHA256SUMS").decode().splitlines()
        ]
    )
    names = {"replay.py", "README.md", ".gitattributes"}
    for role, (prefix, digest) in RUNS.items():
        folder = ROOT / prefix
        nameset = {
            "build.sha256",
            "protocol.md",
            "provenance.json",
            "workers.jsonl.xz",
            "fixture.cuh.xz",
            "assembly-gcc.txt.xz",
            "assembly-clang.txt.xz",
            "sources.sha256",
            "absolute.csv",
            "ratios.csv",
            "TIMINGS.md",
        }
        if role == "primary":
            for cc in ("gcc", "clang"):
                nameset.update({f"answer-{cc}.txt.xz", f"caller-{cc}.txt.xz"})
        files = {name: read(folder / name) for name in nameset}
        need(
            sha(files["provenance.json"]) == digest
            and json.loads(files["provenance.json"])["role"] == role,
            role,
        )
        for name, data in tables(files).items():
            need(data == files[name], prefix + name)
        source = args.source if role == "primary" else args.diagnostic_source
        if source:
            for line in files["sources.sha256"].decode().splitlines():
                checksum, rel = line.split("  ")
                need(re.fullmatch(r"tests/gpu/experiments/[\w.]+", rel), rel)
                need(sha(read(source / rel).replace(b"\r\n", b"\n")) == checksum, rel)
        names.update(prefix + name for name in nameset)
    need({k: sha(read(ROOT / k)) for k in names} == ledger, "file inventory")
    print(
        "PASS D and separate diagnostic A. Each has 32 workers, 6144 requests and 1536 layout clocks."
    )


if __name__ == "__main__":
    main()
