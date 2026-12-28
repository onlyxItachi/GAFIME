"""Check the recorded two-candidate Spearman controls without executing archived code."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path
import struct

ARCHIVE = "7155ed3637148cc121e729d7c454c2d62cfb1643cd09d6e2338f1d4730f4027f"
MANIFEST = "00fd391dd30f3ad8feffeb0cfcadd2da5d710cb7f52dff969013f8b958f6b783"
RAW = "6e94ce4fa678580e1d685c02adfdd7ae772284f57c0b1b95cd5ef3617ecc3cb4"
SOURCE = "e82ce25427b4de343bc258110bc509957df6c8ae"
TREE = "eb67b81f97f435e1ee98b1910e869c1e4b09dcac"
ITEMS = ("permutation.rs", "significance.rs", "kernels/precision.rs")
RUNGS = ("sse42", "avx2", "avx512")
N, DRAWS = 524291, 20
X = N * (N * N - 1) // 3
Y = X - 2 * (N // 2)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(text):
    return sha256(text.encode()).hexdigest()


def load():
    blob = Path(__file__).with_name("raw.json.xz").read_bytes()
    check(sha256(blob).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def driver(files, sources):
    snippets = "".join(
        fragment for path in ITEMS for _, _, fragment in sources[path]["excerpts"]
    )
    return (
        '#[allow(dead_code)]\n#[path = "simd/isa.rs"]\nmod isa;\n'
        '#[allow(dead_code)]\n#[path = "simd/covariance_common.rs"]\n'
        "mod covariance_common;\nmod covariance_f64 {\n"
        + files["simd/covariance_f64.rs"]
        + "\n"
        + snippets
        + files["experiment.rs"]
        + "\n}\nfn main() { covariance_f64::study(); }\n"
    )


def verify(data, source=None, against=None):
    files, sources = dict(data["files"]), data["sources"]
    check(set(sources) == set(ITEMS), "source items")
    check(files["source"].splitlines() == [SOURCE, TREE], "source revision")
    check(sha(files["inputs.sha256"]) == MANIFEST, "input manifest")
    pins = dict(row.split("  ")[::-1] for row in files["inputs.sha256"].splitlines())
    files["probe.rs"] = driver(files, sources)
    kept = set(pins) - {"probe", "probe.s"}
    receipts = ("inputs.sha256", "raw.sha256", "decisions.txt")
    check(set(files) == kept | set(receipts) | {"raw.csv"}, "inventory")
    for path in kept:
        check(sha(files[path]) == pins[path], path)
    if source:
        root = source / "crates/gafime-cpu/src"
        for path in kept:
            if path.startswith("simd/"):
                check((root / path).read_bytes() == files[path].encode(), path)
        for path in ITEMS:
            buf = (root / path).read_bytes()
            check(sha256(buf).hexdigest() == sources[path]["sha256"], path)
            lines = buf.decode().splitlines(keepends=True)
            for lo, hi, text in sources[path]["excerpts"]:
                check(text == "".join(lines[lo - 1 : hi]), "source excerpt")
    if against:
        for name, text in files.items():
            check((against / name).read_bytes() == text.encode(), "original " + name)
        for name in ("probe", "probe.s"):
            check(sha256((against / name).read_bytes()).hexdigest() == pins[name], name)

    check(sha(files["raw.csv"]) == RAW, "raw digest")
    check(files["raw.sha256"] == f"{RAW}  raw.csv\n", "CSV receipt")
    g = data["guard"]
    span = datetime.fromisoformat(g["finish"]) - datetime.fromisoformat(g["start"])
    check(
        data["plan"] == "opposed-a cpu .035 1.2 90 bash ops/opposed/run.sh a\n"
        and g["name"] == "opposed-a"
        and (g["disk_gib"], g["memory_gib"]) == (0.035, 1.2)
        and g["rc"] == 0
        and g["reason"] is None
        and 0 < g["elapsed"] <= 90
        and abs(span.total_seconds() - g["elapsed"]) <= 1
        and g["output"] == "".join(f"{sha(files[k])}  {k}\n" for k in receipts),
        "guard receipt",
    )
    return files


def seed(j):
    if j == -1:
        return 0
    mask = 2**64 - 1
    stride = 0x9E3779B97F4A7C15
    x = 7 ^ (0xA5A5A5A5 * stride) ^ (j * 0xD1B54A32D192ED03)
    x = (x + stride) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def word(x):
    return struct.pack(">d", x).hex()


def finish(fields):
    check(all(len(s) == 16 for s in fields), "moment width")
    xx, yy, xy, score = [struct.unpack(">d", bytes.fromhex(s))[0] for s in fields]
    check(all(map(math.isfinite, (xx, yy, xy, score))) and min(xx, yy) > 0, "moments")
    value = max(-1.0, min(1.0, xy / math.sqrt(xx * yy)))
    check(word(value) == fields[-1], "finalizer")
    return score


def controls(raw):
    # The fixed family contains both columns, even when only ID 0 is reported.
    rows = iter(csv.reader(raw.splitlines()))
    effects, summaries, report, b_rows = [], [], [], {}
    for swap in (50, 0):
        cross, scores = {}, {}
        for j in range(-1, DRAWS):
            for col in (0, 1):
                row = next(rows, [])
                prefix = ["row", str(swap), str(j), f"{seed(j):016x}", str(col)]
                check(len(row) == 24 and row[:5] == prefix, "draw order or seed")
                check(row[5:7] == [str(X), str(Y)], "integer norms")
                cross[j, col] = int(row[7])
                check(cross[j, col] ** 2 <= X * Y, "integer cross product")
                scores[j, col] = [finish(row[i : i + 4]) for i in (8, 12, 16)]
                if col == 1 and j >= 0:
                    scores[j, col].append(finish(row[20:]))
                else:
                    check(row[20:] == ["-"] * 4, "fault outside column 1 draws")
                if col == 1:
                    check(row[3:] == b_rows.setdefault(j, row[3:]), "changed column 1")

        cut = cross[-1, 0]
        check(cut == Y - (2 * swap) ** 2 and cross[0, 1] == -Y, "fixture geometry")
        check(cut > abs(cross[-1, 1]), "integer shortlist")
        exact = [
            j for j in range(DRAWS) if max(abs(cross[j, c]) for c in (0, 1)) >= cut
        ]
        check(
            exact == [0] and next(rows, []) == ["ideal", str(swap), "1"], "exact hits"
        )
        report.append(
            f"swap={swap} exact cutoff numerator={cut} draw0={-cross[0, 1]} hits={exact}"
        )
        for index, rung in enumerate(RUNGS):
            observed = scores[-1, 0][index]
            check(observed > abs(scores[-1, 1][index]), "typed shortlist")
            check(abs(scores[0, 0][index]) < observed, "column 0 alone hits")
            decision = ["decision", str(swap), rung]
            result = {"swap": swap, "rung": rung, "cutoff": observed.hex()}
            for route, second in (("typed", index), ("injected", 3)):
                maxima = [
                    max(abs(scores[j, 0][index]), abs(scores[j, 1][second]))
                    for j in range(DRAWS)
                ]
                check(max(maxima[1:]) < observed, "unexpected later hit")
                check(scores[0, 1][second] == -maxima[0], "opposed sign")
                hits = [j for j, value in enumerate(maxima) if value >= observed]
                p = (1 + len(hits)) / (1 + DRAWS)
                signal = int(p <= 0.05)
                result[route] = [maxima[0].hex(), hits, p, signal]
                decision.extend([str(len(hits)), word(p), str(signal)])
            check(next(rows, []) == decision, "native decision")
            typed, injected = result["typed"], result["injected"]
            if typed[-1] != injected[-1]:
                effects.append((swap, rung))
            report.append(
                f"{rung} observed {observed.hex()} draw0 typed / wrong "
                f"{typed[0]} {injected[0]} hits,p,signal {typed[1:]} {injected[1:]}"
            )
            summaries.append(result)
    check(next(rows, None) is None, "trailing rows")
    report.append(f"Decision changes under the injected fault {effects}")
    return summaries, "\n".join(report) + "\n"


def replay(data, source=None, against=None, extract=None):
    files = verify(data, source, against)
    summaries, report = controls(files["raw.csv"])
    check(report == files["decisions.txt"], "guarded report")
    if extract:
        extract.mkdir()
        for name, text in files.items():
            path = extract / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as output:
                output.write(text.encode())
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="historical checkout")
    parser.add_argument(
        "--against", type=Path, help="complete original record directory"
    )
    parser.add_argument(
        "--extract", type=Path, help="recover text into a fresh directory"
    )
    print(
        json.dumps(
            replay(load(), **vars(parser.parse_args())), indent=2, allow_nan=False
        )
    )
