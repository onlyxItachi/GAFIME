"""Check isolated typed/compact rank pairs. No archived or native code runs."""

import argparse
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
import lzma
import math
from pathlib import Path
from statistics import median
import struct

ARCHIVE = "3de5f4570af5ac1493cc6c52d4cccdd5d0f947aba778f804283d467201094ecf"
REQUIRED = "8c829c8abf56635ed834fe24e466f9659a22c076b27bb9a3bde1c064dd64c67d"
SOURCE = "e82ce25427b4de343bc258110bc509957df6c8ae"
TREE = "eb67b81f97f435e1ee98b1910e869c1e4b09dcac"
STEPS = ("build", "check", "1", "2", "3", "4")
RUNGS = ("scalar", "sse42", "avx2", "avx512")
ARMS = ("typed", "heap", "scratch", "ordered")
CASES = (
    (4096, "pairs"),
    (65537, "shuffle"),
    (233010, "shuffle"),
    (300079, "pairs"),
    (300080, "pairs"),
    (350115, "shuffle"),
    (524291, "pairs"),
    (1048575, "shuffle"),
    (2097152, "pairs"),
)
FOIL = 524291


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(text):
    return sha256(text.encode()).hexdigest()


def load():
    raw = Path(__file__).with_name("raw.json.xz").read_bytes()
    check(sha256(raw).hexdigest() == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(raw))


def driver(files):
    # Reconstruct the measured assembly of sources independently of run.sh.
    scan = files["scan.rs"]

    def segment(left, right):
        start = scan.index(left)
        return scan[start : scan.index(right, start)]

    return (
        segment("#[allow(dead_code)]", "    use super::isa::IsaLevel;")
        + files["simd/covariance_f64.rs"]
        + "\n"
        + segment("    fn bits(", "    fn integer(")
        + segment("    fn legal(", "    fn verify(")
        + files["ordered.rs"]
        + files["check.rs"]
        + "}\nfn main(){covariance_f64::study()}\n"
    )


def verify(data, against=None, source=None):
    files = dict(data["files"])
    check(
        sha(files["required"]) == REQUIRED
        and files["source"].splitlines() == [SOURCE, TREE],
        "manifest or revision",
    )
    files["probe.rs"] = driver(files)
    pins = {
        name: h for h, name in (r.split("  ") for r in files["required"].splitlines())
    }
    absent = {"probe", "probe.s"}
    for name, h in pins.items():
        if name not in absent:
            check(sha(files[name]) == h, name)
        if against:
            check(
                sha256((against / name).read_bytes()).hexdigest() == h,
                "original " + name,
            )
    check(
        set(data["caller"]) == {"kernels/precision.rs", "kernels/precision/draw.rs"},
        "caller paths",
    )
    if source:
        root = source / "crates/gafime-cpu/src"
        for name in pins:
            if name.startswith("simd/"):
                check(
                    sha256((root / name).read_bytes()).hexdigest() == pins[name], name
                )
        for name, row in data["caller"].items():
            raw = (root / name).read_bytes()
            check(sha256(raw).hexdigest() == row["sha256"], name)
            lines = raw.decode().splitlines(keepends=True)
            for lo, hi, text in row["excerpts"]:
                check(text == "".join(lines[lo - 1 : hi]), "caller excerpt")

    wanted = (set(pins) - absent) | {"required"}
    previous = None
    for s, guard, line in zip(
        STEPS, data["guards"], data["plan"].splitlines(), strict=True
    ):
        name = "ordered-a-" + s
        check(
            line == f"{name} cpu .026 1.63 106 bash ops/long-fold/run.sh {s} a", "plan"
        )
        a, b = map(datetime.fromisoformat, (guard["start"], guard["finish"]))
        check(
            guard["name"] == name
            and guard["rc"] == 0
            and guard["reason"] is None
            and (previous is None or previous <= a)
            and 0 < guard["elapsed"] <= (b - a).total_seconds() + 1.001,
            "guard",
        )
        previous = b
        path = "required" if s == "build" else f"process{s}.csv"
        receipt = sha(files[path]) + "  " + path
        output = files[path].splitlines()[-4:] if s == "check" else []
        check(guard["output"] == output + [receipt], "wrapper digest")
        if s != "build":
            wanted.update((path, path + ".sha256"))
            check(files[path + ".sha256"] == receipt + "\n", "CSV digest")
    check(set(files) == wanted, "file inventory")
    if against:
        check(
            all(
                (against / name).read_bytes() == files[name].encode() for name in wanted
            ),
            "external receipts",
        )
    return files


def decode(word):
    (value,) = struct.unpack(">d", bytes.fromhex(word))
    check(-1 <= value <= 1, "invalid score")
    return value


def exact_pair(n, kind, score):
    x = n * (n * n - 1) // 3
    y = x - 2 * (n // 2)
    v = (y if kind == "pairs" else -y) / math.sqrt(float(x) * float(y)) if y else 0.0
    check(struct.pack(">d", v).hex() == score, "exact pair")


def controls(text):
    sizes = [
        *range(1, 36),
        *range(300078, 300082),
        *range(350112, 350128),
        FOIL,
        1048575,
        1048583,
        2097151,
        2097152,
    ]
    kinds = "pairs skew shuffle opposed constant_x constant_y both_constant".split()
    expected = [
        (n, k)
        for n in sizes
        for k in kinds
        if n <= 350127 or k in ("pairs", "shuffle", "opposed")
    ]
    expected.extend(
        (FOIL, k)
        for k in ["X", "W", "Y", *[f"{col}-{j}" for j in range(20) for col in "XW"]]
    )
    lines = text.splitlines()
    bits = {}
    differences = []
    for line, key in zip(lines[:-4], expected, strict=True):
        n, k = key
        head, count, kind, *words = line.split(",")
        check(
            [head, count, kind] == ["score", str(n), k] and len(words) == 4,
            "control order",
        )
        values = list(map(decode, words))
        if n <= 300079:
            check(len(set(words)) == 1, "short regrouping")
            if k in ("pairs", "opposed"):
                exact_pair(n, k, words[0])
        if "constant" in k:
            check(all(v == 0 for v in values), "constant axis")
        if len(set(words)) > 1:
            differences.append(max(values) - min(values))
        bits[key] = words
    check(bits[FOIL, "X"] == bits[FOIL, "pairs"], "duplicated observation")
    x = FOIL * (FOIL**2 - 1) // 3
    y = x - (FOIL - 1)
    check(x * (y - 256**2) ** 2 > y**3, "exact draw-zero exceedance")
    decisions = {}
    for i, (isa, line) in enumerate(zip(RUNGS, lines[-4:], strict=True)):

        def score(k):
            return decode(bits[FOIL, k][i])

        threshold = score("X")
        check(0 <= abs(score("W")) < threshold and score("Y") == 1.0, "observed family")
        check(
            abs(score("X-0")) < min(threshold, score("W-0")),
            "draw-zero maximum",
        )
        hits = [
            j
            for j in range(20)
            if max(abs(score(f"{c}-{j}")) for c in "XW") >= threshold
        ]
        top = int(threshold < 1)
        check(
            hits == ([] if i == 0 else [0])
            and top == int(i != 0)
            and line == f"decision,{i},{top},{len(hits)},{1 + len(hits)}",
            "decision",
        )
        p = (len(hits) + 1) / 21
        decisions[isa] = dict(
            cutoff=threshold.hex(),
            foil=score("W-0").hex(),
            top=top,
            hits=hits,
            p=p,
            nominal_signal=p <= 0.05,
        )
    check(len({r["foil"] for r in decisions.values()}) == 1, "draw-zero foil")
    return bits, dict(
        scores=len(bits),
        different=len(differences),
        max_gap=max(differences),
        decisions=decisions,
    )


def calibrate(files, guards, bits):
    costs = defaultdict(list)
    words = {}
    for p, guard in enumerate(guards[2:], 1):
        lines = files[f"process{p}.csv"].splitlines()
        check(len(lines) == len(CASES) * 32, "trial count")
        elapsed = 0
        for index, line in enumerate(lines):
            pos, offset = divmod(index, 32)
            j = ((pos if p <= 2 else len(CASES) - 1 - pos) + 4 * ((p - 1) % 2)) % len(
                CASES
            )
            n, k = CASES[j]
            rnd, slot = divmod(offset, 4)
            arm = ([0, 1, 3, 2][slot if rnd < 4 else 3 - slot] + p + j + rnd) % 4
            prefix, raw, calls, word = line.rsplit(",", 3)
            check(
                prefix == f"trial,{p},{pos},{j},{n},{k},{rnd},{slot},{arm}",
                "trial order",
            )
            ns, count = int(raw), int(calls)
            check(ns > 0 and count == max(2, math.ceil(2**21 / n)), "clock or calls")
            elapsed += ns
            decode(word)
            check(word == words.setdefault(j, word), "replicate")
            if (n, k) in bits:
                check(word == bits[n, k][3], "AVX-512 control")
            if n <= 300079 and k == "pairs":
                exact_pair(n, k, word)
            costs[j, p, arm].append(ns / count)
        check(elapsed <= 1e9 * (guard["elapsed"] + 0.001), "guard clock")
    rows = []
    for j, (n, k) in enumerate(CASES):
        med = [[median(costs[j, p, a]) for p in range(1, 5)] for a in range(4)]
        ratios = [[x / y for x, y in zip(row, med[3], strict=True)] for row in med[:3]]
        rows.append(
            dict(
                n=n,
                fixture=k,
                bits=words[j],
                median_us=[median(v) / 1000 for v in med],
                over_ordered=[median(r) for r in ratios],
                wins=[sum(v > 1 for v in r) for r in ratios],
            )
        )
    return rows


def replay(data, against=None, source=None, extract=None):
    files = verify(data, against, source)
    bits, report = controls(files["processcheck.csv"])
    report.update(
        source=SOURCE,
        tree=TREE,
        arms=ARMS,
        calibration=calibrate(files, data["guards"], bits),
    )
    if extract:
        extract.mkdir()
        for name, text in files.items():
            path = extract / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(text.encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="historical checkout")
    parser.add_argument(
        "--against",
        type=Path,
        help="complete original capture, including executable and assembly",
    )
    parser.add_argument(
        "--extract", type=Path, help="recover text files in a new directory"
    )
    print(
        json.dumps(
            replay(load(), **vars(parser.parse_args())), indent=2, allow_nan=False
        )
    )
