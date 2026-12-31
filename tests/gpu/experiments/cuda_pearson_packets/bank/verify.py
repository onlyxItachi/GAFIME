"""Offline audit of the two CUDA bank receipts, GAFIME 3fa430e4. CPython >=3.13.

python3 -IBS verify.py [--replay-bank] [CHECK.csv BANK.csv]
Default mode checks all scalar decisions and p-values, plus independent T256 reconstruction
of check. --replay-bank also reconstructs long inputs (over 70M null terms).
The model covers only the fixed finite unscaled unary inputs and bijections.
Only scalar words were logged. GPU moments and K>0 words were checked in-process.
"""
import argparse
import functools
import hashlib
import json
import lzma
import math
from pathlib import Path
import random
import struct
import sys

ROOT = Path(__file__).resolve().parents[5] / "docs/evidence"
ARCHIVE = ROOT / "v1.1-pearson-ties/main-cuda.json"
SHA = {"check": "f336ccf01686dcfc7a488b7574dfd55ecf35dfbde361e35112dd03a7e5f57e73",
       "bank": "71e1c7c4110593033bf8c1566998f5adba89deacac57d2499ee1af6c7fd137f4",
       "archive": "252a7044e065c8342f4f80eaa67c48ce1ee6ea2e5222d9470d31125cbf8eea26"}
CASES = {
    "check": [(f"hot{n}", n, 3, 25 if n == 517 else 15)
              for n in (15, 255, 257, 513, 517, 1023, 1025)] + [
        ("hidden", 9, 2, 2), ("tie", 4, 1, 7), ("miss", 4, 1, 7),
        ("constant", 257, 3, 3), ("single", 257, 1, 1), ("tail", 521, 7, 5)],
    "bank": [("narrow", 65539, 1, 1), ("many", 65539, 32, 15), ("aligned", 4099, 64, 16)],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def word(x):
    return struct.pack(">d", x).hex()


def shuffle(y, j):
    mask = (1 << 64) - 1
    state = 201 ^ (j * 0xD1B54A32D192ED03 & mask) ^ 0xA5A5A5A59E3779B9
    z = y.copy()
    for i in range(len(z) - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & mask
        t = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        t = ((t ^ (t >> 27)) * 0x94D049BB133111EB) & mask
        k = (t ^ (t >> 31)) % (i + 1)
        z[i], z[k] = z[k], z[i]
    return z


def inputs(profile, name, n, w):
    hot = [1.] + [0.] * (n - 1)
    if name.startswith("hot"):
        return [[5.] * n, hot, [-v for v in hot]], [float(i < n // 3) for i in range(n)]
    if name == "hidden":
        return [hot, hot[-7:] + hot[:-7]], hot
    if name in ("tie", "miss"):
        d = 2. ** (-28 if name == "tie" else -22)
        y = [d, 1., -d, -1.]
        return [y], y

    # std::mt19937 single-word initialization differs from Random.seed(201).
    state = [201]
    for i in range(1, 624):
        prev = state[-1]
        state.append((1812433253 * (prev ^ (prev >> 30)) + i) & 0xffffffff)
    rng = random.Random(0)
    rng.setstate((3, (*state, 624), None))

    def sample():
        return (rng.getrandbits(32) % 257 - 128) / 127

    def store(x):
        return struct.unpack("f", struct.pack("f", x))[0] if profile == "mixed" else x

    x = [[store(sample()) for _ in range(n)] for _ in range(w)]
    if w < 4:
        return x, [store(.1 if name == "constant" else sample()) for _ in range(n)]
    x[0], x[2] = [5.] * n, [-v for v in x[1]]
    y = [store(sample() - .1 * a + .011 * b) for a, b in zip(x[1], x[3])]
    return x[3:] + x[:3], y


def fold(x, y=None):
    lanes = [0.] * 256
    if y is None:
        for i, a in enumerate(x):
            lanes[i % 256] += a
    else:
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            lanes[i % 256] = math.fma(a, b, lanes[i % 256])
    for s in (128, 64, 32, 16, 8, 4, 2, 1):
        for i in range(s):
            lanes[i] += lanes[i + s]
    return lanes[0]


def center(x):
    mu = fold(x) / len(x)
    dx = [a - mu for a in x]
    ss = 0. if x.count(x[0]) == len(x) else fold(dx, dx)
    require(math.isfinite(mu) and math.isfinite(ss), "nonfinite model moment")
    return dx, ss


@functools.cache
def model(profile, name, n, w, draws):
    xs, y = inputs(profile, name, n, w)
    for i, x in enumerate(xs):
        xs[i] = center(x)
    dy, sy = center(y)

    def scores(z, target_ss=sy):
        result = []
        for dx, sx in xs:
            value = fold(dx, z) / math.sqrt(sx * target_ss) if sx and target_ss else 0.
            require(math.isfinite(value), "nonfinite model score")
            result.append(max(-1., min(1., value)))
        return result

    rows = [scores(dy)]
    ideal = 0
    for j in range(draws):
        z = shuffle(dy, j)
        rows.append(scores(z))
        if name.startswith("hot"):
            ideal += z[0] > 0
        if name == "hot15" and j == 6:
            threshold = rows[0][1]
            require(rows[-1][1] == math.nextafter(threshold, 0.) and
                    scores(z, fold(z, z))[1] == threshold, "cached norm witness")
    return rows, ideal


def verify(mode, raw, archive, replay_bank):
    lines = raw.decode("ascii").split("\n")
    cursor = 0

    def row(*fields, width=0):
        nonlocal cursor
        cursor += 1
        at = f"{mode} line {cursor} ({fields[0]})"
        require(cursor <= len(lines), at + " missing")
        parts = lines[cursor - 1].split(",")
        require(len(parts) == len(fields) + width and parts[:len(fields)] == list(map(str, fields)), at)
        values = []
        for token in parts[len(fields):]:
            require(len(token) == 16 and all(c in "0123456789abcdef" for c in token), at + " word")
            x = struct.unpack(">d", bytes.fromhex(token))[0]
            require(abs(x) <= 1, at + " nonfinite or out of range")
            values.append(x)
        return values

    row("pearson98", 1, mode, 0, "NVIDIA GeForce RTX 4060 Laptop GPU", "sm_89", 24, 32, 256, 13050, 13050)
    counts = dict(cases=0, observed=0, nulls=0, maxima=0, prefixes=0, pvalues=0, modeled=0)
    for name, n, w, d in CASES[mode]:
        for profile, size in (("mixed", 4), ("fp64", 8)):
            r = 1 if name == "hidden" else w
            tag = f"{profile} {name}"
            row("case", profile, name, n, w, d, r, n*d*size, d*(w+2)*8)
            obs = row("observed", width=w)
            hits = [0] * r
            table = [obs]
            for j in range(d):
                best, *scores = row("draw", j, width=w+1)
                require(word(best) == word(max(map(abs, scores))), f"{tag} draw {j} maxT")
                table.append(scores)
                hits = [h + (best >= abs(t)) for h, t in zip(hits, obs[:r])]
                row("prefix", j, *hits)
            if mode == "check" or replay_bank:
                expected, ideal = model(profile, name, n, w, d)
                for i, (actual, wanted) in enumerate(zip(table, expected, strict=True)):
                    require(list(map(word, actual)) == list(map(word, wanted)), f"{tag} score row {i}")
                counts["modeled"] += w*(d+1)
            if w >= 4:
                require(all(word(v[-3]) == word(0.) and word(v[-2]) == word(-v[-1]) for v in table),
                        tag + " constant or sign pair")
            p = [word((h+1)/(d+1)) for h in hits]
            if name.startswith("hot"):
                row("hot", ideal, hits[1])
                old = archive[n, d]
                require((obs[1].hex(), hits, p[1]) ==
                        (old["r"], [d, old["hits"], old["hits"]], word(float.fromhex(old["p"]))),
                        tag + " archived tie")
            for k in (0, 1, 2, 4):
                row("arm", k, 1 if k else d, w*((d+k-1)//k if k else d), *p)
            counts["cases"] += 1
            counts["observed"] += w
            counts["nulls"] += w*d
            counts["maxima"] += d
            counts["prefixes"] += r*d
            counts["pvalues"] += 4*r
    row("PASS")
    require(lines[cursor:] == [""], mode + " extra rows or missing final newline")
    return counts


def negative_tests(raw, archive):
    # Reject mutations through the parser and model before applying the file pins.
    cases = [(b"PASS\n", b""), (b"PASS\n", b"PASS\nPASS\n"),
             (b"observed,0", b"observed,8"), (b"3fd83091e6a7f7e8", b"7ff8000000000000"),
             (b"3fd83091e6a7f7e7", b"3fd83091e6a7f7e8"),
             (b"draw,0,", b"draw,1,"), (b"draw,0,3", b"draw,0,b"),
             (b"prefix,0,1,0,0", b"prefix,0,1,1,0"), (b"hot,7,3", b"hot,7,7"),
             (b"arm,4,1,12,", b"arm,4,1,15,"), (b"3ff0000000000000", b"3fe0000000000000")]
    for old, new in cases:
        require(old in raw, "missing test anchor")
        try:
            verify("check", raw.replace(old, new, 1), archive, False)
        except ValueError:
            continue
        raise ValueError(f"accepted bad row {old!r}")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-bank", action="store_true")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args()
    require(hasattr(math, "fma"), "requires CPython 3.13+ with math.fma")
    paths = args.paths or [ROOT / f"v1.1-cuda-pearson-packets/{mode}.csv.xz" for mode in CASES]
    require(len(paths) == 2, "expected CHECK.csv BANK.csv")
    with args.archive.open("rb") as source:
        archived = source.read(131073)
    require(hashlib.sha256(archived).hexdigest() == SHA["archive"], "archive pin")
    archive = {(r["rows"], r["draws"]): r["observed"] for r in json.loads(archived)["records"]}
    result = {}
    for mode, path in zip(CASES, paths):
        opener = lzma.open if path.suffix == ".xz" else open
        with opener(path, "rb") as source:
            raw = source.read(131073)
        require(len(raw) <= 131072, mode + " record bound")
        result[mode] = verify(mode, raw, archive, args.replay_bank)
        require(hashlib.sha256(raw).hexdigest() == SHA[mode], mode + " receipt pin")
        if mode == "check":
            result["rejected_mutations"] = negative_tests(raw, archive)
    print(json.dumps(dict(status="PASS", **result), sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f"FAIL: {error}")
