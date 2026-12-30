"""Compare a trusted, separately built signed_cuts.cpp with signed_envelope.py.

CPU-only arithmetic controls. The denominators are test inputs, including
synthetic boundary values. No native moments, GPU execution or timing evidence.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

import signed_envelope as audit
from signed_envelope import require


SEED = 73061
MAX_N = 1 << 18


def fixtures():
    yield {0: 2, 1: 1}, {0: 1, 1: 1, 4: 1}  # unattained minimum residue
    yield {0: 8, 1: 1}, {-1: 1, 0: 8}
    yield {-2: 3, 1: 3}, {-3: 2, 0: 2, 3: 2}  # dyadic means at n=6
    flat = {-128: MAX_N}
    rare = {-128: MAX_N - 1, 127: 1}
    balanced = {-128: MAX_N // 2, 127: MAX_N // 2}
    yield flat, flat
    yield rare, flat
    yield flat, balanced
    yield rare, {-128: 1, 127: MAX_N - 1}
    yield balanced, balanced

    # Keep the mean numerator odd. Straddle both mass boundaries at n=2^17.
    n = 1 << 17
    for m in (4095, 4096, 8191, 8192):
        h = {-8: m, 0: n - 2 * m - 1, 1: 1, 8: m}
        yield h, h
    for row in audit.wide():
        ones = row["ones"]
        h = {-8: 8188, -1: 449 - ones, 0: 114246, 1: ones, 8: 8189}
        # Ensure the exact 441-hit and 442-open controls reach the driver.
        anchor = float.fromhex(row["d"]), float.fromhex(row["q"])
        require(anchor in levels(audit.pair(h, h)), "missing wide threshold")
        yield h, h

    rng = random.Random(SEED)

    def histogram(n, bins):
        # Partition n with at most 255 split points, independent of row count.
        values = rng.sample(range(-128, 128), min(n, bins))
        edges = [0, *sorted(rng.sample(range(1, n), len(values) - 1)), n]
        return {v: edges[i + 1] - edges[i] for i, v in enumerate(values)}

    sizes = [3, 4, 6, 9, 31, 32, 127, 128, 129, 256, 521, 8191, 8192, 8193,
             16384, 32768, 65535, 65536, 65537, 131072, MAX_N - 1, MAX_N]
    sizes.extend(rng.randint(3, MAX_N) for _ in range(32))
    for n in sizes:
        for bins in (2, 3, 17, 256):
            yield histogram(n, bins), histogram(n, rng.randint(2, 256))


def levels(p):
    # The endpoint scale places thresholds near reachable integers. It also
    # reproduces the symbolic wide controls' product and square root.
    s = max(0.25, p.upper / p.n)
    d = math.sqrt(s * s) if p.upper else 0.0
    tests = {(d, q) for q in (0., math.ulp(0.), sys.float_info.min, audit.TINY, .125, .5, 1.)}
    if d:
        for k in (1, p.lower, p.neg, p.pos, p.cap - 1, p.cap, p.cap + 1):
            if 0 < k <= audit.LIMIT:
                tests.add((d, (k / p.n) / d))
        top = float(8 * 128**2 * p.n)
        for scale in (.25, math.nextafter(.25, 1.), math.nextafter(top, 0.), top):
            k = min(audit.LIMIT, math.ceil(scale * p.n / 2))
            tests.add((scale, (k / p.n) / scale))
            tests.add((scale, 1.))
    return sorted({(den, v) for den, q in tests
                   for v in (math.nextafter(q, 0.), q, math.nextafter(q, math.inf))})


def word(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def prepare():
    pairs = list(fixtures())
    wire = [str(len(pairs))]
    expected = []
    caps, verdicts = Counter(), Counter()
    for i, (x, y) in enumerate(pairs):
        p = audit.pair(x, y)
        wire.append(str(p.n))
        for h in (x, y):
            wire.append(str(len(h)))
            wire.extend(f"{v} {m}" for v, m in sorted(h.items()))
        # On {0}, Python uses period n and C++ uses 1. Both enumerate only 0.
        expected.append((f"pair {i}", (p.neg, p.pos, p.step if p.upper else 1, p.cap)))
        caps[{-1: "none", audit.LIMIT: "full"}.get(p.cap, "partial")] += 1
        thresholds = levels(p)
        wire.append(str(len(thresholds)))
        for d, q in thresholds:
            wire.append(f"{word(d)} {word(q)}")
            cuts = audit.cut(p.n, d, q)
            flag = audit.envelope(p, cuts)
            verdicts[("open", "miss", "hit")[flag]] += 1
            expected.append((f"pair {i} d={d.hex()} q={q.hex()}", (*cuts, flag)))
    require(len(caps) == len(verdicts) == 3, "missing decision class")
    return ("\n".join(wire) + "\n").encode("ascii"), expected, caps, verdicts


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    path = args.binary
    require(path.is_absolute() and path.is_file() and not path.is_symlink(), "binary path")
    require(sys.float_info.mant_dig == 53 and sys.float_info.rounds == 1 and math.ulp(0.) > 0,
            "requires binary64 round-to-nearest with subnormals")
    wire, expected, caps, verdicts = prepare()
    require(digest(path) == args.sha256, "binary SHA-256")
    output = subprocess.run([str(path)], input=wire, stdout=subprocess.PIPE, check=True).stdout
    require(digest(path) == args.sha256, "binary changed during execution")
    for line, (where, want) in zip(output.splitlines(), expected, strict=True):
        got = line.decode("ascii")
        require(got == " ".join(map(str, want)), f"{where}: got {got}, expected {want}")
    print(json.dumps(dict(
        schema="gafime.signed-cuts.host.v1", denominators="synthetic", seed=SEED,
        pairs=sum(caps.values()), caps=caps, thresholds=sum(verdicts.values()), verdicts=verdicts,
        python=sys.version.split()[0], payload_sha256=args.sha256,
        runner_sha256=digest(Path(__file__)), oracle_sha256=digest(Path(audit.__file__)),
        wire_sha256=hashlib.sha256(wire).hexdigest(), stdout_sha256=hashlib.sha256(output).hexdigest(),
    ), sort_keys=True))


if __name__ == "__main__":
    main()
