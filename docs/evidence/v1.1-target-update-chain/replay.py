"""Bounded replay of the native target update and significance receipts."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import runpy
import struct
import subprocess

ROOT = Path(__file__).resolve().parent
PIN = "0e7d5e2216734a9267b1e00a9efef22d91d40f8be33a76b8cf0e238c804068f5"
PROOFS = {
    "cuda": "231118ad35e842bbb8319a9fefd24082f5823c8f3a786e602cf3a957eebd111d",
    "rocm": "3398342d01749687764f50a6f74861e3c135c99a37b52c72d6413534e04da1d0",
}
ARMS = {"cuda": ["main", "CM2", "SW1"], "rocm": ["main", "HM3", "SW1"]}
HEADERS = (
    "gafime_gpu_abi.hpp",
    "gafime_gpu_internal_abi.hpp",
    "precision_abi_smoke_adapter.hpp",
)
LABELS = ("legacy", "fp32", "mixed", "fp64")
SEEDS = (0xBEED239A2865DE74, 0xBEED239A2865DE1B)
TAGS = set("GE GG IE IG XE XG PIE PIG PXE PXG".split())
SCORES = set("OBS SHUFFLE GATHER DOT NULL".split())


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file(name, digest):
    path = ROOT / name
    need(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 65536,
        "file scope",
    )
    data = path.read_bytes()
    need(sha(data) == digest, "file digest")
    return data


def listing(pairs):
    return sha("".join(f"{digest}  {name}\n" for name, digest in pairs).encode("ascii"))


def unpack(packed):
    codec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=8 << 20)
    data = codec.decompress(packed, max_length=2 << 20)
    need(codec.eof and not codec.unused_data, "single bounded XZ stream")
    return data


def verify_identity(pin, streams, header):
    need(
        pin["schema"] == "target-update-chain.1" and pin["capture"] == "2026-12-29",
        "schema",
    )
    inputs = pin["input_hashes"]
    source_order = ("run.sh", "chain.cpp", "draws.py", "pins.tsv", "read.py")
    inputs_digest = listing((name, inputs[name]) for name in source_order)
    need(set(pin["payloads"]) == set(ARMS) == set(streams), "backend membership")
    sources = []
    for be, arms in ARMS.items():
        block = pin["payloads"][be]
        summary = block["summary"]
        need(block["returncode"] == 0 and summary["backend"] == be, "execution")
        need(
            summary["arms"] == arms == [a["arm"] for a in block["arms"]], "build order"
        )
        need(summary["legacy_significance"] is (be == "cuda"), "legacy coverage")
        need(list(streams[be]) == arms, "stream order")
        build = block["client"]
        need(
            build["chain.cpp"] == inputs["chain.cpp"] and build["draws.hpp"] == header,
            "client source",
        )
        need(
            all(build[n] == pin["payloads"]["cuda"]["client"][n] for n in HEADERS),
            "header drift",
        )
        build_order = ("command", "draws.hpp", *HEADERS, "chain.cpp", "client")
        build_digest = listing((name, build[name]) for name in build_order)
        identity = []
        files = {}
        for arm in block["arms"]:
            name = arm["arm"]
            hashes = arm["build_files"]
            binary = hashes[f"libgafime_{be}_v1.so"]
            line = (
                " ".join(
                    (
                        name,
                        arm["commit"],
                        arm["tree"],
                        listing(sorted(hashes.items())),
                        binary,
                    )
                )
                + "\n"
            )
            identity.append(line)
            sources.append(be + " " + line)
            data = streams[be][name]
            need(
                len(data) == arm["raw_bytes"] and sha(data) == arm["raw_sha256"],
                "raw digest",
            )
            need(
                data == streams[be]["main"] and sha(data) == summary["sha256"],
                "within-backend parity",
            )
            files[name + ".raw"] = sha(data)
            files[name + ".ident"] = arm["ident_sha256"]
        proof = []
        for ext in (".raw", ".ident"):
            proof.extend((n + ext, files[n + ext]) for n in sorted(arms))
        proof.extend(
            [
                ("build.sha", build_digest),
                ("input.sha", inputs_digest),
                ("identity", sha("".join(identity).encode("ascii"))),
                (
                    "summary.json",
                    sha(
                        (
                            json.dumps(summary, sort_keys=True, allow_nan=False) + "\n"
                        ).encode("ascii")
                    ),
                ),
            ]
        )
        need(listing(proof) == block["proof"] == PROOFS[be], "original proof")
    need(sha("".join(sources).encode("ascii")) == inputs["pins.tsv"], "native receipts")


def read():
    pin = json.loads(file("manifest.json", PIN))
    inputs = pin["input_hashes"]
    file("chain.cpp.txt", inputs["chain.cpp"])
    file("draws.py.txt", inputs["draws.py"])
    generator = runpy.run_path(str(ROOT / "draws.py.txt"))
    header = sha(generator["generate"]().encode("ascii"))
    for n, count in ((128, 3), (129, 7)):
        for legacy in (False, True):
            for d in range(count):
                need(
                    order(n, legacy, d) == generator["order"](n, legacy, d),
                    "index schedule",
                )
    packed = file("records.xz", pin["archive"]["sha256"])
    data = unpack(packed)
    need(
        len(packed) == pin["archive"]["bytes"]
        and len(data) == pin["archive"]["raw_bytes"],
        "archive size",
    )
    streams = {}
    at = 0
    for be in ARMS:
        streams[be] = {}
        for entry in pin["payloads"][be]["arms"]:
            stop = at + entry["raw_bytes"]
            streams[be][entry["arm"]] = data[at:stop]
            at = stop
    need(at == len(data), "stream lengths")
    verify_identity(pin, streams, header)
    return pin, streams, header


def verify_git(repo, pin):
    env = dict(
        os.environ,
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], env=env)

    for be in ARMS:
        block = pin["payloads"][be]
        previous = None
        for entry in block["arms"]:
            rev = entry["commit"]
            need(
                git("rev-parse", rev + "^{tree}").decode().strip() == entry["tree"],
                "Git tree",
            )
            for name in HEADERS:
                need(
                    sha(git("show", rev + ":src/common/" + name))
                    == block["client"][name],
                    "header",
                )
            if previous:
                git("merge-base", "--is-ancestor", previous, rev)
                paths = git(
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--name-only",
                    previous,
                    rev,
                    "--",
                    "src/common",
                    "src/" + be,
                    "cmake",
                    "CMakeLists.txt",
                )
                launcher = (
                    "src/cuda/precision_launcher.cu"
                    if be == "cuda"
                    else "src/rocm/launcher.hip"
                )
                expected = {launcher}
                if entry["arm"] == "SW1":
                    expected.add("src/common/gpu_abi_impl.hpp")
                else:
                    expected.update(
                        {
                            "src/common/covariance_policy.hpp",
                            "src/" + be + "/precision_abi_smoke.cpp",
                        }
                    )
                    expected.update(
                        {
                            "src/cuda/precision_kernels.cu",
                            "src/cuda/precision_kernels.cuh",
                        }
                        if be == "cuda"
                        else {"src/rocm/kernels.hip", "src/rocm/kernels.hpp"}
                    )
                need(
                    set(paths.decode().splitlines()) == expected, "native source scope"
                )
            previous = rev


# Compute each counter directly rather than advancing the generator from draws.py.
def order(n, legacy, d):
    mask = (1 << 64) - 1
    step = 0x9E3779B97F4A7C15

    def scramble(x):
        x &= mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    key = SEEDS[legacy] ^ (d * 0xD1B54A32D192ED03)
    key = (
        scramble((key ^ (0xA5A5A5A5 * step)) + step)
        if legacy
        else key ^ 0xA5A5A5A59E3779B9
    )
    rows = list(range(n))
    for counter, upper in enumerate(range(n, 1, -1), 1):
        j = scramble(key + counter * step) % upper
        rows[j], rows[upper - 1] = rows[upper - 1], rows[j]
    return rows


def dots(indices):
    # For binary x, sum(x*y) = 2 * sum(y where x == +1), since sum(y) == 0.
    result = []
    for slope, split in zip(
        (1, 2, 4, 5, 8, 10, 11, 13), (33, 28, 35, 26, 37, 24, 39, 22), strict=True
    ):
        offset = len(result) * 17
        positive = [
            i
            for i in range(126)
            if (slope * i + offset) % 63 < (split if i < 63 else 62 - split)
        ]
        positive.extend([126, 127])
        need(len(positive) == 64, "binary feature balance")
        result.append(
            2 * sum((indices[i] < 63) - (63 <= indices[i] < 126) for i in positive)
        )
    return result


@lru_cache(None)
def threshold(legacy):
    obs = dots(range(129))
    need(obs == [8, -12, 16, -20, 24, -28, 32, -36], "Pearson observations")
    nulls = [dots(order(129, legacy, d)) for d in range(7)]
    peaks = [max(map(abs, row)) for row in nulls]
    need(
        peaks
        == ([18, 26, 30, 18, 18, 22, 10] if legacy else [14, 18, 14, 18, 14, 26, 22]),
        "Pearson maxima",
    )
    return obs, nulls, peaks


def word(p, x):
    return int.from_bytes(struct.pack("<f" if p < 2 else "<d", x), "little")


def value(p, x):
    return struct.unpack(
        "<f" if p < 2 else "<d", x.to_bytes(4 if p < 2 else 8, "little")
    )[0]


def rank2(axis):
    start = 0
    rank = {}
    for label, size in sorted(Counter(axis).items()):
        rank[label] = 2 * start + size - 1
        start += size
    return [rank[t] for t in axis]


def correlation(x, y):
    n = len(x)
    xx = n * sum(a * a for a in x) - sum(x) ** 2
    yy = n * sum(b * b for b in y) - sum(y) ** 2
    xy = n * sum(a * b for a, b in zip(x, y, strict=True)) - sum(x) * sum(y)
    return xy / math.sqrt(xx * yy) if xx * yy else 0.0


def mi(x, y):
    # All distinct labels in these particular inputs occupy distinct bins at 96.
    n = len(x)
    a, b = Counter(x), Counter(y)
    k = min(len(a), len(b))
    if k < 2:
        return 0.0
    info = math.fsum(
        c / n * math.log(c * n / (a[i] * b[j]))
        for (i, j), c in Counter(zip(x, y, strict=True)).items()
    )
    return max(0.0, info - (len(a) - 1) * (len(b) - 1) / (2 * n)) / math.log(k)


ROWS = range(128)
X = [
    [2 * (i % 2) - 1 for i in ROWS],
    [2 * (i // 2 % 2) - 1 for i in ROWS],
    [int(i == 127) for i in ROWS],
    [2 * (i // 4 % 2) - 1 for i in ROWS],
]
Y = [
    [i % 2 for i in ROWS],
    [0] * 128,
    [-v for v in X[1]],
    [7] * 128,
    X[2],
    [2 * a + b for a, b in zip(X[0], X[1])],
]
Y += [Y[0], Y[1], Y[0]]


@lru_cache(None)
def score(y):
    out = []
    for x in X:
        m = mi(x, y)
        r = correlation(x, y)
        out.extend((m, correlation(rank2(x), rank2(y)), r, m, r * r))
    return out


def gathered(y):
    lo, hi = min(y), max(y)
    return [
        [lo] * 128,
        [hi if i // 8 % 2 else lo for i in ROWS],
        [lo if i // 4 % 2 else hi for i in ROWS],
        y,
        [y[i ^ 1] for i in ROWS],
        [hi] * 128,
    ]


def rows(backend):
    for p in range(4):
        supported = backend == "cuda" or p != 0
        for s, y in enumerate(Y):
            obs = score(tuple(y))
            for tag in ("OBS", "SOLO", "BADLEN"):
                yield tag, p, s, 0, obs
            if supported:
                for t, vals in enumerate(gathered(y), 1):
                    yield "GATHER", p, s, t, score(tuple(vals))
                for d in range(3):
                    null = tuple(y[i] for i in order(128, p == 0, d))
                    yield "SHUFFLE", p, s, d + 1, score(null)
                for tag in ("GE", "GG"):
                    for t in range(1, 7):
                        yield tag, p, s, t, None
                for t in range(2):
                    yield "BADIDX", p, s, t, [-99.0] * 15
                for tag in ("IE", "IG", "XE", "XG"):
                    for t in range(1, 4):
                        yield tag, p, s, t, None
            yield "END", p, s, 0, obs
        if supported:
            norm = math.sqrt((129 - 1 / 129) * 126)
            obs, nulls, _ = threshold(p == 0)
            yield "DOT", p, 9, 0, [x / norm for x in obs]
            for d, products in enumerate(nulls):
                yield "NULL", p, 9, d + 1, [x / norm for x in products]
            for tag in ("PIE", "PIG", "PXE", "PXG"):
                for t in range(1, 8):
                    yield tag, p, 9, t, None


def adjusted(obs, nulls):
    maxima = [[max(abs(x) for x in row[j::5]) for j in range(5)] for row in nulls]
    return [
        (1 + sum(m[j % 5] >= abs(x) for m in maxima)) / (len(maxima) + 1)
        for j, x in enumerate(obs[:15])
    ]


def check_raw(backend, raw):
    peaks = [threshold(legacy)[2] for legacy in (False, True)]
    hist = Counter()
    largest = [0.0] * 4
    observed = {}
    refs = {"GATHER": [], "SHUFFLE": []}
    count = 0
    typed = {}
    records = raw.decode("ascii").split("\n")
    need(records.pop() == "", "incomplete final line")
    need(len(records) == (1548 if backend == "cuda" else 1197), "record count")
    for entry, line in zip(rows(backend), records, strict=True):
        tag, p, s, t, expected = entry
        key = f"{tag} {p} {s} {t}"
        need(line.startswith(key + " "), f"order {key}")
        words = [int(x, 16) for x in line[len(key) + 1 :].split()]
        need(line == key + "".join(f" {v:x}" for v in words), f"format {key}")
        need(
            all(0 <= v < 1 << (32 if p < 2 else 64) for v in words), f"word range {key}"
        )
        if p and tag in TAGS | SCORES:
            typed[tag, p, s, t] = words
        x = [value(p, v) for v in words]
        need(all(map(math.isfinite, x)), f"nonfinite {key}")
        if expected is None:
            if s == 9:
                # Equal feature means, equal variances, centered y. All scores
                # have a common denominator. Count all hits using integers.
                expected = [
                    (1 + sum(m >= abs(dot) for m in peaks[p == 0][:t])) / (t + 1)
                    for dot in (8, -12, 16, -20, 24, -28, 32, -36)
                ]
            else:
                source = "GATHER" if tag.startswith("G") else "SHUFFLE"
                expected = adjusted(observed[p, s], refs[source][:t])
            need(words == [word(p, a) for a in expected], f"tails {key}")
            hist["prefix_calls"] += 1
            hist["tail_words"] += len(words)
        elif tag == "BADIDX":
            need(words == [word(p, a) for a in expected], f"error output {key}")
            hist["bad_offsets"] += 1
        elif tag in ("SOLO", "BADLEN", "END"):
            need(
                words == [word(p, v) for v in observed[p, s]],
                f"resident mismatch {key}",
            )
            hist[tag] += 1
        else:
            need(len(x) == len(expected), f"width {key}")
            for j, (a, b) in enumerate(zip(x, expected)):
                error = abs(a - b)
                largest[p] = max(largest[p], error)
                need(error <= (2e-6 if p < 2 else 2e-12), f"host oracle {key} slot {j}")
                if s < 9 and j % 5 in (0, 3, 4):
                    need(a >= 0, f"negative MI/R2 {key}")
            hist["oracle_words"] += len(words)
            if s < 9:
                need(words[0::5] == words[3::5], f"MI slots {key}")
                if all(v == 0 for v in expected):
                    need(not any(words), f"expected +0 {key}")
                if tag == "OBS":
                    observed[p, s] = x
                    refs = {"GATHER": [], "SHUFFLE": []}
                    if s in (6, 7, 8):
                        prior = 1 if s == 7 else 0
                        need(
                            words == [word(p, v) for v in observed[p, prior]],
                            f"ABA {key}",
                        )
                    hist["chain_states"] += 1
                else:
                    refs[tag].append(x)
                    if tag == "GATHER" and s == 0 and t == 3:
                        need(
                            x[16] == x[17] == -1
                            and x[15] == observed[p, s][0]
                            and all(abs(v) < 0.5 for v in x[:15]),
                            f"hidden winner {key}",
                        )
                        hist["hidden_witnesses"] += 1
        count += 1
    return dict(records=count, counts=dict(hist), max_abs_error=largest), typed


def compare(lhs, rhs):
    need(lhs.keys() == rhs.keys(), "typed shape")
    totals = {}
    for p in range(1, 4):
        tails = terms = diff = 0
        peak = 0.0
        for key, u in lhs.items():
            tag, profile, s, t = key
            if profile != p:
                continue
            v = rhs[key]
            if tag in TAGS:
                need(u == v, "typed p-values")
                tails += len(u)
            else:
                for a, b in zip(u, v, strict=True):
                    terms += 1
                    diff += a != b
                    peak = max(peak, abs(value(p, a) - value(p, b)))
        need((tails, terms) == (3464, 1864), "word count")
        totals[LABELS[p]] = dict(
            tails_equal=tails,
            score_terms=terms,
            distinct_score_words=diff,
            max_score_gap=peak,
        )
    return totals


def verify(pin, streams):
    typed = {}
    reports = {}
    for be in ARMS:
        # All three streams have already been compared byte for byte.
        reports[be], typed[be] = check_raw(be, streams[be]["main"])
        expected = pin["payloads"][be]["summary"]["per_arm"]
        for field in ("records", "counts"):
            need(reports[be][field] == expected[field], "coverage")
        # The recorded maxima use the host libm from the physical run.
        # Leave room for last-bit variation in a portable logarithm or sqrt.
        for got, want in zip(
            reports[be]["max_abs_error"], expected["max_abs_error"], strict=True
        ):
            need(abs(got - want) <= 1e-14, "host error report")
    cross = compare(typed["cuda"], typed["rocm"])
    need(cross == pin["cross"], "cross-device report")
    return reports, cross


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument(
        "--repo", type=Path, help="verify against an existing local Git object store"
    )
    command.add_argument(
        "--fresh",
        nargs=2,
        metavar=("BACKEND", "FILE"),
        help="also check one independent native stdout capture against its recorded backend",
    )
    args = command.parse_args()
    pin, streams, _ = read()
    if args.repo:
        verify_git(args.repo, pin)
        print("Git trees, ancestry, build-input changes and client headers verified.")
    reports, cross = verify(pin, streams)
    for be in ARMS:
        print(be, " -> ".join(ARMS[be]), json.dumps(reports[be], sort_keys=True))
    print("Typed comparison", json.dumps(cross, sort_keys=True))
    if args.fresh:
        be, name = args.fresh
        path = Path(name)
        need(
            be in ARMS and path.is_file() and path.stat().st_size <= 1 << 20,
            "fresh file",
        )
        data = path.read_bytes()
        check_raw(be, data)
        need(data == streams[be]["main"], "fresh output drift")
        print("Fresh stdout matches the archived bytes for", be)
    print("Matched all six stored streams and both proof digests.")


if __name__ == "__main__":
    main()
