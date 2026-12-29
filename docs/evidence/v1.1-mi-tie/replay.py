"""Offline MI evidence. No engine, wheel, archived code or system logarithm runs."""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
import lzma
from pathlib import Path
import struct


HERE = Path(__file__).resolve().parent
DRIVER = HERE.parents[2] / "tests/gpu/experiments/check_hidden_mi.py"
ARCHIVE = "0a3ed2e4170b77381aa5fb3c4ad6db1906b545685d1be1baebd9cec822cad783"
PROVENANCE = "11fdc2d43dd43dfd228057f0d049f2fbae00bde17cd6bdab5b396e6fc8ae368f"
LIBM = "9f9e1940647ef9b9fca3c1f683ca26757244faf8010232493d45b4cecbad3a08"
N, DRAWS, SEED = 2049, 20, 7
SHIFTS = (0, 4, 8, 9)
WEIGHTS = (65, 1, 1, 3, 58)
MAIN = ("core", "cuda", "rocm")
LOCAL = ("E", "J2", "J3")
DEVICES = {
    "cuda": "NVIDIA GeForce RTX 4060 Laptop GPU",
    "rocm": "AMD Radeon 890M Graphics",
}
FIXTURE = dict(
    n=N,
    seed=SEED,
    draws=DRAWS,
    bins=16,
    weights=list(WEIGHTS),
    extra=[0, 0],
    shifts=list(SHIFTS),
    metric="mutual_info",
    top=1,
    threshold=0.05,
)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def load(blob=None):
    if blob is None:
        blob = (HERE / "workers.json.xz").read_bytes()
    check(sha(blob) == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(blob))


def provenance(p):
    check(sha(canonical(p)) == PROVENANCE, "provenance digest")
    check(
        sha(DRIVER.read_bytes().replace(b"\r\n", b"\n")) == p["runner"], "runner bytes"
    )
    m = p["main"]
    # Preserve the original selection writer's key order.
    fields = (
        "source",
        "run",
        "artifact_id",
        "archive",
        "archive_sha256",
        "filename",
        "size",
        "sha256",
    )
    selection = [{k: item[k] for k in fields} for item in m["selected"]]
    listing = "".join(f"{r['sha256']}  {r['filename']}\n" for r in selection)
    check(
        sha(json.dumps(selection, indent=2).encode()) == m["selection_sha256"]
        and sha(listing.encode()) == m["selection_list_sha256"],
        "selection receipts",
    )
    for arm, item in zip(reversed(MAIN), selection, strict=True):
        binary = m["binaries"][arm]
        check(
            item["source"] == m["source"]
            and item["run"] == m["run"]
            and item["filename"] == binary["wheel"]
            and item["sha256"] == binary["wheel_sha256"],
            "selected wheel",
        )
    check(
        all(g["exit"] == 0 and g["start"] <= g["finish"] for g in p["guards"].values()),
        "guard",
    )


def step(state):
    mask = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & mask
    x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return state, x ^ (x >> 31)


@lru_cache(None)
def schedule(bank):
    check(bank in ("cuda", "rust"), "schedule bank")
    result = []
    for d in range(DRAWS):
        seed = SEED ^ (d * 0xD1B54A32D192ED03)
        if bank == "rust":
            _, state = step(seed ^ (0xA5A5A5A5 * 0x9E3779B97F4A7C15))
        else:
            state = seed ^ 0xA5A5A5A59E3779B9
        p = list(range(N))
        for i in range(N - 1, 0, -1):
            state, z = step(state)
            j = z % (i + 1)
            p[i], p[j] = p[j], p[i]
        result.append(tuple(p))
    return tuple(result)


def packed(values, kind):
    return struct.pack(f"<{len(values)}{kind}", *values)


def pair_data():
    # Expand directly by row and column index, in the worker's enumeration order.
    counts = WEIGHTS + (0,) * 11
    pairs = [
        (r, c)
        for r in range(16)
        for c in range(16)
        for _ in range(counts[(c - r) % 16] + int(r == c == 0))
    ]
    check(len(pairs) == N and 8 * 16**2 <= N < 8 * 24**2, "template")
    return tuple(zip(*pairs, strict=True))


A, Y = pair_data()


def table(x, y):
    joint = [0] * 256
    for a, b in zip(x, y, strict=True):
        joint[16 * a + b] += 1
    return tuple(joint)


def marginals(joint):
    x = [sum(joint[k : k + 16]) for k in range(0, 256, 16)]
    y = [sum(joint[k::16]) for k in range(16)]
    check(sorted(x) == sorted(y) == [128] * 15 + [129], "marginals")
    return x, y


def strength(joint):
    marginals(joint)
    numerator = 1
    for k in joint:
        if k:
            numerator *= k**k
    return numerator


@lru_cache(None)
def proof(bank, shift):
    permutations = schedule(bank)
    b = tuple((A[i] - shift) % 16 for i in permutations[0])
    targets = [Y] + [tuple(Y[i] for i in perm) for perm in permutations]
    pairs = [(table(A, target), table(b, target)) for target in targets]
    observed = pairs[0][0]
    cutoff = strength(observed)
    # exp(N*MI) > 2^225 and ln(2) > 1/2 prove strict positivity after correction.
    check(N**N * cutoff > ((128**1920 * 129**129) ** 2 << 225), "clamped observation")
    check(strength(pairs[0][1]) < cutoff, "hidden observation")
    r = 16 * shift
    check(pairs[1][1] == observed[r:] + observed[:r], "joint row rotation")
    hits = [
        (d, i, v == cutoff)
        for d, pair in enumerate(pairs[1:])
        for i, t in enumerate(pair)
        if (v := strength(t)) >= cutoff
    ]
    check(hits == [(0, 1, True)], "unique exact hidden tie")
    return tuple(v for pair in zip(A, b) for v in pair), pairs, hits


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def word(x, single):
    return int.from_bytes(struct.pack(">f" if single else ">d", x), "big")


@lru_cache(None)
def log_bounds(x):
    """Enclose ln(x) for 1 <= x <= 2 using a rational series and geometric tail."""
    check(1 <= x <= 2, "log range")
    z = (x - 1) / (x + 1)
    term, total = 2 * z, Fraction(0)
    for odd in range(1, 50, 2):
        total += term / odd
        term *= z * z
    return total, total + term / (51 * (1 - z * z))


@lru_cache(None)
def audit_log(arg, result, single):
    x, y = float.fromhex(arg), float.fromhex(result)
    check(
        0 < x <= 16
        and 0 < abs(y) < 4
        and x.hex() == arg
        and y.hex() == result
        and (not single or (f32(x) == x and f32(y) == y)),
        "log word",
    )
    m = Fraction(x) if x > 1 else 1 / Fraction(x)
    lo, hi = Fraction(0), Fraction(0)
    while m > 2:
        a, b = log_bounds(Fraction(2))
        lo, hi, m = lo + a, hi + b, m / 2
    a, b = log_bounds(m)
    lo, hi = lo + a, hi + b
    if x < 1:
        lo, hi = -hi, -lo
    ulp = Fraction(2) ** (int(result.split("p")[1]) - (23 if single else 52))
    check(
        Fraction(y) - ulp <= lo <= hi <= Fraction(y) + ulp, "logarithm outside one ULP"
    )
    return y


def scalar(joint, round_to_lane, log, fixed):
    x, y = marginals(joint)
    cast = round_to_lane
    acc = 0.0
    for i, k in enumerate(joint):
        if k:
            r, c = divmod(i, 16)
            p = cast(k / N)
            product = cast(cast(x[r] / N) * cast(y[c] / N))
            acc = cast(acc + cast(p * log(cast(p / product))))
    corrected = max(0.0, cast(acc - cast(225 / (2 * N))))
    return cast(corrected / log(16.0)) if fixed else corrected


@lru_cache(None)
def host(bank, shift, single, fixed, words):
    logs = {x: audit_log(x, y, single) for x, y in words}
    used = set()

    def lookup(x):
        used.add(x.hex())
        check(x.hex() in logs, "missing log word")
        return logs[x.hex()]

    cast = f32 if single else float
    pairs = proof(bank, shift)[1]
    rows = [[scalar(t, cast, lookup, fixed).hex() for t in pair] for pair in pairs]
    return rows, used


def delta(rows, single):
    return word(float.fromhex(rows[1][1]), single) - word(
        float.fromhex(rows[0][0]), single
    )


def check_case(case, profile, backend, fixed, shift, words):
    single = profile == "fp32"
    cast = f32 if single else float
    bank = "cuda" if backend == "cuda" else "rust"
    flattened, _, exact = proof(bank, shift)
    check(
        case["x_sha256"] == sha(packed(flattened, "d" if profile == "fp64" else "f")),
        "X identity",
    )
    rows = [case["ordinary"]] + case["replay"]
    check(
        len(rows) == 1 + DRAWS and all(len(pair) == 2 for pair in rows), "draw coverage"
    )
    check(case["restored"] == rows[0], "restoration")
    decoded = [[float.fromhex(x) for x in row] for row in rows]
    check(
        all(
            0 <= v <= 3 and cast(v).hex() == x
            for pair, raw in zip(decoded, rows)
            for v, x in zip(pair, raw)
        ),
        "typed MI words",
    )
    cutoff, hidden = decoded[0]
    check(cutoff > hidden, "reported winner")
    draws = [
        [d for d, pair in enumerate(decoded[1:]) if pair[i] >= cutoff] for i in (0, 1)
    ]
    hits = [d for d, pair in enumerate(decoded[1:]) if max(pair) >= cutoff]
    check(not draws[0] and hits in ([], [0]), "unexpected competing hit")
    check(set(case["public"]) == {"1", "20"}, "public prefixes")
    for prefix, report in case["public"].items():
        n = int(prefix)
        count = sum(d < n for d in hits)
        p = cast((count + 1) / (n + 1))
        expected = dict(
            hits=count, observed=rows[0], p=p.hex(), selected=0, signal=p <= cast(0.05)
        )
        check(canonical(report) == canonical(expected), "public maxT mismatch")

    reference, used = host(bank, shift, single, fixed, words)
    errors = [
        abs(v - float.fromhex(h))
        for pair, expected in zip(decoded, reference)
        for v, h in zip(pair, expected)
    ]
    check(
        (
            rows == reference
            if backend == "core"
            else max(errors) < (5e-5 if single else 1e-12)
        ),
        "host score control",
    )
    exact_hits = [d for d, _, _ in exact]
    missed = sorted(set(exact_hits) - set(hits))
    summary = dict(
        delta_ulp=delta(rows, single),
        extra_hits=[],
        hit_draws=draws,
        host_delta_ulp=delta(reference, single),
        host_words_equal=rows == reference,
        host_words_sha256=sha(canonical(reference)),
        mathematical_hits=exact_hits,
        maxT_draws=hits,
        max_host_error=max(errors).hex(),
        missed_count=len(missed),
        missed_hits=missed,
        public_replay_agree=True,
        score_control=True,
    )
    check(canonical(case["summary"]) == canonical(summary), "case summary")
    return summary["delta_ulp"], used


def check_identity(data, label, p):
    main = p["main"]
    backend = "core" if label in LOCAL else label
    source = p["local"][label] if label in LOCAL else main
    core = source["wheel"] if label in LOCAL else main["binaries"]["core"]
    payload = None if backend == "core" else main["binaries"][backend]
    check(
        data["schema"] == "mi-hidden-v1"
        and data["source_label"] == source["source"]
        and data["runner"] == p["runner"]
        and data["backend"] == backend
        and data["python"] == "3.15.3"
        and data["numpy"] == "2.5.5"
        and data["machine"] == "x86_64"
        and data["libm_sha256"] == LIBM
        and data["core"] == core
        and data["payload"] == payload,
        "worker identity",
    )
    bank = "cuda" if backend == "cuda" else "rust"
    fingerprint = sha(b"".join(packed(order, "H") for order in schedule(bank)))
    check(
        data["fixture"] == FIXTURE
        and data["schedule_hypothesis"] == bank
        and data["orders_sha256"] == fingerprint,
        "fixture or shuffle",
    )
    return backend


def verify(packet):
    p, workers = packet["provenance"], packet["workers"]
    provenance(p)
    check(set(workers) == set(MAIN + LOCAL), "worker matrix")
    log_words = {
        size: tuple(sorted(items.items()))
        for size, items in packet["host_log_words"].items()
    }
    check(
        set(log_words) == {"32", "64"}
        and all(len(v) == 54 for v in log_words.values()),
        "log coverage",
    )
    used = {"32": set(), "64": set()}
    results, devices = {}, {}
    for label in MAIN + LOCAL:
        worker = workers[label]
        data = worker["stdout"]
        check(sha(canonical(data) + b"\n") == worker["sha256"], "worker digest")
        backend = check_identity(data, label, p)
        expected = [
            (q, fixed)
            for q in ("fp32", "mixed", "fp64")
            for fixed in ((False, True) if backend == "core" else (True,))
        ]
        check(
            [(r["profile"], r["fixed"]) for r in data["profiles"]] == expected,
            "route coverage",
        )
        records = {}
        for route in data["profiles"]:
            profile, fixed = route["profile"], route["fixed"]
            estimator = (
                "fixed_equal_width_adaptive_template" if fixed else "adaptive_quantile"
            )
            check(
                route["estimator"] == estimator
                and set(route["cases"]) == set(map(str, SHIFTS))
                and route["y_sha256"]
                == sha(packed(Y, "d" if profile == "fp64" else "f")),
                "estimator, shifts or Y",
            )
            device, perm = route["device"], route["permutation"]
            if backend == "core":
                check(
                    device is None
                    and perm == dict(placement="gafime_cpu", mode="family_wise_maxT"),
                    "Core capability",
                )
            else:
                static = (
                    "native_fixed_plan_abi_or_ranked_replay"
                    if backend == "cuda"
                    else "ranked_replay"
                )
                check(
                    device["name"] == DEVICES[backend]
                    and device["device_id"] == 0
                    and devices.setdefault(backend, device) == device
                    and perm
                    == dict(
                        placement=backend,
                        static_family=static,
                        adaptive_or_generated_family="ranked_replay",
                    ),
                    "GPU capability",
                )
            size = "32" if profile == "fp32" else "64"
            deltas = []
            for shift in SHIFTS:
                case = route["cases"][str(shift)]
                gap, terms = check_case(
                    case, profile, backend, fixed, shift, log_words[size]
                )
                used[size].update(terms)
                deltas.append(gap)
            check(deltas[0] == 0, "identical-table control")
            records[profile + ("-fixed" if fixed else "-adaptive")] = deltas
        if label in LOCAL:
            check(
                data["profiles"] == workers["core"]["stdout"]["profiles"],
                "Core variation",
            )
        guard = p["guards"]["local" if label in LOCAL else label]
        check(guard["worker_hashes"][label] == worker["sha256"], "guard binding")
        results[label] = records
    check(
        all(used[w] == set(packet["host_log_words"][w]) for w in used),
        "unused log entries",
    )
    cases = len(SHIFTS) * sum(map(len, results.values()))
    misses = {
        label: sum(n < 0 for row in records.values() for n in row)
        for label, records in results.items()
    }
    return dict(
        cases=cases,
        public_reports=2 * cases,
        explicit_draw_reports=DRAWS * cases,
        compiled_observations=cases,
        restorations=cases,
        missed_ties=misses,
        delta_ulp=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", action="store_true", help="emit complete verified worker records"
    )
    args = parser.parse_args()
    data = load()
    summary = verify(data)
    print(
        json.dumps(
            data["workers"] if args.workers else summary,
            sort_keys=True,
            allow_nan=False,
        )
    )
