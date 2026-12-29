"""Validate the single-row readback receipts offline. No device or GAFIME import."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import lzma
from pathlib import Path
from statistics import median
import struct
import sys

HERE = Path(__file__).resolve().parent
PIN = "04eed7c87fb06f23e4a59a979bf354e902b64d8538dd5779906a35a0561c738e"
DEVICES = ("cuda", "rocm")
PROFILES = ("fp32", "mixed", "fp64")
SEQUENCES = "AB AA BA BA BB AB BA AA AB AB BB BA".split()
ORDERS = (0, 2, 1, 2, 0, 3, 3, 1, 2, 1, 3, 0)
SHAPES = ((1, 1), (4, 1), (1, 3))  # metric columns, winners
PUBLIC = ("tiny_ties", "all", "single", "mi_cov")
PHASES = (
    "compile",
    "first",
    "warm",
    "update",
    "changed",
    "restore",
    "restored",
    "close",
)


def fields(record, keys):
    return tuple(record[k] for k in keys.split())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(text):
    return sha256(text.encode("ascii")).hexdigest()


def load():
    def checked(name, expected):
        with (HERE / name).open("rb") as f:
            data = f.read(128 * 1024)
        check(sha256(data).hexdigest() == expected and len(data) < 128 * 1024, name)
        return data

    meta = json.loads(checked("identities.json", PIN))
    blob = checked("workers.json.xz", meta["workers_sha256"])
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=16 << 20)
    raw = decoder.decompress(blob, max_length=1 << 20)
    check(decoder.eof and not decoder.unused_data, "packet size or trailing data")
    data = json.loads(raw)
    check(
        {k: digest(v) for k, v in data["drivers"].items()} == meta["scripts"],
        "driver bytes",
    )
    return meta, data


def validate_guard(name, events):
    before, after = events[0], events[-1]
    times = [int(datetime.fromisoformat(e["ts"]).timestamp()) for e in events]
    check(
        [e["event"] for e in events]
        == ["start"] + ["sample"] * (len(events) - 2) + ["finish"]
        and times == sorted(times)
        and all(e["name"] == name for e in events),
        "guard order",
    )
    check(
        after["rc"] == int(name == "sgd1-0-cuda")
        and after["reason"] is None
        and after["mindisk"] > before["soft"]
        and after["minram"] >= 2
        and not before["compute"],
        "guard result",
    )
    return times[0] * 10**9, (times[-1] + 1) * 10**9


def launches(batch, keys):
    check(set(batch["raw"]) == set(keys), "worker set")
    start, end = validate_guard(batch["events"][0]["name"], batch["events"])
    for key, line in zip(keys, batch["log"], strict=True):
        raw = batch["raw"][key]
        label = key if key.endswith(".jsonl") else key[:-5].replace("-", " ")
        check(line.startswith(label + " "), "pair order")
        a, z, h, details = line[len(label) + 1 :].split(maxsplit=3)
        check(digest(raw) == h, "worker bytes")
        check(start <= int(a) < int(z) < end, "worker window")
        start = int(z)
        yield raw, int(a), int(z), details


def collision(rec, b, p):
    # Round each square to the result dtype. Reversing the two inputs
    # preserves R2 but changes which row maximizes the positive correlation.
    low, high, q = [float.fromhex(rec[k]) for k in ("low", "high", "q")]
    fmt = "f" if p == "fp32" else "d"
    check(
        q > 0
        and 0 < low < high
        and all(
            struct.unpack(fmt, struct.pack(fmt, x * x))[0] == q for x in (low, high)
        ),
        "rounded tie",
    )

    def pvalues(winner):
        return [(1 + (winner >= high)) / 2, 1.0]

    check(
        rec["naive_p"] == pvalues(low)
        and rec["oracle_p"] == pvalues(high)
        and rec["actual_cuda_native_p"] == (pvalues(high) if b == "cuda" else None),
        "null decisions",
    )


def direct(raw, meta, b, arm, order):
    it = map(json.loads, raw.splitlines())
    header = next(it)
    check(
        header
        == dict(
            backend=b,
            worker=meta["scripts"]["sgdirect29.py"],
            payload=meta["sources"][arm][b],
            order=order,
            affinity=[2, 3],
        ),
        "direct placement",
    )
    cases, proof = {}, []
    for p in PROFILES[:: -1 if order & 2 else 1]:
        ordinary = next(it)
        check(
            (ordinary["case"], ordinary["profile"], ordinary["ranks"])
            == ("ordinary", p, 33),
            "ordinary control",
        )
        proof.append(ordinary)
        if p != "mixed":
            q = next(it)
            check((q["case"], q["profile"]) == ("q-tie", p), "collision control")
            collision(q, b, p)
            proof.append(q)
        r = next(it)
        expected = ([0, 1, 2], [0]) if p == "mixed" else ([2], [])
        check(
            (r["case"], r["profile"], r["requested"]) == ("underflow", p, 3)
            and tuple([v[0] for v in r[key]] for key in ("selected", "only_tiny"))
            == expected,
            "finite filter",
        )
        proof.append(r)
        for cols, k in SHAPES[:: -1 if order & 1 else 1]:
            rec = next(it)
            check(
                fields(rec, "case profile block n m metric cols k returned")
                == ("rank", p, 43, 65, 32, 1, cols, k, k),
                "rank shape",
            )
            ns = rec.pop("ns")
            peak = rec.pop("peak")
            check(
                peak > 0
                and len(ns) == 11
                and all(type(n) is int and n > 0 for n in ns),
                "rank samples",
            )
            cases[p, cols, k] = median(ns) / 43 / 1e3, peak
            proof.append(rec)
    check(list(it) == [{"status": "PASS"}], "rank completion")
    return cases, proof


def direct_pairs(meta, batches, b):
    pairs = {}
    invariant = None
    for start in (0, 4, 8):
        batch = batches[f"sgd3-{start}-{b}"]
        steps = [
            (i, j, arm)
            for i in range(start, start + 4)
            for j, arm in enumerate(SEQUENCES[i])
        ]
        keys = [f"{i}-{j}-{arm}.jsonl" for i, j, arm in steps]
        for (i, j, arm), (raw, _, _, detail) in zip(
            steps, launches(batch, keys), strict=True
        ):
            cases, proof = direct(raw, meta, b, arm, ORDERS[i])
            check(
                [round(t, 2) for t, _ in cases.values()] == json.loads(detail),
                "rank log",
            )
            stable = sorted(map(json.dumps, proof))
            if invariant is None:
                invariant = stable
            check(stable == invariant, "rank results")
            if j == 0:
                first = cases
            else:
                for key, (value, peak) in cases.items():
                    base, prev = first[key]
                    check(peak == prev, "peak drift")
                    pair = (base, value) if SEQUENCES[i] != "BA" else (value, base)
                    pairs.setdefault(key, []).append(pair)
    return pairs


def negative(meta, batches):
    # The failing wrapper wrote both raw records before comparing. It
    # printed a timestamp/digest only for A. B is pinned at packing time.
    early = batches["sgd1-0-cuda"]
    check(early["log"][1] == "ValueError: pair", "forecast rejection")
    a = early["raw"]["0-0-A.jsonl"]
    b = early["raw"]["0-1-B.jsonl"]
    check(
        early["log"][0].split()[3] == digest(a)
        and digest(b) == meta["unpaired_worker"],
        "rejected worker",
    )
    first, proof = direct(a, meta, "cuda", "A", 0)
    second, match = direct(b, meta, "cuda", "pilot", 0)
    check(
        proof == match
        and [second[k][1] - first[k][1] for k in first]
        == [0, 0, -4, 0, 0, -8, 0, 0, -8],
        "first forecast",
    )
    for backend in DEVICES:
        tag = f"sgd2-0-{backend}"
        reverse = batches[tag]
        start, end = validate_guard(tag, reverse["events"])
        rec = reverse["raw"]
        pilot, base = rec["2-0-B.jsonl"], rec["2-1-A.jsonl"]
        before, after = reverse["log"]
        # In this diagnostic only, the wrapper shadowed the second
        # worker's start with its last rank. No start is imputed.
        label, a, z, h, _ = before.split(maxsplit=4)
        check(label == "2-0-B.jsonl" and h == digest(pilot), "pilot worker")
        last = str(json.loads(base.splitlines()[-2]))
        prefix = f"2-1-A.jsonl {last} "
        check(after.startswith(prefix), "diagnostic log shape")
        end_a, base_sha, _ = after.removeprefix(prefix).split(maxsplit=2)
        check(
            base_sha == digest(base) and start <= int(a) < int(z) < int(end_a) < end,
            "diagnostic receipt",
        )
        v, pr = direct(pilot, meta, backend, "pilot", 1)
        u, expected = direct(base, meta, backend, "A", 1)
        check(
            pr == expected
            and [v[k][1] - u[k][1] for k in v] == [0, 12, -12, 0, 24, -24, 0, 24, -24],
            "reverse forecast",
        )


def public_pairs(meta, batches, b, p, pids):
    pairs = {}
    proof = None
    for start in (0, 4):
        batch = batches[f"sgv3-complete-{b}-{p}-{start}"]
        steps = [
            (i, arm)
            for i in range(start, start + 4)
            for arm in (("off", "on") if i in (0, 3, 5, 6) else ("on", "off"))
        ]
        keys = [f"{i}-{arm}.json" for i, arm in steps]
        for (i, arm), (raw, a, z, details) in zip(
            steps, launches(batch, keys), strict=True
        ):
            record = json.loads(raw)
            check(
                record["pid"] not in pids
                and a <= record["start_ns"] < record["end_ns"] <= z
                and record["process_peak_kib"] > 0,
                "fresh public worker",
            )
            pids.add(record["pid"])
            src = meta["sources"]["A" if arm == "off" else "B"]
            c = record["common"]
            check(
                (record["pair"], record["arm"], record["artifact"])
                == (1 + i % 4, arm, meta["artifact"])
                and (c.pop("payload"), c.pop("payload_source"))
                == (src[b], src["commit"]),
                "public artifact",
            )
            check(
                fields(c, "backend precision runner cpus seed draws tested single_only")
                == (
                    b,
                    p,
                    meta["helpers"]["time_device_extrema.py"],
                    [2, 3],
                    41,
                    5,
                    8,
                    False,
                ),
                "public placement",
            )
            cases = record["cases"]
            check(tuple(cases) == PUBLIC, "public cases")
            identity = c, [d["proof"] for d in cases.values()]
            if proof is None:
                proof = identity
                check(
                    [
                        fields(d["proof"], "rows columns retained arity candidates")
                        for d in cases.values()
                    ]
                    == [
                        (48, 6, 4, 3, 16),
                        (384, 32, 12, 2, 98),
                        (384, 32, 12, 2, 98),
                        (2048, 48, 16, 2, 168),
                    ],
                    "public workloads",
                )
            check(identity == proof, "public report, draws or input")
            warm = []
            for name, case in cases.items():
                check(tuple(case["ns"]) == PHASES, "public phases")
                for phase, samples in case["ns"].items():
                    check(
                        len(samples) == (3 if phase == "warm" else 1)
                        and all(
                            type(w) is int and w > 0 and type(cpu) is int and cpu >= 0
                            for w, cpu in samples
                        ),
                        "public samples",
                    )
                    dur = median(w for w, _ in samples)
                    pairs.setdefault((name, phase), {}).setdefault(arm, []).append(
                        dur / 1e3
                    )
                    if phase == "warm":
                        warm.append(f"{name}={round(dur / 1e6, 3)}")
            check(" ".join(warm) == details, "public log")
    return {k: list(zip(v["off"], v["on"], strict=True)) for k, v in pairs.items()}


def traces(meta, batches, b):
    for tag, arm in ((f"qtr1-{b}-3", "A"), (f"sgtrace3-{b}", "B")):
        it = iter(batches[tag]["log"])
        src = meta["sources"][arm]
        check(
            json.loads(next(it))
            == dict(
                source=src["commit"],
                backend=b,
                worker=meta["scripts"]["q-witness/check.py"],
                payload=src[b],
                wheel=None,
                action="trace",
            ),
            "trace placement",
        )
        count = 0
        for cols, k in SHAPES:
            if arm == "A" or k == 3:
                count += 1
                check(next(it) == f"Q_GATHER {count}", "gather stub")
            check(
                json.loads(next(it))
                == dict(
                    case="trace",
                    profile="fp64",
                    selected=k,
                    winner=31,
                    metrics=[1] if cols == 1 else [4, 1, 1, 4],
                ),
                "trace result",
            )
        check(
            json.loads(next(it)) == {"status": "PASS"}
            and next(it).endswith("exited normally]")
            and list(it) == [f"Q_SUM {count}"],
            "trace completion",
        )
    for tag, arm in (("sg3-hw", "B"), ("sg4-abi", "legacy_test")):
        log = batches[f"{tag}-{b}"]["log"]
        src = meta["sources"][arm]
        payload = meta["sources"]["B"]
        check(
            log[0].split()[:2] == [src["commit"], src["tree"]]
            and log[-1] == f"OK {src['commit']} {b} {payload['commit']}"
            and f"{payload[b]}  libgafime_{b}_v1.so" in log,
            "Rust placement",
        )
        check(
            f"test tests::extremum::{b}_device_extrema_match_full_rank_when_available ... ok"
            in log
            and sum(
                s.startswith("test result: ok. 1 passed; 0 failed; 0 ignored;")
                for s in log
            )
            == 4
            and "physical_gpu_draw_maxima" in "".join(log)
            and all(
                f"checking {b} {p} split and complete draw extrema" in "".join(log)
                for p in ("Fp32", "Mixed", "Fp64")
            ),
            "Rust checks",
        )


def replay(meta, data):
    batches = data["batches"]
    check(
        len(batches) == 29
        and meta["artifact"]["source"] == meta["sources"]["A"]["commit"],
        "batch set",
    )
    for name, batch in batches.items():
        validate_guard(name, batch["events"])
    negative(meta, batches)
    native, public, pids = {}, {}, set()
    for b in DEVICES:
        traces(meta, batches, b)
        native[b] = direct_pairs(meta, batches, b)
        for p in PROFILES:
            public[b, p] = public_pairs(meta, batches, b, p, pids)
    return native, public


def row(label, pairs):
    a, b = zip(*pairs)
    delta = [(1 - y / x) * 100 for x, y in pairs]
    return f"| {label} | {median(a):.2f} | {median(b):.2f} | {median(delta):+.1f}% | {sum(x > 0 for x in delta)}/8 |"


def tables(native, public, all_phases=False):
    yield "| GPU | Profile | Columns | k | A µs | B µs | Paired saving | B wins | Repeat ratio |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for b, p in public:
        for cols, k in SHAPES:
            pairs, controls = [], []
            for s, pair in zip(SEQUENCES, native[b][p, cols, k], strict=True):
                (controls if s[0] == s[1] else pairs).append(pair)
            r = median(x / y for x, y in controls)
            yield row(f"{b} | {p} | {cols} | {k}", pairs) + f" {r:.3f} |"
    yield ""
    yield "| GPU | Profile | Case | Phase | A µs | B µs | Paired saving | B wins |"
    yield "|---|---|---|---|---:|---:|---:|---:|"
    for (b, p), cases in public.items():
        for (name, phase), pairs in cases.items():
            if all_phases or phase == "warm":
                yield row(f"{b} | {p} | {name} | {phase}", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-phases", action="store_true")
    mode.add_argument("--driver", help="print one archived driver as inert text")
    mode.add_argument(
        "--json", action="store_true", help="print the full decoded packet"
    )
    args = parser.parse_args()
    meta, data = load()
    native, public = replay(meta, data)
    if args.driver:
        if args.driver not in data["drivers"]:
            parser.error(f"choose from {', '.join(data['drivers'])}")
        sys.stdout.buffer.write(data["drivers"][args.driver].encode("ascii"))
    elif args.json:
        print(json.dumps(data))
    else:
        print(*tables(native, public, args.all_phases), sep="\n")


if __name__ == "__main__":
    main()
