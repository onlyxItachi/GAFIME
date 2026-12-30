"""Offline L34 ordinary clocks. No worker, hardware query or counter experiment."""

import argparse
import ast
from contextlib import redirect_stdout
import csv
from datetime import datetime
import gzip
from hashlib import sha256
import io
import itertools
import json
import lzma
import math
from pathlib import Path
import re
import runpy
import tempfile

HERE = Path(__file__).resolve().parent
COMMIT = "d1d002acba3160bf5b366dfc3b8ef3b157fd7a23"
TREE = "6ff70778afe2acda3fd3b0d79ce43afc4ef52fc6"
PROCEDURE = "b29226e03e95084fb6eb695ffe4aee598157b1aa8f18d64910c978436dedf79e"
METAS = "5fc980a6ca8e3321bd6b93abe290997149f3e9e260c9c11e2cd7857a77bc863c"
BATCHES = "ad2a53f62b299d0cc78ec783c12325723c47996fbb6684c5feae899976b91c62"
LOG = "9972e0d2751c331c3bc7af48fb22e3581830bd825e7c1a51d6ccb0f932f75256"
TOOLS = {
    "guard.py": "879188503a374490c1c6cc4c0afa38daabf221c376e699df51b955b59efe57af",
    "l34guardian.py": "fe28c07b2dc887ab1a12999d82daa773b31afa1d745d7d8ee5ab710ea02b0820",
    "l34guardianB.py": "cf0b5c7b42b279ad62acef26a909bb30555aae09f40e41d908f94adaed54d451",
    "l34build.sh": "e62cd18d6aa5b8900931ccd959c655d17af78c2e22db0d6cf383787768657d36",
    "l34words.sh": "a01a1a35bea6e34751bf985532d6e5e2b806f01860b575aa8ed2dbd3356129ba",
    "l34proof.sh": "13de11fd566230a6b2021d66e5980a994c884cd1c55b62b884d9e750801c117d",
}
PINS = {
    "protocol.md": "4f3dff1edfede4665d563567c07f31fa61743cba107aac13b8daaa18d327e619",
    "amendment.md": "e24950c9d1dd08857d512c5a8a57b479dc09e0ac5fba41d49b371b0b1075c59c",
    "read.py": "120a589b4626d69d467b607fb4cb77df2def0b397a56f314103cf8e2401ca8d8",
    "words.py": "bce45241ce6137b2d019b6f3d5542b68501ec098cf6367a71eaeb8dfcb52bccc",
    "words.json": "6bd7c99eab8c0a596c8d396e9a85f79addc03f495e008e99ddb51044e3520642",
    "host.json": "328456152106833fd7ca004b3df96d128240aaff2e1fac84c38245d22246a48b",
    "build.sha": "ce520f8ef2b6859083b47a864afbe7edeb8c8c3c36239e170fa742ae9a005238",
    "tables.sha": "80f085233886466122ada2e3e40ebb099742e7e5745f7cf37221432c5a992541",
}
FILES = set(PINS) | set(
    ".gitattributes replay.py negative.py identity inputs.sha receipts.json.xz attempts.jsonl.xz admitted.jsonl.xz excluded.bin.xz gcc.isa.xz clang.isa.xz".split()
)
LEASES = "l34a0t0 l34b0t0 l34b1t7 l34b8t15 l34c12t15 l34c16t23 l34d17t23 l34e17t23 l34e24t31 l34e32t39 l34f34t39 l34g36t39 l34h39t39 l34h40t47 l34h48t55 l34j55t55 l34j56t63".split()
EXCLUDED = {
    "l34a0t0": 0,
    "l34b8t15": 12,
    "l34c16t23": 17,
    "l34d17t23": 17,
    "l34e32t39": 34,
    "l34f34t39": 36,
    "l34g36t39": 39,
    "l34h48t55": 55,
}
TABLES = {
    "workers.csv": 65,
    "absolute.csv": 1281,
    "pairs.csv": 1121,
    "shifts.csv": 337,
    "clocks.csv.gz": 40961,
}
PASS = "PASS L34 order, stream, index, terminal state, emitted words and guards"
HEX = r"[0-9a-f]{64}"
STRATA = tuple(itertools.product([2, 6], ["gcc", "clang"], [512, 2048]))


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(b):
    return sha256(b).hexdigest()


def read(p, limit=1 << 20):
    need(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= limit, str(p))
    return p.read_bytes()


def manifest(blob):
    entries = {}
    for line in blob.decode("ascii").splitlines():
        h, leaf = line.split("  ")
        need(
            re.fullmatch(HEX, h)
            and re.fullmatch(r"[\w./-]+", leaf)
            and not leaf.startswith("/")
            and ".." not in leaf.split("/")
            and leaf not in entries,
            "manifest",
        )
        entries[leaf] = h
    need(blob == "".join(f"{h}  {leaf}\n" for leaf, h in entries.items()).encode(), "manifest layout")
    return entries


def checksum(files):
    need(set(files) == FILES, "payload names")
    return "".join(f"{digest(files[x])}  {x}\n" for x in sorted(files)).encode()


def unpack(b):
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    raw = dec.decompress(b, max_length=1 << 20)
    need(dec.eof and not dec.unused_data, "archive bound or trailing payload")
    return raw


def json_line(b):
    v = json.loads(b)
    need(json.dumps(v, allow_nan=False).encode() == b, "noncanonical record")
    return v


def utc(text, digits="seconds"):
    stamp = datetime.fromisoformat(text)
    need(text.endswith("+00:00") and stamp.isoformat(timespec=digits) == text, "UTC stamp")
    return stamp.timestamp()


def guard(label, log, peak, mem, budget, status=0):
    lines = log.splitlines()
    a, b = [ast.literal_eval(lines[i]) for i in (0, -1)]
    need(
        a["name"] == b["name"] == label
        and a["event"] == "start"
        and b["event"] == "finish"
        and a["mem"] == mem
        and a["peak"] == peak
        and b["rc"] == status
        and b["reason"] is None,
        "outer exit",
    )
    start, end = utc(a["ts"]), utc(b["ts"])
    need(
        start <= end and 0 < b["elapsed"] <= budget and abs(end - start - b["elapsed"]) < 1.01, "guard window"
    )
    need(
        a["soft"] == b["soft"] == 140.518
        and a["free"] - peak > a["soft"]
        and a["ram"] - mem >= 3
        and float(a["psi"].removeprefix("avg10=")) < 2
        and b["mindisk"] > a["soft"]
        and b["minram"] >= 2
        and a["compute"] == b["compute"] == [],
        "guard admission",
    )
    return start, end, lines[1:-1]


def key(index):
    launch, pos = divmod(index, 8)
    return (*STRATA[((0, 1, 7, 2, 6, 3, 5, 4)[pos] + launch) % 8], launch)


def leaf(index):
    return "-".join(map(str, key(index))) + ".jsonl"


def policy(cpu):
    smt = f"{cpu},{cpu + 12}"
    levels = [
        (1, "Data", 48, 12, 64, smt),
        (1, "Instruction", 32, 8, 64, smt),
        (2, "Unified", 1024, 16, 1024, smt),
        (3, "Unified", 16384, 16, 16384, "0-3,12-15")
        if cpu == 2
        else (3, "Unified", 8192, 16, 8192, "4-11,16-23"),
    ]
    cache = [
        dict(
            level=str(lvl),
            type=t,
            size=f"{kb}K",
            ways_of_associativity=str(ways),
            number_of_sets=str(sets),
            shared_cpu_list=cpus,
            coherency_line_size="64",
        )
        for lvl, t, kb, ways, sets, cpus in levels
    ]
    return dict(
        SMT=smt,
        cache=cache,
        energy_performance_preference="performance",
        scaling_governor="performance",
        scaling_driver="amd-pstate-epp",
        scaling_max_freq={2: "5157000", 6: "3289474"}[cpu],
    )


def assess(r, label, wanted, binaries):
    cpu, compiler, k, j = key(wanted)
    old = label == LEASES[0]
    command = ["taskset", "-c", str(cpu), "./" + compiler]
    monitor = "l34guardian.py" if old else "l34guardianB.py"
    need(
        r["index"] == wanted
        and r["name"] == leaf(wanted)
        and r["command"] == command + ["bench", str(j), str(k)]
        and ("pregate" not in r if old else r["pregate"] == command + ["check"]),
        "scheduled command",
    )
    need(
        r["source"] == COMMIT
        and r["tree"] == TREE
        and r["protocol"] == PINS["protocol.md"]
        and r["monitor"] == TOOLS[monitor]
        and r["reader"] == PINS["read.py"]
        and r["executable"] == binaries[compiler]
        and re.fullmatch(HEX, r["sha256"]),
        "provenance",
    )
    p, q = r["pressure"], r["quiet"]
    need(
        p["free"] > 140.518 + 0.78
        and p["ram"] >= 7
        and 0 <= float(p["psi"].removeprefix("avg10=")) <= 0.2
        and all(0 <= q[v] <= 0.15 for v in ("core", "smt"))
        and 0 <= q["peers"] <= 1,
        "quiet and pressure",
    )
    base, a, b = (r[v] for v in ("baseline", "before", "after"))
    peers = {0, 1, 2, 3, 12, 13, 14, 15}
    domain = peers if cpu == 2 else set(range(24)) - peers
    for snap in base, a, b:
        need(snap["cpu"] == cpu and snap["policy"] == policy(cpu) and r["clock_ticks"] == 100, "CPU policy")
        need(
            snap["clock"].isdigit()
            and int(snap["clock"]) > 0
            and set(snap["mC"]) == {"hwmon8"}
            and 0 < snap["mC"]["hwmon8"] < 150000,
            "clock/temperature snapshot",
        )
        need(
            set(snap["ticks"]) == set(map(str, domain))
            and all(type(t) is int and type(u) is int and t >= u >= 0 for t, u in snap["ticks"].values()),
            "domain",
        )
        need(
            set(snap["vm"]) == {"pswpin", "pswpout"}
            and all(type(x) is int and x >= 0 for x in snap["vm"].values()),
            "VM counters",
        )
    t0, t1, t2 = (utc(s["at"], "milliseconds") for s in (base, a, b))
    need(t0 <= t1 < t2 and r["wall"] > 0 and abs(t2 - t1 - r["wall"]) < 0.05, "worker envelope")

    def busy(ids):
        delta = [sum(b["ticks"][str(i)][j] - a["ticks"][str(i)][j] for i in ids) for j in (0, 1)]
        total, active = delta
        need(total > 0 and 0 <= active <= total, "tick delta")
        return active / total

    occ = dict(core=busy([cpu]), smt=busy([cpu + 12]), peers=busy(domain - {cpu, cpu + 12}))
    use = r["rusage"]
    share = (use["ru_utime"] + use["ru_stime"]) / r["wall"]
    need(
        all(math.isfinite(x) and x >= 0 for x in use.values())
        and use["ru_maxrss"] > 0
        and use["ru_minflt"] > 0
        and r["occupancy"] == occ
        and share == r["cpu_fraction"],
        "process accounting",
    )
    vm = a["vm"], b["vm"]
    need(
        base["vm"]["pswpin"] <= a["vm"]["pswpin"] <= b["vm"]["pswpin"]
        and base["vm"]["pswpout"] == a["vm"]["pswpout"] == b["vm"]["pswpout"]
        and r["rc"] == 0
        and share >= 0.92,
        "stable worker",
    )
    rejected = "major" if use["ru_majflt"] else "smt" if occ["smt"] > 0.15 else ""
    expected = ("major" if old else "smt") if EXCLUDED.get(label) == wanted else ""
    need(
        r["admit"] is (not rejected)
        and rejected == expected
        and use["ru_majflt"] == int(old)
        and (occ["smt"] > 0.15) == (expected == "smt"),
        "exclusion cause",
    )
    log = " ".join(
        map(
            str,
            (
                "WORKER",
                wanted,
                r["name"],
                "exterior",
                not rejected,
                round(r["wall"], 3),
                round(share, 3),
                round(occ["smt"], 3),
                *vm,
                use["ru_majflt"],
            ),
        )
    )
    return log, t0, t2, rejected


def timeline(metas, leases, bins):
    need(list(leases) == LEASES and len(metas) == 72, "attempt inventory")
    pos = admitted = 0
    end = previous = 0
    vm = {"pswpin": 0, "pswpout": 0}
    ledger = []
    for label, (plan, log) in leases.items():
        first, last = map(int, re.fullmatch("l34[a-z]([0-9]+)t([0-9]+)", label).groups())
        tool = "l34guardian.py" if label == LEASES[0] else "l34guardianB.py"
        need(
            plan == f"{label} cpu .001 3.9 110 python3 -IB ops/{tool} {first} {last} {label}\n"
            and first == admitted
            and first <= last < min(64, first + 8),
            "lease plan",
        )
        failure = label in EXCLUDED
        start, stop, lines = guard(label, log, 0.001, 3.9, 110, 76 if failure else 0)
        need(start >= end, "lease overlap")
        end = stop
        expected = []
        for i in range(first, EXCLUDED.get(label, last) + 1):
            r = metas[pos]
            pos += 1
            line, base, finish, reason = assess(r, label, i, bins)
            need(start <= base < finish < stop + 1 and base - previous >= 0.35, "worker timeline")
            need(all(vm[k] <= r["baseline"]["vm"][k] for k in vm), "counter regression")
            previous, vm = finish, r["after"]["vm"]
            expected.append(line)
            ledger.append((label, r, reason))
            admitted += int(not reason)
        if not failure:
            expected.append(f"COMPLETE {label} {first} {last}")
        need(lines == expected, "mismatched lease or retry boundary")
    need(admitted == 64 and pos == len(metas) and len({m["sha256"] for m in metas}) == pos, "unique traces")
    return ledger


def sources(files, e, source):
    for name, h in PINS.items():
        need(digest(files[name]) == h, name)
    bins = manifest(files["build.sha"])
    need(files["identity"] == f"{COMMIT}\n{TREE}\n".encode(), "source identity")
    for name in ("identity", "inputs.sha"):
        need(digest(files[name]) == bins[name], name)
    for cc in ("clang", "gcc", "asan"):
        need(digest((PASS + "\n").encode()) == bins[cc + ".check"], "gate receipt")
        if cc != "asan":
            asm = unpack(files[cc + ".isa.xz"])
            need(
                digest(asm) == bins[cc + ".isa"]
                and all(f"segment<{w}u, false>".encode() in asm for w in (1, 2, 4)),
                "linked segments",
            )
    inputs = manifest(files["inputs.sha"])
    if source:
        need(len(inputs) == 6, "dependency count")
        for name, h in inputs.items():
            need(
                name.startswith("input/tests/gpu/experiments/")
                and digest(read(source / name.removeprefix("input/"))) == h,
                "dependency " + name,
            )
        need(
            digest(read(source / "tests/gpu/experiments/host_mi_shuffle_lanes.md")) == PROCEDURE, "procedure"
        )
    need(e["controls"] == TOOLS and e["source_procedure"] == PROCEDURE, "control identity")
    build = e["build"]
    need(
        build["original_sha256"] == LOG
        and build["plan"] == f"lane34a cpu .002 2.0 94 bash ops/l34build.sh lane34a {COMMIT}\n",
        "build pin",
    )
    flags = "-std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -isystem CUDA-13.5/include -I input/tests/gpu/experiments -I input/src/cuda -I input/src/common".split()
    for c in ("gcc", "clang", "asan"):
        t = build["toolchain"][c]
        version = (
            "g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0"
            if c == "gcc"
            else "Ubuntu clang version 22.1.6 (++20260516103140+fc4aad7b5db3-1~exp1~20260516103204.74)"
        )
        driver = (
            "e6718f7e0c7d057c3ff77b550c603da9bc4030e3ede3c053705acce1293dbe4d"
            if c == "gcc"
            else "271764e9b47729e011b19740b79022842f1158dcfea1ff29336968738c909551"
        )
        extra = (
            "-O1 -g0 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
            if c == "asan"
            else "-O3 -DNDEBUG"
        )
        need(
            t["version"] == version
            and t["sha256"] == driver
            and t["check"] == PASS
            and t["driver"] == ("g++" if c == "gcc" else "clang++-22")
            and t["arguments"]
            == flags + extra.split() + ["input/tests/gpu/experiments/host_mi_shuffle_lanes.cpp"],
            "compiler identity",
        )
    return bins


def context(files, source=None):
    e = json_line(unpack(files["receipts.json.xz"]))
    bins = sources(files, e, source)
    meta_bytes = unpack(files["attempts.jsonl.xz"])
    need(digest(meta_bytes) == METAS, "metadata stream")
    leases = e["leases"]
    need(digest("".join(x + y for x, y in leases.values()).encode()) == BATCHES, "lease logs")
    ledger = timeline([json_line(s) for s in meta_bytes.splitlines()], leases, bins)
    host = json.loads(files["host.json"])
    h = host["same_workstation_receipts"]
    need(
        host["processors"] == 24
        and all(
            v["CPU"] == host["cpu"]["model name"]
            and v["kernel"] == host["kernel"]
            and re.fullmatch(HEX, v["sha256"])
            for v in h.values()
        ),
        "post-run host context",
    )
    build = e["build"]
    first, built, _ = guard("lane34a", build["start"] + "\n" + build["finish"], 0.002, 2, 94)
    w0, w1, words = guard("l34words", e["words"], 0.001, 1.5, 60)
    p0, p1, proof = guard("l34proof", e["proof"], 0.002, 2, 58)
    need(
        digest(e["words"].encode()) == "f14c86e0101a16f344014a7815243833496ca8ec206eff6aecf4132df1076a20"
        and words == [PINS[x] + "  " + x for x in ("words.py", "words.json")] + ["554 words.json"],
        "word gate",
    )
    need(
        digest(e["proof"].replace("read.py: OK", "../lane34-tools/read.py: OK").encode())
        == "d68d596668f253531ae9aa93aec23eb215d71819299c4c60baa0fe734b826826"
        and proof[:2] == ["build.sha: OK", "read.py: OK"]
        and proof[-7] == PINS["tables.sha"] + "  SHA256SUMS",
        "table receipt",
    )
    start = utc(ledger[0][1]["baseline"]["at"], "milliseconds")
    finish = utc(ledger[-1][1]["after"]["at"], "milliseconds")

    def other(key):
        return utc(h[key]["timestamp"], "microseconds")

    need(
        host["boot"]
        < other("cuda-gate")
        < first
        <= built
        <= w0
        <= w1
        < start
        < other("cuda-ab0")
        < finish
        < p0
        <= p1
        < other("rocm-ab0")
        < utc(host["recorded"], "microseconds"),
        "context chronology",
    )
    return e, bins, ledger, proof


class Trace:
    def __init__(self, name, data):
        self.name, self.data = name, data

    def is_file(self):
        return True

    def is_symlink(self):
        return False

    def open(self, mode):
        need(mode == "rb", "read-only clock stream")
        return io.BytesIO(self.data)


def streams(files, e, ledger, reader, words):
    bodies = [io.BytesIO(unpack(files[name])) for name in ("excluded.bin.xz", "admitted.jsonl.xz")]
    corpus = {}
    for (_, r, why), length in zip(ledger, e["lengths"], strict=True):
        need(type(length) is int and 0 < length <= 65536, "trace size")
        data = bodies[not why].read(length)
        need(len(data) == length and digest(data) == r["sha256"], "trace digest")
        if why:
            continue  # excluded samples stay opaque
        identity = key(r["index"])
        h, panels = reader["worker"](Trace(r["name"], data), identity, words)
        need(identity not in corpus and h == r["sha256"], "duplicate cell")
        sums = [sum(x[k] for group in panels.values() for x in group) for k in (1, 2)]
        need(
            sums[0] < r["wall"] * 1e9 and sums[1] < (r["rusage"]["ru_utime"] + r["rusage"]["ru_stime"]) * 1e9,
            "disjoint samples exceed process envelope",
        )
        corpus[identity] = h, panels
    need(
        all(not f.read(1) for f in bodies) and set(corpus) == set(reader["ROSTER"].values()), "payload count"
    )
    return corpus


CONTEXT_FIELDS = """lease index worker admit cause baseline_utc before_utc after_utc cpu sibling
governor driver max_policy_khz baseline_khz before_khz after_khz before_mC after_mC
quiet_cpu quiet_smt quiet_peers process_cpu_fraction cpu_busy smt_busy peers_busy
pswpin_delta pswpout_delta minor major voluntary involuntary rss_kib""".split()


def export(out, ledger):
    with (out / "context.csv").open("x", encoding="ascii", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CONTEXT_FIELDS)
        for label, r, why in ledger:
            base, a, b = (r[v] for v in ("baseline", "before", "after"))
            p, u, q, o = a["policy"], r["rusage"], r["quiet"], r["occupancy"]
            w.writerow(
                [
                    label,
                    r["index"],
                    r["name"],
                    int(r["admit"]),
                    why,
                    base["at"],
                    a["at"],
                    b["at"],
                    a["cpu"],
                    a["cpu"] + 12,
                    p["scaling_governor"],
                    p["scaling_driver"],
                    p["scaling_max_freq"],
                    base["clock"],
                    a["clock"],
                    b["clock"],
                    a["mC"]["hwmon8"],
                    b["mC"]["hwmon8"],
                    q["core"],
                    q["smt"],
                    q["peers"],
                    r["cpu_fraction"],
                    o["core"],
                    o["smt"],
                    o["peers"],
                    b["vm"]["pswpin"] - a["vm"]["pswpin"],
                    b["vm"]["pswpout"] - a["vm"]["pswpout"],
                    u["ru_minflt"],
                    u["ru_majflt"],
                    u["ru_nvcsw"],
                    u["ru_nivcsw"],
                    u["ru_maxrss"],
                ]
            )


def tables(reader, corpus, out, pins, plain_sha, proof):
    gaps = [
        (wall - thread, key, n, i, reader["ARMS"][arm])
        for key, (_, panels) in corpus.items()
        for n, samples in panels.items()
        for i, (arm, wall, thread) in enumerate(samples)
    ]
    need(len(gaps) == 40960, "raw sample count")
    with redirect_stdout(io.StringIO()) as log:
        print("word oracle SHA256", PINS["words.json"])
        print("wall minus thread ns, worker, rows, sample, arm", min(gaps), max(gaps))
        reader["tables"](out, corpus)
        print("L34 full 64 workers 40960 samples PASS")
    need(log.getvalue().splitlines() == proof[2:-7], "original table log")
    need(set(pins) == set(TABLES) == {p.name for p in out.iterdir()}, "table inventory")
    for name, count in TABLES.items():
        data = read(out / name)
        if name.endswith(".gz"):
            plain = gzip.decompress(data)
            need(digest(plain) == plain_sha, "clock CSV changed")
            if digest(data) != pins[name]:
                print("Deflate stream differs; exact uncompressed clock CSV passed.")
            rows = csv.reader(io.StringIO(plain.decode("ascii")))
            next(rows)
            for stratum in STRATA:
                for n in reader["ROWS"]:
                    for j in range(8):
                        for i, (arm, wall, cpu) in enumerate(corpus[(*stratum, j)][1][n]):
                            fields = (
                                *stratum,
                                j,
                                n,
                                i // 8,
                                i % 8,
                                reader["ARMS"][arm],
                                wall,
                                cpu,
                                wall - cpu,
                            )
                            need(next(rows) == list(map(str, fields)), "raw clock or signed gap")
            need(next(rows, None) is None, "extra clock")
        else:
            need(digest(data) == pins[name], name)
            plain = data
        need(plain.count(b"\n") == count, "table row count")
    print("Signed wall minus thread extrema (ns)", min(gaps)[0], max(gaps)[0])


def verify(directory, expected, source=None, out=None, scratch=None):
    need({f.name for f in directory.iterdir()} == FILES | {"SHA256SUMS"}, "unexpected or missing file")
    files = {name: read(directory / name) for name in FILES}
    signed = read(directory / "SHA256SUMS")
    need(digest(signed) == expected and signed == checksum(files), "supply trusted SHA256SUMS digest")
    e, bins, ledger, proof = context(files, source)
    reader = runpy.run_path(str(directory / "read.py"))
    oracle, checksum_words = reader["oracle"]()
    with redirect_stdout(io.StringIO()) as echo:
        runpy.run_path(str(directory / "words.py"), run_name="__main__")
    need(
        checksum_words == PINS["words.json"] and echo.getvalue().encode() == files["words.json"],
        "word oracle",
    )
    corpus = streams(files, e, ledger, reader, oracle)
    tests = runpy.run_path(str(directory / "negative.py"))
    tests["test"](ledger, e["leases"], bins, reader, oracle, globals())
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        dest = out or Path(tmp) / "derived"
        tables(reader, corpus, dest, manifest(files["tables.sha"]), e["clock_csv_sha256"], proof)
        export(dest, ledger)
    swap = [
        (r["index"], r["after"]["vm"]["pswpin"] - r["before"]["vm"]["pswpin"])
        for _, r, why in ledger
        if not why and r["before"]["vm"]["pswpin"] != r["after"]["vm"]["pswpin"]
    ]
    print("Included workers with global swap-ins", swap)
    print("PASS 17 leases, 72 attempts, 64 admitted, 8 opaque exclusions, 40960 paired wall/thread samples")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sha256", help="independent SHA256SUMS digest")
    ap.add_argument("--source", type=Path, help="optional exact source root")
    ap.add_argument("--out", type=Path, help="optional fresh table directory")
    args = ap.parse_args()
    verify(HERE, args.sha256, args.source, args.out)


if __name__ == "__main__":
    main()
