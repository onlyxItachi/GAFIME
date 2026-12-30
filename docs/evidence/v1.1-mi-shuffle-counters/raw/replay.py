"""Offline PM34 host counters. No worker, hardware query or counter experiment."""

import argparse
import ast
from contextlib import redirect_stdout
import csv
from datetime import datetime
import sys
from hashlib import sha256
import io
import json
import lzma
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
COMMIT = "84df92806cc81010165c57ceee1a79dccafaf747"
TREE = "f22b4e01ada07595bf0d36bd0f90944bd407fd47"
PROCEDURE = {
    "host_mi_shuffle_lanes.md": "b29226e03e95084fb6eb695ffe4aee598157b1aa8f18d64910c978436dedf79e",
    "host_mi_shuffle_perf.md": "a1d8d0d219d15ae26c7a140241e1b881c209083fe362550bf625b03bbf0490d8",
}
METAS = "acf1423453b0ade0f9fffdfbb24698c821ffc8aaa584198e36623f16b4983a10"
BATCHES = "050bef1d219dddcdd030e4c7757f6189085ffcfec727e134e03589cad38bc56f"
LOG = "1998eee605ae16336488aa7ed226db86978502d410d8905ee0f01bf5c16eb823"
PILOT = "decd6fcdca9c388eeb3e489124a03be3b2c880a26c4933aec2e411ad4af75a63"
CHECK = "8b863d2207b7f0bedec961dcf4048e5f720329c633864d7bf01ae0a932f1452e"
PROOF = "5b37a3e8c3eab1883e77e748e308bf67f74d93e7c0fcc2890fa013acb2662563"
ROSTER = "9ecea6dcae7a0b4ea0603667c08f9afde6bc90d9b710bac99bf8b8c92250fe36"
TOOLS = {
    "guard.py": "879188503a374490c1c6cc4c0afa38daabf221c376e699df51b955b59efe57af",
    "pm34m.py": "f22d5bd0a16d6eebe6b35f53cb9d97e82b1cf574d359c2292c2b93212399a3f5",
    "pm34build.sh": "a647c6c198ad2cf0c7c49f6e79c2055745bd6609edeba8c0a094598455d82c80",
    "pm34pilot.sh": "cb5cd3e9f0e3389eb80a5f6085a98adf192f6bf8887e2bd52c3f82fbaa2ae767",
    "pm34check.sh": "31e666433906b0170b813f40d80712e19b203e481b38a562d51d2573aed2f74b",
    "pm34read.sh": "4a40d8001e48e9e51c8468e1d58f91d2f46b7cabd66354ded95e2b6b06315495",
}
PINS = {
    "base.md": "4f3dff1edfede4665d563567c07f31fa61743cba107aac13b8daaa18d327e619",
    "amendment.md": "e24950c9d1dd08857d512c5a8a57b479dc09e0ac5fba41d49b371b0b1075c59c",
    "protocol.md": "496d8412e38e0205634fef7a7288b8e4197940c0dcd46f46fec603077379aa46",
    "words.py": "bce45241ce6137b2d019b6f3d5542b68501ec098cf6367a71eaeb8dfcb52bccc",
    "host.json": "328456152106833fd7ca004b3df96d128240aaff2e1fac84c38245d22246a48b",
    "reader.md": "abb5ffdff0e33c2be75aff4ae91aba6ea69d02cb8231e0eaf11af54c52d48fce",
    "words.json": "6bd7c99eab8c0a596c8d396e9a85f79addc03f495e008e99ddb51044e3520642",
    "read.py": "77a8e4e9d58963ef014ed0fa8d6a641746e9c3a002de931df12bf61c7b90b0f6",
    "selftest.py": "48a8b61969e07c24c60501a745e6f246a23d9e610fa3462848c5c786b2c7a342",
    "build.sha": "3f5a3dc4933c32f1b20d13f162f07478cbf417e113c8760506637de55132cd92",
    "smoke.sha256": "d826a19f799297589df477be56726c479f76fa399faaa21f75b1b333f18b1554",
}
ADMITTED = [f"admitted-{j}.jsonl.xz" for j in range(8)]
FILES = (
    set(PINS)
    | set(ADMITTED)
    | set(
        ".gitattributes replay.py negative.py identity inputs.sha tables.sha receipts.json.xz attempts.jsonl.xz excluded.bin.xz smoke.bin.xz gcc.isa.xz clang.isa.xz".split()
    )
)
LEASES = "p34a0t0 p34a1t7 p34a8t15 p34a16t23 p34b19t23 p34c19t23 p34d23t23 p34d24t31 p34e29t31 p34f30t31 p34f32t39 p34f40t47 p34f48t55 p34f56t63 p34f64t71 p34f72t79 p34f80t87 p34g80t87 p34h86t87 p34h88t95".split()
EXCLUDED = {
    "p34a16t23": 19,
    "p34b19t23": 19,
    "p34c19t23": 23,
    "p34d24t31": 29,
    "p34e29t31": 30,
    "p34f80t87": 80,
    "p34g80t87": 86,
}
TABLES = {
    "workers.csv": 97,
    "arms.csv": 61441,
    "empty.csv": 7681,
    "divides.csv": 1921,
    "pairs.csv": 6721,
    "shifts.csv": 2017,
}
PASS = "PASS L34 order, stream, index, terminal state, emitted words and guards"
HEX = r"[0-9a-f]{64}"
STRATA = "l2_2_gcc div_6_clang l2_6_gcc div_2_clang fill_2_gcc l2_6_clang div_2_gcc tlb_2_gcc l2_2_clang div_6_gcc freq_2_gcc l2_2_gcc".split()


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
    launch, pos = divmod(index, 12)
    ind = (5 * launch + pos * (1 if launch % 2 == 0 else -1)) % 12
    group, cpu, compiler = STRATA[ind].split("_")
    return (group, int(cpu), compiler, 2048 if ind == 11 else 512, launch)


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
    group, cpu, compiler, k, j = key(wanted)
    command = ["taskset", "-c", str(cpu), "./" + compiler]
    monitor = "pm34m.py"
    need(
        r["index"] == wanted
        and r["name"] == leaf(wanted)
        and r["command"] == command + ["count", str(j), str(k), group]
        and r["pregate"] == command + ["check"]
        and (r["group"], r["cpu"], r["compiler"], r["tile"], r["launch"]) == key(wanted),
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
    expected = "smt" if EXCLUDED.get(label) == wanted else ""
    need(
        r["admit"] is (not rejected)
        and rejected == expected
        and use["ru_majflt"] == 0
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
    need(list(leases) == LEASES and len(metas) == 103, "attempt inventory")
    pos = admitted = 0
    end = previous = 0
    vm = {"pswpin": 0, "pswpout": 0}
    ledger = []
    for label, (plan, log) in leases.items():
        first, last = map(int, re.fullmatch("p34[a-z]([0-9]+)t([0-9]+)", label).groups())
        tool = "pm34m.py"
        need(
            plan == f"{label} cpu .002 3.9 100 python3 -IB ops/{tool} {first} {last} {label}\n"
            and first == admitted
            and first <= last < min(96, first + 8),
            "lease plan",
        )
        failure = label in EXCLUDED
        start, stop, lines = guard(label, log, 0.002, 3.9, 100, 76 if failure else 0)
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
    need(admitted == 96 and pos == len(metas) and len({m["sha256"] for m in metas}) == pos, "unique traces")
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
        need(len(inputs) == 7, "dependency count")
        for name, h in inputs.items():
            need(
                name.startswith("input/tests/gpu/experiments/")
                and digest(read(source / name.removeprefix("input/"))) == h,
                "dependency " + name,
            )
        for path, h in PROCEDURE.items():
            need(digest(read(source / "tests/gpu/experiments" / path)) == h, path)
    need(e["controls"] == TOOLS and e["source_procedure"] == PROCEDURE, "control identity")
    build = e["build"]
    need(
        build["original_sha256"] == LOG
        and build["plan"] == f"pm34a cpu .002 2.35 78 bash ops/pm34build.sh lane34p {COMMIT}\n",
        "build pin",
    )
    flags = "-DGAFIME_L34_PMU -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -isystem CUDA-13.5/include -I input/tests/gpu/experiments -I input/src/cuda -I input/src/common".split()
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


def pilot_receipts(e, manifest_bytes):
    """Pilots and known-bad controls are separate from the study corpus."""
    pins = manifest(manifest_bytes)
    keys = [(cpu, g) for cpu in (2, 6) for g in ("portable", "div", "l2", "tlb", "fill", "freq", "branch")]
    need(
        digest(e["pilot"].encode()) == PILOT
        and digest(e["check"].replace("read.py: OK", "../pm34tools/read.py: OK").encode()) == CHECK,
        "pilot logs",
    )
    w0, w1, log = guard("pm34pilot", e["pilot"], 0.002, 3.8, 72)
    p0, p1, check = guard("pm34check", e["check"], 0.001, 1.9, 38)
    errors = [
        "host shuffle lanes: unknown event group",
        "host shuffle lanes: pin worker to one CPU before counting",
    ]
    need(
        log
        == [
            "build.sha: OK",
            *[f"{cpu} {g} COMPLETE" for cpu, g in keys],
            *errors,
            PINS["smoke.sha256"] + "  smoke.sha256",
            "PM34 / functional only",
        ],
        "pilot launch record",
    )
    need(
        check[:2] == ["smoke.sha256: OK", "read.py: OK"] and check[-1] == "Verified the 14 smoke workers",
        "pilot validation",
    )
    expected = {}
    for (cpu, g), line in zip(keys, check[2:-1], strict=True):
        result = json.loads(line)
        leaf = f"smoke/{cpu}-{g}"
        need(
            result["status"] == "PASS"
            and result["key"] == [g, cpu, "gcc", 2048, 0]
            and result["source"] == COMMIT
            and result["oracle_sha256"] == PINS["words.json"],
            "pilot identity",
        )
        expected[leaf + ".jsonl"] = result["sha256"]
        expected[leaf + ".err"] = digest(b"")
        expected[leaf + ".rc"] = digest(b"0\n")
    for name, error in zip(("unknown", "unpinned"), errors, strict=True):
        expected["smoke/" + name + ".err"] = digest((error + "\n").encode())
        expected["smoke/" + name + ".out"] = digest(b"")
    need(expected == pins, "functional controls")
    return w0, w1, p0, p1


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
        and host["cpu"]["vendor_id"] == "AuthenticAMD"
        and host["cpu"]["cpu family"] == "26"
        and host["cpu"]["model"] == "36"
        and all(
            v["CPU"] == host["cpu"]["model name"]
            and v["kernel"] == host["kernel"]
            and re.fullmatch(HEX, v["sha256"])
            for v in h.values()
        ),
        "pre-run host context",
    )
    build = e["build"]
    first, built, _ = guard("pm34a", build["start"] + "\n" + build["finish"], 0.002, 2.35, 78)
    need(
        e["plans"]
        == [
            "pm34pilot cpu .002 3.8 72 bash ops/pm34pilot.sh\n",
            "pm34check cpu .001 1.9 38 bash ops/pm34check.sh\n",
            "pm34read cpu .001 2 65 bash ops/pm34read.sh\n",
        ],
        "guarded phases",
    )
    w0, w1, p0, p1 = pilot_receipts(e, files["smoke.sha256"])
    t0, _, proof = guard("pm34read", e["proof"], 0.001, 2, 65)
    need(
        digest(e["proof"].encode()) == PROOF
        and len(proof) == 3
        and json.loads(proof[1])
        == dict(
            status="PASS",
            source=COMMIT,
            oracle_sha256=PINS["words.json"],
            roster_sha256=ROSTER,
            workers=96,
            strata=12,
        ),
        "reader proof",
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
        <= p0
        <= p1
        < other("cuda-ab0")
        < other("rocm-ab0")
        < utc(host["recorded"], "microseconds")
        < start
        < finish
        < t0,
        "context chronology",
    )
    return e, bins, ledger, proof[0]


def streams(files, e, ledger, reader, words):
    probes = io.BytesIO(unpack(files["smoke.bin.xz"]))
    for sha, length in zip(manifest(files["smoke.sha256"]).values(), e["smoke_lengths"], strict=True):
        need(type(length) is int and 0 <= length <= 65536, "pilot length")
        raw = probes.read(length)
        need(len(raw) == length and digest(raw) == sha, "pilot bytes")
    need(not probes.read(1), "pilot inventory")
    bodies = {name: io.BytesIO(unpack(files[name])) for name in ["excluded.bin.xz", *ADMITTED]}
    corpus, seen = {}, set()
    for (_, r, why), length in zip(ledger, e["lengths"], strict=True):
        need(type(length) is int and 0 < length <= 65536, "trace size")
        data = bodies["excluded.bin.xz" if why else ADMITTED[r["launch"]]].read(length)
        need(len(data) == length and digest(data) == r["sha256"], "trace digest")
        if why:
            continue  # excluded samples stay opaque
        identity = key(r["index"])
        panels = reader["worker"](data, identity, words)
        body = digest(data.partition(b"\n")[2])
        need(identity not in corpus and body not in seen, "duplicate cell or payload")
        seen.add(body)
        windows = [v for empty, arms in panels.values() for run in (empty, *arms) for v in run]
        need(
            len(windows) == 720
            and sum(v[0] for v in windows) < r["wall"] * 1e9
            and sum(v[1] for v in windows) < (r["rusage"]["ru_utime"] + r["rusage"]["ru_stime"]) * 1e9,
            "disjoint samples exceed process envelope",
        )
        corpus[identity] = r["sha256"], panels
    need(
        all(not f.read(1) for f in bodies.values()) and set(corpus) == {key(i) for i in range(96)},
        "payload count",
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


class Table:
    """Hash the pinned reader's CSV bytes even without an output directory."""

    def __init__(self, path):
        self.path = path
        self.sha = sha256()
        self.rows = 0

    def open(self, mode, encoding, newline):
        need((mode, encoding, newline) == ("x", "ascii", ""), "CSV mode")
        self.file = self.path.open("xb") if self.path else None
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.file:
            self.file.close()

    def write(self, s):
        data = s.encode("ascii")
        self.sha.update(data)
        self.rows += data.count(b"\n")
        if self.file:
            self.file.write(data)
        return len(data)


class Tables:
    def __init__(self, out):
        self.out = out
        self.outputs = {}

    def mkdir(self, mode, exist_ok):
        need(not exist_ok, "new table directory")
        if self.out:
            self.out.mkdir(mode=mode, exist_ok=False)

    def __truediv__(self, name):
        need(name in TABLES and name not in self.outputs, "table name")
        self.outputs[name] = Table(self.out / name if self.out else None)
        return self.outputs[name]


def verify(directory, expected, source=None, out=None):
    need(not sys.flags.optimize, "do not disable assertions in the pinned synthetic test")
    need({f.name for f in directory.iterdir()} == FILES | {"SHA256SUMS"}, "unexpected or missing file")
    files = {name: read(directory / name) for name in FILES}
    signed = read(directory / "SHA256SUMS")
    need(digest(signed) == expected and signed == checksum(files), "supply trusted SHA256SUMS digest")
    e, bins, ledger, proof = context(files, source)
    reader = runpy.run_path(str(directory / "read.py"))
    oracle = reader["oracle"]()
    with redirect_stdout(io.StringIO()) as echo:
        runpy.run_path(str(directory / "words.py"), run_name="__main__")
    need(echo.getvalue().encode() == files["words.json"], "word oracle")
    with redirect_stdout(io.StringIO()) as checks:
        runpy.run_path(str(directory / "selftest.py"), run_name="__main__")
    need(checks.getvalue() == proof + "\n", "pinned synthetic tests")
    print(proof)
    tests = runpy.run_path(str(directory / "negative.py"))
    tests["test"](ledger, e["leases"], bins, globals())
    corpus = streams(files, e, ledger, reader, oracle)
    tables = Tables(out)
    reader["tables"](tables, corpus)
    pins = manifest(files["tables.sha"])
    need(set(tables.outputs) == set(pins) == set(TABLES), "six reader tables")
    for name, table in tables.outputs.items():
        need(table.sha.hexdigest() == pins[name] and table.rows == TABLES[name], name)
    if out:
        export(out, ledger)
        with (out / "diagnostics.jsonl").open("xb") as f:
            for k, (sha, panels) in corpus.items():
                diag = reader["diagnostics"](k[0], panels)
                f.write(reader["encoded"](dict(key=k, sha256=sha, **diag)) + b"\n")
    swap = [
        (r["index"], r["after"]["vm"]["pswpin"] - r["before"]["vm"]["pswpin"])
        for _, r, why in ledger
        if not why and r["before"]["vm"]["pswpin"] != r["after"]["vm"]["pswpin"]
    ]
    print("Included workers with global swap-ins", swap)
    print("PASS 20 leases, 103 attempts, 96 admitted, 7 opaque exclusions, 61440 arm and 7680 empty windows")
    return reader, corpus


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sha256", help="independent SHA256SUMS digest")
    ap.add_argument("--source", type=Path, help="optional exact source root")
    ap.add_argument("--out", type=Path, help="optional fresh table directory")
    args = ap.parse_args()
    verify(HERE, args.sha256, args.source, args.out)


if __name__ == "__main__":
    main()
