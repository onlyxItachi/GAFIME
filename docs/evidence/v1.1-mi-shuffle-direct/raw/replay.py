"""Verify the L36 historical record offline. Never launch a measured program."""

import argparse
import ast
from collections import Counter
from contextlib import redirect_stdout
import csv
from datetime import datetime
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
COMMIT = "1813f2178c34d13ce2e5c539657162b5a61eb021"
TREE = "d1f7d1085db9275e328ef3ae4244c6f734b306cc"
STEM = "tests/gpu/experiments/host_mi_shuffle_direct"
PROCEDURE = "74354feb5e59dc8afb52df86f90b6d03c542f725d1de51fe8abc9409fb326600"
METAS = "e023bb97e17cd4c3deda9b39c098fb1da989a1ca12cabb1cca047c32c219681c"
BATCHES = "fe98670d686167eb51405de6b0b2d901bfe69ed801c867d99925f6947fd4a9e5"
BUILD_LOG = "c7e859a2d0775b9907b5643f88faba5c3bdcbc03f333b3d6175fa10883e2b37a"
LOGS = {
    "l36isa": "d03d2f8fcf99b4cc658a7ef4ca179256ec4b359a8d4ba9d42e65e050500c9ed4",
    "l36negative": "2b592cf9c9b03076109f5b641c81c5aa4169fd8943117cf85f42ec75f0e6b371",
    "l36read": "0b9dbfdf1f88d7fb1c52eb584ea55c3371270346ef200cfff18886cdf10ea55c",
}
TOOLS = {
    "guard.py": "879188503a374490c1c6cc4c0afa38daabf221c376e699df51b955b59efe57af",
    "batches.py": "4a717d4462e1ee51f927f0f212c7039c6fdc21a0690f6c2ba6be64ec1070f62d",
    "l36guardian.py": "f99cfe50ab93c95971f6265f32bbcab480f74fa42fcac36f0c9eed2ca38b1e4e",
    "l36-isa.py": "c88620fdb7884d2b88eb7d55176c0e63044d8ab7bd03ed636d12dec04a1c7c82",
    "l36negative.py": "ab5bf3d7b0ee1f10f99e6755725279a700685155c2b7de55b0cf1a5cf70c65d5",
    "l36build.sh": "249c4bf54b4a478023b536b912c87e9fa31d16e8550f4320fb6667a02ffc157a",
    "l36read.sh": "e22c5c3b267f0b873746f6f5e5508e8f7ce38e86b47faa5ae15c924a22fcdad4",
}
PINS = {
    "protocol.md": "e781781ca48c7595091b79f919a8d79ee2455513ab46fa3ce9e202d0242f0eca",
    "reader.py.txt": "b317663b2347613d3c44b6ebaa98eaea26b867324c7e117658fd76dbcae771d5",
    "build.sha": "1a44da8a3a942bc0a67df8afd1dd97de7374a645d0a5ea9922f1fa5acd31d7fb",
    "results.csv": "cc8b6e5f9d76d2d33bd4cad42355083bb1b9bf53dc851aac85167647218aed3c",
}
FILES = set(PINS) | set(
    ".gitattributes replay.py negative.py identity inputs.sha receipts.json.xz "
    "attempts.jsonl.xz admitted.jsonl.xz excluded.bin.xz gcc.isa.xz clang.isa.xz".split()
)
LEASES = (
    "l36a0t0 l36a1t3 l36a4t7 l36a8t11 l36a12t15 l36b13t15 "
    "l36b16t19 l36b20t23 l36b24t27 l36b28t31 l36c30t31"
).split()
EXCLUDED = {"l36a12t15": 13, "l36b28t31": 30}
PASS = "PASS L36 streams, indices, target words and guards"
HEX = r"[0-9a-f]{64}"
STRATA = tuple(itertools.product([2, 6], ["gcc", "clang"]))


# The common offline receipt checks follow the L34 packet. No historical
# benchmark supervisor or hardware runner is needed to read these files.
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
    need(
        blob == "".join(f"{h}  {leaf}\n" for leaf, h in entries.items()).encode(),
        "manifest layout",
    )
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
    need(
        text.endswith("+00:00") and stamp.isoformat(timespec=digits) == text,
        "UTC stamp",
    )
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
        start <= end
        and 0 < b["elapsed"] <= budget
        and abs(end - start - b["elapsed"]) < 1.01,
        "guard window",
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
    launch, pos = divmod(index, 4)
    return (*STRATA[((0, 1, 3, 2)[pos] + launch) % 4], launch)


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
    cpu, compiler, j = key(wanted)
    command = ["taskset", "-c", str(cpu), "./" + compiler]
    monitor = "l36guardian.py"
    need(
        r["index"] == wanted
        and r["name"] == leaf(wanted)
        and r["command"] == command + ["bench", str(j)]
        and r["pregate"] == command + ["check"],
        "scheduled command",
    )
    need(
        r["source"] == COMMIT
        and r["tree"] == TREE
        and r["protocol"] == PINS["protocol.md"]
        and r["monitor"] == TOOLS[monitor]
        and r["reader"] == PINS["reader.py.txt"]
        and r["executable"] == binaries[compiler]
        and re.fullmatch(HEX, r["sha256"]),
        "provenance",
    )
    p, q = r["pressure"], r["quiet"]
    need(
        p["free"] > 140.518 + 0.55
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
        need(
            snap["cpu"] == cpu
            and snap["policy"] == policy(cpu)
            and r["clock_ticks"] == 100,
            "CPU policy",
        )
        need(
            snap["clock"].isdigit()
            and int(snap["clock"]) > 0
            and set(snap["mC"]) == {"hwmon8"}
            and 0 < snap["mC"]["hwmon8"] < 150000,
            "clock/temperature snapshot",
        )
        need(
            set(snap["ticks"]) == set(map(str, domain))
            and all(
                type(t) is int and type(u) is int and t >= u >= 0
                for t, u in snap["ticks"].values()
            ),
            "domain",
        )
        need(
            set(snap["vm"]) == {"pswpin", "pswpout"}
            and all(type(x) is int and x >= 0 for x in snap["vm"].values()),
            "VM counters",
        )
    t0, t1, t2 = (utc(s["at"], "milliseconds") for s in (base, a, b))
    need(
        t0 <= t1 < t2 and r["wall"] > 0 and abs(t2 - t1 - r["wall"]) < 0.05,
        "worker envelope",
    )

    def busy(ids):
        delta = [
            sum(b["ticks"][str(i)][j] - a["ticks"][str(i)][j] for i in ids)
            for j in (0, 1)
        ]
        total, active = delta
        need(total > 0 and 0 <= active <= total, "tick delta")
        return active / total

    occ = dict(
        core=busy([cpu]), smt=busy([cpu + 12]), peers=busy(domain - {cpu, cpu + 12})
    )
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
    need(list(leases) == LEASES and len(metas) == 34, "attempt inventory")
    pos = admitted = 0
    end = previous = 0
    vm = {"pswpin": 0, "pswpout": 0}
    ledger = []
    for label, (plan, log) in leases.items():
        first, last = map(
            int, re.fullmatch("l36[a-z]([0-9]+)t([0-9]+)", label).groups()
        )
        tool = "l36guardian.py"
        need(
            plan
            == f"{label} cpu .001 3.9 110 python3 -IB ops/{tool} {first} {last} {label}\n"
            and first == admitted
            and first <= last < min(32, first + 4),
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
            need(
                start <= base < finish < stop + 1 and base - previous >= 0.35,
                "worker timeline",
            )
            need(all(vm[k] <= r["baseline"]["vm"][k] for k in vm), "counter regression")
            previous, vm = finish, r["after"]["vm"]
            expected.append(line)
            ledger.append((label, r, reason))
            admitted += int(not reason)
        if not failure:
            expected.append(f"COMPLETE {label} {first} {last}")
        need(lines == expected, "mismatched lease or retry boundary")
    need(
        admitted == 32
        and pos == len(metas)
        and len({m["sha256"] for m in metas}) == pos,
        "unique traces",
    )
    return ledger


# Inclusive static spans, for these two linked executables only.
SPANS = {
    ("clang", "original"): [(0x9460, 0x94A6), (0x94C0, 0x96A4)],
    ("clang", "direct"): [(0x4A00, 0x4BDE)],
    ("clang", "two"): [(0x9120, 0x91EC)],
    ("gcc", "original"): [(0x5B70, 0x5CE3)],
    ("gcc", "direct"): [(0x3FD0, 0x4143)],
    ("gcc", "two"): [(0x5680, 0x573C)],
}


def instructions(asm):
    code = {}
    for line in asm.decode("ascii").splitlines():
        parts = line.strip().split("\t")
        if (
            len(parts) >= 3
            and re.fullmatch("[0-9a-f]+:", parts[0])
            and parts[2].strip()
        ):
            op, _, arg = parts[2].partition(" ")
            code[int(parts[0][:-1], 16)] = (op, arg.strip())
    return code


def clock_sites(code, start, end, dispatch):
    # Linux x86-64 clock IDs 3 and 4, arguments in edi. The producer
    # loop sits between the two wall reads and the two outer CPU reads.
    calls = []
    ids = []
    for pc, (op, arg) in code.items():
        if start <= pc <= end:
            if op == "call":
                calls.append((pc, arg))
            if op == "mov" and arg in ("edi,0x3", "edi,0x4"):
                ids.append(arg[-1])
    need("".join(ids) == "3443" and len(calls) == 5, "clock nesting")
    need(calls.pop(2) == dispatch, "producer dispatch")
    need(all("clock_gettime@plt" in arg for _, arg in calls), "clock calls")


def isa(files, bins):
    code = {}
    for cc in ("gcc", "clang"):
        asm = unpack(files[cc + ".isa.xz"])
        need(digest(asm) == bins[cc + ".isa"], "linked text")
        for symbol in (
            "group<2u, true, false>",
            "group<4u, true, false>",
            "direct4<false>",
        ):
            need(symbol.encode() in asm, "linked specialization")
        code[cc] = instructions(asm)
    clock_sites(code["clang"], 0x5200, 0x52EA, (0x529B, "r14"))
    clock_sites(code["gcc"], 0x4770, 0x4882, (0x482C, "QWORD PTR [rbx+0x8]"))
    noop = code["gcc"][0x46C4][1]
    need(noop.startswith("3700 ") and "::noop(" in noop, "GCC empty clone")
    clock_sites(code["gcc"], 0x4640, 0x470B, (0x46C4, noop))
    op, target = code["clang"][0x9494]
    need(
        op == "call" and target.startswith("94c0 ") and "each_draw<4u" in target,
        "Clang helper",
    )
    lines = []
    for (cc, arm), ranges in SPANS.items():
        ops = []
        for lo, hi in ranges:
            need(lo in code[cc] and hi in code[cc], "loop endpoints")
            ops.extend(item for pc, item in code[cc].items() if lo <= pc <= hi)
        tally = Counter(op for op, _ in ops)
        ptr = sum("PTR [" in arg and op not in ("nop", "lea") for op, arg in ops)
        counts = [
            tally[op] for op in ("div", "mul", "imul", "call", "ret", "push", "pop")
        ]
        moves = sum(n for op, n in tally.items() if op.startswith("cmov"))
        edge, arg = code[cc][ranges[0][1]]
        dest = arg.split()[0]
        width = 2 if arm == "two" else 4
        need(counts[:3] == [1, width, 3 * width] and moves == width, "lane arithmetic")
        need(int(dest, 16) == ranges[0][0], "back edge")
        fields = [cc, arm, len(ops), ptr, *counts, moves, edge, dest]
        lines.append(" ".join(map(str, fields)))
    return lines


def sources(files, e, source):
    for name, h in PINS.items():
        need(digest(files[name]) == h, name)
    bins = manifest(files["build.sha"])
    need(files["identity"] == f"{COMMIT}\n{TREE}\n".encode(), "source identity")
    for name in ("identity", "inputs.sha"):
        need(digest(files[name]) == bins[name], name)
    inputs = manifest(files["inputs.sha"])
    need(len(inputs) == 6 and e["controls"] == TOOLS, "control identity")
    need(e["source_procedure"] == PROCEDURE, "source procedure")
    if source:
        paths = {name.removeprefix("input/"): h for name, h in inputs.items()}
        paths.update({STEM + ".md": PROCEDURE, STEM + ".py": PINS["reader.py.txt"]})
        for path, h in paths.items():
            need(digest(read(source / path)) == h, "source " + path)
    build = e["build"]
    need(
        build["original_sha256"] == BUILD_LOG
        and build["plan"]
        == f"l36builda cpu .002 3.8 86 bash ops/l36build.sh lane36a {COMMIT}\n"
        and build["wrapper"] == "PASS L34 " + COMMIT
        and build["oracle"] == "PASS L36 independent words",
        "build receipt",
    )
    flags = (
        "-std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror "
        "-isystem CUDA-13.5/include -I input/tests/gpu/experiments -I input/src/cuda -I input/src/common"
    ).split()
    for cc in ("gcc", "clang", "asan"):
        tool = build["toolchain"][cc]
        version = (
            "g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0"
            if cc == "gcc"
            else "Ubuntu clang version 22.1.6 (++20260516103140+fc4aad7b5db3-1~exp1~20260516103204.74)"
        )
        driver = (
            "e6718f7e0c7d057c3ff77b550c603da9bc4030e3ede3c053705acce1293dbe4d"
            if cc == "gcc"
            else "271764e9b47729e011b19740b79022842f1158dcfea1ff29336968738c909551"
        )
        extra = (
            "-O1 -g0 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
            if cc == "asan"
            else "-O3 -DNDEBUG"
        )
        dep = tool["dependency_file"].replace("\\\n", " ")
        target, names = dep.split(":", 1)
        need(
            target == cc and sorted(names.split()) == sorted(inputs),
            "compiler dependencies",
        )
        need(
            tool["version"] == version
            and tool["sha256"] == driver
            and tool["driver"] == ("g++" if cc == "gcc" else "clang++-22")
            and tool["arguments"] == flags + extra.split() + ["input/" + STEM + ".cpp"]
            and tool["check"] == PASS
            and digest((PASS + "\n").encode()) == bins[cc + ".check"],
            "compiler and gate",
        )
    return bins


def context(files, source=None):
    e = json_line(unpack(files["receipts.json.xz"]))
    bins = sources(files, e, source)
    meta = unpack(files["attempts.jsonl.xz"])
    need(digest(meta) == METAS, "metadata stream")
    leases = e["leases"]
    need(
        digest("".join(x + y for x, y in leases.values()).encode()) == BATCHES,
        "lease logs",
    )
    ledger = timeline([json_line(s) for s in meta.splitlines()], leases, bins)
    build = e["build"]
    _, built, _ = guard(
        "l36builda", build["start"] + "\n" + build["finish"], 0.002, 3.8, 86
    )
    logs = e["logs"]
    for label, h in LOGS.items():
        need(digest(logs[label].encode()) == h, "historical " + label)
    i0, i1, lines = guard("l36isa", logs["l36isa"], 0.001, 1.3, 35)
    n0, n1, controls = guard("l36negative", logs["l36negative"], 0.001, 1.8, 45)
    r0, _, check = guard("l36read", logs["l36read"], 0.001, 1.8, 45)
    need(isa(files, bins) == lines, "linked loop census")
    need(
        controls
        == ["PASS 18 negative workers and 18 sign tests " + ledger[0][1]["sha256"]],
        "controls",
    )
    need(check[0] == PINS["results.csv"] + "  results.csv", "historical table")

    def stamp(i, phase):
        return utc(ledger[i][1][phase]["at"], "milliseconds")

    need(
        built <= i0 <= i1 < stamp(0, "baseline")
        and stamp(0, "after") < n0 <= n1 < stamp(1, "baseline")
        and stamp(-1, "after") < r0,
        "source, controls and read chronology",
    )
    return e, bins, ledger


def split_workers(files, receipts, ledger):
    bins = [
        io.BytesIO(unpack(files[k])) for k in ("excluded.bin.xz", "admitted.jsonl.xz")
    ]
    good = {}
    for (_, m, why), size in zip(ledger, receipts["lengths"], strict=True):
        need(type(size) is int and 0 < size <= 16384, "worker byte count")
        raw = bins[not why].read(size)
        need(
            len(raw) == size and digest(raw) == m["sha256"], "worker boundary or digest"
        )
        if not why:
            need(m["name"] not in good, "duplicate worker")
            good[m["name"]] = raw
    need(not any(stream.read(1) for stream in bins), "extra payload")
    need(list(good) == [leaf(i) for i in range(32)], "admission order")
    return good


def windows(raw, arms):
    # The reader checks every original JSON byte and the exact sample order
    # first. This separate census includes the windows dropped from medians.
    for line in raw.splitlines()[1:]:
        d = json.loads(line)
        n, samples, empty = d["rows"], d["samples"], d["empty"]
        for w, t in empty[:4]:
            yield n, "pre", "", "", "", w, t
        for start in range(0, 80, 20):
            positions, transitions = set(), set()
            for j in range(start, start + 20):
                row, pos = divmod(j, 5)
                arm, w, t = samples[j]
                if pos:
                    positions.add((pos, arm))
                    transitions.add((samples[j - 1][0], arm))
                yield n, "measured" if pos else "primer", row, pos, arms[arm], w, t
            need(
                len(positions) == len(transitions) == 16,
                "position or predecessor coverage",
            )
        for w, t in empty[4:]:
            yield n, "post", "", "", "", w, t


def clock_budget(rows, meta):
    use = meta["rusage"]
    wall = sum(r[-2] for r in rows)
    thread = sum(r[-1] for r in rows)
    need(
        wall <= meta["wall"] * 1e9 + 1000
        and thread <= (use["ru_utime"] + use["ru_stime"]) * 1e9 + 1000000,
        "clock sums exceed recorded process budget",
    )
    return wall, thread


def tables(directory, reader, good, ledger):
    clocks = io.StringIO()
    context = io.StringIO()
    cw = csv.writer(clocks, lineterminator="\n")
    cw.writerow("index worker n kind row pos arm wall_ns thread_ns gap_ns".split())
    ctx = csv.writer(context, lineterminator="\n")
    ctx.writerow(
        (
            "lease index worker sha256 admitted reason before_utc after_utc "
            "external_s process_cpu_s cpu_fraction smt peers pswpin_delta pswpout_delta "
            "minor major voluntary involuntary maxrss_kib all_wall_ns all_thread_ns"
        ).split()
    )
    for label, m, why in ledger:
        before, after, usage = m["before"], m["after"], m["rusage"]
        totals = ("", "")
        if not why:
            data = good[m["name"]]
            path = directory / m["name"]
            path.write_bytes(data)
            h, _ = reader["worker"](path)
            need(h == m["sha256"], "reader digest")
            rows = list(windows(data, reader["ARMS"]))
            need(
                Counter(r[1] for r in rows)
                == dict(pre=8, post=8, primer=32, measured=128),
                "all clock windows",
            )
            totals = clock_budget(rows, m)
            for row in rows:
                cw.writerow([m["index"], path.name, *row, row[-2] - row[-1]])
        ctx.writerow(
            [
                label,
                m["index"],
                m["name"],
                m["sha256"],
                int(m["admit"]),
                why,
                before["at"],
                after["at"],
                m["wall"],
                usage["ru_utime"] + usage["ru_stime"],
                m["cpu_fraction"],
                m["occupancy"]["smt"],
                m["occupancy"]["peers"],
                after["vm"]["pswpin"] - before["vm"]["pswpin"],
                after["vm"]["pswpout"] - before["vm"]["pswpout"],
                usage["ru_minflt"],
                usage["ru_majflt"],
                usage["ru_nvcsw"],
                usage["ru_nivcsw"],
                usage["ru_maxrss"],
                *totals,
            ]
        )
    table = io.StringIO()
    with redirect_stdout(table):
        reader["summary"](directory, (2, 6))
    return {
        "results.csv": table.getvalue().encode(),
        "context.csv": context.getvalue().encode(),
        "clocks.csv": clocks.getvalue().encode(),
    }


def verify(root, pin, source=None, out=None, scratch=None):
    need(not root.is_symlink() and root.is_dir(), "archive directory")
    need({x.name for x in root.iterdir()} == FILES | {"SHA256SUMS"}, "raw inventory")
    sums = read(root / "SHA256SUMS")
    need(digest(sums) == pin, "untrusted manifest")
    files = {k: read(root / k) for k in FILES}
    need(sums == checksum(files), "checksum or layout")
    receipts, binaries, ledger = context(files, source)
    good = split_workers(files, receipts, ledger)
    # Both scripts are covered by the caller's manifest pin. The study
    # reader also has an independent source hash in PINS.
    reader = runpy.run_path(str(root / "reader.py.txt"))
    for size, expected in reader["WORDS"].items():
        need(reader["oracle"](size) == expected, "absolute-position word oracle")
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        folder = Path(work)
        derived = tables(folder, reader, good, ledger)
        need(
            derived["results.csv"] == files["results.csv"],
            "results.csv byte disagreement",
        )
        test = runpy.run_path(str(root / "negative.py"))["test"]
        test(folder / leaf(0), ledger, receipts, binaries, reader, globals())
    if out:
        out.mkdir()
        for name, body in derived.items():
            (out / name).write_bytes(body)
    print(
        "PASS L36, 11 leases, 34 attempts, 32 admitted, 2 opaque, 5632 clock pairs, 96 comparisons"
    )
    print(
        "results.csv",
        digest(derived["results.csv"]),
        "source checked" if source else "recorded pins",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha256", help="trusted SHA-256 of raw/SHA256SUMS")
    parser.add_argument(
        "--source", type=Path, help="historical project root with LF source bytes"
    )
    parser.add_argument("--out", type=Path, help="new directory for derived CSVs")
    args = parser.parse_args()
    verify(HERE, args.sha256, args.source, args.out)


if __name__ == "__main__":
    main()
