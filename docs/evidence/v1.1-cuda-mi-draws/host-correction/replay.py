"""Offline replay of the embedded host-correction trials. No GPU or compilation."""

import argparse
import ast
import contextlib
from hashlib import sha256
import io
import json
import lzma
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BUNDLE = "467f67aabeabd9b95940ea0845daf5aafab208f2396f85e521d17e10f231c43d"
BASE_REPLAY = "c867292dcb0ac3def9eaee2069145345f88dd17b9369f069891c376736f1e1a0"
TWO_REPLAY = "bd9c2629b7bdc838c3ea5bb0db0b7283bd6e5580392fa06eea8e3dbd55b41e27"
CPU_REPLAY = "64a8527784873be86a78f55be9af88a1a29a14d400f7c13ae7d975ae95b78ed0"
D6 = "d6e8b002c398915597df3033d1894c33f4dcd675"
D8 = "d8fce832ad95babb38fd7e122415bb19dd0134a1"
F1 = "f1e1ba7baf7ace01b6ba5bfe865c8e2fd7e6bbdc"
SELECT = "47d8367fb7ab196069b044b3be6578aa2d7974b8"
REJECTED_LOG = "70e7082844a9a3aeaff8ea82448168052b0b9c701031afa05edfb26fe2f2c38c"
HISTORY = [
    (D6, "42e7d0f6f3488cd86f3c61a99b3e90d65c959bee"),
    (D8, "df7dd0d77cf2292d70dd9dd6922e55167d1081d2"),
    (F1, "f26e02cbe4f037383406109338f7241847d978f4"),
    (SELECT, "5c16258408739ebb6a4f5af635e8e48f7de9c2e7"),
]
TRIALS = {
    "generic": (
        F1,
        "cm29bank5p",
        "4ecc9eb955c2dfbc6c3b6e7b672e436f44548a06d37cb24f655cdb28447e6fee",
    ),
    "native-host": (
        F1,
        "cm29b5host",
        "1c9f73754ab230249d821e2ca0eb44bd418e5ac53d4203b7e82b3eecb164b512",
    ),
    "selection": (
        SELECT,
        "cm29bank6",
        "b22528e1dd4faf24e73a5f640e03ffe29223833d33d0affe028020c9bbfee30b",
    ),
}
ORACLES = {
    F1: (
        "oracle16.py",
        "a157c4e4030d1e5556dbe65f22063c63a68ca24f3e09f885cc1f61a8ca5a4623",
    ),
    SELECT: (
        "oracle18.py",
        "766f719ff98d2e5f1e420bde869fc4d3a71e21c8e9c1e4bdd4027f78e104753a",
    ),
}
CXX = "/".join(("", "usr", "bin", "g++"))
SCRATCH = "/".join(("", "tmp", "mi-draw.XXXXXXXX"))
U = (1 << 64) - 1
BITS = ("hits", "observed", "null", "maxima", "p", "input_fnv64")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(s):
    return sha256(s).hexdigest()


def pinned(p, h):
    blob = p.read_bytes().replace(b"\r\n", b"\n")
    require(sha(blob) == h, "verifier pin")
    return SimpleNamespace(**runpy.run_path(str(p)))


def capsule(shared):
    with (HERE / "evidence.json.xz").open("rb") as src:
        b = src.read((1 << 20) + 1)
    require(len(b) <= 1 << 20 and sha(b) == BUNDLE, "capsule digest")
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    data = dec.decompress(b, max_length=5 << 20)
    require(dec.eof and not dec.unused_data, "capsule size")
    obj = shared.load(data)
    require(type(obj) is dict and all(type(s) is str for s in obj.values()), "records")
    return {
        k: v.replace("@SYSTEM_CXX@", CXX).replace("@SCRATCH_PATTERN@", SCRATCH).encode()
        for k, v in obj.items()
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", type=Path, default=HERE.parent)
    p.add_argument("--two-column", type=Path, default=HERE.parent / "two-column")
    p.add_argument(
        "--cpu", type=Path, default=HERE.parents[1] / "v1.1-draw-preparation"
    )
    return p


def setup(args):
    old = pinned(args.shared / "replay.py", BASE_REPLAY)
    two = pinned(args.two_column / "replay.py", TWO_REPLAY)
    cpu = pinned(args.cpu / "replay.py", CPU_REPLAY)
    api = {rev: pinned(HERE / name, h) for rev, (name, h) in ORACLES.items()}
    return old, two, cpu, api, capsule(old)


def disassembly(directory, arm, rev, expected):
    """Optional comparison with the exact original ELF file, never executed."""
    exe = directory / "bank"
    require(
        exe.stat().st_size < 4 << 20 and sha(exe.read_bytes()) == expected, "ELF pin"
    )
    env = dict(os.environ, LC_ALL="C")

    def read(*cmd):
        return subprocess.check_output(cmd, cwd=directory, env=env, text=True)

    suffix = "" if rev == F1 else (", true" if arm == "select4" else ", false")
    symbol = f"::Trial::masks_at<4u, false{suffix}>(unsigned int)"
    (line,) = [
        s
        for s in read("nm", "-SC", "--defined-only", "bank").splitlines()
        if s.endswith(symbol)
    ]
    a, n, kind, label = line.split(maxsplit=3)
    start, size = int(a, 16), int(n, 16)
    require(kind == "t" and size < 4096, "function boundary")
    text = read(
        "objdump",
        "-d",
        "-M",
        "intel",
        "--no-show-raw-insn",
        f"--start-address={start}",
        f"--stop-address={start + size}",
        "bank",
    )
    rows = []
    for pos, ins in re.findall(r"^\s*([0-9a-f]+):\s+(.*)$", text, re.M):
        if ins.startswith("call"):
            require(ins.endswith("<memmove@plt>"), "unexpected call")
            ins = "call memmove@plt"
        elif ins.startswith("j"):
            ins = ins.split()[0] + " " + str(int(ins.split()[1], 16) - start)
        rows.append([int(pos, 16) - start, ins])
    return dict(
        elf=expected,
        symbol=label,
        start=start,
        size=size,
        rows=rows,
        tool=read("objdump", "--version").splitlines()[0],
    )


def correction_sites(record, arm, rev, expected):
    suffix = "" if rev == F1 else (", true" if arm == "select4" else ", false")
    require(
        record["elf"] == expected
        and record["symbol"].endswith(
            f"::Trial::masks_at<4u, false{suffix}>(unsigned int)"
        ),
        "symbol binding",
    )
    rows = record["rows"]
    offsets = [r[0] for r in rows]
    require(
        offsets[0] == 0
        and offsets == sorted(set(offsets))
        and offsets[-1] < record["size"],
        "offsets",
    )
    ops = [s.split()[0] for _, s in rows]
    require(
        ops.count("div") == 1 and ops.count("mul") == 4 and ops.count("call") == 4,
        "arithmetic count",
    )
    sites = []
    for i, op in enumerate(ops):
        if op != "mul":
            continue
        stop = ops.index("movzx", i)
        require(
            "BYTE PTR" in rows[stop][1]
            and "imul" in ops[i:stop]
            and "sub" in ops[i:stop]
            and "cmp" in ops[i:stop],
            "correction region",
        )
        choices = [k for k in range(i, stop) if ops[k].startswith(("j", "cmov"))]
        require(len(choices) == 1 and ops[choices[0] - 1] == "cmp", "condition site")
        k = choices[0]
        sites.append((hex(record["start"] + offsets[k]), ops[k]))
    expected_ops = (
        ["cmovae"] * 3 + ["cmovb"] if arm == "select4" else ["jb"] * 3 + ["cmovae"]
    )
    require([x[1] for x in sites] == expected_ops, "correction opcodes")
    return sites


def reduction(x, n):
    m = U // n if n > 1 else 0
    q = (x * m) >> 64
    r = x - q * n
    selected = r - (n & ((-int(r >= n)) & U))
    require(
        0 <= r < 2 * n and selected == (r - n if r >= n else r) == x % n,
        "unsigned correction",
    )
    return selected


def prefix(seed, n, d):
    state = (seed ^ (d * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9) & U
    scratch = list(range(n))
    indices = scratch.copy()
    order = []
    for i in range(n, 0, -1):
        x = 0
        if i > 1:
            state = (state + 0x9E3779B97F4A7C15) & U
            z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & U
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & U
            x = z ^ (z >> 31)
        j = reduction(x, i)
        order.append(scratch[j])
        scratch[j] = scratch[i - 1]
        k = x % i
        indices[k], indices[i - 1] = indices[i - 1], indices[k]
    require(order[::-1] == indices, "terminal Fisher-Yates order")
    return state


def arithmetic():
    for n in (2, 3, 7, 31, 32, 33, 81923, 131077, 262147):
        last = U // n * n
        for x in (0, 1, n - 1, n, n + 1, last - 1, last, U):
            reduction(x, n)
    for n in (2, 3, 31, 32, 33, 65, 257):
        for d in range(15):
            s = prefix(201, n, d)
            initial = 201 ^ (d * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9
            require(s == (initial + (n - 1) * 0x9E3779B97F4A7C15) & U, "terminal RNG")


def match(old, new, host=False):
    require(set(new) == set(old) | {"prefix_pool"}, "case fields")
    require(
        new["device"][:12] == old["device"] and new["prefix_pool"] == 9 * old["rows"],
        "workspace",
    )
    exempt = {"prepack_ns", "device"}
    if host:
        exempt.add("max_error")
    require(all(old[k] == new[k] for k in old if k not in exempt), "two-column parity")


def cpu_runs(cpu, orig, first):
    baseline, logs = cpu.sealed()
    require(cpu.physical(orig[first[:10] + "/check.jsonl"]) == baseline, "CPU anchor")
    gate, records = cpu.review(logs, baseline)
    cases = {name: [] for name, *_ in cpu.SIX}
    for launch, rows in records:
        for i, (name, row) in enumerate(rows.items()):
            if name not in cases:
                continue
            _, _, square = cpu.schedule(launch, i)
            arms = {m: [] for m in cpu.METHODS}
            for a, (wall, _) in zip(
                (x for r in square for x in r), row["ns"], strict=True
            ):
                arms[cpu.METHODS[a]].append([wall])
            cases[name].append(arms)
    return gate, cases


def building(name, raw, old, c27):
    rev, _, h = TRIALS[name]
    require(sha(raw) == h, "build digest")
    b = old.load(raw)
    require(
        (b["source"], b["tree"]) == (rev, dict(HISTORY)[rev])
        and b["base"] == old.BASE
        and b["finalizer"] == old.FINALIZER,
        "source pin",
    )
    require(
        set(b["inputs"]) == set(c27["inputs"])
        and old.FIXTURE | old.NATIVE <= set(b["inputs"])
        and {k for k, v in b["inputs"].items() if c27["inputs"][k] != v}
        == {
            old.ROOT + x
            for x in "bank.py bank.cu bank.hpp bank.md workspace.hpp device.cu".split()
        },
        "production drift",
    )
    flags = c27["flags"].copy()
    if name == "native-host":
        at = flags.index("-Xcompiler=-pthread") + 1
        flags[at:at] = ["-Xcompiler=-march=native", "-Xcompiler=-fno-fast-math"]
    require(
        b["flags"] == flags and all(b[k] == c27[k] for k in ["host", "nvcc"]),
        "compiler flags",
    )
    require(b["inputs"][old.ROOT + "bank.py"] == ORACLES[rev][1], "oracle identity")
    return b


def git_check(repo, old, two, builds):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, *args], env=env
        )

    parent = two.REV
    for rev, tree in HISTORY:
        require(
            git("show", "-s", "--format=%H %T %P", rev).decode().split()
            == [rev, tree, parent],
            "history",
        )
        require(
            set(
                git("diff", "--no-ext-diff", "--name-only", old.BASE, rev)
                .decode()
                .splitlines()
            )
            == old.FIXTURE,
            "scope",
        )
        parent = rev
    for name in ("generic", "selection"):
        b = builds[name]
        for path, h in b["inputs"].items():
            require(
                sha(git("cat-file", "blob", b["source"] + ":" + path)) == h, "Git input"
            )


def verify(old, two, cpu, oracles, raw, binroot=None):
    arithmetic()
    orig = old.capsule()
    prior = two.capsule(old)
    two.tree_check(two.streams())
    require(sha(prior["build.json"]) == two.BUILD, "previous build")
    c27 = old.load(prior["build.json"])
    require(c27["source"] == two.REV and c27["tree"] == two.TREE, "two-column anchor")
    previous = list(map(old.load, prior["check.jsonl"].splitlines()[1:-1]))
    gate, cpu_samples = cpu_runs(cpu, orig, old.TRIALS["first"][0])
    consumed = set()

    def read(key):
        consumed.add(key)
        return raw[key]

    stop = 0

    def trace(job, failed=False):
        nonlocal stop
        begin, end, info = old.guard(read("guard/" + job + ".log"), job, failed)
        require(stop <= begin, "guard chronology")
        stop = end
        return info

    # These predecessors establish the failure and source lineage only.
    a = trace("cm29bank5-build")[-1].split()
    fail = trace("cm29bank5r-b-0-0", True)
    b = trace("cm29bank5f-build")[-1].split()
    require(
        a[:2] == list(HISTORY[0])
        and b[:2] == list(HISTORY[1])
        and ast.literal_eval(fail[0])["build"] == a[3]
        and fail[-1] == "ValueError: order",
        "rejected verifier",
    )
    results = {"standalone": cpu_samples}
    builds = {}
    symbols = {}
    for name, (rev, job, digest) in TRIALS.items():
        api = oracles[rev]
        build = builds[name] = building(name, read(name + "/build.json"), old, c27)
        for path in old.FIXTURE:
            h = build["inputs"][path]
            if path != old.ROOT + "bank.py":
                require(sha(read("source/" + h)) == h, "fixture source")
        build_lines = trace(job + "-build")
        require(
            "\n".join(build_lines[:-1]) == build["nvcc"]
            and build_lines[-1].split()
            == [rev, build["tree"], build["binary"], digest],
            "build log",
        )
        for arm in ("inv4", "select4") if rev == SELECT else ("inv4",):
            key = name + "/" + arm
            entry = symbols[key] = old.load(read(key + ".asm.json"))
            correction_sites(entry, arm, rev, build["binary"])
            if binroot:
                require(
                    disassembly(binroot / name, arm, rev, build["binary"]) == entry,
                    "fresh disassembly",
                )

        raw_gate = read(name + "/check.jsonl")
        cases = old.validate_trace(
            api,
            trace(job + "-gate"),
            old.load(read(name + "/check.json")),
            raw_gate,
            "check",
            (),
            digest,
        )
        for left, right in zip(previous, cases, strict=True):
            match(left, right, name == "native-host")
            f = right["input_fnv64"]
            require([f[1], f[3]] == gate[right["case"]]["fnv"][:2], "CPU input parity")
        batch = {}
        measures = []
        for g, i in old.SCHEDULE:
            label = f"bench-{g}-{i}"
            payload = batch[label] = read(name + "/" + label + ".jsonl")
            info = old.load(read(name + "/" + label + ".json"))
            measures += old.validate_trace(
                api, trace(f"{job}r-b-{g}-{i}"), info, payload, "bench", (g, i), digest
            )
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            api.verify(
                old.Receipt(raw_gate), [old.Receipt(batch[k]) for k in sorted(batch)], 4
            )
        require(
            buf.getvalue().encode() == read(name + "/report4.txt"), "combined report"
        )
        k = 18 if rev == SELECT else 16
        require(
            len(api.ARMS) == k
            and len(measures) == 24
            and sum(len(r["ns"]) for r in measures) == 24 * k * k,
            "interval inventory",
        )
        samples = results[name] = {c: [] for c in api.TIMED}
        for row in measures:
            runs = samples[row["case"]]
            require(row["launch"] == len(runs), "launch sequence")
            by_arm = {a: [] for a in api.ARMS}
            for turn, idx, total, admission, shuffle in row["ns"]:
                dest = by_arm[api.ARMS[idx]]
                require(turn == len(dest), "unpaired round")
                dest.append([shuffle, total, admission, total - admission - shuffle])
            runs.append(by_arm)
        require(all(len(r) == 4 for r in samples.values()), "missing launches")
    require(
        symbols["generic/inv4"]["rows"] == symbols["selection/inv4"]["rows"],
        "Inv4 instruction drift",
    )
    require(
        {
            k
            for k in builds["generic"]
            if builds["generic"][k] != builds["native-host"][k]
        }
        == {"flags", "runner", "wrapper", "binary"},
        "host flags only",
    )
    require(
        {k for k in builds["generic"] if builds["generic"][k] != builds["selection"][k]}
        == {"source", "tree", "inputs", "binary"},
        "matched build",
    )
    require(consumed == raw.keys(), "unused evidence")
    return builds, symbols, results


def paired(rows, ref, arm, part):
    launches = []
    for run in rows:
        pairs = [(x[part], y[part]) for x, y in zip(run[ref], run[arm], strict=True)]
        require(
            len(pairs) == len(run) and all(a > 0 and b > 0 for a, b in pairs), "pairing"
        )
        launches.append(
            dict(
                ratio=median(a / b for a, b in pairs),
                adverse=sum(b > a for a, b in pairs),
                ties=sum(b == a for a, b in pairs),
                count=len(pairs),
                ref_ns=median(a for a, b in pairs),
                arm_ns=median(b for a, b in pairs),
            )
        )
    require(len(launches) == 4, "pair launch count")
    return launches


def contrasts(data):
    output = []
    for name, cases in data.items():
        tests = [("mask", "inv4"), ("mask", "inv8")]
        if name != "standalone":
            tests.extend(
                [
                    ("fold", "inv4"),
                    ("fold", "inv8"),
                    ("gather", "emit"),
                    ("emit", "emit_fold"),
                ]
            )
        if name == "selection":
            tests.extend(
                [
                    ("inv4", "select4"),
                    ("inv8", "select8"),
                    ("fold", "select4"),
                    ("fold", "select8"),
                    ("select4", "select8"),
                ]
            )
        for base, arm in tests:
            for k, part in enumerate(("shuffle", "wall")):
                if (name == "standalone" or base == "mask") and k == 1:
                    continue
                if base == "emit" and k == 0:
                    continue
                rows = {
                    c: paired(launches, base, arm, k) for c, launches in cases.items()
                }
                output.append(
                    dict(study=name, base=base, arm=arm, part=part, cases=rows)
                )
    return output


def totals(test):
    all_rows = [v for launches in test["cases"].values() for v in launches]
    return [
        sum(row["ratio"] > 1 for row in all_rows),
        sum(row["adverse"] for row in all_rows),
        sum(row["ties"] for row in all_rows),
        sum(row["count"] for row in all_rows),
    ]


def tables(builds, symbols, data):
    tests = contrasts(data)
    out = [
        "# Paired host-correction results",
        "",
        "See [study design and interpretation](README.md). A ratio above one favors the candidate. Each launch ratio is the median of same-round reference time divided by candidate time. Times and aggregate ratios below are medians of the four launch medians. Slower counts retain all strictly adverse individual pairs. Ties have their own count.",
        "",
        "## Six-shape totals",
        "",
        "| Study | Component | Reference | Candidate | Favorable launches / 24 | Slower pairs | Tied pairs | Pairs |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for t in tests:
        fields = [t[k] for k in ("study", "part", "base", "arm")]
        out.append("| " + " | ".join(fields + list(map(str, totals(t)))) + " |")
    out.extend(
        [
            "",
            "## Four-stream host disassembly",
            "",
            "The offsets are virtual instruction addresses in each linked executable. These are static correction sites in the non-audit specializations. The traces include loop and dispatch instructions separately.",
            "",
            "| Study / arm | Start | Bytes | Instructions | First | Second | Third | Fourth |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for key, entry in symbols.items():
        name, arm = key.split("/")
        b = builds[name]
        sites = correction_sites(entry, arm, b["source"], b["binary"])
        out.append(
            "| "
            + " | ".join(
                [key, hex(entry["start"]), str(entry["size"]), str(len(entry["rows"]))]
                + [f"{addr} {op}" for addr, op in sites]
            )
            + " |"
        )
    for study in data:
        out.extend(
            [
                "",
                f"## {study}",
                "",
                "| Case | Part | Reference | Candidate | Ref µs | Arm µs | Ref/arm | Launch 0 | 1 | 2 | 3 | Slower | Tied | Pairs |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for t in tests:
            if t["study"] != study:
                continue
            for case, series in t["cases"].items():
                ns = [
                    f"{median(s[k] for s in series) / 1000:.1f}"
                    for k in ("ref_ns", "arm_ns")
                ]
                ratios = [s["ratio"] for s in series]
                fields = [case, t["part"], t["base"], t["arm"], *ns]
                fields.extend(f"{v:.4f}" for v in [median(ratios), *ratios])
                fields.extend(
                    str(sum(s[k] for s in series)) for k in ("adverse", "ties", "count")
                )
                out.append("| " + " | ".join(fields) + " |")
    return "\n".join(out)


def main():
    cli = parser()
    cli.add_argument(
        "--git", type=Path, help="Check source identities in a trusted local clone"
    )
    cli.add_argument(
        "--binaries",
        type=Path,
        help="Compare original ELF files under study-name/bank with GNU binutils",
    )
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--raw", action="store_true")
    modes.add_argument("--json", action="store_true")
    modes.add_argument("--tables", action="store_true")
    modes.add_argument("--assembly", action="store_true")
    args = cli.parse_args()
    old, two, cpu, api, raw = setup(args)
    builds, symbols, data = verify(old, two, cpu, api, raw, args.binaries)
    if args.git:
        git_check(args.git, old, two, builds)
    if args.tables:
        print(tables(builds, symbols, data))
    elif args.raw:
        print(json.dumps({k: v.decode() for k, v in raw.items()}, sort_keys=True))
    elif args.json:
        print(json.dumps(contrasts(data), sort_keys=True, allow_nan=False))
    elif args.assembly:
        print(json.dumps(symbols, sort_keys=True))
    else:
        require(
            (HERE / "RESULTS.md").read_text() == tables(builds, symbols, data) + "\n",
            "result drift",
        )
        print(
            "PASS 3 embedded studies, 20,064 intervals, 4 launches, 6 shapes, 4 host symbols"
        )
        print("Standalone CPU and two-column controls verified. Offline replay only.")


if __name__ == "__main__":
    main()
