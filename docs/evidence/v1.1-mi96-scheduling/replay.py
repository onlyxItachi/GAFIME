"""Strict offline replay of the two SM89 resident MI96 trials."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import lzma
import math
import os
from pathlib import Path
import re
import runpy
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
BUNDLE = "1f6eebbe612dec76ef175a17dd41364607ef7d22eebd2efb0aa5e07f99add683"
REV = "2d0980bd50dbde79e4856b442b68fc79566ec832"
TREE = "879ccf8f404a4c42d27dfa84d3e2103ed9fcef21"
BLOB = "a4334f6483c55175e699cb73ef7c07ddaab5dc96"
SOURCE = "src/cuda/precision_kernels.cu"
TRIALS = {
    "d29e1": ("native", "skip", "y", "y_skip", "joint", "joint_skip"),
    "d29f1": ("native", "skip", "fold", "skip3", "fold3", "spread"),
}
GEN = {
    "dense29": "139f37e5a29e1ae5aac26fe08cc27176f23693b6731d3c48ead2e4e8cf4240a8",
    "fold29": "40ee33c5faf4e4cd2fe73a73d96f7cb3a553864e097db6d2565bc2877d9d4317",
}
PINS = {
    "d29e1": (
        "0fb1d41448a795d14857a19fd3edb380b9fa0b0133f1a5aa980c418380f158b2",
        "e85f21ac645f134e080ea6774c383adbc7fdf45b99815c9df7a57ca5cdf5fd6a",
    ),
    "d29f1": (
        "5f52644976b8055f712efbfb845731a70f786056c4ebda73bab38f0ac7a7ac3a",
        "43f477bec525ec3b979c1b1f2b01a92c0e4c2730a3980191539afa904f7eab4e",
    ),
}
ARMS = tuple(dict.fromkeys(a for labels in TRIALS.values() for a in labels))
KINDS = "balanced sparse unequal many interior hot aligned boundary invalid empty overflow span collapse rare small_span single".split()
PAYLOADS = ("access.so", "libgafime_cuda_v1.so")
DEVICE = "device 13050 13050 89 24 65536 102400 1536"
GROUPS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
STEPS = [(g, i) for i, groups in enumerate(GROUPS) for g in groups]
HEX16 = re.compile(r"[0-9a-f]{16}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def file(name):
    path = ROOT / name
    check(path.resolve(strict=True) == path and path.is_file(), "local file")
    return path.read_bytes()


def expected():
    keys = {SOURCE, "inspection.json", "jobs.json", "rejections.json"}
    keys.update(f"dense-{arm}/build.json" for arm in ARMS)
    for trial in TRIALS:
        keys.update(
            f"{trial}/{k}.json"
            for k in ["seal", "check", *(f"time-{g}-{i}" for g, i in STEPS)]
        )
    return keys


def unpack(blob):
    check(sha(blob) == BUNDLE, "capsule digest")
    records = json.loads(lzma.decompress(blob, memlimit=64 << 20))
    check(
        set(records) == expected()
        and all(isinstance(v, str) for v in records.values()),
        "record set",
    )
    return records


def git(repo):
    def read(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, *args],
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"),
        )

    check(
        read("rev-parse", "--verify", REV + "^{tree}").strip() == TREE.encode(),
        "SW1 tree",
    )
    check(
        read("rev-parse", "--verify", REV + ":" + SOURCE).strip() == BLOB.encode(),
        "SW1 blob",
    )
    return read("cat-file", "blob", REV + ":" + SOURCE)


def client(trial):
    base = file("client.cpp")

    def labels(key):
        return (",".join('"' + arm + '"' for arm in TRIALS[key])).encode()

    prev = labels("d29e1")
    check(base.count(prev) == 1, "driver labels")
    return base.replace(prev, labels(trial))


def generators():
    # The second recorded program reads the first at a fixed relative path.
    # Run exactly the verified bytes, even if the checkout subsequently changes.
    with TemporaryDirectory() as tmp:
        for folder, digest in GEN.items():
            src = file(folder + "/generate.py.txt")
            check(sha(src) == digest, "generator digest")
            path = Path(tmp) / folder / "generate.py"
            path.parent.mkdir()
            path.write_bytes(src)
        return {
            folder: runpy.run_path(str(Path(tmp) / folder / "generate.py"))
            for folder in GEN
        }


def regenerate(records, repo=None):
    baseline = records[SOURCE].encode()
    if repo is not None:
        check(git(repo) == baseline, "Git source")
    sealed = generators()
    variants = {}
    for trial, folder in zip(TRIALS, GEN, strict=True):
        gen = sealed[folder]
        check(gen["REV"] == REV and gen["ARMS"] == TRIALS[trial], "generator scope")
        if folder == "dense29":
            gen["check"](baseline)
        for arm in TRIALS[trial]:
            data = gen["generate"](baseline, arm)
            check(
                variants.setdefault(arm, data) == data
                and sha(data) == gen["SHA256"][arm],
                "source identity",
            )
        for bad, arm in (
            (baseline[:-1], "native"),
            (baseline + b" ", "skip"),
            (baseline, "unknown"),
        ):
            try:
                gen["generate"](bad, arm)
            except ValueError:
                continue
            raise ValueError("accepted malformed input")
    check(len(variants) == len(set(variants.values())) == 10, "ten distinct sources")
    return variants


def resource(meta):
    found = [x for x in meta["resources"] if "mutual_info_kernelIfddLj0ELj96E" in x]
    check(len(found) == 1 and len(meta["resources"]) == 3, "mixed MI96 symbol")
    line = found[0]
    symbol = line.split()[1].rstrip(":")
    match = re.search(r" REG:(\d+) STACK:0 SHARED:37940 LOCAL:0 ", line)
    check(match, "resource metadata")
    return symbol, int(match.group(1))


def seals(records, variants):
    builds = {}
    inspections = json.loads(records["inspection.json"])
    check(set(inspections) == set(ARMS), "inspection coverage")
    first = None
    for trial, labels in TRIALS.items():
        seal = records[f"{trial}/seal.json"]
        check(sha(seal) == PINS[trial][0], "driver seal")
        s = json.loads(seal)
        check(
            set(s["builds"]) == set(labels)
            and sha(client(trial)) == s["source"]["client.cpp"],
            "client binding",
        )
        check(
            s["headers"]
            == "acf48b12cfc9399dc7251097632dfddb8aaa48792eaa7fe6345fabf06980cbef"
            and "-ffp-contract=off" in s["flags"]
            and "-fno-fast-math" in s["flags"],
            "headers and host recipe",
        )
        for arm in labels:
            raw = records[f"dense-{arm}/build.json"]
            check(sha(raw) == s["builds"][arm], "build pin")
            m = json.loads(raw)
            check(
                m["source"] == REV
                and m["tree"] == TREE
                and m["arm"] == arm
                and m["blob"] == sha(variants[arm])
                and m["handle"] == sha(file("handle.cpp")),
                "build identity",
            )
            folder = "dense29" if arm in TRIALS["d29e1"] else "fold29"
            check(m["inputs"]["generate.py"] == GEN[folder], "generator identity")
            check(
                m["archive"]
                == "b0eac40b9ec4799dbc52f5aae37e5ef886f11e80996270b0ec5c35733b0ed6d6"
                and "code=[sm_89]" in m["recipe"][1]
                and "13.5.37" in m["nvcc"]
                and not re.search("fast.math", m["recipe"][1]),
                "compilation",
            )
            common = (s["rt"], s["cxx"], m["nvcc"], m["gxx"], m["recipe"])
            first = first or common
            check(first == common, "toolchain drift")
            symbol, regs = resource(m)
            info = inspections[arm]
            check(
                info["symbol"] == symbol
                and info["files"] == m["files"]
                and set(info["files"]) == set(info["sass"]) == set(PAYLOADS)
                and set(info["sass"].values()) == {m["sass"]}
                and HEX64.fullmatch(m["sass"])
                and info["bytes"] > 10000
                and info["counts"]["DFMA"] > 0
                and info["counts"]["SHFL"] > 0,
                "SASS sidecar",
            )
            builds[arm] = (regs, m, info)
    check(len({x[1]["sass"] for x in builds.values()}) == 10, "distinct instructions")
    return builds


def cases(group):
    return (
        [(81923, w, 1, k) for w in (8, 48, 240) for k in (0, 3)]
        + [(73728, w, 1, 0) for w in (1, 24)],
        [(131083, 48, 1, k) for k in (1, 2, 5, 4, 13, 8, 6, 7)],
        [(131083, 240, a, k) for a in (2, 5) for k in (0, 3, 10, 1)],
        [(1048583, w, 1, k) for w in (8, 48) for k in (0, 3, 5, 1)],
    )[group]


def controls():
    for k in range(16):
        for arity in (1, 2, 5):
            yield 2, 1019, 7, arity, 96, 256, k
    for n in (
        2,
        3,
        31,
        32,
        33,
        127,
        128,
        129,
        255,
        256,
        257,
        65536,
        73727,
        73728,
        73729,
        131083,
    ):
        yield 2, n, 1, 1, 96, 256, 6
    for b in (2, 4, 12, 31, 48, 64, 96):
        yield 2, 73727, 8, 1, b, 256, 1
        yield 2, 81923, 3, 2, b, 128, 2
    for k in (0, 2, 4, 13, 8, 10):
        for p in (1, 3):
            yield p, 8193, 13, 2, 96, 256, k
    for k in (0, 5, 4, 1, 3, 13, 8, 10, 11):
        yield 2, 73728, 48, 1, 96, 256, k
        yield 2, 131083, 37, 5, 96, 256, k


def envelope(meta, trial, args):
    check(
        set(meta) == {"before", "after", "args", "gate", "seal", "rows"}
        and meta["args"] == args,
        "trial invocation",
    )
    seal, gate = PINS[trial]
    check(
        meta["seal"] == seal and meta["gate"] == (gate if args[0] == "time" else None),
        "receipt parent",
    )
    for label in ("before", "after"):
        fields = meta[label].split(", ")
        check(
            len(fields) == 8
            and fields[:3] == ["NVIDIA GeForce RTX 4060 Laptop GPU", "8.9", "620.70.10"]
            and all(math.isfinite(float(x)) for x in fields[3:]),
            "telemetry",
        )
    rows = meta["rows"].splitlines()
    check(
        rows[:7] == [DEVICE] + [f"arm {i} {a}" for i, a in enumerate(TRIALS[trial])]
        and rows[-1] == "finished",
        "envelope",
    )
    return rows[7:-1]


def gate_rows(rows):
    check(len(rows) == 108, "gate size")
    sampled = endpoints = 0
    worst = 0.0
    for spec, row in zip(controls(), rows, strict=True):
        fields = row.split()
        check(
            len(fields) == 12
            and fields[0] == "gate"
            and tuple(map(int, fields[1:8])) == spec
            and HEX16.fullmatch(fields[-1]),
            "gate coordinates",
        )
        profile, n, w, *_ = spec
        count, binary = map(int, fields[8:10])
        err = float(fields[10])
        want = (w if n <= 4096 else min(w, 3)) if profile == 2 else 0
        check(
            count == want
            and 0 <= binary <= count
            and 0 <= err <= 2e-13
            and (count or err == 0),
            "host oracle",
        )
        sampled += count
        endpoints += binary
        worst = max(worst, err)
    check((sampled, endpoints) == (448, 299), "host sample counts")
    return worst


def batch(rows, group, launch, signatures):
    check(len(rows) == 296, "time size")
    it = iter(rows)
    reverse = -1 if launch & 1 else 1
    out = {}
    order = (0, 1, 5, 2, 4, 3)[::reverse]
    for shape in cases(group)[::reverse]:
        n, w, arity, kind = shape
        reps = 3 if n >= 500000 or w >= 192 else 8
        header = next(it).split()
        check(
            len(header) == 13
            and header[0] == "case"
            and list(map(int, header[1:8])) == [launch, n, w, arity, 96, kind, reps],
            "case coordinates",
        )
        signature = tuple(header[8:])
        check(
            all(HEX16.fullmatch(x) for x in signature)
            and signatures.setdefault(shape, signature) == signature,
            "input or reference drift",
        )
        pairs = set()
        positions = set()
        turns = []
        for t in range(6):
            cycle = {}
            prev = None
            for p, offset in enumerate(order):
                label, turn, pos, a, ms, ns = next(it).split()
                a = int(a)
                check(
                    label == "s"
                    and (int(turn), int(pos), a) == (t, p, (launch + t + offset) % 6),
                    "cycle order",
                )
                dur = float(ms) * 1000 / reps, int(ns) / 1000 / reps
                check(all(math.isfinite(x) and x > 0 for x in dur), "invalid interval")
                if prev is not None:
                    pairs.add((prev, a))
                positions.add((p, a))
                prev = a
                cycle[a] = dur
            turns.append(cycle)
        check(
            len(positions) == 36 and len(pairs) == 30, "position or predecessor balance"
        )
        out[shape] = turns
    return out


def job(job_name, raw, stdout):
    check(
        raw["name"] == job_name
        and raw["rc"] == 0
        and raw["elapsed"] > 0
        and raw["receipt"] == stdout
        and HEX64.fullmatch(raw["log_sha256"]),
        "guard receipt",
    )
    a, b = map(datetime.fromisoformat, (raw["start"], raw["finish"]))
    check(
        a <= b and abs((b - a).total_seconds() - raw["elapsed"]) < 1.001,
        "guard chronology",
    )
    return a, b


def trials(records):
    jobs = json.loads(records["jobs.json"])
    used = set()
    for arm in ARMS:
        key = f"dense-{arm}/build.json"
        job(key, jobs[key], f"sealed {arm} {sha(records[key])}")
        used.add(key)
    rejected = json.loads(records["rejections.json"])
    check(
        rejected
        == {
            "unlinked handle": "61df921ec3ed0815ef21d98c97e89b2879718e4add46e69cc69591f2e98bbf37",
            "unknown fold arm": "8ff61a3b00ac734b0a8406378345876f7d7921c57a511e8985f34fef684714f8",
        },
        "pretrial failures",
    )
    signature = {}
    first_gate = None
    out = {}
    last = None
    for trial in TRIALS:
        data = {s: [None] * 4 for g in range(4) for s in cases(g)}
        for args in [["check", "0", "0"]] + [
            ["time", str(g), str(i)] for g, i in STEPS
        ]:
            gate = args[0] == "check"
            filename = "check.json" if gate else "-".join(args) + ".json"
            key = trial + "/" + filename
            used.add(key)
            raw = records[key]
            rec = json.loads(raw)
            rows = envelope(rec, trial, args)
            stdout = " ".join(
                [trial, filename, sha(raw), str(len(rows)), rec["before"], rec["after"]]
            )
            start, finish = job(key, jobs[key], stdout)
            check(last is None or start >= last, "crossed trial windows")
            last = finish
            if gate:
                check(sha(raw) == PINS[trial][1], "gate pin")
                gate_rows(rows)
                first_gate = first_gate or rows
                check(first_gate == rows, "gate signature drift")
            else:
                g, i = map(int, args[1:])
                for key_shape, cycles in batch(rows, g, i, signature).items():
                    check(data[key_shape][i] is None, "duplicate launch")
                    data[key_shape][i] = cycles
        check(
            len(data) == len(signature) == 32
            and all(all(rows) for rows in data.values()),
            "shape coverage",
        )
        out[trial] = data
    check(set(jobs) == used, "job coverage")
    return out


def shape_name(shape):
    n, w, a, k = shape
    return f"{n}×{w}×{a} {KINDS[k]}"


def paired(launches, axis, b, a):
    """Per-launch medians of SAME-CYCLE baseline / candidate, never across trials."""
    return [median(t[b][axis] / t[a][axis] for t in turns) for turns in launches]


def overall(launches, axis, a):
    return median(median(t[a][axis] for t in turns) for turns in launches)


def metrics(table):
    medians = [median(row) for row in table]
    points = [u for row in table for u in row]
    return (
        sum(u > 1 for u in points),
        sum(min(row) > 1 for row in table),
        sum(max(row) < 1 for row in table),
        sum(min(row) > 1.02 for row in table),
        sum(max(row) < 1 / 1.02 for row in table),
        median(points),
        min(medians),
        max(medians),
    )


def ratio_stats(data, axis, b, a):
    return metrics([paired(launches, axis, b, a) for launches in data.values()])


def ranks(data, axis):
    return {
        s: [median(paired(x, axis, 0, i)) for i in range(6)] for s, x in data.items()
    }


def leaders(row):
    return tuple(i for i, v in enumerate(row) if v == max(row))


def highlights(all_data):
    yield "The table ranks native-relative event ratios by their median over 128 shape–launch pairs in each trial. Wall uses the same pairs. The two counts show how often the arm led all six by event ratio or lost to native in all four launches. The worst case uses the smallest shape median. Native has a ratio of one."
    yield ""
    yield "| Trial | Arm | Event | Wall | Led / 32 | Lost 4/4 | Worst event ratio | Shape |"
    yield "|---|---|---:|---:|---:|---:|---:|---|"
    caution = []
    for trial, data in all_data.items():
        labels = TRIALS[trial]
        event, wall = (ranks(data, axis) for axis in (0, 1))
        stats = [ratio_stats(data, 0, 0, a) for a in range(6)]
        for a in sorted(range(6), key=lambda i: -stats[i][5]):
            low = min(event, key=lambda s: event[s][a])
            first = sum(a in leaders(row) for row in event.values())
            m = ratio_stats(data, 1, 0, a)[5]
            yield f"| {trial} | {labels[a]} | {stats[a][5]:.4f} | {m:.4f} | {first} | {stats[a][2]} | {event[low][a]:.4f} | {shape_name(low) if a else '–'} |"
        flips = sum(leaders(event[s]) != leaders(wall[s]) for s in data)
        fragile = 0
        for s, launches in data.items():
            ratios = [paired(launches, 0, 0, a) for a in range(6)]
            fragile += any(
                leaders([median(r[:i] + r[i + 1 :]) for r in ratios])
                != leaders(event[s])
                for i in range(4)
            )
        caution.append(
            f"For `{trial}`, the leading arm set changed on {flips}/32 shapes when switching to wall time and on {fragile}/32 shapes when omitting at least one possible single launch from the event calculation."
        )
    yield ""
    yield " ".join(caution)
    yield ""
    yield "These direct comparisons use their own within-cycle quotients. The many-class fixtures exercise fallback. A single midpoint can put individual candidates on different paths when their nonfinite X rows differ."
    yield ""
    yield "| Trial | Baseline | Candidate | Fixture | Shapes | Event median | Wall median |"
    yield "|---|---|---|---|---:|---:|---:|"
    for trial, specs in (
        ("d29e1", (("skip", "y_skip"), ("skip", "joint_skip"))),
        (
            "d29f1",
            (
                ("skip", "fold"),
                ("skip", "skip3"),
                ("fold", "fold3"),
                ("fold", "spread"),
            ),
        ),
    ):
        labels = TRIALS[trial]
        for base, arm in specs:
            b, a = labels.index(base), labels.index(arm)
            for kind in (0, 3, 4, 13):
                subset = {s: x for s, x in all_data[trial].items() if s[3] == kind}
                e, w = (ratio_stats(subset, q, b, a)[5] for q in (0, 1))
                yield f"| {trial} | {base} | {arm} | {KINDS[kind]} | {len(subset)} | {e:.4f} | {w:.4f} |"


def detailed(data, labels, axis):
    r = ranks(data, axis)
    yield (
        "| Rows × candidates × arity and fixture | Native µs | "
        + " | ".join(labels[1:])
        + " | Highest ratio |"
    )
    yield "|---|" + "---:|" * 6 + "---|"
    for s, launches in data.items():
        best = "/".join(labels[i] for i, v in enumerate(r[s]) if v == max(r[s]))
        result = " | ".join(f"{v:.4f}" for v in r[s][1:])
        yield f"| {shape_name(s)} | {overall(launches, axis, 0):.3f} | {result} | {best} |"


def statistics(data, labels, axis):
    r = ranks(data, axis)
    yield "| Baseline | Arm | First | Wins / 128 | 4↑ | 4↓ | 4↑ 2% | 4↓ 2% | Median | Min | Max |"
    yield "|---|---|" + "---:|" * 9
    for b in range(5):
        for a in range(b + 1, 6):
            wins, up, down, strong, harm, m, lo, hi = ratio_stats(data, axis, b, a)
            first = sum(row[a] == max(row) for row in r.values()) if b == 0 else "–"
            yield f"| {labels[b]} | {labels[a]} | {first} | {wins} | {up} | {down} | {strong} | {harm} | {m:.4f} | {lo:.4f} | {hi:.4f} |"


def tables(all_data, builds):
    yield "# Paired resident MI96 measurements"
    yield ""
    yield "Every ratio divides baseline time by candidate time in the same trial, shape, launch and cycle. Higher is faster. Each launch contributes the median of six paired ratios. The 128 launch ratios per comparison cover 32 shapes and four launches each. The summary median uses those 128 values. Min and max use 32 shape medians, each taken over four launch ratios."
    yield ""
    yield "Wins count strict improvements. The 4↑ and 4↓ columns count shapes where all four launch medians favor the candidate or baseline. The two sensitivity columns require all four to exceed 1.02 or fall below 1/1.02. These are descriptive checks. First counts highest native-relative shape ratios, including exact ties. Rankings use unrounded values. Direct two-arm comparisons can rank differently because medians of ratios need not be transitive."
    yield ""
    yield "Each detailed row shows the absolute native time in microseconds per invocation, computed as a median over cycles then over launches. The five candidate columns give paired ratios relative to that trial’s native arm. The six cycle positions and adjacent ordered pairs are balanced within each launch. Repetitions inside one timed batch share one measurement."
    yield ""
    for trial, data in all_data.items():
        labels = TRIALS[trial]
        for axis, name in enumerate(("CUDA event", "Synchronized host wall")):
            yield f"## {trial} · {name}"
            yield ""
            yield from statistics(data, labels, axis)
            yield ""
            yield from detailed(data, labels, axis)
            yield ""
    yield "## Build identities"
    yield ""
    yield "Each generated translation unit uses the pinned SW1 source. The mixed MI96 function has 37,940 static shared bytes, zero recorded stack bytes and zero recorded local bytes in every arm. DFMA and SHFL are static opcode counts from disassembly, including paths that may never execute. Each SASS digest covers the complete function-specific cuobjdump text and matched both linked libraries within the arm."
    yield ""
    yield "| Arm | Registers | DFMA | SHFL | Translation unit SHA-256 | SASS SHA-256 |"
    yield "|---|---:|---:|---:|---|---|"
    for arm, (regs, m, info) in builds.items():
        c = info["counts"]
        yield f"| {arm} | {regs} | {c['DFMA']} | {c['SHFL']} | `{m['blob']}` | `{m['sass']}` |"


def as_csv(all_data):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        "trial group rows width arity kind launch cycle position arm reps event_us wall_us paired_native_event paired_native_wall".split()
    )
    for trial, data in all_data.items():
        for s, launches in data.items():
            n, width, arity, kind = s
            g = next(i for i in range(4) if s in cases(i))
            for i, turns in enumerate(launches):
                for turn, cycle in enumerate(turns):
                    for pos, (a, (event, wall)) in enumerate(cycle.items()):
                        w.writerow(
                            [
                                trial,
                                g,
                                n,
                                width,
                                arity,
                                KINDS[kind],
                                i,
                                turn,
                                pos,
                                TRIALS[trial][a],
                                3 if n >= 500000 or width >= 192 else 8,
                                event,
                                wall,
                                cycle[0][0] / event,
                                cycle[0][1] / wall,
                            ]
                        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", type=Path, help="also bind to a local SW1 Git object")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tables", action="store_true")
    mode.add_argument("--csv", action="store_true")
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--record", metavar="KEY")
    mode.add_argument("--source", choices=ARMS)
    mode.add_argument("--client", choices=TRIALS)
    opt = parser.parse_args()
    records = unpack(file("evidence.json.xz"))
    variants = regenerate(records, opt.git)
    builds = seals(records, variants)
    model = runpy.run_path(str(ROOT / "schedule.py"))
    checks = model["check"]()
    all_data = trials(records)
    if opt.tables:
        print("\n".join(tables(all_data, builds)))
    elif opt.csv:
        as_csv(all_data)
    elif opt.list:
        for k, s in sorted(records.items()):
            print(sha(s), k)
    elif opt.record is not None:
        check(opt.record in records, "unknown receipt")
        sys.stdout.buffer.write(records[opt.record].encode())
    elif opt.source:
        sys.stdout.buffer.write(variants[opt.source])
    elif opt.client:
        sys.stdout.buffer.write(client(opt.client))
    else:
        expected_text = ("\n".join(tables(all_data, builds)) + "\n").encode()
        check(file("RESULTS.md") == expected_text, "published tables")
        check(
            "\n".join(highlights(all_data)).encode() in file("README.md"),
            "published ranks",
        )
        print(
            "PASS 10 variants, two trials × 108 gates × six arms, 9,216 timed intervals,",
            checks,
            "support checks, two rounding witnesses",
        )
        for trial, data in all_data.items():
            for axis, name in enumerate(("event", "wall")):
                for a, arm in enumerate(TRIALS[trial][1:], 1):
                    wins, up, down, strong, harm, m, lo, hi = ratio_stats(
                        data, axis, 0, a
                    )
                    print(
                        f"{trial} {name} {arm} {wins}/128 wins, {up}/{down} unanimous, {strong}/{harm} beyond 2%, median {m:.4f}, shape range {lo:.4f}–{hi:.4f}"
                    )


if __name__ == "__main__":
    main()
