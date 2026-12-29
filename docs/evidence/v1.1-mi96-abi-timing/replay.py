"""Offline MI96 timing replay with Python 3.11+. No GPU or private workspace required."""

import argparse
import ast
import gzip
import importlib.util
import io
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = "c7c54c239314110a90b000a3602c4d6eee2b281a74ca5fffa1b586fe3012ebe1"
HEAD = "e2f861ab53633b5b08c43a54c4f6c7c0de9d697b"
TREE = "a53e5e68d8268aa0f4eff22447c3f8660e24b530"
ARCHIVE = "8afdf24d660bfa018d0c33a7e49e1e09692b80ec4984d738597d0c156cbbee57"
GATES = {
    "rocm": (
        "hf96g1",
        "d1d4e953cb520a84701d380a4b2ac5450bfd905c612d0f89369f70d44fa8e265",
    ),
    "cuda": (
        "f96p4",
        "dc03d64b4bdf202bfb651b39d14e19e37a90b3300eb656b804eccc32b7e26594",
    ),
}
STUDIES = {"cuda": "t96p3", "rocm": "t96p2"}
ARMS = {"rocm": ["off", "skip", "fold"], "cuda": ["off", "on"]}
HARDWARE = {
    "rocm": (3, 1150, 8, 71726434, "AMD Radeon 890M Graphics"),
    "cuda": (2, 89, 24, 13050, "NVIDIA GeForce RTX 4060 Laptop GPU"),
}
EXTRA = {"short": (16565207666789859237, 517), "triples": (2254451078549643861, 16236)}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(raw):
    return sha256(raw).hexdigest()


def digest(v):
    return isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) and int(v, 16) != 0


def read(name, pin=None, limit=65536):
    path = ROOT / name
    need(
        path.resolve() == path
        and path.is_relative_to(ROOT)
        and path.is_file()
        and 0 < path.stat().st_size <= limit,
        "file " + name,
    )
    with path.open("rb") as fp:
        raw = fp.read(limit + 1)
    need(len(raw) <= limit and (pin is None or sha(raw) == pin), "seal " + name)
    return raw


def unique(pairs):
    doc = dict(pairs)
    need(len(doc) == len(pairs), "duplicate key")
    return doc


manifest = json.loads(read("manifest.json", MANIFEST), object_pairs_hook=unique)


def load(name):
    read(name + ".py", manifest["reader_modules"][name + ".py"])
    spec = importlib.util.spec_from_file_location("mi96_" + name, ROOT / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f, paired, tables = map(load, ("fixtures", "paired", "tables"))
PHASES = paired.PHASES


def unpack(name, pin, json_pin=None):
    raw = read(name, pin, 2_000_000)
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as file:
        buf = file.read(524289)
    need(
        len(buf) <= 524288 and (json_pin is None or sha(buf) == json_pin),
        "size or raw seal",
    )
    obj = json.loads(buf, object_pairs_hook=unique)
    need(f.encoded(obj) == buf, "canonical JSON")
    return obj


def cases():
    result = {}

    def add(name, n=81923, w=48, y=0, k=1, m=1, b=96, graph=1):
        result[name] = [[2, n, w, y, 0, k, m, b, graph], []]

    add("balanced")
    add("balanced-eager", graph=0)
    add("many", y=3)
    add("interior", y=4)
    add("constant", y=15)
    add("fallback64", b=64)
    add("slots", m=4)
    for name, y in (("three", 4), ("hot", 5), ("rare", 13), ("offcenter", 16)):
        add(name + "-131", 131083, y=y)
    add("large", 1048583, 8)
    add("large-many", 1048583, 8, 3)
    add("short", 1025, 8)
    add("triples", 32768, k=3)
    return result


def layout(dev, phase):
    idx = PHASES.index(phase)
    arms = ARMS[dev]
    configurations = cases()
    names = sorted(configurations, key=lambda k: f.hashobj(["dp29", phase, k]))
    seqs = ["012", "021", "210", "102", "120", "201"]
    hip = dev == "rocm"
    startup = (
        ["012", "120", "210", "102", "021", "201"]
        if hip
        else ["01", "01", "10", "01", "10", "10"]
    )[idx]
    cells = []
    for pos, name in enumerate(names):
        seed = pos + int(phase[-1])
        if hip:
            order = [list(map(int, seqs[(seed + 2 * idx + i) % 6])) for i in range(6)]
        else:
            order = [[(seed + i) & 1, 1 - ((seed + i) & 1)] for i in (0, 1, 1, 0, 0, 1)]
        cells.append([name, configurations[name], order])
    return dict(
        arms=(["off"] * len(arms) if phase in paired.AA else arms),
        startup=list(map(int, startup)),
        cells=cells,
    )


def scripts(m):
    need((m["schema"], m["source"], m["tree"]) == (1, HEAD, TREE), "manifest revision")
    need(
        set(m["builds"]) == set(STUDIES)
        and {dev: cap["tag"] for dev, cap in m["captures"].items()} == STUDIES
        and [r["name"] for r in m["rejected"]] == ["t96p1-rocm-ab0", "t96p2-cuda-aa0"],
        "study coverage",
    )
    need(
        all(digest(v) for v in m["scripts"].values())
        and m["scripts"]["proof_inputs"] == f.hashobj(m["inputs"]),
        "controller inputs",
    )
    for name in ("trial.py", "run.sh", "PROTOCOL.md", "report.py", "selftest.py"):
        raw = read("source/controller/" + name + ".txt")
        restored = raw.replace(b"<HOME_PREFIX>", b"/" + b"home/").replace(
            b"<TEMP_PREFIX>", b"/" + b"tmp/"
        )
        need(sha(restored) == m["scripts"][name], "controller " + name)
    read("checks.py", m["reader_modules"]["checks.py"])
    for r in m["rejected"]:
        need(
            r["samples"] == 0
            and r["rc"] != 0
            and max(r["nvidia_percent"], r["amd_percent"]) > 25
            and digest(r["original_log"]),
            "failed start",
        )
        need(
            all(
                not r["name"].startswith(cap["tag"] + "-" + dev + "-")
                for dev, cap in m["captures"].items()
            ),
            "rejected launch included",
        )


def sources(m, dev, gate):
    cap = m["captures"][dev]
    hw, arch, units, version, label = HARDWARE[dev]
    need(
        gate["device"]
        == cap["device"]
        == dict(
            backend=hw,
            arch=arch,
            units=units,
            driver=version,
            runtime=version,
            device=label,
            warp=32,
            routes=3,
            graph_mode=1,
        ),
        "proof hardware",
    )
    gpu = dev == "cuda"
    name = "pins" if gpu else "builds"
    recs = gate[name]
    need(set(recs) == set(ARMS[dev]) == set(m["builds"][dev]), "build set")
    need(
        (gate["tag"], cap["gate"]) == GATES[dev]
        and gate["source"] == HEAD
        and gate["tree"] == TREE,
        "proof source",
    )
    expected = {
        k: pin["sha256"]
        for k, pin in m["files"].items()
        if k.startswith("src/" + dev + "/") or (not gpu and k.startswith("tests/"))
    }
    need(gate["code"] == expected, "production sources")
    opt = "-DGAFIME_CUDA_LOCAL_MI_FOLD96=" if gpu else "-DGAFIME_ROCM_LOCAL_MI96="
    off = opt + ("OFF" if gpu else "off")
    images = set()
    for arm in ARMS[dev]:
        row, pin = recs[arm], m["builds"][dev][arm]
        flag = opt + (arm.upper() if gpu else arm)
        need(
            row["recipe"].count(flag) == 1
            and [off if x == flag else x for x in row["recipe"]]
            == recs["off"]["recipe"]
            and "-DCMAKE_BUILD_TYPE=Release" in row["recipe"],
            "arm flags",
        )
        kernel = "src/cuda/precision_kernels.cu" if gpu else "src/rocm/kernels.hip"
        need(
            (row["source"], row["tree"], row["archive"], row["arm"], row["kernel"])
            == (HEAD, TREE, ARCHIVE, arm, m["files"][kernel]["blob"]),
            "kernel identity",
        )
        need(
            pin["library"] == row["lib"] == row["files"][f"libgafime_{dev}_v1.so"]
            and row["lib"] not in images
            and row["sha256" if gpu else "manifest"] == pin["receipt"]
            and f.hashobj(row) == pin["data"],
            "build receipt",
        )
        images.add(row["lib"])
        for file, cmd in pin["commands"].items():
            args = cmd.split()
            if arm != "off":
                define = (
                    "-DGAFIME_CUDA_LOCAL_MI_FOLD96=1"
                    if gpu
                    else "-DGAFIME_ROCM_LOCAL_MI96_" + arm.upper() + "=1"
                )
                for extra in (
                    define,
                    "-I<source>/src/" + dev + "/../../tests/gpu/experiments",
                ):
                    need(args.count(extra) == 1, "kernel options")
                    args.remove(extra)
            need(
                args == m["builds"][dev]["off"]["commands"][file].split()
                and "-O3" in args
                and ("sm_89" if gpu else "gfx1150") in cmd,
                "matched commands",
            )
    h = cap["host"]
    base = gate["build" if gpu else "host"]
    originals = base["files" if gpu else "sources"]
    need(
        set(h)
        == {
            "compiler",
            "flags",
            "affinity",
            "boot",
            "scripts",
            "cpu",
            "kernel",
            "files",
        }
        and h["compiler"] == base["compiler"]
        and h["flags"] == (["-pipe"] if gpu else []) + base["flags"]
        and h["affinity"] == [2, 3]
        and h["boot"] == "within-study"
        and h["scripts"] == m["scripts"]
        and h["cpu"]
        and h["kernel"]
        and digest(h["files"]["probe"]),
        "host platform",
    )
    need(set(h["files"]) == set(originals) | {"probe"}, "client inputs")
    for k, v in h["files"].items():
        if k == "probe":
            continue
        if k == "client.cpp":
            read("source/" + dev + ".cpp.txt", v)
        else:
            need(v == originals[k], "shared proof inputs")
            if "src/common/" + k in m["files"]:
                need(v == m["files"]["src/common/" + k]["sha256"], "ABI header")
            else:
                read("source/" + k + ".txt", v)
    if not gpu:
        need(gate["inputs"] == m["inputs"], "gate script provenance")


def numerical(dev, gate):
    proof = gate["proof"]
    need(
        gate["observed"] == dict.fromkeys(ARMS[dev], f.hashobj(proof)), "arm agreement"
    )
    need(
        len(gate["plan"]) == len(proof)
        and set(proof) == {row[0] for row in gate["plan"]},
        "gate coverage",
    )
    errors = []
    prefixes = 0
    snapshots = 0
    for name, spec, _ in gate["plan"]:
        if name in cases():
            need(spec == cases()[name], "case identity")
        f.check_case(name, spec, proof[name])
        metrics = spec[0][6]
        for row in proof[name]:
            if row is True:
                continue
            if "score" in row:
                snapshots += 1
                for j, *_, ref in row["hist"]:
                    v, target = f.values(
                        [row["score"][j * metrics + int(metrics == 4)], ref], 2
                    )
                    errors.append(abs(v - target))
            else:
                for trial in row["trials"]:
                    need(("draws" in trial) == (dev == "rocm"), "gathered words")
                prefixes += 6
    need(set(cases()) - set(EXTRA) <= set(proof), "covered cells")
    want = (47, 116, 614, 78) if dev == "cuda" else (56, 127, 667, 138)
    need((len(proof), snapshots, len(errors), prefixes) == want, "numerical coverage")
    if dev == "rocm":
        for i in range(4):
            for j in (0, 1):
                pair = proof[f"hip-{i}-{j}"]
                own = pair[0]["score"][0]
                alt = proof[f"hip-{i}-{1 - j}"][0]["score"][0]
                need(
                    pair[1]["trials"][1]["draws"] == [own, alt, own],
                    "exchange identity",
                )
    return dict(
        cases=len(proof),
        snapshots=snapshots,
        oracle_terms=len(errors),
        max_abs=max(errors),
        prefixes=prefixes,
    )


def telemetry(point):
    need(
        set(point) == {"host", "kfd", "cuda", "amd_bytes"}
        and point["kfd"] == point["cuda"] == 0,
        "external client",
    )
    need(
        len(point["host"]) == 4
        and len(point["amd_bytes"]) == 2
        and point["host"][3] <= 100
        and all(
            type(v) is int and v >= 0
            for v in [*point["host"], *point["amd_bytes"], point["cuda"], point["kfd"]]
        ),
        "sensors",
    )


def extra(name, spec, proof):
    f.check_case(name, spec, proof)
    y, zeros = EXTRA[name]
    row = proof[0]
    need(
        set(row) == {"x", "y", "rows", "first", "replay", "hist", "score"}
        and row["y"] == y
        and type(row["x"]) is int
        and 0 < row["x"] < 2**64,
        "extra inputs",
    )
    for _, n, x_count, y_count, lo, mid, hi, _ in row["hist"]:
        need(
            n == spec[0][1] == lo + hi
            and lo == zeros
            and mid == 0
            and y_count == 2
            and x_count > 2,
            "extra binary histogram",
        )


def phase_check(m, dev, gate, phase, doc):
    c = m["captures"][dev]
    n = len(ARMS[dev])
    schedule = layout(dev, phase)
    need(
        set(doc)
        == {
            "version",
            "tag",
            "backend",
            "phase",
            "source",
            "tree",
            "pins",
            "device",
            "gate",
            "plan",
            "utc",
            "runs",
            "mapped",
            "context",
            "build",
            "elapsed_ns",
        }
        and doc["version"] == 1
        and doc["phase"] == phase
        and doc["backend"] == dev
        and doc["tag"] == c["tag"]
        and doc["plan"] == schedule
        and set(doc["runs"]) == set(cases()),
        "phase assignment",
    )
    need(
        doc["build"] == c["host"]
        and doc["source"] == HEAD
        and doc["tree"] == TREE
        and doc["device"] == gate["device"]
        and doc["gate"] == GATES[dev][1],
        "phase identities",
    )
    receipt = m["builds"][dev]
    need(
        doc["pins"] == {k: v["receipt"] for k, v in receipt.items()}
        and doc["mapped"]
        == [
            [receipt[arm]["library"], f.hashobj(gate["device"])]
            for arm in schedule["arms"]
        ],
        "assigned DSO and device",
    )
    need(len(doc["context"]) == 2, "phase endpoints")
    for ctx in doc["context"]:
        telemetry(ctx)
    duration = 0
    for key, spec, orders in schedule["cells"]:
        cell = doc["runs"][key]
        need(
            set(cell) == {"before", "after", "blocks", "proof", "layout"}, "cell fields"
        )
        if key in EXTRA:
            extra(key, spec, cell["proof"])
        else:
            need(cell["proof"] == f.hashobj(gate["proof"][key]), "numerical identity")
        telemetry(cell["before"])
        telemetry(cell["after"])
        need(len(cell["layout"]) == n and len(cell["blocks"]) == 6, "coverage")
        for row in cell["layout"]:
            need(
                len(row) == 8
                and type(row[0]) is int
                and row[0] > 0
                and all(type(v) is int and 0 <= v < 4096 for v in row[1:]),
                "host residue",
            )
        need(len({row[0] for row in cell["layout"]}) == 1, "arm ABI peak difference")
        for order, (seq, elapsed, *workers) in zip(orders, cell["blocks"], strict=True):
            need(seq == order and len(workers) == n, "worker order")
            timed = 0
            for calls, stats in workers:
                need(
                    len(calls) == 9
                    and all(
                        type(v) is int and 0 < v < 10**10
                        for w, c in calls
                        for v in (w, c)
                    ),
                    "per-call timing",
                )
                need(
                    len(stats) == 9
                    and all(type(v) is int and v >= 0 for v in stats)
                    and stats[0] in (2, 3)
                    and stats[1] in (2, 3)
                    and stats[-1] > 0,
                    "process counters",
                )
                timed += sum(w for w, c in calls)
            need(type(elapsed) is int and timed <= elapsed < 80 * 10**9, "block clock")
            duration += elapsed
    need(
        type(doc["elapsed_ns"]) is int and duration < doc["elapsed_ns"] <= 80 * 10**9,
        "phase clock",
    )


def utc(text):
    t = datetime.fromisoformat(text)
    need(t.tzinfo == timezone.utc, "UTC timestamp")
    return t


def envelope(dev, phase, doc, pin, raw):
    lines = raw.decode().splitlines()
    tag = doc["tag"]
    name = "-".join((tag, dev, phase))
    progress = [phase + " " + k for k, _, _ in doc["plan"]["cells"]]
    final = " ".join(
        map(
            str,
            [
                "T96",
                tag,
                dev,
                phase,
                len(progress),
                pin["original_size"],
                pin["original_gzip"],
                pin["original_json"],
                doc["elapsed_ns"],
            ],
        )
    )
    i = len(lines) - len(progress) - 3
    need(0 <= i <= 6 and lines[i + 1 : -1] == progress + [final], "guard transcript")
    for line in lines[:i]:
        q = ast.literal_eval(line)
        need(
            q["event"] == "settle-amd"
            and q["name"] == name
            and int(q["amd_busy"]) > 25,
            "AMD settle",
        )
    left, right = map(ast.literal_eval, (lines[i], lines[-1]))
    need(
        left["name"] == right["name"] == name
        and left["event"] == "start"
        and right["event"] == "finish"
        and right["rc"] == 0
        and right["reason"] is None,
        "guard status",
    )
    need(
        left["peak"] == 0.01
        and left["mem"] == 3.8
        and left["free"] - left["peak"] > left["soft"] + 1
        and left["ram"] - left["mem"] >= 3
        and float(left["psi"].split("=")[1]) < 2,
        "start budget",
    )
    need(
        left["soft"] == right["soft"]
        and right["mindisk"] > right["soft"]
        and right["minram"] >= 2
        and right["swap"] <= left["swap"] + 1,
        "finish budget",
    )
    for row, limit in ((left, 25), (right, 100)):
        need(
            row["compute"] == []
            and 0 <= int(row["cuda"].split(",")[0]) <= limit
            and 0 <= int(row["amd_busy"]) <= limit,
            "GPU pressure",
        )
    start, finish, stamp = map(utc, (left["ts"], right["ts"], doc["utc"]))
    end = stamp + timedelta(microseconds=doc["elapsed_ns"] // 1000)
    need(
        start <= stamp < end < finish + timedelta(seconds=1)
        and abs((finish - start).total_seconds() - right["elapsed"]) <= 1.01
        and doc["elapsed_ns"] / 1e9 <= right["elapsed"] + 0.001 <= 80.001,
        "guard clock",
    )
    return dict(
        start=left["ts"],
        end=right["ts"],
        elapsed=right["elapsed"],
        min_free=right["mindisk"],
        min_ram=right["minram"],
        cuda=[left["cuda"], right["cuda"]],
        amd_busy=[left["amd_busy"], right["amd_busy"]],
        sha256=pin["original_gzip"],
        raw_sha256=pin["original_json"],
        size=pin["original_size"],
        log=sha(raw),
    ), [left["swap"], right["swap"]]


def chain(dev, data, gate):
    need(tuple(data) == PHASES, "exact phase order")
    latest = utc(gate["utc"])
    entries, estimates, proven = {}, {}, {}
    for phase, doc in data.items():
        stamp = utc(doc["utc"])
        need(stamp >= latest, "overlap or stale phase")
        latest = stamp + timedelta(microseconds=doc["elapsed_ns"] // 1000)
        for name, cell in doc["runs"].items():
            need(
                proven.setdefault(name, cell["proof"]) == cell["proof"], "changed proof"
            )
            for arm, placement in zip(doc["plan"]["arms"], cell["layout"], strict=True):
                need(
                    entries.setdefault(arm, placement[1]) == placement[1],
                    "DSO placement drift",
                )
                need(
                    estimates.setdefault(name, placement[0]) == placement[0],
                    "ABI estimate drift",
                )
    need(set(entries) == set(ARMS[dev]), "arm coverage")
    return entries


def load_capture(m, dev):
    cap = m["captures"][dev]
    gate = unpack(dev + "/gate.json.gz", GATES[dev][1])
    sources(m, dev, gate)
    coverage = numerical(dev, gate)
    need(
        set(cap["phases"]) == set(PHASES)
        and f.hashobj([layout(dev, p) for p in PHASES]) == cap["plan"],
        "complete predeclared design",
    )
    data, logs, pressure = {}, {}, {}
    for phase in PHASES:
        pin = cap["phases"][phase]
        doc = unpack(f"{dev}/{phase}.json.gz", pin["gzip"], pin["json"])
        phase_check(m, dev, gate, phase, doc)
        raw = read(f"{dev}/{phase}.txt", pin["guard"])
        logs[phase], pressure[phase] = envelope(dev, phase, doc, pin, raw)
        data[phase] = doc
    slots = chain(dev, data, gate)
    report = paired.report(data, ARMS[dev], logs, slots)
    need(report["calls"] == 4860 * len(ARMS[dev]), "complete sample count")
    need(f.hashobj(report) == cap["public_report"], "reconstructed report differs")
    need(
        digest(cap["original_report"])
        and sha(tables.readout(report, cap["original_report"], cases()).encode())
        == cap["original_readout"],
        "historical readout",
    )
    return report, pressure, coverage


def git_check(repo, m):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, *args],
            env={
                **os.environ,
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_ALLOW_PROTOCOL": "",
            },
            timeout=10,
        )

    def identity(ref):
        return git("rev-parse", "--verify", ref).decode().strip()

    need(
        identity(HEAD + "^{commit}") == HEAD and identity(HEAD + "^{tree}") == TREE,
        "historical Git identity",
    )
    for filename, proof in m["files"].items():
        ref = HEAD + ":" + filename
        need(
            identity(ref) == proof["blob"]
            and sha(git("cat-file", "blob", ref)) == proof["sha256"],
            "historical Git file " + filename,
        )


def replay(m):
    scripts(m)
    reports, pressure, coverage = {}, {}, {}
    for dev in sorted(m["captures"]):
        reports[dev], pressure[dev], coverage[dev] = load_capture(m, dev)
    return reports, pressure, coverage


def schedule(dev, phase):
    need(dev in manifest["captures"] and phase in PHASES, "measured launch")
    plan = layout(dev, phase)
    for i in plan["startup"]:
        yield i, "start", plan["arms"][i]
    for name, (cfg, actions), orders in plan["cells"]:
        need(not actions, "resident workload")
        for i in orders[0]:
            yield i, "send", "warm " + " ".join(map(str, cfg))
        for sequence in orders:
            for i in sequence:
                yield i, "send", "time"
        for i in range(len(plan["arms"])):
            yield i, "send", "placement"
            yield i, "send", "end"
    for i in plan["startup"]:
        yield i, "stop", "quit"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--git", type=Path, help="also verify measured sources using a local Git clone"
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--json", action="store_true", help="print the full reconstructed results"
    )
    group.add_argument(
        "--tables", action="store_true", help="regenerate results as Markdown on stdout"
    )
    group.add_argument(
        "--readout", choices=STUDIES, help="reconstruct one historical console report"
    )
    group.add_argument(
        "--schedule",
        nargs=2,
        metavar=("BACKEND", "PHASE"),
        help="print the client command sequence, no execution",
    )
    args = ap.parse_args()
    report, pressure, coverage = replay(manifest)
    if args.git:
        git_check(args.git, manifest)
    rendered = tables.table(report, pressure)
    if args.tables:
        print(rendered, end="")
        return
    need(read("RESULTS.md", limit=262144) == rendered.encode(), "published tables")
    if args.readout:
        dev = args.readout
        seal = manifest["captures"][dev]["original_report"]
        print(tables.readout(report[dev], seal, cases()), end="")
        return
    if args.schedule:
        for event in schedule(*args.schedule):
            print(*event, sep="\t")
        return
    if args.json:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
        return
    for dev, rep in report.items():
        print(dev, rep["tag"], rep["calls"], "calls,", f.hashobj(rep))
        print("Prior numerical checks", json.dumps(coverage[dev], sort_keys=True))
        for pair, cells in rep["comparisons"].items():
            print(
                pair,
                *(
                    k + "=" + str(sum(row["screen"] == k for row in cells.values()))
                    for k in ("gain", "loss", "inconclusive")
                ),
                "tail alerts",
                sorted(key for key, row in cells.items() if row["adverse"]),
            )
    if args.git:
        print("Verified historical source blobs.")
    print("Offline replay only. No hardware execution.")


if __name__ == "__main__":
    main()
