"""Independent, offline replay. Optional Git checks read only local objects."""

import argparse
import base64
from datetime import datetime, timedelta
import gzip
import hashlib
import io
import json
import lzma
import math
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
render = runpy.run_path(str(ROOT / "tables.py"))["render"]

PIN = "cecc8ca507d4791e8393f6b5f727229bf9257a30e2692afada50be081a858fa3"
FIRST, REPEAT = "sw29a", "sw29b"
BACKENDS = ("cuda", "rocm")
TRIALS = ("ab0", "aa0", "ab1", "ab2", "aa1", "ab3")
MAX = (1 << 64) - 1
SMALL_REPEAT = ("complete", "wide", "explicit", "narrow")


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def stamp(data):
    return sha(encode(data))


def canonical(raw):
    out = json.loads(raw)
    need(encode(out) == raw, "canonical bytes")
    return out


def file(path, expected, limit=120_000):
    f = ROOT / path
    need(f.is_file() and not f.is_symlink() and f.stat().st_size <= limit, "file scope")
    data = f.read_bytes()
    need(sha(data) == expected, "file checksum")
    return data


def pins():
    doc = json.loads(file("manifest.json", PIN))
    file(FIRST + "/probe.cpp.txt", doc["probe_source"])
    file(REPEAT + "/PROTOCOL.md", doc["protocol"])
    return doc


def unpack(stage, pin):
    expected = pin["studies"][stage]
    raw = file(stage + "/samples.json.xz", expected["archive"])
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=16 << 20)
    content = decoder.decompress(raw, max_length=256 << 10)
    need(
        len(raw) == expected["bytes"] and decoder.eof and not decoder.unused_data,
        "archive bounds",
    )
    archive = canonical(content)
    seals = archive["checksums"]
    need(sha(encode(seals) + b"\n") == expected["checksums"], "guard record hash")
    need(
        set(archive) == {"checksums", "raw"}
        and set(archive["raw"]) == set(seals) == set(BACKENDS),
        "devices",
    )
    total = count = 0
    study = {}
    for be, entries in archive["raw"].items():
        want = set(TRIALS) | ({"gate"} if stage == FIRST else set())
        need(set(entries) == set(seals[be]) == want, "phase membership")
        study[be] = {}
        for phase, data in entries.items():
            packed = base64.b64decode(data, validate=True)
            need(
                0 < len(packed) <= 32768 and sha(packed) == seals[be][phase]["sha256"],
                "trial checksum",
            )
            with gzip.GzipFile(fileobj=io.BytesIO(packed)) as f:
                inner = f.read((256 << 10) + 1)
            need(len(inner) <= 256 << 10, "trial size")
            study[be][phase] = canonical(inner)
            total += len(packed)
            count += 1
    need(total == expected["raw_bytes"] and count == expected["n"], "trial inventory")
    return study, seals


def verify_git(repo, pin):
    env = dict(
        os.environ,
        GIT_NO_LAZY_FETCH="1",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_OPTIONAL_LOCKS="0",
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], env=env)

    candidate = pin["candidate"]
    for be in BACKENDS:
        old = pin["baselines"][be]
        for ref in (old, candidate):
            tree = git("rev-parse", ref + "^{tree}").decode().strip()
            need(tree == pin["native"][be][ref][0], "source tree")
        changes = (
            git(
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--name-only",
                old,
                candidate,
                "--",
                "src/common",
                "src/" + be,
                "cmake",
                "CMakeLists.txt",
            )
            .decode()
            .splitlines()
        )
        launcher = (
            "src/cuda/precision_launcher.cu"
            if be == "cuda"
            else "src/rocm/launcher.hip"
        )
        need(
            changes == ["src/common/gpu_abi_impl.hpp", launcher], "native source scope"
        )
    for name, digest in pin["headers"].items():
        need(
            sha(git("show", candidate + ":src/common/" + name)) == digest,
            "client header",
        )


def layout(stage, be, phase):
    gate = phase == "gate"
    shapes = {}

    def add(label, n, w, count, kind, op=0, seed=201, reps=3):
        key = (
            label
            + ("-graph" if graph else "")
            + ("-", "-fp32", "-mixed", "-fp64")[profile]
        )
        calls = 0 if gate else 9 if stage == REPEAT else reps
        shapes[key] = [profile, n, w, count, graph, kind, op, seed, calls]

    for graph in range(2 if be == "cuda" else 1):
        for profile in (1, 2, 3):
            add("narrow", 65537, 3, 7, 0, seed=MAX)
            if gate:
                add("tie", 256, 3, 3, 1)
                add("singleton", 1, 2, 3, 4, seed=0)
                add("nonfinite", 67, 3, 5, 3, seed=MAX - 1)
                add("mixedfamily", 257, 5, 5, 2, seed=1 << 63)
        profile = 2
        add("wide", 65537, 8, 3, 2, reps=2)
        add("complete", 65537, 8, 3, 2, op=2, reps=2)
        add("short", 1025, 2, 5, 0, reps=7)
        add("long", 131077, 2, 5, 0, reps=2)
        add("explicit", 131077, 2, 5, 0, op=1, reps=2)
        add("minority", 65539, 3, 5, 5)
    if stage == REPEAT:
        extra = (
            ("complete-graph", "long-graph", "minority-graph")
            if be == "cuda"
            else ("long", "minority")
        )
        shapes = {x + "-mixed": shapes[x + "-mixed"] for x in SMALL_REPEAT + extra}
    seed = "sw29" if stage == FIRST else REPEAT
    keys = sorted(shapes, key=lambda x: sha(f"{seed}/{be}/{phase}/{x}".encode()))
    out = []
    for index, name in enumerate(keys):
        first = (index + (0 if gate else int(phase[-1]))) % 2
        order = [] if gate else [first, 1 - first, 1 - first, first, first, 1 - first]
        out.append([name, dict(case=shapes[name], start=first, order=order)])
    return out


def fnv(raw):
    h = 0xCBF29CE484222325
    for byte in raw:
        h = ((h ^ byte) * 0x100000001B3) & MAX
    return h


def small_inputs(proof, case):
    p, n, w, count, graph, mode, op, seed, reps = case
    # Regenerate all small row schedules without calling C++ or the change.
    orders = []
    for draw in range(count):
        state = (seed ^ 0xA5A5A5A59E3779B9 ^ (draw * 0xD1B54A32D192ED03)) & MAX
        permutation = list(range(n))
        for last in range(n - 1, 0, -1):
            state = (state + 0x9E3779B97F4A7C15) & MAX
            x = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MAX
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MAX
            j = (x ^ (x >> 31)) % (last + 1)
            permutation[last], permutation[j] = permutation[j], permutation[last]
        orders.append(permutation)
    raw = b"".join(struct.pack(f"<{n}Q", *o) for o in orders)
    need(fnv(raw) == proof["input"][2], "shuffle sequence")
    if mode == 1:
        y = [1.0 if i % 2 else -0.0 for i in range(n)]
        x = [v for i in range(n) for v in (y[i], 0.0, y[orders[0][i]])]
        fmt = "d" if p == 3 else "f"
        need(
            [fnv(struct.pack(f"<{len(v)}{fmt}", *v)) for v in (x, y)]
            == proof["input"][:2],
            "tie inputs",
        )
        # Balanced binary labels. Full agreement and full disagreement are
        # both perfect associations. Only unselected column 2 ties, on draw 0.
        hits = [
            [sum(y[j] == x[i * w + c] for i, j in enumerate(o)) for c in range(w)]
            for o in orders
        ]
        winners = [[i for i, z in enumerate(row) if z in (0, n)] for row in hits]
        need(winners == [[2], [], []], "hidden column")


def as_values(bits, p):
    size = 4 if p == 1 else 8
    need(all(type(v) is int and 0 <= v < 1 << (size * 8) for v in bits), "IEEE words")
    values = [
        struct.unpack("<f" if p == 1 else "<d", v.to_bytes(size, "little"))[0]
        for v in bits
    ]
    need(all(math.isfinite(x) for x in values), "score domain")
    return values


def checked_proof(pr, case):
    p, n, w, draws, graph, mode, op, seed, reps = case
    rows = w * (w + 1) // 2 if mode == 2 else w
    selected = 2 if mode == 1 else rows
    metrics = [1, 4, 3] if mode == 2 else [1] if mode == 0 else [3]
    m = len(metrics)
    need(
        pr["metrics"] == metrics and pr["rows"] == rows and pr["selected"] == selected,
        "maxT family",
    )
    need(
        pr["prefixes"] == draws and pr["rejections"] == 2 and pr["obs_replay"] == graph,
        "proof coverage",
    )
    need(
        len(pr["input"]) == 3
        and all(type(x) is int and 0 < x <= MAX for x in pr["input"]),
        "input digests",
    )
    if n <= 257:
        small_inputs(pr, case)
    obs = as_values(pr["obs"], p)
    need(len(obs) == rows * m, "observed family")
    for prefix in ("", "other_"):
        if prefix and mode not in (1, 2):
            need(pr["other_max"] == pr["other_p"] == [], "gather scope")
            continue
        peak = as_values(pr[prefix + "max"], p)
        need(len(peak) == m * draws, "null family")
        words = []
        for j, score in enumerate(obs[: selected * m]):
            threshold = abs(score) if metrics[j % m] == 1 else score
            hits = sum(v >= threshold for v in peak[j % m :: m])
            value = struct.pack("<f" if p == 1 else "<d", (hits + 1) / (draws + 1))
            words.append(int.from_bytes(value, "little"))
        need(pr[prefix + "p"] == words, "inclusive corrected maxT")
    if mode == 1:
        need(
            pr["obs"][0] == pr["max"][0]
            and pr["max"][0] > max(pr["max"][1:])
            and as_values(pr["p"], p) == [0.5, 1.0]
            and as_values(pr["other_p"], p) == [0.25, 1.0],
            "tie and repeated rows",
        )
    if mode == 4:
        need(all(x == 1 for x in as_values(pr["p"], p)), "one sample")
    if mode == 2:
        need(as_values(pr["p"][m : 2 * m], p) == [1.0] * m, "zero axis")
    if mode == 0 and w == 3:
        need(obs[2] < -0.95 and as_values(pr["p"], p)[2] == 0.125, "signed extremeness")


def build(gate, pin, be):
    cfg = gate["build"]
    need(
        stamp(cfg) == pin["probe_build"]
        and cfg["headers"] == pin["headers"]
        and cfg["scripts"]["probe.cpp"] == pin["probe_source"],
        "probe provenance",
    )
    sources = gate["payloads"]
    baseline = pin["baselines"][be]
    current = pin["candidate"]
    need(set(sources) == {baseline, current}, "source pair")
    for ref, payload in sources.items():
        need(
            payload["pins"] == pin["native"][be][ref] and payload["size"] > 0,
            "payload pins",
        )
        files = payload["files"]
        manifest = "".join(
            f"{value}  {name}\n" for name, value in sorted(files.items())
        ).encode()
        need(
            sha(manifest) == payload["pins"][2]
            and files["libgafime_" + be + "_v1.so"] == payload["pins"][3],
            "GQ checksum list",
        )
    for key in ("args", "tools", "symbols"):
        need(sources[current][key] == sources[baseline][key], "build match")


def trial(stage, be, phase, doc, gate, guard, pin):
    first = stage == FIRST
    need(
        (doc["tag"], doc["device"], doc["phase"], doc["schema"])
        == (stage, be, phase, 1 if first else 2),
        "identity",
    )
    a = pin["baselines"][be]
    need(
        doc["arms"] == [a, a if phase.startswith("aa") else pin["candidate"]],
        "arm order",
    )
    need(doc["hardware"] == pin["hardware"][be], "hardware")
    if first:
        need(
            doc["build"] == gate["build"] and doc["payloads"] == gate["payloads"],
            "build drift",
        )
    else:
        need(
            stamp(doc["source"]) == pin["followup"]
            and doc["source"]["PROTOCOL.md"] == pin["protocol"],
            "follow-up protocol",
        )
    start = datetime.fromisoformat(doc["utc"])
    before = datetime.fromisoformat(guard["started"])
    finish = datetime.fromisoformat(guard["finished"]) + timedelta(seconds=1)
    end = start + timedelta(microseconds=doc["elapsed_ns"] // 1000)
    need(
        before <= start < end < finish
        and guard["elapsed_s"] + 0.002 >= doc["elapsed_ns"] / 1e9,
        "guard window",
    )
    need(
        guard["foreground_compute"] == 0
        and guard["min_free_gib"] > 140.518
        and guard["min_ram_gib"] >= 2,
        "guard boundary",
    )
    if be == "rocm":
        need(0 <= int(guard["device_before"]) <= 25, "AMD start")
    plan = layout(stage, be, phase)
    need(
        doc["schedule"] == plan and set(doc["proof"]) == set(dict(plan)),
        "fixed schedule",
    )
    if phase == "gate":
        need(doc["gate_sha256"] is None and doc["runs"] == {}, "untimed gate")
        for name, spec in plan:
            checked_proof(doc["proof"][name], spec["case"])
        for name, proof in doc["proof"].items():
            twin = (
                name.replace("-graph", "")
                .replace("complete-", "wide-")
                .replace("explicit-", "long-")
            )
            other = doc["proof"][twin]
            need(
                proof == dict(other, obs_replay=proof["obs_replay"]),
                "graph and call boundary",
            )
        return start, end
    need(doc["gate_sha256"] == stamp(gate), "gate identity")
    need(set(doc["runs"]) == set(doc["proof"]), "timed cells")
    duration = 0
    for name, spec in plan:
        target = {
            k: v
            for k, v in gate["proof"][name].items()
            if k not in ("prefixes", "rejections")
        }
        need(doc["proof"][name] == stamp(target), "timed preflight")
        paired = doc["runs"][name]
        need(len(paired) == 6, "round count")
        for expected, (lead, elapsed, x, y) in zip(spec["order"], paired, strict=True):
            need(
                lead == expected and len(x) == len(y) == spec["case"][-1],
                "paired block",
            )
            need(
                all(
                    type(z) is int and 0 < z < 20_000_000_000
                    for wall, cpu in x + y
                    for z in (wall, cpu)
                ),
                "clock samples",
            )
            need(
                type(elapsed) is int and elapsed >= sum(w for w, c in x + y),
                "paired clock",
            )
            duration += elapsed
    need(0 < duration < doc["elapsed_ns"] < 120_000_000_000, "phase clock")
    return start, end


def verify(records, seals, pin):
    visits = []
    for be in BACKENDS:
        gate = records[FIRST][be]["gate"]
        build(gate, pin, be)
        for stage, study in records.items():
            for phase, doc in study[be].items():
                start, end = trial(
                    stage, be, phase, doc, gate, seals[stage][be][phase], pin
                )
                visits.append((start, end, stage))
                need(doc["utc"] >= gate["utc"], "trial before gate")
    visits.sort()
    need(
        all(x[1] <= y[0] and x[2] <= y[2] for x, y in zip(visits, visits[1:])),
        "phase order",
    )
    a, b = [records[FIRST][be]["gate"]["proof"] for be in BACKENDS]
    for key, proof in b.items():
        need(a[key]["input"] == proof["input"], "cross-device stimulus")
    fields = ("obs", "max", "p", "other_max", "other_p")
    diff = {
        key: [
            (x, y)
            for name in b
            for x, y in zip(a[name][key], b[name][key], strict=True)
        ]
        for key in fields
    }
    return {key: (sum(x != y for x, y in v), len(v)) for key, v in diff.items()}


def read():
    pin = pins()
    records = {}
    guards = {}
    for stage in (FIRST, REPEAT):
        records[stage], guards[stage] = unpack(stage, pin)
    return records, guards, pin


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo",
        type=Path,
        help="also check commits, native diff and ABI headers against an existing local Git clone",
    )
    ap.add_argument(
        "--table",
        action="store_true",
        help="write the recomputed report to stdout instead of comparing",
    )
    args = ap.parse_args()
    records, guards, pin = read()
    differences = verify(records, guards, pin)
    if args.repo:
        verify_git(args.repo, pin)
    report = render(records, differences)
    if args.table:
        sys.stdout.buffer.write(report.encode("utf8"))
        return
    need(
        (ROOT / "RESULTS.md").read_bytes() == report.encode("utf8"), "published results"
    )
    print(
        "Verified 26 receipts, 63 gate cases, 27 initial and 13 follow-up timed cells."
    )
    print("Published report SHA-256", sha(report.encode()))
    if args.repo:
        print("Verified native source trees, changed paths and ABI headers.")
    print("Offline replay only. No native execution or new measurements.")


if __name__ == "__main__":
    main()
