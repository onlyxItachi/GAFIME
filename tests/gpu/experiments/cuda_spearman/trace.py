"""Inspect the linked Spearman experiment, including CUDA graph replay.

The SQLite reader is offline, expects the local Nsight Systems schema and
uses no timing fields except to order observations. Records are device
executions. Capturing a kernel is not proof of its execution.
"""

import argparse
import json
import sqlite3
import lzma
from collections import Counter
from contextlib import closing
from hashlib import sha256
from pathlib import Path

PUBLISHED = "915c7a4e9ad6d6639ad58fe3528fcc34c21b58f5beb662b28de9c0c0202611c8"
GROUPS = ("short", "full", "public", "ordinary", "generated", "controls")
LIBS = ("stock", "scan", "base", "sparse", "joint")
PROFILES = ("stock", "joint")
TYPED = ("short", "full")
ABI = "75970201408599a39976c487157a5e5318a1a642a238cc66d25cb55753c45460"
WHEEL = "e9dbf5c518d6a210182e62d104829ca4528b76ef485d56b563473d898eadd36f"
DRIVER = "3c0c29067e65d93a14b5fb83dd98dcfaaff4d5fcffb7b4c1718290dfc7fc2744"
HELPER = "9fd1c3f0dce220489a24bccb164aef6893fb5c44bc6bd45e72e8149620dfc541"


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)


def inspect(path):
    url = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(url, uri=True)) as db:
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA query_only=ON")
        return project(db)


def project(db):
    captures = launches = 0
    graph_launches = []
    for cid, name, status in db.execute("""
        SELECT r.correlationId, s.value, r.returnValue FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id = r.nameId WHERE s.value LIKE 'cudaGraphLaunch%'
           OR s.value LIKE 'cudaStreamBeginCapture%' ORDER BY r.start
    """):
        need(status == 0, (name, status))
        if name.startswith("cudaGraphLaunch"):
            launches += 1
            graph_launches.append(cid)
        else:
            captures += 1
    need(len(set(graph_launches)) == launches, "runtime ids")
    catalog = {}
    graph_keys = {}
    nodes = {}
    events = []
    for (
        cid,
        graph,
        node,
        short,
        signature,
        gx,
        gy,
        gz,
        tx,
        ty,
        tz,
        registers,
        static,
        dynamic,
    ) in db.execute("""
        SELECT k.correlationId, k.graphId, k.graphNodeId, s.value, d.value,
        k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
        k.registersPerThread,k.staticSharedMemory,k.dynamicSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName=s.id JOIN StringIds d ON k.demangledName=d.id
        ORDER BY k.start,k.end
    """):
        key = digest(signature.encode())
        definition = [short, signature, [tx, ty, tz], registers, static, dynamic]
        need(catalog.setdefault(key, definition) == definition, "variable resources")
        gr = occurrence = 0
        if graph:
            need(cid in graph_launches and node >> 32 == graph, "unbound graph kernel")
            occurrence = graph_launches.index(cid) + 1
            gr = graph_keys.setdefault(graph, len(graph_keys) + 1)
            nodes.setdefault(cid, []).append((gr, node & 0xFFFFFFFF))
        else:
            need(not node and cid not in graph_launches, "misattributed graph kernel")
        events.append([key, gx, gy, gz, gr, occurrence])
    need(
        len(events)
        == db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0],
        "lost kernels",
    )
    need(list(nodes) == graph_launches, "missing graph replay")
    for group in nodes.values():
        need(len(set(group)) == len(group), "duplicate graph node")
    return dict(
        catalog=catalog,
        events=events,
        captures=captures,
        launches=launches,
        graphs=len(graph_keys),
    )


# Expected executions for this pinned driver and Python probe, including the
# overlapping short diagnostic prefixes. Tuple order is
# kernels, graph launches, captures, mixed cached A, direct, Y prep,
# replacements, graph replacements, sum of grid widths replaced.
EXPECTED = {
    "short": (38, 8, 7, 17, 6, 3, 17, 13, 40),
    "full": (137, 20, 16, 35, 22, 16, 31, 16, 152),
    "public": (6, 0, 0, 2, 0, 1, 2, 0, 8),
    "ordinary": (165, 15, 9, 60, 0, 27, 60, 20, 600),
    "generated": (133, 10, 6, 21, 15, 17, 21, 5, 62),
    "controls": (480, 55, 31, 39, 96, 42, 9, 3, 18),
}
RADIX = "eaf3fb0c391fa8ea2a01c7297194fd8ccf801498c4f14286ede1d68fcafe2b93"
CACHED = "18531cd348d2a0ad3b7381bc4c4eee15698b7cb616fc4e478ffa3cf6ed32b413"
DIRECT = "c03825c30f5946122fbe71c83b35f98d49198d8c7b718a147a36511dd064a1f6"


def check_graph(t):
    catalog = t["catalog"]
    for k, (name, sig, tile, regs, static, dynamic) in catalog.items():
        need(k == digest(sig.encode()) and name in sig, name)
        need(len(tile) == 3 and all(i > 0 for i in tile), tile)
        need(regs > 0 and min(static, dynamic) >= 0, "resources")
    need(set(catalog) == {r[0] for r in t["events"]}, "signature set")
    graph = {}
    replay = {}
    previous = 0
    for k, x, y, z, g, launch in t["events"]:
        need(min(x, y, z) > 0 and bool(g) == bool(launch), "geometry")
        if launch:
            need(
                launch in (previous, previous + 1) and launch > 0 and g > 0,
                "launch order",
            )
            need(graph.setdefault(launch, g) == g, "mixed graph")
            previous = launch
            replay.setdefault(launch, []).append([k, x, y, z])
    need(len(graph) == t["launches"], "launch count")
    need(set(graph.values()) == set(range(1, t["graphs"] + 1)), "graph count")
    need(t["captures"] == t["graphs"], "capture count")
    first = {}
    for launch, g in graph.items():
        need(
            first.setdefault(g, replay[launch]) == replay[launch],
            "graph replay topology",
        )


def compare(group, a, b):
    for record in (a, b):
        check_graph(record)
    need((a["launches"], a["captures"]) == (b["launches"], b["captures"]), group)
    need(RADIX not in a["catalog"], "stock overlay")
    need(b["catalog"][RADIX][2] == [256, 1, 1], "private CTA")
    changed = []
    for left, right in zip(a["events"], b["events"], strict=True):
        old, new = left[0], right[0]
        need(left[1:] == right[1:], "grid or graph mismatch")
        if old != new:
            need((old, new) == (CACHED, RADIX), "unexpected substitution")
            need(
                left[2:4] == [1, 1] and a["catalog"][old][2] == [256, 1, 1],
                "source CTA",
            )
            changed.append(right)
        else:
            need(
                a["catalog"][old][:3] == b["catalog"][new][:3],
                "unchanged signature or CTA",
            )
    counts = Counter(r[0] for r in a["events"])
    prep = sum(
        n
        for k, n in counts.items()
        if a["catalog"][k][0] == "build_target_ranks_kernel"
    )
    measured = (
        len(a["events"]),
        a["launches"],
        a["captures"],
        counts[CACHED],
        counts[DIRECT],
        prep,
        len(changed),
        sum(r[-1] != 0 for r in changed),
        sum(r[1] for r in changed),
    )
    need(measured == EXPECTED[group], (group, measured))
    if group == "short":
        need(Counter(r[1] for r in changed) == {1: 8, 2: 7, 9: 2}, "chunk widths")
    return measured


def checked(root, fields):
    # Digest manifests are inputs, never shell commands.
    lines = (root / fields).read_text().splitlines()
    d = {}
    for line in lines:
        key, sep, name = line.partition("  ")
        need(
            sep
            and name
            and name not in d
            and ".." not in Path(name).parts
            and not Path(name).is_absolute(),
            fields,
        )
        need(digest((root / name).read_bytes()) == key, name)
        d[name] = key
    return d


def extract(run):
    drivers = checked(run / "sd105a", "inputs")
    need(drivers["typed.cpp"] == ABI, "wrong native driver")
    proof = dict(typed=drivers, builds={}, out={}, traces={}, checks={}, processes={})
    for arm in LIBS:
        p = run / ("sl105a" + arm)
        files = checked(p, "binary.sha")
        pin, tree, variant, lib = (p / "pin").read_text().splitlines()
        need(
            pin == "edac659a49ec2601cef848e9675d880f56fac946"
            and tree == "4beee6082e96d97ca61bab7c3632edcc6edd159e"
            and variant == arm,
            "revision",
        )
        need(
            int((p / "markers").read_text()) == (arm != "stock"), "specialization count"
        )
        checked(p, "source.sha")
        proof["builds"][arm] = dict(
            files=files, payload=files[lib], revision=pin, tree=tree
        )
        proof["processes"][arm] = {}
        for group in GROUPS:
            modes = ["raw"]
            if arm in PROFILES:
                modes.append("nsys")
            if arm == "joint" and group == "full":
                modes.extend(["memcheck", "racecheck", "synccheck"])
            runs = {}
            for mode in modes:
                p = run / ("sp105a" + arm + group + mode)
                hashes = checked(p, "files.sha")
                need(
                    (p / "rc").read_bytes() == b"0\n"
                    and not (p / "err").stat().st_size,
                    "failed process",
                )
                blob = (p / "out").read_text()
                need(
                    blob and proof["out"].setdefault(group, blob) == blob,
                    "differential",
                )
                row = {"files": hashes}
                if group not in TYPED:
                    row["receipt"] = json.loads((p / "receipt.json").read_text())
                if mode == "nsys":
                    need(not (p / "proferr").stat().st_size, "profiler error")
                    proof["traces"].setdefault(group, {})[arm] = inspect(
                        p / "nsys.sqlite"
                    )
                elif mode != "raw":
                    proof["checks"][mode] = (p / "sanitizer").read_text()
                runs[mode] = row
            proof["processes"][arm][group] = runs
    return proof


def verify(p):
    need(set(p["out"]) == set(GROUPS) == set(p["traces"]), "groups")
    need(p["typed"]["typed.cpp"] == ABI, "driver")
    need(set(p["builds"]) == set(LIBS) == set(p["processes"]), "builds")
    need(len(set(t["payload"] for t in p["builds"].values())) == 5, "payload identity")
    need(
        len(set(t["files"]["exports"] for t in p["builds"].values())) == 1,
        "export symbols",
    )
    common = {}
    all_probes = 0
    for arm in LIBS:
        target = p["builds"][arm]
        need(target["payload"] in target["files"].values(), "build link")
        for group in GROUPS:
            processes = p["processes"][arm][group]
            expected = {"raw"}
            if arm in PROFILES:
                expected.add("nsys")
            if arm == "joint" and group == "full":
                expected.update(["memcheck", "synccheck", "racecheck"])
            need(expected == set(processes), "run inventory")
            for mode, row in processes.items():
                hashes = row["files"]
                need(hashes["out"] == digest(p["out"][group].encode()), "stdout digest")
                need(
                    hashes["rc"] == digest(b"0\n") and hashes["err"] == digest(b""),
                    "process status",
                )
                need(
                    common.setdefault("device", hashes["device"]) == hashes["device"],
                    "device change",
                )
                if mode == "nsys":
                    need(
                        hashes["proferr"] == digest(b"")
                        and len(hashes["nsys.sqlite"]) == 64,
                        "capture",
                    )
                if group not in TYPED:
                    a = row["receipt"]
                    need(
                        a["group"] == ("short" if group == "public" else group), "probe"
                    )
                    need(
                        a["compared"] is (arm != "stock")
                        and a["stdout_sha256"] == hashes["out"],
                        "comparison",
                    )
                    need(
                        a["wheel_sha256"] == WHEEL
                        and a["driver_sha256"] == DRIVER
                        and a["helper_sha256"] == HELPER,
                        "python",
                    )
                    need(a["payload_sha256"] == target["payload"], "loaded bytes")
                    fixed = {
                        k: v
                        for k, v in a.items()
                        if k
                        not in ("compared", "payload_sha256", "group", "stdout_sha256")
                    }
                    need(common.setdefault("installed", fixed) == fixed, "environment")
                elif mode not in ("raw", "nsys"):
                    raw = p["checks"][mode]
                    need(hashes["sanitizer"] == digest(raw.encode()), "tool receipt")
                    msg = (
                        "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                        if mode == "racecheck"
                        else "ERROR SUMMARY: 0 errors"
                    )
                    need(raw.rstrip().endswith(msg), "sanitizer")
                all_probes += 1
    need(all_probes == 45, "process count")
    for group in GROUPS:
        t = p["traces"][group]
        print(group, *compare(group, t["stock"], t["joint"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="op", required=True)
    for name in ("capture", "replay"):
        t = cmd.add_parser(name)
        if name == "capture":
            t.add_argument("run", type=Path)
        t.add_argument("record", type=Path)
    t = cmd.add_parser("pair")
    t.add_argument("group", choices=GROUPS)
    t.add_argument("stock", type=Path)
    t.add_argument("joint", type=Path)
    args = cli.parse_args()
    if args.op == "pair":
        print(
            args.group, *compare(args.group, inspect(args.stock), inspect(args.joint))
        )
        return
    if args.op == "capture":
        p = extract(args.run)
        verify(p)
        raw = encode(p).encode()
        need(
            all(x not in raw for x in (b"/home/", b"/run/user/", b"/tmp/", b"@gmail.")),
            "unfiltered path",
        )
        with lzma.open(args.record, "xb", preset=4) as out:
            out.write(raw)
    else:
        need(digest(args.record.read_bytes()) == PUBLISHED, "published receipt")
        with lzma.open(args.record, "rt") as f:
            verify(json.load(f))


if __name__ == "__main__":
    main()
