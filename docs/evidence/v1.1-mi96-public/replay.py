"""Offline verification of the two public ABI gates. Python 3.11+, standard library."""

import argparse
from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
import importlib
import json
import lzma
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
EARLY = "d29p1"
LATE = "f96p3"
LIB = "libgafime_cuda_v1.so"
KERNEL = "src/cuda/precision_kernels.cu"
SPLICE = "source/kernel.json"
EXTRA = "tests/gpu/experiments/cuda_mi_fold96.hpp"
TOKEN = "-DGAFIME_CUDA_LOCAL_MI_FOLD96="
SIBLING = "1f6eebbe612dec76ef175a17dd41364607ef7d22eebd2efb0aa5e07f99add683"
PINS = {
    "manifest.json": "3c598b1001980c5303f9ec34377c410d0ad0436387666753284f3f79d19320d0",
    "fixtures.py": "33749137afc45cb29586fe692882ed386399394f70eefba55a37d66d1f0540d8",
    "d29p1.json": "baf1858017ab71dcb8eed46ae862eb6de773faa9108dd2e5c33d4840d08c8694",
    "f96p3.json": "896773b423acb987c413125dd47621369cb24fd8d98c233ffe3f546b46b8c8c4",
    SPLICE: "9c12023c34b20f809839d0ce2dbc20028336121e69ae2d46c39dba5a18441966",
}
TOOLS = {
    "nvcc": "7b478439de1eab664b8a3b98f2ba2653bcf2de892c44af472b5ee8a1366e9cd7",
    "ptxas": "b3e295413e9628ee261a63ea3f70ec5af20988c9809214c064661662206574a3",
}
HEADERS = (
    "gafime_gpu_abi.hpp",
    "gafime_gpu_internal_abi.hpp",
    "precision_abi_smoke_adapter.hpp",
)


def need(condition, label):
    if not condition:
        raise ValueError(label)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def bounded(p, limit=256 * 1024):
    need(
        p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= limit,
        "file size or type",
    )
    b = p.read_bytes()
    need(0 < len(b) <= limit, "read size")
    return b


def pinned(name):
    raw = bounded(ROOT / name)
    need(sha(raw) == PINS[name], name + " checksum")
    return raw


pinned("fixtures.py")
sys.path.insert(0, str(ROOT))
f = importlib.import_module("fixtures")


def read():
    m = json.loads(pinned("manifest.json"))
    docs = {}
    for tag in (EARLY, LATE):
        raw = pinned(tag + ".json")
        d = json.loads(raw)
        need(
            f.encoded(d) + b"\n" == raw and sha(raw[:-1]) == m["gates"][tag]["json"],
            "gate identity",
        )
        docs[tag] = d
    return m, docs[EARLY], docs[LATE]


def guard(doc, stamp):
    g = stamp["guard"]
    t = datetime.fromisoformat(doc["utc"])
    lo, hi = map(datetime.fromisoformat, g["utc"])
    need(
        g["exit"] == 0
        and lo
        <= t
        < t + timedelta(microseconds=doc["elapsed_ns"] // 1000)
        < hi + timedelta(seconds=1)
        and g["min_ram_gib"] >= 2
        and g["min_space_gib"] > 140.518,
        "accepted phase",
    )
    need(
        g["process_counts"] == [1, 1]
        and len(g["cuda"]) == 2
        and all(len(row) == 4 for row in g["cuda"]),
        "nonexclusive context",
    )


def reconstruct_previous(m, b):
    # Translate one display key only. The original runner, source, target,
    # outputs, timestamps and reader failure have distinct identities.
    prev = m["preflight"]
    need(
        prev["f96p1"]["guard"]["exit"] == 1 and prev["f96p2"]["reader"]["exit"] == 1,
        "preserved preflight failures",
    )
    r = prev["f96p2"]
    d = deepcopy(b)
    d["tag"] = "f96p2"
    d.update(r["deltas"])
    d["build"]["scripts"]["run.py"] = r["driver"]
    last = d["plan"][-1]
    need(last[0] == "aba-49" and last[1][0][3] == 30, "true y label")
    last[0] = "aba-48"
    d["proof"]["aba-48"] = d["proof"].pop("aba-49")
    need(
        d["observed"] == dict.fromkeys(("off", "on"), f.hashobj(d["proof"]))
        and f.hashobj(d) == r["json"],
        "original source, inputs and output",
    )
    guard(d, r)


def host(m, a, b):
    sw = a["build"]
    build = b["build"]
    source = ROOT / "source"
    exact = {
        "swapi.hpp": sha(bounded(source / "swapi.hpp.txt")),
        "witness.hpp": sha(bounded(source / "witness.hpp.txt")),
        "client.cpp": sha(f.source()),
    }
    need(
        sha(bounded(source / "client.cpp.txt"))
        == sw["body"]
        == build["scripts"]["client.cpp"]
        and exact["swapi.hpp"] == sw["prefix"]
        and exact["witness.hpp"] == build["scripts"]["witness.hpp"],
        "host seams",
    )
    need(
        sha(bounded(source / "fold96.hpp.txt"))
        == m["sources"][LATE]["files"][EXTRA]["sha256"],
        "helper digest",
    )
    for name in HEADERS:
        digest = sw["headers"][name]
        need(
            all(
                src["files"]["src/common/" + name]["sha256"] == digest
                for src in m["sources"].values()
            ),
            "ABI header",
        )
        exact[name] = digest
    need(
        all(build["files"][k] == v for k, v in exact.items()), "host translation units"
    )
    need(
        sw["flags"] == build["flags"]
        and "-fno-fast-math" in sw["flags"]
        and "-ffp-contract=off" in sw["flags"]
        and sw["compiler"] == build["compiler"]
        and b["private"] == a["private_inputs"],
        "host toolchain",
    )
    need(sw["scripts"]["study.py"] == build["scripts"]["study.py"], "reused validator")
    need(
        a["device"] == b["device"]
        and a["device"]
        == dict(
            device="NVIDIA GeForce RTX 4060 Laptop GPU",
            arch=89,
            units=24,
            backend=2,
            driver=13050,
            graph_mode=1,
            routes=3,
            runtime=13050,
            warp=32,
        ),
        "accelerator",
    )


def sources(m, a, b):
    host(m, a, b)
    for tag, d in ((EARLY, a), (LATE, b)):
        record = m["sources"][tag]
        need(
            d["source"] == record["rev"] and d["tag"] == tag and d["schema"] == 1,
            "study identity",
        )
        guard(d, m["gates"][tag])
    need(m["gates"][LATE]["reader"]["exit"] == 0, "corrected reader")
    need(
        b["tree"] == m["sources"][LATE]["tree"]
        and set(b["code"])
        == {KERNEL, "src/cuda/precision_launcher.cu", "src/cuda/CMakeLists.txt"}
        and all(
            m["sources"][LATE]["files"][k]["sha256"] == v for k, v in b["code"].items()
        ),
        "code digest",
    )
    need(
        a["phase"] == "gate"
        and a["role"] == "all"
        and set(a["payloads"]) == set(a["pins"]) == set(f.SCREEN),
        "screen arms",
    )
    names = set()
    for name, d in a["payloads"].items():
        digest = sha(json.dumps(d, sort_keys=True).encode())
        need(
            a["pins"][name] == digest
            and d["source"] == a["source"]
            and d["arm"] == name
            and d["tree"] == m["sources"][EARLY]["tree"]
            and d["archive"] == a["payloads"]["native"]["archive"],
            "screen source",
        )
        gen = "dense29" if name in ("native", "skip") else "fold29"
        need(
            d["inputs"]["generate.py"] == a["private_inputs"][gen + "/generate.py"]
            and d["recipe"] == a["payloads"]["native"]["recipe"]
            and "13.5.37" in d["nvcc"],
            "screen recipe",
        )
        names.add(d["files"][LIB])
    need(
        len(names) == 6
        and a["payloads"]["native"]["blob"]
        == m["sources"][EARLY]["files"][KERNEL]["sha256"],
        "distinct screen binaries",
    )
    need(set(b["pins"]) == set(m["commands"]) == {"on", "off"}, "current arms")
    original = b["pins"]["off"]
    common = (
        "archive",
        "helper",
        "kernel",
        "source",
        "tree",
        "nvcc",
        "ptxas",
        "ninja",
        "gcc",
        "cmake",
    )
    for name, d in b["pins"].items():
        need(
            d["arm"] == name
            and d["tree"] == b["tree"]
            and d["source"] == b["source"]
            and d["kernel"] == m["sources"][LATE]["files"][KERNEL]["blob"]
            and d["lib"] == d["files"][LIB]
            and all(d[k] == original[k] for k in common),
            "matching source",
        )
        for title, pin in TOOLS.items():
            need(d[title + "_sha256"] == pin and "13.5.37" in d[title], "compiler pin")
        need(
            d["recipe"]
            == [
                "cmake",
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_CUDA_COMPILER=<toolkit>/bin/nvcc",
                "-DGAFIME_CUDA_ARCHITECTURES=89-real",
                "-DGAFIME_CUDA_RT_BUILD_MODE=off",
                "-DGAFIME_CUDA_BUILD_TESTS=ON",
                TOKEN + name.upper(),
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            ],
            "CMake flags",
        )
        info = m["commands"][name]
        need(
            info["exports"] == m["commands"]["off"]["exports"]
            and len(set(info["exports"])) == 21
            and info["resources"].startswith("REG:47 STACK:0 SHARED:37940 LOCAL:0 ")
            and "mutual_info_kernelIfddLj0ELj96EE" in info["symbol"],
            "surface",
        )
        need(
            set(info["compile"]) == {"precision_kernels.cu", "precision_launcher.cu"},
            "translation units",
        )
        for fname, command in info["compile"].items():
            native = a["payloads"]["native"]["recipe"][1].replace(
                "precision_kernels.cu", fname
            )
            if name == "on":
                native = native.replace(
                    "-DGAFIME_GPU_BUILDING_DLL", TOKEN + "1 -DGAFIME_GPU_BUILDING_DLL"
                ).replace(
                    "-I<tmp>/src/cuda ",
                    "-I<tmp>/src/cuda/../../tests/gpu/experiments -I<tmp>/src/cuda ",
                )
            need(
                command == native
                and "code=[sm_89]" in command
                and "-O3" in command
                and "fast" not in command,
                "NVCC flags",
            )
    need(original["lib"] != b["pins"]["on"]["lib"], "distinct payloads")


def validate(doc, tag):
    expected = f.layout() if tag == EARLY else f.plan()
    arms = f.SCREEN if tag == EARLY else ("off", "on")
    need(
        doc["plan"] == expected and set(doc["proof"]) == {n for n, _, _ in expected},
        "ordered plan and coverage",
    )
    # The first gate seals one digest per case, then hashes the mapping.
    # The rebuilt gate hashes the complete response mapping directly.
    observed = (
        doc["proof"]
        if tag == LATE
        else {k: f.hashobj(v) for k, v in doc["proof"].items()}
    )
    need(
        doc["observed"] == dict.fromkeys(arms, f.hashobj(observed)),
        "arm response digest",
    )
    detail = {}
    for name, spec, _ in expected:
        responses = doc["proof"][name]
        if tag == EARLY:
            f.check_case(name, spec, responses)
        else:
            report = f.check_response(name, spec, responses)
            if report:
                detail[name] = report
    summary = f.corroborate(doc)
    need(summary["max_abs"] <= 2e-13, "oracle error")
    counts = (44, 98, 480, 11, 66) if tag == EARLY else (47, 116, 614, 13, 78)
    need(
        tuple(
            summary[k]
            for k in ("cases", "proofs", "oracle_terms", "permutations", "prefixes")
        )
        == counts,
        "case counts",
    )
    if tag == LATE:
        order = detail["device-order"]
        need(
            order["pair_diff"] == 1
            and order["spread_ulp"] == 1
            and order["distinct"] == 2
            and order["positive_bits"][:2]
            == [4605515617563034332, 4605515617563034333],
            "physical order resolution",
        )
        need(
            detail["aba-47"]["max_bits"] == detail["aba-49"]["max_bits"],
            "two sides of the boundary",
        )
    return summary | detail


def stages(a, b):
    for name, prior in a["proof"].items():
        now = deepcopy(b["proof"][name])
        for answer in now:
            if isinstance(answer, dict) and "trials" in answer:
                for row in answer["trials"]:
                    del row["indices"]
        need(
            f.encoded(prior) == f.encoded(now), "unchanged score and null words " + name
        )


def check(m, a, b):
    sources(m, a, b)
    one = validate(a, EARLY)
    two = validate(b, LATE)
    stages(a, b)
    reconstruct_previous(m, b)
    return {EARLY: one, LATE: two}


def git(repo, m):
    def read(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo), *args],
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"),
        )

    kernels = []
    for tag in (EARLY, LATE):
        entry = m["sources"][tag]
        rev = entry["rev"]
        need(
            read("rev-parse", "--verify", rev + "^{tree}").strip().decode()
            == entry["tree"],
            "tree",
        )
        for name, info in entry["files"].items():
            loc = rev + ":" + name
            need(
                read("rev-parse", "--verify", loc).strip().decode() == info["blob"],
                "Git blob",
            )
            content = read("cat-file", "blob", loc)
            need(
                len(content) == info["size"] and sha(content) == info["sha256"],
                "Git bytes",
            )
            if name == KERNEL:
                kernels.append(content)
    need(fold(kernels[0], m) == kernels[1], "source reconstruction")


def fold(source, m):
    edit = json.loads(pinned(SPLICE))
    lines = source.splitlines(keepends=True)
    output = b"".join(
        [
            *lines[:7],
            edit["preamble"].encode(),
            *lines[7:1036],
            edit["loop"].encode(),
            *lines[1037:],
        ]
    )
    need(
        sha(source) == m["sources"][EARLY]["files"][KERNEL]["sha256"]
        and sha(output) == m["sources"][LATE]["files"][KERNEL]["sha256"],
        "kernel transition",
    )
    return output


def sibling(folder, m, a):
    capsule = bounded(folder / "evidence.json.xz")
    need(sha(capsule) == SIBLING, "scheduling packet")
    records = json.loads(lzma.decompress(capsule, memlimit=64 << 20))
    baseline = records[KERNEL].encode()
    fold(baseline, m)
    # Restore the two sealed programs at their original relative paths.
    with TemporaryDirectory() as tmp:
        for name in ("dense29", "fold29"):
            key = name + "/generate.py"
            src = bounded(folder / (key + ".txt"))
            need(sha(src) == a["private_inputs"][key], "generator")
            path = Path(tmp) / key
            path.parent.mkdir()
            path.write_bytes(src)
        gen = runpy.run_path(str(Path(tmp) / "fold29" / "generate.py"))
    need(
        gen["REV"] == a["source"] and set(gen["ARMS"]) == set(f.SCREEN),
        "generator eligibility",
    )
    for arm in f.SCREEN:
        raw = records[f"dense-{arm}/build.json"]
        need(
            sha(raw.encode()) == a["pins"][arm]
            and json.loads(raw) == a["payloads"][arm],
            "shared builds",
        )
        need(
            sha(gen["generate"](baseline, arm)) == a["payloads"][arm]["blob"],
            "generated kernel bytes",
        )


def commands(tag):
    for name, (cfg, cmds), _ in f.layout() if tag == EARLY else f.plan():
        yield "gate " + " ".join(map(str, cfg))
        yield from cmds
        yield "end"
    yield "quit"


def responses(path, doc):
    raw = bounded(path).splitlines()
    expected = [doc["device"]]
    for name, _, _ in doc["plan"]:
        expected.extend([*doc["proof"][name], True])
    need(len(raw) == len(expected), "line count")
    for i, (a, b) in enumerate(zip(raw, expected, strict=True)):
        need(
            f.encoded(json.loads(a)) == f.encoded(b),
            f"new result differs at reply {i + 1}",
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--git", type=Path, help="verify both original Git objects locally"
    )
    cli.add_argument(
        "--sibling",
        type=Path,
        help="check the scheduling packet and reproduce all six kernels",
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--client", choices=(EARLY, LATE), help="emit the exact host translation unit"
    )
    group.add_argument(
        "--commands", choices=(EARLY, LATE), help="emit deterministic ABI client input"
    )
    group.add_argument(
        "--compare",
        nargs=2,
        metavar=("STUDY", "OUTPUT"),
        help="check new stdout against a gate",
    )
    args = cli.parse_args()
    m, a, b = read()
    report = check(m, a, b)
    if args.git:
        git(args.git, m)
    if args.sibling:
        sibling(args.sibling, m, a)
    if args.client:
        sys.stdout.buffer.write(
            f.source()
            if args.client == LATE
            else bounded(ROOT / "source/client.cpp.txt")
        )
        return
    if args.commands:
        print(*commands(args.commands), sep="\n")
        return
    if args.compare:
        label, path = args.compare
        need(label in report, "study")
        responses(Path(path), a if label == EARLY else b)
        print("Supplied output matches all device fields and response words.")
    print(json.dumps(report, sort_keys=True, indent=2))
    if args.git:
        print("Both archived Git revisions and source bytes verified.")
    if args.sibling:
        print(
            "Scheduling manifest, generators, six build records and kernel transition verified."
        )
    print("Offline gate replay. No measurements or accelerator calls.")


if __name__ == "__main__":
    main()
