"""Frozen host ABI A/B protocol. No GAFIME Python imports or hardware queries."""

import hashlib
import json
import math
import re
import struct
from pathlib import Path

BASE = {
    "cuda": "e10da829c3a5b246286ac478e70c65730e72709c",
    "rocm": "3473dcd369140dbe737c840048c3b95a3ac57c4f",
}
CAND = "af9d2f24a828fd7686ca8487cacfa78f67b99793"
GQ_SCRIPT = "f6c276e355f78b72a4bc5e3912680ae8a9dfb774e2af3995d48d6f4fa218c4e3"
# tree, source archive, files.sha and DSO digest for each exact GQ payload.
PINS = {
    ("cuda", BASE["cuda"]): [
        "59eb080554a894739b5a1d007e66f67558a6d887",
        "872dc663f9bdd7065d138473c0bc468eccd5ba0178ca39680d24e74bcc94bf08",
        "0c5493a869e6ee0dd79545b19f83b3fba01f7159236eacb154db960ec3f7e796",
        "ee10747fa91bcb845b867fbe4a90190a996abee1bd41543bd11f79b8a8512c4c",
    ],
    ("rocm", BASE["rocm"]): [
        "3d4d9006d0c0fd47422e7a79d17b6a8321a2ad82",
        "fd82147799c7d407ad3b4c5f3a4654ce89435f0bf1972c8f1d6f2eab2e99afb7",
        "9afa75146ad84ef390d2f2467699c9175f2b05200c7ce220d4a023a0bb257554",
        "f8cb5b053aa75c79223c55770f064a8471249e96bacac47e46eb135f69911912",
    ],
    ("cuda", CAND): [
        "fd8406e68e2b375885dc803afd9c07d2e3d4eae8",
        "8fe73fc3d4dd08a52b5c337c23ad766a4757c51d61166efd86cee489be37fde6",
        "aba45d0534bebd94d5d8a6980180d354406c92cc91dc435a31a41d81159893d7",
        "4d525e159faf19be5097e74f65b08d6a5bf2833706fa9817a61ec66bb0574f9d",
    ],
    ("rocm", CAND): [
        "fd8406e68e2b375885dc803afd9c07d2e3d4eae8",
        "8fe73fc3d4dd08a52b5c337c23ad766a4757c51d61166efd86cee489be37fde6",
        "03e08c8eb33086ed6c0b2f06a3a03469f54bc2c9104f49f34921ac9986beb3ca",
        "4079e2f45cbb68bfaf6768ccc0f7712acea94c45e8728a45f0ba7bceeb57ba60",
    ],
}
ROOT = Path(__file__).resolve().parent
SCRIPTS = ["probe.cpp", "design.py", "driver.py", "run.sh"]
HEADERS = [
    "gafime_gpu_abi.hpp",
    "gafime_gpu_internal_abi.hpp",
    "precision_abi_smoke_adapter.hpp",
]
FLAGS = [
    "-std=c++20",
    "-O2",
    "-DNDEBUG",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-frandom-seed=sw29",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-I.",
    "probe.cpp",
    "-ldl",
    "-o",
    "probe",
]
PHASES = ["gate", "ab0", "aa0", "ab1", "ab2", "aa1", "ab3"]
ROUNDS = 6
LIMIT = 32 * 1024
MAX = (1 << 64) - 1


def check(ok, name):
    if not ok:
        raise ValueError(name)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encoded(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def object_sha(value):
    return digest(encoded(value))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scripts():
    # Offline copy. Original acquisition hashes were sealed at collection.
    return json.loads((ROOT / "identity.json").read_bytes())["measured_scripts"]


def valid_sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def roster(device, phase):
    check(device in BASE and phase in PHASES, "device/phase")
    return [BASE[device], BASE[device] if phase.startswith("aa") else CAND]


# mode 0 for Pearson, 1 for hidden MI tie, 2 for mixed-metric unaries and
# pairs, 3 for nonfinite MI, 4 for one row, 5 for a late lone minority.
# op 0 for implicit draws, 1 for explicit index permutations, 2 includes observation.
def cases(device, gate):
    out = {}

    def add(name, p, n, w, d, graph, mode, op=0, seed=201, reps=3):
        key = name + ("-graph" if graph else "") + ["", "-fp32", "-mixed", "-fp64"][p]
        check(key not in out, "duplicate case")
        out[key] = [p, n, w, d, graph, mode, op, seed, 0 if gate else reps]

    for graph in range(1 + int(device == "cuda")):
        for profile in (1, 2, 3):
            add("narrow", profile, 65537, 3, 7, graph, 0, seed=MAX)
            if gate:
                add("tie", profile, 256, 3, 3, graph, 1)
                add("singleton", profile, 1, 2, 3, graph, 4, seed=0)
                add("nonfinite", profile, 67, 3, 5, graph, 3, seed=MAX - 1)
                add(
                    "mixedfamily", profile, 257, 5, 5, graph, 2, seed=0x8000000000000000
                )
        add("wide", 2, 65537, 8, 3, graph, 2, reps=2)
        add("complete", 2, 65537, 8, 3, graph, 2, op=2, reps=2)
        add("short", 2, 1025, 2, 5, graph, 0, reps=7)
        add("long", 2, 131077, 2, 5, graph, 0, reps=2)
        add("explicit", 2, 131077, 2, 5, graph, 0, op=1, reps=2)
        add("minority", 2, 65539, 3, 5, graph, 5)
    return out


# 4 AB and 2 AA process pairs. Launch order alternates, execution order within
# each case is counterbalanced and case order is shuffled deterministically.
def layout(device, phase):
    check(phase in PHASES, "phase")
    first = 0 if phase == "gate" else int(phase[-1]) % 2
    tests = cases(device, phase == "gate")
    names = sorted(
        tests, key=lambda name: digest(f"sw29/{device}/{phase}/{name}".encode())
    )
    return {
        name: {
            "case": tests[name],
            "start": first ^ (k % 2),
            "order": []
            if phase == "gate"
            else [first ^ (k % 2) ^ i for i in (0, 1, 1, 0, 0, 1)],
        }
        for k, name in enumerate(names)
    }


def numbers(bits, p):
    fmt = "<f" if p == 1 else "<d"
    size = struct.calcsize(fmt)
    check(
        type(bits) is list
        and all(type(x) is int and 0 <= x < 1 << (8 * size) for x in bits),
        "IEEE bit field",
    )
    vals = [struct.unpack(fmt, x.to_bytes(size, "little"))[0] for x in bits]
    check(all(math.isfinite(x) for x in vals), "nonfinite returned score")
    return vals


def pbits(x, p):
    return int.from_bytes(struct.pack("<f" if p == 1 else "<d", x), "little")


def check_proof(test, proof, gate):
    p, n, w, d, graph, mode, op, seed, reps = test
    check(
        set(proof)
        == {
            "input",
            "rows",
            "selected",
            "metrics",
            "obs",
            "max",
            "p",
            "other_max",
            "other_p",
            "prefixes",
            "rejections",
            "obs_replay",
        },
        "proof fields",
    )
    k = w * (w + 1) // 2 if mode == 2 else w
    s = 2 if mode == 1 else k
    metrics = [1] if mode == 0 else [1, 4, 3] if mode == 2 else [3]
    m = len(metrics)
    check(
        proof["metrics"] == metrics and proof["rows"] == k and proof["selected"] == s,
        "selection",
    )
    check(
        len(proof["input"]) == 3
        and all(type(x) is int and 0 < x <= MAX for x in proof["input"]),
        "inputs",
    )
    check(
        proof["prefixes"] == (d if gate else 1)
        and proof["rejections"] == (2 if gate else 0)
        and proof["obs_replay"] == graph,
        "coverage",
    )
    obs = numbers(proof["obs"], p)
    check(len(obs) == k * m, "full observations")
    for prefix in ("", "other_"):
        if prefix and mode not in (1, 2):
            check(proof["other_max"] == proof["other_p"] == [], "unexpected gather")
            continue
        peak = numbers(proof[prefix + "max"], p)
        check(len(peak) == d * m, "maxT dimensions")
        got = proof[prefix + "p"]
        check(
            len(got) == s * m and all(0 < x <= 1 for x in numbers(got, p)),
            "p shape/range",
        )
        want = []
        for j, v in enumerate(obs[: s * m]):
            threshold = abs(v) if metrics[j % m] == 1 else v
            h = sum(x >= threshold for x in peak[j % m :: m])
            want.append(pbits((h + 1) / (d + 1), p))
        check(got == want, "inclusive independent maxT oracle")
    if mode == 1:
        check(
            numbers(proof["p"], p) == [0.5, 1.0]
            and numbers(proof["other_p"], p) == [0.25, 1.0],
            "planted tie",
        )
    if n == 1:
        check(all(x == 1.0 for x in numbers(proof["p"], p)), "one sample")
    if mode == 2:
        check(
            all(x == 1.0 for x in numbers(proof["p"][m : 2 * m], p)),
            "constant column maxT",
        )
    if mode == 0 and w >= 3:
        check(
            obs[2] < -0.95 and proof["p"][2] == pbits(1 / (d + 1), p),
            "negative correlation maxT",
        )


def gate_digest(proof):
    return object_sha(
        {k: v for k, v in proof.items() if k not in ("rejections", "prefixes")}
    )


def validate(record, tag, device, phase, gate=None):
    # The independently recomputed gate and the raw timing phases share a
    # manifest. A change in runtime, source, headers or runner requires a new tag.
    check(
        set(record)
        == {
            "schema",
            "tag",
            "device",
            "phase",
            "arms",
            "payloads",
            "build",
            "hardware",
            "gate_sha256",
            "schedule",
            "proof",
            "runs",
            "context",
            "utc",
            "elapsed_ns",
        },
        "receipt fields",
    )
    check(
        record["schema"] == 1
        and record["tag"] == tag
        and record["device"] == device
        and record["phase"] == phase,
        "identity",
    )
    check(record["arms"] == roster(device, phase), "treatment arms")
    check(
        type(record["elapsed_ns"]) is int and 0 < record["elapsed_ns"] < 120 * 10**9,
        "phase duration",
    )
    check(
        re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00", record["utc"]),
        "UTC",
    )
    h = record["hardware"]
    check(
        set(h)
        == {
            "device",
            "backend",
            "units",
            "warp",
            "arch",
            "driver",
            "runtime",
            "graph_mode",
            "routes",
        },
        "device metadata",
    )
    check(
        (h["backend"], h["arch"]) == ((2, 89) if device == "cuda" else (3, 1150))
        and bool(h["device"])
        and h["routes"] >= 3
        and min(h["units"], h["driver"], h["runtime"], h["warp"]) > 0,
        "hardware",
    )
    build = record["build"]
    check(
        build["scripts"] == scripts()
        and build["flags"] == FLAGS
        and valid_sha(build["elf"])
        and set(build["headers"]) == set(HEADERS)
        and all(valid_sha(v) for v in build["headers"].values())
        and build["gq"] == GQ_SCRIPT
        and build["compiler"]
        and build["cpu"]
        and build["affinity"] == [2, 3],
        "client identity",
    )
    pay = record["payloads"]
    check(set(pay) == {BASE[device], CAND}, "payload identities")
    for rev, src in pay.items():
        check(
            src["pins"] == PINS[(device, rev)]
            and src["size"] > 0
            and len(src["files"]) == (8 if device == "cuda" else 6),
            "GQ",
        )
        lib = f"libgafime_{device}_v1.so"
        manifest = "".join(f"{v}  {k}\n" for k, v in sorted(src["files"].items()))
        check(
            src["files"][lib] == src["pins"][-1]
            and digest(manifest.encode()) == src["pins"][2],
            "payload checksum seal",
        )
        check(
            all(valid_sha(src[k]) for k in ("args", "symbols", "tools")), "build facts"
        )
    for k in ("args", "symbols", "tools"):
        check(pay[BASE[device]][k] == pay[CAND][k], f"mismatched {k}")
    plan = layout(device, phase)
    check(
        record["schedule"] == list(plan.items())
        or record["schedule"] == [list(x) for x in plan.items()],
        "schedule",
    )
    check(set(record["proof"]) == set(plan), "case coverage")
    ctx = record["context"]
    check(
        len(ctx) == 2
        and all(
            len(item) == 4 and all(type(v) is int and v >= 0 for v in item)
            for item in ctx
        ),
        "host snapshots",
    )
    if phase == "gate":
        check(record["gate_sha256"] is None and record["runs"] == {}, "gate shape")
        for key, entry in plan.items():
            check_proof(entry["case"], record["proof"][key], True)
        for key, pr in record["proof"].items():
            sibling = (
                key.replace("-graph", "")
                .replace("complete-", "wide-")
                .replace("explicit-", "long-")
            )
            other = record["proof"][sibling]
            check(
                {k: v for k, v in pr.items() if k != "obs_replay"}
                == {k: v for k, v in other.items() if k != "obs_replay"},
                "cross-mode agreement",
            )
        return
    check(
        gate is not None and record["gate_sha256"] == object_sha(gate), "gate binding"
    )
    for k in ("hardware", "build", "payloads"):
        check(record[k] == gate[k], "changed control " + k)
    check(set(record["runs"]) == set(plan), "timing cases")
    duration = 0
    for key, entry in plan.items():
        check(
            record["proof"][key] == gate_digest(gate["proof"][key]),
            "fresh trial agreement",
        )
        blocks = record["runs"][key]
        check(len(blocks) == ROUNDS, "rounds")
        for expected, (first, batch, left, right) in zip(
            entry["order"], blocks, strict=True
        ):
            check(
                first == expected
                and type(batch) is int
                and batch > 0
                and len(left) == len(right) == entry["case"][-1],
                "paired shape",
            )
            check(
                all(
                    type(ns) is int and 0 < ns < 20_000_000_000
                    for wall, cpu in left + right
                    for ns in (wall, cpu)
                ),
                "nanoseconds",
            )
            check(
                batch >= sum(wall for wall, cpu in left + right),
                "phase clock accounting",
            )
            duration += batch
    check(record["elapsed_ns"] > duration, "wall bound")
