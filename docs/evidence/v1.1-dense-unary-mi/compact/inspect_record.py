"""Read and independently check the J41 and J43 isolated MI witness.
No code inside the witness is executed. Optional export uses a fresh directory.
"""

import argparse
import base64
import hashlib
import json
import lzma
import os
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

PIN = "1d679f65a7d0e8b5657d180ccd6c9e0b435547bdd78159ead2a48a10b45f0935"
J41 = "j41-scalar"
J43 = "j43-scalar"
OLD = "mi41s1"
MANIFEST = {
    J41: "47b19030c651a3984c24d9eb1178ef0b9163055b0eaff5979ee24931eb6a4cd1",
    J43: "fe6b6a7a0d422031b40d1d0206f3779b1df59f32266e91dbb65140648a3a81ef",
}
# Original build, check, scalar, dispatch, table and summary SHA-256 pins.
PINS = {
    OLD: (
        "d5146eca12b7eb6518d40eb42c4f7153b0edfdaf679dc524bd21ef7fe20a17b1",
        "2f5e47e34380e8ff0b397d3e5a70e8b81debcef8bbf9fef3e9f3d1eb6c9198b1",
        "dd296600be46731c75b588f53ea2dd5cf59e442ba2b2f0f74a21e080560497b8",
        "52d11a5b898d1b6fa278a5be195901994d230813d7294950c557cba339a8df9b",
        "c7978eda8fd25a256c2efa0e4ec05e2f37f144fdaa94d76cd43cd69b72f4fb5a",
        "f0ddc7b0a9f6b3d9be111192d06f358a4e52e28b87bf6303920d2855a4544775",
    ),
    "mi43s1": (
        "9dbc65cdc899e9e6c325d8e21d75aaf8163784f7e6f0c44592843db10a3f523e",
        "116dbb2fe56cd5045de795d49ceaea1f14fe586e229953980a1bd8c0c2919306",
        "78cefa58d85de49be64207ea0c838d6f9313a65bc00143d3336430926b2c92ac",
        "e21c32f2477c6ee0f4c34365f7b6dbf3b399e96ee4f6c90cadf16ad128b5dea0",
        "c7c1f17b1a116fe1a0decfeba4348b8c7bd76239959c9d9d7a81586d5563b86a",
        "c3cd62812a43c7b722f3bb53c20728b3e07499fb813a16757f5084e650f95cfb",
    ),
    "mi43s2": (
        "fbeaade6df31f00e2de0a869e5d6798f8dd465bd8120cad96ce992cd2ecdd896",
        "f5afbd1533ebf02d239072c2b70af050dea46df54a02c8134e9d7656b65070cd",
        "c7b8bfeb49b5a3d66b4b20b2300bff48d161b4a0b892f20b9cad550b629f00f2",
        "431de28c9d1db1d403cad667a4143d3ebf6cd19dc7f943e95557040837358406",
        "45570b2e99db617d9b555550f3a166ddaea2b511156415680e321dae4f4164c9",
        "a0d62218f8df8c423a2af8bde6b209c01da83c133494f08435c6f8a597ca16b3",
    ),
    "mi43s3": (
        "295f887f2a0f7455507d7582aa5100a0da07e712d295440f3c7558b35c9ce1d2",
        "060378fb2e664f4c3daba435bab7575bd75a0b15be4c1b40ce3e3c6a4568de1b",
        "18dbd808f16a19606012ab652a61592abaa52ee628d7a96ed377b342662d6f9e",
        "8f3915afd101f67242760c60bece6f1d8f486c930557c3be7f83d07187c9418f",
        "94aaaa750bbeb9d96f305c9849006904094857b6851052545180e9f3d6146dab",
        "81d787e7030eb80a00a68553549020c54111be38082c73b69b4f7822e14a90d8",
    ),
}
REVISIONS = {
    "a": (
        "d991a61bc962007780048a1d6ff792f67e2a6cb0",
        "ea5c9a5439c9708ad88e7298e50b41e861690777",
    ),
    "c": (
        "24f931fd00ee89e0cb6a3399f411f849be24f68a",
        "177bb42442b314bbd24b387a23d866173093f814",
    ),
    "d": (
        "3eb01c68099dfe05b42f2d9979f40df0884cd055",
        "26d3502e70b42a11ddb484ec64883a82fefe7e67",
    ),
}
LANES = ("scalar", "dispatch")
TOOLS = (
    "isolate.rs",
    "adapter.rs",
    "driver.rs",
    "sources.py",
    "study.py",
    "monitor.py",
    "README.md",
)
SHAPES = ("uniform", "binary", "hot", "offset")
LEVELS = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
VALUES = "c3937c3fc87f1a6e3166ab5c5fcbc157e4102259c2d3f3047ecf72ab39a15f37"
GIB = 1 << 30


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canon(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def unpack(raw, limit=1 << 20):
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    data = dec.decompress(raw, max_length=limit)
    need(dec.eof and not dec.unused_data, "compressed boundary")
    doc = json.loads(data)
    need(data == canon(doc), "canonical record")
    return doc


def generated(root):
    axes = "ac" if root == J41 else "ad"
    names = ["lib.rs", "precision.rs", "precision/fixed_mi_stripes.rs", "histogram.rs"]
    if root == J43:
        names.append("histogram_exports.rs")
    return [
        f"{kind}/{axis}/{name}"
        for axis in axes
        for kind in ("trace", "time")
        for name in names
    ]


def inventory():
    paths = set()
    for root in MANIFEST:
        paths.add(root + "/MANIFEST.sha256")
        paths.update(
            root + "/" + x
            for x in TOOLS
            if root != J41 or x not in ("README.md", "sources.py")
        )
        paths.update(root + "/isolated/" + x for x in generated(root))
    for tag in PINS:
        prefix = (J41 if tag == OLD else J43) + "/run-" + tag + "/"
        for leaf in [
            "checked.json.xz",
            "plain.check.tsv",
            "trace.check.tsv",
            "timed.plan",
            "summary.tsv",
            "summary.json.xz",
            "build.relative.json" if tag == OLD else "build.json",
        ]:
            paths.add(prefix + leaf)
        for i, lane in enumerate(LANES):
            base = prefix + f"groups/{i:03}-{lane}/"
            paths.add(base + "trial.tsv")
            paths.add(base + ("group.relative.json" if tag == OLD else "group.json.xz"))
    return paths


def source_identity(files, root, build):
    m = files[root + "/MANIFEST.sha256"]
    need(sha(m) == MANIFEST[root], "harness pin")
    for name, digest in zip(TOOLS, m.decode().splitlines(), strict=True):
        key = root + "/" + name
        if key in files:
            need(digest == sha(files[key]) + "  " + name, "source identity")
    axes = "ac" if root == J41 else "ad"
    need(
        set(build["pins"]) == set(axes)
        and build["rustc"]
        == "4b5fa0c9e8728ad557ac46724cfeee63b8e5849dd3c3e93f9f21ff32967730df",
        "build arms",
    )
    for axis in axes:
        pins = build["pins"][axis]
        need(tuple(pins[:2]) == REVISIONS[axis], "source commit or tree")
        for leaf, idx in (("histogram.rs", 2), ("precision/fixed_mi_stripes.rs", 1)):
            need(
                sha(files[f"{root}/isolated/time/{axis}/{leaf}"]) == pins[2][idx],
                "whole production blob",
            )
    for name in generated(root):
        need(
            sha(files[root + "/isolated/" + name]) == build["artifacts"][name],
            "isolated source",
        )
    need(sha(files[root + "/driver.rs"]) == build["artifacts"]["driver.rs"], "driver")


def plan(full):
    sizes = [
        (16383, 2),
        (16384, 2),
        (16385, 2),
        (16385, 4),
        (16385, 8),
        (16385, 32),
        (18431, 48),
        (18432, 48),
        (32767, 64),
        (32768, 64),
        (32769, 64),
        (73727, 96),
        (73728, 96),
        (73735, 96),
        (131079, 96),
        (32769, 2),
        (73728, 2),
        (131079, 2),
        (73728, 8),
    ]
    base = [(*size, label) for size in sizes for label in SHAPES]
    points = [base[(5 + 37 * i) % 76] for i in range(76)]
    if full:
        for b in LEVELS:
            t = 8 * b * b
            points.extend((n, b, "uniform") for n in (t - 1, t, t + 1, max(16385, t)))
        points.extend(
            (n, 96, k)
            for n in (16384, 16385, 73728)
            for k in ("unknown", "xhole", "yhole", "both")
        )
        points.extend((n, 96, "offset") for n in range(73728, 73736))
        points.extend((8 * b * b - 1, b, "bypass") for b in (48, 64, 96))
        points.extend(
            (73732, 8 if k == "ulp" else 96, k)
            for k in ("subnormal", "span", "zero", "empty", "ulp")
        )
    return [(*point, (1237 + 8191 * i) % 999983) for i, point in enumerate(points)]


def inputs(full):
    return "".join(
        f"{n} {b} {label} {seed}\n" for n, b, label, seed in plan(full)
    ).encode()


def routes(raw, old, mode, traced=False):
    full = mode == "check"
    rows = iter(raw.decode("ascii").splitlines())
    need(
        next(rows).split()
        == ["j41v1" if old else "j43v1", mode, str(int(traced)), "2", "avx2"],
        "route",
    )
    if not old:
        need(next(rows) == "limits\t40", "width checks")
    vals = []
    trials = []
    candidate = "c" if old else "d"
    order = "AC XA CA CA AX AC CA XA AC AC AX CA".replace(
        "C", candidate.upper()
    ).split()
    for i, (n, ceiling, shape, seed) in enumerate(plan(full)):
        b = (
            ceiling
            if shape == "bypass"
            else max([2] + [x for x in LEVELS if x <= ceiling and 8 * x * x <= n])
        )
        pairs = n - {"xhole": 1, "yhole": 1, "both": 2, "empty": n}.get(shape, 0)
        known = pairs == n and shape != "unknown"
        valid = shape not in ("empty", "zero")
        gate = known and n > 16384 and n >= 8 * b * b
        eligible = gate and valid
        if not old:
            need(
                next(rows).split() == ["g", str(i), "0", "0", "1", str(int(gate))],
                "D feature and shape gates",
            )
        v = next(rows)
        fields = v.split("\t")
        need(
            len(fields) == 10
            and fields[:2] == ["v", str(i)]
            and list(map(int, fields[2:6])) == [b, pairs, int(valid), int(eligible)],
            "fixture geometry",
        )
        vals.append(v + "\n")
        if traced:
            for lane in LANES:
                for letter in ("a", candidate):
                    avx = lane == "dispatch"
                    dense = letter == candidate and eligible and (avx or old)
                    striped = known or n > 16384
                    fed = n if striped else pairs
                    vec = 8 * (fed // 8) if avx else 0
                    chunks = (n + 16383) // 16384
                    counts = [
                        chunks,
                        fed - vec,
                        chunks * avx,
                        vec,
                        fed * int(dense),
                        n if n > 16384 and pairs < n else 0,
                        int(striped and not dense),
                        int(dense),
                        int(not dense),
                        pairs,
                    ]
                    if not old:
                        counts.extend(
                            [vec // 8, 0 if dense else b * b, int(dense), int(dense)]
                        )
                    if not valid:
                        counts = [0] * len(counts)
                    observed = next(rows).split()
                    need(
                        observed[:3] == ["r", str(i), letter + "_" + lane]
                        and list(map(int, observed[3:])) == counts,
                        "observed scorer counters",
                    )
        if not full:
            for prof in [i % 2, 1 - i % 2]:
                loops = (196608 + n - 1) // n
                pairs_ns = []
                for j in range(12):
                    names = order[(j + 5 * i + 7 * prof) % 12]
                    p = next(rows).split("\t")
                    need(
                        len(p) == 8
                        and p[:6] == list(map(str, ("p", i, prof, j, names, loops))),
                        "pair schedule",
                    )
                    t, u = map(int, p[6:])
                    need(t > 0 and u > 0, "sample duration")
                    pairs_ns.append((names, t, u))
                trials.append((n, ceiling, shape, b, eligible, prof, loops, pairs_ns))
    need(next(rows) == f"done\t{len(vals)}" and not list(rows), "record end")
    if full:
        need(
            len(vals) == 144 and sha("".join(vals).encode()) == VALUES,
            "J41 fixture and score words",
        )
    else:
        need(len(trials) == 152, "timed strata")
    return vals, trials


def pressure(record):
    # These four frozen sets contain exactly two completed, accepted lanes.
    pre = record["preamble"]
    series = [*pre, *record["samples"]]
    need(
        len(pre) == 2
        and len(series) > 2
        and pre[0]["t"] == 0
        and pre[1]["t"] >= 2_000_000_000
        and record["exit"] == 0
        and record["timeout"] is False,
        "observation preamble",
    )
    for p in series:
        need(
            p["lease_verified"] is True
            and p["hz"] == pre[0]["hz"]
            and p["disk_margin"] > 0
            and p["ram"] >= 5.5 * GIB
            and p["tmp"] >= 4.75 * GIB
            and p["ac"] == 1
            and p["topology"] == "2,14"
            and 0 < p["temp"] <= 87000
            and p["governor"] == "performance"
            and p["load100"] <= 650,
            "admission",
        )
    need(
        all(
            0 < b["t"] - a["t"] < 2_000_000_000 for a, b in zip(series[1:], series[2:])
        ),
        "sampling gap",
    )

    def interval(a, b, usage=None):
        ns = b["t"] - a["t"]
        delta = ns / 1e9
        tick = delta * a["hz"]
        allowed = 0.1 * tick + 3
        pin = b["pswpin"] - a["pswpin"]
        stall = b["psi"]["some"] - a["psi"]["some"]
        local, sibling = (
            sum(b["cpus"][cpu][j] - a["cpus"][cpu][j] for j in (0, 1, 2, 5, 6, 7))
            for cpu in ("cpu2", "cpu14")
        )
        need(
            a["pswpout"] == b["pswpout"]
            and a["oom_kill"] == b["oom_kill"]
            and 0 <= pin <= 8 * delta
            and 0 <= stall <= 1000 * delta
            and min(local, sibling) >= 0,
            "pressure",
        )
        if usage is None:
            need(local + sibling <= allowed, "preflight load")
        else:
            need(
                ns <= 35_000_000_000
                and usage["major"] == 0
                and usage["seconds"] >= 0.8 * delta
                and sibling <= allowed
                and local - usage["seconds"] * a["hz"] <= allowed,
                "worker load",
            )
        return dict(
            wall_ns=ns,
            swapin=pin,
            swapout=0,
            stall_us=stall,
            local_busy=local,
            sibling_busy=sibling,
            hz=a["hz"],
            reasons=[],
        )

    early = interval(*pre)
    late = interval(pre[1], series[-1], record["usage"])
    return dict(
        status="accepted",
        pre=early,
        worker=late,
        reasons=[],
        strict=early["swapin"] == late["swapin"] == 0,
    )


def statistics_for(trial, lane, arm):
    n, cap, shape, b, eligible, profile, loops, pairs = trial
    orders = ["A" + arm, arm + "A", "AX", "XA"]
    savings = {k: [] for k in orders}
    a_values = []
    candidate_values = []
    for order, first, second in pairs:
        a, other = (first, second) if order[0] == "A" else (second, first)
        savings[order].append(100.0 * (a - other) / a)
        if "X" not in order:
            a_values.append(a)
            candidate_values.append(other)
    need([len(q) for q in savings.values()] == [4, 4, 2, 2], "order balance")
    f, r, x, y = savings.values()
    measured = f + r
    center = median(measured)
    aa = median([abs(k) for k in x + y])
    threshold = max(5.0, 2 * aa)
    sign = 1 if center > 0 else -1
    agree = sum(v * sign > 0 for v in measured)
    direction = "unresolved"
    if (
        agree >= 7
        and median(f) * sign > 0
        and median(r) * sign > 0
        and abs(center) >= threshold
    ):
        direction = "saving" if sign > 0 else "slowdown"
    result = dict(
        profile="mixed" if profile else "fp32",
        n=n,
        cap=cap,
        b=b,
        shape=shape,
        loops=loops,
        A_ns=median(a_values) / loops,
        paired_pct=center,
        AA_abs_pct=aa,
        floor_pct=threshold,
        agree=agree,
        minimum_pct=min(measured),
        maximum_pct=max(measured),
        orders={k: median(v) for k, v in savings.items()},
        direction=direction,
    )
    result[arm + "_ns"] = median(candidate_values) / loops
    if arm == "C":
        result["dense"] = eligible
    else:
        result.update(shape_eligible=eligible, D_dense=eligible and lane == "dispatch")
    return result


def compare(tag, lane, summary, trials, strict):
    old = tag == OLD
    arm = "C" if old else "D"
    rows = [statistics_for(t, lane, arm) for t in trials]
    need(rows == summary["cases"] and strict == summary["strict"], "sample statistics")

    def bucket(q):
        if old:
            return "eligible" if q["dense"] else "fallback"
        return "dense" if q["D_dense"] else "ordinary"

    counts = Counter(bucket(q) + "/" + q["direction"] for q in rows)
    need(dict(counts) == summary["counts"], "direction counts")
    eligible = [q for q in rows if q["dense" if old else "shape_eligible"]]
    need(len(eligible) == 136, "shape strata")
    print(tag, lane, "strict", strict, dict(sorted(counts.items())))
    for k in (*SHAPES, "uniform8", "below"):
        if k == "below":
            group = [q for q in rows if not q["dense" if old else "shape_eligible"]]
        elif k == "uniform8":
            group = [q for q in eligible if q["shape"] == "uniform" and q["b"] == 8]
        else:
            group = [q for q in eligible if q["shape"] == k]
        c = dict(Counter(q["direction"] for q in group))
        need(len(group) == {"below": 16, "uniform8": 4}.get(k, 34), "subgroup size")
        if not old:
            need(
                summary["subgroups"][k]
                == dict(
                    n=len(group),
                    counts=c,
                    worst_pct=min(q["paired_pct"] for q in group),
                    best_pct=max(q["paired_pct"] for q in group),
                ),
                "subgroups",
            )
        if k in ("uniform8", "binary"):
            print(" ", k, dict(sorted(c.items())))
    (hot,) = [
        q
        for q in eligible
        if q["profile"] == "mixed"
        and q["n"] == 16385
        and q["cap"] == q["b"] == 8
        and q["shape"] == "hot"
    ]
    return [
        tag,
        lane,
        int(strict),
        arm,
        hot["A_ns"],
        hot[arm + "_ns"],
        hot["paired_pct"],
        hot["orders"]["A" + arm],
        hot["orders"][arm + "A"],
        hot["AA_abs_pct"],
        hot["floor_pct"],
        hot["agree"],
        hot["direction"],
    ]


def verify_table(table, lanes, old):
    arm = "C" if old else "D"
    terms = ["lane", "profile", "shape", "n", "cap", "bins"]
    terms.extend(["dense"] if old else ["shape_eligible", "D_dense"])
    terms.extend(
        [
            "loops",
            "A_ns",
            arm + "_ns",
            "paired_pct",
            "A" + arm + "_pct",
            arm + "A_pct",
            "AX_pct",
            "XA_pct",
            "AA_abs_pct",
            "floor_pct",
            "agree",
            "min_pct",
            "max_pct",
            "direction",
        ]
    )
    lines = ["\t".join(terms)]
    for lane in LANES:
        for q in lanes[lane]["cases"]:
            fields = [lane, q["profile"], q["shape"], q["n"], q["cap"], q["b"]]
            if old:
                fields.append(int(q["dense"]))
            else:
                fields.extend([int(q["shape_eligible"]), int(q["D_dense"])])
            fields.extend(q[k] for k in ("loops", "A_ns", arm + "_ns", "paired_pct"))
            fields.extend(q["orders"][k] for k in ("A" + arm, arm + "A", "AX", "XA"))
            fields.extend(
                q[k]
                for k in (
                    "AA_abs_pct",
                    "floor_pct",
                    "agree",
                    "minimum_pct",
                    "maximum_pct",
                    "direction",
                )
            )
            lines.append(
                "\t".join(
                    f"{x:.5f}" if isinstance(x, float) else str(x) for x in fields
                )
            )
    need(("\n".join(lines) + "\n").encode() == table, "table replay")


def check(files):
    need(set(files) == inventory(), "allowlist")
    hot = []
    for tag, (
        build_pin,
        checked_pin,
        s_pin,
        v_pin,
        table_pin,
        summary_pin,
    ) in PINS.items():
        old = tag == OLD
        root = J41 if old else J43
        manifest = MANIFEST[root]
        prefix = root + "/run-" + tag + "/"

        def member(name, pin=None):
            data = files[prefix + name]
            need(pin is None or sha(data) == pin, "member pin " + prefix + name)
            return data

        if old:
            build = json.loads(member("build.relative.json"))
            need(build["original"] == build_pin, "private build reference")
        else:
            build = json.loads(member("build.json", build_pin))
        need(
            build["build"] == "run-" + tag and build["manifest"] == manifest,
            "build provenance",
        )
        source_identity(files, root, build)
        checked = unpack(member("checked.json.xz", checked_pin))
        summary = unpack(member("summary.json.xz", summary_pin))
        for receipt in (checked, summary):
            need(
                receipt["build"] == build_pin and receipt["manifest"] == manifest,
                "manifest chain",
            )
        need(
            checked["cases"] == sha(inputs(True))
            and member("timed.plan") == inputs(False),
            "fixture plan",
        )
        for k in ("plain", "trace"):
            tab = member(k + ".check.tsv")
            need(tab == checked[k].encode(), "check bytes")
            vals, _ = routes(tab, old, "check", k == "trace")
        table = member("summary.tsv", table_pin)
        need(
            len(table.splitlines()) == 305
            and summary["table_sha256"] == table_pin
            and summary["checked"] == checked_pin
            and summary["tail"] == v_pin
            and len(summary["groups"]) == 2,
            "summary chain",
        )
        previous = checked_pin
        all_strict = True
        for index, (lane, group_pin) in enumerate(
            zip(LANES, (s_pin, v_pin), strict=True)
        ):
            base = f"groups/{index:03}-{lane}/"
            raw = member(base + "trial.tsv")
            if old:
                obj = json.loads(member(base + "group.relative.json"))
                need(
                    obj["original"] == group_pin and obj["raw_sha256"] == sha(raw),
                    "private group reference",
                )
            else:
                obj = unpack(member(base + "group.json.xz", group_pin))
                need(obj["raw"].encode() == raw, "group bytes")
            need(
                obj["manifest"] == manifest
                and obj["checked"] == checked_pin
                and obj["build"] == build_pin
                and obj["previous"] == previous
                and obj["plan"] == sha(inputs(False))
                and obj["mode"] == lane
                and obj["stderr"] == "",
                "group chain",
            )
            decision = pressure(obj["samples"])
            need(
                obj["decision"] == decision
                and summary["groups"][index]
                == dict(seq=index, mode=lane, receipt=group_pin, decision=decision),
                "pressure replay",
            )
            all_strict = all_strict and decision["strict"]
            warm, trials = routes(raw, old, lane)
            need(warm == vals[:76], "warm input or score drift")
            hot.append(
                compare(tag, lane, summary["lanes"][lane], trials, decision["strict"])
            )
            previous = group_pin
        verify_table(table, summary["lanes"], old)
        if not old:
            need(summary["both_strict"] == all_strict, "strict sensitivity")
    print("hot mixed 16385 rows, cap and effective bins 8")
    print(
        "tag lane strict candidate A_ns candidate_ns saving_pct forward_pct reverse_pct AA_abs_pct floor_pct agree direction"
    )
    for row in hot:
        print(*(f"{v:.5f}" if isinstance(v, float) else v for v in row))
    print(
        "Independent replay complete. Optional original J43 commands from the exported directory"
    )
    for tag, (build, checked, _, tail, _, summary) in PINS.items():
        if tag != OLD:
            print(
                "python3 -IB j43-scalar/study.py",
                MANIFEST[J43],
                "replay",
                tag,
                build,
                checked,
                tail,
                summary,
            )


def decode(data, pin):
    need(len(data) < 1 << 20 and sha(data) == pin, "outer witness pin")
    pack = unpack(data, 4 << 20)
    keys = inventory()
    need(
        set(pack) == {"schema", "files", "digests"}
        and pack["schema"] == 1
        and set(pack["files"]) == set(pack["digests"]) == keys
        and len({k.casefold() for k in keys}) == len(keys),
        "witness inventory",
    )
    files = {}
    for key in sorted(keys):
        body = pack["files"][key]
        need(isinstance(body, str), "payload type")
        if key.endswith(".xz"):
            binary = base64.b64decode(body, validate=True)
            need(base64.b64encode(binary).decode() == body, "binary encoding")
        else:
            binary = body.encode()
        need(
            len(binary) < 160_000 and sha(binary) == pack["digests"][key],
            "member digest",
        )
        files[key] = binary
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", help="fresh directory name in current directory")
    args = parser.parse_args()
    need(sys.version_info >= (3, 11), "Python 3.11+")
    path = Path(__file__).resolve().with_name("witness.json.xz")
    need(not path.is_symlink() and path.is_file(), "expected a regular witness")
    with path.open("rb") as f:
        files = decode(f.read(1 << 20), PIN)
    print("Witness SHA-256", PIN, len(files), "members")
    check(files)
    if args.export is None:
        return
    need(
        re.fullmatch("[a-z][a-z0-9_-]{0,47}", args.export),
        "single fresh directory name",
    )
    os.umask(0o077)
    dest = Path.cwd() / args.export
    dest.mkdir(mode=0o700)
    # Every output path is constructed by this script, independent of the
    # witness keys. No archive tool, executable bits or writes to existing files.
    for name in sorted(inventory()):
        output = dest / name
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        need(output.parent.resolve(strict=True) == output.parent, "export parent")
        with output.open("xb") as out:
            out.write(files[name])
    print("Exported to", args.export)


if __name__ == "__main__":
    main()
