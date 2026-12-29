"""Check recorded CM1 CUDA pilot data. Never execute programs in the archives."""

import argparse
import ast
from datetime import datetime
import json
import lzma
import os
from pathlib import Path
import random
import runpy
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(ROOT / "oracle.py"))
require, sha, proof = (ORACLE[k] for k in ("require", "sha", "proof"))
PINS = {
    "raw.json.xz": "bfd173410827466c3f3f116e0ee7402000b3838e5fa26ed9c786e264a1ed5f21",
    "runner.json.xz": "3ca5241d911bf7fe877e8e7964a91977ab345bc1d147937ae46bf7a4f0c99c33",
}
BASE = "4749185335e6c4c42d72e940a3028f11a61ddccd"
HM1 = "8ce6d4139efe8c91a7e1b4b9e0b28ea750d39f8c"
HM2 = "8775e07a37ef910e5f906e47be24912cf2e5c27e"
HM3 = "7f7c178c25e5236e092402dedf4e8697669f9d46"
CM1 = "3d961d5cb75b1f89993d146d0a540406539b9f3f"
SUMMARY = "80b3defbdedc19eba9b97db01d2c8fd6f8886c8b934bb7ad91acf81dda00e632"
ORDER = "gate ab0 aa0 aa1 ab1 ab2 ab3".split()
MI = "mutual_info"
MANY = ["pearson", MI, "r2", MI]


def load(name):
    b = (ROOT / name).read_bytes()
    require(sha(b) == PINS[name], "archive digest")
    return json.loads(lzma.decompress(b))


def git_check(repo, data, scripts, require_core):
    def git(*args, stdin=None):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo), *args],
            input=stdin,
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"),
        )

    def rev(arg):
        return git("rev-parse", "--verify", arg).strip().decode()

    for record in data["manifest"]["arms"].values():
        require(rev(record["source"] + "^{tree}") == record["tree"], "source tree")
    for parent, child in zip((BASE, HM1, HM2, HM3), (HM1, HM2, HM3, CM1), strict=True):
        require(rev(child + "^") == parent, "first parent")

    def diff(a, b):
        return set(
            git("diff", "--no-ext-diff", "--name-only", a, b).decode().splitlines()
        )

    require(
        diff(HM3, CM1)
        == {
            "src/cuda/precision_abi_smoke.cpp",
            "src/cuda/precision_launcher.cu",
            "src/cuda/precision_kernels.cu",
            "src/cuda/precision_kernels.cuh",
            "tests/gpu/cuda_descriptor_state_test.cu",
        },
        "CUDA delta scope",
    )
    require(
        diff(BASE, HM3)
        == {
            "src/common/covariance_policy.hpp",
            "src/rocm/kernels.hip",
            "src/rocm/kernels.hpp",
            "src/rocm/launcher.hip",
            "src/rocm/precision_abi_smoke.cpp",
            "tests/gpu/abi_consumers/finite_magnitude_test.cpp",
        },
        "shared predicate ancestry",
    )
    for p in ("time_covariance.py", "time_draw_axes.py"):
        require(
            git("show", BASE + ":tests/release_measure/" + p) == scripts[p].encode(),
            "helper",
        )
    core = data["common"]["core"]
    base = core["source"]
    if (
        git("cat-file", "--batch-check", stdin=(base + "\n").encode()).strip()
        == (base + " missing").encode()
    ):
        require(not require_core, "installed Core source missing")
        print(
            "Installed Core commit missing. Bridge tree and path comparison remain unchecked.",
            file=sys.stderr,
        )
        return False
    require(rev(base + "^{tree}") == core["tree"], "installed Core tree")
    require(
        not git(
            "diff",
            "--no-ext-diff",
            "--name-only",
            base,
            BASE,
            "--",
            "src/cuda",
            "src/common",
            "python",
            "crates/gafime-gpu-sys",
            "crates/gafime-py",
        ),
        "bridge scope",
    )
    require(
        sorted(p for p in diff(base, BASE) if p.startswith("crates/"))
        == data["manifest"]["cpu_deltas"],
        "Core deltas",
    )
    return True


def design():
    """Rebuild the schedules independently of the archived controller."""
    specs = {}

    def add(
        name,
        k=8,
        n=81923,
        arity=1,
        profile="mixed",
        target="constant",
        graph=False,
        metrics=None,
        draws=0,
        cap=96,
        warm=6,
        reps=17,
    ):
        specs[name] = (
            dict(
                name=target,
                cols=k,
                rows=n,
                arity=arity,
                profile=profile,
                graph=graph,
                metrics=metrics or [MI],
                draws=draws,
                cap=cap,
                repeats=1,
                seed=201,
            ),
            warm,
            reps,
        )

    for p in ("fp32", "mixed", "fp64"):
        add("flat-" + p, 48, profile=p)
        add("zero-" + p, profile=p, cap=2, graph=True)
        add("signal-" + p, 48, profile=p, target="signal")
        add("late-ulp-" + p, 12, profile=p, graph=True)
        add("update-ulp-" + p, profile=p, graph=True, warm=4, reps=13)
        add("update-dense-" + p, profile=p, target="dense", warm=4, reps=13)
        add("gate-ulp-last-" + p, profile=p, cap=2, graph=True)
        add("gate-signed-" + p, n=32769, profile=p, graph=True)
        add("gate-subnormal-" + p, n=8209, profile=p)
        add("gate-invalid-" + p, profile=p, graph=True)
        add("gate-pairs-" + p, 16, 8197, 2, p, graph=True, metrics=MANY)
        add("gate-fifth-" + p, 6, 2049, 5, p)
        add(
            "gate-flat-draw-" + p, 4, 8193, profile=p, metrics=MANY, draws=3, graph=True
        )
        add(
            "gate-tiny-" + p,
            3,
            32,
            profile=p,
            metrics=["pearson", "spearman", MI, "r2"],
            cap=2,
        )
    add("pairs24", 24, arity=2, graph=True, warm=3, reps=7)
    add("joint-0", metrics=MANY)
    add("joint-3", metrics=MANY, draws=3, warm=3, reps=7)
    add("flat64", 48, cap=64)
    add("flat2", 48, cap=2)
    add("flat-replay", 48, graph=True)
    add("large", 4, 262147)
    add("last", 48)
    add("dense", 48, target="dense")
    add("signal2", 48, target="signal", cap=2)
    add("small", 4, 128, cap=2)
    add("update-large", 4, 262147, graph=True, warm=4, reps=11)
    add("cycle-ulp", graph=True, warm=2, reps=7)
    add("cycle-dense", target="dense", graph=True, warm=2, reps=7)
    add("cycle-eager-ulp", warm=2, reps=7)
    return specs


def identities(data, scripts):
    m = data["manifest"]
    require(sha(data["summary"].encode()) == SUMMARY, "summary digest")
    require(
        m["core"] == data["common"]["core"]
        and m["core"]["source"] == "eaa8a14112fc89fda8863db86989034bdbc3c425"
        and m["core"]["wheel"]
        == "c5dedfadf776a97982ac6dc5dd1f39158321500c9d7d279d611c57f4459586ea"
        and data["common"]["script"] == m["scripts"]["fixture.py"],
        "installed Core",
    )
    pins = (
        m["scripts"]
        | m["helpers"]
        | {
            "before/fixture.py": "5447fe13f09147b361baf089ca4aecfd68a1bbbd3ecc9e29ec1459f9f1912a0a",
            "before/verify.py": "45eefe2b215a1c173c988494005d141db2d12a5e0579986c33935145dc46af46",
        }
    )
    require(pins == {k: sha(v.encode()) for k, v in scripts.items()}, "source digests")
    libs = {}
    a = m["arms"]["A"]
    for key, commit in zip("AB", (BASE, CM1), strict=True):
        lib = m["arms"][key]
        seal = "".join(f"{h}  {name}\n" for name, h in sorted(lib["files"].items()))
        require(
            sha(seal.encode()) == lib["seal"]
            and lib["source"] == commit
            and lib["sha"] == lib["files"]["libgafime_cuda_v1.so"]
            and lib["args"] == a["args"]
            and lib["tools"] == a["tools"]
            and "-DGAFIME_CUDA_ARCHITECTURES=89-real" in lib["args"]
            and "-DCMAKE_BUILD_TYPE=Release" in lib["args"]
            and lib["fill_symbols"] == (0 if key == "A" else 2),
            "payload seal",
        )
        libs[key] = lib["sha"]
    require(libs["A"] != libs["B"], "identical arms")
    return libs


def guard(records, row, name):
    lo, hi = records[0], records[-1]

    def stamp(r):
        return int(datetime.fromisoformat(r["ts"]).timestamp()) * 10**9

    require(
        all(q["name"] == name for q in records)
        and lo["event"] == "start"
        and hi["event"] == "finish"
        and all(q["event"] == "sample" for q in records[1:-1])
        and stamp(lo) <= row["start"] < row["stop"] < stamp(hi) + 10**9
        and all(stamp(x) <= stamp(y) for x, y in zip(records, records[1:])),
        "guard interval",
    )
    require(
        lo["peak"] >= 0.04
        and lo["mem"] >= 3.8
        and lo["cuda"] != "unavailable"
        and lo["compute"] == []
        and lo["ram"] - lo["mem"] >= 3
        and lo["free"] - lo["peak"] > lo["soft"]
        and float(lo["psi"].split("=")[1]) < 2
        and hi["mindisk"] > lo["soft"]
        and hi["minram"] >= 2
        and hi["rc"] == 0
        and hi["reason"] is None
        and hi["elapsed"] + 0.001 >= (row["stop"] - row["start"]) / 1e9
        and all(q["swap"] <= lo["swap"] + 1 for q in records),
        "guard budget",
    )


def phase(data, slot, row, libs, specs):
    gate = slot == "gate"
    placebo = slot.startswith("aa")
    index = -1 if gate else int(slot[-1])
    phase_name = "gate" if gate else slot[:2]
    gate_sha = None if gate else data["phases"][0]["receipt"]
    layout = list("BA" if index in (1, 2) else "AB")
    require(
        row["phase"] == phase_name
        and row["index"] == index
        and row["layout"] == layout
        and row["gate"] == gate_sha
        and row["seed"] == 201,
        "launch plan",
    )
    guard_name = "cm1b-t-0" if gate else f"cm1btim-{min(index, 2)}"
    guard(data["guards"][guard_name], row, guard_name)
    for sensor in ("gpu_before", "gpu_after"):
        d = row[sensor]
        require(
            d["compute_cap"] == "8.9"
            and d["driver_version"] == "620.70.10"
            and d["name"] == data["common"]["device"]["name"],
            "device telemetry",
        )
    require(gate == (row["controls"] is not None), "control slot")
    for arm, w in zip(layout, row["workers"], strict=True):
        require(
            w["dso"] == libs["A" if placebo else arm]
            and w["end"]["mappings_verified"]
            and w["end"]["maxrss_kib"] > 0,
            "mapped library",
        )
        if gate:
            require(w["controls"] == proof(row["controls"]), "worker control binding")
    peak = row["controller_maxrss_kib"] + sum(
        w["end"]["maxrss_kib"] for w in row["workers"]
    )
    require(0 < peak < 3.8 * 2**20, "RSS")
    rng = random.Random(912011 + index)
    names = [name for name in specs if gate or not name.startswith("gate-")]
    rng.shuffle(names)
    last = row["start"]
    calls = 0
    results = {}
    for name, cell in zip(names, row["cells"], strict=True):
        _, warm, reps = specs[name]
        digest = proof(data["proofs"][name])
        require(
            name == cell["name"] and (warm, reps) == (cell["warm"], cell["reps"]),
            "fixture order",
        )
        require(
            len(cell["initial"]) == 2 and len(cell["blocks"]) == (0 if gate else 8),
            "block count",
        )
        for setup in cell["initial"]:
            require(
                setup["proof"] == digest
                and last <= setup["start"]
                and min(setup["compile_ns"], setup["first_ns"]) > 0
                and setup["stop"] - setup["start"]
                >= setup["compile_ns"] + setup["first_ns"],
                "setup binding",
            )
            last = setup["stop"]
        first = rng.randrange(2)
        if gate:
            continue
        for key in ("compile", "first"):
            a, b = (cell["initial"][layout.index(a)][key + "_ns"] / 1000 for a in "AB")
            results[name + "." + key] = [(a, b, a / b)]
        cycle = name.startswith("cycle-")
        changing = name.startswith("update-")
        stride = 4 if cycle else 2 if changing else 1
        for j, i in enumerate((first, 1 - first, 1 - first, first)):
            samples = {}
            for pos, worker in enumerate((i, 1 - i)):
                b = cell["blocks"][2 * j + pos]
                ns = b["ns"]
                require(
                    b["proof"] == digest and b["worker"] == worker and b["round"] == j,
                    "block binding",
                )
                require(
                    len(ns) == reps * stride
                    and all(type(t) is int and t > 0 for t in ns)
                    and last <= b["warm_start"] < b["start"]
                    and b["stop"] - b["start"] >= sum(ns),
                    "timer",
                )
                require(
                    len(b["cpu_before"]) == 4
                    and all(
                        x <= y
                        for x, y in zip(b["cpu_before"], b["cpu_after"], strict=True)
                    ),
                    "worker resources",
                )
                calls += len(ns)
                last = b["stop"]
                samples[layout[worker]] = ns

            def aggregate(ns):
                if cycle:
                    phases = ("forward", "changed", "restore", "restored")
                    rows = {phase: median(ns[k::4]) for k, phase in enumerate(phases)}
                    for k, phase in ((0, "forward_total"), (2, "restore_total")):
                        rows[phase] = median(
                            x + y for x, y in zip(ns[k::4], ns[k + 1 :: 4], strict=True)
                        )
                elif changing:
                    rows = {"forward": median(ns[::2]), "restore": median(ns[1::2])}
                else:
                    rows = {"": median(ns)}
                return rows

            sa, sb = (aggregate(samples[arm]) for arm in "AB")
            for key in sa:
                a, b = sa[key] / 1000, sb[key] / 1000
                results.setdefault(name + ("." + key if key else ""), []).append(
                    (a, b, a / b)
                )
    require(calls == (0 if gate else 5064) and last <= row["stop"], "call coverage")
    seconds = (row["stop"] - row["start"]) / 1e9
    line = f"{phase_name} {index} {row['receipt']} {seconds:.2f}s {peak / 2**20:.2f}GiB {guard_name}"
    return line, results


def summarize(runs, name):
    rounds = [tuple(median(q) for q in zip(*r[name], strict=True)) for r in runs]
    a, b, ratios = zip(*rounds, strict=True)
    return dict(
        a_us=median(a),
        b_us=median(b),
        ratio=median(ratios),
        low=min(ratios),
        high=max(ratios),
        wins=sum(v > 1 for v in ratios),
        launches=rounds,
    )


def compare(data, scripts, specs):
    libs = identities(data, scripts)
    records = data["phases"]
    require(
        all(x["stop"] <= y["start"] for x, y in zip(records, records[1:])),
        "launch overlap",
    )
    lines = []
    runs = {"ab": [], "aa": []}
    for slot, row in zip(ORDER, records, strict=True):
        line, values = phase(data, slot, row, libs, specs)
        lines.append(line)
        if values:
            runs[slot[:2]].append(values)
    lines.extend(
        [
            "us per call. Medians over paired rounds within launch, then across launches",
            "case                          main      CM1      A/B         launch range wins  A/A    A/A range",
        ]
    )
    report = {}
    for name in sorted(runs["ab"][0]):
        a, p = (summarize(runs[k], name) for k in ("ab", "aa"))
        report[name] = {"ab": a, "aa": p}
        if name.endswith((".first", ".compile")):
            continue
        lines.append(
            f"{name:<27} {a['a_us']:8.2f} {a['b_us']:8.2f} {a['ratio']:6.3f} "
            f"{a['low']:6.3f}–{a['high']:6.3f} {a['wins']}/4 "
            f"{p['ratio']:6.3f} {p['low']:6.3f}–{p['high']:6.3f}"
        )
    lines.append("PASS 57 typed fixtures 4 AB 2 AA guard=True live=True")
    require(
        len(report) == 121 and "\n".join(lines) + "\n" == data["summary"],
        "original summary bytes",
    )
    return report


def validate(data, scripts, inputs=False):
    require(data["format"] == 1 and len(data["guards"]) == 4, "format")
    for name, source in scripts.items():
        if name.endswith(".py"):
            ast.parse(source, filename=name)
    env = data["common"]
    device = env["device"]
    require(
        env["cpus"] == [2, 3]
        and device["name"] == "NVIDIA GeForce RTX 4060 Laptop GPU"
        and (device["compute_major"], device["compute_minor"], device["warp_size"])
        == (8, 9, 32)
        and not device["integrated"]
        and device["runtime_version"] == 13050
        and env["graph"]["supported"],
        "physical scope",
    )
    specs = design()
    cells = data["proofs"]
    require(set(specs) == set(cells) and len(specs) == 57, "proof coverage")
    for name, (c, _, _) in specs.items():
        p = cells[name]
        require(c == p["case"] and name == p["name"], "fixture declaration")
        ORACLE["verify"](p)
        if inputs:
            ORACLE["regenerate"](p)
    for names in (
        ("flat-mixed", "flat2", "flat64", "flat-replay"),
        ("signal-mixed", "signal2"),
        ("joint-0", "joint-3"),
        ("cycle-ulp", "update-ulp-mixed", "cycle-eager-ulp"),
        ("cycle-dense", "update-dense-mixed"),
    ):
        require(len({tuple(cells[n]["inputs"]) for n in names}) == 1, "matched inputs")
        if "signal2" not in names:  # same X and y, different number of bins
            require(
                len({cells[n]["result"]["raw"] for n in names}) == 1, "matched results"
            )
    require(
        cells["flat-mixed"]["inputs"][0] == cells["signal-mixed"]["inputs"][0],
        "matched X",
    )
    ORACLE["controls"](data["phases"][0]["controls"], inputs)
    return compare(data, scripts, specs)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--git", type=Path, help="check local research commits and bridge paths"
    )
    cli.add_argument(
        "--require-core",
        action="store_true",
        help="fail if the historical Core commit is absent",
    )
    cli.add_argument(
        "--inputs", action="store_true", help="regenerate all fixture bytes with NumPy"
    )
    cli.add_argument(
        "--json", action="store_true", help="write per-launch medians to stdout"
    )
    args = cli.parse_args()
    data, scripts = load("raw.json.xz"), load("runner.json.xz")
    if args.require_core and not args.git:
        cli.error("--require-core requires --git")
    core_checked = (
        git_check(args.git, data, scripts, args.require_core) if args.git else False
    )
    report = validate(data, scripts, args.inputs)
    if args.json:
        print(json.dumps(report, allow_nan=False, sort_keys=True))
    else:
        print("\n".join(data["summary"].splitlines()[7:-1]))
        print(
            "PASS 57 proofs, gate controls, 6 timing launches, 30384 public calls, original summary"
        )
        print(
            f"Git checked={bool(args.git)}, Core bridge checked={core_checked}, NumPy regenerated={args.inputs}"
        )


if __name__ == "__main__":
    main()
