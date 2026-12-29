"""Check recorded HM2/HM3 pilot data. Never execute programs in the archives."""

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
    "raw.json.xz": "087715d11ce7c58b98c67e86659612c36dd84246b880f1a03f58961b10ae7123",
    "runner.json.xz": "903412101193e681eae7f59b463625d1ff805a108def7cc9f22fd6e4c744eb35",
}
BASE = "4749185335e6c4c42d72e940a3028f11a61ddccd"
HM1 = "8ce6d4139efe8c91a7e1b4b9e0b28ea750d39f8c"
HM2 = "8775e07a37ef910e5f906e47be24912cf2e5c27e"
HM3 = "7f7c178c25e5236e092402dedf4e8697669f9d46"
STUDIES = {
    "hm2b": (
        "hm-lab",
        HM2,
        "ec943e8d9acf0d9169ffdafcb0b571dc6adf2414692db8d3dbda8f787c6574d2",
    ),
    "hm3a": (
        "hm3-lab",
        HM3,
        "b13191bb6473a77d7b083de7cc114ea658d2dfb549920cd8d95e3bfd6319d442",
    ),
}
ORDER = "gate ab0 aa0 aa1 ab1 aa2 ab2 ab3 aa3".split()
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

    for record in data["builds"].values():
        require(rev(record["source"] + "^{tree}") == record["tree"], "source tree")
    for parent, child in zip((BASE, HM1, HM2), (HM1, HM2, HM3), strict=True):
        require(rev(child + "^") == parent, "first parent")

    def diff(a, b):
        return set(
            git("diff", "--no-ext-diff", "--name-only", a, b).decode().splitlines()
        )

    require(
        diff(HM1, HM2) == {"src/rocm/precision_abi_smoke.cpp"}
        and diff(HM2, HM3)
        == {
            "src/rocm/launcher.hip",
            "tests/gpu/abi_consumers/finite_magnitude_test.cpp",
            "src/common/covariance_policy.hpp",
        },
        "delta scope",
    )
    for p, s in scripts.items():
        if p.startswith("src/common/"):
            require(git("show", BASE + ":" + p) == s.encode(), "probe header")
        if p.startswith("hip-two-bin/"):
            require(
                git("show", BASE + ":" + p.split("/", 1)[1]) == s.encode(),
                "measurement helper",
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
            "src/rocm",
            "src/common",
            "python",
            "crates/gafime-gpu-sys",
            "crates/gafime-py",
        ),
        "bridge scope",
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
        reps=21,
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
        add("zero-" + p, profile=p, graph=True)
        add("signal-" + p, 48, profile=p, target="signal")
        add("update-ulp-" + p, profile=p, graph=True, warm=4, reps=17)
        add("update-dense-" + p, profile=p, target="dense", warm=4, reps=17)
        add("gate-ulp-last-" + p, profile=p, graph=True)
        add("gate-ulp-mid-" + p, profile=p)
        add("gate-invalid-" + p, profile=p, graph=True)
        add("gate-signed-" + p, n=32769, profile=p, graph=True)
        add("gate-subnormal-" + p, n=8209, profile=p)
        add("gate-pairs-" + p, 24, 8197, 2, p, graph=True, metrics=MANY)
        add("gate-fifth-" + p, 6, 2049, 5, p)
        add(
            "gate-flat-draw-" + p, 4, 8193, profile=p, metrics=MANY, draws=3, graph=True
        )
    add("pairs24", 24, arity=2, graph=True, warm=3, reps=7)
    add("joint-0", metrics=MANY)
    add("joint-3", metrics=MANY, draws=3, warm=3, reps=7)
    add("flat64", 48, cap=64)
    add("large", 4, 262147)
    add("last", 48)
    add("late", 48, graph=True)
    add("dense", 48, target="dense")
    add("update-large", 4, 262147, graph=True, warm=4, reps=15)
    add("update-last", graph=True, warm=4, reps=17)
    add("update-signal", target="signal", warm=4, reps=17)
    return specs


def check_direct(data, manifest):
    require(
        manifest["probe"] == {k: sha(v.encode()) for k, v in data["abi"].items()},
        "ABI output",
    )
    original = data["abi"]["original"].splitlines()
    require(
        original[-1] == "DONE" and sum(s.startswith("CASE ") for s in original) == 24,
        "direct cases",
    )
    lines = data["abi"]["tail"].splitlines()
    require(lines[-1] == "TAILEND" and len(lines) == 27, "tail length")
    observed = {}
    for decl, record in zip(lines[:-1:2], lines[1::2], strict=True):
        prefix, kind, count = decl.split()
        require(prefix == "TAIL", "tail header")
        if kind == "invalid":
            require(record == "KEPT", "invalid replacement")
            continue
        words = record.split()
        require(
            words[0] == "TAILBITS"
            and len(words) == 4 * (int(count) + 24) + 3
            and words[1] == words[-1] == "c08f380000000000",
            "tail bounds",
        )
        mi = words[3:-1:4]
        require(mi == words[5:-1:4], "duplicate tail MI")
        if kind in ("ones", "signed"):
            require(set(mi) == {"0" * 16}, "tail zero")
        observed[(kind, count)] = words
    require(observed["restored", "257"] == observed["binary", "257"], "tail restore")


def identities(tag, data, scripts):
    folder, candidate, summary = STUDIES[tag]
    study = data["studies"][tag]
    m = study["manifest"]
    require(sha(study["summary"].encode()) == summary, "summary digest")
    require(
        m["sources"] == [BASE, candidate] and m["core"] == data["common"]["core"],
        "build pair",
    )
    for file, h in m["scripts"].items():
        require(sha(scripts[f"ops/{folder}/{file}"].encode()) == h, "worker program")
    for file, h in m["prior"].items():
        if file in scripts:
            require(sha(scripts[file].encode()) == h, "helper program")
    require(
        len(data["anchor"]["gates"]) == 30 and proof(data["anchor"]) == m["anchor"],
        "installed anchor",
    )
    check_direct(data, m)
    libs = {}
    a = data["builds"][BASE]
    for key, commit in zip("AB", m["sources"], strict=True):
        lib = data["builds"][commit]
        seal = "".join(f"{h}  {name}\n" for name, h in sorted(lib["files"].items()))
        require(
            sha(seal.encode()) == lib["seal"]
            and lib["source"] == commit
            and lib["sha"] == lib["files"]["libgafime_rocm_v1.so"]
            and lib["args"] == a["args"]
            and lib["tools"] == a["tools"]
            and "-DCMAKE_HIP_ARCHITECTURES=gfx1150" in lib["args"],
            "payload seal",
        )
        libs[key] = lib["sha"]
    require(libs["A"] != libs["B"], "identical arms")
    return libs


def guard(row, name):
    records = row["guard"]
    lo, hi = records[0], records[-1]

    def stamp(r):
        return int(datetime.fromisoformat(r["ts"]).timestamp()) * 10**9

    require(
        all(q["name"] == name for q in records)
        and lo["event"] == "start"
        and hi["event"] == "finish"
        and all(q["event"] == "sample" for q in records[1:-1])
        and stamp(lo) <= row["start"] < row["stop"] < stamp(hi) + 10**9,
        "guard interval",
    )
    require(
        lo["peak"] >= 0.04
        and lo["mem"] >= 3.8
        and int(lo["amd_busy"]) <= 25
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


def phase(data, tag, slot, row, libs, specs):
    study = data["studies"][tag]
    m = study["manifest"]
    gate = slot == "gate"
    placebo = slot.startswith("aa")
    index = -1 if gate else int(slot[-1])
    phase_name = "gate" if gate else slot[:2]
    gate_sha = None if gate else study["phases"][0]["private_record_sha"]
    layout = list("BA" if index in (1, 2) else "AB")
    require(
        row["phase"] == phase_name
        and row["index"] == index
        and row["layout"] == layout
        and row["gate"] == gate_sha
        and row["seed"] == 201,
        "launch plan",
    )
    guard_name = tag + "-" + slot
    guard(row, guard_name)
    if gate:
        require(len(row["direct"]) == 2, "direct gate")
    for i, (arm, w) in enumerate(zip(layout, row["workers"], strict=True)):
        require(
            w["dso"] == libs["A" if placebo else arm]
            and w["end"]["mappings_verified"]
            and w["end"]["maxrss_kib"] > 0,
            "mapped library",
        )
        if gate:
            require(
                w["anchor"] == dict(cases=30, hash=m["anchor"])
                and row["direct"][i]["library"] == libs[arm]
                and row["direct"][i]["checks"] == m["probe"],
                "worker anchors",
            )
    peak = row["controller_maxrss_kib"] + sum(
        w["end"]["maxrss_kib"] for w in row["workers"]
    )
    require(0 < peak < 3.8 * 2**20, "RSS")
    rng = random.Random(902011 + index)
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
        changing = name.startswith("update-")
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
                    len(ns) == reps * (2 if changing else 1)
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
            cuts = (
                [(".forward", slice(None, None, 2)), (".restore", slice(1, None, 2))]
                if changing
                else [("", slice(None))]
            )
            for suffix, segment in cuts:
                a, b = (median(samples[arm][segment]) / 1000 for arm in "AB")
                results.setdefault(name + suffix, []).append((a, b, a / b))
    require(calls == (0 if gate else 5048) and last <= row["stop"], "call coverage")
    seconds = (row["stop"] - row["start"]) / 1e9
    line = f"{phase_name} {index} {row['private_record_sha']} {seconds:.2f}s {peak / 2**20:.2f}GiB {guard_name}"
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


def compare(data, scripts, tag, specs):
    libs = identities(tag, data, scripts)
    study = data["studies"][tag]
    records = study["phases"]
    require(
        all(x["stop"] <= y["start"] for x, y in zip(records, records[1:])),
        "launch overlap",
    )
    lines = []
    runs = {"ab": [], "aa": []}
    for slot, row in zip(ORDER, records, strict=True):
        line, values = phase(data, tag, slot, row, libs, specs)
        lines.append(line)
        if values:
            runs[slot[:2]].append(values)
    lines.extend(
        [
            "us per call. Medians over paired rounds within launch, then across launches",
            "case                          main       HM      A/B         launch range wins  A/A    A/A range",
        ]
    )
    report = {}
    for name in sorted(runs["ab"][0]):
        a, p = (summarize(runs[k], name) for k in ("ab", "aa"))
        report[name] = {"ab": a, "aa": p}
        lines.append(
            f"{name:<27} {a['a_us']:8.2f} {a['b_us']:8.2f} {a['ratio']:6.3f} "
            f"{a['low']:6.3f}–{a['high']:6.3f} {a['wins']}/4 "
            f"{p['ratio']:6.3f} {p['low']:6.3f}–{p['high']:6.3f}"
        )
    lines.append("PASS 50 typed fixtures 4 AB 4 AA guard=True live=True")
    require(
        len(report) == 35 and "\n".join(lines) + "\n" == study["summary"],
        "original summary bytes",
    )
    return report


def validate(data, scripts, inputs=False):
    require(data["format"] == 1 and set(data["studies"]) == set(STUDIES), "format")
    for name, source in scripts.items():
        if name.endswith(".py"):
            ast.parse(source, filename=name)
    env = data["common"]
    device = env["device"]
    require(
        env["cpus"] == [2, 3]
        and device["name"] == "AMD Radeon 890M Graphics"
        and (device["compute_major"], device["compute_minor"], device["warp_size"])
        == (11, 5, 32)
        and device["integrated"]
        and env["graph"]["supported"],
        "physical scope",
    )
    specs = design()
    require(set(specs) == set(data["proofs"]) and len(specs) == 50, "proof coverage")
    for name, (c, _, _) in specs.items():
        p = data["proofs"][name]
        require(c == p["case"] and name == p["name"], "fixture declaration")
        ORACLE["verify"](p)
        if inputs:
            ORACLE["regenerate"](p)
    return {tag: compare(data, scripts, tag, specs) for tag in STUDIES}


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
        for tag in STUDIES:
            print(tag)
            print("\n".join(data["studies"][tag]["summary"].splitlines()[9:-1]))
        print(
            "PASS 2 gates, 50 proofs, 16 timing launches, 80768 public calls, both summaries"
        )
        print(
            f"Git checked={bool(args.git)}, Core bridge checked={core_checked}, NumPy regenerated={args.inputs}"
        )


if __name__ == "__main__":
    main()
