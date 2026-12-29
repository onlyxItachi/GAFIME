"""Offline CUDA target-source study. No archived code executes."""

import argparse
import ast
from datetime import datetime
from hashlib import sha256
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
sys.path.insert(0, str(ROOT))
import dma  # noqa: E402

SIBLING = ROOT.parent / "v1.1-cuda-target-scan"
PINS = {
    "cm2": "59759c94c5d232b61cbc21fc316402d06bde8d6d3a39f70b05a030cfa56ec5ef",
    "dma": "b16b2e5e15a2a71d4b25390f77b889d75c4729201d3bcfa1123183d541a90450",
    "runner": "353a1108b0ae298b71a151d4d461b938d518f5663192bf29c945c8ae4079a981",
}
SUMMARY = "a252f9bb8ba8a55872a3cfa8e9bf61c65badb17dd5e2b6651f22f1ecf450bd0f"
GATE = "e5e33789c7357b9acba9941546ccfacad16baa0e8e609409ed70bce30ed95ae7"
CM2 = "8741c80b615238910a020ecff42185e94037f9ef"
HM3_SEAL = "310493670dd70a484031cdd7cbf8c40fe78b8c4a96c23169c611a7cb14755b43"
CM2_SEAL = "0b72549acf3cce38a10af3065866667c4ccd98dadb5119d10ec9b4425be0b3f2"
LIB = "libgafime_cuda_v1.so"
need = dma.need


def sha(b):
    return sha256(b).hexdigest()


def load(name):
    data = (ROOT / (name + ".json.xz")).read_bytes()
    need(sha(data) == PINS[name], "packet digest")
    return json.loads(lzma.decompress(data))


def sibling(path):
    # Use the same declared cases and independent statistical oracle as CM1.
    for f, h in {
        "replay.py": "2eba110edcb450639b8dfcea11dc42b393999a9a0e7dfbfac396c22af76c4493",
        "oracle.py": "4f85f6680fbc506a510aea6fffd1cdca899f586b9e8b41759b72dfdd057c576b",
    }.items():
        need(sha((path / f).read_bytes()) == h, "CM1 verifier source")
    return runpy.run_path(str(path / "replay.py"))


def git_check(repo, s, prior, scripts, d, runner, insist):
    # The sibling checks the installed Core bridge, helpers and ancestry through CM1.
    core = s["git_check"](repo, prior, scripts, insist)

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo), *args],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"},
        )

    need(git("rev-parse", CM2 + "^").decode().strip() == s["CM1"], "CM2 parent")
    for arm in d["manifest"].values():
        commit = arm["source"]
        need(
            git("rev-parse", commit + "^{tree}").decode().strip() == arm["tree"], "commit tree"
        )
        for name, source in runner.items():
            if name.endswith(".hpp"):
                need(
                    git("show", commit + ":src/common/" + name) == source.encode(), "DMA header"
                )
    for tag, x, y in (
        ("HM3", s["BASE"], s["HM3"]),
        ("CM1", s["HM3"], s["CM1"]),
        ("CM2", s["CM1"], CM2),
    ):
        args = (
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--full-index",
            "--no-color",
            "--diff-algorithm=myers",
            "--indent-heuristic",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "-U3",
            x,
            y,
        )
        need(git(*args) == runner[tag + ".patch"].encode(), "patch")
    need(
        git("diff", "--no-ext-diff", "--name-only", s["CM1"], CM2)
        == b"src/cuda/precision_launcher.cu\n",
        "CM2 scope",
    )
    return core


def identity(data, d, runner, s, prior, scripts):
    m = data["manifest"]
    need(
        data["format"] == 2
        and sha(data["summary"].encode()) == SUMMARY
        and len(data["guards"]) == 4,
        "summary digest",
    )
    older = prior["manifest"]
    need(
        data["common"] == prior["common"]
        and m["core"] == older["core"]
        and m["cpu_deltas"] == older["cpu_deltas"]
        and m["helpers"] == older["helpers"]
        and m["arms"]["A"] == older["arms"]["A"],
        "bridge",
    )
    need(
        set(m["scripts"]) == set(older["scripts"])
        and all(sha(runner[k].encode()) == h for k, h in m["scripts"].items())
        and all(sha(scripts[k].encode()) == h for k, h in m["helpers"].items()),
        "harness",
    )
    for name, source in runner.items():
        if name.endswith(".py"):
            ast.parse(source, filename=name)
    libs = d["manifest"]
    need(
        libs["C"] == m["arms"]["B"]
        and libs["B"] == older["arms"]["B"]
        and len({v["sha"] for v in libs.values()}) == 3,
        "DMA bridge",
    )
    main = m["arms"]["A"]
    for label, rev, tree, seal, tar in (
        (
            "A",
            s["HM3"],
            "90ff5d6b9670750d8942350ebd291631569c7526",
            HM3_SEAL,
            "e1c0e309134dc143f6e30acd1424e1196ab630e5812372d5f61f12fded70c7cb",
        ),
        (
            "B",
            s["CM1"],
            older["arms"]["B"]["tree"],
            older["arms"]["B"]["seal"],
            older["arms"]["B"]["archive"],
        ),
        (
            "C",
            CM2,
            "fba4894682021b0f95231f75b62336fdc4c5a816",
            CM2_SEAL,
            "a17dd2abb152dfddfea16c0789a4ef0f507c5351a494dec0da6e3442723dd999",
        ),
    ):
        lib = libs[label]
        lines = "".join(f"{h}  {k}\n" for k, h in sorted(lib["files"].items()))
        need(
            lib["source"] == rev
            and lib["tree"] == tree
            and lib["archive"] == tar
            and lib["args"] == main["args"]
            and lib["tools"] == main["tools"]
            and lib["files"].keys() == main["files"].keys()
            and lib["sha"] == lib["files"][LIB]
            and lib["fill_symbols"] == (0 if label == "A" else 2)
            and lib["seal"] == seal == sha(lines.encode()),
            "native payload",
        )
    need(
        s["proof"](data["proofs"]) == s["proof"](prior["proofs"])
        and s["proof"](data["phases"][0]["controls"])
        == s["proof"](prior["phases"][0]["controls"]),
        "CM1 fixture parity",
    )
    need(data["phases"][0]["receipt"] == GATE, "CM2 gate identity")
    return {k: v["sha"] for k, v in m["arms"].items()}


def aggregate(name, ns):
    if name.startswith("cycle-"):
        fields = ("forward", "changed", "restore", "restored")
        out = {field: median(ns[j::4]) for j, field in enumerate(fields)}
        for j, field in ((0, "forward_total"), (2, "restore_total")):
            out[field] = median(ns[k] + ns[k + 1] for k in range(j, len(ns), 4))
        return out
    if name.startswith("update-"):
        return {"forward": median(ns[::2]), "restore": median(ns[1::2])}
    return {"": median(ns)}


def phase(row, slot, s, data, libs):
    gate = slot == "gate"
    i = -1 if gate else int(slot[-1])
    label = "gate" if gate else slot[:2]
    layout = list("BA" if i in (1, 2) else "AB")
    guard = "cm2ag-0" if gate else "cm2at-" + str(min(i, 2))
    need(
        (row["phase"], row["index"], row["seed"], row["layout"], row["gate"])
        == (label, i, 201, layout, None if gate else GATE),
        "phase",
    )
    s["guard"](data["guards"][guard], row, guard)
    for key in ("gpu_before", "gpu_after"):
        g = row[key]
        need(
            (g["name"], g["compute_cap"], g["driver_version"]) == (dma.GPU, "8.9", "620.70.10"),
            "device",
        )
    need(len(row["workers"]) == 2 and gate == (row["controls"] is not None), "worker count")
    peak = row["controller_maxrss_kib"]
    for arm, w in zip(layout, row["workers"], strict=True):
        last = w["end"]
        need(
            w["dso"] == libs["A" if label == "aa" else arm]
            and last["mappings_verified"] is True
            and last["maxrss_kib"] > 0,
            "mapped library",
        )
        if gate:
            need(w["controls"] == s["proof"](row["controls"]), "worker controls")
        peak += last["maxrss_kib"]
    need(0 < peak < 3.8 * 2**20, "RSS")
    rng = random.Random(912011 + i)
    specs = s["design"]()
    cases = [k for k in specs if gate or not k.startswith("gate-")]
    rng.shuffle(cases)
    need(len(cases) == len(row["cells"]) == (57 if gate else 33), "case count")
    out = {}
    end = row["start"]
    calls = 0
    for name, cell in zip(cases, row["cells"], strict=True):
        _, warm, reps = specs[name]
        h = s["proof"](data["proofs"][name])
        need(
            (name, warm, reps) == (cell["name"], cell["warm"], cell["reps"])
            and len(cell["initial"]) == 2
            and len(cell["blocks"]) == (0 if gate else 8),
            "cell",
        )
        setup = {}
        for arm, v in zip(layout, cell["initial"], strict=True):
            need(
                v["proof"] == h
                and end <= v["start"]
                and min(v["compile_ns"], v["first_ns"]) > 0
                and v["start"] + v["compile_ns"] + v["first_ns"] <= v["stop"],
                "setup",
            )
            end = v["stop"]
            setup[arm] = v
        start = rng.randrange(2)
        if gate:
            continue
        for part in ("compile", "first"):
            a, b = (setup[arm][part + "_ns"] / 1000 for arm in "AB")
            out[name + "." + part] = [(a, b, a / b)]
        stride = 4 if name.startswith("cycle-") else 2 if name.startswith("update-") else 1
        for j, first in enumerate((start, 1 - start, 1 - start, start)):
            collected = {}
            for k, worker in enumerate((first, 1 - first)):
                v = cell["blocks"][2 * j + k]
                need((v["round"], v["worker"], v["proof"]) == (j, worker, h), "proof binding")
                ns = v["ns"]
                need(
                    len(ns) == stride * reps
                    and all(type(x) is int and x > 0 for x in ns)
                    and end <= v["warm_start"] < v["start"]
                    and sum(ns) <= v["stop"] - v["start"],
                    "clock",
                )
                need(
                    len(v["cpu_before"]) == len(v["cpu_after"]) == 4
                    and all(
                        x <= y for x, y in zip(v["cpu_before"], v["cpu_after"], strict=True)
                    ),
                    "worker resources",
                )
                calls += len(ns)
                end = v["stop"]
                collected[layout[worker]] = aggregate(name, ns)
            for part in collected["A"]:
                a, b = (collected[arm][part] / 1000 for arm in "AB")
                out.setdefault(name + ("." + part if part else ""), []).append((a, b, a / b))
    need(end <= row["stop"] and calls == (0 if gate else 5064), "coverage")
    sec = (row["stop"] - row["start"]) / 1e9
    return f"{label} {i} {row['receipt']} {sec:.2f}s {peak / 2**20:.2f}GiB {guard}", out


def public(s, data, libs):
    records = data["phases"]
    need(
        len(records) == 7
        and all(x["stop"] <= y["start"] for x, y in zip(records, records[1:])),
        "launch order",
    )
    lines = []
    runs = {"ab": [], "aa": []}
    for key, rec in zip(s["ORDER"], records, strict=True):
        line, blocks = phase(rec, key, s, data, libs)
        lines.append(line)
        if blocks:
            runs[key[:2]].append(blocks)
    lines.extend(
        [
            "us per call. Medians over paired rounds within launch, then across launches",
            "case                          main      CM2      A/B         launch range wins  A/A    A/A range",
        ]
    )
    result = {}
    for name in sorted(runs["ab"][0]):
        result[name] = v = {k: s["summarize"](r, name) for k, r in runs.items()}
        if name.endswith((".first", ".compile")):
            continue
        a, p = v["ab"], v["aa"]
        lines.append(
            f"{name:<27} {a['a_us']:8.2f} {a['b_us']:8.2f} {a['ratio']:6.3f} "
            f"{a['low']:6.3f}–{a['high']:6.3f} {a['wins']}/4 "
            f"{p['ratio']:6.3f} {p['low']:6.3f}–{p['high']:6.3f}"
        )
    lines.append("PASS 57 typed fixtures 4 AB 2 AA guard=True live=True")
    need(
        len(result) == 121 and "\n".join(lines) + "\n" == data["summary"],
        "original public summary",
    )
    return result


def render(report):
    yield "# Installed client with baseline and CM2 CUDA payloads"
    yield ""
    yield "A loads the historical baseline and B loads CM2. The A/A comparison uses the baseline twice."
    yield "Each time is in µs. Ratios above 1 favor B. Brackets span the launch ratios."
    yield "See [the method](REPRODUCE.md) for details of the two studies and the differing arm labels."
    groups = [
        "Warm reports",
        "Target replacement",
        "Replacement with report",
        "Handle construction",
        "First report",
    ]
    for i, title in enumerate(groups):
        yield ""
        yield "## " + title
        yield ""
        yield "| Case | Baseline | CM2 | A/B [range] | Wins | A/A [range] |"
        yield "|---|---:|---:|---:|---:|---:|"
        for case, row in report.items():
            stem, _, op = case.partition(".")
            group = {"first": 4, "compile": 3}.get(
                op, 2 if stem.startswith("cycle-") else 1 if stem.startswith("update-") else 0
            )
            if i == group:
                a = row["ab"]
                ab, aa = (
                    f"{t['ratio']:.3f} [{t['low']:.3f}, {t['high']:.3f}]"
                    for t in (a, row["aa"])
                )
                yield f"| `{case}` | {a['a_us']:.2f} | {a['b_us']:.2f} | {ab} | {a['wins']}/4 | {aa} |"


def replay(args):
    s = sibling(args.cm1)
    old, scripts = s["load"]("raw.json.xz"), s["load"]("runner.json.xz")
    cm, d, runner = map(load, ("cm2", "dma", "runner"))
    # The CM1 oracle checks all typed words, permutations and controls. CM2's
    # complete observed gate must then be byte-identical after JSON encoding.
    s["validate"](old, scripts, args.inputs)
    libs = identity(cm, d, runner, s, old, scripts)
    if args.git:
        core = git_check(args.git, s, old, scripts, d, runner, args.require_core)
        print("Git verified, Core bridge checked =", core, file=sys.stderr)
    blocks, stop = dma.validate(d, runner)
    first = int(datetime.fromisoformat(cm["guards"]["cm2ag-0"][0]["ts"]).timestamp())
    need(stop < first, "interleaved studies")
    return {"public": public(s, cm, libs), "dma": dma.report(blocks)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cm1", type=Path, default=SIBLING, help="directory of the companion CM1 packet"
    )
    p.add_argument("--git", type=Path, help="check original local commits, headers and patches")
    p.add_argument("--require-core", action="store_true")
    p.add_argument(
        "--inputs", action="store_true", help="regenerate shared fixture bytes with NumPy"
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--render", choices=["public", "dma"])
    g.add_argument("--source", help="print one archived study source")
    g.add_argument(
        "--json", action="store_true", help="include all launch and native block estimates"
    )
    a = p.parse_args()
    if a.require_core and not a.git:
        p.error("--require-core requires --git")
    if a.source:
        files = load("runner")
        if a.source not in files:
            p.error("choose one of " + ", ".join(sorted(files)))
        sys.stdout.buffer.write(files[a.source].encode())
        return
    data = replay(a)
    if a.json:
        print(json.dumps(data, sort_keys=True, allow_nan=False))
        return
    for key, fn, name in (("public", render, "RESULTS.md"), ("dma", dma.render, "DMA.md")):
        body = ("\n".join(fn(data[key])) + "\n").encode()
        if a.render:
            if key == a.render:
                sys.stdout.buffer.write(body)
        else:
            need(body == (ROOT / name).read_bytes(), "generated " + name)
    if not a.render:
        print(
            "PASS 57 typed proofs + controls | 4 A/B + 2 A/A | 30,384 repeated calls | 121 rows"
        )
        print("PASS 3 DMA gates + 36 workers | 11,232 timed calls | 1,116 reports | 48 rows")
        print("Original CM2 summary, both tables, library seals and guard checks passed")
        print("Git check requested =", bool(a.git), "NumPy input regeneration =", a.inputs)


if __name__ == "__main__":
    main()
