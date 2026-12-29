"""Offline cal3 evidence replay. No payload or archived program is loaded as code."""

import argparse
import collections
import datetime
import hashlib
import itertools
import json
import lzma
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ARMS = "ABCDEF"
SEALS = {
    "raw": "33c2e5ad0678bca11d63b5decc1466e6a8d21534875cd789580803652e01f708",
    "runner": "34e78bed7195e81275162051c088b7700fd13f220269fc38d9f20a98153ab98f",
    "asm": "ff624bbd67bdce275b4e3a12dd0afb84ef2f6506a0d7f02d77b0a0b917f6f831",
}
GATE = "ed091d5622091db67355c41f8f26994bec60a51c39b28e8331c3cd871f5110a7"
DSO = "libgafime_rocm_v1.so"
SCENES = ("update dense", "update flat", "update last", "upload dense")
PAIRS = ("A/E", "A/F", "A/B", "C/D", "A/C", "B/D", "D/E")


def need(condition, name):
    if not condition:
        raise ValueError(name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(name):
    data = (ROOT / (name + ".json.xz")).read_bytes()
    need(sha(data) == SEALS[name], name + " digest")
    return json.loads(lzma.decompress(data))


def check_build(gate, sources, asm):
    build, manifest = gate["build"], gate["manifest"]
    need(list(manifest) == list(build["arms"]) == list(ARMS), "arm set")
    for k, h in (build["headers"] | build["script"]).items():
        need(sha(sources[k].encode()) == h, "probe sources")
    need(
        sha(sources["design.py"].encode()) in sources["experiment.py"]
        and "f6c276e355f78b72a4bc5e3912680ae8a9dfb774e2af3995d48d6f4fa218c4e3"
        in sources["design.py"],
        "helper sources",
    )
    need(
        manifest["A"] == manifest["F"]
        and len({r["sha"] for r in manifest.values()}) == 5,
        "placebo",
    )
    for arm, m in manifest.items():
        need(
            build["arms"][arm] == m["source"] and m["sha"] == m["files"][DSO],
            "payload identity",
        )
        need(
            (m["args"], m["tools"]) == (manifest["A"]["args"], manifest["A"]["tools"]),
            "flags",
        )
        proof = "".join(f"{v}  {k}\n" for k, v in sorted(m["files"].items()))
        need(sha(proof.encode()) == m["seal"], "payload receipt")
        if arm == "F":
            continue
        if arm != "A":
            patch = sources[arm + ".patch"]
            paths = re.findall(r"^\+\+\+ b/(.+)$", patch, re.M)
            need(
                "src/rocm/launcher.hip" in paths
                and len(paths) == (6 if arm == "E" else 1),
                "patch scope",
            )
        need(asm[arm]["library"] == m["sha"], "assembly binding")
        functions = asm[arm]["functions"]
        pack = functions["build_feature_major_host<float, false"]
        loop = pack["loop"]
        need(
            loop["size"] == 61
            and int(loop["address"], 16) == int(pack["address"], 16) + 0x910
            and loop["sha256"]
            == "984b3116a81b9d20eaf4d5336b43eff73bbe58068560efae3f4700cc08923f0f"
            and len(pack["selected"]) == 18,
            "packing loop",
        )
        update = functions["precision_update_target_typed<double, double"]["selected"]
        if arm in "AC":
            need(
                any("maxsd" in x and "[rsp" in x for x in update)
                and any("movsd QWORD PTR [rsp" in x for x in update),
                "stack max",
            )
        else:
            leaf = functions[
                "precision_target_facts<double>"
                if arm == "E"
                else "control_magnitude<double>"
            ]
            need(
                any(x.endswith("call " + leaf["address"][2:]) for x in update)
                and any("maxsd xmm2,xmm0" in x for x in leaf["selected"]),
                "leaf max",
            )


def gate_rows(lines):
    layout = itertools.product((81923, 4099), (3, 1), range(8), range(3), range(2))
    need(len(lines) == 192, "gate size")
    for idx, ((n, p, i, g, j), line) in enumerate(zip(layout, lines, strict=True)):
        t = line.split()
        need(
            len(t) == 14
            and t[0] == "S"
            and list(map(int, t[1:10])) == [p, i, g, int(g > 0), j, j, 1, j, 0],
            "gate order/flags",
        )
        need(not g or t[5:] == lines[idx - 2 * g].split()[5:], "graph replay")
        fmt, width = (">d", 8) if p == 3 else (">f", 4)
        values = [
            struct.unpack(fmt, int(s, 16).to_bytes(width, "big"))[0] for s in t[10:]
        ]
        need(all(map(math.isfinite, values)), "gate metrics")
        need(n != 81923 or t[11] == t[12], "duplicate MI")
        if i in (0, 5, 7):
            need(t[12] == "0", "constant MI sign")
        if i == 1 and j == 1:
            reference = ((n - 1) * math.log1p(1 / (n - 1)) + math.log(n) - 0.5) / (
                n * math.log(2)
            )
            need(abs(values[2] - reference) < (2e-6 if p == 1 else 5e-13), "rare class")


def order(i):
    seq = "".join(chr(65 + (ord(x) - 65 + i) % 6) for x in "ABFCED")
    return seq[::-1] if i >= 6 else seq


def parse(lines, seed):
    result = {}
    cases = itertools.product((3, 1), ((seed + offset) % 4 for offset in range(4)))
    need(len(lines) == 16, "trace size")
    for (p, k), t, c in zip(cases, lines[::2], lines[1::2], strict=True):
        a, b = t.split(), c.split()
        need(a[:3] == ["T", str(p), str(k)] and b[:3] == ["C", *a[1:3]], "case order")
        ns = list(map(int, a[3:]))
        need(len(ns) == 61 and min(ns) > 0 and len(b) == 5, "timing")
        (cycles, en, run), (ins, en2, run2) = [
            list(map(int, v.split("/"))) for v in b[3:]
        ]
        need(min(cycles, ins, en) > 0 and en == run == en2 == run2, "PMU group")
        result[p, k] = (median(ns) / 1000, cycles / 32, ins / 32)
    return result


def check_guard(log, name):
    lo, hi = log[0], log[-1]
    times = [int(datetime.datetime.fromisoformat(r["ts"]).timestamp()) for r in log]
    need(
        all(r["name"] == name for r in log)
        and times == sorted(times)
        and [r["event"] for r in log]
        == ["start"] + ["sample"] * (len(log) - 2) + ["finish"]
        and hi["rc"] == 0
        and hi["reason"] is None
        and abs(times[-1] - times[0] - hi["elapsed"]) < 1,
        "resource guard",
    )
    need(
        lo["free"] - lo["peak"] > lo["soft"]
        and hi["mindisk"] > lo["soft"]
        and lo["ram"] - lo["mem"] >= 3
        and hi["minram"] >= 3
        and int(lo["amd_busy"]) <= 25
        and float(lo["psi"].split("=")[1]) < 2,
        "headroom",
    )
    return times[0] * 10**9, (times[-1] + 1) * 10**9


def replay(raw, sources, asm):
    check_build(raw["gate"], sources, asm)
    phases = ["hmc29c-2"] * 2 + ["hmc29d-0"] * 5 + ["hmc29d-1"] * 5
    return measurements(raw, GATE, ARMS, "hmc29c-1", phases, 201)


def measurements(raw, gate_hash, gate_order, gate_phase, phases, seed):
    original, gate, runs = raw["original"], raw["gate"], raw["runs"]
    need(original["gate.json"] == gate_hash and len(runs) == 12, "gate and blocks")
    limits = {name: check_guard(log, name) for name, log in raw["guard"].items()}
    previous = 0
    blocks = []
    for i in range(-1, 12):
        if i == -1:
            seq = gate_order
            items = gate["proof"]
            name = gate_phase
        else:
            r = runs[i]
            seq = order(i)
            need(
                r["gate"] == gate_hash and r["index"] == i and r["sequence"] == seq,
                "block order",
            )
            items = r["results"]
            name = phases[i]
            blocks.append({})
        start, end = limits[name]
        need(sorted(items) == list(ARMS), "missing arm")
        for arm in seq:
            item = items[arm]
            before, after = item["before"]["t"], item["after"]["t"]
            need(
                not item["stderr"]
                and start <= before < after < end
                and previous < before,
                "launch window",
            )
            previous = after
            if i == -1:
                gate_rows(item["lines"])
                need(item["lines"] == items["A"]["lines"], "gate parity")
            else:
                blocks[-1][arm] = parse(item["lines"], seed + i)
        if i >= 0:
            encoded = json.dumps(r, sort_keys=True, allow_nan=False).encode()
            need(sha(encoded) == original[f"r{i}.json"], "original run bytes")
    pairs = collections.Counter()
    positions = collections.Counter()
    for r in runs:
        seq = r["sequence"]
        pairs.update(itertools.pairwise(seq))
        positions.update(enumerate(seq))
    need(
        len(pairs) == 30
        and len(positions) == 36
        and set([*pairs.values(), *positions.values()]) == {2},
        "counterbalance",
    )
    return blocks


def compare_git(root, manifest, sources):
    def git(*args):
        return subprocess.run(
            ["git", "--no-replace-objects", "-C", root, *args],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"},
            capture_output=True,
            check=False,
        )

    base = manifest["A"]["source"]
    for arm in "ABCDE":
        rev = manifest[arm]["source"]
        result = git("rev-parse", "--verify", rev + "^{tree}")
        if result.returncode:
            need(arm != "A", "baseline unavailable")
            print(f"{arm} {rev} unavailable locally, see {arm}.patch", file=sys.stderr)
            continue
        need(result.stdout.decode().strip() == manifest[arm]["tree"], "tree " + arm)
        if arm in "BCD":
            need(
                git("rev-list", "--parents", "-n1", rev).stdout.decode().split()
                == [rev, base],
                "parent",
            )
        if arm != "A":
            # Verify patched blob identities without depending on Git's diff heuristic.
            patch = sources[arm + ".patch"]
            changes = (
                git("diff", "--name-only", "--no-renames", base, rev)
                .stdout.decode()
                .splitlines()
            )
            index = re.findall(
                r"^index ([a-f0-9]{40})\.\.([a-f0-9]{40}) 100644\n--- a/(.+)$",
                patch,
                re.M,
            )
            need([path for _, _, path in index] == changes, "changed paths")
            for old, new, path in index:
                for commit, oid in ((base, old), (rev, new)):
                    need(
                        git("rev-parse", commit + ":" + path).stdout.decode().strip()
                        == oid,
                        "patch blob",
                    )
        print(f"{arm} {rev} verified", file=sys.stderr)


def table(
    blocks,
    pairs=PAIRS,
    title="Direct ROCm ABI measurements",
    note="Arm F repeats A in a fresh process.",
):
    yield "# " + title
    yield ""
    yield "Medians of 12 launches per arm. Each time is in µs and each count is per call."
    yield "The PMU measured separate iterations. " + note
    yield ""
    yield "| Profile | Operation | Statistic | A | B | C | D | E | F |"
    yield "|---|---|---|---:|---:|---:|---:|---:|---:|"
    grid = list(itertools.product((3, 1), range(4)))
    for key in grid:
        p, k = key
        for field, stat in enumerate(("µs", "cycles", "instructions")):
            values = [median(b[a][key][field] for b in blocks) for a in ARMS]
            cells = " | ".join(f"{v:.0f}" if field else f"{v:.2f}" for v in values)
            yield f"| FP{64 if p == 3 else 32} | {SCENES[k]} | {stat} | {cells} |"
    yield ""
    yield "## Paired wall times"
    yield ""
    yield "Each cell gives the median numerator/denominator ratio and the count above 1 out of 12."
    yield "Above 1 means the denominator arm was faster. Ranges are observed minima and maxima."
    yield ""
    yield (
        "| Profile | Operation | "
        + " | ".join(pairs)
        + f" | {pairs[0]} range | {pairs[1]} range |"
    )
    yield "|---|---|" + "---:|" * (len(pairs) + 2)
    for key in grid:
        p, k = key
        ratios = [[b[s[0]][key][0] / b[s[-1]][key][0] for b in blocks] for s in pairs]
        cells = [f"{median(r):.3f} ({sum(v > 1 for v in r)})" for r in ratios]
        cells.extend(f"{min(r):.3f}–{max(r):.3f}" for r in ratios[:2])
        yield f"| FP{64 if p == 3 else 32} | {SCENES[k]} | " + " | ".join(cells) + " |"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--git", type=Path, help="check baseline and locally available arm objects"
    )
    actions = p.add_mutually_exclusive_group()
    actions.add_argument(
        "--table", action="store_true", help="render RESULTS.md to stdout"
    )
    actions.add_argument("--source", help="emit one pinned source or patch as text")
    args = p.parse_args()
    raw, sources, asm = map(unpack, SEALS)
    blocks = replay(raw, sources, asm)
    if args.git:
        compare_git(args.git, raw["gate"]["manifest"], sources)
    if args.source:
        if args.source not in sources:
            p.error("choose a file from " + ", ".join(sorted(sources)))
        sys.stdout.buffer.write(sources[args.source].encode())
    elif args.table:
        print("\n".join(table(blocks)))
    else:
        need(
            ("\n".join(table(blocks)) + "\n").encode()
            == (ROOT / "RESULTS.md").read_bytes(),
            "results",
        )
        print(
            "PASS cal3 · 1,152 rows · 12 × 6 launches · 35,136 calls timed · 576 PMU groups · table"
        )


if __name__ == "__main__":
    main()
