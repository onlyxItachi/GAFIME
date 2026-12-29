"""Replay the MI96 address-layout records with the adjacent mask study. CPU only."""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import subprocess
from types import ModuleType

ROOT = Path(__file__).resolve().parent
MASK = ROOT.parent / "v1.1-mi96-mask"
PIN = "a7022c801a0babbefbddb322881546d921fae7faa81cd0699bd895a1ca4044fe"
SOURCE = "df27d2f96643a12623245e03d4f31725e0f011ac"
TREE = "ca78d1f80f185c361dfa0b9058c3d1e5f781bc85"
CLIENT = "247f4f4451f26c62a00b876e70d5c90ac56fb4f2"
CLIENT_TREE = "9c1c269196808324b1de843a40821f5fbd2c73b8"
ARCHIVE = "8d8d69f8d71b2bd787e097f96c8bd88c7ebad7a798918bc7a35f67eb9fbba548"
DEVICES = ("cuda", "rocm")
LAYOUTS = ("linear", "xor", "mix")
IMAGE = "libgafime_rocm_v1.so.0.hip-amdgcn-amd-amdhsa--gfx1150"
READY = "All supplied device fields and response words matched."


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return sha256(data).hexdigest()


def valid(value):
    return bool(re.fullmatch("[0-9a-f]{64}", value) and int(value, 16))


def unique(items):
    result = dict(items)
    need(len(items) == len(result), "duplicate key")
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def read(path, limit=128 * 1024):
    need(
        path.resolve() == path and path.is_file() and 0 < path.stat().st_size <= limit,
        "file " + path.name,
    )
    with path.open("rb") as fp:
        raw = fp.read(limit + 1)
    need(0 < len(raw) <= limit, "size " + path.name)
    return raw


def pinned(path, digest):
    raw = read(path)
    need(sha(raw) == digest, "digest " + path.name)
    return raw


def checked_module(name, path, data):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def load():
    meta = decode(pinned(ROOT / "manifest.json", PIN))
    need(
        (
            meta["schema"],
            meta["source"],
            meta["tree"],
            meta["client"],
            meta["client_tree"],
        )
        == (1, SOURCE, TREE, CLIENT, CLIENT_TREE),
        "source pin",
    )
    raw = {name: pinned(ROOT / name, d) for name, d in meta["files"].items()}
    old = {
        name: pinned(MASK / name, p["sha256"]) for name, p in meta["neighbor"].items()
    }
    mask = checked_module("mi96_mask", MASK / "replay.py", old["replay.py"])
    mask_isa = checked_module(
        "mi96_mask_isa", MASK / "isa/verify.py", old["isa/verify.py"]
    )
    gate, earlier = mask.read()
    summary = mask.verify(gate, earlier)
    previous = gzip.decompress(old["isa/isa.json.gz"])
    need(sha(previous) == mask_isa.RECORD, "previous ISA")
    previous = decode(previous)
    mask_isa.compare(previous["rows"], gate, lambda *_: None)
    current = gzip.decompress(raw["isa.json.gz"])
    need(sha(current) == meta["isa"], "ISA record")
    return (
        meta,
        raw,
        mask,
        gate,
        earlier,
        summary,
        previous,
        decode(current),
        decode(raw["builds.json"]),
    )


def label(dev, layout):
    return f"joint-{dev}-{SOURCE[:10]}-off-{layout}"


def when(ts):
    stamp = datetime.fromisoformat(ts)
    need(stamp.tzinfo == timezone.utc, "UTC")
    return stamp


def check_builds(meta, gate, builds):
    need(set(builds) == set(DEVICES), "two backends")
    all_libs = set()
    for path, pin in gate["code"].items():
        if path in meta["code"] and not path.endswith(
            ("precision_kernels.cu", "kernels.hip")
        ):
            need(pin == meta["code"][path], "unchanged source " + path)
    for dev in DEVICES:
        need(set(builds[dev]) == set(LAYOUTS), "three layouts")
        standard = gate["builds"][dev]["off"]
        host_test = "mi96_joint_layout_test.cpp"
        cuda = dev == "cuda"
        kernel = "precision_kernels.cu" if cuda else "kernels.hip"
        so = f"libgafime_{dev}_v1.so"
        members = {
            so,
            "CMakeCache.txt",
            "build.ninja",
            "compile_commands.json",
            "exports",
            "resources",
        }
        if not cuda:
            members.update([IMAGE, so + ".0.host-x86_64-unknown-linux-gnu-"])
        tools = ("cmake", "gcc", "ninja") + (
            ("nvcc", "ptxas", "nvcc_sha256", "ptxas_sha256")
            if cuda
            else ("hipcc", "compiler_sha256")
        )
        for index, layout in enumerate(LAYOUTS):
            rec = builds[dev][layout]
            b, cmd, log = rec["build"], rec["commands"], rec["log"]
            need(
                (b["source"], b["tree"], b["archive"], b["arm"], b["layout"])
                == (SOURCE, TREE, ARCHIVE, "off", layout),
                "build identity",
            )
            need(
                b["kernel"] == meta["code"][f"src/{dev}/{kernel}"]["blob"]
                and b["helper"] == meta["files"][f"source/j30-{dev}.py.txt"],
                "kernel and builder",
            )
            need(all(b[t] == standard[t] for t in tools), "matched tools")
            need(
                set(b["files"]) == members
                and all(valid(h) for h in b["files"].values()),
                "build members",
            )
            need(
                valid(b["compiler_row_sha"]) and valid(rec["receipt"]),
                "original receipt",
            )
            # JL1 wraps the device project, turns off that project's test targets,
            # and adds an isolated host CTest. Walk options stay at their defaults.
            flags = standard["recipe"].copy()
            flags[3:3] = [f"-DDEVICE={dev}", f"-DLAYOUT={layout}"]
            enabled = "-DGAFIME_" + dev.upper() + "_BUILD_TESTS=ON"
            flags[flags.index(enabled)] = enabled[:-2] + "OFF"
            need(flags == b["recipe"], "CMake switches")
            need(
                set(cmd) == set(standard["commands"]) | {host_test}
                and cmd[host_test] == builds[dev]["linear"]["commands"][host_test]
                and "GAFIME_LOCAL_MI96_LAYOUT" not in cmd[host_test],
                "host test",
            )
            for name, reference in standard["commands"].items():
                words = cmd[name].split()
                if index:
                    for extra in (
                        f"-DGAFIME_LOCAL_MI96_LAYOUT={index}",
                        "-I<source>/tests/gpu/experiments/mi96_joint/..",
                    ):
                        need(words.count(extra) == 1, "layout define or include")
                        words.remove(extra)
                need(
                    words
                    == reference.replace("CMakeFiles/", "payload/CMakeFiles/").split(),
                    "device command " + name,
                )
            lib = b["files"][so]
            need(lib not in all_libs and lib != standard["lib"], "distinct library")
            all_libs.add(lib)
            need(
                log["rc"] == 0
                and valid(log["sha256"])
                and re.fullmatch(
                    r"1/1 Test #1: gafime_mi96_layout \.+\s+Passed\s+\d+\.\d+ sec",
                    log["ctest"],
                ),
                "host layout test",
            )
            need(
                log["success"]
                == " ".join(
                    (
                        "success",
                        SOURCE,
                        TREE,
                        ARCHIVE,
                        label(dev, layout),
                        lib,
                        rec["receipt"],
                    )
                ),
                "build confirmation",
            )
    need(len(all_libs) == 6, "build coverage")


def static_shapes(dev):
    arities = [0] if dev == "cuda" else range(1, 6)
    sizes = [0, 64, 96] if dev == "cuda" else [64, 96]
    keys = {
        f"{kind}-{arity}-{bins}"
        for kind in ("fff", "fdd", "ddd")
        for arity in arities
        for bins in sizes
    }
    return keys, {f"fdd-{a}-96" for a in arities}


def check_isa(meta, builds, records, previous):
    need(
        records["tools"] == previous["tools"]
        and records["protocol"] == meta["files"]["source/j30isa.py.txt"],
        "extractor identity",
    )
    rows = records["rows"]
    need(len(rows) == 6, "ISA arms")
    results = {}
    for pos, dev in enumerate(DEVICES):
        subset = rows[pos * 3 : pos * 3 + 3]
        default = previous["rows"][pos * 3]["functions"]
        keys, target = static_shapes(dev)
        need(subset[0]["functions"] == default, "linear control versus previous OFF")
        for layout, row in zip(LAYOUTS, subset, strict=True):
            rec = builds[dev][layout]
            files = rec["build"]["files"]
            need(
                (row["source"], row["tree"], row["arm"])
                == (SOURCE, TREE, label(dev, layout)),
                "ISA identity",
            )
            need(
                row["build"] == rec["receipt"]
                and row["lib"] == files[f"libgafime_{dev}_v1.so"],
                "disassembled library",
            )
            if dev == "rocm":
                need(row["gpu"] == files[IMAGE], "extracted image")
            funcs = row["functions"]
            need(set(funcs) == keys, "function coverage")
            for name, f in funcs.items():
                base = default[name]
                need(
                    f["symbol"] == base["symbol"] and valid(f["sha256"]),
                    "symbol identity",
                )
                need(f["resources"] == base["resources"], "resource drift")
                need(
                    type(f["instructions"]) is int
                    and f["instructions"] == sum(f["ops"].values()) > 0
                    and all(type(v) is int and v > 0 for v in f["ops"].values()),
                    "opcode tally",
                )
                if name not in target:
                    need(f == base, "untouched specialization")
        for left, right in combinations(subset, 2):
            changed = {
                key
                for key in keys
                if left["functions"][key]["sha256"] != right["functions"][key]["sha256"]
            }
            need(changed == target, "changed functions")
        results[dev] = {
            key: [r["functions"][key]["instructions"] for r in subset]
            for key in sorted(target)
        }
    return results


def guard(name, data):
    lines = data.decode().splitlines()
    first, last = map(ast.literal_eval, (lines[0], lines[-1]))
    need(
        first["name"] == last["name"] == name
        and (first["event"], last["event"]) == ("start", "finish"),
        "guard identity",
    )
    need(
        last["rc"] == 0
        and last["reason"] is None
        and first["compute"] == last["compute"] == [],
        "guard completion",
    )
    need(
        last["mindisk"] > last["soft"] == first["soft"] and last["minram"] > 2,
        "resource floors",
    )
    start, end = when(first["ts"]), when(last["ts"])
    need(
        start < end and abs((end - start).total_seconds() - last["elapsed"]) < 1.01,
        "guard clock",
    )
    return start, end, lines[1:-1]


def check_logs(meta, raw, builds, records, host):
    a, b, static = guard("j30isa", raw["logs/j30isa.txt"])
    c, _, parity = guard("jl30a", raw["logs/jl30a.txt"])
    need(b <= c, "capture order")
    for row in records["rows"]:
        dev, layout = row["arm"].split("-")[1::3]
        start, end = map(when, builds[dev][layout]["log"]["utc"])
        need(start < end <= a, "build chronology")
        keys, changed = static_shapes(dev)
        f = row["functions"][min(changed)]
        arm, count, digest, lines, res = static.pop(0).split(" ", 4)
        need(
            (arm, int(count), digest, int(lines), ast.literal_eval(res))
            == (
                row["arm"],
                len(keys),
                f["sha256"][:12],
                f["instructions"],
                f["resources"],
            ),
            "ISA transcript",
        )
        if layout != "linear":
            prefix, items = static.pop(0).split()
            need(
                prefix == "differs" and sorted(items.split(",")) == sorted(changed),
                "ISA difference log",
            )
    need(
        static == [f"digest {meta['isa']} {len(gzip.decompress(raw['isa.json.gz']))}"],
        "ISA seal",
    )
    # Reconstruct both SHA listings in acquisition order. Only the run directory
    # prefix on the twelve original file names has been replaced.
    sources = {"host/" + name: pin for name, pin in host["sources"].items()}
    sources["host/client"] = host["probe"]
    expected = [SOURCE, TREE, CLIENT, CLIENT_TREE, host["compiler"]]
    expected.extend(f"{sources[name]}  {name}" for name in sorted(sources))
    expected.extend(
        [
            meta["inputs"] + "  inputs",
            meta["neighbor"]["replay.py"]["sha256"] + "  replay.py",
        ]
    )
    sums = []
    for dev in DEVICES:
        for layout in LAYOUTS:
            rec = builds[dev][layout]
            base = "<run>/" + label(dev, layout) + "/"
            name = f"libgafime_{dev}_v1.so"
            line = meta["transcripts"][dev]["sha256"] + f"  {dev}-{layout}.out"
            expected.extend(
                [
                    rec["build"]["files"][name] + "  " + base + name,
                    rec["receipt"] + "  " + base + "build.json",
                    line,
                    READY,
                ]
            )
            sums.append(line)
    sums = sorted(sums, key=lambda line: line.split()[1]) + [
        meta["inputs"] + "  inputs"
    ]
    sums.extend(f"{sources[name]}  {name}" for name in sorted(sources))
    sums.append(sha(raw["logs/offline.txt"]) + "  offline.txt")
    need(raw["logs/live-sums.txt"] == ("\n".join(sums) + "\n").encode(), "output index")
    expected.append(sha(raw["logs/live-sums.txt"]) + "  live-sums.txt")
    need(expected == parity, "six original client confirmations")
    need(
        "g++ " + " ".join(host["flags"]) in raw["source/jlcheck1.sh.txt"].decode(),
        "client flags",
    )


def check_stream(mask, gate, dev, data):
    # The neighboring reader compares unsigned words and JSON types with
    # the device-specific baseline and rejects duplicate object keys.
    mask.compare(gate, dev, data)
    lines = data.splitlines()
    replies = iter(lines)
    need(decode(next(replies)) == gate["results"][dev]["hw"], "reported device")
    result = {}
    for name, (_, actions), _ in gate["plan"]:
        result[name] = [decode(next(replies)) for _ in range(len(actions) + 1)]
        need(next(replies) == b"true", "restoration")
    need(next(replies, None) is None and len(result) == 94, "complete transcript")
    need(
        all(
            item["first"] == item["replay"] == 1
            for group in result.values()
            for item in group
            if isinstance(item, dict) and "score" in item
        ),
        "observation flags",
    )
    need(
        mask.f.hashobj(result) == gate["results"][dev]["observed"]["off"],
        "original OFF responses",
    )
    return result


def check_device(meta, raw, mask, gate, summary):
    commands = list(mask.commands(gate))
    counts = Counter(s.split()[0] for s in commands)
    need(
        counts
        == dict(gate=94, end=94, step=80, null=52, exchange=14, reject=52, quit=1)
        and sha(("\n".join(commands) + "\n").encode()) == meta["inputs"],
        "client schedule",
    )
    profiles = Counter((cfg[0], cfg[7]) for _, (cfg, _), _ in gate["plan"])
    need(
        profiles == {(2, 96): 84, (1, 96): 4, (3, 96): 4, (2, 64): 2},
        "initial profiles",
    )
    # The prior offline text captured this host-only diagnostic before the
    # JL1 clients ran. Its low bits can depend on the host math library.
    capture = summary | {"current_host_words_match": True}
    trailer = "\nVerified both historical commits, trees and selected files.\nOffline verification only. No GPU execution or timing.\n"
    need(
        (json.dumps(capture, indent=2, sort_keys=True) + trailer).encode()
        == raw["logs/offline.txt"],
        "original baseline replay",
    )
    responses = {}
    for dev in DEVICES:
        data = gzip.decompress(raw[dev + ".jsonl.gz"])
        receipt = meta["transcripts"][dev]
        need(
            receipt
            == dict(lines=len(data.splitlines()), bytes=len(data), sha256=sha(data))
            and receipt["lines"] == 387,
            "original stream",
        )
        proof = check_stream(mask, gate, dev, data)
        coverage = mask.coverage(gate["plan"], proof)
        require_counts = dict(
            observed_words=3539,
            three_draw_words=2286,
            three_draw_maxima=366,
            three_draw_p_words=2268,
            long_draw_words=560,
            long_p_words=168,
            reject_commands=52,
        )
        need(all(coverage[k] == n for k, n in require_counts.items()), "word counts")
        measured = summary["observed"][dev]
        need(
            all(measured[k] == v for k, v in coverage.items())
            and measured["snapshots"] == 174
            and measured["sampled_mixed"] == 802,
            "score checks",
        )
        responses[dev] = dict(
            device=gate["results"][dev]["hw"],
            stdout=sha(data),
            proof=mask.f.hashobj(proof),
            coverage=measured,
        )
    return responses


def geometry():
    # A host address check only. The matching scatter and gather maps both
    # leave the 32-word segment intact, hence recover the logical count.
    result = {}
    for layout in LAYOUTS:

        def offset(index):
            u = (index // 96) % 32
            v = (2 * u) % 32 ^ (5 if u >= 16 else 0)
            return index ^ {"linear": 0, "xor": u, "mix": v}[layout]

        words = [offset(i) for i in range(96 * 96)]
        need(
            sorted(words) == list(range(9216))
            and all(i // 32 == v // 32 and offset(v) == i for i, v in enumerate(words)),
            "address map",
        )
        result[layout] = sha(b"".join(v.to_bytes(2, "little") for v in words))
    need(len(set(result.values())) == 3, "distinct permutations")
    return result


def git_check(repo, meta, mask, gate, earlier):
    mask.git_check(repo, gate, earlier)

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

    def rev(name):
        return git("rev-parse", "--verify", name).decode().strip()

    need(rev(SOURCE + "^") == gate["source"], "JL1 parent")
    for commit, tree, base, entries in (
        (SOURCE, TREE, "", meta["code"]),
        (CLIENT, CLIENT_TREE, "docs/evidence/v1.1-mi96-mask/", meta["neighbor"]),
    ):
        need(
            rev(commit + "^{commit}") == commit and rev(commit + "^{tree}") == tree,
            "Git revision",
        )
        for name, pin in entries.items():
            ref = commit + ":" + base + name
            need(
                rev(ref) == pin["blob"]
                and sha(git("cat-file", "blob", ref)) == pin["sha256"],
                "Git file " + name,
            )


def verify(bundle, repo=None):
    meta, raw, mask, gate, earlier, summary, previous, records, builds = bundle
    check_builds(meta, gate, builds)
    static = check_isa(meta, builds, records, previous)
    check_logs(meta, raw, builds, records, gate["host"])
    responses = check_device(meta, raw, mask, gate, summary)
    if repo:
        git_check(repo, meta, mask, gate, earlier)
    return dict(
        source=SOURCE,
        client=CLIENT,
        addresses=geometry(),
        instructions=static,
        coverage=responses,
        layouts=list(LAYOUTS),
    )


def compare_fresh(expected, fresh):
    """Require identical parser, tools and function records, label byte drift."""
    need(
        fresh["protocol"] == expected["protocol"]
        and fresh["tools"] == expected["tools"],
        "new disassembly tools",
    )
    need(len(fresh["rows"]) == len(expected["rows"]) == 6, "new extraction coverage")
    images = {}
    for old, row in zip(expected["rows"], fresh["rows"], strict=True):
        need(
            row["arm"] == old["arm"] and row["source"] is None and row["tree"] is None,
            "fresh record labeling",
        )
        need(
            row["functions"] == old["functions"],
            "new function differences " + row["arm"],
        )
        need(
            valid(row["lib"]) and ("gpu" in row) == ("gpu" in old), "new payload digest"
        )
        matches = {"same_library_bytes": row["lib"] == old["lib"]}
        if "gpu" in row:
            need(valid(row["gpu"]), "new image digest")
            matches["same_image_bytes"] = row["gpu"] == old["gpu"]
        images[row["arm"]] = matches
    return images


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--git", type=Path, help="check historical Git objects in a local clone"
    )
    ap.add_argument(
        "--json", action="store_true", help="print coverage and static counts as JSON"
    )
    ap.add_argument(
        "--compare-isa", type=Path, help="also compare a new extract.py capture"
    )
    args = ap.parse_args()
    bundle = load()
    report = verify(bundle, args.git)
    if args.compare_isa:
        fresh = decode(read(args.compare_isa.resolve(strict=True), 1024 * 1024))
        report["new_static_comparison"] = compare_fresh(bundle[-2], fresh)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    for dev in DEVICES:
        print(
            dev,
            "94 cases per layout, 387 replies each",
            report["coverage"][dev]["stdout"],
        )
        for name, counts in report["instructions"][dev].items():
            print(" ", name, "linear / xor / mix", *counts)
    if args.compare_isa:
        print("New function records match. Library and image byte comparisons follow.")
        print(json.dumps(report["new_static_comparison"], indent=2, sort_keys=True))
    if args.git:
        print("Historical source and client objects verified.")
    print("Offline parity and static instruction checks passed. No hardware execution.")


if __name__ == "__main__":
    main()
