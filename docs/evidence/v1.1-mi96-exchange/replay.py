"""Replay the two MI96 gates offline. Only the Python 3.11+ standard library is needed."""

import argparse
from datetime import datetime, timedelta
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HEAD = "e2f861ab53633b5b08c43a54c4f6c7c0de9d697b"
TREE = "a53e5e68d8268aa0f4eff22447c3f8660e24b530"
ARCHIVE = "8afdf24d660bfa018d0c33a7e49e1e09692b80ec4984d738597d0c156cbbee57"
HF, EX = "hf96g1", "exc29a"
PINS = {
    "fixtures.py": "d418d2726dffc26ed967db30ab35cd12ade0c86e5865c5eff0d048319fc687f7",
    "manifest.json": "66253a4edaf54d9330ab8d5008796f3926d33f3ec66473d99d69222b9f537dd0",
    "hf96g1.json.gz": "d1d4e953cb520a84701d380a4b2ac5450bfd905c612d0f89369f70d44fa8e265",
    "exc29a.json.gz": "b46fe1e6ae1fb13f4aee4d1edcb8180418538116ab48d6fc9780f08b0b0503f9",
}
ARMS = {"rocm": ("off", "skip", "fold"), "cuda": ("off", "on")}
DEVICES = {
    "cuda": (2, 89, "NVIDIA GeForce RTX 4060 Laptop GPU", 24, 13050),
    "rocm": (3, 1150, "AMD Radeon 890M Graphics", 8, 71726434),
}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bounded(path, limit=65536):
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "file",
    )
    with path.open("rb") as src:
        data = src.read(limit + 1)
    need(0 < len(data) <= limit, "size")
    return data


def pinned(name):
    data = bounded(ROOT / name)
    need(sha(data) == PINS[name], name + " checksum")
    return data


pinned("fixtures.py")
spec = importlib.util.spec_from_file_location("mi96_fixtures", ROOT / "fixtures.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


def read():
    manifest = json.loads(pinned("manifest.json"))
    gates = []
    for tag in (HF, EX):
        name = tag + ".json.gz"
        receipt = manifest["gates"][tag]
        need(receipt["gzip"] == PINS[name], "compressed digest")
        # The compressed bytes must match before decompression.
        raw = gzip.decompress(pinned(name))
        obj = json.loads(raw)
        need(sha(raw) == receipt["json"] and f.encoded(obj) == raw, "exact JSON")
        gates.append(obj)
    return manifest, *gates


def client(tag):
    # Only six substitutions separate the two captured translation units.
    code = bounded(ROOT / "source/client.cpp.txt").decode()
    if tag == EX:
        for before, after in (
            ("struct Shape {", "I backend_here=0;\nstruct Shape {"),
            ("base.backend_kind=rocm;", "base.backend_kind=backend_here;"),
            (
                'check(api.setup()==rocm,"ROCm device");',
                'backend_here=api.setup();check(backend_here==cuda||backend_here==rocm,"public device");',
            ),
            ('"HIP graph flag"', '"observation graph flag"'),
            (
                "    void nulls(I selected){",
                '#include "threshold.hpp"\n    void nulls(I selected){',
            ),
            (
                'if(cmd=="reject")reject();',
                'if(cmd=="exchange")threshold();\n            else if(cmd=="reject")reject();',
            ),
        ):
            need(code.count(before) == 1, "host substitution")
            code = code.replace(before, after)
    return code.encode()


def identity(tag, doc, manifest):
    m = manifest["gates"][tag]
    need(
        (doc["source"], doc["tree"], doc["tag"], doc["schema"], doc["utc"])
        == (HEAD, TREE, tag, m["schema"], m["utc"]),
        "source identity",
    )
    need(f.hashobj(doc["inputs"]) == m["inputs"], "controller identities")
    need(f.hashobj(doc["plan"]) == m["plan"], "case plan")
    need(f.hashobj(doc["host"]) == m["host"], "host identity")
    for name, pin in doc["host"]["sources"].items():
        if name == "client.cpp":
            actual = sha(client(tag))
        elif "src/common/" + name in manifest["files"]:
            actual = manifest["files"]["src/common/" + name]["sha256"]
        else:
            actual = sha(bounded(ROOT / "source" / (name + ".txt")))
        need(actual == pin, "host source " + name)
    for stage in ("gate", "read"):
        guard = m[stage]
        need(guard["rc"] == 0 and guard["compute_clients"] == [1, 1], "guard context")
    start, finish = map(datetime.fromisoformat, m["gate"]["utc"])
    rstart, rfinish = map(datetime.fromisoformat, m["read"]["utc"])
    need(
        start <= datetime.fromisoformat(doc["utc"]) < finish + timedelta(seconds=1)
        and finish <= rstart <= rfinish,
        "record times",
    )


def builds(manifest, records):
    need(set(records) == set(ARMS), "backend pair")
    libraries = set()
    for dev, arms in ARMS.items():
        gpu = dev == "cuda"
        need(set(records[dev]) == set(arms), "build set")
        key = "-DGAFIME_CUDA_LOCAL_MI_FOLD96=" if gpu else "-DGAFIME_ROCM_LOCAL_MI96="
        unit = "src/cuda/precision_kernels.cu" if gpu else "src/rocm/kernels.hip"
        lib = f"libgafime_{dev}_v1.so"
        baseline = records[dev]["off"]["recipe"]
        for arm in arms:
            rec = records[dev][arm]
            pin = manifest["builds"][dev][arm]
            option = key + (arm.upper() if gpu else arm)
            default = key + ("OFF" if gpu else "off")
            need(
                rec["recipe"].count(option) == 1
                and [default if x == option else x for x in rec["recipe"]] == baseline,
                "build options",
            )
            need(
                rec["lib"] == rec["files"][lib] == pin["library"]
                and rec["lib"] not in libraries,
                "payload binding",
            )
            libraries.add(rec["lib"])
            need(
                rec["source"] == HEAD
                and rec["tree"] == TREE
                and rec["arm"] == arm
                and rec["archive"] == ARCHIVE
                and rec["kernel"] == manifest["files"][unit]["blob"]
                and rec["sha256" if gpu else "manifest"] == pin["receipt"]
                and f.hashobj(rec) == pin["data"],
                "build provenance",
            )
            # After removing the test header path and active arm definition,
            # kernel and launcher commands must match the respective OFF build.
            for name, cmd in pin["commands"].items():
                parts = cmd.split()
                if arm != "off":
                    define = (
                        "-DGAFIME_CUDA_LOCAL_MI_FOLD96=1"
                        if gpu
                        else f"-DGAFIME_ROCM_LOCAL_MI96_{arm.upper()}=1"
                    )
                    for extra in (
                        define,
                        f"-I<source>/src/{dev}/../../tests/gpu/experiments",
                    ):
                        need(parts.count(extra) == 1, "active compile option")
                        parts.remove(extra)
                off = manifest["builds"][dev]["off"]["commands"][name]
                need(
                    parts == off.split()
                    and "-O3" in parts
                    and ("sm_89" if gpu else "gfx1150") in off,
                    "compiler invocation",
                )


def outputs(dev, device, observed, proof):
    backend, arch, name, units, version = DEVICES[dev]
    need(
        device
        == dict(
            backend=backend,
            arch=arch,
            device=name,
            units=units,
            driver=version,
            runtime=version,
            routes=3,
            graph_mode=1,
            warp=32,
        ),
        "hardware",
    )
    need(
        observed == dict.fromkeys(ARMS[dev], f.hashobj(proof)), "per-arm output hashes"
    )


def broad(doc):
    cases = doc["plan"]
    need(
        len(cases) == 56 and {name for name, _, _ in cases} == set(doc["proof"]),
        "case set",
    )
    errors = []
    snapshots = permutations = scores = draws = maxima = ps = 0
    for name, spec, _ in cases:
        responses = doc["proof"][name]
        f.check_case(name, spec, responses)
        m = spec[0][6]
        for row in responses:
            if row is True:
                continue
            if "score" in row:
                snapshots += 1
                scores += len(row["score"])
                for index, *_, ref in row["hist"]:
                    native, host = f.values(
                        [row["score"][index * m + int(m == 4)], ref], 2
                    )
                    errors.append(abs(native - host))
            else:
                permutations += 1
                for tr in row["trials"]:
                    draws += len(tr["draws"])
                    maxima += len(tr["max"])
                    ps += len(tr["p"])
    need(
        (snapshots, scores, len(errors), permutations, draws, maxima, ps)
        == (127, 3402, 667, 23, 1752, 192, 1734),
        "coverage",
    )
    return dict(
        cases=len(cases),
        snapshots=snapshots,
        scores=scores,
        oracle_terms=len(errors),
        max_abs=max(errors),
        draws=draws,
        maxima=maxima,
        p_words=ps,
        prefixes=permutations * 6,
    )


def verify(manifest, hf, ex):
    need((manifest["source"], manifest["tree"]) == (HEAD, TREE), "manifest identity")
    identity(HF, hf, manifest)
    identity(EX, ex, manifest)
    need(
        ex["inputs"]["hf1"] == hf["inputs"]
        and ex["inputs"]["prior"]["hf96g1.json.gz"] == PINS["hf96g1.json.gz"],
        "prior gate",
    )
    need(
        hf["code"]
        == {
            k: r["sha256"]
            for k, r in manifest["files"].items()
            if k.startswith(("src/rocm/", "tests/"))
        },
        "HIP files",
    )
    builds(manifest, ex["builds"])
    need(ex["builds"]["rocm"] == hf["builds"], "shared HIP libraries")
    outputs("rocm", hf["device"], hf["observed"], hf["proof"])
    report = {HF: broad(hf), EX: {}}
    need(
        ex["plan"] == f.exchange_plan()
        and ex["prefixes"] == list(f.PREFIXES)
        and set(ex["results"]) == set(ARMS),
        "exchange plan",
    )
    for dev, result in ex["results"].items():
        outputs(dev, result["hw"], result["observed"], result["proof"])
        report[EX][dev] = f.verify_exchange(dev, result["proof"], hf["proof"])
    # A coherent change to all copies of one native word could still pass
    # the diagnostic tolerance. Preserve the historical bytes as a final gate.
    for tag, doc in [(HF, hf), (EX, ex)]:
        need(f.hashobj(doc) == manifest["gates"][tag]["json"], "frozen transcript")
    return report


def git_check(repo, manifest):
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

    def rev(ref):
        return git("rev-parse", "--verify", ref).decode().strip()

    need(
        rev(HEAD + "^{commit}") == HEAD and rev(HEAD + "^{tree}") == TREE,
        "Git revision",
    )
    for name, pin in manifest["files"].items():
        ref = HEAD + ":" + name
        need(
            rev(ref) == pin["blob"]
            and sha(git("cat-file", "blob", ref)) == pin["sha256"],
            "historical source " + name,
        )


def cases(doc):
    if doc["tag"] == HF:
        for name, (cfg, steps), _ in doc["plan"]:
            yield name, cfg, steps
    else:
        for name, cfg in f.exchange_plan().items():
            yield name, cfg, ["exchange"]


def commands(doc):
    for _, cfg, steps in cases(doc):
        yield "gate " + " ".join(map(str, cfg))
        yield from steps
        yield "end"
    yield "quit"


def expected(doc, dev):
    need(dev in ARMS and (doc["tag"] == EX or dev == "rocm"), "measured backend")
    if doc["tag"] == HF:
        yield doc["device"]
        proof = doc["proof"]
    else:
        yield doc["results"][dev]["hw"]
        proof = doc["results"][dev]["proof"]
    for name, _, _ in cases(doc):
        yield from proof[name]
        yield True


def unique(pairs):
    obj = dict(pairs)
    need(len(pairs) == len(obj), "duplicate field")
    return obj


def compare(doc, dev, raw):
    replies = raw.splitlines()
    required = list(expected(doc, dev))
    need(len(replies) == len(required), "reply count")
    for i, (line, want) in enumerate(zip(replies, required, strict=True), 1):
        got = json.loads(line, object_pairs_hook=unique)
        need(f.encoded(got) == f.encoded(want), f"reply {i}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--git", type=Path, help="check the measured commit in a local clone"
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--client", choices=(HF, EX), help="emit exact C++ source")
    group.add_argument("--commands", choices=(HF, EX), help="emit client stdin")
    group.add_argument(
        "--compare",
        nargs=3,
        metavar=("TAG", "BACKEND", "STDOUT"),
        help="check a fresh client transcript",
    )
    args = cli.parse_args()
    manifest, hf, ex = read()
    report = verify(manifest, hf, ex)
    if args.git:
        git_check(args.git, manifest)
    docs = {HF: hf, EX: ex}
    if args.client:
        sys.stdout.buffer.write(client(args.client))
    elif args.commands:
        print(*commands(docs[args.commands]), sep="\n")
    elif args.compare:
        tag, backend, path = args.compare
        need(tag in docs, "unknown study")
        compare(docs[tag], backend, bounded(Path(path), 1 << 20))
        print("Every supplied device field and result matched.")
    else:
        print(json.dumps(report, sort_keys=True, indent=2))
        if args.git:
            print("Historical Git commit, tree and selected files verified.")
        print("Offline replay only. No GPU execution or timing.")


if __name__ == "__main__":
    main()
