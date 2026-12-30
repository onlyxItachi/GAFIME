"""Run serial installed-wheel probes or recheck an exported observation offline."""

import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import runpy
import subprocess as sp
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BASE = "65199b57ae86498cbfc1a5d81c7b4e60854bd107"
PARENT = "27995a77f1110a93939f63aded616811fa90a7b5"
BASE_PINS = {
    "tree": "44d666f60a4e933ee2eb61656730359fabf1ce68",
    "archive": "8c41d458c0cc030c648046e4a989d5ca1cccd3c79ce6448632d3b7bae68ab767",
    "wheel": "595ab3428072d647ae2faac8bcf161b3f6f16265c4987d3a745514f7559e2d52",
    "extension": "e58562068ebcac37aab760c7d7794e136064f3af8a103f272d8737c2e1590e7c",
}
FLAGS = "-std=c11 -O2 -fPIC -shared -fno-builtin -Wall -Wextra -Werror -Wl,-z,now".split()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_manifest(pin):
    parts = ["counter.c", "probe.py", "study.py", "README.md"]
    expected = "".join(f"{sha((ROOT / k).read_bytes())}  {k}\n" for k in parts).encode()
    need(sha(expected) == pin and (ROOT / "SHA256SUMS").read_bytes() == expected,
         "study source pin")


def git_receipt(repo, source):
    git = ["git", "--no-replace-objects", "-C", repo]
    if source != BASE:
        sp.run([*git, "merge-base", "--is-ancestor", PARENT, source], check=True)
        sp.run([*git, "diff", "--quiet", PARENT, source, "--", "python"], check=True)
    tree = sp.check_output([*git, "rev-parse", "--verify", source + "^{tree}"], text=True).strip()
    with sp.Popen([*git, "archive", source], stdout=sp.PIPE) as proc:
        archive = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
        need(proc.wait() == 0, "Git archive")
    return tree, archive


def installation(args, source):
    tree, archive = git_receipt(args.repo, source)
    root = (args.wheels / ("wheel-" + source[:10])).resolve(strict=True)
    (wheel,) = (root / "dist").glob("*.whl")
    receipt = (root / "receipt").read_bytes()
    lines = receipt.decode().splitlines()
    digest = sha(wheel.read_bytes())
    need(lines[:3] == [source, tree, f"{digest}  dist/{wheel.name}"]
         and (root / "source.tar.sha256").read_text().split() == [archive, "-"]
         and lines[13].startswith("POLARS PACKAGE PROFILE: PASS ")
         and lines[14].startswith("INSTALLED WHEEL: PASS ")
         and not (root / "experimental-feature").exists(), "wheel receipt")
    if source == BASE:
        need((tree, archive, digest, lines[12]) == tuple(BASE_PINS.values()), "baseline identity")
    return wheel, dict(source=source, tree=tree, archive=archive, receipt=sha(receipt),
                       wheel=digest, extension=lines[12], tools=lines[3:12])


def preflight():
    mem = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(r.split()[1]) for r in mem if r.startswith("MemAvailable:"))
    need(available >= 5 * 1024**2 and len(os.sched_getaffinity(0)) == 1
         and os.nice(0) >= 12, "need 5 GiB available, one pinned CPU and nice >= 12")


def collect(args, arms, probe):
    preflight()
    need(not os.getenv("LD_PRELOAD") and not os.getenv("LD_AUDIT"), "uncontrolled observer")
    out = args.file.resolve()
    need(not out.exists() and not args.file.is_symlink(), "new output file required")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GAFIME_")}
    env.update(probe["THREADS"])
    with tempfile.TemporaryDirectory(prefix="ts-counter-", dir=out.parent) as tmp:
        env["TMPDIR"] = tmp
        lib = Path(tmp) / "counter.so"
        version = sp.check_output(["cc", "--version"], text=True).splitlines()[0]
        sp.run(["cc", *FLAGS, ROOT / "counter.c", "-o", lib], check=True, env=env, timeout=20)
        observer = sha(lib.read_bytes())
        data = dict(schema=1, manifest=args.manifest, compiler=version,
                    flags=FLAGS, observer=observer, arms={})
        for role, source in arms.items():
            wheel, identity = installation(args, source)
            root = wheel.parents[1]
            modes = {}
            for mode in ("plain", "count"):
                preflight()
                child = dict(env)
                if mode == "count":
                    child["LD_PRELOAD"] = str(lib)
                raw = sp.check_output(
                    [root / "env/bin/python", "-IB", ROOT / "probe.py", wheel,
                     observer if mode == "count" else "-"],
                    cwd=root, env=child, timeout=35,
                )
                modes[mode] = json.loads(raw)
                need(sha(lib.read_bytes()) == observer, "observer changed")
            data["arms"][role] = dict(identity=identity, modes=modes)
        check_manifest(args.manifest)
        buf = lzma.compress(probe["packed"](data), preset=1)
        with args.file.open("xb") as f:
            f.write(buf)
        print("RAW", sha(buf), len(buf), flush=True)
        return data


def read_export(args):
    with args.file.open("rb") as f:
        raw = f.read((2 << 20) + 1)
    need(len(raw) <= 2 << 20 and sha(raw) == args.sha256, "record pin")
    dec = lzma.LZMADecompressor(memlimit=64 << 20)
    data = dec.decompress(raw, max_length=8 << 20)
    need(dec.eof and not dec.unused_data, "record size")
    return json.loads(data)


def validate(args, arms, probe, data):
    need(data["schema"] == 1 and data["manifest"] == args.manifest
         and set(data["arms"]) == set(arms) and data["flags"] == FLAGS
         and re.fullmatch("[a-f0-9]{64}", data["observer"]), "record scope")
    common = None
    seen = set()
    summary = {}
    for role, source in arms.items():
        item = data["arms"][role]
        identity = item["identity"]
        need(identity["source"] == source and set(item["modes"]) == {"plain", "count"},
             "arm scope")
        if role == "A":
            need(all(identity[k] == v for k, v in BASE_PINS.items()), "baseline pins")
        else:
            need(all(identity[k] != v for k, v in BASE_PINS.items()), "distinct candidate")
        if args.mode == "replay" and args.repo:
            need(git_receipt(args.repo, source) == (identity["tree"], identity["archive"]),
                 "historical Git identity")
        for mode, worker in item["modes"].items():
            env, artifact = worker["environment"], worker["artifact"]
            need(worker["pid"] > 0 and worker["pid"] not in seen
                 and env["nice"] >= 12 and len(env["cpu"]) == 1
                 and env["threads"] == probe["THREADS"]
                 and worker["observer"] == (data["observer"] if mode == "count" else "-")
                 and all(identity[k] == artifact[k] for k in ("wheel", "extension")),
                 "worker binding")
            seen.add(worker["pid"])
            probe["validate"](worker, role == "A", mode == "count")
            outputs = {name: {k: v for k, v in trial.items() if k not in ("controls", "traces")}
                       for name, trial in worker["cases"].items()}
            signature = (env, identity["tools"], artifact["package"], sha(probe["packed"](outputs)))
            if common is None:
                common = signature
            need(common == signature, "different environment, package or exact report bytes")
        counted = item["modes"]["count"]
        keys = ("compile", "warm1", "update", "reject", "reseed", "restore", "close")
        summary[role] = {name: [sum(case["traces"][key][:3]) for key in keys]
                         for name, case in counted["cases"].items()}
    bounds = [[probe["bounds"](t, s) for s in range(2)] for t in range(2)]
    print(json.dumps(dict(scope="A calibration" if len(arms) == 1 else "A/B comparison",
                          sources=arms, columns=keys, requests=summary, outputs=common[-1],
                          seeds_and_sources=probe["design"](), max_null_bounds=bounds,
                          mode=args.mode, status="PASS"), sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "replay"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")
    check_manifest(args.manifest)
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, "use python -IB")
    probe = runpy.run_path(str(ROOT / "probe.py"))
    arms = {"A": BASE}
    if args.candidate:
        need(re.fullmatch("[a-f0-9]{40}", args.candidate)
             and args.candidate not in (BASE, PARENT), "full candidate commit")
        arms["B"] = args.candidate
    if args.mode == "run":
        need(args.repo and args.wheels and not args.sha256, "run arguments")
        data = collect(args, arms, probe)
    else:
        need(args.sha256 and not args.wheels, "replay arguments")
        data = read_export(args)
    validate(args, arms, probe, data)
    check_manifest(args.manifest)


if __name__ == "__main__":
    main()
