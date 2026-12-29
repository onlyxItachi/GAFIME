"""Verify the historical CUDA draw-bank receipts on CPU, without loading CUDA."""

import argparse
import ast
import contextlib
from datetime import datetime
from hashlib import sha256
import io
import json
import lzma
import os
from pathlib import Path
import runpy
import statistics
import subprocess
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PACKET = "083f7c28549ad8c251a307b2f916997d238cd43834cb59cb509504e8078253bc"
ORACLE = "870b6b71019569791cd234e265fa9690c8056c82205bf4b42d7d0f3d12fbb0db"
BASE = "4749185335e6c4c42d72e940a3028f11a61ddccd"
TRIALS = {
    "first": (
        "000b9f4ea5e93c5d18542afb7ff5d000f405ea9e",
        "43ea85fa5a8fa3f3b82d8a959597a604f96b03f9",
        "8d4e91afd93abd386f468487f407b5807436932e75190017742c6f844ecda098",
    ),
    "failed": (
        "afb29b55d7f469fdad76cd79980b3a772ebb45f4",
        "57c47cae143ca3bfd0ab638468ce45a1993da295",
        "d1c798ba23addf74cf3e352bd224cd034b5a7ac37cc1896c63dd190b66bbb971",
    ),
    "final": (
        "02577656e0bfa4889c400efc51a9fe1ae3717867",
        "192677edbdd9254b9d5fe18be4fc7ec89f6a2456",
        "d85ac37a063b8a1931116a4d9382e84acf7ae435cc712166ea46aed1240f4288",
    ),
}
ROOT = "tests/gpu/experiments/cuda_mi_draw_"
FIXTURE = {
    ROOT + k
    for k in "abi.hpp bank.cu bank.hpp bank.py bank.md device.cu reference.hpp workspace.hpp".split()
}
NATIVE = {
    "src/common/" + k + ".hpp"
    for k in "covariance_policy feature_major gafime_gpu_abi gafime_gpu_internal_abi gpu_abi_impl gpu_execution_gate precision_abi_smoke_adapter precision_graph".split()
} | {
    "src/cuda/" + k
    for k in "cuda_api.hpp cuda_internal.hpp kernels.cuh precision_kernels.cu precision_kernels.cuh precision_launcher.cu".split()
}
GPU = "NVIDIA GeForce RTX 4060 Laptop GPU"
SCHEDULE = [
    (group, i)
    for i in range(4)
    for group in (range(3) if i % 2 == 0 else reversed(range(3)))
]
KERNEL = "src/cuda/precision_kernels.cu"
FINALIZER = "5150a34b0a5685f679ec23ac6e731bc094483045e8454bc81d0e03d1950786b9"
MED = statistics.median


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(blob):
    return sha256(blob).hexdigest()


def pairs(items):
    out = dict(items)
    require(len(out) == len(items), "duplicate JSON key")
    return out


def reject(value):
    raise ValueError("invalid literal " + value)


def load(data):
    return json.loads(data, object_pairs_hook=pairs, parse_constant=reject)


def oracle():
    # This visible Python file is a frozen copy of the measured verifier.
    # Neither this step nor numerical replay executes any capsule content.
    path = HERE / "oracle.py"
    require(digest(path.read_bytes()) == ORACLE, "original verifier")
    return SimpleNamespace(**runpy.run_path(str(path)))


def capsule():
    with (HERE / "evidence.json.xz").open("rb") as stream:
        data = stream.read(500 * 1024)
    require(digest(data) == PACKET, "capsule SHA-256")
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 * 1024**2)
    raw = decoder.decompress(data, max_length=4 * 1024**2)
    require(decoder.eof and not decoder.unused_data, "compressed length")
    table = load(raw)
    require(
        type(table) is dict and all(type(v) is str for v in table.values()),
        "capsule shape",
    )
    return {k: v.encode() for k, v in table.items()}


class Receipt:
    """Supply the original verifier's read-only Path methods without temporary files."""

    def __init__(self, data):
        self.data = data

    def stat(self):
        return SimpleNamespace(st_size=len(self.data))

    def read_text(self, encoding):
        return self.data.decode(encoding)


def guard(blob, job, failed=False):
    lines = blob.decode().splitlines()
    start, stop = [ast.literal_eval(row) for row in (lines[0], lines[-1])]
    require(
        start["name"] == stop["name"] == job
        and start["event"] == "start"
        and stop["event"] == "finish"
        and stop["rc"] == int(failed)
        and stop["reason"] is None,
        "guard status",
    )
    require(
        start["compute"] == stop["compute"] == []
        and start["free"] - start["peak"] >= start["soft"]
        and stop["mindisk"] >= stop["soft"] > stop["hard"]
        and stop["minram"] > start["mem"],
        "resource guard",
    )
    begin, end = [datetime.fromisoformat(x["ts"]).timestamp() for x in (start, stop)]
    require(
        0 <= end - begin <= 70 and abs(end - begin - stop["elapsed"]) <= 1.01,
        "guard interval",
    )
    return begin, end, lines[1:-1]


def probe(value):
    header, row = value.splitlines()
    require(
        header
        == "name, compute_cap, driver_version, power.draw [W], temperature.gpu, utilization.gpu [%], memory.used [MiB]",
        "probe header",
    )
    name, sm, driver, watts, temp, util, mem = row.split(", ")
    require((name, sm, driver) == (GPU, "8.9", "620.70.10"), "probe identity")
    require(
        watts.endswith(" W")
        and float(watts[:-2]) >= 0
        and 0 < float(temp) < 110
        and util.endswith(" %")
        and 0 <= int(util[:-2]) <= 100
        and mem.endswith(" MiB")
        and int(mem[:-4]) > 0,
        "probe fields",
    )


def validate_trace(api, lines, meta, raw, mode, batch, seal):
    args = [mode, *map(str, batch)]
    bind = ast.literal_eval(lines[0])
    require(
        bind == {"build": seal, "args": args, "before": meta["before"]}, "run identity"
    )
    require(
        meta["args"] == args and meta["build"] == seal and meta["raw"] == digest(raw),
        "raw receipt",
    )
    for k in ("before", "after"):
        probe(meta[k])
    filename = "-".join(args) + ".jsonl"
    require(
        "\n".join(lines[-2:]) == filename + " " + meta["raw"] + " " + meta["after"],
        "probe trace",
    )
    dev, *rows, tail = map(load, raw.splitlines())
    require(
        dev["device"] == GPU and dev["sms"] == 24 and dev["driver_api"] == 13050,
        "GPU model",
    )
    g, i = batch or (0, 0)
    require(tail == dict(complete=True, mode=mode, group=g, launch=i), "batch identity")
    audit = []
    for row in rows:
        audit.append("case=" + row["case"])
        audit.extend("audit=" + a for a in api.ARMS)
    require(lines[1 : len(audit) + 1] == audit, "hardware check trace")
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        if mode == "bench":
            for row in rows:
                api.summarize(row)
        print(f"validated 10 controls and {int(mode == 'bench')} two-shape batches")
    require(
        buf.getvalue().splitlines() == lines[len(audit) + 1 : -2], "hardware summary"
    )
    return rows


def fixture(build, get):
    selected = {}
    for path in FIXTURE:
        pin = build["inputs"][path]
        if path == ROOT + "bank.py":
            blob = (HERE / "oracle.py").read_bytes()
        else:
            blob = get("source/" + pin)
        require(digest(blob) == pin, "fixture hash")
        selected[path] = blob
    return selected


def validate(raw, api):
    unread = set(raw)

    def get(key):
        unread.discard(key)
        return raw[key]

    finished = 0

    def trace(job, failed=False):
        nonlocal finished
        begin, end, body = guard(get("guard/" + job + ".log"), job, failed)
        require(finished <= begin, "overlapping executions")
        finished = end
        return body

    native = None
    successful = {}
    builds = {}
    previous = None
    for number, (name, (source, tree, seal)) in enumerate(TRIALS.items(), 1):
        prefix = source[:10] + "/"
        base = f"cm29bank{number}"
        receipt = get(prefix + "build.json")
        require(digest(receipt) == seal, "build digest")
        b = builds[name] = load(receipt)
        require(
            b["source"] == source
            and b["tree"] == tree
            and b["base"] == BASE
            and b["finalizer"] == FINALIZER
            and b["inputs"][ROOT + "bank.py"] == ORACLE,
            "build provenance",
        )
        require(
            len(b["inputs"]) == 32
            and set(b["inputs"]) >= NATIVE | FIXTURE
            and "V13.5.37" in b["nvcc"]
            and "15.2.0" in b["host"]
            and "-gencode=arch=compute_89,code=sm_89" in b["flags"],
            "build scope",
        )
        inputs = {k: v for k, v in b["inputs"].items() if k not in FIXTURE}
        if native is None:
            native = inputs
        require(native == inputs, "native drift")
        files = fixture(b, get)
        if previous:
            changed = {p for p in files if files[p] != previous[p]}
            edits = (
                ["bank.cu"]
                if name == "final"
                else ["abi.hpp", "bank.cu", "bank.md", "workspace.hpp"]
            )
            require(changed == {ROOT + k for k in edits}, "generation test delta")
        previous = files
        lines = trace(base + "-build")
        require(
            "\n".join(lines[:-1]) == b["nvcc"]
            and lines[-1].split() == [source, tree, b["binary"], seal],
            "build trace",
        )
        check = trace(base + "-gate", name == "failed")
        if name == "failed":
            bind = ast.literal_eval(check[0])
            require(
                bind["build"] == seal
                and bind["args"] == ["check"]
                and check[1:]
                == [
                    "case=tie",
                    *["audit=" + a for a in api.ARMS],
                    "trial failed: ordinary observation after trial",
                ],
                "retained failed control",
            )
            probe(bind["before"])
            continue
        gate = get(prefix + "check.jsonl")
        controls = validate_trace(
            api, check, load(get(prefix + "check.json")), gate, "check", (), seal
        )
        benches = {}
        timings = []
        for group, launch in SCHEDULE:
            label = f"bench-{group}-{launch}"
            part = "s" if number == 1 and launch >= 2 else "r"
            log = trace(base + f"{part}-b-{group}-{launch}")
            data = benches[label] = get(prefix + label + ".jsonl")
            sample = load(get(prefix + label + ".json"))
            timings += validate_trace(
                api, log, sample, data, "bench", (group, launch), seal
            )
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            api.verify(Receipt(gate), [Receipt(benches[k]) for k in sorted(benches)], 4)
        require(
            buf.getvalue().encode() == get(prefix + "report4.txt"),
            "combined verifier report",
        )
        successful[name] = (controls, timings)
    require(not unread, "unexpected capsule member")
    for a, b in zip(successful["first"][0], successful["final"][0], strict=True):

        def proof(row):
            return {k: v for k, v in row.items() if k != "prepack_ns"}

        require(proof(a) == proof(b), "control drift")
    return builds, successful


def git_check(root, builds):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", root, *args], env=env
        )

    parent = BASE
    resolved = set()
    for trial, (source, tree, _) in TRIALS.items():
        require(
            git("show", "-s", "--format=%H %T %P", source).decode().split()
            == [source, tree, parent],
            "git identity",
        )
        parent = source
        require(
            set(
                git("diff", "--no-ext-diff", "--name-only", BASE, source)
                .decode()
                .splitlines()
            )
            == FIXTURE,
            "git scope",
        )
        for path, pin in builds[trial]["inputs"].items():
            blob = git("rev-parse", source + ":" + path).strip()
            if (blob, pin) not in resolved:
                require(
                    digest(git("cat-file", "blob", source + ":" + path)) == pin,
                    "git source hash",
                )
                resolved.add((blob, pin))


def native_files(root, build):
    result = {}
    for name in sorted(NATIVE):
        path = root / name
        require(path.resolve(strict=True) == root / name, "native path")
        with path.open("rb") as f:
            blob = f.read(512 * 1024)
        require(
            digest(blob) == build["inputs"][name],
            "expected frozen native source for " + name,
        )
        result[name] = blob
    kernel = result[KERNEL]
    start = kernel.index(
        b"    const Accumulation total = static_cast<Accumulation>(valid_count);",
        kernel.index(b"__global__ void mutual_info_kernel("),
    )
    end = kernel.index(b"\n}\n\ntemplate <typename Storage>", start)
    require(digest(kernel[start:end] + b"\n") == FINALIZER, "extracted finalizer")
    return result


def extract(destination, entries):
    # Only constant filenames selected by this verifier reach the filesystem.
    root = destination.absolute()
    root.mkdir(mode=0o700, exist_ok=False)
    for name, blob in sorted(entries.items()):
        require(name in FIXTURE | NATIVE, "output path")
        file = root / name
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with file.open("xb") as f:
            f.write(blob)


def summaries(api, timings):
    result = {}
    for row in timings:
        by_arm = {
            a: [s for s in row["ns"] if s[1] == i] for i, a in enumerate(api.ARMS)
        }
        data = {}

        def paired(reference, arm):
            return MED(
                x[2] / y[2] for x, y in zip(by_arm[reference], by_arm[arm], strict=True)
            )

        for i, arm in enumerate(api.ARMS):
            samples = by_arm[arm]
            wall = MED(t[2] for t in samples)
            data[arm] = dict(
                wall_ns=wall,
                admission_ns=MED(t[3] for t in samples) if i >= 2 else None,
                shuffle_ns=MED(t[4] for t in samples) if i >= 2 else None,
                remainder_ns=MED(t[2] - t[3] - t[4] for t in samples)
                if i >= 2
                else None,
                ratio={
                    ref: paired(ref, arm)
                    for ref in ["abi", "graph", "native", "scalar", "stripe", "mask"]
                },
                bytes=row["device"][i],
            )
        case = result.setdefault(row["case"], [])
        require(row["launch"] == len(case), "launch sequence")
        case.append(dict(launch=row["launch"], prepack_ns=row["prepack_ns"], arms=data))
    require(
        set(result) == set(api.TIMED) and all(len(v) == 4 for v in result.values()),
        "missing launches",
    )
    return result


def tables(api, successful):
    out = [
        "# CUDA draw-bank host wall times",
        "",
        "Each cell uses four process medians of ten warm calls. Values in µs include the host shuffle. The [study](README.md) defines the timed work and eligibility limits. Ratios use within-round pairs, grouped by launch. Higher than one favors the row over its named reference.",
        "",
    ]
    for revision in ("final", "first"):
        controls, timed = successful[revision]
        stats = summaries(api, timed)
        out.extend(
            [
                "## "
                + (
                    "Original study"
                    if revision == "first"
                    else "Corrected descriptor controls"
                )
                + " at \x60"
                + TRIALS[revision][0][:10]
                + "\x60",
                "",
                "Times are medians across launches. Each range spans all four paired launch medians. A blank component indicates unavailable timing. Device bytes count additional route payload beyond the ordinary matrix.",
                "",
                "| Case | Arm | Total µs | Admission µs | Shuffle µs | Remainder µs | ABI/arm | Native/arm [range] | Device bytes |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for case in api.TIMED:
            for arm in api.ARMS:
                entries = [case, arm]
                x = [v["arms"][arm] for v in stats[case]]
                for component in (
                    "wall_ns",
                    "admission_ns",
                    "shuffle_ns",
                    "remainder_ns",
                ):
                    entries.append(
                        ""
                        if x[0][component] is None
                        else f"{MED(m[component] for m in x) / 1e3:.1f}"
                    )
                entries.append(f"{MED(m['ratio']['abi'] for m in x):.3f}")
                z = [m["ratio"]["native"] for m in x]
                entries.append(f"{MED(z):.3f} [{min(z):.3f}, {max(z):.3f}]")
                entries.append(str(x[0]["bytes"]))
                out.append("| " + " | ".join(entries) + " |")
        out.extend(
            [
                "",
                "### Cost of the separately prepared resident route",
                "",
                "The charged column adds each process’s observed prepack interval once to its median warm call, then takes the median over four such sums. The pools exclude ordinary matrix, host reference buffers, driver overhead and any ABI-internal scratch.",
                "",
                "| Case | Prepack µs | Resident + prepack µs | Fixture device bytes | Fixture pinned bytes | ABI forecast bytes |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in controls[4:]:
            name = row["case"]
            vals = stats[name]
            cost = MED(s["prepack_ns"] for s in vals)
            charged = MED(
                s["prepack_ns"] + s["arms"]["resident"]["wall_ns"] for s in vals
            )
            out.append(
                f"| {name} | {cost / 1e3:.1f} | {charged / 1e3:.1f} | {row['all_device']} | {row['all_pinned']} | {row['abi_forecast']} |"
            )
        out.append("")
    return "\n".join(out).rstrip()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--git",
        type=Path,
        help="Check original ancestry and all source hashes in a trusted full clone",
    )
    cli.add_argument(
        "--extract",
        type=Path,
        help="Extract the selected fixture source into a new private directory",
    )
    cli.add_argument(
        "--native-root",
        type=Path,
        help="Check the native inputs and additionally copy them if extracting",
    )
    cli.add_argument("--trial", choices=TRIALS, default="final")
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--tables", action="store_true", help="Regenerate both result tables"
    )
    group.add_argument(
        "--json",
        action="store_true",
        help="Per-launch statistics for the selected successful run",
    )
    group.add_argument(
        "--raw",
        action="store_true",
        help="Exact JSONL, guards and receipts keyed by filename",
    )
    args = cli.parse_args()
    api = oracle()
    raw = capsule()
    builds, success = validate(raw, api)
    if args.git is not None:
        git_check(args.git, builds)
    if args.extract is not None or args.native_root is not None:
        build = builds[args.trial]
        files = fixture(build, raw.__getitem__)
        if args.native_root is not None:
            files.update(native_files(args.native_root.resolve(strict=True), build))
        if args.extract is not None:
            extract(args.extract, files)
    if args.raw:
        print(
            json.dumps(
                {k: v.decode() for k, v in raw.items() if not k.startswith("source/")},
                sort_keys=True,
            )
        )
    elif args.json:
        require(args.trial in success, "failed revision has no timings")
        print(
            json.dumps(
                summaries(api, success[args.trial][1]), sort_keys=True, allow_nan=False
            )
        )
    elif args.tables:
        print(tables(api, success))
    else:
        for name in TRIALS:
            verdict = (
                "expected gate failure, no timings"
                if name not in success
                else "10 controls, 12 batches, 2400 warm samples"
            )
            print(TRIALS[name][0], verdict)
        print("PASS receipt audit, no new CUDA execution")


if __name__ == "__main__":
    main()
