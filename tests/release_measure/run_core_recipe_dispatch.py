"""Single-thread Core row-evaluator diagnostic. No installed or release claim."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).with_name("core_recipe_dispatch.rs")
ARMS = ("recipe", "unary", "hoisted", "literal")


def output(*cmd: str | Path) -> str:
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source: str, dest: Path) -> Path:
    """Give a probe access to private methods in a temporary source snapshot."""
    # A shared target directory can silently reuse a binary built from a
    # different temporary path. Require one empty build root per invocation.
    base = Path(os.environ.get("CARGO_TARGET_DIR", dest)).resolve()
    base.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="recipe-probe-", dir=base) as temp:
        tree = Path(temp)
        target = tree / "target"
        archive = subprocess.check_output(
            ["git", "archive", source, "Cargo.toml", "Cargo.lock", "crates"], cwd=ROOT
        )
        subprocess.run(["tar", "-xf", "-", "-C", tree], input=archive, check=True)
        cpu = tree / "crates/gafime-cpu"
        (cpu / "src/dispatch_probe.rs").write_bytes(PROBE.read_bytes())
        with (cpu / "src/recipes.rs").open("a", encoding="utf-8") as handle:
            handle.write('\n#[path = "dispatch_probe.rs"] pub mod dispatch_probe;\n')
        examples = cpu / "examples"
        examples.mkdir(exist_ok=True)
        (examples / "dispatch_probe.rs").write_text(
            "fn main() { gafime_cpu::recipes::dispatch_probe::run() }\n"
        )
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--jobs",
                "2",
                "--package",
                "gafime-cpu",
                "--example",
                "dispatch_probe",
                "--target-dir",
                target,
            ],
            cwd=tree,
            check=True,
        )
        return shutil.copy2(
            target / "release/examples/dispatch_probe", dest / "dispatch_probe"
        )


def summarize(path: Path) -> None:
    with path.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    if any(
        int(r["elapsed_ns"]) <= 0 or r["rows"] != "131072" or r["passes"] != "8"
        for r in records
    ):
        raise ValueError("unexpected probe workload or duration")
    if len(records) != 3 * 2 * 2 * 12 * 4:
        raise ValueError("incomplete probe")
    print("ns/row (median of process medians)", *ARMS)
    for dtype in ("f32", "f64"):
        for operator in ("square", "softplus"):
            case = [
                r for r in records if (r["dtype"], r["operator"]) == (dtype, operator)
            ]
            if len({r["word_hash"] for r in case}) != 1:
                raise ValueError("inconsistent output bits")
            medians = []
            for arm in ARMS:
                estimates = []
                for run in range(3):
                    timings = [
                        r for r in case if r["arm"] == arm and int(r["run"]) == run
                    ]
                    if sorted(int(r["block"]) for r in timings) != list(
                        range(12)
                    ) or sorted(int(r["position"]) for r in timings) != sorted(
                        list(range(4)) * 3
                    ):
                        raise ValueError("incomplete or unbalanced probe")
                    estimates.append(
                        statistics.median(
                            int(r["elapsed_ns"]) / (int(r["rows"]) * int(r["passes"]))
                            for r in timings
                        )
                    )
                medians.append(round(statistics.median(estimates), 3))
            print(dtype, operator, *medians)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new result directory")
    parser.add_argument("--cpu", type=int, help="pin each process to this Linux CPU")
    parser.add_argument(
        "--summarize", action="store_true", help="read existing CSV only"
    )
    args = parser.parse_args()
    dest = args.directory.resolve()
    results = dest / "samples.csv"
    if args.summarize:
        prior = json.loads((dest / "receipt.json").read_text())
        if prior["samples_sha256"] != digest(results):
            raise ValueError("samples differ from receipt")
        summarize(results)
        return
    if args.cpu not in os.sched_getaffinity(0):
        parser.error("specify an available logical processor with --cpu")
    dest.mkdir()
    source = output("git", "rev-parse", "HEAD")
    harness = digest(PROBE)
    binary = build(source, dest)
    receipt = {
        "source": source,
        "crates_tree": output("git", "rev-parse", source + ":crates"),
        "probe_sha256": harness,
        "runner_sha256": digest(Path(__file__)),
        "binary_sha256": digest(binary),
        "rustc": output("rustc", "-vV"),
        "os": platform.system() + " " + platform.release(),
        "libc": platform.libc_ver(),
        "cpu": args.cpu,
        "cpu_model": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
    }
    with (dest / "disassembly.txt").open("w") as asm:
        subprocess.run(["objdump", "-dC", binary], check=True, stdout=asm)
    with results.open("w") as handle:
        for run in range(3):
            header, *rows = output("taskset", "-c", str(args.cpu), binary).splitlines()
            if run == 0:
                print("run," + header, file=handle)
            for row in rows:
                print(f"{run},{row}", file=handle)
    summarize(results)
    if harness != digest(PROBE) or receipt["binary_sha256"] != digest(binary):
        raise ValueError("source or binary changed during measurement")
    receipt["samples_sha256"] = digest(results)
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
