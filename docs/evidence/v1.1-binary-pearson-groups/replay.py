"""Offline replay of the fixed GP30S1 experiment. Prints TIMINGS.md."""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import lzma
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BUILD = "a7ec72bdb9f6301bb030b61975ad519497a09f298b14243de8f8d10513ca42b2"
PROTOCOL = "b9ed729b394dbc2164b0927135fb7acb232a709fc3fa49b702e90d666a692404"
PREFIX = "85d22b9454b6f21d9645b165c2d834fe65f0b84055f05078e5db3fd7accd1158"
INDEX = "cb142f0c187867c2831e8061e40279f701d432eada2ac31348d4caa581ff1e4b"
WORKERS = "a575e86534ddadf1f9550dbca08c58f4d07b1459cac565e26d59f0b26af2e032"
RESOURCES = "2c23a66c884b17759b679b5023bdeeabc7c7240e3239fd139308eee06018b4a2"
SASS = "58429fc162636b506af5af66c8b392c660bfa8a3f6c2722e1fcc2367005041e2"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verify(data, digest, label):
    require(hashlib.sha256(data).hexdigest() == digest, label)
    return data


def read(file, digest):
    return verify((HERE / file).read_bytes(), digest, file)


def load(sources):
    read("protocol.md", PROTOCOL)
    manifest = read("build.sha256", BUILD).decode().splitlines()
    build = {name: digest for digest, name in (s.split() for s in manifest)}
    read("compiler.txt", build["compiler"])
    for name, digest in (("resources", RESOURCES), ("instructions", SASS)):
        verify(lzma.decompress(read(name + ".txt.xz", digest)), build[name], name)

    # Bind the experiment files before invoking the existing fixture and checker.
    scripts = {}
    for name, digest in build.items():
        if name.startswith("tests/gpu/experiments/"):
            path = sources / Path(name).name
            data = path.read_bytes().replace(b"\r\n", b"\n")
            scripts[path.name] = verify(data, digest, path)
    source = sources / "pearson_groups.py"
    model = {"__file__": str(source), "__name__": "pearson_groups"}
    exec(compile(scripts[source.name], str(source), "exec"), model)
    xs, ys, scores, cases, _ = model["fixture"](sources)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        model["header"](xs, ys, scores, cases)
    verify(output.getvalue().encode(), build["pearson_groups_fixture.cuh"], "fixture")

    workers = list(csv.DictReader(read("workers.csv", INDEX).decode().splitlines()))
    raw = lzma.decompress(read("workers.jsonl.xz", WORKERS)).splitlines(keepends=True)
    require(len(workers) == 12 and len(raw) == 900, "incomplete campaign")
    timed = []
    for i, worker in enumerate(workers):
        require(int(worker["worker"]) == i and int(worker["phase"]) == i // 6, "order")
        lines = raw[i * 75 : (i + 1) * 75]
        verify(b"".join(lines), worker["sha256"], f"worker {i}")
        verify(b"".join(lines[:39]), PREFIX, "verification prefix")
        rows = [json.loads(line, object_pairs_hook=model["unique"]) for line in lines]
        model["check"](rows, cases, "bench")
        timed.append(rows[39:])
    return timed


def report(workers):
    print("# GP30S1 paired results")
    print("\nAll times are ns. Each arm shows the median of 12 worker medians.")
    print("Each ratio and signed difference (left minus right) is formed within")
    print("a worker before summarizing across workers. Wins count ratios above 1.")
    for name, field, divisor in (
        ("Single request", "request_ns", 1),
        ("Preparation within request", "plan_ns", 1),
        ("CUDA event train divided by 32", "batch_ns", 32),
    ):
        print(f"\n## {name}\n")
        print("| Width | Cell | Group | Cut |")
        print("| ---: | ---: | ---: | ---: |")
        comparisons = []
        for width in (8, 32):
            samples = []
            for rows in workers:
                values = {}
                for arm in ("cell", "group", "cut"):
                    subset = [
                        r[field]
                        for r in rows
                        if r["arm"] == arm and r["width"] == width
                    ]
                    require(len(subset) == 6, "worker shape")
                    values[arm] = median(subset) / divisor
                samples.append(values)
            times = [
                median(s[arm] for s in samples) for arm in ("cell", "group", "cut")
            ]
            print(f"| {width} | " + " | ".join(f"{t:.2f}" for t in times) + " |")
            for left, right in (("cell", "group"), ("group", "cut"), ("cell", "cut")):
                ratios = [s[left] / s[right] for s in samples]
                delta = median(s[left] - s[right] for s in samples)
                wins = sum(r > 1 for r in ratios)
                comparisons.append(
                    f"| {width} | {left}/{right} | {median(ratios):.6f} | "
                    f"{min(ratios):.6f} | {max(ratios):.6f} | {wins}/12 | "
                    f"{ratios.count(1)} | {delta:+.2f} |"
                )
        print(
            "\n| Width | Ratio | Median | Min | Max | Wins | Ties | Median difference |"
        )
        print("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        print("\n".join(comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        default=HERE.parents[2] / "tests" / "gpu" / "experiments",
    )
    report(load(parser.parse_args().sources))
