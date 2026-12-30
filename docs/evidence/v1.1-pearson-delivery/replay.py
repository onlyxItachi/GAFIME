"""Replay GP31S1 on Python 3.11+ using the pinned experiment sources. No GPU needed."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
import lzma
from pathlib import Path
from statistics import median
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
COMMIT = "954c62706fd6f02b43ff5eab54abc14a3dacd1e9"
BUILD = "bd0819f6cdc9c6fe61e1cf5ae63fcbe17722f415af09762aed09cfb01c9eed98"
CHECK = (145594, "edf4321a5d4888ccda66a70917dc69231d7fa0072d50bf1666e0018aab6e1f41")
# Size and SHA-256 of each uncompressed worker in launch order, six per batch.
WORKERS = (
    (145604, "8d1021e04f1a412160753cbe4f1db1d3c26ad692f1d778ed7ab7cc39e933182d"),
    (145607, "8fb416cd98b65fe94b918c48467e3ab323de80c4d762d00c2974225017e64358"),
    (145611, "a93c0bb0b1860019e7fa50feaa82b96d124a023dcbe6ad3f4d492d045a43126f"),
    (145605, "7e22775dd203a9b459c92024060aeab0b210f7129b70409071de1558b55bdef8"),
    (145641, "930e583555780197d683b7edf790ed2023f5f63daff3883fd0292eca6603a262"),
    (145604, "695fad41e29cd8eb517fda5070d9b4366d53cd5c4f45daab4c50da59c698325c"),
    (145603, "ecf129ad5aad12fe6294b2acb6ed21668e07df5d506edb0575bb0bcaed9c5a29"),
    (145560, "a636f576f2881894418fb29e6db1bf09e1f9fe4f45f1c9557d66e53988dee93f"),
    (145574, "fe0f043b5950a87f7baefa5df653a4a2f6fea2146cd03373e535e4ad0d03f5b6"),
    (145609, "ca3c18027656a90ec4d592fd65fc548f9f7209a65fa86dd8ea42bc9b80d2bff2"),
    (145599, "64f63be27d42a931b83bedc6e094c569f421095835d3479f01a8e0ffb9217507"),
    (145614, "a965f994a909111212daf54e5329b136ab556cc2e24b0b12f94e7e8efbab088a"),
)
INTERVALS = ("request_ns", "remainder_ns")
ROUTES = ("pageable", "pinned", "async", "graph", "mapped")
ARMS = ("cut", "group", "cell")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 2 << 20,
        path,
    )
    return path.read_bytes()


def oracle(source):
    manifest = read(ROOT / "build.sha256")
    require(sha256(manifest).hexdigest() == BUILD, "build.sha256")
    hashes = {line[66:]: line[:64] for line in manifest.decode().splitlines()}
    folder = "tests/gpu/experiments/"

    def load(name):
        path = source / folder / name
        data = read(path).replace(b"\r\n", b"\n")
        require(sha256(data).hexdigest() == hashes[folder + name], name)
        ns = {"__name__": path.stem, "__file__": str(path)}
        exec(compile(data, str(path), "exec"), ns)
        return SimpleNamespace(**ns)

    checker = load("check_pearson_transport.py")
    groups = load("pearson_groups.py")
    # fixture() verifies its inverse-cut and permutation helpers before loading.
    fixture = groups.fixture(source / folder)
    with redirect_stdout(io.StringIO()) as header:
        groups.header(*fixture[:4])
    digest = sha256(header.getvalue().encode()).hexdigest()
    require(digest == hashes["pearson_groups_fixture.cuh"], "regenerated header")
    return checker, groups, fixture[3]


def unpack(filename, specs):
    size = sum(n for n, _ in specs)
    stream = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=96 << 20)
    data = stream.decompress(read(ROOT / filename), max_length=size + 1)
    require(stream.eof and not stream.unused_data and len(data) == size, filename)
    start = 0
    for i, (length, digest) in enumerate(specs):
        chunk = data[start : start + length]
        start += length
        require(sha256(chunk).hexdigest() == digest, f"{filename} record set {i}")
        require(chunk.endswith(b"\n") and chunk.count(b"\n") == 1135, "worker framing")
        yield chunk


def samples(chunk, checker, groups, cases):
    rows = [
        json.loads(line, object_pairs_hook=groups.unique) for line in chunk.splitlines()
    ]
    # Includes 39 audited rows, mapping capability, 195 route checks and the
    # exact 900-request order, including masks, hit counts and p-value words.
    checker.check(rows, groups, cases, mapped=True)
    cells = defaultdict(list)
    for row in rows[235:]:
        request, plan = row["request_ns"], row["plan_ns"]
        require(0 <= plan < request, "nonpositive paired remainder")
        key = (cases[row["case"]]["width"], row["arm"], row["route"])
        cells[key + ("request_ns",)].append(request)
        cells[key + ("remainder_ns",)].append(request - plan)
        cells[key + ("plan_ns",)].append(plan)
    require(
        len(cells) == 90 and all(len(v) == 30 for v in cells.values()), "cell counts"
    )
    return cells


def contrasts():
    for arm in ARMS:
        for a, b in (
            ("pageable", "pinned"),
            ("pinned", "async"),
            ("async", "graph"),
            ("async", "mapped"),
        ):
            yield (arm, a), (arm, b)
    for route in ROUTES:
        for arm in ("group", "cell"):
            yield (arm, route), ("cut", route)


def csv_bytes(rows):
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    return buffer.getvalue().encode()


def ns(value):
    # Medians of even-sized samples, then medians of even-sized workers.
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def tables(source):
    helpers = oracle(source)
    (check,) = unpack("check.jsonl.xz", [CHECK])
    samples(check, *helpers)  # preflight only
    absolute = [
        "batch worker width arm route interval n median_ns min_ns max_ns".split()
    ]
    times = defaultdict(list)
    for worker, data in enumerate(unpack("workers.jsonl.xz", WORKERS)):
        for key, values in samples(data, *helpers).items():
            mid = median(map(Fraction, values))
            times[key].append(mid)
            stats = (len(values), float(mid), min(values), max(values))
            absolute.append([worker // 6, worker, *key, *stats])

    lines = [
        "# GP31S1 worker timings",
        "",
        f"Experiment source `{COMMIT}`. The separate preflight contributes no samples.",
        "Times in ns show the median and range of 12 worker medians of 30 requests apiece.",
        "The full range of individual requests in every worker appears in [absolute.csv](absolute.csv).",
        "The primary interval covers the full request. Subtracting the nested plan duration",
        "from each request before taking medians gives the secondary remainder.",
        "",
        "| Width | Arm | Route | Request | Range | Remainder | Range | Plan | Range |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for width in (8, 32):
        for arm in ARMS:
            for route in ROUTES:
                fields = [str(width), arm, route]
                for interval in (*INTERVALS, "plan_ns"):
                    values = times[width, arm, route, interval]
                    fields += [
                        ns(median(values)),
                        f"{ns(min(values))}–{ns(max(values))}",
                    ]
                lines.append("| " + " | ".join(fields) + " |")

    lines += [
        "",
        "The [paired results](ratios.csv) divide and subtract the two medians within each worker.",
        "Ranges span those 12 pairs. A plus marks B strictly faster, a minus marks A faster",
        "and an equal sign marks a tie. Signs run from worker 0 to 11, six per batch.",
        "The first four contrasts per width on the request interval are primary.",
    ]
    header = (
        "width interval primary A B ratio_median ratio_min ratio_max "
        "delta_ns_median delta_ns_min delta_ns_max wins_B ties wins_A signs"
    ).split()
    for field in ("ratio", "delta_ns"):
        header.extend(f"worker{i}_{field}" for i in range(12))
    ratios = [header]
    for interval in INTERVALS:
        for width in (8, 32):
            lines += [
                "",
                f"## {interval} at width {width}",
                "",
                "| A | B | Median A/B | Range | Median A − B (ns) | Range (ns) | B wins | Signs |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
            for left, right in contrasts():
                a = times[width, *left, interval]
                b = times[width, *right, interval]
                ratio = [x / y for x, y in zip(a, b, strict=True)]
                delta = [x - y for x, y in zip(a, b, strict=True)]
                signs = "".join("+" if d > 0 else "-" if d < 0 else "=" for d in delta)
                counts = [signs.count(c) for c in "+=-"]
                primary = interval == "request_ns" and left[0] == right[0] == "cut"
                labels = (".".join(left), ".".join(right))
                r, lo, hi = map(float, (median(ratio), min(ratio), max(ratio)))
                d, low, high = median(delta), min(delta), max(delta)
                stats = [r, lo, hi, float(d), float(low), float(high), *counts, signs]
                raw = map(float, ratio + delta)
                ratios.append([width, interval, int(primary), *labels, *stats, *raw])
                lines.append(
                    f"| {labels[0]} | {labels[1]} | {r:.6f} | {lo:.6f}–{hi:.6f} | "
                    f"{ns(d)} | {ns(low)}–{ns(high)} | {counts[0]}/12 | `{signs}` |"
                )
    return {
        "absolute.csv": csv_bytes(absolute),
        "ratios.csv": csv_bytes(ratios),
        "TIMINGS.md": ("\n".join(lines) + "\n").encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT.parent.parent.parent,
        help="experiment checkout root",
    )
    parser.add_argument(
        "--write", action="store_true", help="regenerate the three derived tables"
    )
    args = parser.parse_args()
    for name, data in tables(args.source).items():
        path = ROOT / name
        if args.write:
            require(not path.is_symlink(), name)
            path.write_bytes(data)
        else:
            require(read(path) == data, name)
    print(
        "PASS GP31S1, separate preflight, 12 workers, 10800 timed requests, 88 paired summaries"
    )


if __name__ == "__main__":
    main()
