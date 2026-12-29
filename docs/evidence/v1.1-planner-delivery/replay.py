"""Offline host planner replay. Archived benchmark programs never run here."""

import argparse
import array
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from itertools import chain, combinations, islice
import json
import lzma
import os
from math import comb
from pathlib import Path
from random import Random
from statistics import median
import struct
import subprocess
import sys


ARCHIVE = "bd4e55b47c691768df1a37524e5266ecf41b1756c9118d191d233863fa5e9bd1"
PINS = {
    "ABC": "ee3009b69d1b17e87db54459388425f32ee32fdd9b5b290e498aadcf1e7a8724",
    "BCD": "e50971e410a4e680fd3c333271c3a4024cdad34a0fcec0067db282f75a28e859",
    "ACD": "5c82e7d2b75da9acc3a3a27e6994ba06a06da4594eefba39e7391a17d594c782",
    "ADE": "b9d49004793e40e8120a3bc162ad14dc2e336ea7e8aa5e43267e1663f531b43b",
    "EFG": "20340b2af230ec876f0e4706d8b5da4d2e1c73fb0cfd545d912f18e22e9926ec",
    "AFG": "5cb98551ab88f45426a15d8ff05e6ff4f7807244e6069434344081b4799a1f9c",
}
HEADS = {
    "A": "8ea2d14044b5d856689fab39f7491d74ce5c0a52",
    "B": "1f11572ea8158514bef4d835fc93b6ff3718b293",
    "C": "0a3dff10a308b07af56b781b5f2c2c127ef0ee92",
    "D": "70e08a4258311b52f6cd235f447c63899455af60",
    "E": "4e9ed3c22e6ab8aba28ca33cca1769754c3cc1a8",
    "F": "507a09803dc51ed526c1160b4ab584abad90d7f0",
    "G": "e21913b196f74dd05404414e47569d1942c5cbd8",
}
BUILDS = {
    "ABC": "50470c356c3a2533134299368c8195215041ea3134a0fe338ce6149dc889e751",
    "BCD": "22565f4a4dc2be0651f3f9e2091e4d19a28b0cd6ec099febcfdce9f3d2291fdb",
    "ACD": "817b7c48b739ee145b9d0f774fe33a07827762f89af1abebeec2e77717231c42",
    "ADE": "b9e57d95321dce325227c3844b1caea604fc6909a36d0dab83c2fbcd493f2c88",
    "EFG": "86624bc22d4c26dd123be48ebb32a74474aca9fc0d823d7efb6a7aee82932003",
    "AFG": "174bf62cdc1740907a57b796ce8c79ffcb01df499ac107b58361ed3e0bf9709c",
}
STAGED = ("ACD", "AFG")
EXTENDED = ("EFG", "AFG")
PHASES = "build validate detached public combined cold_materialize reject".split()
SPLIT = "unary higher split public combined synthetic".split()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(buf):
    return sha256(buf).hexdigest()


def load():
    raw = Path(__file__).with_name("raw.json.xz").read_bytes()
    check(digest(raw) == ARCHIVE, "archive digest")
    packet = json.loads(lzma.decompress(raw))
    for name, pin in PINS.items():
        text = packet["raw"][name]
        check(digest(text.encode()) == pin, "receipt bytes")
        packet["raw"][name] = json.loads(text)
    return packet


def words(seq):
    a = array.array("I", seq)
    check(a.itemsize == 4, "u32 words required")
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


@lru_cache(maxsize=16)
def split(shape):
    width, k, cap, top = shape
    generator = Random(201)
    unary = list(range(width))
    if width > cap:
        generator.shuffle(unary)
        unary = unary[:cap]
    # Exact integer strengths, CPython's stable tie order and second shuffle.
    higher = sorted(sorted(unary), key=lambda x: (73 * x + 17) % 97, reverse=True)[:top]
    generator.shuffle(higher)
    h = sha256()
    for ids in (unary, higher):
        h.update(words([len(ids), *ids]))
    n = len(unary)
    h.update(words([n, n, 1, *unary]))
    counts = [min(comb(top, a), cap) for a in range(2, min(top, k) + 1)]
    h.update(
        words(
            [sum(counts), sum(a * c for a, c in enumerate(counts, 2)), len(counts) + 1]
        )
    )
    for a, c in enumerate(counts, 2):
        h.update(words(chain.from_iterable(islice(combinations(higher, a), c))))
    return h.hexdigest()


@lru_cache(maxsize=96)
def descriptors(shape, implicit):
    """Reference for these fixtures, using the recorded mixed/one-metric budgets."""
    route, n, k, cap, rank, keep, budget = shape
    if k == 0:
        error = "INVALID continuous plan requires non-zero max arity"
    elif route == 5:
        error = "INVALID continuous feature order references an unknown feature"
    elif route == 4:
        error = "INVALID continuous feature order contains a duplicate feature"
    elif cap == 0:
        error = "INVALID continuous plan generated no chunks"
    else:
        counts = [
            (a, min(comb(n, a), cap)) for a in range(1 if keep else 2, min(k, n) + 1)
        ]
        rows = sum(c for _, c in counts)
        size = sum(a * c for a, c in counts)
        highest = counts[-1][0]
        if not rank and (size * 4 + rows * (4 * highest + 28) > 512 * 1024**2):
            error = "UNSUPPORTED unranked continuous candidate storage exceeds the host-memory budget"
        else:
            check(size <= 2_100_000, "logical words")
            generated = bool(rank and size > (1 << 20))
            retained = (
                0
                if not generated or (implicit and route == 0)
                else (2 if route == 3 else 1) * n
            )
            header = f"OK {rows} {size} {highest} {int(generated)} {retained}"
            h = sha256((header + "\n").encode())
            offset = 0
            for arity, count in counts:
                if arity == 1:
                    seq = iter(range(n - 1, -1, -1) if route == 3 else range(n))
                else:
                    # A capped lexicographic prefix needs at most k-1+cap IDs.
                    order = range(min(n, arity - 1 + count))
                    if route == 3:
                        order = [(i + 7) % n for i in order]
                    seq = chain.from_iterable(combinations(order, arity))
                while count:
                    batch = min(count, budget // arity)
                    check(batch > 0, "batch")
                    h.update(struct.pack("<III", arity, offset, batch))
                    data = words(islice(seq, batch * arity))
                    check(len(data) == 4 * batch * arity, "batch size")
                    h.update(data)
                    offset += batch
                    count -= batch
            check(offset == rows, "logical rows")
            return dict(output=h.hexdigest(), header=header)
    return dict(output=digest((error + "\n").encode()), header=error)


def instruments(name, record, tools):
    for key, file in (
        ("base", "common.py"),
        ("driver.py", name + ".py"),
        ("plan.rs", "split.rs" if name in STAGED else "delivery.rs"),
    ):
        expected = record["base"] if key == "base" else record["tools"][key]
        check(digest(tools[file].encode()) == expected, "probe digest")
    builds = record["sources"]
    check(list(builds) == list(name), "arms")
    for label, row in builds.items():
        check(row["commit"] == HEADS[label], "commit identity")
        artifacts = row["artifacts"]
        check(
            ("meter" in artifacts) == (name not in STAGED)
            and "--cfg" not in artifacts["plan"]["cmd"],
            "allocation isolation",
        )
        if name in EXTENDED:
            image = row["image"]
            sizes = [
                int(line.split()[1])
                for line in image["sections"].splitlines()
                if line.split()[:1] == [".text"]
            ]
            check(
                sizes == [image["text"]] and 0 < image["text"] <= image["bytes"],
                "image size",
            )
        widest = (name, label) == ("ABC", "C")
        check(
            ("prefixes" in row) == widest
            and ("max_width" in artifacts.get("meter", {}).get("cmd", [])) == widest,
            "width gate",
        )
        if widest:
            small = list(
                chain.from_iterable(
                    combo
                    for a in (1, 2, 3)
                    for combo in islice(combinations(range(5), a), 3)
                )
            )
            check(
                row["prefixes"]
                == [small, *[list(range(i, i + 7)) for i in range(0, 28, 7)]],
                "extreme prefix",
            )
    check(
        digest(json.dumps(builds, separators=(",", ":"), sort_keys=True).encode())
        == BUILDS[name],
        "build identity",
    )


def verify_git(repo, row):
    git = ["git", "--no-replace-objects", "-C", str(repo)]
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    sha = row["commit"]
    tree = subprocess.check_output(
        [*git, "rev-parse", "--verify", sha + "^{tree}"], env=env
    )
    check(tree.decode().strip() == row["tree"], "historical tree")
    listing = subprocess.check_output(
        [
            *git,
            "ls-tree",
            "-rz",
            sha,
            "--",
            "crates/gafime-types/src",
            "crates/gafime-orchestrator/src",
        ],
        env=env,
    )
    check(digest(listing) == row["listing_sha256"], "historical source listing")


def controls(name, record):
    staged = name in STAGED
    labels = SPLIT if staged else PHASES
    check(record["phases"] == labels, "phase identities")
    if not staged:
        check(
            record["allocator_fields"]
            == "alloc allocated_bytes dealloc released_bytes realloc old_bytes new_bytes".split(),
            "counter labels",
        )
    work = {}
    usage = {}
    rejects = 0
    for case, row in record["cases"].items():
        shape = tuple(row["shape"])
        check(
            row["raw_input"]
            == digest((" ".join(map(str, (*shape, 0))) + "\n").encode()),
            "fixture",
        )
        if staged:
            width, k, cap, top = shape
            check(
                2 <= top <= min(width, cap, 1024)
                and width <= 65536
                and 2 <= k <= 5
                and cap * k * (k + 1) // 2 <= 2100000,
                "split bounds",
            )
            check(
                row["oracle"] == split(shape) and list(row["calls"]) == labels,
                "split oracle",
            )
            reject = False
        else:
            route, n, k, cap, _, _, budget = shape
            check(
                route in range(6)
                and 1 <= n <= 1048577
                and 0 <= k <= 12
                and 0 <= cap <= 20000000
                and budget >= max(1, k),
                "fixture bounds",
            )
            expected = {a: descriptors(shape, a in "CDEFG") for a in name}
            check(row["oracle"] == expected, "descriptor stream")
            reject = not expected[name[0]]["header"].startswith("OK ")
            rejects += reject
            check(list(row["allocation"]) == list(row["calls"]), "allocation coverage")
        for phase, n in row["calls"].items():
            check(
                phase in labels and (phase == "reject") == reject and 1 <= n <= 256,
                "phase",
            )
            cell = (case, phase)
            work[cell] = n
            if staged:
                continue
            counters = row["allocation"][phase]
            check(list(counters) == list(name), "counter coverage")
            usage[cell] = {}
            for arm, values in counters.items():
                check(all(type(x) is int and x >= 0 for x in values), "counter")
                allocations, b, free, released, realloc, old, new = values
                check(
                    allocations == free and b + new == released + old,
                    "allocation balance",
                )
                usage[cell][arm] = (allocations + realloc, b + new)
    counts = len(record["cases"]), rejects, len(work)
    want = (11, 0, 66) if staged else (27 if name == "ABC" else 30, 5, 52)
    if name in EXTENDED:
        want = (13, 0, 78) if staged else (35, 5, 62)
    check(counts == want, "control count")
    return work, usage


def timings(name, record, work, guard):
    x, y, z = name
    orders = [name, y + z + x, z + x + y, z + y + x, y + x + z, x + z + y]
    check(record["orders"] == orders and record["affinity"] == [2], "schedule")
    check(
        guard["rc"] == 0
        and guard["reason"] is None
        and guard["mindisk"] > guard["soft"]
        and guard["minram"] > 0,
        "guard",
    )
    stop, limit = (
        int(datetime.fromisoformat(guard[k]).timestamp()) * 10**9
        for k in ("start", "finish")
    )
    check(abs((limit - stop) / 10**9 - guard["elapsed"]) <= 1, "guard clock")
    workers = record["workers"]
    check(len(workers) == 18 * len(work), "worker count")
    stream = iter(workers)
    series = {cell: {arm: [] for arm in name} for cell in work}
    for i, order in enumerate(orders):
        for cell in reversed(work) if i % 2 else work:
            for arm in order:
                w = next(stream)
                check(
                    (w["case"], w["phase"], w["arm"], w["index"]) == (*cell, arm, i),
                    "worker order",
                )
                blocks = w["block_ns"]
                check(
                    len(blocks) == 9 and all(type(t) is int and t > 0 for t in blocks),
                    "timing blocks",
                )
                check(
                    stop <= w["start_ns"]
                    and w["start_ns"] + sum(blocks) <= w["stop_ns"] < limit + 10**9,
                    "worker bounds",
                )
                stop = w["stop_ns"]
                check(
                    w["hwm_kib"] >= w["setup_hwm_kib"] > 0
                    and min(
                        w[k]
                        for k in (
                            "involuntary",
                            "voluntary",
                            "user_cpu_us",
                            "sys_cpu_us",
                        )
                    )
                    >= 0,
                    "worker counters",
                )
                series[cell][arm].append(median(blocks) / work[cell])
    return series


def replay(packet, repo=None):
    check(list(packet["raw"]) == list(packet["guards"]) == list(PINS), "run coverage")
    results = {}
    verified = set()
    measurements = {}
    for name, record in packet["raw"].items():
        check(
            record["schema"] == 1 and "release: 1.100.1\n" in record["compiler"],
            "protocol",
        )
        instruments(name, record, packet["tools"])
        for key, source in record["sources"].items():
            # Object files can differ between builds. Compare the timed
            # executable only within the same Rust worker and source.
            image = source["artifacts"]["plan"]
            check(
                measurements.setdefault((name in STAGED, key), image) == image,
                "timed image drift",
            )
            if repo is not None and key not in verified:
                verify_git(repo, source)
                verified.add(key)
        work, usage = controls(name, record)
        series = timings(name, record, work, packet["guards"][name])
        check(
            digest((json.dumps(record, separators=(",", ":")) + "\n").encode())
            == PINS[name],
            "receipt integrity",
        )
        results[name] = dict(times=series, usage=usage)
    return results


def comparisons(series):
    for left, right in combinations(series, 2):
        paired = [x / y for x, y in zip(series[left], series[right], strict=True)]
        yield left + right, median(paired), sum(r > 1 for r in paired)


def fields(name, cell, series):
    return [
        name,
        *cell,
        *(f"{median(t):.2f}" for t in series.values()),
        *(f"{ratio:.3f} ({wins}/6)" for _, ratio, wins in comparisons(series)),
    ]


WRAPPER = """#!/bin/sh
set -eu
umask 077
ulimit -c 0
export RUSTUP_TOOLCHAIN=1.100.1 RUSTUP_AUTO_INSTALL=0 CARGO_NET_OFFLINE=true
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1 RAYON_NUM_THREADS=1
unset RUSTFLAGS RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER
test "$(findmnt -no FSTYPE -T /tmp)" = tmpfs
case "$(findmnt -no OPTIONS -T /tmp)" in *noexec*) exit 1 ;; esac
test "$(df -B1 --output=avail /tmp | tail -1)" -ge 2000000000
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec python3 -IB "$here/driver.py" "$1" fresh
"""


def extract(packet, root):
    root.mkdir(mode=0o700)
    tools = packet["tools"]
    (root / "arity-seal").mkdir()
    (root / "arity-seal" / "driver.py").write_bytes(tools["common.py"].encode())
    for name in PINS:
        target = (root if name == "ABC" else root / "followup") / name
        target.mkdir(parents=True)
        record = packet["raw"][name]
        for file, body in [
            ("driver.py", tools[name + ".py"]),
            ("plan.rs", tools["split.rs" if name in STAGED else "delivery.rs"]),
            ("run.sh", WRAPPER),
            ("recorded.json", json.dumps(record, separators=(",", ":")) + "\n"),
        ]:
            (target / file).write_bytes(body.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-git", type=Path, metavar="REPO")
    parser.add_argument("--extract", type=Path, metavar="NEW_DIR")
    args = parser.parse_args()
    packet = load()
    results = replay(packet, args.verify_git)
    if args.extract is not None:
        extract(packet, args.extract)
    for name, row in results.items():
        print(name, len(row["times"]), "cells", PINS[name])
        if name in EXTENDED:
            for arm, source in packet["raw"][name]["sources"].items():
                print(
                    "image file/text bytes",
                    arm,
                    source["image"]["bytes"],
                    source["image"]["text"],
                )
        print(
            "run case phase",
            *(k + "_ns" for k in name),
            *(a + "/" + b for a, b in combinations(name, 2)),
            *(k + "_calls:bytes" for k in name if row["usage"]),
        )
        for cell, series in row["times"].items():
            print(
                *fields(name, cell, series),
                *(f"{c}:{b}" for c, b in row["usage"].get(cell, {}).values()),
            )


if __name__ == "__main__":
    main()
