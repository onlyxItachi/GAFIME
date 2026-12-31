"""Measure RNG work in the extracted Rust planner and check all IDs with CPython."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
# Width, cap, top. One draw uses direct planning. Three allow bounded replay.
SIZES = [
    (9, 0, 0),
    (9, 1, 1),
    (9, 5, 4),
    (32, 32, 10),
    (33, 32, 10),
    (624, 32, 10),
    (625, 32, 10),
    (2048, 32, 10),
    (32768, 32, 10),
    (32769, 16380, 4),
    (32769, 16380, 5),
]
CELLS = [(*shape, draws) for shape in SIZES for draws in (1, 3)]
SEED = 2**130 + 5


def require(ok, label):
    if not ok:
        raise ValueError(label)


def instrument(root):
    plan = root / "crates/gafime-orchestrator/src/plan"
    orders = (plan / "combos.rs").read_text()
    orders = orders[
        orders.index("pub fn legacy_unary_feature_order(") : orders.index(
            "pub fn legacy_higher_feature_order("
        )
    ]
    stream = (
        (plan / "cpython_mt19937.rs").read_text().split("#[cfg(test)]\nmod tests")[0]
    )
    require(
        sha256(orders.encode()).hexdigest()
        == "6324c433cfb44b158d342cd36091b2c09781d50bc6a66d97b78ac7f83ad47083",
        "planner",
    )
    require(
        sha256(stream.encode()).hexdigest()
        == "0439d77aebab9df7b77620ed37e065bc0741ba82a7a323cfd79c232c0db37c10",
        "stream",
    )
    for method, counter in [
        ("from_seed_words", "SEEDS"),
        ("rand_below", "BOUNDS"),
        ("gen_u32", "WORDS"),
    ]:
        start = "fn " + method + "("
        require(stream.count(start) == 1, method)
        point = stream.index("{", stream.index(start)) + 1
        stream = (
            stream[:point]
            + f" super::{counter}.fetch_add(1, super::Relaxed);"
            + stream[point:]
        )
    return (
        "mod cpython_mt19937 {\n" + stream + "\n}\n"
        "use cpython_mt19937::PythonRandom;\nuse std::borrow::Cow;\n"
        + orders
        + (HERE / "count.rs").read_text()
    )


class Counted(random.Random):
    words = 0

    def getrandbits(self, k):
        require(1 <= k <= 32, k)
        self.words += 1
        return super().getrandbits(k)


def expected(width, cap, top, draws):
    rng = Counted(SEED)
    ids = list(range(width))
    capped = width > cap
    if capped:
        rng.shuffle(ids)
        del ids[cap:]
    first = rng.words
    retained = min(top, len(ids))
    positions = list(range(retained))
    rng.shuffle(positions)
    cache = draws > 1 and retained >= 2 and len(ids) + retained <= 16384
    full = int(capped), (width - 1) * int(capped), first
    next_part = int(retained >= 2), max(0, retained - 1), rng.words - first

    def counts(continued):
        # A cache always materializes positions once, seeding even
        # without a unary cap. Without it, old select advances the stream.
        extra = not cache and not continued and retained >= 2
        if cache:
            return [1, full[1] + next_part[1], full[2] + next_part[2]]
        copies = 1 + int(extra)
        seeds = int(capped) + int(retained >= 2 and not (continued and capped))
        return [
            draws * seeds,
            draws * (copies * full[1] + next_part[1]),
            draws * (copies * full[2] + next_part[2]),
        ]

    selections = []
    for draw in range(draws):
        ranked = sorted(ids, key=lambda i: -((i ^ draw) % 5))
        selections.append([ranked[i] for i in positions])
    return ids, selections, [counts(False), counts(True)]


def verify(data):
    rows = []
    lines = iter(data.splitlines())
    for cell in CELLS:
        ids, selections, counts = expected(*cell)
        for index, arm in enumerate(("separate", "paired")):
            for selected in selections:
                ids_text, selected_text = next(lines).split("\t")
                require(
                    json.loads(ids_text) == ids
                    and json.loads(selected_text) == selected,
                    (cell, arm, "IDs"),
                )
            observed = list(map(int, next(lines).split()))
            require(observed == counts[index], (cell, arm, observed, counts[index]))
            rows.append((*cell, arm, *observed))
    require(next(lines, None) is None, "unexpected observations")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("width cap top draws arm seeds bounds words".split())
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        src = Path(scratch) / "counted.rs"
        exe = Path(scratch) / "probe"
        src.write_text(instrument(args.root))
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "-Dwarnings",
                "-Ccodegen-units=1",
                "-Copt-level=2",
                src,
                "-o",
                exe,
            ],
            check=True,
            timeout=60,
        )
        args = [",".join(map(str, cell)) for cell in CELLS]
        verify(subprocess.check_output([exe, *args], text=True, timeout=30))


if __name__ == "__main__":
    main()
