"""Recover and verify the installed paired-bootstrap study without a wheel."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import runpy
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / "tests/release_measure"
RECEIPT = "773beb571265c5e83b5f7295503ee920b1dd1037b06f97ae20732975ccbcae47"


def checked(data, expected, name):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def recover():
    raw = checked((HERE / "receipt.json").read_bytes(), RECEIPT, "receipt")
    metadata = json.loads(raw)
    hashes = metadata["sha256"]
    builds = metadata["builds"]
    common = metadata["common"]

    def table(name):
        data = checked((HERE / name).read_bytes(), hashes[name], name)
        return list(csv.DictReader(io.StringIO(data.decode("ascii"))))

    def line(pair, arm, row):
        if (row.pop("pair"), row.pop("arm")) != (pair, arm):
            raise ValueError(f"wrong arm order in {pair}")
        case = metadata["cases"][pair.rsplit("-", 1)[0]]
        sample = {k: int(v) for k, v in row.items()}
        sample["ns"] = [sample.pop(f"ns{i}") for i in (1, 2, 3)]
        fields = common | builds[arm] | case | sample
        original = {key: fields[key] for key in metadata["field_order"]}
        return (json.dumps(original) + "\n").encode("ascii")

    samples = table("samples.csv")
    streams = {}
    for guard, first, second in zip(
        table("pairs.csv"), samples[::2], samples[1::2], strict=True
    ):
        pair, order = guard["pair"], guard["order"]
        if pair in streams or guard["rc"] != "0" or order not in ("AB", "BA"):
            raise ValueError(f"invalid pair {pair}")
        data = line(pair, order[0], first) + line(pair, order[1], second)
        streams[pair] = checked(data, guard["sha256"], pair)

    chronological = b"".join(streams.values())
    joined = b"".join(streams[name] for name in sorted(streams))
    checked(chronological, hashes["chronological"], "chronological")
    checked(joined, hashes["joined"], "joined")

    # Reuse the historical reader's pairing, provenance and median checks.
    reader = TOOLS / "read_core_significance.py"
    checked(reader.read_text(encoding="utf-8").encode(), hashes["reader"], reader)
    runner = TOOLS / "time_core_significance.py"
    checked(runner.read_bytes(), common["runner"], runner)
    tools = runpy.run_path(str(reader))
    groups = tools["verify"](
        [json.loads(s) for s in joined.splitlines()],
        builds["A"]["source"],
        builds["B"]["source"],
        common["runner"],
    )
    summary = b"".join(
        (json.dumps(case) + "\n").encode("ascii") for case in tools["summary"](groups)
    )
    checked(summary, hashes["summary"], "summary")
    return (
        streams,
        dict(chronological=chronological, joined=joined, summary=summary),
        groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw", choices=("chronological", "joined", "summary"))
    mode.add_argument("--pair", help="one original two-line stream, e.g. mixed-long-1")
    args = parser.parse_args()
    pairs, raw, groups = recover()
    if args.raw:
        sys.stdout.buffer.write(raw[args.raw])
    elif args.pair is not None:
        if args.pair not in pairs:
            parser.error(f"unknown pair {args.pair}")
        sys.stdout.buffer.write(pairs[args.pair])
    else:
        print("Paired B vs A, warm time change (%) and peak RSS saved (KiB)")
        for case, group in groups.items():
            a, b = group["arms"]
            warm = [
                100 * (median(y["ns"]) / median(x["ns"]) - 1)
                for x, y in zip(a, b, strict=True)
            ]
            saved = [x["peak_kib"] - y["peak_kib"] for x, y in zip(a, b, strict=True)]
            print(
                case[3],
                case[0],
                f"repeats={case[6]}",
                [round(x, 1) for x in warm],
                saved,
            )


if __name__ == "__main__":
    main()
