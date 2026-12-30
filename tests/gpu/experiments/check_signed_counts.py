"""Verify a trusted standalone CUDA count experiment, outside the installed ABI.

Supply --binary /absolute/path --sha256 <expected digest> --threads 128|256.
--case NAME selects exactly one case for a separate instrumented run. The
binary receives only the little-endian stdin stream. A complete result ends
with a verified footer. The corrected p-values are derived here from device
decisions, independently checked against full native scores and CPU replay.
"""

import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import check_signed_pearson as controls
import check_signed_pearson_device as device
from permutation_pearson_oracle import cuda_order
import signed_envelope as lattice
import signed_pearson as model


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fixtures():
    yield from lattice.lattice_controls()
    # Reuse the original ABI controls, including the paired lane-drift cases.
    # Here even the seed-201 draws travel as explicit, validated row indices.
    for name, xs, y, orders, _seeded, reports in device.fixtures():
        yield name, xs, y, orders, reports
        if name == "hidden":
            yield "hidden-subset", xs, y, orders, [(0, None)]

    # One unsigned mass, both raw signs, eight live warps. Every competitor
    # is unresolved at all three adjacent thresholds. Both draws count.
    x = [0.0, 1.0, 0.0]
    xs = [x, [0.0, 0.0, -1.0]] * 4
    q = [math.nextafter(0.5, 0.0), 0.5, math.nextafter(0.5, 1.0)]
    orders = [range(3), (0, 2, 1)]
    yield "all-ambiguous", xs, [1.0, 0.0, 0.0], orders, [(0, v) for v in q]

    tiny = math.ulp(0.0)
    levels = [
        0.0, math.nextafter(1.0, 2.0), tiny, math.nextafter(model.TINY, 0.0),
        model.TINY, -0.173, None, None,
    ]
    xs = xs[:7] + [[-128.0] * 3]
    yield "thresholds", xs, [1.0, 0.0, 0.0], orders, list(enumerate(levels))
    xs = [[-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [7.0] * 3]
    yield "zero-dot", xs, [1.0, -2.0, 1.0], [range(3)], [
        (1, 0.0), (1, tiny), (1, model.TINY),
    ]

    # As in controls.small(), a certain hit from one dyadic descriptor
    # can suppress a pending replay of a different, non-dyadic descriptor.
    y = [0.0] * 3 + [1.0] * 3
    other = [1.0, 1.0] + [0.0] * 4
    for name, first in (("mixed-settled", y), ("mixed-pending", [-1.0, 0.0, 1.0] * 2)):
        yield name, [first, other], y, [range(6)], [(0, tiny)]

    # Genuine signed-byte data. Force the sign bit in each byte position.
    n = 521
    x = [float((i * 73 + 19) % 256 - 128) for i in range(n)]
    y = [float((i * 11 + 109) % 256 - 128) for i in range(n)]
    xs = [x, x[::-1], [-128.0] * (n - 1) + [-127.0]]
    yield "signed-521", xs, y, [cuda_order(n, i) for i in range(7)], None

    # Nonzero offsets, both signs of a 9-bit delta and inverse permutations.
    yield "sparse-sign", [[127., -128., -128.], [-128., 127., 127.]], [1., -2., 3.], [
        range(3), (1, 2, 0), (2, 0, 1)
    ], None

    # All X columns constant. No exceptions even with a nonzero target total.
    yield "empty-support", [[-128.] * 3, [1.] * 3], [1., -2., 3.], [range(3)], None

    # Both sides of a 65,536-row partial boundary, with nonzero final bytes
    # and partial indicator words. The order reversal moves the rare value.
    for n in (65535, 65537, 262144):
        x = [-128.0] * (n - 1) + [127.0]
        opposite = [127.0] * (n - 1) + [-128.0]
        name = f"tail-{n}" if n != 262144 else "wide-262144"
        yield name, [x, opposite], x, [range(n), range(n - 1, -1, -1)], None

    # The most frequent level need not make up a majority of the data.
    # Both corrections have magnitude 5,607,762,944 before cancellation.
    n = 262144
    x = [-128.] * 90000 + [126.] * 86072 + [127.] * 86072
    yield "wide-correction", [x, [-1. - v for v in x]], [-128.] * n, [range(n)], None

    # H = +2^32 on the constant column. All strengths are zero.
    n = 262144
    y = [-128.0] * n
    varied = [-128.0] * (n - 1) + [127.0]
    yield "constant-target", [y, varied], y, [range(n)], [(0, None), (1, tiny)]


def encode(xs, y, orders, reports):
    # replay() checked lengths, exact integer storage and every bijection
    # before any of these values were narrowed. Signed zero encodes as 0.
    if reports is None:
        reports = [(i, None) for i in range(len(xs))]
    block = bytearray(struct.pack("<IIII", len(y), len(xs), len(orders), len(reports)))
    for column, value in reports:
        explicit = value is not None
        level = value if explicit else 0.0
        require(math.isfinite(level), "nonfinite observation")
        block.extend(struct.pack("<IId", column, int(explicit), level))
    for axis in (*xs, y):
        block.extend(array("b", map(int, axis)).tobytes())
    for order in orders:
        offsets = array("I", order)
        require(offsets.itemsize == 4, "uint32 offsets required")
        if sys.byteorder != "little":
            offsets.byteswap()
        block.extend(offsets.tobytes())
    return block


def prepare(selection, threads):
    expected = {}
    wire = bytearray(4)
    for name, xs, y, orders, reports in fixtures():
        if selection is not None and name != selection:
            continue
        require(name not in expected and len(expected) < 48, "duplicate or excess case")
        trial = model.replay(
            xs, y, orders, reports=reports, threads=threads, fused=True, audit=True
        )
        if name == "all-ambiguous":
            require(trial["ambiguous_pairs"] == 48 and trial["replay_scores"] == 16,
                    "expected full replay")
        if name in ("mixed-settled", "mixed-pending"):
            pending = [] if name == "mixed-settled" else [1]
            require(trial["draws"][0]["replay"] == pending, "mixed refinement")
        if name == "wide-262144":
            require(trial["draws"][0]["H"] == [4294967041, -4261412864], "wide H")
        if name == "sparse-sign":
            require([row["H"] for row in trial["draws"]] ==
                    [[-1, -1], [-766, 764], [509, -511]], "signed correction")
            require([row["K"] for row in trial["draws"]] ==
                    [[255, 255], [2040, 2040], [1785, 1785]], "centered reversal")
        if name == "wide-correction":
            require(trial["draws"][0]["H"] == [-1312795648, 1346350080], "wide correction")
        if name == "constant-target":
            require(trial["draws"][0]["H"][0] == 1 << 32, "INT8 upper endpoint")
        block = encode(xs, y, orders, reports)
        wire.extend(block)
        binary = all(len(set(axis)) <= 2 for axis in (*xs, y))
        levels = []
        for x in xs:
            counts = Counter(map(int, x))
            mode = min(counts, key=lambda v: (-counts[v], v))
            levels.append([mode, len(x) - counts[mode]])
        verdicts, live = lattice.outcomes(xs, y, trial)
        if name in ("lattice-open", "lattice-hit"):
            flag = name == "lattice-open"
            require(verdicts == [[lattice.OPEN if flag else lattice.HIT]] and live == int(flag),
                    "endpoint gap")
            require([row["H"] for row in trial["draws"]] == [[1], [2], [1048577]] and
                    [row["replay"] for row in trial["draws"]] == [[], [0] if flag else [], []],
                    "lattice draws")
        if name == "lattice-hidden":
            require(live == 3 and any(
                row["K"] == [8192, 8192] and row["replay"] == [0, 1]
                and abs(float.fromhex(row["scores"][0])) < .125 <= abs(float.fromhex(row["scores"][1]))
                for row in trial["draws"]
            ), "hidden lattice competitor")
        expected[name] = trial, binary, hashlib.sha256(block).hexdigest(), levels, verdicts, live
        if selection is not None:
            break
    require(expected, "unknown or empty case selection")
    if selection is None:
        require(set(device.ARCHIVED_CASES).issubset(expected), "missing archived CUDA control")
    struct.pack_into("<I", wire, 0, len(expected))
    return wire, expected


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def reject_constant(value):
    raise ValueError(f"nonfinite JSON value {value}")


def parse(line):
    # An iostream can emit -0 instead of -0.0 for a binary64 negative zero.
    return json.loads(
        line.decode("ascii"), object_pairs_hook=unique_object,
        parse_int=lambda s: -0.0 if s == "-0" else int(s),
        parse_constant=reject_constant,
    )


def fields(obj, names, where):
    require(type(obj) is dict and obj.keys() == set(names.split()), f"{where} fields")


def compare_words(actual, expected, where):
    require(type(actual) is list and len(actual) == len(expected), f"{where} shape")
    for i, (value, word) in enumerate(zip(actual, expected, strict=True)):
        require(type(value) in (float, int) and math.isfinite(value)
                and value == float(value) and float(value).hex() == word,
                f"{where}[{i}] got {value!r}, expected {word}")


def check_case(name, actual, trial, binary, digest, levels, verdicts, live):
    fields(actual, "n width binary sparse envelope live denominators observed draws", name)
    require(actual["envelope"] == verdicts and all(
        type(v) is int for row in actual["envelope"] for v in row
    ), f"{name} envelope")
    require(type(actual["live"]) is int and actual["live"] == live, f"{name} active features")
    require(actual["sparse"] == levels and all(type(v) is int for pair in actual["sparse"]
                                                for v in pair), f"{name} mode and support")
    for key, expected in (("n", trial["n"]), ("width", len(trial["denominators"]))):
        require(type(actual[key]) is int and actual[key] == expected, f"{name} {key}")
    require(actual["binary"] is binary, f"{name} binary eligibility")
    for key in ("denominators", "observed"):
        compare_words(actual[key], trial[key], f"{name} {key}")
    rows = actual["draws"]
    require(type(rows) is list and len(rows) == len(trial["draws"]), f"{name} draws")
    counts = [0] * len(actual["observed"])
    for i, (row, ref) in enumerate(zip(rows, trial["draws"], strict=True)):
        where = f"{name} draw {i}"
        fields(row, "H K unresolved replay hits scores", where)
        masks = [0 if "1" in state else sum(
            1 << j for j, v in enumerate(state) if v == "?"
        ) for state in ref["refined"]]
        require(row["unresolved"] == masks and all(type(v) is int for v in row["unresolved"]),
                f"{where} pending per report")
        for key in ("H", "K", "replay", "hits"):
            kind = bool if key == "hits" else int
            require(row[key] == ref[key] and all(type(v) is kind for v in row[key]),
                    f"{where} {key}")
        compare_words(row["scores"], ref["scores"], f"{where} scores")
        highest = max(map(abs, row["scores"]))
        for j, observed in enumerate(actual["observed"]):
            require(row["hits"][j] == (highest >= abs(observed)), f"{where} maxT {j}")
            counts[j] += int(row["hits"][j])
    p = [((c + 1) / (len(rows) + 1)).hex() for c in counts]
    require(counts == trial["counts"] and p == trial["p"], f"{name} corrected p")
    return dict(
        case=name, case_sha256=digest, device=actual, ids=trial["ids"], counts=counts,
        p=p, replay_scores=trial["replay_scores"], ambiguous_pairs=trial["ambiguous_pairs"],
        oracle_exact_scores=trial["exact_scores"],
        oracle_draw_exact_scores=trial["draw_exact_scores"],
    )


def payload_digest(path):
    require(path.is_absolute() and path.is_file() and not path.is_symlink(),
            "absolute path to a regular binary required")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def emit(row):
    print(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--threads", type=int, choices=(128, 256), required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    path = args.binary
    require(payload_digest(path) == args.sha256, "binary SHA-256")
    receipt = device.checked_sources()
    wire, expected = prepare(args.case, args.threads)
    require(payload_digest(path) == args.sha256, "binary changed before execution")
    child = subprocess.run([str(path)], input=wire, stdout=subprocess.PIPE, check=True)
    require(payload_digest(path) == args.sha256, "binary changed during execution")
    lines = child.stdout.removesuffix(b"\n").split(b"\n")
    require(len(lines) == 1 + len(expected), "expected one header and one line per case")
    header = parse(lines[0])
    fields(header, "sm threads driver runtime", "header")
    require(all(type(v) is int and v > 0 for v in header.values())
            and header["sm"] >= 61 and header["threads"] == args.threads,
            "unexpected device or launch geometry")
    rows = [
        check_case(name, parse(line), *reference)
        for (name, reference), line in zip(expected.items(), lines[1:], strict=True)
    ]
    # The installed archive used T256. A T128 run retains the full matching
    # geometry checks above and makes no comparison to the T256 hit counts.
    archive_checked = []
    if header["threads"] == 256:
        for row in rows:
            name, actual = row["case"], row["device"]
            if name in device.ARCHIVED_CASES:
                n, draws = device.ARCHIVED_CASES[name]
                require(actual["n"] == n and len(actual["draws"]) == draws, "archive shape")
                controls.check_archived(
                    receipt, n, draws, [float(v).hex() for v in actual["observed"]],
                    row["p"], row["counts"],
                )
                archive_checked.append(name)
    emit(dict(
        schema="gafime.signed-counts.device.v3", governing_source=controls.SOURCE,
        **controls.provenance(receipt),
        controls_lf_sha256=controls.digest(Path(controls.__file__)),
        payload_sha256=args.sha256, wire_sha256=hashlib.sha256(wire).hexdigest(),
        stdout_sha256=hashlib.sha256(child.stdout).hexdigest(),
        runner_lf_sha256=controls.digest(Path(__file__)),
        oracle_lf_sha256=controls.digest(Path(model.__file__)),
        envelope_lf_sha256=controls.digest(Path(lattice.__file__)),
        fixtures_lf_sha256=controls.digest(Path(device.__file__)), header=header,
        python=sys.version.split()[0], fused=True, selection=args.case,
    ))
    for row in rows:
        emit(row)
    emit(dict(
        verified=list(expected), draws=sum(len(r["device"]["draws"]) for r in rows),
        archive_checked=archive_checked,
        scores=sum(r["device"]["width"] * len(r["device"]["draws"]) for r in rows),
        replay_scores=sum(r["replay_scores"] for r in rows),
        payload_sha256=args.sha256,
    ))


if __name__ == "__main__":
    main()
