"""Offline S105 linked-record check. Supply the CSV then the original driver arguments."""
import argparse
import csv
import hashlib
import itertools
import json
import operator
from pathlib import Path
import re
import runpy
import struct

KIT = Path(__file__).with_name("verify.py")
PIN = "6ac810bb87d643d6154b6a95c03901ebdd9f5c02a11a479c43bcd2ad11fc70a0"


def reconstruct(kit, n):
    columns = [kit["values"](n, c, True) for c in range(15)]
    # Reconstruct the three unselected columns of S105's Trial, including -0.
    tail = []
    for i in range(n):
        v = 2**70 if i < 2 else 1 + (i // 2) % 7
        tail.append(0. if n % 2 and i == n - 1 else (-v if i % 2 else v))
    storage = b"".join(struct.pack("<18f", *row, v, v, -float(row[6]))
                       for row, v in zip(zip(*columns, strict=True), tail, strict=True))
    digest = kit["fingerprint"]
    hashes = [digest(storage)] + [digest(struct.pack(f"<{n}f", *columns[y])) for y in (6, 7)]
    model = kit["Inputs"](n, True)  # FP32 storage and integer equality-class counts
    words = {}
    for x, y in itertools.product(range(15), (6, 7)):
        dot = sum(map(operator.mul, model.center[x], model.center[y]))
        bits = model.replay(x, y, dot, False)["binary64"]  # mixed accumulation and finalization
        words[x, y] = f"{bits:016x}"
    return hashes, words


def check(a):
    if hashlib.sha256(a.oracle.read_bytes()).hexdigest() != PIN:
        raise ValueError("wrong S104 oracle")
    kit = runpy.run_path(str(a.oracle))
    panels = dict(dup2=(7, 7), uniq2=(7, 13), uniq15=kit["ORDER"][:-1], s104=kit["ORDER"])
    trace = a.order == "trace"
    choice = a.case or (["1537", "s104", "graph"] if trace else [])
    cases = [c for c in itertools.product(("1025", "1537", "2048"), panels, ("eager", "graph"))
             if list(c[:len(choice)]) == choice]
    if (len(choice) not in (0, 2, 3) or not cases or not a.dso.startswith("/")
            or any(c in a.dso for c in ',"\r\n')):
        raise ValueError("invalid original driver arguments")
    if a.order == "reverse":
        cases.reverse()
    # Workload selection and expected values come entirely from the requested CLI and kit.
    expected = {n: reconstruct(kit, int(n)) for n in dict.fromkeys(c[0] for c in cases)}
    warm, count = (0, 2) if trace else (2, 8)
    sequence = [("initial", 0, 6, 0)]
    for phase, limit in (("warm", warm), ("trace" if trace else "sample", count)):
        sequence += [(phase, e, 6 + e % 2, step) for e in range(1, limit + 1) for step in range(4)]

    with a.csv.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)

        def expect(*fields, timed=False):
            row = next(rows, [])
            if timed and row and re.fullmatch("[1-9][0-9]{0,19}", row[-1]) and int(row[-1]) < 2**64:
                row.pop()
            elif timed:
                raise ValueError(f"invalid duration at line {rows.line_num}")
            if row != list(map(str, fields)):
                raise ValueError(f"line {rows.line_num} expected {fields!r}, read {row!r}")

        header = next(rows, [])
        if (len(header) != 6 or header[:3] != ["s105", "1", "sm89"] or
                any(not re.fullmatch("[1-9][0-9]{0,9}", x) or int(x) >= 2**32 for x in header[3:])):
            raise ValueError("device header")
        expect("linked", 1, a.dso, a.order, len(cases), warm, count, 3)
        for i, (n, panel, mode) in enumerate(cases):
            hashes, words = expected[n]
            ids = panels[panel]
            peak = 84 * int(n) + 684 + 12 * len(ids)
            expect("case", i, n, panel, mode, 18, len(ids), 1, 2, peak, peak, *hashes)
            for slot, col in enumerate(ids):
                expect("word", i, slot, col, words[col, 6], words[col, 7])
            for details in sequence:
                expect("call", i, n, panel, mode, *details, int(mode == "graph"),
                       *([0] if trace else []), timed=not trace)
        expect("PASS")
        if next(rows, None) is not None:
            raise ValueError("trailing row")
    return dict(header=header, cases=len(cases), calls=len(sequence)*len(cases),
                samples=0 if trace else 32*len(cases), checked=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv", type=Path)
    cli.add_argument("dso")
    cli.add_argument("order", choices=("forward", "reverse", "trace"))
    cli.add_argument("case", nargs="*")
    cli.add_argument("--oracle", type=Path, default=KIT)
    try:
        print(json.dumps(check(cli.parse_args()), sort_keys=True))
    except (ValueError, OSError, csv.Error) as exc:
        cli.error(str(exc))
