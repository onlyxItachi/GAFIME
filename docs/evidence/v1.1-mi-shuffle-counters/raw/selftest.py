"""Synthetic offline controls. No worker or hardware access. No files written."""

import csv
import io
import json
import runpy
from pathlib import Path
from unittest.mock import patch

m = runpy.run_path(str(Path(__file__).with_name("read.py")))
words = m["oracle"]()
arm_order = [0, 1, 7, 2, 6, 3, 5, 4]


def fixture(group="div", launch=0):
    key = group, 2, "gcc", 2048, launch
    events = m["COMMON"] + m["EXTRA"][group]
    header = dict(study="L34-pmu-1", group=group, events=events, launch=launch, cpu=2,
                  tile=2048, reverse_copy=launch & 1, arms=m["ARMS"])
    lines = [m["encoded"](header)]
    for pos in range(10):
        n = tuple(words)[((9 - pos if launch & 2 else pos) + 5 * (launch // 4)) % 10]
        x, y = words[n]
        empty = [[12 + i, 14, 8, 8, 4, 2] + [0] * (len(events) - 2) for i in range(8)]
        samples = []
        for row in range(8):
            for col in arm_order:
                a = (launch + row + col) % 8
                count = (n - 1) * (4, 4, 4, 2, 2, 1, 2, 1)[a]
                extra = [count + int(a == row == 0), 0][:len(events) - 2]
                samples.append([a, 240 + a, 200, 120, 120, 24 * (a + 1), 48, *extra])
        lines.append(m["encoded"](dict(rows=n, draws=4, input_fnv=x, result_fnv=y,
                                       empty=empty, samples=samples)))
    return key, b"\n".join(lines) + b"\n"


def reject(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError(f"{func.__name__} accepted invalid fixture")


assert m["series"]([[1, 1, 1, 1, 12, 1, 3], [1, 1, 1, 1, 1, 1, 0]], 7) == [4, None]
for group in m["EXTRA"]:
    key, raw = fixture(group, 7)
    m["worker"](raw, key, words)
key, raw = fixture()
parsed = m["worker"](raw, key, words)
report = m["diagnostics"]("div", parsed)
assert report["staged_divides"] == {"count": 480, "exact": 470, "delta_range": [0, 1]}
assert report["samples"]["silent"] == ["ex_div_busy"]
assert report["empty"]["ranges"]["wall_minus_thread_ns"] == [-2, 5]
for bad in (raw[:-1], raw + b"\n", raw.replace(b'"rows":', b'"rows":0,"rows":', 1),
            raw.replace(b'"ex_div_count",4,212', b'"ex_div_count",4,211', 1)):
    reject(m["worker"], bad, key, words)
for i, value in [(0, "portable"), (1, 6), (3, 512), (4, 1)]:
    reject(m["worker"], raw, (*key[:i], value, *key[i+1:]), words)
for path, value in [
    (["rows"], 8197), (["input_fnv"], True), (["result_fnv"], 0), (["draws"], 3),
    (["empty"], []), (["empty", 0, 3], 7), (["samples", 0], [1]),
    (["samples", 0, 0], 1), (["samples", 0, 1], 0), (["samples", 0, 2], True),
    (["samples", 0, 3], 0), (["samples", 0, 4], 100), (["samples", 0, 5], 0),
    (["samples", 0, 5], (1 << 64) - 1), (["samples", 0, 6], 0), (["samples", 0, 7], 1 << 64), (["samples", 0, 8], -1),
]:
    lines = raw.splitlines(keepends=True)
    doc = node = json.loads(lines[1])
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = value
    lines[1] = m["encoded"](doc) + b"\n"
    reject(m["worker"], b"".join(lines), key, words)

files, rows = {}, [",".join(m["ROSTER"])]
for k in range(8):
    _, data = fixture("div", k)
    files[str(k)] = data
    rows.append(f"div,2,gcc,2048,{k},{k},{m['sha'](data)}")


def roster(lines):
    with patch.dict(m["load_roster"].__globals__, read=lambda path, limit: files[path.name]):
        return m["load_roster"]("\n".join(lines).encode(), Path("."), words)


corpus = roster(rows)
reject(roster, rows[:-1])
reject(roster, rows + [rows[1]])
reject(roster, rows + [rows[1].replace("gcc", "clang")])
reject(roster, [*rows[:-1], rows[-1] + "0"])


class Buffer(io.StringIO):
    def __exit__(self, *args):
        pass


buffers = {}


def capture(path, *args, **kwargs):
    buffers[path.name] = Buffer()
    return buffers[path.name]


with patch.object(Path, "mkdir"), patch.object(Path, "open", capture):
    m["tables"](Path("virtual"), corpus)


def read(name):
    return csv.DictReader(io.StringIO(buffers[name].getvalue()))


assert sum(1 for _ in read("arms.csv")) == 8 * 10 * 8 * 8
assert sum(1 for _ in read("empty.csv")) == 8 * 10 * 8
assert sum(1 for _ in read("divides.csv")) == 8 * 10 * 6
assert next(read("divides.csv"))["delta_0"] == "1"
assert next(read("empty.csv"))["first"] == "12"
pairs = list(read("pairs.csv"))
assert len(pairs) == 10 * 8 * 7
assert sum(int(r["same_tasks"]) for r in pairs) == 4 * 8
assert all(r["signs"] == "????????" for r in pairs if r["field"] == "ex_div_busy")
assert next(r for r in pairs if r["field"] == "cycles")["median_ratio"] == "0.8"
assert all(r["median_ratio"] == "1" for r in read("shifts.csv") if r["field"] == "cycles")
print("PASS synthetic PM34 record, roster, zero, control and paired table checks")
