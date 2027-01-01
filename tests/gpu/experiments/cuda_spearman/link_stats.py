"""Pair CUDA graph launch topology with counters from separate executions.

Use only the recorded tool versions and the raw base-unit Metric page.
No wall clock, kernel duration or attribution to individual source lines.
"""

import argparse
import csv
import json
import lzma
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
TRACE = runpy.run_path(str(HERE / "trace.py"))
CHECK = runpy.run_path(str(HERE / "check_link.py"))
need = TRACE["need"]
digest = TRACE["digest"]
ARMS = TRACE["LIBS"]
MEASURED = (
    "smsp__inst_executed.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
)
# Pinned Systems and Compute names differ (namespaces, template rendering).
NAMES = {
    "X": (
        "ea8c66d2489ebfb0fc86a2d33216933618bbbedbb8e5cf9a26e0492361dc2183",
        "b9a06bfb866ba6ebc0f2a0609203659cbeafd16486dc838ae37cf8db0e1331ea",
    ),
    "Y": (
        "d7592214f708798e30da8db8a3cff04be9ba082b7f83825074a8fcf7cdce8544",
        "78a489cdb776dd092ee807bdceeb2de973f923d512728e0e6ca1a8faeaf150b5",
    ),
    "R": (
        "234b4107a4be401e6c4d87fb8c3880562e386ed201d4f4bceb975e29ad21171b",
        "0d8b193556ce36cf15d0029f6b9799f7742ebe0b0dc8c795f3e76a2f68378c2f",
    ),
    "stock": (
        "18531cd348d2a0ad3b7381bc4c4eee15698b7cb616fc4e478ffa3cf6ed32b413",
        "0cfd0b5b4ecb579438e13a1655be01ad41eb6e1d80514c7a90284f2b1efbe35b",
    ),
    "scan": (
        "3dc4cbf9b651680878b4b582af5e8f55dc12aa15cc845be5f55a5062bcd0ea1f",
        "8f0b42f2e32d01052ced134905b806bfbd7249d983f8a3a5052a42b65fb0fcce",
    ),
    "radix": (
        "eaf3fb0c391fa8ea2a01c7297194fd8ccf801498c4f14286ede1d68fcafe2b93",
        "4bf92b8061b1e8c9e3ab96ce7b5fbb946a0de2cbbbd701e2148a41daccd23588",
    ),
}
PINNED = "b9301a4f98e2f9173be74d5742f3b981df08abef215c5fc13bfa075476e1b339"
PREFIX = "/fixture.so"
DRIVER = "d5d1d31ed4b65642d126578f5d4bb5e5a0592ba12330d29857e195d33aaf0fc9"
BINARY = "dfd83b981e28b60bc19837c19bbba7600f8286bc6d194f752907ee2febb99fdd"
FIELDS = (
    "ID",
    "Process Name",
    "Device",
    "CC",
    "Kernel Name",
    "Grid Size",
    "Block Size",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    *MEASURED,
)


def metrics(p):
    lines = p.read_text().splitlines()
    i = next(i for i, s in enumerate(lines) if s.startswith('"ID",'))
    need(all(s.startswith(("==WARNING==", "==PROF==")) for s in lines[:i]), "preamble")
    r = csv.DictReader(lines[i:], strict=True)
    units = next(r)
    need(
        len(set(r.fieldnames)) == len(r.fieldnames) and units[MEASURED[0]] == "inst",
        "raw header",
    )
    out = []
    for row in r:
        need(None not in row and None not in row.values(), "unbalanced row")
        out.append({key: row[key] for key in FIELDS})
    return out


def expected(arm):
    yield ("X", 18, 0, 0)
    launch = 0
    for graph, count in enumerate((1, 4, 4), start=1):
        yield ("Y", 1, 0, 0)
        yield ("R", 7, 0, 0)
        for _ in range(count):
            launch += 1
            yield (arm if arm in ("stock", "scan") else "radix", 16, graph, launch)


def compare(arm, t, table):
    TRACE["check_graph"](t)
    wanted = list(expected(arm))
    need(
        len(wanted) == len(t["events"]) == len(table) and t["graphs"] == 3,
        "launch count",
    )
    totals = []
    for i, ((key, width, g, replay), event, row) in enumerate(
        zip(wanted, t["events"], table, strict=True)
    ):
        sig, ncu = NAMES[key]
        need(event == [sig, width, 1, 1, g, replay], ("event", i))
        _, _, cta, regs, static, dynamic = t["catalog"][sig]
        need(cta == [256, 1, 1], "block")
        need(row["ID"] == str(i) and row["Process Name"] == "linktiming", "process")
        need(row["Device"] == "0" and row["CC"] == "8.9", "device")
        need(digest(row["Kernel Name"].encode()) == ncu, ("name", key))
        need(
            row["Grid Size"] == f"({width}, 1, 1)"
            and row["Block Size"] == "(256, 1, 1)",
            "grid",
        )
        need(
            [int(row[f]) for f in FIELDS[7:10]] == [regs, static, dynamic], "resources"
        )
        values = [int(row[f]) for f in MEASURED]
        need(values[0] > 0 and min(values) >= 0, "counters")
        totals.append(values)
    return totals


def project(root, arm):
    trace = root / ("tl107trace" + arm)
    p = root / ("sl105a" + arm)
    files = TRACE["checked"](p, "binary.sha")
    name = (p / "pin").read_text().splitlines()[-1]
    paths = {"trace": trace}
    paths.update({r: root / ("tlu107" + r + arm) for r in "ab"})
    captures = {r: TRACE["checked"](d, "files.sha") for r, d in paths.items()}
    out = (trace / "out").read_text()
    path = str((p / name).resolve(strict=True))
    need(out.count(path) == 1, "DSO identity")
    rec = dict(
        payload=files[name],
        captures=captures,
        graph=TRACE["inspect"](trace / "nsys.sqlite"),
        rows={r: metrics(paths[r] / "metric.csv") for r in "ab"},
    )
    return rec, out.replace(path, PREFIX)


def capture(root):
    data = dict(driver=TRACE["checked"](root / "tl107a", "inputs"), arms={})
    for arm in ARMS:
        data["arms"][arm], text = project(root, arm)
        need(data.setdefault("result", text) == text, "application output")
    return data


def verify(record, p):
    need(digest(record.read_bytes()) == TRACE["PUBLISHED"], "linked receipt")
    with lzma.open(record, "rt") as f:
        linked = json.load(f)
    need(set(p["arms"]) == set(ARMS), "missing arm")
    need(
        p["driver"]["linktiming.cpp"] == DRIVER
        and p["driver"]["linktiming"] == BINARY
        and p["driver"]["typed.cpp"] == TRACE["ABI"],
        "driver",
    )
    with TemporaryDirectory() as d:
        path = Path(d) / "trace.csv"
        path.write_text(p["result"], encoding="utf-8")
        check = CHECK["check"](
            SimpleNamespace(
                csv=path, dso=PREFIX, order="trace", case=[], oracle=CHECK["KIT"]
            )
        )
    need(check["calls"] == 9 and check["samples"] == 0 and check["cases"] == 1, "calls")
    common = {}
    print(
        "arm regs warp/score load-conflicts/score store-conflicts/score warp/Y-build warp/all"
    )
    for arm in ARMS:
        rec = p["arms"][arm]
        need(rec["payload"] == linked["builds"][arm]["payload"], "DSO hash")
        captures = rec["captures"]
        need(
            set(captures) == {"trace", "a", "b"} and set(rec["rows"]) == {"a", "b"},
            "captures",
        )
        for mode, f in captures.items():
            need(
                f["err"] == digest(b"") and f["out"] == captures["trace"]["out"],
                "differential",
            )
            need(
                f["check"]
                == digest((json.dumps(check, sort_keys=True) + "\n").encode()),
                "check input",
            )
            for key in ("device", "version"):
                role = (
                    key if key == "device" else ("nsys" if mode == "trace" else "ncu")
                )
                need(common.setdefault(role, f[key]) == f[key], "environment")
            if mode == "trace":
                need(
                    f["proferr"] == digest(b"") and len(f["nsys.sqlite"]) == 64, "nsys"
                )
            else:
                need(
                    f["rc"] == digest(b"0\n")
                    and len(f["metric.csv"]) == 64
                    and common.setdefault("flags", f["flags"]) == f["flags"],
                    "ncu",
                )
        a, b = [compare(arm, rec["graph"], rec["rows"][r]) for r in "ab"]
        # Store wavefront counts can vary. Preserve both observations.
        need(
            all(x[:4] == y[:4] for x, y in zip(a, b, strict=True)),
            "unstable instruction or conflict count",
        )
        need(
            all(a[i][:3] == a[3][:3] for i in (6, 7, 8, 9, 12, 13, 14, 15)),
            "replay counts",
        )
        need(a[2][0] == a[5][0] == a[11][0], "Y ranks")
        print(
            arm,
            rec["rows"]["a"][3]["launch__registers_per_thread"],
            *a[3][:3],
            a[2][0],
            sum(r[0] for r in a),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("linked", type=Path)
    cli.add_argument("profile", type=Path)
    cli.add_argument("--capture", type=Path, metavar="RUN")
    a = cli.parse_args()
    if a.capture:
        data = capture(a.capture)
        verify(a.linked, data)
        raw = TRACE["encode"](data).encode()
        need(
            not any(k in raw for k in (b"/home/", b"/run/user/", b"/tmp/")),
            "unfiltered path",
        )
        with lzma.open(a.profile, "xb", preset=4) as f:
            f.write(raw)
    else:
        need(digest(a.profile.read_bytes()) == PINNED, "pinned counter receipt")
        with lzma.open(a.profile, "rt") as f:
            verify(a.linked, json.load(f))


if __name__ == "__main__":
    main()
