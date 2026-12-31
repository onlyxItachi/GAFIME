"""Trace linked draw and setup sites using the installed extension's relative addresses."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent


def need(cond, reason):
    if not cond:
        raise ValueError(reason)


def entries():
    return json.loads((here / "loops.json").read_bytes())


def emit(extension):
    digest = sha256(extension.read_bytes()).hexdigest()
    record, = (r for r in entries() if r["sha256"] == digest)
    nm = subprocess.check_output(["nm", "-D", "--defined-only", extension], text=True)
    init, = (int(line.split()[0], 16) for line in nm.splitlines() if line.endswith(" T PyInit_gafime_py"))
    print("""set pagination off
set print thread-events off
set disable-randomization off
set confirm off
tcatch load gafime_py[.]cpython
run
set language c
set breakpoint pending off""")
    print(f"set $load = (unsigned long)&PyInit_gafime_py - {init:#x}")
    for name, body in record["bodies"].items():
        sites = {k: v["draw"][0] for k, v in body["paths"].items()}
        if body["setup_div"]:
            sites["setup"] = body["setup_div"]
        for label, off in sites.items():
            loc = int(body["address"], 0) + int(off, 0)
            print(f'break *($load + {loc:#x})\ncommands\nsilent\nprintf "HIT {name} {label}\\n"\ncontinue\nend')
    print("continue\nquit $_exitcode")


def compare(records):
    result = []
    for path, entry in zip(records, entries(), strict=True):
        trace = [x for x in path.read_text().splitlines() if
                 x.startswith(("HIT ", "LIBRARY ", "BEGIN ", "RESULT ")) or x == "DONE"]
        need(trace.pop(0) == "LIBRARY " + entry["sha256"], "library")
        arm = {}
        for kind in ("fp32", "mixed", "fp64"):
            for op in ("pair", "order"):
                key = op + " " + kind
                need(trace.pop(0) == "BEGIN " + key, key)
                events = []
                while trace and trace[0].startswith("HIT "):
                    events.append(trace.pop(0)[4:])
                body = op + (("32" if kind != "fp64" else "64") if op == "pair"
                             else ("32" if kind == "fp32" else "64"))
                expected = []
                new = entry["bodies"][body]["setup_div"] is not None
                for j in range(4):
                    if new:
                        expected.append(body + " setup")
                    path_label = ("ordered" if op == "order"
                                  else "overwrite" if new and j else "push")
                    expected += [body + " " + path_label] * 67
                need(expected == events, (key, Counter(events)))
                end = trace.pop(0)
                need(end.startswith("RESULT " + key + " "), end)
                arm[key] = dict(hits=Counter(events), result=end.split()[-1])
        need(trace == ["DONE"], "unexpected event")
        result.append(arm)
    for key, rec in result[0].items():
        need(rec["result"] == result[1][key]["result"], key)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "emit":
        lib, = map(Path, args)
        emit(lib)
    elif mode == "compare":
        compare(list(map(Path, args)))
    else:
        raise SystemExit("emit EXTENSION, or compare TRACE_A TRACE_B")
