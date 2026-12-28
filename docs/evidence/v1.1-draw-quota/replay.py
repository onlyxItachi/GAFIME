"""Replay the historical X/R Core maxT trial using the column study's checks."""

import argparse
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
RECEIPT = "e1060b6b0ad4804bf1933a3ba7259540a8ae67e8870582d22dcf41032f3a2b6e"
COL = runpy.run_path(str(HERE.parent / "v1.1-draw-columns/replay.py"))
read, require, checked = (COL[k] for k in ("read", "require", "checked"))
LIMIT = COL["LIMITS"]["LIMIT"]
OWNER, SLOT = COL["OWNER"], COL["SLOT"]
EXCLUDED = ("thresh", "unfav", "batches")


def load():
    meta = json.loads(read(HERE / "receipt.json", RECEIPT))
    require(meta["columns_receipt"] == COL["RECEIPT"], "column archive")
    prev, driver, historical, *_ = COL["load"]()
    meta["arms"] = {"X": prev["arms"]["X"], "R": meta["arm"]}
    meta["env"] = prev["env"]

    def lines(name):
        return read(HERE / name, meta["sha256"][name]).decode("ascii").splitlines()

    cases = list(map(json.loads, lines("cases.jsonl")))
    cases.extend(c for c in historical if c["case"] in meta["shared"])
    return (
        meta,
        driver,
        cases,
        list(csv.DictReader(lines("workers.csv"))),
        list(csv.DictReader(lines("samples.csv"))),
    )


def schedule(meta, full=False):
    plan = meta["plan"]
    for i, groups in enumerate(plan["order"], 1):
        for group in groups.split():
            if not full and group in EXCLUDED:
                continue
            for arm in "RX" if i in (1, 4) else "XR":
                yield (
                    f"{group}-{i}{arm}",
                    1 if group == "one" else 2,
                    plan["groups"][group],
                )


def policies(c, threads):
    # The levels control has no requested order. Like f64b in the column
    # trial, its bias-corrected scores all vanish, even under reversal.
    if c["case"][2] == "fixed-mi":
        require(
            c["case"] == ["mixed", "fixed", "fixed-mi", 74566, 25, 1]
            and c["family"] == 6
            and c["counters"] == [150, 6, 6]
            and c["output"] == c["replaced"]
            and c["output"][0] == sha256(bytes(6 * 8)).hexdigest()
            and c["oracle"]
            == dict(
                maxima=sha256(bytes(25 * 8)).hexdigest(), counts=[[25]] * 6, checked=6
            ),
            "zero MI control",
        )
        old = COL["eligibility"](c)
    else:
        old = COL["check"](c)
    axis = c["axis_bytes"]
    batch = min(c["case"][4], 32)

    def plan(reserve):
        prefix = 0
        targets = old["window_slots"]
        if axis and batch > 1:
            free = LIMIT - OWNER
            prefix = min(6, max(0, free - axis * reserve) // (axis + SLOT))
            if prefix:
                targets = min(batch, (free - prefix * (axis + SLOT)) // axis)
        charged = axis * targets + (OWNER + prefix * (axis + SLOT) if prefix else 0)
        require(charged <= LIMIT, "order budget")
        missing = c.get("signal", {}).get("missing", [0] * 6)
        return dict(
            prefix=prefix,
            usable=[i for i in range(prefix) if not missing[i]],
            targets=targets,
            charged=charged,
        )

    x = plan(batch)
    require(
        x["usable"] == old["usable_columns"] and x["targets"] == old["window_slots"],
        "X capacity",
    )
    return dict(
        threads=threads,
        axis_bytes=axis,
        eligible=c["eligible"],
        metrics=c["metrics"],
        family=c["family"],
        X=x,
        R=plan(min(2 * threads, batch)),
    )


def wrapper(meta, driver, w, clock, guard):
    # Same supervisor, different job prefix. Normalize only the identifier
    # when using the earlier study's snapshot checks and log formatter.
    samples = [
        dict(x, name=x["name"].replace("quota-", "column-", 1))
        for x in meta["guard_samples"]
    ]
    events = []
    raw = COL["wrapper"](
        w, meta["plan"]["resources"], driver["wheel_basename"], clock, events, samples
    )
    guard.extend(row.replace(b"column-", b"quota-", 1) for row in events)
    return raw.replace(b"column-", b"quota-")


def summarize(values, single):
    result = {}
    for name in values[1, "X"]:
        if not single and name.endswith("_kib"):
            continue
        x, r = ([values[i, a][name] for i in range(1, 5)] for a in "XR")
        paired = [a / b for a, b in zip(x, r)]
        result[name] = dict(
            X=median(x),
            R=median(r),
            ratio=median(x) / median(r),
            paired=paired,
            paired_median=median(paired),
            wins=sum(a > b for a, b in zip(x, r)),
        )
        if name == "warm_ns":
            result[name]["omit_round"] = [
                median(x[:i] + x[i + 1 :]) / median(r[:i] + r[i + 1 :])
                for i in range(4)
            ]
    return result


def check_exclusion(meta, driver, workers):
    """Only the first failed argument check ran. Do not fill in the other 23."""
    bad = meta["excluded_attempt"]
    lines = bad["log"]
    start, end = (ast.literal_eval(lines[i]) for i in (0, -1))
    require(
        bad["worker"] == "thresh-1R"
        and start["name"] == end["name"] == "quota-thresh-1R"
        and start["event"] == "start"
        and end["event"] == "finish"
        and end["rc"] == 2
        and end["reason"] is None
        and lines[1] == "$CHECKOUT/tests/release_measure/time_draw_axes.py: OK"
        and lines[2] == f"dist/{driver['wheel_basename']}: OK"
        and workers[15]["finish_utc"] < lines[3] < workers[16]["start_utc"]
        and lines[-2].endswith("expected a full commit identity and 64..131079 rows")
        and bad["time"].startswith("Command exited with non-zero status 2\n")
        and bad["tmp"] == "",
        "excluded CLI attempt",
    )
    checked(
        b"".join((json.dumps(row) + "\n").encode() for row in (start, end)),
        bad["budget_sha256"],
        "rejection guard",
    )


def recover(meta, driver, cases, workers, samples):
    require(len(workers) == len({w["pid"] for w in workers}) == 88, "worker count")
    require(
        len(cases) == len({tuple(c["case"]) for c in cases}) == 18
        and len(samples) == 152,
        "coverage",
    )
    cases = {tuple(c["case"]): c for c in cases}
    ordered = {}
    clocks = {}
    files, process, logs, guard = {}, {}, {}, []
    cursor = iter(samples)
    previous = ""
    for w, (name, threads, flags) in zip(workers, schedule(meta), strict=True):
        require(w["worker"] == name and int(w["pid"]) > 0, "schedule")
        require(previous < w["start_utc"] < w["finish_utc"], "chronology")
        previous = w["finish_utc"]
        group, code = name.split("-")
        keys, repeats, resident = COL["workload"](flags)
        env = dict(meta, env=dict(meta["env"], rayon=str(threads)))
        chunks = []
        for k in keys[::-1] if int(code[0]) % 2 == 0 else keys:
            c = cases[k]
            blob, times = COL["reconstruct"](
                env, driver, w, c, next(cursor), repeats, resident
            )
            chunks.append(blob)
            # GNU time observes exit as well. Only single-case workers
            # have attributable process RSS, filtered in summarize().
            times["maxrss_kib"] = int(w["maxrss_kib"])
            if (group, k) not in ordered:
                ordered[group, k] = policies(c, threads)
            clocks.setdefault((group, k), {})[int(code[0]), code[1]] = times
        files[name] = checked(b"".join(chunks), w["sha256"], name)
        process[name] = (
            " ".join(w[k] for k in COL["LIMITS"]["PROCESS"]) + "\n"
        ).encode()
        logs[name] = wrapper(meta, driver, w, process[name], guard)
    require(
        next(cursor, None) is None and {k for g, k in ordered} == set(cases),
        "unused records",
    )
    for key, streams in (("workers", files), ("time", process), ("portable", logs)):
        checked(b"".join(streams.values()), meta["sha256"][key], key)
    budget = checked(b"".join(guard), meta["sha256"]["budget"], "budget")
    reports = [
        dict(
            group=g,
            case=k,
            policy=details,
            **summarize(
                clocks[g, k], len(COL["workload"](meta["plan"]["groups"][g])[0]) == 1
            ),
        )
        for (g, k), details in ordered.items()
    ]
    check_exclusion(meta, driver, workers)
    return files, process, logs, budget, reports


def table_row(r):
    w = r["warm_ns"]
    c = " ".join(r["case"][:3]).replace("signal-", "")

    def slots(a):
        p = r["policy"][a]
        return f"{p['targets']}/{p['prefix']}/{len(p['usable'])}"

    first = " | ".join(
        f"{r[k]['ratio']:.3f}" for k in ("eager_ns", "first_ns", "after_replace_ns")
    )
    return (
        f"| {r['group']} | {c} | {slots('X')} | {slots('R')} | "
        f"{w['X'] / 1e6:.4f} | {w['R'] / 1e6:.4f} | {w['ratio']:.3f} | {w['paired_median']:.3f} | {w['wins']}/4 | {first} |"
    )


def memory_row(r):
    def delta(key):
        return int(r[key]["R"] - r[key]["X"])

    peak = r["peak_kib"]
    return (
        f"| {r['group']} | {delta('pre_oracle_kib'):+,} | "
        f"{peak['X']:,.0f} | {peak['R']:,.0f} | {delta('peak_kib'):+,} | "
        f"{delta('maxrss_kib'):+,} |"
    )


def raw(args, meta, files, clocks, logs):
    prefix = b"$CHECKOUT"
    if args.check_raw:
        first = next(iter(files))
        line = (args.check_raw / f"quota-{first}.log").read_bytes().splitlines()[1]
        prefix = line.split(b"/tests/release_measure/")[0]
    elif args.original_checkout:
        prefix = args.original_checkout.encode()
    portable = prefix == b"$CHECKOUT"
    source = {k: v.replace(b"$CHECKOUT", prefix) for k, v in logs.items()}
    checked(
        b"".join(source.values()),
        meta["sha256"]["portable" if portable else "logs"],
        "wrapper logs",
    )
    items = {}
    for path, blob in COL["streams"](files, clocks, source):
        items[
            path.replace("draw-columns/", "draw-quota/").replace("column-", "quota-")
        ] = blob
    failure = meta["excluded_attempt"]
    excluded = ("\n".join(failure["log"]) + "\n").encode().replace(b"$CHECKOUT", prefix)
    if not portable:
        checked(excluded, failure["log_sha256"], "CLI failure")
    items["quota-thresh-1R.log"] = excluded
    for ext in ("time", "tmp"):
        items["draw-quota/thresh/1R." + ext] = failure[ext].encode()
    root = args.restore or args.check_raw
    if args.restore:
        root.mkdir()
    for path, blob in items.items():
        dest = root / path
        if args.restore:
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as stream:
                stream.write(blob)
        require(dest.read_bytes() == blob, path)
    actual = {
        p.relative_to(root).as_posix()
        for p in (root / "draw-quota").glob("*/*")
        if p.suffix in (".time", ".tmp", ".jsonl")
    }
    require(
        actual == {k for k in items if k.startswith("draw-quota/")},
        "unexpected worker files",
    )
    print("88 successful workers and one excluded attempt verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original-checkout",
        help="historical driver path for exact local wrapper restoration",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--schedule", action="store_true")
    mode.add_argument("--budget", action="store_true")
    mode.add_argument("--check-raw", type=Path)
    mode.add_argument("--restore", type=Path)
    args = parser.parse_args()
    if args.original_checkout and not args.restore:
        parser.error("--original-checkout requires --restore")
    data = load()
    meta = data[0]
    files, clocks, logs, guard, report = recover(*data)
    if args.summary:
        print(json.dumps(report, indent=2))
    elif args.budget:
        sys.stdout.buffer.write(guard)
    elif args.schedule:
        for name, jobs, flags in schedule(meta):
            print(name, jobs, ("--reverse " if int(name[-2]) % 2 == 0 else "") + flags)
    elif args.restore or args.check_raw:
        raw(args, meta, files, clocks, logs)
    else:
        for r in report:
            print(table_row(r))
        print()
        for r in report:
            if "maxrss_kib" in r:
                print(memory_row(r))


if __name__ == "__main__":
    main()
