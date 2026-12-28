"""Check the archived adaptive MI experiment without running any captured code."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha1, sha256
import io
import json
import lzma
import math
from pathlib import Path
import re
from statistics import median
import struct


ARCHIVE = "fd8a20ad386e176856d3f7099eeac788d63a3dc15fc1c894ba6291b11133b9cb"
REV = "33bca97818923b6eeef213357bcf24612301e52c"
TREE = "d3beeff7aaba12eac38d9c5ea48db05281fc5582"
ORIGINAL = "73f4db8c89daae72ed903c68dc37d7348b1bcec0aebf8ced8160fc30e3359de7"
REVIEWED = "90a704a9f4e23cfc67f4aad651ce10848b123172ae0be8c17e138676d89c564f"
INPUTS = {
    "precision": "crates/gafime-cpu/src/kernels/precision.rs",
    "combos": "crates/gafime-orchestrator/src/plan/combos.rs",
    "types": "crates/gafime-types/src/lib.rs",
}
OMITTED = {
    "run.sh",
    "review.py",
    "mi-terms-a-check.plan",
    "mi-terms-a-time.plan",
    "probe",
    "probe.s",
}
STEPS = ("build", "check", "1", "2", "3", "4", "review")
ARMS = "APQTUS"
MODES = ("joint32", "labels64", "joint64", "labels32")
GRID = (
    "id bins n pattern seed stamp nx ny rx cy pairs occupied keys small th uh sh skip bits32 bits64"
).split()
COLUMNS = "process,ordinal,id,mode,stamp,bits,round,calls,order,A,P,Q,T,U,S"
RATIOS = "AP AQ AT AU AS PQ PT PU PS QT QU QS TU SU".split()
PREFLIGHT = "verified,fixtures=87,counter_tables=308,reductions=2,arms=6\n"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(content):
    return sha256(
        content if isinstance(content, bytes) else content.encode()
    ).hexdigest()


def load():
    raw = Path(__file__).with_name("raw.json.xz").read_bytes()
    check(digest(raw) == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(raw))


def generate(files):
    """Reconstruct Rust by inclusive line ranges, independently of extract.py."""

    def section(tag, first, last):
        lines = files[f"pin_{tag}.rs"].splitlines(keepends=True)
        return "".join(lines[first - 1 : last])

    def p(first, last):
        return section("precision", first, last)

    control = (
        "#![allow(dead_code)]\nuse std::cmp::Ordering;\n"
        + section("types", 81, 86)
        + section("combos", 11, 12)
        + section("combos", 169, 183)
        + p(1371, 1378)
        + p(1405, 1429)
        + p(1444, 1707)
        + "trait Reduction: Sized {\n"
        + p(776, 776)
        + "}\n"
        + "impl Reduction for f32 {\n"
        + p(799, 802)
        + "impl Reduction for f64 {\n"
        + p(828, 831)
        + p(1011, 1023)
        + "#[inline(never)]\nfn label_joint<C: MiCount>(\n"
        + p(1012, 1015)
        + ") -> Vec<C> {\n"
        + p(1017, 1020)
        + "    joint\n}\n\n"
    )
    trace = ""
    for width, first, last in [(32, 1590, 1631), (64, 1666, 1707)]:
        body = p(first, last).replace(
            f"corrected_mi_f{width}_with_marginals_and_total", f"trace_f{width}"
        )
        body = body.replace("normalize: bool,", "normalize: bool, raw: &mut Vec<u64>,")
        trace += body.replace(
            "mi += pxy * (pxy / (px * py)).ln();",
            "let t = pxy * (pxy / (px * py)).ln(); raw.push(u64::from(t.to_bits())); mi += t;",
        )
    probe = control + trace + '\ninclude!("terms.rs");\ninclude!("study.rs");\n'
    return {"control.rs": control, "trace.rs": trace, "probe.rs": probe}


def frames(assembly):
    """Extract this compiler's uninstrumented x86-64 summation prologues."""
    pattern = r"^_RI\w+_5probe5sum(32|64)(m|y)Kj([1-4])_Kb0_EB2_:\n(.*?)\.cfi_endproc"
    result = {}
    for match in re.finditer(pattern, assembly, re.M | re.S):
        width, counter, arm, body = match.groups()
        key = f"{width}/u{32 if counter == 'm' else 64}/{ARMS[int(arm)]}"
        prologue = body.split(".cfi_offset %rbx,", 1)[0]
        amounts = list(map(int, re.findall(r"subq\s+\$(\d+), %rsp", prologue)))
        cfa = max(map(int, re.findall(r"\.cfi_def_cfa_offset (\d+)", prologue)))
        check(
            key not in result
            and body.count("pushq") == prologue.count("pushq") == 6
            and cfa == 8 + 48 + sum(amounts)
            and re.findall(r"\t(\w+)\t[^\n]*, %rsp$", body, re.M)
            == ["subq"] * len(amounts) + ["addq"]
            and f"addq\t${sum(amounts)}, %rsp" in body,
            "assembly frame",
        )
        result[key] = {
            "sub": amounts,
            "saved": 48,
            "cfa": cfa,
            "frame": cfa - 8,
            "line": 1 + assembly.count("\n", 0, match.start()),
        }
    check(len(result) == 16, "assembly inventory")
    return result


def verify(data, source=None, against=None, logs=None):
    files = data["files"].copy()
    check(set(data) == {"files", "joints", "guards", "frames"}, "archive inventory")
    check(digest(files["required"]) == ORIGINAL, "build manifest")
    check(digest(files["reviewed"]) == REVIEWED, "review manifest")
    ids = [REV, TREE]
    for tag, path in INPUTS.items():
        body = files[f"pin_{tag}.rs"].encode()
        obj = sha1(f"blob {len(body)}\0".encode() + body, usedforsecurity=False)
        ids.append(f"100644 blob {obj.hexdigest()}\t{path}")
        if source is not None:
            check((source / path).read_bytes() == body, "source " + path)
    check(files["source"].splitlines() == ids, "source identity")
    generated = generate(files)
    check(not files.keys() & (generated.keys() | {"joints.bin"}), "duplicate inputs")
    files.update(generated)
    joint = data["joints"]
    check(
        len(joint) == 197792 and all(type(k) is int and 0 <= k < 2**32 for k in joint),
        "joint payload",
    )
    files["joints.bin"] = struct.pack(f"<{len(joint)}I", *joint)
    names = {"reviewed"}
    manifests = ["required", "checked", "admitted", "reviewed"]
    manifests += [f"process{i}.csv.sha256" for i in range(1, 5)]
    for manifest in manifests:
        for line in files[manifest].splitlines():
            expected, name = line.split("  ")
            check(
                name == Path(name).name and name not in ("", ".", ".."), "receipt path"
            )
            if name not in OMITTED:
                names.add(name)
                check(digest(files[name]) == expected, f"receipt {name}")
            if against is not None:
                check(
                    digest((against / name).read_bytes()) == expected,
                    f"original {name}",
                )
    check(files.keys() == names, "file inventory")
    if against is not None:
        check(
            digest((against / "reviewed").read_bytes()) == REVIEWED, "original review"
        )
        check(
            frames((against / "probe.s").read_text()) == data["frames"],
            "original frames",
        )
    check(
        set(data["frames"])
        == {f"{w}/u{c}/{a}" for w in [32, 64] for c in [32, 64] for a in "PQTU"},
        "frame inventory",
    )
    for row in data["frames"].values():
        check(
            row["line"] > 0
            and row["saved"] == 48
            and row["cfa"] == row["frame"] + 8
            and row["frame"] == sum(row["sub"]) + 48
            and min(row["sub"]) > 0,
            "frame arithmetic",
        )
    outputs = {
        "build": ORIGINAL + "  required\n" + files["compiler"] + files["source"],
        "check": files["check.log"] + files["gate"] + files["admitted"],
        "review": files["summary.txt"] + files["reviewed"],
    }
    previous = None
    limits = (20, 18, 13, 13, 13, 13, 8)
    for step, limit, g in zip(STEPS, limits, data["guards"], strict=True):
        start, stop = (datetime.fromisoformat(g[k]) for k in ("start", "finish"))
        check(
            g["step"] == step
            and g["rc"] == 0
            and g["reason"] is None
            and start.tzinfo == stop.tzinfo == timezone.utc
            and (previous is None or previous <= start)
            and start <= stop
            and 0 < g["elapsed"] <= limit
            and abs((stop - start).total_seconds() - g["elapsed"]) <= 1.001,
            "guard stamp",
        )
        previous = stop
        output = (
            outputs[step] if step in outputs else files[f"process{step}.csv.sha256"]
        )
        check(digest(output) == g["output"], "guard output")
        if logs is not None:
            original = (logs / f"mi-terms-a-{step}.log").read_bytes()
            check(digest(original) == g["log"], "guard log")
    return files


def grid():
    for b in (4, 8, 12, 16, 24, 32, 48, 64, 96):
        n = 8 * b * b
        for pattern in ("independent", "balanced", "diagonal", "power"):
            yield b, n, pattern, 2131
        yield b, n + b // 2, "offset", 2131
        if b in (8, 16, 32, 64, 96):
            for pattern in ("spike", "rare", "target2", "partial", "rounded"):
                yield b, n, pattern, 2131
            yield b, 10 * n + b // 2, "deep", 2131
        if b in (16, 48, 96):
            yield b, n, "balanced", 6823
            yield b, n + b // 2, "offset", 6823
        if b in (32, 96):
            yield b, 1048579, "large", 2131
        if b in (16, 32, 96):
            yield b, b * b * (b + 1) // 2, "cycle", 2131
        if b == 16:
            yield b, 123136, "collision", 2131


def census(rec, a):
    """Count exact ordered triples and reconstruct both bounded replacement policies."""
    nx, ny, b, n, pattern = (rec[k] for k in ("nx", "ny", "bins", "n", "pattern"))
    x = [sum(a[i : i + ny]) for i in range(0, len(a), ny)]
    y = [sum(a[j::ny]) for j in range(ny)]
    check(sum(x) == n and min(x) and min(y), "joint partition")
    if pattern in (
        "independent",
        "balanced",
        "offset",
        "diagonal",
        "deep",
        "large",
        "partial",
    ):
        expected = [((i + 1) * n + b - 1) // b - (i * n + b - 1) // b for i in range(b)]
        check(x == y == expected, "rank populations")
    if pattern == "diagonal":
        check(all(not k or i // b == i % b for i, k in enumerate(a)), "diagonal")
    if pattern in ("cycle", "collision"):
        step = 64 if pattern == "collision" else 1
        check(
            all(k == 1 + step * ((i // b + i % b) % b) for i, k in enumerate(a)),
            "cyclic counts",
        )
    rx, cy = len(set(x)), len(set(y))
    admit = max(rx, cy) <= 3
    skip = len(a) < 256 or sum(1 for k in a[:32] if k) < 16
    keys = [(x[i // ny], y[i % ny], k) for i, k in enumerate(a) if k]
    small = [key for key in keys if key[2] <= 64]
    # Consecutive equal tags at a particular slot are hits. Use actual populations
    # instead of assigning the Rust class numbers.
    slots = {}
    for row, col, k in keys:
        slots.setdefault((row, col, k % 64), []).append(k)
    uh = sum(u == v for seq in slots.values() for u, v in zip(seq, seq[1:]))
    uh = uh if admit else 0
    th = len(small) - len(set(small)) if admit else 0
    expected = dict(
        rx=rx,
        cy=cy,
        pairs=len({entry[:2] for entry in keys}),
        occupied=len(keys),
        keys=len(set(keys)),
        small=len(small),
        th=th,
        uh=uh,
        sh=0 if skip else uh,
        skip=int(skip),
    )
    check(all(rec[key] == value for key, value in expected.items()), "reuse census")
    # Independent diagnostic. This count-ratio form and fsum have different
    # rounding from both real reduction paths.
    score = math.fsum(k / n * math.log((k * n) / (u * v)) for u, v, k in keys)
    return max(0.0, score - (nx - 1) * (ny - 1) / (2 * n))


def tables(files):
    check(files["check.log"] == PREFLIGHT, "preflight")
    records = csv.DictReader(io.StringIO(files["grid.csv"]))
    check(records.fieldnames == GRID, "grid header")
    binary = files["joints.bin"]
    rows, errors = [], {32: [], 64: []}
    offset = 0
    for ident, (r, spec) in enumerate(zip(records, grid(), strict=True)):
        check(r.keys() == set(GRID), "grid shape")
        entry = {k: v if k == "pattern" else int(v) for k, v in r.items()}
        check(
            tuple(entry[k] for k in GRID[:5]) == (ident, *spec)
            and 0 <= entry["stamp"] < 2**64,
            "fixture",
        )
        nx, ny, b = entry["nx"], entry["ny"], spec[0]
        check(2 <= nx <= b and 2 <= ny <= b, "dimensions")
        size = nx * ny
        check(offset + 4 * size <= len(binary), "truncated table")
        cells = struct.unpack_from(f"<{size}I", binary, offset)
        offset += 4 * size
        reference = census(entry, cells)
        for width, fmt in ((32, "<f"), (64, "<d")):
            bits = entry[f"bits{width}"]
            check(0 <= bits < 2 ** (width - 1), "result sign or width")
            (score,) = struct.unpack(fmt, bits.to_bytes(width // 8, "little"))
            check(math.isfinite(score), "result finite")
            errors[width].append(abs(score - reference))
        rows.append(entry)
    check(offset == len(binary) and len(rows) == 87, "table count")
    return rows, {width: max(errs) for width, errs in errors.items()}


ORDERS = ("APSQUT", "PQATSU", "QTPUAS", "TUQSPA", "USTAQP", "SAUPTQ")


def trials(files, guards, fixtures):
    """Recover every integer duration before summarizing. All arms used equal calls."""
    samples = {(i, mode): [[], [], [], []] for i in range(87) for mode in range(4)}
    for proc in range(1, 5):
        sequence = list(range(87))
        if proc > 2:
            sequence = sequence[43:] + sequence[:43]
        if proc % 2 == 0:
            sequence.reverse()
        lines = files[f"process{proc}.csv"].splitlines()
        check(len(lines) == 1 + 87 * 4 * 6 and lines[0] == COLUMNS, "clock grid")
        elapsed = 0
        for index, line in enumerate(lines[1:]):
            ordinal, trial = divmod(index, 6)
            pos, block = divmod(ordinal, 4)
            ident = sequence[pos]
            mode = (block + proc + ident) % 4
            row = fixtures[ident]
            size = row["nx"] * row["ny"]
            budget = (
                131072 // (row["n"] + 8 * size) if mode in (1, 3) else 24576 // size
            )
            calls = min(1024, max(1, budget))
            order = ORDERS[(ident + mode + proc + trial) % 6]
            if proc % 2 == 0:
                order = order[::-1]
            fields = line.split(",")
            check(
                len(fields) == 15
                and list(map(int, fields[:4])) == [proc, ordinal, ident, mode],
                "case order",
            )
            check(int(fields[4]) == row["stamp"], "label fingerprint")
            check(int(fields[5]) == row["bits" + MODES[mode][-2:]], "score bits")
            check(fields[6:9] == [str(trial), str(calls), order], "batch schedule")
            ns = tuple(map(int, fields[9:]))
            check(min(ns) > 0, "positive durations")
            elapsed += sum(ns)
            samples[ident, mode][proc - 1].append(tuple(t / calls for t in ns))
        check(elapsed <= (guards[proc + 1]["elapsed"] + 0.001) * 1e9, "guard clock")
    return samples


def summarize(row, mode, processes):
    nz = row["occupied"]
    out = dict(
        mode=MODES[mode],
        **row,
        density=nz / (row["nx"] * row["ny"]),
        ideal=(nz - row["keys"]) / nz,
        T_hit=row["th"] / nz,
        U_hit=row["uh"] / nz,
    )
    by_process = {}
    for i, arm in enumerate(ARMS):
        values = [median(t[i] for t in batch) / 1000 for batch in processes]
        by_process[arm + "_us"] = values
        # Match the captured report's conversion after taking both medians.
        out[arm + "_us"] = (
            median(median(t[i] for t in batch) for batch in processes) / 1000
        )
    for pair in RATIOS:
        i, j = (ARMS.index(k) for k in pair)
        values = [median(t[i] / t[j] for t in batch) for batch in processes]
        by_process[pair] = values
        out[pair] = median(values)
        out[pair + "_wins"] = sum(t[i] > t[j] for batch in processes for t in batch)
        out[pair + "_processes"] = sum(v > 1 for v in values)
        out[pair + "_min"] = min(values)
        out[pair + "_max"] = max(values)
    for candidate in "TUS":
        out[candidate + "_all"] = min(out[base + candidate + "_min"] for base in "APQ")
    return out, by_process


def result_rows(files, fixtures, samples):
    reader = csv.DictReader(io.StringIO(files["summary.csv"]))
    cells = []
    for ((idx, mode), runs), recorded in zip(samples.items(), reader, strict=True):
        item, breakdown = summarize(fixtures[idx], mode, runs)
        want = {
            key: format(v, ".8g") if isinstance(v, float) else str(v)
            for key, v in item.items()
        }
        check(
            list(item) == reader.fieldnames and recorded == want, "derived measurements"
        )
        cells.append(dict(item, by_process=breakdown))
    return cells


def groups(cells):
    tests = {
        "all": lambda r: True,
        "dense16": lambda r: (
            r["bins"] >= 16 and r["pattern"] in ("independent", "balanced", "offset")
        ),
        "deep": lambda r: r["pattern"] in ("deep", "large"),
        "sparse": lambda r: r["pattern"] in ("diagonal", "partial"),
        "rejected": lambda r: max(r["rx"], r["cy"]) > 3,
        "rare": lambda r: r["pattern"] == "rare",
        "collision": lambda r: r["pattern"] == "collision",
        "shape16": lambda r: min(r["nx"], r["ny"]) >= 16 and max(r["rx"], r["cy"]) <= 3,
    }
    result = {}
    for name, test in tests.items():
        modes = {}
        for mode in MODES:
            selected = [r for r in cells if r["mode"] == mode and test(r)]
            modes[mode] = dict(
                cases=len(selected),
                medians={k: median(r[k] for r in selected) for k in RATIOS},
                beat_controls={
                    a: sum(r[a + "_all"] > 1 for r in selected) for a in "TUS"
                },
                u_losses=sum(r["AU"] < 1 for r in selected),
                u_wins=sum(r["AU_wins"] for r in selected),
                u_min=min(r["U_all"] for r in selected),
            )
        result[name] = modes
    return result


def replay(data, *, source=None, against=None, logs=None, extract=None, cells=False):
    files = verify(data, source, against, logs)
    fixtures, deltas = tables(files)
    samples = trials(files, data["guards"], fixtures)
    rows = result_rows(files, fixtures, samples)
    report = dict(
        revision=REV,
        tables=len(fixtures),
        jobs=len(rows),
        paired_rounds=len(rows) * 4 * 6,
        durations=len(rows) * 4 * 6 * len(ARMS),
        max_absolute_diagnostic_delta=deltas,
        groups=groups(rows),
        sum_frame_bytes={name: row["frame"] for name, row in data["frames"].items()},
    )
    if cells:
        report["cells"] = rows
    if extract:
        extract.mkdir()
        for name, value in files.items():
            with (extract / name).open("xb") as stream:
                stream.write(value if isinstance(value, bytes) else value.encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cells", action="store_true", help="include jobs and process medians"
    )
    parser.add_argument(
        "--extract", type=Path, help="restore records and Rust in a new directory"
    )
    parser.add_argument(
        "--source", type=Path, help="compare files in the historical source tree"
    )
    parser.add_argument(
        "--against", type=Path, help="compare all original local artifacts"
    )
    parser.add_argument(
        "--logs", type=Path, help="compare all seven original guard logs"
    )
    print(
        json.dumps(
            replay(load(), **vars(parser.parse_args())), indent=2, allow_nan=False
        )
    )
