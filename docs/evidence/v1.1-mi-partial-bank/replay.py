"""Audit the two bank pilots and the installed quartet trial. No captured code is run."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha1, sha256
from itertools import product
import json
import lzma
import math
from pathlib import Path
import re
from statistics import median
import struct
import sys


ARCHIVE = "4019a0597313a3c2fd09ea7623cf286ee5392024e82a63c7b9415d130b01e4ea"
PROVENANCE = "73c85de4f8587e01c853d7d02724a0a7fd2816ef471a2dd786d18e7db08a911f"
GUARDS = "e10df18378d6ab9563bc1e3b852f8c2088dc77a7de211594400babb668ad8837"
SHARED = "ed281d3db2ee770a356e2967ceb1926b09e122659011ebb266fa139237672da4"
PILOTS = {
    "A": (
        "AJPXBE",
        87,
        "fb97482290aaf0761d6e0fa81f7cc8bbeb3e81ed122ff2a87567c3d2de9b220b",
    ),
    "B1": (
        "AJTSBG",
        113,
        "109a208b5cd3efd51695f6aeecb60f22568eb764f52009a55a7e679015ba161d",
    ),
}
MODES = ("joint32", "labels64", "joint64", "labels32")
CLOCKS = ("compile", "first", "warm", "update", "next", "eager")
PRIMARY = "rank96 cat96 plus1 cat64 tie16".split()
DENSE = ("rank96", "cat96", "cat64")
WINDOWS = {
    "first": PRIMARY,
    "controls": "mixed fp64 fixed rect plus33 holes16 thirdy".split(),
    "adverse": "diag96 partial96 layers64 trap64 gap64 rounded alias24".split(),
    "second": PRIMARY,
}
EXTRA = "small edge edge1 diag24 diag48 narrow plus33d layers96".split()
SEEDS = (7207, 27271, 58511, 19121)
ORDERS = ("ABba", "BAab", "abBA", "baAB")
IDS = list(range(6))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(raw):
    return sha256(raw.encode() if isinstance(raw, str) else raw).hexdigest()


def pin(obj):
    return digest(encode(obj))


def load(raw=None):
    if raw is None:
        raw = Path(__file__).with_name("records.json.xz").read_bytes()
    require(digest(raw) == ARCHIVE, "archive digest")
    return json.loads(lzma.decompress(raw))


def span(g, limit, previous=None):
    start, end = (datetime.fromisoformat(g[k]) for k in ("start", "finish"))
    require(
        g["rc"] == 0
        and start.tzinfo == end.tzinfo == timezone.utc
        and (previous is None or previous <= start)
        and start <= end
        and 0 < g["elapsed"] <= limit
        and abs((end - start).total_seconds() - g["elapsed"]) <= 1.001,
        "guard interval",
    )
    return end


def candidate(data):
    """Apply the archived one-file unified diff in memory, never touching a checkout."""
    p = data["provenance"]
    original = data["shared"]["pin_terms.rs"].splitlines(keepends=True)
    result, pos = [], 0
    for line in p["patch"].splitlines(keepends=True)[4:]:
        if line.startswith("@@ "):
            before, after = re.match(r"@@ -(\d+),\d+ \+(\d+),\d+ @@", line).groups()
            start = int(before) - 1
            result.extend(original[pos:start])
            require(pos <= start and len(result) + 1 == int(after), "patch position")
            pos = start
            continue
        if line[0] in " -":
            require(line[1:] == original[pos], "patch context")
            pos += 1
        if line[0] in " +":
            result.append(line[1:])
    body = "".join(result + original[pos:])
    require(digest(body) == p["source_sha"][3], "trial source")
    pilot = data["pilots"]["B1"]["files"]["bank.rs"]
    for name in ("classes", "sampled_dense", "single"):

        def implementation(text):
            begin = text.index("fn " + name + "<")
            return text[begin : text.index("\n}", begin) + 2]

        require(implementation(body) == implementation(pilot), "pilot implementation")
    return body


def provenance(data, siblings=False):
    p = data["provenance"]
    require(pin(p) == PROVENANCE and pin(data["shared"]) == SHARED, "source identity")
    guards = dict(
        installed=[w["guard"] for w in data["installed"]["windows"]],
        pilots={k: v["guards"] for k, v in data["pilots"].items()},
    )
    require(pin(guards) == GUARDS, "guard identity")
    a, b = (p["builds"][k] for k in "AB")
    for name, build in p["builds"].items():
        span(build["guard"], 200)
        identity = p["identities"][name]
        require(
            all(build[k] == identity[k] for k in ("source", "wheel", "extension"))
            and identity["libm"] == p["admission"]["libm"]
            and identity["cpu"] == [2]
            and identity["runner"] == p["files"]["time_draw_axes.py"]
            and identity["helper"] == p["files"]["time_core_statistics.py"],
            "installed identity",
        )
    require(
        a["compiler"] == b["compiler"]
        and a["package"] == b["package"]
        and a["extension"] != b["extension"]
        and digest(p["worker"]) == p["files"]["runner.py"],
        "wheel pair",
    )
    base = data["shared"]["pin_terms.rs"].encode()
    obj = sha1(f"blob {len(base)}\0".encode() + base, usedforsecurity=False)
    require(
        obj.hexdigest() == p["blobs"][1]
        and digest(base) == p["source_sha"][1]
        and p["patch"].splitlines()[1]
        == f"index {p['blobs'][1]}..{p['blobs'][3]} 100644",
        "trial patch",
    )
    candidate(data)
    if siblings:
        for name, expected in p["references"].items():
            filename = (
                "records.json.xz" if name.endswith("installed") else "raw.json.xz"
            )
            raw = (siblings / name / filename).read_bytes()
            require(digest(raw) == expected, "linked evidence")
            reference = json.loads(lzma.decompress(raw))
            if name.endswith("installed"):
                j3 = reference["provenance"]["builds"]["J3"]
                require(
                    all(
                        j3[k] == a[k]
                        for k in ("wheel", "source", "tree", "extension", "receipt")
                    ),
                    "previous wheel",
                )
            else:
                require(
                    reference["joints"] == data["joints"][:197792],
                    "previous joint tables",
                )
    return p


def pilot_files(data, name):
    item = data["pilots"][name]
    files = dict(**data["shared"], **item["files"])
    if name == "B1":
        files["legacy.rs"] = data["pilots"]["A"]["files"]["bank.rs"]
    require(digest(files["reviewed"]) == PILOTS[name][2], "review manifest")
    cells = data["joints"][: 197792 if name == "A" else 293920]
    files["joints.bin"] = struct.pack(f"<{len(cells)}I", *cells)
    for proc in range(1, 5):
        csv_name = f"process{proc}.csv"
        files[csv_name + ".sha256"] = digest(files[csv_name]) + "  " + csv_name + "\n"
    manifests = ["required", "checked", "admitted", "reviewed"]
    manifests += [f"process{k}.csv.sha256" for k in range(1, 5)]
    # Keep executable, assembly, full crate sources and derived CSV by digest only.
    omitted = {
        "probe",
        "probe.s",
        "run.sh",
        "review.py",
        "extract.py",
        "ready.plan",
        "summary.csv",
        "pin_combos.rs",
        "pin_types.rs",
        "pin_j2.rs",
        "pin_j3.rs",
    }
    seen = {"reviewed"}
    for key in manifests:
        for line in files[key].splitlines():
            expected, path = line.split("  ")
            if path not in omitted:
                require(digest(files[path]) == expected, "pilot receipt " + path)
                seen.add(path)
    require(set(files) == seen, "pilot inventory")
    bodies = [
        digest(files["required"])
        + "  required\n"
        + files["compiler"]
        + files["source"],
        files["check.log"] + files["gate"] + files["admitted"],
        *(files[f"process{i}.csv.sha256"] for i in range(1, 5)),
        files["summary.txt"] + files["reviewed"],
    ]
    previous = None
    for g, body in zip(item["guards"], bodies, strict=True):
        previous = span(g, g["limit"], previous)
        require(digest(body) == g["output"], "pilot guard output")
    return files


def corrected(fmt, word, n, rows, cols):
    def rounded(v):
        return struct.unpack(fmt, struct.pack(fmt, v))[0]

    (raw,) = struct.unpack(fmt, bytes.fromhex(word))
    require(math.isfinite(raw), "nonfinite raw sum")
    bias = rounded(((rows - 1) * (cols - 1)) / (2 * n))
    return struct.pack(fmt, max(0.0, rounded(raw - bias))).hex()


def pilot_grid(data, name, files):
    rows = []
    offset = 0
    for i, record in enumerate(csv.DictReader(files["grid.csv"].splitlines())):
        r = {k: v if k == "pattern" else int(v) for k, v in record.items()}
        nx, ny = r["nx"], r["ny"]
        a = data["joints"][offset : offset + nx * ny]
        offset += len(a)
        require(
            r["id"] == i
            and 2 <= min(nx, ny) <= max(nx, ny) <= r["bins"] <= 96
            and sum(a) == r["n"] < 2**24,
            "pilot grid",
        )
        x = [sum(a[j : j + ny]) for j in range(0, len(a), ny)]
        y = [sum(a[j::ny]) for j in range(ny)]
        rx, cy = len(set(x)), len(set(y))
        admitted = min(nx, ny) >= 16 and max(rx, cy) <= 2
        keys = [(x[j // ny], y[j % ny], k) for j, k in enumerate(a) if k]

        def hits(fold):
            if not admitted:
                return 0
            slots, total = {}, 0
            for u, v, k in keys:
                index = (k - 1) ^ ((k - 1) >> 6 if fold else 0)
                slot = u, v, index % 64
                total += slots.get(slot) == k
                slots[slot] = k
            return total

        expected = dict(
            rx=rx,
            cy=cy,
            occupied=len(keys),
            keys=len(set(keys)),
            admitted=int(admitted),
            jhit=hits(False),
        )
        if name == "A":
            prefix = admitted and sum(1 <= v <= 32 for v in a[:32]) >= 24
            small = [t for t in keys if t[2] <= 32]
            expected.update(
                prefix=int(prefix),
                xhit=hits(True),
                ehit=len(small) - len(set(small)) if prefix else expected["jhit"],
            )
        else:
            uniform = admitted and rx == cy == 1
            starts = [j * (len(a) - 8) // 3 for j in range(4)]
            passed = uniform and all(
                sum(k > 0 for k in a[s : s + 8]) >= 7 for s in starts
            )
            expected.update(
                holdout=int(i >= 87), uniform=int(uniform), dense=int(passed)
            )
        require(
            min(x + y) > 0 and expected.items() <= r.items(), "pilot occupancy and hits"
        )
        for fmt, width in (("<f", 32), ("<d", 64)):

            def word(key):
                return r[key + str(width)].to_bytes(width // 8, "little").hex()

            require(
                corrected(fmt, word("raw"), r["n"], nx, ny) == word("bits"),
                "pilot correction",
            )
        r["joint"] = digest(struct.pack(f"<{len(a)}I", *a))
        rows.append(r)
    require(
        offset * 4 == len(files["joints.bin"]) and len(rows) == PILOTS[name][1],
        "pilot table count",
    )
    return rows


def pilot_times(arms, files, rows, guards):
    batches = defaultdict(lambda: defaultdict(list))
    fields = "process ordinal id mode stamp bits round calls order".split() + list(
        arms + arms.lower()
    )
    for proc in range(1, 5):
        ids = list(range(len(rows)))
        if proc >= 3:
            ids = ids[len(ids) // 2 :] + ids[: len(ids) // 2]
        if proc % 2 == 0:
            ids.reverse()
        base = [0, 1, 5, 2, 4, 3][:: 1 if proc % 2 else -1]
        records = csv.DictReader(files[f"process{proc}.csv"].splitlines())
        require(records.fieldnames == fields, "pilot header")
        total = 0
        schedule = product(ids, range(4), range(6))
        for j, (row, (i, block, rnd)) in enumerate(zip(records, schedule, strict=True)):
            m = (block + i + proc) % 4
            r = rows[i]
            cells = r["nx"] * r["ny"]
            calls = 131072 // (r["n"] + 8 * cells) if m % 2 else 24576 // cells
            count = max(1, min(1024, calls))
            order = "".join(arms[(k + i + m + proc + rnd) % 6] for k in base)
            require(
                [int(row[k]) for k in fields[:8]]
                == [
                    proc,
                    j // 6,
                    i,
                    m,
                    r["stamp"],
                    r["bits" + MODES[m][-2:]],
                    rnd,
                    count,
                ]
                and row["order"] == order,
                "pilot schedule",
            )
            elapsed = {k: int(row[k]) for k in fields[9:]}
            require(min(elapsed.values()) > 0, "pilot clock")
            total += sum(elapsed.values())
            batches[i, MODES[m]][proc].append(elapsed)
        require(total <= (guards[proc + 1]["elapsed"] + 0.001) * 1e9, "pilot duration")
    return batches


def pilot_ratios(groups, pair):
    def times(a, b):
        return [[r[a] / r[b] for r in samples] for samples in groups.values()]

    rounds = times(*pair)
    process = [median(row) for row in rounds]
    return dict(
        ratio=median(process),
        wins=sum(v > 1 for row in rounds for v in row),
        process=process,
        entry=median(map(median, times(*pair.lower()))),
    )


def pilots(data):
    require(len(data["joints"]) == 293920, "joint payload")
    studies = {}
    for name, (arms, _, _) in PILOTS.items():
        files = pilot_files(data, name)
        rows = pilot_grid(data, name, files)
        times = pilot_times(arms, files, rows, data["pilots"][name]["guards"])
        pairs = ["J" + arm for arm in arms if arm not in "AJ"]
        summary = {
            mode: [
                {p: pilot_ratios(times[r["id"], mode], p) for p in pairs} for r in rows
            ]
            for mode in MODES
        }
        studies[name] = dict(grid=rows, ratios=summary)
    old, new = (s["grid"] for s in studies.values())
    signatures = {}
    duplicates = {}
    for i, rec in enumerate(new):
        if i < len(old):
            require(
                all(old[i][k] == rec[k] for k in old[i].keys() & rec.keys()),
                "pilot continuity",
            )
        key = rec["nx"], rec["ny"], rec["joint"]
        if key in signatures:
            duplicates[i] = signatures[key]
        signatures[key] = i
    require(
        duplicates == {104: 38, 105: 56, 106: 74}
        and len({r["stamp"] for r in new}) == 113,
        "pilot replication",
    )
    return studies


def score_words(out, fmt, draws):
    require(
        out["order"] == IDS
        and out["ids"] == [f"interaction:{i}" for i in IDS]
        and len(out["words"]) == 6
        and sorted(out["porder"]) == (IDS if draws else [])
        and out["warnings"] == digest("[]")
        and re.fullmatch("[a-f0-9]{64}", out["report"]),
        "candidate family",
    )
    raw = [bytes.fromhex(w) for w in out["words"]]
    require(digest(b"".join(raw)) == out["table"], "score bytes")
    values = [struct.unpack(fmt, v)[0] for v in raw]
    require(all(math.isfinite(v) and v >= 0 for v in values), "invalid MI")
    if not draws:
        require(not out["p"] and out["decision"] is True, "unexpected permutation")
    return values


def table_checks(tables, spec, fmt, out, changed, null):
    require(len(tables) == (0 if spec["fixed"] else 6), "table count")
    single = 0
    for j, t in enumerate(tables):
        kind = spec["kind"]
        n = spec["n"] - (j + 1 if kind == "holes" else 0)
        bins = max(b for b in (4, 8, 12, 16, 24, 32, 48, 64, 96) if 8 * b * b <= n)
        x, y, samples, occupied = (t[k] for k in ("nx", "ny", "samples", "occupied"))
        require(
            (t["n"], t["bins"]) == (n, bins)
            and 2 <= min(x, y) <= max(x, y) <= bins
            and max(x, y) <= occupied <= min(n, x * y)
            and re.fullmatch("[a-f0-9]{64}", t["joint"]),
            "joint bounds",
        )
        for axis, size in ((t["mx"], x), (t["my"], y)):
            require(
                axis == sorted(set(axis))
                and 1 <= len(axis) <= size
                and axis[0] > 0
                and axis[0] * size <= n <= axis[-1] * size,
                "marginal classes",
            )
            if kind in ("ranks", "holes", "categories"):
                expected = sorted({n // bins, (n + bins - 1) // bins})
                require(size == bins and axis == expected, "adaptive population")
        admitted = min(x, y) >= 16 and max(len(t["mx"]), len(t["my"])) <= 2
        uniform = admitted and len(t["mx"]) == len(t["my"]) == 1
        require(
            len(samples) == (4 if uniform else 0)
            and all(0 <= v <= 8 for v in samples)
            and sum(samples) <= occupied
            and (not samples or 32 - sum(samples) <= x * y - occupied),
            "sample occupancy",
        )
        use = fmt == "<f" and uniform and min(samples) >= 7
        require(t["eligible"] is use and t["j3"] is admitted, "shortcut model")
        single += use
        require(
            t["final"] == out["words"][j] == corrected(fmt, t["raw"], n, x, y),
            "correction",
        )
        if changed or null:
            continue
        if kind == "trap":
            require(use and occupied == 960 and samples == [8] * 4, "trap coverage")
        if kind == "gap":
            require(not use and occupied == 3136 and samples == [0] * 4, "gap coverage")
        if kind in ("partial", "diagonal", "layers"):
            limit = {
                "diagonal": bins,
                "partial": bins + n // 64,
                "layers": bins * bins // 8,
            }
            require(uniform and not use and occupied <= limit[kind], "sparse rejection")
        if kind in ("thirdy", "rounded", "narrow"):
            require(not admitted, "fallback")
        if kind == "rect":
            require((x, y) == (48, 96) and uniform, "rectangle")
    return single


def audit_case(key, ref, spec, seed):
    result = ref["result"]
    fmt = "<f" if spec["profile"] == "fp32" else "<d"
    draws = spec["draws"]
    require(
        result["seed"] == seed
        and len(set(result["inputs"])) == len(result["inputs"]) == 3
        and result["counters"] == ([42, 6, 6] if draws else [0, 0, 0])
        and result["initial"]["table"] != result["changed"]["table"],
        "installed inputs",
    )
    counts = []
    for label, audit in zip(("initial", "changed"), ref["audit"], strict=True):
        target = result[label]
        observed = score_words(target, fmt, draws)
        changed = label == "changed"
        active = table_checks(audit["tables"], spec, fmt, target, changed, False)
        require(len(audit["draws"]) == draws, "draw count")
        maxima, eligible = [], 0
        for d in audit["draws"]:
            maximum = max(score_words(d["out"], fmt, False))
            require(struct.pack(fmt, maximum).hex() == d["maximum"], "family maximum")
            maxima.append(maximum)
            eligible += table_checks(d["tables"], spec, fmt, d["out"], changed, True)
        strict = [sum(m > v for m in maxima) for v in observed]
        tied = [sum(m == v for m in maxima) for v in observed]
        incl = [x + y for x, y in zip(strict, tied)]
        if draws:
            words = [struct.pack(fmt, (n + 1) / (draws + 1)).hex() for n in incl]
            require(
                target["p"] == words and target["decision"] is (min(incl) == 0),
                "inclusive maxT",
            )
        if key == "tie16":
            if not changed:
                d = audit["draws"][0]
                require(
                    d["target"] == result["inputs"][2]
                    and tied[0] == 1
                    and strict[0] == 0
                    and d["tables"][1]
                    == audit["tables"][0]
                    == ref["audit"][1]["tables"][1]
                    and d["maximum"] == target["words"][0]
                    and not target["decision"],
                    "hidden tie",
                )
            else:
                require(incl[1] == 0 and target["decision"], "replacement decision")
        counts.append(
            dict(
                observed=active,
                null=eligible,
                strict=strict,
                tied=tied,
                inclusive=incl,
                observed_j3=sum(t["j3"] for t in audit["tables"]),
                null_j3=sum(t["j3"] for d in audit["draws"] for t in d["tables"]),
            )
        )
    return counts


def preflight(p, refs):
    cases = PRIMARY + WINDOWS["controls"] + WINDOWS["adverse"] + EXTRA
    order = [[k, s] for k in cases for s in (SEEDS if k in PRIMARY else SEEDS[:2])]
    require(order == p["order"] and len(refs) == len(order) == 64, "preflight schedule")
    checks = {
        f"{k}-{s}": audit_case(k, refs[f"{k}-{s}"], p["cases"][k], s) for k, s in order
    }
    for s in SEEDS:

        def tables(name):
            return [
                t
                for a in refs[f"{name}-{s}"]["audit"]
                for d in [a] + a["draws"]
                for t in d["tables"]
            ]

        rank = tables("rank96")
        require(rank == tables("cat96"), "matched rank and category tables")
        if s in SEEDS[:2]:
            for name in ("mixed", "fp64"):
                require(
                    [t["joint"] for t in rank] == [t["joint"] for t in tables(name)],
                    "matched precision control",
                )
    admitted = dict(**p["admission"], checks=checks)
    return checks, digest(encode(admitted) + "\n")


def schedule(phase):
    if phase == "gate":
        for arm in "AB":
            for k in PRIMARY + WINDOWS["controls"] + WINDOWS["adverse"] + EXTRA:
                for seed in SEEDS if k in PRIMARY else SEEDS[:2]:
                    yield k, None, arm, seed
        return
    keys = WINDOWS[phase]
    window = int(phase == "second")
    for j in range(4):
        shift = (window + j * (len(keys) // 2)) % len(keys)
        for k in keys[shift:] + keys[:shift]:
            which = 3 - j if (keys.index(k) + window) % 2 else j
            for arm in ORDERS[which]:
                yield k, 4 * window + j + 1, arm, SEEDS[2 * window + j // 2]


def verify_process(row, spec, last):
    require(
        last <= row["start"] < row["finish"] and 0 < row["peak_kib"] < 2**20,
        "process span",
    )
    if row["rnd"] is None:
        require(row["clocks"] == {}, "preflight clock")
        return
    require(set(row["clocks"]) == set(CLOCKS), "clock inventory")
    elapsed = 0
    for name, samples in row["clocks"].items():
        require(
            len(samples) == (spec["repeats"] if name == "warm" else 1), "sample count"
        )
        for wall, cpu, iv, vol in samples:
            require(
                min(wall, cpu) > 0
                and min(iv, vol) >= 0
                and all(type(v) is int for v in (wall, cpu, iv, vol)),
                "sample value",
            )
            elapsed += wall
    require(elapsed <= row["finish"] - row["start"], "clock duration")


def installed(p, data):
    refs = data["refs"]
    checks, gate = preflight(p, refs)
    groups = defaultdict(dict)
    previous = None
    ordinal = 2
    for phase, window in zip(("gate", *WINDOWS), data["windows"], strict=True):
        g, events = window["guard"], window["events"]
        previous = span(g, 85, previous)
        jobs = list(schedule(phase))
        require(g["phase"] == phase and len(jobs) == len(events), "installed window")
        receipts, last = [], 0
        for event, (case, rnd, token, seed) in zip(events, jobs, strict=True):
            row = event.copy()
            original, public = row.pop("original"), row.pop("public")
            if rnd is not None:
                ordinal += 1
            expected = ordinal if rnd is not None else "AB".index(token) + 1
            require(
                (row["case"], row["rnd"], row["token"], row["ordinal"])
                == (case, rnd, token, expected),
                "worker order",
            )
            verify_process(row, p["cases"][case], last)
            last = row["finish"]
            ref = refs[f"{case}-{seed}"]
            row.update(
                identity=p["identities"][token.upper()],
                seal=p["manifest"],
                gate=gate if rnd else None,
                result=ref["result"],
            )
            if rnd is None:
                row["audit"] = ref["audit"]
            else:
                receipts.append(original + f" {case}-{rnd}-{token}.json")
                groups[case, rnd][token] = row["clocks"]
            require(digest(encode(row) + "\n") == public, "worker result binding")
        if phase == "gate":
            receipts = [p["admission"]["workers"][a] + f" {a}.jsonl" for a in "AB"]
            receipts.append(gate + " admitted.json")
            marker = gate
        else:
            marker = pin(receipts)
        lines = receipts + [f"verified {phase} {marker} {p['manifest']}"]
        require(
            g["marker"] == marker and digest("\n".join(lines) + "\n") == g["receipts"],
            "worker guard receipts",
        )
        require(
            pin(events) == g["rows"]
            and last <= (g["elapsed"] + 1.001) * 1e9
            and last - events[0]["start"] <= (g["elapsed"] + 0.001) * 1e9,
            "worker projection",
        )
    require(ordinal == 386 and len(groups) == 96, "installed coverage")
    panels = defaultdict(list)
    for (case, rnd), block in groups.items():
        require(rnd == len(panels[case]) + 1 and "".join(block) in ORDERS, "quartet")
        panels[case].append(block)
    return panels, checks


def contrast(blocks, field, clock):
    def sample(clocks):
        if field == "compile_first":
            return clocks["compile"][0][clock] + clocks["first"][0][clock]
        return median(v[clock] for v in clocks[field])

    times = {k: [sample(b[k]) for b in blocks] for k in "ABab"}

    def means(arm):
        return [(a + b) / 2 for a, b in zip(times[arm], times[arm.lower()])]

    def delta(x, y):
        return [100 * (1 - b / a) for a, b in zip(x, y)]

    j, g = means("A"), means("B")
    changes = delta(j, g)
    pairs = {k: delta(times[k[0]], times[k[1]]) for k in ("AB", "ab", "Aa", "Bb")}
    starts = {
        k: median(v for v, b in zip(changes, blocks) if next(iter(b)).upper() == k)
        for k in "AB"
    }
    seeds = {
        str(SEEDS[i // 2]): median(changes[i : i + 2])
        for i in range(0, len(changes), 2)
    }
    return dict(
        j3_ms=median(j) / 1e6,
        g_ms=median(g) / 1e6,
        saved=median(changes),
        raw_ns=times,
        wins=sum(x > 0 for x in changes),
        losses_over_two=sum(x < -2 for x in changes),
        by_start=starts,
        by_seed=seeds,
        quartets=changes,
        pairs=pairs,
        primary=median(pairs["AB"]),
        reverse=median(pairs["ab"]),
        twin_abs={k: median(map(abs, pairs[k])) for k in ("Aa", "Bb")},
    )


def decision(clocks):
    result = {}
    for key in DENSE:
        warm = clocks[key]["wall"]["warm"]

        def windows(kind):
            values = clocks[key][kind]["warm"]["quartets"]
            return [median(values[:4]), median(values[4:])]

        wall, cpu = windows("wall"), windows("cpu")
        ok = (
            min(wall) > 2
            and min(cpu) > 0
            and min(warm["by_start"].values()) > 0
            and warm["wins"] >= 6
        )
        result[key] = dict(wall=wall, cpu=cpu, passed=ok)
    result["dense_criterion"] = sum(row["passed"] for row in result.values()) >= 2
    result["median_losses"] = [
        k for k, c in clocks.items() if c["wall"]["warm"]["saved"] < 0
    ]
    result["adverse_both_starts"] = [
        k for k, c in clocks.items() if max(c["wall"]["warm"]["by_start"].values()) < -2
    ]
    return result


def verify(data, siblings=False):
    p = provenance(data, siblings)
    studies = pilots(data)
    panels, checks = installed(p, data["installed"])
    clocks = {
        k: {
            clock: {
                field: contrast(blocks, field, i)
                for field in (*CLOCKS, "compile_first")
            }
            for i, clock in enumerate(("wall", "cpu"))
        }
        for k, blocks in panels.items()
    }
    criteria = decision(clocks)
    require(
        pin(clocks) == p["original_clocks"]
        and pin(criteria) == p["original_diagnostics"],
        "reported clocks or decision",
    )
    return dict(pilots=studies, checks=checks, clocks=clocks, diagnostics=criteria)


def artifacts(data):
    p = data["provenance"]
    files = {
        "fp32.patch": p["patch"],
        "trial.rs": candidate(data),
        "runner.py": p["worker"],
        "installed.md": p["protocol"],
        "provenance.json": encode(p) + "\n",
    }
    for label in PILOTS:
        for name, body in pilot_files(data, label).items():
            if isinstance(body, str):
                files[label + "/" + name] = body
    return files


def display(report):
    print("Pilot ratios, J3 / candidate")
    for label, study in report["pilots"].items():
        pair = "JB" if label == "A" else "JG"
        for mode, records in study["ratios"].items():
            dense = [
                item[pair]
                for row, item in zip(study["grid"], records)
                if row["admitted"]
                and row["pattern"]
                in (
                    ("balanced", "independent")
                    if label == "A"
                    else ("wide", "tall", "fresh")
                )
            ]
            print(
                f"{label:<2} {mode:8} {pair} dense {median(d['ratio'] for d in dense):.5f} "
                f"wins {sum(d['wins'] for d in dense)}/{len(dense) * 24}"
            )
            if label == "B1" and mode.startswith("labels"):
                print(
                    "   >2% slower in every process",
                    [
                        i
                        for i, r in enumerate(records)
                        if max(r[pair]["process"]) < 1 / 1.02
                    ],
                )
    print("Installed time saved (%), positive favors guarded FP32")
    print(
        "case         J3 ms    G ms   warm% wins    cpu%  first%   next%  eager%  J3...%   G...%"
    )
    for key, item in report["clocks"].items():
        wall = item["wall"]
        w = wall["warm"]
        print(
            f"{key:<10} {w['j3_ms']:7.3f} {w['g_ms']:7.3f} {w['saved']:7.2f} "
            f"{w['wins']:2}/{len(w['quartets'])} {item['cpu']['warm']['saved']:7.2f} "
            + " ".join(f"{wall[k]['saved']:7.2f}" for k in ("first", "next", "eager"))
            + f" {w['by_start']['A']:7.2f} {w['by_start']['B']:7.2f}"
        )
    for key in DENSE:
        row = report["diagnostics"][key]
        print(
            f"{key} windows {row['wall'][0]:.3f}% {row['wall'][1]:.3f}% passed={row['passed']}"
        )
    print("Dense criterion met =", report["diagnostics"]["dense_criterion"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--siblings",
        type=Path,
        metavar="EVIDENCE_DIR",
        help="also match the earlier table and installed captures",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--json",
        action="store_true",
        help="pilot contrasts, quartet timing summaries and maxT counts",
    )
    group.add_argument(
        "--emit", metavar="NAME", help="print one source, receipt or CSV as bytes"
    )
    group.add_argument(
        "--list", action="store_true", help="list available --emit inputs"
    )
    args = parser.parse_args()
    data = load()
    report = verify(data, args.siblings)
    if args.json:
        print(encode(report))
    elif args.list or args.emit:
        files = artifacts(data)
        if args.list:
            print("\n".join(sorted(files)))
        elif args.emit in files:
            sys.stdout.buffer.write(files[args.emit].encode())
        else:
            parser.error("unknown name, see --list")
    else:
        display(report)


if __name__ == "__main__":
    main()
