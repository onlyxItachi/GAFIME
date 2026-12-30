"""Offline audit of the two HS31A boards. No native launches or source checkout required."""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import datetime as dt
import gzip
import io
import json
from pathlib import Path
import re
from statistics import median
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as d
from design import check


def fnv(data):
    word = 0xCBF29CE484222325
    for byte in data:
        word = ((word ^ byte) * 0x100000001B3) & d.MAX
    return word


def explicit_schedule(rows, count, seed):
    def mix(state):
        state = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9 & d.MAX
        state = (state ^ (state >> 27)) * 0x94D049BB133111EB & d.MAX
        return state ^ (state >> 31)

    for index in range(count):
        raw = (seed ^ 0xA5A5A5A59E3779B9 ^ (0xD1B54A32D192ED03 * index)) & d.MAX
        block = list(range(rows))
        for end in reversed(range(1, rows)):
            raw = (raw + 0x9E3779B97F4A7C15) & d.MAX
            pos = mix(raw) % (end + 1)
            block[pos], block[end] = block[end], block[pos]
        yield block


def corroborate(gate):
    n = 0
    for name, entry in gate["schedule"]:
        p, rows, w, draws, graph, mode, op, seed, reps = entry["case"]
        if rows > 257:
            continue
        pr = gate["proof"][name]
        tracks = list(explicit_schedule(rows, draws, seed))
        raw = b"".join(struct.pack(f"<{rows}Q", *t) for t in tracks)
        check(pr["input"][2] == fnv(raw), "independent permutation IDs " + name)
        if mode == 1:
            y = [1.0 if i % 2 else -0.0 for i in range(rows)]
            x = [v for i in range(rows) for v in (y[i], 0.0, y[tracks[0][i]])]
            fmt = "d" if p == 3 else "f"
            for digest, data in zip(pr["input"][:2], (x, y), strict=True):
                check(
                    fnv(struct.pack(f"<{len(data)}{fmt}", *data)) == digest,
                    "planted inputs",
                )
            # With balanced labels, a perfect binary association (either
            # orientation) has complete agreement or complete disagreement.
            agreement = [
                [
                    sum(y[ids[i]] == x[3 * i + col] for i in range(rows))
                    for col in range(3)
                ]
                for ids in tracks
            ]
            winners = [
                [j for j, k in enumerate(counts) if k in (0, rows)]
                for counts in agreement
            ]
            check(winners == [[2], [], []], "explicit tie identities")
            check(
                pr["max"][0] == pr["obs"][0] and pr["max"][0] > max(pr["max"][1:]),
                "exact equality",
            )
        n += 1
    return n


def load_record(path):
    check(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= d.LIMIT,
        "bounded receipt",
    )
    raw = path.read_bytes()
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        content = f.read(256 * 1024 + 1)
    check(
        len(content) <= 256 * 1024
        and b"/home/" not in content
        and b"/tmp/" not in content,
        "receipt bounds",
    )
    doc = json.loads(content)
    check(d.encoded(doc) == content, "canonical JSON")
    return d.digest(raw), doc


def paired(blocks, component=0):
    a, b, ratios = [], [], []
    for first, elapsed, x, y in blocks:
        xa = median(item[component] for item in x)
        yb = median(item[component] for item in y)
        a.append(xa)
        b.append(yb)
        ratios.append(xa / yb)
    return median(a), median(b), median(ratios)


def results(records, component):
    for name in sorted(records["ab0"]["runs"]):
        ab = [
            paired(records[p]["runs"][name], component)
            for p in d.PHASES
            if p.startswith("ab")
        ]
        aa = [
            paired(records[p]["runs"][name], component)[2]
            for p in d.PHASES
            if p.startswith("aa")
        ]
        a, b, ratios = zip(*ab, strict=True)
        yield (
            name,
            (
                median(a) / 1000,
                median(b) / 1000,
                median(ratios),
                min(ratios),
                max(ratios),
                aa[0],
                aa[1],
            ),
        )


def summary(records, component):
    print(
        "wall" if not component else "caller thread CPU",
        "microseconds        A          B     A/B   min    max     AA0    AA1",
    )
    for name, values in results(records, component):
        print(
            f"{name:25} {values[0]:10.2f} {values[1]:10.2f} "
            + " ".join(f"{x:6.3f}" for x in values[2:])
        )


def check_negative(records):
    n = 0

    def mutate(phase, path):
        nonlocal n
        corrupted = deepcopy(records[phase])
        x = corrupted
        for k in path[:-1]:
            x = x[k]
        k = path[-1]
        old = x[k]
        x[k] = 0 if old else 1
        try:
            d.validate(
                corrupted,
                records[phase]["tag"],
                records[phase]["device"],
                phase,
                records["gate"] if phase != "gate" else None,
            )
        except (ValueError, TypeError):
            n += 1
        else:
            raise ValueError("unexpectedly accepted mutation " + str(path))

    for path in (
        ["proof", "tie-fp32", "p", 0],
        ["proof", "tie-fp64", "other_p", 0],
        ["proof", "tie-mixed", "max", 0],
        ["proof", "singleton-fp32", "rejections"],
        ["payloads", d.CAND, "size"],
        ["build", "scripts", "probe.cpp"],
        ["hardware", "arch"],
    ):
        mutate("gate", path)
    if "ab0" in records:
        key = "narrow-fp64"
        for path in (
            ["proof", key],
            ["gate_sha256"],
            ["runs", key, 0, 0],
            ["runs", key, 0, 1],
            ["runs", key, 0, 2, 0, 0],
            ["runs", key, 0, 3, 0, 1],
            ["arms", 1],
        ):
            mutate("ab0", path)
    print(n, "in-memory altered receipts rejected")


TAG = "hs31a"
RAW = d.ROOT / "raw" / TAG
SEAL = "ea0552330ca14e398bb332812800ecf2db0727dfaca0a5ecb64012d2497734a8"
STAMP = dt.datetime.fromisoformat
MID = "19bd8dedad6129bf2a3a7d5ceac51a8202b7508f"


def source_checks(identity):
    check(d.sha(RAW / "checksums.json") == SEAL == identity["collector_checksums"], "historical seal")
    check(d.sha(d.ROOT / "probe.cpp") == d.scripts()["probe.cpp"], "probe")
    check(d.sha(d.ROOT / "protocol.md") == identity["protocol"], "study plan")
    check(d.sha(d.ROOT / "paired-process.txt") == identity["request_order_excerpt"], "excerpt")
    # Demonstrate precisely which one acquisition-only function was adapted.
    offline = (d.ROOT / "design.py").read_bytes()
    lhs = offline.index(b"    # Offline copy.")
    rhs = offline.index(b"\n\n\ndef valid_sha", lhs)
    original = offline[:lhs] + b"    return {name: sha(ROOT / name) for name in SCRIPTS}" + offline[rhs:]
    check(d.digest(original) == d.scripts()["design.py"], "original design hash")
    ids = identity["sources"]
    for (device, commit), pins in d.PINS.items():
        check(ids[commit]["tree"] == pins[0], "tree " + device)
    for path in ("src/common", "src/cuda"):
        check(ids[d.BASE["cuda"]]["subtrees"][path] == ids[d.BASE["rocm"]]["subtrees"][path],
              "source equivalence " + path)
    check(ids[MID]["subtrees"] == ids[d.CAND]["subtrees"], "test-only revision")


def gates(device, seal, identity):
    folder = RAW / device
    check({p.name for p in folder.iterdir()} == {p + ".json.gz" for p in d.PHASES}, "phase roster")
    records, hashes = {}, {}
    size = 0
    for phase in d.PHASES:
        path = folder / (phase + ".json.gz")
        hashes[phase], record = load_record(path)
        check(hashes[phase] == seal[phase]["sha256"], "sealed receipt")
        check(record["build"]["headers"] == identity["headers"], "ABI client headers")
        d.validate(record, TAG, device, phase, records.get("gate"))
        records[phase] = record
        size += path.stat().st_size
    n = corroborate(records["gate"])
    print(device, records["gate"]["hardware"]["device"], len(records["gate"]["proof"]),
          "cases", n, "small schedule checks", len(records), "phases", size, "bytes", d.object_sha(hashes))
    summary(records, 0)
    summary(records, 1)
    check_negative(records)
    return records


def audit_windows(streams, seal):
    attempts = json.loads((d.ROOT / "windows.json").read_bytes())
    valid = {item["phase"]: item for item in attempts["retained"]}
    check(len(valid) == len(attempts["retained"]) == 14, "accepted trials")
    expected = ["cuda-gate", "rocm-gate"]
    for i, phase in enumerate(d.PHASES[1:]):
        devices = ("cuda", "rocm") if i % 2 == 0 else ("rocm", "cuda")
        expected.extend(f"{dev}-{phase}" for dev in devices)
    observed = []
    for dev, records in streams.items():
        for phase, record in records.items():
            key = f"{dev}-{phase}"
            window = valid[f"{TAG}-{key}"]
            stamp = seal[dev][phase]
            check(all(window[k] == stamp[k] for k in ("pswpout", "started", "finished")), "guard identity")
            check(window["cases"] == list(d.layout(dev, phase)) and window["exit"] == 0, "case trace")
            before, after = window["pswpout"]
            check(after >= before and (phase == "gate" or before == after), "swap-out exclusion")
            init = window["initial"]
            check(init["free_gib"] - init["projected_gib"] > init["soft_gib"] + .75
                  and init["ram_gib"] >= 7.5 and init["psi_avg10"] <= .2
                  and max(init["nvidia_percent"], init["amd_percent"]) <= 17
                  and init["registered_compute"] == stamp["foreground_compute"] == 0,
                  "start snapshot")
            start = STAMP(record["utc"])
            end = start + dt.timedelta(microseconds=record["elapsed_ns"] / 1000)
            check(STAMP(stamp["started"]) <= start < end < STAMP(stamp["finished"]) + dt.timedelta(seconds=1),
                  "outer window")
            observed.append((start, end, key))
    observed.sort()
    check([r[2] for r in observed] == expected, "inter-device order")
    check(all(b[0] >= a[1] for a, b in zip(observed, observed[1:])), "overlap")
    failed = attempts["rejected"]
    check([(x["phase"], x["attempt"]) for x in failed] ==
          [(f"{TAG}-rocm-{p}", j+1) for p, n in (("ab0", 2), ("ab3", 5)) for j in range(n)],
          "rejected roster")
    for trial in failed:
        successor = valid[trial["phase"]]
        check(trial["exit"] == 1 and trial["pswpout"][1] > trial["pswpout"][0]
              and trial["reason"] == "swapout during timing" and trial["finished"] < successor["started"]
              and all(trial[k] == successor[k] for k in ("cases", "plan_sha256")), "rejected trial")
    check([r["exit"] for r in attempts["diagnostics"]] == [1, 0, 0, 0, 0, 0], "diagnostic roster")
    print("Guard receipts", len(valid), "minimum free GiB",
          min(v["min_free_gib"] for group in seal.values() for v in group.values()))
    print("checksums.json", SEAL)


def breakdown(streams):
    # Independently reconstruct every pair from clocks, including A/A controls.
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["device","case","clock","pair","left_us","right_us","ratio",
                     "min_block_ratio","max_block_ratio","blocks_right_faster","reps_per_arm",
                     "max_left_us","max_right_us"])
    count = 0
    for device, records in streams.items():
        for component, label in enumerate(("wall", "caller")):
            for name, row in results(records, component):
                pairs = []
                for phase in d.PHASES[1:]:
                    blocks = records[phase]["runs"][name]
                    sides = [[[call[component] for call in block[idx]] for block in blocks] for idx in (2, 3)]
                    x, y = [[median(visit) for visit in side] for side in sides]
                    ratios = [a / b for a, b in zip(x, y, strict=True)]
                    pair = [median(x)/1000, median(y)/1000, median(ratios)]
                    # Keep draw times in nanoseconds until the final median.
                    # Median of two converted floats can round differently.
                    pairs.append((median(x), median(y), median(ratios)))
                    count += sum(len(v) for side in sides for v in side)
                    writer.writerow([device, name, label, phase, *pair, min(ratios), max(ratios),
                                     sum(q > 1 for q in ratios), len(sides[0][0]),
                                     *(max(max(v) for v in side)/1000 for side in sides)])
                trials = [pairs[i] for i in (0,2,3,5)]
                a, b, r = zip(*trials, strict=True)
                check(row == (median(a) / 1000, median(b) / 1000, median(r), min(r), max(r), pairs[1][2], pairs[4][2]),
                      "independent aggregation " + name)
    check(count == 2 * 5832, "timed clocks")
    return output.getvalue().encode("ascii")


def main():
    check(len(sys.argv) == 1, "use python3 -IB replay.py")
    manifest = (d.ROOT / "SHA256SUMS").read_text().splitlines()
    files = {line[66:]:line[:64] for line in manifest}
    check(len(files) == len(manifest) and all(d.valid_sha(h) for h in files.values()), "manifest")
    members = {p.relative_to(d.ROOT).as_posix() for p in d.ROOT.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p != d.ROOT / "SHA256SUMS"}
    check(set(files) == members, "manifest roster")
    for key, digest in files.items():
        path = d.ROOT / key
        check(not path.is_symlink() and d.sha(path) == digest, "file seal " + key)
    identity = json.loads((d.ROOT / "identity.json").read_bytes())
    source_checks(identity)
    seal = json.loads((RAW / "checksums.json").read_bytes())
    text = io.StringIO()
    with redirect_stdout(text):
        streams = {device:gates(device, seal[device], identity) for device in d.BASE}
        audit_windows(streams, seal)
    cuda, rocm = [streams[dev]["gate"] for dev in ("cuda", "rocm")]
    check(cuda["build"] == rocm["build"], "host build disagreement")
    check(all(cuda["proof"][k]["input"] == v["input"] for k, v in rocm["proof"].items()),
          "shared input fingerprints")
    check(text.getvalue().encode("ascii") == (d.ROOT / "summary.txt").read_bytes(), "original summary")
    check(breakdown(streams) == (d.ROOT / "pairs.csv").read_bytes(), "pair table")
    print(text.getvalue(), end="")
    print("PASS offline replay of 63 gate cases and 5,832 timed calls. Seven attempted phases excluded.")


if __name__ == "__main__":
    main()
