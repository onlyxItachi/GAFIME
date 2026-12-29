"""Replay the Linux planner observations offline. Never execute archived code."""

import argparse
import array
from datetime import datetime
from hashlib import sha256
from itertools import combinations, islice
import json
import lzma
from math import comb
from pathlib import Path
from statistics import median
import subprocess
import sys


ARCHIVE = "d3c153026ad714ecca0a4fb097cee242fbb8d155d5a4f1a65f55b1cba2da2ff2"
PINS = {
    "ABC": "f7db63c554ec9813b9bf1fed712137ed9614e51b7f4e3d1bd8c1c9d8069f667d",
    "BC": "723f6c5546e1d0c5f0005bf20137881b9c75f8e854c68e5fb2aa0bb4b679162e",
    "CD": "a11cb206c4867df3e262043c1c8167634ef671e6b119b483488d36300cdce673",
    "ABD": "2edc38078aec82e5f7aee5d884e7af78a74969e9eff36ab9c9f2e408ec18b923",
    "BD": "9dc9e0ef23d5160f9e519b787dc9706a580a6c335060c819a1879bb1185fc1f7",
}
BUILDS = {
    "ABC": "07527d4a56bc3a9a0a46eeb25313ea5f0c4815c84d304e9147e6f5e9e8563d3d",
    "BC": "60360462e9bc6d69109445828db79a93c822040464c97914038a232ffcabf3d1",
    "CD": "13b2a4191e8e75286f32dc719b0cac547a17a4ad408b6afa903ee9c0b5aa91a0",
    "ABD": "adbe99b7cf68a82ffe0aefa99554908b5450cba284aaa3fffd1f7a154738a023",
    "BD": "bb9e06e15e2dc9422ef81eade406e4ef440b90b6b2d28197fa0a6474e525f182",
}
HEADS = {
    "A": "d4de0bc96e0bcbe8283440bb1bd2bcc7d1fe1823",
    "B": "03f03ca5308f859e008fb1413ff15960eefedcb5",
    "C": "013d54fa361f4367ae8ab38e278f890a158c8e28",
    "D": "bfbb8db20c59cb4dbe63bc3d024b59c3e0f8a1cf",
}
ORDERS = {
    "arity": "ABC BCA CAB CBA BAC ACB".split(),
    "pivot": "AB BA BA AB AB BA".split(),
}


def suite(study):
    return "arity" if len(study) == 3 else "pivot"


LIMIT64, LIMIT128 = (1 << 64) - 1, (1 << 128) - 1


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def load():
    packed = Path(__file__).with_name("raw.json.xz").read_bytes()
    check(digest(packed) == ARCHIVE, "archive digest")
    bundle = json.loads(lzma.decompress(packed))
    for name, pin in PINS.items():
        raw = bundle["records"][name]
        check(digest(raw.encode()) == pin, "receipt digest")
        bundle["records"][name] = json.loads(raw)
    return bundle


def counts(legacy):
    pairs = [(n, k) for n in range(149) for k in range(n + 2)]
    for n in (1024, 1_000_000, LIMIT64):
        pairs.extend(
            (n, k) for k in (1, 2, 3, 4, 12, 45, 65, 128, 257, n - 2, n - 1, n)
        )
    pairs.extend([(2048, 1024), (65536, 65535), (0, LIMIT64), (LIMIT64 - 1, LIMIT64)])
    inputs, outputs = sha256(), sha256()
    errors = []
    for n, k in pairs:
        inputs.update(f"{n} {k}\n".encode())
        r = min(k, n - k)
        correct = min(comb(n, r), LIMIT128) if r >= 0 else 0
        observed = correct
        if legacy and r >= 0:
            observed = 1
            for i in range(1, r + 1):
                observed = min(LIMIT128, observed * (n - r + i)) // i
        if observed != correct:
            errors.append([n, k, observed, correct])
        check(min(observed, LIMIT64) == min(correct, LIMIT64), "planner count changed")
        outputs.update(f"{observed} {min(correct, LIMIT64)}\n".encode())
    return dict(
        n=len(pairs),
        u128_mismatch=len(errors),
        u64_mismatch=0,
        examples=errors[:3],
        inputs=inputs.hexdigest(),
        outputs=outputs.hexdigest(),
    )


def pool(spec):
    match spec:
        case ["ids", ids]:
            return ids
        case ["step", first, step, n]:
            return [first + i * step for i in range(n)]
        case ["mod", first, step, n]:
            return [(first + i * step) % n for i in range(n)]
        case ["pivot", first, second, start, n, last]:
            return [first, second, *range(start, start + n - 3), last]
        case ["span", n, swap, extra]:
            ids = [i * ((1 << 32) - 2) // (n - 1) for i in range(n)]
            if swap:
                ids[-2:] = ids[-2:][::-1]
            return ids + extra
    raise ValueError("unknown order")


def descriptor_bytes(width, k, cap, keep, top, u, h):
    if not k:
        return b"ERR continuous plan requires non-zero max arity\n"
    for order in (u, h):
        if any(i >= width for i in order):
            return b"ERR continuous feature order references an unknown feature\n"
        if len(set(order)) != len(order):
            return b"ERR continuous feature order contains a duplicate feature\n"
    values = array.array("I")
    check(values.itemsize == 4, "u32 descriptor words required")
    rows = words = highest = 0
    # Enumerate actual tuples. Never walk empty arities up to the matrix width.
    for arity in range(1, min(k, width, max(1, len(h))) + 1):
        if arity == 1 and not keep:
            continue
        ids = u if arity == 1 else h
        for combo in islice(combinations(ids, arity), cap):
            highest = arity
            rows += 1
            words += arity
            values.append(arity)
            values.extend(combo)
    if rows == 0:
        return b"ERR continuous plan generated no chunks\n"
    if sys.byteorder == "big":
        values.byteswap()
    generated = int(top > 0 and words > 1_048_576)
    return f"{rows} {words} {highest} {generated}\n".encode() + values.tobytes()


def verify_case(study, spec, pools, record):
    iters, width, k, cap, keep, top, left, right, route = spec
    u, h = pools[left], pools[right]
    prefix = [] if suite(study) == "arity" else [route]
    request = prefix + [width, k, cap, keep, top, len(u), len(h), *u, *h]
    check(
        digest((" ".join(map(str, request)) + "\n").encode()) == record["input_sha256"],
        "order input",
    )
    check(record["iters"] == iters, "block length")
    if route == 1:
        check(keep and u == h == list(range(width)), "default order")
    elif route == 2:
        check(u == h, "shared order")
    else:
        check(route == 0, "order route")
    result = descriptor_bytes(width, k, cap, keep, top, u, h)
    header = result.split(b"\n", 1)[0].decode()
    check(
        record["header"] == header and digest(result) == record["expected_sha256"],
        "descriptor stream",
    )
    return header.startswith("ERR ")


def verify_sources(study, record, tools, reference, repo=None):
    source = record["sources"]
    for key in ("driver.py", "plan.rs"):
        captured = tools[("pivot/" if suite(study) == "pivot" else "") + key]
        check(digest(captured.encode()) == record["tools"][key], "probe digest")
    for letter, label in zip(source, study, strict=True):
        arm = source[letter]
        check(arm["commit"] == HEADS[label], "commit identity")
        check(arm["count_checks"] == reference[label == "A"], "binomial oracle")
    check(
        digest(json.dumps(source, sort_keys=True, separators=(",", ":")).encode())
        == BUILDS[study],
        "build identity",
    )
    if repo is not None:
        for arm in source.values():
            sha = arm["commit"]
            git = ["git", "--no-replace-objects", "-C", str(repo)]
            tree = subprocess.check_output(
                [*git, "rev-parse", "--verify", sha + "^{tree}"]
            )
            check(tree.decode().strip() == arm["tree"], "historical tree")
            listing = subprocess.check_output(
                [
                    *git,
                    "ls-tree",
                    "-rz",
                    sha,
                    "--",
                    "crates/gafime-types/src",
                    "crates/gafime-orchestrator/src",
                ]
            )
            check(digest(listing) == arm["listing_sha256"], "historical sources")


def workers(study, record, guard):
    check(
        record["orders"] == ORDERS[suite(study)] and record["affinity"] == [2],
        "schedule",
    )
    start, end = [
        int(datetime.fromisoformat(guard[k]).timestamp()) for k in ("start", "end")
    ]
    check(
        guard["rc"] == 0
        and guard["reason"] is None
        and guard["mindisk"] > guard["soft"]
        and guard["minram"] >= 2
        and abs(end - start - guard["elapsed"]) < 1,
        "guard status",
    )
    timed = [name for name, case in record["cases"].items() if case["iters"]]
    labels = study
    times = {name: {a: [] for a in labels} for name in timed}
    check(len(record["workers"]) == len(timed) * len(labels) * 6, "worker count")
    entries = iter(record["workers"])
    stop = start * 10**9
    for i, order in enumerate(ORDERS[suite(study)]):
        for name in timed[::-1] if i % 2 else timed:
            for key in order:
                worker = next(entries)
                check(
                    (worker["index"], worker["case"], worker["arm"]) == (i, name, key),
                    "worker order",
                )
                blocks = worker["block_ns"]
                check(
                    len(blocks) == 9 and all(type(t) is int and t > 0 for t in blocks),
                    "timing blocks",
                )
                check(
                    stop <= worker["start_ns"]
                    and worker["start_ns"] + sum(blocks)
                    <= worker["stop_ns"]
                    < (end + 1) * 10**9,
                    "clock bounds",
                )
                stop = worker["stop_ns"]
                check(
                    worker["hwm_kib"] >= worker["setup_hwm_kib"] > 0
                    and all(
                        type(worker[k]) is int and worker[k] >= 0
                        for k in (
                            "user_cpu_us",
                            "sys_cpu_us",
                            "involuntary",
                            "voluntary",
                        )
                    ),
                    "process bounds",
                )
                label = labels["ABC".index(key)]
                times[name][label].append(
                    median(blocks) / record["cases"][name]["iters"]
                )
    return times


def comparisons(series):
    for a, b in combinations(series, 2):
        paired = [x / y for x, y in zip(series[a], series[b], strict=True)]
        yield a + b, median(paired), sum(x > 1 for x in paired)


def replay(bundle, repo=None):
    reference = {legacy: counts(legacy) for legacy in (False, True)}
    pools = [pool(spec) for spec in bundle["pools"]]
    result = {}
    checked = {}
    for study in PINS:
        record = bundle["records"][study]
        check(
            record["schema"] == 1 and "release: 1.100.1\n" in record["compiler"],
            "compiler",
        )
        verify_sources(study, record, bundle["tools"], reference, repo)
        kind = suite(study)
        specs = bundle["cases"][kind]
        check(list(specs) == list(record["cases"]), "case order")
        if kind in checked:
            expected, errors = checked[kind]
            check(record["cases"] == expected, "repeat probe cases")
        else:
            errors = sum(
                verify_case(study, spec, pools, record["cases"][k])
                for k, spec in specs.items()
            )
            checked[kind] = (record["cases"], errors)
        times = workers(study, record, bundle["guards"][study])
        raw = (json.dumps(record, separators=(",", ":")) + "\n").encode()
        check(digest(raw) == PINS[study], "record bytes")
        result[study] = dict(
            plans=len(specs), errors=errors, workers=len(record["workers"]), times=times
        )
    return result


def extract(bundle, root):
    # Fixed names only. A fresh launcher replaces the local queue wrapper.
    root.mkdir(mode=0o700, exist_ok=False)
    # The two-arm driver imports the parent driver after checking its digest.
    (root / "driver.py").write_bytes(bundle["tools"]["driver.py"].encode())
    for name in PINS:
        folder = root / name
        folder.mkdir()
        for file in ("driver.py", "plan.rs"):
            text = bundle["tools"][("pivot/" if suite(name) == "pivot" else "") + file]
            (folder / file).write_bytes(text.encode())
        report = json.dumps(bundle["records"][name], separators=(",", ":")) + "\n"
        (folder / "recorded.json").write_bytes(report.encode())
        commits = " ".join(HEADS[label] for label in name)
        launch = (
            """#!/bin/sh
set -eu
umask 077
export RUSTUP_TOOLCHAIN=1.100.1 RUSTUP_AUTO_INSTALL=0 CARGO_NET_OFFLINE=true
unset RUSTFLAGS RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER
export GIT_NO_REPLACE_OBJECTS=1
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec python3 -IB "$here/driver.py" "$1" "$here/fresh.json" """
            + commits
            + "\n"
        )
        (folder / "run.sh").write_bytes(launch.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-git", type=Path, metavar="CHECKOUT")
    parser.add_argument("--extract", type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    bundle = load()
    result = replay(bundle, args.verify_git)
    if args.extract:
        extract(bundle, args.extract)
    for study, rows in result.items():
        print(
            study,
            rows["plans"],
            "plans,",
            rows["errors"],
            "expected errors,",
            rows["workers"],
            "workers",
        )
        for name, series in rows["times"].items():
            print(
                name,
                *(f"{a} {median(t):.2f} ns" for a, t in series.items()),
                *(
                    f"{ab[0]}/{ab[1]} {r:.3f}x ({wins}/6)"
                    for ab, r, wins in comparisons(series)
                ),
            )


if __name__ == "__main__":
    main()
