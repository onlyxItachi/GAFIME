"""Untimed observed-unary work counts. Use --build REPO NEW_DIRECTORY or --check [ARCHIVE]."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import json
import lzma
import os
from pathlib import Path
import struct
import subprocess as sp
import tempfile

HERE = Path(__file__).resolve().parent
PINS = {
    "A": ("b00e924376f457bd95435fb90b88e2b644a8e8bf", "066fdd1a8be80dac638b186c57ba2548d1071eae",
          "e63477064bc69aff6d1ed2157d315cfb7c682e534f2e73ffb0dd27c7e6dec639"),
    "B": ("7de1fb7998be47b293eb717a0f56fc46b7976037", "8fd509e1800fc89a93a3d9ca1e92b72838d04656",
          "f35da450a71eb99ade34378c4c5070711dd4911683ca99806ae0041d26d964e1"),
}
CASES = ("complete", "bad-y", "filtered", "crossed", "mixed", "warm", "variable",
         "fixed", "joint", "joint-mask", "adaptive", "raw", "empty")
ROWS = 257
PATCHED = {
    "A": "40ef53ac9f6add3fce057d0e1d44c35a5b96092d4368eb75b977d1f6d0e9b71c",
    "B": "a7493ff12c3c2ac54f4c5708911e0d63cbaa181108eca47c0d651ce135b966ab",
}
COUNTERS = ("full_x", "full_y", "filtered_x", "filtered_y", "adaptive_sorts",
            "seen_mask", "shortcut_mask", "candidates", "filter_input_rows")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup(helper):
    path = helper / "rank72.py"
    src = helper / "rank72.rs"
    if (digest(path) != "e8ec35a54f3410fbf78da8882bff2d70cedd331cd287e39d088af6248d1aad21"
            or digest(src) != "74e733f55b4ed0392396c02f0b5e43c6f95dfa0e0a3f5cd59ba28913578beb9c"):
        raise ValueError("rank72 helper")
    spec = spec_from_file_location("rank72", path)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.PINS = PINS
    once = runner.insert_once

    # Extend the last of rank72's three export hooks. Both arms use identical sites.
    def insert(source, anchor, replacement):
        text = once(source, anchor, replacement)
        if anchor == "    sort_finite_indices(values, &mut order);":
            for site, hook in (
                ("scratch.ensure_profile(matrix.profile())?;", "visit(combo, false)"),
                ("return score_empty_pairs(matrix.profile(), metrics, mi_bins, mi_approximate, scratch);",
                 "visit(combo, true)"),
                ("out_x.reserve(x.len());", "filter_rows(x.len())"),
            ):
                text = once(text, site, f"crate::r69inspect::{hook};\n    " + site)
        return text

    runner.insert_once = insert
    original = src.read_text()
    start = original[:original.index("fn fixture(")]
    inspect = original[original.index("fn inspect("):original.index("fn inspect_recipes(")]
    main = original[original.index("pub fn run()"):]
    main = main[:main.index("            for case")] + (
        f"            for case in {json.dumps(CASES)} {{\n" + main[main.index("                for ranked"):]
    )
    start = once(start, "usize = 1025;", f"usize = {ROWS};")
    start = once(start, "AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5]",
                 "AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9]")
    inspect = once(inspect, 'if case == "single" { 1 } else if ranked { 5 } else { 23 }',
                   "if ranked { 5 } else { 8 }")
    inspect = once(inspect, '"warm" | "labels" | "adaptive"));',
                   '"warm" | "adaptive"));\n'
                   '    assert_eq!(matrix.can_reuse_projection(), '
                   '!matches!(case, "warm" | "adaptive" | "joint" | "fixed"));')
    probe = (start + (HERE / "unary.rs").read_text() + "\n" + inspect + main).encode()
    runner.require(runner.digest(probe) ==
                   "b03e100e9640b5998ff9b3887a5b6c2d66744294b989c8c7ee6769300d0d450e", "probe")
    return runner, probe


def varying(case):
    return {"mixed": 4, "warm": 4, "crossed": 4, "variable": 8, "adaptive": 8}.get(case, 0)


def expected(arm, profile, case):
    eligible = arm == "B" and (case != "raw" or profile == "Mixed")
    n = varying(case) if eligible else 8
    visits = n * ROWS if case in ("filtered", "bad-y", "crossed", "empty", "joint-mask") else 0
    if case == "joint-mask":
        visits *= 2  # adaptive constancy check, then standalone Spearman
    full_x = full_y = paired_x = paired_y = adaptive = 0
    if case == "adaptive":
        adaptive = 9
    elif case in ("filtered", "bad-y", "crossed", "joint-mask"):
        paired_x = n
        # In crossed, only the first two masks cover every finite target.
        paired_y = {"bad-y": int(n > 0), "crossed": n - 1}.get(case, n)
    elif case != "empty":
        full_x = n
        # Joint MI rejects constants before ordering. No observed rank slot.
        full_y = {"warm": 0, "joint": n}.get(case, int(n > 0))
    return [full_x, full_y, paired_x, paired_y, adaptive, 255, 256 - (1 << n), 8, visits]


def check(runner, probe, data):
    require = runner.require
    require(data["probe"] == runner.digest(probe) and data["driver"] == digest(Path(__file__)), "kit")
    require(tuple(data["counters"]) == COUNTERS, "counter order")
    tables = {}
    keys = list(product(("1", "2"), runner.PROFILES, CASES, ("false", "true")))
    for arm, pin in PINS.items():
        raw, info = data[arm]
        require(tuple(info[k] for k in ("commit", "tree", "kernel_sha256")) == pin, arm)
        require(info["patched_kernel_sha256"] == PATCHED[arm], (arm, "hooks"))
        require(runner.digest(raw.encode("ascii")) == info["trace_sha256"], arm)
        for key, line in zip(keys, raw.splitlines(), strict=True):
            p, t, case, ranked, counts, workers, peak, output = line.split("\t")
            require((t, p, case, ranked) == key, (arm, key))
            calls = json.loads(counts)
            require(calls == expected(arm, p, case), (arm, key, calls, expected(arm, p, case)))
            lo, hi = (1, int(t)) if sum(calls[:4]) else (0, 0)
            require(lo <= int(peak) <= int(workers) <= hi, (arm, key, workers, peak))
            bits, cols, ids, ranks, families, flags = json.loads(output)
            size = 5 if ranked == "true" else 8
            width = 3 if case in ("raw", "empty") else 2 if case in (
                "adaptive", "joint", "joint-mask", "fixed") else 1
            require(len(bits) == width * size and cols == ids and ranks == list(range(size))
                    and families == [1] * size and flags == [0] * size, key)
            if ranked == "false":
                require(ids == list(range(8)) and not any(bits[width * varying(case):]), key)
                code, nbytes = (">f", 4) if p == "Fp32" else (">d", 8)
                scores = [struct.unpack(code, b.to_bytes(nbytes, "big"))[0] for b in bits[::width]]
                # Variable columns are exact copies or reversals of Y on surviving rows.
                tol = {"Fp32": 1e-5, "Mixed": 1e-12, "Fp64": 2e-12}[p]
                require(all(abs(scores[i] - (-1)**i) <= tol for i in range(varying(case))), key)
                selected = sorted(ids, key=lambda i: (-scores[i], i))[:5]
                top = [v for i in selected for v in bits[i * width:(i + 1) * width]]
            else:
                require(ids == selected and bits == top, key)
            # Pair identical profiles/cases across both revisions and both pool sizes.
            k = (p, case, ranked)
            require(output == tables.setdefault(k, output), (arm, key, "typed table"))
    print("Matched calls per arm", len(keys))
    print("A then B", *COUNTERS)
    for case in CASES:
        for p in (runner.PROFILES if case == "raw" else ("Mixed",)):
            print(case, p if case == "raw" else "all", *[expected(a, p, case) for a in PINS])


def build(runner, probe, repo, out):
    runner.require(not out.is_relative_to(repo), "use external scratch")
    out.mkdir()
    data = {"rustc": sp.check_output(["rustc", "-Vv"], text=True), "counters": COUNTERS,
            "probe": runner.digest(probe), "driver": digest(Path(__file__))}
    for arm in PINS:
        with tempfile.TemporaryDirectory(dir=out) as name:
            raw, info = runner.build(repo, arm, Path(name), probe)
        data[arm] = [raw.decode("ascii"), info]
    check(runner, probe, data)
    with lzma.open(out / "native.json.xz", "xb", preset=2) as stream:
        stream.write(json.dumps(data, sort_keys=True).encode())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, help="directory containing rank72.py and rank72.rs")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path, nargs="?", const=HERE / "native.json.xz")
    group.add_argument("--build", type=Path, nargs=2, metavar=("REPO", "NEW_DIRECTORY"))
    args = parser.parse_args()
    parent = args.build[0] / "docs/evidence" if args.build else HERE.parent
    kit = setup(args.helper or parent / "v1.1-observed-target-ranks")
    if args.check:
        check(*kit, json.loads(lzma.decompress(args.check.read_bytes())))
    else:
        build(*kit, *(p.resolve() for p in args.build))
