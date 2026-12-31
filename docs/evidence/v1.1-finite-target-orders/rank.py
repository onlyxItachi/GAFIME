"""Count actual rank calls on pinned exports. Use --check for offline replay."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
import os
from pathlib import Path
import subprocess as sp
import tempfile

here = Path(__file__).resolve().parent
kit = here.parent / "v1.1-observed-target-ranks"
pins = {
    "A": ("c36bb4c0bc82f1d78d57f32ebfc96656407ba485", "fa14d9e20cd0540926008e0df6e8be21dcf02238",
          "fe02c6a4d1e43d0f65deb588137b3ad04dadbd5a6015783f58c40be289021e3b"),
    "B": ("bf74e52c6c3e7a858a4e00a9b0668ddef036266a", "7050dc2218b753aa73bbe500da4161e840fa8beb",
          "e63477064bc69aff6d1ed2157d315cfb7c682e534f2e73ffb0dd27c7e6dec639"),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def setup():
    base = kit / "rank72.py"
    src = kit / "rank72.rs"
    if (digest(base) != "e8ec35a54f3410fbf78da8882bff2d70cedd331cd287e39d088af6248d1aad21"
            or digest(src) != "74e733f55b4ed0392396c02f0b5e43c6f95dfa0e0a3f5cd59ba28913578beb9c"):
        raise ValueError("baseline harness")
    spec = spec_from_file_location("rank72", base)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.PINS = pins
    original = runner.expected

    def expected(arm, case):
        if case in ("bad-y", "covered", "crossed", "excluded"):
            total = 8 if case == "excluded" else 23
            y = {"bad-y": 1, "covered": 1, "crossed": 4, "excluded": 8}[case]
            return [0, 0, total, total if arm == "A" else y, 0]
        return original("B", case)  # both already share complete targets

    runner.expected = expected
    runner.CASES += ("covered", "crossed", "excluded")
    probe = runner.insert_once(src.read_text(), 'if case == "filtered" {',
                               'if matches!(case, "filtered" | "covered" | "crossed") {')
    probe = runner.insert_once(probe, "        x.extend(row);",
                               '        if case == "excluded" && i == 29 { row.fill(f64::NAN); }\n'
                               '        x.extend(row);')
    probe = runner.insert_once(probe, 'case == "bad-y" && i == 47',
                               'match case { "covered" => matches!(i, 0 | 1 | 15 | 311),'
                               ' "crossed" => i == 0, "bad-y" | "excluded" => i == 47, _ => false }')
    probe = runner.insert_once(probe, '"plain", "replaced"]', '"plain", "replaced", "covered", "crossed", "excluded"]')
    return runner, probe.encode()


def build(repo, out):
    runner, probe = setup()
    runner.require(not out.is_relative_to(repo), "use external scratch")
    out.mkdir()
    data = {"rustc": sp.check_output(["rustc", "-Vv"], text=True),
            "probe": runner.digest(probe), "driver": digest(Path(__file__))}
    for arm in pins:
        with tempfile.TemporaryDirectory(dir=out) as name:
            raw, receipt = runner.build(repo, arm, Path(name), probe)
        data[arm] = [raw.decode("ascii"), receipt]
    check(data)
    with lzma.open(out / "native.json.xz", "xb", preset=2) as stream:
        stream.write(json.dumps(data, sort_keys=True).encode())


def check(data):
    runner, probe = setup()
    runner.require(data["probe"] == runner.digest(probe) and data["driver"] == digest(Path(__file__)), "kit")
    results = {}
    for arm, pin in pins.items():
        raw, receipt = data[arm]
        trace = raw.encode("ascii")
        runner.require(tuple(receipt[k] for k in ("commit", "tree", "kernel_sha256")) == pin, arm)
        runner.require(runner.digest(trace) == receipt["trace_sha256"], arm)
        results[arm], _ = runner.check(arm, trace)
    runner.require(results["A"] == results["B"], "score, order, descriptor or recipe mismatch")
    print("Matched calls per arm", len(results["A"]))
    for case in ("bad-y", "covered", "crossed", "excluded"):
        print(case, *[runner.expected(arm, case) for arm in pins])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--build", nargs=2, type=Path, metavar=("REPO", "NEW_DIRECTORY"))
    args = parser.parse_args()
    if args.check:
        check(json.loads(lzma.decompress((here / "native.json.xz").read_bytes())))
    else:
        build(*(p.resolve() for p in args.build))
