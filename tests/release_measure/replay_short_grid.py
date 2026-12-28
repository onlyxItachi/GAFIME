"""Rebuild the archived short covariance JSON and replay the original comparisons.

Requires Python and NumPy only. The default table reports public wall medians
in microseconds and median within-round ratios. Use --json for the complete
driver summaries or --against DIR to compare every byte to retained originals.
"""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve()
ARCHIVE = HERE.parents[2] / "docs/evidence/v1.1-short-grid"
# SHA-256 of 18 complete worker JSON lines in measurement order followed
# by the original compare-results line. These bind even the nonmedian samples.
BUNDLES = {
    "geometry-1/cuda": "80d30002038be5a78b2dc4c4f993dbb48611377a77b81e35d64e8aa5bda3078e",
    "geometry-1/rocm": "2c4db85873e947ff7d087d693ecbf53f12cc73f87e572d5dca6871cd1096e4e9",
    "geometry-iso2/rocm": "774ef715e84bdfe0c1b9151973590839ea17d4d1edce274e265765930c7ceea8",
    "geometry-tiny/rocm": "223b8c3e849dc61492a18fb483f0c23531339331ce42512e8fb9819473076897",
    "geometry-six/rocm": "f4511a6e2e907eb8c19319f9343c7c8746da041ee5ceee84d74a1e7c622720b9",
}

BASE = "06a186ce77ef8ae37bd7e1e958219bc0521c0140"
EIGHT = "8ab66188529b46e1b41424675507291d85fdac82"
PACKED = "1dee2c5443300ec8b5c5c14bafe8b98fdcc26353"
SPLIT = "46a06c1ddce14f279c522b14cf0376d2a3890e3d"
THREE = "6ccdf958e4acb8e150cb5f1addc238b757b4f9af"
SIX = "145f9eea875f6584a7917aa3720d0f634495bc5c"
# The runner changed its off/on payloads and extended the shape grid twice.
INITIAL = "one tail block serial_pairs serial_triples short_wide wide scaled_serial over generic_pairs"
TINY = INITIAL + " triad four five six tiny_rows"
FULL = TINY + " low_four mid_four near_four near_five combo_multi six_generic"
TRIALS = {
    "geometry-1": (EIGHT, PACKED, INITIAL),
    "geometry-iso2": (PACKED, SPLIT, INITIAL),
    "geometry-tiny": (SPLIT, THREE, TINY),
    "geometry-six": (SPLIT, SIX, FULL),
}


def driver_for(trial):
    # The four historical versions have identical inputs() and compare().
    # Give each comparison its own module and the original fixed grid.
    spec = importlib.util.spec_from_file_location(
        "time_covariance", HERE.with_name("time_covariance.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    off, on, names = TRIALS[trial]
    module.GRID_SOURCES = {"old": BASE, "off": off, "on": on}
    module.GRID_CASES = {
        k: v for k, v in module.GRID_CASES.items() if k in names.split()
    }
    return module


def unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate JSON field")
    return data


def read_bundle(name):
    path = ARCHIVE / (name.replace("/", "-") + ".json")
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def wire(data):
    # Match print(json.dumps(..., allow_nan=False)) including the final LF.
    return (json.dumps(data, allow_nan=False) + "\n").encode()


def expand_worker(driver, data, worker):
    require = driver.require
    common, artifacts, proofs = data["common"], data["artifacts"], data["proofs"]
    require(
        set(worker) == {"arm", "pair", "pid", "start_ns", "end_ns", "ns", "sha256"},
        "worker fields",
    )
    arm, pair = worker["arm"], worker["pair"]
    require(arm in artifacts and type(pair) is int, "worker identity")
    cases = {}
    for key, values in zip(proofs, worker["ns"], strict=True):
        require(len(values) == sum(driver.SAMPLES.values()), "sample count")
        ns = dict(
            compile=values[:1],
            first=values[1:2],
            warm=values[2:-1],
            close=values[-1:],
        )
        cases[key] = dict(ns=ns, proof=proofs[key])
    return dict(
        common=common,
        artifact=artifacts[arm],
        arm=arm,
        pair=pair,
        cases=cases,
        pid=worker["pid"],
        start_ns=worker["start_ns"],
        end_ns=worker["end_ns"],
    )


def replay(name, data, against=None):
    pinned = BUNDLES[name]
    trial, backend = name.split("/")
    driver = driver_for(trial)
    require = driver.require
    common, artifacts, proofs = data["common"], data["artifacts"], data["proofs"]
    require(
        set(data) == {"common", "artifacts", "proofs", "workers", "comparison_sha256"},
        "bundle fields",
    )
    require(
        common["backend"] == backend and common["profiles"] == list(driver.PROFILES),
        "route",
    )
    require(list(artifacts) == list(driver.GRID_SOURCES), "arm inventory")
    require(list(common["shapes"]) == list(driver.GRID_CASES), "shape order")
    for arm, source in driver.GRID_SOURCES.items():
        require(artifacts[arm]["source"] == source, "arm source")
    names = [f"{p}/{k}" for p in driver.PROFILES for k in driver.GRID_CASES]
    require(list(proofs) == names, "case order")
    for key, proof in proofs.items():
        profile, case = key.split("/")
        x, y = driver.inputs(case, profile, driver.GRID_CASES[case])
        require(
            len(proof) == 4 and proof[:2] == [driver.digest(x), driver.digest(y)],
            f"input {key}",
        )

    bundle = sha256()

    def verify(filename, record, digest):
        line = wire(record)
        require(driver.digest(line) == digest, f"{name}/{filename} hash")
        if against is not None:
            require(
                line == (against / name / filename).read_bytes(),
                f"{name}/{filename} bytes",
            )
        bundle.update(line)

    records = []
    for worker in data["workers"]:
        record = expand_worker(driver, data, worker)
        verify(f"{record['pair']}-{record['arm']}.json", record, worker["sha256"])
        records.append(record)

    summary = driver.compare(records, grid=True)
    verify("compare-results", summary, data["comparison_sha256"])
    require(bundle.hexdigest() == pinned, f"{name} historical bytes")
    return summary


def table(results, phase):
    print("trial profile/shape old_us off_us on_us old/off old/on off/on")
    for name, result in results.items():
        for case, measurements in result["cases"].items():
            v = measurements[phase]
            wall = [median(v["wall_ns"][k]) / 1000 for k in ("old", "off", "on")]
            ratios = [v[k]["median"] for k in ("old/off", "old/on", "off/on")]
            print(name, case, *(f"{x:.3f}" for x in wall + ratios))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--against", type=Path, help="root containing the geometry-* directories"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--phase", choices=("compile", "first", "warm", "close"), default="warm"
    )
    mode.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = {name: replay(name, read_bundle(name), args.against) for name in BUNDLES}
    if args.json:
        print(json.dumps(results, allow_nan=False))
    else:
        table(results, args.phase)


if __name__ == "__main__":
    main()
