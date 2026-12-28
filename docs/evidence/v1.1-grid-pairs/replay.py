"""Replay installed grid timing pairs without device access (stdlib Python 3.11+)."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
BUNDLE = "e0ac8ba65a193eb786f76c5c90e4e3bab51529effb2bb108937fd5f5871cbdee"
RETUNE = "ad49f68e67afee4372a5020b78738a9ad2602a677b3d13798559c2157a63e8e2"
CORE = "f235c7b8a96f1059d5ac7bac9169f74f8d88a969"
BASE = "cb35a4593dfba0ddaa675ad978e592696478d2ed"
CANDIDATE = "0b4ca2b46836efaa96f59ef6fb0def62e493db72"
FINAL = "76cd7181cee7ee25932a9228760b29b610c2e283"
REPEAT_CORE = "d077d26b74717c8f1a73896b766e44f102b84bea"
ALIGNED = "de6657ba7bdc1b3826b18b0b04e26c7d7777dd95"
GROUPS = "e03832b488aaf46e2ce04b03ae0cd8088fe3589bdf2e31c22a4ae21a32f59566"
VALIDATION = "3c736d288ab473dea210f53c1339e8def4df5a686134f2a03972114c5e6cb6d3"
LIMITS = [
    "9298af494d40de825979980d19fdc1f56c6d2229",
    "eb270528749effc93b2f9812259564d331fbf3d9",
]
TYPED = "983d67186f7871679ea54792f2426bf5aadeff7f"
TRIALS = {
    "occupancy": LIMITS,
    "mirror": LIMITS,
    "verified": [BASE, TYPED],
    "sham": [BASE, BASE],
    "grid": [BASE, CANDIDATE],
    "tune": [CANDIDATE, FINAL],
    "final": [BASE, FINAL],
    "spread": [FINAL, "d844197234dded99f356e03d960ce61994393a31"],
    "aligned": [FINAL, ALIGNED],
    "confirm": [BASE, ALIGNED],
    "idle": [FINAL, FINAL],
    "narrow": [
        "8ab66188529b46e1b41424675507291d85fdac82",
        "1dee2c5443300ec8b5c5c14bafe8b98fdcc26353",
    ],
}
SHAPES = {
    "replicate": {
        "pair9": [253, 9, 2],
        "pair12": [192, 12, 2],
        "pair15": [97, 15, 2],
        "pair17": [224, 17, 2],
        "pair22": [240, 22, 2],
        "pair24": [255, 24, 2],
        "pair27": [128, 27, 2],
        "pair32": [232, 32, 2],
        "pair33": [256, 33, 2],
        "pair46": [209, 46, 2],
        "triple11": [254, 11, 3],
        "scaled_triple13": [211, 13, 3],
        "quad11": [251, 11, 4],
        "fifth9": [255, 9, 5],
        "after256": [258, 19, 2],
    },
    "held": {
        "n63": [63, 8, 2],
        "n194": [194, 7, 2],
        "n252": [252, 5, 2],
        "n255": [255, 8, 2],
        "n256": [256, 8, 2],
        "n257": [257, 8, 2],
        "scaled_n253": [253, 6, 3],
        "n239": [239, 5, 4],
        "past": [256, 9, 2],
        "side": [255, 23, 2],
    },
    "tiny": {
        "one": [256, 2, 2],
        "four": [256, 4, 2],
        "five": [256, 5, 2],
        "six": [256, 6, 2],
        "tail": [255, 7, 2],
        "block": [256, 16, 2],
        "combo_multi": [239, 4, 3],
    },
    "width": {
        "low_four": [32, 4, 2],
        "tiny_rows": [16, 3, 2],
        "serial_pairs": [127, 32, 2],
        "short_wide": [8, 64, 2],
        "wide": [256, 64, 2],
        "serial_triples": [256, 16, 3],
        "scaled_serial": [256, 16, 3],
    },
    "long": {
        "six_generic": [257, 4, 2],
        "over": [257, 32, 2],
        "generic_pairs": [32771, 24, 2],
        "generic_triples": [8195, 16, 3],
        "pair_mask": [8192, 12, 2],
        "masked": [16387, 20, 2],
    },
}
PROFILES = ("fp32", "mixed", "fp64")
RUNNERS = {
    "pairs": "765516901b45ca2e46cb33368ba04cdaf67dcf61983e68ac6d4bbcea32f9791b",
    "retune": "a288843238c71f874581d3ac1a2066b15fc42fc4a76fa12b7b3fcb98a4ee02d9",
    "validation": "69f1cf8ef369c3c5415f734a0ed9024c6bdae6258beca02c951ca0d3bf32b425",
}
RUNNERS["groups"] = RUNNERS["retune"]
RUNNERS["qualification"] = RUNNERS["validation"]
RECEIPTS = {
    "pairs": BUNDLE,
    "retune": RETUNE,
    "groups": GROUPS,
    "validation": VALIDATION,
    "qualification": "2255fbdd61a8fca81d0433273dd371a200c64fab44de66cc39d44d0ea75ad918",
}
DESIGN = {
    "sham": ("pairs", 201),
    "grid": ("pairs", 201),
    "narrow": ("pairs", 201),
    "tune": ("retune", 301),
    "final": ("retune", 401),
    "spread": ("groups", 501),
    "aligned": ("groups", 601),
    "confirm": ("validation", 701),
    "idle": ("validation", 801),
    "occupancy": ("qualification", 901),
    "mirror": ("qualification", 901),
    "verified": ("qualification", 911),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def inventory(series=None):
    for trial, backend, suite in itertools.product(TRIALS, ("cuda", "rocm"), SHAPES):
        name, start = DESIGN[trial]
        if series is not None and series != name:
            continue
        if trial in {"occupancy", "mirror"} and (backend != "cuda" or suite == "long"):
            continue
        if suite == "replicate" and trial != "confirm" and name != "qualification":
            continue
        if (
            trial in {"confirm", "verified"}
            and backend == "rocm"
            and suite not in {"replicate", "long"}
        ):
            continue
        if trial == "idle" and (backend != "rocm" or suite != "long"):
            continue
        if suite == "held" and name == "pairs":
            continue
        if trial == "tune" and suite not in {"tiny", "held"}:
            continue
        if trial in {"narrow", "spread", "aligned"} and (
            backend != "cuda" or suite == "long"
        ):
            continue
        for seed in range(start, start + 4):
            yield f"{trial}-{backend}-{suite}-{seed}.json"


def read(path, original=None, *, series="pairs"):
    data = path.read_bytes()
    check(sha256(data).hexdigest() == RECEIPTS[series], "receipt digest mismatch")
    for key, line in zip(
        sorted(inventory(series)), data.splitlines(keepends=True), strict=True
    ):
        if original:
            parent = original
            if series == "groups":
                parent = original / key.split("-")[0]
            check((parent / key).read_bytes() == line, f"changed worker pair: {key}")
        value = json.loads(line)
        check(raw(value) == line, f"non-roundtripping receipt: {key}")
        yield key, value


def raw(record):
    return json.dumps(record, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def batches(entries):
    """Return (left, right) medians with consistent roles, even on a reversed run."""
    seq = list(entries)
    for first, second in zip(seq[::2], seq[1::2], strict=True):
        check({first[0], second[0]} == {0, 1}, "duplicate side")
        a, b = sorted([first, second])
        yield median(a[-1]), median(b[-1])


def summarize(records):
    seen = set()
    controls = {}
    workers = set()
    extensions = {}
    identities = {}
    proofs = {}
    pairs = {}
    times = []
    required = set(inventory())
    for key, r in records:
        check(key in required and key not in seen, "bad or repeated trial")
        seen.add(key)
        trial, backend, suite, _ = key.split("-")
        seed = r["seed"]
        series = DESIGN[trial][0]
        later = series in {"validation", "qualification"}
        expected = (
            [BASE, FINAL] if (trial, backend) == ("confirm", "rocm") else TRIALS[trial]
        )
        rev = trial == "mirror" if trial in {"occupancy", "mirror"} else seed % 2 == 0
        check(
            key == f"{trial}-{backend}-{suite}-{seed}.json"
            and r["suite"] == suite
            and r["backend"] == backend
            and r["core"] == (REPEAT_CORE if later else CORE)
            and r["rounds"] == 4
            and r["arms"] == (expected[::-1] if rev else expected),
            "wrong sources or design",
        )
        first, second = r["workers"]
        common = first["common"]
        environment = {
            k: v
            for k, v in common.items()
            if k not in {"runner", "common", "wheel", "extension"}
        }
        check(
            first["pid"] != second["pid"]
            and not workers.intersection({first["pid"], second["pid"]})
            and second["common"] == common
            and controls.setdefault(backend, environment) == environment,
            "changed worker conditions",
        )
        workers.update([first["pid"], second["pid"]])
        for source, w in zip(r["arms"], r["workers"], strict=True):
            check(
                re.fullmatch("[a-f0-9]{64}", w["payload"])
                and identities.setdefault((backend, source), w["payload"])
                == w["payload"],
                "multiple payloads for an arm",
            )
        check(
            common["runner"] == RUNNERS[series]
            and extensions.setdefault(r["core"], common["extension"])
            == common["extension"]
            and common["common"]
            == (
                "3017dc445bb1df03d95643d138688b50f19a1807fe7fa1ab4d3fb20870a22a18"
                if later
                else "1f72746921b5c7cc6276e067b1ddddae8770666a45a1de15b176063527c6c33c"
            )
            and common["wheel"]
            == (
                "9040af19dddb7246e1763968de8da2dfe93de77be0dee41deb3872a83b388837"
                if later
                else "e7fd22c5af5a804af64d5a161b8e9112143e4d840b417a1d5a486f355434974e"
            )
            and common["cpus"] == [2, 3],
            "changed runner, Core or CPU placement",
        )
        cells = list(itertools.product(PROFILES, SHAPES[suite]))
        random.Random(seed).shuffle(cells)
        previous = 0
        begin = None
        for i, (name, cell) in enumerate(zip(cells, r["cells"], strict=True)):
            p, c, proof, samples = cell
            check(
                name == (p, c)
                and proof[0] == SHAPES[suite][c]
                and len(proof) == 5
                and all(re.fullmatch("[a-f0-9]{64}", x) for x in proof[1:]),
                "wrong cell",
            )
            check(
                proofs.setdefault((backend, p, c), proof) == proof,
                "score or metadata mismatch",
            )
            check(proofs.setdefault((p, c), proof[:3]) == proof[:3], "input mismatch")
            labels = [0, 1, 1, 0, 1, 0, 0, 1]
            if (i + seed) % 2:
                labels = [1 - x for x in labels]
            for expected_side, (side, start, stop, durations) in zip(
                labels, samples, strict=True
            ):
                check(
                    expected_side == side
                    and len(durations) == 7
                    and all(type(ns) is int and ns > 0 for ns in durations)
                    and previous < start
                    and stop >= start + sum(durations),
                    "schedule, clocks or durations",
                )
                if begin is None:
                    begin = start
                previous = stop
            group = pairs.setdefault((trial, backend, p, c), [])
            for a, b in batches(samples):
                group.append((b, a) if rev else (a, b))
        times.append((begin, previous))
    check(seen == required, "incomplete run")
    check(len(set(identities.values())) == len(identities), "repeated binary")
    times.sort()
    check(all(x[1] < y[0] for x, y in itertools.pairwise(times)), "overlapping runs")
    result = {}
    for key, ab in sorted(pairs.items()):
        check(len(ab) == 16, "incomplete pairs")
        ratios = [a / b for a, b in ab]
        av, bv = zip(*ab)
        result["/".join(key)] = dict(
            median_us=[median(av) / 1000, median(bv) / 1000],
            paired_ratio=median(ratios),
            faster=sum(a > b for a, b in ab),
            equal=sum(a == b for a, b in ab),
            by_worker=[median(ratios[i : i + 4]) for i in range(0, 16, 4)],
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--against", type=Path, help="optional original worker file directory"
    )
    p.add_argument(
        "--against-retune", type=Path, help="optional retuned worker file directory"
    )
    p.add_argument(
        "--against-groups",
        type=Path,
        help="directory containing aligned/ and spread/ worker directories",
    )
    p.add_argument(
        "--against-validation",
        type=Path,
        help="original confirmation and idle worker directory",
    )
    p.add_argument(
        "--against-qualification",
        type=Path,
        help="original typed-grid worker directory",
    )
    p.add_argument(
        "--raw", choices=list(inventory()), help="reconstruct a single worker pair"
    )
    args = p.parse_args()
    data = list(read(HERE / "pairs.jsonl", args.against))
    for name in ("retune", "groups", "validation", "qualification"):
        data.extend(
            read(HERE / f"{name}.jsonl", getattr(args, f"against_{name}"), series=name)
        )
    table = summarize(data)
    if args.raw:
        record = dict(data)[args.raw]
        sys.stdout.buffer.write(raw(record))
    else:
        print(json.dumps(table, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
