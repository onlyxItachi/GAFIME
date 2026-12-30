"""Offline verification of paired Core builds. No packed code is run."""

import argparse
import ast
from datetime import datetime
from hashlib import sha256
import itertools
import json
import lzma
from pathlib import Path
import re
import runpy
import shlex
from statistics import median
import struct
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
SCRIPTS = "4f5d94944bc07c1071b55bed4268c6250d8f433362ddc2200f6d5e39b3b58a1a"
FULL_TABLE = "557ca4a3504ae5e0b8b446304be7476ffd1ca6a5"


class Study(NamedTuple):
    tag: str
    driver: str
    sources: tuple[str, str]
    totals: tuple[int, ...]
    archive_sha: str
    driver_sha: str
    plan_sha: str
    builds_sha: str
    guards_sha: str


FULL = Study(
    "pled2",
    "pldriver.py",
    ("518041e73d1d7421d1a59a6715404445a31f52d6", FULL_TABLE),
    (104, 360, 9624, 11520, 24192),
    "ebf114f68fb9eda0fd1cac6b74cc120a75dd012af3d84278a9c2c7c4a888d3ac",
    "94726a86f8dbbe78a710e09fbe7fae0d0bc200834287e1f030309851669ce6a4",
    "4e5dd89d40df4a2cd542af70d7a42a3715298aabbb43aa6294356451859e4950",
    "5beef32866e603e5771c99cddcb12549e52acd2cf338d217226eb921938fe88a",
    "9c80f695e4da621c913aaaf8b37b20c67cf6076c454cb89c014fd9c6f79b3826",
)
PREFIX = Study(
    "ppt1",
    "pptimes.py",
    (FULL_TABLE, "3f56663d834cf1dc28dbefdf7d0f4c13bcebfb00"),
    (56, 56, 1400, 4416, 13248),
    "c8c1df8660313b695ffaf51ed2937ca0ec7623ec104ba0720f1faf826c419fee",
    "fbd860c3985ecd237e1e7fc09a6ec47c8f0aaf7d8e12762eb5a6cb108bb96de3",
    "1257f0ee277488ceeaf9f98f0be2c4c5162ea783ec50328859d190aa3fa173f1",
    "bc10e38a66cd4d41e375ccab5eb74a782d8c501d190b19f25da768cb4a815211",
    "f760e8bcbb87a6646f930edfd8648a580832e836aad02434ca3f74edfb04f87f",
)
SEQUENCE = ["AB", "BA", "BA", "AB", "AB", "BA"]
METRICS = {
    "default": ["pearson", "spearman", "mutual_info", "r2"],
    "rank": ["spearman"],
    "mi": ["mutual_info"],
    "joint": ["spearman", "mutual_info"],
    "pearson": ["pearson"],
}
LIMIT = 2**24


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def load(blob, study=FULL):
    check(sha256(blob).hexdigest() == study.archive_sha, "archive digest")
    return json.loads(lzma.decompress(blob))


def bindings(data, root, study):
    check(digest(data["builds"]) == study.builds_sha, "build receipts")
    check(digest(data["provenance"]) == SCRIPTS, "script fingerprints")
    tools = root / "tests/release_measure"
    for file, pin in data["provenance"]["helpers"].items():
        check(sha256((tools / file).read_bytes()).hexdigest() == pin, file)
    unpack = runpy.run_path(str(tools / "compare_draw_axes.py"))["unpack"]
    builds = {}
    for arm, source in zip("AB", study.sources, strict=True):
        lines = data["builds"][arm]["receipt"].splitlines()
        check(lines[0] == source and "backend=v1-rust-cpu" in lines[-1], "build")
        builds[arm] = dict(
            source=source, wheel=lines[2].split()[0], extension=lines[12]
        )
    for key in ("wheel", "extension"):
        check(builds["A"][key] != builds["B"][key], key)
    return unpack, builds


def schedule(data, study=FULL):
    check(sha256(data["driver"].encode()).hexdigest() == study.driver_sha, "driver")
    check(sha256(data["plan"].encode()).hexdigest() == study.plan_sha, "plan")
    # Read only literal assignments from the pinned historical launcher.
    literals = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(data["driver"]).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "")
        in ("configs", "SEQUENCES", "BASE", "EXPERIMENT")
    }
    check(literals["SEQUENCES"] == SEQUENCE, "arm order")
    check((literals["BASE"], literals["EXPERIMENT"]) == study.sources, "heads")
    configs = literals["configs"]
    expected, result = [], {}
    # The second driver retained some unused configurations. Only the pinned
    # plan specifies which groups ran and how the rounds were split.
    names = dict.fromkeys(line.split()[9] for line in data["plan"].splitlines())
    check(set(names) == set(data["groups"]), "group coverage")
    for key in names:
        result[key] = configs[key]
        count = configs[key][-1]
        length = 2 if study == PREFIX else count
        for first in range(0, count, length):
            expected.append(
                f"{study.tag}-{key}-{first} cpu .014 1.78 104 python3 -IB "
                f"ops/{study.driver} {study.tag} {key} {first} "
                f"{first + length} {study.driver_sha}"
            )
    check(expected == data["plan"].splitlines(), "launch plan")
    return result


def guard(name, block, *, probe=False):
    disk, ram, seconds = (0.195, 3.3, 99) if probe else (0.014, 1.78, 104)
    lines = block["log"].splitlines()
    events = [json.loads(s) for s in block["budget"].splitlines()]
    first, last = events[0], events[-1]
    check(
        first == ast.literal_eval(lines[0])
        and last == ast.literal_eval(lines[-1])
        and first["event"] == "start"
        and first["peak"] == disk
        and first["mem"] == ram
        and last["event"] == "finish"
        and last["rc"] == 0
        and last["reason"] is None
        and all(s["event"] == "sample" for s in events[1:-1])
        and all(s["name"] == name for s in events),
        "guard records",
    )
    times = [int(datetime.fromisoformat(s["ts"]).timestamp()) for s in events]
    check(
        times == sorted(times)
        and 0 < last["elapsed"] <= seconds
        and abs(times[-1] - times[0] - last["elapsed"]) <= 1
        and last["minram"] == min(s["ram"] for s in events)
        and last["mindisk"] == min(s["free"] for s in events),
        "guard time or resource samples",
    )
    check(
        first["free"] - disk > first["soft"]
        and first["ram"] - ram >= 3
        and float(first["psi"].split("=")[1]) < 2
        and all(
            s["free"] > s["soft"] and s["ram"] >= 2 and s["swap"] <= first["swap"] + 1
            for s in events[1:-1]
        ),
        "guard resource thresholds",
    )
    return lines[1:-1], times[0] * 10**9, (times[-1] + 1) * 10**9


def layout(case, study=FULL):
    """Successful-allocation model for just these physical shapes, on x86-64."""
    profile, shape, label, n, draws, _ = case
    columns = 4 if shape == "overflow" else 6
    fixed = label.startswith("fixed-")
    metrics = METRICS[label.removeprefix("fixed-")]
    ranks = "spearman" in metrics
    labels = "mutual_info" in metrics and not fixed
    width = (4 if profile == "fp32" else 8) * ranks + labels
    axis, window = n * width, min(draws, 32)
    # The runner's "eligible" refers only to full-window target capacity.
    eligible = shape != "missing" and 0 < window * axis <= LIMIT
    interactions = shape not in ("partial", "signal-fixed")
    screened = columns if shape == "signal-default" else 4
    family = columns + (screened * (screened - 1) // 2 if interactions else 0)
    charge = slots = 0
    extra = {}
    if eligible and window >= 2 and interactions:
        # Standalone Spearman and fixed-width MI + Spearman have a cold source.
        prefix = columns + int(ranks and not labels)
        base = 24 + prefix * (80 + axis) + window * axis
        check(base <= LIMIT, "full-width unary and target plan")
        count = columns * (columns - 1)
        charge = base + 8 + count * (80 + axis)
        if charge <= LIMIT and prefix + count <= 4096:
            slots = count
        if study == PREFIX:
            stride = 80 + axis
            residual = LIMIT - base - 8
            control = slots
            slots = min(count, 4096 - prefix, residual // stride)
            used = base + 8 + slots * stride
            check(
                0 <= slots <= count
                and used <= LIMIT
                and (slots == count or used + stride > LIMIT),
                "maximal directed prefix",
            )
            extra = dict(
                control_pair_slots=control,
                prefix_bytes=used,
                slack_bytes=LIMIT - used,
                slot_bytes=stride,
            )
    return dict(
        **extra,
        family=family,
        metrics=metrics,
        eligible=eligible,
        axis_bytes=axis,
        proposed_bytes=charge,
        modeled_pair_slots=slots,
    )


def cast(number, profile):
    if profile == "fp32":
        return struct.unpack("f", struct.pack("f", number))[0]
    return number


def controls(data, model):
    profile, shape, _, n, draws, bootstrap = data["case"]
    family, metrics = model["family"], model["metrics"]
    cells = len(metrics) * family
    check(
        all(
            model[k] == data[k] for k in ("family", "metrics", "eligible", "axis_bytes")
        )
        and data["counters"] == [draws * family, family, family]
        and data["output"][0] != data["replaced"][0],
        "workload, counters or target replacement",
    )
    oracle = data["oracle"]
    counts = oracle["counts"]
    check(
        re.fullmatch("[0-9a-f]{64}", oracle["maxima"])
        and oracle["checked"] == cells
        and len(counts) == family
        and all(len(row) == len(metrics) for row in counts)
        and all(type(x) is int and 0 <= x <= draws for row in counts for x in row),
        "maxT evidence",
    )
    if not shape.startswith("signal-"):
        check("bootstrap" not in oracle and "signal" not in data, "unexpected signal")
        return
    signal = data["signal"]
    missing = [0] * 6
    if shape == "signal-masked":
        for col, offset, step in [(1, 0, 17), (3, 1, 31), (5, 3, 43)]:
            missing[col] = len(range(offset, n, step))
    check(
        data["openblas"] == data["polars"] == "1"
        and signal["seed"] == 7
        and signal["anchor"] == "interaction:0"
        and signal["missing"] == missing
        and signal["metric_ids"] == [1, 2, 3, 4]
        and signal["scores"][0] < -0.95
        and signal["mi_bins"] == 96
        and not signal["fixed_mi"]
        and signal["top_n"] == 50
        and signal["budget"]["keep_in_vram"]
        and signal["budget"]["max_combinations_per_k"] == 5000
        and signal["budget"]["max_comb_size"] == (1 if shape == "signal-fixed" else 2)
        and signal["budget"]["top_features_for_higher_k"]
        == (50 if shape in ("signal-default", "signal-fixed") else 4),
        "signal controls",
    )
    check(
        oracle["bootstrap"]["checked"] == bootstrap * cells
        and re.fullmatch("[0-9a-f]{64}", oracle["bootstrap"]["samples"]),
        "bootstrap evidence",
    )
    # The observed standard deviations are covered by a report digest.
    # These are checks of the recorded anchor and decision on these fixtures.
    check(
        counts[0] == [0] * 4
        and signal["p_values"] == [cast(1 / (draws + 1), profile)] * 4
        and signal["p_limit"] == cast(0.05, profile)
        and signal["std_limit"] == cast(0.1, profile)
        and signal["detected"] is (draws > 1),
        "recorded signal decision",
    )


def integer_control():
    """An eight-row mathematical control, separate from the measurements."""
    mask = 2**64 - 1
    step = 0x9E3779B97F4A7C15

    def mix(x):
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & mask
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & mask
        return x ^ (x >> 31)

    a = [1, -1] * 4
    b = [1, 1, -1, -1] * 2
    axes = {"A": a, "B": b, "AB": [x * y for x, y in zip(a, b)]}
    hits = []
    for draw in range(33):
        initial = 381 ^ (0xA5A5A5A5 * step) ^ (draw * 0xD1B54A32D192ED03)
        state = mix((initial + step) & mask)
        y = a.copy()
        for i in range(7, 0, -1):
            state = (state + step) & mask
            j = mix(state) % (i + 1)
            y[i], y[j] = y[j], y[i]
        for name, x in axes.items():
            # Centered midranks are twice each sign. Divide the dot by 8.
            dot = sum(u * v for u, v in zip(x, y))
            if abs(dot) == 8:
                hits.append([draw, name, dot])
    check(hits == [[32, "AB", 8]], "hidden pair tie")
    return dict(seed=381, zero_based_hits=hits, p32=1 / 33, p33=2 / 34)


def summary(pairs):
    """Paired process comparisons. RSS delta is trial minus control."""
    a, b = zip(*pairs)
    result = dict(A=median(a), B=median(b))
    ratios = [x / y for x, y in pairs]
    return dict(
        **result,
        paired=median(ratios),
        wins=sum(x > y for x, y in pairs),
        delta=median(y - x for x, y in pairs),
    )


def verify(data, root, study=FULL):
    groups = data["groups"]
    plans = schedule(data, study)
    unpack, builds = bindings(data, root, study)
    counters = dict(
        workers=0, records=0, null_draws=0, maxT_cells=0, bootstrap_values=0
    )
    by_case, processes, originals = {}, {}, set()
    end = 0
    guard_digests = {}
    for key, (
        n,
        ps,
        sh,
        ms,
        draws,
        boots,
        warm,
        resident,
        threads,
        count,
    ) in plans.items():
        block = groups[key]
        lines = []
        phases = block["phases"] if study == PREFIX else [block]
        size = 2 if study == PREFIX else count
        check(len(phases) * size == count, "phase coverage")
        for j, phase in enumerate(phases):
            name = f"{study.tag}-{key}-{j * size}"
            records, start, stop = guard(name, phase)
            check(len(records) == 2 * size, "phase worker count")
            lines.extend((line, start, stop) for line in records)
            guard_digests[name] = [phase["log"], phase["budget"]]
        cases = [
            (*case, n, draws, boots)
            for case in itertools.product(ps.split(), sh.split(), ms.split())
        ]
        codes = [f"{i}{a}" for i, order in enumerate(SEQUENCE[:count]) for a in order]
        workers = block["workers"]
        check(
            len(lines) == len(codes) and set(workers) == set(codes), "worker coverage"
        )
        observations = {case: {} for case in cases}
        refs, wall, rss = {}, {}, {}
        for code, (line, start, stop) in zip(codes, lines, strict=True):
            worker = workers[code]
            rnd, arm, begin, finish, original, length, displayed = line.split(
                maxsplit=6
            )
            begin, finish = int(begin), int(finish)
            rows = worker["records"]
            check(
                rnd + arm == code
                and max(start, end) <= begin < finish < stop
                and int(length) == len(rows) == len(cases),
                "worker sequence or time",
            )
            end = finish
            check(
                worker["original_sha256"] == original
                and original not in originals
                and re.fullmatch("[a-f0-9]{64}", original)
                and worker["public_sha256"] == digest(rows),
                "worker digests",
            )
            originals.add(original)
            reverse = bool(int(rnd) % 2)
            expected = cases[::-1] if reverse else cases
            check([tuple(row["case"]) for row in rows] == expected, "worker case order")
            check(
                [round(row["warm_median_ns"] / 1e6, 3) for row in rows[:4]]
                == json.loads(displayed),
                "logged warm medians",
            )
            counters["workers"] += 1
            peak = elapsed = 0
            for case, row in zip(expected, rows, strict=True):
                check(
                    all(row[k] == v for k, v in builds[arm].items())
                    and "pid" not in row
                    and row["reverse"] is reverse
                    and row["cpu"] == [2, 3][:threads]
                    and row["rayon"] == str(threads)
                    and row["python"] == "3.15.3"
                    and row["numpy"] == "2.5.5"
                    and row["cache_size"] == "1",
                    "worker identity, order or environment",
                )
                check(
                    len(row["ns"]) == warm
                    and ("resident" in row) is resident
                    and peak <= row.get("pre_oracle_kib", row["peak_kib"]),
                    "sample count or resource sequence",
                )
                # The verified repository unpacker removes pid. A local ordinal
                # fills the removed field only for this call.
                obj, clocks = unpack(dict(row, pid=counters["workers"]))
                if case not in refs:
                    refs[case] = obj
                    controls(obj, layout(case, study))
                check(digest(obj) == digest(refs[case]), "unmatched outputs or oracle")
                peak = clocks["peak_kib"]
                elapsed += sum(
                    v
                    for k, v in clocks.items()
                    if k.endswith("_ns") and k not in ("warm_ns", "resident_ns")
                )
                elapsed += sum(row["ns"]) + sum(row.get("resident", {}).get("ns", []))
                clocks["compile_plus_first_ns"] = (
                    clocks["compile_ns"] + clocks["first_ns"]
                )
                observations[case][code] = clocks
                counters["records"] += 1
                counters["null_draws"] += draws
                counters["maxT_cells"] += obj["oracle"]["checked"]
                counters["bootstrap_values"] += (
                    obj["oracle"].get("bootstrap", {}).get("checked", 0)
                )
            wall[code] = finish - begin
            rss[code] = peak
            check(elapsed <= wall[code], "worker shorter than public calls")

        def paired(values):
            return [(values[f"{i}A"], values[f"{i}B"]) for i in range(count)]

        processes[key] = dict(
            pairs=count, wall_ns=summary(paired(wall)), peak_kib=summary(paired(rss))
        )
        for case, values in observations.items():
            clocks = {
                field: summary(paired({k: v[field] for k, v in values.items()}))
                for field in values["0A"]
                if len(cases) == 1 or not field.endswith("_kib")
            }
            ns = paired({k: v["warm_ns"] for k, v in values.items()})
            by_case["/".join([key, *case[:3]])] = dict(
                case=case,
                pairs=count,
                clocks=clocks,
                warm_ratios=[x / y for x, y in ns],
                record_sha256=digest(refs[case]),
                **layout(case, study),
            )
    check(digest(guard_digests) == study.guards_sha, "guard digest")
    check(tuple(counters.values()) == study.totals, "coverage totals")
    report = dict(**counters, builds=builds, processes=processes, cases=by_case)
    if study == FULL:
        report["integer_control"] = integer_control()
    else:
        report["probe"] = probe_check(data, report)
        previous = verify(load((HERE / "workers.json.xz").read_bytes()), root)
        check(previous["builds"]["B"] == builds["A"], "common wheel")
        for key in ("fit", "spill"):
            name = f"{key}/mixed/signal-default/default"
            before, after = previous["cases"][name], by_case[name]
            check(
                before["record_sha256"] == after["record_sha256"]
                and before["modeled_pair_slots"] == after["control_pair_slots"],
                "overlap with previous study",
            )
        check(
            groups["knee"]["workers"]["0A"]["records"][0]["inputs"]
            == groups["screened"]["workers"]["0A"]["records"][0]["inputs"],
            "differing 38,341-row fixtures",
        )
    return report


def probe_check(data, report):
    """Check separately instrumented test builds against the capacity model."""
    probe = data["probe"]
    snippet = probe["snippet"].encode()
    pin = sha256(snippet).hexdigest()
    check(
        pin == "db12a0e3db19c550693b813c0328c7d60e90288efc0764ab4a089f92775f6142",
        "layout probe source",
    )
    module = "crates/gafime-cpu/src/kernels/precision/draw/tests/pairs.rs"
    sizes = {v["case"][3]: v for v in report["cases"].values()}
    sizes[16387] = layout(("mixed", "signal-default", "default", 16387, 25, 3), PREFIX)
    observed = {}
    for arm, tag in [("A", "pl2"), ("B", "pp1")]:
        run = probe["runs"][arm]
        name = f"probe29-{tag}"
        lines, _, _ = guard(name, run, probe=True)
        base = run["original_module"].encode()
        receipt = data["builds"][arm]["receipt"].splitlines()
        check(
            f"{receipt[0]} {receipt[1]}" in lines
            and f"{sha256(base).hexdigest()}  {module}" in lines
            and lines.count(f"{sha256(base + snippet).hexdigest()}  {module}") == 2
            and lines.count(f"{pin}  $PROBE") == 2
            and all(line in lines for line in receipt[4:11])
            and any(
                line.startswith("test result: ok. 1 passed; 0 failed;")
                for line in lines
            ),
            "layout probe receipt",
        )
        check(
            f"{name} cpu .195 3.3 99 env RAYON_NUM_THREADS=2 bash ops/pair-probe.sh "
            f"{receipt[0]} {pin} exact_pair_order_layout_probe"
            in probe["plan"].splitlines(),
            "layout probe plan",
        )
        abi, features, *rows = re.findall(r"PAIR_\w+ [^\n]+", run["log"])
        check(
            abi == "PAIR_ABI table=24 word=8 slot=80 cap=16777216 slots=4096 workers=2"
            and features.startswith("PAIR_CPU "),
            "layout probe ABI",
        )
        check(len(rows) == len(sizes), "layout probe coverage")
        for n, line in zip(sorted(sizes), rows, strict=True):
            model = sizes[n]
            possible = model["modeled_pair_slots"]
            pairs = model["control_pair_slots"] if arm == "A" else possible
            axis = model["axis_bytes"]
            charge = 32 + (6 + pairs) * (80 + axis) + 25 * axis
            check(
                line == f"PAIR_ROW n={n} axis={axis} typed=6 leases=25 pairs={pairs} "
                f"cells={6 + pairs} charge={charge} possible={possible}",
                "layout probe capacity",
            )
        observed[arm] = dict(abi=abi, features=features, rows=rows)
    check(observed["A"]["features"] == observed["B"]["features"], "CPU features")
    check(
        digest(probe)
        == "129761adb8215c0ab4571c4c6188f8dffe678d22ccf76636874148763f97fbdf",
        "probe digest",
    )
    return observed


def commands(plans, builds, helpers):
    """Print a reproduction script to stdout. Reading the packet launches no workers."""
    print("set -euC")
    print("unset LD_PRELOAD GAFIME_V1_BOUNDARY_MODULE")
    print('test -d "$out"')
    print('test "$(basename "$runner")" = time_draw_axes.py')
    for name, pin in helpers.items():
        print(f'test "$(sha256sum < "$(dirname "$runner")/{name}")" = "{pin}  -"')
    for arm, build in builds.items():
        pin = build["wheel"]
        print(f'(cd "$dir{arm}" && test "$(sha256sum < dist/*.whl)" = "{pin}  -")')
    print(
        "export GAFIME_V1_ANALYZE_CACHE_SIZE=1 OPENBLAS_NUM_THREADS=1 "
        "POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"
    )
    for key, (
        n,
        ps,
        sh,
        ms,
        draws,
        boots,
        warm,
        resident,
        threads,
        count,
    ) in plans.items():
        args = (
            f"--rows {n} --precision {ps} --shape {sh} --metrics {ms} "
            f"--draws {draws} --bootstrap {boots} --repeats {warm}"
        )
        if resident:
            args += " --resident"
        cores = "2" if threads == 1 else "2,3"
        for i, order in enumerate(SEQUENCE[:count]):
            for arm in order:
                flags = shlex.join(args.split() + (["--reverse"] if i % 2 else []))
                source = builds[arm]["source"]
                print(
                    f'(cd "$dir{arm}" && RAYON_NUM_THREADS={threads} '
                    f"nice -n 12 taskset -c {cores} "
                    f'env/bin/python -IB "$runner" {source} dist/*.whl {flags}) '
                    f'> "$out/{key}-{i}{arm}.jsonl"'
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=HERE.parents[2])
    parser.add_argument(
        "--commands",
        action="store_true",
        help="print the two-wheel rerun commands only",
    )
    parser.add_argument("--prefix", action="store_true", help="verify the follow-up")
    args = parser.parse_args()
    study, name = (
        (PREFIX, "prefix.json.xz") if args.prefix else (FULL, "workers.json.xz")
    )
    packet = load((HERE / name).read_bytes(), study)
    report = verify(packet, args.checkout.resolve(), study)
    if args.commands:
        commands(
            schedule(packet, study), report["builds"], packet["provenance"]["helpers"]
        )
    else:
        print(json.dumps(report, allow_nan=False, indent=2))
