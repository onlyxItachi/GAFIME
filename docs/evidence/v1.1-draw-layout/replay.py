"""Validate and summarize fresh-process Core order policy comparisons."""

import argparse
import ast
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
import lzma
from math import isfinite
from pathlib import Path
import runpy
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
VARIANTS = "eb6e238c89e27ee91bb4f512ac1f221e966b56aeffcd8d35ff8c23e6fe968ce7"
ARCHIVE = "a020245160cf180ab062d7e3de54663b60315a097561673f8154b866008f3d37"
STREAM = "0c391c82ed4dc5c0ba92096bbf945e1bc8d3243235f9784ae64c23e2bea0bc4b"
PAIRED_ARCHIVE = "61cd004e24f660455306dda62445e40e86f36941c2eb39413cfcb155cb6a3069"
PAIRED_STREAM = "1014ad1fc5c746880af678c93bafe4b8c072f5a1a9b8a74831715f7bcf071870"
QUOTA = "ab9aee99ee1bcf76c3463fa9be83e87071e95edb82bacfe06cdc9d25a5abc900"
FACTS = "af23e7cd3514248059072896f7279e9d740f1ad0a1a5a9bceb0e8413d5185725"
BUILDS = {
    "P": [
        "902d7aae39db61e7bac5b13df8a4f98618dc6206",
        "cf853e7d4f1d326b6ff215ecc541d1db743eda3a",
        "cd322ef492c85ff0e8931390a162f0b7f6445941c7313a0525c23510365f6a01",
        "945c4ae161a4c1369521d60228f7873cbd54a6b7126437161dced80d3fa06874",
    ],
    "F": [
        "2151f4b72d6983fba4a859506f81f0c68d1e105f",
        "42d2fca2b172189258dad0f8e0288142f005a0b5",
        "b5fc66d4f94c12f93513c0262aa7da1ef12b4367d0bc289e88a1eb8e2eea0547",
        "04cf79c3f62133bc84a420a04720a1fd1f542672ce41004355f958d82491ebfe",
    ],
    "O": [
        "1f8aa05def4a94f056ab080645d56ccf0d9994fe",
        "99589c40c862cc20366c00ff2e9e2fe5e28b73bb",
        "2dc181e0375971a2a0844ee7e19436f3ac612f2063d0d8ff357dfb9e7684ac88",
        "60cfaa08c4e22c1f6357574a8b1dba1f4ce3b20191575e22fa5e3fae95df285d",
    ],
    "S": [
        "87052645d23cdcd70a7ece39eaaf1dd7751f7950",
        "e948fda5e5c2cfe2ead37447b521f4b1d7f4ac0b",
        "7c215d4d2af0a6cdc833df14343f06325abb31b1e2cbd070b3b5350bfb038259",
        "85fa6d1371cae1a5251da284e10dc887531a5ec22ca8a1a252ac9d014d1d5041",
    ],
    "C": [
        "127ceb7311c300a4faa3247a91cdea060276c7d2",
        "cd03ae0dcebe853781cd1f283de3348fdb7035dc",
        "e053de8e86c270b53b912b5f844ce35b508eda45707c081055deb9c883772557",
        "bce76c0365995d988181303d3ea54a1ae1a69d4d1914eeed7210756f7104cf36",
    ],
    "H": [
        "79300e24be4ff08fb37abde64e778651c9b4a367",
        "a9fee981cf9d9fe8f5df6dd7e5ba6a61151e88bf",
        "5b2fa60742c410a85414d09a1c0461229e4ab2cee6cfce9f707c24d466e02246",
        "0878b067ec8b94bb7633d8de8a19c2bd29d19082fcc8c25bb4d97ee6f2a5ecdd",
    ],
}
SOURCES = {
    "ops/axis-run.plan": "6688eeba4b14c3eab47c5fbcbbcd02751675282439b5b8745dbf2c90bab31eb1",
    "ops/axis-study.py": "6f191d791cfaef5f8e93a7ad818ef3941f8677c10963c140be1e3fd62067f48b",
    "ops/axis-study.sh": "7b5f7a00ce71c39ce336354f8e6cb57fd41a00d79b8fad1bde781035a9ff8d83",
    "ops/target-resume.plan": "0a9472361991a1190abb4c1d8b657b551add7216bdb2e83ff2362e07d6c86b11",
    "ops/target-study.sh": "5a1c960f9ad9c74bf37010bdb0e5714575f64a75d85c615ec782c2764a8a3bce",
    "ops/target-study.py": "2bc665affbc3f049d0fd1df8da8643ea973d791bf36e8a592bd0bc8f3bdd8c12",
    "ops/spill-run.plan": "07caa74e37640f2b17e111bc7444cdc737baa8c3e1c3674ec30da2cdfb17c1ae",
    "ops/spill-study.sh": "834557a15227e22b1b4ac70ec9856fa48454b8a6bac37df559af9243cf0f37d5",
    "ops/spill-study.py": "1da7f3550b69b20ee5c73e3eb1b4c36f56aceeb57a864adcb212bc66496640db",
    "ops/center-run.plan": "0235b8e77abe6a3605c07e76f2768960d3c2da54dbf6fcfca49951ad6e84e058",
    "ops/center-study.sh": "6e253721677e1075cc82689b02745942a3edc773f24892d8df03832a51d71cbe",
    "ops/center-study.py": "8547fa521f6db73b7003bc6da826973724445b1a3497648502f9df68744e4338",
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(text):
    return sha256(text.encode()).hexdigest()


def variants():
    """Recover the source deltas without running Git or the archived code."""
    packed = HERE.joinpath("variants.json.xz").read_bytes()
    require(sha256(packed).hexdigest() == VARIANTS, "source archive")
    records = json.loads(lzma.decompress(packed))
    require(set(records) == set(BUILDS) - {"F"}, "source inventory")
    for arm, row in records.items():
        base = (
            "77275a5326a348de278c83b1e0dff85daae31735"
            if arm == "H"
            else "aeff77bdfe0d945d08d4d9e23b3aa9fe9136c268"
        )
        require(
            row["base"] == base and [row["head"], row["tree"]] == BUILDS[arm][:2],
            "source anchor",
        )
    return records


def load():
    variants()
    files = {}
    for name, archive_hash, plain_hash in (
        ("orders", ARCHIVE, STREAM),
        ("combined", PAIRED_ARCHIVE, PAIRED_STREAM),
    ):
        raw = (HERE / f"{name}.json.xz").read_bytes()
        require(sha256(raw).hexdigest() == archive_hash, "archive bytes")
        stream = lzma.decompress(raw)
        require(sha256(stream).hexdigest() == plain_hash, "stream bytes")
        for key, text in json.loads(stream).items():
            require(key not in files or files[key] == text, "conflicting receipts")
            files[key] = text
    return files


def check_inputs(fixture, data):
    if data["case"][1] != "ties":
        fixture["check_inputs"](data)
        return
    import numpy as np

    # time_draw_axes.fixture draws the continuous population before the ties.
    rows = data["case"][3]
    rng = np.random.default_rng(201)
    rng.standard_normal((rows, 6))
    rng.standard_normal(rows)
    x = rng.integers(-3, 4, (rows, 6)).astype(np.float32)
    y = rng.integers(-5, 6, rows).astype(np.float32)
    y[::11], y[1::11] = -0.0, 0.0
    require(
        data["inputs"] == [sha256(v.data).hexdigest() for v in (x, y)], "tie inputs"
    )


def controls(fixture, record):
    profile, shape, label, rows, draws, boot = record["case"]
    if shape not in ("signal-screen", "ties"):
        fixture["controls"](record)
        return
    # Both arms keep the six unary candidates and screen the four
    # features used by the six pairs. Only the planted target emits
    # the additional decision fixture.
    fixture["controls"](
        {**record, "case": [profile, "screen", label, rows, draws, boot]}
    )
    if shape == "ties":
        require(profile == "mixed" and label == "rank", "ties profile")
        return
    sig = record["signal"]
    require(
        (profile, label, draws, boot) == ("mixed", "rank", 33, 2)
        and sig["seed"] == 7
        and sig["anchor"] == "interaction:0"
        and sig["metric_ids"] == [2]
        and sig["missing"] == [0] * 6
        and sig["budget"]["top_features_for_higher_k"] == 4
        and sig["detected"] is True
        and record["oracle"]["counts"][0] == [0]
        and sig["p_values"] == [1 / (draws + 1)]
        and 1 / (draws + 1) <= sig["p_limit"],
        "screened signal",
    )


def launch(files, name, path, receipt, raw, timing):
    log = files[f"run/{name}.log"].splitlines()
    require(len(log) == 5 and log[1] == receipt + ": OK", "wheel preflight")
    require(
        log[2:4]
        == [
            sha(data) + "  $WORK/" + path + ext
            for data, ext in ((raw, ".json"), (timing, ".time"))
        ],
        "worker digest",
    )
    start, finish = (ast.literal_eval(log[i]) for i in (0, -1))
    require(
        start["event"] == "start"
        and finish["event"] == "finish"
        and start["name"] == name == finish["name"]
        and finish["rc"] == 0
        and finish["reason"] is None,
        "failed guard",
    )
    return start, finish


def timing_check(raw, start, finish, time_line, times):
    before, after = raw["clock"]
    require(all(type(v) is int and v > 0 for v in (before, after)), "invalid clock")
    t0, t1 = [int(datetime.fromisoformat(a["ts"]).timestamp()) for a in (start, finish)]
    require(t0 * 10**9 <= before < after < (t1 + 1) * 10**9, "outer clocks")
    seconds, user, system, rss, preemptions, yields = time_line.split()
    elapsed = float(seconds)
    require(
        (after - before) * 1e-9 <= elapsed + 0.02
        and elapsed <= finish["elapsed"] + 0.02,
        "worker clocks",
    )
    require(
        all(
            isfinite(v) and v >= 0
            for v in (float(user), float(system), int(preemptions), int(yields))
        )
        and int(rss) >= times["peak_kib"],
        "process counters",
    )
    # The measured subintervals exclude the independent replays, warmup and checks.
    measured = sum(raw["record"]["ns"]) + sum(
        times[k]
        for k in (
            "eager_ns",
            "compile_ns",
            "first_ns",
            "replace_ns",
            "after_replace_ns",
        )
    )
    require(measured <= after - before, "component clocks")
    times.update(
        process_rss_kib=int(rss),
        user_s=float(user),
        sys_s=float(system),
        wall_s=elapsed,
    )
    return before, after


def worker(files, fixture, unpack, line):
    (
        name,
        device,
        _,
        _,
        _,
        cmd,
        script,
        pool,
        profile,
        metric,
        n,
        rd,
        trial,
        source,
        arm,
        *parameters,
    ) = line.split()
    i = int(rd)
    require(
        device == "cpu"
        and cmd == "bash"
        and pool in ("1", "2")
        and arm in (trial, "F"),
        "launch",
    )
    case = f"{trial}-{profile}-{metric}-{n}-{pool}"
    if trial == "P":
        shape, draws, boot = parameters
        case += "-" + "-".join(parameters)
        stage, label = "axis", "combo-"
    else:
        require(not parameters, "extra parameters")
        shape, draws, boot = "fixed", "25", "1"
        stage, label = "draw", "cost-"
    prefix = f"run/{stage}-arm/{case}/{rd}{arm}"
    require(
        name
        == label
        + case
        + f"-{rd}{arm}"
        + ("-restart" if case == "S-fp64-rank-65537-2" and rd + arm == "1S" else ""),
        "guard label",
    )
    full = files[prefix + ".json"]
    timing = files[prefix + ".time"]
    obj = json.loads(full)
    require(
        obj["driver"] == SOURCES[script.removesuffix(".sh") + ".py"]
        and obj["harness"] == QUOTA,
        "driver identity",
    )
    require(obj["who"] == arm and obj["round"] == i, "order label")
    row = obj["record"]
    require(
        [row["source"], obj["tree"], row["wheel"], row["extension"]] == BUILDS[arm]
        and source == row["source"],
        "source and artifact identity",
    )
    d = f"run/clean/wheel-{source[:10]}"
    build = files[d + "/receipt"].splitlines()
    wh = build[2].split()[1]
    require(
        [build[0], build[1], build[2].split()[0], build[12]] == BUILDS[arm]
        and f"$WORK/{d}/{wh}" in files[d + "/compilation.log"]
        and all(
            f"$WORK/{d}/project/crates/gafime-{lib})" in files[d + "/compilation.log"]
            for lib in ("cpu", "gpu-sys", "orchestrator", "types", "py")
        ),
        "build receipt",
    )
    start, finish = launch(files, name, prefix, wh, full, timing)
    require(
        row["case"] == [profile, shape, metric, int(n), int(draws), int(boot)]
        and row["reverse"] is (i % 2 == 0)
        and row["cpu"] == [2, 3]
        and row["rayon"] == pool
        and row["cache_size"] == "1"
        and (row["python"], row["numpy"]) == ("3.15.3", "2.5.5")
        and len(row["ns"]) == 3,
        "settings",
    )
    # BLAS and Polars limits were preflighted inside the hash-bound
    # drivers. The raw axis records carry Rayon and the cache limit only.
    driver = files[script.removesuffix(".sh") + ".py"]
    require(
        "all(os.getenv(name)=='1' for name in "
        "('OPENBLAS_NUM_THREADS','POLARS_MAX_THREADS','GAFIME_V1_ANALYZE_CACHE_SIZE'))"
        in driver,
        "thread limits",
    )
    data, times = unpack(row)
    controls(fixture, row)
    clock = timing_check(obj, start, finish, timing, times)
    return case, arm, i, data, times, clock, row["pid"]


def verify(files, arms="SOCHP", *, inputs=False):
    # Only execute checked-out helpers. Archived launch scripts are inert data.
    q = HERE.parents[2] / "tests/release_measure/draw_quota.py"
    f = HERE.parent / "v1.1-unary-facts/replay.py"
    require(
        sha256(q.read_bytes()).hexdigest() == QUOTA
        and sha256(f.read_bytes()).hexdigest() == FACTS,
        "shared helpers",
    )
    unpack = runpy.run_path(str(q))["verifier"]()
    fixture = runpy.run_path(str(f))
    workers = defaultdict(list)
    used = set()
    intervals = []
    process_ids = set()
    for plan, trials in (
        ("target-resume", "SO"),
        ("spill-run", "C"),
        ("center-run", "H"),
        ("axis-run", "P"),
    ):
        if not set(trials) <= set(arms):
            continue
        name = plan.split("-")[0]
        for path in (
            f"ops/{plan}.plan",
            f"ops/{name}-study.py",
            f"ops/{name}-study.sh",
        ):
            require(sha(files[path]) == SOURCES[path], "measured plan or launcher")
            used.add(path)
        previous = 0
        for job in files[f"ops/{plan}.plan"].splitlines():
            case, arm, i, data, times, clock, pid = worker(files, fixture, unpack, job)
            require(case[0] in trials and previous < clock[0], "overlap or order")
            previous = clock[1]
            require(
                type(pid) is int and pid > 0 and pid not in process_ids,
                "process identity",
            )
            process_ids.add(pid)
            intervals.append(clock)
            used.add("run/" + job.split()[0] + ".log")
            for ext in ("json", "time"):
                stage = "axis" if case[0] == "P" else "draw"
                used.add(f"run/{stage}-arm/{case}/{i}{arm}.{ext}")
            for leaf in ("compilation.log", "receipt"):
                used.add("run/clean/wheel-" + BUILDS[arm][0][:10] + "/" + leaf)
            workers[case].append((arm, i, data, times, clock, pid))
    require(set(files) == used, "missing or extra files")
    intervals.sort()
    require(
        all(a[1] < b[0] for a, b in zip(intervals, intervals[1:])),
        "overlapping trials",
    )
    result = {}
    for case, group in sorted(workers.items()):
        require(len(group) == 8, "workers")
        pre = group[0][2]
        if inputs:
            check_inputs(fixture, pre)
        require(
            all(row[2] == pre for row in group),
            "changed work, results or null controls",
        )
        pairs = []
        for j in range(4):
            left, right = group[j * 2 : j * 2 + 2]
            seq = "F" + case[0] if j in (1, 2) else case[0] + "F"
            require(
                left[0] + right[0] == seq and left[1] == right[1] == j + 1,
                "counterbalance",
            )
            delay = (right[4][0] - left[4][1]) * 1e-9
            a, b = (left[3], right[3]) if left[0] == "F" else (right[3], left[3])
            pairs.append((a, b, delay))
        result[case] = pairs
    return result


def reservation(case, arm):
    """Predict cold capacity in the measured build. No execution counters."""
    # Split the label first, since both it and the shape can contain dashes.
    trial, profile, rest = case.split("-", 2)
    if rest.startswith("fixed-joint-"):
        label, rest = "fixed-joint", rest[len("fixed-joint-") :]
    else:
        label, rest = rest.split("-", 1)
    n, workers, *options = rest.split("-")
    batch = min(32, int(options[-2])) if trial == "P" else 25
    require(arm in ("F", trial) and trial in "SOPH", "policy")
    require(label in ("rank", "fixed-joint", "joint"), "metric")
    rank_bytes = 4 if profile == "fp32" else 8
    axis = int(n) * (rank_bytes + (label == "joint"))
    reserve = min(batch, int(workers) * (1 if arm in "OP" else 2))
    slots = 6 + int(arm in "SP" and label != "joint")
    space = 2**24 - 24 - reserve * axis
    count = max(0, min(slots, space // (axis + 80))) if batch >= 2 else 0
    table = (24 + count * (axis + 80)) if count else 0
    leases = min(batch, (2**24 - table) // axis)
    return {
        "columns": min(count, 6),
        "source": count > 6,
        "leases": leases,
        "charged_bytes": table + leases * axis,
    }


def summary(pairs, case=None):
    record = {}
    for metric in pairs[0][0]:
        left, right = zip(*[(a[metric], b[metric]) for a, b, _ in pairs])
        record[metric] = [
            median(left),
            median(right),
            median([x / y for x, y in zip(left, right, strict=True)])
            if min(right) > 0
            else None,
            sum(x > y for x, y in zip(left, right, strict=True)),
        ]
    record["gap_s"] = [d for _, _, d in pairs]
    # The compact-column control has a different entry layout and charge.
    if case and not case.startswith("C-"):
        record["model"] = {a: reservation(case, a) for a in ("F", case[0])}
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patch", choices=list("SOCHP"), help="write a measured source diff to stdout"
    )
    options = parser.parse_args()
    if options.patch:
        sys.stdout.buffer.write(variants()[options.patch]["patch"].encode("utf-8"))
    else:
        data = verify(load(), inputs=True)
        print(
            json.dumps(
                {k: summary(v, k) for k, v in data.items()}, allow_nan=False, indent=2
            )
        )
