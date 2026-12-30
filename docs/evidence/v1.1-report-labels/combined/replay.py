"""Recompute combined installed Core timings offline. Never run archived code."""

import argparse
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, islice
import json
import lzma
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PINS = {
    "raw.json.xz": "f7e9f367166544360c1aad3d34743d682bb60fafcb3012a84c3336f36dfd2058",
    "runner.json.xz": "554637600fd75cfdbf60a8320efd71cbc8cd9b9e300a2127c51b8653047729a4",
}
SEAL = "88241d418740a9fd9430f835a0cf9d2042bea9763212727157bf856a99570585"
SUMMARY = "26dd58f591f94dbfd7a1ac046860a82b3e0f9fe71b5e726d1fe249245be2b486"
BINDING = "743f46d351065acff068bf58490bc4d257956e430446256d421457dbc3da95d3"
NATIVE = "bde9cb1271e0d764b6e514d94bdf352401cf7071f5b97f33070f6f935894d7bf"
MODULES = ("gafime/reporting/report.py", "gafime/v1_adapter.py")
ROLES = {"A": "A", "B": "B", "X": "A", "Y": "A"}
LANES = ("labels", "iteration", "uncap5", "limit5")
ORDERS = {"AB": "AB BA BA AB BA AB AB BA".split(), "XY": "XY YX YX XY".split()}
CLOCKS = ("wall", "process")
LIFE = (
    "cold_compile",
    "first",
    "warm",
    "update",
    "changed",
    "restore",
    "restored",
    "close",
)
THREADS = dict.fromkeys(
    (
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ),
    "1",
)
HIDDEN = dict.fromkeys(
    ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
)

# Result identities follow the earlier report-labels verifier.
LABELS = ("uncap0", "limit0", "uncap5", "limit5")
PHASES = ("native", "adapter", "top4", "subset4", "public", "held", "release")
SIZES = {"tiny": (32, 8, 32, 2, 60), "large": (512, 32, 5000, 5, 15968)}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def parse(text):
    obj = json.loads(text, object_pairs_hook=unique)
    compact(obj)  # also reject nonfinite floats
    return obj


def read(name):
    file = HERE / name
    require(
        file.is_file() and not file.is_symlink() and file.stat().st_size < 512 * 1024,
        "archive size",
    )
    blob = file.read_bytes()
    require(sha(blob) == PINS[name], "archive checksum")
    codec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    raw = codec.decompress(blob, max_length=2 << 20)
    require(
        codec.eof and not codec.unused_data,
        "truncated, oversized or concatenated archive",
    )
    return parse(raw)


@lru_cache(maxsize=4)
def label_digest(width):
    return sha(compact([f"f{i}" for i in range(width)]))


def delivery(proof):
    require(set(proof) == set(SIZES), "delivery cases")
    small = None
    for name, expected in SIZES.items():
        p = proof[name]
        width, k, cap, arity, count = expected
        require(
            tuple(p[x] for x in ("columns", "top", "cap", "arity", "count")) == expected
            and p["rows"] == 32
            and p["seed"] == 41
            and p["batch"] == 1024
            and p["finite_diagnostics"] is True,
            "delivery geometry",
        )
        retained = p["shortlist"]
        require(
            len(set(retained)) == len(retained) == k
            and all(type(x) is int and 0 <= x < width for x in retained),
            "selection",
        )
        combos = [[i] for i in range(width)]
        for n in range(2, arity + 1):
            combos.extend(map(list, islice(combinations(retained, n), cap)))
        require(
            len(combos) == count
            and sha(compact(combos)) == p["combos"]
            and p["names"] == label_digest(width),
            "descriptor order",
        )
        if name == "tiny":
            small = combos
    return small


def warm(proof, small, reference):
    require(set(proof) == set(LABELS), "report cases")
    names = [[f"interaction:{i}", c] for i, c in enumerate(small)]
    for name, p in proof.items():
        draws = int(name[-1])
        width = 65536 if name.startswith("limit") else 32
        c = p["config"]
        b = c["budget"]
        m = p["matched"]
        require(
            p["width"] == width
            and p["effective"] == 32
            and p["names"] == label_digest(width)
            and not p["warnings"],
            "physical labels",
        )
        require(
            c["permutation_tests"] == draws
            and c["num_repeats"] == 1
            and c["backend"] == "core"
            and c["precision"] == "mixed"
            and c["metric_names"] == ["pearson"]
            and c["random_seed"] == 41
            and c["significance_top_n"] == 4
            and c["permutation_p_threshold"] == 0.2,
            "analyze config",
        )
        require(
            b["max_feature_candidate"] == (None if width == 32 else 32)
            and b["max_comb_size"] == 2
            and b["max_combinations_per_k"] == 32
            and b["top_features_for_higher_k"] == 8
            and b["keep_in_vram"] is False,
            "candidate controls",
        )
        require(
            m["backend"]["selected_backend"] == "core"
            and m["backend"]["effective_precision"] == "mixed"
            and m["backend"]["result_dtype"] == "float64"
            and not m["stability"],
            "placement or profile",
        )
        for key in ("target", "scores", "features"):
            require(m[key] == reference[key], "cross-lane results")
        require(m["core"] == sha(compact([names, m["scores"]])), "observed identity")
        require(
            m["target"] == p["inputs"][1]
            and (m["features"] == p["inputs"][0]) == (width == 32),
            "input geometry",
        )
        require(
            m == proof[f"uncap{draws}"]["matched"]
            and m["rows"] == proof["uncap0"]["matched"]["rows"],
            "matched controls",
        )
        for ids in (m["top"], m["subset"]):
            require(
                len(set(ids)) == len(ids) == 4
                and all(0 <= i < len(small) for i in ids),
                "ranking",
            )
        actual = m["tested"]
        oracle = m["oracle"]
        require(
            m["decision"]["signal_detected"] is True
            and len(actual) == (4 if draws else 0),
            "decision",
        )
        if not draws:
            require(oracle is None, "unexpected permutation proof")
            continue
        require(
            len(oracle["maxima"]) == len(set(oracle["full_draws"])) == draws
            and 2 <= oracle["distinct_families"] <= draws
            and oracle["observed"] == m["core"]
            and oracle["signal"] is True,
            "adaptive draws",
        )
        tested = []
        for i, row in zip(m["top"], actual, strict=True):
            combo = small[i]
            pval = row["p_values"]["pearson"]
            require(
                [row["candidate_id"], row["combo"]] == names[i]
                and row["expression"] == "*".join(f"f{x}" for x in combo)
                and row["family"] == "interaction"
                and not row["params"],
                "tested identity",
            )
            require(
                pval in {k / (draws + 1) for k in range(1, draws + 2)}, "p-value lane"
            )
            tested.append([names[i], pval])
        require(
            tested == oracle["tested"]
            and min(x[1] for x in tested) <= 0.2
            and sha(compact([m["core"], tested, True])) == oracle["report"],
            "maxT receipt",
        )


def same(left, right, label):
    """Order-independent JSON comparison that preserves numeric and boolean types."""

    def canon(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    require(canon(left) == canon(right), label)


def rotated(seq, pair):
    return [seq[(k + pair) % 4] for k in (0, 1, 3, 2)]


def schedule():
    used = dict.fromkeys(ORDERS, 0)
    for index, group in enumerate(["AB", "XY", "AB"] * 4):
        pair = used[group]
        used[group] += 1
        yield dict(
            index=index,
            group=group,
            pair=pair,
            order=ORDERS[group][pair],
            lanes=rotated(LANES, pair),
        )


def provenance(runner, raw, receipt):
    manifest = runner["MANIFEST.sha256"]
    require(sha(manifest.encode()) == SEAL, "manifest")
    files = {
        name: digest
        for digest, name in (line.split() for line in manifest.splitlines())
    }
    for name, digest in files.items():
        require(sha(runner[name].encode()) == digest, "harness file")
    plan = parse(runner["plan.json"])
    same(plan, receipt["plan"], "plan")
    same(plan["phases"], list(schedule()), "schedule")
    same(plan["roles"], ROLES, "controls")
    for name, digest in files.items():
        if name.startswith("helpers/"):
            require(
                plan["ops"][name.removeprefix("helpers/")] == digest, "helper identity"
            )
    require(sha(raw["binding.json"].encode()) == BINDING, "binding checksum")
    binding = parse(raw["binding.json"])
    same(binding, receipt["binding"], "binding")
    require(
        binding["tag"] == "labels30a"
        and binding["seal"] == SEAL
        and binding["common_files"] == 25,
        "study identity",
    )
    names = set(files) | {"MANIFEST.sha256"}
    for arm, item in binding["arms"].items():
        art, rec = item["artifact"], item["receipt"]
        same(
            plan["sources"][arm],
            dict(commit=art["source"], tree=rec["tree"]),
            "commit and tree",
        )
        require(
            art["native"] == NATIVE and rec["snapshot_receipt"] is True,
            "native or snapshot",
        )
        require(set(art["modules"]) == set(MODULES), "tracked Python modules")
        for module, digest in art["modules"].items():
            name = f"source/{arm}/python/{module}"
            names.add(name)
            require(sha(runner[name].encode()) == digest, "module bytes")
    require(set(runner) == names, "extra source")
    a, b = (binding["arms"][arm] for arm in "AB")
    require(a["receipt"]["tools"] == b["receipt"]["tools"], "toolchain")
    a, b = a["artifact"], b["artifact"]
    require(
        a["wheel"] != b["wheel"]
        and all(a["modules"][k] != b["modules"][k] for k in MODULES),
        "wheel contrast",
    )
    return binding, plan


def check_git(repo, binding):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, *args],
            env={
                **os.environ,
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_ALLOW_PROTOCOL": "",
            },
            timeout=10,
        )

    for item in binding["arms"].values():
        art = item["artifact"]
        commit = art["source"]
        require(
            git("rev-parse", "--verify", commit + "^{tree}").decode().strip()
            == item["receipt"]["tree"],
            "Git tree",
        )
        for module, digest in art["modules"].items():
            require(
                sha(git("cat-file", "blob", commit + ":python/" + module)) == digest,
                "Git module",
            )


def crosscheck(ref):
    first = ref["labels"]["common"]
    for entry in ref.values():
        require(
            all(
                entry["common"][k] == first[k]
                for k in ("python", "numpy", "cpus", "kernel")
            ),
            "runtime drift",
        )
    require(first["cpu"] == ref["iteration"]["common"]["cpu"], "processor")
    reads = ref["iteration"]["proof"]
    labels = ref["labels"]["proof"]
    warm(labels, delivery(reads), reads["tiny"])
    order = list(range(8))
    random.Random(41).shuffle(order)
    expected = sha(compact([list(range(32)), order]))
    baseline = ref["uncap5"]["proof"]
    for lane, width in (("uncap5", 32), ("limit5", 65536)):
        life = ref[lane]["proof"]
        dims = tuple(
            life[k]
            for k in (
                "columns",
                "rows",
                "effective",
                "cap",
                "top",
                "candidates",
                "draws",
            )
        )
        require(
            dims == (width, 32, 32, 32, 8, 60, 5) and life["schedule"] == expected,
            "lifecycle geometry",
        )
        require(
            life["inputs"][:2] == labels[lane]["inputs"]
            and life["original"] == labels[lane]["matched"]["oracle"],
            "cross-lane full draws",
        )
        require(
            len(life["inputs"]) == 3
            and life["inputs"][1:] == baseline["inputs"][1:]
            and life["alternate"] == baseline["alternate"],
            "target controls",
        )
        alt = life["alternate"]
        require(
            len(alt["tested"]) == 4
            and len(alt["full_draws"]) == len(alt["maxima"]) == 5
            and alt["distinct_families"] >= 2,
            "alternate draws",
        )
        require(
            alt["report"] != life["original"]["report"]
            and sha(compact([alt["observed"], alt["tested"], alt["signal"]]))
            == alt["report"],
            "alternate report",
        )


def guard_bounds(guard, index, previous):
    start, end = guard["start"], guard["finish"]
    require(
        guard["index"] == index
        and guard["rc"] == 0
        and re.fullmatch("[0-9a-f]{64}", guard["digest"]),
        "guard identity",
    )
    require(
        start["free"] - 0.008 > start["soft"]
        and start["ram"] - 1.85 >= 3
        and float(start["psi"].split("=")[1]) < 2,
        "guard admission",
    )
    require(
        guard["minram"] > 1.85
        and guard["mindisk"] >= start["soft"]
        and 0 < guard["elapsed"] <= 85,
        "guard resources",
    )
    lo, hi = [int(datetime.fromisoformat(t["ts"]).timestamp()) for t in (start, end)]
    require(
        previous <= lo <= hi and abs(hi - lo - guard["elapsed"]) < 1, "guard chronology"
    )
    return lo, hi


def worker(row, phase, lane, role, binding, ops):
    arm = binding["arms"][ROLES[role]]
    pair = phase["pair"]
    require(row["arm"] == role and row["pair"] == pair, "worker identity")
    launcher = dict(
        seal=SEAL,
        tag=binding["tag"],
        phase=phase["index"],
        lane=lane,
        sequence=phase["order"],
        receipt=arm["receipt"],
    )
    same(row["launcher"], launcher, "launcher")
    life = lane not in ("labels", "iteration")
    art = dict(arm["artifact"])
    if life:
        del art["modules"]
    same(row["artifact"], art, "installed artifact")
    c = row["common"]
    py, _, numpy = arm["receipt"]["tools"][-1].rsplit(" ", 2)
    require(
        c["python"] == py and c["numpy"] == numpy and c["cpus"] == [2], "worker runtime"
    )
    same(c["env"], THREADS | HIDDEN if life else THREADS, "worker environment")
    if lane != "iteration":
        require((c["backend"], c["precision"]) == ("core", "mixed"), "backend")
    if lane == "labels":
        require(
            c["runner"] == ops["labels-live/worker.py"]
            and c["helper"] == ops["borrow-live/worker.py"],
            "report worker",
        )
        cases, steps = rotated(LABELS, pair), PHASES
    elif lane == "iteration":
        tools = dict(
            helpers={k: ops["borrow-live/" + k] for k in ("driver.py", "worker.py")}
        )
        tools.update(
            {k: ops[f"labels-live/{k}.py"] for k in ("driver", "worker", "iteration")}
        )
        same(c["tools"], tools, "read worker")
        cases, steps = list(SIZES)[:: (-1 if pair % 2 else 1)], ("direct", "batch")
    else:
        require(
            c["runner"] == ops["borrow-live/worker.py"]
            and c["case"] == lane
            and c["payload"] is c["payload_source"] is None
            and c["seed"] == 41
            and c["tested"] == 4,
            "lifecycle identity",
        )
        cases, steps = [None], LIFE
    peaks = ("through_close_peak_kib", "process_peak_kib") if life else ("peak_kib",)
    require(
        all(type(row[k]) is int and row[k] > 0 for k in peaks)
        and row[peaks[0]] <= row[peaks[-1]],
        "peak RSS",
    )
    data = {None: row} if life else row["cases"]
    require(list(data) == cases, "case order")
    proof = row["proof"] if life else {k: v["proof"] for k, v in data.items()}
    readings = {}
    count = 0
    for case, item in data.items():
        require(tuple(item["ns"]) == steps, "operations")
        for step, samples in item["ns"].items():
            size = (3 if step == "warm" else 1) if life else 6
            require(len(samples) == size, "sample count")
            require(
                all(
                    len(s) == 2 and all(type(t) is int and t > 0 for t in s)
                    for s in samples
                ),
                "clock pair",
            )
            count += size
            for i, clock in enumerate(CLOCKS):
                readings[(lane, case, clock, step)] = median(s[i] for s in samples)
    return dict(common=c, proof=proof), readings, {k: row[k] for k in peaks}, count


def paired(by_role, group, order=None):
    left, right = group
    matches = [
        (by_role[left, i], by_role[right, i])
        for i, o in enumerate(ORDERS[group])
        if order is None or o == order
    ]
    values = {r: median(pair[i] for pair in matches) for i, r in enumerate(group)}
    ratios = [a / b for a, b in matches]
    return values, ratios, sum(a > b for a, b in matches)


def statistics(samples, peaks):
    output = {}
    for group in ORDERS:
        output[group] = {}
        for lane in LANES:
            result = {}
            for order in (None, group, group[::-1]):
                scope = {}
                for (name, case, clock, step), by_role in samples.items():
                    if name != lane:
                        continue
                    values, ratios, wins = paired(by_role, group, order)
                    target = scope if case is None else scope.setdefault(case, {})
                    field, key = (
                        ("ratios", "faster_b")
                        if case is None
                        else ("paired", "right_faster")
                    )
                    record = {"median": median(ratios), key: wins, "total": len(ratios)}
                    target.setdefault(clock, {})[step] = {
                        "median_ns": values,
                        field: {"_over_".join(group): record},
                    }
                result["all" if order is None else order + "_order"] = scope
            rss = {}
            for (name, kind), entries in peaks.items():
                if lane == name:
                    rss[kind] = {}
                    for role in group:
                        values = [entries[role, i] for i in range(len(ORDERS[group]))]
                        rss[kind][role] = dict(
                            median=median(values), maximum=max(values)
                        )
            result["rss_kib"] = rss
            output[group][lane] = result
    return output


def review(raw, runner, receipt):
    """Check the semantic layer independently of the outer summary checksum."""
    binding, plan = provenance(runner, raw, receipt)
    require(
        set(raw)
        == {"summary.json", "binding.json"}
        | {"rows/" + name for name in receipt["files"]},
        "raw inventory",
    )
    require(
        len(receipt["files"]) == receipt["workers"] == 96
        and len(receipt["guards"]) == 12,
        "completeness",
    )
    samples, peaks, refs = {}, {}, {}
    pids = set()
    stop = finish = intervals = 0
    for phase, g in zip(plan["phases"], receipt["guards"], strict=True):
        idx, pair = phase["index"], phase["pair"]
        start, stop = guard_bounds(g, idx, stop)
        for lane in phase["lanes"]:
            for role in phase["order"]:
                name = f"{idx:02d}-{lane}-{role}.json"
                blob = raw["rows/" + name].encode()
                require(sha(blob) == receipt["files"][name], "worker checksum")
                row = parse(blob)
                require(compact(row) + b"\n" == blob, "worker encoding")
                pid = row["pid"]
                require(
                    type(pid) is int and pid > 0 and pid not in pids, "process identity"
                )
                pids.add(pid)
                require(
                    finish
                    < row["spawn_ns"]
                    < row["start_ns"]
                    < row["end_ns"]
                    < row["finish_ns"],
                    "worker chronology",
                )
                finish = row["finish_ns"]
                require(
                    start * 10**9 <= row["spawn_ns"] < finish < (stop + 1) * 10**9,
                    "outside guard",
                )
                ref, readings, rss, count = worker(
                    row, phase, lane, role, binding, plan["ops"]
                )
                same(refs.setdefault(lane, ref), ref, "lane result drift")
                intervals += count
                for key, value in readings.items():
                    samples.setdefault(key, {})[role, pair] = value
                for key, value in rss.items():
                    peaks.setdefault((lane, key), {})[role, pair] = value
    require(
        len(pids) == 96 and len(samples) == 96 and intervals == 5088,
        "interval coverage",
    )
    same(refs, receipt["reference"], "reference")
    crosscheck(refs)
    same(statistics(samples, peaks), receipt["comparison"], "recomputed summaries")
    return samples


def validate(raw, runner):
    blob = raw["summary.json"].encode()
    require(sha(blob) == SUMMARY, "summary checksum")
    receipt = parse(blob)
    samples = review(raw, runner, receipt)
    return receipt, samples


def table_row(case, step, by_role):
    cells = [case, step]
    for group in ORDERS:
        values, ratios, wins = paired(by_role, group)
        split = [median(paired(by_role, group, o)[1]) for o in (group, group[::-1])]
        if group == "AB":
            cells.extend(f"{values[r] / 1000:,.3f}" for r in group)
        cells += [
            f"{median(ratios):.3f}",
            f"{wins}/{len(ratios)}",
            f"{min(ratios):.3f}–{max(ratios):.3f}",
            f"{split[0]:.3f} / {split[1]:.3f}",
        ]
    return "| " + " | ".join(cells) + " |"


def tables(samples, receipt):
    lines = [
        "# Combined installed Core results",
        "",
        "All 48 recorded endpoints. Arm times are medians of worker medians in µs,",
        "rounded for display. Paired columns use medians of within-pair ratios.",
        "Counts give strict wins by the second label. Ranges show the smallest",
        "and largest pair ratios. AB / BA and XY / YX split by execution order.",
        "Both X and Y ran the A wheel. Raw clocks are nanoseconds.",
        "See [workloads and scope](README.md) for each timing boundary.",
        "",
    ]
    header = [
        "| Case | Call | A µs | B µs | A/B | B wins | Range A/B | AB / BA | X/Y | Y wins | Range X/Y | XY / YX |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lanes = {
        "labels": "Warm reporting",
        "iteration": "Full reads",
        "uncap5": "32-column lifecycle",
        "limit5": "65,536-column lifecycle",
    }
    for clock, name in (("wall", "Wall time"), ("process", "Process CPU time")):
        lines += ["## " + name, ""]
        for lane, title in lanes.items():
            lines += ["### " + title + " · " + clock, "", *header]
            for (key, case, c, step), values in samples.items():
                if key == lane and c == clock:
                    lines.append(table_row(case or lane, step, values))
            lines.append("")
    lines += [
        "## Exploratory two-call sum",
        "",
        "Per-worker wide cold compile plus first analysis, added before pairing.",
        "These are separate intervals with untimed work between them. This derived",
        "quantity was outside the frozen plan and excludes process startup.",
        "",
        *header,
    ]
    for clock in CLOCKS:
        cold, first = [
            samples["limit5", None, clock, k] for k in ("cold_compile", "first")
        ]
        lines.append(
            table_row("limit5", clock, {k: v + first[k] for k, v in cold.items()})
        )
    lines += [
        "",
        "## Process high-water marks",
        "",
        "All values in KiB, shown as median / maximum by role.",
        "",
        "| Lane | Peak field | A | B | X | Y |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for lane in LANES:
        rss = [receipt["comparison"][g][lane]["rss_kib"] for g in ORDERS]
        for kind in rss[0]:
            cells = [lane, kind]
            for group, record in zip(ORDERS, rss, strict=True):
                for role in group:
                    r = record[kind][role]
                    cells.append(f"{r['median']:,g} / {r['maximum']:,}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def extract(root, raw, runner):
    """The complete inventories were checked before entry. Require a new directory."""
    root.mkdir(mode=0o700)
    for group, archive in (("runner", runner), ("raw", raw)):
        for name, body in archive.items():
            path = root / group / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as handle:
                handle.write(body.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--git", type=Path, help="also check local commit trees and Python blobs"
    )
    parser.add_argument(
        "--extract", type=Path, help="write exact file texts below a new directory"
    )
    out = parser.add_mutually_exclusive_group()
    out.add_argument(
        "--json", action="store_true", help="print the validated original summary"
    )
    out.add_argument(
        "--tables", action="store_true", help="emit Markdown from primary records"
    )
    args = parser.parse_args()
    raw, runner = read("raw.json.xz"), read("runner.json.xz")
    receipt, samples = validate(raw, runner)
    if args.git is not None:
        check_git(args.git, receipt["binding"])
    content = tables(samples, receipt).encode()
    if not args.tables:
        require(content == (HERE / "RESULTS.md").read_bytes(), "table drift")
    if args.extract is not None:
        extract(args.extract, raw, runner)
    if args.json:
        sys.stdout.buffer.write(raw["summary.json"].encode())
    elif args.tables:
        sys.stdout.buffer.write(content)
    else:
        print(
            "PASS labels30a | 12 phases | 96 workers | 5,088 clock pairs | 576 endpoint comparisons | RSS and tables"
        )
        if args.git:
            print("Checked both local trees and all four Python source blobs.")


if __name__ == "__main__":
    main()
