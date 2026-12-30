"""Verify saved pb30a results offline without importing any archived code."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
from random import Random
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARCHIVES = {
    "raw.json.xz": "f2fd3fcb2949420a395d8264c4ac2157866c2b4192a7f04f5ebd4b0c03f0407f",
    "runner.json.xz": "4392b18d52243aeef5adf95fd4421dd7efaef99a1ff91f6a3516e0dd44fd8199",
}
ARMS = "599fcbda3f03219a488622a6086ef8c2658ed6106bd8c29f6259a876389598a3"
BINDING = "2ed1c8ecb8528114c77b4ecd65f817ff8294bfc926a5e3a04ec819f89c471507"
PROOFS = "3d1175ee713b9221ee22bda25c81e43459b37437f90c65d97497db62fa96021a"
PATCH = "f4ad493784dad5c2e220dda0088864833d9b2e9bc839f1f76a3b7a8daa89bc29"
MANIFEST = "278e7f21c98d9db4737c6c306b801749e5d88aae0b8b8bda3f3ed5f059019937"
SUMMARY = "b1f1d515f329a10b0e8b82353fec6476f00cd0133b700155005644731b9abbd7"
ORDERS = "AB BA AB BA XY BA AB BA AB YX AB BA".split()
MAIN = (
    "rank mi joint fallback fixed pearson rank-value mi-value "
    "fallback-fp32 fallback-fp64 draw0 draw1 unary screen33 prefix outside"
).split()
CLOCKS = "compile first warm update next close".split()
BOUNDS = {k: [k] for k in CLOCKS} | {
    "cold_components": ["compile", "first"],
    "replace_components": ["update", "next"],
}
AB = [2, 3, 5, 6, 7, 8, 10, 11]
AA = [4, 9]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(text):
    return sha256(text.encode()).hexdigest()


def packed(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n"


def parse(text):
    item = json.loads(text)
    require(packed(item) == text, "noncanonical JSON")
    return item


def archive(name):
    path = HERE / name
    require(not path.is_symlink() and path.stat().st_size < 256 * 1024, "archive size")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == ARCHIVES[name], "archive checksum")
    codec = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    text = codec.decompress(data, max_length=2 << 20)
    require(codec.eof and not codec.unused_data, "archive format")
    return json.loads(text)


def provenance(raw, runner):
    manifest = runner["MANIFEST.sha256"]
    require(
        digest(manifest) == MANIFEST and digest(runner["change.patch"]) == PATCH,
        "manifest or diff",
    )
    entries = {name: h for h, name in (line.split() for line in manifest.splitlines())}
    require(
        set(runner) == set(entries) | {"MANIFEST.sha256", "change.patch"},
        "runner inventory",
    )
    require(
        all(digest(runner[name]) == h for name, h in entries.items()), "measured source"
    )
    require(
        digest(raw["arms.json"]) == ARMS and digest(raw["binding.json"]) == BINDING,
        "identity checksums",
    )
    plan, spec, binding = map(
        parse, (runner["plan.json"], raw["arms.json"], raw["binding.json"])
    )
    require(
        spec["tag"] == "pb30a"
        and spec["seal"] == MANIFEST
        and binding["arms_sha256"] == ARMS,
        "arms",
    )
    require(
        all(entries["helpers/" + k] == v for k, v in plan["helpers"].items()),
        "helper sources",
    )
    a, b = [binding["wheels"][arm] for arm in "AB"]
    for arm, entry in binding["wheels"].items():
        require(
            [entry["artifact"]["source"], entry["receipt"]["tree"]]
            == spec["sources"][arm]
            and entry["receipt"]["snapshot_receipt"] is True,
            "source tree",
        )
    require(
        a["python_files"] == b["python_files"]
        and a["receipt"]["tools"] == b["receipt"]["tools"]
        and all(a["artifact"][k] != b["artifact"][k] for k in ("wheel", "native")),
        "wheel controls",
    )
    require(
        plan["version"] == "pb30-v1"
        and plan["cpu"] == 2
        and plan["warm_repeats"] == 3
        and plan["clocks"] == CLOCKS
        and plan["clocks_unit"] == ["wall_ns", "process_ns"]
        and list(plan["specs"])[:16] == MAIN
        and [p["cases"] for p in plan["phases"][:2]]
        == [MAIN, list(plan["specs"])[16:]],
        "plan",
    )
    lines = [f"pb30a {p['index']} {p['kind']} {p['order']}" for p in plan["phases"]]
    lines.insert(2, f"all 37 proof cases match before timing {PROOFS}")
    lines.append(f"summary_sha256 {SUMMARY}")
    lines.append(
        f"PASS pb30a 37 validations, 16 timed cases, 8 AB and 2 AA pairs {SUMMARY}"
    )
    require(raw["controller.log"].splitlines() == lines, "controller receipt")
    return plan, spec, binding


def check_git(repo, spec, patch):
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
            text=True,
        ).splitlines()

    commits = []
    for commit, tree in spec["sources"].values():
        commits.append(commit)
        require(git("rev-parse", "--verify", commit + "^{tree}") == [tree], "Git tree")
    require(
        git("rev-list", "--parents", "-n", "1", commits[1])
        == [commits[1] + " " + commits[0]],
        "direct parent",
    )
    require(
        git("diff", "--no-ext-diff", "--no-renames", "--name-only", *commits)
        == spec["diff"],
        "Git paths",
    )
    blobs = re.findall(r"^index ([0-9a-f]{40})\.\.([0-9a-f]{40}) ", patch, re.M)
    for name, ids in zip(spec["diff"], blobs, strict=True):
        require(
            git("rev-parse", *(c + ":" + name for c in commits)) == list(ids),
            "Git patch blobs",
        )


def check_seed(ids):
    for seed in range(63):
        rng = Random(seed)
        pool = list(range(128))
        rng.shuffle(pool)
        a, b = list(range(4)), list(range(4))
        Random(seed).shuffle(a)
        rng.shuffle(b)
        if pool[:6] == sorted(pool[:6]) and pool[0] * 127 >= 4096 - 128 and a == b:
            require(seed == 62 and pool[:6] == ids and a == [3, 2, 0, 1], "sparse seed")
            return
    raise ValueError("no matching seed")


def oracle(proof, plan):
    check_seed(plan["high_ids"])
    normalized, result = {}, {}
    for name, case in proof.items():
        spec = plan["specs"][name]
        metric, rows, width, draws, count = (
            spec[k] for k in ("metric", "n", "columns", "draws", "family")
        )
        metrics = plan["metrics"][metric]
        axis = (4 if spec["profile"] == "fp32" else 8) if "spearman" in metrics else 0
        labels = "mutual_info" in metrics and metric != "fixed"
        payload = rows * (axis + labels)
        unary = width + int(bool(axis) and not labels)
        available = 2**24 - 32 - min(draws, 32) * payload
        slots = min(
            width * (width - 1), max(0, min(4096, available // (payload + 80)) - unary)
        )
        if draws < 2 or not payload or spec["shape"] in ("unary", "missing"):
            slots = 0
        audit, observed = case["oracle"], case["proof"]
        require(
            observed["counters"]
            == ([draws * count, count, count] if draws else [0] * 3),
            name,
        )
        order = metric in ("rank", "mi", "joint", "duplicate")
        capacity = dict(
            stride=axis + labels,
            batch=min(draws, 32),
            source=unary - width,
            slots=slots,
            first_slot_margin=available - (unary + 1) * (payload + 80),
            order_only=order,
        )
        require(
            audit["capacity"] == capacity and len(audit["directed"]) == draws,
            "capacity",
        )
        require(
            bool(re.fullmatch("[a-f0-9]{64}", audit["trace"]))
            and (
                bool(re.fullmatch("[a-f0-9]{64}", audit["maxima"]))
                if draws
                else audit["maxima"] is None
            ),
            "oracle digests",
        )
        ids = plan["high_ids"] if name == "outside" else list(range(min(width, 6)))
        eligible, blocked, normalized[name] = [], 0, []
        for group in audit["directed"]:
            pairs = []
            for code in group:
                require(type(code) is int, "directed key")
                key = code if code >= 0 else ~code
                x, y = divmod(key, width - 1)
                y += y >= x
                require(x in ids and y in ids, "directed pool")
                pairs.append((ids.index(x), ids.index(y)))
                masked = spec["shape"] == "missing" or (
                    spec["shape"] == "overflow" and {x, y} == {0, 1}
                )
                require(masked == (code < 0), name)
                blocked += masked
                if not masked and key < slots:
                    eligible.append(key)
            require(
                len(pairs) == len({frozenset(p) for p in pairs}) == count - len(ids),
                name,
            )
            normalized[name].append(pairs)
        repeats = len(eligible) - len(set(eligible))
        expected = dict(
            draws=draws,
            pairs=draws * (count - len(ids)),
            families=len(
                {
                    frozenset(v for pair in group for v in pair)
                    for group in normalized[name]
                }
            ),
            blocked=blocked,
            admitted=len(eligible),
            distinct=len(set(eligible)),
            repeat=repeats,
            opportunities=repeats if order else 0,
            checked=count * len(metrics) if draws else 0,
        )
        require(all(audit[k] == v for k, v in expected.items()), "opportunities")
        if name in ("prefix", "screen33"):
            require(expected["families"] > 1 and repeats > 0, "adaptive families")
        hits = audit["hits"]
        require(
            len(hits) == (count if draws else 0)
            and all(
                len(r) == len(metrics)
                and all(type(h) is int and 0 <= h <= draws for h in r)
                for r in hits
            ),
            name,
        )
        # At these counts no corrected fraction is adjacent to the default 0.05 cut.
        decision = not draws or any(20 * (h + 1) <= draws + 1 for r in hits for h in r)
        require(decision is observed["original"]["decision"], "maxT decision")
        # On value schedules a complete product order can avoid finite
        # filtering in B. The earlier product bypass remains common to A and B.
        result[name] = {
            k: v for k, v in expected.items() if k not in {"draws", "families", "pairs"}
        }
        result[name]["membership_cap"] = repeats if payload and not order else 0
    low, high = [proof[k] for k in ("prefix", "outside")]
    require(
        normalized["prefix"] == normalized["outside"]
        and low["proof"]["inputs"] == high["proof"]["inputs"]
        and all(
            low["oracle"][k] == high["oracle"][k] for k in ("hits", "trace", "maxima")
        ),
        "matched IDs",
    )
    for state in ("original", "changed"):
        require(
            all(
                low["proof"][state][k] == high["proof"][state][k]
                for k in ("p", "projected", "decision")
            ),
            state,
        )
    dense = (
        "mi rank fallback fixed pearson rank-value mi-value draw0 draw1 unary".split()
    )
    require(
        all(
            proof[n]["proof"]["inputs"] == proof["joint"]["proof"]["inputs"]
            for n in dense
        ),
        "dense inputs",
    )
    require(
        sum(v["checked"] for v in result.values()) == 1149
        and result["last-slot"]["repeat"] == 24
        and not result["outside"]["admitted"]
        and [result[n]["membership_cap"] for n in MAIN]
        == [0, 0, 0, 345, 345, 0, 345, 345, 345, 345, 0, 0, 0, 168, 120, 0],
        "coverage",
    )
    return result


def collect(raw, plan, binding, summary):
    workers, proof, seen, processes, files = {}, {}, set(), [], {}
    previous = last = 0
    guards = summary["guards"]
    common = summary["common"]
    require(common["threads"] == plan["threads"], "threads")
    for i, (phase, order, g) in enumerate(
        zip(plan["phases"], ORDERS, guards, strict=True)
    ):
        require(
            (phase["index"], phase["order"], phase["kind"])
            == (i, order, "check" if i < 2 else "time"),
            "schedule",
        )
        if i >= 2:
            r = [0, 4, 0, 8, 12, 0, 4, 8, 8, 12][i - 2]
            require(phase["cases"] == MAIN[r:] + MAIN[:r], "rotation")
        a, z = g["start"], g["end"]
        begin, end = [int(datetime.fromisoformat(t["ts"]).timestamp()) for t in (a, z)]
        require(
            g["index"] == i
            and g["rc"] == 0
            and last <= begin <= end
            and 0 < g["elapsed"] <= 85
            and abs(end - begin - g["elapsed"]) < 1,
            "guard status",
        )
        require(
            a["free"] - 0.008 > a["soft"]
            and a["ram"] - 1.85 >= 3
            and float(a["psi"].split("=")[1]) < 2
            and g["minram"] > 1.85
            and g["mindisk"] >= a["soft"],
            "guard limits",
        )
        last = end
        for arm in order:
            name = f"{i:02}-{arm}.json"
            blob = raw["rows/" + name]
            files[name] = digest(blob)
            require(files[name] == summary["files"][name], "raw checksum")
            row = parse(blob)
            ident = row["identity"]
            pid = ident["pid"]
            wheel = binding["wheels"]["B" if arm == "B" else "A"]
            art = wheel["artifact"]
            py, _, np = wheel["receipt"]["tools"][-1].rsplit(" ", 2)
            expected = dict(
                source=art["source"],
                wheel=art["wheel"],
                extension=art["native"],
                runner=plan["helpers"]["time_draw_axes.py"],
                helper=plan["helpers"]["time_core_statistics.py"],
                cpu=[2],
                pid=pid,
                python=py.split()[0],
                numpy=np,
                rayon="1",
                cache_size="1",
            )
            require(
                row["phase"] == i and row["role"] == arm and row["binding"] == BINDING,
                "phase identity",
            )
            require(
                row["common"] == common
                and common["python"] == py
                and ident == expected,
                "worker identity",
            )
            require(type(pid) is int and pid > 0 and pid not in seen, "worker PID")
            seen.add(pid)
            spawn, start, stop, finish = (
                row[k] for k in ("spawn_ns", "start_ns", "end_ns", "finish_ns")
            )
            require(
                previous < spawn < start < stop < finish
                and begin * 10**9 <= spawn
                and finish < (end + 1) * 10**9
                and finish - spawn < 36 * 10**9,
                "worker chronology",
            )
            previous = finish
            require(type(row["peak_kib"]) is int and row["peak_kib"] > 0, "peak RSS")
            processes.append(
                dict(file=name, peak_kib=row["peak_kib"], elapsed_ns=finish - spawn)
            )
            require([c["name"] for c in row["cases"]] == phase["cases"], "case order")
            for c in row["cases"]:
                case = c["name"]
                if i < 2:
                    require(
                        packed(c) == packed(proof.setdefault(case, c))
                        and c["ns"] == {},
                        "validation agreement",
                    )
                else:
                    require(
                        c["oracle"] is None
                        and packed(c["proof"]) == packed(proof[case]["proof"]),
                        "timed proof",
                    )
                    require(list(c["ns"]) == CLOCKS, "interval labels")
                    for k, values in c["ns"].items():
                        require(
                            len(values) == (3 if k == "warm" else 1)
                            and all(
                                len(t) == 2 and all(type(x) is int and x > 0 for x in t)
                                for t in values
                            ),
                            "clock pairs",
                        )
            workers[i, arm] = row
        if i == 1:
            require(
                len(proof) == 37
                and set(proof) == set(plan["specs"])
                and digest(packed(proof)) == PROOFS,
                "pre-timing proof",
            )
    require(
        files == summary["files"]
        and set(raw)
        == {"arms.json", "binding.json", "summary.json", "controller.log"}
        | {"rows/" + n for n in files},
        "inventory",
    )
    require(
        processes == summary["processes"] and proof == summary["proof"],
        "processes or proof",
    )
    return workers, proof


def paired(table, name, clock, group, phases):
    left, right = group
    x, y = [[table[i, a, name, clock] for i in phases] for a in group]
    ratios = [a / b for a, b in zip(x, y)]
    return dict(
        median_ns={left: median(x), right: median(y)},
        paired=median(ratios),
        right_faster=sum(a > b for a, b in zip(x, y)),
        n=len(phases),
        ratios=ratios,
    )


def recompute(workers, archived, model):
    # Use only raw rows as inputs. Compare with the archived summary after derivation.
    table, resources, gaps = {}, {}, []
    for (i, arm), w in workers.items():
        if i < 2:
            continue
        total = [0, 0]
        for case in w["cases"]:
            raw = case["ns"]
            for sample in raw.values():
                for wall, cpu in sample:
                    total[0] += wall
                    total[1] += cpu
                    gaps.append(cpu - wall)
            for j, axis in enumerate(("wall", "process")):
                for key, parts in BOUNDS.items():
                    table[i, arm, case["name"], (axis, key)] = sum(
                        median(t[j] for t in raw[part]) for part in parts
                    )
        resources[f"{i:02}-{arm}"] = [
            w["peak_kib"],
            w["finish_ns"] - w["spawn_ns"],
            *total,
        ]
    require(len(gaps) == 2560, "sample coverage")
    result = {}
    for name in MAIN:
        result[name] = {}
        for axis in ("wall", "process"):
            cells = result[name][axis] = {}
            for k in BOUNDS:
                stats = {}
                for roles, part, phases in [
                    ("AB", "all", AB),
                    ("XY", "all", AA),
                    ("AB", "AB_order", [2, 6, 8, 10]),
                    ("AB", "BA_order", [3, 5, 7, 11]),
                ]:
                    x = paired(table, name, (axis, k), roles, phases)
                    if k in CLOCKS:
                        require(
                            x == archived["comparison"][roles][part][name][axis][k],
                            "comparison",
                        )
                    stats[roles if part == "all" else part] = x
                v = stats["AB"]["ratios"]
                loo = [median(v[:j] + v[j + 1 :]) for j in range(8)]
                diff = [
                    table[i, "B", name, (axis, k)] - table[i, "A", name, (axis, k)]
                    for i in AB
                ]
                cells[k] = stats["AB"] | dict(
                    paired_B_minus_A_ns=median(diff),
                    AB_order=stats["AB_order"]["paired"],
                    BA_order=stats["BA_order"]["paired"],
                    AA_ratios=stats["XY"]["ratios"],
                    loo=[min(loo), max(loo)],
                )
    contrast = {}
    for k in BOUNDS:
        low, high = [
            result[name]["wall"][k]["ratios"] for name in ("prefix", "outside")
        ]
        ratios = [a / b for a, b in zip(low, high)]
        contrast[k] = dict(ratios=ratios, median=median(ratios))
    measured = {
        arm: [resources[f"{i:02}-{arm}"][0] for i in (AB if arm in "AB" else AA)]
        for arm in "ABXY"
    }
    controls = [
        [result[n]["wall"]["warm"]["AA_ratios"][i] for n in MAIN] for i in range(2)
    ]
    return dict(
        summary=SUMMARY,
        process_shorter=sum(v < 0 for v in gaps),
        peak_kib_medians={arm: median(v) for arm, v in measured.items()},
        peak_kib_B_higher=sum(a < b for a, b in zip(measured["A"], measured["B"])),
        same_wheel_warm_wall=[[min(v), median(v), max(v)] for v in controls],
        prefix_over_outside=contrast,
        AB_phases=AB,
        AA_phases=AA,
        opportunity_model=model,
        comparisons=result,
        timed_worker_columns=[
            "peak_kib",
            "elapsed_ns",
            "sampled_wall_ns",
            "sampled_process_ns",
        ],
        workers=resources,
        clock_count=len(gaps),
        cpu_minus_wall_ns=[min(gaps), median(gaps), max(gaps)],
    )


def review(raw, runner, summary):
    plan, spec, binding = provenance(raw, runner)
    require(
        (spec, binding, plan) == tuple(summary[k] for k in ("spec", "binding", "plan")),
        "summary identities",
    )
    require(
        all(
            summary["common"][key] == digest(runner[keyfile])
            for key, keyfile in [("runner", "worker.py"), ("protocol", "protocol.py")]
        ),
        "worker files",
    )
    workers, proof = collect(raw, plan, binding, summary)
    return recompute(workers, summary, oracle(proof, plan))


def validate(raw, runner):
    require(digest(raw["summary.json"]) == SUMMARY, "summary checksum")
    summary = parse(raw["summary.json"])
    derived = review(raw, runner, summary)
    require(
        digest(packed(derived))
        == "16387f549dc27380abd93175642f8248e5932ca3cdfbf007b64516eba970d5fc",
        "independent result",
    )
    return summary, derived


def tables(summary, derived):
    lines = [
        "# Directed product membership results",
        "",
        "The first 16 cases also ran under timing. [Methods and limits](README.md)",
        "describe the metrics, controls and scope. Slots and repeats are modeled.",
        "Bypass is the earlier product shortcut in both arms. Membership is the",
        "upper bound for B on schedules requiring values. Neither measures hits.",
        "Checks count original maxT cells once across both arms.",
        "Signal gives the original and replacement decisions in that order.",
        "",
        "| Case | Profile | Rows | Columns | Family | Draws | Slots | Filtered pairs | Repeats | Bypass | Membership | Checks | Signal |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, s in summary["plan"]["specs"].items():
        c = summary["proof"][name]
        o = c["oracle"]
        signal = " / ".join(
            "yes" if c["proof"][k]["decision"] else "no"
            for k in ("original", "changed")
        )
        cells = [
            name,
            s["profile"],
            s["n"],
            s["columns"],
            s["family"],
            s["draws"],
            o["capacity"]["slots"],
            o["blocked"],
            o["repeat"],
            o["opportunities"],
            derived["opportunity_model"][name]["membership_cap"],
            o["checked"],
            signal,
        ]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    lines += [
        "",
        "## Matched public calls",
        "",
        "Times and paired B minus A differences are in µs. A/B above one favors B.",
        "The range covers all eight pair ratios. AB and BA split by run order.",
        "The final columns give the two X/Y ratios with the same A wheel, first",
        "in order XY and then YX. All comparisons precede display rounding.",
        "Planned cold and replacement sums combine two measured intervals",
        "within a worker, omitting intervening work.",
        "",
    ]
    for key in [
        "warm",
        "compile",
        "first",
        "update",
        "next",
        "close",
        "cold_components",
        "replace_components",
    ]:
        title = {
            "cold_components": "Compile + first",
            "replace_components": "Update + next",
        }.get(key, key.capitalize())
        for clock in ("wall", "process"):
            lines += [
                f"### {title} · {'wall' if clock == 'wall' else 'process CPU'}",
                "",
                "| Case | A µs | B µs | Δ µs | A/B | B wins | Range | AB | BA | X/Y · XY | X/Y · YX |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for name in MAIN:
                item = derived["comparisons"][name][clock][key]
                cells = [
                    name,
                    *(f"{item['median_ns'][arm] / 1000:,.3f}" for arm in "AB"),
                    f"{item['paired_B_minus_A_ns'] / 1000:+,.3f}",
                    f"{item['paired']:.4f}",
                    f"{item['right_faster']}/8",
                    f"{min(item['ratios']):.4f}–{max(item['ratios']):.4f}",
                    *(
                        f"{v:.4f}"
                        for v in (
                            item["AB_order"],
                            item["BA_order"],
                            *item["AA_ratios"],
                        )
                    ),
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    lines += [
        "## Worker totals",
        "",
        "Elapsed includes launch and proof work. The final two columns sum the",
        "individual timed calls. Phases 00 and 01 performed validation only.",
        "",
        "| Worker | Peak RSS KiB | Elapsed ms | Sampled wall ms | Sampled CPU ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for record in summary["processes"]:
        label = record["file"].removesuffix(".json")
        measured = derived["workers"].get(label)
        times = (
            " | ".join(f"{x / 1e6:.3f}" for x in measured[2:]) if measured else "— | —"
        )
        lines.append(
            f"| {label} | {record['peak_kib']:,} | {record['elapsed_ns'] / 1e6:.3f} | {times} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--git",
        type=Path,
        help="also verify local Git trees and changed blob identities",
    )
    parser.add_argument(
        "--extract", type=Path, help="write the validated files under a new directory"
    )
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument(
        "--json", action="store_true", help="return the original validated summary"
    )
    outputs.add_argument(
        "--derived",
        action="store_true",
        help="return independent analysis and sensitivity checks",
    )
    outputs.add_argument(
        "--tables", action="store_true", help="render the Markdown tables"
    )
    args = parser.parse_args()
    raw, runner = archive("raw.json.xz"), archive("runner.json.xz")
    summary, derived = validate(raw, runner)
    if args.git:
        check_git(args.git, summary["spec"], runner["change.patch"])
    content = tables(summary, derived)
    if not args.tables:
        require(content.encode() == (HERE / "RESULTS.md").read_bytes(), "table drift")
    if args.extract:
        args.extract.mkdir(mode=0o700)
        for folder, files in [("raw", raw), ("runner", runner)]:
            for name, data in files.items():
                path = args.extract / folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as handle:
                    handle.write(data.encode())
    if args.json or args.tables or args.derived:
        output = (
            raw["summary.json"]
            if args.json
            else content
            if args.tables
            else packed(derived)
        )
        sys.stdout.buffer.write(output.encode())
    else:
        print(
            "PASS pb30a | 37 validations | 1,149 maxT cells | 24 workers | 2,560 clock pairs | 768 comparisons"
        )
        if args.git:
            print("Verified both local Git trees and all four changed blob pairs.")


if __name__ == "__main__":
    main()
