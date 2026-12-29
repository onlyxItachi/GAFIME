"""Verify saved installed-wheel evidence. Does not execute or import archived programs."""

import argparse
import ast
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, islice
import json
import lzma
import os
from pathlib import Path
import re
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
PINS = {
    "raw.json.xz": "1f7a7b6f800b1afe6e0245a3bfb50569c19f895d771cd2fd368c771d529757e0",
    "runner.json.xz": "2a4766b402c428cf0bcc4ec14d4d8f8adea13b1e4f22866f4c6e7813ce32f5e9",
}
RUNS = {
    "labels42": "64483ef9e017ab36613cc49673538f69259cb6930a9cc58e6b48d3004072a084",
    "labels43": "de1427ab8ca63ca2e76abcac94213324dbffdeef9138b41de98ec8a9b762144c",
    "iteration44": "1cf0acf65312c3c5b76b06bb9161f766b14a19a66bc5b0756481553ba1883c76",
    "labels45": "14c5ddabff01c968be9070393ae66ae306b5a2fa0219cb757a946fd65be61e60",
    "iteration46": "837d8434a0081a1ae5e37659d0b975863d63e3cb55dbbe25fe3e68838d466fe6",
}
COMMITS = {
    "A": (
        "f50e5f745e5f81198edb868bb2167cfa60853f0b",
        "86882d3c03be508cd4b9e4ae961e215d2ca5ef88",
    ),
    "B": (
        "4626f0c63a11465e11ad84da43247fa1cb16e93d",
        "ee34f8a55761a8f5c7f511431e79f7c3a6dcefab",
    ),
    "C": (
        "a69182d56da4a857e2785057e2936f7d4cd7eaa2",
        "253a4613d3aba9b1b319bc3daf279b98470b78e1",
    ),
    "D": (
        "1013951710319059cbe6674f0baa1923a06e569d",
        "d5758227712201cba35c65814f4457e19e2fc433",
    ),
}
NATIVE = "c353effc7a006448a8dffd4c2cefa54a769fe3f72f99c4bc7199572356fb0ab4"
SCHEDULE = {
    2: "AB BA BA AB BA AB AB BA",
    3: "ABC BCA CAB CBA BAC ACB",
    4: "ABDC BCAD CDBA DACB DACB CDBA BCAD ABDC",
}
SCRIPTS = {
    "labels-live/" + s + ".py" for s in ("worker", "driver", "iteration", "four")
} | {"borrow-live/driver.py", "borrow-live/worker.py"}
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
    raw = codec.decompress(blob, max_length=8 << 20)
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
            require(m[key] == reference[key], "cross-study results")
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


def stats(rows, arms, case, phase, clock):
    values = {
        a: [median(q[clock] for q in r[a]["cases"][case]["ns"][phase]) for r in rows]
        for a in arms
    }
    paired = {}
    for a, b in combinations(arms, 2):
        pairs = list(zip(values[a], values[b], strict=True))
        paired[f"{a}_over_{b}"] = dict(
            median=median(x / y for x, y in pairs) if all(values[b]) else None,
            right_faster=sum(x > y for x, y in pairs),
            total=len(pairs),
        )
    return dict(median_ns={a: median(v) for a, v in values.items()}, paired=paired)


def validate_guards(tag, logs, expected):
    entries = []
    previous = None
    for key in sorted(logs):
        log = logs[key].splitlines()
        first, last = map(ast.literal_eval, (log[0], log[-1]))
        require(
            first["name"] == last["name"] == key.removesuffix(".log")
            and key.startswith(tag)
            and first["event"] == "start"
            and last["event"] == "finish"
            and last["rc"] == 0
            and last["reason"] is None,
            "guard status",
        )
        start, stop = [
            int(datetime.fromisoformat(t["ts"]).timestamp()) for t in (first, last)
        ]
        require(
            start <= stop
            and (previous is None or previous <= start)
            and last["mindisk"] >= first["soft"]
            and last["minram"] > first["mem"],
            "guard margins or ordering",
        )
        previous = stop
        for line in log[1:-1]:
            require(line == expected[len(entries)][0], "guard row")
            _, spawn, finish = expected[len(entries)]
            require(
                start * 10**9 <= spawn < finish < (stop + 1) * 10**9, "guard interval"
            )
            entries.append(line)
    require(len(entries) == len(expected), "missing guard")


def validate(raw, scripts):
    require(
        set(scripts) == SCRIPTS and all(isinstance(v, str) for v in scripts.values()),
        "runner list",
    )
    require({k.split("/")[0] for k in raw} == set(RUNS), "run list")
    script = {k: sha(v.encode()) for k, v in scripts.items()}
    runs = {}
    for tag, digest in RUNS.items():
        summary = raw[f"{tag}/summary.json"].encode()
        require(sha(summary) == digest, "summary digest")
        runs[tag] = parse(summary)
    small = delivery(runs["iteration44"]["proof"])
    tiny = runs["iteration44"]["proof"]["tiny"]
    warm(runs["labels42"]["proof"], small, tiny)
    identities = {}
    controls = None
    for tag, s in runs.items():
        consume = tag.startswith("iteration")
        baseline = "iteration44" if consume else "labels42"
        require(
            s["complete"] is True and s["proof"] == runs[baseline]["proof"],
            "cross-run proofs",
        )
        phases = ("direct", "batch") if consume else PHASES
        cases = tuple(SIZES) if consume else LABELS
        n = len(s["arms"])
        letters = "ABCD"[:n]
        orders = SCHEDULE[n].split()
        require(
            s["arms"] == {a: COMMITS[a][0] for a in letters}
            and tuple(s["arms"]) == tuple(letters),
            "source",
        )
        machine = s["common"]
        host = tuple(
            machine[k] for k in ("cpu", "cpus", "kernel", "python", "numpy", "env")
        )
        controls = controls or host
        require(
            host == controls
            and machine["cpus"] == [2]
            and machine["env"]
            == dict.fromkeys(
                (
                    "RAYON_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "POLARS_MAX_THREADS",
                ),
                "1",
            )
            and machine["python"].startswith("3.15.3 "),
            "host controls",
        )
        tools = dict(
            driver=script["labels-live/driver.py"],
            worker=script["labels-live/worker.py"],
            helpers={f: script["borrow-live/" + f] for f in ("worker.py", "driver.py")},
        )
        if consume:
            tools["iteration"] = script["labels-live/iteration.py"]
            require(machine["tools"] == tools, "iteration tools")
        else:
            if n == 4:
                tools["four"] = script["labels-live/four.py"]
            require(
                s["tools"] == tools
                and machine["runner"] == tools["worker"]
                and machine["helper"] == tools["helpers"]["worker.py"]
                and machine["backend"] == "core"
                and machine["precision"] == "mixed",
                "label tools",
            )
        group = {
            key.removeprefix(tag + "/"): value
            for key, value in raw.items()
            if key.startswith(tag + "/")
        }
        files = {f"{i}-{a}.json" for i in range(len(orders)) for a in letters}
        logs = {k: v for k, v in group.items() if k.endswith(".log")}
        require(
            set(s["files"]) == files
            and set(group) == files | set(logs) | {"summary.json"},
            "worker list",
        )
        rows = []
        expected = []
        last = 0
        seen = set()
        for i, order in enumerate(orders):
            rows.append({})
            order_cases = (
                (cases if i % 2 == 0 else cases[::-1])
                if consume
                else tuple(cases[(i + k) % 4] for k in (0, 1, 3, 2))
            )
            for a in order:
                key = f"{i}-{a}.json"
                src = group[key].encode()
                digest = sha(src)
                require(digest == s["files"][key], "worker checksum")
                w = parse(src)
                meta = w["launcher"]
                require(
                    w["arm"] == a
                    and w["pair"] == i
                    and w["common"] == machine
                    and meta["tag"] == tag
                    and meta["sequence"] == order
                    and (consume or meta["tools"] == tools),
                    "worker order or controls",
                )
                require(
                    last < w["spawn_ns"] < w["start_ns"] < w["end_ns"] < w["finish_ns"]
                    and w["pid"] not in seen
                    and w["peak_kib"] > 0,
                    "worker interval",
                )
                last = w["finish_ns"]
                seen.add(w["pid"])
                x = w["artifact"]
                r = meta["receipt"]
                require(
                    (x["source"], r["tree"]) == COMMITS[a]
                    and x["native"] == NATIVE
                    and r["snapshot_receipt"] is True
                    and set(x["modules"])
                    == {"gafime/reporting/report.py", "gafime/v1_adapter.py"}
                    and all(
                        re.fullmatch(r"[0-9a-f]{64}", d)
                        for d in (
                            *x["modules"].values(),
                            x["wheel"],
                            r["archive"],
                            r["receipt"],
                        )
                    ),
                    "source or artifact",
                )
                require(
                    identities.setdefault(a, (x, r)) == (x, r)
                    and r["tools"] == identities["A"][1]["tools"],
                    "artifact or compiler drift",
                )
                require(tuple(w["cases"]) == order_cases, "case order")
                for c, v in w["cases"].items():
                    require(
                        v["proof"] == s["proof"][c] and tuple(v["ns"]) == phases,
                        "result drift",
                    )
                    for samples in v["ns"].values():
                        require(
                            len(samples) == 6
                            and all(
                                type(t) is type(u) is int and t > 0 and u >= 0
                                for t, u in samples
                            ),
                            "raw samples",
                        )
                case, phase = ("large", "batch") if consume else ("limit5", "public")
                m = median(t for t, _ in w["cases"][case]["ns"][phase])
                expected.append(
                    (
                        f"{i} {a} {digest} {case}_{phase}_ns {m}",
                        w["spawn_ns"],
                        w["finish_ns"],
                    )
                )
                rows[i][a] = w
        validate_guards(tag, logs, expected)
        result = {
            c: {
                k: {p: stats(rows, letters, c, p, j) for p in phases}
                for j, k in enumerate(("wall", "process"))
            }
            for c in cases
        }
        require(result == s["comparison"], "reported statistics")
    require(
        len({x["wheel"] for x, r in identities.values()})
        == len(COMMITS)
        == len({tuple(sorted(x["modules"].items())) for x, r in identities.values()}),
        "distinct artifacts",
    )
    return runs, identities


def check_git(root, identities):
    env = dict(
        os.environ,
        GIT_NO_LAZY_FETCH="1",
        GIT_OPTIONAL_LOCKS="0",
        GIT_NO_REPLACE_OBJECTS="1",
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], env=env)

    for x, r in identities.values():
        source = x["source"]
        require(
            git("rev-parse", source + "^{tree}").decode().strip() == r["tree"],
            "tree mismatch",
        )
        for module, digest in x["modules"].items():
            require(
                sha(git("cat-file", "blob", source + ":python/" + module)) == digest,
                "tracked module",
            )


def display(runs):
    for tag, s in runs.items():
        arms = tuple(s["arms"])
        pairs = tuple(combinations(arms, 2))
        print(tag, "nanoseconds (worker medians), paired ratio right-faster/blocks")
        print(
            "case phase",
            *["wall_" + a for a in arms],
            *["process_" + a for a in arms],
            *[a + "/" + b for a, b in pairs],
        )
        for c, clocks in s["comparison"].items():
            for phase, data in clocks["wall"].items():
                print(
                    c,
                    phase,
                    *(data["median_ns"][a] for a in arms),
                    *(clocks["process"][phase]["median_ns"][a] for a in arms),
                    *(
                        f"{p['median']:.4f}({p['right_faster']}/{p['total']})"
                        for p in (data["paired"][a + "_over_" + b] for a, b in pairs)
                    ),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--git", type=Path, help="verify local trees and both measured Python files"
    )
    parser.add_argument(
        "--extract",
        type=Path,
        help="write only verified measurement scripts into a fresh directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit all validated summaries including process ratios",
    )
    args = parser.parse_args()
    scripts = read("runner.json.xz")
    runs, identities = validate(read("raw.json.xz"), scripts)
    if args.git:
        check_git(args.git, identities)
    if args.extract:
        args.extract.mkdir(mode=0o700)
        for key in sorted(SCRIPTS):
            path = args.extract / key
            path.parent.mkdir(mode=0o700, exist_ok=True)
            with path.open("xb") as file:
                file.write(scripts[key].encode())
    if args.json:
        print(compact(runs).decode())
    else:
        display(runs)


if __name__ == "__main__":
    main()
