"""Check recorded Core bootstrap outputs and work counts offline. Standard library only."""
from hashlib import sha256
import json
import lzma
from pathlib import Path
import runpy


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def native(data):
    probe = runpy.run_path(str(ROOT / "order82.py"))
    report = data["report"]
    require(report["runner_sha256"] == data["runners"]["order82.py"], "runner")
    require(report["probe_sha256"] == data["runners"]["order82.rs"], "Rust probe")
    require(report["count_order"] == list(probe["COUNTS"]), "counter order")
    tables = {}
    for arm, pin in probe["PINS"].items():
        info = report[arm]
        require((info["commit"], info["tree"]) == pin, arm)
        trace = data["native"][arm].encode("ascii")
        require(digest(trace) == info["trace_sha256"], arm)
        table, parallel = probe["check"](arm, trace)
        require(parallel == info["two_participant_cases"], (arm, "two participants"))
        for p in probe["PROFILES"]:
            for case in probe["CASES"]:
                require(info["counts"][p][case] == probe["expected"](arm, p, case),
                        (arm, p, case))
        tables[arm] = table
    require(tables["A"] == tables["B"] == tables["C"], "bootstrap summaries")
    values = [tables["A"][k] for k in sorted(tables["A"])]
    require(len(values) == report["matched_calls"] == 90, "typed cases")
    require(sum(map(len, values)) == report["matched_words"] == 1332, "typed results")
    require(digest(encode(values)) == report["result_sha256"], "summary digest")
    print("Matched 90 typed calls and 1,332 words across all three exports.")


def panel(profile, cases):
    shapes = {
        "short": (63, 3, 0), "two": (65, 2, 0), "ties": (64, 3, 0),
        "threshold": (127, 9, 0), "duplicates": (128, 5, 5), "multi": (128, 5, 5),
        "overflow": (128, 5, 5), "masked": (257, 5, 5),
        "wide0": (16387, 9, 0), "wide3": (16387, 9, 3),
    }
    require(set(cases) == set(shapes), profile)
    size = 4 if profile == "fp32" else 8
    observed = selected = permuted = words = draws = 0
    for name, c in cases.items():
        n, repeats, perms = shapes[name]
        require((c["shape"][0], c["repeats"], c["draws"]) == (n, repeats, perms), name)
        require(len(c["inputs"]) == 3 and len(set(c["inputs"])) == 3, name)
        metrics = c["metrics"]
        expected = {"duplicates": ["spearman"] * 2,
                    "multi": ["pearson", "spearman", "mutual_info", "r2"]}
        require(metrics == expected.get(name, ["spearman"]), name)
        for label in "ab":
            row = c[label]
            m = len(row["ids"])
            width = {"threshold": 1, "overflow": 15, "wide0": 92, "wide3": 92}.get(name, 5)
            require(row["rows"] == width and m == min(width, 50), name)
            require(len(set(row["ids"])) == m and row["varying"] > 0, name)
            count = row["permutation_rows"]
            require(count == (m if perms else 0), name)
            require(len(bytes.fromhex(row["stability"])) == 2 * m * size * len(metrics), name)
            require(len(bytes.fromhex(row["permutations"])) == count * size * len(metrics), name)
            if n <= 257:
                require(len(bytes.fromhex(c[label + "_reference"])) == 32, name)
                draws += repeats * m
            if name == "threshold" and label == "a":
                # The two stored stability words are the mean followed by the deviation.
                cut = bytes.fromhex(c["cut"])
                require(len(cut) == size and cut == bytes.fromhex(row["stability"])[size:], name)
            observed += width
            selected += m
            permuted += count
            words += (2 * m + count) * len(metrics)
        require(c["a"]["stability"] != c["b"]["stability"], name)
    for label in "ab":
        for key in ("observed", "ids", "stability"):
            require(cases["wide0"][label][key] == cases["wide3"][label][key], (label, key))
    return observed, selected, permuted, words, draws


def installed(data):
    wheels = data["wheels"]
    a, c = wheels["A"], wheels["C"]
    require((a["commit"], a["tree"]) == ("ec6a9e2e07cf8c29f45b8119953c21d050194ba5",
                                        "215458f261957282ff38e156bf417f030b640c09"), "wheel A")
    require(all(c[k] == data["report"]["C"][k] for k in ("commit", "tree")), "wheel C")
    require(a["wheel"] != c["wheel"] and a["native"] != c["native"], "artifacts")
    require(a["tools"] == c["tools"] and a["label"] == c["label"], "wheel environment")
    profiles = ["fp32", "mixed", "fp64"]
    env = None
    for wheel in (a, c):
        require(set(wheel["cells"]) == {p + str(t) for p in profiles for t in (1, 2)}, "grid")
    for p in profiles:
        reference = None
        for wheel in (a, c):
            for t in (1, 2):
                row = json.loads(wheel["cells"][p + str(t)])
                receipt, results = row["receipt"], row["results"]
                env = env or receipt["environment"]
                require(receipt["environment"] == env and receipt["rayon_request"] == t, p)
                require(receipt["runner"] == data["runners"]["boot79.py"], p)
                require(all(receipt[k] == wheel[k] for k in ("wheel", "native")), p)
                require(results["profile"] == p and results["part"] == "all", p)
                require(digest(encode(results)) == row["results_sha256"], p)
                reference = reference or results
                require(results == reference, p)
        print(p, "rows, stability, permutations, words, reference draws",
              panel(p, reference["cases"]))


ROOT = Path(__file__).resolve().parent
raw = (ROOT / "records.json.xz").read_bytes()
require(digest(raw) == "c9a78348145cf56341487bff5f7b2809093c9db11ef2acc876b4473687eda70f", "record digest")
packet = json.loads(lzma.decompress(raw))
for filename in ("boot79.py", "order82.py", "order82.rs"):
    require(digest((ROOT / filename).read_bytes()) == packet["runners"][filename], filename)
native(packet)
installed(packet)
