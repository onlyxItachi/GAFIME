"""Verify the masked MI96 receipts and optionally compare a new client transcript."""

import argparse
from datetime import datetime, timedelta
import gzip
import hashlib
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MANIFEST = "aa1e9f2421c1a42415271b7249c225500366d95e55eacfd102d963af31e91fe2"
MAIN = "mask96g1"
HISTORY = ("f96p4", "hf96g1", "exc29a")
EARLIER = "e2f861ab53633b5b08c43a54c4f6c7c0de9d697b"
EARLIER_TREE = "a53e5e68d8268aa0f4eff22447c3f8660e24b530"


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bounded(path, limit=128 * 1024):
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "file type or size",
    )
    with path.open("rb") as source:
        raw = source.read(limit + 1)
    need(0 < len(raw) <= limit, "read bound")
    return raw


def pinned(name, expected):
    data = bounded(ROOT / name)
    need(sha(data) == expected, "checksum " + name)
    return data


META = json.loads(pinned("manifest.json", MANIFEST))
SOURCES = {k: pinned(k, v) for k, v in META["inputs"].items()}
BUILDS = json.loads(SOURCES["source/pins.json"])


class FrozenInput(SourceFileLoader):
    """Compile only the captured bytes that were checked above, ignoring bytecode caches."""

    def get_code(self, fullname):
        return self.source_to_code(SOURCES["source/" + fullname + ".py.txt"], self.path)


def recorded_checks():
    # The original protocol imports the two mathematical helpers by name.
    # Temporarily bind them to the checked sources. Never invoke the driver.
    saved = {name: sys.modules.get(name) for name in ("legacy", "oracle")}
    try:
        modules = {}
        for name in ("legacy", "oracle", "protocol", "provenance"):
            loader = FrozenInput(name, str(ROOT / "source" / (name + ".py.txt")))
            module = module_from_spec(spec_from_loader(name, loader))
            loader.exec_module(module)
            if name in saved:
                sys.modules[name] = module
            modules[name] = module
        return modules["protocol"], modules["provenance"]
    finally:
        for name, obj in saved.items():
            if obj is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = obj


p, r = recorded_checks()
f, o = p.f, p.o


def receipt(tag):
    name = tag + ".json.gz"
    record = META if tag == MAIN else META["prior"][name]
    raw = pinned(name if tag == MAIN else "prior/" + name, record["gzip"])
    # The compressed input is checksum-locked before decompression.
    data = gzip.decompress(raw)
    value = json.loads(data)
    need(sha(data) == record["json"] and f.encoded(value) == data, "canonical bytes")
    need(
        (value["tag"], value["source"], value["tree"])
        == (tag, record["source"], record["tree"]),
        "record identity",
    )
    return value


def read():
    return receipt(MAIN), tuple(receipt(name) for name in HISTORY)


def guards(doc, prior):
    for item in (doc, *prior):
        tag = item["tag"]
        g = META["guards"][tag + "-gate"]
        start, end = map(datetime.fromisoformat, g["utc"])
        clients = [0, 0] if tag == MAIN else [1, 1]
        need(
            g["rc"] == 0
            and g["compute_clients"] == clients
            and start
            <= datetime.fromisoformat(item["utc"])
            < end + timedelta(seconds=1),
            "gate context",
        )
    readback = META["guards"][MAIN + "-read"]
    need(
        readback["rc"] == 0
        and readback["compute_clients"] == [0, 0]
        and readback["utc"][0] >= META["guards"][MAIN + "-gate"]["utc"][1],
        "readback context",
    )


def historical(prior):
    cu, hip, ex = prior
    for record in prior:
        need(
            (record["source"], record["tree"]) == (EARLIER, EARLIER_TREE),
            "prior revision",
        )
        need(
            f.hashobj(record) == META["prior"][record["tag"] + ".json.gz"]["json"],
            "prior bytes",
        )
    need(cu["plan"] == hip["plan"][:47] and len(hip["plan"]) == 56, "overlap")
    need(
        ex["builds"]["rocm"] == hip["builds"] and ex["builds"]["cuda"] == cu["pins"],
        "prior builds",
    )
    need(
        ex["inputs"]["prior"]["hf96g1.json.gz"]
        == META["prior"]["hf96g1.json.gz"]["gzip"],
        "historical reference",
    )
    for record in (cu, hip, *ex["results"].values()):
        need(
            set(record["observed"].values()) == {f.hashobj(record["proof"])},
            "prior arm digest",
        )
    for backend in ("cuda", "rocm"):
        f.verify_exchange(backend, ex["results"][backend]["proof"], hip["proof"])


def provenance(doc, prior):
    need(
        (doc["source"], doc["tree"], doc["schema"], doc["tag"])
        == (r.HEAD, r.TREE, "residue-abi-v1", MAIN),
        "source",
    )
    need(
        doc["inputs"]["controller"] == r.SUPPORT
        and doc["inputs"]["prior"] == r.PREVIOUS,
        "controller records",
    )
    for name, digest in r.PREVIOUS.items():
        need(META["prior"][Path(name).name]["gzip"] == digest, "prior digest")
    local = doc["inputs"]["local"]
    need(len(local) == len(SOURCES), "input coverage")
    for name, digest in local.items():
        filename = "source/" + Path(name).name + ("" if name == "pins.json" else ".txt")
        need(sha(SOURCES[filename]) == digest, "collector input")
    host = {
        Path(name).name: pin for name, pin in local.items() if name.startswith("host/")
    }
    host.update({k: doc["code"]["src/common/" + k]["sha256"] for k in r.HEADERS})
    need(
        host == doc["host"]["sources"]
        and doc["host"]["flags"] == prior[1]["host"]["flags"]
        and doc["host"]["compiler"] == prior[1]["host"]["compiler"],
        "client",
    )
    r.check(doc)
    need(
        doc["builds"] == BUILDS["builds"] and doc["code"] == BUILDS["code"],
        "frozen builds",
    )
    need(set(doc["results"]) == set(r.ARMS) and len(doc["context"]) == 3, "two devices")
    need(doc["plan"] == p.case_plan(prior[1]), "workload")


def host_geometry(doc):
    model = o.design()
    need(model["proposed_walk"] == doc["design"]["proposed_walk"], "symbolic walk")
    recorded = doc["design"]["host_diagnostic_only"]
    now = model["host_diagnostic_only"]
    # A different host libm may change a diagnostic's low bits. Neither
    # snapshot is the oracle for an inclusive device comparison.
    for name, words in recorded.items():
        expected = o.reference(o.matrix(o.NAMES.index(name) + 41))
        for backend in r.ARMS:
            vals = f.values([words[backend], now[name][backend]], 2)
            need(all(abs(v - expected) <= 2e-13 for v in vals), "diagnostic scale")
    return recorded == now


def coverage(plan, proof):
    errors = []
    counts = dict(
        observed_words=0,
        three_draw_words=0,
        three_draw_maxima=0,
        three_draw_p_words=0,
        long_draw_words=0,
        long_p_words=0,
        reject_commands=0,
    )
    for name, (cfg, _), _ in plan:
        m = cfg[6]
        for item in proof[name]:
            if item is True:
                counts["reject_commands"] += 1
            elif isinstance(item, list):
                for trial in item:
                    counts["long_draw_words"] += len(trial["draws"])
                    counts["long_p_words"] += len(trial["eager"]) + len(
                        trial["graph_requested"]
                    )
            elif "trials" in item:
                for trial in item["trials"]:
                    counts["three_draw_words"] += len(trial["draws"])
                    counts["three_draw_maxima"] += len(trial["max"])
                    counts["three_draw_p_words"] += len(trial["p"])
            else:
                counts["observed_words"] += len(item["score"])
                for j, *_, ref in item["hist"]:
                    native, scalar = f.values(
                        [item["score"][j * m + int(m == 4)], ref], 2
                    )
                    errors.append(abs(native - scalar))
    need(len(errors) == 802 and max(errors) <= 2e-13, "scalar checks")
    return {**counts, "max_abs": max(errors)}


def verify(doc, prior):
    historical(prior)
    guards(doc, prior)
    provenance(doc, prior)
    same = host_geometry(doc)
    report = {}
    for dev, result in doc["results"].items():
        need(result["hw"] == prior[2]["results"][dev]["hw"], "device properties")
        need(
            result["observed"]
            == dict.fromkeys(r.ARMS[dev], f.hashobj(result["proof"])),
            "per-arm agreement",
        )
        summary = p.check_proof(dev, result["proof"], prior)
        need(
            (summary["cases"], summary["prefixes"], summary["draw_words"])
            == (94, 396, 2846),
            "case coverage",
        )
        report[dev] = summary | coverage(doc["plan"], result["proof"])
    need(f.hashobj(doc) == META["json"], "historical words")
    return {
        "recorded_host_diagnostics": doc["design"]["host_diagnostic_only"],
        "current_host_words_match": same,
        "observed": report,
    }


def git_check(repo, doc, prior):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, *args],
            env={
                **os.environ,
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_ALLOW_PROTOCOL": "",
                "GIT_OPTIONAL_LOCKS": "0",
            },
            timeout=10,
        )

    def rev(name):
        return git("rev-parse", "--verify", name).decode().strip()

    past = {**prior[0]["code"], **prior[1]["code"]}
    for head, tree, files in [
        (r.HEAD, r.TREE, doc["code"]),
        (EARLIER, EARLIER_TREE, past),
    ]:
        need(
            rev(head + "^{commit}") == head and rev(head + "^{tree}") == tree,
            "Git revision",
        )
        for name, pin in files.items():
            ref = head + ":" + name
            if isinstance(pin, dict):
                need(rev(ref) == pin["blob"], "Git object " + name)
                pin = pin["sha256"]
            need(sha(git("cat-file", "blob", ref)) == pin, "source bytes " + name)


def commands(doc):
    for _, (cfg, steps), _ in doc["plan"]:
        yield "gate " + " ".join(map(str, cfg))
        yield from steps
        yield "end"
    yield "quit"


def expected(doc, dev):
    need(dev in r.ARMS, "backend")
    result = doc["results"][dev]
    yield result["hw"]
    for key, _, _ in doc["plan"]:
        yield from result["proof"][key]
        yield True


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "duplicate key")
    return obj


def compare(doc, dev, raw):
    lines = raw.splitlines()
    replies = list(expected(doc, dev))
    need(len(lines) == len(replies), "reply count")
    for i, (line, want) in enumerate(zip(lines, replies, strict=True), 1):
        got = json.loads(line, object_pairs_hook=unique)
        need(f.encoded(got) == f.encoded(want), f"reply {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--git", type=Path, help="check both historical revisions in a local clone"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--commands", action="store_true", help="print client stdin")
    group.add_argument(
        "--compare",
        nargs=2,
        metavar=("BACKEND", "OUTPUT"),
        help="compare a fresh cuda or rocm client stdout file",
    )
    args = parser.parse_args()
    doc, prior = read()
    report = verify(doc, prior)
    if args.git:
        git_check(args.git, doc, prior)
    if args.commands:
        print(*commands(doc), sep="\n")
    elif args.compare:
        backend, path = args.compare
        compare(doc, backend, bounded(Path(path), 2 << 20))
        print("All supplied device fields and response words matched.")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
        if args.git:
            print("Verified both historical commits, trees and selected files.")
        print("Offline verification only. No GPU execution or timing.")


if __name__ == "__main__":
    main()
