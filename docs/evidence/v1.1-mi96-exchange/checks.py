"""Positive output round trips and in-memory negative controls for replay.py."""

from copy import deepcopy
import importlib.util
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "mi96_replay", Path(__file__).with_name("replay.py")
)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
f = r.f


def rejects(reason, fn, *args):
    try:
        fn(*args)
    except ValueError as e:
        r.need(str(e) == reason, f"expected {reason}, got {e}")
    else:
        raise ValueError("accepted invalid " + reason)


def transcripts(hf, ex):
    rejected = 0
    for doc, dev in ((hf, "rocm"), (ex, "cuda"), (ex, "rocm")):
        replies = [f.encoded(row) for row in r.expected(doc, dev)]
        commands = list(r.commands(doc))
        r.need(
            len(commands) == len(replies) and commands[-1] == "quit", "protocol length"
        )
        raw = b"\n".join(replies) + b"\n"
        r.compare(doc, dev, raw)
        rejects("reply count", r.compare, doc, dev, b"\n".join(replies[:-1]))
        rejects("reply 2", r.compare, doc, dev, raw.replace(replies[1], b"{}", 1))
        rejects(
            "duplicate field",
            r.compare,
            doc,
            dev,
            raw.replace(b"{", b'{"device":0,', 1),
        )
        rejected += 3
    return rejected


def joint():
    # An extra transposition between A and B preserves every marginal,
    # support and bijectivity. The full joint table must catch it.
    original = f.offsets

    def wrong(i, swap, d):
        ids = original(i, swap, d)
        if not swap and d == 1:
            ids[0], ids[70] = ids[70], ids[0]
        return ids

    x, y = f.sample(0, 0)
    ids = wrong(0, False, 1)
    actual = f.counts(x, [y[k] for k in ids])
    expected = f.counts(x, y)
    r.need(
        sorted(ids) == list(range(len(y)))
        and actual != expected
        and list(map(sum, actual)) == list(map(sum, expected))
        and list(map(sum, zip(*actual))) == list(map(sum, zip(*expected))),
        "joint control",
    )
    with patch.object(f, "offsets", wrong):
        rejects("joint identity", f.schedules.__wrapped__, 0)
    return 1


def checks(manifest, hf, ex):
    failures = {
        "recipe": "build options",
        "manifest": "build provenance",
        "compiler": "build provenance",
        "alias": "payload binding",
        "define": "active compile option",
        "head": "source identity",
        "guard": "guard context",
        "prior": "controller identities",
        "host": "host identity",
        "code": "HIP files",
        "device": "hardware",
        "arm": "per-arm output hashes",
        "seed": "seeded indices",
        "mask": "explicit indices",
        "restore": "shifted target recovery",
        "reject": "rejection",
        "max": "full-family maxima",
        "pvalue": "permutation prefix maxT",
        "identity": "three-draw exchange",
        "draw": "raw draw words",
        "order": "rotations",
        "target": "gathered target words",
        "omit_tie": "inclusive prefixes",
        "graph": "inclusive prefixes",
        "orientation": "coordinate words",
        "coherent": "frozen transcript",
    }
    for test, reason in failures.items():
        m, a, b = deepcopy((manifest, hf, ex))
        amd = b["builds"]["rocm"]
        cu = b["results"]["cuda"]
        base, exchange = cu["proof"]["c0-0"][1]
        trial = a["proof"]["hip-0-0"][1]["trials"][1]
        if test == "recipe":
            amd["fold"]["recipe"].append("-ffast-math")
        elif test == "manifest":
            amd["fold"]["manifest"] = amd["off"]["manifest"]
        elif test == "compiler":
            amd["fold"]["compiler_sha256"] = "0" * 64
        elif test == "alias":
            amd["fold"]["lib"] = amd["skip"]["lib"]
        elif test == "define":
            m["builds"]["cuda"]["on"]["commands"] = m["builds"]["cuda"]["off"][
                "commands"
            ]
        elif test == "head":
            b["source"] = "a" * 40
        elif test == "guard":
            m["gates"][r.HF]["gate"]["compute_clients"] = [0, 0]
        elif test == "prior":
            b["inputs"]["prior"]["hf96g1.json.gz"] = "1" * 64
        elif test == "host":
            a["host"]["sources"]["client.cpp"] = "2" * 64
        elif test == "code":
            a["code"]["src/rocm/kernels.hip"] = "3" * 64
        elif test == "device":
            cu["hw"]["arch"] += 1
        elif test == "seed":
            a["proof"]["tie-1"][1]["order"] ^= 1
        elif test == "mask":
            a["proof"]["aba-47"][1]["trials"][1]["indices"] ^= 1
        elif test == "restore":
            a["proof"]["resolved"][4]["y"] ^= 1
        elif test == "reject":
            a["proof"]["hip-0-0"][-1] = False
        elif test == "max":
            trial["max"][1] ^= 1
        elif test == "pvalue":
            trial["p"][1] ^= 1
        elif test == "identity":
            trial["draws"][0] += 1
            trial["max"][0] += 1
        elif test == "draw":
            exchange["draws"][0] ^= 1
        elif test == "order":
            exchange["offsets"][:175] = exchange["offsets"][175:350]
            exchange["y_hash"][0] = exchange["y_hash"][1]
        elif test == "target":
            base["y_hash"][7] ^= 1
        elif test == "omit_tie":
            base["eager"][2] = base["graph_requested"][2] = f.bits(1 / 21)
        elif test == "graph":
            exchange["graph_requested"][1] ^= 1
        elif test == "orientation":
            cu["proof"]["c0-0"][0]["x"] = cu["proof"]["c0-1"][0]["x"]
        elif test == "coherent":
            # Preserve the result ordering within tolerance in every copy.
            score = cu["proof"]["c0-0"][0]["score"]
            score[0] += 1
            base["draws"] = [score[0]] * 20
            cu["proof"]["c0-1"][1][1]["draws"] = [score[0]] * 20
        # Exercise semantic checks even when the per-arm hashes agree.
        for result in (a, cu):
            result["observed"] = dict.fromkeys(
                result["observed"], f.hashobj(result["proof"])
            )
        if test == "arm":
            cu["observed"]["on"] = "0" * 64
        rejects(reason, r.verify, m, a, b)
    return len(failures)


def main():
    m, hf, ex = r.read()
    r.verify(m, hf, ex)
    count = transcripts(hf, ex) + joint() + checks(m, hf, ex)
    print(
        f"Three synthetic output round trips passed. Rejected {count} altered inputs."
    )
    print("Offline only. No GPU execution or timing.")


if __name__ == "__main__":
    main()
