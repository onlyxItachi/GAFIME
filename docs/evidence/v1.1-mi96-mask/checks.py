"""Exercise the offline reader and its fresh-output comparator with altered inputs."""

from copy import deepcopy
import importlib.util
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "mi96_replay", Path(__file__).with_name("replay.py")
)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
f, p, o = v.f, v.p, v.o


def rejects(reason, operation, *args):
    try:
        operation(*args)
    except ValueError as err:
        v.need(str(err) == reason, "unexpected failure " + str(err))
    else:
        raise ValueError("accepted " + reason)


def replies(doc):
    count = 0
    for dev in ("cuda", "rocm"):
        raw = [f.encoded(x) for x in v.expected(doc, dev)]
        commands = list(v.commands(doc))
        v.need(
            len(commands) == len(raw)
            and commands[-1] == "quit"
            and commands.count("end") == 94,
            "command stream",
        )
        stream = b"\n".join(raw) + b"\n"
        v.compare(doc, dev, stream)
        rejects("reply count", v.compare, doc, dev, b"\n".join(raw[:-1]))
        rejects(
            "duplicate key",
            v.compare,
            doc,
            dev,
            stream.replace(b"{", b'{"device":1,', 1),
        )
        rejects("reply 2", v.compare, doc, dev, stream.replace(raw[1], b"{}", 1))
        rejects("reply 1", v.compare, doc, dev, stream.replace(raw[0], b"{}", 1))
        count += 4
    return count


def geometry():
    joint = o.matrix(41)
    stream = sorted(96 * x + y for x, y in joint if (96 * x + y) % 256 == 0)
    split = sorted(stream, key=lambda i: i % 96)
    v.need(stream == [0, 512, 768] and split == [0, 768, 512], "collision witness")

    # Deliberately group a collision by column. Both orders visit precisely
    # the same cells. The ordered stream check must distinguish them.
    def wrong(start, stop=None, step=None):
        if stop is None:
            return range(start)
        if step is None:
            return range(start, stop)
        seq = range(start, stop, step)
        return sorted(seq, key=lambda i: i % 96) if step == 256 else seq

    with patch.object(o, "range", wrong, create=True):
        for dev in ("cuda", "rocm"):
            rejects(
                "ordered nonempty stream", o.walk.__wrapped__, o.columns(joint), dev
            )
    # For this transposition, the column and row margins stay identical.
    # The opposite integer joint table must still be checked exactly.
    (x,), y = o.population(61)
    ids = o.permutation(61)
    ids[0], ids[95] = ids[95], ids[0]
    fake = o.table(x, [y[i] for i in ids])
    proper = o.matrix(62)

    def margins(t, axis):
        return {
            a: sum(n for xy, n in t.items() if xy[axis] == a)
            for a in {xy[axis] for xy in t}
        }

    v.need(
        fake != proper
        and sorted(ids) == list(range(300))
        and all(margins(fake, j) == margins(proper, j) for j in (0, 1)),
        "equal margins",
    )
    original = o.permutation
    with patch.object(o, "permutation", lambda k: ids if k == 61 else original(k)):
        rejects("opposite table", o.design)
    return 3


def metadata(doc, prior):
    reasons = {
        "pin": "frozen builds",
        "recipe": "build recipe",
        "compiler": "CUDA compiler",
        "header": "client",
        "alias": "library binding",
        "define": "arm definition",
        "old": "prior bytes",
        "source": "source",
        "plan": "workload",
    }
    for test, reason in reasons.items():
        obj = deepcopy(doc)
        row = obj["builds"]["cuda"]["mask"]
        if test == "old":
            records = deepcopy(prior)
            records[0]["proof"]["tie-2"][0]["score"][0] ^= 1
            rejects(reason, v.historical, records)
            continue
        if test == "pin":
            row["manifest"] = "0" * 64
        if test == "recipe":
            row["recipe"].append("-ffast-math")
        if test == "compiler":
            row["nvcc_sha256"] = "1" * 64
        if test == "header":
            obj["host"]["sources"]["residue.hpp"] = "2" * 64
        if test == "alias":
            row["lib"] = "3" * 64
        if test == "define":
            row["commands"] = obj["builds"]["cuda"]["off"]["commands"]
        if test == "source":
            obj["tree"] = "4" * 40
        if test == "plan":
            obj["plan"][-1][1][1].pop()
        rejects(reason, v.provenance, obj, prior)
    return len(reasons)


def results(doc, prior):
    reasons = {
        "arm": "per-arm agreement",
        "device": "device properties",
        "historical": "historical broad words",
        "calculation": "symbolic walk",
        "indices": "residue indices",
        "marginal": "paired histogram",
        "max": "full-family maxima",
        "p": "permutation prefix maxT",
        "identity": "identity draws",
        "score": "exchanged words",
        "target": "target order",
        "miss": "inclusive repeated prefixes",
        "graph": "inclusive repeated prefixes",
        "permutation": "literal repetitions",
        "zero": "residue coordinates",
        "fallback": "residue coordinates",
        "rejection": "invalid input",
        "metadata": "historical words",
    }
    for test, reason in reasons.items():
        obj = deepcopy(doc)
        result = obj["results"]["cuda"]
        proof = result["proof"]
        control, exchange = proof["x-original"][2]
        tr = proof["sensitive"][1]["trials"][1]
        if test == "device":
            result["hw"]["arch"] += 1
        if test == "historical":
            proof["tie-2"][0]["score"][0] ^= 1
        if test == "calculation":
            obj["design"]["proposed_walk"]["fallback-odd"]["probes"] = 288
        if test == "indices":
            tr["indices"] ^= 1
        if test == "marginal":
            proof["sensitive"][0]["hist"][0][2] += 1
        if test == "max":
            tr["max"][0] ^= 1
        if test == "p":
            tr["p"][0] ^= 1
        if test == "identity":
            trial = proof["single-2"][1]["trials"][1]
            trial["draws"][0] += 1
            trial["max"][0] += 1
        if test == "score":
            exchange["draws"][0] ^= 1
        if test == "target":
            exchange["y_hash"][0] ^= 1
        if test == "miss":
            control["eager"][2] = control["graph_requested"][2] = f.bits(1 / 21)
        if test == "graph":
            exchange["graph_requested"][1] ^= 1
        if test == "permutation":
            exchange["offsets"][:300] = control["offsets"][:300]
        if test == "zero":
            _, y = o.population(61)
            proof["x-original"][0]["y"] = f.fnv([a or 0.0 for a in y], "f")
        if test == "fallback":
            proof["rare-even"][0]["x"] ^= 1
        if test == "rejection":
            proof["x-original"][-1] = False
        if test == "metadata":
            obj["context"][1][0] += 1
        # Rebind all three hashes so semantic failures cannot hide behind an
        # earlier response checksum mismatch.
        result["observed"] = dict.fromkeys(result["observed"], f.hashobj(proof))
        if test == "arm":
            result["observed"]["mask"] = "0" * 64
        rejects(reason, v.verify, obj, prior)
    return len(reasons)


def main():
    doc, prior = v.read()
    v.verify(doc, prior)
    count = replies(doc) + geometry() + metadata(doc, prior) + results(doc, prior)
    print(
        f"Two synthetic transcript round trips passed. Rejected {count} altered inputs."
    )
    print("Offline verification only. No GPU execution or timing.")


if __name__ == "__main__":
    main()
