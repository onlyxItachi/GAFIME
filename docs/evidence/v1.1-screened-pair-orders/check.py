"""Compare completed single-worker test logs with a mixed pool97proof JSON."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import struct

KIT = Path(__file__).resolve().parent
prep = runpy.run_path(str(KIT / "prepare.py"))
BITS, PINS, require, sha = (prep[k] for k in ("BITS", "PINS", "require", "sha"))
CASES = ("prefix", "outside", "rank", "masked", "zero_prefix", "zero", "zero_fixed")
LOW, HIGH = list(range(6)), [38, 42, 47, 68, 87, 125]
COLUMNS = "published reused absent built replayed zero_shortcut empty_shortcut".split()


def bits(v):
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def inspect(name, rows, arm, oracle, inputs):
    n = 33 if name == "rank" else 25
    width = {"rank": 1, "zero_fixed": 4}.get(name, 3)
    prefix = name.endswith("prefix")
    projected = arm != "c96a" and not prefix
    pool = LOW if prefix else HIGH
    active = [38, 47, 87] if name == "masked" else pool
    zero = name.startswith("zero")
    index = active if projected else []
    require(sorted(r["draw"] for r in rows) == list(range(n)), (arm, name, "draws"))
    if not zero:
        ref = oracle[name]
        data = name if name in ("rank", "masked") else "raw"
        require(ref["normalized"]["inputs"] == inputs[data] and ref["ids"] == pool, name)
        slots = ref["projected" if projected else "dense"][0]
        first = [bits((v + 1) / (n + 1)) for v in ref["normalized"]["hits"][0]]
    elif projected:
        slots = 30
    elif name == "zero_fixed":
        slots = (2**24 - 32 - 129 * 8280 - 25 * 8200) // 8280
    else:
        slots = oracle["prefix"]["dense"][0]
    seen, totals, by_draw, result = set(), Counter(), [None] * n, [None] * n
    for r in rows:  # publication order comes from execution, not permutation ID
        i = r["draw"]
        where = (arm, name, i)
        require(r["index"] == index and r["slots"] == slots, (where, r["index"], r["slots"]))
        require(len(r["max"]) == len(r["p"]) == width and len(r["events"]) == 6, where)
        directed, counts = [], Counter()
        for k, state, flags in r["events"]:
            a, q = divmod(k, 127)
            b = q + int(q >= a)
            require(a in pool and b in pool and a != b, (where, k))
            blocked = a not in active or b not in active
            directed.append(~k if blocked else k)
            admitted = (not blocked) if projected else k < slots
            expected = 2 if k in seen else int(admitted)
            require(expected == state and (admitted or state == 0), (where, k, "entry", state))
            sites = {s for s, bit in BITS.items() if flags & bit}
            tied = zero and {a, b} != set(pool[:2])
            bypass = tied and (not admitted or (arm == "extra" and projected))
            if blocked or bypass:
                want = {"shortcut", "empty_proof" if blocked else "zero_proof"}
            elif name == "rank" and state == 2:
                want = {"replay"}
            else:
                kind = "rank" if name in ("rank", "zero_fixed") or tied else "joint"
                want = {"build", kind + ("_use" if admitted else "_local")}
                if tied:
                    want.add("zero_proof")
                if state == 1:
                    want.add("publish")
            require(flags == sum(BITS[s] for s in want), (where, k, state, sites, want))
            if "publish" in sites:
                seen.add(k)
            counts["published"] += int("publish" in sites)
            counts["reused"] += int(state == 2 and bool(sites & {"replay", "rank_use", "joint_use"}))
            counts["absent"] += int(state == 0)
            counts["built"] += int("build" in sites)
            counts["replayed"] += int("replay" in sites)
            counts["zero_shortcut"] += int({"zero_proof", "shortcut"} <= sites)
            counts["empty_shortcut"] += int({"empty_proof", "shortcut"} <= sites)
            totals.update(sites)
        require(len(set(directed)) == 6, (where, "duplicate pair"))
        if not zero:
            require(directed == ref["directed"][i] and r["p"] == first, (where, "public oracle"))
        else:
            require(counts["zero_shortcut"] + sum(bool(f & BITS["zero_proof"] and f & BITS["build"])
                                                  for _, _, f in r["events"]) == 5, where)
        by_draw[i] = [counts[k] for k in COLUMNS]
        result[i] = [r["seed"], directed, r["max"], r["p"]]
    maximum = sha(b"".join(struct.pack("<Q", b) for row in result for b in row[2]))
    if not zero:
        require(maximum == ref["normalized"]["maxima"], (name, "maxima", maximum))
    require(len({r[0] for r in result}) == n and all(r[3] == result[0][3] for r in result), name)
    return result, dict(slots=slots, index=index, totals=dict(zip(COLUMNS, map(sum, zip(*by_draw)))),
                        sites=dict(totals), draws=by_draw, maxima=maximum)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proof", type=Path, required=True)
    ap.add_argument("logs", nargs="+", type=Path)
    args = ap.parse_args()
    require(len(args.logs) in (2, 3), "supply c96a p97a [extra] in order")
    proof = args.proof.read_bytes()
    oracle = json.loads(proof)["mixed"]
    report = dict(columns=COLUMNS, proof=sha(proof), checker=sha(Path(__file__).read_bytes()))
    for path, arm in zip(args.logs, (*PINS, "extra")):
        raw = path.read_bytes()
        require(raw.count(b"test result: ok. 1 passed; 0 failed") == 1, (arm, "libtest"))
        meta, *rows = [json.loads(line.split(b"P98 ", 1)[1]) for line in raw.splitlines() if b"P98 " in line]
        require(meta["arm"] == arm and meta["bits"] == BITS, (arm, "header"))
        if arm in PINS:
            require((meta["commit"], meta["tree"]) == PINS[arm], (arm, "pin"))
        require(meta["probe"] == sha((KIT / "pool98.rs").read_bytes())
                and meta["inject"] == sha((KIT / "prepare.py").read_bytes()), (arm, "probe kit"))
        require(set(r["case"] for r in rows) == set(CASES), (arm, "cases"))
        panel, summary = {}, {}
        for name in CASES:
            group = [r for r in rows if r["case"] == name]
            panel[name], summary[name] = inspect(name, group, arm, oracle, meta["inputs"])
        for a, b in (("prefix", "outside"), ("zero_prefix", "zero")):
            require([r[2:] for r in panel[a]] == [r[2:] for r in panel[b]], (arm, a, b))
        if arm == "c96a":
            reference = (meta["inputs"], panel)
        else:
            require(reference == (meta["inputs"], panel), (arm, "run mismatch"))
        report[arm] = dict(commit=meta["commit"], tree=meta["tree"], log=sha(raw), cases=summary)
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
