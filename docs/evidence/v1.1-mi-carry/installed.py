"""Offline arithmetic from the three deduplicated installed case arrays."""
from collections import Counter
from hashlib import sha256
import json
import math
import re
import struct

from direct import ARMS_BY_REV, BINS, PROFILES
from paired import require


MI = "mutual_info"
SOURCES = {"70": ("0b134d19339955e1bf64b2301888765e3ac43e73", "d462fdcca3ae12aa10769130df8b9c9f6452a39b"),
           "74": ("b9fd8b988457cd5d0dc2d22cc6b95e32736768e4", "43783e47d50af15aa42b0b50085074a46d61d7dc"),
           "78": ("02c795fe0021d28f63f424e4656c93588470cb1e", "edcc0100336424656346d614dfb48acc962ac187")}
CASE_DIGEST = {"fp32":"da4cd65ae4f24d279d5ce5237af662dfb2a32f2714be33d8316c89b40f2452bb",
               "mixed":"a0250aeb0095e5f5c105d75dd2367bc3773f028762d24c55cbd2f465c51cc4fe",
               "fp64":"ba2f678c00291dd76b319c6341906a964bfed36331981ace9ba46ed967882340"}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def digest(s):
    return bool(re.fullmatch("[a-f0-9]{64}",s))


def narrow(x):
    return struct.unpack("<f", struct.pack("<f",x))[0]


def reference(case, ref, value):
    bins = max(b for b in BINS if b <= case["bins"] and (b == 2 or 8*b*b <= case["rows"]))
    x,y,used = ref["active"]
    require(ref["bins"] == bins and digest(ref["sha"]) and 0 <= ref["n"] <= case["rows"]
            and 0 <= min(x,y) <= max(x,y) <= min(bins,used) and used <= min(x*y,ref["n"])
            and (used > 0) == (ref["n"] > 0), "table shape")
    delta = abs(value-ref["score"])
    require(0 <= value and math.isfinite(value) and delta == ref["delta"]
            and delta <= (3e-7 if case["precision"] == "fp32" else 2e-15)
            and (min(x,y) > 1 or value == ref["score"] == 0), "table score")
    return delta


def snapshot(case, part, graph, errors):
    """Decode the actual words and rank every candidate, including null candidates."""
    a = part["actual"]
    ids, combos, scores = a["ids"], a["combos"], a["scores"]
    w = case["width"]
    chunks = [w] + [min(max(8,w), math.comb(w-int(case["screen"]), k))
                    for k in range(2, case["arity"]+1)]
    n = sum(chunks)
    require(a["graph"] is graph and digest(a["public"])
            and len(scores) == len(a["diagnostics"]) == len(ids) == len(set(ids)) == n
            and len(combos) == len({tuple(sorted(v)) for v in combos}) == n
            and [sum(len(v) == k for v in combos) for k in range(1,len(chunks)+1)] == chunks
            and all(len(set(v)) == len(v) and min(v) >= 0 and max(v) < w for v in combos),
            "candidate family")
    cols = 3 if case["multi"] else 1
    fmt = "<" + ("f" if case["precision"] == "fp32" else "d") * cols
    wire = bytes.fromhex(a["bytes"])
    require(sha256(wire).hexdigest() == a["raw"] and len(wire) == n*struct.calcsize(fmt),
            "metric bytes")
    strengths = []
    for score, values, combo, ref in zip(scores, struct.iter_unpack(fmt,wire), combos, part["reference"], strict=True):
        require(list(values) == score and all(map(math.isfinite,values))
                and struct.pack(fmt,*score) == struct.pack(fmt,*values)
                and ref["combo"] == combo, "metric or descriptor")
        errors.append(reference(case,ref,score[cols//2]))
        strengths.append([*score[:-1],abs(score[-1])] if case["multi"] else score)
    order = sorted(range(n), key=lambda i: (-max(strengths[i]),ids[i],i))
    require(order == a["order"], "rank or ID tie break")
    return strengths


def stability(case, proof, repeats, selected, samples):
    a = proof["actual"]
    cast = narrow if case["precision"] == "fp32" else float
    def avg(values):
        total = 0.
        for v in values:
            total = cast(total+v)
        return cast(total/len(values))
    for i,b,s in zip(selected if repeats > 1 else [], proof["bootstrap"], a["stability"], strict=True):
        require(b["column"] == a["combos"][i][0] and s["combo"] == a["combos"][i]
                and s["candidate_id"] == f'interaction:{a["ids"][i]}'
                and len(b["samples"]) == repeats, "bootstrap identity")
        values = []
        for rec in b["samples"]:
            require(digest(rec["indices"]), "bootstrap index digest")
            samples.append(reference(case,rec,rec["value"]))
            values.append(cast(rec["value"]))
        mean = avg(values)
        std = cast(math.sqrt(avg([cast(cast(x-mean)**2) for x in values])))
        require(s["metrics_mean"][MI] == mean and s["metrics_std"][MI] == std, "stability")


def decision(case, proof, repeats, errors, samples, totals):
    a = proof["actual"]
    values = snapshot(case,proof,case["graph"],errors)
    chosen = a["order"][:3] if case["draws"] else []
    require(len(proof["draws"]) == case["draws"], "draw count")
    stability(case,proof,repeats,chosen,samples)
    totals["stability_rows"] += len(proof["bootstrap"])
    maxima = []
    for draw in proof["draws"]:
        family = snapshot(case,draw,False,errors)
        peak = [max(col) for col in zip(*family, strict=True)]
        require(draw["maxima"] == peak and digest(draw["target"])
                and not draw["actual"]["tested"] and not draw["actual"]["stability"], "draw family maximum")
        maxima.append(peak)
    signal = not chosen
    for pos,(i,tested) in enumerate(zip(chosen,a["tested"],strict=True)):
        probs = [(1+sum(d[j] >= v for d in maxima))/(1+len(maxima))
                 for j,v in enumerate(values[i])]
        require(tested == [f'interaction:{a["ids"][i]}',a["combos"][i],probs], "inclusive family maxT")
        totals["pvalues"] += len(probs)
        for j,p in enumerate(probs):
            if p > 0.25:
                continue
            if repeats > 1:
                s = a["stability"][pos]
                limit = narrow(0.1) if case["precision"] == "fp32" else 0.1
                if not values[i][j] or not s["metrics_mean"][MI] or s["metrics_std"][MI] > limit:
                    continue
            signal = True
    require(a["decision"]["signal_detected"] is signal, "joint significance and stability")
    return len(values)


def profile(name, data):
    cases = data["cases"]
    require(len(cases) == 58, "installed census")
    errors, samples, twins, totals = [], [], {}, Counter()
    bins = set()
    for panel in cases:
        c, config, r = panel["case"],panel["config"],panel["repeats"]
        require(config["precision"] == c["precision"] == name and config["backend"] == "cuda"
                and config["metric_names"] == (["r2",MI,"pearson"] if c["multi"] else [MI])
                and config["permutation_tests"] == c["draws"] in (0,3)
                and config["mi_bins"] == c["bins"] and config["num_repeats"] == r in (1,5)
                and config["significance_top_n"] == 3 and config["permutation_p_threshold"] == 0.25
                and config["stability_std_threshold"] == 0.1 and len(panel["inputs"]) == 3
                and all(map(digest,panel["inputs"])), "configuration")
        first, second = panel["proof"]
        require(first["actual"]["raw"] != second["actual"]["raw"], "target replacement")
        for proof in (first,second):
            n = decision(c,proof,r,errors,samples,totals)
            bins.update(v["bins"] for v in proof["reference"])
        expected = dict(compiled=5, eager=2, graph_replayed=5*int(c["graph"]),
                        mi_rows=(7+2*c["draws"])*n)
        if c["draws"]:
            expected["draw_replay"] = 2*c["draws"]
        require(expected == panel["completed"], "call coverage")
        totals.update(expected)
        pair = twins.setdefault(canonical(dict(c,graph=False)),{})
        require(c["graph"] not in pair, "duplicate graph state")
        pair[c["graph"]] = (panel["inputs"], first["actual"]["raw"],second["actual"]["raw"])
    require(len(twins) == 29 and all(v[True] == v[False] for v in twins.values()), "graph score parity")
    computed = dict(bins=sorted(bins), bootstrap_samples=len(samples), cases=len(cases), completed=dict(totals),
                    max_core_sample_error=max(samples),max_cuda_error=max(errors),reference_tables=len(errors))
    require(computed == data["summary"] and totals["pvalues"] == 108
            and len(samples) == 120 and len(errors) == 1564, "installed summary")
    require(sha256(canonical(cases)).hexdigest() == data["digest"] == CASE_DIGEST[name], "case digest")
    return computed


def validate(obj, libraries):
    require(set(obj["revisions"]) == set(SOURCES) and set(obj["profiles"]) == set(PROFILES), "revisions")
    seen = set()
    for rev, names in ARMS_BY_REV.items():
        r = obj["revisions"][rev]
        require((r["source"],r["tree"]) == SOURCES[rev] and (r["wheel_source"],r["wheel_tree"]) == SOURCES["70"]
                and r["wheel"] == "fc6a7b02d8f84b9893dabe883d18605cc7c81db240f8507140a464c7f4340a81",
                "wheel and payload identity")
        arms = ["default",*["a"+str(i) for i in {"70":range(1,4),"74":range(4,8),"78":range(8,10)}[rev]]]
        require(set(arms) == set(r["builds"]), "build roster")
        for arm, label in zip(arms, names, strict=True):
            require(r["builds"][arm]["lib"] == libraries[label], "installed library and ISA join")
        for p in PROFILES:
            receipts = obj["profiles"][p]["comparisons"][rev]["receipts"]
            require(set(arms) == set(receipts) and all(map(digest,receipts.values())), "receipt roster")
            seen.update(receipts.values())
    require(len(seen) == 36, "installed receipt count")
    return {name:profile(name,obj["profiles"][name]) for name in PROFILES}
