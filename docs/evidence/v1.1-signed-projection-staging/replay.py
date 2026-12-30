"""Offline signed projection evidence. Read observations and sources as data only."""
import copy
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
HARNESS = {
    "S43": "ae76079d93860a0447491a359bd2a9e9879a9ac3a919cbc81a9fcaf86655e5d9",
    "S46": "52574ac6bbcc804c19f81de940ded70e10f8474737b8a9a8443a5c78bdc72ed5",
}
INDEX = "77b9dc89722269ea410a476ca72896bb4258a948dadc9386323824471fe1368c"
ARCHIVE = "afb881f6958855bb0d17cd6984fb41c06475543b52ba62ac0357e917f486d887"
# Commit, tree and installed extension. B has two distinct wheel archives.
ARMS = {
    "A": ("9bf815b16133adb4b815299153e1d728a61e349e", "97853787816404c89feb0d41c0dcb47c6966e4c9",
          "6032dd2aeffbacac59c517d9c9391cc4af39781b55a87e92cc7f59659a8e72da"),
    "B": ("119d80bc75910cc20617133142885c892aadf4d9", "a30e4b8d1c45050d6d95ca16d6c215235b3d2da5",
          "b65dbe6f3243ec8af7ce01b4b62b17f120544d63e0fc8e4b557af348df0abca7"),
}
# Wheel, installation receipt.
BUILDS = {
    "A": ("16fc78f2bc81c4a6e7623c4b9552b8744cf2abd74967fe07b1f56197dfa6663c",
          "f83613162481ffdd2ba5d8c07082d68f3a37f9efe46d2148fda732ba5549ea25"),
    "S43": ("f9027710bb93fbbebc8db35dae3204c12d3e4e474d9e8575f066eea6c99880a8",
            "c50195ccec8ede0363e1d0f561d0e8b9ea3ebfff3987ea29e909e1cac327cde7"),
    "S46": ("18ac70dbf67c317dfcad12cfaf67dba3708e74fa70989c11d88c6daf7975662e",
            "54005e8f80e5f68bb4b9f21e8d86d3a0a3f4d36f402fc4634779af05f7550dd7"),
}
PAYLOAD = {
    "cuda": ["350d61e24f7a9a5f3fb480dce76f98d86d84349c5ac8bc27fd7f3576e154528b",
             "fbf6010dfe988abb8e11744b3f9235d693e44d83c4fa22d8ee29e4f78b65fa4f"],
    "rocm": ["76ac34dc7d55155bbf5ea55f7c624f9f5c47c0361774ab63fada3d40008a9964",
             "e6bc03e5ae2dbf3727b048ab41125b28775a15933faeff618a0846bd66d9f195"],
}
PHASES = ("first", "replay", "changed", "restored", "single")
LANES = ("fp32", "mixed", "fp64")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(raw):
    return sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def manifest():
    files = {"README.md", "replay.py", "records.jsonl.gz", "RECEIPTS.sha256", ".gitattributes", "guards.json"}
    for line in (ROOT/"SHA256SUMS").read_bytes().decode("ascii").splitlines():
        checksum, name = line.split("  ")
        path = ROOT/name
        check(name in files and not path.is_symlink() and path.stat().st_size < 2**20
              and sha(path.read_bytes()) == checksum, "manifest")
        files.remove(name)
    index = (ROOT/"RECEIPTS.sha256").read_bytes()
    data = (ROOT/"records.jsonl.gz").read_bytes()
    check(not files and sha(index) == INDEX and sha(data) == ARCHIVE, "anchor")
    check(sha(data[:130238]) == "9fffca3d0c2a542817a17acad1419224f2223b35337717b86ebe26d76c36d037",
          "original S43 stream")
    return iter(line.split("  ") for line in index.decode("ascii").splitlines())


def sources(data, roots):
    check(set(data) == {"common", *HARNESS} and
          set(data["common"]) == {"stage.py", "fixture.py", "probe.py"}, "shared source set")
    result = {}
    for tag, pin in HARNESS.items():
        check(set(data[tag]) == {"worker.py", "verify.py", "README.md", "SOURCES.sha256"},
              "fixture source set")
        files = {**data["common"], **data[tag]}
        manifest = files.pop("SOURCES.sha256")
        check(sha(manifest.encode()) == pin, "harness manifest")
        for row in manifest.splitlines():
            checksum, name = row.split("  ")
            check(sha(files[name].encode()) == checksum, "harness source")
        files["SOURCES.sha256"] = manifest
        if roots:
            for name, text in files.items():
                check((roots[tag]/name).read_bytes() == text.encode(), "source audit")
        result[tag] = files
    return result


def shuffled(values, draw):
    # SplitMix64 with a per-draw stream. The first mixed value seeds the shuffle.
    mask = (1 << 64) - 1
    step = 0x9e3779b97f4a7c15
    def mix(x):
        x &= mask
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
        return x ^ (x >> 31)
    start = mix((41 ^ (0xa5a5a5a5 * step) ^ (draw * 0xd1b54a32d192ed03)) + step)
    out = values.copy()
    for j in range(47, 0, -1):
        k = mix(start + (48-j)*step) % (j+1)
        out[j], out[k] = out[k], out[j]
    return out


def words(xs, code):
    return struct.pack("<" + code*len(xs), *xs).hex()


def binary_fixture():
    a = [-1, 1] * 24
    b = shuffled(a, 0)
    check("".join("+" if v > 0 else "-" for v in b) ==
         "-++-+-+---++-+-++-+---+-++--+-+-++--+-+-++-+-+-+", "first shuffle")
    c = [2*(b[:i].count(v) % 2)-1 for i,v in enumerate(b)]
    d = [-v*w for v,w in zip(b,c)]
    e = [(-v if 2 <= i <= 5 else v) for i,v in enumerate(a)]
    columns = [a,c,d,a,e,e]
    check(all(sum(col)==0 for col in columns), "centering")
    return columns, a, b


def product_column(columns, combo):
    return [math.prod(columns[j][i] for j in combo) for i in range(48)]


def dot(u,v):
    return sum(x*y for x,y in zip(u,v,strict=True))


def ordered_ids(strengths):
    first = sorted(range(6), key=lambda i: -strengths[i])[:4]
    # Seed 41 permutes four ranked positions as (2,0,1,3).
    first = [first[i] for i in (2,0,1,3)]
    return first, [[i] for i in range(6)] + [
        list(c) for k in (2,3) for c in combinations(first, k)
    ]


def binary_proof():
    columns,a,b = binary_fixture()
    all_combos = [c for k in (1,2,3) for c in combinations(range(6),k)]
    candidates = [(combo, product_column(columns,combo)) for combo in all_combos]
    # With centered binary features each candidate is binary or constant.
    # Both signed metrics reach unit magnitude exactly for target or its negative.
    check([dot(x,a) for x in columns] == [48,-4,4,48,40,40], "observed strengths")
    check([dot(x,b) for x in columns] == [-8,0,0,-8,0,0], "draw strengths")
    order0, combos0 = ordered_ids([abs(dot(x,a)) for x in columns])
    order1, combos1 = ordered_ids([abs(dot(x,b)) for x in columns])
    check(order0 == [4,0,3,5] and order1 == [1,0,3,2] and
         combos1[8] == [1,2] and [1,2] not in combos0, "shortlists")
    for start in (a,b):
        for j in range(5):
            target = shuffled(start,j)
            perfect = [(c, dot(u,target)) for c,u in candidates if abs(dot(u,target))==48]
            check(perfect == ([((1,2),-48)] if start == a and j == 0 else []),
                 ("perfect score",start == a,j,perfect))
    return dict(width=6, rows=48, all_combinations=len(candidates), draws_checked=10,
                observed_order=order0, draw0_order=order1, draw0_unique_perfect=[1,2],
                draw0_local_id=2, signed_hits=1, hits_without_low=0,
                exact_p="2/6", without_low="1/6", threshold=0.2, replacement_hits=0)


def scores(tab, fmt, metrics, columns, target):
    raw = bytes.fromhex(tab["bits"])
    rows = list(struct.iter_unpack("<" + fmt*len(metrics), raw))
    check(len(rows) == 16 and all(math.isfinite(v) for r in rows for v in r)
         and tab["flags"] == [[True,0,0.0,False]]*16 and
         digest([tab["ids"],sha(raw)]) == tab["fingerprint"], "raw table")
    if columns is None:
        # S43 records its screened order in the first three projected pairs.
        combos = [c for _,c in tab["ids"]]
        order = [combos[6][0]] + [p[1] for p in combos[6:9]]
        expected = [[i] for i in range(6)] + [
            list(c) for k in (2,3) for c in combinations(order,k)]
        check(len(set(order)) == 4 and set(order) <= set(range(6)) and
             tab["ids"] == [[f"interaction:{i}",c] for i,c in enumerate(expected)], "candidate order")
        return rows,order
    strengths = [max(abs(v) if m < 3 else v for m,v in zip(metrics,row)) for row in rows[:6]]
    selected, combos = ordered_ids(strengths)
    check(tab["ids"] == [[f"interaction:{i}",c] for i,c in enumerate(combos)], "shortlist")
    check(sum(target)==0, "balanced target")
    for row, combo in zip(rows,combos,strict=True):
        product = product_column(columns,combo)
        # For the two binary levels, midranks are an increasing affine
        # transform. Pearson and Spearman therefore have the same exact value.
        numerator = dot(product,target)
        square = 48**2 - sum(product)**2
        reference = numerator / math.sqrt(square) if square else 0.0
        for m,value in zip(metrics,row):
            if m not in (1,2):
                continue
            # The decisive +/-1 ties are exact even in FP32. Permit rounding
            # on ancillary scores only. Device winners must match raw words.
            tol = 0 if abs(numerator)==48 else (2e-6 if fmt == "f" else 2e-13)
            check(abs(value-reference) <= tol, ("binary score",combo,m,value,reference))
    return rows,selected


def inspect(tag,backend,precision,arm,p,trace):
    negative = tag == "S46"
    fmt = "f" if precision == "fp32" else "d"
    storage = "d" if precision == "fp64" else "f"
    mode = "cuda" if backend == "cuda" else "managed"
    if negative:
        columns,y,z = binary_fixture()
        x = [v for row in zip(*columns) for v in row]
    else:
        columns = None
        x, y, z = [], [], []
        for row in range(48):
            a,b,c,d = [2*((row >> bit) & 1)-1 for bit in range(4)]
            x.extend((a,b,c,c,d,-d))
            y.append(-c+a/2+b/4+d/8)
            z.append(d-b/2+a/4)
    check([words(v, storage) for v in (x,y,z)] == [p["X"],p["y"],p["other"]] and
         p["affinity"] == [2], "fixture")
    check(p["failure"] == ["ValueError", "target length must match the compiled matrix rows"]
         and p["first"] == p["replay"] == p["restored"] != p["changed"], "recovery")
    check(set(p["draws"]) == {"first", "changed", "single"}, "draw sets")
    events = iter(trace["events"])
    generations, resident, semantics = {}, {}, []
    counts = dict(peaks=0, executes=0, targets=0, winners=0, skipped_pairs=0,
                  copies=0, requested_bytes=0, syncs=0)

    def event(kind, phase):
        e = next(events, None)
        check(e and (e["event"],e["phase"],e["matrix"],e["status"])
             == (kind,phase,int(phase=="single"),0), "event order")
        if kind=="target":
            resident.pop(e["matrix"],None)
        canonical = {k:v for k,v in e.items() if k not in ("copies","sync","g")}
        if "flags" in canonical:
            canonical["flags"] &= ~4
        semantics.append(canonical)
        counts[kind+"s"] += 1
        return e

    def submit(phase, tab, role, key, axis=0, high=0, table=None):
        peak, launch = event("peak",phase), event("execute",phase)
        check(launch["checked"] is True and 0 < peak["bytes"] <= 64*2**20 and
             all(launch[k] == v for k,v in peak.items() if k not in {"event","bytes"}), "peak")
        unary, ranked = role == "unary", role == "rank"
        arities = (1,) if unary else (2,3)
        descriptor, chunks, off = [], bytearray(), 0
        for pos, n in enumerate(arities):
            candidates = [c for _, c in tab["ids"] if len(c) == n]
            chunks.extend(struct.pack("<IIIIQQIIQQ", n,1,0,pos,off,len(candidates),pos,0,
                                      len(descriptor),len(candidates)))
            off += len(candidates)
            descriptor.extend(i for c in candidates for i in c)
        ids = [axis] if ranked else metrics
        check((launch["arity"],launch["chunks"],launch["ids"],launch["combo"],
              launch["rank"],launch["rows"]) ==
             (arities[-1],chunks.hex(),ids,descriptor,[int(ranked),axis,high,0],1 if ranked else off),
             "descriptor")
        immutable = not ranked or phase == "single" or (arm == "B" and axis <= 2)
        g = launch["g"]
        check(launch["flags"] == (6 if immutable else 2) and (g > 0 if immutable else g == 0),
             "eligibility")
        if immutable:
            owner = (key,role,axis)
            check(generations.setdefault(owner,g) == g, "generation drift")
        matrix = launch["matrix"]
        hit = bool(g and resident.get(matrix)==g)
        check(hit == (immutable and ranked and high==0), "residency")
        resident[matrix] = g
        expected = [] if hit else [[mode+".combo",4*len(descriptor)],[mode+".ids",4*len(ids)]]
        check(launch["copies"] == expected, "staging")
        check(launch["sync"] == int(mode == "managed" and not hit), "sync")
        counts["copies"] += len(launch["copies"])
        counts["requested_bytes"] += sum(n for _,n in launch["copies"])
        counts["syncs"] += launch["sync"]
        counts["skipped_pairs"] += int(hit)
        if ranked:
            col = metrics.index(axis)
            i = sorted(range(6,16), key=lambda r: ((-1 if high else 1)*table[r][col],r))[0]
            combo = tab["ids"][i][1]
            check(launch["winner"] == [i-6, combo+[0xffffffff]*(3-len(combo)),
                                      words([table[i][col]],fmt)], "winner")
            counts["winners"] += 1
            return table[i][col]

    def round_lane(v):
        return struct.unpack("<"+fmt,struct.pack("<"+fmt,v))[0]

    def strength(tab):
        return [[abs(v) if m < 3 else v for m,v in zip(metrics,r)] for r in tab]

    outcomes = {}
    for phase in PHASES:
        metrics = [2] if phase == "single" else [1,2,3,4]
        obj = p[phase]
        start = z if phase == "changed" else y
        if phase in ("changed","restored"):
            transition = "update" if phase == "changed" else "restore"
            check(event("target",transition)["target"] == words(start,storage), "replacement")
            submit(transition,obj,"unary",transition)
        submit(phase,obj,"observed","first" if phase=="replay" else phase)
        rows,selected = scores(obj,fmt,metrics,columns,start)
        actual = strength(rows)
        tested = sorted(range(16), key=lambda i: (-max(actual[i]),i))[:8]
        changed = phase=="changed"
        if negative:
            check(selected == ([1,0,3,2] if changed else [4,0,3,5]) and
                  tested[0] == (8 if changed else 0), "observed winner")
            if phase == "first":
                check(rows[0] == rows[3] and rows[0][:2] == (1,1), "positive duplicate")
        elif phase == "first":
            check(rows[2] == rows[3] and rows[2][0] < -0.8, "signed tie")
        nulls, no_low = [], []
        draws = p["draws"][phase if phase in ("changed","single") else "first"]
        check(len(draws) == 5, "draw count")
        for j, tab in enumerate(draws):
            target = shuffled(start,j)
            check(event("target",phase)["target"] == tab["target"] ==
                 words(target,storage), "shuffle")
            table, order = scores(tab,fmt,metrics,columns,target)
            submit(phase,tab,"unary",(phase,j))
            full = list(map(max,zip(*strength(table))))
            upper = list(map(max,zip(*strength(table[:6]))))
            for col,axis in enumerate(metrics):
                high = submit(phase,tab,"rank",(phase,j),axis,1,table)
                upper[col] = max(upper[col],abs(high) if axis<3 else high)
                combined = upper[col]
                if axis<3:
                    low = submit(phase,tab,"rank",(phase,j),axis,0,table)
                    combined = max(combined,abs(low))
                    if negative and not changed and j==0:
                        check(order == [1,0,3,2] and low == -1 and upper[col] < 1 and
                             [i for i,r in enumerate(table) if abs(r[col])==1] == [8],
                             "lower winner not decisive")
                check(combined==full[col], "signed reduction")
            nulls.append(full)
            no_low.append(upper)
        check(event("target",phase)["target"] == words(start,storage), "draw restore")

        def decide(maxima):
            expected = [[obj["ids"][i], [round_lane((1+sum(r[c]>=v for r in maxima))/6)
                                         for c,v in enumerate(actual[i])]] for i in tested]
            return expected,any(v<=round_lane(0.2) for _,row in expected for v in row)

        expected,signal = decide(nulls)
        check(obj["tested"]==expected and obj["decision"] is signal, "p or decision")
        if not negative:
            continue
        omitted,bad_signal = decide(no_low)
        axes = {}
        for col,metric in enumerate(metrics):
            if metric>=3:
                continue
            cutoff = actual[tested[0]][col]
            hits = [k for k,r in enumerate(nulls) if r[col]>=cutoff]
            missed = [k for k,r in enumerate(no_low) if r[col]>=cutoff]
            check(cutoff==1 and hits==([] if changed else [0]) and not missed, "signed hits")
            check(expected[0][1][col]==round_lane((1 if changed else 2)/6) and
                 omitted[0][1][col]==round_lane(1/6), "typed signed p")
            # Remove one reduction at a time, preserving every other metric.
            one_missing = [row.copy() for row in nulls]
            one_missing[0][col] = no_low[0][col]
            altered,flip = decide(one_missing)
            check(flip and altered[0][1][col] == round_lane(1/6), "one omitted projection")
            axes[str(metric)] = [len(hits),len(missed),expected[0][1][col],omitted[0][1][col]]
        check(signal is changed and bad_signal is True, "decision sensitivity")
        outcomes[phase] = dict(axes=axes,signal=signal,without_low=bad_signal)
    check(next(events,None) is None and len(generations)==len(set(generations.values())), "owner or extra")
    pairs = 157 if arm == "A" else 117
    check(counts == dict(peaks=162,executes=162,targets=32,winners=130,skipped_pairs=162-pairs,
                        copies=2*pairs,requested_bytes=100*(pairs-32)+1568,
                        syncs=pairs if backend=="rocm" else 0), "totals")
    public = {k:v for k,v in p.items() if k != "native"}
    result = dict(counts,backend=backend,precision=precision,mode=mode,native=p["native"],
                  gdb=trace["gdb"],public=digest(public),semantics=digest(semantics))
    if negative:
        result["outcomes"] = outcomes
    return result


def mutations(tag, backend, precision, arm, proof, trace):
    # Recompute semantics directly after mutation. No receipt participates.
    faults = ("peak", "generation drift", "staging", "sync", "winner", "shuffle", "p or decision")
    if tag == "S46":
        faults = ("winner", "descriptor", "p or decision", "staging", "generation drift",
                  "single winner", "single decision")
    for fault in faults:
        p,t = copy.deepcopy((proof,trace))
        events = t["events"]
        single = fault.startswith("single") or (tag == "S46" and fault == "generation drift")
        i = next(i for i,e in enumerate(events) if e["event"] == "execute"
                 and e["phase"] == ("single" if single else "first")
                 and e["rank"] == [1,2 if single else 1,0,0])
        high, peak, low = events[i-2:i+1]
        expected = fault
        if fault == "peak":
            peak["bytes"] = 64*2**20+1
        elif fault == "generation drift":
            low["g"] = peak["g"] = low["g"] + 10000
        elif fault == "staging":
            low["copies"] = high["copies"] if arm == "B" else []
        elif fault == "sync":
            low["sync"] = 1
        elif fault == "descriptor":
            old = next(e for e in events if e["event"] == "execute" and e["rows"] == 10)
            low["combo"] = peak["combo"] = old["combo"]
        elif fault.endswith("winner"):
            expected = "winner"
            if tag == "S43":
                low["winner"][0] ^= 1
            else:
                low["winner"] = high["winner"]
        elif fault == "shuffle":
            next(e for e in events if e["event"] == "target")["target"] = p["other"]
        elif tag == "S43":
            p["single"]["tested"][0][1][0] = 0.0
        elif single:
            expected = "p or decision"
            p["single"]["decision"] = True
        else:
            for phase in ("first", "replay", "restored"):
                p[phase]["tested"][0][1][0] = p["changed"]["tested"][0][1][0]
                p[phase]["decision"] = True
        try:
            inspect(tag,backend,precision,arm,p,t)
        except ValueError as exc:
            check(str(exc) == expected, ("wrong rejection",fault,str(exc)))
        else:
            raise ValueError("accepted " + fault)
    return len(faults)


def read(stream, limit, numeric=True):
    line = stream.readline(limit)
    check(line.endswith(b"\n") and len(line) < limit, "record bounds")
    data = line[:-1]
    if numeric:
        check(data.isascii() and not any(c in data for c in
              (b"/", b"\\", b"0x", b"0X", b"\r")), "observation format")
    return data


def audit(directory, raw, blob, trace, files):
    # Only for the custodian. No contents or paths from the logs are printed.
    for name, content in (("record.json",raw), ("plain.json",blob),
                          ("traced.json",blob), ("trace.json",trace)):
        check((directory/name).read_bytes() == content, "private observation")
    for name in ("plain.log", "trace.log"):
        path = directory/name
        check(path.stat().st_size <= 2**20 and sha(path.read_bytes()) == files[name], "log hash")


def guard_index(pairs, run):
    raw = (ROOT/"guards.json").read_bytes()
    check(sha(raw) == "4621cd5dfc9c3ca4f7a9eb961336421965d9c561dfea024ec263f8052dc56048",
          "guard index")
    data = json.loads(raw)
    check(len(data)==45 and {k:r["rc"] for k,r in data.items() if r["rc"]}
          == {"s46wb":75, "s46rocm-mixed-B-k1":1} and data["s46wb2"]["rc"]==0,
          "guard attempts")
    for pair in pairs:
        prefix = pair["fixture"].lower()+pair["backend"]+"-"+pair["precision"]+"-"
        def successful(role):
            entries = [g for k,g in data.items() if k.startswith(prefix+role+"-") and g["rc"]==0]
            check(len(entries)==1, "guard coverage")
            return entries[0]
        for arm in ARMS:
            g = successful(arm)
            check(g["record"]==pair[arm] and g["clients"]==[pair["fixture"]=="S46"]*2
                  and g["cuda_nonzero"]==[True,True] and len(g["amd_busy"])==2, "guard context")
        check(successful("compare")["pair"]==[pair["A"],pair["B"]], "guard comparison")
        if pair["fixture"]=="S46":
            check(successful("mutations")["rejected"]==5, "guard mutations")
    if run:
        from ast import literal_eval
        for name,g in data.items():
            path = run/(name+".log")
            check(path.stat().st_size < 65536, "guard size")
            raw = path.read_bytes()
            check(sha(raw)==g["sha256"], "outer receipt")
            lines = raw.splitlines()
            a,b = (literal_eval(v.decode()) for v in (lines[0],lines[-1]))
            check((a["event"],b["event"],b["rc"])==("start","finish",g["rc"]), "guard events")
            if "record" in g:
                check(json.loads(lines[1])["record"]==g["record"] and
                      [bool(v["compute"]) for v in (a,b)]==g["clients"] and
                      [int(v["amd_busy"]) for v in (a,b)]==g["amd_busy"] and
                      [float(v["cuda"].split(",")[0])>0 for v in (a,b)]==g["cuda_nonzero"],
                      "guard fields")


def main(args):
    roots, show, run = {}, None, None
    if len(args) in (3,4) and args[0] == "--audit":
        roots = dict(zip(HARNESS,map(Path,args[1:3]),strict=True))
        run = Path(args[3]) if len(args)==4 else None
    elif len(args) == 3 and args[0] == "--source":
        show = args[1:]
    elif args:
        raise SystemExit("replay.py [--audit DIR43 DIR46 [RUN] | --source S43|S46 NAME]")

    anchors = manifest()
    proof = binary_proof()
    common = None
    pairs, rejected = [], 0
    with gzip.open(ROOT/"records.jsonl.gz","rb") as stream:
        for tag,backend,precision in product(HARNESS,PAYLOAD,LANES):
            sides, receipts = [], []
            for arm in ARMS:
                name = "-".join((backend,precision,arm,"k1"))
                raw = read(stream,4096)
                check(next(anchors,None) == [sha(raw),f"{tag}/{name}/record.json"], "receipt")
                receipts.append(sha(raw))
                r = json.loads(raw)
                blob, trace = read(stream,65536), read(stream,220000)
                files, info = r["files"],r["info"]
                check(set(files) == {"plain.json","traced.json","trace.json","plain.log","trace.log"}
                      and sha(blob)==files["plain.json"]==files["traced.json"] and
                      sha(trace)==files["trace.json"],"observation hashes")
                if roots:
                    audit(roots[tag]/name,raw,blob,trace,files)
                p,t = json.loads(blob),json.loads(trace)
                check((r["arm"],p["backend"],p["precision"])==(arm,backend,precision)
                      and (*info["source"],p["native"])==ARMS[arm]
                      and (info["wheel"],info["receipt"])==BUILDS["A" if arm=="A" else tag]
                      and info["payload_source"]==["31bb70ca9c4eb174a29b1bc20ab3bbede72f46bb",
                          "a7cac9648e5c434aed05d7aee46b03b20dc48d41"]
                      and info["payload"]==PAYLOAD[backend] and p["payload"]==info["payload"][0]
                      and info["harness"]==HARNESS[tag], "artifacts")
                env = [r["env"],r["kernel"],r["loader"],info["python"],info["gdb"]]
                if common is None:
                    common = env
                check(env==common and p["affinity"]==[2] and p["python"]=="3.15.3"
                      and p["numpy"]=="2.5.5" and t["gdb"]=="17.1"
                      and r["minimum_sampled_free"]>=4.42*2**30 and
                      all(v=="1" if k.endswith(("_THREADS","_JOBS","_LEVEL")) else v is None
                          for k,v in r["env"].items()),"environment")
                result = inspect(tag,backend,precision,arm,p,t)
                check(result==r["result"], "reconstructed receipt")
                if not show and (tag=="S46" or name=="rocm-mixed-B-k1"):
                    rejected += mutations(tag,backend,precision,arm,p,t)
                sides.append(result)
            a,b = sides
            check(a["semantics"]==b["semantics"] and a["public"]==b["public"] and
                  a.get("outcomes")==b.get("outcomes"),"A/B mismatch")
            saved = {k:a[k]-b[k] for k in ("copies","requested_bytes","syncs")}
            check(saved==dict(copies=80,requested_bytes=4000,syncs=40 if backend=="rocm" else 0),
                  "difference")
            pairs.append(dict(fixture=tag,backend=backend,precision=precision,mode=b["mode"],
                              A=receipts[0],B=receipts[1],saved=saved,
                              public=b["public"],semantics=b["semantics"]))
        harness = sources(json.loads(read(stream,131072,False)), roots)
        check(next(anchors,None) is None and not stream.read(1), "unexpected trailing data")
    guard_index(pairs,run)
    if show:
        tag,name = show
        check(tag in harness and name in harness[tag], "unknown source")
        sys.stdout.buffer.write(harness[tag][name].encode())
        return
    check(len(pairs)==12 and rejected==91, "incomplete replay")
    for pair in pairs:
        print(json.dumps(pair,sort_keys=True))
    print(json.dumps(dict(S46=proof,pairs=len(pairs),records=2*len(pairs),
                          rejected=rejected,private_audit=bool(roots),guard_audit=bool(run)),sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
