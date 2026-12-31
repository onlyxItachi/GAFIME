"""Reconcile the scalar and CUDA mixed MI96 tables and warp event summaries."""
from collections import Counter
from decimal import Decimal
from itertools import chain, repeat
import re


DEVICE = ("device,0,NVIDIA GeForce RTX 4060 Laptop GPU,sm_89,runtime=13050,driver=13050,"
          "profile=mixed,bins=96,logical_only=1,site_pairs=sites/lanes")
PATTERNS = "uniform zero90 zero98 rotating24 lag32".split()
ORDERS = "original negative_first trap_middle trap_warp8 trap_stripe8".split()
FULL = [(p, o, 256) for p in PATTERNS for o in (ORDERS if p in PATTERNS[:3] else ORDERS[:1])]
SMALL = [(p, "natural", t) for t in (128, 256) for p in
         "tiny23 carry_tail election_loss lag32_short invalid_cut".split()]
TIGHT = [("tight", o, t) for t in (128, 256) for o in ("overlap", "disjoint", "fixed_lane")]
ARMS = ("direct", "staged", "periodic")
BREAKDOWN = "fallback cold drain tail spill low high".split()
COMMON = "rounds checkpoints matches confirmations kept flushes hot_pairs".split()
CASE = "threads rows arity candidates device_bytes table_tag input_tag".split()
EVENT = ["threads", "mode", "sites", "lanes", *COMMON, "votes", "windows",
         *BREAKDOWN, "table_with_guards", "trace_with_guards"]
VERIFY = ["threads", "score_tag", "max_abs"]
FOOTER = "cases launches tables scores warps max_abs".split()


def pairs(names):
    return [name + "_" + unit for name in names for unit in ("sites", "lanes")]


HOST = ["pattern", "input", "threads", "rows", "candidates", "warp_records", "rounds",
        "hot_flushes", "hot_pairs", *pairs(ARMS), "table_tag", "input_tag", "table_with_guards",
        "mode8_trace_with_guards", "mode9_trace_with_guards"]
EPOCH = ["pattern", "input", "policy", "table_tag", "input_tag", "warps", *COMMON[:5],
         "selected_windows", "hot_flushes", "hot_pairs", "hot_fraction", "election_ballots",
         "reduce_shuffles", "staged_votes", "periodic_windows", *pairs(["mode2", *ARMS, *BREAKDOWN]),
         *pairs(["max_warp_" + a for a in ARMS])]


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def checksums(words):
    tag = 14695981039346656037
    for word in words:
        tag = ((tag ^ word) * 1099511628211) & 0xffffffffffffffff
    return f"{tag:016x}"


def as_int(value):
    require(re.fullmatch(r"0|[1-9][0-9]{0,9}", value) and int(value) <= 0xffffffff, value)
    return int(value)


def kv(items, expected):
    # The producers use a fixed, unquoted grammar. Reject repeated and reordered names.
    names, values = zip(*(item.split("=") for item in items), strict=True)
    require(list(names) == expected, ("field order", names))
    result = {}
    for k, v in zip(names, values, strict=True):
        if k.endswith(("_tag", "_guards")):
            require(re.fullmatch("[0-9a-f]{16}", v), k)
        elif k == "max_abs":
            require(re.fullmatch(r"0|[1-9](?:\.[0-9]{1,7})?e-[0-9]{2}", v)
                    and Decimal(v) <= Decimal("3e-13"), k)
        elif k in BREAKDOWN:
            s, n = map(as_int, v.split("/"))
            require(s <= n <= 32 * s, (k, s, n))
            v = (s, n)
        else:
            v = as_int(v)
        result[k] = v
    return result


def geometry(key):
    p, o, t = key
    if key in FULL:
        return 81923, 2, 276, 32, 81923 * 276
    if key in TIGHT:
        return 16*t + 32, 1, 1, 1, (51 if o == "fixed_lane" else 36)
    n, arity, missing = {
        "tiny23": (23, 1, 3),
        "carry_tail": (32*t + 5, 1, 3 * (52*(t//128) + 2*(t//32))),
        "election_loss": (49*t + 7, 1, 0),
        "lag32_short": (65*t + 3, 2, 0),
        "invalid_cut": (16*t + 19, 2, 10),
    }[p]
    return n, arity, 3, arity + 2, 3*n - missing


def tight(key, case, a, b):
    # No standalone host rows for these fixtures. Rebuild the only live warp,
    # its neighbours' failed elections, the two occupied cells and all padding.
    _, order, t = key
    w = t // 32
    cold = 17 if order == "fixed_lane" else 2
    drains = 0 if order == "disjoint" else cold - 1
    y = [0x7fc00000] * (16*t + 32)
    for i in (0, 16):
        y[i*t:i*t+17] = [0] * 17
    for i in (range(17) if cold == 17 else (0,16)):
        y[i*t + 31 - int(i == 16 and order == "disjoint")] = 0x3f800000
    joint = [34] + [0] * 9214 + [cold]
    marginal = [34] + [0] * 94 + [cold]
    guard = 0xa5a5a5a5
    require(case["input_tag"] == checksums(y) and
            case["table_tag"] == checksums([34+cold, *joint]), (key, "tight tags"))
    table = [34+cold, *marginal, *marginal, *joint]
    require(a["table_with_guards"] == checksums(chain([guard], table, repeat(guard, 9410))),
            (key, "tight table"))
    for e in (a, b):
        stage = e is a
        trace = [17, 2, 1, 1, 1, 1, 34, 16 if stage else 0, 0 if stage else 3, 0, 0, cold, cold]
        trace += ([drains, drains, 1, cold-drains] + [0]*6 if stage else
                  [0]*4 + ([12, 12, 3, 3, 2, 2] if cold == 17 else [0, 0, 2, 2, 0, 0]))
        idle = [16, 1, 1] + [0]*20
        words = chain(repeat(guard, 23), trace, idle*(w-1), repeat(guard, 23*(w+1)))
        require(e["trace_with_guards"] == checksums(words), (key, "tight trace"))
        totals = [e[k] for k in COMMON + ["votes", "windows"]]
        totals.extend(chain.from_iterable(e[k] for k in BREAKDOWN))
        require(totals == [x + (w-1)*z for x,z in zip(trace, idle, strict=True)], (key, "tight totals"))


def check_case(key, case, a, b):
    p, order, t = key
    n, arity, c, columns, finite = geometry(key)
    w = t // 32
    size = (4*(columns*n+n+columns + 3+c*arity + 2+(c+1)*9409)
            + 92*(2+(c+1)*w) + 8*(2+(c+1)*3))
    require((case["rows"], case["arity"], case["candidates"], case["device_bytes"])
            == (n, arity, c, size) and size < 32*1024*1024, (key, "geometry"))
    require((a["mode"], b["mode"]) == (8, 9) and all(
        a[k] == b[k] for k in COMMON + ["fallback", "cold", "table_with_guards"]), (key, "pair"))
    rounds = c*((n+31)//32)
    checks = c*sum((n-i+16*t-1)//(16*t) for i in range(0,t,32))
    h, mass, kept = a["flushes"], a["hot_pairs"], a["kept"]
    require(a["rounds"] == rounds and a["checkpoints"] == checks == a["matches"] + kept
            and kept <= a["confirmations"] <= h+kept <= checks
            and 17*h <= mass and (mass > 0) == (h > 0), (key, "elections"))
    require(not a["windows"] and not b["votes"] and h+kept <= b["windows"] <= 2*(h+kept)
            and b["low"][0] <= b["windows"] and b["high"][1] <= b["low"][1]
            and all(a[k] == (0,0) for k in ("spill","low","high"))
            and all(b[k] == (0,0) for k in ("drain","tail")), (key, "mode separation"))
    require(a["fallback"][1] + a["cold"][1] + mass == finite
            and a["fallback"][0] + a["votes"] + h <= rounds
            and a["cold"][0] <= a["votes"] + h, (key, "pair conservation"))
    if key in TIGHT:
        tight(key, case, a, b)
    elif order in ("original", "natural"):
        require(case["input_tag"] == checksums(range(n)), (key, "natural order"))
    result = dict(pattern=p, input=order, threads=t, rows=n, candidates=c, warp_records=w*c,
                  rounds=rounds, hot_flushes=h, hot_pairs=mass, table_tag=case["table_tag"],
                  input_tag=case["input_tag"], table_with_guards=a["table_with_guards"],
                  mode8_trace_with_guards=a["trace_with_guards"],
                  mode9_trace_with_guards=b["trace_with_guards"])
    for arm, event, parts in (("direct", a, ["cold"]), ("staged", a, ["drain", "tail"]),
                              ("periodic", b, ["spill", "low", "high"])):
        for i, unit in enumerate(("sites", "lanes")):
            count = h + event["fallback"][i] + sum(event[k][i] for k in parts)
            expected = finite - mass + h if i else None
            require((count == expected if i else count <= rounds + h)
                    and (arm == "direct" or count == event[unit]), (key, arm, unit))
            result[arm + "_" + unit] = count
    return result


def previous(epoch, header, paired):
    # The original replay printed per-warp maxima. The current CSV does
    # not, so those six fields can only be compared to the C++ constants.
    rows = epoch.splitlines()
    require(rows[0].split(",") == EPOCH and len(rows) == 69, "epoch77 roster")
    embedded = header
    for i, (key, values) in enumerate(zip(FULL, embedded, strict=True)):
        p, o, _ = key
        r, a, b = paired[key]
        for j, policy in enumerate(("once", "epoch16", "epoch32", "carry16")):
            fields = rows[1 + 4*i + j].split(",")
            require(fields[:5] == [p, o, policy, r["table_tag"], r["input_tag"]]
                    and len(fields) == len(EPOCH), (key, "epoch roster"))
        data = dict(zip(EPOCH, fields, strict=True))
        finite = r["rows"] * r["candidates"]
        fraction = (r["hot_pairs"] * 100000000 + finite//2)//finite
        require(data["hot_fraction"] == f"0.{fraction:08d}", (key, "hot fraction"))
        data["hot_fraction"] = str(fraction)
        require(list(values[:4]) == [p, o, r["table_tag"], r["input_tag"]]
                and values[4] == [as_int(data[k]) for k in EPOCH[5:]],
                (key, "embedded epoch receipt"))
        require(a["fallback"][0] + a["votes"] + a["flushes"] == r["rounds"],
                (key, "all finite rounds"))
        counts = [r["warp_records"], *(a[k] for k in COMMON[:5]), a["flushes"] + a["kept"],
                  a["flushes"], a["hot_pairs"], fraction, a["matches"] + a["confirmations"],
                  5*a["flushes"], a["votes"], b["windows"], r["rounds"], finite,
                  *(r[k] for k in pairs(ARMS))]
        for name in BREAKDOWN:
            counts.extend((a if name in BREAKDOWN[:4] else b)[name])
        for name, count in zip(EPOCH[5:-6], counts, strict=True):
            require(as_int(data[name]) == count, (key, name, count))


def reconcile(host, gpu, epoch, header):
    lines = gpu.splitlines()
    roster = SMALL + TIGHT + FULL
    require(lines[0] == DEVICE and len(lines) == 2 + len(roster)*4, "device or GPU roster")
    matched, tags = {}, {}
    candidates = warps = 0
    worst = "0"
    for i, key in enumerate(roster):
        records = []
        for j, (kind, schema) in enumerate((("case", CASE), ("events", EVENT), ("events", EVENT),
                                            ("verified", VERIFY))):
            fields = lines[1+4*i+j].split(",")
            require(fields[:3] == [kind, *key[:2]], (key, kind, "record"))
            data = kv(fields[3:], schema)
            require(data["threads"] == key[2], (key, kind, "threads"))
            records.append(data)
        case, a, b, verification = records
        result = check_case(key, case, a, b)
        candidates += result["candidates"]
        warps += result["warp_records"]
        worst = max(worst, verification["max_abs"], key=Decimal)
        group = (key[0], result["table_tag"])
        fingerprint = (result["table_with_guards"], verification["score_tag"], verification["max_abs"])
        require(tags.setdefault(group, fingerprint) == fingerprint, (key, "same table"))
        if key not in TIGHT:
            matched[key] = result, a, b
    footer = lines[-1].split(",")
    require(footer[0] == "PASS" and kv(footer[1:], FOOTER) ==
            dict(cases=len(roster), launches=len(roster)*7, tables=candidates*2,
                 scores=candidates*7, warps=warps*2, max_abs=worst), "GPU totals")
    rows = host.splitlines()
    require(rows[0].split(",") == HOST, "host header")
    for key, line in zip(SMALL + FULL, rows[1:], strict=True):
        values = matched[key][0]
        for field, value in zip(HOST, line.split(","), strict=True):
            require(value == str(values[field]), (key, field, value, values[field]))
    previous(epoch, header, matched)
    lower = Counter()
    for key in FULL:
        r = matched[key][0]
        a, b = r["staged_sites"], r["periodic_sites"]
        lower["equal" if a == b else ("staged" if a < b else "periodic")] += 1
    return dict(status="PASS", paired_cases=len(matched), host_columns=len(HOST),
                paired_mode_records=2*len(matched), full_carry16_cases=len(FULL),
                full_lower_logical_sites=dict(lower), extra_tight_cases=len(TIGHT),
                paired_candidates_per_mode=sum(r[0]["candidates"] for r in matched.values()),
                paired_warp_records_per_mode=sum(r[0]["warp_records"] for r in matched.values()),
                gpu=kv(footer[1:], FOOTER))
