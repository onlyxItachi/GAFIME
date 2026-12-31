"""Cross-check the raw CUDA probe summaries, scalar totals and code inventory."""
from csv import DictReader
from decimal import Decimal
import json
import math
import re
import struct

from paired import (ARMS, BREAKDOWN, DEVICE, EPOCH, FULL, ORDERS, PATTERNS,
                    as_int, checksums, pairs, reconcile, require)


PROFILES = ("fp32", "mixed", "fp64")
BINS = (2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
ARMS_BY_REV = {"70": ("default70", "axis", "joint", "joint_runs"),
               "74": ("default74", "first", "hot_direct", "staged", "onepass"),
               "78": ("default78", "carry", "packed")}


def fields(row, names):
    parts = [v.split("=") for v in row]
    require(all(len(kv) == 2 for kv in parts) and [k for k, _ in parts] == names.split(), names)
    return dict(parts)


def epochs(records):
    """Rebuild cost arithmetic for all four policies and each worst-order envelope."""
    policies = {"once": 2208, "epoch16": 44436, "epoch32": 22356, "carry16": 44436}
    reader = DictReader(records["epochs.csv"].splitlines())
    require(reader.fieldnames == EPOCH, "epoch headers")
    index, total = {}, 276*81923
    keys = [(p, o, v) for p, o, _ in FULL for v in policies]
    for key, row in zip(keys, reader, strict=True):
        p, o, policy = key
        require(tuple(row[k] for k in EPOCH[:3]) == key, key)
        nums = {k: as_int(row[k]) for k in EPOCH[5:] if k != "hot_fraction"}
        h, hot = nums["hot_flushes"], nums["hot_pairs"]
        kept = nums["kept"]
        require((nums["warps"], nums["rounds"], nums["mode2_sites"], nums["mode2_lanes"])
                == (2208, 706836, 706836, total), key)
        require(nums["matches"]+kept == nums["checkpoints"] == policies[policy]
                and nums["selected_windows"] == h+kept and h <= nums["matches"]
                and kept <= nums["confirmations"] <= h+kept
                and (policy == "carry16" or not nums["confirmations"])
                and nums["election_ballots"] == nums["matches"]+nums["confirmations"]
                and nums["reduce_shuffles"] == 5*h, (key,"votes"))
        require(17*h <= hot and hot+nums["cold_lanes"]+nums["fallback_lanes"] == total
                and row["hot_fraction"] == f"{hot/total:.8f}"
                and nums["fallback_sites"] + nums["staged_votes"] + h == nums["rounds"],
                (key,"population"))
        for name in BREAKDOWN:
            sites, lanes = (nums[k] for k in pairs([name]))
            require(sites <= lanes <= 32 * sites, (key, name))
        for arm, sources in zip(ARMS, (["cold"], ["drain","tail"], ["spill","low","high"]), strict=True):
            for unit in ("sites","lanes"):
                value = nums[f"{arm}_{unit}"]
                require(value == h + sum(nums[f"{k}_{unit}"] for k in ["fallback",*sources])
                        and (value == total-hot+h if unit == "lanes" else value <= nums["rounds"]+h)
                        and 0 < nums[f"max_warp_{arm}_{unit}"] <= value, (key,arm,unit))
        index[key] = {**row, **nums}
        if policy == "carry16":
            reset = index[p,o,"epoch16"]
            require(all(nums[k] == reset[k] for k in ["hot_pairs","selected_windows","periodic_windows",
                        "cold_sites","fallback_lanes"])
                    and reset["staged_votes"]+kept == nums["staged_votes"]
                    and all(nums[k]+kept == reset[k] for k in
                            ["direct_sites","periodic_sites","hot_flushes"]), (key,"renewal"))
    worst = []
    for pattern in PATTERNS:
        for policy in policies:
            orders = [o for p,o,_ in FULL if p == pattern]
            values = []
            for metric in pairs(ARMS):
                winner = max(orders, key=lambda o: index[pattern,o,policy][metric])
                values.append(f"{metric}={index[pattern,winner,policy][metric]}@{winner}")
            worst.append(",".join(["worst",pattern,policy,*values]))
    require(records["worst.csv"].splitlines() == worst, "worst orders")
    return index


def oracle(rows, suite):
    lines = rows.splitlines()
    require(lines[:2] == [DEVICE.split(",profile=")[0]+",parent=b9fd8b98,current=02c795fe",
                          "saturation,axis=4,joint=2,pushes=18"], "oracle device")
    roster = []
    for p in (("mixed",) if suite == "small" else PROFILES):
        for t in (128,256):
            # Name, rows, arity and bins from the probe's dispatch list.
            cases = [("one-lane",9*t+32,1,96),("gaps",29*t+7,5,33),("tiny",512,1,17),
                     ("short",17,1,4),("invalid",t+3,1,95),("slots",8*t+5,1,96)]
            if suite == "checkpoint":
                cases = [("checkpoint",48*t+3,1,96)]
            elif suite == "all":
                cases += [("skew",71*t+3,2,96),("dense",9216,1,96),("edges",288,1,95),
                          ("edges-small",12,1,3),("gaps-96",31*t-11,3,96),
                          ("gaps-31",37*t+19,2,31),("huge",2*t+3,1,65),
                          ("overflow",7*t+1,2,63),("singleton",t-1,1,7),
                          ("flat-x",t+1,1,96),("flat-y",t+1,3,5)]
            roster.extend((p,t,*c) for c in cases)
    tables = cells = 0
    largest = Decimal(0)
    parsed = {}
    for key, line in zip(roster, lines[2:-1], strict=True):
        p,t,name,n,a,b = key
        row = line.split(",")
        require(row[:3] == ["case",p,name], key)
        r = fields(row[3:], "threads arity bins static rows finite max_abs modes parent_bits device_bytes")
        specialization = "0/96" if b == 96 else ("1/4" if p == "mixed" and b == 4 else "0/0")
        require([as_int(r[k]) for k in ("threads","rows","arity","bins")] == [t,n,a,b]
                and r["static"] == specialization and r["modes"] == "02689", key)
        size = ((8 if p == "fp64" else 4)*((a+3)*n + a+2)
                + 4*(3+3*a+2+4*(1+b*(2+b))) + (4 if p == "fp32" else 8)*14)
        require(size == as_int(r["device_bytes"]) < 2**21, (key, "allocation"))
        valid = list(map(as_int,r["finite"].split("/")))
        require(len(valid) == 3 and valid[0] == valid[1] and max(valid) <= n, (key,"pairs"))
        expected = {"invalid":0, "singleton":1, "checkpoint":48*17+6+3+2+3, "one-lane":9,
                    "slots":n-52*(t//128)-2*(t//32)}
        if name in expected:
            require(valid == [expected[name]]*3, key)
        words = r["parent_bits"].split("/")
        fmt = ">f" if p == "fp32" else ">d"
        require(len(words) == 3 and words[0] == words[1], (key,"tied descriptors"))
        for j,w in enumerate(words):
            require(re.fullmatch("[0-9a-f]{16}",w)
                    and (p != "fp32" or w.startswith("00000000")), (key,"word"))
            v, = struct.unpack(fmt, bytes.fromhex(w)[-struct.calcsize(fmt):])
            early = name in ("invalid","singleton","flat-y") or (name == "flat-x" and j < 2)
            require(math.isfinite(v) and v >= 0 and (not early or v == 0), key)
            if name == "checkpoint":
                # 17 agreeing lanes per round. The three final positions
                # and eleven cold votes populate the remaining corners.
                terms = (m*math.log(830*m/((821,9)[k//2]*(552,278)[k%2]))
                         for k,m in enumerate((549,272,3,6)))
                score = (math.fsum(terms)-0.5)/(830*math.log(2))
                require(abs(v-score) <= (2e-6 if p=="fp32" else 3e-13), "checkpoint score")
            if not early:
                tables += 5
                cells += 5*b*(b+2)
        delta = Decimal(r["max_abs"])
        require(0 <= delta <= Decimal("2e-6" if p == "fp32" else "3e-13"), (key,"score"))
        largest = max(largest, delta)
        parsed[p,t,name] = r
    n = len(roster)
    footer = lines[-1].split(",")
    require(footer[:2] == ["PASS",suite], suite)
    totals = fields(footer[2:], "cases mi_launches scores observed_launches observed_tables observed_cells early_returns max_abs")
    # Case errors print five significant digits, the footer prints six.
    bound = Decimal("0.000055").scaleb(largest.adjusted())
    require(abs(Decimal(totals.pop("max_abs"))-largest) <= bound and list(map(as_int,totals.values()))
            == [n,n*11,n*33,n*5,tables,cells,n*15-tables], (suite, "summary"))
    return parsed


def warp(text, suite, grid, scores, controls):
    lines = text.splitlines()
    require(lines[0] == DEVICE, "warp device")
    keys = [("slots","natural",t) for t in (128,256)]
    if suite == "all":
        keys.extend((p,o,256) for p in PATTERNS[:3] for o in ORDERS[:2])
    require(len(lines) == 2+4*len(keys), "warp length")
    worst, count, warps = Decimal(0), 0, 0
    for i,key in enumerate(keys):
        p,o,t = key
        small = p == "slots"
        n,c = (8*t+5,3) if small else (81923,276)
        count += c
        warps += c*(t//32)
        items = []
        for j,(kind,schema) in enumerate((
                ("case","threads rows arity candidates device_bytes table_tag order_tag"),
                *(("events","threads mode sites updates rounds elections selected hot_pairs hot_writes "
                            "overflow_votes fallback cold_demand drain tail missing20 past20 trace_tag"),)*2,
                ("verified","threads modes raw_and_observed score_tag max_abs"))):
            row = lines[1+i*4+j].split(",")
            require(row[:3] == [kind,p,o], key)
            m = fields(row[3:], schema)
            require(as_int(m["threads"]) == t, key)
            items.append(m)
        dim,d,s,v = items
        require(as_int(dim["rows"]) == n and as_int(dim["candidates"]) == c
                and as_int(dim["arity"]) == (1 if small else 2)
                and 0 < as_int(dim["device_bytes"]) < 2**25, key)
        require(v["modes"] == "024567" and v["raw_and_observed"] == "1"
                and 0 <= Decimal(v["max_abs"]) <= Decimal("3e-13"), key)
        worst = max(worst, Decimal(v["max_abs"]))
        require(all(d[k] == s[k] for k in ("updates","rounds","elections","selected","hot_pairs",
                "hot_writes","fallback","cold_demand")), (key,"election modes"))
        if small:
            ref = controls["mixed",t,"slots"]
            finite = sum(map(as_int,ref["finite"].split("/")))
            require(v["score_tag"] == checksums(int(w,16) for w in ref["parent_bits"].split("/"))
                    and int(s["missing20"]) > 0 and int(s["past20"]) > 0, (key,"slots"))
        else:
            finite = n*c
            prior = grid[p,o,"once"]
            require((dim["table_tag"],dim["order_tag"]) == (prior["table_tag"],prior["input_tag"])
                    and v["score_tag"] == scores[p,o], (key,"join"))
            require(as_int(s["overflow_votes"]) == prior["staged_votes"]
                    and as_int(s["selected"]) == prior["hot_flushes"], (key,"once"))
        for mode,m in ((5,d),(6,s)):
            require(as_int(m["mode"]) == mode and as_int(m["rounds"]) == c*((n+31)//32)
                    and as_int(m["elections"]) == c*(t//32), key)
            parts = [tuple(map(as_int,m[k].split("/"))) for k in ("fallback","cold_demand","drain","tail")]
            require(all(a <= b <= 32*a for a,b in parts), key)
            base,cold,drain,tail = parts
            h = as_int(m["hot_writes"])
            require(h == as_int(m["selected"]) and base[1]+cold[1]+as_int(m["hot_pairs"]) == finite
                    and base[1]+cold[1]+h == as_int(m["updates"]), (key,"finite"))
            if mode == 5:
                require(drain == tail == (0,0) and m["overflow_votes"] == "0", key)
            else:
                require(drain[1]+tail[1] == cold[1], (key,"drains"))
            sites = h + base[0] + (cold[0] if mode == 5 else drain[0]+tail[0])
            require(sites == as_int(m["sites"]), key)
            if not small:
                arm = "direct" if mode == 5 else "staged"
                require(prior[arm+"_sites"] == sites and prior[arm+"_lanes"] == int(m["updates"]), key)
    footer = lines[-1].split(",")
    require(footer[:2] == ["PASS",suite], suite)
    totals = fields(footer[2:], "cases launches tables joint_cells marginal_cells score_words warp_records max_abs")
    require(Decimal(totals.pop("max_abs")) == worst and list(map(as_int,totals.values()))
            == [len(keys),len(keys)*12,count*6,count*6*9216,count*6*192,count*12,warps*2],
            (suite,"warp totals"))


def validate(records):
    pairing = reconcile(records["host.csv"], records["carry-all.csv"], records["epochs.csv"],
                        json.loads(records["anchors.json"]))
    grid = epochs(records)
    controls = oracle(records["oracle-all.csv"], "all")
    small = oracle(records["oracle-small.csv"], "small")
    require(all(controls[k] == v for k,v in small.items()), "oracle subset")
    checkpoint = oracle(records["oracle-checkpoint.csv"], "checkpoint")
    require(all(checkpoint[p,128,"checkpoint"]["parent_bits"] == checkpoint[p,256,"checkpoint"]["parent_bits"]
                for p in PROFILES), "checkpoint geometry")
    scores = {}
    for line in records["carry-all.csv"].splitlines():
        if line.startswith("verified,") and line.split(",")[1] in PATTERNS:
            _, p,o,_,score,_ = line.split(",")
            scores[p,o] = score.split("=")[1]
    for suite in ("small","all"):
        warp(records["warp-"+suite+".csv"], suite, grid, scores, controls)
    for name, footer in (("carry","PASS,cases=16,launches=112,tables=72,scores=252,warps=432,max_abs=1.5449881e-16"),
                         ("warp",None)):
        short = records[name+"-small.csv"].splitlines()
        require(short[:-1] == records[name+"-all.csv"].splitlines()[:len(short)-1]
                and (not footer or short[-1] == footer), name+" sanitizer subset")
    return pairing
