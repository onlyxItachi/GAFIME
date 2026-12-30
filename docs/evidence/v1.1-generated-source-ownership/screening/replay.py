"""B48 recorded host allocation checks. No engine imports or execution of stored code."""
import argparse
import ast
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import lzma
import math
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parent
ARCHIVE = "8f0d1865284c1d34f20de07da000fc1482a2490d08a3cd6e9b61537ab57092a0"
GUARDS = "892cd4c086012a2983528cc6e90f875014c9bc30dbb90f5917dc3095d41d1ab9"
MANIFEST = "3796a4d05d1575c36fab9f01fec9f70b073a9fd9a7decd37ab9440d8d98c6ab8"
PRIOR = "dc845959e788a019ab7a85cdf5890467e54692abe6ef3675ba554da3c323cb0d"
OBSERVER = "7a72b0262ceed0ec1c6a5eaa72f6a0b3d1d1e4e4e098853de7b0c05e15878f4e"
PACKAGE = "9ebdcd36878b0f53b248eca2b296b2df0a0794305b957814892d0a66c4bcc2d4"
ENV = "81ecbac79e51acef64fff6bde49cbe3876785ea2e21ddaa1546172f5ef023603"
TOOLS = "452083cfdea4e5913411f77843885b7a0b7f9199e4f9348707c21a4654ba40ce"
BSRC = "aca03ee518af1644fc9470ffc2f886ebd140b8208b35c5606a2cbc88241acb4f"
CSRC = "b4615bb5369b49bdaa7e27c004d29db90244798abde919c8e3e4d61ea64badea"
CPATCH = "e5f2ce423a9c3586ac47d1ae8ae14ca1652fee56a94ffb0fceb106ea0e04adc3"
DSO = "31bb70ca9c4eb174a29b1bc20ab3bbede72f46bb"
DSO_TREE = "a7cac9648e5c434aed05d7aee46b03b20dc48d41"
DSO_ARCHIVE = "afa34b584816687d51328ba233e35f761fff541f70ef00f58f9169df47d3e569"
DSOS = {"cuda": ("fbf6010dfe988abb8e11744b3f9235d693e44d83c4fa22d8ee29e4f78b65fa4f",
                 "350d61e24f7a9a5f3fb480dce76f98d86d84349c5ac8bc27fd7f3576e154528b"),
        "rocm": ("e6bc03e5ae2dbf3727b048ab41125b28775a15933faeff618a0846bd66d9f195",
                 "76ac34dc7d55155bbf5ea55f7c624f9f5c47c0361774ab63fada3d40008a9964")}
FIELDS = ("source", "tree", "archive", "receipt", "wheel", "extension")
PINS = {
    "A": ("204dd5c5eeaec4c5f68b6d70887c05d317d0bf34",
          "cb61e2625609132bae9d65cacbd8a646888fbe06",
          "7c08dde6f7ed6981d5ad12971fb2e2d8053d0f5ce3c4b3940aeec9a917d3fe93",
          "70aff2433acd2dc040891e8a2c00c69e289bc52561e34a8170e1666012ad44a2",
          "55d7235e379852f191d6c0f3e2d5193ca2795978cb17e373f7e773f1efaff270",
          "ad4785e3c211d68430d6ecbbb3057e0e3e1f4a6097127cec5b072e3dd62d3aba"),
    "B": ("f40ace4829be4bf6a72ae7a55ed977b7bc3e841e",
          "e8ff4799362d9b1f5cc0e7a95e03b782b845d7e0",
          "e6098c3a819bec37f2cdc4931f288b2c4b641887b2c6c70916f937b4f3ae9881",
          "9eb4e3b226c02842cdd41320588164b28cede0113898113db3cb23f80d8218a7",
          "3bdca7bc06c91f6b14e2e9499fba61cba7c7f1e33441891771e3b82ff895d3ca",
          "ed17313aa7f159c787019ab62ad87a55ef964d1e2ede0cdd2b2cfdb2ae19d2b0"),
    "C": ("ed92e51b23259042c09d15f3182f9a788b138d6e",
          "91b5f1893e406772f98c0c15fce5c1131fe0078f",
          "d81957863fdf6847c174637349c8d20cb674aaefd5737fcac261d4793fcb84f6",
          "c22a442285f6fee67123acf0672fd6fda8f3140bbe0e00320aa41905bf697edf",
          "b3433a064f0624ac0b4f531e9b1e8b5f9bc4531ffe802b48716751dafa859e6c",
          "e8fe33356ceaed12b32e588ddfe4f8d42679c6dc8dac1f25786d4ab4a5f5484a"),
}
OUTPUTS = {
    "core": "f73bb7d543b204adb6ca9ad43ce90006dd06ddb5fa75659b7ccc3dc49e097128",
    "cuda": "c2c3b738858b18baf59362cffda23e9834b9ca9f7aba232fe99a17d8c015e53c",
    "rocm": "6ff04cefcdd77eedda8b533db046b99387944eda71c98573ca97fdf6c4644492",
}
ORDER = {f"b48{a.lower()}{suffix}": (a, backend) for backend, suffix in
         (("core", "c1"), ("cuda", "u1"), ("rocm", "rh1")) for a in "ABC"}
EXCLUDED = {"b47ac1": "shuffle length", "b48br1": "resource gate",
            "b48br2": "resource gate", "b48br3": "worker affinity"}
FILES = ("counter.c", "worker.py", "study.py", "review.py", "p47.patch", "README.md")
HSA = "HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0"
FLAGS = "-std=c11 -O2 -fPIC -shared -fno-builtin -Wall -Wextra -Werror -Wl,-z,now".split()
PHASES = ("compile", "first", "warm", "update", "changed", "restore", "restored", "close")
TS, DP = "time_series", "decision_path"
N, WIDTH, PREFIX, SEED = 2048, 67, 4, 41


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path, expected, maximum=1 << 20):
    with path.open("rb") as f:
        raw = f.read(maximum + 1)
    check(len(raw) <= maximum and sha(raw) == expected, "receipt digest")
    return raw


def expand(data):
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 << 20)
    result = decoder.decompress(data, max_length=12 << 20)
    check(decoder.eof and not decoder.unused_data, "archive framing")
    return result


def stamp(value):
    date = datetime.fromisoformat(value)
    check(date.tzinfo == timezone.utc and date.microsecond == 0, "guard UTC")
    delta = date - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 10**9


# Integer sufficient statistics on binary columns. The lag omits its initial missing row.
def pearson(x, y):
    n, sx, sy = len(x), sum(x), sum(y)
    xy = n * sum(u * v for u, v in zip(x, y, strict=True)) - sx * sy
    return xy / math.sqrt((n*n - sx*sx) * (n*n - sy*sy))


def shuffle(target, seed, draw):
    step, mask = 0x9E3779B97F4A7C15, (1 << 64) - 1

    def word():
        nonlocal state
        state = (state + step) & mask
        v = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        return v ^ (v >> 31)

    state = seed ^ (step * 0xA5A5A5A5) ^ (draw * 0xD1B54A32D192ED03)
    state = word()
    out = list(target)
    for end in range(len(out), 1, -1):
        i = word() % end
        out[i], out[end-1] = out[end-1], out[i]
    return out


def value(i, j):
    return 1 if ((i // 4) & (j + 1)).bit_count() % 2 else -1


@lru_cache(None)
def inputs(profile):
    fmt = "<" + ("d" if profile == "fp64" else "f")
    words = {s: struct.pack(fmt, s) for s in (1, -1)}
    grid = sha256()
    for i in range(N):
        grid.update(b"".join(words[value(i, j)] for j in range(WIDTH)))
    return [grid.hexdigest()] + [sha(b"".join(words[sign * value(i, k)] for i in range(N)))
                                for k, sign in enumerate((1, -1))]


@lru_cache(None)
def reference(state):
    cols = [[value(i, j) for i in range(N)] for j in range(PREFIX)]
    y = [v if state == 0 else -v for v in cols[state]]
    raw = [pearson(c, y) for c in cols]
    lag = pearson(cols[state][:-1], y[1:])
    check(abs(raw[state]) == sum(map(abs, raw)) == 1 and abs(lag) > .25, "separation")
    bounds = []
    for draw in range(3):
        null = shuffle(y, SEED, draw)
        check(sorted(null) == sorted(y), "shuffle domain")
        # Every nonconstant binary stump is an affine transform of its raw column.
        bound = max(abs(pearson(c[:-1], null[1:])) for c in cols)
        bound = max(bound, *(abs(pearson(c, null)) for c in cols))
        check(bound < .20, "null separation")
        bounds.append(bound.hex())
    return raw, lag, bounds


def config(backend, profile, family, screened, draws):
    return dict(
        backend=backend, precision=profile, random_seed=SEED, metric_names=["pearson"],
        num_repeats=1, permutation_tests=draws, permutation_p_threshold=.25,
        significance_top_n=PREFIX+1, enable_time_series_functions=family == "time_series",
        time_series_lags=[1], time_series_windows=[],
        enable_decision_path_functions=family == "decision_path",
        decision_path_top_k_features=int(screened), decision_path_max_depth=1,
        decision_path_rounds=1, decision_path_max_paths=1, decision_path_min_leaf=4,
        decision_path_max_bins=0, decision_path_learning_rate=1.,
        budget=dict(max_comb_size=1, max_feature_candidate=PREFIX,
                    max_combinations_per_k=PREFIX+1, keep_in_vram=False,
                    max_time_series_candidates=1, top_k_features_for_time_series=int(screened)),
    )


def f64(value):
    return {"f64": struct.pack("<d", value).hex()}


def report(row, backend, profile, family, screen, draws, state):
    raw, lag, _ = reference(state)
    n = PREFIX + screen
    scores = list(struct.unpack(f"<{n}d", bytes.fromhex(row["scores"])))
    check(scores[:PREFIX] == raw, "target state")
    tag = "d" if profile == "fp64" else "f"
    names = [f"f{i}" for i in range(PREFIX)]
    path = {}
    if screen and family == DP:
        names.append(f"path[f{state}<=0.0000]")
        path = dict(kind=DP, features=[state], signs=[-1], support=N//2, round_id=0,
                    gain=f64(1024.), candidate_id="decision_path:4", native_candidate_id=4,
                    thresholds=dict(array=tag, data="00"*struct.calcsize("<"+tag)))
        check(scores[-1] == -raw[state] and packed(row["interactions"][-1]["params"]) == packed(path),
              "fit state")
    elif screen:
        names.append(f"f{state}_lag1")
        check(abs(scores[-1] - lag) <= 2e-9, "lag")
    facts = row["backend"]
    check(facts["selected_backend"] == backend and facts["is_gpu"] is (backend != "core")
          and facts["execution_placement"] == ("gafime_cpu" if backend == "core" else backend)
          and facts["requested_precision"] == facts["effective_precision"] == profile
          and facts["storage_dtype"] == ("float64" if tag == "d" else "float32")
          and facts["interaction_diagnostics_available"] is True, "backend")
    warning = (f"time_series expanded 4 base features to {n}." if family == TS else
               f"decision_path discovered {screen} conjunction path(s) from 4 features.")
    ids = list(range(n))
    ranked = sorted(ids, key=lambda i: (-abs(scores[i]), i))
    selected = ranked if draws else []
    items, perms, p, diag = [], [], [], []
    for i, name in enumerate(names):
        kind = family if i == PREFIX else "interaction"
        missing = kind == TS
        diag.append([0, missing])
        items.append(dict(candidate_id=f"{kind}:{i}", combo=[i], expression=name, family=kind,
                          feature_names=[name], metrics={"pearson": f64(scores[i])},
                          interaction_overflow_ratio=f64(0.), interaction_overflow_rows=0,
                          precision_diagnostics_available=True, source_nonfinite=missing,
                          params=path if kind == DP else {}))
    for i in selected:
        pword = f64(1 / (1+draws) if scores[i] else 1.)
        p.append(pword["f64"])
        perms.append(dict({k: items[i][k] for k in ("candidate_id", "combo", "expression", "family", "params")},
                          p_values={"pearson": pword}))
    signal = not draws or 1/(draws+1) <= .25
    msg = ("v1 continuous native path executed (no significance computed)." if not draws else
           "signal detected: candidate(s) passed permutation p<=0.25." if signal else
           "no significant interaction: none passed the permutation p-value threshold.")
    expected = dict(backend=facts, combos=[[i] for i in ids], diagnostics=diag, ids=ids,
                    names=names, ranked=ranked, scores=row["scores"], selected=selected, p=p,
                    interactions=items, permutations=perms, warnings=[warning],
                    decision=dict(signal_detected=signal, message=msg))
    check(packed(row) == packed(expected), "public rows, ranks, words or decision")


def requests(arm, backend, family, screen, draws):
    # Separate the preregistered extension totals from descriptive outside counts.
    cpu, dp = backend == "core", family == DP
    update = screen * ((2, 1, 1) if cpu else (1, 0, 0))["ABC".index(arm)]
    analyze = draws * update
    if dp:
        analyze = 0 if cpu else draws * (update + (arm != "C"))
    return [1 + dp + update, analyze, analyze, update, analyze, update, analyze, 0]


def validate_cases(cases, arm, backend, counted):
    outputs, extension, foreign, observed = {}, {}, {}, {}
    for fmt, family, screen, draws in product(("mixed", "fp64"), (TS, DP), (0, 1), (0, 1, 3)):
        name = f"{fmt}/{family}/s{screen}/p{draws}"
        trial = cases[name]
        check(packed(trial["cfg"]) == packed(config(backend, fmt, family, screen, draws))
              and trial["inputs"] == inputs(fmt) and trial["closed"] is True
              and trial["size"] == N * WIDTH * (8 if fmt == "fp64" else 4), "fixture")
        controls = [[0, 0, 0, 1, 1, 1]] * 2 if counted else []
        check(packed(trial["controls"]) == packed(controls), "calibration")
        traces = trial["traces"]
        check(set(traces) == (set(PHASES) if counted else set()), "phase inventory")
        if counted:
            bins = [traces[k] for k in PHASES]
            check(all(len(t) == 6 and all(type(x) is int and x >= 0 for x in t) for t in bins), "bins")
            extension[name] = [sum(t[:3]) for t in bins]
            check(extension[name] == requests(arm, backend, family, screen, draws), "extension requests")
            outside = [t[3:] for t in bins]
            pattern = [1, draws, draws, 1, draws, 1, draws, 0] if backend == "cuda" and screen else [0]*8
            check(outside == [[m, 0, 0] for m in pattern], "outside requests")
            if any(pattern):
                foreign[name] = outside
        rows = trial["reports"]
        check(set(rows) == {"first", "warm", "changed", "restored"}
              and packed(rows["first"]) == packed(rows["warm"]) == packed(rows["restored"])
              == packed(trial["held"]), "held, warm or restored report")
        for state, point in enumerate(("first", "changed")):
            row = rows[point]
            report(row, backend, fmt, family, screen, draws, state)
            signature = packed({k:v for k,v in row.items() if k not in ("decision", "p", "selected", "permutations")})
            check(observed.setdefault((fmt, family, screen, state), signature) == signature, "permutation drift")
        outputs[name] = {k:v for k,v in trial.items() if k not in ("controls", "traces")}
    check(set(outputs) == set(cases), "case inventory")
    return sha(packed(outputs)), dict(extension=extension, foreign_nonzero=foreign)


def validate(data, arm, backend):
    check((data["arm"], data["backend"]) == (arm, backend), "arm or backend")
    ident = data["identity"]
    check(tuple(ident[k] for k in FIELDS) == PINS[arm] and sha(packed(ident["tools"])) == TOOLS,
          "source or build")
    obj = None
    if backend != "core":
        manifest, binary = DSOS[backend]
        obj = dict(source=DSO, tree=DSO_TREE, archive=DSO_ARCHIVE, manifest=manifest, binary=binary)
    check(data["schema"] == "b50-view-v1" and data["original"] == "borrow48-v1"
          and data["manifest"] == MANIFEST and data["prior"] == PRIOR and data["payload"] == obj
          and data["generated_source"] == {"A": None, "B": BSRC, "C": CSRC}[arm]
          and data["candidate_patch"] == (CPATCH if arm == "C" else None)
          and data["observer"] == OBSERVER and data["flags"] == FLAGS
          and data["compiler"] == "cc (Ubuntu 15.2.0-16ubuntu1) 15.2.0", "acquisition identity")
    check(set(data["modes"]) == {"plain","count"} and data["distinct_workers"] is True, "process pair")
    digests = []
    for mode in ("plain", "count"):
        worker = data["modes"][mode]
        env = worker["environment"]
        check(env["cpu"] == [2] and env["nice"] == 12 and sha(packed(env)) == ENV, "affinity or environment")
        check(worker["backend"] == backend and worker["observer"] == (OBSERVER if mode == "count" else "-")
              and worker["payload"] == (obj["binary"] if obj else "-")
              and worker["artifact"] == dict(package=PACKAGE, wheel=ident["wheel"], extension=ident["extension"]),
              "worker provenance")
        digest, result = validate_cases(worker["cases"], arm, backend, mode == "count")
        digests.append(digest)
    check(digests == [OUTPUTS[backend]]*2, "same-backend outputs")
    return result


def summary(backend, sources, tables):
    arms = list(sources)
    trio = arms == list("ABC")
    return packed(dict(status="PASS", backend=backend, mode="compare" if trio else "run",
                       arms=arms, scope="full ABC" if trio else "subset only", columns=PHASES,
                       outputs_sha256=OUTPUTS[backend], requests=tables, sources=sources,
                       null_bounds=[reference(k)[2] for k in (0, 1)], source_rechecked=True)) + b"\n"


def check_events(events, rec):
    expected = [(m, k) for m in ("plain", "count") for k in ("launch", "received")]
    check([(e["mode"], e["event"]) for e in events] == expected, "launch sequence")
    low, end = stamp(rec["start"]), stamp(rec["finish"]) + 10**9
    for field in ("realtime_ns", "offset_ns"):
        xs = [e[field] for e in events]
        check(all(type(x) is int and 0 <= x < 2**63 for x in xs) and
              all(a < b for a, b in zip(xs, xs[1:])), "clock order")
        check((low <= xs[0] and xs[-1] < end) if field == "realtime_ns" else xs[0] == 0,
              "guard interval")


def redact(data):
    check(data["schema"] == "borrow48-v1", "wrong original")
    data["original"], data["schema"] = data["schema"], "b50-view-v1"
    pids = []
    for mode in data["modes"].values():
        pid = mode.pop("pid")
        check(type(pid) is int and pid > 0 and mode.pop("peak_kib") > 0, "private process")
        pids.append(pid)
    check(len(set(pids)) == len(pids) == 2, "separate workers")
    data["distinct_workers"] = True
    origin = data["events"][0]["monotonic_ns"]
    for e in data["events"]:
        x = e.pop("monotonic_ns")
        check(type(x) is int and 0 < x < 2**63, "private clock")
        e["offset_ns"] = x - origin
    return data


def original_sources(root, roster):
    base = root / "borrow48"
    check(read(base / "SHA256SUMS", MANIFEST) == roster.encode(), "original study manifest")
    files = {}
    for line in roster.splitlines():
        pin, name = line.split("  ")
        check(name in FILES, "unexpected study file")
        files[name] = read(base / name, pin).decode()
    study, n = re.subn(r'^W = Path\("[^\n]+"\)$', 'W = Path("<campaign>")', files["study.py"], flags=re.M)
    study, m = re.subn(r'Path\("[^"\n]+/hpc-workstation\.lock"\)', 'Path("<runtime>/hpc-workstation.lock")', study)
    check((n, m) == (1, 1), "coordinator redactions")
    return {"counter.c": files["counter.c"], "worker.py": files["worker.py"], "study.py": study}


def private_receipt(root, tag, log_sha, raw_sha):
    # Only used for optional audit against original captures. Parse no unpinned logs.
    lines = read(root / (tag + ".log"), log_sha).decode().splitlines()
    start, end = map(ast.literal_eval, (lines[0], lines[-1]))
    reject, compare = tag in EXCLUDED, tag == "b48cmp1"
    check(start["event"] == "start" and end["event"] == "finish" and start["name"] == end["name"] == tag
          and start["peak"] == 0.0078125 and start["mem"] == (1.1 if compare else 3.5)
          and end["reason"] is None and end["rc"] == int(reject), "guard exit")
    duration = stamp(end["ts"]) - stamp(start["ts"])
    elapsed = Decimal(str(end["elapsed"])) * 10**9
    check(duration >= 0 and elapsed > 0 and abs(duration-elapsed) <= 1_000_500_000, "guard precision")
    rec = dict(log=log_sha, start=start["ts"], finish=end["ts"], rc=end["rc"], reason=end["reason"])
    body = lines[1:-1]
    if compare:
        check(len(body) == 3, "comparison log")
        rec["summaries"] = {}
        for line, backend in zip(body, OUTPUTS, strict=True):
            pin, path = line.split("  ")
            name = f"{tag}-{backend}.json"
            check(path.endswith("/"+name), "comparison label")
            read(root / name, pin)
            rec["summaries"][backend] = pin
        return rec, None
    old = tag == "b47ac1"
    prefix = "borrow47" if old else "borrow48"
    files = ("worker.py", "study.py", "README.md") if old else FILES
    ok = [x + ": OK" for x in ("SHA256SUMS", *files)]
    rec["hsa"] = body.pop(0) if body[0] == HSA else None
    check(body[:len(ok)] == ok and rec["hsa"] == (HSA if tag.endswith("rh1") else None), "source checks")
    body = body[len(ok):]
    rec["raw"] = raw_sha
    name = tag + ".json.xz"
    path = root / prefix / name
    raw = None
    if raw_sha is not None:
        arm, backend = ORDER[tag] if not reject else (("A", "core") if old else ("B", "rocm"))
        line = body.pop(0)
        check(line.startswith(f"RAW {arm} {backend} {raw_sha} ") and line.endswith("/"+prefix+"/"+name),
              "RAW binding")
        raw = json.loads(expand(read(path, raw_sha)))
        check(raw["arm"] == arm and raw["backend"] == backend, "RAW assignment")
    else:
        check(not path.exists() and not any(line.startswith("RAW ") for line in body), "aborted before RAW")
    if reject:
        rec["excluded"] = EXCLUDED[tag]
        check(body[0].startswith("Traceback") and not any('"status":"PASS"' in line for line in body),
              "failed trace")
        if old:
            check(body[-1] == "IndexError: list index out of range"
                  and any('old["shuffled"]' in x for x in body) and raw["schema"] == "borrow47-v1",
                  "shuffle failure")
        elif tag == "b48br3":
            check(body[-1] == "ValueError: worker identity"
                  and raw["modes"]["plain"]["environment"]["cpu"] == [2]
                  and raw["modes"]["count"]["environment"]["cpu"] != [2], "affinity failure")
        else:
            check(raw is None and body[-1] == "ValueError: RAM, CPU or SSD margin"
                  and Decimal(end["psi"].split("=")[1]) >= Decimal("0.5"), "resource refusal")
        return rec, None
    check(len(body) == 1 and json.loads(body[0])["status"] == "PASS", "acquisition PASS")
    view = redact(raw)
    rec["summary"] = sha(body[0].encode() + b"\n")
    rec["view"] = sha(packed(view))
    return rec, view


def mutations(tag, data):
    # Exercise semantic rejections directly. Never depend on archive hashes here.
    if tag not in ("b48bu1", "b48cu1"):
        return 0
    arm, backend = ORDER[tag]
    mode = data["modes"]["count"]
    trial = mode["cases"]["mixed/decision_path/s0/p3"]
    changed = mode["cases"]["mixed/decision_path/s1/p3"]["reports"]["changed"]
    edits = [(trial["traces"]["first"], 0, 0 if arm == "B" else 1, "extension requests")]
    if arm == "B":
        edits += [(data, "arm", "C", "arm or backend"),
                  (data["identity"], "source", PINS["A"][0], "source or build"),
                  (changed["interactions"][-1]["params"], "signs", [1], "fit state"),
                  (changed["p"], 0, f64(1.)["f64"], "public rows, ranks, words or decision"),
                  (mode["environment"], "cpu", [1, 2], "affinity or environment"),
                  (trial["controls"][0], 3, True, "calibration"),
                  (trial, "closed", False, "fixture")]
    for obj, key, bad, label in edits:
        original = obj[key]
        try:
            obj[key] = bad
            validate(data, arm, backend)
        except ValueError as e:
            check(str(e) == label, "wrong rejection for " + label)
        else:
            raise ValueError("accepted " + label)
        finally:
            obj[key] = original
    return len(edits)


def verify(audit=None):
    for draw, rows in [(0, [3,1,5,2,7,0,6,4]), (1, [3,2,4,5,1,6,0,7]), (32, [0,6,5,2,7,4,1,3])]:
        check(shuffle(range(8), 7, draw) == rows, "Rust shuffle vector")
    guards = json.loads(read(ROOT / "guards.json", GUARDS))
    roster = guards["original_manifest"]
    check(sha(roster.encode()) == MANIFEST, "source roster")
    pins = {k:h for h,k in (line.split("  ") for line in roster.splitlines())}
    check(tuple(pins) == FILES and pins["p47.patch"] == CPATCH, "source names")
    receipts = guards["attempts"]
    check(set(receipts) == set(ORDER) | set(EXCLUDED) | {"b48cmp1"}, "attempt roster")
    records = expand(read(ROOT / "records.jsonl.xz", ARCHIVE)).splitlines()
    check(len(records) == len(ORDER)+1, "record count")
    sources = json.loads(records.pop())
    check(set(sources) == set(FILES[:3]) and all(sha(sources[k].encode()) == pins[k] for k in FILES[:2]),
          "worker and observer sources")
    if audit:
        check(original_sources(audit, roster) == sources, "original study sources")
    for tag, rec in receipts.items():
        success = tag not in EXCLUDED
        check(rec["rc"] == int(not success) and rec["reason"] is None and stamp(rec["start"]) <= stamp(rec["finish"])
              and re.fullmatch("[a-f0-9]{64}", rec["log"]), "receipt binding")
        if tag != "b48cmp1":
            check(rec["hsa"] == (HSA if tag.endswith("rh1") else None)
                  and rec.get("excluded") == EXCLUDED.get(tag), "attempt disposition")
            if tag in ("b48br1", "b48br2"):
                check(rec["raw"] is None, "unexpected RAW")
            else:
                check(re.fullmatch("[a-f0-9]{64}", rec["raw"]), "missing RAW")
            check(("summary" in rec) == ("view" in rec) == success, "eligible roster")
        if audit:
            receipt, view = private_receipt(audit, tag, rec["log"], rec.get("raw"))
            check(receipt == rec and (view is not None) == (tag in ORDER), "private guard binding")
    check(len({rec["log"] for rec in receipts.values()}) == len(receipts)
          and len({receipts[tag]["raw"] for tag in ORDER}) == 9, "duplicate input")
    tables = {k:{} for k in OUTPUTS}
    ids = {k:{} for k in OUTPUTS}
    rejections = 0
    for (tag, (arm, backend)), line in zip(ORDER.items(), records, strict=True):
        rec = receipts[tag]
        check(sha(line) == rec["view"], "view binding")
        data = json.loads(line)
        check_events(data["events"], rec)
        table = validate(data, arm, backend)
        row = data["identity"]
        check(sha(summary(backend, {arm:row}, {arm:table})) == rec["summary"], "acquisition summary")
        tables[backend][arm] = table
        ids[backend][arm] = row
        rejections += mutations(tag, data)
        check(packed(data) == line, "canonical record or mutation rollback")
    compare = receipts["b48cmp1"]
    check(set(compare["summaries"]) == set(OUTPUTS) and rejections == 9, "comparison roster")
    for backend in OUTPUTS:
        check(sha(summary(backend, ids[backend], tables[backend])) == compare["summaries"][backend],
              "historical comparison summary")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", type=Path, metavar="PRIVATE_ROOT")
    mode.add_argument("--source", choices=FILES[:3])
    args = parser.parse_args()
    sources = verify(args.audit)
    if args.source:
        sys.stdout.buffer.write(sources[args.source].encode())
    else:
        label = "private originals checked" if args.audit else "public views only"
        print("OFFLINE PASS |", label, "| 9 captures | 3 comparisons | 4 exclusions | 9 mutations rejected")
        for backend, digest in OUTPUTS.items():
            print(backend, digest)


if __name__ == "__main__":
    main()
