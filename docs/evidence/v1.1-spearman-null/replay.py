"""Offline Spearman replay for two binary families. No installed engine required."""

import argparse
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
import lzma
import math
from pathlib import Path
import re
import struct

ARCHIVE = Path(__file__).with_name("workers.json.xz")
PIN = "d5d641e971695cb3200772d5af42c5829c76d269bcd2cb248ee379fb444e743e"
DRIVER = "9fd1c3f0dce220489a24bccb164aef6893fb5c44bc6bd45e72e8149620dfc541"
DEVICES = {
    "cuda": "NVIDIA GeForce RTX 4060 Laptop GPU",
    "rocm": "AMD Radeon 890M Graphics",
}
MODES = {"cuda": "native_fixed_plan_abi_or_ranked_replay", "rocm": "ranked_replay"}
VARIANTS = {
    "null": ("raw", "centered", "twolv", "rounded"),
    "signal": (
        "raw",
        "block",
        "block-on",
        "centered",
        "centered-on",
        "twolv",
        "rounded",
    ),
}
Y = frozenset(range(4))
B, A = frozenset(range(7)), frozenset((0, 2))
H = frozenset((0, 9))
SHIFTS = {
    "wide": (frozenset((0, 1, 3, 4, 5, 6, 7)), A),
    "miss": (frozenset((0, 1, 3, 4, 5, 7, 8)), A),
    "narrow": (H, A),
    "pair": (B, A),
    "hidden": (B, H),
}
NAMES = ("B", "A")
BIG = 13_778


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def load(path=ARCHIVE, pin=PIN):
    data = path.read_bytes()
    check(sha(data) == pin, "archive digest")
    return json.loads(lzma.decompress(data))


@cache
def schedule(backend, n=16):
    """Undo descending swaps in reverse order, then invert the permutation."""
    step = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1

    def mix(x):
        x &= mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    digest = sha256()
    rows = []
    for j in range(20):
        initial = 201 ^ (j * 0xD1B54A32D192ED03)
        if backend == "cuda":
            base = initial ^ 0xA5A5A5A59E3779B9
        else:
            base = mix((initial ^ (0xA5A5A5A5 * step)) + step)
        inverse = list(range(n))
        for k in range(1, n):
            r = mix(base + (n - k) * step) % (k + 1)
            inverse[k], inverse[r] = inverse[r], inverse[k]
        order = [0] * n
        for src, dest in enumerate(inverse):
            order[dest] = src
        digest.update(struct.pack(f"<{n}H", *order))
        rows.append(frozenset(inverse[:4]) if n == 16 else order[0])
    return digest.hexdigest(), tuple(rows)


@cache
def columns(profile, n, *lows):
    code = "f" if profile == "mixed" else "d"
    data = [int(i not in low) for i in range(n) for low in lows]
    return sha(struct.pack(f"<{len(data)}{code}", *data))


def rounded_root(square):
    """Round a positive rational square root once using an integer midpoint."""
    a, b = square.as_integer_ratio()
    check(0 < a <= b, "positive correlation square")
    e = (a.bit_length() - b.bit_length()) // 2
    if a << (-2 * e) < b:
        e -= 1
    scaled = a << (2 * (52 - e))
    significand = math.isqrt(scaled // b)
    check(2**52 <= significand < 2**53, "normal significand")
    excess = 4 * scaled - (2 * significand + 1) ** 2 * b
    if excess > 0 or (excess == 0 and significand & 1):
        significand += 1
    return math.ldexp(significand, e - 52)


@cache
def score(n, a, b, h, model):
    """Use binary contingency counts. 'exact' returns signed squared scores."""
    q, xx, yy = n * h - a * b, a * (n - a), b * (n - b)
    sign = -1 if q < 0 else 1
    square = Fraction(q * q, xx * yy)
    if model == "exact":
        return sign * square
    if model == "rounded":
        return sign * rounded_root(square)
    check(model in ("raw", "centered") and n in (16, BIG), "unknown arithmetic")
    k2 = (n * (n - 1) // 2) ** 2
    offset = k2 - int(float(k2))
    check(offset == int(n == BIG), "unexpected rank-sum rounding")
    terms = []
    for x in (q, xx, yy):
        centered = (n * n // 4) * x
        product = centered + k2
        check(float(product) == product and float(centered) == centered, "moment bound")
        raw = float(product) - float(k2)
        check(raw == centered + offset, "cancellation")
        terms.append(raw if model == "raw" else float(centered))
    cross, vx, vy = terms
    return cross / math.sqrt(vx * vy)


def values(cols, target, model):
    return tuple(score(16, len(c), len(target), len(c & target), model) for c in cols)


def order(scores):
    return sorted(range(len(scores)), key=lambda k: -abs(scores[k]))


def hit_lists(observed, rows):
    maxima = [max(map(abs, row)) for row in rows]
    return [[j for j, m in enumerate(maxima) if m >= abs(v)] for v in observed]


@cache
def family(backend, name, model):
    cols = SHIFTS[name]
    obs = values(cols, Y, model)
    rows = [values(cols, t, model) for t in schedule(backend)[1]]
    return obs, rows, hit_lists(obs, rows)


def view(scores):
    ranked = [NAMES[i] for i in order(scores)]
    signed = sorted(range(2), key=lambda i: -scores[i])
    return dict(
        scores=dict(zip(NAMES, (x.hex() for x in scores), strict=True)),
        ranked=ranked,
        signed=[NAMES[k] for k in signed],
        top=ranked[0],
    )


def small(backend, profile, model):
    def trial(name, count, scheduled_only=False):
        obs, rows, hits = family(backend, name, model)
        selected = order(obs)[:count]
        indices = {NAMES[k]: hits[k] for k in selected}
        p = {key: (1 + len(j)) / 21 for key, j in indices.items()}
        public = {key: q.hex() for key, q in p.items()}
        out = dict(
            observed=view(obs),
            selected=list(p),
            public_p=public,
            signal=min(p.values()) <= 0.05,
        )
        if not scheduled_only:
            out.update(
                ordinary=view(obs),
                restored=view(obs),
                null_replay=list(map(view, rows)),
                hit_draws=indices,
                replay_hits={k: len(v) for k, v in indices.items()},
                replay_p=public,
            )
        return out

    return dict(
        n=16,
        candidate_ids={"B": "interaction:0", "A": "interaction:1"},
        orders_sha256=schedule(backend)[0],
        x_sha256=columns(profile, 16, B, A),
        hidden_x_sha256=columns(profile, 16, B, H),
        y_sha256=columns(profile, 16, Y),
        pair=trial("pair", 2),
        top_one=trial("pair", 1, True),
        hidden=trial("hidden", 1),
    )


@cache
def balanced():
    first = set().union(*(schedule(k, BIG)[1] for k in DEVICES))
    even = set(range(0, BIG, 2))
    check(len(first) == 40 and len(first & even) == 20, "row-zero source union")
    lows = (even - first) | set(range(1, 40, 2))
    check(0 in lows and not first & lows and len(lows) == BIG // 2, "balanced fixture")
    return frozenset(lows)


def large(backend, profile, model):
    digest, first = schedule(backend, BIG)
    y = balanced()
    pos = score(BIG, 1, len(y), 1, model)
    nulls = [score(BIG, 1, len(y), int(i in y), model) for i in first]
    hits = sum(abs(x) >= abs(pos) for x in nulls)
    p = (1 + hits) / 21
    return dict(
        n=BIG,
        candidate_id="interaction:0",
        source_hypothesis=list(first),
        orders_sha256=digest,
        x_sha256=columns(profile, BIG, frozenset((0,))),
        y_sha256=columns(profile, BIG, y),
        observed=pos.hex(),
        ordinary=pos.hex(),
        restored=pos.hex(),
        null_replay=[v.hex() for v in nulls],
        replay_hits=hits,
        replay_p=p.hex(),
        public_p=p.hex(),
        signal=p <= 0.05,
    )


def provenance(packet):
    sources, fixtures = packet["sources"], packet["fixtures"]
    check(sources["base"]["tree"] == sources["raw"]["tree"], "historical base tree")
    lines = packet["core"]["records"]
    check(
        lines[:2] == [sources["core"][k] for k in ("commit", "tree")], "Core revision"
    )
    for key, text in packet["scripts"].items():
        for kind, f in fixtures.items():
            if key != "check_rank_null.py" or kind == "null":
                check(sha(text.encode()) == f["files"][key], "inert probe hash")
    for tag, data in packet["manifests"].items():
        source = "base" if tag == "rounded" else "block"
        check(
            data["base"] == sources[source]["commit"]
            and sha(canonical(data["files"])) == data["output"],
            "derived inventory",
        )
    raw, centered = (packet["manifests"][k] for k in ("raw", "centered"))
    check(
        raw["input"] == raw["output"] == centered["input"]
        and centered["generator"]
        == fixtures["signal"]["files"]["derive_short_center.py"],
        "external centering input",
    )
    return lines[2].split()[0], lines[12]


def verify(packet):
    wheel, extension = provenance(packet)
    expected = {
        f"{b}/{k}/{arm}"
        for b in DEVICES
        for k, variants in VARIANTS.items()
        for arm in variants
    }
    check(set(packet["captures"]) == expected, "worker matrix")
    devices, exits = {}, {0: 0, 3: 0}
    for key, entry in packet["captures"].items():
        backend, kind, arm = key.split("/")
        build = packet["builds"][backend][arm]
        label = "ON" if arm.endswith("-on") else "OFF"
        source = arm.removesuffix("-on")
        flag = label if source in ("block", "centered") else None
        check(
            build["source"] == source and build["local_block"] == flag,
            "payload receipt",
        )
        # Original runner names are predictions, independent of library identity.
        model = {"block": "raw", "twolv": "raw"}.get(source, source)
        runner = "centered" if model == "rounded" and kind == "signal" else model
        comparison = kind == "null" or source in ("twolv", "rounded")
        if comparison:
            job = f"rct1-{backend}-{source}-{kind}"
            prefix = f"{kind} {backend} {source} model={runner}"
        else:
            job = (
                f"prod-sig-{backend}"
                if source == "raw"
                else f"signal-{backend}-{label}-{runner}"
            )
            prefix = f"{backend} {runner} {label}"
        fixture = packet["fixtures"]["null" if comparison else "signal"]
        guard = entry["guard"]
        check(
            guard["exit"] == 0
            and guard["job"] == job
            and guard["start"] <= guard["finish"]
            and set(entry["workers"]) == {"mixed", "fp64"},
            "guard",
        )
        reports = {}
        for profile, item in entry["workers"].items():
            row = item["stdout"]
            check(
                sha(canonical(row) + b"\n") == item["sha256"], "original worker digest"
            )
            device = row["case"]["device"]
            check(
                device["name"] == DEVICES[backend]
                and devices.setdefault(backend, device) == device,
                "historical device",
            )
            factory = small if kind == "null" else large
            case = factory(backend, profile, model)
            passed = case == factory(backend, profile, "rounded")
            case.update(
                seed=201,
                draws=20,
                threshold=0.05,
                metric="spearman",
                device=device,
                static_family=MODES[backend],
            )
            check(
                canonical(row["case"]) == canonical(case),
                f"{key}/{profile} scores or decision",
            )
            meta = dict(
                mode="installed",
                backend=backend,
                profile=profile,
                python="3.15.3",
                numpy="2.5.5",
                extension=extension,
                wheel=wheel,
                payload=build["payload_sha256"],
                helper=fixture["files"]["check_short_center.py"],
                runner=fixture["files"][f"check_rank_{kind}.py"],
                block_label=label,
                arm=runner,
                model_matches=True,
                oracle_pass=passed,
            )
            check(
                canonical(row) == canonical(dict(case=case, **meta)),
                f"{key}/{profile} identity or verdict",
            )
            rc = 0 if passed else 3
            check(type(item["exit"]) is int and item["exit"] == rc, "worker exit")
            exits[rc] += 1
            # The logs show sorted JSON values, followed by the worker status.
            trial = row["case"].get("pair", row["case"])
            public = (
                trial["public_p"] if comparison else float.fromhex(trial["public_p"])
            )
            reports[profile] = [
                f"{prefix} {profile} actual_rc={rc}",
                f"True {passed} {trial['replay_hits']} {public} {trial['signal']}",
            ]
        check(guard["reports"] == reports["mixed"] + reports["fp64"], "worker log")
    check(exits == {0: 16, 3: 28}, "verdict totals")
    return exits


def orbit():
    """Enumerate distinct placements of four lows, including the observation."""
    placements = [frozenset(t) for t in combinations(range(16), 4)]
    result = {}
    for name, cols in SHIFTS.items():
        counts = {}
        for model in ("exact", "raw", "rounded"):
            cutoff = values(cols, Y, model)
            rows = (values(cols, t, model) for t in placements)
            counts[model] = list(map(len, hit_lists(cutoff, rows)))
        check(counts["exact"] == counts["rounded"], "rounded orbit disagreement")
        result[name] = counts
    return result


def proof():
    check(
        score(BIG, 1, BIG // 2, 1, "exact") == Fraction(1, BIG - 1)
        and score(BIG, 1, BIG // 2, 0, "exact") == -Fraction(1, BIG - 1),
        "opposite-sign tie",
    )
    pos, neg = [abs(score(BIG, 1, BIG // 2, h, "raw")) for h in (1, 0)]
    gap = (pos - neg) / math.ulp(pos)
    check(gap == 30043, "historical ULP gap")
    target = Fraction(3, 7)
    check(values((B, A), Y, "exact") == (target, target), "equal strengths")
    results = {}
    for backend, win, shift in (("cuda", 13, 8), ("rocm", 12, 12)):
        for model in ("raw", "centered", "rounded", "exact"):
            original, _, hits = family(backend, "pair", model)
            lost = model in ("raw", "centered")
            check(
                order(original)[0] == int(lost)
                and hits == [[win], [] if lost else [win]],
                "pair",
            )
            _, rows, hidden = family(backend, "hidden", model)
            cutoff = values((B, H), Y, model)[0]
            check(
                hidden[0] == [win, 14]
                and abs(rows[14][0]) < cutoff <= abs(rows[14][1]),
                "hidden A",
            )
            for name, expect in (
                ("wide", [] if lost else [shift]),
                ("miss", []),
                ("narrow", [14]),
            ):
                obs, rows, hits = family(backend, name, model)
                check(
                    order(obs)[0] == 1
                    and hits[1] == expect
                    and all(abs(row[1]) < obs[1] for row in rows),
                    "hidden-only controls",
                )
        results[backend] = dict(pair_B=win, hidden_A=14, wide_B=shift)
    return dict(ulp_gap=int(gap), critical_draws=results, full_orbit=orbit())


def midpoint(packet):
    """Recompute reference words. The device receipts report aggregate errors."""
    data = packet["midpoint"]
    digest = "13d469367ee18c100d1f9b6111002c6b1461171e8b1f1ac8612dc2df078cec8e"
    check(
        data["corpus"][0] == packet["sources"]["oracle"]["commit"]
        and data["corpus"][-1] == digest + "  input"
        and sha(data["input"].encode()) == digest,
        "midpoint reference",
    )
    check(
        data["records"][0] == packet["sources"]["midpoint"]["commit"]
        and data["records"][3].split()[0]
        == packet["manifests"]["rounded"]["files"]["src/common/rank_midpoint.hpp"],
        "isolated midpoint header",
    )
    rows = data["input"].splitlines()
    check(len(rows) == len(set(rows)) == 1586, "midpoint coverage")
    for line in rows:
        c, x, y, word = map(int, line.split())
        check(
            0 <= min(x, y) and max(abs(c), x, y) < 2**47 and c * c <= x * y,
            "midpoint domain",
        )
        root = rounded_root(Fraction(c * c, x * y)) if c else 0.0
        bits = struct.unpack(">Q", struct.pack(">d", -root if c < 0 else root))[0]
        check(bits == word, "single-rounding oracle")
    for key in ("host", "manual", "cuda", "rocm"):
        first, totals = data["reports"][key].splitlines()
        check(
            first.startswith("device=" + DEVICES.get(key, "host"))
            and totals == "cases=1586 guards=8 errors=0",
            "standalone report",
        )
    check(
        data["reports"]["memcheck"] == data["reports"]["cuda"]
        and data["sanitizer"].endswith("ERROR SUMMARY: 0 errors\n"),
        "standalone memcheck",
    )
    return len(rows)


def fresh_case(backend, profile, name, model):
    """Predict the separate installed probe without importing it."""
    obs, rows, hits = family(backend, name, model)
    selected = order(obs)[: 2 if name == "pair" else 1]
    prefixes = (20,) if name in ("pair", "hidden") else range(1, 21)
    public = {}
    for n in prefixes:
        counts = [sum(i < n for i in hits[k]) for k in selected]
        p = [(1 + c) / (1 + n) for c in counts]
        public[str(n)] = dict(
            selected=selected,
            hits=counts,
            p=[q.hex() for q in p],
            signal=min(p) <= 0.05,
        )
    words = [v.hex() for v in obs]
    return dict(
        observed=words,
        ordinary=words,
        restored=words,
        public=public,
        replay=[[v.hex() for v in row] for row in rows],
        replay_hits=hits,
        public_replay_agree=True,
        x_sha256=columns(profile, 16, *SHIFTS[name]),
    )


def fresh(record, source=None):
    """Keep new captures separate. Source is a caller-supplied label."""
    backend = record["backend"]
    check(
        backend in ("core", "cuda", "rocm")
        and record["runner"] == DRIVER
        and re.fullmatch("[0-9a-f]{40}", record["source_label"])
        and (source is None or record["source_label"] == source),
        "fresh source or runner",
    )
    check(
        (
            record["n"],
            record["seed"],
            record["draws"],
            record["threshold"],
            record["metric"],
        )
        == (16, 201, 20, 0.05, "spearman"),
        "fresh parameters",
    )
    check(
        isinstance(record["core"], dict)
        and (record["payload"] is None) == (backend == "core"),
        "fresh payload",
    )
    for data, pkg in (
        (record["core"], "gafime"),
        (record["payload"], "gafime_" + backend),
    ):
        if data is not None:
            check(
                data["binary"].startswith(pkg + "/")
                and data["wheel"].endswith(".whl")
                and all(
                    re.fullmatch("[0-9a-f]{64}", data[k + "_sha256"])
                    for k in ("binary", "wheel")
                ),
                "fresh wheel identity",
            )
    result = {}
    for item in record["profiles"]:
        profile = item["profile"]
        bank = "cuda" if backend == "cuda" else "rust"
        check(
            profile in ("mixed", "fp64")
            and profile not in result
            and item["schedule_hypothesis"] == bank
            and item["orders_sha256"] == schedule(backend)[0]
            and item["y_sha256"] == columns(profile, 16, Y),
            "fresh schedule",
        )
        check(
            item["permutation"]["placement"]
            == ("gafime_cpu" if backend == "core" else backend),
            "fresh placement",
        )
        models = []
        for model in ("raw", "rounded"):
            expected = {k: fresh_case(backend, profile, k, model) for k in SHIFTS}
            if canonical(expected) == canonical(item["cases"]):
                models.append(model)
        check(len(models) == 1, f"{backend}/{profile} differs from both fresh models")
        result[profile] = dict(
            matching_scores="split" if models[0] == "raw" else "single rounding",
            decisions={k: v["public"]["20"] for k, v in item["cases"].items()},
        )
    check(result, "empty profiles")
    return dict(
        backend=backend,
        source_label=record["source_label"],
        wheel_sha256=record["core"]["wheel_sha256"],
        profiles=result,
    )


PUSH = Path(__file__).with_name("push-52395064098.json.xz")
PUSH_PIN = "e8e7c7965fca8e0b9c909a68cad3a3a3858788408a1b892f19aa3317abf0ba89"
SOURCE = "643df649080eee62635798d4a78779ce35b0520c"
TREE = "345d2fa4f4c4688616d6884bc308f4b400e2cc16"
ARTIFACTS = {
    "core": (18091857933, "cibw-wheels-linux-x86_64"),
    "cuda": (18093747340, "cibw-cuda-linux-wheels"),
    "rocm": (18096675200, "cibw-rocm-linux-wheels"),
}


def selection(packet):
    check(
        (
            packet["repository"],
            packet["event"],
            packet["branch"],
            packet["workflow"],
            packet["source"],
            packet["tree"],
            packet["run"],
        )
        == (
            "onlyxItachi/GAFIME",
            "push",
            "main",
            ".github/workflows/build_wheels.yml",
            SOURCE,
            TREE,
            52395064098,
        ),
        "push identity",
    )
    rows = packet["selected"]
    check(
        len(rows) == 3
        and set(packet["jobs"]) == set(packet["binaries"]) == set(ARTIFACTS),
        "push matrix",
    )
    lines = "".join(f"{r['sha256']}  {r['filename']}\n" for r in rows)
    fetched = "".join(f"{r['filename']} {r['sha256']}\n" for r in rows)
    # The compact packet canonicalizes keys. Recreate the retrieval writer's order.
    fields = (
        "source run artifact_id archive archive_sha256 filename size sha256".split()
    )
    selected = [{k: row[k] for k in fields} for row in rows]
    check(
        sha(json.dumps(selected, indent=2).encode()) == packet["selection_sha256"]
        and sha(lines.encode()) == packet["selection_list_sha256"]
        and sha(fetched.encode()) == packet["prefetch_sha256"],
        "push selection receipts",
    )
    for backend, row in zip(("rocm", "cuda", "core"), rows, strict=True):
        binary = packet["binaries"][backend]
        check(
            (row["artifact_id"], row["archive"]) == ARTIFACTS[backend]
            and row["source"] == SOURCE
            and row["run"] == packet["run"]
            and row["filename"] == binary["wheel"]
            and row["sha256"] == binary["wheel_sha256"]
            and "-cp315-cp315-" in row["filename"]
            and row["filename"].endswith("x86_64.whl")
            and 0 < row["size"] < packet["archive_sizes"][backend]
            and re.fullmatch("[0-9a-f]{64}", row["archive_sha256"]),
            "push artifact binding",
        )


def prefix_hits(case):
    """Decode counts from the 20 independently requested public p-values."""
    hits, last = [], 0
    for n in range(1, 21):
        record = case["public"][str(n)]
        options = [((1 + c) / (1 + n)).hex() for c in range(n + 1)]
        count = options.index(record["p"][0])
        check(record["selected"] == [1] and count - last in (0, 1), "prefix increment")
        if count > last:
            hits.append(n - 1)
        last = count
    return hits


def controls(data):
    """The shortlisted column has identical score words under all three controls."""
    wide, miss, narrow = (data[k] for k in ("wide", "miss", "narrow"))
    check(wide["observed"] == miss["observed"], "matched observations")
    for other in (miss, narrow):
        check(
            wide["observed"][1] == other["observed"][1]
            and [r[1] for r in wide["replay"]] == [r[1] for r in other["replay"]],
            "selected column changed",
        )
    check(
        [prefix_hits(c) for c in (wide, miss, narrow)] == [[], [], [14]],
        "push prefix hits",
    )


def direct_push(packet, original):
    selection(packet)
    install = packet["install"]
    check(install["exit"] == 0 and install["compatible"] is True, "push installation")
    earlier = install["finish"]
    summaries = []
    reports = draws = 0
    for backend in ARTIFACTS:
        job = packet["jobs"][backend]
        row, guard = job["stdout"], job["guard"]
        check(sha(canonical(row) + b"\n") == job["stdout_sha256"], "push stdout")
        check(
            guard["exit"] == 0 and earlier <= guard["start"] <= guard["finish"],
            "push guard",
        )
        earlier = guard["finish"]
        payload = None if backend == "core" else packet["binaries"][backend]
        check(
            row["backend"] == backend
            and row["core"] == packet["binaries"]["core"]
            and row["payload"] == payload
            and row["python"] == "3.15.3"
            and row["numpy"] == install["numpy"] == "2.5.5",
            "push installed identity",
        )
        summary = fresh(row, SOURCE)
        check(
            set(summary["profiles"]) == {"mixed", "fp64"}
            and all(
                p["matching_scores"] == "split" for p in summary["profiles"].values()
            ),
            "push profiles",
        )
        summaries.append(summary)
        for profile in row["profiles"]:
            device = profile["device"]
            if backend == "core":
                check(device is None, "unexpected Core device")
            else:
                check(
                    device["name"] == DEVICES[backend]
                    and profile["permutation"]["static_family"] == MODES[backend],
                    "push device",
                )
            cases = profile["cases"]
            controls(cases)
            reports += sum(len(v["public"]) for v in cases.values())
            draws += sum(len(v["replay"]) for v in cases.values())
    # Bind all six profile summaries to the first audit, before adding this packet.
    first = dict(original, fresh=summaries)
    check(
        sha(canonical(first) + b"\n") == packet["first_audit_sha256"],
        "original push audit",
    )
    return dict(
        source=SOURCE,
        run=packet["run"],
        split_profiles=6,
        public_reports=reports,
        explicit_targets=draws,
        prefix_hits=dict(wide=[], miss=[], narrow=[14]),
    )


def historical(data):
    return dict(
        historical_worker_exits=verify(data),
        midpoint_words=midpoint(data),
        geometry=proof(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh",
        type=Path,
        action="append",
        default=[],
        help="New hidden probe stdout",
    )
    parser.add_argument("--source", help="Expected source label for --fresh records")
    args = parser.parse_args()
    if args.source and not args.fresh:
        parser.error("--source requires --fresh")
    data = load()
    result = historical(data)
    result["push"] = direct_push(load(PUSH, PUSH_PIN), result)
    if args.fresh:
        result["fresh"] = [
            fresh(json.loads(p.read_bytes()), args.source) for p in args.fresh
        ]
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
