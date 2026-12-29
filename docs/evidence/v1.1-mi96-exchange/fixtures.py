"""Offline checks of fixed-width MI and permutation decisions.

The general observation, selected-winner, relabeling and masked tests adapt
the earlier CUDA public-ABI replay. Here both sets of fixtures include raw
draws. Recompute the complete-family maxima before checking every prefix.
"""

from decimal import Decimal, localcontext
from functools import cache
import hashlib
import json
import math
import struct

MASK = (1 << 64) - 1


def need(ok, name):
    if not ok:
        raise ValueError(name)


def encoded(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "ascii"
    )


def hashobj(x):
    return hashlib.sha256(encoded(x)).hexdigest()


RELAB = ((2, 5), (2, 1), (1, 5), (3, 5), (8, 5), (2, 3), (5, 2), (5, 6))
N = 88458


def values(bits, p):
    width = 4 if p == 1 else 8
    need(all(type(a) is int and 0 <= a < 1 << (width * 8) for a in bits), "word")
    out = [
        struct.unpack("<f" if p == 1 else "<d", a.to_bytes(width, "little"))[0]
        for a in bits
    ]
    need(all(math.isfinite(a) for a in out), "nonfinite")
    return out


def verify_score(case, proof):
    p, n, w, kind, style, arity, m, b, graph = case
    count = w + 7 if arity == 5 else w
    need(
        proof["rows"] == count
        and proof["first"] == 1
        and proof["replay"] == 1
        and len(proof["score"]) == count * m
        and proof["x"]
        and proof["y"],
        "observation metadata",
    )
    scores = validate_scores(proof["score"], case)
    mi = scores[0::m] if m == 1 else scores[1::m]
    need(all(0 <= s <= 1.00001 for s in mi), "MI range")
    if kind in (9, 11, 15):
        need(all(v == 0.0 for v in mi), "constant span")
    bins = proof["hist"]
    want = (
        []
        if p != 2
        else [0, 1, count - 1]
        if n > 4096 and count > 2 and not 19 <= kind <= 28
        else list(range(count))
    )
    need([row[0] for row in bins] == want, "oracle sample")
    for j, valid, ax, ay, lo, mid, high, ref in bins:
        need(
            0 <= valid <= n
            and 0 <= ax <= b
            and 0 <= ay <= b
            and 0 <= lo <= valid
            and 0 <= high <= valid
            and 0 <= mid <= valid
            and lo + high + (mid if b > 2 else 0) <= valid,
            "bin accounting",
        )
        need(abs(values([ref], 3)[0] - mi[j]) <= 2e-13, "mixed score oracle")
    if p == 2 and style == 2 and kind == 4:
        need(
            bins[1][1] == 1 and bins[2][1] == 0 and bins[3][3] == 2,
            "valid-pair selectivity",
        )


def verify_null(case, proof, raw, selection):
    p, n, w, kind, style, arity, m, b, graph = case
    live = selection or proof["rows"]
    need(raw["selection"] == live and len(raw["trials"]) == 2 and raw["order"], "nulls")
    obs = values(proof["score"][: live * m], p)
    for mode, tr in enumerate(raw["trials"]):
        count = proof["rows"]
        width = m * count
        need(len(tr["draws"]) == width * 3, "draw count")
        rebuilt = []
        for d in range(3):
            words = tr["draws"][width * d : width * (d + 1)]
            scores = validate_scores(words, case)
            for slot in range(m):
                family = scores[slot::m]
                if m == 4 and slot == 0:
                    family = list(map(abs, family))
                rebuilt.append(bits(max(family), p))
        need(tr["max"] == rebuilt, "full-family maxima")
        maxima = values(rebuilt, p)
        need(len(maxima) == 3 * m, "maxima count")
        expected = []
        for draw in range(1, 4):
            for j, v in enumerate(obs):
                threshold = abs(v) if m == 4 and j % m == 0 else v
                hits = sum(x >= threshold for x in maxima[j % m : draw * m : m])
                expected.append(
                    int.from_bytes(
                        struct.pack("<f" if p == 1 else "<d", (hits + 1) / (draw + 1)),
                        "little",
                    )
                )
        need(tr["p"] == expected, "permutation prefix maxT")
        if selection:
            need(
                values(tr["p"][-2:], p) == ([0.25, 1.0] if mode else [0.5, 1.0]),
                "planted null tie",
            )


def check_case(name, spec, response):
    case, steps = spec
    case = list(case)
    need(len(response) == 1 + len(steps), "steps")
    current = response[0]
    verify_score(case, current)
    for message, answer in zip(steps, response[1:], strict=True):
        tokens = message.split()
        if tokens[0] == "step":
            case[3], case[7] = int(tokens[1]), int(tokens[2])
            verify_score(case, answer)
            need(answer["x"] == current["x"], "feature lifetime")
            current = answer
        elif tokens[0] == "null":
            verify_null(case, current, answer, int(tokens[1]))
            verify_indices(name, case, current, answer)
        else:
            need(tokens == ["reject"] and answer is True, "rejection")
    if name == "device-order":
        validate_witness(spec, response)
    if name.startswith("aba-"):
        validate_aba(name, case, response)
    if name == "resolved":
        need(response[0] == response[4], "shifted target recovery")
        for pos, labels, bins in [
            (0, [-2, 0.5, 3], [3, 130, 130, 129]),
            (2, [-2, 3], [2, 195, 0, 194]),
        ]:
            target = [labels[i % len(labels)] for i in range(389)]
            need(response[pos]["y"] == fnv(target, "f"), "shifted target")
            need(
                all(h[1] == 389 and h[3:7] == bins for h in response[pos]["hist"]),
                "shifted occupancy",
            )
    if name == "transition" or name.startswith("family-"):
        states = [v for v in response if isinstance(v, dict) and "score" in v]
        need(
            states[0]["score"] == states[-1]["score"]
            and states[0]["y"] == states[-1]["y"]
            and len({tuple(v["score"]) for v in states[:4]}) == 4,
            "transition efficacy",
        )
    if name == "transition":
        h = [v["hist"][0] for v in states]
        need(
            h[0][3] == 2
            and h[0][4] + h[0][6] == case[1]
            and h[1][3] == 3
            and h[1][4] + h[1][5] + h[1][6] == case[1]
            and h[2][3] > 3
            and h[3][2] == 0,
            "mixed branches",
        )
    if name == "rare-131":
        need(
            response[0]["hist"][0][3] == 3 and response[0]["hist"][1][3] == 2,
            "rare pair filter",
        )


def permute(n, draw, seed=201):
    order = list(range(n))
    state = (seed ^ (draw * 0xD1B54A32D192ED03) ^ 0xA5A5A5A59E3779B9) & MASK
    for end in range(n, 1, -1):
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        j = (z ^ (z >> 31)) % end
        order[end - 1], order[j] = order[j], order[end - 1]
    return order


def fnv(items, code):
    x = 0xCBF29CE484222325
    for byte in struct.pack(f"<{len(items)}{code}", *items):
        x = ((x ^ byte) * 0x100000001B3) & MASK
    return x


def validate_aba(name, case, res):
    # Every feature masks row 1. All draws are permutations.
    identity = list(range(257))
    b = identity.copy()
    b[1], b[4] = b[4], b[1]
    alt = identity + b + identity
    need(res[1]["trials"][1]["indices"] == fnv(alt, "Q"), "ABA schedule")
    # Session::target gives odd-indexed raw zeros a negative sign. This
    # affects the word fingerprint even though they occupy the same bin.
    y = [-0.0 if i % 6 == 3 else (i % 3) * 48 for i in identity]
    y[1] = 47 if case[3] == 29 else 49
    need(case[3] in (29, 30) and name == f"aba-{y[1]}", "minority label")
    need(res[0]["y"] == fnv(y, "f"), "single minority")
    # Independent score for x0. Includes active-bin correction and the
    # entropy normalizer. Label displacement leaves counts in X unchanged.
    expected = []
    for permutation in (identity, b, identity):
        h = {}
        x = {}
        a = {}
        for i, j in enumerate(permutation):
            if i == 1:
                continue
            xi, yi = (i % 3) * 48, y[j]
            h[xi, yi] = h.get((xi, yi), 0) + 1
            x[xi] = x.get(xi, 0) + 1
            a[yi] = a.get(yi, 0) + 1
        need(
            len(x) == 3 and len(a) == (4 if permutation is b else 3),
            "masked eligibility",
        )
        mi = math.fsum(
            n / 256 * math.log(n * 256 / (x[p] * a[q])) for (p, q), n in h.items()
        )
        expected.append((mi - 2 * (len(a) - 1) / 512) / math.log(3))
    obs = res[0]["score"][0]
    test = res[1]["trials"][1]
    m = test["max"]
    need(
        m[0] == obs == m[2]
        and m[1] < obs
        and all(
            abs(q - r) <= 2e-13 for q, r in zip(values(m, 2), expected, strict=True)
        ),
        "ABA exact tie",
    )
    need(values(test["p"][0::3], 2) == [1.0, 2 / 3, 0.75], "ABA prefixes")


def fingerprint(raw):
    h = 14695981039346656037
    for b in raw:
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h


@cache
def features():
    first, second = zip(*RELAB, strict=True)
    return fingerprint(
        bytes(32 * 49460)
        + struct.pack("<8f", *first) * 21904
        + struct.pack("<8f", *second) * 7101
        + struct.pack("<f", 96) * 8 * 9993
    )


@cache
def targets(kind):
    def word(v, step=0):
        return (int.from_bytes(struct.pack("<f", v), "little") + step).to_bytes(
            4, "little"
        )

    mid = word(48)
    low = word(47)
    high = word(49)
    special = {
        20: low,
        21: high,
        22: word(48, -1),
        23: word(48, 1),
        24: word(49, -1),
        25: word(49, 1),
    }
    chunk = special.get(kind, mid) * 7101
    if kind == 26:
        chunk = low + high + mid * 7099
    if kind == 27:
        chunk = low + mid * 7100
    if kind == 28:
        chunk = mid * 7100 + high
    return fingerprint(
        struct.pack("<2f", 0.0, -0.0) * 24730
        + word(96) * 21904
        + chunk
        + word(96) * 9993
    )


def validate_witness(spec, res):
    cfg, commands = spec
    kinds = [cfg[3]] + [int(c.split()[1]) for c in commands]
    base = res[0]["score"]
    x = res[0]["x"]
    need(
        x == features() and len(res) == len(kinds) == 16 and len(base) == 8,
        "order witness count",
    )
    for kind, reply in zip(kinds, res, strict=True):
        need(
            reply["x"] == x
            and reply["replay"] == 1
            and reply["first"] == 1
            and reply["rows"] == len(RELAB)
            and len(reply["hist"]) == len(RELAB),
            "matched geometry",
        )
        middle = (
            0
            if kind in (20, 21, 22, 25)
            else (7099 if kind == 26 else (7100 if kind in (27, 28) else 7101))
        )
        active_y = 3 + int(kind in (27, 28)) + 2 * int(kind == 26)
        for j, record in enumerate(reply["hist"]):
            need(
                record[:-1] == [j, N, 4, active_y, 49460, middle, 31897],
                "engineered counts",
            )
        scores = values(reply["score"], 2)
        refs = values([row[-1] for row in reply["hist"]], 2)
        need(
            len(scores) == len(RELAB)
            and all(abs(a - b) <= 2e-13 for a, b in zip(scores, refs, strict=True)),
            "order reference",
        )
        # x bins differ but carry the same counts. The middle mass may be
        # split across a few y labels, all of which still identify one x.
        need(reply["y"] == targets(kind), "exact y labels")
        analytic = (
            -sum(n / N * math.log(n / N) for n in [49460, 31897, 7101])
            - (4 - 1) * (active_y - 1) / (2 * N)
        ) / math.log(min(4, active_y))
        need(all(abs(q - analytic) <= 2e-13 for q in scores), "entropy identity")
        if kind == 19:
            need(reply == res[0], "exact graph recovery")
        if kind in (23, 24):
            need(reply["score"] == base, "within-bin invariance")
        if kind in (26, 27, 28):
            need(reply["score"] != base, "branch materiality")
    need(
        res[1]["score"] == res[11]["score"] and res[3]["score"] == res[14]["score"],
        "ULP near miss",
    )


def bits(v, p=2):
    return int.from_bytes(struct.pack("<f" if p == 1 else "<d", v), "little")


def validate_scores(words, case):
    p, _, w, _, _, arity, m, _, _ = case
    vals = values(words, p)
    need(all(-1 <= v <= 1.00001 for v in vals), "score range")
    if m == 4:
        need(words[1::4] == words[3::4], "duplicate MI")
    if arity == 5:
        need(
            words[w * m : (w + 1) * m] == words[(w + 2) * m : (w + 3) * m],
            "duplicate pair",
        )
    for v in words[int(m == 4) :: m]:
        need(v < 1 << (31 if p == 1 else 63), "nonnegative MI word")
    return vals


# Four finite populations. Columns are raw Y labels 0, 48 and 96.
CELLS = (
    ((20, 13, 12), (22, 11, 13), (19, 18, 9), (11, 16, 11)),
    ((13, 16, 13), (11, 15, 16), (17, 10, 15), (22, 20, 12)),
    ((19, 9, 16), (13, 18, 13), (20, 11, 13), (12, 14, 15)),
    ((9, 0, 2), (65, 0, 1), (0, 4, 62), (0, 12, 5)),
)
LABELS = ((0, 1, 4, 96), (0, 4, 1, 96))
PREFIXES = (18, 19, 20)


def sample(i, j):
    x, y = [], []
    for label, row in zip(LABELS[j], CELLS[i], strict=True):
        x.extend([label] * sum(row))
        for col, count in enumerate(row):
            y.extend([48 * col] * count)
    # The native client sets the sign bit of every odd-indexed target zero.
    return x, [-0.0 if r % 2 and not v else v for r, v in enumerate(y)]


def counts(x, y):
    # Spans are exactly 96 in FP32, so both scales are exactly 1.
    need(min(x) == min(y) == 0 and max(x) == max(y) == 96, "fixture endpoints")
    index = {0: 0, 1: 1, 4: 2, 95: 3}
    columns = {0: 0, 48: 1, 95: 2}
    joint = [[0] * 3 for _ in range(4)]
    for a, b in zip(x, y, strict=True):
        joint[index[min(a, 95)]][columns[min(b, 95)]] += 1
    return tuple(map(tuple, joint))


@cache
def reference(table):
    # Independent, high-precision diagnostic. Decisions never use this value.
    rows = list(map(sum, table))
    cols = list(map(sum, zip(*table, strict=True)))
    need(len(rows) == 4 and len(cols) == 3 and min(rows + cols) > 0, "active support")
    with localcontext() as ctx:
        ctx.prec = 50
        n = Decimal(sum(rows))
        mi = sum(
            k / n * ((k * n) / (rows[r] * cols[c])).ln()
            for r, row in enumerate(table)
            for c, k in enumerate(row)
            if k
        )
        return float(max(Decimal(0), mi - 3 / n) / Decimal(3).ln())


def offsets(i, swap, rotation):
    sizes = list(map(sum, CELLS[i]))
    need(sizes[1] == sizes[2], "equal block mass")
    result = []
    for source in [0, 2, 1, 3] if swap else [0, 1, 2, 3]:
        size = sizes[source]
        start = sum(sizes[:source])
        result.extend(start + (rotation + r) % size for r in range(size))
    return result


@cache
def schedules(i):
    x0, y = sample(i, 0)
    x1, y1 = sample(i, 1)
    a, b, c, d = CELLS[i]
    tables = ((a, b, c, d), (a, c, b, d))
    need(y1 == y and b != c and sum(b) == sum(c), "label exchange")
    # Ordered by actual X and Y bins. Equality of margins alone is insufficient.
    need((counts(x0, y), counts(x1, y)) == tables, "observed joint counts")
    need(reference(tables[0]) == reference(tables[1]), "real score identity")
    identity = list(range(len(y)))
    seen, targets = set(), set()
    schedules = []
    for mode in (0, 1):
        indices, hashes = [], []
        for d in range(21):
            ids = offsets(i, mode, d)
            target = [y[r] for r in ids]
            need(sorted(ids) == identity, "index bijection")
            for j, features in enumerate([x0, x1]):
                need(counts(features, target) == tables[j ^ mode], "joint identity")
            if d == 0:
                # Rotation zero is the separate identity/exchange/identity check.
                continue
            need(ids != identity and target != y, "nonidentity")
            seen.add(tuple(ids))
            targets.add(tuple(target))
            indices.extend(ids)
            hashes.append(fnv(target, "f"))
        schedules.append((indices, hashes))
    need(
        len(seen) == len(targets) == 40, "distinct vectors after zero canonicalization"
    )
    return schedules


def verify_indices(name, case, proof, raw):
    p, n = case[:2]
    generated = [permute(n, k) for k in range(3)]
    normal, explicit = raw["trials"]
    need(
        raw["order"] == normal["indices"] == fnv(sum(generated, []), "Q"),
        "seeded indices",
    )
    z = [0] * n
    if name.startswith("hip-"):
        _, i, j = name.split("-")
        i, j = int(i), int(j)
        x, y = sample(i, j)
        for ids, score in zip(generated, values(normal["draws"], 2), strict=True):
            table = counts(x, [y[r] for r in ids])
            need(abs(reference(table) - score) <= 2e-13, "seeded MI")
        z = list(range(n))
        middle = offsets(i, True, 0)
    elif name.startswith("aba-"):
        z = list(range(n))
        middle = z.copy()
        middle[1], middle[4] = middle[4], middle[1]
    else:
        middle = generated[1] if raw["selection"] == proof["rows"] else z
    need(explicit["indices"] == fnv(z + middle + z, "Q"), "explicit indices")
    if name.startswith("tie-"):
        y = [j % 2 for j in range(n)]
        x = [v for r in range(n) for v in (y[r], 0, y[generated[0][r]])]
        code = "d" if p == 3 else "f"
        need(
            proof["x"] == fnv(x, code) and proof["y"] == fnv(y, code), "planted inputs"
        )
        obs = values(proof["score"], p)
        scores = values(normal["draws"], p)
        need(
            raw["selection"] == 2
            and scores[2] == obs[0] > max(scores[:2] + scores[3:])
            and obs[1] == 0
            and explicit["max"] == [0] * 3,
            "unselected tied winner",
        )


def exchange_plan():
    return {
        f"c{i}-{j}": [2, sum(map(sum, table)), 1, 31 + 2 * i + j, 0, 1, 1, 96, 1]
        for i, table in enumerate(CELLS)
        for j in (0, 1)
    }


def verify_exchange(backend, proof, hip):
    plan = exchange_plan()
    need(set(proof) == set(plan), "exchange coverage")
    summary = []
    for i, cells in enumerate(CELLS):
        pair = [proof[f"c{i}-{j}"] for j in (0, 1)]
        words = [s["score"][0] for s, _ in pair]
        n = sum(map(sum, cells))
        final = []
        for j, (state, trials) in enumerate(pair):
            verify_score(plan[f"c{i}-{j}"], state)
            x, y = sample(i, j)
            need(
                state["x"] == fnv(x, "f") and state["y"] == fnv(y, "f"),
                "coordinate words",
            )
            row = state["hist"][0]
            need(
                row[:-1] == [0, n, 4, 3, *map(sum, zip(*cells, strict=True))],
                "fixture histogram",
            )
            for score in values([words[j], row[-1]], 2):
                need(score > 0 and abs(score - reference(cells)) <= 2e-13, "fixture MI")
            previous = hip[f"hip-{i}-{j}"]
            if backend == "rocm":
                need(state == previous[0], "shared HIP observation")
                gather = previous[1]["trials"][1]
                need(
                    gather["draws"] == [words[j], words[1 - j], words[j]],
                    "three-draw exchange",
                )
            else:
                need(
                    {**state, "score": previous[0]["score"]} == previous[0],
                    "shared inputs",
                )
            need(len(trials) == 2, "exchange modes")
            for mode, (trial, (order, hashes)) in enumerate(
                zip(trials, schedules(i), strict=True)
            ):
                need(trial["offsets"] == order, "rotations")
                need(trial["y_hash"] == hashes, "gathered target words")
                # Positive finite binary64 values have the same ordering as
                # their unsigned bit patterns. Never apply an epsilon to ties.
                need(trial["draws"] == [words[j ^ mode]] * 20, "raw draw words")
                hits = [
                    sum(s >= words[j] for s in trial["draws"][:m]) for m in PREFIXES
                ]
                want = [
                    bits((h + 1) / (m + 1)) for h, m in zip(hits, PREFIXES, strict=True)
                ]
                need(
                    trial["eager"] == trial["graph_requested"] == want,
                    "inclusive prefixes",
                )
                if mode:
                    ps = values(want, 2)
                    below = words[1 - j] < words[j]
                    need(
                        [v <= 0.05 for v in ps] == [False, below, below]
                        and [v < 0.05 for v in ps] == [False, False, below],
                        "thresholds",
                    )
                    final.append("1/21" if below else "1")
        summary.append(
            dict(rows=n, words=words, ulp=abs(words[1] - words[0]), p20=final)
        )
    return summary
